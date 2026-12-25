//! `GlintVelocityNet`: 4-Level Pixel-Preserving U-Net + Exact Pure-Real Rank-M Neumann/DCT-II
//! Spectral Global Bottleneck + `CanonicalRefFusion` + Causal Motion-Warped 4D Memory.
//!
//! All spatial tensors use planar CHW `[C, H, W]` layout matching PyTorch `GlintVelocityNet`
//! for `< 1e-5` (FP32) / `< 1e-3` (FP16) numerical parity.

use crate::generated::{GLINT_COND_BEFORE_SURFACES, GLINT_COND_PHYS_CHANNELS};
use crate::projector::{clean_finite, LogRadianceCodec, MetricNyquistGates};
use crate::weights::{
    AdaResBlockWeights, CanonicalRefWeights, Conv2dWeights, GlintWeights, GroupNormWeights,
    LinearWeights, SpectralFnoWeights,
};
use gauge_gpu::optical::OpticalPairedRef;
use std::f64::consts::PI;

const DARK_ALBEDO: f32 = 0.02;

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Exact `light_that_came(sent, albedo)` using 9x9 `avg_pool2d(stride=1, padding=4)`
/// (`count_include_pad=True`, matching PyTorch default).
pub fn light_that_came(sent_chw: &[f32], albedo_chw: &[f32], h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    let mut sent_clean = vec![0.0f32; 3 * hw];
    for i in 0..(3 * hw) {
        sent_clean[i] = clean_finite(sent_chw[i], 0.0, 1e4, 0.0).max(0.0);
    }

    let pool9 = |src: &[f32]| -> Vec<f32> {
        let mut dst = vec![0.0f32; 3 * hw];
        for ch in 0..3 {
            let off = ch * hw;
            for y in 0..h {
                let y0 = y.saturating_sub(4);
                let y1 = (y + 4).min(h.saturating_sub(1));
                for x in 0..w {
                    let x0 = x.saturating_sub(4);
                    let x1 = (x + 4).min(w.saturating_sub(1));
                    let mut sum = 0.0f64;
                    for sy in y0..=y1 {
                        let row = off + sy * w;
                        for sx in x0..=x1 {
                            sum += f64::from(src[row + sx]);
                        }
                    }
                    dst[off + y * w + x] = (sum / 81.0) as f32;
                }
            }
        }
        dst
    };

    let around_sent = pool9(&sent_clean);
    let around_albedo = pool9(albedo_chw);
    let mut out = vec![0.0f32; 3 * hw];
    for i in 0..(3 * hw) {
        let near = around_sent[i] / (around_albedo[i] + 1e-4);
        out[i] = (sent_clean[i] + DARK_ALBEDO * near) / (albedo_chw[i] + DARK_ALBEDO);
    }
    out
}

/// Exact `light_on_surface(change, base, sent, albedo)` in log-radiance space.
pub fn light_on_surface(
    change_chw: &[f32],
    base_log_chw: &[f32],
    sent_chw: &[f32],
    albedo_chw: &[f32],
) -> Vec<f32> {
    let n = change_chw.len();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let share =
            ((albedo_chw[i] + sent_chw[i]) * (-base_log_chw[i].abs()).exp()).clamp(0.0, 1.0);
        let c = change_chw[i].clamp(-10.0, 20.0);
        out[i] = (share * c.exp_m1()).ln_1p();
    }
    out
}

/// Physical Stream A + B inputs for [`pack_conditioning_tensors`].
#[derive(Clone, Copy, Debug)]
pub struct CondPhysInputs<'a> {
    pub base_log_chw: &'a [f32],
    pub h: usize,
    pub w: usize,
    pub indirect_diffuse_chw: Option<&'a [f32]>,
    pub indirect_specular_chw: Option<&'a [f32]>,
    pub volume_chw: Option<&'a [f32]>,
    pub sss_chw: Option<&'a [f32]>,
    pub albedo_chw: Option<&'a [f32]>,
    pub normals_chw: Option<&'a [f32]>,
    pub depth: Option<&'a [f32]>,
    pub pbr_chw: Option<&'a [f32]>,
    pub disocclusion: Option<&'a [f32]>,
    pub gates: Option<&'a MetricNyquistGates>,
}

/// Pack physical Stream A + B tensors into the canonical 35-channel `cond_phys` tensor `[35, H, W]`.
pub fn pack_conditioning_tensors(inputs: &CondPhysInputs<'_>) -> Vec<f32> {
    let CondPhysInputs {
        base_log_chw,
        h,
        w,
        indirect_diffuse_chw,
        indirect_specular_chw,
        volume_chw,
        sss_chw,
        albedo_chw,
        normals_chw,
        depth,
        pbr_chw,
        disocclusion,
        gates,
    } = *inputs;
    let hw = h * w;
    let mut cond = vec![0.0f32; GLINT_COND_PHYS_CHANNELS * hw];

    // [0..3] base_log_rgb
    cond[0..3 * hw].copy_from_slice(&base_log_chw[0..3 * hw]);

    let copy_opt_log = |dst: &mut [f32], src: Option<&[f32]>| {
        if let Some(s) = src {
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d = LogRadianceCodec::encode_scalar(v);
            }
        }
    };
    // [3..6] idiff, [6..9] ispec, [9..12] ivol, [12..15] isss
    copy_opt_log(&mut cond[3 * hw..6 * hw], indirect_diffuse_chw);
    copy_opt_log(&mut cond[6 * hw..9 * hw], indirect_specular_chw);
    copy_opt_log(&mut cond[9 * hw..12 * hw], volume_chw);
    copy_opt_log(&mut cond[12 * hw..15 * hw], sss_chw);

    // [15..18] normals_cam
    if let Some(nrm) = normals_chw {
        for (d, &v) in cond[15 * hw..18 * hw].iter_mut().zip(nrm.iter()) {
            *d = clean_finite(v, 0.0, f32::MAX, f32::MIN);
        }
    }

    // [18..19] depth_log
    if let Some(dep) = depth {
        for i in 0..hw {
            let v = dep[i];
            let clean = if v.is_finite() && v > 0.0 {
                v.clamp(0.0, 1e4)
            } else {
                0.0
            };
            cond[18 * hw + i] = clean.ln_1p();
        }
    }

    // [19..23] pbr (r, m, ao, log1p(em))
    if let Some(pbr) = pbr_chw {
        for ch in 0..3 {
            let src_off = ch * hw;
            let dst_off = (19 + ch) * hw;
            for i in 0..hw {
                let v = pbr[src_off + i];
                cond[dst_off + i] = if v.is_nan() { 0.0 } else { v };
            }
        }
        let src_off = 3 * hw;
        let dst_off = 22 * hw;
        for i in 0..hw {
            let v = pbr[src_off + i];
            let clean = if v.is_nan() { 0.0 } else { v }.clamp(0.0, 1e4);
            cond[dst_off + i] = clean.ln_1p();
        }
    }

    // [23..24] disocclusion
    if let Some(dis) = disocclusion {
        for i in 0..hw {
            let v = dis[i];
            cond[23 * hw + i] = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        }
    }

    // [24..29] Metric-Nyquist gates (m_obs, log1p(lam_max), log1p(lam_min), cos2t, sin2t)
    if let Some(g) = gates {
        for i in 0..hw {
            cond[24 * hw + i] = g.m_obs[i];
            cond[25 * hw + i] = g.lam_max[i].clamp(0.0, 1e4).ln_1p();
            cond[26 * hw + i] = g.lam_min[i].clamp(0.0, 1e4).ln_1p();
            let ux = g.u_max[i];
            let uy = g.u_max[hw + i];
            cond[27 * hw + i] = ux * ux - uy * uy;
            cond[28 * hw + i] = 2.0 * ux * uy;
        }
    }

    // [29..32] albedo (default 1.0)
    let mut colour = vec![1.0f32; 3 * hw];
    if let Some(alb) = albedo_chw {
        for i in 0..(3 * hw) {
            let v = alb[i];
            colour[i] = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        }
    }
    cond[29 * hw..32 * hw].copy_from_slice(&colour);

    // [32..35] log1p(light_that_came(indirect_diffuse + sss_radiance, albedo))
    if indirect_diffuse_chw.is_some() || sss_chw.is_some() {
        let mut sent = vec![0.0f32; 3 * hw];
        if let Some(id) = indirect_diffuse_chw {
            for i in 0..(3 * hw) {
                sent[i] += if id[i].is_nan() { 0.0 } else { id[i] };
            }
        }
        if let Some(sss) = sss_chw {
            for i in 0..(3 * hw) {
                sent[i] += if sss[i].is_nan() { 0.0 } else { sss[i] };
            }
        }
        let came = light_that_came(&sent, &colour, h, w);
        for i in 0..(3 * hw) {
            cond[32 * hw + i] = came[i].ln_1p();
        }
    }

    cond
}

/// Causal backward feature warp `prev_feat(x + motion_bwd(x)) * (1 - disocclusion)`
/// (bilinear `align_corners=False`, border clamp).
pub fn warp_feature_backward(
    prev_feat: &[f32],
    c: usize,
    h: usize,
    w: usize,
    motion_bwd_chw: Option<&[f32]>,
    disocclusion: Option<&[f32]>,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; c * hw];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let (sx, sy) = match motion_bwd_chw {
                Some(flow) => {
                    let fx = clean_finite(flow[idx], 0.0, 0.0, 0.0);
                    let fy = clean_finite(flow[hw + idx], 0.0, 0.0, 0.0);
                    (x as f32 + fx, y as f32 + fy)
                }
                None => (x as f32, y as f32),
            };
            let keep = match disocclusion {
                Some(dis) => 1.0 - clean_finite(dis[idx], 1.0, 1.0, 0.0).clamp(0.0, 1.0),
                None => 1.0,
            };
            let x0_i = sx.floor() as i32;
            let y0_i = sy.floor() as i32;
            let wx = sx - x0_i as f32;
            let wy = sy - y0_i as f32;
            let x0 = x0_i.clamp(0, w as i32 - 1) as usize;
            let x1 = (x0_i + 1).clamp(0, w as i32 - 1) as usize;
            let y0 = y0_i.clamp(0, h as i32 - 1) as usize;
            let y1 = (y0_i + 1).clamp(0, h as i32 - 1) as usize;
            let w00 = (1.0 - wx) * (1.0 - wy);
            let w01 = wx * (1.0 - wy);
            let w10 = (1.0 - wx) * wy;
            let w11 = wx * wy;
            for ch in 0..c {
                let off = ch * hw;
                let v = w00 * prev_feat[off + y0 * w + x0]
                    + w01 * prev_feat[off + y0 * w + x1]
                    + w10 * prev_feat[off + y1 * w + x0]
                    + w11 * prev_feat[off + y1 * w + x1];
                out[off + idx] = v * keep;
            }
        }
    }
    out
}

/// Variance-preserving Lagrangian nearest-neighbor unit-noise transport.
pub fn warp_unit_noise_backward(
    prev_noise: &[f32],
    fresh_noise: &[f32],
    c: usize,
    h: usize,
    w: usize,
    motion_bwd_chw: Option<&[f32]>,
    disocclusion: Option<&[f32]>,
) -> Vec<f32> {
    let hw = h * w;
    let mut out = vec![0.0f32; c * hw];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let (sx, sy, in_bounds) = match motion_bwd_chw {
                Some(flow) => {
                    let fx = clean_finite(flow[idx], 0.0, 0.0, 0.0);
                    let fy = clean_finite(flow[hw + idx], 0.0, 0.0, 0.0);
                    let src_x = x as f32 + fx;
                    let src_y = y as f32 + fy;
                    let nx = 2.0 * (src_x + 0.5) / (w.max(1) as f32) - 1.0;
                    let ny = 2.0 * (src_y + 0.5) / (h.max(1) as f32) - 1.0;
                    let ib = nx.abs() <= 1.0 && ny.abs() <= 1.0;
                    (src_x, src_y, ib)
                }
                None => (x as f32, y as f32, true),
            };
            let nx_i = (sx + 0.5).floor() as i32;
            let ny_i = (sy + 0.5).floor() as i32;
            let gx = nx_i.clamp(0, w as i32 - 1) as usize;
            let gy = ny_i.clamp(0, h as i32 - 1) as usize;
            let src_idx = gy * w + gx;
            let ib_f = if in_bounds { 1.0f32 } else { 0.0f32 };
            let keep_w = match disocclusion {
                Some(dis) => (1.0 - clean_finite(dis[idx], 1.0, 1.0, 0.0).clamp(0.0, 1.0)) * ib_f,
                None => ib_f,
            };
            let fresh_w = (1.0 - keep_w * keep_w).max(0.0).sqrt();
            for ch in 0..c {
                let off = ch * hw;
                out[off + idx] =
                    keep_w * prev_noise[off + src_idx] + fresh_w * fresh_noise[off + idx];
            }
        }
    }
    out
}

fn linear_forward(x: &[f32], layer: &LinearWeights) -> Vec<f32> {
    let mut out = vec![0.0f32; layer.out_dim];
    for o in 0..layer.out_dim {
        let row = o * layer.in_dim;
        let mut sum = f64::from(layer.bias[o]);
        for i in 0..layer.in_dim {
            sum += f64::from(x[i]) * f64::from(layer.weight[row + i]);
        }
        out[o] = sum as f32;
    }
    out
}

fn sinusoidal_time_emb(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let log_10k = 10_000.0f64.ln();
    let mut emb = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-log_10k * (i as f64) / denom).exp() as f32;
        let arg = t * freq;
        emb[i] = arg.sin();
        emb[half + i] = arg.cos();
    }
    emb
}

fn group_norm_forward(x: &[f32], h: usize, w: usize, gn: &GroupNormWeights) -> Vec<f32> {
    let hw = h * w;
    let c = gn.channels;
    let g = gn.groups;
    let c_per_g = c / g;
    let n_group = (c_per_g * hw) as f64;
    let mut out = vec![0.0f32; c * hw];

    for gi in 0..g {
        let c0 = gi * c_per_g;
        let c1 = c0 + c_per_g;
        let mut sum = 0.0f64;
        for ch in c0..c1 {
            let off = ch * hw;
            for i in 0..hw {
                sum += f64::from(x[off + i]);
            }
        }
        let mean = sum / n_group;
        let mut var_sum = 0.0f64;
        for ch in c0..c1 {
            let off = ch * hw;
            for i in 0..hw {
                let d = f64::from(x[off + i]) - mean;
                var_sum += d * d;
            }
        }
        let inv_std = 1.0 / (var_sum / n_group + 1e-5).sqrt();
        for ch in c0..c1 {
            let off = ch * hw;
            let gamma = f64::from(gn.weight[ch]);
            let beta = f64::from(gn.bias[ch]);
            for i in 0..hw {
                let norm = (f64::from(x[off + i]) - mean) * inv_std;
                out[off + i] = (norm * gamma + beta) as f32;
            }
        }
    }
    out
}

fn conv2d_forward(
    x: &[f32],
    h: usize,
    w: usize,
    conv: &Conv2dWeights,
    stride: usize,
    replicate_pad: bool,
) -> (Vec<f32>, usize, usize) {
    let ic = conv.in_ch;
    let oc = conv.out_ch;
    let k = conv.k;
    let hw_in = h * w;
    if k == 1 && stride == 1 {
        let mut out = vec![0.0f32; oc * hw_in];
        for o in 0..oc {
            let b = conv.bias[o];
            let dst_off = o * hw_in;
            let w_off = o * ic;
            for i in 0..hw_in {
                let mut sum = f64::from(b);
                for c in 0..ic {
                    sum += f64::from(x[c * hw_in + i]) * f64::from(conv.weight[w_off + c]);
                }
                out[dst_off + i] = sum as f32;
            }
        }
        return (out, h, w);
    }

    let pad = (k / 2) as i32;
    let out_h = if stride == 1 { h } else { (h + 1) / stride };
    let out_w = if stride == 1 { w } else { (w + 1) / stride };
    let hw_out = out_h * out_w;
    let mut out = vec![0.0f32; oc * hw_out];

    for o in 0..oc {
        let b = conv.bias[o];
        let dst_off = o * hw_out;
        let wo_base = o * ic * k * k;
        for oy in 0..out_h {
            let iy_base = (oy * stride) as i32 - pad;
            for ox in 0..out_w {
                let ix_base = (ox * stride) as i32 - pad;
                let mut sum = f64::from(b);
                for ky in 0..k {
                    let iy = iy_base + ky as i32;
                    let valid_y = iy >= 0 && iy < h as i32;
                    if !replicate_pad && !valid_y {
                        continue;
                    }
                    let sy = iy.clamp(0, h as i32 - 1) as usize;
                    for kx in 0..k {
                        let ix = ix_base + kx as i32;
                        let valid_x = ix >= 0 && ix < w as i32;
                        if !replicate_pad && !valid_x {
                            continue;
                        }
                        let sx = ix.clamp(0, w as i32 - 1) as usize;
                        let k_idx = ky * k + kx;
                        let px = sy * w + sx;
                        for c in 0..ic {
                            let w_idx = wo_base + c * k * k + k_idx;
                            sum += f64::from(x[c * hw_in + px]) * f64::from(conv.weight[w_idx]);
                        }
                    }
                }
                out[dst_off + oy * out_w + ox] = sum as f32;
            }
        }
    }

    (out, out_h, out_w)
}

fn bilinear_upsample(
    x: &[f32],
    c: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    let hw_in = in_h * in_w;
    let hw_out = out_h * out_w;
    let mut out = vec![0.0f32; c * hw_out];
    let scale_y = in_h as f64 / out_h.max(1) as f64;
    let scale_x = in_w as f64 / out_w.max(1) as f64;

    for oy in 0..out_h {
        let sy = (oy as f64 + 0.5) * scale_y - 0.5;
        let (y0, y1, wy) = if sy <= 0.0 {
            (0, 0, 0.0)
        } else if sy >= (in_h - 1) as f64 {
            (in_h - 1, in_h - 1, 0.0)
        } else {
            let f = sy.floor();
            let i0 = f as usize;
            (i0, (i0 + 1).min(in_h - 1), sy - f)
        };
        for ox in 0..out_w {
            let sx = (ox as f64 + 0.5) * scale_x - 0.5;
            let (x0, x1, wx) = if sx <= 0.0 {
                (0, 0, 0.0)
            } else if sx >= (in_w - 1) as f64 {
                (in_w - 1, in_w - 1, 0.0)
            } else {
                let f = sx.floor();
                let i0 = f as usize;
                (i0, (i0 + 1).min(in_w - 1), sx - f)
            };
            let w00 = (1.0 - wx) * (1.0 - wy);
            let w01 = wx * (1.0 - wy);
            let w10 = (1.0 - wx) * wy;
            let w11 = wx * wy;
            let dst_px = oy * out_w + ox;
            for ch in 0..c {
                let off = ch * hw_in;
                let v = w00 * f64::from(x[off + y0 * in_w + x0])
                    + w01 * f64::from(x[off + y0 * in_w + x1])
                    + w10 * f64::from(x[off + y1 * in_w + x0])
                    + w11 * f64::from(x[off + y1 * in_w + x1]);
                out[ch * hw_out + dst_px] = v as f32;
            }
        }
    }
    out
}

fn ada_res_block_forward(
    x: &[f32],
    h: usize,
    w: usize,
    c_emb: &[f32],
    blk: &AdaResBlockWeights,
) -> Vec<f32> {
    let hw = h * w;
    let c = blk.norm1.channels;
    let mut h1 = group_norm_forward(x, h, w, &blk.norm1);
    for v in &mut h1 {
        *v = silu(*v);
    }
    let (h1, _, _) = conv2d_forward(&h1, h, w, &blk.conv1, 1, true);
    let ada = linear_forward(c_emb, &blk.ada);
    let scale = &ada[0..c];
    let shift = &ada[c..2 * c];
    let mut h2 = group_norm_forward(&h1, h, w, &blk.norm2);
    for ch in 0..c {
        let s = 1.0 + scale[ch];
        let b = shift[ch];
        let off = ch * hw;
        for i in 0..hw {
            h2[off + i] = silu(h2[off + i] * s + b);
        }
    }
    let (h3, _, _) = conv2d_forward(&h2, h, w, &blk.conv2, 1, true);
    x.iter().zip(h3.iter()).map(|(&a, &b)| a + b).collect()
}

/// Exact pure-real Rank-M Neumann Mirror / DCT-II spectral mix along one 1D axis of length `n`,
/// mathematically identical to PyTorch `SpectralFnoBlock2d._spectral_mix` (`2N` even-mirror
/// `rfft`/`irfft(norm="ortho")`, `wi[..., 0]` ignored, `F_N = 0` when `M > N`).
pub fn spectral_mix_1d_dct(
    x_norm: &[f32],
    h: usize,
    w: usize,
    fno: &SpectralFnoWeights,
) -> Vec<f32> {
    let hw = h * w;
    let g = fno.groups;
    let cg = fno.channels / g;
    let modes = fno.modes;
    let mut spec = vec![0.0f32; fno.channels * hw];

    // 1. Mix along X (width = w), S = h rows
    let mx = modes.min(w);
    if mx > 0 && w > 0 {
        let mut cos_x = vec![0.0f64; mx * w];
        let mut sin_x = vec![0.0f64; mx * w];
        for k in 0..mx {
            for n in 0..w {
                let theta = PI * (k as f64) * (n as f64 + 0.5) / (w as f64);
                cos_x[k * w + n] = theta.cos();
                sin_x[k * w + n] = theta.sin();
            }
        }
        let inv_w = 1.0 / (w as f64);
        let two_inv_w = 2.0 * inv_w;

        let mut c_buf = vec![0.0f64; cg * mx];
        let mut yr = vec![0.0f64; cg * mx];
        let mut yi = vec![0.0f64; cg * mx];

        for gi in 0..g {
            let c_base = gi * cg;
            for row in 0..h {
                // DCT-II analysis for all cg channels
                for ci in 0..cg {
                    let row_off = (c_base + ci) * hw + row * w;
                    for k in 0..mx {
                        let mut acc = 0.0f64;
                        let cos_row = k * w;
                        for n in 0..w {
                            acc += f64::from(x_norm[row_off + n]) * cos_x[cos_row + n];
                        }
                        c_buf[ci * mx + k] = acc;
                    }
                }
                // Complex weight mix: w_x layout [G, C_in, C_out, M, 2]
                for co in 0..cg {
                    for k in 0..mx {
                        let mut ar = 0.0f64;
                        let mut ai = 0.0f64;
                        for ci in 0..cg {
                            let w_idx = (((gi * cg + ci) * cg + co) * modes + k) * 2;
                            let wr = f64::from(fno.w_x[w_idx]);
                            let wi = f64::from(fno.w_x[w_idx + 1]);
                            let ck = c_buf[ci * mx + k];
                            ar += ck * wr;
                            if k > 0 {
                                ai += ck * wi;
                            }
                        }
                        yr[co * mx + k] = ar;
                        yi[co * mx + k] = ai;
                    }
                }
                // Pure-real (cos, -sin) synthesis
                for co in 0..cg {
                    let dst_off = (c_base + co) * hw + row * w;
                    let dc = inv_w * yr[co * mx];
                    for n in 0..w {
                        let mut sum = dc;
                        for k in 1..mx {
                            let idx = co * mx + k;
                            sum += two_inv_w
                                * (yr[idx] * cos_x[k * w + n] - yi[idx] * sin_x[k * w + n]);
                        }
                        spec[dst_off + n] += sum as f32;
                    }
                }
            }
        }
    }

    // 2. Mix along Y (height = h), S = w cols
    let my = modes.min(h);
    if my > 0 && h > 0 {
        let mut cos_y = vec![0.0f64; my * h];
        let mut sin_y = vec![0.0f64; my * h];
        for k in 0..my {
            for n in 0..h {
                let theta = PI * (k as f64) * (n as f64 + 0.5) / (h as f64);
                cos_y[k * h + n] = theta.cos();
                sin_y[k * h + n] = theta.sin();
            }
        }
        let inv_h = 1.0 / (h as f64);
        let two_inv_h = 2.0 * inv_h;

        let mut c_buf = vec![0.0f64; cg * my];
        let mut yr = vec![0.0f64; cg * my];
        let mut yi = vec![0.0f64; cg * my];

        for gi in 0..g {
            let c_base = gi * cg;
            for col in 0..w {
                for ci in 0..cg {
                    let ch_off = (c_base + ci) * hw;
                    for k in 0..my {
                        let mut acc = 0.0f64;
                        let cos_row = k * h;
                        for n in 0..h {
                            acc += f64::from(x_norm[ch_off + n * w + col]) * cos_y[cos_row + n];
                        }
                        c_buf[ci * my + k] = acc;
                    }
                }
                for co in 0..cg {
                    for k in 0..my {
                        let mut ar = 0.0f64;
                        let mut ai = 0.0f64;
                        for ci in 0..cg {
                            let w_idx = (((gi * cg + ci) * cg + co) * modes + k) * 2;
                            let wr = f64::from(fno.w_y[w_idx]);
                            let wi = f64::from(fno.w_y[w_idx + 1]);
                            let ck = c_buf[ci * my + k];
                            ar += ck * wr;
                            if k > 0 {
                                ai += ck * wi;
                            }
                        }
                        yr[co * my + k] = ar;
                        yi[co * my + k] = ai;
                    }
                }
                for co in 0..cg {
                    let ch_off = (c_base + co) * hw;
                    let dc = inv_h * yr[co * my];
                    for n in 0..h {
                        let mut sum = dc;
                        for k in 1..my {
                            let idx = co * my + k;
                            sum += two_inv_h
                                * (yr[idx] * cos_y[k * h + n] - yi[idx] * sin_y[k * h + n]);
                        }
                        spec[ch_off + n * w + col] += sum as f32;
                    }
                }
            }
        }
    }

    spec
}

fn spectral_fno_forward(x: &[f32], h: usize, w: usize, fno: &SpectralFnoWeights) -> Vec<f32> {
    let x_norm = group_norm_forward(x, h, w, &fno.norm);
    let (bypass_out, _, _) = conv2d_forward(&x_norm, h, w, &fno.bypass, 1, false);
    let spec = spectral_mix_1d_dct(&x_norm, h, w, fno);
    x.iter()
        .zip(spec.iter().zip(bypass_out.iter()))
        .map(|(&xi, (&si, &bi))| xi + silu(si + bi))
        .collect()
}

fn nearest_downsample_f32(
    src_chw: &[f32],
    c: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    let hw_in = in_h * in_w;
    let hw_out = out_h * out_w;
    let mut out = vec![0.0f32; c * hw_out];
    for oy in 0..out_h {
        let sy = (oy * in_h) / out_h.max(1);
        for ox in 0..out_w {
            let sx = (ox * in_w) / out_w.max(1);
            let dst = oy * out_w + ox;
            let src = sy * in_w + sx;
            for ch in 0..c {
                out[ch * hw_out + dst] = src_chw[ch * hw_in + src];
            }
        }
    }
    out
}

struct CanonicalRefQuery<'a> {
    fh: usize,
    fw: usize,
    in_h: usize,
    in_w: usize,
    canonical_xyz_chw: Option<&'a [f32]>,
    entity_id: Option<&'a [u32]>,
    paired_refs: &'a [OpticalPairedRef],
    max_tokens: usize,
}

/// Pre-encoded canonical reference token group for one `entity_id` (shared by CPU & GPU).
pub(crate) struct EncodedRefTokenGroup {
    pub entity_id: u32,
    pub num_tokens: usize,
    /// Packed `[num_tokens * 4]` (`x, y, z, valid_f32`).
    pub ref_xyz_valid: Vec<f32>,
    /// Packed `[num_tokens * ref_dim]`.
    pub k_tok: Vec<f32>,
    /// Packed `[num_tokens * feat_dim]`.
    pub v_tok: Vec<f32>,
}

/// Encode `paired_refs` through `rf.ref_enc` + compaction + `k_proj`/`v_proj`, grouped by `entity_id`.
pub(crate) fn encode_paired_ref_groups(
    paired_refs: &[OpticalPairedRef],
    rf: &CanonicalRefWeights,
    max_tokens: usize,
) -> Vec<EncodedRefTokenGroup> {
    let rd = rf.ref_dim;
    let c = rf.feat_dim;

    struct TokenGroup {
        xyz: Vec<[f32; 3]>,
        feat: Vec<Vec<f32>>,
        valid: Vec<bool>,
    }
    let mut by_entity: std::collections::BTreeMap<u32, TokenGroup> =
        std::collections::BTreeMap::new();

    for r in paired_refs {
        let rh = r.height as usize;
        let rw = r.width as usize;
        let rhw = rh * rw;
        if rhw == 0 || r.rgb.len() != rhw * 3 || r.canonical_xyz.len() != rhw * 3 {
            continue;
        }
        let mut ref_log = vec![0.0f32; 3 * rhw];
        let mut ref_xyz_chw = vec![0.0f32; 3 * rhw];
        for i in 0..rhw {
            for ch in 0..3 {
                ref_log[ch * rhw + i] = LogRadianceCodec::encode_scalar(r.rgb[i * 3 + ch]);
                ref_xyz_chw[ch * rhw + i] = r.canonical_xyz[i * 3 + ch];
            }
        }
        let (mut fm, h0, w0) = conv2d_forward(&ref_log, rh, rw, &rf.ref_enc0, 1, false);
        for v in &mut fm {
            *v = silu(*v);
        }
        let (mut fm, h1, w1) = conv2d_forward(&fm, h0, w0, &rf.ref_enc2, 2, false);
        for v in &mut fm {
            *v = silu(*v);
        }
        let (fm, h2, w2) = conv2d_forward(&fm, h1, w1, &rf.ref_enc4, 2, false);
        let hw2 = h2 * w2;
        let rxyz_ds = nearest_downsample_f32(&ref_xyz_chw, 3, rh, rw, h2, w2);
        let mask_max = r.mask.iter().copied().fold(0.0f32, f32::max);
        let mask_scale = if mask_max > 1.5 { 1.0 / 255.0 } else { 1.0 };
        let mask_ds = if r.mask.len() == rhw {
            Some(nearest_downsample_f32(&r.mask, 1, rh, rw, h2, w2))
        } else {
            None
        };

        let mut valid_indices = Vec::new();
        let mut invalid_indices = Vec::new();
        for i in 0..hw2 {
            let fin = rxyz_ds[i].is_finite()
                && rxyz_ds[hw2 + i].is_finite()
                && rxyz_ds[2 * hw2 + i].is_finite();
            let m_ok = mask_ds.as_ref().is_none_or(|md| md[i] * mask_scale > 0.5);
            if fin && m_ok {
                valid_indices.push(i);
            } else {
                invalid_indices.push(i);
            }
        }

        let m_cap = max_tokens.min(hw2);
        let mut chosen_xyz = Vec::with_capacity(m_cap);
        let mut chosen_feat = Vec::with_capacity(m_cap);
        let mut chosen_valid = Vec::with_capacity(m_cap);

        if hw2 <= max_tokens {
            for i in 0..hw2 {
                let is_val = rxyz_ds[i].is_finite()
                    && rxyz_ds[hw2 + i].is_finite()
                    && rxyz_ds[2 * hw2 + i].is_finite()
                    && mask_ds.as_ref().is_none_or(|md| md[i] * mask_scale > 0.5);
                chosen_xyz.push([
                    clean_finite(rxyz_ds[i], 0.0, 0.0, 0.0),
                    clean_finite(rxyz_ds[hw2 + i], 0.0, 0.0, 0.0),
                    clean_finite(rxyz_ds[2 * hw2 + i], 0.0, 0.0, 0.0),
                ]);
                let mut fvec = vec![0.0f32; rd];
                for ch in 0..rd {
                    fvec[ch] = fm[ch * hw2 + i];
                }
                chosen_feat.push(fvec);
                chosen_valid.push(is_val);
            }
        } else {
            let n_valid = valid_indices.len();
            let mut order = Vec::with_capacity(hw2);
            order.extend_from_slice(&valid_indices);
            order.extend_from_slice(&invalid_indices);
            for slot in 0..m_cap {
                let (pos, is_val) = if n_valid > m_cap {
                    let t = if m_cap > 1 {
                        slot as f32 / (m_cap - 1) as f32
                    } else {
                        0.0
                    };
                    ((t * (n_valid - 1) as f32) as usize, true)
                } else {
                    let max_i = n_valid.saturating_sub(1);
                    (slot.min(max_i), slot < n_valid)
                };
                let pix = order[pos];
                chosen_xyz.push([
                    clean_finite(rxyz_ds[pix], 0.0, 0.0, 0.0),
                    clean_finite(rxyz_ds[hw2 + pix], 0.0, 0.0, 0.0),
                    clean_finite(rxyz_ds[2 * hw2 + pix], 0.0, 0.0, 0.0),
                ]);
                let mut fvec = vec![0.0f32; rd];
                for ch in 0..rd {
                    fvec[ch] = fm[ch * hw2 + pix];
                }
                chosen_feat.push(fvec);
                chosen_valid.push(is_val);
            }
        }

        let entry = by_entity.entry(r.entity_id).or_insert_with(|| TokenGroup {
            xyz: Vec::new(),
            feat: Vec::new(),
            valid: Vec::new(),
        });
        entry.xyz.extend(chosen_xyz);
        entry.feat.extend(chosen_feat);
        entry.valid.extend(chosen_valid);
    }

    let mut out = Vec::with_capacity(by_entity.len());
    for (eid, mut group) in by_entity {
        if group.xyz.len() > max_tokens {
            let n = group.xyz.len();
            let mut sub_xyz = Vec::with_capacity(max_tokens);
            let mut sub_feat = Vec::with_capacity(max_tokens);
            let mut sub_val = Vec::with_capacity(max_tokens);
            for slot in 0..max_tokens {
                let t = if max_tokens > 1 {
                    slot as f32 / (max_tokens - 1) as f32
                } else {
                    0.0
                };
                let idx = (t * (n - 1) as f32) as usize;
                sub_xyz.push(group.xyz[idx]);
                sub_feat.push(group.feat[idx].clone());
                sub_val.push(group.valid[idx]);
            }
            group.xyz = sub_xyz;
            group.feat = sub_feat;
            group.valid = sub_val;
        }
        let m = group.xyz.len();
        if m == 0 || !group.valid.iter().any(|&v| v) {
            continue;
        }
        let mut ref_xyz_valid = Vec::with_capacity(m * 4);
        let mut k_tok = Vec::with_capacity(m * rd);
        let mut v_tok = Vec::with_capacity(m * c);
        for t in 0..m {
            ref_xyz_valid.push(group.xyz[t][0]);
            ref_xyz_valid.push(group.xyz[t][1]);
            ref_xyz_valid.push(group.xyz[t][2]);
            ref_xyz_valid.push(if group.valid[t] { 1.0 } else { 0.0 });
            k_tok.extend_from_slice(&linear_forward(&group.feat[t], &rf.k_proj));
            v_tok.extend_from_slice(&linear_forward(&group.feat[t], &rf.v_proj));
        }
        out.push(EncodedRefTokenGroup {
            entity_id: eid,
            num_tokens: m,
            ref_xyz_valid,
            k_tok,
            v_tok,
        });
    }
    out
}

/// Exact `CanonicalRefFusion` forward pass at 1/4 scale (`feat` `[C, fh, fw]`).
fn canonical_ref_fusion_forward(
    feat: &[f32],
    query: &CanonicalRefQuery<'_>,
    rf: &CanonicalRefWeights,
) -> Vec<f32> {
    let CanonicalRefQuery {
        fh,
        fw,
        in_h,
        in_w,
        canonical_xyz_chw,
        entity_id,
        paired_refs,
        max_tokens,
    } = *query;
    let Some(xyz_full) = canonical_xyz_chw.filter(|_| !paired_refs.is_empty()) else {
        return feat.to_vec();
    };
    let groups = encode_paired_ref_groups(paired_refs, rf, max_tokens);
    if groups.is_empty() {
        return feat.to_vec();
    }
    let c = rf.feat_dim;
    let rd = rf.ref_dim;
    let fhw = fh * fw;

    let xyz_ds = nearest_downsample_f32(xyz_full, 3, in_h, in_w, fh, fw);
    let mut valid_q = vec![false; fhw];
    for i in 0..fhw {
        valid_q[i] =
            xyz_ds[i].is_finite() && xyz_ds[fhw + i].is_finite() && xyz_ds[2 * fhw + i].is_finite();
    }

    let ent_ds: Option<Vec<u32>> = entity_id.map(|ent| {
        let mut out = vec![0u32; fhw];
        for oy in 0..fh {
            let sy = (oy * in_h) / fh.max(1);
            for ox in 0..fw {
                let sx = (ox * in_w) / fw.max(1);
                out[oy * fw + ox] = ent[sy * in_w + sx];
            }
        }
        out
    });

    let (q_map, _, _) = conv2d_forward(feat, fh, fw, &rf.q_proj, 1, false);
    let inv_2sig2 = 0.5 / (2.0 * rf.log_sigma).exp().clamp(1e-4, 100.0);
    let scale_qk = 1.0 / (rd as f32).sqrt();
    let mut fused = vec![0.0f32; c * fhw];

    for group in &groups {
        let eid = group.entity_id;
        let m = group.num_tokens;
        let mut logits = vec![0.0f32; m];
        let mut weights = vec![0.0f32; m];
        for q_idx in 0..fhw {
            let ent_ok = match &ent_ds {
                Some(eds) if eid > 0 => eds[q_idx] == eid,
                _ => true,
            };
            if !valid_q[q_idx] || !ent_ok {
                continue;
            }
            let qx = clean_finite(xyz_ds[q_idx], 0.0, 0.0, 0.0);
            let qy = clean_finite(xyz_ds[fhw + q_idx], 0.0, 0.0, 0.0);
            let qz = clean_finite(xyz_ds[2 * fhw + q_idx], 0.0, 0.0, 0.0);

            let mut min_dist2 = 1e6f32;
            let mut max_logit = f32::NEG_INFINITY;
            for t in 0..m {
                let valid = group.ref_xyz_valid[t * 4 + 3] > 0.5;
                if !valid {
                    logits[t] = -1e4;
                    if logits[t] > max_logit {
                        max_logit = logits[t];
                    }
                    continue;
                }
                let dx = qx - group.ref_xyz_valid[t * 4];
                let dy = qy - group.ref_xyz_valid[t * 4 + 1];
                let dz = qz - group.ref_xyz_valid[t * 4 + 2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < min_dist2 {
                    min_dist2 = d2;
                }
                let mut qk = 0.0f32;
                let k_off = t * rd;
                for ch in 0..rd {
                    qk += q_map[ch * fhw + q_idx] * group.k_tok[k_off + ch];
                }
                let l = -d2 * inv_2sig2 + qk * scale_qk;
                logits[t] = l;
                if l > max_logit {
                    max_logit = l;
                }
            }
            let mut sum_exp = 0.0f32;
            for t in 0..m {
                let e = (logits[t] - max_logit).exp();
                weights[t] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-24);
            let geo_gate = (-min_dist2 * inv_2sig2).exp();
            for ch in 0..c {
                let mut acc = 0.0f32;
                for t in 0..m {
                    if group.ref_xyz_valid[t * 4 + 3] > 0.5 {
                        acc += (weights[t] * inv_sum) * group.v_tok[t * c + ch];
                    }
                }
                fused[ch * fhw + q_idx] += geo_gate * acc;
            }
        }
    }

    let (proj, _, _) = conv2d_forward(&fused, fh, fw, &rf.out_proj, 1, false);
    feat.iter().zip(proj.iter()).map(|(&a, &b)| a + b).collect()
}

fn concat_chw(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out
}

fn run_level(
    weights: &GlintWeights,
    name: &str,
    first: &AdaResBlockWeights,
    x: &[f32],
    h: usize,
    w: usize,
    c_emb: &[f32],
) -> Vec<f32> {
    let mut cur = ada_res_block_forward(x, h, w, c_emb, first);
    if let Some(extra) = weights.deeper.get(name) {
        for blk in extra {
            cur = ada_res_block_forward(&cur, h, w, c_emb, blk);
        }
    }
    cur
}

/// Inputs to [`forward_velocity_net_cpu`].
#[derive(Clone, Copy, Debug)]
pub struct VelocityNetInputs<'a> {
    pub x_t_chw: &'a [f32],
    pub t: f32,
    pub cond_phys_35_chw: &'a [f32],
    pub mode_id: usize,
    pub h: usize,
    pub w: usize,
    pub prev_mem_chw: Option<&'a [f32]>,
    pub canonical_xyz_chw: Option<&'a [f32]>,
    pub entity_id: Option<&'a [u32]>,
    pub paired_refs: &'a [OpticalPairedRef],
}

/// Evaluate `GlintVelocityNet(x_t, t, cond_phys, mode_id, prev_mem, refs)` on CPU.
/// Returns `(raw_v [3, H, W], next_mem [mem_dim, H, W])`.
pub fn forward_velocity_net_cpu(
    weights: &GlintWeights,
    inputs: &VelocityNetInputs<'_>,
) -> (Vec<f32>, Vec<f32>) {
    let VelocityNetInputs {
        x_t_chw,
        t,
        cond_phys_35_chw,
        mode_id,
        h,
        w,
        prev_mem_chw,
        canonical_xyz_chw,
        entity_id,
        paired_refs,
    } = *inputs;
    let cfg = &weights.cfg;
    let hw = h * w;
    let td = cfg.time_dim;
    let mode_idx = mode_id.min(crate::generated::GLINT_MODES.len() - 1);

    // c_emb = time_mlp(t) + mode_emb[mode_idx]
    let t_sin = sinusoidal_time_emb(t, td);
    let mut t_hid = linear_forward(&t_sin, &weights.time_mlp_1);
    for v in &mut t_hid {
        *v = silu(*v);
    }
    let t_emb = linear_forward(&t_hid, &weights.time_mlp_3);
    let mut c_emb = vec![0.0f32; td];
    for i in 0..td {
        c_emb[i] = t_emb[i] + weights.mode_emb[mode_idx * td + i];
    }

    // Build stem input: [x_t (3), told (35 or 29 w/ pbr zeroed), prev_mem (mem_dim)]
    let told_ch = cfg.cond_channels();
    let mut inp = Vec::with_capacity((3 + told_ch + cfg.mem_dim) * hw);
    inp.extend_from_slice(&x_t_chw[0..3 * hw]);
    if cfg.surface_light {
        inp.extend_from_slice(&cond_phys_35_chw[0..GLINT_COND_PHYS_CHANNELS * hw]);
    } else {
        let mut told = cond_phys_35_chw[0..GLINT_COND_BEFORE_SURFACES * hw].to_vec();
        // Zero _PBR slice [19..23] when surface_light == false (matches Python model.py:642).
        for v in &mut told[19 * hw..23 * hw] {
            *v = 0.0;
        }
        inp.extend_from_slice(&told);
    }
    match prev_mem_chw {
        Some(pm) => inp.extend_from_slice(&pm[0..cfg.mem_dim * hw]),
        None => inp.resize(inp.len() + cfg.mem_dim * hw, 0.0),
    }

    // Encoder
    let (h0_stem, h0_h, h0_w) = conv2d_forward(&inp, h, w, &weights.stem, 1, true);
    let h0 = run_level(weights, "enc0", &weights.enc0, &h0_stem, h0_h, h0_w, &c_emb);

    let (d1_in, h1_h, h1_w) = conv2d_forward(&h0, h0_h, h0_w, &weights.down1, 2, true);
    let h1 = run_level(weights, "enc1", &weights.enc1, &d1_in, h1_h, h1_w, &c_emb);

    let (d2_in, h2_h, h2_w) = conv2d_forward(&h1, h1_h, h1_w, &weights.down2, 2, true);
    let mut h2 = run_level(weights, "enc2", &weights.enc2, &d2_in, h2_h, h2_w, &c_emb);

    if let Some(rf) = &weights.ref_fusion
        && !paired_refs.is_empty()
    {
        h2 = canonical_ref_fusion_forward(
            &h2,
            &CanonicalRefQuery {
                fh: h2_h,
                fw: h2_w,
                in_h: h,
                in_w: w,
                canonical_xyz_chw,
                entity_id,
                paired_refs,
                max_tokens: cfg.max_ref_tokens,
            },
            rf,
        );
    }

    let (d3_in, h3_h, h3_w) = conv2d_forward(&h2, h2_h, h2_w, &weights.down3, 2, true);
    let mut h3 = ada_res_block_forward(&d3_in, h3_h, h3_w, &c_emb, &weights.mid1);
    if let Some(fno) = &weights.mid_fno {
        h3 = spectral_fno_forward(&h3, h3_h, h3_w, fno);
    }
    h3 = run_level(weights, "mid2", &weights.mid2, &h3, h3_h, h3_w, &c_emb);

    // Decoder
    let d3_ch = cfg.base_dim * 4;
    let d2_ch = cfg.base_dim * 3;
    let d1_ch = cfg.base_dim * 2;

    let u2_up = bilinear_upsample(&h3, d3_ch, h3_h, h3_w, h2_h, h2_w);
    let (u2_p, _, _) = conv2d_forward(
        &concat_chw(&u2_up, &h2),
        h2_h,
        h2_w,
        &weights.up2_proj,
        1,
        false,
    );
    let u2 = run_level(weights, "dec2", &weights.dec2, &u2_p, h2_h, h2_w, &c_emb);

    let u1_up = bilinear_upsample(&u2, d2_ch, h2_h, h2_w, h1_h, h1_w);
    let (u1_p, _, _) = conv2d_forward(
        &concat_chw(&u1_up, &h1),
        h1_h,
        h1_w,
        &weights.up1_proj,
        1,
        false,
    );
    let u1 = run_level(weights, "dec1", &weights.dec1, &u1_p, h1_h, h1_w, &c_emb);

    let u0_up = bilinear_upsample(&u1, d1_ch, h1_h, h1_w, h0_h, h0_w);
    let (u0_p, _, _) = conv2d_forward(
        &concat_chw(&u0_up, &h0),
        h0_h,
        h0_w,
        &weights.up0_proj,
        1,
        false,
    );
    let u0 = run_level(weights, "dec0", &weights.dec0, &u0_p, h0_h, h0_w, &c_emb);

    let (raw_out, _, _) = conv2d_forward(&u0, h0_h, h0_w, &weights.out_proj, 1, true);
    let (mut next_mem, _, _) = conv2d_forward(&u0, h0_h, h0_w, &weights.mem_head, 1, true);
    for v in &mut next_mem {
        *v = v.tanh();
    }

    let raw_v = if cfg.surface_light {
        // raw_out is [6, H, W]: [:3] surface light change, [3:] all else
        let mut sent = vec![0.0f32; 3 * hw];
        for i in 0..(3 * hw) {
            sent[i] =
                cond_phys_35_chw[3 * hw + i].exp_m1() + cond_phys_35_chw[12 * hw + i].exp_m1();
        }
        let on_surf = light_on_surface(
            &raw_out[0..3 * hw],
            &cond_phys_35_chw[0..3 * hw],
            &sent,
            &cond_phys_35_chw[29 * hw..32 * hw],
        );
        (0..(3 * hw))
            .map(|i| raw_out[3 * hw + i] + on_surf[i])
            .collect()
    } else {
        raw_out
    };

    (raw_v, next_mem)
}
