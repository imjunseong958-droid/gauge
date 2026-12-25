//! Rank-2 view-dependent Blinn-Phong specular residual decomposition and evaluation, matching
//! `gauge-compose`'s `SpecularMap` (`materials[].extras.specularImage`) and `gauge-gpu`'s
//! `depth.wgsl::shade_pbr`.

use std::f64::consts::FRAC_1_SQRT_2;

use super::math::{cross3, dot3, norm3, sub3, unit3, SRGB_TO_LINEAR_LUT};
use super::{PreparedObs, ProjectionResult, TexelSample};

/// Maximum pairwise angular spread (in degrees) of camera-to-centroid viewing rays mapped into
/// canonical object space via $R^\top$.
pub(crate) fn multi_view_angular_spread_deg(
    positions: &[[f64; 3]],
    prepared: &[PreparedObs<'_>],
) -> f64 {
    if prepared.len() < 2 {
        return 0.0;
    }
    let mut c = [0.0f64; 3];
    let mut cnt = 0usize;
    for p in positions {
        if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
            c[0] += p[0];
            c[1] += p[1];
            c[2] += p[2];
            cnt += 1;
        }
    }
    if cnt > 0 {
        let inv = 1.0 / cnt as f64;
        c = [c[0] * inv, c[1] * inv, c[2] * inv];
    }
    let dirs: Vec<[f64; 3]> = prepared
        .iter()
        .filter_map(|prep| {
            let cw = prep.pose.transform_point(c);
            let raw = sub3(prep.cam.eye, cw);
            let len = norm3(raw);
            if !(len > 1e-12 && len.is_finite()) {
                return None;
            }
            let vw = [raw[0] / len, raw[1] / len, raw[2] / len];
            let r = prep.pose.r;
            Some(unit3([
                r[0][0] * vw[0] + r[1][0] * vw[1] + r[2][0] * vw[2],
                r[0][1] * vw[0] + r[1][1] * vw[1] + r[2][1] * vw[2],
                r[0][2] * vw[0] + r[1][2] * vw[1] + r[2][2] * vw[2],
            ]))
        })
        .collect();
    if dirs.len() < 2 {
        return 0.0;
    }

    let mut min_cos = 1.0f64;
    for i in 0..dirs.len() {
        for j in (i + 1)..dirs.len() {
            min_cos = min_cos.min(dot3(dirs[i], dirs[j]).clamp(-1.0, 1.0));
        }
    }
    min_cos.acos().to_degrees()
}

/// Blinn-Phong directional basis function $\phi(n, v; l_s, p) = \max(n \cdot \mathrm{unit}(v + l_s), 0)^p$.
#[inline]
pub(crate) fn blinn_phong_lobe(
    normal: [f64; 3],
    view_dir: [f64; 3],
    light_dir: [f64; 3],
    exp: f64,
) -> f64 {
    let hx = view_dir[0] + light_dir[0];
    let hy = view_dir[1] + light_dir[1];
    let hz = view_dir[2] + light_dir[2];
    let hlen = (hx * hx + hy * hy + hz * hz).sqrt();
    if hlen <= 1e-12 {
        return 0.0;
    }
    let ndoth = ((normal[0] * hx + normal[1] * hy + normal[2] * hz) / hlen).max(0.0);
    ndoth.powf(exp)
}

/// Exact scale-invariant ridge-regularized non-negative 2-variable least squares:
/// $\min_{a \ge 0, b \ge 0} \sum_t w_t (a + b \phi_t - y_t)^2 + \lambda_s (\sum_t w_t) b^2$.
#[inline]
fn solve_2x2_nnls_ridge(s00: f64, s01: f64, s11: f64, r0: f64, r1: f64) -> (f64, f64) {
    if !(s00 > 1e-15 && s00.is_finite()) {
        return (0.0, 0.0);
    }
    let det = s00 * s11 - s01 * s01;
    let scale = s00 * s11;
    if det > 1e-15 * scale && det.is_finite() {
        let a = (s11 * r0 - s01 * r1) / det;
        let b = (s00 * r1 - s01 * r0) / det;
        if a >= 0.0 && b >= 0.0 && a.is_finite() && b.is_finite() {
            return (a, b);
        }
    }
    let a1 = (r0 / s00).max(0.0);
    let e1 = 0.5 * s00 * a1 * a1 - r0 * a1;
    let b2 = if s11 > 1e-15 * s00 && s11.is_finite() {
        (r1 / s11).max(0.0)
    } else {
        0.0
    };
    let e2 = 0.5 * s11 * b2 * b2 - r1 * b2;
    if e1 <= e2 {
        (a1, 0.0)
    } else {
        (0.0, b2)
    }
}

/// Per-texel Rank-2 fit including effective Huber precision and metric so `anisotropy` and
/// `precision` stay in the same natural-parameter family after specular separation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rank2TexelFit {
    pub(crate) base: [f64; 3],
    pub(crate) spec: [f64; 3],
    pub(crate) precision: f64,
    pub(crate) residual_rms: f64,
    pub(crate) metric: [f64; 3],
}

/// Fit per-texel Rank-2 `(base, spec)` over **all** `samples` (stack fast-path up to 64, heap
/// fallback above 64) via ridge-NNLS + 1 Huber IRLS refinement pass.
pub(crate) fn fit_texel_rank2_nnls(
    samples: &[TexelSample],
    light_dir: [f64; 3],
    exp: f64,
) -> Rank2TexelFit {
    let mut stack_phis = [0.0f64; 64];
    let mut stack_w = [0.0f64; 64];
    let mut heap_phis = Vec::new();
    let mut heap_w = Vec::new();
    let (phis, eff_w): (&mut [f64], &mut [f64]) = if samples.len() <= 64 {
        (
            &mut stack_phis[..samples.len()],
            &mut stack_w[..samples.len()],
        )
    } else {
        heap_phis.resize(samples.len(), 0.0);
        heap_w.resize(samples.len(), 0.0);
        (&mut heap_phis, &mut heap_w)
    };
    fit_texel_rank2_inner(samples, light_dir, exp, phis, eff_w)
}

fn fit_texel_rank2_inner(
    samples: &[TexelSample],
    light_dir: [f64; 3],
    exp: f64,
    phis: &mut [f64],
    eff_w: &mut [f64],
) -> Rank2TexelFit {
    const SPEC_RIDGE: f64 = 1e-3;
    const HUBER_DELTA: f64 = 0.08;
    let n = samples.len();
    for (i, s) in samples.iter().enumerate() {
        phis[i] = blinn_phong_lobe(s.normal, s.view_dir, light_dir, exp);
        eff_w[i] = s.weight;
    }

    let mut base = [0.0f64; 3];
    let mut spec = [0.0f64; 3];
    let mut precision = 0.0f64;
    for pass in 0..2 {
        let mut s00 = 0.0f64;
        let mut s01 = 0.0f64;
        let mut s11 = 0.0f64;
        let mut r0 = [0.0f64; 3];
        let mut r1 = [0.0f64; 3];
        for (i, s) in samples.iter().enumerate() {
            let w = eff_w[i];
            let p = phis[i];
            s00 += w;
            s01 += w * p;
            s11 += w * p * p;
            for ch in 0..3 {
                r0[ch] += w * s.rgb[ch];
                r1[ch] += w * p * s.rgb[ch];
            }
        }
        if pass == 1 && !(s00 > 1e-15 && s00.is_finite()) {
            // Keep pass-0 fit and raw weights rather than blacking out the texel.
            for (i, s) in samples.iter().enumerate() {
                eff_w[i] = s.weight;
            }
            break;
        }
        precision = s00;
        let s11_reg = s11 + SPEC_RIDGE * s00;
        for ch in 0..3 {
            let (a, b) = solve_2x2_nnls_ridge(s00, s01, s11_reg, r0[ch], r1[ch]);
            base[ch] = a;
            spec[ch] = b;
        }
        if pass == 0 && n >= 4 {
            for (i, s) in samples.iter().enumerate() {
                let p = phis[i];
                let mut err2 = 0.0f64;
                for ch in 0..3 {
                    let d = s.rgb[ch] - (base[ch] + spec[ch] * p);
                    err2 += d * d;
                }
                let r = err2.sqrt();
                let huber = if r > HUBER_DELTA {
                    HUBER_DELTA / r
                } else {
                    1.0
                };
                eff_w[i] = s.weight * huber;
            }
        }
    }

    let mut err2_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut metric = [0.0f64; 3];
    for (i, s) in samples.iter().enumerate() {
        let p = phis[i];
        let mut e2 = 0.0;
        for ch in 0..3 {
            let d = s.rgb[ch] - (base[ch] + spec[ch] * p);
            e2 += d * d;
        }
        err2_sum += s.weight * e2;
        w_sum += s.weight;
        let ew = eff_w[i];
        metric[0] += ew * s.metric[0];
        metric[1] += ew * s.metric[1];
        metric[2] += ew * s.metric[2];
    }
    let residual_rms = if w_sum > 1e-15 {
        (err2_sum / w_sum).max(0.0).sqrt()
    } else {
        0.0
    };
    Rank2TexelFit {
        base,
        spec,
        precision,
        residual_rms,
        metric,
    }
}

/// Optimize global specular direction `l_s` and Blinn-Phong exponent `p` on active high-variance
/// texels; returns `None` if Rank-2 fails to reduce reconstruction MSE by at least 25%.
pub(crate) fn fit_global_specular_lobe(
    probe_samples: &[Vec<TexelSample>],
    init_dir: [f64; 3],
) -> Option<([f64; 3], f64)> {
    if probe_samples.len() < 12 {
        return None;
    }
    let mut mse1_num = 0.0f64;
    let mut mse_den = 0.0f64;
    for samples in probe_samples {
        let mut w_sum = 0.0f64;
        let mut mean = [0.0f64; 3];
        for s in samples {
            w_sum += s.weight;
            for ch in 0..3 {
                mean[ch] += s.weight * s.rgb[ch];
            }
        }
        if w_sum <= 1e-15 {
            continue;
        }
        for m in &mut mean {
            *m /= w_sum;
        }
        for s in samples {
            let mut e2 = 0.0;
            for ch in 0..3 {
                let d = s.rgb[ch] - mean[ch];
                e2 += d * d;
            }
            mse1_num += s.weight * e2;
            mse_den += s.weight;
        }
    }
    if mse_den <= 1e-15 || mse1_num <= 1e-9 {
        return None;
    }
    let mse1 = mse1_num / mse_den;

    let eval_mse = |dir: [f64; 3], exp: f64| -> f64 {
        let mut num = 0.0f64;
        for samples in probe_samples {
            let fit = fit_texel_rank2_nnls(samples, dir, exp);
            for s in samples {
                let phi = blinn_phong_lobe(s.normal, s.view_dir, dir, exp);
                let mut e2 = 0.0;
                for ch in 0..3 {
                    let d = s.rgb[ch] - (fit.base[ch] + fit.spec[ch] * phi);
                    e2 += d * d;
                }
                num += s.weight * e2;
            }
        }
        num / mse_den
    };

    const CANDIDATE_EXPS: [f64; 8] = [8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0];
    let mut best_dir = unit3(init_dir);
    let mut best_exp = 24.0;
    let mut best_mse = f64::INFINITY;
    for &exp in &CANDIDATE_EXPS {
        let m = eval_mse(best_dir, exp);
        if m < best_mse {
            best_mse = m;
            best_exp = exp;
        }
    }

    for &step_deg in &[6.0f64, 2.0f64] {
        let step_rad = step_deg.to_radians();
        let ref_axis = if best_dir[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let t1 = unit3(cross3(best_dir, ref_axis));
        let t2 = unit3(cross3(best_dir, t1));
        let offsets = [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            (FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
            (-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            (-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
        ];
        let mut improved_dir = best_dir;
        for (a, b) in offsets {
            let cand = unit3([
                best_dir[0] + step_rad * (a * t1[0] + b * t2[0]),
                best_dir[1] + step_rad * (a * t1[1] + b * t2[1]),
                best_dir[2] + step_rad * (a * t1[2] + b * t2[2]),
            ]);
            let m = eval_mse(cand, best_exp);
            if m < best_mse {
                best_mse = m;
                improved_dir = cand;
            }
        }
        best_dir = improved_dir;
        for &exp in &CANDIDATE_EXPS {
            let m = eval_mse(best_dir, exp);
            if m < best_mse {
                best_mse = m;
                best_exp = exp;
            }
        }
    }

    if best_mse < 0.75 * mse1 {
        Some((best_dir, best_exp))
    } else {
        None
    }
}

/// Evaluate the Rank-2 view-dependent projection atlas at normalized UV `(u, v) ∈ [0, 1]²` for
/// world-space unit surface normal `normal_world` and unit camera view direction `view_dir_world`
/// (pointing from surface point toward camera eye).
///
/// Uses `filled_linear_rgb` when present (seam-gutter extended preview), otherwise raw
/// `linear_rgb`. Returns `[0.0; 3]` for empty/mismatched buffers or non-finite UV coordinates.
pub fn evaluate_rank2_atlas(
    baked: &ProjectionResult,
    u: f64,
    v: f64,
    normal_world: [f64; 3],
    view_dir_world: [f64; 3],
) -> [f32; 3] {
    if !(u.is_finite() && v.is_finite()) {
        return [0.0; 3];
    }
    let aw = baked.width as usize;
    let ah = baked.height as usize;
    let Some(npix) = aw.checked_mul(ah) else {
        return [0.0; 3];
    };
    let base_buf = baked
        .filled_linear_rgb
        .as_deref()
        .unwrap_or(&baked.linear_rgb);
    if npix == 0 || base_buf.len() != npix {
        return [0.0; 3];
    }
    let fx = (u * aw as f64 - 0.5).clamp(0.0, (aw - 1) as f64);
    let fy = (v * ah as f64 - 0.5).clamp(0.0, (ah - 1) as f64);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(aw - 1);
    let y1 = (y0 + 1).min(ah - 1);
    let wx = (fx - x0 as f64) as f32;
    let wy = (fy - y0 as f64) as f32;

    let b00 = base_buf[y0 * aw + x0];
    let b10 = base_buf[y0 * aw + x1];
    let b01 = base_buf[y1 * aw + x0];
    let b11 = base_buf[y1 * aw + x1];
    let mut rgb = [0, 1, 2].map(|ch| {
        let top = b00[ch] * (1.0 - wx) + b10[ch] * wx;
        let bot = b01[ch] * (1.0 - wx) + b11[ch] * wx;
        top * (1.0 - wy) + bot * wy
    });

    let spec_bytes = npix.checked_mul(3);
    if let Some(spec_u8) = &baked.specular_rgb_u8
        && baked.specular_gain > 0.0
        && baked.specular_exponent > 0.0
        && baked.specular_gain.is_finite()
        && baked.specular_exponent.is_finite()
        && Some(spec_u8.len()) == spec_bytes
    {
        let mut n = unit3(normal_world);
        let vd = unit3(view_dir_world);
        if dot3(n, vd) < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        let h_raw = [
            vd[0] + baked.specular_dir_world[0],
            vd[1] + baked.specular_dir_world[1],
            vd[2] + baked.specular_dir_world[2],
        ];
        let h_len = norm3(h_raw);
        if h_len > 1e-9 && h_len.is_finite() {
            let h = [h_raw[0] / h_len, h_raw[1] / h_len, h_raw[2] / h_len];
            let ndoth = dot3(n, h).max(0.0);
            let lobe = (ndoth.powf(baked.specular_exponent) * baked.specular_gain) as f32;
            if lobe > 0.0 && lobe.is_finite() {
                let lut = &*SRGB_TO_LINEAR_LUT;
                let s_at = |x: usize, y: usize| {
                    let o = (y * aw + x) * 3;
                    [
                        lut[spec_u8[o] as usize],
                        lut[spec_u8[o + 1] as usize],
                        lut[spec_u8[o + 2] as usize],
                    ]
                };
                let s00 = s_at(x0, y0);
                let s10 = s_at(x1, y0);
                let s01 = s_at(x0, y1);
                let s11 = s_at(x1, y1);
                for ch in 0..3 {
                    let top = s00[ch] * (1.0 - wx) + s10[ch] * wx;
                    let bot = s01[ch] * (1.0 - wx) + s11[ch] * wx;
                    rgb[ch] += (top * (1.0 - wy) + bot * wy) * lobe;
                }
            }
        }
    }
    rgb
}
