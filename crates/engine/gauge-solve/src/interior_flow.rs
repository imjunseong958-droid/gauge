//! Zero-model visible-surface material-point pullback dense optical-flow & photometric
//! brightness-constancy adjoints for breaking silhouette-only self-occlusion (limb crossing in
//! front of torso, in-place textured rotation on arbitrary polygon density meshes).
//!
//! Instead of sampling sparse mesh vertices (which sit mostly on silhouette rims for low-poly
//! boxes/cylinders/capsules and suffer from rim flow bleed), we rasterize frame `k - 1` into a
//! software triangle+depth buffer and extract strictly interior visible material points
//! $\xi = (t_i, b_0, b_1, b_2)$ on a stride-2 pixel grid with perspective-correct barycentric
//! weights. Each anchor carries its exact observed dense optical flow (pyramidal
//! Charbonnier-IRLS variational Horn-Schunck with Sherman-Morrison updates + forward-backward
//! occlusion consistency × texture confidence) and locally normalized photometric value, and
//! backpropagates residuals through `d(pi(X_xi)) / d(theta)` to the triangle's 3 vertices.

use crate::adjoint_fit::AdjointCamera;

/// Dense 2D optical flow field with forward-backward + texture epistemic confidence.
#[derive(Clone, Debug)]
pub struct DenseFlowField {
    pub width: usize,
    pub height: usize,
    pub u: Vec<f32>,
    pub v: Vec<f32>,
    /// Combined forward-backward consistency × texture gradient strength in `[0, 1]`.
    pub conf: Vec<f32>,
}

impl DenseFlowField {
    #[inline]
    pub fn sample(&self, u_px: f64, v_px: f64) -> Option<(f64, f64, f64)> {
        if self.width < 2 || self.height < 2 || !u_px.is_finite() || !v_px.is_finite() {
            return None;
        }
        let needed = self.width.checked_mul(self.height)?;
        if self.u.len() < needed || self.v.len() < needed || self.conf.len() < needed {
            return None;
        }
        let x = u_px - 0.5;
        let y = v_px - 0.5;
        if x < 0.0 || y < 0.0 || x >= (self.width - 1) as f64 || y >= (self.height - 1) as f64 {
            return None;
        }
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let fx = x - x0 as f64;
        let fy = y - y0 as f64;
        let bilerp = |buf: &[f32]| -> f64 {
            let r0 = y0 * self.width + x0;
            let r1 = r0 + self.width;
            let top = f64::from(buf[r0]) + (f64::from(buf[r0 + 1]) - f64::from(buf[r0])) * fx;
            let bot = f64::from(buf[r1]) + (f64::from(buf[r1 + 1]) - f64::from(buf[r1])) * fx;
            top + (bot - top) * fy
        };
        let res = (bilerp(&self.u), bilerp(&self.v), bilerp(&self.conf));
        (res.0.is_finite() && res.1.is_finite() && res.2.is_finite()).then_some(res)
    }
}

/// Locally zero-mean, unit-variance Gaussian-smoothed luma field (illumination-invariant and
/// $C^1$ bilinearly differentiable for sub-pixel photometric brightness-constancy pullback).
#[derive(Clone, Debug)]
pub struct NormalizedLuma {
    pub width: usize,
    pub height: usize,
    pub vals: Vec<f32>,
}

impl NormalizedLuma {
    /// Build an illumination-invariant, $C^1$-smooth mesoscale photometric field by applying
    /// 2-pass Gaussian smoothing ($\sigma \approx 1.4\text{ px}$ for a wide differentiable basin)
    /// followed by O(1)-per-pixel integral-image `13x13` local mean/std normalization (which
    /// cancels regional lighting/exposure shifts while preserving limb-vs-torso & fur contrast).
    pub fn from_luma(luma: &[f32], w: usize, h: usize) -> Self {
        let Some(total) = w.checked_mul(h) else {
            return Self {
                width: 0,
                height: 0,
                vals: Vec::new(),
            };
        };
        if total == 0 || luma.len() < total {
            return Self {
                width: 0,
                height: 0,
                vals: Vec::new(),
            };
        }
        let blurred = blur_3x3(&blur_3x3(luma, w, h), w, h);
        let sw = w + 1;
        let Some(sat_len) = sw.checked_mul(h + 1) else {
            return Self {
                width: 0,
                height: 0,
                vals: Vec::new(),
            };
        };
        let mut sat = vec![0.0f64; sat_len];
        let mut sat2 = vec![0.0f64; sat_len];
        for y in 0..h {
            let mut row_s = 0.0f64;
            let mut row_s2 = 0.0f64;
            let r_in = y * w;
            let r_prev = y * sw;
            let r_cur = (y + 1) * sw;
            for x in 0..w {
                let raw = blurred[r_in + x];
                let v = if raw.is_finite() { f64::from(raw) } else { 0.0 };
                row_s += v;
                row_s2 += v * v;
                sat[r_cur + x + 1] = sat[r_prev + x + 1] + row_s;
                sat2[r_cur + x + 1] = sat2[r_prev + x + 1] + row_s2;
            }
        }
        let mut vals = vec![0.0f32; total];
        const RAD: usize = 6;
        for y in 0..h {
            let y0 = y.saturating_sub(RAD);
            let y1 = (y + RAD + 1).min(h);
            for x in 0..w {
                let x0 = x.saturating_sub(RAD);
                let x1 = (x + RAD + 1).min(w);
                let cnt = ((y1 - y0) * (x1 - x0)).max(1) as f64;
                let s =
                    sat[y1 * sw + x1] - sat[y0 * sw + x1] - sat[y1 * sw + x0] + sat[y0 * sw + x0];
                let s2 = sat2[y1 * sw + x1] - sat2[y0 * sw + x1] - sat2[y1 * sw + x0]
                    + sat2[y0 * sw + x0];
                let mu = s / cnt;
                let var = (s2 / cnt - mu * mu).max(0.0);
                let denom = (var + 0.05 * 0.05).sqrt();
                let raw = blurred[y * w + x];
                let center = if raw.is_finite() { f64::from(raw) } else { mu };
                let norm = (center - mu) / denom;
                vals[y * w + x] = if norm.is_finite() {
                    norm.clamp(-3.0, 3.0) as f32
                } else {
                    0.0
                };
            }
        }
        Self {
            width: w,
            height: h,
            vals,
        }
    }

    /// Exact bilinear sample `(value, d/du, d/dv)` at pixel coordinates `(u_px, v_px)` matching
    /// `AdjointCamera::project` (`pixel (0, 0)` center sits at `(0.5, 0.5)`).
    #[inline]
    pub fn sample_with_grad(&self, u_px: f64, v_px: f64) -> Option<(f64, f64, f64)> {
        if self.width < 2 || self.height < 2 || !u_px.is_finite() || !v_px.is_finite() {
            return None;
        }
        let needed = self.width.checked_mul(self.height)?;
        if self.vals.len() < needed {
            return None;
        }
        let x = u_px - 0.5;
        let y = v_px - 0.5;
        if x < 0.0 || y < 0.0 || x >= (self.width - 1) as f64 || y >= (self.height - 1) as f64 {
            return None;
        }
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let fx = x - x0 as f64;
        let fy = y - y0 as f64;
        let r0 = y0 * self.width + x0;
        let r1 = r0 + self.width;
        let v00 = f64::from(self.vals[r0]);
        let v10 = f64::from(self.vals[r0 + 1]);
        let v01 = f64::from(self.vals[r1]);
        let v11 = f64::from(self.vals[r1 + 1]);
        if !(v00.is_finite() && v10.is_finite() && v01.is_finite() && v11.is_finite()) {
            return None;
        }
        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        let val = top + (bot - top) * fy;
        let du = (1.0 - fy) * (v10 - v00) + fy * (v11 - v01);
        let dv = (1.0 - fx) * (v01 - v00) + fx * (v11 - v10);
        (val.is_finite() && du.is_finite() && dv.is_finite()).then_some((val, du, dv))
    }
}

/// Precomputed zero-model dense flow + illumination-normalized luma pair between consecutive
/// keyframes `(k - 1, k)`.
#[derive(Clone, Debug)]
pub struct InteriorMotionPair {
    pub flow: DenseFlowField,
    pub prev_luma: NormalizedLuma,
    pub cur_luma: NormalizedLuma,
    pub prev_mask: Vec<bool>,
}

impl InteriorMotionPair {
    pub fn build(
        prev_luma_raw: &[f32],
        cur_luma_raw: &[f32],
        prev_mask: Vec<bool>,
        w: usize,
        h: usize,
    ) -> Option<Self> {
        if w < 16
            || h < 16
            || prev_luma_raw.len() != w * h
            || cur_luma_raw.len() != w * h
            || prev_mask.len() != w * h
        {
            return None;
        }
        let flow = compute_dense_flow_pyr(prev_luma_raw, cur_luma_raw, w, h);
        let prev_luma = NormalizedLuma::from_luma(prev_luma_raw, w, h);
        let cur_luma = NormalizedLuma::from_luma(cur_luma_raw, w, h);
        Some(Self {
            flow,
            prev_luma,
            cur_luma,
            prev_mask,
        })
    }
}

/// One strictly interior visible material point on the triangulated surface at frame `k - 1`,
/// indexed by vertex indices + exact perspective-correct barycentric coordinates.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceAnchor {
    pub verts: [u32; 3],
    pub bw: [f64; 3],
    pub p0: [f64; 2],
    pub u_obs: f64,
    pub v_obs: f64,
    pub i0: f64,
    pub weight: f64,
}

/// Previous-keyframe visible interior material-point cache used as Lagrangian anchor for frame `k`.
pub struct InteriorPrevState<'a> {
    pub anchors: Vec<SurfaceAnchor>,
    pub pair: &'a InteriorMotionPair,
    pub lambda_flow: f64,
    pub lambda_photo: f64,
}

impl<'a> InteriorPrevState<'a> {
    /// Rasterize frame `k - 1` (`prev_world_verts`, `triangles`, `prev_cam`) and sample strictly
    /// interior visible material points (excluding outer silhouette pixels where background flow
    /// bleeds in) with exact perspective-correct barycentric coordinates.
    pub fn build(
        prev_world_verts: &[[f64; 3]],
        triangles: &[[u32; 3]],
        prev_cam: &AdjointCamera,
        pair: &'a InteriorMotionPair,
        lambda_flow: f64,
        lambda_photo: f64,
    ) -> Self {
        let anchors = sample_visible_surface_anchors(prev_world_verts, triangles, prev_cam, pair);
        Self {
            anchors,
            pair,
            lambda_flow,
            lambda_photo,
        }
    }
}

/// Output of visible-surface material-point pullback flow + photometric adjoint evaluation.
#[derive(Clone, Debug)]
pub struct InteriorAdjointEval {
    pub energy: f64,
    pub grad: Vec<f64>,
    pub active_samples: usize,
    pub mean_flow_err_px: f64,
}

pub(crate) use gauge_track::homography_motion::luma_01;
pub use gauge_track::homography_motion::rgba_to_luma_01;

fn sample_visible_surface_anchors(
    world_verts: &[[f64; 3]],
    triangles: &[[u32; 3]],
    cam: &AdjointCamera,
    pair: &InteriorMotionPair,
) -> Vec<SurfaceAnchor> {
    let (w, h) = (cam.width, cam.height);
    if w < 8 || h < 8 || pair.flow.width != w || pair.flow.height != h {
        return Vec::new();
    }
    let proj: Vec<Option<[f64; 3]>> = world_verts.iter().map(|&p| cam.project(p)).collect();

    const NO_TRI: u32 = gauge_raster::zbuf::NO_TRI;
    let (_zbuf, tbuf) = gauge_raster::zbuf::rasterize_zbuf_with_tri_id(&proj, triangles, w, h);

    // Sample strictly interior visible surface points on a stride-2 grid (>= 2 px inside outer
    // silhouette so stationary silhouette-edge flow never contaminates surface motion).
    let mut anchors = Vec::with_capacity(512);
    for y in (2..(h - 2)).step_by(2) {
        let row = y * w;
        for x in (2..(w - 2)).step_by(2) {
            let idx = row + x;
            let ti = tbuf[idx];
            if ti == NO_TRI || !pair.prev_mask[idx] {
                continue;
            }
            // Require a 2-pixel interior margin away from background silhouette boundaries.
            if tbuf[idx - 1] == NO_TRI
                || tbuf[idx + 1] == NO_TRI
                || tbuf[idx - w] == NO_TRI
                || tbuf[idx + w] == NO_TRI
                || tbuf[idx - 2] == NO_TRI
                || tbuf[idx + 2] == NO_TRI
                || tbuf[idx - 2 * w] == NO_TRI
                || tbuf[idx + 2 * w] == NO_TRI
            {
                continue;
            }
            let u_px = x as f64 + 0.5;
            let v_px = y as f64 + 0.5;
            let Some((u_obs, v_obs, weight)) = pair.flow.sample(u_px, v_px) else {
                continue;
            };
            if weight < 0.04 {
                continue;
            }
            let Some((i0, _, _)) = pair.prev_luma.sample_with_grad(u_px, v_px) else {
                continue;
            };

            let [ia, ib, ic] = triangles[ti as usize];
            let (Some(pa), Some(pb), Some(pc)) =
                (proj[ia as usize], proj[ib as usize], proj[ic as usize])
            else {
                continue;
            };
            let area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
            if area.abs() < 1e-8 {
                continue;
            }
            let inv_area = 1.0 / area;
            let w0 = (((pc[0] - pb[0]) * (v_px - pb[1]) - (pc[1] - pb[1]) * (u_px - pb[0]))
                * inv_area)
                .max(0.0);
            let w1 = (((pa[0] - pc[0]) * (v_px - pc[1]) - (pa[1] - pc[1]) * (u_px - pc[0]))
                * inv_area)
                .max(0.0);
            let w2 = (1.0 - w0 - w1).max(0.0);
            let pw0 = w0 / pa[2].max(1e-6);
            let pw1 = w1 / pb[2].max(1e-6);
            let pw2 = w2 / pc[2].max(1e-6);
            let pw_sum = pw0 + pw1 + pw2;
            if pw_sum <= 1e-12 {
                continue;
            }
            anchors.push(SurfaceAnchor {
                verts: [ia, ib, ic],
                bw: [pw0 / pw_sum, pw1 / pw_sum, pw2 / pw_sum],
                p0: [u_px, v_px],
                u_obs,
                v_obs,
                i0,
                weight,
            });
        }
    }
    anchors
}

fn blur_3x3(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let Some(total) = w.checked_mul(h) else {
        return Vec::new();
    };
    if total == 0 || src.len() < total {
        return Vec::new();
    }
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    let mut tmp = vec![0.0f32; total];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            tmp[row + x] = 0.25 * finite(src[row + xm])
                + 0.5 * finite(src[row + x])
                + 0.25 * finite(src[row + xp]);
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let ym = y.saturating_sub(1) * w;
        let y0 = y * w;
        let yp = (y + 1).min(h - 1) * w;
        for x in 0..w {
            out[y0 + x] = 0.25 * tmp[ym + x] + 0.5 * tmp[y0 + x] + 0.25 * tmp[yp + x];
        }
    }
    out
}

/// The pyramid a dense flow is solved down: how an image is blurred before it is halved, how
/// many levels there are at most, and the shortest side a level may have and still be halved.
///
/// The linearised data term holds for about a pixel of motion, so a motion of `d` pixels needs
/// `1 + log2(d)` levels to be about a pixel at the coarsest (Brox et al., ECCV 2004). A level
/// halved after one `[1 2 1]` pass keeps texture between a quarter and half its sampling rate
/// strong enough to alias, and then shows the solver a pattern that moves another way than the
/// image does: about a pixel of blur per octave is what Sun, Roth and Black (CVPR 2010) use.
/// That blur also runs a small thing's motion into what is behind it, so which pyramid is right
/// is for the reader of the flow to say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlowPyramid {
    /// `[1 2 1]` passes each way before an image is halved: three are a sigma of about 1.2 px.
    pub blurs: usize,
    pub levels: usize,
    pub least_side: usize,
}

impl FlowPyramid {
    /// For motion of a few pixels with its fine structure kept, as a surface's own flow inside
    /// its outline is read ([`InteriorMotionPair`]): a 160x120 frame gets three levels, to 40x30.
    pub const STOCK: Self = Self {
        blurs: 1,
        levels: 3,
        least_side: 20,
    };
    /// For the motion of a whole frame, up to about a tenth of its width, where what is read of
    /// the flow is a few numbers fitted to all of it: a 160x120 frame gets five levels, to 10x7.
    pub const WIDE: Self = Self {
        blurs: 3,
        levels: 6,
        least_side: 8,
    };
}

fn downsample_2x(src: &[f32], w: usize, h: usize, blurs: usize) -> (Vec<f32>, usize, usize) {
    let mut smoothed = blur_3x3(src, w, h);
    for _ in 1..blurs {
        smoothed = blur_3x3(&smoothed, w, h);
    }
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0.0f32; nw * nh];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            out[y * nw + x] = 0.25
                * (smoothed[sy0 * w + sx0]
                    + smoothed[sy0 * w + sx1]
                    + smoothed[sy1 * w + sx0]
                    + smoothed[sy1 * w + sx1]);
        }
    }
    (out, nw, nh)
}

#[inline]
fn sample_clamped_f32(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let xc = x.clamp(0.0, (w - 1) as f32);
    let yc = y.clamp(0.0, (h - 1) as f32);
    let x0 = xc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = xc - x0 as f32;
    let fy = yc - y0 as f32;
    let v00 = img[y0 * w + x0];
    let v10 = img[y0 * w + x1];
    let v01 = img[y1 * w + x0];
    let v11 = img[y1 * w + x1];
    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}

/// One-directional pyramidal Charbonnier-IRLS variational Horn-Schunck dense optical flow
/// using exact closed-form Sherman-Morrison per-pixel updates.
fn solve_flow_one_way(
    luma_a: &[f32],
    luma_b: &[f32],
    w: usize,
    h: usize,
    pyramid: FlowPyramid,
) -> (Vec<f32>, Vec<f32>) {
    let mut pyr_a = vec![(blur_3x3(luma_a, w, h), w, h)];
    let mut pyr_b = vec![(blur_3x3(luma_b, w, h), w, h)];
    for _ in 1..pyramid.levels {
        let (ref pa, pw, ph) = pyr_a[pyr_a.len() - 1];
        let (ref pb, _, _) = pyr_b[pyr_b.len() - 1];
        if pw < pyramid.least_side || ph < pyramid.least_side {
            break;
        }
        pyr_a.push(downsample_2x(pa, pw, ph, pyramid.blurs));
        pyr_b.push(downsample_2x(pb, pw, ph, pyramid.blurs));
    }

    let n_lvl = pyr_a.len();
    let (_, cw, ch) = pyr_a[n_lvl - 1];
    let mut u = vec![0.0f32; cw * ch];
    let mut v = vec![0.0f32; cw * ch];
    const ALPHA: f32 = 0.022;
    const EPS2: f32 = 0.015 * 0.015;
    const INV_2SIG_EDGE2: f32 = 1.0 / (2.0 * 0.065 * 0.065);

    for lvl in (0..n_lvl).rev() {
        let (ref ia, lw, lh) = pyr_a[lvl];
        let (ref ib, _, _) = pyr_b[lvl];
        let alpha_lvl = ALPHA;
        let sweeps = 12usize;
        if lvl + 1 < n_lvl {
            let (_, pw, ph) = pyr_a[lvl + 1];
            let mut nu = vec![0.0f32; lw * lh];
            let mut nv = vec![0.0f32; lw * lh];
            let sx = pw as f32 / lw as f32;
            let sy = ph as f32 / lh as f32;
            let mul_x = lw as f32 / pw as f32;
            let mul_y = lh as f32 / ph as f32;
            for y in 0..lh {
                let py = (y as f32 + 0.5) * sy - 0.5;
                let row = y * lw;
                for x in 0..lw {
                    let px = (x as f32 + 0.5) * sx - 0.5;
                    nu[row + x] = sample_clamped_f32(&u, pw, ph, px, py) * mul_x;
                    nv[row + x] = sample_clamped_f32(&v, pw, ph, px, py) * mul_y;
                }
            }
            u = nu;
            v = nv;
        }

        // Precompute anisotropic Perona-Malik edge-stopping conductivity weights on 4-neighbors
        // so sharp object/limb boundaries do NOT bleed background/torso motion across edges.
        let mut gl = vec![1.0f32; lw * lh];
        let mut gr = vec![1.0f32; lw * lh];
        let mut gu_w = vec![1.0f32; lw * lh];
        let mut gd = vec![1.0f32; lw * lh];
        for y in 1..(lh - 1) {
            let row = y * lw;
            for x in 1..(lw - 1) {
                let idx = row + x;
                let c = ia[idx];
                let d_l = c - ia[idx - 1];
                let d_r = c - ia[idx + 1];
                let d_u = c - ia[idx - lw];
                let d_d = c - ia[idx + lw];
                gl[idx] = (-d_l * d_l * INV_2SIG_EDGE2).exp().max(0.02);
                gr[idx] = (-d_r * d_r * INV_2SIG_EDGE2).exp().max(0.02);
                gu_w[idx] = (-d_u * d_u * INV_2SIG_EDGE2).exp().max(0.02);
                gd[idx] = (-d_d * d_d * INV_2SIG_EDGE2).exp().max(0.02);
            }
        }

        let max_disp = 0.35 * (lw.max(lh) as f32);
        let mut ix_buf = vec![0.0f32; lw * lh];
        let mut iy_buf = vec![0.0f32; lw * lh];
        let mut it_buf = vec![0.0f32; lw * lh];
        let mut u0 = vec![0.0f32; lw * lh];
        let mut v0 = vec![0.0f32; lw * lh];

        for _warp in 0..4 {
            u0.copy_from_slice(&u);
            v0.copy_from_slice(&v);
            for y in 0..lh {
                let row = y * lw;
                let yf = y as f32;
                for x in 0..lw {
                    let idx = row + x;
                    let wx = x as f32 + u0[idx];
                    let wy = yf + v0[idx];
                    let ib_w = sample_clamped_f32(ib, lw, lh, wx, wy);
                    it_buf[idx] = ib_w - ia[idx];
                    ix_buf[idx] = 0.5
                        * (sample_clamped_f32(ib, lw, lh, wx + 1.0, wy)
                            - sample_clamped_f32(ib, lw, lh, wx - 1.0, wy));
                    iy_buf[idx] = 0.5
                        * (sample_clamped_f32(ib, lw, lh, wx, wy + 1.0)
                            - sample_clamped_f32(ib, lw, lh, wx, wy - 1.0));
                }
            }

            for _iter in 0..sweeps {
                for y in 1..(lh - 1) {
                    let row = y * lw;
                    for x in 1..(lw - 1) {
                        let idx = row + x;
                        let wl = gl[idx];
                        let wr = gr[idx];
                        let wu = gu_w[idx];
                        let wd = gd[idx];
                        let wsum = wl + wr + wu + wd;
                        let inv_w = 1.0 / wsum;
                        let u_bar = (wl * u[idx - 1]
                            + wr * u[idx + 1]
                            + wu * u[idx - lw]
                            + wd * u[idx + lw])
                            * inv_w;
                        let v_bar = (wl * v[idx - 1]
                            + wr * v[idx + 1]
                            + wu * v[idx - lw]
                            + wd * v[idx + lw])
                            * inv_w;
                        let ix = ix_buf[idx];
                        let iy = iy_buf[idx];
                        let du0 = u[idx] - u0[idx];
                        let dv0 = v[idx] - v0[idx];
                        let res_cur = it_buf[idx] + ix * du0 + iy * dv0;
                        let psi = 1.0 / (res_cur * res_cur + EPS2).sqrt();
                        let res_bar = it_buf[idx] + ix * (u_bar - u0[idx]) + iy * (v_bar - v0[idx]);
                        let alpha_eff = 0.25 * alpha_lvl * wsum;
                        let denom = alpha_eff + psi * (ix * ix + iy * iy);
                        let step = (psi * res_bar) / denom;
                        u[idx] = (u_bar - ix * step).clamp(-max_disp, max_disp);
                        v[idx] = (v_bar - iy * step).clamp(-max_disp, max_disp);
                    }
                }
            }
            for x in 0..lw {
                u[x] = u[lw + x];
                v[x] = v[lw + x];
                u[(lh - 1) * lw + x] = u[(lh - 2) * lw + x];
                v[(lh - 1) * lw + x] = v[(lh - 2) * lw + x];
            }
            for y in 0..lh {
                let row = y * lw;
                u[row] = u[row + 1];
                v[row] = v[row + 1];
                u[row + lw - 1] = u[row + lw - 2];
                v[row + lw - 1] = v[row + lw - 2];
            }
        }
    }
    (u, v)
}

/// Compute bidirectional dense pyramidal optical flow and epistemic confidence
/// (`forward-backward occlusion consistency × texture gradient energy`), down the pyramid a
/// surface's own flow is read through ([`FlowPyramid::STOCK`]).
pub fn compute_dense_flow_pyr(
    luma_a: &[f32],
    luma_b: &[f32],
    w: usize,
    h: usize,
) -> DenseFlowField {
    compute_dense_flow_with(luma_a, luma_b, w, h, FlowPyramid::STOCK)
}

/// [`compute_dense_flow_pyr`] down the `pyramid` its reader asks for.
pub fn compute_dense_flow_with(
    luma_a: &[f32],
    luma_b: &[f32],
    w: usize,
    h: usize,
    pyramid: FlowPyramid,
) -> DenseFlowField {
    let (uf, vf) = solve_flow_one_way(luma_a, luma_b, w, h, pyramid);
    let (ub, vb) = solve_flow_one_way(luma_b, luma_a, w, h, pyramid);
    let smooth_a = blur_3x3(luma_a, w, h);

    let mut conf = vec![0.0f32; w * h];
    let inv_2sig2 = 1.0 / (2.0 * 1.5f32 * 1.5f32);
    let tau2 = 0.035f32 * 0.035f32;

    for y in 1..(h - 1) {
        let row = y * w;
        let yf = y as f32;
        for x in 1..(w - 1) {
            let idx = row + x;
            let fx = uf[idx];
            let fy = vf[idx];
            let qx = x as f32 + fx;
            let qy = yf + fy;
            if qx < 0.0 || qy < 0.0 || qx >= (w - 1) as f32 || qy >= (h - 1) as f32 {
                continue;
            }
            let bx = sample_clamped_f32(&ub, w, h, qx, qy);
            let by = sample_clamped_f32(&vb, w, h, qx, qy);
            let fb_err2 = (fx + bx) * (fx + bx) + (fy + by) * (fy + by);
            let c_fb = (-fb_err2 * inv_2sig2).exp();

            let gx = 0.5 * (smooth_a[idx + 1] - smooth_a[idx - 1]);
            let gy = 0.5 * (smooth_a[idx + w] - smooth_a[idx - w]);
            let g2 = gx * gx + gy * gy;
            let c_tex = g2 / (g2 + tau2);
            conf[idx] = c_fb * c_tex;
        }
    }

    DenseFlowField {
        width: w,
        height: h,
        u: uf,
        v: vf,
        conf,
    }
}

/// Evaluate exact analytical visible-surface material-point pullback optical-flow + normalized
/// photometric brightness-constancy energy and gradient `dE / dtheta` for all `n_params`.
pub fn eval_interior_motion_adjoint(
    prev: &InteriorPrevState<'_>,
    world_verts: &[[f64; 3]],
    dverts_dtheta: &[[f64; 3]],
    n_params: usize,
    cam: &AdjointCamera,
    cur_zbuf: &[f64],
) -> InteriorAdjointEval {
    eval_interior_motion_adjoint_scaled(
        prev,
        world_verts,
        dverts_dtheta,
        n_params,
        cam,
        cur_zbuf,
        [1.0, 1.0],
    )
}

/// Reverse-mode vertex-adjoint version of [`eval_interior_motion_adjoint_scaled`] that
/// accumulates `dE_interior / d(world_verts[vi])` directly into `g_vert_out` without requiring
/// a dense `V * n_params` vertex Jacobian matrix.
pub(crate) fn eval_interior_motion_vertex_adjoints_scaled(
    prev: &InteriorPrevState<'_>,
    world_verts: &[[f64; 3]],
    cam: &AdjointCamera,
    cur_zbuf: &[f64],
    [flow_mul, photo_mul]: [f64; 2],
    g_vert_out: &mut [[f64; 3]],
) -> (f64, usize, f64) {
    let (w, h) = (cam.width, cam.height);
    let lambda_flow = prev.lambda_flow * flow_mul;
    let lambda_photo = prev.lambda_photo * photo_mul;
    if prev.anchors.is_empty()
        || cur_zbuf.len() != w * h
        || prev.pair.flow.width != w
        || prev.pair.flow.height != h
        || (lambda_flow <= 1e-9 && lambda_photo <= 1e-9)
    {
        return (0.0, 0, 0.0);
    }

    let px_scale = (0.08 * h as f64).max(4.0);
    let inv_px_scale = 1.0 / px_scale;
    const DF: f64 = 0.35;
    const DI: f64 = 0.60;

    let mut e_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut flow_err_sum = 0.0f64;
    let mut active_samples = 0usize;
    let mut local_g = vec![[0.0f64; 3]; world_verts.len()];

    let is_visible_cur = |p: [f64; 3]| -> bool {
        let px = p[0].floor() as isize;
        let py = p[1].floor() as isize;
        if px < 1 || py < 1 || px >= (w as isize - 1) || py >= (h as isize - 1) {
            return false;
        }
        let tol = 0.045 * p[2].max(0.1);
        let x0 = (p[0] - 0.5).floor().clamp(0.0, (w - 2) as f64) as usize;
        let y0 = (p[1] - 0.5).floor().clamp(0.0, (h - 2) as f64) as usize;
        let candidates = [
            cur_zbuf[y0 * w + x0],
            cur_zbuf[y0 * w + x0 + 1],
            cur_zbuf[(y0 + 1) * w + x0],
            cur_zbuf[(y0 + 1) * w + x0 + 1],
        ];
        candidates
            .iter()
            .any(|&zb| zb.is_finite() && p[2] <= zb + tol)
    };

    let n_verts = world_verts.len();
    for anchor in &prev.anchors {
        let [ia, ib, ic] = anchor.verts;
        let (va, vb, vc) = (ia as usize, ib as usize, ic as usize);
        if va >= n_verts || vb >= n_verts || vc >= n_verts {
            continue;
        }
        let [bw0, bw1, bw2] = anchor.bw;
        let surf_w = [
            bw0 * world_verts[va][0] + bw1 * world_verts[vb][0] + bw2 * world_verts[vc][0],
            bw0 * world_verts[va][1] + bw1 * world_verts[vb][1] + bw2 * world_verts[vc][1],
            bw0 * world_verts[va][2] + bw1 * world_verts[vb][2] + bw2 * world_verts[vc][2],
        ];
        let Some(p1) = cam.project(surf_w) else {
            continue;
        };
        if !is_visible_cur(p1) {
            continue;
        }
        let Some((du_dx, dv_dx)) = cam.project_jacobian(surf_w) else {
            continue;
        };

        let w_v = anchor.weight;
        let mut e_v = 0.0f64;
        let mut gu = 0.0f64;
        let mut gv = 0.0f64;

        // 1. Multi-scale dense optical-flow pullback residual (large capture basin).
        if lambda_flow > 1e-9 {
            let eu_px = (p1[0] - anchor.p0[0]) - anchor.u_obs;
            let ev_px = (p1[1] - anchor.p0[1]) - anchor.v_obs;
            flow_err_sum += w_v * eu_px.hypot(ev_px);
            let eu = eu_px * inv_px_scale;
            let ev = ev_px * inv_px_scale;
            let denom = (eu * eu + ev * ev + DF * DF).sqrt();
            e_v += lambda_flow * DF * (denom - DF);
            let fac = lambda_flow * (DF / denom) * inv_px_scale;
            gu += fac * eu;
            gv += fac * ev;
        }

        // 2. Illumination-normalized photometric brightness-constancy pullback (sub-pixel lock).
        if lambda_photo > 1e-9
            && let Some((i1, di1_du, di1_dv)) = prev.pair.cur_luma.sample_with_grad(p1[0], p1[1])
        {
            let ri = i1 - anchor.i0;
            let denom_i = (ri * ri + DI * DI).sqrt();
            e_v += lambda_photo * DI * (denom_i - DI);
            let dr = lambda_photo * (DI * ri / denom_i);
            gu += dr * di1_du;
            gv += dr * di1_dv;
        }

        e_sum += w_v * e_v;
        w_sum += w_v;
        active_samples += 1;

        let g_world = [
            w_v * (gu * du_dx[0] + gv * dv_dx[0]),
            w_v * (gu * du_dx[1] + gv * dv_dx[1]),
            w_v * (gu * du_dx[2] + gv * dv_dx[2]),
        ];
        local_g[va][0] += bw0 * g_world[0];
        local_g[va][1] += bw0 * g_world[1];
        local_g[va][2] += bw0 * g_world[2];
        local_g[vb][0] += bw1 * g_world[0];
        local_g[vb][1] += bw1 * g_world[1];
        local_g[vb][2] += bw1 * g_world[2];
        local_g[vc][0] += bw2 * g_world[0];
        local_g[vc][1] += bw2 * g_world[1];
        local_g[vc][2] += bw2 * g_world[2];
    }

    if active_samples == 0 || w_sum <= 1e-9 {
        return (0.0, 0, 0.0);
    }

    let inv_w = 1.0 / w_sum;
    for (dst, src) in g_vert_out.iter_mut().zip(&local_g) {
        dst[0] += src[0] * inv_w;
        dst[1] += src[1] * inv_w;
        dst[2] += src[2] * inv_w;
    }
    (e_sum * inv_w, active_samples, flow_err_sum * inv_w)
}

/// Same as [`eval_interior_motion_adjoint`] with homotopy continuation multipliers
/// `[flow_mul, photo_mul]` so Stage 1 uses wide-basin optical flow and Stage 2 locks onto
/// zero-bias direct mesoscale photometry.
pub fn eval_interior_motion_adjoint_scaled(
    prev: &InteriorPrevState<'_>,
    world_verts: &[[f64; 3]],
    dverts_dtheta: &[[f64; 3]],
    n_params: usize,
    cam: &AdjointCamera,
    cur_zbuf: &[f64],
    scales: [f64; 2],
) -> InteriorAdjointEval {
    let mut g_vert = vec![[0.0f64; 3]; world_verts.len()];
    let (energy, active_samples, mean_flow_err_px) = eval_interior_motion_vertex_adjoints_scaled(
        prev,
        world_verts,
        cam,
        cur_zbuf,
        scales,
        &mut g_vert,
    );
    let mut grad = vec![0.0f64; n_params];
    if active_samples > 0 {
        for (vi, &gv) in g_vert.iter().enumerate() {
            if gv == [0.0, 0.0, 0.0] {
                continue;
            }
            let base = vi * n_params;
            for (k, g_slot) in grad.iter_mut().enumerate().take(n_params) {
                let d = dverts_dtheta[base + k];
                *g_slot += gv[0] * d[0] + gv[1] * d[1] + gv[2] * d[2];
            }
        }
    }
    InteriorAdjointEval {
        energy,
        grad,
        active_samples,
        mean_flow_err_px,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_singleton_truncated_and_nonfinite_samples_return_none() {
        for (w, h) in [(0, 0), (0, 4), (4, 0), (1, 1), (1, 5), (5, 1)] {
            let flow = DenseFlowField {
                width: w,
                height: h,
                u: vec![0.0; w * h],
                v: vec![0.0; w * h],
                conf: vec![1.0; w * h],
            };
            assert!(flow.sample(0.5, 0.5).is_none());
            let luma = NormalizedLuma::from_luma(&vec![0.5; w * h], w, h);
            assert!(luma.sample_with_grad(0.5, 0.5).is_none());
        }
        // Truncated buffers must not panic.
        let bad_flow = DenseFlowField {
            width: 4,
            height: 4,
            u: vec![0.0; 2],
            v: vec![0.0; 16],
            conf: vec![1.0; 16],
        };
        assert!(bad_flow.sample(1.5, 1.5).is_none());
        let bad_luma = NormalizedLuma {
            width: 4,
            height: 4,
            vals: vec![0.0; 3],
        };
        assert!(bad_luma.sample_with_grad(1.5, 1.5).is_none());
        assert_eq!(NormalizedLuma::from_luma(&[0.5; 2], 4, 4).width, 0);

        // Non-finite coordinates return None on valid fields.
        let good = NormalizedLuma::from_luma(&[0.3; 16], 4, 4);
        assert!(good.sample_with_grad(1.5, 1.5).is_some());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(good.sample_with_grad(bad, 1.5).is_none());
            assert!(good.sample_with_grad(1.5, bad).is_none());
        }

        // Single NaN/Inf pixel must not poison the bottom-right integral-image quadrant.
        let mut noisy = vec![0.4f32; 16 * 16];
        noisy[2 * 16 + 2] = f32::NAN;
        noisy[3 * 16 + 5] = f32::INFINITY;
        let norm = NormalizedLuma::from_luma(&noisy, 16, 16);
        assert!(norm.vals.iter().all(|v| v.is_finite()));
        assert!(norm.sample_with_grad(12.5, 12.5).is_some());

        // Manually injected non-finite entry in NormalizedLuma/DenseFlowField returns None.
        let poisoned_luma = NormalizedLuma {
            width: 2,
            height: 2,
            vals: vec![0.0, f32::NAN, 0.0, 0.0],
        };
        assert!(poisoned_luma.sample_with_grad(0.5, 0.5).is_none());
        let poisoned_flow = DenseFlowField {
            width: 2,
            height: 2,
            u: vec![0.0, f32::INFINITY, 0.0, 0.0],
            v: vec![0.0; 4],
            conf: vec![1.0; 4],
        };
        assert!(poisoned_flow.sample(0.5, 0.5).is_none());
    }

    fn hash01(x: i64, y: i64, s: u64) -> f32 {
        let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ s;
        h ^= h >> 29;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 32;
        (h & 0xFF_FFFF) as f32 / 16_777_215.0
    }

    fn value_noise(x: f32, y: f32, cell: f32, s: u64) -> f32 {
        let (gx, gy) = (x / cell, y / cell);
        let (x0, y0) = (gx.floor(), gy.floor());
        let (fx, fy) = (gx - x0, gy - y0);
        let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
        let (i, j) = (x0 as i64, y0 as i64);
        let top = hash01(i, j, s) + (hash01(i + 1, j, s) - hash01(i, j, s)) * sx;
        let bot = hash01(i, j + 1, s) + (hash01(i + 1, j + 1, s) - hash01(i, j + 1, s)) * sx;
        top + (bot - top) * sy
    }

    fn texture(kind: usize, x: f32, y: f32) -> f32 {
        match kind {
            0 => value_noise(x, y, 6.0, 2),
            1 => value_noise(x, y, 3.0, 3),
            2 => {
                0.5 * value_noise(x, y, 24.0, 4)
                    + 0.3 * value_noise(x, y, 6.0, 5)
                    + 0.2 * value_noise(x, y, 2.0, 6)
            }
            _ => value_noise(x, y, 1.0, 7),
        }
    }

    /// Down the wide pyramid a translation of up to about 9% of the frame's width is recovered
    /// to within a pixel, and passes the confidence gate `camera_track` reads the flow through,
    /// on three fifths of the interior or more: whatever the texture's scale, from white noise
    /// to a few pixels a blob to a mix of scales.
    #[test]
    #[ignore = "slow: dense optical interior flow solver"]
    fn a_translation_of_up_to_a_tenth_of_the_frame_is_recovered_within_a_pixel() {
        let (w, h) = (160usize, 120usize);
        let margin = 16usize;
        for kind in 0..4 {
            for (dx, dy) in [(1.5f32, 1.0f32), (7.0, 4.0), (-9.0, 5.0), (14.0, -8.0)] {
                let image = |dx: f32, dy: f32| -> Vec<f32> {
                    (0..w * h)
                        .map(|i| texture(kind, (i % w) as f32 - dx, (i / w) as f32 - dy))
                        .collect()
                };
                let flow = compute_dense_flow_with(
                    &image(0.0, 0.0),
                    &image(dx, dy),
                    w,
                    h,
                    FlowPyramid::WIDE,
                );
                let mut found = 0usize;
                let mut total = 0usize;
                for y in margin..h - margin {
                    for x in margin..w - margin {
                        let i = y * w + x;
                        total += 1;
                        if flow.conf[i] >= 0.12 && (flow.u[i] - dx).hypot(flow.v[i] - dy) < 1.0 {
                            found += 1;
                        }
                    }
                }
                assert!(
                    found * 5 >= total * 3,
                    "texture {kind}, shift ({dx}, {dy}): {found} of {total} interior pixels within a pixel and confident"
                );
            }
        }
    }
}
