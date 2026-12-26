//! Reynolds-Transport Boundary-Integral Adjoint Differentiable Rasterizer & Rigid 3D/4D Fitter.
//!
//! Solves full 7-DoF rigid (`x, y, z, scale, rotate_x, rotate_y, rotation`) and 4D keyframed
//! trajectory inverse graphics problems directly from 2D silhouettes with **zero external ML
//! models** and **one forward render per gradient step**.
//!
//! ## Mathematical Formulation (Reynolds Transport Theorem)
//! Given a target binary silhouette $T \subset \mathbb{R}^2$ with precomputed signed Euclidean
//! Distance Field $\phi(p)$ ($\phi < 0$ inside $T$, $\phi > 0$ outside $T$), minimizing the exact
//! signed-distance area functional over the rendered 3D silhouette $\Omega(\theta)$:
//!
//! $$E(\theta) = \frac{1}{WH} \iint_{\Omega(\theta)} \phi(p)\, dA$$
//!
//! has unique global minimum $\Omega(\theta) = T$ and a wide smooth attraction basin even at zero
//! initial overlap. By the Reynolds Transport Theorem, its exact derivative with respect to ANY
//! continuous scene parameter $\theta_k$ collapses to a 1D integral along the visible outer
//! silhouette boundary $\partial \Omega(\theta)$:
//!
//! $$\frac{\partial E}{\partial \theta_k} = \frac{1}{WH} \oint_{\partial \Omega(\theta)}
//!     \phi(p)\, \left(\frac{\partial p}{\partial \theta_k} \cdot \mathbf{n}_{\text{2D}}(p)\right) ds$$

use std::f64::consts::{PI, TAU};
use std::path::Path;
use std::time::Instant;

use crate::cage_fit::{handles_text, solve_cage_4d, CageJob, CageView, GaugeResidual, HandleDelta};
use crate::homography_motion::{compute_motion_envelope, MotionBackgroundMode};
use crate::interior_flow::{
    eval_interior_motion_adjoint_scaled, rgba_to_luma_01, InteriorMotionPair, InteriorPrevState,
};
use crate::proxy::{
    euclidean_dt, follow_with_recovery, rasterize_outline_mask, BinaryMask, MaskScore,
};
use gauge_geom::glb::{self, json::Named};
use gauge_media::error::{EngineError, Result};
use serde_json::Value;

/// Camera parameters for analytical projection in Gauge frame-height world coordinates
/// (`+X` right, `+Y` down, `+Z` forward into scene; resting camera sits at `(0, 0, -f)`).
#[derive(Clone, Copy, Debug)]
pub struct AdjointCamera {
    pub width: usize,
    pub height: usize,
    pub eye: [f64; 3],
    pub right: [f64; 3],
    pub down: [f64; 3],
    pub forward: [f64; 3],
    /// Focal length in pixels (`height / (2 * tan(fov/2))`).
    pub focal_px: f64,
}

impl AdjointCamera {
    /// Default resting Gauge camera for a canvas `(width, height)` and vertical `fov_deg`.
    /// Matches `gauge_geom::place::Camera::of`: the eye ALWAYS rests at `-distance(RESTING_FOV)`
    /// (`-1.3737...` frame heights) while `focal_px` reflects `fov_deg`.
    pub fn resting(width: usize, height: usize, fov_deg: f64) -> Self {
        let h = height.max(1) as f64;
        let rest_z = gauge_geom::place::Camera::resting_distance_norm();
        let f_norm = 0.5 / (fov_deg.clamp(5.0, 175.0).to_radians() * 0.5).tan();
        Self {
            width: width.max(1),
            height: height.max(1),
            eye: [0.0, 0.0, -rest_z],
            right: [1.0, 0.0, 0.0],
            down: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
            focal_px: f_norm * h,
        }
    }

    /// Construct an `AdjointCamera` matching `gauge_compose::SceneCamera` pixel-for-pixel at
    /// canvas `(width, height)` (supports arbitrary animated `gen=camera` transforms,
    /// `geodesic=true` $SE(3)$ trajectories, and parent rigs).
    pub fn from_scene_camera(sc: gauge_compose::SceneCamera, width: usize, height: usize) -> Self {
        let h = height.max(1) as f64;
        Self {
            width: width.max(1),
            height: height.max(1),
            eye: sc.eye,
            right: sc.right,
            down: sc.down,
            forward: sc.forward,
            focal_px: (sc.focal_norm * h).max(1.0),
        }
    }

    pub fn aspect(&self) -> f64 {
        self.width as f64 / self.height.max(1) as f64
    }

    /// Build the Euclidean $\mathrm{Sim}(3)$ projective viewing-ray scale-depth
    /// [`gauge_geom::gauge::GaugeConnection`] on `[x, y, z, scale]` (generator
    /// `[r_x / aspect, r_y, r_z, scale]` where `r = p - eye`), together with its smooth damping
    /// taper factor `0.85 * min(norm_sq / 1e-12, 1.0)`.
    #[inline]
    pub(super) fn ray_gauge_connection(
        &self,
        cur_x: f64,
        cur_y: f64,
        cur_z: f64,
        cur_s: f64,
    ) -> (gauge_geom::gauge::GaugeConnection, f64) {
        let aspect = self.aspect().max(1e-6);
        let rx = (cur_x * aspect - self.eye[0]) / aspect;
        let ry = cur_y - self.eye[1];
        let rz = cur_z - self.eye[2];
        let norm_sq = rx * rx + ry * ry + rz * rz + cur_s * cur_s;
        if !norm_sq.is_finite() || norm_sq == 0.0 {
            return (gauge_geom::gauge::GaugeConnection::trivial(4), 0.0);
        }
        let gamma = 0.85 * (norm_sq / 1e-12).min(1.0);
        (
            gauge_geom::gauge::GaugeConnection::euclidean(4, [vec![rx, ry, rz, cur_s]]),
            gamma,
        )
    }

    /// Project out the $\mathrm{Sim}(3)$ projective viewing-ray scale-depth nullspace generator
    /// from cotangent gradient `grad[0..4]` with damping `0.85`.
    #[inline]
    pub(super) fn project_gauge_orthogonal(
        &self,
        cur_x: f64,
        cur_y: f64,
        cur_z: f64,
        cur_s: f64,
        grad: &mut [f64],
    ) {
        if grad.len() < 4 {
            return;
        }
        let (conn, gamma) = self.ray_gauge_connection(cur_x, cur_y, cur_z, cur_s);
        conn.project_gradient_damped(grad, gamma);
    }

    /// Project out the $\mathrm{Sim}(3)$ projective viewing-ray scale-depth nullspace generator
    /// from tangent parameter step `step[0..4]` with damping `0.85`.
    #[inline]
    pub(super) fn project_gauge_step_orthogonal(
        &self,
        cur_x: f64,
        cur_y: f64,
        cur_z: f64,
        cur_s: f64,
        step: &mut [f64],
    ) {
        if step.len() < 4 {
            return;
        }
        let (conn, gamma) = self.ray_gauge_connection(cur_x, cur_y, cur_z, cur_s);
        conn.project_step_damped(step, gamma);
    }

    /// Keep world center `(x * aspect, y, z)` strictly in front of the camera (`cz in [cz_lo, cz_hi]`)
    /// by shifting along `self.forward` if needed (handles rotated/translated cameras cleanly).
    #[inline]
    pub(super) fn clamp_forward_depth(&self, cand: &mut [f64], cz_lo: f64, cz_hi: f64) {
        let aspect = self.aspect().max(1e-6);
        let rel = [
            cand[0] * aspect - self.eye[0],
            cand[1] - self.eye[1],
            cand[2] - self.eye[2],
        ];
        let cz = dot3(rel, self.forward);
        if cz < cz_lo {
            let shift = cz_lo - cz;
            cand[0] += (shift * self.forward[0]) / aspect;
            cand[1] += shift * self.forward[1];
            cand[2] += shift * self.forward[2];
        } else if cz > cz_hi {
            let shift = cz_hi - cz;
            cand[0] += (shift * self.forward[0]) / aspect;
            cand[1] += shift * self.forward[1];
            cand[2] += shift * self.forward[2];
        }
    }

    #[inline]
    pub(super) fn forward_depth_of(&self, x_clip: f64, y_clip: f64, z_clip: f64) -> f64 {
        let rel = [
            x_clip * self.aspect() - self.eye[0],
            y_clip - self.eye[1],
            z_clip - self.eye[2],
        ];
        dot3(rel, self.forward)
    }

    /// Project a world point `p` (in Gauge frame-height units) to `(u, v, z_cam)` in pixels.
    #[inline]
    pub fn project(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        let rel = [p[0] - self.eye[0], p[1] - self.eye[1], p[2] - self.eye[2]];
        let cx = dot3(rel, self.right);
        let cy = dot3(rel, self.down);
        let cz = dot3(rel, self.forward);
        if cz <= 1e-4 {
            return None;
        }
        let inv_z = self.focal_px / cz;
        let u = self.width as f64 * 0.5 + cx * inv_z;
        let v = self.height as f64 * 0.5 + cy * inv_z;
        Some([u, v, cz])
    }

    /// Exact perspective projection Jacobian `d(u, v) / dp_world` (2×3 rows) at world point `p`.
    #[inline]
    pub fn project_jacobian(&self, p: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
        let rel = [p[0] - self.eye[0], p[1] - self.eye[1], p[2] - self.eye[2]];
        let cx = dot3(rel, self.right);
        let cy = dot3(rel, self.down);
        let cz = dot3(rel, self.forward);
        if cz <= 1e-4 {
            return None;
        }
        let f_z = self.focal_px / cz;
        let rx_z = cx / cz;
        let ry_z = cy / cz;
        let du = [
            f_z * (self.right[0] - rx_z * self.forward[0]),
            f_z * (self.right[1] - rx_z * self.forward[1]),
            f_z * (self.right[2] - rx_z * self.forward[2]),
        ];
        let dv = [
            f_z * (self.down[0] - ry_z * self.forward[0]),
            f_z * (self.down[1] - ry_z * self.forward[1]),
            f_z * (self.down[2] - ry_z * self.forward[2]),
        ];
        Some((du, dv))
    }
}

/// Image borders where the target subject silhouette is cropped/right-censored (e.g. a presenter
/// behind a desk or a medium shot cropped at mid-thigh). Pixels extending past a censored border
/// are unobserved rather than background.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BorderCensor {
    pub bottom: bool,
    pub top: bool,
    pub left: bool,
    pub right: bool,
}

impl BorderCensor {
    pub fn from_mask(mask: &BinaryMask) -> Self {
        let (w, h) = (mask.width, mask.height);
        if w < 4 || h < 4 {
            return Self::default();
        }
        let Some([x0, y0, x1, y1]) = mask_bbox_norm(mask) else {
            return Self::default();
        };
        let bw_px = ((x1 - x0) * w as f64).max(1.0);
        let bh_px = ((y1 - y0) * h as f64).max(1.0);
        // Check a 4% border band (min 3 px) because polygon-rasterized tracker masks stop 2-4 px
        // inside the exact frame edge on cropped medium/close-up shots.
        let band_y = (h / 25).max(3).min(h);
        let band_x = (w / 25).max(3).min(w);
        let mut bot_cnt = 0usize;
        let mut top_cnt = 0usize;
        for x in 0..w {
            if ((h - band_y)..h).any(|y| mask.fg[y * w + x]) {
                bot_cnt += 1;
            }
            if (0..band_y).any(|y| mask.fg[y * w + x]) {
                top_cnt += 1;
            }
        }
        let mut left_cnt = 0usize;
        let mut right_cnt = 0usize;
        for y in 0..h {
            if (0..band_x).any(|x| mask.fg[y * w + x]) {
                left_cnt += 1;
            }
            if ((w - band_x)..w).any(|x| mask.fg[y * w + x]) {
                right_cnt += 1;
            }
        }
        Self {
            bottom: bot_cnt as f64 >= 0.14 * bw_px && bot_cnt >= 4,
            top: top_cnt as f64 >= 0.14 * bw_px && top_cnt >= 4,
            left: left_cnt as f64 >= 0.14 * bh_px && left_cnt >= 4,
            right: right_cnt as f64 >= 0.14 * bh_px && right_cnt >= 4,
        }
    }

    #[inline]
    pub fn is_censored_point(&self, u: f64, v: f64, w: usize, h: usize) -> bool {
        (self.bottom && v >= h as f64 - 1.5)
            || (self.top && v <= 1.5)
            || (self.left && u <= 1.5)
            || (self.right && u >= w as f64 - 1.5)
    }
}

/// Precomputed exact signed Euclidean Distance Field of a target binary silhouette, optionally
/// paired with an oriented Sobel image-edge distance field for zero-model live-action refinement.
#[derive(Clone, Debug)]
pub struct TargetSdf {
    pub width: usize,
    pub height: usize,
    /// Clamped signed distance in pixels (`< 0` inside target, `> 0` outside target).
    pub phi: Vec<f64>,
    pub mask: BinaryMask,
    /// Borders where the target silhouette is cropped/censored.
    pub censor: BorderCensor,
    /// Optional Euclidean distance to strong Sobel image gradients inside the dilated subject ROI.
    pub edge_dt: Option<Vec<f64>>,
    /// Weight of the boundary edge-distance alignment term (`0.0` when pure SDF).
    pub edge_weight: f64,
    /// Cached uncensored target boundary & EDT for fast symmetric Chamfer scoring.
    score_edges: Vec<bool>,
    score_dt: Vec<f64>,
    target_fg_count: usize,
    target_centroid: Option<[f64; 2]>,
}

impl TargetSdf {
    pub fn from_mask(mask: &BinaryMask) -> Self {
        Self::from_mask_inner(mask, BorderCensor::from_mask(mask), None, 0.0)
    }

    /// Build a combined SDF + zero-model Sobel image-edge distance field from `mask` and an
    /// aligned RGBA frame (`width * height * 4` bytes).
    pub fn from_mask_and_rgba(mask: &BinaryMask, rgba: &[u8], edge_weight: f64) -> Self {
        let censor = BorderCensor::from_mask(mask);
        let edge_dt = if edge_weight > 1e-6 && rgba.len() >= mask.width * mask.height * 4 {
            compute_roi_edge_dt(mask, rgba)
        } else {
            None
        };
        Self::from_mask_inner(mask, censor, edge_dt, edge_weight)
    }

    fn from_mask_inner(
        mask: &BinaryMask,
        censor: BorderCensor,
        edge_dt: Option<Vec<f64>>,
        edge_weight: f64,
    ) -> Self {
        let (w, h) = (mask.width, mask.height);
        // Compute true interior/background boundary while ignoring cropped image borders so a
        // right-censored torso/leg does not hit a spurious distance wall at `y = h - 1`.
        let mut edges = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if !mask.fg[idx] {
                    continue;
                }
                let up = if y == 0 {
                    censor.top
                } else {
                    mask.fg[(y - 1) * w + x]
                };
                let dn = if y + 1 >= h {
                    censor.bottom
                } else {
                    mask.fg[(y + 1) * w + x]
                };
                let lt = if x == 0 {
                    censor.left
                } else {
                    mask.fg[y * w + x - 1]
                };
                let rt = if x + 1 >= w {
                    censor.right
                } else {
                    mask.fg[y * w + x + 1]
                };
                if !(up && dn && lt && rt) {
                    edges[idx] = true;
                }
            }
        }
        let any_edge = edges.iter().any(|&b| b);
        let diag = (w as f64).hypot(h as f64).max(1.0);
        let cap = 0.45 * diag;
        let phi = if !any_edge {
            vec![cap; w * h]
        } else {
            let dt = euclidean_dt(w, h, &edges);
            dt.iter()
                .zip(&mask.fg)
                .map(|(&d, &inside)| {
                    // `edges` marks foreground boundary pixels (`d = 0` inside, `d = 1` on adjacent
                    // outside pixel). Setting inside to `-(d + 0.5)` and outside to `d - 0.5` places
                    // the exact zero level set at the half-pixel crack (`0.5*(-0.5) + 0.5*(+0.5) = 0`),
                    // eliminating the +0.5px inward shrinkage bias on thin limbs.
                    let s = if inside {
                        -(d + 0.5)
                    } else {
                        (d - 0.5).max(0.5)
                    };
                    s.clamp(-cap, cap)
                })
                .collect()
        };
        let target_fg_count = mask.fg.iter().filter(|&&b| b).count();
        let target_centroid = mask.centroid();
        let (score_edges, score_dt) = if target_fg_count == 0 || w == 0 || h == 0 {
            (Vec::new(), Vec::new())
        } else if !censor.top && !censor.bottom && !censor.left && !censor.right {
            let dt = euclidean_dt(w, h, &edges);
            (edges, dt)
        } else {
            let te = mask.boundary();
            let dt = euclidean_dt(w, h, &te);
            (te, dt)
        };
        Self {
            width: w,
            height: h,
            phi,
            mask: mask.clone(),
            censor,
            edge_dt,
            edge_weight,
            score_edges,
            score_dt,
            target_fg_count,
            target_centroid,
        }
    }

    /// Score `proxy` against `self.mask`, reusing precomputed target boundary/EDT. When
    /// `require_chamfer` is false and `iou <= 0.965`, skips the proxy 2D EDT completely.
    pub(super) fn score_mask(&self, proxy: &BinaryMask, require_chamfer: bool) -> MaskScore {
        let (w, h) = (proxy.width, proxy.height);
        if w != self.width || h != self.height || w == 0 || h == 0 {
            return MaskScore {
                iou: 0.0,
                precision: 0.0,
                recall: 0.0,
                chamfer: 1.0,
                centroid_off: 1.0,
            };
        }
        let (mut inter, mut p_cnt) = (0usize, 0usize);
        let t_cnt = self.target_fg_count;
        for (&p, &t) in proxy.fg.iter().zip(&self.mask.fg) {
            if p {
                p_cnt += 1;
                if t {
                    inter += 1;
                }
            }
        }
        let union = p_cnt + t_cnt - inter;
        let iou = if union == 0 {
            1.0
        } else {
            inter as f64 / union as f64
        };
        let precision = if p_cnt == 0 {
            if t_cnt == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            inter as f64 / p_cnt as f64
        };
        let recall = if t_cnt == 0 {
            if p_cnt == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            inter as f64 / t_cnt as f64
        };
        let centroid_off = match (proxy.centroid(), self.target_centroid) {
            (Some(a), Some(b)) => (a[0] - b[0]).hypot(a[1] - b[1]),
            (None, None) => 0.0,
            _ => 1.0,
        };
        let diag = (w as f64).hypot(h as f64).max(1.0);
        let chamfer = if p_cnt == 0 && t_cnt == 0 {
            0.0
        } else if p_cnt == 0 || t_cnt == 0 || (!require_chamfer && iou <= 0.965) {
            1.0
        } else {
            let pe = proxy.boundary();
            let dt_p = euclidean_dt(w, h, &pe);
            let dir = |edges: &[bool], dt: &[f64]| -> f64 {
                let (mut s, mut n) = (0.0, 0usize);
                for (&is_e, &d) in edges.iter().zip(dt) {
                    if is_e {
                        s += d.min(diag);
                        n += 1;
                    }
                }
                if n == 0 {
                    0.0
                } else {
                    s / (n as f64 * diag)
                }
            };
            0.5 * (dir(&pe, &self.score_dt) + dir(&self.score_edges, &dt_p))
        };
        MaskScore {
            iou,
            precision,
            recall,
            chamfer,
            centroid_off,
        }
    }

    /// Bilinearly sample the signed distance field at subpixel coordinates `(u, v)`.
    #[inline]
    pub fn sample(&self, u: f64, v: f64) -> f64 {
        sample_grid(&self.phi, self.width, self.height, u, v)
    }

    /// Sample the optional Sobel edge distance field and its spatial gradient `(val, d/du, d/dv)`.
    #[inline]
    pub fn sample_edge_with_grad(&self, u: f64, v: f64) -> Option<(f64, f64, f64)> {
        let grid = self.edge_dt.as_ref()?;
        let val = sample_grid(grid, self.width, self.height, u, v);
        let du = 0.5
            * (sample_grid(grid, self.width, self.height, u + 1.0, v)
                - sample_grid(grid, self.width, self.height, u - 1.0, v));
        let dv = 0.5
            * (sample_grid(grid, self.width, self.height, u, v + 1.0)
                - sample_grid(grid, self.width, self.height, u, v - 1.0));
        Some((val, du, dv))
    }
}

#[inline]
fn sample_grid(grid: &[f64], width: usize, height: usize, u: f64, v: f64) -> f64 {
    let x = (u - 0.5).clamp(0.0, (width.saturating_sub(1)) as f64);
    let y = (v - 0.5).clamp(0.0, (height.saturating_sub(1)) as f64);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = x - x0 as f64;
    let ty = y - y0 as f64;
    let p00 = grid[y0 * width + x0];
    let p10 = grid[y0 * width + x1];
    let p01 = grid[y1 * width + x0];
    let p11 = grid[y1 * width + x1];
    let top = p00 + tx * (p10 - p00);
    let bot = p01 + tx * (p11 - p01);
    top + ty * (bot - top)
}

/// Build an `O(WH)` Euclidean distance field to strong Sobel image gradients inside the dilated
/// mask bounding box (zero external ML models).
fn compute_roi_edge_dt(mask: &BinaryMask, rgba: &[u8]) -> Option<Vec<f64>> {
    let (w, h) = (mask.width, mask.height);
    if w < 6 || h < 6 || rgba.len() < w * h * 4 {
        return None;
    }
    let bbox = mask_bbox_norm(mask)?;
    let pad_x = (0.18 * (bbox[2] - bbox[0])).max(0.06);
    let pad_y = (0.18 * (bbox[3] - bbox[1])).max(0.06);
    let rx0 = (((bbox[0] - pad_x).clamp(0.0, 1.0)) * w as f64).floor() as usize;
    let ry0 = (((bbox[1] - pad_y).clamp(0.0, 1.0)) * h as f64).floor() as usize;
    let rx1 = ((((bbox[2] + pad_x).clamp(0.0, 1.0)) * w as f64).ceil() as usize).min(w);
    let ry1 = ((((bbox[3] + pad_y).clamp(0.0, 1.0)) * h as f64).ceil() as usize).min(h);
    if rx1 <= rx0 + 2 || ry1 <= ry0 + 2 {
        return None;
    }
    let mut lum = vec![0.0f64; w * h];
    for (slot, px) in lum.iter_mut().zip(rgba.as_chunks::<4>().0) {
        *slot = 0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
    }
    let mut mags = vec![0.0f64; w * h];
    let mut roi_vals: Vec<f64> = Vec::with_capacity((rx1 - rx0) * (ry1 - ry0));
    for y in ry0.max(1)..ry1.min(h - 1) {
        for x in rx0.max(1)..rx1.min(w - 1) {
            let gx = -lum[(y - 1) * w + x - 1] + lum[(y - 1) * w + x + 1]
                - 2.0 * lum[y * w + x - 1]
                + 2.0 * lum[y * w + x + 1]
                - lum[(y + 1) * w + x - 1]
                + lum[(y + 1) * w + x + 1];
            let gy =
                -lum[(y - 1) * w + x - 1] - 2.0 * lum[(y - 1) * w + x] - lum[(y - 1) * w + x + 1]
                    + lum[(y + 1) * w + x - 1]
                    + 2.0 * lum[(y + 1) * w + x]
                    + lum[(y + 1) * w + x + 1];
            let m = gx.hypot(gy);
            mags[y * w + x] = m;
            roi_vals.push(m);
        }
    }
    if roi_vals.len() < 16 {
        return None;
    }
    roi_vals.sort_by(|a, b| a.total_cmp(b));
    let thresh = roi_vals[(roi_vals.len() * 82) / 100].max(28.0);
    let mut feats = vec![false; w * h];
    let mut count = 0usize;
    for y in ry0.max(1)..ry1.min(h - 1) {
        for x in rx0.max(1)..rx1.min(w - 1) {
            if mags[y * w + x] >= thresh {
                feats[y * w + x] = true;
                count += 1;
            }
        }
    }
    if count < 8 {
        return None;
    }
    let cap = 12.0;
    let dt: Vec<f64> = euclidean_dt(w, h, &feats)
        .into_iter()
        .map(|d| d.min(cap))
        .collect();
    Some(dt)
}

/// Normalized local mesh ready for fast analytical transformation and Reynolds boundary integration.
#[derive(Clone, Debug)]
pub struct LocalMesh {
    /// Vertices in Gauge clip-local space (`+X` right, `+Y` down, `+Z` away from viewer),
    /// centered at bbox middle and normalized to unit height (`tall = 1.0`, matching `mesh::fit`).
    pub points: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// The cage a file's skin gives it, where it has one the fit can bend
    /// ([`crate::cage_fit`]): none for a proxy, a mesh with no skin, or a skin that
    /// is not a cage.
    pub skin: Option<CageSkin>,
}

/// The cage of a skinned mesh: K handles, each a joint resting at its anchor, and for every
/// vertex the handles that move it and how much each (what a file's `JOINTS_0` / `WEIGHTS_0`
/// say, as the renderer reads them).
#[derive(Clone, Debug)]
pub struct CageSkin {
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    /// Where each handle rests, in the mesh's own normalized axes ([`LocalMesh::points`]).
    pub anchors: Vec<[f64; 3]>,
    /// What the file calls each handle's node.
    pub names: Vec<String>,
}

/// `raw` about the middle of its box and one unit tall, as `gauge-compose`'s `mesh::fit` places a
/// mesh, with that middle and how tall it was.
fn normalized_to_unit_height(raw: &[[f64; 3]]) -> (Vec<[f64; 3]>, [f64; 3], f64) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in raw {
        for ax in 0..3 {
            lo[ax] = lo[ax].min(p[ax]);
            hi[ax] = hi[ax].max(p[ax]);
        }
    }
    let mid = [
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ];
    let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let tall = if size[1] > 1e-12 {
        size[1]
    } else {
        size[0].max(size[2]).max(1e-12)
    };
    let points: Vec<[f64; 3]> = raw
        .iter()
        .map(|p| {
            [
                (p[0] - mid[0]) / tall,
                (p[1] - mid[1]) / tall,
                (p[2] - mid[2]) / tall,
            ]
        })
        .collect();
    (points, mid, tall)
}

impl LocalMesh {
    /// Normalize raw vertices in Gauge clip-local space (`+X` right, `+Y` down, `+Z` away)
    /// into a centered, unit-height [`LocalMesh`] matching `gauge-compose`'s `mesh::fit`.
    pub fn from_gauge_tris(raw: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Self> {
        if raw.is_empty() || triangles.is_empty() {
            return Err(EngineError::msg("cannot run adjoint fit on an empty mesh"));
        }
        let (points, _, _) = normalized_to_unit_height(raw);
        Ok(Self {
            points,
            triangles: triangles.to_vec(),
            skin: None,
        })
    }

    /// [`Self::from_gauge_tris`] of a skinned mesh, with its cage: `anchors` are where the
    /// handles rest in the same raw Gauge axes as `raw`, and are normalized with it.
    pub fn from_gauge_cage(
        raw: &[[f64; 3]],
        triangles: &[[u32; 3]],
        joints: Vec<[u16; 4]>,
        weights: Vec<[f32; 4]>,
        anchors: &[[f64; 3]],
        names: Vec<String>,
    ) -> Result<Self> {
        if raw.is_empty() || triangles.is_empty() {
            return Err(EngineError::msg("cannot run adjoint fit on an empty mesh"));
        }
        if joints.len() != raw.len() || weights.len() != raw.len() || names.len() != anchors.len() {
            return Err(EngineError::msg(
                "a cage needs joints and weights for every vertex and a name for every handle",
            ));
        }
        let (points, mid, tall) = normalized_to_unit_height(raw);
        let anchors = anchors
            .iter()
            .map(|a| {
                [
                    (a[0] - mid[0]) / tall,
                    (a[1] - mid[1]) / tall,
                    (a[2] - mid[2]) / tall,
                ]
            })
            .collect();
        Ok(Self {
            points,
            triangles: triangles.to_vec(),
            skin: Some(CageSkin {
                joints,
                weights,
                anchors,
                names,
            }),
        })
    }

    /// Build a minimal built-in `gen=mesh@1` atomic seed (`box`, `sphere`, `tube`, `grid`, `line`)
    /// matching `gauge-compose`'s clip-local silhouettes for 7-DoF rigid adjoint fitting.
    pub fn proxy(kind: &str, w: f64, h: f64, l: f64) -> Result<Self> {
        let mut pts: Vec<[f64; 3]> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        match kind {
            "sphere" => push_proxy_ellipsoid(&mut pts, &mut tris, [w, h, l], 24, 14),
            "tube" => push_proxy_cylinder(&mut pts, &mut tris, [w, h, l], 24),
            _ => push_proxy_box(&mut pts, &mut tris, [0.0; 3], [w, h, l]),
        }
        Self::from_gauge_tris(&pts, &tris)
    }

    /// Spatial quantized vertex-clustering proxy LOD (Rossignac-Borrel) for fast silhouette
    /// Reynolds-Transport fitting: reduces high-polygon meshes (`> max_tris`, e.g. 8k-38k
    /// triangles) to `<= max_tris` silhouette-preserving triangles in ~1 ms while leaving compact
    /// meshes (`<= max_tris`) untouched.
    ///
    /// A cage goes with it: a cluster's vertex takes the mean of its members' weights, cut to
    /// its four largest and brought back to a sum of one, as a skin's weights are. The
    /// handles and their anchors are the file's, so a pose fitted on the LOD is a pose of the
    /// full mesh; what differs is the surface between cluster centres, where the full mesh
    /// keeps every vertex's own weights.
    pub fn decimate_for_fit(&self, max_tris: usize) -> Self {
        if self.triangles.len() <= max_tris || max_tris < 64 {
            return self.clone();
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &self.points {
            for ax in 0..3 {
                lo[ax] = lo[ax].min(p[ax]);
                hi[ax] = hi[ax].max(p[ax]);
            }
        }
        let span = [
            (hi[0] - lo[0]).max(1e-6),
            (hi[1] - lo[1]).max(1e-6),
            (hi[2] - lo[2]).max(1e-6),
        ];
        // Pick spatial clustering resolution so surface cells ~ 0.6 * max_tris triangles.
        let mut grid = ((max_tris as f64 / 3.2).sqrt().round() as usize).clamp(8, 32);
        let mut best = self.clone();
        for _ in 0..3 {
            let mut cell_map: std::collections::HashMap<(i32, i32, i32), usize> =
                std::collections::HashMap::with_capacity(self.points.len() / 2);
            let mut acc_pos: Vec<[f64; 3]> = Vec::new();
            let mut acc_cnt: Vec<u32> = Vec::new();
            let mut remap = vec![0u32; self.points.len()];

            let gf = grid as f64;
            for (vi, p) in self.points.iter().enumerate() {
                let key = (
                    (((p[0] - lo[0]) / span[0]) * gf).floor() as i32,
                    (((p[1] - lo[1]) / span[1]) * gf).floor() as i32,
                    (((p[2] - lo[2]) / span[2]) * gf).floor() as i32,
                );
                let cid = *cell_map.entry(key).or_insert_with(|| {
                    let id = acc_pos.len();
                    acc_pos.push([0.0; 3]);
                    acc_cnt.push(0);
                    id
                });
                acc_pos[cid][0] += p[0];
                acc_pos[cid][1] += p[1];
                acc_pos[cid][2] += p[2];
                acc_cnt[cid] += 1;
                remap[vi] = cid as u32;
            }
            let skin = self
                .skin
                .as_ref()
                .map(|skin| skin.clustered(&remap, &acc_cnt));
            let points: Vec<[f64; 3]> = acc_pos
                .into_iter()
                .zip(acc_cnt)
                .map(|(s, c)| {
                    let inv = 1.0 / f64::from(c.max(1));
                    [s[0] * inv, s[1] * inv, s[2] * inv]
                })
                .collect();

            let mut seen_tris: std::collections::HashSet<[u32; 3]> =
                std::collections::HashSet::with_capacity(max_tris);
            let mut triangles = Vec::with_capacity(max_tris);
            for &[a, b, c] in &self.triangles {
                let ra = remap[a as usize];
                let rb = remap[b as usize];
                let rc = remap[c as usize];
                if ra == rb || rb == rc || rc == ra {
                    continue;
                }
                let mut key = [ra, rb, rc];
                key.sort_unstable();
                if seen_tris.insert(key) {
                    triangles.push([ra, rb, rc]);
                }
            }
            if !triangles.is_empty() {
                best = Self {
                    points,
                    triangles,
                    skin,
                };
                if best.triangles.len() <= max_tris {
                    break;
                }
            }
            grid = (grid * 3 / 4).max(6);
        }
        best
    }
}

impl CageSkin {
    /// The cage of the mesh whose vertex `v` went into cluster `remap[v]`, one of `clusters`:
    /// each cluster's weights are the sum of its members' (the mean, but for a factor the
    /// renormalization takes out), cut to the four largest and brought to a sum of one.
    fn clustered(&self, remap: &[u32], clusters: &[u32]) -> Self {
        let k = self.anchors.len();
        let mut sums = vec![0.0f64; clusters.len() * k];
        for (vi, &cluster) in remap.iter().enumerate() {
            let (Some(joints), Some(weights)) = (self.joints.get(vi), self.weights.get(vi)) else {
                continue;
            };
            for (joint, weight) in joints.iter().zip(weights) {
                if (*joint as usize) < k {
                    sums[cluster as usize * k + *joint as usize] += f64::from(*weight);
                }
            }
        }
        let mut joints = Vec::with_capacity(clusters.len());
        let mut weights = Vec::with_capacity(clusters.len());
        for row in sums.chunks(k.max(1)).take(clusters.len()) {
            let mut order: Vec<usize> = (0..row.len()).filter(|&j| row[j] > 0.0).collect();
            // The heaviest first, and of two as heavy the lower handle, so the cut is one answer.
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            order.truncate(4);
            let all: f64 = order.iter().map(|&j| row[j]).sum();
            let (mut js, mut ws) = ([0u16; 4], [0.0f32; 4]);
            for (slot, &j) in order.iter().enumerate() {
                js[slot] = j as u16;
                ws[slot] = (row[j] / all) as f32;
            }
            joints.push(js);
            weights.push(ws);
        }
        joints.resize(clusters.len(), [0; 4]);
        weights.resize(clusters.len(), [0.0; 4]);
        Self {
            joints,
            weights,
            anchors: self.anchors.clone(),
            names: self.names.clone(),
        }
    }
}

#[inline]
pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(super) fn mat3_mul_vec(cols: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        cols[0][0] * v[0] + cols[1][0] * v[1] + cols[2][0] * v[2],
        cols[0][1] * v[0] + cols[1][1] * v[1] + cols[2][1] * v[2],
        cols[0][2] * v[0] + cols[1][2] * v[1] + cols[2][2] * v[2],
    ]
}

#[inline]
pub(super) fn mat3_transpose_mul_vec(cols: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(cols[0], v), dot3(cols[1], v), dot3(cols[2], v)]
}

/// Apply Gauge's exact rotation order: roll `rz` (about Z), pitch `rx` (about X), yaw `ry` (about Y).
pub(super) fn gauge_rotate(p: [f64; 3], rx: f64, ry: f64, rz: f64) -> [f64; 3] {
    let m = gauge_geom::place::axes_turned(rx, ry, rz);
    mat3_mul_vec(&m, p)
}

/// Result of one Reynolds-Transport forward + boundary-integral adjoint pass.
pub struct ReynoldsEval {
    pub energy: f64,
    pub grad: Vec<f64>,
    pub mask: BinaryMask,
    pub score: MaskScore,
    /// Per-pixel camera-space depth buffer (`f64::INFINITY` on background), reused directly by
    /// visible-surface interior optical-flow & photometric pullback adjoints at zero extra cost.
    pub zbuf: Vec<f64>,
}

/// Fast depth-only software rasterization returning the per-pixel camera-space depth buffer
/// `zbuf` (`w * h`), used to establish frame `k - 1` surface visibility for interior pullback.
pub fn rasterize_zbuf(
    world_verts: &[[f64; 3]],
    triangles: &[[u32; 3]],
    cam: &AdjointCamera,
) -> Vec<f64> {
    let proj: Vec<Option<[f64; 3]>> = world_verts.iter().map(|&p| cam.project(p)).collect();
    gauge_raster::zbuf::rasterize_zbuf_f64(&proj, triangles, cam.width, cam.height)
}

/// Reverse-mode Reynolds-Transport boundary-integral evaluator returning per-vertex world-space
/// adjoints `g_vert[vi] = dE / d(world_verts[vi])`. Each boundary pixel does O(1) work instead
/// of O(n_params), allowing sparse contraction against rigid + skinned degrees of freedom without
/// ever allocating a dense `V * n_params` Jacobian matrix.
pub(super) fn eval_reynolds_vertex_adjoints(
    world_verts: &[[f64; 3]],
    triangles: &[[u32; 3]],
    cam: &AdjointCamera,
    target: &TargetSdf,
    require_chamfer: bool,
) -> (f64, Vec<[f64; 3]>, BinaryMask, MaskScore, Vec<f64>) {
    let (w, h) = (cam.width, cam.height);
    let wh = (w * h).max(1);
    let proj: Vec<Option<[f64; 3]>> = world_verts.iter().map(|&p| cam.project(p)).collect();

    // 1. Software z-buffer rasterization keeping winning triangle ID per pixel.
    const NO_TRI: u32 = gauge_raster::zbuf::NO_TRI;
    let (zbuf, tbuf) = gauge_raster::zbuf::rasterize_zbuf_with_tri_id(&proj, triangles, w, h);

    // 2. Exact SDF area integral E_sdf(theta) and rendered mask.
    let mut fg = vec![false; wh];
    let mut energy_sum = 0.0;
    for i in 0..wh {
        if tbuf[i] != NO_TRI {
            fg[i] = true;
            energy_sum += target.phi[i];
        }
    }
    let norm = 1.0 / wh as f64;
    let mask = BinaryMask {
        width: w,
        height: h,
        fg,
    };
    let score = target.score_mask(&mask, require_chamfer);

    // 3. Exact Discrete-Divergence / Reynolds-Transport Pixel-Boundary Integrator accumulated
    //    into per-vertex world adjoints `g_vert` in O(1) per boundary pixel.
    let mut g_vert = vec![[0.0f64; 3]; world_verts.len()];
    let mut edge_energy_sum = 0.0;
    const DIRS: [(isize, isize); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let ti = tbuf[row + x];
            if ti == NO_TRI {
                continue;
            }
            // Fast skip for interior pixels (only ~5-10% of foreground pixels touch background).
            let mut active_n = [false; 4];
            let mut any_bg = false;
            for (di, &(dx, dy)) in DIRS.iter().enumerate() {
                let nx_i = x as isize + dx;
                let ny_i = y as isize + dy;
                let bg = nx_i < 0
                    || ny_i < 0
                    || nx_i >= w as isize
                    || ny_i >= h as isize
                    || tbuf[ny_i as usize * w + nx_i as usize] == NO_TRI;
                if bg {
                    active_n[di] = true;
                    any_bg = true;
                }
            }
            if !any_bg {
                continue;
            }

            let [ia, ib, ic] = triangles[ti as usize];
            let (va, vb, vc) = (ia as usize, ib as usize, ic as usize);
            let (Some(pa), Some(pb), Some(pc)) = (proj[va], proj[vb], proj[vc]) else {
                continue;
            };
            let area = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
            if area.abs() < 1e-8 {
                continue;
            }
            let inv_area = 1.0 / area;
            let px_c = x as f64 + 0.5;
            let py_c = y as f64 + 0.5;
            let w0 = (((pc[0] - pb[0]) * (py_c - pb[1]) - (pc[1] - pb[1]) * (px_c - pb[0]))
                * inv_area)
                .max(0.0);
            let w1 = (((pa[0] - pc[0]) * (py_c - pc[1]) - (pa[1] - pc[1]) * (px_c - pc[0]))
                * inv_area)
                .max(0.0);
            let w2 = (1.0 - w0 - w1).max(0.0);
            // Perspective-correct barycentric weights matching step 1's `1/z` interpolation.
            let pw0 = w0 / pa[2].max(1e-6);
            let pw1 = w1 / pb[2].max(1e-6);
            let pw2 = w2 / pc[2].max(1e-6);
            let pw_sum = pw0 + pw1 + pw2;
            if pw_sum <= 1e-12 {
                continue;
            }
            let (bw0, bw1, bw2) = (pw0 / pw_sum, pw1 / pw_sum, pw2 / pw_sum);
            let surf_w = [
                bw0 * world_verts[va][0] + bw1 * world_verts[vb][0] + bw2 * world_verts[vc][0],
                bw0 * world_verts[va][1] + bw1 * world_verts[vb][1] + bw2 * world_verts[vc][1],
                bw0 * world_verts[va][2] + bw1 * world_verts[vb][2] + bw2 * world_verts[vc][2],
            ];
            let Some((du_dx, dv_dx)) = cam.project_jacobian(surf_w) else {
                continue;
            };

            let mut g_world = [0.0f64; 3];
            let mut has_contrib = false;
            for (di, &(dx, dy)) in DIRS.iter().enumerate() {
                if !active_n[di] {
                    continue;
                }
                let nx = dx as f64;
                let ny = dy as f64;
                let su = px_c + 0.5 * nx;
                let sv = py_c + 0.5 * ny;
                if target.censor.is_censored_point(su, sv, w, h) {
                    continue;
                }
                let phi_s = target.sample(su, sv);
                let mut coeff = norm * phi_s;
                // Optional zero-model Sobel image-edge alignment force:
                // E_edge = alpha * (1/WH) * oint psi_edge(p) ds
                if target.edge_weight > 1e-6
                    && let Some((psi_val, dpsi_u, dpsi_v)) = target.sample_edge_with_grad(su, sv)
                {
                    edge_energy_sum += psi_val;
                    coeff += norm * target.edge_weight * (dpsi_u * nx + dpsi_v * ny);
                }
                g_world[0] += coeff * (nx * du_dx[0] + ny * dv_dx[0]);
                g_world[1] += coeff * (nx * du_dx[1] + ny * dv_dx[1]);
                g_world[2] += coeff * (nx * du_dx[2] + ny * dv_dx[2]);
                has_contrib = true;
            }
            if !has_contrib {
                continue;
            }

            g_vert[va][0] += bw0 * g_world[0];
            g_vert[va][1] += bw0 * g_world[1];
            g_vert[va][2] += bw0 * g_world[2];
            g_vert[vb][0] += bw1 * g_world[0];
            g_vert[vb][1] += bw1 * g_world[1];
            g_vert[vb][2] += bw1 * g_world[2];
            g_vert[vc][0] += bw2 * g_world[0];
            g_vert[vc][1] += bw2 * g_world[1];
            g_vert[vc][2] += bw2 * g_world[2];
        }
    }

    let energy = (energy_sum + target.edge_weight * edge_energy_sum) * norm;
    (energy, g_vert, mask, score, zbuf)
}

/// Rasterize `world_verts`/`triangles` through `cam`, evaluate the exact SDF area energy
/// `E = (1/WH) * sum_{p in Omega} phi(p)`, and compute exact analytical Reynolds Transport
/// boundary-integral gradients `dE / dtheta` for all `n_params` parameters in one pass.
///
/// `dverts_dtheta` stores per-vertex world-space derivatives flattened as
/// `dverts_dtheta[vi * n_params + k] = d(world_verts[vi]) / d(theta_k)`.
pub fn eval_reynolds_adjoint(
    world_verts: &[[f64; 3]],
    dverts_dtheta: &[[f64; 3]],
    n_params: usize,
    triangles: &[[u32; 3]],
    cam: &AdjointCamera,
    target: &TargetSdf,
) -> ReynoldsEval {
    let (energy, g_vert, mask, score, zbuf) =
        eval_reynolds_vertex_adjoints(world_verts, triangles, cam, target, true);
    let mut grad = vec![0.0; n_params];
    for (vi, &gv) in g_vert.iter().enumerate() {
        if gv == [0.0, 0.0, 0.0] {
            continue;
        }
        let base = vi * n_params;
        for (k, g_slot) in grad.iter_mut().enumerate().take(n_params) {
            *g_slot += dot3(gv, dverts_dtheta[base + k]);
        }
    }
    ReynoldsEval {
        energy,
        grad,
        mask,
        score,
        zbuf,
    }
}

// ---------------------------------------------------------------------------
// Mode 1: Full 7-DoF Rigid + Pitch/Roll/Yaw + Scale Adjoint Fitting
// ---------------------------------------------------------------------------

/// 7-DoF rigid pose parameter vector matching Gauge's `gen=mesh@1` clip properties.
#[derive(Clone, Copy, Debug)]
pub struct RigidPose7 {
    /// Clip X in frame widths.
    pub x: f64,
    /// Clip Y in frame heights.
    pub y: f64,
    /// Clip Z in frame heights.
    pub z: f64,
    /// Clip uniform `scale` multiplier on `clip_height`.
    pub scale: f64,
    /// `rotate_x` in degrees (pitch).
    pub rotate_x: f64,
    /// `rotate_y` in degrees (yaw).
    pub rotate_y: f64,
    /// `rotation` in degrees (roll around Z).
    pub rotation: f64,
}

impl RigidPose7 {
    pub fn to_array(&self) -> [f64; 7] {
        [
            self.x,
            self.y,
            self.z,
            self.scale,
            self.rotate_x,
            self.rotate_y,
            self.rotation,
        ]
    }

    pub fn from_array(a: [f64; 7]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
            scale: a[3],
            rotate_x: a[4],
            rotate_y: a[5],
            rotation: a[6],
        }
    }
}

/// Output of Reynolds-Transport 7-DoF rigid pose optimization.
#[derive(Clone, Debug)]
pub struct AdjointRigidResult {
    pub pose: RigidPose7,
    pub before: MaskScore,
    pub after: MaskScore,
    pub before_energy: f64,
    pub after_energy: f64,
    pub iterations: usize,
    pub elapsed_ms: u64,
    pub script: String,
}

/// Transform `mesh` under `pose` and evaluate exact analytical 3D vertex Jacobians for all 7 DoF.
pub fn pose_mesh_7dof(
    mesh: &LocalMesh,
    clip_height: f64,
    aspect: f64,
    pose: RigidPose7,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let n = mesh.points.len();
    let s = (clip_height * pose.scale).max(1e-4);
    let rx = pose.rotate_x.to_radians();
    let ry = pose.rotate_y.to_radians();
    let rz = pose.rotation.to_radians();
    let d2r = std::f64::consts::PI / 180.0;
    let (sz, cz) = rz.sin_cos();
    let (sx, cx) = rx.sin_cos();
    let (sy, cy) = ry.sin_cos();
    let tx = pose.x * aspect;
    let ty = pose.y;
    let tz = pose.z;

    let mut world = Vec::with_capacity(n);
    let mut jac = Vec::with_capacity(n * 7);

    // Rotation axes in world space for the sequence R_y(ry) * R_x(rx) * R_z(rz):
    //   dR/dry: rotation about world Y [0, 1, 0]
    //   dR/drx: rotation about R_y * [1, 0, 0] = [cy, 0, -sy]
    //   dR/drz: rotation about R_y * R_x * [0, 0, 1] = [cx*sy, -sx, cx*cy]
    let axis_ry = [0.0, 1.0, 0.0];
    let axis_rx = [cy, 0.0, -sy];
    let axis_rz = [cx * sy, -sx, cx * cy];

    let rot = gauge_geom::place::axes_turned(rx, ry, rz);
    for &p0 in &mesh.points {
        // p_scaled = s * p0, rotated = R_y R_x R_z (s * p0)
        let r0 = mat3_mul_vec(&rot, p0);
        let scaled_r = [r0[0] * s, r0[1] * s, r0[2] * s];
        let w = [scaled_r[0] + tx, scaled_r[1] + ty, scaled_r[2] + tz];
        world.push(w);

        // Exact analytical derivatives wrt [x, y, z, scale, rotate_x_deg, rotate_y_deg, rotation_deg].
        jac.push([aspect, 0.0, 0.0]);
        jac.push([0.0, 1.0, 0.0]);
        jac.push([0.0, 0.0, 1.0]);
        jac.push([
            r0[0] * clip_height,
            r0[1] * clip_height,
            r0[2] * clip_height,
        ]);
        // Note: R_x(rx) turns +Y toward +Z: y' = y*c - z*s, z' = y*s + z*c => d/drx = [0, -z, y] = +e_x × v
        // R_y(ry): x' = x*c + z*s, z' = -x*s + z*c => d/dry = [z, 0, -x] = +e_y × v
        // R_z(rz): x' = x*c - y*s, y' = x*s + y*c => d/drz = [-y, x, 0] = +e_z × v
        let drx = cross3(axis_rx, scaled_r);
        let dry = cross3(axis_ry, scaled_r);
        let drz = cross3(axis_rz, scaled_r);
        jac.push([drx[0] * d2r, drx[1] * d2r, drx[2] * d2r]);
        jac.push([dry[0] * d2r, dry[1] * d2r, dry[2] * d2r]);
        jac.push([drz[0] * d2r, drz[1] * d2r, drz[2] * d2r]);
    }
    let _ = (sz, cz); // keep explicit clarity of all three angles
    (world, jac)
}

/// Options for Reynolds-Transport 7-DoF rigid pose optimization.
pub struct RigidFitOptions<'a> {
    pub clip_id: &'a str,
    pub clip_height: f64,
    pub init: RigidPose7,
    pub iterations: usize,
    pub allow_tilt_roll: bool,
}

/// Optional 4D Discrete Euler-Lagrange temporal coupling neighbors + interior flow/photometric
/// pullback state for a rigid keyframe.
#[derive(Clone, Copy, Default)]
struct RigidTemporalAnchor<'a> {
    prev: Option<[f64; 7]>,
    next: Option<[f64; 7]>,
    lambda_v: f64,
    lambda_a: f64,
    multi_yaw: bool,
    interior: Option<&'a InteriorPrevState<'a>>,
}

/// Optimize a 7-DoF rigid pose (`x, y, z, scale, rotate_x, rotate_y, rotation`) of `mesh` against
/// `target` via Reynolds-Transport analytical boundary-integral gradients + projective gauge-fixing
/// regularization + Adam.
pub fn fit_rigid_adjoint(
    mesh: &LocalMesh,
    cam: &AdjointCamera,
    target: &TargetSdf,
    opts: &RigidFitOptions<'_>,
) -> AdjointRigidResult {
    fit_rigid_adjoint_inner(
        mesh,
        cam,
        target,
        opts,
        RigidTemporalAnchor {
            multi_yaw: true,
            ..RigidTemporalAnchor::default()
        },
    )
}

/// Optimize a 7-DoF rigid pose combining Reynolds-Transport exterior boundary adjoints with
/// Track 7 visible-surface pullback optical-flow & photometric brightness-constancy adjoints.
pub fn fit_rigid_adjoint_with_interior(
    mesh: &LocalMesh,
    cam: &AdjointCamera,
    target: &TargetSdf,
    opts: &RigidFitOptions<'_>,
    interior: Option<&InteriorPrevState<'_>>,
) -> AdjointRigidResult {
    fit_rigid_adjoint_inner(
        mesh,
        cam,
        target,
        opts,
        RigidTemporalAnchor {
            multi_yaw: interior.is_none(),
            interior,
            ..RigidTemporalAnchor::default()
        },
    )
}

fn fit_rigid_adjoint_inner(
    mesh: &LocalMesh,
    cam: &AdjointCamera,
    target: &TargetSdf,
    opts: &RigidFitOptions<'_>,
    anchor: RigidTemporalAnchor<'_>,
) -> AdjointRigidResult {
    let RigidFitOptions {
        clip_id,
        clip_height,
        init,
        iterations,
        allow_tilt_roll,
    } = *opts;
    let started = Instant::now();
    let aspect = cam.aspect();
    let max_iter = iterations.clamp(5, 160);

    use rayon::prelude::*;

    // Build silhouette-preserving spatial-clustered proxy LOD (<= 1,800 tris) once so high-poly
    // Dense meshes (8k-38k tris) fit 5x-20x faster with <0.003 IoU difference.
    // Skip decimation if an interior anchor already references `mesh`'s vertex indices.
    let lod_holder = (mesh.triangles.len() > 1_800 && anchor.interior.is_none())
        .then(|| mesh.decimate_for_fit(1_800));
    let fit_mesh = lod_holder.as_ref().unwrap_or(mesh);

    let eval_at = |pose: RigidPose7, stage_w: [f64; 2]| -> ReynoldsEval {
        let (w, j) = pose_mesh_7dof(fit_mesh, clip_height, aspect, pose);
        let mut ev = eval_reynolds_adjoint(&w, &j, 7, &fit_mesh.triangles, cam, target);
        if let Some(int_prev) = anchor.interior {
            let iev =
                eval_interior_motion_adjoint_scaled(int_prev, &w, &j, 7, cam, &ev.zbuf, stage_w);
            ev.energy += iev.energy;
            for k in 0..7 {
                ev.grad[k] += iev.grad[k];
            }
        }
        ev
    };

    let stage1_w = [1.0, 1.0];
    let stage2_w = [0.15, 1.60];
    let orig_first = eval_at(init, stage1_w);
    let before = orig_first.score;
    let before_energy = orig_first.energy;

    // Parallel 8-way Multi-Yaw basin screening across CPU cores prevents thin or directional
    // meshes (e.g. a sailboat or quadruped) from trapping edge-on in a zero-area local minimum.
    let mut start_pose = init;
    let mut start_eval = orig_first;
    if anchor.multi_yaw && anchor.prev.is_none() && anchor.next.is_none() {
        let init_e = start_eval.energy;
        let shifts = [45.0f64, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0];
        let mut candidates: Vec<(f64, RigidPose7, ReynoldsEval)> = shifts
            .par_iter()
            .map(|&step_deg| {
                let mut p = init;
                p.rotate_y = wrap_deg(init.rotate_y + step_deg);
                let ev = eval_at(p, stage1_w);
                (ev.energy, p, ev)
            })
            .collect();
        candidates.push((init_e, start_pose, start_eval));
        // Only switch away from `init` when the initial yaw is poorly aligned (e.g. an edge-on
        // sailboat or thin directional prop) and another yaw basin gives a clear IoU jump.
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let best_cand = candidates.remove(0);
        if before.iou < 0.22 && best_cand.2.score.iou > before.iou + 0.08 {
            start_pose = best_cand.1;
            start_eval = best_cand.2;
        } else if let Some(orig) = candidates
            .into_iter()
            .find(|(_, p, _)| (p.rotate_y - init.rotate_y).abs() < 1e-6)
        {
            start_pose = orig.1;
            start_eval = orig.2;
        } else {
            start_pose = init;
            start_eval = eval_at(init, stage1_w);
        }
    }

    let mut cur = start_pose.to_array();
    let mut best_pose = cur;
    let mut best_energy = start_eval.energy;
    let mut best_score = start_eval.score;
    let s0 = init.scale.max(0.1);
    let cz0 = cam.forward_depth_of(init.x, init.y, init.z).max(0.25);
    let cz_hi = (cz0 * 2.5).clamp(2.5, 36.0);
    let cz_lo = (cz0 * 0.35).clamp(0.20, cz_hi);
    let x_lo = init.x - 2.5;
    let x_hi = init.x + 2.5;
    let y_lo = init.y - 2.0;
    let y_hi = init.y + 2.0;
    let s_hi = (s0 * 2.2).clamp(1.2, 24.0);
    let s_lo = (s0 * 0.45).clamp(0.08, s_hi);

    // Per-parameter Adam learning rates scaled to physical parameter magnitudes.
    let lrs = [
        0.025,                                   // x (frame widths)
        0.025,                                   // y (frame heights)
        0.05,                                    // z (frame heights)
        0.03,                                    // scale
        if allow_tilt_roll { 3.0 } else { 0.0 }, // rotate_x (deg)
        4.5,                                     // rotate_y (deg)
        if allow_tilt_roll { 3.0 } else { 0.0 }, // rotation (deg)
    ];
    // Metric weights for discrete Euler-Lagrange temporal coupling across [x,y,z,scale,rx,ry,rz].
    let t_weights = [1.0, 1.0, 0.4, 0.8, 1.0 / 1600.0, 1.0 / 1600.0, 1.0 / 1600.0];
    let mut m = [0.0f64; 7];
    let mut v = [0.0f64; 7];
    let (beta1, beta2, eps) = (0.85f64, 0.99f64, 1e-8f64);

    let stage2_it = if anchor.interior.is_some() && max_iter >= 16 {
        (max_iter * 55) / 100
    } else {
        usize::MAX
    };
    let mut cur_stage_w = stage1_w;
    let mut last_eval = start_eval;
    let mut ran = 0usize;
    // Exact penalized objective matching the gradient forces (gauge + upright + 4D temporal)
    // so Stage-1, Stage-2 homotopy, and Pass-2 temporal smoothing compare apples-to-apples.
    let penalty_of = |p: &[f64; 7]| -> f64 {
        let ls = (p[3] / s0).ln();
        let mut pen = 0.002 * ls * ls;
        if allow_tilt_roll {
            pen += 0.75e-5 * (p[4] * p[4] + p[6] * p[6]);
        }
        if anchor.lambda_v > 0.0 {
            if let Some(prev) = anchor.prev {
                for k in 0..7 {
                    let d = if k >= 4 {
                        wrap_deg(p[k] - prev[k])
                    } else {
                        p[k] - prev[k]
                    };
                    pen += 0.5 * anchor.lambda_v * t_weights[k] * d * d;
                }
            }
            if let Some(next) = anchor.next {
                for k in 0..7 {
                    let d = if k >= 4 {
                        wrap_deg(p[k] - next[k])
                    } else {
                        p[k] - next[k]
                    };
                    pen += 0.5 * anchor.lambda_v * t_weights[k] * d * d;
                }
            }
        }
        if anchor.lambda_a > 0.0
            && let (Some(prev), Some(next)) = (anchor.prev, anchor.next)
        {
            for k in 0..7 {
                let mid = if k >= 4 {
                    prev[k] + 0.5 * wrap_deg(next[k] - prev[k])
                } else {
                    0.5 * (prev[k] + next[k])
                };
                let acc = if k >= 4 {
                    wrap_deg(p[k] - mid)
                } else {
                    p[k] - mid
                };
                pen += 2.0 * anchor.lambda_a * t_weights[k] * acc * acc;
            }
        }
        pen
    };
    best_energy += penalty_of(&best_pose);
    for it in 1..=max_iter {
        if it == stage2_it {
            // Homotopy transition: carry Stage 1 winner into Stage 2 zero-bias direct photometry.
            cur_stage_w = stage2_w;
            cur = best_pose;
            last_eval = eval_at(RigidPose7::from_array(cur), cur_stage_w);
            best_energy = last_eval.energy + penalty_of(&cur);
            best_score = last_eval.score;
            m = [0.0f64; 7];
        }
        ran = it;
        let decay = 1.0 / (1.0 + 0.03 * (it as f64));
        let b1_corr = 1.0 - beta1.powi(it as i32);
        let b2_corr = 1.0 - beta2.powi(it as i32);

        // Projective gauge-fiber quotient: (p - eye, s) -> lambda * (p - eye, s) leaves
        // perspective projection invariant under ANY 3D camera.
        let mut grad = [0.0f64; 7];
        grad.copy_from_slice(&last_eval.grad[..7]);
        cam.project_gauge_orthogonal(cur[0], cur[1], cur[2], cur[3], &mut grad);

        // Smooth gauge-fixing restoring potential on log(scale / s0) + gentle upright prior
        // scaled well below typical Reynolds SDF gradients (~1e-3/deg) so true 20-30 deg tilts
        // converge accurately while projective nullspace drift is bounded.
        grad[3] += 0.004 * (cur[3] / s0).ln() / cur[3].max(0.05);
        if allow_tilt_roll {
            grad[4] += 1.5e-5 * cur[4];
            grad[6] += 1.5e-5 * cur[6];
        }

        // Optional 4D Discrete Euler-Lagrange velocity + acceleration coupling force.
        if anchor.lambda_v > 0.0 {
            if let Some(prev) = anchor.prev {
                for k in 0..7 {
                    let diff = if k >= 4 {
                        wrap_deg(cur[k] - prev[k])
                    } else {
                        cur[k] - prev[k]
                    };
                    grad[k] += anchor.lambda_v * t_weights[k] * diff;
                }
            }
            if let Some(next) = anchor.next {
                for k in 0..7 {
                    let diff = if k >= 4 {
                        wrap_deg(cur[k] - next[k])
                    } else {
                        cur[k] - next[k]
                    };
                    grad[k] += anchor.lambda_v * t_weights[k] * diff;
                }
            }
        }
        if anchor.lambda_a > 0.0
            && let (Some(prev), Some(next)) = (anchor.prev, anchor.next)
        {
            for k in 0..7 {
                let mid = if k >= 4 {
                    prev[k] + 0.5 * wrap_deg(next[k] - prev[k])
                } else {
                    0.5 * (prev[k] + next[k])
                };
                let accel = if k >= 4 {
                    wrap_deg(cur[k] - mid)
                } else {
                    cur[k] - mid
                };
                grad[k] += 4.0 * anchor.lambda_a * t_weights[k] * accel;
            }
        }

        let mut step = [0.0f64; 7];
        for k in 0..7 {
            if lrs[k] == 0.0 {
                continue;
            }
            let g = grad[k];
            m[k] = beta1 * m[k] + (1.0 - beta1) * g;
            v[k] = beta2 * v[k] + (1.0 - beta2) * g * g;
            let m_hat = m[k] / b1_corr;
            let v_hat = v[k] / b2_corr;
            step[k] = lrs[k] * decay * m_hat / (v_hat.sqrt() + eps);
        }
        // Preserve Sim(3) ray-gauge orthogonality after Adam's diagonal per-coordinate rescaling.
        cam.project_gauge_step_orthogonal(cur[0], cur[1], cur[2], cur[3], &mut step);

        let mut cand = cur;
        for k in 0..7 {
            cand[k] -= step[k];
        }
        // Keep physical & gauge-fixed parameter bounds sane relative to the active 3D camera.
        cand[0] = cand[0].clamp(x_lo, x_hi);
        cand[1] = cand[1].clamp(y_lo, y_hi);
        cam.clamp_forward_depth(&mut cand, cz_lo, cz_hi);
        cand[3] = cand[3].clamp(s_lo, s_hi);
        cand[4] = cand[4].clamp(-65.0, 65.0);
        cand[5] = wrap_deg(cand[5]);
        cand[6] = cand[6].clamp(-65.0, 65.0);

        let ev = eval_at(RigidPose7::from_array(cand), cur_stage_w);
        let cand_total = ev.energy + penalty_of(&cand);
        let improved = cand_total < best_energy - 1e-6
            || (anchor.interior.is_none()
                && cand_total <= best_energy + 1e-4
                && ev.score.iou > best_score.iou + 1e-4);
        if improved {
            best_energy = cand_total;
            best_score = ev.score;
            best_pose = cand;
        }
        cur = cand;
        last_eval = ev;
        if anchor.interior.is_none() && best_score.iou > 0.965 && best_score.chamfer < 0.006 {
            break;
        }
    }

    let final_pose = RigidPose7::from_array(best_pose);
    let r4 = |x: f64| (x * 10_000.0).round() / 10_000.0 + 0.0;
    let r2 = |x: f64| (x * 100.0).round() / 100.0 + 0.0;
    let script = if allow_tilt_roll {
        format!(
            "set {clip_id} x={} y={} z={} scale={} rotate_x={} rotate_y={} rotation={}",
            r4(final_pose.x),
            r4(final_pose.y),
            r4(final_pose.z),
            r4(final_pose.scale),
            r2(final_pose.rotate_x),
            r2(final_pose.rotate_y),
            r2(final_pose.rotation),
        )
    } else {
        format!(
            "set {clip_id} x={} y={} z={} scale={} rotate_y={}",
            r4(final_pose.x),
            r4(final_pose.y),
            r4(final_pose.z),
            r4(final_pose.scale),
            r2(final_pose.rotate_y),
        )
    };

    AdjointRigidResult {
        pose: final_pose,
        before,
        after: best_score,
        before_energy,
        after_energy: best_energy,
        iterations: ran,
        elapsed_ms: started.elapsed().as_millis() as u64,
        script,
    }
}

#[inline]
pub(super) fn wrap_deg(mut deg: f64) -> f64 {
    while deg > 180.0 {
        deg -= 360.0;
    }
    while deg < -180.0 {
        deg += 360.0;
    }
    deg
}

// ---------------------------------------------------------------------------
// Project/video integration helpers for Reynolds-Transport 3D/4D adjoint fit
// ---------------------------------------------------------------------------

/// Decoded raw vertices and triangle indices from a binary glTF 2.0 (`.glb`) file.
pub type GlbGeometry = (Vec<[f32; 3]>, Vec<[u32; 3]>);

/// Read vertices and triangle indices (in glTF Y-up space) from a `.glb` binary file for
/// round-trip verification and in-memory Reynolds-Transport adjoint fitting.
pub fn read_glb_geometry(path: &Path) -> Result<GlbGeometry> {
    let read = read_glb(path, false)?;
    Ok((read.positions, read.indices))
}

/// A `.glb`'s cage as the file has it: glTF axes, the file's own units.
struct GlbCage {
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    anchors: Vec<[f64; 3]>,
    names: Vec<String>,
}

/// What [`read_glb`] reads: the geometry of [`read_glb_geometry`], and where a cage was asked
/// for, the cage or why the file has none the fit can bend.
struct GlbRead {
    positions: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    cage: std::result::Result<GlbCage, &'static str>,
}

/// Why a file read without asking for its cage has none.
const NO_CAGE_ASKED: &str = "no cage was asked for";

/// The mesh of a `.glb` and, with `want_cage`, its cage.
///
/// A cage is a skin the renderer's `handles=` moves as `v -> R_k (v - a_k) + a_k + d_k`, which
/// holds when every primitive hangs on one skin, drawn where the file has it (its node moves it
/// nowhere), whose joints rest unturned at their anchors, none under another, each bound there
/// (`inverseBindMatrices[k] = T(-a_k)`): what `gauge.glb`'s `skinned_mesh` writes. Any other skin
/// is told as no cage, and its mesh is fitted rigidly.
fn read_glb(path: &Path, want_cage: bool) -> Result<GlbRead> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < glb::HEAD || !bytes.starts_with(&glb::MAGIC) {
        return Err(EngineError::msg(format!(
            "`{}` is not a binary glTF 2.0 (.glb) file",
            path.display()
        )));
    }
    // By the bytes it has, as it has always been read: its first chunk is its JSON and its
    // second its buffer, whatever their kinds say, and the header's version and length are
    // not read. A buffer cut short is none.
    let mut chunks = glb::chunks(&bytes);
    let json = match chunks.next() {
        Some(Ok(chunk)) => chunk.bytes,
        _ => return Err(EngineError::msg("truncated GLB JSON chunk")),
    };
    let bin = match chunks.next() {
        Some(Ok(chunk)) => chunk.bytes,
        _ => &[],
    };
    let root: Value = serde_json::from_slice(json)
        .map_err(|e| EngineError::msg(format!("invalid GLB JSON: {e}")))?;
    for (list, missing) in [
        ("accessors", "GLB missing accessors"),
        ("bufferViews", "GLB missing bufferViews"),
        ("meshes", "GLB missing meshes"),
    ] {
        if !root[list].is_array() {
            return Err(EngineError::msg(missing));
        }
    }
    let mut doc = glb::json::Document::of(&root);
    // A `.glb`'s one buffer is its binary chunk, which a view that names none is in.
    for view in &mut doc.buffer_views {
        view.buffer.get_or_insert(0);
    }
    let buffers = [bin];
    let unread = |error: glb::Error| EngineError::msg(format!("GLB: {error}"));

    let nodes = &doc.nodes;
    // Each mesh a node holds: the mesh, where the node puts it, and the skin the node gives it.
    let mut mesh_instances: Vec<(usize, [f64; 16], Option<usize>)> = Vec::new();
    let mul_mat4 = |a: [f64; 16], b: [f64; 16]| -> [f64; 16] {
        (gauge_geom::Mat4::from_col_major_f64(a) * gauge_geom::Mat4::from_col_major_f64(b))
            .to_col_major_f64()
    };
    let ident4 = gauge_geom::Mat4::IDENTITY.to_col_major_f64();
    let mut node_worlds = vec![ident4; nodes.len()];
    // A node's place a number at a time, each one that is not a number the identity's.
    let local_mat4 = |node: usize| -> [f64; 16] {
        let node = &root["nodes"][node];
        if let Some(m) = node["matrix"].as_array()
            && m.len() == 16
        {
            let mut out = ident4;
            for (i, v) in m.iter().enumerate() {
                out[i] = v.as_f64().unwrap_or(ident4[i]);
            }
            return out;
        }
        let told = |name: &str, rest: [f64; 4]| {
            let told = node[name].as_array();
            std::array::from_fn::<f64, 4, _>(|at| {
                told.map_or(rest[at], |told| {
                    told.get(at).and_then(Value::as_f64).unwrap_or(rest[at])
                })
            })
        };
        let [tx, ty, tz, _] = told("translation", [0.0; 4]);
        let r = told("rotation", [0.0, 0.0, 0.0, 1.0]);
        let [sx, sy, sz, _] = told("scale", [1.0; 4]);
        let rot = gauge_geom::lie::Quat::new(r[3], r[0], r[1], r[2]).normalized();
        gauge_geom::Mat4::from_trs([tx, ty, tz], rot, [sx, sy, sz]).to_col_major_f64()
    };
    // Each node's place after the one it is under, and the mesh of each node that holds one.
    let node_parents = doc.parents();
    for node in doc.order(&node_parents).map_err(unread)? {
        let loc = local_mat4(node);
        node_worlds[node] = match node_parents[node] {
            Some(parent) => mul_mat4(node_worlds[parent], loc),
            None => loc,
        };
    }
    for ni in 0..nodes.len() {
        if let Some(mi) = nodes[ni].mesh
            && mi < doc.meshes.len()
        {
            mesh_instances.push((mi, node_worlds[ni], nodes[ni].skin));
        }
    }
    if mesh_instances.is_empty() {
        for mi in 0..doc.meshes.len() {
            mesh_instances.push((mi, ident4, None));
        }
    }

    // The cage, gathered beside the corners it moves: the one skin every primitive hangs on,
    // and each corner's joints and weights in the order the corners are read.
    let mut cage_skin: Option<usize> = None;
    let mut cage_joints: Vec<[u16; 4]> = Vec::new();
    let mut cage_weights: Vec<[f32; 4]> = Vec::new();
    let mut no_cage: Option<&'static str> = (!want_cage).then_some(NO_CAGE_ASKED);

    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();
    for (mesh_idx, world_m, node_skin) in mesh_instances {
        // A place that mirrors (glTF 2.0 §3.7.4) turns each triangle to face the other way:
        // its last two corners change places, and it faces as the file made it.
        let mirrored = gauge_geom::Mat4::from_col_major_f64(world_m)
            .to_affine3()
            .determinant()
            < 0.0;
        for prim in &doc.meshes[mesh_idx].primitives {
            // Points and lines have no sides: nothing of theirs is read.
            let Some(triangles) = prim.triangles() else {
                continue;
            };
            let Some(pos_idx) = prim.attributes.position.filter(|named| named.0.is_some()) else {
                continue;
            };
            // Each corner is read as three floats, whatever its accessor's type says. Corners
            // that are not floats, or that run past their view, are passed over with their
            // primitive.
            let (accessor, pdata, pstride) = bytes_of(&doc, &buffers, pos_idx).map_err(unread)?;
            if glb::Component::of(accessor.component_type) != Some(glb::Component::F32) {
                continue;
            }
            let Ok(corners) = glb::Elements::new(
                pdata,
                accessor.count,
                pstride,
                glb::Component::F32,
                3,
                false,
            ) else {
                continue;
            };
            not_sparse(accessor).map_err(unread)?;
            let pcount = corners.len();
            if no_cage.is_none() {
                let bound = match (node_skin, cage_skin) {
                    (None, _) => Err("its mesh has no skin"),
                    (Some(skin), Some(first)) if skin != first => {
                        Err("its mesh hangs on more than one skin")
                    }
                    // The renderer places a skinned primitive by its joints alone: only where
                    // its node moves it nowhere are the corners read here the ones it bends.
                    (Some(_), _) if !near_identity4(&world_m) => {
                        Err("its skinned mesh is moved by its node")
                    }
                    (Some(skin), _) => {
                        cage_skin = Some(skin);
                        read_vertex_bones(&doc, &buffers, prim, pcount)
                    }
                };
                match bound {
                    Ok((joints, weights)) => {
                        cage_joints.extend(joints);
                        cage_weights.extend(weights);
                    }
                    Err(why) => no_cage = Some(why),
                }
            }
            let base = positions.len() as u32;
            for &[x, y, z] in corners.numbers(false).as_chunks::<3>().0 {
                let wx = world_m[0] * x + world_m[4] * y + world_m[8] * z + world_m[12];
                let wy = world_m[1] * x + world_m[5] * y + world_m[9] * z + world_m[13];
                let wz = world_m[2] * x + world_m[6] * y + world_m[10] * z + world_m[14];
                positions.push([wx as f32, wy as f32, wz as f32]);
            }
            // The corners in the order the primitive names them, or else as they come.
            let named: Vec<u32> = if let Some(ind_idx) =
                prim.indices.filter(|named| named.0.is_some())
            {
                // One whole number after another, whatever the accessor's type says; of any
                // other kind, none.
                let (accessor, idata, istride) =
                    bytes_of(&doc, &buffers, ind_idx).map_err(unread)?;
                // As many as lie whole within their view, as they always were read.
                let flat: Vec<u32> = match glb::Component::of(accessor.component_type) {
                    Some(
                        component
                        @ (glb::Component::U8 | glb::Component::U16 | glb::Component::U32),
                    ) => {
                        not_sparse(accessor).map_err(unread)?;
                        glb::Elements::prefix(idata, accessor.count, istride, component, 1, false)
                            .iter()
                            .filter_map(|element| component.index(element))
                            .collect()
                    }
                    _ => Vec::new(),
                };
                if flat.iter().any(|&index| index as usize >= pcount) {
                    return Err(EngineError::msg("GLB: an index is past its points"));
                }
                flat
            } else {
                (0..pcount as u32).collect()
            };
            for [first, second, third] in triangles.of(&named) {
                indices.push(if mirrored {
                    [base + first, base + third, base + second]
                } else {
                    [base + first, base + second, base + third]
                });
            }
        }
    }
    if positions.is_empty() || indices.is_empty() {
        return Err(EngineError::msg(
            "GLB contained no readable triangle primitives",
        ));
    }
    let cage = match (no_cage, cage_skin) {
        (Some(why), _) => Err(why),
        (None, None) => Err("its mesh has no skin"),
        (None, Some(skin)) => (|| {
            let skin = doc.skins.get(skin);
            let joint_nodes: Vec<usize> = skin
                .and_then(|skin| skin.joints.clone())
                .unwrap_or_default();
            if joint_nodes.len() < 2 {
                return Err("its skin has fewer than two handles");
            }
            if joint_nodes.iter().any(|&node| node >= nodes.len()) {
                return Err("its skin names a joint the file does not have");
            }
            let binds = match skin.and_then(|skin| skin.inverse_bind_matrices) {
                Some(accessor) if accessor.0.is_some() => {
                    read_mat4s(&doc, &buffers, accessor).ok_or("its skin's binds do not read")?
                }
                _ => vec![ident4; joint_nodes.len()],
            };
            if binds.len() < joint_nodes.len() {
                return Err("its skin has fewer binds than joints");
            }
            let mut is_joint = vec![false; nodes.len()];
            for &node in &joint_nodes {
                is_joint[node] = true;
            }
            let mut anchors = Vec::with_capacity(joint_nodes.len());
            let mut names = Vec::with_capacity(joint_nodes.len());
            for (&node, bind) in joint_nodes.iter().zip(&binds) {
                let world = node_worlds[node];
                let anchor = [world[12], world[13], world[14]];
                // Its nodes are a tree, so the way up from a joint ends.
                let mut above = node_parents[node];
                while let Some(parent) = above {
                    if is_joint[parent] {
                        return Err("its handles hang on one another");
                    }
                    above = node_parents[parent];
                }
                // A handle moves and turns its joint's own place: with a turned or sized joint,
                // or one under a turned node, that is not a turn about the anchor in the mesh's
                // axes. And the joint has to be bound where it rests, so that at rest it moves
                // nothing.
                // The bind is written in single precision: it is off the anchor by that much.
                let off = 1e-5 * (1.0 + anchor.iter().fold(0.0f64, |most, a| most.max(a.abs())));
                let bound_there = (0..3).all(|axis| (bind[12 + axis] + anchor[axis]).abs() <= off);
                if !near_identity3(&world)
                    || !near_identity3(&local_mat4(node))
                    || !near_identity3(bind)
                    || !bound_there
                {
                    return Err("its skin is not a cage of handles bound where they rest");
                }
                anchors.push(anchor);
                names.push(nodes[node].name.clone().unwrap_or_default());
            }
            if cage_joints.len() != positions.len() {
                return Err("its skin does not cover every corner");
            }
            let reaches_past = cage_joints
                .iter()
                .zip(&cage_weights)
                .any(|(joints, weights)| {
                    joints
                        .iter()
                        .zip(weights)
                        .any(|(joint, weight)| *weight != 0.0 && *joint as usize >= anchors.len())
                });
            if reaches_past {
                return Err("a corner hangs on a joint its skin does not have");
            }
            Ok(GlbCage {
                joints: cage_joints,
                weights: cage_weights,
                anchors,
                names,
            })
        })(),
    };
    Ok(GlbRead {
        positions,
        indices,
        cage,
    })
}

/// Whether the upper-left 3x3 of a column-major 4x4 is the identity: no turn, size or shear.
fn near_identity3(m: &[f64; 16]) -> bool {
    [0usize, 1, 2].iter().all(|&col| {
        [0usize, 1, 2].iter().all(|&row| {
            let want = if col == row { 1.0 } else { 0.0 };
            (m[col * 4 + row] - want).abs() <= 1e-6
        })
    })
}

/// Whether a column-major 4x4 moves nothing: [`near_identity3`] and no translation to speak of
/// beside the size of what it places.
fn near_identity4(m: &[f64; 16]) -> bool {
    near_identity3(m) && [12usize, 13, 14].iter().all(|&at| m[at].abs() <= 1e-6)
}

/// Accessor `told` of a `.glb`, and the bytes of its view from its first element with the
/// stride its view says: its view lies within the file's buffer, and it starts within its view
/// ([`glb::json::Bound::View`]).
fn bytes_of<'a, 'd>(
    doc: &'d glb::json::Document,
    buffers: &'a [&'a [u8]],
    told: Named,
) -> std::result::Result<(&'d glb::json::Accessor, &'a [u8], usize), glb::Error> {
    let accessor = doc.accessor(told)?;
    let (bytes, stride) = doc.bytes(accessor, buffers, glb::json::Bound::View)?;
    Ok((accessor, bytes, stride))
}

/// Whether `accessor`'s numbers are its view's: a sparse one's are not, and it is not read.
/// Asked only where its numbers would be read.
fn not_sparse(accessor: &glb::json::Accessor) -> std::result::Result<(), glb::Error> {
    match accessor.sparse {
        Some(_) => Err(glb::Error::Sparse),
        None => Ok(()),
    }
}

/// Each corner's joints and how much of it each holds.
type VertexBones = (Vec<[u16; 4]>, Vec<[f32; 4]>);

/// `JOINTS_0` and `WEIGHTS_0` of one primitive of `count` corners, four to a corner whatever
/// their accessors' types say. Weights written as bytes or shorts are shares of the largest the
/// type holds, as glTF says.
fn read_vertex_bones(
    doc: &glb::json::Document,
    buffers: &[&[u8]],
    prim: &glb::json::Primitive,
    count: usize,
) -> std::result::Result<VertexBones, &'static str> {
    use glb::Component::{F32, U16, U8};
    const UNREAD: &str = "its skin's joints and weights do not read";
    let attribute = |told: Option<Named>, kinds: &[glb::Component]| {
        let told = told.filter(|named| named.0.is_some()).ok_or(UNREAD)?;
        let (accessor, bytes, stride) = bytes_of(doc, buffers, told).map_err(|_| UNREAD)?;
        let component = glb::Component::of(accessor.component_type)
            .filter(|component| kinds.contains(component))
            .ok_or(UNREAD)?;
        if accessor.count != count {
            return Err(UNREAD);
        }
        let read = glb::Elements::new(bytes, count, stride, component, 4, false);
        not_sparse(accessor).map_err(|_| UNREAD)?;
        read.map_err(|_| UNREAD)
    };
    let joints = attribute(prim.attributes.joints, &[U8, U16])?;
    let weights = attribute(prim.attributes.weights, &[F32, U8, U16])?;
    let joints = joints
        .numbers(false)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|four| four.map(|joint| joint as u16))
        .collect();
    let weights = weights
        .numbers(true)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|four| four.map(|weight| weight as f32))
        .collect();
    Ok((joints, weights))
}

/// An accessor of 4x4 float matrices, column-major as glTF writes them, sixteen floats to an
/// element whatever its type says.
fn read_mat4s(
    doc: &glb::json::Document,
    buffers: &[&[u8]],
    accessor: Named,
) -> Option<Vec<[f64; 16]>> {
    let (accessor, bytes, stride) = bytes_of(doc, buffers, accessor).ok()?;
    if glb::Component::of(accessor.component_type) != Some(glb::Component::F32) {
        return None;
    }
    not_sparse(accessor).ok()?;
    let elements = glb::Elements::new(
        bytes,
        accessor.count,
        stride,
        glb::Component::F32,
        16,
        false,
    )
    .ok()?;
    Some(elements.numbers(false).as_chunks::<16>().0.to_vec())
}

fn push_proxy_box(
    pts: &mut Vec<[f64; 3]>,
    tris: &mut Vec<[u32; 3]>,
    center: [f64; 3],
    [w, h, l]: [f64; 3],
) {
    let base = pts.len() as u32;
    let (hx, hy, hz) = (0.5 * w, 0.5 * h, 0.5 * l);
    let [cx, cy, cz] = center;
    let corners = [
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
    ];
    pts.extend_from_slice(&corners);
    let faces = [
        [0, 1, 2, 3], // -Z
        [5, 4, 7, 6], // +Z
        [4, 0, 3, 7], // -X
        [1, 5, 6, 2], // +X
        [4, 5, 1, 0], // -Y
        [3, 2, 6, 7], // +Y
    ];
    for [a, b, c, d] in faces {
        tris.push([base + a, base + b, base + c]);
        tris.push([base + a, base + c, base + d]);
    }
}

fn push_proxy_ellipsoid(
    pts: &mut Vec<[f64; 3]>,
    tris: &mut Vec<[u32; 3]>,
    [w, h, l]: [f64; 3],
    segs: usize,
    rings: usize,
) {
    let base = pts.len() as u32;
    let (rx, ry, rz) = (
        (0.5 * w).max(1e-6),
        (0.5 * h).max(1e-6),
        (0.5 * l).max(1e-6),
    );
    for r in 0..=rings {
        let phi = PI * (r as f64) / (rings as f64);
        let (sp, cp) = phi.sin_cos();
        for s in 0..=segs {
            let theta = TAU * (s as f64) / (segs as f64);
            let (st, ct) = theta.sin_cos();
            pts.push([rx * sp * ct, -ry * cp, rz * sp * st]);
        }
    }
    let stride = (segs + 1) as u32;
    for r in 0..rings as u32 {
        for s in 0..segs as u32 {
            let a = base + r * stride + s;
            let b = a + stride;
            if r > 0 {
                tris.push([a, b, a + 1]);
            }
            if r + 1 < rings as u32 {
                tris.push([a + 1, b, b + 1]);
            }
        }
    }
}

fn push_proxy_cylinder(
    pts: &mut Vec<[f64; 3]>,
    tris: &mut Vec<[u32; 3]>,
    [w, h, l]: [f64; 3],
    segs: usize,
) {
    let (rx, hy, rz) = (
        (0.5 * w).max(1e-6),
        (0.5 * h).max(1e-6),
        (0.5 * l).max(1e-6),
    );
    let base = pts.len() as u32;
    let top_center = base;
    pts.push([0.0, -hy, 0.0]);
    let bot_center = base + 1;
    pts.push([0.0, hy, 0.0]);
    let ring_base = base + 2;
    for i in 0..segs {
        let a = TAU * (i as f64) / (segs as f64);
        let (sa, ca) = a.sin_cos();
        pts.push([rx * ca, -hy, rz * sa]);
        pts.push([rx * ca, hy, rz * sa]);
    }
    for i in 0..segs as u32 {
        let next = (i + 1) % segs as u32;
        let t0 = ring_base + 2 * i;
        let b0 = t0 + 1;
        let t1 = ring_base + 2 * next;
        let b1 = t1 + 1;
        tris.push([t0, b0, t1]);
        tris.push([t1, b0, b1]);
        tris.push([top_center, t0, t1]);
        tris.push([bot_center, b1, b0]);
    }
}

#[cfg(test)]
fn load_clip_local_mesh(
    clip: &gauge_model::Clip,
    t: gauge_model::Time,
) -> Result<(f64, LocalMesh)> {
    load_clip_mesh(clip, t, false).map(|(height, mesh, _)| (height, mesh))
}

/// A `gen=mesh@1` clip's `height` and its mesh as the fit poses it. With `want_cage` the mesh
/// of a file comes with its cage ([`LocalMesh::skin`]), or the third value says why the clip
/// has none the fit can bend.
fn load_clip_mesh(
    clip: &gauge_model::Clip,
    t: gauge_model::Time,
    want_cage: bool,
) -> Result<(f64, LocalMesh, Option<&'static str>)> {
    let gauge_model::Content::Generator { fx, params, .. } = &clip.content else {
        return Err(EngineError::msg(format!(
            "clip `{}` is not a `gen=mesh@1` clip",
            clip.id
        )));
    };
    if fx != "mesh" {
        return Err(EngineError::msg(format!(
            "clip `{}` is not a `gen=mesh@1` clip",
            clip.id
        )));
    }
    let h = params
        .get("height")
        .and_then(|p| p.value_at(t).as_number())
        .unwrap_or(0.5)
        .max(0.05);
    let val_text = |v: gauge_model::Value| match v {
        gauge_model::Value::Text(s) | gauge_model::Value::Enum(s) => Some(s),
        _ => None,
    };
    let file_path = params
        .get("file")
        .and_then(|p| val_text(p.value_at(t)))
        .filter(|s| !s.is_empty());
    let mut no_cage = want_cage.then_some("the clip draws a built-in shape, which has no cage");
    let mesh = if let Some(fp) = file_path {
        // Handles ride on an animation the clip plays and on the morphs it is given, neither
        // of which the fit poses.
        let told = |name: &str| {
            params
                .get(name)
                .and_then(|p| val_text(p.value_at(t)))
                .is_some_and(|text| !text.trim().is_empty())
        };
        if !want_cage {
            let (pts, idx) = read_glb_geometry(Path::new(&fp))?;
            local_mesh_from_gltf_tris(&pts, &idx)?
        } else {
            let (mut mesh, why) = local_mesh_from_glb(Path::new(&fp))?;
            no_cage = if mesh.skin.is_none() {
                why
            } else if told("animation") {
                Some("the clip plays an `animation`")
            } else if told("morphs") {
                Some("the clip is given `morphs`")
            } else {
                None
            };
            if no_cage.is_some() {
                mesh.skin = None;
            }
            mesh
        }
    } else {
        let w = params
            .get("width")
            .and_then(|p| p.value_at(t).as_number())
            .unwrap_or(h)
            .max(0.05);
        let l = params
            .get("length")
            .and_then(|p| p.value_at(t).as_number())
            .unwrap_or(h)
            .max(0.05);
        let kind = params
            .get("kind")
            .and_then(|p| val_text(p.value_at(t)))
            .unwrap_or_else(|| "box".to_owned());
        LocalMesh::proxy(&kind, w, h, l)?
    };
    Ok((h, mesh, no_cage))
}

/// Decode the matte frame closest to `at_seconds` from `matte_path` at analysis resolution `(w, h)`.
pub fn load_matte_mask_at(
    matte_path: &Path,
    width: u32,
    height: u32,
    fps: u32,
    at_seconds: f64,
) -> Result<BinaryMask> {
    let mut best: Option<(f64, BinaryMask)> = None;
    let target_s = at_seconds.max(0.0);
    gauge_media::media::index::small_grey_frames(
        matte_path,
        fps.max(1),
        (width, height),
        |sec, grey| {
            let diff = (sec - target_s).abs();
            if best.as_ref().is_none_or(|(d, _)| diff < *d) {
                best = Some((
                    diff,
                    BinaryMask::from_grey(width as usize, height as usize, grey, 128),
                ));
            }
        },
    )?;
    best.map(|(_, m)| m).ok_or_else(|| {
        EngineError::msg(format!(
            "matte `{}` yielded zero frames",
            matte_path.display()
        ))
    })
}

/// A `.glb`'s mesh as the fit poses it, with its cage where it has one the fit can bend
/// ([`LocalMesh::skin`]): one skin of two joints or more, each resting at its own anchor and
/// neither turned, sized, nor hung on another, on a mesh no node moves. The second value says
/// why a mesh has none.
pub fn local_mesh_from_glb(path: &Path) -> Result<(LocalMesh, Option<&'static str>)> {
    let read = read_glb(path, true)?;
    match read.cage {
        Ok(cage) => {
            // glTF's axes to Gauge's, as `local_mesh_from_gltf_tris` turns the corners.
            let gauge = |p: [f64; 3]| [p[0], -p[1], -p[2]];
            let raw: Vec<[f64; 3]> = read
                .positions
                .iter()
                .map(|p| gauge([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]))
                .collect();
            let anchors: Vec<[f64; 3]> = cage.anchors.iter().map(|a| gauge(*a)).collect();
            let mesh = LocalMesh::from_gauge_cage(
                &raw,
                &read.indices,
                cage.joints,
                cage.weights,
                &anchors,
                cage.names,
            )?;
            Ok((mesh, None))
        }
        Err(why) => Ok((
            local_mesh_from_gltf_tris(&read.positions, &read.indices)?,
            Some(why),
        )),
    }
}

/// Build a normalized [`LocalMesh`] from raw glTF Y-up positions and triangle indices.
pub fn local_mesh_from_gltf_tris(
    positions: &[[f32; 3]],
    indices: &[[u32; 3]],
) -> Result<LocalMesh> {
    if positions.is_empty() || indices.is_empty() {
        return Err(EngineError::msg("empty triangle mesh"));
    }
    let raw: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [f64::from(p[0]), -f64::from(p[1]), -f64::from(p[2])])
        .collect();
    LocalMesh::from_gauge_tris(&raw, indices)
}

/// Compute the normalized `[x0, y0, x1, y1]` bounding box of a binary mask (`None` if empty).
pub fn mask_bbox_norm(mask: &BinaryMask) -> Option<[f64; 4]> {
    fg_bbox_norm(&mask.fg, mask.width, mask.height)
}

pub(crate) use gauge_track::homography_motion::fg_bbox_norm;

fn sequence_camera_and_size(
    project: &gauge_model::Project,
    sequence: Option<&str>,
    at: gauge_model::Time,
) -> Result<(AdjointCamera, u32, u32, u32)> {
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let fps = crate::proxy::sequence_fps(seq.rate);
    let fit_h = 120u32;
    let fit_w = ((f64::from(seq.width.max(1)) * f64::from(fit_h) / f64::from(seq.height.max(1)))
        .round() as u32)
        .clamp(32, 320);
    if let Ok(drawer) = gauge_render::still::drawer(project, Some(seq.id.as_str()))
        && let Some(sc) = drawer.camera_at(at)
    {
        let sc = crate::proxy::scene_camera_in_frame_heights(seq, sc);
        let cam = AdjointCamera::from_scene_camera(sc, fit_w as usize, fit_h as usize);
        return Ok((cam, fit_w, fit_h, fps));
    }
    let fov = crate::proxy::active_camera_clip(seq, at)
        .and_then(|c| {
            if let gauge_model::Content::Generator { params, .. } = &c.content {
                params.get("fov")?.value_at(c.time_at(at)).as_number()
            } else {
                None
            }
        })
        .or_else(|| crate::proxy::active_world_camera_fov(seq, at))
        .unwrap_or(40.0);
    let cam = AdjointCamera::resting(fit_w as usize, fit_h as usize, fov);
    Ok((cam, fit_w, fit_h, fps))
}

// ---------------------------------------------------------------------------
// Zero-Model Direct Video Extraction (Temporal-Median Motion Carving + Edge-DT)
// & 4D Discrete Euler-Lagrange Multi-Keyframe Adjoint Solvers
// ---------------------------------------------------------------------------

/// Source of 2D observations for 4D zero-model video fitting: either a pre-rendered matte file OR
/// direct zero-model tracking on the raw sequence video using VLM `box`/`inside`/`outside` hints.
#[derive(Clone, Debug)]
pub enum VideoTargetSource<'a> {
    Matte(&'a Path),
    DirectBox {
        bbox: [f64; 4],
        inside: &'a [[f64; 2]],
        outside: &'a [[f64; 2]],
    },
}

/// Extracted per-keyframe target field + exact active 3D camera + fit-resolution luma from
/// zero-model video observation.
struct KeyframeObservation {
    at: gauge_model::Time,
    cam: AdjointCamera,
    target: TargetSdf,
    luma: Vec<f32>,
}

/// Collect shot-cut timestamps inside `(from, to]` from enabled `gen=camera@1` clips and Layer-E
/// `ObserverCut`s in `seq`, excluding the sequence end itself.
fn collect_camera_shot_cuts(
    seq: &gauge_model::Sequence,
    from: gauge_model::Time,
    to: gauge_model::Time,
) -> Vec<gauge_model::Time> {
    let seq_end = seq.duration();
    let mut cuts = crate::proxy::collect_world_shot_cuts(seq, from, to);
    for track in seq.tracks.iter().filter(|t| t.enabled) {
        for clip in track.clips.iter().filter(|c| {
            c.enabled
                && matches!(&c.content, gauge_model::Content::Generator { fx, .. } if fx == "camera")
        }) {
            for boundary in [clip.start, clip.end()] {
                if boundary > from && boundary <= to && boundary < seq_end {
                    cuts.push(boundary);
                }
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// Whether consecutive keyframes `t_prev < t_cur` straddle any shot-cut boundary in `cuts`
/// (half-open clip spans `[start, end)` mean a cut at `c` separates `t_prev < c` from `c <= t_cur`).
fn straddles_shot_cut(
    t_prev: gauge_model::Time,
    t_cur: gauge_model::Time,
    cuts: &[gauge_model::Time],
) -> bool {
    cuts.iter().any(|&c| t_prev < c && c <= t_cur)
}

fn build_interior_pairs(
    obs: &[KeyframeObservation],
    cut_before: &[bool],
) -> Vec<Option<InteriorMotionPair>> {
    use rayon::prelude::*;
    if obs.len() < 2 {
        return vec![None; obs.len()];
    }
    let mut pairs: Vec<Option<InteriorMotionPair>> = Vec::with_capacity(obs.len());
    pairs.push(None);
    let rest: Vec<Option<InteriorMotionPair>> = (1..obs.len())
        .into_par_iter()
        .map(|k| {
            if cut_before.get(k).copied().unwrap_or(false) {
                return None;
            }
            let prev = &obs[k - 1];
            let cur = &obs[k];
            let (w, h) = (cur.cam.width, cur.cam.height);
            if prev.luma.len() != w * h || cur.luma.len() != w * h {
                return None;
            }
            InteriorMotionPair::build(&prev.luma, &cur.luma, prev.target.mask.fg.clone(), w, h)
        })
        .collect();
    pairs.extend(rest);
    pairs
}

fn downsample_rgba_nearest(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * 4];
    for y in 0..dh {
        let sy = ((y * sh) / dh.max(1)).min(sh.saturating_sub(1));
        for x in 0..dw {
            let sx = ((x * sw) / dw.max(1)).min(sw.saturating_sub(1));
            let s = (sy * sw + sx) * 4;
            let d = (y * dw + x) * 4;
            if s + 3 < src.len() {
                out[d..d + 4].copy_from_slice(&src[s..s + 4]);
            }
        }
    }
    out
}

/// Carve out static background pockets that GrabCut swallowed inside `mask` on a static or
/// $\mathrm{PGL}(3)$ homography-stabilized shot by flood-filling from the outer boundary of `bbox`
/// through low-motion pixels (`env < 6.0`).
fn carve_static_background_pockets(
    mask: &mut BinaryMask,
    env: &[f64],
    env_w: usize,
    env_h: usize,
    bbox: [f64; 4],
) {
    let (w, h) = (mask.width, mask.height);
    if w == 0 || h == 0 || env.len() < env_w * env_h {
        return;
    }
    // Sample `env` at `(x, y)` in mask space (3x3 max filter to avoid punching holes inside skin).
    let mut low_motion = vec![false; w * h];
    for y in 0..h {
        let ey = ((y * env_h) / h).min(env_h - 1);
        for x in 0..w {
            let ex = ((x * env_w) / w).min(env_w - 1);
            let mut m = 0.0f64;
            for dy in -1isize..=1 {
                let yy = (ey as isize + dy).clamp(0, env_h as isize - 1) as usize;
                for dx in -1isize..=1 {
                    let xx = (ex as isize + dx).clamp(0, env_w as isize - 1) as usize;
                    m = m.max(env[yy * env_w + xx]);
                }
            }
            low_motion[y * w + x] = m < 6.0;
        }
    }
    let bx0 = ((bbox[0] * w as f64).floor() as usize).min(w.saturating_sub(1));
    let by0 = ((bbox[1] * h as f64).floor() as usize).min(h.saturating_sub(1));
    let bx1 = ((bbox[2] * w as f64).ceil() as usize).min(w.saturating_sub(1));
    let by1 = ((bbox[3] * h as f64).ceil() as usize).min(h.saturating_sub(1));

    // Seed flood-fill from pixels outside `mask` or on the top/left/right edges of `bbox`
    // (NOT the bottom edge if bottom-cropped, so stationary dark suit torso is preserved!).
    let mut visited = vec![false; w * h];
    let mut queue = std::collections::VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let on_top_sides = (y == by0 && x >= bx0 && x <= bx1)
                || ((x == bx0 || x == bx1) && y >= by0 && y <= by1);
            if !mask.fg[idx] || (on_top_sides && low_motion[idx]) {
                visited[idx] = true;
                queue.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = queue.pop_front() {
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx >= w || ny >= h {
                continue;
            }
            let nidx = ny * w + nx;
            if visited[nidx] {
                continue;
            }
            // Only carve into mask pixels that sit in static low-motion zones (leaving moving
            // arms, head, and the central torso core intact).
            if mask.fg[nidx] && low_motion[nidx] {
                visited[nidx] = true;
                queue.push_back((nx, ny));
            }
        }
    }
    let before_fg = mask.fg.iter().filter(|&&b| b).count();
    let mut candidate = mask.fg.clone();
    for i in 0..(w * h) {
        if visited[i] {
            candidate[i] = false;
        }
    }
    let after_fg = candidate.iter().filter(|&&b| b).count();
    // Safety guard: never wipe out more than 65% of the foreground (keeps stationary lower torso).
    if after_fg * 100 >= before_fg * 35 && after_fg >= 32 {
        mask.fg = candidate;
    }
}

/// Recover moving body parts (e.g., low-contrast dark pants on a dark background or outstretched
/// dancing limbs dropped by single-cluster color segmentation) inside the slightly expanded `bbox`
/// using the temporal motion residual `env`, guarded against flash/cut frames and speckle noise.
fn recover_moving_body_parts(
    mask: &mut BinaryMask,
    env: &[f64],
    env_w: usize,
    env_h: usize,
    bbox: [f64; 4],
    luma: &[f32],
) {
    let (w, h) = (mask.width, mask.height);
    if w < 8 || h < 8 || env.len() < env_w * env_h {
        return;
    }
    // Skip white/black flash frames where global luma saturates.
    if !luma.is_empty() {
        let mean_l: f64 = luma.iter().map(|&v| f64::from(v)).sum::<f64>() / luma.len() as f64;
        if !(0.035..=0.90).contains(&mean_l) {
            return;
        }
    }
    let pad_x = ((bbox[2] - bbox[0]) * 0.25).clamp(0.02, 0.08);
    let pad_y = ((bbox[3] - bbox[1]) * 0.06).clamp(0.01, 0.04);
    let bx0 = (((bbox[0] - pad_x).max(0.0)) * w as f64).floor() as usize;
    let by0 = (((bbox[1] - pad_y).max(0.0)) * h as f64).floor() as usize;
    let bx1 = (((bbox[2] + pad_x).min(1.0)) * w as f64).ceil() as usize;
    let by1 = (((bbox[3] + pad_y).min(1.0)) * h as f64).ceil() as usize;
    let bx1 = bx1.min(w);
    let by1 = by1.min(h);
    if bx1 <= bx0 + 2 || by1 <= by0 + 2 {
        return;
    }

    // Measure global motion ratio to skip hard scene-cut frames where the whole canvas jumped.
    let global_high = env.iter().filter(|&&v| v > 22.0).count();
    if global_high * 100 > env.len() * 62 {
        return;
    }

    let mut box_vals = Vec::with_capacity((bx1 - bx0) * (by1 - by0));
    for y in by0..by1 {
        let ey = ((y * env_h) / h).min(env_h - 1);
        for x in bx0..bx1 {
            let ex = ((x * env_w) / w).min(env_w - 1);
            box_vals.push(env[ey * env_w + ex]);
        }
    }
    if box_vals.is_empty() {
        return;
    }
    box_vals.sort_by(|a, b| a.total_cmp(b));
    let p95 = box_vals[(box_vals.len() * 95 / 100).min(box_vals.len() - 1)];
    if p95 < 20.0 {
        return;
    }
    let thresh = (p95 * 0.28).max(16.0);

    // Build raw motion candidate grid inside expanded bbox, then apply 3x3 majority denoise.
    let mut moving = vec![false; w * h];
    for y in by0..by1 {
        let ey = ((y * env_h) / h).min(env_h - 1);
        for x in bx0..bx1 {
            let ex = ((x * env_w) / w).min(env_w - 1);
            moving[y * w + x] = env[ey * env_w + ex] >= thresh;
        }
    }
    let mut added = 0usize;
    let mut merged = mask.fg.clone();
    let max_add = ((bx1 - bx0) * (by1 - by0) * 65) / 100;
    for y in (by0 + 1)..by1.saturating_sub(1) {
        for x in (bx0 + 1)..bx1.saturating_sub(1) {
            let idx = y * w + x;
            if merged[idx] || !moving[idx] {
                continue;
            }
            let mut n = 0u8;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let ni = ((y as isize + dy) as usize) * w + ((x as isize + dx) as usize);
                    if moving[ni] || mask.fg[ni] {
                        n += 1;
                    }
                }
            }
            if n >= 5 {
                merged[idx] = true;
                added += 1;
            }
        }
    }
    if added > 0 && added <= max_add {
        mask.fg = merged;
    }
}

struct ExtractTargetsSpec<'a> {
    sequence: Option<&'a str>,
    source: &'a VideoTargetSource<'a>,
    from: gauge_model::Time,
    to: gauge_model::Time,
    keyframe_count: usize,
    fit_size: (u32, u32),
    /// Optional 3D mesh clip currently being fitted: hidden while rendering raw `DirectBox` video
    /// frames so the proxy mesh never occludes the real subject it is trying to track.
    exclude_clip: Option<&'a str>,
    /// Keyframes on whole frames, each frame once: where they are spread evenly over the span
    /// they fall between frames, and a matte is then the frame nearest and the script the
    /// frame rounded to, which need not be the same one. The rigid fit keeps the even spread
    /// its results were always made on.
    whole_frames: bool,
}

struct ExtractedTargets {
    obs: Vec<KeyframeObservation>,
    motion_carved: bool,
    homography_stabilized: bool,
    recoveries: usize,
}

/// The project with one clip or Layer-P/E entity turned off, to draw what is behind it.
fn without_clip(project: &gauge_model::Project, clip_id: &str) -> gauge_model::Project {
    let mut cloned = project.clone();
    for s in &mut cloned.sequences {
        for t in &mut s.tracks {
            for c in &mut t.clips {
                if c.id.as_str() == clip_id {
                    c.enabled = false;
                }
            }
        }
        crate::proxy::hide_world_entity(s, clip_id);
    }
    cloned
}

/// Extract aligned multi-keyframe `(Time, AdjointCamera, TargetSdf, luma)` observations directly
/// from raw sequence video (zero ML models, with static or $\mathrm{PGL}(3)$ homography-stabilized
/// background separation) or from a pre-rendered matte file.
fn extract_zero_model_targets(
    project: &gauge_model::Project,
    spec: &ExtractTargetsSpec<'_>,
) -> Result<ExtractedTargets> {
    let ExtractTargetsSpec {
        sequence,
        source,
        from,
        to,
        keyframe_count,
        fit_size: (fit_w, fit_h),
        exclude_clip,
        whole_frames,
    } = *spec;
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let fps = crate::proxy::sequence_fps(seq.rate);
    let dur = seq.duration();
    let frame_dur = seq.rate.frame_duration();
    // Clamp to the last valid frame (`dur - frame_dur`) so `to="24f"` on a 24-frame sequence
    // samples frame 23 instead of a black past-the-end frame.
    let last_valid = if dur > frame_dur {
        gauge_model::Time::from_flicks(dur.flicks() - frame_dur.flicks())
    } else {
        gauge_model::Time::ZERO
    };
    let t_start = from.max(gauge_model::Time::ZERO).min(last_valid);
    let t_end = to.max(t_start).min(last_valid);
    let k_count = if (t_end.seconds() - t_start.seconds()).abs() < 1e-4 {
        1
    } else {
        keyframe_count.clamp(1, 64)
    };
    let mut kf_times = Vec::with_capacity(k_count);
    for i in 0..k_count {
        let frac = if k_count == 1 {
            0.0
        } else {
            i as f64 / (k_count - 1) as f64
        };
        let secs = t_start.seconds() + frac * (t_end.seconds() - t_start.seconds());
        kf_times.push(gauge_model::Time::from_seconds(secs).unwrap_or(t_start));
    }
    if whole_frames {
        let frame_ticks = frame_dur.flicks().max(1);
        for at in &mut kf_times {
            let frame = (at.flicks() as f64 / frame_ticks as f64).round() as i64;
            *at = seq.rate.time_of(frame).min(last_valid);
        }
        kf_times.dedup();
    }
    let k_count = kf_times.len();

    let cam_from_drawer = |drawer: Option<&gauge_compose::Compositor>, at: gauge_model::Time| {
        if let Some(d) = drawer
            && let Some(sc) = d.camera_at(at)
        {
            let sc = crate::proxy::scene_camera_in_frame_heights(seq, sc);
            return AdjointCamera::from_scene_camera(sc, fit_w as usize, fit_h as usize);
        }
        AdjointCamera::resting(fit_w as usize, fit_h as usize, 40.0)
    };

    match source {
        VideoTargetSource::Matte(matte_path) => {
            let drawer = gauge_render::still::drawer(project, Some(seq.id.as_str())).ok();
            // A cage is fitted to the surface inside the matte as well as its outline, so
            // its pictures are drawn without the clip being fitted: left in, the clip covers
            // what it is to be fitted to, at the pose it has yet to leave.
            let clean = exclude_clip
                .filter(|_| whole_frames)
                .map(|skip_id| without_clip(project, skip_id));
            let pictures = match &clean {
                Some(clean) => gauge_render::still::drawer(clean, Some(seq.id.as_str())).ok(),
                None => None,
            };
            let scale = (f64::from(fit_w) / f64::from(seq.width.max(1))).min(1.0);
            let mut obs = Vec::with_capacity(k_count);
            for &at in &kf_times {
                let mask = load_matte_mask_at(matte_path, fit_w, fit_h, fps, at.seconds())?;
                let cam = cam_from_drawer(drawer.as_ref(), at);
                let (target, luma) = if let Some(d) = pictures.as_ref().or(drawer.as_ref()) {
                    let fr = d.frame(at, scale);
                    let rgb = downsample_rgba_nearest(
                        &fr.rgba,
                        fr.width as usize,
                        fr.height as usize,
                        fit_w as usize,
                        fit_h as usize,
                    );
                    let luma = rgba_to_luma_01(&rgb);
                    (TargetSdf::from_mask_and_rgba(&mask, &rgb, 0.25), luma)
                } else {
                    (TargetSdf::from_mask(&mask), Vec::new())
                };
                obs.push(KeyframeObservation {
                    at,
                    cam,
                    target,
                    luma,
                });
            }
            Ok(ExtractedTargets {
                obs,
                motion_carved: false,
                homography_stabilized: false,
                recoveries: 0,
            })
        }
        VideoTargetSource::DirectBox {
            bbox,
            inside,
            outside,
        } => {
            // Decode frames ONCE at fast 320px analysis width (~8x faster than full-HD autoBlock).
            let rate = seq.rate;
            let frame_ticks = rate.frame_duration().flicks().max(1);
            let f0 = t_start.flicks().div_euclid(frame_ticks).max(0);
            let f1 = t_end.flicks().div_euclid(frame_ticks).max(f0);
            let total_span = (f1 - f0 + 1).clamp(1, 240) as usize;
            let stride = ((total_span as f64) / (k_count.max(20) as f64))
                .ceil()
                .max(1.0) as usize;
            let scale = (320.0 / f64::from(seq.width.max(1))).min(1.0);
            let clean_proj = exclude_clip.map(|skip_id| without_clip(project, skip_id));
            let video_proj = clean_proj.as_ref().unwrap_or(project);
            let drawer = gauge_render::still::drawer(video_proj, Some(seq.id.as_str()))?;

            let mut frame_times = Vec::new();
            let mut decoded: Vec<(usize, usize, Vec<u8>)> = Vec::new();
            let mut idx = 0usize;
            while idx < total_span {
                let at = rate.time_of(f0 + idx as i64).min(last_valid);
                let fr = drawer.frame(at, scale);
                frame_times.push(at);
                decoded.push((fr.width as usize, fr.height as usize, fr.rgba));
                idx += stride;
            }
            if frame_times.last().is_some_and(|&lt| lt < t_end) && total_span > 1 {
                let fr = drawer.frame(t_end, scale);
                frame_times.push(t_end);
                decoded.push((fr.width as usize, fr.height as usize, fr.rgba));
            }

            // Detect static camera OR moving-camera PGL(3) homography-stabilized background (zero ML!).
            let motion_env = compute_motion_envelope(&decoded, *bbox);
            let homography_stabilized = motion_env
                .as_ref()
                .is_some_and(|me| me.mode == MotionBackgroundMode::HomographyCompensated);
            let mut hints = gauge_track::Hints {
                bbox: Some(*bbox),
                inside: inside.to_vec(),
                outside: outside.to_vec(),
            };
            let used_motion_carving = if let Some(ref me) = motion_env {
                let env = &me.env;
                let (dw, dh, _) = &decoded[0];
                let (dw, dh) = (*dw, *dh);
                // Seed up to 4 high-motion inside points & 2 static upper-corner outside points
                // when the user did not supply manual strokes.
                if hints.inside.is_empty() {
                    let bx0 = (bbox[0] * dw as f64).floor() as usize;
                    let by0 = (bbox[1] * dh as f64).floor() as usize;
                    let bx1 = (bbox[2] * dw as f64).ceil() as usize;
                    let by1 = (bbox[3] * dh as f64).ceil() as usize;
                    for band in 0..4usize {
                        let y_a = by0 + (by1.saturating_sub(by0)) * band / 4;
                        let y_b = by0 + (by1.saturating_sub(by0)) * (band + 1) / 4;
                        let mut best = (0.0f64, 0usize, 0usize);
                        for y in y_a.min(dh)..y_b.min(dh) {
                            for x in bx0.min(dw)..bx1.min(dw) {
                                let v = env[y * dw + x];
                                if v > best.0 {
                                    best = (v, x, y);
                                }
                            }
                        }
                        if best.0 > 24.0 {
                            hints.inside.push([
                                (best.1 as f64 + 0.5) / dw as f64,
                                (best.2 as f64 + 0.5) / dh as f64,
                            ]);
                        }
                    }
                }
                if hints.outside.is_empty() {
                    let bx0 = (bbox[0] * dw as f64).floor() as usize;
                    let by0 = (bbox[1] * dh as f64).floor() as usize;
                    let bx1 = (bbox[2] * dw as f64).ceil() as usize;
                    let by_mid = by0 + ((bbox[3] - bbox[1]) * 0.45 * dh as f64) as usize;
                    for (cx0, cx1) in [
                        (bx0, bx0 + ((bx1 - bx0) / 4).max(2)),
                        (bx1.saturating_sub(((bx1 - bx0) / 4).max(2)), bx1),
                    ] {
                        let mut quiet = (f64::INFINITY, 0usize, 0usize);
                        for y in by0.min(dh)..by_mid.min(dh) {
                            for x in cx0.min(dw)..cx1.min(dw) {
                                let v = env[y * dw + x];
                                if v < quiet.0 {
                                    quiet = (v, x, y);
                                }
                            }
                        }
                        if quiet.0 < 6.0 {
                            hints.outside.push([
                                (quiet.1 as f64 + 0.5) / dw as f64,
                                (quiet.2 as f64 + 0.5) / dh as f64,
                            ]);
                        }
                    }
                }
                true
            } else {
                false
            };

            let (followed, recoveries) = follow_with_recovery(&decoded, &hints);
            if followed.outlines.is_empty() {
                return Err(EngineError::msg(
                    "zero-model direct tracker could not segment subject in `box`; adjust `box` or add `inside`/`outside` points",
                ));
            }

            let cams: Vec<AdjointCamera> = kf_times
                .iter()
                .map(|&at| cam_from_drawer(Some(&drawer), at))
                .collect();
            let obs: Vec<KeyframeObservation> = {
                use rayon::prelude::*;
                kf_times
                    .par_iter()
                    .zip(cams.par_iter())
                    .map(|(&at, &cam)| {
                        // Find nearest decoded sample index to `at`.
                        let mut best_i = 0usize;
                        let mut best_dt = f64::INFINITY;
                        for (i, &ft) in frame_times.iter().enumerate() {
                            let dt = (ft.seconds() - at.seconds()).abs();
                            if dt < best_dt {
                                best_dt = dt;
                                best_i = i;
                            }
                        }
                        let oi = best_i.min(followed.outlines.len() - 1);
                        let mut mask = rasterize_outline_mask(
                            fit_w as usize,
                            fit_h as usize,
                            &followed.outlines[oi],
                        );
                        let (dw, dh, ref rgba) = decoded[best_i];
                        let fit_rgba =
                            downsample_rgba_nearest(rgba, dw, dh, fit_w as usize, fit_h as usize);
                        let luma = rgba_to_luma_01(&fit_rgba);
                        if let Some(ref me) = motion_env {
                            let carve_env = match me.mode {
                                MotionBackgroundMode::Static => &me.env,
                                MotionBackgroundMode::HomographyCompensated => {
                                    &me.per_frame[best_i.min(me.per_frame.len() - 1)]
                                }
                            };
                            let frame_box = mask_bbox_norm(&mask).unwrap_or(*bbox);
                            carve_static_background_pockets(
                                &mut mask, carve_env, dw, dh, frame_box,
                            );
                            if let Some(frame_env) = me.per_frame.get(best_i) {
                                recover_moving_body_parts(
                                    &mut mask, frame_env, dw, dh, frame_box, &luma,
                                );
                            }
                        }
                        let target = TargetSdf::from_mask_and_rgba(&mask, &fit_rgba, 0.25);
                        KeyframeObservation {
                            at,
                            cam,
                            target,
                            luma,
                        }
                    })
                    .collect()
            };
            Ok(ExtractedTargets {
                obs,
                motion_carved: used_motion_carving,
                homography_stabilized,
                recoveries,
            })
        }
    }
}

/// Parameters for 4D Discrete Euler-Lagrange rigid video fitting (supports single-frame or
/// multi-keyframe trajectories, from either a `matte` or direct raw-video `box`).
pub struct ClipRigid4dSpec<'a> {
    pub clip_id: &'a str,
    pub source: VideoTargetSource<'a>,
    pub from: gauge_model::Time,
    pub to: gauge_model::Time,
    pub keyframes: usize,
    pub allow_tilt_roll: bool,
    pub iterations: usize,
}

/// One solved rigid pose keyframe in a 4D trajectory.
#[derive(Clone, Debug)]
pub struct RigidKeyframeResult {
    pub at_secs: f64,
    pub pose: RigidPose7,
    pub before: MaskScore,
    pub after: MaskScore,
}

/// Result of 4D Discrete Euler-Lagrange rigid trajectory fitting.
#[derive(Clone, Debug)]
pub struct AdjointRigid4dResult {
    pub keyframes: Vec<RigidKeyframeResult>,
    pub mean_before_iou: f64,
    pub mean_after_iou: f64,
    pub mean_after_chamfer: f64,
    pub motion_carved: bool,
    pub homography_stabilized: bool,
    pub interior_flow_active: bool,
    pub recoveries: usize,
    pub elapsed_ms: u64,
    pub script: String,
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal 4D solver grouping mesh, per-keyframe observations, cut gates, and fit knobs"
)]
fn solve_rigid_4d_observations(
    fit_mesh: &LocalMesh,
    clip_id: &str,
    clip_height: f64,
    obs: &[KeyframeObservation],
    cut_before: &[bool],
    init_poses: &[RigidPose7],
    allow_tilt_roll: bool,
    iterations: usize,
) -> (
    Vec<RigidPose7>,
    Vec<MaskScore>,
    Vec<MaskScore>,
    Vec<Option<InteriorMotionPair>>,
) {
    let interior_pairs = build_interior_pairs(obs, cut_before);

    let k_n = obs.len();
    let mut poses: Vec<RigidPose7> = Vec::with_capacity(k_n);
    let mut befores: Vec<MaskScore> = Vec::with_capacity(k_n);
    let mut afters: Vec<MaskScore> = Vec::with_capacity(k_n);

    // 1. Warm-continuation forward sweep: frame 0 and any keyframe immediately after a shot cut
    //    reset cleanly with full multi-yaw basin search (never warm-starting across a cut);
    //    intra-shot frames warm-start from `poses[k-1]`.
    let pass1_tail_iters = if k_n >= 3 {
        (iterations / 3).clamp(10, 18)
    } else {
        (iterations * 2 / 3).max(18)
    };
    for (k, ob) in obs.iter().enumerate() {
        let starts_shot = k == 0 || cut_before.get(k).copied().unwrap_or(false);
        let seed = if starts_shot {
            init_poses[k]
        } else {
            poses[k - 1]
        };
        let iters = if starts_shot {
            iterations
        } else {
            pass1_tail_iters
        };
        let int_state = if !starts_shot && let Some(ref pair) = interior_pairs[k] {
            let (pw, _) =
                pose_mesh_7dof(fit_mesh, clip_height, obs[k - 1].cam.aspect(), poses[k - 1]);
            Some(InteriorPrevState::build(
                &pw,
                &fit_mesh.triangles,
                &obs[k - 1].cam,
                pair,
                0.20,
                0.04,
            ))
        } else {
            None
        };
        let anchor = if starts_shot {
            RigidTemporalAnchor {
                multi_yaw: true,
                ..RigidTemporalAnchor::default()
            }
        } else {
            RigidTemporalAnchor {
                prev: Some(poses[k - 1].to_array()),
                next: None,
                lambda_v: 0.06,
                lambda_a: 0.0,
                multi_yaw: false,
                interior: int_state.as_ref(),
            }
        };
        let res = fit_rigid_adjoint_inner(
            fit_mesh,
            &ob.cam,
            &ob.target,
            &RigidFitOptions {
                clip_id,
                clip_height,
                init: seed,
                iterations: iters,
                allow_tilt_roll,
            },
            anchor,
        );
        poses.push(res.pose);
        befores.push(res.before);
        afters.push(res.after);
    }

    // 2. Coupled 4D Discrete Euler-Lagrange refinement pass in parallel across all keyframes
    //    (deterministic time-symmetric Jacobi sweep over the Pass-1 snapshot), with all temporal
    //    smoothness (`lambda_v`, `lambda_a`) and interior-flow couplings severed across shot cuts.
    if k_n >= 3 {
        use rayon::prelude::*;
        let refine_iters = (iterations * 2 / 3).clamp(18, 40);
        let snap = poses.clone();
        let refined: Vec<(RigidPose7, MaskScore)> = (0..k_n)
            .into_par_iter()
            .map(|k| {
                let has_prev = k > 0 && !cut_before.get(k).copied().unwrap_or(false);
                let has_next = k + 1 < k_n && !cut_before.get(k + 1).copied().unwrap_or(false);
                let prev = has_prev.then(|| snap[k - 1].to_array());
                let next = has_next.then(|| snap[k + 1].to_array());
                let lambda_v = if has_prev || has_next { 0.05 } else { 0.0 };
                let lambda_a = if has_prev && has_next { 0.03 } else { 0.0 };
                let int_state = if has_prev && let Some(ref pair) = interior_pairs[k] {
                    let (pw, _) =
                        pose_mesh_7dof(fit_mesh, clip_height, obs[k - 1].cam.aspect(), snap[k - 1]);
                    Some(InteriorPrevState::build(
                        &pw,
                        &fit_mesh.triangles,
                        &obs[k - 1].cam,
                        pair,
                        0.16,
                        0.03,
                    ))
                } else {
                    None
                };
                let res = fit_rigid_adjoint_inner(
                    fit_mesh,
                    &obs[k].cam,
                    &obs[k].target,
                    &RigidFitOptions {
                        clip_id,
                        clip_height,
                        init: snap[k],
                        iterations: refine_iters,
                        allow_tilt_roll,
                    },
                    RigidTemporalAnchor {
                        prev,
                        next,
                        lambda_v,
                        lambda_a,
                        multi_yaw: false,
                        interior: int_state.as_ref(),
                    },
                );
                (res.pose, res.after)
            })
            .collect();
        for (k, (p, a)) in refined.into_iter().enumerate() {
            poses[k] = p;
            afters[k] = a;
        }
    }

    (poses, befores, afters, interior_pairs)
}

fn load_world_mesh(
    seq: &gauge_model::Sequence,
    id: &str,
    want_cage: bool,
) -> Result<(f64, LocalMesh, Option<&'static str>)> {
    let spec = crate::proxy::load_world_mesh_spec(seq, id).ok_or_else(|| {
        EngineError::msg(format!("clip `{id}` not found in sequence `{}`", seq.id))
    })?;
    let (mesh, no_cage) = match spec.asset_path {
        Some(fp) if !want_cage => {
            let (pts, idx) = read_glb_geometry(Path::new(&fp))?;
            (local_mesh_from_gltf_tris(&pts, &idx)?, None)
        }
        Some(fp) => local_mesh_from_glb(Path::new(&fp))?,
        None => (
            LocalMesh::proxy(&spec.kind, spec.width_h, spec.height_h, spec.length_h)?,
            want_cage.then_some("the clip draws a built-in shape, which has no cage"),
        ),
    };
    Ok((spec.height_h, mesh, no_cage))
}

/// A clip's keyframes observed and their rigid poses solved: what [`fit_clip_rigid_4d`] writes
/// its result from, and what a cage's fit starts from.
struct ClipRigid4dSolve<'p> {
    seq: &'p gauge_model::Sequence,
    clip_start: gauge_model::Time,
    obs: Vec<KeyframeObservation>,
    clip_height: f64,
    /// The mesh the poses were fitted on: the clip's, or its LOD.
    fit_mesh: LocalMesh,
    init_poses: Vec<RigidPose7>,
    cut_before: Vec<bool>,
    poses: Vec<RigidPose7>,
    befores: Vec<MaskScore>,
    afters: Vec<MaskScore>,
    motion_carved: bool,
    homography_stabilized: bool,
    interior_pairs: Vec<Option<InteriorMotionPair>>,
    interior_flow_active: bool,
    recoveries: usize,
    /// Why the clip has no cage to fit, where one was asked for and it has none.
    no_cage: Option<&'static str>,
}

/// Observes `spec`'s keyframes and solves their rigid poses. With `want_cage` the clip's mesh
/// is read with its cage, and where it has one the keyframes are on whole frames; a clip with
/// none is solved exactly as it is without `want_cage`.
fn solve_clip_rigid_4d<'p>(
    project: &'p gauge_model::Project,
    sequence: Option<&str>,
    spec: &ClipRigid4dSpec<'_>,
    want_cage: bool,
) -> Result<ClipRigid4dSolve<'p>> {
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let legacy_clip = seq
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .find(|c| c.id.as_str() == spec.clip_id);
    if legacy_clip.is_none() && !crate::proxy::has_world_mesh(seq, spec.clip_id) {
        return Err(EngineError::msg(format!(
            "clip `{}` not found in sequence `{}`",
            spec.clip_id, seq.id
        )));
    }
    let (_, fw, fh, _fps) = sequence_camera_and_size(project, sequence, spec.from)?;
    let load_mesh = |cage: bool| match legacy_clip {
        Some(clip) => load_clip_mesh(clip, clip.time_at(spec.from), cage),
        None => load_world_mesh(seq, spec.clip_id, cage),
    };
    let with_cage = want_cage.then(|| load_mesh(true)).transpose()?;
    let ExtractedTargets {
        obs,
        motion_carved,
        homography_stabilized,
        recoveries,
    } = extract_zero_model_targets(
        project,
        &ExtractTargetsSpec {
            sequence,
            source: &spec.source,
            from: spec.from,
            to: spec.to,
            keyframe_count: spec.keyframes,
            fit_size: (fw, fh),
            exclude_clip: Some(spec.clip_id),
            whole_frames: with_cage
                .as_ref()
                .is_some_and(|(_, mesh, _)| mesh.skin.is_some()),
        },
    )?;

    let (clip_height, local_mesh, no_cage) = match with_cage {
        Some(read) => read,
        None => load_mesh(false)?,
    };

    let init_poses: Vec<RigidPose7> = obs
        .iter()
        .map(|ob| match legacy_clip {
            Some(clip) => {
                let ct = clip.time_at(ob.at);
                let n = |k: &str, d: f64| {
                    clip.props
                        .get(k)
                        .and_then(|p| p.value_at(ct).as_number())
                        .unwrap_or(d)
                };
                RigidPose7 {
                    x: n("x", 0.0),
                    y: n("y", 0.0),
                    z: n("z", 1.8).max(0.25),
                    scale: n("scale", 1.0).max(0.05),
                    rotate_x: n("rotate_x", 0.0),
                    rotate_y: n("rotate_y", 0.0),
                    rotation: n("rotation", 0.0),
                }
            }
            None => {
                let p = crate::proxy::read_world_mesh_pose7(seq, spec.clip_id, ob.at)
                    .unwrap_or([0.0, 0.0, 1.8, 1.0, 0.0, 0.0, 0.0]);
                RigidPose7 {
                    x: p[0],
                    y: p[1],
                    z: p[2].max(0.25),
                    scale: p[3].max(0.05),
                    rotate_x: p[4],
                    rotate_y: p[5],
                    rotation: p[6],
                }
            }
        })
        .collect();

    let shot_cuts = collect_camera_shot_cuts(seq, spec.from, spec.to);
    let cut_before: Vec<bool> = (0..obs.len())
        .map(|k| k > 0 && straddles_shot_cut(obs[k - 1].at, obs[k].at, &shot_cuts))
        .collect();

    let lod_holder =
        (local_mesh.triangles.len() > 1_800).then(|| local_mesh.decimate_for_fit(1_800));
    let fit_mesh = lod_holder.unwrap_or(local_mesh);
    let (poses, befores, afters, interior_pairs) = solve_rigid_4d_observations(
        &fit_mesh,
        spec.clip_id,
        clip_height,
        &obs,
        &cut_before,
        &init_poses,
        spec.allow_tilt_roll,
        spec.iterations,
    );
    let interior_flow_active = interior_pairs.iter().any(Option::is_some);
    Ok(ClipRigid4dSolve {
        seq,
        clip_start: legacy_clip.map_or(gauge_model::Time::ZERO, |c| c.start),
        obs,
        clip_height,
        fit_mesh,
        init_poses,
        cut_before,
        poses,
        befores,
        afters,
        motion_carved,
        homography_stabilized,
        interior_pairs,
        interior_flow_active,
        recoveries,
        no_cage,
    })
}

impl ClipRigid4dSolve<'_> {
    /// The frame of the clip each keyframe is written at: its own, or the one after the
    /// keyframe before it where two round to the same.
    fn key_frames(&self) -> Vec<i64> {
        let frame_ticks = self.seq.rate.frame_duration().flicks().max(1);
        let mut last_f = i64::MIN;
        self.obs
            .iter()
            .map(|ob| {
                let dt = (ob.at.flicks() - self.clip_start.flicks()).max(0);
                let f = (dt as f64 / frame_ticks as f64).round() as i64;
                let ff = if f <= last_f { last_f + 1 } else { f };
                last_f = ff;
                ff
            })
            .collect()
    }

    /// `set <clip> x=.. y=.. z=.. scale=.. [rotate_x=..] rotate_y=.. [rotation=..]` of `poses`,
    /// one for each keyframe: numbers for one keyframe, curves for more.
    fn pose_script(&self, spec: &ClipRigid4dSpec<'_>, poses: &[RigidPose7]) -> String {
        let r4 = |x: f64| (x * 10_000.0).round() / 10_000.0 + 0.0;
        let r2 = |x: f64| (x * 100.0).round() / 100.0 + 0.0;
        let key_frames = self.key_frames();
        let fmt_curve = |vals: Vec<f64>| -> String {
            let parts: Vec<String> = key_frames
                .iter()
                .zip(vals)
                .map(|(ff, v)| format!("{ff}f:{v}"))
                .collect();
            format!("{{{}}}", parts.join(" "))
        };
        let cid = spec.clip_id;
        if poses.len() == 1 {
            let p = poses[0];
            if spec.allow_tilt_roll {
                format!(
                    "set {cid} x={} y={} z={} scale={} rotate_x={} rotate_y={} rotation={}",
                    r4(p.x),
                    r4(p.y),
                    r4(p.z),
                    r4(p.scale),
                    r2(p.rotate_x),
                    r2(p.rotate_y),
                    r2(p.rotation),
                )
            } else {
                format!(
                    "set {cid} x={} y={} z={} scale={} rotate_y={}",
                    r4(p.x),
                    r4(p.y),
                    r4(p.z),
                    r4(p.scale),
                    r2(p.rotate_y),
                )
            }
        } else {
            let cx = fmt_curve(poses.iter().map(|p| r4(p.x)).collect());
            let cy = fmt_curve(poses.iter().map(|p| r4(p.y)).collect());
            let cz = fmt_curve(poses.iter().map(|p| r4(p.z)).collect());
            let cs = fmt_curve(poses.iter().map(|p| r4(p.scale)).collect());
            let cry = fmt_curve(poses.iter().map(|p| r2(p.rotate_y)).collect());
            if spec.allow_tilt_roll {
                let crx = fmt_curve(poses.iter().map(|p| r2(p.rotate_x)).collect());
                let crz = fmt_curve(poses.iter().map(|p| r2(p.rotation)).collect());
                format!(
                    "set {cid} x={cx} y={cy} z={cz} scale={cs} rotate_x={crx} rotate_y={cry} rotation={crz}"
                )
            } else {
                format!("set {cid} x={cx} y={cy} z={cz} scale={cs} rotate_y={cry}")
            }
        }
    }

    /// The fit's result: `poses` and their scores `afters` at each keyframe, and `script`.
    fn result(
        &self,
        poses: &[RigidPose7],
        afters: &[MaskScore],
        script: String,
        started: Instant,
    ) -> AdjointRigid4dResult {
        let k_n = self.obs.len();
        let mean_before_iou = self.befores.iter().map(|s| s.iou).sum::<f64>() / k_n.max(1) as f64;
        let mean_after_iou = afters.iter().map(|s| s.iou).sum::<f64>() / k_n.max(1) as f64;
        let mean_after_chamfer = afters.iter().map(|s| s.chamfer).sum::<f64>() / k_n.max(1) as f64;
        let keyframes = (0..k_n)
            .map(|k| RigidKeyframeResult {
                at_secs: self.obs[k].at.seconds(),
                pose: poses[k],
                before: self.befores[k],
                after: afters[k],
            })
            .collect();
        AdjointRigid4dResult {
            keyframes,
            mean_before_iou,
            mean_after_iou,
            mean_after_chamfer,
            motion_carved: self.motion_carved,
            homography_stabilized: self.homography_stabilized,
            interior_flow_active: self.interior_flow_active,
            recoveries: self.recoveries,
            elapsed_ms: started.elapsed().as_millis() as u64,
            script,
        }
    }
}

/// Fit an existing `gen=mesh@1` clip across 1..=16 keyframes using zero-model direct tracking (or
/// matte) + per-keyframe 3D cameras + Reynolds-Transport 7-DoF adjoints + visible-surface interior
/// flow/photometric pullback coupled by 4D Discrete Euler-Lagrange action regularization.
pub fn fit_clip_rigid_4d(
    project: &gauge_model::Project,
    sequence: Option<&str>,
    spec: &ClipRigid4dSpec<'_>,
) -> Result<AdjointRigid4dResult> {
    let started = Instant::now();
    let solve = solve_clip_rigid_4d(project, sequence, spec, false)?;
    let script = solve.pose_script(spec, &solve.poses);
    Ok(solve.result(&solve.poses, &solve.afters, script, started))
}

/// What [`fit_clip_cage_4d`] found.
#[derive(Clone, Debug)]
pub struct AdjointCage4dResult {
    /// The fit as [`fit_clip_rigid_4d`] reports one. With a cage fitted its keyframes' poses
    /// and scores are those that go with the handles, and its script sets `handles` too.
    pub fit: AdjointRigid4dResult,
    /// What the file calls each handle, in the order `handles` numbers them. Empty where no
    /// cage was fitted.
    pub handle_names: Vec<String>,
    /// Each keyframe's handles, one for each name. Empty where no cage was fitted.
    pub handles: Vec<Vec<HandleDelta>>,
    /// How far each keyframe's bend is from having no rigid motion in it, which the pose
    /// holds. Empty where no cage was fitted.
    pub gauge: Vec<GaugeResidual>,
    /// The mean IoU the rigid fit alone reached over the same keyframes.
    pub rigid_mean_iou: f64,
    /// The steps the cage's fit took after the rigid fit's.
    pub cage_iterations: usize,
    /// Why no cage was fitted, where none was: `fit` is then the rigid fit's result.
    pub no_cage: Option<String>,
}

/// [`fit_clip_rigid_4d`], and then the cage of a clip whose file has one fitted from the poses
/// that found ([`super::cage_fit`]): the script sets the clip's `handles` with its pose, held
/// still for one keyframe and keyed for more.
///
/// A cage's keyframes are on whole frames, where the rigid fit's are spread evenly between
/// them. A clip with no cage the fit can bend is fitted exactly as [`fit_clip_rigid_4d`] fits
/// it, and [`AdjointCage4dResult::no_cage`] says why.
pub fn fit_clip_cage_4d(
    project: &gauge_model::Project,
    sequence: Option<&str>,
    spec: &ClipRigid4dSpec<'_>,
) -> Result<AdjointCage4dResult> {
    let started = Instant::now();
    let solve = solve_clip_rigid_4d(project, sequence, spec, true)?;
    let k_n = solve.obs.len();
    let rigid_mean_iou = solve.afters.iter().map(|s| s.iou).sum::<f64>() / k_n.max(1) as f64;
    let views: Vec<CageView<'_>> = solve
        .obs
        .iter()
        .map(|ob| CageView {
            cam: &ob.cam,
            target: &ob.target,
        })
        .collect();
    let cage = solve_cage_4d(&CageJob {
        mesh: &solve.fit_mesh,
        clip_height: solve.clip_height,
        views: &views,
        cut_before: &solve.cut_before,
        init_poses: &solve.init_poses,
        rigid_poses: &solve.poses,
        rigid_scores: &solve.afters,
        allow_tilt_roll: spec.allow_tilt_roll,
        iterations: spec.iterations,
        pairs: &solve.interior_pairs,
    })
    .filter(|cage| {
        cage.handles
            .iter()
            .flatten()
            .any(|handle| *handle != HandleDelta::default())
    });
    let Some(cage) = cage else {
        let script = solve.pose_script(spec, &solve.poses);
        let no_cage = solve
            .no_cage
            .unwrap_or("bending the mesh brought no keyframe's silhouette closer");
        return Ok(AdjointCage4dResult {
            fit: solve.result(&solve.poses, &solve.afters, script, started),
            handle_names: Vec::new(),
            handles: Vec::new(),
            gauge: Vec::new(),
            rigid_mean_iou,
            cage_iterations: 0,
            no_cage: Some(no_cage.to_owned()),
        });
    };
    let handles = if k_n == 1 {
        format!("\"{}\"", handles_text(&cage.handles[0]))
    } else {
        let keys: Vec<String> = solve
            .key_frames()
            .iter()
            .zip(&cage.handles)
            .map(|(frame, handles)| format!("{frame}f:{}", handles_text(handles)))
            .collect();
        format!("{{{}}}", keys.join(" "))
    };
    let script = format!("{} handles={handles}", solve.pose_script(spec, &cage.poses));
    let handle_names = solve
        .fit_mesh
        .skin
        .as_ref()
        .map(|skin| skin.names.clone())
        .unwrap_or_default();
    Ok(AdjointCage4dResult {
        fit: solve.result(&cage.poses, &cage.scores, script, started),
        handle_names,
        handles: cage.handles,
        gauge: cage.gauge,
        rigid_mean_iou,
        cage_iterations: cage.iterations,
        no_cage: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdf_zero_level_set_eliminates_shrinkage() {
        let (w, h) = (32usize, 32usize);
        let mut fg = vec![false; w * h];
        for y in 10..22 {
            for x in 10..22 {
                fg[y * w + x] = true;
            }
        }
        let mask = BinaryMask {
            width: w,
            height: h,
            fg,
        };
        let sdf = TargetSdf::from_mask(&mask);
        // Inner boundary pixel (10, 10) must be strictly negative (inside) and outer neighbor (9, 10)
        // must be strictly positive (+0.5) so the zero level-set lies cleanly on the true pixel edge
        // rather than shrinking inward by 0.5 px.
        let inner = sdf.phi[10 * w + 10];
        let outer = sdf.phi[10 * w + 9];
        assert!(
            inner < 0.0 && outer > 0.0 && (inner + outer).abs() < 1e-6,
            "zero level-set must sit symmetrically on pixel boundary: inner={inner}, outer={outer}"
        );
    }

    #[test]
    #[ignore = "slow: multi-shot adjoint 3D scene fit"]
    fn shot_boundary_cut_gating_prevents_cross_cut_temporal_smear_and_uses_active_camera() {
        // Multi-shot sequence: Shot 1 (`cam1` [0f, 12f), fov=35), Shot 2 (`cam2` [12f, 24f), fov=65).
        let doc = concat!(
            "gauge 1\n",
            "project name=\"adjoint_cut_gate\"\n",
            "sequence s1 rate=24 size=320x180 audio=48000\n",
            "  track V1 video\n",
            "    clip hero gen=mesh@1 at=0f dur=24f\n",
            "      set kind=box height=0.55 x=0 y=0 z=2.0\n",
            "  track V_cam video\n",
            "    clip cam1 gen=camera@1 at=0f dur=12f\n",
            "      set fov=35\n",
            "    clip cam2 gen=camera@1 at=12f dur=12f\n",
            "      set fov=65\n",
        );
        let proj = gauge_lang::parse_document(doc, gauge_model::Catalog::builtin())
            .expect("valid multi-shot doc")
            .project;
        let seq = proj.sequence("s1").expect("sequence s1");

        // 1. Verify `sequence_camera_and_size` selects active Shot-2 camera (not time-blind Shot 1).
        let (cam1, fw, fh, _) =
            sequence_camera_and_size(&proj, Some("s1"), seq.rate.time_of(2)).unwrap();
        let (cam2, _, _, _) =
            sequence_camera_and_size(&proj, Some("s1"), seq.rate.time_of(16)).unwrap();
        assert!(
            cam1.focal_px > cam2.focal_px * 1.4,
            "Shot 1 (fov=35) must have substantially larger focal length than Shot 2 (fov=65): f1={}, f2={}",
            cam1.focal_px,
            cam2.focal_px
        );

        // 2. Verify `collect_camera_shot_cuts` extracts exact cut at 12f inside [0f, 24f].
        let cuts = collect_camera_shot_cuts(seq, gauge_model::Time::ZERO, seq.duration());
        assert_eq!(cuts, vec![seq.rate.time_of(12)]);

        // 3. Build 6-keyframe two-shot synthetic observations:
        //    Shot 1 (frames 2, 6, 10): hero sits at x = -0.35
        //    --- shot cut at 12f ---
        //    Shot 2 (frames 14, 18, 22): hero sits at x = +0.35
        let clip = &seq.tracks[0].clips[0];
        let (clip_height, local_mesh) =
            load_clip_local_mesh(clip, gauge_model::Time::ZERO).unwrap();
        let (w, h) = (fw as usize, fh as usize);
        let cam_rest = AdjointCamera::resting(w, h, 40.0);

        let make_obs = |frame_idx: i64, true_x: f64, luma_phase: f32| -> KeyframeObservation {
            let pose = RigidPose7 {
                x: true_x,
                y: 0.0,
                z: 2.0,
                scale: 1.0,
                rotate_x: 0.0,
                rotate_y: 15.0,
                rotation: 0.0,
            };
            let (world_v, _) = pose_mesh_7dof(&local_mesh, clip_height, cam_rest.aspect(), pose);
            let zbuf = rasterize_zbuf(&world_v, &local_mesh.triangles, &cam_rest);
            let fg: Vec<bool> = zbuf.iter().map(|z| z.is_finite()).collect();
            let mask = BinaryMask {
                width: w,
                height: h,
                fg,
            };
            let mut luma = vec![0.15f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    if mask.fg[y * w + x] {
                        let gx = (x as f32 * 0.25 + luma_phase).sin() * 0.3 + 0.55;
                        let gy = (y as f32 * 0.25).cos() * 0.2;
                        luma[y * w + x] = (gx + gy).clamp(0.05, 0.95);
                    }
                }
            }
            KeyframeObservation {
                at: seq.rate.time_of(frame_idx),
                cam: cam_rest,
                target: TargetSdf::from_mask(&mask),
                luma,
            }
        };

        let obs = vec![
            make_obs(2, -0.35, 0.0),
            make_obs(6, -0.35, 0.05),
            make_obs(10, -0.35, 0.10),
            make_obs(14, 0.35, 2.0),
            make_obs(18, 0.35, 2.05),
            make_obs(22, 0.35, 2.10),
        ];
        let cut_before: Vec<bool> = (0..obs.len())
            .map(|k| k > 0 && straddles_shot_cut(obs[k - 1].at, obs[k].at, &cuts))
            .collect();
        assert_eq!(cut_before, vec![false, false, false, true, false, false]);

        // Verify `build_interior_pairs` skips the cross-cut optical flow pair at k=3.
        let pairs_gated = build_interior_pairs(&obs, &cut_before);
        assert!(
            pairs_gated[3].is_none(),
            "cross-cut interior optical flow pair must be skipped at cut boundary k=3"
        );
        assert!(
            pairs_gated[1].is_some() && pairs_gated[4].is_some(),
            "intra-shot interior optical flow pairs must remain active"
        );

        let neutral_init = RigidPose7 {
            x: 0.0,
            y: 0.0,
            z: 2.0,
            scale: 1.0,
            rotate_x: 0.0,
            rotate_y: 15.0,
            rotation: 0.0,
        };
        let init_all = vec![neutral_init; obs.len()];

        // Solve full 6-keyframe sequence WITH shot-cut gating vs Shot 2 solved standalone.
        let (poses_gated, _, _, _) = solve_rigid_4d_observations(
            &local_mesh,
            "hero",
            clip_height,
            &obs,
            &cut_before,
            &init_all,
            false,
            24,
        );
        let (poses_shot2_only, _, _, _) = solve_rigid_4d_observations(
            &local_mesh,
            "hero",
            clip_height,
            &obs[3..6],
            &[false, false, false],
            &init_all[3..6],
            false,
            24,
        );
        for i in 0..3 {
            let a = poses_gated[3 + i].to_array();
            let b = poses_shot2_only[i].to_array();
            let max_diff = a
                .iter()
                .zip(&b)
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-12,
                "cut-gated Shot 2 keyframe {i} must equal standalone Shot 2 with zero cross-cut leakage: max_diff={max_diff:.3e}"
            );
        }

        // Control: WITHOUT cut gating, Shot 1 (-0.35) measurably smears/pulls Shot 2's boundary
        // keyframe (k=3) and Shot 1's last keyframe (k=2) toward each other!
        let (poses_ungated, _, _, _) = solve_rigid_4d_observations(
            &local_mesh,
            "hero",
            clip_height,
            &obs,
            &[false; 6],
            &init_all,
            false,
            24,
        );
        let gated_err_k3 = (poses_gated[3].x - 0.35).abs();
        let ungated_err_k3 = (poses_ungated[3].x - 0.35).abs();
        let smear_delta = (poses_gated[3].x - poses_ungated[3].x).abs()
            + (poses_gated[2].x - poses_ungated[2].x).abs();
        assert!(
            gated_err_k3 < 0.05 && smear_delta > 0.03,
            "cut gating must eliminate cross-cut smear: gated_x2={:.4}, ungated_x2={:.4}, gated_x3={:.4} (err={:.4}), ungated_x3={:.4} (err={:.4})",
            poses_gated[2].x,
            poses_ungated[2].x,
            poses_gated[3].x,
            gated_err_k3,
            poses_ungated[3].x,
            ungated_err_k3
        );
    }

    /// A `.glb` whose accessors say more than its bytes hold has nothing set aside or read by
    /// what they say: indices said to be more than their view holds are read as far as it
    /// holds them, as they always were, even 2^40 of them (which once asked for 4 TiB and
    /// aborted); and indices past the corners they name, and a stride that overflows (which
    /// once panicked), are refused.
    #[test]
    fn a_glb_whose_accessors_overrun_its_bytes_reads_what_they_hold_or_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let file = |index_count: u64, stride: u64, last: u16| {
            let mut bin: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            for index in [0u16, 1, last, 0] {
                bin.extend(index.to_le_bytes());
            }
            let gltf = serde_json::json!({
                "asset": {"version": "2.0"},
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
                "buffers": [{"byteLength": bin.len()}],
                "bufferViews": [
                    {"buffer": 0, "byteLength": 36, "byteStride": stride},
                    {"buffer": 0, "byteOffset": 36, "byteLength": 6},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 1, "componentType": 5123, "count": index_count, "type": "SCALAR"},
                ],
            });
            gauge_geom::glb::write(gltf.to_string().as_bytes(), &bin)
        };
        let path = folder.path().join("hostile.glb");
        std::fs::write(&path, file(3, 12, 2)).unwrap();
        assert_eq!(read_glb_geometry(&path).unwrap().1, [[0, 1, 2]]);
        for (what, bytes) in [
            (
                "an index accessor of 4 elements in a view of 3",
                file(4, 12, 2),
            ),
            ("an index accessor of 2^40 elements", file(1 << 40, 12, 2)),
        ] {
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(read_glb_geometry(&path).unwrap().1, [[0, 1, 2]], "{what}");
            assert!(local_mesh_from_glb(&path).is_ok(), "{what}");
        }
        for (what, bytes) in [
            ("an index past its corners", file(3, 12, 0xFFFF)),
            ("a stride that overflows", file(3, u64::MAX, 2)),
        ] {
            std::fs::write(&path, bytes).unwrap();
            assert!(read_glb_geometry(&path).is_err(), "{what} was read");
            assert!(local_mesh_from_glb(&path).is_err(), "{what} was read");
        }
    }

    /// A triangle of three float corners and its three indices, in `.glb`'s JSON and buffer,
    /// with each corner on joint 0 of a skin: what `change` makes of it.
    fn triangle(change: impl FnOnce(&mut Value)) -> (Value, Vec<u8>) {
        let mut bin: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        for index in [0u16, 1, 2, 0] {
            bin.extend(index.to_le_bytes());
        }
        // Joints, four bytes a corner, then weights, four floats a corner.
        bin.extend([0u8; 12]);
        for _ in 0..3 {
            for weight in [1.0f32, 0.0, 0.0, 0.0] {
                bin.extend(weight.to_le_bytes());
            }
        }
        let mut gltf = serde_json::json!({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3},
                "indices": 1,
            }]}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 6},
                {"buffer": 0, "byteOffset": 44, "byteLength": 12},
                {"buffer": 0, "byteOffset": 56, "byteLength": 48},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"},
            ],
        });
        change(&mut gltf);
        (gltf, bin)
    }

    /// The `.glb` of [`triangle`] as written.
    fn triangle_glb(change: impl FnOnce(&mut Value)) -> Vec<u8> {
        let (gltf, bin) = triangle(change);
        gauge_geom::glb::write(gltf.to_string().as_bytes(), &bin)
    }

    /// `bytes` with the word at `at` said otherwise.
    fn said(mut bytes: Vec<u8>, at: usize, word: u32) -> Vec<u8> {
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        bytes
    }

    #[test]
    fn a_glb_is_fitted_by_the_bytes_it_has_whatever_its_header_says() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("model.glb");
        let read = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            read_glb_geometry(&path).map_err(|error| error.to_string())
        };
        let whole = triangle_glb(|_| {});
        let twin = read(&whole).unwrap();
        assert_eq!(twin.1, [[0, 1, 2]]);
        let json_end = 20 + u32::from_le_bytes(whole[12..16].try_into().unwrap()) as usize;
        let mut trailing = whole.clone();
        trailing.extend([0xFF; 8]);
        for (what, bytes) in [
            ("a length past its end", said(whole.clone(), 8, u32::MAX)),
            (
                "a length that ends before its buffer's chunk",
                said(whole.clone(), 8, json_end as u32),
            ),
            (
                "a length that ends inside its buffer",
                said(whole.clone(), 8, json_end as u32 + 12),
            ),
            (
                "a length short of its header and JSON",
                said(whole.clone(), 8, 4),
            ),
            ("version 1", said(whole.clone(), 4, 1)),
            (
                "its first chunk not said to be JSON",
                said(whole.clone(), 16, 0),
            ),
            ("a chunk past its end after its buffer", trailing),
        ] {
            assert_eq!(read(&bytes), Ok(twin.clone()), "{what}");
        }
        let not_glb = |error: std::result::Result<GlbGeometry, String>| {
            error.is_err_and(|error| error.contains("is not a binary glTF 2.0"))
        };
        assert!(not_glb(read(&whole[..19])), "too short");
        assert!(not_glb(read(&said(whole.clone(), 0, 0))), "not glTF");
        assert_eq!(
            read(&said(whole.clone(), 12, u32::MAX)),
            Err("truncated GLB JSON chunk".to_owned()),
            "a JSON chunk past its end"
        );
        // A buffer cut short is none, and its corners are nowhere.
        assert!(
            read(&whole[..whole.len() - 1]).is_err(),
            "a buffer cut short"
        );
    }

    #[test]
    fn a_glb_is_fitted_as_it_always_was_where_that_reads_within_its_bytes() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("model.glb");
        let read = |change: &dyn Fn(&mut Value)| {
            std::fs::write(&path, triangle_glb(change)).unwrap();
            read_glb_geometry(&path).map_err(|error| error.to_string())
        };
        let twin = read(&|_| {}).unwrap();
        // Its view of its corners names no buffer: the file's one.
        assert_eq!(
            read(&|gltf| gltf["bufferViews"][0] = serde_json::json!({"byteLength": 36})),
            Ok(twin.clone())
        );
        // Its corners have no type: they are three floats each all the same.
        assert_eq!(
            read(&|gltf| gltf["accessors"][0]["type"] = Value::Null),
            Ok(twin.clone())
        );
        // Its indices said as one element of three: read a number at a time, as they always
        // were.
        assert_eq!(
            read(&|gltf| gltf["accessors"][1]["type"] = "VEC3".into()),
            Ok(twin.clone())
        );
        // A node's place read a number at a time: a matrix with a number left out has the
        // identity's there, and a translation of two numbers moves by them.
        let mut matrix: Vec<Value> = [2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]
            .map(Value::from)
            .to_vec();
        matrix.extend([Value::Null, 5.0.into(), 0.0.into(), 1.0.into()]);
        let (positions, _) = read(&|gltf| {
            gltf["nodes"] = serde_json::json!([{"mesh": 0, "matrix": matrix}]);
        })
        .unwrap();
        assert_eq!(positions[1], [2.0, 5.0, 0.0]);
        let (positions, _) = read(&|gltf| {
            gltf["nodes"] = serde_json::json!([{"mesh": 0, "translation": [3.0, 4.0]}]);
        })
        .unwrap();
        assert_eq!(positions[1], [4.0, 4.0, 0.0]);
        // Corners that start past their view are refused, as they always were.
        assert!(
            read(&|gltf| gltf["accessors"][0]["byteOffset"] = 40.into()).is_err(),
            "corners past their view"
        );
        // A view of a buffer the file does not have is refused: there is no telling what its
        // numbers are.
        assert!(
            read(&|gltf| gltf["bufferViews"][0]["buffer"] = 1.into()).is_err(),
            "a view of a second buffer"
        );
        // A sparse accessor whose numbers would not be read refuses nothing: corners of shorts
        // pass their primitive over, and indices of floats are none, as they always were.
        let sparse = serde_json::json!({"count": 1, "indices": {"bufferView": 1, "componentType": 5123}, "values": {"bufferView": 0}});
        let beside = |first: Value| {
            move |gltf: &mut Value| {
                let mut accessor = gltf["accessors"][0].clone();
                for (key, value) in first.as_object().unwrap() {
                    accessor[key] = value.clone();
                }
                gltf["accessors"].as_array_mut().unwrap().push(accessor);
                let primitive = gltf["meshes"][0]["primitives"][0].clone();
                gltf["meshes"][0]["primitives"] = serde_json::json!([
                    {"attributes": {"POSITION": 4}},
                    primitive,
                ]);
            }
        };
        assert_eq!(
            read(&beside(
                serde_json::json!({"componentType": 5123, "sparse": sparse.clone()})
            )),
            Ok(twin.clone()),
            "sparse corners of shorts"
        );
        let (positions, triangles) = read(&|gltf: &mut Value| {
            let mut indices = gltf["accessors"][1].clone();
            indices["componentType"] = 5126.into();
            indices["sparse"] = sparse.clone();
            gltf["accessors"].as_array_mut().unwrap().push(indices);
            let primitive = gltf["meshes"][0]["primitives"][0].clone();
            let mut floats = primitive.clone();
            floats["indices"] = 4.into();
            gltf["meshes"][0]["primitives"] = serde_json::json!([floats, primitive]);
        })
        .unwrap();
        assert_eq!((positions.len(), triangles), (6, vec![[3, 4, 5]]));
        // Read, a sparse accessor's numbers are not its view's: refused.
        assert!(
            read(&|gltf| gltf["accessors"][0]["sparse"] = sparse.clone()).is_err(),
            "sparse corners of floats"
        );
    }

    #[test]
    fn a_cage_under_a_ring_of_nodes_is_refused_and_does_not_hang() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("ring.glb");
        let mesh = |nodes: Value, joints: [usize; 2]| {
            triangle_glb(|gltf| {
                gltf["nodes"] = nodes;
                gltf["skins"] = serde_json::json!([{"joints": joints}]);
            })
        };
        for (what, nodes, joints) in [
            (
                "nodes 0 and 1 each under the other, and joint 2 under them",
                serde_json::json!([
                    {"children": [1, 2]}, {"children": [0]}, {}, {}, {"mesh": 0, "skin": 0},
                ]),
                [2, 3],
            ),
            (
                // Node 1, named four times, makes the names as many as the nodes.
                "joint 4 under nodes 2 and 3, each under the other, which nothing leads to",
                serde_json::json!([
                    {"children": [1, 1, 1, 1]}, {}, {"children": [3]}, {"children": [2, 4]}, {},
                    {"mesh": 0, "skin": 0},
                ]),
                [4, 1],
            ),
        ] {
            std::fs::write(&path, mesh(nodes, joints)).unwrap();
            let (sent, read) = std::sync::mpsc::channel();
            let reading = path.clone();
            std::thread::spawn(move || {
                let cage = local_mesh_from_glb(&reading).map(|_| ());
                let corners = read_glb_geometry(&reading).map(|_| ());
                let _ = sent.send([cage, corners].map(|read| read.map_err(|why| why.to_string())));
            });
            let read = read
                .recv_timeout(std::time::Duration::from_secs(20))
                .unwrap_or_else(|_| panic!("{what}: read without end"));
            let ring = Err("GLB: its nodes go round in a ring".to_owned());
            assert_eq!(read, [ring.clone(), ring], "{what}");
        }
        // The same nodes with no ring hang the cage nowhere it cannot read.
        let tree = serde_json::json!([
            {"children": [1, 2]}, {}, {}, {}, {"mesh": 0, "skin": 0},
        ]);
        std::fs::write(&path, mesh(tree, [2, 3])).unwrap();
        let (_, no_cage) = local_mesh_from_glb(&path).unwrap();
        assert_eq!(no_cage, None);
    }

    #[test]
    fn a_glb_puts_its_meshes_where_its_nodes_do_however_it_lists_them() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("nodes.glb");
        // A mesh under a node moved and turned, sized and moved itself, and a second under
        // it placed by a matrix: listed from the top down, and from the bottom up.
        let top = |under: usize| {
            serde_json::json!({
                "translation": [1.0, 2.0, 3.0], "rotation": [0.0, 0.6, 0.0, 0.8],
                "children": [under],
            })
        };
        let middle = |under: usize| {
            serde_json::json!({
                "scale": [2.0, 0.5, 1.5], "translation": [0.25, 0.0, -1.0], "mesh": 0,
                "children": [under],
            })
        };
        let bottom = serde_json::json!({
            "matrix": [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0.5, 0.25, 0.125, 1], "mesh": 0,
        });
        let read = |nodes: Value| {
            std::fs::write(&path, triangle_glb(|gltf| gltf["nodes"] = nodes)).unwrap();
            let (corners, triangles) = read_glb_geometry(&path).unwrap();
            assert_eq!(triangles, [[0, 1, 2], [3, 4, 5]]);
            corners
                .iter()
                .map(|corner| corner.map(f32::to_bits))
                .collect::<Vec<_>>()
        };
        let down = read(serde_json::json!([top(1), middle(2), bottom]));
        let up = read(serde_json::json!([bottom, middle(0), top(1)]));
        // The meshes are read in the order of the nodes that hold them.
        assert_eq!(down[..3], up[3..]);
        assert_eq!(down[3..], up[..3]);
        // The corner at the mesh's own middle is where each node's place, after those above
        // it, puts it: a quarter turn and more about y, by the quaternion (0, 0.6, 0, 0.8).
        let turned = |[x, y, z]: [f64; 3]| [0.28 * x + 0.96 * z, y, -0.96 * x + 0.28 * z];
        let placed = |at: [f64; 3]| {
            let [x, y, z] = turned(at);
            [(x + 1.0) as f32, (y + 2.0) as f32, (z + 3.0) as f32]
        };
        let near = |got: [u32; 3], want: [f32; 3]| {
            got.iter()
                .zip(want)
                .all(|(got, want)| (f32::from_bits(*got) - want).abs() < 1e-5)
        };
        assert!(near(down[0], placed([0.25, 0.0, -1.0])), "{:?}", down[0]);
        // The matrix puts its own middle at (0.5, 0.25, 0.125), which the node above sizes.
        assert!(
            near(
                down[3],
                placed([0.25 + 2.0 * 0.5, 0.5 * 0.25, -1.0 + 1.5 * 0.125])
            ),
            "{:?}",
            down[3]
        );
    }

    /// Five corners that zigzag up the plane of x and y, each triangle of their strip facing
    /// +z, with their indices in order (accessor 1) and those of a fan of the first four
    /// (accessor 2), in a `.glb` of these primitives and nodes.
    fn zigzag_glb(primitives: Value, nodes: Value) -> Vec<u8> {
        let corners = [
            [0.0f32, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.0, 2.0],
        ];
        let mut bin: Vec<u8> = corners
            .iter()
            .flat_map(|[x, y]| [*x, *y, 0.0])
            .flat_map(f32::to_le_bytes)
            .collect();
        for index in [0u16, 1, 2, 3, 4, 0, 0, 1, 3, 2] {
            bin.extend(index.to_le_bytes());
        }
        let mut gltf = serde_json::json!({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": primitives}],
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 60},
                {"buffer": 0, "byteOffset": 60, "byteLength": 10},
                {"buffer": 0, "byteOffset": 72, "byteLength": 8},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 5, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 5, "type": "SCALAR"},
                {"bufferView": 2, "componentType": 5123, "count": 4, "type": "SCALAR"},
            ],
        });
        if !nodes.is_null() {
            gltf["nodes"] = nodes;
        }
        gauge_geom::glb::write(gltf.to_string().as_bytes(), &bin)
    }

    /// A primitive's corners make the triangles its `mode` says: a list, a strip or a fan,
    /// by its indices or, with none, as its corners come. Points and lines make none, and
    /// nothing of theirs is read. (Every primitive was once read as a list: a strip of
    /// three triangles as one, and a line as a triangle.)
    #[test]
    fn a_glb_is_read_by_what_its_primitives_say_their_corners_make() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("modes.glb");
        let read = |primitives: Value| {
            std::fs::write(&path, zigzag_glb(primitives, Value::Null)).unwrap();
            read_glb_geometry(&path).map_err(|error| error.to_string())
        };
        let corners = serde_json::json!({"POSITION": 0});
        let strip = [[0, 1, 2], [1, 3, 2], [2, 3, 4]];
        let fan = [[0, 1, 2], [0, 2, 3], [0, 3, 4]];
        let quad = [[0, 1, 3], [0, 3, 2]];
        let list = [[0, 1, 2]];
        for (what, primitive, want, faces_one_way) in [
            (
                "a strip by its indices",
                serde_json::json!({"attributes": corners, "indices": 1, "mode": 5}),
                &strip[..],
                true,
            ),
            (
                "a strip as its corners come",
                serde_json::json!({"attributes": corners, "mode": 5}),
                &strip[..],
                true,
            ),
            (
                "a fan by its indices",
                serde_json::json!({"attributes": corners, "indices": 2, "mode": 6}),
                &quad[..],
                true,
            ),
            (
                "a fan as its corners come",
                serde_json::json!({"attributes": corners, "mode": 6}),
                &fan[..],
                false,
            ),
            (
                "a list said to be one",
                serde_json::json!({"attributes": corners, "indices": 1, "mode": 4}),
                &list[..],
                true,
            ),
            (
                "a list not said to be one",
                serde_json::json!({"attributes": corners}),
                &list[..],
                true,
            ),
        ] {
            let (points, triangles) = read(serde_json::json!([primitive])).expect(what);
            assert_eq!(points.len(), 5, "{what}");
            assert_eq!(triangles, want, "{what}");
            // Each faces +z, where the corners were laid for it: a fan of the zigzag folds.
            if !faces_one_way {
                continue;
            }
            for [a, b, c] in triangles
                .iter()
                .map(|three| three.map(|at| points[at as usize]))
            {
                let across = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                assert!(across > 0.0, "{what}: {a:?} {b:?} {c:?}");
            }
        }
        // A second primitive's corners are numbered after the first's.
        let (points, triangles) = read(serde_json::json!([
            {"attributes": corners, "mode": 5},
            {"attributes": corners, "indices": 2, "mode": 6},
        ]))
        .unwrap();
        assert_eq!(points.len(), 10);
        assert_eq!(triangles[..3], strip);
        assert_eq!(triangles[3..], [[5, 6, 8], [5, 8, 7]]);
        // Points, lines, a loop and a strip of them, and what glTF has no name for.
        for mode in [0, 1, 2, 3, 7] {
            let no_sides = serde_json::json!({"attributes": corners, "indices": 1, "mode": mode});
            assert_eq!(
                read(serde_json::json!([no_sides])),
                Err("GLB contained no readable triangle primitives".to_owned()),
                "mode {mode} alone"
            );
            let (points, triangles) =
                read(serde_json::json!([no_sides, {"attributes": corners}, no_sides]))
                    .unwrap_or_else(|why| panic!("mode {mode} beside a list: {why}"));
            assert_eq!(
                (points.len(), &triangles[..]),
                (5, &list[..]),
                "mode {mode}"
            );
        }
    }

    /// A node that mirrors its mesh (glTF 2.0 §3.7.4) turns its triangles over, and they are
    /// read turned back, each facing as the file made it: the way its own +z goes under the
    /// node. (They were once read as they were named, facing inward.)
    #[test]
    fn a_glb_mirrored_by_its_node_faces_as_the_file_made_it() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("mirrored.glb");
        let strip = serde_json::json!([{"attributes": {"POSITION": 0}, "mode": 5}]);
        let read = |nodes: Value| {
            std::fs::write(&path, zigzag_glb(strip.clone(), nodes)).unwrap();
            read_glb_geometry(&path).unwrap()
        };
        let as_named = [[0, 1, 2], [1, 3, 2], [2, 3, 4]];
        let turned_back = as_named.map(|[a, b, c]| [a, c, b]);
        let z_mirror = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1];
        // Each with which way a face that looked along +z looks under it.
        for (what, nodes, mirrored, faces) in [
            ("no node", Value::Null, false, 1.0),
            (
                "a node that sizes it",
                serde_json::json!([{"mesh": 0, "scale": [2.0, 3.0, 4.0]}]),
                false,
                1.0,
            ),
            (
                "a node that turns it half round x",
                serde_json::json!([{"mesh": 0, "rotation": [1.0, 0.0, 0.0, 0.0]}]),
                false,
                -1.0,
            ),
            (
                "a node that mirrors it across x",
                serde_json::json!([{"mesh": 0, "scale": [-1.0, 1.0, 1.0]}]),
                true,
                1.0,
            ),
            (
                "a matrix that mirrors it across z",
                serde_json::json!([{"mesh": 0, "matrix": z_mirror}]),
                true,
                -1.0,
            ),
            (
                "a node under one that mirrors",
                serde_json::json!([
                    {"mesh": 0, "translation": [1.0, 0.0, 0.0]},
                    {"scale": [1.0, -1.0, 1.0], "children": [0]},
                ]),
                true,
                1.0,
            ),
            (
                "a node that mirrors under one that mirrors",
                serde_json::json!([
                    {"mesh": 0, "scale": [-1.0, 1.0, 1.0]},
                    {"scale": [1.0, -1.0, 1.0], "children": [0]},
                ]),
                false,
                1.0,
            ),
            (
                "a node that mirrors across all three",
                serde_json::json!([{"mesh": 0, "scale": [-1.0, -1.0, -1.0]}]),
                true,
                -1.0,
            ),
        ] {
            let (points, triangles) = read(nodes);
            let want = if mirrored { turned_back } else { as_named };
            assert_eq!(triangles, want, "{what}");
            for [a, b, c] in triangles
                .iter()
                .map(|three| three.map(|at| points[at as usize]))
            {
                let across = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                assert!(across * faces > 0.0, "{what}: {a:?} {b:?} {c:?}");
            }
        }
        // One mesh under two nodes is turned back under the one that mirrors it alone.
        let (_, triangles) = read(serde_json::json!([
            {"mesh": 0},
            {"mesh": 0, "scale": [1.0, 1.0, -1.0]},
        ]));
        assert_eq!(triangles[..3], as_named);
        assert_eq!(
            triangles[3..],
            turned_back.map(|three| three.map(|at| at + 5))
        );
    }
}
