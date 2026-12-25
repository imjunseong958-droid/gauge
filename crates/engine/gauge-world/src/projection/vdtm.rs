//! Render-time on-the-fly multi-view camera projection (VDTM / Unstructured Lumigraph Rendering)
//! with exact analytical ray-plane differentials and depth-gated Heckbert EWA pullback filtering.
//!
//! Unlike UV atlas baking ([`super::project_multiframe_uv`]), this renders any novel calibrated
//! camera view directly on the authored triangle mesh via [`gauge_geom::bvh::TriangleBvh`] — **no
//! UV parameterization or intermediate bake is required**. At each hit pixel `(x + 0.5, y + 0.5)`,
//! the exact world-space pixel footprint `(dp/dx, dp/dy)` pushes through each visible reference
//! camera's Jacobian into the shared 4-corner `zbuf`-gated EWA sampler, then blends the top-$K$
//! views using $C^0$-continuous `q_0`-normalized Buehler et al. (2001) Unstructured Lumigraph
//! weights with exact epipole identity.

use gauge_geom::bvh::{try_unit3, TriangleBvh};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use gauge_media::error::{EngineError, Result};

use super::math::{
    clamp_metric_f32, compute_trust_u8, cross3, dot3, linear_to_srgb_u8, norm3, sub3,
};
use super::sheaf::{solve_sheaf_exposure, ExposureMode, OverlapSample, SheafHarmonization};
use super::{
    align_deformed_normals, compute_vertex_normals, prepare_observations,
    sample_prepared_observation, validate_camera_labeled, validate_geometry, validate_observations,
    validate_pose_labeled, BakeTolerances, FrameObservation, RigidFramePose, WorldCameraKey,
    MAX_ATLAS_SIDE, MAX_SHEAF_PROBES, NEAR_CLIP_AHEAD,
};

const MAX_PENALTY_WEIGHT: f64 = 1e6;
const EPIPOLE_TOL: f64 = 1e-7;

/// Cached BVH primary ray hit for one novel-view pixel.
#[derive(Clone, Copy)]
struct PrimaryHit {
    ray: [f64; 3],
    tri_index: u32,
    bary: [f64; 3],
    t_hit: f64,
}

type LocalTangents = ([f64; 3], [f64; 3]);
type BaryDerivs = ((f64, f64), (f64, f64));

/// Borrowed authored canonical mesh geometry for UV-free render-time VDTM projection.
#[derive(Clone, Copy, Debug)]
pub struct VdtmMeshRef<'a> {
    pub positions: &'a [[f64; 3]],
    pub normals: Option<&'a [[f64; 3]]>,
    pub triangles: &'a [[u32; 3]],
}

/// Parameters controlling on-the-fly VDTM / Unstructured Lumigraph Rendering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VdtmConfig {
    /// Treat surfaces as double-sided by flipping normals toward the camera when `n · v < 0`.
    /// When `false`, back-facing primary hits in the novel view are culled.
    #[serde(default = "default_true")]
    pub double_sided: bool,
    /// Relative self-occlusion depth tolerance (`[0, 1]`).
    #[serde(default = "default_depth_tol_rel")]
    pub depth_tol_rel: f64,
    /// Absolute self-occlusion depth tolerance in frame heights (`[0, 10]`).
    #[serde(default = "default_depth_tol_abs")]
    pub depth_tol_abs: f64,
    /// Minimum view cosine `n · v` accepted (`[0, 1]`).
    #[serde(default = "default_min_view_cos")]
    pub min_view_cos: f64,
    /// Maximum number of lowest-penalty visible reference cameras blended per pixel (`1..=32`).
    #[serde(default = "default_k_nearest")]
    pub k_nearest: usize,
    /// Weight on angular deviation (radians) between novel and reference view rays (`[0, 1e6]`).
    #[serde(default = "default_angular_weight")]
    pub angular_weight: f64,
    /// Weight on magnification/undersampling resolution penalty `max(0, 1/sigma_min - 1)` (`[0, 1e6]`).
    #[serde(default = "default_resolution_weight")]
    pub resolution_weight: f64,
    /// Positive smoothing scale retained for schema compatibility and tie tolerances (`> 0`).
    #[serde(default = "default_epipole_blend_eps")]
    pub epipole_blend_eps: f64,
    /// Cellular-sheaf exposure/white-balance harmonization across overlapping reference frames.
    #[serde(default)]
    pub exposure_mode: ExposureMode,
    /// Preferred anchor frame index for sheaf exposure harmonization (gauge fixed to `1.0`).
    #[serde(default)]
    pub exposure_anchor: usize,
    /// Reference linear-light sensor noise sigma used to calibrate continuous `trust_u8`.
    #[serde(default = "default_sensor_sigma")]
    pub sensor_sigma: f64,
    /// Optional rigid object pose applied to the mesh in the novel camera view.
    #[serde(default)]
    pub novel_pose: Option<RigidFramePose>,
    /// Optional non-rigid deformed canonical vertices for the novel camera view (`N × 3`).
    #[serde(default)]
    pub novel_deformed_positions: Option<Vec<[f64; 3]>>,
}

const fn default_true() -> bool {
    true
}
const fn default_depth_tol_rel() -> f64 {
    0.02
}
const fn default_depth_tol_abs() -> f64 {
    0.006
}
const fn default_min_view_cos() -> f64 {
    0.05
}
const fn default_k_nearest() -> usize {
    4
}
const fn default_angular_weight() -> f64 {
    1.0
}
const fn default_resolution_weight() -> f64 {
    0.35
}
const fn default_epipole_blend_eps() -> f64 {
    1e-3
}
const fn default_sensor_sigma() -> f64 {
    0.02
}

impl Default for VdtmConfig {
    fn default() -> Self {
        Self {
            double_sided: true,
            depth_tol_rel: default_depth_tol_rel(),
            depth_tol_abs: default_depth_tol_abs(),
            min_view_cos: default_min_view_cos(),
            k_nearest: default_k_nearest(),
            angular_weight: default_angular_weight(),
            resolution_weight: default_resolution_weight(),
            epipole_blend_eps: default_epipole_blend_eps(),
            exposure_mode: ExposureMode::Off,
            exposure_anchor: 0,
            sensor_sigma: default_sensor_sigma(),
            novel_pose: None,
            novel_deformed_positions: None,
        }
    }
}

/// Output of [`render_vdtm_view`]: novel-view radiance and continuous epistemic diagnostics.
#[derive(Clone, Debug)]
pub struct VdtmResult {
    pub width: u32,
    pub height: u32,
    /// Rendered sRGB `u8` RGB buffer (`width * height * 3`; `[0, 0, 0]` on background/unobserved).
    pub rgb_u8: Vec<u8>,
    /// Linear-light RGB buffer (`width * height`).
    pub linear_rgb: Vec<[f32; 3]>,
    /// Binary silhouette coverage mask (`255` where primary ray hits mesh, `0` on background).
    pub alpha_u8: Vec<u8>,
    /// Continuous epistemic trust (`0` strictly on background or unobserved mesh pixels).
    pub trust_u8: Vec<u8>,
    /// Continuously weighted observation precision across blended source views (`width * height`).
    pub precision: Vec<f32>,
    /// Raw-weight multi-view RMS disagreement across all visible source views (`width * height`).
    pub residual: Vec<f32>,
    /// Novel-camera forward depth in frame heights (capped at `f32::MAX`; `f32::INFINITY` on background).
    pub depth_f32: Vec<f32>,
    /// Total number of visible reference frames per pixel (`0` on background/unobserved).
    pub observation_count: Vec<u16>,
    /// Number of pixels whose primary ray hit the authored mesh.
    pub mesh_pixels: usize,
    /// Number of mesh pixels observed by at least one reference view.
    pub observed_pixels: usize,
    /// Fraction `observed_pixels / mesh_pixels` in `[0, 1]`.
    pub observed_ratio: f64,
    /// Cellular-sheaf harmonization gains and 1-cocycle frustration RMS.
    pub sheaf: SheafHarmonization,
}

impl VdtmResult {
    /// Zero-copy natural-parameter epistemic field view over this VDTM novel-view render.
    pub fn epistemic_field(&self) -> super::EpistemicFieldView<'_> {
        super::EpistemicFieldView {
            width: self.width,
            height: self.height,
            support_samples: self.mesh_pixels,
            linear_rgb: &self.linear_rgb,
            rgb_u8: &self.rgb_u8,
            precision: &self.precision,
            residual: &self.residual,
            observation_count: &self.observation_count,
            trust_u8: &self.trust_u8,
            anisotropy: None,
        }
    }

    /// Compute `(mean_precision, mean_residual, max_residual)` across observed pixels.
    pub fn summary_stats(&self) -> (f64, f64, f64) {
        super::field::summary_stats_raw(
            &self.precision,
            &self.residual,
            &self.observation_count,
            true,
        )
    }
}

/// Validate scalar and pose fields of [`VdtmConfig`] prior to loading large mesh/image files.
pub(crate) fn validate_vdtm_config_scalars(cfg: &VdtmConfig) -> Result<()> {
    if !(cfg.depth_tol_rel.is_finite() && (0.0..=1.0).contains(&cfg.depth_tol_rel)) {
        return Err(EngineError::msg(format!(
            "depth_tol_rel ({}) must be finite and within [0, 1]",
            cfg.depth_tol_rel
        )));
    }
    if !(cfg.depth_tol_abs.is_finite() && (0.0..=10.0).contains(&cfg.depth_tol_abs)) {
        return Err(EngineError::msg(format!(
            "depth_tol_abs ({}) must be finite and within [0, 10]",
            cfg.depth_tol_abs
        )));
    }
    if !(cfg.min_view_cos.is_finite() && (0.0..=1.0).contains(&cfg.min_view_cos)) {
        return Err(EngineError::msg(format!(
            "min_view_cos ({}) must be finite and within [0, 1]",
            cfg.min_view_cos
        )));
    }
    if cfg.k_nearest == 0 || cfg.k_nearest > 32 {
        return Err(EngineError::msg(format!(
            "k_nearest ({}) must be within 1..=32",
            cfg.k_nearest
        )));
    }
    if !(cfg.angular_weight.is_finite() && (0.0..=MAX_PENALTY_WEIGHT).contains(&cfg.angular_weight))
    {
        return Err(EngineError::msg(format!(
            "angular_weight ({}) must be finite and within [0, {MAX_PENALTY_WEIGHT}]",
            cfg.angular_weight
        )));
    }
    if !(cfg.resolution_weight.is_finite()
        && (0.0..=MAX_PENALTY_WEIGHT).contains(&cfg.resolution_weight))
    {
        return Err(EngineError::msg(format!(
            "resolution_weight ({}) must be finite and within [0, {MAX_PENALTY_WEIGHT}]",
            cfg.resolution_weight
        )));
    }
    if !(cfg.epipole_blend_eps.is_finite()
        && cfg.epipole_blend_eps > 0.0
        && cfg.epipole_blend_eps <= MAX_PENALTY_WEIGHT)
    {
        return Err(EngineError::msg(format!(
            "epipole_blend_eps ({}) must be finite and within (0, {MAX_PENALTY_WEIGHT}]",
            cfg.epipole_blend_eps
        )));
    }
    if !(cfg.sensor_sigma.is_finite() && cfg.sensor_sigma >= 0.0) {
        return Err(EngineError::msg(format!(
            "sensor_sigma ({}) must be finite and non-negative",
            cfg.sensor_sigma
        )));
    }
    if let Some(pose) = cfg.novel_pose {
        validate_pose_labeled("novel_pose", pose)?;
    }
    Ok(())
}

pub(crate) fn validate_vdtm_config(cfg: &VdtmConfig, n_verts: usize) -> Result<()> {
    validate_vdtm_config_scalars(cfg)?;
    if let Some(dp) = &cfg.novel_deformed_positions {
        if dp.len() != n_verts {
            return Err(EngineError::msg(format!(
                "novel_deformed_positions count {} != vertex count {n_verts}",
                dp.len()
            )));
        }
        for (vi, p) in dp.iter().enumerate() {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(EngineError::msg(format!(
                    "novel_deformed_positions vertex {vi} contains non-finite coordinates"
                )));
            }
        }
    }
    Ok(())
}

/// Prescaled, cancellation-free conversion of a tangent vector `dp` lying on triangle edges
/// `(e1, e2)` into barycentric derivatives `(db1, db2)` using Lagrange's identity
/// `det = ||e1 × e2||^2`.
#[inline]
pub(crate) fn world_tangent_to_bary_deriv(
    e1: [f64; 3],
    e2: [f64; 3],
    dp: [f64; 3],
) -> Option<(f64, f64)> {
    let se = e1
        .iter()
        .chain(e2.iter())
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    if !(se > 0.0 && se.is_finite()) {
        return None;
    }
    let sd = dp[0].abs().max(dp[1].abs()).max(dp[2].abs());
    if sd == 0.0 {
        return Some((0.0, 0.0));
    }
    if !sd.is_finite() {
        return None;
    }
    let e1s = [e1[0] / se, e1[1] / se, e1[2] / se];
    let e2s = [e2[0] / se, e2[1] / se, e2[2] / se];
    let dps = [dp[0] / sd, dp[1] / sd, dp[2] / sd];
    let ns = cross3(e1s, e2s);
    let det_s = dot3(ns, ns);
    if !(det_s.is_finite() && det_s > 1e-24) {
        return None;
    }
    let g00 = dot3(e1s, e1s);
    let g01 = dot3(e1s, e2s);
    let g11 = dot3(e2s, e2s);
    let rhs0 = dot3(dps, e1s);
    let rhs1 = dot3(dps, e2s);
    let scale = sd / se;
    let inv = 1.0 / det_s;
    let db1 = ((g11 * rhs0 - g01 * rhs1) * inv) * scale;
    let db2 = ((-g01 * rhs0 + g00 * rhs1) * inv) * scale;
    (db1.is_finite() && db2.is_finite()).then_some((db1, db2))
}

/// Exact analytical ray-plane differential `(dp/dx, dp/dy)` in world space using unit-normalized
/// triangle plane normal `n_hat` so tiny/large triangles remain scale-invariant.
#[inline]
fn ray_plane_differential(
    t: f64,
    ray: [f64; 3],
    dr_dx: [f64; 3],
    dr_dy: [f64; 3],
    e1_w: [f64; 3],
    e2_w: [f64; 3],
) -> Option<([f64; 3], [f64; 3])> {
    let se = e1_w
        .iter()
        .chain(e2_w.iter())
        .fold(0.0f64, |acc, v| acc.max(v.abs()));
    if !(se > 0.0 && se.is_finite()) {
        return None;
    }
    let e1s = [e1_w[0] / se, e1_w[1] / se, e1_w[2] / se];
    let e2s = [e2_w[0] / se, e2_w[1] / se, e2_w[2] / se];
    let n_hat = try_unit3(cross3(e1s, e2s))?;
    gauge_geom::epistemic::ray_plane_differential(t, ray, dr_dx, dr_dy, n_hat)
}

/// Prescaled exact 2×2 `f64` smallest singular value `sigma_min(J)` without squaring `J` or
/// truncating to `f32` (immune to rotated quantization collapse and ultra-dense overflow).
#[inline]
fn jacobian_sigma_min(j: [[f64; 2]; 2]) -> f64 {
    let [[a, b], [c, d]] = j;
    let sc = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    if !(sc > 0.0 && sc.is_finite()) {
        return 0.0;
    }
    let (a, b, c, d) = (a / sc, b / sc, c / sc, d / sc);
    let smax = 0.5 * ((a + d).hypot(c - b) + (a - d).hypot(c + b));
    if smax > 0.0 && smax.is_finite() {
        let smin = sc * ((a * d - b * c).abs() / smax);
        if smin.is_finite() {
            smin
        } else {
            f64::MAX
        }
    } else {
        0.0
    }
}

/// Exact scale-invariant angle between two nonzero directions via `atan2(||a × b||, a · b)`.
#[inline]
fn angle_between_dirs(a: [f64; 3], b: [f64; 3]) -> f64 {
    let c = cross3(a, b);
    norm3(c).atan2(dot3(a, b))
}

#[derive(Clone, Copy)]
struct VdtmCandidate {
    frame: usize,
    rgb: [f64; 3],
    geom_weight: f64,
    quality_weight: f64,
    penalty: f64,
    metric: [f64; 3],
}

/// Compute $C^0$-continuous `q_0`-normalized Buehler ULR raw weights (in `[0, 1]` before
/// `quality_weight` scaling) over `cands` sorted by ascending `penalty`.
///
/// Guarantees:
/// 1. Exact epipole identity when `penalty <= EPIPOLE_TOL` (`q_i == 0`).
/// 2. Strict $C^0$ continuity across both `EPIPOLE_TOL` and the `k_nearest` cutoff swap boundary
///    `p_thresh = cands[take_k].penalty`.
/// 3. Exact symmetry across any number of tied equal-penalty cameras (when `q_0 == q_thresh`).
fn ulr_blend_weights(cands: &[VdtmCandidate], k_nearest: usize, out: &mut Vec<f64>) {
    out.clear();
    if cands.is_empty() {
        return;
    }
    out.resize(cands.len(), 0.0);
    let q = |p: f64| (p - EPIPOLE_TOL).max(0.0);
    let q0 = q(cands[0].penalty);
    if q0 == 0.0 {
        // Blend all exact-epipole views symmetrically (respecting k_nearest only when every
        // candidate collapses to 0 with ties? No: symmetric tie blending avoids arbitrary index
        // bias across identical-angle views).
        for (i, c) in cands.iter().enumerate() {
            if q(c.penalty) == 0.0 {
                out[i] = c.quality_weight;
            } else {
                break;
            }
        }
        return;
    }
    let take_k = k_nearest.min(cands.len());
    let has_cutoff = cands.len() > take_k;
    let q_thresh = if has_cutoff {
        q(cands[take_k].penalty)
    } else {
        f64::INFINITY
    };
    let mut sum = 0.0f64;
    if has_cutoff && q_thresh <= q0 {
        // All top `take_k + 1` cameras tie at `q0`: blend every camera tied at `q0` symmetrically.
        for (i, c) in cands.iter().enumerate() {
            if q(c.penalty) <= q0 {
                out[i] = c.quality_weight;
                sum += c.quality_weight;
            } else {
                break;
            }
        }
    } else {
        for i in 0..take_k {
            let qi = q(cands[i].penalty);
            let factor = if q_thresh.is_finite() {
                (1.0 - qi / q_thresh).max(0.0)
            } else {
                1.0
            };
            let w_i = (q0 / qi) * factor * cands[i].quality_weight;
            if w_i > 0.0 && w_i.is_finite() {
                out[i] = w_i;
                sum += w_i;
            }
        }
    }
    if !(sum > 0.0 && sum.is_finite()) {
        for (i, c) in cands.iter().enumerate() {
            if c.penalty == cands[0].penalty {
                out[i] = c.quality_weight;
            } else {
                break;
            }
        }
    }
}

/// Render a novel calibrated camera view directly from calibrated multi-frame reference
/// observations without baking a UV atlas (VDTM / Unstructured Lumigraph Rendering with
/// depth-gated Heckbert EWA pullback filtering).
pub fn render_vdtm_view(
    mesh: VdtmMeshRef<'_>,
    observations: &[FrameObservation],
    novel_camera: WorldCameraKey,
    width: u32,
    height: u32,
    config: &VdtmConfig,
) -> Result<VdtmResult> {
    if width == 0 || height == 0 || width > MAX_ATLAS_SIDE || height > MAX_ATLAS_SIDE {
        return Err(EngineError::msg(format!(
            "render size {width}×{height} must be within 1..={MAX_ATLAS_SIDE}"
        )));
    }
    validate_geometry(mesh.positions, mesh.normals, mesh.triangles)?;
    validate_camera_labeled("novel_camera", novel_camera)?;
    validate_vdtm_config(config, mesh.positions.len())?;
    validate_observations(observations, mesh.positions.len())?;

    let w = width as usize;
    let h = height as usize;
    let npix = w
        .checked_mul(h)
        .ok_or_else(|| EngineError::msg("render pixel count overflow"))?;
    let aspect = w as f64 / h as f64;
    let novel_cam = novel_camera.to_gauge_camera(aspect);
    let focal = novel_cam.focal.max(1e-9);
    let novel_pose = config.novel_pose.unwrap_or_default();

    let geom_canon_normals = compute_vertex_normals(mesh.positions, mesh.triangles);
    let canon_normals: &[[f64; 3]] = mesh.normals.unwrap_or(&geom_canon_normals);

    let novel_local_verts = config
        .novel_deformed_positions
        .as_deref()
        .unwrap_or(mesh.positions);
    let owned_novel_normals;
    let novel_local_normals: &[[f64; 3]] = if let Some(dp) = &config.novel_deformed_positions {
        let mut dn = compute_vertex_normals(dp, mesh.triangles);
        if let Some(explicit) = mesh.normals {
            align_deformed_normals(&mut dn, &geom_canon_normals, explicit);
        }
        owned_novel_normals = dn;
        &owned_novel_normals
    } else {
        canon_normals
    };

    let novel_world_verts: Vec<[f64; 3]> = novel_local_verts
        .iter()
        .map(|&p| novel_pose.transform_point(p))
        .collect();
    let bvh = TriangleBvh::build(&novel_world_verts, mesh.triangles);
    let mut prepared =
        prepare_observations(mesh.positions, mesh.normals, mesh.triangles, observations);

    let tol = BakeTolerances {
        double_sided: config.double_sided,
        depth_tol_rel: config.depth_tol_rel,
        depth_tol_abs: config.depth_tol_abs,
        min_view_cos: config.min_view_cos,
        // VDTM passes per-novel-pixel world tangents directly, so denominator is `(1, 1)`.
        atlas_size: (1, 1),
    };

    let dr_dx = [0, 1, 2].map(|a| novel_cam.right[a] * (aspect / (focal * w as f64)));
    let dr_dy = [0, 1, 2].map(|a| novel_cam.down[a] * (1.0 / (focal * h as f64)));
    let double_sided = config.double_sided;

    let trace_pixel = |px: usize, py: usize| -> Option<PrimaryHit> {
        let u = (px as f64 + 0.5) / w as f64;
        let v = (py as f64 + 0.5) / h as f64;
        let rx = (u * aspect - novel_cam.center.0) / focal;
        let ry = (v - novel_cam.center.1) / focal;
        let ray = [0, 1, 2]
            .map(|a| novel_cam.forward[a] + rx * novel_cam.right[a] + ry * novel_cam.down[a]);
        let hit = if double_sided {
            bvh.first_hit(novel_cam.eye, ray, NEAR_CLIP_AHEAD, f64::INFINITY)?
        } else {
            let v_out = try_unit3([-ray[0], -ray[1], -ray[2]])?;
            bvh.first_hit_filtered(
                novel_cam.eye,
                ray,
                NEAR_CLIP_AHEAD,
                f64::INFINITY,
                |tri_idx, [b0, b1, b2]| {
                    let [i0, i1, i2] = mesh.triangles[tri_idx as usize];
                    let n_loc = [0, 1, 2].map(|ax| {
                        b0 * novel_local_normals[i0 as usize][ax]
                            + b1 * novel_local_normals[i1 as usize][ax]
                            + b2 * novel_local_normals[i2 as usize][ax]
                    });
                    let n_w = novel_pose.transform_normal(n_loc);
                    dot3(n_w, v_out) > 0.0
                },
            )?
        };
        Some(PrimaryHit {
            ray,
            tri_index: hit.tri_index,
            bary: hit.bary,
            t_hit: hit.t,
        })
    };

    // Primary-ray BVH hit cache for optional sheaf probe sampling + parallel shading.
    let hits: Vec<Option<PrimaryHit>> = (0..npix)
        .into_par_iter()
        .map(|idx| trace_pixel(idx % w, idx / w))
        .collect();

    let eval_pixel_tangents = |hit: PrimaryHit| -> (Option<LocalTangents>, Option<BaryDerivs>) {
        let [i0, i1, i2] = mesh.triangles[hit.tri_index as usize];
        let (q0, q1, q2) = (
            novel_world_verts[i0 as usize],
            novel_world_verts[i1 as usize],
            novel_world_verts[i2 as usize],
        );
        let e1_w = sub3(q1, q0);
        let e2_w = sub3(q2, q0);
        let Some((dp_dx_w, dp_dy_w)) =
            ray_plane_differential(hit.t_hit, hit.ray, dr_dx, dr_dy, e1_w, e2_w)
        else {
            return (None, None);
        };
        let bary_derivs = world_tangent_to_bary_deriv(e1_w, e2_w, dp_dx_w)
            .zip(world_tangent_to_bary_deriv(e1_w, e2_w, dp_dy_w));
        let local_tangents = if config.novel_deformed_positions.is_some() {
            bary_derivs.map(|((db1x, db2x), (db1y, db2y))| {
                let c0 = mesh.positions[i0 as usize];
                let ce1 = sub3(mesh.positions[i1 as usize], c0);
                let ce2 = sub3(mesh.positions[i2 as usize], c0);
                (
                    [0, 1, 2].map(|a| db1x * ce1[a] + db2x * ce2[a]),
                    [0, 1, 2].map(|a| db1y * ce1[a] + db2y * ce2[a]),
                )
            })
        } else {
            novel_pose
                .inv_transform_vector(dp_dx_w)
                .zip(novel_pose.inv_transform_vector(dp_dy_w))
        };
        (local_tangents, bary_derivs)
    };

    // Optional cellular-sheaf exposure harmonization over strided mesh-hit pixels.
    let sheaf = if config.exposure_mode != ExposureMode::Off && prepared.len() >= 2 {
        let hit_indices: Vec<usize> = (0..npix).filter(|&i| hits[i].is_some()).collect();
        let stride = hit_indices.len().div_ceil(MAX_SHEAF_PROBES).max(1);
        let probe_overlaps: Vec<Vec<OverlapSample>> = hit_indices
            .iter()
            .step_by(stride)
            .take(MAX_SHEAF_PROBES)
            .copied()
            .collect::<Vec<_>>()
            .into_par_iter()
            .filter_map(|idx| {
                let hit = hits[idx]?;
                let [i0, i1, i2] = mesh.triangles[hit.tri_index as usize];
                let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
                let [b0, b1, b2] = hit.bary;
                let p_can = [0, 1, 2].map(|ax| {
                    b0 * mesh.positions[a][ax]
                        + b1 * mesh.positions[b][ax]
                        + b2 * mesh.positions[c][ax]
                });
                let n_can = try_unit3([0, 1, 2].map(|ax| {
                    b0 * canon_normals[a][ax]
                        + b1 * canon_normals[b][ax]
                        + b2 * canon_normals[c][ax]
                }))
                .unwrap_or([0.0, 0.0, -1.0]);
                let (local_tangents, bary_derivs) = eval_pixel_tangents(hit);
                let mut overlaps = Vec::with_capacity(prepared.len().min(16));
                for (fi, prep) in prepared.iter().enumerate() {
                    let (p_loc, n_loc, t_loc) = if let (Some(dp), Some(dn)) =
                        (prep.deformed_positions, prep.deformed_normals.as_deref())
                    {
                        let pd =
                            [0, 1, 2].map(|ax| b0 * dp[a][ax] + b1 * dp[b][ax] + b2 * dp[c][ax]);
                        let nd = try_unit3(
                            [0, 1, 2].map(|ax| b0 * dn[a][ax] + b1 * dn[b][ax] + b2 * dn[c][ax]),
                        )
                        .unwrap_or(n_can);
                        let td = bary_derivs.map(|((db1x, db2x), (db1y, db2y))| {
                            let de1 = sub3(dp[b], dp[a]);
                            let de2 = sub3(dp[c], dp[a]);
                            (
                                [0, 1, 2].map(|ax| db1x * de1[ax] + db2x * de2[ax]),
                                [0, 1, 2].map(|ax| db1y * de1[ax] + db2y * de2[ax]),
                            )
                        });
                        (pd, nd, td)
                    } else {
                        (p_can, n_can, local_tangents)
                    };
                    if let Some(tap) =
                        sample_prepared_observation(prep, p_loc, n_loc, t_loc, tol, false)
                    {
                        overlaps.push(OverlapSample {
                            frame: fi,
                            rgb: tap.rgb,
                            weight: tap.weight,
                        });
                    }
                }
                (overlaps.len() >= 2).then_some(overlaps)
            })
            .collect();
        let solved = solve_sheaf_exposure(
            prepared.len(),
            &probe_overlaps,
            config.exposure_mode,
            config.exposure_anchor,
        );
        for (prep, g) in prepared.iter_mut().zip(&solved.gains) {
            prep.inv_gain = [1.0 / g[0], 1.0 / g[1], 1.0 / g[2]];
        }
        solved
    } else {
        SheafHarmonization::identity(prepared.len())
    };

    struct PixelOut {
        hit: bool,
        rgb: [f32; 3],
        trust: u8,
        precision: f32,
        residual: f32,
        depth: f32,
        obs_count: u16,
    }

    let k_nearest = config.k_nearest;
    let w_ang = config.angular_weight;
    let w_res = config.resolution_weight;
    let sensor_sigma = config.sensor_sigma;
    let min_view_cos = config.min_view_cos;

    let shaded: Vec<PixelOut> = hits
        .par_iter()
        .map_init(
            || {
                let cap = prepared.len().min(32);
                (
                    Vec::<VdtmCandidate>::with_capacity(cap),
                    Vec::<f64>::with_capacity(cap),
                )
            },
            |(cands, weights), entry| {
                let Some(&hit) = entry.as_ref() else {
                    return PixelOut {
                        hit: false,
                        rgb: [0.0; 3],
                        trust: 0,
                        precision: 0.0,
                        residual: 0.0,
                        depth: f32::INFINITY,
                        obs_count: 0,
                    };
                };
                let depth_clamped = hit.t_hit.min(f64::from(f32::MAX)) as f32;
                let [i0, i1, i2] = mesh.triangles[hit.tri_index as usize];
                let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
                let [b0, b1, b2] = hit.bary;
                let v_out_world =
                    try_unit3([-hit.ray[0], -hit.ray[1], -hit.ray[2]]).unwrap_or([0.0, 0.0, -1.0]);
                if !double_sided {
                    let n_nov_loc = [0, 1, 2].map(|ax| {
                        b0 * novel_local_normals[a][ax]
                            + b1 * novel_local_normals[b][ax]
                            + b2 * novel_local_normals[c][ax]
                    });
                    let n_nov_w = novel_pose.transform_normal(n_nov_loc);
                    if dot3(n_nov_w, v_out_world) < min_view_cos {
                        return PixelOut {
                            hit: true,
                            rgb: [0.0; 3],
                            trust: 0,
                            precision: 0.0,
                            residual: 0.0,
                            depth: depth_clamped,
                            obs_count: 0,
                        };
                    }
                }

                cands.clear();
                let p_can = [0, 1, 2].map(|ax| {
                    b0 * mesh.positions[a][ax]
                        + b1 * mesh.positions[b][ax]
                        + b2 * mesh.positions[c][ax]
                });
                let n_can = try_unit3([0, 1, 2].map(|ax| {
                    b0 * canon_normals[a][ax]
                        + b1 * canon_normals[b][ax]
                        + b2 * canon_normals[c][ax]
                }))
                .unwrap_or([0.0, 0.0, -1.0]);
                let v_out_canon = novel_pose
                    .inv_transform_vector(v_out_world)
                    .and_then(try_unit3);

                let (local_tangents, bary_derivs) = eval_pixel_tangents(hit);

                for (fi, prep) in prepared.iter().enumerate() {
                    let (p_loc, n_loc, t_loc) = if let (Some(dp), Some(dn)) =
                        (prep.deformed_positions, prep.deformed_normals.as_deref())
                    {
                        let pd =
                            [0, 1, 2].map(|ax| b0 * dp[a][ax] + b1 * dp[b][ax] + b2 * dp[c][ax]);
                        let nd = try_unit3(
                            [0, 1, 2].map(|ax| b0 * dn[a][ax] + b1 * dn[b][ax] + b2 * dn[c][ax]),
                        )
                        .unwrap_or(n_can);
                        let td = bary_derivs.map(|((db1x, db2x), (db1y, db2y))| {
                            let de1 = sub3(dp[b], dp[a]);
                            let de2 = sub3(dp[c], dp[a]);
                            (
                                [0, 1, 2].map(|ax| db1x * de1[ax] + db2x * de2[ax]),
                                [0, 1, 2].map(|ax| db1y * de1[ax] + db2y * de2[ax]),
                            )
                        });
                        (pd, nd, td)
                    } else {
                        (p_can, n_can, local_tangents)
                    };
                    let Some(tap) =
                        sample_prepared_observation(prep, p_loc, n_loc, t_loc, tol, true)
                    else {
                        continue;
                    };
                    let v_src_canon = prep
                        .pose
                        .inv_transform_vector(tap.view_dir_world)
                        .and_then(try_unit3);
                    let theta = match (v_out_canon, v_src_canon) {
                        (Some(vo), Some(vs)) => angle_between_dirs(vo, vs),
                        _ => angle_between_dirs(v_out_world, tap.view_dir_world),
                    };
                    // Exact prescaled `f64` singular value avoids `f32` quantization collapse on
                    // rotated anisotropic or ultra-dense metrics.
                    let p_res = if let Some(j) = tap.jac {
                        let sigma_min = jacobian_sigma_min(j);
                        if sigma_min >= 1.0 - 1e-6 {
                            0.0
                        } else {
                            (1.0 / sigma_min.max(0.05) - 1.0).max(0.0)
                        }
                    } else {
                        0.0
                    };
                    let penalty = w_ang * theta + w_res * p_res;
                    if !penalty.is_finite() {
                        continue;
                    }
                    let quality_weight = (tap.facing * tap.facing * tap.border_w).max(1e-12);
                    cands.push(VdtmCandidate {
                        frame: fi,
                        rgb: tap.rgb,
                        geom_weight: tap.weight,
                        quality_weight,
                        penalty,
                        metric: tap.metric,
                    });
                }

                if cands.is_empty() {
                    return PixelOut {
                        hit: true,
                        rgb: [0.0; 3],
                        trust: 0,
                        precision: 0.0,
                        residual: 0.0,
                        depth: depth_clamped,
                        obs_count: 0,
                    };
                }

                let obs_count = cands.len().min(u16::MAX as usize) as u16;

                // Scale-invariant raw-weight multi-view RMS disagreement across all visible views.
                let residual_rms = if cands.len() >= 2 {
                    let max_w = cands.iter().fold(0.0f64, |acc, c| acc.max(c.geom_weight));
                    if max_w > 0.0 && max_w.is_finite() {
                        let inv_max = 1.0 / max_w;
                        let mut w_tot = 0.0f64;
                        let mut mean = [0.0f64; 3];
                        for c in cands.iter() {
                            let wn = c.geom_weight * inv_max;
                            w_tot += wn;
                            for ch in 0..3 {
                                mean[ch] += wn * c.rgb[ch];
                            }
                        }
                        if w_tot > 0.0 && w_tot.is_finite() {
                            for m in &mut mean {
                                *m /= w_tot;
                            }
                            let mut err2 = 0.0f64;
                            for c in cands.iter() {
                                let wn = c.geom_weight * inv_max;
                                let d0 = c.rgb[0] - mean[0];
                                let d1 = c.rgb[1] - mean[1];
                                let d2 = c.rgb[2] - mean[2];
                                err2 += wn * (d0 * d0 + d1 * d1 + d2 * d2);
                            }
                            (err2 / w_tot).max(0.0).sqrt()
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                cands.sort_by(|a, b| {
                    a.penalty
                        .total_cmp(&b.penalty)
                        .then_with(|| a.frame.cmp(&b.frame))
                });
                ulr_blend_weights(cands, k_nearest, weights);

                let max_bw = weights.iter().copied().fold(0.0f64, f64::max);
                let mut blend_sum = 0.0f64;
                let mut prec_sum = 0.0f64;
                let mut rgb_acc = [0.0f64; 3];
                let mut g_acc = [0.0f64; 3];
                if max_bw > 0.0 && max_bw.is_finite() {
                    let inv_max_bw = 1.0 / max_bw;
                    for (c, &w_i) in cands.iter().zip(weights.iter()) {
                        if w_i > 0.0 && w_i.is_finite() {
                            let alpha = w_i * inv_max_bw;
                            blend_sum += alpha;
                            // Weight precision & metric by `alpha in (0, 1]` so precision grows
                            // with corroborating views yet stays C^0 continuous across `k_nearest`.
                            let pw = alpha * c.geom_weight;
                            prec_sum += pw;
                            for ch in 0..3 {
                                rgb_acc[ch] += alpha * c.rgb[ch];
                                g_acc[ch] += pw * c.metric[ch];
                            }
                        }
                    }
                }
                if !(blend_sum > 0.0 && blend_sum.is_finite()) {
                    let c = &cands[0];
                    blend_sum = 1.0;
                    prec_sum = c.geom_weight;
                    rgb_acc = c.rgb;
                    g_acc = [
                        c.geom_weight * c.metric[0],
                        c.geom_weight * c.metric[1],
                        c.geom_weight * c.metric[2],
                    ];
                }

                let inv_b = 1.0 / blend_sum;
                let rgb = [0, 1, 2].map(|ch| (rgb_acc[ch] * inv_b).max(0.0) as f32);
                let metric_f32 = clamp_metric_f32(g_acc);
                let trust = compute_trust_u8(
                    prec_sum as f32,
                    residual_rms as f32,
                    metric_f32,
                    obs_count,
                    sensor_sigma,
                );
                PixelOut {
                    hit: true,
                    rgb,
                    trust,
                    precision: prec_sum as f32,
                    residual: residual_rms as f32,
                    depth: depth_clamped,
                    obs_count,
                }
            },
        )
        .collect();

    let mut rgb_u8 = vec![0u8; npix * 3];
    let mut linear_rgb = vec![[0.0f32; 3]; npix];
    let mut alpha_u8 = vec![0u8; npix];
    let mut trust_u8 = vec![0u8; npix];
    let mut precision = vec![0.0f32; npix];
    let mut residual = vec![0.0f32; npix];
    let mut depth_f32 = vec![f32::INFINITY; npix];
    let mut observation_count = vec![0u16; npix];
    let mut mesh_pixels = 0usize;
    let mut observed_pixels = 0usize;

    for (idx, p) in shaded.iter().enumerate() {
        if p.hit {
            mesh_pixels += 1;
            alpha_u8[idx] = 255;
            depth_f32[idx] = p.depth;
            if p.obs_count > 0 && p.precision > 0.0 {
                observed_pixels += 1;
                linear_rgb[idx] = p.rgb;
                trust_u8[idx] = p.trust;
                precision[idx] = p.precision;
                residual[idx] = p.residual;
                observation_count[idx] = p.obs_count;
                let o = idx * 3;
                rgb_u8[o] = linear_to_srgb_u8(p.rgb[0]);
                rgb_u8[o + 1] = linear_to_srgb_u8(p.rgb[1]);
                rgb_u8[o + 2] = linear_to_srgb_u8(p.rgb[2]);
            }
        }
    }

    let observed_ratio = if mesh_pixels > 0 {
        observed_pixels as f64 / mesh_pixels as f64
    } else {
        0.0
    };

    Ok(VdtmResult {
        width,
        height,
        rgb_u8,
        linear_rgb,
        alpha_u8,
        trust_u8,
        precision,
        residual,
        depth_f32,
        observation_count,
        mesh_pixels,
        observed_pixels,
        observed_ratio,
        sheaf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::project_with_camera;

    fn make_quad_scene(z: f64, hw: f64, hh: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        (
            vec![[-hw, -hh, z], [hw, -hh, z], [hw, hh, z], [-hw, hh, z]],
            vec![[0, 1, 2], [0, 2, 3]],
        )
    }

    fn synth_quad_obs(
        w: u32,
        h: u32,
        camera: WorldCameraKey,
        z: f64,
        hw: f64,
        hh: f64,
        pattern: impl Fn(f64, f64) -> [f64; 3],
    ) -> FrameObservation {
        let aspect = f64::from(w) / f64::from(h);
        let cam = camera.to_gauge_camera(aspect);
        let mut rgb_u8 = vec![0u8; (w * h * 3) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let u = (x as f64 + 0.5) / f64::from(w);
                let v = (y as f64 + 0.5) / f64::from(h);
                let rx = (u * aspect - cam.center.0) / cam.focal;
                let ry = (v - cam.center.1) / cam.focal;
                let ray = [0, 1, 2].map(|a| cam.forward[a] + rx * cam.right[a] + ry * cam.down[a]);
                if ray[2].abs() < 1e-12 {
                    continue;
                }
                let t = (z - cam.eye[2]) / ray[2];
                if t <= 0.0 {
                    continue;
                }
                let wx = cam.eye[0] + t * ray[0];
                let wy = cam.eye[1] + t * ray[1];
                if wx.abs() <= hw && wy.abs() <= hh {
                    let c = pattern((wx / hw) * 0.5 + 0.5, (wy / hh) * 0.5 + 0.5);
                    let i = (y * w as usize + x) * 3;
                    rgb_u8[i] = linear_to_srgb_u8(c[0] as f32);
                    rgb_u8[i + 1] = linear_to_srgb_u8(c[1] as f32);
                    rgb_u8[i + 2] = linear_to_srgb_u8(c[2] as f32);
                }
            }
        }
        FrameObservation {
            width: w,
            height: h,
            rgb_u8,
            camera,
            object_pose: None,
            valid_mask: None,
            deformed_positions: None,
        }
    }

    #[test]
    fn vdtm_preserves_exact_epipole_identity_without_uvs() {
        let (positions, triangles) = make_quad_scene(0.5, 0.45, 0.35);
        let mesh = VdtmMeshRef {
            positions: &positions,
            normals: None,
            triangles: &triangles,
        };
        let cam0 = WorldCameraKey {
            x: -0.18,
            fov: 45.0,
            ..Default::default()
        };
        let cam1 = WorldCameraKey {
            x: 0.18,
            fov: 45.0,
            ..Default::default()
        };
        let obs0 = synth_quad_obs(96, 64, cam0, 0.5, 0.45, 0.35, |u, v| {
            [0.2 + 0.6 * u, 0.25 + 0.4 * v, 0.15]
        });
        let obs1 = synth_quad_obs(96, 64, cam1, 0.5, 0.45, 0.35, |_, _| [0.05, 0.05, 0.90]);
        let res = render_vdtm_view(
            mesh,
            &[obs0.clone(), obs1],
            cam0,
            96,
            64,
            &VdtmConfig::default(),
        )
        .expect("vdtm render");
        assert!(res.mesh_pixels > 500);
        assert_eq!(res.observed_pixels, res.mesh_pixels);
        let mut checked = 0usize;
        for y in 4..60 {
            for x in 4..92 {
                let idx = y * 96 + x;
                if res.alpha_u8[idx] == 255
                    && res.alpha_u8[idx - 1] == 255
                    && res.alpha_u8[idx + 1] == 255
                    && res.alpha_u8[idx - 96] == 255
                    && res.alpha_u8[idx + 96] == 255
                {
                    checked += 1;
                    for ch in 0..3 {
                        let got = i32::from(res.rgb_u8[idx * 3 + ch]);
                        let want = i32::from(obs0.rgb_u8[idx * 3 + ch]);
                        assert!(
                            (got - want).abs() <= 1,
                            "epipole mismatch at ({x},{y}) ch {ch}: got {got} want {want}"
                        );
                    }
                    assert!(res.residual[idx] > 0.2);
                }
            }
        }
        assert!(checked > 200);
    }

    #[test]
    fn vdtm_ulr_weights_are_c0_continuous_symmetric_and_sigma_min_exact() {
        // Rotated anisotropic Jacobian `diag(8192, 1.0) * R(45°)` collapsed to 0 in f32.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let j_rot = [[8192.0 * s, -8192.0 * s], [s, s]];
        assert!((jacobian_sigma_min(j_rot) - 1.0).abs() < 1e-9);
        assert!((jacobian_sigma_min([[1e21, 0.0], [0.0, 10.0]]) - 10.0).abs() < 1e-9);
        assert!(jacobian_sigma_min([[1e160, 0.0], [0.0, 1e160]]) > 1e159);

        let mk = |frame: usize, penalty: f64| VdtmCandidate {
            frame,
            rgb: [0.0; 3],
            geom_weight: 1.0,
            quality_weight: 1.0,
            penalty,
            metric: [1.0, 0.0, 1.0],
        };
        let mut w = Vec::new();
        // Smooth C^0 across `k_nearest = 2` swap boundary (no pop at delta = 5e-13).
        for delta in [2e-12, 5e-13, 0.0] {
            let cs = [mk(0, 0.001), mk(1, 0.002), mk(2, 0.002 + delta)];
            ulr_blend_weights(&cs, 2, &mut w);
            let sum: f64 = w.iter().sum();
            let w1 = w[1] / sum;
            assert!(w1 < 1e-8, "discontinuity pop at delta={delta}: w1={w1}");
        }
        // Smooth C^0 across `EPIPOLE_TOL`.
        let cs_above = [mk(0, EPIPOLE_TOL + 1e-12), mk(1, 0.001)];
        ulr_blend_weights(&cs_above, 2, &mut w);
        let sum: f64 = w.iter().sum();
        assert!(w[0] / sum > 1.0 - 1e-6, "epipole jump: {w:?}");
        // Symmetric tie across 4 equidistant cameras with `k_nearest = 2`.
        let cs_tie = [mk(0, 0.2), mk(1, 0.2), mk(2, 0.2), mk(3, 0.2)];
        ulr_blend_weights(&cs_tie, 2, &mut w);
        assert!(w.iter().all(|&wi| (wi - 1.0).abs() < 1e-12), "{w:?}");
    }

    #[test]
    fn vdtm_single_sided_culls_back_facing_primary_hits() {
        let (positions, triangles) = make_quad_scene(0.5, 0.45, 0.35);
        // Normals pointing `+Z` (away from default camera at `z < 0`).
        let normals = vec![[0.0, 0.0, 1.0]; 4];
        let cam_back = WorldCameraKey {
            z: 2.0,
            pan: 180.0,
            fov: 45.0,
            ..Default::default()
        };
        let obs = FrameObservation {
            width: 32,
            height: 32,
            rgb_u8: vec![220u8; 32 * 32 * 3],
            camera: cam_back,
            object_pose: None,
            valid_mask: None,
            deformed_positions: None,
        };
        let mesh = VdtmMeshRef {
            positions: &positions,
            normals: Some(&normals),
            triangles: &triangles,
        };
        let cfg = VdtmConfig {
            double_sided: false,
            ..Default::default()
        };
        let res = render_vdtm_view(mesh, &[obs], WorldCameraKey::default(), 24, 24, &cfg)
            .expect("single-sided render");
        assert_eq!(res.mesh_pixels, 0);
        assert_eq!(res.observed_pixels, 0);
    }

    #[test]
    fn vdtm_novel_view_blends_angles_suppresses_aliasing_and_respects_occlusion() {
        let positions = vec![
            [-0.8, -0.8, 2.0],
            [0.8, -0.8, 2.0],
            [0.8, 0.8, 2.0],
            [-0.8, 0.8, 2.0],
            [-0.8, -0.8, 1.0],
            [0.0, -0.8, 1.0],
            [0.0, 0.8, 1.0],
            [-0.8, 0.8, 1.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let cam_ref = WorldCameraKey {
            fov: 50.0,
            ..Default::default()
        };
        let (ow, oh) = (256usize, 256usize);
        let kcam = cam_ref.to_gauge_camera(1.0);
        let (occ_u, _, _) = project_with_camera(&kcam, [0.0, 0.0, 1.0], 1.0).unwrap();
        let edge_px = occ_u * ow as f64;
        let mut rgb = vec![0u8; ow * oh * 3];
        for y in 0..oh {
            for x in 0..ow {
                let i = (y * ow + x) * 3;
                if (x as f64 + 0.5) <= edge_px {
                    rgb[i] = 255;
                } else {
                    let v = if x % 2 == 0 { 255 } else { 0 };
                    rgb[i] = v;
                    rgb[i + 1] = v;
                    rgb[i + 2] = v;
                }
            }
        }
        let obs = FrameObservation {
            width: ow as u32,
            height: oh as u32,
            rgb_u8: rgb,
            camera: cam_ref,
            object_pose: None,
            valid_mask: None,
            deformed_positions: None,
        };
        let mesh = VdtmMeshRef {
            positions: &positions,
            normals: None,
            triangles: &triangles,
        };
        let novel = WorldCameraKey {
            x: 0.12,
            fov: 50.0,
            ..Default::default()
        };
        let res = render_vdtm_view(mesh, &[obs], novel, 48, 48, &VdtmConfig::default())
            .expect("vdtm minified render");
        let mut vals = Vec::new();
        for y in 12..36 {
            for x in 24..40 {
                let idx = y * 48 + x;
                if res.observation_count[idx] > 0 && res.depth_f32[idx] > 1.5 {
                    let [r, g, b] = res.linear_rgb[idx].map(f64::from);
                    assert!(
                        (r - g).abs() <= 1e-5 && (g - b).abs() <= 1e-5,
                        "occluder bled into rear quad at ({x},{y}): ({r},{g},{b})"
                    );
                    if x >= 27 {
                        vals.push(r);
                    }
                }
            }
        }
        assert!(vals.len() >= 50, "got {} samples", vals.len());
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
        assert!((mean - 0.5).abs() < 0.08, "mean={mean}");
        assert!(var < 0.02, "var={var}");

        assert_eq!(res.alpha_u8[0], 0);
        assert_eq!(res.trust_u8[0], 0);
        assert!(!res.depth_f32[0].is_finite());

        let field_stats = res.epistemic_field().stats();
        assert_eq!(field_stats.support_samples, res.mesh_pixels);
        assert_eq!(field_stats.observed_samples, res.observed_pixels);
        assert!(
            (field_stats.observed_ratio - res.observed_ratio).abs() < 1e-12,
            "epistemic_field observed_ratio={} != VdtmResult observed_ratio={}",
            field_stats.observed_ratio,
            res.observed_ratio
        );
        assert_eq!(res.epistemic_field().summary_stats(), res.summary_stats());
    }
}
