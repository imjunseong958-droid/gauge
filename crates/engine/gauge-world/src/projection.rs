//! Deterministic multi-frame camera projection pullback ($\Pi_t^*$) onto authored 3D meshes.
//!
//! Gauge authors scenes explicitly rather than extracting raw 3D geometry from footage. Once an
//! authored mesh is placed (or fitted with `fitScene`), this module pulls visible pixels from
//! calibrated reference frames onto the mesh's UV atlas while keeping **continuous epistemic
//! diagnostics** intact:
//!
//! - Exact camera-world bijection via [`gauge_geom::place::Camera::of`] (zero-edit identity).
//! - Perspective-correct software Z-buffer self-occlusion rejection (`gauge-raster::zbuf`) and
//!   strict 4-tap validity-mask anti-bleed guard.
//! - Optional **cellular-sheaf exposure/chromatic-gain harmonization** across overlapping frames
//!   with 1-cocycle frustration RMS reporting ([`ExposureMode`], [`SheafHarmonization`]).
//! - Linear-light robust **Huber consensus fusion** outputting raw observed radiance alongside
//!   natural-parameter precision $\Lambda = \sum w_{\mathrm{eff}}$, raw-weight multi-view RMS
//!   disagreement `residual`, analytical 2×2 pullback metric $G = \sum V_t w_t J_t^\top J_t$
//!   (`anisotropy`), and calibrated continuous `trust_u8` (`0` strictly where unobserved).
//! - Optional **Rank-2 Blinn-Phong specular residual decomposition** matching `gauge-compose`'s
//!   `SpecularMap` (`materials[].extras.specularImage`) and `gauge-gpu`'s `depth.wgsl::shade_pbr`.
//! - Optional **preview-only hole filling** ([`HoleFillMode::None`] by default) written to a
//!   separate buffer so unobserved texels are never silently forged as observed truth.
//! - Precision-weighted Order-1/Order-2 real **Spherical Harmonics** light probe estimation
//!   matching `gauge-compose::draw::three_d::eval_sh_order2` and `gauge-gpu::depth.wgsl::sh_eval`.
//!
//! All 3D quantities use Gauge's canonical right-handed normalized world coordinates (units of
//! frame height `H = 1.0`, canvas width `W = aspect = width / height`, `+X` right, `+Y` down,
//! `+Z` away from the viewer).

mod field;
mod hole_fill;
mod intrinsic;
mod lighting;
mod math;
mod sheaf;
mod spec;
mod specular;
mod vdtm;

use gauge_geom::place::{Camera, Lens};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use gauge_media::error::{EngineError, Result};

pub use field::{EpistemicFieldStats, EpistemicFieldView};
pub use hole_fill::HoleFillMode;
pub use intrinsic::{
    estimate_tangential_displacement, separate_shadow_albedo, DisplacementConfig,
    DisplacementReference, ShadowAlbedoConfig, ShadowAlbedoResult, TangentialDisplacementResult,
};
pub use lighting::{estimate_sh_lighting, estimate_sh_lighting_weighted, sh9_basis, ShLightProbe};
pub use math::sym2_eigenvalues;
pub use sheaf::{ExposureMode, SheafHarmonization};
pub use spec::{
    run_project_spec, run_vdtm_spec, DisplacementReport, DisplacementSpec, ProjectObservationSpec,
    ProjectReport, ProjectSpec, ShadowAlbedoReport, ShadowAlbedoSpec, SpecularReport, VdtmReport,
    VdtmSpec,
};
pub use specular::evaluate_rank2_atlas;
pub use vdtm::{render_vdtm_view, VdtmConfig, VdtmMeshRef, VdtmResult};

use gauge_raster::ewa::{sample_ewa_taps, PullbackMetric};
use hole_fill::{fill_holes_anisotropic, fill_holes_isotropic};
use math::{
    accumulate_metric, border_weight, camera_pullback_jacobian, clamp_metric_f32, compute_trust_u8,
    cross3, dot3, edge2d, footprint_weight, fuse_multiview_huber, linear_to_srgb_u8, luma709,
    metric_from_jacobian, norm3, sub3, triangle_uv_tangents, unit3, SRGB_TO_LINEAR_LUT,
};
use sheaf::{solve_sheaf_exposure, OverlapSample};
use specular::{fit_global_specular_lobe, fit_texel_rank2_nnls, multi_view_angular_spread_deg};

pub(crate) const MAX_ATLAS_SIDE: u32 = 4096;
pub(crate) const MAX_OBSERVATIONS: usize = 512;
pub(crate) const MAX_TOTAL_OBS_PIXELS: u64 = 1 << 27;
const MAX_SHEAF_PROBES: usize = 4096;
const NEAR_CLIP_AHEAD: f64 = 1e-4;

/// Gauge camera keyframe in normalized frame coordinates (`gen=camera@1`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldCameraKey {
    /// Horizontal camera offset in canvas widths.
    #[serde(default)]
    pub x: f64,
    /// Vertical camera offset in frame heights (`+Y` down).
    #[serde(default)]
    pub y: f64,
    /// Depth camera offset in frame heights (`+Z` forward into the scene).
    #[serde(default)]
    pub z: f64,
    /// Yaw in degrees (`+pan` turns camera right).
    #[serde(default)]
    pub pan: f64,
    /// Pitch in degrees (`+tilt` tilts camera up).
    #[serde(default)]
    pub tilt: f64,
    /// Roll in degrees (clockwise about forward axis).
    #[serde(default)]
    pub roll: f64,
    /// Vertical field of view in degrees (defaults to Gauge's resting 40°).
    #[serde(default = "default_fov")]
    pub fov: f64,
}

const fn default_fov() -> f64 {
    Camera::RESTING_FOV
}

impl Default for WorldCameraKey {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            pan: 0.0,
            tilt: 0.0,
            roll: 0.0,
            fov: Camera::RESTING_FOV,
        }
    }
}

fn valid_aspect(aspect: f64) -> f64 {
    if aspect.is_finite() && aspect > 1e-6 {
        aspect
    } else {
        16.0 / 9.0
    }
}

#[inline]
fn sanitize_fov(fov: f64) -> f64 {
    if fov.is_finite() {
        fov.clamp(1.0, 170.0)
    } else {
        Camera::RESTING_FOV
    }
}

impl WorldCameraKey {
    /// Construct the exact Gauge [`Camera`] in normalized frame-height world coordinates
    /// (`width = aspect`, `height = 1.0`).
    pub fn to_gauge_camera(self, aspect: f64) -> Camera {
        let aspect = valid_aspect(aspect);
        let lens = Lens {
            at: [self.x, self.y, self.z],
            tilt: self.tilt,
            pan: self.pan,
            roll: self.roll,
            fov: sanitize_fov(self.fov),
        };
        Camera::of(&lens, (aspect, 1.0), None)
    }

    /// Project a world-space point `p` (frame heights) to normalized image UV `(u, v) ∈ [0, 1]²`
    /// and forward camera depth `ahead > 0`. Returns `None` if behind the camera.
    pub fn project_world(self, p: [f64; 3], aspect: f64) -> Option<(f64, f64, f64)> {
        let aspect = valid_aspect(aspect);
        let cam = self.to_gauge_camera(aspect);
        project_with_camera(&cam, p, aspect)
    }

    /// Exact algebraic inverse of [`Self::project_world`]: unproject normalized UV `(u, v)` at
    /// positive forward camera depth `ahead` back into Gauge world coordinates.
    pub fn unproject_pixel(self, u: f64, v: f64, ahead: f64, aspect: f64) -> [f64; 3] {
        let aspect = valid_aspect(aspect);
        let cam = self.to_gauge_camera(aspect);
        unproject_with_camera(&cam, u, v, ahead, aspect)
    }
}

/// Project world point `p` through `cam` to normalized `(u, v, ahead)`.
#[inline]
pub fn project_with_camera(cam: &Camera, p: [f64; 3], aspect: f64) -> Option<(f64, f64, f64)> {
    if !(aspect.is_finite() && aspect > 1e-9 && cam.focal.is_finite() && cam.focal > 1e-9) {
        return None;
    }
    let d = sub3(p, cam.eye);
    let ahead = dot3(d, cam.forward);
    if !(ahead > 1e-9 && ahead.is_finite()) {
        return None;
    }
    let sx = cam.center.0 + cam.focal * dot3(d, cam.right) / ahead;
    let sy = cam.center.1 + cam.focal * dot3(d, cam.down) / ahead;
    let u = sx / aspect;
    let v = sy;
    if !(u.is_finite() && v.is_finite()) {
        return None;
    }
    Some((u, v, ahead))
}

/// Exact inverse of [`project_with_camera`].
#[inline]
pub fn unproject_with_camera(cam: &Camera, u: f64, v: f64, ahead: f64, aspect: f64) -> [f64; 3] {
    let focal = if cam.focal.is_finite() && cam.focal > 1e-9 {
        cam.focal
    } else {
        1.0
    };
    let aspect = valid_aspect(aspect);
    let rx = (u * aspect - cam.center.0) / focal;
    let ry = (v - cam.center.1) / focal;
    let dir = [
        cam.forward[0] + rx * cam.right[0] + ry * cam.down[0],
        cam.forward[1] + rx * cam.right[1] + ry * cam.down[1],
        cam.forward[2] + rx * cam.right[2] + ry * cam.down[2],
    ];
    [
        cam.eye[0] + ahead * dir[0],
        cam.eye[1] + ahead * dir[1],
        cam.eye[2] + ahead * dir[2],
    ]
}

/// Exact glTF Y-up centering & placement matching `gauge-compose`'s `Mesh::fitted`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GltfWorldPlacement {
    /// Centered glTF Y-up, Z-toward vertices (`[x - mid_x, -(y - mid_y), -(z - mid_z)]`).
    pub gltf_positions: Vec<[f32; 3]>,
    /// World-space AABB center in Gauge frame heights.
    pub mid_world: [f64; 3],
    /// World-space `tall` metric height matching `gauge-compose`.
    pub tall_world: f64,
    /// World-space AABB minimum corner.
    pub bbox_min: [f64; 3],
    /// World-space AABB maximum corner.
    pub bbox_max: [f64; 3],
}

/// Convert world-space Gauge vertices (`+X` right, `+Y` down, `+Z` away) into centered glTF Y-up
/// vertices plus `(mid_world, tall_world)` placement parameters for `gen=mesh@1`.
pub fn world_to_gltf_centered(world_positions: &[[f64; 3]]) -> GltfWorldPlacement {
    if world_positions.is_empty() {
        return GltfWorldPlacement {
            gltf_positions: Vec::new(),
            mid_world: [0.0; 3],
            tall_world: 1.0,
            bbox_min: [0.0; 3],
            bbox_max: [0.0; 3],
        };
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut any_finite = false;
    for p in world_positions {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            continue;
        }
        any_finite = true;
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    if !any_finite {
        return GltfWorldPlacement {
            gltf_positions: vec![[0.0; 3]; world_positions.len()],
            mid_world: [0.0; 3],
            tall_world: 1.0,
            bbox_min: [0.0; 3],
            bbox_max: [0.0; 3],
        };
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
        size[0].max(size[2]).max(1e-6)
    };
    let gltf_positions = world_positions
        .iter()
        .map(|p| {
            let px = if p[0].is_finite() { p[0] } else { mid[0] };
            let py = if p[1].is_finite() { p[1] } else { mid[1] };
            let pz = if p[2].is_finite() { p[2] } else { mid[2] };
            [
                (px - mid[0]) as f32,
                -(py - mid[1]) as f32,
                -(pz - mid[2]) as f32,
            ]
        })
        .collect();
    GltfWorldPlacement {
        gltf_positions,
        mid_world: mid,
        tall_world: tall,
        bbox_min: lo,
        bbox_max: hi,
    }
}

/// Optional rigid transform $T = (R, t) \in SE(3)$ mapping canonical object vertices into world
/// space at one frame observation: `p_w = R * p_can + t`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigidFramePose {
    /// Row-major 3×3 rotation matrix in Gauge world space.
    pub r: [[f64; 3]; 3],
    /// Translation in Gauge world space (frame heights).
    pub t: [f64; 3],
}

impl Default for RigidFramePose {
    fn default() -> Self {
        Self {
            r: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            t: [0.0; 3],
        }
    }
}

impl RigidFramePose {
    #[inline]
    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        [
            self.r[0][0] * p[0] + self.r[0][1] * p[1] + self.r[0][2] * p[2] + self.t[0],
            self.r[1][0] * p[0] + self.r[1][1] * p[1] + self.r[1][2] * p[2] + self.t[1],
            self.r[2][0] * p[0] + self.r[2][1] * p[1] + self.r[2][2] * p[2] + self.t[2],
        ]
    }

    #[inline]
    pub fn transform_vector(&self, v: [f64; 3]) -> [f64; 3] {
        [
            self.r[0][0] * v[0] + self.r[0][1] * v[1] + self.r[0][2] * v[2],
            self.r[1][0] * v[0] + self.r[1][1] * v[1] + self.r[1][2] * v[2],
            self.r[2][0] * v[0] + self.r[2][1] * v[1] + self.r[2][2] * v[2],
        ]
    }

    /// Map a canonical surface normal to world space via the exact cofactor inverse-transpose
    /// `sign(det R) * adj(R)^T * n` (reduces to `R * n` for orthogonal `SO(3)` poses and stays
    /// exact under non-uniform scale, shear, and reflection).
    #[inline]
    pub fn transform_normal(&self, n: [f64; 3]) -> [f64; 3] {
        let r = self.r;
        let scale = r.iter().flatten().fold(0.0f64, |acc, v| acc.max(v.abs()));
        if !(scale > 0.0 && scale.is_finite()) {
            return unit3(self.transform_vector(n));
        }
        let s = [
            [r[0][0] / scale, r[0][1] / scale, r[0][2] / scale],
            [r[1][0] / scale, r[1][1] / scale, r[1][2] / scale],
            [r[2][0] / scale, r[2][1] / scale, r[2][2] / scale],
        ];
        // Cofactor matrix `C = adj(S)^T`, where `S^{-T} = C / det(S)`.
        let c0 = cross3(s[1], s[2]);
        let c1 = cross3(s[2], s[0]);
        let c2 = cross3(s[0], s[1]);
        let det = dot3(s[0], c0);
        if det.is_finite() && det.abs() > 1e-18 {
            let sign = if det < 0.0 { -1.0 } else { 1.0 };
            let out = [
                sign * (c0[0] * n[0] + c0[1] * n[1] + c0[2] * n[2]),
                sign * (c1[0] * n[0] + c1[1] * n[1] + c1[2] * n[2]),
                sign * (c2[0] * n[0] + c2[1] * n[1] + c2[2] * n[2]),
            ];
            if let Some(u) = gauge_geom::bvh::try_unit3(out) {
                return u;
            }
        }
        gauge_geom::bvh::try_unit3(self.transform_vector(n)).unwrap_or([0.0, 0.0, -1.0])
    }

    /// Map a world-space vector back into canonical object space via row-equilibrated `R^{-1} v`
    /// (equals `R^T v` when `R` is orthogonal and remains accurate under badly scaled poses).
    #[inline]
    pub fn inv_transform_vector(&self, v: [f64; 3]) -> Option<[f64; 3]> {
        let mut a = [[0.0f64; 3]; 3];
        let mut b = [0.0f64; 3];
        for i in 0..3 {
            let row_max = self.r[i][0]
                .abs()
                .max(self.r[i][1].abs())
                .max(self.r[i][2].abs());
            if !(row_max > 0.0 && row_max.is_finite()) || !v[i].is_finite() {
                return None;
            }
            for j in 0..3 {
                a[i][j] = self.r[i][j] / row_max;
            }
            b[i] = v[i] / row_max;
        }
        let v_scale = b[0].abs().max(b[1].abs()).max(b[2].abs());
        if v_scale == 0.0 {
            return Some([0.0, 0.0, 0.0]);
        }
        if !v_scale.is_finite() {
            return None;
        }
        let b_norm = [b[0] / v_scale, b[1] / v_scale, b[2] / v_scale];
        let x = gauge_geom::linalg::solve_gepp(a, b_norm, math::PIVOT_FLOOR)?;
        let out = [x[0] * v_scale, x[1] * v_scale, x[2] * v_scale];
        out.iter().all(|c| c.is_finite()).then_some(out)
    }
}

/// One calibrated RGB reference frame projected onto the authored mesh.
#[derive(Clone, Debug)]
pub struct FrameObservation {
    pub width: u32,
    pub height: u32,
    /// Tightly packed sRGB `u8` pixels (`width * height * 3`).
    pub rgb_u8: Vec<u8>,
    pub camera: WorldCameraKey,
    pub object_pose: Option<RigidFramePose>,
    /// Optional per-pixel validity mask (`width * height`, `0` = excluded with 4-tap anti-bleed).
    pub valid_mask: Option<Vec<u8>>,
    /// Optional non-rigid canonical deformed vertex positions for this frame (`N` vertices).
    pub deformed_positions: Option<Vec<[f64; 3]>>,
}

/// Borrowed authored canonical mesh geometry passed into [`project_multiframe_uv`].
#[derive(Clone, Copy, Debug)]
pub struct ProjectionMeshRef<'a> {
    pub positions: &'a [[f64; 3]],
    pub normals: Option<&'a [[f64; 3]]>,
    pub uvs: &'a [[f32; 2]],
    pub triangles: &'a [[u32; 3]],
}

/// Parameters controlling multi-frame camera projection pullback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectionConfig {
    /// Treat surfaces as double-sided by flipping normals toward the camera when `n · v < 0`.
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
    /// Optional preview-only hole fill written into `filled_rgb_u8` (defaults to `None` so raw
    /// output preserves exact unobserved regions).
    #[serde(default)]
    pub fill_holes: HoleFillMode,
    /// PDE relaxation iterations used when `fill_holes != None` (capped at `512`).
    #[serde(default = "default_pde_iters")]
    pub pde_iters: usize,
    /// Attempt Rank-2 Blinn-Phong view-dependent specular separation when ≥3 spread views exist.
    #[serde(default = "default_true")]
    pub fit_specular: bool,
    /// Cellular-sheaf exposure/white-balance harmonization across overlapping reference frames.
    #[serde(default)]
    pub exposure_mode: ExposureMode,
    /// Preferred anchor frame index for sheaf exposure harmonization (gauge fixed to gain `1.0`).
    #[serde(default)]
    pub exposure_anchor: usize,
    /// Reference camera linear-light noise standard deviation (e.g. from `gauge-solve::sensor`)
    /// used to calibrate `trust_u8` residual sensitivity. Defaults to `0.02`.
    #[serde(default = "default_sensor_sigma")]
    pub sensor_sigma: f64,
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
const fn default_pde_iters() -> usize {
    48
}
const fn default_sensor_sigma() -> f64 {
    0.02
}

impl Default for ProjectionConfig {
    fn default() -> Self {
        Self {
            double_sided: true,
            depth_tol_rel: default_depth_tol_rel(),
            depth_tol_abs: default_depth_tol_abs(),
            min_view_cos: default_min_view_cos(),
            fill_holes: HoleFillMode::None,
            pde_iters: default_pde_iters(),
            fit_specular: true,
            exposure_mode: ExposureMode::Off,
            exposure_anchor: 0,
            sensor_sigma: default_sensor_sigma(),
        }
    }
}

pub(crate) fn validate_config(cfg: &ProjectionConfig) -> Result<()> {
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
    if !(cfg.sensor_sigma.is_finite() && cfg.sensor_sigma >= 0.0) {
        return Err(EngineError::msg(format!(
            "sensor_sigma ({}) must be finite and non-negative",
            cfg.sensor_sigma
        )));
    }
    Ok(())
}

pub(crate) fn validate_camera_labeled(label: &str, cam: WorldCameraKey) -> Result<()> {
    let vals = [cam.x, cam.y, cam.z, cam.pan, cam.tilt, cam.roll, cam.fov];
    if !vals.iter().all(|v| v.is_finite()) {
        return Err(EngineError::msg(format!(
            "{label} contains non-finite parameters"
        )));
    }
    if !(cam.fov > 0.0 && cam.fov < 180.0) {
        return Err(EngineError::msg(format!(
            "{label} fov ({}) must be within (0, 180) degrees",
            cam.fov
        )));
    }
    Ok(())
}

pub(crate) fn validate_camera(idx: usize, cam: WorldCameraKey) -> Result<()> {
    validate_camera_labeled(&format!("observation {idx} camera"), cam)
}

pub(crate) fn validate_pose_labeled(label: &str, pose: RigidFramePose) -> Result<()> {
    if !pose.t.iter().all(|v| v.is_finite())
        || !pose.r.iter().all(|row| row.iter().all(|v| v.is_finite()))
    {
        return Err(EngineError::msg(format!(
            "{label} contains non-finite entries"
        )));
    }
    let r = pose.r;
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    if !(det.is_finite() && det.abs() >= 1e-6) {
        return Err(EngineError::msg(format!(
            "{label} rotation matrix is singular (det = {det})"
        )));
    }
    Ok(())
}

pub(crate) fn validate_pose(idx: usize, pose: RigidFramePose) -> Result<()> {
    validate_pose_labeled(&format!("observation {idx} object_pose"), pose)
}

pub(crate) fn validate_geometry(
    positions: &[[f64; 3]],
    normals: Option<&[[f64; 3]]>,
    triangles: &[[u32; 3]],
) -> Result<()> {
    if positions.is_empty() || triangles.is_empty() {
        return Err(EngineError::msg("mesh must contain vertices and triangles"));
    }
    if triangles.len() >= u32::MAX as usize {
        return Err(EngineError::msg(
            "mesh triangle count exceeds u32::MAX sentinel capacity",
        ));
    }
    if let Some(n) = normals {
        if n.len() != positions.len() {
            return Err(EngineError::msg(format!(
                "normal count {} does not match vertex count {}",
                n.len(),
                positions.len()
            )));
        }
        for (vi, nv) in n.iter().enumerate() {
            if !(nv[0].is_finite() && nv[1].is_finite() && nv[2].is_finite()) {
                return Err(EngineError::msg(format!(
                    "vertex normal {vi} contains non-finite coordinates"
                )));
            }
        }
    }
    for (vi, p) in positions.iter().enumerate() {
        if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
            return Err(EngineError::msg(format!(
                "vertex {vi} contains non-finite coordinates"
            )));
        }
    }
    let nverts = positions.len();
    for (ti, &[i0, i1, i2]) in triangles.iter().enumerate() {
        if (i0 as usize) >= nverts || (i1 as usize) >= nverts || (i2 as usize) >= nverts {
            return Err(EngineError::msg(format!(
                "triangle {ti} index [{i0}, {i1}, {i2}] out of bounds for {nverts} vertices"
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_mesh(mesh: ProjectionMeshRef<'_>) -> Result<()> {
    validate_geometry(mesh.positions, mesh.normals, mesh.triangles)?;
    if mesh.uvs.len() != mesh.positions.len() {
        return Err(EngineError::msg(format!(
            "uv count {} does not match vertex count {}",
            mesh.uvs.len(),
            mesh.positions.len()
        )));
    }
    for (vi, uv) in mesh.uvs.iter().enumerate() {
        if !(uv[0].is_finite() && uv[1].is_finite()) {
            return Err(EngineError::msg(format!(
                "vertex UV {vi} contains non-finite coordinates"
            )));
        }
    }
    Ok(())
}

/// Output of [`project_multiframe_uv`]: raw observed radiance plus continuous natural-parameter
/// precision, multi-view disagreement residual, analytical 2×2 pullback metric, calibrated trust,
/// optional Rank-2 specular lobe, and optional preview-only hole-filled texture.
#[derive(Clone, Debug)]
pub struct ProjectionResult {
    pub width: u32,
    pub height: u32,
    /// Raw observed sRGB `u8` pixels (`width * height * 3`); strictly `[0, 0, 0]` where unobserved.
    pub rgb_u8: Vec<u8>,
    /// Raw observed linear-light RGB (`width * height`); strictly `[0.0; 3]` where unobserved.
    pub linear_rgb: Vec<[f32; 3]>,
    /// Optional preview-only hole-filled / gutter-extended sRGB `u8` (`Some` iff `fill_holes != None`).
    pub filled_rgb_u8: Option<Vec<u8>>,
    /// Optional preview-only hole-filled linear RGB (`Some` iff `fill_holes != None`).
    pub filled_linear_rgb: Option<Vec<[f32; 3]>>,
    /// Per-texel natural-parameter precision $\Lambda = \sum w_{\mathrm{eff},t}$ (`0.0` iff unobserved).
    pub precision: Vec<f32>,
    /// Per-texel raw-weight multi-view RMS RGB $L_2$ residual (`0.0` for $\le 1$ view).
    pub residual: Vec<f32>,
    /// Number of unoccluded, mask-valid observations contributing to each texel.
    pub observation_count: Vec<u16>,
    /// Accumulated symmetric 2×2 surface pullback metric `[g_uu, g_uv, g_vv]` where
    /// $G = \sum_t V_t w_t J_t^\top J_t$ and $J_t$ is in `source pixels / atlas texel`.
    pub anisotropy: Vec<[f32; 3]>,
    /// Continuous epistemic trust map (`0` strictly iff unobserved, `1..=255` where observed).
    pub trust_u8: Vec<u8>,
    /// Solved cellular-sheaf exposure / chromatic-gain alignment across reference frames.
    pub sheaf: SheafHarmonization,
    /// Optional normalized sRGB Rank-2 Blinn-Phong specular map (`materials[].extras.specularImage`).
    pub specular_rgb_u8: Option<Vec<u8>>,
    pub specular_gain: f64,
    pub specular_dir_world: [f64; 3],
    pub specular_exponent: f64,
    pub total_mesh_texels: usize,
    pub observed_texels: usize,
    pub unobserved_texels: usize,
    pub observed_ratio: f64,
}

impl ProjectionResult {
    /// Zero-copy natural-parameter epistemic field view over this projected UV atlas.
    pub fn epistemic_field(&self) -> EpistemicFieldView<'_> {
        EpistemicFieldView {
            width: self.width,
            height: self.height,
            support_samples: self.total_mesh_texels,
            linear_rgb: &self.linear_rgb,
            rgb_u8: &self.rgb_u8,
            precision: &self.precision,
            residual: &self.residual,
            observation_count: &self.observation_count,
            trust_u8: &self.trust_u8,
            anisotropy: Some(&self.anisotropy),
        }
    }

    /// Return `(mean_precision, mean_residual, max_residual)` computed strictly over observed
    /// texels (`observation_count > 0 && precision > 0`). Returns `(0.0, 0.0, 0.0)` when nothing
    /// was observed.
    pub fn summary_stats(&self) -> (f64, f64, f64) {
        field::summary_stats_raw(
            &self.precision,
            &self.residual,
            &self.observation_count,
            false,
        )
    }

    /// Fit a precision-weighted Order-1/Order-2 Spherical Harmonics light probe from up to ~2048
    /// strided observed vertices of `mesh`, weighting each sample by `precision / (1 + (residual / 0.08)^2)`.
    pub fn estimate_sh_lighting(&self, mesh: ProjectionMeshRef<'_>) -> ShLightProbe {
        let aw = self.width as usize;
        let ah = self.height as usize;
        let Some(npix) = aw.checked_mul(ah) else {
            return estimate_sh_lighting_weighted(&[]);
        };
        if npix == 0
            || mesh.positions.is_empty()
            || mesh.uvs.len() != mesh.positions.len()
            || self.observation_count.len() < npix
            || self.precision.len() < npix
            || self.residual.len() < npix
            || self.linear_rgb.len() < npix
        {
            return estimate_sh_lighting_weighted(&[]);
        }
        let owned_normals;
        let normals = match mesh.normals {
            Some(n) if n.len() == mesh.positions.len() => n,
            _ => {
                owned_normals = compute_vertex_normals(mesh.positions, mesh.triangles);
                &owned_normals
            }
        };
        let stride = mesh.positions.len().div_ceil(2048).max(1);
        let mut samples = Vec::with_capacity(mesh.positions.len().min(2048));
        for vi in (0..mesh.positions.len()).step_by(stride) {
            let uv = mesh.uvs[vi];
            if !(uv[0].is_finite()
                && uv[1].is_finite()
                && (0.0..=1.0).contains(&uv[0])
                && (0.0..=1.0).contains(&uv[1]))
            {
                continue;
            }
            let tx = (f64::from(uv[0]) * aw as f64 - 0.5)
                .round()
                .clamp(0.0, (aw - 1) as f64) as usize;
            let ty = (f64::from(uv[1]) * ah as f64 - 0.5)
                .round()
                .clamp(0.0, (ah - 1) as f64) as usize;
            let idx = ty * aw + tx;
            if self.observation_count[idx] == 0 {
                continue;
            }
            let p = f64::from(self.precision[idx]);
            let r_raw = f64::from(self.residual[idx]);
            if !(p.is_finite() && p > 0.0 && r_raw.is_finite() && r_raw >= 0.0) {
                continue;
            }
            let r = r_raw / 0.08;
            let w = p / (1.0 + r * r);
            if w > 0.0 && w.is_finite() {
                samples.push((normals[vi], self.linear_rgb[idx], w));
            }
        }
        estimate_sh_lighting_weighted(&samples)
    }
}

/// Area-weighted smooth per-vertex normals in canonical world space.
pub fn compute_vertex_normals(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Vec<[f64; 3]> {
    let mut acc = vec![[0.0f64; 3]; positions.len()];
    for &[ia, ib, ic] in triangles {
        let (a, b, c) = (ia as usize, ib as usize, ic as usize);
        if a >= positions.len() || b >= positions.len() || c >= positions.len() {
            continue;
        }
        let ab = sub3(positions[b], positions[a]);
        let ac = sub3(positions[c], positions[a]);
        let fnrm = cross3(ab, ac);
        if fnrm[0].is_finite() && fnrm[1].is_finite() && fnrm[2].is_finite() {
            for &vi in &[a, b, c] {
                acc[vi][0] += fnrm[0];
                acc[vi][1] += fnrm[1];
                acc[vi][2] += fnrm[2];
            }
        }
    }
    acc.into_iter().map(unit3).collect()
}

/// Flip per-vertex deformed geometric normals whose canonical geometric normal opposes the
/// caller-supplied explicit canonical normal so single-sided culling and signed normal parallax
/// stay orientation-consistent under identity or small non-rigid deformations.
pub(crate) fn align_deformed_normals(
    deformed: &mut [[f64; 3]],
    geom_canon: &[[f64; 3]],
    explicit_canon: &[[f64; 3]],
) {
    for ((d, gc), ec) in deformed.iter_mut().zip(geom_canon).zip(explicit_canon) {
        if dot3(*gc, *ec) < 0.0 {
            *d = [-d[0], -d[1], -d[2]];
        }
    }
}

/// Invert a well-conditioned 2×2 source-pixel Jacobian `j = d(px, py) / d(u, v)` (prescaled for
/// overflow safety) to obtain per-source-pixel camera depth slopes `(dz/dpx, dz/dpy)`.
#[inline]
pub(crate) fn depth_slope_per_px(
    j: [[f64; 2]; 2],
    dz_u: f64,
    dz_v: f64,
    max_slope: f64,
) -> Option<(f64, f64)> {
    if !(dz_u.is_finite() && dz_v.is_finite() && max_slope.is_finite() && max_slope >= 0.0) {
        return None;
    }
    let [[j00, j01], [j10, j11]] = j;
    let sc = j00.abs().max(j01.abs()).max(j10.abs()).max(j11.abs());
    if !(sc > 0.0 && sc.is_finite()) {
        return None;
    }
    let (a, b, c, d) = (j00 / sc, j01 / sc, j10 / sc, j11 / sc);
    let det_s = a * d - b * c;
    if !(det_s.is_finite() && det_s.abs() > 1e-8) {
        return None;
    }
    let dz_dpx = ((d * dz_u - c * dz_v) / det_s) / sc;
    let dz_dpy = ((-b * dz_u + a * dz_v) / det_s) / sc;
    if dz_dpx.is_finite() && dz_dpy.is_finite() && dz_dpx.hypot(dz_dpy) <= max_slope {
        Some((dz_dpx, dz_dpy))
    } else {
        None
    }
}

/// Symmetric overflow-safe linear interpolation from an inside vertex (`d_in >= 0`) to an
/// outside vertex (`d_out < 0`), ensuring reversed shared edges intersect at identical coordinates.
#[inline]
fn lerp_clip_plane(p_in: [f64; 3], d_in: f64, p_out: [f64; 3], d_out: f64) -> [f64; 3] {
    let denom = d_in - d_out;
    let t = if denom > 0.0 && denom.is_finite() {
        (d_in / denom).clamp(0.0, 1.0)
    } else if denom.is_infinite() {
        let si = d_in * 0.5;
        let so = d_out * 0.5;
        let sd = si - so;
        if sd > 0.0 && sd.is_finite() {
            (si / sd).clamp(0.0, 1.0)
        } else {
            0.5
        }
    } else {
        0.0
    };
    let s = 1.0 - t;
    [
        s * p_in[0] + t * p_out[0],
        s * p_in[1] + t * p_out[1],
        s * p_in[2] + t * p_out[2],
    ]
}

/// Clip a camera-space triangle `(rx, ry, ahead)` against the 5 linear frustum half-spaces
/// (near `ahead >= NEAR_CLIP_AHEAD` plus left/right/top/bottom padded by 1.5 px) so clipped
/// screen-space vertices always remain bounded to the viewport without huge barycentric dilation.
fn clip_tri_frustum(
    verts: [[f64; 3]; 3],
    cam: &Camera,
    aspect: f64,
    w_f: f64,
    h_f: f64,
) -> ([[f64; 3]; 8], usize) {
    let pad_u = 1.5 * aspect / w_f.max(1.0);
    let pad_v = 1.5 / h_f.max(1.0);
    let sx_min = -pad_u;
    let sx_max = aspect + pad_u;
    let sy_min = -pad_v;
    let sy_max = 1.0 + pad_v;
    let f = cam.focal;
    // Half-spaces `ax * rx + ay * ry + az * ahead + c >= 0`.
    let planes: [[f64; 4]; 5] = [
        [0.0, 0.0, 1.0, -NEAR_CLIP_AHEAD],
        [f, 0.0, cam.center.0 - sx_min, 0.0],
        [-f, 0.0, sx_max - cam.center.0, 0.0],
        [0.0, f, cam.center.1 - sy_min, 0.0],
        [0.0, -f, sy_max - cam.center.1, 0.0],
    ];

    let mut cur = [[0.0f64; 3]; 8];
    cur[0] = verts[0];
    cur[1] = verts[1];
    cur[2] = verts[2];
    let mut n = 3usize;
    let mut next = [[0.0f64; 3]; 8];

    for (pi, &[ax, ay, az, c]) in planes.iter().enumerate() {
        let mut m = 0usize;
        for i in 0..n {
            let a = cur[i];
            let b = cur[(i + 1) % n];
            let da = ax * a[0] + ay * a[1] + az * a[2] + c;
            let db = ax * b[0] + ay * b[1] + az * b[2] + c;
            if !(da.is_finite() && db.is_finite()) {
                return (cur, 0);
            }
            let a_in = da >= 0.0;
            let b_in = db >= 0.0;
            if a_in {
                next[m] = a;
                m += 1;
            }
            if a_in != b_in {
                let mut pt = if a_in {
                    lerp_clip_plane(a, da, b, db)
                } else {
                    lerp_clip_plane(b, db, a, da)
                };
                if pi == 0 || pt[2] < NEAR_CLIP_AHEAD {
                    pt[2] = NEAR_CLIP_AHEAD;
                }
                next[m] = pt;
                m += 1;
            }
        }
        if m < 3 {
            return (next, 0);
        }
        cur[..m].copy_from_slice(&next[..m]);
        n = m;
    }
    (cur, n)
}

#[inline]
fn project_cam_space(
    cam: &Camera,
    c: [f64; 3],
    aspect: f64,
    w_f: f64,
    h_f: f64,
) -> Option<[f64; 3]> {
    let ahead = c[2];
    if !(ahead >= NEAR_CLIP_AHEAD && ahead.is_finite()) {
        return None;
    }
    let sx = cam.center.0 + cam.focal * c[0] / ahead;
    let sy = cam.center.1 + cam.focal * c[1] / ahead;
    let px = (sx / aspect) * w_f - 0.5;
    let py = sy * h_f - 0.5;
    if px.is_finite() && py.is_finite() {
        Some([px, py, ahead])
    } else {
        None
    }
}

/// Rasterize a floating-point camera depth buffer (`ahead` in frame heights) for self-occlusion,
/// clipping triangles that straddle the near plane or extend far outside the viewport against
/// all 5 camera-space frustum planes.
pub fn rasterize_zbuffer(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    pose: &RigidFramePose,
    cam: &Camera,
    width: usize,
    height: usize,
) -> Vec<f32> {
    let aspect = width as f64 / height.max(1) as f64;
    if !(aspect.is_finite() && aspect > 1e-9 && cam.focal.is_finite() && cam.focal > 1e-9) {
        return gauge_raster::zbuf::rasterize_zbuf_f32_with_config(
            &[],
            &[],
            width,
            height,
            gauge_raster::zbuf::DepthRasterConfig::ATLAS,
        );
    }
    let w_f = width as f64;
    let h_f = height as f64;
    let n_orig = positions.len();
    let max_coord_x = 4.0 * w_f;
    let max_coord_y = 4.0 * h_f;
    let mut cam_pts: Vec<[f64; 3]> = Vec::with_capacity(n_orig);
    let mut projected: Vec<Option<[f64; 3]>> = Vec::with_capacity(n_orig);
    let mut far_offscreen: Vec<bool> = Vec::with_capacity(n_orig);
    for &p in positions {
        let pw = pose.transform_point(p);
        let d = sub3(pw, cam.eye);
        let cp = [dot3(d, cam.right), dot3(d, cam.down), dot3(d, cam.forward)];
        cam_pts.push(cp);
        if cp[0].is_finite() && cp[1].is_finite() && cp[2].is_finite() {
            let proj = project_cam_space(cam, cp, aspect, w_f, h_f);
            let off = proj.is_some_and(|pv| {
                pv[0] < -max_coord_x
                    || pv[0] > max_coord_x
                    || pv[1] < -max_coord_y
                    || pv[1] > max_coord_y
            });
            projected.push(proj);
            far_offscreen.push(off);
        } else {
            projected.push(None);
            far_offscreen.push(false);
        }
    }

    // Lazily allocate a triangle list only when at least one triangle needs frustum clipping.
    // Filter earlier triangles against `n_orig` so skipped OOB indices can never alias newly
    // appended clipped vertices.
    let mut clipped_tris: Option<Vec<[u32; 3]>> = None;
    for (ti, &tri) in triangles.iter().enumerate() {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= n_orig || b >= n_orig || c >= n_orig {
            continue;
        }
        let ca = cam_pts[a];
        let cb = cam_pts[b];
        let cc = cam_pts[c];
        if !(ca.iter().all(|v| v.is_finite())
            && cb.iter().all(|v| v.is_finite())
            && cc.iter().all(|v| v.is_finite()))
        {
            continue;
        }
        let in_count = usize::from(ca[2] >= NEAR_CLIP_AHEAD)
            + usize::from(cb[2] >= NEAR_CLIP_AHEAD)
            + usize::from(cc[2] >= NEAR_CLIP_AHEAD);
        if in_count == 0 {
            continue;
        }
        let needs_clip = in_count < 3 || far_offscreen[a] || far_offscreen[b] || far_offscreen[c];
        if !needs_clip {
            if let Some(list) = clipped_tris.as_mut() {
                list.push(tri);
            }
        } else {
            let list = clipped_tris.get_or_insert_with(|| {
                triangles[..ti]
                    .iter()
                    .copied()
                    .filter(|&[ia, ib, ic]| {
                        (ia as usize) < n_orig && (ib as usize) < n_orig && (ic as usize) < n_orig
                    })
                    .collect()
            });
            let (poly, n_poly) = clip_tri_frustum([ca, cb, cc], cam, aspect, w_f, h_f);
            if n_poly >= 3 && projected.len() + n_poly <= u32::MAX as usize {
                let base_idx = projected.len() as u32;
                let mut ok = true;
                for v in &poly[..n_poly] {
                    if let Some(pv) = project_cam_space(cam, *v, aspect, w_f, h_f) {
                        projected.push(Some(pv));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    for k in 1..(n_poly as u32 - 1) {
                        list.push([base_idx, base_idx + k, base_idx + k + 1]);
                    }
                } else {
                    projected.truncate(base_idx as usize);
                }
            }
        }
    }

    let tris_ref = clipped_tris.as_deref().unwrap_or(triangles);
    gauge_raster::zbuf::rasterize_zbuf_f32_with_config(
        &projected,
        tris_ref,
        width,
        height,
        gauge_raster::zbuf::DepthRasterConfig::ATLAS,
    )
}

pub(crate) struct PreparedObs<'a> {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) aspect: f64,
    pub(crate) cam: Camera,
    pub(crate) pose: RigidFramePose,
    pub(crate) linear_rgb: Vec<[f32; 3]>,
    pub(crate) inv_gain: [f64; 3],
    pub(crate) valid_mask: Option<&'a [u8]>,
    pub(crate) deformed_positions: Option<&'a [[f64; 3]]>,
    pub(crate) deformed_normals: Option<Vec<[f64; 3]>>,
    pub(crate) zbuf: Vec<f32>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TexelSample {
    pub(crate) frame: usize,
    pub(crate) rgb: [f64; 3],
    pub(crate) weight: f64,
    pub(crate) view_dir: [f64; 3],
    pub(crate) normal: [f64; 3],
    pub(crate) metric: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BakeTolerances {
    pub(crate) double_sided: bool,
    pub(crate) depth_tol_rel: f64,
    pub(crate) depth_tol_abs: f64,
    pub(crate) min_view_cos: f64,
    pub(crate) atlas_size: (usize, usize),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ObservedTap {
    pub(crate) rgb: [f64; 3],
    pub(crate) weight: f64,
    pub(crate) border_w: f64,
    pub(crate) facing: f64,
    pub(crate) view_dir_world: [f64; 3],
    pub(crate) normal_world: [f64; 3],
    pub(crate) jac: Option<[[f64; 2]; 2]>,
    pub(crate) metric: [f64; 3],
}

struct PassOut {
    in_mesh: bool,
    rgb: [f32; 3],
    precision: f32,
    residual: f32,
    obs_count: u16,
    metric: [f32; 3],
    luma_spread: f64,
    refl_vec: [f64; 3],
    refl_weight: f64,
}

/// Evaluate one prepared reference observation at canonical local point `p_local`, smooth normal
/// `n_local`, and optional local tangent derivatives `local_tangents`, performing Z-buffer
/// occlusion rejection, 4-tap validity-mask anti-bleed, and 4-corner depth-gated Heckbert EWA
/// integration whenever the pullback footprint minifies.
#[inline]
pub(crate) fn sample_prepared_observation(
    prep: &PreparedObs<'_>,
    p_local: [f64; 3],
    n_local: [f64; 3],
    local_tangents: Option<([f64; 3], [f64; 3])>,
    tol: BakeTolerances,
    apply_gain: bool,
) -> Option<ObservedTap> {
    let p_w = prep.pose.transform_point(p_local);
    let mut n_w = prep.pose.transform_normal(n_local);
    let (u, v, ahead) = project_with_camera(&prep.cam, p_w, prep.aspect)?;
    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
        return None;
    }
    let view_dir = unit3(sub3(prep.cam.eye, p_w));
    let raw_cos = dot3(n_w, view_dir);
    let facing = if tol.double_sided {
        if raw_cos < 0.0 {
            n_w = [-n_w[0], -n_w[1], -n_w[2]];
        }
        raw_cos.abs()
    } else {
        raw_cos
    };
    if facing < tol.min_view_cos {
        return None;
    }

    let ow = prep.width;
    let oh = prep.height;
    if ow == 0 || oh == 0 {
        return None;
    }
    let uu = u * ow as f64;
    let vv = v * oh as f64;
    let fx = uu - 0.5;
    let fy = vv - 0.5;
    let ix = fx.round().clamp(0.0, (ow - 1) as f64) as usize;
    let iy = fy.round().clamp(0.0, (oh - 1) as f64) as usize;

    let z_ref = prep.zbuf[iy * ow + ix];
    let slope_tol = tol.depth_tol_rel + 0.02 * (1.0 - facing.clamp(0.0, 1.0));
    if z_ref.is_finite() && ahead > f64::from(z_ref) * (1.0 + slope_tol) + tol.depth_tol_abs {
        return None;
    }
    let z_anchor = if z_ref.is_finite() {
        f64::from(z_ref).min(ahead)
    } else {
        ahead
    };
    // Floor depth tolerance by a few f32 ULPs so `depth_tol_rel == 0 && depth_tol_abs == 0`
    // does not reject on-surface EWA taps purely from f32 z-buffer quantization.
    let depth_margin_base = (z_anchor * slope_tol + tol.depth_tol_abs)
        .max(4.0 * f64::from(f32::EPSILON) * z_anchor.max(1.0));

    let x0 = fx.floor().clamp(0.0, (ow - 1) as f64) as usize;
    let y0 = fy.floor().clamp(0.0, (oh - 1) as f64) as usize;
    let x1 = (x0 + 1).min(ow - 1);
    let y1 = (y0 + 1).min(oh - 1);
    if let Some(mask) = prep.valid_mask
        && (mask[y0 * ow + x0] == 0
            || mask[y0 * ow + x1] == 0
            || mask[y1 * ow + x0] == 0
            || mask[y1 * ow + x1] == 0)
    {
        return None;
    }

    let border_w = border_weight(u, v);
    let weight = footprint_weight(facing, border_w, ahead);
    if !(weight > 0.0 && weight.is_finite()) {
        return None;
    }

    let bilinear_at =
        |sx0: usize, sy0: usize, sx1: usize, sy1: usize, wx: f64, wy: f64| -> [f64; 3] {
            let c00 = prep.linear_rgb[sy0 * ow + sx0];
            let c10 = prep.linear_rgb[sy0 * ow + sx1];
            let c01 = prep.linear_rgb[sy1 * ow + sx0];
            let c11 = prep.linear_rgb[sy1 * ow + sx1];
            [0, 1, 2].map(|ch| {
                let top = f64::from(c00[ch]) * (1.0 - wx) + f64::from(c10[ch]) * wx;
                let bot = f64::from(c01[ch]) * (1.0 - wx) + f64::from(c11[ch]) * wx;
                top * (1.0 - wy) + bot * wy
            })
        };
    let wx0 = (fx - x0 as f64).clamp(0.0, 1.0);
    let wy0 = (fy - y0 as f64).clamp(0.0, 1.0);

    let (jac, dz_tx, dz_ty) = if let Some((du_l, dv_l)) = local_tangents {
        let du_w = prep.pose.transform_vector(du_l);
        let dv_w = prep.pose.transform_vector(dv_l);
        let dz_u = dot3(du_w, prep.cam.forward) / (tol.atlas_size.0.max(1) as f64);
        let dz_v = dot3(dv_w, prep.cam.forward) / (tol.atlas_size.1.max(1) as f64);
        let j = camera_pullback_jacobian(
            &prep.cam,
            p_w,
            du_w,
            dv_w,
            (ow, oh),
            tol.atlas_size,
            prep.aspect,
        );
        (
            j,
            if dz_u.is_finite() { dz_u } else { 0.0 },
            if dz_v.is_finite() { dz_v } else { 0.0 },
        )
    } else {
        (None, 0.0, 0.0)
    };
    let metric = jac.map_or([0.0; 3], metric_from_jacobian);
    let px_slope = jac.and_then(|j| depth_slope_per_px(j, dz_tx, dz_ty, 0.25 * ahead.max(1.0)));

    let center_rgb = |margin: f64| -> Option<[f64; 3]> {
        if !z_ref.is_finite() {
            return Some(bilinear_at(x0, y0, x1, y1, wx0, wy0));
        }
        let (dz_dx, dz_dy) = px_slope.unwrap_or((0.0, 0.0));
        let corners = [
            (x0, y0, (1.0 - wx0) * (1.0 - wy0)),
            (x1, y0, wx0 * (1.0 - wy0)),
            (x0, y1, (1.0 - wx0) * wy0),
            (x1, y1, wx0 * wy0),
        ];
        let mut acc = [0.0f64; 3];
        let mut w_sum = 0.0f64;
        for (cx, cy, cw) in corners {
            if cw <= 0.0 {
                continue;
            }
            let zt = prep.zbuf[cy * ow + cx];
            let z_pred = ahead + dz_dx * (cx as f64 + 0.5 - uu) + dz_dy * (cy as f64 + 0.5 - vv);
            if zt.is_finite() && z_pred.is_finite() && (f64::from(zt) - z_pred).abs() <= margin {
                let c = prep.linear_rgb[cy * ow + cx];
                acc[0] += cw * f64::from(c[0]);
                acc[1] += cw * f64::from(c[1]);
                acc[2] += cw * f64::from(c[2]);
                w_sum += cw;
            }
        }
        if w_sum > 0.0 && w_sum.is_finite() {
            let inv = 1.0 / w_sum;
            Some([acc[0] * inv, acc[1] * inv, acc[2] * inv])
        } else {
            None
        }
    };

    let f32_cap = f64::from(f32::MAX) * 0.5;
    let raw_rgb = if let Some(j) = jac
        && j[0][0].abs() < f32_cap
        && j[0][1].abs() < f32_cap
        && j[1][0].abs() < f32_cap
        && j[1][1].abs() < f32_cap
    {
        let ewa_metric = PullbackMetric::from_jacobian([
            [j[0][0] as f32, j[0][1] as f32],
            [j[1][0] as f32, j[1][1] as f32],
        ]);
        if ewa_metric.is_unit_or_magnifying() {
            center_rgb(depth_margin_base)?
        } else {
            let ow_f = ow as f64;
            let oh_f = oh as f64;
            let vmax = [
                f64::from(ewa_metric.v_max[0]),
                f64::from(ewa_metric.v_max[1]),
            ];
            let vmin = [-vmax[1], vmax[0]];
            let corner_dz = 0.5 * dz_tx.hypot(dz_ty)
                / f64::from(ewa_metric.major_uv[0].hypot(ewa_metric.major_uv[1])).max(1.0);
            let tap_margin = depth_margin_base
                + if corner_dz.is_finite() {
                    corner_dz
                } else {
                    0.0
                };
            let z_ok = |cx: usize, cy: usize, z_pred: f64| -> bool {
                let zt = prep.zbuf[cy * ow + cx];
                zt.is_finite() && (f64::from(zt) - z_pred).abs() <= tap_margin
            };
            match sample_ewa_taps(uu as f32, vv as f32, &ewa_metric, |px_f, py_f, ti, tj| {
                let px = f64::from(px_f);
                let py = f64::from(py_f);
                if !(px.is_finite()
                    && py.is_finite()
                    && px >= 0.0
                    && py >= 0.0
                    && px <= ow_f
                    && py <= oh_f)
                {
                    return None;
                }
                let sfx = px - 0.5;
                let sfy = py - 0.5;
                let sx0 = sfx.floor().clamp(0.0, (ow - 1) as f64) as usize;
                let sy0 = sfy.floor().clamp(0.0, (oh - 1) as f64) as usize;
                let sx1 = (sx0 + 1).min(ow - 1);
                let sy1 = (sy0 + 1).min(oh - 1);
                let wx = (sfx - sx0 as f64).clamp(0.0, 1.0);
                let wy = (sfy - sy0 as f64).clamp(0.0, 1.0);
                if let Some(mask) = prep.valid_mask
                    && (mask[sy0 * ow + sx0] == 0
                        || mask[sy0 * ow + sx1] == 0
                        || mask[sy1 * ow + sx0] == 0
                        || mask[sy1 * ow + sx1] == 0)
                {
                    return None;
                }
                let dt_u = vmax[0] * f64::from(ti) + vmin[0] * f64::from(tj);
                let dt_v = vmax[1] * f64::from(ti) + vmin[1] * f64::from(tj);
                let z_pred = ahead + dz_tx * dt_u + dz_ty * dt_v;
                if !z_pred.is_finite()
                    || !z_ok(sx0, sy0, z_pred)
                    || (wx > 0.0 && !z_ok(sx1, sy0, z_pred))
                    || (wy > 0.0 && !z_ok(sx0, sy1, z_pred))
                    || (wx > 0.0 && wy > 0.0 && !z_ok(sx1, sy1, z_pred))
                {
                    return None;
                }
                Some(bilinear_at(sx0, sy0, sx1, sy1, wx, wy))
            }) {
                Some(rgb) => rgb,
                None => center_rgb(tap_margin)?,
            }
        }
    } else {
        center_rgb(depth_margin_base)?
    };

    let inv_g = if apply_gain { prep.inv_gain } else { [1.0; 3] };
    let rgb = [0, 1, 2].map(|ch| (raw_rgb[ch] * inv_g[ch]).max(0.0));
    Some(ObservedTap {
        rgb,
        weight,
        border_w,
        facing,
        view_dir_world: view_dir,
        normal_world: n_w,
        jac,
        metric,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "inner per-texel projection kernel avoids per-call wrapper allocation"
)]
fn sample_texel_observations(
    tri: [u32; 3],
    bary: [f64; 3],
    canon_tangents: Option<([f64; 3], [f64; 3])>,
    uvs: &[[f32; 2]],
    canon_positions: &[[f64; 3]],
    canon_normals: &[[f64; 3]],
    prepared: &[PreparedObs<'_>],
    tol: BakeTolerances,
    apply_gain: bool,
    out: &mut Vec<TexelSample>,
) {
    out.clear();
    let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
    let [b0, b1, b2] = bary;
    let p_can = [0, 1, 2].map(|a| {
        b0 * canon_positions[i0][a] + b1 * canon_positions[i1][a] + b2 * canon_positions[i2][a]
    });
    let n_can = unit3([0, 1, 2].map(|a| {
        b0 * canon_normals[i0][a] + b1 * canon_normals[i1][a] + b2 * canon_normals[i2][a]
    }));

    for (frame_idx, prep) in prepared.iter().enumerate() {
        let (p_local, n_local, local_tangents) = if let (Some(dp), Some(dn)) =
            (prep.deformed_positions, prep.deformed_normals.as_deref())
        {
            let pd = [0, 1, 2].map(|a| b0 * dp[i0][a] + b1 * dp[i1][a] + b2 * dp[i2][a]);
            let nd = unit3([0, 1, 2].map(|a| b0 * dn[i0][a] + b1 * dn[i1][a] + b2 * dn[i2][a]));
            let dt = triangle_uv_tangents(dp[i0], dp[i1], dp[i2], uvs[i0], uvs[i1], uvs[i2]);
            (pd, nd, dt)
        } else {
            (p_can, n_can, canon_tangents)
        };
        if let Some(tap) =
            sample_prepared_observation(prep, p_local, n_local, local_tangents, tol, apply_gain)
        {
            out.push(TexelSample {
                frame: frame_idx,
                rgb: tap.rgb,
                weight: tap.weight,
                view_dir: tap.view_dir_world,
                normal: tap.normal_world,
                metric: tap.metric,
            });
        }
    }
}

pub(crate) fn validate_observations(
    observations: &[FrameObservation],
    n_verts: usize,
) -> Result<()> {
    if observations.is_empty() {
        return Err(EngineError::msg(
            "at least one reference frame observation is required",
        ));
    }
    if observations.len() > MAX_OBSERVATIONS {
        return Err(EngineError::msg(format!(
            "{} observations exceed the {MAX_OBSERVATIONS}-frame limit",
            observations.len()
        )));
    }
    let mut total_obs_pixels = 0u64;
    for (i, obs) in observations.iter().enumerate() {
        validate_camera(i, obs.camera)?;
        if let Some(pose) = obs.object_pose {
            validate_pose(i, pose)?;
        }
        if obs.width == 0 || obs.height == 0 {
            return Err(EngineError::msg(format!(
                "observation {i} has zero dimension {}×{}",
                obs.width, obs.height
            )));
        }
        let obs_px_u64 = u64::from(obs.width) * u64::from(obs.height);
        total_obs_pixels = total_obs_pixels.saturating_add(obs_px_u64);
        if total_obs_pixels > MAX_TOTAL_OBS_PIXELS {
            return Err(EngineError::msg(format!(
                "cumulative observation pixels ({total_obs_pixels}) exceed {MAX_TOTAL_OBS_PIXELS}-pixel limit"
            )));
        }
        let npix = (obs.width as usize)
            .checked_mul(obs.height as usize)
            .ok_or_else(|| EngineError::msg(format!("observation {i} dimensions overflow")))?;
        let expect_rgb = npix
            .checked_mul(3)
            .ok_or_else(|| EngineError::msg(format!("observation {i} RGB size overflow")))?;
        if obs.rgb_u8.len() != expect_rgb {
            return Err(EngineError::msg(format!(
                "observation {i} has {} RGB bytes, expected {expect_rgb}",
                obs.rgb_u8.len()
            )));
        }
        if let Some(mask) = &obs.valid_mask
            && mask.len() != npix
        {
            return Err(EngineError::msg(format!(
                "observation {i} mask has {} bytes, expected {npix}",
                mask.len()
            )));
        }
        if let Some(dp) = &obs.deformed_positions {
            if dp.len() != n_verts {
                return Err(EngineError::msg(format!(
                    "observation {i} deformed vertex count {} != {n_verts}",
                    dp.len()
                )));
            }
            for (vi, p) in dp.iter().enumerate() {
                if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                    return Err(EngineError::msg(format!(
                        "observation {i} deformed vertex {vi} contains non-finite coordinates"
                    )));
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn prepare_observations<'a>(
    positions: &[[f64; 3]],
    explicit_normals: Option<&[[f64; 3]]>,
    triangles: &[[u32; 3]],
    observations: &'a [FrameObservation],
) -> Vec<PreparedObs<'a>> {
    let lut = &*SRGB_TO_LINEAR_LUT;
    let geom_canon = if explicit_normals.is_some()
        && observations.iter().any(|o| o.deformed_positions.is_some())
    {
        Some(compute_vertex_normals(positions, triangles))
    } else {
        None
    };
    observations
        .par_iter()
        .map(|obs| {
            let w = obs.width as usize;
            let h = obs.height as usize;
            let aspect = w as f64 / h as f64;
            let cam = obs.camera.to_gauge_camera(aspect);
            let pose = obs.object_pose.unwrap_or_default();
            let linear_rgb: Vec<[f32; 3]> = obs
                .rgb_u8
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| [lut[c[0] as usize], lut[c[1] as usize], lut[c[2] as usize]])
                .collect();
            let (deformed_positions, deformed_normals, zbuf_verts) =
                if let Some(dp) = obs.deformed_positions.as_deref() {
                    let mut dn = compute_vertex_normals(dp, triangles);
                    if let (Some(gc), Some(ec)) = (geom_canon.as_deref(), explicit_normals) {
                        align_deformed_normals(&mut dn, gc, ec);
                    }
                    (Some(dp), Some(dn), dp)
                } else {
                    (None, None, positions)
                };
            let zbuf = rasterize_zbuffer(zbuf_verts, triangles, &pose, &cam, w, h);
            PreparedObs {
                width: w,
                height: h,
                aspect,
                cam,
                pose,
                linear_rgb,
                inv_gain: [1.0; 3],
                valid_mask: obs.valid_mask.as_deref(),
                deformed_positions,
                deformed_normals,
                zbuf,
            }
        })
        .collect()
}

pub(crate) fn rasterize_uv_owners(
    uvs: &[[f32; 2]],
    triangles: &[[u32; 3]],
    aw: usize,
    ah: usize,
) -> (Vec<u32>, Vec<[f32; 3]>) {
    if aw == 0 || ah == 0 {
        return (Vec::new(), Vec::new());
    }
    let Some(npix) = aw.checked_mul(ah) else {
        return (Vec::new(), Vec::new());
    };
    let mut owner_tri = vec![u32::MAX; npix];
    let mut owner_bary = vec![[0.0f32; 3]; npix];
    for (ti, &[i0, i1, i2]) in triangles.iter().enumerate() {
        let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
        let p0 = (
            f64::from(uvs[a][0]) * aw as f64 - 0.5,
            f64::from(uvs[a][1]) * ah as f64 - 0.5,
        );
        let p1 = (
            f64::from(uvs[b][0]) * aw as f64 - 0.5,
            f64::from(uvs[b][1]) * ah as f64 - 0.5,
        );
        let p2 = (
            f64::from(uvs[c][0]) * aw as f64 - 0.5,
            f64::from(uvs[c][1]) * ah as f64 - 0.5,
        );
        let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as i64;
        let max_x = p0.0.max(p1.0).max(p2.0).ceil().min((aw - 1) as f64) as i64;
        let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as i64;
        let max_y = p0.1.max(p1.1).max(p2.1).ceil().min((ah - 1) as f64) as i64;
        if min_x > max_x || min_y > max_y {
            continue;
        }
        let area = edge2d(p0.0, p0.1, p1.0, p1.1, p2.0, p2.1);
        if area.abs() < 1e-8 {
            continue;
        }
        let inv_area = 1.0 / area;
        for ty in min_y..=max_y {
            let y = ty as f64;
            let row = ty as usize * aw;
            for tx in min_x..=max_x {
                let x = tx as f64;
                let w0 = edge2d(p1.0, p1.1, p2.0, p2.1, x, y) * inv_area;
                let w1 = edge2d(p2.0, p2.1, p0.0, p0.1, x, y) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
                    let idx = row + tx as usize;
                    if owner_tri[idx] == u32::MAX {
                        let cw0 = w0.max(0.0);
                        let cw1 = w1.max(0.0);
                        let cw2 = w2.max(0.0);
                        let s = (cw0 + cw1 + cw2).max(1e-12);
                        owner_tri[idx] = ti as u32;
                        owner_bary[idx] = [(cw0 / s) as f32, (cw1 / s) as f32, (cw2 / s) as f32];
                    }
                }
            }
        }
    }
    (owner_tri, owner_bary)
}

struct Rank2TexelOut {
    base: [f32; 3],
    spec: [f32; 3],
    precision: f32,
    residual: f32,
    metric: [f32; 3],
}

/// Project calibrated reference video frames onto an authored canonical mesh's UV atlas,
/// preserving continuous natural-parameter precision, multi-view residual, analytical 2×2
/// pullback metric, and calibrated epistemic trust.
pub fn project_multiframe_uv(
    mesh: ProjectionMeshRef<'_>,
    observations: &[FrameObservation],
    atlas_w: u32,
    atlas_h: u32,
    config: &ProjectionConfig,
) -> Result<ProjectionResult> {
    if atlas_w == 0 || atlas_h == 0 || atlas_w > MAX_ATLAS_SIDE || atlas_h > MAX_ATLAS_SIDE {
        return Err(EngineError::msg(format!(
            "atlas size {atlas_w}×{atlas_h} must be within 1..={MAX_ATLAS_SIDE}"
        )));
    }
    validate_config(config)?;
    validate_mesh(mesh)?;
    validate_observations(observations, mesh.positions.len())?;

    let positions = mesh.positions;
    let uvs = mesh.uvs;
    let triangles = mesh.triangles;
    let owned_normals;
    let nrms = match mesh.normals {
        Some(n) => n,
        None => {
            owned_normals = compute_vertex_normals(positions, triangles);
            &owned_normals
        }
    };

    let canon_tangents: Vec<Option<([f64; 3], [f64; 3])>> = triangles
        .iter()
        .map(|&[i0, i1, i2]| {
            let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
            triangle_uv_tangents(
                positions[a],
                positions[b],
                positions[c],
                uvs[a],
                uvs[b],
                uvs[c],
            )
        })
        .collect();

    let mut prepared = prepare_observations(positions, mesh.normals, triangles, observations);

    let aw = atlas_w as usize;
    let ah = atlas_h as usize;
    let npix = aw * ah;
    let tol = BakeTolerances {
        double_sided: config.double_sided,
        depth_tol_rel: config.depth_tol_rel,
        depth_tol_abs: config.depth_tol_abs,
        min_view_cos: config.min_view_cos,
        atlas_size: (aw, ah),
    };
    let pde_iters = config.pde_iters.min(512);
    let sensor_sigma = config.sensor_sigma;

    // Step 1: Rasterize UV triangles into texel ownership table (`tri_idx` + barycentrics).
    let (owner_tri, owner_bary) = rasterize_uv_owners(uvs, triangles, aw, ah);

    // Step 1b: Optional cellular-sheaf exposure / chromatic-gain harmonization across overlaps.
    let sheaf = if config.exposure_mode != ExposureMode::Off && prepared.len() >= 2 {
        let owned_indices: Vec<usize> = (0..npix).filter(|&i| owner_tri[i] != u32::MAX).collect();
        let stride = owned_indices.len().div_ceil(MAX_SHEAF_PROBES).max(1);
        let probe_overlaps: Vec<Vec<OverlapSample>> = owned_indices
            .iter()
            .step_by(stride)
            .take(MAX_SHEAF_PROBES)
            .copied()
            .collect::<Vec<_>>()
            .into_par_iter()
            .map_init(
                || Vec::<TexelSample>::with_capacity(prepared.len().min(32)),
                |buf, idx| {
                    let ti = owner_tri[idx] as usize;
                    sample_texel_observations(
                        triangles[ti],
                        owner_bary[idx].map(f64::from),
                        canon_tangents[ti],
                        uvs,
                        positions,
                        nrms,
                        &prepared,
                        tol,
                        false,
                        buf,
                    );
                    if buf.len() < 2 {
                        Vec::new()
                    } else {
                        buf.iter()
                            .map(|s| OverlapSample {
                                frame: s.frame,
                                rgb: s.rgb,
                                weight: s.weight,
                            })
                            .collect()
                    }
                },
            )
            .filter(|v| v.len() >= 2)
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

    let allow_specular = config.fit_specular
        && prepared.len() >= 3
        && multi_view_angular_spread_deg(positions, &prepared) > 3.0;

    // Step 2a: Parallel visibility-tested pullback, Huber fusion, natural-parameter precision,
    // raw-weight multi-view residual, analytical 2×2 pullback metric, and specular probe votes.
    let baked_samples: Vec<PassOut> = (0..npix)
        .into_par_iter()
        .map_init(
            || {
                let cap = prepared.len().min(32);
                (
                    Vec::<TexelSample>::with_capacity(cap),
                    Vec::<([f64; 3], f64)>::with_capacity(cap),
                    Vec::<f64>::with_capacity(cap),
                )
            },
            |(samples, pairs, eff_w), idx| {
                let ti = owner_tri[idx];
                if ti == u32::MAX {
                    return PassOut {
                        in_mesh: false,
                        rgb: [0.0; 3],
                        precision: 0.0,
                        residual: 0.0,
                        obs_count: 0,
                        metric: [0.0; 3],
                        luma_spread: 0.0,
                        refl_vec: [0.0; 3],
                        refl_weight: 0.0,
                    };
                }
                let ti_u = ti as usize;
                sample_texel_observations(
                    triangles[ti_u],
                    owner_bary[idx].map(f64::from),
                    canon_tangents[ti_u],
                    uvs,
                    positions,
                    nrms,
                    &prepared,
                    tol,
                    true,
                    samples,
                );
                if samples.is_empty() {
                    return PassOut {
                        in_mesh: true,
                        rgb: [0.0; 3],
                        precision: 0.0,
                        residual: 0.0,
                        obs_count: 0,
                        metric: [0.0; 3],
                        luma_spread: 0.0,
                        refl_vec: [0.0; 3],
                        refl_weight: 0.0,
                    };
                }
                pairs.clear();
                for s in samples.iter() {
                    pairs.push((s.rgb, s.weight));
                }
                let fused = fuse_multiview_huber(pairs, eff_w);
                let g_acc = accumulate_metric(samples.iter().map(|s| s.metric), eff_w);

                let mut pos_excess_max = 0.0f64;
                let mut refl_vec = [0.0f64; 3];
                let mut refl_weight = 0.0f64;
                if allow_specular && samples.len() >= 3 && fused.precision > 0.0 {
                    for s in samples.iter() {
                        let ndotv = dot3(s.normal, s.view_dir);
                        if ndotv <= 0.20 {
                            continue;
                        }
                        let exc_rgb = [
                            (s.rgb[0] - fused.rgb[0]).max(0.0),
                            (s.rgb[1] - fused.rgb[1]).max(0.0),
                            (s.rgb[2] - fused.rgb[2]).max(0.0),
                        ];
                        let excess = luma709(exc_rgb);
                        if excess > pos_excess_max {
                            pos_excess_max = excess;
                        }
                        if excess > 0.025 {
                            let r = unit3([
                                2.0 * ndotv * s.normal[0] - s.view_dir[0],
                                2.0 * ndotv * s.normal[1] - s.view_dir[1],
                                2.0 * ndotv * s.normal[2] - s.view_dir[2],
                            ]);
                            let rw = s.weight * excess * excess;
                            refl_vec[0] += rw * r[0];
                            refl_vec[1] += rw * r[1];
                            refl_vec[2] += rw * r[2];
                            refl_weight += rw;
                        }
                    }
                }

                PassOut {
                    in_mesh: true,
                    rgb: [
                        fused.rgb[0].max(0.0) as f32,
                        fused.rgb[1].max(0.0) as f32,
                        fused.rgb[2].max(0.0) as f32,
                    ],
                    precision: fused.precision as f32,
                    residual: fused.residual_rms as f32,
                    obs_count: samples.len().min(u16::MAX as usize) as u16,
                    metric: clamp_metric_f32(g_acc),
                    luma_spread: pos_excess_max,
                    refl_vec,
                    refl_weight,
                }
            },
        )
        .collect();

    let mut total_mesh_texels = 0usize;
    let mut observed_texels = 0usize;
    let mut linear = vec![[0.0f32; 3]; npix];
    let mut precision = vec![0.0f32; npix];
    let mut residual = vec![0.0f32; npix];
    let mut observation_count = vec![0u16; npix];
    let mut anisotropy = vec![[0.0f32; 3]; npix];
    let mut known = vec![false; npix];
    let mut refl_sum = [0.0f64; 3];
    let mut refl_w_sum = 0.0f64;
    let mut active_spec_texels = Vec::new();

    for (idx, item) in baked_samples.iter().enumerate() {
        if item.in_mesh {
            total_mesh_texels += 1;
            if item.precision > 0.0 && item.obs_count > 0 {
                observed_texels += 1;
            }
        }
        if item.precision > 0.0 && item.obs_count > 0 {
            linear[idx] = item.rgb;
            precision[idx] = item.precision;
            residual[idx] = item.residual;
            observation_count[idx] = item.obs_count;
            anisotropy[idx] = item.metric;
            known[idx] = true;
            if allow_specular && item.luma_spread > 0.04 {
                active_spec_texels.push(idx);
            }
            if item.refl_weight > 0.0 {
                refl_sum[0] += item.refl_vec[0];
                refl_sum[1] += item.refl_vec[1];
                refl_sum[2] += item.refl_vec[2];
                refl_w_sum += item.refl_weight;
            }
        }
    }

    // Step 2b: Optional Rank-2 view-dependent Blinn-Phong specular residual decomposition.
    let mut specular_rgb_u8 = None;
    let mut specular_gain = 0.0f64;
    let mut specular_dir_world = [0.0f64; 3];
    let mut specular_exponent = 0.0f64;

    if allow_specular && refl_w_sum > 1e-8 && active_spec_texels.len() >= 16 {
        let s_norm = norm3(refl_sum);
        let r_bar = s_norm / refl_w_sum;
        if s_norm > 1e-9 && r_bar >= 0.30 {
            let init_dir = [
                refl_sum[0] / s_norm,
                refl_sum[1] / s_norm,
                refl_sum[2] / s_norm,
            ];
            let step = active_spec_texels.len().div_ceil(1024).max(1);
            let probe_samples: Vec<Vec<TexelSample>> = active_spec_texels
                .iter()
                .step_by(step)
                .take(1024)
                .map(|&idx| {
                    let ti = owner_tri[idx] as usize;
                    let mut buf = Vec::with_capacity(prepared.len());
                    sample_texel_observations(
                        triangles[ti],
                        owner_bary[idx].map(f64::from),
                        canon_tangents[ti],
                        uvs,
                        positions,
                        nrms,
                        &prepared,
                        tol,
                        true,
                        &mut buf,
                    );
                    buf
                })
                .filter(|v| v.len() >= 3)
                .collect();

            if let Some((opt_dir, opt_exp)) = fit_global_specular_lobe(&probe_samples, init_dir) {
                let rank2_out: Vec<Option<Rank2TexelOut>> = (0..npix)
                    .into_par_iter()
                    .map_init(
                        || Vec::<TexelSample>::with_capacity(prepared.len().min(32)),
                        |samples, idx| {
                            if !known[idx] {
                                return None;
                            }
                            let ti = owner_tri[idx];
                            if ti == u32::MAX {
                                return None;
                            }
                            let ti_u = ti as usize;
                            sample_texel_observations(
                                triangles[ti_u],
                                owner_bary[idx].map(f64::from),
                                canon_tangents[ti_u],
                                uvs,
                                positions,
                                nrms,
                                &prepared,
                                tol,
                                true,
                                samples,
                            );
                            if samples.len() < 2 {
                                return Some(Rank2TexelOut {
                                    base: linear[idx],
                                    spec: [0.0; 3],
                                    precision: precision[idx],
                                    residual: residual[idx],
                                    metric: anisotropy[idx],
                                });
                            }
                            let fit = fit_texel_rank2_nnls(samples, opt_dir, opt_exp);
                            Some(Rank2TexelOut {
                                base: [
                                    fit.base[0].max(0.0) as f32,
                                    fit.base[1].max(0.0) as f32,
                                    fit.base[2].max(0.0) as f32,
                                ],
                                spec: [
                                    fit.spec[0].max(0.0) as f32,
                                    fit.spec[1].max(0.0) as f32,
                                    fit.spec[2].max(0.0) as f32,
                                ],
                                precision: fit.precision as f32,
                                residual: fit.residual_rms as f32,
                                metric: clamp_metric_f32(fit.metric),
                            })
                        },
                    )
                    .collect();

                let mut peak_spec = 0.0f64;
                for item in rank2_out.iter().flatten() {
                    let s = item.spec;
                    let m = f64::from(s[0].max(s[1]).max(s[2]));
                    if m.is_finite() && m > peak_spec {
                        peak_spec = m;
                    }
                }

                if peak_spec >= 0.03 {
                    let gain = peak_spec.min(4.0);
                    let gain_f32 = gain as f32;
                    let inv_gain = (1.0 / gain) as f32;
                    let mut spec_norm = vec![[0.0f32; 3]; npix];
                    let mut clamp_buf = Vec::<TexelSample>::new();
                    for (idx, item) in rank2_out.into_iter().enumerate() {
                        if let Some(out) = item {
                            linear[idx] = out.base;
                            precision[idx] = out.precision;
                            anisotropy[idx] = out.metric;
                            let clamped = out.spec[0] > gain_f32
                                || out.spec[1] > gain_f32
                                || out.spec[2] > gain_f32;
                            residual[idx] = if clamped {
                                let ti_u = owner_tri[idx] as usize;
                                sample_texel_observations(
                                    triangles[ti_u],
                                    owner_bary[idx].map(f64::from),
                                    canon_tangents[ti_u],
                                    uvs,
                                    positions,
                                    nrms,
                                    &prepared,
                                    tol,
                                    true,
                                    &mut clamp_buf,
                                );
                                let sc = out.spec.map(|c| f64::from(c.min(gain_f32)));
                                let mut err2_sum = 0.0f64;
                                let mut w_sum = 0.0f64;
                                for s in &clamp_buf {
                                    let p = specular::blinn_phong_lobe(
                                        s.normal, s.view_dir, opt_dir, opt_exp,
                                    );
                                    let mut e2 = 0.0;
                                    for ch in 0..3 {
                                        let d = s.rgb[ch] - (f64::from(out.base[ch]) + sc[ch] * p);
                                        e2 += d * d;
                                    }
                                    err2_sum += s.weight * e2;
                                    w_sum += s.weight;
                                }
                                if w_sum > 1e-15 {
                                    (err2_sum / w_sum).max(0.0).sqrt() as f32
                                } else {
                                    out.residual
                                }
                            } else {
                                out.residual
                            };
                            spec_norm[idx] = [
                                (out.spec[0] * inv_gain).clamp(0.0, 1.0),
                                (out.spec[1] * inv_gain).clamp(0.0, 1.0),
                                (out.spec[2] * inv_gain).clamp(0.0, 1.0),
                            ];
                        }
                    }
                    // Gutter-extend specular map for mip-safe glTF texture reads; `trust_u8` stays 0 on holes.
                    if known.iter().any(|&k| !k) {
                        fill_holes_isotropic(&mut spec_norm, &known, aw, ah, pde_iters.min(16));
                    }
                    let mut spec_u8 = Vec::with_capacity(npix * 3);
                    for c in &spec_norm {
                        spec_u8.push(linear_to_srgb_u8(c[0]));
                        spec_u8.push(linear_to_srgb_u8(c[1]));
                        spec_u8.push(linear_to_srgb_u8(c[2]));
                    }
                    specular_rgb_u8 = Some(spec_u8);
                    specular_gain = gain;
                    specular_dir_world = opt_dir;
                    specular_exponent = opt_exp;
                }
            }
        }
    }

    // Step 3: Encode calibrated continuous epistemic trust (strictly 0 on unobserved texels).
    let trust_u8: Vec<u8> = (0..npix)
        .map(|idx| {
            compute_trust_u8(
                precision[idx],
                residual[idx],
                anisotropy[idx],
                observation_count[idx],
                sensor_sigma,
            )
        })
        .collect();

    let mut rgb_u8 = Vec::with_capacity(npix * 3);
    for (idx, c) in linear.iter().enumerate() {
        if known[idx] {
            rgb_u8.push(linear_to_srgb_u8(c[0]));
            rgb_u8.push(linear_to_srgb_u8(c[1]));
            rgb_u8.push(linear_to_srgb_u8(c[2]));
        } else {
            rgb_u8.extend_from_slice(&[0, 0, 0]);
        }
    }

    // Step 4: Optional preview-only hole fill into a separate buffer (raw buffers stay untouched).
    let (filled_linear_rgb, filled_rgb_u8) = match config.fill_holes {
        HoleFillMode::None => (None, None),
        HoleFillMode::Isotropic | HoleFillMode::Anisotropic => {
            let mut filled = linear.clone();
            if known.iter().any(|&k| k) && known.iter().any(|&k| !k) {
                match config.fill_holes {
                    HoleFillMode::Isotropic => {
                        fill_holes_isotropic(&mut filled, &known, aw, ah, pde_iters);
                    }
                    HoleFillMode::Anisotropic => {
                        fill_holes_anisotropic(&mut filled, &known, aw, ah, pde_iters);
                    }
                    HoleFillMode::None => {}
                }
            }
            let mut f_u8 = Vec::with_capacity(npix * 3);
            for c in &filled {
                f_u8.push(linear_to_srgb_u8(c[0]));
                f_u8.push(linear_to_srgb_u8(c[1]));
                f_u8.push(linear_to_srgb_u8(c[2]));
            }
            (Some(filled), Some(f_u8))
        }
    };

    let unobserved_texels = total_mesh_texels.saturating_sub(observed_texels);
    let observed_ratio = if total_mesh_texels > 0 {
        observed_texels as f64 / total_mesh_texels as f64
    } else {
        0.0
    };

    Ok(ProjectionResult {
        width: atlas_w,
        height: atlas_h,
        rgb_u8,
        linear_rgb: linear,
        filled_rgb_u8,
        filled_linear_rgb,
        precision,
        residual,
        observation_count,
        anisotropy,
        trust_u8,
        sheaf,
        specular_rgb_u8,
        specular_gain,
        specular_dir_world,
        specular_exponent,
        total_mesh_texels,
        observed_texels,
        unobserved_texels,
        observed_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    type QuadMesh = (Vec<[f64; 3]>, Vec<[f32; 2]>, Vec<[u32; 3]>);

    fn unit_quad_mesh(z: f64, half_w: f64, half_h: f64) -> QuadMesh {
        let positions = vec![
            [-half_w, -half_h, z],
            [half_w, -half_h, z],
            [half_w, half_h, z],
            [-half_w, half_h, z],
        ];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        (positions, uvs, triangles)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "synthetic planar quad renderer test fixture"
    )]
    fn render_pattern_frame(
        w: u32,
        h: u32,
        cam: WorldCameraKey,
        plane_z: f64,
        half_w: f64,
        half_h: f64,
        gain: [f64; 3],
        pattern: impl Fn(f64, f64) -> [f64; 3],
    ) -> FrameObservation {
        let aspect = f64::from(w) / f64::from(h);
        let kcam = cam.to_gauge_camera(aspect);
        let mut rgb = vec![0u8; (w as usize) * (h as usize) * 3];
        for py in 0..h {
            let v = (f64::from(py) + 0.5) / f64::from(h);
            for px in 0..w {
                let u = (f64::from(px) + 0.5) / f64::from(w);
                let p1 = unproject_with_camera(&kcam, u, v, 1.0, aspect);
                let dir = sub3(p1, kcam.eye);
                if dir[2].abs() < 1e-12 {
                    continue;
                }
                let t = (plane_z - kcam.eye[2]) / dir[2];
                if t <= 0.0 {
                    continue;
                }
                let hit_x = kcam.eye[0] + t * dir[0];
                let hit_y = kcam.eye[1] + t * dir[1];
                let qu = hit_x / (2.0 * half_w) + 0.5;
                let qv = hit_y / (2.0 * half_h) + 0.5;
                if (0.0..=1.0).contains(&qu) && (0.0..=1.0).contains(&qv) {
                    let c = pattern(qu, qv);
                    let o = ((py as usize) * (w as usize) + (px as usize)) * 3;
                    rgb[o] = linear_to_srgb_u8((c[0] * gain[0]) as f32);
                    rgb[o + 1] = linear_to_srgb_u8((c[1] * gain[1]) as f32);
                    rgb[o + 2] = linear_to_srgb_u8((c[2] * gain[2]) as f32);
                }
            }
        }
        FrameObservation {
            width: w,
            height: h,
            rgb_u8: rgb,
            camera: cam,
            object_pose: None,
            valid_mask: None,
            deformed_positions: None,
        }
    }

    #[test]
    fn camera_project_unproject_round_trip_is_exact() {
        let cams = [
            WorldCameraKey::default(),
            WorldCameraKey {
                x: 0.25,
                y: -0.15,
                z: 0.4,
                pan: 18.5,
                tilt: -11.2,
                roll: 7.3,
                fov: 55.0,
            },
            WorldCameraKey {
                x: -0.6,
                y: 0.3,
                z: -0.2,
                pan: -32.0,
                tilt: 24.0,
                roll: -15.0,
                fov: 24.0,
            },
        ];
        let aspects = [16.0 / 9.0, 1.0, 9.0 / 16.0];
        for cam in cams {
            for aspect in aspects {
                for &(u, v, ahead) in &[(0.5, 0.5, 1.37), (0.12, 0.87, 0.5), (0.91, 0.08, 4.2)] {
                    let p = cam.unproject_pixel(u, v, ahead, aspect);
                    let (u2, v2, a2) = cam.project_world(p, aspect).unwrap();
                    assert!((u - u2).abs() < 1e-11, "u mismatch {u} vs {u2}");
                    assert!((v - v2).abs() < 1e-11, "v mismatch {v} vs {v2}");
                    assert!((ahead - a2).abs() < 1e-11, "ahead mismatch {ahead} vs {a2}");
                }
            }
        }
    }

    #[test]
    fn single_view_projection_preserves_unobserved_zero_trust() {
        let (pos, uvs, tris) = unit_quad_mesh(0.0, 0.4, 0.35);
        // Only map quad into the left half of the UV atlas so right half is unobserved gutter.
        let half_uvs: Vec<[f32; 2]> = uvs.iter().map(|&[u, v]| [u * 0.5, v]).collect();
        let obs = render_pattern_frame(
            160,
            100,
            WorldCameraKey::default(),
            0.0,
            0.4,
            0.35,
            [1.0; 3],
            |u, v| [0.15 + 0.65 * u, 0.20 + 0.50 * v, 0.35],
        );
        let mesh = ProjectionMeshRef {
            positions: &pos,
            normals: None,
            uvs: &half_uvs,
            triangles: &tris,
        };
        let res =
            project_multiframe_uv(mesh, &[obs], 64, 64, &ProjectionConfig::default()).unwrap();
        assert!(res.filled_rgb_u8.is_none());
        assert!(res.observed_ratio > 0.99);

        // Interior of observed left half: nonzero trust, zero residual, accurate linear RGB.
        let idx_obs = 32 * 64 + 16;
        assert_eq!(res.observation_count[idx_obs], 1);
        assert!(res.precision[idx_obs] > 0.0);
        assert_eq!(res.residual[idx_obs], 0.0);
        assert!(res.trust_u8[idx_obs] > 100);
        let u_q = ((16.5f64 / 64.0) / 0.5).clamp(0.0, 1.0);
        let v_q = 32.5 / 64.0;
        let expect = [0.15 + 0.65 * u_q, 0.20 + 0.50 * v_q, 0.35];
        for ch in 0..3 {
            assert!(
                (f64::from(res.linear_rgb[idx_obs][ch]) - expect[ch]).abs() < 0.02,
                "ch {ch}: got {} expect {}",
                res.linear_rgb[idx_obs][ch],
                expect[ch]
            );
        }

        // Unobserved right half: strictly zero precision, trust, and raw RGB.
        for y in 0..64 {
            for x in 34..64 {
                let idx = y * 64 + x;
                assert_eq!(res.observation_count[idx], 0);
                assert_eq!(res.precision[idx], 0.0);
                assert_eq!(res.trust_u8[idx], 0);
                assert_eq!(res.rgb_u8[idx * 3..idx * 3 + 3], [0, 0, 0]);
            }
        }
    }

    #[test]
    fn self_occlusion_blocks_front_color_from_rear_surface() {
        // Front quad at z = 0.0 (UV [0, 0.45]), rear quad at z = 0.5 directly behind (UV [0.55, 1.0]).
        let positions = vec![
            [-0.4, -0.35, 0.0],
            [0.4, -0.35, 0.0],
            [0.4, 0.35, 0.0],
            [-0.4, 0.35, 0.0],
            [-0.25, -0.2, 0.5],
            [0.25, -0.2, 0.5],
            [0.25, 0.2, 0.5],
            [-0.25, 0.2, 0.5],
        ];
        let uvs = vec![
            [0.0, 0.0],
            [0.45, 0.0],
            [0.45, 1.0],
            [0.0, 1.0],
            [0.55, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.55, 1.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let obs = FrameObservation {
            width: 128,
            height: 80,
            rgb_u8: vec![240u8; 128 * 80 * 3],
            camera: WorldCameraKey::default(),
            object_pose: None,
            valid_mask: None,
            deformed_positions: None,
        };
        let mesh = ProjectionMeshRef {
            positions: &positions,
            normals: None,
            uvs: &uvs,
            triangles: &triangles,
        };
        let res =
            project_multiframe_uv(mesh, &[obs], 64, 32, &ProjectionConfig::default()).unwrap();
        // Front observed, rear completely occluded.
        let front_idx = 16 * 64 + 14;
        let rear_idx = 16 * 64 + 50;
        assert_eq!(res.observation_count[front_idx], 1);
        assert!(res.trust_u8[front_idx] > 100);
        assert_eq!(res.observation_count[rear_idx], 0);
        assert_eq!(res.precision[rear_idx], 0.0);
        assert_eq!(res.trust_u8[rear_idx], 0);
        assert_eq!(res.rgb_u8[rear_idx * 3..rear_idx * 3 + 3], [0, 0, 0]);
    }

    #[test]
    fn multiview_disagreement_preserves_huber_median_and_lowers_trust() {
        let (pos, uvs, tris) = unit_quad_mesh(0.0, 0.4, 0.35);
        let mesh = ProjectionMeshRef {
            positions: &pos,
            normals: None,
            uvs: &uvs,
            triangles: &tris,
        };
        let base_c = [0.25, 0.55, 0.35];
        let good = || {
            render_pattern_frame(
                96,
                64,
                WorldCameraKey::default(),
                0.0,
                0.4,
                0.35,
                [1.0; 3],
                |_, _| base_c,
            )
        };
        let outlier = render_pattern_frame(
            96,
            64,
            WorldCameraKey::default(),
            0.0,
            0.4,
            0.35,
            [1.0; 3],
            |_, _| [0.95, 0.05, 0.05],
        );
        let cfg = ProjectionConfig {
            fit_specular: false,
            ..Default::default()
        };
        let clean =
            project_multiframe_uv(mesh, &[good(), good(), good(), good()], 32, 32, &cfg).unwrap();
        let noisy =
            project_multiframe_uv(mesh, &[good(), good(), good(), outlier], 32, 32, &cfg).unwrap();
        let idx = 16 * 32 + 16;

        // Huber rejects the single outlier so fused color stays near base_c.
        for ch in 0..3 {
            assert!(
                (f64::from(noisy.linear_rgb[idx][ch]) - base_c[ch]).abs() < 0.04,
                "outlier leaked into ch {ch}: {} vs {}",
                noisy.linear_rgb[idx][ch],
                base_c[ch]
            );
        }
        // Raw-weight residual exposes the disagreement and lowers continuous trust.
        assert!(clean.residual[idx] < 1e-4);
        assert!(noisy.residual[idx] > 0.35);
        assert!(noisy.trust_u8[idx] * 4 < clean.trust_u8[idx]);
    }

    #[test]
    fn pullback_metric_reflects_exact_foreshortening_ratio() {
        // Square quad rotated 60° around Y axis: horizontal axis foreshortens by cos(60°) = 0.5,
        // so eigenvalue ratio lambda_min / lambda_max at the center equals cos²(60°) = 0.25.
        let angle = 60.0f64.to_radians();
        let (s, c) = angle.sin_cos();
        let hw = 0.3;
        let positions = vec![
            [-hw * c, -hw, -hw * s],
            [hw * c, -hw, hw * s],
            [hw * c, hw, hw * s],
            [-hw * c, hw, -hw * s],
        ];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        let obs = FrameObservation {
            width: 200,
            height: 200,
            rgb_u8: vec![128u8; 200 * 200 * 3],
            camera: WorldCameraKey::default(),
            object_pose: None,
            valid_mask: None,
            deformed_positions: None,
        };
        let mesh = ProjectionMeshRef {
            positions: &positions,
            normals: None,
            uvs: &uvs,
            triangles: &triangles,
        };
        let res =
            project_multiframe_uv(mesh, &[obs], 64, 64, &ProjectionConfig::default()).unwrap();
        let idx = 32 * 64 + 32;
        let (lmax, lmin) = sym2_eigenvalues(res.anisotropy[idx]);
        assert!(lmax > 0.0);
        let ratio = lmin / lmax;
        assert!(
            (ratio - 0.25).abs() < 0.015,
            "expected cos²(60°)=0.25 anisotropy ratio, got {ratio} (lmax={lmax}, lmin={lmin})"
        );
    }

    #[test]
    fn sheaf_harmonization_recovers_per_channel_gains_and_flags_cycle_holonomy() {
        let (pos, uvs, tris) = unit_quad_mesh(0.0, 0.4, 0.35);
        let mesh = ProjectionMeshRef {
            positions: &pos,
            normals: None,
            uvs: &uvs,
            triangles: &tris,
        };
        let pattern = |u: f64, v: f64| [0.22 + 0.25 * u, 0.20 + 0.22 * v, 0.25 + 0.18 * (1.0 - u)];
        let true_gains = [[1.0, 1.0, 1.0], [1.45, 1.20, 0.85], [0.72, 0.90, 1.30]];
        let obs: Vec<FrameObservation> = true_gains
            .iter()
            .enumerate()
            .map(|(i, &g)| {
                let cam = WorldCameraKey {
                    x: (i as f64 - 1.0) * 0.05,
                    ..Default::default()
                };
                render_pattern_frame(128, 80, cam, 0.0, 0.4, 0.35, g, pattern)
            })
            .collect();

        let cfg = ProjectionConfig {
            exposure_mode: ExposureMode::PerChannel,
            exposure_anchor: 0,
            fit_specular: false,
            ..Default::default()
        };
        let res = project_multiframe_uv(mesh, &obs, 48, 48, &cfg).unwrap();
        assert_eq!(res.sheaf.component_count, 1);
        assert_eq!(res.sheaf.edge_count, 3);
        assert!(
            res.sheaf.cocycle_rms < 0.01,
            "exact gain drift should have near-zero cocycle residual, got {}",
            res.sheaf.cocycle_rms
        );
        for (i, &tg) in true_gains.iter().enumerate() {
            for ch in 0..3 {
                assert!(
                    (res.sheaf.gains[i][ch] - tg[ch]).abs() < 0.03,
                    "frame {i} ch {ch}: got {} expect {}",
                    res.sheaf.gains[i][ch],
                    tg[ch]
                );
            }
        }
        let (_, mean_resid, _) = res.summary_stats();
        assert!(
            mean_resid < 0.015,
            "harmonized multi-view residual should collapse near zero, got {mean_resid}"
        );
        let field_stats = res.epistemic_field().stats();
        assert_eq!(field_stats.support_samples, res.total_mesh_texels);
        assert_eq!(field_stats.observed_samples, res.observed_texels);
        assert!(
            (field_stats.observed_ratio - res.observed_ratio).abs() < 1e-12,
            "epistemic_field observed_ratio={} != ProjectionResult observed_ratio={}",
            field_stats.observed_ratio,
            res.observed_ratio
        );
        assert_eq!(res.epistemic_field().summary_stats(), res.summary_stats());

        // Synthetic non-exact 1-cocycle on a 3-node loop: d_01 = 0, d_12 = 0, d_02 = ln(2) != 0.
        let overlaps = vec![
            vec![
                OverlapSample {
                    frame: 0,
                    rgb: [0.4; 3],
                    weight: 1.0,
                },
                OverlapSample {
                    frame: 1,
                    rgb: [0.4; 3],
                    weight: 1.0,
                },
            ],
            vec![
                OverlapSample {
                    frame: 1,
                    rgb: [0.4; 3],
                    weight: 1.0,
                },
                OverlapSample {
                    frame: 2,
                    rgb: [0.4; 3],
                    weight: 1.0,
                },
            ],
            vec![
                OverlapSample {
                    frame: 0,
                    rgb: [0.8; 3],
                    weight: 1.0,
                },
                OverlapSample {
                    frame: 2,
                    rgb: [0.4; 3],
                    weight: 1.0,
                },
            ],
        ];
        let frustrated = solve_sheaf_exposure(3, &overlaps, ExposureMode::Scalar, 0);
        // Exact projection error of cycle (0, 0, ln 2) onto coboundaries is ln(2)/3 per edge.
        let expect_rms = 2.0f64.ln() / 3.0;
        assert!(
            (frustrated.cocycle_rms - expect_rms).abs() < 1e-10,
            "got {} expect {expect_rms}",
            frustrated.cocycle_rms
        );
    }

    #[test]
    fn optional_hole_fill_obeys_maximum_principle_without_forging_raw_trust() {
        let (pos, uvs, tris) = unit_quad_mesh(0.0, 0.4, 0.35);
        let mesh = ProjectionMeshRef {
            positions: &pos,
            normals: None,
            uvs: &uvs,
            triangles: &tris,
        };
        let mut obs = render_pattern_frame(
            128,
            80,
            WorldCameraKey::default(),
            0.0,
            0.4,
            0.35,
            [1.0; 3],
            |u, _| {
                if u < 0.5 {
                    [0.2, 0.4, 0.6]
                } else {
                    [0.7, 0.3, 0.2]
                }
            },
        );
        // Punch a masked hole in the center of the observation.
        let mut mask = vec![255u8; 128 * 80];
        for y in 30..50 {
            for x in 54..74 {
                mask[y * 128 + x] = 0;
            }
        }
        obs.valid_mask = Some(mask);

        for mode in [HoleFillMode::Isotropic, HoleFillMode::Anisotropic] {
            let cfg = ProjectionConfig {
                fill_holes: mode,
                pde_iters: 24,
                ..Default::default()
            };
            let res = project_multiframe_uv(mesh, &[obs.clone()], 48, 48, &cfg).unwrap();
            let filled = res.filled_linear_rgb.as_ref().unwrap();
            let hole_idx = 24 * 48 + 24;
            assert_eq!(res.observation_count[hole_idx], 0);
            assert_eq!(res.trust_u8[hole_idx], 0);
            assert_eq!(res.linear_rgb[hole_idx], [0.0; 3]);
            // Maximum principle: filled values lie inside observed [0.19, 0.71] bounds.
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for (i, &c) in res.linear_rgb.iter().enumerate() {
                if res.observation_count[i] > 0 {
                    for ch in 0..3 {
                        lo[ch] = lo[ch].min(c[ch]);
                        hi[ch] = hi[ch].max(c[ch]);
                    }
                }
            }
            for &c in filled {
                for ch in 0..3 {
                    assert!(
                        c[ch] >= lo[ch] - 1e-4 && c[ch] <= hi[ch] + 1e-4,
                        "{mode:?} ch {ch} overshoot: {} not in [{}, {}]",
                        c[ch],
                        lo[ch],
                        hi[ch]
                    );
                }
            }
            assert!(filled[hole_idx][0] > 0.15);
        }
    }

    #[test]
    fn weighted_sh_probe_recovers_key_direction_and_ignores_zero_weight_outliers() {
        let key = unit3([0.35, -0.60, -0.72]);
        let mut samples = Vec::new();
        for iy in 0..12 {
            let theta = std::f64::consts::PI * (iy as f64 + 0.5) / 12.0;
            for ix in 0..24 {
                let phi = std::f64::consts::TAU * (ix as f64) / 24.0;
                let n = [
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                ];
                let e = (0.2 + 0.8 * dot3(n, key).max(0.0)) as f32;
                samples.push((n, [e, e * 0.9, e * 0.8], 2.0));
            }
        }
        // Zero-weight garbage must be completely ignored.
        samples.push(([-key[0], -key[1], -key[2]], [999.0, 0.0, 0.0], 0.0));
        let probe = estimate_sh_lighting_weighted(&samples);
        assert_eq!(probe.sample_count, 12 * 24);
        assert!(
            dot3(probe.key_to_light_dir, key) > 0.99,
            "recovered {:?} vs true {:?}",
            probe.key_to_light_dir,
            key
        );
    }

    #[test]
    fn near_plane_clipping_keeps_straddling_occluder_blocking_rear_quad() {
        let cam_key = WorldCameraKey::default();
        let cam = cam_key.to_gauge_camera(16.0 / 10.0);
        let ez = cam.eye[2];
        // A tall vertical plane tilted in Z that straddles the camera near plane (left edge behind
        // eye, right edge in front of eye) and crosses the center ray ahead of the rear quad.
        let positions = vec![
            [-0.5, -0.8, ez - 0.4],
            [0.5, -0.8, ez + 0.6],
            [0.5, 0.8, ez + 0.6],
            [-0.5, 0.8, ez - 0.4],
            // Rear quad at z = 0.0 (strictly behind ez + 0.6 since ez ≈ -1.37)
            [-0.12, -0.12, 0.0],
            [0.12, -0.12, 0.0],
            [0.12, 0.12, 0.0],
            [-0.12, 0.12, 0.0],
        ];
        let uvs = vec![
            [0.0, 0.0],
            [0.45, 0.0],
            [0.45, 1.0],
            [0.0, 1.0],
            [0.55, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.55, 1.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let obs = FrameObservation {
            width: 128,
            height: 80,
            rgb_u8: vec![220u8; 128 * 80 * 3],
            camera: cam_key,
            object_pose: None,
            valid_mask: None,
            deformed_positions: None,
        };
        let mesh = ProjectionMeshRef {
            positions: &positions,
            normals: None,
            uvs: &uvs,
            triangles: &triangles,
        };
        let res =
            project_multiframe_uv(mesh, &[obs], 64, 32, &ProjectionConfig::default()).unwrap();
        // Center of rear quad is directly behind the straddling occluder at z = ez + 0.1.
        let rear_center = 16 * 64 + 50;
        assert_eq!(
            res.observation_count[rear_center], 0,
            "straddling foreground occluder failed to block rear quad center"
        );
        assert_eq!(res.trust_u8[rear_center], 0);
    }

    #[test]
    fn sheaf_harmonizes_twenty_overlapping_frames_without_dropping_tail() {
        let n_frames = 20usize;
        let true_gains: Vec<f64> = (0..n_frames).map(|i| 0.65 + 0.04 * (i as f64)).collect();
        let anchor_gain = true_gains[0];
        let overlaps: Vec<Vec<OverlapSample>> = (0..24)
            .map(|k| {
                let base = 0.25 + 0.01 * (k as f64);
                (0..n_frames)
                    .map(|f| OverlapSample {
                        frame: f,
                        rgb: [base * true_gains[f]; 3],
                        weight: 1.0,
                    })
                    .collect()
            })
            .collect();
        let solved = solve_sheaf_exposure(n_frames, &overlaps, ExposureMode::Scalar, 0);
        assert_eq!(solved.component_count, 1);
        assert!(solved.cocycle_rms < 1e-10);
        for (f, &tg) in true_gains.iter().enumerate() {
            let expected = tg / anchor_gain;
            assert!(
                (solved.gains[f][0] - expected).abs() < 1e-6,
                "frame {f}: got {} expect {expected}",
                solved.gains[f][0]
            );
        }
    }

    #[test]
    fn sheaf_per_channel_falls_back_to_scalar_luma_for_saturated_channels() {
        // Pure red overlap (G=B=0) with 1.5x exposure change between frames 0 and 1.
        let overlaps = vec![
            vec![
                OverlapSample {
                    frame: 0,
                    rgb: [0.40, 0.0, 0.0],
                    weight: 1.0,
                },
                OverlapSample {
                    frame: 1,
                    rgb: [0.60, 0.0, 0.0],
                    weight: 1.0,
                },
            ];
            8
        ];
        let solved = solve_sheaf_exposure(2, &overlaps, ExposureMode::PerChannel, 0);
        // Red links frames 0-1 (1 edge), while G/B have no channel overlap (worst component count = 2),
        // triggering the neutral luminance fallback so all three channels receive gain 1.5.
        assert_eq!(solved.edge_count, 1);
        assert_eq!(solved.component_count, 2);
        for ch in 0..3 {
            assert!(
                (solved.gains[1][ch] - 1.5).abs() < 1e-5,
                "ch {ch}: expected neutral 1.5 gain fallback, got {:?}",
                solved.gains[1]
            );
        }
    }

    #[test]
    fn outlier_view_does_not_inflate_normalized_pullback_metric() {
        let (pos, uvs, tris) = unit_quad_mesh(0.0, 0.4, 0.35);
        let mesh = ProjectionMeshRef {
            positions: &pos,
            normals: None,
            uvs: &uvs,
            triangles: &tris,
        };
        let base_c = [0.3, 0.5, 0.4];
        let far_cam = WorldCameraKey {
            z: -0.6,
            ..Default::default()
        };
        let good =
            || render_pattern_frame(64, 64, far_cam, 0.0, 0.4, 0.35, [1.0; 3], |_, _| base_c);
        // A much higher-resolution close-up view that carries a wild outlier color.
        let close_outlier = render_pattern_frame(
            256,
            256,
            WorldCameraKey::default(),
            0.0,
            0.4,
            0.35,
            [1.0; 3],
            |_, _| [0.99, 0.01, 0.01],
        );
        let cfg = ProjectionConfig {
            fit_specular: false,
            ..Default::default()
        };
        let baseline =
            project_multiframe_uv(mesh, &[good(), good(), good()], 32, 32, &cfg).unwrap();
        let with_outlier =
            project_multiframe_uv(mesh, &[good(), good(), good(), close_outlier], 32, 32, &cfg)
                .unwrap();
        let idx = 16 * 32 + 16;
        let (_, lmin_base) = sym2_eigenvalues(baseline.anisotropy[idx]);
        let (_, lmin_out) = sym2_eigenvalues(with_outlier.anisotropy[idx]);
        let density_base = f64::from(lmin_base) / f64::from(baseline.precision[idx]);
        let density_out = f64::from(lmin_out) / f64::from(with_outlier.precision[idx]);
        // Without Huber weighting on `g_acc`, the 4x-higher-res outlier (16x metric) would spike
        // density_out by >10x; Huber downweighting keeps it strongly bounded.
        assert!(
            density_out < density_base * 4.0,
            "outlier inflated sampling density: base={density_base}, out={density_out}"
        );
    }

    #[test]
    fn weighted_sh_probe_is_weight_scale_invariant_and_so3_ridge_consistent() {
        let key = unit3([0.2, -0.7, -0.68]);
        let make_samples = |scale: f64| {
            let mut out = Vec::new();
            for iy in 0..8 {
                let theta = std::f64::consts::PI * (iy as f64 + 0.5) / 8.0;
                for ix in 0..16 {
                    let phi = std::f64::consts::TAU * (ix as f64) / 16.0;
                    let n = [
                        theta.sin() * phi.cos(),
                        theta.cos(),
                        theta.sin() * phi.sin(),
                    ];
                    let e = (0.15 + 0.75 * dot3(n, key).max(0.0)) as f32;
                    out.push((
                        n,
                        [e, e * 0.85, e * 0.7],
                        scale * (1.0 + 0.5 * (ix % 3) as f64),
                    ));
                }
            }
            out
        };
        let p_unit = estimate_sh_lighting_weighted(&make_samples(1.0));
        let p_tiny = estimate_sh_lighting_weighted(&make_samples(1e-6));
        let p_huge = estimate_sh_lighting_weighted(&make_samples(1e6));
        for ch in 0..3 {
            for k in 0..9 {
                assert!(
                    (p_unit.sh9_rgb[ch][k] - p_tiny.sh9_rgb[ch][k]).abs() < 1e-10,
                    "ch {ch} coeff {k} tiny mismatch: {} vs {}",
                    p_unit.sh9_rgb[ch][k],
                    p_tiny.sh9_rgb[ch][k]
                );
                assert!(
                    (p_unit.sh9_rgb[ch][k] - p_huge.sh9_rgb[ch][k]).abs() < 1e-10,
                    "ch {ch} coeff {k} huge mismatch: {} vs {}",
                    p_unit.sh9_rgb[ch][k],
                    p_huge.sh9_rgb[ch][k]
                );
            }
        }
        // Cyclic axis permutation (x, y, z) -> (y, z, x) is in SO(3) and mixes (3z^2-1) with (x^2-y^2).
        // With L2(S2)-norm-weighted ridge, predicted radiance is strictly SO(3)-equivariant.
        let rot_samples: Vec<_> = make_samples(1.0)
            .into_iter()
            .map(|(n, rgb, w)| ([n[1], n[2], n[0]], rgb, w))
            .collect();
        let p_rot = estimate_sh_lighting_weighted(&rot_samples);
        for &(n, _, _) in &make_samples(1.0) {
            let b0 = sh9_basis(n);
            let b1 = sh9_basis([n[1], n[2], n[0]]);
            for ch in 0..3 {
                let v0: f64 = (0..9).map(|k| b0[k] * p_unit.sh9_rgb[ch][k]).sum();
                let v1: f64 = (0..9).map(|k| b1[k] * p_rot.sh9_rgb[ch][k]).sum();
                assert!(
                    (v0 - v1).abs() < 1e-10,
                    "SO(3) equivariance violated for ch {ch}: {v0} vs {v1}"
                );
            }
        }
    }

    #[test]
    fn rejects_nan_config_and_out_of_bounds_triangles() {
        let (pos, uvs, tris) = unit_quad_mesh(0.0, 0.4, 0.35);
        let obs = FrameObservation {
            width: 16,
            height: 16,
            rgb_u8: vec![128u8; 16 * 16 * 3],
            camera: WorldCameraKey::default(),
            object_pose: None,
            valid_mask: None,
            deformed_positions: None,
        };
        let mesh = ProjectionMeshRef {
            positions: &pos,
            normals: None,
            uvs: &uvs,
            triangles: &tris,
        };
        let nan_cfg = ProjectionConfig {
            depth_tol_rel: f64::NAN,
            ..Default::default()
        };
        assert!(project_multiframe_uv(mesh, std::slice::from_ref(&obs), 8, 8, &nan_cfg).is_err());

        let bad_tris = vec![[0, 1, 9]];
        let bad_mesh = ProjectionMeshRef {
            positions: &pos,
            normals: None,
            uvs: &uvs,
            triangles: &bad_tris,
        };
        assert!(
            project_multiframe_uv(bad_mesh, &[obs], 8, 8, &ProjectionConfig::default()).is_err()
        );
    }

    #[test]
    fn frustum_clip_prevents_floor_wedge_phantom_occlusion_and_oob_aliasing() {
        let cam = WorldCameraKey::default().to_gauge_camera(1.0);
        let ez = cam.eye[2];
        // Exact repro: floor wedge straddling the near plane touching y=50 only at apex x=49.5.
        let verts = vec![
            [0.0, 0.0, ez + 1.0],
            [-0.5, 0.5, ez - 0.5],
            [0.5, 0.5, ez - 0.5],
        ];
        // Leading OOB triangle [0, 1, 3] must never alias newly appended clipped vertices.
        let tris = vec![[0, 1, 3], [0, 1, 2]];
        let zbuf = rasterize_zbuffer(&verts, &tris, &RigidFramePose::default(), &cam, 100, 100);
        assert!(
            zbuf[50 * 100].is_infinite(),
            "left edge (0,50) leaked z={}",
            zbuf[50 * 100]
        );
        assert!(
            zbuf[50 * 100 + 99].is_infinite(),
            "right edge (99,50) leaked z={}",
            zbuf[50 * 100 + 99]
        );
        assert!(
            zbuf[60 * 100 + 20].is_infinite(),
            "outside (20,60) leaked z={}",
            zbuf[60 * 100 + 20]
        );
        // Strictly inside lower center of the wedge must still be rasterized.
        assert!(
            zbuf[85 * 100 + 50].is_finite(),
            "wedge interior (50,85) missing"
        );
    }

    #[test]
    fn sheaf_circulant_closure_clipped_filtering_and_permutation_invariance() {
        // 20 frames where only frame 0 and frame 19 are unclipped must still connect directly.
        let mut row: Vec<OverlapSample> = (0..20)
            .map(|f| OverlapSample {
                frame: f,
                rgb: [0.99; 3],
                weight: 1.0,
            })
            .collect();
        row[0].rgb = [0.40; 3];
        row[19].rgb = [0.60; 3];
        let sparse = solve_sheaf_exposure(20, &[row], ExposureMode::Scalar, 0);
        assert_eq!(sparse.edge_count, 1);
        assert!((sparse.gains[19][0] - 1.5).abs() < 1e-6);

        // Permutation invariance of PerChannel fallback when red is clipped on overlap (1, 2).
        let ov_a = vec![
            vec![
                OverlapSample {
                    frame: 0,
                    rgb: [0.0, 0.0, 0.4],
                    weight: 1.0,
                },
                OverlapSample {
                    frame: 2,
                    rgb: [0.0, 0.0, 0.8],
                    weight: 1.0,
                },
            ],
            vec![
                OverlapSample {
                    frame: 1,
                    rgb: [0.98, 0.8, 0.0],
                    weight: 1.0,
                },
                OverlapSample {
                    frame: 2,
                    rgb: [0.98, 0.8, 0.0],
                    weight: 1.0,
                },
            ],
        ];
        let solved_a = solve_sheaf_exposure(3, &ov_a, ExposureMode::PerChannel, 0);
        for ch in 0..3 {
            assert!(
                (solved_a.gains[2][ch] - 2.0).abs() < 1e-6,
                "ch {ch}: expected 2.0 without magenta cast, got {:?}",
                solved_a.gains[2]
            );
        }
    }

    /// Sheaf gains of frames seen in `patches` with the given colours, when frame `order[k]` is
    /// listed at index `k`; returned by frame, not by listing.
    fn sheaf_gains_listed(
        colours: &[[f64; 3]],
        patches: &[&[usize]],
        order: &[usize],
        mode: ExposureMode,
    ) -> Vec<[f64; 3]> {
        let overlaps: Vec<Vec<OverlapSample>> = patches
            .iter()
            .map(|patch| {
                patch
                    .iter()
                    .map(|&frame| OverlapSample {
                        frame: order.iter().position(|&f| f == frame).unwrap(),
                        rgb: colours[frame],
                        weight: 1.0,
                    })
                    .collect()
            })
            .collect();
        let gains = solve_sheaf_exposure(colours.len(), &overlaps, mode, 0).gains;
        let mut by_frame = vec![[0.0; 3]; colours.len()];
        for (k, &frame) in order.iter().enumerate() {
            by_frame[frame] = gains[k];
        }
        by_frame
    }

    #[test]
    fn sheaf_gains_of_frames_cut_off_from_the_anchor_do_not_depend_on_frame_order() {
        // Frames 0 and 1 overlap; frames 2, 3 and 4 overlap each other but not the anchor.
        let colours = [0.30, 0.45, 0.20, 0.40, 0.70].map(|b| [b; 3]);
        let patches: [&[usize]; 2] = [&[0, 1], &[2, 3, 4]];
        let solve = |order: &[usize], mode| sheaf_gains_listed(&colours, &patches, order, mode);
        for mode in [ExposureMode::Scalar, ExposureMode::PerChannel] {
            let listed = solve(&[0, 1, 2, 3, 4], mode);
            for order in [[0, 1, 4, 3, 2], [0, 3, 1, 2, 4], [0, 4, 2, 1, 3]] {
                let reordered = solve(&order, mode);
                for frame in 0..5 {
                    for ch in 0..3 {
                        assert!(
                            (listed[frame][ch] - reordered[frame][ch]).abs() < 1e-9,
                            "{mode:?} frame {frame}: {:?} listed as {order:?} vs {:?}",
                            reordered[frame],
                            listed[frame]
                        );
                    }
                }
            }
            // Ratios inside the cut-off group still follow the overlaps.
            assert!(
                (listed[4][0] / listed[2][0] - 3.5).abs() < 1e-6,
                "{listed:?}"
            );
            assert!((listed[1][0] - 1.5).abs() < 1e-6, "{listed:?}");
        }
    }

    #[test]
    fn sheaf_per_channel_gains_of_a_cut_off_group_keep_its_grey_neutral() {
        // Frames 2, 3 and 4 see one grey-yellow texel at exposures 2 : 4 : 1 on every channel,
        // and nothing the anchor sees. Frame 4's blue is too dark to compare; its luma is not.
        let colours = [
            [0.30; 3],
            [0.45; 3],
            [0.20, 0.20, 0.02],
            [0.40, 0.40, 0.04],
            [0.10, 0.10, 0.01],
        ];
        let patches: [&[usize]; 2] = [&[0, 1], &[2, 3, 4]];
        let mut first: Option<Vec<[f64; 3]>> = None;
        for order in [
            [0, 1, 2, 3, 4],
            [0, 1, 4, 3, 2],
            [0, 3, 1, 2, 4],
            [0, 4, 2, 1, 3],
        ] {
            let gains = sheaf_gains_listed(&colours, &patches, &order, ExposureMode::PerChannel);
            for (frame, &[r, g, b]) in gains.iter().enumerate().skip(2) {
                assert!(
                    (g / r - 1.0).abs() < 1e-6 && (b / r - 1.0).abs() < 1e-6,
                    "frame {frame} listed as {order:?} is cast: {:?}",
                    [r, g, b]
                );
            }
            assert!(
                (gains[3][0] / gains[2][0] - 2.0).abs() < 1e-6
                    && (gains[2][0] / gains[4][0] - 2.0).abs() < 1e-6,
                "{gains:?}"
            );
            let first = first.get_or_insert_with(|| gains.clone());
            for frame in 0..5 {
                for ch in 0..3 {
                    assert!(
                        (gains[frame][ch] - first[frame][ch]).abs() < 1e-9,
                        "frame {frame} listed as {order:?}: {:?} vs {:?}",
                        gains[frame],
                        first[frame]
                    );
                }
            }
        }
    }

    #[test]
    fn ultra_dense_metric_preserves_psd_ratio_and_high_trust() {
        let clamped = clamp_metric_f32([1e40, 2e39, 1e40]);
        let (lmax, lmin) = sym2_eigenvalues(clamped);
        assert!(lmax.is_finite() && lmin.is_finite() && lmax > 0.0);
        let ratio = f64::from(lmin) / f64::from(lmax);
        // True eigenvalues of [1, 0.2; 0.2, 1] are 1.2 and 0.8 -> ratio 2/3.
        assert!((ratio - (2.0 / 3.0)).abs() < 1e-5, "ratio={ratio}");
        // Even raw f32 metric whose trace exceeds f32::MAX must yield high trust, not 1.
        let t = compute_trust_u8(10.0, 0.0, [3e38, 1e38, 3e38], 4, 0.02);
        assert!(
            t > 240,
            "expected high trust on ultra-dense metric, got {t}"
        );
    }

    #[test]
    fn weighted_median_is_antisymmetric_and_huber_weights_match_precision() {
        let mut pos: [(f64, f64); 3] = [(1.0, 1.4), (0.0, 0.1), (0.0, 1.3)];
        let mut neg: [(f64, f64); 3] = [(-1.0, 1.4), (0.0, 0.1), (0.0, 1.3)];
        let tw: f64 = pos.iter().map(|s| s.1).sum();
        pos.sort_by(|a, b| a.0.total_cmp(&b.0));
        neg.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mp = math::weighted_median_sorted(&pos, tw);
        let mn = math::weighted_median_sorted(&neg, tw);
        assert!((mp + mn).abs() < 1e-12, "mp={mp}, mn={mn}");

        // Tiny weights where IRLS pass drops den <= 1e-15 must still keep sum(eff_w) == precision.
        let samples = [
            ([0.5; 3], 5.95e-16),
            ([0.5; 3], 5.95e-16),
            ([0.9; 3], 5.95e-16),
            ([0.9; 3], 5.95e-16),
        ];
        let mut eff_w = Vec::new();
        let fused = fuse_multiview_huber(&samples, &mut eff_w);
        let sum_w: f64 = eff_w.iter().sum();
        assert!((sum_w - fused.precision).abs() <= 1e-30);
    }

    #[test]
    fn ewa_pullback_suppresses_minification_aliasing_without_occluder_bleed() {
        // High-resolution 256x256 frame projecting a vertical 1-px black/white stripe pattern onto
        // a 32x32 atlas (~5x minification per atlas texel), with a bright red closer card occluding
        // the left half so depth-gated EWA must not bleed red across the silhouette.
        let positions = vec![
            // Back textured quad at z = 2.0 (uv in [0, 1] x [0, 1])
            [-0.8, -0.8, 2.0],
            [0.8, -0.8, 2.0],
            [0.8, 0.8, 2.0],
            [-0.8, 0.8, 2.0],
            // Front occluder quad at z = 1.0 covering x <= 0.0 (mapped off to tiny corner UV)
            [-0.8, -0.8, 1.0],
            [0.0, -0.8, 1.0],
            [0.0, 0.8, 1.0],
            [-0.8, 0.8, 1.0],
        ];
        let uvs = vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.01, 0.0],
            [0.01, 0.01],
            [0.0, 0.01],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let (ow, oh) = (256usize, 256usize);
        let mut rgb = vec![0u8; ow * oh * 3];
        for y in 0..oh {
            for x in 0..ow {
                let i = (y * ow + x) * 3;
                if x < ow / 2 {
                    // Occluder region: saturated red.
                    rgb[i] = 255;
                    rgb[i + 1] = 0;
                    rgb[i + 2] = 0;
                } else {
                    // Alternating 1-px vertical white/black stripes (linear mean = 0.5).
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
            valid_mask: None,
            camera: WorldCameraKey {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                pan: 0.0,
                tilt: 0.0,
                roll: 0.0,
                fov: 50.0,
            },
            object_pose: None,
            deformed_positions: None,
        };
        let mesh = ProjectionMeshRef {
            positions: &positions,
            normals: None,
            uvs: &uvs,
            triangles: &triangles,
        };
        let res = project_multiframe_uv(mesh, &[obs], 32, 32, &ProjectionConfig::default())
            .expect("projection succeeds");
        let mut vals: Vec<f64> = Vec::new();
        for ty in 6..26usize {
            for tx in 16..28usize {
                let idx = ty * 32 + tx;
                if res.precision[idx] > 0.0 {
                    let [r, g, b] = res.linear_rgb[idx].map(f64::from);
                    // Depth-discontinuity gate keeps neutral grey stripes free of red bleed even
                    // right next to the occluder edge (`tx = 16`).
                    assert!(
                        (r - g).abs() < 0.05 && (g - b).abs() < 0.05,
                        "red occluder bled into ({tx},{ty}): rgb=({r:.3},{g:.3},{b:.3})"
                    );
                    if tx >= 18 {
                        vals.push(r);
                    }
                }
            }
        }
        assert!(vals.len() >= 100, "expected >=100 observed interior texels");
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64;
        // Raw point-sampled 0/1 stripes have variance ~0.25; EWA integrates near 0.5 with tiny variance.
        assert!(
            (mean - 0.5).abs() < 0.08,
            "expected EWA linear mean near 0.5, got {mean:.4}"
        );
        assert!(
            var < 0.02,
            "expected EWA to strongly suppress stripe moire variance (<0.02), got {var:.5}"
        );
    }

    #[test]
    fn ewa_bilinear_corner_zbuf_gate_blocks_half_pixel_occluder_bleed() {
        // Place a saturated red foreground occluder whose silhouette edge sits at a non-grid
        // horizontal offset so EWA taps at moderate (~2x) minification straddle the depth boundary
        // across fractional bilinear corners. Verify zero red bleed and that explicit zero depth
        // tolerances still accept valid interior texels via the ULP precision floor.
        let positions = vec![
            [-0.8, -0.8, 2.0],
            [0.8, -0.8, 2.0],
            [0.8, 0.8, 2.0],
            [-0.8, 0.8, 2.0],
            [-0.8, -0.8, 1.0],
            [0.004, -0.8, 1.0],
            [0.004, 0.8, 1.0],
            [-0.8, 0.8, 1.0],
        ];
        let uvs = vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.01, 0.0],
            [0.01, 0.01],
            [0.0, 0.01],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let cam = WorldCameraKey {
            fov: 50.0,
            ..Default::default()
        };
        let (ow, oh) = (128usize, 128usize);
        let gauge_cam = cam.to_gauge_camera(1.0);
        let (occ_u, _, _) = project_with_camera(&gauge_cam, [0.004, 0.0, 1.0], 1.0).unwrap();
        let edge_px = occ_u * ow as f64;
        let mut rgb = vec![0u8; ow * oh * 3];
        for y in 0..oh {
            for x in 0..ow {
                let i = (y * ow + x) * 3;
                if (x as f64 + 0.5) <= edge_px {
                    rgb[i] = 255;
                    rgb[i + 1] = 0;
                    rgb[i + 2] = 0;
                } else {
                    rgb[i] = 180;
                    rgb[i + 1] = 180;
                    rgb[i + 2] = 180;
                }
            }
        }
        let obs = FrameObservation {
            width: ow as u32,
            height: oh as u32,
            rgb_u8: rgb,
            valid_mask: None,
            camera: cam,
            object_pose: None,
            deformed_positions: None,
        };
        let mesh = ProjectionMeshRef {
            positions: &positions,
            normals: None,
            uvs: &uvs,
            triangles: &triangles,
        };
        let cfg = ProjectionConfig {
            depth_tol_rel: 0.0,
            depth_tol_abs: 0.0,
            ..Default::default()
        };
        let res = project_multiframe_uv(mesh, &[obs], 48, 48, &cfg).expect("projection succeeds");
        let mut observed = 0usize;
        for ty in 8..40usize {
            for tx in 20..42usize {
                let idx = ty * 48 + tx;
                if res.precision[idx] > 0.0 {
                    observed += 1;
                    let [r, g, b] = res.linear_rgb[idx];
                    assert!(
                        (r - g).abs() <= 1e-6 && (g - b).abs() <= 1e-6,
                        "bilinear corner bled occluder red at ({tx},{ty}): rgb=({r:.6},{g:.6},{b:.6})"
                    );
                }
            }
        }
        assert!(
            observed >= 120,
            "expected valid interior texels with zero depth tolerance, got {observed}"
        );
    }
}
