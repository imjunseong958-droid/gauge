//! Analytical Radiative Transfer (RTE) Volumetric EXR Facade over Sparse $8^3$ Volumes.
//!
//! Delegates all CPU Amanatides–Woo 3D DDA raymarching, Henyey–Greenstein scattering, and
//! Planck/Kelvin blackbody emission to the single-source-of-truth [`gauge_raster::volume`]
//! engine (and GPU offload to [`crate::backend::AovRenderBackend`] / `gauge-gpu/src/volume.wgsl`),
//! adding 3D Volumetric RC-DSA multiple scattering (`gauge_sim::accel::solve_volumetric_rc_dsa_clumped`)
//! and 7-channel linear Academy ACEScg [`ExrImage`] packing (`R, G, B, A, depth.Z, density, emission`).

use gauge_color::Gamut;
use gauge_geom::vdb::SparseVolume;
use gauge_interchange::exr::ExrImage;
use gauge_raster::volume::{
    blackbody_emission, raymarch_sparse_volume_cpu, DenseFluenceView, VolumeRaymarchParams,
    VolumeShadeMode,
};
use serde::{Deserialize, Serialize};

pub use gauge_raster::volume::henyey_greenstein;

fn default_cam_pos() -> [f32; 3] {
    [0.0, 1.2, 3.2]
}
fn default_cam_target() -> [f32; 3] {
    [0.0, 0.9, 0.0]
}
fn default_cam_up() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}
fn default_fov_deg() -> f32 {
    45.0
}
fn default_width() -> u32 {
    320
}
fn default_height() -> u32 {
    320
}
fn default_light_dir() -> [f32; 3] {
    [0.6, 0.8, 0.45]
}
fn default_light_color() -> [f32; 3] {
    [4.5, 4.3, 4.0]
}
fn default_ambient_color() -> [f32; 3] {
    [0.18, 0.22, 0.28]
}
fn default_smoke_albedo() -> [f32; 3] {
    [0.72, 0.74, 0.78]
}
fn default_sigma_t() -> f32 {
    3.5
}
fn default_phase_g() -> f32 {
    0.35
}
fn default_emission_scale() -> f32 {
    1.8
}
fn default_ignition_kelvin() -> f32 {
    850.0
}
fn default_step_ratio() -> f32 {
    0.6
}
fn default_shadow_steps() -> usize {
    16
}
fn default_ms_grid_dim() -> usize {
    16
}
fn default_ms_max_sweeps() -> usize {
    10
}

/// Pinhole camera and optical scattering settings for volumetric raymarching.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct VolumeRenderConfig {
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    #[serde(default = "default_cam_pos")]
    pub camera_pos: [f32; 3],
    #[serde(default = "default_cam_target")]
    pub camera_target: [f32; 3],
    #[serde(default = "default_cam_up")]
    pub camera_up: [f32; 3],
    #[serde(default = "default_fov_deg")]
    pub fov_deg: f32,
    /// Direction *toward* the key light (normalized internally).
    #[serde(default = "default_light_dir")]
    pub light_dir: [f32; 3],
    /// Linear ACEScg key light radiance.
    #[serde(default = "default_light_color")]
    pub light_color_acescg: [f32; 3],
    /// Linear ACEScg isotropic sky ambient fill.
    #[serde(default = "default_ambient_color")]
    pub ambient_color_acescg: [f32; 3],
    /// Single-scattering smoke albedo $\omega_0 \in [0, 1]^3$ in ACEScg.
    #[serde(default = "default_smoke_albedo")]
    pub smoke_albedo: [f32; 3],
    /// Extinction cross-section $\sigma_t = \sigma_a + \sigma_s$ ($\text{m}^{-1}$ per unit density).
    #[serde(default = "default_sigma_t")]
    pub extinction: f32,
    /// Henyey–Greenstein phase asymmetry $g \in (-0.95, 0.95)$.
    #[serde(default = "default_phase_g")]
    pub phase_g: f32,
    /// Blackbody fire emission intensity multiplier.
    #[serde(default = "default_emission_scale")]
    pub emission_scale: f32,
    /// Minimum Kelvin threshold where incandescent blackbody emission begins.
    #[serde(default = "default_ignition_kelvin")]
    pub emission_threshold_kelvin: f32,
    /// Micro-step size as a fraction of `voxel_size` (e.g. `0.5..=1.0`).
    #[serde(default = "default_step_ratio")]
    pub step_ratio: f32,
    /// Shadow march samples toward the key light per lit micro-step.
    #[serde(default = "default_shadow_steps")]
    pub shadow_steps: usize,
    /// Enable 3D Volumetric Radiance Cascades + GEODE 0006 DSA multiple scattering and fire-to-smoke
    /// illumination (replaces flat unshadowed ambient fill).
    #[serde(default)]
    pub multi_scatter: bool,
    /// Maximum axis dimension of the 3D Volumetric RC-DSA grid (rounded to multiples of 4).
    #[serde(default = "default_ms_grid_dim")]
    pub multi_scatter_grid_dim: usize,
    /// Maximum outer RC-DSA sweeps for volumetric multiple scattering.
    #[serde(default = "default_ms_max_sweeps")]
    pub multi_scatter_max_sweeps: usize,
}

impl Default for VolumeRenderConfig {
    fn default() -> Self {
        Self {
            width: default_width(),
            height: default_height(),
            camera_pos: default_cam_pos(),
            camera_target: default_cam_target(),
            camera_up: default_cam_up(),
            fov_deg: default_fov_deg(),
            light_dir: default_light_dir(),
            light_color_acescg: default_light_color(),
            ambient_color_acescg: default_ambient_color(),
            smoke_albedo: default_smoke_albedo(),
            extinction: default_sigma_t(),
            phase_g: default_phase_g(),
            emission_scale: default_emission_scale(),
            emission_threshold_kelvin: default_ignition_kelvin(),
            step_ratio: default_step_ratio(),
            shadow_steps: default_shadow_steps(),
            multi_scatter: false,
            multi_scatter_grid_dim: default_ms_grid_dim(),
            multi_scatter_max_sweeps: default_ms_max_sweeps(),
        }
    }
}

/// Summary statistics of a rendered volumetric ACEScg plate.
#[derive(Clone, Debug, Serialize)]
pub struct VolumeRenderStats {
    pub width: u32,
    pub height: u32,
    pub occupied_pixels: usize,
    pub max_alpha: f32,
    pub max_emission: f32,
    pub peak_radiance_acescg: [f32; 3],
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if len > 1e-12 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Physically plausible Kelvin blackbody emission spectrum in linear Academy ACEScg (`AP1`).
#[inline]
pub fn blackbody_emission_acescg(kelvin: f32, threshold_kelvin: f32, scale: f32) -> [f32; 3] {
    blackbody_emission(kelvin, threshold_kelvin, scale, true)
}

/// Build unified [`VolumeRaymarchParams`] in `VolumeShadeMode::AcesCgExr` from a Y-up pinhole
/// [`VolumeRenderConfig`], shared identically by CPU (`gauge-raster`) and GPU (`gauge-gpu`).
pub fn build_volume_raymarch_params(
    density: &SparseVolume,
    cfg: &VolumeRenderConfig,
) -> VolumeRaymarchParams {
    let w = cfg.width.max(1);
    let h = cfg.height.max(1);
    let forward = norm3([
        cfg.camera_target[0] - cfg.camera_pos[0],
        cfg.camera_target[1] - cfg.camera_pos[1],
        cfg.camera_target[2] - cfg.camera_pos[2],
    ]);
    let right = norm3(cross3(forward, cfg.camera_up));
    let up = cross3(right, forward);
    let down = [-up[0], -up[1], -up[2]];
    let half_h = (cfg.fov_deg.clamp(5.0, 140.0).to_radians() * 0.5).tan();
    let focal = (0.5 * h as f32) / half_h.max(1e-6);

    VolumeRaymarchParams {
        width: w,
        height: h,
        cam_right: right,
        cam_down: down,
        cam_forward: forward,
        cam_center: [0.5 * w as f32, 0.5 * h as f32],
        cam_focal: focal,
        cam_height: h as f32,
        near_times_height: 0.0,
        eye_vol: cfg.camera_pos,
        world_to_vol: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        light_dir_vol: norm3(cfg.light_dir),
        key_color: cfg.light_color_acescg,
        ambient: cfg.ambient_color_acescg,
        albedo: cfg.smoke_albedo,
        flat_id: [0.0; 3],
        shade_mode: VolumeShadeMode::AcesCgExr,
        micro_step: (density.voxel_size * cfg.step_ratio.clamp(0.2, 2.0)).max(1e-4),
        extinction: cfg.extinction,
        phase_g: cfg.phase_g.clamp(-0.95, 0.95),
        shadow_steps: cfg.shadow_steps as u32,
        blackbody_t0: cfg.emission_threshold_kelvin,
        blackbody_scale: cfg.emission_scale,
    }
}

/// Solve optional 3D Volumetric Radiance Cascades + GEODE 0006 DSA multi-scattering fluence for `cfg`.
pub fn solve_volume_multi_scatter(
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    clumping_fn: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
    cfg: &VolumeRenderConfig,
    gpu_solver: Option<&dyn gauge_sim::accel::VolumetricLightSolver>,
) -> Option<gauge_sim::accel::VolumetricRcDsaResult> {
    solve_volume_multi_scatter_with_accel(density, temperature, clumping_fn, cfg, None, gpu_solver)
}

/// Solve optional 3D Volumetric Radiance Cascades + GEODE 0006 DSA multi-scattering fluence with
/// an explicit [`gauge_sim::accel::PhysicsAccelerator`] override (honoring `geode="off"`).
pub fn solve_volume_multi_scatter_with_accel(
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    clumping_fn: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
    cfg: &VolumeRenderConfig,
    accel: Option<&std::sync::Arc<dyn gauge_sim::accel::PhysicsAccelerator>>,
    gpu_solver: Option<&dyn gauge_sim::accel::VolumetricLightSolver>,
) -> Option<gauge_sim::accel::VolumetricRcDsaResult> {
    if !cfg.multi_scatter {
        return None;
    }
    let dsa_cfg = gauge_sim::accel::VolumetricRcDsaConfig {
        extinction: cfg.extinction,
        smoke_albedo: cfg.smoke_albedo,
        phase_g: cfg.phase_g,
        light_dir: norm3(cfg.light_dir),
        light_radiance: cfg.light_color_acescg,
        sky_ambient: cfg.ambient_color_acescg,
        ground_ambient: [
            cfg.ambient_color_acescg[0] * 0.35,
            cfg.ambient_color_acescg[1] * 0.35,
            cfg.ambient_color_acescg[2] * 0.35,
        ],
        max_grid_dim: cfg.multi_scatter_grid_dim,
        max_sweeps: cfg.multi_scatter_max_sweeps.clamp(2, 24),
        ..gauge_sim::accel::VolumetricRcDsaConfig::default()
    };
    let emit_cb = temperature.map(|tg| {
        let thresh = cfg.emission_threshold_kelvin;
        let scale = cfg.emission_scale;
        move |wp: [f32; 3]| blackbody_emission_acescg(tg.sample_world(wp), thresh, scale)
    });
    Some(gauge_sim::accel::solve_volumetric_rc_dsa_clumped(
        density,
        emit_cb
            .as_ref()
            .map(|cb| cb as &(dyn Fn([f32; 3]) -> [f32; 3] + Sync)),
        clumping_fn,
        None,
        &dsa_cfg,
        accel,
        gpu_solver,
    ))
}

/// Pack tightly-interleaved `(rgba_4f32, aov_4f32)` buffers into a 7-channel linear Academy ACEScg
/// [`ExrImage`] (`R, G, B, A, depth.Z, density, emission`) and summary [`VolumeRenderStats`].
pub fn pack_volume_exr_from_buffers(
    w: u32,
    h: u32,
    rgba: &[f32],
    aov: &[f32],
) -> (ExrImage, VolumeRenderStats) {
    let npix = (w as usize).saturating_mul(h as usize);
    let mut r_ch = Vec::with_capacity(npix);
    let mut g_ch = Vec::with_capacity(npix);
    let mut b_ch = Vec::with_capacity(npix);
    let mut a_ch = Vec::with_capacity(npix);
    let mut z_ch = Vec::with_capacity(npix);
    let mut d_ch = Vec::with_capacity(npix);
    let mut e_ch = Vec::with_capacity(npix);
    let mut occupied_pixels = 0usize;
    let mut max_alpha = 0.0f32;
    let mut max_emission = 0.0f32;
    let mut peak_radiance = [0.0f32; 3];

    for i in 0..npix {
        let (r, g, b, a) = (
            rgba[4 * i],
            rgba[4 * i + 1],
            rgba[4 * i + 2],
            rgba[4 * i + 3],
        );
        let (z, d, e) = (aov[4 * i], aov[4 * i + 1], aov[4 * i + 2]);
        r_ch.push(r);
        g_ch.push(g);
        b_ch.push(b);
        a_ch.push(a);
        z_ch.push(z);
        d_ch.push(d);
        e_ch.push(e);
        if a > 1e-3 || e > 1e-4 {
            occupied_pixels += 1;
        }
        max_alpha = max_alpha.max(a);
        max_emission = max_emission.max(e);
        peak_radiance[0] = peak_radiance[0].max(r);
        peak_radiance[1] = peak_radiance[1].max(g);
        peak_radiance[2] = peak_radiance[2].max(b);
    }

    let mut img = ExrImage::new(w, h, Some(Gamut::AcesCg));
    let _ = img.insert_channel("R", r_ch);
    let _ = img.insert_channel("G", g_ch);
    let _ = img.insert_channel("B", b_ch);
    let _ = img.insert_channel("A", a_ch);
    let _ = img.insert_channel("depth.Z", z_ch);
    let _ = img.insert_channel("density", d_ch);
    let _ = img.insert_channel("emission", e_ch);
    let stats = VolumeRenderStats {
        width: w,
        height: h,
        occupied_pixels,
        max_alpha,
        max_emission,
        peak_radiance_acescg: peak_radiance,
    };
    (img, stats)
}

/// Render sparse $8^3$ `density` and optional `temperature` volumes into a linear Academy ACEScg
/// 7-channel 32-bit float [`ExrImage`] (`R, G, B, A, depth.Z, density, emission`).
pub fn render_sparse_volume_exr(
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    cfg: &VolumeRenderConfig,
) -> (ExrImage, VolumeRenderStats) {
    render_sparse_volume_exr_with_clumping(density, temperature, None, cfg)
}

/// Render sparse $8^3$ `density` and optional `temperature` volumes with optional Track 19
/// non-exponential optical clumping field $\beta(\mathbf{x}) \in [0, 2]$ into a linear ACEScg EXR.
pub fn render_sparse_volume_exr_with_clumping(
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    clumping_fn: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
    cfg: &VolumeRenderConfig,
) -> (ExrImage, VolumeRenderStats) {
    render_sparse_volume_exr_with_clumping_and_accel(density, temperature, clumping_fn, cfg, None)
}

/// Render sparse $8^3$ volumes with optional clumping and explicit [`gauge_sim::accel::PhysicsAccelerator`].
pub fn render_sparse_volume_exr_with_clumping_and_accel(
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    clumping_fn: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
    cfg: &VolumeRenderConfig,
    accel: Option<&std::sync::Arc<dyn gauge_sim::accel::PhysicsAccelerator>>,
) -> (ExrImage, VolumeRenderStats) {
    if clumping_fn.is_none()
        && !(cfg.multi_scatter && accel.is_some())
        && let Some(rendered) = crate::backend::aov_render_backend()
            .and_then(|backend| backend.render_sparse_volume_exr(density, temperature, cfg))
    {
        return rendered;
    }
    render_sparse_volume_exr_cpu_with_clumping_and_accel(
        density,
        temperature,
        clumping_fn,
        cfg,
        accel,
    )
}

/// Deterministic Rayon-parallel CPU Amanatides–Woo 3D DDA volumetric raymarcher delegating to
/// [`gauge_raster::volume::raymarch_sparse_volume_cpu`].
pub fn render_sparse_volume_exr_cpu(
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    cfg: &VolumeRenderConfig,
) -> (ExrImage, VolumeRenderStats) {
    render_sparse_volume_exr_cpu_with_clumping(density, temperature, None, cfg)
}

/// CPU Amanatides–Woo 3D DDA volumetric raymarcher with optional Track 19 optical clumping field.
pub fn render_sparse_volume_exr_cpu_with_clumping(
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    clumping_fn: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
    cfg: &VolumeRenderConfig,
) -> (ExrImage, VolumeRenderStats) {
    render_sparse_volume_exr_cpu_with_clumping_and_accel(
        density,
        temperature,
        clumping_fn,
        cfg,
        None,
    )
}

/// CPU Amanatides–Woo 3D DDA volumetric raymarcher with optional clumping and explicit accelerator.
pub fn render_sparse_volume_exr_cpu_with_clumping_and_accel(
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    clumping_fn: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
    cfg: &VolumeRenderConfig,
    accel: Option<&std::sync::Arc<dyn gauge_sim::accel::PhysicsAccelerator>>,
) -> (ExrImage, VolumeRenderStats) {
    let params = build_volume_raymarch_params(density, cfg);
    let multi_field =
        solve_volume_multi_scatter_with_accel(density, temperature, clumping_fn, cfg, accel, None);
    let fluence = multi_field.as_ref().map(|mf| DenseFluenceView {
        dims: [mf.dims[0] as u32, mf.dims[1] as u32, mf.dims[2] as u32],
        origin: mf.origin,
        voxel_size: mf.voxel_size,
        fluence_rgb: &mf.fluence_rgb,
    });
    let out = raymarch_sparse_volume_cpu(&params, density, temperature, fluence);
    let empty_aov = Vec::new();
    let aov = out.aov.as_deref().unwrap_or(&empty_aov);
    pack_volume_exr_from_buffers(params.width, params.height, &out.rgba, aov)
}

/// Borrowed camera & lighting view for rendering a `SimEnv`'s coupled fluid volume.
pub(crate) struct EnvFluidVolumeInput<'a> {
    pub rho: &'a SparseVolume,
    pub temp: &'a SparseVolume,
    pub fluid: Option<&'a gauge_sim::fluid::FluidGrid>,
    pub width: u32,
    pub height: u32,
    pub pose: gauge_geom::lie::Se3,
    pub fov_y_deg: f64,
    pub light_dir: [f64; 3],
    pub light_col: [f32; 3],
    pub ambient: [f32; 3],
    pub multi_scatter: bool,
    pub accel: Option<&'a std::sync::Arc<dyn gauge_sim::accel::PhysicsAccelerator>>,
}

/// Render a `SimEnv` camera's coupled fluid volume with Track 19 non-exponential clumping when active.
pub(crate) fn render_camera_fluid_volume(input: &EnvFluidVolumeInput<'_>) -> ExrImage {
    let cam_fwd = input.pose.rot.rotate_vec([0.0, 0.0, 1.0]);
    let cam_up = input.pose.rot.rotate_vec([0.0, -1.0, 0.0]);
    let vcfg = VolumeRenderConfig {
        width: input.width,
        height: input.height,
        camera_pos: [
            input.pose.trans[0] as f32,
            input.pose.trans[1] as f32,
            input.pose.trans[2] as f32,
        ],
        camera_target: [
            (input.pose.trans[0] + cam_fwd[0]) as f32,
            (input.pose.trans[1] + cam_fwd[1]) as f32,
            (input.pose.trans[2] + cam_fwd[2]) as f32,
        ],
        camera_up: [cam_up[0] as f32, cam_up[1] as f32, cam_up[2] as f32],
        fov_deg: input.fov_y_deg as f32,
        light_dir: [
            input.light_dir[0] as f32,
            input.light_dir[1] as f32,
            input.light_dir[2] as f32,
        ],
        light_color_acescg: input.light_col,
        ambient_color_acescg: input.ambient,
        shadow_steps: 8,
        multi_scatter: input.multi_scatter,
        ..VolumeRenderConfig::default()
    };
    let clump_cb = input
        .fluid
        .filter(|f| f.optical_clumping_field().is_some())
        .map(|f| move |wp: [f32; 3]| f.sample_clumping_beta_world(wp));
    render_sparse_volume_exr_with_clumping_and_accel(
        input.rho,
        Some(input.temp),
        clump_cb
            .as_ref()
            .map(|cb| cb as &(dyn Fn([f32; 3]) -> f32 + Sync)),
        &vcfg,
        input.accel,
    )
    .0
}

/// Two-way Radiation-Hydrodynamics (RHD) frame-step coupling: solve 3D Volumetric Radiance
/// Cascades + GEODE 0006 DSA over `fluid`'s smoke/fire fields and deposit radiative heating back.
pub(crate) fn apply_fluid_rhd_step(
    fluid: &mut gauge_sim::fluid::FluidGrid,
    light_dir: [f64; 3],
    light_color: [f64; 3],
    light_intensity: f64,
    ambient: [f64; 3],
    dt: f64,
    accel: Option<&std::sync::Arc<dyn gauge_sim::accel::PhysicsAccelerator>>,
) -> f32 {
    let dt = dt as f32;
    if dt <= 0.0 {
        return 0.0;
    }
    let (rho, temp) = fluid.extract_sparse_volumes(1e-3);
    if rho.active_block_count() == 0 && temp.active_block_count() == 0 {
        return 0.0;
    }
    let vdef = VolumeRenderConfig::default();
    let amb = [ambient[0] as f32, ambient[1] as f32, ambient[2] as f32];
    let dsa_cfg = gauge_sim::accel::VolumetricRcDsaConfig {
        extinction: vdef.extinction,
        smoke_albedo: vdef.smoke_albedo,
        phase_g: vdef.phase_g,
        light_dir: norm3([
            light_dir[0] as f32,
            light_dir[1] as f32,
            light_dir[2] as f32,
        ]),
        light_radiance: [
            (light_color[0] * light_intensity) as f32,
            (light_color[1] * light_intensity) as f32,
            (light_color[2] * light_intensity) as f32,
        ],
        sky_ambient: amb,
        ground_ambient: [amb[0] * 0.35, amb[1] * 0.35, amb[2] * 0.35],
        max_grid_dim: 12,
        max_sweeps: 6,
        ..gauge_sim::accel::VolumetricRcDsaConfig::default()
    };
    let thresh = vdef.emission_threshold_kelvin;
    let escale = vdef.emission_scale;
    let emit_cb = |wp: [f32; 3]| blackbody_emission_acescg(temp.sample_world(wp), thresh, escale);
    let has_clumping = fluid.optical_clumping_field().is_some();
    let clump_cb = |wp: [f32; 3]| fluid.sample_clumping_beta_world(wp);
    let rad = gauge_sim::accel::solve_volumetric_rc_dsa_clumped(
        &rho,
        Some(&emit_cb),
        has_clumping.then_some(&clump_cb as &(dyn Fn([f32; 3]) -> f32 + Sync)),
        None,
        &dsa_cfg,
        accel,
        None,
    );
    fluid.apply_radiative_heating(&rad, dt, 12.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_depth_is_planar_camera_z_not_radial_ray_distance() {
        let mut dense = vec![0.0f32; 32 * 16 * 8];
        for iz in 3..5 {
            for iy in 2..14 {
                for ix in 2..30 {
                    dense[ix + 32 * (iy + 16 * iz)] = 4.0;
                }
            }
        }
        let vol = SparseVolume::from_dense([32, 16, 8], 0.2, [-3.2, -1.6, -0.8], &dense, 0.0, 1e-3);
        let cfg = VolumeRenderConfig {
            width: 33,
            height: 17,
            camera_pos: [0.0, 0.0, 2.0],
            camera_target: [0.0, 0.0, 0.0],
            camera_up: [0.0, 1.0, 0.0],
            fov_deg: 70.0,
            shadow_steps: 2,
            ..Default::default()
        };
        let (exr, _) = render_sparse_volume_exr_cpu(&vol, None, &cfg);
        let z = exr.channels.get("depth.Z").expect("depth.Z channel");
        let center_z = z[8 * 33 + 16];
        let off_axis_z = z[8 * 33 + 5];
        assert!(center_z > 1.5 && center_z < 2.5, "center_z={center_z}");
        assert!(
            (off_axis_z - center_z).abs() < 0.25,
            "planar Camera-Z must stay near center_z={center_z} on flat slab, got off_axis_z={off_axis_z}"
        );
    }

    #[test]
    fn multi_scatter_rc_dsa_propagates_firelight_into_cold_smoke() {
        let mut rho_dense = vec![0.0f32; 16 * 16 * 16];
        let mut temp_dense = vec![300.0f32; 16 * 16 * 16];
        for iz in 2..14 {
            for iy in 2..14 {
                for ix in 2..14 {
                    let id = ix + 16 * (iy + 16 * iz);
                    rho_dense[id] = 2.0;
                    if (3..6).contains(&ix) && (6..10).contains(&iy) && (6..10).contains(&iz) {
                        temp_dense[id] = 2400.0;
                    }
                }
            }
        }
        let rho = SparseVolume::from_dense([16, 16, 16], 0.1, [-0.8; 3], &rho_dense, 0.0, 1e-3);
        let temp = SparseVolume::from_dense([16, 16, 16], 0.1, [-0.8; 3], &temp_dense, 300.0, 1.0);
        let base_cfg = VolumeRenderConfig {
            width: 24,
            height: 24,
            camera_pos: [0.0, 0.0, 2.2],
            camera_target: [0.0, 0.0, 0.0],
            light_color_acescg: [0.0; 3],
            ambient_color_acescg: [0.0; 3],
            smoke_albedo: [0.95, 0.95, 0.95],
            extinction: 4.0,
            emission_scale: 4.0,
            shadow_steps: 4,
            multi_scatter: false,
            multi_scatter_grid_dim: 8,
            multi_scatter_max_sweeps: 8,
            ..Default::default()
        };
        let (single_exr, _) = render_sparse_volume_exr_cpu(&rho, Some(&temp), &base_cfg);
        let mut ms_cfg = base_cfg;
        ms_cfg.multi_scatter = true;
        let (multi_exr, _) = render_sparse_volume_exr_cpu(&rho, Some(&temp), &ms_cfg);

        let r_single = single_exr.channels.get("R").unwrap();
        let r_multi = multi_exr.channels.get("R").unwrap();
        let right_single: f32 = (6..18)
            .flat_map(|py| (14..20).map(move |px| r_single[py * 24 + px]))
            .sum();
        let right_multi: f32 = (6..18)
            .flat_map(|py| (14..20).map(move |px| r_multi[py * 24 + px]))
            .sum();
        assert!(
            right_single < 1e-4,
            "single-scatter cold smoke should be dark, got {right_single}"
        );
        assert!(
            right_multi > 0.05,
            "multi-scatter RC-DSA must illuminate adjacent cold smoke from fire core, got {right_multi}"
        );
    }
}
