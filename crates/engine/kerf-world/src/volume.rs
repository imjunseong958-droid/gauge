//! Analytical Radiative Transfer (RTE) Volumetric Raymarcher over Sparse $8^3$ Volumes.
//!
//! Integrates the Radiative Transfer Equation for heterogeneous participating media:
//! $$L(\mathbf{o}, \mathbf{d}) = \int_{t_0}^{t_1} T(t_0, t)\left[\sigma_s \rho(\mathbf{x})\, p(\cos\theta, g)\, L_{\text{light}} T_{\text{shadow}}(\mathbf{x}) + L_{\text{blackbody}}(T(\mathbf{x}))\right] dt$$
//!
//! Features:
//! - **Amanatides–Woo 3D DDA Empty-Block Skipping**: marches camera rays across coarse $8^3$
//!   macro-blocks using [`SparseVolumeGrid`]'s $O(1)$ flat occupancy table, skipping empty air in
//!   one arithmetic step and micro-stepping trilinearly only inside occupied blocks.
//! - **Beer–Lambert Extinction & Single-Scattering Shadow Rays**: computes directional light
//!   self-shadowing through the smoke cloud with early transmittance termination ($T < 10^{-3}$).
//! - **Henyey–Greenstein Anisotropic Phase Function**: supports forward-scattering clouds/plumes
//!   ($g \in (-0.95, 0.95)$).
//! - **Planck / Blackbody Kelvin Fire Emission in Academy ACEScg (`AP1`)**: maps Kelvin
//!   temperature fields into physically plausible incandescent spectra converted to linear ACEScg.
//! - **Rayon-Parallel 32-bit Float Multi-AOV OpenEXR Output**: writes `R, G, B, A, depth.Z,
//!   density, emission` channels in linear ACEScg ready for Nuke/Resolve/Houdini compositing.

use kerf_color::spaces::gamut_matrix;
use kerf_color::Gamut;
use kerf_geom::vdb::{intersect_aabb_f32, SparseVolume};
use kerf_interchange::exr::ExrImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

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
    /// Enable 3D Volumetric Radiance Cascades + GEODE DSA multiple scattering and fire-to-smoke
    /// illumination (replaces flat unshadowed ambient fill).
    #[serde(default)]
    pub multi_scatter: bool,
    /// Maximum axis dimension of the 3D Volumetric RC-DSA grid (rounded to multiples of 4).
    /// No more than 32 where the CPU solves it, and than its memory takes (64 to 128) on a GPU.
    #[serde(default = "default_ms_grid_dim")]
    pub multi_scatter_grid_dim: usize,
    /// Maximum outer RC-DSA sweeps for volumetric multiple scattering.
    #[serde(default = "default_ms_max_sweeps")]
    pub multi_scatter_max_sweeps: usize,
}

fn default_ms_grid_dim() -> usize {
    16
}

fn default_ms_max_sweeps() -> usize {
    10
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
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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
    let len = dot3(a, a).sqrt();
    if len > 1e-12 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Henyey–Greenstein anisotropic phase function $p(\mu, g)$ where $\mu = \mathbf{d}\cdot\mathbf{l}$.
#[inline]
pub fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g = g.clamp(-0.95, 0.95);
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-5);
    (1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())
}

/// Physically plausible Kelvin blackbody emission spectrum converted to linear Academy ACEScg.
///
/// Uses Tanner Helland's analytic Planckian locus fit (chromaticity) scaled by a regularized
/// Stefan–Boltzmann $T^4$ radiance ramp above `threshold_kelvin`, then transforms Rec.709 linear
/// chromaticity into Academy ACEScg (`AP1`) via `kerf_color::convert_rgb`.
#[inline]
pub fn blackbody_emission_acescg(kelvin: f32, threshold_kelvin: f32, scale: f32) -> [f32; 3] {
    if kelvin <= threshold_kelvin || scale <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let t_clamped = kelvin.clamp(800.0, 12_000.0);
    let temp = t_clamped * 0.01;
    let r = if temp <= 66.0 {
        1.0
    } else {
        (329.698_73 * (temp - 60.0).powf(-0.133_204_76) / 255.0).clamp(0.0, 1.0)
    };
    let g = if temp <= 66.0 {
        ((99.470_8 * temp.ln() - 161.119_57) / 255.0).clamp(0.0, 1.0)
    } else {
        (288.122_16 * (temp - 60.0).powf(-0.075_514_85) / 255.0).clamp(0.0, 1.0)
    };
    let b = if temp >= 66.0 {
        1.0
    } else if temp <= 19.0 {
        0.0
    } else {
        ((138.517_73 * (temp - 10.0).ln() - 305.044_8) / 255.0).clamp(0.0, 1.0)
    };

    // Convert sRGB-gamma locus estimate to linear Rec.709, then to linear Academy ACEScg.
    let lin709 = [r.powf(2.2), g.powf(2.2), b.powf(2.2)];
    let m = gamut_matrix(Gamut::Bt709, Gamut::AcesCg);
    let ap1 = [
        (m[0][0] * lin709[0] as f64 + m[0][1] * lin709[1] as f64 + m[0][2] * lin709[2] as f64)
            as f32,
        (m[1][0] * lin709[0] as f64 + m[1][1] * lin709[1] as f64 + m[1][2] * lin709[2] as f64)
            as f32,
        (m[2][0] * lin709[0] as f64 + m[2][1] * lin709[1] as f64 + m[2][2] * lin709[2] as f64)
            as f32,
    ];

    // Smooth Stefan-Boltzmann-inspired T^4 ramp normalized at 2000 K.
    let excess = ((kelvin - threshold_kelvin) / 400.0).clamp(0.0, 1.0);
    let smooth = excess * excess * (3.0 - 2.0 * excess);
    let sb = (kelvin / 2000.0).powi(4);
    let gain = scale * smooth * sb;
    [
        (ap1[0] * gain).max(0.0),
        (ap1[1] * gain).max(0.0),
        (ap1[2] * gain).max(0.0),
    ]
}

/// Single-scattering shadow transmittance $T_{\text{shadow}}(\mathbf{p})$ toward `light_dir`.
#[inline]
fn march_shadow_transmittance(
    density: &SparseVolume,
    start: [f32; 3],
    light_dir: [f32; 3],
    inv_light_dir: [f32; 3],
    bounds: ([f32; 3], [f32; 3]),
    extinction: f32,
    steps: usize,
) -> f32 {
    if steps == 0 {
        return 1.0;
    }
    let Some((_, t_exit)) = intersect_aabb_f32(start, inv_light_dir, bounds.0, bounds.1) else {
        return 1.0;
    };
    let march_dist = t_exit.max(0.0);
    if march_dist <= 1e-5 {
        return 1.0;
    }
    let dt = march_dist / steps as f32;
    let mut optical_depth = 0.0f32;
    for s in 0..steps {
        let t = (s as f32 + 0.5) * dt;
        let p = [
            start[0] + light_dir[0] * t,
            start[1] + light_dir[1] * t,
            start[2] + light_dir[2] * t,
        ];
        let rho = density.sample_world(p);
        if rho > 1e-5 {
            optical_depth += rho * extinction * dt;
            if optical_depth > 7.0 {
                return 0.0;
            }
        }
    }
    (-optical_depth).exp()
}

/// Render sparse $8^3$ `density` and optional `temperature` volumes into a linear Academy ACEScg
/// 7-channel 32-bit float [`ExrImage`] (`R, G, B, A, depth.Z, density, emission`).
///
/// Dispatches through the unified GPU [`crate::backend::AovRenderBackend`] (`volume.wgsl`) when
/// registered and available, falling back transparently to [`render_sparse_volume_exr_cpu`].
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
    if clumping_fn.is_none()
        && let Some(rendered) = crate::backend::aov_render_backend()
            .and_then(|backend| backend.render_sparse_volume_exr(density, temperature, cfg))
    {
        return rendered;
    }
    render_sparse_volume_exr_cpu_with_clumping(density, temperature, clumping_fn, cfg)
}

/// Deterministic Rayon-parallel CPU Amanatides–Woo 3D DDA volumetric raymarcher producing a
/// 7-channel linear Academy ACEScg [`ExrImage`] (`R, G, B, A, depth.Z, density, emission`).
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
    let w = cfg.width.max(1);
    let h = cfg.height.max(1);
    let npix = (w as usize) * (h as usize);

    let forward = norm3(sub3(cfg.camera_target, cfg.camera_pos));
    let right = norm3(cross3(forward, cfg.camera_up));
    let up = cross3(right, forward);
    let aspect = w as f32 / h as f32;
    let half_h = (cfg.fov_deg.clamp(5.0, 140.0).to_radians() * 0.5).tan();
    let half_w = half_h * aspect;

    let light_dir = norm3(cfg.light_dir);
    let inv_light_dir = [
        if light_dir[0].abs() > 1e-8 {
            1.0 / light_dir[0]
        } else {
            f32::copysign(1e12, light_dir[0])
        },
        if light_dir[1].abs() > 1e-8 {
            1.0 / light_dir[1]
        } else {
            f32::copysign(1e12, light_dir[1])
        },
        if light_dir[2].abs() > 1e-8 {
            1.0 / light_dir[2]
        } else {
            f32::copysign(1e12, light_dir[2])
        },
    ];

    let (lo, hi) = density.world_bounds();
    let micro_step = (density.voxel_size * cfg.step_ratio.clamp(0.2, 2.0)).max(1e-4);

    // Optional 3D Volumetric Radiance Cascades + GEODE DSA multi-scattering fluence field
    // (automatically incorporates Track 19 non-exponential clumping when provided).
    let multi_field = cfg.multi_scatter.then(|| {
        let dsa_cfg = kerf_sim::accel::VolumetricRcDsaConfig {
            extinction: cfg.extinction,
            smoke_albedo: cfg.smoke_albedo,
            phase_g: cfg.phase_g,
            light_dir,
            light_radiance: cfg.light_color_acescg,
            sky_ambient: cfg.ambient_color_acescg,
            ground_ambient: [
                cfg.ambient_color_acescg[0] * 0.35,
                cfg.ambient_color_acescg[1] * 0.35,
                cfg.ambient_color_acescg[2] * 0.35,
            ],
            max_grid_dim: cfg.multi_scatter_grid_dim,
            max_sweeps: cfg.multi_scatter_max_sweeps.clamp(2, 24),
            ..kerf_sim::accel::VolumetricRcDsaConfig::default()
        };
        let emit_cb = temperature.map(|tg| {
            let thresh = cfg.emission_threshold_kelvin;
            let scale = cfg.emission_scale;
            move |wp: [f32; 3]| blackbody_emission_acescg(tg.sample_world(wp), thresh, scale)
        });
        kerf_sim::accel::solve_volumetric_rc_dsa_clumped(
            density,
            emit_cb
                .as_ref()
                .map(|cb| cb as &(dyn Fn([f32; 3]) -> [f32; 3] + Sync)),
            clumping_fn,
            None,
            &dsa_cfg,
            None,
            None,
        )
    });

    // Parallel scanline evaluation: each pixel produces [r, g, b, a, depth, optical_density, emission].
    let rows: Vec<Vec<[f32; 7]>> = (0..h as usize)
        .into_par_iter()
        .map(|py| {
            let mut row = vec![[0.0f32; 7]; w as usize];
            let ndc_y = 1.0 - 2.0 * ((py as f32 + 0.5) / h as f32);
            for (px, out_px) in row.iter_mut().enumerate() {
                let ndc_x = 2.0 * ((px as f32 + 0.5) / w as f32) - 1.0;
                let dir = norm3([
                    forward[0] + right[0] * (ndc_x * half_w) + up[0] * (ndc_y * half_h),
                    forward[1] + right[1] * (ndc_x * half_w) + up[1] * (ndc_y * half_h),
                    forward[2] + right[2] * (ndc_x * half_w) + up[2] * (ndc_y * half_h),
                ]);
                let Some(dda) = density.dda_blocks(cfg.camera_pos, dir, 0.0, f32::INFINITY) else {
                    continue;
                };

                // Phase function for scattering from `light_dir` into `-dir`.
                let cos_theta = dot3(dir, light_dir);
                let phase = henyey_greenstein(cos_theta, cfg.phase_g);

                let mut transmittance = 1.0f32;
                let mut rad = [0.0f32; 3];
                let mut weighted_depth = 0.0f32;
                let mut depth_weight = 0.0f32;
                let mut integrated_density = 0.0f32;
                let mut integrated_emission = 0.0f32;

                for span in dda {
                    if transmittance < 1e-3 {
                        break;
                    }
                    let active_rho = density.is_block_active(span.bx, span.by, span.bz);
                    let active_temp =
                        temperature.is_some_and(|tg| tg.is_block_active(span.bx, span.by, span.bz));

                    if (active_rho || active_temp) && span.t_exit > span.t_enter {
                        let mut tm = span.t_enter + 0.5 * micro_step;
                        while tm < span.t_exit && transmittance >= 1e-3 {
                            let seg = (span.t_exit - (tm - 0.5 * micro_step)).min(micro_step);
                            let pos = [
                                cfg.camera_pos[0] + dir[0] * tm,
                                cfg.camera_pos[1] + dir[1] * tm,
                                cfg.camera_pos[2] + dir[2] * tm,
                            ];
                            let rho = if active_rho {
                                density.sample_world(pos).max(0.0)
                            } else {
                                0.0
                            };
                            let emit = if active_temp && let Some(tg) = temperature {
                                let kelvin = tg.sample_world(pos);
                                blackbody_emission_acescg(
                                    kelvin,
                                    cfg.emission_threshold_kelvin,
                                    cfg.emission_scale,
                                )
                            } else {
                                [0.0, 0.0, 0.0]
                            };

                            if rho > 1e-5 || emit[0] > 0.0 || emit[1] > 0.0 || emit[2] > 0.0 {
                                let sigma_t = rho * cfg.extinction;
                                let step_trans = (-sigma_t * seg).exp();
                                let absorbed = 1.0 - step_trans;

                                let shadow_t = if rho > 1e-5 {
                                    march_shadow_transmittance(
                                        density,
                                        pos,
                                        light_dir,
                                        inv_light_dir,
                                        (lo, hi),
                                        cfg.extinction,
                                        cfg.shadow_steps,
                                    )
                                } else {
                                    1.0
                                };

                                // In-scattered light integrated analytically across the segment.
                                let scatter_weight = transmittance * absorbed;
                                let indirect_in = multi_field
                                    .as_ref()
                                    .map(|mf| mf.sample_fluence_trilinear(pos))
                                    .unwrap_or(cfg.ambient_color_acescg);
                                for c in 0..3 {
                                    let li = cfg.light_color_acescg[c] * shadow_t * phase
                                        + indirect_in[c];
                                    rad[c] += scatter_weight * cfg.smoke_albedo[c] * li;
                                    rad[c] += transmittance * emit[c] * seg;
                                }

                                let emit_lum = 0.272_228_7 * emit[0]
                                    + 0.674_081_8 * emit[1]
                                    + 0.053_689_5 * emit[2];
                                integrated_emission += transmittance * emit_lum * seg;
                                integrated_density += rho * seg;
                                weighted_depth += scatter_weight * tm;
                                depth_weight += scatter_weight;
                                transmittance *= step_trans;
                            }
                            tm += micro_step;
                        }
                    }
                }

                let alpha = (1.0 - transmittance).clamp(0.0, 1.0);
                let cos_z = dot3(dir, forward).max(0.0);
                let depth = if depth_weight > 1e-6 {
                    (weighted_depth / depth_weight) * cos_z
                } else {
                    0.0
                };
                *out_px = [
                    rad[0],
                    rad[1],
                    rad[2],
                    alpha,
                    depth,
                    integrated_density,
                    integrated_emission,
                ];
            }
            row
        })
        .collect();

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

    for row in rows {
        for px in row {
            r_ch.push(px[0]);
            g_ch.push(px[1]);
            b_ch.push(px[2]);
            a_ch.push(px[3]);
            z_ch.push(px[4]);
            d_ch.push(px[5]);
            e_ch.push(px[6]);
            if px[3] > 1e-3 || px[6] > 1e-4 {
                occupied_pixels += 1;
            }
            if px[3] > max_alpha {
                max_alpha = px[3];
            }
            if px[6] > max_emission {
                max_emission = px[6];
            }
            for c in 0..3 {
                if px[c] > peak_radiance[c] {
                    peak_radiance[c] = px[c];
                }
            }
        }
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

/// Borrowed camera & lighting view for rendering a `SimEnv`'s coupled fluid volume.
pub(crate) struct EnvFluidVolumeInput<'a> {
    pub rho: &'a SparseVolume,
    pub temp: &'a SparseVolume,
    pub fluid: Option<&'a kerf_sim::fluid::FluidGrid>,
    pub width: u32,
    pub height: u32,
    pub pose: kerf_geom::lie::Se3,
    pub fov_y_deg: f64,
    pub light_dir: [f64; 3],
    pub light_col: [f32; 3],
    pub ambient: [f32; 3],
    pub multi_scatter: bool,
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
    render_sparse_volume_exr_with_clumping(
        input.rho,
        Some(input.temp),
        clump_cb
            .as_ref()
            .map(|cb| cb as &(dyn Fn([f32; 3]) -> f32 + Sync)),
        &vcfg,
    )
    .0
}

/// Two-way Radiation-Hydrodynamics (RHD) frame-step coupling: solve 3D Volumetric Radiance
/// Cascades + GEODE DSA (with Track 19 non-exponential clumping when active) over `fluid`'s
/// current smoke/fire fields and deposit Fleck–Cummings semi-implicit radiative heating back into
/// `fluid.temperature` to drive buoyant convection. Returns total Kelvin-volume heat deposited.
pub(crate) fn apply_fluid_rhd_step(
    fluid: &mut kerf_sim::fluid::FluidGrid,
    light_dir: [f64; 3],
    light_color: [f64; 3],
    light_intensity: f64,
    ambient: [f64; 3],
    dt: f64,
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
    let dsa_cfg = kerf_sim::accel::VolumetricRcDsaConfig {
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
        ..kerf_sim::accel::VolumetricRcDsaConfig::default()
    };
    let thresh = vdef.emission_threshold_kelvin;
    let escale = vdef.emission_scale;
    let emit_cb = |wp: [f32; 3]| blackbody_emission_acescg(temp.sample_world(wp), thresh, escale);
    let has_clumping = fluid.optical_clumping_field().is_some();
    let clump_cb = |wp: [f32; 3]| fluid.sample_clumping_beta_world(wp);
    let rad = kerf_sim::accel::solve_volumetric_rc_dsa_clumped(
        &rho,
        Some(&emit_cb),
        has_clumping.then_some(&clump_cb as &(dyn Fn([f32; 3]) -> f32 + Sync)),
        None,
        &dsa_cfg,
        None,
        None,
    );
    // Volumetric air-smoke heat capacity scaling (~1200 J/(m^3*K) in normalized radiance units).
    fluid.apply_radiative_heating(&rad, dt, 12.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_depth_is_planar_camera_z_not_radial_ray_distance() {
        // Build a uniform flat smoke slab spanning x in [-3, 3], y in [-1, 1], z in [-0.2, 0.2]
        // at Z = 0, viewed by a wide-FOV camera at (0, 0, 2) looking toward (0, 0, 0).
        // True planar Camera-Z is ~2.0 at BOTH center and off-axis pixels, whereas radial distance
        // at off-axis corner pixels is > 2.4.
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
        let off_axis_z = z[8 * 33 + 5]; // strongly off-axis horizontally (~38 deg -> cos ~ 0.78)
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
                    // Hot fire core ONLY on the left half (ix in 3..6), cold smoke on right half!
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

        // Cold smoke region on the right half (px >= 14): zero in single-scatter (no light/ambient),
        // warmly illuminated by firelight in multi-scatter Volumetric RC-DSA!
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
