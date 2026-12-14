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
use kerf_interchange::exr::ExrImage;
use kerf_sim::fluid::{SparseVolumeGrid, VOLUME_BLOCK_DIM};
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

/// Ray–AABB slab intersection returning `(t_enter, t_exit)` if the ray hits the box in front of `o`.
#[inline]
fn intersect_aabb(o: [f32; 3], inv_d: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> Option<(f32, f32)> {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for a in 0..3 {
        let t0 = (lo[a] - o[a]) * inv_d[a];
        let t1 = (hi[a] - o[a]) * inv_d[a];
        let (near, far) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        tmin = tmin.max(near);
        tmax = tmax.min(far);
        if tmax <= tmin {
            return None;
        }
    }
    Some((tmin, tmax))
}

/// Single-scattering shadow transmittance $T_{\text{shadow}}(\mathbf{p})$ toward `light_dir`.
#[inline]
fn march_shadow_transmittance(
    density: &SparseVolumeGrid,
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
    let Some((_, t_exit)) = intersect_aabb(start, inv_light_dir, bounds.0, bounds.1) else {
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
pub fn render_sparse_volume_exr(
    density: &SparseVolumeGrid,
    temperature: Option<&SparseVolumeGrid>,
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
    let block_world = density.voxel_size * VOLUME_BLOCK_DIM as f32;
    let inv_block_world = 1.0 / block_world;
    let micro_step = (density.voxel_size * cfg.step_ratio.clamp(0.2, 2.0)).max(1e-4);
    let bdims = density.block_dims;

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
                let inv_dir = [
                    if dir[0].abs() > 1e-8 {
                        1.0 / dir[0]
                    } else {
                        f32::copysign(1e12, dir[0])
                    },
                    if dir[1].abs() > 1e-8 {
                        1.0 / dir[1]
                    } else {
                        f32::copysign(1e12, dir[1])
                    },
                    if dir[2].abs() > 1e-8 {
                        1.0 / dir[2]
                    } else {
                        f32::copysign(1e12, dir[2])
                    },
                ];

                let Some((t_enter, t_exit)) = intersect_aabb(cfg.camera_pos, inv_dir, lo, hi)
                else {
                    continue;
                };

                // Phase function for scattering from `light_dir` into `-dir`.
                let cos_theta = dot3(dir, light_dir);
                let phase = henyey_greenstein(cos_theta, cfg.phase_g);

                // Amanatides–Woo 3D DDA setup on coarse 8^3 macro-blocks.
                let t_start = t_enter + 1e-5;
                if t_start >= t_exit {
                    continue;
                }
                let p0 = [
                    cfg.camera_pos[0] + dir[0] * t_start,
                    cfg.camera_pos[1] + dir[1] * t_start,
                    cfg.camera_pos[2] + dir[2] * t_start,
                ];
                let mut bx = (((p0[0] - lo[0]) * inv_block_world).floor() as isize)
                    .clamp(0, bdims[0] as isize - 1);
                let mut by = (((p0[1] - lo[1]) * inv_block_world).floor() as isize)
                    .clamp(0, bdims[1] as isize - 1);
                let mut bz = (((p0[2] - lo[2]) * inv_block_world).floor() as isize)
                    .clamp(0, bdims[2] as isize - 1);

                let step_x: isize = if dir[0] >= 0.0 { 1 } else { -1 };
                let step_y: isize = if dir[1] >= 0.0 { 1 } else { -1 };
                let step_z: isize = if dir[2] >= 0.0 { 1 } else { -1 };

                let next_x = lo[0] + (bx + if step_x > 0 { 1 } else { 0 }) as f32 * block_world;
                let next_y = lo[1] + (by + if step_y > 0 { 1 } else { 0 }) as f32 * block_world;
                let next_z = lo[2] + (bz + if step_z > 0 { 1 } else { 0 }) as f32 * block_world;

                let mut t_max_x = if dir[0].abs() > 1e-8 {
                    (next_x - cfg.camera_pos[0]) * inv_dir[0]
                } else {
                    f32::INFINITY
                };
                let mut t_max_y = if dir[1].abs() > 1e-8 {
                    (next_y - cfg.camera_pos[1]) * inv_dir[1]
                } else {
                    f32::INFINITY
                };
                let mut t_max_z = if dir[2].abs() > 1e-8 {
                    (next_z - cfg.camera_pos[2]) * inv_dir[2]
                } else {
                    f32::INFINITY
                };

                let t_delta_x = (block_world * inv_dir[0]).abs();
                let t_delta_y = (block_world * inv_dir[1]).abs();
                let t_delta_z = (block_world * inv_dir[2]).abs();

                let mut t_cur = t_start;
                let mut transmittance = 1.0f32;
                let mut rad = [0.0f32; 3];
                let mut weighted_depth = 0.0f32;
                let mut depth_weight = 0.0f32;
                let mut integrated_density = 0.0f32;
                let mut integrated_emission = 0.0f32;

                let max_dda_steps = bdims[0] + bdims[1] + bdims[2] + 4;
                for _ in 0..max_dda_steps {
                    if t_cur >= t_exit || transmittance < 1e-3 {
                        break;
                    }
                    let t_next_block = t_max_x.min(t_max_y).min(t_max_z).min(t_exit);

                    let active_rho = density.is_block_active(bx as usize, by as usize, bz as usize);
                    let active_temp = temperature.is_some_and(|tg| {
                        tg.is_block_active(bx as usize, by as usize, bz as usize)
                    });

                    if (active_rho || active_temp) && t_next_block > t_cur {
                        let mut tm = t_cur + 0.5 * micro_step;
                        while tm < t_next_block && transmittance >= 1e-3 {
                            let seg = (t_next_block - (tm - 0.5 * micro_step)).min(micro_step);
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
                                for c in 0..3 {
                                    let li = cfg.light_color_acescg[c] * shadow_t * phase
                                        + cfg.ambient_color_acescg[c];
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

                    // Advance Amanatides–Woo DDA to next 8^3 macro-block.
                    t_cur = t_next_block;
                    if t_max_x <= t_max_y && t_max_x <= t_max_z {
                        bx += step_x;
                        t_max_x += t_delta_x;
                        if bx < 0 || bx >= bdims[0] as isize {
                            break;
                        }
                    } else if t_max_y <= t_max_z {
                        by += step_y;
                        t_max_y += t_delta_y;
                        if by < 0 || by >= bdims[1] as isize {
                            break;
                        }
                    } else {
                        bz += step_z;
                        t_max_z += t_delta_z;
                        if bz < 0 || bz >= bdims[2] as isize {
                            break;
                        }
                    }
                }

                let alpha = (1.0 - transmittance).clamp(0.0, 1.0);
                let depth = if depth_weight > 1e-6 {
                    weighted_depth / depth_weight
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
