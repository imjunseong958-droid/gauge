//! Unified CPU sparse $8^3$-blocked Amanatides–Woo 3D DDA volumetric raymarcher and shared
//! parameter/view contracts for `gauge-gpu`, `gauge-world`, and `gauge-compose`.
//!
//! Single source of truth for volumetric raymarching math (Henyey–Greenstein anisotropic phase,
//! Planck/Kelvin blackbody fire emission in linear Rec.709 or Academy ACEScg, Beer–Lambert
//! single-scattering shadow marching, optional RC-DSA multi-scattering fluence sampling, and
//! Z-buffer depth / 7-channel EXR AOV output), matching `gauge-gpu/src/volume.wgsl` bit-for-bit.

use std::ops::Range;

use gauge_color::spaces::gamut_matrix;
use gauge_color::Gamut;
use gauge_geom::vdb::{intersect_aabb_f32, SparseVolume};
use rayon::prelude::*;

/// Read-only view of one Layer-0 sparse $8^3$ volume's flat block table and active blocks.
#[derive(Clone, Copy, Debug)]
pub struct SparseVolumeView<'a> {
    pub dims: [u32; 3],
    pub block_dims: [u32; 3],
    pub origin: [f32; 3],
    pub voxel_size: f32,
    pub background: f32,
    pub block_index: &'a [u32],
    pub blocks_flat: &'a [f32],
}

impl<'a> SparseVolumeView<'a> {
    /// Borrow a Layer-0 [`SparseVolume`] as a zero-copy GPU/CPU [`SparseVolumeView`].
    #[inline]
    pub fn from_sparse(vol: &'a SparseVolume) -> Self {
        Self {
            dims: [vol.dims[0] as u32, vol.dims[1] as u32, vol.dims[2] as u32],
            block_dims: [
                vol.block_dims[0] as u32,
                vol.block_dims[1] as u32,
                vol.block_dims[2] as u32,
            ],
            origin: vol.origin,
            voxel_size: vol.voxel_size,
            background: vol.background,
            block_index: &vol.block_index,
            blocks_flat: vol.blocks.as_flattened(),
        }
    }
}

/// Optional solved 3D multi-scattering RC-DSA fluence field $J(\mathbf{x})$ consumed by both
/// CPU and GPU volume raymarchers to replace flat unshadowed ambient fill.
#[derive(Clone, Copy, Debug)]
pub struct DenseFluenceView<'a> {
    pub dims: [u32; 3],
    pub origin: [f32; 3],
    pub voxel_size: f32,
    /// Per-voxel linear RGB mean intensity `[r, g, b]` in `z * ny * nx + y * nx + x` order.
    pub fluence_rgb: &'a [[f32; 3]],
}

impl<'a> DenseFluenceView<'a> {
    /// Trilinearly sample the solved RGB fluence field at volume-space position `pos`.
    #[inline]
    pub fn sample_trilinear(&self, pos: [f32; 3]) -> Option<[f32; 3]> {
        let [nx, ny, nz] = [
            self.dims[0] as usize,
            self.dims[1] as usize,
            self.dims[2] as usize,
        ];
        let expected = nx.checked_mul(ny)?.checked_mul(nz)?;
        if expected == 0 || self.fluence_rgb.len() != expected {
            return None;
        }
        let inv_h = 1.0 / self.voxel_size.max(1e-6);
        let fx = (pos[0] - self.origin[0]) * inv_h - 0.5;
        let fy = (pos[1] - self.origin[1]) * inv_h - 0.5;
        let fz = (pos[2] - self.origin[2]) * inv_h - 0.5;
        let x0 = (fx.floor() as isize).clamp(0, nx as isize - 1) as usize;
        let y0 = (fy.floor() as isize).clamp(0, ny as isize - 1) as usize;
        let z0 = (fz.floor() as isize).clamp(0, nz as isize - 1) as usize;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);
        let at = |x: usize, y: usize, z: usize| self.fluence_rgb[(z * ny + y) * nx + x];
        let mut out = [0.0f32; 3];
        for (zi, wz) in [(z0, 1.0 - tz), (z1, tz)] {
            for (yi, wy) in [(y0, 1.0 - ty), (y1, ty)] {
                let wyz = wy * wz;
                let c0 = at(x0, yi, zi);
                let c1 = at(x1, yi, zi);
                let wx0 = (1.0 - tx) * wyz;
                let wx1 = tx * wyz;
                for ch in 0..3 {
                    out[ch] += c0[ch] * wx0 + c1[ch] * wx1;
                }
            }
        }
        Some(out)
    }
}

/// Output shading pass mode shared by CPU (`gauge-raster`) and GPU (`gauge-gpu/src/volume.wgsl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VolumeShadeMode {
    Picture = 0,
    FlatId = 1,
    Depth = 2,
    /// Linear Academy ACEScg 7-channel EXR AOV mode (`R, G, B, A` + `aov = [depth.Z, density, emission, 0]`).
    AcesCgExr = 3,
}

/// Camera, affine transform, lighting, and scattering parameters shared by CPU & GPU raymarchers.
#[derive(Clone, Copy, Debug)]
pub struct VolumeRaymarchParams {
    pub width: u32,
    pub height: u32,
    pub cam_right: [f32; 3],
    pub cam_down: [f32; 3],
    pub cam_forward: [f32; 3],
    pub cam_center: [f32; 2],
    pub cam_focal: f32,
    pub cam_height: f32,
    pub near_times_height: f32,
    pub eye_vol: [f32; 3],
    /// 3×3 linear transform mapping world ray directions to volume-space vectors (row-major).
    pub world_to_vol: [[f32; 3]; 3],
    pub light_dir_vol: [f32; 3],
    pub key_color: [f32; 3],
    pub ambient: [f32; 3],
    pub albedo: [f32; 3],
    pub flat_id: [f32; 3],
    pub shade_mode: VolumeShadeMode,
    pub micro_step: f32,
    pub extinction: f32,
    pub phase_g: f32,
    pub shadow_steps: u32,
    pub blackbody_t0: f32,
    pub blackbody_scale: f32,
}

/// Output buffers emitted by [`raymarch_sparse_volume_cpu`] and [`raymarch_sparse_volume_cpu_with_hooks`].
#[derive(Clone, Debug)]
pub struct VolumeRaymarchOutput {
    /// Premultiplied linear RGBA (`4 * width * height` floats).
    pub rgba: Vec<f32>,
    /// Camera-forward depth per pixel (`f32::INFINITY` where empty).
    pub depth: Vec<f32>,
    /// Populated when `shade_mode == VolumeShadeMode::AcesCgExr`:
    /// `[depth.Z, integrated_density, integrated_emission, 0.0]` per pixel.
    pub aov: Option<Vec<f32>>,
    /// Tight occupied column range of pixels with finite depth.
    pub cols: Range<usize>,
    /// Tight occupied row range of pixels with finite depth.
    pub rows: Range<usize>,
}

/// Henyey–Greenstein anisotropic phase function $p(\mu, g)$ where $\mu = \mathbf{d}\cdot\mathbf{l}$.
#[inline]
pub fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g = g.clamp(-0.95, 0.95);
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-5);
    (1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())
}

/// Physically plausible Planck/Kelvin blackbody fire emission in linear Rec.709.
///
/// Uses Tanner Helland's analytic Planckian locus fit scaled by a regularized Stefan–Boltzmann
/// $T^4$ radiance ramp above `threshold_kelvin`.
#[inline]
pub fn blackbody_linear_rec709(kelvin: f32, threshold_kelvin: f32, scale: f32) -> [f32; 3] {
    if kelvin <= threshold_kelvin || scale <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let t = kelvin.clamp(800.0, 12_000.0) * 0.01;
    let r = if t <= 66.0 {
        1.0
    } else {
        (329.698_73 * (t - 60.0).powf(-0.133_204_76) / 255.0).clamp(0.0, 1.0)
    };
    let g = if t <= 66.0 {
        ((99.470_8 * t.ln() - 161.119_57) / 255.0).clamp(0.0, 1.0)
    } else {
        (288.122_16 * (t - 60.0).powf(-0.075_514_85) / 255.0).clamp(0.0, 1.0)
    };
    let b = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        ((138.517_73 * (t - 10.0).ln() - 305.044_8) / 255.0).clamp(0.0, 1.0)
    };
    let excess = ((kelvin - threshold_kelvin) / 400.0).clamp(0.0, 1.0);
    let smooth = excess * excess * (3.0 - 2.0 * excess);
    let gain = scale * smooth * (kelvin / 2000.0).powi(4);
    [r.powf(2.2) * gain, g.powf(2.2) * gain, b.powf(2.2) * gain]
}

/// Physically plausible Planck/Kelvin blackbody fire emission in either linear Rec.709 or
/// linear Academy ACEScg (`AP1`).
#[inline]
pub fn blackbody_emission(
    kelvin: f32,
    threshold_kelvin: f32,
    scale: f32,
    acescg: bool,
) -> [f32; 3] {
    let lin709 = blackbody_linear_rec709(kelvin, threshold_kelvin, scale);
    if !acescg || (lin709[0] == 0.0 && lin709[1] == 0.0 && lin709[2] == 0.0) {
        return lin709;
    }
    let m = gamut_matrix(Gamut::Bt709, Gamut::AcesCg);
    [
        (m[0][0] * f64::from(lin709[0])
            + m[0][1] * f64::from(lin709[1])
            + m[0][2] * f64::from(lin709[2]))
        .max(0.0) as f32,
        (m[1][0] * f64::from(lin709[0])
            + m[1][1] * f64::from(lin709[1])
            + m[1][2] * f64::from(lin709[2]))
        .max(0.0) as f32,
        (m[2][0] * f64::from(lin709[0])
            + m[2][1] * f64::from(lin709[1])
            + m[2][2] * f64::from(lin709[2]))
        .max(0.0) as f32,
    ]
}

#[inline]
fn safe_inv(v: f32) -> f32 {
    if v.abs() > 1e-8 {
        1.0 / v
    } else {
        f32::copysign(1e12, v)
    }
}

/// Single-scattering Beer–Lambert shadow transmittance $T_{\text{shadow}}(\mathbf{p})$ toward `light_dir`.
#[inline]
pub fn march_shadow_transmittance(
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

/// Deterministic Rayon-parallel CPU Amanatides–Woo 3D DDA volumetric raymarcher matching
/// `gauge-gpu/src/volume.wgsl` across all [`VolumeShadeMode`] passes.
pub fn raymarch_sparse_volume_cpu(
    params: &VolumeRaymarchParams,
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    fluence: Option<DenseFluenceView<'_>>,
) -> VolumeRaymarchOutput {
    raymarch_sparse_volume_cpu_with_hooks(params, density, temperature, fluence, None)
}

/// [`raymarch_sparse_volume_cpu`] with an optional scene-mesh shadow transmittance callback
/// `key_occlusion(vol_pos) -> [0, 1]` (used when surrounding 3D meshes shadow the volume).
pub fn raymarch_sparse_volume_cpu_with_hooks(
    params: &VolumeRaymarchParams,
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    fluence: Option<DenseFluenceView<'_>>,
    key_occlusion: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
) -> VolumeRaymarchOutput {
    raymarch_sparse_volume_cpu_with_depth_and_hooks(
        params,
        density,
        temperature,
        fluence,
        None,
        key_occlusion,
    )
}

/// [`raymarch_sparse_volume_cpu_with_hooks`] with an optional per-pixel opaque scene camera-forward
/// depth buffer (`opaque_depth`, same units as `near_times_height`) that clips each ray's DDA
/// `t_max` at the opaque surface so occluded voxels behind meshes are never integrated.
pub fn raymarch_sparse_volume_cpu_with_depth_and_hooks(
    params: &VolumeRaymarchParams,
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    fluence: Option<DenseFluenceView<'_>>,
    opaque_depth: Option<&[f32]>,
    key_occlusion: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
) -> VolumeRaymarchOutput {
    let w = params.width as usize;
    let h = params.height as usize;
    let npix = w.saturating_mul(h);
    let want_aov = params.shade_mode == VolumeShadeMode::AcesCgExr;
    if npix == 0 {
        return VolumeRaymarchOutput {
            rgba: Vec::new(),
            depth: Vec::new(),
            aov: want_aov.then(Vec::new),
            cols: 0..0,
            rows: 0..0,
        };
    }

    let bounds = density.world_bounds();
    let light_dir = params.light_dir_vol;
    let inv_light = [
        safe_inv(light_dir[0]),
        safe_inv(light_dir[1]),
        safe_inv(light_dir[2]),
    ];
    let micro_step = params.micro_step.max(1e-4);
    let extinction = params.extinction;
    let phase_g = params.phase_g.clamp(-0.95, 0.95);
    let shadow_steps = params.shadow_steps as usize;
    let acescg = params.shade_mode == VolumeShadeMode::AcesCgExr;
    let need_shade = matches!(
        params.shade_mode,
        VolumeShadeMode::Picture | VolumeShadeMode::AcesCgExr
    );

    let mut rgba = vec![0.0f32; npix * 4];
    let mut depth = vec![f32::INFINITY; npix];
    let mut aov = want_aov.then(|| vec![0.0f32; npix * 4]);
    let opaque_depth = opaque_depth.filter(|d| d.len() == npix);

    let ctx = RowCtx {
        params,
        density,
        temperature,
        fluence,
        opaque_depth,
        key_occlusion,
        bounds,
        light_dir,
        inv_light,
        micro_step,
        extinction,
        phase_g,
        shadow_steps,
        acescg,
        need_shade,
    };

    let row_bounds: Vec<(usize, usize)> = if let Some(aov_buf) = aov.as_mut() {
        rgba.par_chunks_mut(w * 4)
            .zip(depth.par_chunks_mut(w))
            .zip(aov_buf.par_chunks_mut(w * 4))
            .enumerate()
            .map(|(py, ((px_row, d_row), aov_row))| {
                raymarch_row(py, &ctx, px_row, d_row, Some(aov_row))
            })
            .collect()
    } else {
        rgba.par_chunks_mut(w * 4)
            .zip(depth.par_chunks_mut(w))
            .enumerate()
            .map(|(py, (px_row, d_row))| raymarch_row(py, &ctx, px_row, d_row, None))
            .collect()
    };

    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for (y, (rx0, rx1)) in row_bounds.into_iter().enumerate() {
        if rx0 < rx1 {
            x0 = x0.min(rx0);
            x1 = x1.max(rx1);
            y0 = y0.min(y);
            y1 = y1.max(y + 1);
        }
    }
    let (cols, rows) = if x0 < x1 && y0 < y1 {
        (x0..x1, y0..y1)
    } else {
        (0..0, 0..0)
    };
    VolumeRaymarchOutput {
        rgba,
        depth,
        aov,
        cols,
        rows,
    }
}

struct RowCtx<'a> {
    params: &'a VolumeRaymarchParams,
    density: &'a SparseVolume,
    temperature: Option<&'a SparseVolume>,
    fluence: Option<DenseFluenceView<'a>>,
    opaque_depth: Option<&'a [f32]>,
    key_occlusion: Option<&'a (dyn Fn([f32; 3]) -> f32 + Sync)>,
    bounds: ([f32; 3], [f32; 3]),
    light_dir: [f32; 3],
    inv_light: [f32; 3],
    micro_step: f32,
    extinction: f32,
    phase_g: f32,
    shadow_steps: usize,
    acescg: bool,
    need_shade: bool,
}

fn raymarch_row(
    py: usize,
    ctx: &RowCtx<'_>,
    px_row: &mut [f32],
    d_row: &mut [f32],
    mut aov_row: Option<&mut [f32]>,
) -> (usize, usize) {
    let RowCtx {
        params,
        density,
        temperature,
        fluence,
        opaque_depth,
        key_occlusion,
        bounds,
        light_dir,
        inv_light,
        micro_step,
        extinction,
        phase_g,
        shadow_steps,
        acescg,
        need_shade,
    } = *ctx;
    let w = d_row.len();
    let mut min_x = w;
    let mut max_x = 0usize;
    let sy = py as f32 + 0.5 - params.cam_center[1];
    let r = params.cam_right;
    let d = params.cam_down;
    let f = params.cam_forward;
    let focal = params.cam_focal;
    let w2v = params.world_to_vol;
    let eye_vol = params.eye_vol;

    for px in 0..w {
        let sx = px as f32 + 0.5 - params.cam_center[0];
        let raw = [
            r[0] * sx + d[0] * sy + f[0] * focal,
            r[1] * sx + d[1] * sy + f[1] * focal,
            r[2] * sx + d[2] * sy + f[2] * focal,
        ];
        let ray_len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
        if ray_len <= 1e-9 {
            continue;
        }
        let ray_world = [raw[0] / ray_len, raw[1] / ray_len, raw[2] / ray_len];
        let ahead_per_world = ray_world[0] * f[0] + ray_world[1] * f[1] + ray_world[2] * f[2];
        if ahead_per_world <= 1e-6 {
            continue;
        }
        let dir_raw = [
            w2v[0][0] * ray_world[0] + w2v[0][1] * ray_world[1] + w2v[0][2] * ray_world[2],
            w2v[1][0] * ray_world[0] + w2v[1][1] * ray_world[1] + w2v[1][2] * ray_world[2],
            w2v[2][0] * ray_world[0] + w2v[2][1] * ray_world[1] + w2v[2][2] * ray_world[2],
        ];
        let vol_per_world =
            (dir_raw[0] * dir_raw[0] + dir_raw[1] * dir_raw[1] + dir_raw[2] * dir_raw[2]).sqrt();
        if vol_per_world <= 1e-9 {
            continue;
        }
        let dir_vol = [
            dir_raw[0] / vol_per_world,
            dir_raw[1] / vol_per_world,
            dir_raw[2] / vol_per_world,
        ];
        let t_min_vol = (params.near_times_height / ahead_per_world) * vol_per_world;
        let t_max_vol = opaque_depth
            .and_then(|od| {
                let z = od[py * w + px];
                (z.is_finite() && z > 0.0).then_some((z / ahead_per_world) * vol_per_world)
            })
            .unwrap_or(f32::INFINITY);
        if t_max_vol <= t_min_vol {
            continue;
        }
        let Some(dda) = density.dda_blocks(eye_vol, dir_vol, t_min_vol, t_max_vol) else {
            continue;
        };

        let cos_theta =
            dir_vol[0] * light_dir[0] + dir_vol[1] * light_dir[1] + dir_vol[2] * light_dir[2];
        let phase = henyey_greenstein(cos_theta, phase_g);

        let mut transmittance = 1.0f32;
        let mut rad = [0.0f32; 3];
        let mut weighted_t = 0.0f32;
        let mut weight_sum = 0.0f32;
        let mut scatter_weighted_t = 0.0f32;
        let mut scatter_weight_sum = 0.0f32;
        let mut integrated_density = 0.0f32;
        let mut integrated_emission = 0.0f32;

        for span in dda {
            if transmittance < 1e-3 {
                break;
            }
            let active_rho = density.is_block_active(span.bx, span.by, span.bz);
            let active_temp =
                temperature.is_some_and(|tg| tg.is_block_active(span.bx, span.by, span.bz));
            if !(active_rho || active_temp) || span.t_exit <= span.t_enter {
                continue;
            }
            let mut tm = span.t_enter + 0.5 * micro_step;
            while tm < span.t_exit && transmittance >= 1e-3 {
                let seg = (span.t_exit - (tm - 0.5 * micro_step)).min(micro_step);
                let pos = [
                    eye_vol[0] + dir_vol[0] * tm,
                    eye_vol[1] + dir_vol[1] * tm,
                    eye_vol[2] + dir_vol[2] * tm,
                ];
                let rho = if active_rho {
                    density.sample_world(pos).max(0.0)
                } else {
                    0.0
                };
                let emit = if active_temp && let Some(tg) = temperature {
                    blackbody_emission(
                        tg.sample_world(pos),
                        params.blackbody_t0,
                        params.blackbody_scale,
                        acescg,
                    )
                } else {
                    [0.0; 3]
                };
                if rho > 1e-5 || emit[0] > 0.0 || emit[1] > 0.0 || emit[2] > 0.0 {
                    let step_t = (-rho * extinction * seg).exp();
                    let absorbed = 1.0 - step_t;
                    let sw = transmittance * absorbed;
                    if need_shade {
                        let sh = if rho > 1e-5 {
                            let vol_sh = march_shadow_transmittance(
                                density,
                                pos,
                                light_dir,
                                inv_light,
                                bounds,
                                extinction,
                                shadow_steps,
                            );
                            let mesh_sh = key_occlusion.map_or(1.0, |cb| cb(pos));
                            vol_sh * mesh_sh
                        } else {
                            1.0
                        };
                        let indirect = fluence
                            .and_then(|fl| fl.sample_trilinear(pos))
                            .unwrap_or(params.ambient);
                        for ch in 0..3 {
                            let li = params.key_color[ch] * sh * phase + indirect[ch];
                            rad[ch] += sw * params.albedo[ch] * li + transmittance * emit[ch] * seg;
                        }
                    }
                    if acescg {
                        let emit_lum =
                            0.272_228_7 * emit[0] + 0.674_081_8 * emit[1] + 0.053_689_5 * emit[2];
                        integrated_emission += transmittance * emit_lum * seg;
                        integrated_density += rho * seg;
                        scatter_weighted_t += sw * tm;
                        scatter_weight_sum += sw;
                    }
                    let w_hit = sw + (emit[0] + emit[1] + emit[2]) * 0.1 * seg;
                    weighted_t += w_hit * tm;
                    weight_sum += w_hit;
                    transmittance *= step_t;
                }
                tm += micro_step;
            }
        }

        let alpha = (1.0 - transmittance).clamp(0.0, 1.0);
        let dst = &mut px_row[px * 4..px * 4 + 4];
        if acescg {
            let mean_t = if scatter_weight_sum > 1e-6 {
                scatter_weighted_t / scatter_weight_sum
            } else {
                0.0
            };
            let cam_z = (mean_t / vol_per_world) * ahead_per_world;
            dst[0] = rad[0];
            dst[1] = rad[1];
            dst[2] = rad[2];
            dst[3] = alpha;
            if scatter_weight_sum > 1e-6 {
                d_row[px] = cam_z;
                min_x = min_x.min(px);
                max_x = max_x.max(px + 1);
            }
            if let Some(ar) = aov_row.as_deref_mut() {
                let ad = &mut ar[px * 4..px * 4 + 4];
                ad[0] = cam_z;
                ad[1] = integrated_density;
                ad[2] = integrated_emission;
                ad[3] = 0.0;
            }
            continue;
        }

        let has_emit = rad[0] > 1e-4 || rad[1] > 1e-4 || rad[2] > 1e-4;
        if alpha <= 1e-3 && !has_emit {
            continue;
        }
        let mean_t = if weight_sum > 1e-6 {
            weighted_t / weight_sum
        } else {
            t_min_vol
        };
        let ahead_px = (mean_t / vol_per_world) * ahead_per_world;
        d_row[px] = ahead_px;
        match params.shade_mode {
            VolumeShadeMode::FlatId => {
                dst[0] = params.flat_id[0] * alpha;
                dst[1] = params.flat_id[1] * alpha;
                dst[2] = params.flat_id[2] * alpha;
                dst[3] = alpha;
            }
            VolumeShadeMode::Depth => {
                let norm_d = (ahead_px / (params.cam_height.max(1.0) * 4.0)).clamp(0.0, 1.0);
                dst[0] = norm_d * alpha;
                dst[1] = norm_d * alpha;
                dst[2] = norm_d * alpha;
                dst[3] = alpha;
            }
            VolumeShadeMode::Picture | VolumeShadeMode::AcesCgExr => {
                let out_a = alpha.max(rad[0].max(rad[1]).max(rad[2]).clamp(0.0, 1.0));
                dst[0] = rad[0];
                dst[1] = rad[1];
                dst[2] = rad[2];
                dst[3] = out_a;
            }
        }
        min_x = min_x.min(px);
        max_x = max_x.max(px + 1);
    }
    (min_x, max_x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_volume_raymarcher_renders_picture_and_acescg_modes() {
        let mut dense = vec![0.0f32; 16 * 16 * 16];
        for z in 5..11 {
            for y in 5..11 {
                for x in 5..11 {
                    dense[x + 16 * (y + 16 * z)] = 1.0;
                }
            }
        }
        let vol =
            SparseVolume::from_dense([16, 16, 16], 0.1, [-0.8, -0.8, -0.8], &dense, 0.0, 1e-3);
        let params = VolumeRaymarchParams {
            width: 24,
            height: 24,
            cam_right: [1.0, 0.0, 0.0],
            cam_down: [0.0, -1.0, 0.0],
            cam_forward: [0.0, 0.0, -1.0],
            cam_center: [12.0, 12.0],
            cam_focal: 28.0,
            cam_height: 24.0,
            near_times_height: 0.0,
            eye_vol: [0.0, 0.0, 2.0],
            world_to_vol: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            light_dir_vol: [0.577, 0.577, 0.577],
            key_color: [3.0, 3.0, 3.0],
            ambient: [0.2, 0.2, 0.2],
            albedo: [0.8, 0.8, 0.8],
            flat_id: [1.0, 0.0, 0.0],
            shade_mode: VolumeShadeMode::Picture,
            micro_step: 0.06,
            extinction: 3.5,
            phase_g: 0.35,
            shadow_steps: 8,
            blackbody_t0: 850.0,
            blackbody_scale: 1.8,
        };
        let pic = raymarch_sparse_volume_cpu(&params, &vol, None, None);
        assert!(!pic.cols.is_empty() && !pic.rows.is_empty());
        let center = 12 * 24 + 12;
        assert!(pic.rgba[center * 4 + 3] > 0.1);
        assert!(pic.depth[center].is_finite());

        let mut exr_params = params;
        exr_params.shade_mode = VolumeShadeMode::AcesCgExr;
        let exr = raymarch_sparse_volume_cpu(&exr_params, &vol, None, None);
        let aov = exr.aov.as_ref().expect("AcesCgExr emits aov buffer");
        assert!(aov[center * 4] > 0.0 && aov[center * 4 + 1] > 0.0);
    }

    #[test]
    fn cpu_volume_raymarcher_clips_at_opaque_depth_tmax() {
        let mut dense = vec![0.0f32; 16 * 16 * 16];
        for z in 5..11 {
            for y in 5..11 {
                for x in 5..11 {
                    dense[x + 16 * (y + 16 * z)] = 1.0;
                }
            }
        }
        let vol =
            SparseVolume::from_dense([16, 16, 16], 0.1, [-0.8, -0.8, -0.8], &dense, 0.0, 1e-3);
        let params = VolumeRaymarchParams {
            width: 24,
            height: 24,
            cam_right: [1.0, 0.0, 0.0],
            cam_down: [0.0, -1.0, 0.0],
            cam_forward: [0.0, 0.0, -1.0],
            cam_center: [12.0, 12.0],
            cam_focal: 28.0,
            cam_height: 24.0,
            near_times_height: 0.0,
            eye_vol: [0.0, 0.0, 2.0],
            world_to_vol: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            light_dir_vol: [0.577, 0.577, 0.577],
            key_color: [3.0, 3.0, 3.0],
            ambient: [0.2, 0.2, 0.2],
            albedo: [0.8, 0.8, 0.8],
            flat_id: [1.0, 0.0, 0.0],
            shade_mode: VolumeShadeMode::Picture,
            micro_step: 0.06,
            extinction: 2.0,
            phase_g: 0.35,
            shadow_steps: 4,
            blackbody_t0: 850.0,
            blackbody_scale: 1.8,
        };
        let center = 12 * 24 + 12;
        let full = raymarch_sparse_volume_cpu(&params, &vol, None, None);
        let full_a = full.rgba[center * 4 + 3];
        assert!(full_a > 0.2, "unoccluded volume alpha={full_a}");

        // Opaque occluder in front of volume (depth=1.0 < near volume face ~1.7): fully clipped.
        let front_depth = vec![1.0f32; 24 * 24];
        let blocked = raymarch_sparse_volume_cpu_with_depth_and_hooks(
            &params,
            &vol,
            None,
            None,
            Some(&front_depth),
            None,
        );
        assert!(
            blocked.rgba[center * 4 + 3] < 1e-4,
            "volume behind opaque occluder must be clipped, got alpha={}",
            blocked.rgba[center * 4 + 3]
        );

        // Opaque occluder bisecting the volume at depth=1.95: strictly less optical depth than full.
        let mid_depth = vec![1.95f32; 24 * 24];
        let half = raymarch_sparse_volume_cpu_with_depth_and_hooks(
            &params,
            &vol,
            None,
            None,
            Some(&mid_depth),
            None,
        );
        let half_a = half.rgba[center * 4 + 3];
        assert!(
            half_a > 0.02 && half_a < full_a * 0.85,
            "mid-volume opaque occluder must integrate front half only: half_a={half_a}, full_a={full_a}"
        );
    }
}
