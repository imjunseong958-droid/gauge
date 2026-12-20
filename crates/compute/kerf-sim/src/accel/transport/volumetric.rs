//! 3D Volumetric Radiance Cascades + Diffusion Synthetic Acceleration (RC-DSA) over sparse
//! $8^3$-blocked [`SparseVolume`] grids and dense uniform volumes.

use super::{
    solve_fgmres_dsa, solve_spd_scalar_pcg, PhysicsAccelerator, ScalarSpdPreconditioner,
    SparseSpdScalarSystem,
};
use kerf_geom::vdb::{SparseVolume, EMPTY_VOLUME_BLOCK, LEAF_DIM};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Strategy for the inner SPD diffusion solve inside RC-DSA.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DsaPrecondMode {
    /// Single direct V-cycle of [`ScalarSpdPreconditioner`] (0 inner PCG iterations).
    OneVcycleDirect,
    /// Inexact preconditioned CG (typically 3 iterations, `tol = 1e-2`).
    InexactPcg { max_iters: usize, tol: f64 },
}

impl Default for DsaPrecondMode {
    fn default() -> Self {
        Self::InexactPcg {
            max_iters: 3,
            tol: 1e-2,
        }
    }
}

/// Configuration for 3D Volumetric Radiance Cascades + GEODE DSA multi-scattering solves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VolumetricRcDsaConfig {
    /// Extinction cross-section $\sigma_t$ ($\text{m}^{-1}$ per unit density).
    pub extinction: f32,
    /// RGB single-scattering albedo $\varpi \in [0, 1]^3$.
    pub smoke_albedo: [f32; 3],
    /// Henyey–Greenstein asymmetry $g \in (-0.95, 0.95)$ for transport-corrected diffusion.
    pub phase_g: f32,
    /// Direction toward the key light.
    pub light_dir: [f32; 3],
    /// Linear RGB key light radiance.
    pub light_radiance: [f32; 3],
    /// Upper-hemisphere linear RGB sky ambient radiance.
    pub sky_ambient: [f32; 3],
    /// Lower-hemisphere linear RGB ground bounce ambient radiance.
    pub ground_ambient: [f32; 3],
    /// Maximum grid resolution per axis (rounded to multiples of 4, minimum 8).
    pub max_grid_dim: usize,
    /// Outer FGMRES relative residual tolerance.
    pub tol: f64,
    /// Maximum outer 3D RC sweeps (excluding the final positivity polish sweep).
    pub max_sweeps: usize,
    /// FGMRES Krylov restart dimension.
    pub restart: usize,
    /// Inner DSA SPD preconditioning strategy.
    pub dsa_mode: DsaPrecondMode,
    /// Perform one final `ZeroModel` RC polish sweep on `max(J, 0)` guaranteeing strict $J \ge 0$.
    pub positivity_polish: bool,
}

impl Default for VolumetricRcDsaConfig {
    fn default() -> Self {
        Self {
            extinction: 3.5,
            smoke_albedo: [0.72, 0.74, 0.78],
            phase_g: 0.35,
            light_dir: [0.6, 0.8, 0.45],
            light_radiance: [4.5, 4.3, 4.0],
            sky_ambient: [0.18, 0.22, 0.28],
            ground_ambient: [0.06, 0.07, 0.09],
            max_grid_dim: 16,
            tol: 1e-3,
            max_sweeps: 12,
            restart: 6,
            dsa_mode: DsaPrecondMode::default(),
            positivity_polish: true,
        }
    }
}

/// 3D multi-scattered mean intensity $J(\mathbf{x})$ and coupled radiation-heat divergence field.
#[derive(Clone, Debug)]
pub struct VolumetricRcDsaResult {
    pub dims: [usize; 3],
    pub origin: [f32; 3],
    pub voxel_size: f32,
    /// Per-voxel multi-scattered RGB mean intensity $J(\mathbf{x})$ (strictly $\ge 0$ when polished).
    pub fluence_rgb: Vec<[f32; 3]>,
    /// Per-voxel net radiative heating rate $-\nabla \cdot \mathbf{F}_{\text{rad}} = 4\pi(\sigma_a J - Q)$
    /// averaged across RGB ($\text{W}/\text{m}^3$-equivalent; positive heats, negative cools).
    pub radiative_heat_source: Vec<f32>,
    pub sweeps: usize,
    pub rel_res: f64,
    pub accelerator_used: bool,
}

type TrilinearStencil = ([(usize, f32); 2], [(usize, f32); 2], [(usize, f32); 2]);

impl VolumetricRcDsaResult {
    pub fn empty() -> Self {
        Self {
            dims: [0, 0, 0],
            origin: [0.0; 3],
            voxel_size: 1.0,
            fluence_rgb: Vec::new(),
            radiative_heat_source: Vec::new(),
            sweeps: 0,
            rel_res: 0.0,
            accelerator_used: false,
        }
    }

    fn trilinear_stencil(&self, p: [f32; 3]) -> Option<TrilinearStencil> {
        let [nx, ny, nz] = self.dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return None;
        }
        let inv_h = 1.0 / self.voxel_size.max(1e-6);
        let fx = (p[0] - self.origin[0]) * inv_h - 0.5;
        let fy = (p[1] - self.origin[1]) * inv_h - 0.5;
        let fz = (p[2] - self.origin[2]) * inv_h - 0.5;
        let x0 = (fx.floor() as isize).clamp(0, nx as isize - 1);
        let y0 = (fy.floor() as isize).clamp(0, ny as isize - 1);
        let z0 = (fz.floor() as isize).clamp(0, nz as isize - 1);
        let x1 = (x0 + 1).clamp(0, nx as isize - 1);
        let y1 = (y0 + 1).clamp(0, ny as isize - 1);
        let z1 = (z0 + 1).clamp(0, nz as isize - 1);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        let tz = (fz - z0 as f32).clamp(0.0, 1.0);
        Some((
            [(x0 as usize, 1.0 - tx), (x1 as usize, tx)],
            [(y0 as usize, 1.0 - ty), (y1 as usize, ty)],
            [(z0 as usize, 1.0 - tz), (z1 as usize, tz)],
        ))
    }

    /// Trilinearly sample the solved RGB mean intensity $J(\mathbf{x})$ at world position `p`.
    pub fn sample_fluence_trilinear(&self, p: [f32; 3]) -> [f32; 3] {
        let Some((xs, ys, zs)) = self.trilinear_stencil(p) else {
            return [0.0; 3];
        };
        if self.fluence_rgb.is_empty() {
            return [0.0; 3];
        }
        let [nx, ny, _] = self.dims;
        let mut out = [0.0f32; 3];
        for &(iz, wz) in &zs {
            for &(iy, wy) in &ys {
                for &(ix, wx) in &xs {
                    let w = wx * wy * wz;
                    let v = self.fluence_rgb[(iz * ny + iy) * nx + ix];
                    out[0] += w * v[0];
                    out[1] += w * v[1];
                    out[2] += w * v[2];
                }
            }
        }
        out
    }

    /// Trilinearly sample the coupled radiative heat source $-\nabla\cdot\mathbf{F}_{\text{rad}}$.
    pub fn sample_heat_source_trilinear(&self, p: [f32; 3]) -> f32 {
        let Some((xs, ys, zs)) = self.trilinear_stencil(p) else {
            return 0.0;
        };
        if self.radiative_heat_source.is_empty() {
            return 0.0;
        }
        let [nx, ny, _] = self.dims;
        let mut out = 0.0f32;
        for &(iz, wz) in &zs {
            for &(iy, wy) in &ys {
                for &(ix, wx) in &xs {
                    out += wx * wy * wz * self.radiative_heat_source[(iz * ny + iy) * nx + ix];
                }
            }
        }
        out
    }
}

/// Solve 3D multi-scattering Volumetric Radiance Cascades + GEODE DSA directly over a sparse
/// $8^3$-blocked [`SparseVolume`], resampling its active domain to a multiple-of-4 uniform grid.
pub fn solve_volumetric_rc_dsa(
    density: &SparseVolume,
    emission_fn: Option<&(dyn Fn([f32; 3]) -> [f32; 3] + Sync)>,
    cfg: &VolumetricRcDsaConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> VolumetricRcDsaResult {
    if density.blocks.is_empty() || density.dims.contains(&0) {
        return VolumetricRcDsaResult::empty();
    }
    let [bdx, bdy, bdz] = density.block_dims;
    let mut bmin = [bdx, bdy, bdz];
    let mut bmax = [0usize; 3];
    let mut found = false;
    for bz in 0..bdz {
        for by in 0..bdy {
            for bx in 0..bdx {
                if density.block_index[bx + bdx * (by + bdy * bz)] != EMPTY_VOLUME_BLOCK {
                    found = true;
                    bmin[0] = bmin[0].min(bx);
                    bmin[1] = bmin[1].min(by);
                    bmin[2] = bmin[2].min(bz);
                    bmax[0] = bmax[0].max(bx + 1);
                    bmax[1] = bmax[1].max(by + 1);
                    bmax[2] = bmax[2].max(bz + 1);
                }
            }
        }
    }
    if !found {
        return VolumetricRcDsaResult::empty();
    }

    let block_world = density.voxel_size * LEAF_DIM as f32;
    let lo = [
        density.origin[0] + bmin[0] as f32 * block_world,
        density.origin[1] + bmin[1] as f32 * block_world,
        density.origin[2] + bmin[2] as f32 * block_world,
    ];
    let hi = [
        density.origin[0] + bmax[0] as f32 * block_world,
        density.origin[1] + bmax[1] as f32 * block_world,
        density.origin[2] + bmax[2] as f32 * block_world,
    ];
    let span = [
        (hi[0] - lo[0]).max(1e-4),
        (hi[1] - lo[1]).max(1e-4),
        (hi[2] - lo[2]).max(1e-4),
    ];
    let max_span = span[0].max(span[1]).max(span[2]);
    let target_max = cfg.max_grid_dim.clamp(8, 32);
    let h = max_span / (target_max as f32);
    let align4 = |v: f32| -> usize {
        (((v / h).ceil() as usize).max(4).div_ceil(4) * 4).clamp(8, target_max)
    };
    let dims = [align4(span[0]), align4(span[1]), align4(span[2])];
    let origin = [
        0.5 * (lo[0] + hi[0]) - 0.5 * dims[0] as f32 * h,
        0.5 * (lo[1] + hi[1]) - 0.5 * dims[1] as f32 * h,
        0.5 * (lo[2] + hi[2]) - 0.5 * dims[2] as f32 * h,
    ];

    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut sigma_t = vec![0.0f64; n];
    let mut emission_rgb = vec![[0.0f64; 3]; n];
    let ext_scale = f64::from(cfg.extinction.max(0.0));

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let id = (k * ny + j) * nx + i;
                let wp = [
                    origin[0] + (i as f32 + 0.5) * h,
                    origin[1] + (j as f32 + 0.5) * h,
                    origin[2] + (k as f32 + 0.5) * h,
                ];
                sigma_t[id] = f64::from(density.sample_world(wp).max(0.0)) * ext_scale;
                if let Some(efn) = emission_fn {
                    let e = efn(wp);
                    emission_rgb[id] = [
                        f64::from(e[0].max(0.0)),
                        f64::from(e[1].max(0.0)),
                        f64::from(e[2].max(0.0)),
                    ];
                }
            }
        }
    }

    solve_volumetric_rc_dsa_grid(dims, origin, h, &sigma_t, &emission_rgb, cfg, accel)
}

/// Core 3D Volumetric RC-DSA solver over a dense uniform grid (`dims` must each be multiples of 4).
pub fn solve_volumetric_rc_dsa_grid(
    dims: [usize; 3],
    origin: [f32; 3],
    voxel_size: f32,
    sigma_t: &[f64],
    emission_rgb: &[[f64; 3]],
    cfg: &VolumetricRcDsaConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> VolumetricRcDsaResult {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    if n == 0 || sigma_t.len() != n || emission_rgb.len() != n {
        return VolumetricRcDsaResult::empty();
    }
    let h = f64::from(voxel_size.max(1e-6));
    let cell_vol = h * h * h;
    let void_floor = 1.0 / ((nx.max(ny).max(nz) as f64) * h).max(1e-6);
    let albedo = [
        f64::from(cfg.smoke_albedo[0].clamp(0.0, 1.0)),
        f64::from(cfg.smoke_albedo[1].clamp(0.0, 1.0)),
        f64::from(cfg.smoke_albedo[2].clamp(0.0, 1.0)),
    ];
    let g_aniso = f64::from(cfg.phase_g.clamp(-0.95, 0.95));
    let l_dir = normalize3_f64([
        f64::from(cfg.light_dir[0]),
        f64::from(cfg.light_dir[1]),
        f64::from(cfg.light_dir[2]),
    ]);
    let key_iso = [
        f64::from(cfg.light_radiance[0].max(0.0)) / (4.0 * std::f64::consts::PI),
        f64::from(cfg.light_radiance[1].max(0.0)) / (4.0 * std::f64::consts::PI),
        f64::from(cfg.light_radiance[2].max(0.0)) / (4.0 * std::f64::consts::PI),
    ];
    let has_key = key_iso[0] + key_iso[1] + key_iso[2] > 1e-12;
    let env_cfg = Rc3dEnv {
        sky: [
            f64::from(cfg.sky_ambient[0].max(0.0)),
            f64::from(cfg.sky_ambient[1].max(0.0)),
            f64::from(cfg.sky_ambient[2].max(0.0)),
        ],
        ground: [
            f64::from(cfg.ground_ambient[0].max(0.0)),
            f64::from(cfg.ground_ambient[1].max(0.0)),
            f64::from(cfg.ground_ambient[2].max(0.0)),
        ],
    };

    let max_reach = ((nx * nx + ny * ny + nz * nz) as f64).sqrt() + 2.0;
    let q_ext: Vec<[f64; 3]> = (0..n)
        .into_par_iter()
        .map(|id| {
            let mut q = emission_rgb[id];
            if has_key && sigma_t[id] > 1e-12 {
                let p0 = [
                    (id % nx) as f64 + 0.5,
                    ((id / nx) % ny) as f64 + 0.5,
                    (id / (nx * ny)) as f64 + 0.5,
                ];
                let p1 = [
                    p0[0] + max_reach * l_dir[0],
                    p0[1] + max_reach * l_dir[1],
                    p0[2] + max_reach * l_dir[2],
                ];
                let (_, trans, _) = trace_segment_3d_rgb(dims, h, sigma_t, &[], p0, p1, false);
                for c in 0..3 {
                    q[c] += sigma_t[id] * albedo[c] * key_iso[c] * trans;
                }
            }
            q
        })
        .collect();

    let dir_levels = build_rc3d_direction_levels();
    let sweep_rgb = |j_flat: &[f64], inc_ext: bool| -> Vec<f64> {
        let mut src = vec![[0.0f64; 3]; n];
        for i in 0..n {
            let st = sigma_t[i];
            for c in 0..3 {
                let ext = if inc_ext { q_ext[i][c] } else { 0.0 };
                src[i][c] = st * albedo[c] * j_flat[c * n + i] + ext;
            }
        }
        let j_rgb = rc3d_sweep_rgb(dims, h, sigma_t, &src, &dir_levels, env_cfg, inc_ext);
        let mut out = vec![0.0; 3 * n];
        for i in 0..n {
            out[i] = j_rgb[i][0];
            out[n + i] = j_rgb[i][1];
            out[2 * n + i] = j_rgb[i][2];
        }
        out
    };

    let j0 = sweep_rgb(&vec![0.0; 3 * n], true);

    let is_gray = (albedo[0] - albedo[1]).abs() < 1e-4 && (albedo[1] - albedo[2]).abs() < 1e-4;
    let build_ch_dsa = |w_ch: f64| -> (SparseSpdScalarSystem, ScalarSpdPreconditioner) {
        let sigma_a: Vec<f64> = sigma_t.iter().map(|&st| st * (1.0 - w_ch)).collect();
        let diff: Vec<f64> = sigma_t
            .iter()
            .map(|&st| 1.0 / (3.0 * (st * (1.0 - g_aniso * w_ch)).max(void_floor)))
            .collect();
        let sys = SparseSpdScalarSystem::build_grid_reaction_diffusion_3d(dims, h, &sigma_a, &diff);
        let pre = ScalarSpdPreconditioner::build(&sys, Some(dims), accel);
        (sys, pre)
    };
    let dsa_ch: Vec<(SparseSpdScalarSystem, ScalarSpdPreconditioner)> = if is_gray {
        vec![build_ch_dsa(albedo[0])]
    } else {
        vec![
            build_ch_dsa(albedo[0]),
            build_ch_dsa(albedo[1]),
            build_ch_dsa(albedo[2]),
        ]
    };
    let accel_used = dsa_ch.iter().any(|(_, p)| p.is_accelerated());

    let fg = solve_fgmres_dsa(
        3 * n,
        &j0,
        |v| {
            let tv = sweep_rgb(v, false);
            (0..(3 * n)).map(|i| v[i] - tv[i]).collect()
        },
        |r| {
            let mut out = vec![0.0; 3 * n];
            let mut rhs_c = vec![0.0; n];
            let mut delta_c = vec![0.0; n];
            for c in 0..3 {
                let (sys, pre) = if is_gray { &dsa_ch[0] } else { &dsa_ch[c] };
                let w_ch = albedo[c];
                for i in 0..n {
                    rhs_c[i] = sigma_t[i] * w_ch * cell_vol * r[c * n + i];
                }
                match cfg.dsa_mode {
                    DsaPrecondMode::OneVcycleDirect => {
                        if pre.is_accelerated() {
                            pre.apply(sys, &rhs_c, &mut delta_c);
                        } else {
                            solve_spd_scalar_pcg(sys, pre, &rhs_c, &mut delta_c, 1e-2, 32);
                        }
                    }
                    DsaPrecondMode::InexactPcg { max_iters, tol } => {
                        let iters = if pre.is_accelerated() {
                            max_iters
                        } else {
                            max_iters.max(32)
                        };
                        solve_spd_scalar_pcg(sys, pre, &rhs_c, &mut delta_c, tol, iters);
                    }
                }
                for i in 0..n {
                    out[c * n + i] = r[c * n + i] + delta_c[i];
                }
            }
            out
        },
        cfg.restart,
        cfg.max_sweeps.max(2),
        cfg.tol,
    );

    let mut j_sol = fg.x;
    let mut sweeps = fg.sweeps;
    if cfg.positivity_polish {
        for v in &mut j_sol {
            if *v < 0.0 || !v.is_finite() {
                *v = 0.0;
            }
        }
        j_sol = sweep_rgb(&j_sol, true);
        sweeps += 1;
    }

    let mut fluence_rgb = Vec::with_capacity(n);
    let mut radiative_heat_source = Vec::with_capacity(n);
    let four_pi = 4.0 * std::f64::consts::PI;
    for i in 0..n {
        let jr = j_sol[i].max(0.0);
        let jg = j_sol[n + i].max(0.0);
        let jb = j_sol[2 * n + i].max(0.0);
        fluence_rgb.push([jr as f32, jg as f32, jb as f32]);
        let st = sigma_t[i];
        let heat = four_pi
            * (((st * (1.0 - albedo[0]) * jr - emission_rgb[i][0])
                + (st * (1.0 - albedo[1]) * jg - emission_rgb[i][1])
                + (st * (1.0 - albedo[2]) * jb - emission_rgb[i][2]))
                / 3.0);
        radiative_heat_source.push(heat as f32);
    }

    VolumetricRcDsaResult {
        dims,
        origin,
        voxel_size,
        fluence_rgb,
        radiative_heat_source,
        sweeps,
        rel_res: fg.rel_res,
        accelerator_used: accel_used,
    }
}

#[derive(Clone, Copy)]
struct Rc3dEnv {
    sky: [f64; 3],
    ground: [f64; 3],
}

fn build_rc3d_direction_levels() -> [Vec<[f64; 3]>; 3] {
    fn emit_quad(u0: f64, v0: f64, span: f64, depth: usize, s: [f64; 3], out: &mut Vec<[f64; 3]>) {
        if depth == 0 {
            let cos_t = u0 + 0.5 * span;
            let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
            let phi = (v0 + 0.5 * span) * (0.5 * std::f64::consts::PI);
            out.push([
                s[0] * sin_t * phi.cos(),
                s[1] * cos_t,
                s[2] * sin_t * phi.sin(),
            ]);
        } else {
            let hs = 0.5 * span;
            emit_quad(u0, v0, hs, depth - 1, s, out);
            emit_quad(u0 + hs, v0, hs, depth - 1, s, out);
            emit_quad(u0, v0 + hs, hs, depth - 1, s, out);
            emit_quad(u0 + hs, v0 + hs, hs, depth - 1, s, out);
        }
    }
    let build = |level: usize| {
        let mut dirs = Vec::with_capacity(8 << (2 * level));
        for oct in 0..8usize {
            let s = [
                if (oct & 1) != 0 { 1.0 } else { -1.0 },
                if (oct & 2) != 0 { 1.0 } else { -1.0 },
                if (oct & 4) != 0 { 1.0 } else { -1.0 },
            ];
            emit_quad(0.0, 0.0, 1.0, level, s, &mut dirs);
        }
        dirs
    };
    [build(0), build(1), build(2)]
}

#[inline]
fn trace_segment_3d_rgb(
    dims: [usize; 3],
    h: f64,
    sigma_t: &[f64],
    total_src: &[[f64; 3]],
    p0: [f64; 3],
    p1: [f64; 3],
    accum_rgb: bool,
) -> ([f64; 3], f64, bool) {
    let [nx, ny, nz] = dims;
    let v = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let seg = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if seg <= 1e-12 {
        return ([0.0; 3], 1.0, false);
    }
    let d = [v[0] / seg, v[1] / seg, v[2] / seg];
    let lim = [nx as f64, ny as f64, nz as f64];

    let mut t_enter = 0.0;
    let mut t_exit = seg;
    let mut exited = false;
    for a in 0..3 {
        if d[a].abs() < 1e-14 {
            if p0[a] < 0.0 || p0[a] > lim[a] {
                return ([0.0; 3], 1.0, true);
            }
            continue;
        }
        let inv = 1.0 / d[a];
        let (t0, t1) = (-p0[a] * inv, (lim[a] - p0[a]) * inv);
        let (tmin, tmax) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
        if tmin > t_enter {
            t_enter = tmin;
        }
        if tmax < t_exit {
            t_exit = tmax;
            exited = true;
        }
        if t_enter > t_exit {
            return ([0.0; 3], 1.0, true);
        }
    }
    if t_exit <= t_enter + 1e-12 {
        return ([0.0; 3], 1.0, exited);
    }

    let s0 = t_enter + (1e-9_f64).min(0.25 * (t_exit - t_enter));
    let mut ix = ((p0[0] + d[0] * s0).floor() as isize).clamp(0, nx as isize - 1);
    let mut iy = ((p0[1] + d[1] * s0).floor() as isize).clamp(0, ny as isize - 1);
    let mut iz = ((p0[2] + d[2] * s0).floor() as isize).clamp(0, nz as isize - 1);
    let (sx, sy, sz): (isize, isize, isize) = (
        if d[0] > 0.0 { 1 } else { -1 },
        if d[1] > 0.0 { 1 } else { -1 },
        if d[2] > 0.0 { 1 } else { -1 },
    );
    let (tdx, tdy, tdz) = (
        if d[0].abs() > 1e-14 {
            1.0 / d[0].abs()
        } else {
            f64::INFINITY
        },
        if d[1].abs() > 1e-14 {
            1.0 / d[1].abs()
        } else {
            f64::INFINITY
        },
        if d[2].abs() > 1e-14 {
            1.0 / d[2].abs()
        } else {
            f64::INFINITY
        },
    );
    let mut tmx = if d[0].abs() > 1e-14 {
        ((if d[0] > 0.0 { ix + 1 } else { ix }) as f64 - p0[0]) / d[0]
    } else {
        f64::INFINITY
    };
    let mut tmy = if d[1].abs() > 1e-14 {
        ((if d[1] > 0.0 { iy + 1 } else { iy }) as f64 - p0[1]) / d[1]
    } else {
        f64::INFINITY
    };
    let mut tmz = if d[2].abs() > 1e-14 {
        ((if d[2] > 0.0 { iz + 1 } else { iz }) as f64 - p0[2]) / d[2]
    } else {
        f64::INFINITY
    };

    let mut t_cur = t_enter;
    let mut l_acc = [0.0f64; 3];
    let mut b_acc = 1.0;

    while t_cur < t_exit - 1e-12 {
        let t_next = tmx.min(tmy).min(tmz).min(t_exit);
        let ds_world = (t_next - t_cur).max(0.0) * h;
        if ds_world > 0.0 {
            let cid = ((iz as usize) * ny + (iy as usize)) * nx + (ix as usize);
            let st = sigma_t[cid];
            let dtau = st * ds_world;
            let (coeff, bs) = if dtau > 1e-5 {
                let b = (-dtau).exp();
                ((1.0 - b) / st, b)
            } else {
                let b = (1.0 - dtau + 0.5 * dtau * dtau).max(0.0);
                (ds_world * (1.0 - 0.5 * dtau), b)
            };
            if accum_rgb {
                let src = total_src[cid];
                let f = b_acc * coeff;
                l_acc[0] += f * src[0];
                l_acc[1] += f * src[1];
                l_acc[2] += f * src[2];
            }
            b_acc *= bs;
            if b_acc < 1e-12 {
                return (l_acc, 0.0, false);
            }
        }
        t_cur = t_next;
        if tmx <= tmy && tmx <= tmz {
            ix += sx;
            tmx += tdx;
        } else if tmy <= tmz {
            iy += sy;
            tmy += tdy;
        } else {
            iz += sz;
            tmz += tdz;
        }
        if ix < 0 || ix >= nx as isize || iy < 0 || iy >= ny as isize || iz < 0 || iz >= nz as isize
        {
            return (l_acc, b_acc, true);
        }
    }
    (l_acc, b_acc, exited)
}

fn rc3d_sweep_rgb(
    dims: [usize; 3],
    h: f64,
    sigma_t: &[f64],
    total_src: &[[f64; 3]],
    dir_levels: &[Vec<[f64; 3]>; 3],
    env_cfg: Rc3dEnv,
    include_env: bool,
) -> Vec<[f64; 3]> {
    let [nx, ny, nz] = dims;
    let t_starts = [0.0, 1.5, 6.0];
    let max_reach = ((nx * nx + ny * ny + nz * nz) as f64).sqrt() + 2.0;

    let mut upper_l: Vec<[f64; 3]> = Vec::new();
    let mut upper_b: Vec<f64> = Vec::new();
    let mut upper_dims = [0usize; 3];
    let mut upper_a = 0usize;
    let mut upper_sp = 0.0;
    let mut upper_t = 0.0;

    let env_for = |d: [f64; 3]| -> [f64; 3] {
        if !include_env {
            [0.0; 3]
        } else if d[1] >= 0.0 {
            env_cfg.sky
        } else {
            env_cfg.ground
        }
    };

    for c in (0..3usize).rev() {
        let sp = (1usize << c) as f64;
        let pd = [nx >> c, ny >> c, nz >> c];
        let np = pd[0] * pd[1] * pd[2];
        let a_n = dir_levels[c].len();
        let t0 = t_starts[c];
        let mut cur_l = vec![[0.0; 3]; np * a_n];
        let mut cur_b = vec![0.0; np * a_n];

        if c == 2 {
            let dirs = &dir_levels[2];
            cur_l
                .par_chunks_mut(a_n)
                .zip(cur_b.par_chunks_mut(a_n))
                .enumerate()
                .for_each(|(pid, (l_row, b_row))| {
                    let orig = [
                        ((pid % pd[0]) as f64 + 0.5) * sp,
                        (((pid / pd[0]) % pd[1]) as f64 + 0.5) * sp,
                        ((pid / (pd[0] * pd[1])) as f64 + 0.5) * sp,
                    ];
                    for a in 0..a_n {
                        let d = dirs[a];
                        let p0 = [
                            orig[0] + t0 * d[0],
                            orig[1] + t0 * d[1],
                            orig[2] + t0 * d[2],
                        ];
                        let p1 = [
                            orig[0] + max_reach * d[0],
                            orig[1] + max_reach * d[1],
                            orig[2] + max_reach * d[2],
                        ];
                        let (mut l_seg, b_seg, exited) =
                            trace_segment_3d_rgb(dims, h, sigma_t, total_src, p0, p1, true);
                        if exited && b_seg > 0.0 {
                            let env = env_for(d);
                            for ch in 0..3 {
                                l_seg[ch] += b_seg * env[ch];
                            }
                        }
                        l_row[a] = l_seg;
                        b_row[a] = b_seg;
                    }
                });
        } else {
            let child_dirs = &dir_levels[c + 1];
            cur_l
                .par_chunks_mut(a_n)
                .zip(cur_b.par_chunks_mut(a_n))
                .enumerate()
                .for_each(|(pid, (l_row, b_row))| {
                    let orig = [
                        ((pid % pd[0]) as f64 + 0.5) * sp,
                        (((pid / pd[0]) % pd[1]) as f64 + 0.5) * sp,
                        ((pid / (pd[0] * pd[1])) as f64 + 0.5) * sp,
                    ];
                    let (ux_f, uy_f, uz_f) = (
                        orig[0] / upper_sp - 0.5,
                        orig[1] / upper_sp - 0.5,
                        orig[2] / upper_sp - 0.5,
                    );
                    let ux0 = (ux_f.floor() as isize).clamp(0, upper_dims[0] as isize - 1);
                    let uy0 = (uy_f.floor() as isize).clamp(0, upper_dims[1] as isize - 1);
                    let uz0 = (uz_f.floor() as isize).clamp(0, upper_dims[2] as isize - 1);
                    let ux1 = (ux0 + 1).clamp(0, upper_dims[0] as isize - 1);
                    let uy1 = (uy0 + 1).clamp(0, upper_dims[1] as isize - 1);
                    let uz1 = (uz0 + 1).clamp(0, upper_dims[2] as isize - 1);
                    let fx = (ux_f - ux0 as f64).clamp(0.0, 1.0);
                    let fy = (uy_f - uy0 as f64).clamp(0.0, 1.0);
                    let fz = (uz_f - uz0 as f64).clamp(0.0, 1.0);
                    let xs = [(ux0 as usize, 1.0 - fx), (ux1 as usize, fx)];
                    let ys = [(uy0 as usize, 1.0 - fy), (uy1 as usize, fy)];
                    let zs = [(uz0 as usize, 1.0 - fz), (uz1 as usize, fz)];

                    for a in 0..a_n {
                        let mut l_avg = [0.0; 3];
                        let mut b_avg = 0.0;
                        for k in 0..4usize {
                            let ca = a * 4 + k;
                            let d = child_dirs[ca];
                            let p0 = [
                                orig[0] + t0 * d[0],
                                orig[1] + t0 * d[1],
                                orig[2] + t0 * d[2],
                            ];
                            let p1 = [
                                orig[0] + upper_t * d[0],
                                orig[1] + upper_t * d[1],
                                orig[2] + upper_t * d[2],
                            ];
                            let (l_seg, b_seg, exited) =
                                trace_segment_3d_rgb(dims, h, sigma_t, total_src, p0, p1, true);
                            let (l_far, b_far) = if exited {
                                (env_for(d), 0.0)
                            } else {
                                let mut lf = [0.0; 3];
                                let mut bf = 0.0;
                                for &(iz_u, wz) in &zs {
                                    for &(iy_u, wy) in &ys {
                                        for &(ix_u, wx) in &xs {
                                            let w = wx * wy * wz;
                                            let uid = ((iz_u * upper_dims[1] + iy_u)
                                                * upper_dims[0]
                                                + ix_u)
                                                * upper_a
                                                + ca;
                                            lf[0] += w * upper_l[uid][0];
                                            lf[1] += w * upper_l[uid][1];
                                            lf[2] += w * upper_l[uid][2];
                                            bf += w * upper_b[uid];
                                        }
                                    }
                                }
                                (lf, bf)
                            };
                            for ch in 0..3 {
                                l_avg[ch] += 0.25 * (l_seg[ch] + b_seg * l_far[ch]);
                            }
                            b_avg += 0.25 * b_seg * b_far;
                        }
                        l_row[a] = l_avg;
                        b_row[a] = b_avg;
                    }
                });
        }
        upper_l = cur_l;
        upper_b = cur_b;
        upper_dims = pd;
        upper_a = a_n;
        upper_sp = sp;
        upper_t = t0;
    }

    let n = nx * ny * nz;
    let a0 = dir_levels[0].len();
    let inv_a0 = 1.0 / (a0 as f64);
    (0..n)
        .map(|pid| {
            let mut s = [0.0; 3];
            for a in 0..a0 {
                let v = upper_l[pid * a0 + a];
                s[0] += v[0];
                s[1] += v[1];
                s[2] += v[2];
            }
            [s[0] * inv_a0, s[1] * inv_a0, s[2] * inv_a0]
        })
        .collect()
}

#[inline]
fn normalize3_f64(a: [f64; 3]) -> [f64; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if l > 1e-12 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::ZeroModelAccelerator;

    #[test]
    fn volumetric_rc_dsa_white_furnace_conserves_energy_and_positivity() {
        let dims = [8, 8, 8];
        let n = 8 * 8 * 8;
        let sigma_t = vec![24.0; n];
        let emission = vec![[0.0; 3]; n];
        let cfg = VolumetricRcDsaConfig {
            smoke_albedo: [1.0, 1.0, 1.0],
            phase_g: 0.0,
            light_radiance: [0.0; 3],
            sky_ambient: [1.0, 0.75, 0.5],
            ground_ambient: [1.0, 0.75, 0.5],
            tol: 1e-6,
            max_sweeps: 16,
            ..Default::default()
        };
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let res = solve_volumetric_rc_dsa_grid(
            dims,
            [0.0; 3],
            0.125,
            &sigma_t,
            &emission,
            &cfg,
            Some(&zero),
        );
        assert!(
            res.sweeps <= 10,
            "expected fast DSA convergence, got {}",
            res.sweeps
        );
        for (i, &j) in res.fluence_rgb.iter().enumerate() {
            assert!((j[0] - 1.0).abs() < 1e-4, "voxel {i} R={}", j[0]);
            assert!((j[1] - 0.75).abs() < 1e-4, "voxel {i} G={}", j[1]);
            assert!((j[2] - 0.5).abs() < 1e-4, "voxel {i} B={}", j[2]);
            assert!(res.radiative_heat_source[i].abs() < 1e-5);
        }
    }
}
