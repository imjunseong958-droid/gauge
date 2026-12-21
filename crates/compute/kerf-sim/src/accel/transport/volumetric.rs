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
    /// Apply the Osborne–Sannikov Trilinear Fix (merge-then-interpolate across upper probe corners)
    /// to suppress parallax ringing around bright optically thick sources.
    #[serde(default = "default_true")]
    pub bilinear_fix: bool,
    /// Enable Track 16 Levermore $M_1$ Variable Eddington Factor directional diffusivity tensor
    /// (`PhysicsCouplingKind::RadiativeAniso`) in the DSA operator.
    #[serde(default = "default_true")]
    pub use_vef_anisotropy: bool,
}

fn default_true() -> bool {
    true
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
            bilinear_fix: true,
            use_vef_anisotropy: true,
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

/// Exact 3D angular-integrated discrete cell-centered moment-consistent diffusivity factor
/// $\Phi_{\text{3D}}(\tau_h) = 3 \int_0^1 \mu^2 \Phi_{\text{1D}}(\tau_h/\mu)\,d\mu$
/// where $\Phi_{\text{1D}}(\tau) = ((\tau/2)/\sinh(\tau/2))^2 \cosh(\tau/2)$, evaluated by
/// 4-point Gauss–Legendre quadrature over $\mu \in (0, 1]$ to eliminate thick-cell RC-DSA stalling.
#[inline]
pub(crate) fn phi_cell_factor_3d(tau_h: f64) -> f64 {
    const GL_MU: [f64; 4] = [
        0.069_431_844_202_973_71,
        0.330_009_478_207_571_87,
        0.669_990_521_792_428_1,
        0.930_568_155_797_026_3,
    ];
    const GL_W: [f64; 4] = [
        0.173_927_422_568_726_93,
        0.326_072_577_431_273_07,
        0.326_072_577_431_273_07,
        0.173_927_422_568_726_93,
    ];
    let t = tau_h.max(0.0);
    if t <= 1e-4 {
        return 1.0;
    }
    let mut sum = 0.0;
    for (&mu, &w) in GL_MU.iter().zip(&GL_W) {
        let x = 0.5 * t / mu;
        let phi1d = if x <= 1e-4 {
            1.0 + (x * x) / 6.0
        } else if x >= 40.0 {
            0.0
        } else {
            let r = x / x.sinh();
            r * r * x.cosh()
        };
        sum += w * (mu * mu) * phi1d;
    }
    (3.0 * sum).clamp(1e-12, 1.2)
}

/// Solve 3D multi-scattering Volumetric Radiance Cascades + GEODE DSA directly over a sparse
/// $8^3$-blocked [`SparseVolume`], resampling its active domain to a multiple-of-4 uniform grid.
pub fn solve_volumetric_rc_dsa(
    density: &SparseVolume,
    emission_fn: Option<&(dyn Fn([f32; 3]) -> [f32; 3] + Sync)>,
    cfg: &VolumetricRcDsaConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> VolumetricRcDsaResult {
    solve_volumetric_rc_dsa_clumped(density, emission_fn, None, cfg, accel)
}

/// Solve 3D multi-scattering Volumetric Radiance Cascades + GEODE DSA over a sparse [`SparseVolume`]
/// with optional Track 19 non-exponential optical clumping field $\beta(\mathbf{x}) \in [0, 2]$.
pub fn solve_volumetric_rc_dsa_clumped(
    density: &SparseVolume,
    emission_fn: Option<&(dyn Fn([f32; 3]) -> [f32; 3] + Sync)>,
    clumping_fn: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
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
    let mut clumping_buf = clumping_fn.map(|_| vec![0.0f32; n]);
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
                if let (Some(cfn), Some(cb)) = (clumping_fn, clumping_buf.as_mut()) {
                    let b = cfn(wp);
                    cb[id] = if b.is_finite() {
                        b.clamp(0.0, 2.0)
                    } else {
                        0.0
                    };
                }
            }
        }
    }

    solve_volumetric_rc_dsa_grid_clumped(
        &VolumetricGridInput {
            dims,
            origin,
            voxel_size: h,
            sigma_t: &sigma_t,
            emission_rgb: &emission_rgb,
            clumping_beta: clumping_buf.as_deref(),
        },
        cfg,
        accel,
    )
}

/// Borrowed 3D dense grid fields for [`solve_volumetric_rc_dsa_grid_clumped`].
#[derive(Clone, Copy, Debug)]
pub struct VolumetricGridInput<'a> {
    pub dims: [usize; 3],
    pub origin: [f32; 3],
    pub voxel_size: f32,
    pub sigma_t: &'a [f64],
    pub emission_rgb: &'a [[f64; 3]],
    /// Optional Track 19 per-cell non-exponential Gamma clumping $\beta_i \in [0, 2]$.
    pub clumping_beta: Option<&'a [f32]>,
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
    solve_volumetric_rc_dsa_grid_clumped(
        &VolumetricGridInput {
            dims,
            origin,
            voxel_size,
            sigma_t,
            emission_rgb,
            clumping_beta: None,
        },
        cfg,
        accel,
    )
}

/// Core 3D Volumetric RC-DSA solver with optional Track 19 per-cell non-exponential Gamma clumping
/// parameter $\beta_i \in [0, 2]$ (from `GEODE 0003` Metriplectic SGS), integrated via
/// semigroup-invariant 2-point Generalized Gauss–Laguerre quadrature over correlated optical depth.
pub fn solve_volumetric_rc_dsa_grid_clumped(
    input: &VolumetricGridInput<'_>,
    cfg: &VolumetricRcDsaConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> VolumetricRcDsaResult {
    let dims = input.dims;
    let origin = input.origin;
    let voxel_size = input.voxel_size;
    let sigma_t = input.sigma_t;
    let emission_rgb = input.emission_rgb;
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    if n == 0 || sigma_t.len() != n || emission_rgb.len() != n {
        return VolumetricRcDsaResult::empty();
    }
    let clumping = input.clumping_beta.filter(|b| b.len() == n);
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
    let shadow_field = Rc3dField {
        dims,
        h,
        sigma_t,
        clumping,
        total_src: &[],
    };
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
                let (_, trans, _) = trace_segment_3d_rgb(&shadow_field, p0, p1, false);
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
        let field = Rc3dField {
            dims,
            h,
            sigma_t,
            clumping,
            total_src: &src,
        };
        let j_rgb = rc3d_sweep_rgb(&field, &dir_levels, env_cfg, inc_ext, cfg.bilinear_fix);
        let mut out = vec![0.0; 3 * n];
        for i in 0..n {
            out[i] = j_rgb[i][0];
            out[n + i] = j_rgb[i][1];
            out[2 * n + i] = j_rgb[i][2];
        }
        out
    };

    let j0 = sweep_rgb(&vec![0.0; 3 * n], true);

    // Track 16: estimate Levermore M1 Variable Eddington Factor directional tensor axes from j0,
    // bounded by the asymptotic Case/Milne streaming cap so optically thick diffusive interiors
    // (varpi -> 1, tau_h >> 1) stay isotropic while voids/edges/beams get full VEF anisotropy.
    let w_mean = (albedo[0] + albedo[1] + albedo[2]) / 3.0;
    let vef_weights: Vec<[f64; 3]> = if cfg.use_vef_anisotropy {
        let j_luma: Vec<f64> = (0..n)
            .map(|i| (j0[i] + j0[n + i] + j0[2 * n + i]).max(0.0) / 3.0)
            .collect();
        (0..n)
            .map(|id| {
                let (ix, iy, iz) = (id % nx, (id / nx) % ny, id / (nx * ny));
                let gx = (j_luma[(iz * ny + iy) * nx + (ix + 1).min(nx - 1)]
                    - j_luma[(iz * ny + iy) * nx + ix.saturating_sub(1)])
                    / (2.0 * h);
                let gy = (j_luma[(iz * ny + (iy + 1).min(ny - 1)) * nx + ix]
                    - j_luma[(iz * ny + iy.saturating_sub(1)) * nx + ix])
                    / (2.0 * h);
                let gz = (j_luma[((iz + 1).min(nz - 1) * ny + iy) * nx + ix]
                    - j_luma[(iz.saturating_sub(1) * ny + iy) * nx + ix])
                    / (2.0 * h);
                let gnorm = (gx * gx + gy * gy + gz * gz).sqrt();
                let st_eff = sigma_t[id].max(void_floor);
                let stream_cap = (3.0 * (1.0 - w_mean).max(0.0))
                    .sqrt()
                    .max((-st_eff * h).exp())
                    .clamp(0.0, 0.92);
                let f_mag = (gnorm / (3.0 * st_eff * j_luma[id].max(1e-9))).clamp(0.0, stream_cap);
                let chi = (3.0 + 4.0 * f_mag * f_mag)
                    / (5.0 + 2.0 * (4.0 - 3.0 * f_mag * f_mag).max(0.0).sqrt());
                let iso_w = 1.5 * (1.0 - chi);
                let dir_w = 1.5 * (3.0 * chi - 1.0);
                let f_hat = if gnorm > 1e-12 {
                    [gx / gnorm, gy / gnorm, gz / gnorm]
                } else {
                    l_dir
                };
                [
                    (iso_w + dir_w * f_hat[0] * f_hat[0]).clamp(0.25, 2.5),
                    (iso_w + dir_w * f_hat[1] * f_hat[1]).clamp(0.25, 2.5),
                    (iso_w + dir_w * f_hat[2] * f_hat[2]).clamp(0.25, 2.5),
                ]
            })
            .collect()
    } else {
        vec![[1.0; 3]; n]
    };

    let is_gray = (albedo[0] - albedo[1]).abs() < 1e-4 && (albedo[1] - albedo[2]).abs() < 1e-4;
    let build_ch_dsa = |w_ch: f64| -> (SparseSpdScalarSystem, ScalarSpdPreconditioner) {
        let sigma_a: Vec<f64> = sigma_t.iter().map(|&st| st * (1.0 - w_ch)).collect();
        let diff_axes: Vec<[f64; 3]> = (0..n)
            .map(|i| {
                let st_tr = (sigma_t[i] * (1.0 - g_aniso * w_ch)).max(void_floor);
                // Exact 3D angular-integrated Phi_3D(tau_h) eliminates thick-cell DSA stalling.
                let phi = phi_cell_factor_3d(st_tr * h);
                let d0 = phi / (3.0 * st_tr);
                let vw = vef_weights[i];
                [d0 * vw[0], d0 * vw[1], d0 * vw[2]]
            })
            .collect();
        let kind = if cfg.use_vef_anisotropy {
            super::PhysicsCouplingKind::RadiativeAniso
        } else {
            super::PhysicsCouplingKind::ScalarFlux
        };
        let sys = SparseSpdScalarSystem::build_grid_anisotropic_reaction_diffusion_3d(
            dims, h, &sigma_a, &diff_axes, 0.5, kind,
        );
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

mod sweep;
use sweep::{
    build_rc3d_direction_levels, rc3d_sweep_rgb, trace_segment_3d_rgb, Rc3dEnv, Rc3dField,
};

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
            "expected fast Phi-DSA convergence, got {}",
            res.sweeps
        );
        for (i, &j) in res.fluence_rgb.iter().enumerate() {
            assert!((j[0] - 1.0).abs() < 1e-4, "voxel {i} R={}", j[0]);
            assert!((j[1] - 0.75).abs() < 1e-4, "voxel {i} G={}", j[1]);
            assert!((j[2] - 0.5).abs() < 1e-4, "voxel {i} B={}", j[2]);
            assert!(res.radiative_heat_source[i].abs() < 1e-5);
        }

        // Track 19: Non-exponential Gamma clumping ALSO preserves exact white-furnace conservation!
        let beta = vec![0.8f32; n];
        let res_c = solve_volumetric_rc_dsa_grid_clumped(
            &VolumetricGridInput {
                dims,
                origin: [0.0; 3],
                voxel_size: 0.125,
                sigma_t: &sigma_t,
                emission_rgb: &emission,
                clumping_beta: Some(&beta),
            },
            &cfg,
            Some(&zero),
        );
        for (i, &j) in res_c.fluence_rgb.iter().enumerate() {
            assert!((j[0] - 1.0).abs() < 1e-4, "clumped voxel {i} R={}", j[0]);
            assert!((j[1] - 0.75).abs() < 1e-4, "clumped voxel {i} G={}", j[1]);
        }
    }

    #[test]
    fn phi_cell_dsa_converges_fast_in_thick_cell_limit_and_clumping_obeys_jensen() {
        let dims = [8, 8, 8];
        let n = 8 * 8 * 8;
        // Optically thick per-cell regime: tau_h = 80 * 0.5 = 40 >> 1!
        let sigma_t = vec![80.0; n];
        let mut emission = vec![[0.0; 3]; n];
        emission[(4 * 8 + 4) * 8 + 4] = [10.0, 10.0, 10.0];
        let cfg = VolumetricRcDsaConfig {
            smoke_albedo: [0.99, 0.99, 0.99],
            phase_g: 0.0,
            light_radiance: [0.0; 3],
            sky_ambient: [0.0; 3],
            ground_ambient: [0.0; 3],
            tol: 1e-5,
            max_sweeps: 12,
            ..Default::default()
        };
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let res = solve_volumetric_rc_dsa_grid(
            dims,
            [0.0; 3],
            0.5,
            &sigma_t,
            &emission,
            &cfg,
            Some(&zero),
        );
        assert!(
            res.sweeps <= 6 && res.rel_res < 1e-4,
            "thick-cell Phi-DSA should converge rapidly: sweeps={}, rel_res={:.3e}",
            res.sweeps,
            res.rel_res
        );

        // Jensen's inequality: clumped cloud transmits more directional sunlight than Beer-Lambert.
        let cfg_sun = VolumetricRcDsaConfig {
            smoke_albedo: [0.7, 0.7, 0.7],
            light_radiance: [10.0, 10.0, 10.0],
            sky_ambient: [0.0; 3],
            ground_ambient: [0.0; 3],
            ..Default::default()
        };
        let sigma_cloud = vec![6.0; n];
        let zero_em = vec![[0.0; 3]; n];
        let r_beer = solve_volumetric_rc_dsa_grid_clumped(
            &VolumetricGridInput {
                dims,
                origin: [0.0; 3],
                voxel_size: 0.25,
                sigma_t: &sigma_cloud,
                emission_rgb: &zero_em,
                clumping_beta: None,
            },
            &cfg_sun,
            Some(&zero),
        );
        let beta = vec![1.2f32; n];
        let r_clump = solve_volumetric_rc_dsa_grid_clumped(
            &VolumetricGridInput {
                dims,
                origin: [0.0; 3],
                voxel_size: 0.25,
                sigma_t: &sigma_cloud,
                emission_rgb: &zero_em,
                clumping_beta: Some(&beta),
            },
            &cfg_sun,
            Some(&zero),
        );
        let sum_beer: f64 = r_beer.fluence_rgb.iter().map(|v| f64::from(v[0])).sum();
        let sum_clump: f64 = r_clump.fluence_rgb.iter().map(|v| f64::from(v[0])).sum();
        assert!(
            sum_clump > sum_beer * 1.05,
            "clumped cloud should transmit more light (Jensen): clump={sum_clump:.4} vs beer={sum_beer:.4}"
        );
    }

    #[test]
    fn gamma_clumping_gauss_laguerre_is_semigroup_invariant_under_refinement() {
        // Uniform slab of physical thickness L = 2.0, sigma_t = 2.5 (tau = 5.0), beta = 1.2.
        // Subdividing along X into 4, 16, and 64 voxels MUST yield identical transmittance & radiance.
        let l_phys = 2.0f64;
        let sigma = 2.5f64;
        let beta = 1.2f32;
        let src_val = [1.5f64, 0.8, 0.3];

        let mut results = Vec::new();
        for &nx in &[4usize, 16, 64] {
            let h = l_phys / (nx as f64);
            let field = Rc3dField {
                dims: [nx, 1, 1],
                h,
                sigma_t: &vec![sigma; nx],
                clumping: Some(&vec![beta; nx]),
                total_src: &vec![src_val; nx],
            };
            let (l, b, exited) =
                trace_segment_3d_rgb(&field, [0.0, 0.5, 0.5], [nx as f64, 0.5, 0.5], true);
            assert!(exited);
            results.push((l, b));
        }

        // Compare against closed-form 2-point Generalized Gauss-Laguerre quadrature.
        let bf = f64::from(beta);
        let tau = sigma * l_phys;
        let disc = (bf * (1.0 + bf)).sqrt();
        let lam_p = 1.0 + bf + disc;
        let lam_m = (1.0 + bf) / lam_p;
        let ratio = (bf / (1.0 + bf)).sqrt();
        let w_m = 0.5 + 0.5 * ratio;
        let w_p = 0.5 - 0.5 * ratio;
        let expected_b = w_m * (-lam_m * tau).exp() + w_p * (-lam_p * tau).exp();
        let beer = (-tau).exp();
        assert!(
            expected_b > beer * 5.0,
            "GL2 clumping should strongly exceed Beer-Lambert"
        );

        let (l_ref, b_ref) = results[0];
        assert!(
            (b_ref - expected_b).abs() < 1e-12,
            "transmittance mismatch vs analytical GL2: got {b_ref}, expected {expected_b}"
        );
        for &(l, b) in &results[1..] {
            assert!(
                (b - b_ref).abs() < 1e-12,
                "semigroup violation under mesh refinement: b={b} vs ref={b_ref}"
            );
            for c in 0..3 {
                assert!(
                    (l[c] - l_ref[c]).abs() < 1e-12,
                    "radiance semigroup violation on ch {c}: {} vs {}",
                    l[c],
                    l_ref[c]
                );
            }
        }

        // Exact white-furnace conservation with spatially varying sigma_t(x) AND beta(x):
        // Q(x) = sigma_t(x) * J_env => L + b * J_env == J_env identically.
        let j_env = [1.0, 0.65, 0.4];
        let nx = 16usize;
        let sigma_var: Vec<f64> = (0..nx).map(|i| 0.5 + 0.4 * (i as f64)).collect();
        let beta_var: Vec<f32> = (0..nx).map(|i| ((i % 5) as f32) * 0.45).collect();
        let src_wf: Vec<[f64; 3]> = sigma_var
            .iter()
            .map(|&s| [s * j_env[0], s * j_env[1], s * j_env[2]])
            .collect();
        let field_wf = Rc3dField {
            dims: [nx, 1, 1],
            h: 0.15,
            sigma_t: &sigma_var,
            clumping: Some(&beta_var),
            total_src: &src_wf,
        };
        let (l_wf, b_wf, exited) =
            trace_segment_3d_rgb(&field_wf, [0.0, 0.5, 0.5], [nx as f64, 0.5, 0.5], true);
        assert!(exited);
        for c in 0..3 {
            let total = l_wf[c] + b_wf * j_env[c];
            assert!(
                (total - j_env[c]).abs() < 1e-12,
                "inhomogeneous clumped white-furnace failed on ch {c}: {total} vs {}",
                j_env[c]
            );
        }
    }
}
