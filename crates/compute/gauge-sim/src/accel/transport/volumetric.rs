//! 3D Volumetric Radiance Cascades + Diffusion Synthetic Acceleration (RC-DSA) over sparse
//! $8^3$-blocked [`SparseVolume`] grids and dense uniform volumes.

use super::{
    solve_fgmres_dsa, solve_spd_scalar_pcg, PhysicsAccelerator, ScalarSpdPreconditioner,
    SparseSpdScalarSystem,
};
use gauge_geom::vdb::{SparseVolume, EMPTY_VOLUME_BLOCK, LEAF_DIM};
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
    /// What parts its cells, which no light is read across.
    pub walls: Option<VolumetricWalls>,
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
            walls: None,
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
        if self.fluence_rgb.is_empty() {
            return [0.0; 3];
        }
        self.blend(p, |cell| self.fluence_rgb[cell])
    }

    /// Trilinearly sample the coupled radiative heat source $-\nabla\cdot\mathbf{F}_{\text{rad}}$.
    pub fn sample_heat_source_trilinear(&self, p: [f32; 3]) -> f32 {
        if self.radiative_heat_source.is_empty() {
            return 0.0;
        }
        self.blend(p, |cell| [self.radiative_heat_source[cell]])[0]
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

/// Exact 2-point Generalized Gauss–Laguerre non-classical cell-averaged diffusivity factor
/// $\Phi_{\text{3D}}^{\text{clump}}(\tau_h, \beta) = \frac{w_-}{\lambda_-^2}\Phi_{\text{3D}}(\lambda_- \tau_h) + \frac{w_+}{\lambda_+^2}\Phi_{\text{3D}}(\lambda_+ \tau_h)$,
/// matching Larsen–Vasques non-classical diffusion $\chi_{\text{clump}}(\beta) = \frac{1 + 4\beta}{1 + \beta}$
/// in the thin-cell limit and restoring uniform RC-DSA spectral contraction across $\beta \in [0, 2]$.
#[inline]
pub(crate) fn phi_cell_factor_3d_clumped(tau_h: f64, beta: f64) -> f64 {
    let b = beta.clamp(0.0, 2.0);
    if b <= 1e-6 {
        return phi_cell_factor_3d(tau_h);
    }
    let disc = (b * (1.0 + b)).sqrt();
    let lam_p = 1.0 + b + disc;
    let lam_m = (1.0 + b) / lam_p;
    let r = (b / (1.0 + b)).sqrt();
    let w_m = 0.5 + 0.5 * r;
    let w_p = 0.5 - 0.5 * r;
    let term_m = (w_m / (lam_m * lam_m)) * phi_cell_factor_3d(lam_m * tau_h);
    let term_p = (w_p / (lam_p * lam_p)) * phi_cell_factor_3d(lam_p * tau_h);
    (term_m + term_p).clamp(1e-12, 3.6)
}

#[inline]
fn transport_corrected_params(albedo: [f64; 3], g_aniso: f64) -> (f64, [f64; 3]) {
    let w_mean = (albedo[0] + albedo[1] + albedo[2]) / 3.0;
    let w_min = albedo[0].min(albedo[1]).min(albedo[2]);
    let g_eff = if g_aniso > 0.0 && w_mean > 1e-9 {
        g_aniso.min(0.95 * w_min / w_mean)
    } else {
        g_aniso
    };
    let tr_scale = (1.0 - g_eff * w_mean).max(0.05);
    let w_tr = [0, 1, 2].map(|c| (1.0 - (1.0 - albedo[c]) / tr_scale).clamp(0.0, 1.0));
    (tr_scale, w_tr)
}

/// Solve 3D multi-scattering Volumetric Radiance Cascades + GEODE DSA directly over a sparse
/// $8^3$-blocked [`SparseVolume`], resampling its active domain to a multiple-of-4 uniform grid.
pub fn solve_volumetric_rc_dsa(
    density: &SparseVolume,
    emission_fn: Option<&(dyn Fn([f32; 3]) -> [f32; 3] + Sync)>,
    cfg: &VolumetricRcDsaConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> VolumetricRcDsaResult {
    solve_volumetric_rc_dsa_clumped(density, emission_fn, None, None, cfg, accel, None)
}

/// Solve 3D multi-scattering Volumetric Radiance Cascades + GEODE DSA over a sparse [`SparseVolume`]
/// with optional Track 19 non-exponential optical clumping field $\beta(\mathbf{x}) \in [0, 2]$, and
/// the solid things `around` and in it. Light goes `on` where one is given, on as fine a grid as
/// it takes, and here where that has nothing to say.
pub fn solve_volumetric_rc_dsa_clumped(
    density: &SparseVolume,
    emission_fn: Option<&(dyn Fn([f32; 3]) -> [f32; 3] + Sync)>,
    clumping_fn: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
    around: Option<&VolumetricSurroundings<'_>>,
    cfg: &VolumetricRcDsaConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
    on: Option<&dyn VolumetricLightSolver>,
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
    let lo = [0, 1, 2].map(|a| density.origin[a] + bmin[a] as f32 * block_world);
    let hi = [0, 1, 2].map(|a| density.origin[a] + bmax[a] as f32 * block_world);
    let span = [0, 1, 2].map(|a| (hi[a] - lo[a]).max(1e-4));
    let max_span = span[0].max(span[1]).max(span[2]);
    let widest = on.map_or(32, |on| (on.widest() / 4 * 4).max(8));
    let target_max = cfg.max_grid_dim.clamp(8, widest);
    let h = max_span / (target_max as f32);
    let align4 = |v: f32| -> usize {
        (((v / h).ceil() as usize).max(4).div_ceil(4) * 4).clamp(8, target_max)
    };
    let dims = [align4(span[0]), align4(span[1]), align4(span[2])];
    let origin = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]) - 0.5 * dims[a] as f32 * h);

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
                    emission_rgb[id] = [0, 1, 2].map(|c| f64::from(e[c].max(0.0)));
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

    let walls = around.map(|around| VolumetricWalls::of(dims, origin, h, around));
    let input = VolumetricGridInput {
        dims,
        origin,
        voxel_size: h,
        sigma_t: &sigma_t,
        emission_rgb: &emission_rgb,
        clumping_beta: clumping_buf.as_deref(),
        walls: walls.as_ref(),
    };
    let Some(on) = on else {
        return solve_volumetric_rc_dsa_grid_clumped(&input, cfg, accel);
    };
    solve_volumetric_rc_dsa_grid_on(&input, cfg, on).unwrap_or_else(|| {
        solve_volumetric_rc_dsa_clumped(density, emission_fn, clumping_fn, around, cfg, accel, None)
    })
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
    /// What stands in and around it.
    pub walls: Option<&'a VolumetricWalls>,
}

impl<'a> VolumetricGridInput<'a> {
    fn walls_that_fit(&self) -> Option<&'a VolumetricWalls> {
        let n = self.sigma_t.len();
        self.walls
            .filter(|w| w.faces.len() == n && w.key.len() == n)
    }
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
            walls: None,
        },
        cfg,
        accel,
    )
}

/// How far light goes from the middle of a cell on the mean over the ways along the axes, until as
/// much is in the way as stops most of it, or out of the grid.
fn roams(field: &Rc3dField<'_>, id: usize) -> f64 {
    let far = |face: usize| {
        let (mut at, mut way) = (Some(id), 0.0);
        let (mut left, mut cells) = (1.0, 0.5);
        while let Some(cell) = at {
            let sigma = field.sigma_t[cell].max(0.0);
            let whole = cells * field.h;
            if sigma * whole >= left {
                return way + left / sigma;
            }
            way += whole;
            left -= sigma * whole;
            cells = 1.0;
            at = posed::beside(field.dims, cell, face);
        }
        way
    };
    (0..6).map(far).sum::<f64>() / 6.0
}

/// The diffusion close to what many scatterings do in `field`, of a channel that goes on `w_ch` of
/// the time.
fn diffusion_system(
    field: &Rc3dField<'_>,
    w_ch: f64,
    vef_weights: Option<&[[f64; 3]]>,
    barriers: Option<&[(usize, usize, f64, f64)]>,
) -> SparseSpdScalarSystem {
    let [nx, ny, nz] = field.dims;
    let n = nx * ny * nz;
    let h = field.h;
    if let Some(barriers) = barriers {
        return SparseSpdScalarSystem::build_grid_cayley_dirac_3d(
            field.dims,
            h,
            field.sigma_t,
            &vec![w_ch; n],
            field.clumping,
            barriers,
            super::PhysicsCouplingKind::ScalarFlux,
        );
    }
    let sigma_a: Vec<f64> = field.sigma_t.iter().map(|&st| st * (1.0 - w_ch)).collect();
    let diff_axes: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            // As far as light gets before something stops it, which in a gap is not far.
            let st_eff = field.sigma_t[i].max(1.0 / roams(field, i));
            let beta_i = field
                .clumping
                .map_or(0.0, |cb| f64::from(cb[i].clamp(0.0, 2.0)));
            // What a sweep spreads, and what `VolumetricSeep` adds where that is less than diffusion.
            let phi = phi_cell_factor_3d_clumped(st_eff * h, beta_i)
                .max(phi_cell_factor_3d_clumped(0.0, beta_i));
            let d0 = phi / (3.0 * st_eff);
            vef_weights.map_or([d0; 3], |v| v[i].map(|vw| d0 * vw))
        })
        .collect();
    let kind = if vef_weights.is_some() {
        super::PhysicsCouplingKind::RadiativeAniso
    } else {
        super::PhysicsCouplingKind::ScalarFlux
    };
    SparseSpdScalarSystem::build_grid_anisotropic_reaction_diffusion_3d(
        field.dims, h, &sigma_a, &diff_axes, 0.5, kind,
    )
}

struct VolumetricDsaChannels {
    is_gray: bool,
    cell_vol: f64,
    albedo_tr: [f64; 3],
    chans: Vec<(SparseSpdScalarSystem, ScalarSpdPreconditioner)>,
}

impl VolumetricDsaChannels {
    fn build(
        field: &Rc3dField<'_>,
        albedo_tr: [f64; 3],
        vef_weights: Option<&[[f64; 3]]>,
        barriers: Option<&[(usize, usize, f64, f64)]>,
        accel: Option<&Arc<dyn PhysicsAccelerator>>,
    ) -> Self {
        let h = field.h;
        let is_gray = (albedo_tr[0] - albedo_tr[1]).abs() < 1e-4
            && (albedo_tr[1] - albedo_tr[2]).abs() < 1e-4;
        let build_ch = |w_ch: f64| -> (SparseSpdScalarSystem, ScalarSpdPreconditioner) {
            let sys = diffusion_system(field, w_ch, vef_weights, barriers);
            let pre = ScalarSpdPreconditioner::build(&sys, Some(field.dims), accel);
            (sys, pre)
        };
        let chans = if is_gray {
            vec![build_ch(albedo_tr[0])]
        } else {
            vec![
                build_ch(albedo_tr[0]),
                build_ch(albedo_tr[1]),
                build_ch(albedo_tr[2]),
            ]
        };
        Self {
            is_gray,
            cell_vol: h * h * h,
            albedo_tr,
            chans,
        }
    }

    fn is_accelerated(&self) -> bool {
        self.chans.iter().any(|(_, p)| p.is_accelerated())
    }

    fn apply(&self, r: &[f64], sigma_tr: &[f64], dsa_mode: DsaPrecondMode) -> Vec<f64> {
        let n = sigma_tr.len();
        let mut out = vec![0.0; 3 * n];
        let mut rhs_c = vec![0.0; n];
        let mut delta_c = vec![0.0; n];
        for c in 0..3 {
            let (sys, pre) = if self.is_gray {
                &self.chans[0]
            } else {
                &self.chans[c]
            };
            let w_ch = self.albedo_tr[c];
            for i in 0..n {
                rhs_c[i] = sigma_tr[i] * w_ch * self.cell_vol * r[c * n + i];
            }
            match dsa_mode {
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
    }
}

/// Core 3D Volumetric RC-DSA solver with optional Track 19 per-cell non-exponential Gamma clumping
/// parameter $\beta_i \in [0, 2]$, transport-corrected Henyey–Greenstein anisotropy, and free
/// level-0 Eddington VEF/SMM preconditioning.
pub fn solve_volumetric_rc_dsa_grid_clumped(
    input: &VolumetricGridInput<'_>,
    cfg: &VolumetricRcDsaConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> VolumetricRcDsaResult {
    let Some(posed) = PosedVolume::of(input, cfg) else {
        return VolumetricRcDsaResult::empty();
    };
    let dims = input.dims;
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let (h, albedo_tr, env_cfg) = (posed.h, posed.albedo_tr, posed.env);
    let (sigma_tr, q_ext) = (&posed.sigma_tr, &posed.q_ext);
    let barriers = input.walls_that_fit().map(|w| w.barriers(dims));
    let void_floor = 1.0 / ((nx.max(ny).max(nz) as f64) * h).max(1e-6);

    let dir_levels = build_rc3d_direction_levels();
    let sweep_rgb = |j_flat: &[f64], inc_ext: bool| -> Vec<f64> {
        let mut src = vec![[0.0f64; 3]; n];
        for i in 0..n {
            let st = sigma_tr[i];
            for c in 0..3 {
                let ext = if inc_ext { q_ext[i][c] } else { 0.0 };
                src[i][c] = st * albedo_tr[c] * j_flat[c * n + i] + ext;
            }
        }
        let field = posed.field(input, &src);
        let j_rgb = rc3d_sweep_rgb(&field, &dir_levels, env_cfg, inc_ext, cfg.bilinear_fix);
        let mut out = vec![0.0; 3 * n];
        for i in 0..n {
            out[i] = j_rgb[i][0];
            out[n + i] = j_rgb[i][1];
            out[2 * n + i] = j_rgb[i][2];
        }
        if let Some(seep) = &posed.seep {
            seep.add(dims, Some(j_flat), inc_ext.then_some(env_cfg), &mut out);
        }
        out
    };

    // Initial formal sweep also extracts free level-0 discrete Eddington directional weights (zero extra rays).
    let (j0_rgb, edd_free) = {
        let field = posed.field(input, q_ext);
        rc3d_sweep_moments_rgb(&field, &dir_levels, env_cfg, true, cfg.bilinear_fix)
    };
    let mut j0 = vec![0.0; 3 * n];
    for i in 0..n {
        j0[i] = j0_rgb[i][0];
        j0[n + i] = j0_rgb[i][1];
        j0[2 * n + i] = j0_rgb[i][2];
    }
    if let Some(seep) = &posed.seep {
        seep.add(dims, None, Some(env_cfg), &mut j0);
    }

    // Track 16 / SMM: blend exact free level-0 RC angular Eddington pressure ratios with the
    // asymptotic Case/Milne streaming cap so thick diffusive interiors stay strictly isotropic
    // while voids, beams, and cloud edges get true transport anisotropy without FD gradient noise.
    let w_mean = (albedo_tr[0] + albedo_tr[1] + albedo_tr[2]) / 3.0;
    let vef_weights: Vec<[f64; 3]> = if cfg.use_vef_anisotropy {
        (0..n)
            .map(|id| {
                let st_eff = sigma_tr[id].max(void_floor);
                let stream_cap = (3.0f64 * (1.0 - w_mean).max(0.0))
                    .sqrt()
                    .max((-st_eff * h).exp())
                    .clamp(0.0, 0.92);
                let e = edd_free[id];
                [0, 1, 2].map(|a| (1.0 + stream_cap * (e[a] - 1.0)).clamp(0.25, 2.5))
            })
            .collect()
    } else {
        vec![[1.0; 3]; n]
    };

    let dsa = VolumetricDsaChannels::build(
        &posed.field(input, &[]),
        albedo_tr,
        cfg.use_vef_anisotropy.then_some(vef_weights.as_slice()),
        barriers.as_deref(),
        accel,
    );
    let accel_used = dsa.is_accelerated();

    let fg = solve_fgmres_dsa(
        3 * n,
        &j0,
        |v| {
            let tv = sweep_rgb(v, false);
            (0..(3 * n)).map(|i| v[i] - tv[i]).collect()
        },
        |r| dsa.apply(r, sigma_tr, cfg.dsa_mode),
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

    let light = |i: usize| [j_sol[i], j_sol[n + i], j_sol[2 * n + i]];
    posed.lit(input, light, sweeps, fg.rel_res, accel_used)
}

/// Track 17 — Single-shot 3D Volumetric Redheffer `(R, T)` Star-Product Cascade summing infinite
/// 1D/cone internal multiple scattering in a single sweep (`sweeps == 1`, zero outer iterations).
pub fn solve_volumetric_rc_redheffer_single_shot(
    input: &VolumetricGridInput<'_>,
    cfg: &VolumetricRcDsaConfig,
) -> VolumetricRcDsaResult {
    let [nx, ny, nz] = input.dims;
    let n = nx * ny * nz;
    if n == 0 || input.sigma_t.len() != n || input.emission_rgb.len() != n {
        return VolumetricRcDsaResult::empty();
    }
    let h = f64::from(input.voxel_size.max(1e-6));
    let albedo = [0, 1, 2].map(|c| f64::from(cfg.smoke_albedo[c].clamp(0.0, 1.0)));
    let (tr_scale, albedo_tr) =
        transport_corrected_params(albedo, f64::from(cfg.phase_g.clamp(-0.95, 0.95)));
    let sigma_tr: Vec<f64> = input.sigma_t.iter().map(|&st| st * tr_scale).collect();
    let env_cfg = Rc3dEnv {
        sky: [0, 1, 2].map(|c| f64::from(cfg.sky_ambient[c].max(0.0))),
        ground: [0, 1, 2].map(|c| f64::from(cfg.ground_ambient[c].max(0.0))),
    };
    let field = Rc3dField {
        dims: input.dims,
        h,
        sigma_t: &sigma_tr,
        clumping: input.clumping_beta.filter(|b| b.len() == n),
        walls: input.walls.map(|w| w.faces.as_slice()),
        total_src: input.emission_rgb,
    };
    let dir_levels = build_rc3d_direction_levels();
    let j_rgb = rc3d_redheffer_single_shot_rgb(&field, albedo_tr, &dir_levels, env_cfg);
    let four_pi = 4.0 * std::f64::consts::PI;
    let mut fluence_rgb = Vec::with_capacity(n);
    let mut radiative_heat_source = Vec::with_capacity(n);
    for i in 0..n {
        let j = [
            j_rgb[i][0].max(0.0),
            j_rgb[i][1].max(0.0),
            j_rgb[i][2].max(0.0),
        ];
        fluence_rgb.push([j[0] as f32, j[1] as f32, j[2] as f32]);
        let st = input.sigma_t[i];
        let heat = four_pi
            * (((st * (1.0 - albedo[0]) * j[0] - input.emission_rgb[i][0])
                + (st * (1.0 - albedo[1]) * j[1] - input.emission_rgb[i][1])
                + (st * (1.0 - albedo[2]) * j[2] - input.emission_rgb[i][2]))
                / 3.0);
        radiative_heat_source.push(heat as f32);
    }
    VolumetricRcDsaResult {
        dims: input.dims,
        origin: input.origin,
        voxel_size: input.voxel_size,
        fluence_rgb,
        radiative_heat_source,
        sweeps: 1,
        rel_res: 0.0,
        accelerator_used: false,
        walls: input.walls.cloned(),
    }
}

/// Phase D — Exact discrete Implicit Function Theorem adjoint sensitivities for 3D Volumetric
/// Radiance Cascades + GEODE DSA (solved in $O(1)$ memory with zero FGMRES trajectory taping).
#[derive(Clone, Debug)]
pub struct VolumetricRcAdjointResult {
    /// Adjoint fluence field $\lambda = (I - \mathcal{T}_{\text{RC}}^\top)^{-1} \partial\mathcal{L}/\partial J$.
    pub adjoint_lambda_rgb: Vec<[f64; 3]>,
    /// Exact sensitivity $\partial \mathcal{L} / \partial Q_i$ wrt volumetric emission density.
    pub grad_emission_rgb: Vec<[f64; 3]>,
    /// Exact sensitivity $\partial \mathcal{L} / \partial L_{\text{sky}}$ wrt upper hemisphere radiance.
    pub grad_sky_ambient: [f64; 3],
    /// Exact sensitivity $\partial \mathcal{L} / \partial L_{\text{ground}}$ wrt lower hemisphere radiance.
    pub grad_ground_ambient: [f64; 3],
    pub sweeps: usize,
    pub rel_res: f64,
    pub accelerator_used: bool,
}

/// Phase D — Solve the exact discrete IFT adjoint $(I - \mathcal{T}_{\text{RC}}^\top)\lambda = \partial\mathcal{L}/\partial J$
/// reusing the symmetric `GEODE` DSA preconditioner, then evaluate exact gradients wrt emission
/// and sky/ground environment lighting via one reverse-mode adjoint RC sweep.
pub fn solve_volumetric_rc_dsa_adjoint_ift(
    input: &VolumetricGridInput<'_>,
    loss_grad_fluence_rgb: &[[f64; 3]],
    cfg: &VolumetricRcDsaConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> VolumetricRcAdjointResult {
    let [nx, ny, nz] = input.dims;
    let n = nx * ny * nz;
    if n == 0 || input.sigma_t.len() != n || loss_grad_fluence_rgb.len() != n {
        return VolumetricRcAdjointResult {
            adjoint_lambda_rgb: Vec::new(),
            grad_emission_rgb: Vec::new(),
            grad_sky_ambient: [0.0; 3],
            grad_ground_ambient: [0.0; 3],
            sweeps: 0,
            rel_res: 0.0,
            accelerator_used: false,
        };
    }
    let h = f64::from(input.voxel_size.max(1e-6));
    let albedo = [0, 1, 2].map(|c| f64::from(cfg.smoke_albedo[c].clamp(0.0, 1.0)));
    let (tr_scale, albedo_tr) =
        transport_corrected_params(albedo, f64::from(cfg.phase_g.clamp(-0.95, 0.95)));
    let sigma_tr: Vec<f64> = input.sigma_t.iter().map(|&st| st * tr_scale).collect();
    let clumping = input.clumping_beta.filter(|b| b.len() == n);
    let field = Rc3dField {
        dims: input.dims,
        h,
        sigma_t: &sigma_tr,
        clumping,
        walls: input.walls.map(|w| w.faces.as_slice()),
        total_src: &[],
    };
    let barriers = input.walls.map(|w| w.barriers(input.dims));
    let dir_levels = build_rc3d_direction_levels();
    let dsa = VolumetricDsaChannels::build(&field, albedo_tr, None, barriers.as_deref(), accel);
    let accel_used = dsa.is_accelerated();
    let seep = VolumetricSeep::of(&field);
    // What goes to each cell's source, to its light past the sweep, to the sky and to the ground.
    let transposed = |mut adj_j: Vec<[f64; 3]>, env: bool| {
        let past = seep
            .as_ref()
            .map(|seep| seep.transposed(input.dims, &mut adj_j));
        let (src, sky, ground) =
            rc3d_sweep_adjoint_rgb(&field, &dir_levels, &adj_j, env, cfg.bilinear_fix);
        let Some((light, more_sky, more_ground)) = past else {
            return (src, vec![[0.0; 3]; n], sky, ground);
        };
        let sum = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|c| a[c] + b[c]);
        (src, light, sum(sky, more_sky), sum(ground, more_ground))
    };

    let mut rhs = vec![0.0; 3 * n];
    for i in 0..n {
        rhs[i] = loss_grad_fluence_rgb[i][0];
        rhs[n + i] = loss_grad_fluence_rgb[i][1];
        rhs[2 * n + i] = loss_grad_fluence_rgb[i][2];
    }
    let fg = solve_fgmres_dsa(
        3 * n,
        &rhs,
        |v| {
            let adj_j: Vec<[f64; 3]> = (0..n).map(|i| [v[i], v[n + i], v[2 * n + i]]).collect();
            let (adj_src, adj_light, _, _) = transposed(adj_j, false);
            let mut out = vec![0.0; 3 * n];
            for i in 0..n {
                let st = sigma_tr[i];
                for c in 0..3 {
                    out[c * n + i] =
                        v[c * n + i] - st * albedo_tr[c] * adj_src[i][c] - adj_light[i][c];
                }
            }
            out
        },
        |r| dsa.apply(r, &sigma_tr, cfg.dsa_mode),
        cfg.restart,
        cfg.max_sweeps.max(2),
        cfg.tol,
    );
    let lambda_rgb: Vec<[f64; 3]> = (0..n)
        .map(|i| [fg.x[i], fg.x[n + i], fg.x[2 * n + i]])
        .collect();
    let (grad_emission_rgb, _, grad_sky_ambient, grad_ground_ambient) =
        transposed(lambda_rgb.clone(), true);
    VolumetricRcAdjointResult {
        adjoint_lambda_rgb: lambda_rgb,
        grad_emission_rgb,
        grad_sky_ambient,
        grad_ground_ambient,
        sweeps: fg.sweeps + 1,
        rel_res: fg.rel_res,
        accelerator_used: accel_used,
    }
}

mod posed;
mod sweep;
mod walls;
use posed::PosedVolume;
pub use posed::{
    solve_volumetric_rc_dsa_grid_on, VolumetricLightProblem, VolumetricLightSolution,
    VolumetricLightSolver, VolumetricSeep, VolumetricStencil,
};
use sweep::{
    build_rc3d_direction_levels, rc3d_redheffer_single_shot_rgb, rc3d_sweep_adjoint_rgb,
    rc3d_sweep_moments_rgb, rc3d_sweep_rgb, Rc3dEnv, Rc3dField,
};
pub use walls::{VolumetricSurroundings, VolumetricWalls};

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
    use super::sweep::trace_segment_3d_rgb;
    use super::*;
    use crate::accel::ZeroModelAccelerator;

    /// The light in a cube of 8 cells each way, `total` deep, under an even sky or the sun.
    fn cube(total: f64, albedo: f32, sun: bool) -> VolumetricRcDsaResult {
        let sky = if sun { 0.0 } else { 1.0 };
        let cfg = VolumetricRcDsaConfig {
            smoke_albedo: [albedo; 3],
            phase_g: 0.0,
            light_dir: [0.3, 1.0, 0.2],
            light_radiance: [4.0 * std::f32::consts::PI * (1.0 - sky); 3],
            sky_ambient: [sky; 3],
            ground_ambient: [sky; 3],
            tol: 1e-5,
            max_sweeps: 12,
            ..Default::default()
        };
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let (sigma, dark) = (vec![total; 512], vec![[0.0; 3]; 512]);
        solve_volumetric_rc_dsa_grid([8; 3], [0.0; 3], 0.125, &sigma, &dark, &cfg, Some(&zero))
    }

    #[test]
    fn deep_white_smoke_is_lit_as_paths_through_it_say() {
        let mean = |lit: &VolumetricRcDsaResult| {
            lit.fluence_rgb.iter().map(|v| f64::from(v[0])).sum::<f64>() / 512.0
        };
        // By 3 million paths each, followed scattering by scattering.
        for (total, sun, paths) in [
            (40.0, false, 0.9009),
            (80.0, false, 0.7352),
            (160.0, false, 0.4930),
            (80.0, true, 0.6901),
            (160.0, true, 0.4658),
        ] {
            let lit = cube(total, 0.999, sun);
            let off = mean(&lit) / paths - 1.0;
            assert!(off.abs() < 0.13, "{total} deep, sun {sun}: off by {off:.3}");
            assert!(lit.sweeps <= 9 && lit.rel_res < 1e-5, "{}", lit.sweeps);
        }
        // White smoke under an even sky is as bright as the sky, however deep.
        for total in [400.0, 8000.0] {
            for light in cube(total, 1.0, false).fluence_rgb {
                assert!((light[0] - 1.0).abs() < 1e-3, "{total} deep: {}", light[0]);
            }
        }
    }

    #[test]
    fn smoke_in_clumps_with_gaps_between_is_solved() {
        let sigma: Vec<f64> = (0..4096u64)
            .map(|id| {
                let mixed = (id ^ (id >> 5)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                if mixed >> 63 == 0 {
                    40.0
                } else {
                    0.04
                }
            })
            .collect();
        let cfg = VolumetricRcDsaConfig {
            smoke_albedo: [0.9999; 3],
            phase_g: 0.0,
            tol: 1e-5,
            max_sweeps: 60,
            restart: 20,
            ..Default::default()
        };
        let dark = vec![[0.0; 3]; 4096];
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let lit =
            solve_volumetric_rc_dsa_grid([16; 3], [0.0; 3], 0.25, &sigma, &dark, &cfg, Some(&zero));
        assert!(lit.rel_res < 1e-5 && lit.sweeps <= 20, "{}", lit.sweeps);
    }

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
                walls: None,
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
                walls: None,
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
                walls: None,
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
                walls: None,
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
            walls: None,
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

    #[test]
    fn clumping_consistent_dsa_converges_fast_at_high_beta_and_albedo() {
        // Verify Larsen-Vasques chi_clump(beta) = (1 + 4*beta)/(1 + beta) thin-cell limit
        for &beta in &[0.0, 0.5, 1.0, 2.0] {
            let chi = phi_cell_factor_3d_clumped(1e-6, beta);
            let expected = (1.0 + 4.0 * beta) / (1.0 + beta);
            assert!(
                (chi - expected).abs() < 1e-4,
                "chi_clump({beta})={chi} != {expected}"
            );
        }

        // High-albedo, strongly clumped (beta=1.8) optically thick cloud: uncorrected DSA diverges
        // (rho ~ 1.8), whereas chi_clump-matched DSA must contract rapidly in <= 8 sweeps!
        let dims = [8, 8, 8];
        let n = 512;
        let sigma_t = vec![36.0; n];
        let mut emission = vec![[0.0; 3]; n];
        emission[(4 * 8 + 4) * 8 + 4] = [12.0, 8.0, 4.0];
        let beta = vec![1.8f32; n];
        let cfg = VolumetricRcDsaConfig {
            smoke_albedo: [0.99, 0.99, 0.99],
            phase_g: 0.6,
            light_radiance: [0.0; 3],
            sky_ambient: [0.0; 3],
            ground_ambient: [0.0; 3],
            tol: 1e-5,
            max_sweeps: 12,
            ..Default::default()
        };
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let res = solve_volumetric_rc_dsa_grid_clumped(
            &VolumetricGridInput {
                dims,
                origin: [0.0; 3],
                voxel_size: 0.25,
                sigma_t: &sigma_t,
                emission_rgb: &emission,
                clumping_beta: Some(&beta),
                walls: None,
            },
            &cfg,
            Some(&zero),
        );
        assert!(
            res.sweeps <= 8 && res.rel_res < 1e-4,
            "clumped HG RC-DSA must contract rapidly: sweeps={}, rel_res={:.3e}",
            res.sweeps,
            res.rel_res
        );
    }

    #[test]
    fn redheffer_single_shot_preserves_white_furnace_and_thick_cloud_energy() {
        let dims = [8, 8, 8];
        let n = 512;
        let sigma_t = vec![24.0; n];
        let emission = vec![[0.0; 3]; n];
        let cfg_wf = VolumetricRcDsaConfig {
            smoke_albedo: [1.0, 1.0, 1.0],
            phase_g: 0.0,
            light_radiance: [0.0; 3],
            sky_ambient: [1.0, 0.8, 0.6],
            ground_ambient: [1.0, 0.8, 0.6],
            ..Default::default()
        };
        let res_wf = solve_volumetric_rc_redheffer_single_shot(
            &VolumetricGridInput {
                dims,
                origin: [0.0; 3],
                voxel_size: 0.25,
                sigma_t: &sigma_t,
                emission_rgb: &emission,
                clumping_beta: None,
                walls: None,
            },
            &cfg_wf,
        );
        assert_eq!(res_wf.sweeps, 1);
        for (i, &j) in res_wf.fluence_rgb.iter().enumerate() {
            assert!(
                (j[0] - 1.0).abs() < 1e-5,
                "redheffer WF voxel {i} R={}",
                j[0]
            );
            assert!(
                (j[1] - 0.8).abs() < 1e-5,
                "redheffer WF voxel {i} G={}",
                j[1]
            );
            assert!(
                (j[2] - 0.6).abs() < 1e-5,
                "redheffer WF voxel {i} B={}",
                j[2]
            );
        }

        // Single-shot optically thick cloud (tau ~ 48 across box, varpi=0.99): 1-way ballistic RC
        // decays to ~exp(-24) ~ 0 at center, whereas Redheffer single-shot retains diffuse light!
        let cfg_thick = VolumetricRcDsaConfig {
            smoke_albedo: [0.99, 0.99, 0.99],
            sky_ambient: [2.0, 2.0, 2.0],
            ground_ambient: [0.0; 3],
            light_radiance: [0.0; 3],
            ..Default::default()
        };
        let res_rh = solve_volumetric_rc_redheffer_single_shot(
            &VolumetricGridInput {
                dims,
                origin: [0.0; 3],
                voxel_size: 0.25,
                sigma_t: &sigma_t,
                emission_rgb: &emission,
                clumping_beta: None,
                walls: None,
            },
            &cfg_thick,
        );
        let center = (4 * 8 + 4) * 8 + 4;
        assert!(
            res_rh.fluence_rgb[center][0] > 0.15,
            "Redheffer single-shot should preserve diffuse light inside thick cloud: got {}",
            res_rh.fluence_rgb[center][0]
        );
    }

    #[test]
    fn phase_d_volumetric_rc_adjoint_ift_matches_finite_differences() {
        let dims = [4, 4, 4];
        let n = 64;
        let h = 0.25;
        let sigma_t: Vec<f64> = (0..n).map(|i| 1.2 + 0.08 * ((i % 7) as f64)).collect();
        let beta: Vec<f32> = (0..n).map(|i| 0.3 + 0.1 * ((i % 5) as f32)).collect();
        let src_a: Vec<[f64; 3]> = (0..n)
            .map(|i| [0.5 + 0.03 * (i as f64), 0.2 + 0.01 * (i as f64), 0.1])
            .collect();
        let adj_y: Vec<[f64; 3]> = (0..n)
            .map(|i| [1.0 - 0.01 * (i as f64), 0.3 + 0.02 * ((i % 5) as f64), -0.4])
            .collect();

        // 1. Exact inner-product adjoint test: <y, S(src, env)> == <S^T(y), (src, env)>
        let dir_levels = build_rc3d_direction_levels();
        let env = Rc3dEnv {
            sky: [1.3, 0.9, 0.7],
            ground: [0.25, 0.2, 0.15],
        };
        for &bfix in &[false, true] {
            let field = Rc3dField {
                dims,
                h,
                sigma_t: &sigma_t,
                clumping: Some(&beta),
                walls: None,
                total_src: &src_a,
            };
            let fwd = rc3d_sweep_rgb(&field, &dir_levels, env, true, bfix);
            let (adj_src, adj_sky, adj_gnd) =
                rc3d_sweep_adjoint_rgb(&field, &dir_levels, &adj_y, true, bfix);
            let mut lhs = 0.0;
            let mut rhs = 0.0;
            for i in 0..n {
                for c in 0..3 {
                    lhs += adj_y[i][c] * fwd[i][c];
                    rhs += adj_src[i][c] * src_a[i][c];
                }
            }
            for c in 0..3 {
                rhs += adj_sky[c] * env.sky[c] + adj_gnd[c] * env.ground[c];
            }
            let rel_err = (lhs - rhs).abs() / lhs.abs().max(1e-12);
            assert!(
                rel_err < 1e-11,
                "discrete RC sweep adjoint mismatch (bilinear_fix={bfix}): lhs={lhs} rhs={rhs} rel={rel_err:.2e}"
            );
        }

        // In smoke so deep that light goes between its cells by diffusion alone, too.
        for deep in [1.0, 40.0] {
            let sigma_t: Vec<f64> = sigma_t.iter().map(|sigma| deep * sigma).collect();
            // 2. End-to-end IFT adjoint gradient check vs central finite differences on multi-scatter RC-DSA!
            let mut emission = vec![[0.05, 0.02, 0.01]; n];
            emission[(2 * 4 + 2) * 4 + 2] = [3.0, 1.5, 0.6];
            let cfg = VolumetricRcDsaConfig {
                smoke_albedo: [0.88, 0.82, 0.76],
                phase_g: 0.35,
                light_radiance: [0.0; 3],
                sky_ambient: [1.2, 0.9, 0.6],
                ground_ambient: [0.3, 0.25, 0.2],
                tol: 1e-11,
                max_sweeps: 60,
                restart: 30,
                positivity_polish: false,
                bilinear_fix: true,
                ..Default::default()
            };
            let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
            let weights: Vec<[f64; 3]> = (0..n)
                .map(|i| {
                    [
                        0.2 + 0.01 * ((i % 9) as f64),
                        0.4,
                        0.1 + 0.02 * ((i % 4) as f64),
                    ]
                })
                .collect();
            let eval_loss = |em: &[[f64; 3]], sky: [f32; 3]| -> f64 {
                let mut c2 = cfg.clone();
                c2.sky_ambient = sky;
                let r = solve_volumetric_rc_dsa_grid_clumped(
                    &VolumetricGridInput {
                        dims,
                        origin: [0.0; 3],
                        voxel_size: h as f32,
                        sigma_t: &sigma_t,
                        emission_rgb: em,
                        clumping_beta: Some(&beta),
                        walls: None,
                    },
                    &c2,
                    Some(&zero),
                );
                let mut s = 0.0;
                for i in 0..n {
                    for ch in 0..3 {
                        s += weights[i][ch] * f64::from(r.fluence_rgb[i][ch]);
                    }
                }
                s
            };
            let adj = solve_volumetric_rc_dsa_adjoint_ift(
                &VolumetricGridInput {
                    dims,
                    origin: [0.0; 3],
                    voxel_size: h as f32,
                    sigma_t: &sigma_t,
                    emission_rgb: &emission,
                    clumping_beta: Some(&beta),
                    walls: None,
                },
                &weights,
                &cfg,
                Some(&zero),
            );
            assert!(adj.rel_res < 1e-9);
            let eps = 1e-4;
            for &cell in &[5usize, 26, 42] {
                let mut ep = emission.clone();
                let mut em = emission.clone();
                ep[cell][0] += eps;
                em[cell][0] -= eps;
                let fd = (eval_loss(&ep, cfg.sky_ambient) - eval_loss(&em, cfg.sky_ambient))
                    / (2.0 * eps);
                let an = adj.grad_emission_rgb[cell][0];
                assert!(
                    (an - fd).abs() < 1e-3 * (1.0 + fd.abs()),
                    "IFT dL/dQ[{cell}] mismatch: analytic={an} fd={fd}"
                );
            }
            let mut sky_p = cfg.sky_ambient;
            let mut sky_m = cfg.sky_ambient;
            sky_p[1] += eps as f32;
            sky_m[1] -= eps as f32;
            let fd_sky = (eval_loss(&emission, sky_p) - eval_loss(&emission, sky_m))
                / (f64::from(sky_p[1]) - f64::from(sky_m[1]));
            let an_sky = adj.grad_sky_ambient[1];
            assert!(
                (an_sky - fd_sky).abs() < 2e-3 * (1.0 + fd_sky.abs()),
                "IFT dL/dSky[1] mismatch: analytic={an_sky} fd={fd_sky}"
            );
        }
    }
}
