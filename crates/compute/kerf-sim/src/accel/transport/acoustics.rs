//! Track 23 — 3D Coupled Multi-Room Acoustic Energy Diffusion PDE (`PhysicsCouplingKind::AcousticFlux`).
//!
//! Solves the 3-band (`[250 Hz, 1 kHz, 4 kHz]`) diffuse acoustic energy density equation
//! $$\left(\sigma_{\text{air},b} c + \frac{1}{\Delta t}\right) w_b - \nabla\cdot\!\left(D_{\text{ac}}\nabla w_b\right) = Q_b$$
//! with Eyring mixed-absorption wall boundaries and arbitrary multi-room aperture / doorway
//! coupling (`wall_transmission` across partitions), automatically preconditioned by `GEODE 0003`
//! via Track 21's native 1-DOF Grade-0 Adaptive RG fast path.

use super::{
    solve_spd_scalar_pcg, PhysicsAccelerator, PhysicsCouplingKind, ScalarSpdPreconditioner,
    SparseSpdScalarSystem,
};
use crate::accel::ZeroModelAccelerator;
use kerf_geom::acoustics::{
    solve_acoustic_transfer_with_cascade, AcousticEmitter, AcousticListener, AcousticMaterial,
    AcousticRadianceCascadeConfig, AcousticScene, AcousticTransfer, LateDecaySlope,
    LateReverbEstimate,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Configuration for 3D multi-room acoustic energy diffusion solves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticDiffusionConfig {
    /// Speed of sound in air (m/s, default `343.0`).
    pub speed_of_sound: f64,
    /// Room mean free path $\bar{\ell} = 4V/S$ (m) governing $D = \bar{\ell} c / 3$.
    pub mean_free_path_m: f64,
    /// Volumetric air attenuation coefficients `[low, mid, high]` ($\text{m}^{-1}$).
    pub air_absorption_per_m: [f64; 3],
    /// Outer boundary Eyring absorption fraction `[low, mid, high]` in `(0, 1)`.
    pub boundary_absorption: [f64; 3],
    /// Optional backward-Euler timestep $\Delta t$ (s); `None` solves steady-state equilibrium.
    pub transient_dt: Option<f64>,
    pub tol: f64,
    pub max_iters: usize,
}

impl Default for AcousticDiffusionConfig {
    fn default() -> Self {
        Self {
            speed_of_sound: 343.0,
            mean_free_path_m: 2.4,
            air_absorption_per_m: [2.3e-4, 9.2e-4, 5.7e-3],
            boundary_absorption: [0.12, 0.16, 0.24],
            transient_dt: None,
            tol: 1e-6,
            max_iters: 160,
        }
    }
}

/// Solved 3-band reverberant acoustic energy density field $w_b(\mathbf{x})$ ($\text{J}/\text{m}^3$)
/// and coupled multi-room decay metrics.
#[derive(Clone, Debug)]
pub struct AcousticDiffusionResult {
    pub dims: [usize; 3],
    pub origin: [f32; 3],
    pub voxel_size: f32,
    /// Per-voxel 3-band acoustic energy density `[low, mid, high]` ($\ge 0$).
    pub energy_density_bands: Vec<[f32; 3]>,
    /// Per-voxel broadband reverberant SPL (dB re $10^{-12}\,\text{W}/\text{m}^2$).
    pub spl_db: Vec<f32>,
    /// Effective 3-band reverberation time $RT_{60}$ (s) estimated from total energy / injected power.
    pub rt60_bands: [f64; 3],
    pub total_pcg_iters: usize,
    pub max_rel_res: f64,
    pub accelerator_used: bool,
}

impl AcousticDiffusionResult {
    pub fn empty() -> Self {
        Self {
            dims: [0, 0, 0],
            origin: [0.0; 3],
            voxel_size: 1.0,
            energy_density_bands: Vec::new(),
            spl_db: Vec::new(),
            rt60_bands: [0.0; 3],
            total_pcg_iters: 0,
            max_rel_res: 0.0,
            accelerator_used: false,
        }
    }

    /// Trilinearly sample the solved 3-band acoustic energy density at world coordinate `p`.
    pub fn sample_energy_trilinear(&self, p: [f32; 3]) -> [f32; 3] {
        let [nx, ny, nz] = self.dims;
        if nx == 0 || ny == 0 || nz == 0 || self.energy_density_bands.is_empty() {
            return [0.0; 3];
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
        let xs = [(x0 as usize, 1.0 - tx), (x1 as usize, tx)];
        let ys = [(y0 as usize, 1.0 - ty), (y1 as usize, ty)];
        let zs = [(z0 as usize, 1.0 - tz), (z1 as usize, tz)];
        let mut out = [0.0f32; 3];
        for &(iz, wz) in &zs {
            for &(iy, wy) in &ys {
                for &(ix, wx) in &xs {
                    let w = wx * wy * wz;
                    let v = self.energy_density_bands[(iz * ny + iy) * nx + ix];
                    for b in 0..3 {
                        out[b] += w * v[b];
                    }
                }
            }
        }
        out
    }
}

/// Borrowed 3D acoustic room grid fields for [`solve_multiroom_acoustic_diffusion`].
#[derive(Clone, Copy, Debug)]
pub struct AcousticRoomGrid<'a> {
    pub dims: [usize; 3],
    pub origin: [f32; 3],
    pub voxel_size: f32,
    /// Per-cell transmission factor in `(0, 1]` (`1.0` = open air/doorway, `1e-3` = partition wall).
    pub per_cell_transmission: &'a [f32],
    /// Per-cell injected acoustic source power `[low, mid, high]` (Watts).
    pub source_power_bands: &'a [[f64; 3]],
    /// Optional previous timestep 3-band energy density for transient backward-Euler solves.
    pub prev_energy_bands: Option<&'a [[f32; 3]]>,
}

/// Solve 3D coupled multi-room acoustic energy diffusion across rooms, doorways, and semi-porous
/// partition walls.
pub fn solve_multiroom_acoustic_diffusion(
    grid: &AcousticRoomGrid<'_>,
    cfg: &AcousticDiffusionConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> AcousticDiffusionResult {
    let dims = grid.dims;
    let origin = grid.origin;
    let voxel_size = grid.voxel_size;
    let per_cell_transmission = grid.per_cell_transmission;
    let source_power_bands = grid.source_power_bands;
    let prev_energy_bands = grid.prev_energy_bands;
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    if n == 0 || per_cell_transmission.len() != n || source_power_bands.len() != n {
        return AcousticDiffusionResult::empty();
    }
    let h = f64::from(voxel_size.max(1e-4));
    let cell_vol = h * h * h;
    let c_sound = cfg.speed_of_sound.max(50.0);
    let d_open = (cfg.mean_free_path_m.max(h) * c_sound) / 3.0;
    let inv_dt = cfg
        .transient_dt
        .filter(|&dt| dt.is_finite() && dt > 1e-9)
        .map_or(0.0, |dt| 1.0 / dt);

    let mut energy_density_bands = vec![[0.0f32; 3]; n];
    let mut rt60_bands = [0.0f64; 3];
    let mut total_pcg_iters = 0usize;
    let mut max_rel_res = 0.0f64;
    let mut accelerator_used = false;

    let diff_axes: Vec<[f64; 3]> = per_cell_transmission
        .iter()
        .map(|&tr| {
            let d = d_open * f64::from(tr.clamp(1e-5, 1.0));
            [d, d, d]
        })
        .collect();

    for band in 0..3 {
        let sigma_air = cfg.air_absorption_per_m[band].max(0.0) * c_sound + inv_dt;
        let alpha_wall = cfg.boundary_absorption[band].clamp(0.01, 0.99);
        // Modified Eyring boundary exchange coefficient h_b = c * alpha / (2 * (2 - alpha)).
        let bnd_alpha = c_sound * alpha_wall / (2.0 * (2.0 - alpha_wall));
        let sigma_a = vec![sigma_air; n];
        let sys = SparseSpdScalarSystem::build_grid_anisotropic_reaction_diffusion_3d(
            dims,
            h,
            &sigma_a,
            &diff_axes,
            bnd_alpha,
            PhysicsCouplingKind::AcousticFlux,
        );
        let pre = ScalarSpdPreconditioner::build(&sys, Some(dims), accel);
        let mut rhs = vec![0.0f64; n];
        let mut total_power = 0.0f64;
        for i in 0..n {
            let p_in = source_power_bands[i][band].max(0.0);
            total_power += p_in;
            let prev = prev_energy_bands
                .and_then(|pe| pe.get(i))
                .map_or(0.0, |v| f64::from(v[band].max(0.0)));
            rhs[i] = p_in + inv_dt * cell_vol * prev;
        }
        let mut sol = vec![0.0f64; n];
        let rep = solve_spd_scalar_pcg(&sys, &pre, &rhs, &mut sol, cfg.tol, cfg.max_iters);
        total_pcg_iters += rep.iters;
        max_rel_res = max_rel_res.max(rep.rel_res);
        accelerator_used |= rep.accelerator_used;

        let mut total_energy = 0.0f64;
        for i in 0..n {
            let w = sol[i].max(0.0);
            energy_density_bands[i][band] = w as f32;
            total_energy += w * cell_vol;
        }
        // Sabine/Eyring energy-balance identity: RT60 = 6 * ln(10) * E_total / P_in.
        rt60_bands[band] = if total_power > 1e-18 && inv_dt == 0.0 {
            (6.0 * std::f64::consts::LN_10 * total_energy / total_power).clamp(0.0, 30.0)
        } else {
            0.0
        };
    }

    let spl_db: Vec<f32> = energy_density_bands
        .iter()
        .map(|w| {
            let w_tot = (f64::from(w[0]) + f64::from(w[1]) + f64::from(w[2])) / 3.0;
            let intensity = (w_tot * c_sound).max(1e-20);
            (10.0 * (intensity / 1e-12).log10()).clamp(0.0, 160.0) as f32
        })
        .collect();

    AcousticDiffusionResult {
        dims,
        origin,
        voxel_size,
        energy_density_bands,
        spl_db,
        rt60_bands,
        total_pcg_iters,
        max_rel_res,
        accelerator_used,
    }
}

/// Configuration for Track 23 Multi-Pole Real Laplace coupled-room decay analysis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticLaplaceDecayConfig {
    /// Base room diffusion parameters (`transient_dt` is ignored; real Laplace poles `s_k >= 0`
    /// act as exact shift parameters).
    pub diffusion: AcousticDiffusionConfig,
    /// Positive real Laplace evaluation poles $s_k > 0$ ($\text{s}^{-1}$) in ascending order.
    pub poles_per_sec: Vec<f64>,
}

impl Default for AcousticLaplaceDecayConfig {
    fn default() -> Self {
        Self {
            diffusion: AcousticDiffusionConfig::default(),
            poles_per_sec: vec![1.5, 6.0, 24.0, 96.0],
        }
    }
}

/// Per-voxel multi-slope coupled-room decay metrics solved via exact Real Laplace SPD solves
/// and exact temporal moments $(M_0, M_1, M_2)$ sharing the GEODE preconditioner.
#[derive(Clone, Debug)]
pub struct AcousticLaplaceDecayResult {
    pub dims: [usize; 3],
    pub origin: [f32; 3],
    pub voxel_size: f32,
    /// Zero-pole integrated energy $M_0(\mathbf{x}) = \hat{w}(\mathbf{x}, 0)$ ($\text{J}\cdot\text{s}/\text{m}^3$).
    pub steady_energy_bands: Vec<[f32; 3]>,
    /// Mean-time decay $RT_{60}^{\text{mean}} = 6\ln(10)\,M_1/M_0$ (s) per voxel and band.
    pub early_rt60_bands: Vec<[f32; 3]>,
    /// Late coupled-room tail $RT_{60}^{\text{late}} = 6\ln(10)\,M_2/(2 M_1)$ (s) per voxel and band.
    pub late_rt60_bands: Vec<[f32; 3]>,
    /// Exact Cauchy–Schwarz double-slope curvature $\kappa_{\text{ds}} = \frac{M_2 M_0}{2 M_1^2}$
    /// (`1.0` = mono-exponential single room; `> 1.0` = coupled multi-slope decay at source room).
    pub double_slope_index: Vec<[f32; 3]>,
    /// Solved Laplace responses $\hat{w}_b(\mathbf{x}, s_k)$ for each positive pole $s_k$.
    pub pole_responses: Vec<Vec<[f32; 3]>>,
    /// Global room-integrated early & late $RT_{60}$ across the domain per band.
    pub global_early_rt60_bands: [f64; 3],
    pub global_late_rt60_bands: [f64; 3],
    pub total_pcg_iters: usize,
    pub max_rel_res: f64,
    pub accelerator_used: bool,
}

impl AcousticLaplaceDecayResult {
    pub fn empty() -> Self {
        Self {
            dims: [0, 0, 0],
            origin: [0.0; 3],
            voxel_size: 1.0,
            steady_energy_bands: Vec::new(),
            early_rt60_bands: Vec::new(),
            late_rt60_bands: Vec::new(),
            double_slope_index: Vec::new(),
            pole_responses: Vec::new(),
            global_early_rt60_bands: [0.0; 3],
            global_late_rt60_bands: [0.0; 3],
            total_pcg_iters: 0,
            max_rel_res: 0.0,
            accelerator_used: false,
        }
    }
}

/// Solve Track 23 Multi-Pole Real Laplace coupled-room decay for 3D multi-room acoustics.
///
/// For each band, builds the exact SPD steady-state operator $A(0) = \sigma_a M + L_D$ once and
/// reuses its GEODE preconditioner across the exact temporal moment cascade
/// ($A(0) M_0 = Q$, $A(0) M_1 = V M_0$, $A(0) M_2 = 2 V M_1$), then evaluates every positive
/// Laplace pole $(s_k M + A(0)) \hat{w}(s_k) = Q$ (strictly SPD, zero CFL limit) to resolve
/// multi-slope coupled-room reverberation without time stepping.
///
/// Optional `per_cell_absorption` adds spatially varying volumetric absorption ($\text{m}^{-1}$)
/// per voxel and band so dry vs. reverberant coupled rooms can be modeled directly.
pub fn solve_multiroom_acoustic_laplace_decay(
    grid: &AcousticRoomGrid<'_>,
    per_cell_absorption: Option<&[[f64; 3]]>,
    cfg: &AcousticLaplaceDecayConfig,
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> AcousticLaplaceDecayResult {
    let dims = grid.dims;
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    if n == 0
        || grid.per_cell_transmission.len() != n
        || grid.source_power_bands.len() != n
        || per_cell_absorption.is_some_and(|a| a.len() != n)
    {
        return AcousticLaplaceDecayResult::empty();
    }

    let h = f64::from(grid.voxel_size.max(1e-4));
    let cell_vol = h * h * h;
    let c_sound = cfg.diffusion.speed_of_sound.max(50.0);
    let d_open = (cfg.diffusion.mean_free_path_m.max(h) * c_sound) / 3.0;
    let diff_axes: Vec<[f64; 3]> = grid
        .per_cell_transmission
        .iter()
        .map(|&tr| {
            let d = d_open * f64::from(tr.clamp(1e-5, 1.0));
            [d, d, d]
        })
        .collect();
    let poles: Vec<f64> = cfg
        .poles_per_sec
        .iter()
        .copied()
        .filter(|&s| s.is_finite() && s > 1e-9)
        .collect();

    let mut steady_energy_bands = vec![[0.0f32; 3]; n];
    let mut early_rt60_bands = vec![[0.0f32; 3]; n];
    let mut late_rt60_bands = vec![[0.0f32; 3]; n];
    let mut double_slope_index = vec![[1.0f32; 3]; n];
    let mut pole_responses = vec![vec![[0.0f32; 3]; n]; poles.len()];
    let mut global_early_rt60_bands = [0.0f64; 3];
    let mut global_late_rt60_bands = [0.0f64; 3];
    let mut total_pcg_iters = 0usize;
    let mut max_rel_res = 0.0f64;
    let mut accelerator_used = false;
    let rt60_scale = 6.0 * std::f64::consts::LN_10;

    for band in 0..3 {
        let base_sigma = cfg.diffusion.air_absorption_per_m[band].max(0.0) * c_sound;
        let alpha_wall = cfg.diffusion.boundary_absorption[band].clamp(0.01, 0.99);
        let bnd_alpha = c_sound * alpha_wall / (2.0 * (2.0 - alpha_wall));
        let sigma0: Vec<f64> = (0..n)
            .map(|i| {
                let extra = per_cell_absorption.map_or(0.0, |a| a[i][band].max(0.0) * c_sound);
                base_sigma + extra
            })
            .collect();

        let sys0 = SparseSpdScalarSystem::build_grid_anisotropic_reaction_diffusion_3d(
            dims,
            h,
            &sigma0,
            &diff_axes,
            bnd_alpha,
            PhysicsCouplingKind::AcousticFlux,
        );
        let pre0 = ScalarSpdPreconditioner::build(&sys0, Some(dims), accel);
        let rhs0: Vec<f64> = (0..n)
            .map(|i| grid.source_power_bands[i][band].max(0.0))
            .collect();

        let mut m0 = vec![0.0; n];
        let r0 = solve_spd_scalar_pcg(
            &sys0,
            &pre0,
            &rhs0,
            &mut m0,
            cfg.diffusion.tol,
            cfg.diffusion.max_iters,
        );
        let rhs1: Vec<f64> = m0.iter().map(|&v| v.max(0.0) * cell_vol).collect();
        let mut m1 = vec![0.0; n];
        let r1 = solve_spd_scalar_pcg(
            &sys0,
            &pre0,
            &rhs1,
            &mut m1,
            cfg.diffusion.tol,
            cfg.diffusion.max_iters,
        );
        let rhs2: Vec<f64> = m1.iter().map(|&v| 2.0 * v.max(0.0) * cell_vol).collect();
        let mut m2 = vec![0.0; n];
        let r2 = solve_spd_scalar_pcg(
            &sys0,
            &pre0,
            &rhs2,
            &mut m2,
            cfg.diffusion.tol,
            cfg.diffusion.max_iters,
        );
        for rep in [r0, r1, r2] {
            total_pcg_iters += rep.iters;
            max_rel_res = max_rel_res.max(rep.rel_res);
            accelerator_used |= rep.accelerator_used;
        }

        let (mut sum_m0, mut sum_m1, mut sum_m2) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let v0 = m0[i].max(0.0);
            let v1 = m1[i].max(0.0);
            let v2 = m2[i].max(0.0);
            steady_energy_bands[i][band] = v0 as f32;
            sum_m0 += v0 * cell_vol;
            sum_m1 += v1 * cell_vol;
            sum_m2 += v2 * cell_vol;
            if v0 > 1e-20 && v1 > 1e-22 {
                let tau_mean = v1 / v0;
                let tau_late = v2 / (2.0 * v1);
                early_rt60_bands[i][band] = (rt60_scale * tau_mean).clamp(0.0, 60.0) as f32;
                late_rt60_bands[i][band] = (rt60_scale * tau_late).clamp(0.0, 60.0) as f32;
                double_slope_index[i][band] =
                    (tau_late / tau_mean.max(1e-18)).clamp(0.1, 20.0) as f32;
            }
        }
        if sum_m0 > 1e-20 && sum_m1 > 1e-22 {
            global_early_rt60_bands[band] = (rt60_scale * sum_m1 / sum_m0).clamp(0.0, 60.0);
            global_late_rt60_bands[band] = (rt60_scale * sum_m2 / (2.0 * sum_m1)).clamp(0.0, 60.0);
        }

        for (pk, &s_pole) in poles.iter().enumerate() {
            let sigma_s: Vec<f64> = sigma0.iter().map(|&sa| sa + s_pole).collect();
            let sys_s = SparseSpdScalarSystem::build_grid_anisotropic_reaction_diffusion_3d(
                dims,
                h,
                &sigma_s,
                &diff_axes,
                bnd_alpha,
                PhysicsCouplingKind::AcousticFlux,
            );
            let pre_s = ScalarSpdPreconditioner::build(&sys_s, Some(dims), accel);
            let mut ws = vec![0.0; n];
            let rep = solve_spd_scalar_pcg(
                &sys_s,
                &pre_s,
                &rhs0,
                &mut ws,
                cfg.diffusion.tol,
                cfg.diffusion.max_iters,
            );
            total_pcg_iters += rep.iters;
            max_rel_res = max_rel_res.max(rep.rel_res);
            accelerator_used |= rep.accelerator_used;
            for i in 0..n {
                pole_responses[pk][i][band] = ws[i].max(0.0) as f32;
            }
        }
    }

    AcousticLaplaceDecayResult {
        dims,
        origin: grid.origin,
        voxel_size: grid.voxel_size,
        steady_energy_bands,
        early_rt60_bands,
        late_rt60_bands,
        double_slope_index,
        pole_responses,
        global_early_rt60_bands,
        global_late_rt60_bands,
        total_pcg_iters,
        max_rel_res,
        accelerator_used,
    }
}

/// Cells along the longest side of a [`CoupledRoomModel`]'s grid.
const ROOM_GRID_MAX_CELLS: usize = 16;
/// Share of a scene's bounding faces that must be solid for its sound to stay in it.
const ROOM_MIN_ENCLOSURE: f64 = 0.6;
/// Cells under this share of the listener's energy hold sound that the listener will not hear.
const ROOM_MIN_REACH: f32 = 1e-3;
/// A second slope is kept where the late decay outlasts the mean one by this ratio.
const ROOM_MIN_CURVATURE: f64 = 1.05;

/// An enclosed [`AcousticScene`] as Track 23 reads it: its walls, partitions and doorways on a
/// grid, and each source cell's decay solved once and kept.
///
/// Partitions couple two rooms by the band-averaged (mid) transmission of their material, the
/// grid having one transmission per cell. Openings are resolved by area, not by diffraction.
#[derive(Debug)]
pub struct CoupledRoomModel {
    dims: [usize; 3],
    min: [f64; 3],
    max: [f64; 3],
    voxel: f64,
    transmission: Vec<f32>,
    absorption: Vec<[f64; 3]>,
    config: AcousticDiffusionConfig,
    solved: Mutex<HashMap<usize, Arc<AcousticLaplaceDecayResult>>>,
}

/// Exchange coefficient of a surface absorbing `alpha`, over $c$ (Jing–Xiang modified boundary).
fn wall_exchange(alpha: f64) -> f64 {
    alpha / (2.0 * (2.0 - alpha))
}

impl CoupledRoomModel {
    /// Read `scene`'s walls onto a grid over its bounds, or `None` where most of it is open to
    /// the outside and no reverberant field builds up.
    pub fn build(scene: &AcousticScene<'_>) -> Option<Self> {
        const SUB: [[f64; 2]; 4] = [[-0.25, -0.25], [0.25, -0.25], [-0.25, 0.25], [0.25, 0.25]];
        let (mut min, max) = scene.bvh.bounds()?;
        let ground = scene.ground_y.filter(|gy| *gy < max[1]);
        if let Some(gy) = ground {
            min[1] = gy;
        }
        let size = [0, 1, 2].map(|a| max[a] - min[a]);
        let longest = size[0].max(size[1]).max(size[2]);
        if !size.iter().all(|s| s.is_finite() && *s > 0.5) {
            return None;
        }
        // Of the grids near the wanted resolution, the one whose cubes fill the sides best.
        let misfit = |n: usize| {
            let h = longest / n as f64;
            size.iter()
                .map(|s| ((s / h).round().max(1.0) * h / s - 1.0).abs())
                .fold(0.0, f64::max)
        };
        let along = (ROOM_GRID_MAX_CELLS / 2..=ROOM_GRID_MAX_CELLS)
            .rev()
            .min_by(|&a, &b| misfit(a).total_cmp(&misfit(b)))?;
        let voxel = longest / along as f64;
        let dims = size.map(|s| ((s / voxel).round() as usize).max(1));
        let step = [0, 1, 2].map(|a| size[a] / dims[a] as f64);
        let n = dims[0] * dims[1] * dims[2];
        let stride = [1, dims[0], dims[0] * dims[1]];
        let material = |tri: u32| {
            scene
                .tri_materials
                .and_then(|m| m.get(tri as usize).copied())
                .unwrap_or(scene.default_material)
        };

        // Per cell and axis: the share of rays a surface stops, and what those let through.
        let mut blocked = vec![[[0.0f64; 2]; 3]; n];
        // Per band, exchange over c that partitions add to the cells beside them.
        let mut beside = vec![[0.0f64; 3]; n];
        // (cell, exchange per band, solid share) of every outer face.
        let mut shell: Vec<(usize, [f64; 3], f64)> = Vec::new();
        for (id, stopped) in blocked.iter_mut().enumerate() {
            let c = [
                id % dims[0],
                id / stride[1] % dims[1],
                id / stride[2] % dims[2],
            ];
            let mid = [0, 1, 2].map(|a| min[a] + (c[a] as f64 + 0.5) * step[a]);
            for axis in 0..3 {
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let eps = 1e-4 * step[axis];
                let last = c[axis] + 1 == dims[axis];
                for [su, sv] in SUB {
                    let mut from = mid;
                    from[u] += su * step[u];
                    from[v] += sv * step[v];
                    let mut dir = [0.0; 3];
                    dir[axis] = 1.0;

                    // Surfaces across this cell: half-open, so one on a cell's face counts once.
                    // What stands in the outer half of a cell against the bounds is the shell,
                    // read below: the inner face of a thick outer wall, not a partition.
                    let mut start = from;
                    if c[axis] > 0 {
                        start[axis] -= 0.5 * step[axis] - eps;
                    }
                    let end = min[axis]
                        + (c[axis] as f64 + if last { 0.5 } else { 1.0 }) * step[axis]
                        - start[axis]
                        + if last { 0.0 } else { eps };
                    let (mut t, mut through) = (0.0, 1.0f64);
                    let mut faces: Option<[AcousticMaterial; 2]> = None;
                    while let Some(hit) = scene.bvh.first_hit(start, dir, t, end) {
                        let m = material(hit.tri_index);
                        through *= m.transmission_bands()[1];
                        faces = Some([faces.map_or(m, |f| f[0]), m]);
                        t = hit.t + eps;
                    }
                    if let Some(faces) = faces {
                        stopped[axis][0] += 0.25;
                        stopped[axis][1] += 0.25 * through;
                        let sides = [
                            (c[axis] > 0).then(|| id - stride[axis]),
                            (!last).then(|| id + stride[axis]),
                        ];
                        for (face, to) in faces.iter().zip(sides) {
                            if let Some(to) = to {
                                let a = face.absorption_bands();
                                for b in 0..3 {
                                    beside[to][b] += 0.25 * wall_exchange(a[b]);
                                }
                            }
                        }
                    }

                    // The outer shell, seen from the cells against it.
                    for (outer, sign) in [(c[axis] == 0, -1.0), (last, 1.0)] {
                        if !outer {
                            continue;
                        }
                        dir[axis] = sign;
                        let m = scene
                            .bvh
                            .first_hit(from, dir, 0.0, 0.5 * step[axis] + eps)
                            .map(|hit| material(hit.tri_index))
                            .or_else(|| {
                                (axis == 1 && sign < 0.0 && ground.is_some())
                                    .then_some(scene.ground_material)
                            });
                        let lost = m.map_or([1.0; 3], |m| m.reflection_bands().map(|r| 1.0 - r));
                        shell.push((id, lost.map(wall_exchange), f64::from(m.is_some())));
                    }
                }
            }
        }
        let solid = shell.iter().map(|f| f.2).sum::<f64>() / shell.len() as f64;
        if solid < ROOM_MIN_ENCLOSURE {
            return None;
        }

        // Mean free path 4V/S, partitions being surface on both sides.
        let inner: f64 = blocked.iter().flatten().map(|b| 2.0 * b[0]).sum();
        let mean_free_path_m = 4.0 * n as f64 * voxel / (0.25 * shell.len() as f64 + inner);
        // A wall cell of diffusivity D_w passes D_w/h, a wall passes c*tau/4: tr = D_w/D.
        let wall = |tau: f64| (0.75 * voxel * tau / mean_free_path_m).min(1.0);
        let transmission = blocked
            .iter()
            .map(|axes| {
                axes.iter()
                    .map(|&[stopped, through]| {
                        (1.0 - stopped)
                            + stopped
                                * wall(if stopped > 0.0 {
                                    through / stopped
                                } else {
                                    0.0
                                })
                    })
                    .fold(1.0, f64::min) as f32
            })
            .collect();

        // The solver's boundary is one material: the least absorbing face is it, and what the
        // others take beyond it is taken from the cells against them.
        let least = [0, 1, 2].map(|b| shell.iter().map(|f| f.1[b]).fold(f64::MAX, f64::min));
        for (id, exchange, _) in &shell {
            for b in 0..3 {
                beside[*id][b] += 0.25 * (exchange[b] - least[b]);
            }
        }
        let absorption = beside.iter().map(|a| a.map(|x| x / voxel)).collect();
        Some(Self {
            dims,
            min,
            max,
            voxel,
            transmission,
            absorption,
            config: AcousticDiffusionConfig {
                speed_of_sound: scene.speed_of_sound,
                mean_free_path_m,
                boundary_absorption: least.map(|a| 4.0 * a / (1.0 + 2.0 * a)),
                max_iters: 800,
                ..AcousticDiffusionConfig::default()
            },
            solved: Mutex::new(HashMap::new()),
        })
    }

    /// The open cell holding `p`, or the most open one beside it where a wall runs through it.
    fn cell_of(&self, p: [f64; 3]) -> Option<usize> {
        let mut c = [0i64; 3];
        for a in 0..3 {
            let f = (p[a] - self.min[a]) / (self.max[a] - self.min[a]);
            if !(0.0..=1.0).contains(&f) {
                return None;
            }
            c[a] = ((f * self.dims[a] as f64) as i64).min(self.dims[a] as i64 - 1);
        }
        let mut best: Option<(f32, usize)> = None;
        for d in [
            [0, 0, 0],
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ] {
            let q = [0, 1, 2].map(|a| c[a] + d[a]);
            if (0..3).any(|a| q[a] < 0 || q[a] >= self.dims[a] as i64) {
                continue;
            }
            let id = (q[2] as usize * self.dims[1] + q[1] as usize) * self.dims[0] + q[0] as usize;
            let open = self.transmission[id];
            if d == [0, 0, 0] && open > 0.5 {
                return Some(id);
            }
            if best.is_none_or(|(b, _)| open > b) {
                best = Some((open, id));
            }
        }
        best.map(|(_, id)| id)
    }

    /// `base` with the decay a source at `emitter` leaves at `listener`: its reverberation times,
    /// and the second slope where the two rooms' fields decay apart.
    ///
    /// `base` comes back as it was where either stands outside the scene's bounds.
    pub fn late_reverb(
        &self,
        emitter: [f64; 3],
        listener: [f64; 3],
        base: &LateReverbEstimate,
    ) -> LateReverbEstimate {
        let (Some(source), Some(at)) = (self.cell_of(emitter), self.cell_of(listener)) else {
            return *base;
        };
        let decay = self.decay_from(source);
        if decay.max_rel_res.is_nan() || decay.max_rel_res > 1e-4 {
            return *base;
        }
        // Within a mean free time of the source nothing is diffuse yet: a decay as short as that
        // is the solution's peak around the source, not a room's.
        let shortest = 6.0 * std::f64::consts::LN_10 * self.config.mean_free_path_m
            / self.config.speed_of_sound;
        let slopes = [0, 1, 2].map(|b| {
            let mean = f64::from(decay.early_rt60_bands[at][b]);
            let late = f64::from(decay.late_rt60_bands[at][b]);
            // The slowest decay belongs to the building, not to a place in it: it is what is left
            // last wherever sound gets to, and is read where it is purest. Not in the walls, whose
            // cells take nothing up and let little out.
            let steady = decay.steady_energy_bands[at][b];
            let slowest = decay
                .steady_energy_bands
                .iter()
                .zip(&decay.late_rt60_bands)
                .zip(&self.transmission)
                .filter(|((energy, _), open)| **open > 0.5 && energy[b] >= ROOM_MIN_REACH * steady)
                .map(|((_, late), _)| f64::from(late[b]))
                .fold(late, f64::max);
            (mean > 0.0).then(|| split_decay(mean, late, slowest, shortest))
        });
        let [Some(low), Some(mid), Some(high)] = slopes else {
            return *base;
        };
        let slopes = [low, mid, high];
        let rt60_bands = slopes.map(|s| s.0);
        let second_slope = mid.1.map(|(_, energy_share)| LateDecaySlope {
            rt60_bands: slopes.map(|(first, second)| second.map_or(first, |s| s.0)),
            energy_share,
        });
        let fill = |rt: f64| rt / (rt + 0.35);
        let mean = f64::from(decay.early_rt60_bands[at][1]);
        let wet_gain = if base.rt60_sec > 0.0 {
            (base.wet_gain * fill(mean) / fill(base.rt60_sec)).clamp(0.0, 0.65)
        } else {
            base.wet_gain
        };
        LateReverbEstimate {
            rt60_bands,
            rt60_sec: rt60_bands[1],
            mean_free_path_m: self.config.mean_free_path_m,
            wet_gain,
            second_slope,
            ..*base
        }
    }

    fn decay_from(&self, source: usize) -> Arc<AcousticLaplaceDecayResult> {
        let lock = || self.solved.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(done) = lock().get(&source) {
            return Arc::clone(done);
        }
        let mut power = vec![[0.0; 3]; self.transmission.len()];
        power[source] = [1.0; 3];
        // Without the installed accelerator: on a grid this small a learned preconditioner only
        // costs time, and a render's sound must not hang on which model is loaded.
        let plain: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let solved = Arc::new(solve_multiroom_acoustic_laplace_decay(
            &AcousticRoomGrid {
                dims: self.dims,
                origin: self.min.map(|v| v as f32),
                voxel_size: self.voxel as f32,
                per_cell_transmission: &self.transmission,
                source_power_bands: &power,
                prev_energy_bands: None,
            },
            Some(&self.absorption),
            &AcousticLaplaceDecayConfig {
                diffusion: self.config.clone(),
                poles_per_sec: Vec::new(),
            },
            Some(&plain),
        ));
        lock().insert(source, Arc::clone(&solved));
        solved
    }
}

/// The two exponentials, the slower of `slowest`, whose energy has the mean time `mean` and the
/// late time `late`, all as $RT_{60}$: the first's, and the second's with its share of the energy
/// at $t = 0$.
///
/// With the slower one known, the first two moments of the decay give the faster and the shares.
/// It is one decay where they lie together, where the field is still building up in a room the
/// source is not in, where the faster is under `shortest`, or where the slower has most of the
/// energy: the rest is then the field evening out in the source's own room.
fn split_decay(mean: f64, late: f64, slowest: f64, shortest: f64) -> (f64, Option<(f64, f64)>) {
    if late < mean * ROOM_MIN_CURVATURE {
        return (late, None);
    }
    let fast = mean - mean * (late - mean) / (slowest - mean);
    if fast < shortest {
        return (slowest, None);
    }
    let energy = (mean - fast) / (slowest - fast);
    if energy > 0.5 {
        return (slowest, None);
    }
    let (at_fast, at_slow) = ((1.0 - energy) / fast, energy / slowest);
    (fast, Some((slowest, at_slow / (at_fast + at_slow))))
}

/// The transfers of one unchanging scene: direct path, specular and cascade reflections, and, in
/// an enclosed one, the late decay of its rooms as they are coupled.
///
/// Holds what it has solved, so every call must bring the same scene. A mic that stands still
/// asks for the same transfer at every control step.
#[derive(Debug, Default)]
pub struct SceneTransferSolver {
    rooms: OnceLock<Option<CoupledRoomModel>>,
    recent: Mutex<VecDeque<(AcousticEmitter, AcousticListener, AcousticTransfer)>>,
}

impl SceneTransferSolver {
    /// The transfer from `emitter` to `listener` in `scene`.
    pub fn solve(
        &self,
        scene: &AcousticScene<'_>,
        emitter: &AcousticEmitter,
        listener: &AcousticListener,
    ) -> AcousticTransfer {
        let recent = || self.recent.lock().unwrap_or_else(PoisonError::into_inner);
        let known = recent()
            .iter()
            .find(|(e, l, _)| e == emitter && l == listener)
            .map(|(_, _, transfer)| transfer.clone());
        if let Some(transfer) = known {
            return transfer;
        }
        let config = AcousticRadianceCascadeConfig {
            max_taps: 8,
            ..AcousticRadianceCascadeConfig::default()
        };
        let mut transfer = solve_acoustic_transfer_with_cascade(scene, emitter, listener, &config);
        if let Some(rooms) = self.rooms.get_or_init(|| CoupledRoomModel::build(scene)) {
            transfer.late_reverb =
                rooms.late_reverb(emitter.position, listener.pose.trans, &transfer.late_reverb);
        }
        let mut recent = recent();
        recent.push_front((emitter.clone(), *listener, transfer.clone()));
        recent.truncate(16);
        transfer
    }
}

/// [`SceneTransferSolver::solve`] for a scene asked of once.
pub fn solve_scene_transfer(
    scene: &AcousticScene<'_>,
    emitter: &AcousticEmitter,
    listener: &AcousticListener,
) -> AcousticTransfer {
    SceneTransferSolver::default().solve(scene, emitter, listener)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiroom_acoustic_diffusion_couples_through_doorway_and_preserves_positivity() {
        let dims = [10, 4, 4];
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;

        // Two rooms separated by a partition wall at i = 5 with a doorway at (j=1..3, k=1..3).
        let mut trans = vec![1.0f32; n];
        for k in 0..nz {
            for j in 0..ny {
                let is_door = (1..3).contains(&j) && (1..3).contains(&k);
                trans[idx(5, j, k)] = if is_door { 1.0 } else { 1e-3 };
            }
        }
        let mut src = vec![[0.0; 3]; n];
        src[idx(2, 2, 2)] = [1.0, 1.0, 1.0];

        let cfg = AcousticDiffusionConfig::default();
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let res_open = solve_multiroom_acoustic_diffusion(
            &AcousticRoomGrid {
                dims,
                origin: [0.0; 3],
                voxel_size: 0.5,
                per_cell_transmission: &trans,
                source_power_bands: &src,
                prev_energy_bands: None,
            },
            &cfg,
            Some(&zero),
        );
        assert!(res_open.max_rel_res < 1e-5);
        assert!(res_open.rt60_bands[0] > res_open.rt60_bands[2]);

        // Seal the doorway completely and verify energy in Room 2 drops drastically.
        let mut trans_sealed = trans;
        for k in 0..nz {
            for j in 0..ny {
                trans_sealed[idx(5, j, k)] = 1e-3;
            }
        }
        let res_sealed = solve_multiroom_acoustic_diffusion(
            &AcousticRoomGrid {
                dims,
                origin: [0.0; 3],
                voxel_size: 0.5,
                per_cell_transmission: &trans_sealed,
                source_power_bands: &src,
                prev_energy_bands: None,
            },
            &cfg,
            Some(&zero),
        );
        let e_room2_open = res_open.energy_density_bands[idx(7, 2, 2)][1];
        let e_room2_sealed = res_sealed.energy_density_bands[idx(7, 2, 2)][1];
        assert!(
            e_room2_open > e_room2_sealed * 5.0,
            "doorway must transmit reverberant energy into Room 2: open={e_room2_open:.3e} vs sealed={e_room2_sealed:.3e}"
        );
    }

    #[test]
    fn real_laplace_coupled_room_detects_double_slope_decay_and_monotone_poles() {
        let dims = [12, 4, 4];
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;

        // Dry small room (i < 5, high absorption) coupled via doorway at i = 5 to a reverberant
        // stone hall (i > 5, very low absorption).
        let mut trans = vec![1.0f32; n];
        let mut cell_abs = vec![[0.0; 3]; n];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let id = idx(i, j, k);
                    if i < 5 {
                        cell_abs[id] = [0.06, 0.08, 0.10];
                    } else if i == 5 {
                        let door = (1..3).contains(&j) && (1..3).contains(&k);
                        trans[id] = if door { 0.45 } else { 1e-4 };
                        cell_abs[id] = [0.01, 0.01, 0.01];
                    }
                }
            }
        }
        let mut src = vec![[0.0; 3]; n];
        let src_id = idx(2, 2, 2);
        src[src_id] = [2.0, 2.0, 2.0];

        let cfg = AcousticLaplaceDecayConfig {
            diffusion: AcousticDiffusionConfig {
                boundary_absorption: [0.03, 0.04, 0.06],
                tol: 1e-7,
                max_iters: 300,
                ..Default::default()
            },
            poles_per_sec: vec![2.0, 10.0, 40.0],
        };
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let res = solve_multiroom_acoustic_laplace_decay(
            &AcousticRoomGrid {
                dims,
                origin: [0.0; 3],
                voxel_size: 0.5,
                per_cell_transmission: &trans,
                source_power_bands: &src,
                prev_energy_bands: None,
            },
            Some(&cell_abs),
            &cfg,
            Some(&zero),
        );
        assert!(res.max_rel_res < 1e-6);
        let early = res.early_rt60_bands[src_id][1];
        let late = res.late_rt60_bands[src_id][1];
        let k_ds = res.double_slope_index[src_id][1];
        assert!(
            late > early * 1.15 && k_ds > 1.15,
            "coupled dry-room + hall must show double-slope late tail at source: early={early:.3}s late={late:.3}s k_ds={k_ds:.3}"
        );
        // Laplace transform w_hat(s) of a positive signal must be strictly decreasing in s.
        let w0 = res.steady_energy_bands[src_id][1];
        let wp0 = res.pole_responses[0][src_id][1];
        let wp1 = res.pole_responses[1][src_id][1];
        let wp2 = res.pole_responses[2][src_id][1];
        assert!(
            w0 > wp0 && wp0 > wp1 && wp1 > wp2 && wp2 > 0.0,
            "Laplace pole responses must be strictly decreasing: {w0:.3e} > {wp0:.3e} > {wp1:.3e} > {wp2:.3e}"
        );
    }

    /// Boxes `(centre, half extents, material)`, the first of them the room's shell.
    fn boxes_scene(
        boxes: &[([f64; 3], [f64; 3], AcousticMaterial)],
    ) -> (
        kerf_geom::bvh::TriangleBvh,
        Vec<[f64; 3]>,
        Vec<AcousticMaterial>,
    ) {
        const QUADS: [([u32; 4], [f64; 3]); 6] = [
            ([0, 1, 3, 2], [0.0, 0.0, -1.0]),
            ([4, 5, 7, 6], [0.0, 0.0, 1.0]),
            ([0, 2, 6, 4], [-1.0, 0.0, 0.0]),
            ([1, 3, 7, 5], [1.0, 0.0, 0.0]),
            ([0, 1, 5, 4], [0.0, -1.0, 0.0]),
            ([2, 3, 7, 6], [0.0, 1.0, 0.0]),
        ];
        let (mut points, mut tris) = (Vec::new(), Vec::new());
        let (mut normals, mut materials) = (Vec::new(), Vec::new());
        for (centre, half, material) in boxes {
            let base = points.len() as u32;
            for corner in 0..8usize {
                points.push([0, 1, 2].map(|a| {
                    centre[a]
                        + if corner >> a & 1 == 1 {
                            half[a]
                        } else {
                            -half[a]
                        }
                }));
            }
            for ([a, b, c, d], normal) in QUADS {
                tris.push([base + a, base + b, base + c]);
                tris.push([base + a, base + c, base + d]);
                normals.extend([normal; 2]);
                materials.extend([*material; 2]);
            }
        }
        (
            kerf_geom::bvh::TriangleBvh::build(&points, &tris),
            normals,
            materials,
        )
    }

    #[test]
    fn a_single_room_decays_as_eyring_says_it_does() {
        for (size, material) in [
            ([4.0, 3.0, 5.0], AcousticMaterial::DRYWALL),
            ([14.0, 6.0, 18.0], AcousticMaterial::WOOD),
            ([24.0, 6.0, 12.0], AcousticMaterial::CONCRETE),
        ] {
            let (bvh, normals, materials) =
                boxes_scene(&[([0.0; 3], size.map(|s| 0.5 * s), material)]);
            let mut scene = AcousticScene::new(&bvh, &normals);
            scene.tri_materials = Some(&materials);
            let room = CoupledRoomModel::build(&scene).expect("a closed room");
            let base = LateReverbEstimate::default();
            let got = room.late_reverb([0.3, 0.1, -1.0], [-0.4, 0.0, 1.0], &base);
            assert!(got.second_slope.is_none(), "one room, one slope: {got:?}");
            let volume = size[0] * size[1] * size[2];
            let surface = 2.0 * (size[0] * size[1] + size[1] * size[2] + size[2] * size[0]);
            for (b, got) in got.rt60_bands.into_iter().enumerate() {
                let kept = material.reflection_bands()[b];
                let air = AcousticDiffusionConfig::default().air_absorption_per_m[b];
                let eyring = 0.1611 * volume / (-surface * kept.ln() + 4.0 * air * volume);
                // The diffusion equation overstates the decay where walls take half of each hit.
                let slack = if kept < 0.6 { 0.3 } else { 0.2 };
                assert!(
                    (got / eyring - 1.0).abs() < slack,
                    "{size:?} band {b}: {got:.3} s against Eyring's {eyring:.3} s"
                );
            }
        }
    }

    /// A carpeted room beside a concrete hall, joined by a doorway. The reference times are a
    /// Monte Carlo trace of 120 000 diffusely reflected particles through the same triangles.
    #[test]
    fn a_dry_room_beside_a_hall_hears_the_hall_ring_on() {
        let hard = AcousticMaterial::CONCRETE;
        let soft = AcousticMaterial::FABRIC;
        let (bvh, normals, materials) = boxes_scene(&[
            ([0.0; 3], [12.0, 3.0, 6.0], hard),
            ([-5.0, 0.0, -3.375], [0.1, 3.0, 2.625], hard),
            ([-5.0, 0.0, 3.375], [0.1, 3.0, 2.625], hard),
            ([-5.0, 1.25, 0.0], [0.1, 1.75, 0.75], hard),
            ([-8.55, -2.95, 0.0], [3.4, 0.04, 5.9], soft),
            ([-8.55, 2.95, 0.0], [3.4, 0.04, 5.9], soft),
        ]);
        let mut scene = AcousticScene::new(&bvh, &normals);
        scene.tri_materials = Some(&materials);
        let room = CoupledRoomModel::build(&scene).expect("a closed building");
        let base = LateReverbEstimate::default();
        let (dry, dry_far) = ([-8.0, 0.0, 2.0], [-9.0, 0.0, -2.0]);
        let (hall, hall_far) = ([6.0, 0.0, 2.0], [2.0, 0.0, -2.0]);

        let near = |got: f64, traced: f64| (got / traced - 1.0).abs() < 0.2;
        let within_hall = room.late_reverb(hall, hall_far, &base).rt60_sec;
        let through_door = room.late_reverb(hall, dry_far, &base).rt60_sec;
        assert!(near(within_hall, 3.96), "in the hall: {within_hall:.2} s");
        assert!(
            near(through_door, 3.99),
            "hall to room: {through_door:.2} s"
        );

        let both = room.late_reverb(dry, dry_far, &base);
        let tail = both.second_slope.expect("two rooms, two slopes");
        assert!(both.rt60_sec < 0.6, "the room's own decay: {both:?}");
        assert!(
            near(tail.rt60_bands[1], within_hall),
            "the hall's under it: {tail:?}"
        );
        assert!((1e-5..1e-2).contains(&tail.energy_share), "{tail:?}");

        // Outside the building nothing is known, and the estimate stays as it was.
        assert_eq!(room.late_reverb(dry, [50.0, 0.0, 0.0], &base), base);
    }

    #[test]
    fn an_open_scene_has_no_reverberant_field() {
        let (points, tris) = (
            [
                [-4.0, -2.0, 0.0],
                [4.0, -2.0, 0.0],
                [4.0, 2.0, 1.0],
                [-4.0, 2.0, 1.0],
            ],
            [[0u32, 1, 2], [0, 2, 3]],
        );
        let bvh = kerf_geom::bvh::TriangleBvh::build(&points, &tris);
        let scene = AcousticScene::new(&bvh, &[[0.0, 0.0, 1.0]; 2]);
        assert!(CoupledRoomModel::build(&scene).is_none());
    }

    #[test]
    fn the_split_finds_the_two_decays_a_field_was_made_of() {
        for (fast, slow, share) in [(0.3, 3.0, 1e-3), (0.8, 2.5, 0.1), (0.2, 6.0, 0.02)] {
            let moment =
                |k: i32| (1.0 - share) * f64::powi(fast, k + 1) + share * f64::powi(slow, k + 1);
            let (got_fast, second) =
                split_decay(moment(1) / moment(0), moment(2) / moment(1), slow, 0.1);
            let (got_slow, got_share) = second.expect("two slopes");
            assert!(
                (got_fast / fast - 1.0).abs() < 1e-9,
                "{got_fast} for {fast}"
            );
            assert!(
                (got_share / share - 1.0).abs() < 1e-9,
                "{got_share} for {share}"
            );
            assert!((got_slow - slow).abs() < 1e-12);
        }
        // One decay, whether seen as it falls or as it still builds up.
        assert_eq!(split_decay(2.0, 2.0, 2.0, 0.1), (2.0, None));
        assert_eq!(split_decay(2.2, 2.05, 2.05, 0.1), (2.05, None));
    }
}
