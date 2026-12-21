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
use serde::{Deserialize, Serialize};
use std::sync::Arc;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::ZeroModelAccelerator;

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
}
