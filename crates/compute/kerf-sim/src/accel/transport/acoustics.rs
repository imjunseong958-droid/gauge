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
}
