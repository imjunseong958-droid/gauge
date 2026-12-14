//! Runtime GPU acceleration hooks bridging `kerf-sim` (`MpmSolver`, `FluidGrid`) onto
//! `kerf-gpu`'s OpenCL-portable compute pipelines (`mpm.wgsl`, `fluid.wgsl`).
//!
//! Registered into `kerf-world::sim_graph::register_sim_gpu_hooks` by `kerf-engine` so
//! `kerf-world` stays lightweight (zero `kerf-gpu` / `wgpu` dependency) while `kerf scene` and
//! `kerf worker` automatically execute MPM and 3D MAC Fluid workloads on the GPU whenever a
//! compatible device is available.

use kerf_gpu::fluid::{FluidAdvectParams, FluidProjectParams};
use kerf_gpu::{MpmBatchParams, MpmBatchState, MpmGpuMaterial};
use kerf_sim::fluid::{FluidEmitter, FluidGrid, FluidStepStats};
use kerf_sim::mpm::{MpmMaterial, MpmSolver, MpmStepStats};

/// Step an [`MpmSolver`] for duration `dt` on the shared `kerf-gpu` device in a single command
/// submission using fused G2P2G (`substeps` internal CFL iterations), Morton Z-order particle
/// sorting, and full Liquid / Neo-Hookean / Snow 3×3 SVD constitutive support.
///
/// Returns `None` when no GPU device is available or `KERF_GPU=0`.
pub fn step_mpm_solver_gpu(solver: &mut MpmSolver, dt: f64) -> Option<MpmStepStats> {
    if !dt.is_finite() || dt <= 0.0 || solver.particles().is_empty() {
        return None;
    }
    let gpu = kerf_gpu::shared()?;
    let cfg = solver.config();
    let gpu_mat = match cfg.material {
        MpmMaterial::Liquid {
            bulk_modulus,
            gamma,
            ..
        } => MpmGpuMaterial::Liquid {
            bulk_modulus: bulk_modulus as f32,
            gamma: gamma as f32,
        },
        MpmMaterial::NeoHookean {
            youngs_modulus,
            poisson_ratio,
        } => {
            let nu = poisson_ratio.clamp(0.01, 0.48);
            let mu = youngs_modulus / (2.0 * (1.0 + nu));
            let lambda = youngs_modulus * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
            MpmGpuMaterial::NeoHookean {
                mu: mu as f32,
                lambda: lambda as f32,
            }
        }
        MpmMaterial::Snow {
            youngs_modulus,
            poisson_ratio,
            critical_compression,
            critical_stretch,
            hardening,
        } => {
            let nu = poisson_ratio.clamp(0.01, 0.48);
            let mu = youngs_modulus / (2.0 * (1.0 + nu));
            let lambda = youngs_modulus * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
            MpmGpuMaterial::Snow {
                mu: mu as f32,
                lambda: lambda as f32,
                critical_compression: critical_compression as f32,
                critical_stretch: critical_stretch as f32,
                hardening: hardening as f32,
            }
        }
    };

    let substeps = solver.compute_cfl_substeps(dt);
    let sub_dt = (dt / substeps as f64) as f32;
    let n = solver.particles().len();

    let mut pos_mass = Vec::with_capacity(n);
    let mut vel_vol = Vec::with_capacity(n);
    let mut c_mat = Vec::with_capacity(n * 9);
    let mut f_mat = Vec::with_capacity(n * 9);
    let mut jp = Vec::with_capacity(n);

    for p in solver.particles() {
        pos_mass.push([
            p.pos[0] as f32,
            p.pos[1] as f32,
            p.pos[2] as f32,
            p.mass as f32,
        ]);
        vel_vol.push([
            p.vel[0] as f32,
            p.vel[1] as f32,
            p.vel[2] as f32,
            p.vol0 as f32,
        ]);
        for row in &p.c {
            for &v in row {
                c_mat.push(v as f32);
            }
        }
        match cfg.material {
            MpmMaterial::Liquid { .. } => {
                f_mat.extend_from_slice(&[p.jp as f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
            }
            _ => {
                for row in &p.f {
                    for &v in row {
                        f_mat.push(v as f32);
                    }
                }
            }
        }
        jp.push(p.jp as f32);
    }

    let params = MpmBatchParams {
        dims: [cfg.dims[0] as u32, cfg.dims[1] as u32, cfg.dims[2] as u32],
        batch_size: 1,
        particles_per_env: n as u32,
        origin: [
            cfg.origin[0] as f32,
            cfg.origin[1] as f32,
            cfg.origin[2] as f32,
        ],
        voxel_size: cfg.voxel_size as f32,
        gravity: [
            cfg.gravity[0] as f32,
            cfg.gravity[1] as f32,
            cfg.gravity[2] as f32,
        ],
        dt: sub_dt,
        substeps: substeps as u32,
        boundary_pad: cfg.boundary_pad as u32,
        damping: cfg.linear_damping as f32,
        friction: cfg.boundary_friction as f32,
        material: gpu_mat,
    };

    let mut state = MpmBatchState {
        pos_mass,
        vel_vol,
        c_mat,
        f_mat,
        jp,
    };
    // Spatially sort along the 3D Morton Z-curve so GPU workgroups coalesce P2G/G2P memory access.
    let perm = kerf_gpu::sort_mpm_particles_morton(&mut state, params.origin, params.voxel_size, n);
    gpu.step_mpm_batch(&params, &mut state)?;

    let is_liquid = matches!(cfg.material, MpmMaterial::Liquid { .. });
    let particles = solver.particles_mut();
    for (sorted_i, &orig_i) in perm.iter().enumerate() {
        let p = &mut particles[orig_i];
        let pm = state.pos_mass[sorted_i];
        let vv = state.vel_vol[sorted_i];
        p.pos = [f64::from(pm[0]), f64::from(pm[1]), f64::from(pm[2])];
        p.vel = [f64::from(vv[0]), f64::from(vv[1]), f64::from(vv[2])];
        let off = sorted_i * 9;
        for r in 0..3 {
            for c in 0..3 {
                p.c[r][c] = f64::from(state.c_mat[off + r * 3 + c]);
                if !is_liquid {
                    p.f[r][c] = f64::from(state.f_mat[off + r * 3 + c]);
                }
            }
        }
        p.jp = if is_liquid {
            f64::from(state.f_mat[off]).clamp(0.1, 4.0)
        } else {
            f64::from(state.jp[sorted_i]).clamp(0.1, 20.0)
        };
    }

    Some(solver.stats(substeps))
}

/// Step a 3D MAC [`FluidGrid`] by `dt`, offloading Hodge–Helmholtz Red–Black SOR pressure
/// projection and semi-Lagrangian scalar advection onto the shared `kerf-gpu` device.
///
/// Returns `None` if no GPU device is available so the caller transparently uses the CPU solver.
pub fn step_fluid_grid_gpu(
    grid: &mut FluidGrid,
    emitters: &[FluidEmitter],
    dt: f32,
) -> Option<FluidStepStats> {
    let gpu = kerf_gpu::shared()?;
    let (stats, used_gpu) = grid.step_with_gpu_hooks(
        emitters,
        dt,
        |dims, voxel_size, sor_iters, omega, open_top, u, v, w| {
            gpu.fluid_project_mac_3d(
                FluidProjectParams {
                    dims: [dims[0] as u32, dims[1] as u32, dims[2] as u32],
                    voxel_size,
                    sor_iters: sor_iters as u32,
                    omega,
                    open_top,
                },
                u,
                v,
                w,
            )
        },
        |dims, voxel_size, sub_dt, dissipation, u, v, w, scalar| {
            gpu.fluid_advect_scalar_3d(
                FluidAdvectParams {
                    dims: [dims[0] as u32, dims[1] as u32, dims[2] as u32],
                    voxel_size,
                    dt: sub_dt,
                    dissipation,
                },
                u,
                v,
                w,
                scalar,
            )
        },
    );
    used_gpu.then_some(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::sop::seed_box;
    use kerf_sim::fluid::FluidConfig;
    use kerf_sim::mpm::MpmConfig;

    #[test]
    fn gpu_mpm_and_fluid_runtime_hooks_preserve_finite_state_or_fallback_cleanly() {
        let mut cube = seed_box([0.2, 0.2, 0.2], [1, 1, 1]).unwrap();
        for p in &mut cube.positions {
            p[1] += 0.35;
        }
        let mut mpm = MpmSolver::new(MpmConfig {
            dims: [12, 12, 12],
            voxel_size: 0.08,
            origin: [-0.48, 0.0, -0.48],
            ..MpmConfig::default()
        })
        .unwrap();
        mpm.seed_from_geo(&cube, 0.05, 1000.0, [0.0; 3]).unwrap();
        if let Some(st) = step_mpm_solver_gpu(&mut mpm, 1.0 / 24.0) {
            assert_eq!(st.particle_count, mpm.particles().len());
            assert!(st.center_of_mass[1].is_finite());
        }

        let mut grid = FluidGrid::new(FluidConfig {
            dims: [8, 8, 8],
            voxel_size: 0.1,
            origin: [-0.4, 0.0, -0.4],
            pressure_iters: 12,
            ..FluidConfig::default()
        })
        .unwrap();
        let emitters = [FluidEmitter {
            center: [0.0, 0.2, 0.0],
            radius: 0.18,
            density_rate: 4.0,
            temperature: 900.0,
            fuel_rate: 0.0,
            velocity: [0.0, 1.0, 0.0],
        }];
        if let Some(st) = step_fluid_grid_gpu(&mut grid, &emitters, 1.0 / 24.0) {
            assert!(st.total_density_mass > 0.0);
            assert!(st.max_divergence_after.is_finite());
        }
    }
}
