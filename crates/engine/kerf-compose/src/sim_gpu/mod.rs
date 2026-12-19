//! Runtime GPU acceleration backend bridging `kerf-sim` (`MpmSolver`, `FluidGrid`,
//! `SurfaceMeshSpec`) onto `kerf-gpu`'s OpenCL-portable compute pipelines (`mpm.wgsl`,
//! `fluid.wgsl`, `vbd.wgsl`).
//!
//! Registered into [`kerf_world::backend::register_sim_gpu_backend`] by `kerf-engine` so
//! `kerf-world` stays lightweight (zero `kerf-gpu` / `wgpu` dependency) while `kerf scene`,
//! `kerf worker`, and `SimEnv` execute zero-copy GPU-resident MPM (`GpuMpmSession`),
//! Graph-Colored VBD cloth (`step_surface_vbd`), and 3D MAC Fluid workloads whenever a compatible
//! device is available.

use std::sync::Arc;

use kerf_gpu::fluid::{
    CovectorAdvectParams, FluidAdvectParams, FluidProjectParams, MacVelocityOwned,
    MacVelocitySlice, SparseBrickGrid, SparseBrickPool, WavePacketSgsGpuParams,
};
use kerf_gpu::{
    AvbdParams, Gpu, GpuMpmSession, GpuSolidReaction, GpuSolidSdf, MpmBatchParams, MpmBatchState,
    MpmGpuMaterial, VbdMeshState, VbdStepParams,
};
use kerf_sim::fluid::{FluidEmitter, FluidGpuHooks, FluidGrid, FluidStepStats};
use kerf_sim::mpm::{lame_params, MpmMaterial, MpmSolver, MpmStepStats};
use kerf_sim::surface::{SurfaceElasticModel, SurfaceMeshSpec, SurfaceState, VertexColoring};
use kerf_sim::{DynamicSolid, SolidGeometry, SolidReaction};
use kerf_world::backend::{AvbdSurfaceConfig, GpuMpmHandle, SimGpuBackend, VbdSurfaceRequest};

fn convert_mpm_material(mat: MpmMaterial) -> Option<MpmGpuMaterial> {
    match mat {
        MpmMaterial::Liquid {
            bulk_modulus,
            gamma,
            viscosity,
        } => Some(MpmGpuMaterial::Liquid {
            bulk_modulus: bulk_modulus as f32,
            gamma: gamma as f32,
            viscosity: viscosity as f32,
        }),
        MpmMaterial::NeoHookean {
            youngs_modulus,
            poisson_ratio,
        } => {
            let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
            Some(MpmGpuMaterial::NeoHookean {
                mu: mu as f32,
                lambda: lambda as f32,
            })
        }
        MpmMaterial::Snow {
            youngs_modulus,
            poisson_ratio,
            critical_compression,
            critical_stretch,
            hardening,
        } => {
            let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
            Some(MpmGpuMaterial::Snow {
                mu: mu as f32,
                lambda: lambda as f32,
                critical_compression: critical_compression as f32,
                critical_stretch: critical_stretch as f32,
                hardening: hardening as f32,
            })
        }
        // Sand (Drucker-Prager) and Metal (Von Mises J2) run on the exact CPU constitutive path.
        MpmMaterial::Sand { .. } | MpmMaterial::Metal { .. } => None,
    }
}

fn convert_solid_to_gpu(s: &DynamicSolid, margin: f32, env_id: Option<u32>) -> Option<GpuSolidSdf> {
    let p = [
        s.pose.trans[0] as f32,
        s.pose.trans[1] as f32,
        s.pose.trans[2] as f32,
    ];
    let q = [
        s.pose.rot.x as f32,
        s.pose.rot.y as f32,
        s.pose.rot.z as f32,
        s.pose.rot.w as f32,
    ];
    let v = [
        s.twist.v[0] as f32,
        s.twist.v[1] as f32,
        s.twist.v[2] as f32,
    ];
    let f = s.friction as f32;
    let mut sdf = match &s.geometry {
        SolidGeometry::Sphere { radius } => GpuSolidSdf::sphere(p, *radius as f32, v, f, margin),
        SolidGeometry::Box { half_extents: h } => {
            GpuSolidSdf::box_solid(p, q, [h[0] as f32, h[1] as f32, h[2] as f32], v, f, margin)
        }
        SolidGeometry::Capsule { radius, length } => GpuSolidSdf {
            pos_kind: [p[0], p[1], p[2], 2.0],
            rot_quat: q,
            extents_fric: [*radius as f32, *length as f32, 0.0, f],
            vel_margin: [v[0], v[1], v[2], margin],
            env_meta: [u32::MAX, 0, 0, 0],
        },
        SolidGeometry::Cup { .. } | SolidGeometry::SparseSdf(_) => return None,
    };
    if let Some(eid) = env_id {
        sdf = sdf.with_env(eid);
    }
    Some(sdf)
}

#[inline]
fn unpack_gpu_reaction(r: GpuSolidReaction) -> SolidReaction {
    SolidReaction {
        linear_impulse: [
            f64::from(r.linear_impulse[0]),
            f64::from(r.linear_impulse[1]),
            f64::from(r.linear_impulse[2]),
        ],
        angular_impulse: [
            f64::from(r.angular_impulse[0]),
            f64::from(r.angular_impulse[1]),
            f64::from(r.angular_impulse[2]),
        ],
        contact_samples: r.contact_samples as usize,
        added_mass: f64::from(r.added_mass),
    }
}

fn push_solver_particles(solver: &MpmSolver, is_liquid: bool, state: &mut MpmBatchState) {
    for p in solver.particles() {
        state.pos_mass.push([
            p.pos[0] as f32,
            p.pos[1] as f32,
            p.pos[2] as f32,
            p.mass as f32,
        ]);
        state.vel_vol.push([
            p.vel[0] as f32,
            p.vel[1] as f32,
            p.vel[2] as f32,
            p.vol0 as f32,
        ]);
        for row in &p.c {
            for &v in row {
                state.c_mat.push(v as f32);
            }
        }
        if is_liquid {
            state
                .f_mat
                .extend_from_slice(&[p.jp as f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        } else {
            for row in &p.f {
                for &v in row {
                    state.f_mat.push(v as f32);
                }
            }
        }
        state.jp.push(p.jp as f32);
    }
}

fn unpack_one_particle(
    p: &mut kerf_sim::mpm::MpmParticle,
    state: &MpmBatchState,
    sorted_i: usize,
    is_liquid: bool,
) {
    let (pm, vv) = (state.pos_mass[sorted_i], state.vel_vol[sorted_i]);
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

fn pack_mpm_batch(
    solver: &MpmSolver,
    dt: f64,
) -> Option<(MpmBatchParams, MpmBatchState, Vec<usize>, bool, usize)> {
    if !dt.is_finite() || dt <= 0.0 || solver.particles().is_empty() {
        return None;
    }
    let cfg = solver.config();
    if !matches!(cfg.integrator, kerf_sim::MpmIntegrator::ExplicitApic)
        || cfg.flip_ratio > 0.0
        || solver
            .particles()
            .iter()
            .any(|p| p.material_override.is_some())
    {
        return None;
    }
    let gpu_mat = convert_mpm_material(cfg.material)?;
    let substeps = solver.compute_cfl_substeps(dt);
    let n = solver.particles().len();
    let is_liquid = matches!(cfg.material, MpmMaterial::Liquid { .. });
    let mut state = MpmBatchState {
        pos_mass: Vec::with_capacity(n),
        vel_vol: Vec::with_capacity(n),
        c_mat: Vec::with_capacity(n * 9),
        f_mat: Vec::with_capacity(n * 9),
        jp: Vec::with_capacity(n),
    };
    push_solver_particles(solver, is_liquid, &mut state);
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
        dt: (dt / substeps as f64) as f32,
        substeps: substeps as u32,
        boundary_pad: cfg.boundary_pad as u32,
        damping: cfg.linear_damping as f32,
        friction: cfg.boundary_friction as f32,
        material: gpu_mat,
    };
    let perm = kerf_gpu::sort_mpm_particles_morton(&mut state, params.origin, params.voxel_size, n);
    Some((params, state, perm, is_liquid, substeps))
}

fn unpack_mpm_batch(
    solver: &mut MpmSolver,
    state: &MpmBatchState,
    perm: &[usize],
    is_liquid: bool,
) {
    let particles = solver.particles_mut();
    for (sorted_i, &orig_i) in perm.iter().enumerate() {
        if let Some(p) = particles.get_mut(orig_i) {
            unpack_one_particle(p, state, sorted_i, is_liquid);
        }
    }
}

/// Step a batch of homogeneous [`MpmSolver`] environments with optional per-environment dynamic solids.
pub fn step_mpm_batch_coupled_gpu(
    solvers: &mut [MpmSolver],
    dt: f64,
    per_env_solids: &[Vec<DynamicSolid>],
) -> Option<(Vec<Vec<SolidReaction>>, Vec<MpmStepStats>)> {
    if solvers.is_empty() || solvers.len() != per_env_solids.len() || !dt.is_finite() || dt <= 0.0 {
        return None;
    }
    let gpu = kerf_gpu::shared()?;
    let ref_cfg = solvers[0].config().clone();
    let p_per_env = solvers[0].particles().len();
    if p_per_env == 0 {
        return None;
    }
    let ref_mat = convert_mpm_material(ref_cfg.material)?;
    let mut max_substeps = 1usize;
    for s in solvers.iter() {
        let c = s.config();
        if !matches!(c.integrator, kerf_sim::MpmIntegrator::ExplicitApic)
            || c.flip_ratio > 0.0
            || s.particles().len() != p_per_env
            || s.particles().iter().any(|p| p.material_override.is_some())
            || c.dims != ref_cfg.dims
            || c.origin != ref_cfg.origin
            || c.voxel_size != ref_cfg.voxel_size
            || convert_mpm_material(c.material) != Some(ref_mat)
        {
            return None;
        }
        max_substeps = max_substeps.max(s.compute_cfl_substeps(dt));
    }
    let margin = (0.5 * ref_cfg.voxel_size) as f32;
    let (mut gpu_solids, mut env_counts) = (Vec::new(), Vec::with_capacity(solvers.len()));
    for (ei, list) in per_env_solids.iter().enumerate() {
        env_counts.push(list.len());
        for s in list {
            gpu_solids.push(convert_solid_to_gpu(s, margin, Some(ei as u32))?);
        }
    }
    let (batch_size, is_liquid) = (
        solvers.len(),
        matches!(ref_cfg.material, MpmMaterial::Liquid { .. }),
    );
    let total = batch_size * p_per_env;
    let mut state = MpmBatchState {
        pos_mass: Vec::with_capacity(total),
        vel_vol: Vec::with_capacity(total),
        c_mat: Vec::with_capacity(total * 9),
        f_mat: Vec::with_capacity(total * 9),
        jp: Vec::with_capacity(total),
    };
    for s in solvers.iter() {
        push_solver_particles(s, is_liquid, &mut state);
    }
    let params = MpmBatchParams {
        dims: ref_cfg.dims.map(|d| d as u32),
        batch_size: batch_size as u32,
        particles_per_env: p_per_env as u32,
        origin: ref_cfg.origin.map(|v| v as f32),
        voxel_size: ref_cfg.voxel_size as f32,
        gravity: ref_cfg.gravity.map(|v| v as f32),
        dt: (dt / max_substeps as f64) as f32,
        substeps: max_substeps as u32,
        boundary_pad: ref_cfg.boundary_pad as u32,
        damping: ref_cfg.linear_damping as f32,
        friction: ref_cfg.boundary_friction as f32,
        material: ref_mat,
    };
    let perm = kerf_gpu::sort_mpm_particles_morton(
        &mut state,
        params.origin,
        params.voxel_size,
        p_per_env,
    );
    let mut session = gpu.create_mpm_session(params, &state, gpu_solids.len().max(1))?;
    session.step(gpu, params.substeps, params.dt, &gpu_solids)?;
    let raw_rx = session.download_solid_reactions(gpu, gpu_solids.len())?;
    session.download(gpu, &mut state)?;
    for (sorted_i, &orig_global) in perm.iter().enumerate() {
        if let Some(p) = solvers[orig_global / p_per_env]
            .particles_mut()
            .get_mut(orig_global % p_per_env)
        {
            unpack_one_particle(p, &state, sorted_i, is_liquid);
        }
    }
    let (mut per_env_rx, mut cursor) = (Vec::with_capacity(batch_size), 0usize);
    for cnt in env_counts {
        per_env_rx.push(
            raw_rx[cursor..cursor + cnt]
                .iter()
                .copied()
                .map(unpack_gpu_reaction)
                .collect(),
        );
        cursor += cnt;
    }
    Some((
        per_env_rx,
        solvers.iter().map(|s| s.stats(max_substeps)).collect(),
    ))
}

/// Step a single [`MpmSolver`] on GPU with two-way analytic solid SDF coupling (`Sphere`/`Box`/`Capsule`).
pub fn step_mpm_coupled_gpu(
    solver: &mut MpmSolver,
    dt: f64,
    solids: &[DynamicSolid],
) -> Option<(Vec<SolidReaction>, MpmStepStats)> {
    let gpu = kerf_gpu::shared()?;
    let (params, mut state, perm, is_liquid, substeps) = pack_mpm_batch(solver, dt)?;
    let margin = 0.5 * params.voxel_size;
    let mut gpu_solids = Vec::with_capacity(solids.len());
    for s in solids {
        gpu_solids.push(convert_solid_to_gpu(s, margin, None)?);
    }
    let mut session = gpu.create_mpm_session(params, &state, gpu_solids.len().max(1))?;
    session.step(gpu, params.substeps, params.dt, &gpu_solids)?;
    let raw_rx = session.download_solid_reactions(gpu, gpu_solids.len())?;
    session.download(gpu, &mut state)?;
    unpack_mpm_batch(solver, &state, &perm, is_liquid);
    Some((
        raw_rx.into_iter().map(unpack_gpu_reaction).collect(),
        solver.stats(substeps),
    ))
}

/// Step a batch of homogeneous [`MpmSolver`] environments (`batch_size >= 1`) in one GPU command submission.
pub fn step_mpm_batch_solvers_gpu(solvers: &mut [MpmSolver], dt: f64) -> Option<Vec<MpmStepStats>> {
    if solvers.len() == 1 {
        return step_mpm_solver_gpu(&mut solvers[0], dt).map(|s| vec![s]);
    }
    let empty: Vec<Vec<DynamicSolid>> = vec![Vec::new(); solvers.len()];
    step_mpm_batch_coupled_gpu(solvers, dt, &empty).map(|(_, stats)| stats)
}

/// Persistent VRAM-resident MLS-MPM handle eliminating per-frame host↔device particle transfers.
struct WgpuMpmSessionHandle {
    gpu: &'static Gpu,
    session: GpuMpmSession,
    perm: Vec<usize>,
    is_liquid: bool,
}

impl GpuMpmHandle for WgpuMpmSessionHandle {
    fn step(&mut self, substeps: u32, sub_dt: f32) -> bool {
        self.session
            .step(self.gpu, substeps.max(1), sub_dt, &[])
            .is_some()
    }
    fn download_into(&self, solver: &mut MpmSolver) -> bool {
        let mut state = MpmBatchState {
            pos_mass: Vec::new(),
            vel_vol: Vec::new(),
            c_mat: Vec::new(),
            f_mat: Vec::new(),
            jp: Vec::new(),
        };
        if self.session.download(self.gpu, &mut state).is_none() {
            return false;
        }
        unpack_mpm_batch(solver, &state, &self.perm, self.is_liquid);
        true
    }
}

/// Step an [`MpmSolver`] for duration `dt` on the shared `kerf-gpu` device.
pub fn step_mpm_solver_gpu(solver: &mut MpmSolver, dt: f64) -> Option<MpmStepStats> {
    let gpu = kerf_gpu::shared()?;
    let (params, mut state, perm, is_liquid, substeps) = pack_mpm_batch(solver, dt)?;
    gpu.step_mpm_batch(&params, &mut state)?;
    unpack_mpm_batch(solver, &state, &perm, is_liquid);
    Some(solver.stats(substeps))
}

fn advect_scalar_brick_pool_gpu(
    gpu: &Gpu,
    dims: [u32; 3],
    voxel_size: f32,
    dt: f32,
    dissipation: f32,
    vel: MacVelocitySlice<'_>,
    scalar: &[f32],
) -> Option<Vec<f32>> {
    let [nx, ny, nz] = dims.map(|d| d as usize);
    let mut pool = SparseBrickPool::new(dims, [0.0; 3], voxel_size, 0.0);
    for (idx, &v) in scalar.iter().enumerate() {
        if v.abs() > 1e-4 {
            let (k, rem) = (idx / (nx * ny), idx % (nx * ny));
            pool.set_voxel((rem % nx) as u32, (rem / nx) as u32, k as u32, v);
        }
    }
    pool.dilate_halo(1);
    let total_bricks =
        (pool.block_dims()[0] * pool.block_dims()[1] * pool.block_dims()[2]) as usize;
    if pool.active_bricks().is_empty() || pool.active_bricks().len() * 2 > total_bricks {
        return None;
    }
    let mut vel_flat = vec![[0.0f32; 4]; pool.blocks_flat().len()];
    fn visit_bricks(
        pool: &SparseBrickPool,
        [nx, ny, nz]: [usize; 3],
        mut f: impl FnMut(usize, usize, usize, usize),
    ) {
        for &[bx, by, bz, slot] in pool.active_bricks() {
            let base = (slot as usize) * 512;
            for lz in 0..8 {
                let k = (bz * 8 + lz) as usize;
                if k >= nz {
                    continue;
                }
                for ly in 0..8 {
                    let j = (by * 8 + ly) as usize;
                    if j >= ny {
                        continue;
                    }
                    for lx in 0..8 {
                        let i = (bx * 8 + lx) as usize;
                        if i < nx {
                            f(i, j, k, base + (lx + 8 * (ly + 8 * lz)) as usize);
                        }
                    }
                }
            }
        }
    }
    visit_bricks(&pool, [nx, ny, nz], |i, j, k, dst| {
        let ux =
            0.5 * (vel.u[i + (nx + 1) * (j + ny * k)] + vel.u[i + 1 + (nx + 1) * (j + ny * k)]);
        let vy =
            0.5 * (vel.v[i + nx * (j + (ny + 1) * k)] + vel.v[i + nx * (j + 1 + (ny + 1) * k)]);
        let wz = 0.5 * (vel.w[i + nx * (j + ny * k)] + vel.w[i + nx * (j + ny * (k + 1))]);
        vel_flat[dst] = [ux, vy, wz, 0.0];
    });
    let adv_blocks = gpu.fluid_brick_pool_advect_3d(&pool, &vel_flat, dt, dissipation)?;
    let mut out = vec![0.0f32; nx * ny * nz];
    visit_bricks(&pool, [nx, ny, nz], |i, j, k, src| {
        out[i + nx * (j + ny * k)] = adv_blocks[src];
    });
    Some(out)
}

/// Step a 3D MAC [`FluidGrid`] by `dt`, offloading Hodge–Helmholtz Multigrid/SOR pressure
/// projection, GPU Covector Flow-Map 1-form advection, GPU Wave-Packet SGS (when no GEODE SGS),
/// and compact `SparseBrickPool` / sparse $8^3$ / MacCormack scalar advection onto `kerf-gpu`.
pub fn step_fluid_grid_gpu(
    grid: &mut FluidGrid,
    emitters: &[FluidEmitter],
    dt: f32,
) -> Option<FluidStepStats> {
    let gpu = kerf_gpu::shared()?;
    let reg = kerf_oracle::global_oracle_registry();
    let sgs = reg
        .embedded
        .variational_step
        .as_deref()
        .filter(|s| s.descriptor().kind != kerf_oracle::OracleBackendKind::ZeroModel);
    let (stats, used_gpu) = grid.step_with_gpu_full(
        emitters,
        dt,
        sgs,
        FluidGpuHooks {
            project: |dims: [usize; 3],
                      voxel_size: f32,
                      sor_iters: usize,
                      omega: f32,
                      open_top: bool,
                      u: &[f32],
                      v: &[f32],
                      w: &[f32]|
             -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
                gpu.fluid_project_mac_3d(
                    FluidProjectParams {
                        dims: dims.map(|d| d as u32),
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
            advect_scalar: |dims: [usize; 3],
                            voxel_size: f32,
                            sub_dt: f32,
                            dissipation: f32,
                            u: &[f32],
                            v: &[f32],
                            w: &[f32],
                            scalar: &[f32]|
             -> Option<Vec<f32>> {
                let u_dims = dims.map(|d| d as u32);
                let adv_p = FluidAdvectParams {
                    dims: u_dims,
                    voxel_size,
                    dt: sub_dt,
                    dissipation,
                };
                if dims[0] >= 16 && dims[1] >= 16 && dims[2] >= 16 {
                    if let Some(bp) = advect_scalar_brick_pool_gpu(
                        gpu,
                        u_dims,
                        voxel_size,
                        sub_dt,
                        dissipation,
                        MacVelocitySlice { u, v, w },
                        scalar,
                    ) {
                        return Some(bp);
                    }
                    let bricks = SparseBrickGrid::from_scalar_field(u_dims, scalar, 1e-4, 1);
                    if bricks.skipped_fraction() >= 0.40 {
                        return gpu.fluid_sparse_advect_scalar_3d(
                            adv_p,
                            &bricks,
                            MacVelocitySlice { u, v, w },
                            scalar,
                        );
                    }
                }
                gpu.fluid_advect_scalar_3d(adv_p, u, v, w, scalar)
            },
            covector: |dims: [usize; 3],
                       voxel_size: f32,
                       sub_dt: f32,
                       (u, v, w): (&[f32], &[f32], &[f32]),
                       (ru, rv, rw): (&[f32], &[f32], &[f32]),
                       phi: &mut [f32]|
             -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
                let out = gpu.fluid_covector_advect_3d(
                    CovectorAdvectParams {
                        dims: dims.map(|d| d as u32),
                        voxel_size,
                        dt: sub_dt,
                    },
                    MacVelocitySlice { u, v, w },
                    MacVelocitySlice {
                        u: ru,
                        v: rv,
                        w: rw,
                    },
                    phi,
                    None,
                )?;
                Some((out.u, out.v, out.w))
            },
            wave_packet_sgs: |dims: [usize; 3],
                              voxel_size: f32,
                              sub_dt: f32,
                              wp_cfg: kerf_sim::WavePacketSgsConfig,
                              (u, v, w): (&mut Vec<f32>, &mut Vec<f32>, &mut Vec<f32>),
                              sgs_state: &mut [f32],
                              _dens: &[f32]|
             -> bool {
                let mut owned = MacVelocityOwned {
                    u: std::mem::take(&mut *u),
                    v: std::mem::take(&mut *v),
                    w: std::mem::take(&mut *w),
                };
                let ok = gpu
                    .fluid_wave_packet_sgs_3d(
                        WavePacketSgsGpuParams {
                            dims: dims.map(|d| d as u32),
                            voxel_size,
                            dt: sub_dt,
                            strength: wp_cfg.strength,
                            viscosity: wp_cfg.viscosity,
                            energy_budget_eta: wp_cfg.energy_budget_eta,
                        },
                        &mut owned,
                        sgs_state,
                        None,
                    )
                    .is_some();
                (*u, *v, *w) = (owned.u, owned.v, owned.w);
                ok
            },
        },
    );
    used_gpu.then_some(stats)
}

/// The colouring of `op`'s vertices as the GPU takes it: each colour's run of `color_verts`
/// as `(offset, count)`, and the vertices colour by colour. No two of a colour share an edge,
/// so a sweep over one colour races with nothing.
fn flat_coloring(op: &kerf_geom::dec::CotangentOperator) -> (Vec<(u32, u32)>, Vec<u32>) {
    let coloring = VertexColoring::build(op);
    let mut color_groups = Vec::with_capacity(coloring.color_count());
    let mut color_verts = Vec::with_capacity(op.vertex_count());
    for bucket in &coloring.colors {
        color_groups.push((color_verts.len() as u32, bucket.len() as u32));
        color_verts.extend(bucket.iter().map(|&v| v as u32));
    }
    (color_groups, color_verts)
}

/// Step a DEC soft surface using GPU Graph-Colored Vertex Block Descent (`kerf-gpu/src/vbd.rs`).
///
/// Falls back cleanly (`None`) when `spec` requests bi-Laplacian bending or nonlinear Corotational
/// elasticity not modeled by the linearized GPU VBD kernel.
pub fn step_surface_vbd_gpu(
    spec: &SurfaceMeshSpec,
    state: &mut SurfaceState,
    req: &VbdSurfaceRequest,
) -> Option<()> {
    step_surface_vbd_gpu_inner(spec, state, req, None)
}

fn step_surface_vbd_gpu_inner(
    spec: &SurfaceMeshSpec,
    state: &mut SurfaceState,
    req: &VbdSurfaceRequest,
    avbd: Option<&AvbdSurfaceConfig>,
) -> Option<()> {
    if spec.bending_stiffness > 0.0 || !matches!(spec.elastic, SurfaceElasticModel::Linearized) {
        return None;
    }
    let gpu = kerf_gpu::shared()?;
    let n = spec.rest_positions().len();
    if n == 0 || state.positions.len() != n || state.velocities.len() != n {
        return None;
    }
    let dt = f64::from(req.dt).max(1e-6);
    let op = spec.operator();
    let masses = op.mass();
    let row_ptr_usize = op.row_ptr();
    let col_idx_usize = op.col_idx();
    let weights = op.positive_weights();

    let (color_groups, color_verts) = flat_coloring(op);
    let damp = (1.0 - spec.linear_damping * dt).clamp(0.0, 1.0);
    let g = spec.gravity;

    // Accumulate compliant soft-pins per vertex using stiffness-weighted target average
    // (`sum k_j (x - p_j) = K (x - p_bar)`), supporting arbitrary custom `SurfacePin::target`.
    let mut pin_k = vec![0.0f64; n];
    let mut pin_kp = vec![[0.0f64; 3]; n];
    let mut has_any_pin = false;
    for pin in &spec.pins {
        if pin.vertex < n && !spec.pinned[pin.vertex] {
            let k = 1.0 / pin.compliance.max(1e-6);
            pin_k[pin.vertex] += k;
            pin_kp[pin.vertex][0] += k * pin.target[0];
            pin_kp[pin.vertex][1] += k * pin.target[1];
            pin_kp[pin.vertex][2] += k * pin.target[2];
            has_any_pin = true;
        }
    }

    let extra_planes: Vec<([f32; 3], f32)> =
        req.extra_planes[..(req.extra_plane_count as usize).min(3)].to_vec();

    let mut pos_mass = Vec::with_capacity(n);
    let mut target_pin = Vec::with_capacity(n);
    let mut rest_pos = Vec::with_capacity(if has_any_pin { n * 2 } else { n });

    for i in 0..n {
        let x = state.positions[i];
        let v = state.velocities[i];
        let r = spec.rest_positions()[i];
        if spec.pinned[i] {
            // Hard-pinned vertices must retain exact `x` in `pos_mass` so neighboring stretch edges
            // pull against their true anchored coordinates rather than an inertial prediction `y`.
            let xf = [x[0] as f32, x[1] as f32, x[2] as f32];
            pos_mass.push([xf[0], xf[1], xf[2], 0.0]);
            target_pin.push([xf[0], xf[1], xf[2], 0.0]);
            rest_pos.push([r[0] as f32, r[1] as f32, r[2] as f32, 0.0]);
            continue;
        }
        let m = (spec.area_density * masses[i]).max(0.0) as f32;
        let y = [
            (x[0] + dt * (damp * v[0] + dt * g[0])) as f32,
            (x[1] + dt * (damp * v[1] + dt * g[1])) as f32,
            (x[2] + dt * (damp * v[2] + dt * g[2])) as f32,
        ];
        // Keep warm-start strictly on the feasible side of active IPC half-space planes so VBD
        // never starts inside a barrier singularity.
        let mut x0 = y;
        if let Some((pn, poff, _, _)) = req.plane {
            let d = x0[0] * pn[0] + x0[1] * pn[1] + x0[2] * pn[2] - poff;
            if d < 1e-4 {
                let push = 1e-4 - d;
                x0[0] += pn[0] * push;
                x0[1] += pn[1] * push;
                x0[2] += pn[2] * push;
            }
        }
        for &(pn, poff) in &extra_planes {
            let d = x0[0] * pn[0] + x0[1] * pn[1] + x0[2] * pn[2] - poff;
            if d < 1e-4 {
                let push = 1e-4 - d;
                x0[0] += pn[0] * push;
                x0[1] += pn[1] * push;
                x0[2] += pn[2] * push;
            }
        }
        pos_mass.push([x0[0], x0[1], x0[2], m]);
        target_pin.push([y[0], y[1], y[2], pin_k[i] as f32]);
        let has_custom = if pin_k[i] > 0.0 { 1.0 } else { 0.0 };
        rest_pos.push([r[0] as f32, r[1] as f32, r[2] as f32, has_custom]);
    }

    if has_any_pin {
        for i in 0..n {
            if pin_k[i] > 0.0 {
                let inv_k = 1.0 / pin_k[i];
                rest_pos.push([
                    (pin_kp[i][0] * inv_k) as f32,
                    (pin_kp[i][1] * inv_k) as f32,
                    (pin_kp[i][2] * inv_k) as f32,
                    0.0,
                ]);
            } else {
                let r = spec.rest_positions()[i];
                rest_pos.push([r[0] as f32, r[1] as f32, r[2] as f32, 0.0]);
            }
        }
    }

    let mut vbd_state = VbdMeshState {
        pos_mass,
        target_pin,
        rest_pos,
        row_ptr: row_ptr_usize.iter().map(|&x| x as u32).collect(),
        col_idx: col_idx_usize.iter().map(|&x| x as u32).collect(),
        edge_weights: weights.iter().map(|&w| w as f32).collect(),
        color_verts,
    };
    let params = VbdStepParams {
        dt: req.dt,
        stretch_k: req.stretch_k,
        iterations: req.iterations.max(1),
        plane: req.plane,
        extra_planes,
        color_groups,
    };

    if let Some(a) = avbd {
        let avbd_p = AvbdParams {
            penalty_growth: a.penalty_growth,
            max_kappa: a.max_kappa,
            relax_omega: a.relax_omega,
            friction_mu: a.friction_mu,
        };
        gpu.step_surface_avbd(&params, &avbd_p, &mut vbd_state)?;
    } else {
        gpu.step_surface_vbd(&params, &mut vbd_state)?;
    }

    let inv_dt = 1.0 / dt;
    for i in 0..n {
        if spec.pinned[i] {
            state.velocities[i] = [0.0; 3];
            continue;
        }
        let pm = vbd_state.pos_mass[i];
        let x_new = [f64::from(pm[0]), f64::from(pm[1]), f64::from(pm[2])];
        let x_old = state.positions[i];
        state.velocities[i] = [
            (x_new[0] - x_old[0]) * inv_dt,
            (x_new[1] - x_old[1]) * inv_dt,
            (x_new[2] - x_old[2]) * inv_dt,
        ];
        state.positions[i] = x_new;
    }
    state.step = state.step.saturating_add(1);
    state.time =
        kerf_model::Time::from_flicks(state.time.flicks().saturating_add(spec.step_flicks));
    Some(())
}

/// Process-wide `wgpu` implementation of [`kerf_world::backend::SimGpuBackend`].
pub struct WgpuSimBackend;

impl SimGpuBackend for WgpuSimBackend {
    fn create_mpm_session(&self, solver: &MpmSolver) -> Option<Box<dyn GpuMpmHandle>> {
        let gpu = kerf_gpu::shared()?;
        let (params, state, perm, is_liquid, _substeps) = pack_mpm_batch(solver, 1.0 / 24.0)?;
        let session = gpu.create_mpm_session(params, &state, 1)?;
        Some(Box::new(WgpuMpmSessionHandle {
            gpu,
            session,
            perm,
            is_liquid,
        }))
    }

    fn step_mpm_one(&self, solver: &mut MpmSolver, dt: f64) -> Option<MpmStepStats> {
        step_mpm_solver_gpu(solver, dt)
    }

    fn step_mpm_batch_solvers(
        &self,
        solvers: &mut [MpmSolver],
        dt: f64,
    ) -> Option<Vec<MpmStepStats>> {
        step_mpm_batch_solvers_gpu(solvers, dt)
    }

    fn step_mpm_coupled(
        &self,
        solver: &mut MpmSolver,
        dt: f64,
        solids: &[DynamicSolid],
    ) -> Option<(Vec<SolidReaction>, MpmStepStats)> {
        step_mpm_coupled_gpu(solver, dt, solids)
    }

    fn step_mpm_batch_coupled(
        &self,
        solvers: &mut [MpmSolver],
        dt: f64,
        per_env_solids: &[Vec<DynamicSolid>],
    ) -> Option<(Vec<Vec<SolidReaction>>, Vec<MpmStepStats>)> {
        step_mpm_batch_coupled_gpu(solvers, dt, per_env_solids)
    }

    fn step_fluid(
        &self,
        grid: &mut FluidGrid,
        emitters: &[FluidEmitter],
        dt: f32,
    ) -> Option<FluidStepStats> {
        step_fluid_grid_gpu(grid, emitters, dt)
    }

    fn step_surface_vbd(
        &self,
        spec: &SurfaceMeshSpec,
        state: &mut SurfaceState,
        req: &VbdSurfaceRequest,
    ) -> Option<()> {
        step_surface_vbd_gpu(spec, state, req)
    }

    fn step_surface_avbd(
        &self,
        spec: &SurfaceMeshSpec,
        state: &mut SurfaceState,
        req: &VbdSurfaceRequest,
        avbd: &AvbdSurfaceConfig,
    ) -> Option<()> {
        step_surface_vbd_gpu_inner(spec, state, req, Some(avbd))
    }

    fn run_geode_capsule_step(
        &self,
        capsule: &kerf_oracle::ModelCapsule,
        budget: &kerf_oracle::ComputeBudget,
        input: &kerf_oracle::VariationalStepInput<'_>,
        memory: &mut kerf_oracle::VariationalStepMemory,
    ) -> Option<Vec<f32>> {
        kerf_gpu::shared()?.run_geode_step(capsule, budget, input, memory)
    }

    fn build_geode_spd_operator(
        &self,
        capsule: &kerf_oracle::ModelCapsule,
        budget: &kerf_oracle::ComputeBudget,
        input: &kerf_oracle::VariationalStepInput<'_>,
        memory: &mut kerf_oracle::VariationalStepMemory,
    ) -> Option<kerf_oracle::GeodeLinearOperator> {
        kerf_gpu::shared()?.build_geode_spd_operator(capsule, budget, input, memory)
    }

    fn build_geode_spd_operator_from_graph(
        &self,
        capsule: &kerf_oracle::ModelCapsule,
        budget: &kerf_oracle::ComputeBudget,
        graph: &kerf_oracle::GeodeSheafGraph,
        g_phys: &[[f32; 3]],
    ) -> Option<kerf_oracle::GeodeLinearOperator> {
        kerf_gpu::shared()?.build_geode_spd_operator_from_graph(capsule, budget, graph, g_phys)
    }

    fn apply_geode_sgs_flux(
        &self,
        capsule: &kerf_oracle::ModelCapsule,
        budget: &kerf_oracle::ComputeBudget,
        u_bricks: &mut [[f32; 3]],
        edges: &[(u32, u32, [f32; 3], f32)],
        dt: f32,
        voxel_size: f32,
    ) -> Option<kerf_oracle::GeodeSgsReport> {
        kerf_gpu::shared()?.apply_geode_sgs_flux(capsule, budget, u_bricks, edges, dt, voxel_size)
    }

    fn run_opgraph_capsule(
        &self,
        capsule: &kerf_oracle::ModelCapsule,
        budget: &kerf_oracle::ComputeBudget,
        inputs: &kerf_oracle::TensorF32InputMap<'_>,
    ) -> Option<kerf_oracle::TensorF32Map> {
        kerf_gpu::shared()?.run_opgraph(capsule, budget, inputs)
    }

    fn has_gpu(&self) -> bool {
        kerf_gpu::shared().is_some()
    }

    fn eval_point_wrangle(
        &self,
        req: kerf_world::backend::PointWrangleRequest<'_>,
        uniforms: &[[f32; 4]],
        packed_points: &[[f32; 4]],
        point_count: usize,
    ) -> Option<Vec<[f32; 4]>> {
        if point_count == 0 {
            return Some(Vec::new());
        }
        let gpu = kerf_gpu::shared()?;
        gpu.dispatch_cached_point_kernel(
            kerf_gpu::PointKernelSpec {
                fingerprint: req.fingerprint,
                wgsl: req.wgsl,
                entry_point: req.entry_point,
                workgroup_size: req.workgroup_size,
            },
            uniforms,
            packed_points,
            point_count,
        )
    }
}

/// Construct the shared [`SimGpuBackend`] handle registered by `kerf-engine`.
pub fn wgpu_sim_backend() -> Arc<dyn SimGpuBackend> {
    Arc::new(WgpuSimBackend)
}

mod aov;
#[cfg(test)]
use aov::{env_norm3, pack_env_scene_tris, shade_env_surface_aovs};
pub use aov::{wgpu_aov_render_backend, WgpuAovRenderBackend};

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::lie::Se3;
    use kerf_geom::sop::seed_box;
    use kerf_sim::fluid::FluidConfig;
    use kerf_sim::mpm::MpmConfig;
    use kerf_world::backend::{AovRenderBackend, MeshAovCamera, MeshAovSceneRequest};
    use kerf_world::volume::{render_sparse_volume_exr_cpu, VolumeRenderConfig};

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

        let backend = WgpuSimBackend;
        if let Some(mut handle) = backend.create_mpm_session(&mpm) {
            assert!(handle.step(2, (1.0 / 48.0) as f32));
            assert!(handle.download_into(&mut mpm));
            let st = mpm.stats(2);
            assert_eq!(st.particle_count, mpm.particles().len());
            assert!(st.center_of_mass[1].is_finite());
        } else if let Some(st) = step_mpm_solver_gpu(&mut mpm, 1.0 / 24.0) {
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
            radius: 0.12,
            density_rate: 8.0,
            temperature: 900.0,
            fuel_rate: 0.0,
            velocity: [0.0, 1.0, 0.0],
        }];
        if let Some(st) = step_fluid_grid_gpu(&mut grid, &emitters, 1.0 / 24.0) {
            assert!(st.total_density_mass > 0.0);
        } else {
            let st = grid.step(&emitters, 1.0 / 24.0);
            assert!(st.total_density_mass > 0.0);
        }

        // Verify unified ACEScg 7-channel EXR volume backend matches CPU reference (or falls back cleanly).
        let (rho, temp) = grid.extract_sparse_volumes(1e-4);
        let vcfg = VolumeRenderConfig {
            width: 32,
            height: 32,
            camera_pos: [0.0, 0.4, 1.4],
            camera_target: [0.0, 0.3, 0.0],
            shadow_steps: 8,
            ..VolumeRenderConfig::default()
        };
        let (cpu_img, cpu_stats) = render_sparse_volume_exr_cpu(&rho, Some(&temp), &vcfg);
        assert!(cpu_stats.occupied_pixels > 0);
        if let Some((gpu_img, gpu_stats)) =
            WgpuAovRenderBackend.render_sparse_volume_exr(&rho, Some(&temp), &vcfg)
        {
            assert_eq!(gpu_stats.width, cpu_stats.width);
            assert_eq!(gpu_stats.height, cpu_stats.height);
            assert!(gpu_stats.occupied_pixels > 0);
            for ch in ["R", "G", "B", "A", "depth.Z", "density", "emission"] {
                let c_vals = cpu_img.channels.get(ch).unwrap();
                let g_vals = gpu_img.channels.get(ch).unwrap();
                assert_eq!(c_vals.len(), g_vals.len());
                let max_diff = c_vals
                    .iter()
                    .zip(g_vals.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 0.05,
                    "GPU vs CPU volume AOV channel `{ch}` diverged by {max_diff}"
                );
            }
        }
    }

    #[test]
    fn env_mesh_aov_visibility_buffer_matches_analytical_depth_flow_and_ground() {
        let cube = seed_box([0.4, 0.4, 0.4], [1, 1, 1]).unwrap();
        let positions: Vec<[f64; 3]> = cube
            .positions
            .iter()
            .map(|p| [p[0], p[1] + 0.3, p[2]])
            .collect();
        // Previous frame shifted -0.1 m along +X (so backward motion points toward -X / left).
        let prev_positions: Vec<[f64; 3]> =
            positions.iter().map(|p| [p[0] - 0.1, p[1], p[2]]).collect();
        let triangles = cube.triangulate_point_indices();
        let tri_normals: Vec<[f64; 3]> = triangles
            .iter()
            .map(|&[a, b, c]| {
                let p0 = positions[a as usize];
                let p1 = positions[b as usize];
                let p2 = positions[c as usize];
                let u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let v = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                env_norm3(
                    [
                        u[1] * v[2] - u[2] * v[1],
                        u[2] * v[0] - u[0] * v[2],
                        u[0] * v[1] - u[1] * v[0],
                    ],
                    [0.0, 1.0, 0.0],
                )
            })
            .collect();
        let tri_colors = vec![[0.8f32, 0.25, 0.2]; triangles.len()];
        let tri_entity_ids = vec![1000u32; triangles.len()];

        // Y-up camera pose matching `SimEnv::resolved_camera_poses()` (`+X` right, `+Y` screen-down = world `-Y`, `+Z` forward).
        let eye = [0.0, 0.5, 2.0];
        let target = [0.0, 0.3, 0.0];
        let fwd = env_norm3(
            [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]],
            [0.0, 0.0, -1.0],
        );
        let right = env_norm3([-fwd[2], 0.0, fwd[0]], [1.0, 0.0, 0.0]);
        let down = env_norm3(
            [
                fwd[1] * right[2] - fwd[2] * right[1],
                fwd[2] * right[0] - fwd[0] * right[2],
                fwd[0] * right[1] - fwd[1] * right[0],
            ],
            [0.0, -1.0, 0.0],
        );
        let cam_pose = Se3::new(kerf_geom::lie::Quat::from_basis(right, down, fwd), eye);
        let req = MeshAovSceneRequest {
            positions: &positions,
            prev_positions: &prev_positions,
            triangles: &triangles,
            tri_normals: &tri_normals,
            tri_colors: &tri_colors,
            tri_entity_ids: &tri_entity_ids,
            ground_y: 0.0,
            light_dir: env_norm3([0.45, 0.82, 0.35], [0.0, 1.0, 0.0]),
            light_color: [1.0, 0.98, 0.94],
            ambient: [0.14, 0.16, 0.20],
            camera: MeshAovCamera {
                width: 32,
                height: 24,
                fov_y_deg: 50.0,
                pose: cam_pose,
                prev_pose: cam_pose,
            },
        };

        // Always verify exact visibility-buffer CPU raster path (identical math to GPU vis_emit_aovs).
        let packed = pack_env_scene_tris(&req);
        assert!(!packed.tris.is_empty());
        let rtris = kerf_raster::zbuf::RasterTris {
            tris: &packed.tris,
            stride: kerf_gpu::depth::RASTER_MOTION_STRIDE as usize,
            materials: &[],
            textures: &[],
        };
        let vis = kerf_raster::zbuf::visibility(&rtris, (32, 24));
        let saovs = kerf_raster::zbuf::surface_aovs(&rtris, None, &vis, (32, 24), &packed.camera);
        let out = shade_env_surface_aovs(&req, &saovs, &packed.packed_to_src);

        // Center pixel hits the cube (entity 1000), near front face at ~1.8 m, with non-zero backward flow.
        let center = 12 * 32 + 16;
        assert_eq!(out.entity_id[center], 1000);
        assert!(
            (out.depth[center] - 1.8).abs() < 0.25,
            "cube center depth {}",
            out.depth[center]
        );
        assert!(
            out.motion_bwd[2 * center].abs() > 0.2,
            "expected non-zero backward horizontal flow on moving cube, got {:?}",
            &out.motion_bwd[2 * center..2 * center + 2]
        );
        // Bottom corner hits ground plane (entity 1); top corner hits sky (entity 0, +inf depth).
        assert_eq!(out.entity_id[23 * 32 + 1], 1);
        assert_eq!(out.entity_id[0], 0);
        assert!(out.depth[0].is_infinite());

        // If a GPU device is available, confirm WgpuAovRenderBackend matches pixel-for-pixel.
        if let Some(gpu_out) = WgpuAovRenderBackend.render_scene_mesh_aovs(&req) {
            assert_eq!(gpu_out.entity_id, out.entity_id);
            let max_depth_diff = gpu_out
                .depth
                .iter()
                .zip(out.depth.iter())
                .filter(|(a, b)| a.is_finite() && b.is_finite())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_depth_diff < 1e-3,
                "GPU vs CPU rasterizer depth diverged by {max_depth_diff}"
            );
        }
    }
}
