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

use kerf_gpu::fluid::{FluidAdvectParams, FluidProjectParams, MacVelocitySlice, SparseBrickGrid};
use kerf_gpu::{
    AvbdParams, Gpu, GpuMpmSession, MpmBatchParams, MpmBatchState, MpmGpuMaterial, VbdMeshState,
    VbdStepParams,
};
use kerf_sim::fluid::{FluidEmitter, FluidGrid, FluidStepStats};
use kerf_sim::mpm::{lame_params, MpmMaterial, MpmSolver, MpmStepStats};
use kerf_sim::surface::{SurfaceElasticModel, SurfaceMeshSpec, SurfaceState, VertexColoring};
use kerf_world::backend::{AvbdSurfaceConfig, GpuMpmHandle, SimGpuBackend, VbdSurfaceRequest};

fn convert_mpm_material(mat: MpmMaterial) -> MpmGpuMaterial {
    match mat {
        MpmMaterial::Liquid {
            bulk_modulus,
            gamma,
            viscosity,
        } => MpmGpuMaterial::Liquid {
            bulk_modulus: bulk_modulus as f32,
            gamma: gamma as f32,
            viscosity: viscosity as f32,
        },
        MpmMaterial::NeoHookean {
            youngs_modulus,
            poisson_ratio,
        } => {
            let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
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
            let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
            MpmGpuMaterial::Snow {
                mu: mu as f32,
                lambda: lambda as f32,
                critical_compression: critical_compression as f32,
                critical_stretch: critical_stretch as f32,
                hardening: hardening as f32,
            }
        }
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

fn pack_mpm_batch(
    solver: &MpmSolver,
    dt: f64,
) -> Option<(MpmBatchParams, MpmBatchState, Vec<usize>, bool, usize)> {
    if !dt.is_finite() || dt <= 0.0 || solver.particles().is_empty() {
        return None;
    }
    let cfg = solver.config();
    if !matches!(cfg.integrator, kerf_sim::MpmIntegrator::ExplicitApic) || cfg.flip_ratio > 0.0 {
        return None;
    }
    let gpu_mat = convert_mpm_material(cfg.material);
    let substeps = solver.compute_cfl_substeps(dt);
    let sub_dt = (dt / substeps as f64) as f32;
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
        dt: sub_dt,
        substeps: substeps as u32,
        boundary_pad: cfg.boundary_pad as u32,
        damping: cfg.linear_damping as f32,
        friction: cfg.boundary_friction as f32,
        material: gpu_mat,
    };

    // Spatially sort along the 3D Morton Z-curve so GPU workgroups coalesce P2G/G2P memory access.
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
        let Some(p) = particles.get_mut(orig_i) else {
            continue;
        };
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
}

/// Step a batch of homogeneous [`MpmSolver`] environments (`batch_size >= 1`) in one GPU command
/// submission using per-environment grid slices and Morton Z-order sorting.
pub fn step_mpm_batch_solvers_gpu(solvers: &mut [MpmSolver], dt: f64) -> Option<Vec<MpmStepStats>> {
    if solvers.is_empty() || !dt.is_finite() || dt <= 0.0 {
        return None;
    }
    if solvers.len() == 1 {
        return step_mpm_solver_gpu(&mut solvers[0], dt).map(|s| vec![s]);
    }
    let gpu = kerf_gpu::shared()?;
    let ref_cfg = solvers[0].config().clone();
    let p_per_env = solvers[0].particles().len();
    if p_per_env == 0 {
        return None;
    }
    // Verify homogeneous ExplicitApic (non-FLIP) grid geometry, material, and particle count.
    let ref_mat = convert_mpm_material(ref_cfg.material);
    let mut max_substeps = 1usize;
    for s in solvers.iter() {
        let c = s.config();
        if !matches!(c.integrator, kerf_sim::MpmIntegrator::ExplicitApic)
            || c.flip_ratio > 0.0
            || s.particles().len() != p_per_env
            || c.dims != ref_cfg.dims
            || c.origin != ref_cfg.origin
            || c.voxel_size != ref_cfg.voxel_size
            || convert_mpm_material(c.material) != ref_mat
        {
            return None;
        }
        max_substeps = max_substeps.max(s.compute_cfl_substeps(dt));
    }

    let batch_size = solvers.len();
    let total = batch_size * p_per_env;
    let is_liquid = matches!(ref_cfg.material, MpmMaterial::Liquid { .. });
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
        dims: [
            ref_cfg.dims[0] as u32,
            ref_cfg.dims[1] as u32,
            ref_cfg.dims[2] as u32,
        ],
        batch_size: batch_size as u32,
        particles_per_env: p_per_env as u32,
        origin: [
            ref_cfg.origin[0] as f32,
            ref_cfg.origin[1] as f32,
            ref_cfg.origin[2] as f32,
        ],
        voxel_size: ref_cfg.voxel_size as f32,
        gravity: [
            ref_cfg.gravity[0] as f32,
            ref_cfg.gravity[1] as f32,
            ref_cfg.gravity[2] as f32,
        ],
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
    gpu.step_mpm_batch(&params, &mut state)?;

    for (sorted_i, &orig_global) in perm.iter().enumerate() {
        let env_i = orig_global / p_per_env;
        let local_i = orig_global % p_per_env;
        let Some(p) = solvers[env_i].particles_mut().get_mut(local_i) else {
            continue;
        };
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
    Some(solvers.iter().map(|s| s.stats(max_substeps)).collect())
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

/// Step an [`MpmSolver`] for duration `dt` on the shared `kerf-gpu` device in a single command
/// submission using fused G2P2G (`substeps` internal CFL iterations), Morton Z-order particle
/// sorting, and full Liquid / Neo-Hookean / Snow 3×3 SVD constitutive support.
///
/// Returns `None` when no GPU device is available or `KERF_GPU=0`.
pub fn step_mpm_solver_gpu(solver: &mut MpmSolver, dt: f64) -> Option<MpmStepStats> {
    let gpu = kerf_gpu::shared()?;
    let (params, mut state, perm, is_liquid, substeps) = pack_mpm_batch(solver, dt)?;
    gpu.step_mpm_batch(&params, &mut state)?;
    unpack_mpm_batch(solver, &state, &perm, is_liquid);
    Some(solver.stats(substeps))
}

/// Step a 3D MAC [`FluidGrid`] by `dt`, offloading Hodge–Helmholtz Multigrid/SOR pressure
/// projection and 2nd-order clamped MacCormack scalar advection onto the shared `kerf-gpu` device.
///
/// Returns `None` if no GPU device is available so the caller transparently uses the CPU solver.
pub fn step_fluid_grid_gpu(
    grid: &mut FluidGrid,
    emitters: &[FluidEmitter],
    dt: f32,
) -> Option<FluidStepStats> {
    let gpu = kerf_gpu::shared()?;
    let reg = kerf_oracle::global_oracle_registry();
    let sgs = reg.embedded.variational_step.as_deref().filter(|s| s.descriptor().kind != kerf_oracle::OracleBackendKind::ZeroModel);
    let (stats, used_gpu) = grid.step_with_gpu_hooks_and_sgs(
        emitters,
        dt,
        sgs,
        |dims, voxel_size, sor_iters, omega, open_top, u, v, w| {
            gpu.fluid_project_mac_3d(
                FluidProjectParams { dims: [dims[0] as u32, dims[1] as u32, dims[2] as u32], voxel_size, sor_iters: sor_iters as u32, omega, open_top },
                u, v, w,
            )
        },
        |dims, voxel_size, sub_dt, dissipation, u, v, w, scalar| {
            let u_dims = [dims[0] as u32, dims[1] as u32, dims[2] as u32];
            let adv_p = FluidAdvectParams { dims: u_dims, voxel_size, dt: sub_dt, dissipation };
            if dims[0] >= 16 && dims[1] >= 16 && dims[2] >= 16 {
                let bricks = SparseBrickGrid::from_scalar_field(u_dims, scalar, 1e-4, 1);
                if bricks.skipped_fraction() >= 0.40 {
                    return gpu.fluid_sparse_advect_scalar_3d(adv_p, &bricks, MacVelocitySlice { u, v, w }, scalar);
                }
            }
            gpu.fluid_advect_scalar_3d(adv_p, u, v, w, scalar)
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

#[inline]
fn norm3_f32(a: [f32; 3]) -> [f32; 3] {
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if len > 1e-12 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn cross3_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Process-wide `wgpu` implementation of [`kerf_world::backend::AovRenderBackend`] executing the
/// shared GPU sparse $8^3$ DDA volume raymarcher (`volume.wgsl`, `VolumeShadeMode::AcesCgExr`).
pub struct WgpuAovRenderBackend;

impl kerf_world::backend::AovRenderBackend for WgpuAovRenderBackend {
    fn render_sparse_volume_exr(
        &self,
        density: &kerf_geom::vdb::SparseVolume,
        temperature: Option<&kerf_geom::vdb::SparseVolume>,
        cfg: &kerf_world::volume::VolumeRenderConfig,
    ) -> Option<(
        kerf_interchange::exr::ExrImage,
        kerf_world::volume::VolumeRenderStats,
    )> {
        use kerf_color::Gamut;
        use kerf_gpu::volume::{SparseVolumeView, VolumeRaymarchParams, VolumeShadeMode};
        use kerf_interchange::exr::ExrImage;
        use kerf_world::volume::VolumeRenderStats;

        let gpu = kerf_gpu::shared()?;
        let w = cfg.width.max(1);
        let h = cfg.height.max(1);
        let npix = (w as usize).checked_mul(h as usize)?;

        let forward = norm3_f32([
            cfg.camera_target[0] - cfg.camera_pos[0],
            cfg.camera_target[1] - cfg.camera_pos[1],
            cfg.camera_target[2] - cfg.camera_pos[2],
        ]);
        let right = norm3_f32(cross3_f32(forward, cfg.camera_up));
        let up = cross3_f32(right, forward);
        let down = [-up[0], -up[1], -up[2]];
        let half_h = (cfg.fov_deg.clamp(5.0, 140.0).to_radians() * 0.5).tan();
        let focal = (0.5 * h as f32) / half_h.max(1e-6);

        let params = VolumeRaymarchParams {
            width: w,
            height: h,
            cam_right: right,
            cam_down: down,
            cam_forward: forward,
            cam_center: [0.5 * w as f32, 0.5 * h as f32],
            cam_focal: focal,
            cam_height: h as f32,
            near_times_height: 0.0,
            eye_vol: cfg.camera_pos,
            world_to_vol: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            light_dir_vol: norm3_f32(cfg.light_dir),
            key_color: cfg.light_color_acescg,
            ambient: cfg.ambient_color_acescg,
            albedo: cfg.smoke_albedo,
            flat_id: [0.0; 3],
            shade_mode: VolumeShadeMode::AcesCgExr,
            micro_step: (density.voxel_size * cfg.step_ratio.clamp(0.2, 2.0)).max(1e-4),
            extinction: cfg.extinction,
            phase_g: cfg.phase_g.clamp(-0.95, 0.95),
            shadow_steps: cfg.shadow_steps as u32,
            blackbody_t0: cfg.emission_threshold_kelvin,
            blackbody_scale: cfg.emission_scale,
        };
        fn vol_view(v: &kerf_geom::vdb::SparseVolume) -> SparseVolumeView<'_> {
            SparseVolumeView {
                dims: [v.dims[0] as u32, v.dims[1] as u32, v.dims[2] as u32],
                block_dims: [
                    v.block_dims[0] as u32,
                    v.block_dims[1] as u32,
                    v.block_dims[2] as u32,
                ],
                origin: v.origin,
                voxel_size: v.voxel_size,
                background: v.background,
                block_index: &v.block_index,
                blocks_flat: v.blocks.as_flattened(),
            }
        }
        let rho_view = vol_view(density);
        let temp_view = temperature.map(vol_view);

        let (rgba, aov) = gpu.raymarch_sparse_volume_acescg_aov(&params, rho_view, temp_view)?;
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

        for i in 0..npix {
            let r = rgba[4 * i];
            let g = rgba[4 * i + 1];
            let b = rgba[4 * i + 2];
            let a = rgba[4 * i + 3];
            let z = aov[4 * i];
            let d = aov[4 * i + 1];
            let e = aov[4 * i + 2];

            r_ch.push(r);
            g_ch.push(g);
            b_ch.push(b);
            a_ch.push(a);
            z_ch.push(z);
            d_ch.push(d);
            e_ch.push(e);

            if a > 1e-3 || e > 1e-4 {
                occupied_pixels += 1;
            }
            if a > max_alpha {
                max_alpha = a;
            }
            if e > max_emission {
                max_emission = e;
            }
            for (c, val) in [r, g, b].into_iter().enumerate() {
                if val > peak_radiance[c] {
                    peak_radiance[c] = val;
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

        Some((
            img,
            VolumeRenderStats {
                width: w,
                height: h,
                occupied_pixels,
                max_alpha,
                max_emission,
                peak_radiance_acescg: peak_radiance,
            },
        ))
    }

    fn render_scene_mesh_aovs(
        &self,
        req: &kerf_world::backend::MeshAovSceneRequest<'_>,
    ) -> Option<kerf_world::backend::MeshAovFrameOutput> {
        let gpu = kerf_gpu::shared()?;
        let w = req.camera.width.max(1);
        let h = req.camera.height.max(1);
        let packed = pack_env_scene_tris(req);
        let surface_aovs = if packed.tris.is_empty() {
            empty_surface_aovs(w as usize, h as usize)
        } else {
            let mut frame = gpu.frame();
            let binned = frame.bin_meshes(
                &packed.tris,
                kerf_gpu::depth::RASTER_MOTION_STRIDE,
                (w, h),
                (packed.tile_shift, packed.max_nodes),
                None,
                &[],
            )?;
            let aovs = frame.vis_emit_aovs(&binned, None, &packed.camera)?;
            frame.read_surface_aovs(&aovs)?
        };
        Some(shade_env_surface_aovs(
            req,
            &surface_aovs,
            &packed.packed_to_src,
        ))
    }
}

struct PackedEnvScene {
    tris: Vec<f32>,
    packed_to_src: Vec<usize>,
    tile_shift: u32,
    max_nodes: u32,
    camera: kerf_raster::zbuf::SurfaceCamera,
}

#[derive(Clone, Copy)]
struct EnvCutVertex {
    seen: [f64; 3],
    of: [f64; 3],
}

fn env_cut_near(corners: &[EnvCutVertex; 3], near: f64) -> ([EnvCutVertex; 4], usize) {
    let mut out = [corners[0]; 4];
    let mut len = 0usize;
    for i in 0..3 {
        let a = corners[i];
        let b = corners[(i + 1) % 3];
        let a_in = a.seen[2] >= near;
        let b_in = b.seen[2] >= near;
        if a_in && len < 4 {
            out[len] = a;
            len += 1;
        }
        if a_in != b_in {
            let denom = b.seen[2] - a.seen[2];
            let t = if denom.abs() > 1e-12 {
                ((near - a.seen[2]) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let lerp3 = |u: [f64; 3], v: [f64; 3]| {
                [
                    u[0] + (v[0] - u[0]) * t,
                    u[1] + (v[1] - u[1]) * t,
                    u[2] + (v[2] - u[2]) * t,
                ]
            };
            if len < 4 {
                out[len] = EnvCutVertex {
                    seen: lerp3(a.seen, b.seen),
                    of: lerp3(a.of, b.of),
                };
                len += 1;
            }
        }
    }
    (out, len)
}

#[inline]
fn env_dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn env_norm3(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = env_dot3(a, a).sqrt();
    if len > 1e-12 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        fallback
    }
}

fn empty_surface_aovs(w: usize, h: usize) -> kerf_raster::zbuf::SurfaceAovs {
    let mut words = vec![0u32; w * h * kerf_raster::zbuf::SURFACE_AOV_WORDS];
    for px in words
        .as_chunks_mut::<{ kerf_raster::zbuf::SURFACE_AOV_WORDS }>()
        .0
    {
        px[12] = kerf_raster::zbuf::VIS_EMPTY;
        px[13] = kerf_raster::zbuf::VIS_EMPTY;
        px[15] = kerf_raster::zbuf::VIS_EMPTY;
    }
    kerf_raster::zbuf::SurfaceAovs { w, h, words }
}

fn pack_env_scene_tris(req: &kerf_world::backend::MeshAovSceneRequest<'_>) -> PackedEnvScene {
    const SAMPLES: usize = 2;
    const NEAR: f64 = 1e-4;

    let w = req.camera.width.max(1) as usize;
    let h = req.camera.height.max(1) as usize;
    let pose = req.camera.pose;
    let pose_inv = pose.inverse();
    let prev_inv = req.camera.prev_pose.inverse();

    let right = pose.rot.rotate_vec([1.0, 0.0, 0.0]);
    let down = pose.rot.rotate_vec([0.0, 1.0, 0.0]);
    let forward = pose.rot.rotate_vec([0.0, 0.0, 1.0]);
    let eye = pose.trans;

    let fov_rad = req.camera.fov_y_deg.clamp(5.0, 160.0).to_radians();
    let fy = 0.5 * (h as f64) / (0.5 * fov_rad).tan();
    let cx = 0.5 * (w as f64);
    let cy = 0.5 * (h as f64);

    let camera = kerf_raster::zbuf::SurfaceCamera {
        right: [right[0] as f32, right[1] as f32, right[2] as f32],
        down: [down[0] as f32, down[1] as f32, down[2] as f32],
        forward: [forward[0] as f32, forward[1] as f32, forward[2] as f32],
        focal: fy as f32,
        center: [cx as f32, cy as f32],
        eye: [eye[0] as f32, eye[1] as f32, eye[2] as f32],
        height: 1.0,
        next: Some(kerf_raster::zbuf::NextCamera {
            focal: fy as f32,
            center: [cx as f32, cy as f32],
            near: NEAR as f32,
        }),
    };

    if req.triangles.is_empty() {
        return PackedEnvScene {
            tris: Vec::new(),
            packed_to_src: Vec::new(),
            tile_shift: kerf_gpu::depth::RASTER_TILE_SHIFTS[0],
            max_nodes: 0,
            camera,
        };
    }

    let seen: Vec<[f64; 3]> = req
        .positions
        .iter()
        .map(|&p| pose_inv.apply_point(p))
        .collect();
    let prev_seen: Vec<[f64; 3]> = req
        .prev_positions
        .iter()
        .map(|&p| prev_inv.apply_point(p))
        .collect();

    let sub_w = (w * SAMPLES) as f64;
    let sub_h = (h * SAMPLES) as f64;
    let max_sx = (w * SAMPLES - 1) as u32;
    let max_sy = (h * SAMPLES - 1) as u32;
    let tile_grids = kerf_gpu::depth::RASTER_TILE_SHIFTS.map(|shift| {
        (
            shift + SAMPLES.trailing_zeros(),
            (w as u32).div_ceil(1 << shift),
            (h as u32).div_ceil(1 << shift),
        )
    });
    let mut node_budget = [0u64; kerf_gpu::depth::RASTER_TILE_SHIFTS.len()];

    let own_edge = |(px, py): (f64, f64), (qx, qy): (f64, f64)| {
        let (dx, dy) = (qx - px, qy - py);
        dy < 0.0 || (dy == 0.0 && dx > 0.0)
    };
    let onto = |cut: EnvCutVertex| {
        let by = (fy / cut.seen[2]) * (SAMPLES as f64);
        (
            cx * (SAMPLES as f64) + cut.seen[0] * by,
            cy * (SAMPLES as f64) + cut.seen[1] * by,
            cut,
        )
    };
    let mix3 = |arr: &[[f64; 3]; 3], of: [f64; 3]| -> [f64; 3] {
        [
            arr[0][0] * of[0] + arr[1][0] * of[1] + arr[2][0] * of[2],
            arr[0][1] * of[0] + arr[1][1] * of[1] + arr[2][1] * of[2],
            arr[0][2] * of[0] + arr[1][2] * of[1] + arr[2][2] * of[2],
        ]
    };

    let stride = kerf_gpu::depth::RASTER_MOTION_STRIDE as usize;
    let mut tris = Vec::with_capacity(req.triangles.len() * stride);
    let mut packed_to_src = Vec::with_capacity(req.triangles.len());

    for (src_ti, &[i0, i1, i2]) in req.triangles.iter().enumerate() {
        let corners = [
            EnvCutVertex {
                seen: seen[i0 as usize],
                of: [1.0, 0.0, 0.0],
            },
            EnvCutVertex {
                seen: seen[i1 as usize],
                of: [0.0, 1.0, 0.0],
            },
            EnvCutVertex {
                seen: seen[i2 as usize],
                of: [0.0, 0.0, 1.0],
            },
        ];
        let (cut, cut_len) = env_cut_near(&corners, NEAR);
        if cut_len < 3 {
            continue;
        }
        let tri_prev = [
            prev_seen[i0 as usize],
            prev_seen[i1 as usize],
            prev_seen[i2 as usize],
        ];
        let nw = req.tri_normals[src_ti];
        let eid = req.tri_entity_ids[src_ti];
        let tag_f32 = (eid.min(0x007f_ffff) << 1) as f32;

        for fan in 1..(cut_len - 1) {
            let v0 = onto(cut[0]);
            let mut v1 = onto(cut[fan]);
            let mut v2 = onto(cut[fan + 1]);

            let (ax, ay) = (f64::from(v0.0 as f32), f64::from(v0.1 as f32));
            let (mut bx, mut by) = (f64::from(v1.0 as f32), f64::from(v1.1 as f32));
            let (mut cx_s, mut cy_s) = (f64::from(v2.0 as f32), f64::from(v2.1 as f32));
            let mut area = (bx - ax) * (cy_s - ay) - (by - ay) * (cx_s - ax);
            if area.abs() <= 1e-12 {
                continue;
            }
            if area < 0.0 {
                std::mem::swap(&mut v1, &mut v2);
                std::mem::swap(&mut bx, &mut cx_s);
                std::mem::swap(&mut by, &mut cy_s);
                area = -area;
            }
            let min_x = ax.min(bx).min(cx_s);
            let max_x = ax.max(bx).max(cx_s);
            let min_y = ay.min(by).min(cy_s);
            let max_y = ay.max(by).max(cy_s);
            if max_x < 0.5 || max_y < 0.5 || min_x >= sub_w || min_y >= sub_h {
                continue;
            }
            let sx0 = (min_x - 0.5).floor().max(0.0) as u32;
            let sx1 = ((max_x - 0.5).ceil().max(0.0) as u32).min(max_sx);
            let sy0 = (min_y - 0.5).floor().max(0.0) as u32;
            let sy1 = ((max_y - 0.5).ceil().max(0.0) as u32).min(max_sy);
            if sx0 > sx1 || sy0 > sy1 {
                continue;
            }
            for (budget, (sub_shift, tiles_x, tiles_y)) in node_budget.iter_mut().zip(tile_grids) {
                let tx0 = sx0 >> sub_shift;
                let tx1 = (sx1 >> sub_shift).min(tiles_x - 1);
                let ty0 = sy0 >> sub_shift;
                let ty1 = (sy1 >> sub_shift).min(tiles_y - 1);
                *budget += u64::from(tx1 - tx0 + 1) * u64::from(ty1 - ty0 + 1);
            }

            let own0 = own_edge((bx, by), (cx_s, cy_s));
            let own1 = own_edge((cx_s, cy_s), (ax, ay));
            let own2 = own_edge((ax, ay), (bx, by));
            let owns_f32 =
                (u32::from(own0) | (u32::from(own1) << 1) | (u32::from(own2) << 2)) as f32;

            let p0 = mix3(&tri_prev, v0.2.of);
            let p1 = mix3(&tri_prev, v1.2.of);
            let p2 = mix3(&tri_prev, v2.2.of);

            tris.extend_from_slice(&[
                v0.0 as f32,
                v0.1 as f32,
                (1.0 / v0.2.seen[2]) as f32,
                v1.0 as f32,
                v1.1 as f32,
                (1.0 / v1.2.seen[2]) as f32,
                v2.0 as f32,
                v2.1 as f32,
                (1.0 / v2.2.seen[2]) as f32,
                nw[0] as f32,
                nw[1] as f32,
                nw[2] as f32,
                nw[0] as f32,
                nw[1] as f32,
                nw[2] as f32,
                nw[0] as f32,
                nw[1] as f32,
                nw[2] as f32,
                0.0,
                0.0,
                0.0,
                tag_f32,
                area as f32,
                owns_f32,
                p0[0] as f32,
                p0[1] as f32,
                p0[2] as f32,
                p1[0] as f32,
                p1[1] as f32,
                p1[2] as f32,
                p2[0] as f32,
                p2[1] as f32,
                p2[2] as f32,
                0.0,
                0.0,
                0.0,
            ]);
            packed_to_src.push(src_ti);
        }
    }

    let tile_shift = kerf_gpu::depth::raster_tile_shift(node_budget);
    let total_nodes = kerf_gpu::depth::RASTER_TILE_SHIFTS
        .iter()
        .zip(node_budget)
        .find_map(|(shift, nodes)| (*shift == tile_shift).then_some(nodes))
        .unwrap_or(0);

    PackedEnvScene {
        tris,
        packed_to_src,
        tile_shift,
        max_nodes: u32::try_from(total_nodes).unwrap_or(u32::MAX),
        camera,
    }
}

fn shade_env_surface_aovs(
    req: &kerf_world::backend::MeshAovSceneRequest<'_>,
    surface_aovs: &kerf_raster::zbuf::SurfaceAovs,
    packed_to_src: &[usize],
) -> kerf_world::backend::MeshAovFrameOutput {
    let w = req.camera.width.max(1);
    let h = req.camera.height.max(1);
    let n_px = (w as usize) * (h as usize);
    let pose = req.camera.pose;
    let prev_inv = req.camera.prev_pose.inverse();
    let fov_rad = req.camera.fov_y_deg.clamp(5.0, 160.0).to_radians();
    let fy = 0.5 * (h as f64) / (0.5 * fov_rad).tan();
    let fx = fy;
    let cx = 0.5 * (w as f64);
    let cy = 0.5 * (h as f64);
    let orig = pose.trans;
    let light_dir = req.light_dir;
    let light_col = req.light_color;
    let amb = req.ambient;

    let mut rgb = vec![0.0f32; n_px * 3];
    let mut depth = vec![f32::INFINITY; n_px];
    let mut normals_cam = vec![0.0f32; n_px * 3];
    let mut motion_bwd = vec![0.0f32; n_px * 2];
    let mut world_xyz = vec![f32::NAN; n_px * 3];
    let mut entity_id = vec![0u32; n_px];

    for py in 0..h {
        for px in 0..w {
            let idx = (py as usize) * (w as usize) + (px as usize);
            let u = (px as f64 + 0.5 - cx) / fx;
            let v = (py as f64 + 0.5 - cy) / fy;
            let dir_cam = env_norm3([u, v, 1.0], [0.0, 0.0, 1.0]);
            let dir_world = pose.rot.rotate_vec(dir_cam);

            let sp = surface_aovs.at(px as usize, py as usize);
            let mesh_hit = sp
                .triangle
                .and_then(|ti| packed_to_src.get(ti as usize).copied())
                .filter(|_| sp.depth.is_finite() && sp.depth > 0.0);
            let mesh_z = if mesh_hit.is_some() {
                f64::from(sp.depth)
            } else {
                f64::INFINITY
            };

            // Analytical ground plane y = ground_y depth test against GPU-rasterized mesh Z.
            let ground_hit = if dir_world[1].abs() > 1e-9 {
                let t_g = (req.ground_y - orig[1]) / dir_world[1];
                let z_g = t_g * dir_cam[2];
                (t_g > 1e-4 && z_g > 0.0 && z_g < mesh_z).then_some((t_g, z_g))
            } else {
                None
            };

            if let Some((t_g, z_g)) = ground_hit {
                let p_g = [
                    orig[0] + dir_world[0] * t_g,
                    orig[1] + dir_world[1] * t_g,
                    orig[2] + dir_world[2] * t_g,
                ];
                let nw = if dir_world[1] < 0.0 {
                    [0.0, 1.0, 0.0]
                } else {
                    [0.0, -1.0, 0.0]
                };
                let chk = ((p_g[0].floor() as i64) + (p_g[2].floor() as i64)) & 1;
                let col = if chk == 0 {
                    [0.32f32, 0.34, 0.37]
                } else {
                    [0.24f32, 0.26, 0.29]
                };
                let ndl = env_dot3(nw, light_dir).max(0.0) as f32;
                let half_v = env_norm3(
                    [
                        light_dir[0] - dir_world[0],
                        light_dir[1] - dir_world[1],
                        light_dir[2] - dir_world[2],
                    ],
                    light_dir,
                );
                let spec = env_dot3(nw, half_v).max(0.0).powf(24.0) as f32 * 0.25;
                for k in 0..3 {
                    rgb[3 * idx + k] = col[k] * (amb[k] + ndl * light_col[k]) + spec * light_col[k];
                }
                let n_cam = env_norm3(pose.rot.inverse().rotate_vec(nw), [0.0, 0.0, -1.0]);
                depth[idx] = z_g as f32;
                world_xyz[3 * idx] = p_g[0] as f32;
                world_xyz[3 * idx + 1] = p_g[1] as f32;
                world_xyz[3 * idx + 2] = p_g[2] as f32;
                normals_cam[3 * idx] = n_cam[0] as f32;
                normals_cam[3 * idx + 1] = n_cam[1] as f32;
                normals_cam[3 * idx + 2] = n_cam[2] as f32;
                entity_id[idx] = 1;

                let p_prev_cam = prev_inv.apply_point(p_g);
                if p_prev_cam[2] > 1e-4 {
                    let prev_x = cx + fx * (p_prev_cam[0] / p_prev_cam[2]);
                    let prev_y = cy + fy * (p_prev_cam[1] / p_prev_cam[2]);
                    motion_bwd[2 * idx] = (prev_x - (px as f64 + 0.5)) as f32;
                    motion_bwd[2 * idx + 1] = (prev_y - (py as f64 + 0.5)) as f32;
                }
            } else if let Some(src_ti) = mesh_hit {
                let n_cam = sp.normal;
                let nw = env_norm3(
                    pose.rot.rotate_vec([
                        f64::from(n_cam[0]),
                        f64::from(n_cam[1]),
                        f64::from(n_cam[2]),
                    ]),
                    [0.0, 1.0, 0.0],
                );
                let col = req.tri_colors[src_ti];
                let ndl = env_dot3(nw, light_dir).max(0.0) as f32;
                let half_v = env_norm3(
                    [
                        light_dir[0] - dir_world[0],
                        light_dir[1] - dir_world[1],
                        light_dir[2] - dir_world[2],
                    ],
                    light_dir,
                );
                let spec = env_dot3(nw, half_v).max(0.0).powf(24.0) as f32 * 0.25;
                for k in 0..3 {
                    rgb[3 * idx + k] = col[k] * (amb[k] + ndl * light_col[k]) + spec * light_col[k];
                }
                depth[idx] = sp.depth.max(0.0);
                world_xyz[3 * idx] = sp.world[0];
                world_xyz[3 * idx + 1] = sp.world[1];
                world_xyz[3 * idx + 2] = sp.world[2];
                normals_cam[3 * idx] = n_cam[0];
                normals_cam[3 * idx + 1] = n_cam[1];
                normals_cam[3 * idx + 2] = n_cam[2];
                entity_id[idx] = req.tri_entity_ids[src_ti];
                if let Some([mx, my]) = sp.motion {
                    motion_bwd[2 * idx] = mx;
                    motion_bwd[2 * idx + 1] = my;
                }
            } else {
                let sky_t = (py as f32 / h as f32).clamp(0.0, 1.0);
                rgb[3 * idx] = 0.08 + 0.07 * sky_t;
                rgb[3 * idx + 1] = 0.11 + 0.08 * sky_t;
                rgb[3 * idx + 2] = 0.16 + 0.10 * sky_t;
            }
        }
    }

    kerf_world::backend::MeshAovFrameOutput {
        rgb,
        depth,
        normals_cam,
        motion_bwd,
        world_xyz,
        entity_id,
    }
}

/// Construct the shared [`kerf_world::backend::AovRenderBackend`] handle registered by `kerf-engine`.
pub fn wgpu_aov_render_backend() -> Arc<dyn kerf_world::backend::AovRenderBackend> {
    Arc::new(WgpuAovRenderBackend)
}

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
