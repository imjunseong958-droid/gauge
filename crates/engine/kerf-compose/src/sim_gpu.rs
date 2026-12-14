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

use kerf_gpu::fluid::{FluidAdvectParams, FluidProjectParams};
use kerf_gpu::{
    Gpu, GpuMpmSession, MpmBatchParams, MpmBatchState, MpmGpuMaterial, VbdMeshState, VbdStepParams,
};
use kerf_sim::fluid::{FluidEmitter, FluidGrid, FluidStepStats};
use kerf_sim::mpm::{MpmMaterial, MpmSolver, MpmStepStats};
use kerf_sim::surface::{SurfaceMeshSpec, SurfaceState};
use kerf_world::backend::{GpuMpmHandle, SimGpuBackend, VbdSurfaceRequest};

fn pack_mpm_batch(
    solver: &MpmSolver,
    dt: f64,
) -> Option<(MpmBatchParams, MpmBatchState, Vec<usize>, bool, usize)> {
    if !dt.is_finite() || dt <= 0.0 || solver.particles().is_empty() {
        return None;
    }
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
    let is_liquid = matches!(cfg.material, MpmMaterial::Liquid { .. });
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

/// Build greedy graph coloring `(color_groups, color_verts)` from CSR adjacency so every vertex
/// inside a color group forms an independent set for race-free GPU VBD sweeps.
fn greedy_graph_coloring(
    n: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
) -> (Vec<(u32, u32)>, Vec<u32>) {
    let mut color_of = vec![u32::MAX; n];
    let mut used = Vec::new();
    let mut num_colors = 0usize;

    for v in 0..n {
        used.clear();
        for &nb in &col_idx[row_ptr[v]..row_ptr[v + 1]] {
            let c = color_of[nb];
            if c != u32::MAX {
                used.push(c);
            }
        }
        let mut chosen = 0u32;
        while used.contains(&chosen) {
            chosen += 1;
        }
        color_of[v] = chosen;
        num_colors = num_colors.max(chosen as usize + 1);
    }

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_colors];
    for (v, &c) in color_of.iter().enumerate() {
        buckets[c as usize].push(v as u32);
    }

    let mut color_groups = Vec::with_capacity(num_colors);
    let mut color_verts = Vec::with_capacity(n);
    for bucket in buckets {
        let offset = color_verts.len() as u32;
        let count = bucket.len() as u32;
        color_verts.extend(bucket);
        color_groups.push((offset, count));
    }
    (color_groups, color_verts)
}

/// Step a DEC soft surface using GPU Graph-Colored Vertex Block Descent (`kerf-gpu/src/vbd.rs`).
pub fn step_surface_vbd_gpu(
    spec: &SurfaceMeshSpec,
    state: &mut SurfaceState,
    req: &VbdSurfaceRequest,
) -> Option<()> {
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

    let (color_groups, color_verts) = greedy_graph_coloring(n, row_ptr_usize, col_idx_usize);
    let damp = (1.0 - spec.linear_damping * dt).clamp(0.0, 1.0);
    let g = spec.gravity;

    let mut pos_mass = Vec::with_capacity(n);
    let mut target_pin = Vec::with_capacity(n);
    let mut rest_pos = Vec::with_capacity(n);

    let mut pin_k = vec![0.0f32; n];
    for pin in &spec.pins {
        if pin.vertex < n && !spec.pinned[pin.vertex] {
            pin_k[pin.vertex] += (1.0 / pin.compliance.max(1e-6)) as f32;
        }
    }

    for i in 0..n {
        let x = state.positions[i];
        let v = state.velocities[i];
        let r = spec.rest_positions()[i];
        let m = if spec.pinned[i] {
            0.0
        } else {
            (spec.area_density * masses[i]).max(0.0) as f32
        };
        let y = [
            (x[0] + dt * (damp * v[0] + dt * g[0])) as f32,
            (x[1] + dt * (damp * v[1] + dt * g[1])) as f32,
            (x[2] + dt * (damp * v[2] + dt * g[2])) as f32,
        ];
        pos_mass.push([y[0], y[1], y[2], m]);
        target_pin.push([y[0], y[1], y[2], pin_k[i]]);
        rest_pos.push([r[0] as f32, r[1] as f32, r[2] as f32, 0.0]);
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
        color_groups,
    };

    gpu.step_surface_vbd(&params, &mut vbd_state)?;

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
    state.step += 1;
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
        let rho_view = SparseVolumeView {
            dims: [
                density.dims[0] as u32,
                density.dims[1] as u32,
                density.dims[2] as u32,
            ],
            block_dims: [
                density.block_dims[0] as u32,
                density.block_dims[1] as u32,
                density.block_dims[2] as u32,
            ],
            origin: density.origin,
            voxel_size: density.voxel_size,
            background: density.background,
            block_index: &density.block_index,
            blocks_flat: density.blocks.as_flattened(),
        };
        let temp_view = temperature.map(|tg| SparseVolumeView {
            dims: [tg.dims[0] as u32, tg.dims[1] as u32, tg.dims[2] as u32],
            block_dims: [
                tg.block_dims[0] as u32,
                tg.block_dims[1] as u32,
                tg.block_dims[2] as u32,
            ],
            origin: tg.origin,
            voxel_size: tg.voxel_size,
            background: tg.background,
            block_index: &tg.block_index,
            blocks_flat: tg.blocks.as_flattened(),
        });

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
}

/// Construct the shared [`kerf_world::backend::AovRenderBackend`] handle registered by `kerf-engine`.
pub fn wgpu_aov_render_backend() -> Arc<dyn kerf_world::backend::AovRenderBackend> {
    Arc::new(WgpuAovRenderBackend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::sop::seed_box;
    use kerf_sim::fluid::FluidConfig;
    use kerf_sim::mpm::MpmConfig;
    use kerf_world::backend::AovRenderBackend;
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
}
