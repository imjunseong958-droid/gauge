//! GPU 3D MAC staggered-grid Eulerian fluid compute kernels (`fluid.wgsl`) with **Geometric
//! Multigrid V-Cycle** Poisson pressure projection (McAdams et al., SCA 2010), Red–Black SOR,
//! semi-Lagrangian scalar advection, and persistent GPU-resident [`GpuFluidSession`].

use super::*;

mod brick_pool;
mod sparse;
mod sparse_ref;

pub use brick_pool::{
    brick_pool_advect_scalar_cpu, brick_pool_jacobi_diffuse_cpu, SparseBrickPool,
    BRICK_POOL_VOXELS, EMPTY_BRICK_SLOT,
};
pub use sparse_ref::{
    covector_advect_mac_cpu, init_identity_flow_map, init_wave_packet_sgs_state,
    sparse_advect_scalar_cpu, wave_packet_sgs_step_cpu, CovectorAdvectParams, MacVelocityOwned,
    MacVelocitySlice, SparseBrickGrid, WavePacketSgsDeltaStats, WavePacketSgsGpuParams,
    SPARSE_BRICK_DIM,
};

pub(crate) const FLUID_WGSL: &str = include_str!("../fluid.wgsl");

/// Lazily built 3D fluid compute pipelines (SOR + Geometric Multigrid V-Cycle + MacCormack + Sparse 8^3).
pub struct Kernels {
    layout: wgpu::BindGroupLayout,
    maccormack_layout: wgpu::BindGroupLayout,
    compute_divergence: wgpu::ComputePipeline,
    mg_init_rhs: wgpu::ComputePipeline,
    sor_pressure_pass: wgpu::ComputePipeline,
    mg_rbgs_smooth: wgpu::ComputePipeline,
    mg_residual: wgpu::ComputePipeline,
    mg_restrict: wgpu::ComputePipeline,
    mg_prolong_add: wgpu::ComputePipeline,
    subtract_gradient_u: wgpu::ComputePipeline,
    subtract_gradient_v: wgpu::ComputePipeline,
    subtract_gradient_w: wgpu::ComputePipeline,
    advect_scalar: wgpu::ComputePipeline,
    advect_scalar_forward: wgpu::ComputePipeline,
    advect_scalar_maccormack_clamp: wgpu::ComputePipeline,
    sparse: sparse::SparseKernels,
    brick_pool: brick_pool::BrickPoolKernels,
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-fluid-layout"),
            entries: &[
                uniform_entry,
                storage_rw(1),
                storage_rw(2),
                storage_rw(3),
                storage_rw(4),
                storage_rw(5),
            ],
        });
        let maccormack_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-fluid-mc-layout"),
            entries: &[
                uniform_entry,
                storage_rw(1),
                storage_rw(2),
                storage_rw(3),
                storage_rw(4),
                storage_rw(5),
                storage_rw(6),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-fluid"),
            source: wgpu::ShaderSource::Wgsl(FLUID_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-fluid-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let mc_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-fluid-mc-pl"),
            bind_group_layouts: &[Some(&maccormack_layout)],
            immediate_size: 0,
        });
        let make = |entry: &str, pipe_layout: &wgpu::PipelineLayout| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(pipe_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            layout,
            maccormack_layout,
            compute_divergence: make("compute_divergence", &pl),
            mg_init_rhs: make("mg_init_rhs", &pl),
            sor_pressure_pass: make("sor_pressure_pass", &pl),
            mg_rbgs_smooth: make("mg_rbgs_smooth", &pl),
            mg_residual: make("mg_residual", &pl),
            mg_restrict: make("mg_restrict", &pl),
            mg_prolong_add: make("mg_prolong_add", &pl),
            subtract_gradient_u: make("subtract_gradient_u", &pl),
            subtract_gradient_v: make("subtract_gradient_v", &pl),
            subtract_gradient_w: make("subtract_gradient_w", &pl),
            advect_scalar: make("advect_scalar", &pl),
            advect_scalar_forward: make("advect_scalar_forward", &pl),
            advect_scalar_maccormack_clamp: make("advect_scalar_maccormack_clamp", &mc_pl),
            sparse: sparse::SparseKernels::new(device),
            brick_pool: brick_pool::BrickPoolKernels::new(device),
        }
    }
}

/// LRU entry stored on [`Gpu`] to reuse persistent fluid sessions across substeps without
/// reallocating VRAM buffers.
pub(crate) struct CachedFluidSession {
    key: ([u32; 3], u32, bool),
    session: Arc<Mutex<GpuFluidSession>>,
}

const FLUID_SESSION_CACHE_CAP: usize = 4;

/// GPU uniform block matching `struct FluidUniforms` in `fluid.wgsl` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FluidUniforms {
    dims: [u32; 4],
    params: [f32; 4],
    extra: [f32; 4],
}

/// Parameters for GPU 3D MAC velocity Hodge–Helmholtz pressure projection.
#[derive(Clone, Copy, Debug)]
pub struct FluidProjectParams {
    pub dims: [u32; 3],
    pub voxel_size: f32,
    pub sor_iters: u32,
    pub omega: f32,
    pub open_top: bool,
}

/// One level of the GPU Geometric Multigrid V-Cycle hierarchy.
struct MgGpuLevel {
    dims: [u32; 3],
    _rhs: wgpu::Buffer,
    _press: wgpu::Buffer,
    _res: wgpu::Buffer,
    _uni_red: wgpu::Buffer,
    _uni_black: wgpu::Buffer,
    bg_red: wgpu::BindGroup,
    bg_black: wgpu::BindGroup,
    // Restriction bind group (reads parent level's `res`, writes this level's `rhs` & zeroes `press`).
    _uni_restrict: Option<wgpu::Buffer>,
    bg_restrict: Option<wgpu::BindGroup>,
    // Prolongation bind group (reads this level's `press`, adds onto parent level's `press`).
    _uni_prolong: Option<wgpu::Buffer>,
    bg_prolong: Option<wgpu::BindGroup>,
}

/// Persistent GPU-resident 3D MAC Fluid & Geometric Multigrid + MacCormack Advection session
/// avoiding per-step buffer re-allocations across frames.
pub struct GpuFluidSession {
    dims: [u32; 3],
    voxel_size: f32,
    cells: usize,
    u_len: usize,
    v_len: usize,
    w_len: usize,
    buf_u: wgpu::Buffer,
    buf_v: wgpu::Buffer,
    buf_w: wgpu::Buffer,
    _uni_vel: wgpu::Buffer,
    bg_vel: wgpu::BindGroup,
    levels: Vec<MgGpuLevel>,
    st_u: wgpu::Buffer,
    st_v: wgpu::Buffer,
    st_w: wgpu::Buffer,
    // Persistent MacCormack scalar advection scratch buffers (zero per-substep allocations).
    buf_adv_src: wgpu::Buffer,
    buf_adv_hat: wgpu::Buffer,
    _buf_adv_back: wgpu::Buffer,
    uni_adv_step: wgpu::Buffer,
    uni_adv_clamp: wgpu::Buffer,
    bg_adv_bwd: wgpu::BindGroup,
    bg_adv_fwd: wgpu::BindGroup,
    bg_adv_clamp: wgpu::BindGroup,
    st_scalar: wgpu::Buffer,
}

impl GpuFluidSession {
    /// Grid dimensions `[nx, ny, nz]` resident on the GPU.
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    /// Number of geometric multigrid hierarchy levels built for this grid.
    pub fn mg_levels(&self) -> usize {
        self.levels.len()
    }

    /// Upload staggered `(u, v, w)` face velocities into the GPU-resident session.
    pub fn upload_velocities(
        &self,
        gpu: &Gpu,
        vel_u: &[f32],
        vel_v: &[f32],
        vel_w: &[f32],
    ) -> Option<()> {
        if vel_u.len() != self.u_len || vel_v.len() != self.v_len || vel_w.len() != self.w_len {
            return None;
        }
        gpu.queue
            .write_buffer(&self.buf_u, 0, bytemuck::cast_slice(vel_u));
        gpu.queue
            .write_buffer(&self.buf_v, 0, bytemuck::cast_slice(vel_v));
        gpu.queue
            .write_buffer(&self.buf_w, 0, bytemuck::cast_slice(vel_w));
        Some(())
    }

    /// Execute `v_cycles` full GPU Geometric Multigrid V-Cycles (with `smooth_iters` Red-Black
    /// Gauss-Seidel pre/post sweeps per level) + Hodge-Helmholtz velocity gradient subtraction
    /// in a single command submission.
    pub fn project_multigrid(&self, gpu: &Gpu, v_cycles: u32, smooth_iters: u32) -> Option<()> {
        let kernels = gpu.fluid_kernels()?;
        let [nx, ny, nz] = self.dims;
        let gx = nx.div_ceil(4);
        let gy = ny.div_ceil(4);
        let gz = nz.div_ceil(4);

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gauge-fluid-mg-enc"),
            });
        // 1. Compute fine Poisson RHS `b = -dx * (du + dv + dw)` and zero `p`.
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-fluid-mg-rhs"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernels.mg_init_rhs);
            pass.set_bind_group(0, &self.bg_vel, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
        }

        let n_levels = self.levels.len();
        let pre_post = smooth_iters.max(1);
        for _ in 0..v_cycles.max(1) {
            // Downward leg: pre-smooth -> residual -> restrict.
            for lvl in 0..n_levels {
                let [lx, ly, lz] = self.levels[lvl].dims;
                let lgx = lx.div_ceil(4);
                let lgy = ly.div_ceil(4);
                let lgz = lz.div_ceil(4);
                let iters = if lvl + 1 == n_levels {
                    (pre_post * 6).max(16)
                } else {
                    pre_post
                };
                for _ in 0..iters {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gauge-fluid-mg-pre-r"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.mg_rbgs_smooth);
                    pass.set_bind_group(0, &self.levels[lvl].bg_red, &[]);
                    pass.dispatch_workgroups(lgx, lgy, lgz);
                    drop(pass);

                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gauge-fluid-mg-pre-b"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.mg_rbgs_smooth);
                    pass.set_bind_group(0, &self.levels[lvl].bg_black, &[]);
                    pass.dispatch_workgroups(lgx, lgy, lgz);
                }
                if lvl + 1 < n_levels {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gauge-fluid-mg-res"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.mg_residual);
                    pass.set_bind_group(0, &self.levels[lvl].bg_red, &[]);
                    pass.dispatch_workgroups(lgx, lgy, lgz);
                    drop(pass);

                    let next = &self.levels[lvl + 1];
                    if let Some(bg_r) = &next.bg_restrict {
                        let [cnx, cny, cnz] = next.dims;
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("gauge-fluid-mg-restrict"),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(&kernels.mg_restrict);
                        pass.set_bind_group(0, bg_r, &[]);
                        pass.dispatch_workgroups(cnx.div_ceil(4), cny.div_ceil(4), cnz.div_ceil(4));
                    }
                }
            }

            // Upward leg: prolong & add -> post-smooth.
            for lvl in (0..n_levels.saturating_sub(1)).rev() {
                let [lx, ly, lz] = self.levels[lvl].dims;
                let lgx = lx.div_ceil(4);
                let lgy = ly.div_ceil(4);
                let lgz = lz.div_ceil(4);
                if let Some(bg_p) = &self.levels[lvl + 1].bg_prolong {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gauge-fluid-mg-prolong"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.mg_prolong_add);
                    pass.set_bind_group(0, bg_p, &[]);
                    pass.dispatch_workgroups(lgx, lgy, lgz);
                }
                for _ in 0..pre_post {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gauge-fluid-mg-post-r"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.mg_rbgs_smooth);
                    pass.set_bind_group(0, &self.levels[lvl].bg_red, &[]);
                    pass.dispatch_workgroups(lgx, lgy, lgz);
                    drop(pass);

                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gauge-fluid-mg-post-b"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.mg_rbgs_smooth);
                    pass.set_bind_group(0, &self.levels[lvl].bg_black, &[]);
                    pass.dispatch_workgroups(lgx, lgy, lgz);
                }
            }
        }

        // Subtract pressure gradient onto MAC faces.
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-fluid-mg-sub-u"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernels.subtract_gradient_u);
            pass.set_bind_group(0, &self.bg_vel, &[]);
            pass.dispatch_workgroups((nx + 1).div_ceil(4), gy, gz);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-fluid-mg-sub-v"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernels.subtract_gradient_v);
            pass.set_bind_group(0, &self.bg_vel, &[]);
            pass.dispatch_workgroups(gx, (ny + 1).div_ceil(4), gz);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-fluid-mg-sub-w"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernels.subtract_gradient_w);
            pass.set_bind_group(0, &self.bg_vel, &[]);
            pass.dispatch_workgroups(gx, gy, (nz + 1).div_ceil(4));
        }
        let _ = self.voxel_size;
        gpu.queue.submit([enc.finish()]);
        Some(())
    }

    /// Download projected `(u, v, w)` face velocity arrays from VRAM back to CPU.
    pub fn download_velocities(&self, gpu: &Gpu) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let u_bytes = (self.u_len as u64) * 4;
        let v_bytes = (self.v_len as u64) * 4;
        let w_bytes = (self.w_len as u64) * 4;
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gauge-fluid-mg-dl"),
            });
        enc.copy_buffer_to_buffer(&self.buf_u, 0, &self.st_u, 0, Some(u_bytes));
        enc.copy_buffer_to_buffer(&self.buf_v, 0, &self.st_v, 0, Some(v_bytes));
        enc.copy_buffer_to_buffer(&self.buf_w, 0, &self.st_w, 0, Some(w_bytes));
        let sub = gpu.queue.submit([enc.finish()]);
        let out_u = gpu.map_f32_buffer(&self.st_u, sub.clone(), self.u_len)?;
        let out_v = gpu.map_f32_buffer(&self.st_v, sub.clone(), self.v_len)?;
        let out_w = gpu.map_f32_buffer(&self.st_w, sub, self.w_len)?;
        Some((out_u, out_v, out_w))
    }

    /// Execute 2nd-order MacCormack scalar advection with 8-corner local min/max clamping inside
    /// a single command submission reusing persistent VRAM buffers (zero per-substep allocations).
    pub fn advect_scalar_maccormack(
        &self,
        gpu: &Gpu,
        dt: f32,
        dissipation: f32,
        vel: (&[f32], &[f32], &[f32]),
        src_scalar: &[f32],
    ) -> Option<Vec<f32>> {
        if src_scalar.len() != self.cells {
            return None;
        }
        let (vel_u, vel_v, vel_w) = vel;
        self.upload_velocities(gpu, vel_u, vel_v, vel_w)?;
        let kernels = gpu.fluid_kernels()?;
        let [nx, ny, nz] = self.dims;
        let gx = nx.div_ceil(4);
        let gy = ny.div_ceil(4);
        let gz = nz.div_ceil(4);
        let cell_bytes = (self.cells as u64).checked_mul(4)?;

        let uni_step = FluidUniforms {
            dims: [nx, ny, nz, 0],
            params: [
                1.0 / self.voxel_size,
                self.voxel_size * self.voxel_size,
                1.0,
                dt / self.voxel_size,
            ],
            extra: [1.0, 0.0, 0.0, 0.0],
        };
        let uni_clamp = FluidUniforms {
            dims: [nx, ny, nz, 0],
            params: [
                1.0 / self.voxel_size,
                self.voxel_size * self.voxel_size,
                1.0,
                dt / self.voxel_size,
            ],
            extra: [(-dissipation.max(0.0) * dt).exp(), 0.0, 0.0, 0.0],
        };

        gpu.queue
            .write_buffer(&self.buf_adv_src, 0, bytemuck::cast_slice(src_scalar));
        gpu.queue
            .write_buffer(&self.uni_adv_step, 0, bytemuck::bytes_of(&uni_step));
        gpu.queue
            .write_buffer(&self.uni_adv_clamp, 0, bytemuck::bytes_of(&uni_clamp));

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gauge-fluid-mc-enc"),
            });
        // Pass 1: backward semi-Lagrangian trace phi_n -> phi_hat.
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-fluid-mc-bwd"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernels.advect_scalar);
            pass.set_bind_group(0, &self.bg_adv_bwd, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        // Pass 2: forward semi-Lagrangian trace phi_hat -> phi_hat_back.
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-fluid-mc-fwd"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernels.advect_scalar_forward);
            pass.set_bind_group(0, &self.bg_adv_fwd, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        // Pass 3: MacCormack error correction clamped to 8-corner local min/max of phi_n.
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-fluid-mc-clamp"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernels.advect_scalar_maccormack_clamp);
            pass.set_bind_group(0, &self.bg_adv_clamp, &[]);
            pass.dispatch_workgroups(gx, gy, gz);
        }
        enc.copy_buffer_to_buffer(&self.buf_adv_hat, 0, &self.st_scalar, 0, Some(cell_bytes));
        let sub = gpu.queue.submit([enc.finish()]);
        gpu.map_f32_buffer(&self.st_scalar, sub, self.cells)
    }
}

impl Gpu {
    fn fluid_kernels(&self) -> Option<&Kernels> {
        self.fluid
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(k) => Some(k),
                Err(error) => {
                    eprintln!("gauge-gpu: 3D fluid compute stays on CPU: {error}");
                    None
                }
            })
            .as_ref()
    }

    /// Allocate a persistent GPU-resident [`GpuFluidSession`] with a full Geometric Multigrid
    /// pyramid (`dims -> dims/2 -> ... >= 4`) reused across frames with zero per-step allocations.
    pub fn create_fluid_session(
        &self,
        dims: [u32; 3],
        voxel_size: f32,
        open_top: bool,
    ) -> Option<GpuFluidSession> {
        if self.failed.load(Ordering::Relaxed) || !voxel_size.is_finite() || voxel_size <= 0.0 {
            return None;
        }
        let [nx, ny, nz] = dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return None;
        }
        let kernels = self.fluid_kernels()?;
        let cells = (nx as usize)
            .checked_mul(ny as usize)?
            .checked_mul(nz as usize)?;
        let u_len = (nx as usize + 1)
            .checked_mul(ny as usize)?
            .checked_mul(nz as usize)?;
        let v_len = (nx as usize)
            .checked_mul(ny as usize + 1)?
            .checked_mul(nz as usize)?;
        let w_len = (nx as usize)
            .checked_mul(ny as usize)?
            .checked_mul(nz as usize + 1)?;
        let cell_bytes = (cells as u64).checked_mul(4)?;
        let u_bytes = (u_len as u64).checked_mul(4)?;
        let v_bytes = (v_len as u64).checked_mul(4)?;
        let w_bytes = (w_len as u64).checked_mul(4)?;
        let limits = self.device.limits();
        let max_buf = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if u_bytes > max_buf || v_bytes > max_buf || w_bytes > max_buf || cell_bytes > max_buf {
            return None;
        }

        let buf_u = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-u"),
            size: u_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buf_v = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-v"),
            size: v_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buf_w = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-w"),
            size: w_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let open_flag = u32::from(open_top);
        let mut level_dims = vec![dims];
        let mut cur = dims;
        while cur[0] >= 8 && cur[1] >= 8 && cur[2] >= 8 && level_dims.len() < 6 {
            cur = [cur[0].div_ceil(2), cur[1].div_ceil(2), cur[2].div_ceil(2)];
            level_dims.push(cur);
        }

        let mut levels: Vec<MgGpuLevel> = Vec::with_capacity(level_dims.len());
        let make_bg = |label: &str,
                       uni: &wgpu::Buffer,
                       b1: &wgpu::Buffer,
                       b2: &wgpu::Buffer,
                       b3: &wgpu::Buffer,
                       b4: &wgpu::Buffer,
                       b5: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &kernels.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uni.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: b1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: b2.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b3.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: b4.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: b5.as_entire_binding(),
                    },
                ],
            })
        };

        for (li, &ld) in level_dims.iter().enumerate() {
            let l_cells = (ld[0] as u64) * (ld[1] as u64) * (ld[2] as u64);
            let bytes = (l_cells * 4).max(4);
            let rhs = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-mg-rhs"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let press = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-mg-press"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let res = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-mg-res"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let uni_red_val = FluidUniforms {
                dims: [ld[0], ld[1], ld[2], open_flag],
                params: [1.0, 1.0, 1.0, 0.0],
                extra: [0.0; 4],
            };
            let uni_black_val = FluidUniforms {
                dims: [ld[0], ld[1], ld[2], open_flag | 2u32],
                params: [1.0, 1.0, 1.0, 0.0],
                extra: [0.0; 4],
            };
            let uni_red = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-mg-ured"),
                    contents: bytemuck::bytes_of(&uni_red_val),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let uni_black = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-mg-ublack"),
                    contents: bytemuck::bytes_of(&uni_black_val),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let bg_red = make_bg("gauge-mg-bg-red", &uni_red, &res, &res, &res, &rhs, &press);
            let bg_black = make_bg(
                "gauge-mg-bg-blk",
                &uni_black,
                &res,
                &res,
                &res,
                &rhs,
                &press,
            );

            let (uni_restrict, bg_restrict, uni_prolong, bg_prolong) = if li > 0 {
                let parent = &levels[li - 1];
                let pd = parent.dims;
                let ur_val = FluidUniforms {
                    dims: [ld[0], ld[1], ld[2], open_flag],
                    params: [1.0; 4],
                    extra: [pd[0] as f32, pd[1] as f32, pd[2] as f32, 0.0],
                };
                let ur = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("gauge-mg-urestrict"),
                        contents: bytemuck::bytes_of(&ur_val),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bgr = make_bg(
                    "gauge-mg-bg-restrict",
                    &ur,
                    &parent._res,
                    &res,
                    &res,
                    &rhs,
                    &press,
                );
                let up_val = FluidUniforms {
                    dims: [pd[0], pd[1], pd[2], open_flag],
                    params: [1.0; 4],
                    extra: [ld[0] as f32, ld[1] as f32, ld[2] as f32, 0.0],
                };
                let up = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("gauge-mg-uprolong"),
                        contents: bytemuck::bytes_of(&up_val),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bgp = make_bg(
                    "gauge-mg-bg-prolong",
                    &up,
                    &press,
                    &res,
                    &res,
                    &parent._rhs,
                    &parent._press,
                );
                (Some(ur), Some(bgr), Some(up), Some(bgp))
            } else {
                (None, None, None, None)
            };

            levels.push(MgGpuLevel {
                dims: ld,
                _rhs: rhs,
                _press: press,
                _res: res,
                _uni_red: uni_red,
                _uni_black: uni_black,
                bg_red,
                bg_black,
                _uni_restrict: uni_restrict,
                bg_restrict,
                _uni_prolong: uni_prolong,
                bg_prolong,
            });
        }

        let uni_vel_val = FluidUniforms {
            dims: [nx, ny, nz, open_flag],
            params: [1.0 / voxel_size, voxel_size * voxel_size, 1.0, 0.0],
            extra: [1.0, 0.0, 0.0, 0.0],
        };
        let uni_vel = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-fluid-sess-uvel"),
                contents: bytemuck::bytes_of(&uni_vel_val),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg_vel = make_bg(
            "gauge-fluid-sess-bg-vel",
            &uni_vel,
            &buf_u,
            &buf_v,
            &buf_w,
            &levels[0]._rhs,
            &levels[0]._press,
        );

        let st_u = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-u-read"),
            size: u_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let st_v = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-v-read"),
            size: v_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let st_w = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-w-read"),
            size: w_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let buf_adv_src = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-adv-src"),
            size: cell_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buf_adv_hat = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-adv-hat"),
            size: cell_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let buf_adv_back = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-adv-back"),
            size: cell_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let uni_adv_step = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-fluid-sess-uadv-step"),
                contents: bytemuck::bytes_of(&uni_vel_val),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let uni_adv_clamp = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-fluid-sess-uadv-clamp"),
                contents: bytemuck::bytes_of(&uni_vel_val),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let bg_adv_bwd = make_bg(
            "gauge-fluid-sess-bg-adv-bwd",
            &uni_adv_step,
            &buf_u,
            &buf_v,
            &buf_w,
            &buf_adv_src,
            &buf_adv_hat,
        );
        let bg_adv_fwd = make_bg(
            "gauge-fluid-sess-bg-adv-fwd",
            &uni_adv_step,
            &buf_u,
            &buf_v,
            &buf_w,
            &buf_adv_hat,
            &buf_adv_back,
        );
        let bg_adv_clamp = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-fluid-sess-bg-adv-clamp"),
            layout: &kernels.maccormack_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uni_adv_clamp.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: buf_u.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buf_v.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: buf_w.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: buf_adv_src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: buf_adv_hat.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: buf_adv_back.as_entire_binding(),
                },
            ],
        });
        let st_scalar = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-fluid-sess-scalar-read"),
            size: cell_bytes.max(4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Some(GpuFluidSession {
            dims,
            voxel_size,
            cells,
            u_len,
            v_len,
            w_len,
            buf_u,
            buf_v,
            buf_w,
            _uni_vel: uni_vel,
            bg_vel,
            levels,
            st_u,
            st_v,
            st_w,
            buf_adv_src,
            buf_adv_hat,
            _buf_adv_back: buf_adv_back,
            uni_adv_step,
            uni_adv_clamp,
            bg_adv_bwd,
            bg_adv_fwd,
            bg_adv_clamp,
            st_scalar,
        })
    }

    fn cached_fluid_session(
        &self,
        dims: [u32; 3],
        voxel_size: f32,
        open_top: bool,
    ) -> Option<Arc<Mutex<GpuFluidSession>>> {
        let key = (dims, voxel_size.to_bits(), open_top);
        {
            let mut cache = self
                .fluid_sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(pos) = cache.iter().position(|e| e.key == key)
                && let Some(entry) = cache.remove(pos)
            {
                let hit = Arc::clone(&entry.session);
                cache.push_back(entry);
                return Some(hit);
            }
        }
        let created = Arc::new(Mutex::new(
            self.create_fluid_session(dims, voxel_size, open_top)?,
        ));
        let mut cache = self
            .fluid_sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) = cache.iter().position(|e| e.key == key) {
            cache.remove(pos);
        }
        if cache.len() >= FLUID_SESSION_CACHE_CAP {
            cache.pop_front();
        }
        cache.push_back(CachedFluidSession {
            key,
            session: Arc::clone(&created),
        });
        Some(created)
    }

    /// Execute full 3D MAC Hodge–Helmholtz pressure projection on the GPU using **Geometric
    /// Multigrid V-Cycles** (for grids $\ge 8^3$) or Red–Black SOR (for tiny grids), reusing a
    /// cached persistent [`GpuFluidSession`] with zero per-substep buffer allocations.
    pub fn fluid_project_mac_mg_3d(
        &self,
        params: FluidProjectParams,
        v_cycles: u32,
        vel_u: &[f32],
        vel_v: &[f32],
        vel_w: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let session_arc =
            self.cached_fluid_session(params.dims, params.voxel_size, params.open_top)?;
        let session = session_arc.lock().unwrap_or_else(PoisonError::into_inner);
        session.upload_velocities(self, vel_u, vel_v, vel_w)?;
        session.project_multigrid(self, v_cycles.max(2), 3)?;
        session.download_velocities(self)
    }

    /// Execute full 3D MAC Hodge–Helmholtz pressure projection (automatically selecting GPU
    /// Geometric Multigrid V-Cycles when grid dims allow coarsening, else Red–Black SOR) in a
    /// single command submission.
    pub fn fluid_project_mac_3d(
        &self,
        params: FluidProjectParams,
        vel_u: &[f32],
        vel_v: &[f32],
        vel_w: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let [nx, ny, nz] = params.dims;
        if nx >= 8 && ny >= 8 && nz >= 8 {
            let cycles = (params.sor_iters / 6).clamp(4, 10);
            if let Some(res) = self.fluid_project_mac_mg_3d(params, cycles, vel_u, vel_v, vel_w) {
                return Some(res);
            }
        }
        self.fluid_project_mac_sor_3d(params, vel_u, vel_v, vel_w)
    }

    fn fluid_project_mac_sor_3d(
        &self,
        params: FluidProjectParams,
        vel_u: &[f32],
        vel_v: &[f32],
        vel_w: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        if self.failed.load(Ordering::Relaxed)
            || !params.voxel_size.is_finite()
            || params.voxel_size <= 0.0
        {
            return None;
        }
        let [nx, ny, nz] = params.dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return None;
        }
        let cells = (nx as usize)
            .checked_mul(ny as usize)?
            .checked_mul(nz as usize)?;
        let u_len = (nx as usize + 1)
            .checked_mul(ny as usize)?
            .checked_mul(nz as usize)?;
        let v_len = (nx as usize)
            .checked_mul(ny as usize + 1)?
            .checked_mul(nz as usize)?;
        let w_len = (nx as usize)
            .checked_mul(ny as usize)?
            .checked_mul(nz as usize + 1)?;
        if vel_u.len() != u_len || vel_v.len() != v_len || vel_w.len() != w_len {
            return None;
        }
        let kernels = self.fluid_kernels()?;

        let u_bytes = (u_len as u64).checked_mul(4)?;
        let v_bytes = (v_len as u64).checked_mul(4)?;
        let w_bytes = (w_len as u64).checked_mul(4)?;
        let cell_bytes = (cells as u64).checked_mul(4)?;
        let limits = self.device.limits();
        let max_buf = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if u_bytes > max_buf || v_bytes > max_buf || w_bytes > max_buf || cell_bytes > max_buf {
            return None;
        }

        let inv_dx = 1.0 / params.voxel_size;
        let dx_sq = params.voxel_size * params.voxel_size;
        let open_flag = u32::from(params.open_top);
        let uni_red = FluidUniforms {
            dims: [nx, ny, nz, open_flag],
            params: [inv_dx, dx_sq, params.omega, 0.0],
            extra: [1.0, 0.0, 0.0, 0.0],
        };
        let uni_black = FluidUniforms {
            dims: [nx, ny, nz, open_flag | 2u32],
            params: [inv_dx, dx_sq, params.omega, 0.0],
            extra: [1.0, 0.0, 0.0, 0.0],
        };

        let (st_u, st_v, st_w, submission) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

            let uni_red_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-fluid-u-red"),
                    contents: bytemuck::bytes_of(&uni_red),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let uni_black_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-fluid-u-black"),
                    contents: bytemuck::bytes_of(&uni_black),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let buf_u = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-fluid-vel-u"),
                    contents: bytemuck::cast_slice(vel_u),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                });
            let buf_v = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-fluid-vel-v"),
                    contents: bytemuck::cast_slice(vel_v),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                });
            let buf_w = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-fluid-vel-w"),
                    contents: bytemuck::cast_slice(vel_w),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                });
            let buf_div = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-fluid-div"),
                size: cell_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let buf_p = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-fluid-press"),
                size: cell_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });

            let make_bg = |label: &str, uni: &wgpu::Buffer| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &kernels.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uni.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: buf_u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: buf_v.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: buf_w.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: buf_div.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: buf_p.as_entire_binding(),
                        },
                    ],
                })
            };
            let bg_red = make_bg("gauge-fluid-bg-red", &uni_red_buf);
            let bg_black = make_bg("gauge-fluid-bg-black", &uni_black_buf);

            let st_u = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-fluid-u-read"),
                size: u_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let st_v = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-fluid-v-read"),
                size: v_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let st_w = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-fluid-w-read"),
                size: w_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let gx = nx.div_ceil(4);
            let gy = ny.div_ceil(4);
            let gz = nz.div_ceil(4);
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gauge-fluid-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-fluid-div"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.compute_divergence);
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups(gx, gy, gz);
            }
            for _ in 0..params.sor_iters {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gauge-fluid-sor-red"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.sor_pressure_pass);
                    pass.set_bind_group(0, &bg_red, &[]);
                    pass.dispatch_workgroups(gx, gy, gz);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("gauge-fluid-sor-black"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.sor_pressure_pass);
                    pass.set_bind_group(0, &bg_black, &[]);
                    pass.dispatch_workgroups(gx, gy, gz);
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-fluid-sub-u"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.subtract_gradient_u);
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups((nx + 1).div_ceil(4), gy, gz);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-fluid-sub-v"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.subtract_gradient_v);
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups(gx, (ny + 1).div_ceil(4), gz);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-fluid-sub-w"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.subtract_gradient_w);
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups(gx, gy, (nz + 1).div_ceil(4));
            }

            encoder.copy_buffer_to_buffer(&buf_u, 0, &st_u, 0, Some(u_bytes));
            encoder.copy_buffer_to_buffer(&buf_v, 0, &st_v, 0, Some(v_bytes));
            encoder.copy_buffer_to_buffer(&buf_w, 0, &st_w, 0, Some(w_bytes));
            let submission = self.queue.submit([encoder.finish()]);
            let val_err = now(val_scope.pop());
            let oom_err = now(oom_scope.pop());
            if val_err.is_some() || oom_err.is_some() || self.failed.load(Ordering::Relaxed) {
                return None;
            }
            (st_u, st_v, st_w, submission)
        };

        let out_u = self.map_f32_buffer(&st_u, submission.clone(), u_len)?;
        let out_v = self.map_f32_buffer(&st_v, submission.clone(), v_len)?;
        let out_w = self.map_f32_buffer(&st_w, submission, w_len)?;
        Some((out_u, out_v, out_w))
    }
}

/// Parameters for GPU 3D semi-Lagrangian scalar advection.
#[derive(Clone, Copy, Debug)]
pub struct FluidAdvectParams {
    pub dims: [u32; 3],
    pub voxel_size: f32,
    pub dt: f32,
    pub dissipation: f32,
}

impl Gpu {
    /// Execute 3D 2nd-order MacCormack scalar advection (clamped to local 8-corner extrema) on the
    /// GPU, reusing the cached persistent [`GpuFluidSession`] with zero per-substep allocations.
    pub fn fluid_advect_scalar_3d(
        &self,
        params: FluidAdvectParams,
        vel_u: &[f32],
        vel_v: &[f32],
        vel_w: &[f32],
        src_scalar: &[f32],
    ) -> Option<Vec<f32>> {
        let FluidAdvectParams {
            dims,
            voxel_size,
            dt,
            dissipation,
        } = params;
        if self.failed.load(Ordering::Relaxed) || !voxel_size.is_finite() || voxel_size <= 0.0 {
            return None;
        }
        // Prefer any already-cached session matching `(dims, voxel_size)` regardless of `open_top`
        // so projection + advection share one VRAM allocation.
        let vbits = voxel_size.to_bits();
        let existing = {
            let mut cache = self
                .fluid_sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            cache
                .iter()
                .position(|e| e.key.0 == dims && e.key.1 == vbits)
                .and_then(|pos| cache.remove(pos))
                .map(|entry| {
                    let hit = Arc::clone(&entry.session);
                    cache.push_back(entry);
                    hit
                })
        };
        let session_arc = match existing {
            Some(s) => s,
            None => self.cached_fluid_session(dims, voxel_size, true)?,
        };
        let session = session_arc.lock().unwrap_or_else(PoisonError::into_inner);
        session.advect_scalar_maccormack(self, dt, dissipation, (vel_u, vel_v, vel_w), src_scalar)
    }
}
