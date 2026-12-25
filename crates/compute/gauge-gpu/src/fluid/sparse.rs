//! Phase 4 Sparse $8^3$ Active-Brick GPU Fluid Dispatcher, Covector Flow-Map 1-Form Pullback,
//! and Conservative WKB Wave-Packet Reynolds Stress SGS GPU pipelines (`fluid_sparse.wgsl`).

use super::super::*;
use super::sparse_ref::{apply_sgs_deltas_with_passivity, validate_mac_dims};
use super::{
    CovectorAdvectParams, FluidAdvectParams, MacVelocityOwned, MacVelocitySlice, SparseBrickGrid,
    WavePacketSgsDeltaStats, WavePacketSgsGpuParams,
};

pub(crate) const FLUID_SPARSE_WGSL: &str = include_str!("../fluid_sparse.wgsl");

/// Lazily built compute pipelines for `fluid_sparse.wgsl` (6 storage buffers, OpenCL-C portable).
pub(super) struct SparseKernels {
    layout: wgpu::BindGroupLayout,
    sparse_brick_advect_scalar: wgpu::ComputePipeline,
    covector_trace_phi: wgpu::ComputePipeline,
    covector_pullback_u: wgpu::ComputePipeline,
    covector_pullback_v: wgpu::ComputePipeline,
    covector_pullback_w: wgpu::ComputePipeline,
    wave_packet_sgs_stress: wgpu::ComputePipeline,
    wave_packet_sgs_flux_u: wgpu::ComputePipeline,
    wave_packet_sgs_flux_v: wgpu::ComputePipeline,
    wave_packet_sgs_flux_w: wgpu::ComputePipeline,
}

impl SparseKernels {
    pub(super) fn new(device: &wgpu::Device) -> Self {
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
            label: Some("gauge-fluid-sparse-layout"),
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
            label: Some("gauge-fluid-sparse"),
            source: wgpu::ShaderSource::Wgsl(FLUID_SPARSE_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-fluid-sparse-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            layout,
            sparse_brick_advect_scalar: make("sparse_brick_advect_scalar"),
            covector_trace_phi: make("covector_trace_phi"),
            covector_pullback_u: make("covector_pullback_u"),
            covector_pullback_v: make("covector_pullback_v"),
            covector_pullback_w: make("covector_pullback_w"),
            wave_packet_sgs_stress: make("wave_packet_sgs_stress"),
            wave_packet_sgs_flux_u: make("wave_packet_sgs_flux_u"),
            wave_packet_sgs_flux_v: make("wave_packet_sgs_flux_v"),
            wave_packet_sgs_flux_w: make("wave_packet_sgs_flux_w"),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SparseFluidUniforms {
    dims: [u32; 4],
    params: [f32; 4],
    extra: [f32; 4],
}

fn dispatch_pass(
    enc: &mut wgpu::CommandEncoder,
    label: &str,
    pipe: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    groups: [u32; 3],
) {
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
}

impl Gpu {
    fn sparse_buf_init(&self, label: &str, bytes: &[u8], copy_src: bool) -> wgpu::Buffer {
        let usage = if copy_src {
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC
        } else {
            wgpu::BufferUsages::STORAGE
        };
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage,
            })
    }

    fn sparse_buf_empty(&self, label: &str, size: u64, copy_src: bool) -> wgpu::Buffer {
        let usage = if copy_src {
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC
        } else {
            wgpu::BufferUsages::STORAGE
        };
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    fn sparse_buf_read(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    fn make_sparse_fluid_bg(
        &self,
        layout: &wgpu::BindGroupLayout,
        label: &str,
        uni: &wgpu::Buffer,
        bufs: [&wgpu::Buffer; 6],
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uni.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: bufs[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bufs[1].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bufs[2].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bufs[3].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: bufs[4].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: bufs[5].as_entire_binding(),
                },
            ],
        })
    }

    fn upload_bricks_buf(&self, bricks: Option<&SparseBrickGrid>) -> (wgpu::Buffer, u32) {
        if let Some(bg) = bricks
            && !bg.active_bricks().is_empty()
        {
            (
                self.sparse_buf_init(
                    "gauge-fluid-sparse-bricks",
                    bytemuck::cast_slice(bg.active_bricks()),
                    false,
                ),
                bg.active_bricks().len() as u32,
            )
        } else {
            let dummy = [[0u32; 4]];
            (
                self.sparse_buf_init(
                    "gauge-fluid-sparse-bricks-dummy",
                    bytemuck::cast_slice(&dummy),
                    false,
                ),
                0,
            )
        }
    }

    /// Execute sparse $8^3$ active-brick RK2 scalar advection on the GPU, launching **zero**
    /// workgroups for inactive empty-air bricks.
    pub fn fluid_sparse_advect_scalar_3d(
        &self,
        params: FluidAdvectParams,
        bricks: &SparseBrickGrid,
        vel: MacVelocitySlice<'_>,
        src_scalar: &[f32],
    ) -> Option<Vec<f32>> {
        if self.failed.load(Ordering::Relaxed)
            || !params.voxel_size.is_finite()
            || params.voxel_size <= 0.0
            || bricks.dims() != params.dims
        {
            return None;
        }
        let (cells, _, _, _) = validate_mac_dims(params.dims, vel)?;
        if src_scalar.len() != cells {
            return None;
        }
        if bricks.active_bricks().is_empty() {
            return Some(vec![0.0; cells]);
        }
        let sk = &self.fluid_kernels()?.sparse;
        let [nx, ny, nz] = params.dims;
        let cell_bytes = (cells as u64).checked_mul(4)?;
        let decay = (1.0 - params.dissipation * params.dt).clamp(0.0, 1.0);
        let active_n = bricks.active_bricks().len() as u32;
        let uni = SparseFluidUniforms {
            dims: [nx, ny, nz, active_n],
            params: [
                1.0 / params.voxel_size,
                params.voxel_size,
                params.dt / params.voxel_size,
                decay,
            ],
            extra: [0.0; 4],
        };

        let (st_out, submission) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let uni_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-fluid-sparse-uni"),
                    contents: bytemuck::bytes_of(&uni),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let buf_u =
                self.sparse_buf_init("gauge-fluid-sparse-u", bytemuck::cast_slice(vel.u), false);
            let buf_v =
                self.sparse_buf_init("gauge-fluid-sparse-v", bytemuck::cast_slice(vel.v), false);
            let buf_w =
                self.sparse_buf_init("gauge-fluid-sparse-w", bytemuck::cast_slice(vel.w), false);
            let buf_src = self.sparse_buf_init(
                "gauge-fluid-sparse-src",
                bytemuck::cast_slice(src_scalar),
                false,
            );
            let buf_dst = self.sparse_buf_empty("gauge-fluid-sparse-dst", cell_bytes, true);
            let (buf_bricks, _) = self.upload_bricks_buf(Some(bricks));
            let bg = self.make_sparse_fluid_bg(
                &sk.layout,
                "gauge-fluid-sparse-bg",
                &uni_buf,
                [&buf_u, &buf_v, &buf_w, &buf_src, &buf_dst, &buf_bricks],
            );
            let st_out = self.sparse_buf_read("gauge-fluid-sparse-read", cell_bytes);
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gauge-fluid-sparse-enc"),
                });
            dispatch_pass(
                &mut enc,
                "gauge-fluid-sparse-advect",
                &sk.sparse_brick_advect_scalar,
                &bg,
                [active_n, 8, 1],
            );
            enc.copy_buffer_to_buffer(&buf_dst, 0, &st_out, 0, Some(cell_bytes));
            let sub = self.queue.submit([enc.finish()]);
            if now(val.pop()).is_some()
                || now(oom.pop()).is_some()
                || self.failed.load(Ordering::Relaxed)
            {
                return None;
            }
            (st_out, sub)
        };
        self.map_f32_buffer(&st_out, submission, cells)
    }

    /// Execute 3D Covector Flow-Map trace + 1-form pullback `(D phi)^T (u_ref o phi)` on the GPU
    /// in a single command submission (optionally culling the flow-map trace to active $8^3$ bricks).
    pub fn fluid_covector_advect_3d(
        &self,
        params: CovectorAdvectParams,
        vel: MacVelocitySlice<'_>,
        ref_vel: MacVelocitySlice<'_>,
        phi_packed: &mut [f32],
        bricks: Option<&SparseBrickGrid>,
    ) -> Option<MacVelocityOwned> {
        if self.failed.load(Ordering::Relaxed)
            || !params.voxel_size.is_finite()
            || params.voxel_size <= 0.0
        {
            return None;
        }
        let (cells, u_len, v_len, w_len) = validate_mac_dims(params.dims, vel)?;
        if validate_mac_dims(params.dims, ref_vel).is_none() || phi_packed.len() != cells * 3 {
            return None;
        }
        let sk = &self.fluid_kernels()?.sparse;
        let [nx, ny, nz] = params.dims;
        let (phi_bytes, u_bytes, v_bytes, w_bytes) = (
            ((cells * 3) as u64).checked_mul(4)?,
            (u_len as u64).checked_mul(4)?,
            (v_len as u64).checked_mul(4)?,
            (w_len as u64).checked_mul(4)?,
        );

        let (st_phi, st_u, st_v, st_w, sub) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let (buf_bricks, active_n) = self.upload_bricks_buf(bricks);
            let uni = SparseFluidUniforms {
                dims: [nx, ny, nz, active_n],
                params: [
                    1.0 / params.voxel_size,
                    params.voxel_size,
                    params.dt / params.voxel_size,
                    params.dt,
                ],
                extra: [0.0; 4],
            };
            let uni_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-fluid-cov-uni"),
                    contents: bytemuck::bytes_of(&uni),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let buf_u =
                self.sparse_buf_init("gauge-fluid-cov-u", bytemuck::cast_slice(vel.u), false);
            let buf_v =
                self.sparse_buf_init("gauge-fluid-cov-v", bytemuck::cast_slice(vel.v), false);
            let buf_w =
                self.sparse_buf_init("gauge-fluid-cov-w", bytemuck::cast_slice(vel.w), false);
            let buf_ru =
                self.sparse_buf_init("gauge-fluid-cov-ru", bytemuck::cast_slice(ref_vel.u), false);
            let buf_rv =
                self.sparse_buf_init("gauge-fluid-cov-rv", bytemuck::cast_slice(ref_vel.v), false);
            let buf_rw =
                self.sparse_buf_init("gauge-fluid-cov-rw", bytemuck::cast_slice(ref_vel.w), false);
            let buf_phi_in = self.sparse_buf_init(
                "gauge-fluid-cov-phi-in",
                bytemuck::cast_slice(phi_packed),
                false,
            );
            let buf_phi_out = self.sparse_buf_init(
                "gauge-fluid-cov-phi-out",
                bytemuck::cast_slice(phi_packed),
                true,
            );
            let buf_out_u = self.sparse_buf_empty("gauge-fluid-cov-out-u", u_bytes, true);
            let buf_out_v = self.sparse_buf_empty("gauge-fluid-cov-out-v", v_bytes, true);
            let buf_out_w = self.sparse_buf_empty("gauge-fluid-cov-out-w", w_bytes, true);

            let bg_trace = self.make_sparse_fluid_bg(
                &sk.layout,
                "gauge-fluid-cov-bg-trace",
                &uni_buf,
                [
                    &buf_u,
                    &buf_v,
                    &buf_w,
                    &buf_phi_in,
                    &buf_phi_out,
                    &buf_bricks,
                ],
            );
            let bg_pu = self.make_sparse_fluid_bg(
                &sk.layout,
                "gauge-fluid-cov-bg-u",
                &uni_buf,
                [
                    &buf_ru,
                    &buf_rv,
                    &buf_rw,
                    &buf_phi_out,
                    &buf_out_u,
                    &buf_bricks,
                ],
            );
            let bg_pv = self.make_sparse_fluid_bg(
                &sk.layout,
                "gauge-fluid-cov-bg-v",
                &uni_buf,
                [
                    &buf_ru,
                    &buf_rv,
                    &buf_rw,
                    &buf_phi_out,
                    &buf_out_v,
                    &buf_bricks,
                ],
            );
            let bg_pw = self.make_sparse_fluid_bg(
                &sk.layout,
                "gauge-fluid-cov-bg-w",
                &uni_buf,
                [
                    &buf_ru,
                    &buf_rv,
                    &buf_rw,
                    &buf_phi_out,
                    &buf_out_w,
                    &buf_bricks,
                ],
            );

            let st_phi = self.sparse_buf_read("gauge-fluid-cov-read-phi", phi_bytes);
            let st_u = self.sparse_buf_read("gauge-fluid-cov-read-u", u_bytes);
            let st_v = self.sparse_buf_read("gauge-fluid-cov-read-v", v_bytes);
            let st_w = self.sparse_buf_read("gauge-fluid-cov-read-w", w_bytes);

            let (gx, gy, gz) = (nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));
            let trace_groups = if active_n > 0 {
                [active_n, 8, 1]
            } else {
                [gx, gy, gz]
            };
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gauge-fluid-cov-enc"),
                });
            dispatch_pass(
                &mut enc,
                "gauge-fluid-cov-trace",
                &sk.covector_trace_phi,
                &bg_trace,
                trace_groups,
            );
            dispatch_pass(
                &mut enc,
                "gauge-fluid-cov-pull-u",
                &sk.covector_pullback_u,
                &bg_pu,
                [(nx + 1).div_ceil(4), gy, gz],
            );
            dispatch_pass(
                &mut enc,
                "gauge-fluid-cov-pull-v",
                &sk.covector_pullback_v,
                &bg_pv,
                [gx, (ny + 1).div_ceil(4), gz],
            );
            dispatch_pass(
                &mut enc,
                "gauge-fluid-cov-pull-w",
                &sk.covector_pullback_w,
                &bg_pw,
                [gx, gy, (nz + 1).div_ceil(4)],
            );
            enc.copy_buffer_to_buffer(&buf_phi_out, 0, &st_phi, 0, Some(phi_bytes));
            enc.copy_buffer_to_buffer(&buf_out_u, 0, &st_u, 0, Some(u_bytes));
            enc.copy_buffer_to_buffer(&buf_out_v, 0, &st_v, 0, Some(v_bytes));
            enc.copy_buffer_to_buffer(&buf_out_w, 0, &st_w, 0, Some(w_bytes));
            let sub = self.queue.submit([enc.finish()]);
            if now(val.pop()).is_some()
                || now(oom.pop()).is_some()
                || self.failed.load(Ordering::Relaxed)
            {
                return None;
            }
            (st_phi, st_u, st_v, st_w, sub)
        };

        let new_phi = self.map_f32_buffer(&st_phi, sub.clone(), cells * 3)?;
        phi_packed.copy_from_slice(&new_phi);
        let u = self.map_f32_buffer(&st_u, sub.clone(), u_len)?;
        let v = self.map_f32_buffer(&st_v, sub.clone(), v_len)?;
        let w = self.map_f32_buffer(&st_w, sub, w_len)?;
        Some(MacVelocityOwned { u, v, w })
    }

    /// Execute Conservative WKB Wave-Packet Reynolds Stress SGS closure on the GPU in one command
    /// submission, enforcing exact discrete momentum conservation and kinetic-energy passivity.
    pub fn fluid_wave_packet_sgs_3d(
        &self,
        params: WavePacketSgsGpuParams,
        vel: &mut MacVelocityOwned,
        sgs_state: &mut [f32],
        bricks: Option<&SparseBrickGrid>,
    ) -> Option<WavePacketSgsDeltaStats> {
        if self.failed.load(Ordering::Relaxed)
            || !params.voxel_size.is_finite()
            || params.voxel_size <= 0.0
        {
            return None;
        }
        let (cells, u_len, v_len, w_len) = validate_mac_dims(params.dims, vel.as_slice())?;
        if sgs_state.len() != cells * 4 {
            return None;
        }
        let sk = &self.fluid_kernels()?.sparse;
        let [nx, ny, nz] = params.dims;
        let (sgs_bytes, tau_bytes, u_bytes, v_bytes, w_bytes) = (
            ((cells * 4) as u64).checked_mul(4)?,
            ((cells * 6) as u64).checked_mul(4)?,
            (u_len as u64).checked_mul(4)?,
            (v_len as u64).checked_mul(4)?,
            (w_len as u64).checked_mul(4)?,
        );

        let (st_sgs, st_du, st_dv, st_dw, sub) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let (buf_bricks, active_n) = self.upload_bricks_buf(bricks);
            let h = params.voxel_size;
            let uni = SparseFluidUniforms {
                dims: [nx, ny, nz, active_n],
                params: [1.0 / h, h, params.dt / h, params.dt],
                extra: [
                    params.strength.max(0.0),
                    params.viscosity.max(0.0),
                    std::f32::consts::PI / (4.0 * h),
                    std::f32::consts::PI / h,
                ],
            };
            let uni_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-fluid-sgs-uni"),
                    contents: bytemuck::bytes_of(&uni),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let buf_u =
                self.sparse_buf_init("gauge-fluid-sgs-u", bytemuck::cast_slice(&vel.u), true);
            let buf_v =
                self.sparse_buf_init("gauge-fluid-sgs-v", bytemuck::cast_slice(&vel.v), true);
            let buf_w =
                self.sparse_buf_init("gauge-fluid-sgs-w", bytemuck::cast_slice(&vel.w), true);
            let buf_sgs = self.sparse_buf_init(
                "gauge-fluid-sgs-state",
                bytemuck::cast_slice(sgs_state),
                true,
            );
            let buf_tau = self.sparse_buf_empty("gauge-fluid-sgs-tau", tau_bytes, false);
            let bg = self.make_sparse_fluid_bg(
                &sk.layout,
                "gauge-fluid-sgs-bg",
                &uni_buf,
                [&buf_u, &buf_v, &buf_w, &buf_sgs, &buf_tau, &buf_bricks],
            );

            let st_sgs = self.sparse_buf_read("gauge-fluid-sgs-read-state", sgs_bytes);
            let st_du = self.sparse_buf_read("gauge-fluid-sgs-read-du", u_bytes);
            let st_dv = self.sparse_buf_read("gauge-fluid-sgs-read-dv", v_bytes);
            let st_dw = self.sparse_buf_read("gauge-fluid-sgs-read-dw", w_bytes);

            let (gx, gy, gz) = (nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));
            let stress_groups = if active_n > 0 {
                [active_n, 8, 1]
            } else {
                [gx, gy, gz]
            };
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gauge-fluid-sgs-enc"),
                });
            dispatch_pass(
                &mut enc,
                "gauge-fluid-sgs-stress",
                &sk.wave_packet_sgs_stress,
                &bg,
                stress_groups,
            );
            dispatch_pass(
                &mut enc,
                "gauge-fluid-sgs-flux-u",
                &sk.wave_packet_sgs_flux_u,
                &bg,
                [(nx + 1).div_ceil(4), gy, gz],
            );
            dispatch_pass(
                &mut enc,
                "gauge-fluid-sgs-flux-v",
                &sk.wave_packet_sgs_flux_v,
                &bg,
                [gx, (ny + 1).div_ceil(4), gz],
            );
            dispatch_pass(
                &mut enc,
                "gauge-fluid-sgs-flux-w",
                &sk.wave_packet_sgs_flux_w,
                &bg,
                [gx, gy, (nz + 1).div_ceil(4)],
            );
            enc.copy_buffer_to_buffer(&buf_sgs, 0, &st_sgs, 0, Some(sgs_bytes));
            enc.copy_buffer_to_buffer(&buf_u, 0, &st_du, 0, Some(u_bytes));
            enc.copy_buffer_to_buffer(&buf_v, 0, &st_dv, 0, Some(v_bytes));
            enc.copy_buffer_to_buffer(&buf_w, 0, &st_dw, 0, Some(w_bytes));
            let sub = self.queue.submit([enc.finish()]);
            if now(val.pop()).is_some()
                || now(oom.pop()).is_some()
                || self.failed.load(Ordering::Relaxed)
            {
                return None;
            }
            (st_sgs, st_du, st_dv, st_dw, sub)
        };

        let new_sgs = self.map_f32_buffer(&st_sgs, sub.clone(), cells * 4)?;
        sgs_state.copy_from_slice(&new_sgs);
        let du = self.map_f32_buffer(&st_du, sub.clone(), u_len)?;
        let dv = self.map_f32_buffer(&st_dv, sub.clone(), v_len)?;
        let dw = self.map_f32_buffer(&st_dw, sub, w_len)?;
        Some(apply_sgs_deltas_with_passivity(
            vel,
            &du,
            &dv,
            &dw,
            params.energy_budget_eta,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::sparse_ref::{
        cidx, covector_advect_mac_cpu, init_identity_flow_map, init_wave_packet_sgs_state,
        sparse_advect_scalar_cpu, uidx, vidx, wave_packet_sgs_step_cpu, widx,
    };
    use super::*;

    #[test]
    fn fluid_sparse_wgsl_translates_to_opencl() {
        let count = crate::written_for_opencl(FLUID_SPARSE_WGSL)
            .expect("fluid_sparse.wgsl must translate cleanly to OpenCL C");
        assert_eq!(count, 9, "expected all 9 Phase 4 sparse fluid kernels");
    }

    #[test]
    fn sparse_brick_grid_culls_empty_air_and_matches_dense_advection() {
        let dims = [32u32, 32, 32];
        let [nx, ny, nz] = [32usize, 32, 32];
        let cells = nx * ny * nz;
        let mut scalar = vec![0.0f32; cells];
        for k in 10..14 {
            for j in 10..14 {
                for i in 10..14 {
                    scalar[cidx(i, j, k, nx, ny)] = 1.0;
                }
            }
        }
        let sparse = SparseBrickGrid::from_scalar_field(dims, &scalar, 1e-4, 0);
        assert_eq!(sparse.total_bricks(), 64);
        assert_eq!(sparse.active_bricks().len(), 1);
        assert!(sparse.skipped_fraction() > 0.98);

        let dilated = SparseBrickGrid::from_scalar_field(dims, &scalar, 1e-4, 1);
        assert!(dilated.active_bricks().len() <= 27);
        assert!(dilated.skipped_fraction() > 0.55);

        let u = vec![0.5f32; (nx + 1) * ny * nz];
        let v = vec![0.25f32; nx * (ny + 1) * nz];
        let w = vec![0.0f32; nx * ny * (nz + 1)];
        let params = FluidAdvectParams {
            dims,
            voxel_size: 0.1,
            dt: 0.05,
            dissipation: 0.0,
        };
        let sparse_out = sparse_advect_scalar_cpu(
            params,
            &dilated,
            MacVelocitySlice {
                u: &u,
                v: &v,
                w: &w,
            },
            &scalar,
        )
        .expect("sparse");
        let all_bricks = SparseBrickGrid::from_scalar_field(dims, &vec![1.0; cells], 0.5, 0);
        let dense_out = sparse_advect_scalar_cpu(
            params,
            &all_bricks,
            MacVelocitySlice {
                u: &u,
                v: &v,
                w: &w,
            },
            &scalar,
        )
        .expect("dense");
        let max_diff = sparse_out
            .iter()
            .zip(dense_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "sparse vs dense max diff = {max_diff}");

        let mpm_bricks = SparseBrickGrid::from_positions(
            dims,
            [0.0; 3],
            0.1,
            &[[0.2, 0.2, 0.2], [0.25, 0.22, 0.21]],
            0,
        );
        assert_eq!(mpm_bricks.active_bricks().len(), 1);
        assert!(mpm_bricks.skipped_fraction() > 0.98);
    }

    #[test]
    fn covector_pullback_preserves_vortex_energy_and_parity() {
        let dims = [16u32, 16, 16];
        let [nx, ny, nz] = [16usize, 16, 16];
        let mut u = vec![0.0f32; (nx + 1) * ny * nz];
        let mut v = vec![0.0f32; nx * (ny + 1) * nz];
        let w = vec![0.0f32; nx * ny * (nz + 1)];
        for k in 2..14 {
            for j in 2..14 {
                for i in 2..=14 {
                    let (rx, ry) = (i as f32 - 8.0, (j as f32 + 0.5) - 8.0);
                    u[uidx(i, j, k, nx, ny)] = -ry * 0.4 * (-(rx * rx + ry * ry) / 12.0).exp();
                }
            }
        }
        for k in 2..14 {
            for j in 2..=14 {
                for i in 2..14 {
                    let (rx, ry) = ((i as f32 + 0.5) - 8.0, j as f32 - 8.0);
                    v[vidx(i, j, k, nx, ny)] = rx * 0.4 * (-(rx * rx + ry * ry) / 12.0).exp();
                }
            }
        }
        let vel0 = MacVelocityOwned { u, v, w };
        let e0: f64 = vel0
            .u
            .iter()
            .chain(&vel0.v)
            .map(|&x| (x as f64).powi(2))
            .sum();
        let params = CovectorAdvectParams {
            dims,
            voxel_size: 0.1,
            dt: 0.05,
        };
        let mut phi = init_identity_flow_map(dims);
        let mut cur = vel0.clone();
        for _ in 0..4 {
            cur = covector_advect_mac_cpu(params, cur.as_slice(), vel0.as_slice(), &mut phi, None)
                .expect("covector cpu");
        }
        let e1: f64 = cur
            .u
            .iter()
            .chain(&cur.v)
            .map(|&x| (x as f64).powi(2))
            .sum();
        assert!(
            e1 > 0.75 * e0,
            "vortex energy decayed too fast: {e1} vs {e0}"
        );
        assert!(cur.u.iter().chain(&cur.v).all(|x| x.is_finite()));

        if let Some(gpu) = crate::shared() {
            let mut phi_g = init_identity_flow_map(dims);
            let mut phi_c = init_identity_flow_map(dims);
            let out_g = gpu
                .fluid_covector_advect_3d(
                    params,
                    vel0.as_slice(),
                    vel0.as_slice(),
                    &mut phi_g,
                    None,
                )
                .expect("gpu covector");
            let out_c =
                covector_advect_mac_cpu(params, vel0.as_slice(), vel0.as_slice(), &mut phi_c, None)
                    .expect("cpu covector");
            let max_diff = out_g
                .u
                .iter()
                .zip(out_c.u.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "GPU vs CPU covector diff = {max_diff}");
        }
    }

    #[test]
    fn wave_packet_sgs_conserves_exact_discrete_momentum_and_passivity() {
        let dims = [16u32, 16, 16];
        let [nx, ny, nz] = [16usize, 16, 16];
        let mut u = vec![0.0f32; (nx + 1) * ny * nz];
        let mut v = vec![0.0f32; nx * (ny + 1) * nz];
        let mut w = vec![0.0f32; nx * ny * (nz + 1)];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    u[uidx(i, j, k, nx, ny)] = ((j as f32 * 0.35).sin()
                        + 0.5 * (k as f32 * 0.3).cos())
                        * (i as f32 * 0.125).cos();
                }
            }
        }
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    v[vidx(i, j, k, nx, ny)] =
                        ((i as f32 * 0.3).cos() - 0.4 * (k as f32 * 0.25).sin()) * 0.8;
                }
            }
        }
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    w[widx(i, j, k, nx, ny)] =
                        ((i as f32 * 0.2).sin() * (j as f32 * 0.3).cos()) * 0.7;
                }
            }
        }
        let mut vel = MacVelocityOwned { u, v, w };
        let mut state = init_wave_packet_sgs_state(dims);
        let params = WavePacketSgsGpuParams::default_for(dims, 0.1, 0.02);
        let stats =
            wave_packet_sgs_step_cpu(params, &mut vel, &mut state, None).expect("cpu sgs step");
        assert!(stats.sum_du.abs() < 1e-4, "sum_du={}", stats.sum_du);
        assert!(stats.sum_dv.abs() < 1e-4, "sum_dv={}", stats.sum_dv);
        assert!(stats.sum_dw.abs() < 1e-4, "sum_dw={}", stats.sum_dw);
        assert!(stats.energy_after <= stats.energy_before + 1e-5);
    }
}
