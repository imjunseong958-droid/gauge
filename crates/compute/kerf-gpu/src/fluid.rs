//! GPU 3D MAC staggered-grid Eulerian fluid compute kernels (`fluid.wgsl`).
//!
//! Offloads the heaviest $O(N^3)$ fluid stages—Hodge–Helmholtz Red–Black SOR pressure projection
//! (all SOR passes batched into a single command submission with zero host roundtrips) and
//! semi-Lagrangian trilinear scalar advection—onto `kerf-gpu`'s shared device while keeping
//! `kerf-gpu` isolated from `kerf-sim`.

use super::*;

pub(crate) const FLUID_WGSL: &str = include_str!("fluid.wgsl");

/// Lazily built 3D fluid compute pipelines.
pub struct Kernels {
    layout: wgpu::BindGroupLayout,
    compute_divergence: wgpu::ComputePipeline,
    sor_pressure_pass: wgpu::ComputePipeline,
    subtract_gradient_u: wgpu::ComputePipeline,
    subtract_gradient_v: wgpu::ComputePipeline,
    subtract_gradient_w: wgpu::ComputePipeline,
    advect_scalar: wgpu::ComputePipeline,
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
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kerf-fluid-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_rw(1),
                storage_rw(2),
                storage_rw(3),
                storage_rw(4),
                storage_rw(5),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kerf-fluid"),
            source: wgpu::ShaderSource::Wgsl(FLUID_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kerf-fluid-pl"),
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
            compute_divergence: make("compute_divergence"),
            sor_pressure_pass: make("sor_pressure_pass"),
            subtract_gradient_u: make("subtract_gradient_u"),
            subtract_gradient_v: make("subtract_gradient_v"),
            subtract_gradient_w: make("subtract_gradient_w"),
            advect_scalar: make("advect_scalar"),
        }
    }
}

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

impl Gpu {
    fn fluid_kernels(&self) -> Option<&Kernels> {
        self.fluid
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(k) => Some(k),
                Err(error) => {
                    eprintln!("kerf-gpu: 3D fluid compute stays on CPU: {error}");
                    None
                }
            })
            .as_ref()
    }

    /// Execute full 3D MAC Hodge–Helmholtz pressure projection (divergence → `sor_iters` Red–Black
    /// SOR sweeps → velocity gradient subtraction) on the GPU in a single command submission,
    /// returning the divergence-free `(u, v, w)` face velocity buffers.
    pub fn fluid_project_mac_3d(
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
                    label: Some("kerf-fluid-u-red"),
                    contents: bytemuck::bytes_of(&uni_red),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let uni_black_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-fluid-u-black"),
                    contents: bytemuck::bytes_of(&uni_black),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let buf_u = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-fluid-vel-u"),
                    contents: bytemuck::cast_slice(vel_u),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                });
            let buf_v = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-fluid-vel-v"),
                    contents: bytemuck::cast_slice(vel_v),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                });
            let buf_w = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-fluid-vel-w"),
                    contents: bytemuck::cast_slice(vel_w),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                });
            let buf_div = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-fluid-div"),
                size: cell_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let buf_p = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-fluid-press"),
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
            let bg_red = make_bg("kerf-fluid-bg-red", &uni_red_buf);
            let bg_black = make_bg("kerf-fluid-bg-black", &uni_black_buf);

            let st_u = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-fluid-u-read"),
                size: u_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let st_v = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-fluid-v-read"),
                size: v_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let st_w = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-fluid-w-read"),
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
                    label: Some("kerf-fluid-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kerf-fluid-div"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.compute_divergence);
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups(gx, gy, gz);
            }
            for _ in 0..params.sor_iters {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("kerf-fluid-sor-red"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.sor_pressure_pass);
                    pass.set_bind_group(0, &bg_red, &[]);
                    pass.dispatch_workgroups(gx, gy, gz);
                }
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("kerf-fluid-sor-black"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.sor_pressure_pass);
                    pass.set_bind_group(0, &bg_black, &[]);
                    pass.dispatch_workgroups(gx, gy, gz);
                }
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kerf-fluid-sub-u"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.subtract_gradient_u);
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups((nx + 1).div_ceil(4), gy, gz);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kerf-fluid-sub-v"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.subtract_gradient_v);
                pass.set_bind_group(0, &bg_red, &[]);
                pass.dispatch_workgroups(gx, (ny + 1).div_ceil(4), gz);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kerf-fluid-sub-w"),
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
    /// Execute 3D semi-Lagrangian trilinear scalar advection on the GPU.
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
        let [nx, ny, nz] = dims;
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
        if src_scalar.len() != cells
            || vel_u.len() != u_len
            || vel_v.len() != v_len
            || vel_w.len() != w_len
        {
            return None;
        }
        let kernels = self.fluid_kernels()?;
        let cell_bytes = (cells as u64).checked_mul(4)?;
        let limits = self.device.limits();
        let max_buf = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if cell_bytes > max_buf {
            return None;
        }

        let uni = FluidUniforms {
            dims: [nx, ny, nz, 0],
            params: [
                1.0 / voxel_size,
                voxel_size * voxel_size,
                1.0,
                dt / voxel_size,
            ],
            extra: [(-dissipation.max(0.0) * dt).exp(), 0.0, 0.0, 0.0],
        };

        let (staging, submission) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

            let uni_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-fluid-adv-u"),
                    contents: bytemuck::bytes_of(&uni),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let buf_u = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-fluid-adv-vel-u"),
                    contents: bytemuck::cast_slice(vel_u),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let buf_v = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-fluid-adv-vel-v"),
                    contents: bytemuck::cast_slice(vel_v),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let buf_w = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-fluid-adv-vel-w"),
                    contents: bytemuck::cast_slice(vel_w),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let buf_src = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-fluid-adv-src"),
                    contents: bytemuck::cast_slice(src_scalar),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let buf_dst = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-fluid-adv-dst"),
                size: cell_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-fluid-adv-read"),
                size: cell_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kerf-fluid-adv-bg"),
                layout: &kernels.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uni_buf.as_entire_binding(),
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
                        resource: buf_src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buf_dst.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("kerf-fluid-adv-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kerf-fluid-adv-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.advect_scalar);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));
            }
            encoder.copy_buffer_to_buffer(&buf_dst, 0, &staging, 0, Some(cell_bytes));
            let submission = self.queue.submit([encoder.finish()]);
            let val_err = now(val_scope.pop());
            let oom_err = now(oom_scope.pop());
            if val_err.is_some() || oom_err.is_some() || self.failed.load(Ordering::Relaxed) {
                return None;
            }
            (staging, submission)
        };

        self.map_f32_buffer(&staging, submission, cells)
    }
}
