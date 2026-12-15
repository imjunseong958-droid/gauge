//! GPU Graph-Colored Vertex Block Descent / Augmented VBD compute pipeline (`vbd.wgsl`)
//! (Chen et al., SIGGRAPH 2024/2025) with exact CPU reference parity.
//!
//! Each color group in the mesh's graph coloring is an independent set, so every vertex in a
//! color group solves its exact $3\times 3$ local Newton system $H_{ii} \Delta x_i = -g_i$
//! concurrently in one GPU workgroup pass with zero data races and unconditional variational
//! energy descent.

use super::*;

pub(crate) const VBD_WGSL: &str = include_str!("vbd.wgsl");

/// Lazily built GPU Vertex Block Descent compute pipeline.
pub struct Kernels {
    layout: wgpu::BindGroupLayout,
    color_sweep: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kerf-vbd-layout"),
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
                storage(1, false),
                storage(2, true),
                storage(3, true),
                storage(4, true),
                storage(5, true),
                storage(6, true),
                storage(7, true),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kerf-vbd"),
            source: wgpu::ShaderSource::Wgsl(VBD_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kerf-vbd-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let color_sweep = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vbd_color_sweep"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("vbd_color_sweep"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            layout,
            color_sweep,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VbdUniforms {
    counts: [u32; 4],
    params: [f32; 4],
    plane0: [f32; 4],
    plane1: [f32; 4],
    plane2: [f32; 4],
    plane3: [f32; 4],
}

/// Parameters for one GPU/CPU Graph-Colored VBD variational solve.
#[derive(Clone, Debug)]
pub struct VbdStepParams {
    pub dt: f32,
    pub stretch_k: f32,
    pub iterations: u32,
    /// Optional primary ground/obstacle half-space `(normal, offset, kappa, d_hat)` with IPC $C^2$ log-barrier.
    pub plane: Option<([f32; 3], f32, f32, f32)>,
    /// Optional extra half-space planes `(normal, offset)` sharing `kappa`/`d_hat` (up to 3 additional, 4 total).
    pub extra_planes: Vec<([f32; 3], f32)>,
    /// CSR offsets into `color_verts` per color group: `(offset, count)`.
    pub color_groups: Vec<(u32, u32)>,
}

/// Flat GPU-ready mesh & state payload for Graph-Colored VBD.
#[derive(Clone, Debug)]
pub struct VbdMeshState {
    /// `[x, y, z, mass]` (`mass <= 0` = pinned).
    pub pos_mass: Vec<[f32; 4]>,
    /// `[yx, yy, yz, pin_stiffness]`.
    pub target_pin: Vec<[f32; 4]>,
    /// `[0..n)`: rest positions `[rx, ry, rz, has_custom_pin_target]`;
    /// optional `[n..2*n)`: soft-pin targets `[px, py, pz, 0.0]` when `has_custom_pin_target > 0.5`.
    pub rest_pos: Vec<[f32; 4]>,
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub edge_weights: Vec<f32>,
    pub color_verts: Vec<u32>,
}

impl VbdStepParams {
    fn pack_planes(&self) -> (u32, [[f32; 4]; 4], f32, f32) {
        let mut planes = [[0.0f32, 1.0, 0.0, 0.0]; 4];
        let mut count = 0u32;
        let (kappa, d_hat) = match self.plane {
            Some((norm, offset, k, dh)) => {
                planes[0] = [norm[0], norm[1], norm[2], offset];
                count = 1;
                (k, dh)
            }
            None => (0.0, 0.02),
        };
        for &(norm, offset) in &self.extra_planes {
            if (count as usize) >= 4 {
                break;
            }
            planes[count as usize] = [norm[0], norm[1], norm[2], offset];
            count += 1;
        }
        (count, planes, kappa, d_hat)
    }
}

impl Gpu {
    fn vbd_kernels(&self) -> Option<&Kernels> {
        self.vbd
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(k) => Some(k),
                Err(error) => {
                    eprintln!("kerf-gpu: VBD compute stays on CPU: {error}");
                    None
                }
            })
            .as_ref()
    }

    /// Run `params.iterations` full Graph-Colored Vertex Block Descent sweeps on the GPU in a
    /// single command submission.
    pub fn step_surface_vbd(&self, params: &VbdStepParams, state: &mut VbdMeshState) -> Option<()> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let kernels = self.vbd_kernels()?;
        let n = state.pos_mass.len();
        if n == 0 || params.iterations == 0 || params.color_groups.is_empty() {
            return Some(());
        }
        if state.target_pin.len() != n
            || (state.rest_pos.len() != n && state.rest_pos.len() != n * 2)
            || state.row_ptr.len() != n + 1
        {
            return None;
        }
        let pm_bytes = (n as u64).checked_mul(16)?;
        let rest_bytes = (state.rest_pos.len() as u64).checked_mul(16)?;
        let limits = self.device.limits();
        let max_buf = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if pm_bytes > max_buf || rest_bytes > max_buf {
            return None;
        }

        let inv_dt_sq = 1.0 / (params.dt * params.dt).max(1e-12);
        let (plane_count, planes, kappa, d_hat) = params.pack_planes();

        let (staging, sub) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

            let pm_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-vbd-pm"),
                    contents: bytemuck::cast_slice(&state.pos_mass),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                });
            let tp_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-vbd-tp"),
                    contents: bytemuck::cast_slice(&state.target_pin),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let rest_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-vbd-rest"),
                    contents: bytemuck::cast_slice(&state.rest_pos),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let rp_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-vbd-rp"),
                    contents: bytemuck::cast_slice(&state.row_ptr),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let ci_slice = if state.col_idx.is_empty() {
                &[0u32][..]
            } else {
                &state.col_idx
            };
            let ew_slice = if state.edge_weights.is_empty() {
                &[0.0f32][..]
            } else {
                &state.edge_weights
            };
            let ci_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-vbd-ci"),
                    contents: bytemuck::cast_slice(ci_slice),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let ew_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-vbd-ew"),
                    contents: bytemuck::cast_slice(ew_slice),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let cv_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-vbd-cv"),
                    contents: bytemuck::cast_slice(&state.color_verts),
                    usage: wgpu::BufferUsages::STORAGE,
                });

            // Pre-build one bind group per color group so the iteration loop encodes zero allocations.
            let mut color_bgs = Vec::with_capacity(params.color_groups.len());
            let mut color_u_bufs = Vec::with_capacity(params.color_groups.len());
            for &(offset, count) in &params.color_groups {
                let uni = VbdUniforms {
                    counts: [offset, count, plane_count, n as u32],
                    params: [inv_dt_sq, params.stretch_k, kappa, d_hat],
                    plane0: planes[0],
                    plane1: planes[1],
                    plane2: planes[2],
                    plane3: planes[3],
                };
                let u_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("kerf-vbd-uni"),
                        contents: bytemuck::bytes_of(&uni),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("kerf-vbd-bg"),
                    layout: &kernels.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: pm_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: tp_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: rest_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: rp_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: ci_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: ew_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: cv_buf.as_entire_binding(),
                        },
                    ],
                });
                color_u_bufs.push(u_buf);
                color_bgs.push((bg, count));
            }

            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-vbd-read"),
                size: pm_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("kerf-vbd-enc"),
                });
            for _ in 0..params.iterations {
                for (bg, count) in &color_bgs {
                    if *count == 0 {
                        continue;
                    }
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("kerf-vbd-color"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.color_sweep);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
                }
            }
            enc.copy_buffer_to_buffer(&pm_buf, 0, &staging, 0, Some(pm_bytes));
            let sub = self.queue.submit([enc.finish()]);
            let _ = color_u_bufs;
            let val_err = now(val_scope.pop());
            let oom_err = now(oom_scope.pop());
            if val_err.is_some() || oom_err.is_some() || self.failed.load(Ordering::Relaxed) {
                return None;
            }
            (staging, sub)
        };

        let out_floats = self.map_f32_buffer(&staging, sub, n * 4)?;
        for i in 0..n {
            state.pos_mass[i] = [
                out_floats[i * 4],
                out_floats[i * 4 + 1],
                out_floats[i * 4 + 2],
                out_floats[i * 4 + 3],
            ];
        }
        Some(())
    }
}

/// Exact CPU reference matching `vbd.wgsl` for headless fallback and GPU parity testing.
pub fn step_surface_vbd_cpu(params: &VbdStepParams, state: &mut VbdMeshState) {
    let n = state.pos_mass.len();
    let inv_dt_sq = 1.0 / (params.dt * params.dt).max(1e-12);
    let (plane_count, planes, kappa, d_hat) = params.pack_planes();
    let active_planes = &planes[..(plane_count as usize).min(4)];

    for _ in 0..params.iterations {
        for &(offset, count) in &params.color_groups {
            for local in 0..count {
                let vi = state.color_verts[(offset + local) as usize] as usize;
                let pm = state.pos_mass[vi];
                let mass = pm[3];
                if mass <= 0.0 {
                    continue;
                }
                let xi = [pm[0], pm[1], pm[2]];
                let tp = state.target_pin[vi];
                let ri = state.rest_pos[vi];
                let m_h2 = mass * inv_dt_sq;
                let mut g = [
                    m_h2 * (xi[0] - tp[0]),
                    m_h2 * (xi[1] - tp[1]),
                    m_h2 * (xi[2] - tp[2]),
                ];
                let mut h00 = m_h2;
                let mut h11 = m_h2;
                let mut h22 = m_h2;
                let mut h01 = 0.0f32;
                let mut h02 = 0.0f32;
                let mut h12 = 0.0f32;

                if params.stretch_k > 0.0 {
                    let di = [xi[0] - ri[0], xi[1] - ri[1], xi[2] - ri[2]];
                    let r0 = state.row_ptr[vi] as usize;
                    let r1 = state.row_ptr[vi + 1] as usize;
                    let mut w_sum = 0.0f32;
                    let mut lap = [0.0f32; 3];
                    for e in r0..r1 {
                        let vj = state.col_idx[e] as usize;
                        let w = state.edge_weights[e];
                        let pj = state.pos_mass[vj];
                        let rj = state.rest_pos[vj];
                        lap[0] += w * (di[0] - (pj[0] - rj[0]));
                        lap[1] += w * (di[1] - (pj[1] - rj[1]));
                        lap[2] += w * (di[2] - (pj[2] - rj[2]));
                        w_sum += w;
                    }
                    g[0] += params.stretch_k * lap[0];
                    g[1] += params.stretch_k * lap[1];
                    g[2] += params.stretch_k * lap[2];
                    let kh = params.stretch_k * w_sum;
                    h00 += kh;
                    h11 += kh;
                    h22 += kh;
                }
                if tp[3] > 0.0 {
                    let pin_tgt = if ri[3] > 0.5 && state.rest_pos.len() > n + vi {
                        let pt = state.rest_pos[n + vi];
                        [pt[0], pt[1], pt[2]]
                    } else {
                        [ri[0], ri[1], ri[2]]
                    };
                    g[0] += tp[3] * (xi[0] - pin_tgt[0]);
                    g[1] += tp[3] * (xi[1] - pin_tgt[1]);
                    g[2] += tp[3] * (xi[2] - pin_tgt[2]);
                    h00 += tp[3];
                    h11 += tp[3];
                    h22 += tp[3];
                }
                for pl in active_planes {
                    let n_vec = [pl[0], pl[1], pl[2]];
                    let offset = pl[3];
                    let d = xi[0] * n_vec[0] + xi[1] * n_vec[1] + xi[2] * n_vec[2] - offset;
                    if d < d_hat {
                        let d_safe = d.max(1e-4);
                        let gap = d_safe - d_hat;
                        let ln_r = (d_safe / d_hat).ln();
                        let db = -2.0 * gap * ln_r - (gap * gap) / d_safe;
                        let d2b = (-2.0 * ln_r - 4.0 * gap / d_safe
                            + (gap * gap) / (d_safe * d_safe))
                            .max(0.0);
                        g[0] += kappa * db * n_vec[0];
                        g[1] += kappa * db * n_vec[1];
                        g[2] += kappa * db * n_vec[2];
                        let kh = kappa * d2b;
                        h00 += kh * n_vec[0] * n_vec[0];
                        h01 += kh * n_vec[0] * n_vec[1];
                        h02 += kh * n_vec[0] * n_vec[2];
                        h11 += kh * n_vec[1] * n_vec[1];
                        h12 += kh * n_vec[1] * n_vec[2];
                        h22 += kh * n_vec[2] * n_vec[2];
                    }
                }
                let b = [-g[0], -g[1], -g[2]];
                let c00 = h11 * h22 - h12 * h12;
                let c01 = -(h01 * h22 - h12 * h02);
                let c02 = h01 * h12 - h11 * h02;
                let c11 = h00 * h22 - h02 * h02;
                let c12 = -(h00 * h12 - h01 * h02);
                let c22 = h00 * h11 - h01 * h01;
                let det = h00 * c00 + h01 * c01 + h02 * c02;
                let dx = if det.abs() <= 1e-12 {
                    [
                        b[0] / h00.max(1e-6),
                        b[1] / h11.max(1e-6),
                        b[2] / h22.max(1e-6),
                    ]
                } else {
                    let inv = 1.0 / det;
                    [
                        (c00 * b[0] + c01 * b[1] + c02 * b[2]) * inv,
                        (c01 * b[0] + c11 * b[1] + c12 * b[2]) * inv,
                        (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv,
                    ]
                };
                let mut xn = [xi[0] + dx[0], xi[1] + dx[1], xi[2] + dx[2]];
                for pl in active_planes {
                    let n_vec = [pl[0], pl[1], pl[2]];
                    let offset = pl[3];
                    let d_next = xn[0] * n_vec[0] + xn[1] * n_vec[1] + xn[2] * n_vec[2] - offset;
                    if d_next < 1e-4 {
                        let push = 1e-4 - d_next;
                        xn[0] += n_vec[0] * push;
                        xn[1] += n_vec[1] * push;
                        xn[2] += n_vec[2] * push;
                    }
                }
                state.pos_mass[vi] = [xn[0], xn[1], xn[2], mass];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_and_cpu_vbd_parity_with_plane_barrier_and_custom_pin_target() {
        // Simple 4-vertex bipartite chain (2 colors: {0, 2} and {1, 3}) with custom pin target on v2
        // and two half-space barriers (floor y >= 0 and wall x >= -0.05).
        let params = VbdStepParams {
            dt: 0.02,
            stretch_k: 40.0,
            iterations: 8,
            plane: Some(([0.0, 1.0, 0.0], 0.0, 500.0, 0.05)),
            extra_planes: vec![([1.0, 0.0, 0.0], -0.05)],
            color_groups: vec![(0, 2), (2, 2)],
        };
        let init = VbdMeshState {
            pos_mass: vec![
                [0.0, 0.2, 0.0, 0.0], // hard-pinned
                [0.1, 0.06, 0.0, 0.5],
                [0.2, 0.08, 0.0, 0.5],
                [0.3, 0.2, 0.0, 0.0], // hard-pinned
            ],
            target_pin: vec![
                [0.0, 0.2, 0.0, 0.0],
                [0.1, -0.05, 0.0, 0.0],   // gravity pulls below plane y=0
                [0.2, 0.08, 0.0, 5000.0], // stiff soft-pin toward custom target [0.2, 0.5, 0.0]
                [0.3, 0.2, 0.0, 0.0],
            ],
            rest_pos: vec![
                [0.0, 0.2, 0.0, 0.0],
                [0.1, 0.2, 0.0, 0.0],
                [0.2, 0.2, 0.0, 1.0], // custom pin target flag
                [0.3, 0.2, 0.0, 0.0],
                // [n..2n) custom pin targets:
                [0.0, 0.2, 0.0, 0.0],
                [0.1, 0.2, 0.0, 0.0],
                [0.2, 0.5, 0.0, 0.0], // custom target well above rest_pos.y = 0.2
                [0.3, 0.2, 0.0, 0.0],
            ],
            row_ptr: vec![0, 1, 3, 5, 6],
            col_idx: vec![1, 0, 2, 1, 3, 2],
            edge_weights: vec![1.0; 6],
            color_verts: vec![0, 2, 1, 3],
        };

        let mut cpu = init.clone();
        step_surface_vbd_cpu(&params, &mut cpu);
        assert!(
            cpu.pos_mass[1][1] > 0.0,
            "IPC plane barrier must hold v1 above y=0"
        );
        assert!(
            cpu.pos_mass[2][1] > 0.35,
            "soft-pin must pull v2 toward custom target y=0.5 (not rest y=0.2), got {}",
            cpu.pos_mass[2][1]
        );
        assert_eq!(cpu.pos_mass[0], [0.0, 0.2, 0.0, 0.0]);
        assert_eq!(cpu.pos_mass[3], [0.3, 0.2, 0.0, 0.0]);

        if let Some(gpu) = Gpu::new() {
            let mut gpu_st = init;
            if gpu.step_surface_vbd(&params, &mut gpu_st).is_some() {
                for (g, c) in gpu_st.pos_mass.iter().zip(&cpu.pos_mass) {
                    for k in 0..4 {
                        assert!(
                            (g[k] - c[k]).abs() < 1e-4,
                            "GPU vs CPU VBD mismatch: gpu={g:?} cpu={c:?}"
                        );
                    }
                }
            }
        }
    }
}
