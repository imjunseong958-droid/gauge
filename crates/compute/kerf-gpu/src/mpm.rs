//! Batched multi-environment 3D MLS-MPM / APIC GPU compute pipeline (`mpm.wgsl`) with exact
//! CPU reference parity.
//!
//! Dispatches `substeps` iterations of `mpm_clear_grid -> mpm_p2g -> mpm_grid_update -> mpm_g2p`
//! across `batch_size` parallel MPM worlds in a single command submission with zero host
//! roundtrips, keeping `kerf-gpu` (`Base(2)`) cleanly isolated from `kerf-sim` (`Domain("motion")`).

use super::*;

pub(crate) const MPM_WGSL: &str = include_str!("mpm.wgsl");

const FIXED_SCALE: f32 = 65536.0;
const INV_FIXED_SCALE: f32 = 1.0 / FIXED_SCALE;

/// Lazily built 3D batched MLS-MPM compute pipelines.
pub struct Kernels {
    layout: wgpu::BindGroupLayout,
    clear_grid: wgpu::ComputePipeline,
    p2g: wgpu::ComputePipeline,
    grid_update: wgpu::ComputePipeline,
    g2p: wgpu::ComputePipeline,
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
            label: Some("kerf-mpm-layout"),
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
                storage_rw(6),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kerf-mpm"),
            source: wgpu::ShaderSource::Wgsl(MPM_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kerf-mpm-pl"),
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
            clear_grid: make("mpm_clear_grid"),
            p2g: make("mpm_p2g"),
            grid_update: make("mpm_grid_update"),
            g2p: make("mpm_g2p"),
        }
    }
}

/// GPU uniform block matching `struct MpmUniforms` in `mpm.wgsl` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MpmUniforms {
    dims: [u32; 4],
    counts: [u32; 4],
    origin_dx: [f32; 4],
    gravity_dt: [f32; 4],
    mat_params: [f32; 4],
}

/// Constitutive model selected for GPU MLS-MPM dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MpmGpuMaterial {
    /// Weakly compressible Tait-EOS liquid (`bulk_modulus`, `gamma`).
    Liquid { bulk_modulus: f32, gamma: f32 },
    /// Compressible Neo-Hookean hyperelastic solid (`mu`, `lambda`).
    NeoHookean { mu: f32, lambda: f32 },
}

/// Parameters for batched multi-environment GPU MLS-MPM stepping.
#[derive(Clone, Copy, Debug)]
pub struct MpmBatchParams {
    pub dims: [u32; 3],
    pub batch_size: u32,
    pub particles_per_env: u32,
    pub origin: [f32; 3],
    pub voxel_size: f32,
    pub gravity: [f32; 3],
    pub dt: f32,
    pub substeps: u32,
    pub boundary_pad: u32,
    pub damping: f32,
    pub friction: f32,
    pub material: MpmGpuMaterial,
}

/// Flat Structure-of-Arrays particle state for `batch_size * particles_per_env` MPM particles.
#[derive(Clone, Debug, PartialEq)]
pub struct MpmBatchState {
    /// `[x, y, z, mass]` per particle.
    pub pos_mass: Vec<[f32; 4]>,
    /// `[vx, vy, vz, vol0]` per particle.
    pub vel_vol: Vec<[f32; 4]>,
    /// Row-major 3×3 APIC affine matrix `C` (9 floats per particle).
    pub c_mat: Vec<f32>,
    /// Row-major 3×3 deformation gradient `F` (9 floats per particle; `F[0] = J` for Liquid).
    pub f_mat: Vec<f32>,
}

impl MpmBatchState {
    /// Allocate identity-F, zero-C particle buffers for `total_particles`.
    pub fn new(pos_mass: Vec<[f32; 4]>, vel_vol: Vec<[f32; 4]>) -> Self {
        let n = pos_mass.len();
        let c_mat = vec![0.0f32; n * 9];
        let mut f_mat = vec![0.0f32; n * 9];
        for i in 0..n {
            f_mat[i * 9] = 1.0;
            f_mat[i * 9 + 4] = 1.0;
            f_mat[i * 9 + 8] = 1.0;
        }
        Self {
            pos_mass,
            vel_vol,
            c_mat,
            f_mat,
        }
    }
}

impl Gpu {
    fn mpm_kernels(&self) -> Option<&Kernels> {
        self.mpm
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(k) => Some(k),
                Err(error) => {
                    eprintln!("kerf-gpu: 3D MPM compute stays on CPU: {error}");
                    None
                }
            })
            .as_ref()
    }

    /// Advance a batched multi-environment 3D MLS-MPM state on the GPU in a single command
    /// submission, returning `None` if GPU MPM pipelines are unavailable (caller falls back to
    /// [`step_mpm_batch_cpu`]).
    pub fn step_mpm_batch(&self, params: &MpmBatchParams, state: &mut MpmBatchState) -> Option<()> {
        let kernels = self.mpm_kernels()?;
        let total_particles = state.pos_mass.len() as u32;
        if total_particles == 0 || params.batch_size == 0 || params.substeps == 0 {
            return Some(());
        }
        let [nx, ny, nz] = params.dims;
        let total_cells = nx
            .checked_mul(ny)?
            .checked_mul(nz)?
            .checked_mul(params.batch_size)?;
        let (mat_kind, p0, p1) = match params.material {
            MpmGpuMaterial::Liquid {
                bulk_modulus,
                gamma,
            } => (0u32, bulk_modulus, gamma),
            MpmGpuMaterial::NeoHookean { mu, lambda } => (1u32, mu, lambda),
        };
        let uniforms = MpmUniforms {
            dims: [nx, ny, nz, params.batch_size],
            counts: [
                params.particles_per_env.max(1),
                total_particles,
                params.boundary_pad,
                mat_kind,
            ],
            origin_dx: [
                params.origin[0],
                params.origin[1],
                params.origin[2],
                params.voxel_size,
            ],
            gravity_dt: [
                params.gravity[0],
                params.gravity[1],
                params.gravity[2],
                params.dt,
            ],
            mat_params: [p0, p1, params.damping, params.friction],
        };

        let rw_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;

        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kerf-mpm-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let pm_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kerf-mpm-pos-mass"),
                contents: bytemuck::cast_slice(&state.pos_mass),
                usage: rw_usage,
            });
        let vv_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kerf-mpm-vel-vol"),
                contents: bytemuck::cast_slice(&state.vel_vol),
                usage: rw_usage,
            });
        let c_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kerf-mpm-c-mat"),
                contents: bytemuck::cast_slice(&state.c_mat),
                usage: rw_usage,
            });
        let f_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kerf-mpm-f-mat"),
                contents: bytemuck::cast_slice(&state.f_mat),
                usage: rw_usage,
            });
        let grid_fixed_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerf-mpm-grid-fixed"),
            size: u64::from(total_cells) * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grid_vel_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerf-mpm-grid-vel"),
            size: u64::from(total_cells) * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kerf-mpm-bg"),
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
                    resource: vv_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: c_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: f_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: grid_fixed_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: grid_vel_buf.as_entire_binding(),
                },
            ],
        });

        let wg_cells = total_cells.div_ceil(64);
        let wg_parts = total_particles.div_ceil(64);

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kerf-mpm-enc"),
            });
        for _ in 0..params.substeps {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("kerf-mpm-step"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(&kernels.clear_grid);
            pass.dispatch_workgroups(wg_cells, 1, 1);
            pass.set_pipeline(&kernels.p2g);
            pass.dispatch_workgroups(wg_parts, 1, 1);
            pass.set_pipeline(&kernels.grid_update);
            pass.dispatch_workgroups(wg_cells, 1, 1);
            pass.set_pipeline(&kernels.g2p);
            pass.dispatch_workgroups(wg_parts, 1, 1);
        }

        let pm_bytes = (state.pos_mass.len() * 16) as u64;
        let vv_bytes = (state.vel_vol.len() * 16) as u64;
        let c_bytes = (state.c_mat.len() * 4) as u64;
        let f_bytes = (state.f_mat.len() * 4) as u64;
        let staging_pm = self.staging_read_buffer("kerf-mpm-read-pm", pm_bytes);
        let staging_vv = self.staging_read_buffer("kerf-mpm-read-vv", vv_bytes);
        let staging_c = self.staging_read_buffer("kerf-mpm-read-c", c_bytes);
        let staging_f = self.staging_read_buffer("kerf-mpm-read-f", f_bytes);
        enc.copy_buffer_to_buffer(&pm_buf, 0, &staging_pm, 0, pm_bytes);
        enc.copy_buffer_to_buffer(&vv_buf, 0, &staging_vv, 0, vv_bytes);
        enc.copy_buffer_to_buffer(&c_buf, 0, &staging_c, 0, c_bytes);
        enc.copy_buffer_to_buffer(&f_buf, 0, &staging_f, 0, f_bytes);

        self.queue.submit([enc.finish()]);
        self.read_staging(&staging_pm, bytemuck::cast_slice_mut(&mut state.pos_mass))?;
        self.read_staging(&staging_vv, bytemuck::cast_slice_mut(&mut state.vel_vol))?;
        self.read_staging(&staging_c, bytemuck::cast_slice_mut(&mut state.c_mat))?;
        self.read_staging(&staging_f, bytemuck::cast_slice_mut(&mut state.f_mat))?;
        Some(())
    }

    fn staging_read_buffer(&self, label: &str, size: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn read_staging(&self, buf: &wgpu::Buffer, dst: &mut [u8]) -> Option<()> {
        let slice = buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;
        let data = slice.get_mapped_range().ok()?;
        dst.copy_from_slice(&data[..dst.len()]);
        drop(data);
        buf.unmap();
        Some(())
    }
}

#[inline]
fn encode_fixed_cpu(v: f32) -> u32 {
    let clamped = (v * FIXED_SCALE).clamp(-2.0e9, 2.0e9);
    (clamped.round() as i32) as u32
}

#[inline]
fn decode_fixed_cpu(bits: u32) -> f32 {
    (bits as i32) as f32 * INV_FIXED_SCALE
}

#[inline]
fn bspline_w_cpu(k: usize, f: f32) -> f32 {
    match k {
        0 => 0.5 * (1.5 - f) * (1.5 - f),
        1 => 0.75 - (f - 1.0) * (f - 1.0),
        _ => 0.5 * (f - 0.5) * (f - 0.5),
    }
}

/// Exact CPU reference matching `mpm.wgsl` (including commutative fixed-point P2G accumulation)
/// used for headless fallback and GPU parity verification.
pub fn step_mpm_batch_cpu(params: &MpmBatchParams, state: &mut MpmBatchState) {
    let nx = params.dims[0] as usize;
    let ny = params.dims[1] as usize;
    let nz = params.dims[2] as usize;
    let batch = params.batch_size as usize;
    let total_particles = state.pos_mass.len();
    if total_particles == 0 || batch == 0 || params.substeps == 0 {
        return;
    }
    let cells_per_env = nx * ny * nz;
    let total_cells = cells_per_env * batch;
    let p_per_env = (params.particles_per_env as usize).max(1);
    let dx = params.voxel_size;
    let inv_dx = 1.0 / dx;
    let dt = params.dt;
    let stride_z = nx * ny;
    let pad = params.boundary_pad as usize;
    let hi_x = nx - 1 - pad;
    let hi_y = ny - 1 - pad;
    let hi_z = nz - 1 - pad;
    let fric = params.friction.clamp(0.0, 1.0);
    let damp = (-params.damping.max(0.0) * dt).exp();

    let mut grid_fixed = vec![0u32; total_cells * 4];
    let mut grid_vel = vec![[0.0f32; 4]; total_cells];

    for _ in 0..params.substeps {
        grid_fixed.fill(0);

        // P2G
        for pi in 0..total_particles {
            let env_id = pi / p_per_env;
            let env_cell_base = env_id * cells_per_env;
            let pm = state.pos_mass[pi];
            let vv = state.vel_vol[pi];
            let mass = pm[3];
            let vol0 = vv[3];
            let cb = pi * 9;
            let scale = -4.0 * dt * inv_dx * inv_dx * vol0;
            let mut s = [0.0f32; 9];
            match params.material {
                MpmGpuMaterial::Liquid {
                    bulk_modulus,
                    gamma,
                } => {
                    let j_val = state.f_mat[cb].clamp(0.25, 4.0);
                    let pressure = (bulk_modulus * ((1.0 / j_val).powf(gamma) - 1.0)).max(0.0);
                    let p_diag = scale * (-pressure * j_val);
                    s[0] = p_diag;
                    s[4] = p_diag;
                    s[8] = p_diag;
                }
                MpmGpuMaterial::NeoHookean { mu, lambda } => {
                    let f = &state.f_mat[cb..cb + 9];
                    let det = f[0] * (f[4] * f[8] - f[5] * f[7])
                        - f[1] * (f[3] * f[8] - f[5] * f[6])
                        + f[2] * (f[3] * f[7] - f[4] * f[6]);
                    let j_safe = det.max(0.2);
                    let lam_ln = lambda * j_safe.ln();
                    let fft00 = f[0] * f[0] + f[1] * f[1] + f[2] * f[2];
                    let fft01 = f[0] * f[3] + f[1] * f[4] + f[2] * f[5];
                    let fft02 = f[0] * f[6] + f[1] * f[7] + f[2] * f[8];
                    let fft11 = f[3] * f[3] + f[4] * f[4] + f[5] * f[5];
                    let fft12 = f[3] * f[6] + f[4] * f[7] + f[5] * f[8];
                    let fft22 = f[6] * f[6] + f[7] * f[7] + f[8] * f[8];
                    s[0] = scale * (mu * (fft00 - 1.0) + lam_ln);
                    s[1] = scale * (mu * fft01);
                    s[2] = scale * (mu * fft02);
                    s[3] = s[1];
                    s[4] = scale * (mu * (fft11 - 1.0) + lam_ln);
                    s[5] = scale * (mu * fft12);
                    s[6] = s[2];
                    s[7] = s[5];
                    s[8] = scale * (mu * (fft22 - 1.0) + lam_ln);
                }
            }
            let mut q = [0.0f32; 9];
            for k in 0..9 {
                q[k] = s[k] + mass * state.c_mat[cb + k];
            }
            let gx = (pm[0] - params.origin[0]) * inv_dx;
            let gy = (pm[1] - params.origin[1]) * inv_dx;
            let gz = (pm[2] - params.origin[2]) * inv_dx;
            let bx = (gx - 0.5).floor() as i32;
            let by = (gy - 0.5).floor() as i32;
            let bz = (gz - 0.5).floor() as i32;
            let fx = gx - bx as f32;
            let fy = gy - by as f32;
            let fz = gz - bz as f32;
            let mv = [mass * vv[0], mass * vv[1], mass * vv[2]];

            for dz in 0..3 {
                let iz = bz + dz as i32;
                if iz < 0 || iz >= nz as i32 {
                    continue;
                }
                let wz = bspline_w_cpu(dz, fz);
                let dpos_z = (dz as f32 - fz) * dx;
                let base_z = env_cell_base + iz as usize * stride_z;
                for dy in 0..3 {
                    let iy = by + dy as i32;
                    if iy < 0 || iy >= ny as i32 {
                        continue;
                    }
                    let w_yz = bspline_w_cpu(dy, fy) * wz;
                    let dpos_y = (dy as f32 - fy) * dx;
                    let base_yz = base_z + iy as usize * nx;
                    for dx_i in 0..3 {
                        let ix = bx + dx_i as i32;
                        if ix < 0 || ix >= nx as i32 {
                            continue;
                        }
                        let w = bspline_w_cpu(dx_i, fx) * w_yz;
                        if w <= 0.0 {
                            continue;
                        }
                        let dpos_x = (dx_i as f32 - fx) * dx;
                        let gbase = (base_yz + ix as usize) * 4;
                        let dm = w * mass;
                        let dpx = w * (mv[0] + q[0] * dpos_x + q[1] * dpos_y + q[2] * dpos_z);
                        let dpy = w * (mv[1] + q[3] * dpos_x + q[4] * dpos_y + q[5] * dpos_z);
                        let dpz = w * (mv[2] + q[6] * dpos_x + q[7] * dpos_y + q[8] * dpos_z);
                        grid_fixed[gbase] = grid_fixed[gbase].wrapping_add(encode_fixed_cpu(dm));
                        grid_fixed[gbase + 1] =
                            grid_fixed[gbase + 1].wrapping_add(encode_fixed_cpu(dpx));
                        grid_fixed[gbase + 2] =
                            grid_fixed[gbase + 2].wrapping_add(encode_fixed_cpu(dpy));
                        grid_fixed[gbase + 3] =
                            grid_fixed[gbase + 3].wrapping_add(encode_fixed_cpu(dpz));
                    }
                }
            }
        }

        // Grid update
        for (cell, gv_slot) in grid_vel.iter_mut().enumerate().take(total_cells) {
            let gbase = cell * 4;
            let m = decode_fixed_cpu(grid_fixed[gbase]);
            if m <= 1e-6 {
                *gv_slot = [0.0; 4];
                continue;
            }
            let inv_m = 1.0 / m;
            let mut vx =
                (decode_fixed_cpu(grid_fixed[gbase + 1]) * inv_m + params.gravity[0] * dt) * damp;
            let mut vy =
                (decode_fixed_cpu(grid_fixed[gbase + 2]) * inv_m + params.gravity[1] * dt) * damp;
            let mut vz =
                (decode_fixed_cpu(grid_fixed[gbase + 3]) * inv_m + params.gravity[2] * dt) * damp;
            let local = cell % cells_per_env;
            let iz = local / stride_z;
            let rem = local - iz * stride_z;
            let iy = rem / nx;
            let ix = rem - iy * nx;
            if (ix <= pad && vx < 0.0) || (ix >= hi_x && vx > 0.0) {
                vx = 0.0;
                vy *= 1.0 - fric;
                vz *= 1.0 - fric;
            }
            if (iy <= pad && vy < 0.0) || (iy >= hi_y && vy > 0.0) {
                vy = 0.0;
                vx *= 1.0 - fric;
                vz *= 1.0 - fric;
            }
            if (iz <= pad && vz < 0.0) || (iz >= hi_z && vz > 0.0) {
                vz = 0.0;
                vx *= 1.0 - fric;
                vy *= 1.0 - fric;
            }
            *gv_slot = [vx, vy, vz, m];
        }

        // G2P
        let apic_k = 4.0 * inv_dx * inv_dx;
        let min_x = params.origin[0] + (pad as f32 + 0.5) * dx;
        let min_y = params.origin[1] + (pad as f32 + 0.5) * dx;
        let min_z = params.origin[2] + (pad as f32 + 0.5) * dx;
        let max_x = params.origin[0] + (hi_x as f32 - 0.5) * dx;
        let max_y = params.origin[1] + (hi_y as f32 - 0.5) * dx;
        let max_z = params.origin[2] + (hi_z as f32 - 0.5) * dx;

        for pi in 0..total_particles {
            let env_id = pi / p_per_env;
            let env_cell_base = env_id * cells_per_env;
            let pm = state.pos_mass[pi];
            let vv = state.vel_vol[pi];
            let gx = (pm[0] - params.origin[0]) * inv_dx;
            let gy = (pm[1] - params.origin[1]) * inv_dx;
            let gz = (pm[2] - params.origin[2]) * inv_dx;
            let bx = (gx - 0.5).floor() as i32;
            let by = (gy - 0.5).floor() as i32;
            let bz = (gz - 0.5).floor() as i32;
            let fx = gx - bx as f32;
            let fy = gy - by as f32;
            let fz = gz - bz as f32;

            let mut v_new = [0.0f32; 3];
            let mut c = [0.0f32; 9];
            for dz in 0..3 {
                let iz = bz + dz as i32;
                if iz < 0 || iz >= nz as i32 {
                    continue;
                }
                let wz = bspline_w_cpu(dz, fz);
                let dpos_z = (dz as f32 - fz) * dx;
                let base_z = env_cell_base + iz as usize * stride_z;
                for dy in 0..3 {
                    let iy = by + dy as i32;
                    if iy < 0 || iy >= ny as i32 {
                        continue;
                    }
                    let w_yz = bspline_w_cpu(dy, fy) * wz;
                    let dpos_y = (dy as f32 - fy) * dx;
                    let base_yz = base_z + iy as usize * nx;
                    for dx_i in 0..3 {
                        let ix = bx + dx_i as i32;
                        if ix < 0 || ix >= nx as i32 {
                            continue;
                        }
                        let w = bspline_w_cpu(dx_i, fx) * w_yz;
                        if w <= 0.0 {
                            continue;
                        }
                        let dpos_x = (dx_i as f32 - fx) * dx;
                        let gv = grid_vel[base_yz + ix as usize];
                        v_new[0] += w * gv[0];
                        v_new[1] += w * gv[1];
                        v_new[2] += w * gv[2];
                        let wk = w * apic_k;
                        c[0] += wk * gv[0] * dpos_x;
                        c[1] += wk * gv[0] * dpos_y;
                        c[2] += wk * gv[0] * dpos_z;
                        c[3] += wk * gv[1] * dpos_x;
                        c[4] += wk * gv[1] * dpos_y;
                        c[5] += wk * gv[1] * dpos_z;
                        c[6] += wk * gv[2] * dpos_x;
                        c[7] += wk * gv[2] * dpos_y;
                        c[8] += wk * gv[2] * dpos_z;
                    }
                }
            }
            state.pos_mass[pi] = [
                (pm[0] + dt * v_new[0]).clamp(min_x, max_x),
                (pm[1] + dt * v_new[1]).clamp(min_y, max_y),
                (pm[2] + dt * v_new[2]).clamp(min_z, max_z),
                pm[3],
            ];
            state.vel_vol[pi] = [v_new[0], v_new[1], v_new[2], vv[3]];
            let cb = pi * 9;
            state.c_mat[cb..cb + 9].copy_from_slice(&c);
            match params.material {
                MpmGpuMaterial::Liquid { .. } => {
                    let j_old = state.f_mat[cb];
                    state.f_mat[cb] = (j_old * (1.0 + dt * (c[0] + c[4] + c[8]))).clamp(0.25, 4.0);
                }
                MpmGpuMaterial::NeoHookean { .. } => {
                    let a = [
                        1.0 + dt * c[0],
                        dt * c[1],
                        dt * c[2],
                        dt * c[3],
                        1.0 + dt * c[4],
                        dt * c[5],
                        dt * c[6],
                        dt * c[7],
                        1.0 + dt * c[8],
                    ];
                    let f = [
                        state.f_mat[cb],
                        state.f_mat[cb + 1],
                        state.f_mat[cb + 2],
                        state.f_mat[cb + 3],
                        state.f_mat[cb + 4],
                        state.f_mat[cb + 5],
                        state.f_mat[cb + 6],
                        state.f_mat[cb + 7],
                        state.f_mat[cb + 8],
                    ];
                    for r in 0..3 {
                        for col in 0..3 {
                            state.f_mat[cb + r * 3 + col] = a[r * 3] * f[col]
                                + a[r * 3 + 1] * f[3 + col]
                                + a[r * 3 + 2] * f[6 + col];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_batched_state() -> (MpmBatchParams, MpmBatchState) {
        let params = MpmBatchParams {
            dims: [12, 12, 12],
            batch_size: 2,
            particles_per_env: 8,
            origin: [-0.6, 0.0, -0.6],
            voxel_size: 0.1,
            gravity: [0.0, -9.81, 0.0],
            dt: 0.004,
            substeps: 5,
            boundary_pad: 1,
            damping: 0.05,
            friction: 0.2,
            material: MpmGpuMaterial::Liquid {
                bulk_modulus: 250.0,
                gamma: 3.0,
            },
        };
        let mut pm = Vec::new();
        let mut vv = Vec::new();
        // Env 0: particles moving right (+X); Env 1: particles moving left (-X) to verify batch isolation.
        for env in 0..2 {
            let vx = if env == 0 { 1.2 } else { -1.2 };
            for i in 0..8 {
                let x = -0.1 + (i % 2) as f32 * 0.08;
                let y = 0.55 + ((i / 2) % 2) as f32 * 0.08;
                let z = -0.05 + (i / 4) as f32 * 0.08;
                pm.push([x, y, z, 0.15]);
                vv.push([vx, 0.0, 0.0, 1.5e-4]);
            }
        }
        (params, MpmBatchState::new(pm, vv))
    }

    #[test]
    fn batched_mpm_cpu_and_gpu_parity_and_env_isolation() {
        let (params, mut cpu_state) = sample_batched_state();
        let mut gpu_state = cpu_state.clone();
        step_mpm_batch_cpu(&params, &mut cpu_state);

        // Env 0 particles must move +X and fall -Y; Env 1 must move -X and fall -Y independently.
        assert!(cpu_state.vel_vol[0][0] > 0.5);
        assert!(cpu_state.vel_vol[8][0] < -0.5);
        assert!(cpu_state.vel_vol[0][1] < -0.1);

        if let Some(gpu) = Gpu::new()
            && gpu.step_mpm_batch(&params, &mut gpu_state).is_some()
        {
            for (g, c) in gpu_state.pos_mass.iter().zip(&cpu_state.pos_mass) {
                for k in 0..4 {
                    assert!(
                        (g[k] - c[k]).abs() < 1e-3,
                        "GPU vs CPU MPM pos_mass mismatch: gpu={g:?} cpu={c:?}"
                    );
                }
            }
            for (g, c) in gpu_state.vel_vol.iter().zip(&cpu_state.vel_vol) {
                for k in 0..4 {
                    assert!(
                        (g[k] - c[k]).abs() < 2e-3,
                        "GPU vs CPU MPM vel_vol mismatch: gpu={g:?} cpu={c:?}"
                    );
                }
            }
        }
    }
}
