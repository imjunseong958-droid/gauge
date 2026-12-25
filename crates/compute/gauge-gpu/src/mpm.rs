//! Batched multi-environment 3D MLS-MPM / APIC GPU compute pipeline (`mpm.wgsl`) with fused
//! G2P2G (Wang et al., SIGGRAPH 2020), Morton Z-order spatial sorting, GPU 3×3 Fixed-Corotated
//! Snow SVD plasticity, analytic GPU dynamic solid SDF coupling, and persistent GPU-resident
//! [`GpuMpmSession`] for zero-allocation multi-frame stepping.

use super::*;

pub(crate) const MPM_WGSL: &str = include_str!("mpm.wgsl");

const FIXED_SCALE: f32 = 65536.0;
const INV_FIXED_SCALE: f32 = 1.0 / FIXED_SCALE;
const P_STATE_STRIDE: usize = 19;
const SOLID_IMPULSE_STRIDE: usize = 8;

/// Lazily built 3D batched MLS-MPM compute pipelines (including fused `mpm_g2p2g`).
pub struct Kernels {
    layout: wgpu::BindGroupLayout,
    clear_grid: wgpu::ComputePipeline,
    p2g: wgpu::ComputePipeline,
    grid_update: wgpu::ComputePipeline,
    g2p: wgpu::ComputePipeline,
    g2p2g: wgpu::ComputePipeline,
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
        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // 7 storage buffers total (<= 8 WebGPU/OpenCL limit).
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-mpm-layout"),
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
                storage_ro(6),
                storage_rw(7),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-mpm"),
            source: wgpu::ShaderSource::Wgsl(MPM_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-mpm-pl"),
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
            g2p2g: make("mpm_g2p2g"),
        }
    }
}

/// GPU uniform block matching `struct MpmUniforms` in `mpm.wgsl` (112 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MpmUniforms {
    dims: [u32; 4],
    counts: [u32; 4],
    origin_dx: [f32; 4],
    gravity_dt: [f32; 4],
    mat_params: [f32; 4],
    snow_params: [f32; 4],
    extra: [u32; 4],
}

/// Analytic moving solid SDF boundary evaluated on GPU MPM grid nodes (`struct GpuSolidSdf`, 80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSolidSdf {
    /// `[x, y, z, kind]` (`0.0` = Sphere, `1.0` = Box, `2.0` = Capsule).
    pub pos_kind: [f32; 4],
    /// Unit quaternion `[x, y, z, w]` rotating local body space -> world space.
    pub rot_quat: [f32; 4],
    /// `[rx/hx, len/hy, hz, friction]`.
    pub extents_fric: [f32; 4],
    /// `[vx, vy, vz, margin]`.
    pub vel_margin: [f32; 4],
    /// `[env_id, 0, 0, 0]` (`u32::MAX` applies to every batched environment).
    pub env_meta: [u32; 4],
}

impl GpuSolidSdf {
    pub fn sphere(pos: [f32; 3], radius: f32, vel: [f32; 3], friction: f32, margin: f32) -> Self {
        Self {
            pos_kind: [pos[0], pos[1], pos[2], 0.0],
            rot_quat: [0.0, 0.0, 0.0, 1.0],
            extents_fric: [radius, 0.0, 0.0, friction],
            vel_margin: [vel[0], vel[1], vel[2], margin],
            env_meta: [u32::MAX, 0, 0, 0],
        }
    }

    pub fn box_solid(
        pos: [f32; 3],
        rot_quat: [f32; 4],
        half_extents: [f32; 3],
        vel: [f32; 3],
        friction: f32,
        margin: f32,
    ) -> Self {
        Self {
            pos_kind: [pos[0], pos[1], pos[2], 1.0],
            rot_quat,
            extents_fric: [half_extents[0], half_extents[1], half_extents[2], friction],
            vel_margin: [vel[0], vel[1], vel[2], margin],
            env_meta: [u32::MAX, 0, 0, 0],
        }
    }

    pub fn cup(
        pos: [f32; 3],
        rot_quat: [f32; 4],
        dims: [f32; 4],
        vel: [f32; 3],
        friction: f32,
        margin: f32,
    ) -> Self {
        Self {
            pos_kind: [pos[0], pos[1], pos[2], 3.0],
            rot_quat,
            extents_fric: [dims[0], dims[1], dims[2], friction],
            vel_margin: [vel[0], vel[1], vel[2], margin],
            env_meta: [u32::MAX, dims[3].to_bits(), 0, 0],
        }
    }

    /// Scope this solid boundary to a single environment index inside a batched MPM dispatch.
    pub fn with_env(mut self, env_id: u32) -> Self {
        self.env_meta[0] = env_id;
        self
    }
}

/// Decoded Newton 3rd-law reaction impulse accumulated on the GPU for one [`GpuSolidSdf`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuSolidReaction {
    pub linear_impulse: [f32; 3],
    pub angular_impulse: [f32; 3],
    pub added_mass: f32,
    pub contact_samples: u32,
}

/// Constitutive model selected for GPU MLS-MPM dispatch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MpmGpuMaterial {
    /// Weakly compressible Tait-EOS Newtonian liquid (`bulk_modulus`, `gamma`, `viscosity`).
    Liquid {
        bulk_modulus: f32,
        gamma: f32,
        viscosity: f32,
    },
    /// Compressible Neo-Hookean hyperelastic solid (`mu`, `lambda`).
    NeoHookean { mu: f32, lambda: f32 },
    /// Fixed-corotated elasto-plastic Snow (Stomakhin et al. 2013) with GPU 3×3 SVD return mapping.
    Snow {
        mu: f32,
        lambda: f32,
        critical_compression: f32,
        critical_stretch: f32,
        hardening: f32,
    },
    /// Drucker–Prager granular Sand (Klar et al. 2016) with GPU Hencky log-strain cone projection.
    Sand {
        mu: f32,
        lambda: f32,
        friction_angle_deg: f32,
        cohesion: f32,
    },
    /// Von Mises (J2) elasto-plastic Metal with GPU Hencky deviatoric return mapping.
    Metal {
        mu: f32,
        lambda: f32,
        yield_stress: f32,
        hardening: f32,
    },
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
    /// Plastic / volume ratio $J_p$ per particle (1.0 initially; tracks hardening for Snow).
    pub jp: Vec<f32>,
}

impl MpmBatchState {
    /// Allocate identity-F, zero-C, unit-Jp particle buffers for `total_particles`.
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
            jp: vec![1.0f32; n],
        }
    }

    fn pack_p_state(&self) -> Vec<f32> {
        let n = self.pos_mass.len();
        let mut out = vec![0.0f32; n * P_STATE_STRIDE];
        for i in 0..n {
            let dst = i * P_STATE_STRIDE;
            let mbase = i * 9;
            if mbase + 9 <= self.c_mat.len() {
                out[dst..dst + 9].copy_from_slice(&self.c_mat[mbase..mbase + 9]);
            }
            if mbase + 9 <= self.f_mat.len() {
                out[dst + 9..dst + 18].copy_from_slice(&self.f_mat[mbase..mbase + 9]);
            } else {
                out[dst + 9] = 1.0;
                out[dst + 13] = 1.0;
                out[dst + 17] = 1.0;
            }
            out[dst + 18] = self.jp.get(i).copied().unwrap_or(1.0);
        }
        out
    }

    fn unpack_p_state(&mut self, packed: &[f32]) {
        let n = self.pos_mass.len();
        self.c_mat.resize(n * 9, 0.0);
        self.f_mat.resize(n * 9, 0.0);
        self.jp.resize(n, 1.0);
        for i in 0..n {
            let src = i * P_STATE_STRIDE;
            let mbase = i * 9;
            self.c_mat[mbase..mbase + 9].copy_from_slice(&packed[src..src + 9]);
            self.f_mat[mbase..mbase + 9].copy_from_slice(&packed[src + 9..src + 18]);
            self.jp[i] = packed[src + 18];
        }
    }
}

#[inline]
fn expand_bits_10(v: u32) -> u32 {
    let mut x = v & 0x3FF;
    x = (x | (x << 16)) & 0x0300_00FF;
    x = (x | (x << 8)) & 0x0300_F00F;
    x = (x | (x << 4)) & 0x030C_30C3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

/// 30-bit 3D Morton Z-order code for grid coordinates `(ix, iy, iz) in [0, 1023]^3`.
#[inline]
pub fn morton_3d(ix: u32, iy: u32, iz: u32) -> u32 {
    expand_bits_10(ix) | (expand_bits_10(iy) << 1) | (expand_bits_10(iz) << 2)
}

/// Spatially reorder particles within each environment along the 3D Morton Z-curve so GPU
/// workgroups coalesce $3^3$ P2G/G2P memory accesses and minimize L2 atomic contention.
/// Returns the applied permutation (`new_index -> old_index`) so callers can invert if needed.
pub fn sort_mpm_particles_morton(
    state: &mut MpmBatchState,
    origin: [f32; 3],
    voxel_size: f32,
    particles_per_env: usize,
) -> Vec<usize> {
    let n = state.pos_mass.len();
    if n <= 1 || voxel_size <= 0.0 {
        return (0..n).collect();
    }
    let inv_dx = 1.0 / voxel_size;
    let p_per_env = particles_per_env.max(1);
    let mut perm: Vec<usize> = (0..n).collect();

    // Sort within each environment slice so environment isolation is strictly preserved.
    let mut start = 0;
    while start < n {
        let end = (start + p_per_env).min(n);
        perm[start..end].sort_unstable_by_key(|&idx| {
            let p = state.pos_mass[idx];
            let ix = ((p[0] - origin[0]) * inv_dx).clamp(0.0, 1023.0) as u32;
            let iy = ((p[1] - origin[1]) * inv_dx).clamp(0.0, 1023.0) as u32;
            let iz = ((p[2] - origin[2]) * inv_dx).clamp(0.0, 1023.0) as u32;
            morton_3d(ix, iy, iz)
        });
        start = end;
    }

    let mut pos_mass = Vec::with_capacity(n);
    let mut vel_vol = Vec::with_capacity(n);
    let mut c_mat = Vec::with_capacity(n * 9);
    let mut f_mat = Vec::with_capacity(n * 9);
    let mut jp = Vec::with_capacity(n);
    for &old in &perm {
        pos_mass.push(state.pos_mass[old]);
        vel_vol.push(state.vel_vol[old]);
        c_mat.extend_from_slice(&state.c_mat[old * 9..old * 9 + 9]);
        f_mat.extend_from_slice(&state.f_mat[old * 9..old * 9 + 9]);
        jp.push(state.jp.get(old).copied().unwrap_or(1.0));
    }
    state.pos_mass = pos_mass;
    state.vel_vol = vel_vol;
    state.c_mat = c_mat;
    state.f_mat = f_mat;
    state.jp = jp;
    perm
}

#[inline]
fn safe_boundary_pad(dims: [u32; 3], requested: u32) -> u32 {
    let min_dim = dims[0].min(dims[1]).min(dims[2]);
    let max_pad = min_dim.saturating_sub(1) / 3;
    requested.min(max_pad)
}

fn build_uniforms(params: &MpmBatchParams, total_particles: u32, solid_count: u32) -> MpmUniforms {
    let [nx, ny, nz] = params.dims;
    let pad = safe_boundary_pad(params.dims, params.boundary_pad);
    let (mat_kind, p0, p1, snow_params) = match params.material {
        MpmGpuMaterial::Liquid {
            bulk_modulus,
            gamma,
            viscosity,
        } => (
            0u32,
            bulk_modulus,
            gamma,
            [0.975, 1.0075, 10.0, viscosity.max(0.0)],
        ),
        MpmGpuMaterial::NeoHookean { mu, lambda } => (1u32, mu, lambda, [0.975, 1.0075, 10.0, 0.0]),
        MpmGpuMaterial::Snow {
            mu,
            lambda,
            critical_compression,
            critical_stretch,
            hardening,
        } => (
            2u32,
            mu,
            lambda,
            [
                (1.0 - critical_compression).clamp(0.5, 0.999),
                (1.0 + critical_stretch).clamp(1.001, 1.5),
                hardening.max(0.0),
                0.0,
            ],
        ),
        MpmGpuMaterial::Sand {
            mu,
            lambda,
            friction_angle_deg,
            cohesion,
        } => {
            let sin_phi = friction_angle_deg.clamp(5.0, 60.0).to_radians().sin();
            let alpha = (2.0_f32 / 3.0).sqrt() * (2.0 * sin_phi / (3.0 - sin_phi));
            (3u32, mu, lambda, [alpha, cohesion.max(0.0), 0.0, 0.0])
        }
        MpmGpuMaterial::Metal {
            mu,
            lambda,
            yield_stress,
            hardening,
        } => (
            4u32,
            mu,
            lambda,
            [yield_stress.max(1.0), hardening.max(0.0), 0.0, 0.0],
        ),
    };
    MpmUniforms {
        dims: [nx, ny, nz, params.batch_size],
        counts: [
            params.particles_per_env.max(1),
            total_particles,
            pad,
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
        snow_params,
        extra: [solid_count, 0, 0, 0],
    }
}

/// Persistent GPU-resident MLS-MPM simulation session eliminating per-frame buffer allocations
/// and host↔device PCIe copies across multi-frame animations and RL rollouts.
pub struct GpuMpmSession {
    params: MpmBatchParams,
    total_particles: u32,
    total_cells: u32,
    max_solids: usize,
    u_buf: wgpu::Buffer,
    pm_buf: wgpu::Buffer,
    vv_buf: wgpu::Buffer,
    state_buf: wgpu::Buffer,
    solids_buf: wgpu::Buffer,
    solid_impulses_buf: wgpu::Buffer,
    _grid_fixed_buf: wgpu::Buffer,
    _grid_vel_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,
    staging_pm: wgpu::Buffer,
    staging_vv: wgpu::Buffer,
    staging_state: wgpu::Buffer,
    staging_impulses: wgpu::Buffer,
}

impl GpuMpmSession {
    /// Current particle count resident on the GPU.
    pub fn particle_count(&self) -> u32 {
        self.total_particles
    }

    /// Step the GPU-resident MPM particles by `substeps` iterations of `dt` using the fused
    /// **G2P2G** schedule (`clear -> p2g -> [grid_update -> clear -> g2p2g]^(S-1) -> grid_update -> g2p`),
    /// with zero buffer allocations and zero host particle transfers.
    pub fn step(
        &mut self,
        gpu: &Gpu,
        substeps: u32,
        dt: f32,
        solids: &[GpuSolidSdf],
    ) -> Option<()> {
        if self.total_particles == 0 || substeps == 0 {
            return Some(());
        }
        let kernels = gpu.mpm_kernels()?;
        self.params.dt = dt;
        self.params.substeps = substeps;
        let solid_n = solids.len().min(self.max_solids);
        if solid_n > 0 {
            gpu.queue.write_buffer(
                &self.solids_buf,
                0,
                bytemuck::cast_slice(&solids[..solid_n]),
            );
            let zeros = vec![0u32; solid_n * SOLID_IMPULSE_STRIDE];
            gpu.queue
                .write_buffer(&self.solid_impulses_buf, 0, bytemuck::cast_slice(&zeros));
        }
        let uniforms = build_uniforms(&self.params, self.total_particles, solid_n as u32);
        gpu.queue
            .write_buffer(&self.u_buf, 0, bytemuck::bytes_of(&uniforms));

        let wg_cells = self.total_cells.div_ceil(64);
        let wg_parts = self.total_particles.div_ceil(64);

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gauge-mpm-session-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-mpm-session-g2p2g"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bg, &[]);
            // Initial P2G scatter.
            pass.set_pipeline(&kernels.clear_grid);
            pass.dispatch_workgroups(wg_cells, 1, 1);
            pass.set_pipeline(&kernels.p2g);
            pass.dispatch_workgroups(wg_parts, 1, 1);
            // Fused interior substeps: GridUpdate -> Clear -> G2P2G.
            for _ in 1..substeps {
                pass.set_pipeline(&kernels.grid_update);
                pass.dispatch_workgroups(wg_cells, 1, 1);
                pass.set_pipeline(&kernels.clear_grid);
                pass.dispatch_workgroups(wg_cells, 1, 1);
                pass.set_pipeline(&kernels.g2p2g);
                pass.dispatch_workgroups(wg_parts, 1, 1);
            }
            // Final GridUpdate -> G2P to commit `vel_vol` and packed `C`.
            pass.set_pipeline(&kernels.grid_update);
            pass.dispatch_workgroups(wg_cells, 1, 1);
            pass.set_pipeline(&kernels.g2p);
            pass.dispatch_workgroups(wg_parts, 1, 1);
        }
        gpu.queue.submit([enc.finish()]);
        Some(())
    }

    /// Download Newton 3rd-law reaction impulses accumulated on the GPU for `count` solids during
    /// the last [`Self::step`] call.
    pub fn download_solid_reactions(
        &self,
        gpu: &Gpu,
        count: usize,
    ) -> Option<Vec<GpuSolidReaction>> {
        let solid_n = count.min(self.max_solids);
        if solid_n == 0 {
            return Some(Vec::new());
        }
        let words = solid_n * SOLID_IMPULSE_STRIDE;
        let bytes = (words as u64) * 4;
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gauge-mpm-impulses-dl"),
            });
        enc.copy_buffer_to_buffer(
            &self.solid_impulses_buf,
            0,
            &self.staging_impulses,
            0,
            Some(bytes),
        );
        gpu.queue.submit([enc.finish()]);
        let mut raw = vec![0u32; words];
        gpu.read_staging(&self.staging_impulses, bytemuck::cast_slice_mut(&mut raw))?;
        let mut out = Vec::with_capacity(solid_n);
        for si in 0..solid_n {
            let b = si * SOLID_IMPULSE_STRIDE;
            out.push(GpuSolidReaction {
                linear_impulse: [
                    decode_fixed_cpu(raw[b]),
                    decode_fixed_cpu(raw[b + 1]),
                    decode_fixed_cpu(raw[b + 2]),
                ],
                angular_impulse: [
                    decode_fixed_cpu(raw[b + 3]),
                    decode_fixed_cpu(raw[b + 4]),
                    decode_fixed_cpu(raw[b + 5]),
                ],
                added_mass: decode_fixed_cpu(raw[b + 6]),
                contact_samples: raw[b + 7],
            });
        }
        Some(out)
    }

    /// Download GPU-resident particle state back to host memory (called only when rendering or
    /// exporting keyframes).
    pub fn download(&self, gpu: &Gpu, state: &mut MpmBatchState) -> Option<()> {
        let n = self.total_particles as usize;
        if n == 0 {
            return Some(());
        }
        state.pos_mass.resize(n, [0.0; 4]);
        state.vel_vol.resize(n, [0.0; 4]);

        let pm_bytes = (n * 16) as u64;
        let vv_bytes = (n * 16) as u64;
        let state_bytes = (n * P_STATE_STRIDE * 4) as u64;

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gauge-mpm-session-dl"),
            });
        enc.copy_buffer_to_buffer(&self.pm_buf, 0, &self.staging_pm, 0, Some(pm_bytes));
        enc.copy_buffer_to_buffer(&self.vv_buf, 0, &self.staging_vv, 0, Some(vv_bytes));
        enc.copy_buffer_to_buffer(
            &self.state_buf,
            0,
            &self.staging_state,
            0,
            Some(state_bytes),
        );
        gpu.queue.submit([enc.finish()]);

        gpu.read_staging(
            &self.staging_pm,
            bytemuck::cast_slice_mut(&mut state.pos_mass),
        )?;
        gpu.read_staging(
            &self.staging_vv,
            bytemuck::cast_slice_mut(&mut state.vel_vol),
        )?;
        let mut packed = vec![0.0f32; n * P_STATE_STRIDE];
        gpu.read_staging(&self.staging_state, bytemuck::cast_slice_mut(&mut packed))?;
        state.unpack_p_state(&packed);
        Some(())
    }
}

impl Gpu {
    fn mpm_kernels(&self) -> Option<&Kernels> {
        self.mpm
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(k) => Some(k),
                Err(error) => {
                    eprintln!("gauge-gpu: 3D MPM compute stays on CPU: {error}");
                    None
                }
            })
            .as_ref()
    }

    /// Create a persistent GPU-resident [`GpuMpmSession`] keeping all particle & grid buffers on
    /// VRAM across frames.
    pub fn create_mpm_session(
        &self,
        params: MpmBatchParams,
        state: &MpmBatchState,
        max_solids: usize,
    ) -> Option<GpuMpmSession> {
        if self.failed.load(Ordering::Relaxed)
            || !params.voxel_size.is_finite()
            || params.voxel_size <= 0.0
        {
            return None;
        }
        let kernels = self.mpm_kernels()?;
        let total_particles = u32::try_from(state.pos_mass.len()).ok()?;
        if total_particles == 0
            || params.batch_size == 0
            || state.vel_vol.len() != state.pos_mass.len()
        {
            return None;
        }
        let [nx, ny, nz] = params.dims;
        if nx < 3 || ny < 3 || nz < 3 {
            return None;
        }
        let total_cells = nx
            .checked_mul(ny)?
            .checked_mul(nz)?
            .checked_mul(params.batch_size)?;
        let cap_solids = max_solids.max(1);
        let n_u64 = u64::from(total_particles);
        let state_bytes = n_u64.checked_mul((P_STATE_STRIDE * 4) as u64)?;
        let grid_bytes = u64::from(total_cells).checked_mul(16)?;
        let imp_bytes = (cap_solids as u64).checked_mul((SOLID_IMPULSE_STRIDE * 4) as u64)?;
        let limits = self.device.limits();
        let max_buf = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if state_bytes > max_buf || grid_bytes > max_buf || imp_bytes > max_buf {
            return None;
        }

        let uniforms = build_uniforms(&params, total_particles, 0);
        let packed_state = state.pack_p_state();
        let dummy_solids: Vec<GpuSolidSdf> = vec![bytemuck::Zeroable::zeroed(); cap_solids];
        let zero_impulses = vec![0u32; cap_solids * SOLID_IMPULSE_STRIDE];

        let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

        let rw_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-mpm-uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let pm_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-mpm-pos-mass"),
                contents: bytemuck::cast_slice(&state.pos_mass),
                usage: rw_usage,
            });
        let vv_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-mpm-vel-vol"),
                contents: bytemuck::cast_slice(&state.vel_vol),
                usage: rw_usage,
            });
        let state_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-mpm-p-state"),
                contents: bytemuck::cast_slice(&packed_state),
                usage: rw_usage,
            });
        let solids_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-mpm-solids"),
                contents: bytemuck::cast_slice(&dummy_solids),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let solid_impulses_buf =
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-mpm-solid-impulses"),
                    contents: bytemuck::cast_slice(&zero_impulses),
                    usage: rw_usage,
                });
        let grid_fixed_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-mpm-grid-fixed"),
            size: grid_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grid_vel_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gauge-mpm-grid-vel"),
            size: grid_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-mpm-bg"),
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
                    resource: state_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: grid_fixed_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: grid_vel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: solids_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: solid_impulses_buf.as_entire_binding(),
                },
            ],
        });

        let staging_pm = self.staging_read_buffer("gauge-mpm-read-pm", n_u64 * 16);
        let staging_vv = self.staging_read_buffer("gauge-mpm-read-vv", n_u64 * 16);
        let staging_state = self.staging_read_buffer("gauge-mpm-read-state", state_bytes);
        let staging_impulses = self.staging_read_buffer("gauge-mpm-read-impulses", imp_bytes);

        let val_err = now(val_scope.pop());
        let oom_err = now(oom_scope.pop());
        if val_err.is_some() || oom_err.is_some() || self.failed.load(Ordering::Relaxed) {
            return None;
        }

        Some(GpuMpmSession {
            params,
            total_particles,
            total_cells,
            max_solids: cap_solids,
            u_buf,
            pm_buf,
            vv_buf,
            state_buf,
            solids_buf,
            solid_impulses_buf,
            _grid_fixed_buf: grid_fixed_buf,
            _grid_vel_buf: grid_vel_buf,
            bg,
            staging_pm,
            staging_vv,
            staging_state,
            staging_impulses,
        })
    }

    /// Advance a batched multi-environment 3D MLS-MPM state on the GPU using the fused G2P2G
    /// schedule in a single command submission, returning `None` if GPU MPM pipelines are
    /// unavailable (caller falls back to [`step_mpm_batch_cpu`]).
    pub fn step_mpm_batch(&self, params: &MpmBatchParams, state: &mut MpmBatchState) -> Option<()> {
        if state.pos_mass.is_empty() || params.batch_size == 0 || params.substeps == 0 {
            return Some(());
        }
        let mut session = self.create_mpm_session(*params, state, 1)?;
        session.step(self, params.substeps, params.dt, &[])?;
        session.download(self, state)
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
        let ok = {
            let mapped = slice.get_mapped_range().ok();
            match mapped {
                Some(data) if data.len() >= dst.len() => {
                    dst.copy_from_slice(&data[..dst.len()]);
                    true
                }
                _ => false,
            }
        };
        buf.unmap();
        ok.then_some(())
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

fn m3_mul_cpu(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    std::array::from_fn(|k| {
        let (r, c) = (k / 3, k % 3);
        a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
    })
}

fn m3_mul_t_cpu(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    std::array::from_fn(|k| {
        let (r, c) = (k / 3, k % 3);
        a[r * 3] * b[c * 3] + a[r * 3 + 1] * b[c * 3 + 1] + a[r * 3 + 2] * b[c * 3 + 2]
    })
}

fn m3_det_cpu(f: &[f32; 9]) -> f32 {
    f[0] * (f[4] * f[8] - f[5] * f[7]) - f[1] * (f[3] * f[8] - f[5] * f[6])
        + f[2] * (f[3] * f[7] - f[4] * f[6])
}

fn svd3_jacobi_cpu(f: &[f32; 9]) -> ([f32; 9], [f32; 3], [f32; 9]) {
    let mut s = [
        [
            f[0] * f[0] + f[3] * f[3] + f[6] * f[6],
            f[0] * f[1] + f[3] * f[4] + f[6] * f[7],
            f[0] * f[2] + f[3] * f[5] + f[6] * f[8],
        ],
        [
            0.0,
            f[1] * f[1] + f[4] * f[4] + f[7] * f[7],
            f[1] * f[2] + f[4] * f[5] + f[7] * f[8],
        ],
        [0.0, 0.0, f[2] * f[2] + f[5] * f[5] + f[8] * f[8]],
    ];
    s[1][0] = s[0][1];
    s[2][0] = s[0][2];
    s[2][1] = s[1][2];

    let mut v = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    for _ in 0..5 {
        for (p, q, k) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
            let spq = s[p][q];
            if spq.abs() <= 1e-7 {
                continue;
            }
            let tau = (s[q][q] - s[p][p]) / (2.0 * spq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let sn = t * c;
            s[p][p] -= t * spq;
            s[q][q] += t * spq;
            s[p][q] = 0.0;
            s[q][p] = 0.0;
            let (spk, sqk) = (c * s[p][k] - sn * s[q][k], sn * s[p][k] + c * s[q][k]);
            s[p][k] = spk;
            s[k][p] = spk;
            s[q][k] = sqk;
            s[k][q] = sqk;
            for r in 0..3 {
                let (a, b) = (v[r * 3 + p], v[r * 3 + q]);
                v[r * 3 + p] = c * a - sn * b;
                v[r * 3 + q] = sn * a + c * b;
            }
        }
    }
    if m3_det_cpu(&v) < 0.0 {
        v[2] = -v[2];
        v[5] = -v[5];
        v[8] = -v[8];
    }
    let b = m3_mul_cpu(f, &v);
    let col = |j: usize| [b[j], b[3 + j], b[6 + j]];
    let c0 = col(0);
    let c1 = col(1);
    let c2 = col(2);
    let norm = |a: [f32; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let sig0 = norm(c0);
    let sig1 = norm(c1);
    let mut sig2 = norm(c2);
    let u0 = if sig0 > 1e-6 {
        [c0[0] / sig0, c0[1] / sig0, c0[2] / sig0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let mut u1 = if sig1 > 1e-6 {
        [c1[0] / sig1, c1[1] / sig1, c1[2] / sig1]
    } else {
        [0.0, 1.0, 0.0]
    };
    let d10 = dot(u1, u0);
    u1 = [
        u1[0] - d10 * u0[0],
        u1[1] - d10 * u0[1],
        u1[2] - d10 * u0[2],
    ];
    let u1l = norm(u1);
    if u1l > 1e-6 {
        u1 = [u1[0] / u1l, u1[1] / u1l, u1[2] / u1l];
    } else {
        let axis = if u0[0].abs() > 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let cr = cross(u0, axis);
        let cl = norm(cr).max(1e-6);
        u1 = [cr[0] / cl, cr[1] / cl, cr[2] / cl];
    }
    let u2 = cross(u0, u1);
    if dot(u2, c2) < 0.0 {
        sig2 = -sig2;
    }
    let u = [
        u0[0], u1[0], u2[0], u0[1], u1[1], u2[1], u0[2], u1[2], u2[2],
    ];
    (u, [sig0, sig1, sig2], v)
}

/// Exact CPU reference matching `mpm.wgsl` (including commutative fixed-point P2G accumulation
/// and Snow 3×3 Givens-Jacobi SVD elasto-plasticity) used for headless fallback and GPU parity.
pub fn step_mpm_batch_cpu(params: &MpmBatchParams, state: &mut MpmBatchState) {
    let nx = params.dims[0] as usize;
    let ny = params.dims[1] as usize;
    let nz = params.dims[2] as usize;
    let batch = params.batch_size as usize;
    let total_particles = state.pos_mass.len();
    if total_particles == 0 || batch == 0 || params.substeps == 0 {
        return;
    }
    if state.jp.len() != total_particles {
        state.jp.resize(total_particles, 1.0);
    }
    let cells_per_env = nx * ny * nz;
    let total_cells = cells_per_env * batch;
    let p_per_env = (params.particles_per_env as usize).max(1);
    let dx = params.voxel_size;
    let inv_dx = 1.0 / dx;
    let dt = params.dt;
    let stride_z = nx * ny;
    let pad = safe_boundary_pad(params.dims, params.boundary_pad) as usize;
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
                    viscosity,
                } => {
                    let j_val = state.f_mat[cb].clamp(0.25, 4.0);
                    let pressure = (bulk_modulus * ((1.0 / j_val).powf(gamma) - 1.0)).max(0.0);
                    let p_diag = -pressure * j_val;
                    let visc = viscosity.max(0.0);
                    let c = &state.c_mat[cb..cb + 9];
                    s[0] = scale * (p_diag + 2.0 * visc * c[0]);
                    s[4] = scale * (p_diag + 2.0 * visc * c[4]);
                    s[8] = scale * (p_diag + 2.0 * visc * c[8]);
                    let s01 = scale * (visc * (c[1] + c[3]));
                    let s02 = scale * (visc * (c[2] + c[6]));
                    let s12 = scale * (visc * (c[5] + c[7]));
                    s[1] = s01;
                    s[3] = s01;
                    s[2] = s02;
                    s[6] = s02;
                    s[5] = s12;
                    s[7] = s12;
                }
                MpmGpuMaterial::NeoHookean { mu, lambda } => {
                    let f: [f32; 9] = state.f_mat[cb..cb + 9].try_into().unwrap();
                    let j_safe = m3_det_cpu(&f).max(0.2);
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
                MpmGpuMaterial::Snow {
                    mu,
                    lambda,
                    hardening,
                    ..
                } => {
                    let f: [f32; 9] = state.f_mat[cb..cb + 9].try_into().unwrap();
                    let (u_m, _, v_m) = svd3_jacobi_cpu(&f);
                    let r_m = m3_mul_t_cpu(&u_m, &v_m);
                    let j = m3_det_cpu(&f).max(0.1);
                    let harden = (hardening * (1.0 - state.jp[pi])).clamp(-6.0, 6.0).exp();
                    let (mu_h, lam_h) = (mu * harden, lambda * harden);
                    let f_minus_r: [f32; 9] = std::array::from_fn(|k| f[k] - r_m[k]);
                    let corot = m3_mul_t_cpu(&f_minus_r, &f);
                    let p_vol = lam_h * j * (j - 1.0);
                    for k in 0..9 {
                        s[k] = scale * (2.0 * mu_h * corot[k]);
                    }
                    s[0] += scale * p_vol;
                    s[4] += scale * p_vol;
                    s[8] += scale * p_vol;
                }
                MpmGpuMaterial::Sand { mu, lambda, .. }
                | MpmGpuMaterial::Metal { mu, lambda, .. } => {
                    let f: [f32; 9] = state.f_mat[cb..cb + 9].try_into().unwrap();
                    let (u_m, sig, _) = svd3_jacobi_cpu(&f);
                    let e = sig.map(|sv| sv.max(1e-4).ln());
                    let tr = e[0] + e[1] + e[2];
                    let d = e.map(|ek| scale * (2.0 * mu * ek + lambda * tr));
                    let ud: [f32; 9] = std::array::from_fn(|k| u_m[k] * d[k % 3]);
                    s = m3_mul_t_cpu(&ud, &u_m);
                }
            }
            let q: [f32; 9] = std::array::from_fn(|k| s[k] + mass * state.c_mat[cb + k]);
            let g = [0, 1, 2].map(|a| (pm[a] - params.origin[a]) * inv_dx);
            let b = g.map(|v| (v - 0.5).floor() as i32);
            let [fx, fy, fz] = [0, 1, 2].map(|a| g[a] - b[a] as f32);
            let [bx, by, bz] = b;
            let mv = [mass * vv[0], mass * vv[1], mass * vv[2]];

            for dz in 0..3 {
                let iz = bz + dz as i32;
                if iz < 0 || iz >= nz as i32 {
                    continue;
                }
                let (wz, dpos_z) = (bspline_w_cpu(dz, fz), (dz as f32 - fz) * dx);
                let base_z = env_cell_base + iz as usize * stride_z;
                for dy in 0..3 {
                    let iy = by + dy as i32;
                    if iy < 0 || iy >= ny as i32 {
                        continue;
                    }
                    let (w_yz, dpos_y) = (bspline_w_cpu(dy, fy) * wz, (dy as f32 - fy) * dx);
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
                        let vals = [
                            w * mass,
                            w * (mv[0] + q[0] * dpos_x + q[1] * dpos_y + q[2] * dpos_z),
                            w * (mv[1] + q[3] * dpos_x + q[4] * dpos_y + q[5] * dpos_z),
                            w * (mv[2] + q[6] * dpos_x + q[7] * dpos_y + q[8] * dpos_z),
                        ];
                        for (off, val) in vals.into_iter().enumerate() {
                            grid_fixed[gbase + off] =
                                grid_fixed[gbase + off].wrapping_add(encode_fixed_cpu(val));
                        }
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
                    let j_new =
                        (state.f_mat[cb] * (1.0 + dt * (c[0] + c[4] + c[8]))).clamp(0.25, 4.0);
                    state.f_mat[cb] = j_new;
                    state.jp[pi] = j_new;
                }
                _ => {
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
                    let f_old: [f32; 9] = state.f_mat[cb..cb + 9].try_into().unwrap();
                    let mut f_new = m3_mul_cpu(&a, &f_old);
                    let recon = |u_m: &[f32; 9], sc: [f32; 3], v_m: &[f32; 9]| {
                        let us: [f32; 9] = std::array::from_fn(|k| u_m[k] * sc[k % 3]);
                        m3_mul_t_cpu(&us, v_m)
                    };
                    match params.material {
                        MpmGpuMaterial::NeoHookean { .. } => {
                            let det_f = m3_det_cpu(&f_new);
                            let max_f = f_new.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                            if det_f < 0.25 || det_f > 4.0 || max_f > 4.0 {
                                let (u_m, sig, v_m) = svd3_jacobi_cpu(&f_new);
                                f_new = recon(&u_m, sig.map(|v| v.clamp(0.25, 4.0)), &v_m);
                            }
                        }
                        MpmGpuMaterial::Snow {
                            critical_compression,
                            critical_stretch,
                            ..
                        } => {
                            let (u_m, sig, v_m) = svd3_jacobi_cpu(&f_new);
                            let (lo, hi) = (
                                (1.0 - critical_compression).clamp(0.5, 0.999),
                                (1.0 + critical_stretch).clamp(1.001, 1.5),
                            );
                            let sc = sig.map(|v| v.clamp(lo, hi));
                            state.jp[pi] = (state.jp[pi]
                                * ((sig[0] * sig[1] * sig[2]) / (sc[0] * sc[1] * sc[2]).max(1e-4)))
                            .clamp(0.1, 20.0);
                            f_new = recon(&u_m, sc, &v_m);
                        }
                        MpmGpuMaterial::Sand {
                            mu,
                            lambda,
                            friction_angle_deg,
                            cohesion,
                        } => {
                            let (u_m, sig, v_m) = svd3_jacobi_cpu(&f_new);
                            let e = sig.map(|v| v.clamp(1e-4, 1e2).ln());
                            let tr = e[0] + e[1] + e[2];
                            let bulk3 = (3.0 * lambda + 2.0 * mu).max(1e-6);
                            let e_coh = cohesion.max(0.0) / bulk3;
                            let tr_eff = tr - e_coh;
                            let eh = e.map(|v| v - tr / 3.0);
                            let eh_n = (eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]).sqrt();
                            let sp = friction_angle_deg.clamp(5.0, 60.0).to_radians().sin();
                            let alpha = (2.0_f32 / 3.0).sqrt() * (2.0 * sp / (3.0 - sp));
                            let ep = if tr_eff > 0.0 || eh_n <= 1e-6 {
                                [e_coh / 3.0; 3]
                            } else {
                                let dg = eh_n + (bulk3 / (2.0 * mu).max(1e-6)) * alpha * tr_eff;
                                if dg > 0.0 {
                                    eh.map(|v| tr / 3.0 + v * (1.0 - dg / eh_n))
                                } else {
                                    e
                                }
                            };
                            f_new = recon(&u_m, ep.map(|v| v.clamp(-3.0, 2.0).exp()), &v_m);
                        }
                        MpmGpuMaterial::Metal {
                            mu,
                            yield_stress,
                            hardening,
                            ..
                        } => {
                            let (u_m, sig, v_m) = svd3_jacobi_cpu(&f_new);
                            let e = sig.map(|v| v.clamp(1e-4, 1e2).ln());
                            let tr = e[0] + e[1] + e[2];
                            let eh = e.map(|v| v - tr / 3.0);
                            let eh_n = (eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]).sqrt();
                            let hard = hardening.max(0.0);
                            let sy = yield_stress.max(1.0) + hard * (state.jp[pi] - 1.0).max(0.0);
                            let s23 = (2.0_f32 / 3.0).sqrt();
                            let fy = 2.0 * mu * eh_n - s23 * sy;
                            let ep = if fy > 0.0 && eh_n > 1e-6 {
                                let dg = fy / (2.0 * mu + (2.0 / 3.0) * hard).max(1e-6);
                                state.jp[pi] = (state.jp[pi] + s23 * dg).clamp(1.0, 20.0);
                                eh.map(|v| tr / 3.0 + v * (1.0 - dg / eh_n).max(0.0))
                            } else {
                                e
                            };
                            f_new = recon(&u_m, ep.map(|v| v.clamp(-3.0, 2.0).exp()), &v_m);
                        }
                        MpmGpuMaterial::Liquid { .. } => {}
                    }
                    state.f_mat[cb..cb + 9].copy_from_slice(&f_new);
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
                viscosity: 0.02,
            },
        };
        let mut pm = Vec::new();
        let mut vv = Vec::new();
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

    #[test]
    fn snow_svd_and_morton_sort_preserve_invariants_and_session_parity() {
        let (mut params, mut state) = sample_batched_state();
        params.material = MpmGpuMaterial::Snow {
            mu: 400.0,
            lambda: 300.0,
            critical_compression: 0.025,
            critical_stretch: 0.0075,
            hardening: 10.0,
        };
        let perm = sort_mpm_particles_morton(
            &mut state,
            params.origin,
            params.voxel_size,
            params.particles_per_env as usize,
        );
        assert_eq!(perm.len(), 16);
        let mut cpu_state = state.clone();
        step_mpm_batch_cpu(&params, &mut cpu_state);
        assert!(cpu_state.jp.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(cpu_state.pos_mass.iter().flatten().all(|v| v.is_finite()));

        if let Some(gpu) = Gpu::new()
            && let Some(mut session) = gpu.create_mpm_session(params, &state, 2)
        {
            session
                .step(&gpu, params.substeps, params.dt, &[])
                .expect("GPU Snow G2P2G session step");
            let mut gpu_state = state.clone();
            session
                .download(&gpu, &mut gpu_state)
                .expect("GPU Snow session download");
            for (g, c) in gpu_state.pos_mass.iter().zip(&cpu_state.pos_mass) {
                for k in 0..3 {
                    assert!(
                        (g[k] - c[k]).abs() < 2e-3,
                        "GPU vs CPU Snow G2P2G mismatch: gpu={g:?} cpu={c:?}"
                    );
                }
            }
        }
    }
}
