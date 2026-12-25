//! Phase 6 True Compact Sparse $8^3$ `SparseBrickPool` (`512^3`–`1024^3` ready) with O(1)
//! brick-table indirection bit-identical to [`crate::volume::SparseVolumeView`] (`volume.wgsl`)
//! for zero-copy simulation-to-DDA-raymarching handoff.

use super::super::*;
use super::SPARSE_BRICK_DIM;
use crate::volume::SparseVolumeView;

pub(crate) const FLUID_BRICK_POOL_WGSL: &str = include_str!("../fluid_brick_pool.wgsl");

/// Voxels per $8^3$ sparse brick (`512`, matching `gauge_geom::vdb::LEAF_VOXELS`).
pub const BRICK_POOL_VOXELS: usize = 512;

/// Sentinel stored in `block_index` for empty-air bricks (matches `volume.wgsl`).
pub const EMPTY_BRICK_SLOT: u32 = u32::MAX;

/// Lazily built compute pipelines for `fluid_brick_pool.wgsl` (5 storage buffers, OpenCL-C portable).
pub(super) struct BrickPoolKernels {
    layout: wgpu::BindGroupLayout,
    advect_scalar: wgpu::ComputePipeline,
    jacobi_diffuse: wgpu::ComputePipeline,
}

impl BrickPoolKernels {
    pub(super) fn new(device: &wgpu::Device) -> Self {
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
            label: Some("gauge-brick-pool-layout"),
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
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, true),
                storage(5, false),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-brick-pool"),
            source: wgpu::ShaderSource::Wgsl(FLUID_BRICK_POOL_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-brick-pool-pl"),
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
            advect_scalar: make("brick_pool_advect_scalar"),
            jacobi_diffuse: make("brick_pool_jacobi_diffuse"),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BrickPoolUniforms {
    dims: [u32; 4],
    block_dims: [u32; 4],
    params: [f32; 4],
}

/// Compact sparse $8^3$ scalar & velocity brick pool storing ONLY active bricks (`active * 512`),
/// avoiding dense $N^3$ allocations on $512^3$–$1024^3$ domains and matching [`SparseVolumeView`]
/// bit-for-bit for zero-copy GPU DDA raymarching.
#[derive(Clone, Debug)]
pub struct SparseBrickPool {
    dims: [u32; 3],
    block_dims: [u32; 3],
    origin: [f32; 3],
    voxel_size: f32,
    background: f32,
    block_index: Vec<u32>,
    active_bricks: Vec<[u32; 4]>,
    blocks_flat: Vec<f32>,
}

impl SparseBrickPool {
    /// Allocate an empty sparse $8^3$ brick pool covering `dims` (zero voxel storage allocated).
    pub fn new(dims: [u32; 3], origin: [f32; 3], voxel_size: f32, background: f32) -> Self {
        let block_dims = [
            dims[0].div_ceil(SPARSE_BRICK_DIM),
            dims[1].div_ceil(SPARSE_BRICK_DIM),
            dims[2].div_ceil(SPARSE_BRICK_DIM),
        ];
        let total_blocks =
            (block_dims[0] as usize) * (block_dims[1] as usize) * (block_dims[2] as usize);
        Self {
            dims,
            block_dims,
            origin,
            voxel_size: voxel_size.max(1e-6),
            background,
            block_index: vec![EMPTY_BRICK_SLOT; total_blocks],
            active_bricks: Vec::new(),
            blocks_flat: Vec::new(),
        }
    }

    #[inline]
    fn block_id(&self, bx: u32, by: u32, bz: u32) -> usize {
        (bx + self.block_dims[0] * (by + self.block_dims[1] * bz)) as usize
    }

    /// Ensure brick `(bx, by, bz)` is allocated in the compact pool, returning its slot index.
    pub fn activate_brick(&mut self, bx: u32, by: u32, bz: u32) -> Option<u32> {
        if bx >= self.block_dims[0] || by >= self.block_dims[1] || bz >= self.block_dims[2] {
            return None;
        }
        let bid = self.block_id(bx, by, bz);
        let cur = self.block_index[bid];
        if cur != EMPTY_BRICK_SLOT {
            return Some(cur);
        }
        let slot = self.active_bricks.len() as u32;
        self.block_index[bid] = slot;
        self.active_bricks.push([bx, by, bz, slot]);
        self.blocks_flat
            .resize(self.blocks_flat.len() + BRICK_POOL_VOXELS, self.background);
        Some(slot)
    }

    /// Write a single voxel value, activating its $8^3$ brick on demand.
    pub fn set_voxel(&mut self, i: u32, j: u32, k: u32, value: f32) {
        if i >= self.dims[0] || j >= self.dims[1] || k >= self.dims[2] {
            return;
        }
        if let Some(slot) = self.activate_brick(i >> 3, j >> 3, k >> 3) {
            let local = (i & 7) + 8 * ((j & 7) + 8 * (k & 7));
            self.blocks_flat[(slot as usize) * BRICK_POOL_VOXELS + local as usize] = value;
        }
    }

    /// O(1) voxel lookup returning `background` for inactive empty-air bricks.
    #[inline]
    pub fn get_voxel(&self, i: i32, j: i32, k: i32) -> f32 {
        let cx = i.clamp(0, self.dims[0] as i32 - 1) as u32;
        let cy = j.clamp(0, self.dims[1] as i32 - 1) as u32;
        let cz = k.clamp(0, self.dims[2] as i32 - 1) as u32;
        let slot = self.block_index[self.block_id(cx >> 3, cy >> 3, cz >> 3)];
        if slot == EMPTY_BRICK_SLOT {
            return self.background;
        }
        let local = (cx & 7) + 8 * ((cy & 7) + 8 * (cz & 7));
        self.blocks_flat[(slot as usize) * BRICK_POOL_VOXELS + local as usize]
    }

    /// Dilate the active brick set by `halo` bricks along every axis for advective/diffusive fronts.
    pub fn dilate_halo(&mut self, halo: u32) {
        if halo == 0 || self.active_bricks.is_empty() {
            return;
        }
        let snapshot = self.active_bricks.clone();
        let [bnx, bny, bnz] = self.block_dims;
        for [bx, by, bz, _] in snapshot {
            for nz in bz.saturating_sub(halo)..=(bz + halo).min(bnz - 1) {
                for ny in by.saturating_sub(halo)..=(by + halo).min(bny - 1) {
                    for nx in bx.saturating_sub(halo)..=(bx + halo).min(bnx - 1) {
                        let _ = self.activate_brick(nx, ny, nz);
                    }
                }
            }
        }
    }

    /// Compact the pool by reclaiming bricks whose voxels are all within `threshold` of `background`.
    pub fn prune_empty(&mut self, threshold: f32) -> usize {
        let thr = threshold.abs();
        let mut new_bricks = Vec::with_capacity(self.active_bricks.len());
        let mut new_flat = Vec::with_capacity(self.blocks_flat.len());
        self.block_index.fill(EMPTY_BRICK_SLOT);
        let mut removed = 0usize;
        for &[bx, by, bz, old_slot] in &self.active_bricks {
            let start = (old_slot as usize) * BRICK_POOL_VOXELS;
            let slice = &self.blocks_flat[start..start + BRICK_POOL_VOXELS];
            if slice.iter().any(|&v| (v - self.background).abs() > thr) {
                let slot = new_bricks.len() as u32;
                let bid = self.block_id(bx, by, bz);
                self.block_index[bid] = slot;
                new_bricks.push([bx, by, bz, slot]);
                new_flat.extend_from_slice(slice);
            } else {
                removed += 1;
            }
        }
        self.active_bricks = new_bricks;
        self.blocks_flat = new_flat;
        removed
    }

    /// Zero-copy read-only [`SparseVolumeView`] directly consumable by `Gpu::raymarch_sparse_volume`.
    #[inline]
    pub fn as_volume_view(&self) -> SparseVolumeView<'_> {
        SparseVolumeView {
            dims: self.dims,
            block_dims: self.block_dims,
            origin: self.origin,
            voxel_size: self.voxel_size,
            background: self.background,
            block_index: &self.block_index,
            blocks_flat: &self.blocks_flat,
        }
    }

    #[inline]
    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    #[inline]
    pub fn block_dims(&self) -> [u32; 3] {
        self.block_dims
    }

    #[inline]
    pub fn active_bricks(&self) -> &[[u32; 4]] {
        &self.active_bricks
    }

    #[inline]
    pub fn block_index(&self) -> &[u32] {
        &self.block_index
    }

    #[inline]
    pub fn blocks_flat(&self) -> &[f32] {
        &self.blocks_flat
    }

    #[inline]
    pub fn blocks_flat_mut(&mut self) -> &mut [f32] {
        &mut self.blocks_flat
    }

    #[inline]
    pub fn voxel_size(&self) -> f32 {
        self.voxel_size
    }

    #[inline]
    pub fn background(&self) -> f32 {
        self.background
    }

    /// Total byte footprint of the compact pool (`block_index + active_bricks + blocks_flat`).
    pub fn pool_bytes(&self) -> usize {
        self.block_index.len() * 4 + self.active_bricks.len() * 16 + self.blocks_flat.len() * 4
    }

    /// Equivalent dense $N^3$ `f32` buffer byte footprint.
    pub fn dense_bytes_equivalent(&self) -> u64 {
        (self.dims[0] as u64) * (self.dims[1] as u64) * (self.dims[2] as u64) * 4
    }

    /// Memory compression ratio `dense_bytes / pool_bytes`.
    pub fn memory_compression_ratio(&self) -> f64 {
        let pb = self.pool_bytes().max(1) as f64;
        self.dense_bytes_equivalent() as f64 / pb
    }

    /// Trilinear sample directly out of the compact brick pool.
    pub fn sample_trilinear(&self, x: f32, y: f32, z: f32) -> f32 {
        let cx = x.clamp(0.0, (self.dims[0] - 1) as f32);
        let cy = y.clamp(0.0, (self.dims[1] - 1) as f32);
        let cz = z.clamp(0.0, (self.dims[2] - 1) as f32);
        let (i0, j0, k0) = (cx.floor() as i32, cy.floor() as i32, cz.floor() as i32);
        let i1 = (i0 + 1).min(self.dims[0] as i32 - 1);
        let j1 = (j0 + 1).min(self.dims[1] as i32 - 1);
        let k1 = (k0 + 1).min(self.dims[2] as i32 - 1);
        let (tx, ty, tz) = (cx - i0 as f32, cy - j0 as f32, cz - k0 as f32);
        let c000 = self.get_voxel(i0, j0, k0);
        let c100 = self.get_voxel(i1, j0, k0);
        let c010 = self.get_voxel(i0, j1, k0);
        let c110 = self.get_voxel(i1, j1, k0);
        let c001 = self.get_voxel(i0, j0, k1);
        let c101 = self.get_voxel(i1, j0, k1);
        let c011 = self.get_voxel(i0, j1, k1);
        let c111 = self.get_voxel(i1, j1, k1);
        let c0 = (c000 + (c100 - c000) * tx)
            + ((c010 + (c110 - c010) * tx) - (c000 + (c100 - c000) * tx)) * ty;
        let c1 = (c001 + (c101 - c001) * tx)
            + ((c011 + (c111 - c011) * tx) - (c001 + (c101 - c001) * tx)) * ty;
        c0 + (c1 - c0) * tz
    }
}

fn lookup_pool_vel(
    pool: &SparseBrickPool,
    vel_flat: &[[f32; 4]],
    i: i32,
    j: i32,
    k: i32,
) -> [f32; 3] {
    let cx = i.clamp(0, pool.dims[0] as i32 - 1) as u32;
    let cy = j.clamp(0, pool.dims[1] as i32 - 1) as u32;
    let cz = k.clamp(0, pool.dims[2] as i32 - 1) as u32;
    let slot = pool.block_index[pool.block_id(cx >> 3, cy >> 3, cz >> 3)];
    if slot == EMPTY_BRICK_SLOT {
        return [0.0; 3];
    }
    let local = (cx & 7) + 8 * ((cy & 7) + 8 * (cz & 7));
    let v = vel_flat[(slot as usize) * BRICK_POOL_VOXELS + local as usize];
    [v[0], v[1], v[2]]
}

fn sample_pool_vel_tri(pool: &SparseBrickPool, vel_flat: &[[f32; 4]], p: [f32; 3]) -> [f32; 3] {
    let cx = p[0].clamp(0.0, (pool.dims[0] - 1) as f32);
    let cy = p[1].clamp(0.0, (pool.dims[1] - 1) as f32);
    let cz = p[2].clamp(0.0, (pool.dims[2] - 1) as f32);
    let (i0, j0, k0) = (cx.floor() as i32, cy.floor() as i32, cz.floor() as i32);
    let i1 = (i0 + 1).min(pool.dims[0] as i32 - 1);
    let j1 = (j0 + 1).min(pool.dims[1] as i32 - 1);
    let k1 = (k0 + 1).min(pool.dims[2] as i32 - 1);
    let (tx, ty, tz) = (cx - i0 as f32, cy - j0 as f32, cz - k0 as f32);
    let c000 = lookup_pool_vel(pool, vel_flat, i0, j0, k0);
    let c100 = lookup_pool_vel(pool, vel_flat, i1, j0, k0);
    let c010 = lookup_pool_vel(pool, vel_flat, i0, j1, k0);
    let c110 = lookup_pool_vel(pool, vel_flat, i1, j1, k0);
    let c001 = lookup_pool_vel(pool, vel_flat, i0, j0, k1);
    let c101 = lookup_pool_vel(pool, vel_flat, i1, j0, k1);
    let c011 = lookup_pool_vel(pool, vel_flat, i0, j1, k1);
    let c111 = lookup_pool_vel(pool, vel_flat, i1, j1, k1);
    let mut out = [0.0f32; 3];
    for a in 0..3 {
        let c0 = (c000[a] + (c100[a] - c000[a]) * tx)
            + ((c010[a] + (c110[a] - c010[a]) * tx) - (c000[a] + (c100[a] - c000[a]) * tx)) * ty;
        let c1 = (c001[a] + (c101[a] - c001[a]) * tx)
            + ((c011[a] + (c111[a] - c011[a]) * tx) - (c001[a] + (c101[a] - c001[a]) * tx)) * ty;
        out[a] = c0 + (c1 - c0) * tz;
    }
    out
}

/// CPU exact parity reference for `brick_pool_advect_scalar` in `fluid_brick_pool.wgsl`.
pub fn brick_pool_advect_scalar_cpu(
    pool: &SparseBrickPool,
    vel_flat: &[[f32; 4]],
    dt: f32,
    dissipation: f32,
) -> Option<Vec<f32>> {
    let expected = pool.active_bricks.len() * BRICK_POOL_VOXELS;
    if vel_flat.len() != expected || pool.blocks_flat.len() != expected {
        return None;
    }
    let dt_h = dt / pool.voxel_size;
    let decay = (1.0 - dissipation * dt).clamp(0.0, 1.0);
    let mut dst = vec![pool.background; expected];
    for &[bx, by, bz, slot] in &pool.active_bricks {
        let base = (slot as usize) * BRICK_POOL_VOXELS;
        for lz in 0..8u32 {
            let k = bz * 8 + lz;
            if k >= pool.dims[2] {
                continue;
            }
            for ly in 0..8u32 {
                let j = by * 8 + ly;
                if j >= pool.dims[1] {
                    continue;
                }
                for lx in 0..8u32 {
                    let i = bx * 8 + lx;
                    if i >= pool.dims[0] {
                        continue;
                    }
                    let pos = [i as f32, j as f32, k as f32];
                    let v0 = sample_pool_vel_tri(pool, vel_flat, pos);
                    let mid = [
                        pos[0] - 0.5 * dt_h * v0[0],
                        pos[1] - 0.5 * dt_h * v0[1],
                        pos[2] - 0.5 * dt_h * v0[2],
                    ];
                    let vm = sample_pool_vel_tri(pool, vel_flat, mid);
                    let val = pool.sample_trilinear(
                        pos[0] - dt_h * vm[0],
                        pos[1] - dt_h * vm[1],
                        pos[2] - dt_h * vm[2],
                    );
                    let local = (lx + 8 * (ly + 8 * lz)) as usize;
                    dst[base + local] = val * decay;
                }
            }
        }
    }
    Some(dst)
}

/// CPU exact parity reference for `brick_pool_jacobi_diffuse` in `fluid_brick_pool.wgsl`.
pub fn brick_pool_jacobi_diffuse_cpu(pool: &SparseBrickPool, alpha: f32) -> Option<Vec<f32>> {
    let expected = pool.active_bricks.len() * BRICK_POOL_VOXELS;
    if pool.blocks_flat.len() != expected || !alpha.is_finite() || alpha < 0.0 {
        return None;
    }
    let inv_denom = 1.0 / (1.0 + 6.0 * alpha);
    let mut dst = vec![pool.background; expected];
    for &[bx, by, bz, slot] in &pool.active_bricks {
        let base = (slot as usize) * BRICK_POOL_VOXELS;
        for lz in 0..8u32 {
            let k = (bz * 8 + lz) as i32;
            if k as u32 >= pool.dims[2] {
                continue;
            }
            for ly in 0..8u32 {
                let j = (by * 8 + ly) as i32;
                if j as u32 >= pool.dims[1] {
                    continue;
                }
                for lx in 0..8u32 {
                    let i = (bx * 8 + lx) as i32;
                    if i as u32 >= pool.dims[0] {
                        continue;
                    }
                    let local = (lx + 8 * (ly + 8 * lz)) as usize;
                    let center = pool.blocks_flat[base + local];
                    let nbr = pool.get_voxel(i - 1, j, k)
                        + pool.get_voxel(i + 1, j, k)
                        + pool.get_voxel(i, j - 1, k)
                        + pool.get_voxel(i, j + 1, k)
                        + pool.get_voxel(i, j, k - 1)
                        + pool.get_voxel(i, j, k + 1);
                    dst[base + local] = (center + alpha * nbr) * inv_denom;
                }
            }
        }
    }
    Some(dst)
}

impl Gpu {
    fn run_brick_pool_kernel(
        &self,
        pool: &SparseBrickPool,
        vel_flat: &[[f32; 4]],
        uni: BrickPoolUniforms,
        diffuse: bool,
    ) -> Option<Vec<f32>> {
        if self.failed.load(Ordering::Relaxed) || pool.active_bricks.is_empty() {
            return Some(Vec::new());
        }
        let bp = &self.fluid_kernels()?.brick_pool;
        let elems = pool.blocks_flat.len();
        let bytes = (elems as u64).checked_mul(4)?;
        let (st_out, sub) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let uni_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-bp-uni"),
                    contents: bytemuck::bytes_of(&uni),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let idx_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-bp-idx"),
                    contents: bytemuck::cast_slice(&pool.block_index),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let brk_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-bp-bricks"),
                    contents: bytemuck::cast_slice(&pool.active_bricks),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let vel_bytes: &[u8] = if vel_flat.is_empty() {
                bytemuck::cast_slice(&[[0.0f32; 4]])
            } else {
                bytemuck::cast_slice(vel_flat)
            };
            let vel_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-bp-vel"),
                    contents: vel_bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let src_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-bp-src"),
                    contents: bytemuck::cast_slice(&pool.blocks_flat),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let dst_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-bp-dst"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-bp-bg"),
                layout: &bp.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uni_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: idx_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: brk_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: vel_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: src_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: dst_buf.as_entire_binding(),
                    },
                ],
            });
            let st_out = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gauge-bp-read"),
                size: bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("gauge-bp-enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(if diffuse {
                        "gauge-bp-diffuse"
                    } else {
                        "gauge-bp-advect"
                    }),
                    timestamp_writes: None,
                });
                pass.set_pipeline(if diffuse {
                    &bp.jacobi_diffuse
                } else {
                    &bp.advect_scalar
                });
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(pool.active_bricks.len() as u32, 8, 1);
            }
            enc.copy_buffer_to_buffer(&dst_buf, 0, &st_out, 0, Some(bytes));
            let sub = self.queue.submit([enc.finish()]);
            if now(val.pop()).is_some()
                || now(oom.pop()).is_some()
                || self.failed.load(Ordering::Relaxed)
            {
                return None;
            }
            (st_out, sub)
        };
        self.map_f32_buffer(&st_out, sub, elems)
    }

    /// Execute compact sparse $8^3$ `SparseBrickPool` RK2 scalar advection on GPU (zero dense memory).
    pub fn fluid_brick_pool_advect_3d(
        &self,
        pool: &SparseBrickPool,
        vel_flat: &[[f32; 4]],
        dt: f32,
        dissipation: f32,
    ) -> Option<Vec<f32>> {
        if vel_flat.len() != pool.blocks_flat.len() {
            return None;
        }
        let uni = BrickPoolUniforms {
            dims: [
                pool.dims[0],
                pool.dims[1],
                pool.dims[2],
                pool.active_bricks.len() as u32,
            ],
            block_dims: [
                pool.block_dims[0],
                pool.block_dims[1],
                pool.block_dims[2],
                0,
            ],
            params: [
                dt / pool.voxel_size,
                (1.0 - dissipation * dt).clamp(0.0, 1.0),
                pool.background,
                1.0,
            ],
        };
        self.run_brick_pool_kernel(pool, vel_flat, uni, false)
    }

    /// Execute one cross-brick 7-point Jacobi diffusion pass directly on compact `SparseBrickPool`.
    pub fn fluid_brick_pool_diffuse_3d(
        &self,
        pool: &SparseBrickPool,
        alpha: f32,
    ) -> Option<Vec<f32>> {
        if !alpha.is_finite() || alpha < 0.0 {
            return None;
        }
        let uni = BrickPoolUniforms {
            dims: [
                pool.dims[0],
                pool.dims[1],
                pool.dims[2],
                pool.active_bricks.len() as u32,
            ],
            block_dims: [
                pool.block_dims[0],
                pool.block_dims[1],
                pool.block_dims[2],
                0,
            ],
            params: [0.0, alpha, pool.background, 1.0 / (1.0 + 6.0 * alpha)],
        };
        self.run_brick_pool_kernel(pool, &[], uni, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fluid_brick_pool_wgsl_translates_to_opencl() {
        let count = crate::written_for_opencl(FLUID_BRICK_POOL_WGSL)
            .expect("fluid_brick_pool.wgsl must translate cleanly to OpenCL C");
        assert_eq!(count, 2, "expected both compact brick-pool kernels");
    }

    #[test]
    fn sparse_brick_pool_512_cubed_zero_copy_view_and_gpu_parity() {
        // 512^3 = 134,217,728 voxels (~536 MB dense) -> localized plume fits in ~1.2 MB compact!
        let mut pool = SparseBrickPool::new([512, 512, 512], [-2.56, 0.0, -2.56], 0.01, 0.0);
        for k in 252..260 {
            for j in 60..68 {
                for i in 252..260 {
                    let dx = i as f32 - 255.5;
                    let dy = j as f32 - 63.5;
                    let dz = k as f32 - 255.5;
                    pool.set_voxel(i, j, k, (-(dx * dx + dy * dy + dz * dz) / 8.0).exp());
                }
            }
        }
        pool.dilate_halo(1);
        assert!(
            pool.memory_compression_ratio() > 150.0,
            "expected >150x compression on 512^3, got {:.1}x",
            pool.memory_compression_ratio()
        );
        let view = pool.as_volume_view();
        assert_eq!(view.dims, [512, 512, 512]);
        assert_eq!(view.block_dims, [64, 64, 64]);
        assert_eq!(view.blocks_flat.len(), pool.active_bricks().len() * 512);

        let vel = vec![[0.05f32, 0.15, -0.02, 0.0]; pool.blocks_flat().len()];
        let adv_cpu = brick_pool_advect_scalar_cpu(&pool, &vel, 0.05, 0.01).expect("adv cpu");
        let dif_cpu = brick_pool_jacobi_diffuse_cpu(&pool, 0.15).expect("dif cpu");
        assert!(adv_cpu.iter().any(|&v| v > 0.1));
        assert!(dif_cpu.iter().any(|&v| v > 0.1));

        if let Some(gpu) = crate::shared() {
            let adv_gpu = gpu
                .fluid_brick_pool_advect_3d(&pool, &vel, 0.05, 0.01)
                .expect("adv gpu");
            let max_adv = adv_cpu
                .iter()
                .zip(adv_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_adv < 1e-4, "brick pool advect GPU diff={max_adv}");

            let dif_gpu = gpu
                .fluid_brick_pool_diffuse_3d(&pool, 0.15)
                .expect("dif gpu");
            let max_dif = dif_cpu
                .iter()
                .zip(dif_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_dif < 1e-4, "brick pool diffuse GPU diff={max_dif}");
        }

        // Pruning empty halo bricks shrinks the pool without losing the plume core.
        let before = pool.active_bricks().len();
        let removed = pool.prune_empty(1e-4);
        assert!(removed > 0 && pool.active_bricks().len() < before);
    }
}
