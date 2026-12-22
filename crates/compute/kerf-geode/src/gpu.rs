//! Optional GPU WGSL runtime for GEODE 0004 (`feature = "gpu"`), running directly on `kerf-gpu`'s
//! generic device, `DeviceSlabCache`, and checked compute submission primitives.
//!
//! Compiles the code-generated `generated/geode_mlp.wgsl` (8 kernels, strictly $\le 5$ storage
//! buffers per bind group for WebGPU / Vulkan / Metal / DX12 / OpenCL portability) lazily once
//! per process, unpacks FP16 `.kmdl` capsules once per SHA-256 digest into VRAM, and reuses a
//! high-water scratch pool + cached `BindGroup` for zero steady-state allocations.

use crate::generated::{
    GEODE_EDGE_OUT_CHANNELS, GEODE_MLP_WGSL, GEODE_MOM_OUT_CHANNELS, GEODE_SGS_OUT_CHANNELS,
    GEODE_SPD_OUT_CHANNELS, GPU_TENSOR_SLOTS, GPU_TENSOR_SLOT_COUNT,
};
use crate::prepare::GeodePreparedOp;
use crate::weights::GeodeWeights;
use kerf_gpu::wgpu;
use kerf_gpu::wgpu::util::DeviceExt;
use kerf_gpu::{CachedDeviceSlab, Gpu};
use kerf_kmdl::ModelCapsule;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

pub(crate) mod solve;

/// Minimum node/edge count at which GEODE 0004 offloads Level-0 MLPs to GPU VRAM; smaller systems
/// run deterministically on CPU to avoid command-buffer + readback overhead.
pub const GEODE_GPU_MIN_NODES: usize = 384;

/// Nodes from which a whole scalar solve goes to the GPU, not a V-cycle at a time here.
const GEODE_GPU_SOLVE_MIN_NODES: usize = 4096;

const DEFAULT_MAX_VRAM_BYTES: u64 = 512 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GeodeUniforms {
    dims: [u32; 4],
    shape: [u32; 4],
    offsets: [u32; 4],
    params: [f32; 4],
}

struct GeodePipelines {
    layout: wgpu::BindGroupLayout,
    edge_l1: wgpu::ComputePipeline,
    edge_l2: wgpu::ComputePipeline,
    edge_out: wgpu::ComputePipeline,
    node_l1: wgpu::ComputePipeline,
    node_l2: wgpu::ComputePipeline,
    node_heads: wgpu::ComputePipeline,
    mom_heads: wgpu::ComputePipeline,
    sgs_edge_coeffs: wgpu::ComputePipeline,
}

impl GeodePipelines {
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
            label: Some("kerf-geode-mlp-layout"),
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
                storage(4, false),
                storage(5, false),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kerf-geode-mlp"),
            source: wgpu::ShaderSource::Wgsl(GEODE_MLP_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kerf-geode-mlp-pl"),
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
            edge_l1: make("geode_edge_l1"),
            edge_l2: make("geode_edge_l2"),
            edge_out: make("geode_edge_out"),
            node_l1: make("geode_node_l1"),
            node_l2: make("geode_node_l2"),
            node_heads: make("geode_node_heads"),
            mom_heads: make("geode_mom_heads"),
            sgs_edge_coeffs: make("geode_sgs_edge_coeffs"),
        }
    }
}

fn shared_pipelines(gpu: &Gpu) -> Option<&'static GeodePipelines> {
    static PIPES: OnceLock<Option<GeodePipelines>> = OnceLock::new();
    PIPES
        .get_or_init(|| match gpu.build(GeodePipelines::new) {
            Ok(p) => Some(p),
            Err(err) => {
                eprintln!("kerf-geode: WGSL pipelines stayed on CPU: {err}");
                None
            }
        })
        .as_ref()
}

#[inline]
fn grow_capacity(req: u64) -> u64 {
    req.max(64).checked_next_power_of_two().unwrap_or(req)
}

struct GeodeScratch {
    u_buf: wgpu::Buffer,
    in_buf: wgpu::Buffer,
    in_cap: u64,
    scratch_buf: wgpu::Buffer,
    scratch_cap: u64,
    out_buf: wgpu::Buffer,
    out_cap: u64,
    staging: wgpu::Buffer,
    staging_cap: u64,
    generation: u64,
    bind_group: Option<([u8; 32], u64, wgpu::BindGroup)>,
}

impl GeodeScratch {
    fn new(device: &wgpu::Device, in_req: u64, scratch_req: u64, out_req: u64) -> Self {
        let in_cap = grow_capacity(in_req);
        let scratch_cap = grow_capacity(scratch_req);
        let out_cap = grow_capacity(out_req);
        Self {
            u_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-uni"),
                size: std::mem::size_of::<GeodeUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            in_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-in"),
                size: in_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            in_cap,
            scratch_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-scratch"),
                size: scratch_cap,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            scratch_cap,
            out_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-out"),
                size: out_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            out_cap,
            staging: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-read"),
                size: out_cap,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            staging_cap: out_cap,
            generation: 1,
            bind_group: None,
        }
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        in_req: u64,
        scratch_req: u64,
        out_req: u64,
    ) {
        let mut grew_bound = false;
        if in_req > self.in_cap {
            self.in_cap = grow_capacity(in_req);
            self.in_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-in"),
                size: self.in_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            grew_bound = true;
        }
        if scratch_req > self.scratch_cap {
            self.scratch_cap = grow_capacity(scratch_req);
            self.scratch_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-scratch"),
                size: self.scratch_cap,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            grew_bound = true;
        }
        if out_req > self.out_cap {
            self.out_cap = grow_capacity(out_req);
            self.out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-out"),
                size: self.out_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            grew_bound = true;
        }
        if out_req > self.staging_cap {
            self.staging_cap = grow_capacity(out_req);
            self.staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-read"),
                size: self.staging_cap,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
        }
        if grew_bound {
            self.generation = self.generation.wrapping_add(1);
            self.bind_group = None;
        }
    }

    fn bind_group_for(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        slab: &CachedDeviceSlab,
        off_buf: &wgpu::Buffer,
    ) -> Option<&wgpu::BindGroup> {
        let hit = self
            .bind_group
            .as_ref()
            .is_some_and(|(d, g, _)| *d == slab.digest && *g == self.generation);
        if !hit {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kerf-geode-bg"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.in_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: slab.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: off_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.scratch_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.out_buf.as_entire_binding(),
                    },
                ],
            });
            self.bind_group = Some((slab.digest, self.generation, bg));
        }
        self.bind_group.as_ref().map(|(_, _, bg)| bg)
    }
}

struct UploadedGeode {
    slab: Arc<CachedDeviceSlab>,
    offsets_buf: wgpu::Buffer,
}

pub(crate) type EdgeWeightChannels = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);
pub(crate) type Level0GpuOutputs = (EdgeWeightChannels, Vec<f32>);

/// Per-runtime lazy GPU weight cache and reusable high-water scratch pool.
pub(crate) struct GeodeGpuRunner {
    capsule: Arc<ModelCapsule>,
    uploaded: OnceLock<Option<UploadedGeode>>,
    scratch: Mutex<Option<GeodeScratch>>,
}

impl GeodeGpuRunner {
    pub fn new(capsule: Arc<ModelCapsule>) -> Self {
        Self {
            capsule,
            uploaded: OnceLock::new(),
            scratch: Mutex::new(None),
        }
    }

    fn ensure_uploaded(&self, gpu: &Gpu) -> Option<&UploadedGeode> {
        self.uploaded
            .get_or_init(|| {
                let (bytes, f32_offsets) = self.capsule.pack_f32_slab().ok()?;
                let mut table = [0u32; GPU_TENSOR_SLOT_COUNT];
                for (slot, &(name, optional)) in GPU_TENSOR_SLOTS.iter().enumerate() {
                    if let Some(&off) = f32_offsets.get(name) {
                        table[slot] = off;
                    } else if !optional {
                        return None;
                    }
                }
                let slab = gpu
                    .ensure_device_slab(self.capsule.digest_sha256, &bytes, DEFAULT_MAX_VRAM_BYTES)
                    .ok()?;
                let offsets_buf =
                    gpu.device()
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("kerf-geode-offs"),
                            contents: bytemuck::cast_slice(&table),
                            usage: wgpu::BufferUsages::STORAGE,
                        });
                Some(UploadedGeode { slab, offsets_buf })
            })
            .as_ref()
    }

    /// Execute residual-free Level-0 EdgeMLP (4 channels) + NodeMLP + SPD head (5 channels) in
    /// one pooled GPU submission. Returns `((w_par, w_perp, w_rot, w_prol), spd_raw)` on success.
    pub fn run_level0(
        &self,
        weights: &GeodeWeights,
        prep: &GeodePreparedOp,
    ) -> Option<Level0GpuOutputs> {
        let gpu = kerf_gpu::shared()?;
        if gpu.is_failed() {
            return None;
        }
        let pipes = shared_pipelines(gpu)?;
        let up = self.ensure_uploaded(gpu)?;
        let cfg = &weights.cfg;
        let n_edges = prep.hierarchy.levels[0].edges.len();
        let n_nodes = prep.hierarchy.levels[0].num_nodes;
        let (he, hn) = (cfg.hidden_edge, cfg.hidden_node);

        let edge_eh = n_edges.checked_mul(he)?;
        let node_nh = n_nodes.checked_mul(hn)?;
        let scratch_floats = edge_eh.max(node_nh).checked_mul(2)?.max(4);
        u32::try_from(scratch_floats).ok()?;
        let node_in_off = prep.edge_feats_0.len();
        let node_out_off = n_edges.checked_mul(GEODE_EDGE_OUT_CHANNELS)?;
        let out_elems = node_out_off.checked_add(n_nodes.checked_mul(GEODE_SPD_OUT_CHANNELS)?)?;
        u32::try_from(out_elems).ok()?;

        let mut packed_in = Vec::with_capacity(
            prep.edge_feats_0
                .len()
                .saturating_add(prep.node_feats_0.len()),
        );
        packed_in.extend_from_slice(&prep.edge_feats_0);
        packed_in.extend_from_slice(&prep.node_feats_0);
        if packed_in.is_empty() {
            packed_in.push(0.0);
        }
        let in_bytes = (packed_in.len() as u64).checked_mul(4)?;
        let scratch_bytes = (scratch_floats as u64).checked_mul(4)?;
        let out_bytes = (out_elems.max(1) as u64).checked_mul(4)?;
        let flags = u32::from(cfg.use_anisotropic_rot_weight)
            | (u32::from(cfg.use_smoothed_prolongation) << 1);
        let gain_ceil = if cfg.use_multiplicative_vcycle {
            1.0
        } else {
            cfg.edge_gain_max
        };
        let uni = GeodeUniforms {
            dims: [n_edges as u32, he as u32, n_nodes as u32, hn as u32],
            shape: [
                0,
                u32::try_from(node_in_off).ok()?,
                u32::try_from(edge_eh).ok()?,
                u32::try_from(node_nh).ok()?,
            ],
            offsets: [u32::try_from(node_out_off).ok()?, 0, 0, flags],
            params: [gain_ceil, cfg.prol_gain_max, 0.0, 0.0],
        };

        let mut guard = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let scratch = match guard.as_mut() {
            Some(s) => {
                s.ensure_capacity(gpu.device(), in_bytes, scratch_bytes, out_bytes);
                s
            }
            None => guard.insert(GeodeScratch::new(
                gpu.device(),
                in_bytes,
                scratch_bytes,
                out_bytes,
            )),
        };

        let sub = gpu.submit_checked("GEODE 0004 Level-0 SPD MLPs", |device, queue| {
            queue.write_buffer(&scratch.u_buf, 0, bytemuck::bytes_of(&uni));
            queue.write_buffer(&scratch.in_buf, 0, bytemuck::cast_slice(&packed_in));
            let bg = scratch.bind_group_for(device, &pipes.layout, &up.slab, &up.offsets_buf)?;
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kerf-geode-enc"),
            });
            if n_edges > 0 {
                for (label, pipe, elems) in [
                    ("geode-edge-l1", &pipes.edge_l1, edge_eh),
                    ("geode-edge-l2", &pipes.edge_l2, edge_eh),
                    ("geode-edge-out", &pipes.edge_out, n_edges),
                ] {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(label),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, bg, &[]);
                    gpu.dispatch_elements_64(&mut pass, elems as u32);
                }
            }
            for (label, pipe, elems) in [
                ("geode-node-l1", &pipes.node_l1, node_nh),
                ("geode-node-l2", &pipes.node_l2, node_nh),
                ("geode-node-heads", &pipes.node_heads, n_nodes),
            ] {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                gpu.dispatch_elements_64(&mut pass, elems as u32);
            }
            enc.copy_buffer_to_buffer(&scratch.out_buf, 0, &scratch.staging, 0, Some(out_bytes));
            Some(enc.finish())
        });

        let Some(sub) = sub else {
            *guard = None;
            return None;
        };
        let Some(raw_out) = gpu.read_f32_buffer(&scratch.staging, sub.0, out_elems) else {
            *guard = None;
            return None;
        };
        drop(guard);

        let mut w_par = Vec::with_capacity(n_edges);
        let mut w_perp = Vec::with_capacity(n_edges);
        let mut w_rot = Vec::with_capacity(n_edges);
        let mut w_prol = Vec::with_capacity(n_edges);
        for e in 0..n_edges {
            let b = e * GEODE_EDGE_OUT_CHANNELS;
            let wp = raw_out[b];
            let wt = if cfg.use_anisotropic_edge {
                raw_out[b + 1]
            } else {
                wp
            };
            let wr = if cfg.use_anisotropic_rot_weight {
                raw_out[b + 2]
            } else {
                wt
            };
            w_par.push(wp);
            w_perp.push(wt);
            w_rot.push(wr);
            w_prol.push(raw_out[b + 3]);
        }
        let spd_raw = raw_out[node_out_off..].to_vec();
        Some(((w_par, w_perp, w_rot, w_prol), spd_raw))
    }

    /// Execute Track 13 Stage-1 Level-0 Momentum / DAT / Scalar GRU branch (`(18+dm) -> H_m -> (3+dm)`).
    pub fn run_mom_head(
        &self,
        weights: &GeodeWeights,
        mom_inputs: &[f32],
        num_nodes: usize,
    ) -> Option<Vec<f32>> {
        if !weights.has_momentum_head() || weights.mom_hidden == 0 || num_nodes == 0 {
            return None;
        }
        let gpu = kerf_gpu::shared()?;
        if gpu.is_failed() {
            return None;
        }
        let pipes = shared_pipelines(gpu)?;
        let up = self.ensure_uploaded(gpu)?;
        let dm = weights.effective_mom_mem_dim();
        let hm = weights.mom_hidden;
        let out_stride = GEODE_MOM_OUT_CHANNELS.checked_add(dm)?;
        let out_elems = num_nodes.checked_mul(out_stride)?;
        let scratch_floats = num_nodes.checked_mul(hm)?.max(4);
        u32::try_from(scratch_floats).ok()?;
        u32::try_from(out_elems).ok()?;
        let in_bytes = (mom_inputs.len().max(1) as u64).checked_mul(4)?;
        let scratch_bytes = (scratch_floats as u64).checked_mul(4)?;
        let out_bytes = (out_elems.max(1) as u64).checked_mul(4)?;
        let uni = GeodeUniforms {
            dims: [0, 0, num_nodes as u32, 0],
            shape: [dm as u32, 0, 0, 0],
            offsets: [0, hm as u32, 0, 1u32 << 2],
            params: [0.0; 4],
        };
        let mut guard = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let scratch = match guard.as_mut() {
            Some(s) => {
                s.ensure_capacity(gpu.device(), in_bytes, scratch_bytes, out_bytes);
                s
            }
            None => guard.insert(GeodeScratch::new(
                gpu.device(),
                in_bytes,
                scratch_bytes,
                out_bytes,
            )),
        };
        let sub = gpu.submit_checked("GEODE 0004 Stage-1 Momentum/GRU MLP", |device, queue| {
            queue.write_buffer(&scratch.u_buf, 0, bytemuck::bytes_of(&uni));
            queue.write_buffer(&scratch.in_buf, 0, bytemuck::cast_slice(mom_inputs));
            let bg = scratch.bind_group_for(device, &pipes.layout, &up.slab, &up.offsets_buf)?;
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kerf-geode-mom-enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("geode-mom-heads"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.mom_heads);
                pass.set_bind_group(0, bg, &[]);
                gpu.dispatch_elements_64(&mut pass, num_nodes as u32);
            }
            enc.copy_buffer_to_buffer(&scratch.out_buf, 0, &scratch.staging, 0, Some(out_bytes));
            Some(enc.finish())
        });
        let Some(sub) = sub else {
            *guard = None;
            return None;
        };
        let res = gpu.read_f32_buffer(&scratch.staging, sub.0, out_elems);
        if res.is_none() {
            *guard = None;
        }
        res
    }

    /// Execute Track 10 WKB-aligned Metriplectic SGS 8->H->3 MLP on GPU VRAM.
    pub fn run_sgs_head(&self, feats: &[f32], num_edges: usize, hidden: usize) -> Option<Vec<f32>> {
        let gpu = kerf_gpu::shared()?;
        if gpu.is_failed() || num_edges == 0 {
            return None;
        }
        let pipes = shared_pipelines(gpu)?;
        let up = self.ensure_uploaded(gpu)?;
        let out_elems = num_edges.checked_mul(GEODE_SGS_OUT_CHANNELS)?;
        let in_bytes = (feats.len() as u64).checked_mul(4)?;
        let out_bytes = (out_elems as u64).checked_mul(4)?;
        let uni = GeodeUniforms {
            dims: [num_edges as u32, hidden as u32, 0, 0],
            shape: [0; 4],
            offsets: [0; 4],
            params: [0.0; 4],
        };
        let mut guard = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let scratch = match guard.as_mut() {
            Some(s) => {
                s.ensure_capacity(gpu.device(), in_bytes, 64, out_bytes);
                s
            }
            None => guard.insert(GeodeScratch::new(gpu.device(), in_bytes, 64, out_bytes)),
        };
        let sub = gpu.submit_checked("GEODE 0004 Metriplectic SGS MLP", |device, queue| {
            queue.write_buffer(&scratch.u_buf, 0, bytemuck::bytes_of(&uni));
            queue.write_buffer(&scratch.in_buf, 0, bytemuck::cast_slice(feats));
            let bg = scratch.bind_group_for(device, &pipes.layout, &up.slab, &up.offsets_buf)?;
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kerf-geode-sgs-enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("geode-sgs-coeffs"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.sgs_edge_coeffs);
                pass.set_bind_group(0, bg, &[]);
                gpu.dispatch_elements_64(&mut pass, num_edges as u32);
            }
            enc.copy_buffer_to_buffer(&scratch.out_buf, 0, &scratch.staging, 0, Some(out_bytes));
            Some(enc.finish())
        });
        let Some(sub) = sub else {
            *guard = None;
            return None;
        };
        let res = gpu.read_f32_buffer(&scratch.staging, sub.0, out_elems);
        if res.is_none() {
            *guard = None;
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geode_mlp_wgsl_translates_cleanly_to_opencl() {
        let count = kerf_gpu_cl::write_out_all(GEODE_MLP_WGSL)
            .expect("geode_mlp.wgsl must translate cleanly to OpenCL C");
        assert_eq!(
            count, 8,
            "expected 8 compute kernels in generated geode_mlp.wgsl (6 Level-0 SPD + 1 Mom/GRU + 1 SGS)"
        );
    }
}
