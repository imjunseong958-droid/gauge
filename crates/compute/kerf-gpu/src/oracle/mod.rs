//! GPU-resident runtime for Plane 1 embedded `.kmdl` accelerators (`oracle_embedded.wgsl`).
//!
//! Connects Layer 1 (`kerf-gpu`) to Layer 0 (`kerf-oracle`) so neural/learned models live directly
//! in VRAM via [`DeviceWeightCache`] keyed by their SHA-256 content digest (uploaded ONCE per
//! capsule, ZERO per-step PCIe weight copies), while keeping every bind group strictly $\le 5$
//! storage buffers for WebGPU / Vulkan / Metal / DX12 / OpenCL (`kerf-gpu-cl`) portability.

use super::*;
use kerf_oracle::{
    preflight_capsule, ActivationKind, ComputeBudget, DiagnosticCode, LinearGridSpec, ModelCapsule,
    OracleDiagnostic,
};
use std::collections::VecDeque;

mod geode;
mod opgraph;
pub(crate) use geode::GeodeGpuScratch;
pub use opgraph::run_opgraph_cpu;

pub(crate) const ORACLE_EMBEDDED_WGSL: &str = include_str!("../oracle_embedded.wgsl");

/// Lazily built Plane 1 embedded oracle compute pipelines.
pub struct Kernels {
    layout: wgpu::BindGroupLayout,
    stencil_half_a: wgpu::ComputePipeline,
    stencil_half_b: wgpu::ComputePipeline,
    opgraph_linear_act: wgpu::ComputePipeline,
    opgraph_residual_add: wgpu::ComputePipeline,
    opgraph_elem_mul: wgpu::ComputePipeline,
    opgraph_scale_bias: wgpu::ComputePipeline,
    opgraph_layer_norm: wgpu::ComputePipeline,
    opgraph_stencil_3d_7pt: wgpu::ComputePipeline,
    geode_edge_l1: wgpu::ComputePipeline,
    geode_edge_l2: wgpu::ComputePipeline,
    geode_edge_out: wgpu::ComputePipeline,
    geode_node_l1: wgpu::ComputePipeline,
    geode_node_l2: wgpu::ComputePipeline,
    geode_node_heads: wgpu::ComputePipeline,
    geode_sgs_edge_coeffs: wgpu::ComputePipeline,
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
            label: Some("kerf-oracle-embedded-layout"),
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
            label: Some("kerf-oracle-embedded"),
            source: wgpu::ShaderSource::Wgsl(ORACLE_EMBEDDED_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kerf-oracle-embedded-pl"),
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
            stencil_half_a: make("stencil_precond_half_a"),
            stencil_half_b: make("stencil_precond_half_b"),
            opgraph_linear_act: make("opgraph_linear_act"),
            opgraph_residual_add: make("opgraph_residual_add"),
            opgraph_elem_mul: make("opgraph_elem_mul"),
            opgraph_scale_bias: make("opgraph_scale_bias"),
            opgraph_layer_norm: make("opgraph_layer_norm"),
            opgraph_stencil_3d_7pt: make("opgraph_stencil_3d_7pt"),
            geode_edge_l1: make("geode_edge_l1"),
            geode_edge_l2: make("geode_edge_l2"),
            geode_edge_out: make("geode_edge_out"),
            geode_node_l1: make("geode_node_l1"),
            geode_node_l2: make("geode_node_l2"),
            geode_node_heads: make("geode_node_heads"),
            geode_sgs_edge_coeffs: make("geode_sgs_edge_coeffs"),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct OracleUniforms {
    dims: [u32; 4],
    shape: [u32; 4],
    offsets: [u32; 4],
    params: [f32; 4],
}

/// Handle to one `.kmdl` capsule weight slab uploaded permanently into GPU VRAM.
pub struct GpuCapsuleHandle {
    pub digest_sha256: [u8; 32],
    pub model_id: String,
    pub slab_bytes: u64,
    pub(crate) weight_buffer: wgpu::Buffer,
    pub(crate) f32_offsets: HashMap<String, u32>,
    pub(crate) geode_slot: Option<Arc<kerf_oracle::CapsuleGeodeSlot>>,
    pub(crate) geode_offsets_buffer: Option<wgpu::Buffer>,
}

impl GpuCapsuleHandle {
    /// Return the `f32`-word offset of `name` inside the uploaded VRAM `weight_buffer`
    /// (accounting for transparent F16 -> F32 slab unpacking at upload time).
    #[inline]
    pub(crate) fn word_offset(&self, name: &str) -> Option<u32> {
        self.f32_offsets.get(name).copied()
    }
}

/// SHA-256 content-addressed VRAM cache for `.kmdl` weight slabs with LRU budget eviction.
#[derive(Default)]
pub struct DeviceWeightCache {
    entries: HashMap<[u8; 32], Arc<GpuCapsuleHandle>>,
    lru: VecDeque<[u8; 32]>,
    total_vram_bytes: u64,
    cache_hits: u64,
    cache_misses: u64,
}

impl DeviceWeightCache {
    pub fn total_vram_bytes(&self) -> u64 {
        self.total_vram_bytes
    }

    pub fn stats(&self) -> (usize, u64, u64) {
        (self.entries.len(), self.cache_hits, self.cache_misses)
    }

    /// Upload a validated `.kmdl` capsule's 64-byte-aligned weight slab ONCE to VRAM keyed by
    /// SHA-256 digest, enforcing `budget` pre-flight and evicting LRU entries when needed.
    pub fn upload_capsule_once(
        &mut self,
        device: &wgpu::Device,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
    ) -> Result<Arc<GpuCapsuleHandle>, OracleDiagnostic> {
        let diag = preflight_capsule(capsule, budget, None);
        if !diag.ok {
            return Err(diag);
        }
        let key = capsule.digest_sha256;
        if let Some(hit) = self.entries.get(&key) {
            self.cache_hits += 1;
            self.lru.retain(|k| k != &key);
            self.lru.push_back(key);
            return Ok(Arc::clone(hit));
        }

        let (upload_bytes, f32_offsets) =
            geode::pack_gpu_weight_slab(capsule).ok_or_else(|| {
                OracleDiagnostic::reject(
                    DiagnosticCode::InvalidCapsule,
                    format!("gpu.weight_cache.{}", capsule.manifest.model_id),
                    "failed to pack .kmdl weight slab for GPU upload".to_owned(),
                    "verify tensor offsets and F16/F32 encoding in the capsule",
                    capsule.slab_bytes().len() as u64,
                    capsule.manifest.estimated_step_us,
                )
            })?;
        let needed = upload_bytes.len() as u64;
        if needed > budget.max_vram_bytes {
            return Err(OracleDiagnostic::reject(
                DiagnosticCode::BudgetVramExceeded,
                format!("gpu.weight_cache.{}", capsule.manifest.model_id),
                format!(
                    "weight slab {needed} bytes exceeds VRAM budget {} bytes",
                    budget.max_vram_bytes
                ),
                "shrink or quantize .kmdl weights, or raise ComputeBudget.max_vram_bytes",
                needed,
                capsule.manifest.estimated_step_us,
            ));
        }
        while self.total_vram_bytes.saturating_add(needed) > budget.max_vram_bytes {
            let Some(oldest) = self.lru.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.total_vram_bytes = self.total_vram_bytes.saturating_sub(removed.slab_bytes);
            }
        }

        let weight_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kerf-kmdl-weight-slab"),
            contents: &upload_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let (geode_slot, geode_offsets_buffer) =
            if capsule.manifest.architecture == kerf_oracle::ModelArchitecture::Geode {
                match geode::build_geode_handle_cache(device, capsule, &f32_offsets) {
                    Some((slot, off_buf)) => (Some(slot), Some(off_buf)),
                    None => (None, None),
                }
            } else {
                (None, None)
            };
        let handle = Arc::new(GpuCapsuleHandle {
            digest_sha256: key,
            model_id: capsule.manifest.model_id.clone(),
            slab_bytes: needed,
            weight_buffer,
            f32_offsets,
            geode_slot,
            geode_offsets_buffer,
        });
        self.entries.insert(key, Arc::clone(&handle));
        self.lru.push_back(key);
        self.total_vram_bytes = self.total_vram_bytes.saturating_add(needed);
        self.cache_misses += 1;
        Ok(handle)
    }
}

fn activation_code(act: ActivationKind) -> u32 {
    match act {
        ActivationKind::Identity => 0,
        ActivationKind::Relu => 1,
        ActivationKind::Silu => 2,
        ActivationKind::Gelu => 3,
        ActivationKind::Tanh => 4,
    }
}

/// Rows and columns of workgroups that cover `elements`, 64 to a group and at most `most` to a row:
/// what `element` in `oracle_embedded.wgsl` counts through.
fn rows_of_groups(elements: u32, most: u32) -> (u32, u32) {
    let groups = elements.div_ceil(64).max(1);
    let rows = groups.div_ceil(most.max(1));
    (groups.div_ceil(rows), rows)
}

impl Gpu {
    fn dispatch_elements(&self, pass: &mut wgpu::ComputePass<'_>, elements: u32) {
        let most = self.device.limits().max_compute_workgroups_per_dimension;
        let (columns, rows) = rows_of_groups(elements, most);
        pass.dispatch_workgroups(columns, rows, 1);
    }

    /// Whether the device turned `what` down, which then runs on the CPU. Said once for each
    /// `what`: the caller asks again every iteration.
    fn turned_down(&self, what: &'static str, errors: [Option<wgpu::Error>; 2]) -> bool {
        static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
        let Some(error) = errors.into_iter().flatten().next() else {
            return self.failed.load(Ordering::Relaxed);
        };
        let mut said = SAID.lock().unwrap_or_else(PoisonError::into_inner);
        if !said.contains(&what) {
            said.push(what);
            eprintln!("kerf-gpu: {what} runs on the CPU: {error}");
        }
        true
    }

    fn oracle_kernels(&self) -> Option<&Kernels> {
        self.oracle
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(k) => Some(k),
                Err(error) => {
                    eprintln!("kerf-gpu: embedded oracle compute stays on CPU: {error}");
                    None
                }
            })
            .as_ref()
    }

    /// Ensure a `.kmdl` capsule's weight slab is cached in VRAM under `budget`.
    pub fn ensure_oracle_capsule(
        &self,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
    ) -> Result<Arc<GpuCapsuleHandle>, OracleDiagnostic> {
        let mut cache = self
            .oracle_weights
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache.upload_capsule_once(&self.device, capsule, budget)
    }

    /// Execute a Level-A symmetric $S^\top S$ 3D stencil preconditioner `.kmdl` capsule on the GPU
    /// using its cached VRAM weight slab in a single command submission.
    pub fn run_stencil_precond(
        &self,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
        spec: &LinearGridSpec,
        solid_mask: Option<&[u8]>,
        residual: &[f32],
    ) -> Option<Vec<f32>> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let kernels = self.oracle_kernels()?;
        let [nx, ny, nz] = spec.dims;
        let total = nx.checked_mul(ny)?.checked_mul(nz)?;
        if total == 0 || residual.len() != total {
            return None;
        }
        let handle = self.ensure_oracle_capsule(capsule, budget).ok()?;
        let w_offset_words = handle.word_offset("stencil_weights")?;

        let elements = u32::try_from(total).ok()?;
        let out_bytes = (total as u64).checked_mul(4)?;
        let use_mask = u32::from(solid_mask.is_some());
        let mask_words: Vec<u32> = match solid_mask {
            Some(m) if m.len() == total => m.iter().map(|&b| u32::from(b)).collect(),
            Some(_) => return None,
            None => vec![0u32; 1],
        };
        let uni = OracleUniforms {
            dims: [nx as u32, ny as u32, nz as u32, use_mask],
            shape: [0, 0, 0, 0],
            offsets: [w_offset_words, 0, 0, elements],
            params: [0.0; 4],
        };

        let (staging, sub) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

            let u_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-oracle-uni"),
                    contents: bytemuck::bytes_of(&uni),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let in_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-oracle-in"),
                    contents: bytemuck::cast_slice(residual),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let mask_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-oracle-mask"),
                    contents: bytemuck::cast_slice(&mask_words),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let scratch_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-oracle-scratch"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-oracle-out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kerf-oracle-stencil-bg"),
                layout: &kernels.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: in_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: handle.weight_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: mask_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: scratch_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-oracle-read"),
                size: out_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("kerf-oracle-stencil-enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kerf-oracle-stencil-a"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.stencil_half_a);
                pass.set_bind_group(0, &bg, &[]);
                self.dispatch_elements(&mut pass, elements);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kerf-oracle-stencil-b"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.stencil_half_b);
                pass.set_bind_group(0, &bg, &[]);
                self.dispatch_elements(&mut pass, elements);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, Some(out_bytes));
            let sub = self.queue.submit([enc.finish()]);
            let val_err = now(val_scope.pop());
            let oom_err = now(oom_scope.pop());
            if self.turned_down("a learned stencil", [val_err, oom_err]) {
                return None;
            }
            (staging, sub)
        };

        self.map_f32_buffer(&staging, sub, total)
    }
}

/// Parameters for dispatching one Level-B `OpGraph` dense linear + activation layer.
#[derive(Clone, Copy, Debug)]
pub struct OpGraphLinearParams<'a> {
    pub weight_name: &'a str,
    pub bias_name: Option<&'a str>,
    pub activation: ActivationKind,
    pub rows: usize,
}

impl Gpu {
    /// Execute one Level-B `OpGraph` dense linear + activation layer directly from a cached VRAM
    /// `.kmdl` weight slab.
    pub fn run_opgraph_linear_f32(
        &self,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
        params: OpGraphLinearParams<'_>,
        input: &[f32],
    ) -> Option<Vec<f32>> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let kernels = self.oracle_kernels()?;
        let w_spec = capsule.tensor_spec(params.weight_name).ok()?;
        if w_spec.shape.len() != 2 {
            return None;
        }
        let d_out = w_spec.shape[0] as usize;
        let d_in = w_spec.shape[1] as usize;
        if params.rows == 0
            || d_in == 0
            || d_out == 0
            || input.len() != params.rows.checked_mul(d_in)?
        {
            return None;
        }
        let handle = self.ensure_oracle_capsule(capsule, budget).ok()?;
        let w_off = handle.word_offset(params.weight_name)?;
        let (b_off, has_bias) = match params.bias_name {
            Some(bn) => (handle.word_offset(bn)?, 1u32),
            None => (0u32, 0u32),
        };
        let total = params.rows.checked_mul(d_out)?;
        let elements = u32::try_from(total).ok()?;
        let out_bytes = (total as u64).checked_mul(4)?;
        let uni = OracleUniforms {
            dims: [0; 4],
            shape: [
                params.rows as u32,
                d_in as u32,
                d_out as u32,
                activation_code(params.activation),
            ],
            offsets: [w_off, b_off, has_bias, elements],
            params: [0.0; 4],
        };

        let (staging, sub) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

            let u_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-oracle-lin-uni"),
                    contents: bytemuck::bytes_of(&uni),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let in_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-oracle-lin-in"),
                    contents: bytemuck::cast_slice(input),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let dummy_mask = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-oracle-lin-mask"),
                    contents: bytemuck::cast_slice(&[0u32; 1]),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let scratch_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-oracle-lin-scratch"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-oracle-lin-out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kerf-oracle-lin-bg"),
                layout: &kernels.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: in_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: handle.weight_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: dummy_mask.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: scratch_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-oracle-lin-read"),
                size: out_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("kerf-oracle-lin-enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kerf-oracle-lin-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.opgraph_linear_act);
                pass.set_bind_group(0, &bg, &[]);
                self.dispatch_elements(&mut pass, elements);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, Some(out_bytes));
            let sub = self.queue.submit([enc.finish()]);
            let val_err = now(val_scope.pop());
            let oom_err = now(oom_scope.pop());
            if self.turned_down("a learned layer", [val_err, oom_err]) {
                return None;
            }
            (staging, sub)
        };

        self.map_f32_buffer(&staging, sub, total)
    }
}

/// Deterministic CPU parity reference for `stencil_precond_half_a` + `stencil_precond_half_b`.
pub fn run_stencil_precond_cpu(
    capsule: &ModelCapsule,
    spec: &LinearGridSpec,
    solid_mask: Option<&[u8]>,
    residual: &[f32],
) -> Option<Vec<f32>> {
    let slot = kerf_oracle::CapsuleStencilPreconditioner::new(Arc::new(capsule.clone())).ok()?;
    let mut out = vec![0.0f32; residual.len()];
    kerf_oracle::LinearPreconditionerSlot::apply(&slot, spec, solid_mask, residual, &mut out)
        .ok()?;
    Some(out)
}

/// Deterministic CPU parity reference for `opgraph_linear_act`.
pub fn run_opgraph_linear_cpu(
    capsule: &ModelCapsule,
    params: OpGraphLinearParams<'_>,
    input: &[f32],
) -> Option<Vec<f32>> {
    let w_spec = capsule.tensor_spec(params.weight_name).ok()?;
    if w_spec.shape.len() != 2 {
        return None;
    }
    let d_out = w_spec.shape[0] as usize;
    let d_in = w_spec.shape[1] as usize;
    if input.len() != params.rows.checked_mul(d_in)? {
        return None;
    }
    let w = capsule.tensor_f32(params.weight_name).ok()?;
    let b = match params.bias_name {
        Some(bn) => Some(capsule.tensor_f32(bn).ok()?),
        None => None,
    };
    let mut out = vec![0.0f32; params.rows * d_out];
    for r in 0..params.rows {
        for o in 0..d_out {
            let mut acc = b.as_ref().map_or(0.0f32, |bv| bv[o]);
            for i in 0..d_in {
                acc += input[r * d_in + i] * w[o * d_in + i];
            }
            out[r * d_out + o] = params.activation.apply_f32(acc);
        }
    }
    Some(out)
}

/// Deterministic CPU parity reference matching [`Gpu::apply_geode_sgs_flux`].
pub fn apply_geode_sgs_flux_cpu(
    capsule: &ModelCapsule,
    u_bricks: &mut [[f32; 3]],
    edges: &[(u32, u32, [f32; 3], f32)],
    dt: f32,
    voxel_size: f32,
) -> Option<kerf_oracle::GeodeSgsReport> {
    let slot = kerf_oracle::CapsuleGeodeSlot::new(Arc::new(capsule.clone())).ok()?;
    slot.apply_sgs_flux(u_bricks, edges, dt, voxel_size)
}

/// Deterministic CPU parity reference matching [`Gpu::run_geode_step`].
pub fn run_geode_step_cpu(
    capsule: &ModelCapsule,
    input: &kerf_oracle::VariationalStepInput<'_>,
    memory: &mut kerf_oracle::VariationalStepMemory,
) -> Option<Vec<f32>> {
    let slot = kerf_oracle::CapsuleGeodeSlot::new(Arc::new(capsule.clone())).ok()?;
    let mut out = vec![0.0f32; input.q.len()];
    kerf_oracle::VariationalStepSlot::propose_delta_with_memory(&slot, input, memory, &mut out)
        .ok()?;
    Some(out)
}

/// Deterministic CPU parity reference matching [`Gpu::build_geode_spd_operator`].
pub fn run_geode_spd_operator_cpu(
    capsule: &ModelCapsule,
    input: &kerf_oracle::VariationalStepInput<'_>,
    memory: &mut kerf_oracle::VariationalStepMemory,
) -> Option<kerf_oracle::GeodeLinearOperator> {
    let slot = kerf_oracle::CapsuleGeodeSlot::new(Arc::new(capsule.clone())).ok()?;
    slot.build_spd_operator_with_memory(input, memory).ok()
}

/// Deterministic CPU parity reference matching [`Gpu::build_geode_spd_operator_from_graph`].
pub fn run_geode_spd_operator_from_graph_cpu(
    capsule: &ModelCapsule,
    graph: &kerf_oracle::GeodeSheafGraph,
    g_phys: &[[f32; 3]],
) -> Option<kerf_oracle::GeodeLinearOperator> {
    let slot = kerf_oracle::CapsuleGeodeSlot::new(Arc::new(capsule.clone())).ok()?;
    slot.build_spd_operator_from_graph(graph, g_phys).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_oracle::{EmbeddedSlotKind, ModelArchitecture, OpGraph, OpNode};
    use std::collections::BTreeMap;

    #[test]
    fn oracle_embedded_wgsl_translates_cleanly_to_opencl() {
        let count = written_for_opencl(ORACLE_EMBEDDED_WGSL)
            .expect("oracle_embedded.wgsl must translate to OpenCL C");
        assert_eq!(
            count, 15,
            "expected 15 compute kernels in oracle_embedded.wgsl (2 stencil + 6 OpGraph + 7 GEODE)"
        );
    }

    #[test]
    fn geode_wgsl_and_cpu_parity_with_f16_capsule() {
        let cap = kerf_oracle::build_geode_capsule(
            "kerf.gpu.test_geode",
            kerf_oracle::GeodeHyper::core(),
            true,
            2026,
        )
        .expect("build f16 geode capsule");
        let tris = vec![[0u32, 1, 2], [1, 3, 2]];
        let rest = vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
        ];
        let topo = kerf_oracle::GraphTopologyOwned::from_triangles(4, &tris, &rest, 500.0);
        let q = [
            0.0f32, 0.0, 0.0, 0.5, 0.05, 0.0, 0.0, 0.5, 0.02, 0.5, 0.45, -0.03,
        ];
        let q_tilde = [
            0.0f32, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 0.0,
        ];
        let inv_mass = [
            0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ];
        let grad = [
            0.0f32, 0.0, 0.0, 12.0, -4.0, 2.0, -3.0, 8.0, 1.5, 6.0, -9.0, 4.0,
        ];
        let input = kerf_oracle::VariationalStepInput {
            q: &q,
            q_tilde: &q_tilde,
            inv_mass: &inv_mass,
            grad: &grad,
            dt: 1.0 / 60.0,
            iteration: 1,
            topology: Some(topo.as_ref()),
            grad_history: &[],
            delta_history: &[],
            proposed_delta_history: &[],
            diag_hessian: None,
            fiber_kind: None,
        };
        let mut mem_cpu = kerf_oracle::VariationalStepMemory::default();
        let cpu = run_geode_step_cpu(&cap, &input, &mut mem_cpu).expect("geode cpu");
        assert_eq!(&cpu[0..3], &[0.0, 0.0, 0.0], "pinned vertex must stay 0");
        assert!(cpu.iter().all(|v| v.is_finite()));
        let descent: f64 = grad
            .iter()
            .zip(&cpu)
            .map(|(&g, &dq)| f64::from(g) * f64::from(dq))
            .sum();
        assert!(descent < 0.0, "GEODE must strictly descend: {descent}");

        if let Some(gpu) = Gpu::new() {
            let mut mem_gpu = kerf_oracle::VariationalStepMemory::default();
            if let Some(gpu_out) =
                gpu.run_geode_step(&cap, &ComputeBudget::default(), &input, &mut mem_gpu)
            {
                for (g, c) in gpu_out.iter().zip(&cpu) {
                    assert!(
                        (g - c).abs() < 1e-4,
                        "GPU vs CPU GEODE mismatch: gpu={g} cpu={c}"
                    );
                }
            }
        }
    }

    #[test]
    fn geode_gpu_parity_zero_steady_state_allocs_and_spd_operator_across_sizes() {
        use kerf_oracle::SpdOperator;

        let cap = kerf_oracle::build_geode_capsule(
            "kerf.gpu.test_geode_pool",
            kerf_oracle::GeodeHyper::core(),
            true,
            2027,
        )
        .expect("build f16 geode capsule");
        let budget = ComputeBudget::default();
        let gpu = Gpu::new();

        // Sweep 100v (10x10), 400v (20x20), and 1600v (40x40) meshes.
        for side in [10usize, 20, 40] {
            let n = side * side;
            let rest: Vec<[f64; 3]> = (0..n)
                .map(|v| [(v % side) as f64 * 0.05, 0.0, (v / side) as f64 * 0.05])
                .collect();
            let mut tris = Vec::new();
            for z in 0..side - 1 {
                for x in 0..side - 1 {
                    let v = (z * side + x) as u32;
                    let up = v + side as u32;
                    tris.extend([[v, v + 1, up], [v + 1, up + 1, up]]);
                }
            }
            let topo = kerf_oracle::GraphTopologyOwned::from_triangles(n, &tris, &rest, 400.0);
            let q_tilde: Vec<f32> = rest.iter().flatten().map(|&c| c as f32).collect();
            let q: Vec<f32> = (0..n * 3)
                .map(|i| q_tilde[i] + 0.01 * ((i as f32) * 0.37).sin())
                .collect();
            let grad: Vec<f32> = (0..n * 3)
                .map(|i| 4.0 * ((i as f32) * 0.61).cos())
                .collect();
            let inv_mass = vec![1.0f32; n * 3];
            let input = kerf_oracle::VariationalStepInput {
                q: &q,
                q_tilde: &q_tilde,
                inv_mass: &inv_mass,
                grad: &grad,
                dt: 1.0 / 60.0,
                iteration: 1,
                topology: Some(topo.as_ref()),
                grad_history: &[],
                delta_history: &[],
                proposed_delta_history: &[],
                diag_hessian: None,
                fiber_kind: None,
            };

            let mut mem_cpu_step = kerf_oracle::VariationalStepMemory::default();
            let cpu_dq = run_geode_step_cpu(&cap, &input, &mut mem_cpu_step).expect("cpu step");
            let mut mem_cpu_op = kerf_oracle::VariationalStepMemory::default();
            let cpu_op =
                run_geode_spd_operator_cpu(&cap, &input, &mut mem_cpu_op).expect("cpu spd op");

            if let Some(gpu) = gpu.as_ref() {
                // Warmup step on this mesh size (may grow high-water scratch buffers once).
                let mut mem_gpu_step = kerf_oracle::VariationalStepMemory::default();
                let gpu_dq = gpu
                    .run_geode_step(&cap, &budget, &input, &mut mem_gpu_step)
                    .expect("gpu step");
                let max_step_err = gpu_dq
                    .iter()
                    .zip(&cpu_dq)
                    .map(|(g, c)| (g - c).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_step_err < 1e-6,
                    "GEODE step GPU vs CPU parity exceeded 1e-6 on {n}v: {max_step_err:.3e}"
                );

                // Steady-state calls on same size must perform 0 buffer allocs, 0 bind-group builds,
                // and 0 weight-cache misses (0 CapsuleGeodeSlot::new calls).
                let stats_before = gpu.geode_scratch_stats().expect("scratch initialized");
                let misses_before = gpu
                    .oracle_weights
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .stats()
                    .2;

                let mut mem_gpu_step2 = kerf_oracle::VariationalStepMemory::default();
                let gpu_dq2 = gpu
                    .run_geode_step(&cap, &budget, &input, &mut mem_gpu_step2)
                    .expect("steady-state gpu step");
                assert_eq!(gpu_dq, gpu_dq2);

                let mut mem_gpu_op = kerf_oracle::VariationalStepMemory::default();
                let gpu_op = gpu
                    .build_geode_spd_operator(&cap, &budget, &input, &mut mem_gpu_op)
                    .expect("gpu spd op");

                let stats_after = gpu.geode_scratch_stats().expect("scratch present");
                let misses_after = gpu
                    .oracle_weights
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .stats()
                    .2;
                assert_eq!(
                    stats_after, stats_before,
                    "steady-state GEODE GPU steps must allocate 0 buffers and 0 bind groups on {n}v: before={stats_before:?} after={stats_after:?}"
                );
                assert_eq!(
                    misses_after, misses_before,
                    "steady-state GEODE GPU steps must reuse cached CapsuleGeodeSlot (0 cache misses)"
                );

                // Verify GPU-built SPD operator matches CPU-built SPD operator to < 1e-6.
                let x: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.29).sin()).collect();
                let mut y_cpu = vec![0.0; n * 3];
                let mut y_gpu = vec![0.0; n * 3];
                cpu_op.apply_spd(&x, &mut y_cpu).unwrap();
                gpu_op.apply_spd(&x, &mut y_gpu).unwrap();
                let max_op_err = y_gpu
                    .iter()
                    .zip(&y_cpu)
                    .map(|(g, c)| (g - c).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_op_err < 1e-6,
                    "GEODE SPD operator GPU vs CPU parity exceeded 1e-6 on {n}v: {max_op_err:.3e}"
                );
            }
        }
    }

    #[test]
    fn rows_of_groups_cover_every_element_within_the_limit() {
        for most in [1, 7, 65_535] {
            for elements in [1, 64, 65, 448, 449, 4_194_240, 4_194_241, 50_000_000] {
                let (columns, rows) = rows_of_groups(elements, most);
                assert!(columns <= most, "{elements} in rows of {most}");
                assert!(u64::from(columns) * u64::from(rows) * 64 >= u64::from(elements));
            }
        }
        assert_eq!(rows_of_groups(4_194_240, 65_535), (65_535, 1));
        assert_eq!(rows_of_groups(4_194_241, 65_535), (32_768, 2));
    }

    /// More elements than one row of workgroups holds (65,535 of 64) must still run on the GPU,
    /// the last of them included.
    #[test]
    fn a_mesh_past_one_row_of_workgroups_still_runs_on_the_gpu() {
        let Some(gpu) = Gpu::new() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };
        let cap = kerf_oracle::build_geode_capsule(
            "kerf.gpu.test_geode_wide",
            kerf_oracle::GeodeHyper::core(),
            true,
            11,
        )
        .expect("build geode capsule");
        // 215x215 grid => 137,816 undirected edges x 32 hidden = 4,410,112 elems (68,908 groups > 65,535).
        let (nx, nz) = (215usize, 215usize);
        let n = nx * nz;
        let rest: Vec<[f64; 3]> = (0..n)
            .map(|v| [(v % nx) as f64 * 0.05, 0.0, (v / nx) as f64 * 0.05])
            .collect();
        let mut tris = Vec::new();
        for z in 0..nz - 1 {
            for x in 0..nx - 1 {
                let v = (z * nx + x) as u32;
                let up = v + nx as u32;
                tris.extend([[v, v + 1, up], [v + 1, up + 1, up]]);
            }
        }
        let topo = kerf_oracle::GraphTopologyOwned::from_triangles(n, &tris, &rest, 250.0);
        let wave = |i: usize, k: f32| (i as f32 * k).sin();
        let q_tilde: Vec<f32> = rest.iter().flatten().map(|&c| c as f32).collect();
        let q: Vec<f32> = (0..n * 3)
            .map(|i| q_tilde[i] + 0.01 * wave(i, 0.37))
            .collect();
        let grad: Vec<f32> = (0..n * 3).map(|i| 5.0 * wave(i, 0.73)).collect();
        let inv_mass = vec![1.0f32; n * 3];
        let input = kerf_oracle::VariationalStepInput {
            q: &q,
            q_tilde: &q_tilde,
            inv_mass: &inv_mass,
            grad: &grad,
            dt: 1.0 / 60.0,
            iteration: 1,
            topology: Some(topo.as_ref()),
            grad_history: &[],
            delta_history: &[],
            proposed_delta_history: &[],
            diag_hessian: None,
            fiber_kind: None,
        };
        let mut mem_cpu = kerf_oracle::VariationalStepMemory::default();
        let mut mem_gpu = kerf_oracle::VariationalStepMemory::default();
        let cpu = run_geode_step_cpu(&cap, &input, &mut mem_cpu).expect("geode cpu");
        let gpu_out = gpu
            .run_geode_step(&cap, &ComputeBudget::default(), &input, &mut mem_gpu)
            .expect("the GPU must take a mesh this large");
        assert!(cpu[cpu.len() - 3..].iter().any(|v| v.abs() > 1e-6));
        let off = gpu_out
            .iter()
            .zip(&cpu)
            .map(|(g, c)| (g - c).abs())
            .fold(0.0f32, f32::max);
        assert!(off < 1e-4, "GPU and CPU part by {off}");
    }

    #[test]
    fn cpu_parity_matches_kmdl_stencil_and_opgraph_slots() {
        let cap = ModelCapsule::builder(
            "kerf.gpu.test_stencil",
            "1.0.0",
            EmbeddedSlotKind::LinearPreconditioner,
            ModelArchitecture::MultiStageStencilPrecondV1,
        )
        .add_tensor_f32("stencil_weights", vec![2], &[0.5, 0.08])
        .build()
        .expect("build stencil");
        let spec = LinearGridSpec {
            dims: [4, 4, 4],
            open_top: false,
        };
        let r: Vec<f32> = (0..64).map(|i| ((i % 7) as f32) - 3.0).collect();
        let z = run_stencil_precond_cpu(&cap, &spec, None, &r).expect("stencil cpu");
        let rz: f64 = r
            .iter()
            .zip(&z)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!(rz > 0.0);

        let graph = OpGraph {
            inputs: vec!["x".to_owned()],
            outputs: vec!["y".to_owned()],
            nodes: vec![OpNode::Linear {
                in_name: "x".to_owned(),
                weight: "w".to_owned(),
                bias: Some("b".to_owned()),
                out_name: "y".to_owned(),
                activation: ActivationKind::Silu,
            }],
        };
        let mlp = ModelCapsule::builder(
            "kerf.gpu.test_mlp",
            "1.0.0",
            EmbeddedSlotKind::FieldTransform,
            ModelArchitecture::OpGraphV1,
        )
        .with_op_graph(graph)
        .add_tensor_f32("w", vec![2, 3], &[0.5, -0.25, 1.0, -0.5, 0.75, 0.2])
        .add_tensor_f32("b", vec![2], &[0.1, -0.2])
        .build()
        .expect("build mlp");
        let x = [1.0f32, -2.0, 0.5, 0.25, 0.75, -1.0];
        let y_gpu_ref = run_opgraph_linear_cpu(
            &mlp,
            OpGraphLinearParams {
                weight_name: "w",
                bias_name: Some("b"),
                activation: ActivationKind::Silu,
                rows: 2,
            },
            &x,
        )
        .expect("linear cpu");
        let mut inp = BTreeMap::new();
        inp.insert("x".to_owned(), (&x[..], vec![2, 3]));
        let y_slot = mlp
            .manifest
            .op_graph
            .as_ref()
            .unwrap()
            .evaluate_f32(&mlp, &inp)
            .expect("opgraph eval");
        let (y_expected, _) = y_slot.get("y").unwrap();
        for (a, b) in y_gpu_ref.iter().zip(y_expected) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn geode_graph_spd_operator_gpu_and_cpu_parity() {
        use kerf_oracle::{
            GeodeSheafEdge, GeodeSheafGraph, SpdOperator, GEODE_EDGE_COUPLING,
            GEODE_FIBER_DEFORMABLE, GEODE_FIBER_RIGID_LINEAR,
        };

        let cap = kerf_oracle::build_geode_capsule(
            "kerf.gpu.test_geode_graph",
            kerf_oracle::GeodeHyper::nano(),
            true,
            2029,
        )
        .expect("build nano capsule");
        let n = 64usize;
        let fiber_kind: Vec<u8> = (0..n)
            .map(|i| {
                if i < 4 {
                    GEODE_FIBER_RIGID_LINEAR
                } else {
                    GEODE_FIBER_DEFORMABLE
                }
            })
            .collect();
        let d_mass: Vec<[f32; 9]> = (0..n)
            .map(|i| {
                let m = 1.0 + (i as f32) * 0.05;
                [m, 0.0, 0.0, 0.0, m, 0.0, 0.0, 0.0, m]
            })
            .collect();
        let d_phys: Vec<[f32; 9]> = d_mass
            .iter()
            .map(|m| {
                [
                    m[0] + 10.0,
                    0.0,
                    0.0,
                    0.0,
                    m[4] + 10.0,
                    0.0,
                    0.0,
                    0.0,
                    m[8] + 10.0,
                ]
            })
            .collect();
        let edges: Vec<GeodeSheafEdge> = (0..n - 1)
            .map(|i| GeodeSheafEdge {
                src: i as u32,
                dst: (i + 1) as u32,
                stiffness: 100.0,
                rest_len: 0.25,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.01,
                edge_kind: GEODE_EDGE_COUPLING,
                iso_ratio: 0.5,
            })
            .collect();
        let graph = GeodeSheafGraph {
            num_nodes: n,
            fiber_kind,
            free_mask: vec![true; n],
            d_phys,
            d_mass: Some(d_mass),
            stiff_ratio: vec![0.8; n],
            edges,
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: None,
            nullspace_zero_mean: None,
        };
        let g_phys: Vec<[f32; 3]> = (0..n)
            .map(|i| [((i as f32) * 0.4).sin(), ((i as f32) * 0.7).cos(), 0.2])
            .collect();

        let cpu_op =
            run_geode_spd_operator_from_graph_cpu(&cap, &graph, &g_phys).expect("cpu graph spd op");
        let x: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.23).sin()).collect();
        let mut y_cpu = vec![0.0; n * 3];
        cpu_op.apply_spd(&x, &mut y_cpu).unwrap();

        if let Some(gpu) = Gpu::new() {
            let gpu_op = gpu
                .build_geode_spd_operator_from_graph(
                    &cap,
                    &ComputeBudget::default(),
                    &graph,
                    &g_phys,
                )
                .expect("gpu graph spd op");
            let mut y_gpu = vec![0.0; n * 3];
            gpu_op.apply_spd(&x, &mut y_gpu).unwrap();
            let max_err = y_gpu
                .iter()
                .zip(&y_cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_err < 1e-5,
                "GPU vs CPU graph SPD operator mismatch: {max_err:.3e}"
            );
        }
    }

    #[test]
    fn geode_sgs_flux_gpu_matches_cpu_and_conserves_momentum() {
        let cap = kerf_oracle::build_geode_capsule(
            "kerf.gpu.test_geode_sgs",
            kerf_oracle::GeodeHyper::nano(),
            true,
            2033,
        )
        .expect("build nano capsule");
        let n = 27usize;
        let u_init: Vec<[f32; 3]> = (0..n)
            .map(|i| {
                let f = i as f32;
                [
                    (f * 0.7).sin() * 2.0,
                    (f * 0.5).cos() * 1.5,
                    ((f + 1.0) * 0.3).sin(),
                ]
            })
            .collect();
        let mut edges = Vec::new();
        for i in 0..n - 1 {
            edges.push((i as u32, (i + 1) as u32, [1.0, 0.0, 0.0], 0.25f32));
        }
        let mut u_cpu = u_init.clone();
        let rep_cpu = apply_geode_sgs_flux_cpu(&cap, &mut u_cpu, &edges, 0.016, 0.0625)
            .expect("cpu sgs flux");
        assert!(rep_cpu.momentum_drift < 1e-4);
        assert!(rep_cpu.ke_after <= rep_cpu.ke_before + 1e-4);
        if let Some(gpu) = Gpu::new() {
            let mut u_gpu = u_init;
            let rep_gpu = gpu
                .apply_geode_sgs_flux(
                    &cap,
                    &ComputeBudget::default(),
                    &mut u_gpu,
                    &edges,
                    0.016,
                    0.0625,
                )
                .expect("gpu sgs flux");
            assert!(rep_gpu.momentum_drift < 1e-4);
            assert!(rep_gpu.ke_after <= rep_gpu.ke_before + 1e-4);
            let max_diff = u_gpu
                .iter()
                .zip(&u_cpu)
                .flat_map(|(a, b)| {
                    [
                        (a[0] - b[0]).abs(),
                        (a[1] - b[1]).abs(),
                        (a[2] - b[2]).abs(),
                    ]
                })
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "GPU vs CPU GEODE SGS flux mismatch: {max_diff:.3e}"
            );
        }
    }
}
