//! Level-A GPU WGSL execution path for GEODE (`ModelArchitecture::Geode`).
//!
//! Unpacks FP16 `.kmdl` capsules into a 64-byte-aligned `f32` VRAM weight slab + cached CPU
//! [`CapsuleGeodeSlot`] + static offset table ONCE per SHA-256 digest (`DeviceWeightCache`),
//! reuses a high-water GPU scratch buffer pool & cached `BindGroup` (zero steady-state buffer or
//! bind-group allocations), and exposes both [`Gpu::run_geode_step`] and
//! [`Gpu::build_geode_spd_operator`] over one shared 6-pass GPU command submission.
//!
//! **Model-Centric Evolution Policy**: This GPU runner and `oracle_embedded.wgsl` track upstream
//! `geode` architecture changes. When GEODE adds new heads, feature widths, stalk grades, or
//! passes that break this mirror, adapt this Rust/WGSL code forward to the model — never pin or
//! restrict GEODE to fit existing GPU kernels.

use super::*;
use kerf_oracle::{
    CapsuleGeodeSlot, ComputeBudget, GeodeLinearOperator, GeodePreparedStep, GeodeSheafGraph,
    ModelCapsule, TensorDType, VariationalStepInput, VariationalStepMemory, KMDL_ALIGNMENT,
};
use std::collections::HashMap;
use std::sync::Arc;

/// High-water reusable GPU scratch buffers + cached `BindGroup` for Level-0 GEODE inference.
///
/// Steady-state ticks with equal or smaller mesh/edge counts perform 0 `create_buffer` calls and
/// 0 `create_bind_group` calls, writing only uniforms and packed Level-0 features via
/// `queue.write_buffer`.
pub(crate) struct GeodeGpuScratch {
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
    buffer_allocs: u64,
    bind_group_builds: u64,
}

#[inline]
fn grow_capacity(req: u64) -> u64 {
    req.max(64).checked_next_power_of_two().unwrap_or(req)
}

impl GeodeGpuScratch {
    fn new(device: &wgpu::Device, in_req: u64, scratch_req: u64, out_req: u64) -> Self {
        let in_cap = grow_capacity(in_req);
        let scratch_cap = grow_capacity(scratch_req);
        let out_cap = grow_capacity(out_req);
        let u_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerf-geode-uni"),
            size: std::mem::size_of::<OracleUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let in_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerf-geode-in"),
            size: in_cap,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scratch_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerf-geode-scratch"),
            size: scratch_cap,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerf-geode-out"),
            size: out_cap,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kerf-geode-read"),
            size: out_cap,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            u_buf,
            in_buf,
            in_cap,
            scratch_buf,
            scratch_cap,
            out_buf,
            out_cap,
            staging,
            staging_cap: out_cap,
            generation: 1,
            bind_group: None,
            buffer_allocs: 5,
            bind_group_builds: 0,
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
            self.buffer_allocs += 1;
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
            self.buffer_allocs += 1;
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
            self.buffer_allocs += 1;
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
            self.buffer_allocs += 1;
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
        handle: &GpuCapsuleHandle,
        off_buf: &wgpu::Buffer,
    ) -> Option<&wgpu::BindGroup> {
        let hit = self
            .bind_group
            .as_ref()
            .is_some_and(|(d, g, _)| *d == handle.digest_sha256 && *g == self.generation);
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
                        resource: handle.weight_buffer.as_entire_binding(),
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
            self.bind_group = Some((handle.digest_sha256, self.generation, bg));
            self.bind_group_builds += 1;
        }
        self.bind_group.as_ref().map(|(_, _, bg)| bg)
    }
}

/// Build a 64-byte-aligned `f32`-word weight slab and tensor word-offset table for GPU storage
/// binding, transparently unpacking `F16` tensors once at upload time for OpenCL/WebGPU parity.
pub(super) fn pack_gpu_weight_slab(
    capsule: &ModelCapsule,
) -> Option<(Vec<u8>, HashMap<String, u32>)> {
    let has_f16 = capsule
        .manifest
        .tensors
        .iter()
        .any(|t| t.dtype == TensorDType::F16);
    if !has_f16 {
        let mut offsets = HashMap::with_capacity(capsule.manifest.tensors.len());
        for spec in &capsule.manifest.tensors {
            offsets.insert(spec.name.clone(), u32::try_from(spec.byte_offset / 4).ok()?);
        }
        let slab = capsule.slab_bytes();
        let bytes = if slab.is_empty() {
            vec![0u8; 64]
        } else {
            slab.to_vec()
        };
        return Some((bytes, offsets));
    }

    let mut slab: Vec<u8> = Vec::new();
    let mut offsets = HashMap::with_capacity(capsule.manifest.tensors.len());
    for spec in &capsule.manifest.tensors {
        let rem = slab.len() % KMDL_ALIGNMENT;
        if rem != 0 {
            slab.resize(slab.len() + (KMDL_ALIGNMENT - rem), 0);
        }
        let word_off = u32::try_from(slab.len() / 4).ok()?;
        offsets.insert(spec.name.clone(), word_off);
        match spec.dtype {
            TensorDType::F16 | TensorDType::F32 => {
                let vals = capsule.tensor_f32(&spec.name).ok()?;
                slab.reserve(vals.len() * 4);
                for v in vals {
                    slab.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => {
                let raw = capsule.tensor_bytes(&spec.name).ok()?;
                slab.extend_from_slice(raw);
            }
        }
    }
    let rem = slab.len() % KMDL_ALIGNMENT;
    if rem != 0 {
        slab.resize(slab.len() + (KMDL_ALIGNMENT - rem), 0);
    }
    if slab.is_empty() {
        slab.resize(64, 0);
    }
    Some((slab, offsets))
}

/// Build the cached [`CapsuleGeodeSlot`] and static 22-word VRAM tensor offset buffer ONCE per
/// uploaded GEODE `.kmdl` capsule digest (including Track 6 `sgs_flux_head` when present).
pub(super) fn build_geode_handle_cache(
    device: &wgpu::Device,
    capsule: &ModelCapsule,
    f32_offsets: &HashMap<String, u32>,
) -> Option<(Arc<CapsuleGeodeSlot>, wgpu::Buffer)> {
    let slot = Arc::new(CapsuleGeodeSlot::new(Arc::new(capsule.clone())).ok()?);
    let hyper = slot.hyper();
    let off = |name: &str| -> Option<u32> { f32_offsets.get(name).copied() };
    let mut offset_table = [0u32; 22];
    offset_table[0] = off("edge_mlp.0.weight")?;
    offset_table[1] = off("edge_mlp.0.bias")?;
    offset_table[2] = off("edge_mlp.2.weight")?;
    offset_table[3] = off("edge_mlp.2.bias")?;
    offset_table[4] = off("edge_mlp.4.weight")?;
    offset_table[5] = off("edge_mlp.4.bias")?;
    offset_table[6] = off("node_enc.0.weight")?;
    offset_table[7] = off("node_enc.0.bias")?;
    offset_table[8] = off("node_enc.2.weight")?;
    offset_table[9] = off("node_enc.2.bias")?;
    offset_table[10] = off("spd_head.weight")?;
    offset_table[11] = off("spd_head.bias")?;
    if slot.has_momentum_head() {
        offset_table[12] = off("mom_head.weight")?;
        offset_table[13] = off("mom_head.bias")?;
    }
    if hyper.mem_dim > 0 {
        offset_table[14] = off("mem_gate.weight")?;
        offset_table[15] = off("mem_gate.bias")?;
        offset_table[16] = off("mem_cand.weight")?;
        offset_table[17] = off("mem_cand.bias")?;
    }
    if slot.has_sgs_flux_head() {
        offset_table[18] = off("sgs_flux_head.0.weight")?;
        offset_table[19] = off("sgs_flux_head.0.bias")?;
        offset_table[20] = off("sgs_flux_head.2.weight")?;
        offset_table[21] = off("sgs_flux_head.2.bias")?;
    }
    let off_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("kerf-geode-offs"),
        contents: bytemuck::cast_slice(&offset_table),
        usage: wgpu::BufferUsages::STORAGE,
    });
    Some((slot, off_buf))
}

struct GeodeLevel0Gpu {
    slot: Arc<CapsuleGeodeSlot>,
    prep: GeodePreparedStep,
    w_par: Vec<f32>,
    w_perp: Vec<f32>,
    w_prol: Vec<f32>,
    node_heads: Vec<f32>,
}

impl Gpu {
    /// Shared Level-0 GEODE GPU pass computing `(w_par_0, w_perp_0, node_heads_0)` from a prepared
    /// step in one pooled command submission with zero steady-state buffer allocations.
    fn run_geode_prepared_level0_gpu(
        &self,
        handle: &GpuCapsuleHandle,
        slot: Arc<CapsuleGeodeSlot>,
        prep: GeodePreparedStep,
    ) -> Option<GeodeLevel0Gpu> {
        let kernels = self.oracle_kernels()?;
        let off_buf = handle.geode_offsets_buffer.as_ref()?;
        let hyper = slot.hyper();

        let n_edges = prep.hierarchy.levels[0].edges.len();
        let n_nodes = prep.hierarchy.levels[0].num_nodes;
        let he = hyper.hidden_edge;
        let hn = hyper.hidden_node;
        let dm = hyper.mem_dim;

        let edge_eh = n_edges.checked_mul(he)?;
        let node_nh = n_nodes.checked_mul(hn)?;
        let scratch_floats = edge_eh.max(node_nh).checked_mul(2)?.max(4);
        u32::try_from(scratch_floats).ok()?;
        let node_in_off = prep.edge_feats_0.len();
        let node_out_off = n_edges.checked_mul(3)?;
        let out_stride = 10usize.checked_add(dm)?;
        let out_elems = node_out_off.checked_add(n_nodes.checked_mul(out_stride)?)?;
        u32::try_from(out_elems).ok()?;

        let mut packed_in = Vec::with_capacity(
            prep.edge_feats_0
                .len()
                .saturating_add(prep.node_inputs_0.len()),
        );
        packed_in.extend_from_slice(&prep.edge_feats_0);
        packed_in.extend_from_slice(&prep.node_inputs_0);
        if packed_in.is_empty() {
            packed_in.push(0.0);
        }

        let in_bytes = (packed_in.len() as u64).checked_mul(4)?;
        let scratch_bytes = (scratch_floats as u64).checked_mul(4)?;
        let out_bytes = (out_elems.max(1) as u64).checked_mul(4)?;
        let flags = u32::from(slot.edge_out_dim() >= 3 && hyper.use_smoothed_prolongation)
            | (u32::from(slot.spd_out_dim() >= 7) << 1)
            | (u32::from(slot.has_momentum_head()) << 2);
        let uni = OracleUniforms {
            dims: [n_edges as u32, he as u32, n_nodes as u32, hn as u32],
            shape: [
                dm as u32,
                u32::try_from(node_in_off).ok()?,
                u32::try_from(edge_eh).ok()?,
                u32::try_from(node_nh).ok()?,
            ],
            offsets: [
                u32::try_from(node_out_off).ok()?,
                hyper.edge_scalars as u32,
                hyper.node_scalars as u32,
                flags,
            ],
            params: [hyper.edge_gain_max, hyper.prol_gain_max, 0.0, 0.0],
        };

        // Lock ordering: `geode_scratch` -> `building` (released before poll/map) -> unmap -> drop.
        let mut pool_guard = self
            .geode_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let raw_out = {
            let scratch = match pool_guard.as_mut() {
                Some(s) => {
                    s.ensure_capacity(&self.device, in_bytes, scratch_bytes, out_bytes);
                    s
                }
                None => pool_guard.insert(GeodeGpuScratch::new(
                    &self.device,
                    in_bytes,
                    scratch_bytes,
                    out_bytes,
                )),
            };

            let sub = {
                let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
                let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

                self.queue
                    .write_buffer(&scratch.u_buf, 0, bytemuck::bytes_of(&uni));
                self.queue
                    .write_buffer(&scratch.in_buf, 0, bytemuck::cast_slice(&packed_in));
                let Some(bg) =
                    scratch.bind_group_for(&self.device, &kernels.layout, handle, off_buf)
                else {
                    let _ = now(val_scope.pop());
                    let _ = now(oom_scope.pop());
                    return None;
                };

                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("kerf-geode-enc"),
                    });
                if n_edges > 0 {
                    for (label, pipe, elems) in [
                        ("kerf-geode-edge-l1", &kernels.geode_edge_l1, edge_eh),
                        ("kerf-geode-edge-l2", &kernels.geode_edge_l2, edge_eh),
                        ("kerf-geode-edge-out", &kernels.geode_edge_out, n_edges),
                    ] {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some(label),
                            timestamp_writes: None,
                        });
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, bg, &[]);
                        self.dispatch_elements(&mut pass, elems as u32);
                    }
                }
                for (label, pipe, elems) in [
                    ("kerf-geode-node-l1", &kernels.geode_node_l1, node_nh),
                    ("kerf-geode-node-l2", &kernels.geode_node_l2, node_nh),
                    ("kerf-geode-node-heads", &kernels.geode_node_heads, n_nodes),
                ] {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(label),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, bg, &[]);
                    self.dispatch_elements(&mut pass, elems as u32);
                }
                enc.copy_buffer_to_buffer(
                    &scratch.out_buf,
                    0,
                    &scratch.staging,
                    0,
                    Some(out_bytes),
                );
                let sub = self.queue.submit([enc.finish()]);
                let val_err = now(val_scope.pop());
                let oom_err = now(oom_scope.pop());
                if self.turned_down("the GEODE descent step", [val_err, oom_err]) {
                    None
                } else {
                    Some(sub)
                }
            };

            let Some(sub) = sub else {
                *pool_guard = None;
                return None;
            };
            match self.map_f32_buffer(&scratch.staging, sub, out_elems) {
                Some(data) => data,
                None => {
                    // Drop scratch buffers so a failed/timed-out staging map is never reused.
                    *pool_guard = None;
                    return None;
                }
            }
        };
        drop(pool_guard);

        let mut w_par = Vec::with_capacity(n_edges);
        let mut w_perp = Vec::with_capacity(n_edges);
        let mut w_prol = Vec::with_capacity(n_edges);
        for e in 0..n_edges {
            w_par.push(raw_out[e * 3]);
            w_perp.push(raw_out[e * 3 + 1]);
            w_prol.push(raw_out[e * 3 + 2]);
        }
        let node_heads = raw_out[node_out_off..].to_vec();
        Some(GeodeLevel0Gpu {
            slot,
            prep,
            w_par,
            w_perp,
            w_prol,
            node_heads,
        })
    }

    fn run_geode_level0_gpu(
        &self,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
        input: &VariationalStepInput<'_>,
        memory: &mut VariationalStepMemory,
    ) -> Option<GeodeLevel0Gpu> {
        if self.failed.load(Ordering::Relaxed)
            || input.q.is_empty()
            || !input.q.len().is_multiple_of(3)
        {
            return None;
        }
        let handle = self.ensure_oracle_capsule(capsule, budget).ok()?;
        let slot = Arc::clone(handle.geode_slot.as_ref()?);
        let prep = slot.prepare_step_from_input(input, memory).ok()?;
        self.run_geode_prepared_level0_gpu(&handle, slot, prep)
    }

    /// Execute one Level-A GEODE (`ModelArchitecture::Geode`) step offloading Level-0 EdgeMLP,
    /// NodeMLP, SPD/Mom heads, and scalar GRU to GPU VRAM in one pooled command submission.
    pub fn run_geode_step(
        &self,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
        input: &VariationalStepInput<'_>,
        memory: &mut VariationalStepMemory,
    ) -> Option<Vec<f32>> {
        if self.failed.load(Ordering::Relaxed) || !input.q.len().is_multiple_of(3) {
            return None;
        }
        if input.q.is_empty() {
            return Some(Vec::new());
        }
        let lvl0 = self.run_geode_level0_gpu(capsule, budget, input, memory)?;
        let mut dq_out = vec![0.0f32; input.q.len()];
        lvl0.slot
            .finish_step_with_level0(
                lvl0.prep,
                (lvl0.w_par, lvl0.w_perp, lvl0.w_prol),
                &lvl0.node_heads,
                memory,
                &mut dq_out,
            )
            .ok()?;
        Some(dq_out)
    }

    /// Assemble the exact global SPD preconditioner [`GeodeLinearOperator`] by offloading Level-0
    /// EdgeMLP, NodeMLP, SPD/Mom heads, and scalar GRU to GPU VRAM without running a V-cycle.
    pub fn build_geode_spd_operator(
        &self,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
        input: &VariationalStepInput<'_>,
        memory: &mut VariationalStepMemory,
    ) -> Option<GeodeLinearOperator> {
        if self.failed.load(Ordering::Relaxed) || !input.q.len().is_multiple_of(3) {
            return None;
        }
        if input.q.is_empty() {
            let handle = self.ensure_oracle_capsule(capsule, budget).ok()?;
            return handle
                .geode_slot
                .as_ref()?
                .build_spd_operator_with_memory(input, memory)
                .ok();
        }
        let lvl0 = self.run_geode_level0_gpu(capsule, budget, input, memory)?;
        let (op, _) = lvl0
            .slot
            .finish_operator_with_level0(
                lvl0.prep,
                (lvl0.w_par, lvl0.w_perp, lvl0.w_prol),
                &lvl0.node_heads,
                memory,
            )
            .ok()?;
        Some(op)
    }

    /// Assemble the exact global SPD preconditioner [`GeodeLinearOperator`] directly from a
    /// multiphysics [`GeodeSheafGraph`] and per-node residual forces `g_phys`, offloading Level-0
    /// EdgeMLP + NodeMLP + GRU to GPU VRAM in one pooled command submission.
    pub fn build_geode_spd_operator_from_graph(
        &self,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
        graph: &GeodeSheafGraph,
        g_phys: &[[f32; 3]],
    ) -> Option<GeodeLinearOperator> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let handle = self.ensure_oracle_capsule(capsule, budget).ok()?;
        let slot = Arc::clone(handle.geode_slot.as_ref()?);
        if graph.num_nodes == 0 {
            return slot.build_spd_operator_from_graph(graph, g_phys).ok();
        }
        let prep = slot.prepare_step_from_graph(graph, g_phys).ok()?;
        let lvl0 = self.run_geode_prepared_level0_gpu(&handle, slot, prep)?;
        let mut mem = VariationalStepMemory::default();
        let (op, _) = lvl0
            .slot
            .finish_operator_with_level0(
                lvl0.prep,
                (lvl0.w_par, lvl0.w_perp, lvl0.w_prol),
                &lvl0.node_heads,
                &mut mem,
            )
            .ok()?;
        Some(op)
    }

    /// Execute GEODE 2.0 Track 6 GENERIC conservative SGS flux closure (`sgs_flux_head`) on GPU.
    pub fn apply_geode_sgs_flux(
        &self,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
        u_bricks: &mut [[f32; 3]],
        edges: &[(u32, u32, [f32; 3], f32)],
        dt: f32,
        voxel_size: f32,
    ) -> Option<kerf_oracle::GeodeSgsReport> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let handle = self.ensure_oracle_capsule(capsule, budget).ok()?;
        let slot = Arc::clone(handle.geode_slot.as_ref()?);
        if !slot.has_sgs_flux_head() {
            return None;
        }
        let n = u_bricks.len();
        let ke_before = 0.5
            * u_bricks
                .iter()
                .map(|u| {
                    f64::from(u[0]).powi(2) + f64::from(u[1]).powi(2) + f64::from(u[2]).powi(2)
                })
                .sum::<f64>() as f32;
        if n == 0 || edges.is_empty() || dt <= 0.0 {
            return Some(kerf_oracle::GeodeSgsReport {
                ke_before,
                ke_after: ke_before,
                momentum_drift: 0.0,
                max_shear_dt: 0.0,
                bkm_triggered: false,
            });
        }
        let kernels = self.oracle_kernels()?;
        let off_buf = handle.geode_offsets_buffer.as_ref()?;
        let h_sgs = capsule.tensor_f32("sgs_flux_head.0.bias").ok()?.len();
        if h_sgs == 0 {
            return None;
        }
        let mut norms: Vec<f32> = u_bricks
            .iter()
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .filter(|x| x.is_finite() && *x > 0.0)
            .collect();
        let u_scale = if norms.is_empty() {
            1e-6f32
        } else {
            norms.sort_by(|a, b| a.total_cmp(b));
            norms[norms.len() / 2].max(1e-6)
        };
        let min_h = voxel_size.max(1e-5);
        let n_edges = edges.len();
        let mut packed_in = Vec::with_capacity(n_edges * 5);
        let mut valid_edge = Vec::with_capacity(n_edges);
        let mut max_shear_dt = 0.0f32;
        for &(src, dst, dir, rest_len) in edges {
            let (u, v) = (src as usize, dst as usize);
            if u >= n || v >= n || u == v {
                packed_in.extend_from_slice(&[0.0; 5]);
                valid_edge.push(false);
                continue;
            }
            let du = [
                u_bricks[v][0] - u_bricks[u][0],
                u_bricks[v][1] - u_bricks[u][1],
                u_bricks[v][2] - u_bricks[u][2],
            ];
            let du2 = du[0] * du[0] + du[1] * du[1] + du[2] * du[2];
            let du_norm = (du2 + 1e-12).sqrt();
            let shear_dt = (du_norm / rest_len.max(min_h)) * dt;
            max_shear_dt = max_shear_dt.max(shear_dt);
            let du_hat = if du2 > 1e-24 {
                let inv = 1.0 / du2.sqrt();
                [du[0] * inv, du[1] * inv, du[2] * inv]
            } else {
                [0.0; 3]
            };
            let div_align = (du_hat[0] * dir[0] + du_hat[1] * dir[1] + du_hat[2] * dir[2])
                .abs()
                .clamp(0.0, 1.0);
            let shear_align = (1.0 - div_align * div_align).max(0.0).sqrt();
            let log_du = ((du_norm + 1e-8 * u_scale) / u_scale).ln().clamp(-8.0, 8.0);
            packed_in.extend_from_slice(&[
                log_du,
                shear_dt.clamp(0.0, 1e3).ln_1p(),
                div_align,
                shear_align,
                shear_dt.clamp(0.0, 10.0),
            ]);
            valid_edge.push(true);
        }
        let (in_bytes, out_bytes) = (
            (packed_in.len() as u64).checked_mul(4)?,
            (n_edges as u64).checked_mul(4)?,
        );
        let uni = OracleUniforms {
            dims: [u32::try_from(n_edges).ok()?, h_sgs as u32, 0, 0],
            shape: [0; 4],
            offsets: [0; 4],
            params: [0.0; 4],
        };
        let mut pool_guard = self
            .geode_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let c_raw = {
            let scratch = match pool_guard.as_mut() {
                Some(s) => {
                    s.ensure_capacity(&self.device, in_bytes, 64, out_bytes);
                    s
                }
                None => {
                    pool_guard.insert(GeodeGpuScratch::new(&self.device, in_bytes, 64, out_bytes))
                }
            };
            let sub = {
                let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
                let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
                let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
                self.queue
                    .write_buffer(&scratch.u_buf, 0, bytemuck::bytes_of(&uni));
                self.queue
                    .write_buffer(&scratch.in_buf, 0, bytemuck::cast_slice(&packed_in));
                let Some(bg) =
                    scratch.bind_group_for(&self.device, &kernels.layout, &handle, off_buf)
                else {
                    let _ = (now(val_scope.pop()), now(oom_scope.pop()));
                    return None;
                };
                let mut enc = self
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("kerf-geode-sgs-enc"),
                    });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("kerf-geode-sgs-edges"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&kernels.geode_sgs_edge_coeffs);
                    pass.set_bind_group(0, bg, &[]);
                    self.dispatch_elements(&mut pass, n_edges as u32);
                }
                enc.copy_buffer_to_buffer(
                    &scratch.out_buf,
                    0,
                    &scratch.staging,
                    0,
                    Some(out_bytes),
                );
                let sub = self.queue.submit([enc.finish()]);
                if self.turned_down(
                    "the GEODE SGS flux step",
                    [now(val_scope.pop()), now(oom_scope.pop())],
                ) {
                    None
                } else {
                    Some(sub)
                }
            };
            let Some(sub) = sub else {
                *pool_guard = None;
                return None;
            };
            match self.map_f32_buffer(&scratch.staging, sub, n_edges) {
                Some(data) => data,
                None => {
                    *pool_guard = None;
                    return None;
                }
            }
        };
        drop(pool_guard);
        let mut deg_c = vec![0.0f32; n];
        for (idx, &(src, dst, _, _)) in edges.iter().enumerate() {
            if valid_edge[idx] {
                let c = c_raw[idx].max(0.0);
                deg_c[src as usize] += c;
                deg_c[dst as usize] += c;
            }
        }
        let mut delta = vec![[0.0f32; 3]; n];
        for (idx, &(src, dst, _, _)) in edges.iter().enumerate() {
            if !valid_edge[idx] {
                continue;
            }
            let (u, v) = (src as usize, dst as usize);
            let c_safe = c_raw[idx].max(0.0) * (0.95 / deg_c[u].max(deg_c[v]).max(0.95));
            for a in 0..3 {
                let f = c_safe * (u_bricks[v][a] - u_bricks[u][a]);
                delta[u][a] += f;
                delta[v][a] -= f;
            }
        }
        let (mut mom, mut ke_after) = ([0.0f64; 3], 0.0f64);
        for i in 0..n {
            for a in 0..3 {
                mom[a] += f64::from(delta[i][a]);
                u_bricks[i][a] += delta[i][a];
                ke_after += f64::from(u_bricks[i][a]) * f64::from(u_bricks[i][a]);
            }
        }
        Some(kerf_oracle::GeodeSgsReport {
            ke_before,
            ke_after: (0.5 * ke_after) as f32,
            momentum_drift: (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt() as f32,
            max_shear_dt,
            bkm_triggered: max_shear_dt > 0.8,
        })
    }

    #[cfg(test)]
    pub(crate) fn geode_scratch_stats(&self) -> Option<(u64, u64)> {
        let guard = self
            .geode_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard
            .as_ref()
            .map(|s| (s.buffer_allocs, s.bind_group_builds))
    }
}
