//! Level-A GPU WGSL execution path for GEODE v3 (`ModelArchitecture::GeodeV3`).
//!
//! Unpacks FP16 `.kmdl` capsules into a 64-byte-aligned `f32` VRAM weight slab ONCE per SHA-256
//! digest (`DeviceWeightCache`), executes Level-0 EdgeMLP + NodeMLP + SPD/Mom heads + scalar GRU
//! in one 6-pass GPU command submission over the shared 5-storage-buffer bind group, and finishes
//! the coarse Galerkin AMG levels + closed-form strict descent projection with bit-parity fallback.

use super::*;
use kerf_oracle::{
    CapsuleGeodeSlot, ComputeBudget, ModelCapsule, TensorDType, VariationalStepInput,
    VariationalStepMemory, VariationalStepSlot, KMDL_ALIGNMENT,
};
use std::collections::HashMap;
use std::sync::Arc;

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

impl Gpu {
    /// Execute one Level-A GEODE v3 (`ModelArchitecture::GeodeV3`) step offloading Level-0 EdgeMLP,
    /// NodeMLP, SPD/Mom heads, and scalar GRU to GPU VRAM in one command submission.
    pub fn run_geode_v3_step(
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
        let kernels = self.oracle_kernels()?;
        let slot = CapsuleGeodeSlot::new(Arc::new(capsule.clone())).ok()?;
        let hyper = slot.hyper();
        let handle = self.ensure_oracle_capsule(capsule, budget).ok()?;

        let off = |name: &str| -> Option<u32> { handle.f32_offsets.get(name).copied() };
        let mut offset_table = [0u32; 18];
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
        offset_table[12] = off("mom_head.weight")?;
        offset_table[13] = off("mom_head.bias")?;
        if hyper.mem_dim > 0 {
            offset_table[14] = off("mem_gate.weight")?;
            offset_table[15] = off("mem_gate.bias")?;
            offset_table[16] = off("mem_cand.weight")?;
            offset_table[17] = off("mem_cand.bias")?;
        }

        let prep = slot.prepare_step_from_input(input, memory).ok()?;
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
        let node_out_off = n_edges.checked_mul(2)?;
        let out_stride = 9usize.checked_add(dm)?;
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

        let scratch_bytes = (scratch_floats as u64).checked_mul(4)?;
        let out_bytes = (out_elems.max(1) as u64).checked_mul(4)?;
        let uni = OracleUniforms {
            dims: [n_edges as u32, he as u32, n_nodes as u32, hn as u32],
            shape: [
                dm as u32,
                u32::try_from(node_in_off).ok()?,
                u32::try_from(edge_eh).ok()?,
                u32::try_from(node_nh).ok()?,
            ],
            offsets: [u32::try_from(node_out_off).ok()?, 0, 0, 0],
            params: [hyper.edge_gain_max, 0.0, 0.0, 0.0],
        };

        let (staging, sub) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

            let u_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-geode-uni"),
                    contents: bytemuck::bytes_of(&uni),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let in_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-geode-in"),
                    contents: bytemuck::cast_slice(&packed_in),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let off_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-geode-offs"),
                    contents: bytemuck::cast_slice(&offset_table),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let scratch_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-scratch"),
                size: scratch_bytes.max(16),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-geode-out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kerf-geode-bg"),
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
                        resource: off_buf.as_entire_binding(),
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
                label: Some("kerf-geode-read"),
                size: out_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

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
                    pass.set_bind_group(0, &bg, &[]);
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
                pass.set_bind_group(0, &bg, &[]);
                self.dispatch_elements(&mut pass, elems as u32);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, Some(out_bytes));
            let sub = self.queue.submit([enc.finish()]);
            let val_err = now(val_scope.pop());
            let oom_err = now(oom_scope.pop());
            if self.turned_down("the GEODE v3 descent step", [val_err, oom_err]) {
                return None;
            }
            (staging, sub)
        };

        let raw_out = self.map_f32_buffer(&staging, sub, out_elems)?;
        let mut w_par = Vec::with_capacity(n_edges);
        let mut w_perp = Vec::with_capacity(n_edges);
        for e in 0..n_edges {
            w_par.push(raw_out[e * 2]);
            w_perp.push(raw_out[e * 2 + 1]);
        }
        let node_heads = &raw_out[node_out_off..];
        let mut dq_out = vec![0.0f32; input.q.len()];
        slot.finish_step_with_level0(prep, w_par, w_perp, node_heads, memory, &mut dq_out)
            .ok()?;
        Some(dq_out)
    }
}

/// Deterministic CPU parity reference matching [`Gpu::run_geode_v3_step`].
pub fn run_geode_v3_step_cpu(
    capsule: &ModelCapsule,
    input: &VariationalStepInput<'_>,
    memory: &mut VariationalStepMemory,
) -> Option<Vec<f32>> {
    let slot = CapsuleGeodeSlot::new(Arc::new(capsule.clone())).ok()?;
    let mut out = vec![0.0f32; input.q.len()];
    slot.propose_delta_with_memory(input, memory, &mut out)
        .ok()?;
    Some(out)
}
