//! Level-B multi-layer declarative [`OpGraph`] GPU executor (`oracle_embedded.wgsl`).
//!
//! Compiles and dispatches arbitrary validated `.kmdl` SSA [`OpGraph`] DAGs (`Linear`,
//! `ResidualAdd`, `ElementwiseMul`, `ScaleBias`, `LayerNorm`, `Stencil3d7pt`) directly against
//! VRAM-resident `.kmdl` weight slabs in a **single GPU command submission** with zero
//! intermediate host readbacks and 100% OpenCL-C portability.

use super::super::*;
use super::{activation_code, GpuCapsuleHandle, OracleUniforms};
use kerf_oracle::{ComputeBudget, ModelCapsule, OpNode, TensorF32InputMap, TensorF32Map};
use std::collections::BTreeMap;

struct NodeDispatch {
    label: &'static str,
    pipeline_kind: OpPipeKind,
    uni: OracleUniforms,
    in_a: String,
    in_b: Option<String>,
    out_name: String,
    elements: u32,
}

#[derive(Clone, Copy)]
enum OpPipeKind {
    Linear,
    ResidualAdd,
    ElemMul,
    ScaleBias,
    LayerNorm,
    Stencil3d7pt,
}

fn off_words(handle: &GpuCapsuleHandle, name: &str) -> Option<u32> {
    handle.word_offset(name)
}

type OpGraphPlan = (BTreeMap<String, Vec<usize>>, Vec<NodeDispatch>);

fn plan_opgraph(
    capsule: &ModelCapsule,
    handle: &GpuCapsuleHandle,
    inputs: &TensorF32InputMap<'_>,
) -> Option<OpGraphPlan> {
    let graph = capsule.manifest.op_graph.as_ref()?;
    let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for req in &graph.inputs {
        let (slice, shape) = inputs.get(req)?;
        let expected: usize = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
        if slice.len() != expected || expected == 0 {
            return None;
        }
        shapes.insert(req.clone(), shape.clone());
    }

    let mut plan = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        match node {
            OpNode::Linear {
                in_name,
                weight,
                bias,
                out_name,
                activation,
            } => {
                let in_shape = shapes.get(in_name)?.clone();
                let w_spec = capsule.tensor_spec(weight).ok()?;
                if w_spec.shape.len() != 2 || in_shape.is_empty() {
                    return None;
                }
                let d_out = w_spec.shape[0] as usize;
                let d_in = w_spec.shape[1] as usize;
                let last = *in_shape.last()?;
                if last != d_in || d_in == 0 || d_out == 0 {
                    return None;
                }
                let in_elems: usize = in_shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
                let rows = in_elems / d_in;
                let total = rows.checked_mul(d_out)?;
                let mut out_shape = in_shape;
                *out_shape.last_mut()? = d_out;
                let (b_off, has_bias) = match bias {
                    Some(bn) => (off_words(handle, bn)?, 1u32),
                    None => (0u32, 0u32),
                };
                plan.push(NodeDispatch {
                    label: "kerf-opg-linear",
                    pipeline_kind: OpPipeKind::Linear,
                    uni: OracleUniforms {
                        dims: [0; 4],
                        shape: [
                            u32::try_from(rows).ok()?,
                            u32::try_from(d_in).ok()?,
                            u32::try_from(d_out).ok()?,
                            activation_code(*activation),
                        ],
                        offsets: [
                            off_words(handle, weight)?,
                            b_off,
                            has_bias,
                            u32::try_from(total).ok()?,
                        ],
                        params: [0.0; 4],
                    },
                    in_a: in_name.clone(),
                    in_b: None,
                    out_name: out_name.clone(),
                    elements: u32::try_from(total).ok()?,
                });
                shapes.insert(out_name.clone(), out_shape);
            }
            OpNode::ResidualAdd {
                a,
                b,
                scale_b,
                out_name,
            } => {
                let sa = shapes.get(a)?.clone();
                if shapes.get(b)? != &sa {
                    return None;
                }
                let total: usize = sa.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
                let self_rhs = u32::from(a == b);
                plan.push(NodeDispatch {
                    label: "kerf-opg-resadd",
                    pipeline_kind: OpPipeKind::ResidualAdd,
                    uni: OracleUniforms {
                        dims: [0, 0, 0, self_rhs],
                        shape: [0; 4],
                        offsets: [0, 0, 0, u32::try_from(total).ok()?],
                        params: [*scale_b, 0.0, 0.0, 0.0],
                    },
                    in_a: a.clone(),
                    in_b: (a != b).then(|| b.clone()),
                    out_name: out_name.clone(),
                    elements: u32::try_from(total).ok()?,
                });
                shapes.insert(out_name.clone(), sa);
            }
            OpNode::ElementwiseMul { a, b, out_name } => {
                let sa = shapes.get(a)?.clone();
                if shapes.get(b)? != &sa {
                    return None;
                }
                let total: usize = sa.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
                let self_rhs = u32::from(a == b);
                plan.push(NodeDispatch {
                    label: "kerf-opg-mul",
                    pipeline_kind: OpPipeKind::ElemMul,
                    uni: OracleUniforms {
                        dims: [0, 0, 0, self_rhs],
                        shape: [0; 4],
                        offsets: [0, 0, 0, u32::try_from(total).ok()?],
                        params: [0.0; 4],
                    },
                    in_a: a.clone(),
                    in_b: (a != b).then(|| b.clone()),
                    out_name: out_name.clone(),
                    elements: u32::try_from(total).ok()?,
                });
                shapes.insert(out_name.clone(), sa);
            }
            OpNode::ScaleBias {
                in_name,
                scale,
                bias,
                out_name,
            } => {
                let s = shapes.get(in_name)?.clone();
                let total: usize = s.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
                plan.push(NodeDispatch {
                    label: "kerf-opg-scale",
                    pipeline_kind: OpPipeKind::ScaleBias,
                    uni: OracleUniforms {
                        dims: [0; 4],
                        shape: [0; 4],
                        offsets: [0, 0, 0, u32::try_from(total).ok()?],
                        params: [*scale, *bias, 0.0, 0.0],
                    },
                    in_a: in_name.clone(),
                    in_b: None,
                    out_name: out_name.clone(),
                    elements: u32::try_from(total).ok()?,
                });
                shapes.insert(out_name.clone(), s);
            }
            OpNode::LayerNorm {
                in_name,
                gamma,
                beta,
                eps,
                out_name,
            } => {
                let s = shapes.get(in_name)?.clone();
                let d = *s.last()?;
                let total: usize = s.iter().try_fold(1usize, |acc, &x| acc.checked_mul(x))?;
                if d == 0 {
                    return None;
                }
                let rows = total / d;
                let (g_off, g_bit) = match gamma {
                    Some(gn) => (off_words(handle, gn)?, 1u32),
                    None => (0u32, 0u32),
                };
                let (b_off, b_bit) = match beta {
                    Some(bn) => (off_words(handle, bn)?, 2u32),
                    None => (0u32, 0u32),
                };
                plan.push(NodeDispatch {
                    label: "kerf-opg-ln",
                    pipeline_kind: OpPipeKind::LayerNorm,
                    uni: OracleUniforms {
                        dims: [0; 4],
                        shape: [u32::try_from(rows).ok()?, u32::try_from(d).ok()?, 0, 0],
                        offsets: [g_off, b_off, g_bit | b_bit, u32::try_from(total).ok()?],
                        params: [*eps, 0.0, 0.0, 0.0],
                    },
                    in_a: in_name.clone(),
                    in_b: None,
                    out_name: out_name.clone(),
                    elements: u32::try_from(rows).ok()?,
                });
                shapes.insert(out_name.clone(), s);
            }
            OpNode::Stencil3d7pt {
                in_name,
                weight,
                out_name,
            } => {
                let s = shapes.get(in_name)?.clone();
                if s.len() != 3 {
                    return None;
                }
                let [nx, ny, nz] = [s[0], s[1], s[2]];
                let total = nx.checked_mul(ny)?.checked_mul(nz)?;
                plan.push(NodeDispatch {
                    label: "kerf-opg-stencil",
                    pipeline_kind: OpPipeKind::Stencil3d7pt,
                    uni: OracleUniforms {
                        dims: [
                            u32::try_from(nx).ok()?,
                            u32::try_from(ny).ok()?,
                            u32::try_from(nz).ok()?,
                            0,
                        ],
                        shape: [0; 4],
                        offsets: [
                            off_words(handle, weight)?,
                            0,
                            0,
                            u32::try_from(total).ok()?,
                        ],
                        params: [0.0; 4],
                    },
                    in_a: in_name.clone(),
                    in_b: None,
                    out_name: out_name.clone(),
                    elements: u32::try_from(total).ok()?,
                });
                shapes.insert(out_name.clone(), s);
            }
        }
    }
    Some((shapes, plan))
}

impl Gpu {
    /// Execute a full multi-layer Level-B [`kerf_oracle::OpGraph`] `.kmdl` capsule on the GPU in
    /// one single command submission against its SHA-256 VRAM-cached weight slab.
    pub fn run_opgraph(
        &self,
        capsule: &ModelCapsule,
        budget: &ComputeBudget,
        inputs: &TensorF32InputMap<'_>,
    ) -> Option<TensorF32Map> {
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        let graph = capsule.manifest.op_graph.as_ref()?;
        let kernels = self.oracle_kernels()?;
        let handle = self.ensure_oracle_capsule(capsule, budget).ok()?;
        let (shapes, plan) = plan_opgraph(capsule, &handle, inputs)?;

        let (readbacks, sub) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

            let dummy_mask = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-opg-mask-dummy"),
                    contents: bytemuck::cast_slice(&[0u32; 4]),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let dummy_rhs = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-opg-rhs-dummy"),
                    contents: bytemuck::cast_slice(&[0.0f32; 4]),
                    usage: wgpu::BufferUsages::STORAGE,
                });

            let mut bufs: BTreeMap<String, wgpu::Buffer> = BTreeMap::new();
            for inp in &graph.inputs {
                let (data, _) = inputs.get(inp)?;
                let b = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("kerf-opg-in"),
                        contents: bytemuck::cast_slice(data),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    });
                bufs.insert(inp.clone(), b);
            }
            for step in &plan {
                let elems: usize = shapes
                    .get(&step.out_name)?
                    .iter()
                    .try_fold(1usize, |a, &d| a.checked_mul(d))?;
                let bytes = (elems as u64).checked_mul(4)?;
                let b = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("kerf-opg-tensor"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                bufs.insert(step.out_name.clone(), b);
            }

            let mut uni_bufs = Vec::with_capacity(plan.len());
            let mut bgs = Vec::with_capacity(plan.len());
            for step in &plan {
                let u_buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("kerf-opg-uni"),
                        contents: bytemuck::bytes_of(&step.uni),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let in_a_buf = bufs.get(&step.in_a)?;
                let rhs_buf = match &step.in_b {
                    Some(name) => bufs.get(name)?,
                    None => &dummy_rhs,
                };
                let out_buf = bufs.get(&step.out_name)?;
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("kerf-opg-bg"),
                    layout: &kernels.layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: in_a_buf.as_entire_binding(),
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
                            resource: rhs_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: out_buf.as_entire_binding(),
                        },
                    ],
                });
                uni_bufs.push(u_buf);
                bgs.push(bg);
            }

            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("kerf-opg-enc"),
                });
            for (step, bg) in plan.iter().zip(bgs.iter()) {
                let pipe = match step.pipeline_kind {
                    OpPipeKind::Linear => &kernels.opgraph_linear_act,
                    OpPipeKind::ResidualAdd => &kernels.opgraph_residual_add,
                    OpPipeKind::ElemMul => &kernels.opgraph_elem_mul,
                    OpPipeKind::ScaleBias => &kernels.opgraph_scale_bias,
                    OpPipeKind::LayerNorm => &kernels.opgraph_layer_norm,
                    OpPipeKind::Stencil3d7pt => &kernels.opgraph_stencil_3d_7pt,
                };
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(step.label),
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, bg, &[]);
                self.dispatch_elements(&mut pass, step.elements);
            }

            let mut readbacks = Vec::with_capacity(graph.outputs.len());
            for out_name in &graph.outputs {
                let shape = shapes.get(out_name)?.clone();
                let elems: usize = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
                let bytes = (elems as u64).checked_mul(4)?;
                let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("kerf-opg-read"),
                    size: bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                enc.copy_buffer_to_buffer(bufs.get(out_name)?, 0, &staging, 0, Some(bytes));
                readbacks.push((out_name.clone(), shape, elems, staging));
            }
            let _keep_unis = uni_bufs;
            let sub = self.queue.submit([enc.finish()]);
            let refusals = [now(val.pop()), now(oom.pop())];
            if self.turned_down("a learned graph", refusals) {
                return None;
            }
            (readbacks, sub)
        };

        let mut out_map = TensorF32Map::new();
        for (name, shape, elems, staging) in readbacks {
            let vals = self.map_f32_buffer(&staging, sub.clone(), elems)?;
            out_map.insert(name, (vals, shape));
        }
        Some(out_map)
    }
}

/// Deterministic CPU parity reference executing a full Level-B [`kerf_oracle::OpGraph`] capsule.
pub fn run_opgraph_cpu(
    capsule: &ModelCapsule,
    inputs: &TensorF32InputMap<'_>,
) -> Option<TensorF32Map> {
    let graph = capsule.manifest.op_graph.as_ref()?;
    graph.evaluate_f32(capsule, inputs).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_oracle::{ActivationKind, EmbeddedSlotKind, ModelArchitecture, OpGraph};

    #[test]
    fn opgraph_multi_layer_residual_mlp_and_stencil_cpu_gpu_parity() {
        let graph = OpGraph {
            inputs: vec!["x".to_owned()],
            outputs: vec!["y".to_owned()],
            nodes: vec![
                OpNode::Linear {
                    in_name: "x".to_owned(),
                    weight: "w1".to_owned(),
                    bias: Some("b1".to_owned()),
                    out_name: "h1".to_owned(),
                    activation: ActivationKind::Silu,
                },
                OpNode::LayerNorm {
                    in_name: "h1".to_owned(),
                    gamma: Some("ln_g".to_owned()),
                    beta: Some("ln_b".to_owned()),
                    eps: 1e-5,
                    out_name: "h1n".to_owned(),
                },
                OpNode::ElementwiseMul {
                    a: "h1n".to_owned(),
                    b: "h1n".to_owned(),
                    out_name: "h1sq".to_owned(),
                },
                OpNode::ResidualAdd {
                    a: "h1n".to_owned(),
                    b: "h1sq".to_owned(),
                    scale_b: 0.25,
                    out_name: "h1r".to_owned(),
                },
                OpNode::Linear {
                    in_name: "h1r".to_owned(),
                    weight: "w2".to_owned(),
                    bias: None,
                    out_name: "raw".to_owned(),
                    activation: ActivationKind::Gelu,
                },
                OpNode::ScaleBias {
                    in_name: "raw".to_owned(),
                    scale: 1.5,
                    bias: -0.2,
                    out_name: "y".to_owned(),
                },
            ],
        };
        let cap = ModelCapsule::builder(
            "kerf.test.opgraph_multilayer",
            "1.0.0",
            EmbeddedSlotKind::FieldTransform,
            ModelArchitecture::OpGraphV1,
        )
        .add_tensor_f32(
            "w1",
            vec![4, 3],
            &[
                0.5, -0.3, 0.8, -0.2, 0.7, 0.4, 0.9, 0.1, -0.6, -0.4, -0.5, 0.3,
            ],
        )
        .add_tensor_f32("b1", vec![4], &[0.1, -0.2, 0.05, 0.3])
        .add_tensor_f32("ln_g", vec![4], &[1.1, 0.9, 1.05, 0.95])
        .add_tensor_f32("ln_b", vec![4], &[0.02, -0.01, 0.03, 0.0])
        .add_tensor_f32(
            "w2",
            vec![2, 4],
            &[0.6, -0.4, 0.3, 0.5, -0.7, 0.2, 0.8, -0.1],
        )
        .with_op_graph(graph)
        .build()
        .expect("build multi-layer opgraph capsule");

        let x = [0.4f32, -1.2, 0.7, 1.1, 0.2, -0.5, -0.8, 0.9, 1.5];
        let mut inputs = TensorF32InputMap::new();
        inputs.insert("x".to_owned(), (&x[..], vec![3, 3]));
        let cpu_out = run_opgraph_cpu(&cap, &inputs).expect("cpu opgraph");
        let (y_cpu, y_shape) = cpu_out.get("y").expect("y output");
        assert_eq!(y_shape, &vec![3, 2]);
        assert!(y_cpu.iter().all(|v| v.is_finite()));

        if let Some(gpu) = crate::shared() {
            let gpu_out = gpu
                .run_opgraph(&cap, &ComputeBudget::default(), &inputs)
                .expect("gpu opgraph");
            let (y_gpu, gpu_shape) = gpu_out.get("y").expect("gpu y");
            assert_eq!(gpu_shape, y_shape);
            let max_err = y_cpu
                .iter()
                .zip(y_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "OpGraph GPU vs CPU max_err={max_err}");
        }
    }

    /// 162^3 is more than one row of workgroups holds (65,535 of 64).
    #[test]
    fn a_grid_past_one_row_of_workgroups_still_runs_on_the_gpu() {
        let Some(gpu) = crate::shared() else {
            eprintln!("no GPU: nothing to compare");
            return;
        };
        let graph = OpGraph {
            inputs: vec!["x".to_owned()],
            outputs: vec!["y".to_owned()],
            nodes: vec![
                OpNode::Stencil3d7pt {
                    in_name: "x".to_owned(),
                    weight: "w".to_owned(),
                    out_name: "s".to_owned(),
                },
                OpNode::ScaleBias {
                    in_name: "s".to_owned(),
                    scale: 1.5,
                    bias: -0.2,
                    out_name: "y".to_owned(),
                },
            ],
        };
        let cap = ModelCapsule::builder(
            "kerf.test.opgraph_wide",
            "1.0.0",
            EmbeddedSlotKind::FieldTransform,
            ModelArchitecture::OpGraphV1,
        )
        .add_tensor_f32("w", vec![2], &[0.5, 0.08])
        .with_op_graph(graph)
        .build()
        .expect("build wide opgraph capsule");
        let side = 162usize;
        let x: Vec<f32> = (0..side.pow(3)).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut inputs = TensorF32InputMap::new();
        inputs.insert("x".to_owned(), (&x[..], vec![side; 3]));
        let cpu = run_opgraph_cpu(&cap, &inputs).expect("cpu opgraph");
        let out = gpu
            .run_opgraph(&cap, &ComputeBudget::default(), &inputs)
            .expect("the GPU must take a grid this large");
        let off = cpu["y"]
            .0
            .iter()
            .zip(&out["y"].0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(off < 1e-4, "GPU and CPU part by {off}");
    }
}
