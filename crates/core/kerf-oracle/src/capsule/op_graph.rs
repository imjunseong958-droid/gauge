//! Level-B declarative SSA [`OpGraph`] tensor IR, validator, and pure-Rust evaluator.

use super::{ModelCapsule, ModelManifest};
use crate::{OracleError, OracleResult};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Elementwise activation supported in Level-B [`OpGraph`] nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationKind {
    #[default]
    Identity,
    Relu,
    Silu,
    Gelu,
    Tanh,
}

impl ActivationKind {
    #[inline]
    pub fn apply_f32(self, x: f32) -> f32 {
        match self {
            Self::Identity => x,
            Self::Relu => x.max(0.0),
            Self::Silu => x / (1.0 + (-x).exp()),
            Self::Gelu => {
                // Fast tanh approximation matching WGSL / PyTorch approximate='tanh'.
                let c = 0.797_884_6f32;
                0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
            }
            Self::Tanh => x.tanh(),
        }
    }
}

/// Single SSA tensor operator inside a Level-B [`OpGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum OpNode {
    /// Batched matrix multiply `out[n, o] = act(sum_i in[n, i] * W[o, i] + b[o])`.
    /// Weight tensor `weight` has shape `[D_out, D_in]`; optional `bias` has shape `[D_out]`.
    Linear {
        in_name: String,
        weight: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bias: Option<String>,
        out_name: String,
        #[serde(default)]
        activation: ActivationKind,
    },
    /// Elementwise residual sum `out = a + scale_b * b`.
    ResidualAdd {
        a: String,
        b: String,
        scale_b: f32,
        out_name: String,
    },
    /// Elementwise Hadamard product `out = a * b`.
    ElementwiseMul {
        a: String,
        b: String,
        out_name: String,
    },
    /// Elementwise affine map `out = scale * in + bias`.
    ScaleBias {
        in_name: String,
        scale: f32,
        bias: f32,
        out_name: String,
    },
    /// Per-row layer normalization over the trailing feature axis.
    LayerNorm {
        in_name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gamma: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        beta: Option<String>,
        eps: f32,
        out_name: String,
    },
    /// Symmetric 3D 7-point stencil `[nx, ny, nz]` using 2-weight vector `[w_center, w_face]`.
    Stencil3d7pt {
        in_name: String,
        weight: String,
        out_name: String,
    },
}

/// Portable, pure-data SSA operator graph for Level-B custom models.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OpGraph {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub nodes: Vec<OpNode>,
}

/// Named map of borrowed `f32` tensor inputs `(data, shape)` for [`OpGraph::evaluate_f32`].
pub type TensorF32InputMap<'a> = BTreeMap<String, (&'a [f32], Vec<usize>)>;

/// Named map of owned `f32` tensor outputs `(data, shape)` returned by [`OpGraph::evaluate_f32`].
pub type TensorF32Map = BTreeMap<String, (Vec<f32>, Vec<usize>)>;

impl OpGraph {
    /// Validate SSA acyclicity, weight references, and declared outputs against `manifest`.
    pub fn validate(&self, manifest: &ModelManifest) -> Result<(), String> {
        let weights: BTreeSet<&str> = manifest.tensors.iter().map(|t| t.name.as_str()).collect();
        let mut defined: BTreeSet<&str> = BTreeSet::new();
        for inp in &self.inputs {
            if inp.is_empty() {
                return Err("OpGraph input name must not be empty".to_owned());
            }
            if !defined.insert(inp.as_str()) {
                return Err(format!("duplicate OpGraph input '{inp}'"));
            }
        }
        let check_var = |defined: &BTreeSet<&str>, name: &str| -> Result<(), String> {
            if defined.contains(name) {
                Ok(())
            } else {
                Err(format!("OpGraph references undefined value '{name}'"))
            }
        };
        let check_weight = |name: &str| -> Result<(), String> {
            if weights.contains(name) {
                Ok(())
            } else {
                Err(format!("OpGraph references missing weight tensor '{name}'"))
            }
        };
        for node in &self.nodes {
            let out_name = match node {
                OpNode::Linear {
                    in_name,
                    weight,
                    bias,
                    out_name,
                    ..
                } => {
                    check_var(&defined, in_name)?;
                    check_weight(weight)?;
                    if let Some(b) = bias {
                        check_weight(b)?;
                    }
                    out_name.as_str()
                }
                OpNode::ResidualAdd {
                    a,
                    b,
                    scale_b,
                    out_name,
                } => {
                    check_var(&defined, a)?;
                    check_var(&defined, b)?;
                    if !scale_b.is_finite() {
                        return Err("OpGraph ResidualAdd scale_b must be finite".to_owned());
                    }
                    out_name.as_str()
                }
                OpNode::ElementwiseMul { a, b, out_name } => {
                    check_var(&defined, a)?;
                    check_var(&defined, b)?;
                    out_name.as_str()
                }
                OpNode::ScaleBias {
                    in_name,
                    scale,
                    bias,
                    out_name,
                } => {
                    check_var(&defined, in_name)?;
                    if !(scale.is_finite() && bias.is_finite()) {
                        return Err("OpGraph ScaleBias constants must be finite".to_owned());
                    }
                    out_name.as_str()
                }
                OpNode::LayerNorm {
                    in_name,
                    gamma,
                    beta,
                    eps,
                    out_name,
                } => {
                    check_var(&defined, in_name)?;
                    if let Some(g) = gamma {
                        check_weight(g)?;
                    }
                    if let Some(b) = beta {
                        check_weight(b)?;
                    }
                    if !(eps.is_finite() && *eps > 0.0) {
                        return Err("OpGraph LayerNorm eps must be finite and > 0".to_owned());
                    }
                    out_name.as_str()
                }
                OpNode::Stencil3d7pt {
                    in_name,
                    weight,
                    out_name,
                } => {
                    check_var(&defined, in_name)?;
                    check_weight(weight)?;
                    out_name.as_str()
                }
            };
            if out_name.is_empty() {
                return Err("OpGraph node output name must not be empty".to_owned());
            }
            if !defined.insert(out_name) {
                return Err(format!("OpGraph SSA duplicate definition '{out_name}'"));
            }
        }
        if self.outputs.is_empty() {
            return Err("OpGraph must declare at least one output".to_owned());
        }
        for out in &self.outputs {
            check_var(&defined, out)?;
        }
        Ok(())
    }

    /// Deterministic pure-Rust `f32` evaluator for Level-B [`OpGraph`] execution.
    pub fn evaluate_f32(
        &self,
        capsule: &ModelCapsule,
        inputs: &TensorF32InputMap<'_>,
    ) -> OracleResult<TensorF32Map> {
        let mut env: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        for req in &self.inputs {
            let (slice, shape) = inputs.get(req).ok_or_else(|| {
                OracleError::InvalidInput(format!("missing OpGraph input '{req}'"))
            })?;
            let expected: usize = shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| {
                    OracleError::InvalidInput("OpGraph input shape overflow".to_owned())
                })?;
            if slice.len() != expected {
                return Err(OracleError::InvalidInput(format!(
                    "OpGraph input '{req}' length {} != shape product {expected}",
                    slice.len()
                )));
            }
            env.insert(req.clone(), (slice.to_vec(), shape.clone()));
        }

        for node in &self.nodes {
            match node {
                OpNode::Linear {
                    in_name,
                    weight,
                    bias,
                    out_name,
                    activation,
                } => {
                    let (x, x_shape) = env.get(in_name).ok_or_else(|| {
                        OracleError::InvalidInput(format!("missing tensor '{in_name}'"))
                    })?;
                    let w_spec = capsule.tensor_spec(weight)?;
                    if w_spec.shape.len() != 2 {
                        return Err(OracleError::InvalidInput(format!(
                            "Linear weight '{weight}' must be 2D [out, in], got {:?}",
                            w_spec.shape
                        )));
                    }
                    let d_out = w_spec.shape[0] as usize;
                    let d_in = w_spec.shape[1] as usize;
                    if d_in == 0 || x.len() % d_in != 0 {
                        return Err(OracleError::InvalidInput(format!(
                            "Linear input '{in_name}' length {} not divisible by d_in={d_in}",
                            x.len()
                        )));
                    }
                    let rows = x.len() / d_in;
                    let w = capsule.tensor_f32(weight)?;
                    let b = match bias {
                        Some(b_name) => {
                            let bv = capsule.tensor_f32(b_name)?;
                            if bv.len() != d_out {
                                return Err(OracleError::InvalidInput(format!(
                                    "Linear bias '{b_name}' len {} != d_out={d_out}",
                                    bv.len()
                                )));
                            }
                            Some(bv)
                        }
                        None => None,
                    };
                    let mut out = vec![0.0f32; rows * d_out];
                    for r in 0..rows {
                        let x_row = &x[r * d_in..(r + 1) * d_in];
                        let y_row = &mut out[r * d_out..(r + 1) * d_out];
                        for o in 0..d_out {
                            let w_row = &w[o * d_in..(o + 1) * d_in];
                            let mut acc = b.as_ref().map_or(0.0f32, |bv| bv[o]);
                            for i in 0..d_in {
                                acc += x_row[i] * w_row[i];
                            }
                            y_row[o] = activation.apply_f32(acc);
                        }
                    }
                    let mut out_shape = x_shape.clone();
                    if let Some(last) = out_shape.last_mut() {
                        *last = d_out;
                    } else {
                        out_shape.push(d_out);
                    }
                    env.insert(out_name.clone(), (out, out_shape));
                }
                OpNode::ResidualAdd {
                    a,
                    b,
                    scale_b,
                    out_name,
                } => {
                    let (va, sa) = env.get(a).ok_or_else(|| {
                        OracleError::InvalidInput(format!("missing tensor '{a}'"))
                    })?;
                    let (vb, _) = env.get(b).ok_or_else(|| {
                        OracleError::InvalidInput(format!("missing tensor '{b}'"))
                    })?;
                    if va.len() != vb.len() {
                        return Err(OracleError::InvalidInput(format!(
                            "ResidualAdd length mismatch: '{}' ({}) vs '{}' ({})",
                            a,
                            va.len(),
                            b,
                            vb.len()
                        )));
                    }
                    let out: Vec<f32> =
                        va.iter().zip(vb).map(|(&x, &y)| x + *scale_b * y).collect();
                    env.insert(out_name.clone(), (out, sa.clone()));
                }
                OpNode::ElementwiseMul { a, b, out_name } => {
                    let (va, sa) = env.get(a).ok_or_else(|| {
                        OracleError::InvalidInput(format!("missing tensor '{a}'"))
                    })?;
                    let (vb, _) = env.get(b).ok_or_else(|| {
                        OracleError::InvalidInput(format!("missing tensor '{b}'"))
                    })?;
                    if va.len() != vb.len() {
                        return Err(OracleError::InvalidInput(format!(
                            "ElementwiseMul length mismatch: '{}' ({}) vs '{}' ({})",
                            a,
                            va.len(),
                            b,
                            vb.len()
                        )));
                    }
                    let out: Vec<f32> = va.iter().zip(vb).map(|(&x, &y)| x * y).collect();
                    env.insert(out_name.clone(), (out, sa.clone()));
                }
                OpNode::ScaleBias {
                    in_name,
                    scale,
                    bias,
                    out_name,
                } => {
                    let (v, s) = env.get(in_name).ok_or_else(|| {
                        OracleError::InvalidInput(format!("missing tensor '{in_name}'"))
                    })?;
                    let out: Vec<f32> = v.iter().map(|&x| x * *scale + *bias).collect();
                    env.insert(out_name.clone(), (out, s.clone()));
                }
                OpNode::LayerNorm {
                    in_name,
                    gamma,
                    beta,
                    eps,
                    out_name,
                } => {
                    let (v, s) = env.get(in_name).ok_or_else(|| {
                        OracleError::InvalidInput(format!("missing tensor '{in_name}'"))
                    })?;
                    let d = s.last().copied().unwrap_or(0);
                    if d == 0 || v.len() % d != 0 {
                        return Err(OracleError::InvalidInput(format!(
                            "LayerNorm invalid feature width {d} for '{in_name}'"
                        )));
                    }
                    let g = match gamma {
                        Some(name) => Some(capsule.tensor_f32(name)?),
                        None => None,
                    };
                    let b = match beta {
                        Some(name) => Some(capsule.tensor_f32(name)?),
                        None => None,
                    };
                    let rows = v.len() / d;
                    let mut out = vec![0.0f32; v.len()];
                    for r in 0..rows {
                        let src = &v[r * d..(r + 1) * d];
                        let dst = &mut out[r * d..(r + 1) * d];
                        let mean = src.iter().map(|&x| f64::from(x)).sum::<f64>() / d as f64;
                        let var = src
                            .iter()
                            .map(|&x| {
                                let diff = f64::from(x) - mean;
                                diff * diff
                            })
                            .sum::<f64>()
                            / d as f64;
                        let inv_std = (1.0 / (var + f64::from(*eps)).sqrt()) as f32;
                        let mean32 = mean as f32;
                        for i in 0..d {
                            let mut y = (src[i] - mean32) * inv_std;
                            if let Some(gv) = &g {
                                y *= gv.get(i).copied().unwrap_or(1.0);
                            }
                            if let Some(bv) = &b {
                                y += bv.get(i).copied().unwrap_or(0.0);
                            }
                            dst[i] = y;
                        }
                    }
                    env.insert(out_name.clone(), (out, s.clone()));
                }
                OpNode::Stencil3d7pt {
                    in_name,
                    weight,
                    out_name,
                } => {
                    let (v, s) = env.get(in_name).ok_or_else(|| {
                        OracleError::InvalidInput(format!("missing tensor '{in_name}'"))
                    })?;
                    if s.len() != 3 {
                        return Err(OracleError::InvalidInput(format!(
                            "Stencil3d7pt requires 3D shape [nx, ny, nz], got {s:?}"
                        )));
                    }
                    let (nx, ny, nz) = (s[0], s[1], s[2]);
                    let w = capsule.tensor_f32(weight)?;
                    if w.len() < 2 {
                        return Err(OracleError::InvalidInput(format!(
                            "Stencil3d7pt weight '{weight}' requires >= 2 floats [w_c, w_f]"
                        )));
                    }
                    let (wc, wf) = (w[0], w[1]);
                    let slab = nx * ny;
                    let mut out = vec![0.0f32; v.len()];
                    for k in 0..nz {
                        for j in 0..ny {
                            for i in 0..nx {
                                let id = i + nx * j + slab * k;
                                let mut nbr = 0.0f32;
                                if i > 0 {
                                    nbr += v[id - 1];
                                }
                                if i + 1 < nx {
                                    nbr += v[id + 1];
                                }
                                if j > 0 {
                                    nbr += v[id - nx];
                                }
                                if j + 1 < ny {
                                    nbr += v[id + nx];
                                }
                                if k > 0 {
                                    nbr += v[id - slab];
                                }
                                if k + 1 < nz {
                                    nbr += v[id + slab];
                                }
                                out[id] = wc * v[id] + wf * nbr;
                            }
                        }
                    }
                    env.insert(out_name.clone(), (out, s.clone()));
                }
            }
        }

        let mut results = BTreeMap::new();
        for out_key in &self.outputs {
            if let Some(val) = env.remove(out_key) {
                results.insert(out_key.clone(), val);
            }
        }
        Ok(results)
    }
}
