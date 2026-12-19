//! Pure-data `.kmdl` model capsule format and declarative Level-B [`OpGraph`] IR.
//!
//! Embedded accelerators in Industrial Kerf carry zero Python code, zero pickle state, and zero
//! host script dependencies: a model is a self-describing, SHA-256 content-addressed binary
//! capsule holding a JSON [`ModelManifest`] plus a 64-byte-aligned contiguous tensor slab ready
//! for one-shot upload to GPU storage buffers (`kerf-gpu`) or deterministic CPU evaluation.
//!
//! Binary layout (little-endian):
//! - `[0..8]`   magic `b"KMDL\x02\x00\x00\x00"`
//! - `[8..12]`  manifest JSON byte length (`u32`)
//! - `[12..16]` reserved flags (`u32`, currently `0`)
//! - `[16..48]` SHA-256 digest over `(manifest_len_le || manifest_json || tensor_slab)`
//! - `[48..48+manifest_len]` canonical UTF-8 JSON [`ModelManifest`]
//! - zero padding up to the next 64-byte boundary
//! - `[slab_start..]` 64-byte-aligned tensor slab bytes

use crate::{OracleError, OracleResult};
use serde::{Deserialize, Serialize};

mod op_graph;
pub use op_graph::{ActivationKind, OpGraph, OpNode, TensorF32InputMap, TensorF32Map};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

/// Binary magic header for `.kmdl` v2 capsules.
pub const KMDL_MAGIC: [u8; 8] = *b"KMDL\x02\x00\x00\x00";

/// Byte alignment for every tensor inside the contiguous slab (matches GPU storage alignment).
pub const KMDL_ALIGNMENT: usize = 64;

const HEADER_BYTES: usize = 48;
const MAX_MANIFEST_BYTES: usize = 8 * 1024 * 1024;

/// Mathematical operator role fulfilled by an embedded Plane 1 accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddedSlotKind {
    /// Iterative incremental-potential descent step (e.g. GEODE + Planar-DAT/CCD guard).
    VariationalStep,
    /// Symmetric positive-definite Krylov preconditioner (e.g. MGPCG / FEM / contact PCG).
    LinearPreconditioner,
    /// Conservative momentum-preserving subgrid-scale turbulence closure.
    SubgridClosure,
    /// Single-pass learned field transform (SDF, stress, acoustic transfer, upsampling).
    FieldTransform,
}

/// Model family selector for Level-A native kernels vs Level-B declarative [`OpGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArchitecture {
    /// Level-A: GEODE equivariant neural physics operator (model-centric: Kerf runtime, `.kmdl`
    /// loader, and WGSL kernels adapt forward whenever the upstream `geode` model evolves).
    #[serde(alias = "geode_v3")]
    Geode,
    /// Level-A: Symmetric multi-stage 3D stencil preconditioner kernel.
    MultiStageStencilPrecondV1,
    /// Level-A: Conservative flux-form subgrid Reynolds stress kernel.
    ConservativeFluxSgsV1,
    /// Level-A: Per-element dense MLP field transform kernel.
    MlpFieldTransformV1,
    /// Level-B: Portable declarative [`OpGraph`] tensor DAG.
    OpGraphV1,
}

/// Supported numeric element types inside `.kmdl` tensor slabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorDType {
    #[serde(alias = "F32")]
    F32,
    #[serde(alias = "F16")]
    F16,
    #[serde(alias = "BF16")]
    Bf16,
    #[serde(alias = "I32")]
    I32,
    #[serde(alias = "U32")]
    U32,
}

impl TensorDType {
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }
}

/// Decode an IEEE-754 binary16 half-precision value into `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 113u32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

/// Encode an `f32` value into IEEE-754 binary16 (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }
    let new_exp = exp - 112;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        let half_bit = 1u32 << (shift - 1);
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let mut q = full_mant >> shift;
        if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let rem = mant & 0x1FFF;
    let mut q = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
    }
    if q == 0x0400 {
        let ne = new_exp + 1;
        if ne >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((ne as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | (q as u16)
}

/// Named tensor slice located inside [`ModelCapsule::slab_bytes`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: TensorDType,
    pub shape: Vec<u32>,
    pub byte_offset: u64,
    pub byte_len: u64,
}

impl TensorSpec {
    /// Total element count implied by `shape`, checked against `usize` overflow.
    pub fn element_count(&self) -> Option<usize> {
        let mut count = 1usize;
        for &dim in &self.shape {
            count = count.checked_mul(usize::try_from(dim).ok()?)?;
        }
        Some(count)
    }

    /// Expected byte length `element_count() * dtype.byte_size()`.
    pub fn expected_byte_len(&self) -> Option<u64> {
        let bytes = self.element_count()?.checked_mul(self.dtype.byte_size())?;
        u64::try_from(bytes).ok()
    }
}

/// Static port contract for a model input or output tensor (`-1` marks a dynamic batch/node axis).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorPort {
    pub name: String,
    pub dtype: TensorDType,
    pub dims: Vec<i32>,
}

/// Input/output signature declared by a [`ModelManifest`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSchema {
    pub inputs: Vec<TensorPort>,
    pub outputs: Vec<TensorPort>,
}

/// Self-describing metadata stored inside every `.kmdl` capsule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub model_id: String,
    pub version: String,
    pub slot: EmbeddedSlotKind,
    pub architecture: ModelArchitecture,
    #[serde(default)]
    pub schema: TensorSchema,
    #[serde(default)]
    pub tensors: Vec<TensorSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op_graph: Option<OpGraph>,
    /// Estimated single-step runtime in microseconds for pre-flight budget checks.
    #[serde(default)]
    pub estimated_step_us: u64,
    /// Number of GPU storage buffers required in one bind group (must be <= 8 for OpenCL portability).
    #[serde(default = "default_storage_buffers")]
    pub max_storage_buffers: u32,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

fn default_storage_buffers() -> u32 {
    4
}

/// Validated, immutable, SHA-256 content-addressed `.kmdl` model capsule.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelCapsule {
    pub manifest: ModelManifest,
    pub digest_sha256: [u8; 32],
    tensor_slab: Vec<u8>,
}

fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

fn compute_capsule_sha256(manifest_json: &[u8], tensor_slab: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(KMDL_MAGIC);
    hasher.update((manifest_json.len() as u64).to_le_bytes());
    hasher.update(manifest_json);
    hasher.update((tensor_slab.len() as u64).to_le_bytes());
    hasher.update(tensor_slab);
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

impl ModelCapsule {
    /// Start constructing a validated `.kmdl` capsule in pure Rust.
    pub fn builder(
        model_id: impl Into<String>,
        version: impl Into<String>,
        slot: EmbeddedSlotKind,
        architecture: ModelArchitecture,
    ) -> ModelCapsuleBuilder {
        ModelCapsuleBuilder {
            manifest: ModelManifest {
                model_id: model_id.into(),
                version: version.into(),
                slot,
                architecture,
                schema: TensorSchema::default(),
                tensors: Vec::new(),
                op_graph: None,
                estimated_step_us: 100,
                max_storage_buffers: default_storage_buffers(),
                metadata: BTreeMap::new(),
            },
            tensor_slab: Vec::new(),
            names: BTreeSet::new(),
            build_error: None,
        }
    }

    /// Lowercase 64-character hex string of the capsule's SHA-256 content digest.
    pub fn digest_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for &b in &self.digest_sha256 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    /// Contiguous 64-byte-aligned raw weight slab ready for one-shot GPU storage buffer upload.
    #[inline]
    pub fn slab_bytes(&self) -> &[u8] {
        &self.tensor_slab
    }

    /// Look up a named tensor descriptor inside the manifest.
    pub fn tensor_spec(&self, name: &str) -> OracleResult<&TensorSpec> {
        self.manifest
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| {
                OracleError::InvalidInput(format!(
                    "capsule '{}' has no tensor named '{name}'",
                    self.manifest.model_id
                ))
            })
    }

    /// Borrow the raw little-endian bytes of a named tensor.
    pub fn tensor_bytes(&self, name: &str) -> OracleResult<&[u8]> {
        let spec = self.tensor_spec(name)?;
        let start = usize::try_from(spec.byte_offset)
            .map_err(|_| OracleError::InvalidInput("tensor byte_offset overflow".to_owned()))?;
        let len = usize::try_from(spec.byte_len)
            .map_err(|_| OracleError::InvalidInput("tensor byte_len overflow".to_owned()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| OracleError::InvalidInput("tensor byte range overflow".to_owned()))?;
        self.tensor_slab
            .get(start..end)
            .ok_or_else(|| OracleError::InvalidInput("tensor slice out of slab bounds".to_owned()))
    }

    /// Decode a named `F32` or `F16` tensor into a host `Vec<f32>`.
    pub fn tensor_f32(&self, name: &str) -> OracleResult<Vec<f32>> {
        let spec = self.tensor_spec(name)?;
        let bytes = self.tensor_bytes(name)?;
        match spec.dtype {
            TensorDType::F32 => {
                let (chunks, _) = bytes.as_chunks::<4>();
                let mut out = Vec::with_capacity(chunks.len());
                for &chunk in chunks {
                    out.push(f32::from_le_bytes(chunk));
                }
                Ok(out)
            }
            TensorDType::F16 => {
                let (chunks, _) = bytes.as_chunks::<2>();
                let mut out = Vec::with_capacity(chunks.len());
                for &chunk in chunks {
                    out.push(f16_to_f32(u16::from_le_bytes(chunk)));
                }
                Ok(out)
            }
            other => Err(OracleError::InvalidInput(format!(
                "tensor '{name}' has dtype {other:?}, expected F32 or F16"
            ))),
        }
    }

    /// Serialize to a deterministic `.kmdl` v2 binary buffer.
    pub fn to_bytes(&self) -> OracleResult<Vec<u8>> {
        let manifest_json = serde_json::to_vec(&self.manifest)
            .map_err(|e| OracleError::InvalidInput(format!("manifest serialize failed: {e}")))?;
        let manifest_len = u32::try_from(manifest_json.len())
            .map_err(|_| OracleError::InvalidInput("manifest exceeds u32 length".to_owned()))?;
        let digest = compute_capsule_sha256(&manifest_json, &self.tensor_slab);
        let slab_start = align_up(HEADER_BYTES + manifest_json.len(), KMDL_ALIGNMENT);
        let mut out = Vec::with_capacity(slab_start + self.tensor_slab.len());
        out.extend_from_slice(&KMDL_MAGIC);
        out.extend_from_slice(&manifest_len.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&digest);
        out.extend_from_slice(&manifest_json);
        out.resize(slab_start, 0);
        out.extend_from_slice(&self.tensor_slab);
        Ok(out)
    }

    /// Parse, validate tensor bounds/alignment/finiteness, validate [`OpGraph`], and verify SHA-256.
    pub fn from_bytes(bytes: &[u8]) -> OracleResult<Self> {
        if bytes.len() < HEADER_BYTES {
            return Err(OracleError::InvalidInput(
                "kmdl buffer shorter than 48-byte header".to_owned(),
            ));
        }
        if bytes[0..8] != KMDL_MAGIC {
            return Err(OracleError::InvalidInput(
                "invalid kmdl magic or unsupported version".to_owned(),
            ));
        }
        let manifest_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if manifest_len == 0 || manifest_len > MAX_MANIFEST_BYTES {
            return Err(OracleError::InvalidInput(format!(
                "invalid kmdl manifest length {manifest_len}"
            )));
        }
        let manifest_end = HEADER_BYTES
            .checked_add(manifest_len)
            .ok_or_else(|| OracleError::InvalidInput("kmdl manifest length overflow".to_owned()))?;
        let slab_start = align_up(manifest_end, KMDL_ALIGNMENT);
        if bytes.len() < slab_start {
            return Err(OracleError::InvalidInput(
                "kmdl buffer truncated before aligned tensor slab".to_owned(),
            ));
        }
        let mut expected_sha = [0u8; 32];
        expected_sha.copy_from_slice(&bytes[16..48]);
        let manifest_json = &bytes[HEADER_BYTES..manifest_end];
        let tensor_slab = &bytes[slab_start..];
        let actual_sha = compute_capsule_sha256(manifest_json, tensor_slab);
        if actual_sha != expected_sha {
            return Err(OracleError::InvalidInput(
                "kmdl SHA-256 integrity digest mismatch".to_owned(),
            ));
        }
        let manifest: ModelManifest = serde_json::from_slice(manifest_json)
            .map_err(|e| OracleError::InvalidInput(format!("invalid kmdl manifest JSON: {e}")))?;
        validate_manifest_and_slab(&manifest, tensor_slab)?;
        Ok(Self {
            manifest,
            digest_sha256: actual_sha,
            tensor_slab: tensor_slab.to_vec(),
        })
    }
}

fn validate_manifest_and_slab(manifest: &ModelManifest, slab: &[u8]) -> OracleResult<()> {
    if manifest.model_id.trim().is_empty() {
        return Err(OracleError::InvalidInput(
            "kmdl manifest model_id must not be empty".to_owned(),
        ));
    }
    let mut seen = BTreeSet::new();
    for spec in &manifest.tensors {
        if spec.name.is_empty() || !seen.insert(spec.name.as_str()) {
            return Err(OracleError::InvalidInput(format!(
                "duplicate or empty tensor name '{}'",
                spec.name
            )));
        }
        if !(spec.byte_offset as usize).is_multiple_of(KMDL_ALIGNMENT) {
            return Err(OracleError::InvalidInput(format!(
                "tensor '{}' offset {} is not {}-byte aligned",
                spec.name, spec.byte_offset, KMDL_ALIGNMENT
            )));
        }
        let expected_len = spec.expected_byte_len().ok_or_else(|| {
            OracleError::InvalidInput(format!("tensor '{}' shape overflow", spec.name))
        })?;
        if spec.byte_len != expected_len {
            return Err(OracleError::InvalidInput(format!(
                "tensor '{}' byte_len {} != expected {expected_len}",
                spec.name, spec.byte_len
            )));
        }
        let start = usize::try_from(spec.byte_offset)
            .map_err(|_| OracleError::InvalidInput("tensor offset overflow".to_owned()))?;
        let len = usize::try_from(spec.byte_len)
            .map_err(|_| OracleError::InvalidInput("tensor length overflow".to_owned()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| OracleError::InvalidInput("tensor range overflow".to_owned()))?;
        let slice = slab.get(start..end).ok_or_else(|| {
            OracleError::InvalidInput(format!("tensor '{}' exceeds slab bounds", spec.name))
        })?;
        if spec.dtype == TensorDType::F32 {
            let (chunks, _) = slice.as_chunks::<4>();
            for &chunk in chunks {
                let v = f32::from_le_bytes(chunk);
                if !v.is_finite() {
                    return Err(OracleError::InvalidInput(format!(
                        "tensor '{}' contains non-finite f32 weight",
                        spec.name
                    )));
                }
            }
        } else if spec.dtype == TensorDType::F16 {
            let (chunks, _) = slice.as_chunks::<2>();
            for &chunk in chunks {
                let v = f16_to_f32(u16::from_le_bytes(chunk));
                if !v.is_finite() {
                    return Err(OracleError::InvalidInput(format!(
                        "tensor '{}' contains non-finite f16 weight",
                        spec.name
                    )));
                }
            }
        }
    }
    if let Some(graph) = &manifest.op_graph {
        graph
            .validate(manifest)
            .map_err(OracleError::InvalidInput)?;
    } else if manifest.architecture == ModelArchitecture::OpGraphV1 {
        return Err(OracleError::InvalidInput(
            "OpGraphV1 capsule requires an op_graph definition".to_owned(),
        ));
    }
    Ok(())
}

/// Builder for creating aligned, SHA-256-sealed [`ModelCapsule`] binaries in pure Rust.
pub struct ModelCapsuleBuilder {
    manifest: ModelManifest,
    tensor_slab: Vec<u8>,
    names: BTreeSet<String>,
    build_error: Option<String>,
}

impl ModelCapsuleBuilder {
    pub fn with_schema(mut self, schema: TensorSchema) -> Self {
        self.manifest.schema = schema;
        self
    }

    pub fn with_op_graph(mut self, graph: OpGraph) -> Self {
        self.manifest.op_graph = Some(graph);
        self
    }

    pub fn with_estimated_step_us(mut self, us: u64) -> Self {
        self.manifest.estimated_step_us = us;
        self
    }

    pub fn with_max_storage_buffers(mut self, count: u32) -> Self {
        self.manifest.max_storage_buffers = count;
        self
    }

    pub fn with_meta(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.manifest.metadata.insert(key.into(), value.into());
        self
    }

    pub fn add_tensor_f32(
        mut self,
        name: impl Into<String>,
        shape: Vec<u32>,
        data: &[f32],
    ) -> Self {
        if self.build_error.is_some() {
            return self;
        }
        let name = name.into();
        if data.iter().any(|v| !v.is_finite()) {
            self.build_error = Some(format!("tensor '{name}' contains non-finite f32 value"));
            return self;
        }
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.push_aligned_tensor(name, TensorDType::F32, shape, &raw);
        self
    }

    pub fn add_tensor_f16(
        mut self,
        name: impl Into<String>,
        shape: Vec<u32>,
        data: &[f32],
    ) -> Self {
        if self.build_error.is_some() {
            return self;
        }
        let name = name.into();
        if data.iter().any(|v| !v.is_finite()) {
            self.build_error = Some(format!("tensor '{name}' contains non-finite f16 value"));
            return self;
        }
        let mut raw = Vec::with_capacity(data.len() * 2);
        for &v in data {
            let bits = f32_to_f16(v);
            if !f16_to_f32(bits).is_finite() {
                self.build_error = Some(format!("tensor '{name}' overflows f16 range"));
                return self;
            }
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        self.push_aligned_tensor(name, TensorDType::F16, shape, &raw);
        self
    }

    pub fn add_tensor_u32(
        mut self,
        name: impl Into<String>,
        shape: Vec<u32>,
        data: &[u32],
    ) -> Self {
        if self.build_error.is_some() {
            return self;
        }
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.push_aligned_tensor(name.into(), TensorDType::U32, shape, &raw);
        self
    }

    fn push_aligned_tensor(
        &mut self,
        name: String,
        dtype: TensorDType,
        shape: Vec<u32>,
        raw: &[u8],
    ) {
        if name.is_empty() || !self.names.insert(name.clone()) {
            self.build_error = Some(format!("duplicate or empty tensor name '{name}'"));
            return;
        }
        let aligned = align_up(self.tensor_slab.len(), KMDL_ALIGNMENT);
        self.tensor_slab.resize(aligned, 0);
        let byte_offset = self.tensor_slab.len() as u64;
        self.tensor_slab.extend_from_slice(raw);
        self.manifest.tensors.push(TensorSpec {
            name,
            dtype,
            shape,
            byte_offset,
            byte_len: raw.len() as u64,
        });
    }

    pub fn build(self) -> OracleResult<ModelCapsule> {
        if let Some(err) = self.build_error {
            return Err(OracleError::InvalidInput(err));
        }
        validate_manifest_and_slab(&self.manifest, &self.tensor_slab)?;
        let manifest_json = serde_json::to_vec(&self.manifest)
            .map_err(|e| OracleError::InvalidInput(format!("manifest serialize failed: {e}")))?;
        let digest_sha256 = compute_capsule_sha256(&manifest_json, &self.tensor_slab);
        Ok(ModelCapsule {
            manifest: self.manifest,
            digest_sha256,
            tensor_slab: self.tensor_slab,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kmdl_roundtrip_verifies_alignment_and_sha256_tamper_detection() {
        let graph = OpGraph {
            inputs: vec!["x".to_owned()],
            outputs: vec!["y".to_owned()],
            nodes: vec![
                OpNode::Linear {
                    in_name: "x".to_owned(),
                    weight: "w1".to_owned(),
                    bias: Some("b1".to_owned()),
                    out_name: "h".to_owned(),
                    activation: ActivationKind::Relu,
                },
                OpNode::ResidualAdd {
                    a: "h".to_owned(),
                    b: "x".to_owned(),
                    scale_b: 0.5,
                    out_name: "y".to_owned(),
                },
            ],
        };
        let cap = ModelCapsule::builder(
            "kerf.test.mlp",
            "1.0.0",
            EmbeddedSlotKind::FieldTransform,
            ModelArchitecture::OpGraphV1,
        )
        .with_op_graph(graph)
        .add_tensor_f32("w1", vec![2, 2], &[2.0, 0.0, 0.0, -1.0])
        .add_tensor_f32("b1", vec![2], &[1.0, 0.5])
        .build()
        .expect("capsule builds");

        for spec in &cap.manifest.tensors {
            assert_eq!(spec.byte_offset as usize % KMDL_ALIGNMENT, 0);
        }
        let encoded = cap.to_bytes().expect("encode kmdl");
        let decoded = ModelCapsule::from_bytes(&encoded).expect("decode kmdl");
        assert_eq!(decoded.digest_sha256, cap.digest_sha256);
        assert_eq!(decoded.digest_hex().len(), 64);

        // Execute OpGraph on [2, 2] batch: x = [[1.0, 2.0], [-3.0, 0.25]]
        let x = [1.0f32, 2.0, -3.0, 0.25];
        let mut inputs = BTreeMap::new();
        inputs.insert("x".to_owned(), (&x[..], vec![2, 2]));
        let out = decoded
            .manifest
            .op_graph
            .as_ref()
            .unwrap()
            .evaluate_f32(&decoded, &inputs)
            .expect("eval graph");
        let (y, shape) = out.get("y").expect("output y");
        assert_eq!(shape, &vec![2, 2]);
        // Row 0: h = relu([2*1+1, -2+0.5]) = [3.0, 0.0]; y = h + 0.5*x = [3.5, 1.0]
        assert!((y[0] - 3.5).abs() < 1e-6);
        assert!((y[1] - 1.0).abs() < 1e-6);
        // Row 1: h = relu([2*-3+1, -0.25+0.5]) = [0.0, 0.25]; y = h + 0.5*x = [-1.5, 0.375]
        assert!((y[2] + 1.5).abs() < 1e-6);
        assert!((y[3] - 0.375).abs() < 1e-6);

        // Bit-flip tamper inside weight slab must fail SHA-256 verification.
        let mut tampered = encoded;
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(ModelCapsule::from_bytes(&tampered).is_err());
    }

    #[test]
    fn kmdl_rejects_nan_weights_at_build_time() {
        let res = ModelCapsule::builder(
            "kerf.test.nan",
            "0.1.0",
            EmbeddedSlotKind::VariationalStep,
            ModelArchitecture::Geode,
        )
        .add_tensor_f32("bad", vec![2], &[1.0, f32::NAN])
        .build();
        assert!(res.is_err());
    }
}
