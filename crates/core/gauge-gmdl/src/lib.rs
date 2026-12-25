//! Schema-free `.gmdl` binary weight archive for first-party embedded models (`gauge-geode`,
//! future `gauge-vision`, etc.).
//!
//! Deliberately carries **zero** domain traits, **zero** closed model-architecture enums, and
//! **zero** workspace crate dependencies:
//! - Content-addressed by SHA-256 over `(magic || manifest_len || manifest_json || slab_len || slab)`
//! - 64-byte-aligned contiguous tensor slab ready for one-shot GPU storage buffer upload
//! - Free-form JSON [`GmdlManifest::config`] so rapidly evolving models deserialize their own
//!   typed config structs without touching Layer 0.
//!
//! Binary layout (little-endian, byte-compatible with `geode/gmdl.py`):
//! - `[0..8]`   magic `b"GMDL\x02\x00\x00\x00"`
//! - `[8..12]`  manifest JSON byte length (`u32`)
//! - `[12..16]` reserved flags (`u32`, `0`)
//! - `[16..48]` SHA-256 digest
//! - `[48..48+manifest_len]` canonical UTF-8 JSON [`GmdlManifest`]
//! - zero padding up to the next 64-byte boundary
//! - `[slab_start..]` 64-byte-aligned tensor slab bytes

#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unimplemented,
        clippy::todo,
        clippy::unreachable
    )
)]

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use thiserror::Error;

/// Binary magic header for `.gmdl` v2 archives.
pub const GMDL_MAGIC: [u8; 8] = *b"GMDL\x02\x00\x00\x00";

/// Byte alignment for every tensor inside the contiguous slab (matches GPU storage alignment).
pub const GMDL_ALIGNMENT: usize = 64;

const HEADER_BYTES: usize = 48;
const MAX_MANIFEST_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum GmdlError {
    #[error("invalid .gmdl archive: {0}")]
    Invalid(String),
    #[error("reading .gmdl file `{path}`: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
}

pub type GmdlResult<T> = Result<T, GmdlError>;

/// Supported numeric element types inside `.gmdl` tensor slabs.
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
    pub fn element_count(&self) -> Option<usize> {
        let mut count = 1usize;
        for &dim in &self.shape {
            count = count.checked_mul(usize::try_from(dim).ok()?)?;
        }
        Some(count)
    }

    pub fn expected_byte_len(&self) -> Option<u64> {
        let bytes = self.element_count()?.checked_mul(self.dtype.byte_size())?;
        u64::try_from(bytes).ok()
    }
}

#[derive(Deserialize)]
struct GmdlManifestDe {
    model_id: String,
    version: String,
    #[serde(default)]
    family: String,
    #[serde(default)]
    architecture: Option<String>,
    #[serde(default)]
    config: serde_json::Value,
    #[serde(default)]
    tensors: Vec<TensorSpec>,
    #[serde(default)]
    metadata: BTreeMap<String, String>,
}

/// Self-describing metadata stored inside every `.gmdl` archive.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "GmdlManifestDe")]
pub struct GmdlManifest {
    pub model_id: String,
    pub version: String,
    /// Open model family identifier (e.g. `"geode"`, `"vision_flow"`). Accepts legacy `"architecture"`.
    #[serde(default)]
    pub family: String,
    /// Free-form model-owned JSON configuration deserialized by the model crate itself.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub config: serde_json::Value,
    #[serde(default)]
    pub tensors: Vec<TensorSpec>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

impl From<GmdlManifestDe> for GmdlManifest {
    fn from(raw: GmdlManifestDe) -> Self {
        let family = if !raw.family.is_empty() {
            raw.family
        } else {
            raw.architecture.unwrap_or_default()
        };
        Self {
            model_id: raw.model_id,
            version: raw.version,
            family,
            config: raw.config,
            tensors: raw.tensors,
            metadata: raw.metadata,
        }
    }
}

/// Validated, immutable, SHA-256 content-addressed `.gmdl` weight archive.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelCapsule {
    pub manifest: GmdlManifest,
    pub digest_sha256: [u8; 32],
    tensor_slab: Vec<u8>,
}

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

fn compute_sha256(manifest_json: &[u8], tensor_slab: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(GMDL_MAGIC);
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
    /// Start constructing a validated `.gmdl` archive in pure Rust.
    pub fn builder(
        model_id: impl Into<String>,
        version: impl Into<String>,
        family: impl Into<String>,
    ) -> ModelCapsuleBuilder {
        ModelCapsuleBuilder {
            manifest: GmdlManifest {
                model_id: model_id.into(),
                version: version.into(),
                family: family.into(),
                config: serde_json::Value::Null,
                tensors: Vec::new(),
                metadata: BTreeMap::new(),
            },
            tensor_slab: Vec::new(),
            names: BTreeSet::new(),
            build_error: None,
        }
    }

    /// Lowercase 64-character hex string of the SHA-256 content digest.
    pub fn digest_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for &b in &self.digest_sha256 {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

    /// Compact 64-bit cache digest derived from the SHA-256 header.
    #[inline]
    pub fn digest_u64(&self) -> u64 {
        u64::from_le_bytes([
            self.digest_sha256[0],
            self.digest_sha256[1],
            self.digest_sha256[2],
            self.digest_sha256[3],
            self.digest_sha256[4],
            self.digest_sha256[5],
            self.digest_sha256[6],
            self.digest_sha256[7],
        ])
    }

    /// Contiguous 64-byte-aligned raw tensor slab.
    #[inline]
    pub fn slab_bytes(&self) -> &[u8] {
        &self.tensor_slab
    }

    /// Deserialize the free-form JSON `manifest.config` into a model-specific config struct.
    pub fn config_as<T: DeserializeOwned>(&self) -> GmdlResult<Option<T>> {
        if self.manifest.config.is_null() {
            return Ok(None);
        }
        serde_json::from_value(self.manifest.config.clone())
            .map(Some)
            .map_err(|e| {
                GmdlError::Invalid(format!(
                    "capsule '{}' invalid JSON config: {e}",
                    self.manifest.model_id
                ))
            })
    }

    pub fn tensor_spec(&self, name: &str) -> GmdlResult<&TensorSpec> {
        self.manifest
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| {
                GmdlError::Invalid(format!(
                    "capsule '{}' has no tensor named '{name}'",
                    self.manifest.model_id
                ))
            })
    }

    pub fn tensor_bytes(&self, name: &str) -> GmdlResult<&[u8]> {
        let spec = self.tensor_spec(name)?;
        let start = usize::try_from(spec.byte_offset)
            .map_err(|_| GmdlError::Invalid("tensor byte_offset overflow".to_owned()))?;
        let len = usize::try_from(spec.byte_len)
            .map_err(|_| GmdlError::Invalid("tensor byte_len overflow".to_owned()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| GmdlError::Invalid("tensor byte range overflow".to_owned()))?;
        self.tensor_slab
            .get(start..end)
            .ok_or_else(|| GmdlError::Invalid("tensor slice out of slab bounds".to_owned()))
    }

    /// Decode a named `F32` or `F16` tensor into a host `Vec<f32>`.
    pub fn tensor_f32(&self, name: &str) -> GmdlResult<Vec<f32>> {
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
            other => Err(GmdlError::Invalid(format!(
                "tensor '{name}' has dtype {other:?}, expected F32 or F16"
            ))),
        }
    }

    /// Unpack all `F16`/`F32` tensors into one 64-byte-aligned `f32` byte slab plus `f32`-word
    /// offsets per tensor name, ready for one-shot GPU storage buffer upload.
    pub fn pack_f32_slab(&self) -> GmdlResult<(Vec<u8>, HashMap<String, u32>)> {
        let mut out_bytes = Vec::new();
        let mut word_offsets = HashMap::with_capacity(self.manifest.tensors.len());
        for spec in &self.manifest.tensors {
            let aligned = align_up(out_bytes.len(), GMDL_ALIGNMENT);
            out_bytes.resize(aligned, 0);
            let word_off = u32::try_from(aligned / 4).map_err(|_| {
                GmdlError::Invalid("GPU f32 weight slab exceeds u32 words".to_owned())
            })?;
            match spec.dtype {
                TensorDType::F32 => {
                    out_bytes.extend_from_slice(self.tensor_bytes(&spec.name)?);
                }
                TensorDType::F16 => {
                    let vals = self.tensor_f32(&spec.name)?;
                    for v in vals {
                        out_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                _ => {
                    out_bytes.extend_from_slice(self.tensor_bytes(&spec.name)?);
                }
            }
            word_offsets.insert(spec.name.clone(), word_off);
        }
        let final_len = align_up(out_bytes.len().max(4), GMDL_ALIGNMENT);
        out_bytes.resize(final_len, 0);
        Ok((out_bytes, word_offsets))
    }

    /// Serialize to a deterministic `.gmdl` v2 binary buffer.
    pub fn to_bytes(&self) -> GmdlResult<Vec<u8>> {
        let manifest_json = serde_json::to_vec(&self.manifest)
            .map_err(|e| GmdlError::Invalid(format!("manifest serialize failed: {e}")))?;
        let manifest_len = u32::try_from(manifest_json.len())
            .map_err(|_| GmdlError::Invalid("manifest exceeds u32 length".to_owned()))?;
        let digest = compute_sha256(&manifest_json, &self.tensor_slab);
        let slab_start = align_up(HEADER_BYTES + manifest_json.len(), GMDL_ALIGNMENT);
        let mut out = Vec::with_capacity(slab_start + self.tensor_slab.len());
        out.extend_from_slice(&GMDL_MAGIC);
        out.extend_from_slice(&manifest_len.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&digest);
        out.extend_from_slice(&manifest_json);
        out.resize(slab_start, 0);
        out.extend_from_slice(&self.tensor_slab);
        Ok(out)
    }

    /// Parse, validate tensor bounds/alignment/finiteness, and verify SHA-256.
    pub fn from_bytes(bytes: &[u8]) -> GmdlResult<Self> {
        if bytes.len() < HEADER_BYTES {
            return Err(GmdlError::Invalid(
                "gmdl buffer shorter than 48-byte header".to_owned(),
            ));
        }
        if bytes[0..8] != GMDL_MAGIC {
            return Err(GmdlError::Invalid(
                "invalid gmdl magic or unsupported version".to_owned(),
            ));
        }
        let manifest_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        if manifest_len == 0 || manifest_len > MAX_MANIFEST_BYTES {
            return Err(GmdlError::Invalid(format!(
                "invalid gmdl manifest length {manifest_len}"
            )));
        }
        let manifest_end = HEADER_BYTES
            .checked_add(manifest_len)
            .ok_or_else(|| GmdlError::Invalid("gmdl manifest length overflow".to_owned()))?;
        let slab_start = align_up(manifest_end, GMDL_ALIGNMENT);
        if bytes.len() < slab_start {
            return Err(GmdlError::Invalid(
                "gmdl buffer truncated before aligned tensor slab".to_owned(),
            ));
        }
        let mut expected_sha = [0u8; 32];
        expected_sha.copy_from_slice(&bytes[16..48]);
        let manifest_json = &bytes[HEADER_BYTES..manifest_end];
        let tensor_slab = &bytes[slab_start..];
        let actual_sha = compute_sha256(manifest_json, tensor_slab);
        if actual_sha != expected_sha {
            return Err(GmdlError::Invalid(
                "gmdl SHA-256 integrity digest mismatch".to_owned(),
            ));
        }
        let manifest: GmdlManifest = serde_json::from_slice(manifest_json)
            .map_err(|e| GmdlError::Invalid(format!("invalid gmdl manifest JSON: {e}")))?;
        validate_manifest_and_slab(&manifest, tensor_slab)?;
        Ok(Self {
            manifest,
            digest_sha256: actual_sha,
            tensor_slab: tensor_slab.to_vec(),
        })
    }

    /// Load and cryptographically verify a `.gmdl` archive from disk.
    pub fn from_file(path: &Path) -> GmdlResult<Self> {
        let bytes = std::fs::read(path).map_err(|source| GmdlError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }
}

fn validate_manifest_and_slab(manifest: &GmdlManifest, slab: &[u8]) -> GmdlResult<()> {
    if manifest.model_id.trim().is_empty() {
        return Err(GmdlError::Invalid(
            "gmdl manifest model_id must not be empty".to_owned(),
        ));
    }
    let mut seen = BTreeSet::new();
    for spec in &manifest.tensors {
        if spec.name.is_empty() || !seen.insert(spec.name.as_str()) {
            return Err(GmdlError::Invalid(format!(
                "duplicate or empty tensor name '{}'",
                spec.name
            )));
        }
        if !(spec.byte_offset as usize).is_multiple_of(GMDL_ALIGNMENT) {
            return Err(GmdlError::Invalid(format!(
                "tensor '{}' offset {} is not {}-byte aligned",
                spec.name, spec.byte_offset, GMDL_ALIGNMENT
            )));
        }
        let expected = spec
            .expected_byte_len()
            .ok_or_else(|| GmdlError::Invalid(format!("tensor '{}' shape overflow", spec.name)))?;
        if spec.byte_len != expected {
            return Err(GmdlError::Invalid(format!(
                "tensor '{}' byte_len {} != expected {expected}",
                spec.name, spec.byte_len
            )));
        }
        let start = usize::try_from(spec.byte_offset)
            .map_err(|_| GmdlError::Invalid("tensor byte_offset overflow".to_owned()))?;
        let len = usize::try_from(spec.byte_len)
            .map_err(|_| GmdlError::Invalid("tensor byte_len overflow".to_owned()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| GmdlError::Invalid("tensor byte range overflow".to_owned()))?;
        let slice = slab.get(start..end).ok_or_else(|| {
            GmdlError::Invalid(format!(
                "tensor '{}' exceeds slab size {}",
                spec.name,
                slab.len()
            ))
        })?;
        match spec.dtype {
            TensorDType::F32 => {
                let (chunks, _) = slice.as_chunks::<4>();
                if chunks.iter().any(|c| !f32::from_le_bytes(*c).is_finite()) {
                    return Err(GmdlError::Invalid(format!(
                        "tensor '{}' contains non-finite F32 weight",
                        spec.name
                    )));
                }
            }
            TensorDType::F16 => {
                let (chunks, _) = slice.as_chunks::<2>();
                if chunks
                    .iter()
                    .any(|c| !f16_to_f32(u16::from_le_bytes(*c)).is_finite())
                {
                    return Err(GmdlError::Invalid(format!(
                        "tensor '{}' contains non-finite F16 weight",
                        spec.name
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Builder producing a validated, 64-byte-aligned [`ModelCapsule`].
pub struct ModelCapsuleBuilder {
    manifest: GmdlManifest,
    tensor_slab: Vec<u8>,
    names: BTreeSet<String>,
    build_error: Option<String>,
}

impl ModelCapsuleBuilder {
    pub fn with_config<T: Serialize>(mut self, config: &T) -> Self {
        match serde_json::to_value(config) {
            Ok(v) => self.manifest.config = v,
            Err(e) => self.build_error = Some(format!("serializing manifest config: {e}")),
        }
        self
    }

    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.manifest.metadata.insert(key.into(), value.into());
        self
    }

    pub fn add_tensor_f32(
        mut self,
        name: impl Into<String>,
        shape: Vec<u32>,
        data: &[f32],
    ) -> Self {
        let name = name.into();
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            if !v.is_finite() {
                self.build_error = Some(format!("tensor '{name}' contains non-finite f32"));
                return self;
            }
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw(name, TensorDType::F32, shape, &raw);
        self
    }

    pub fn add_tensor_f16_from_f32(
        mut self,
        name: impl Into<String>,
        shape: Vec<u32>,
        data: &[f32],
    ) -> Self {
        let name = name.into();
        let mut raw = Vec::with_capacity(data.len() * 2);
        for &v in data {
            let bits = f32_to_f16(v);
            if !f16_to_f32(bits).is_finite() {
                self.build_error = Some(format!("tensor '{name}' overflows f16"));
                return self;
            }
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        self.push_raw(name, TensorDType::F16, shape, &raw);
        self
    }

    fn push_raw(&mut self, name: String, dtype: TensorDType, shape: Vec<u32>, raw: &[u8]) {
        if self.build_error.is_some() {
            return;
        }
        if name.is_empty() || !self.names.insert(name.clone()) {
            self.build_error = Some(format!("duplicate or empty tensor name '{name}'"));
            return;
        }
        let offset = align_up(self.tensor_slab.len(), GMDL_ALIGNMENT);
        self.tensor_slab.resize(offset, 0);
        self.tensor_slab.extend_from_slice(raw);
        self.manifest.tensors.push(TensorSpec {
            name,
            dtype,
            shape,
            byte_offset: offset as u64,
            byte_len: raw.len() as u64,
        });
    }

    pub fn build(mut self) -> GmdlResult<ModelCapsule> {
        if let Some(err) = self.build_error {
            return Err(GmdlError::Invalid(err));
        }
        let final_len = align_up(self.tensor_slab.len(), GMDL_ALIGNMENT);
        self.tensor_slab.resize(final_len, 0);
        validate_manifest_and_slab(&self.manifest, &self.tensor_slab)?;
        let manifest_json = serde_json::to_vec(&self.manifest)
            .map_err(|e| GmdlError::Invalid(format!("manifest serialize failed: {e}")))?;
        let digest = compute_sha256(&manifest_json, &self.tensor_slab);
        Ok(ModelCapsule {
            manifest: self.manifest,
            digest_sha256: digest,
            tensor_slab: self.tensor_slab,
        })
    }
}

/// Local embedded `.gmdl` model preferences read from `~/.gauge/generation.json` (`"models"` key).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModelsConfig {
    /// Optional custom path override to a local GEODE `.gmdl` physics accelerator capsule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geode: Option<String>,
    /// Optional custom path override to a local GLINT `.gmdl` optical residual capsule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glint: Option<String>,
    /// When true, prefer pure analytical ZeroModel (bypassing local learned `.gmdl` capsules).
    #[serde(default)]
    pub zero_model: bool,
}

impl LocalModelsConfig {
    fn normalized(self) -> Self {
        Self {
            geode: self
                .geode
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty()),
            glint: self
                .glint
                .map(|p| p.trim().to_owned())
                .filter(|p| !p.is_empty()),
            zero_model: self.zero_model,
        }
    }

    /// Parse only the `"models"` key of a `generation.json` JSON object, trimming whitespace and
    /// normalizing empty strings to `None`. Sibling keys (such as `"providers"`) are ignored.
    pub fn parse_generation_json(text: &str) -> Result<Self, String> {
        let root: serde_json::Value = serde_json::from_str(text)
            .map_err(|err| format!("generation.json is not valid JSON: {err}"))?;
        let obj = root
            .as_object()
            .ok_or_else(|| "generation.json root must be a JSON object".to_owned())?;
        match obj.get("models") {
            None | Some(serde_json::Value::Null) => Ok(Self::default()),
            Some(val) => serde_json::from_value::<Self>(val.clone())
                .map(Self::normalized)
                .map_err(|err| format!("invalid `models` section in generation.json: {err}")),
        }
    }

    /// Read [`LocalModelsConfig`] from `path`. Missing files return [`Self::default()`];
    /// unreadable or malformed files log a warning and return [`Self::default()`].
    pub fn load_from_path(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(text) => match Self::parse_generation_json(&text) {
                Ok(cfg) => cfg,
                Err(err) => {
                    eprintln!("[gauge-gmdl] ignoring {}: {err}", path.display());
                    Self::default()
                }
            },
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Self::default(),
            Err(err) => {
                eprintln!("[gauge-gmdl] cannot read {}: {err}", path.display());
                Self::default()
            }
        }
    }

    /// Resolve `generation.json` honoring `GAUGE_GENERATION` (if set and non-empty), else
    /// `user_dir.join("generation.json")`. Callers pass `gauge_paths::user_dir().as_deref()` so
    /// `gauge-gmdl` retains zero workspace crate dependencies and never reads `$HOME` directly.
    pub fn load_from_user_dir(user_dir: Option<&Path>) -> Self {
        let env_gen = std::env::var_os("GAUGE_GENERATION");
        Self::load_from_user_dir_with(env_gen.as_deref(), user_dir)
    }

    /// Pure testable variant of [`Self::load_from_user_dir`] taking explicit `GAUGE_GENERATION`
    /// and `user_dir` inputs without reading process environment variables.
    pub fn load_from_user_dir_with(
        env_generation: Option<&OsStr>,
        user_dir: Option<&Path>,
    ) -> Self {
        let path = env_generation
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| user_dir.map(|dir| dir.join("generation.json")));
        match path {
            Some(p) => Self::load_from_path(&p),
            None => Self::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
    struct DummyCfg {
        hidden: usize,
        alpha: f32,
    }

    #[test]
    fn roundtrip_gmdl_with_json_config_and_f16_pack() {
        let cfg = DummyCfg {
            hidden: 32,
            alpha: 0.45,
        };
        let cap = ModelCapsule::builder("gauge.test", "3.0.0", "geode")
            .with_config(&cfg)
            .with_metadata("license", "PolyForm-Noncommercial-1.0.0")
            .add_tensor_f16_from_f32("w", vec![2, 2], &[1.0, -0.5, 0.25, 2.0])
            .add_tensor_f32("b", vec![2], &[0.1, -0.2])
            .build()
            .expect("build capsule");
        let bytes = cap.to_bytes().expect("serialize");
        let parsed = ModelCapsule::from_bytes(&bytes).expect("parse");
        assert_eq!(parsed.digest_sha256, cap.digest_sha256);
        assert_eq!(parsed.manifest.family, "geode");
        assert_eq!(parsed.config_as::<DummyCfg>().unwrap(), Some(cfg));
        let (slab_f32, offs) = parsed.pack_f32_slab().expect("pack f32 slab");
        assert_eq!(slab_f32.len() % GMDL_ALIGNMENT, 0);
        assert!(offs.contains_key("w") && offs.contains_key("b"));
    }

    #[test]
    fn parses_legacy_architecture_alias_and_ignores_extra_fields() {
        let arch_only: GmdlManifest = serde_json::from_str(
            r#"{"model_id":"gauge.legacy","version":"0001","architecture":"geode","slot":"variational_step","tensors":[]}"#,
        )
        .expect("architecture-only manifest");
        assert_eq!(arch_only.family, "geode");

        let both_keys: GmdlManifest = serde_json::from_str(
            r#"{"model_id":"gauge.py","version":"0001","family":"geode","architecture":"geode","slot":"variational_step","tensors":[]}"#,
        )
        .expect("family+architecture manifest matching geode/gmdl.py");
        assert_eq!(both_keys.family, "geode");
    }

    #[test]
    fn local_models_config_parses_models_key_and_honors_env_override() {
        let parsed = LocalModelsConfig::parse_generation_json(
            r#"{
                "providers": {"previs": {"run": ["echo", "hi"]}},
                "models": {"geode": "  /tmp/custom_geode.gmdl ", "glint": "   ", "zero_model": true}
            }"#,
        )
        .expect("valid generation.json");
        assert_eq!(
            parsed,
            LocalModelsConfig {
                geode: Some("/tmp/custom_geode.gmdl".to_owned()),
                glint: None,
                zero_model: true,
            }
        );

        let absent = LocalModelsConfig::parse_generation_json(r#"{"providers": {}}"#)
            .expect("missing models key defaults");
        assert_eq!(absent, LocalModelsConfig::default());

        let base =
            std::env::temp_dir().join(format!("gauge_gmdl_gen_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let user_gen = base.join("generation.json");
        std::fs::write(
            &user_gen,
            r#"{"models": {"geode": "/user/geode.gmdl", "glint": "/user/glint.gmdl", "zero_model": false}}"#,
        )
        .unwrap();
        let env_gen = base.join("override.json");
        std::fs::write(
            &env_gen,
            r#"{"models": {"geode": "/env/geode.gmdl", "zero_model": true}}"#,
        )
        .unwrap();

        // Empty env falls back to user_dir/generation.json.
        let from_user =
            LocalModelsConfig::load_from_user_dir_with(Some(OsStr::new("")), Some(&base));
        assert_eq!(from_user.geode.as_deref(), Some("/user/geode.gmdl"));
        assert_eq!(from_user.glint.as_deref(), Some("/user/glint.gmdl"));
        assert!(!from_user.zero_model);

        // Explicit GAUGE_GENERATION wins over user_dir/generation.json.
        let from_env =
            LocalModelsConfig::load_from_user_dir_with(Some(env_gen.as_os_str()), Some(&base));
        assert_eq!(from_env.geode.as_deref(), Some("/env/geode.gmdl"));
        assert_eq!(from_env.glint, None);
        assert!(from_env.zero_model);

        // Explicit nonexistent GAUGE_GENERATION does NOT leak user_dir/generation.json.
        let missing = base.join("does_not_exist.json");
        let from_missing =
            LocalModelsConfig::load_from_user_dir_with(Some(missing.as_os_str()), Some(&base));
        assert_eq!(from_missing, LocalModelsConfig::default());

        let _ = std::fs::remove_dir_all(&base);
    }
}
