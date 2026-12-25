//! Pure GEODE 0006 weight unpacking (`fm.*` + `mz.*`), JSON `manifest.config` loading,
//! and deterministic `.gmdl` capsule builder for tests and benchmarks.

use crate::deflation::{append_fm_tensors, GeodeFmWeights};
use crate::generated::{
    GeodeConfig, GeodeFMConfig, MoriZwanzigConfig, GEODE_AXIOM_COUNT, GEODE_FM_NODE_FEATURES,
    GEODE_MODEL_FAMILY, GEODE_MODEL_GENERATION, GEODE_MODEL_VERSION, GEODE_NONCOMMERCIAL_LICENSE,
};
use gauge_gmdl::{ModelCapsule, ModelCapsuleBuilder};

/// Unpacked GEODE 0006 Mori–Zwanzig internal-state (`z_c`) + graph nonlocal passive GENERIC
/// closure weights (`mz.*`), matching `geode/closure/mori_zwanzig.py` tensor-for-tensor.
#[derive(Clone, Debug)]
pub(crate) struct GeodeMzWeights {
    pub cfg: MoriZwanzigConfig,
    pub l_q_raw: Vec<f32>,
    pub a_j: Vec<f32>,
    pub l_rz_raw: Vec<f32>,
    pub l_rp_raw: Vec<f32>,
    pub b_z: Vec<f32>,
    pub b_z_nbr: Vec<f32>,
}

impl GeodeMzWeights {
    pub fn from_capsule(
        capsule: &ModelCapsule,
        cfg: MoriZwanzigConfig,
    ) -> Result<Option<Self>, String> {
        if capsule.tensor_spec("mz.L_Q_raw").is_err() {
            return Ok(None);
        }
        let (d, dz) = (cfg.state_dim.max(1), cfg.internal_dim.max(1));
        let load = |name: &str, want: usize| -> Result<Vec<f32>, String> {
            let v = capsule
                .tensor_f32(name)
                .map_err(|e| format!("loading GEODE 0006 MZ tensor '{name}': {e}"))?;
            if v.len() != want {
                return Err(format!(
                    "GEODE 0006 MZ tensor '{name}' length mismatch: got {}, expected {want}",
                    v.len()
                ));
            }
            Ok(v)
        };
        Ok(Some(Self {
            cfg,
            l_q_raw: load("mz.L_Q_raw", dz * dz)?,
            a_j: load("mz.A_J", dz * dz)?,
            l_rz_raw: load("mz.L_Rz_raw", dz * dz)?,
            l_rp_raw: load("mz.L_Rp_raw", d * d)?,
            b_z: load("mz.B_z", dz * d)?,
            b_z_nbr: load("mz.B_z_nbr", dz * d)?,
        }))
    }
}

/// Append deterministically initialized canonical 6-tensor `mz.*` weights matching
/// `geode/closure/mori_zwanzig.py::MoriZwanzigClosure.canonical_tensors()`.
pub(crate) fn append_mz_tensors<F>(
    mut builder: ModelCapsuleBuilder,
    cfg: MoriZwanzigConfig,
    use_f16: bool,
    mut next_vec: F,
) -> ModelCapsuleBuilder
where
    F: FnMut(usize, f32) -> Vec<f32>,
{
    let push = |b: ModelCapsuleBuilder, name: &str, shape: Vec<u32>, data: &[f32]| {
        if use_f16 {
            b.add_tensor_f16_from_f32(name, shape, data)
        } else {
            b.add_tensor_f32(name, shape, data)
        }
    };
    let (d, dz) = (cfg.state_dim.max(1), cfg.internal_dim.max(1));
    let diag_mat = |m: usize, val: f32| {
        let mut out = vec![0.0f32; m * m];
        for i in 0..m {
            out[i * m + i] = val;
        }
        out
    };
    let (du, dzu) = (d as u32, dz as u32);
    builder = push(builder, "mz.L_Q_raw", vec![dzu, dzu], &diag_mat(dz, 0.5));
    builder = push(builder, "mz.A_J", vec![dzu, dzu], &next_vec(dz * dz, 0.15));
    builder = push(builder, "mz.L_Rz_raw", vec![dzu, dzu], &diag_mat(dz, 0.25));
    builder = push(builder, "mz.L_Rp_raw", vec![du, du], &diag_mat(d, 0.1));
    builder = push(builder, "mz.B_z", vec![dzu, du], &next_vec(dz * d, 0.15));
    push(
        builder,
        "mz.B_z_nbr",
        vec![dzu, du],
        &next_vec(dz * d, 0.15),
    )
}

/// Unpacked `f32` weights for a validated pure GEODE 0006 `.gmdl` archive (`fm.*` + `mz.*`).
#[derive(Clone, Debug)]
pub struct GeodeWeights {
    pub model_id: String,
    pub version: String,
    pub digest_sha256: [u8; 32],
    /// Whether any tensor in the source `.gmdl` archive was stored in `TensorDType::F16`.
    pub quantized_fp16: bool,
    pub cfg: GeodeConfig,
    pub(crate) fm: Option<GeodeFmWeights>,
    pub(crate) mz: Option<GeodeMzWeights>,
}

/// Parse a 4-digit zero-padded sequential GEODE revision tag (`0001`..`9999`).
pub fn parse_geode_version(version: &str) -> Result<u32, String> {
    let trimmed = version.trim();
    if trimmed.len() == 4
        && trimmed.bytes().all(|b| b.is_ascii_digit())
        && let Ok(rev) = trimmed.parse::<u32>()
        && rev >= 1
    {
        return Ok(rev);
    }
    Err(format!(
        "GEODE version must be a 4-digit zero-padded revision starting at 0001, got '{version}'"
    ))
}

impl GeodeWeights {
    /// Validate and unpack a pure GEODE 0006 [`ModelCapsule`] under the single-active-revision policy.
    pub fn from_capsule(capsule: &ModelCapsule) -> Result<Self, String> {
        let m = &capsule.manifest;
        if !m.family.is_empty() && !m.family.eq_ignore_ascii_case(GEODE_MODEL_FAMILY) {
            return Err(format!(
                "expected .gmdl family '{GEODE_MODEL_FAMILY}', got '{}'",
                m.family
            ));
        }
        let rev = parse_geode_version(&m.version)?;
        if rev != GEODE_MODEL_GENERATION {
            return Err(format!(
                "GEODE single-generation runtime requires version {GEODE_MODEL_VERSION} capsules, got '{}' (re-export with GEODE {GEODE_MODEL_VERSION})",
                m.version
            ));
        }

        let cfg: GeodeConfig = capsule
            .config_as::<GeodeConfig>()
            .map_err(|e| format!("parsing GEODE {GEODE_MODEL_VERSION} manifest.config JSON: {e}"))?
            .ok_or_else(|| {
                format!("GEODE {GEODE_MODEL_VERSION} capsule missing required JSON manifest.config")
            })?;

        let fm = match cfg.fm_config {
            Some(fm_cfg) => GeodeFmWeights::from_capsule(capsule, fm_cfg)?,
            None => None,
        };
        let mz = match cfg.mz_config {
            Some(mz_cfg) => GeodeMzWeights::from_capsule(capsule, mz_cfg)?,
            None => None,
        };

        if fm.is_none() && mz.is_none() {
            return Err(format!(
                "GEODE {GEODE_MODEL_VERSION} capsule '{}' contains no active weight namespaces (expected fm.* and/or mz.* tensors)",
                m.model_id
            ));
        }

        let quantized_fp16 = m
            .tensors
            .iter()
            .any(|t| t.dtype == gauge_gmdl::TensorDType::F16);

        Ok(Self {
            model_id: m.model_id.clone(),
            version: m.version.clone(),
            digest_sha256: capsule.digest_sha256,
            quantized_fp16,
            cfg,
            fm,
            mz,
        })
    }

    #[inline]
    pub fn has_fm_deflation(&self) -> bool {
        self.fm.is_some()
    }

    #[inline]
    pub fn has_fm_warm_start(&self) -> bool {
        self.fm.as_ref().is_some_and(|fm| fm.warm_head_w.is_some())
    }

    #[inline]
    pub fn has_mori_zwanzig(&self) -> bool {
        self.mz.is_some()
    }
}

struct DetPrng(u64);

impl DetPrng {
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((self.0 >> 33) as f32) / ((1u64 << 31) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

/// Build a deterministic, SHA-256-verified pure GEODE 0006 `.gmdl` capsule containing ONLY
/// `fm.*` (Transolver-3 deflation) and/or `mz.*` (Mori–Zwanzig GENERIC closure) tensors.
pub fn build_geode_0006_capsule(
    model_id: &str,
    fm_cfg: Option<GeodeFMConfig>,
    mz_cfg: Option<MoriZwanzigConfig>,
    use_f16: bool,
    seed: u64,
) -> Result<ModelCapsule, String> {
    if fm_cfg.is_none() && mz_cfg.is_none() {
        return Err("GEODE 0006 capsule requires fm_cfg and/or mz_cfg".to_owned());
    }
    let cfg = GeodeConfig {
        fm_config: fm_cfg,
        mz_config: mz_cfg,
    };
    let mut rng = DetPrng(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut builder = ModelCapsule::builder(model_id, GEODE_MODEL_VERSION, GEODE_MODEL_FAMILY)
        .with_config(&cfg)
        .with_metadata("family", "GEODE")
        .with_metadata("generation", GEODE_MODEL_VERSION)
        .with_metadata("license", GEODE_NONCOMMERCIAL_LICENSE)
        .with_metadata(
            "domain_partition",
            "5+2 (ZeroModel Exterior-GENERIC + GEODE + GLINT)",
        )
        .with_metadata("weight_dtype", if use_f16 { "f16" } else { "f32" })
        .with_metadata("fm_node_features", GEODE_FM_NODE_FEATURES.to_string())
        .with_metadata("axiom_count", GEODE_AXIOM_COUNT.to_string())
        .with_metadata("has_fm", if fm_cfg.is_some() { "1" } else { "0" })
        .with_metadata("has_mz", if mz_cfg.is_some() { "1" } else { "0" });

    if let Some(fc) = fm_cfg {
        builder = append_fm_tensors(builder, fc, use_f16, |n, scale| rng.vec(n, scale));
    }
    if let Some(mc) = mz_cfg {
        builder = append_mz_tensors(builder, mc, use_f16, |n, scale| rng.vec(n, scale));
    }
    builder.build().map_err(|e| e.to_string())
}
