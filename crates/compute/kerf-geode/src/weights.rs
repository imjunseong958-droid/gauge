//! GEODE 4.0 weight unpacking, JSON config + `geode_hyper[32]` loading, activation helpers,
//! and deterministic synthetic `.kmdl` capsule builder for tests and benchmarks.

use crate::generated::{
    GeodeConfig, GEODE_EDGE_OUT_CHANNELS, GEODE_EDGE_SCALARS, GEODE_HYPER_LEN, GEODE_MODEL_FAMILY,
    GEODE_MODEL_GENERATION, GEODE_MODEL_VERSION, GEODE_MOM_OUT_CHANNELS, GEODE_MOM_SCALARS,
    GEODE_NODE_SCALARS, GEODE_NONCOMMERCIAL_LICENSE, GEODE_RG_GAIN_HIDDEN, GEODE_RG_GAIN_SCALARS,
    GEODE_SGS_OUT_CHANNELS, GEODE_SGS_SCALARS, GEODE_SPD_OUT_CHANNELS,
};
use kerf_kmdl::{ModelCapsule, TensorDType};

#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub(crate) fn dense_layer_silu(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    d_in: usize,
    d_out: usize,
    act: bool,
    out: &mut [f32],
) {
    let (x_chunks, x_rem) = x[..d_in].as_chunks::<4>();
    for (row, (&bo, slot)) in w
        .chunks_exact(d_in)
        .zip(b.iter().zip(out.iter_mut()))
        .take(d_out)
    {
        let (r_chunks, r_rem) = row.as_chunks::<4>();
        let (mut a0, mut a1, mut a2, mut a3) = (bo, 0.0f32, 0.0f32, 0.0f32);
        for (rc, xc) in r_chunks.iter().zip(x_chunks) {
            a0 += rc[0] * xc[0];
            a1 += rc[1] * xc[1];
            a2 += rc[2] * xc[2];
            a3 += rc[3] * xc[3];
        }
        let mut acc = (a0 + a1) + (a2 + a3);
        for (&wi, &xi) in r_rem.iter().zip(x_rem) {
            acc += wi * xi;
        }
        *slot = if act { silu_f32(acc) } else { acc };
    }
}

/// Track 8/12 continuous scale-invariant RG coarse-gain MLP (`4 -> 8 -> 1`, 49 parameters).
#[derive(Clone, Debug)]
pub(crate) struct GeodeRgGainWeights {
    pub w0: Vec<f32>,
    pub b0: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub hidden: usize,
}

/// Track 10 Metriplectic / GENERIC `(L, M, e_sgs)` wave-packet SGS closure head (`8 -> H -> 3`).
#[derive(Clone, Debug)]
pub(crate) struct GeodeSgsWeights {
    pub w0: Vec<f32>,
    pub b0: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub hidden: usize,
}

/// Unpacked `f32` weights for a validated GEODE 4.0 `.kmdl` archive.
#[derive(Clone, Debug)]
pub struct GeodeWeights {
    pub model_id: String,
    pub version: String,
    pub digest_sha256: [u8; 32],
    pub cfg: GeodeConfig,
    pub edge_w0: Vec<f32>,
    pub edge_b0: Vec<f32>,
    pub edge_w1: Vec<f32>,
    pub edge_b1: Vec<f32>,
    pub edge_w2: Vec<f32>,
    pub edge_b2: Vec<f32>,
    pub node_w0: Vec<f32>,
    pub node_b0: Vec<f32>,
    pub node_w1: Vec<f32>,
    pub node_b1: Vec<f32>,
    pub spd_w: Vec<f32>,
    pub spd_b: Vec<f32>,
    pub mom_enc_w: Option<Vec<f32>>,
    pub mom_enc_b: Option<Vec<f32>>,
    pub mom_hidden: usize,
    pub mom_w: Option<Vec<f32>>,
    pub mom_b: Option<Vec<f32>>,
    pub mem_gate_w: Option<Vec<f32>>,
    pub mem_gate_b: Option<Vec<f32>>,
    pub mem_cand_w: Option<Vec<f32>>,
    pub mem_cand_b: Option<Vec<f32>>,
    pub coarsest_reg_logit: f32,
    pub(crate) rg_gain: Option<GeodeRgGainWeights>,
    pub coarse_gain_logits: Vec<f32>,
    pub coarse_poly_logits: Vec<f32>,
    pub(crate) sgs_flux: Option<GeodeSgsWeights>,
}

/// Parse a numeric `major.minor[.patch]` version tag.
pub fn parse_geode_version(version: &str) -> Result<(u32, u32), String> {
    let trimmed = version.trim();
    let mut parts = trimmed.split('.');
    let major = parts
        .next()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<u32>().ok());
    let minor = parts
        .next()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<u32>().ok());
    let patch_ok = match parts.next() {
        None => true,
        Some(p) => {
            !p.is_empty()
                && p.bytes().all(|b| b.is_ascii_digit())
                && p.parse::<u32>().is_ok()
                && parts.next().is_none()
        }
    };
    match (major, minor, patch_ok) {
        (Some(maj), Some(min), true) => Ok((maj, min)),
        _ => Err(format!(
            "GEODE version must use numeric major.minor[.patch], got '{version}'"
        )),
    }
}

fn check_len(name: &str, got: usize, expected: usize) -> Result<(), String> {
    if got != expected {
        return Err(format!(
            "GEODE 4.0 tensor '{name}' length mismatch: got {got}, expected {expected}"
        ));
    }
    Ok(())
}

impl GeodeWeights {
    /// Validate and unpack a GEODE 4.0 [`ModelCapsule`] under the single-active-generation policy.
    pub fn from_capsule(capsule: &ModelCapsule) -> Result<Self, String> {
        let m = &capsule.manifest;
        if !m.family.is_empty() && !m.family.eq_ignore_ascii_case(GEODE_MODEL_FAMILY) {
            return Err(format!(
                "expected .kmdl family '{GEODE_MODEL_FAMILY}', got '{}'",
                m.family
            ));
        }
        let (maj, _) = parse_geode_version(&m.version)?;
        if maj != GEODE_MODEL_GENERATION {
            return Err(format!(
                "GEODE single-generation runtime requires {GEODE_MODEL_GENERATION}.x capsules, got '{}' (re-export with GEODE {GEODE_MODEL_VERSION})",
                m.version
            ));
        }

        let cfg: GeodeConfig = if let Some(parsed) = capsule
            .config_as::<GeodeConfig>()
            .map_err(|e| format!("parsing GEODE 4.0 manifest.config JSON: {e}"))?
        {
            parsed
        } else {
            let hp = capsule
                .tensor_f32("geode_hyper")
                .map_err(|e| format!("missing manifest.config and geode_hyper tensor: {e}"))?;
            GeodeConfig::from_geode4_hyper_tensor(&hp)?
        };

        let (hn, he) = (cfg.hidden_node, cfg.hidden_edge);
        let dm = if cfg.use_momentum_head {
            cfg.effective_mem_dim()
        } else {
            0
        };
        if hn == 0 || he == 0 {
            return Err("GEODE hidden_node and hidden_edge must be > 0".to_owned());
        }
        let has = |name: &str| capsule.tensor_spec(name).is_ok();
        let load = |name: &str| -> Result<Vec<f32>, String> {
            capsule
                .tensor_f32(name)
                .map_err(|e| format!("loading GEODE tensor '{name}': {e}"))
        };

        let edge_w0 = load("edge_mlp.0.weight")?;
        let edge_b0 = load("edge_mlp.0.bias")?;
        let edge_w1 = load("edge_mlp.2.weight")?;
        let edge_b1 = load("edge_mlp.2.bias")?;
        let edge_w2 = load("edge_mlp.4.weight")?;
        let edge_b2 = load("edge_mlp.4.bias")?;
        check_len("edge_mlp.0.weight", edge_w0.len(), he * GEODE_EDGE_SCALARS)?;
        check_len("edge_mlp.0.bias", edge_b0.len(), he)?;
        check_len("edge_mlp.2.weight", edge_w1.len(), he * he)?;
        check_len("edge_mlp.2.bias", edge_b1.len(), he)?;
        check_len(
            "edge_mlp.4.weight",
            edge_w2.len(),
            GEODE_EDGE_OUT_CHANNELS * he,
        )?;
        check_len("edge_mlp.4.bias", edge_b2.len(), GEODE_EDGE_OUT_CHANNELS)?;

        // Track 13: residual-free NodeMLP takes strictly GEODE_NODE_SCALARS (= 15) inputs.
        let node_w0 = load("node_enc.0.weight")?;
        let node_b0 = load("node_enc.0.bias")?;
        let node_w1 = load("node_enc.2.weight")?;
        let node_b1 = load("node_enc.2.bias")?;
        let spd_w = load("spd_head.weight")?;
        let spd_b = load("spd_head.bias")?;
        check_len("node_enc.0.weight", node_w0.len(), hn * GEODE_NODE_SCALARS)?;
        check_len("node_enc.0.bias", node_b0.len(), hn)?;
        check_len("node_enc.2.weight", node_w1.len(), hn * hn)?;
        check_len("node_enc.2.bias", node_b1.len(), hn)?;
        check_len("spd_head.weight", spd_w.len(), GEODE_SPD_OUT_CHANNELS * hn)?;
        check_len("spd_head.bias", spd_b.len(), GEODE_SPD_OUT_CHANNELS)?;

        let (mom_enc_w, mom_enc_b, mom_hidden, mom_w, mom_b) =
            if cfg.use_momentum_head && has("mom_enc.0.weight") && has("mom_head.weight") {
                let ew = load("mom_enc.0.weight")?;
                let eb = load("mom_enc.0.bias")?;
                let hm = eb.len();
                if hm == 0 {
                    return Err("mom_enc.0.bias cannot be empty".to_owned());
                }
                check_len("mom_enc.0.weight", ew.len(), hm * (GEODE_MOM_SCALARS + dm))?;
                let mw = load("mom_head.weight")?;
                let mb = load("mom_head.bias")?;
                check_len("mom_head.weight", mw.len(), GEODE_MOM_OUT_CHANNELS * hm)?;
                check_len("mom_head.bias", mb.len(), GEODE_MOM_OUT_CHANNELS)?;
                (Some(ew), Some(eb), hm, Some(mw), Some(mb))
            } else {
                (None, None, 0, None, None)
            };

        let (mem_gate_w, mem_gate_b, mem_cand_w, mem_cand_b) =
            if dm > 0 && mom_hidden > 0 && has("mem_gate.weight") {
                let gw = load("mem_gate.weight")?;
                let gb = load("mem_gate.bias")?;
                let cw = load("mem_cand.weight")?;
                let cb = load("mem_cand.bias")?;
                check_len("mem_gate.weight", gw.len(), dm * (mom_hidden + dm))?;
                check_len("mem_gate.bias", gb.len(), dm)?;
                check_len("mem_cand.weight", cw.len(), dm * (mom_hidden + dm))?;
                check_len("mem_cand.bias", cb.len(), dm)?;
                (Some(gw), Some(gb), Some(cw), Some(cb))
            } else {
                (None, None, None, None)
            };

        let coarsest_reg_logit = if has("coarsest_reg_logit") {
            let v = load("coarsest_reg_logit")?;
            check_len("coarsest_reg_logit", v.len(), 1)?;
            v[0]
        } else {
            -4.5
        };

        let rg_gain = if cfg.use_continuous_rg_gain && has("rg_gain_mlp.0.weight") {
            let w0 = load("rg_gain_mlp.0.weight")?;
            let b0 = load("rg_gain_mlp.0.bias")?;
            let w1 = load("rg_gain_mlp.2.weight")?;
            let b1 = load("rg_gain_mlp.2.bias")?;
            let hidden = b0.len();
            if hidden == 0 {
                return Err("rg_gain_mlp.0.bias cannot be empty".to_owned());
            }
            check_len(
                "rg_gain_mlp.0.weight",
                w0.len(),
                hidden * GEODE_RG_GAIN_SCALARS,
            )?;
            check_len("rg_gain_mlp.2.weight", w1.len(), hidden)?;
            check_len("rg_gain_mlp.2.bias", b1.len(), 1)?;
            Some(GeodeRgGainWeights {
                w0,
                b0,
                w1,
                b1,
                hidden,
            })
        } else {
            None
        };

        let coarse_gain_logits = if has("coarse_gain_logits") {
            load("coarse_gain_logits")?
        } else {
            Vec::new()
        };

        let coarse_poly_logits = if has("coarse_poly_logits") {
            load("coarse_poly_logits")?
        } else {
            Vec::new()
        };

        let sgs_flux = if cfg.use_sgs_flux_head && has("sgs_flux_head.0.weight") {
            let w0 = load("sgs_flux_head.0.weight")?;
            let b0 = load("sgs_flux_head.0.bias")?;
            let w1 = load("sgs_flux_head.2.weight")?;
            let b1 = load("sgs_flux_head.2.bias")?;
            let hidden = b0.len();
            if hidden == 0 {
                return Err("sgs_flux_head.0.bias cannot be empty".to_owned());
            }
            check_len(
                "sgs_flux_head.0.weight",
                w0.len(),
                hidden * GEODE_SGS_SCALARS,
            )?;
            check_len(
                "sgs_flux_head.2.weight",
                w1.len(),
                GEODE_SGS_OUT_CHANNELS * hidden,
            )?;
            check_len("sgs_flux_head.2.bias", b1.len(), GEODE_SGS_OUT_CHANNELS)?;
            Some(GeodeSgsWeights {
                w0,
                b0,
                w1,
                b1,
                hidden,
            })
        } else {
            None
        };

        Ok(Self {
            model_id: m.model_id.clone(),
            version: m.version.clone(),
            digest_sha256: capsule.digest_sha256,
            cfg,
            edge_w0,
            edge_b0,
            edge_w1,
            edge_b1,
            edge_w2,
            edge_b2,
            node_w0,
            node_b0,
            node_w1,
            node_b1,
            spd_w,
            spd_b,
            mom_enc_w,
            mom_enc_b,
            mom_hidden,
            mom_w,
            mom_b,
            mem_gate_w,
            mem_gate_b,
            mem_cand_w,
            mem_cand_b,
            coarsest_reg_logit,
            rg_gain,
            coarse_gain_logits,
            coarse_poly_logits,
            sgs_flux,
        })
    }

    #[inline]
    pub fn effective_mom_mem_dim(&self) -> usize {
        if self.has_momentum_head() && self.mem_gate_w.is_some() && self.mem_cand_w.is_some() {
            self.cfg.effective_mem_dim()
        } else {
            0
        }
    }

    #[inline]
    pub fn has_momentum_head(&self) -> bool {
        self.cfg.use_momentum_head
            && self.mom_hidden > 0
            && self.mom_enc_w.is_some()
            && self.mom_enc_b.is_some()
            && self.mom_w.is_some()
            && self.mom_b.is_some()
    }

    #[inline]
    pub fn has_sgs_flux_head(&self) -> bool {
        self.cfg.use_sgs_flux_head && self.sgs_flux.is_some()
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

/// Build a deterministic, verified GEODE 4.0 `.kmdl` capsule (initialized near the textbook
/// Gamblet Galerkin V-cycle matching `GeodeSolver._init_near_optimal_vcycle`) with both JSON
/// `manifest.config` and `geode_hyper[32]` tensors.
pub fn build_geode_capsule(
    model_id: &str,
    cfg: GeodeConfig,
    use_f16: bool,
    seed: u64,
) -> Result<ModelCapsule, String> {
    let (hn, he) = (cfg.hidden_node, cfg.hidden_edge);
    let dm = if cfg.use_momentum_head {
        cfg.effective_mem_dim()
    } else {
        0
    };
    let mut rng = DetPrng(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut builder = ModelCapsule::builder(model_id, GEODE_MODEL_VERSION, GEODE_MODEL_FAMILY)
        .with_config(&cfg)
        .with_metadata("family", "GEODE")
        .with_metadata("generation", GEODE_MODEL_GENERATION.to_string())
        .with_metadata("license", GEODE_NONCOMMERCIAL_LICENSE)
        .with_metadata("weight_dtype", if use_f16 { "f16" } else { "f32" });

    let push = |b: kerf_kmdl::ModelCapsuleBuilder, name: &str, shape: Vec<u32>, data: &[f32]| {
        if use_f16 {
            b.add_tensor_f16_from_f32(name, shape, data)
        } else {
            b.add_tensor_f32(name, shape, data)
        }
    };

    let s_e0 = (2.0 / GEODE_EDGE_SCALARS as f32).sqrt() * 0.25;
    let s_eh = (2.0 / he.max(1) as f32).sqrt() * 0.25;
    builder = push(
        builder,
        "edge_mlp.0.weight",
        vec![he as u32, GEODE_EDGE_SCALARS as u32],
        &rng.vec(he * GEODE_EDGE_SCALARS, s_e0),
    );
    builder = push(builder, "edge_mlp.0.bias", vec![he as u32], &vec![0.0; he]);
    builder = push(
        builder,
        "edge_mlp.2.weight",
        vec![he as u32, he as u32],
        &rng.vec(he * he, s_eh),
    );
    builder = push(builder, "edge_mlp.2.bias", vec![he as u32], &vec![0.0; he]);
    builder = push(
        builder,
        "edge_mlp.4.weight",
        vec![GEODE_EDGE_OUT_CHANNELS as u32, he as u32],
        &vec![0.0; GEODE_EDGE_OUT_CHANNELS * he],
    );
    builder = push(
        builder,
        "edge_mlp.4.bias",
        vec![GEODE_EDGE_OUT_CHANNELS as u32],
        &[1.8, 1.8, 1.5, -0.5],
    );

    let s_n0 = (2.0 / GEODE_NODE_SCALARS as f32).sqrt() * 0.25;
    let s_nh = (2.0 / hn.max(1) as f32).sqrt() * 0.25;
    builder = push(
        builder,
        "node_enc.0.weight",
        vec![hn as u32, GEODE_NODE_SCALARS as u32],
        &rng.vec(hn * GEODE_NODE_SCALARS, s_n0),
    );
    builder = push(builder, "node_enc.0.bias", vec![hn as u32], &vec![0.0; hn]);
    builder = push(
        builder,
        "node_enc.2.weight",
        vec![hn as u32, hn as u32],
        &rng.vec(hn * hn, s_nh),
    );
    builder = push(builder, "node_enc.2.bias", vec![hn as u32], &vec![0.0; hn]);
    builder = push(
        builder,
        "spd_head.weight",
        vec![GEODE_SPD_OUT_CHANNELS as u32, hn as u32],
        &rng.vec(GEODE_SPD_OUT_CHANNELS * hn, 0.01),
    );
    builder = push(
        builder,
        "spd_head.bias",
        vec![GEODE_SPD_OUT_CHANNELS as u32],
        &[0.90, 0.85, 2.20, 0.38, 0.38],
    );
    builder = push(builder, "coarsest_reg_logit", vec![1], &[-4.5]);

    if cfg.use_multigrid && cfg.use_continuous_rg_gain {
        builder = push(
            builder,
            "rg_gain_mlp.0.weight",
            vec![GEODE_RG_GAIN_HIDDEN as u32, GEODE_RG_GAIN_SCALARS as u32],
            &rng.vec(GEODE_RG_GAIN_HIDDEN * GEODE_RG_GAIN_SCALARS, 0.15),
        );
        builder = push(
            builder,
            "rg_gain_mlp.0.bias",
            vec![GEODE_RG_GAIN_HIDDEN as u32],
            &[0.0; GEODE_RG_GAIN_HIDDEN],
        );
        builder = push(
            builder,
            "rg_gain_mlp.2.weight",
            vec![1, GEODE_RG_GAIN_HIDDEN as u32],
            &[0.0; GEODE_RG_GAIN_HIDDEN],
        );
        builder = push(builder, "rg_gain_mlp.2.bias", vec![1], &[0.54]);
    } else if cfg.use_multigrid {
        let n_cg = cfg.max_levels.max(cfg.num_levels).saturating_sub(1).max(1);
        builder = push(
            builder,
            "coarse_gain_logits",
            vec![n_cg as u32],
            &vec![0.54; n_cg],
        );
    }

    if cfg.use_multigrid && cfg.coarse_poly_order > 0 {
        let poly: Vec<f32> = (0..cfg.coarse_poly_order)
            .map(|k| -0.4 - 0.6 * k as f32)
            .collect();
        builder = push(
            builder,
            "coarse_poly_logits",
            vec![cfg.coarse_poly_order as u32],
            &poly,
        );
    }

    if cfg.use_momentum_head {
        let hm = he.max(16);
        let mom_in = GEODE_MOM_SCALARS + dm;
        let s_m0 = (2.0 / mom_in as f32).sqrt() * 0.25;
        builder = push(
            builder,
            "mom_enc.0.weight",
            vec![hm as u32, mom_in as u32],
            &rng.vec(hm * mom_in, s_m0),
        );
        builder = push(builder, "mom_enc.0.bias", vec![hm as u32], &vec![0.0; hm]);
        builder = push(
            builder,
            "mom_head.weight",
            vec![GEODE_MOM_OUT_CHANNELS as u32, hm as u32],
            &vec![0.0; GEODE_MOM_OUT_CHANNELS * hm],
        );
        builder = push(
            builder,
            "mom_head.bias",
            vec![GEODE_MOM_OUT_CHANNELS as u32],
            &[0.0; GEODE_MOM_OUT_CHANNELS],
        );
        if dm > 0 {
            let mh = hm + dm;
            builder = push(
                builder,
                "mem_gate.weight",
                vec![dm as u32, mh as u32],
                &rng.vec(dm * mh, 0.08),
            );
            builder = push(builder, "mem_gate.bias", vec![dm as u32], &vec![-0.5; dm]);
            builder = push(
                builder,
                "mem_cand.weight",
                vec![dm as u32, mh as u32],
                &rng.vec(dm * mh, 0.08),
            );
            builder = push(builder, "mem_cand.bias", vec![dm as u32], &vec![0.0; dm]);
        }
    }

    if cfg.use_sgs_flux_head {
        let hs = (he / 2).max(8);
        builder = push(
            builder,
            "sgs_flux_head.0.weight",
            vec![hs as u32, GEODE_SGS_SCALARS as u32],
            &rng.vec(hs * GEODE_SGS_SCALARS, 0.15),
        );
        builder = push(
            builder,
            "sgs_flux_head.0.bias",
            vec![hs as u32],
            &vec![0.0; hs],
        );
        builder = push(
            builder,
            "sgs_flux_head.2.weight",
            vec![GEODE_SGS_OUT_CHANNELS as u32, hs as u32],
            &rng.vec(GEODE_SGS_OUT_CHANNELS * hs, 0.02),
        );
        builder = push(
            builder,
            "sgs_flux_head.2.bias",
            vec![GEODE_SGS_OUT_CHANNELS as u32],
            &[-2.2, 0.0, -2.5],
        );
    }

    let hyper_arr = cfg.to_geode4_hyper_tensor();
    builder = builder.add_tensor_f32("geode_hyper", vec![GEODE_HYPER_LEN as u32], &hyper_arr);
    let capsule = builder.build().map_err(|e| e.to_string())?;
    debug_assert!(capsule
        .manifest
        .tensors
        .iter()
        .all(|t| matches!(t.dtype, TensorDType::F16 | TensorDType::F32)));
    Ok(capsule)
}
