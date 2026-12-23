//! GEODE 0006 Transolver-3 Associative/Tiled Physics-Token Operator-Space Deflation (`fm.*`).
//!
//! Computes an $O(N)$-memory, resolution-independent, $O(3)$-invariant, dimensionless low-rank
//! deflation basis $V_\theta \in \mathbb{R}^{N \times r}$ conditioned on the canonical 8-Axiom
//! prompt (`T, D, P, W, E, S, M, R` or coupled bitwise OR), then applies Jacobi smoothing,
//! deterministic near-nullspace injection $V_{\text{null}}$, and exact FP64 Galerkin assembly
//! (`DeflationBasis::from_raw_columns`) ready for [`kerf_sim::accel::BnnDeflatedOperator`].

use crate::generated::{GeodeFMConfig, GEODE_AXIOM_COUNT, GEODE_FM_NODE_FEATURES};
use crate::weights::{dense_layer_silu, silu_f32};
use kerf_kmdl::{ModelCapsule, ModelCapsuleBuilder};
use kerf_sim::accel::{DeflationBasis, DimensionlessOperatorSpec, SimSolveResult};

/// One Transolver-3 associative Physics-Token attention layer.
#[derive(Clone, Debug)]
pub(crate) struct FmTokenLayerWeights {
    pub slice_w: Vec<f32>,
    pub slice_b: Vec<f32>,
    pub token_q_w: Vec<f32>,
    pub token_k_w: Vec<f32>,
    pub token_v_w: Vec<f32>,
    pub out_w: Vec<f32>,
    pub out_b: Vec<f32>,
}

/// Unpacked `fm.*` weights for a GEODE 0006 `.kmdl` capsule.
#[derive(Clone, Debug)]
pub(crate) struct GeodeFmWeights {
    pub cfg: GeodeFMConfig,
    pub in_w: Vec<f32>,
    pub in_b: Vec<f32>,
    pub axiom_w: Vec<f32>,
    pub axiom_b: Vec<f32>,
    pub layers: Vec<FmTokenLayerWeights>,
    pub basis_w: Vec<f32>,
    pub basis_b: Vec<f32>,
}

fn check_fm_len(name: &str, got: usize, expected: usize) -> Result<(), String> {
    if got != expected {
        return Err(format!(
            "GEODE 0006 FM tensor '{name}' length mismatch: got {got}, expected {expected}"
        ));
    }
    Ok(())
}

impl GeodeFmWeights {
    /// Load optional `fm.*` weights from `capsule` when `cfg` is present and tensors exist.
    pub fn from_capsule(
        capsule: &ModelCapsule,
        cfg: GeodeFMConfig,
    ) -> Result<Option<Self>, String> {
        if capsule.tensor_spec("fm.in_proj.weight").is_err() {
            return Ok(None);
        }
        let load = |name: &str| -> Result<Vec<f32>, String> {
            capsule
                .tensor_f32(name)
                .map_err(|e| format!("loading GEODE 0006 FM tensor '{name}': {e}"))
        };
        let d = cfg.d_model.max(1);
        let f_in = cfg.in_features.max(GEODE_FM_NODE_FEATURES);
        let m = cfg.num_tokens.max(1);
        let r = cfg.rank.max(1);

        let in_w = load("fm.in_proj.weight")?;
        let in_b = load("fm.in_proj.bias")?;
        check_fm_len("fm.in_proj.weight", in_w.len(), d * f_in)?;
        check_fm_len("fm.in_proj.bias", in_b.len(), d)?;

        let axiom_w = load("fm.axiom_emb.weight")?;
        let axiom_b = load("fm.axiom_emb.bias")?;
        check_fm_len("fm.axiom_emb.weight", axiom_w.len(), d * GEODE_AXIOM_COUNT)?;
        check_fm_len("fm.axiom_emb.bias", axiom_b.len(), d)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let sw = load(&format!("fm.layers.{l}.slice.weight"))?;
            let sb = load(&format!("fm.layers.{l}.slice.bias"))?;
            let qw = load(&format!("fm.layers.{l}.token_q.weight"))?;
            let kw = load(&format!("fm.layers.{l}.token_k.weight"))?;
            let vw = load(&format!("fm.layers.{l}.token_v.weight"))?;
            let ow = load(&format!("fm.layers.{l}.out_proj.weight"))?;
            let ob = load(&format!("fm.layers.{l}.out_proj.bias"))?;
            check_fm_len(&format!("fm.layers.{l}.slice.weight"), sw.len(), m * d)?;
            check_fm_len(&format!("fm.layers.{l}.slice.bias"), sb.len(), m)?;
            check_fm_len(&format!("fm.layers.{l}.token_q.weight"), qw.len(), d * d)?;
            check_fm_len(&format!("fm.layers.{l}.token_k.weight"), kw.len(), d * d)?;
            check_fm_len(&format!("fm.layers.{l}.token_v.weight"), vw.len(), d * d)?;
            check_fm_len(&format!("fm.layers.{l}.out_proj.weight"), ow.len(), d * d)?;
            check_fm_len(&format!("fm.layers.{l}.out_proj.bias"), ob.len(), d)?;
            layers.push(FmTokenLayerWeights {
                slice_w: sw,
                slice_b: sb,
                token_q_w: qw,
                token_k_w: kw,
                token_v_w: vw,
                out_w: ow,
                out_b: ob,
            });
        }

        let basis_w = load("fm.basis_head.weight")?;
        let basis_b = load("fm.basis_head.bias")?;
        check_fm_len("fm.basis_head.weight", basis_w.len(), r * d)?;
        check_fm_len("fm.basis_head.bias", basis_b.len(), r)?;

        Ok(Some(Self {
            cfg,
            in_w,
            in_b,
            axiom_w,
            axiom_b,
            layers,
            basis_w,
            basis_b,
        }))
    }
}

/// Append deterministically initialized `fm.*` tensors into a `.kmdl` capsule builder.
pub(crate) fn append_fm_tensors<F>(
    mut builder: ModelCapsuleBuilder,
    cfg: GeodeFMConfig,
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
    let d = cfg.d_model.max(1);
    let f_in = cfg.in_features.max(GEODE_FM_NODE_FEATURES);
    let m = cfg.num_tokens.max(1);
    let r = cfg.rank.max(1);
    let sd = (2.0 / d as f32).sqrt() * 0.25;

    builder = push(
        builder,
        "fm.in_proj.weight",
        vec![d as u32, f_in as u32],
        &next_vec(d * f_in, (2.0 / f_in as f32).sqrt() * 0.25),
    );
    builder = push(builder, "fm.in_proj.bias", vec![d as u32], &vec![0.0; d]);
    builder = push(
        builder,
        "fm.axiom_emb.weight",
        vec![d as u32, GEODE_AXIOM_COUNT as u32],
        &next_vec(d * GEODE_AXIOM_COUNT, 0.2),
    );
    builder = push(builder, "fm.axiom_emb.bias", vec![d as u32], &vec![0.0; d]);

    for l in 0..cfg.num_layers {
        builder = push(
            builder,
            &format!("fm.layers.{l}.slice.weight"),
            vec![m as u32, d as u32],
            &next_vec(m * d, sd),
        );
        builder = push(
            builder,
            &format!("fm.layers.{l}.slice.bias"),
            vec![m as u32],
            &vec![0.0; m],
        );
        builder = push(
            builder,
            &format!("fm.layers.{l}.token_q.weight"),
            vec![d as u32, d as u32],
            &next_vec(d * d, sd),
        );
        builder = push(
            builder,
            &format!("fm.layers.{l}.token_k.weight"),
            vec![d as u32, d as u32],
            &next_vec(d * d, sd),
        );
        builder = push(
            builder,
            &format!("fm.layers.{l}.token_v.weight"),
            vec![d as u32, d as u32],
            &next_vec(d * d, sd),
        );
        builder = push(
            builder,
            &format!("fm.layers.{l}.out_proj.weight"),
            vec![d as u32, d as u32],
            &next_vec(d * d, sd),
        );
        builder = push(
            builder,
            &format!("fm.layers.{l}.out_proj.bias"),
            vec![d as u32],
            &vec![0.0; d],
        );
    }
    builder = push(
        builder,
        "fm.basis_head.weight",
        vec![r as u32, d as u32],
        &next_vec(r * d, sd),
    );
    builder = push(builder, "fm.basis_head.bias", vec![r as u32], &vec![0.0; r]);
    builder
}

#[inline]
fn matvec_square(w: &[f32], x: &[f32], d: usize, out: &mut [f32]) {
    for (r, slot) in out.iter_mut().enumerate().take(d) {
        let row = &w[r * d..(r + 1) * d];
        let mut acc = 0.0f32;
        for c in 0..d {
            acc += row[c] * x[c];
        }
        *slot = acc;
    }
}

/// Evaluate Transolver-3 tiled Physics-Token forward pass on `op` and build a smoothed,
/// orthonormalized [`DeflationBasis`] with deterministic near-nullspace injection `v_null`.
pub(crate) fn build_fm_deflation_basis_cpu(
    fm: &GeodeFmWeights,
    op: &DimensionlessOperatorSpec,
    v_null: &[Vec<f64>],
) -> SimSolveResult<DeflationBasis> {
    let n = op.n;
    let d = fm.cfg.d_model.max(1);
    let m = fm.cfg.num_tokens.max(1);
    let r = fm.cfg.rank.max(1);
    let f_in = fm.cfg.in_features.max(GEODE_FM_NODE_FEATURES);
    let tile = fm.cfg.tile_size.max(64);

    let feats_12 = op.extract_node_features_12();
    let ax_prompt = op.axiom_mask.prompt_vector();
    let mut ax_emb = vec![0.0f32; d];
    dense_layer_silu(
        &ax_prompt,
        &fm.axiom_w,
        &fm.axiom_b,
        GEODE_AXIOM_COUNT,
        d,
        false,
        &mut ax_emb,
    );

    // Encode node embeddings h in R^{N x d}
    let mut h = vec![0.0f32; n * d];
    let mut x_pad = vec![0.0f32; f_in];
    for i in 0..n {
        x_pad[..GEODE_FM_NODE_FEATURES].copy_from_slice(
            &feats_12[i * GEODE_FM_NODE_FEATURES..(i + 1) * GEODE_FM_NODE_FEATURES],
        );
        let dst = &mut h[i * d..(i + 1) * d];
        dense_layer_silu(&x_pad, &fm.in_w, &fm.in_b, f_in, d, false, dst);
        for (hv, &av) in dst.iter_mut().zip(&ax_emb) {
            *hv = silu_f32(*hv + av);
        }
    }

    // Transolver-3 associative tiled Physics-Token layers (strictly O(N) memory).
    let mut logits = vec![0.0f32; m];
    let mut weights_m = vec![0.0f32; m];
    let mut tokens = vec![0.0f32; m * d];
    let mut token_mass = vec![0.0f32; m];
    let mut q_tok = vec![0.0f32; m * d];
    let mut k_tok = vec![0.0f32; m * d];
    let mut v_tok = vec![0.0f32; m * d];
    let mut attn_tok = vec![0.0f32; m * d];
    let mut scores = vec![0.0f32; m];
    let mut proj_buf = vec![0.0f32; d];
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();

    for layer in &fm.layers {
        tokens.fill(0.0);
        token_mass.fill(0.0);
        // Pass 1 (Tiled streaming slice): accumulate M global physics tokens without storing N x M.
        for tile_start in (0..n).step_by(tile) {
            let tile_end = (tile_start + tile).min(n);
            for i in tile_start..tile_end {
                let hi = &h[i * d..(i + 1) * d];
                dense_layer_silu(hi, &layer.slice_w, &layer.slice_b, d, m, false, &mut logits);
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f32;
                for (w, &l) in weights_m.iter_mut().zip(&logits) {
                    let e = (l - max_l).exp();
                    *w = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e.max(1e-12);
                for (t, w) in weights_m.iter_mut().enumerate() {
                    let wt = *w * inv_e;
                    token_mass[t] += wt;
                    let tok = &mut tokens[t * d..(t + 1) * d];
                    for (tv, &hv) in tok.iter_mut().zip(hi) {
                        *tv += wt * hv;
                    }
                }
            }
        }
        for t in 0..m {
            let inv_m = 1.0 / token_mass[t].max(1e-6);
            let tok = &mut tokens[t * d..(t + 1) * d];
            for tv in tok.iter_mut() {
                *tv *= inv_m;
            }
        }

        // Global Physics-Token self-attention (O(M^2 d)).
        for t in 0..m {
            let tok = &tokens[t * d..(t + 1) * d];
            matvec_square(&layer.token_q_w, tok, d, &mut q_tok[t * d..(t + 1) * d]);
            matvec_square(&layer.token_k_w, tok, d, &mut k_tok[t * d..(t + 1) * d]);
            matvec_square(&layer.token_v_w, tok, d, &mut v_tok[t * d..(t + 1) * d]);
        }
        for t in 0..m {
            let qt = &q_tok[t * d..(t + 1) * d];
            let mut max_s = f32::NEG_INFINITY;
            for s in 0..m {
                let ks = &k_tok[s * d..(s + 1) * d];
                let dot: f32 = qt.iter().zip(ks).map(|(&a, &b)| a * b).sum::<f32>() * inv_sqrt_d;
                scores[s] = dot;
                max_s = max_s.max(dot);
            }
            let mut sum_e = 0.0f32;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                sum_e += *sc;
            }
            let inv_e = 1.0 / sum_e.max(1e-12);
            let dst = &mut attn_tok[t * d..(t + 1) * d];
            dst.fill(0.0);
            for (s, &sc) in scores.iter().enumerate() {
                let wt = sc * inv_e;
                let vs = &v_tok[s * d..(s + 1) * d];
                for (dv, &vv) in dst.iter_mut().zip(vs) {
                    *dv += wt * vv;
                }
            }
        }

        // Pass 2 (Tiled deslice + residual update).
        for tile_start in (0..n).step_by(tile) {
            let tile_end = (tile_start + tile).min(n);
            for i in tile_start..tile_end {
                let hi = &mut h[i * d..(i + 1) * d];
                dense_layer_silu(hi, &layer.slice_w, &layer.slice_b, d, m, false, &mut logits);
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f32;
                for (w, &l) in weights_m.iter_mut().zip(&logits) {
                    let e = (l - max_l).exp();
                    *w = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e.max(1e-12);
                proj_buf.fill(0.0);
                for (t, &w) in weights_m.iter().enumerate() {
                    let wt = w * inv_e;
                    let at = &attn_tok[t * d..(t + 1) * d];
                    for (pv, &av) in proj_buf.iter_mut().zip(at) {
                        *pv += wt * av;
                    }
                }
                let mut delta = vec![0.0f32; d];
                dense_layer_silu(
                    &proj_buf,
                    &layer.out_w,
                    &layer.out_b,
                    d,
                    d,
                    true,
                    &mut delta,
                );
                for (hv, dv) in hi.iter_mut().zip(delta) {
                    *hv += dv;
                }
            }
        }
    }

    // Project node embeddings to raw deflation basis columns V_theta in R^{N x r}.
    let mut raw_cols = vec![vec![0.0f64; n]; r];
    let mut row_out = vec![0.0f32; r];
    for i in 0..n {
        let hi = &h[i * d..(i + 1) * d];
        dense_layer_silu(hi, &fm.basis_w, &fm.basis_b, d, r, false, &mut row_out);
        for (c, &val) in row_out.iter().enumerate() {
            raw_cols[c][i] = f64::from(val);
        }
    }

    DeflationBasis::from_raw_columns(
        op,
        &raw_cols,
        v_null,
        fm.cfg.smooth_steps.max(1),
        f64::from(fm.cfg.smooth_omega),
    )
}
