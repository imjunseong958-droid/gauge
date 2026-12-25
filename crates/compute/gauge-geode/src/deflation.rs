//! GEODE 0006 Transolver-3 Associative/Tiled Physics-Token Operator-Space Deflation (`fm.*`).
//!
//! Matches `geode/fm/transolver.py` (`GeodeFM`) tensor-for-tensor and layer-for-layer:
//! - `fm.node_embed.{0,2}.{weight,bias}` (GELU) + `fm.axiom_embed.{0,2}.{weight,bias}` (GELU)
//! - `L` Transolver-3 blocks: pre-LayerNorm `ln1`, multi-head tiled Physics-Attention
//!   (`in_proj`, `slice_proj`, `temperature` clamped to `[0.1, 4.0]`, `qkv_tok`, `out_proj`),
//!   pre-LayerNorm `ln2`, 2x GELU FFN (`mlp.{0,2}`)
//! - `fm.out_norm.{weight,bias}` + `fm.basis_head.{weight,bias}` -> raw columns $V_\theta \in \mathbb{R}^{N \times r}$
//!
//! Strictly $O(N)$ memory (zero $N \times M$ allocation and zero per-node heap allocations inside
//! inner loops), followed by Jacobi smoothing, deterministic near-nullspace injection
//! $V_{\text{null}}$, and exact FP64 Galerkin assembly (`DeflationBasis::from_raw_columns`).

use crate::generated::{GeodeFMConfig, GEODE_AXIOM_COUNT, GEODE_FM_NODE_FEATURES};
use gauge_gmdl::{ModelCapsule, ModelCapsuleBuilder};
use gauge_sim::accel::{AxiomMask, DeflationBasis, DimensionlessOperatorSpec, SimSolveResult};

/// One Transolver-3 multi-head Physics-Token transformer block (`fm.blocks.{l}.*`).
#[derive(Clone, Debug)]
pub(crate) struct FmBlockWeights {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub in_proj_w: Vec<f32>,
    pub in_proj_b: Vec<f32>,
    pub slice_proj_w: Vec<f32>,
    pub slice_proj_b: Vec<f32>,
    pub temperature: Vec<f32>,
    pub qkv_tok_w: Vec<f32>,
    pub out_proj_w: Vec<f32>,
    pub out_proj_b: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub mlp0_w: Vec<f32>,
    pub mlp0_b: Vec<f32>,
    pub mlp2_w: Vec<f32>,
    pub mlp2_b: Vec<f32>,
}

/// Unpacked `fm.*` weights for a GEODE 0006 `.gmdl` capsule (exact `geode.fm.transolver.GeodeFM`).
#[derive(Clone, Debug)]
pub(crate) struct GeodeFmWeights {
    pub cfg: GeodeFMConfig,
    pub node_embed0_w: Vec<f32>,
    pub node_embed0_b: Vec<f32>,
    pub node_embed2_w: Vec<f32>,
    pub node_embed2_b: Vec<f32>,
    pub axiom_embed0_w: Vec<f32>,
    pub axiom_embed0_b: Vec<f32>,
    pub axiom_embed2_w: Vec<f32>,
    pub axiom_embed2_b: Vec<f32>,
    pub blocks: Vec<FmBlockWeights>,
    pub out_norm_w: Vec<f32>,
    pub out_norm_b: Vec<f32>,
    pub basis_head_w: Vec<f32>,
    pub basis_head_b: Vec<f32>,
    pub warm_head_w: Option<Vec<f32>>,
    pub warm_head_b: Option<f32>,
}

#[inline]
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax > 6.0 {
        return sign;
    }
    // Abramowitz & Stegun 7.1.26 (max absolute error < 1.5e-7).
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[inline]
pub(crate) fn gelu_f32(x: f32) -> f32 {
    let xf = f64::from(x);
    (0.5 * xf * (1.0 + erf_f64(xf * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

#[inline]
fn layer_norm(x: &[f32], gamma: &[f32], beta: &[f32], out: &mut [f32]) {
    let d = x.len();
    let inv_d = 1.0 / (d.max(1) as f64);
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_d;
    let var = x
        .iter()
        .map(|&v| {
            let dv = f64::from(v) - mean;
            dv * dv
        })
        .sum::<f64>()
        * inv_d;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    for i in 0..d {
        let norm = (f64::from(x[i]) - mean) * inv_std;
        out[i] = (norm * f64::from(gamma[i]) + f64::from(beta[i])) as f32;
    }
}

#[inline]
fn linear_bias(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    d_in: usize,
    d_out: usize,
    gelu: bool,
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
        *slot = if gelu { gelu_f32(acc) } else { acc };
    }
}

#[inline]
fn linear_no_bias(x: &[f32], w: &[f32], d_in: usize, d_out: usize, out: &mut [f32]) {
    let (x_chunks, x_rem) = x[..d_in].as_chunks::<4>();
    for (row, slot) in w.chunks_exact(d_in).zip(out.iter_mut()).take(d_out) {
        let (r_chunks, r_rem) = row.as_chunks::<4>();
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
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
        *slot = acc;
    }
}

#[inline]
fn softmax_in_place(logits: &[f32], scale: f32, out: &mut [f32]) {
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        let v = l * scale;
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum_e = 0.0f32;
    for (w, &l) in out.iter_mut().zip(logits) {
        let e = (l * scale - max_l).exp();
        *w = e;
        sum_e += e;
    }
    let inv_e = 1.0 / sum_e.max(1e-12);
    for w in out.iter_mut() {
        *w *= inv_e;
    }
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
        if capsule.tensor_spec("fm.node_embed.0.weight").is_err() {
            return Ok(None);
        }
        if cfg.d_model == 0 || cfg.num_heads == 0 || !cfg.d_model.is_multiple_of(cfg.num_heads) {
            return Err(format!(
                "GEODE 0006 FM invalid d_model ({}) / num_heads ({})",
                cfg.d_model, cfg.num_heads
            ));
        }
        if cfg.num_tokens == 0 || cfg.rank == 0 || cfg.in_features < GEODE_FM_NODE_FEATURES {
            return Err(format!(
                "GEODE 0006 FM invalid config: in_features={}, num_tokens={}, rank={}",
                cfg.in_features, cfg.num_tokens, cfg.rank
            ));
        }

        let load = |name: &str, want: usize| -> Result<Vec<f32>, String> {
            let v = capsule
                .tensor_f32(name)
                .map_err(|e| format!("loading GEODE 0006 FM tensor '{name}': {e}"))?;
            check_fm_len(name, v.len(), want)?;
            Ok(v)
        };

        let d = cfg.d_model;
        let h = cfg.num_heads;
        let dh = d / h;
        let m = cfg.num_tokens;
        let r = cfg.rank;
        let f_in = cfg.in_features;

        let node_embed0_w = load("fm.node_embed.0.weight", d * f_in)?;
        let node_embed0_b = load("fm.node_embed.0.bias", d)?;
        let node_embed2_w = load("fm.node_embed.2.weight", d * d)?;
        let node_embed2_b = load("fm.node_embed.2.bias", d)?;

        let axiom_embed0_w = load("fm.axiom_embed.0.weight", d * GEODE_AXIOM_COUNT)?;
        let axiom_embed0_b = load("fm.axiom_embed.0.bias", d)?;
        let axiom_embed2_w = load("fm.axiom_embed.2.weight", d * d)?;
        let axiom_embed2_b = load("fm.axiom_embed.2.bias", d)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("fm.blocks.{l}");
            blocks.push(FmBlockWeights {
                ln1_w: load(&format!("{p}.ln1.weight"), d)?,
                ln1_b: load(&format!("{p}.ln1.bias"), d)?,
                in_proj_w: load(&format!("{p}.attn.in_proj.weight"), d * d)?,
                in_proj_b: load(&format!("{p}.attn.in_proj.bias"), d)?,
                slice_proj_w: load(&format!("{p}.attn.slice_proj.weight"), m * dh)?,
                slice_proj_b: load(&format!("{p}.attn.slice_proj.bias"), m)?,
                temperature: load(&format!("{p}.attn.temperature"), h)?,
                qkv_tok_w: load(&format!("{p}.attn.qkv_tok.weight"), 3 * dh * dh)?,
                out_proj_w: load(&format!("{p}.attn.out_proj.weight"), d * d)?,
                out_proj_b: load(&format!("{p}.attn.out_proj.bias"), d)?,
                ln2_w: load(&format!("{p}.ln2.weight"), d)?,
                ln2_b: load(&format!("{p}.ln2.bias"), d)?,
                mlp0_w: load(&format!("{p}.mlp.0.weight"), 2 * d * d)?,
                mlp0_b: load(&format!("{p}.mlp.0.bias"), 2 * d)?,
                mlp2_w: load(&format!("{p}.mlp.2.weight"), d * 2 * d)?,
                mlp2_b: load(&format!("{p}.mlp.2.bias"), d)?,
            });
        }

        let out_norm_w = load("fm.out_norm.weight", d)?;
        let out_norm_b = load("fm.out_norm.bias", d)?;
        let basis_head_w = load("fm.basis_head.weight", r * d)?;
        let basis_head_b = load("fm.basis_head.bias", r)?;

        let (warm_head_w, warm_head_b) =
            if cfg.use_warm_start && capsule.tensor_spec("fm.warm_head.weight").is_ok() {
                let w = load("fm.warm_head.weight", d)?;
                let b = load("fm.warm_head.bias", 1)?;
                (Some(w), Some(b[0]))
            } else {
                (None, None)
            };

        Ok(Some(Self {
            cfg,
            node_embed0_w,
            node_embed0_b,
            node_embed2_w,
            node_embed2_b,
            axiom_embed0_w,
            axiom_embed0_b,
            axiom_embed2_w,
            axiom_embed2_b,
            blocks,
            out_norm_w,
            out_norm_b,
            basis_head_w,
            basis_head_b,
            warm_head_w,
            warm_head_b,
        }))
    }
}

/// Append deterministically initialized `fm.*` tensors matching `geode.fm.transolver.GeodeFM`
/// into a `.gmdl` capsule builder.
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
    let h = cfg.num_heads.max(1);
    let dh = (d / h).max(1);
    let f_in = cfg.in_features.max(GEODE_FM_NODE_FEATURES);
    let m = cfg.num_tokens.max(1);
    let r = cfg.rank.max(1);
    let sd = (2.0 / d as f32).sqrt() * 0.25;
    let sdh = (2.0 / dh as f32).sqrt() * 0.25;
    let zeros_d = vec![0.0f32; d];
    let ones_d = vec![1.0f32; d];

    builder = push(
        builder,
        "fm.node_embed.0.weight",
        vec![d as u32, f_in as u32],
        &next_vec(d * f_in, (2.0 / f_in as f32).sqrt() * 0.25),
    );
    builder = push(builder, "fm.node_embed.0.bias", vec![d as u32], &zeros_d);
    builder = push(
        builder,
        "fm.node_embed.2.weight",
        vec![d as u32, d as u32],
        &next_vec(d * d, sd),
    );
    builder = push(builder, "fm.node_embed.2.bias", vec![d as u32], &zeros_d);

    builder = push(
        builder,
        "fm.axiom_embed.0.weight",
        vec![d as u32, GEODE_AXIOM_COUNT as u32],
        &next_vec(d * GEODE_AXIOM_COUNT, 0.2),
    );
    builder = push(builder, "fm.axiom_embed.0.bias", vec![d as u32], &zeros_d);
    builder = push(
        builder,
        "fm.axiom_embed.2.weight",
        vec![d as u32, d as u32],
        &next_vec(d * d, sd),
    );
    builder = push(builder, "fm.axiom_embed.2.bias", vec![d as u32], &zeros_d);

    let zeros_2d = vec![0.0f32; 2 * d];
    let zeros_m = vec![0.0f32; m];
    let temp_init = vec![0.5f32; h];

    for l in 0..cfg.num_layers {
        let p = format!("fm.blocks.{l}");
        builder = push(builder, &format!("{p}.ln1.weight"), vec![d as u32], &ones_d);
        builder = push(builder, &format!("{p}.ln1.bias"), vec![d as u32], &zeros_d);
        builder = push(
            builder,
            &format!("{p}.attn.in_proj.weight"),
            vec![d as u32, d as u32],
            &next_vec(d * d, sd),
        );
        builder = push(
            builder,
            &format!("{p}.attn.in_proj.bias"),
            vec![d as u32],
            &zeros_d,
        );
        builder = push(
            builder,
            &format!("{p}.attn.slice_proj.weight"),
            vec![m as u32, dh as u32],
            &next_vec(m * dh, sdh),
        );
        builder = push(
            builder,
            &format!("{p}.attn.slice_proj.bias"),
            vec![m as u32],
            &zeros_m,
        );
        builder = push(
            builder,
            &format!("{p}.attn.temperature"),
            vec![1, h as u32, 1, 1],
            &temp_init,
        );
        builder = push(
            builder,
            &format!("{p}.attn.qkv_tok.weight"),
            vec![(3 * dh) as u32, dh as u32],
            &next_vec(3 * dh * dh, sdh),
        );
        builder = push(
            builder,
            &format!("{p}.attn.out_proj.weight"),
            vec![d as u32, d as u32],
            &next_vec(d * d, sd),
        );
        builder = push(
            builder,
            &format!("{p}.attn.out_proj.bias"),
            vec![d as u32],
            &zeros_d,
        );
        builder = push(builder, &format!("{p}.ln2.weight"), vec![d as u32], &ones_d);
        builder = push(builder, &format!("{p}.ln2.bias"), vec![d as u32], &zeros_d);
        builder = push(
            builder,
            &format!("{p}.mlp.0.weight"),
            vec![(2 * d) as u32, d as u32],
            &next_vec(2 * d * d, sd),
        );
        builder = push(
            builder,
            &format!("{p}.mlp.0.bias"),
            vec![(2 * d) as u32],
            &zeros_2d,
        );
        builder = push(
            builder,
            &format!("{p}.mlp.2.weight"),
            vec![d as u32, (2 * d) as u32],
            &next_vec(d * 2 * d, (1.0 / d as f32).sqrt() * 0.25),
        );
        builder = push(
            builder,
            &format!("{p}.mlp.2.bias"),
            vec![d as u32],
            &zeros_d,
        );
    }

    builder = push(builder, "fm.out_norm.weight", vec![d as u32], &ones_d);
    builder = push(builder, "fm.out_norm.bias", vec![d as u32], &zeros_d);
    builder = push(
        builder,
        "fm.basis_head.weight",
        vec![r as u32, d as u32],
        &next_vec(r * d, sd),
    );
    builder = push(builder, "fm.basis_head.bias", vec![r as u32], &vec![0.0; r]);
    if cfg.use_warm_start {
        builder = push(
            builder,
            "fm.warm_head.weight",
            vec![1, d as u32],
            &next_vec(d, sd),
        );
        builder = push(builder, "fm.warm_head.bias", vec![1], &[0.0]);
    }
    builder
}

/// Evaluate raw `GeodeFM` forward pass returning `(raw_cols, optional_warm_start)`.
fn forward_fm_raw_and_warm_cpu(
    fm: &GeodeFmWeights,
    feats_12: &[f32],
    n: usize,
    axiom_mask: AxiomMask,
) -> (Vec<Vec<f64>>, Option<Vec<f64>>) {
    let d = fm.cfg.d_model;
    let num_heads = fm.cfg.num_heads;
    let dh = d / num_heads;
    let m = fm.cfg.num_tokens;
    let r = fm.cfg.rank;
    let f_in = fm.cfg.in_features;
    let tile = fm.cfg.tile_size.max(64);

    // 1. Axiom prompt embedding: Linear(8 -> d) -> GELU -> Linear(d -> d)
    let ax_prompt = axiom_mask.prompt_vector();
    let mut tmp_d = vec![0.0f32; d];
    let mut ax_emb = vec![0.0f32; d];
    linear_bias(
        &ax_prompt,
        &fm.axiom_embed0_w,
        &fm.axiom_embed0_b,
        GEODE_AXIOM_COUNT,
        d,
        true,
        &mut tmp_d,
    );
    linear_bias(
        &tmp_d,
        &fm.axiom_embed2_w,
        &fm.axiom_embed2_b,
        d,
        d,
        false,
        &mut ax_emb,
    );

    // 2. Node feature embedding: Linear(f_in -> d) -> GELU -> Linear(d -> d) + ax_emb
    let mut h = vec![0.0f32; n * d];
    let mut x_pad = vec![0.0f32; f_in];
    for i in 0..n {
        x_pad[..GEODE_FM_NODE_FEATURES].copy_from_slice(
            &feats_12[i * GEODE_FM_NODE_FEATURES..(i + 1) * GEODE_FM_NODE_FEATURES],
        );
        linear_bias(
            &x_pad,
            &fm.node_embed0_w,
            &fm.node_embed0_b,
            f_in,
            d,
            true,
            &mut tmp_d,
        );
        let dst = &mut h[i * d..(i + 1) * d];
        linear_bias(
            &tmp_d,
            &fm.node_embed2_w,
            &fm.node_embed2_b,
            d,
            d,
            false,
            dst,
        );
        for (hv, &av) in dst.iter_mut().zip(&ax_emb) {
            *hv += av;
        }
    }

    // 3. Preallocate ALL block scratch buffers once outside the layer/tile loops.
    let mut fx = vec![0.0f32; n * d];
    let mut tok_num = vec![0.0f32; num_heads * m * dh];
    let mut tok_den = vec![0.0f32; num_heads * m];
    let mut tok_out = vec![0.0f32; num_heads * m * dh];
    let mut q_tok = vec![0.0f32; m * dh];
    let mut k_tok = vec![0.0f32; m * dh];
    let mut v_tok = vec![0.0f32; m * dh];
    let mut qkv_buf = vec![0.0f32; 3 * dh];
    let mut logits = vec![0.0f32; m];
    let mut weights_m = vec![0.0f32; m];
    let mut scores = vec![0.0f32; m];
    let mut attn_w = vec![0.0f32; m];
    let mut node_proj = vec![0.0f32; d];
    let mut node_delta = vec![0.0f32; d];
    let mut mlp_hid = vec![0.0f32; 2 * d];
    let inv_sqrt_dh = 1.0 / (dh as f32).sqrt();

    for blk in &fm.blocks {
        // Pre-LayerNorm + in_proj -> fx[i] in R^{H * Dh}
        for i in 0..n {
            let hi = &h[i * d..(i + 1) * d];
            layer_norm(hi, &blk.ln1_w, &blk.ln1_b, &mut tmp_d);
            linear_bias(
                &tmp_d,
                &blk.in_proj_w,
                &blk.in_proj_b,
                d,
                d,
                false,
                &mut fx[i * d..(i + 1) * d],
            );
        }

        // Pass 1 (Tiled streaming multi-head slice): accumulate H x M global physics tokens.
        tok_num.fill(0.0);
        tok_den.fill(0.0);
        for tile_start in (0..n).step_by(tile) {
            let tile_end = (tile_start + tile).min(n);
            for i in tile_start..tile_end {
                let fxi = &fx[i * d..(i + 1) * d];
                for hd in 0..num_heads {
                    let fh = &fxi[hd * dh..(hd + 1) * dh];
                    let inv_temp = 1.0 / blk.temperature[hd].clamp(0.1, 4.0);
                    linear_bias(
                        fh,
                        &blk.slice_proj_w,
                        &blk.slice_proj_b,
                        dh,
                        m,
                        false,
                        &mut logits,
                    );
                    softmax_in_place(&logits, inv_temp, &mut weights_m);
                    let den_off = hd * m;
                    for (t, &wt) in weights_m.iter().enumerate() {
                        tok_den[den_off + t] += wt;
                        let t_off = (den_off + t) * dh;
                        let dst_tok = &mut tok_num[t_off..t_off + dh];
                        for (tv, &fv) in dst_tok.iter_mut().zip(fh) {
                            *tv += wt * fv;
                        }
                    }
                }
            }
        }
        for hm in 0..(num_heads * m) {
            let inv_den = 1.0 / tok_den[hm].max(1e-6);
            let dst_tok = &mut tok_num[hm * dh..(hm + 1) * dh];
            for tv in dst_tok.iter_mut() {
                *tv *= inv_den;
            }
        }

        // Global M x M multi-head token self-attention (O(H * M^2 * Dh)).
        for hd in 0..num_heads {
            let h_off = hd * m;
            for t in 0..m {
                let tok = &tok_num[(h_off + t) * dh..(h_off + t + 1) * dh];
                linear_no_bias(tok, &blk.qkv_tok_w, dh, 3 * dh, &mut qkv_buf);
                q_tok[t * dh..(t + 1) * dh].copy_from_slice(&qkv_buf[0..dh]);
                k_tok[t * dh..(t + 1) * dh].copy_from_slice(&qkv_buf[dh..2 * dh]);
                v_tok[t * dh..(t + 1) * dh].copy_from_slice(&qkv_buf[2 * dh..3 * dh]);
            }
            for t in 0..m {
                let qt = &q_tok[t * dh..(t + 1) * dh];
                for s in 0..m {
                    let ks = &k_tok[s * dh..(s + 1) * dh];
                    scores[s] = qt.iter().zip(ks).map(|(&a, &b)| a * b).sum::<f32>() * inv_sqrt_dh;
                }
                softmax_in_place(&scores, 1.0, &mut attn_w);
                let dst = &mut tok_out[(h_off + t) * dh..(h_off + t + 1) * dh];
                dst.fill(0.0);
                for (s, &wt) in attn_w.iter().enumerate() {
                    let vs = &v_tok[s * dh..(s + 1) * dh];
                    for (dv, &vv) in dst.iter_mut().zip(vs) {
                        *dv += wt * vv;
                    }
                }
            }
        }

        // Pass 2 (Tiled streaming multi-head deslice + out_proj + residual add).
        for tile_start in (0..n).step_by(tile) {
            let tile_end = (tile_start + tile).min(n);
            for i in tile_start..tile_end {
                let fxi = &fx[i * d..(i + 1) * d];
                node_proj.fill(0.0);
                for hd in 0..num_heads {
                    let fh = &fxi[hd * dh..(hd + 1) * dh];
                    let inv_temp = 1.0 / blk.temperature[hd].clamp(0.1, 4.0);
                    linear_bias(
                        fh,
                        &blk.slice_proj_w,
                        &blk.slice_proj_b,
                        dh,
                        m,
                        false,
                        &mut logits,
                    );
                    softmax_in_place(&logits, inv_temp, &mut weights_m);
                    let out_h = &mut node_proj[hd * dh..(hd + 1) * dh];
                    let h_off = hd * m;
                    for (t, &wt) in weights_m.iter().enumerate() {
                        let at = &tok_out[(h_off + t) * dh..(h_off + t + 1) * dh];
                        for (pv, &av) in out_h.iter_mut().zip(at) {
                            *pv += wt * av;
                        }
                    }
                }
                linear_bias(
                    &node_proj,
                    &blk.out_proj_w,
                    &blk.out_proj_b,
                    d,
                    d,
                    false,
                    &mut node_delta,
                );
                let hi = &mut h[i * d..(i + 1) * d];
                for (hv, &dv) in hi.iter_mut().zip(&node_delta) {
                    *hv += dv;
                }
            }
        }

        // FFN sublayer: h += mlp_2(GELU(mlp_0(ln2(h))))
        for i in 0..n {
            let hi = &mut h[i * d..(i + 1) * d];
            layer_norm(hi, &blk.ln2_w, &blk.ln2_b, &mut tmp_d);
            linear_bias(
                &tmp_d,
                &blk.mlp0_w,
                &blk.mlp0_b,
                d,
                2 * d,
                true,
                &mut mlp_hid,
            );
            linear_bias(
                &mlp_hid,
                &blk.mlp2_w,
                &blk.mlp2_b,
                2 * d,
                d,
                false,
                &mut node_delta,
            );
            for (hv, &dv) in hi.iter_mut().zip(&node_delta) {
                *hv += dv;
            }
        }
    }

    // 4. Final LayerNorm + basis_head (+ optional warm_head) -> r columns of length n.
    let mut raw_cols = vec![vec![0.0f64; n]; r];
    let mut warm_out = fm.warm_head_w.as_ref().map(|_| vec![0.0f64; n]);
    let mut row_out = vec![0.0f32; r];
    let warm_b = fm.warm_head_b.unwrap_or(0.0);
    for i in 0..n {
        let hi = &h[i * d..(i + 1) * d];
        layer_norm(hi, &fm.out_norm_w, &fm.out_norm_b, &mut tmp_d);
        linear_bias(
            &tmp_d,
            &fm.basis_head_w,
            &fm.basis_head_b,
            d,
            r,
            false,
            &mut row_out,
        );
        for (c, &val) in row_out.iter().enumerate() {
            raw_cols[c][i] = f64::from(val);
        }
        if let (Some(ww), Some(w_vec)) = (fm.warm_head_w.as_deref(), warm_out.as_mut()) {
            let dot: f32 = ww.iter().zip(&tmp_d).map(|(&a, &b)| a * b).sum();
            w_vec[i] = f64::from(dot + warm_b);
        }
    }
    (raw_cols, warm_out)
}

/// Evaluate raw `GeodeFM` forward pass returning `r` unsmoothed columns of length `n`
/// (exact parity with `geode/fm/transolver.py::GeodeFM.forward`).
pub(crate) fn forward_fm_raw_cpu(
    fm: &GeodeFmWeights,
    feats_12: &[f32],
    n: usize,
    axiom_mask: AxiomMask,
) -> Vec<Vec<f64>> {
    forward_fm_raw_and_warm_cpu(fm, feats_12, n, axiom_mask).0
}

/// Evaluate optional `fm.warm_head.*` warm-start prediction `u0` in whitened coordinates.
pub(crate) fn eval_fm_warm_start_cpu(
    fm: &GeodeFmWeights,
    op: &DimensionlessOperatorSpec,
) -> Option<SimSolveResult<Vec<f64>>> {
    fm.warm_head_w.as_ref()?;
    let feats_12 = op.extract_node_features_12();
    let (_, warm) = forward_fm_raw_and_warm_cpu(fm, &feats_12, op.n, op.axiom_mask);
    let mut u0 = warm?;
    for (v, &f) in u0.iter_mut().zip(&op.free_mask) {
        if !f || !v.is_finite() {
            *v = 0.0;
        }
    }
    Some(Ok(u0))
}

/// Evaluate Transolver-3 tiled Physics-Token forward pass on `op`, lift raw $V_\theta$ columns
/// to FP64 with strict finiteness validation, and build a smoothed, orthonormalized
/// [`DeflationBasis`] with deterministic near-nullspace injection `v_null`.
pub(crate) fn build_fm_deflation_basis_cpu(
    fm: &GeodeFmWeights,
    op: &DimensionlessOperatorSpec,
    v_null: &[Vec<f64>],
) -> SimSolveResult<DeflationBasis> {
    let feats_12 = op.extract_node_features_12();
    let raw_cols = forward_fm_raw_cpu(fm, &feats_12, op.n, op.axiom_mask);
    if raw_cols
        .iter()
        .any(|col| col.iter().any(|v| !v.is_finite()))
    {
        return Err(gauge_sim::accel::SimSolveError::Backend(
            "GEODE FM basis contains non-finite entries after FP64 lift; rejecting to ZeroModel"
                .to_owned(),
        ));
    }
    DeflationBasis::from_raw_columns(
        op,
        &raw_cols,
        v_null,
        fm.cfg.smooth_steps,
        f64::from(fm.cfg.smooth_omega),
    )
}
