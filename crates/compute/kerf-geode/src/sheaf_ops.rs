//! Track 11/12/13 Surrogate Sheaf Operator, Residual-Free Feature Extraction, CPU MLP
//! Evaluation, Stage-1 Momentum/DAT/GRU Head, and Continuous RG Coarse Gain (`geode/model.py`).

use crate::generated::{
    GeodeConfig, GEODE_EDGE_ACOUSTIC_FLUX, GEODE_EDGE_BENDING, GEODE_EDGE_CONTACT,
    GEODE_EDGE_COUPLING, GEODE_EDGE_ELASTIC, GEODE_EDGE_FSI_COUPLE, GEODE_EDGE_OUT_CHANNELS,
    GEODE_EDGE_RADIATIVE_ANISO, GEODE_EDGE_SCALARS, GEODE_EDGE_SCALAR_FLUX,
    GEODE_EDGE_TIMOSHENKO_6DOF, GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_RIGID_6DOF,
    GEODE_FIBER_RIGID_ANGULAR, GEODE_FIBER_RIGID_LINEAR, GEODE_FIBER_SCALAR_FIELD,
    GEODE_MOM_OUT_CHANNELS, GEODE_MOM_SCALARS, GEODE_NODE_SCALARS, GEODE_RG_GAIN_DELTA_MAX,
    GEODE_RG_GAIN_SCALARS, GEODE_SPD_OUT_CHANNELS,
};
use crate::math::{dot3, dot6, mat_d_mul_into, safe_unit6};
use crate::sheaf_graph::InternalEdge;
use crate::sheaf_rg::AmgLevel;
use crate::weights::{dense_layer_silu, sigmoid_f32, GeodeWeights};
use rayon::prelude::*;

/// Fewest nodes or edges a core is given.
pub(crate) const PAR_MIN: usize = 256;

/// Exact $O(3)$-equivariant directional splitting mask matching `geode/model.py::_is_directional_vector_edge`.
/// Excludes Grade-0 scalar endpoints and scalar/acoustic/FSI edges while enabling 3×3 directional
/// Eddington splitting on Grade-1 polar `GEODE_EDGE_RADIATIVE_ANISO` edges.
#[inline]
pub(crate) fn is_directional_vector_edge(level: &AmgLevel, e: &InternalEdge) -> bool {
    let scalar_end = level.fiber_kind[e.src as usize] == GEODE_FIBER_SCALAR_FIELD
        || level.fiber_kind[e.dst as usize] == GEODE_FIBER_SCALAR_FIELD;
    !scalar_end
        && !matches!(
            e.edge_kind,
            GEODE_EDGE_SCALAR_FLUX | GEODE_EDGE_ACOUSTIC_FLUX | GEODE_EDGE_FSI_COUPLE
        )
        && dot3(e.edge_dir, e.edge_dir) > 0.25
}

/// Compute scalar fallback inverse-square-root stiffness degree (`use_true_sheaf = false` ablation).
pub(crate) fn compute_inv_sqrt_deg(level: &AmgLevel) -> Vec<f32> {
    let mut deg = vec![0.0f32; level.num_nodes];
    for e in &level.edges {
        let w = e.stiffness.max(1e-12);
        deg[e.src as usize] += w;
        deg[e.dst as usize] += w;
    }
    deg.into_iter()
        .map(|d| {
            if d > 1e-12 {
                d.max(1e-12).recip().sqrt()
            } else {
                1.0
            }
        })
        .collect()
}

pub(crate) struct SurrogateOpWeights<'a> {
    pub w_par: &'a [f32],
    pub w_perp: &'a [f32],
    pub w_rot: &'a [f32],
    pub inv_sqrt_deg: &'a [f32],
    pub use_aniso: bool,
    pub use_true_sheaf: bool,
    pub include_mass: bool,
}

#[inline]
fn accum_qt_w_q(qa: &[f32], qb: &[f32], w_eff: &[f32], d: usize, scale: f32, dst: &mut [f32]) {
    let mut wqb = [0.0f32; 36];
    mat_d_mul_into(w_eff, qb, d, &mut wqb[..d * d]);
    for r in 0..d {
        for c in 0..d {
            let mut acc = 0.0f32;
            for k in 0..d {
                acc += qa[k * d + r] * wqb[k * d + c];
            }
            dst[r * d + c] += scale * acc;
        }
    }
}

/// Pre-fuse symmetric normalized surrogate sheaf operator blocks `(diag, off)` for zero-allocation
/// CPU V-cycle evaluation:
/// - `prol_mode == false`: $\hat{A}_l(\theta)$ (or $\hat{L}_l(\theta)$ if `!w.include_mass`)
/// - `prol_mode == true`: smoothed prolongator $\tilde{P}_l = P_{\text{active}} - \hat{L}_l(w_{\text{prol}})$
pub(crate) fn build_fused_sheaf_blocks(
    level: &AmgLevel,
    w: &SurrogateOpWeights<'_>,
    prol_mode: bool,
) -> (Vec<f32>, Vec<f32>) {
    let n = level.num_nodes;
    let d = level.dof_dim;
    let dd = d * d;
    let ne = level.edges.len();
    let mut diag = vec![0.0f32; n * dd];
    let mut off = vec![0.0f32; ne * dd];

    let (mut tmp, mut blk) = ([0.0f32; 36], [0.0f32; 36]);
    for i in 0..n {
        if !level.free_mask[i] {
            continue;
        }
        let pa = level.block(&level.p_active, i);
        if prol_mode {
            diag[i * dd..(i + 1) * dd].copy_from_slice(pa);
        } else if w.include_mass {
            mat_d_mul_into(level.block(&level.m_tilde, i), pa, d, &mut tmp[..dd]);
            mat_d_mul_into(pa, &tmp[..dd], d, &mut blk[..dd]);
            diag[i * dd..(i + 1) * dd].copy_from_slice(&blk[..dd]);
        }
    }
    if ne == 0 {
        return (diag, off);
    }

    let sign = if prol_mode { -1.0f32 } else { 1.0f32 };
    let use_sheaf = w.use_true_sheaf && level.edge_w_sqrt_hat.len() == ne * dd;
    let use_j = use_sheaf && level.j_src.is_some() && level.j_dst.is_some();
    let mut q_node = vec![0.0f32; n * dd];
    for i in 0..n {
        if !level.free_mask[i] {
            continue;
        }
        let pa = level.block(&level.p_active, i);
        if use_sheaf {
            mat_d_mul_into(
                level.block(&level.d_inv_sqrt, i),
                pa,
                d,
                &mut q_node[i * dd..(i + 1) * dd],
            );
        } else {
            let s = w.inv_sqrt_deg[i];
            for k in 0..dd {
                q_node[i * dd + k] = pa[k] * s;
            }
        }
    }

    // What each edge adds to its two ends' blocks, end after end.
    let mut ends = vec![0.0f32; ne * 2 * dd];
    let each = (
        level.edges.par_iter(),
        off.par_chunks_mut(dd),
        ends.par_chunks_mut(2 * dd),
    );
    let each = each.into_par_iter().with_min_len(PAR_MIN).enumerate();
    each.for_each(|(ei, (e, off, ends))| {
        let (end_u, end_v) = ends.split_at_mut(dd);
        let [mut m_e, mut w_eff, mut q_u, mut q_v, mut tmp] = [[0.0f32; 36]; 5];
        let (u, v) = (e.src as usize, e.dst as usize);
        let (fu, fv) = (level.free_mask[u], level.free_mask[v]);
        if !fu && !fv {
            return;
        }
        let is_spatial = is_directional_vector_edge(level, e);
        let (wp, wt, wr) = (w.w_par[ei], w.w_perp[ei], w.w_rot[ei]);
        if w.use_aniso && is_spatial {
            let eh = e.edge_dir;
            let dwt = wp - wt;
            for r in 0..3 {
                for c in 0..3 {
                    m_e[r * d + c] = dwt * eh[r] * eh[c] + if r == c { wt } else { 0.0 };
                }
            }
        } else {
            for a in 0..3 {
                m_e[a * d + a] = wp;
            }
        }
        if d == 6 {
            for a in 3..6 {
                m_e[a * 6 + a] = wr;
            }
        }
        if use_sheaf {
            let w_sh = &level.edge_w_sqrt_hat[ei * dd..(ei + 1) * dd];
            mat_d_mul_into(&m_e[..dd], w_sh, d, &mut tmp[..dd]);
            mat_d_mul_into(w_sh, &tmp[..dd], d, &mut w_eff[..dd]);
        } else {
            let scale = 0.5 * e.stiffness.max(1e-12);
            for k in 0..dd {
                w_eff[k] = scale * m_e[k];
            }
        }
        let prep_q = |node: usize, j_opt: Option<&[f32]>, dst_q: &mut [f32], end: &mut [f32]| {
            let base = &q_node[node * dd..(node + 1) * dd];
            if let Some(j_all) = j_opt {
                mat_d_mul_into(&j_all[ei * dd..(ei + 1) * dd], base, d, dst_q);
            } else {
                dst_q.copy_from_slice(base);
            }
            accum_qt_w_q(dst_q, dst_q, &w_eff[..dd], d, sign, end);
        };
        if fu {
            prep_q(
                u,
                use_j.then_some(level.j_src.as_deref()).flatten(),
                &mut q_u[..dd],
                end_u,
            );
        }
        if fv {
            prep_q(
                v,
                use_j.then_some(level.j_dst.as_deref()).flatten(),
                &mut q_v[..dd],
                end_v,
            );
        }
        if fu && fv {
            accum_qt_w_q(&q_u[..dd], &q_v[..dd], &w_eff[..dd], d, -sign, off);
        }
    });
    // In the edges' own order, so that the sums come out the same on any number of cores.
    for (e, ends) in level.edges.iter().zip(ends.chunks_exact(2 * dd)) {
        for (node, end) in [e.src, e.dst].into_iter().zip(ends.chunks_exact(dd)) {
            let at = node as usize * dd;
            (0..dd).for_each(|k| diag[at + k] += end[k]);
        }
    }
    for i in 0..n {
        let b = &mut diag[i * dd..(i + 1) * dd];
        for r in 0..d {
            for c in (r + 1)..d {
                let s = 0.5 * (b[r * d + c] + b[c * d + r]);
                b[r * d + c] = s;
                b[c * d + r] = s;
            }
        }
    }
    (diag, off)
}

/// Pre-fuse nodal SPD smoother blocks $W_l = P_{\text{act}} (\Phi^{1/2} \Omega \Phi^{1/2} + \omega_m \tilde{M}) P_{\text{act}}$.
pub(crate) fn build_fused_smoother_blocks(
    level: &AmgLevel,
    omega_pol: &[f32],
    omega_rot: &[f32],
    omega_mass: &[f32],
    use_phi: bool,
) -> Vec<f32> {
    let (n, d) = (level.num_nodes, level.dof_dim);
    let dd = d * d;
    let mut out = vec![0.0f32; n * dd];
    let nodes = out.par_chunks_mut(dd).with_min_len(PAR_MIN).enumerate();
    nodes.for_each(|(i, dst)| {
        let (mut raw, mut tmp, mut blk) = ([0.0f32; 36], [0.0f32; 36], [0.0f32; 36]);
        if !level.free_mask[i] {
            return;
        }
        let pa = level.block(&level.p_active, i);
        if !use_phi {
            for a in 0..3 {
                raw[a * d + a] = omega_pol[i];
            }
            if d == 6 {
                for a in 3..6 {
                    raw[a * 6 + a] = omega_rot[i];
                }
            }
        } else if d == 3 {
            let phi = level.block(&level.phi_blocks, i);
            let mt = level.block(&level.m_tilde, i);
            let (wp, wm) = (omega_pol[i], omega_mass[i]);
            for k in 0..9 {
                raw[k] = wp * phi[k] + wm * mt[k];
            }
        } else {
            let ps = level.block(&level.phi_sqrt, i);
            let mt = level.block(&level.m_tilde, i);
            let (wp, wr, wm) = (omega_pol[i], omega_rot[i], omega_mass[i]);
            for r in 0..6 {
                let s = if r < 3 { wp } else { wr };
                for c in 0..6 {
                    tmp[r * 6 + c] = s * ps[r * 6 + c];
                }
            }
            mat_d_mul_into(ps, &tmp[..36], 6, &mut raw[..36]);
            for k in 0..36 {
                raw[k] += wm * mt[k];
            }
        }
        mat_d_mul_into(&raw[..dd], pa, d, &mut tmp[..dd]);
        mat_d_mul_into(pa, &tmp[..dd], d, &mut blk[..dd]);
        for r in 0..d {
            for c in 0..d {
                dst[r * d + c] = 0.5 * (blk[r * d + c] + blk[c * d + r]);
            }
        }
    });
    out
}

pub(crate) fn build_fused_s0_blocks(
    level: &AmgLevel,
    scale_pol: &[f32],
    scale_rot: &[f32],
) -> Vec<f32> {
    build_fused_smoother_blocks(level, scale_pol, scale_rot, &[], false)
}

/// Compute active block `P_active * D * P_active` trace for each node.
fn active_block_traces(level: &AmgLevel, slab: &[f32]) -> Vec<f32> {
    let d = level.dof_dim;
    let dd = d * d;
    let mut tmp = [0.0f32; 36];
    let mut d_act = [0.0f32; 36];
    (0..level.num_nodes)
        .map(|i| {
            let pa = level.block(&level.p_active, i);
            let db = level.block(slab, i);
            mat_d_mul_into(db, pa, d, &mut tmp[..dd]);
            mat_d_mul_into(pa, &tmp[..dd], d, &mut d_act[..dd]);
            let mut tr = 0.0f32;
            for a in 0..d {
                tr += d_act[a * d + a];
            }
            tr.max(1e-30)
        })
        .collect()
}

/// Track 11/13/16/23 strictly residual-free 17-scalar symmetric $O(3)$-invariant edge features
/// (`GEODE_EDGE_SCALARS = 17`), mirroring `GeodeSolver._extract_level_edge_weights`.
pub(crate) fn extract_edge_features_17(level: &AmgLevel, lvl_frac: f32) -> Vec<f32> {
    let n_edges = level.edges.len();
    if n_edges == 0 {
        return Vec::new();
    }
    let tr_d = active_block_traces(level, &level.d_phys);
    let mut out = vec![0.0f32; n_edges * GEODE_EDGE_SCALARS];
    for (ei, e) in level.edges.iter().enumerate() {
        let (u, v) = (e.src as usize, e.dst as usize);
        let k_norm_f = level.edge_k_norm[ei].clamp(0.0, 2.0);
        let k_eff_f = level.edge_k_eff_ratio[ei].clamp(0.0, 1.0);
        let log_d_contrast = (tr_d[u] / tr_d[v]).ln().abs().clamp(0.0, 14.0) / 14.0;
        let l2 = e.rest_len.max(1e-4).powi(2);
        let rot_ratio_raw =
            (e.stiffness_rot.max(0.0) / (e.stiffness.max(1e-12) * l2)).clamp(0.0, 1e3);
        let rot_stiff_feat = rot_ratio_raw.ln_1p() / 7.0;
        let ek = e.edge_kind;

        let dst = &mut out[ei * GEODE_EDGE_SCALARS..(ei + 1) * GEODE_EDGE_SCALARS];
        dst[0] = k_norm_f;
        dst[1] = k_eff_f;
        dst[2] = e.strain.clamp(-5.0, 5.0);
        dst[3] = log_d_contrast;
        dst[4] = lvl_frac;
        dst[5] = e.iso_ratio.clamp(0.0, 1.0);
        dst[6] = rot_stiff_feat;
        dst[7] = e.edge_aniso.clamp(0.0, 1.0);
        dst[8] = f32::from(ek == GEODE_EDGE_ELASTIC);
        dst[9] = f32::from(ek == GEODE_EDGE_BENDING);
        dst[10] = f32::from(ek == GEODE_EDGE_CONTACT);
        dst[11] = f32::from(ek == GEODE_EDGE_COUPLING);
        dst[12] = f32::from(ek == GEODE_EDGE_SCALAR_FLUX);
        dst[13] = f32::from(ek == GEODE_EDGE_FSI_COUPLE);
        dst[14] = f32::from(ek == GEODE_EDGE_TIMOSHENKO_6DOF);
        dst[15] = f32::from(ek == GEODE_EDGE_RADIATIVE_ANISO);
        dst[16] = f32::from(ek == GEODE_EDGE_ACOUSTIC_FLUX);
    }
    out
}

/// Evaluate GEODE 0004 4-channel EdgeMLP (`17 -> H_e -> H_e -> 4`) on CPU with stack hidden buffers.
pub(crate) fn eval_edge_mlp_cpu(
    w: &GeodeWeights,
    feats: &[f32],
    num_edges: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let he = w.cfg.hidden_edge;
    let gain = if w.cfg.use_multiplicative_vcycle {
        1.0
    } else {
        w.cfg.edge_gain_max
    };
    let pgain = w.cfg.prol_gain_max;
    let use_aniso = w.cfg.use_anisotropic_edge;
    let use_rot = w.cfg.use_anisotropic_rot_weight;
    let use_prol = w.cfg.use_smoothed_prolongation && pgain > 0.0;

    let eval_with = |e: usize, h1: &mut [f32], h2: &mut [f32]| -> [f32; 4] {
        let mut raw = [0.0f32; GEODE_EDGE_OUT_CHANNELS];
        let f_in = &feats[e * GEODE_EDGE_SCALARS..(e + 1) * GEODE_EDGE_SCALARS];
        dense_layer_silu(
            f_in,
            &w.edge_w0,
            &w.edge_b0,
            GEODE_EDGE_SCALARS,
            he,
            true,
            h1,
        );
        dense_layer_silu(h1, &w.edge_w1, &w.edge_b1, he, he, true, h2);
        dense_layer_silu(
            h2,
            &w.edge_w2,
            &w.edge_b2,
            he,
            GEODE_EDGE_OUT_CHANNELS,
            false,
            &mut raw,
        );
        let wp = gain * sigmoid_f32(raw[0]);
        let wt = if use_aniso {
            gain * sigmoid_f32(raw[1])
        } else {
            wp
        };
        let wr = if use_rot {
            gain * sigmoid_f32(raw[2])
        } else {
            wt
        };
        let wpr = if use_prol {
            pgain * sigmoid_f32(raw[3])
        } else {
            0.0
        };
        [wp, wt, wr, wpr]
    };

    let mut w_par = Vec::with_capacity(num_edges);
    let mut w_perp = Vec::with_capacity(num_edges);
    let mut w_rot = Vec::with_capacity(num_edges);
    let mut w_prol = Vec::with_capacity(num_edges);
    if num_edges >= PAR_MIN {
        let rows: Vec<[f32; 4]> = (0..num_edges)
            .into_par_iter()
            .map(|e| {
                if he <= 128 {
                    let (mut h1, mut h2) = ([0.0f32; 128], [0.0f32; 128]);
                    eval_with(e, &mut h1[..he], &mut h2[..he])
                } else {
                    let (mut h1, mut h2) = (vec![0.0f32; he], vec![0.0f32; he]);
                    eval_with(e, &mut h1, &mut h2)
                }
            })
            .collect();
        for r in rows {
            w_par.push(r[0]);
            w_perp.push(r[1]);
            w_rot.push(r[2]);
            w_prol.push(r[3]);
        }
    } else {
        let (mut h1_s, mut h2_s) = ([0.0f32; 128], [0.0f32; 128]);
        let (mut h1_v, mut h2_v) = if he > 128 {
            (vec![0.0f32; he], vec![0.0f32; he])
        } else {
            (Vec::new(), Vec::new())
        };
        let (h1, h2): (&mut [f32], &mut [f32]) = if he <= 128 {
            (&mut h1_s[..he], &mut h2_s[..he])
        } else {
            (&mut h1_v, &mut h2_v)
        };
        for e in 0..num_edges {
            let r = eval_with(e, h1, h2);
            w_par.push(r[0]);
            w_perp.push(r[1]);
            w_rot.push(r[2]);
            w_prol.push(r[3]);
        }
    }
    (w_par, w_perp, w_rot, w_prol)
}

/// Track 12/13 strictly residual-free 15-scalar multiscale node features (`GEODE_NODE_SCALARS = 15`),
/// mirroring `GeodeSolver._build_level_cache`.
pub(crate) fn extract_node_features_15(
    level: &AmgLevel,
    lvl_frac: f32,
    n_level0: usize,
) -> Vec<f32> {
    let n = level.num_nodes;
    let d = level.dof_dim;
    let dd = d * d;

    let mut deg_cnt = vec![0.0f32; n];
    let mut mean_k_norm = vec![0.0f32; n];
    let mut mean_k_eff = vec![0.0f32; n];
    let mut free_nbr_cnt = vec![0.0f32; n];
    let has_edges = !level.edges.is_empty();
    for (ei, e) in level.edges.iter().enumerate() {
        let (u, v) = (e.src as usize, e.dst as usize);
        deg_cnt[u] += 1.0;
        deg_cnt[v] += 1.0;
        mean_k_norm[u] += level.edge_k_norm[ei];
        mean_k_norm[v] += level.edge_k_norm[ei];
        mean_k_eff[u] += level.edge_k_eff_ratio[ei];
        mean_k_eff[v] += level.edge_k_eff_ratio[ei];
        if level.free_mask[v] {
            free_nbr_cnt[u] += 1.0;
        }
        if level.free_mask[u] {
            free_nbr_cnt[v] += 1.0;
        }
    }

    let tr_sum = active_block_traces(level, &level.d_sum);
    let rg_scale_val = ((n_level0 as f32 / n.max(1) as f32).max(1.0)).ln() / 10.0;

    let mut out = vec![0.0f32; n * GEODE_NODE_SCALARS];
    let mut tmp = [0.0f32; 36];
    let mut d_act = [0.0f32; 36];
    for i in 0..n {
        let pa = level.block(&level.p_active, i);
        let dp = level.block(&level.d_phys, i);
        let di = level.block(&level.d_inv_sqrt, i);
        mat_d_mul_into(dp, pa, d, &mut tmp[..dd]);
        mat_d_mul_into(pa, &tmp[..dd], d, &mut d_act[..dd]);

        let mut d_act_dim = 0.0f32;
        let mut d_trace = 0.0f32;
        for a in 0..d {
            d_act_dim += pa[a * d + a];
            d_trace += d_act[a * d + a];
        }
        let d_act_dim = d_act_dim.max(1.0);
        let d_trace = d_trace.max(1e-30);
        // Symmetric D_inv_sqrt => tr(D_inv_sqrt^2) = ||D_inv_sqrt||_F^2.
        let d_pinv_trace = di
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .max(0.0) as f32;
        let d_frob = d_act[..dd]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .max(1e-60)
            .sqrt() as f32;
        let aniso = ((d_frob / d_trace) * d_act_dim.sqrt() - 1.0).clamp(0.0, 2.5);
        let cond_proxy = (d_trace * d_pinv_trace / (d_act_dim * d_act_dim)).max(1.0);
        let log_cond_d = cond_proxy.ln().clamp(0.0, 14.0) / 14.0;

        let deg_safe = deg_cnt[i].max(1.0);
        let (mk_norm, mk_eff, free_frac) = if has_edges {
            (
                (mean_k_norm[i] / deg_safe).clamp(0.0, 2.0),
                (mean_k_eff[i] / deg_safe).clamp(0.0, 1.0),
                (free_nbr_cnt[i] / deg_safe).clamp(0.0, 1.0),
            )
        } else {
            (0.0, 0.0, 1.0)
        };
        let log_deg = deg_cnt[i].ln_1p().clamp(0.0, 6.0) / 3.0;
        let gal_amp = ((tr_sum[i] / d_trace).clamp(1.0, 1e6)).ln() / 10.0;
        let rot_energy_frac = if d == 6 {
            ((d_act[3 * 6 + 3] + d_act[4 * 6 + 4] + d_act[5 * 6 + 5]).max(0.0) / d_trace)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };

        let fk = level.fiber_kind[i];
        let dst = &mut out[i * GEODE_NODE_SCALARS..(i + 1) * GEODE_NODE_SCALARS];
        dst[0] = level.stiff_ratio[i].clamp(0.0, 1.0);
        dst[1] = aniso;
        dst[2] = log_cond_d;
        dst[3] = mk_norm;
        dst[4] = mk_eff;
        dst[5] = log_deg;
        dst[6] = gal_amp;
        dst[7] = lvl_frac;
        dst[8] = rg_scale_val;
        dst[9] = rot_energy_frac;
        dst[10] = f32::from(fk == GEODE_FIBER_RIGID_LINEAR)
            + 0.5 * f32::from(fk == GEODE_FIBER_COSSERAT_ROD);
        dst[11] = f32::from(fk == GEODE_FIBER_RIGID_ANGULAR);
        dst[12] = f32::from(fk == GEODE_FIBER_SCALAR_FIELD);
        dst[13] = f32::from(fk == GEODE_FIBER_RIGID_6DOF);
        dst[14] = free_frac;
    }
    out
}

/// Evaluate Track 13 residual-free NodeMLP + SPD Head (`15 -> H_n -> H_n -> 5`) on CPU.
pub(crate) fn eval_spd_heads_cpu(
    w: &GeodeWeights,
    node_feats: &[f32],
    num_nodes: usize,
) -> Vec<f32> {
    let hn = w.cfg.hidden_node;
    let mut out = vec![0.0f32; num_nodes * GEODE_SPD_OUT_CHANNELS];
    let eval_with = |v: usize, h1: &mut [f32], h2: &mut [f32], dst: &mut [f32]| {
        let x = &node_feats[v * GEODE_NODE_SCALARS..(v + 1) * GEODE_NODE_SCALARS];
        dense_layer_silu(x, &w.node_w0, &w.node_b0, GEODE_NODE_SCALARS, hn, true, h1);
        dense_layer_silu(h1, &w.node_w1, &w.node_b1, hn, hn, true, h2);
        dense_layer_silu(
            h2,
            &w.spd_w,
            &w.spd_b,
            hn,
            GEODE_SPD_OUT_CHANNELS,
            false,
            dst,
        );
    };
    if num_nodes >= 64 {
        out.par_chunks_exact_mut(GEODE_SPD_OUT_CHANNELS)
            .enumerate()
            .for_each(|(v, dst)| {
                if hn <= 128 {
                    let (mut h1, mut h2) = ([0.0f32; 128], [0.0f32; 128]);
                    eval_with(v, &mut h1[..hn], &mut h2[..hn], dst);
                } else {
                    let (mut h1, mut h2) = (vec![0.0f32; hn], vec![0.0f32; hn]);
                    eval_with(v, &mut h1, &mut h2, dst);
                }
            });
    } else {
        let (mut h1_s, mut h2_s) = ([0.0f32; 128], [0.0f32; 128]);
        let (mut h1_v, mut h2_v) = if hn > 128 {
            (vec![0.0f32; hn], vec![0.0f32; hn])
        } else {
            (Vec::new(), Vec::new())
        };
        let (h1, h2): (&mut [f32], &mut [f32]) = if hn <= 128 {
            (&mut h1_s[..hn], &mut h2_s[..hn])
        } else {
            (&mut h1_v, &mut h2_v)
        };
        for (v, dst) in out
            .as_chunks_mut::<GEODE_SPD_OUT_CHANNELS>()
            .0
            .iter_mut()
            .enumerate()
        {
            eval_with(v, h1, h2, dst);
        }
    }
    out
}

pub(crate) struct Stage1MomSignals<'a> {
    pub g_tilde: &'a [[f32; 6]],
    pub p_g: &'a [[f32; 6]],
    pub s1_tilde: &'a [[f32; 6]],
    pub s2_tilde: &'a [[f32; 6]],
    pub y_tilde: &'a [[f32; 6]],
    pub rt_tilde: &'a [[f32; 6]],
    pub tr_ratio: &'a [f32],
    pub mem_prev: Option<&'a [f32]>,
    pub s_rob: f32,
    pub iteration: usize,
}

pub(crate) struct ExtractedMomInputs {
    pub inputs: Vec<f32>,
    pub g_hats: Vec<[f32; 6]>,
    pub has_trunc: Vec<f32>,
}

/// Extract Stage-1 Level-0 `(18 + mem_dim)` $O(3)$-invariant momentum/DAT/GRU inputs,
/// mirroring `GeodeSolver._compute_stage1_momentum`.
pub(crate) fn extract_mom_inputs_18(
    lvl0: &AmgLevel,
    cfg: &GeodeConfig,
    dm: usize,
    sig: &Stage1MomSignals<'_>,
) -> ExtractedMomInputs {
    let n0 = lvl0.num_nodes;
    let d0 = lvl0.dof_dim;
    let in_dim = GEODE_MOM_SCALARS + dm;
    let mut inputs = vec![0.0f32; n0 * in_dim];
    let mut g_hats = vec![[0.0f32; 6]; n0];
    let mut has_trunc = vec![0.0f32; n0];

    let eps_s = 1e-12 * sig.s_rob;
    let eps_u = 1e-10 * sig.s_rob;
    let ss_floor = (1e-5 * sig.s_rob) * (1e-5 * sig.s_rob);
    let iter_decay = 1.0 / (1.0 + 0.5 * sig.iteration as f32);
    let valid_mem = sig.mem_prev.filter(|m| dm > 0 && m.len() == n0 * dm);

    for i in 0..n0 {
        let tr = sig.tr_ratio[i];
        let ht = if tr > 1e-4 { 1.0f32 } else { 0.0f32 };
        has_trunc[i] = ht;
        let rt_in = if cfg.use_r_trunc_feedback && ht > 0.0 {
            sig.rt_tilde[i]
        } else {
            [0.0; 6]
        };
        let tr_feat = if cfg.use_r_trunc_feedback {
            tr.clamp(0.0, 1.0) * ht
        } else {
            0.0
        };

        let (g_hat, g_n) = safe_unit6(sig.g_tilde[i], eps_u);
        let (s1_hat, s1_n) = safe_unit6(sig.s1_tilde[i], eps_u);
        let (_s2_hat, s2_n) = safe_unit6(sig.s2_tilde[i], eps_u);
        let (y_hat, y_n) = safe_unit6(sig.y_tilde[i], eps_u);
        let (rt_hat, rt_n) = safe_unit6(rt_in, eps_u);
        let (pg_hat, pg_n) = safe_unit6(sig.p_g[i], eps_u);
        g_hats[i] = g_hat;

        let g_denom = g_n + 1e-4 * sig.s_rob;
        let s1_denom = s1_n + 1e-4 * sig.s_rob;

        let sy = dot6(sig.s1_tilde[i], sig.y_tilde[i]);
        let ss = dot6(sig.s1_tilde[i], sig.s1_tilde[i]) + ss_floor;
        let rayleigh = (sy / ss).clamp(-1e4, 1e4).asinh();

        let rot_ratio = if d0 == 6 {
            let g = sig.g_tilde[i];
            let pol_n = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            let ax_n = (g[3] * g[3] + g[4] * g[4] + g[5] * g[5]).sqrt();
            (ax_n / (pol_n + ax_n + eps_s)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fk = lvl0.fiber_kind[i];
        let kind_tag = if fk == GEODE_FIBER_RIGID_6DOF {
            1.0
        } else if fk == GEODE_FIBER_SCALAR_FIELD {
            0.5
        } else {
            0.0
        };

        let dst = &mut inputs[i * in_dim..(i + 1) * in_dim];
        dst[0] = ((g_n + eps_s) / sig.s_rob).ln().clamp(-10.0, 10.0);
        dst[1] = (s1_n / g_denom).clamp(0.0, 1e4).ln_1p();
        dst[2] = (s2_n / g_denom).clamp(0.0, 1e4).ln_1p();
        dst[3] = (y_n / g_denom).clamp(0.0, 1e4).ln_1p();
        dst[4] = (rt_n / s1_denom).clamp(0.0, 1e4).ln_1p() * ht;
        dst[5] = (pg_n / g_denom).clamp(0.0, 1e4).ln_1p();
        dst[6] = dot6(g_hat, s1_hat).clamp(-1.0, 1.0);
        dst[7] = dot6(s1_hat, y_hat).clamp(-1.0, 1.0);
        dst[8] = dot6(g_hat, y_hat).clamp(-1.0, 1.0);
        dst[9] = dot6(g_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        dst[10] = dot6(s1_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        dst[11] = dot6(pg_hat, s1_hat).clamp(-1.0, 1.0);
        dst[12] = rayleigh;
        dst[13] = tr_feat;
        dst[14] = iter_decay;
        dst[15] = lvl0.stiff_ratio[i].clamp(0.0, 1.0);
        dst[16] = rot_ratio;
        dst[17] = kind_tag;
        if let Some(mprev) = valid_mem {
            dst[GEODE_MOM_SCALARS..in_dim].copy_from_slice(&mprev[i * dm..(i + 1) * dm]);
        }
    }
    ExtractedMomInputs {
        inputs,
        g_hats,
        has_trunc,
    }
}

/// Evaluate Stage-1 Level-0 Momentum / DAT / Scalar GRU branch (`(18+dm) -> H_m -> (3+dm)`) on CPU.
pub(crate) fn eval_mom_heads_cpu(
    w: &GeodeWeights,
    mom_inputs: &[f32],
    num_nodes: usize,
) -> Vec<f32> {
    let dm = w.effective_mom_mem_dim();
    let hm = w.mom_hidden;
    let in_dim = GEODE_MOM_SCALARS + dm;
    let out_stride = GEODE_MOM_OUT_CHANNELS + dm;
    let mut out = vec![0.0f32; num_nodes * out_stride];
    let (Some(enc_w), Some(enc_b)) = (&w.mom_enc_w, &w.mom_enc_b) else {
        return out;
    };
    if hm == 0 {
        return out;
    }

    let eval_row = |v: usize, dst: &mut [f32]| {
        let mut h_mom = vec![0.0f32; hm];
        let x = &mom_inputs[v * in_dim..(v + 1) * in_dim];
        dense_layer_silu(x, enc_w, enc_b, in_dim, hm, true, &mut h_mom);
        if let (Some(mw), Some(mb)) = (&w.mom_w, &w.mom_b)
            && w.cfg.use_momentum_head
        {
            dense_layer_silu(
                &h_mom,
                mw,
                mb,
                hm,
                GEODE_MOM_OUT_CHANNELS,
                false,
                &mut dst[0..GEODE_MOM_OUT_CHANNELS],
            );
        }
        if dm > 0
            && let (Some(gw), Some(gb), Some(cw), Some(cb)) =
                (&w.mem_gate_w, &w.mem_gate_b, &w.mem_cand_w, &w.mem_cand_b)
        {
            let h_prev = &x[GEODE_MOM_SCALARS..in_dim];
            let mut mh = Vec::with_capacity(hm + dm);
            mh.extend_from_slice(&h_mom);
            mh.extend_from_slice(h_prev);
            let mut zg = vec![0.0f32; dm];
            let mut hc = vec![0.0f32; dm];
            dense_layer_silu(&mh, gw, gb, hm + dm, dm, false, &mut zg);
            dense_layer_silu(&mh, cw, cb, hm + dm, dm, false, &mut hc);
            for m in 0..dm {
                let z = sigmoid_f32(zg[m]);
                dst[GEODE_MOM_OUT_CHANNELS + m] = (1.0 - z) * h_prev[m] + z * hc[m].tanh();
            }
        }
    };

    if num_nodes >= PAR_MIN {
        out.par_chunks_exact_mut(out_stride)
            .enumerate()
            .for_each(|(v, dst)| eval_row(v, dst));
    } else {
        for (v, dst) in out.chunks_exact_mut(out_stride).enumerate() {
            eval_row(v, dst);
        }
    }
    out
}

/// Track 8/12 continuous scale-invariant RG coarse gain $\gamma_{l+1} > 0$ (`4 -> 8 -> 1`).
pub(crate) fn compute_rg_coarse_gain(
    w: &GeodeWeights,
    lvl_idx: usize,
    lvl_frac: f32,
    n_fine: usize,
    next_level: &AmgLevel,
    mean_stiff: f32,
) -> f32 {
    if !w.cfg.use_multigrid {
        return 0.0;
    }
    if let Some(rg) = &w.rg_gain {
        let ratio_log = ((n_fine as f32 / next_level.num_nodes.max(1) as f32).max(1.0)).ln() / 3.0;
        let tr_sum: f64 = active_block_traces(next_level, &next_level.d_sum)
            .into_iter()
            .map(f64::from)
            .sum::<f64>()
            .max(1e-30);
        let tr_gal: f64 = active_block_traces(next_level, &next_level.d_phys)
            .into_iter()
            .map(f64::from)
            .sum::<f64>()
            .max(1e-30);
        let gal_amp_log = ((tr_sum / tr_gal).clamp(1.0, 1e6)).ln() as f32 / 5.0;
        let inp = [lvl_frac, ratio_log, mean_stiff.clamp(0.0, 1.0), gal_amp_log];
        let mut h = vec![0.0f32; rg.hidden];
        let mut out = [0.0f32; 1];
        dense_layer_silu(
            &inp,
            &rg.w0,
            &rg.b0,
            GEODE_RG_GAIN_SCALARS,
            rg.hidden,
            true,
            &mut h,
        );
        dense_layer_silu(&h, &rg.w1, &rg.b1, rg.hidden, 1, false, &mut out);
        return (GEODE_RG_GAIN_DELTA_MAX * out[0].tanh()).exp();
    }
    if !w.coarse_gain_logits.is_empty() {
        let idx = lvl_idx.min(w.coarse_gain_logits.len() - 1);
        return (GEODE_RG_GAIN_DELTA_MAX * w.coarse_gain_logits[idx].tanh()).exp();
    }
    0.0
}
