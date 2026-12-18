//! Parity-graded $O(3)$-invariant feature extraction, True Cellular Sheaf edge normalization,
//! CPU MLP weight evaluation, and Track 6 GENERIC conservative-flux SGS kernel for GEODE 2.0.

use super::operator::sym_max_eigenvalue_3x3;
use super::sheaf::{
    dot3, mat3_mul, mat3_mul_vec, robust_scale, safe_unit3, GeodeAmgLevel, GeodeSheafEdge,
};
use super::spec::{
    dense_layer_silu, sigmoid_f32, softplus_f32, GeodeHyper, GeodeSgsReport, GEODE_EDGE_CONTACT,
    GEODE_EDGE_ELASTIC, GEODE_EDGE_FSI_COUPLE, GEODE_EDGE_SCALARS_V1, GEODE_EDGE_SCALAR_FLUX,
    GEODE_FIBER_SCALAR_FIELD, GEODE_NODE_SCALARS_V1,
};
use crate::capsule::ModelCapsule;
use crate::{OracleError, OracleResult};

pub(super) fn edge_degree_norm(edges: &[GeodeSheafEdge], num_nodes: usize) -> (Vec<f32>, Vec<f32>) {
    if edges.is_empty() {
        return (Vec::new(), vec![1.0f32; num_nodes]);
    }
    let mut deg = vec![0.0f32; num_nodes];
    for e in edges {
        let w = e.stiffness.max(1e-12);
        deg[e.src as usize] += w;
        deg[e.dst as usize] += w;
    }
    let inv_sqrt_deg: Vec<f32> = deg
        .iter()
        .map(|&d| if d > 1e-12 { 1.0 / d.sqrt() } else { 1.0 })
        .collect();
    let edge_norm: Vec<f32> = edges
        .iter()
        .map(|e| {
            e.stiffness.max(1e-12) * inv_sqrt_deg[e.src as usize] * inv_sqrt_deg[e.dst as usize]
        })
        .collect();
    (edge_norm, inv_sqrt_deg)
}

/// Compute exact $O(3)$-invariant block-normalized True Cellular Sheaf edge weights
/// $\tilde{k}_e = k_e / \max(\rho_u, \rho_v)$ using exact 3×3 Jacobi eigenvalues.
pub(super) fn compute_sheaf_edge_norm(
    level: &GeodeAmgLevel,
    use_true_sheaf: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (edge_norm, inv_sqrt_deg) = edge_degree_norm(&level.edges, level.num_nodes);
    if !use_true_sheaf || level.edges.is_empty() {
        let raw_k = level.edges.iter().map(|e| e.stiffness.max(1e-12)).collect();
        return (raw_k, edge_norm, inv_sqrt_deg);
    }
    let n = level.num_nodes;
    let mut k_deg = vec![[0.0f32; 9]; n];
    for e in &level.edges {
        let w = e.stiffness.max(1e-12);
        let (u, v) = (e.src as usize, e.dst as usize);
        if e.edge_kind == GEODE_EDGE_FSI_COUPLE {
            let ne = e.edge_dir;
            let src_sc = level.fiber_kind[u] == GEODE_FIBER_SCALAR_FIELD;
            let (sc, pol) = if src_sc { (u, v) } else { (v, u) };
            k_deg[sc][0] += w;
            for r in 0..3 {
                for c in 0..3 {
                    k_deg[pol][r * 3 + c] += w * ne[r] * ne[c];
                }
            }
        } else if e.edge_kind == GEODE_EDGE_SCALAR_FLUX {
            k_deg[u][0] += w;
            k_deg[v][0] += w;
        } else {
            for idx in [u, v] {
                k_deg[idx][0] += w;
                k_deg[idx][4] += w;
                k_deg[idx][8] += w;
            }
        }
    }
    let mut rho = vec![0.0f32; n];
    for i in 0..n {
        if !level.free_mask[i] {
            continue;
        }
        let b = mat3_mul(
            &level.d_inv_sqrt[i],
            &mat3_mul(&k_deg[i], &level.d_inv_sqrt[i]),
        );
        rho[i] = sym_max_eigenvalue_3x3(b);
    }
    let edge_k_norm = level
        .edges
        .iter()
        .map(|e| {
            let rm = rho[e.src as usize].max(rho[e.dst as usize]).max(1e-12);
            e.stiffness.max(1e-12) / rm
        })
        .collect();
    (edge_k_norm, edge_norm, inv_sqrt_deg)
}

pub(super) fn anisotropic_neighbor_summary(
    v: &[[f32; 3]],
    level: &GeodeAmgLevel,
    edge_k_norm: &[f32],
    inv_sqrt_deg: &[f32],
    use_aniso: bool,
    use_true_sheaf: bool,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let n = v.len();
    let mut out_par = vec![[0.0f32; 3]; n];
    let mut out_perp = vec![[0.0f32; 3]; n];
    if level.edges.is_empty() {
        return (out_par, out_perp);
    }
    for (idx, e) in level.edges.iter().enumerate() {
        let (i, j) = (e.src as usize, e.dst as usize);
        let (ui, uj) = if use_true_sheaf {
            (
                mat3_mul_vec(&level.d_inv_sqrt[i], v[i]),
                mat3_mul_vec(&level.d_inv_sqrt[j], v[j]),
            )
        } else {
            let (di, dj) = (inv_sqrt_deg[i], inv_sqrt_deg[j]);
            (
                [v[i][0] * di, v[i][1] * di, v[i][2] * di],
                [v[j][0] * dj, v[j][1] * dj, v[j][2] * dj],
            )
        };
        let w = if use_true_sheaf {
            edge_k_norm[idx]
        } else {
            e.stiffness.max(1e-12)
        };
        if e.edge_kind == GEODE_EDGE_FSI_COUPLE {
            let ne = e.edge_dir;
            let src_sc = level.fiber_kind[i] == GEODE_FIBER_SCALAR_FIELD;
            let diff0 = if src_sc {
                dot3(ne, uj) - ui[0]
            } else {
                uj[0] - dot3(ne, ui)
            };
            let f0 = w * diff0;
            if src_sc {
                out_par[i][0] += f0;
                for a in 0..3 {
                    out_par[j][a] -= f0 * ne[a];
                }
            } else {
                for a in 0..3 {
                    out_par[i][a] += f0 * ne[a];
                }
                out_par[j][0] -= f0;
            }
            continue;
        }
        let diff = [uj[0] - ui[0], uj[1] - ui[1], uj[2] - ui[2]];
        let is_spatial =
            e.edge_kind != GEODE_EDGE_SCALAR_FLUX && dot3(e.edge_dir, e.edge_dir) > 0.25;
        let (dp, dt) = if use_aniso && is_spatial {
            let eh = e.edge_dir;
            let p = dot3(diff, eh);
            (
                [w * p * eh[0], w * p * eh[1], w * p * eh[2]],
                [
                    w * (diff[0] - p * eh[0]),
                    w * (diff[1] - p * eh[1]),
                    w * (diff[2] - p * eh[2]),
                ],
            )
        } else if e.edge_kind == GEODE_EDGE_SCALAR_FLUX {
            ([w * diff[0], 0.0, 0.0], [0.0; 3])
        } else {
            ([w * diff[0], w * diff[1], w * diff[2]], [0.0; 3])
        };
        for a in 0..3 {
            out_par[i][a] += dp[a];
            out_par[j][a] -= dp[a];
            out_perp[i][a] += dt[a];
            out_perp[j][a] -= dt[a];
        }
    }
    for i in 0..n {
        if use_true_sheaf {
            out_par[i] = mat3_mul_vec(&level.d_inv_sqrt[i], out_par[i]);
            out_perp[i] = mat3_mul_vec(&level.d_inv_sqrt[i], out_perp[i]);
        } else {
            let d = inv_sqrt_deg[i];
            for a in 0..3 {
                out_par[i][a] *= d;
                out_perp[i][a] *= d;
            }
        }
    }
    (out_par, out_perp)
}

#[inline]
fn fiber_parity(fk: u8) -> u8 {
    if fk == GEODE_FIBER_SCALAR_FIELD {
        0
    } else if fk == 2 || fk == 3 {
        2
    } else {
        1
    }
}

/// Extract exact 11-scalar (v1) or 14-scalar (v2) parity-graded endpoint-symmetric edge features.
pub fn extract_geode_level_edge_features(
    level: &GeodeAmgLevel,
    g_tilde: &[[f32; 3]],
    s_rob: f32,
    lvl_frac: f32,
    edge_scalars: usize,
    use_true_sheaf: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (edge_k_norm, edge_norm, inv_sqrt_deg) = compute_sheaf_edge_norm(level, use_true_sheaf);
    let stride = if edge_scalars <= GEODE_EDGE_SCALARS_V1 {
        GEODE_EDGE_SCALARS_V1
    } else {
        edge_scalars
    };
    let is_v2 = stride > GEODE_EDGE_SCALARS_V1;
    let mut feats = vec![0.0f32; level.edges.len() * stride];
    let eps_s = 1e-12 * s_rob;
    let eps_u = (1e-10 * s_rob).max(1e-12);
    for (idx, e) in level.edges.iter().enumerate() {
        let (su, sv) = (e.src as usize, e.dst as usize);
        let gi = g_tilde[su];
        let gj = g_tilde[sv];
        let (gi_hat, gi_n) = safe_unit3(gi, eps_u);
        let (gj_hat, gj_n) = safe_unit3(gj, eps_u);
        let li = ((gi_n + eps_s) / s_rob).ln().clamp(-10.0, 10.0);
        let lj = ((gj_n + eps_s) / s_rob).ln().clamp(-10.0, 10.0);
        let raw_cos = dot3(gi_hat, gj_hat).clamp(-1.0, 1.0);
        let (pu, pv) = (
            fiber_parity(level.fiber_kind[su]),
            fiber_parity(level.fiber_kind[sv]),
        );
        let cos_g = if !is_v2 || pu == pv {
            raw_cos
        } else if pu == 0 || pv == 0 {
            0.0
        } else {
            raw_cos.abs()
        };
        let align_axis = if e.edge_kind == GEODE_EDGE_SCALAR_FLUX {
            0.0
        } else if e.edge_kind == GEODE_EDGE_FSI_COUPLE {
            let g_pol = if pu == 0 { gj } else { gi };
            let (gp_hat, _) = safe_unit3(g_pol, eps_u);
            dot3(gp_hat, e.edge_dir).abs().clamp(0.0, 1.0)
        } else {
            let diff = [gj[0] - gi[0], gj[1] - gi[1], gj[2] - gi[2]];
            let (diff_hat, _) = safe_unit3(diff, eps_u);
            dot3(diff_hat, e.edge_dir).abs().clamp(0.0, 1.0)
        };
        let base = idx * stride;
        feats[base] = edge_norm[idx].clamp(0.0, 2.0);
        feats[base + 1] = e.strain.clamp(-5.0, 5.0);
        feats[base + 2] = cos_g;
        feats[base + 3] = align_axis;
        feats[base + 4] = 0.5 * (li + lj);
        feats[base + 5] = (li - lj).abs();
        feats[base + 6] = lvl_frac;
        if is_v2 {
            let iso = match e.edge_kind {
                GEODE_EDGE_ELASTIC | GEODE_EDGE_SCALAR_FLUX => 1.0,
                GEODE_EDGE_CONTACT => 0.05,
                _ => 0.5,
            };
            feats[base + 7] = iso;
            feats[base + 8] = if e.edge_kind == 0 { 1.0 } else { 0.0 };
            feats[base + 9] = if e.edge_kind == 1 { 1.0 } else { 0.0 };
            feats[base + 10] = if e.edge_kind == 2 { 1.0 } else { 0.0 };
            feats[base + 11] = if e.edge_kind == 3 { 1.0 } else { 0.0 };
            feats[base + 12] = if e.edge_kind == GEODE_EDGE_SCALAR_FLUX {
                1.0
            } else {
                0.0
            };
            feats[base + 13] = if e.edge_kind == GEODE_EDGE_FSI_COUPLE {
                1.0
            } else {
                0.0
            };
        } else {
            feats[base + 7] = if e.edge_kind == 0 { 1.0 } else { 0.0 };
            feats[base + 8] = if e.edge_kind == 1 { 1.0 } else { 0.0 };
            feats[base + 9] = if e.edge_kind == 2 { 1.0 } else { 0.0 };
            feats[base + 10] = if e.edge_kind == 3 { 1.0 } else { 0.0 };
        }
    }
    (feats, edge_k_norm, inv_sqrt_deg)
}

pub(super) struct LevelVectors<'a> {
    pub g: &'a [[f32; 3]],
    pub s1: &'a [[f32; 3]],
    pub s2: &'a [[f32; 3]],
    pub y: &'a [[f32; 3]],
    pub r_trunc: &'a [[f32; 3]],
    pub trunc_ratio: &'a [f32],
    pub s_rob: f32,
}

pub(super) struct NodeInputBatch {
    pub packed: Vec<f32>,
    pub u_basis: Vec<[[f32; 3]; 4]>,
    pub has_trunc: Vec<f32>,
    pub g_hats: Vec<[f32; 3]>,
}

pub(super) struct NodeExtractConfig {
    pub node_scalars: usize,
    pub mem_dim: usize,
    pub iteration: usize,
    pub lvl_frac: f32,
}

pub(super) fn extract_level_node_inputs(
    level: &GeodeAmgLevel,
    vecs: &LevelVectors<'_>,
    g_nbr: (&[[f32; 3]], &[[f32; 3]]),
    mem_prev: Option<&[f32]>,
    cfg: NodeExtractConfig,
) -> NodeInputBatch {
    let NodeExtractConfig {
        node_scalars,
        mem_dim,
        iteration,
        lvl_frac,
    } = cfg;
    let (g_nbr_par, g_nbr_perp) = g_nbr;
    let n = level.num_nodes;
    let ns = if node_scalars <= GEODE_NODE_SCALARS_V1 {
        GEODE_NODE_SCALARS_V1
    } else {
        node_scalars
    };
    let in_dim = ns + mem_dim;
    let mut packed = vec![0.0f32; n * in_dim];
    let mut u_basis = vec![[[0.0f32; 3]; 4]; n];
    let mut has_trunc = vec![0.0f32; n];
    let mut g_hats = vec![[0.0f32; 3]; n];
    let s_rob = vecs.s_rob;
    let eps_s = 1e-12 * s_rob;
    let eps_u = (1e-10 * s_rob).max(1e-12);
    let iter_decay = 1.0 / (1.0 + 0.5 * iteration as f32);
    let ss_eps = (1e-5 * s_rob) * (1e-5 * s_rob);

    for i in 0..n {
        let ht = if vecs.trunc_ratio[i] > 1e-4 {
            1.0f32
        } else {
            0.0
        };
        has_trunc[i] = ht;
        let rt_in = [
            vecs.r_trunc[i][0] * ht,
            vecs.r_trunc[i][1] * ht,
            vecs.r_trunc[i][2] * ht,
        ];
        let tr_feat = vecs.trunc_ratio[i].clamp(0.0, 1.0) * ht;

        let (g_hat, g_n) = safe_unit3(vecs.g[i], eps_u);
        let (s1_hat, s1_n) = safe_unit3(vecs.s1[i], eps_u);
        let (_s2_hat, s2_n) = safe_unit3(vecs.s2[i], eps_u);
        let (y_hat, y_n) = safe_unit3(vecs.y[i], eps_u);
        let (rt_hat, rt_n) = safe_unit3(rt_in, eps_u);
        let (gp_hat, gp_n) = safe_unit3(g_nbr_par[i], eps_u);
        let (gt_hat, gt_n) = safe_unit3(g_nbr_perp[i], eps_u);

        g_hats[i] = g_hat;
        u_basis[i] = [s1_hat, y_hat, rt_hat, gp_hat];

        let g_denom = g_n + 1e-4 * s_rob;
        let s1_denom = s1_n + 1e-4 * s_rob;
        let sy = dot3(vecs.s1[i], vecs.y[i]);
        let ss = dot3(vecs.s1[i], vecs.s1[i]) + ss_eps;
        let rayleigh = (sy / ss).clamp(-1e4, 1e4).asinh();

        let dp = &level.d_phys[i];
        let d_trace = (dp[0] + dp[4] + dp[8]).max(1e-12);
        let d_frob = dp.iter().map(|&x| x * x).sum::<f32>().max(1e-24).sqrt();
        let aniso = ((d_frob / d_trace) * 1.732_050_8 - 1.0).clamp(0.0, 2.5);

        let fk = level.fiber_kind[i];
        let is_rl = if fk == 1 { 1.0f32 } else { 0.0 };
        let is_ra = if fk == 2 { 1.0f32 } else { 0.0 };
        let is_rod = if fk == 3 { 1.0f32 } else { 0.0 };

        let b = i * in_dim;
        packed[b] = ((g_n + eps_s) / s_rob).ln().clamp(-10.0, 10.0);
        packed[b + 1] = (s1_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 2] = (s2_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 3] = (y_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 4] = (rt_n / s1_denom).clamp(0.0, 1e4).ln_1p() * ht;
        packed[b + 5] = (gp_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 6] = (gt_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 7] = dot3(g_hat, s1_hat).clamp(-1.0, 1.0);
        packed[b + 8] = dot3(s1_hat, y_hat).clamp(-1.0, 1.0);
        packed[b + 9] = dot3(g_hat, y_hat).clamp(-1.0, 1.0);
        packed[b + 10] = dot3(g_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        packed[b + 11] = dot3(s1_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        packed[b + 12] = dot3(g_hat, gp_hat).clamp(-1.0, 1.0);
        packed[b + 13] = dot3(g_hat, gt_hat).clamp(-1.0, 1.0);
        packed[b + 14] = rayleigh;
        packed[b + 15] = level.stiff_ratio[i].clamp(0.0, 1.0);
        packed[b + 16] = aniso;
        packed[b + 17] = tr_feat;
        packed[b + 18] = iter_decay;
        packed[b + 19] = lvl_frac;
        packed[b + 20] = is_rl + 0.5 * is_rod;
        packed[b + 21] = is_ra;
        if ns >= 24 {
            packed[b + 22] = if fk == GEODE_FIBER_SCALAR_FIELD {
                1.0
            } else {
                0.0
            };
            packed[b + 23] = 0.0;
        }
        if mem_dim > 0
            && let Some(mp) = mem_prev
            && mp.len() == n * mem_dim
        {
            packed[b + ns..b + in_dim].copy_from_slice(&mp[i * mem_dim..(i + 1) * mem_dim]);
        }
    }
    NodeInputBatch {
        packed,
        u_basis,
        has_trunc,
        g_hats,
    }
}

pub(super) struct GeodeSgsWeights {
    pub w0: Vec<f32>,
    pub b0: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub hidden: usize,
}

type GeodeGruWeights = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

pub(super) struct GeodeWeights {
    pub e_out_dim: usize,
    pub spd_out_dim: usize,
    pub e_w0: Vec<f32>,
    pub e_b0: Vec<f32>,
    pub e_w1: Vec<f32>,
    pub e_b1: Vec<f32>,
    pub e_w2: Vec<f32>,
    pub e_b2: Vec<f32>,
    pub n_w0: Vec<f32>,
    pub n_b0: Vec<f32>,
    pub n_w1: Vec<f32>,
    pub n_b1: Vec<f32>,
    pub spd_w: Vec<f32>,
    pub spd_b: Vec<f32>,
    pub mom_head: Option<(Vec<f32>, Vec<f32>)>,
    pub sgs_head: Option<GeodeSgsWeights>,
    pub coarse_gain_logits: Vec<f32>,
    pub coarse_poly_logits: Vec<f32>,
    pub mem_gru: Option<GeodeGruWeights>,
}

impl GeodeWeights {
    pub(super) fn load(capsule: &ModelCapsule, hyper: &mut GeodeHyper) -> OracleResult<Self> {
        let load = |name: &str, expected: usize| -> OracleResult<Vec<f32>> {
            let v = capsule.tensor_f32(name)?;
            if v.len() != expected {
                return Err(OracleError::InvalidInput(format!(
                    "GEODE tensor '{name}' len {} != expected {expected}",
                    v.len()
                )));
            }
            Ok(v)
        };
        let (hn, he, dm) = (hyper.hidden_node, hyper.hidden_edge, hyper.mem_dim);
        let node_in = hyper.node_scalars + dm;
        let e_w0 = load("edge_mlp.0.weight", he * hyper.edge_scalars)?;
        let e_b0 = load("edge_mlp.0.bias", he)?;
        let e_w1 = load("edge_mlp.2.weight", he * he)?;
        let e_b1 = load("edge_mlp.2.bias", he)?;
        let e_b2 = capsule.tensor_f32("edge_mlp.4.bias")?;
        let e_out_dim = e_b2.len();
        if e_out_dim != 2 && e_out_dim != 3 {
            return Err(OracleError::InvalidInput(format!(
                "GEODE edge_mlp.4.bias len {e_out_dim} must be 2 (v1) or 3 (v2)"
            )));
        }
        let e_w2 = load("edge_mlp.4.weight", e_out_dim * he)?;
        if e_out_dim < 3 {
            hyper.use_smoothed_prolongation = false;
        }
        let n_w0 = load("node_enc.0.weight", hn * node_in)?;
        let n_b0 = load("node_enc.0.bias", hn)?;
        let n_w1 = load("node_enc.2.weight", hn * hn)?;
        let n_b1 = load("node_enc.2.bias", hn)?;
        let spd_b = capsule.tensor_f32("spd_head.bias")?;
        let spd_out_dim = spd_b.len();
        if spd_out_dim != 6 && spd_out_dim != 7 {
            return Err(OracleError::InvalidInput(format!(
                "GEODE spd_head.bias len {spd_out_dim} must be 6 (v1) or 7 (v2)"
            )));
        }
        let spd_w = load("spd_head.weight", spd_out_dim * hn)?;
        let mom_head = if let Ok(mw) = capsule.tensor_f32("mom_head.weight") {
            if mw.len() != 3 * hn {
                return Err(OracleError::InvalidInput(format!(
                    "GEODE mom_head.weight len {} != {}",
                    mw.len(),
                    3 * hn
                )));
            }
            let mb = load("mom_head.bias", 3)?;
            hyper.use_momentum_head = true;
            Some((mw, mb))
        } else {
            hyper.use_momentum_head = false;
            None
        };
        let sgs_head = if let Ok(sb0) = capsule.tensor_f32("sgs_flux_head.0.bias") {
            let hs = sb0.len();
            if hs == 0 || hs > 256 {
                return Err(OracleError::InvalidInput(format!(
                    "GEODE sgs_flux_head hidden size {hs} out of bounds"
                )));
            }
            let sw0 = load("sgs_flux_head.0.weight", hs * 4)?;
            let sw1 = load("sgs_flux_head.2.weight", hs)?;
            let sb1 = load("sgs_flux_head.2.bias", 1)?;
            hyper.use_sgs_flux_head = true;
            Some(GeodeSgsWeights {
                w0: sw0,
                b0: sb0,
                w1: sw1,
                b1: sb1,
                hidden: hs,
            })
        } else {
            hyper.use_sgs_flux_head = false;
            None
        };
        let coarse_gain_logits = capsule.tensor_f32("coarse_gain_logits").unwrap_or_default();
        let coarse_poly_logits = capsule.tensor_f32("coarse_poly_logits").unwrap_or_default();
        let mem_gru = if dm > 0 {
            let mh = hn + dm;
            Some((
                load("mem_gate.weight", dm * mh)?,
                load("mem_gate.bias", dm)?,
                load("mem_cand.weight", dm * mh)?,
                load("mem_cand.bias", dm)?,
            ))
        } else {
            None
        };
        Ok(Self {
            e_out_dim,
            spd_out_dim,
            e_w0,
            e_b0,
            e_w1,
            e_b1,
            e_w2,
            e_b2,
            n_w0,
            n_b0,
            n_w1,
            n_b1,
            spd_w,
            spd_b,
            mom_head,
            sgs_head,
            coarse_gain_logits,
            coarse_poly_logits,
            mem_gru,
        })
    }

    pub(super) fn eval_edge_mlp_cpu(
        &self,
        hyper: &GeodeHyper,
        edge_feats: &[f32],
        num_edges: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (he, es, gain) = (hyper.hidden_edge, hyper.edge_scalars, hyper.edge_gain_max);
        let prol_gain = if hyper.use_smoothed_prolongation && self.e_out_dim >= 3 {
            hyper.prol_gain_max
        } else {
            0.0
        };
        let mut h1 = vec![0.0f32; he];
        let mut h2 = vec![0.0f32; he];
        let mut raw = [0.0f32; 3];
        let (mut w_par, mut w_perp, mut w_prol) = (
            Vec::with_capacity(num_edges),
            Vec::with_capacity(num_edges),
            Vec::with_capacity(num_edges),
        );
        for e in 0..num_edges {
            let x = &edge_feats[e * es..(e + 1) * es];
            dense_layer_silu(x, &self.e_w0, &self.e_b0, es, he, true, &mut h1);
            dense_layer_silu(&h1, &self.e_w1, &self.e_b1, he, he, true, &mut h2);
            dense_layer_silu(
                &h2,
                &self.e_w2,
                &self.e_b2,
                he,
                self.e_out_dim,
                false,
                &mut raw[..self.e_out_dim],
            );
            w_par.push(gain * sigmoid_f32(raw[0]));
            w_perp.push(gain * sigmoid_f32(raw[1]));
            w_prol.push(if prol_gain > 0.0 {
                prol_gain * sigmoid_f32(raw[2])
            } else {
                0.0
            });
        }
        (w_par, w_perp, w_prol)
    }

    pub(super) fn eval_node_mlp_cpu(
        &self,
        hyper: &GeodeHyper,
        node_inputs: &[f32],
        num_nodes: usize,
    ) -> Vec<f32> {
        let (hn, ns, dm) = (hyper.hidden_node, hyper.node_scalars, hyper.mem_dim);
        let in_dim = ns + dm;
        let out_stride = 10 + dm;
        let mut out = vec![0.0f32; num_nodes * out_stride];
        let (mut h1, mut h2) = (vec![0.0f32; hn], vec![0.0f32; hn]);
        let (mut spd, mut mom) = ([0.0f32; 7], [0.0f32; 3]);
        let (mut mh, mut zg, mut hc) = (vec![0.0f32; hn + dm], vec![0.0f32; dm], vec![0.0f32; dm]);
        for i in 0..num_nodes {
            let x = &node_inputs[i * in_dim..(i + 1) * in_dim];
            dense_layer_silu(x, &self.n_w0, &self.n_b0, in_dim, hn, true, &mut h1);
            dense_layer_silu(&h1, &self.n_w1, &self.n_b1, hn, hn, true, &mut h2);
            dense_layer_silu(
                &h2,
                &self.spd_w,
                &self.spd_b,
                hn,
                self.spd_out_dim,
                false,
                &mut spd[..self.spd_out_dim],
            );
            if self.spd_out_dim < 7 {
                spd[6] = spd[0];
            }
            let o = i * out_stride;
            out[o..o + 7].copy_from_slice(&spd);
            if let Some((mw, mb)) = &self.mom_head {
                dense_layer_silu(&h2, mw, mb, hn, 3, false, &mut mom);
                out[o + 7..o + 10].copy_from_slice(&mom);
            }
            if dm > 0
                && let Some((gw, gb, cw, cb)) = &self.mem_gru
            {
                let h_prev = &x[ns..in_dim];
                mh[..hn].copy_from_slice(&h2);
                mh[hn..].copy_from_slice(h_prev);
                dense_layer_silu(&mh, gw, gb, hn + dm, dm, false, &mut zg);
                dense_layer_silu(&mh, cw, cb, hn + dm, dm, false, &mut hc);
                for m in 0..dm {
                    let z = sigmoid_f32(zg[m]);
                    out[o + 10 + m] = (1.0 - z) * h_prev[m] + z * hc[m].tanh();
                }
            }
        }
        out
    }
}

/// Apply Track 6 GENERIC conservative-flux SGS closure in-place on coarse 3D fluid brick velocities.
pub(super) fn apply_sgs_flux_cpu(
    sgs: &GeodeSgsWeights,
    u_bricks: &mut [[f32; 3]],
    edges: &[(u32, u32, [f32; 3], f32)],
    dt: f32,
    voxel_size: f32,
    bkm_limit: f32,
) -> GeodeSgsReport {
    let n = u_bricks.len();
    let ke_before = 0.5
        * u_bricks
            .iter()
            .map(|u| f64::from(dot3(*u, *u)))
            .sum::<f64>() as f32;
    if n == 0 || edges.is_empty() || dt <= 0.0 {
        return GeodeSgsReport {
            ke_before,
            ke_after: ke_before,
            momentum_drift: 0.0,
            max_shear_dt: 0.0,
            bkm_triggered: false,
        };
    }

    let u_norms: Vec<f32> = u_bricks.iter().map(|u| dot3(*u, *u).sqrt()).collect();
    let u_scale = robust_scale(&u_norms, 1e-6);
    let min_h = voxel_size.max(1e-5);
    let mut h1 = vec![0.0f32; sgs.hidden];
    let mut raw_out = [0.0f32; 1];
    let mut c_raw = Vec::with_capacity(edges.len());
    let mut deg_c = vec![0.0f32; n];
    let mut max_shear_dt = 0.0f32;

    for &(src, dst, dir, rest_len) in edges {
        let (u, v) = (src as usize, dst as usize);
        if u >= n || v >= n || u == v {
            c_raw.push(0.0);
            continue;
        }
        let du = [
            u_bricks[v][0] - u_bricks[u][0],
            u_bricks[v][1] - u_bricks[u][1],
            u_bricks[v][2] - u_bricks[u][2],
        ];
        let du_norm = (dot3(du, du) + 1e-12).sqrt();
        let h_e = rest_len.max(min_h);
        let shear_dt = (du_norm / h_e) * dt;
        max_shear_dt = max_shear_dt.max(shear_dt);
        let (du_hat, _) = safe_unit3(du, 1e-12);
        let div_align = dot3(du_hat, dir).abs().clamp(0.0, 1.0);
        let shear_align = (1.0 - div_align * div_align).max(0.0).sqrt();
        let log_du = ((du_norm + 1e-8 * u_scale) / u_scale).ln().clamp(-8.0, 8.0);
        let feats = [
            log_du,
            shear_dt.clamp(0.0, 1e3).ln_1p(),
            div_align,
            shear_align,
        ];
        dense_layer_silu(&feats, &sgs.w0, &sgs.b0, 4, sgs.hidden, true, &mut h1);
        dense_layer_silu(&h1, &sgs.w1, &sgs.b1, sgs.hidden, 1, false, &mut raw_out);
        let c = softplus_f32(raw_out[0]) * shear_dt.clamp(0.0, 10.0);
        c_raw.push(c);
        deg_c[u] += c;
        deg_c[v] += c;
    }

    let mut delta = vec![[0.0f32; 3]; n];
    for (idx, &(src, dst, _, _)) in edges.iter().enumerate() {
        let (u, v) = (src as usize, dst as usize);
        if u >= n || v >= n || u == v {
            continue;
        }
        let c_safe = c_raw[idx] * (0.95 / deg_c[u].max(deg_c[v]).max(0.95));
        for a in 0..3 {
            let f = c_safe * (u_bricks[v][a] - u_bricks[u][a]);
            delta[u][a] += f;
            delta[v][a] -= f;
        }
    }

    let mut mom = [0.0f64; 3];
    let mut ke_after = 0.0f64;
    for i in 0..n {
        for a in 0..3 {
            mom[a] += f64::from(delta[i][a]);
            u_bricks[i][a] += delta[i][a];
            ke_after += f64::from(u_bricks[i][a]) * f64::from(u_bricks[i][a]);
        }
    }
    let momentum_drift = (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt() as f32;
    GeodeSgsReport {
        ke_before,
        ke_after: (0.5 * ke_after) as f32,
        momentum_drift,
        max_shear_dt,
        bkm_triggered: max_shear_dt > bkm_limit,
    }
}
