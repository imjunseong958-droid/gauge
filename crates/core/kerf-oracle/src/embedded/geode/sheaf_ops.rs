//! Parity-graded $O(3)$-invariant feature extraction, True Cellular Sheaf edge normalization,
//! CPU MLP weight evaluation, and Track 6 GENERIC conservative-flux SGS kernel for GEODE 2.0.

use super::sheaf::{
    dot3, dot6, mat_d_mul_vec6_f32, mat_d_t_mul_vec6_f32, safe_unit3, safe_unit6, GeodeAmgLevel,
    GeodeSheafEdge,
};
use super::sheaf_6dof::sym_max_eigenvalue_d;
use super::spec::{
    dense_layer_silu, sigmoid_f32, GeodeHyper, GeodeSgsWeights, GEODE_EDGE_FSI_COUPLE,
    GEODE_EDGE_SCALARS_V1, GEODE_EDGE_SCALAR_FLUX, GEODE_FIBER_SCALAR_FIELD, GEODE_NODE_SCALARS_V1,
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
/// $\tilde{k}_e = k_e / \max(\rho_u, \rho_v)$ using exact 3×3 or 6×6 Jacobi eigenvalues.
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
    let d = level.dof_dim;
    let dd = d * d;
    let mut k_deg = vec![0.0f32; n * dd];
    if let (Some(j_src), Some(j_dst)) = (level.j_src.as_deref(), level.j_dst.as_deref()) {
        for (idx, e) in level.edges.iter().enumerate() {
            let w = e.stiffness.max(1e-12);
            let (u, v) = (e.src as usize, e.dst as usize);
            let js = &j_src[idx * dd..(idx + 1) * dd];
            let jd = &j_dst[idx * dd..(idx + 1) * dd];
            for (node, jm) in [(u, js), (v, jd)] {
                let dst = &mut k_deg[node * dd..(node + 1) * dd];
                for r in 0..d {
                    for c in 0..d {
                        let mut acc = 0.0f32;
                        for k in 0..d {
                            acc += jm[k * d + r] * jm[k * d + c];
                        }
                        dst[r * d + c] += w * acc;
                    }
                }
            }
        }
    } else {
        for e in &level.edges {
            let w = e.stiffness.max(1e-12);
            let (u, v) = (e.src as usize, e.dst as usize);
            if e.edge_kind == GEODE_EDGE_FSI_COUPLE {
                let ne = e.edge_dir;
                let src_sc = level.fiber_kind[u] == GEODE_FIBER_SCALAR_FIELD;
                let (sc, pol) = if src_sc { (u, v) } else { (v, u) };
                k_deg[sc * dd] += w;
                for r in 0..3 {
                    for c in 0..3 {
                        k_deg[pol * dd + r * d + c] += w * ne[r] * ne[c];
                    }
                }
            } else if e.edge_kind == GEODE_EDGE_SCALAR_FLUX {
                k_deg[u * dd] += w;
                k_deg[v * dd] += w;
            } else {
                for node in [u, v] {
                    for a in 0..d {
                        k_deg[node * dd + a * d + a] += w;
                    }
                }
            }
        }
    }
    let mut rho = vec![0.0f32; n];
    let mut tmp = [0.0f32; 36];
    let mut b_blk = [0.0f32; 36];
    for i in 0..n {
        if !level.free_mask[i] {
            continue;
        }
        let di = level.block(&level.d_inv_sqrt, i);
        let ki = &k_deg[i * dd..(i + 1) * dd];
        for r in 0..d {
            for c in 0..d {
                let mut acc = 0.0f32;
                for k in 0..d {
                    acc += ki[r * d + k] * di[k * d + c];
                }
                tmp[r * d + c] = acc;
            }
        }
        for r in 0..d {
            for c in 0..d {
                let mut acc = 0.0f32;
                for k in 0..d {
                    acc += di[r * d + k] * tmp[k * d + c];
                }
                b_blk[r * d + c] = acc;
            }
        }
        rho[i] = sym_max_eigenvalue_d(&b_blk[..dd], d);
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
    v: &[[f32; 6]],
    level: &GeodeAmgLevel,
    edge_k_norm: &[f32],
    inv_sqrt_deg: &[f32],
    use_aniso: bool,
    use_true_sheaf: bool,
) -> (Vec<[f32; 6]>, Vec<[f32; 6]>) {
    let n = v.len();
    let d = level.dof_dim;
    let dd = d * d;
    let mut out_par = vec![[0.0f32; 6]; n];
    let mut out_perp = vec![[0.0f32; 6]; n];
    if level.edges.is_empty() {
        return (out_par, out_perp);
    }
    let j_maps = level.j_src.as_deref().zip(level.j_dst.as_deref());
    for (idx, e) in level.edges.iter().enumerate() {
        let (i, j) = (e.src as usize, e.dst as usize);
        let (ui, uj) = if use_true_sheaf {
            (
                mat_d_mul_vec6_f32(level.block(&level.d_inv_sqrt, i), d, v[i]),
                mat_d_mul_vec6_f32(level.block(&level.d_inv_sqrt, j), d, v[j]),
            )
        } else {
            let (di, dj) = (inv_sqrt_deg[i], inv_sqrt_deg[j]);
            let mut a = [0.0f32; 6];
            let mut b = [0.0f32; 6];
            for k in 0..d {
                a[k] = v[i][k] * di;
                b[k] = v[j][k] * dj;
            }
            (a, b)
        };
        let w = if use_true_sheaf {
            edge_k_norm[idx]
        } else {
            e.stiffness.max(1e-12)
        };
        if let Some((j_src, j_dst)) = j_maps {
            let js = &j_src[idx * dd..(idx + 1) * dd];
            let jd = &j_dst[idx * dd..(idx + 1) * dd];
            let vi = mat_d_mul_vec6_f32(js, d, ui);
            let vj = mat_d_mul_vec6_f32(jd, d, uj);
            let mut diff = [0.0f32; 6];
            for k in 0..d {
                diff[k] = vj[k] - vi[k];
            }
            let is_spatial = e.edge_kind != GEODE_EDGE_SCALAR_FLUX
                && e.edge_kind != GEODE_EDGE_FSI_COUPLE
                && dot3(e.edge_dir, e.edge_dir) > 0.25;
            let (mut d_par, mut d_perp) = ([0.0f32; 6], [0.0f32; 6]);
            if use_aniso && is_spatial {
                let eh = e.edge_dir;
                let p = diff[0] * eh[0] + diff[1] * eh[1] + diff[2] * eh[2];
                for a in 0..3 {
                    let pa = p * eh[a];
                    d_par[a] = w * pa;
                    d_perp[a] = w * (diff[a] - pa);
                }
                if d == 6 {
                    for a in 3..6 {
                        d_perp[a] = w * diff[a];
                    }
                }
            } else {
                for k in 0..d {
                    d_par[k] = w * diff[k];
                }
            }
            let sp_i = mat_d_t_mul_vec6_f32(js, d, d_par);
            let sp_j = mat_d_t_mul_vec6_f32(jd, d, d_par);
            let st_i = mat_d_t_mul_vec6_f32(js, d, d_perp);
            let st_j = mat_d_t_mul_vec6_f32(jd, d, d_perp);
            for k in 0..d {
                out_par[i][k] += sp_i[k];
                out_par[j][k] -= sp_j[k];
                out_perp[i][k] += st_i[k];
                out_perp[j][k] -= st_j[k];
            }
            continue;
        }
        if e.edge_kind == GEODE_EDGE_FSI_COUPLE {
            let src_sc = level.fiber_kind[i] == GEODE_FIBER_SCALAR_FIELD;
            let ne = if src_sc {
                e.edge_dir
            } else {
                [-e.edge_dir[0], -e.edge_dir[1], -e.edge_dir[2]]
            };
            let diff0 = if src_sc {
                dot3(ne, [uj[0], uj[1], uj[2]]) - ui[0]
            } else {
                uj[0] - dot3(ne, [ui[0], ui[1], ui[2]])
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
            let di = level.block(&level.d_inv_sqrt, i);
            out_par[i] = mat_d_mul_vec6_f32(di, d, out_par[i]);
            out_perp[i] = mat_d_mul_vec6_f32(di, d, out_perp[i]);
        } else {
            let inv_d = inv_sqrt_deg[i];
            for k in 0..d {
                out_par[i][k] *= inv_d;
                out_perp[i][k] *= inv_d;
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

/// Extract exact 11-scalar (v1) or 14-scalar (v2) parity-graded endpoint-symmetric edge features
/// for Level-0 3-DOF vectors (public entry point used by benchmarks and tests).
pub fn extract_geode_level_edge_features(
    level: &GeodeAmgLevel,
    g_tilde: &[[f32; 3]],
    s_rob: f32,
    lvl_frac: f32,
    edge_scalars: usize,
    use_true_sheaf: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let g6: Vec<[f32; 6]> = g_tilde
        .iter()
        .map(|g| [g[0], g[1], g[2], 0.0, 0.0, 0.0])
        .collect();
    extract_geode_level_edge_features_6(level, &g6, s_rob, lvl_frac, edge_scalars, use_true_sheaf)
}

pub(super) fn extract_geode_level_edge_features_6(
    level: &GeodeAmgLevel,
    g_tilde: &[[f32; 6]],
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
    let is_6dof = level.dof_dim == 6;
    let mut feats = vec![0.0f32; level.edges.len() * stride];
    let eps_s = 1e-12 * s_rob;
    let eps_u = (1e-10 * s_rob).max(1e-12);
    for (idx, e) in level.edges.iter().enumerate() {
        let (su, sv) = (e.src as usize, e.dst as usize);
        let gi = g_tilde[su];
        let gj = g_tilde[sv];
        let (gi_hat, gi_n) = safe_unit6(gi, eps_u);
        let (gj_hat, gj_n) = safe_unit6(gj, eps_u);
        let li = ((gi_n + eps_s) / s_rob).ln().clamp(-10.0, 10.0);
        let lj = ((gj_n + eps_s) / s_rob).ln().clamp(-10.0, 10.0);
        let raw_cos = dot6(gi_hat, gj_hat).clamp(-1.0, 1.0);
        let (pu, pv) = (
            fiber_parity(level.fiber_kind[su]),
            fiber_parity(level.fiber_kind[sv]),
        );
        let cos_g = if is_6dof {
            if (pu == 0 || pv == 0) && pu != pv {
                0.0
            } else {
                raw_cos
            }
        } else if !is_v2 || pu == pv {
            raw_cos
        } else if pu == 0 || pv == 0 {
            0.0
        } else {
            raw_cos.abs()
        };
        let align_axis = if e.edge_kind == GEODE_EDGE_SCALAR_FLUX {
            0.0
        } else if e.edge_kind == GEODE_EDGE_FSI_COUPLE {
            let g_pol = if pu == 0 {
                [gj[0], gj[1], gj[2]]
            } else {
                [gi[0], gi[1], gi[2]]
            };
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
            feats[base + 7] = e.iso_ratio.clamp(0.0, 1.0);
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
    pub g: &'a [[f32; 6]],
    pub s1: &'a [[f32; 6]],
    pub s2: &'a [[f32; 6]],
    pub y: &'a [[f32; 6]],
    pub r_trunc: &'a [[f32; 6]],
    pub trunc_ratio: &'a [f32],
    pub s_rob: f32,
}

pub(super) struct NodeInputBatch {
    pub packed: Vec<f32>,
    pub u_basis: Vec<[[f32; 6]; 4]>,
    pub has_trunc: Vec<f32>,
    pub g_hats: Vec<[f32; 6]>,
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
    g_nbr: (&[[f32; 6]], &[[f32; 6]]),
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
    let d = level.dof_dim;
    let sqrt_d = (d as f32).sqrt();
    let ns = if node_scalars <= GEODE_NODE_SCALARS_V1 {
        GEODE_NODE_SCALARS_V1
    } else {
        node_scalars
    };
    let in_dim = ns + mem_dim;
    let mut packed = vec![0.0f32; n * in_dim];
    let mut u_basis = vec![[[0.0f32; 6]; 4]; n];
    let mut has_trunc = vec![0.0f32; n];
    let mut g_hats = vec![[0.0f32; 6]; n];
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
            vecs.r_trunc[i][3] * ht,
            vecs.r_trunc[i][4] * ht,
            vecs.r_trunc[i][5] * ht,
        ];
        let tr_feat = vecs.trunc_ratio[i].clamp(0.0, 1.0) * ht;

        let (g_hat, g_n) = safe_unit6(vecs.g[i], eps_u);
        let (s1_hat, s1_n) = safe_unit6(vecs.s1[i], eps_u);
        let (_s2_hat, s2_n) = safe_unit6(vecs.s2[i], eps_u);
        let (y_hat, y_n) = safe_unit6(vecs.y[i], eps_u);
        let (rt_hat, rt_n) = safe_unit6(rt_in, eps_u);
        let (gp_hat, gp_n) = safe_unit6(g_nbr_par[i], eps_u);
        let (gt_hat, gt_n) = safe_unit6(g_nbr_perp[i], eps_u);

        g_hats[i] = g_hat;
        u_basis[i] = [s1_hat, y_hat, rt_hat, gp_hat];

        let g_denom = g_n + 1e-4 * s_rob;
        let s1_denom = s1_n + 1e-4 * s_rob;
        let sy = dot6(vecs.s1[i], vecs.y[i]);
        let ss = dot6(vecs.s1[i], vecs.s1[i]) + ss_eps;
        let rayleigh = (sy / ss).clamp(-1e4, 1e4).asinh();

        let dp = level.block(&level.d_phys, i);
        let mut d_tr = 0.0f32;
        for k in 0..d {
            d_tr += dp[k * d + k];
        }
        let d_trace = d_tr.max(1e-12);
        let d_frob = dp.iter().map(|&x| x * x).sum::<f32>().max(1e-24).sqrt();
        let aniso = ((d_frob / d_trace) * sqrt_d - 1.0).clamp(0.0, 2.5);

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
        packed[b + 7] = dot6(g_hat, s1_hat).clamp(-1.0, 1.0);
        packed[b + 8] = dot6(s1_hat, y_hat).clamp(-1.0, 1.0);
        packed[b + 9] = dot6(g_hat, y_hat).clamp(-1.0, 1.0);
        packed[b + 10] = dot6(g_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        packed[b + 11] = dot6(s1_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        packed[b + 12] = dot6(g_hat, gp_hat).clamp(-1.0, 1.0);
        packed[b + 13] = dot6(g_hat, gt_hat).clamp(-1.0, 1.0);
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
            packed[b + 23] = if d == 6 {
                let gi = vecs.g[i];
                let pol_n = (gi[0] * gi[0] + gi[1] * gi[1] + gi[2] * gi[2]).sqrt();
                let ax_n = (gi[3] * gi[3] + gi[4] * gi[4] + gi[5] * gi[5]).sqrt();
                (ax_n / (pol_n + ax_n + eps_s)).clamp(0.0, 1.0)
            } else {
                0.0
            };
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
