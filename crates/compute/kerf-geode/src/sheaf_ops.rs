//! Parity-graded $O(3)$-invariant Sheaf operators, 17-scalar edge features, 26-scalar node
//! features, Track 7B 4-channel EdgeMLP (`w_par`, `w_perp`, `w_rot`, `w_prol`), and Track 8
//! continuous RG gain MLP (`3 -> 8 -> 1`).

use crate::generated::{
    GeodeConfig, GEODE_EDGE_BENDING, GEODE_EDGE_CONTACT, GEODE_EDGE_COUPLING, GEODE_EDGE_ELASTIC,
    GEODE_EDGE_FSI_COUPLE, GEODE_EDGE_OUT_CHANNELS, GEODE_EDGE_SCALARS, GEODE_EDGE_SCALAR_FLUX,
    GEODE_EDGE_TIMOSHENKO_6DOF, GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_RIGID_6DOF,
    GEODE_FIBER_RIGID_ANGULAR, GEODE_FIBER_RIGID_LINEAR, GEODE_FIBER_SCALAR_FIELD,
    GEODE_NODE_SCALARS, GEODE_RG_GAIN_SCALARS,
};
use crate::math::{
    dot3, dot6, fiber_parity_group, mat_d_mul_into, mat_d_mul_vec6, mat_d_t_mul_vec6, safe_unit3,
    safe_unit6, sym_psd_spectral_radius_bound_d,
};
use crate::sheaf_rg::AmgLevel;
use crate::weights::{dense_layer_silu, sigmoid_f32, softplus_f32, GeodeWeights};
use rayon::prelude::*;

const PAR_MIN: usize = 512;

#[inline]
fn apply_j_vec(j_slab: Option<&[f32]>, ei: usize, d: usize, v: [f32; 6]) -> [f32; 6] {
    match j_slab {
        Some(j) => mat_d_mul_vec6(&j[ei * d * d..(ei + 1) * d * d], d, v),
        None => v,
    }
}

#[inline]
fn apply_jt_vec(j_slab: Option<&[f32]>, ei: usize, d: usize, v: [f32; 6]) -> [f32; 6] {
    match j_slab {
        Some(j) => mat_d_t_mul_vec6(&j[ei * d * d..(ei + 1) * d * d], d, v),
        None => v,
    }
}

/// Compute `(edge_k_norm, edge_norm_scale, inv_sqrt_deg)` with Schatten-64 spectral bound $\lambda \le 2$.
pub(crate) fn compute_sheaf_edge_normalization(
    level: &AmgLevel,
    use_true_sheaf: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = level.num_nodes;
    let d = level.dof_dim;
    let dd = d * d;
    if level.edges.is_empty() {
        return (Vec::new(), Vec::new(), vec![1.0; n]);
    }
    let mut deg_s = vec![0.0f32; n];
    for e in &level.edges {
        let w = e.stiffness.max(1e-12);
        deg_s[e.src as usize] += w;
        deg_s[e.dst as usize] += w;
    }
    let inv_sqrt_deg: Vec<f32> = deg_s
        .iter()
        .map(|&ds| if ds > 1e-12 { ds.sqrt().recip() } else { 1.0 })
        .collect();
    let edge_norm_scale: Vec<f32> = level
        .edges
        .iter()
        .map(|e| {
            e.stiffness.max(1e-12) * inv_sqrt_deg[e.src as usize] * inv_sqrt_deg[e.dst as usize]
        })
        .collect();

    if !use_true_sheaf {
        let w: Vec<f32> = level.edges.iter().map(|e| e.stiffness.max(1e-12)).collect();
        return (w, edge_norm_scale, inv_sqrt_deg);
    }

    let mut k_deg = vec![0.0f32; n * dd];
    for (ei, e) in level.edges.iter().enumerate() {
        let w = e.stiffness.max(1e-12);
        let add_jtj = |k_deg: &mut [f32], node: usize, j_slab: Option<&[f32]>| {
            let dst = &mut k_deg[node * dd..(node + 1) * dd];
            match j_slab {
                Some(js) => {
                    let j = &js[ei * dd..(ei + 1) * dd];
                    for r in 0..d {
                        for c in 0..d {
                            let mut acc = 0.0f32;
                            for k in 0..d {
                                acc += j[k * d + r] * j[k * d + c];
                            }
                            dst[r * d + c] += w * acc;
                        }
                    }
                }
                None => {
                    for a in 0..d {
                        dst[a * d + a] += w;
                    }
                }
            }
        };
        add_jtj(&mut k_deg, e.src as usize, level.j_src.as_deref());
        add_jtj(&mut k_deg, e.dst as usize, level.j_dst.as_deref());
    }

    let mut rho = vec![1e-12f32; n];
    let mut tmp = [0.0f32; 36];
    let mut b_v = [0.0f32; 36];
    for i in 0..n {
        let di = level.block(&level.d_inv_sqrt, i);
        let kd = &k_deg[i * dd..(i + 1) * dd];
        mat_d_mul_into(kd, di, d, &mut tmp[..dd]);
        mat_d_mul_into(di, &tmp[..dd], d, &mut b_v[..dd]);
        rho[i] = sym_psd_spectral_radius_bound_d(&b_v[..dd], d).max(1e-12);
    }
    let edge_k_norm: Vec<f32> = level
        .edges
        .iter()
        .map(|e| {
            let re = rho[e.src as usize].max(rho[e.dst as usize]).max(1e-12);
            e.stiffness.max(1e-12) / re
        })
        .collect();
    (edge_k_norm, edge_norm_scale, inv_sqrt_deg)
}

/// 1-hop normalized axial (`par`) and transverse (`perp`) neighbor vector summaries.
pub(crate) fn anisotropic_neighbor_summary(
    v: &[[f32; 6]],
    level: &AmgLevel,
    edge_k_norm: &[f32],
    inv_sqrt_deg: &[f32],
    use_aniso: bool,
    use_true_sheaf: bool,
) -> (Vec<[f32; 6]>, Vec<[f32; 6]>) {
    let n = level.num_nodes;
    let d = level.dof_dim;
    if level.edges.is_empty() {
        return (vec![[0.0; 6]; n], vec![[0.0; 6]; n]);
    }
    let u_in: Vec<[f32; 6]> = (0..n)
        .map(|i| {
            if use_true_sheaf {
                mat_d_mul_vec6(level.block(&level.d_inv_sqrt, i), d, v[i])
            } else {
                let s = inv_sqrt_deg[i];
                let mut o = [0.0f32; 6];
                for a in 0..d {
                    o[a] = v[i][a] * s;
                }
                o
            }
        })
        .collect();

    let mut raw_par = vec![[0.0f32; 6]; n];
    let mut raw_perp = vec![[0.0f32; 6]; n];
    for (ei, e) in level.edges.iter().enumerate() {
        let (su, sv) = (e.src as usize, e.dst as usize);
        let vi = apply_j_vec(level.j_src.as_deref(), ei, d, u_in[su]);
        let vj = apply_j_vec(level.j_dst.as_deref(), ei, d, u_in[sv]);
        let mut diff = [0.0f32; 6];
        for a in 0..d {
            diff[a] = vj[a] - vi[a];
        }
        let w = if use_true_sheaf {
            edge_k_norm[ei]
        } else {
            e.stiffness.max(1e-12)
        };
        let is_spatial = e.edge_kind != GEODE_EDGE_SCALAR_FLUX
            && e.edge_kind != GEODE_EDGE_FSI_COUPLE
            && dot3(e.edge_dir, e.edge_dir) > 0.25;
        let (mut dp, mut dt) = ([0.0f32; 6], [0.0f32; 6]);
        if use_aniso && is_spatial {
            let proj = dot3([diff[0], diff[1], diff[2]], e.edge_dir);
            for a in 0..3 {
                let p = proj * e.edge_dir[a];
                dp[a] = w * p;
                dt[a] = w * (diff[a] - p);
            }
            if d > 3 {
                for a in 3..d {
                    dt[a] = w * diff[a];
                }
            }
        } else {
            for a in 0..d {
                dp[a] = w * diff[a];
            }
        }
        let ps = apply_jt_vec(level.j_src.as_deref(), ei, d, dp);
        let pd = apply_jt_vec(level.j_dst.as_deref(), ei, d, dp);
        let ts = apply_jt_vec(level.j_src.as_deref(), ei, d, dt);
        let td = apply_jt_vec(level.j_dst.as_deref(), ei, d, dt);
        for a in 0..d {
            raw_par[su][a] += ps[a];
            raw_par[sv][a] -= pd[a];
            raw_perp[su][a] += ts[a];
            raw_perp[sv][a] -= td[a];
        }
    }

    let mut out_par = vec![[0.0f32; 6]; n];
    let mut out_perp = vec![[0.0f32; 6]; n];
    for i in 0..n {
        if use_true_sheaf {
            let di = level.block(&level.d_inv_sqrt, i);
            out_par[i] = mat_d_mul_vec6(di, d, raw_par[i]);
            out_perp[i] = mat_d_mul_vec6(di, d, raw_perp[i]);
        } else {
            let s = inv_sqrt_deg[i];
            for a in 0..d {
                out_par[i][a] = raw_par[i][a] * s;
                out_perp[i][a] = raw_perp[i][a] * s;
            }
        }
    }
    (out_par, out_perp)
}

/// Edge weights passed into [`apply_symmetric_sheaf_filter`].
pub(crate) struct SheafFilterWeights<'a> {
    pub w_par: &'a [f32],
    pub w_perp: &'a [f32],
    pub w_rot: &'a [f32],
    pub edge_k_norm: &'a [f32],
    pub inv_sqrt_deg: &'a [f32],
    pub use_aniso: bool,
    pub use_true_sheaf: bool,
}

/// Exact symmetric normalized Cellular Sheaf smoother $S_l = P_{\text{act}} - \hat{L}_F$ with
/// Track 7B independent `(w_par, w_perp, w_rot)` channels.
pub(crate) fn apply_symmetric_sheaf_filter(
    v: &[[f32; 6]],
    level: &AmgLevel,
    w: &SheafFilterWeights<'_>,
) -> Vec<[f32; 6]> {
    let n = level.num_nodes;
    let d = level.dof_dim;
    let v_free: Vec<[f32; 6]> = (0..n)
        .map(|i| {
            if !level.free_mask[i] {
                [0.0; 6]
            } else {
                mat_d_mul_vec6(level.block(&level.p_active, i), d, v[i])
            }
        })
        .collect();
    if level.edges.is_empty() {
        return v_free;
    }

    let u_in: Vec<[f32; 6]> = (0..n)
        .map(|i| {
            if w.use_true_sheaf {
                mat_d_mul_vec6(level.block(&level.d_inv_sqrt, i), d, v_free[i])
            } else {
                let s = w.inv_sqrt_deg[i];
                let mut o = [0.0f32; 6];
                for a in 0..d {
                    o[a] = v_free[i][a] * s;
                }
                o
            }
        })
        .collect();

    let mut lap_raw = vec![[0.0f32; 6]; n];
    for (ei, e) in level.edges.iter().enumerate() {
        let (su, sv) = (e.src as usize, e.dst as usize);
        let vi = apply_j_vec(level.j_src.as_deref(), ei, d, u_in[su]);
        let vj = apply_j_vec(level.j_dst.as_deref(), ei, d, u_in[sv]);
        let mut bv = [0.0f32; 6];
        for a in 0..d {
            bv[a] = vi[a] - vj[a];
        }
        let is_spatial = e.edge_kind != GEODE_EDGE_SCALAR_FLUX
            && e.edge_kind != GEODE_EDGE_FSI_COUPLE
            && dot3(e.edge_dir, e.edge_dir) > 0.25;
        let wp = w.w_par[ei];
        let wt = w.w_perp[ei];
        let wr = w.w_rot[ei];
        let mut mb = [0.0f32; 6];
        if w.use_aniso && is_spatial {
            let proj = dot3([bv[0], bv[1], bv[2]], e.edge_dir);
            for a in 0..3 {
                let bp = proj * e.edge_dir[a];
                mb[a] = wp * bp + wt * (bv[a] - bp);
            }
            if d > 3 {
                for a in 3..d {
                    mb[a] = wr * bv[a];
                }
            }
        } else {
            for a in 0..3.min(d) {
                mb[a] = wp * bv[a];
            }
            if d > 3 {
                for a in 3..d {
                    mb[a] = wr * bv[a];
                }
            }
        }
        let k_scale = if w.use_true_sheaf {
            w.edge_k_norm[ei]
        } else {
            e.stiffness.max(1e-12)
        };
        for x in mb.iter_mut().take(d) {
            *x *= k_scale;
        }
        let ls = apply_jt_vec(level.j_src.as_deref(), ei, d, mb);
        let ld = apply_jt_vec(level.j_dst.as_deref(), ei, d, mb);
        for a in 0..d {
            lap_raw[su][a] += ls[a];
            lap_raw[sv][a] -= ld[a];
        }
    }

    (0..n)
        .map(|i| {
            if !level.free_mask[i] {
                return [0.0; 6];
            }
            let lap = if w.use_true_sheaf {
                mat_d_mul_vec6(level.block(&level.d_inv_sqrt, i), d, lap_raw[i])
            } else {
                let s = w.inv_sqrt_deg[i];
                let mut o = [0.0f32; 6];
                for a in 0..d {
                    o[a] = lap_raw[i][a] * s;
                }
                o
            };
            let mut diff = [0.0f32; 6];
            for a in 0..d {
                diff[a] = v_free[i][a] - lap[a];
            }
            mat_d_mul_vec6(level.block(&level.p_active, i), d, diff)
        })
        .collect()
}

/// Apply node-local parity-graded rank-4 SPD metric on 3-DOF or 6-DOF stalks.
pub(crate) fn apply_local_spd(
    v: &[[f32; 6]],
    level: &AmgLevel,
    c0_pol: &[f32],
    c0_rot: &[f32],
    c_rank: &[[f32; 4]],
    u_basis: &[[[f32; 6]; 4]],
    rank_scale: f32,
) -> Vec<[f32; 6]> {
    let d = level.dof_dim;
    (0..level.num_nodes)
        .map(|i| {
            if !level.free_mask[i] {
                return [0.0; 6];
            }
            let vi = v[i];
            let mut out = [0.0f32; 6];
            for a in 0..3.min(d) {
                out[a] = c0_pol[i] * vi[a];
            }
            if d == 6 {
                for a in 3..6 {
                    out[a] = c0_rot[i] * vi[a];
                }
            }
            if rank_scale > 0.0 {
                for k in 0..4 {
                    let ck = rank_scale * c_rank[i][k];
                    if ck > 0.0 {
                        let uk = u_basis[i][k];
                        let dot = if d == 6 {
                            dot6(uk, vi)
                        } else {
                            uk[0] * vi[0] + uk[1] * vi[1] + uk[2] * vi[2]
                        };
                        let w = ck * dot;
                        for a in 0..d {
                            out[a] += w * uk[a];
                        }
                    }
                }
            }
            mat_d_mul_vec6(level.block(&level.p_active, i), d, out)
        })
        .collect()
}

/// Extract exact 17-scalar GEODE 3.0 parity-graded edge features (matching `geode/model.py:846`).
pub(crate) fn extract_edge_features_17(
    level: &AmgLevel,
    g_tilde: &[[f32; 6]],
    edge_norm_scale: &[f32],
    s_rob: f32,
    lvl_frac: f32,
) -> Vec<f32> {
    let ne = level.edges.len();
    let d = level.dof_dim;
    let eps_u = 1e-10 * s_rob;
    let eps_l = 1e-12 * s_rob;
    let mut feats = vec![0.0f32; ne * GEODE_EDGE_SCALARS];
    let fill = |ei: usize, dst: &mut [f32]| {
        let e = level.edges[ei];
        let (su, sv) = (e.src as usize, e.dst as usize);
        let (gi, gj) = (g_tilde[su], g_tilde[sv]);
        let (gi_hat, gi_n) = if d == 6 {
            safe_unit6(gi, eps_u)
        } else {
            let (u, n) = safe_unit3([gi[0], gi[1], gi[2]], eps_u);
            ([u[0], u[1], u[2], 0.0, 0.0, 0.0], n)
        };
        let (gj_hat, gj_n) = if d == 6 {
            safe_unit6(gj, eps_u)
        } else {
            let (u, n) = safe_unit3([gj[0], gj[1], gj[2]], eps_u);
            ([u[0], u[1], u[2], 0.0, 0.0, 0.0], n)
        };
        let li = ((gi_n + eps_l) / s_rob).ln().clamp(-10.0, 10.0);
        let lj = ((gj_n + eps_l) / s_rob).ln().clamp(-10.0, 10.0);

        let p_src = fiber_parity_group(level.fiber_kind[su]);
        let p_dst = fiber_parity_group(level.fiber_kind[sv]);
        let same_p = p_src == p_dst;
        let either_sc = p_src == 0 || p_dst == 0;
        let raw_cos = dot6(gi_hat, gj_hat).clamp(-1.0, 1.0);
        let cos_g = if d == 6 {
            if either_sc && !same_p {
                0.0
            } else {
                raw_cos
            }
        } else if same_p {
            raw_cos
        } else if either_sc {
            0.0
        } else {
            raw_cos.abs()
        };

        let ek = e.edge_kind;
        let is_sc_flux = ek == GEODE_EDGE_SCALAR_FLUX;
        let is_fsi = ek == GEODE_EDGE_FSI_COUPLE;
        let align_axis = if is_sc_flux {
            0.0
        } else if is_fsi {
            let g_pol = if p_src == 0 {
                [gj[0], gj[1], gj[2]]
            } else {
                [gi[0], gi[1], gi[2]]
            };
            let (gh, _) = safe_unit3(g_pol, eps_u);
            dot3(gh, e.edge_dir).abs().clamp(0.0, 1.0)
        } else {
            let dp = [gj[0] - gi[0], gj[1] - gi[1], gj[2] - gi[2]];
            let (dh, _) = safe_unit3(dp, eps_u);
            dot3(dh, e.edge_dir).abs().clamp(0.0, 1.0)
        };

        let rot_stiff_feat = if e.stiffness_rot > 0.0 {
            let rl = e.rest_len.max(1e-4);
            let ratio = (e.stiffness_rot / (e.stiffness.max(1e-12) * rl * rl)).clamp(0.0, 1e3);
            ratio.ln_1p() / 7.0
        } else {
            0.0
        };

        dst[0] = edge_norm_scale[ei].clamp(0.0, 2.0);
        dst[1] = e.strain.clamp(-5.0, 5.0);
        dst[2] = cos_g;
        dst[3] = align_axis;
        dst[4] = 0.5 * (li + lj);
        dst[5] = (li - lj).abs();
        dst[6] = lvl_frac;
        dst[7] = e.iso_ratio.clamp(0.0, 1.0);
        dst[8] = if ek == GEODE_EDGE_ELASTIC { 1.0 } else { 0.0 };
        dst[9] = if ek == GEODE_EDGE_BENDING { 1.0 } else { 0.0 };
        dst[10] = if ek == GEODE_EDGE_CONTACT { 1.0 } else { 0.0 };
        dst[11] = if ek == GEODE_EDGE_COUPLING { 1.0 } else { 0.0 };
        dst[12] = if is_sc_flux { 1.0 } else { 0.0 };
        dst[13] = if is_fsi { 1.0 } else { 0.0 };
        dst[14] = if ek == GEODE_EDGE_TIMOSHENKO_6DOF {
            1.0
        } else {
            0.0
        };
        dst[15] = rot_stiff_feat;
        dst[16] = e.edge_aniso.clamp(0.0, 1.0);
    };
    if ne >= PAR_MIN {
        feats
            .par_chunks_exact_mut(GEODE_EDGE_SCALARS)
            .enumerate()
            .for_each(|(ei, dst)| fill(ei, dst));
    } else {
        for (ei, dst) in feats
            .as_chunks_mut::<GEODE_EDGE_SCALARS>()
            .0
            .iter_mut()
            .enumerate()
        {
            fill(ei, dst);
        }
    }
    feats
}

/// Evaluate GEODE 3.0 4-channel EdgeMLP on CPU returning `(w_par, w_perp, w_rot, w_prol)`.
pub(crate) fn eval_edge_mlp_cpu(
    w: &GeodeWeights,
    edge_feats: &[f32],
    num_edges: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let he = w.cfg.hidden_edge;
    let gain = w.cfg.edge_gain_max;
    let pgain = w.cfg.prol_gain_max;
    let use_w_rot = w.cfg.use_anisotropic_rot_weight;
    let use_prol = w.cfg.use_smoothed_prolongation;
    let eval_one = |e: usize| -> [f32; 4] {
        let mut h1 = vec![0.0f32; he];
        let mut h2 = vec![0.0f32; he];
        let mut raw = [0.0f32; GEODE_EDGE_OUT_CHANNELS];
        let f_sl = &edge_feats[e * GEODE_EDGE_SCALARS..(e + 1) * GEODE_EDGE_SCALARS];
        dense_layer_silu(
            f_sl,
            &w.edge_w0,
            &w.edge_b0,
            GEODE_EDGE_SCALARS,
            he,
            true,
            &mut h1,
        );
        dense_layer_silu(&h1, &w.edge_w1, &w.edge_b1, he, he, true, &mut h2);
        dense_layer_silu(
            &h2,
            &w.edge_w2,
            &w.edge_b2,
            he,
            GEODE_EDGE_OUT_CHANNELS,
            false,
            &mut raw,
        );
        let wp = gain * sigmoid_f32(raw[0]);
        let wt = gain * sigmoid_f32(raw[1]);
        let wr = if use_w_rot {
            gain * sigmoid_f32(raw[2])
        } else {
            wt
        };
        let wpr = if use_prol && pgain > 0.0 {
            pgain * sigmoid_f32(raw[3])
        } else {
            0.0
        };
        [wp, wt, wr, wpr]
    };
    let all: Vec<[f32; 4]> = if num_edges >= PAR_MIN {
        (0..num_edges).into_par_iter().map(eval_one).collect()
    } else {
        (0..num_edges).map(eval_one).collect()
    };
    let (mut w_par, mut w_perp, mut w_rot, mut w_prol) = (
        Vec::with_capacity(num_edges),
        Vec::with_capacity(num_edges),
        Vec::with_capacity(num_edges),
        Vec::with_capacity(num_edges),
    );
    for r in all {
        w_par.push(r[0]);
        w_perp.push(r[1]);
        w_rot.push(r[2]);
        w_prol.push(r[3]);
    }
    (w_par, w_perp, w_rot, w_prol)
}

/// Per-level history vectors handed to [`extract_node_inputs_26`].
pub(crate) struct LevelNodeSignals<'a> {
    pub g_tilde: &'a [[f32; 6]],
    pub s1_tilde: &'a [[f32; 6]],
    pub s2_tilde: &'a [[f32; 6]],
    pub y_tilde: &'a [[f32; 6]],
    pub rt_tilde: &'a [[f32; 6]],
    pub tr_ratio: &'a [f32],
    pub g_nbr_par: &'a [[f32; 6]],
    pub g_nbr_perp: &'a [[f32; 6]],
    pub mem_prev: Option<&'a [f32]>,
    pub s_rob: f32,
    pub iteration: usize,
    pub lvl_frac: f32,
    pub n_level0: usize,
}

pub(crate) struct ExtractedNodeData {
    pub inputs: Vec<f32>,
    pub u_basis: Vec<[[f32; 6]; 4]>,
    pub has_trunc: Vec<f32>,
    pub g_hats: Vec<[f32; 6]>,
}

/// Extract exact 26-scalar (+ `mem_dim`) GEODE 3.0 node inputs, rank-4 unit basis, and truncation flags.
pub(crate) fn extract_node_inputs_26(
    level: &AmgLevel,
    cfg: &GeodeConfig,
    sig: &LevelNodeSignals<'_>,
) -> ExtractedNodeData {
    let n = level.num_nodes;
    let d = level.dof_dim;
    let dm = cfg.effective_mem_dim();
    let in_dim = GEODE_NODE_SCALARS + dm;
    let eps_s = 1e-12 * sig.s_rob;
    let eps_u = 1e-10 * sig.s_rob;
    let iter_decay = 1.0 / (1.0 + 0.5 * sig.iteration as f32);
    let rg_scale = ((sig.n_level0 as f32 / n.max(1) as f32).max(1.0)).ln() / 10.0;
    let sqrt_d = (d as f32).sqrt();

    let mut inputs = vec![0.0f32; n * in_dim];
    let mut u_basis = vec![[[0.0f32; 6]; 4]; n];
    let mut has_trunc = vec![0.0f32; n];
    let mut g_hats = vec![[0.0f32; 6]; n];

    let unit_d = |v: [f32; 6]| -> ([f32; 6], f32) {
        if d == 6 {
            safe_unit6(v, eps_u)
        } else {
            let (u, nm) = safe_unit3([v[0], v[1], v[2]], eps_u);
            ([u[0], u[1], u[2], 0.0, 0.0, 0.0], nm)
        }
    };

    for i in 0..n {
        let ht = if sig.tr_ratio[i] > 1e-4 { 1.0f32 } else { 0.0 };
        has_trunc[i] = ht;
        let rt_in = if cfg.use_r_trunc_feedback && ht > 0.0 {
            sig.rt_tilde[i]
        } else {
            [0.0; 6]
        };
        let tr_feat = if cfg.use_r_trunc_feedback && ht > 0.0 {
            sig.tr_ratio[i].clamp(0.0, 1.0)
        } else {
            0.0
        };

        let (g_hat, g_n) = unit_d(sig.g_tilde[i]);
        let (s1_hat, s1_n) = unit_d(sig.s1_tilde[i]);
        let (_, s2_n) = unit_d(sig.s2_tilde[i]);
        let (y_hat, y_n) = unit_d(sig.y_tilde[i]);
        let (rt_hat, rt_n) = unit_d(rt_in);
        let (gp_hat, gp_n) = unit_d(sig.g_nbr_par[i]);
        let (gt_hat, gt_n) = unit_d(sig.g_nbr_perp[i]);

        g_hats[i] = g_hat;
        u_basis[i] = [s1_hat, y_hat, rt_hat, gp_hat];

        let g_den = g_n + 1e-4 * sig.s_rob;
        let s1_den = s1_n + 1e-4 * sig.s_rob;
        let sy = dot6(sig.s1_tilde[i], sig.y_tilde[i]);
        let ss = dot6(sig.s1_tilde[i], sig.s1_tilde[i]) + (1e-5 * sig.s_rob).powi(2);
        let rayleigh = (sy / ss).clamp(-1e4, 1e4).asinh();

        let blk = level.block(&level.d_phys, i);
        let mut tr = 0.0f32;
        for k in 0..d {
            tr += blk[k * d + k];
        }
        let frob = blk.iter().map(|&x| x * x).sum::<f32>().max(1e-24).sqrt();
        let aniso = ((frob / tr.max(1e-12)) * sqrt_d - 1.0).clamp(0.0, 2.5);

        let fk = level.fiber_kind[i];
        let is_rl = if fk == GEODE_FIBER_RIGID_LINEAR {
            1.0
        } else {
            0.0
        };
        let is_ra = if fk == GEODE_FIBER_RIGID_ANGULAR {
            1.0
        } else {
            0.0
        };
        let is_rod = if fk == GEODE_FIBER_COSSERAT_ROD {
            1.0
        } else {
            0.0
        };
        let is_sc = if fk == GEODE_FIBER_SCALAR_FIELD {
            1.0
        } else {
            0.0
        };
        let is_r6 = if fk == GEODE_FIBER_RIGID_6DOF {
            1.0
        } else {
            0.0
        };
        let rot_ratio = if d == 6 {
            let g = sig.g_tilde[i];
            let pn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            let an = (g[3] * g[3] + g[4] * g[4] + g[5] * g[5]).sqrt();
            (an / (pn + an + eps_s)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let dst = &mut inputs[i * in_dim..(i + 1) * in_dim];
        dst[0] = ((g_n + eps_s) / sig.s_rob).ln().clamp(-10.0, 10.0);
        dst[1] = (s1_n / g_den).clamp(0.0, 1e4).ln_1p();
        dst[2] = (s2_n / g_den).clamp(0.0, 1e4).ln_1p();
        dst[3] = (y_n / g_den).clamp(0.0, 1e4).ln_1p();
        dst[4] = (rt_n / s1_den).clamp(0.0, 1e4).ln_1p() * ht;
        dst[5] = (gp_n / g_den).clamp(0.0, 1e4).ln_1p();
        dst[6] = (gt_n / g_den).clamp(0.0, 1e4).ln_1p();
        dst[7] = dot6(g_hat, s1_hat).clamp(-1.0, 1.0);
        dst[8] = dot6(s1_hat, y_hat).clamp(-1.0, 1.0);
        dst[9] = dot6(g_hat, y_hat).clamp(-1.0, 1.0);
        dst[10] = dot6(g_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        dst[11] = dot6(s1_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        dst[12] = dot6(g_hat, gp_hat).clamp(-1.0, 1.0);
        dst[13] = dot6(g_hat, gt_hat).clamp(-1.0, 1.0);
        dst[14] = rayleigh;
        dst[15] = level.stiff_ratio[i].clamp(0.0, 1.0);
        dst[16] = aniso;
        dst[17] = tr_feat;
        dst[18] = iter_decay;
        dst[19] = sig.lvl_frac;
        dst[20] = is_rl + 0.5 * is_rod;
        dst[21] = is_ra;
        dst[22] = is_sc;
        dst[23] = rot_ratio;
        dst[24] = is_r6;
        dst[25] = rg_scale;
        if dm > 0
            && let Some(mp) = sig.mem_prev
            && mp.len() == n * dm
        {
            dst[GEODE_NODE_SCALARS..in_dim].copy_from_slice(&mp[i * dm..(i + 1) * dm]);
        }
    }
    ExtractedNodeData {
        inputs,
        u_basis,
        has_trunc,
        g_hats,
    }
}

/// Evaluate NodeMLP + SPD head (7) + Momentum head (3) + scalar GRU memory (`dm`) on CPU.
/// Returns flat `[spd(7) || mom(3) || mem_new(dm)]` per node matching `geode_node_heads` in WGSL.
pub(crate) fn eval_node_heads_cpu(
    w: &GeodeWeights,
    node_inputs: &[f32],
    num_nodes: usize,
) -> Vec<f32> {
    let hn = w.cfg.hidden_node;
    let dm = w.cfg.effective_mem_dim();
    let in_dim = GEODE_NODE_SCALARS + dm;
    let out_stride = 10 + dm;
    let mut out = vec![0.0f32; num_nodes * out_stride];
    let eval_row = |v: usize, dst: &mut [f32]| {
        let mut h1 = vec![0.0f32; hn];
        let mut h2 = vec![0.0f32; hn];
        let x = &node_inputs[v * in_dim..(v + 1) * in_dim];
        dense_layer_silu(x, &w.node_w0, &w.node_b0, in_dim, hn, true, &mut h1);
        dense_layer_silu(&h1, &w.node_w1, &w.node_b1, hn, hn, true, &mut h2);
        dense_layer_silu(&h2, &w.spd_w, &w.spd_b, hn, 7, false, &mut dst[0..7]);
        if let (Some(mw), Some(mb)) = (&w.mom_w, &w.mom_b)
            && w.cfg.use_momentum_head
        {
            dense_layer_silu(&h2, mw, mb, hn, 3, false, &mut dst[7..10]);
        }
        if dm > 0
            && let (Some(gw), Some(gb), Some(cw), Some(cb)) =
                (&w.mem_gate_w, &w.mem_gate_b, &w.mem_cand_w, &w.mem_cand_b)
        {
            let h_prev = &x[GEODE_NODE_SCALARS..in_dim];
            let mut mh = Vec::with_capacity(hn + dm);
            mh.extend_from_slice(&h2);
            mh.extend_from_slice(h_prev);
            let mut zg = vec![0.0f32; dm];
            let mut hc = vec![0.0f32; dm];
            dense_layer_silu(&mh, gw, gb, hn + dm, dm, false, &mut zg);
            dense_layer_silu(&mh, cw, cb, hn + dm, dm, false, &mut hc);
            for m in 0..dm {
                let z = sigmoid_f32(zg[m]);
                dst[10 + m] = (1.0 - z) * h_prev[m] + z * hc[m].tanh();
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

/// Track 8 continuous scale-invariant RG coarse gain $\gamma_{l+1} > 0$.
pub(crate) fn compute_rg_coarse_gain(
    w: &GeodeWeights,
    lvl_idx: usize,
    lvl_frac: f32,
    n_fine: usize,
    n_coarse: usize,
    mean_stiff: f32,
) -> f32 {
    if !w.cfg.use_multigrid {
        return 0.0;
    }
    if let Some(rg) = &w.rg_gain {
        let ratio_log = ((n_fine as f32 / n_coarse.max(1) as f32).max(1.0)).ln() / 3.0;
        let inp = [lvl_frac, ratio_log, mean_stiff.clamp(0.0, 1.0)];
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
        return softplus_f32(out[0]);
    }
    if !w.coarse_gain_logits.is_empty() {
        let idx = lvl_idx.min(w.coarse_gain_logits.len() - 1);
        return softplus_f32(w.coarse_gain_logits[idx]);
    }
    0.0
}
