//! Track 7A Level-0 native 6-DOF SE(3) gauge bundle fusion and parallel-transport restriction maps.

use crate::generated::{
    GEODE_EDGE_COUPLING, GEODE_EDGE_TIMOSHENKO_6DOF, GEODE_FIBER_RIGID_6DOF,
    GEODE_FIBER_SCALAR_FIELD,
};
use crate::math::{
    is_axial_fiber, is_polar_fiber, neg_n_cross_skew, safe_unit3, set_neg_skew_into,
};
use crate::sheaf_graph::{InternalEdge, InternalGraph, SheafGaugeMap};

/// Build exact Level-0 6×6 $SE(3)$ parallel-transport restriction maps $(J_{\text{src}}, J_{\text{dst}})$.
pub(crate) fn build_level0_6dof_gauge_maps(
    edges: &[InternalEdge],
    node_pos: &[[f32; 3]],
    node_rad: &[f32],
    fiber_kind: &[u8],
) -> (Vec<f32>, Vec<f32>) {
    let ne = edges.len();
    let mut j_src = vec![0.0f32; ne * 36];
    let mut j_dst = vec![0.0f32; ne * 36];
    for (ei, e) in edges.iter().enumerate() {
        let (u, v) = (e.src as usize, e.dst as usize);
        let (ku, kv) = (fiber_kind[u], fiber_kind[v]);
        let (u6, v6) = (ku == GEODE_FIBER_RIGID_6DOF, kv == GEODE_FIBER_RIGID_6DOF);
        let (upol, vpol) = (is_polar_fiber(ku), is_polar_fiber(kv));
        let (uax, vax) = (is_axial_fiber(ku), is_axial_fiber(kv));
        let (usc, vsc) = (
            ku == GEODE_FIBER_SCALAR_FIELD,
            kv == GEODE_FIBER_SCALAR_FIELD,
        );
        let js = &mut j_src[ei * 36..(ei + 1) * 36];
        let jd = &mut j_dst[ei * 36..(ei + 1) * 36];
        let mid = e.edge_mid.unwrap_or([
            0.5 * (node_pos[u][0] + node_pos[v][0]),
            0.5 * (node_pos[u][1] + node_pos[v][1]),
            0.5 * (node_pos[u][2] + node_pos[v][2]),
        ]);
        let ru_safe = if node_rad[u] > 1e-8 { node_rad[u] } else { 1.0 };
        let rv_safe = if node_rad[v] > 1e-8 { node_rad[v] } else { 1.0 };
        let beta = (e.stiffness_rot.max(0.0) / e.stiffness.max(1e-12)).sqrt();

        if u6 && v6 {
            let ra = [
                (mid[0] - node_pos[u][0]) / ru_safe,
                (mid[1] - node_pos[u][1]) / ru_safe,
                (mid[2] - node_pos[u][2]) / ru_safe,
            ];
            let rb = [
                (mid[0] - node_pos[v][0]) / rv_safe,
                (mid[1] - node_pos[v][1]) / rv_safe,
                (mid[2] - node_pos[v][2]) / rv_safe,
            ];
            for a in 0..3 {
                js[a * 6 + a] = 1.0;
                jd[a * 6 + a] = 1.0;
            }
            set_neg_skew_into(js, 6, 0, 3, ra);
            set_neg_skew_into(jd, 6, 0, 3, rb);
            if beta > 1e-8 {
                let (bu, bv) = (beta / ru_safe, beta / rv_safe);
                for a in 3..6 {
                    js[a * 6 + a] = bu;
                    jd[a * 6 + a] = bv;
                }
            }
        } else if u6 && vpol {
            let ra = [
                (node_pos[v][0] - node_pos[u][0]) / ru_safe,
                (node_pos[v][1] - node_pos[u][1]) / ru_safe,
                (node_pos[v][2] - node_pos[u][2]) / ru_safe,
            ];
            for a in 0..3 {
                js[a * 6 + a] = 1.0;
                jd[a * 6 + a] = 1.0;
            }
            set_neg_skew_into(js, 6, 0, 3, ra);
        } else if upol && v6 {
            let rb = [
                (node_pos[u][0] - node_pos[v][0]) / rv_safe,
                (node_pos[u][1] - node_pos[v][1]) / rv_safe,
                (node_pos[u][2] - node_pos[v][2]) / rv_safe,
            ];
            for a in 0..3 {
                js[a * 6 + a] = 1.0;
                jd[a * 6 + a] = 1.0;
            }
            set_neg_skew_into(jd, 6, 0, 3, rb);
        } else if upol && vpol {
            for a in 0..3 {
                js[a * 6 + a] = 1.0;
                jd[a * 6 + a] = 1.0;
            }
        } else if uax && vax {
            for a in 3..6 {
                js[a * 6 + a] = 1.0;
                jd[a * 6 + a] = 1.0;
            }
        } else if usc && vsc {
            js[0] = 1.0;
            jd[0] = 1.0;
        } else if usc && (vpol || v6) {
            js[0] = 1.0;
            jd[0] = e.edge_dir[0];
            jd[1] = e.edge_dir[1];
            jd[2] = e.edge_dir[2];
            if v6 {
                let rv = [
                    (mid[0] - node_pos[v][0]) / rv_safe,
                    (mid[1] - node_pos[v][1]) / rv_safe,
                    (mid[2] - node_pos[v][2]) / rv_safe,
                ];
                let nc = neg_n_cross_skew(e.edge_dir, rv);
                jd[3] = nc[0];
                jd[4] = nc[1];
                jd[5] = nc[2];
            }
        } else if (upol || u6) && vsc {
            let neg_n = [-e.edge_dir[0], -e.edge_dir[1], -e.edge_dir[2]];
            js[0] = neg_n[0];
            js[1] = neg_n[1];
            js[2] = neg_n[2];
            jd[0] = 1.0;
            if u6 {
                let ru = [
                    (mid[0] - node_pos[u][0]) / ru_safe,
                    (mid[1] - node_pos[u][1]) / ru_safe,
                    (mid[2] - node_pos[u][2]) / ru_safe,
                ];
                let nc = neg_n_cross_skew(neg_n, ru);
                js[3] = nc[0];
                js[4] = nc[1];
                js[5] = nc[2];
            }
        }
    }
    (j_src, j_dst)
}

/// Track 7A: Fuse split `(RigidLinear, RigidAngular)` pairs into native Level-0 `Rigid6Dof` stalks
/// with exact Steiner congruence scaling $E = \operatorname{diag}(I_3, r_{\text{gyr}}^{-1} I_3)$.
pub(crate) fn fuse_rigid_pairs_to_6dof_gauge(
    graph: &InternalGraph,
    use_true_sheaf: bool,
) -> (InternalGraph, Option<SheafGaugeMap>) {
    let (Some(pairs), Some(dr6)) = (&graph.rigid_pairs, &graph.d_rigid6) else {
        return (graph.clone(), None);
    };
    if graph.dof_dim == 6 || pairs.is_empty() || dr6.len() != pairs.len() {
        return (graph.clone(), None);
    }
    let n_ext = graph.num_nodes;
    let mut is_paired_ang = vec![false; n_ext];
    let mut is_paired_lin = vec![false; n_ext];
    for &[li, ai] in pairs {
        let (l, a) = (li as usize, ai as usize);
        if l < n_ext && a < n_ext && l != a {
            is_paired_lin[l] = true;
            is_paired_ang[a] = true;
        }
    }
    let mut ext_to_gauge = vec![0u32; n_ext];
    let mut keep_ids = Vec::with_capacity(n_ext);
    for i in 0..n_ext {
        if !is_paired_ang[i] {
            ext_to_gauge[i] = keep_ids.len() as u32;
            keep_ids.push(i);
        }
    }
    for &[li, ai] in pairs {
        let (l, a) = (li as usize, ai as usize);
        if l < n_ext && a < n_ext {
            ext_to_gauge[a] = ext_to_gauge[l];
        }
    }
    let n_g = keep_ids.len();
    let ext_is_upper: Vec<bool> = graph
        .fiber_kind
        .iter()
        .map(|&k| is_axial_fiber(k))
        .collect();
    let mut fk_g: Vec<u8> = keep_ids.iter().map(|&i| graph.fiber_kind[i]).collect();
    for &[li, _] in pairs {
        if (li as usize) < n_ext {
            fk_g[ext_to_gauge[li as usize] as usize] = GEODE_FIBER_RIGID_6DOF;
        }
    }

    let mut lane_free = vec![[false; 6]; n_g];
    for i in 0..n_ext {
        let g = ext_to_gauge[i] as usize;
        let f = graph.free_mask[i];
        if ext_is_upper[i] {
            lane_free[g][3] = f;
            lane_free[g][4] = f;
            lane_free[g][5] = f;
        } else if fk_g[g] == GEODE_FIBER_SCALAR_FIELD {
            lane_free[g][0] = f;
        } else {
            lane_free[g][0] = f;
            lane_free[g][1] = f;
            lane_free[g][2] = f;
        }
    }
    let free_mask_g: Vec<bool> = lane_free.iter().map(|l| l.iter().any(|&v| v)).collect();

    let mut d_phys_g = vec![0.0f32; n_g * 36];
    for i in 0..n_ext {
        let g = ext_to_gauge[i] as usize;
        let src = &graph.d_phys[i * 9..(i + 1) * 9];
        let dst = &mut d_phys_g[g * 36..(g + 1) * 36];
        if !ext_is_upper[i] && !is_paired_lin[i] {
            for r in 0..3 {
                for c in 0..3 {
                    dst[r * 6 + c] = src[r * 3 + c];
                }
            }
        } else if ext_is_upper[i] && !is_paired_ang[i] {
            for r in 0..3 {
                for c in 0..3 {
                    dst[(r + 3) * 6 + (c + 3)] = src[r * 3 + c];
                }
            }
        }
    }
    for (&[li, _], blk6) in pairs.iter().zip(dr6) {
        if (li as usize) < n_ext {
            let g = ext_to_gauge[li as usize] as usize;
            d_phys_g[g * 36..(g + 1) * 36].copy_from_slice(blk6);
        }
    }

    let mut d_mass_g = graph.d_mass.as_ref().map(|dm| {
        let mut out = vec![0.0f32; n_g * 36];
        for i in 0..n_ext {
            let g = ext_to_gauge[i] as usize;
            let src = &dm[i * 9..(i + 1) * 9];
            let dst = &mut out[g * 36..(g + 1) * 36];
            let off = if ext_is_upper[i] { 3 } else { 0 };
            for r in 0..3 {
                for c in 0..3 {
                    dst[(r + off) * 6 + (c + off)] = src[r * 3 + c];
                }
            }
        }
        out
    });

    let mut stiff_g: Vec<f32> = keep_ids.iter().map(|&i| graph.stiff_ratio[i]).collect();
    for &[li, ai] in pairs {
        let (l, a) = (li as usize, ai as usize);
        if l < n_ext && a < n_ext {
            stiff_g[ext_to_gauge[l] as usize] = 0.5 * (graph.stiff_ratio[l] + graph.stiff_ratio[a]);
        }
    }
    let pos_g = graph
        .node_pos
        .as_ref()
        .map(|pos| keep_ids.iter().map(|&i| pos[i]).collect::<Vec<_>>());
    let zm_g = graph
        .nullspace_zero_mean
        .as_ref()
        .map(|zm| keep_ids.iter().map(|&i| zm[i]).collect::<Vec<_>>());

    let mut rad_g = vec![0.0f32; n_g];
    let mut ext_ang_scale = vec![1.0f32; n_ext];
    for &[li, ai] in pairs {
        let (l, a) = (li as usize, ai as usize);
        if l >= n_ext || a >= n_ext {
            continue;
        }
        let g = ext_to_gauge[l] as usize;
        let src_blk = d_mass_g.as_deref().unwrap_or(&d_phys_g)[g * 36..(g + 1) * 36].to_vec();
        let tr_lin = (src_blk[0] + src_blk[7] + src_blk[14]).max(1e-12);
        let tr_ang = (src_blk[21] + src_blk[28] + src_blk[35]).max(0.0);
        let r_gyr = (tr_ang / tr_lin).max(1e-10).sqrt().max(1e-6);
        rad_g[g] = r_gyr;
        ext_ang_scale[a] = r_gyr;
        let inv_r = 1.0 / r_gyr;
        let s = [1.0, 1.0, 1.0, inv_r, inv_r, inv_r];
        let dp = &mut d_phys_g[g * 36..(g + 1) * 36];
        for r in 0..6 {
            for c in 0..6 {
                dp[r * 6 + c] *= s[r] * s[c];
            }
        }
        if let Some(dm) = d_mass_g.as_mut() {
            let m = &mut dm[g * 36..(g + 1) * 36];
            for r in 0..6 {
                for c in 0..6 {
                    m[r * 6 + c] *= s[r] * s[c];
                }
            }
        }
    }

    let gauge_map = SheafGaugeMap {
        num_ext_nodes: n_ext,
        num_gauge_nodes: n_g,
        ext_to_gauge: ext_to_gauge.clone(),
        ext_is_upper: ext_is_upper.clone(),
        ext_fiber_kind: graph.fiber_kind.clone(),
        ext_free_mask: graph.free_mask.clone(),
        ext_ang_scale,
    };

    // Remap and coalesce inter-gauge edges
    let mut inter: Vec<((u32, u32), InternalEdge, bool)> = Vec::new();
    for &e in &graph.edges {
        let (su, sv) = (e.src as usize, e.dst as usize);
        let (gu, gv) = (ext_to_gauge[su], ext_to_gauge[sv]);
        if gu == gv {
            continue;
        }
        let both_ang = ext_is_upper[su] && ext_is_upper[sv];
        let (u, v, flip) = if gu < gv {
            (gu, gv, 1.0f32)
        } else {
            (gv, gu, -1.0f32)
        };
        let mut e2 = e;
        e2.edge_dir = [
            e.edge_dir[0] * flip,
            e.edge_dir[1] * flip,
            e.edge_dir[2] * flip,
        ];
        inter.push(((u, v), e2, both_ang));
    }
    inter.sort_by_key(|x| x.0);
    let mut edges_g = Vec::new();
    let mut idx = 0usize;
    while idx < inter.len() {
        let (u, v) = inter[idx].0;
        let (ru, rv) = (
            if rad_g[u as usize] > 1e-8 {
                rad_g[u as usize]
            } else {
                1.0
            },
            if rad_g[v as usize] > 1e-8 {
                rad_g[v as usize]
            } else {
                1.0
            },
        );
        let (mut k_pos, mut k_rot, mut w_tot) = (0.0f32, 0.0f32, 0.0f32);
        let (mut l_pos, mut l_all) = (0.0f32, 0.0f32);
        let (mut dir_pos, mut dir_all) = ([0.0f32; 3], [0.0f32; 3]);
        let (mut s_acc, mut iso_acc, mut aniso_acc) = (0.0f32, 0.0f32, 0.0f32);
        let (mut mid_acc, mut mid_w) = ([0.0f32; 3], 0.0f32);
        let mut ek = 0u8;
        while idx < inter.len() && inter[idx].0 == (u, v) {
            let (_, e, both_ang) = inter[idx];
            let k = e.stiffness.max(1e-12);
            let k_eff = if both_ang {
                (k / (ru * rv)).max(1e-12)
            } else {
                k
            };
            if both_ang {
                k_rot += k;
            } else {
                k_pos += k;
                k_rot += e.stiffness_rot;
                l_pos += k * e.rest_len;
                for a in 0..3 {
                    dir_pos[a] += k * e.edge_dir[a];
                }
            }
            w_tot += k_eff;
            l_all += k_eff * e.rest_len;
            for a in 0..3 {
                dir_all[a] += k_eff * e.edge_dir[a];
            }
            s_acc += k_eff * e.strain;
            iso_acc += k_eff * e.iso_ratio;
            aniso_acc += k_eff * e.edge_aniso;
            if let Some(m) = e.edge_mid {
                for a in 0..3 {
                    mid_acc[a] += k_eff * m[a];
                }
                mid_w += k_eff;
            }
            ek = ek.max(e.edge_kind);
            idx += 1;
        }
        let has_pos = k_pos > 1e-12;
        let ge_k = if has_pos {
            k_pos
        } else {
            (k_rot / (ru * rv)).max(1e-12)
        };
        let w_safe = w_tot.max(1e-12);
        let ge_l = if has_pos {
            l_pos / k_pos
        } else {
            l_all / w_safe
        };
        let (ge_dir, _) = safe_unit3(if has_pos { dir_pos } else { dir_all }, 1e-8);
        if fk_g[u as usize] == GEODE_FIBER_RIGID_6DOF
            && fk_g[v as usize] == GEODE_FIBER_RIGID_6DOF
            && k_rot > 1e-12
            && ek == GEODE_EDGE_COUPLING
        {
            ek = GEODE_EDGE_TIMOSHENKO_6DOF;
        }
        let edge_mid = if mid_w > 1e-12 {
            Some([mid_acc[0] / mid_w, mid_acc[1] / mid_w, mid_acc[2] / mid_w])
        } else {
            pos_g.as_ref().map(|p| {
                [
                    0.5 * (p[u as usize][0] + p[v as usize][0]),
                    0.5 * (p[u as usize][1] + p[v as usize][1]),
                    0.5 * (p[u as usize][2] + p[v as usize][2]),
                ]
            })
        };
        edges_g.push(InternalEdge {
            src: u,
            dst: v,
            stiffness: ge_k,
            stiffness_rot: k_rot,
            rest_len: ge_l,
            edge_dir: ge_dir,
            strain: s_acc / w_safe,
            edge_kind: ek,
            iso_ratio: iso_acc / w_safe,
            edge_aniso: aniso_acc / w_safe,
            edge_mid,
        });
    }

    let (j_src, j_dst) = if use_true_sheaf
        && let Some(pos) = pos_g.as_deref()
        && !edges_g.is_empty()
    {
        let (js, jd) = build_level0_6dof_gauge_maps(&edges_g, pos, &rad_g, &fk_g);
        (Some(js), Some(jd))
    } else {
        (None, None)
    };

    let fused = InternalGraph {
        num_nodes: n_g,
        dof_dim: 6,
        fiber_kind: fk_g,
        free_mask: free_mask_g,
        lane_free_mask: Some(lane_free),
        d_phys: d_phys_g,
        d_mass: d_mass_g,
        stiff_ratio: stiff_g,
        edges: edges_g,
        j_src,
        j_dst,
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: pos_g,
        node_radius: Some(rad_g),
        nullspace_zero_mean: zm_g,
        external_6dof: false,
    };
    (fused, Some(gauge_map))
}
