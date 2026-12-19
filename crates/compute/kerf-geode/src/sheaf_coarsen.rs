//! Track 8 Notay Double-Pairwise Luby aggregation and coarse 6-DOF / FSI edge restriction maps.

use crate::generated::{GEODE_FIBER_RIGID_6DOF, GEODE_FIBER_SCALAR_FIELD};
use crate::math::{
    is_axial_fiber, is_polar_fiber, mat3_eye, neg_n_cross_skew, safe_unit3, set_neg_skew_into,
};
use crate::sheaf_graph::InternalEdge;
use crate::sheaf_rg::AmgLevel;

fn hash_undirected_20bit(u: u32, v: u32) -> u64 {
    let (a, b) = if u < v {
        (u64::from(u), u64::from(v))
    } else {
        (u64::from(v), u64::from(u))
    };
    let mut x = (a
        .wrapping_mul(2_654_435_761)
        .wrapping_add(b.wrapping_mul(2_246_822_519)))
        ^ ((a + 1).wrapping_mul(3_266_489_917));
    x = (x ^ (x >> 15)).wrapping_mul(668_265_263);
    (x ^ (x >> 13)) & 0xF_FFFF
}

fn edge_affinity(e: &InternalEdge, d_trace: &[f32]) -> f32 {
    let k_par = e.stiffness.max(0.0);
    let k_perp = k_par * e.iso_ratio.clamp(0.0, 1.0);
    let k_rot_scaled = if e.stiffness_rot > 0.0 {
        let rl = e.rest_len.max(1e-3);
        e.stiffness_rot / (rl * rl)
    } else {
        0.0
    };
    let k_eff = (k_par * k_par + k_perp * k_perp + k_rot_scaled * k_rot_scaled + 1e-24).sqrt();
    let denom =
        (d_trace[e.src as usize].max(1e-12) * d_trace[e.dst as usize].max(1e-12)).sqrt() + 1e-12;
    k_eff / denom
}

/// Track 8 Notay Double-Pairwise Luby heavy-edge aggregation (matches `_parallel_heavy_edge_aggregate`).
pub(crate) fn notay_luby_aggregate(
    num_nodes: usize,
    edges: &[InternalEdge],
    d_trace: &[f32],
    fiber_kind: &[u8],
    free_mask: &[bool],
    max_cluster_size: usize,
) -> (Vec<u32>, usize) {
    if edges.is_empty() || num_nodes <= 1 {
        return ((0..num_nodes as u32).collect(), num_nodes);
    }
    let mut valid: Vec<(usize, usize, f32)> = Vec::with_capacity(edges.len());
    let mut max_aff = 0.0f32;
    for e in edges {
        let (u, v) = (e.src as usize, e.dst as usize);
        if u == v || !free_mask[u] || !free_mask[v] || fiber_kind[u] != fiber_kind[v] {
            continue;
        }
        let aff = edge_affinity(e, d_trace);
        if aff > 0.0 && aff.is_finite() {
            max_aff = max_aff.max(aff);
            valid.push((u, v, aff));
        }
    }
    if valid.is_empty() {
        return ((0..num_nodes as u32).collect(), num_nodes);
    }
    let inv_max = 1.0e4 / max_aff.max(1e-30);
    let scored: Vec<(usize, usize, u64, u64)> = valid
        .into_iter()
        .map(|(u, v, aff)| {
            let bkt = (aff * inv_max).round().max(0.0) as u64;
            let prio = (bkt << 20) | hash_undirected_20bit(u as u32, v as u32);
            (u, v, bkt, prio)
        })
        .collect();
    let stride = (num_nodes + 1) as u64;
    let mut root: Vec<i64> = vec![-1; num_nodes];

    let handshake = |items: &[(usize, usize, u64)], matched: &[bool]| -> Vec<Option<usize>> {
        let mut best_score = vec![-1i64; num_nodes];
        for &(u, v, prio) in items {
            if u == v || matched[u] || matched[v] {
                continue;
            }
            let su = (prio * stride + v as u64) as i64;
            let sv = (prio * stride + u as u64) as i64;
            if su > best_score[u] {
                best_score[u] = su;
            }
            if sv > best_score[v] {
                best_score[v] = sv;
            }
        }
        let mut partner = vec![None; num_nodes];
        for i in 0..num_nodes {
            if best_score[i] >= 0 {
                let j = (best_score[i] as u64 % stride) as usize;
                if j != i && best_score[j] >= 0 && (best_score[j] as u64 % stride) as usize == i {
                    partner[i] = Some(j);
                }
            }
        }
        partner
    };

    // Stage A: 3 handshaking rounds forming strongly-coupled pairs
    let stage_a_edges: Vec<(usize, usize, u64)> =
        scored.iter().map(|&(u, v, _, p)| (u, v, p)).collect();
    for _ in 0..3 {
        let matched: Vec<bool> = root.iter().map(|&r| r >= 0).collect();
        let partners = handshake(&stage_a_edges, &matched);
        let mut any = false;
        for (i, p) in partners.into_iter().enumerate() {
            if let Some(j) = p {
                root[i] = i.min(j) as i64;
                any = true;
            }
        }
        if !any {
            break;
        }
    }

    // Stage B: Notay double-pairwise merge of adjacent matched pairs
    if max_cluster_size >= 4 && root.iter().any(|&r| r >= 0) {
        let mut sizes = vec![0usize; num_nodes];
        for &r in &root {
            if r >= 0 {
                sizes[r as usize] += 1;
            }
        }
        let mut pair_edges = Vec::new();
        for &(u, v, bkt, _) in &scored {
            let (ru, rv) = (root[u], root[v]);
            if ru >= 0 && rv >= 0 && ru != rv {
                let (pu, pv) = (ru as usize, rv as usize);
                if sizes[pu] + sizes[pv] <= max_cluster_size {
                    let prio = (bkt << 20) | hash_undirected_20bit(pu as u32, pv as u32);
                    pair_edges.push((pu, pv, prio));
                }
            }
        }
        if !pair_edges.is_empty() {
            let none_matched = vec![false; num_nodes];
            let partners = handshake(&pair_edges, &none_matched);
            let mut super_root: Vec<usize> = (0..num_nodes).collect();
            for (i, p) in partners.into_iter().enumerate() {
                if let Some(j) = p {
                    super_root[i] = i.min(j);
                }
            }
            for r in &mut root {
                if *r >= 0 {
                    *r = super_root[*r as usize] as i64;
                }
            }
        }
    }

    // Stage C: Attach remaining singletons to strongest matched neighbor cluster with capacity
    if root.iter().any(|&r| r < 0) && root.iter().any(|&r| r >= 0) {
        let mut sizes = vec![0usize; num_nodes];
        for &r in &root {
            if r >= 0 {
                sizes[r as usize] += 1;
            }
        }
        let mut best_att = vec![-1i64; num_nodes];
        for &(u, v, _, prio) in &scored {
            if root[u] < 0 && root[v] >= 0 {
                let sc = (prio * stride + root[v] as u64) as i64;
                if sc > best_att[u] {
                    best_att[u] = sc;
                }
            } else if root[v] < 0 && root[u] >= 0 {
                let sc = (prio * stride + root[u] as u64) as i64;
                if sc > best_att[v] {
                    best_att[v] = sc;
                }
            }
        }
        let mut cands: Vec<(usize, usize)> = best_att
            .iter()
            .enumerate()
            .filter_map(|(node, &sc)| (sc >= 0).then_some(((sc as u64 % stride) as usize, node)))
            .collect();
        cands.sort_unstable();
        for (dst_root, node) in cands {
            if sizes[dst_root] < max_cluster_size {
                root[node] = dst_root as i64;
                sizes[dst_root] += 1;
            }
        }
    }

    let mut remap = vec![u32::MAX; num_nodes];
    let mut f2c = vec![0u32; num_nodes];
    let mut n_coarse = 0u32;
    for i in 0..num_nodes {
        let r = if root[i] >= 0 { root[i] as usize } else { i };
        if remap[r] == u32::MAX {
            remap[r] = n_coarse;
            n_coarse += 1;
        }
        f2c[i] = remap[r];
    }
    (f2c, n_coarse as usize)
}

pub(crate) fn build_coarse_6dof_edge_maps(
    edges: &[InternalEdge],
    p_c: &[[f32; 3]],
    l_c: &[f32],
    kind_c: &[u8],
) -> (Vec<f32>, Vec<f32>) {
    let ne = edges.len();
    let mut j_src = vec![0.0f32; ne * 36];
    let mut j_dst = vec![0.0f32; ne * 36];
    let rot_weight = 0.5f32;
    for (ei, e) in edges.iter().enumerate() {
        let (u, v) = (e.src as usize, e.dst as usize);
        let (ku, kv) = (kind_c[u], kind_c[v]);
        let upol = is_polar_fiber(ku) || ku == GEODE_FIBER_RIGID_6DOF;
        let vpol = is_polar_fiber(kv) || kv == GEODE_FIBER_RIGID_6DOF;
        let (uax, vax) = (is_axial_fiber(ku), is_axial_fiber(kv));
        let (usc, vsc) = (
            ku == GEODE_FIBER_SCALAR_FIELD,
            kv == GEODE_FIBER_SCALAR_FIELD,
        );
        let js = &mut j_src[ei * 36..(ei + 1) * 36];
        let jd = &mut j_dst[ei * 36..(ei + 1) * 36];
        let mid = e.edge_mid.unwrap_or([
            0.5 * (p_c[u][0] + p_c[v][0]),
            0.5 * (p_c[u][1] + p_c[v][1]),
            0.5 * (p_c[u][2] + p_c[v][2]),
        ]);
        if upol && vpol {
            for a in 0..3 {
                js[a * 6 + a] = 1.0;
                jd[a * 6 + a] = 1.0;
            }
            let (lu, lv) = (l_c[u], l_c[v]);
            if lu > 0.0 && lv > 0.0 {
                let l_bar = (lu * lv).sqrt();
                let ru = [
                    (mid[0] - p_c[u][0]) / lu,
                    (mid[1] - p_c[u][1]) / lu,
                    (mid[2] - p_c[u][2]) / lu,
                ];
                let rv = [
                    (mid[0] - p_c[v][0]) / lv,
                    (mid[1] - p_c[v][1]) / lv,
                    (mid[2] - p_c[v][2]) / lv,
                ];
                set_neg_skew_into(js, 6, 0, 3, ru);
                set_neg_skew_into(jd, 6, 0, 3, rv);
                let (su, sv) = (rot_weight * l_bar / lu, rot_weight * l_bar / lv);
                for a in 3..6 {
                    js[a * 6 + a] = su;
                    jd[a * 6 + a] = sv;
                }
            } else if lv > 0.0 {
                let rv = [
                    (p_c[u][0] - p_c[v][0]) / lv,
                    (p_c[u][1] - p_c[v][1]) / lv,
                    (p_c[u][2] - p_c[v][2]) / lv,
                ];
                set_neg_skew_into(jd, 6, 0, 3, rv);
            } else if lu > 0.0 {
                let ru = [
                    (p_c[v][0] - p_c[u][0]) / lu,
                    (p_c[v][1] - p_c[u][1]) / lu,
                    (p_c[v][2] - p_c[u][2]) / lu,
                ];
                set_neg_skew_into(js, 6, 0, 3, ru);
            }
        } else if uax && vax {
            for a in 3..6 {
                js[a * 6 + a] = 1.0;
                jd[a * 6 + a] = 1.0;
            }
        } else if usc && vsc {
            js[0] = 1.0;
            jd[0] = 1.0;
        } else if usc && vpol {
            js[0] = 1.0;
            jd[0] = e.edge_dir[0];
            jd[1] = e.edge_dir[1];
            jd[2] = e.edge_dir[2];
            if l_c[v] > 0.0 {
                let rv = [
                    (mid[0] - p_c[v][0]) / l_c[v],
                    (mid[1] - p_c[v][1]) / l_c[v],
                    (mid[2] - p_c[v][2]) / l_c[v],
                ];
                let nc = neg_n_cross_skew(e.edge_dir, rv);
                jd[3] = nc[0];
                jd[4] = nc[1];
                jd[5] = nc[2];
            }
        } else if upol && vsc {
            let neg_n = [-e.edge_dir[0], -e.edge_dir[1], -e.edge_dir[2]];
            js[0] = neg_n[0];
            js[1] = neg_n[1];
            js[2] = neg_n[2];
            jd[0] = 1.0;
            if l_c[u] > 0.0 {
                let ru = [
                    (mid[0] - p_c[u][0]) / l_c[u],
                    (mid[1] - p_c[u][1]) / l_c[u],
                    (mid[2] - p_c[u][2]) / l_c[u],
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

pub(crate) fn build_coarse_3dof_fsi_maps(
    edges: &[InternalEdge],
    kind_c: &[u8],
) -> Option<(Vec<f32>, Vec<f32>)> {
    let has_cross = edges.iter().any(|e| {
        (kind_c[e.src as usize] == GEODE_FIBER_SCALAR_FIELD)
            ^ (kind_c[e.dst as usize] == GEODE_FIBER_SCALAR_FIELD)
    });
    if !has_cross {
        return None;
    }
    let ne = edges.len();
    let mut j_src = vec![0.0f32; ne * 9];
    let mut j_dst = vec![0.0f32; ne * 9];
    for (ei, e) in edges.iter().enumerate() {
        let (su, sv) = (
            kind_c[e.src as usize] == GEODE_FIBER_SCALAR_FIELD,
            kind_c[e.dst as usize] == GEODE_FIBER_SCALAR_FIELD,
        );
        let js = &mut j_src[ei * 9..(ei + 1) * 9];
        let jd = &mut j_dst[ei * 9..(ei + 1) * 9];
        if su && sv {
            js[0] = 1.0;
            jd[0] = 1.0;
        } else if su && !sv {
            js[0] = 1.0;
            jd[0] = e.edge_dir[0];
            jd[1] = e.edge_dir[1];
            jd[2] = e.edge_dir[2];
        } else if !su && sv {
            js[0] = -e.edge_dir[0];
            js[1] = -e.edge_dir[1];
            js[2] = -e.edge_dir[2];
            jd[0] = 1.0;
        } else {
            js.copy_from_slice(&mat3_eye());
            jd.copy_from_slice(&mat3_eye());
        }
    }
    Some((j_src, j_dst))
}

pub(crate) fn coarsen_edges(
    prev: &AmgLevel,
    f2c: &[u32],
    pos_prev: Option<&[[f32; 3]]>,
) -> Vec<InternalEdge> {
    type InterClusterEdge = ((u32, u32), InternalEdge, Option<[f32; 3]>);
    let mut inter: Vec<InterClusterEdge> = Vec::new();
    for &e in &prev.edges {
        let (cu, cv) = (f2c[e.src as usize], f2c[e.dst as usize]);
        if cu == cv {
            continue;
        }
        let (u, v, flip) = if cu < cv {
            (cu, cv, 1.0f32)
        } else {
            (cv, cu, -1.0f32)
        };
        let mut e2 = e;
        e2.edge_dir = [
            e.edge_dir[0] * flip,
            e.edge_dir[1] * flip,
            e.edge_dir[2] * flip,
        ];
        let mid = e.edge_mid.or_else(|| {
            pos_prev.map(|p| {
                let (a, b) = (e.src as usize, e.dst as usize);
                [
                    0.5 * (p[a][0] + p[b][0]),
                    0.5 * (p[a][1] + p[b][1]),
                    0.5 * (p[a][2] + p[b][2]),
                ]
            })
        });
        inter.push(((u, v), e2, mid));
    }
    inter.sort_by_key(|x| x.0);
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < inter.len() {
        let (u, v) = inter[idx].0;
        let (mut k_sum, mut kr_sum, mut l_acc, mut s_acc, mut iso_acc, mut aniso_acc) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut dir_acc, mut mid_acc, mut mid_w) = ([0.0f32; 3], [0.0f32; 3], 0.0f32);
        let mut ek = 0u8;
        while idx < inter.len() && inter[idx].0 == (u, v) {
            let (_, e, mid) = inter[idx];
            let k = e.stiffness.max(1e-12);
            k_sum += k;
            kr_sum += e.stiffness_rot;
            l_acc += k * e.rest_len;
            s_acc += k * e.strain;
            iso_acc += k * e.iso_ratio;
            aniso_acc += k * e.edge_aniso;
            for a in 0..3 {
                dir_acc[a] += k * e.edge_dir[a];
            }
            if let Some(m) = mid {
                for a in 0..3 {
                    mid_acc[a] += k * m[a];
                }
                mid_w += k;
            }
            ek = ek.max(e.edge_kind);
            idx += 1;
        }
        let w = k_sum.max(1e-12);
        let (dir, _) = safe_unit3(dir_acc, 1e-8);
        out.push(InternalEdge {
            src: u,
            dst: v,
            stiffness: k_sum,
            stiffness_rot: kr_sum,
            rest_len: l_acc / w,
            edge_dir: dir,
            strain: s_acc / w,
            edge_kind: ek,
            iso_ratio: iso_acc / w,
            edge_aniso: aniso_acc / w,
            edge_mid: (mid_w > 1e-12).then_some([
                mid_acc[0] / mid_w,
                mid_acc[1] / mid_w,
                mid_acc[2] / mid_w,
            ]),
        });
    }
    out
}
