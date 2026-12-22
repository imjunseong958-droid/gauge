//! Track 8/12 anisotropy-aware Ruge–Stüben Notay Double-Pairwise Luby aggregation and
//! Galerkin Steiner edge-tensor coarsening (`geode/sheaf.py`).

use crate::generated::{GEODE_EDGE_CONTACT, GEODE_EDGE_FSI_COUPLE};
use crate::math::{dot3, is_axial_fiber, mat_d_mul_into, mat_d_mul_into_f64, safe_unit3};
use crate::sheaf_gauge::{build_coarse_3dof_fsi_maps, build_coarse_6dof_edge_maps};
use crate::sheaf_graph::{frob_inner, j_t_w_j, InternalEdge};
use crate::sheaf_ops::PAR_MIN;
use crate::sheaf_rg::AmgLevel;
use rayon::prelude::*;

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

fn j_t_w_j_f64(j: &[f64], w: &[f64], d: usize, out: &mut [f64]) {
    let mut wj = [0.0f64; 36];
    mat_d_mul_into_f64(w, j, d, &mut wj[..d * d]);
    for r in 0..d {
        for c in 0..d {
            let mut acc = 0.0f64;
            for k in 0..d {
                acc += j[k * d + r] * wj[k * d + c];
            }
            out[r * d + c] = acc;
        }
    }
}

fn scalar_edge_affinity(e: &InternalEdge, d_trace: &[f32]) -> f32 {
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

/// What two nodes are put together by, of those that both hold strongly to each other.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairedBy {
    /// The strongest tie, as the operator was trained.
    Strength,
    /// Chance. Where strength changes slowly along a mesh, every node's strongest tie is to the
    /// next one along, and almost none of them is chosen back.
    Chance,
}

/// Track 8/12 Notay Double-Pairwise Luby heavy-edge aggregation with Track 11 anisotropy-aware
/// endpoint affinity and Ruge–Stüben strong-connection threshold (`strong_theta = 0.05`).
pub(crate) fn notay_luby_aggregate(
    prev: &AmgLevel,
    d_trace: &[f32],
    use_aniso_tensor_sheaf: bool,
    use_true_sheaf: bool,
    max_cluster_size: usize,
    by: PairedBy,
) -> (Vec<u32>, usize) {
    let num_nodes = prev.num_nodes;
    let edges = &prev.edges;
    if edges.is_empty() || num_nodes <= 1 {
        return ((0..num_nodes as u32).collect(), num_nodes);
    }

    let d = prev.dof_dim;
    let dd = d * d;
    let use_tensor_aff = use_aniso_tensor_sheaf && prev.edge_w_tilde.len() == edges.len() * dd;
    let use_j = use_true_sheaf && prev.j_src.is_some() && prev.j_dst.is_some();
    let mut d_pinv = Vec::new();
    if use_tensor_aff {
        d_pinv.resize(num_nodes * dd, 0.0f32);
        let nodes = d_pinv.par_chunks_mut(dd).with_min_len(PAR_MIN);
        nodes.enumerate().for_each(|(v, out)| {
            let di = &prev.d_inv_sqrt[v * dd..(v + 1) * dd];
            mat_d_mul_into(di, di, d, out);
        });
    }

    let affinity = |(ei, e): (usize, &InternalEdge)| {
        let (mut ku, mut kv) = ([0.0f32; 36], [0.0f32; 36]);
        let (u, v) = (e.src as usize, e.dst as usize);
        if u == v
            || !prev.free_mask[u]
            || !prev.free_mask[v]
            || prev.fiber_kind[u] != prev.fiber_kind[v]
        {
            return 0.0;
        }
        let aff = if use_tensor_aff {
            let wt = &prev.edge_w_tilde[ei * dd..(ei + 1) * dd];
            if use_j {
                let js = &prev.j_src.as_deref().unwrap()[ei * dd..(ei + 1) * dd];
                let jd = &prev.j_dst.as_deref().unwrap()[ei * dd..(ei + 1) * dd];
                j_t_w_j(js, wt, d, &mut ku[..dd]);
                j_t_w_j(jd, wt, d, &mut kv[..dd]);
            } else {
                ku[..dd].copy_from_slice(wt);
                kv[..dd].copy_from_slice(wt);
            }
            let tr_u = frob_inner(&d_pinv[u * dd..(u + 1) * dd], &ku[..dd], dd).max(0.0);
            let tr_v = frob_inner(&d_pinv[v * dd..(v + 1) * dd], &kv[..dd], dd).max(0.0);
            // Trace harmony, 1 in one material: without it a material whose blocks match along
            // one axis is grouped across its boundary, where the trained operator is not.
            let (du, dv) = (d_trace[u].max(1e-30), d_trace[v].max(1e-30));
            let harmony = 2.0 * du.sqrt() * dv.sqrt() / (du + dv);
            (tr_u * tr_v).max(0.0).sqrt() * harmony
        } else {
            scalar_edge_affinity(e, d_trace)
        };
        if aff > 0.0 && aff.is_finite() {
            aff
        } else {
            0.0
        }
    };
    let each = edges.par_iter().with_min_len(PAR_MIN).enumerate();
    let raw_aff: Vec<f32> = each.map(affinity).collect();
    let mut m_aff = vec![0.0f32; num_nodes];
    for (&aff, e) in raw_aff.iter().zip(edges) {
        let (u, v) = (e.src as usize, e.dst as usize);
        if aff > 0.0 {
            m_aff[u] = m_aff[u].max(aff);
            m_aff[v] = m_aff[v].max(aff);
        }
    }

    let strong_theta = match by {
        PairedBy::Strength => 0.05,
        PairedBy::Chance => 0.25,
    };
    let mut valid: Vec<(usize, usize, f32)> = Vec::with_capacity(edges.len());
    let mut max_aff = 0.0f32;
    for (ei, e) in edges.iter().enumerate() {
        let aff = raw_aff[ei];
        if aff <= 0.0 {
            continue;
        }
        let (u, v) = (e.src as usize, e.dst as usize);
        let thr = strong_theta * m_aff[u].max(m_aff[v]);
        if aff >= thr {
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
            let bkt = match by {
                PairedBy::Strength => (aff * inv_max).round_ties_even().max(0.0) as u64,
                PairedBy::Chance => 0,
            };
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

    number_by_root(&root)
}

/// Every node's cluster and how many there are, from its root (itself where negative). Numbered
/// by root, not by first node: a singleton joined to a later root comes before it, and the next
/// level breaks its ties by these numbers.
fn number_by_root(root: &[i64]) -> (Vec<u32>, usize) {
    let root_of = |i: usize| usize::try_from(root[i]).unwrap_or(i);
    let mut is_root = vec![false; root.len()];
    for i in 0..root.len() {
        is_root[root_of(i)] = true;
    }
    let mut number = vec![0u32; root.len()];
    let mut n_coarse = 0u32;
    for (slot, _) in number.iter_mut().zip(&is_root).filter(|(_, kept)| **kept) {
        *slot = n_coarse;
        n_coarse += 1;
    }
    let f2c = (0..root.len()).map(|i| number[root_of(i)]).collect();
    (f2c, n_coarse as usize)
}

pub(crate) struct GalerkinCoarseEdges {
    pub edges: Vec<InternalEdge>,
    pub j_src: Option<Vec<f32>>,
    pub j_dst: Option<Vec<f32>>,
    pub precomputed_w_gal: Option<Vec<f32>>,
    pub k_deg_c_inter64: Vec<f64>,
    pub d_intra64: Option<Vec<f64>>,
}

pub(crate) struct CoarsenEdgeCtx<'a> {
    pub f2c: &'a [u32],
    pub n_c: usize,
    pub c_dof: usize,
    pub b_tr64: Option<&'a [f64]>,
    pub p_c: Option<&'a [[f32; 3]]>,
    pub l_c: Option<&'a [f32]>,
    pub kind_c: &'a [u8],
    pub p_active_c: &'a [f32],
    pub free_mask_c: &'a [bool],
    pub use_true_sheaf: bool,
    pub use_aniso_tensor_sheaf: bool,
    pub use_galerkin_coarse: bool,
}

/// Coarsen inter-cluster edges and assemble Track 12 Galerkin Steiner edge tensors `W_gal_c`,
/// exact inter-cluster diagonal `K_deg_c_inter64`, and exact intra-cluster self-energy `D_intra`.
pub(crate) fn coarsen_edges_galerkin(
    prev: &AmgLevel,
    ctx: &CoarsenEdgeCtx<'_>,
) -> GalerkinCoarseEdges {
    let (
        f2c,
        n_c,
        c_dof,
        b_tr64,
        p_c,
        l_c,
        kind_c,
        p_active_c,
        free_mask_c,
        use_true_sheaf,
        use_aniso_tensor_sheaf,
        use_galerkin_coarse,
    ) = (
        ctx.f2c,
        ctx.n_c,
        ctx.c_dof,
        ctx.b_tr64,
        ctx.p_c,
        ctx.l_c,
        ctx.kind_c,
        ctx.p_active_c,
        ctx.free_mask_c,
        ctx.use_true_sheaf,
        ctx.use_aniso_tensor_sheaf,
        ctx.use_galerkin_coarse,
    );
    let c_dd = c_dof * c_dof;
    let d_f = prev.dof_dim;
    let dd_f = d_f * d_f;
    let mut k_deg_c_inter64 = vec![0.0f64; n_c * c_dd];

    let w_gal_src: Option<&[f32]> = if !prev.edge_w_hat.is_empty() {
        Some(&prev.edge_w_hat)
    } else if !prev.edge_w_tilde.is_empty() {
        Some(&prev.edge_w_tilde)
    } else {
        None
    };
    let prev_use_j_all = use_true_sheaf && prev.j_src.is_some() && prev.j_dst.is_some();

    // Collect inter-cluster fine edges and accumulate exact intra-cluster Galerkin self-energy
    // D_intra[c] = sum_{e=(u,v): c(u)=c(v)=c} (J_u B_u - J_v B_v)^T W_e (J_u B_u - J_v B_v).
    struct InterItem {
        u: u32,
        v: u32,
        ei: usize,
        dir: [f32; 3],
        mid64: Option<[f64; 3]>,
    }
    let pos_prev = prev.node_pos.as_deref();
    let mut inter: Vec<InterItem> = Vec::new();
    let mut mid_org = [0.0f64; 3];
    let mut mid_cnt = 0usize;
    let want_intra = use_galerkin_coarse && c_dof == 6 && b_tr64.is_some() && w_gal_src.is_some();
    let mut d_intra64 = if want_intra {
        vec![0.0f64; n_c * 36]
    } else {
        Vec::new()
    };
    let mut has_intra = false;
    let b_stride_in = d_f * 6;
    for (ei, e) in prev.edges.iter().enumerate() {
        let (cu, cv) = (f2c[e.src as usize], f2c[e.dst as usize]);
        if cu == cv {
            if want_intra && let (Some(b64), Some(ws)) = (b_tr64, w_gal_src) {
                let (uf, vf) = (e.src as usize, e.dst as usize);
                let bu = &b64[uf * b_stride_in..(uf + 1) * b_stride_in];
                let bv = &b64[vf * b_stride_in..(vf + 1) * b_stride_in];
                let mut g = [0.0f64; 36]; // d_f x 6
                if prev_use_j_all {
                    let js = &prev.j_src.as_deref().unwrap()[ei * dd_f..(ei + 1) * dd_f];
                    let jd = &prev.j_dst.as_deref().unwrap()[ei * dd_f..(ei + 1) * dd_f];
                    for r in 0..d_f {
                        for col in 0..6 {
                            let mut acc = 0.0f64;
                            for k in 0..d_f {
                                acc += f64::from(js[r * d_f + k]) * bu[k * 6 + col]
                                    - f64::from(jd[r * d_f + k]) * bv[k * 6 + col];
                            }
                            g[r * 6 + col] = acc;
                        }
                    }
                } else {
                    for k in 0..b_stride_in {
                        g[k] = bu[k] - bv[k];
                    }
                }
                let wf = &ws[ei * dd_f..(ei + 1) * dd_f];
                let mut wg = [0.0f64; 36]; // d_f x 6
                for r in 0..d_f {
                    for col in 0..6 {
                        let mut acc = 0.0f64;
                        for k in 0..d_f {
                            acc += f64::from(wf[r * d_f + k]) * g[k * 6 + col];
                        }
                        wg[r * 6 + col] = acc;
                    }
                }
                let dst = &mut d_intra64[cu as usize * 36..(cu as usize + 1) * 36];
                for r in 0..6 {
                    for col in 0..6 {
                        let mut acc = 0.0f64;
                        for k in 0..d_f {
                            acc += g[k * 6 + r] * wg[k * 6 + col];
                        }
                        dst[r * 6 + col] += acc;
                        if acc.abs() > 1e-18 {
                            has_intra = true;
                        }
                    }
                }
            }
            continue;
        }
        let (u, v, flip) = if cu < cv {
            (cu, cv, 1.0f32)
        } else {
            (cv, cu, -1.0f32)
        };
        let mid64 = e
            .edge_mid
            .map(|m| [f64::from(m[0]), f64::from(m[1]), f64::from(m[2])])
            .or_else(|| {
                pos_prev.map(|p| {
                    let (a, b) = (e.src as usize, e.dst as usize);
                    [
                        0.5 * (f64::from(p[a][0]) + f64::from(p[b][0])),
                        0.5 * (f64::from(p[a][1]) + f64::from(p[b][1])),
                        0.5 * (f64::from(p[a][2]) + f64::from(p[b][2])),
                    ]
                })
            });
        if let Some(m) = mid64 {
            for a in 0..3 {
                mid_org[a] += m[a];
            }
            mid_cnt += 1;
        }
        inter.push(InterItem {
            u,
            v,
            ei,
            dir: [
                e.edge_dir[0] * flip,
                e.edge_dir[1] * flip,
                e.edge_dir[2] * flip,
            ],
            mid64,
        });
    }
    let d_intra_out = has_intra.then_some(d_intra64);
    if inter.is_empty() {
        return GalerkinCoarseEdges {
            edges: Vec::new(),
            j_src: None,
            j_dst: None,
            precomputed_w_gal: None,
            k_deg_c_inter64,
            d_intra64: d_intra_out,
        };
    }
    if mid_cnt > 0 {
        let inv_m = 1.0 / (mid_cnt as f64);
        for v in &mut mid_org {
            *v *= inv_m;
        }
    }
    inter.par_sort_by_key(|x| (x.u, x.v));

    let mut edges = Vec::new();
    let mut ce_mid64_list: Vec<Option<[f64; 3]>> = Vec::new();
    let mut inter_to_ce = vec![0usize; inter.len()];
    let mut idx = 0usize;
    while idx < inter.len() {
        let (u, v) = (inter[idx].u, inter[idx].v);
        let ce_idx = edges.len();
        let (mut k_sum, mut kr_sum, mut l_acc, mut s_acc, mut iso_acc, mut aniso_acc) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut dir_acc, mut mid_rel, mut mid_w) = ([0.0f32; 3], [0.0f64; 3], 0.0f64);
        let mut ek = 0u8;
        while idx < inter.len() && inter[idx].u == u && inter[idx].v == v {
            inter_to_ce[idx] = ce_idx;
            let item = &inter[idx];
            let e = &prev.edges[item.ei];
            let k = e.stiffness.max(1e-12);
            k_sum += k;
            kr_sum += e.stiffness_rot;
            l_acc += k * e.rest_len;
            s_acc += k * e.strain;
            iso_acc += k * e.iso_ratio;
            aniso_acc += k * e.edge_aniso;
            for a in 0..3 {
                dir_acc[a] += k * item.dir[a];
            }
            if let Some(m) = item.mid64 {
                let wm = if let Some(ws) = w_gal_src {
                    let b = &ws[item.ei * dd_f..(item.ei + 1) * dd_f];
                    (f64::from(b[0]) + f64::from(b[d_f + 1]) + f64::from(b[2 * d_f + 2])).max(1e-30)
                } else {
                    f64::from(k).max(1e-30)
                };
                for a in 0..3 {
                    mid_rel[a] += wm * (m[a] - mid_org[a]);
                }
                mid_w += wm;
            }
            ek = ek.max(e.edge_kind);
            idx += 1;
        }
        let w = k_sum.max(1e-12);
        let fine_avg_l = l_acc / w;
        let ce_l = if let Some(pc) = p_c {
            let dp = [
                pc[v as usize][0] - pc[u as usize][0],
                pc[v as usize][1] - pc[u as usize][1],
                pc[v as usize][2] - pc[u as usize][2],
            ];
            let dist_c = dot3(dp, dp).sqrt();
            if dist_c > 1e-6 * fine_avg_l.max(1e-8)
                && ek != GEODE_EDGE_FSI_COUPLE
                && ek != GEODE_EDGE_CONTACT
            {
                dist_c
            } else {
                fine_avg_l
            }
        } else {
            fine_avg_l
        };
        let (dir, _) = safe_unit3(dir_acc, 1e-8);
        let ce_mid64 = (mid_w > 0.0).then(|| {
            let inv_w = 1.0 / mid_w.max(1e-30);
            [
                mid_rel[0] * inv_w + mid_org[0],
                mid_rel[1] * inv_w + mid_org[1],
                mid_rel[2] * inv_w + mid_org[2],
            ]
        });
        ce_mid64_list.push(ce_mid64);
        edges.push(InternalEdge {
            src: u,
            dst: v,
            stiffness: k_sum,
            stiffness_rot: kr_sum,
            rest_len: ce_l,
            edge_dir: dir,
            strain: s_acc / w,
            edge_kind: ek,
            iso_ratio: iso_acc / w,
            edge_aniso: aniso_acc / w,
            rot_aniso: [1.0, 1.0],
            edge_mid: ce_mid64.map(|m| [m[0] as f32, m[1] as f32, m[2] as f32]),
        });
    }

    let (j_src, j_dst) = if c_dof == 6
        && use_true_sheaf
        && let (Some(pc), Some(lc)) = (p_c, l_c)
    {
        let (js, jd) = build_coarse_6dof_edge_maps(&edges, pc, lc, kind_c, p_active_c, free_mask_c);
        (Some(js), Some(jd))
    } else if c_dof == 3 && use_true_sheaf {
        match build_coarse_3dof_fsi_maps(&edges, kind_c) {
            Some((js, jd)) => (Some(js), Some(jd)),
            None => (None, None),
        }
    } else {
        (None, None)
    };

    let prev_use_j = prev_use_j_all;
    let mut precomputed_w_gal = None;
    if use_galerkin_coarse && let Some(ws) = w_gal_src {
        if use_aniso_tensor_sheaf {
            let n_ce = edges.len();
            let mut w_gal_c64 = vec![0.0f64; n_ce * c_dd];
            let rot_scale_of_3x3 = |blk6: &[f32]| -> f64 {
                let mut tr = 0.0f64;
                let mut f2 = 0.0f64;
                for r in 0..3 {
                    tr += f64::from(blk6[(r + 3) * 6 + (r + 3)]);
                    for c in 0..3 {
                        let v = f64::from(blk6[(r + 3) * 6 + (c + 3)]);
                        f2 += v * v;
                    }
                }
                if tr > 1e-12 {
                    f2 / tr
                } else {
                    0.0
                }
            };
            let (mut s_uc_ce, mut s_vc_ce) = (vec![0.0f64; n_ce], vec![0.0f64; n_ce]);
            if c_dof == 6
                && let (Some(js_c), Some(jd_c)) = (j_src.as_deref(), j_dst.as_deref())
            {
                for ce in 0..n_ce {
                    s_uc_ce[ce] = rot_scale_of_3x3(&js_c[ce * 36..(ce + 1) * 36]);
                    s_vc_ce[ce] = rot_scale_of_3x3(&jd_c[ce * 36..(ce + 1) * 36]);
                }
            }

            for (pos_i, item) in inter.iter().enumerate() {
                let ce = inter_to_ce[pos_i];
                let w_f = &ws[item.ei * dd_f..(item.ei + 1) * dd_f];
                let dst = &mut w_gal_c64[ce * c_dd..(ce + 1) * c_dd];
                if c_dof == 3 {
                    for k in 0..9 {
                        dst[k] += f64::from(w_f[k]);
                    }
                    continue;
                }
                let e_f = &prev.edges[item.ei];
                let (uf, vf) = (e_f.src as usize, e_f.dst as usize);
                let both_ax =
                    is_axial_fiber(prev.fiber_kind[uf]) && is_axial_fiber(prev.fiber_kind[vf]);
                if both_ax {
                    for r in 0..3 {
                        for c in 0..3 {
                            let val = if d_f == 3 {
                                f64::from(w_f[r * 3 + c])
                            } else {
                                f64::from(w_f[(r + 3) * 6 + (c + 3)])
                            };
                            dst[(r + 3) * 6 + (c + 3)] += val;
                        }
                    }
                    continue;
                }
                for r in 0..3 {
                    for c in 0..3 {
                        dst[r * 6 + c] += f64::from(w_f[r * d_f + c]);
                    }
                }
                let (s_uc, s_vc) = (s_uc_ce[ce], s_vc_ce[ce]);
                if s_uc > 1e-8 && s_vc > 1e-8 {
                    if d_f == 6
                        && let Some(b64) = b_tr64
                    {
                        let (ju_sc, jv_sc) = if prev_use_j {
                            let pjs =
                                &prev.j_src.as_deref().unwrap()[item.ei * 36..(item.ei + 1) * 36];
                            let pjd =
                                &prev.j_dst.as_deref().unwrap()[item.ei * 36..(item.ei + 1) * 36];
                            (rot_scale_of_3x3(pjs), rot_scale_of_3x3(pjd))
                        } else {
                            (1.0, 1.0)
                        };
                        let s_uf = (ju_sc * b64[uf * 36 + 3 * 6 + 3]).abs();
                        let s_vf = (jv_sc * b64[vf * 36 + 3 * 6 + 3]).abs();
                        let rot_sc =
                            (0.5 * ((s_uf / s_uc).powi(2) + (s_vf / s_vc).powi(2))).clamp(0.0, 4.0);
                        for r in 0..3 {
                            for c in 0..3 {
                                dst[(r + 3) * 6 + (c + 3)] +=
                                    rot_sc * f64::from(w_f[(r + 3) * 6 + (c + 3)]);
                            }
                        }
                    }
                    if let (Some(lc), Some(m_f), Some(m_c)) = (l_c, item.mid64, ce_mid64_list[ce]) {
                        let l_eff = (f64::from(lc[edges[ce].src as usize]) * s_uc).max(1e-12);
                        let dr = [
                            (m_f[0] - m_c[0]) / l_eff,
                            (m_f[1] - m_c[1]) / l_eff,
                            (m_f[2] - m_c[2]) / l_eff,
                        ];
                        let s_dr = [0.0, -dr[2], dr[1], dr[2], 0.0, -dr[0], -dr[1], dr[0], 0.0];
                        let mut w_pol = [0.0f64; 9];
                        for r in 0..3 {
                            for c in 0..3 {
                                w_pol[r * 3 + c] = f64::from(w_f[r * d_f + c]);
                            }
                        }
                        let mut w_st = [0.0f64; 9];
                        j_t_w_j_f64(&s_dr, &w_pol, 3, &mut w_st);
                        for r in 0..3 {
                            for c in 0..3 {
                                dst[(r + 3) * 6 + (c + 3)] += w_st[r * 3 + c];
                            }
                        }
                    }
                }
            }
            let mut w_gal_f32 = vec![0.0f32; n_ce * c_dd];
            let (mut ku_s, mut kv_s) = ([0.0f64; 36], [0.0f64; 36]);
            let (mut jsc64, mut jdc64) = ([0.0f64; 36], [0.0f64; 36]);
            for (ce, e) in edges.iter().enumerate() {
                let blk = &mut w_gal_c64[ce * c_dd..(ce + 1) * c_dd];
                for r in 0..c_dof {
                    for c in r..c_dof {
                        let sym = 0.5 * (blk[r * c_dof + c] + blk[c * c_dof + r]);
                        blk[r * c_dof + c] = sym;
                        blk[c * c_dof + r] = sym;
                    }
                }
                for k in 0..c_dd {
                    w_gal_f32[ce * c_dd + k] = blk[k] as f32;
                }
                if let (Some(js_c), Some(jd_c)) = (j_src.as_deref(), j_dst.as_deref()) {
                    for k in 0..c_dd {
                        jsc64[k] = f64::from(js_c[ce * c_dd + k]);
                        jdc64[k] = f64::from(jd_c[ce * c_dd + k]);
                    }
                    j_t_w_j_f64(&jsc64[..c_dd], blk, c_dof, &mut ku_s[..c_dd]);
                    j_t_w_j_f64(&jdc64[..c_dd], blk, c_dof, &mut kv_s[..c_dd]);
                } else {
                    ku_s[..c_dd].copy_from_slice(blk);
                    kv_s[..c_dd].copy_from_slice(blk);
                }
                let (su, sv) = (e.src as usize, e.dst as usize);
                for k in 0..c_dd {
                    k_deg_c_inter64[su * c_dd + k] += ku_s[k];
                    k_deg_c_inter64[sv * c_dd + k] += kv_s[k];
                }
            }
            precomputed_w_gal = Some(w_gal_f32);
        } else {
            // Non-anisotropic Galerkin ablation: accumulate B^T J^T W J B directly
            let (mut w64, mut kf, mut jf64) = ([0.0f64; 36], [0.0f64; 36], [0.0f64; 36]);
            let b_stride = d_f * c_dof;
            for item in &inter {
                let e_f = &prev.edges[item.ei];
                let (uf, vf) = (e_f.src as usize, e_f.dst as usize);
                for k in 0..dd_f {
                    w64[k] = f64::from(ws[item.ei * dd_f + k]);
                }
                for (node_f, j_opt) in [(uf, prev.j_src.as_deref()), (vf, prev.j_dst.as_deref())] {
                    let c_idx = f2c[node_f] as usize;
                    if prev_use_j && let Some(js) = j_opt {
                        for k in 0..dd_f {
                            jf64[k] = f64::from(js[item.ei * dd_f + k]);
                        }
                        j_t_w_j_f64(&jf64[..dd_f], &w64[..dd_f], d_f, &mut kf[..dd_f]);
                    } else {
                        kf[..dd_f].copy_from_slice(&w64[..dd_f]);
                    }
                    if let Some(b64) = b_tr64 {
                        let bi = &b64[node_f * b_stride..(node_f + 1) * b_stride];
                        let mut kb = [0.0f64; 36];
                        for r in 0..d_f {
                            for col in 0..c_dof {
                                let mut acc = 0.0f64;
                                for k in 0..d_f {
                                    acc += kf[r * d_f + k] * bi[k * c_dof + col];
                                }
                                kb[r * c_dof + col] = acc;
                            }
                        }
                        let dst = &mut k_deg_c_inter64[c_idx * c_dd..(c_idx + 1) * c_dd];
                        for r in 0..c_dof {
                            for col in 0..c_dof {
                                let mut acc = 0.0f64;
                                for k in 0..d_f {
                                    acc += bi[k * c_dof + r] * kb[k * c_dof + col];
                                }
                                dst[r * c_dof + col] += acc;
                            }
                        }
                    } else {
                        let dst = &mut k_deg_c_inter64[c_idx * c_dd..(c_idx + 1) * c_dd];
                        for k in 0..c_dd {
                            dst[k] += kf[k];
                        }
                    }
                }
            }
        }
    }

    GalerkinCoarseEdges {
        edges,
        j_src,
        j_dst,
        precomputed_w_gal,
        k_deg_c_inter64,
        d_intra64: d_intra_out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_are_numbered_by_their_root() {
        // Node 0 joined the cluster of node 2, and node 3 is alone.
        assert_eq!(number_by_root(&[2, 1, 2, -1, 1]), (vec![1, 0, 1, 2, 0], 3));
    }
}
