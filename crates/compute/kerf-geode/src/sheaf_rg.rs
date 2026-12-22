//! Track 8/11/12 Adaptive Wilsonian RG Galerkin SA-AMG Hierarchy over Graded Cellular Sheaves
//! (`geode/sheaf.py`).
//!
//! Features:
//! - Track 11 commuting spectral-gap `(M_tilde, Phi, Phi_sqrt, Phi_inv_safe, Q_inv_sqrt)` over
//!   combined nodal metric `D_mass + D_ext`, plus Anderson–Duffin anisotropic edge-tensor bounds.
//! - Track 8/12 anisotropy-aware Ruge–Stüben (`strong_theta = 0.05`) Notay Double-Pairwise Luby
//!   aggregation coarsening until free nodes reach `<= min_coarse_nodes`.
//! - Track 12 FP64 centroids & unweighted geometric RMS `L_c`, FP64 kinematic Gram `G_kin`,
//!   exact Steiner Galerkin coarse diagonal `D_c^gal` & `D_sum`, and collinear rank-5 line-projected
//!   coarse edge restriction maps `(J_src, J_dst)`.

use crate::generated::{GeodeConfig, GEODE_FIBER_RIGID_6DOF, GEODE_FIBER_SCALAR_FIELD};
use crate::math::{
    combine_nodal_metric, compute_mass_and_phi, is_axial_fiber, is_polar_fiber, mat_d_mul_into,
    mat_d_mul_into_f64, set_neg_skew_f64, stalk_active_proj, sym_pinv_sqrt_6x6, sym_pinv_sqrt_f64,
    sym_sqrt_and_inv_sqrt_3x3,
};
use crate::sheaf_coarsen::{
    coarsen_edges_galerkin, notay_luby_aggregate, CoarsenEdgeCtx, PairedBy,
};
use crate::sheaf_gauge::fuse_rigid_pairs_to_6dof_gauge;
use crate::sheaf_graph::{
    compute_anisotropic_sheaf_edge_tensors, level_needs_6dof_coarse, InternalEdge, InternalGraph,
    SheafGaugeMap,
};
use crate::sheaf_ops::PAR_MIN;
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub(crate) struct AmgLevel {
    pub num_nodes: usize,
    pub dof_dim: usize,
    pub r_fine_dof: usize,
    pub edges: Vec<InternalEdge>,
    pub fine_to_coarse: Option<Vec<u32>>,
    pub d_phys: Vec<f32>,
    pub d_mass: Option<Vec<f32>>,
    pub d_ext: Option<Vec<f32>>,
    pub d_sum: Vec<f32>,
    pub d_sqrt: Vec<f32>,
    pub d_inv_sqrt: Vec<f32>,
    pub p_active: Vec<f32>,
    pub m_tilde: Vec<f32>,
    pub phi_blocks: Vec<f32>,
    pub phi_sqrt: Vec<f32>,
    pub phi_inv_safe: Vec<f32>,
    pub q_inv_sqrt: Vec<f32>,
    pub edge_w_tilde: Vec<f32>,
    pub edge_w_hat: Vec<f32>,
    pub edge_w_sqrt_hat: Vec<f32>,
    pub edge_k_eff_ratio: Vec<f32>,
    pub edge_k_norm: Vec<f32>,
    pub r_blocks: Option<Vec<f32>>,
    pub node_pos: Option<Vec<[f32; 3]>>,
    pub coarse_radius: Option<Vec<f32>>,
    pub j_src: Option<Vec<f32>>,
    pub j_dst: Option<Vec<f32>>,
    pub fiber_kind: Vec<u8>,
    pub stiff_ratio: Vec<f32>,
    pub free_mask: Vec<bool>,
    pub nullspace_zero_mean: Option<Vec<bool>>,
}

impl AmgLevel {
    #[inline]
    pub fn block<'a>(&self, slab: &'a [f32], node: usize) -> &'a [f32] {
        let dd = self.dof_dim * self.dof_dim;
        &slab[node * dd..(node + 1) * dd]
    }
}

#[derive(Clone, Debug)]
pub(crate) struct AmgHierarchy {
    pub levels: Vec<AmgLevel>,
    pub gauge_map: Option<SheafGaugeMap>,
}

/// Build an Adaptive Wilsonian RG Galerkin SA-AMG hierarchy up to `cfg.max_levels` (Tracks 7A–12).
pub(crate) fn build_amg_hierarchy(graph: &InternalGraph, cfg: &GeodeConfig) -> AmgHierarchy {
    let (work, gauge_map) = if cfg.use_native_6dof_gauge {
        fuse_rigid_pairs_to_6dof_gauge(graph, cfg.use_true_sheaf)
    } else {
        (graph.clone(), None)
    };
    let n0 = work.num_nodes;
    let d0 = work.dof_dim;
    let dd0 = d0 * d0;
    let [mut d_sqrt0, mut d_inv0, mut p_act0] = [0; 3].map(|_| vec![0.0f32; n0 * dd0]);
    let proj32 = |m: &[f32], p: &[f32], d: usize, out: &mut [f32]| {
        let mut t = [0.0f32; 36];
        mat_d_mul_into(m, p, d, &mut t[..d * d]);
        mat_d_mul_into(p, &t[..d * d], d, out);
    };
    let each = (
        p_act0.par_chunks_mut(dd0),
        d_sqrt0.par_chunks_mut(dd0),
        d_inv0.par_chunks_mut(dd0),
    );
    let each = each.into_par_iter().with_min_len(PAR_MIN).enumerate();
    each.for_each(|(i, (p_act, d_sqrt, d_inv))| {
        let base = i * dd0;
        let lf = work.lane_free_mask.as_ref().map(|m| m[i]);
        let p = stalk_active_proj(work.fiber_kind[i], work.free_mask[i], d0, lf);
        p_act.copy_from_slice(&p);
        if d0 == 3 {
            let mut blk = [0.0f32; 9];
            blk.copy_from_slice(&work.d_phys[base..base + 9]);
            let (s, inv) = sym_sqrt_and_inv_sqrt_3x3(blk, 1e-8);
            proj32(&s, &p, 3, d_sqrt);
            proj32(&inv, &p, 3, d_inv);
        } else {
            let mut dm = [0.0f32; 36];
            proj32(&work.d_phys[base..base + 36], &p, 6, &mut dm);
            let (s, inv, _) = sym_pinv_sqrt_6x6(&dm, 1e-6, 1e-8);
            proj32(&s, &p, 6, d_sqrt);
            proj32(&inv, &p, 6, d_inv);
        }
    });
    let nodal0 = combine_nodal_metric(work.d_mass.as_deref(), work.d_ext.as_deref());
    let mp0 = compute_mass_and_phi(n0, d0, &d_inv0, nodal0.as_deref(), &p_act0);
    let d_sum0 = work.d_phys.clone();
    let mut lvl0 = AmgLevel {
        num_nodes: n0,
        dof_dim: d0,
        r_fine_dof: d0,
        edges: work.edges,
        fine_to_coarse: None,
        d_phys: work.d_phys,
        d_mass: work.d_mass,
        d_ext: work.d_ext,
        d_sum: d_sum0,
        d_sqrt: d_sqrt0,
        d_inv_sqrt: d_inv0,
        p_active: p_act0,
        m_tilde: mp0.m_tilde,
        phi_blocks: mp0.phi,
        phi_sqrt: mp0.phi_sqrt,
        phi_inv_safe: mp0.phi_inv_safe,
        q_inv_sqrt: mp0.q_inv_sqrt,
        edge_w_tilde: Vec::new(),
        edge_w_hat: Vec::new(),
        edge_w_sqrt_hat: Vec::new(),
        edge_k_eff_ratio: Vec::new(),
        edge_k_norm: Vec::new(),
        r_blocks: None,
        node_pos: work.node_pos,
        coarse_radius: work.node_radius,
        j_src: work.j_src,
        j_dst: work.j_dst,
        fiber_kind: work.fiber_kind,
        stiff_ratio: work.stiff_ratio,
        free_mask: work.free_mask,
        nullspace_zero_mean: work.nullspace_zero_mean,
    };
    compute_anisotropic_sheaf_edge_tensors(
        &mut lvl0,
        cfg.use_true_sheaf,
        cfg.use_aniso_tensor_sheaf,
        None,
    );
    let mut levels = vec![lvl0];

    let do_6dof = (cfg.use_6dof_coarse
        && levels[0].node_pos.is_some()
        && level_needs_6dof_coarse(&levels[0]))
        || d0 == 6;
    let target_levels = if !cfg.use_multigrid {
        1
    } else if cfg.adaptive_levels {
        cfg.max_levels.max(1)
    } else {
        cfg.num_levels.max(1)
    };

    for _step in 1..target_levels {
        let prev = match levels.last() {
            Some(l) => l,
            None => break,
        };
        let n_free_prev = prev.free_mask.iter().filter(|&&f| f).count();
        if n_free_prev <= cfg.min_coarse_nodes || prev.edges.is_empty() {
            break;
        }
        let d_f = prev.dof_dim;
        let dd_f = d_f * d_f;
        let d_trace: Vec<f32> = (0..prev.num_nodes)
            .map(|i| {
                (0..d_f)
                    .map(|k| prev.d_phys[i * dd_f + k * d_f + k])
                    .sum::<f32>()
            })
            .collect();
        let aggregate = |by: PairedBy| {
            let aniso = cfg.use_aniso_tensor_sheaf;
            notay_luby_aggregate(prev, &d_trace, aniso, cfg.use_true_sheaf, 6, by)
        };
        // Fewer free nodes by less than a tenth is not worth a level.
        let stalls = |f2c: &[u32], n_c: usize| {
            let mut free = vec![false; n_c];
            for (&c, &is_free) in f2c.iter().zip(&prev.free_mask) {
                free[c as usize] |= is_free;
            }
            free.iter().filter(|&&f| f).count() >= (n_free_prev * 90) / 100
        };
        let (mut f2c, mut n_c) = aggregate(PairedBy::Strength);
        if stalls(&f2c, n_c) {
            (f2c, n_c) = aggregate(PairedBy::Chance);
            if stalls(&f2c, n_c) {
                break;
            }
        }

        let mut counts = vec![0.0f32; n_c];
        let mut free_c = vec![false; n_c];
        let mut stiff_c = vec![0.0f32; n_c];
        let mut kind_c = vec![0u8; n_c];
        for i in 0..prev.num_nodes {
            let c = f2c[i] as usize;
            counts[c] += 1.0;
            free_c[c] |= prev.free_mask[i];
            stiff_c[c] += prev.stiff_ratio[i];
            kind_c[c] = prev.fiber_kind[i];
        }
        for c in 0..n_c {
            stiff_c[c] /= counts[c].max(1.0);
        }

        let part = CoarsePartition {
            f2c: &f2c,
            n_c,
            kind_c: &kind_c,
            free_c: &free_c,
            stiff_c: &stiff_c,
        };
        let next_lvl = if do_6dof && let Some(prev_pos) = prev.node_pos.as_deref() {
            build_coarse_level_6dof(prev, prev_pos, &part, cfg)
        } else {
            build_coarse_level_3dof(prev, &d_trace, &part, cfg)
        };
        levels.push(next_lvl);
    }

    AmgHierarchy { levels, gauge_map }
}

struct CoarsePartition<'a> {
    f2c: &'a [u32],
    n_c: usize,
    kind_c: &'a [u8],
    free_c: &'a [bool],
    stiff_c: &'a [f32],
}

fn build_coarse_level_6dof(
    prev: &AmgLevel,
    prev_pos: &[[f32; 3]],
    part: &CoarsePartition<'_>,
    cfg: &GeodeConfig,
) -> AmgLevel {
    let (f2c, n_c, kind_c, free_c) = (part.f2c, part.n_c, part.kind_c, part.free_c);
    let mut stiff_c = part.stiff_c.to_vec();
    let (n_f, d_f) = (prev.num_nodes, prev.dof_dim);
    let dd_f = d_f * d_f;

    // FP64 shifted centroids (D-weighted) and unweighted geometric RMS radius L_c
    let mut pos_org = [0.0f64; 3];
    for p in prev_pos {
        for a in 0..3 {
            pos_org[a] += f64::from(p[a]);
        }
    }
    let inv_nf = 1.0 / (n_f.max(1) as f64);
    for v in &mut pos_org {
        *v *= inv_nf;
    }

    let mut w_sum64 = vec![0.0f64; n_c];
    let mut cnt64 = vec![0.0f64; n_c];
    let mut p_c_rel = vec![[0.0f64; 3]; n_c];
    for i in 0..n_f {
        let base = i * dd_f;
        let w = if d_f == 6 {
            let tr_top =
                (prev.d_phys[base] + prev.d_phys[base + 7] + prev.d_phys[base + 14]).max(0.0);
            let tr_bot =
                (prev.d_phys[base + 21] + prev.d_phys[base + 28] + prev.d_phys[base + 35]).max(0.0);
            f64::from(if tr_top > 1e-12 { tr_top } else { tr_bot }).max(1e-12)
        } else {
            f64::from(prev.d_phys[base] + prev.d_phys[base + 4] + prev.d_phys[base + 8]).max(1e-12)
        };
        let c = f2c[i] as usize;
        w_sum64[c] += w;
        cnt64[c] += 1.0;
        for a in 0..3 {
            p_c_rel[c][a] += w * (f64::from(prev_pos[i][a]) - pos_org[a]);
        }
    }
    let mut p_c = vec![[0.0f32; 3]; n_c];
    for c in 0..n_c {
        let inv = 1.0 / w_sum64[c].max(1e-30);
        for a in 0..3 {
            p_c_rel[c][a] *= inv;
            p_c[c][a] = (p_c_rel[c][a] + pos_org[a]) as f32;
        }
    }

    let mut rad_sq_c = vec![0.0f64; n_c];
    let mut scene_rad_sq = 0.0f64;
    for i in 0..n_f {
        let c = f2c[i] as usize;
        let pr0 = [
            f64::from(prev_pos[i][0]) - pos_org[0],
            f64::from(prev_pos[i][1]) - pos_org[1],
            f64::from(prev_pos[i][2]) - pos_org[2],
        ];
        let r_rel = [
            pr0[0] - p_c_rel[c][0],
            pr0[1] - p_c_rel[c][1],
            pr0[2] - p_c_rel[c][2],
        ];
        let cr = prev
            .coarse_radius
            .as_deref()
            .map_or(0.0, |r| f64::from(r[i]));
        let cr2 = cr * cr;
        rad_sq_c[c] += r_rel[0] * r_rel[0] + r_rel[1] * r_rel[1] + r_rel[2] * r_rel[2] + cr2;
        scene_rad_sq += pr0[0] * pr0[0] + pr0[1] * pr0[1] + pr0[2] * pr0[2] + cr2;
    }
    let spread_thresh = 1e-12 * (scene_rad_sq * inv_nf).max(1e-30);
    let mut l_c64 = vec![0.0f64; n_c];
    let mut l_c = vec![0.0f32; n_c];
    for c in 0..n_c {
        let rsq = rad_sq_c[c] / cnt64[c].max(1.0);
        if rsq > spread_thresh {
            l_c64[c] = rsq.max(1e-30).sqrt();
            l_c[c] = l_c64[c] as f32;
        }
    }

    let b_stride = d_f * 6;
    let mut b_tr64 = vec![0.0f64; n_f * b_stride];
    for i in 0..n_f {
        let c = f2c[i] as usize;
        let fk = kind_c[c];
        let dst = &mut b_tr64[i * b_stride..(i + 1) * b_stride];
        let rel = [
            (f64::from(prev_pos[i][0]) - pos_org[0]) - p_c_rel[c][0],
            (f64::from(prev_pos[i][1]) - pos_org[1]) - p_c_rel[c][1],
            (f64::from(prev_pos[i][2]) - pos_org[2]) - p_c_rel[c][2],
        ];
        if d_f == 3 {
            if is_polar_fiber(fk) {
                for a in 0..3 {
                    dst[a * 6 + a] = 1.0;
                }
                if l_c64[c] > 0.0 {
                    let inv_l = 1.0 / l_c64[c];
                    set_neg_skew_f64(
                        dst,
                        6,
                        0,
                        3,
                        [rel[0] * inv_l, rel[1] * inv_l, rel[2] * inv_l],
                    );
                }
            } else if is_axial_fiber(fk) {
                for a in 0..3 {
                    dst[a * 6 + 3 + a] = 1.0;
                }
            } else if fk == GEODE_FIBER_SCALAR_FIELD {
                dst[0] = 1.0;
            }
        } else if is_polar_fiber(fk) || fk == GEODE_FIBER_RIGID_6DOF {
            for a in 0..3 {
                dst[a * 6 + a] = 1.0;
            }
            if l_c64[c] > 0.0 {
                let inv_l = 1.0 / l_c64[c];
                set_neg_skew_f64(
                    dst,
                    6,
                    0,
                    3,
                    [rel[0] * inv_l, rel[1] * inv_l, rel[2] * inv_l],
                );
                let prev_l = prev
                    .coarse_radius
                    .as_deref()
                    .map_or(0.0, |r| f64::from(r[i]));
                let ratio = prev_l * inv_l;
                for a in 3..6 {
                    dst[a * 6 + a] = ratio;
                }
            }
        } else if is_axial_fiber(fk) {
            for a in 3..6 {
                dst[a * 6 + a] = 1.0;
            }
        } else if fk == GEODE_FIBER_SCALAR_FIELD {
            dst[0] = 1.0;
        }
    }

    // FP64 kinematic Gram G_kin = sum B_i^T P_f[i] B_i (immune to 10^9x membrane/bending contrast!)
    let accum_bt_m_b_64 = |fine_blocks: &[f32], mask_with_pf: bool| -> Vec<f64> {
        let mut out = vec![0.0f64; n_c * 36];
        let (mut mf64, mut pf64, mut tmp, mut act, mut mb) = (
            [0.0f64; 36],
            [0.0f64; 36],
            [0.0f64; 36],
            [0.0f64; 36],
            [0.0f64; 36],
        );
        for i in 0..n_f {
            let c = f2c[i] as usize;
            for k in 0..dd_f {
                mf64[k] = f64::from(fine_blocks[i * dd_f + k]);
            }
            if mask_with_pf {
                for k in 0..dd_f {
                    pf64[k] = f64::from(prev.p_active[i * dd_f + k]);
                }
                mat_d_mul_into_f64(&mf64[..dd_f], &pf64[..dd_f], d_f, &mut tmp[..dd_f]);
                mat_d_mul_into_f64(&pf64[..dd_f], &tmp[..dd_f], d_f, &mut act[..dd_f]);
            } else {
                act[..dd_f].copy_from_slice(&mf64[..dd_f]);
            }
            let bi = &b_tr64[i * b_stride..(i + 1) * b_stride];
            for r in 0..d_f {
                for col in 0..6 {
                    let mut acc = 0.0f64;
                    for k in 0..d_f {
                        acc += act[r * d_f + k] * bi[k * 6 + col];
                    }
                    mb[r * 6 + col] = acc;
                }
            }
            let dst = &mut out[c * 36..(c + 1) * 36];
            for r in 0..6 {
                for col in 0..6 {
                    let mut acc = 0.0f64;
                    for k in 0..d_f {
                        acc += bi[k * 6 + r] * mb[k * 6 + col];
                    }
                    dst[r * 6 + col] += acc;
                }
            }
        }
        out
    };

    let g_kin = accum_bt_m_b_64(&prev.p_active, false);
    let mut pc_act64 = vec![0.0f64; n_c * 36];
    let mut pc_act = vec![0.0f32; n_c * 36];
    for c in 0..n_c {
        if !free_c[c] {
            continue;
        }
        let mut blk = [0.0f64; 36];
        blk.copy_from_slice(&g_kin[c * 36..(c + 1) * 36]);
        let (_, _, act) = sym_pinv_sqrt_f64::<6, 36>(&blk, 1e-6, 1e-12);
        pc_act64[c * 36..(c + 1) * 36].copy_from_slice(&act);
        for k in 0..36 {
            pc_act[c * 36 + k] = act[k] as f32;
        }
    }

    let mut d_sum64 = accum_bt_m_b_64(&prev.d_phys, true);
    let mut d_sum = vec![0.0f32; n_c * 36];
    for c in 0..n_c {
        let s = proj_sym_f64::<6, 36>(
            &d_sum64[c * 36..(c + 1) * 36],
            &pc_act64[c * 36..(c + 1) * 36],
        );
        d_sum64[c * 36..(c + 1) * 36].copy_from_slice(&s);
        for k in 0..36 {
            d_sum[c * 36 + k] = s[k] as f32;
        }
    }
    let d_mass_c64 = prev.d_mass.as_deref().map(|dm| accum_bt_m_b_64(dm, true));
    let mut d_ext_c64 = prev.d_ext.as_deref().map(|de| accum_bt_m_b_64(de, true));
    let d_mass_c = d_mass_c64
        .as_ref()
        .map(|v| v.iter().map(|&x| x as f32).collect::<Vec<_>>());

    let coarse_e = coarsen_edges_galerkin(
        prev,
        &CoarsenEdgeCtx {
            f2c,
            n_c,
            c_dof: 6,
            b_tr64: Some(&b_tr64),
            p_c: Some(&p_c),
            l_c: Some(&l_c),
            kind_c,
            p_active_c: &pc_act,
            free_mask_c: free_c,
            use_true_sheaf: cfg.use_true_sheaf,
            use_aniso_tensor_sheaf: cfg.use_aniso_tensor_sheaf,
            use_galerkin_coarse: cfg.use_galerkin_coarse,
        },
    );

    if let Some(d_intra) = coarse_e.d_intra64.as_deref()
        && d_intra.iter().any(|&x| x.abs() > 0.0)
    {
        let de_buf = d_ext_c64.get_or_insert_with(|| vec![0.0f64; n_c * 36]);
        for c in 0..n_c {
            let s = proj_sym_f64::<6, 36>(
                &d_intra[c * 36..(c + 1) * 36],
                &pc_act64[c * 36..(c + 1) * 36],
            );
            for k in 0..36 {
                de_buf[c * 36 + k] += s[k];
            }
        }
    }
    let d_ext_c = d_ext_c64
        .as_ref()
        .map(|v| v.iter().map(|&x| x as f32).collect::<Vec<_>>());

    let mut d_coarse = vec![0.0f32; n_c * 36];
    let mut dc_sqrt = vec![0.0f32; n_c * 36];
    let mut dc_inv = vec![0.0f32; n_c * 36];
    for c in 0..n_c {
        let p = &pc_act64[c * 36..(c + 1) * 36];
        let mut blk = [0.0f64; 36];
        if cfg.use_galerkin_coarse {
            for k in 0..36 {
                let mut v = coarse_e.k_deg_c_inter64[c * 36 + k] + 1e-8 * d_sum64[c * 36 + k];
                if let Some(dm) = d_mass_c64.as_ref() {
                    v += dm[c * 36 + k];
                }
                if let Some(de) = d_ext_c64.as_ref() {
                    v += de[c * 36 + k];
                }
                blk[k] = v;
            }
            blk = proj_sym_f64::<6, 36>(&blk, p);
        } else {
            blk.copy_from_slice(&d_sum64[c * 36..(c + 1) * 36]);
        }
        for k in 0..36 {
            d_coarse[c * 36 + k] = blk[k] as f32;
        }
        if !free_c[c] {
            continue;
        }
        let (s64, inv64, _) = sym_pinv_sqrt_f64::<6, 36>(&blk, 1e-12, 1e-30);
        let (s_m, i_m) = (
            proj_sym_f64::<6, 36>(&s64, p),
            proj_sym_f64::<6, 36>(&inv64, p),
        );
        for k in 0..36 {
            dc_sqrt[c * 36 + k] = s_m[k] as f32;
            dc_inv[c * 36 + k] = i_m[k] as f32;
        }
    }

    let nodal_c = combine_nodal_metric(d_mass_c.as_deref(), d_ext_c.as_deref());
    let mp_c = compute_mass_and_phi(n_c, 6, &dc_inv, nodal_c.as_deref(), &pc_act);
    if cfg.use_galerkin_coarse {
        update_stiff_from_m_tilde(&mut stiff_c, &mp_c.m_tilde, &pc_act, 6);
    }

    let r_stride = 6 * d_f;
    let mut r_blocks = vec![0.0f32; n_f * r_stride];
    let mut bt_ds = [0.0f32; 36];
    for i in 0..n_f {
        let c = f2c[i] as usize;
        let bi = &b_tr64[i * b_stride..(i + 1) * b_stride];
        let ds_f = &prev.d_sqrt[i * dd_f..(i + 1) * dd_f];
        let di_c = &dc_inv[c * 36..(c + 1) * 36];
        for r in 0..6 {
            for col in 0..d_f {
                let mut acc = 0.0f32;
                for k in 0..d_f {
                    acc += (bi[k * 6 + r] as f32) * ds_f[k * d_f + col];
                }
                bt_ds[r * d_f + col] = acc;
            }
        }
        let out_r = &mut r_blocks[i * r_stride..(i + 1) * r_stride];
        for r in 0..6 {
            for col in 0..d_f {
                let mut acc = 0.0f32;
                for k in 0..6 {
                    acc += di_c[r * 6 + k] * bt_ds[k * d_f + col];
                }
                out_r[r * d_f + col] = acc;
            }
        }
    }

    let mut lvl = AmgLevel {
        num_nodes: n_c,
        dof_dim: 6,
        r_fine_dof: d_f,
        edges: coarse_e.edges,
        fine_to_coarse: Some(f2c.to_vec()),
        d_phys: d_coarse,
        d_mass: d_mass_c,
        d_ext: d_ext_c,
        d_sum,
        d_sqrt: dc_sqrt,
        d_inv_sqrt: dc_inv,
        p_active: pc_act,
        m_tilde: mp_c.m_tilde,
        phi_blocks: mp_c.phi,
        phi_sqrt: mp_c.phi_sqrt,
        phi_inv_safe: mp_c.phi_inv_safe,
        q_inv_sqrt: mp_c.q_inv_sqrt,
        edge_w_tilde: Vec::new(),
        edge_w_hat: Vec::new(),
        edge_w_sqrt_hat: Vec::new(),
        edge_k_eff_ratio: Vec::new(),
        edge_k_norm: Vec::new(),
        r_blocks: Some(r_blocks),
        node_pos: Some(p_c),
        coarse_radius: Some(l_c),
        j_src: coarse_e.j_src,
        j_dst: coarse_e.j_dst,
        fiber_kind: kind_c.to_vec(),
        stiff_ratio: stiff_c,
        free_mask: free_c.to_vec(),
        nullspace_zero_mean: coarsen_zero_mean(prev.nullspace_zero_mean.as_deref(), f2c, n_c),
    };
    compute_anisotropic_sheaf_edge_tensors(
        &mut lvl,
        cfg.use_true_sheaf,
        cfg.use_aniso_tensor_sheaf,
        coarse_e.precomputed_w_gal.as_deref(),
    );
    lvl
}

fn build_coarse_level_3dof(
    prev: &AmgLevel,
    d_trace: &[f32],
    part: &CoarsePartition<'_>,
    cfg: &GeodeConfig,
) -> AmgLevel {
    let (f2c, n_c, kind_c, free_c) = (part.f2c, part.n_c, part.kind_c, part.free_c);
    let mut stiff_c = part.stiff_c.to_vec();
    let n_f = prev.num_nodes;
    let p_c = prev.node_pos.as_ref().map(|pos| {
        let mut w_sum = vec![0.0f32; n_c];
        let mut pc = vec![[0.0f32; 3]; n_c];
        for i in 0..n_f {
            let c = f2c[i] as usize;
            let w = d_trace[i].max(1e-12);
            w_sum[c] += w;
            for a in 0..3 {
                pc[c][a] += w * pos[i][a];
            }
        }
        for c in 0..n_c {
            let inv = 1.0 / w_sum[c].max(1e-12);
            for v in &mut pc[c] {
                *v *= inv;
            }
        }
        pc
    });
    let mut d_sum = vec![0.0f32; n_c * 9];
    for i in 0..n_f {
        let c = f2c[i] as usize;
        for k in 0..9 {
            d_sum[c * 9 + k] += prev.d_phys[i * 9 + k];
        }
    }
    let sum_opt = |opt: Option<&[f32]>| -> Option<Vec<f32>> {
        opt.map(|sl| {
            let mut out = vec![0.0f32; n_c * 9];
            for i in 0..n_f {
                let c = f2c[i] as usize;
                for k in 0..9 {
                    out[c * 9 + k] += sl[i * 9 + k];
                }
            }
            out
        })
    };
    let d_mass_c = sum_opt(prev.d_mass.as_deref());
    let d_ext_c = sum_opt(prev.d_ext.as_deref());

    let mut pc_act = vec![0.0f32; n_c * 9];
    for c in 0..n_c {
        let p = stalk_active_proj(kind_c[c], free_c[c], 3, None);
        pc_act[c * 9..(c + 1) * 9].copy_from_slice(&p);
    }

    let coarse_e = coarsen_edges_galerkin(
        prev,
        &CoarsenEdgeCtx {
            f2c,
            n_c,
            c_dof: 3,
            b_tr64: None,
            p_c: p_c.as_deref(),
            l_c: None,
            kind_c,
            p_active_c: &pc_act,
            free_mask_c: free_c,
            use_true_sheaf: cfg.use_true_sheaf,
            use_aniso_tensor_sheaf: cfg.use_aniso_tensor_sheaf,
            use_galerkin_coarse: cfg.use_galerkin_coarse,
        },
    );

    let [mut d_coarse, mut dc_sqrt, mut dc_inv] = [0; 3].map(|_| vec![0.0f32; n_c * 9]);
    let each = (
        d_coarse.par_chunks_mut(9),
        dc_sqrt.par_chunks_mut(9),
        dc_inv.par_chunks_mut(9),
    );
    let each = each.into_par_iter().with_min_len(PAR_MIN).enumerate();
    each.for_each(|(c, (d_coarse, dc_sqrt, dc_inv))| {
        let p64 = std::array::from_fn::<f64, 9, _>(|k| f64::from(pc_act[c * 9 + k]));
        let mut blk64 = std::array::from_fn::<f64, 9, _>(|k| {
            if cfg.use_galerkin_coarse {
                coarse_e.k_deg_c_inter64[c * 9 + k]
                    + 1e-8 * f64::from(d_sum[c * 9 + k])
                    + d_mass_c
                        .as_deref()
                        .map_or(0.0, |dm| f64::from(dm[c * 9 + k]))
                    + d_ext_c
                        .as_deref()
                        .map_or(0.0, |de| f64::from(de[c * 9 + k]))
            } else {
                f64::from(d_sum[c * 9 + k])
            }
        });
        if cfg.use_galerkin_coarse {
            blk64 = proj_sym_f64::<3, 9>(&blk64, &p64);
        }
        for k in 0..9 {
            d_coarse[k] = blk64[k] as f32;
        }
        if free_c[c] {
            let (s64, inv64, _) = sym_pinv_sqrt_f64::<3, 9>(&blk64, 1e-12, 1e-30);
            let (s_m, i_m) = (
                proj_sym_f64::<3, 9>(&s64, &p64),
                proj_sym_f64::<3, 9>(&inv64, &p64),
            );
            for k in 0..9 {
                dc_sqrt[k] = s_m[k] as f32;
                dc_inv[k] = i_m[k] as f32;
            }
        }
    });

    let nodal_c = combine_nodal_metric(d_mass_c.as_deref(), d_ext_c.as_deref());
    let mp_c = compute_mass_and_phi(n_c, 3, &dc_inv, nodal_c.as_deref(), &pc_act);
    if cfg.use_galerkin_coarse {
        update_stiff_from_m_tilde(&mut stiff_c, &mp_c.m_tilde, &pc_act, 3);
    }

    let mut r_blocks = vec![0.0f32; n_f * 9];
    for i in 0..n_f {
        let c = f2c[i] as usize;
        mat_d_mul_into(
            &dc_inv[c * 9..(c + 1) * 9],
            &prev.d_sqrt[i * 9..(i + 1) * 9],
            3,
            &mut r_blocks[i * 9..(i + 1) * 9],
        );
    }

    let mut lvl = AmgLevel {
        num_nodes: n_c,
        dof_dim: 3,
        r_fine_dof: 3,
        edges: coarse_e.edges,
        fine_to_coarse: Some(f2c.to_vec()),
        d_phys: d_coarse,
        d_mass: d_mass_c,
        d_ext: d_ext_c,
        d_sum,
        d_sqrt: dc_sqrt,
        d_inv_sqrt: dc_inv,
        p_active: pc_act,
        m_tilde: mp_c.m_tilde,
        phi_blocks: mp_c.phi,
        phi_sqrt: mp_c.phi_sqrt,
        phi_inv_safe: mp_c.phi_inv_safe,
        q_inv_sqrt: mp_c.q_inv_sqrt,
        edge_w_tilde: Vec::new(),
        edge_w_hat: Vec::new(),
        edge_w_sqrt_hat: Vec::new(),
        edge_k_eff_ratio: Vec::new(),
        edge_k_norm: Vec::new(),
        r_blocks: Some(r_blocks),
        node_pos: p_c,
        coarse_radius: None,
        j_src: coarse_e.j_src,
        j_dst: coarse_e.j_dst,
        fiber_kind: kind_c.to_vec(),
        stiff_ratio: stiff_c,
        free_mask: free_c.to_vec(),
        nullspace_zero_mean: coarsen_zero_mean(prev.nullspace_zero_mean.as_deref(), f2c, n_c),
    };
    compute_anisotropic_sheaf_edge_tensors(
        &mut lvl,
        cfg.use_true_sheaf,
        cfg.use_aniso_tensor_sheaf,
        coarse_e.precomputed_w_gal.as_deref(),
    );
    lvl
}

fn proj_sym_f64<const D: usize, const DD: usize>(m: &[f64], p: &[f64]) -> [f64; DD] {
    let (mut t, mut out) = ([0.0f64; DD], [0.0f64; DD]);
    mat_d_mul_into_f64(m, p, D, &mut t);
    mat_d_mul_into_f64(p, &t, D, &mut out);
    for r in 0..D {
        for c in (r + 1)..D {
            let s = 0.5 * (out[r * D + c] + out[c * D + r]);
            out[r * D + c] = s;
            out[c * D + r] = s;
        }
    }
    out
}

fn update_stiff_from_m_tilde(stiff_c: &mut [f32], m_tilde: &[f32], p_act: &[f32], d: usize) {
    let dd = d * d;
    for (c, s) in stiff_c.iter_mut().enumerate() {
        let tr_m: f32 = (0..d)
            .map(|a| m_tilde[c * dd + a * d + a])
            .sum::<f32>()
            .max(0.0);
        let tr_p: f32 = (0..d)
            .map(|a| p_act[c * dd + a * d + a])
            .sum::<f32>()
            .max(1e-8);
        *s = (1.0 - tr_m / tr_p).clamp(0.0, 1.0);
    }
}

fn coarsen_zero_mean(prev: Option<&[bool]>, f2c: &[u32], n_c: usize) -> Option<Vec<bool>> {
    prev.map(|zm| {
        let mut out = vec![true; n_c];
        for (i, &c) in f2c.iter().enumerate() {
            out[c as usize] &= zm[i];
        }
        out
    })
}
