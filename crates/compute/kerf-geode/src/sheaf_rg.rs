//! Track 8 Adaptive Wilsonian RG SA-AMG Hierarchy over Graded Cellular Sheaves (`geode/sheaf.py`).
//!
//! Features:
//! - Deterministic $O(3)$-invariant Notay Double-Pairwise Luby heavy-edge matching (20-bit symmetric
//!   undirected edge hash) for $O(N)$ adaptive coarsening up to `max_levels = 8`.
//! - Exact Steiner 6-DOF rigid-body near-nullspace transfer $B_i$, Galerkin $D_c$, $\Phi$-gating,
//!   and kinematic 6×6 / 3×3 FSI edge restriction maps $(J_{\text{src}}, J_{\text{dst}})$.

use crate::generated::{GeodeConfig, GEODE_FIBER_RIGID_6DOF, GEODE_FIBER_SCALAR_FIELD};
use crate::math::{
    dot3, is_axial_fiber, is_polar_fiber, mat_d_mul_into, set_neg_skew_into, sym_pinv_sqrt_6x6,
    sym_sqrt_and_inv_sqrt_3x3,
};
use crate::sheaf_coarsen::{
    build_coarse_3dof_fsi_maps, build_coarse_6dof_edge_maps, coarsen_edges, notay_luby_aggregate,
};
use crate::sheaf_gauge::fuse_rigid_pairs_to_6dof_gauge;
use crate::sheaf_graph::{InternalEdge, InternalGraph, SheafGaugeMap};

#[derive(Clone, Debug)]
pub(crate) struct AmgLevel {
    pub num_nodes: usize,
    pub dof_dim: usize,
    pub r_fine_dof: usize,
    pub edges: Vec<InternalEdge>,
    pub fine_to_coarse: Option<Vec<u32>>,
    pub d_phys: Vec<f32>,
    pub d_mass: Option<Vec<f32>>,
    pub d_sqrt: Vec<f32>,
    pub d_inv_sqrt: Vec<f32>,
    pub p_active: Vec<f32>,
    pub m_tilde: Vec<f32>,
    pub phi_blocks: Vec<f32>,
    pub r_blocks: Option<Vec<f32>>,
    pub node_pos: Option<Vec<[f32; 3]>>,
    pub coarse_radius: Option<Vec<f32>>,
    pub j_src: Option<Vec<f32>>,
    pub j_dst: Option<Vec<f32>>,
    pub fiber_kind: Vec<u8>,
    pub stiff_ratio: Vec<f32>,
    pub free_mask: Vec<bool>,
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

fn stalk_active_proj(fk: u8, free: bool, d: usize, lane_free: Option<[bool; 6]>) -> Vec<f32> {
    let mut p = vec![0.0f32; d * d];
    if !free {
        return p;
    }
    if d == 3 {
        let mask = if fk == GEODE_FIBER_SCALAR_FIELD {
            [true, false, false]
        } else {
            [true, true, true]
        };
        for a in 0..3 {
            if mask[a] && lane_free.is_none_or(|lf| lf[a]) {
                p[a * 3 + a] = 1.0;
            }
        }
    } else {
        let base = if fk == GEODE_FIBER_SCALAR_FIELD {
            [true, false, false, false, false, false]
        } else if is_polar_fiber(fk) {
            [true, true, true, false, false, false]
        } else if is_axial_fiber(fk) {
            [false, false, false, true, true, true]
        } else {
            [true; 6]
        };
        for a in 0..6 {
            if base[a] && lane_free.is_none_or(|lf| lf[a]) {
                p[a * 6 + a] = 1.0;
            }
        }
    }
    p
}

fn compute_mass_and_phi(
    n: usize,
    d: usize,
    d_inv_sqrt: &[f32],
    d_mass: Option<&[f32]>,
    p_active: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let dd = d * d;
    let Some(dm) = d_mass else {
        return (vec![0.0f32; n * dd], p_active.to_vec());
    };
    let mut m_tilde = vec![0.0f32; n * dd];
    let mut phi = vec![0.0f32; n * dd];
    let mut tmp = [0.0f32; 36];
    for i in 0..n {
        let base = i * dd;
        let di = &d_inv_sqrt[base..base + dd];
        let mi = &dm[base..base + dd];
        let pi = &p_active[base..base + dd];
        mat_d_mul_into(mi, di, d, &mut tmp[..dd]);
        mat_d_mul_into(di, &tmp[..dd], d, &mut m_tilde[base..base + dd]);
        for r in 0..d {
            for c in 0..d {
                let sym = 0.5 * (m_tilde[base + r * d + c] + m_tilde[base + c * d + r]);
                m_tilde[base + r * d + c] = sym;
                phi[base + r * d + c] = pi[r * d + c] - sym;
            }
        }
    }
    (m_tilde, phi)
}

#[inline]
/// Build an Adaptive Wilsonian RG SA-AMG hierarchy up to `cfg.max_levels` (Track 7A + Track 8).
pub(crate) fn build_amg_hierarchy(graph: &InternalGraph, cfg: &GeodeConfig) -> AmgHierarchy {
    let (work, gauge_map) = if cfg.use_native_6dof_gauge {
        fuse_rigid_pairs_to_6dof_gauge(graph, cfg.use_true_sheaf)
    } else {
        (graph.clone(), None)
    };
    let n0 = work.num_nodes;
    let d0 = work.dof_dim;
    let dd0 = d0 * d0;
    let mut d_sqrt0 = vec![0.0f32; n0 * dd0];
    let mut d_inv0 = vec![0.0f32; n0 * dd0];
    let mut p_act0 = vec![0.0f32; n0 * dd0];
    for i in 0..n0 {
        let base = i * dd0;
        let lf = work.lane_free_mask.as_ref().map(|m| m[i]);
        let p = stalk_active_proj(work.fiber_kind[i], work.free_mask[i], d0, lf);
        p_act0[base..base + dd0].copy_from_slice(&p);
        if d0 == 3 {
            let mut blk = [0.0f32; 9];
            blk.copy_from_slice(&work.d_phys[base..base + 9]);
            let (s, inv) = sym_sqrt_and_inv_sqrt_3x3(blk, 1e-8);
            let (mut t1, mut s_m, mut i_m) = ([0.0f32; 9], [0.0f32; 9], [0.0f32; 9]);
            mat_d_mul_into(&s, &p, 3, &mut t1);
            mat_d_mul_into(&p, &t1, 3, &mut s_m);
            mat_d_mul_into(&inv, &p, 3, &mut t1);
            mat_d_mul_into(&p, &t1, 3, &mut i_m);
            d_sqrt0[base..base + 9].copy_from_slice(&s_m);
            d_inv0[base..base + 9].copy_from_slice(&i_m);
        } else {
            let (mut t1, mut dm) = ([0.0f32; 36], [0.0f32; 36]);
            mat_d_mul_into(&work.d_phys[base..base + 36], &p, 6, &mut t1);
            mat_d_mul_into(&p, &t1, 6, &mut dm);
            let (s, inv, _) = sym_pinv_sqrt_6x6(&dm, 1e-6, 1e-8);
            let (mut s_m, mut i_m) = ([0.0f32; 36], [0.0f32; 36]);
            mat_d_mul_into(&s, &p, 6, &mut t1);
            mat_d_mul_into(&p, &t1, 6, &mut s_m);
            mat_d_mul_into(&inv, &p, 6, &mut t1);
            mat_d_mul_into(&p, &t1, 6, &mut i_m);
            d_sqrt0[base..base + 36].copy_from_slice(&s_m);
            d_inv0[base..base + 36].copy_from_slice(&i_m);
        }
    }
    let (m_tilde0, phi0) = compute_mass_and_phi(n0, d0, &d_inv0, work.d_mass.as_deref(), &p_act0);
    let mut levels = vec![AmgLevel {
        num_nodes: n0,
        dof_dim: d0,
        r_fine_dof: d0,
        edges: work.edges,
        fine_to_coarse: None,
        d_phys: work.d_phys,
        d_mass: work.d_mass,
        d_sqrt: d_sqrt0,
        d_inv_sqrt: d_inv0,
        p_active: p_act0,
        m_tilde: m_tilde0,
        phi_blocks: phi0,
        r_blocks: None,
        node_pos: work.node_pos,
        coarse_radius: work.node_radius,
        j_src: work.j_src,
        j_dst: work.j_dst,
        fiber_kind: work.fiber_kind,
        stiff_ratio: work.stiff_ratio,
        free_mask: work.free_mask,
    }];

    let do_6dof = (cfg.use_6dof_coarse && levels[0].node_pos.is_some()) || d0 == 6;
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
        if prev.num_nodes <= cfg.min_coarse_nodes || prev.edges.is_empty() {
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
        let (f2c, n_c) = notay_luby_aggregate(
            prev.num_nodes,
            &prev.edges,
            &d_trace,
            &prev.fiber_kind,
            &prev.free_mask,
            6,
        );
        if n_c >= (prev.num_nodes * 85) / 100 {
            break;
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
    let (f2c, n_c, kind_c, free_c, stiff_c) =
        (part.f2c, part.n_c, part.kind_c, part.free_c, part.stiff_c);
    let (n_f, d_f) = (prev.num_nodes, prev.dof_dim);
    let dd_f = d_f * d_f;
    let mut w_node = vec![0.0f32; n_f];
    let mut w_sum = vec![0.0f32; n_c];
    let mut p_c = vec![[0.0f32; 3]; n_c];
    for i in 0..n_f {
        let base = i * dd_f;
        let w = if d_f == 6 {
            let tr_top =
                (prev.d_phys[base] + prev.d_phys[base + 7] + prev.d_phys[base + 14]).max(0.0);
            let tr_bot =
                (prev.d_phys[base + 21] + prev.d_phys[base + 28] + prev.d_phys[base + 35]).max(0.0);
            (if tr_top > 1e-12 { tr_top } else { tr_bot }).max(1e-12)
        } else {
            (prev.d_phys[base] + prev.d_phys[base + 4] + prev.d_phys[base + 8]).max(1e-12)
        };
        w_node[i] = w;
        let c = f2c[i] as usize;
        w_sum[c] += w;
        for a in 0..3 {
            p_c[c][a] += w * prev_pos[i][a];
        }
    }
    for c in 0..n_c {
        let inv = 1.0 / w_sum[c].max(1e-12);
        for v in &mut p_c[c] {
            *v *= inv;
        }
    }

    let mut rad_sq_c = vec![0.0f32; n_c];
    let mut p_mean = [0.0f32; 3];
    for i in 0..n_f {
        let c = f2c[i] as usize;
        for a in 0..3 {
            p_mean[a] += prev_pos[i][a];
        }
        let rel = [
            prev_pos[i][0] - p_c[c][0],
            prev_pos[i][1] - p_c[c][1],
            prev_pos[i][2] - p_c[c][2],
        ];
        let r_ex = prev.coarse_radius.as_deref().map_or(0.0, |r| r[i] * r[i]);
        rad_sq_c[c] += w_node[i] * (dot3(rel, rel) + r_ex);
    }
    let inv_nf = 1.0 / n_f.max(1) as f32;
    for v in &mut p_mean {
        *v *= inv_nf;
    }
    let mut scene_rad_sq = 0.0f32;
    for i in 0..n_f {
        let d0 = [
            prev_pos[i][0] - p_mean[0],
            prev_pos[i][1] - p_mean[1],
            prev_pos[i][2] - p_mean[2],
        ];
        scene_rad_sq += dot3(d0, d0) + prev.coarse_radius.as_deref().map_or(0.0, |r| r[i] * r[i]);
    }
    let spread_thresh = 1e-12 * (scene_rad_sq * inv_nf).max(1e-30);
    let mut l_c = vec![0.0f32; n_c];
    for c in 0..n_c {
        let rsq = rad_sq_c[c] / w_sum[c].max(1e-12);
        if rsq > spread_thresh {
            l_c[c] = rsq.max(1e-30).sqrt();
        }
    }

    let b_stride = d_f * 6;
    let mut b_tr = vec![0.0f32; n_f * b_stride];
    for i in 0..n_f {
        let c = f2c[i] as usize;
        let fk = kind_c[c];
        let dst = &mut b_tr[i * b_stride..(i + 1) * b_stride];
        if d_f == 3 {
            if is_polar_fiber(fk) {
                for a in 0..3 {
                    dst[a * 6 + a] = 1.0;
                }
                if l_c[c] > 0.0 {
                    let inv_l = 1.0 / l_c[c];
                    set_neg_skew_into(
                        dst,
                        6,
                        0,
                        3,
                        [
                            (prev_pos[i][0] - p_c[c][0]) * inv_l,
                            (prev_pos[i][1] - p_c[c][1]) * inv_l,
                            (prev_pos[i][2] - p_c[c][2]) * inv_l,
                        ],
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
            if l_c[c] > 0.0 {
                let inv_l = 1.0 / l_c[c];
                set_neg_skew_into(
                    dst,
                    6,
                    0,
                    3,
                    [
                        (prev_pos[i][0] - p_c[c][0]) * inv_l,
                        (prev_pos[i][1] - p_c[c][1]) * inv_l,
                        (prev_pos[i][2] - p_c[c][2]) * inv_l,
                    ],
                );
                let prev_l = prev.coarse_radius.as_deref().map_or(0.0, |r| r[i]);
                let ratio = (prev_l * inv_l).clamp(0.0, 1.0);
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

    let accum_galerkin = |fine_blocks: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; n_c * 36];
        let mut d_act = [0.0f32; 36];
        let mut tmp_p = [0.0f32; 36];
        let mut db = [0.0f32; 36];
        for i in 0..n_f {
            let c = f2c[i] as usize;
            let p_f = &prev.p_active[i * dd_f..(i + 1) * dd_f];
            let m_f = &fine_blocks[i * dd_f..(i + 1) * dd_f];
            mat_d_mul_into(m_f, p_f, d_f, &mut tmp_p[..dd_f]);
            mat_d_mul_into(p_f, &tmp_p[..dd_f], d_f, &mut d_act[..dd_f]);
            let bi = &b_tr[i * b_stride..(i + 1) * b_stride];
            for r in 0..d_f {
                for col in 0..6 {
                    let mut acc = 0.0f32;
                    for k in 0..d_f {
                        acc += d_act[r * d_f + k] * bi[k * 6 + col];
                    }
                    db[r * 6 + col] = acc;
                }
            }
            let dst = &mut out[c * 36..(c + 1) * 36];
            for r in 0..6 {
                for col in 0..6 {
                    let mut acc = 0.0f32;
                    for k in 0..d_f {
                        acc += bi[k * 6 + r] * db[k * 6 + col];
                    }
                    dst[r * 6 + col] += acc;
                }
            }
        }
        out
    };

    let d_coarse = accum_galerkin(&prev.d_phys);
    let d_mass_c = prev.d_mass.as_deref().map(accum_galerkin);
    let mut dc_sqrt = vec![0.0f32; n_c * 36];
    let mut dc_inv = vec![0.0f32; n_c * 36];
    let mut pc_act = vec![0.0f32; n_c * 36];
    for c in 0..n_c {
        if !free_c[c] {
            continue;
        }
        let mut blk = [0.0f32; 36];
        blk.copy_from_slice(&d_coarse[c * 36..(c + 1) * 36]);
        let (s, inv, act) = sym_pinv_sqrt_6x6(&blk, 1e-4, 1e-8);
        dc_sqrt[c * 36..(c + 1) * 36].copy_from_slice(&s);
        dc_inv[c * 36..(c + 1) * 36].copy_from_slice(&inv);
        pc_act[c * 36..(c + 1) * 36].copy_from_slice(&act);
    }
    let (mc_tilde, phic) = compute_mass_and_phi(n_c, 6, &dc_inv, d_mass_c.as_deref(), &pc_act);

    let r_stride = 6 * d_f;
    let mut r_blocks = vec![0.0f32; n_f * r_stride];
    let mut bt_ds = [0.0f32; 36];
    for i in 0..n_f {
        let c = f2c[i] as usize;
        let bi = &b_tr[i * b_stride..(i + 1) * b_stride];
        let ds_f = &prev.d_sqrt[i * dd_f..(i + 1) * dd_f];
        let di_c = &dc_inv[c * 36..(c + 1) * 36];
        for r in 0..6 {
            for col in 0..d_f {
                let mut acc = 0.0f32;
                for k in 0..d_f {
                    acc += bi[k * 6 + r] * ds_f[k * d_f + col];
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

    let c_edges = coarsen_edges(prev, f2c, Some(prev_pos));
    let (j_src, j_dst) = if cfg.use_true_sheaf && !c_edges.is_empty() {
        let (js, jd) = build_coarse_6dof_edge_maps(&c_edges, &p_c, &l_c, kind_c);
        (Some(js), Some(jd))
    } else {
        (None, None)
    };

    AmgLevel {
        num_nodes: n_c,
        dof_dim: 6,
        r_fine_dof: d_f,
        edges: c_edges,
        fine_to_coarse: Some(f2c.to_vec()),
        d_phys: d_coarse,
        d_mass: d_mass_c,
        d_sqrt: dc_sqrt,
        d_inv_sqrt: dc_inv,
        p_active: pc_act,
        m_tilde: mc_tilde,
        phi_blocks: phic,
        r_blocks: Some(r_blocks),
        node_pos: Some(p_c),
        coarse_radius: Some(l_c),
        j_src,
        j_dst,
        fiber_kind: kind_c.to_vec(),
        stiff_ratio: stiff_c.to_vec(),
        free_mask: free_c.to_vec(),
    }
}

fn build_coarse_level_3dof(
    prev: &AmgLevel,
    d_trace: &[f32],
    part: &CoarsePartition<'_>,
    cfg: &GeodeConfig,
) -> AmgLevel {
    let (f2c, n_c, kind_c, free_c, stiff_c) =
        (part.f2c, part.n_c, part.kind_c, part.free_c, part.stiff_c);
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
    let mut d_coarse = vec![0.0f32; n_c * 9];
    for i in 0..n_f {
        let c = f2c[i] as usize;
        for k in 0..9 {
            d_coarse[c * 9 + k] += prev.d_phys[i * 9 + k];
        }
    }
    let d_mass_c = prev.d_mass.as_ref().map(|dm| {
        let mut out = vec![0.0f32; n_c * 9];
        for i in 0..n_f {
            let c = f2c[i] as usize;
            for k in 0..9 {
                out[c * 9 + k] += dm[i * 9 + k];
            }
        }
        out
    });
    let mut dc_sqrt = vec![0.0f32; n_c * 9];
    let mut dc_inv = vec![0.0f32; n_c * 9];
    let mut pc_act = vec![0.0f32; n_c * 9];
    for c in 0..n_c {
        let p = stalk_active_proj(kind_c[c], free_c[c], 3, None);
        pc_act[c * 9..(c + 1) * 9].copy_from_slice(&p);
        let mut blk = [0.0f32; 9];
        blk.copy_from_slice(&d_coarse[c * 9..(c + 1) * 9]);
        let (s, inv) = sym_sqrt_and_inv_sqrt_3x3(blk, 1e-8);
        let (mut t1, mut s_m, mut i_m) = ([0.0f32; 9], [0.0f32; 9], [0.0f32; 9]);
        mat_d_mul_into(&s, &p, 3, &mut t1);
        mat_d_mul_into(&p, &t1, 3, &mut s_m);
        mat_d_mul_into(&inv, &p, 3, &mut t1);
        mat_d_mul_into(&p, &t1, 3, &mut i_m);
        dc_sqrt[c * 9..(c + 1) * 9].copy_from_slice(&s_m);
        dc_inv[c * 9..(c + 1) * 9].copy_from_slice(&i_m);
    }
    let (mc_tilde, phic) = compute_mass_and_phi(n_c, 3, &dc_inv, d_mass_c.as_deref(), &pc_act);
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
    let c_edges = coarsen_edges(prev, f2c, prev.node_pos.as_deref());
    let (j_src, j_dst) = if cfg.use_true_sheaf {
        match build_coarse_3dof_fsi_maps(&c_edges, kind_c) {
            Some((js, jd)) => (Some(js), Some(jd)),
            None => (None, None),
        }
    } else {
        (None, None)
    };
    AmgLevel {
        num_nodes: n_c,
        dof_dim: 3,
        r_fine_dof: 3,
        edges: c_edges,
        fine_to_coarse: Some(f2c.to_vec()),
        d_phys: d_coarse,
        d_mass: d_mass_c,
        d_sqrt: dc_sqrt,
        d_inv_sqrt: dc_inv,
        p_active: pc_act,
        m_tilde: mc_tilde,
        phi_blocks: phic,
        r_blocks: Some(r_blocks),
        node_pos: p_c,
        coarse_radius: None,
        j_src,
        j_dst,
        fiber_kind: kind_c.to_vec(),
        stiff_ratio: stiff_c.to_vec(),
        free_mask: free_c.to_vec(),
    }
}

/// Exact whitened restriction $v_c = \sum_{i \in c} R_i v_i$ (`3->3`, `3->6`, or `6->6`).
pub(crate) fn restrict_vec(v_fine: &[[f32; 6]], lvl_coarse: &AmgLevel) -> Vec<[f32; 6]> {
    let mut out = vec![[0.0f32; 6]; lvl_coarse.num_nodes];
    let (Some(f2c), Some(rb)) = (&lvl_coarse.fine_to_coarse, &lvl_coarse.r_blocks) else {
        return out;
    };
    let (dc, df) = (lvl_coarse.dof_dim, lvl_coarse.r_fine_dof);
    let stride = dc * df;
    for (i, (&c_u32, vf)) in f2c.iter().zip(v_fine).enumerate() {
        let c = c_u32 as usize;
        let r_blk = &rb[i * stride..(i + 1) * stride];
        for r in 0..dc {
            let mut acc = 0.0f32;
            for col in 0..df {
                acc += r_blk[r * df + col] * vf[col];
            }
            out[c][r] += acc;
        }
    }
    out
}

/// Exact transpose adjoint prolongation $v_f = R_i^\top v_c[c(i)]$.
pub(crate) fn prolongate_vec(v_coarse: &[[f32; 6]], lvl_coarse: &AmgLevel) -> Vec<[f32; 6]> {
    let (Some(f2c), Some(rb)) = (&lvl_coarse.fine_to_coarse, &lvl_coarse.r_blocks) else {
        return Vec::new();
    };
    let (dc, df) = (lvl_coarse.dof_dim, lvl_coarse.r_fine_dof);
    let stride = dc * df;
    let mut out = vec![[0.0f32; 6]; f2c.len()];
    for (i, &c_u32) in f2c.iter().enumerate() {
        let vc = v_coarse[c_u32 as usize];
        let r_blk = &rb[i * stride..(i + 1) * stride];
        for r in 0..dc {
            let vr = vc[r];
            for col in 0..df {
                out[i][col] += r_blk[r * df + col] * vr;
            }
        }
    }
    out
}
