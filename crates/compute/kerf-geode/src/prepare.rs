//! Track 13 strictly residual-free Level-0 operator preparation and multi-level V-cycle assembly.

use crate::generated::{
    GEODE_COARSEST_REG_FLOOR, GEODE_COARSEST_REG_SPAN, GEODE_SCALE_DELTA_MAX,
    GEODE_SPD_OUT_CHANNELS,
};
use crate::math::{cholesky_factor_f64, mat_d_mul_into_f64, sym_sqrt_and_inv_sqrt_6x6};
use crate::operator::{GeodeLinearOperator, LevelOpCache};
use crate::sheaf_graph::InternalGraph;
use crate::sheaf_ops::{
    build_fused_s0_blocks, build_fused_sheaf_blocks, build_fused_smoother_blocks,
    compute_inv_sqrt_deg, compute_rg_coarse_gain, eval_edge_mlp_cpu, eval_spd_heads_cpu,
    extract_edge_features_17, extract_node_features_15, is_directional_vector_edge,
    SurrogateOpWeights,
};
use crate::sheaf_rg::{build_amg_hierarchy, AmgHierarchy, AmgLevel};
use crate::weights::{sigmoid_f32, GeodeWeights, SheafWeights};
use kerf_sim::accel::{MeshStepProblem, PhysicsGraph};
use std::sync::Arc;

/// Strictly residual-free prepared Level-0 operator state shared between CPU and GPU paths.
#[derive(Clone, Debug)]
pub(crate) struct GeodePreparedOp {
    pub hierarchy: AmgHierarchy,
    pub rigid_pairs: Option<Vec<[u32; 2]>>,
    pub r6_inv_sqrt: Option<Vec<[f32; 36]>>,
    pub nullspace_zero_mean: Option<Vec<bool>>,
    pub external_6dof: bool,
    pub edge_feats_0: Vec<f32>,
    pub inv_sqrt_deg_0: Vec<f32>,
    pub node_feats_0: Vec<f32>,
}

/// Build the full Adaptive-RG Galerkin hierarchy and strictly residual-free Level-0 MLP inputs.
pub(crate) fn prepare_operator_from_internal_graph(
    weights: &GeodeWeights,
    graph: &InternalGraph,
) -> GeodePreparedOp {
    let cfg = &weights.cfg;
    let hierarchy = build_amg_hierarchy(graph, cfg);
    let lvl0 = &hierarchy.levels[0];
    let n0 = lvl0.num_nodes;

    let r6_inv_sqrt = if hierarchy.gauge_map.is_none()
        && let Some(dr6) = &graph.d_rigid6
    {
        Some(
            dr6.iter()
                .map(|blk| sym_sqrt_and_inv_sqrt_6x6(blk, 1e-8).1)
                .collect::<Vec<_>>(),
        )
    } else {
        None
    };

    let inv_sqrt_deg_0 = compute_inv_sqrt_deg(lvl0);
    let edge_feats_0 = extract_edge_features_17(lvl0, 0.0);
    let node_feats_0 = extract_node_features_15(lvl0, 0.0, n0);

    GeodePreparedOp {
        hierarchy,
        rigid_pairs: graph.rigid_pairs.clone(),
        r6_inv_sqrt,
        nullspace_zero_mean: graph.nullspace_zero_mean.clone(),
        external_6dof: graph.external_6dof,
        edge_feats_0,
        inv_sqrt_deg_0,
        node_feats_0,
    }
}

pub(crate) fn prepare_operator_from_mesh_step(
    weights: &GeodeWeights,
    problem: &MeshStepProblem<'_>,
) -> GeodePreparedOp {
    let graph = InternalGraph::from_mesh_step(problem);
    prepare_operator_from_internal_graph(weights, &graph)
}

pub(crate) fn prepare_operator_from_physics_graph(
    weights: &GeodeWeights,
    graph: &PhysicsGraph,
) -> GeodePreparedOp {
    let internal = InternalGraph::from_physics_graph(graph, weights.cfg.use_true_sheaf);
    prepare_operator_from_internal_graph(weights, &internal)
}

struct DecodedSpdHeads {
    omega_pol: Vec<f32>,
    omega_rot: Vec<f32>,
    omega_mass: Vec<f32>,
    scale_pol: Vec<f32>,
    scale_rot: Vec<f32>,
}

fn decode_spd_heads(weights: &GeodeWeights, raw_spd: &[f32], num_nodes: usize) -> DecodedSpdHeads {
    let omega_min = weights.cfg.spd_floor;
    let omega_span = (weights.cfg.omega_max - omega_min).max(0.05);
    let mut omega_pol = Vec::with_capacity(num_nodes);
    let mut omega_rot = Vec::with_capacity(num_nodes);
    let mut omega_mass = Vec::with_capacity(num_nodes);
    let mut scale_pol = Vec::with_capacity(num_nodes);
    let mut scale_rot = Vec::with_capacity(num_nodes);
    for i in 0..num_nodes {
        let row = &raw_spd[i * GEODE_SPD_OUT_CHANNELS..(i + 1) * GEODE_SPD_OUT_CHANNELS];
        omega_pol.push(omega_min + omega_span * sigmoid_f32(row[0]));
        omega_rot.push(omega_min + omega_span * sigmoid_f32(row[1]));
        omega_mass.push(omega_min + omega_span * sigmoid_f32(row[2]));
        scale_pol.push((GEODE_SCALE_DELTA_MAX * row[3].tanh()).exp());
        scale_rot.push((GEODE_SCALE_DELTA_MAX * row[4].tanh()).exp());
    }
    DecodedSpdHeads {
        omega_pol,
        omega_rot,
        omega_mass,
        scale_pol,
        scale_rot,
    }
}

/// Track 12: Assemble dense FP64 coarsest matrix over FREE nodes
/// $\hat{A}_L(\theta) + \varepsilon_L P_{\text{act}} + (I - P_{\text{act}})$
/// and return its lower-triangular Cholesky factor `L` (matching `_assemble_coarsest_chol`).
fn assemble_coarsest_chol(
    level: &AmgLevel,
    free_idx: &[usize],
    w: &SurrogateOpWeights<'_>,
    eps_l: f64,
) -> Option<Vec<f64>> {
    let n_f = free_idx.len();
    let d = level.dof_dim;
    let dd = d * d;
    let m_f = n_f * d;
    if n_f == 0 || m_f > 96 {
        return None;
    }

    let mut a_mat = vec![0.0f64; m_f * m_f];
    for (fi, &node) in free_idx.iter().enumerate() {
        let p_blk = level.block(&level.p_active, node);
        let m_blk = level.block(&level.m_tilde, node);
        for r in 0..d {
            for c in 0..d {
                let prc = f64::from(p_blk[r * d + c]);
                let mrc = f64::from(m_blk[r * d + c]);
                let eye = if r == c { 1.0 } else { 0.0 };
                a_mat[(fi * d + r) * m_f + (fi * d + c)] = mrc + eps_l * prc + (eye - prc);
            }
        }
    }

    if !level.edges.is_empty() && level.edge_w_sqrt_hat.len() == level.edges.len() * dd {
        let mut node_to_f = vec![usize::MAX; level.num_nodes];
        for (fi, &node) in free_idx.iter().enumerate() {
            node_to_f[node] = fi;
        }
        let use_j = w.use_true_sheaf && level.j_src.is_some() && level.j_dst.is_some();
        let (mut w_sh, mut m_e, mut tmp, mut w_eff) =
            ([0.0f64; 36], [0.0f64; 36], [0.0f64; 36], [0.0f64; 36]);
        let (mut j_wu, mut j_wv, mut j_tmp, mut d_inv64) =
            ([0.0f64; 36], [0.0f64; 36], [0.0f64; 36], [0.0f64; 36]);

        let add_block = |a_mat: &mut [f64],
                         fa: usize,
                         fb: usize,
                         ja: &[f64],
                         jb: &[f64],
                         we: &[f64],
                         sign: f64| {
            let mut wb = [0.0f64; 36];
            mat_d_mul_into_f64(we, jb, d, &mut wb[..dd]);
            for r in 0..d {
                for c in 0..d {
                    let mut acc = 0.0f64;
                    for k in 0..d {
                        acc += ja[k * d + r] * wb[k * d + c];
                    }
                    a_mat[(fa * d + r) * m_f + (fb * d + c)] += sign * acc;
                }
            }
        };

        for (ei, e) in level.edges.iter().enumerate() {
            let (su, sv) = (e.src as usize, e.dst as usize);
            let (fu, fv) = (node_to_f[su], node_to_f[sv]);
            if fu == usize::MAX && fv == usize::MAX {
                continue;
            }
            for k in 0..dd {
                w_sh[k] = f64::from(level.edge_w_sqrt_hat[ei * dd + k]);
            }
            m_e.fill(0.0);
            let is_spatial = is_directional_vector_edge(level, e);
            let (wp, wt, wr) = (
                f64::from(w.w_par[ei]),
                f64::from(w.w_perp[ei]),
                f64::from(w.w_rot[ei]),
            );
            if w.use_aniso && is_spatial {
                let eh = [
                    f64::from(e.edge_dir[0]),
                    f64::from(e.edge_dir[1]),
                    f64::from(e.edge_dir[2]),
                ];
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
            mat_d_mul_into_f64(&m_e[..dd], &w_sh[..dd], d, &mut tmp[..dd]);
            mat_d_mul_into_f64(&w_sh[..dd], &tmp[..dd], d, &mut w_eff[..dd]);

            for k in 0..dd {
                d_inv64[k] = f64::from(level.d_inv_sqrt[su * dd + k]);
            }
            if use_j {
                let js = &level.j_src.as_deref().unwrap()[ei * dd..(ei + 1) * dd];
                for k in 0..dd {
                    j_tmp[k] = f64::from(js[k]);
                }
                mat_d_mul_into_f64(&j_tmp[..dd], &d_inv64[..dd], d, &mut j_wu[..dd]);
            } else {
                j_wu[..dd].copy_from_slice(&d_inv64[..dd]);
            }

            for k in 0..dd {
                d_inv64[k] = f64::from(level.d_inv_sqrt[sv * dd + k]);
            }
            if use_j {
                let jd = &level.j_dst.as_deref().unwrap()[ei * dd..(ei + 1) * dd];
                for k in 0..dd {
                    j_tmp[k] = f64::from(jd[k]);
                }
                mat_d_mul_into_f64(&j_tmp[..dd], &d_inv64[..dd], d, &mut j_wv[..dd]);
            } else {
                j_wv[..dd].copy_from_slice(&d_inv64[..dd]);
            }

            if fu != usize::MAX {
                add_block(
                    &mut a_mat,
                    fu,
                    fu,
                    &j_wu[..dd],
                    &j_wu[..dd],
                    &w_eff[..dd],
                    1.0,
                );
            }
            if fv != usize::MAX {
                add_block(
                    &mut a_mat,
                    fv,
                    fv,
                    &j_wv[..dd],
                    &j_wv[..dd],
                    &w_eff[..dd],
                    1.0,
                );
            }
            if fu != usize::MAX && fv != usize::MAX {
                add_block(
                    &mut a_mat,
                    fu,
                    fv,
                    &j_wu[..dd],
                    &j_wv[..dd],
                    &w_eff[..dd],
                    -1.0,
                );
                add_block(
                    &mut a_mat,
                    fv,
                    fu,
                    &j_wv[..dd],
                    &j_wu[..dd],
                    &w_eff[..dd],
                    -1.0,
                );
            }
        }
    }

    // Exact rank-1 constant-mode pinning for closed-Neumann scalar domains (nullspace_zero_mean):
    // pins ker(L_hat) = span(D^{1/2} 1) to eigenvalue 1.0 without altering ANY physical zero-mean mode!
    if let Some(zm) = level.nullspace_zero_mean.as_deref() {
        let mut zm_entries: Vec<(usize, f64)> = Vec::new();
        let mut norm_sq = 0.0f64;
        let mut max_m = 0.0f32;
        for (fi, &node) in free_idx.iter().enumerate() {
            if zm.get(node).copied().unwrap_or(false)
                && level.fiber_kind[node] == crate::generated::GEODE_FIBER_SCALAR_FIELD
            {
                let v = f64::from(level.block(&level.d_sqrt, node)[0]);
                zm_entries.push((fi * d, v));
                norm_sq += v * v;
                max_m = max_m.max(level.block(&level.m_tilde, node)[0].abs());
            }
        }
        if !zm_entries.is_empty() && max_m < 1e-8 && norm_sq > 1e-24 {
            let inv_nsq = 1.0 / norm_sq;
            for &(r, vr) in &zm_entries {
                for &(c, vc) in &zm_entries {
                    a_mat[r * m_f + c] += vr * vc * inv_nsq;
                }
            }
        }
    }

    for r in 0..m_f {
        for c in (r + 1)..m_f {
            let sym = 0.5 * (a_mat[r * m_f + c] + a_mat[c * m_f + r]);
            a_mat[r * m_f + c] = sym;
            a_mat[c * m_f + r] = sym;
        }
    }
    cholesky_factor_f64(&a_mat, m_f).or_else(|| {
        for i in 0..m_f {
            a_mat[i * m_f + i] += 1e-6;
        }
        cholesky_factor_f64(&a_mat, m_f)
    })
}

struct LevelBuildInputs<'a> {
    lvl_idx: usize,
    n_lvls: usize,
    w_par: &'a [f32],
    w_perp: &'a [f32],
    w_rot: &'a [f32],
    w_prol: &'a [f32],
    inv_d: &'a [f32],
    coarse_gain: f32,
}

fn maybe_build_coarsest_chol(
    weights: &GeodeWeights,
    sheaf: &SheafWeights,
    lvl: &AmgLevel,
    inp: &LevelBuildInputs<'_>,
) -> (Option<Vec<f64>>, Option<Vec<usize>>) {
    let cfg = &weights.cfg;
    let is_coarsest = (inp.lvl_idx + 1 == inp.n_lvls) && cfg.use_multigrid;
    if !(is_coarsest && cfg.use_coarsest_direct_solve && cfg.use_true_sheaf) {
        return (None, None);
    }
    let free_idx: Vec<usize> = lvl
        .free_mask
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| f.then_some(i))
        .collect();
    if free_idx.is_empty() || free_idx.len() * lvl.dof_dim > 96 {
        return (None, None);
    }
    let eps_l = GEODE_COARSEST_REG_FLOOR
        + GEODE_COARSEST_REG_SPAN * f64::from(sigmoid_f32(sheaf.coarsest_reg_logit));
    let w = SurrogateOpWeights {
        w_par: inp.w_par,
        w_perp: inp.w_perp,
        w_rot: inp.w_rot,
        inv_sqrt_deg: &[],
        use_aniso: cfg.use_anisotropic_edge,
        use_true_sheaf: cfg.use_true_sheaf,
        include_mass: true,
    };
    match assemble_coarsest_chol(lvl, &free_idx, &w, eps_l) {
        Some(chol) => (Some(chol), Some(free_idx)),
        None => (None, None),
    }
}

fn build_level_op_cache(
    weights: &GeodeWeights,
    sheaf: &SheafWeights,
    lvl: AmgLevel,
    dec: DecodedSpdHeads,
    inp: LevelBuildInputs<'_>,
) -> LevelOpCache {
    let cfg = &weights.cfg;
    let is_coarsest = (inp.lvl_idx + 1 == inp.n_lvls) || !cfg.use_multigrid;
    let (chol, fidx) = maybe_build_coarsest_chol(weights, sheaf, &lvl, &inp);
    let need_ops = !(is_coarsest && chol.is_some());
    let edge_pairs: Vec<(u32, u32)> = if need_ops {
        lvl.edges.iter().map(|e| (e.src, e.dst)).collect()
    } else {
        Vec::new()
    };
    let surrogate = |include_mass| SurrogateOpWeights {
        w_par: inp.w_par,
        w_perp: inp.w_perp,
        w_rot: inp.w_rot,
        inv_sqrt_deg: inp.inv_d,
        use_aniso: cfg.use_anisotropic_edge,
        use_true_sheaf: cfg.use_true_sheaf,
        include_mass,
    };
    // None of these reads another.
    let smoothers = || {
        let s0 =
            (inp.lvl_idx == 0).then(|| build_fused_s0_blocks(&lvl, &dec.scale_pol, &dec.scale_rot));
        let w = need_ops.then(|| {
            build_fused_smoother_blocks(
                &lvl,
                &dec.omega_pol,
                &dec.omega_rot,
                &dec.omega_mass,
                cfg.use_phi_gating,
            )
        });
        (s0.unwrap_or_default(), w.unwrap_or_default())
    };
    let whole = || {
        if need_ops {
            build_fused_sheaf_blocks(&lvl, &surrogate(true), false)
        } else {
            Default::default()
        }
    };
    let massless = || {
        if need_ops && !cfg.use_multiplicative_vcycle && !is_coarsest {
            build_fused_sheaf_blocks(&lvl, &surrogate(false), false).0
        } else {
            Default::default()
        }
    };
    let prolongator = || {
        let smoothed = !is_coarsest && cfg.use_smoothed_prolongation && !lvl.edges.is_empty();
        let weights = SurrogateOpWeights {
            w_par: inp.w_prol,
            w_perp: inp.w_prol,
            w_rot: inp.w_prol,
            use_aniso: false,
            ..surrogate(false)
        };
        if smoothed {
            build_fused_sheaf_blocks(&lvl, &weights, true)
        } else {
            Default::default()
        }
    };
    let (((s0_fused, w_fused), l_diag), ((a_diag, a_off), (prol_diag, prol_off))) = rayon::join(
        || rayon::join(smoothers, massless),
        || rayon::join(whole, prolongator),
    );
    LevelOpCache {
        level: lvl,
        edge_pairs,
        w_fused,
        s0_fused,
        a_diag,
        a_off,
        l_diag,
        prol_diag,
        prol_off,
        coarse_gain: inp.coarse_gain,
        coarsest_chol: chol,
        coarsest_free_idx: fidx,
    }
}

/// Finish assembling [`GeodeLinearOperator`] from Level-0 edge weights `(w_par, w_perp, w_rot,
/// w_prol)` and Level-0 residual-free `spd_raw` (`N * 5`) plus coarse RG levels `1..L`.
pub(crate) fn finish_operator_with_level0(
    weights: &Arc<GeodeWeights>,
    sheaf: &SheafWeights,
    prep: GeodePreparedOp,
    lvl0_edge_w: (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>),
    lvl0_spd_raw: &[f32],
) -> GeodeLinearOperator {
    let n_lvls = prep.hierarchy.levels.len();
    if n_lvls == 0 {
        return GeodeLinearOperator {
            weights: Arc::clone(weights),
            caches: Vec::new(),
            scalar_fast: None,
            gauge_map: prep.hierarchy.gauge_map,
            rigid_pairs: prep.rigid_pairs,
            r6_inv_sqrt: prep.r6_inv_sqrt,
            nullspace_zero_mean: prep.nullspace_zero_mean,
            external_6dof: prep.external_6dof,
        };
    }

    let n0 = prep.hierarchy.levels[0].num_nodes;
    let mut caches = Vec::with_capacity(n_lvls);
    let levels = prep.hierarchy.levels;

    // Precompute RG coarse gains before moving levels into caches
    let mut coarse_gains = vec![0.0f32; n_lvls];
    if weights.cfg.use_multigrid {
        for l in 0..n_lvls.saturating_sub(1) {
            let lvl_frac = l as f32 / (n_lvls.saturating_sub(1).max(1) as f32);
            let mean_stiff = levels[l].stiff_ratio.iter().copied().sum::<f32>()
                / levels[l].num_nodes.max(1) as f32;
            coarse_gains[l] = compute_rg_coarse_gain(
                weights,
                sheaf,
                l,
                lvl_frac,
                levels[l].num_nodes,
                &levels[l + 1],
                mean_stiff,
            );
        }
    }

    let mut lvl_iter = levels.into_iter();
    let lvl0 = lvl_iter.next().unwrap();
    let dec0 = decode_spd_heads(weights, lvl0_spd_raw, n0);
    caches.push(build_level_op_cache(
        weights,
        sheaf,
        lvl0,
        dec0,
        LevelBuildInputs {
            lvl_idx: 0,
            n_lvls,
            w_par: &lvl0_edge_w.0,
            w_perp: &lvl0_edge_w.1,
            w_rot: &lvl0_edge_w.2,
            w_prol: &lvl0_edge_w.3,
            inv_d: &prep.inv_sqrt_deg_0,
            coarse_gain: coarse_gains[0],
        },
    ));

    for (idx_off, lvl) in lvl_iter.enumerate() {
        let l = idx_off + 1;
        let lvl_frac = l as f32 / (n_lvls.saturating_sub(1).max(1) as f32);
        let inv_d = compute_inv_sqrt_deg(&lvl);
        let e_feats = extract_edge_features_17(&lvl, lvl_frac);
        let (w_par, w_perp, w_rot, w_prol) =
            eval_edge_mlp_cpu(weights, sheaf, &e_feats, lvl.edges.len());
        let n_feats = extract_node_features_15(&lvl, lvl_frac, n0);
        let raw_spd = eval_spd_heads_cpu(weights, sheaf, &n_feats, lvl.num_nodes);
        let dec = decode_spd_heads(weights, &raw_spd, lvl.num_nodes);
        caches.push(build_level_op_cache(
            weights,
            sheaf,
            lvl,
            dec,
            LevelBuildInputs {
                lvl_idx: l,
                n_lvls,
                w_par: &w_par,
                w_perp: &w_perp,
                w_rot: &w_rot,
                w_prol: &w_prol,
                inv_d: &inv_d,
                coarse_gain: coarse_gains[l],
            },
        ));
    }

    let scalar_fast = if prep.hierarchy.gauge_map.is_none()
        && prep.rigid_pairs.is_none()
        && !prep.external_6dof
    {
        crate::operator::ScalarFastOperator::try_from_caches(&caches)
    } else {
        None
    };

    GeodeLinearOperator {
        weights: Arc::clone(weights),
        caches,
        scalar_fast,
        gauge_map: prep.hierarchy.gauge_map,
        rigid_pairs: prep.rigid_pairs,
        r6_inv_sqrt: prep.r6_inv_sqrt,
        nullspace_zero_mean: prep.nullspace_zero_mean,
        external_6dof: prep.external_6dof,
    }
}

pub(crate) fn build_operator_cpu(
    weights: &Arc<GeodeWeights>,
    sheaf: &SheafWeights,
    prep: GeodePreparedOp,
) -> GeodeLinearOperator {
    let n_edges = prep.hierarchy.levels[0].edges.len();
    let n_nodes = prep.hierarchy.levels[0].num_nodes;
    let edge_w = eval_edge_mlp_cpu(weights, sheaf, &prep.edge_feats_0, n_edges);
    let spd_raw = eval_spd_heads_cpu(weights, sheaf, &prep.node_feats_0, n_nodes);
    finish_operator_with_level0(weights, sheaf, prep, edge_w, &spd_raw)
}
