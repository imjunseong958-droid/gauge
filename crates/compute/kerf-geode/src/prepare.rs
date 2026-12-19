//! Level-0 preparation, head decoding, and multi-level operator assembly shared by CPU & GPU paths.

use crate::math::{dot6, mat_d_mul_vec6, robust_scale, sym_sqrt_and_inv_sqrt_6x6};
use crate::operator::{GeodeLinearOperator, LevelOpCache};
use crate::sheaf_graph::InternalGraph;
use crate::sheaf_ops::{
    anisotropic_neighbor_summary, compute_rg_coarse_gain, compute_sheaf_edge_normalization,
    eval_edge_mlp_cpu, eval_node_heads_cpu, extract_edge_features_17, extract_node_inputs_26,
    LevelNodeSignals,
};
use crate::sheaf_rg::{build_amg_hierarchy, restrict_vec, AmgHierarchy, AmgLevel};
use crate::weights::{softplus_f32, GeodeWeights};
use kerf_sim::accel::{
    MeshStepProblem, PhysicsGraph, SimSolveError, SimSolveResult, VariationalStepMemory,
};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct GeodePreparedStep {
    pub hierarchy: AmgHierarchy,
    pub g_lvls: Vec<Vec<[f32; 6]>>,
    pub s1_lvls: Vec<Vec<[f32; 6]>>,
    pub s2_lvls: Vec<Vec<[f32; 6]>>,
    pub y_lvls: Vec<Vec<[f32; 6]>>,
    pub rt_lvls: Vec<Vec<[f32; 6]>>,
    pub tr_lvls: Vec<Vec<f32>>,
    pub rigid_pairs: Option<Vec<[u32; 2]>>,
    pub r6_inv_sqrt: Option<Vec<[f32; 36]>>,
    pub nullspace_zero_mean: Option<Vec<bool>>,
    pub external_6dof: bool,
    pub s_rob: f32,
    pub iteration: usize,
    pub edge_feats_0: Vec<f32>,
    pub edge_k_norm_0: Vec<f32>,
    pub inv_sqrt_deg_0: Vec<f32>,
    pub node_inputs_0: Vec<f32>,
    pub u_basis_0: Vec<[[f32; 6]; 4]>,
    pub has_trunc_0: Vec<f32>,
    pub g_hats_0: Vec<[f32; 6]>,
}

pub(crate) type HistorySlices<'a> = (&'a [&'a [f32]], &'a [&'a [f32]], &'a [&'a [f32]]);

/// Build the full Track 7A/7B/8 AMG hierarchy and Level-0 MLP input buffers from `graph`.
pub(crate) fn prepare_from_internal_graph(
    weights: &GeodeWeights,
    graph: &InternalGraph,
    g_phys_lin: &[[f32; 3]],
    g_phys_ang: Option<&[[f32; 3]]>,
    memory: Option<&VariationalStepMemory>,
    hist: HistorySlices<'_>,
    iteration: usize,
) -> GeodePreparedStep {
    let cfg = &weights.cfg;
    let hierarchy = build_amg_hierarchy(graph, cfg);
    let lvl0 = &hierarchy.levels[0];
    let n0 = lvl0.num_nodes;
    let d0 = lvl0.dof_dim;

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

    let mut g_eff_lin = g_phys_lin.to_vec();
    if let Some(zm) = &graph.nullspace_zero_mean {
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        for (i, (&z, &f)) in zm.iter().zip(&graph.free_mask).enumerate() {
            if z && f && i < g_eff_lin.len() {
                sum += f64::from(g_eff_lin[i][0]);
                cnt += 1;
            }
        }
        if cnt > 0 {
            let mean = (sum / cnt as f64) as f32;
            for (i, (&z, &f)) in zm.iter().zip(&graph.free_mask).enumerate() {
                if z && f && i < g_eff_lin.len() {
                    g_eff_lin[i][0] -= mean;
                }
            }
        }
    }

    let g_tilde0: Vec<[f32; 6]> = if let Some(gm) = &hierarchy.gauge_map {
        let gg = gm.pack_force(&g_eff_lin);
        (0..n0)
            .map(|i| mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 6, gg[i]))
            .collect()
    } else if d0 == 6 {
        (0..n0)
            .map(|i| {
                let gl = g_eff_lin.get(i).copied().unwrap_or([0.0; 3]);
                let ga = g_phys_ang
                    .and_then(|a| a.get(i).copied())
                    .unwrap_or([0.0; 3]);
                mat_d_mul_vec6(
                    lvl0.block(&lvl0.d_inv_sqrt, i),
                    6,
                    [gl[0], gl[1], gl[2], ga[0], ga[1], ga[2]],
                )
            })
            .collect()
    } else {
        let mut gt: Vec<[f32; 6]> = (0..n0)
            .map(|i| {
                let gl = g_eff_lin.get(i).copied().unwrap_or([0.0; 3]);
                mat_d_mul_vec6(
                    lvl0.block(&lvl0.d_inv_sqrt, i),
                    3,
                    [gl[0], gl[1], gl[2], 0.0, 0.0, 0.0],
                )
            })
            .collect();
        if let (Some(pairs), Some(r6i)) = (&graph.rigid_pairs, &r6_inv_sqrt) {
            for (&[li, ai], blk) in pairs.iter().zip(r6i) {
                let (l, a) = (li as usize, ai as usize);
                if l < g_eff_lin.len() && a < g_eff_lin.len() {
                    let v6 = [
                        g_eff_lin[l][0],
                        g_eff_lin[l][1],
                        g_eff_lin[l][2],
                        g_eff_lin[a][0],
                        g_eff_lin[a][1],
                        g_eff_lin[a][2],
                    ];
                    let t6 = mat_d_mul_vec6(blk, 6, v6);
                    gt[l] = [t6[0], t6[1], t6[2], 0.0, 0.0, 0.0];
                    gt[a] = [t6[3], t6[4], t6[5], 0.0, 0.0, 0.0];
                }
            }
        }
        gt
    };

    let norms0: Vec<f32> = g_tilde0.iter().map(|g| dot6(*g, *g).sqrt()).collect();
    let s_rob = robust_scale(&norms0, 1e-12);

    let (grad_hist, delta_hist, prop_hist) = hist;
    let whiten_disp_slice = |sl: &[f32]| -> Vec<[f32; 6]> {
        if d0 != 3 || sl.len() != n0 * 3 {
            return vec![[0.0; 6]; n0];
        }
        (0..n0)
            .map(|i| {
                let v = [sl[i * 3], sl[i * 3 + 1], sl[i * 3 + 2], 0.0, 0.0, 0.0];
                mat_d_mul_vec6(lvl0.block(&lvl0.d_sqrt, i), 3, v)
            })
            .collect()
    };
    let s1_0 = delta_hist
        .last()
        .map(|s| whiten_disp_slice(s))
        .unwrap_or_else(|| vec![[0.0; 6]; n0]);
    let s2_0 = delta_hist
        .len()
        .checked_sub(2)
        .map(|idx| whiten_disp_slice(delta_hist[idx]))
        .unwrap_or_else(|| vec![[0.0; 6]; n0]);
    let y_0 = if let Some(prev_g) = grad_hist.last()
        && d0 == 3
        && prev_g.len() == n0 * 3
    {
        (0..n0)
            .map(|i| {
                let pg = mat_d_mul_vec6(
                    lvl0.block(&lvl0.d_inv_sqrt, i),
                    3,
                    [
                        prev_g[i * 3],
                        prev_g[i * 3 + 1],
                        prev_g[i * 3 + 2],
                        0.0,
                        0.0,
                        0.0,
                    ],
                );
                [
                    g_tilde0[i][0] - pg[0],
                    g_tilde0[i][1] - pg[1],
                    g_tilde0[i][2] - pg[2],
                    0.0,
                    0.0,
                    0.0,
                ]
            })
            .collect()
    } else {
        vec![[0.0; 6]; n0]
    };
    let (mut rt_0, mut tr_0) = (vec![[0.0f32; 6]; n0], vec![0.0f32; n0]);
    if let (Some(dp), Some(da)) = (prop_hist.last(), delta_hist.last())
        && d0 == 3
        && dp.len() == n0 * 3
        && da.len() == n0 * 3
    {
        for i in 0..n0 {
            let p3 = [dp[i * 3], dp[i * 3 + 1], dp[i * 3 + 2]];
            let r3 = [
                p3[0] - da[i * 3],
                p3[1] - da[i * 3 + 1],
                p3[2] - da[i * 3 + 2],
            ];
            let pn = (p3[0] * p3[0] + p3[1] * p3[1] + p3[2] * p3[2]).sqrt();
            let rn = (r3[0] * r3[0] + r3[1] * r3[1] + r3[2] * r3[2]).sqrt();
            tr_0[i] = (rn / (pn + 1e-12)).clamp(0.0, 1.0);
            rt_0[i] = mat_d_mul_vec6(
                lvl0.block(&lvl0.d_sqrt, i),
                3,
                [r3[0], r3[1], r3[2], 0.0, 0.0, 0.0],
            );
        }
    }

    let n_lvls = hierarchy.levels.len();
    let mut g_lvls = Vec::with_capacity(n_lvls);
    let mut s1_lvls = Vec::with_capacity(n_lvls);
    let mut s2_lvls = Vec::with_capacity(n_lvls);
    let mut y_lvls = Vec::with_capacity(n_lvls);
    let mut rt_lvls = Vec::with_capacity(n_lvls);
    let mut tr_lvls = Vec::with_capacity(n_lvls);
    g_lvls.push(g_tilde0);
    s1_lvls.push(s1_0);
    s2_lvls.push(s2_0);
    y_lvls.push(y_0);
    rt_lvls.push(rt_0);
    tr_lvls.push(tr_0);
    for l in 1..n_lvls {
        let lvl = &hierarchy.levels[l];
        g_lvls.push(restrict_vec(&g_lvls[l - 1], lvl));
        s1_lvls.push(restrict_vec(&s1_lvls[l - 1], lvl));
        s2_lvls.push(restrict_vec(&s2_lvls[l - 1], lvl));
        y_lvls.push(restrict_vec(&y_lvls[l - 1], lvl));
        rt_lvls.push(restrict_vec(&rt_lvls[l - 1], lvl));
        let mut tr_c = vec![0.0f32; lvl.num_nodes];
        let mut cnt = vec![0.0f32; lvl.num_nodes];
        if let Some(f2c) = &lvl.fine_to_coarse {
            for (i, &c_u32) in f2c.iter().enumerate() {
                let c = c_u32 as usize;
                tr_c[c] += tr_lvls[l - 1][i];
                cnt[c] += 1.0;
            }
        }
        for c in 0..lvl.num_nodes {
            tr_c[c] /= cnt[c].max(1.0);
        }
        tr_lvls.push(tr_c);
    }

    let (edge_k_norm_0, edge_norm_scale_0, inv_sqrt_deg_0) =
        compute_sheaf_edge_normalization(lvl0, cfg.use_true_sheaf);
    let edge_feats_0 = extract_edge_features_17(lvl0, &g_lvls[0], &edge_norm_scale_0, s_rob, 0.0);
    let (g_nbr_par_0, g_nbr_perp_0) = anisotropic_neighbor_summary(
        &g_lvls[0],
        lvl0,
        &edge_k_norm_0,
        &inv_sqrt_deg_0,
        cfg.use_anisotropic_edge,
        cfg.use_true_sheaf,
    );
    let mem_prev_0 = memory
        .and_then(|m| m.level_states.first())
        .map(Vec::as_slice);
    let node_data_0 = extract_node_inputs_26(
        lvl0,
        cfg,
        &LevelNodeSignals {
            g_tilde: &g_lvls[0],
            s1_tilde: &s1_lvls[0],
            s2_tilde: &s2_lvls[0],
            y_tilde: &y_lvls[0],
            rt_tilde: &rt_lvls[0],
            tr_ratio: &tr_lvls[0],
            g_nbr_par: &g_nbr_par_0,
            g_nbr_perp: &g_nbr_perp_0,
            mem_prev: mem_prev_0,
            s_rob,
            iteration,
            lvl_frac: 0.0,
            n_level0: n0,
        },
    );

    GeodePreparedStep {
        hierarchy,
        g_lvls,
        s1_lvls,
        s2_lvls,
        y_lvls,
        rt_lvls,
        tr_lvls,
        rigid_pairs: graph.rigid_pairs.clone(),
        r6_inv_sqrt,
        nullspace_zero_mean: graph.nullspace_zero_mean.clone(),
        external_6dof: graph.external_6dof,
        s_rob,
        iteration,
        edge_feats_0,
        edge_k_norm_0,
        inv_sqrt_deg_0,
        node_inputs_0: node_data_0.inputs,
        u_basis_0: node_data_0.u_basis,
        has_trunc_0: node_data_0.has_trunc,
        g_hats_0: node_data_0.g_hats,
    }
}

pub(crate) fn prepare_from_mesh_step(
    weights: &GeodeWeights,
    problem: &MeshStepProblem<'_>,
    memory: &VariationalStepMemory,
) -> GeodePreparedStep {
    let graph = InternalGraph::from_mesh_step(problem);
    let n = graph.num_nodes;
    let g_lin: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            [
                problem.grad[i * 3],
                problem.grad[i * 3 + 1],
                problem.grad[i * 3 + 2],
            ]
        })
        .collect();
    prepare_from_internal_graph(
        weights,
        &graph,
        &g_lin,
        None,
        Some(memory),
        (
            problem.grad_history,
            problem.delta_history,
            problem.proposed_delta_history,
        ),
        problem.iteration,
    )
}

pub(crate) fn prepare_from_physics_graph(
    weights: &GeodeWeights,
    graph: &PhysicsGraph,
    g_phys: &[[f32; 3]],
    g_ang: Option<&[[f32; 3]]>,
) -> GeodePreparedStep {
    let internal = InternalGraph::from_physics_graph(graph, weights.cfg.use_true_sheaf);
    prepare_from_internal_graph(weights, &internal, g_phys, g_ang, None, (&[], &[], &[]), 0)
}

struct DecodeLevelArgs<'a> {
    lvl_idx: usize,
    raw_heads: &'a [f32],
    has_trunc: &'a [f32],
    g_tilde: &'a [[f32; 6]],
    s1_tilde: &'a [[f32; 6]],
    s2_tilde: &'a [[f32; 6]],
    rt_tilde: &'a [[f32; 6]],
    g_hats: &'a [[f32; 6]],
    s_rob: f32,
    dof_dim: usize,
}

struct DecodedNodeHeads {
    c_diag0_pol: Vec<f32>,
    c_diag0_rot: Vec<f32>,
    c_smooth0: Vec<f32>,
    c_rank: Vec<[f32; 4]>,
    d_mom: Option<Vec<[f32; 6]>>,
    mem_new: Option<Vec<f32>>,
}

fn decode_node_heads(weights: &GeodeWeights, args: &DecodeLevelArgs<'_>) -> DecodedNodeHeads {
    let n = args.g_tilde.len();
    let dm = weights.cfg.effective_mem_dim();
    let stride = 10 + dm;
    let mut c_diag0_pol = Vec::with_capacity(n);
    let mut c_diag0_rot = Vec::with_capacity(n);
    let mut c_smooth0 = Vec::with_capacity(n);
    let mut c_rank = Vec::with_capacity(n);
    let mut mem_new = (dm > 0).then(|| Vec::with_capacity(n * dm));
    let mut d_mom =
        (args.lvl_idx == 0 && weights.has_momentum_head()).then(|| Vec::with_capacity(n));

    for i in 0..n {
        let row = &args.raw_heads[i * stride..(i + 1) * stride];
        c_diag0_pol.push(softplus_f32(row[0]) + 1e-4);
        c_smooth0.push(softplus_f32(row[1]));
        c_rank.push([
            softplus_f32(row[2]),
            softplus_f32(row[3]),
            softplus_f32(row[4]) * args.has_trunc[i],
            softplus_f32(row[5]),
        ]);
        c_diag0_rot.push(softplus_f32(row[6]) + 1e-4);
        if let Some(dm_vec) = d_mom.as_mut() {
            let b1 = 0.95 * row[7].tanh();
            let b2 = 0.50 * row[8].tanh();
            let b3 = 0.80 * row[9].tanh();
            let g = args.g_tilde[i];
            let gn = dot6(g, g).sqrt();
            let act = gn / (gn + 1e-8 * args.s_rob);
            let rt = if weights.cfg.use_r_trunc_feedback && args.has_trunc[i] > 0.0 {
                args.rt_tilde[i]
            } else {
                [0.0; 6]
            };
            let gh = args.g_hats[i];
            let rt_g = dot6(rt, gh);
            let mut m_i = [0.0f32; 6];
            for a in 0..args.dof_dim {
                let rt_perp = rt[a] - rt_g * gh[a];
                m_i[a] = act * (b1 * args.s1_tilde[i][a] + b2 * args.s2_tilde[i][a] + b3 * rt_perp);
            }
            dm_vec.push(m_i);
        }
        if let Some(mv) = mem_new.as_mut() {
            mv.extend_from_slice(&row[10..10 + dm]);
        }
    }
    DecodedNodeHeads {
        c_diag0_pol,
        c_diag0_rot,
        c_smooth0,
        c_rank,
        d_mom,
        mem_new,
    }
}

/// Finish assembling [`GeodeLinearOperator`] from Level-0 edge weights `(w_par, w_perp, w_rot, w_prol)`
/// and Level-0 `node_heads` (computed on either CPU or GPU) plus coarse RG levels `1..L`.
pub(crate) fn finish_operator_with_level0(
    weights: &Arc<GeodeWeights>,
    prep: GeodePreparedStep,
    lvl0_edge_w: (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>),
    lvl0_node_heads: &[f32],
    memory: Option<&mut VariationalStepMemory>,
) -> (GeodeLinearOperator, Vec<[f32; 6]>) {
    let n_lvls = prep.hierarchy.levels.len();
    let n0 = prep.hierarchy.levels[0].num_nodes;
    let d0 = prep.hierarchy.levels[0].dof_dim;
    let cfg = &weights.cfg;

    let mut caches = Vec::with_capacity(n_lvls);
    let mut new_mems: Vec<Vec<f32>> = Vec::with_capacity(n_lvls);

    // Level 0 from pre-evaluated CPU or GPU MLP outputs
    let dec0 = decode_node_heads(
        weights,
        &DecodeLevelArgs {
            lvl_idx: 0,
            raw_heads: lvl0_node_heads,
            has_trunc: &prep.has_trunc_0,
            g_tilde: &prep.g_lvls[0],
            s1_tilde: &prep.s1_lvls[0],
            s2_tilde: &prep.s2_lvls[0],
            rt_tilde: &prep.rt_lvls[0],
            g_hats: &prep.g_hats_0,
            s_rob: prep.s_rob,
            dof_dim: d0,
        },
    );
    if let Some(m) = dec0.mem_new {
        new_mems.push(m);
    }
    let cg0 = if n_lvls > 1 {
        let lvl0 = &prep.hierarchy.levels[0];
        let mean_stiff =
            lvl0.stiff_ratio.iter().copied().sum::<f32>() / lvl0.num_nodes.max(1) as f32;
        compute_rg_coarse_gain(
            weights,
            0,
            0.0,
            n0,
            prep.hierarchy.levels[1].num_nodes,
            mean_stiff,
        )
    } else {
        0.0
    };
    let mut lvl_iter = prep.hierarchy.levels.into_iter();
    let lvl0 = match lvl_iter.next() {
        Some(l) => l,
        None => {
            return (
                GeodeLinearOperator {
                    weights: Arc::clone(weights),
                    caches: Vec::new(),
                    gauge_map: prep.hierarchy.gauge_map,
                    rigid_pairs: prep.rigid_pairs,
                    r6_inv_sqrt: prep.r6_inv_sqrt,
                    nullspace_zero_mean: prep.nullspace_zero_mean,
                    external_6dof: prep.external_6dof,
                },
                Vec::new(),
            );
        }
    };
    caches.push(LevelOpCache {
        level: lvl0,
        edge_w_par: lvl0_edge_w.0,
        edge_w_perp: lvl0_edge_w.1,
        edge_w_rot: lvl0_edge_w.2,
        edge_w_prol: lvl0_edge_w.3,
        edge_k_norm: prep.edge_k_norm_0,
        inv_sqrt_deg: prep.inv_sqrt_deg_0,
        c_diag0_pol: dec0.c_diag0_pol,
        c_diag0_rot: dec0.c_diag0_rot,
        c_smooth0: dec0.c_smooth0,
        c_rank: dec0.c_rank,
        u_basis: prep.u_basis_0,
        coarse_gain: cg0,
        d_mom: dec0.d_mom,
    });

    let coarse_lvls: Vec<AmgLevel> = lvl_iter.collect();
    let prev_mem_slice = memory.as_ref().map(|m| m.level_states.as_slice());
    for (idx_off, lvl) in coarse_lvls.into_iter().enumerate() {
        let l = idx_off + 1;
        let lvl_frac = l as f32 / (n_lvls.saturating_sub(1).max(1) as f32);
        let (ek_norm, e_scale, inv_d) = compute_sheaf_edge_normalization(&lvl, cfg.use_true_sheaf);
        let e_feats =
            extract_edge_features_17(&lvl, &prep.g_lvls[l], &e_scale, prep.s_rob, lvl_frac);
        let (w_par, w_perp, w_rot, w_prol) = eval_edge_mlp_cpu(weights, &e_feats, lvl.edges.len());
        let (g_par, g_perp) = anisotropic_neighbor_summary(
            &prep.g_lvls[l],
            &lvl,
            &ek_norm,
            &inv_d,
            cfg.use_anisotropic_edge,
            cfg.use_true_sheaf,
        );
        let mp = prev_mem_slice.and_then(|s| s.get(l)).map(Vec::as_slice);
        let nd = extract_node_inputs_26(
            &lvl,
            cfg,
            &LevelNodeSignals {
                g_tilde: &prep.g_lvls[l],
                s1_tilde: &prep.s1_lvls[l],
                s2_tilde: &prep.s2_lvls[l],
                y_tilde: &prep.y_lvls[l],
                rt_tilde: &prep.rt_lvls[l],
                tr_ratio: &prep.tr_lvls[l],
                g_nbr_par: &g_par,
                g_nbr_perp: &g_perp,
                mem_prev: mp,
                s_rob: prep.s_rob,
                iteration: prep.iteration,
                lvl_frac,
                n_level0: n0,
            },
        );
        let raw_heads = eval_node_heads_cpu(weights, &nd.inputs, lvl.num_nodes);
        let dec = decode_node_heads(
            weights,
            &DecodeLevelArgs {
                lvl_idx: l,
                raw_heads: &raw_heads,
                has_trunc: &nd.has_trunc,
                g_tilde: &prep.g_lvls[l],
                s1_tilde: &prep.s1_lvls[l],
                s2_tilde: &prep.s2_lvls[l],
                rt_tilde: &prep.rt_lvls[l],
                g_hats: &nd.g_hats,
                s_rob: prep.s_rob,
                dof_dim: lvl.dof_dim,
            },
        );
        if let Some(m) = dec.mem_new {
            new_mems.push(m);
        }
        let cg = if l + 1 < n_lvls {
            let mean_stiff =
                lvl.stiff_ratio.iter().copied().sum::<f32>() / lvl.num_nodes.max(1) as f32;
            let n_next = prep.g_lvls[l + 1].len();
            compute_rg_coarse_gain(weights, l, lvl_frac, lvl.num_nodes, n_next, mean_stiff)
        } else {
            0.0
        };
        caches.push(LevelOpCache {
            level: lvl,
            edge_w_par: w_par,
            edge_w_perp: w_perp,
            edge_w_rot: w_rot,
            edge_w_prol: w_prol,
            edge_k_norm: ek_norm,
            inv_sqrt_deg: inv_d,
            c_diag0_pol: dec.c_diag0_pol,
            c_diag0_rot: dec.c_diag0_rot,
            c_smooth0: dec.c_smooth0,
            c_rank: dec.c_rank,
            u_basis: nd.u_basis,
            coarse_gain: cg,
            d_mom: None,
        });
    }

    if let Some(mem) = memory
        && !new_mems.is_empty()
    {
        mem.level_states = new_mems;
    }

    let g_tilde0 = prep.g_lvls.into_iter().next().unwrap_or_default();
    let op = GeodeLinearOperator {
        weights: Arc::clone(weights),
        caches,
        gauge_map: prep.hierarchy.gauge_map,
        rigid_pairs: prep.rigid_pairs,
        r6_inv_sqrt: prep.r6_inv_sqrt,
        nullspace_zero_mean: prep.nullspace_zero_mean,
        external_6dof: prep.external_6dof,
    };
    (op, g_tilde0)
}

/// Complete a direct strictly-descending step `dq_out` (with Lyapunov-guarded momentum head).
pub(crate) fn finish_step_with_level0(
    weights: &Arc<GeodeWeights>,
    prep: GeodePreparedStep,
    lvl0_edge_w: (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>),
    lvl0_node_heads: &[f32],
    memory: &mut VariationalStepMemory,
    dq_out: &mut [f32],
) -> SimSolveResult<()> {
    let (op, g_tilde0) =
        finish_operator_with_level0(weights, prep, lvl0_edge_w, lvl0_node_heads, Some(memory));
    if op.caches.is_empty() {
        dq_out.fill(0.0);
        return Ok(());
    }
    let p_g = op.apply_whitened_level0(&g_tilde0);
    let d0 = op.caches[0].level.dof_dim;
    let mut d_total: Vec<[f32; 6]> = p_g
        .iter()
        .map(|pg| [-pg[0], -pg[1], -pg[2], -pg[3], -pg[4], -pg[5]])
        .collect();
    if let Some(d_mom) = &op.caches[0].d_mom {
        let mut g_pg = 0.0f64;
        let mut g_dm = 0.0f64;
        for (g, (pg, dm)) in g_tilde0.iter().zip(p_g.iter().zip(d_mom)) {
            for a in 0..d0 {
                g_pg += f64::from(g[a]) * f64::from(pg[a]);
                g_dm += f64::from(g[a]) * f64::from(dm[a]);
            }
        }
        let limit = f64::from(weights.cfg.momentum_max_ratio) * g_pg;
        let scale = if g_dm > limit {
            (limit / g_dm.max(1e-18)) as f32
        } else {
            1.0
        };
        for (dt, dm) in d_total.iter_mut().zip(d_mom) {
            for a in 0..d0 {
                dt[a] += scale * dm[a];
            }
        }
    }
    let mut dq_phys = op.unwhiten_3(&d_total);
    op.project_zero_mean_3(&mut dq_phys);
    if dq_out.len() != dq_phys.len() * 3 {
        return Err(SimSolveError::InvalidInput(format!(
            "propose_mesh_delta output length mismatch: got {}, expected {}",
            dq_out.len(),
            dq_phys.len() * 3
        )));
    }
    for (i, d) in dq_phys.iter().enumerate() {
        dq_out[i * 3] = d[0];
        dq_out[i * 3 + 1] = d[1];
        dq_out[i * 3 + 2] = d[2];
    }
    Ok(())
}

pub(crate) fn build_operator_cpu(
    weights: &Arc<GeodeWeights>,
    prep: GeodePreparedStep,
    memory: Option<&mut VariationalStepMemory>,
) -> GeodeLinearOperator {
    let n_edges = prep.hierarchy.levels[0].edges.len();
    let n_nodes = prep.hierarchy.levels[0].num_nodes;
    let edge_w = eval_edge_mlp_cpu(weights, &prep.edge_feats_0, n_edges);
    let node_h = eval_node_heads_cpu(weights, &prep.node_inputs_0, n_nodes);
    finish_operator_with_level0(weights, prep, edge_w, &node_h, memory).0
}
