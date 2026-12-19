//! Level-A native GEODE (`ModelArchitecture::Geode`) solver and exact SPD preconditioner.

mod operator;
mod sheaf;
mod sheaf_6dof;
mod sheaf_ops;
mod spec;

pub use operator::GeodeLinearOperator;
pub use sheaf::{
    build_geode_amg_hierarchy, build_geode_amg_hierarchy_with_opts, robust_scale,
    GeodeAmgHierarchy, GeodeAmgLevel, GeodeSheafEdge, GeodeSheafGraph,
};
pub use sheaf_6dof::sym_sqrt_and_inv_sqrt_3x3;
pub use sheaf_ops::extract_geode_level_edge_features;
pub use spec::{
    build_geode_capsule, check_geode_model_version, parse_geode_model_version, GeodeHyper,
    GeodePreparedStep, GeodeSgsReport, GEODE_EDGE_BENDING, GEODE_EDGE_CONTACT, GEODE_EDGE_COUPLING,
    GEODE_EDGE_ELASTIC, GEODE_EDGE_FSI_COUPLE, GEODE_EDGE_SCALARS, GEODE_EDGE_SCALARS_V1,
    GEODE_EDGE_SCALAR_FLUX, GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_DEFORMABLE,
    GEODE_FIBER_RIGID_ANGULAR, GEODE_FIBER_RIGID_LINEAR, GEODE_FIBER_SCALAR_FIELD,
    GEODE_MODEL_GENERATION, GEODE_MODEL_VERSION, GEODE_NODE_SCALARS, GEODE_NODE_SCALARS_V1,
    GEODE_NONCOMMERCIAL_LICENSE,
};

use super::variational::{VariationalStepInput, VariationalStepMemory, VariationalStepSlot};
use crate::capsule::{ModelArchitecture, ModelCapsule};
use crate::physics::SpdOperator;
use crate::{OracleBackendKind, OracleDescriptor, OracleError, OracleResult};
use operator::GeodeLevelCache;
use sheaf::{dot3, mat3_mul_vec, mat_d_mul_vec6_f32, restrict_vec};
use sheaf_6dof::sym_sqrt_and_inv_sqrt_6x6;
use sheaf_ops::{
    anisotropic_neighbor_summary, extract_geode_level_edge_features_6, extract_level_node_inputs,
    GeodeWeights, LevelVectors, NodeExtractConfig,
};
use spec::{apply_sgs_flux_cpu, softplus_f32};
use std::sync::Arc;

type GeodeEdgeWeights = (Vec<f32>, Vec<f32>, Vec<f32>);

#[inline]
fn pad3_to6(v: [f32; 3]) -> [f32; 6] {
    [v[0], v[1], v[2], 0.0, 0.0, 0.0]
}

fn mat3_from_slice(s: &[f32]) -> [f32; 9] {
    [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8]]
}

struct UnpackLevelInputs<'a> {
    lvl_idx: usize,
    w_par: Vec<f32>,
    w_perp: Vec<f32>,
    w_prol: Vec<f32>,
    edge_k_norm: Vec<f32>,
    inv_sqrt_deg: Vec<f32>,
    node_heads: &'a [f32],
    u_basis: Vec<[[f32; 6]; 4]>,
    has_trunc: &'a [f32],
    g_hats: &'a [[f32; 6]],
    vecs: LevelVectors<'a>,
}

/// Level-A native GEODE (`ModelArchitecture::Geode`) variational step, SPD preconditioner,
/// and Track 6 GENERIC conservative-flux SGS closure slot (supports both GEODE 2.0 and legacy 1.x).
pub struct CapsuleGeodeSlot {
    capsule: Arc<ModelCapsule>,
    hyper: GeodeHyper,
    weights: GeodeWeights,
}

impl CapsuleGeodeSlot {
    /// Load and validate a `ModelArchitecture::Geode` `.kmdl` capsule (GEODE 1.x or 2.0, FP16/FP32).
    pub fn new(capsule: Arc<ModelCapsule>) -> OracleResult<Self> {
        if capsule.manifest.architecture != ModelArchitecture::Geode {
            return Err(OracleError::InvalidInput(format!(
                "CapsuleGeodeSlot requires Geode architecture, got {:?}",
                capsule.manifest.architecture
            )));
        }
        let (maj_ver, _) = check_geode_model_version(&capsule.manifest.version)?;
        let hp = capsule.tensor_f32("geode_hyper")?;
        let mut hyper = GeodeHyper::from_hyper_tensor(&hp, maj_ver)?;
        let weights = GeodeWeights::load(&capsule, &mut hyper)?;
        Ok(Self { capsule, hyper, weights })
    }

    #[inline]
    pub fn hyper(&self) -> GeodeHyper {
        self.hyper
    }
    #[inline]
    pub fn edge_out_dim(&self) -> usize {
        self.weights.e_out_dim
    }
    #[inline]
    pub fn spd_out_dim(&self) -> usize {
        self.weights.spd_out_dim
    }
    #[inline]
    pub fn has_momentum_head(&self) -> bool {
        self.weights.mom_head.is_some()
    }
    #[inline]
    pub fn has_sgs_flux_head(&self) -> bool {
        self.weights.sgs_head.is_some()
    }

    /// Apply Track 6 GENERIC conservative-flux SGS closure in-place on coarse 3D fluid bricks.
    pub fn apply_sgs_flux(
        &self,
        u_bricks: &mut [[f32; 3]],
        edges: &[(u32, u32, [f32; 3], f32)],
        dt: f32,
        voxel_size: f32,
    ) -> Option<GeodeSgsReport> {
        let sgs = self.weights.sgs_head.as_ref()?;
        Some(apply_sgs_flux_cpu(sgs, u_bricks, edges, dt, voxel_size, 0.8))
    }

    fn eval_edge_mlp_cpu(&self, edge_feats: &[f32], num_edges: usize) -> GeodeEdgeWeights {
        self.weights.eval_edge_mlp_cpu(&self.hyper, edge_feats, num_edges)
    }

    fn eval_node_mlp_cpu(&self, node_inputs: &[f32], num_nodes: usize) -> Vec<f32> {
        self.weights.eval_node_mlp_cpu(&self.hyper, node_inputs, num_nodes)
    }

    fn unpack_level_cache(
        &self,
        level: GeodeAmgLevel,
        inp: UnpackLevelInputs<'_>,
    ) -> (GeodeLevelCache, Vec<f32>) {
        let (n, dm) = (level.num_nodes, self.hyper.mem_dim);
        let stride = 10 + dm;
        let (mut c_diag0_pol, mut c_diag0_rot, mut c_smooth0, mut c_rank) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let mut h_new = vec![0.0f32; n * dm];
        let mut d_mom = (inp.lvl_idx == 0 && self.weights.mom_head.is_some()).then(|| vec![[0.0f32; 3]; n]);

        for i in 0..n {
            let o = i * stride;
            c_diag0_pol.push(softplus_f32(inp.node_heads[o]) + 1e-4);
            c_smooth0.push(softplus_f32(inp.node_heads[o + 1]));
            c_rank.push([
                softplus_f32(inp.node_heads[o + 2]),
                softplus_f32(inp.node_heads[o + 3]),
                softplus_f32(inp.node_heads[o + 4]) * inp.has_trunc[i],
                softplus_f32(inp.node_heads[o + 5]),
            ]);
            c_diag0_rot.push(softplus_f32(inp.node_heads[o + 6]) + 1e-4);
            if let Some(dm_vec) = d_mom.as_mut() {
                let (b1, b2, b3) = (
                    0.95 * inp.node_heads[o + 7].tanh(),
                    0.50 * inp.node_heads[o + 8].tanh(),
                    0.80 * inp.node_heads[o + 9].tanh(),
                );
                let gi = [inp.vecs.g[i][0], inp.vecs.g[i][1], inp.vecs.g[i][2]];
                let gh = [inp.g_hats[i][0], inp.g_hats[i][1], inp.g_hats[i][2]];
                let g_raw_n = dot3(gi, gi).sqrt();
                let active = g_raw_n / (g_raw_n + 1e-8 * inp.vecs.s_rob);
                let ht = inp.has_trunc[i];
                let rt = [inp.vecs.r_trunc[i][0] * ht, inp.vecs.r_trunc[i][1] * ht, inp.vecs.r_trunc[i][2] * ht];
                let proj = dot3(rt, gh);
                for a in 0..3 {
                    let rt_perp = rt[a] - proj * gh[a];
                    dm_vec[i][a] = active * (b1 * inp.vecs.s1[i][a] + b2 * inp.vecs.s2[i][a] + b3 * rt_perp);
                }
            }
            if dm > 0 {
                h_new[i * dm..(i + 1) * dm].copy_from_slice(&inp.node_heads[o + 10..o + 10 + dm]);
            }
        }
        let coarse_gain = self.weights.coarse_gain_logits.get(inp.lvl_idx).copied().map(softplus_f32).unwrap_or(0.0);
        (
            GeodeLevelCache {
                level,
                edge_w_par: inp.w_par,
                edge_w_perp: inp.w_perp,
                edge_w_prol: inp.w_prol,
                edge_k_norm: inp.edge_k_norm,
                c_diag0_pol,
                c_diag0_rot,
                c_smooth0,
                c_rank,
                u_basis: inp.u_basis,
                coarse_gain,
                inv_sqrt_deg: inp.inv_sqrt_deg,
                d_mom,
            },
            h_new,
        )
    }

    fn prepare_step_from_hierarchy(
        &self,
        hierarchy: GeodeAmgHierarchy,
        l0: Level0History,
        rigid_pairs: Option<Vec<[u32; 2]>>,
        r6_inv_sqrt: Option<Vec<[f32; 36]>>,
        memory: &VariationalStepMemory,
    ) -> GeodePreparedStep {
        let (mut g_lvls, mut s1_lvls, mut s2_lvls, mut y_lvls, mut rt_lvls, mut tr_lvls) =
            (vec![l0.g], vec![l0.s1], vec![l0.s2], vec![l0.y], vec![l0.rt], vec![l0.tr]);
        for lvl in hierarchy.levels.iter().skip(1) {
            for lvls in [&mut g_lvls, &mut s1_lvls, &mut s2_lvls, &mut y_lvls, &mut rt_lvls] {
                if let Some(p) = lvls.last() {
                    lvls.push(restrict_vec(p, lvl));
                }
            }
            let (mut tr_c, mut cnt) = (vec![0.0f32; lvl.num_nodes], vec![0.0f32; lvl.num_nodes]);
            if let (Some(f2c), Some(prev_tr)) = (&lvl.fine_to_coarse, tr_lvls.last()) {
                for (i, &c) in f2c.iter().enumerate() {
                    tr_c[c as usize] += prev_tr[i];
                    cnt[c as usize] += 1.0;
                }
            }
            for c in 0..lvl.num_nodes {
                tr_c[c] /= cnt[c].max(1.0);
            }
            tr_lvls.push(tr_c);
        }
        let (edge_feats_0, edge_k_norm_0, inv_sqrt_deg_0) = extract_geode_level_edge_features_6(
            &hierarchy.levels[0], &g_lvls[0], l0.s_rob, 0.0, self.hyper.edge_scalars, self.hyper.use_true_sheaf,
        );
        let (g_nbr_par_0, g_nbr_perp_0) = anisotropic_neighbor_summary(
            &g_lvls[0], &hierarchy.levels[0], &edge_k_norm_0, &inv_sqrt_deg_0,
            self.hyper.use_anisotropic_edge, self.hyper.use_true_sheaf,
        );
        let vecs0 = LevelVectors {
            g: &g_lvls[0], s1: &s1_lvls[0], s2: &s2_lvls[0], y: &y_lvls[0],
            r_trunc: &rt_lvls[0], trunc_ratio: &tr_lvls[0], s_rob: l0.s_rob,
        };
        let batch0 = extract_level_node_inputs(
            &hierarchy.levels[0], &vecs0, (&g_nbr_par_0, &g_nbr_perp_0),
            memory.level_states.first().map(Vec::as_slice),
            NodeExtractConfig {
                node_scalars: self.hyper.node_scalars, mem_dim: self.hyper.mem_dim,
                iteration: l0.iteration, lvl_frac: 0.0,
            },
        );
        GeodePreparedStep {
            hierarchy, g_lvls, s1_lvls, s2_lvls, y_lvls, rt_lvls, tr_lvls, rigid_pairs, r6_inv_sqrt,
            s_rob: l0.s_rob, iteration: l0.iteration, edge_feats_0, edge_k_norm_0, inv_sqrt_deg_0,
            node_inputs_0: batch0.packed, u_basis_0: batch0.u_basis, has_trunc_0: batch0.has_trunc, g_hats_0: batch0.g_hats,
        }
    }

    /// Prepare AMG hierarchy and Level-0 inputs from [`VariationalStepInput`] (shared by CPU & GPU).
    pub fn prepare_step_from_input(
        &self,
        input: &VariationalStepInput<'_>,
        memory: &VariationalStepMemory,
    ) -> OracleResult<GeodePreparedStep> {
        let d = input.q.len();
        if !d.is_multiple_of(3) {
            return Err(OracleError::InvalidInput("Geode requires 3D vertex DOFs (len % 3 == 0)".to_owned()));
        }
        let graph = GeodeSheafGraph::from_step_input(input);
        let n = graph.num_nodes;
        let hierarchy = build_geode_amg_hierarchy_with_opts(
            &graph, self.hyper.num_levels, 1e-8, self.hyper.use_6dof_coarse, self.hyper.use_true_sheaf,
        );
        let lvl0 = &hierarchy.levels[0];
        let (mut g_tilde0, mut s1_0, mut s2_0, mut y_0, mut rt_0, mut tr_0) = (
            vec![[0.0f32; 6]; n], vec![[0.0f32; 6]; n], vec![[0.0f32; 6]; n],
            vec![[0.0f32; 6]; n], vec![[0.0f32; 6]; n], vec![0.0f32; n],
        );
        let prev_g = input.grad_history.last().copied();
        let prev_d1 = input.delta_history.last().copied();
        let prev_d2 = input.delta_history.len().checked_sub(2).and_then(|k| input.delta_history.get(k).copied());
        let prev_prop = input.proposed_delta_history.last().copied();
        let mut g_norms = Vec::with_capacity(n);
        for i in 0..n {
            if !lvl0.free_mask[i] {
                g_norms.push(0.0);
                continue;
            }
            let b = i * 3;
            let (di, ds) = (mat3_from_slice(lvl0.block(&lvl0.d_inv_sqrt, i)), mat3_from_slice(lvl0.block(&lvl0.d_sqrt, i)));
            let gt = mat3_mul_vec(&di, [input.grad[b], input.grad[b + 1], input.grad[b + 2]]);
            g_tilde0[i] = pad3_to6(gt);
            g_norms.push(dot3(gt, gt).sqrt());
            if let Some(pg) = prev_g && pg.len() == d {
                let pgt = mat3_mul_vec(&di, [pg[b], pg[b + 1], pg[b + 2]]);
                y_0[i] = pad3_to6([gt[0] - pgt[0], gt[1] - pgt[1], gt[2] - pgt[2]]);
            }
            if let Some(pd1) = prev_d1 && pd1.len() == d {
                let d1 = [pd1[b], pd1[b + 1], pd1[b + 2]];
                s1_0[i] = pad3_to6(mat3_mul_vec(&ds, d1));
                if let Some(pp) = prev_prop && pp.len() == d {
                    let dp = [pp[b], pp[b + 1], pp[b + 2]];
                    let r_phys = [dp[0] - d1[0], dp[1] - d1[1], dp[2] - d1[2]];
                    rt_0[i] = pad3_to6(mat3_mul_vec(&ds, r_phys));
                    tr_0[i] = (dot3(r_phys, r_phys).sqrt() / (dot3(dp, dp).sqrt() + 1e-12)).clamp(0.0, 1.0);
                }
            }
            if let Some(pd2) = prev_d2 && pd2.len() == d {
                s2_0[i] = pad3_to6(mat3_mul_vec(&ds, [pd2[b], pd2[b + 1], pd2[b + 2]]));
            }
        }
        let s_rob = robust_scale(&g_norms, 1e-12);
        Ok(self.prepare_step_from_hierarchy(
            hierarchy,
            Level0History { g: g_tilde0, s1: s1_0, s2: s2_0, y: y_0, rt: rt_0, tr: tr_0, s_rob, iteration: input.iteration },
            None, None, memory,
        ))
    }

    /// Assemble the exact SPD [`GeodeLinearOperator`] from pre-evaluated Level-0 EdgeMLP & NodeMLP.
    pub fn finish_operator_with_level0(
        &self,
        prep: GeodePreparedStep,
        edge_weights_0: GeodeEdgeWeights,
        node_heads_0: &[f32],
        memory: &mut VariationalStepMemory,
    ) -> OracleResult<(GeodeLinearOperator, Vec<[f32; 3]>)> {
        let (w_par_0, w_perp_0, w_prol_0) = edge_weights_0;
        let n_lvls = prep.hierarchy.levels.len();
        let nullspace_zero_mean = prep.hierarchy.nullspace_zero_mean;
        let mut levels_iter = prep.hierarchy.levels.into_iter();
        let Some(lvl0) = levels_iter.next() else {
            return Ok((
                GeodeLinearOperator {
                    hyper: self.hyper, free_mask: Vec::new(), fiber_kind: Vec::new(), nullspace_zero_mean,
                    d_inv_sqrt: Vec::new(), rigid_pairs: prep.rigid_pairs, r6_inv_sqrt: prep.r6_inv_sqrt,
                    coarse_poly_alphas: Vec::new(), caches: Vec::new(),
                },
                Vec::new(),
            ));
        };
        let (free_mask0, fiber_kind0) = (lvl0.free_mask.clone(), lvl0.fiber_kind.clone());
        let d_inv_sqrt0: Vec<[f32; 9]> = (0..lvl0.num_nodes).map(|i| mat3_from_slice(lvl0.block(&lvl0.d_inv_sqrt, i))).collect();
        let (cache0, mem0_new) = self.unpack_level_cache(
            lvl0,
            UnpackLevelInputs {
                lvl_idx: 0, w_par: w_par_0, w_perp: w_perp_0, w_prol: w_prol_0,
                edge_k_norm: prep.edge_k_norm_0, inv_sqrt_deg: prep.inv_sqrt_deg_0,
                node_heads: node_heads_0, u_basis: prep.u_basis_0,
                has_trunc: &prep.has_trunc_0, g_hats: &prep.g_hats_0,
                vecs: LevelVectors {
                    g: &prep.g_lvls[0], s1: &prep.s1_lvls[0], s2: &prep.s2_lvls[0], y: &prep.y_lvls[0],
                    r_trunc: &prep.rt_lvls[0], trunc_ratio: &prep.tr_lvls[0], s_rob: prep.s_rob,
                },
            },
        );
        let (mut caches, mut new_mems) = (Vec::with_capacity(n_lvls), Vec::with_capacity(n_lvls));
        caches.push(cache0);
        new_mems.push(mem0_new);

        for (offset, lvl) in levels_iter.enumerate() {
            let l = offset + 1;
            let lvl_frac = (l as f32) / (n_lvls.saturating_sub(1).max(1) as f32);
            let (ef, ekn, inv_d) = extract_geode_level_edge_features_6(
                &lvl, &prep.g_lvls[l], prep.s_rob, lvl_frac, self.hyper.edge_scalars, self.hyper.use_true_sheaf,
            );
            let (wp, wt, wpr) = self.eval_edge_mlp_cpu(&ef, lvl.edges.len());
            let (gp, gt) = anisotropic_neighbor_summary(
                &prep.g_lvls[l], &lvl, &ekn, &inv_d, self.hyper.use_anisotropic_edge, self.hyper.use_true_sheaf,
            );
            let vecs_l = LevelVectors {
                g: &prep.g_lvls[l], s1: &prep.s1_lvls[l], s2: &prep.s2_lvls[l], y: &prep.y_lvls[l],
                r_trunc: &prep.rt_lvls[l], trunc_ratio: &prep.tr_lvls[l], s_rob: prep.s_rob,
            };
            let batch_l = extract_level_node_inputs(
                &lvl, &vecs_l, (&gp, &gt), memory.level_states.get(l).map(Vec::as_slice),
                NodeExtractConfig {
                    node_scalars: self.hyper.node_scalars, mem_dim: self.hyper.mem_dim,
                    iteration: prep.iteration, lvl_frac,
                },
            );
            let nh = self.eval_node_mlp_cpu(&batch_l.packed, lvl.num_nodes);
            let (cl, mn) = self.unpack_level_cache(
                lvl,
                UnpackLevelInputs {
                    lvl_idx: l, w_par: wp, w_perp: wt, w_prol: wpr, edge_k_norm: ekn, inv_sqrt_deg: inv_d,
                    node_heads: &nh, u_basis: batch_l.u_basis, has_trunc: &batch_l.has_trunc, g_hats: &batch_l.g_hats, vecs: vecs_l,
                },
            );
            caches.push(cl);
            new_mems.push(mn);
        }

        memory.level_states = new_mems;
        let coarse_poly_alphas: Vec<f32> = self.weights.coarse_poly_logits.iter().copied().map(softplus_f32).collect();
        let g_t0: Vec<[f32; 3]> = prep.g_lvls.into_iter().next().unwrap_or_default().into_iter().map(|g| [g[0], g[1], g[2]]).collect();
        Ok((
            GeodeLinearOperator {
                hyper: self.hyper, free_mask: free_mask0, fiber_kind: fiber_kind0, nullspace_zero_mean,
                d_inv_sqrt: d_inv_sqrt0, rigid_pairs: prep.rigid_pairs, r6_inv_sqrt: prep.r6_inv_sqrt,
                coarse_poly_alphas, caches,
            },
            g_t0,
        ))
    }

    /// Build the exact SPD [`GeodeLinearOperator`] and propose displacement `dq_out` from pre-evaluated Level-0 MLPs.
    pub fn finish_step_with_level0(
        &self,
        prep: GeodePreparedStep,
        edge_weights_0: GeodeEdgeWeights,
        node_heads_0: &[f32],
        memory: &mut VariationalStepMemory,
        dq_out: &mut [f32],
    ) -> OracleResult<GeodeLinearOperator> {
        let (op, g_t) = self.finish_operator_with_level0(prep, edge_weights_0, node_heads_0, memory)?;
        if op.caches.is_empty() {
            return Ok(op);
        }
        let p_g = op.apply_whitened(&g_t);
        let n = g_t.len();
        let mut d_tot: Vec<[f32; 3]> = p_g.iter().map(|v| [-v[0], -v[1], -v[2]]).collect();
        if let Some(dm) = &op.caches[0].d_mom {
            let (mut g_pg, mut g_dm) = (0.0f64, 0.0f64);
            for i in 0..n {
                g_pg += f64::from(dot3(g_t[i], p_g[i]));
                g_dm += f64::from(dot3(g_t[i], dm[i]));
            }
            let limit = f64::from(self.hyper.momentum_max_ratio) * g_pg;
            let scale = if g_dm > limit { (limit / g_dm.max(1e-18)) as f32 } else { 1.0f32 };
            for i in 0..n {
                for a in 0..3 {
                    d_tot[i][a] += scale * dm[i][a];
                }
            }
        }
        for i in 0..n {
            let b = i * 3;
            if op.free_mask[i] {
                let dq = mat3_mul_vec(&op.d_inv_sqrt[i], d_tot[i]);
                dq_out[b] = dq[0];
                let (d1, d2) = if op.fiber_kind[i] == GEODE_FIBER_SCALAR_FIELD { (0.0, 0.0) } else { (dq[1], dq[2]) };
                (dq_out[b + 1], dq_out[b + 2]) = (d1, d2);
            } else {
                dq_out[b..b + 3].fill(0.0);
            }
        }
        if let (Some(pairs), Some(r6_list)) = (op.rigid_pairs.as_deref(), op.r6_inv_sqrt.as_deref()) {
            for (&[li, ai], r6) in pairs.iter().zip(r6_list) {
                let (l, a) = (li as usize, ai as usize);
                if l < n && a < n && op.free_mask[l] && op.free_mask[a] {
                    let y6 = mat_d_mul_vec6_f32(r6, 6, [d_tot[l][0], d_tot[l][1], d_tot[l][2], d_tot[a][0], d_tot[a][1], d_tot[a][2]]);
                    dq_out[l * 3..l * 3 + 3].copy_from_slice(&y6[0..3]);
                    dq_out[a * 3..a * 3 + 3].copy_from_slice(&y6[3..6]);
                }
            }
        }
        op.project_zero_mean_flat(dq_out);
        Ok(op)
    }

    pub fn build_spd_operator(&self, input: &VariationalStepInput<'_>) -> OracleResult<GeodeLinearOperator> {
        let mut mem = VariationalStepMemory::default();
        self.build_spd_operator_with_memory(input, &mut mem)
    }

    fn eval_level0_cpu(&self, prep: &GeodePreparedStep) -> (GeodeEdgeWeights, Vec<f32>) {
        let lvl0 = &prep.hierarchy.levels[0];
        (
            self.eval_edge_mlp_cpu(&prep.edge_feats_0, lvl0.edges.len()),
            self.eval_node_mlp_cpu(&prep.node_inputs_0, lvl0.num_nodes),
        )
    }

    pub fn build_spd_operator_with_memory(
        &self,
        input: &VariationalStepInput<'_>,
        memory: &mut VariationalStepMemory,
    ) -> OracleResult<GeodeLinearOperator> {
        let prep = self.prepare_step_from_input(input, memory)?;
        let (ew, nh) = self.eval_level0_cpu(&prep);
        let (op, _) = self.finish_operator_with_level0(prep, ew, &nh, memory)?;
        Ok(op)
    }

    fn validate_graph_dims(graph: &GeodeSheafGraph, g_phys: &[[f32; 3]]) -> OracleResult<()> {
        let n = graph.num_nodes;
        if g_phys.len() == n && graph.fiber_kind.len() == n && graph.free_mask.len() == n && graph.d_phys.len() == n && graph.stiff_ratio.len() == n {
            Ok(())
        } else {
            Err(OracleError::InvalidInput("GeodeSheafGraph and g_phys dimensions must match num_nodes".to_owned()))
        }
    }

    /// Prepare AMG hierarchy and Level-0 inputs directly from a multiphysics [`GeodeSheafGraph`].
    pub fn prepare_step_from_graph(
        &self,
        graph: &GeodeSheafGraph,
        g_phys: &[[f32; 3]],
    ) -> OracleResult<GeodePreparedStep> {
        Self::validate_graph_dims(graph, g_phys)?;
        let n = graph.num_nodes;
        let hierarchy = build_geode_amg_hierarchy_with_opts(
            graph, self.hyper.num_levels, 1e-8, self.hyper.use_6dof_coarse, self.hyper.use_true_sheaf,
        );
        let lvl0 = &hierarchy.levels[0];
        let (rigid_pairs, r6_inv_sqrt) = match (graph.rigid_pairs.as_ref(), graph.d_rigid6.as_ref()) {
            (Some(pairs), Some(d6)) if !pairs.is_empty() && pairs.len() == d6.len() => {
                let r6_inv: Vec<[f32; 36]> = d6.iter().map(|blk| sym_sqrt_and_inv_sqrt_6x6(blk, 1e-8).1).collect();
                (Some(pairs.clone()), Some(r6_inv))
            }
            _ => (None, None),
        };
        let zm_mean = graph.nullspace_zero_mean.as_ref().map(|zm| {
            let (mut s, mut c) = (0.0f64, 0usize);
            for i in 0..n.min(zm.len()) {
                if zm[i] && lvl0.free_mask[i] {
                    s += f64::from(g_phys[i][0]);
                    c += 1;
                }
            }
            if c > 0 { (s / c as f64) as f32 } else { 0.0 }
        });
        let mut g_tilde0 = vec![[0.0f32; 6]; n];
        for i in 0..n {
            if lvl0.free_mask[i] {
                let mut gp = g_phys[i];
                if let (Some(mean), Some(zm)) = (zm_mean, graph.nullspace_zero_mean.as_ref()) && i < zm.len() && zm[i] {
                    gp[0] -= mean;
                }
                if lvl0.fiber_kind[i] == GEODE_FIBER_SCALAR_FIELD {
                    (gp[1], gp[2]) = (0.0, 0.0);
                }
                g_tilde0[i] = pad3_to6(mat3_mul_vec(&mat3_from_slice(lvl0.block(&lvl0.d_inv_sqrt, i)), gp));
            }
        }
        if let (Some(pairs), Some(r6_list)) = (rigid_pairs.as_deref(), r6_inv_sqrt.as_deref()) {
            for (&[li, ai], r6) in pairs.iter().zip(r6_list) {
                let (l, a) = (li as usize, ai as usize);
                if l < n && a < n && lvl0.free_mask[l] && lvl0.free_mask[a] {
                    let gt6 = mat_d_mul_vec6_f32(r6.as_slice(), 6, [g_phys[l][0], g_phys[l][1], g_phys[l][2], g_phys[a][0], g_phys[a][1], g_phys[a][2]]);
                    g_tilde0[l] = pad3_to6([gt6[0], gt6[1], gt6[2]]);
                    g_tilde0[a] = pad3_to6([gt6[3], gt6[4], gt6[5]]);
                }
            }
        }
        let g_norms: Vec<f32> = g_tilde0.iter().map(|gt| dot3([gt[0], gt[1], gt[2]], [gt[0], gt[1], gt[2]]).sqrt()).collect();
        let s_rob = robust_scale(&g_norms, 1e-12);
        let mem = VariationalStepMemory::default();
        let zeros = vec![[0.0f32; 6]; n];
        Ok(self.prepare_step_from_hierarchy(
            hierarchy,
            Level0History { g: g_tilde0, s1: zeros.clone(), s2: zeros.clone(), y: zeros.clone(), rt: zeros, tr: vec![0.0; n], s_rob, iteration: 0 },
            rigid_pairs, r6_inv_sqrt, &mem,
        ))
    }

    /// Build the exact global SPD preconditioner [`GeodeLinearOperator`] directly from a multiphysics [`GeodeSheafGraph`].
    pub fn build_spd_operator_from_graph(
        &self,
        graph: &GeodeSheafGraph,
        g_phys: &[[f32; 3]],
    ) -> OracleResult<GeodeLinearOperator> {
        Self::validate_graph_dims(graph, g_phys)?;
        if graph.num_nodes == 0 {
            return Ok(GeodeLinearOperator {
                hyper: self.hyper, free_mask: Vec::new(), fiber_kind: Vec::new(),
                nullspace_zero_mean: graph.nullspace_zero_mean.clone(),
                d_inv_sqrt: Vec::new(), rigid_pairs: None, r6_inv_sqrt: None,
                coarse_poly_alphas: Vec::new(), caches: Vec::new(),
            });
        }
        let prep = self.prepare_step_from_graph(graph, g_phys)?;
        let (ew, nh) = self.eval_level0_cpu(&prep);
        let mut mem = VariationalStepMemory::default();
        let (op, _) = self.finish_operator_with_level0(prep, ew, &nh, &mut mem)?;
        Ok(op)
    }
}

struct Level0History {
    g: Vec<[f32; 6]>,
    s1: Vec<[f32; 6]>,
    s2: Vec<[f32; 6]>,
    y: Vec<[f32; 6]>,
    rt: Vec<[f32; 6]>,
    tr: Vec<f32>,
    s_rob: f32,
    iteration: usize,
}

impl VariationalStepSlot for CapsuleGeodeSlot {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: format!("kerf.kmdl.geode.{}", self.capsule.manifest.model_id),
            name: format!("GEODE({})", self.capsule.manifest.model_id),
            kind: OracleBackendKind::LocalModel,
            deterministic: true,
            version: self.capsule.manifest.version.clone(),
        }
    }

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        Some(self.capsule.digest_sha256)
    }

    fn history_window(&self) -> usize {
        2
    }

    fn propose_delta(
        &self,
        input: &VariationalStepInput<'_>,
        dq_out: &mut [f32],
    ) -> OracleResult<()> {
        let mut mem = VariationalStepMemory::default();
        self.propose_delta_with_memory(input, &mut mem, dq_out)
    }

    fn propose_delta_with_memory(
        &self,
        input: &VariationalStepInput<'_>,
        memory: &mut VariationalStepMemory,
        dq_out: &mut [f32],
    ) -> OracleResult<()> {
        if dq_out.len() != input.q.len() {
            return Err(OracleError::InvalidInput(
                "dq_out length mismatch".to_owned(),
            ));
        }
        if input.q.is_empty() {
            return Ok(());
        }
        let prep = self.prepare_step_from_input(input, memory)?;
        let (ew, nh) = self.eval_level0_cpu(&prep);
        let _op = self.finish_step_with_level0(prep, ew, &nh, memory, dq_out)?;
        Ok(())
    }

    fn build_spd_operator_for_step(
        &self,
        input: &VariationalStepInput<'_>,
        memory: &mut VariationalStepMemory,
    ) -> Option<OracleResult<Box<dyn SpdOperator>>> {
        Some(
            self.build_spd_operator_with_memory(input, memory)
                .map(|op| Box::new(op) as Box<dyn SpdOperator>),
        )
    }

    fn build_spd_operator_from_graph(
        &self,
        graph: &GeodeSheafGraph,
        g_phys: &[[f32; 3]],
    ) -> Option<OracleResult<Box<dyn SpdOperator>>> {
        Some(
            Self::build_spd_operator_from_graph(self, graph, g_phys)
                .map(|op| Box::new(op) as Box<dyn SpdOperator>),
        )
    }

    fn apply_sgs_flux(
        &self,
        u_bricks: &mut [[f32; 3]],
        edges: &[(u32, u32, [f32; 3], f32)],
        dt: f32,
        voxel_size: f32,
    ) -> Option<GeodeSgsReport> {
        Self::apply_sgs_flux(self, u_bricks, edges, dt, voxel_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedded::{EmbeddedRegistry, GraphTopologyOwned};
    use crate::physics::{
        solve_implicit_adjoint, solve_implicit_adjoint_preconditioned, AdjointConfig,
        EnergyEvaluation, SpdOperator, VariationalEnergy,
    };

    #[test]
    fn geode_f16_kmdl_roundtrip_budget_and_legacy_alias_compat() {
        let cap = build_geode_capsule("kerf.geode.core", GeodeHyper::core(), true, 42)
            .expect("build Core FP16 GEODE capsule");
        let bytes = cap.to_bytes().expect("serialize kmdl");
        assert!(
            bytes.len() < 26 * 1024,
            "GEODE Core FP16 capsule must stay compact (<26 KB), got {} bytes",
            bytes.len()
        );
        let decoded = ModelCapsule::from_bytes(&bytes).expect("verify SHA-256 & F16 finiteness");
        assert_eq!(decoded.digest_sha256, cap.digest_sha256);

        // Tamper detection inside F16 slab must fail SHA-256 verification.
        let mut tampered = bytes;
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(ModelCapsule::from_bytes(&tampered).is_err());

        // Legacy architecture ("geode_v3") and uppercase dtype ("F16") aliases must deserialize cleanly.
        let legacy_json = r#"{
            "model_id": "kerf.geode.legacy_alias",
            "version": "0.3.0",
            "slot": "variational_step",
            "architecture": "geode_v3",
            "tensors": [{"name":"w","dtype":"F16","shape":[2],"byte_offset":0,"byte_len":4}],
            "estimated_step_us": 80,
            "max_storage_buffers": 5
        }"#;
        let parsed: crate::ModelManifest =
            serde_json::from_str(legacy_json).expect("legacy geode_v3 & F16 alias parses");
        assert_eq!(parsed.architecture, ModelArchitecture::Geode);
        assert_eq!(parsed.tensors[0].dtype, crate::TensorDType::F16);

        // Preflight and hot-swap through EmbeddedRegistry.
        let mut reg = EmbeddedRegistry::zero_model();
        let diag = reg
            .install_capsule(decoded)
            .expect("Geode must pass preflight & auto-bind VariationalStepSlot");
        assert!(diag.ok);
        assert!(reg.variational_step.is_some());
        assert_eq!(reg.variational_step.as_ref().unwrap().history_window(), 2);
    }

    #[test]
    fn geode_exact_o3_equivariance_global_spd_scale_and_fixed_point() {
        let cap = build_geode_capsule("kerf.geode.invariants", GeodeHyper::core(), true, 123)
            .expect("build GEODE capsule");
        let slot = CapsuleGeodeSlot::new(Arc::new(cap)).expect("load GEODE slot");

        // 4x4 grid (16 nodes, 18 triangles) exercising multi-level Galerkin AMG + coarsest Horner poly.
        let (nx, nz) = (4usize, 4usize);
        let n = nx * nz;
        let mut rest = Vec::with_capacity(n);
        let mut q = Vec::with_capacity(n * 3);
        let mut q_tilde = Vec::with_capacity(n * 3);
        let mut inv_mass = Vec::with_capacity(n * 3);
        let mut grad = Vec::with_capacity(n * 3);
        for iz in 0..nz {
            for ix in 0..nx {
                let i = iz * nx + ix;
                let rx = ix as f64 * 0.2;
                let rz = iz as f64 * 0.2;
                let ry = 0.03 * ((i as f64) * 0.7).sin();
                rest.push([rx, 0.0, rz]);
                q.extend_from_slice(&[rx as f32, ry as f32, rz as f32]);
                q_tilde.extend_from_slice(&[rx as f32, 0.0, rz as f32]);
                let w = if i == 0 || i == nx - 1 {
                    0.0f32
                } else {
                    1.0f32
                };
                inv_mass.extend_from_slice(&[w, w, w]);
                if w > 0.0 {
                    grad.extend_from_slice(&[
                        ((i as f32) * 1.1).sin() * 8.0,
                        ((i as f32) * 0.5).cos() * 12.0 - 4.0,
                        ((i as f32) * 1.7).cos() * 6.0,
                    ]);
                } else {
                    grad.extend_from_slice(&[0.0, 0.0, 0.0]);
                }
            }
        }
        let mut tris = Vec::new();
        for iz in 0..nz - 1 {
            for ix in 0..nx - 1 {
                let a = (iz * nx + ix) as u32;
                let b = a + 1;
                let c = a + nx as u32;
                let d = c + 1;
                tris.push([a, b, c]);
                tris.push([b, d, c]);
            }
        }
        let topo = GraphTopologyOwned::from_triangles(n, &tris, &rest, 600.0);
        let prev_g: Vec<f32> = grad.iter().map(|&x| x * 1.15).collect();
        let prev_d: Vec<f32> = grad.iter().map(|&x| -x * 1e-4).collect();
        let prev_prop: Vec<f32> = grad.iter().map(|&x| -x * 1.4e-4).collect();
        let gh = [prev_g.as_slice()];
        let dh = [prev_d.as_slice()];
        let ph = [prev_prop.as_slice()];
        let input = VariationalStepInput {
            q: &q,
            q_tilde: &q_tilde,
            inv_mass: &inv_mass,
            grad: &grad,
            dt: 1.0 / 60.0,
            iteration: 2,
            topology: Some(topo.as_ref()),
            grad_history: &gh,
            delta_history: &dh,
            proposed_delta_history: &ph,
            diag_hessian: None,
            fiber_kind: None,
        };

        let mut dq = vec![0.0f32; n * 3];
        let mut mem = VariationalStepMemory::default();
        slot.propose_delta_with_memory(&input, &mut mem, &mut dq)
            .expect("propose_delta_with_memory");

        // 1. Pinned-DOF bitwise invariance + strict descent <g, dq> < 0.
        assert_eq!(&dq[0..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&dq[(nx - 1) * 3..nx * 3], &[0.0, 0.0, 0.0]);
        let descent: f64 = grad
            .iter()
            .zip(&dq)
            .map(|(&g, &d)| f64::from(g) * f64::from(d))
            .sum();
        assert!(descent < 0.0, "GEODE must strictly descend: {descent}");

        // 2. Exact O(3) equivariance under improper reflection R (det(R) = -1).
        let rot = [-0.36f32, 0.48, 0.80, 0.80, 0.60, 0.00, -0.48, 0.64, -0.60]; // Orthogonal matrix with det = -1!
        let rot_vec = |src: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; src.len()];
            for i in 0..n {
                let v = [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]];
                let r = mat3_mul_vec(&rot, v);
                out[i * 3] = r[0];
                out[i * 3 + 1] = r[1];
                out[i * 3 + 2] = r[2];
            }
            out
        };
        let q_r = rot_vec(&q);
        let qt_r = rot_vec(&q_tilde);
        let g_r = rot_vec(&grad);
        let pg_r = rot_vec(&prev_g);
        let pd_r = rot_vec(&prev_d);
        let pp_r = rot_vec(&prev_prop);
        let gh_r = [pg_r.as_slice()];
        let dh_r = [pd_r.as_slice()];
        let ph_r = [pp_r.as_slice()];
        let input_r = VariationalStepInput {
            q: &q_r,
            q_tilde: &qt_r,
            inv_mass: &inv_mass,
            grad: &g_r,
            dt: 1.0 / 60.0,
            iteration: 2,
            topology: Some(topo.as_ref()),
            grad_history: &gh_r,
            delta_history: &dh_r,
            proposed_delta_history: &ph_r,
            diag_hessian: None,
            fiber_kind: None,
        };
        let mut dq_r = vec![0.0f32; n * 3];
        slot.propose_delta(&input_r, &mut dq_r)
            .expect("rotated step");
        let dq_expected = rot_vec(&dq);
        let max_o3_err = dq_r
            .iter()
            .zip(&dq_expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dq_norm = dq.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        assert!(
            max_o3_err / dq_norm < 1e-5,
            "O(3) equivariance relative error too large: abs={max_o3_err} rel={}",
            max_o3_err / dq_norm
        );

        // 3. Exact global SPD symmetry & positivity of GeodeLinearOperator.
        let op = slot.build_spd_operator(&input).expect("build SPD operator");
        let u: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.37).sin()).collect();
        let v: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.71).cos()).collect();
        let mut pu = vec![0.0; n * 3];
        let mut pv = vec![0.0; n * 3];
        op.apply_spd(&u, &mut pu).expect("P u");
        op.apply_spd(&v, &mut pv).expect("P v");
        let upv: f64 = u.iter().zip(&pv).map(|(a, b)| a * b).sum();
        let vpu: f64 = v.iter().zip(&pu).map(|(a, b)| a * b).sum();
        let upu: f64 = u.iter().zip(&pu).map(|(a, b)| a * b).sum();
        let rel_sym = (upv - vpu).abs() / (upv.abs() + vpu.abs() + 1e-12);
        assert!(rel_sym < 1e-4, "SPD symmetry violated: rel={rel_sym}");
        assert!(upu > 0.0, "SPD positivity violated: <u, Pu>={upu}");

        // 4. Degree-0 Energy Scale Homogeneity (E -> 1000 * E leaves dq invariant).
        let lam = 1000.0f32;
        let g_sc: Vec<f32> = grad.iter().map(|&x| x * lam).collect();
        let pg_sc: Vec<f32> = prev_g.iter().map(|&x| x * lam).collect();
        let im_sc: Vec<f32> = inv_mass.iter().map(|&x| x / lam).collect();
        let topo_sc = GraphTopologyOwned::from_triangles(n, &tris, &rest, 600.0 * lam);
        let gh_sc = [pg_sc.as_slice()];
        let input_sc = VariationalStepInput {
            q: &q,
            q_tilde: &q_tilde,
            inv_mass: &im_sc,
            grad: &g_sc,
            dt: 1.0 / 60.0,
            iteration: 2,
            topology: Some(topo_sc.as_ref()),
            grad_history: &gh_sc,
            delta_history: &dh,
            proposed_delta_history: &ph,
            diag_hessian: None,
            fiber_kind: None,
        };
        let mut dq_sc = vec![0.0f32; n * 3];
        slot.propose_delta(&input_sc, &mut dq_sc)
            .expect("scaled step");
        let max_sc_err = dq_sc
            .iter()
            .zip(&dq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_sc_err < 1e-4,
            "Energy-scale homogeneity error too large: {max_sc_err}"
        );

        // 5. Exact zero fixed-point: g == 0 => dq == 0 identically.
        let zero_g = vec![0.0f32; n * 3];
        let input_z = VariationalStepInput {
            grad: &zero_g,
            ..input
        };
        let mut dq_z = vec![1.0f32; n * 3];
        slot.propose_delta(&input_z, &mut dq_z).expect("zero grad");
        assert!(dq_z.iter().all(|&x| x.abs() < 1e-12));
    }

    #[test]
    fn geode_preconditioned_ift_adjoint_matches_cg_and_accelerates_convergence() {
        // Ill-conditioned 24-vertex (69 free DOF) coupled chain with 10^4x stiffness contrast.
        struct AnisoChainEnergy {
            n: usize,
            k_spring: f64,
            target: Vec<f64>,
            topo: GraphTopologyOwned,
        }
        impl VariationalEnergy for AnisoChainEnergy {
            fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
                let mut e = 0.0;
                let mut g = vec![0.0; q.len()];
                for i in 0..self.n {
                    let diag = if i % 3 == 0 {
                        1.0
                    } else if i % 3 == 1 {
                        120.0
                    } else {
                        10_000.0
                    };
                    for a in 0..3 {
                        let axis_scale = if a == 0 {
                            1.0
                        } else if a == 1 {
                            4.0
                        } else {
                            16.0
                        };
                        let d = q[i * 3 + a] - self.target[i * 3 + a];
                        let k_d = diag * axis_scale;
                        e += 0.5 * k_d * d * d;
                        g[i * 3 + a] += k_d * d;
                    }
                    if i + 1 < self.n {
                        for a in 0..3 {
                            let diff = q[i * 3 + a] - q[(i + 1) * 3 + a];
                            e += 0.5 * self.k_spring * diff * diff;
                            g[i * 3 + a] += self.k_spring * diff;
                            g[(i + 1) * 3 + a] -= self.k_spring * diff;
                        }
                    }
                }
                EnergyEvaluation {
                    energy: e,
                    residual_grad: g,
                }
            }
            fn graph_topology(&self) -> Option<crate::GraphTopologyRef<'_>> {
                Some(self.topo.as_ref())
            }
            fn diagonal_hessian(&self, _q: &[f64]) -> Option<Vec<f64>> {
                let mut h = vec![0.0; self.n * 3];
                for i in 0..self.n {
                    let diag = if i % 3 == 0 {
                        1.0
                    } else if i % 3 == 1 {
                        120.0
                    } else {
                        10_000.0
                    };
                    let deg = if i == 0 || i + 1 == self.n { 1.0 } else { 2.0 };
                    for a in 0..3 {
                        let axis_scale = if a == 0 {
                            1.0
                        } else if a == 1 {
                            4.0
                        } else {
                            16.0
                        };
                        h[i * 3 + a] = diag * axis_scale + deg * self.k_spring;
                    }
                }
                Some(h)
            }
        }

        let n = 24usize;
        let mut row_ptr = vec![0u32];
        let mut col_idx = Vec::new();
        let mut edge_rest_len = Vec::new();
        let mut edge_stiffness = Vec::new();
        let k_spring = 400.0f64;
        for i in 0..n {
            if i > 0 {
                col_idx.push((i - 1) as u32);
                edge_rest_len.push(0.2);
                edge_stiffness.push(k_spring as f32);
            }
            if i + 1 < n {
                col_idx.push((i + 1) as u32);
                edge_rest_len.push(0.2);
                edge_stiffness.push(k_spring as f32);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        let topo = GraphTopologyOwned {
            row_ptr,
            col_idx,
            edge_rest_len,
            edge_stiffness,
            edge_kind: Vec::new(),
            transverse_stiffness_ratio: 0.05,
        };
        let target: Vec<f64> = (0..n * 3)
            .map(|k| {
                let i = k / 3;
                let a = k % 3;
                if a == 0 {
                    i as f64 * 0.2
                } else {
                    0.02 * ((k as f64) * 0.25).sin()
                }
            })
            .collect();
        let energy = AnisoChainEnergy {
            n,
            k_spring,
            target: target.clone(),
            topo,
        };
        let mut inv_mass = vec![1.0f64; n * 3];
        inv_mass[0] = 0.0;
        inv_mass[1] = 0.0;
        inv_mass[2] = 0.0;
        let q_star = target;
        let dloss_dq: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.41).cos()).collect();
        let dgrad_dtheta = vec![vec![1.0f64; n * 3]];

        let cap = build_geode_capsule("kerf.geode.adjoint", GeodeHyper::nano(), true, 9)
            .expect("build nano GEODE capsule");
        let slot = CapsuleGeodeSlot::new(Arc::new(cap)).expect("load GEODE slot");
        let q_f32: Vec<f32> = q_star.iter().map(|&v| v as f32).collect();
        let im_f32: Vec<f32> = inv_mass.iter().map(|&v| v as f32).collect();
        let g_f32: Vec<f32> = dloss_dq.iter().map(|&v| v as f32).collect();
        let h_f32: Vec<f32> = energy
            .diagonal_hessian(&q_star)
            .unwrap()
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let input = VariationalStepInput {
            q: &q_f32,
            q_tilde: &q_f32,
            inv_mass: &im_f32,
            grad: &g_f32,
            dt: 1.0,
            iteration: 0,
            topology: energy.graph_topology(),
            grad_history: &[],
            delta_history: &[],
            proposed_delta_history: &[],
            diag_hessian: Some(&h_f32),
            fiber_kind: None,
        };
        let op = slot.build_spd_operator(&input).expect("build GEODE SPD op");

        let cfg = AdjointConfig {
            max_cg_iters: 300,
            cg_tol: 1e-8,
            tikhonov_damping: 0.0,
        };
        let adj_cg =
            solve_implicit_adjoint(&inv_mass, &energy, &q_star, &dloss_dq, &dgrad_dtheta, &cfg)
                .expect("unpreconditioned CG");
        let adj_geo = solve_implicit_adjoint_preconditioned(
            &inv_mass,
            &energy,
            &q_star,
            &dloss_dq,
            &dgrad_dtheta,
            &cfg,
            Some(&op),
        )
        .expect("GEODE SPD-PCG");

        assert!(adj_cg.converged && adj_geo.converged);
        assert!(
            adj_geo.cg_iters * 2 < adj_cg.cg_iters,
            "GEODE SPD-PCG ({} iters) should be >2x fewer iterations than unpreconditioned CG ({} iters)",
            adj_geo.cg_iters,
            adj_cg.cg_iters
        );
        let dot: f64 = adj_cg
            .adjoint_w
            .iter()
            .zip(&adj_geo.adjoint_w)
            .map(|(a, b)| a * b)
            .sum();
        let n1 = adj_cg.adjoint_w.iter().map(|x| x * x).sum::<f64>().sqrt();
        let n2 = adj_geo.adjoint_w.iter().map(|x| x * x).sum::<f64>().sqrt();
        let cos_sim = dot / (n1 * n2);
        assert!(
            cos_sim > 0.999_99,
            "Adjoint cosine similarity too low: {cos_sim}"
        );
        assert!(
            (adj_cg.param_grad[0] - adj_geo.param_grad[0]).abs()
                / (adj_cg.param_grad[0].abs() + 1e-9)
                < 1e-4
        );
    }

    #[test]
    fn geode_preconditioned_lbfgs_outperforms_lbfgs_on_stiff_nonlinear_mesh() {
        use crate::{
            GuardedVariationalDriver, LbfgsPhysicsOptimizer, OptimizeConfig, OracleContext,
            PhysicsOptimizer, VariationalDriverMode, VariationalEnergy, VariationalState,
        };

        struct StiffNonlinearCloth {
            rest: Vec<[f64; 3]>,
            edges: Vec<(usize, usize, f64)>,
            q_tilde: Vec<f64>,
            mass: Vec<f64>,
            inv_h2: f64,
            k_spring: f64,
            topo: GraphTopologyOwned,
        }

        impl VariationalEnergy for StiffNonlinearCloth {
            fn evaluate(&self, q: &[f64]) -> crate::EnergyEvaluation {
                let n = self.rest.len();
                let mut e = 0.0;
                let mut g = vec![0.0; n * 3];
                for i in 0..n {
                    let m = self.mass[i];
                    if m <= 0.0 {
                        continue;
                    }
                    let c = m * self.inv_h2;
                    for a in 0..3 {
                        let d = q[i * 3 + a] - self.q_tilde[i * 3 + a];
                        e += 0.5 * c * d * d;
                        g[i * 3 + a] += c * d;
                    }
                }
                for &(u, v, l0) in &self.edges {
                    let dx = [
                        q[v * 3] - q[u * 3],
                        q[v * 3 + 1] - q[u * 3 + 1],
                        q[v * 3 + 2] - q[u * 3 + 2],
                    ];
                    let dist = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
                    let strain = dist - l0;
                    e += 0.5 * self.k_spring * strain * strain;
                    if dist > 1e-12 {
                        let s = self.k_spring * strain / dist;
                        for a in 0..3 {
                            let f = s * dx[a];
                            if self.mass[u] > 0.0 {
                                g[u * 3 + a] -= f;
                            }
                            if self.mass[v] > 0.0 {
                                g[v * 3 + a] += f;
                            }
                        }
                    }
                }
                crate::EnergyEvaluation {
                    energy: e,
                    residual_grad: g,
                }
            }

            fn graph_topology(&self) -> Option<crate::GraphTopologyRef<'_>> {
                Some(self.topo.as_ref())
            }

            fn diagonal_hessian(&self, _q: &[f64]) -> Option<Vec<f64>> {
                let n = self.rest.len();
                let mut h = vec![0.0; n * 3];
                for i in 0..n {
                    if self.mass[i] > 0.0 {
                        let c = self.mass[i] * self.inv_h2;
                        h[i * 3..i * 3 + 3].fill(c);
                    }
                }
                for &(u, v, _) in &self.edges {
                    for idx in [u, v] {
                        if self.mass[idx] > 0.0 {
                            for a in 0..3 {
                                h[idx * 3 + a] += self.k_spring;
                            }
                        }
                    }
                }
                Some(h)
            }
        }

        let side = 16usize;
        let n = side * side;
        let spacing = 0.1f64;
        let mut rest = Vec::with_capacity(n);
        for r in 0..side {
            for c in 0..side {
                rest.push([c as f64 * spacing, 0.0, r as f64 * spacing]);
            }
        }
        let mut tris = Vec::new();
        let mut edge_set = std::collections::BTreeSet::new();
        for r in 0..side - 1 {
            for c in 0..side - 1 {
                let a = r * side + c;
                let b = a + 1;
                let d = a + side;
                let e = d + 1;
                tris.push([a as u32, b as u32, e as u32]);
                tris.push([a as u32, e as u32, d as u32]);
                for (u, v) in [(a, b), (b, e), (e, a), (e, d), (d, a)] {
                    let key = if u < v { (u, v) } else { (v, u) };
                    edge_set.insert(key);
                }
            }
        }
        let edges: Vec<(usize, usize, f64)> = edge_set
            .into_iter()
            .map(|(u, v)| {
                let d = [
                    rest[v][0] - rest[u][0],
                    rest[v][1] - rest[u][1],
                    rest[v][2] - rest[u][2],
                ];
                (u, v, (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
            })
            .collect();

        let dt = 1.0 / 60.0;
        let k_spring = 1.0e5f64;
        let topo = GraphTopologyOwned::from_triangles(n, &tris, &rest, k_spring as f32);
        let mut q = Vec::with_capacity(n * 3);
        let mut q_tilde = Vec::with_capacity(n * 3);
        let mut inv_mass = Vec::with_capacity(n * 3);
        let mut mass = Vec::with_capacity(n);
        for (i, &p) in rest.iter().enumerate() {
            let pinned = i < side;
            let m = if pinned { 0.0 } else { 0.02 };
            let im = if pinned { 0.0 } else { 1.0 / m };
            mass.push(m);
            inv_mass.extend_from_slice(&[im, im, im]);
            let sag = if pinned {
                0.0
            } else {
                -0.015 * ((i / side) as f64 / side as f64)
            };
            let lateral = if pinned {
                0.0
            } else {
                0.004 * (i as f64 * 0.7).sin()
            };
            q.extend_from_slice(&[p[0] + lateral, p[1] + sag, p[2]]);
            q_tilde.extend_from_slice(&[p[0] + lateral, p[1] + sag - 9.81 * dt * dt, p[2]]);
        }
        let state = VariationalState {
            q: q.clone(),
            q_tilde: q_tilde.clone(),
            inv_mass,
            dt,
        };
        let energy = StiffNonlinearCloth {
            rest,
            edges,
            q_tilde,
            mass,
            inv_h2: 1.0 / (dt * dt),
            k_spring,
            topo,
        };
        let cfg = OptimizeConfig {
            max_iters: 30,
            grad_tol: 1e-6,
            require_monotone_descent: true,
        };
        let ctx = OracleContext::default();

        let cap = build_geode_capsule("kerf.geode.plbfgs", GeodeHyper::nano(), true, 13)
            .expect("build nano GEODE capsule");
        let slot: Arc<dyn VariationalStepSlot> =
            Arc::new(CapsuleGeodeSlot::new(Arc::new(cap)).expect("load GEODE slot"));

        let plbfgs_driver = GuardedVariationalDriver::new(
            Arc::clone(&slot),
            None,
            Arc::new(LbfgsPhysicsOptimizer::default()),
        );
        assert!(matches!(
            plbfgs_driver.mode(),
            VariationalDriverMode::PreconditionedLbfgs {
                refresh_every: 12,
                history: 7
            }
        ));
        let direct_driver =
            GuardedVariationalDriver::new(slot, None, Arc::new(LbfgsPhysicsOptimizer::default()))
                .with_mode(VariationalDriverMode::DirectStep);
        let pure_lbfgs = LbfgsPhysicsOptimizer::default();

        let out_plbfgs = plbfgs_driver
            .minimize(&state, &energy, &cfg, &ctx)
            .expect("P-LBFGS succeeds");
        let out_direct = direct_driver
            .minimize(&state, &energy, &cfg, &ctx)
            .expect("DirectStep succeeds");
        let out_lbfgs = pure_lbfgs
            .minimize(&state, &energy, &cfg, &ctx)
            .expect("pure L-BFGS succeeds");

        assert!(
            !out_plbfgs.fallback_used,
            "GEODE P-LBFGS should not trigger fallback on stiff nonlinear springs"
        );
        assert!(out_plbfgs.final_energy <= out_plbfgs.initial_energy);
        assert!(out_direct.final_energy <= out_direct.initial_energy);
        assert!(
            out_plbfgs.final_energy < out_lbfgs.final_energy,
            "GEODE P-LBFGS ({:.4e}) should beat pure L-BFGS ({:.4e})",
            out_plbfgs.final_energy,
            out_lbfgs.final_energy
        );
        // Pinned DOFs remain bit-for-bit unchanged.
        for i in 0..side * 3 {
            assert_eq!(out_plbfgs.q[i].to_bits(), q[i].to_bits());
            assert_eq!(out_direct.q[i].to_bits(), q[i].to_bits());
        }
    }

    #[test]
    fn geode_fiber_kind_edge_kind_pure_stalk_amg_isotropy_and_o3_equivariance() {
        let n = 12usize;
        let q: Vec<f32> = (0..n)
            .flat_map(|i| {
                let x = (i % 4) as f32 * 0.4;
                let y = (i / 4) as f32 * 0.4;
                let z = 0.05 * (i as f32 * 1.1).sin();
                [x, y, z]
            })
            .collect();
        let inv_mass = vec![1.0f32; n * 3];
        let grad: Vec<f32> = (0..n * 3).map(|i| ((i as f32) * 0.37).sin()).collect();
        // Mix all 4 fiber kinds: 3 nodes each.
        let fiber_kind: Vec<u8> = (0..n)
            .map(|i| match i / 3 {
                0 => GEODE_FIBER_DEFORMABLE,
                1 => GEODE_FIBER_RIGID_LINEAR,
                2 => GEODE_FIBER_RIGID_ANGULAR,
                _ => GEODE_FIBER_COSSERAT_ROD,
            })
            .collect();

        // Build CSR with intra-stalk edges AND very stiff cross-stalk edges (contact & coupling)
        // plus duplicate edge pairs with different edge_kind to test deterministic max-merge.
        let mut adj: Vec<Vec<(u32, f32, f32, u8)>> = vec![Vec::new(); n];
        let mut add = |u: usize, v: usize, k: f32, kind: u8| {
            let d = [
                q[v * 3] - q[u * 3],
                q[v * 3 + 1] - q[u * 3 + 1],
                q[v * 3 + 2] - q[u * 3 + 2],
            ];
            let l0 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-4);
            adj[u].push((v as u32, l0, k, kind));
            adj[v].push((u as u32, l0, k, kind));
        };
        for block in 0..4 {
            let b = block * 3;
            add(b, b + 1, 500.0, GEODE_EDGE_ELASTIC);
            add(b + 1, b + 2, 500.0, GEODE_EDGE_BENDING);
        }
        // Very stiff cross-stalk edges attempting to merge distinct fiber kinds.
        add(2, 3, 1.0e6, GEODE_EDGE_CONTACT);
        add(5, 6, 1.0e6, GEODE_EDGE_COUPLING);
        add(8, 9, 1.0e6, GEODE_EDGE_CONTACT);
        // Duplicate edge (0, 1) with higher edge_kind to verify max-merge determinism.
        add(0, 1, 250.0, GEODE_EDGE_COUPLING);

        let mut row_ptr = vec![0u32];
        let mut col_idx = Vec::new();
        let mut edge_rest_len = Vec::new();
        let mut edge_stiffness = Vec::new();
        let mut edge_kind = Vec::new();
        for nbrs in &adj {
            for &(j, l, k, kind) in nbrs {
                col_idx.push(j);
                edge_rest_len.push(l);
                edge_stiffness.push(k);
                edge_kind.push(kind);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        let topo = GraphTopologyOwned {
            row_ptr,
            col_idx,
            edge_rest_len,
            edge_stiffness,
            edge_kind,
            transverse_stiffness_ratio: 0.05,
        };
        let input = VariationalStepInput {
            q: &q,
            q_tilde: &q,
            inv_mass: &inv_mass,
            grad: &grad,
            dt: 1.0 / 60.0,
            iteration: 0,
            topology: Some(topo.as_ref()),
            grad_history: &[],
            delta_history: &[],
            proposed_delta_history: &[],
            diag_hessian: None,
            fiber_kind: Some(&fiber_kind),
        };

        let graph = GeodeSheafGraph::from_step_input(&input);
        assert_eq!(graph.fiber_kind, fiber_kind);
        // Edges must be strictly sorted and deduplicated in (src, dst) order.
        for w in graph.edges.windows(2) {
            assert!(
                (w[0].src, w[0].dst) < (w[1].src, w[1].dst),
                "edges must be strictly sorted and unique"
            );
        }
        let e01 = graph
            .edges
            .iter()
            .find(|e| e.src == 0 && e.dst == 1)
            .expect("edge (0,1) exists");
        assert_eq!(e01.edge_kind, GEODE_EDGE_COUPLING);
        assert!((e01.stiffness - 375.0).abs() < 1e-3);

        // AMG hierarchy must NEVER aggregate across distinct fiber_kinds.
        let hier = build_geode_amg_hierarchy(&graph, 3, 1e-6);
        assert!(hier.levels.len() >= 2, "expected at least one coarse level");
        for lvl in 1..hier.levels.len() {
            let prev = &hier.levels[lvl - 1];
            let f2c = hier.levels[lvl]
                .fine_to_coarse
                .as_ref()
                .expect("coarse level must have fine_to_coarse");
            let mut cluster_kind: Vec<Option<u8>> = vec![None; hier.levels[lvl].num_nodes];
            for (i, &c) in f2c.iter().enumerate() {
                let fk = prev.fiber_kind[i];
                if let Some(prev_fk) = cluster_kind[c as usize] {
                    assert_eq!(
                        prev_fk, fk,
                        "AMG level {lvl} merged distinct fiber_kinds {prev_fk} and {fk} into cluster {c}"
                    );
                } else {
                    cluster_kind[c as usize] = Some(fk);
                }
            }
        }

        // Exact O(3) equivariance + SPD symmetry on mixed fiber_kind / edge_kind graph,
        // and parity between build_spd_operator and build_spd_operator_from_graph.
        let cap = build_geode_capsule("kerf.geode.mixed", GeodeHyper::nano(), true, 17)
            .expect("build nano GEODE capsule");
        let slot = CapsuleGeodeSlot::new(Arc::new(cap)).expect("load GEODE slot");
        let op_input = slot.build_spd_operator(&input).expect("op from input");
        let g_phys: Vec<[f32; 3]> = (0..n)
            .map(|i| [grad[i * 3], grad[i * 3 + 1], grad[i * 3 + 2]])
            .collect();
        let op_graph = slot
            .build_spd_operator_from_graph(&graph, &g_phys)
            .expect("op from graph");

        let x: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.53).sin()).collect();
        let y: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.89).cos()).collect();
        let mut px_in = vec![0.0f64; n * 3];
        let mut px_gr = vec![0.0f64; n * 3];
        let mut py_gr = vec![0.0f64; n * 3];
        op_input.apply_spd(&x, &mut px_in).unwrap();
        op_graph.apply_spd(&x, &mut px_gr).unwrap();
        op_graph.apply_spd(&y, &mut py_gr).unwrap();

        for (&a, &b) in px_in.iter().zip(&px_gr) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "graph vs input op must match bit-for-bit"
            );
        }
        let xpy: f64 = x.iter().zip(&py_gr).map(|(a, b)| a * b).sum();
        let ypx: f64 = y.iter().zip(&px_gr).map(|(a, b)| a * b).sum();
        let sym_err = (xpy - ypx).abs() / (xpy.abs().max(ypx.abs()).max(1e-12));
        assert!(sym_err < 1e-6, "mixed-kind SPD symmetry error {sym_err}");
        let xpx: f64 = x.iter().zip(&px_gr).map(|(a, b)| a * b).sum();
        assert!(
            xpx > 0.0,
            "mixed-kind operator must be SPD: x^T P x = {xpx}"
        );

        // O(3) equivariance check under improper orthogonal matrix R (det = -1) on mixed-kind input.
        let rot = [-0.36f32, 0.48, 0.80, 0.80, 0.60, 0.00, -0.48, 0.64, -0.60];
        let rot_flat = |src: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; src.len()];
            for i in 0..n {
                let r = mat3_mul_vec(&rot, [src[i * 3], src[i * 3 + 1], src[i * 3 + 2]]);
                out[i * 3..i * 3 + 3].copy_from_slice(&r);
            }
            out
        };
        let q_rot = rot_flat(&q);
        let g_rot = rot_flat(&grad);
        let input_rot = VariationalStepInput {
            q: &q_rot,
            q_tilde: &q_rot,
            inv_mass: &inv_mass,
            grad: &g_rot,
            dt: input.dt,
            iteration: 0,
            topology: Some(topo.as_ref()),
            grad_history: &[],
            delta_history: &[],
            proposed_delta_history: &[],
            diag_hessian: None,
            fiber_kind: Some(&fiber_kind),
        };
        let mut dq = vec![0.0f32; n * 3];
        let mut dq_rot = vec![0.0f32; n * 3];
        slot.propose_delta(&input, &mut dq).unwrap();
        slot.propose_delta(&input_rot, &mut dq_rot).unwrap();
        let r_dq = rot_flat(&dq);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (a, b) in r_dq.iter().zip(&dq_rot) {
            let d = (*a - *b) as f64;
            num += d * d;
            den += (*a as f64) * (*a as f64);
        }
        assert!(
            num.sqrt() / den.sqrt().max(1e-12) < 1e-5,
            "mixed-kind O(3) equivariance error too high"
        );

        // Isotropic DEC cotangent contract: from_csr_weights sets transverse_stiffness_ratio = 1.0,
        // so d_stiff[i] must be isotropic (k_perp == k_par => off-diagonals ~ 0, equal diagonal).
        let rest_2 = [[0.0, 0.0, 0.0], [1.0, 2.0, -0.5]];
        let csr_topo =
            GraphTopologyOwned::from_csr_weights(&[0, 1, 2], &[1, 0], &[3.5, 3.5], &rest_2, 10.0);
        assert!((csr_topo.transverse_stiffness_ratio - 1.0).abs() < 1e-6);
        let q2 = [0.0f32, 0.0, 0.0, 1.0, 2.0, -0.5];
        let im2 = [1.0f32; 6];
        let g2 = [0.0f32; 6];
        let inp2 = VariationalStepInput {
            q: &q2,
            q_tilde: &q2,
            inv_mass: &im2,
            grad: &g2,
            dt: 1.0,
            iteration: 0,
            topology: Some(csr_topo.as_ref()),
            grad_history: &[],
            delta_history: &[],
            proposed_delta_history: &[],
            diag_hessian: None,
            fiber_kind: None,
        };
        let g_iso = GeodeSheafGraph::from_step_input(&inp2);
        let dp = g_iso.d_phys[0];
        let dm = g_iso.d_mass.as_ref().expect("d_mass present")[0];
        let ds: [f32; 9] = std::array::from_fn(|k| dp[k] - dm[k]);
        assert!(
            (ds[0] - 35.0).abs() < 1e-4
                && (ds[4] - 35.0).abs() < 1e-4
                && (ds[8] - 35.0).abs() < 1e-4
        );
        assert!(ds[1].abs() < 1e-5 && ds[2].abs() < 1e-5 && ds[5].abs() < 1e-5);
    }

    #[test]
    fn geode_model_version_convention_and_noncommercial_license_contract() {
        assert_eq!(parse_geode_model_version("1.0").unwrap(), (1, 0));
        assert_eq!(parse_geode_model_version("1.1").unwrap(), (1, 1));
        assert_eq!(parse_geode_model_version("2.0.0").unwrap(), (2, 0));
        assert_eq!(parse_geode_model_version("2.1.3").unwrap(), (2, 1));
        assert!(check_geode_model_version("1.0").is_ok());
        assert!(check_geode_model_version("1.1").is_ok());
        assert!(check_geode_model_version("2.0").is_ok());
        assert!(check_geode_model_version("2.0.0").is_ok());
        for bad in ["v1", "v2.0", "2", "", "3.0", "0.9", "2.x"] {
            assert!(
                check_geode_model_version(bad).is_err(),
                "version '{bad}' must be rejected by GEODE 1.x/2.x runtime"
            );
        }

        // GEODE 2.0 Nano, Track 5 SPD-Core (no momentum head / GRU), and legacy 1.x Nano all load cleanly.
        let cap = build_geode_capsule("kerf.geode.nano", GeodeHyper::nano(), true, 11).unwrap();
        assert_eq!(cap.manifest.version, GEODE_MODEL_VERSION);
        assert_eq!(
            cap.manifest.metadata.get("license").map(String::as_str),
            Some(GEODE_NONCOMMERCIAL_LICENSE)
        );
        let slot = CapsuleGeodeSlot::new(Arc::new(cap.clone())).unwrap();
        assert!(slot.has_momentum_head() && slot.has_sgs_flux_head());

        let cap_spd =
            build_geode_capsule("kerf.geode.spd_core", GeodeHyper::spd_core(), true, 12).unwrap();
        let slot_spd = CapsuleGeodeSlot::new(Arc::new(cap_spd)).unwrap();
        assert!(!slot_spd.has_momentum_head() && slot_spd.has_sgs_flux_head());

        let cap_v1 =
            build_geode_capsule("kerf.geode.v1_nano", GeodeHyper::v1_nano(), true, 13).unwrap();
        assert_eq!(cap_v1.manifest.version, "1.0");
        let slot_v1 = CapsuleGeodeSlot::new(Arc::new(cap_v1)).unwrap();
        assert!(!slot_v1.hyper().is_v2() && !slot_v1.has_sgs_flux_head());

        let mut cap_v30 = cap.clone();
        cap_v30.manifest.version = "3.0".to_owned();
        assert!(CapsuleGeodeSlot::new(Arc::new(cap_v30)).is_err());

        let mut cap_legacy = cap;
        cap_legacy.manifest.version = "v1".to_owned();
        assert!(CapsuleGeodeSlot::new(Arc::new(cap_legacy)).is_err());

        // Trait-level build_spd_operator_from_graph matches concrete CapsuleGeodeSlot method.
        let graph = GeodeSheafGraph {
            num_nodes: 2,
            fiber_kind: vec![GEODE_FIBER_RIGID_LINEAR, GEODE_FIBER_DEFORMABLE],
            free_mask: vec![true, true],
            d_phys: vec![[2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0]; 2],
            d_mass: Some(vec![[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]; 2]),
            stiff_ratio: vec![0.5, 0.5],
            edges: vec![GeodeSheafEdge {
                src: 0,
                dst: 1,
                stiffness: 100.0,
                rest_len: 0.5,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.0,
                edge_kind: GEODE_EDGE_COUPLING,
                iso_ratio: 0.5,
            }],
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: Some(vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
            nullspace_zero_mean: None,
        };
        let g_phys = [[1.0f32, -0.5, 0.25], [-0.4, 0.8, -0.2]];
        let trait_ref: &dyn VariationalStepSlot = &slot;
        let op_trait = trait_ref
            .build_spd_operator_from_graph(&graph, &g_phys)
            .expect("trait returns Some")
            .expect("trait SPD build succeeds");
        let op_direct = slot.build_spd_operator_from_graph(&graph, &g_phys).unwrap();
        let x = [0.3f64, -0.7, 0.5, 0.9, -0.2, 0.4];
        let mut y_t = [0.0f64; 6];
        let mut y_d = [0.0f64; 6];
        op_trait.apply_spd(&x, &mut y_t).unwrap();
        op_direct.apply_spd(&x, &mut y_d).unwrap();
        assert_eq!(y_t, y_d);
    }

    #[test]
    fn geode_v2_grade0_neumann_fsi_spd_and_generic_sgs_passivity() {
        let cap = if let Ok(path) = std::env::var("KERF_GEODE_KMDL") {
            let bytes = std::fs::read(&path).expect("read KERF_GEODE_KMDL capsule");
            ModelCapsule::from_bytes(&bytes).expect("verify real .kmdl SHA-256 and F16 slab")
        } else {
            build_geode_capsule("kerf.geode.v2_fluid", GeodeHyper::nano(), true, 77).unwrap()
        };
        let slot = CapsuleGeodeSlot::new(Arc::new(cap)).expect("load GEODE 2.0 capsule");

        // 1. Grade-0 closed-Neumann fluid brick chain (4 scalar cells) coupled via Cross-Grade FSI to 2 solid nodes.
        let n = 6usize;
        let fiber_kind = vec![
            GEODE_FIBER_SCALAR_FIELD,
            GEODE_FIBER_SCALAR_FIELD,
            GEODE_FIBER_SCALAR_FIELD,
            GEODE_FIBER_SCALAR_FIELD,
            GEODE_FIBER_DEFORMABLE,
            GEODE_FIBER_DEFORMABLE,
        ];
        let d_phys = vec![
            [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0],
            [20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0],
        ];
        let edges = vec![
            GeodeSheafEdge {
                src: 0,
                dst: 1,
                stiffness: 2.0,
                rest_len: 0.25,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.0,
                edge_kind: GEODE_EDGE_SCALAR_FLUX,
                iso_ratio: 1.0,
            },
            GeodeSheafEdge {
                src: 1,
                dst: 2,
                stiffness: 2.0,
                rest_len: 0.25,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.0,
                edge_kind: GEODE_EDGE_SCALAR_FLUX,
                iso_ratio: 1.0,
            },
            GeodeSheafEdge {
                src: 2,
                dst: 3,
                stiffness: 2.0,
                rest_len: 0.25,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.0,
                edge_kind: GEODE_EDGE_SCALAR_FLUX,
                iso_ratio: 1.0,
            },
            GeodeSheafEdge {
                src: 3,
                dst: 4,
                stiffness: 8.0,
                rest_len: 0.25,
                edge_dir: [0.0, 1.0, 0.0],
                strain: 0.0,
                edge_kind: GEODE_EDGE_FSI_COUPLE,
                iso_ratio: 0.5,
            },
            GeodeSheafEdge {
                src: 4,
                dst: 5,
                stiffness: 50.0,
                rest_len: 0.25,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.0,
                edge_kind: GEODE_EDGE_ELASTIC,
                iso_ratio: 1.0,
            },
        ];
        let graph = GeodeSheafGraph {
            num_nodes: n,
            fiber_kind,
            free_mask: vec![true; n],
            d_phys,
            d_mass: None,
            stiff_ratio: vec![1.0; n],
            edges,
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: None,
            nullspace_zero_mean: Some(vec![true, true, true, true, false, false]),
        };
        let g_phys = [
            [2.0f32, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [-1.5, 0.0, 0.0],
            [0.3, -0.7, 0.4],
            [-0.2, 0.5, -0.3],
        ];
        let op = slot
            .build_spd_operator_from_graph(&graph, &g_phys)
            .expect("build Grade-0 + Cross-Grade FSI SPD operator");

        let mut u = vec![0.0f64; n * 3];
        let mut v = vec![0.0f64; n * 3];
        for i in 0..4 {
            u[i * 3] = [1.2, -0.5, 0.3, -1.0][i];
            v[i * 3] = [-0.7, 0.9, -0.4, 0.2][i];
        }
        for i in 4..6 {
            for a in 0..3 {
                u[i * 3 + a] = ((i * 3 + a) as f64 * 0.41).sin();
                v[i * 3 + a] = ((i * 3 + a) as f64 * 0.73).cos();
            }
        }
        let mut pu = vec![0.0f64; n * 3];
        let mut pv = vec![0.0f64; n * 3];
        op.apply_spd(&u, &mut pu).unwrap();
        op.apply_spd(&v, &mut pv).unwrap();
        // Grade-0 lanes 1 & 2 must be identically zero and mean over scalar nodes must be zero.
        for i in 0..4 {
            assert_eq!(pu[i * 3 + 1], 0.0);
            assert_eq!(pu[i * 3 + 2], 0.0);
        }
        let scalar_mean: f64 = (0..4).map(|i| pu[i * 3]).sum::<f64>() / 4.0;
        assert!(
            scalar_mean.abs() < 1e-6,
            "closed-Neumann scalar mean must vanish, got {scalar_mean}"
        );
        let upv: f64 = u.iter().zip(&pv).map(|(a, b)| a * b).sum();
        let vpu: f64 = v.iter().zip(&pu).map(|(a, b)| a * b).sum();
        let upu: f64 = u.iter().zip(&pu).map(|(a, b)| a * b).sum();
        assert!(
            (upv - vpu).abs() / (upv.abs().max(vpu.abs()).max(1e-12)) < 1e-5,
            "Grade-0 + FSI operator must be symmetric: upv={upv} vpu={vpu}"
        );
        assert!(upu > 0.0, "Grade-0 + FSI operator must be strictly SPD");

        // 2. Track 6 GENERIC conservative-flux SGS: exact momentum conservation & KE passivity.
        let mut u_bricks = vec![
            [3.0f32, -1.2, 0.5],
            [-1.5, 2.4, -0.8],
            [0.8, -0.6, 2.1],
            [-2.3, -0.6, -1.8],
        ];
        let sgs_edges = vec![
            (0u32, 1u32, [1.0f32, 0.0, 0.0], 0.25f32),
            (1, 2, [0.0, 1.0, 0.0], 0.25),
            (2, 3, [0.0, 0.0, 1.0], 0.25),
            (0, 3, [1.0, 0.0, 0.0], 0.25),
        ];
        let rep = slot
            .apply_sgs_flux(&mut u_bricks, &sgs_edges, 1.0 / 60.0, 0.25)
            .expect("GEODE 2.0 slot exposes Track 6 SGS flux head");
        assert!(
            rep.momentum_drift < 1e-5,
            "GENERIC SGS must conserve momentum identically, drift={}",
            rep.momentum_drift
        );
        assert!(
            rep.ke_after <= rep.ke_before + 1e-6,
            "GENERIC SGS must be discrete-time energy passive: before={} after={}",
            rep.ke_before,
            rep.ke_after
        );
    }

    #[test]
    fn geode_v2_track1_6dof_coarse_rigid_nullspace_rrt_and_fsi_flip() {
        // 3D free-floating bar (6 x 2 x 2 = 24 nodes): coarse levels MUST use 6-DOF stalks,
        // satisfy R R^T == P_active, and preserve any rigid-body mode S_1(D^{1/2} u_rigid) == D^{1/2} u_rigid!
        let (nx, ny, nz) = (6usize, 2usize, 2usize);
        let n = nx * ny * nz;
        let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
        let mut node_pos = Vec::with_capacity(n);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    node_pos.push([x as f32 * 0.4, y as f32 * 0.4, z as f32 * 0.4]);
                }
            }
        }
        let mut edges = Vec::new();
        let mut d_phys = vec![[10.0f32, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 9.0]; n];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = idx(x, y, z);
                    for (dx, dy, dz) in [
                        (1, 0, 0),
                        (0, 1, 0),
                        (0, 0, 1),
                        (1, 1, 0),
                        (1, 0, 1),
                        (0, 1, 1),
                        (1, 1, 1),
                    ] {
                        if x + dx < nx && y + dy < ny && z + dz < nz {
                            let v = idx(x + dx, y + dy, z + dz);
                            let d = [
                                node_pos[v][0] - node_pos[u][0],
                                node_pos[v][1] - node_pos[u][1],
                                node_pos[v][2] - node_pos[u][2],
                            ];
                            let (dir, len) = sheaf::safe_unit3(d, 1e-8);
                            let k = 200.0 / len.max(1e-4);
                            for node in [u, v] {
                                for r in 0..3 {
                                    for col in 0..3 {
                                        let a = if r == col { 0.8 } else { 0.0 };
                                        d_phys[node][r * 3 + col] += k * (0.2 * dir[r] * dir[col] + a);
                                    }
                                }
                            }
                            edges.push(GeodeSheafEdge {
                                src: u as u32,
                                dst: v as u32,
                                stiffness: k,
                                rest_len: len,
                                edge_dir: dir,
                                strain: 0.0,
                                edge_kind: GEODE_EDGE_ELASTIC,
                                iso_ratio: 0.8,
                            });
                        }
                    }
                }
            }
        }
        let graph = GeodeSheafGraph {
            num_nodes: n,
            fiber_kind: vec![GEODE_FIBER_DEFORMABLE; n],
            free_mask: vec![true; n],
            d_phys,
            d_mass: Some(vec![[5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0]; n]),
            stiff_ratio: vec![0.95; n],
            edges,
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: Some(node_pos),
            nullspace_zero_mean: None,
        };

        let hier = build_geode_amg_hierarchy_with_opts(&graph, 3, 1e-8, true, true);
        assert!(hier.levels.len() >= 2);
        assert_eq!(hier.levels[0].dof_dim, 3);
        assert_eq!(hier.levels[1].dof_dim, 6);

        // Verify exact R R^T == P_active per coarse aggregate on every coarse level.
        for lvl in hier.levels.iter().skip(1) {
            let f2c = lvl.fine_to_coarse.as_ref().unwrap();
            let rb = lvl.r_blocks.as_ref().unwrap();
            let (d, df) = (lvl.dof_dim, lvl.r_fine_dof);
            let mut rrt = vec![0.0f64; lvl.num_nodes * d * d];
            for (i, &c) in f2c.iter().enumerate() {
                let c = c as usize;
                let r_i = &rb[i * d * df..(i + 1) * d * df];
                for r in 0..d {
                    for col in 0..d {
                        let mut acc = 0.0f64;
                        for k in 0..df {
                            acc += f64::from(r_i[r * df + k]) * f64::from(r_i[col * df + k]);
                        }
                        rrt[c * d * d + r * d + col] += acc;
                    }
                }
            }
            for (got, &exp) in rrt.iter().zip(&lvl.p_active) {
                assert!(
                    (got - f64::from(exp)).abs() < 1e-4,
                    "R R^T mismatch: got={got} expected={exp}"
                );
            }
        }

        // Verify coarse 6-DOF Sheaf smoother preserves ANY global rigid-body motion with eigenvalue 1.0!
        let cap = build_geode_capsule("kerf.geode.track1", GeodeHyper::nano(), false, 19).unwrap();
        let slot = CapsuleGeodeSlot::new(Arc::new(cap)).unwrap();
        let g_phys: Vec<[f32; 3]> = (0..n)
            .map(|i| [((i as f32) * 0.3).sin(), ((i as f32) * 0.7).cos(), 0.2])
            .collect();
        let op = slot.build_spd_operator_from_graph(&graph, &g_phys).unwrap();
        let c1 = &op.caches[1];
        let lvl1 = &c1.level;
        assert_eq!(lvl1.dof_dim, 6);
        // Verify independent rotational c_diag0_rot head is wired on 6-DOF coarse levels.
        assert!(
            c1.c_diag0_rot
                .iter()
                .zip(&c1.c_diag0_pol)
                .any(|(r, p)| (r - p).abs() > 1e-6),
            "v2 7-output spd_head should produce distinct c_diag0_rot and c_diag0_pol"
        );
        let p_c = lvl1.node_pos.as_ref().unwrap();
        let l_c = lvl1.coarse_radius.as_ref().unwrap();
        let t0 = [0.3f64, -0.7, 1.1];
        let w0 = [-0.5f64, 0.2, 0.9];
        let mut v_rigid = Vec::with_capacity(lvl1.num_nodes);
        for i in 0..lvl1.num_nodes {
            let p = [f64::from(p_c[i][0]), f64::from(p_c[i][1]), f64::from(p_c[i][2])];
            let u_pol = [
                t0[0] + w0[1] * p[2] - w0[2] * p[1],
                t0[1] + w0[2] * p[0] - w0[0] * p[2],
                t0[2] + w0[0] * p[1] - w0[1] * p[0],
            ];
            let lc = f64::from(l_c[i]);
            let u6 = [u_pol[0], u_pol[1], u_pol[2], lc * w0[0], lc * w0[1], lc * w0[2]];
            let ds = lvl1.block(&lvl1.d_sqrt, i);
            let mut vw = [0.0f64; 6];
            for r in 0..6 {
                for col in 0..6 {
                    vw[r] += f64::from(ds[r * 6 + col]) * u6[col];
                }
            }
            v_rigid.push(vw);
        }
        let mut sv = Vec::new();
        let mut lap = Vec::new();
        operator::apply_symmetric_sheaf_filter_into(
            c1,
            (&c1.edge_w_par, &c1.edge_w_perp),
            (true, true),
            &v_rigid,
            &mut sv,
            &mut lap,
        );
        let max_drift = v_rigid
            .iter()
            .zip(&sv)
            .flat_map(|(a, b)| (0..6).map(move |k| (a[k] - b[k]).abs()))
            .fold(0.0f64, f64::max);
        assert!(
            max_drift < 1e-4,
            "Coarse 6-DOF rigid-body nullspace drift too high: {max_drift:.3e}"
        );

        // Verify global SPD symmetry & positivity with 6-DOF coarse + rigid_pairs 6x6 whitening!
        let mut r6_graph = graph.clone();
        r6_graph.fiber_kind[0] = GEODE_FIBER_RIGID_LINEAR;
        r6_graph.fiber_kind[1] = GEODE_FIBER_RIGID_ANGULAR;
        let mut d6 = [0.0f32; 36];
        for a in 0..6 {
            d6[a * 6 + a] = 40.0 + (a as f32) * 5.0;
        }
        d6[4] = 4.0;
        d6[24] = 4.0;
        r6_graph.rigid_pairs = Some(vec![[0, 1]]);
        r6_graph.d_rigid6 = Some(vec![d6]);
        let op6 = slot
            .build_spd_operator_from_graph(&r6_graph, &g_phys)
            .unwrap();
        let u: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.29).sin()).collect();
        let v: Vec<f64> = (0..n * 3).map(|i| ((i as f64) * 0.61).cos()).collect();
        let (mut pu, mut pv) = (vec![0.0; n * 3], vec![0.0; n * 3]);
        op6.apply_spd(&u, &mut pu).unwrap();
        op6.apply_spd(&v, &mut pv).unwrap();
        let upv: f64 = u.iter().zip(&pv).map(|(a, b)| a * b).sum();
        let vpu: f64 = v.iter().zip(&pu).map(|(a, b)| a * b).sum();
        let upu: f64 = u.iter().zip(&pu).map(|(a, b)| a * b).sum();
        assert!((upv - vpu).abs() / upv.abs().max(1e-12) < 1e-5);
        assert!(upu > 0.0);

        // Verify Cross-Grade FSI edge flip invariance: (scalar->solid, +n) == (solid->scalar, -n).
        let mk_fsi = |flip: bool| {
            let (src, dst, dir) = if flip {
                (1u32, 0u32, [0.0, -1.0, 0.0])
            } else {
                (0u32, 1u32, [0.0, 1.0, 0.0])
            };
            GeodeSheafGraph {
                num_nodes: 2,
                fiber_kind: vec![GEODE_FIBER_SCALAR_FIELD, GEODE_FIBER_DEFORMABLE],
                free_mask: vec![true, true],
                d_phys: vec![
                    [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0],
                ],
                d_mass: None,
                stiff_ratio: vec![1.0, 1.0],
                edges: vec![GeodeSheafEdge {
                    src,
                    dst,
                    stiffness: 12.0,
                    rest_len: 0.2,
                    edge_dir: dir,
                    strain: 0.0,
                    edge_kind: GEODE_EDGE_FSI_COUPLE,
                    iso_ratio: 0.5,
                }],
                rigid_pairs: None,
                d_rigid6: None,
                node_pos: Some(vec![[0.0, 0.0, 0.0], [0.0, 0.2, 0.0]]),
                nullspace_zero_mean: None,
            }
        };
        let gf = [[1.5f32, 0.0, 0.0], [0.2, -0.8, 0.4]];
        let op_a = slot.build_spd_operator_from_graph(&mk_fsi(false), &gf).unwrap();
        let op_b = slot.build_spd_operator_from_graph(&mk_fsi(true), &gf).unwrap();
        let probe = [1.0f64, 0.0, 0.0, 0.3, -0.7, 0.5];
        let (mut ya, mut yb) = ([0.0; 6], [0.0; 6]);
        op_a.apply_spd(&probe, &mut ya).unwrap();
        op_b.apply_spd(&probe, &mut yb).unwrap();
        let fsi_diff = ya
            .iter()
            .zip(&yb)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            fsi_diff < 1e-6,
            "Cross-Grade FSI operator must be invariant under edge reversal, diff={fsi_diff:.3e}"
        );
    }
}
