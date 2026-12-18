//! Level-A native GEODE (`ModelArchitecture::Geode`) solver and exact SPD preconditioner.

mod operator;
mod sheaf;

pub use operator::{build_geode_capsule, GeodeLinearOperator};
pub use sheaf::{
    build_geode_amg_hierarchy, extract_geode_level_edge_features, robust_scale,
    sym_sqrt_and_inv_sqrt_3x3, GeodeAmgHierarchy, GeodeAmgLevel, GeodeSheafEdge, GeodeSheafGraph,
};

use super::variational::{VariationalStepInput, VariationalStepMemory, VariationalStepSlot};
use crate::capsule::{ModelArchitecture, ModelCapsule};
use crate::{OracleBackendKind, OracleDescriptor, OracleError, OracleResult};
use operator::GeodeLevelCache;
use sheaf::{
    anisotropic_neighbor_summary, dot3, extract_level_node_inputs, mat3_mul_vec, restrict_vec,
    LevelVectors,
};
use std::sync::Arc;

/// Exact $O(3)$-invariant scalar node feature count for GEODE (`NodeMLP` input without memory).
pub const GEODE_NODE_SCALARS: usize = 22;

/// Exact $O(3)$-invariant, endpoint-symmetric scalar edge feature count for GEODE (`EdgeMLP`).
pub const GEODE_EDGE_SCALARS: usize = 11;

/// Architectural hyperparameters stored in the 10-float `geode_hyper` tensor of a `Geode` `.kmdl`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeodeHyper {
    pub hidden_node: usize,
    pub hidden_edge: usize,
    pub mem_dim: usize,
    pub num_levels: usize,
    pub spd_floor: f32,
    pub edge_gain_max: f32,
    pub momentum_max_ratio: f32,
    pub use_anisotropic_edge: bool,
    pub coarse_poly_order: usize,
    pub use_phi_gating: bool,
}

impl GeodeHyper {
    pub const fn nano() -> Self {
        Self {
            hidden_node: 32,
            hidden_edge: 16,
            mem_dim: 4,
            num_levels: 3,
            spd_floor: 0.05,
            edge_gain_max: 0.45,
            momentum_max_ratio: 0.75,
            use_anisotropic_edge: true,
            coarse_poly_order: 5,
            use_phi_gating: true,
        }
    }

    pub const fn core() -> Self {
        Self {
            hidden_node: 64,
            hidden_edge: 24,
            mem_dim: 8,
            num_levels: 3,
            spd_floor: 0.05,
            edge_gain_max: 0.45,
            momentum_max_ratio: 0.75,
            use_anisotropic_edge: true,
            coarse_poly_order: 5,
            use_phi_gating: true,
        }
    }

    pub const fn pro() -> Self {
        Self {
            hidden_node: 96,
            hidden_edge: 32,
            mem_dim: 16,
            num_levels: 4,
            spd_floor: 0.05,
            edge_gain_max: 0.45,
            momentum_max_ratio: 0.75,
            use_anisotropic_edge: true,
            coarse_poly_order: 5,
            use_phi_gating: true,
        }
    }
}

impl Default for GeodeHyper {
    fn default() -> Self {
        Self::core()
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn dense_layer_silu(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    d_in: usize,
    d_out: usize,
    act: bool,
    out: &mut [f32],
) {
    for o in 0..d_out {
        let wb = o * d_in;
        let mut acc = b[o];
        for i in 0..d_in {
            acc += w[wb + i] * x[i];
        }
        out[o] = if act { silu_f32(acc) } else { acc };
    }
}

/// Prepared Level-0 inputs shared between CPU [`CapsuleGeodeSlot`] and GPU WGSL GEODE kernels.
#[derive(Clone, Debug)]
pub struct GeodePreparedStep {
    pub hierarchy: GeodeAmgHierarchy,
    pub g_lvls: Vec<Vec<[f32; 3]>>,
    pub s1_lvls: Vec<Vec<[f32; 3]>>,
    pub s2_lvls: Vec<Vec<[f32; 3]>>,
    pub y_lvls: Vec<Vec<[f32; 3]>>,
    pub rt_lvls: Vec<Vec<[f32; 3]>>,
    pub tr_lvls: Vec<Vec<f32>>,
    pub s_rob: f32,
    pub iteration: usize,
    pub edge_feats_0: Vec<f32>,
    pub inv_sqrt_deg_0: Vec<f32>,
    pub node_inputs_0: Vec<f32>,
    pub u_basis_0: Vec<[[f32; 3]; 4]>,
    pub has_trunc_0: Vec<f32>,
    pub g_hats_0: Vec<[f32; 3]>,
}

struct UnpackLevelInputs<'a> {
    lvl_idx: usize,
    w_par: Vec<f32>,
    w_perp: Vec<f32>,
    inv_sqrt_deg: Vec<f32>,
    node_heads: &'a [f32],
    u_basis: Vec<[[f32; 3]; 4]>,
    has_trunc: &'a [f32],
    g_hats: &'a [[f32; 3]],
    vecs: LevelVectors<'a>,
}

/// Level-A native GEODE (`ModelArchitecture::Geode`) variational step & SPD preconditioner slot.
pub struct CapsuleGeodeSlot {
    capsule: Arc<ModelCapsule>,
    hyper: GeodeHyper,
    e_w0: Vec<f32>,
    e_b0: Vec<f32>,
    e_w1: Vec<f32>,
    e_b1: Vec<f32>,
    e_w2: Vec<f32>,
    e_b2: Vec<f32>,
    n_w0: Vec<f32>,
    n_b0: Vec<f32>,
    n_w1: Vec<f32>,
    n_b1: Vec<f32>,
    spd_w: Vec<f32>,
    spd_b: Vec<f32>,
    mom_w: Vec<f32>,
    mom_b: Vec<f32>,
    coarse_gain_logits: Vec<f32>,
    coarse_poly_logits: Vec<f32>,
    mem_gate_w: Option<Vec<f32>>,
    mem_gate_b: Option<Vec<f32>>,
    mem_cand_w: Option<Vec<f32>>,
    mem_cand_b: Option<Vec<f32>>,
}

impl CapsuleGeodeSlot {
    /// Load and validate a `ModelArchitecture::Geode` `.kmdl` capsule (FP16 or FP32 weights).
    pub fn new(capsule: Arc<ModelCapsule>) -> OracleResult<Self> {
        if capsule.manifest.architecture != ModelArchitecture::Geode {
            return Err(OracleError::InvalidInput(format!(
                "CapsuleGeodeSlot requires Geode architecture, got {:?}",
                capsule.manifest.architecture
            )));
        }
        let hp = capsule.tensor_f32("geode_hyper")?;
        if hp.len() < 8 {
            return Err(OracleError::InvalidInput(
                "geode_hyper tensor requires at least 8 floats".to_owned(),
            ));
        }
        let hidden_node = hp[0].round().max(1.0) as usize;
        let hidden_edge = hp[1].round().max(1.0) as usize;
        let mem_dim = hp[2].round().max(0.0) as usize;
        let num_levels = hp[3].round().max(1.0) as usize;
        let coarse_poly_order = hp.get(8).copied().unwrap_or(5.0).round().max(0.0) as usize;
        let use_phi_gating = hp.get(9).copied().unwrap_or(1.0) > 0.5;
        if hidden_node > 512 || hidden_edge > 256 || mem_dim > 64 || num_levels > 8 {
            return Err(OracleError::InvalidInput(
                "GEODE hyperparameters out of safe bounds".to_owned(),
            ));
        }
        let hyper = GeodeHyper {
            hidden_node,
            hidden_edge,
            mem_dim,
            num_levels,
            spd_floor: hp[4].clamp(1e-4, 0.5),
            edge_gain_max: hp[5].clamp(0.01, 0.49),
            momentum_max_ratio: hp[6].clamp(0.0, 0.99),
            use_anisotropic_edge: hp[7] > 0.5,
            coarse_poly_order,
            use_phi_gating,
        };
        let e_w0 = capsule.tensor_f32("edge_mlp.0.weight")?;
        let e_b0 = capsule.tensor_f32("edge_mlp.0.bias")?;
        let e_w1 = capsule.tensor_f32("edge_mlp.2.weight")?;
        let e_b1 = capsule.tensor_f32("edge_mlp.2.bias")?;
        let e_w2 = capsule.tensor_f32("edge_mlp.4.weight")?;
        let e_b2 = capsule.tensor_f32("edge_mlp.4.bias")?;
        let n_w0 = capsule.tensor_f32("node_enc.0.weight")?;
        let n_b0 = capsule.tensor_f32("node_enc.0.bias")?;
        let n_w1 = capsule.tensor_f32("node_enc.2.weight")?;
        let n_b1 = capsule.tensor_f32("node_enc.2.bias")?;
        let spd_w = capsule.tensor_f32("spd_head.weight")?;
        let spd_b = capsule.tensor_f32("spd_head.bias")?;
        let mom_w = capsule.tensor_f32("mom_head.weight")?;
        let mom_b = capsule.tensor_f32("mom_head.bias")?;
        let coarse_gain_logits = capsule.tensor_f32("coarse_gain_logits").unwrap_or_default();
        let coarse_poly_logits = capsule.tensor_f32("coarse_poly_logits").unwrap_or_default();
        let (mem_gate_w, mem_gate_b, mem_cand_w, mem_cand_b) = if mem_dim > 0 {
            (
                Some(capsule.tensor_f32("mem_gate.weight")?),
                Some(capsule.tensor_f32("mem_gate.bias")?),
                Some(capsule.tensor_f32("mem_cand.weight")?),
                Some(capsule.tensor_f32("mem_cand.bias")?),
            )
        } else {
            (None, None, None, None)
        };
        let node_in = GEODE_NODE_SCALARS + mem_dim;
        if e_w0.len() != hidden_edge * GEODE_EDGE_SCALARS
            || e_b0.len() != hidden_edge
            || e_w1.len() != hidden_edge * hidden_edge
            || e_b1.len() != hidden_edge
            || e_w2.len() != 2 * hidden_edge
            || e_b2.len() != 2
            || n_w0.len() != hidden_node * node_in
            || n_b0.len() != hidden_node
            || n_w1.len() != hidden_node * hidden_node
            || n_b1.len() != hidden_node
            || spd_w.len() != 6 * hidden_node
            || spd_b.len() != 6
            || mom_w.len() != 3 * hidden_node
            || mom_b.len() != 3
        {
            return Err(OracleError::InvalidInput(
                "GEODE tensor shapes do not match geode_hyper".to_owned(),
            ));
        }
        if mem_dim > 0 {
            let mh = hidden_node + mem_dim;
            let ok = mem_gate_w.as_ref().is_some_and(|v| v.len() == mem_dim * mh)
                && mem_gate_b.as_ref().is_some_and(|v| v.len() == mem_dim)
                && mem_cand_w.as_ref().is_some_and(|v| v.len() == mem_dim * mh)
                && mem_cand_b.as_ref().is_some_and(|v| v.len() == mem_dim);
            if !ok {
                return Err(OracleError::InvalidInput(
                    "GEODE GRU tensor shapes mismatch mem_dim".to_owned(),
                ));
            }
        }
        Ok(Self {
            capsule,
            hyper,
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
            mom_w,
            mom_b,
            coarse_gain_logits,
            coarse_poly_logits,
            mem_gate_w,
            mem_gate_b,
            mem_cand_w,
            mem_cand_b,
        })
    }

    #[inline]
    pub fn hyper(&self) -> GeodeHyper {
        self.hyper
    }

    fn eval_edge_mlp_cpu(&self, edge_feats: &[f32], num_edges: usize) -> (Vec<f32>, Vec<f32>) {
        let he = self.hyper.hidden_edge;
        let gain = self.hyper.edge_gain_max;
        let mut h1 = vec![0.0f32; he];
        let mut h2 = vec![0.0f32; he];
        let mut raw = [0.0f32; 2];
        let mut w_par = Vec::with_capacity(num_edges);
        let mut w_perp = Vec::with_capacity(num_edges);
        for e in 0..num_edges {
            let x = &edge_feats[e * GEODE_EDGE_SCALARS..(e + 1) * GEODE_EDGE_SCALARS];
            dense_layer_silu(
                x,
                &self.e_w0,
                &self.e_b0,
                GEODE_EDGE_SCALARS,
                he,
                true,
                &mut h1,
            );
            dense_layer_silu(&h1, &self.e_w1, &self.e_b1, he, he, true, &mut h2);
            dense_layer_silu(&h2, &self.e_w2, &self.e_b2, he, 2, false, &mut raw);
            w_par.push(gain * sigmoid_f32(raw[0]));
            w_perp.push(gain * sigmoid_f32(raw[1]));
        }
        (w_par, w_perp)
    }

    fn eval_node_mlp_cpu(&self, node_inputs: &[f32], num_nodes: usize) -> Vec<f32> {
        let hn = self.hyper.hidden_node;
        let dm = self.hyper.mem_dim;
        let in_dim = GEODE_NODE_SCALARS + dm;
        let out_stride = 9 + dm;
        let mut out = vec![0.0f32; num_nodes * out_stride];
        let mut h1 = vec![0.0f32; hn];
        let mut h2 = vec![0.0f32; hn];
        let mut spd = [0.0f32; 6];
        let mut mom = [0.0f32; 3];
        let mut mh = vec![0.0f32; hn + dm];
        let mut zg = vec![0.0f32; dm];
        let mut hc = vec![0.0f32; dm];
        for i in 0..num_nodes {
            let x = &node_inputs[i * in_dim..(i + 1) * in_dim];
            dense_layer_silu(x, &self.n_w0, &self.n_b0, in_dim, hn, true, &mut h1);
            dense_layer_silu(&h1, &self.n_w1, &self.n_b1, hn, hn, true, &mut h2);
            dense_layer_silu(&h2, &self.spd_w, &self.spd_b, hn, 6, false, &mut spd);
            dense_layer_silu(&h2, &self.mom_w, &self.mom_b, hn, 3, false, &mut mom);
            let o = i * out_stride;
            out[o..o + 6].copy_from_slice(&spd);
            out[o + 6..o + 9].copy_from_slice(&mom);
            if dm > 0
                && let (Some(gw), Some(gb), Some(cw), Some(cb)) = (
                    &self.mem_gate_w,
                    &self.mem_gate_b,
                    &self.mem_cand_w,
                    &self.mem_cand_b,
                )
            {
                let h_prev = &x[GEODE_NODE_SCALARS..in_dim];
                mh[..hn].copy_from_slice(&h2);
                mh[hn..].copy_from_slice(h_prev);
                dense_layer_silu(&mh, gw, gb, hn + dm, dm, false, &mut zg);
                dense_layer_silu(&mh, cw, cb, hn + dm, dm, false, &mut hc);
                for m in 0..dm {
                    let z = sigmoid_f32(zg[m]);
                    out[o + 9 + m] = (1.0 - z) * h_prev[m] + z * hc[m].tanh();
                }
            }
        }
        out
    }

    fn unpack_level_cache(
        &self,
        level: GeodeAmgLevel,
        inp: UnpackLevelInputs<'_>,
    ) -> (GeodeLevelCache, Vec<f32>) {
        let n = level.num_nodes;
        let dm = self.hyper.mem_dim;
        let stride = 9 + dm;
        let mut c_diag0 = Vec::with_capacity(n);
        let mut c_smooth0 = Vec::with_capacity(n);
        let mut c_rank = Vec::with_capacity(n);
        let mut h_new = vec![0.0f32; n * dm];
        let mut d_mom = (inp.lvl_idx == 0).then(|| vec![[0.0f32; 3]; n]);

        for i in 0..n {
            let o = i * stride;
            c_diag0.push(softplus_f32(inp.node_heads[o]) + 1e-4);
            c_smooth0.push(softplus_f32(inp.node_heads[o + 1]));
            c_rank.push([
                softplus_f32(inp.node_heads[o + 2]),
                softplus_f32(inp.node_heads[o + 3]),
                softplus_f32(inp.node_heads[o + 4]) * inp.has_trunc[i],
                softplus_f32(inp.node_heads[o + 5]),
            ]);
            if let Some(dm_vec) = d_mom.as_mut() {
                let b1 = 0.95 * inp.node_heads[o + 6].tanh();
                let b2 = 0.50 * inp.node_heads[o + 7].tanh();
                let b3 = 0.80 * inp.node_heads[o + 8].tanh();
                let g_raw_n = dot3(inp.vecs.g[i], inp.vecs.g[i]).sqrt();
                let active = g_raw_n / (g_raw_n + 1e-8 * inp.vecs.s_rob);
                let ht = inp.has_trunc[i];
                let rt = [
                    inp.vecs.r_trunc[i][0] * ht,
                    inp.vecs.r_trunc[i][1] * ht,
                    inp.vecs.r_trunc[i][2] * ht,
                ];
                let proj = dot3(rt, inp.g_hats[i]);
                let rt_perp = [
                    rt[0] - proj * inp.g_hats[i][0],
                    rt[1] - proj * inp.g_hats[i][1],
                    rt[2] - proj * inp.g_hats[i][2],
                ];
                dm_vec[i] = [
                    active * (b1 * inp.vecs.s1[i][0] + b2 * inp.vecs.s2[i][0] + b3 * rt_perp[0]),
                    active * (b1 * inp.vecs.s1[i][1] + b2 * inp.vecs.s2[i][1] + b3 * rt_perp[1]),
                    active * (b1 * inp.vecs.s1[i][2] + b2 * inp.vecs.s2[i][2] + b3 * rt_perp[2]),
                ];
            }
            if dm > 0 {
                h_new[i * dm..(i + 1) * dm].copy_from_slice(&inp.node_heads[o + 9..o + 9 + dm]);
            }
        }
        let coarse_gain = self
            .coarse_gain_logits
            .get(inp.lvl_idx)
            .copied()
            .map(softplus_f32)
            .unwrap_or(0.0);
        (
            GeodeLevelCache {
                level,
                edge_w_par: inp.w_par,
                edge_w_perp: inp.w_perp,
                c_diag0,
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

    /// Prepare AMG hierarchy and Level-0 inputs from [`VariationalStepInput`] (shared by CPU & GPU).
    pub fn prepare_step_from_input(
        &self,
        input: &VariationalStepInput<'_>,
        memory: &VariationalStepMemory,
    ) -> OracleResult<GeodePreparedStep> {
        let d = input.q.len();
        if !d.is_multiple_of(3) {
            return Err(OracleError::InvalidInput(
                "Geode requires 3D vertex DOFs (len % 3 == 0)".to_owned(),
            ));
        }
        let graph = GeodeSheafGraph::from_step_input(input);
        let n = graph.num_nodes;
        let hierarchy = build_geode_amg_hierarchy(&graph, self.hyper.num_levels, 1e-8);
        let lvl0 = &hierarchy.levels[0];

        let mut g_tilde0 = vec![[0.0f32; 3]; n];
        let mut s1_0 = vec![[0.0f32; 3]; n];
        let mut s2_0 = vec![[0.0f32; 3]; n];
        let mut y_0 = vec![[0.0f32; 3]; n];
        let mut rt_0 = vec![[0.0f32; 3]; n];
        let mut tr_0 = vec![0.0f32; n];

        let prev_g = input.grad_history.last().copied();
        let prev_d1 = input.delta_history.last().copied();
        let prev_d2 = input
            .delta_history
            .len()
            .checked_sub(2)
            .and_then(|k| input.delta_history.get(k).copied());
        let prev_prop = input.proposed_delta_history.last().copied();

        let mut g_norms = Vec::with_capacity(n);
        for i in 0..n {
            if !lvl0.free_mask[i] {
                g_norms.push(0.0);
                continue;
            }
            let b = i * 3;
            let gp = [input.grad[b], input.grad[b + 1], input.grad[b + 2]];
            let gt = mat3_mul_vec(&lvl0.d_inv_sqrt[i], gp);
            g_tilde0[i] = gt;
            g_norms.push(dot3(gt, gt).sqrt());

            if let Some(pg) = prev_g
                && pg.len() == d
            {
                let pgt = mat3_mul_vec(&lvl0.d_inv_sqrt[i], [pg[b], pg[b + 1], pg[b + 2]]);
                y_0[i] = [gt[0] - pgt[0], gt[1] - pgt[1], gt[2] - pgt[2]];
            }
            if let Some(pd1) = prev_d1
                && pd1.len() == d
            {
                let d1 = [pd1[b], pd1[b + 1], pd1[b + 2]];
                s1_0[i] = mat3_mul_vec(&lvl0.d_sqrt[i], d1);
                if let Some(pp) = prev_prop
                    && pp.len() == d
                {
                    let dp = [pp[b], pp[b + 1], pp[b + 2]];
                    let r_phys = [dp[0] - d1[0], dp[1] - d1[1], dp[2] - d1[2]];
                    rt_0[i] = mat3_mul_vec(&lvl0.d_sqrt[i], r_phys);
                    let pn = dot3(dp, dp).sqrt();
                    let tn = dot3(r_phys, r_phys).sqrt();
                    tr_0[i] = (tn / (pn + 1e-12)).clamp(0.0, 1.0);
                }
            }
            if let Some(pd2) = prev_d2
                && pd2.len() == d
            {
                s2_0[i] = mat3_mul_vec(&lvl0.d_sqrt[i], [pd2[b], pd2[b + 1], pd2[b + 2]]);
            }
        }
        let s_rob = robust_scale(&g_norms, 1e-12);
        let mut g_lvls = vec![g_tilde0];
        let mut s1_lvls = vec![s1_0];
        let mut s2_lvls = vec![s2_0];
        let mut y_lvls = vec![y_0];
        let mut rt_lvls = vec![rt_0];
        let mut tr_lvls = vec![tr_0];

        for lvl in hierarchy.levels.iter().skip(1) {
            let Some(prev_g_l) = g_lvls.last() else { break };
            g_lvls.push(restrict_vec(prev_g_l, lvl));
            if let Some(p) = s1_lvls.last() {
                s1_lvls.push(restrict_vec(p, lvl));
            }
            if let Some(p) = s2_lvls.last() {
                s2_lvls.push(restrict_vec(p, lvl));
            }
            if let Some(p) = y_lvls.last() {
                y_lvls.push(restrict_vec(p, lvl));
            }
            if let Some(p) = rt_lvls.last() {
                rt_lvls.push(restrict_vec(p, lvl));
            }
            let mut tr_c = vec![0.0f32; lvl.num_nodes];
            let mut cnt = vec![0.0f32; lvl.num_nodes];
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

        let (edge_feats_0, _en0, inv_sqrt_deg_0) =
            extract_geode_level_edge_features(&hierarchy.levels[0], &g_lvls[0], s_rob, 0.0);
        let (g_nbr_par_0, g_nbr_perp_0) = anisotropic_neighbor_summary(
            &g_lvls[0],
            &hierarchy.levels[0].edges,
            &inv_sqrt_deg_0,
            self.hyper.use_anisotropic_edge,
        );
        let vecs0 = LevelVectors {
            g: &g_lvls[0],
            s1: &s1_lvls[0],
            s2: &s2_lvls[0],
            y: &y_lvls[0],
            r_trunc: &rt_lvls[0],
            trunc_ratio: &tr_lvls[0],
            s_rob,
        };
        let batch0 = extract_level_node_inputs(
            &hierarchy.levels[0],
            &vecs0,
            (&g_nbr_par_0, &g_nbr_perp_0),
            memory.level_states.first().map(Vec::as_slice),
            self.hyper.mem_dim,
            input.iteration,
            0.0,
        );
        Ok(GeodePreparedStep {
            hierarchy,
            g_lvls,
            s1_lvls,
            s2_lvls,
            y_lvls,
            rt_lvls,
            tr_lvls,
            s_rob,
            iteration: input.iteration,
            edge_feats_0,
            inv_sqrt_deg_0,
            node_inputs_0: batch0.packed,
            u_basis_0: batch0.u_basis,
            has_trunc_0: batch0.has_trunc,
            g_hats_0: batch0.g_hats,
        })
    }

    /// Build the exact SPD [`GeodeLinearOperator`] and propose displacement `dq_out` from pre-evaluated
    /// Level-0 EdgeMLP `(w_par_0, w_perp_0)` and NodeMLP+GRU `node_heads_0` (allowing GPU WGSL offload).
    pub fn finish_step_with_level0(
        &self,
        prep: GeodePreparedStep,
        w_par_0: Vec<f32>,
        w_perp_0: Vec<f32>,
        node_heads_0: &[f32],
        memory: &mut VariationalStepMemory,
        dq_out: &mut [f32],
    ) -> OracleResult<GeodeLinearOperator> {
        let n_lvls = prep.hierarchy.levels.len();
        let mut levels_iter = prep.hierarchy.levels.into_iter();
        let Some(lvl0) = levels_iter.next() else {
            return Ok(GeodeLinearOperator {
                hyper: self.hyper,
                free_mask: Vec::new(),
                d_inv_sqrt: Vec::new(),
                coarse_poly_alphas: Vec::new(),
                caches: Vec::new(),
            });
        };
        let free_mask0 = lvl0.free_mask.clone();
        let d_inv_sqrt0 = lvl0.d_inv_sqrt.clone();
        let (cache0, mem0_new) = self.unpack_level_cache(
            lvl0,
            UnpackLevelInputs {
                lvl_idx: 0,
                w_par: w_par_0,
                w_perp: w_perp_0,
                inv_sqrt_deg: prep.inv_sqrt_deg_0,
                node_heads: node_heads_0,
                u_basis: prep.u_basis_0,
                has_trunc: &prep.has_trunc_0,
                g_hats: &prep.g_hats_0,
                vecs: LevelVectors {
                    g: &prep.g_lvls[0],
                    s1: &prep.s1_lvls[0],
                    s2: &prep.s2_lvls[0],
                    y: &prep.y_lvls[0],
                    r_trunc: &prep.rt_lvls[0],
                    trunc_ratio: &prep.tr_lvls[0],
                    s_rob: prep.s_rob,
                },
            },
        );
        let mut caches = Vec::with_capacity(n_lvls);
        let mut new_mems = Vec::with_capacity(n_lvls);
        caches.push(cache0);
        new_mems.push(mem0_new);

        for (offset, lvl) in levels_iter.enumerate() {
            let l = offset + 1;
            let lvl_frac = (l as f32) / (n_lvls.saturating_sub(1).max(1) as f32);
            let (ef, _, inv_d) =
                extract_geode_level_edge_features(&lvl, &prep.g_lvls[l], prep.s_rob, lvl_frac);
            let (wp, wt) = self.eval_edge_mlp_cpu(&ef, lvl.edges.len());
            let (gp, gt) = anisotropic_neighbor_summary(
                &prep.g_lvls[l],
                &lvl.edges,
                &inv_d,
                self.hyper.use_anisotropic_edge,
            );
            let vecs_l = LevelVectors {
                g: &prep.g_lvls[l],
                s1: &prep.s1_lvls[l],
                s2: &prep.s2_lvls[l],
                y: &prep.y_lvls[l],
                r_trunc: &prep.rt_lvls[l],
                trunc_ratio: &prep.tr_lvls[l],
                s_rob: prep.s_rob,
            };
            let batch_l = extract_level_node_inputs(
                &lvl,
                &vecs_l,
                (&gp, &gt),
                memory.level_states.get(l).map(Vec::as_slice),
                self.hyper.mem_dim,
                prep.iteration,
                lvl_frac,
            );
            let nh = self.eval_node_mlp_cpu(&batch_l.packed, lvl.num_nodes);
            let (cl, mn) = self.unpack_level_cache(
                lvl,
                UnpackLevelInputs {
                    lvl_idx: l,
                    w_par: wp,
                    w_perp: wt,
                    inv_sqrt_deg: inv_d,
                    node_heads: &nh,
                    u_basis: batch_l.u_basis,
                    has_trunc: &batch_l.has_trunc,
                    g_hats: &batch_l.g_hats,
                    vecs: vecs_l,
                },
            );
            caches.push(cl);
            new_mems.push(mn);
        }

        memory.level_states = new_mems;
        let coarse_poly_alphas: Vec<f32> = self
            .coarse_poly_logits
            .iter()
            .copied()
            .map(softplus_f32)
            .collect();
        let op = GeodeLinearOperator {
            hyper: self.hyper,
            free_mask: free_mask0,
            d_inv_sqrt: d_inv_sqrt0,
            coarse_poly_alphas,
            caches,
        };
        let g_t = &prep.g_lvls[0];
        let p_g = op.apply_whitened(g_t);
        let n = g_t.len();
        let mut d_tot: Vec<[f32; 3]> = p_g.iter().map(|v| [-v[0], -v[1], -v[2]]).collect();
        if let Some(dm) = &op.caches[0].d_mom {
            let mut g_pg = 0.0f64;
            let mut g_dm = 0.0f64;
            for i in 0..n {
                g_pg += f64::from(dot3(g_t[i], p_g[i]));
                g_dm += f64::from(dot3(g_t[i], dm[i]));
            }
            let limit = f64::from(self.hyper.momentum_max_ratio) * g_pg;
            let scale = if g_dm > limit {
                (limit / g_dm.max(1e-18)) as f32
            } else {
                1.0f32
            };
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
                dq_out[b + 1] = dq[1];
                dq_out[b + 2] = dq[2];
            } else {
                dq_out[b] = 0.0;
                dq_out[b + 1] = 0.0;
                dq_out[b + 2] = 0.0;
            }
        }
        Ok(op)
    }

    /// Build the exact global SPD preconditioner [`GeodeLinearOperator`] for `input` (usable in
    /// [`crate::solve_implicit_adjoint_preconditioned`] and Newton-PCG).
    pub fn build_spd_operator(
        &self,
        input: &VariationalStepInput<'_>,
    ) -> OracleResult<GeodeLinearOperator> {
        let mut mem = VariationalStepMemory::default();
        let mut dq = vec![0.0f32; input.q.len()];
        let prep = self.prepare_step_from_input(input, &mem)?;
        let (wp, wt) =
            self.eval_edge_mlp_cpu(&prep.edge_feats_0, prep.hierarchy.levels[0].edges.len());
        let nh = self.eval_node_mlp_cpu(&prep.node_inputs_0, prep.hierarchy.levels[0].num_nodes);
        self.finish_step_with_level0(prep, wp, wt, &nh, &mut mem, &mut dq)
    }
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
        let (wp, wt) =
            self.eval_edge_mlp_cpu(&prep.edge_feats_0, prep.hierarchy.levels[0].edges.len());
        let nh = self.eval_node_mlp_cpu(&prep.node_inputs_0, prep.hierarchy.levels[0].num_nodes);
        let _op = self.finish_step_with_level0(prep, wp, wt, &nh, memory, dq_out)?;
        Ok(())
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
}
