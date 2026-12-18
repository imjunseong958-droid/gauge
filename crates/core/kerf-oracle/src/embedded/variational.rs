//! Slot 1: Embedded per-iteration variational descent step ([`VariationalStepSlot`]),
//! per-iteration [`GeometricFilter`] (Planar-DAT / IPC CCD), and [`GuardedVariationalDriver`].

use super::{SlotTelemetry, SlotTelemetrySnapshot};
use crate::physics::{
    LbfgsPhysicsOptimizer, OptimizeConfig, OptimizeOutcome, PhysicsOptimizer, VariationalEnergy,
    VariationalState,
};
use crate::{OracleBackendKind, OracleContext, OracleDescriptor, OracleError, OracleResult};
use std::collections::VecDeque;
use std::sync::Arc;

/// Sparse CSR mesh/constraint graph passed into [`VariationalStepSlot`] (NeDO GNN ready).
#[derive(Clone, Copy, Debug)]
pub struct GraphTopologyRef<'a> {
    pub row_ptr: &'a [u32],
    pub col_idx: &'a [u32],
    pub edge_rest_len: &'a [f32],
    pub edge_stiffness: &'a [f32],
}

/// Single-iteration state, gradient, graph topology, $k_{\text{his}}$ history window, and
/// optional Primal-Dual truncation history / diagonal Hessian handed to [`VariationalStepSlot`].
pub struct VariationalStepInput<'a> {
    pub q: &'a [f32],
    pub q_tilde: &'a [f32],
    pub inv_mass: &'a [f32],
    pub grad: &'a [f32],
    pub dt: f32,
    pub iteration: usize,
    pub topology: Option<GraphTopologyRef<'a>>,
    pub grad_history: &'a [&'a [f32]],
    pub delta_history: &'a [&'a [f32]],
    /// Pre-filter (pre-DAT/CCD) proposed displacements enabling Primal-Dual $r_{\text{trunc}}$ feedback.
    pub proposed_delta_history: &'a [&'a [f32]],
    /// Optional per-DOF diagonal Hessian $\operatorname{diag}(\nabla^2_{qq} E(q))$.
    pub diag_hessian: Option<&'a [f32]>,
}

/// Caller-owned per-solve rolling scalar memory (e.g. GEODE v3 per-AMG-level GRU state) keeping
/// [`VariationalStepSlot`] implementations lock-free, reentrant, and deterministic.
#[derive(Clone, Debug, Default)]
pub struct VariationalStepMemory {
    pub level_states: Vec<Vec<f32>>,
}

/// Per-iteration geometric feasibility filter executed *inside* the iterative descent loop
/// (designed for Planar-DAT projection and Continuous Collision Detection step clamping).
pub trait GeometricFilter: Send + Sync {
    /// Filter or clamp candidate displacement `dq` from state `q`, returning feasible scale
    /// $\alpha \in [0, 1]$ to apply to `dq` (returning `0.0` rejects the step).
    fn filter_step(&self, q: &[f64], dq: &mut [f64]) -> f64;
}

/// Pass-through geometric filter for unconstrained potentials.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopGeometricFilter;

impl GeometricFilter for NoopGeometricFilter {
    #[inline]
    fn filter_step(&self, _q: &[f64], _dq: &mut [f64]) -> f64 {
        1.0
    }
}

/// Slot 1: Embedded per-iteration variational descent proposer (GEODE v3 / NeDO / learned Newton).
pub trait VariationalStepSlot: Send + Sync {
    fn descriptor(&self) -> OracleDescriptor;

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        None
    }

    /// Number of prior `(grad, delta)` iterations requested ($k_{\text{his}}$).
    fn history_window(&self) -> usize {
        0
    }

    /// Propose displacement `dq_out` (same length as `input.q`) for one descent iteration.
    fn propose_delta(
        &self,
        input: &VariationalStepInput<'_>,
        dq_out: &mut [f32],
    ) -> OracleResult<()>;

    /// Propose displacement `dq_out` while reading/updating caller-owned per-solve rolling memory.
    fn propose_delta_with_memory(
        &self,
        input: &VariationalStepInput<'_>,
        _memory: &mut VariationalStepMemory,
        dq_out: &mut [f32],
    ) -> OracleResult<()> {
        self.propose_delta(input, dq_out)
    }
}

/// Iterative driver wrapping a [`VariationalStepSlot`] with:
/// 1. Rolling `(grad, delta)` history window ($k_{\text{his}}$),
/// 2. Per-iteration [`GeometricFilter`] (Planar-DAT) + [`VariationalEnergy::max_feasible_step`] (CCD),
/// 3. Bitwise pinned-DOF invariance (`inv_mass[i] <= 0.0`),
/// 4. Strict per-step Lyapunov descent $E(q_{k+1}) \le E(q_k)$ with backtracking,
/// 5. Automatic deterministic fallback (`LbfgsPhysicsOptimizer` by default) whenever a step fails.
pub struct GuardedVariationalDriver {
    step_slot: Arc<dyn VariationalStepSlot>,
    geometric_filter: Option<Arc<dyn GeometricFilter>>,
    fallback: Arc<dyn PhysicsOptimizer>,
    telemetry: SlotTelemetry,
}

impl GuardedVariationalDriver {
    pub fn new(
        step_slot: Arc<dyn VariationalStepSlot>,
        geometric_filter: Option<Arc<dyn GeometricFilter>>,
        fallback: Arc<dyn PhysicsOptimizer>,
    ) -> Self {
        Self {
            step_slot,
            geometric_filter,
            fallback,
            telemetry: SlotTelemetry::default(),
        }
    }

    pub fn with_default_fallback(
        step_slot: Arc<dyn VariationalStepSlot>,
        geometric_filter: Option<Arc<dyn GeometricFilter>>,
    ) -> Self {
        Self::new(
            step_slot,
            geometric_filter,
            Arc::new(LbfgsPhysicsOptimizer::default()),
        )
    }

    pub fn telemetry(&self) -> SlotTelemetrySnapshot {
        self.telemetry.snapshot()
    }
}

impl PhysicsOptimizer for GuardedVariationalDriver {
    fn descriptor(&self) -> OracleDescriptor {
        let s = self.step_slot.descriptor();
        let f = self.fallback.descriptor();
        OracleDescriptor {
            id: format!("kerf.embedded.variational:{}+{}", s.id, f.id),
            name: format!("GuardedStep({}) -> {}", s.name, f.name),
            kind: OracleBackendKind::Composite,
            deterministic: s.deterministic && f.deterministic,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn minimize(
        &self,
        state: &VariationalState,
        energy: &dyn VariationalEnergy,
        cfg: &OptimizeConfig,
        ctx: &OracleContext,
    ) -> OracleResult<OptimizeOutcome> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        let d = state.q.len();
        if state.q_tilde.len() != d
            || state.inv_mass.len() != d
            || !(state.dt.is_finite() && state.dt > 0.0)
            || !(cfg.grad_tol.is_finite() && cfg.grad_tol >= 0.0)
        {
            return Err(OracleError::InvalidInput(
                "invalid variational state or config".to_owned(),
            ));
        }

        let mut q = state.q.clone();
        let mut eval = energy.evaluate(&q);
        if !eval.energy.is_finite() || eval.residual_grad.len() != d {
            return Err(OracleError::InvalidInput(
                "non-finite initial energy or gradient mismatch".to_owned(),
            ));
        }
        let initial_energy = eval.energy;
        let q_tilde_f32: Vec<f32> = state.q_tilde.iter().map(|&v| v as f32).collect();
        let inv_mass_f32: Vec<f32> = state.inv_mass.iter().map(|&v| v as f32).collect();
        let mut q_f32 = vec![0.0f32; d];
        let mut grad_f32 = vec![0.0f32; d];
        let mut dq_f32 = vec![0.0f32; d];
        let mut dq_f64 = vec![0.0f64; d];
        let mut q_trial = vec![0.0f64; d];

        let k_his = self.step_slot.history_window().min(16);
        let mut grad_hist: VecDeque<Vec<f32>> = VecDeque::with_capacity(k_his);
        let mut delta_hist: VecDeque<Vec<f32>> = VecDeque::with_capacity(k_his);
        let mut proposed_hist: VecDeque<Vec<f32>> = VecDeque::with_capacity(k_his);
        let mut slot_memory = VariationalStepMemory::default();
        let mut iters = 0usize;

        while iters < cfg.max_iters {
            if ctx.is_cancelled() {
                return Err(OracleError::Cancelled);
            }
            let grad_norm = eval.free_grad_norm(&state.inv_mass);
            if grad_norm <= cfg.grad_tol {
                self.telemetry.record(false);
                return Ok(OptimizeOutcome {
                    q,
                    initial_energy,
                    final_energy: eval.energy,
                    grad_norm,
                    iterations: iters,
                    converged: true,
                    fallback_used: false,
                    source: self.descriptor(),
                });
            }

            for i in 0..d {
                q_f32[i] = q[i] as f32;
                grad_f32[i] = if state.inv_mass[i] > 0.0 {
                    eval.residual_grad[i] as f32
                } else {
                    0.0
                };
            }
            let gh_refs: Vec<&[f32]> = grad_hist.iter().map(Vec::as_slice).collect();
            let dh_refs: Vec<&[f32]> = delta_hist.iter().map(Vec::as_slice).collect();
            let ph_refs: Vec<&[f32]> = proposed_hist.iter().map(Vec::as_slice).collect();
            let diag_h_f32: Option<Vec<f32>> = energy
                .diagonal_hessian(&q)
                .filter(|h| h.len() == d)
                .map(|h| h.into_iter().map(|v| v as f32).collect());
            let input = VariationalStepInput {
                q: &q_f32,
                q_tilde: &q_tilde_f32,
                inv_mass: &inv_mass_f32,
                grad: &grad_f32,
                dt: state.dt as f32,
                iteration: iters,
                topology: energy.graph_topology(),
                grad_history: &gh_refs,
                delta_history: &dh_refs,
                proposed_delta_history: &ph_refs,
                diag_hessian: diag_h_f32.as_deref(),
            };

            dq_f32.fill(0.0);
            let slot_ok = match self.step_slot.propose_delta_with_memory(
                &input,
                &mut slot_memory,
                &mut dq_f32,
            ) {
                Ok(()) => dq_f32.iter().all(|v| v.is_finite()),
                Err(OracleError::Cancelled) => return Err(OracleError::Cancelled),
                Err(_) => false,
            };

            let mut step_accepted = false;
            if slot_ok {
                for i in 0..d {
                    dq_f64[i] = if state.inv_mass[i] > 0.0 {
                        f64::from(dq_f32[i])
                    } else {
                        dq_f32[i] = 0.0;
                        0.0
                    };
                }
                // Per-iteration geometric filter (Planar-DAT) + IPC CCD feasibility clamp.
                let mut alpha = 1.0f64;
                if let Some(filter) = &self.geometric_filter {
                    let f_alpha = filter.filter_step(&q, &mut dq_f64);
                    if f_alpha.is_finite() && f_alpha > 0.0 {
                        alpha = alpha.min(f_alpha.min(1.0));
                    } else {
                        alpha = 0.0;
                    }
                }
                // Re-zero pinned DOFs after geometric filtering to preserve bit-invariance.
                for i in 0..d {
                    if state.inv_mass[i] <= 0.0 {
                        dq_f64[i] = 0.0;
                    }
                }
                if alpha > 0.0 {
                    let ccd = energy.max_feasible_step(&q, &dq_f64);
                    if ccd.is_finite() && ccd > 0.0 {
                        alpha = alpha.min(ccd.min(1.0));
                    } else {
                        alpha = 0.0;
                    }
                }
                // Backtrack to enforce strict Lyapunov energy descent E(q_trial) <= E(q).
                let mut bt = alpha;
                for _ in 0..14 {
                    if !(bt > 1e-12 && bt.is_finite()) {
                        break;
                    }
                    for i in 0..d {
                        q_trial[i] = if state.inv_mass[i] > 0.0 {
                            q[i] + bt * dq_f64[i]
                        } else {
                            q[i]
                        };
                    }
                    let trial = energy.evaluate(&q_trial);
                    if trial.energy.is_finite()
                        && trial.residual_grad.len() == d
                        && (!cfg.require_monotone_descent || trial.energy <= eval.energy)
                    {
                        if k_his > 0 {
                            if grad_hist.len() == k_his {
                                grad_hist.pop_front();
                                delta_hist.pop_front();
                                proposed_hist.pop_front();
                            }
                            grad_hist.push_back(grad_f32.clone());
                            delta_hist.push_back(dq_f64.iter().map(|&v| (bt * v) as f32).collect());
                            proposed_hist.push_back(dq_f32.clone());
                        }
                        q.copy_from_slice(&q_trial);
                        eval = trial;
                        step_accepted = true;
                        break;
                    }
                    bt *= 0.5;
                }
            }

            if !step_accepted {
                // Hand remaining iterations to deterministic analytical fallback from current q.
                let rem_state = VariationalState {
                    q,
                    q_tilde: state.q_tilde.clone(),
                    inv_mass: state.inv_mass.clone(),
                    dt: state.dt,
                };
                let rem_cfg = OptimizeConfig {
                    max_iters: cfg.max_iters.saturating_sub(iters).max(1),
                    ..*cfg
                };
                let mut fb = self.fallback.minimize(&rem_state, energy, &rem_cfg, ctx)?;
                fb.initial_energy = initial_energy;
                fb.iterations = fb.iterations.saturating_add(iters);
                fb.fallback_used = true;
                self.telemetry.record(true);
                return Ok(fb);
            }
            iters += 1;
        }

        let grad_norm = eval.free_grad_norm(&state.inv_mass);
        self.telemetry.record(false);
        Ok(OptimizeOutcome {
            q,
            initial_energy,
            final_energy: eval.energy,
            grad_norm,
            iterations: iters,
            converged: grad_norm <= cfg.grad_tol,
            fallback_used: false,
            source: self.descriptor(),
        })
    }
}

/// Owned CSR mesh/constraint adjacency graph backing [`GraphTopologyRef`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphTopologyOwned {
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub edge_rest_len: Vec<f32>,
    pub edge_stiffness: Vec<f32>,
}

impl GraphTopologyOwned {
    /// Build a symmetric CSR graph from triangle indices, rest vertex positions, and uniform
    /// edge stiffness scale.
    pub fn from_triangles(
        vertex_count: usize,
        triangles: &[[u32; 3]],
        rest_pos: &[[f64; 3]],
        edge_stiffness: f32,
    ) -> Self {
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); vertex_count];
        for &[i0, i1, i2] in triangles {
            for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
                let ua = a as usize;
                let ub = b as usize;
                if ua < vertex_count && ub < vertex_count && ua != ub {
                    adj[ua].push(b);
                    adj[ub].push(a);
                }
            }
        }
        let mut row_ptr = Vec::with_capacity(vertex_count + 1);
        let mut col_idx = Vec::new();
        let mut edge_rest_len = Vec::new();
        let mut stiff = Vec::new();
        row_ptr.push(0);
        for (i, nbrs) in adj.iter_mut().enumerate() {
            nbrs.sort_unstable();
            nbrs.dedup();
            let pi = rest_pos.get(i).copied().unwrap_or([0.0; 3]);
            for &j in nbrs.iter() {
                let pj = rest_pos.get(j as usize).copied().unwrap_or([0.0; 3]);
                let dx = pj[0] - pi[0];
                let dy = pj[1] - pi[1];
                let dz = pj[2] - pi[2];
                let len = (dx * dx + dy * dy + dz * dz).sqrt() as f32;
                col_idx.push(j);
                edge_rest_len.push(len.max(1e-6));
                stiff.push(edge_stiffness.max(0.0));
            }
            row_ptr.push(col_idx.len() as u32);
        }
        Self {
            row_ptr,
            col_idx,
            edge_rest_len,
            edge_stiffness: stiff,
        }
    }

    #[inline]
    pub fn as_ref(&self) -> GraphTopologyRef<'_> {
        GraphTopologyRef {
            row_ptr: &self.row_ptr,
            col_idx: &self.col_idx,
            edge_rest_len: &self.edge_rest_len,
            edge_stiffness: &self.edge_stiffness,
        }
    }
}

/// Number of dimensionless scale-invariant input features per 3D vertex for `NedoGnnV1`.
pub const NEDO_NODE_FEATURES: usize = 16;

/// Hyperparameters stored in the 4-float `hyper` tensor of a `NedoGnnV1` `.kmdl` capsule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NedoGnnHyper {
    /// Overall dimensionless step multiplier applied to decoded + residual descent update.
    pub step_scale: f32,
    /// Analytical Jacobi residual skip weight $\beta_{\text{res}}$ (`1.0` = Newton-Jacobi skip).
    pub residual_beta: f32,
    /// RMS gradient normalization floor $\epsilon_g > 0$.
    pub grad_eps: f32,
    /// Optional per-vertex displacement norm clamp in meters (`<= 0` = unbounded).
    pub clip_norm: f32,
}

impl Default for NedoGnnHyper {
    fn default() -> Self {
        Self {
            step_scale: 0.75,
            residual_beta: 1.0,
            grad_eps: 1e-6,
            clip_norm: 0.25,
        }
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Extract dimensionless, stiffness-scale-invariant per-vertex feature vectors (`n_verts * 16`)
/// and per-vertex local inverse-Hessian diagonal scale factors (`n_verts`, meters per unit
/// normalized gradient) shared bit-for-bit between CPU [`CapsuleNedoGnnSlot`] and GPU
/// `nedo_gnn_encode`/`nedo_gnn_mp_decode` WGSL kernels.
pub fn extract_nedo_node_features(
    input: &VariationalStepInput<'_>,
    grad_eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n_verts = input.q.len() / 3;
    if n_verts == 0 {
        return (Vec::new(), Vec::new());
    }
    let eps = grad_eps.max(1e-12);
    let mut g_sum2 = 0.0f64;
    let mut dq_sum2 = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut free_cnt = 0usize;
    for v in 0..n_verts {
        let base = v * 3;
        let w = input.inv_mass.get(base).copied().unwrap_or(0.0);
        if w <= 0.0 {
            continue;
        }
        free_cnt += 1;
        w_sum += f64::from(w);
        for a in 0..3 {
            let g = f64::from(input.grad[base + a]);
            let dq = f64::from(input.q[base + a] - input.q_tilde[base + a]);
            g_sum2 += g * g;
            dq_sum2 += dq * dq;
        }
    }
    let denom = free_cnt.max(1) as f64;
    let g_rms = (g_sum2 / denom).sqrt().max(f64::from(eps)) as f32;
    let dq_rms = (dq_sum2 / denom).sqrt().max(1e-6) as f32;
    let w_mean = (w_sum / denom).max(1e-8) as f32;

    let prev_g = input.grad_history.last().copied();
    let prev_d = input.delta_history.last().copied();
    let prev_d_rms = if let Some(pd) = prev_d {
        let mut s = 0.0f64;
        for v in 0..n_verts {
            let base = v * 3;
            for a in 0..3 {
                let d = f64::from(pd.get(base + a).copied().unwrap_or(0.0));
                s += d * d;
            }
        }
        (s / denom).sqrt().max(1e-6) as f32
    } else {
        1.0
    };

    let iter_decay = 1.0 / (1.0 + 0.25 * input.iteration as f32);
    let dt2 = (input.dt * input.dt).max(1e-12);
    let mut feats = vec![0.0f32; n_verts * NEDO_NODE_FEATURES];
    let mut scales = vec![0.0f32; n_verts];

    for v in 0..n_verts {
        let base = v * 3;
        let w = input.inv_mass.get(base).copied().unwrap_or(0.0);
        if w <= 0.0 {
            continue;
        }
        let gx = input.grad[base] / g_rms;
        let gy = input.grad[base + 1] / g_rms;
        let gz = input.grad[base + 2] / g_rms;
        let gmag = (gx * gx + gy * gy + gz * gz).sqrt();

        let dx = (input.q[base] - input.q_tilde[base]) / dq_rms;
        let dy = (input.q[base + 1] - input.q_tilde[base + 1]) / dq_rms;
        let dz = (input.q[base + 2] - input.q_tilde[base + 2]) / dq_rms;

        let (pgx, pgy, pgz) = if let Some(pg) = prev_g {
            (
                pg.get(base).copied().unwrap_or(0.0) / g_rms,
                pg.get(base + 1).copied().unwrap_or(0.0) / g_rms,
                pg.get(base + 2).copied().unwrap_or(0.0) / g_rms,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        let (pdx, pdy, pdz) = if let Some(pd) = prev_d {
            (
                pd.get(base).copied().unwrap_or(0.0) / prev_d_rms,
                pd.get(base + 1).copied().unwrap_or(0.0) / prev_d_rms,
                pd.get(base + 2).copied().unwrap_or(0.0) / prev_d_rms,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        let align = (gx * pdx + gy * pdy + gz * pdz).clamp(-4.0, 4.0);
        let pd_mag = (pdx * pdx + pdy * pdy + pdz * pdz).sqrt().min(8.0);

        let fbase = v * NEDO_NODE_FEATURES;
        feats[fbase] = gx;
        feats[fbase + 1] = gy;
        feats[fbase + 2] = gz;
        feats[fbase + 3] = (1.0 + gmag).ln();
        feats[fbase + 4] = dx;
        feats[fbase + 5] = dy;
        feats[fbase + 6] = dz;
        feats[fbase + 7] = (w / w_mean).clamp(0.0, 8.0);
        feats[fbase + 8] = pgx;
        feats[fbase + 9] = pgy;
        feats[fbase + 10] = pgz;
        feats[fbase + 11] = pdx;
        feats[fbase + 12] = pdy;
        feats[fbase + 13] = pdz;
        feats[fbase + 14] = align;
        feats[fbase + 15] = if prev_d.is_some() {
            pd_mag * iter_decay
        } else {
            iter_decay
        };

        // Exact local inverse-Hessian diagonal proxy: (m/dt^2 + k_incident)^{-1} * g_rms.
        let mut k_inc = 0.0f32;
        if let Some(topo) = input.topology
            && v + 1 < topo.row_ptr.len()
        {
            let r0 = topo.row_ptr[v] as usize;
            let r1 = topo.row_ptr[v + 1] as usize;
            for e in r0..r1 {
                k_inc += topo.edge_stiffness.get(e).copied().unwrap_or(0.0).max(0.0);
            }
        }
        let w_dt2 = w * dt2;
        let inv_h_ii = w_dt2 / (1.0 + w_dt2 * k_inc);
        scales[v] = inv_h_ii * g_rms;
    }

    (feats, scales)
}

/// Level-A `.kmdl` NeDO Graph Neural Descent Optimizer slot (`ModelArchitecture::NedoGnnV1`).
///
/// Executes a scale-invariant 1-hop CSR graph message-passing + 2-layer SiLU residual MLP directly
/// from a pure-data `.kmdl` capsule (zero Python, zero non-test panics) with rolling $k_{\text{his}} = 2$
/// gradient/step history and exact dimensional inverse-Hessian residual skip preconditioning.
pub struct CapsuleNedoGnnSlot {
    capsule: Arc<crate::ModelCapsule>,
    hidden: usize,
    w_enc: Vec<f32>,
    b_enc: Vec<f32>,
    w_msg: Vec<f32>,
    w_upd: Vec<f32>,
    b_upd: Vec<f32>,
    w_dec: Vec<f32>,
    b_dec: Vec<f32>,
    hyper: NedoGnnHyper,
}

impl CapsuleNedoGnnSlot {
    /// Load and validate a `ModelArchitecture::NedoGnnV1` `.kmdl` capsule.
    pub fn new(capsule: Arc<crate::ModelCapsule>) -> OracleResult<Self> {
        if capsule.manifest.architecture != crate::ModelArchitecture::NedoGnnV1 {
            return Err(OracleError::InvalidInput(format!(
                "CapsuleNedoGnnSlot requires NedoGnnV1 architecture, got {:?}",
                capsule.manifest.architecture
            )));
        }
        let enc_spec = capsule.tensor_spec("w_enc")?;
        if enc_spec.shape.len() != 2 || enc_spec.shape[1] as usize != NEDO_NODE_FEATURES {
            return Err(OracleError::InvalidInput(format!(
                "NedoGnnV1 w_enc must have shape [H, {NEDO_NODE_FEATURES}], got {:?}",
                enc_spec.shape
            )));
        }
        let hidden = enc_spec.shape[0] as usize;
        if !(1..=512).contains(&hidden) {
            return Err(OracleError::InvalidInput(format!(
                "NedoGnnV1 hidden dim H must be in 1..=512, got {hidden}"
            )));
        }
        let w_enc = capsule.tensor_f32("w_enc")?;
        let b_enc = capsule.tensor_f32("b_enc")?;
        let w_msg = capsule.tensor_f32("w_msg")?;
        let w_upd = capsule.tensor_f32("w_upd")?;
        let b_upd = capsule.tensor_f32("b_upd")?;
        let w_dec = capsule.tensor_f32("w_dec")?;
        let b_dec = capsule.tensor_f32("b_dec")?;
        let hyper_raw = capsule.tensor_f32("hyper")?;

        if b_enc.len() != hidden
            || w_msg.len() != hidden * hidden
            || w_upd.len() != hidden * hidden
            || b_upd.len() != hidden
            || w_dec.len() != 3 * hidden
            || b_dec.len() != 3
            || hyper_raw.len() < 4
        {
            return Err(OracleError::InvalidInput(
                "NedoGnnV1 tensor dimensions do not match hidden dim H".to_owned(),
            ));
        }

        let hyper = NedoGnnHyper {
            step_scale: hyper_raw[0],
            residual_beta: hyper_raw[1],
            grad_eps: hyper_raw[2],
            clip_norm: hyper_raw[3],
        };
        Ok(Self {
            capsule,
            hidden,
            w_enc,
            b_enc,
            w_msg,
            w_upd,
            b_upd,
            w_dec,
            b_dec,
            hyper,
        })
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.hidden
    }

    #[inline]
    pub fn hyper(&self) -> NedoGnnHyper {
        self.hyper
    }
}

impl VariationalStepSlot for CapsuleNedoGnnSlot {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: format!("kerf.kmdl.nedo.{}", self.capsule.manifest.model_id),
            name: format!("NeDO-GNN({})", self.capsule.manifest.model_id),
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
        let d = input.q.len();
        if dq_out.len() != d || !d.is_multiple_of(3) {
            return Err(OracleError::InvalidInput(
                "NedoGnnV1 requires 3D vertex DOFs (len % 3 == 0)".to_owned(),
            ));
        }
        let n_verts = d / 3;
        if n_verts == 0 {
            return Ok(());
        }
        let h = self.hidden;
        let (feats, scales) = extract_nedo_node_features(input, self.hyper.grad_eps);

        // Pass 1: per-vertex feature encode h0 = silu(W_enc * x + b_enc).
        let mut h0 = vec![0.0f32; n_verts * h];
        for v in 0..n_verts {
            let fbase = v * NEDO_NODE_FEATURES;
            let hbase = v * h;
            for c in 0..h {
                let wbase = c * NEDO_NODE_FEATURES;
                let mut acc = self.b_enc[c];
                for f in 0..NEDO_NODE_FEATURES {
                    acc += self.w_enc[wbase + f] * feats[fbase + f];
                }
                h0[hbase + c] = silu_f32(acc);
            }
        }

        // Pass 2: 1-hop CSR graph message aggregation + residual SiLU update + 3D decode.
        let mut diff_agg = vec![0.0f32; h];
        let mut msg_in = vec![0.0f32; h];
        let mut h1 = vec![0.0f32; h];

        for v in 0..n_verts {
            let base = v * 3;
            let scale_v = scales[v];
            if scale_v <= 0.0 {
                dq_out[base] = 0.0;
                dq_out[base + 1] = 0.0;
                dq_out[base + 2] = 0.0;
                continue;
            }
            let hbase = v * h;
            diff_agg.fill(0.0);
            if let Some(topo) = input.topology
                && v + 1 < topo.row_ptr.len()
            {
                let r0 = topo.row_ptr[v] as usize;
                let r1 = topo.row_ptr[v + 1] as usize;
                let mut w_sum = 0.0f32;
                for e in r0..r1 {
                    let u = topo.col_idx.get(e).copied().unwrap_or(0) as usize;
                    if u < n_verts {
                        let ew = topo.edge_stiffness.get(e).copied().unwrap_or(1.0).max(1e-6);
                        let ubase = u * h;
                        for c in 0..h {
                            diff_agg[c] += ew * (h0[ubase + c] - h0[hbase + c]);
                        }
                        w_sum += ew;
                    }
                }
                if w_sum > 0.0 {
                    let inv_w = 1.0 / w_sum;
                    for val in &mut diff_agg {
                        *val *= inv_w;
                    }
                }
            }

            // msg_in = h0[v] + W_msg * diff_agg
            for c in 0..h {
                let wbase = c * h;
                let mut m = 0.0f32;
                for k in 0..h {
                    m += self.w_msg[wbase + k] * diff_agg[k];
                }
                msg_in[c] = h0[hbase + c] + m;
            }

            // h1 = h0[v] + silu(W_upd * msg_in + b_upd)
            for c in 0..h {
                let wbase = c * h;
                let mut acc = self.b_upd[c];
                for k in 0..h {
                    acc += self.w_upd[wbase + k] * msg_in[k];
                }
                h1[c] = h0[hbase + c] + silu_f32(acc);
            }

            // Decode 3D learned correction + analytical Jacobi-Newton residual skip.
            let fbase = v * NEDO_NODE_FEATURES;
            let mut dv = [0.0f32; 3];
            for (a, dv_a) in dv.iter_mut().enumerate() {
                let wbase = a * h;
                let mut dec = self.b_dec[a];
                for c in 0..h {
                    dec += self.w_dec[wbase + c] * h1[c];
                }
                let g_hat = feats[fbase + a];
                *dv_a = self.hyper.step_scale * scale_v * (dec - self.hyper.residual_beta * g_hat);
            }
            if self.hyper.clip_norm > 0.0 {
                let mag = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                if mag > self.hyper.clip_norm && mag > 1e-12 {
                    let s = self.hyper.clip_norm / mag;
                    dv[0] *= s;
                    dv[1] *= s;
                    dv[2] *= s;
                }
            }
            dq_out[base] = dv[0];
            dq_out[base + 1] = dv[1];
            dq_out[base + 2] = dv[2];
        }
        Ok(())
    }
}

/// Deterministic helper constructing a validated `ModelArchitecture::NedoGnnV1` `.kmdl` capsule
/// with hidden width `hidden` (e.g. `hidden = 224` produces a ~420 KB L2-resident NeDO capsule).
///
/// Setting `weight_scale = 0.0` yields an exact Jacobi-Newton identity baseline; nonzero
/// `weight_scale` initializes deterministic residual message-passing weights seeded by `seed`.
pub fn build_nedo_gnn_capsule(
    model_id: impl Into<String>,
    hidden: usize,
    hyper: NedoGnnHyper,
    weight_scale: f32,
    seed: u64,
) -> OracleResult<crate::ModelCapsule> {
    if !(1..=512).contains(&hidden) {
        return Err(OracleError::InvalidInput(format!(
            "hidden dim must be in 1..=512, got {hidden}"
        )));
    }
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15u64;
    let mut next_sym = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (((state >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0) as f32
    };
    let h_u32 = u32::try_from(hidden)
        .map_err(|_| OracleError::InvalidInput("hidden dim overflows u32".to_owned()))?;
    let inv_sqrt_in = weight_scale / (NEDO_NODE_FEATURES as f32).sqrt();
    let inv_sqrt_h = weight_scale / (hidden as f32).sqrt();

    let w_enc: Vec<f32> = (0..hidden * NEDO_NODE_FEATURES)
        .map(|_| next_sym() * inv_sqrt_in)
        .collect();
    let b_enc = vec![0.0f32; hidden];
    let w_msg: Vec<f32> = (0..hidden * hidden)
        .map(|_| next_sym() * inv_sqrt_h)
        .collect();
    let w_upd: Vec<f32> = (0..hidden * hidden)
        .map(|_| next_sym() * inv_sqrt_h)
        .collect();
    let b_upd = vec![0.0f32; hidden];
    let w_dec: Vec<f32> = (0..3 * hidden).map(|_| next_sym() * inv_sqrt_h).collect();
    let b_dec = vec![0.0f32; 3];
    let hyper_buf = [
        hyper.step_scale,
        hyper.residual_beta,
        hyper.grad_eps,
        hyper.clip_norm,
    ];

    crate::ModelCapsule::builder(
        model_id,
        "1.0.0",
        crate::EmbeddedSlotKind::VariationalStep,
        crate::ModelArchitecture::NedoGnnV1,
    )
    .with_estimated_step_us(180)
    .with_max_storage_buffers(5)
    .add_tensor_f32("w_enc", vec![h_u32, NEDO_NODE_FEATURES as u32], &w_enc)
    .add_tensor_f32("b_enc", vec![h_u32], &b_enc)
    .add_tensor_f32("w_msg", vec![h_u32, h_u32], &w_msg)
    .add_tensor_f32("w_upd", vec![h_u32, h_u32], &w_upd)
    .add_tensor_f32("b_upd", vec![h_u32], &b_upd)
    .add_tensor_f32("w_dec", vec![3, h_u32], &w_dec)
    .add_tensor_f32("b_dec", vec![3], &b_dec)
    .add_tensor_f32("hyper", vec![4], &hyper_buf)
    .build()
}
