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

/// Sparse CSR mesh/constraint graph passed into [`VariationalStepSlot`] (GEODE ready).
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

/// Caller-owned per-solve rolling scalar memory (e.g. GEODE per-AMG-level GRU state) keeping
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

/// Slot 1: Embedded per-iteration variational descent proposer (GEODE / learned Newton).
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

    /// Build a CSR graph from an existing CSR Laplacian (`row_ptr`, `col_idx`, per-edge `weights`),
    /// rest vertex positions, and a uniform stiffness multiplier `scale`.
    pub fn from_csr_weights(
        row_ptr: &[usize],
        col_idx: &[usize],
        weights: &[f64],
        rest_pos: &[[f64; 3]],
        scale: f64,
    ) -> Self {
        let mut edge_rest_len = Vec::with_capacity(col_idx.len());
        let mut edge_stiffness = Vec::with_capacity(col_idx.len());
        for (i, row) in row_ptr.windows(2).enumerate() {
            let pi = rest_pos.get(i).copied().unwrap_or([0.0; 3]);
            for (local, &col) in col_idx[row[0]..row[1]].iter().enumerate() {
                let pj = rest_pos.get(col).copied().unwrap_or([0.0; 3]);
                let d = [pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]];
                let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() as f32;
                edge_rest_len.push(len.max(1e-6));
                let w = weights.get(row[0] + local).copied().unwrap_or(1.0);
                edge_stiffness.push((scale * w).max(0.0) as f32);
            }
        }
        Self {
            row_ptr: row_ptr.iter().map(|&r| r as u32).collect(),
            col_idx: col_idx.iter().map(|&c| c as u32).collect(),
            edge_rest_len,
            edge_stiffness,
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
