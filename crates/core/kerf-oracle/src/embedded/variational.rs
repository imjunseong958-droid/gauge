//! Slot 1: Embedded per-iteration variational descent step ([`VariationalStepSlot`]),
//! per-iteration [`GeometricFilter`] (Planar-DAT / IPC CCD), and [`GuardedVariationalDriver`].

use super::{GeodeSgsReport, GeodeSheafGraph, SlotTelemetry, SlotTelemetrySnapshot};
use crate::physics::{
    EnergyEvaluation, LbfgsPhysicsOptimizer, OptimizeConfig, OptimizeOutcome, PhysicsOptimizer,
    SpdOperator, VariationalEnergy, VariationalState,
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
    /// Optional per-CSR-entry edge kind (`GEODE_EDGE_*`). `None` defaults to elastic (`0`).
    pub edge_kind: Option<&'a [u8]>,
    /// Transverse-to-axial stiffness ratio $k_\perp / k_\parallel \in [0, 1]$ (`0.05` for 1D axial
    /// springs/constraints; `1.0` for isotropic DEC cotangent Laplacians).
    pub transverse_stiffness_ratio: f32,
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
    /// Optional per-node physical stalk type (`GEODE_FIBER_*`, length `q.len() / 3`).
    pub fiber_kind: Option<&'a [u8]>,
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

    /// Optionally build an exact global SPD preconditioner $P_\theta$ for Preconditioned L-BFGS
    /// operator fusion ($H_0 = \gamma P_\theta$). Returns `None` for non-SPD direct-step slots.
    fn build_spd_operator_for_step(
        &self,
        _input: &VariationalStepInput<'_>,
        _memory: &mut VariationalStepMemory,
    ) -> Option<OracleResult<Box<dyn SpdOperator>>> {
        None
    }

    /// Optionally build an exact global SPD preconditioner $P_\theta$ directly from a multiphysics
    /// [`GeodeSheafGraph`] and per-node residual force/torque vectors `g_phys` (for
    /// `CoupledPhsWorld`, `WorldArena`, `FractureWorld`, `MpmSolver`, `CosseratRod`, and `FluidGrid`).
    fn build_spd_operator_from_graph(
        &self,
        _graph: &GeodeSheafGraph,
        _g_phys: &[[f32; 3]],
    ) -> Option<OracleResult<Box<dyn SpdOperator>>> {
        None
    }

    /// Optionally apply Track 6 GENERIC conservative-flux subgrid-scale (SGS) turbulence closure
    /// in-place on coarse 3D fluid brick velocities (`u_bricks`), preserving exact linear momentum
    /// and discrete-time kinetic energy passivity. Returns `None` when the loaded slot has no SGS head.
    fn apply_sgs_flux(
        &self,
        _u_bricks: &mut [[f32; 3]],
        _edges: &[(u32, u32, [f32; 3], f32)],
        _dt: f32,
        _voxel_size: f32,
    ) -> Option<GeodeSgsReport> {
        None
    }
}

/// Execution mode for [`GuardedVariationalDriver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariationalDriverMode {
    /// Build SPD $P_\theta$ at iter 0 and refresh every `refresh_every` iters (0 = never refresh
    /// unless curvature resets), driving L-BFGS two-loop recursion with $H_0 = \gamma P_\theta$.
    /// Automatically falls back to `DirectStep` if the slot returns `None`.
    PreconditionedLbfgs {
        refresh_every: usize,
        history: usize,
    },
    /// Evaluate `propose_delta_with_memory` on every iteration (for ablations / non-SPD slots).
    DirectStep,
}

impl Default for VariationalDriverMode {
    fn default() -> Self {
        Self::PreconditionedLbfgs {
            refresh_every: 12,
            history: 7,
        }
    }
}

/// Iterative driver wrapping a [`VariationalStepSlot`] with:
/// 1. Operator-level GEODE-Preconditioned L-BFGS fusion ($H_0 = \gamma P_\theta$) or direct steps,
/// 2. Rolling `(grad, delta)` history window ($k_{\text{his}}$),
/// 3. Per-iteration [`GeometricFilter`] (Planar-DAT) + [`VariationalEnergy::max_feasible_step`] (CCD),
/// 4. Bitwise pinned-DOF invariance (`inv_mass[i] <= 0.0`),
/// 5. Strict per-step Lyapunov descent $E(q_{k+1}) \le E(q_k)$ with backtracking,
/// 6. Automatic deterministic fallback (`LbfgsPhysicsOptimizer` by default) whenever a step fails.
pub struct GuardedVariationalDriver {
    step_slot: Arc<dyn VariationalStepSlot>,
    geometric_filter: Option<Arc<dyn GeometricFilter>>,
    fallback: Arc<dyn PhysicsOptimizer>,
    mode: VariationalDriverMode,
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
            mode: VariationalDriverMode::default(),
            telemetry: SlotTelemetry::default(),
        }
    }

    pub fn with_default_fallback(
        step_slot: Arc<dyn VariationalStepSlot>,
        geometric_filter: Option<Arc<dyn GeometricFilter>>,
    ) -> Self {
        let fb = Arc::new(LbfgsPhysicsOptimizer::default());
        Self::new(step_slot, geometric_filter, fb)
    }

    /// Select the execution mode (`PreconditionedLbfgs` by default, or `DirectStep`).
    pub fn with_mode(mut self, mode: VariationalDriverMode) -> Self {
        self.mode = mode;
        self
    }

    #[inline]
    pub fn mode(&self) -> VariationalDriverMode {
        self.mode
    }

    pub fn telemetry(&self) -> SlotTelemetrySnapshot {
        self.telemetry.snapshot()
    }

    /// Filter `scratch.dq_f64` through pinned-DOF zeroing, Planar-DAT, IPC CCD, and monotone
    /// Lyapunov backtracking. Returns `(accepted_scale, trial_eval)` on acceptance.
    fn try_guarded_step(
        &self,
        q: &[f64],
        state: &VariationalState,
        energy: &dyn VariationalEnergy,
        current_energy: f64,
        cfg: &OptimizeConfig,
        scratch: &mut StepScratch,
    ) -> Option<(f64, EnergyEvaluation)> {
        let d = q.len();
        let inv_mass = &state.inv_mass;
        let zero_pinned = |v: &mut [f64]| {
            v.iter_mut()
                .zip(inv_mass)
                .filter(|(_, w)| **w <= 0.0)
                .for_each(|(x, _)| *x = 0.0);
        };
        zero_pinned(&mut scratch.dq_f64);
        let clamp_unit = |x: f64| {
            if x.is_finite() && x > 0.0 {
                x.min(1.0)
            } else {
                0.0
            }
        };
        let mut alpha = self.geometric_filter.as_deref().map_or(1.0, |filter| {
            clamp_unit(filter.filter_step(q, &mut scratch.dq_f64))
        });
        zero_pinned(&mut scratch.dq_f64);
        if alpha > 0.0 {
            alpha = alpha.min(clamp_unit(energy.max_feasible_step(q, &scratch.dq_f64)));
        }
        let mut bt = alpha;
        for _ in 0..24 {
            if !(bt > 1e-12 && bt.is_finite()) {
                break;
            }
            for i in 0..d {
                scratch.q_trial[i] = if inv_mass[i] > 0.0 {
                    q[i] + bt * scratch.dq_f64[i]
                } else {
                    q[i]
                };
            }
            let trial = energy.evaluate(&scratch.q_trial);
            if trial.energy.is_finite()
                && trial.residual_grad.len() == d
                && (!cfg.require_monotone_descent || trial.energy <= current_energy)
            {
                return Some((bt, trial));
            }
            bt *= 0.5;
        }
        None
    }
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn apply_free_spd(op: &dyn SpdOperator, inv_mass: &[f64], src: &[f64], dst: &mut [f64]) -> bool {
    if op.apply_spd(src, dst).is_err() {
        return false;
    }
    for (v, &im) in dst.iter_mut().zip(inv_mass) {
        if im <= 0.0 {
            *v = 0.0;
        } else if !v.is_finite() {
            return false;
        }
    }
    true
}

fn curvature_regime_shifted(
    inv_mass: &[f64],
    h_build: Option<&[f64]>,
    h_cur: Option<&[f64]>,
) -> bool {
    let (Some(old), Some(cur)) = (h_build, h_cur) else {
        return false;
    };
    inv_mass
        .iter()
        .zip(old.iter().zip(cur.iter()))
        .any(|(&im, (&ho, &hc))| {
            im > 0.0
                && if ho.abs() > 1e-12 {
                    ((hc - ho) / ho).abs() > 4.0
                } else {
                    hc.abs() > 1e-6
                }
        })
}

struct StepScratch {
    q_tilde_f32: Vec<f32>,
    inv_mass_f32: Vec<f32>,
    q_f32: Vec<f32>,
    grad_f32: Vec<f32>,
    g_free: Vec<f64>,
    dq_f32: Vec<f32>,
    dq_f64: Vec<f64>,
    q_trial: Vec<f64>,
    k_his: usize,
    grad_hist: VecDeque<Vec<f32>>,
    delta_hist: VecDeque<Vec<f32>>,
    proposed_hist: VecDeque<Vec<f32>>,
}

impl StepScratch {
    fn new(state: &VariationalState, k_his: usize) -> Self {
        let d = state.q.len();
        Self {
            q_tilde_f32: state.q_tilde.iter().map(|&v| v as f32).collect(),
            inv_mass_f32: state.inv_mass.iter().map(|&v| v as f32).collect(),
            q_f32: vec![0.0; d],
            grad_f32: vec![0.0; d],
            g_free: vec![0.0; d],
            dq_f32: vec![0.0; d],
            dq_f64: vec![0.0; d],
            q_trial: vec![0.0; d],
            k_his,
            grad_hist: VecDeque::with_capacity(k_his),
            delta_hist: VecDeque::with_capacity(k_his),
            proposed_hist: VecDeque::with_capacity(k_his),
        }
    }

    fn push_history(&mut self, bt: f64) {
        if self.k_his == 0 {
            return;
        }
        if self.grad_hist.len() == self.k_his {
            self.grad_hist.pop_front();
            self.delta_hist.pop_front();
            self.proposed_hist.pop_front();
        }
        self.grad_hist
            .push_back(self.g_free.iter().map(|&v| v as f32).collect());
        self.delta_hist
            .push_back(self.dq_f64.iter().map(|&v| (bt * v) as f32).collect());
        self.proposed_hist.push_back(self.dq_f32.clone());
    }

    fn with_input<R>(
        &mut self,
        q: &[f64],
        dt: f32,
        iteration: usize,
        energy: &dyn VariationalEnergy,
        diag_h_f32: Option<&[f32]>,
        f: impl FnOnce(&VariationalStepInput<'_>, &mut [f32]) -> R,
    ) -> R {
        for i in 0..q.len() {
            self.q_f32[i] = q[i] as f32;
            self.grad_f32[i] = self.g_free[i] as f32;
        }
        let gh: Vec<&[f32]> = self.grad_hist.iter().map(Vec::as_slice).collect();
        let dh: Vec<&[f32]> = self.delta_hist.iter().map(Vec::as_slice).collect();
        let ph: Vec<&[f32]> = self.proposed_hist.iter().map(Vec::as_slice).collect();
        let inp = VariationalStepInput {
            q: &self.q_f32,
            q_tilde: &self.q_tilde_f32,
            inv_mass: &self.inv_mass_f32,
            grad: &self.grad_f32,
            dt,
            iteration,
            topology: energy.graph_topology(),
            grad_history: &gh,
            delta_history: &dh,
            proposed_delta_history: &ph,
            diag_hessian: diag_h_f32,
            fiber_kind: energy.fiber_kinds(),
        };
        f(&inp, &mut self.dq_f32)
    }
}

struct PlbfgsState {
    refresh_every: usize,
    history: usize,
    op: Option<Box<dyn SpdOperator>>,
    build_diag_h: Option<Vec<f64>>,
    last_build_iter: usize,
    last_backtracked: bool,
    pairs: VecDeque<(Vec<f64>, Vec<f64>, f64)>,
    cached_gamma: Option<f64>,
    q_vec: Vec<f64>,
    r_vec: Vec<f64>,
    py_buf: Vec<f64>,
    alpha_buf: Vec<f64>,
}

impl PlbfgsState {
    fn new(refresh_every: usize, history: usize, d: usize) -> Self {
        let h = history.clamp(1, 32);
        Self {
            refresh_every,
            history: h,
            op: None,
            build_diag_h: None,
            last_build_iter: 0,
            last_backtracked: false,
            pairs: VecDeque::with_capacity(h),
            cached_gamma: None,
            q_vec: vec![0.0; d],
            r_vec: vec![0.0; d],
            py_buf: vec![0.0; d],
            alpha_buf: vec![0.0; h],
        }
    }

    fn clear_history(&mut self) {
        self.pairs.clear();
        self.cached_gamma = None;
    }

    fn push_secant(&mut self, s: Vec<f64>, y: Vec<f64>) {
        let (sy, sn, yn) = (
            dot_f64(&s, &y),
            dot_f64(&s, &s).sqrt(),
            dot_f64(&y, &y).sqrt(),
        );
        if sy.is_finite() && sn.is_finite() && yn.is_finite() && sy > 1e-12 * sn * yn && sy > 1e-30
        {
            if self.pairs.len() == self.history {
                self.pairs.pop_front();
            }
            self.pairs.push_back((s, y, 1.0 / sy));
            self.cached_gamma = None;
        }
    }

    fn compute_direction(&mut self, g_free: &[f64], inv_mass: &[f64], dq_out: &mut [f64]) -> bool {
        let Some(op) = self.op.as_deref() else {
            return false;
        };
        let hist_len = self.pairs.len();
        self.q_vec.copy_from_slice(g_free);
        for j in (0..hist_len).rev() {
            let (s_j, y_j, rho_j) = &self.pairs[j];
            let a = rho_j * dot_f64(s_j, &self.q_vec);
            self.alpha_buf[j] = a;
            for (qv, &yv) in self.q_vec.iter_mut().zip(y_j) {
                *qv -= a * yv;
            }
        }
        let gamma = match (self.pairs.back(), self.cached_gamma) {
            (None, _) => 1.0,
            (_, Some(g)) => g,
            (Some((_, y_last, rho_last)), None) => {
                let g_val = apply_free_spd(op, inv_mass, y_last, &mut self.py_buf)
                    .then(|| dot_f64(y_last, &self.py_buf))
                    .filter(|&ypy| ypy > 1e-24 && ypy.is_finite())
                    .map_or(1.0, |ypy| ((1.0 / rho_last) / ypy).clamp(1e-3, 1e3));
                *self.cached_gamma.insert(g_val)
            }
        };
        if !apply_free_spd(op, inv_mass, &self.q_vec, &mut self.r_vec) {
            return false;
        }
        for v in &mut self.r_vec {
            *v *= gamma;
        }
        for j in 0..hist_len {
            let (s_j, y_j, rho_j) = &self.pairs[j];
            let coeff = self.alpha_buf[j] - rho_j * dot_f64(y_j, &self.r_vec);
            for (rv, &sv) in self.r_vec.iter_mut().zip(s_j) {
                *rv += coeff * sv;
            }
        }
        if assign_neg_free(&self.r_vec, g_free, inv_mass, dq_out) {
            return true;
        }
        self.clear_history();
        self.compute_pure_precond_descent(g_free, inv_mass, dq_out)
    }

    fn compute_pure_precond_descent(
        &mut self,
        g_free: &[f64],
        inv_mass: &[f64],
        dq_out: &mut [f64],
    ) -> bool {
        let Some(op) = self.op.as_deref() else {
            return false;
        };
        apply_free_spd(op, inv_mass, g_free, &mut self.r_vec)
            && assign_neg_free(&self.r_vec, g_free, inv_mass, dq_out)
    }
}

fn assign_neg_free(r: &[f64], g_free: &[f64], inv_mass: &[f64], dq_out: &mut [f64]) -> bool {
    let (mut g_dot_dq, mut all_finite) = (0.0, true);
    for i in 0..g_free.len() {
        if inv_mass[i] > 0.0 {
            let v = -r[i];
            all_finite &= v.is_finite();
            dq_out[i] = v;
            g_dot_dq += g_free[i] * v;
        } else {
            dq_out[i] = 0.0;
        }
    }
    all_finite && g_dot_dq < 0.0 && g_dot_dq.is_finite()
}

impl PhysicsOptimizer for GuardedVariationalDriver {
    fn descriptor(&self) -> OracleDescriptor {
        let (s, f) = (self.step_slot.descriptor(), self.fallback.descriptor());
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
        let mut scratch = StepScratch::new(state, self.step_slot.history_window().min(16));
        let mut slot_memory = VariationalStepMemory::default();
        let mut plbfgs = match self.mode {
            VariationalDriverMode::PreconditionedLbfgs {
                refresh_every,
                history,
            } => Some(PlbfgsState::new(refresh_every, history, d)),
            VariationalDriverMode::DirectStep => None,
        };
        let mut iters = 0usize;

        while iters < cfg.max_iters {
            if ctx.is_cancelled() {
                return Err(OracleError::Cancelled);
            }
            let mut free_grad_sq = 0.0;
            for i in 0..d {
                let g = if state.inv_mass[i] > 0.0 {
                    eval.residual_grad[i]
                } else {
                    0.0
                };
                scratch.g_free[i] = g;
                free_grad_sq += g * g;
            }
            let grad_norm = free_grad_sq.sqrt();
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

            let mut step_accepted = false;

            if let Some(pb) = plbfgs.as_mut() {
                let need_sched = pb.op.is_none()
                    || (pb.refresh_every > 0
                        && iters.saturating_sub(pb.last_build_iter) >= pb.refresh_every);
                let check_h = need_sched || pb.last_backtracked || iters.is_multiple_of(4);
                let cur_diag_h = check_h
                    .then(|| energy.diagonal_hessian(&q).filter(|h| h.len() == d))
                    .flatten();
                let shifted = check_h
                    && curvature_regime_shifted(
                        &state.inv_mass,
                        pb.build_diag_h.as_deref(),
                        cur_diag_h.as_deref(),
                    );
                if shifted {
                    pb.clear_history();
                }

                let mut switched_to_direct = false;
                if need_sched || shifted {
                    let diag_h_f32: Option<Vec<f32>> = cur_diag_h
                        .as_ref()
                        .map(|h| h.iter().map(|&v| v as f32).collect());
                    match scratch.with_input(
                        &q,
                        state.dt as f32,
                        iters,
                        energy,
                        diag_h_f32.as_deref(),
                        |inp, _| {
                            self.step_slot
                                .build_spd_operator_for_step(inp, &mut slot_memory)
                        },
                    ) {
                        None => switched_to_direct = true,
                        Some(Ok(op)) => {
                            pb.op = Some(op);
                            pb.build_diag_h = cur_diag_h;
                            pb.last_build_iter = iters;
                            pb.cached_gamma = None;
                        }
                        Some(Err(OracleError::Cancelled)) => return Err(OracleError::Cancelled),
                        Some(Err(_)) => pb.op = None,
                    }
                }

                if switched_to_direct {
                    plbfgs = None;
                } else if pb.op.is_some() {
                    let had_history = !pb.pairs.is_empty();
                    let mut accepted = None;
                    for attempt in 0..=usize::from(had_history) {
                        let ok = if attempt == 0 {
                            pb.compute_direction(
                                &scratch.g_free,
                                &state.inv_mass,
                                &mut scratch.dq_f64,
                            )
                        } else {
                            pb.clear_history();
                            pb.compute_pure_precond_descent(
                                &scratch.g_free,
                                &state.inv_mass,
                                &mut scratch.dq_f64,
                            )
                        };
                        if ok {
                            for i in 0..d {
                                scratch.dq_f32[i] = scratch.dq_f64[i] as f32;
                            }
                            accepted = self.try_guarded_step(
                                &q,
                                state,
                                energy,
                                eval.energy,
                                cfg,
                                &mut scratch,
                            );
                            if accepted.is_some() {
                                break;
                            }
                        }
                    }
                    if let Some((bt, trial)) = accepted {
                        let (mut s_k, mut y_k) = (vec![0.0f64; d], vec![0.0f64; d]);
                        for i in 0..d {
                            if state.inv_mass[i] > 0.0 {
                                s_k[i] = scratch.q_trial[i] - q[i];
                                y_k[i] = trial.residual_grad[i] - scratch.g_free[i];
                            }
                        }
                        pb.push_secant(s_k, y_k);
                        pb.last_backtracked = bt < 0.99;
                        scratch.push_history(bt);
                        q.copy_from_slice(&scratch.q_trial);
                        eval = trial;
                        step_accepted = true;
                    }
                }
            }

            if plbfgs.is_none() {
                let diag_h_f32: Option<Vec<f32>> = energy
                    .diagonal_hessian(&q)
                    .filter(|h| h.len() == d)
                    .map(|h| h.into_iter().map(|v| v as f32).collect());
                scratch.dq_f32.fill(0.0);
                let res = scratch.with_input(
                    &q,
                    state.dt as f32,
                    iters,
                    energy,
                    diag_h_f32.as_deref(),
                    |inp, dq_out| {
                        self.step_slot
                            .propose_delta_with_memory(inp, &mut slot_memory, dq_out)
                    },
                );
                let slot_ok = match res {
                    Ok(()) => scratch.dq_f32.iter().all(|v| v.is_finite()),
                    Err(OracleError::Cancelled) => return Err(OracleError::Cancelled),
                    Err(_) => false,
                };
                if slot_ok {
                    for i in 0..d {
                        let v = if state.inv_mass[i] > 0.0 {
                            f64::from(scratch.dq_f32[i])
                        } else {
                            scratch.dq_f32[i] = 0.0;
                            0.0
                        };
                        scratch.dq_f64[i] = v;
                    }
                    if let Some((bt, trial)) =
                        self.try_guarded_step(&q, state, energy, eval.energy, cfg, &mut scratch)
                    {
                        scratch.push_history(bt);
                        q.copy_from_slice(&scratch.q_trial);
                        eval = trial;
                        step_accepted = true;
                    }
                }
            }

            if !step_accepted {
                let rem_state = VariationalState { q, ..state.clone() };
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
#[derive(Clone, Debug, PartialEq)]
pub struct GraphTopologyOwned {
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub edge_rest_len: Vec<f32>,
    pub edge_stiffness: Vec<f32>,
    /// Optional per-CSR-entry edge kind (`GEODE_EDGE_*`; empty means all elastic).
    pub edge_kind: Vec<u8>,
    /// Transverse-to-axial stiffness ratio $k_\perp / k_\parallel \in [0, 1]$.
    pub transverse_stiffness_ratio: f32,
}

impl Default for GraphTopologyOwned {
    fn default() -> Self {
        Self {
            row_ptr: Vec::new(),
            col_idx: Vec::new(),
            edge_rest_len: Vec::new(),
            edge_stiffness: Vec::new(),
            edge_kind: Vec::new(),
            transverse_stiffness_ratio: 0.05,
        }
    }
}

#[inline]
fn edge_dist_f32(rest_pos: &[[f64; 3]], i: usize, j: usize) -> f32 {
    let pi = rest_pos.get(i).copied().unwrap_or([0.0; 3]);
    let pj = rest_pos.get(j).copied().unwrap_or([0.0; 3]);
    let (dx, dy, dz) = (pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]);
    ((dx * dx + dy * dy + dz * dz).sqrt() as f32).max(1e-6)
}

impl GraphTopologyOwned {
    /// Build a symmetric CSR graph from triangle indices, rest vertex positions, and uniform
    /// axial spring stiffness scale (`transverse_stiffness_ratio = 0.05`).
    pub fn from_triangles(
        vertex_count: usize,
        triangles: &[[u32; 3]],
        rest_pos: &[[f64; 3]],
        edge_stiffness: f32,
    ) -> Self {
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); vertex_count];
        for &[i0, i1, i2] in triangles {
            for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
                if (a as usize) < vertex_count && (b as usize) < vertex_count && a != b {
                    adj[a as usize].push(b);
                    adj[b as usize].push(a);
                }
            }
        }
        let k_val = edge_stiffness.max(0.0);
        let mut row_ptr = Vec::with_capacity(vertex_count + 1);
        let (mut col_idx, mut edge_rest_len, mut edge_stiffness) =
            (Vec::new(), Vec::new(), Vec::new());
        row_ptr.push(0);
        for (i, nbrs) in adj.iter_mut().enumerate() {
            nbrs.sort_unstable();
            nbrs.dedup();
            for &j in nbrs.iter() {
                col_idx.push(j);
                edge_rest_len.push(edge_dist_f32(rest_pos, i, j as usize));
                edge_stiffness.push(k_val);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        Self {
            row_ptr,
            col_idx,
            edge_rest_len,
            edge_stiffness,
            ..Self::default()
        }
    }

    /// Build a CSR graph from an existing isotropic DEC CSR Laplacian (`row_ptr`, `col_idx`,
    /// per-edge `weights`), rest vertex positions, and a uniform stiffness multiplier `scale`
    /// (`transverse_stiffness_ratio = 1.0`).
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
            for (local, &col) in col_idx[row[0]..row[1]].iter().enumerate() {
                edge_rest_len.push(edge_dist_f32(rest_pos, i, col));
                let w = weights.get(row[0] + local).copied().unwrap_or(1.0);
                edge_stiffness.push((scale * w).max(0.0) as f32);
            }
        }
        Self {
            row_ptr: row_ptr.iter().map(|&r| r as u32).collect(),
            col_idx: col_idx.iter().map(|&c| c as u32).collect(),
            edge_rest_len,
            edge_stiffness,
            transverse_stiffness_ratio: 1.0,
            ..Self::default()
        }
    }

    /// Attach per-CSR-entry edge kinds (`GEODE_EDGE_*`).
    pub fn with_edge_kind(mut self, edge_kind: Vec<u8>) -> Self {
        self.edge_kind = edge_kind;
        self
    }

    /// Override the transverse-to-axial stiffness ratio $k_\perp / k_\parallel \in [0, 1]$.
    pub fn with_transverse_ratio(mut self, ratio: f32) -> Self {
        self.transverse_stiffness_ratio = ratio.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn as_ref(&self) -> GraphTopologyRef<'_> {
        GraphTopologyRef {
            row_ptr: &self.row_ptr,
            col_idx: &self.col_idx,
            edge_rest_len: &self.edge_rest_len,
            edge_stiffness: &self.edge_stiffness,
            edge_kind: (!self.edge_kind.is_empty()).then_some(self.edge_kind.as_slice()),
            transverse_stiffness_ratio: self.transverse_stiffness_ratio,
        }
    }
}
