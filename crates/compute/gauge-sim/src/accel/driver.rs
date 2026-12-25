//! Guarded Preconditioned L-BFGS variational driver wrapping any [`PhysicsAccelerator`]
//! with Planar-DAT, IPC CCD, bitwise pinned-DOF invariance, Lyapunov descent, and deterministic
//! [`LbfgsPhysicsOptimizer`] fallback.

use super::{
    rigid_body_nullspace_3dof, validate_variational_inputs, AmortizedDeflationCache, AxiomMask,
    DimensionlessOperatorSpec, EnergyEvaluation, GeometricFilter, LbfgsPhysicsOptimizer,
    OptimizeConfig, OptimizeOutcome, OwnedBnnDeflatedOperator, PhysicsAccelerator,
    PhysicsOptimizer, SimSolveError, SimSolveResult, SlotTelemetry, SlotTelemetrySnapshot,
    SolveContext, SolverBackendKind, SolverDescriptor, SpdOperator, VariationalEnergy,
    VariationalState,
};
use gauge_geom::dec::CsrMatrix;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Execution mode for [`PreconditionedVariationalDriver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariationalDriverMode {
    /// Build GEODE 0006 BNN-deflated SPD $P_\theta$ at iter 0 and refresh every `refresh_every`
    /// iters (0 = never refresh unless curvature shifts), driving L-BFGS two-loop recursion with
    /// $H_0 = \gamma P_\theta$.
    PreconditionedLbfgs {
        refresh_every: usize,
        history: usize,
    },
}

impl Default for VariationalDriverMode {
    fn default() -> Self {
        Self::PreconditionedLbfgs {
            refresh_every: 6,
            history: 7,
        }
    }
}

/// Iterative variational driver enforcing all mathematical safety invariants around a
/// GEODE 0006 [`PhysicsAccelerator`] via amortized BNN SPD deflation.
pub struct PreconditionedVariationalDriver {
    accelerator: Arc<dyn PhysicsAccelerator>,
    geometric_filter: Option<Arc<dyn GeometricFilter>>,
    fallback: Arc<dyn PhysicsOptimizer>,
    mode: VariationalDriverMode,
    telemetry: SlotTelemetry,
    deflation_cache: Mutex<AmortizedDeflationCache>,
}

impl PreconditionedVariationalDriver {
    pub fn new(
        accelerator: Arc<dyn PhysicsAccelerator>,
        geometric_filter: Option<Arc<dyn GeometricFilter>>,
        fallback: Arc<dyn PhysicsOptimizer>,
    ) -> Self {
        Self {
            accelerator,
            geometric_filter,
            fallback,
            mode: VariationalDriverMode::default(),
            telemetry: SlotTelemetry::default(),
            deflation_cache: Mutex::new(AmortizedDeflationCache::default()),
        }
    }

    pub fn with_default_fallback(
        accelerator: Arc<dyn PhysicsAccelerator>,
        geometric_filter: Option<Arc<dyn GeometricFilter>>,
    ) -> Self {
        let fb = Arc::new(LbfgsPhysicsOptimizer::default());
        Self::new(accelerator, geometric_filter, fb)
    }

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

    /// Return `(builds, hits, reprojections)` from the driver's [`AmortizedDeflationCache`].
    pub fn deflation_cache_stats(&self) -> (usize, usize, usize) {
        let g = self
            .deflation_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (g.builds, g.hits, g.reprojections)
    }

    fn try_guarded_step(
        &self,
        q: &[f64],
        state: &VariationalState,
        energy: &dyn VariationalEnergy,
        current_energy: f64,
        cfg: &OptimizeConfig,
        scratch: &mut StepScratch,
    ) -> Option<(f64, f64, EnergyEvaluation)> {
        let (d, inv_mass) = (q.len(), &state.inv_mass);
        let zero_pinned = |v: &mut [f64]| {
            for (x, &w) in v.iter_mut().zip(inv_mass) {
                if w <= 0.0 {
                    *x = 0.0;
                }
            }
        };
        zero_pinned(&mut scratch.dq_f64);
        let raw_norm = dot_f64(&scratch.dq_f64, &scratch.dq_f64).sqrt();
        let clamp_unit = |x: f64| {
            if x.is_finite() && x > 0.0 {
                x.min(1.0)
            } else {
                0.0
            }
        };
        let mut alpha = self
            .geometric_filter
            .as_deref()
            .map_or(1.0, |f| clamp_unit(f.filter_step(q, &mut scratch.dq_f64)));
        zero_pinned(&mut scratch.dq_f64);
        let trunc_frac = if self.geometric_filter.is_some() && raw_norm > 1e-12 {
            let diff_sq: f64 = scratch
                .dq_f64
                .iter()
                .zip(&scratch.dq_f32)
                .map(|(&f, &r)| (alpha * f - f64::from(r)).powi(2))
                .sum();
            (diff_sq.sqrt() / raw_norm).clamp(0.0, 1.0)
        } else {
            0.0
        };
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
                return Some((bt, trunc_frac, trial));
            }
            bt *= 0.5;
        }
        None
    }

    fn build_bnn_deflation_operator(
        &self,
        q: &[f64],
        state: &VariationalState,
        energy: &dyn VariationalEnergy,
        cur_diag_h: Option<&[f64]>,
    ) -> Option<Box<dyn SpdOperator>> {
        if !self.accelerator.is_active() {
            return None;
        }
        let d = q.len();
        if d == 0 {
            return None;
        }
        let free_mask: Vec<bool> = state.inv_mass.iter().map(|&im| im > 0.0).collect();

        // Prefer exact block sparse Hessian supplied by the energy; fall back to directional
        // spring-block Hessian assembled from `graph_topology()` + `diagonal_hessian()`.
        let (k_mat, n_nodes, stride) = if let Some(h_csr) = energy
            .sparse_hessian(q)
            .filter(|m| m.n_rows == d && m.n_cols == d)
        {
            let stride = if d.is_multiple_of(3) { 3 } else { 1 };
            (h_csr, d / stride, stride)
        } else {
            let topo = energy.graph_topology()?;
            let n_nodes = topo.row_ptr.len().saturating_sub(1);
            if n_nodes == 0 || !d.is_multiple_of(n_nodes) {
                return None;
            }
            let stride = d / n_nodes;
            let inv_dt2 = 1.0 / (state.dt * state.dt).max(1e-12);
            let rho = f64::from(topo.transverse_stiffness_ratio).clamp(0.05, 1.0);
            let mut diag_blk = vec![0.0f64; d];
            let mut triplets: Vec<(usize, usize, f64)> =
                Vec::with_capacity(topo.col_idx.len() * stride * stride + d);
            for u in 0..n_nodes {
                let start = topo.row_ptr[u] as usize;
                let end = (topo.row_ptr[u + 1] as usize).min(topo.col_idx.len());
                for idx in start..end {
                    let v = topo.col_idx[idx] as usize;
                    if v >= n_nodes || v <= u {
                        continue;
                    }
                    let k_e = f64::from(topo.edge_stiffness.get(idx).copied().unwrap_or(0.0));
                    if !(k_e.is_finite() && k_e > 0.0) {
                        continue;
                    }
                    if stride == 3 && rho < 0.999 {
                        let diff = [
                            q[3 * v] - q[3 * u],
                            q[3 * v + 1] - q[3 * u + 1],
                            q[3 * v + 2] - q[3 * u + 2],
                        ];
                        let n2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
                        let dir = if n2 > 1e-18 {
                            let inv = 1.0 / n2.sqrt();
                            [diff[0] * inv, diff[1] * inv, diff[2] * inv]
                        } else {
                            [1.0, 0.0, 0.0]
                        };
                        for a in 0..3 {
                            for b in 0..3 {
                                let k_ab = k_e
                                    * (if a == b { rho } else { 0.0 }
                                        + (1.0 - rho) * dir[a] * dir[b]);
                                if k_ab.abs() <= 1e-15 {
                                    continue;
                                }
                                let (du, dv) = (3 * u + a, 3 * v + b);
                                let (du_b, dv_a) = (3 * u + b, 3 * v + a);
                                if free_mask[du] && free_mask[dv] {
                                    triplets.push((du, dv, -k_ab));
                                    triplets.push((dv, du, -k_ab));
                                }
                                if a == b {
                                    if free_mask[du] {
                                        diag_blk[du] += k_ab;
                                    }
                                    if free_mask[dv] {
                                        diag_blk[dv] += k_ab;
                                    }
                                } else {
                                    if free_mask[du] && free_mask[du_b] {
                                        triplets.push((du, du_b, k_ab));
                                    }
                                    if free_mask[dv_a] && free_mask[dv] {
                                        triplets.push((dv_a, dv, k_ab));
                                    }
                                }
                            }
                        }
                    } else {
                        for a in 0..stride {
                            let (du, dv) = (u * stride + a, v * stride + a);
                            if free_mask[du] && free_mask[dv] {
                                triplets.push((du, dv, -k_e));
                                triplets.push((dv, du, -k_e));
                                diag_blk[du] += k_e;
                                diag_blk[dv] += k_e;
                            }
                        }
                    }
                }
            }
            for i in 0..d {
                if free_mask[i] {
                    let m_i = inv_dt2 / state.inv_mass[i].max(1e-12);
                    let h_i = cur_diag_h
                        .and_then(|h| h.get(i).copied())
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(0.0);
                    let d_ii = (diag_blk[i] + m_i).max(h_i).max(1e-6);
                    triplets.push((i, i, d_ii));
                } else {
                    triplets.push((i, i, 1.0));
                }
            }
            let k_mat = CsrMatrix::from_triplets(d, d, &triplets).ok()?;
            (k_mat, n_nodes, stride)
        };

        let mut node_pos = Vec::with_capacity(d);
        let mut pos_f64 = Vec::with_capacity(n_nodes);
        for u in 0..n_nodes {
            let p64 = if stride >= 3 {
                [q[u * stride], q[u * stride + 1], q[u * stride + 2]]
            } else {
                [q[u * stride], 0.0, 0.0]
            };
            pos_f64.push(p64);
            let p32 = [p64[0] as f32, p64[1] as f32, p64[2] as f32];
            for _ in 0..stride {
                node_pos.push(p32);
            }
        }
        let mut v_null = energy.near_nullspace(q);
        if v_null.is_empty() && stride == 3 {
            v_null = rigid_body_nullspace_3dof(&pos_f64, &free_mask);
        }
        let spec = DimensionlessOperatorSpec::from_csr(
            &k_mat,
            node_pos,
            free_mask,
            0,
            AxiomMask::ELASTICITY,
        )
        .ok()?;
        let mut cache = self
            .deflation_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let basis = cache
            .get_or_build(&spec, self.accelerator.as_ref(), &v_null)?
            .clone();
        Some(Box::new(OwnedBnnDeflatedOperator::new(
            spec, basis, None, true,
        )))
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
    g_free: Vec<f64>,
    dq_f32: Vec<f32>,
    dq_f64: Vec<f64>,
    q_trial: Vec<f64>,
}

impl StepScratch {
    fn new(state: &VariationalState) -> Self {
        let d = state.q.len();
        Self {
            g_free: vec![0.0; d],
            dq_f32: vec![0.0; d],
            dq_f64: vec![0.0; d],
            q_trial: vec![0.0; d],
        }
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

impl PhysicsOptimizer for PreconditionedVariationalDriver {
    fn descriptor(&self) -> SolverDescriptor {
        let (s, f) = (self.accelerator.descriptor(), self.fallback.descriptor());
        SolverDescriptor {
            id: format!("gauge.sim.variational:{}+{}", s.id, f.id),
            name: format!("GuardedStep({}) -> {}", s.name, f.name),
            kind: SolverBackendKind::Composite,
            deterministic: s.deterministic && f.deterministic,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn minimize(
        &self,
        state: &VariationalState,
        energy: &dyn VariationalEnergy,
        cfg: &OptimizeConfig,
        ctx: &SolveContext,
    ) -> SimSolveResult<OptimizeOutcome> {
        if ctx.is_cancelled() {
            return Err(SimSolveError::Cancelled);
        }
        validate_variational_inputs(state, cfg)?;
        let d = state.q.len();
        let mut q = state.q.clone();
        let mut eval = energy.evaluate(&q);
        if !eval.energy.is_finite() || eval.residual_grad.len() != d {
            return Err(SimSolveError::InvalidInput(
                "non-finite initial energy or gradient mismatch".to_owned(),
            ));
        }
        let initial_energy = eval.energy;
        let mut scratch = StepScratch::new(state);
        let VariationalDriverMode::PreconditionedLbfgs {
            refresh_every,
            history,
        } = self.mode;
        let mut pb = PlbfgsState::new(refresh_every, history, d);
        let mut iters = 0usize;

        while iters < cfg.max_iters {
            if ctx.is_cancelled() {
                return Err(SimSolveError::Cancelled);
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
            if free_grad_sq.sqrt() <= cfg.grad_tol {
                break;
            }

            let mut step_accepted = false;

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

            if need_sched || shifted {
                if let Some(op) =
                    self.build_bnn_deflation_operator(&q, state, energy, cur_diag_h.as_deref())
                {
                    pb.op = Some(op);
                    pb.build_diag_h = cur_diag_h;
                    pb.last_build_iter = iters;
                    pb.cached_gamma = None;
                } else {
                    pb.op = None;
                }
            }

            if pb.op.is_some() {
                let had_history = !pb.pairs.is_empty();
                let mut accepted = None;
                for attempt in 0..=usize::from(had_history) {
                    let ok = if attempt == 0 {
                        pb.compute_direction(&scratch.g_free, &state.inv_mass, &mut scratch.dq_f64)
                    } else {
                        pb.clear_history();
                        pb.compute_pure_precond_descent(
                            &scratch.g_free,
                            &state.inv_mass,
                            &mut scratch.dq_f64,
                        )
                    };
                    if ok {
                        for (dst, &src) in scratch.dq_f32.iter_mut().zip(&scratch.dq_f64) {
                            *dst = src as f32;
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
                if let Some((bt, trunc_frac, trial)) = accepted {
                    if trunc_frac > 0.85 {
                        pb.clear_history();
                    } else {
                        let mut s_k: Vec<f64> = (0..d)
                            .map(|i| {
                                if state.inv_mass[i] > 0.0 {
                                    scratch.q_trial[i] - q[i]
                                } else {
                                    0.0
                                }
                            })
                            .collect();
                        let mut y_k: Vec<f64> = (0..d)
                            .map(|i| {
                                if state.inv_mass[i] > 0.0 {
                                    trial.residual_grad[i] - scratch.g_free[i]
                                } else {
                                    0.0
                                }
                            })
                            .collect();
                        if trunc_frac > 0.0
                            && let Some(filter) = self.geometric_filter.as_deref()
                        {
                            filter.project_tangent(&scratch.q_trial, &mut s_k);
                            filter.project_tangent(&scratch.q_trial, &mut y_k);
                            for i in 0..d {
                                if state.inv_mass[i] <= 0.0 {
                                    s_k[i] = 0.0;
                                    y_k[i] = 0.0;
                                }
                            }
                        }
                        pb.push_secant(s_k, y_k);
                    }
                    pb.last_backtracked = bt < 0.99;
                    q.copy_from_slice(&scratch.q_trial);
                    eval = trial;
                    step_accepted = true;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{DeflationBasis, GraphTopologyOwned, GraphTopologyRef};

    struct Pure0006DeflationAccel;

    impl PhysicsAccelerator for Pure0006DeflationAccel {
        fn descriptor(&self) -> SolverDescriptor {
            SolverDescriptor {
                id: "test.geode.0006".to_owned(),
                name: "Pure0006".to_owned(),
                kind: SolverBackendKind::EmbeddedAccelerator,
                deterministic: true,
                version: "0006".to_owned(),
            }
        }

        fn build_deflation_basis(
            &self,
            op: &DimensionlessOperatorSpec,
            v_null: &[Vec<f64>],
        ) -> Option<SimSolveResult<DeflationBasis>> {
            let col: Vec<f64> = (0..op.n).map(|i| 1.0 + 0.1 * (i as f64)).collect();
            Some(DeflationBasis::from_raw_columns(
                op,
                &[col],
                v_null,
                1,
                2.0 / 3.0,
            ))
        }
    }

    struct ChainEnergy {
        topo: GraphTopologyOwned,
        k: f64,
        mass_inv_dt2: f64,
        q_tilde: Vec<f64>,
    }

    impl VariationalEnergy for ChainEnergy {
        fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
            let n = q.len() / 3;
            let mut e = 0.0;
            let mut g = vec![0.0; q.len()];
            for i in 0..q.len() {
                let d = q[i] - self.q_tilde[i];
                e += 0.5 * self.mass_inv_dt2 * d * d;
                g[i] += self.mass_inv_dt2 * d;
            }
            for u in 0..(n - 1) {
                for a in 0..3 {
                    let diff = q[3 * (u + 1) + a] - q[3 * u + a];
                    e += 0.5 * self.k * diff * diff;
                    g[3 * u + a] -= self.k * diff;
                    g[3 * (u + 1) + a] += self.k * diff;
                }
            }
            g[..3].fill(0.0);
            EnergyEvaluation {
                energy: e,
                residual_grad: g,
            }
        }

        fn graph_topology(&self) -> Option<GraphTopologyRef<'_>> {
            Some(self.topo.as_ref())
        }
    }

    #[test]
    fn pure_0006_bnn_deflation_drives_variational_solver_without_legacy_sheaf() {
        let n = 6usize;
        let mut row_ptr = vec![0u32];
        let mut col_idx = Vec::new();
        let mut rest_len = Vec::new();
        let mut stiff = Vec::new();
        for u in 0..n {
            if u > 0 {
                col_idx.push((u - 1) as u32);
                rest_len.push(1.0);
                stiff.push(120.0);
            }
            if u + 1 < n {
                col_idx.push((u + 1) as u32);
                rest_len.push(1.0);
                stiff.push(120.0);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        let topo = GraphTopologyOwned {
            row_ptr,
            col_idx,
            edge_rest_len: rest_len,
            edge_stiffness: stiff,
            edge_kind: Vec::new(),
            transverse_stiffness_ratio: 1.0,
        };
        let mut q = vec![0.0; 3 * n];
        let mut q_tilde = vec![0.0; 3 * n];
        let mut inv_mass = vec![1.0; 3 * n];
        inv_mass[..3].fill(0.0);
        for u in 1..n {
            q[3 * u] = u as f64;
            q_tilde[3 * u] = u as f64 + 0.25;
            q_tilde[3 * u + 1] = -0.4;
        }
        let energy = ChainEnergy {
            topo,
            k: 120.0,
            mass_inv_dt2: 100.0,
            q_tilde: q_tilde.clone(),
        };
        let state = VariationalState {
            q,
            q_tilde,
            inv_mass,
            dt: 0.1,
        };
        let driver = PreconditionedVariationalDriver::with_default_fallback(
            Arc::new(Pure0006DeflationAccel),
            None,
        );
        let cfg = OptimizeConfig {
            max_iters: 40,
            grad_tol: 1e-5,
            require_monotone_descent: true,
        };
        let out = driver
            .minimize(&state, &energy, &cfg, &SolveContext::default())
            .expect("minimize");
        assert!(out.converged, "grad_norm={}", out.grad_norm);
        assert!(
            !out.fallback_used,
            "pure 0006 BNN deflation must run without falling back to raw L-BFGS"
        );
        let (builds, _, _) = driver.deflation_cache_stats();
        assert!(builds >= 1);
    }
}
