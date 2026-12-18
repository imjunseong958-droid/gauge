//! Variational physics optimization oracle contract (GEODE-compatible).
//!
//! Implicit variational integrators advance a mechanical state by minimizing the incremental
//! potential
//! $$E(q) = \frac{1}{2 h^2} \|M^{1/2}(q - \tilde{q})\|_2^2 + U_{\text{int}}(q) + U_{\text{contact}}(q)$$
//! until the force residual vanishes ($\nabla E(q^*) = 0$).
//!
//! Learned variational operators (e.g. GEODE — gauge-equivariant SPD equilibrium solvers)
//! accelerate stiff nonlinear equilibria by proposing low-energy updates $q^{(k+1)}$ directly from
//! the state and residual gradient, while [`MonotoneGuardedOptimizer`] enforces the strict
//! Lyapunov invariant $E(q_{\text{out}}) \le E(q_0)$ and pinned-DOF invariance with automatic
//! deterministic fallback whenever a learned step fails to descend, mutates pinned DOFs, or
//! produces non-finite values.

use crate::{OracleBackendKind, OracleContext, OracleDescriptor, OracleError, OracleResult};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Generalized mechanical state for one variational time step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VariationalState {
    /// Current generalized coordinates $q \in \mathbb{R}^D$.
    pub q: Vec<f64>,
    /// Inertial prediction $\tilde{q} = q_n + h v_n + h^2 M^{-1} f_{\text{ext}}$.
    pub q_tilde: Vec<f64>,
    /// Per-DOF inverse mass ($0.0$ marks a pinned / static DOF).
    pub inv_mass: Vec<f64>,
    /// Substep size $h > 0$ in seconds.
    pub dt: f64,
}

/// Scalar incremental potential $E(q)$ and its gradient residual $g = \nabla E(q)$.
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyEvaluation {
    pub energy: f64,
    pub residual_grad: Vec<f64>,
}

impl EnergyEvaluation {
    #[inline]
    pub fn grad_norm(&self) -> f64 {
        self.residual_grad
            .iter()
            .map(|&g| g * g)
            .sum::<f64>()
            .sqrt()
    }

    /// $\ell_2$ norm of the gradient projected onto free DOFs (`inv_mass[i] > 0.0`).
    #[inline]
    pub fn free_grad_norm(&self, inv_mass: &[f64]) -> f64 {
        inv_mass
            .iter()
            .zip(&self.residual_grad)
            .filter(|(w, _)| **w > 0.0)
            .map(|(_, &g)| g * g)
            .sum::<f64>()
            .sqrt()
    }
}

/// Exact analytical potential energy and gradient residual supplied by the physics engine.
pub trait VariationalEnergy: Send + Sync {
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation;

    /// Matrix-free Hessian-vector product $H(q)\,v = \nabla^2_{qq} E(q)\,v$.
    ///
    /// Defaults to a scale-normalized central finite difference of [`Self::evaluate`]; concrete
    /// energies may override with an exact analytical HVP for quadratic convergence and exact
    /// implicit adjoint solves.
    fn hessian_vec(&self, q: &[f64], v: &[f64]) -> Vec<f64> {
        let d = q.len();
        if v.len() != d || d == 0 {
            return vec![0.0; d];
        }
        let v_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(v_norm > 1e-15 && v_norm.is_finite()) {
            return vec![0.0; d];
        }
        let eps = 1e-6 * (1.0 + q.iter().map(|x| x * x).sum::<f64>().sqrt()) / v_norm;
        let mut q_plus = vec![0.0; d];
        let mut q_minus = vec![0.0; d];
        for i in 0..d {
            q_plus[i] = q[i] + eps * v[i];
            q_minus[i] = q[i] - eps * v[i];
        }
        let g_plus = self.evaluate(&q_plus).residual_grad;
        let g_minus = self.evaluate(&q_minus).residual_grad;
        let inv_2eps = 0.5 / eps;
        (0..d)
            .map(|i| {
                let gp = g_plus.get(i).copied().unwrap_or(0.0);
                let gm = g_minus.get(i).copied().unwrap_or(0.0);
                (gp - gm) * inv_2eps
            })
            .collect()
    }

    /// Maximum feasible step fraction $\alpha_{\max} \in (0, 1]$ along displacement `dq` from `q`
    /// that remains strictly inside the collision-free domain (Continuous Collision Detection guard
    /// for IPC barriers).
    ///
    /// Returns `1.0` for unconstrained potentials.
    fn max_feasible_step(&self, _q: &[f64], _dq: &[f64]) -> f64 {
        1.0
    }

    /// Optional sparse CSR constraint/mesh graph topology handed to embedded graph optimizers
    /// (such as [`crate::CapsuleGeodeSlot`]) inside [`crate::GuardedVariationalDriver`].
    fn graph_topology(&self) -> Option<crate::embedded::GraphTopologyRef<'_>> {
        None
    }

    /// Optional per-DOF diagonal Hessian entries $\operatorname{diag}(\nabla^2_{qq} E(q))$
    /// handed to metric-aware solvers (such as [`crate::CapsuleGeodeSlot`]).
    fn diagonal_hessian(&self, _q: &[f64]) -> Option<Vec<f64>> {
        None
    }

    /// Optional per-node physical stalk type (`GEODE_FIBER_*`, length `q.len() / 3`) handed to
    /// multiphysics sheaf solvers (such as [`crate::CapsuleGeodeSlot`]).
    fn fiber_kinds(&self) -> Option<&[u8]> {
        None
    }
}

/// Stopping and safety controls for [`PhysicsOptimizer::minimize`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizeConfig {
    pub max_iters: usize,
    /// Target $\ell_2$ norm of $\nabla E(q^*)$ over free DOFs.
    pub grad_tol: f64,
    /// When true, the returned state MUST satisfy $E(q_{\text{out}}) \le E(q_0)$.
    pub require_monotone_descent: bool,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            max_iters: 32,
            grad_tol: 1e-6,
            require_monotone_descent: true,
        }
    }
}

/// Result of one variational equilibrium solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizeOutcome {
    pub q: Vec<f64>,
    pub initial_energy: f64,
    pub final_energy: f64,
    pub grad_norm: f64,
    pub iterations: usize,
    pub converged: bool,
    pub fallback_used: bool,
    pub source: OracleDescriptor,
}

/// Pluggable solver that finds $\arg\min_q E(q)$ where $\nabla E(q^*) = 0$.
///
/// Implemented by deterministic analytical solvers (e.g. [`BacktrackingGradientOptimizer`] or
/// XPBD/Newton solvers in `kerf-sim`) and by learned variational operators (such as GEODE).
pub trait PhysicsOptimizer: Send + Sync {
    fn descriptor(&self) -> OracleDescriptor;

    fn minimize(
        &self,
        state: &VariationalState,
        energy: &dyn VariationalEnergy,
        cfg: &OptimizeConfig,
        ctx: &OracleContext,
    ) -> OracleResult<OptimizeOutcome>;
}

fn validate_problem_inputs(state: &VariationalState, cfg: &OptimizeConfig) -> OracleResult<()> {
    let d = state.q.len();
    if state.q_tilde.len() != d || state.inv_mass.len() != d {
        return Err(OracleError::InvalidInput(
            "variational state vector lengths mismatch".to_owned(),
        ));
    }
    if !(state.dt.is_finite() && state.dt > 0.0) {
        return Err(OracleError::InvalidInput(
            "variational state dt must be finite and positive".to_owned(),
        ));
    }
    if !(cfg.grad_tol.is_finite() && cfg.grad_tol >= 0.0) {
        return Err(OracleError::InvalidInput(
            "optimize grad_tol must be finite and non-negative".to_owned(),
        ));
    }
    if !state.q.iter().all(|v| v.is_finite())
        || !state.q_tilde.iter().all(|v| v.is_finite())
        || !state.inv_mass.iter().all(|v| v.is_finite() && *v >= 0.0)
    {
        return Err(OracleError::InvalidInput(
            "variational state vectors must be finite (and inv_mass non-negative)".to_owned(),
        ));
    }
    Ok(())
}

/// Deterministic zero-model variational minimizer using mass-preconditioned Barzilai-Borwein
/// step sizing with Armijo backtracking safeguard. Guaranteed monotone energy decrease
/// ($E(q_{k+1}) \le E(q_k)$) on every smooth bounded-below potential, with pinned DOFs
/// (`inv_mass[i] == 0.0`) held bitwise invariant.
#[derive(Clone, Copy, Debug)]
pub struct BacktrackingGradientOptimizer {
    pub initial_step: f64,
    pub armijo_c1: f64,
    pub shrink: f64,
    pub max_line_search: usize,
}

impl Default for BacktrackingGradientOptimizer {
    fn default() -> Self {
        Self {
            initial_step: 1.0,
            armijo_c1: 1e-4,
            shrink: 0.5,
            max_line_search: 24,
        }
    }
}

impl PhysicsOptimizer for BacktrackingGradientOptimizer {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: "kerf.zero_model.armijo_variational".to_owned(),
            name: "Armijo Backtracking Variational Optimizer".to_owned(),
            kind: OracleBackendKind::ZeroModel,
            deterministic: true,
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
        validate_problem_inputs(state, cfg)?;
        if !(self.initial_step.is_finite() && self.initial_step > 0.0)
            || !(self.armijo_c1.is_finite() && self.armijo_c1 >= 0.0 && self.armijo_c1 < 1.0)
            || !(self.shrink.is_finite() && self.shrink > 0.0 && self.shrink < 1.0)
        {
            return Err(OracleError::InvalidInput(
                "invalid BacktrackingGradientOptimizer hyperparameters".to_owned(),
            ));
        }

        let d = state.q.len();
        let mut q = state.q.clone();
        let mut eval = energy.evaluate(&q);
        if !eval.energy.is_finite() || eval.residual_grad.len() != d {
            return Err(OracleError::InvalidInput(
                "non-finite initial energy or mismatched gradient dimension".to_owned(),
            ));
        }
        let initial_energy = eval.energy;
        let mut q_trial = vec![0.0; d];
        let mut prev_q = vec![0.0; d];
        let mut prev_g = vec![0.0; d];
        // Inertial curvature of E is M / h^2, so h^2 is the natural initial step in the M-metric.
        let mut step_hint = (state.dt * state.dt).min(self.initial_step).max(1e-12);
        let mut iters = 0;

        while iters < cfg.max_iters {
            if ctx.is_cancelled() {
                return Err(OracleError::Cancelled);
            }
            // Project gradient onto free DOFs (`inv_mass > 0`).
            let mut free_grad_sq = 0.0;
            let mut directional_deriv = 0.0;
            for i in 0..d {
                let w = state.inv_mass[i];
                if w > 0.0 {
                    let g = eval.residual_grad[i];
                    if !g.is_finite() {
                        return Err(OracleError::ConvergenceFailed(
                            "non-finite gradient on free DOF".to_owned(),
                        ));
                    }
                    free_grad_sq += g * g;
                    directional_deriv -= w * g * g;
                }
            }
            let free_grad_norm = free_grad_sq.sqrt();
            if free_grad_norm <= cfg.grad_tol {
                return Ok(OptimizeOutcome {
                    q,
                    initial_energy,
                    final_energy: eval.energy,
                    grad_norm: free_grad_norm,
                    iterations: iters,
                    converged: true,
                    fallback_used: false,
                    source: self.descriptor(),
                });
            }

            let mut step_dir = vec![0.0; d];
            for i in 0..d {
                let w = state.inv_mass[i];
                if w > 0.0 {
                    step_dir[i] = -step_hint * w * eval.residual_grad[i];
                }
            }
            let ccd_frac = energy.max_feasible_step(&q, &step_dir);
            let mut alpha = if ccd_frac.is_finite() && ccd_frac > 0.0 {
                step_hint * ccd_frac.min(1.0)
            } else {
                step_hint
            };
            let mut accepted = false;
            for _ in 0..self.max_line_search {
                if ctx.is_cancelled() {
                    return Err(OracleError::Cancelled);
                }
                for i in 0..d {
                    let w = state.inv_mass[i];
                    q_trial[i] = if w > 0.0 {
                        q[i] - alpha * w * eval.residual_grad[i]
                    } else {
                        q[i]
                    };
                }
                let trial = energy.evaluate(&q_trial);
                if trial.energy.is_finite()
                    && trial.residual_grad.len() == d
                    && trial.energy <= eval.energy + self.armijo_c1 * alpha * directional_deriv
                {
                    prev_q.copy_from_slice(&q);
                    prev_g.copy_from_slice(&eval.residual_grad);
                    q.copy_from_slice(&q_trial);
                    eval = trial;
                    // Barzilai-Borwein (BB1) step estimate in the M-metric:
                    // alpha_BB = <s, s>_M / <s, y>.
                    let mut ss_m = 0.0;
                    let mut sy = 0.0;
                    for i in 0..d {
                        let w = state.inv_mass[i];
                        if w > 0.0 {
                            let s_i = q[i] - prev_q[i];
                            let y_i = eval.residual_grad[i] - prev_g[i];
                            ss_m += (s_i * s_i) / w;
                            sy += s_i * y_i;
                        }
                    }
                    step_hint = if sy > 1e-18 && ss_m.is_finite() {
                        (ss_m / sy).clamp(1e-12, 1e6)
                    } else {
                        (alpha * 1.5).clamp(1e-12, 1e6)
                    };
                    accepted = true;
                    break;
                }
                alpha *= self.shrink;
            }
            if !accepted {
                break;
            }
            iters += 1;
        }

        let free_grad_norm = eval.free_grad_norm(&state.inv_mass);
        Ok(OptimizeOutcome {
            q,
            initial_energy,
            final_energy: eval.energy,
            grad_norm: free_grad_norm,
            iterations: iters,
            converged: free_grad_norm <= cfg.grad_tol,
            fallback_used: false,
            source: self.descriptor(),
        })
    }
}

/// Deterministic Quasi-Newton Limited-Memory BFGS (Nocedal 1980) variational minimizer with
/// Continuous Collision Detection (`max_feasible_step`) and Armijo monotone backtracking.
///
/// Exploits $O(m D)$ two-loop inverse-Hessian approximation over the last `history` secant pairs
/// $(s_k, y_k)$ for superlinear convergence on stiff coupled elastic/IPC potentials while:
/// - Holding pinned DOFs (`inv_mass[i] == 0.0`) bitwise invariant,
/// - Enforcing strict collision-free feasibility via [`VariationalEnergy::max_feasible_step`],
/// - Enforcing monotone Lyapunov descent $E(q_{k+1}) \le E(q_k)$ at every iteration, and
/// - Resetting curvature history automatically if a direction is not strictly descending.
#[derive(Clone, Copy, Debug)]
pub struct LbfgsPhysicsOptimizer {
    /// Number of curvature pairs `(s_k, y_k)` retained (`m >= 1`, default `8`).
    pub history: usize,
    pub armijo_c1: f64,
    pub shrink: f64,
    pub max_line_search: usize,
}

impl Default for LbfgsPhysicsOptimizer {
    fn default() -> Self {
        Self {
            history: 8,
            armijo_c1: 1e-4,
            shrink: 0.5,
            max_line_search: 28,
        }
    }
}

impl PhysicsOptimizer for LbfgsPhysicsOptimizer {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: "kerf.zero_model.lbfgs_variational".to_owned(),
            name: "L-BFGS CCD-Guarded Variational Optimizer".to_owned(),
            kind: OracleBackendKind::ZeroModel,
            deterministic: true,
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
        validate_problem_inputs(state, cfg)?;
        if self.history == 0
            || !(self.armijo_c1.is_finite() && self.armijo_c1 >= 0.0 && self.armijo_c1 < 1.0)
            || !(self.shrink.is_finite() && self.shrink > 0.0 && self.shrink < 1.0)
        {
            return Err(OracleError::InvalidInput(
                "invalid LbfgsPhysicsOptimizer hyperparameters".to_owned(),
            ));
        }

        let d = state.q.len();
        let mut q = state.q.clone();
        let mut eval = energy.evaluate(&q);
        if !eval.energy.is_finite() || eval.residual_grad.len() != d {
            return Err(OracleError::InvalidInput(
                "non-finite initial energy or mismatched gradient dimension".to_owned(),
            ));
        }
        let initial_energy = eval.energy;

        let m = self.history.clamp(1, 32);
        let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut rho_hist: Vec<f64> = Vec::with_capacity(m);
        let mut alpha_buf = vec![0.0; m];

        let mut g_free = vec![0.0; d];
        let mut dir = vec![0.0; d];
        let mut q_trial = vec![0.0; d];
        let mut prev_q = vec![0.0; d];
        let mut prev_g = vec![0.0; d];
        let mut iters = 0usize;

        while iters < cfg.max_iters {
            if ctx.is_cancelled() {
                return Err(OracleError::Cancelled);
            }
            let mut free_grad_sq = 0.0;
            for i in 0..d {
                if state.inv_mass[i] > 0.0 {
                    let g = eval.residual_grad[i];
                    if !g.is_finite() {
                        return Err(OracleError::ConvergenceFailed(
                            "non-finite gradient on free DOF".to_owned(),
                        ));
                    }
                    g_free[i] = g;
                    free_grad_sq += g * g;
                } else {
                    g_free[i] = 0.0;
                }
            }
            let free_grad_norm = free_grad_sq.sqrt();
            if free_grad_norm <= cfg.grad_tol {
                return Ok(OptimizeOutcome {
                    q,
                    initial_energy,
                    final_energy: eval.energy,
                    grad_norm: free_grad_norm,
                    iterations: iters,
                    converged: true,
                    fallback_used: false,
                    source: self.descriptor(),
                });
            }

            // Two-Loop Recursion for H_k * g_free.
            dir.copy_from_slice(&g_free);
            let hist_len = s_hist.len();
            for j in (0..hist_len).rev() {
                let s_j = &s_hist[j];
                let y_j = &y_hist[j];
                let mut dot_sd = 0.0;
                for i in 0..d {
                    dot_sd += s_j[i] * dir[i];
                }
                let a = rho_hist[j] * dot_sd;
                alpha_buf[j] = a;
                for i in 0..d {
                    dir[i] -= a * y_j[i];
                }
            }

            // Initial Hessian approximation H_k^0 = gamma * diag(inv_mass).
            let gamma = if let (Some(s_last), Some(y_last)) = (s_hist.last(), y_hist.last()) {
                let mut sy = 0.0;
                let mut yy_m = 0.0;
                for i in 0..d {
                    let w = state.inv_mass[i];
                    if w > 0.0 {
                        sy += s_last[i] * y_last[i];
                        yy_m += w * y_last[i] * y_last[i];
                    }
                }
                if sy > 1e-24 && yy_m > 1e-24 {
                    (sy / yy_m).clamp(1e-10, 1e6)
                } else {
                    (state.dt * state.dt).clamp(1e-10, 1.0)
                }
            } else {
                (state.dt * state.dt).clamp(1e-10, 1.0)
            };

            for i in 0..d {
                let w = state.inv_mass[i];
                dir[i] = if w > 0.0 { gamma * w * dir[i] } else { 0.0 };
            }

            for j in 0..hist_len {
                let s_j = &s_hist[j];
                let y_j = &y_hist[j];
                let mut dot_yd = 0.0;
                for i in 0..d {
                    dot_yd += y_j[i] * dir[i];
                }
                let beta = rho_hist[j] * dot_yd;
                let coeff = alpha_buf[j] - beta;
                for i in 0..d {
                    dir[i] += s_j[i] * coeff;
                }
            }

            // Negate to obtain descent direction p_k = -H_k * g_free.
            let mut directional_deriv = 0.0;
            for i in 0..d {
                if state.inv_mass[i] > 0.0 {
                    dir[i] = -dir[i];
                    directional_deriv += g_free[i] * dir[i];
                } else {
                    dir[i] = 0.0;
                }
            }

            // Curvature safeguard: if direction is not descending, reset L-BFGS history and fall back
            // to mass-preconditioned steepest descent.
            if !(directional_deriv.is_finite() && directional_deriv < 0.0) {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                directional_deriv = 0.0;
                let scale = (state.dt * state.dt).clamp(1e-10, 1.0);
                for i in 0..d {
                    let w = state.inv_mass[i];
                    if w > 0.0 {
                        dir[i] = -scale * w * g_free[i];
                        directional_deriv += g_free[i] * dir[i];
                    } else {
                        dir[i] = 0.0;
                    }
                }
            }

            // Continuous Collision Detection feasibility cap before Armijo line search.
            let ccd_frac = energy.max_feasible_step(&q, &dir);
            if !(ccd_frac.is_finite() && ccd_frac > 0.0) {
                break;
            }
            let mut alpha = ccd_frac.min(1.0);

            let mut accepted = false;
            for _ in 0..self.max_line_search {
                if ctx.is_cancelled() {
                    return Err(OracleError::Cancelled);
                }
                for i in 0..d {
                    q_trial[i] = if state.inv_mass[i] > 0.0 {
                        q[i] + alpha * dir[i]
                    } else {
                        q[i]
                    };
                }
                let trial = energy.evaluate(&q_trial);
                if trial.energy.is_finite()
                    && trial.residual_grad.len() == d
                    && trial.energy <= eval.energy + self.armijo_c1 * alpha * directional_deriv
                {
                    prev_q.copy_from_slice(&q);
                    prev_g.copy_from_slice(&g_free);
                    q.copy_from_slice(&q_trial);
                    eval = trial;

                    let mut s_k = vec![0.0; d];
                    let mut y_k = vec![0.0; d];
                    let mut sy = 0.0;
                    let mut ss = 0.0;
                    let mut yy = 0.0;
                    for i in 0..d {
                        if state.inv_mass[i] > 0.0 {
                            let si = q[i] - prev_q[i];
                            let yi = eval.residual_grad[i] - prev_g[i];
                            s_k[i] = si;
                            y_k[i] = yi;
                            sy += si * yi;
                            ss += si * si;
                            yy += yi * yi;
                        }
                    }
                    if sy.is_finite() && sy > 1e-12 * (ss * yy).sqrt().max(1e-24) {
                        if s_hist.len() == m {
                            s_hist.remove(0);
                            y_hist.remove(0);
                            rho_hist.remove(0);
                        }
                        s_hist.push(s_k);
                        y_hist.push(y_k);
                        rho_hist.push(1.0 / sy);
                    }
                    accepted = true;
                    break;
                }
                alpha *= self.shrink;
            }
            if !accepted {
                // One last retry with fresh steepest descent if L-BFGS history stalled line search.
                if !s_hist.is_empty() {
                    s_hist.clear();
                    y_hist.clear();
                    rho_hist.clear();
                    continue;
                }
                break;
            }
            iters += 1;
        }

        let free_grad_norm = eval.free_grad_norm(&state.inv_mass);
        Ok(OptimizeOutcome {
            q,
            initial_energy,
            final_energy: eval.energy,
            grad_norm: free_grad_norm,
            iterations: iters,
            converged: free_grad_norm <= cfg.grad_tol,
            fallback_used: false,
            source: self.descriptor(),
        })
    }
}

/// Wraps a fast learned [`PhysicsOptimizer`] (such as GEODE)
/// with a deterministic analytical fallback and verifies:
/// 1. Cooperative cancellation is propagated immediately (never swallowed by fallback).
/// 2. All coordinates are finite and have the exact expected dimension.
/// 3. Pinned DOFs (`inv_mass[i] <= 0.0`) remain bitwise unchanged (`out.q[i] == state.q[i]`).
/// 4. Continuous Collision Detection feasibility (`max_feasible_step >= 1.0 - 1e-9`) prevents a
///    neural step from tunneling through an IPC contact barrier.
/// 5. Strict Lyapunov energy descent $E(q_{\text{out}}) \le E(q_0)$ holds against the
///    authoritative analytical [`VariationalEnergy`] evaluator.
pub struct MonotoneGuardedOptimizer {
    primary: Arc<dyn PhysicsOptimizer>,
    fallback: Arc<dyn PhysicsOptimizer>,
}

impl MonotoneGuardedOptimizer {
    pub fn new(primary: Arc<dyn PhysicsOptimizer>, fallback: Arc<dyn PhysicsOptimizer>) -> Self {
        Self { primary, fallback }
    }
}

impl PhysicsOptimizer for MonotoneGuardedOptimizer {
    fn descriptor(&self) -> OracleDescriptor {
        let p = self.primary.descriptor();
        let f = self.fallback.descriptor();
        OracleDescriptor {
            id: format!("kerf.guarded:{}+{}", p.id, f.id),
            name: format!("Guarded({}) -> {}", p.name, f.name),
            kind: OracleBackendKind::Composite,
            deterministic: p.deterministic && f.deterministic,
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
        validate_problem_inputs(state, cfg)?;
        let initial_eval = energy.evaluate(&state.q);
        if !initial_eval.energy.is_finite() || initial_eval.residual_grad.len() != state.q.len() {
            return Err(OracleError::InvalidInput(
                "non-finite initial energy or mismatched gradient dimension".to_owned(),
            ));
        }
        let e0 = initial_eval.energy;

        match self.primary.minimize(state, energy, cfg, ctx) {
            Err(OracleError::Cancelled) => return Err(OracleError::Cancelled),
            Ok(mut out) => {
                if ctx.is_cancelled() {
                    return Err(OracleError::Cancelled);
                }
                let finite_q = out.q.len() == state.q.len() && out.q.iter().all(|v| v.is_finite());
                let pinned_preserved = finite_q
                    && state
                        .inv_mass
                        .iter()
                        .enumerate()
                        .all(|(i, &w)| w > 0.0 || out.q[i].to_bits() == state.q[i].to_bits());
                let ccd_safe = if pinned_preserved {
                    let dq: Vec<f64> = out
                        .q
                        .iter()
                        .zip(&state.q)
                        .map(|(&q1, &q0)| q1 - q0)
                        .collect();
                    let frac = energy.max_feasible_step(&state.q, &dq);
                    frac.is_finite() && frac >= 1.0 - 1e-9
                } else {
                    false
                };
                if ccd_safe {
                    // Re-evaluate against the authoritative analytical energy so a neural proposer
                    // can never misreport its energy, gradient norm, or convergence.
                    let verified = energy.evaluate(&out.q);
                    let grad_ok = verified.residual_grad.len() == state.q.len();
                    let descent_ok = !cfg.require_monotone_descent || verified.energy <= e0;
                    if verified.energy.is_finite() && grad_ok && descent_ok {
                        let free_grad_norm = verified.free_grad_norm(&state.inv_mass);
                        if free_grad_norm.is_finite() {
                            out.initial_energy = e0;
                            out.final_energy = verified.energy;
                            out.grad_norm = free_grad_norm;
                            out.converged = free_grad_norm <= cfg.grad_tol;
                            out.fallback_used = false;
                            return Ok(out);
                        }
                    }
                }
            }
            Err(_) => {}
        }

        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        // Fallback to exact deterministic variational solver.
        let mut fb = self.fallback.minimize(state, energy, cfg, ctx)?;
        fb.fallback_used = true;
        Ok(fb)
    }
}

/// Configuration for [`solve_implicit_adjoint`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdjointConfig {
    pub max_cg_iters: usize,
    pub cg_tol: f64,
    /// Optional nonnegative Tikhonov regularization $\lambda \ge 0$ added to $\nabla^2_{qq} E$.
    pub tikhonov_damping: f64,
}

impl Default for AdjointConfig {
    fn default() -> Self {
        Self {
            max_cg_iters: 128,
            cg_tol: 1e-9,
            tikhonov_damping: 0.0,
        }
    }
}

/// Result of an Implicit Function Theorem (IFT) solver-agnostic adjoint solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdjointSolution {
    /// Adjoint vector $w$ solving $(\nabla^2_{qq} E(q^*) + \lambda I)\,w = \nabla_q L(q^*)$ on
    /// free DOFs (`0.0` on pinned DOFs).
    pub adjoint_w: Vec<f64>,
    /// Total parameter gradient $\frac{dL}{d\theta_k} = - w^\top \frac{\partial}{\partial \theta_k} \nabla_q E(q^*, \theta)$.
    pub param_grad: Vec<f64>,
    pub cg_iters: usize,
    pub residual_norm: f64,
    pub converged: bool,
}

/// Symmetric positive-definite (SPD) physical operator $z = P r$ usable as a Krylov preconditioner
/// inside [`solve_implicit_adjoint_preconditioned`] (e.g. GEODE Head-1 [`crate::GeodeLinearOperator`]).
pub trait SpdOperator: Send + Sync {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> OracleResult<()>;
}

/// Solver-agnostic Implicit Function Theorem (IFT) adjoint sensitivity for any equilibrium
/// $q^* = \arg\min_q E(q, \theta)$ found by any [`PhysicsOptimizer`].
pub fn solve_implicit_adjoint(
    inv_mass: &[f64],
    energy: &dyn VariationalEnergy,
    q_star: &[f64],
    dloss_dq: &[f64],
    dgrad_dtheta: &[Vec<f64>],
    cfg: &AdjointConfig,
) -> OracleResult<AdjointSolution> {
    let run = solve_implicit_adjoint_preconditioned;
    run(inv_mass, energy, q_star, dloss_dq, dgrad_dtheta, cfg, None)
}

/// Preconditioned Conjugate Gradient (PCG) IFT adjoint solver solving
/// $(\nabla^2_{qq} E(q^*) + \lambda I)\,w = \nabla_q L(q^*)$ on free DOFs with an optional
/// [`SpdOperator`] preconditioner (automatically falling back to unpreconditioned CG if $r^\top z \le 0$).
pub fn solve_implicit_adjoint_preconditioned(
    inv_mass: &[f64],
    energy: &dyn VariationalEnergy,
    q_star: &[f64],
    dloss_dq: &[f64],
    dgrad_dtheta: &[Vec<f64>],
    cfg: &AdjointConfig,
    preconditioner: Option<&dyn SpdOperator>,
) -> OracleResult<AdjointSolution> {
    let d = q_star.len();
    let bad_dims =
        inv_mass.len() != d || dloss_dq.len() != d || dgrad_dtheta.iter().any(|c| c.len() != d);
    if bad_dims {
        return Err(OracleError::InvalidInput(
            "solve_implicit_adjoint dimension mismatch".into(),
        ));
    }
    if !(cfg.cg_tol.is_finite()
        && cfg.cg_tol >= 0.0
        && cfg.tikhonov_damping.is_finite()
        && cfg.tikhonov_damping >= 0.0)
    {
        return Err(OracleError::InvalidInput(
            "invalid AdjointConfig parameters".into(),
        ));
    }
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(&x, &y)| x * y).sum() };
    let r0: Vec<f64> = (0..d)
        .map(|i| if inv_mass[i] > 0.0 { dloss_dq[i] } else { 0.0 })
        .collect();
    let b_norm = dot(&r0, &r0).sqrt();
    if b_norm <= 1e-15 {
        return Ok(AdjointSolution {
            adjoint_w: vec![0.0; d],
            param_grad: vec![0.0; dgrad_dtheta.len()],
            cg_iters: 0,
            residual_norm: 0.0,
            converged: true,
        });
    }
    let apply_p = |r: &[f64], z: &mut [f64]| -> f64 {
        if let Some(op) = preconditioner
            && op.apply_spd(r, z).is_ok()
        {
            for (zi, &w) in z.iter_mut().zip(inv_mass) {
                if w <= 0.0 {
                    *zi = 0.0;
                }
            }
            let rz = dot(r, z);
            if rz > 1e-24 && rz.is_finite() && z.iter().all(|v| v.is_finite()) {
                return rz;
            }
        }
        z.copy_from_slice(r);
        dot(r, r)
    };

    let (mut w, mut r, mut z) = (vec![0.0; d], r0, vec![0.0; d]);
    let mut rz = apply_p(&r, &mut z);
    let mut p = z.clone();
    let mut rr = dot(&r, &r);
    let target = cfg.cg_tol * b_norm;
    let mut iters = 0usize;

    while iters < cfg.max_cg_iters && rr.sqrt() > target {
        let mut ap = energy.hessian_vec(q_star, &p);
        for i in 0..d {
            ap[i] = if inv_mass[i] > 0.0 {
                ap.get(i).copied().unwrap_or(0.0) + cfg.tikhonov_damping * p[i]
            } else {
                0.0
            };
        }
        let pap = dot(&p, &ap);
        if !(pap > 1e-24 && pap.is_finite()) {
            break;
        }
        let alpha = rz / pap;
        for i in 0..d {
            w[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        rr = dot(&r, &r);
        iters += 1;
        if rr.sqrt() <= target {
            break;
        }
        let rz_new = apply_p(&r, &mut z);
        let beta = rz_new / rz;
        for i in 0..d {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }

    let param_grad = dgrad_dtheta.iter().map(|col| -dot(&w, col)).collect();
    let res_norm = rr.sqrt();
    Ok(AdjointSolution {
        adjoint_w: w,
        param_grad,
        cg_iters: iters,
        residual_norm: res_norm,
        converged: res_norm <= target.max(1e-12),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ill-conditioned coupled anisotropic quadratic + quartic barrier potential:
    /// $E(q) = \frac{1}{2} (q - q^*)^\top A (q - q^*)$ with condition number $\kappa = 200$
    /// plus a hard wall at $q_0 > 0.0$ enforced via `max_feasible_step`.
    struct StiffCoupledEnergy {
        target: Vec<f64>,
        wall_x0: Option<f64>,
    }

    impl VariationalEnergy for StiffCoupledEnergy {
        fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
            let mut e = 0.0;
            let mut g = vec![0.0; q.len()];
            // Anisotropic diagonal + tridiagonal coupling (condition number ~ 200).
            for i in 0..q.len() {
                let stiff = if i % 2 == 0 { 1.0 } else { 150.0 };
                let d = q[i] - self.target[i];
                e += 0.5 * stiff * d * d;
                g[i] += stiff * d;
                if i + 1 < q.len() {
                    let diff = (q[i] - self.target[i]) - (q[i + 1] - self.target[i + 1]);
                    let k = 25.0;
                    e += 0.5 * k * diff * diff;
                    g[i] += k * diff;
                    g[i + 1] -= k * diff;
                }
            }
            EnergyEvaluation {
                energy: e,
                residual_grad: g,
            }
        }

        fn max_feasible_step(&self, q: &[f64], dq: &[f64]) -> f64 {
            if let Some(wall) = self.wall_x0
                && !q.is_empty()
                && dq[0] < 0.0
                && q[0] + dq[0] <= wall
            {
                let gap = (q[0] - wall).max(0.0);
                return (0.8 * gap / (-dq[0])).clamp(0.0, 1.0);
            }
            1.0
        }
    }

    #[test]
    fn lbfgs_outperforms_gradient_descent_and_respects_pins_and_ccd() {
        let energy = StiffCoupledEnergy {
            target: vec![1.5, -0.8, 0.9, -1.2, 0.7, -0.5],
            wall_x0: None,
        };
        let state = VariationalState {
            q: vec![-2.0, 2.0, -1.5, 1.5, -1.0, 1.0],
            q_tilde: vec![0.0; 6],
            // Pin index 5 (`inv_mass == 0.0`) to verify bitwise invariance.
            inv_mass: vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            dt: 0.1,
        };
        let cfg = OptimizeConfig {
            max_iters: 200,
            grad_tol: 1e-8,
            require_monotone_descent: true,
        };
        let ctx = OracleContext::default();

        let lbfgs_out = LbfgsPhysicsOptimizer::default()
            .minimize(&state, &energy, &cfg, &ctx)
            .expect("lbfgs minimize");
        let gd_out = BacktrackingGradientOptimizer::default()
            .minimize(&state, &energy, &cfg, &ctx)
            .expect("gd minimize");

        assert!(lbfgs_out.converged, "L-BFGS must converge: {lbfgs_out:?}");
        assert!(
            lbfgs_out.final_energy <= lbfgs_out.initial_energy,
            "monotone energy decrease violated"
        );
        assert_eq!(
            lbfgs_out.q[5].to_bits(),
            state.q[5].to_bits(),
            "pinned DOF must stay bitwise invariant"
        );
        assert!(
            lbfgs_out.iterations < gd_out.iterations,
            "L-BFGS ({} iters) should beat first-order GD ({} iters) on stiff coupled potential",
            lbfgs_out.iterations,
            gd_out.iterations
        );

        // Verify CCD feasibility guard keeps q[0] strictly > wall even when target is behind wall.
        let ccd_energy = StiffCoupledEnergy {
            target: vec![-5.0, 0.0],
            wall_x0: Some(0.0),
        };
        let ccd_state = VariationalState {
            q: vec![0.5, 1.0],
            q_tilde: vec![0.0, 0.0],
            inv_mass: vec![1.0, 1.0],
            dt: 0.5,
        };
        let ccd_out = LbfgsPhysicsOptimizer::default()
            .minimize(
                &ccd_state,
                &ccd_energy,
                &OptimizeConfig {
                    max_iters: 12,
                    grad_tol: 1e-6,
                    require_monotone_descent: true,
                },
                &ctx,
            )
            .expect("ccd minimize");
        assert!(
            ccd_out.q[0] > 0.0,
            "CCD guard must prevent tunneling past wall at 0.0, got q[0]={}",
            ccd_out.q[0]
        );
    }
}
