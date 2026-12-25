//! Deterministic `ZeroModel` Limited-Memory BFGS variational optimizer and Implicit Function
//! Theorem (IFT) preconditioned adjoint solver.

use super::{
    validate_variational_inputs, OptimizeConfig, OptimizeOutcome, PhysicsOptimizer, SimSolveError,
    SimSolveResult, SolveContext, SolverBackendKind, SolverDescriptor, SpdOperator,
    VariationalEnergy, VariationalState,
};
use serde::{Deserialize, Serialize};

/// Deterministic Quasi-Newton Limited-Memory BFGS (Nocedal 1980) variational minimizer with
/// Continuous Collision Detection (`max_feasible_step`) and Armijo monotone backtracking.
#[derive(Clone, Copy, Debug)]
pub struct LbfgsPhysicsOptimizer {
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
    fn descriptor(&self) -> SolverDescriptor {
        SolverDescriptor {
            id: "gauge.zero_model.lbfgs_variational".to_owned(),
            name: "L-BFGS CCD-Guarded Variational Optimizer".to_owned(),
            kind: SolverBackendKind::ZeroModel,
            deterministic: true,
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
        if self.history == 0
            || !(self.armijo_c1.is_finite() && self.armijo_c1 >= 0.0 && self.armijo_c1 < 1.0)
            || !(self.shrink.is_finite() && self.shrink > 0.0 && self.shrink < 1.0)
        {
            return Err(SimSolveError::InvalidInput(
                "invalid LbfgsPhysicsOptimizer hyperparameters".to_owned(),
            ));
        }

        let d = state.q.len();
        let mut q = state.q.clone();
        let mut eval = energy.evaluate(&q);
        if !eval.energy.is_finite() || eval.residual_grad.len() != d {
            return Err(SimSolveError::InvalidInput(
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
                return Err(SimSolveError::Cancelled);
            }
            let mut free_grad_sq = 0.0;
            for i in 0..d {
                if state.inv_mass[i] > 0.0 {
                    let g = eval.residual_grad[i];
                    if !g.is_finite() {
                        return Err(SimSolveError::ConvergenceFailed(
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

            let mut directional_deriv = 0.0;
            for i in 0..d {
                if state.inv_mass[i] > 0.0 {
                    dir[i] = -dir[i];
                    directional_deriv += g_free[i] * dir[i];
                } else {
                    dir[i] = 0.0;
                }
            }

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

            let ccd_frac = energy.max_feasible_step(&q, &dir);
            if !(ccd_frac.is_finite() && ccd_frac > 0.0) {
                break;
            }
            let mut alpha = ccd_frac.min(1.0);

            let mut accepted = false;
            for _ in 0..self.max_line_search {
                if ctx.is_cancelled() {
                    return Err(SimSolveError::Cancelled);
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

/// Configuration for [`solve_implicit_adjoint`] and [`solve_implicit_adjoint_preconditioned`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdjointConfig {
    pub max_cg_iters: usize,
    pub cg_tol: f64,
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
    pub adjoint_w: Vec<f64>,
    pub param_grad: Vec<f64>,
    pub cg_iters: usize,
    pub residual_norm: f64,
    pub converged: bool,
}

/// Solver-agnostic Implicit Function Theorem (IFT) adjoint sensitivity for any equilibrium $q^*$.
pub fn solve_implicit_adjoint(
    inv_mass: &[f64],
    energy: &dyn VariationalEnergy,
    q_star: &[f64],
    dloss_dq: &[f64],
    dgrad_dtheta: &[Vec<f64>],
    cfg: &AdjointConfig,
) -> SimSolveResult<AdjointSolution> {
    solve_implicit_adjoint_preconditioned(
        inv_mass,
        energy,
        q_star,
        dloss_dq,
        dgrad_dtheta,
        cfg,
        None,
    )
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
) -> SimSolveResult<AdjointSolution> {
    let d = q_star.len();
    let bad_dims =
        inv_mass.len() != d || dloss_dq.len() != d || dgrad_dtheta.iter().any(|c| c.len() != d);
    if bad_dims {
        return Err(SimSolveError::InvalidInput(
            "solve_implicit_adjoint dimension mismatch".into(),
        ));
    }
    if !(cfg.cg_tol.is_finite()
        && cfg.cg_tol >= 0.0
        && cfg.tikhonov_damping.is_finite()
        && cfg.tikhonov_damping >= 0.0)
    {
        return Err(SimSolveError::InvalidInput(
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
    use crate::accel::EnergyEvaluation;

    struct StiffCoupledEnergy {
        target: Vec<f64>,
        wall_x0: Option<f64>,
    }

    impl VariationalEnergy for StiffCoupledEnergy {
        fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
            let mut e = 0.0;
            let mut g = vec![0.0; q.len()];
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
    fn lbfgs_respects_pins_and_ccd_wall() {
        let energy = StiffCoupledEnergy {
            target: vec![1.5, -0.8, 0.9, -1.2, 0.7, -0.5],
            wall_x0: None,
        };
        let state = VariationalState {
            q: vec![-2.0, 2.0, -1.5, 1.5, -1.0, 1.0],
            q_tilde: vec![0.0; 6],
            inv_mass: vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            dt: 0.1,
        };
        let cfg = OptimizeConfig {
            max_iters: 200,
            grad_tol: 1e-8,
            require_monotone_descent: true,
        };
        let ctx = SolveContext::default();
        let out = LbfgsPhysicsOptimizer::default()
            .minimize(&state, &energy, &cfg, &ctx)
            .expect("lbfgs minimize");
        assert!(out.converged);
        assert!(out.final_energy <= out.initial_energy);
        assert_eq!(out.q[5].to_bits(), state.q[5].to_bits());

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
        assert!(ccd_out.q[0] > 0.0);
    }
}
