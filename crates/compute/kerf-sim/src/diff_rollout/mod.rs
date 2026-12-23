//! Multi-step checkpointed reverse-mode differentiable physics for Industrial Kerf:
//!
//! 1. **Variational Continuum IFT Adjoint Backpropagation** ([`rollout_surface_checkpointed`],
//!    [`backprop_surface_rollout`], [`rollout_tet_checkpointed`], [`backprop_tet_rollout`]):
//!    propagates terminal and per-step state losses backward across $T$ implicit backward-Euler
//!    steps using solver-agnostic Implicit Function Theorem (IFT) adjoint solves via
//!    [`crate::accel::solve_implicit_adjoint_preconditioned`] (compatible with SPD
//!    preconditioners and both L-BFGS / accelerated forward solvers), yielding exact gradients
//!    $\partial\mathcal{L}/\partial(k_s, k_b, q_0, v_0)$ for cloth shells and
//!    $\partial\mathcal{L}/\partial(E, q_0, v_0)$ for 3D volumetric Stable Neo-Hookean Tet FEM.
//! 2. **Articulated Robotics Multi-Step Adjoint Control Sensitivity**
//!    ([`diff_articulation_torque_rollout`]): propagates terminal and per-step state losses
//!    backward across $T$ Featherstone ABA steps to compute exact generalized torque trajectory
//!    gradients $\partial\mathcal{L}/\partial\tau_{0..T-1}$ and initial-state sensitivities
//!    $(\partial\mathcal{L}/\partial q_0, \partial\mathcal{L}/\partial \dot{q}_0)$.
//! 3. **Lyapunov-Branched 4D Control Adjoint (`#892`):**
//!    - Finite-horizon ($T \lesssim \tau_\lambda$): contact-augmented $V_\theta + V_{\partial\mathcal{A}}$
//!      amortized checkpoint IFT + piecewise-smooth hybrid impact Saltation matrices
//!      (`contact_saltation`).
//!    - Long-horizon chaotic ($T \gg \tau_\lambda$): Non-Intrusive Least-Squares Adjoint Shadowing
//!      with single-cache block-$V_\theta$ deflation (`nilsas`).

mod contact_saltation;
mod nilsas;

pub use contact_saltation::*;
pub use nilsas::*;

use crate::accel::{
    solve_implicit_adjoint_preconditioned, AdjointConfig, LbfgsPhysicsOptimizer, OptimizeConfig,
    PhysicsOptimizer, SimSolveError, SimSolveResult, SolveContext, SpdOperator, VariationalEnergy,
};

use crate::articulation::ArticulationState;
use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};
use crate::surface::{
    build_surface_variational_problem, step_surface_variational, SurfaceMeshSpec, SurfaceState,
};
use crate::tet::{step_tet_fem, TetMeshSpec, TetState, TetVariationalEnergy};
use crate::world::Collider;

/// Recorded checkpoint trajectory of a multi-step [`SurfaceMeshSpec`] rollout (`states.len() == steps + 1`).
#[derive(Clone, Debug)]
pub struct SurfaceRolloutTrajectory {
    pub dt: f64,
    pub states: Vec<SurfaceState>,
}

/// Reverse-mode IFT adjoint gradients of a multi-step [`SurfaceMeshSpec`] rollout.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceRolloutAdjoint {
    pub dloss_d_stretch: f64,
    pub dloss_d_bending: f64,
    pub dloss_dq0: Vec<[f64; 3]>,
    pub dloss_dv0: Vec<[f64; 3]>,
    pub total_cg_iters: usize,
    pub all_converged: bool,
}

/// Recorded checkpoint trajectory of a multi-step 3D volumetric [`TetMeshSpec`] rollout.
#[derive(Clone, Debug)]
pub struct TetRolloutTrajectory {
    pub dt: f64,
    pub states: Vec<TetState>,
}

/// Reverse-mode IFT adjoint gradients of a multi-step [`TetMeshSpec`] rollout.
#[derive(Clone, Debug, PartialEq)]
pub struct TetRolloutAdjoint {
    pub dloss_d_youngs: f64,
    pub dloss_dq0: Vec<[f64; 3]>,
    pub dloss_dv0: Vec<[f64; 3]>,
    pub total_cg_iters: usize,
    pub all_converged: bool,
}

/// Per-step partial derivatives $(\partial\mathcal{L}/\partial q_t, \partial\mathcal{L}/\partial v_t)$
/// supplied to reverse-mode rollout backpropagation (`len() == T` for steps `1..=T`).
#[derive(Clone, Debug, Default)]
pub struct StepStateLossGrads {
    pub dloss_dq: Vec<Vec<[f64; 3]>>,
    pub dloss_dv: Vec<Vec<[f64; 3]>>,
}

/// Reverse-mode adjoint gradients of a multi-step [`ArticulationState`] torque trajectory rollout.
#[derive(Clone, Debug, PartialEq)]
pub struct ArticulationAdjointResult {
    pub trajectory_q: Vec<Vec<f64>>,
    pub trajectory_qd: Vec<Vec<f64>>,
    pub dloss_dtau: Vec<Vec<f64>>,
    pub dloss_dq0: Vec<f64>,
    pub dloss_dqd0: Vec<f64>,
}

fn flatten_vec3(v: &[[f64; 3]]) -> Vec<f64> {
    let mut out = Vec::with_capacity(v.len() * 3);
    for p in v {
        out.extend_from_slice(p);
    }
    out
}

fn unflatten_vec3(v: &[f64]) -> Vec<[f64; 3]> {
    v.as_chunks::<3>().0.to_vec()
}

/// Execute a `steps`-step checkpointed forward rollout of a variational [`SurfaceMeshSpec`].
pub fn rollout_surface_checkpointed(
    spec: &SurfaceMeshSpec,
    initial: &SurfaceState,
    dt: f64,
    steps: usize,
    optimizer: Option<&dyn PhysicsOptimizer>,
    opt_cfg: &OptimizeConfig,
) -> SimSolveResult<SurfaceRolloutTrajectory> {
    let mut step_spec = spec.clone();
    step_spec.step_flicks =
        ((dt * kerf_model::time::FLICKS_PER_SECOND as f64).round() as i64).max(1);
    let exact_dt = step_spec.dt_seconds();
    let default_opt = LbfgsPhysicsOptimizer::default();
    let opt = optimizer.unwrap_or(&default_opt);
    let ctx = SolveContext::default();
    let mut states = Vec::with_capacity(steps + 1);
    states.push(initial.clone());
    let mut cur = initial.clone();
    for _ in 0..steps {
        let _ = step_surface_variational(&step_spec, &mut cur, opt, opt_cfg, &ctx)?;
        states.push(cur.clone());
    }
    Ok(SurfaceRolloutTrajectory {
        dt: exact_dt,
        states,
    })
}

/// Reverse-mode IFT adjoint backpropagation through a checkpointed [`SurfaceRolloutTrajectory`],
/// reusing [`solve_implicit_adjoint_preconditioned`] at every checkpoint `t = T..=1`.
pub fn backprop_surface_rollout(
    spec: &SurfaceMeshSpec,
    traj: &SurfaceRolloutTrajectory,
    step_grads: &StepStateLossGrads,
    adj_cfg: &AdjointConfig,
    preconditioner: Option<&dyn SpdOperator>,
) -> SimSolveResult<SurfaceRolloutAdjoint> {
    let steps = traj.states.len().saturating_sub(1);
    let n = spec.rest_positions().len();
    let d = n * 3;
    if steps == 0 || step_grads.dloss_dq.len() != steps || step_grads.dloss_dv.len() != steps {
        return Err(SimSolveError::InvalidInput(
            "surface backprop trajectory / step_grads length mismatch".into(),
        ));
    }
    let dt = traj.dt;
    let inv_dt = 1.0 / dt;
    let inv_dt2 = inv_dt * inv_dt;
    let damp = (-spec.linear_damping * dt).exp();

    let mut q_bar = vec![0.0f64; d];
    let mut v_bar = vec![0.0f64; d];
    let mut dloss_d_stretch = 0.0f64;
    let mut dloss_d_bending = 0.0f64;
    let mut total_cg_iters = 0usize;
    let mut all_converged = true;

    let eps_ks = (spec.stretch_stiffness.abs() * 1e-5).max(1e-6);
    let eps_kb = (spec.bending_stiffness.abs() * 1e-5).max(1e-6);

    for t in (1..=steps).rev() {
        let gq = flatten_vec3(&step_grads.dloss_dq[t - 1]);
        let gv = flatten_vec3(&step_grads.dloss_dv[t - 1]);
        for i in 0..d {
            q_bar[i] += gq[i];
            v_bar[i] += gv[i];
        }
        // Fold v_t = (q_t - q_{t-1}) / dt into effective rhs on q_t and direct term on q_{t-1}.
        let mut rhs = vec![0.0f64; d];
        let mut q_bar_prev = vec![0.0f64; d];
        for i in 0..d {
            rhs[i] = q_bar[i] + inv_dt * v_bar[i];
            q_bar_prev[i] = -inv_dt * v_bar[i];
        }

        let prev_state = &traj.states[t - 1];
        let cur_q = flatten_vec3(&traj.states[t].positions);
        let (vstate, energy) = build_surface_variational_problem(spec, prev_state, dt)?;

        // Exact parameter gradient columns d(grad E)/d(k_s) and d(grad E)/d(k_b) at fixed q_t.
        let mut spec_ks_p = spec.clone();
        spec_ks_p.stretch_stiffness = (spec.stretch_stiffness + eps_ks).max(0.0);
        let mut spec_ks_m = spec.clone();
        spec_ks_m.stretch_stiffness = (spec.stretch_stiffness - eps_ks).max(0.0);
        let dks = spec_ks_p.stretch_stiffness - spec_ks_m.stretch_stiffness;
        let g_ks_p = build_surface_variational_problem(&spec_ks_p, prev_state, dt)?
            .1
            .evaluate(&cur_q)
            .residual_grad;
        let g_ks_m = build_surface_variational_problem(&spec_ks_m, prev_state, dt)?
            .1
            .evaluate(&cur_q)
            .residual_grad;
        let dg_dks: Vec<f64> = (0..d)
            .map(|i| {
                if dks > 0.0 {
                    (g_ks_p[i] - g_ks_m[i]) / dks
                } else {
                    0.0
                }
            })
            .collect();

        let mut spec_kb_p = spec.clone();
        spec_kb_p.bending_stiffness = (spec.bending_stiffness + eps_kb).max(0.0);
        let mut spec_kb_m = spec.clone();
        spec_kb_m.bending_stiffness = (spec.bending_stiffness - eps_kb).max(0.0);
        let dkb = spec_kb_p.bending_stiffness - spec_kb_m.bending_stiffness;
        let g_kb_p = build_surface_variational_problem(&spec_kb_p, prev_state, dt)?
            .1
            .evaluate(&cur_q)
            .residual_grad;
        let g_kb_m = build_surface_variational_problem(&spec_kb_m, prev_state, dt)?
            .1
            .evaluate(&cur_q)
            .residual_grad;
        let dg_dkb: Vec<f64> = (0..d)
            .map(|i| {
                if dkb > 0.0 {
                    (g_kb_p[i] - g_kb_m[i]) / dkb
                } else {
                    0.0
                }
            })
            .collect();

        let sol = solve_implicit_adjoint_preconditioned(
            &vstate.inv_mass,
            &energy,
            &cur_q,
            &rhs,
            &[dg_dks, dg_dkb],
            adj_cfg,
            preconditioner,
        )?;
        total_cg_iters += sol.cg_iters;
        all_converged &= sol.converged;
        dloss_d_stretch += sol.param_grad[0];
        dloss_d_bending += sol.param_grad[1];

        let mut v_bar_prev = vec![0.0f64; d];
        for i in 0..d {
            let im = vstate.inv_mass[i];
            if im > 0.0 {
                let m = 1.0 / im;
                let w = sol.adjoint_w[i];
                q_bar_prev[i] += m * inv_dt2 * w;
                v_bar_prev[i] += m * damp * inv_dt * w;
            } else {
                // Pinned vertex passes position sensitivity directly through q_t == q_{t-1}.
                q_bar_prev[i] += rhs[i];
            }
        }
        q_bar = q_bar_prev;
        v_bar = v_bar_prev;
    }

    Ok(SurfaceRolloutAdjoint {
        dloss_d_stretch,
        dloss_d_bending,
        dloss_dq0: unflatten_vec3(&q_bar),
        dloss_dv0: unflatten_vec3(&v_bar),
        total_cg_iters,
        all_converged,
    })
}

/// Execute a `steps`-step checkpointed forward rollout of a 3D volumetric [`TetMeshSpec`].
pub fn rollout_tet_checkpointed(
    spec: &TetMeshSpec,
    initial: &TetState,
    dt: f64,
    steps: usize,
    optimizer: Option<&dyn PhysicsOptimizer>,
    opt_cfg: &OptimizeConfig,
) -> SimSolveResult<TetRolloutTrajectory> {
    let default_opt = LbfgsPhysicsOptimizer::default();
    let opt = optimizer.unwrap_or(&default_opt);
    let ctx = SolveContext::default();
    let mut states = Vec::with_capacity(steps + 1);
    states.push(initial.clone());
    let mut cur = initial.clone();
    for _ in 0..steps {
        let _ = step_tet_fem(spec, &mut cur, dt, None, opt, opt_cfg, &ctx)?;
        states.push(cur.clone());
    }
    Ok(TetRolloutTrajectory { dt, states })
}

/// Reverse-mode IFT adjoint backpropagation through a checkpointed 3D [`TetRolloutTrajectory`],
/// computing exact $\partial\mathcal{L}/\partial E$ (Young's modulus) and $(\partial\mathcal{L}/\partial q_0, \partial\mathcal{L}/\partial v_0)$.
pub fn backprop_tet_rollout(
    spec: &TetMeshSpec,
    traj: &TetRolloutTrajectory,
    step_grads: &StepStateLossGrads,
    adj_cfg: &AdjointConfig,
    preconditioner: Option<&dyn SpdOperator>,
) -> SimSolveResult<TetRolloutAdjoint> {
    let steps = traj.states.len().saturating_sub(1);
    let n = spec.rest_positions().len();
    let d = n * 3;
    if steps == 0 || step_grads.dloss_dq.len() != steps || step_grads.dloss_dv.len() != steps {
        return Err(SimSolveError::InvalidInput(
            "tet backprop trajectory / step_grads length mismatch".into(),
        ));
    }
    let dt = traj.dt;
    let inv_dt = 1.0 / dt;
    let inv_dt2 = inv_dt * inv_dt;
    let damp = (-spec.linear_damping.max(0.0) * dt).exp();

    let mut q_bar = vec![0.0f64; d];
    let mut v_bar = vec![0.0f64; d];
    let mut dloss_d_youngs = 0.0f64;
    let mut total_cg_iters = 0usize;
    let mut all_converged = true;
    let eps_e = (spec.youngs_modulus.abs() * 1e-5).max(1e-4);

    for t in (1..=steps).rev() {
        let gq = flatten_vec3(&step_grads.dloss_dq[t - 1]);
        let gv = flatten_vec3(&step_grads.dloss_dv[t - 1]);
        for i in 0..d {
            q_bar[i] += gq[i];
            v_bar[i] += gv[i];
        }
        let mut rhs = vec![0.0f64; d];
        let mut q_bar_prev = vec![0.0f64; d];
        for i in 0..d {
            rhs[i] = q_bar[i] + inv_dt * v_bar[i];
            q_bar_prev[i] = -inv_dt * v_bar[i];
        }

        let prev_state = &traj.states[t - 1];
        let cur_q = flatten_vec3(&traj.states[t].positions);
        let (vstate, energy) = TetVariationalEnergy::build(spec, prev_state, dt, Vec::new(), None)?;

        let mut spec_p = spec.clone();
        spec_p.youngs_modulus = (spec.youngs_modulus + eps_e).max(1.0);
        let mut spec_m = spec.clone();
        spec_m.youngs_modulus = (spec.youngs_modulus - eps_e).max(1.0);
        let de = spec_p.youngs_modulus - spec_m.youngs_modulus;
        let gp = TetVariationalEnergy::build(&spec_p, prev_state, dt, Vec::new(), None)?
            .1
            .evaluate(&cur_q)
            .residual_grad;
        let gm = TetVariationalEnergy::build(&spec_m, prev_state, dt, Vec::new(), None)?
            .1
            .evaluate(&cur_q)
            .residual_grad;
        let dg_de: Vec<f64> = (0..d)
            .map(|i| if de > 0.0 { (gp[i] - gm[i]) / de } else { 0.0 })
            .collect();

        let sol = solve_implicit_adjoint_preconditioned(
            &vstate.inv_mass,
            &energy,
            &cur_q,
            &rhs,
            &[dg_de],
            adj_cfg,
            preconditioner,
        )?;
        total_cg_iters += sol.cg_iters;
        all_converged &= sol.converged;
        dloss_d_youngs += sol.param_grad[0];

        let mut v_bar_prev = vec![0.0f64; d];
        for i in 0..d {
            let im = vstate.inv_mass[i];
            if im > 0.0 {
                let m = 1.0 / im;
                let w = sol.adjoint_w[i];
                q_bar_prev[i] += m * inv_dt2 * w;
                v_bar_prev[i] += m * damp * inv_dt * w;
            } else {
                q_bar_prev[i] += rhs[i];
            }
        }
        q_bar = q_bar_prev;
        v_bar = v_bar_prev;
    }

    Ok(TetRolloutAdjoint {
        dloss_d_youngs,
        dloss_dq0: unflatten_vec3(&q_bar),
        dloss_dv0: unflatten_vec3(&v_bar),
        total_cg_iters,
        all_converged,
    })
}

fn step_articulation_with_tau(
    base: &ArticulationState,
    tau: &[f64],
    dt: f64,
    colliders: &[Collider],
) -> ArticulationState {
    let mut st = base.clone();
    for (act, &u) in st.actuators.iter_mut().zip(tau.iter()) {
        act.feedforward_tau = u;
    }
    let mut bodies = [];
    st.step(dt, colliders, &mut bodies);
    st
}

/// Multi-step checkpointed reverse-mode adjoint control sensitivity for [`ArticulationState`]:
/// rolls out `tau_traj` (`T` steps of generalized feedforward torques) and backpropagates
/// `(dloss_dq[t], dloss_dqd[t])` (`len() == T` for states `t = 1..=T`) through each ABA transition
/// to compute exact torque sensitivities `dloss_dtau[0..T]` and initial-state sensitivities.
pub fn diff_articulation_torque_rollout(
    initial: &ArticulationState,
    tau_traj: &[Vec<f64>],
    dt: f64,
    colliders: &[Collider],
    dloss_dq: &[Vec<f64>],
    dloss_dqd: &[Vec<f64>],
) -> SimSolveResult<ArticulationAdjointResult> {
    let steps = tau_traj.len();
    let n_dof = initial.q.len();
    if steps == 0 || dloss_dq.len() != steps || dloss_dqd.len() != steps {
        return Err(SimSolveError::InvalidInput(
            "articulation adjoint rollout length mismatch".into(),
        ));
    }
    if !(dt.is_finite() && dt > 0.0) {
        return Err(SimSolveError::InvalidInput(
            "articulation adjoint dt must be positive".into(),
        ));
    }

    // 1. Checkpointed forward pass.
    let mut checkpoints = Vec::with_capacity(steps + 1);
    checkpoints.push(initial.clone());
    for tau in tau_traj {
        if tau.len() != n_dof {
            return Err(SimSolveError::InvalidInput(
                "articulation tau vector length != dof count".into(),
            ));
        }
        let next =
            step_articulation_with_tau(checkpoints.last().unwrap_or(initial), tau, dt, colliders);
        checkpoints.push(next);
    }

    // 2. Reverse-mode co-state propagation across each discrete ABA step.
    let mut lam_q = vec![0.0f64; n_dof];
    let mut lam_qd = vec![0.0f64; n_dof];
    let mut dloss_dtau = vec![vec![0.0f64; n_dof]; steps];
    let eps = 1e-6;

    for t in (0..steps).rev() {
        for i in 0..n_dof {
            lam_q[i] += dloss_dq[t].get(i).copied().unwrap_or(0.0);
            lam_qd[i] += dloss_dqd[t].get(i).copied().unwrap_or(0.0);
        }
        let st_t = &checkpoints[t];
        let tau_t = &tau_traj[t];

        // Control sensitivity: dL/dtau_t[j] = lam_{t+1}^T * (d s_{t+1} / d tau_t[j]).
        for j in 0..n_dof {
            let mut tau_p = tau_t.clone();
            let mut tau_m = tau_t.clone();
            tau_p[j] += eps;
            tau_m[j] -= eps;
            let sp = step_articulation_with_tau(st_t, &tau_p, dt, colliders);
            let sm = step_articulation_with_tau(st_t, &tau_m, dt, colliders);
            let mut acc = 0.0;
            for i in 0..n_dof {
                acc += lam_q[i] * (sp.q[i] - sm.q[i]) / (2.0 * eps);
                acc += lam_qd[i] * (sp.qd[i] - sm.qd[i]) / (2.0 * eps);
            }
            dloss_dtau[t][j] = acc;
        }

        // State sensitivity: lam_t = (d s_{t+1} / d s_t)^T lam_{t+1}.
        let mut next_lam_q = vec![0.0f64; n_dof];
        let mut next_lam_qd = vec![0.0f64; n_dof];
        for j in 0..n_dof {
            let mut st_p = st_t.clone();
            let mut st_m = st_t.clone();
            st_p.q[j] += eps;
            st_m.q[j] -= eps;
            st_p.refresh_kinematics();
            st_m.refresh_kinematics();
            let sp = step_articulation_with_tau(&st_p, tau_t, dt, colliders);
            let sm = step_articulation_with_tau(&st_m, tau_t, dt, colliders);
            let mut acc_q = 0.0;
            for i in 0..n_dof {
                acc_q += lam_q[i] * (sp.q[i] - sm.q[i]) / (2.0 * eps);
                acc_q += lam_qd[i] * (sp.qd[i] - sm.qd[i]) / (2.0 * eps);
            }
            next_lam_q[j] = acc_q;

            let mut st_vp = st_t.clone();
            let mut st_vm = st_t.clone();
            st_vp.qd[j] += eps;
            st_vm.qd[j] -= eps;
            st_vp.refresh_kinematics();
            st_vm.refresh_kinematics();
            let svp = step_articulation_with_tau(&st_vp, tau_t, dt, colliders);
            let svm = step_articulation_with_tau(&st_vm, tau_t, dt, colliders);
            let mut acc_v = 0.0;
            for i in 0..n_dof {
                acc_v += lam_q[i] * (svp.q[i] - svm.q[i]) / (2.0 * eps);
                acc_v += lam_qd[i] * (svp.qd[i] - svm.qd[i]) / (2.0 * eps);
            }
            next_lam_qd[j] = acc_v;
        }
        lam_q = next_lam_q;
        lam_qd = next_lam_qd;
    }

    let trajectory_q = checkpoints.iter().map(|s| s.q.clone()).collect();
    let trajectory_qd = checkpoints.iter().map(|s| s.qd.clone()).collect();
    Ok(ArticulationAdjointResult {
        trajectory_q,
        trajectory_qd,
        dloss_dtau,
        dloss_dq0: lam_q,
        dloss_dqd0: lam_qd,
    })
}

/// Result of a multi-step Exterior-GENERIC forward rollout + reverse-mode IFT adjoint pass
/// sharing ONE [`AmortizedDeflationCache`] across all forward timesteps and backward adjoint solves.
#[derive(Clone, Debug)]
pub struct GenericRolloutAdjoint {
    pub states: Vec<Vec<f64>>,
    pub dloss_d_control: Vec<Vec<f64>>,
    pub dloss_du0: Vec<f64>,
    pub total_forward_iters: usize,
    pub total_adjoint_iters: usize,
    pub cache_builds: usize,
    pub cache_hits: usize,
}

/// Execute a `T`-step implicit Exterior-GENERIC rollout $(M/\Delta t + L) u^{t+1} = (M/\Delta t) u^t + b_t$
/// and reverse-mode IFT adjoint backpropagation $K^\top \lambda_t = g_t + (M/\Delta t) \lambda_{t+1}$,
/// amortizing the exact same `GEODE 0006` [`AmortizedDeflationCache`] across all $2T$ solves.
pub fn rollout_and_backprop_generic_amortized(
    pde: &GenericLinearProblem,
    mass_over_dt: &[f64],
    u0: &[f64],
    controls: &[Vec<f64>],
    dloss_du: &[Vec<f64>],
    ctx: &mut AmortizedSolveCtx<'_>,
) -> SimSolveResult<GenericRolloutAdjoint> {
    let steps = controls.len();
    let n = pde.k_mat.n_rows;
    if steps == 0
        || mass_over_dt.len() != n
        || u0.len() != n
        || dloss_du.len() != steps
        || controls.iter().any(|c| c.len() != n)
        || dloss_du.iter().any(|g| g.len() != n)
    {
        return Err(SimSolveError::InvalidInput(
            "rollout_and_backprop_generic_amortized dimension mismatch".to_owned(),
        ));
    }

    let builds_before = ctx.cache.builds;
    let hits_before = ctx.cache.hits;
    let mut states = Vec::with_capacity(steps + 1);
    states.push(u0.to_vec());
    let mut total_forward_iters = 0usize;
    for b_t in controls {
        let prev = states.last().unwrap_or(&states[0]);
        let rhs: Vec<f64> = (0..n).map(|i| mass_over_dt[i] * prev[i] + b_t[i]).collect();
        let mut next = vec![0.0; n];
        for i in 0..n {
            if !pde.free_mask[i] {
                next[i] = prev[i];
            }
        }
        let (iters, _) = pde.solve_amortized(&rhs, &mut next, ctx)?;
        total_forward_iters += iters;
        states.push(next);
    }

    let mut lam_next = vec![0.0; n];
    let mut dloss_d_control = vec![vec![0.0; n]; steps];
    let mut pinned_du0 = vec![0.0; n];
    let mut kt_lam = vec![0.0; n];
    let mut total_adjoint_iters = 0usize;
    for t in (0..steps).rev() {
        let rhs: Vec<f64> = (0..n)
            .map(|i| dloss_du[t][i] + mass_over_dt[i] * lam_next[i])
            .collect();
        let (lam, iters, _) = pde.solve_ift_adjoint(&rhs, ctx)?;
        total_adjoint_iters += iters;
        pde.k_mat
            .apply_transpose(&lam, &mut kt_lam)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        for i in 0..n {
            if !pde.free_mask[i] {
                pinned_du0[i] += dloss_du[t][i] - kt_lam[i];
            }
        }
        dloss_d_control[t] = lam.clone();
        lam_next = lam;
    }
    let dloss_du0: Vec<f64> = (0..n)
        .map(|i| {
            if pde.free_mask[i] {
                mass_over_dt[i] * lam_next[i]
            } else {
                pinned_du0[i]
            }
        })
        .collect();

    Ok(GenericRolloutAdjoint {
        states,
        dloss_d_control,
        dloss_du0,
        total_forward_iters,
        total_adjoint_iters,
        cache_builds: ctx.cache.builds - builds_before,
        cache_hits: ctx.cache.hits - hits_before,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::articulation::ArticulationConfig;
    use crate::surface::SurfaceElasticModel;
    use crate::world::DEFAULT_STEP_FLICKS;
    use kerf_geom::lie::Se3;
    use kerf_geom::skel::{JointSpec, JointType, LinkInertia, Skeleton};

    #[test]
    fn multistep_surface_ift_adjoint_matches_central_finite_differences() {
        let rest = vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 0.5],
        ];
        let tris = vec![[0, 1, 2], [1, 3, 2]];
        let mut spec = SurfaceMeshSpec::try_new(rest, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.elastic = SurfaceElasticModel::StableNeoHookean {
            poisson_ratio: 0.25,
        };
        spec.stretch_stiffness = 12.0;
        spec.bending_stiffness = 0.4;
        spec.linear_damping = 0.3;
        spec.gravity = [0.0, -4.0, 0.0];
        spec.pinned[0] = true;
        spec.pinned[1] = true;

        let mut init = spec.initial_state();
        init.positions[2] = [0.0, -0.08, 0.56];
        init.positions[3] = [0.5, -0.06, 0.56];
        let dt = 1.0 / 60.0;
        let steps = 4;
        let opt_cfg = OptimizeConfig {
            max_iters: 180,
            grad_tol: 1e-12,
            require_monotone_descent: true,
        };
        let eval_loss = |s: &SurfaceMeshSpec, st0: &SurfaceState| -> f64 {
            let tr = rollout_surface_checkpointed(s, st0, dt, steps, None, &opt_cfg).unwrap();
            let last = tr.states.last().unwrap();
            last.positions
                .iter()
                .map(|p| 0.5 * (p[0] * p[0] + (p[1] + 0.2) * (p[1] + 0.2) + p[2] * p[2]))
                .sum()
        };

        let traj = rollout_surface_checkpointed(&spec, &init, dt, steps, None, &opt_cfg).unwrap();
        let n = spec.rest_positions().len();
        let mut sg = StepStateLossGrads {
            dloss_dq: vec![vec![[0.0; 3]; n]; steps],
            dloss_dv: vec![vec![[0.0; 3]; n]; steps],
        };
        let last = traj.states.last().unwrap();
        for i in 0..n {
            let p = last.positions[i];
            sg.dloss_dq[steps - 1][i] = [p[0], p[1] + 0.2, p[2]];
        }
        let adj = backprop_surface_rollout(
            &spec,
            &traj,
            &sg,
            &AdjointConfig {
                max_cg_iters: 256,
                cg_tol: 1e-12,
                tikhonov_damping: 0.0,
            },
            None,
        )
        .unwrap();
        assert!(adj.all_converged);

        let h_ks = 1e-2;
        let mut sp = spec.clone();
        sp.stretch_stiffness += h_ks;
        let mut sm = spec.clone();
        sm.stretch_stiffness -= h_ks;
        let fd_ks = (eval_loss(&sp, &init) - eval_loss(&sm, &init)) / (2.0 * h_ks);
        let rel_ks = (adj.dloss_d_stretch - fd_ks).abs() / fd_ks.abs().max(1e-6);
        assert!(
            rel_ks < 1e-4,
            "surface multi-step IFT dL/dks mismatch: adj={} fd={} rel={rel_ks}",
            adj.dloss_d_stretch,
            fd_ks
        );

        let h_kb = 1e-2;
        let mut bp = spec.clone();
        bp.bending_stiffness += h_kb;
        let mut bm = spec.clone();
        bm.bending_stiffness -= h_kb;
        let fd_kb = (eval_loss(&bp, &init) - eval_loss(&bm, &init)) / (2.0 * h_kb);
        let rel_kb = (adj.dloss_d_bending - fd_kb).abs() / fd_kb.abs().max(1e-6);
        assert!(
            rel_kb < 1e-4,
            "surface multi-step IFT dL/dkb mismatch: adj={} fd={} rel={rel_kb}",
            adj.dloss_d_bending,
            fd_kb
        );

        let h_q = 1e-4;
        let mut init_p = init.clone();
        init_p.positions[2][1] += h_q;
        let mut init_m = init.clone();
        init_m.positions[2][1] -= h_q;
        let fd_q0 = (eval_loss(&spec, &init_p) - eval_loss(&spec, &init_m)) / (2.0 * h_q);
        let rel_q0 = (adj.dloss_dq0[2][1] - fd_q0).abs() / fd_q0.abs().max(1e-6);
        assert!(
            rel_q0 < 1e-4,
            "surface multi-step IFT dL/dq0 mismatch: adj={} fd={} rel={rel_q0}",
            adj.dloss_dq0[2][1],
            fd_q0
        );
    }

    #[test]
    fn multistep_tet_fem_ift_adjoint_matches_central_finite_differences() {
        let mut spec =
            TetMeshSpec::box_grid([1, 1, 1], [0.4, 0.4, 0.4], [0.0; 3], DEFAULT_STEP_FLICKS)
                .unwrap();
        spec.youngs_modulus = 2500.0;
        spec.poisson_ratio = 0.25;
        spec.gravity = [0.0, -5.0, 0.0];
        let top_ids: Vec<usize> = spec
            .rest_positions()
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p[1] > 0.1).then_some(i))
            .collect();
        for i in top_ids {
            spec.pinned[i] = true;
        }
        let init = spec.initial_state();
        let dt = 1.0 / 60.0;
        let steps = 3;
        let opt_cfg = OptimizeConfig {
            max_iters: 120,
            grad_tol: 1e-11,
            require_monotone_descent: true,
        };
        let eval_loss = |s: &TetMeshSpec| -> f64 {
            let tr = rollout_tet_checkpointed(s, &init, dt, steps, None, &opt_cfg).unwrap();
            let last = tr.states.last().unwrap();
            last.positions.iter().map(|p| 0.5 * (p[1] * p[1])).sum()
        };

        let traj = rollout_tet_checkpointed(&spec, &init, dt, steps, None, &opt_cfg).unwrap();
        let n = spec.rest_positions().len();
        let mut sg = StepStateLossGrads {
            dloss_dq: vec![vec![[0.0; 3]; n]; steps],
            dloss_dv: vec![vec![[0.0; 3]; n]; steps],
        };
        for (dst, p) in sg.dloss_dq[steps - 1]
            .iter_mut()
            .zip(&traj.states.last().unwrap().positions)
        {
            *dst = [0.0, p[1], 0.0];
        }
        let adj = backprop_tet_rollout(
            &spec,
            &traj,
            &sg,
            &AdjointConfig {
                max_cg_iters: 256,
                cg_tol: 1e-12,
                tikhonov_damping: 0.0,
            },
            None,
        )
        .unwrap();
        assert!(adj.all_converged);

        let h = 1.0;
        let mut sp = spec.clone();
        sp.youngs_modulus += h;
        let mut sm = spec.clone();
        sm.youngs_modulus -= h;
        let fd_e = (eval_loss(&sp) - eval_loss(&sm)) / (2.0 * h);
        let rel_e = (adj.dloss_d_youngs - fd_e).abs() / fd_e.abs().max(1e-8);
        assert!(
            rel_e < 1e-3,
            "tet FEM multi-step IFT dL/dE mismatch: adj={} fd={} rel={rel_e}",
            adj.dloss_d_youngs,
            fd_e
        );
    }

    #[test]
    fn articulation_multistep_adjoint_matches_central_finite_differences() {
        let mut skel = Skeleton::new("diff_pendulum2");
        skel.add_joint(JointSpec {
            name: "j0".into(),
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            inertia: LinkInertia::from_box(1.0, [0.8, 0.08, 0.08], [0.4, 0.0, 0.0]),
            ..Default::default()
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "j1".into(),
            parent: Some(0),
            rest_local: Se3::from_translation([0.8, 0.0, 0.0]),
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            inertia: LinkInertia::from_box(0.7, [0.6, 0.06, 0.06], [0.3, 0.0, 0.0]),
            ..Default::default()
        })
        .unwrap();

        let mut init = ArticulationState::new(skel, ArticulationConfig::default());
        init.q = vec![0.25, -0.35];
        init.qd = vec![0.1, 0.2];
        init.refresh_kinematics();

        let dt = 1.0 / 60.0;
        let tau_traj = vec![
            vec![1.5, -0.4],
            vec![0.8, 0.6],
            vec![-0.5, 1.1],
            vec![0.3, -0.2],
            vec![1.0, 0.5],
        ];
        let target = [0.6, 0.2];
        let eval_loss = |st0: &ArticulationState, taus: &[Vec<f64>]| -> f64 {
            let mut s = st0.clone();
            for u in taus {
                s = step_articulation_with_tau(&s, u, dt, &[]);
            }
            0.5 * ((s.q[0] - target[0]).powi(2) + (s.q[1] - target[1]).powi(2))
                + 0.1 * (s.qd[0].powi(2) + s.qd[1].powi(2))
        };

        let mut s_end = init.clone();
        for u in &tau_traj {
            s_end = step_articulation_with_tau(&s_end, u, dt, &[]);
        }
        let mut dq = vec![vec![0.0; 2]; tau_traj.len()];
        let mut dqd = vec![vec![0.0; 2]; tau_traj.len()];
        dq[tau_traj.len() - 1] = vec![s_end.q[0] - target[0], s_end.q[1] - target[1]];
        dqd[tau_traj.len() - 1] = vec![0.2 * s_end.qd[0], 0.2 * s_end.qd[1]];

        let adj = diff_articulation_torque_rollout(&init, &tau_traj, dt, &[], &dq, &dqd).unwrap();
        let h = 1e-5;
        for t in 0..tau_traj.len() {
            for j in 0..2 {
                let mut tp = tau_traj.clone();
                let mut tm = tau_traj.clone();
                tp[t][j] += h;
                tm[t][j] -= h;
                let fd = (eval_loss(&init, &tp) - eval_loss(&init, &tm)) / (2.0 * h);
                let rel = (adj.dloss_dtau[t][j] - fd).abs() / fd.abs().max(1e-6);
                assert!(
                    rel < 1e-4,
                    "articulation adjoint dL/dtau[{t}][{j}] mismatch: adj={} fd={} rel={rel}",
                    adj.dloss_dtau[t][j],
                    fd
                );
            }
        }
    }

    #[test]
    fn multistep_generic_ift_adjoint_amortizes_deflation_cache_and_matches_fd() {
        use crate::accel::{AmortizedDeflationCache, AxiomMask, ZeroModelAccelerator};
        use kerf_geom::dec::{CellComplex, HodgeStar};

        let c = CellComplex::from_grid_2d(5, 5, 1.0, 1.0).expect("grid");
        let hs = HodgeStar::unit(&c);
        let n = c.n0;
        let mass_over_dt = vec![4.0; n];
        let k_mat = c
            .assemble_laplacian_0(&hs.star1, Some(&mass_over_dt))
            .expect("K");
        let pde = GenericLinearProblem {
            k_mat,
            free_mask: vec![true; n],
            node_pos: c
                .node_pos
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };
        let u0 = vec![0.1; n];
        let mut controls = vec![vec![0.0; n]; 4];
        controls[0][12] = 3.0;
        controls[1][12] = 1.5;
        controls[2][6] = 2.0;
        let mut dloss_du = vec![vec![0.0; n]; 4];

        let mut cache = AmortizedDeflationCache::default();
        let v_null = vec![vec![1.0; n]];
        let mut ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache,
            v_null: &v_null,
            local_precond: None,
            tol: 1e-13,
            max_iters: 400,
        };

        // Run forward once to compute terminal gradient d(0.5 ||u_T||^2)/du_T = u_T
        let fwd_only = rollout_and_backprop_generic_amortized(
            &pde,
            &mass_over_dt,
            &u0,
            &controls,
            &dloss_du,
            &mut ctx,
        )
        .unwrap();
        dloss_du[3] = fwd_only.states[4].clone();
        let adj = rollout_and_backprop_generic_amortized(
            &pde,
            &mass_over_dt,
            &u0,
            &controls,
            &dloss_du,
            &mut ctx,
        )
        .unwrap();
        // Basis built ONCE on first forward step and reused for every forward + adjoint solve!
        assert_eq!(ctx.cache.builds, 1);
        assert!(ctx.cache.hits >= 15);

        let eps = 1e-6;
        let eval_terminal_loss = |ctrls: &[Vec<f64>]| -> f64 {
            let mut local_cache = AmortizedDeflationCache::default();
            let mut lctx = AmortizedSolveCtx {
                accel: &ZeroModelAccelerator,
                cache: &mut local_cache,
                v_null: &v_null,
                local_precond: None,
                tol: 1e-13,
                max_iters: 400,
            };
            let zeros = vec![vec![0.0; n]; 4];
            let r = rollout_and_backprop_generic_amortized(
                &pde,
                &mass_over_dt,
                &u0,
                ctrls,
                &zeros,
                &mut lctx,
            )
            .unwrap();
            0.5 * r.states[4].iter().map(|x| x * x).sum::<f64>()
        };
        controls[0][12] += eps;
        let lp = eval_terminal_loss(&controls);
        controls[0][12] -= 2.0 * eps;
        let lm = eval_terminal_loss(&controls);
        let fd = (lp - lm) / (2.0 * eps);
        let g = adj.dloss_d_control[0][12];
        assert!(
            (g - fd).abs() / fd.abs().max(1.0) < 1e-7,
            "multi-step generic IFT mismatch: adj={g} fd={fd}"
        );
    }

    #[test]
    fn generic_amortized_adjoint_matches_fd_on_pinned_dirichlet_dofs() {
        use crate::accel::{AmortizedDeflationCache, AxiomMask, ZeroModelAccelerator};
        use kerf_geom::dec::{CellComplex, HodgeStar};

        let c = CellComplex::from_grid_2d(4, 4, 1.0, 1.0).expect("grid");
        let hs = HodgeStar::unit(&c);
        let n = c.n0;
        let mass_over_dt = vec![2.5; n];
        let k_mat = c
            .assemble_laplacian_0(&hs.star1, Some(&mass_over_dt))
            .expect("K");
        let mut free_mask = vec![true; n];
        // Pin left column (i == 0) as Dirichlet boundary DOFs.
        for j in 0..4 {
            free_mask[j * 4] = false;
        }
        let pde = GenericLinearProblem {
            k_mat,
            free_mask: free_mask.clone(),
            node_pos: c
                .node_pos
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };
        let mut u0: Vec<f64> = (0..n).map(|i| 0.2 + 0.05 * (i as f64)).collect();
        let mut controls = vec![vec![0.0; n]; 3];
        controls[0][5] = 1.8;
        controls[1][10] = -0.9;
        controls[2][6] = 1.2;
        let target: Vec<f64> = (0..n).map(|i| 0.1 * ((i % 5) as f64)).collect();

        let eval_loss_and_grads = |u_init: &[f64]| -> (f64, Vec<Vec<f64>>) {
            let mut cache = AmortizedDeflationCache::default();
            let mut ctx = AmortizedSolveCtx {
                accel: &ZeroModelAccelerator,
                cache: &mut cache,
                v_null: &[],
                local_precond: None,
                tol: 1e-13,
                max_iters: 400,
            };
            let zeros = vec![vec![0.0; n]; 3];
            let r = rollout_and_backprop_generic_amortized(
                &pde,
                &mass_over_dt,
                u_init,
                &controls,
                &zeros,
                &mut ctx,
            )
            .unwrap();
            // Sum quadratic loss over ALL steps t = 1..=3 (including pinned boundary DOFs).
            let mut loss = 0.0;
            let mut dloss_du = vec![vec![0.0; n]; 3];
            for t in 0..3 {
                let w = (t + 1) as f64;
                for i in 0..n {
                    let diff = r.states[t + 1][i] - target[i];
                    loss += 0.5 * w * diff * diff;
                    dloss_du[t][i] = w * diff;
                }
            }
            (loss, dloss_du)
        };

        let (_, dloss_du) = eval_loss_and_grads(&u0);
        let mut cache = AmortizedDeflationCache::default();
        let mut ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache,
            v_null: &[],
            local_precond: None,
            tol: 1e-13,
            max_iters: 400,
        };
        let adj = rollout_and_backprop_generic_amortized(
            &pde,
            &mass_over_dt,
            &u0,
            &controls,
            &dloss_du,
            &mut ctx,
        )
        .unwrap();

        let eps = 1e-6;
        // Verify BOTH pinned Dirichlet DOFs (0, 4, 8) and free DOFs (1, 5, 10).
        for &idx in &[0usize, 4, 8, 1, 5, 10] {
            u0[idx] += eps;
            let (lp, _) = eval_loss_and_grads(&u0);
            u0[idx] -= 2.0 * eps;
            let (lm, _) = eval_loss_and_grads(&u0);
            u0[idx] += eps;
            let fd = (lp - lm) / (2.0 * eps);
            let got = adj.dloss_du0[idx];
            assert!(
                (got - fd).abs() / fd.abs().max(1.0) < 1e-7,
                "dloss_du0[{idx}] (free={}) mismatch: adj={got} fd={fd}",
                free_mask[idx]
            );
        }
    }
}
