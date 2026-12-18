//! Variational incremental-potential formulation of [`WorldSpec`] constraints, bridging
//! `kerf-sim` directly to pluggable [`kerf_oracle::PhysicsOptimizer`] solvers (including
//! GEODE-compatible learned variational optimizers guarded by [`kerf_oracle::MonotoneGuardedOptimizer`]).

use crate::world::{Constraint, WorldSpec, WorldState};
use kerf_model::Time;
use kerf_oracle::{
    EnergyEvaluation, OptimizeConfig, OptimizeOutcome, OracleContext, OracleError, OracleResult,
    PhysicsOptimizer, VariationalEnergy, VariationalState, GEODE_EDGE_COUPLING,
    GEODE_FIBER_RIGID_LINEAR,
};

/// Minimum compliance clamp preventing singular stiffness $1/\alpha$ in continuous optimization.
const MIN_COMPLIANCE: f64 = 1e-6;

/// Exact incremental potential energy and analytical gradient for a [`WorldSpec`] tick:
/// $$E(q) = \frac{1}{2 h^2} \sum_i m_i \|x_i - \tilde{x}_i\|^2 + \sum_c \frac{1}{2 \alpha_c} C_c(x)^2.$$
#[derive(Clone, Debug)]
pub struct WorldVariationalEnergy {
    q_tilde: Vec<f64>,
    mass: Vec<f64>,
    active: Vec<bool>,
    fiber_kinds: Vec<u8>,
    inv_h2: f64,
    constraints: Vec<Constraint>,
    topology: kerf_oracle::GraphTopologyOwned,
}

fn build_world_constraint_topology(
    nb: usize,
    active: &[bool],
    constraints: &[Constraint],
) -> kerf_oracle::GraphTopologyOwned {
    let mut adj: Vec<Vec<(u32, f32, f32)>> = vec![Vec::new(); nb];
    for c in constraints {
        if let Constraint::Distance {
            a,
            b,
            rest_length,
            compliance,
        } = *c
            && a < nb
            && b < nb
            && a != b
            && active[a]
            && active[b]
        {
            let k = (1.0 / compliance.max(MIN_COMPLIANCE)) as f32;
            let rl = (rest_length as f32).max(1e-6);
            adj[a].push((b as u32, rl, k));
            adj[b].push((a as u32, rl, k));
        }
    }
    let mut row_ptr = Vec::with_capacity(nb + 1);
    let mut col_idx = Vec::new();
    let mut edge_rest_len = Vec::new();
    let mut edge_stiffness = Vec::new();
    row_ptr.push(0);
    for nbrs in &mut adj {
        nbrs.sort_by_key(|x| x.0);
        for &(j, rl, k) in nbrs.iter() {
            col_idx.push(j);
            edge_rest_len.push(rl);
            edge_stiffness.push(k);
        }
        row_ptr.push(col_idx.len() as u32);
    }
    let edge_kind = vec![GEODE_EDGE_COUPLING; col_idx.len()];
    kerf_oracle::GraphTopologyOwned {
        row_ptr,
        col_idx,
        edge_rest_len,
        edge_stiffness,
        edge_kind,
        transverse_stiffness_ratio: 0.05,
    }
}

impl WorldVariationalEnergy {
    fn body_pos(q: &[f64], idx: usize) -> [f64; 3] {
        let base = idx * 3;
        [q[base], q[base + 1], q[base + 2]]
    }

    fn add_grad(grad: &mut [f64], idx: usize, g: [f64; 3]) {
        let base = idx * 3;
        grad[base] += g[0];
        grad[base + 1] += g[1];
        grad[base + 2] += g[2];
    }
}

impl VariationalEnergy for WorldVariationalEnergy {
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
        let d = self.q_tilde.len();
        if q.len() != d {
            return EnergyEvaluation {
                energy: f64::INFINITY,
                residual_grad: vec![0.0; d],
            };
        }
        let nb = d / 3;
        let mut energy = 0.0;
        let mut grad = vec![0.0; d];

        // 1. Inertial incremental potential: 0.5 / h^2 * sum_i m_i ||x_i - x_tilde_i||^2
        for i in 0..nb {
            let m = self.mass[i];
            if m <= 0.0 || !self.active[i] {
                continue;
            }
            let coeff = m * self.inv_h2;
            let base = i * 3;
            for k in 0..3 {
                let diff = q[base + k] - self.q_tilde[base + k];
                energy += 0.5 * coeff * diff * diff;
                grad[base + k] += coeff * diff;
            }
        }

        // 2. Compliant XPBD constraint potentials: 0.5 / alpha * C(x)^2
        for constraint in &self.constraints {
            match *constraint {
                Constraint::Distance {
                    a,
                    b,
                    rest_length,
                    compliance,
                } => {
                    if a >= nb || b >= nb || !self.active[a] || !self.active[b] {
                        continue;
                    }
                    let pa = Self::body_pos(q, a);
                    let pb = Self::body_pos(q, b);
                    let diff = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
                    let dist_sq = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
                    let dist = dist_sq.sqrt();
                    let k = 1.0 / compliance.max(MIN_COMPLIANCE);
                    if rest_length <= 1e-12 {
                        // Exact smooth zero-length spring 0.5 * k * ||pb - pa||^2.
                        energy += 0.5 * k * dist_sq;
                        let g_b = [k * diff[0], k * diff[1], k * diff[2]];
                        let g_a = [-g_b[0], -g_b[1], -g_b[2]];
                        if self.mass[a] > 0.0 {
                            Self::add_grad(&mut grad, a, g_a);
                        }
                        if self.mass[b] > 0.0 {
                            Self::add_grad(&mut grad, b, g_b);
                        }
                    } else if dist <= 1e-12 {
                        // Preserve continuous potential energy at coincident points so
                        // collapsed configurations never form a spurious energy minimum.
                        energy += 0.5 * k * rest_length * rest_length;
                    } else {
                        let c = dist - rest_length;
                        energy += 0.5 * k * c * c;
                        let scale = k * c / dist;
                        let g_b = [diff[0] * scale, diff[1] * scale, diff[2] * scale];
                        let g_a = [-g_b[0], -g_b[1], -g_b[2]];
                        if self.mass[a] > 0.0 {
                            Self::add_grad(&mut grad, a, g_a);
                        }
                        if self.mass[b] > 0.0 {
                            Self::add_grad(&mut grad, b, g_b);
                        }
                    }
                }
                Constraint::Pin {
                    body,
                    anchor,
                    distance,
                    bilateral,
                    compliance,
                } => {
                    if body >= nb || self.mass[body] <= 0.0 || !self.active[body] {
                        continue;
                    }
                    let p = Self::body_pos(q, body);
                    let diff = [p[0] - anchor[0], p[1] - anchor[1], p[2] - anchor[2]];
                    let dist_sq = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
                    let dist = dist_sq.sqrt();
                    if !bilateral && dist <= distance {
                        continue;
                    }
                    let k = 1.0 / compliance.max(MIN_COMPLIANCE);
                    if distance <= 1e-12 {
                        // Exact point-pin potential 0.5 * k * ||p - anchor||^2 (smooth at dist = 0).
                        energy += 0.5 * k * dist_sq;
                        Self::add_grad(&mut grad, body, [k * diff[0], k * diff[1], k * diff[2]]);
                    } else if dist <= 1e-12 {
                        // Continuous bilateral limit at p == anchor.
                        energy += 0.5 * k * distance * distance;
                    } else {
                        let c = dist - distance;
                        energy += 0.5 * k * c * c;
                        let scale = k * c / dist;
                        Self::add_grad(
                            &mut grad,
                            body,
                            [diff[0] * scale, diff[1] * scale, diff[2] * scale],
                        );
                    }
                }
            }
        }

        EnergyEvaluation {
            energy,
            residual_grad: grad,
        }
    }

    fn graph_topology(&self) -> Option<kerf_oracle::GraphTopologyRef<'_>> {
        Some(self.topology.as_ref())
    }

    fn fiber_kinds(&self) -> Option<&[u8]> {
        Some(&self.fiber_kinds)
    }

    fn diagonal_hessian(&self, _q: &[f64]) -> Option<Vec<f64>> {
        let nb = self.mass.len();
        let mut h = vec![0.0; nb * 3];
        for i in 0..nb {
            if self.mass[i] > 0.0 && self.active[i] {
                let c = self.mass[i] * self.inv_h2;
                h[i * 3..i * 3 + 3].fill(c);
            }
        }
        for c in &self.constraints {
            match *c {
                Constraint::Distance {
                    a, b, compliance, ..
                } if a < nb && b < nb && self.active[a] && self.active[b] => {
                    let k = 1.0 / compliance.max(MIN_COMPLIANCE);
                    for idx in [a, b] {
                        if self.mass[idx] > 0.0 {
                            for axis in 0..3 {
                                h[idx * 3 + axis] += k;
                            }
                        }
                    }
                }
                Constraint::Pin {
                    body, compliance, ..
                } if body < nb && self.mass[body] > 0.0 && self.active[body] => {
                    let k = 1.0 / compliance.max(MIN_COMPLIANCE);
                    for axis in 0..3 {
                        h[body * 3 + axis] += k;
                    }
                }
                _ => {}
            }
        }
        Some(h)
    }
}

/// Build the generalized coordinate [`VariationalState`] and analytical [`WorldVariationalEnergy`]
/// for advancing `state` by `dt` seconds under `spec`.
pub fn build_variational_problem(
    spec: &WorldSpec,
    state: &WorldState,
    dt: f64,
) -> (VariationalState, WorldVariationalEnergy) {
    let nb = state.bodies.len();
    let now_flicks = state.time.flicks();
    let mut q = Vec::with_capacity(nb * 3);
    let mut q_tilde = Vec::with_capacity(nb * 3);
    let mut inv_mass = Vec::with_capacity(nb * 3);
    let mut mass = Vec::with_capacity(nb);
    let mut active = Vec::with_capacity(nb);

    for body in &state.bodies {
        let p = body.pose.trans;
        let v = body.twist.v;
        let is_active = body.is_active_at(now_flicks);
        let dynamic = is_active && body.is_dynamic();
        let inv_m = if dynamic { body.inv_mass } else { 0.0 };
        let m = if inv_m > 0.0 { 1.0 / inv_m } else { 0.0 };
        mass.push(m);
        active.push(is_active);
        for axis in 0..3 {
            let p_pred = if dynamic {
                let damp = (-body.linear_damping.max(0.0) * dt).exp();
                let v_pred = (v[axis] + spec.gravity[axis] * dt) * damp;
                p[axis] + v_pred * dt
            } else {
                p[axis]
            };
            q.push(p_pred);
            q_tilde.push(p_pred);
            inv_mass.push(inv_m);
        }
    }

    let var_state = VariationalState {
        q,
        q_tilde: q_tilde.clone(),
        inv_mass,
        dt,
    };
    let topology = build_world_constraint_topology(nb, &active, &spec.constraints);
    let energy = WorldVariationalEnergy {
        q_tilde,
        mass,
        active,
        fiber_kinds: vec![GEODE_FIBER_RIGID_LINEAR; nb],
        inv_h2: if dt.is_finite() && dt > 0.0 {
            1.0 / (dt * dt)
        } else {
            0.0
        },
        constraints: spec.constraints.clone(),
        topology,
    };
    (var_state, energy)
}

/// Advance `state` by one fixed tick (`spec.step_flicks`) by minimizing its variational
/// incremental potential through any pluggable [`PhysicsOptimizer`] (deterministic analytical
/// solver or a GEODE learned variational operator wrapped in `MonotoneGuardedOptimizer`).
pub fn step_world_variational(
    spec: &WorldSpec,
    state: &mut WorldState,
    optimizer: &dyn PhysicsOptimizer,
    cfg: &OptimizeConfig,
    ctx: &OracleContext,
) -> OracleResult<OptimizeOutcome> {
    let dt = spec.dt_seconds();
    if !(dt.is_finite() && dt > 0.0) {
        return Err(OracleError::InvalidInput(
            "world spec dt_seconds must be finite and positive".to_owned(),
        ));
    }
    let now_flicks = state.time.flicks();
    let (var_state, energy) = build_variational_problem(spec, state, dt);
    let outcome = optimizer.minimize(&var_state, &energy, cfg, ctx)?;

    let expected_len = state.bodies.len() * 3;
    if outcome.q.len() != expected_len || !outcome.q.iter().all(|v| v.is_finite()) {
        return Err(OracleError::Backend(format!(
            "physics optimizer returned invalid coordinate vector (len {}, expected {expected_len})",
            outcome.q.len()
        )));
    }

    for (i, body) in state.bodies.iter_mut().enumerate() {
        if !body.is_dynamic() || !body.is_active_at(now_flicks) {
            continue;
        }
        let base = i * 3;
        let p_old = body.pose.trans;
        let p_new = [outcome.q[base], outcome.q[base + 1], outcome.q[base + 2]];
        body.twist.v = [
            (p_new[0] - p_old[0]) / dt,
            (p_new[1] - p_old[1]) / dt,
            (p_new[2] - p_old[2]) / dt,
        ];
        body.pose.trans = p_new;
    }

    state.step += 1;
    state.time = Time::from_flicks(state.step as i64 * spec.step_flicks);
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{RigidBody, DEFAULT_STEP_FLICKS};
    use kerf_oracle::{BacktrackingGradientOptimizer, OracleRegistry};

    #[test]
    fn variational_energy_gradient_matches_central_finite_differences() {
        let mut anchor = RigidBody::dynamic_sphere([0.0, 0.0, 0.0], [0.0; 3], 0.1, 1.0);
        anchor.inv_mass = 0.0;
        anchor.inv_inertia = [0.0; 3];
        let b1 = RigidBody::dynamic_sphere([0.7, 0.2, -0.1], [0.4, -0.3, 0.2], 0.1, 2.0);
        let b2 = RigidBody::dynamic_sphere([1.4, -0.1, 0.3], [-0.2, 0.5, -0.1], 0.1, 1.5);
        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            step_flicks: DEFAULT_STEP_FLICKS,
            substeps: 1,
            bodies: vec![anchor, b1, b2],
            constraints: vec![
                Constraint::Distance {
                    a: 0,
                    b: 1,
                    rest_length: 0.5,
                    compliance: 0.05,
                },
                Constraint::Distance {
                    a: 1,
                    b: 2,
                    rest_length: 0.6,
                    compliance: 0.04,
                },
                Constraint::Pin {
                    body: 2,
                    anchor: [1.5, 0.0, 0.0],
                    distance: 0.2,
                    bilateral: true,
                    compliance: 0.03,
                },
            ],
            particles: None,
        };
        let state = spec.initial_state();
        let (var_state, energy) = build_variational_problem(&spec, &state, spec.dt_seconds());
        let topo = energy
            .graph_topology()
            .expect("WorldVariationalEnergy must expose distance-constraint topology");
        assert_eq!(topo.col_idx.len(), 4);
        assert!(topo.edge_rest_len.iter().all(|&l| l >= 0.5));
        assert_eq!(topo.edge_kind, Some(&[GEODE_EDGE_COUPLING; 4][..]));
        assert!((topo.transverse_stiffness_ratio - 0.05).abs() < 1e-6);
        assert_eq!(
            energy.fiber_kinds(),
            Some(&[GEODE_FIBER_RIGID_LINEAR; 3][..])
        );
        let h_diag = energy
            .diagonal_hessian(&var_state.q)
            .expect("WorldVariationalEnergy must expose diagonal Hessian");
        assert_eq!(h_diag[0..3], [0.0, 0.0, 0.0]);
        assert!(h_diag[3] > 0.0 && h_diag[6] > 0.0);
        let eval = energy.evaluate(&var_state.q);
        let eps = 1e-6;
        for i in 3..var_state.q.len() {
            let mut qp = var_state.q.clone();
            let mut qm = var_state.q.clone();
            qp[i] += eps;
            qm[i] -= eps;
            let fd = (energy.evaluate(&qp).energy - energy.evaluate(&qm).energy) / (2.0 * eps);
            assert!(
                (eval.residual_grad[i] - fd).abs() < 1e-5,
                "gradient mismatch at DOF {i}: analytic={} vs fd={fd}",
                eval.residual_grad[i]
            );
        }

        // Verify continuous limit at coincident points (no drop-to-zero energy hole).
        let collapsed = vec![0.0; var_state.q.len()];
        let e_collapsed = energy.evaluate(&collapsed).energy;
        let expected_min = 0.5 * (1.0 / 0.05) * 0.5 * 0.5 + 0.5 * (1.0 / 0.04) * 0.6 * 0.6;
        assert!(
            e_collapsed >= expected_min,
            "coincident distance constraint must retain potential energy >= {expected_min}, got {e_collapsed}"
        );
    }

    #[test]
    fn step_world_variational_converges_monotonically_via_oracle_registry() {
        let mut anchor = RigidBody::dynamic_sphere([0.0, 0.0, 0.0], [0.0; 3], 0.1, 1.0);
        anchor.inv_mass = 0.0;
        anchor.inv_inertia = [0.0; 3];
        let ball = RigidBody::dynamic_sphere([1.2, 0.0, 0.0], [0.0, 0.0, 0.0], 0.1, 1.0);
        let spec = WorldSpec {
            gravity: [0.0, 9.81, 0.0],
            step_flicks: DEFAULT_STEP_FLICKS,
            substeps: 1,
            bodies: vec![anchor, ball],
            constraints: vec![Constraint::Distance {
                a: 0,
                b: 1,
                rest_length: 0.8,
                compliance: 0.01,
            }],
            particles: None,
        };
        let mut state = spec.initial_state();
        let reg = OracleRegistry::zero_model();
        let cfg = OptimizeConfig {
            max_iters: 128,
            grad_tol: 1e-5,
            require_monotone_descent: true,
        };
        let ctx = OracleContext::default();
        let out = step_world_variational(&spec, &mut state, reg.physics.as_ref(), &cfg, &ctx)
            .expect("variational tick succeeds");
        assert!(out.converged);
        assert!(out.final_energy < out.initial_energy);
        assert_eq!(state.bodies[0].pose.trans, [0.0, 0.0, 0.0]);
        // Ball was pulled inward from x = 1.2 toward rest_length = 0.8.
        assert!(state.bodies[1].pose.trans[0] < 1.2);
        assert!(state.bodies[1].pose.trans[0] > 0.75);

        // Also confirm BacktrackingGradientOptimizer directly works identically.
        let opt = BacktrackingGradientOptimizer::default();
        let out2 = step_world_variational(&spec, &mut state, &opt, &cfg, &ctx)
            .expect("second variational tick succeeds");
        assert!(out2.final_energy <= out2.initial_energy);
    }
}
