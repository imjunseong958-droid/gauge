//! Inverse Director Solver: solves agent-declared spatiotemporal goals over the real XPBD
//! simulator and plans smooth $SE(3)$ camera trajectories tracking simulated entities.

use crate::solver::{interpolate_state, rollout_position_and_jacobian_v0, step_world};
use crate::world::{WorldSpec, WorldState};
use gauge_geom::lie::Se3;
use gauge_spacetime::time::FLICKS_PER_SECOND;
use gauge_spacetime::Time;

/// A spatiotemporal arrival goal: body `body` should reach `target_pos` at `arrive_at`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrajectoryGoal {
    pub body: usize,
    pub target_pos: [f64; 3],
    pub arrive_at: Time,
}

/// Solution returned by [`solve_launch_velocity`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaunchSolution {
    pub initial_velocity: [f64; 3],
    pub final_pos: [f64; 3],
    pub error: f64,
    pub iterations: usize,
}

fn simulate_body_at(spec: &WorldSpec, body_idx: usize, v0: [f64; 3], arrive_at: Time) -> [f64; 3] {
    let mut local_spec = spec.clone();
    local_spec.bodies[body_idx].twist.v = v0;
    let mut state = local_spec.initial_state();
    let step_flicks = local_spec.step_flicks.max(1);
    let flicks = arrive_at.flicks().max(0);
    let target_step = (flicks / step_flicks) as u64;
    let rem = flicks % step_flicks;
    while state.step < target_step {
        step_world(&local_spec, &mut state);
    }
    if rem == 0 {
        return state.bodies[body_idx].pose.trans;
    }
    let lo = state.clone();
    step_world(&local_spec, &mut state);
    let alpha = rem as f64 / step_flicks as f64;
    interpolate_state(&lo, &state, alpha).bodies[body_idx]
        .pose
        .trans
}

fn finite_diff_jacobian(
    spec: &WorldSpec,
    body_idx: usize,
    v: [f64; 3],
    arrive_at: Time,
) -> [[f64; 3]; 3] {
    let eps = 1e-4;
    let mut jac = [[0.0; 3]; 3];
    for col in 0..3 {
        let mut vp = v;
        let mut vm = v;
        vp[col] += eps;
        vm[col] -= eps;
        let pp = simulate_body_at(spec, body_idx, vp, arrive_at);
        let pm = simulate_body_at(spec, body_idx, vm, arrive_at);
        for row in 0..3 {
            jac[row][col] = (pp[row] - pm[row]) / (2.0 * eps);
        }
    }
    jac
}

fn jacobian_is_usable(jac: &[[f64; 3]; 3]) -> bool {
    let mut norm_sq = 0.0;
    for row in jac {
        for &entry in row {
            if !entry.is_finite() {
                return false;
            }
            norm_sq += entry * entry;
        }
    }
    norm_sq > 1e-24
}

/// Solve for the initial linear velocity `v0` of `goal.body` so that under the full XPBD world
/// dynamics (gravity, drag, constraints, and collisions) it arrives at `goal.target_pos` at
/// `goal.arrive_at`. Uses Levenberg-Marquardt damped shooting with exact 1-pass `Jet64<3>`
/// forward-mode automatic differentiation over the XPBD simulator (with central-difference
/// fallback only at degenerate non-smooth contact kinks).
pub fn solve_launch_velocity(
    spec: &WorldSpec,
    goal: &TrajectoryGoal,
    max_iters: usize,
    tol: f64,
) -> Option<LaunchSolution> {
    if goal.body >= spec.bodies.len() || !spec.bodies[goal.body].is_dynamic() {
        return None;
    }
    let spawn_flicks = spec.bodies[goal.body].spawn_flicks.max(0);
    let flight_flicks = goal.arrive_at.flicks().saturating_sub(spawn_flicks);
    if flight_flicks <= 0 {
        return None;
    }
    let dt = (flight_flicks as f64 / FLICKS_PER_SECOND as f64).max(spec.dt_seconds());
    let p0 = spec.bodies[goal.body].pose.trans;
    // Closed-form ballistic guess under constant gravity as warm start.
    let mut v = [
        (goal.target_pos[0] - p0[0]) / dt - 0.5 * spec.gravity[0] * dt,
        (goal.target_pos[1] - p0[1]) / dt - 0.5 * spec.gravity[1] * dt,
        (goal.target_pos[2] - p0[2]) / dt - 0.5 * spec.gravity[2] * dt,
    ];
    let mut damping = 1e-3;
    let residual = |pos: [f64; 3]| {
        [
            pos[0] - goal.target_pos[0],
            pos[1] - goal.target_pos[1],
            pos[2] - goal.target_pos[2],
        ]
    };
    let err_norm = |r: [f64; 3]| (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();

    let (mut best_pos, mut jac) =
        rollout_position_and_jacobian_v0(spec, goal.body, v, goal.arrive_at);
    if !jacobian_is_usable(&jac) {
        jac = finite_diff_jacobian(spec, goal.body, v, goal.arrive_at);
    }
    let mut r = residual(best_pos);
    let mut best_err = err_norm(r);
    let mut jac_current = true;

    for iter in 0..max_iters {
        if best_err <= tol {
            return Some(LaunchSolution {
                initial_velocity: v,
                final_pos: best_pos,
                error: best_err,
                iterations: iter,
            });
        }
        if !jac_current {
            let (pos_ad, jac_ad) =
                rollout_position_and_jacobian_v0(spec, goal.body, v, goal.arrive_at);
            best_pos = pos_ad;
            r = residual(best_pos);
            best_err = err_norm(r);
            jac = if jacobian_is_usable(&jac_ad) {
                jac_ad
            } else {
                finite_diff_jacobian(spec, goal.body, v, goal.arrive_at)
            };
            jac_current = true;
        }
        // Normal equations: (J^T J + λ I) Δv = -J^T r.
        let mut jtj = [[0.0; 3]; 3];
        let mut neg_jtr = [0.0; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut s = 0.0;
                for row in &jac {
                    s += row[i] * row[j];
                }
                jtj[i][j] = s;
            }
            jtj[i][i] += damping;
            let mut g = 0.0;
            for (row, rk) in jac.iter().zip(r) {
                g += row[i] * rk;
            }
            neg_jtr[i] = -g;
        }
        let Some(dv) = gauge_geom::linalg::solve_gepp(jtj, neg_jtr, 1e-12) else {
            damping = (damping * 10.0).min(1e12);
            continue;
        };
        let cand_v = [v[0] + dv[0], v[1] + dv[1], v[2] + dv[2]];
        let cand_pos = simulate_body_at(spec, goal.body, cand_v, goal.arrive_at);
        let cand_r = residual(cand_pos);
        let cand_err = err_norm(cand_r);
        if cand_err < best_err {
            v = cand_v;
            best_pos = cand_pos;
            r = cand_r;
            best_err = cand_err;
            damping = (damping * 0.3).max(1e-9);
            jac_current = false;
        } else {
            damping = (damping * 5.0).min(1e12);
        }
    }

    Some(LaunchSolution {
        initial_velocity: v,
        final_pos: best_pos,
        error: best_err,
        iterations: max_iters,
    })
}

/// Plan a smooth gimbal-lock-free $SE(3)$ camera trajectory tracking `target_body` across `times`,
/// positioned at `target + offset_world` and smoothed via geodesic [`Se3::interpolate`] with factor
/// `smoothing ∈ (0, 1]` (`1.0` = instant lock, smaller = smoother damped tracking).
///
/// `state_at` is the world at a time, read from whichever timeline the caller shares with the
/// frames the camera is for; a time it has no world for looks nowhere.
pub fn plan_tracking_camera(
    mut state_at: impl FnMut(Time) -> Option<WorldState>,
    target_body: usize,
    offset_world: [f64; 3],
    times: &[Time],
    smoothing: f64,
) -> Vec<Se3> {
    let alpha = smoothing.clamp(1e-3, 1.0);
    let mut poses = Vec::with_capacity(times.len());
    for &t in times {
        let state = state_at(t);
        let Some(body) = state.as_ref().and_then(|s| s.bodies.get(target_body)) else {
            poses.push(Se3::IDENTITY);
            continue;
        };
        let target = body.pose.trans;
        let eye = [
            target[0] + offset_world[0],
            target[1] + offset_world[1],
            target[2] + offset_world[2],
        ];
        let desired = Se3::look_at(eye, target);
        let pose = match poses.last() {
            Some(prev) => prev.interpolate(&desired, alpha),
            None => desired,
        };
        poses.push(pose);
    }
    poses
}
