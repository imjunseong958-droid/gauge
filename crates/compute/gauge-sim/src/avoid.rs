//! Control Barrier Function (CBF) multi-actor collision avoidance on the ground plane.
//!
//! When multiple actors are retimed on independent clocks (e.g. actor A at `0.5x`
//! and actor B at `1.5x`), their nominal ground trajectories $p_i^{\text{nom}}(t) \in \mathbb{R}^2$
//! can intersect. Frame-by-frame lateral shoving creates velocity discontinuities and foot slip.
//!
//! Instead, we treat each pairwise separation as a forward-invariant safe set defined by the
//! Control Barrier Function:
//!
//! $$h_{ij}(p) = \|p_i - p_j\|^2 - (r_i + r_j + m)^2 \ge 0$$
//!
//! At every frame step, we solve the minimum-norm quadratic program (QP) projecting nominal
//! velocities $u_i^{\text{nom}}$ (tracking the nominal trajectory with smooth spring return) onto
//! the linear CBF half-spaces
//!
//! $$2(p_i - p_j)^\top (u_i - u_j) + \gamma\, h_{ij}(p) \ge 0 \quad \forall i < j$$
//!
//! via dual Hildreth / Gauss-Seidel half-space projection, guaranteeing:
//! - Frame 0 is locked ($p_i[0] = p_i^{\text{nom}}[0]$) so the appearance reference frame holds.
//! - Zero perturbation whenever actors stay outside the barrier horizon.
//! - Smooth, symmetric avoidance with zero interpenetration whenever actors cross paths.

/// One actor's nominal ground-plane trajectory `(x, z)` in frame heights, capsule radius, and
/// inverse yield weight (`0.0` = immovable obstacle, `1.0` = normal walker).
#[derive(Clone, Debug, PartialEq)]
pub struct ActorTrack {
    pub id: String,
    /// Nominal `(x, z)` positions in frame heights, one entry per frame.
    pub positions: Vec<[f64; 2]>,
    /// Horizontal bounding radius in frame heights.
    pub radius: f64,
    /// Mobility weight (`>= 0`): larger weight yields more; `0.0` stays fixed.
    pub yield_weight: f64,
}

/// Solver parameters for [`solve_cbf_avoidance`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbfConfig {
    /// Time step between consecutive frames, in seconds.
    pub dt: f64,
    /// Barrier decay rate $\gamma > 0$ (`1/s`): smaller = earlier, gentler steering.
    pub gamma: f64,
    /// Spring return stiffness $k_p \ge 0$ (`1/s`) pulling displaced actors back to nominal path.
    pub return_gain: f64,
    /// Extra safety margin added to `r_i + r_j`, in frame heights.
    pub margin: f64,
    /// Maximum dual projection iterations per frame step.
    pub max_iters: usize,
}

impl Default for CbfConfig {
    fn default() -> Self {
        Self {
            dt: 1.0 / 24.0,
            gamma: 3.5,
            return_gain: 2.0,
            margin: 0.02,
            max_iters: 32,
        }
    }
}

/// Output of [`solve_cbf_avoidance`].
#[derive(Clone, Debug, PartialEq)]
pub struct AvoidanceResult {
    /// Collision-free `(x, z)` trajectories, one per input actor, same frame count.
    pub trajectories: Vec<Vec<[f64; 2]>>,
    /// Minimum pairwise surface clearance (`dist - (r_i + r_j)`) BEFORE avoidance (`< 0` = overlap).
    pub min_clearance_before: f64,
    /// Minimum pairwise surface clearance (`dist - (r_i + r_j)`) AFTER avoidance.
    pub min_clearance_after: f64,
    /// Maximum positional displacement applied to any actor on any frame, in frame heights.
    pub max_displacement: f64,
    /// Root-mean-square acceleration (jerkiness indicator) before and after, in frame heights / s².
    pub rms_accel_before: f64,
    pub rms_accel_after: f64,
    /// Number of frame-pair steps where at least one CBF constraint was active.
    pub active_frames: usize,
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dz = a[1] - b[1];
    dx * dx + dz * dz
}

fn min_clearance(actors: &[ActorTrack], trajs: &[Vec<[f64; 2]>]) -> f64 {
    let n = actors.len();
    let frames = trajs.first().map_or(0, Vec::len);
    let mut best = f64::INFINITY;
    for k in 0..frames {
        for i in 0..n {
            for j in (i + 1)..n {
                let d = dist2(trajs[i][k], trajs[j][k]).sqrt();
                let clearance = d - (actors[i].radius + actors[j].radius);
                if clearance < best {
                    best = clearance;
                }
            }
        }
    }
    if best.is_finite() {
        best
    } else {
        0.0
    }
}

fn rms_acceleration(trajs: &[Vec<[f64; 2]>], dt: f64) -> f64 {
    let inv_dt2 = 1.0 / (dt * dt).max(1e-12);
    let mut sum_sq = 0.0;
    let mut count = 0usize;
    for traj in trajs {
        if traj.len() < 3 {
            continue;
        }
        for k in 1..(traj.len() - 1) {
            let ax = (traj[k + 1][0] - 2.0 * traj[k][0] + traj[k - 1][0]) * inv_dt2;
            let az = (traj[k + 1][1] - 2.0 * traj[k][1] + traj[k - 1][1]) * inv_dt2;
            sum_sq += ax * ax + az * az;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / count as f64).sqrt()
    }
}

/// Solve CBF-QP multi-actor collision avoidance over synchronized frame trajectories.
///
/// All actors must share the same frame count (truncated to the shortest if lengths differ).
pub fn solve_cbf_avoidance(actors: &[ActorTrack], cfg: CbfConfig) -> AvoidanceResult {
    let n = actors.len();
    let frames = actors.iter().map(|a| a.positions.len()).min().unwrap_or(0);
    let nominal: Vec<Vec<[f64; 2]>> = actors
        .iter()
        .map(|a| a.positions[..frames].to_vec())
        .collect();

    if n < 2 || frames <= 1 {
        let clr = min_clearance(actors, &nominal);
        let acc = rms_acceleration(&nominal, cfg.dt.max(1e-6));
        return AvoidanceResult {
            trajectories: nominal,
            min_clearance_before: clr,
            min_clearance_after: clr,
            max_displacement: 0.0,
            rms_accel_before: acc,
            rms_accel_after: acc,
            active_frames: 0,
        };
    }

    let dt = cfg.dt.max(1e-6);
    let gamma = cfg.gamma.max(0.05);
    let kp = cfg.return_gain.max(0.0);
    let margin = cfg.margin.max(0.0);
    let weights: Vec<f64> = actors.iter().map(|a| a.yield_weight.max(0.0)).collect();

    let min_clearance_before = min_clearance(actors, &nominal);
    let rms_accel_before = rms_acceleration(&nominal, dt);

    // Quick-exit check: if every pair satisfies the CBF safety inequality along the nominal path
    // with margin, return nominal trajectories untouched (zero-perturbation invariant).
    let mut needs_avoidance = false;
    'check: for k in 0..frames {
        for i in 0..n {
            for j in (i + 1)..n {
                let d_safe = actors[i].radius + actors[j].radius + margin;
                let p_i = nominal[i][k];
                let p_j = nominal[j][k];
                let r = [p_i[0] - p_j[0], p_i[1] - p_j[1]];
                let h = r[0] * r[0] + r[1] * r[1] - d_safe * d_safe;
                if h < 0.0 {
                    needs_avoidance = true;
                    break 'check;
                }
                if k + 1 < frames {
                    let u_i = [
                        (nominal[i][k + 1][0] - p_i[0]) / dt,
                        (nominal[i][k + 1][1] - p_i[1]) / dt,
                    ];
                    let u_j = [
                        (nominal[j][k + 1][0] - p_j[0]) / dt,
                        (nominal[j][k + 1][1] - p_j[1]) / dt,
                    ];
                    let h_dot = 2.0 * (r[0] * (u_i[0] - u_j[0]) + r[1] * (u_i[1] - u_j[1]));
                    if h_dot + gamma * h < 0.0 {
                        needs_avoidance = true;
                        break 'check;
                    }
                }
            }
        }
    }

    if !needs_avoidance {
        return AvoidanceResult {
            trajectories: nominal,
            min_clearance_before,
            min_clearance_after: min_clearance_before,
            max_displacement: 0.0,
            rms_accel_before,
            rms_accel_after: rms_accel_before,
            active_frames: 0,
        };
    }

    let mut out: Vec<Vec<[f64; 2]>> = vec![vec![[0.0; 2]; frames]; n];
    // Lock Frame 0 to nominal so the appearance anchor frame is never disturbed.
    for i in 0..n {
        out[i][0] = nominal[i][0];
    }

    let mut active_frames = 0usize;
    let mut u = vec![[0.0; 2]; n];

    for k in 0..(frames - 1) {
        // Compute nominal tracking velocities u_nom[i] = v_nom[i] + kp * (p_nom[k] - p_cur[k]).
        for i in 0..n {
            let p_cur = out[i][k];
            let p_nom = nominal[i][k];
            let p_next = nominal[i][k + 1];
            u[i] = [
                (p_next[0] - p_nom[0]) / dt + kp * (p_nom[0] - p_cur[0]),
                (p_next[1] - p_nom[1]) / dt + kp * (p_nom[1] - p_cur[1]),
            ];
        }

        // Solve minimum-norm weighted CBF-QP via Gauss-Seidel half-space projection over pairs.
        // Constraint: 2 r^T (u_i - u_j) + gamma * h >= 0, where r = p_i - p_j.
        let mut step_active = false;
        for _iter in 0..cfg.max_iters.max(4) {
            let mut max_viol = 0.0f64;
            for i in 0..n {
                for j in (i + 1)..n {
                    let wi = weights[i];
                    let wj = weights[j];
                    let w_sum = wi + wj;
                    if w_sum <= 1e-12 {
                        continue;
                    }
                    let p_i = out[i][k];
                    let p_j = out[j][k];
                    let mut r = [p_i[0] - p_j[0], p_i[1] - p_j[1]];
                    let r2 = r[0] * r[0] + r[1] * r[1];
                    let d_safe = actors[i].radius + actors[j].radius + margin;
                    let h = r2 - d_safe * d_safe;
                    let du = [u[i][0] - u[j][0], u[i][1] - u[j][1]];

                    // Deterministic lateral symmetry-breaking normal when two trajectories collide
                    // head-on along the exact line connecting them: add a tiny tangential nudge
                    // perpendicular to relative velocity so walkers pass around rather than stall.
                    let (nx, nz, r_norm) = if r2 > 1e-12 {
                        let rn = r2.sqrt();
                        (r[0] / rn, r[1] / rn, rn)
                    } else {
                        // Coincident centers: pick deterministic perpendicular to relative motion.
                        let un = du[0].hypot(du[1]);
                        if un > 1e-9 {
                            (-du[1] / un, du[0] / un, 1e-6)
                        } else {
                            (1.0, 0.0, 1e-6)
                        }
                    };
                    r = [nx * r_norm, nz * r_norm];

                    let h_dot = 2.0 * (r[0] * du[0] + r[1] * du[1]);
                    let margin_lhs = h_dot + gamma * h;
                    if margin_lhs < 0.0 {
                        step_active = true;
                        max_viol = max_viol.max(-margin_lhs);
                        // Exact weighted projection onto half-space 2 r^T (u_i - u_j) >= -gamma * h.
                        let denom = 4.0 * (r[0] * r[0] + r[1] * r[1]) * w_sum;
                        if denom > 1e-18 {
                            let lambda = -margin_lhs / denom;
                            let step_x = 2.0 * lambda * r[0];
                            let step_z = 2.0 * lambda * r[1];
                            u[i][0] += wi * step_x;
                            u[i][1] += wi * step_z;
                            u[j][0] -= wj * step_x;
                            u[j][1] -= wj * step_z;

                            // When approaching nearly head-on (small cross product), add a gentle
                            // consistent right-hand-rule sidestep so actors smoothly arc past each
                            // other instead of stopping dead in front of each other.
                            let cross = nx * du[1] - nz * du[0];
                            let closing = -(nx * du[0] + nz * du[1]);
                            if closing > 1e-4 && cross.abs() < 0.25 * closing {
                                let sign = if cross >= 0.0 { 1.0 } else { -1.0 };
                                let tangent = [-nz * sign, nx * sign];
                                let sidestep = (0.35 * closing).min(0.8 * d_safe / dt);
                                u[i][0] += (wi / w_sum) * sidestep * tangent[0];
                                u[i][1] += (wi / w_sum) * sidestep * tangent[1];
                                u[j][0] -= (wj / w_sum) * sidestep * tangent[0];
                                u[j][1] -= (wj / w_sum) * sidestep * tangent[1];
                            }
                        }
                    }
                }
            }
            if max_viol <= 1e-9 {
                break;
            }
        }
        if step_active {
            active_frames += 1;
        }

        // Integrate forward one frame.
        for i in 0..n {
            out[i][k + 1] = [out[i][k][0] + u[i][0] * dt, out[i][k][1] + u[i][1] * dt];
        }

        // Discrete-step exact non-penetration safeguard (handles finite dt discretization error):
        // guarantees ||p_i - p_j|| >= r_i + r_j strictly at every frame k+1.
        for _pass in 0..8 {
            let mut any_push = false;
            for i in 0..n {
                for j in (i + 1)..n {
                    let wi = weights[i];
                    let wj = weights[j];
                    let w_sum = wi + wj;
                    if w_sum <= 1e-12 {
                        continue;
                    }
                    let dx = out[i][k + 1][0] - out[j][k + 1][0];
                    let dz = out[i][k + 1][1] - out[j][k + 1][1];
                    let d = dx.hypot(dz);
                    let min_d = actors[i].radius + actors[j].radius;
                    if d < min_d {
                        any_push = true;
                        let (nx, nz) = if d > 1e-12 {
                            (dx / d, dz / d)
                        } else {
                            (1.0, 0.0)
                        };
                        let push = min_d - d + 1e-7;
                        out[i][k + 1][0] += (wi / w_sum) * push * nx;
                        out[i][k + 1][1] += (wi / w_sum) * push * nz;
                        out[j][k + 1][0] -= (wj / w_sum) * push * nx;
                        out[j][k + 1][1] -= (wj / w_sum) * push * nz;
                    }
                }
            }
            if !any_push {
                break;
            }
        }
    }

    let mut max_displacement = 0.0f64;
    for i in 0..n {
        for k in 0..frames {
            let d = dist2(out[i][k], nominal[i][k]).sqrt();
            if d > max_displacement {
                max_displacement = d;
            }
        }
    }

    let min_clearance_after = min_clearance(actors, &out);
    let rms_accel_after = rms_acceleration(&out, dt);

    AvoidanceResult {
        trajectories: out,
        min_clearance_before,
        min_clearance_after,
        max_displacement,
        rms_accel_before,
        rms_accel_after,
        active_frames,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_walkers_separate_symmetrically_with_zero_overlap() {
        // Two walkers crossing head-on along x, frame 0 well separated.
        let frames = 48;
        let a = ActorTrack {
            id: "denim".to_owned(),
            positions: (0..frames)
                .map(|k| {
                    let t = k as f64 / (frames - 1) as f64;
                    [-1.2 + 2.4 * t, 0.0]
                })
                .collect(),
            radius: 0.22,
            yield_weight: 1.0,
        };
        let b = ActorTrack {
            id: "dress".to_owned(),
            positions: (0..frames)
                .map(|k| {
                    let t = k as f64 / (frames - 1) as f64;
                    [1.2 - 2.4 * t, 0.0]
                })
                .collect(),
            radius: 0.22,
            yield_weight: 1.0,
        };
        let res = solve_cbf_avoidance(&[a.clone(), b.clone()], CbfConfig::default());
        assert!(
            res.min_clearance_before < -0.35,
            "nominal paths must collide: {}",
            res.min_clearance_before
        );
        assert!(
            res.min_clearance_after >= -1e-6,
            "CBF must enforce zero penetration: {}",
            res.min_clearance_after
        );
        // Frame 0 locked exactly.
        assert_eq!(res.trajectories[0][0], a.positions[0]);
        assert_eq!(res.trajectories[1][0], b.positions[0]);
        // Equal weights => symmetric z sidestep (opposite signs, equal magnitude).
        for k in 0..frames {
            assert!(
                (res.trajectories[0][k][1] + res.trajectories[1][k][1]).abs() < 1e-6,
                "equal-weight walkers must sidestep symmetrically at frame {k}"
            );
        }
        assert!(res.active_frames > 0);
    }

    #[test]
    fn well_separated_actors_are_never_perturbed() {
        let frames = 30;
        let a = ActorTrack {
            id: "a".to_owned(),
            positions: (0..frames).map(|k| [k as f64 * 0.05, -2.0]).collect(),
            radius: 0.2,
            yield_weight: 1.0,
        };
        let b = ActorTrack {
            id: "b".to_owned(),
            positions: (0..frames).map(|k| [k as f64 * 0.05, 2.0]).collect(),
            radius: 0.2,
            yield_weight: 1.0,
        };
        let res = solve_cbf_avoidance(&[a.clone(), b.clone()], CbfConfig::default());
        assert_eq!(res.max_displacement, 0.0);
        assert_eq!(res.active_frames, 0);
        assert_eq!(res.trajectories[0], a.positions);
        assert_eq!(res.trajectories[1], b.positions);
    }
}
