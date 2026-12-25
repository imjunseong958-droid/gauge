//! Operational-Space Closed-Loop KKT Constraint Solver for Featherstone ABA articulations.
//!
//! Computes the exact operational-space Delassus matrix $G = J M^{-1} J^\top + \epsilon I$ via
//! lightweight $O(n)$ ABA Pass-2/3 unit-wrench probes (reusing already-factored articulated
//! inertias $U_i, D_i^{-1}$), solves $G \lambda = b$ via Cholesky $LL^\top$ with Baumgarte
//! stabilization, and applies the resulting constraint accelerations by exact linear superposition.

use gauge_geom::lie::Se3;
use gauge_geom::skel::JointType;

use super::{
    add3, add6, cross3, dot3, dot6, joint_subspace_1dof, len3, mat3_vec, mul3, scale6, sub3,
    ArticulationState, SpatialVec,
};

/// Kinematic loop-closure constraint kind between `link_a` and `link_b` (or world if `None`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoopConstraintKind {
    /// 3-DOF spherical / ball-and-socket loop closure: $p_a - p_b = 0$.
    Ball {
        link_a: usize,
        local_a: [f64; 3],
        link_b: Option<usize>,
        local_b: [f64; 3],
    },
    /// 1-DOF rigid rod / distance loop closure: $\|p_a - p_b\| - L = 0$.
    Distance {
        link_a: usize,
        local_a: [f64; 3],
        link_b: Option<usize>,
        local_b: [f64; 3],
        rest_length: f64,
    },
    /// 6-DOF rigid weld loop closure locking both position and orientation.
    Weld {
        link_a: usize,
        local_a: Se3,
        link_b: Option<usize>,
        local_b: Se3,
    },
}

/// Bilateral closed-loop kinematic constraint enforced by exact operational-space KKT in
/// [`ArticulationState::step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopClosureConstraint {
    pub kind: LoopConstraintKind,
    /// Diagonal regularization / compliance $\epsilon \ge 0$ (`0.0` = hard constraint).
    pub compliance: f64,
    /// Baumgarte position stabilization gain $k_p$ ($s^{-2}$). If `<= 0`, auto-scales from `dt`.
    pub baumgarte_kp: f64,
    /// Baumgarte velocity stabilization gain $k_d$ ($s^{-1}$). If `<= 0`, auto-scales from `dt`.
    pub baumgarte_kd: f64,
}

impl LoopClosureConstraint {
    /// Create a hard 3-DOF ball loop closure with critically damped automatic Baumgarte gains.
    pub fn ball(
        link_a: usize,
        local_a: [f64; 3],
        link_b: Option<usize>,
        local_b: [f64; 3],
    ) -> Self {
        Self {
            kind: LoopConstraintKind::Ball {
                link_a,
                local_a,
                link_b,
                local_b,
            },
            compliance: 0.0,
            baumgarte_kp: 0.0,
            baumgarte_kd: 0.0,
        }
    }

    /// Create a hard 1-DOF distance loop closure with critically damped automatic Baumgarte gains.
    pub fn distance(
        link_a: usize,
        local_a: [f64; 3],
        link_b: Option<usize>,
        local_b: [f64; 3],
        rest_length: f64,
    ) -> Self {
        Self {
            kind: LoopConstraintKind::Distance {
                link_a,
                local_a,
                link_b,
                local_b,
                rest_length,
            },
            compliance: 0.0,
            baumgarte_kp: 0.0,
            baumgarte_kd: 0.0,
        }
    }

    /// Create a hard 6-DOF weld loop closure with critically damped automatic Baumgarte gains.
    pub fn weld(link_a: usize, local_a: Se3, link_b: Option<usize>, local_b: Se3) -> Self {
        Self {
            kind: LoopConstraintKind::Weld {
                link_a,
                local_a,
                link_b,
                local_b,
            },
            compliance: 0.0,
            baumgarte_kp: 0.0,
            baumgarte_kd: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct ScalarRow {
    link_a: usize,
    r_a: [f64; 3],
    link_b: Option<usize>,
    r_b: [f64; 3],
    /// World unit force direction (or torque direction when `is_angular = true`).
    dir: [f64; 3],
    is_angular: bool,
    phi: f64,
    phi_dot: f64,
    phi_ddot_free: f64,
    reg: f64,
    kp: f64,
    kd: f64,
}

/// Compute classical world linear & angular acceleration of link `idx` from spatial `a` and `v`.
#[inline]
fn link_world_accel_and_alpha(state: &ArticulationState, idx: usize) -> ([f64; 3], [f64; 3]) {
    let a_lin = state.ws.link_world_accels[idx];
    let a_sp = state.ws.a[idx];
    let alpha = state.ws.link_poses[idx]
        .rot
        .rotate_vec([a_sp[0], a_sp[1], a_sp[2]]);
    (a_lin, alpha)
}

#[inline]
fn point_kinematics(
    state: &ArticulationState,
    link: Option<usize>,
    local_pt: [f64; 3],
) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
    let Some(idx) = link else {
        return (local_pt, [0.0; 3], [0.0; 3], [0.0; 3]);
    };
    let pose = state.ws.link_poses[idx];
    let twist = state.ws.link_twists[idx];
    let r = pose.rot.rotate_vec(local_pt);
    let p = add3(pose.trans, r);
    let v = add3(twist.v, cross3(twist.omega, r));
    let (a_lin, alpha) = link_world_accel_and_alpha(state, idx);
    let a_pt = add3(
        add3(a_lin, cross3(alpha, r)),
        cross3(twist.omega, cross3(twist.omega, r)),
    );
    (p, r, v, a_pt)
}

/// Evaluate maximum scalar position error across all active loop-closure constraints.
pub(super) fn max_loop_error(state: &ArticulationState) -> f64 {
    let n = state.skeleton.joints.len();
    let mut max_err = 0.0f64;
    for c in &state.loop_constraints {
        match c.kind {
            LoopConstraintKind::Ball {
                link_a,
                local_a,
                link_b,
                local_b,
            } => {
                if link_a >= n || link_b.is_some_and(|b| b >= n) {
                    continue;
                }
                let pa = state.ws.link_poses[link_a].apply_point(local_a);
                let pb = match link_b {
                    Some(b) => state.ws.link_poses[b].apply_point(local_b),
                    None => local_b,
                };
                max_err = max_err.max(len3(sub3(pa, pb)));
            }
            LoopConstraintKind::Distance {
                link_a,
                local_a,
                link_b,
                local_b,
                rest_length,
            } => {
                if link_a >= n || link_b.is_some_and(|b| b >= n) {
                    continue;
                }
                let pa = state.ws.link_poses[link_a].apply_point(local_a);
                let pb = match link_b {
                    Some(b) => state.ws.link_poses[b].apply_point(local_b),
                    None => local_b,
                };
                max_err = max_err.max((len3(sub3(pa, pb)) - rest_length).abs());
            }
            LoopConstraintKind::Weld {
                link_a,
                local_a,
                link_b,
                local_b,
            } => {
                if link_a >= n || link_b.is_some_and(|b| b >= n) {
                    continue;
                }
                let xa = state.ws.link_poses[link_a].compose(&local_a);
                let xb = match link_b {
                    Some(b) => state.ws.link_poses[b].compose(&local_b),
                    None => local_b,
                };
                let pos_e = len3(sub3(xa.trans, xb.trans));
                let rot_e = len3((xa.rot * xb.rot.inverse()).normalized().log());
                max_err = max_err.max(pos_e.max(rot_e));
            }
        }
    }
    max_err
}

/// Lightweight $O(n)$ ABA Pass-2/3 impulse probe reusing pre-factored `(x_parent, u_cols, d_inv)`
/// for one unit constraint row wrench $J_j^\top$.
fn run_aba_unit_probe(
    state: &ArticulationState,
    row: &ScalarRow,
    pa_buf: &mut [SpatialVec],
    u_rhs_buf: &mut [[f64; 3]],
    a_buf: &mut [SpatialVec],
    dqdd_out: &mut [f64],
) {
    let n_links = state.skeleton.joints.len();
    pa_buf.fill([0.0; 6]);
    dqdd_out.fill(0.0);

    // Inject world unit wrench (+1 on link_a, -1 on link_b) rotated into each link's local frame.
    let mut inject = |link_idx: usize, r_world: [f64; 3], sign: f64| {
        let (tau_w, f_w) = if row.is_angular {
            (mul3(row.dir, sign), [0.0; 3])
        } else {
            let f = mul3(row.dir, sign);
            (cross3(r_world, f), f)
        };
        let inv_rot = state.ws.link_poses[link_idx].rot.inverse();
        let t_loc = inv_rot.rotate_vec(tau_w);
        let f_loc = inv_rot.rotate_vec(f_w);
        // Pass 1 bias for pure external wrench with v = 0 is p^A = -f_ext.
        pa_buf[link_idx][0] -= t_loc[0];
        pa_buf[link_idx][1] -= t_loc[1];
        pa_buf[link_idx][2] -= t_loc[2];
        pa_buf[link_idx][3] -= f_loc[0];
        pa_buf[link_idx][4] -= f_loc[1];
        pa_buf[link_idx][5] -= f_loc[2];
    };

    inject(row.link_a, row.r_a, 1.0);
    if let Some(lb) = row.link_b {
        inject(lb, row.r_b, -1.0);
    }

    // Pass 2 (leaves -> root): bias recursion only (no 6x6 inertia transforms!).
    let mut u_rhs6_buf = vec![[0.0; 6]; n_links];
    for i in (0..n_links).rev() {
        let j = &state.skeleton.joints[i];
        let pa_i = pa_buf[i];
        let pa_proj = match j.joint_type {
            JointType::Fixed => pa_i,
            JointType::Revolute { .. }
            | JointType::Continuous { .. }
            | JointType::Prismatic { .. } => {
                let s = joint_subspace_1dof(j.joint_type);
                let u_val = -dot6(s, pa_i);
                u_rhs_buf[i][0] = u_val;
                let scale = state.ws.d_inv[i][0][0] * u_val;
                let u_vec = state.ws.u_cols[i][0];
                let mut out = pa_i;
                for r in 0..6 {
                    out[r] += u_vec[r] * scale;
                }
                out
            }
            JointType::Spherical | JointType::Planar { .. } => {
                let u_rhs = match j.joint_type {
                    JointType::Planar { normal } => {
                        let s_cols = super::bio_actuators::planar_subspace(normal);
                        [
                            -dot6(s_cols[0], pa_i),
                            -dot6(s_cols[1], pa_i),
                            -dot6(s_cols[2], pa_i),
                        ]
                    }
                    _ => [-pa_i[0], -pa_i[1], -pa_i[2]],
                };
                u_rhs_buf[i] = u_rhs;
                let d_inv_u = mat3_vec(state.ws.d_inv[i], u_rhs);
                let u_cols = state.ws.u_cols[i];
                let mut out = pa_i;
                for r in 0..6 {
                    out[r] += u_cols[0][r] * d_inv_u[0]
                        + u_cols[1][r] * d_inv_u[1]
                        + u_cols[2][r] * d_inv_u[2];
                }
                out
            }
            JointType::Free => {
                let u_rhs = [-pa_i[0], -pa_i[1], -pa_i[2], -pa_i[3], -pa_i[4], -pa_i[5]];
                u_rhs6_buf[i] = u_rhs;
                let d_inv_u = super::mat6_vec(&state.ws.d_inv6[i], u_rhs);
                let ia_du = super::mat6_vec(&state.ws.ia[i], d_inv_u);
                add6(pa_i, ia_du)
            }
        };
        if let Some(parent) = j.parent {
            let pa_parent = state.ws.x_parent[i].apply_force_dual(pa_proj);
            for r in 0..6 {
                pa_buf[parent][r] += pa_parent[r];
            }
        }
    }

    // Pass 3 (root -> leaves): resolve delta qdd and delta spatial acceleration a_buf.
    for i in 0..n_links {
        let j = &state.skeleton.joints[i];
        let off = state.ws.dof_offsets[i];
        let a_prime = match j.parent {
            Some(p) => state.ws.x_parent[i].apply_motion(a_buf[p]),
            None => [0.0; 6],
        };
        a_buf[i] = match j.joint_type {
            JointType::Fixed => a_prime,
            JointType::Revolute { .. }
            | JointType::Continuous { .. }
            | JointType::Prismatic { .. } => {
                let u_vec = state.ws.u_cols[i][0];
                let dqdd = state.ws.d_inv[i][0][0] * (u_rhs_buf[i][0] - dot6(u_vec, a_prime));
                let val = if dqdd.is_finite() { dqdd } else { 0.0 };
                dqdd_out[off] = val;
                let s = joint_subspace_1dof(j.joint_type);
                add6(a_prime, scale6(s, val))
            }
            JointType::Spherical => {
                let mut rhs = [0.0; 3];
                for k in 0..3 {
                    rhs[k] = u_rhs_buf[i][k] - dot6(state.ws.u_cols[i][k], a_prime);
                }
                let dqdd = mat3_vec(state.ws.d_inv[i], rhs);
                let mut a_out = a_prime;
                for k in 0..3 {
                    let val = if dqdd[k].is_finite() { dqdd[k] } else { 0.0 };
                    dqdd_out[off + k] = val;
                    a_out[k] += val;
                }
                a_out
            }
            JointType::Planar { normal } => {
                let s_cols = super::bio_actuators::planar_subspace(normal);
                let mut rhs = [0.0; 3];
                for k in 0..3 {
                    rhs[k] = u_rhs_buf[i][k] - dot6(state.ws.u_cols[i][k], a_prime);
                }
                let dqdd = mat3_vec(state.ws.d_inv[i], rhs);
                let mut a_out = a_prime;
                for k in 0..3 {
                    let val = if dqdd[k].is_finite() { dqdd[k] } else { 0.0 };
                    dqdd_out[off + k] = val;
                    a_out = add6(a_out, scale6(s_cols[k], val));
                }
                a_out
            }
            JointType::Free => {
                let ia_ap = super::mat6_vec(&state.ws.ia[i], a_prime);
                let mut rhs = [0.0; 6];
                for k in 0..6 {
                    rhs[k] = u_rhs6_buf[i][k] - ia_ap[k];
                }
                let dqdd = super::mat6_vec(&state.ws.d_inv6[i], rhs);
                let mut a_out = a_prime;
                for k in 0..6 {
                    let val = if dqdd[k].is_finite() { dqdd[k] } else { 0.0 };
                    dqdd_out[off + k] = val;
                    a_out[k] += val;
                }
                a_out
            }
        };
    }
}

/// Evaluate the probe's acceleration response along scalar constraint row `target`.
#[inline]
fn eval_probe_row_response(
    state: &ArticulationState,
    a_buf: &[SpatialVec],
    target: &ScalarRow,
) -> f64 {
    let link_resp = |idx: usize, r_world: [f64; 3]| -> f64 {
        let a_sp = a_buf[idx];
        let rot = state.ws.link_poses[idx].rot;
        let alpha = rot.rotate_vec([a_sp[0], a_sp[1], a_sp[2]]);
        if target.is_angular {
            dot3(alpha, target.dir)
        } else {
            let a_lin = rot.rotate_vec([a_sp[3], a_sp[4], a_sp[5]]);
            let a_pt = add3(a_lin, cross3(alpha, r_world));
            dot3(a_pt, target.dir)
        }
    };
    let ra = link_resp(target.link_a, target.r_a);
    let rb = target.link_b.map_or(0.0, |b| link_resp(b, target.r_b));
    ra - rb
}

/// Dense Cholesky $L L^\top$ solve for small symmetric positive definite Delassus system $G x = b$.
fn solve_spd_cholesky(g: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = g[i * m + j];
            for k in 0..j {
                sum -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                l[i * m + j] = sum.max(1e-12).sqrt();
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    let mut y = vec![0.0f64; m];
    for i in 0..m {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * m + k] * y[k];
        }
        y[i] = s / l[i * m + i];
    }
    let mut x = vec![0.0f64; m];
    for i in (0..m).rev() {
        let mut s = y[i];
        for k in (i + 1)..m {
            s -= l[k * m + i] * x[k];
        }
        x[i] = if s.is_finite() { s / l[i * m + i] } else { 0.0 };
    }
    x
}

/// Enforce all bilateral [`LoopClosureConstraint`]s on `state` after the unconstrained ABA pass
/// by solving the exact operational-space Delassus KKT system and superposing the resulting
/// constraint accelerations onto `ws.qdd`, `ws.a`, and `ws.link_world_accels`.
pub(super) fn solve_loop_kkt(state: &mut ArticulationState, dt: f64) {
    if state.loop_constraints.is_empty() {
        return;
    }
    let n_links = state.skeleton.joints.len();
    let n_dof = state.q.len();
    if n_links == 0 || n_dof == 0 {
        return;
    }

    // Critically damped default Baumgarte stabilization: beta = 0.25 -> kp = (beta/dt)^2, kd = 2*beta/dt.
    let default_beta = 0.25;
    let default_kp = (default_beta / dt) * (default_beta / dt);
    let default_kd = 2.0 * default_beta / dt;

    let mut rows = Vec::with_capacity(state.loop_constraints.len() * 3);
    for c in &state.loop_constraints {
        let kp = if c.baumgarte_kp > 0.0 {
            c.baumgarte_kp
        } else {
            default_kp
        };
        let kd = if c.baumgarte_kd > 0.0 {
            c.baumgarte_kd
        } else {
            default_kd
        };
        let reg = c.compliance.max(0.0) / (dt * dt) + 1e-8;
        match c.kind {
            LoopConstraintKind::Ball {
                link_a,
                local_a,
                link_b,
                local_b,
            } => {
                if link_a >= n_links || link_b.is_some_and(|b| b >= n_links) {
                    continue;
                }
                let (pa, ra, va, aa) = point_kinematics(state, Some(link_a), local_a);
                let (pb, rb, vb, ab) = point_kinematics(state, link_b, local_b);
                let dp = sub3(pa, pb);
                let dv = sub3(va, vb);
                let da = sub3(aa, ab);
                let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                for k in 0..3 {
                    rows.push(ScalarRow {
                        link_a,
                        r_a: ra,
                        link_b,
                        r_b: rb,
                        dir: axes[k],
                        is_angular: false,
                        phi: dp[k],
                        phi_dot: dv[k],
                        phi_ddot_free: da[k],
                        reg,
                        kp,
                        kd,
                    });
                }
            }
            LoopConstraintKind::Distance {
                link_a,
                local_a,
                link_b,
                local_b,
                rest_length,
            } => {
                if link_a >= n_links || link_b.is_some_and(|b| b >= n_links) {
                    continue;
                }
                let (pa, ra, va, aa) = point_kinematics(state, Some(link_a), local_a);
                let (pb, rb, vb, ab) = point_kinematics(state, link_b, local_b);
                let diff = sub3(pa, pb);
                let d = len3(diff);
                if d <= 1e-9 {
                    continue;
                }
                let u = mul3(diff, 1.0 / d);
                let v_rel = sub3(va, vb);
                let vn = dot3(v_rel, u);
                let v_perp = sub3(v_rel, mul3(u, vn));
                let centripetal = dot3(v_perp, v_perp) / d;
                rows.push(ScalarRow {
                    link_a,
                    r_a: ra,
                    link_b,
                    r_b: rb,
                    dir: u,
                    is_angular: false,
                    phi: d - rest_length,
                    phi_dot: vn,
                    phi_ddot_free: dot3(sub3(aa, ab), u) + centripetal,
                    reg,
                    kp,
                    kd,
                });
            }
            LoopConstraintKind::Weld {
                link_a,
                local_a,
                link_b,
                local_b,
            } => {
                if link_a >= n_links || link_b.is_some_and(|b| b >= n_links) {
                    continue;
                }
                let (pa, ra, va, aa) = point_kinematics(state, Some(link_a), local_a.trans);
                let (pb, rb, vb, ab) = point_kinematics(state, link_b, local_b.trans);
                let dp = sub3(pa, pb);
                let dv = sub3(va, vb);
                let da = sub3(aa, ab);
                let xa = state.ws.link_poses[link_a].compose(&local_a);
                let xb = match link_b {
                    Some(b) => state.ws.link_poses[b].compose(&local_b),
                    None => local_b,
                };
                let rot_err = (xa.rot * xb.rot.inverse()).normalized().log();
                let wa = state.ws.link_twists[link_a].omega;
                let wb = link_b.map_or([0.0; 3], |b| state.ws.link_twists[b].omega);
                let (_, alpha_a) = link_world_accel_and_alpha(state, link_a);
                let (_, alpha_b) = link_b.map_or(([0.0; 3], [0.0; 3]), |b| {
                    link_world_accel_and_alpha(state, b)
                });
                let dw = sub3(wa, wb);
                let dalpha = sub3(alpha_a, alpha_b);
                let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
                for k in 0..3 {
                    rows.push(ScalarRow {
                        link_a,
                        r_a: ra,
                        link_b,
                        r_b: rb,
                        dir: axes[k],
                        is_angular: false,
                        phi: dp[k],
                        phi_dot: dv[k],
                        phi_ddot_free: da[k],
                        reg,
                        kp,
                        kd,
                    });
                }
                for k in 0..3 {
                    rows.push(ScalarRow {
                        link_a,
                        r_a: ra,
                        link_b,
                        r_b: rb,
                        dir: axes[k],
                        is_angular: true,
                        phi: rot_err[k],
                        phi_dot: dw[k],
                        phi_ddot_free: dalpha[k],
                        reg,
                        kp,
                        kd,
                    });
                }
            }
        }
    }

    let m = rows.len();
    if m == 0 {
        return;
    }

    // Build operational-space Delassus matrix G = J M^{-1} J^T + diag(reg) via m lightweight probes.
    let mut g_mat = vec![0.0f64; m * m];
    let mut probe_dqdds = vec![vec![0.0f64; n_dof]; m];
    let mut probe_as = vec![vec![[0.0f64; 6]; n_links]; m];
    let mut pa_buf = vec![[0.0f64; 6]; n_links];
    let mut u_rhs_buf = vec![[0.0f64; 3]; n_links];

    for j in 0..m {
        run_aba_unit_probe(
            state,
            &rows[j],
            &mut pa_buf,
            &mut u_rhs_buf,
            &mut probe_as[j],
            &mut probe_dqdds[j],
        );
        for i in 0..m {
            g_mat[i * m + j] = eval_probe_row_response(state, &probe_as[j], &rows[i]);
        }
    }
    // Symmetrize & add regularization.
    for i in 0..m {
        g_mat[i * m + i] = g_mat[i * m + i].max(0.0) + rows[i].reg;
        for j in (i + 1)..m {
            let avg = 0.5 * (g_mat[i * m + j] + g_mat[j * m + i]);
            g_mat[i * m + j] = avg;
            g_mat[j * m + i] = avg;
        }
    }

    let rhs: Vec<f64> = rows
        .iter()
        .map(|r| -r.phi_ddot_free - r.kp * r.phi - r.kd * r.phi_dot)
        .collect();
    let lambda = solve_spd_cholesky(&g_mat, &rhs, m);

    // Exact linear superposition of KKT constraint accelerations onto qdd, a, and link_world_accels.
    for j in 0..m {
        let lam = lambda[j];
        if !lam.is_finite() || lam == 0.0 {
            continue;
        }
        for d in 0..n_dof {
            state.ws.qdd[d] += lam * probe_dqdds[j][d];
        }
        for i in 0..n_links {
            let da = probe_as[j][i];
            for k in 0..6 {
                state.ws.a[i][k] += lam * da[k];
            }
            let da_lin_w = state.ws.link_poses[i].rot.rotate_vec([da[3], da[4], da[5]]);
            state.ws.link_world_accels[i] =
                add3(state.ws.link_world_accels[i], mul3(da_lin_w, lam));
        }
    }
}
