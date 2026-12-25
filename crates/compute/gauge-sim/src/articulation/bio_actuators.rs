//! Biomechanical & robotics actuation (spatial cable tendons, Hill-type musculotendon units,
//! implicit PD / reflected-armature diagonal stabilization), 6-DOF `Free` & 3-DOF `Planar` ABA
//! algebra, and non-adjacent link-link self-collision for [`super::ArticulationState`].

use gauge_geom::lie::{Quat, Se3};
use gauge_geom::skel::JointType;

use super::hydroelastic;
use super::{
    add6, dot6, invert_3x3, joint_subspace_1dof, mat3_vec, mat6_vec, scale6, ArticulationConfig,
    ArticulationContactPatch, ArticulationState, JointActuator, SpatialMat, SpatialVec,
};

/// Attachment point of a cable tendon or Hill muscle fixed in one link's local frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TendonWaypoint {
    pub link_index: usize,
    pub local_pos: [f64; 3],
}

/// Spatial unilateral cable / tendon routed across multiple link waypoints.
///
/// Computes exact total cable length $L = \sum \|p_{k+1} - p_k\|$ and rate $\dot{L}$, evaluates
/// unilateral tension $T = \max(0, T_{\text{active}} + k_s \max(0, L - L_0) + k_d \dot{L})$,
/// and injects exact $J^\top T$ equal-and-opposite spatial wrenches onto every routed link.
#[derive(Clone, Debug, PartialEq)]
pub struct TendonSpec {
    pub name: String,
    pub waypoints: Vec<TendonWaypoint>,
    pub rest_length: f64,
    pub stiffness: f64,
    pub damping: f64,
    /// Active pull tension $T_{\text{active}} \ge 0$ (N).
    pub tension: f64,
}

impl TendonSpec {
    /// Measure current world cable length $L$ and elongation rate $\dot{L}$.
    pub fn length_and_rate(&self, state: &ArticulationState) -> (f64, f64) {
        measure_waypoint_path(&self.waypoints, state)
    }

    /// Evaluate current scalar unilateral cable tension $T \ge 0$.
    pub fn current_tension(&self, state: &ArticulationState) -> f64 {
        let (len, rate) = self.length_and_rate(state);
        let stretch = (len - self.rest_length).max(0.0);
        (self.tension.max(0.0) + self.stiffness.max(0.0) * stretch + self.damping.max(0.0) * rate)
            .max(0.0)
    }
}

/// Hill-type musculotendon actuator with Zajac/Millard activation ODE, Gaussian active
/// force-length curve, concentric/eccentric force-velocity curve, and passive elasticity.
#[derive(Clone, Debug, PartialEq)]
pub struct HillMuscleSpec {
    pub name: String,
    pub waypoints: Vec<TendonWaypoint>,
    /// Optimal fiber length $L_{\text{opt}} > 0$ (m).
    pub optimal_fiber_len: f64,
    /// Maximum isometric muscle force $F_{\max} > 0$ (N).
    pub max_isometric_force: f64,
    /// Maximum normalized shortening speed $v_{\max}$ (optimal lengths / s, typically 8–12).
    pub max_contraction_vel: f64,
    /// Passive parallel elastic stiffness multiplier $k_{\text{pe}} \ge 0$.
    pub passive_stiffness: f64,
    /// Activation time constant $\tau_{\text{act}}$ (s, typically 0.015).
    pub tau_act: f64,
    /// Deactivation time constant $\tau_{\text{deact}}$ (s, typically 0.040).
    pub tau_deact: f64,
    /// Neural excitation input $u \in [0, 1]$.
    pub excitation: f64,
    /// Current muscle activation state $a \in [0, 1]$.
    pub activation: f64,
}

impl HillMuscleSpec {
    /// Construct a Hill-type muscle with standard mammalian time constants and curves.
    pub fn new(
        name: impl Into<String>,
        waypoints: Vec<TendonWaypoint>,
        optimal_fiber_len: f64,
        max_isometric_force: f64,
    ) -> Self {
        Self {
            name: name.into(),
            waypoints,
            optimal_fiber_len: optimal_fiber_len.max(1e-4),
            max_isometric_force: max_isometric_force.max(0.0),
            max_contraction_vel: 10.0,
            passive_stiffness: 0.4,
            tau_act: 0.015,
            tau_deact: 0.040,
            excitation: 0.0,
            activation: 0.0,
        }
    }

    /// Advance neural activation $a \in [0, 1]$ by `dt` via unconditionally stable semi-implicit step.
    pub fn step_activation(&mut self, dt: f64) {
        let u = self.excitation.clamp(0.0, 1.0);
        let a = self.activation.clamp(0.0, 1.0);
        let tau = if u > a {
            self.tau_act.max(1e-4) * (0.5 + 1.5 * a)
        } else {
            self.tau_deact.max(1e-4) / (0.5 + 1.5 * a)
        };
        let alpha = (dt / (tau + dt)).clamp(0.0, 1.0);
        self.activation = (a + alpha * (u - a)).clamp(0.0, 1.0);
    }

    /// Evaluate active + passive Hill musculotendon force $F \ge 0$ (N).
    pub fn evaluate_force(&self, state: &ArticulationState) -> f64 {
        let (len, rate) = measure_waypoint_path(&self.waypoints, state);
        let l_opt = self.optimal_fiber_len.max(1e-4);
        let l_norm = len / l_opt;
        let v_max = self.max_contraction_vel.max(1e-3);
        let v_norm = (rate / (l_opt * v_max)).clamp(-1.0, 2.0);
        let f_l = (-(l_norm - 1.0) * (l_norm - 1.0) / 0.45).exp();
        let f_v = if v_norm < 0.0 {
            ((1.0 + v_norm) / (1.0 - v_norm / 0.25)).clamp(0.0, 1.0)
        } else {
            (1.8 - 0.8 * (1.0 - v_norm) / (1.0 + 7.56 * v_norm / 0.25)).clamp(1.0, 1.8)
        };
        let stretch = (l_norm - 1.0).max(0.0);
        let f_pe = self.passive_stiffness.max(0.0) * stretch * stretch;
        let a = self.activation.clamp(0.0, 1.0);
        (self.max_isometric_force.max(0.0) * (a * f_l * f_v + f_pe)).max(0.0)
    }
}

fn waypoint_world_pos_vel(
    wp: TendonWaypoint,
    state: &ArticulationState,
) -> Option<([f64; 3], [f64; 3])> {
    let pose = *state.ws.link_poses.get(wp.link_index)?;
    let twist = *state.ws.link_twists.get(wp.link_index)?;
    let p_w = pose.apply_point(wp.local_pos);
    let r = sub3(p_w, pose.trans);
    let v_w = add3(twist.v, cross3(twist.omega, r));
    Some((p_w, v_w))
}

fn measure_waypoint_path(waypoints: &[TendonWaypoint], state: &ArticulationState) -> (f64, f64) {
    if waypoints.len() < 2 {
        return (0.0, 0.0);
    }
    let mut len = 0.0;
    let mut rate = 0.0;
    for pair in waypoints.windows(2) {
        let (Some((p0, v0)), Some((p1, v1))) = (
            waypoint_world_pos_vel(pair[0], state),
            waypoint_world_pos_vel(pair[1], state),
        ) else {
            continue;
        };
        let d = sub3(p1, p0);
        let seg = dot3(d, d).sqrt();
        if seg > 1e-12 {
            let u = mul3(d, 1.0 / seg);
            len += seg;
            rate += dot3(u, sub3(v1, v0));
        }
    }
    (len, rate)
}

fn inject_cable_tension_wrenches(
    waypoints: &[TendonWaypoint],
    tension: f64,
    link_poses: &[Se3],
    wrenches_world: &mut [SpatialVec],
) {
    if !(tension.is_finite() && tension > 0.0) || waypoints.len() < 2 {
        return;
    }
    for pair in waypoints.windows(2) {
        let (li0, li1) = (pair[0].link_index, pair[1].link_index);
        if li0 >= link_poses.len() || li1 >= link_poses.len() || li0 == li1 {
            continue;
        }
        let p0 = link_poses[li0].apply_point(pair[0].local_pos);
        let p1 = link_poses[li1].apply_point(pair[1].local_pos);
        let d = sub3(p1, p0);
        let seg = dot3(d, d).sqrt();
        if seg <= 1e-12 {
            continue;
        }
        let f0 = mul3(d, tension / seg);
        let f1 = mul3(f0, -1.0);
        let t0 = cross3(sub3(p0, link_poses[li0].trans), f0);
        let t1 = cross3(sub3(p1, link_poses[li1].trans), f1);
        for k in 0..3 {
            wrenches_world[li0][k] += t0[k];
            wrenches_world[li0][k + 3] += f0[k];
            wrenches_world[li1][k] += t1[k];
            wrenches_world[li1][k + 3] += f1[k];
        }
    }
}

/// Evaluate all active tendons and Hill muscles (stepping muscle activation by `dt`) and inject
/// exact $J^\top f$ world spatial wrenches into `wrenches_world`.
pub(super) fn apply_tendons_and_muscles(
    state: &mut ArticulationState,
    dt: f64,
    wrenches_world: &mut [SpatialVec],
) {
    for tendon in &state.tendons {
        let t = tendon.current_tension(state);
        inject_cable_tension_wrenches(&tendon.waypoints, t, &state.ws.link_poses, wrenches_world);
    }
    for m in &mut state.muscles {
        m.step_activation(dt);
    }
    for m in &state.muscles {
        let f = m.evaluate_force(state);
        inject_cable_tension_wrenches(&m.waypoints, f, &state.ws.link_poses, wrenches_world);
    }
}

/// Reflected rotor armature + implicit PD diagonal stabilization term added to ABA $D_i$:
/// $D_{\text{imp}} = I_{\text{arm}} g^2 + \mathbb{1}_{\text{implicit}}(\Delta t k_d + \Delta t^2 k_p)$.
#[inline]
pub(super) fn dof_implicit_diag(act: &JointActuator, dt: f64) -> f64 {
    let g = if act.gear_ratio.is_finite() && act.gear_ratio.abs() > 1e-12 {
        act.gear_ratio
    } else {
        1.0
    };
    let arm = act.armature.max(0.0) * g * g;
    if act.implicit_pd && dt > 0.0 {
        arm + dt * act.kd.max(0.0) + dt * dt * act.kp.max(0.0)
    } else {
        arm
    }
}

/// 3-column motion subspace $S \in \mathbb{R}^{6 \times 3}$ for [`JointType::Planar`] in child frame:
/// `[n, 0]`, `[0, e1]`, `[0, e2]` where `(n, e1, e2) = JointType::planar_basis(normal)`.
#[inline]
pub(super) fn planar_subspace(normal: [f64; 3]) -> [SpatialVec; 3] {
    let (n, e1, e2) = JointType::planar_basis(normal);
    [
        [n[0], n[1], n[2], 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, e1[0], e1[1], e1[2]],
        [0.0, 0.0, 0.0, e2[0], e2[1], e2[2]],
    ]
}

/// Symmetric 6×6 SPD matrix inverse via Cholesky factorization $A = L L^\top$ (with small floor
/// fallback to diagonal inverse if degenerate).
pub(super) fn invert_6x6_spd(a: SpatialMat) -> SpatialMat {
    let mut l = [[0.0f64; 6]; 6];
    let mut ok = true;
    for i in 0..6 {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i][j] + a[j][i]);
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-14 {
                    ok = false;
                    break;
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
        if !ok {
            break;
        }
    }
    if !ok {
        let mut diag = [[0.0; 6]; 6];
        for i in 0..6 {
            let d = a[i][i].abs().max(1e-9);
            diag[i][i] = 1.0 / d;
        }
        return diag;
    }
    let mut inv = [[0.0f64; 6]; 6];
    for col in 0..6 {
        let mut y = [0.0f64; 6];
        for i in 0..6 {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for k in 0..i {
                sum -= l[i][k] * y[k];
            }
            y[i] = sum / l[i][i];
        }
        for i in (0..6).rev() {
            let mut sum = y[i];
            for k in (i + 1)..6 {
                sum -= l[k][i] * inv[k][col];
            }
            inv[i][col] = sum / l[i][i];
        }
    }
    inv
}

/// ABA Pass-2 projection for a general 3-DOF subspace `s_cols` (shared by `Spherical` & `Planar`).
pub(super) fn aba_pass2_3dof(
    ws: &mut super::ArticulationWorkspace,
    i: usize,
    off: usize,
    s_cols: [SpatialVec; 3],
    d_imp: [f64; 3],
) -> (SpatialMat, SpatialVec) {
    let (ia_i, pa_i, c_i) = (ws.ia[i], ws.pa[i], ws.c[i]);
    let mut u_cols = [[0.0; 6]; 3];
    let mut d_mat = [[0.0; 3]; 3];
    let mut u_rhs = [0.0; 3];
    for k in 0..3 {
        u_cols[k] = mat6_vec(&ia_i, s_cols[k]);
        u_rhs[k] = ws.tau_total[off + k] - dot6(s_cols[k], pa_i);
    }
    for r in 0..3 {
        for c in 0..3 {
            d_mat[r][c] = dot6(s_cols[r], u_cols[c]);
        }
        d_mat[r][r] += d_imp[r].max(0.0) + 1e-9;
    }
    let d_inv = invert_3x3(d_mat);
    ws.u_cols[i] = u_cols;
    ws.d_inv[i] = d_inv;
    ws.u_rhs[i] = u_rhs;

    let mut w_mat = [[0.0; 3]; 6];
    for r in 0..6 {
        for c in 0..3 {
            w_mat[r][c] = u_cols[0][r] * d_inv[0][c]
                + u_cols[1][r] * d_inv[1][c]
                + u_cols[2][r] * d_inv[2][c];
        }
    }
    let mut i_a = ia_i;
    for r in 0..6 {
        for col in 0..6 {
            i_a[r][col] -= w_mat[r][0] * u_cols[0][col]
                + w_mat[r][1] * u_cols[1][col]
                + w_mat[r][2] * u_cols[2][col];
        }
    }
    let ia_c = mat6_vec(&i_a, c_i);
    let mut p_a = add6(pa_i, ia_c);
    for r in 0..6 {
        p_a[r] += w_mat[r][0] * u_rhs[0] + w_mat[r][1] * u_rhs[1] + w_mat[r][2] * u_rhs[2];
    }
    (i_a, p_a)
}

/// ABA Pass-2 projection for a 6-DOF `JointType::Free` floating base ($S = I_6$).
pub(super) fn aba_pass2_free6(
    ws: &mut super::ArticulationWorkspace,
    i: usize,
    off: usize,
    d_imp: [f64; 6],
) -> (SpatialMat, SpatialVec) {
    let (ia_i, pa_i, c_i) = (ws.ia[i], ws.pa[i], ws.c[i]);
    let mut d_mat = ia_i;
    let mut u_rhs = [0.0; 6];
    for k in 0..6 {
        d_mat[k][k] += d_imp[k].max(0.0) + 1e-9;
        u_rhs[k] = ws.tau_total[off + k] - pa_i[k];
    }
    let d_inv = invert_6x6_spd(d_mat);
    ws.d_inv6[i] = d_inv;
    ws.u_rhs6[i] = u_rhs;

    let mut w = [[0.0; 6]; 6];
    for r in 0..6 {
        for c in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += ia_i[r][k] * d_inv[k][c];
            }
            w[r][c] = s;
        }
    }
    let mut i_a = ia_i;
    for r in 0..6 {
        for c in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += w[r][k] * ia_i[k][c];
            }
            i_a[r][c] -= s;
        }
    }
    let ia_c = mat6_vec(&i_a, c_i);
    let wu = mat6_vec(&w, u_rhs);
    (i_a, add6(add6(pa_i, ia_c), wu))
}

/// ABA Pass-3 resolution for 3-DOF `Planar` joint.
pub(super) fn aba_pass3_planar(
    ws: &mut super::ArticulationWorkspace,
    i: usize,
    off: usize,
    normal: [f64; 3],
    a_prime: SpatialVec,
) -> SpatialVec {
    let s_cols = planar_subspace(normal);
    let mut rhs = [0.0; 3];
    for k in 0..3 {
        rhs[k] = ws.u_rhs[i][k] - dot6(ws.u_cols[i][k], a_prime);
    }
    let qdd = mat3_vec(ws.d_inv[i], rhs);
    let mut a_out = a_prime;
    for k in 0..3 {
        let val = if qdd[k].is_finite() { qdd[k] } else { 0.0 };
        ws.qdd[off + k] = val;
        a_out = add6(a_out, scale6(s_cols[k], val));
    }
    a_out
}

/// ABA Pass-3 resolution for 6-DOF `Free` joint.
pub(super) fn aba_pass3_free6(
    ws: &mut super::ArticulationWorkspace,
    i: usize,
    off: usize,
    a_prime: SpatialVec,
) -> SpatialVec {
    let ia_ap = mat6_vec(&ws.ia[i], a_prime);
    let mut rhs = [0.0; 6];
    for k in 0..6 {
        rhs[k] = ws.u_rhs6[i][k] - ia_ap[k];
    }
    let qdd = mat6_vec(&ws.d_inv6[i], rhs);
    let mut a_out = a_prime;
    for k in 0..6 {
        let val = if qdd[k].is_finite() { qdd[k] } else { 0.0 };
        ws.qdd[off + k] = val;
        a_out[k] += val;
    }
    a_out
}

/// Lie-group semi-implicit integration for `Planar` (3-DOF) and `Free` (6-DOF) joints.
pub(super) fn integrate_planar_or_free(
    jt: JointType,
    dt: f64,
    q: &mut [f64],
    qd: &mut [f64],
    qdd: &[f64],
) {
    match jt {
        JointType::Planar { .. } => {
            for k in 0..3 {
                qd[k] += dt * qdd[k];
            }
            let theta = q[0] + dt * qd[0];
            let (s, c) = q[0].sin_cos();
            let vx_p = c * qd[1] - s * qd[2];
            let vy_p = s * qd[1] + c * qd[2];
            q[0] = theta;
            q[1] += dt * vx_p;
            q[2] += dt * vy_p;
        }
        JointType::Free => {
            for k in 0..6 {
                qd[k] += dt * qdd[k];
            }
            let r_cur = Quat::exp([q[0], q[1], q[2]]);
            let v_parent = r_cur.rotate_vec([qd[3], qd[4], qd[5]]);
            let r_next = (r_cur * Quat::exp([dt * qd[0], dt * qd[1], dt * qd[2]])).normalized();
            let w_next = r_next.log();
            q[0] = w_next[0];
            q[1] = w_next[1];
            q[2] = w_next[2];
            q[3] += dt * v_parent[0];
            q[4] += dt * v_parent[1];
            q[5] += dt * v_parent[2];
        }
        _ => {}
    }
}

/// Non-adjacent link-link self-collision force accumulation across all colliders (`collider` +
/// `extra_colliders`) when `config.enable_self_collision = true`.
pub(super) fn accumulate_self_collisions(
    skeleton: &gauge_geom::skel::Skeleton,
    config: &ArticulationConfig,
    link_poses: &[Se3],
    link_twists: &[gauge_geom::lie::Twist],
    wrenches_world: &mut [SpatialVec],
    contacts_out: &mut Vec<ArticulationContactPatch>,
) {
    if !config.enable_self_collision {
        return;
    }
    let n = skeleton.joints.len();
    for i in 0..n {
        for j in (i + 1)..n {
            if skeleton.joints[i].parent == Some(j) || skeleton.joints[j].parent == Some(i) {
                continue;
            }
            let (pose_i, pose_j) = (link_poses[i], link_poses[j]);
            let (tw_i, tw_j) = (link_twists[i], link_twists[j]);
            for col_i in skeleton.joints[i].all_colliders() {
                let (pts_i, cnt_i, r_i) =
                    hydroelastic::link_contact_spheres(&col_i, pose_i.compose(&col_i.local_pose));
                for col_j in skeleton.joints[j].all_colliders() {
                    let (pts_j, cnt_j, r_j) = hydroelastic::link_contact_spheres(
                        &col_j,
                        pose_j.compose(&col_j.local_pose),
                    );
                    let r_sum = r_i + r_j;
                    let mu = 0.5 * (col_i.friction + col_j.friction).max(0.0);
                    for &pi in &pts_i[..cnt_i] {
                        for &pj in &pts_j[..cnt_j] {
                            let d = sub3(pi, pj);
                            let dist = dot3(d, d).sqrt();
                            if dist >= r_sum {
                                continue;
                            }
                            let normal = if dist > 1e-12 {
                                mul3(d, 1.0 / dist)
                            } else {
                                [0.0, 1.0, 0.0]
                            };
                            let pen = r_sum - dist;
                            let contact_pt = add3(pj, mul3(normal, r_j - 0.5 * pen));
                            let v_i =
                                add3(tw_i.v, cross3(tw_i.omega, sub3(contact_pt, pose_i.trans)));
                            let v_j =
                                add3(tw_j.v, cross3(tw_j.omega, sub3(contact_pt, pose_j.trans)));
                            let (fn_v, ft_v, tors, slip) = hydroelastic::eval_link_contact_forces(
                                config,
                                hydroelastic::ContactEvalInput {
                                    radius: r_i.min(r_j),
                                    contact_pt,
                                    normal,
                                    penetration: pen,
                                    v_rel: sub3(v_i, v_j),
                                    omega_rel: sub3(tw_i.omega, tw_j.omega),
                                    mu,
                                },
                            );
                            let total_f = add3(fn_v, ft_v);
                            let tau_i = add3(cross3(sub3(contact_pt, pose_i.trans), total_f), tors);
                            let tau_j = add3(
                                cross3(sub3(contact_pt, pose_j.trans), mul3(total_f, -1.0)),
                                mul3(tors, -1.0),
                            );
                            for k in 0..3 {
                                wrenches_world[i][k] += tau_i[k];
                                wrenches_world[i][k + 3] += total_f[k];
                                wrenches_world[j][k] += tau_j[k];
                                wrenches_world[j][k + 3] -= total_f[k];
                            }
                            contacts_out.push(ArticulationContactPatch {
                                link_index: i,
                                world_point: contact_pt,
                                world_normal: normal,
                                penetration: pen,
                                normal_force: fn_v,
                                friction_force: ft_v,
                                slip_speed: slip,
                            });
                        }
                    }
                }
            }
        }
    }
}

#[inline]
pub(super) fn joint_velocity_spatial(jt: JointType, qd: &[f64]) -> SpatialVec {
    let q = |k: usize| qd.get(k).copied().unwrap_or(0.0);
    match jt {
        JointType::Fixed => [0.0; 6],
        JointType::Revolute { .. } | JointType::Continuous { .. } | JointType::Prismatic { .. } => {
            scale6(joint_subspace_1dof(jt), q(0))
        }
        JointType::Spherical => [q(0), q(1), q(2), 0.0, 0.0, 0.0],
        JointType::Planar { normal } => {
            let s = planar_subspace(normal);
            add6(
                scale6(s[0], q(0)),
                add6(scale6(s[1], q(1)), scale6(s[2], q(2))),
            )
        }
        JointType::Free => [q(0), q(1), q(2), q(3), q(4), q(5)],
    }
}

#[inline]
pub(super) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(super) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(super) fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(super) fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub(super) fn normalize_or(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = len3(v);
    if l > 1e-12 && l.is_finite() {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        fallback
    }
}
