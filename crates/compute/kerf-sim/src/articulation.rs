//! Unified $O(n)$ Featherstone Articulated Body Algorithm (ABA) dynamics for robotics (URDF
//! manipulators/humanoids) and film Active Ragdolls on [`kerf_geom::skel::Skeleton`].
//!
//! Uses Featherstone's 6D spatial algebra (Featherstone 2008, *Rigid Body Dynamics Algorithms*,
//! Ch. 7) in link-local Plücker coordinates:
//! - Motion vectors $v = [\omega; v_O] \in \mathfrak{se}(3)$
//! - Force/wrench vectors $f = [\tau_O; f] \in \mathfrak{se}^*(3)$
//! - Spatial rigid-body inertia $I_i \in \mathbb{R}^{6\times 6}$ symmetric positive semidefinite
//! - Exact 3-pass $O(n)$ forward dynamics supporting `Fixed` (0-DOF), `Revolute`/`Continuous`/
//!   `Prismatic` (1-DOF), and `Spherical` (3-DOF $SO(3)$) joints.
//!
//! All scratch buffers live in [`ArticulationWorkspace`] pre-allocated at construction so
//! [`ArticulationState::step`] performs **zero heap allocations per step**.

use kerf_geom::lie::{Quat, Se3, Twist};
use kerf_geom::skel::{JointType, LinkCollider, LinkInertia, LinkShape, Skeleton};

use crate::world::{Collider, RigidBody};

/// 6D spatial vector (`[wx, wy, wz, vx, vy, vz]` for motion, `[tx, ty, tz, fx, fy, fz]` for force).
pub type SpatialVec = [f64; 6];

/// 6×6 spatial matrix stored row-major.
pub type SpatialMat = [[f64; 6]; 6];

/// Spatial transform ${}^B X_A$ from parent frame $A$ to child frame $B$.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SpatialXform {
    /// $E = R_{\mathrm{rel}}^\top$: rotates vectors from parent $A$ into child $B$.
    e: [[f64; 3]; 3],
    /// Child origin $p$ expressed in parent frame $A$.
    p: [f64; 3],
}

impl SpatialXform {
    const IDENTITY: Self = Self {
        e: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        p: [0.0; 3],
    };

    /// Build ${}^B X_A$ from parent-to-child relative pose `x_rel` (`world_B = world_A * x_rel`).
    #[inline]
    fn from_se3_rel(x_rel: Se3) -> Self {
        let basis = x_rel.rot.to_basis();
        // `basis[k]` is child axis k expressed in parent frame (columns of R_rel).
        // Therefore E = R_rel^T has rows = basis[0], basis[1], basis[2].
        Self {
            e: [basis[0], basis[1], basis[2]],
            p: x_rel.trans,
        }
    }

    /// Apply motion transform ${}^B X_A v_A$:
    /// $\omega_B = E \omega_A$, $v_B = E (v_A - p \times \omega_A)$.
    #[inline]
    fn apply_motion(&self, v: SpatialVec) -> SpatialVec {
        let w_a = [v[0], v[1], v[2]];
        let v_a = [v[3], v[4], v[5]];
        let w_b = mat3_vec(self.e, w_a);
        let shifted = sub3(v_a, cross3(self.p, w_a));
        let v_b = mat3_vec(self.e, shifted);
        [w_b[0], w_b[1], w_b[2], v_b[0], v_b[1], v_b[2]]
    }

    /// Apply dual force transform ${}^A X_B^* f_B = ({}^B X_A)^\top f_B$:
    /// $f_A = E^\top f_B$, $\tau_A = E^\top \tau_B + p \times f_A$.
    #[inline]
    fn apply_force_dual(&self, f: SpatialVec) -> SpatialVec {
        let t_b = [f[0], f[1], f[2]];
        let f_b = [f[3], f[4], f[5]];
        let f_a = mat3_t_vec(self.e, f_b);
        let t_rot = mat3_t_vec(self.e, t_b);
        let t_a = add3(t_rot, cross3(self.p, f_a));
        [t_a[0], t_a[1], t_a[2], f_a[0], f_a[1], f_a[2]]
    }

    /// Project a 6×6 articulated inertia from child frame $B$ to parent frame $A$:
    /// $I_A = {}^A X_B^*\, I_B\, {}^B X_A$.
    #[inline]
    fn transform_inertia_to_parent(&self, ia_b: &SpatialMat) -> SpatialMat {
        // Compute columns of M = I_B * (^B X_A), then apply (^A X_B^*) to each column.
        let mut x_cols = [[0.0; 6]; 6];
        for col in 0..6 {
            let mut e_col = [0.0; 6];
            e_col[col] = 1.0;
            let x_e = self.apply_motion(e_col);
            let ix = mat6_vec(ia_b, x_e);
            x_cols[col] = self.apply_force_dual(ix);
        }
        let mut out = [[0.0; 6]; 6];
        for r in 0..6 {
            for c in 0..6 {
                out[r][c] = x_cols[c][r];
            }
        }
        // Enforce exact numerical symmetry to prevent drift over long chains.
        for r in 0..6 {
            for c in (r + 1)..6 {
                let avg = 0.5 * (out[r][c] + out[c][r]);
                out[r][c] = avg;
                out[c][r] = avg;
            }
        }
        out
    }
}

/// Spatial motion cross product $v \times m$.
#[inline]
fn spatial_cross_motion(v: SpatialVec, m: SpatialVec) -> SpatialVec {
    let w = [v[0], v[1], v[2]];
    let vl = [v[3], v[4], v[5]];
    let wm = [m[0], m[1], m[2]];
    let vm = [m[3], m[4], m[5]];
    let top = cross3(w, wm);
    let bot = add3(cross3(w, vm), cross3(vl, wm));
    [top[0], top[1], top[2], bot[0], bot[1], bot[2]]
}

/// Dual spatial force cross product $v \times^* f$.
#[inline]
fn spatial_cross_force(v: SpatialVec, f: SpatialVec) -> SpatialVec {
    let w = [v[0], v[1], v[2]];
    let vl = [v[3], v[4], v[5]];
    let tf = [f[0], f[1], f[2]];
    let fl = [f[3], f[4], f[5]];
    let top = add3(cross3(w, tf), cross3(vl, fl));
    let bot = cross3(w, fl);
    [top[0], top[1], top[2], bot[0], bot[1], bot[2]]
}

/// Build 6×6 link-frame spatial inertia matrix from [`LinkInertia`] via parallel-axis shift.
fn spatial_inertia(in_spec: &LinkInertia) -> SpatialMat {
    let m = in_spec.mass.max(0.0);
    let c = in_spec.com;
    let cx = skew3(c);
    // I_origin = I_com + m * ((c·c) I - c c^T) = I_com - m * [c]_x [c]_x
    let c2 = dot3(c, c);
    let mut out = [[0.0; 6]; 6];
    for r in 0..3 {
        for col in 0..3 {
            let delta = if r == col { 1.0 } else { 0.0 };
            out[r][col] = in_spec.inertia[r][col] + m * (c2 * delta - c[r] * c[col]);
            out[r][col + 3] = m * cx[r][col];
            out[r + 3][col] = -m * cx[r][col];
            out[r + 3][col + 3] = m * delta;
        }
    }
    out
}

/// PD + feedforward torque actuator for one generalized coordinate (serves as both robot motor
/// controller and film Active Ragdoll muscle driver).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointActuator {
    /// Proportional stiffness $k_p \ge 0$.
    pub kp: f64,
    /// Derivative damping $k_d \ge 0$.
    pub kd: f64,
    /// Target generalized position $q^*$.
    pub target_q: f64,
    /// Target generalized velocity $\dot{q}^*$.
    pub target_qd: f64,
    /// Direct feedforward torque/force $\tau_{\mathrm{ff}}$.
    pub feedforward_tau: f64,
    /// Maximum actuator effort (`<= 0` falls back to joint limit effort or unbounded).
    pub max_effort: f64,
}

impl Default for JointActuator {
    fn default() -> Self {
        Self {
            kp: 0.0,
            kd: 0.0,
            target_q: 0.0,
            target_qd: 0.0,
            feedforward_tau: 0.0,
            max_effort: 0.0,
        }
    }
}

/// Recorded link contact patch from the last step (reused by tactile & 6-axis F/T sensors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArticulationContactPatch {
    pub link_index: usize,
    pub world_point: [f64; 3],
    /// Unit contact normal pointing into the link (pushing link out of obstacle).
    pub world_normal: [f64; 3],
    pub penetration: f64,
    /// World-space normal contact force vector (N).
    pub normal_force: [f64; 3],
    /// World-space tangential friction force vector (N).
    pub friction_force: [f64; 3],
    /// Tangential slip speed at the contact point (m/s).
    pub slip_speed: f64,
}

/// Contact & joint-limit tuning parameters for [`ArticulationState`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArticulationConfig {
    pub gravity: [f64; 3],
    /// Contact penalty stiffness (N/m).
    pub contact_stiffness: f64,
    /// Contact penalty normal damping (N·s/m).
    pub contact_damping: f64,
    /// Joint-limit penalty stiffness (N·m/rad or N/m).
    pub limit_stiffness: f64,
    /// Joint-limit penalty damping.
    pub limit_damping: f64,
    /// Default Coulomb friction when obstacle does not specify one.
    pub default_friction: f64,
    /// Global viscous damping added to every DOF for numerical stability.
    pub global_damping: f64,
}

impl Default for ArticulationConfig {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            contact_stiffness: 15_000.0,
            contact_damping: 250.0,
            limit_stiffness: 2_000.0,
            limit_damping: 50.0,
            default_friction: 0.6,
            global_damping: 0.0,
        }
    }
}

/// Pre-allocated ABA scratch buffers guaranteeing **zero heap allocations per step**.
#[derive(Clone, Debug)]
struct ArticulationWorkspace {
    dof_offsets: Vec<usize>,
    link_inertias: Vec<SpatialMat>,
    x_parent: Vec<SpatialXform>,
    v: Vec<SpatialVec>,
    c: Vec<SpatialVec>,
    ia: Vec<SpatialMat>,
    pa: Vec<SpatialVec>,
    /// Up to 3 columns of $U_i = I_i^A S_i$ per link.
    u_cols: Vec<[SpatialVec; 3]>,
    /// Up to 3×3 inverse $D_i^{-1} = (S_i^\top U_i)^{-1}$ per link.
    d_inv: Vec<[[f64; 3]; 3]>,
    /// Up to 3 components of $u_i = \tau_i - S_i^\top p_i^A$ per link.
    u_rhs: Vec<[f64; 3]>,
    a: Vec<SpatialVec>,
    /// External spatial wrenches in world-frame link origin converted to link frame before ABA.
    ext_wrenches_link: Vec<SpatialVec>,
    /// User-supplied external world-space wrenches `[tx, ty, tz, fx, fy, fz]` at link origin.
    user_ext_wrenches_world: Vec<SpatialVec>,
    tau_total: Vec<f64>,
    qdd: Vec<f64>,
    link_poses: Vec<Se3>,
    link_twists: Vec<Twist>,
    link_world_accels: Vec<[f64; 3]>,
    contacts: Vec<ArticulationContactPatch>,
}

impl ArticulationWorkspace {
    fn new(skel: &Skeleton) -> Self {
        let n_links = skel.joints.len();
        let n_dof = skel.dof_count();
        let mut dof_offsets = Vec::with_capacity(n_links);
        let mut off = 0usize;
        let mut link_inertias = Vec::with_capacity(n_links);
        for j in &skel.joints {
            dof_offsets.push(off);
            off += j.joint_type.dof_count();
            link_inertias.push(spatial_inertia(&j.inertia));
        }
        Self {
            dof_offsets,
            link_inertias,
            x_parent: vec![SpatialXform::IDENTITY; n_links],
            v: vec![[0.0; 6]; n_links],
            c: vec![[0.0; 6]; n_links],
            ia: vec![[[0.0; 6]; 6]; n_links],
            pa: vec![[0.0; 6]; n_links],
            u_cols: vec![[[0.0; 6]; 3]; n_links],
            d_inv: vec![[[0.0; 3]; 3]; n_links],
            u_rhs: vec![[0.0; 3]; n_links],
            a: vec![[0.0; 6]; n_links],
            ext_wrenches_link: vec![[0.0; 6]; n_links],
            user_ext_wrenches_world: vec![[0.0; 6]; n_links],
            tau_total: vec![0.0; n_dof],
            qdd: vec![0.0; n_dof],
            link_poses: vec![Se3::IDENTITY; n_links],
            link_twists: vec![Twist::ZERO; n_links],
            link_world_accels: vec![[0.0; 3]; n_links],
            contacts: Vec::with_capacity(n_links.saturating_mul(4).max(16)),
        }
    }
}

/// Live dynamical state of an articulated robot or Active Ragdoll chain.
#[derive(Clone, Debug)]
pub struct ArticulationState {
    pub skeleton: Skeleton,
    pub config: ArticulationConfig,
    /// Generalized joint coordinates `q` (length = `skeleton.dof_count()`).
    pub q: Vec<f64>,
    /// Generalized joint velocities `qd` (length = `skeleton.dof_count()`).
    pub qd: Vec<f64>,
    /// Per-DOF PD/torque actuators (length = `skeleton.dof_count()`).
    pub actuators: Vec<JointActuator>,
    /// World-space base frame transform (allows placing or mounting the robot anywhere in world).
    pub base_pose: Se3,
    ws: ArticulationWorkspace,
}

impl ArticulationState {
    /// Construct a zero-velocity articulation state at rest pose (`q = 0`, `qd = 0`).
    pub fn new(skeleton: Skeleton, config: ArticulationConfig) -> Self {
        let n_dof = skeleton.dof_count();
        let ws = ArticulationWorkspace::new(&skeleton);
        let mut state = Self {
            skeleton,
            config,
            q: vec![0.0; n_dof],
            qd: vec![0.0; n_dof],
            actuators: vec![JointActuator::default(); n_dof],
            base_pose: Se3::IDENTITY,
            ws,
        };
        state.refresh_kinematics();
        state
    }

    /// World-space poses of all links from the latest step or [`Self::refresh_kinematics`].
    #[inline]
    pub fn link_poses(&self) -> &[Se3] {
        &self.ws.link_poses
    }

    /// World-space twists `(omega_world, v_origin_world)` of all links.
    #[inline]
    pub fn link_twists(&self) -> &[Twist] {
        &self.ws.link_twists
    }

    /// World-space linear accelerations of link origins from the latest ABA pass (for IMU sensors).
    #[inline]
    pub fn link_world_accelerations(&self) -> &[[f64; 3]] {
        &self.ws.link_world_accels
    }

    /// Recorded contact patches from the latest step (for tactile & 6-axis F/T sensors).
    #[inline]
    pub fn contacts(&self) -> &[ArticulationContactPatch] {
        &self.ws.contacts
    }

    /// Last computed generalized accelerations $\ddot{q}$.
    #[inline]
    pub fn qdd(&self) -> &[f64] {
        &self.ws.qdd
    }

    /// Clear all user-injected external wrenches (called automatically after each [`Self::step`]).
    pub fn clear_external_wrenches(&mut self) {
        self.ws.user_ext_wrenches_world.fill([0.0; 6]);
    }

    /// Accumulate a world-space force `force` applied at `world_point` onto `link_index`.
    /// Used by Phase 9A two-way multiphysics coupling (fluid/MPM/cloth/rod reaction forces).
    pub fn add_external_force_at_point(
        &mut self,
        link_index: usize,
        world_point: [f64; 3],
        world_force: [f64; 3],
    ) {
        if let (Some(slot), Some(pose)) = (
            self.ws.user_ext_wrenches_world.get_mut(link_index),
            self.ws.link_poses.get(link_index),
        ) {
            let r = sub3(world_point, pose.trans);
            let torque = cross3(r, world_force);
            slot[0] += torque[0];
            slot[1] += torque[1];
            slot[2] += torque[2];
            slot[3] += world_force[0];
            slot[4] += world_force[1];
            slot[5] += world_force[2];
        }
    }

    /// Accumulate a pure world-space wrench `[tx, ty, tz, fx, fy, fz]` at `link_index`'s origin.
    pub fn add_external_wrench_world(&mut self, link_index: usize, wrench: SpatialVec) {
        if let Some(slot) = self.ws.user_ext_wrenches_world.get_mut(link_index) {
            for k in 0..6 {
                slot[k] += wrench[k];
            }
        }
    }

    /// Configure all DOFs as Active Ragdoll / Robot PD position trackers with uniform `(kp, kd)`.
    pub fn set_pd_targets(&mut self, target_q: &[f64], kp: f64, kd: f64, max_effort: f64) {
        for (i, act) in self.actuators.iter_mut().enumerate() {
            act.target_q = target_q.get(i).copied().unwrap_or(0.0);
            act.target_qd = 0.0;
            act.kp = kp;
            act.kd = kd;
            act.max_effort = max_effort;
        }
    }

    /// Recompute world-space `link_poses` and `link_twists` from current `(q, qd)` without
    /// stepping dynamics (allocation-free).
    pub fn refresh_kinematics(&mut self) {
        let n_links = self.skeleton.joints.len();
        for i in 0..n_links {
            let j = &self.skeleton.joints[i];
            let off = self.ws.dof_offsets[i];
            let n = j.joint_type.dof_count();
            let q_slice = &self.q[off..off + n];
            let qd_slice = &self.qd[off..off + n];

            let x_j = j.joint_type.local_motion(q_slice);
            let x_rel = j.rest_local.compose(&x_j);
            self.ws.x_parent[i] = SpatialXform::from_se3_rel(x_rel);

            let world_pose = match j.parent {
                Some(p) => self.ws.link_poses[p].compose(&x_rel),
                None => self.base_pose.compose(&x_rel),
            };
            self.ws.link_poses[i] = world_pose;

            let v_j = joint_velocity_spatial(j.joint_type, qd_slice);
            let v_i = match j.parent {
                Some(p) => add6(self.ws.x_parent[i].apply_motion(self.ws.v[p]), v_j),
                None => v_j,
            };
            self.ws.v[i] = v_i;

            // Convert link-frame spatial velocity to world-frame Twist at link origin.
            let w_world = world_pose.rot.rotate_vec([v_i[0], v_i[1], v_i[2]]);
            let v_world = world_pose.rot.rotate_vec([v_i[3], v_i[4], v_i[5]]);
            self.ws.link_twists[i] = Twist::new(w_world, v_world);
        }
    }

    /// Total mechanical energy $E = T + V$ (kinetic + gravitational potential) for conservation
    /// audits.
    pub fn mechanical_energy(&self) -> f64 {
        let mut ke = 0.0;
        let mut pe = 0.0;
        let g = self.config.gravity;
        for i in 0..self.skeleton.joints.len() {
            let v_i = self.ws.v[i];
            let iv = mat6_vec(&self.ws.link_inertias[i], v_i);
            ke += 0.5 * dot6(v_i, iv);
            let in_spec = &self.skeleton.joints[i].inertia;
            if in_spec.mass > 0.0 {
                let com_world = self.ws.link_poses[i].apply_point(in_spec.com);
                pe -= in_spec.mass * dot3(g, com_world);
            }
        }
        ke + pe
    }

    /// Advance articulated dynamics by `dt > 0` using semi-implicit Euler integration on Featherstone
    /// ABA accelerations, resolving contacts with static `colliders` and dynamic `bodies`.
    ///
    /// Performs **zero heap allocations**.
    pub fn step(&mut self, dt: f64, colliders: &[Collider], bodies: &mut [RigidBody]) {
        if !(dt.is_finite() && dt > 0.0) || self.skeleton.joints.is_empty() {
            return;
        }
        self.refresh_kinematics();
        self.compute_contacts(colliders, bodies, dt);
        self.compute_actuation_and_limits();
        self.run_aba_forward_dynamics();

        // Semi-implicit (symplectic) Euler integration: qd += dt * qdd, q += dt * qd.
        let n_links = self.skeleton.joints.len();
        for i in 0..n_links {
            let j = &self.skeleton.joints[i];
            let off = self.ws.dof_offsets[i];
            match j.joint_type {
                JointType::Fixed => {}
                JointType::Revolute { .. }
                | JointType::Continuous { .. }
                | JointType::Prismatic { .. } => {
                    let mut v_next = self.qd[off] + dt * self.ws.qdd[off];
                    if let Some(lim) = j.limits
                        && lim.velocity > 0.0
                    {
                        v_next = v_next.clamp(-lim.velocity, lim.velocity);
                    }
                    let mut q_next = self.q[off] + dt * v_next;
                    if let Some(lim) = j.limits
                        && !matches!(j.joint_type, JointType::Continuous { .. })
                    {
                        if q_next < lim.lower {
                            q_next = lim.lower;
                            if v_next < 0.0 {
                                v_next = 0.0;
                            }
                        } else if q_next > lim.upper {
                            q_next = lim.upper;
                            if v_next > 0.0 {
                                v_next = 0.0;
                            }
                        }
                    }
                    self.qd[off] = v_next;
                    self.q[off] = q_next;
                }
                JointType::Spherical => {
                    for k in 0..3 {
                        self.qd[off + k] += dt * self.ws.qdd[off + k];
                    }
                    // Exact Lie-group update on SO(3): R_{n+1} = R_n * exp(dt * omega_local).
                    let r_cur = Quat::exp([self.q[off], self.q[off + 1], self.q[off + 2]]);
                    let dr = Quat::exp([
                        dt * self.qd[off],
                        dt * self.qd[off + 1],
                        dt * self.qd[off + 2],
                    ]);
                    let mut w_next = (r_cur * dr).normalized().log();
                    if let Some(lim) = j.limits {
                        let max_cone = if lim.upper > 0.0 {
                            lim.upper
                        } else if lim.lower < 0.0 {
                            lim.lower.abs()
                        } else {
                            0.0
                        };
                        if max_cone > 0.0 {
                            let ang = len3(w_next);
                            if ang > max_cone && ang > 1e-12 {
                                let axis = mul3(w_next, 1.0 / ang);
                                w_next = mul3(axis, max_cone);
                                let qd_vec = [self.qd[off], self.qd[off + 1], self.qd[off + 2]];
                                let vn = dot3(qd_vec, axis);
                                if vn > 0.0 {
                                    self.qd[off] -= axis[0] * vn;
                                    self.qd[off + 1] -= axis[1] * vn;
                                    self.qd[off + 2] -= axis[2] * vn;
                                }
                            }
                        }
                    }
                    self.q[off] = w_next[0];
                    self.q[off + 1] = w_next[1];
                    self.q[off + 2] = w_next[2];
                }
            }
        }

        self.clear_external_wrenches();
        self.refresh_kinematics();
    }

    /// Compute contact wrenches between link colliders and environment `colliders` / `bodies`.
    fn compute_contacts(&mut self, colliders: &[Collider], bodies: &mut [RigidBody], dt: f64) {
        self.ws.contacts.clear();
        let n_links = self.skeleton.joints.len();
        for i in 0..n_links {
            // Start from user-injected world-space external wrench.
            let mut wrench_world = self.ws.user_ext_wrenches_world[i];
            let pose = self.ws.link_poses[i];
            let twist = self.ws.link_twists[i];

            if let Some(link_col) = self.skeleton.joints[i].collider {
                let col_pose = pose.compose(&link_col.local_pose);
                // Extract representative contact spheres for the link shape (1 for sphere, 2 for
                // capsule endpoints, or 1 bounding sphere + local support for box).
                let (pts, count, radius) = link_contact_spheres(&link_col, col_pose);

                for &sphere_center in &pts[..count] {
                    // Static world colliders
                    for col in colliders {
                        if let Some((contact_pt, normal, pen)) =
                            sphere_vs_collider(sphere_center, radius, col, Se3::IDENTITY)
                        {
                            let v_pt =
                                add3(twist.v, cross3(twist.omega, sub3(contact_pt, pose.trans)));
                            let mu = link_col.friction.max(0.0);
                            let (fn_vec, ft_vec, slip) = penalty_contact_force(
                                normal,
                                pen,
                                v_pt,
                                self.config.contact_stiffness,
                                self.config.contact_damping,
                                mu,
                            );
                            let total_f = add3(fn_vec, ft_vec);
                            let r = sub3(contact_pt, pose.trans);
                            let tau = cross3(r, total_f);
                            wrench_world[0] += tau[0];
                            wrench_world[1] += tau[1];
                            wrench_world[2] += tau[2];
                            wrench_world[3] += total_f[0];
                            wrench_world[4] += total_f[1];
                            wrench_world[5] += total_f[2];
                            self.ws.contacts.push(ArticulationContactPatch {
                                link_index: i,
                                world_point: contact_pt,
                                world_normal: normal,
                                penetration: pen,
                                normal_force: fn_vec,
                                friction_force: ft_vec,
                                slip_speed: slip,
                            });
                        }
                    }

                    // Dynamic/static RigidBody obstacles (two-way Newton 3rd-law exchange!)
                    for body in bodies.iter_mut() {
                        if let Some((contact_pt, normal, pen)) =
                            sphere_vs_collider(sphere_center, radius, &body.collider, body.pose)
                        {
                            let v_link =
                                add3(twist.v, cross3(twist.omega, sub3(contact_pt, pose.trans)));
                            let v_body = add3(
                                body.twist.v,
                                cross3(body.twist.omega, sub3(contact_pt, body.pose.trans)),
                            );
                            let v_rel = sub3(v_link, v_body);
                            let mu = 0.5 * (link_col.friction + body.friction).max(0.0);
                            let (fn_vec, ft_vec, slip) = penalty_contact_force(
                                normal,
                                pen,
                                v_rel,
                                self.config.contact_stiffness,
                                self.config.contact_damping,
                                mu,
                            );
                            let total_f = add3(fn_vec, ft_vec);
                            let r_l = sub3(contact_pt, pose.trans);
                            let tau_l = cross3(r_l, total_f);
                            wrench_world[0] += tau_l[0];
                            wrench_world[1] += tau_l[1];
                            wrench_world[2] += tau_l[2];
                            wrench_world[3] += total_f[0];
                            wrench_world[4] += total_f[1];
                            wrench_world[5] += total_f[2];

                            // Apply equal and opposite impulse to dynamic rigid body!
                            if body.is_dynamic() {
                                let imp = mul3(total_f, -dt);
                                body.twist.v = add3(body.twist.v, mul3(imp, body.inv_mass));
                                let r_b = sub3(contact_pt, body.pose.trans);
                                let ang_imp_w = cross3(r_b, imp);
                                let ang_imp_local = body.pose.rot.inverse().rotate_vec(ang_imp_w);
                                let dw_local = [
                                    ang_imp_local[0] * body.inv_inertia[0],
                                    ang_imp_local[1] * body.inv_inertia[1],
                                    ang_imp_local[2] * body.inv_inertia[2],
                                ];
                                let dw_world = body.pose.rot.rotate_vec(dw_local);
                                body.twist.omega = add3(body.twist.omega, dw_world);
                            }

                            self.ws.contacts.push(ArticulationContactPatch {
                                link_index: i,
                                world_point: contact_pt,
                                world_normal: normal,
                                penetration: pen,
                                normal_force: fn_vec,
                                friction_force: ft_vec,
                                slip_speed: slip,
                            });
                        }
                    }
                }
            }

            // Rotate world-space wrench at link origin into link local frame for Featherstone Pass 1.
            let inv_rot = pose.rot.inverse();
            let t_local = inv_rot.rotate_vec([wrench_world[0], wrench_world[1], wrench_world[2]]);
            let f_local = inv_rot.rotate_vec([wrench_world[3], wrench_world[4], wrench_world[5]]);
            self.ws.ext_wrenches_link[i] = [
                t_local[0], t_local[1], t_local[2], f_local[0], f_local[1], f_local[2],
            ];
        }
    }

    /// Evaluate PD/torque actuators, passive viscous/Coulomb friction, and soft joint-limit
    /// restoring torques into `ws.tau_total`.
    fn compute_actuation_and_limits(&mut self) {
        let n_links = self.skeleton.joints.len();
        for i in 0..n_links {
            let j = &self.skeleton.joints[i];
            let off = self.ws.dof_offsets[i];
            let n = j.joint_type.dof_count();
            for k in 0..n {
                let idx = off + k;
                let act = self.actuators[idx];
                let q = self.q[idx];
                let qd = self.qd[idx];

                let mut tau_cmd = act.kp * (act.target_q - q)
                    + act.kd * (act.target_qd - qd)
                    + act.feedforward_tau;
                let cap = if act.max_effort > 0.0 {
                    act.max_effort
                } else if let Some(lim) = j.limits
                    && lim.effort > 0.0
                {
                    lim.effort
                } else {
                    0.0
                };
                if cap > 0.0 {
                    tau_cmd = tau_cmd.clamp(-cap, cap);
                }

                // Passive viscous damping + smooth tanh Coulomb friction.
                let mut passive = -self.config.global_damping * qd;
                if let Some(lim) = j.limits {
                    passive -= lim.damping * qd;
                    if lim.friction > 0.0 {
                        passive -= lim.friction * (qd / 0.05).tanh();
                    }
                    // Soft unilateral joint-limit penalty (for 1-DOF bounded joints).
                    if n == 1 && !matches!(j.joint_type, JointType::Continuous { .. }) {
                        if q < lim.lower {
                            passive += self.config.limit_stiffness * (lim.lower - q)
                                - self.config.limit_damping * qd.min(0.0);
                        } else if q > lim.upper {
                            passive -= self.config.limit_stiffness * (q - lim.upper)
                                + self.config.limit_damping * qd.max(0.0);
                        }
                    }
                }
                self.ws.tau_total[idx] = tau_cmd + passive;
            }
        }
    }

    /// Execute Featherstone's 3-pass $O(n)$ Articulated Body Algorithm into `ws.qdd`.
    fn run_aba_forward_dynamics(&mut self) {
        let n_links = self.skeleton.joints.len();
        let g = self.config.gravity;
        // Root base spatial acceleration = [0, -g] in base frame so gravity propagates cleanly.
        let g_base = self.base_pose.rot.inverse().rotate_vec(g);
        let a_base: SpatialVec = [0.0, 0.0, 0.0, -g_base[0], -g_base[1], -g_base[2]];

        // Pass 1 (root -> leaves): kinematics, Coriolis bias c_i, init I^A_i and p^A_i.
        for i in 0..n_links {
            let j = &self.skeleton.joints[i];
            let off = self.ws.dof_offsets[i];
            let n = j.joint_type.dof_count();
            let v_j = joint_velocity_spatial(j.joint_type, &self.qd[off..off + n]);
            let v_i = self.ws.v[i];
            self.ws.c[i] = spatial_cross_motion(v_i, v_j);
            let i_mat = self.ws.link_inertias[i];
            self.ws.ia[i] = i_mat;
            let iv = mat6_vec(&i_mat, v_i);
            let bias = spatial_cross_force(v_i, iv);
            self.ws.pa[i] = sub6(bias, self.ws.ext_wrenches_link[i]);
        }

        // Pass 2 (leaves -> root): articulated inertia & bias-force recursion.
        for i in (0..n_links).rev() {
            let j = &self.skeleton.joints[i];
            let off = self.ws.dof_offsets[i];
            let ia_i = self.ws.ia[i];
            let pa_i = self.ws.pa[i];

            let (ia_proj, pa_proj) = match j.joint_type {
                JointType::Fixed => {
                    let ia_c = mat6_vec(&ia_i, self.ws.c[i]);
                    (ia_i, add6(pa_i, ia_c))
                }
                JointType::Revolute { .. }
                | JointType::Continuous { .. }
                | JointType::Prismatic { .. } => {
                    let s = joint_subspace_1dof(j.joint_type);
                    let u_vec = mat6_vec(&ia_i, s);
                    let d = dot6(s, u_vec).max(1e-9);
                    let d_inv = 1.0 / d;
                    let u_rhs = self.ws.tau_total[off] - dot6(s, pa_i);
                    self.ws.u_cols[i][0] = u_vec;
                    self.ws.d_inv[i][0][0] = d_inv;
                    self.ws.u_rhs[i][0] = u_rhs;

                    // I^a = I^A - U * D^{-1} * U^T
                    let mut i_a = ia_i;
                    for r in 0..6 {
                        for col in 0..6 {
                            i_a[r][col] -= u_vec[r] * d_inv * u_vec[col];
                        }
                    }
                    // p^a = p^A + I^a * c + U * D^{-1} * u
                    let ia_c = mat6_vec(&i_a, self.ws.c[i]);
                    let mut p_a = add6(pa_i, ia_c);
                    let scale = d_inv * u_rhs;
                    for r in 0..6 {
                        p_a[r] += u_vec[r] * scale;
                    }
                    (i_a, p_a)
                }
                JointType::Spherical => {
                    // S = [I_3; 0_3], so U_k = column k of I^A (k=0..3), D = top-left 3x3 of I^A.
                    let mut u_cols = [[0.0; 6]; 3];
                    let mut d_mat = [[0.0; 3]; 3];
                    let mut u_rhs = [0.0; 3];
                    for k in 0..3 {
                        for r in 0..6 {
                            u_cols[k][r] = ia_i[r][k];
                        }
                        for c_k in 0..3 {
                            d_mat[k][c_k] = ia_i[k][c_k];
                        }
                        // Regularize near-singular massless spherical joints.
                        d_mat[k][k] += 1e-9;
                        u_rhs[k] = self.ws.tau_total[off + k] - pa_i[k];
                    }
                    let d_inv = invert_3x3(d_mat);
                    self.ws.u_cols[i] = u_cols;
                    self.ws.d_inv[i] = d_inv;
                    self.ws.u_rhs[i] = u_rhs;

                    // Compute W = U * D^{-1} (6x3)
                    let mut w_mat = [[0.0; 3]; 6];
                    for r in 0..6 {
                        for c_k in 0..3 {
                            w_mat[r][c_k] = u_cols[0][r] * d_inv[0][c_k]
                                + u_cols[1][r] * d_inv[1][c_k]
                                + u_cols[2][r] * d_inv[2][c_k];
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
                    let ia_c = mat6_vec(&i_a, self.ws.c[i]);
                    let mut p_a = add6(pa_i, ia_c);
                    for r in 0..6 {
                        p_a[r] += w_mat[r][0] * u_rhs[0]
                            + w_mat[r][1] * u_rhs[1]
                            + w_mat[r][2] * u_rhs[2];
                    }
                    (i_a, p_a)
                }
            };

            if let Some(parent) = j.parent {
                let x = self.ws.x_parent[i];
                let ia_parent = x.transform_inertia_to_parent(&ia_proj);
                let pa_parent = x.apply_force_dual(pa_proj);
                for r in 0..6 {
                    self.ws.pa[parent][r] += pa_parent[r];
                    for col in 0..6 {
                        self.ws.ia[parent][r][col] += ia_parent[r][col];
                    }
                }
            }
        }

        // Pass 3 (root -> leaves): resolve qdd and link spatial accelerations a_i.
        for i in 0..n_links {
            let j = &self.skeleton.joints[i];
            let off = self.ws.dof_offsets[i];
            let a_parent = match j.parent {
                Some(p) => self.ws.a[p],
                None => a_base,
            };
            let a_prime = add6(self.ws.x_parent[i].apply_motion(a_parent), self.ws.c[i]);

            let a_i = match j.joint_type {
                JointType::Fixed => a_prime,
                JointType::Revolute { .. }
                | JointType::Continuous { .. }
                | JointType::Prismatic { .. } => {
                    let u_vec = self.ws.u_cols[i][0];
                    let d_inv = self.ws.d_inv[i][0][0];
                    let qdd = d_inv * (self.ws.u_rhs[i][0] - dot6(u_vec, a_prime));
                    self.ws.qdd[off] = if qdd.is_finite() { qdd } else { 0.0 };
                    let s = joint_subspace_1dof(j.joint_type);
                    add6(a_prime, scale6(s, self.ws.qdd[off]))
                }
                JointType::Spherical => {
                    let mut rhs = [0.0; 3];
                    for k in 0..3 {
                        rhs[k] = self.ws.u_rhs[i][k] - dot6(self.ws.u_cols[i][k], a_prime);
                    }
                    let qdd = mat3_vec(self.ws.d_inv[i], rhs);
                    let mut a_out = a_prime;
                    for k in 0..3 {
                        let val = if qdd[k].is_finite() { qdd[k] } else { 0.0 };
                        self.ws.qdd[off + k] = val;
                        a_out[k] += val;
                    }
                    a_out
                }
            };
            self.ws.a[i] = a_i;

            // Convert spatial acceleration to classical world linear acceleration of link origin:
            // a_classical_local = a_spatial_lin + omega x v_origin + g_local
            let v_i = self.ws.v[i];
            let a_classical_local = add3(
                [a_i[3], a_i[4], a_i[5]],
                cross3([v_i[0], v_i[1], v_i[2]], [v_i[3], v_i[4], v_i[5]]),
            );
            let a_world_no_g = self.ws.link_poses[i].rot.rotate_vec(a_classical_local);
            // Remember a_base injected -g, so adding +g recovers true coordinate acceleration.
            self.ws.link_world_accels[i] = add3(a_world_no_g, g);
        }
    }
}

/// 1-DOF motion subspace vector $S_i \in \mathbb{R}^6$ in link frame.
#[inline]
fn joint_subspace_1dof(jt: JointType) -> SpatialVec {
    match jt {
        JointType::Revolute { axis } | JointType::Continuous { axis } => {
            let u = normalize_or(axis, [0.0, 0.0, 1.0]);
            [u[0], u[1], u[2], 0.0, 0.0, 0.0]
        }
        JointType::Prismatic { axis } => {
            let u = normalize_or(axis, [0.0, 0.0, 1.0]);
            [0.0, 0.0, 0.0, u[0], u[1], u[2]]
        }
        JointType::Fixed | JointType::Spherical => [0.0; 6],
    }
}

/// Link-frame joint velocity $v_J = S_i \dot{q}_i$.
#[inline]
fn joint_velocity_spatial(jt: JointType, qd: &[f64]) -> SpatialVec {
    match jt {
        JointType::Fixed => [0.0; 6],
        JointType::Revolute { .. } | JointType::Continuous { .. } | JointType::Prismatic { .. } => {
            scale6(joint_subspace_1dof(jt), qd.first().copied().unwrap_or(0.0))
        }
        JointType::Spherical => [
            qd.first().copied().unwrap_or(0.0),
            qd.get(1).copied().unwrap_or(0.0),
            qd.get(2).copied().unwrap_or(0.0),
            0.0,
            0.0,
            0.0,
        ],
    }
}

/// Represent a link's collider shape as up to 2 world-space bounding contact spheres.
fn link_contact_spheres(col: &LinkCollider, world_pose: Se3) -> ([[f64; 3]; 2], usize, f64) {
    match col.shape {
        LinkShape::Sphere { radius } => ([world_pose.trans, [0.0; 3]], 1, radius.max(1e-4)),
        LinkShape::Capsule { radius, length } => {
            let half = 0.5 * length.max(0.0);
            let a = world_pose.apply_point([0.0, 0.0, -half]);
            let b = world_pose.apply_point([0.0, 0.0, half]);
            ([a, b], 2, radius.max(1e-4))
        }
        LinkShape::Box { half_extents } => {
            let r = half_extents[0]
                .min(half_extents[1])
                .min(half_extents[2])
                .max(1e-4);
            // Place two spheres along the longest axis of the box for clean edge/end support.
            let (axis, ext) =
                if half_extents[0] >= half_extents[1] && half_extents[0] >= half_extents[2] {
                    (0, half_extents[0])
                } else if half_extents[1] >= half_extents[2] {
                    (1, half_extents[1])
                } else {
                    (2, half_extents[2])
                };
            let span = (ext - r).max(0.0);
            if span <= 1e-5 {
                ([world_pose.trans, [0.0; 3]], 1, r)
            } else {
                let mut off = [0.0; 3];
                off[axis] = span;
                let a = world_pose.apply_point([-off[0], -off[1], -off[2]]);
                let b = world_pose.apply_point(off);
                ([a, b], 2, r)
            }
        }
    }
}

/// Sphere-vs-Collider signed penetration query returning `(contact_point, outward_normal, depth)`.
fn sphere_vs_collider(
    center: [f64; 3],
    radius: f64,
    col: &Collider,
    col_pose: Se3,
) -> Option<([f64; 3], [f64; 3], f64)> {
    match col {
        Collider::Plane { normal, offset } => {
            let n = normalize_or(*normal, [0.0, 1.0, 0.0]);
            let dist = dot3(center, n) - *offset;
            let pen = radius - dist;
            if pen > 0.0 {
                let pt = sub3(center, mul3(n, radius - 0.5 * pen));
                Some((pt, n, pen))
            } else {
                None
            }
        }
        Collider::Sphere { radius: r_other } => {
            let delta = sub3(center, col_pose.trans);
            let d = len3(delta);
            let sum_r = radius + *r_other;
            if d < sum_r {
                let n = if d > 1e-10 {
                    mul3(delta, 1.0 / d)
                } else {
                    [0.0, 1.0, 0.0]
                };
                let pen = sum_r - d;
                let pt = add3(col_pose.trans, mul3(n, *r_other));
                Some((pt, n, pen))
            } else {
                None
            }
        }
        Collider::Box { half_extents } => {
            let local = col_pose.inverse().apply_point(center);
            let clamped = [
                local[0].clamp(-half_extents[0], half_extents[0]),
                local[1].clamp(-half_extents[1], half_extents[1]),
                local[2].clamp(-half_extents[2], half_extents[2]),
            ];
            let diff = sub3(local, clamped);
            let d = len3(diff);
            if d > 1e-10 {
                if d < radius {
                    let n_local = mul3(diff, 1.0 / d);
                    let n_world = col_pose.rot.rotate_vec(n_local);
                    let pt_world = col_pose.apply_point(clamped);
                    let pen = radius - d;
                    Some((pt_world, n_world, pen))
                } else {
                    None
                }
            } else {
                // Sphere center lies inside the box: project contact point onto nearest face
                // and compute exact penetration depth `radius + face_dist`.
                let dx = half_extents[0] - local[0].abs();
                let dy = half_extents[1] - local[1].abs();
                let dz = half_extents[2] - local[2].abs();
                let (n_local, pt_local, face_dist) = if dx <= dy && dx <= dz {
                    let sx = if local[0] >= 0.0 { 1.0 } else { -1.0 };
                    (
                        [sx, 0.0, 0.0],
                        [sx * half_extents[0], local[1], local[2]],
                        dx,
                    )
                } else if dy <= dz {
                    let sy = if local[1] >= 0.0 { 1.0 } else { -1.0 };
                    (
                        [0.0, sy, 0.0],
                        [local[0], sy * half_extents[1], local[2]],
                        dy,
                    )
                } else {
                    let sz = if local[2] >= 0.0 { 1.0 } else { -1.0 };
                    (
                        [0.0, 0.0, sz],
                        [local[0], local[1], sz * half_extents[2]],
                        dz,
                    )
                };
                let n_world = col_pose.rot.rotate_vec(n_local);
                let pt_world = col_pose.apply_point(pt_local);
                Some((pt_world, n_world, radius + face_dist))
            }
        }
        Collider::TriangleMesh(mesh) => {
            let local = col_pose.inverse().apply_point(center);
            let b_min = [local[0] - radius, local[1] - radius, local[2] - radius];
            let b_max = [local[0] + radius, local[1] + radius, local[2] + radius];
            let mut best: Option<([f64; 3], [f64; 3], f64)> = None;
            mesh.query_aabb(b_min, b_max, |ti| {
                let tri = mesh.triangles()[ti];
                let (closest, _) =
                    crate::ipc::closest_point_on_triangle(local, tri[0], tri[1], tri[2]);
                let diff = sub3(local, closest);
                let d = len3(diff);
                if d < radius {
                    let pen = radius - d;
                    if best.is_none_or(|b| pen > b.2) {
                        let n_local = if d > 1e-10 {
                            mul3(diff, 1.0 / d)
                        } else {
                            mesh.normals()[ti]
                        };
                        best = Some((
                            col_pose.apply_point(closest),
                            col_pose.rot.rotate_vec(n_local),
                            pen,
                        ));
                    }
                }
            });
            best
        }
    }
}

/// Spring-damper normal contact + regularized Coulomb tangential friction force.
fn penalty_contact_force(
    normal: [f64; 3],
    penetration: f64,
    v_rel: [f64; 3],
    stiffness: f64,
    damping: f64,
    mu: f64,
) -> ([f64; 3], [f64; 3], f64) {
    let vn = dot3(v_rel, normal);
    let fn_mag = (stiffness * penetration - damping * vn).max(0.0);
    let fn_vec = mul3(normal, fn_mag);
    let vt = sub3(v_rel, mul3(normal, vn));
    let slip = len3(vt);
    let ft_vec = if slip > 1e-8 && mu > 0.0 && fn_mag > 0.0 {
        let dir = mul3(vt, 1.0 / slip);
        // Smooth Coulomb ramp prevents chatter near zero velocity.
        let ft_mag = (mu * fn_mag) * (slip / 0.02).min(1.0);
        mul3(dir, -ft_mag)
    } else {
        [0.0; 3]
    };
    (fn_vec, ft_vec, slip)
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize_or(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = len3(v);
    if l > 1e-12 && l.is_finite() {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        fallback
    }
}

#[inline]
fn skew3(v: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

#[inline]
fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn mat3_t_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn invert_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-18 {
        return [[0.0; 3]; 3];
    }
    let inv = 1.0 / det;
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    [
        [c00 * inv, c10 * inv, c20 * inv],
        [c01 * inv, c11 * inv, c21 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ]
}

#[inline]
fn add6(a: SpatialVec, b: SpatialVec) -> SpatialVec {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
    ]
}

#[inline]
fn sub6(a: SpatialVec, b: SpatialVec) -> SpatialVec {
    [
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2],
        a[3] - b[3],
        a[4] - b[4],
        a[5] - b[5],
    ]
}

#[inline]
fn scale6(a: SpatialVec, s: f64) -> SpatialVec {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s, a[4] * s, a[5] * s]
}

#[inline]
fn dot6(a: SpatialVec, b: SpatialVec) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
fn mat6_vec(m: &SpatialMat, v: SpatialVec) -> SpatialVec {
    let mut out = [0.0; 6];
    for r in 0..6 {
        out[r] = m[r][0] * v[0]
            + m[r][1] * v[1]
            + m[r][2] * v[2]
            + m[r][3] * v[3]
            + m[r][4] * v[4]
            + m[r][5] * v[5];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::skel::{JointLimits, JointSpec};

    fn make_double_pendulum() -> Skeleton {
        let mut skel = Skeleton::new("double_pendulum");
        skel.add_joint(JointSpec {
            name: "j0".into(),
            parent: None,
            rest_local: Se3::IDENTITY,
            joint_type: JointType::Continuous {
                axis: [0.0, 0.0, 1.0],
            },
            limits: None,
            // Point mass 1 kg at (0, -1, 0) with tiny rotational inertia.
            inertia: LinkInertia {
                mass: 1.0,
                com: [0.0, -1.0, 0.0],
                inertia: [[1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 0.0, 1e-4]],
            },
            collider: None,
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "j1".into(),
            parent: Some(0),
            rest_local: Se3::from_translation([0.0, -1.0, 0.0]),
            joint_type: JointType::Continuous {
                axis: [0.0, 0.0, 1.0],
            },
            limits: None,
            inertia: LinkInertia {
                mass: 1.0,
                com: [0.0, -1.0, 0.0],
                inertia: [[1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 0.0, 1e-4]],
            },
            collider: Some(LinkCollider {
                shape: LinkShape::Sphere { radius: 0.1 },
                local_pose: Se3::from_translation([0.0, -1.0, 0.0]),
                friction: 0.5,
                restitution: 0.1,
            }),
        })
        .unwrap();
        skel
    }

    #[test]
    fn featherstone_aba_double_pendulum_conserves_energy() {
        let skel = make_double_pendulum();
        let mut state = ArticulationState::new(skel, ArticulationConfig::default());
        state.q = vec![1.1, -0.7];
        state.qd = vec![0.0, 0.0];
        state.refresh_kinematics();
        let e0 = state.mechanical_energy();

        let dt = 1.0 / 2000.0;
        let mut bodies = [];
        for _ in 0..2000 {
            state.step(dt, &[], &mut bodies);
        }
        let e1 = state.mechanical_energy();
        let rel_err = (e1 - e0).abs() / (e0.abs() + 1.0);
        assert!(
            rel_err < 2e-3,
            "double pendulum ABA energy drift too high: e0={e0}, e1={e1}, rel={rel_err}"
        );
    }

    #[test]
    fn pd_actuator_drives_active_ragdoll_against_gravity() {
        let mut skel = Skeleton::new("active_arm");
        skel.add_joint(JointSpec {
            name: "shoulder".into(),
            parent: None,
            rest_local: Se3::IDENTITY,
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            limits: Some(JointLimits {
                lower: -2.0,
                upper: 2.0,
                effort: 200.0,
                velocity: 20.0,
                damping: 0.1,
                friction: 0.0,
            }),
            inertia: LinkInertia::from_box(1.5, [1.0, 0.1, 0.1], [0.5, 0.0, 0.0]),
            collider: None,
        })
        .unwrap();

        let mut state = ArticulationState::new(skel, ArticulationConfig::default());
        state.set_pd_targets(&[0.8], 180.0, 28.0, 200.0);
        let mut bodies = [];
        for _ in 0..600 {
            state.step(1.0 / 240.0, &[], &mut bodies);
        }
        assert!(
            (state.q[0] - 0.8).abs() < 0.06,
            "PD actuator failed to reach target: q={}",
            state.q[0]
        );
    }

    #[test]
    fn articulation_link_contact_supports_against_ground_plane() {
        let skel = make_double_pendulum();
        let mut state = ArticulationState::new(skel, ArticulationConfig::default());
        state.q = vec![0.4, 0.2];
        state.refresh_kinematics();
        let ground = [Collider::Plane {
            normal: [0.0, 1.0, 0.0],
            offset: -1.5,
        }];
        let mut bodies = [];
        let mut saw_contact = false;
        for _ in 0..400 {
            state.step(1.0 / 480.0, &ground, &mut bodies);
            if !state.contacts().is_empty() {
                saw_contact = true;
            }
        }
        assert!(saw_contact, "expected pendulum tip to contact ground plane");
        let tip_y = state.link_poses()[1].apply_point([0.0, -1.0, 0.0])[1];
        assert!(
            tip_y > -1.55,
            "link tunneled through ground plane: tip_y={tip_y}"
        );
    }

    #[test]
    fn sphere_inside_box_reports_nearest_face_contact_and_exact_depth() {
        let box_col = Collider::Box {
            half_extents: [0.5, 0.5, 0.5],
        };
        let (pt, n, pen) = sphere_vs_collider([0.35, 0.0, 0.0], 0.1, &box_col, Se3::IDENTITY)
            .expect("inside sphere must collide");
        assert!((n[0] - 1.0).abs() < 1e-9 && n[1].abs() < 1e-9 && n[2].abs() < 1e-9);
        assert!(
            (pt[0] - 0.5).abs() < 1e-9,
            "contact point must sit on +X face: {pt:?}"
        );
        // face_dist = 0.5 - 0.35 = 0.15, so pen = radius (0.1) + face_dist (0.15) = 0.25.
        assert!((pen - 0.25).abs() < 1e-9, "expected depth 0.25, got {pen}");
    }

    #[test]
    fn spherical_joint_cone_limit_clamps_angle_and_cancels_outward_radial_velocity() {
        let mut skel = Skeleton::new("ball_joint");
        skel.add_joint(JointSpec {
            name: "ball".into(),
            parent: None,
            rest_local: Se3::IDENTITY,
            joint_type: JointType::Spherical,
            limits: Some(JointLimits {
                lower: -0.5,
                upper: 0.5,
                effort: 0.0,
                velocity: 50.0,
                damping: 0.0,
                friction: 0.0,
            }),
            inertia: LinkInertia::from_sphere(1.0, 0.2),
            collider: None,
        })
        .unwrap();
        let mut state = ArticulationState::new(
            skel,
            ArticulationConfig {
                gravity: [0.0; 3],
                ..Default::default()
            },
        );
        // Push past the 0.5 rad cone limit around +X with strong outward angular velocity.
        state.q = vec![0.49, 0.0, 0.0];
        state.qd = vec![10.0, 0.5, 0.0];
        let mut bodies = [];
        state.step(1.0 / 60.0, &[], &mut bodies);
        let mag =
            (state.q[0] * state.q[0] + state.q[1] * state.q[1] + state.q[2] * state.q[2]).sqrt();
        assert!(
            mag <= 0.5 + 1e-6,
            "spherical cone angle exceeded limit: {mag}"
        );
        let radial_v =
            (state.q[0] * state.qd[0] + state.q[1] * state.qd[1] + state.q[2] * state.qd[2])
                / mag.max(1e-9);
        assert!(
            radial_v <= 1e-6,
            "outward radial angular velocity must be canceled at spherical cone limit: radial_v={radial_v}"
        );
    }
}
