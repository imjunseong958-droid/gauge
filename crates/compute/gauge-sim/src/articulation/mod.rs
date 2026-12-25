//! Unified $O(n)$ Featherstone Articulated Body Algorithm (ABA) dynamics for robotics (URDF
//! manipulators/humanoids) and film Active Ragdolls on [`gauge_geom::skel::Skeleton`].
//!
//! Uses Featherstone's 6D spatial algebra (Featherstone 2008, *Rigid Body Dynamics Algorithms*,
//! Ch. 7) in link-local Plücker coordinates:
//! - Exact 3-pass $O(n)$ forward dynamics supporting `Fixed` (0-DOF), `Revolute`/`Continuous`/
//!   `Prismatic` (1-DOF), and `Spherical` (3-DOF $SO(3)$) joints.
//! - Opt-in $C^1$-smooth analytical Hydroelastic Contact ([`HydroelasticPatch`]) with Hunt–Crossley
//!   dissipation and exact torsional friction torque for robotics grasping and differentiable control.
//! - Exact operational-space Closed-Loop KKT constraint solver ([`LoopClosureConstraint`]) for
//!   4-bar linkages, parallel manipulators, and multi-contact kinematic loops.
//! - Pre-allocated [`ArticulationWorkspace`] guaranteeing **zero heap allocations per step** on
//!   open-chain articulations.

mod bio_actuators;
mod hydroelastic;
mod kkt;

use gauge_geom::lie::{Quat, Se3, Twist};
use gauge_geom::skel::{JointType, LinkInertia, Skeleton};

use crate::world::{Collider, RigidBody};

pub use bio_actuators::{HillMuscleSpec, TendonSpec, TendonWaypoint};
pub use hydroelastic::{
    hydroelastic_normal_force, hydroelastic_sphere_plane, hydroelastic_sphere_sphere,
    HydroelasticParams, HydroelasticPatch,
};
pub use kkt::{LoopClosureConstraint, LoopConstraintKind};

/// 6D spatial vector (`[wx, wy, wz, vx, vy, vz]` for motion, `[tx, ty, tz, fx, fy, fz]` for force).
pub type SpatialVec = [f64; 6];

/// 6×6 spatial matrix stored row-major.
pub type SpatialMat = [[f64; 6]; 6];

/// Spatial transform ${}^B X_A$ from parent frame $A$ to child frame $B$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SpatialXform {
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

    #[inline]
    fn from_se3_rel(x_rel: Se3) -> Self {
        let basis = x_rel.rot.to_basis();
        Self {
            e: [basis[0], basis[1], basis[2]],
            p: x_rel.trans,
        }
    }

    #[inline]
    pub(super) fn apply_motion(&self, v: SpatialVec) -> SpatialVec {
        let w_a = [v[0], v[1], v[2]];
        let v_a = [v[3], v[4], v[5]];
        let w_b = mat3_vec(self.e, w_a);
        let shifted = sub3(v_a, cross3(self.p, w_a));
        let v_b = mat3_vec(self.e, shifted);
        [w_b[0], w_b[1], w_b[2], v_b[0], v_b[1], v_b[2]]
    }

    #[inline]
    pub(super) fn apply_force_dual(&self, f: SpatialVec) -> SpatialVec {
        let t_b = [f[0], f[1], f[2]];
        let f_b = [f[3], f[4], f[5]];
        let f_a = mat3_t_vec(self.e, f_b);
        let t_rot = mat3_t_vec(self.e, t_b);
        let t_a = add3(t_rot, cross3(self.p, f_a));
        [t_a[0], t_a[1], t_a[2], f_a[0], f_a[1], f_a[2]]
    }

    #[inline]
    fn transform_inertia_to_parent(&self, ia_b: &SpatialMat) -> SpatialMat {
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

fn spatial_inertia(in_spec: &LinkInertia) -> SpatialMat {
    let m = in_spec.mass.max(0.0);
    let c = in_spec.com;
    let cx = skew3(c);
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
    pub kp: f64,
    pub kd: f64,
    pub target_q: f64,
    pub target_qd: f64,
    pub feedforward_tau: f64,
    pub max_effort: f64,
    /// Rotor reflected inertia / armature ($I_{\text{arm}} \ge 0$, added as $I_{\text{arm}} g^2$ to ABA $D_i$).
    pub armature: f64,
    /// Transmission gear ratio $g$ scaling motor feedforward torque and reflected armature (`1.0` default).
    pub gear_ratio: f64,
    /// Enable implicit PD diagonal stabilization ($D_i \leftarrow D_i + \Delta t k_d + \Delta t^2 k_p$).
    pub implicit_pd: bool,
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
            armature: 0.0,
            gear_ratio: 1.0,
            implicit_pd: false,
        }
    }
}

/// Recorded link contact patch from the last step (reused by tactile & 6-axis F/T sensors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArticulationContactPatch {
    pub link_index: usize,
    pub world_point: [f64; 3],
    pub world_normal: [f64; 3],
    pub penetration: f64,
    pub normal_force: [f64; 3],
    pub friction_force: [f64; 3],
    pub slip_speed: f64,
}

/// Contact & joint-limit tuning parameters for [`ArticulationState`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArticulationConfig {
    pub gravity: [f64; 3],
    pub contact_stiffness: f64,
    pub contact_damping: f64,
    pub limit_stiffness: f64,
    pub limit_damping: f64,
    pub default_friction: f64,
    pub global_damping: f64,
    /// Use globally $C^1$-smooth analytical Hydroelastic contact with Hunt–Crossley dissipation
    /// and torsional friction torque instead of piecewise-linear penalty springs.
    pub use_hydroelastic: bool,
    /// Hydroelastic pressure modulus $E_h$ (Pa) used when `use_hydroelastic = true`.
    pub hydroelastic_modulus: f64,
    /// Hunt–Crossley nonlinear hydroelastic dissipation $d_{\text{hc}}$ (s/m).
    pub hunt_crossley_damping: f64,
    /// Enable non-adjacent link-link self-collision across each link's full collider set.
    pub enable_self_collision: bool,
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
            use_hydroelastic: false,
            hydroelastic_modulus: 2.0e6,
            hunt_crossley_damping: 0.5,
            enable_self_collision: false,
        }
    }
}

/// Pre-allocated ABA scratch buffers guaranteeing **zero heap allocations per step** on open chains.
#[derive(Clone, Debug)]
pub(super) struct ArticulationWorkspace {
    pub(super) dof_offsets: Vec<usize>,
    link_inertias: Vec<SpatialMat>,
    pub(super) x_parent: Vec<SpatialXform>,
    v: Vec<SpatialVec>,
    pub(super) c: Vec<SpatialVec>,
    pub(super) ia: Vec<SpatialMat>,
    pub(super) pa: Vec<SpatialVec>,
    pub(super) u_cols: Vec<[SpatialVec; 3]>,
    pub(super) d_inv: Vec<[[f64; 3]; 3]>,
    pub(super) u_rhs: Vec<[f64; 3]>,
    pub(super) d_inv6: Vec<SpatialMat>,
    pub(super) u_rhs6: Vec<SpatialVec>,
    pub(super) a: Vec<SpatialVec>,
    ext_wrenches_link: Vec<SpatialVec>,
    user_ext_wrenches_world: Vec<SpatialVec>,
    pub(super) tau_total: Vec<f64>,
    pub(super) qdd: Vec<f64>,
    pub(super) link_poses: Vec<Se3>,
    pub(super) link_twists: Vec<Twist>,
    pub(super) link_world_accels: Vec<[f64; 3]>,
    contacts: Vec<ArticulationContactPatch>,
    rigid_impulses: Vec<crate::arena::ArenaImpulseEvent>,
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
            d_inv6: vec![[[0.0; 6]; 6]; n_links],
            u_rhs6: vec![[0.0; 6]; n_links],
            a: vec![[0.0; 6]; n_links],
            ext_wrenches_link: vec![[0.0; 6]; n_links],
            user_ext_wrenches_world: vec![[0.0; 6]; n_links],
            tau_total: vec![0.0; n_dof],
            qdd: vec![0.0; n_dof],
            link_poses: vec![Se3::IDENTITY; n_links],
            link_twists: vec![Twist::ZERO; n_links],
            link_world_accels: vec![[0.0; 3]; n_links],
            contacts: Vec::with_capacity(n_links.saturating_mul(4).max(16)),
            rigid_impulses: Vec::new(),
        }
    }
}

/// Live dynamical state of an articulated robot or Active Ragdoll chain.
#[derive(Clone, Debug)]
pub struct ArticulationState {
    pub skeleton: Skeleton,
    pub config: ArticulationConfig,
    pub q: Vec<f64>,
    pub qd: Vec<f64>,
    pub actuators: Vec<JointActuator>,
    pub base_pose: Se3,
    /// Optional bilateral closed-loop kinematic constraints enforced via operational-space KKT.
    pub loop_constraints: Vec<LoopClosureConstraint>,
    /// Optional spatial cable tendons routed across link waypoints.
    pub tendons: Vec<TendonSpec>,
    /// Optional Hill-type musculotendon units with activation dynamics.
    pub muscles: Vec<HillMuscleSpec>,
    pub(super) ws: ArticulationWorkspace,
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
            loop_constraints: Vec::new(),
            tendons: Vec::new(),
            muscles: Vec::new(),
            ws,
        };
        state.refresh_kinematics();
        state
    }

    /// Add a bilateral closed-loop constraint (4-bar linkage, parallel robot, closed grasp).
    pub fn add_loop_constraint(&mut self, constraint: LoopClosureConstraint) {
        self.loop_constraints.push(constraint);
    }

    /// Maximum scalar position/orientation error across all [`Self::loop_constraints`].
    pub fn max_loop_closure_error(&self) -> f64 {
        kkt::max_loop_error(self)
    }

    #[inline]
    pub fn link_poses(&self) -> &[Se3] {
        &self.ws.link_poses
    }

    #[inline]
    pub fn link_twists(&self) -> &[Twist] {
        &self.ws.link_twists
    }

    #[inline]
    pub fn link_world_accelerations(&self) -> &[[f64; 3]] {
        &self.ws.link_world_accels
    }

    #[inline]
    pub fn contacts(&self) -> &[ArticulationContactPatch] {
        &self.ws.contacts
    }

    /// Structured rigid-body impulse events generated by articulation links contacting dynamic bodies.
    pub fn rigid_impulse_events(&self) -> &[crate::arena::ArenaImpulseEvent] {
        &self.ws.rigid_impulses
    }

    #[inline]
    pub fn qdd(&self) -> &[f64] {
        &self.ws.qdd
    }

    pub fn clear_external_wrenches(&mut self) {
        self.ws.user_ext_wrenches_world.fill([0.0; 6]);
    }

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

    pub fn add_external_wrench_world(&mut self, link_index: usize, wrench: SpatialVec) {
        if let Some(slot) = self.ws.user_ext_wrenches_world.get_mut(link_index) {
            for k in 0..6 {
                slot[k] += wrench[k];
            }
        }
    }

    pub fn set_pd_targets(&mut self, target_q: &[f64], kp: f64, kd: f64, max_effort: f64) {
        for (i, act) in self.actuators.iter_mut().enumerate() {
            act.target_q = target_q.get(i).copied().unwrap_or(0.0);
            act.target_qd = 0.0;
            act.kp = kp;
            act.kd = kd;
            act.max_effort = max_effort;
        }
    }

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

            let w_world = world_pose.rot.rotate_vec([v_i[0], v_i[1], v_i[2]]);
            let v_world = world_pose.rot.rotate_vec([v_i[3], v_i[4], v_i[5]]);
            self.ws.link_twists[i] = Twist::new(w_world, v_world);
        }
    }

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
    /// ABA accelerations + optional operational-space closed-loop KKT constraints.
    pub fn step(&mut self, dt: f64, colliders: &[Collider], bodies: &mut [RigidBody]) {
        if !(dt.is_finite() && dt > 0.0) || self.skeleton.joints.is_empty() {
            return;
        }
        self.refresh_kinematics();
        self.compute_contacts(colliders, bodies, dt);
        self.compute_actuation_and_limits(dt);
        self.run_aba_forward_dynamics(dt);
        if !self.loop_constraints.is_empty() {
            kkt::solve_loop_kkt(self, dt);
        }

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
                JointType::Planar { .. } | JointType::Free => {
                    let n = j.joint_type.dof_count();
                    bio_actuators::integrate_planar_or_free(
                        j.joint_type,
                        dt,
                        &mut self.q[off..off + n],
                        &mut self.qd[off..off + n],
                        &self.ws.qdd[off..off + n],
                    );
                }
            }
        }

        self.clear_external_wrenches();
        self.refresh_kinematics();
    }

    fn compute_contacts(&mut self, colliders: &[Collider], bodies: &mut [RigidBody], dt: f64) {
        self.ws.contacts.clear();
        self.ws.rigid_impulses.clear();
        let n_links = self.skeleton.joints.len();
        let mut wrenches_world = self.ws.user_ext_wrenches_world.clone();

        for i in 0..n_links {
            let pose = self.ws.link_poses[i];
            let twist = self.ws.link_twists[i];
            for link_col in self.skeleton.joints[i].all_colliders() {
                let col_pose = pose.compose(&link_col.local_pose);
                let (pts, count, radius) = hydroelastic::link_contact_spheres(&link_col, col_pose);

                for &sphere_center in &pts[..count] {
                    for col in colliders {
                        if let Some((contact_pt, normal, pen)) = hydroelastic::sphere_vs_collider(
                            sphere_center,
                            radius,
                            col,
                            Se3::IDENTITY,
                        ) {
                            let v_pt =
                                add3(twist.v, cross3(twist.omega, sub3(contact_pt, pose.trans)));
                            let mu = link_col.friction.max(0.0);
                            let (fn_vec, ft_vec, tors_tau, slip) =
                                hydroelastic::eval_link_contact_forces(
                                    &self.config,
                                    hydroelastic::ContactEvalInput {
                                        radius,
                                        contact_pt,
                                        normal,
                                        penetration: pen,
                                        v_rel: v_pt,
                                        omega_rel: twist.omega,
                                        mu,
                                    },
                                );
                            let total_f = add3(fn_vec, ft_vec);
                            let r = sub3(contact_pt, pose.trans);
                            let tau = add3(cross3(r, total_f), tors_tau);
                            for k in 0..3 {
                                wrenches_world[i][k] += tau[k];
                                wrenches_world[i][k + 3] += total_f[k];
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

                    for (bi, body) in bodies.iter_mut().enumerate() {
                        if let Some((contact_pt, normal, pen)) = hydroelastic::sphere_vs_collider(
                            sphere_center,
                            radius,
                            &body.collider,
                            body.pose,
                        ) {
                            let v_link =
                                add3(twist.v, cross3(twist.omega, sub3(contact_pt, pose.trans)));
                            let v_body = add3(
                                body.twist.v,
                                cross3(body.twist.omega, sub3(contact_pt, body.pose.trans)),
                            );
                            let v_rel = sub3(v_link, v_body);
                            let omega_rel = sub3(twist.omega, body.twist.omega);
                            let mu = 0.5 * (link_col.friction + body.friction).max(0.0);
                            let (fn_vec, ft_vec, tors_tau, slip) =
                                hydroelastic::eval_link_contact_forces(
                                    &self.config,
                                    hydroelastic::ContactEvalInput {
                                        radius,
                                        contact_pt,
                                        normal,
                                        penetration: pen,
                                        v_rel,
                                        omega_rel,
                                        mu,
                                    },
                                );
                            let total_f = add3(fn_vec, ft_vec);
                            let r_l = sub3(contact_pt, pose.trans);
                            let tau_l = add3(cross3(r_l, total_f), tors_tau);
                            for k in 0..3 {
                                wrenches_world[i][k] += tau_l[k];
                                wrenches_world[i][k + 3] += total_f[k];
                            }

                            if body.is_dynamic() {
                                let imp = mul3(total_f, -dt);
                                body.twist.v = add3(body.twist.v, mul3(imp, body.inv_mass));
                                let r_b = sub3(contact_pt, body.pose.trans);
                                let ang_imp_w = add3(cross3(r_b, imp), mul3(tors_tau, -dt));
                                let ang_imp_local = body.pose.rot.inverse().rotate_vec(ang_imp_w);
                                let dw_local = [
                                    ang_imp_local[0] * body.inv_inertia[0],
                                    ang_imp_local[1] * body.inv_inertia[1],
                                    ang_imp_local[2] * body.inv_inertia[2],
                                ];
                                body.twist.omega =
                                    add3(body.twist.omega, body.pose.rot.rotate_vec(dw_local));
                                let fn_imp = (fn_vec[0] * fn_vec[0]
                                    + fn_vec[1] * fn_vec[1]
                                    + fn_vec[2] * fn_vec[2])
                                    .sqrt()
                                    * dt;
                                if fn_imp > 1e-4 && fn_imp.is_finite() {
                                    self.ws
                                        .rigid_impulses
                                        .push(crate::arena::ArenaImpulseEvent {
                                            time_sec: 0.0,
                                            pos: contact_pt,
                                            normal,
                                            impulse_ns: fn_imp,
                                            body_a: bi as u32,
                                            body_b: u32::MAX,
                                            material_tag: 0,
                                            kind: crate::arena::ArenaEventKind::RigidContact,
                                        });
                                }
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
        }

        bio_actuators::accumulate_self_collisions(
            &self.skeleton,
            &self.config,
            &self.ws.link_poses,
            &self.ws.link_twists,
            &mut wrenches_world,
            &mut self.ws.contacts,
        );
        if !self.tendons.is_empty() || !self.muscles.is_empty() {
            bio_actuators::apply_tendons_and_muscles(self, dt, &mut wrenches_world);
        }

        for (i, w_world) in wrenches_world.iter().enumerate() {
            let inv_rot = self.ws.link_poses[i].rot.inverse();
            let t_local = inv_rot.rotate_vec([w_world[0], w_world[1], w_world[2]]);
            let f_local = inv_rot.rotate_vec([w_world[3], w_world[4], w_world[5]]);
            self.ws.ext_wrenches_link[i] = [
                t_local[0], t_local[1], t_local[2], f_local[0], f_local[1], f_local[2],
            ];
        }
    }

    fn compute_actuation_and_limits(&mut self, dt: f64) {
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
                let q_eff = if act.implicit_pd { q + dt * qd } else { q };
                let gear = if act.gear_ratio.is_finite() && act.gear_ratio.abs() > 1e-12 {
                    act.gear_ratio
                } else {
                    1.0
                };
                let mut tau_cmd = act.kp * (act.target_q - q_eff)
                    + act.kd * (act.target_qd - qd)
                    + act.feedforward_tau * gear;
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

                let mut passive = -self.config.global_damping * qd;
                if let Some(lim) = j.limits {
                    passive -= lim.damping * qd;
                    if lim.friction > 0.0 {
                        passive -= lim.friction * (qd / 0.05).tanh();
                    }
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

    fn run_aba_forward_dynamics(&mut self, dt: f64) {
        let n_links = self.skeleton.joints.len();
        let g = self.config.gravity;
        let g_base = self.base_pose.rot.inverse().rotate_vec(g);
        let a_base: SpatialVec = [0.0, 0.0, 0.0, -g_base[0], -g_base[1], -g_base[2]];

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
                    let d_imp = bio_actuators::dof_implicit_diag(&self.actuators[off], dt);
                    let d = (dot6(s, u_vec) + d_imp).max(1e-9);
                    let d_inv = 1.0 / d;
                    let u_rhs = self.ws.tau_total[off] - dot6(s, pa_i);
                    self.ws.u_cols[i][0] = u_vec;
                    self.ws.d_inv[i][0][0] = d_inv;
                    self.ws.u_rhs[i][0] = u_rhs;

                    let mut i_a = ia_i;
                    for r in 0..6 {
                        for col in 0..6 {
                            i_a[r][col] -= u_vec[r] * d_inv * u_vec[col];
                        }
                    }
                    let ia_c = mat6_vec(&i_a, self.ws.c[i]);
                    let mut p_a = add6(pa_i, ia_c);
                    let scale = d_inv * u_rhs;
                    for r in 0..6 {
                        p_a[r] += u_vec[r] * scale;
                    }
                    (i_a, p_a)
                }
                JointType::Spherical => {
                    let s_cols = [
                        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    ];
                    let d_imp = [0, 1, 2]
                        .map(|k| bio_actuators::dof_implicit_diag(&self.actuators[off + k], dt));
                    bio_actuators::aba_pass2_3dof(&mut self.ws, i, off, s_cols, d_imp)
                }
                JointType::Planar { normal } => {
                    let s_cols = bio_actuators::planar_subspace(normal);
                    let d_imp = [0, 1, 2]
                        .map(|k| bio_actuators::dof_implicit_diag(&self.actuators[off + k], dt));
                    bio_actuators::aba_pass2_3dof(&mut self.ws, i, off, s_cols, d_imp)
                }
                JointType::Free => {
                    let d_imp = [0, 1, 2, 3, 4, 5]
                        .map(|k| bio_actuators::dof_implicit_diag(&self.actuators[off + k], dt));
                    bio_actuators::aba_pass2_free6(&mut self.ws, i, off, d_imp)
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
                JointType::Planar { normal } => {
                    bio_actuators::aba_pass3_planar(&mut self.ws, i, off, normal, a_prime)
                }
                JointType::Free => bio_actuators::aba_pass3_free6(&mut self.ws, i, off, a_prime),
            };
            self.ws.a[i] = a_i;

            let v_i = self.ws.v[i];
            let a_classical_local = add3(
                [a_i[3], a_i[4], a_i[5]],
                cross3([v_i[0], v_i[1], v_i[2]], [v_i[3], v_i[4], v_i[5]]),
            );
            let a_world_no_g = self.ws.link_poses[i].rot.rotate_vec(a_classical_local);
            self.ws.link_world_accels[i] = add3(a_world_no_g, g);
        }
    }
}

#[inline]
pub(super) fn joint_subspace_1dof(jt: JointType) -> SpatialVec {
    match jt {
        JointType::Revolute { axis } | JointType::Continuous { axis } => {
            let u = normalize_or(axis, [0.0, 0.0, 1.0]);
            [u[0], u[1], u[2], 0.0, 0.0, 0.0]
        }
        JointType::Prismatic { axis } => {
            let u = normalize_or(axis, [0.0, 0.0, 1.0]);
            [0.0, 0.0, 0.0, u[0], u[1], u[2]]
        }
        JointType::Fixed | JointType::Spherical | JointType::Planar { .. } | JointType::Free => {
            [0.0; 6]
        }
    }
}

use bio_actuators::{add3, cross3, dot3, joint_velocity_spatial, len3, mul3, normalize_or, sub3};

#[inline]
fn skew3(v: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

#[inline]
pub(super) fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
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
pub(super) fn invert_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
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
pub(super) fn add6(a: SpatialVec, b: SpatialVec) -> SpatialVec {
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
pub(super) fn scale6(a: SpatialVec, s: f64) -> SpatialVec {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s, a[4] * s, a[5] * s]
}

#[inline]
pub(super) fn dot6(a: SpatialVec, b: SpatialVec) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
pub(super) fn mat6_vec(m: &SpatialMat, v: SpatialVec) -> SpatialVec {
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
    use gauge_geom::skel::{JointLimits, JointSpec, LinkCollider, LinkShape};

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
            inertia: LinkInertia {
                mass: 1.0,
                com: [0.0, -1.0, 0.0],
                inertia: [[1e-4, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 0.0, 1e-4]],
            },
            collider: None,
            extra_colliders: Vec::new(),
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
            extra_colliders: Vec::new(),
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
            extra_colliders: Vec::new(),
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
        let (pt, n, pen) =
            hydroelastic::sphere_vs_collider([0.35, 0.0, 0.0], 0.1, &box_col, Se3::IDENTITY)
                .expect("inside sphere must collide");
        assert!((n[0] - 1.0).abs() < 1e-9 && n[1].abs() < 1e-9 && n[2].abs() < 1e-9);
        assert!(
            (pt[0] - 0.5).abs() < 1e-9,
            "contact point must sit on +X face: {pt:?}"
        );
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
            extra_colliders: Vec::new(),
        })
        .unwrap();
        let mut state = ArticulationState::new(
            skel,
            ArticulationConfig {
                gravity: [0.0; 3],
                ..Default::default()
            },
        );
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

    #[test]
    fn hydroelastic_contact_is_globally_c1_smooth_and_applies_torsional_friction() {
        let r = 0.1;
        let eh = 1.0e6;
        let eps = 1e-6;
        // C1 continuity at onset (delta -> 0+): derivative goes smoothly to 0.
        let (f_tiny, _, _) = hydroelastic_normal_force(eps, r, eh);
        assert!(
            f_tiny / eps < 1e2,
            "hydroelastic force derivative at onset must approach 0 (C1), got {}",
            f_tiny / eps
        );
        // C1 continuity across delta = R transition.
        let (f_minus, _, _) = hydroelastic_normal_force(r - eps, r, eh);
        let (f_mid, _, _) = hydroelastic_normal_force(r, r, eh);
        let (f_plus, _, _) = hydroelastic_normal_force(r + eps, r, eh);
        let d_left = (f_mid - f_minus) / eps;
        let d_right = (f_plus - f_mid) / eps;
        assert!(
            (d_left - d_right).abs() / d_right.abs() < 1e-4,
            "hydroelastic force must be C1 across delta=R: left={d_left}, right={d_right}"
        );

        // Spinning sphere pressed against y=0 plane must generate opposing torsional friction torque.
        let patch = hydroelastic_sphere_plane(
            [0.0, 0.08, 0.0],
            0.1,
            [0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0],
            [0.0, 1.0, 0.0],
            0.0,
            HydroelasticParams::default(),
        )
        .expect("penetrating sphere must produce hydroelastic patch");
        assert!(patch.normal_force[1] > 0.0);
        assert!(
            patch.torsional_torque[1] < -1e-3,
            "spinning sphere must experience opposing torsional friction torque: {:?}",
            patch.torsional_torque
        );

        // Opt-in hydroelastic mode inside ArticulationState::step supports pendulum cleanly.
        let skel = make_double_pendulum();
        let mut state = ArticulationState::new(
            skel,
            ArticulationConfig {
                use_hydroelastic: true,
                hydroelastic_modulus: 4.0e6,
                ..Default::default()
            },
        );
        state.q = vec![0.4, 0.2];
        state.refresh_kinematics();
        let ground = [Collider::Plane {
            normal: [0.0, 1.0, 0.0],
            offset: -1.5,
        }];
        let mut bodies = [];
        for _ in 0..300 {
            state.step(1.0 / 480.0, &ground, &mut bodies);
        }
        let tip_y = state.link_poses()[1].apply_point([0.0, -1.0, 0.0])[1];
        assert!(
            tip_y > -1.55,
            "hydroelastic contact failed to support link: y={tip_y}"
        );
    }

    #[test]
    fn closed_loop_four_bar_linkage_kkt_holds_closure_under_gravity() {
        // Closed 4-bar linkage in the XY plane:
        // Branch 1: crank (link 0, length 1.0, anchored at origin) -> coupler (link 1, length 1.0).
        // Branch 2: rocker (link 2, length 1.0, anchored at x = 1.0).
        // Initial pose forms a unit square:
        //   crank tip = (0, 1, 0), coupler tip = (1, 1, 0), rocker tip = (1, 1, 0).
        let mut skel = Skeleton::new("four_bar");
        // Link 0: crank hinged at (0,0,0), extends along +Y to (0,1,0).
        skel.add_joint(JointSpec {
            name: "crank".into(),
            parent: None,
            rest_local: Se3::IDENTITY,
            joint_type: JointType::Continuous {
                axis: [0.0, 0.0, 1.0],
            },
            limits: None,
            inertia: LinkInertia::from_box(1.0, [0.08, 1.0, 0.08], [0.0, 0.5, 0.0]),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();
        // Link 1: coupler hinged at crank tip (0,1,0), extends along +X to (1,1,0).
        skel.add_joint(JointSpec {
            name: "coupler".into(),
            parent: Some(0),
            rest_local: Se3::from_translation([0.0, 1.0, 0.0]),
            joint_type: JointType::Continuous {
                axis: [0.0, 0.0, 1.0],
            },
            limits: None,
            inertia: LinkInertia::from_box(1.0, [1.0, 0.08, 0.08], [0.5, 0.0, 0.0]),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();
        // Link 2: rocker hinged at ground pivot (1,0,0), extends along +Y to (1,1,0).
        skel.add_joint(JointSpec {
            name: "rocker".into(),
            parent: None,
            rest_local: Se3::from_translation([1.0, 0.0, 0.0]),
            joint_type: JointType::Continuous {
                axis: [0.0, 0.0, 1.0],
            },
            limits: None,
            inertia: LinkInertia::from_box(1.0, [0.08, 1.0, 0.08], [0.0, 0.5, 0.0]),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();

        let mut state = ArticulationState::new(skel, ArticulationConfig::default());
        // Close the loop: coupler tip [1, 0, 0] == rocker tip [0, 1, 0].
        state.add_loop_constraint(LoopClosureConstraint::ball(
            1,
            [1.0, 0.0, 0.0],
            Some(2),
            [0.0, 1.0, 0.0],
        ));
        // Give the crank an initial angular velocity so the 4-bar mechanism swings dynamically.
        state.qd = vec![1.5, -1.5, 1.5];
        state.refresh_kinematics();
        assert!(state.max_loop_closure_error() < 1e-12);

        let mut bodies = [];
        let mut max_err = 0.0f64;
        for _ in 0..240 {
            state.step(1.0 / 480.0, &[], &mut bodies);
            max_err = max_err.max(state.max_loop_closure_error());
        }
        assert!(
            max_err < 1e-3,
            "4-bar closed-loop KKT drifted beyond 1 mm: max_err={max_err}"
        );
        assert!(
            state.q[0].abs() > 0.2 && (state.q[0] - state.q[2]).abs() < 0.02,
            "parallel 4-bar crank & rocker must swing together: q={:?}",
            state.q
        );
    }

    #[test]
    fn free_floating_base_and_planar_aba_obey_newton_euler_dynamics() {
        let mut skel = Skeleton::new("free_and_planar");
        skel.add_joint(JointSpec {
            name: "base".into(),
            joint_type: JointType::Free,
            inertia: LinkInertia::from_sphere(2.0, 0.2),
            ..Default::default()
        })
        .unwrap();
        let mut st = ArticulationState::new(skel, ArticulationConfig::default());
        st.q[4] = 2.0;
        st.qd[1] = 3.0; // spinning around Y while falling under gravity -9.81
        st.refresh_kinematics();
        let mut bodies = [];
        let dt = 1.0 / 240.0;
        for _ in 0..120 {
            st.step(dt, &[], &mut bodies);
        }
        // After t = 0.5 s: y = 2.0 - 0.5 * 9.81 * 0.25 ~= 0.77375, wy ~= 3.0
        let expected_y = 2.0 - 0.5 * 9.81 * 0.25;
        assert!(
            (st.link_poses()[0].trans[1] - expected_y).abs() < 0.03,
            "free fall y mismatch: got {}, expected {}",
            st.link_poses()[0].trans[1],
            expected_y
        );
        assert!(
            (st.qd[1] - 3.0).abs() < 1e-4,
            "spin conservation failed: {}",
            st.qd[1]
        );

        let mut pskel = Skeleton::new("planar_bot");
        pskel
            .add_joint(JointSpec {
                name: "base".into(),
                joint_type: JointType::Planar {
                    normal: [0.0, 1.0, 0.0],
                },
                inertia: LinkInertia::from_box(1.5, [0.4, 0.2, 0.4], [0.0; 3]),
                ..Default::default()
            })
            .unwrap();
        let mut pst = ArticulationState::new(pskel, ArticulationConfig::default());
        pst.actuators[1].feedforward_tau = 3.0; // push along e1 in plane (a = 2 m/s^2)
        for _ in 0..60 {
            pst.step(1.0 / 60.0, &[], &mut bodies);
        }
        assert!(
            pst.link_poses()[0].trans[1].abs() < 1e-12,
            "planar joint must stay strictly in horizontal plane"
        );
        assert!(
            pst.q[1] > 0.8 && pst.q[1] < 1.2,
            "planar displacement mismatch: {}",
            pst.q[1]
        );
    }

    #[test]
    fn implicit_pd_armature_tendon_hill_muscle_and_self_collision() {
        let mut skel = Skeleton::new("bio_arm");
        skel.add_joint(JointSpec {
            name: "base".into(),
            joint_type: JointType::Fixed,
            inertia: LinkInertia::from_sphere(5.0, 0.1),
            collider: Some(LinkCollider {
                shape: LinkShape::Sphere { radius: 0.12 },
                local_pose: Se3::IDENTITY,
                friction: 0.5,
                restitution: 0.1,
            }),
            ..Default::default()
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "hinge".into(),
            parent: Some(0),
            rest_local: Se3::from_translation([0.5, 0.0, 0.0]),
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            inertia: LinkInertia::from_box(1.0, [0.6, 0.08, 0.08], [0.3, 0.0, 0.0]),
            ..Default::default()
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "tip".into(),
            parent: Some(1),
            rest_local: Se3::from_translation([0.5, 0.0, 0.0]),
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            inertia: LinkInertia::from_sphere(0.5, 0.1),
            collider: Some(LinkCollider {
                shape: LinkShape::Sphere { radius: 0.12 },
                local_pose: Se3::IDENTITY,
                friction: 0.5,
                restitution: 0.1,
            }),
            ..Default::default()
        })
        .unwrap();

        // 1. Implicit PD stays unconditionally stable at extreme stiffness kp=1e5, dt=1/60!
        let mut st = ArticulationState::new(
            skel.clone(),
            ArticulationConfig {
                gravity: [0.0; 3],
                ..Default::default()
            },
        );
        st.actuators[0] = JointActuator {
            kp: 1.0e5,
            kd: 500.0,
            target_q: 0.5,
            armature: 0.05,
            gear_ratio: 2.0,
            implicit_pd: true,
            ..Default::default()
        };
        let mut bodies = [];
        for _ in 0..60 {
            st.step(1.0 / 60.0, &[], &mut bodies);
        }
        assert!(
            st.q[0].is_finite() && (st.q[0] - 0.5).abs() < 0.05,
            "implicit PD failed: q={:?}",
            st.q
        );

        // 2. Spatial cable tendon + Hill muscle flex the arm cleanly.
        let mut bio = ArticulationState::new(
            skel.clone(),
            ArticulationConfig {
                gravity: [0.0; 3],
                ..Default::default()
            },
        );
        bio.tendons.push(TendonSpec {
            name: "bicep_cable".into(),
            waypoints: vec![
                TendonWaypoint {
                    link_index: 0,
                    local_pos: [0.0, 0.25, 0.0],
                },
                TendonWaypoint {
                    link_index: 1,
                    local_pos: [0.4, 0.05, 0.0],
                },
            ],
            rest_length: 0.3,
            stiffness: 150.0,
            damping: 2.0,
            tension: 10.0,
        });
        let mut muscle = HillMuscleSpec::new(
            "forearm_flexor",
            vec![
                TendonWaypoint {
                    link_index: 1,
                    local_pos: [0.1, 0.15, 0.0],
                },
                TendonWaypoint {
                    link_index: 2,
                    local_pos: [0.1, 0.05, 0.0],
                },
            ],
            0.55,
            80.0,
        );
        muscle.excitation = 1.0;
        bio.muscles.push(muscle);
        for _ in 0..40 {
            bio.step(1.0 / 120.0, &[], &mut bodies);
        }
        assert!(
            bio.q[0] > 0.05 && bio.muscles[0].activation > 0.5,
            "bio actuation failed: q={:?}, a={}",
            bio.q,
            bio.muscles[0].activation
        );

        // 3. Self-collision pushes non-adjacent tip away from base when folded into overlap.
        let mut sc = ArticulationState::new(
            skel,
            ArticulationConfig {
                gravity: [0.0; 3],
                enable_self_collision: true,
                ..Default::default()
            },
        );
        sc.q = vec![std::f64::consts::PI - 0.1, 0.0]; // folds tip into overlap with base!
        sc.refresh_kinematics();
        sc.step(1.0 / 120.0, &[], &mut bodies);
        assert!(
            !sc.contacts().is_empty(),
            "self-collision should detect non-adjacent base/tip overlap"
        );
    }
}
