//! Bridge projecting [`WorldArena`] SoA multiphysics state into a [`PhysicsGraph`].
//!
//! Maps 6-DOF rigid/fracture/articulation bodies (translational [`PhysicsNodeKind::RigidLinear`] +
//! world-rotated symmetric 3×3 rotational inertia [`PhysicsNodeKind::RigidAngular`] with Track 7A
//! `rigid_pairs` for 6-DOF Steiner fusion), deformable continuum vertices
//! ([`PhysicsNodeKind::Deformable`]), Cosserat rod nodes ([`PhysicsNodeKind::CosseratRod`]),
//! caller-supplied structural edges, and active contact impulse events
//! ([`PhysicsCouplingKind::Contact`]) into one unified graph ready for
//! [`PhysicsAccelerator::build_deflation_basis`].
//!
//! **Model-Centric Evolution Policy**: This bridge is strictly model-driven. As Gauge's physics
//! engine and upstream `geode` co-evolve (e.g. new stalk grades, 6-DOF native stalks, saddle-point
//! blocks, or edge tensors), adapt this projection forward to match GEODE — never constrain GEODE
//! to stay compatible with legacy `WorldArena` graph layouts.

use std::collections::{HashMap, HashSet};

use gauge_geom::dec::CsrMatrix;

use crate::accel::{
    AmortizedDeflationCache, OwnedBnnDeflatedOperator, PhysicsAccelerator, PhysicsCouplingKind,
    PhysicsEdge, PhysicsGraph, PhysicsNodeKind, SimSolveError, SimSolveResult, SolverBackendKind,
    SpdOperator,
};
use crate::port_hamiltonian::{
    ContactAlSsnConfig, ContactAlSsnSolution, ContactDeflationCtx, MatrixFreeContactAlSsn,
};

use super::sync::{finalize_physics_graph, graph_to_csr_and_floor};
use super::{ArenaEventKind, BodyKind, NodeKind, WorldArena};

/// Canonical 2-domain physics operator partition over [`WorldArena`].
///
/// Splits every physical degree of freedom cleanly with zero overlap:
/// - [`Self::ZeroModel`]: exact $O(1)$/$O(n)$ closed-form or explicit analytical dynamics where a
///   learned preconditioner adds no mathematical value (Featherstone ABA internal robot trees,
///   free-flight non-contact SE(3) rigid bodies, static/kinematic obstacles, and explicit APIC-MPM
///   particles).
/// - [`Self::Geode`]: unified GEODE 0006 BNN Deflation & GENERIC Mori–Zwanzig Neural Operator
///   covering every coupled, ill-conditioned, or multi-scale subsystem (DEC cloth, 1D Cosserat
///   rods, contacting/coupled dynamic rigid bodies & fracture clusters, Coupled PHS Dirac ports,
///   implicit iMPM, and coarse-brick 3D fluid/FSI/SGS grids).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArenaSolverDomain {
    ZeroModel,
    Geode,
}

/// Role of a node inside a GEODE physics graph produced by [`WorldArena::to_geode_active_graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GeodeNodeRole {
    /// Free variational / SPD unknown (`free_mask = true` unless pinned by `mass <= 0`):
    /// cloth vertices, Cosserat rod nodes, and contacting/coupled dynamic rigid bodies.
    DynamicDof,
    /// Pinned boundary carrying contact/coupling stiffness (`free_mask = false`) without violating
    /// external solver constraints (kinematic/static obstacles, and `ArticulationLink`s whose
    /// internal joint tree stays owned by Featherstone ABA).
    ContactBoundary,
}

/// Inspectable 2-domain entity and node counts for a [`WorldArena`] snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaDispatchSummary {
    pub zero_model_bodies: usize,
    pub geode_bodies: usize,
    pub articulation_aba_only_links: usize,
    pub articulation_contact_boundaries: usize,
    pub zero_model_nodes: usize,
    pub geode_nodes: usize,
    pub geode_fluid_grid_active: bool,
    pub active_contact_events: usize,
}

/// Compact active-domain index map produced by [`WorldArena::to_geode_active_graph`].
///
/// Entries are `None` for entities owned exclusively by [`ArenaSolverDomain::ZeroModel`]
/// (e.g. idle Featherstone ABA links, free-flight non-contact rigids, and explicit MPM particles).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldArenaActiveGeodeMap {
    pub body_lin_node: Vec<Option<u32>>,
    pub body_ang_node: Vec<Option<u32>>,
    pub sim_node: Vec<Option<u32>>,
    /// Per-graph-node role (`len == graph.num_nodes`): [`GeodeNodeRole::DynamicDof`] vs
    /// [`GeodeNodeRole::ContactBoundary`].
    pub node_roles: Vec<GeodeNodeRole>,
}

pub(super) const MAT3_EYE: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

#[inline]
fn mat3_diag(s: f32) -> [f32; 9] {
    [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s]
}

#[inline]
pub(super) fn safe_unit3(v: [f32; 3], fallback: [f32; 3]) -> ([f32; 3], f32) {
    let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if n2.is_finite() && n2 > 1e-16 {
        let len = n2.sqrt();
        ([v[0] / len, v[1] / len, v[2] / len], len)
    } else {
        (fallback, 0.0)
    }
}

/// Convert a `[qx, qy, qz, qw]` quaternion to a row-major 3×3 orthogonal rotation matrix `R`.
#[inline]
fn quat_to_rot3(q: [f32; 4]) -> [f32; 9] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !(n2.is_finite() && n2 > 1e-16) {
        return MAT3_EYE;
    }
    let inv = 1.0 / n2.sqrt();
    let (x, y, z, w) = (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    [
        1.0 - 2.0 * (yy + zz),
        2.0 * (xy - wz),
        2.0 * (xz + wy),
        2.0 * (xy + wz),
        1.0 - 2.0 * (xx + zz),
        2.0 * (yz - wx),
        2.0 * (xz - wy),
        2.0 * (yz + wx),
        1.0 - 2.0 * (xx + yy),
    ]
}

/// Compute world-space rotational inertia mass block `(free, (1/dt^2) * R diag(I_x, I_y, I_z) R^T)`.
fn world_inertia_mass_block(
    rot_quat: [f32; 4],
    inv_inertia_local: [f32; 3],
    body_dynamic: bool,
    inv_dt2: f32,
) -> (bool, [f32; 9]) {
    if !body_dynamic {
        return (false, MAT3_EYE);
    }
    let mut max_i = 0.0f32;
    let mut i_loc = [0.0f32; 3];
    let mut any_pos = false;
    for a in 0..3 {
        let inv_i = inv_inertia_local[a];
        if inv_i.is_finite() && inv_i > 1e-12 {
            let val = 1.0 / inv_i;
            i_loc[a] = val;
            max_i = max_i.max(val);
            any_pos = true;
        }
    }
    if !any_pos {
        return (false, MAT3_EYE);
    }
    // Any locked principal axis on a partially dynamic body receives a stiff finite inertia so
    // the 3x3 world-space tensor stays strictly SPD.
    let locked_i = (max_i * 1.0e4).max(1.0);
    for val in &mut i_loc {
        if *val <= 0.0 {
            *val = locked_i;
        }
    }
    let r = quat_to_rot3(rot_quat);
    let mut iw = [0.0f32; 9];
    for row in 0..3 {
        for col in 0..3 {
            let mut acc = 0.0f32;
            for k in 0..3 {
                acc += r[row * 3 + k] * i_loc[k] * r[col * 3 + k];
            }
            iw[row * 3 + col] = acc * inv_dt2;
        }
    }
    // Enforce exact floating-point symmetry for downstream eigensolvers.
    let s01 = 0.5 * (iw[1] + iw[3]);
    let s02 = 0.5 * (iw[2] + iw[6]);
    let s12 = 0.5 * (iw[5] + iw[7]);
    iw[1] = s01;
    iw[3] = s01;
    iw[2] = s02;
    iw[6] = s02;
    iw[5] = s12;
    iw[7] = s12;
    (true, iw)
}

impl WorldArena {
    /// Collect `BodySoA` entity IDs (`flags_owner[b][1]`) participating in active contact events.
    pub fn active_contact_entities(&self) -> HashSet<u32> {
        let mut set = HashSet::new();
        for ev in &self.obs_out.events {
            if matches!(
                ev.kind,
                ArenaEventKind::RigidContact
                    | ArenaEventKind::ArticulationContact
                    | ArenaEventKind::ContinuumImpact
            ) && ev.impulse_ns.is_finite()
                && ev.impulse_ns > 0.0
            {
                set.insert(ev.body_a);
                set.insert(ev.body_b);
            }
        }
        set
    }

    /// Classify `BodySoA[body_idx]` into its canonical 2-domain [`ArenaSolverDomain`].
    pub fn body_solver_domain(
        &self,
        body_idx: usize,
        in_contact_or_coupling: bool,
    ) -> ArenaSolverDomain {
        if !in_contact_or_coupling || body_idx >= self.bodies.flags_owner.len() {
            return ArenaSolverDomain::ZeroModel;
        }
        ArenaSolverDomain::Geode
    }

    /// Classify `NodeSoA[node_idx]` into its canonical 2-domain [`ArenaSolverDomain`].
    pub fn node_solver_domain(&self, node_idx: usize) -> ArenaSolverDomain {
        let Some(ko) = self.nodes.kind_owner.get(node_idx) else {
            return ArenaSolverDomain::ZeroModel;
        };
        if ko[0] == NodeKind::ClothVertex as u32 || ko[0] == NodeKind::CosseratRodNode as u32 {
            ArenaSolverDomain::Geode
        } else {
            ArenaSolverDomain::ZeroModel
        }
    }

    /// Canonical domain for this arena's coarse-brick fluid/thermal/acoustic grid (`GridBrickPool`):
    /// unified into [`ArenaSolverDomain::Geode`] via GEODE 0006 operator deflation & Mori–Zwanzig closure.
    pub const fn grid_solver_domain(&self) -> ArenaSolverDomain {
        ArenaSolverDomain::Geode
    }

    /// Summarize how all bodies, nodes, grids, and contact events in this [`WorldArena`] partition
    /// across the 2 canonical solver domains (`ZeroModel` vs `Geode`).
    pub fn dispatch_summary(&self) -> ArenaDispatchSummary {
        let active_contacts = self.active_contact_entities();
        let mut s = ArenaDispatchSummary {
            geode_fluid_grid_active: self.grid.dims != [0; 3] || self.grid.active_bricks > 0,
            active_contact_events: self
                .obs_out
                .events
                .iter()
                .filter(|ev| {
                    matches!(
                        ev.kind,
                        ArenaEventKind::RigidContact
                            | ArenaEventKind::ArticulationContact
                            | ArenaEventKind::ContinuumImpact
                    ) && ev.impulse_ns.is_finite()
                        && ev.impulse_ns > 0.0
                })
                .count(),
            ..ArenaDispatchSummary::default()
        };
        for b in 0..self.bodies.len() {
            let fo = self.bodies.flags_owner[b];
            let in_contact = active_contacts.contains(&fo[1]);
            let is_art = fo[0] == BodyKind::ArticulationLink as u32;
            match self.body_solver_domain(b, in_contact) {
                ArenaSolverDomain::ZeroModel => {
                    s.zero_model_bodies += 1;
                    if is_art {
                        s.articulation_aba_only_links += 1;
                    }
                }
                ArenaSolverDomain::Geode => {
                    s.geode_bodies += 1;
                    if is_art {
                        s.articulation_contact_boundaries += 1;
                    }
                }
            }
        }
        for i in 0..self.nodes.len() {
            match self.node_solver_domain(i) {
                ArenaSolverDomain::Geode => s.geode_nodes += 1,
                ArenaSolverDomain::ZeroModel => s.zero_model_nodes += 1,
            }
        }
        s
    }

    /// Build a live SPD preconditioner directly over the active [`ArenaSolverDomain::Geode`]
    /// multiphysics graph (`to_geode_active_graph`) whenever a non-ZeroModel `accel` is supplied.
    /// Automatically uses standalone `GEODE 0006` BNN SPD deflation when legacy Sheaf is absent.
    pub fn build_geode_active_operator(
        &self,
        extra_edges: &[PhysicsEdge],
        g_phys: &[[f32; 3]],
        accel: &dyn PhysicsAccelerator,
    ) -> Option<SimSolveResult<(Box<dyn SpdOperator>, WorldArenaActiveGeodeMap)>> {
        let mut one_shot = AmortizedDeflationCache::default();
        self.build_geode_deflated_operator(extra_edges, g_phys, accel, &mut one_shot)
    }

    /// Build a `GEODE 0006` amortized BNN-deflated SPD preconditioner over the active
    /// [`ArenaSolverDomain::Geode`] graph.
    pub fn build_geode_deflated_operator(
        &self,
        extra_edges: &[PhysicsEdge],
        _g_phys: &[[f32; 3]],
        accel: &dyn PhysicsAccelerator,
        cache: &mut AmortizedDeflationCache,
    ) -> Option<SimSolveResult<(Box<dyn SpdOperator>, WorldArenaActiveGeodeMap)>> {
        if accel.descriptor().kind == SolverBackendKind::ZeroModel {
            return None;
        }
        let (graph, map) = self.to_geode_active_graph(extra_edges);
        if graph.num_nodes == 0 {
            return None;
        }
        let (_, spec, _) = match graph_to_csr_and_floor(&graph) {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        let basis = cache.get_or_build(&spec, accel, &[])?.clone();
        let bnn: Box<dyn SpdOperator> =
            Box::new(OwnedBnnDeflatedOperator::new(spec, basis, None, true));
        Some(Ok((bnn, map)))
    }

    /// Solve unilateral contact ($C u \ge g$) over this arena's active SPD multiphysics operator
    /// via [`MatrixFreeContactAlSsn`], reusing `cache` for amortized `GEODE 0006` BNN deflation
    /// (with contact-patch $V_{\partial\mathcal{A}}$ augmentation and Lanczos–Sturm Ritz injection)
    /// and deriving the exact mass-inertia spectral floor $M/\Delta t^2$ for Prager–Synge dual certification.
    pub fn solve_unilateral_contact_al_ssn(
        &self,
        extra_edges: &[PhysicsEdge],
        f_rhs: &[f64],
        constraint: (&CsrMatrix, &[f64]),
        accel: &dyn PhysicsAccelerator,
        cache: &mut AmortizedDeflationCache,
        cfg: ContactAlSsnConfig,
    ) -> SimSolveResult<ContactAlSsnSolution> {
        let (c_mat, gap) = constraint;
        let (graph, _) = self.to_geode_active_graph(extra_edges);
        if graph.num_nodes == 0 {
            return Err(SimSolveError::InvalidInput(
                "WorldArena has no active GEODE nodes for unilateral contact solve".to_owned(),
            ));
        }
        let (k_mat, spec, mass_floor) = graph_to_csr_and_floor(&graph)?;
        let pos64: Vec<[f64; 3]> = graph
            .node_pos
            .as_ref()
            .map(|ps| {
                ps.iter()
                    .map(|p| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])])
                    .collect()
            })
            .unwrap_or_else(|| vec![[0.0; 3]; graph.num_nodes]);
        let v_null = crate::accel::rigid_body_nullspace_3dof(&pos64, &spec.free_mask);
        if let Some(basis) = cache.get_or_build(&spec, accel, &v_null).cloned() {
            let ctx = ContactDeflationCtx {
                base_spec: &spec,
                base_basis: &basis,
                local_precond: None,
                spd_floor_diag: Some(&mass_floor),
            };
            return MatrixFreeContactAlSsn::solve_with_deflation(
                &k_mat, f_rhs, c_mat, gap, &ctx, cfg,
            );
        }
        MatrixFreeContactAlSsn::solve_with_floor(
            &k_mat,
            f_rhs,
            c_mat,
            gap,
            None,
            Some(&mass_floor),
            cfg,
        )
    }

    /// Build active unilateral contact rows directly from `self.obs_out.events` (`RigidContact`,
    /// `ArticulationContact`, `ContinuumImpact`) and execute [`Self::solve_unilateral_contact_al_ssn`].
    pub fn solve_active_contacts_al_ssn(
        &self,
        extra_edges: &[PhysicsEdge],
        f_rhs: &[f64],
        accel: &dyn PhysicsAccelerator,
        cache: &mut AmortizedDeflationCache,
        cfg: ContactAlSsnConfig,
    ) -> SimSolveResult<Option<ContactAlSsnSolution>> {
        let (graph, map) = self.to_geode_active_graph(extra_edges);
        if graph.num_nodes == 0 {
            return Ok(None);
        }
        let mut entity_to_body: HashMap<u32, usize> = HashMap::with_capacity(self.bodies.len());
        for (b, fo) in self.bodies.flags_owner.iter().enumerate() {
            entity_to_body.entry(fo[1]).or_insert(b);
        }
        let (mut c_trip, mut gap) = (Vec::new(), Vec::new());
        for ev in &self.obs_out.events {
            if !matches!(
                ev.kind,
                ArenaEventKind::RigidContact
                    | ArenaEventKind::ArticulationContact
                    | ArenaEventKind::ContinuumImpact
            ) || !(ev.impulse_ns.is_finite() && ev.impulse_ns > 0.0)
            {
                continue;
            }
            let na = entity_to_body
                .get(&ev.body_a)
                .and_then(|&b| map.body_lin_node[b]);
            let nb = entity_to_body
                .get(&ev.body_b)
                .and_then(|&b| map.body_lin_node[b]);
            let (n_unit, _) = safe_unit3(
                [
                    ev.normal[0] as f32,
                    ev.normal[1] as f32,
                    ev.normal[2] as f32,
                ],
                [0.0, 1.0, 0.0],
            );
            let row = gap.len();
            let mut added = false;
            if let Some(ia) = na
                && graph.free_mask[ia as usize]
            {
                for (a, &nu) in n_unit.iter().enumerate() {
                    c_trip.push((row, ia as usize * 3 + a, f64::from(nu)));
                }
                added = true;
            }
            if let Some(ib) = nb
                && nb != na
                && graph.free_mask[ib as usize]
            {
                for (a, &nu) in n_unit.iter().enumerate() {
                    c_trip.push((row, ib as usize * 3 + a, -f64::from(nu)));
                }
                added = true;
            }
            if added {
                gap.push(0.0);
            }
        }
        if gap.is_empty() {
            return Ok(None);
        }
        let c_mat = CsrMatrix::from_triplets(gap.len(), graph.num_nodes * 3, &c_trip)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        self.solve_unilateral_contact_al_ssn(extra_edges, f_rhs, (&c_mat, &gap), accel, cache, cfg)
            .map(Some)
    }

    /// Production contact-patch unilateral projection over this arena's active contact events,
    /// building inertial momentum loads $f = (m / \Delta t) v$ on active dynamic bodies and
    /// invoking [`Self::solve_active_contacts_al_ssn`].
    pub fn step_active_contacts_al_ssn(
        &self,
        accel: &dyn PhysicsAccelerator,
        cache: &mut AmortizedDeflationCache,
        cfg: ContactAlSsnConfig,
    ) -> SimSolveResult<Option<ContactAlSsnSolution>> {
        let (graph, map) = self.to_geode_active_graph(&[]);
        if self.obs_out.events.is_empty() || graph.num_nodes == 0 {
            return Ok(None);
        }
        let dt = f64::from(self.header.dt).max(1e-4);
        let mut f_rhs = vec![0.0; graph.num_nodes * 3];
        for (b, &node_opt) in map.body_lin_node.iter().enumerate() {
            let inv_m = f64::from(self.bodies.pos_inv_mass[b][3]);
            if let Some(nid) = node_opt
                && graph.free_mask[nid as usize]
                && inv_m > 0.0
            {
                let s = 1.0 / (inv_m * dt);
                for (a, &va) in self.bodies.lin_vel_fric[b][..3].iter().enumerate() {
                    f_rhs[nid as usize * 3 + a] = s * f64::from(va);
                }
            }
        }
        self.solve_active_contacts_al_ssn(&[], &f_rhs, accel, cache, cfg)
    }

    /// Execute unilateral contact projection in the exact operator $K$-metric
    /// ($\min_{C u \ge 0} \frac{1}{2}(u - u_0)^\top K (u - u_0)$ with $u_0 = \Delta t\, v_0$)
    /// and write back certified non-penetrating velocities ($v_{\text{safe}} = u_{\text{safe}} / \Delta t$)
    /// onto matching dynamic [`crate::RigidBody`]s whenever unilateral contact multipliers are active.
    pub fn step_active_contacts_al_ssn_with_writeback(
        &self,
        accel: &dyn PhysicsAccelerator,
        cache: &mut AmortizedDeflationCache,
        cfg: ContactAlSsnConfig,
        rigid_bodies: &mut [crate::RigidBody],
    ) -> SimSolveResult<Option<ContactAlSsnSolution>> {
        let (graph, map) = self.to_geode_active_graph(&[]);
        if self.obs_out.events.is_empty() || graph.num_nodes == 0 {
            return Ok(None);
        }
        let dt = f64::from(self.header.dt).max(1e-4);
        let (k_mat, _, _) = graph_to_csr_and_floor(&graph)?;
        let mut u0 = vec![0.0; graph.num_nodes * 3];
        for (b, &node_opt) in map.body_lin_node.iter().enumerate() {
            let inv_m = f64::from(self.bodies.pos_inv_mass[b][3]);
            if let Some(nid) = node_opt
                && graph.free_mask[nid as usize]
                && inv_m > 0.0
            {
                for (a, &va) in self.bodies.lin_vel_fric[b][..3].iter().enumerate() {
                    u0[nid as usize * 3 + a] = dt * f64::from(va);
                }
            }
        }
        let mut f_rhs = vec![0.0; graph.num_nodes * 3];
        k_mat
            .apply(&u0, &mut f_rhs)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let Some(sol) = self.solve_active_contacts_al_ssn(&[], &f_rhs, accel, cache, cfg)? else {
            return Ok(None);
        };
        let has_active_contact = sol.lambda.iter().any(|&l| l.is_finite() && l > 1e-12);
        if sol.certified && has_active_contact && sol.u_safe.len() == graph.num_nodes * 3 {
            let inv_dt = 1.0 / dt;
            for (b, &node_opt) in map.body_lin_node.iter().enumerate() {
                if self.bodies.flags_owner[b][0] != BodyKind::Rigid as u32 {
                    continue;
                }
                let bi = self.bodies.flags_owner[b][3] as usize;
                if let Some(nid) = node_opt
                    && graph.free_mask[nid as usize]
                    && let Some(rb) = rigid_bodies.get_mut(bi)
                    && rb.is_dynamic()
                {
                    let base = nid as usize * 3;
                    let v_safe = [
                        sol.u_safe[base] * inv_dt,
                        sol.u_safe[base + 1] * inv_dt,
                        sol.u_safe[base + 2] * inv_dt,
                    ];
                    if v_safe.iter().all(|v| v.is_finite()) {
                        rb.twist.v = v_safe;
                    }
                }
            }
        }
        Ok(Some(sol))
    }

    /// Project only active [`ArenaSolverDomain::Geode`] entities (intrinsic cloth/rod nodes
    /// plus bodies promoted via active contact events or `extra_edges`) into a compact
    /// [`PhysicsGraph`] with Track 7A `rigid_pairs` for dynamic 6-DOF bodies.
    pub fn to_geode_active_graph(
        &self,
        extra_edges: &[PhysicsEdge],
    ) -> (PhysicsGraph, WorldArenaActiveGeodeMap) {
        let dt = if self.header.dt.is_finite() {
            self.header.dt.max(1e-6)
        } else {
            1.0 / 60.0
        };
        let inv_dt2 = 1.0 / (dt * dt);
        let nb = self.bodies.len();
        let nn = self.nodes.len();
        let active_contacts = self.active_contact_entities();

        let mut coupled_bodies = vec![false; nb];
        for e in extra_edges {
            for idx in [e.src as usize, e.dst as usize] {
                if idx < nb {
                    coupled_bodies[idx] = true;
                } else if idx < 2 * nb {
                    coupled_bodies[idx - nb] = true;
                }
            }
        }
        let [gnx, gny, gnz] = [
            self.grid.dims[0] as usize,
            self.grid.dims[1] as usize,
            self.grid.dims[2] as usize,
        ];
        let (bnx, bny, bnz) = (gnx.div_ceil(4), gny.div_ceil(4), gnz.div_ceil(4));
        let brick_h = 4.0 * self.grid.voxel_size.max(1e-4);
        let brick_rad = 0.87 * brick_h;
        let active_bricks_raw: Vec<(usize, usize, usize, [f32; 3], f32)> = if gnx > 0
            && gny > 0
            && gnz > 0
            && self.grid.voxel_size > 0.0
            && self.grid.cell_summary.len() == bnx * bny * bnz
            && self.grid.active_bricks > 0
        {
            (0..bnz)
                .flat_map(|bz| {
                    (0..bny).flat_map(move |by| {
                        (0..bnx).filter_map(move |bx| {
                            let bm = self.grid.cell_summary[bx + bnx * (by + bny * bz)][3];
                            (bm > 0.0).then(|| {
                                (
                                    bx,
                                    by,
                                    bz,
                                    [
                                        self.grid.origin[0] + (bx as f32 + 0.5) * brick_h,
                                        self.grid.origin[1] + (by as f32 + 0.5) * brick_h,
                                        self.grid.origin[2] + (bz as f32 + 0.5) * brick_h,
                                    ],
                                    bm,
                                )
                            })
                        })
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        for b in 0..nb {
            let (p, r2) = (
                self.bodies.pos_inv_mass[b],
                (self.bodies.extents_radius[b][3].max(0.05) + brick_rad).powi(2),
            );
            if active_bricks_raw.iter().any(|&(_, _, _, bc, _)| {
                (p[0] - bc[0]).powi(2) + (p[1] - bc[1]).powi(2) + (p[2] - bc[2]).powi(2) <= r2
            }) {
                coupled_bodies[b] = true;
            }
        }

        let mut body_lin_node = vec![None; nb];
        let mut body_ang_node = vec![None; nb];
        let mut sim_node = vec![None; nn];
        let mut node_roles = Vec::new();
        let mut node_kind = Vec::new();
        let mut free_mask = Vec::new();
        let mut d_mass = Vec::new();
        let mut node_pos = Vec::new();
        let mut rigid_pairs = Vec::new();

        for b in 0..nb {
            let fo = self.bodies.flags_owner[b];
            if self.body_solver_domain(b, active_contacts.contains(&fo[1]) || coupled_bodies[b])
                != ArenaSolverDomain::Geode
            {
                continue;
            }
            let (is_art, is_kin) = (
                fo[0] == BodyKind::ArticulationLink as u32,
                fo[0] == BodyKind::KinematicSolid as u32,
            );
            let (pm, inv_m) = (self.bodies.pos_inv_mass[b], self.bodies.pos_inv_mass[b][3]);
            let (pos, body_dynamic) = (
                [pm[0], pm[1], pm[2]],
                !is_art && !is_kin && inv_m.is_finite() && inv_m > 0.0,
            );
            let lin_id = node_kind.len() as u32;
            body_lin_node[b] = Some(lin_id);
            node_kind.push(PhysicsNodeKind::RigidLinear);
            node_pos.push(pos);
            if body_dynamic {
                node_roles.push(GeodeNodeRole::DynamicDof);
                free_mask.push(true);
                d_mass.push(mat3_diag(inv_dt2 / inv_m));
                let ang_id = node_kind.len() as u32;
                body_ang_node[b] = Some(ang_id);
                node_kind.push(PhysicsNodeKind::RigidAngular);
                node_pos.push(pos);
                let inv_i = self.bodies.inv_inertia_shape[b];
                let (ang_free, iw_block) = world_inertia_mass_block(
                    self.bodies.rot_quat[b],
                    [inv_i[0], inv_i[1], inv_i[2]],
                    true,
                    inv_dt2,
                );
                if ang_free {
                    rigid_pairs.push([lin_id, ang_id]);
                }
                node_roles.push(if ang_free {
                    GeodeNodeRole::DynamicDof
                } else {
                    GeodeNodeRole::ContactBoundary
                });
                free_mask.push(ang_free);
                d_mass.push(iw_block);
            } else {
                node_roles.push(GeodeNodeRole::ContactBoundary);
                free_mask.push(false);
                d_mass.push(MAT3_EYE);
            }
        }

        for i in 0..nn {
            if self.node_solver_domain(i) != ArenaSolverDomain::Geode {
                continue;
            }
            sim_node[i] = Some(node_kind.len() as u32);
            node_kind.push(
                if self.nodes.kind_owner[i][0] == NodeKind::CosseratRodNode as u32 {
                    PhysicsNodeKind::CosseratRod
                } else {
                    PhysicsNodeKind::Deformable
                },
            );
            let pm = self.nodes.pos_mass[i];
            node_pos.push([pm[0], pm[1], pm[2]]);
            if pm[3].is_finite() && pm[3] > 0.0 {
                node_roles.push(GeodeNodeRole::DynamicDof);
                free_mask.push(true);
                d_mass.push(mat3_diag(pm[3] * inv_dt2));
            } else {
                node_roles.push(GeodeNodeRole::ContactBoundary);
                free_mask.push(false);
                d_mass.push(MAT3_EYE);
            }
        }

        let remap = |canon: u32| -> Option<u32> {
            let idx = canon as usize;
            if idx < nb {
                body_lin_node[idx]
            } else if idx < 2 * nb {
                body_ang_node[idx - nb]
            } else if idx < 2 * nb + nn {
                sim_node[idx - 2 * nb]
            } else {
                None
            }
        };
        let mut entity_to_body: HashMap<u32, usize> = HashMap::with_capacity(nb);
        for (b, fo) in self.bodies.flags_owner.iter().enumerate() {
            entity_to_body.entry(fo[1]).or_insert(b);
        }
        let mut raw_edges: Vec<PhysicsEdge> =
            Vec::with_capacity(extra_edges.len() + self.obs_out.events.len());
        for &e in extra_edges {
            let (Some(ms), Some(md)) = (remap(e.src), remap(e.dst)) else {
                continue;
            };
            if ms == md || !(e.stiffness.is_finite() && e.stiffness > 0.0) {
                continue;
            }
            let (u, v, sign) = if ms < md {
                (ms, md, 1.0f32)
            } else {
                (md, ms, -1.0f32)
            };
            let (dir, _) = safe_unit3(
                [
                    sign * e.edge_dir[0],
                    sign * e.edge_dir[1],
                    sign * e.edge_dir[2],
                ],
                [1.0, 0.0, 0.0],
            );
            raw_edges.push(PhysicsEdge {
                src: u,
                dst: v,
                stiffness: e.stiffness,
                stiffness_rot: if e.stiffness_rot.is_finite() {
                    e.stiffness_rot.max(0.0)
                } else {
                    0.0
                },
                rest_len: if e.rest_len.is_finite() {
                    e.rest_len.max(0.0)
                } else {
                    0.0
                },
                edge_dir: dir,
                strain: if e.strain.is_finite() {
                    e.strain.clamp(-5.0, 5.0)
                } else {
                    0.0
                },
                kind: e.kind,
                iso_ratio: e.iso_ratio.clamp(0.0, 1.0),
                aniso: e.aniso,
                midpoint: e.midpoint,
            });
        }
        self.push_contact_event_edges(dt, &entity_to_body, &|b| body_lin_node[b], &mut raw_edges);

        if !active_bricks_raw.is_empty() {
            let mut brick_node = vec![None::<u32>; bnx * bny * bnz];
            let mut b_nids = Vec::with_capacity(active_bricks_raw.len());
            for &(bx, by, bz, bc, bm) in &active_bricks_raw {
                let nid = node_kind.len() as u32;
                brick_node[bx + bnx * (by + bny * bz)] = Some(nid);
                node_kind.push(PhysicsNodeKind::ScalarField);
                free_mask.push(true);
                node_roles.push(GeodeNodeRole::DynamicDof);
                d_mass.push(mat3_diag((bm * inv_dt2).clamp(1e-3, 1e8)));
                node_pos.push(bc);
                b_nids.push(nid);
            }
            let push_fsi =
                |raw_edges: &mut Vec<PhysicsEdge>, a: u32, b: u32, dp: [f32; 3], k: f32| {
                    let (dir, dist) = safe_unit3(dp, [0.0, 1.0, 0.0]);
                    raw_edges.push(PhysicsEdge::new(
                        [a.min(b), a.max(b)],
                        k,
                        dist.max(1e-3),
                        if a < b {
                            dir
                        } else {
                            [-dir[0], -dir[1], -dir[2]]
                        },
                        0.0,
                        PhysicsCouplingKind::FsiCouple,
                        0.0,
                    ));
                };
            for (&(bx, by, bz, bc, bm), &nid) in active_bricks_raw.iter().zip(&b_nids) {
                let k_fsi = (bm * inv_dt2).clamp(1.0, 1e6);
                for (dx, dy, dz, axis) in [
                    (1usize, 0, 0, [1.0, 0.0, 0.0]),
                    (0, 1, 0, [0.0, 1.0, 0.0]),
                    (0, 0, 1, [0.0, 0.0, 1.0]),
                ] {
                    if bx + dx < bnx
                        && by + dy < bny
                        && bz + dz < bnz
                        && let Some(nbr) =
                            brick_node[(bx + dx) + bnx * ((by + dy) + bny * (bz + dz))]
                    {
                        raw_edges.push(PhysicsEdge::new(
                            [nid.min(nbr), nid.max(nbr)],
                            k_fsi,
                            brick_h,
                            axis,
                            0.0,
                            PhysicsCouplingKind::ScalarFlux,
                            1.0,
                        ));
                    }
                }
                for (b, &bn_opt) in body_lin_node.iter().enumerate() {
                    if let Some(bn) = bn_opt {
                        let p = self.bodies.pos_inv_mass[b];
                        let dp = [bc[0] - p[0], bc[1] - p[1], bc[2] - p[2]];
                        let r = self.bodies.extents_radius[b][3].max(0.05) + brick_rad;
                        if dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2] <= r * r {
                            push_fsi(&mut raw_edges, bn, nid, dp, k_fsi);
                        }
                    }
                }
                let r_sim2 = (1.25 * brick_h).powi(2);
                for (i, &sn_opt) in sim_node.iter().enumerate() {
                    if let Some(sn) = sn_opt {
                        let p = self.nodes.pos_mass[i];
                        let dp = [bc[0] - p[0], bc[1] - p[1], bc[2] - p[2]];
                        if dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2] <= r_sim2 {
                            push_fsi(&mut raw_edges, sn, nid, dp, k_fsi);
                        }
                    }
                }
            }
        }

        let mut graph = finalize_physics_graph(node_kind, free_mask, d_mass, node_pos, raw_edges);
        attach_rigid_pairs_6dof(&mut graph, rigid_pairs);
        (
            graph,
            WorldArenaActiveGeodeMap {
                body_lin_node,
                body_ang_node,
                sim_node,
                node_roles,
            },
        )
    }

    fn push_contact_event_edges(
        &self,
        dt: f32,
        entity_to_body: &HashMap<u32, usize>,
        body_node: &dyn Fn(usize) -> Option<u32>,
        raw_edges: &mut Vec<PhysicsEdge>,
    ) {
        for ev in &self.obs_out.events {
            if !matches!(
                ev.kind,
                ArenaEventKind::RigidContact
                    | ArenaEventKind::ArticulationContact
                    | ArenaEventKind::ContinuumImpact
            ) {
                continue;
            }
            let (Some(&ba), Some(&bb)) = (
                entity_to_body.get(&ev.body_a),
                entity_to_body.get(&ev.body_b),
            ) else {
                continue;
            };
            if ba == bb || !(ev.impulse_ns.is_finite() && ev.impulse_ns > 0.0) {
                continue;
            }
            let (Some(na), Some(nb_node)) = (body_node(ba), body_node(bb)) else {
                continue;
            };
            let (u, v, sign) = if na < nb_node {
                (na, nb_node, 1.0f32)
            } else {
                (nb_node, na, -1.0f32)
            };
            let va = self.bodies.lin_vel_fric[ba];
            let vb = self.bodies.lin_vel_fric[bb];
            let dv = [vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]];
            let rel_vel = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
            let k_raw = (ev.impulse_ns.abs() as f32) / (dt * rel_vel.max(1e-3));
            let k = if k_raw.is_finite() {
                k_raw.clamp(1e-3, 1.0e9)
            } else {
                1.0e6
            };
            let pa = self.bodies.pos_inv_mass[ba];
            let pb = self.bodies.pos_inv_mass[bb];
            let dp = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let dist = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt();
            let (dir, _) = safe_unit3(
                [
                    sign * ev.normal[0] as f32,
                    sign * ev.normal[1] as f32,
                    sign * ev.normal[2] as f32,
                ],
                [0.0, 1.0, 0.0],
            );
            let mut edge = PhysicsEdge::new(
                [u, v],
                k,
                dist.max(1e-4),
                dir,
                0.0,
                PhysicsCouplingKind::Contact,
                0.05,
            );
            edge.midpoint = Some([ev.pos[0] as f32, ev.pos[1] as f32, ev.pos[2] as f32]);
            raw_edges.push(edge);
        }
    }
}

fn attach_rigid_pairs_6dof(graph: &mut PhysicsGraph, rigid_pairs: Vec<[u32; 2]>) {
    if rigid_pairs.is_empty() {
        return;
    }
    let d_rigid6: Vec<[f32; 36]> = rigid_pairs
        .iter()
        .map(|&[li, ai]| {
            let (dl, da) = (graph.d_phys[li as usize], graph.d_phys[ai as usize]);
            let mut blk = [0.0f32; 36];
            for r in 0..3 {
                for c in 0..3 {
                    blk[r * 6 + c] = dl[r * 3 + c];
                    blk[(r + 3) * 6 + (c + 3)] = da[r * 3 + c];
                }
            }
            blk
        })
        .collect();
    graph.rigid_pairs = Some(rigid_pairs);
    graph.d_rigid6 = Some(d_rigid6);
}

#[cfg(test)]
mod tests {
    use gauge_geom::lie::{Quat, Se3};

    use super::*;
    use crate::accel::{
        DimensionlessOperatorSpec, MoriZwanzigClosureReport, SolverBackendKind, SolverDescriptor,
    };
    use crate::arena::{ArenaEventKind, ArenaImpulseEvent, BodyKind};
    use crate::coupling::CoupledMultiphysicsWorld;
    use crate::rod::{CosseratRod, CosseratRodConfig};
    use crate::surface::SurfaceMeshSpec;
    use crate::world::{RigidBody, DEFAULT_STEP_FLICKS};

    struct MockArenaAccel;
    impl PhysicsAccelerator for MockArenaAccel {
        fn descriptor(&self) -> SolverDescriptor {
            SolverDescriptor {
                id: "test.arena.geode0006".into(),
                name: "MockArenaGeode0006".into(),
                kind: SolverBackendKind::EmbeddedAccelerator,
                deterministic: true,
                version: "0006".into(),
            }
        }
        fn build_deflation_basis(
            &self,
            op: &crate::accel::DimensionlessOperatorSpec,
            v_null: &[Vec<f64>],
        ) -> Option<SimSolveResult<crate::accel::DeflationBasis>> {
            let col: Vec<f64> = (0..op.n).map(|i| 1.0 + 0.05 * (i as f64)).collect();
            Some(crate::accel::DeflationBasis::from_raw_columns(
                op,
                &[col],
                v_null,
                1,
                2.0 / 3.0,
            ))
        }
    }

    #[test]
    fn world_arena_rotated_nonspherical_inertia_is_exact_symmetric_spd() {
        let mut arena = WorldArena::new();
        let rot = Quat::from_axis_angle([0.3, -0.7, 0.6], 1.15);
        let inv_inertia = [0.5f32, 0.125, 2.0];
        let dt = 0.02f32;
        let inv_dt2 = 1.0 / (dt * dt);

        arena.bodies.push_body(
            Se3::new(rot, [1.0, 2.0, -0.5]),
            0.25,
            [0.0; 3],
            [0.0; 3],
            0.5,
            0.2,
            inv_inertia,
            1,
            [0.5, 0.2, 0.1],
            0.55,
            BodyKind::Rigid,
            10,
            0,
            0,
        );
        arena.refresh_header(dt, [0.0, -9.81, 0.0], 1, dt as f64);
        arena.obs_out.push(ArenaImpulseEvent {
            time_sec: dt as f64,
            pos: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            impulse_ns: 1.0,
            body_a: 10,
            body_b: 999,
            material_tag: 0,
            kind: ArenaEventKind::RigidContact,
        });

        let (graph, map) = arena.to_geode_active_graph(&[]);
        assert_eq!(graph.num_nodes, 2);
        assert_eq!(map.body_lin_node, vec![Some(0)]);
        assert_eq!(map.body_ang_node, vec![Some(1)]);
        assert_eq!(graph.node_kind[0], PhysicsNodeKind::RigidLinear);
        assert_eq!(graph.node_kind[1], PhysicsNodeKind::RigidAngular);
        assert_eq!(graph.rigid_pairs.as_deref(), Some(&[[0, 1]][..]));
        assert!(graph.free_mask[0] && graph.free_mask[1]);

        let iw = graph.d_mass.as_ref().unwrap()[1];
        assert!((iw[1] - iw[3]).abs() < 1e-6);
        assert!((iw[2] - iw[6]).abs() < 1e-6);
        assert!((iw[5] - iw[7]).abs() < 1e-6);
        assert!(
            iw[1].abs() + iw[2].abs() + iw[5].abs() > 1e-2 * inv_dt2,
            "rotated non-spherical inertia must have non-zero off-diagonals: {iw:?}"
        );
        let tr = iw[0] + iw[4] + iw[8];
        let expected_tr = (2.0 + 8.0 + 0.5) * inv_dt2;
        assert!(
            (tr - expected_tr).abs() / expected_tr < 1e-5,
            "trace mismatch: got {tr}, expected {expected_tr}"
        );
        for v in [
            [1.0f32, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.6, -0.5, 0.6245],
            [-0.3, 0.8, -0.52],
        ] {
            let mut quad = 0.0f32;
            for r in 0..3 {
                for c in 0..3 {
                    quad += v[r] * iw[r * 3 + c] * v[c];
                }
            }
            assert!(quad > 0.49 * inv_dt2, "inertia not SPD: v^T I v = {quad}");
        }
    }

    #[test]
    fn world_arena_mixed_multiphysics_builds_exact_spd_operator() {
        let mut coupled = CoupledMultiphysicsWorld::default();
        let mut b0 =
            RigidBody::dynamic_box([0.0, 1.0, 0.0], [0.5, -1.0, 0.0], [0.4, 0.2, 0.1], 3.0);
        b0.pose.rot = Quat::from_axis_angle([0.4, 0.6, -0.7], 0.9);
        let b1 = RigidBody::dynamic_sphere([0.5, 1.0, 0.0], [-0.2, 0.3, 0.0], 0.25, 2.0);
        coupled.rigid_bodies.push(b0);
        coupled.rigid_bodies.push(b1);

        let cloth_spec = SurfaceMeshSpec::try_new(
            vec![[0.0, 2.0, 0.0], [0.5, 2.0, 0.0], [0.0, 2.0, 0.5]],
            vec![[0, 1, 2]],
            DEFAULT_STEP_FLICKS,
        )
        .unwrap();
        let cloth_state = cloth_spec.initial_state();
        coupled.cloths.push(crate::coupling::NamedDomain::new(
            "cloth_0",
            crate::coupling::CoupledClothDomain::new(cloth_spec, cloth_state),
        ));
        coupled.rods.push(crate::coupling::NamedDomain::new(
            "rod_0",
            CosseratRod::straight(
                [0.0, 1.5, 0.0],
                [0.4, 1.5, 0.0],
                3,
                CosseratRodConfig::default(),
            ),
        ));

        let mut arena = WorldArena::new();
        arena.sync_from_coupled(&coupled, 1.0 / 60.0, 1, 1.0 / 60.0);

        let eid0 = arena.bodies.flags_owner[0][1];
        let eid1 = arena.bodies.flags_owner[1][1];
        arena.obs_out.push(ArenaImpulseEvent {
            time_sec: 1.0 / 60.0,
            pos: [0.25, 1.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            impulse_ns: 12.0,
            body_a: eid0,
            body_b: eid1,
            material_tag: 0,
            kind: ArenaEventKind::RigidContact,
        });

        let base_sim = (arena.bodies.len() * 2) as u32;
        let extra = vec![
            PhysicsEdge::new(
                [base_sim, base_sim + 1],
                800.0,
                0.5,
                [1.0, 0.0, 0.0],
                0.02,
                PhysicsCouplingKind::Elastic,
                1.0,
            ),
            PhysicsEdge::new(
                [base_sim + 3, base_sim + 4],
                1500.0,
                0.133,
                [1.0, 0.0, 0.0],
                0.0,
                PhysicsCouplingKind::Elastic,
                0.05,
            ),
        ];

        let (graph, map) = arena.to_geode_active_graph(&extra);
        assert_eq!(graph.num_nodes, 11);
        assert_eq!(map.body_lin_node.len(), 2);
        assert_eq!(map.body_ang_node.len(), 2);
        assert_eq!(map.sim_node.len(), 7);
        let b0_lin = map.body_lin_node[0].unwrap();
        let b1_lin = map.body_lin_node[1].unwrap();
        let b0_ang = map.body_ang_node[0].unwrap();
        assert_eq!(
            graph.node_kind[b0_lin as usize],
            PhysicsNodeKind::RigidLinear
        );
        assert_eq!(
            graph.node_kind[b0_ang as usize],
            PhysicsNodeKind::RigidAngular
        );
        assert_eq!(
            graph.node_kind[map.sim_node[0].unwrap() as usize],
            PhysicsNodeKind::Deformable
        );
        assert_eq!(
            graph.node_kind[map.sim_node[3].unwrap() as usize],
            PhysicsNodeKind::CosseratRod
        );
        assert!(
            graph.edges.iter().any(|e| {
                e.src == b0_lin
                    && e.dst == b1_lin
                    && e.kind == PhysicsCouplingKind::Contact
                    && e.stiffness > 0.0
            }),
            "expected projected Contact edge between bodies 0 and 1"
        );

        let g_phys: Vec<[f32; 3]> = (0..graph.num_nodes)
            .map(|i| [(i as f32 * 0.3).sin(), (i as f32 * 0.7).cos(), 0.25])
            .collect();
        let mut cache = AmortizedDeflationCache::default();
        let (op, _) = arena
            .build_geode_deflated_operator(&[], &g_phys, &MockArenaAccel, &mut cache)
            .expect("build SPD op from WorldArena graph")
            .unwrap();

        let dim = graph.num_nodes * 3;
        let x: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.47).sin()).collect();
        let y: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.83).cos()).collect();
        let (mut px, mut py) = (vec![0.0; dim], vec![0.0; dim]);
        op.apply_spd(&x, &mut px).unwrap();
        op.apply_spd(&y, &mut py).unwrap();

        let xpy: f64 = x.iter().zip(&py).map(|(a, b)| a * b).sum();
        let ypx: f64 = y.iter().zip(&px).map(|(a, b)| a * b).sum();
        let sym_err = (xpy - ypx).abs() / xpy.abs().max(ypx.abs()).max(1e-12);
        assert!(sym_err < 1e-6, "operator symmetry error {sym_err}");
        let xpx: f64 = x.iter().zip(&px).map(|(a, b)| a * b).sum();
        assert!(xpx > 0.0, "operator must be SPD: x^T P x = {xpx}");
    }

    #[test]
    fn world_arena_three_lane_dispatch_separates_aba_mpm_contact_and_geode_variational() {
        let mut arena = WorldArena::new();
        arena.bodies.push_body(
            Se3::from_translation([0.0, 2.0, 0.0]),
            0.5,
            [0.0; 3],
            [0.0; 3],
            0.4,
            0.2,
            [1.0; 3],
            0,
            [0.2, 0.0, 0.0],
            0.2,
            BodyKind::Rigid,
            100,
            0,
            0,
        );
        arena.bodies.push_body(
            Se3::from_translation([1.0, 1.0, 0.0]),
            0.5,
            [0.1, -0.5, 0.0],
            [0.0; 3],
            0.4,
            0.2,
            [1.0; 3],
            1,
            [0.2, 0.2, 0.2],
            0.35,
            BodyKind::Rigid,
            101,
            0,
            1,
        );
        arena.bodies.push_body(
            Se3::from_translation([1.0, 1.8, 0.0]),
            1.0,
            [0.0; 3],
            [0.0; 3],
            0.5,
            0.0,
            [0.0; 3],
            2,
            [0.05, 0.3, 0.0],
            0.2,
            BodyKind::ArticulationLink,
            200,
            0,
            0,
        );
        arena.bodies.push_body(
            Se3::from_translation([1.0, 1.2, 0.0]),
            1.0,
            [0.0, -0.2, 0.0],
            [0.0; 3],
            0.5,
            0.0,
            [0.0; 3],
            2,
            [0.05, 0.3, 0.0],
            0.2,
            BodyKind::ArticulationLink,
            201,
            0,
            1,
        );
        for i in 0..2u32 {
            arena.nodes.pos_mass.push([i as f32 * 0.2, 0.5, 0.0, 0.1]);
            arena.nodes.vel_param.push([0.0; 4]);
            arena.nodes.aux_frame.push([0.0; 4]);
            arena
                .nodes
                .kind_owner
                .push([NodeKind::ClothVertex as u32, 300, 0, i]);
        }
        for i in 0..5u32 {
            arena.nodes.pos_mass.push([0.0, 0.1 * i as f32, 0.0, 0.05]);
            arena.nodes.vel_param.push([0.0; 4]);
            arena.nodes.aux_frame.push([1.0, 0.0, 0.0, 0.0]);
            arena
                .nodes
                .kind_owner
                .push([NodeKind::MpmParticle as u32, 400, 0, i]);
        }
        arena.obs_out.push(ArenaImpulseEvent {
            time_sec: 0.016,
            pos: [1.0, 1.1, 0.0],
            normal: [0.0, 1.0, 0.0],
            impulse_ns: 8.0,
            body_a: 101,
            body_b: 201,
            material_tag: 0,
            kind: ArenaEventKind::ArticulationContact,
        });
        arena.refresh_header(1.0 / 60.0, [0.0, -9.81, 0.0], 1, 0.016);

        let summary = arena.dispatch_summary();
        assert_eq!(summary.zero_model_bodies, 2);
        assert_eq!(summary.geode_bodies, 2);
        assert_eq!(summary.articulation_aba_only_links, 1);
        assert_eq!(summary.articulation_contact_boundaries, 1);
        assert_eq!(summary.geode_nodes, 2);
        assert_eq!(summary.zero_model_nodes, 5);
        assert_eq!(summary.active_contact_events, 1);
        assert_eq!(arena.grid_solver_domain(), ArenaSolverDomain::Geode);

        let base_sim = (arena.bodies.len() * 2) as u32;
        let cloth_edge = PhysicsEdge::new(
            [base_sim, base_sim + 1],
            500.0,
            0.2,
            [1.0, 0.0, 0.0],
            0.0,
            PhysicsCouplingKind::Elastic,
            1.0,
        );
        let (active_graph, active_map) = arena.to_geode_active_graph(&[cloth_edge]);
        assert_eq!(active_graph.num_nodes, 5);
        assert_eq!(active_map.node_roles.len(), 5);
        assert!(active_map.body_lin_node[0].is_none());
        let rb1_node = active_map.body_lin_node[1].expect("contacting rigid present") as usize;
        assert_eq!(active_map.node_roles[rb1_node], GeodeNodeRole::DynamicDof);
        assert!(active_map.body_ang_node[1].is_some());
        assert!(active_map.body_lin_node[2].is_none());
        let art_node = active_map.body_lin_node[3].expect("contacting ABA link present") as usize;
        assert_eq!(
            active_map.node_roles[art_node],
            GeodeNodeRole::ContactBoundary
        );
        assert!(
            !active_graph.free_mask[art_node],
            "contacting ArticulationLink must stay pinned (ABA ContactBoundary)"
        );
        assert!(active_map.body_ang_node[3].is_none());
        assert!(active_map.sim_node[0].is_some() && active_map.sim_node[1].is_some());
        for (i, slot) in active_map.sim_node.iter().enumerate().skip(2) {
            assert!(
                slot.is_none(),
                "MPM particle {i} must stay out of GEODE active graph"
            );
        }
        assert!(
            active_graph
                .edges
                .iter()
                .any(|e| e.kind == PhysicsCouplingKind::Contact),
            "ArticulationContact edge must survive active projection"
        );

        let g_phys: Vec<[f32; 3]> = (0..active_graph.num_nodes)
            .map(|i| [(i as f32 + 1.0) * 0.25, -0.5, 0.1])
            .collect();
        let (op, built_map) = arena
            .build_geode_active_operator(&[cloth_edge], &g_phys, &MockArenaAccel)
            .expect("build_geode_active_operator must return live SPD operator")
            .unwrap();
        assert_eq!(built_map.node_roles.len(), active_graph.num_nodes);
        let v: Vec<f64> = (0..active_graph.num_nodes * 3)
            .map(|i| ((i as f64) * 0.7).sin())
            .collect();
        let mut mv = vec![0.0f64; v.len()];
        op.apply_spd(&v, &mut mv).unwrap();
        let quad: f64 = v.iter().zip(&mv).map(|(a, b)| a * b).sum();
        assert!(
            quad > 0.0 && quad.is_finite(),
            "active operator must be SPD: {quad}"
        );
    }

    #[test]
    fn world_arena_active_geode_emits_cross_grade_fsi_couple_edges_and_builds_spd_op() {
        use crate::fluid::{FluidConfig, FluidEmitter, FluidGrid};
        let mut world = CoupledMultiphysicsWorld::default();
        world.rigid_bodies.push(RigidBody::dynamic_box(
            [0.0, 0.25, 0.0],
            [0.0; 3],
            [0.12, 0.12, 0.12],
            2.0,
        ));
        let mut fluid = FluidGrid::new(FluidConfig {
            dims: [8, 8, 8],
            voxel_size: 0.1,
            origin: [-0.4, 0.0, -0.4],
            ..FluidConfig::default()
        })
        .unwrap();
        let em = [FluidEmitter {
            center: [0.0, 0.25, 0.0],
            radius: 0.25,
            density_rate: 8.0,
            temperature: 600.0,
            fuel_rate: 0.0,
            velocity: [0.0, 1.5, 0.0],
        }];
        fluid.step(&em, 0.02);
        world.fluids.push(crate::coupling::NamedDomain::new(
            "plume",
            crate::coupling::CoupledFluidDomain::new(fluid, Vec::new()),
        ));

        let mut arena = WorldArena::new();
        arena.sync_from_coupled(&world, 1.0 / 60.0, 1, 1.0 / 60.0);
        let (graph, _) = arena.to_geode_active_graph(&[]);
        assert!(
            graph.node_kind.contains(&PhysicsNodeKind::ScalarField),
            "active graph must contain Grade-0 fluid brick nodes"
        );
        assert!(
            graph.node_kind.contains(&PhysicsNodeKind::RigidLinear),
            "fluid-immersed rigid body must be promoted to Grade-1"
        );
        assert!(
            graph
                .edges
                .iter()
                .any(|e| e.kind == PhysicsCouplingKind::FsiCouple),
            "active graph must emit Cross-Grade FsiCouple edges"
        );

        let (op, _) = arena
            .build_geode_active_operator(&[], &[], &MockArenaAccel)
            .expect("FSI operator built")
            .unwrap();
        let x: Vec<f64> = (0..graph.num_nodes * 3)
            .map(|i| ((i as f64) * 0.37).cos())
            .collect();
        let mut y = vec![0.0f64; x.len()];
        op.apply_spd(&x, &mut y).unwrap();
        let q: f64 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert!(
            q > 0.0 && q.is_finite(),
            "Cross-Grade FSI operator must be SPD: {q}"
        );
    }

    #[test]
    fn world_arena_wires_pure_0006_deflation_mori_zwanzig_and_al_ssn_contact() {
        use crate::accel::DeflationBasis;

        struct Pure0006ArenaAccel;
        impl PhysicsAccelerator for Pure0006ArenaAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.geode.0006.arena".into(),
                    name: "Pure0006Arena".into(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".into(),
                }
            }
            fn build_deflation_basis(
                &self,
                op: &DimensionlessOperatorSpec,
                v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<DeflationBasis>> {
                let col: Vec<f64> = (0..op.n).map(|i| 1.0 + 0.05 * (i as f64)).collect();
                Some(DeflationBasis::from_raw_columns(
                    op,
                    &[col],
                    v_null,
                    1,
                    2.0 / 3.0,
                ))
            }
            fn mori_zwanzig_dims(&self) -> Option<(usize, usize)> {
                Some((1, 2))
            }
            fn apply_mori_zwanzig_closure(
                &self,
                p_c: &mut [f64],
                z_c: &mut [f64],
                edges: &[(u32, u32)],
                dt: f64,
            ) -> Option<MoriZwanzigClosureReport> {
                assert!(!edges.is_empty(), "WorldArena must pass graph edges to MZ");
                let e_before = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
                // Orthogonal rotation across the first edge (transfers energy between unequal-mass
                // nodes: raw m*v would violate physical KE, while mass-whitened sqrt(m)*v is exact!).
                let (u, v) = (edges[0].0 as usize, edges[0].1 as usize);
                let (c, s) = (0.6f64, 0.8f64);
                let (pu, pv) = (p_c[u], p_c[v]);
                p_c[u] = c * pu - s * pv;
                p_c[v] = s * pu + c * pv;
                let decay = (-0.5 * dt).exp();
                for x in p_c.iter_mut() {
                    *x *= decay;
                }
                for z in z_c.iter_mut() {
                    *z *= decay;
                }
                let e_after = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
                Some(MoriZwanzigClosureReport {
                    energy_before: e_before,
                    energy_after: e_after,
                    internal_energy_before: 0.0,
                    internal_energy_after: 0.0,
                    dissipated_energy: (e_before - e_after).max(0.0),
                    passive: e_after <= e_before + 1e-12,
                })
            }
        }

        let mut arena = WorldArena::new();
        arena.header.dt = 1.0 / 60.0;
        let cloth_spec = SurfaceMeshSpec::try_new(
            vec![[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
            vec![[0, 1, 2]],
            DEFAULT_STEP_FLICKS,
        )
        .unwrap();
        let coupled = CoupledMultiphysicsWorld {
            cloths: vec![crate::coupling::NamedDomain::new(
                "cloth_0",
                crate::coupling::CoupledClothDomain::new(
                    cloth_spec.clone(),
                    cloth_spec.initial_state(),
                ),
            )],
            ..CoupledMultiphysicsWorld::default()
        };
        arena.sync_from_coupled(&coupled, 1.0 / 60.0, 0, 0.0);
        // Strongly non-uniform masses (125x contrast) and 3-axis velocities!
        let masses = [0.2f32, 5.0, 25.0];
        let vels = [[1.5f32, -2.0, 0.8], [-0.4, 1.2, -1.5], [0.9, 0.3, 1.1]];
        for i in 0..3 {
            arena.nodes.pos_mass[i][3] = masses[i];
            arena.nodes.vel_param[i][..3].copy_from_slice(&vels[i]);
        }
        let extra = vec![
            PhysicsEdge::new(
                [0, 1],
                50.0,
                1.0,
                [1.0, 0.0, 0.0],
                0.0,
                PhysicsCouplingKind::Elastic,
                0.5,
            ),
            PhysicsEdge::new(
                [0, 2],
                50.0,
                1.0,
                [0.0, 0.0, 1.0],
                0.0,
                PhysicsCouplingKind::Elastic,
                0.5,
            ),
        ];

        // 1. Standalone GEODE 0006 BNN deflation without legacy Sheaf
        let mut cache = AmortizedDeflationCache::default();
        let (op, _) = arena
            .build_geode_deflated_operator(&extra, &[], &Pure0006ArenaAccel, &mut cache)
            .expect("pure 0006 BNN op")
            .unwrap();
        assert_eq!(cache.builds, 1);
        let r = vec![1.0; 9];
        let mut z = vec![0.0; 9];
        op.apply_spd(&r, &mut z).unwrap();
        assert!(r.iter().zip(&z).map(|(a, b)| a * b).sum::<f64>() > 0.0);

        // 2. Unilateral AL-SSN contact solve over WorldArena reuses the same deflation cache!
        let c_trip: Vec<(usize, usize, f64)> = (0..9).map(|i| (i, i, 1.0)).collect();
        let c_mat = CsrMatrix::from_triplets(9, 9, &c_trip).unwrap();
        let f_rhs = vec![-20.0; 9];
        let gap = vec![-0.01; 9];
        let sol = arena
            .solve_unilateral_contact_al_ssn(
                &extra,
                &f_rhs,
                (&c_mat, &gap),
                &Pure0006ArenaAccel,
                &mut cache,
                ContactAlSsnConfig::default(),
            )
            .expect("arena AL-SSN contact");
        assert!(sol.certified);
        assert!(sol.max_penetration <= 1e-12);
        assert_eq!(cache.builds, 1);
        assert!(cache.hits >= 1);

        // 3. Mori-Zwanzig closure updates all 3 velocity axes with exact physical KE passivity
        //    under 125x unequal node masses.
        let phys_ke = |a: &WorldArena| -> f64 {
            (0..3)
                .map(|i| {
                    let m = f64::from(a.nodes.pos_mass[i][3]);
                    let v = a.nodes.vel_param[i];
                    0.5 * m
                        * (f64::from(v[0]).powi(2)
                            + f64::from(v[1]).powi(2)
                            + f64::from(v[2]).powi(2))
                })
                .sum()
        };
        let ke_before = phys_ke(&arena);
        let mut z_c = Vec::new();
        let rep = arena
            .step_mori_zwanzig_closure(&extra, &mut z_c, 0.02, &Pure0006ArenaAccel)
            .expect("MZ closure");
        let ke_after = phys_ke(&arena);
        assert!(rep.verify_passivity(1e-9));
        assert!(
            (rep.energy_before - ke_before).abs() < 1e-5,
            "mass-whitened energy_before must match exact physical KE: {} vs {}",
            rep.energy_before,
            ke_before
        );
        assert!(
            ke_after <= ke_before + 1e-5 && (rep.energy_after - ke_after).abs() < 1e-5,
            "physical KE must satisfy exact passivity under unequal masses: after={ke_after} before={ke_before} rep_after={}",
            rep.energy_after
        );
        // 3 axes * 3 nodes * internal_dim(2) = 18
        assert_eq!(z_c.len(), 3 * 3 * 2);
        // Verify all 3 velocity axes (X, Y, Z) were updated on node 2 (pure damping node).
        for axis in 0..3 {
            assert!(
                (arena.nodes.vel_param[2][axis] - vels[2][axis]).abs() > 1e-4,
                "axis {axis} was not closed"
            );
        }
    }

    #[test]
    fn world_arena_solve_active_contacts_al_ssn_extracts_events_and_certifies() {
        let mut arena = WorldArena::default();
        arena.header.dt = 0.02;
        arena.bodies.push_body(
            gauge_geom::lie::Se3::from_translation([0.0, 0.1, 0.0]),
            1.0,
            [0.0, -1.0, 0.0],
            [0.0; 3],
            0.5,
            0.0,
            [1.0; 3],
            1,
            [0.1; 3],
            0.1,
            BodyKind::Rigid,
            1,
            0,
            0,
        );
        arena.obs_out.push(ArenaImpulseEvent {
            time_sec: 0.0,
            pos: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            impulse_ns: 2.0,
            body_a: 1,
            body_b: 0,
            material_tag: 0,
            kind: ArenaEventKind::RigidContact,
        });
        let (graph, _) = arena.to_geode_active_graph(&[]);
        assert!(graph.num_nodes >= 1);
        let mut f_rhs = vec![0.0; graph.num_nodes * 3];
        f_rhs[1] = -25.0;
        let mut cache = AmortizedDeflationCache::default();
        let sol = arena
            .solve_active_contacts_al_ssn(
                &[],
                &f_rhs,
                &crate::accel::ZeroModelAccelerator,
                &mut cache,
                ContactAlSsnConfig::default(),
            )
            .expect("solve_active_contacts_al_ssn")
            .expect("expected active contact solution");
        assert!(sol.certified);
        assert!(sol.max_penetration <= 1e-12);
        assert!(sol.u_safe[1] >= -1e-12);
        assert!(sol.ritz_cert.is_some());
    }
}
