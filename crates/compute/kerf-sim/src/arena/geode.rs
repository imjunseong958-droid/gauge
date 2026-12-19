//! Bridge projecting [`WorldArena`] SoA multiphysics state into a [`kerf_oracle::GeodeSheafGraph`].
//!
//! Maps 6-DOF rigid/fracture/articulation bodies (translational `GEODE_FIBER_RIGID_LINEAR` +
//! world-rotated symmetric 3×3 rotational inertia `GEODE_FIBER_RIGID_ANGULAR`), deformable
//! continuum vertices (`GEODE_FIBER_DEFORMABLE`), Cosserat rod nodes (`GEODE_FIBER_COSSERAT_ROD`),
//! caller-supplied structural edges, and active contact impulse events (`GEODE_EDGE_CONTACT`)
//! into one unified cellular-sheaf graph ready for [`kerf_oracle::CapsuleGeodeSlot::build_spd_operator_from_graph`].
//!
//! **Model-Centric Evolution Policy**: This bridge is strictly model-driven. As Kerf's physics
//! engine and upstream `geode` co-evolve (e.g. new stalk grades, 6-DOF native stalks, saddle-point
//! blocks, or edge tensors), adapt this projection forward to match GEODE — never constrain GEODE
//! to stay compatible with legacy `WorldArena` graph layouts.

use std::collections::{HashMap, HashSet};

use kerf_oracle::{
    GeodeSheafEdge, GeodeSheafGraph, GEODE_EDGE_CONTACT, GEODE_EDGE_FSI_COUPLE,
    GEODE_EDGE_SCALAR_FLUX, GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_DEFORMABLE,
    GEODE_FIBER_RIGID_ANGULAR, GEODE_FIBER_RIGID_LINEAR, GEODE_FIBER_SCALAR_FIELD,
};

use super::sync::finalize_sheaf_graph;
use super::{ArenaEventKind, BodyKind, NodeKind, WorldArena};

/// Canonical 2-domain physics operator partition over [`WorldArena`].
///
/// Splits every physical degree of freedom cleanly with zero overlap:
/// - [`Self::ZeroModel`]: exact $O(1)$/$O(n)$ closed-form or explicit analytical dynamics where a
///   learned preconditioner adds no mathematical value (Featherstone ABA internal robot trees,
///   free-flight non-contact SE(3) rigid bodies, static/kinematic obstacles, and explicit APIC-MPM
///   particles).
/// - [`Self::Geode`]: unified GEODE 2.0 Graded Hodge-Sheaf & GENERIC Flux Neural Operator covering
///   every coupled, ill-conditioned, or multi-scale subsystem (DEC cloth, 1D Cosserat rods,
///   contacting/coupled dynamic rigid bodies & fracture clusters, Coupled PHS Dirac ports,
///   implicit iMPM, and Grade-0 coarse-brick 3D fluid/FSI/SGS grids).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArenaSolverDomain {
    ZeroModel,
    Geode,
}

/// Role of a node inside a GEODE Sheaf graph produced by [`WorldArena::to_geode_active_graph`].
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

/// Bidirectional index map between [`WorldArena`] SoA slots and [`GeodeSheafGraph`] nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldArenaGeodeMap {
    /// Node index in [`GeodeSheafGraph`] for `BodySoA[b]` linear translational DOF.
    pub body_lin_node: Vec<u32>,
    /// Node index in [`GeodeSheafGraph`] for `BodySoA[b]` angular rotational DOF.
    pub body_ang_node: Vec<u32>,
    /// Node index in [`GeodeSheafGraph`] for `NodeSoA[i]`.
    pub sim_node: Vec<u32>,
}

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
    /// unified into [`ArenaSolverDomain::Geode`] via GEODE 2.0 Grade-0 coarse bricks & GENERIC SGS.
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
    /// multiphysics Sheaf graph (`to_geode_active_graph`) whenever a non-ZeroModel GEODE capsule
    /// is installed in `oracle_reg`.
    pub fn build_geode_active_operator(
        &self,
        extra_edges: &[GeodeSheafEdge],
        g_phys: &[[f32; 3]],
        oracle_reg: &kerf_oracle::OracleRegistry,
    ) -> Option<
        kerf_oracle::OracleResult<(Box<dyn kerf_oracle::SpdOperator>, WorldArenaActiveGeodeMap)>,
    > {
        let slot = oracle_reg
            .embedded
            .variational_step
            .as_deref()
            .filter(|s| s.descriptor().kind != kerf_oracle::OracleBackendKind::ZeroModel)?;
        let (graph, map) = self.to_geode_active_graph(extra_edges);
        if graph.num_nodes == 0 {
            return None;
        }
        let g_slice: Vec<[f32; 3]> = if g_phys.len() == graph.num_nodes {
            g_phys.to_vec()
        } else {
            vec![[0.0; 3]; graph.num_nodes]
        };
        Some(
            slot.build_spd_operator_from_graph(&graph, &g_slice)?
                .map(|op| (op, map)),
        )
    }

    /// Project only active [`ArenaSolverDomain::Geode`] entities (intrinsic cloth/rod nodes
    /// plus bodies promoted via active contact events or `extra_edges`) into a compact
    /// [`GeodeSheafGraph`].
    ///
    /// [`ArenaSolverDomain::ZeroModel`] entities (idle Featherstone ABA robot links, free-flight
    /// non-contact rigids, non-contact kinematics, and explicit MPM particles) are omitted
    /// completely. Contacting `ArticulationLink`s enter with [`GeodeNodeRole::ContactBoundary`]
    /// (`free_mask = false`) so Featherstone ABA retains joint-constraint authority.
    pub fn to_geode_active_graph(
        &self,
        extra_edges: &[GeodeSheafEdge],
    ) -> (GeodeSheafGraph, WorldArenaActiveGeodeMap) {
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
        let mut fiber_kind = Vec::new();
        let mut free_mask = Vec::new();
        let mut d_mass = Vec::new();
        let mut node_pos = Vec::new();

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
            body_lin_node[b] = Some(fiber_kind.len() as u32);
            fiber_kind.push(GEODE_FIBER_RIGID_LINEAR);
            node_pos.push(pos);
            if body_dynamic {
                node_roles.push(GeodeNodeRole::DynamicDof);
                free_mask.push(true);
                d_mass.push(mat3_diag(inv_dt2 / inv_m));
                body_ang_node[b] = Some(fiber_kind.len() as u32);
                fiber_kind.push(GEODE_FIBER_RIGID_ANGULAR);
                node_pos.push(pos);
                let inv_i = self.bodies.inv_inertia_shape[b];
                let (ang_free, iw_block) = world_inertia_mass_block(
                    self.bodies.rot_quat[b],
                    [inv_i[0], inv_i[1], inv_i[2]],
                    true,
                    inv_dt2,
                );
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
            sim_node[i] = Some(fiber_kind.len() as u32);
            fiber_kind.push(
                if self.nodes.kind_owner[i][0] == NodeKind::CosseratRodNode as u32 {
                    GEODE_FIBER_COSSERAT_ROD
                } else {
                    GEODE_FIBER_DEFORMABLE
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
        let mut raw_edges: Vec<GeodeSheafEdge> =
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
            raw_edges.push(GeodeSheafEdge {
                src: u,
                dst: v,
                stiffness: e.stiffness,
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
                edge_kind: e.edge_kind,
                iso_ratio: e.iso_ratio.clamp(0.0, 1.0),
            });
        }
        self.push_contact_event_edges(dt, &entity_to_body, &|b| body_lin_node[b], &mut raw_edges);

        if !active_bricks_raw.is_empty() {
            let mut brick_node = vec![None::<u32>; bnx * bny * bnz];
            let mut b_nids = Vec::with_capacity(active_bricks_raw.len());
            for &(bx, by, bz, bc, bm) in &active_bricks_raw {
                let nid = fiber_kind.len() as u32;
                brick_node[bx + bnx * (by + bny * bz)] = Some(nid);
                fiber_kind.push(GEODE_FIBER_SCALAR_FIELD);
                free_mask.push(true);
                node_roles.push(GeodeNodeRole::DynamicDof);
                d_mass.push(mat3_diag((bm * inv_dt2).clamp(1e-3, 1e8)));
                node_pos.push(bc);
                b_nids.push(nid);
            }
            let push_fsi =
                |raw_edges: &mut Vec<GeodeSheafEdge>, a: u32, b: u32, dp: [f32; 3], k: f32| {
                    let (dir, dist) = safe_unit3(dp, [0.0, 1.0, 0.0]);
                    raw_edges.push(GeodeSheafEdge {
                        src: a.min(b),
                        dst: a.max(b),
                        stiffness: k,
                        rest_len: dist.max(1e-3),
                        edge_dir: if a < b {
                            dir
                        } else {
                            [-dir[0], -dir[1], -dir[2]]
                        },
                        strain: 0.0,
                        edge_kind: GEODE_EDGE_FSI_COUPLE,
                        iso_ratio: 0.0,
                    });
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
                        raw_edges.push(GeodeSheafEdge {
                            src: nid.min(nbr),
                            dst: nid.max(nbr),
                            stiffness: k_fsi,
                            rest_len: brick_h,
                            edge_dir: axis,
                            strain: 0.0,
                            edge_kind: GEODE_EDGE_SCALAR_FLUX,
                            iso_ratio: 1.0,
                        });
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

        let graph = finalize_sheaf_graph(fiber_kind, free_mask, d_mass, node_pos, raw_edges);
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
        raw_edges: &mut Vec<GeodeSheafEdge>,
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
            raw_edges.push(GeodeSheafEdge {
                src: u,
                dst: v,
                stiffness: k,
                rest_len: dist.max(1e-4),
                edge_dir: dir,
                strain: 0.0,
                edge_kind: GEODE_EDGE_CONTACT,
                iso_ratio: 0.05,
            });
        }
    }

    /// Project the unified [`WorldArena`] SoA state, caller-supplied structural/elastic/coupling
    /// edges, and active contact impulse events into a [`GeodeSheafGraph`] and its node index map.
    ///
    /// Preserves the canonical `2*nb + nn` layout while keeping `BodyKind::ArticulationLink`
    /// (Featherstone ABA-owned) and `NodeKind::MpmParticle`/`SimParticle` (continuum-owned)
    /// masked (`free_mask = false`) so GEODE respects solver ownership boundaries.
    pub fn to_geode_sheaf_graph(
        &self,
        extra_edges: &[GeodeSheafEdge],
    ) -> (GeodeSheafGraph, WorldArenaGeodeMap) {
        let dt = if self.header.dt.is_finite() {
            self.header.dt.max(1e-6)
        } else {
            1.0 / 60.0
        };
        let inv_dt2 = 1.0 / (dt * dt);

        let nb = self.bodies.len();
        let nn = self.nodes.len();
        let num_nodes = nb * 2 + nn;

        let mut body_lin_node = Vec::with_capacity(nb);
        let mut body_ang_node = Vec::with_capacity(nb);
        let mut sim_node = Vec::with_capacity(nn);

        let mut fiber_kind = Vec::with_capacity(num_nodes);
        let mut free_mask = Vec::with_capacity(num_nodes);
        let mut d_mass = Vec::with_capacity(num_nodes);
        let mut node_pos = Vec::with_capacity(num_nodes);

        // 1. BodySoA linear DOFs (`0..nb`). Articulation links stay pinned (ABA-owned boundary).
        for (b, pos_im) in self.bodies.pos_inv_mass.iter().enumerate() {
            body_lin_node.push(b as u32);
            fiber_kind.push(GEODE_FIBER_RIGID_LINEAR);
            node_pos.push([pos_im[0], pos_im[1], pos_im[2]]);
            let is_art = self.bodies.flags_owner[b][0] == BodyKind::ArticulationLink as u32;
            let inv_m = pos_im[3];
            if !is_art && inv_m.is_finite() && inv_m > 0.0 {
                free_mask.push(true);
                d_mass.push(mat3_diag(inv_dt2 / inv_m));
            } else {
                free_mask.push(false);
                d_mass.push(MAT3_EYE);
            }
        }

        // 2. BodySoA angular DOFs (`nb..2*nb`) with exact world-rotated inertia R I_loc R^T / dt^2.
        for b in 0..nb {
            body_ang_node.push((nb + b) as u32);
            fiber_kind.push(GEODE_FIBER_RIGID_ANGULAR);
            let pos_im = self.bodies.pos_inv_mass[b];
            node_pos.push([pos_im[0], pos_im[1], pos_im[2]]);
            let is_art = self.bodies.flags_owner[b][0] == BodyKind::ArticulationLink as u32;
            let inv_m = pos_im[3];
            let body_dynamic = !is_art && inv_m.is_finite() && inv_m > 0.0;
            let inv_i = self.bodies.inv_inertia_shape[b];
            let (ang_free, iw_block) = world_inertia_mass_block(
                self.bodies.rot_quat[b],
                [inv_i[0], inv_i[1], inv_i[2]],
                body_dynamic,
                inv_dt2,
            );
            free_mask.push(ang_free);
            d_mass.push(iw_block);
        }

        // 3. NodeSoA continuum & rod nodes (`2*nb..2*nb+nn`). Explicit MPM/Sim particles stay ZeroModel.
        for i in 0..nn {
            sim_node.push((nb * 2 + i) as u32);
            let kind_raw = self.nodes.kind_owner[i][0];
            let fk = if kind_raw == NodeKind::CosseratRodNode as u32 {
                GEODE_FIBER_COSSERAT_ROD
            } else {
                GEODE_FIBER_DEFORMABLE
            };
            fiber_kind.push(fk);
            let pm = self.nodes.pos_mass[i];
            node_pos.push([pm[0], pm[1], pm[2]]);
            let m = pm[3];
            let is_geode_node = self.node_solver_domain(i) == ArenaSolverDomain::Geode;
            if is_geode_node && m.is_finite() && m > 0.0 {
                free_mask.push(true);
                d_mass.push(mat3_diag(m * inv_dt2));
            } else {
                free_mask.push(false);
                d_mass.push(MAT3_EYE);
            }
        }

        let mut entity_to_body: HashMap<u32, usize> = HashMap::with_capacity(nb);
        for (b, fo) in self.bodies.flags_owner.iter().enumerate() {
            entity_to_body.entry(fo[1]).or_insert(b);
        }

        let mut raw_edges: Vec<GeodeSheafEdge> =
            Vec::with_capacity(extra_edges.len() + self.obs_out.events.len());
        for &e in extra_edges {
            let (s, d) = (e.src as usize, e.dst as usize);
            if s >= num_nodes || d >= num_nodes || s == d {
                continue;
            }
            if !(e.stiffness.is_finite() && e.stiffness > 0.0) {
                continue;
            }
            let (u, v, sign) = if e.src < e.dst {
                (e.src, e.dst, 1.0f32)
            } else {
                (e.dst, e.src, -1.0f32)
            };
            let (dir, _) = safe_unit3(
                [
                    sign * e.edge_dir[0],
                    sign * e.edge_dir[1],
                    sign * e.edge_dir[2],
                ],
                [1.0, 0.0, 0.0],
            );
            raw_edges.push(GeodeSheafEdge {
                src: u,
                dst: v,
                stiffness: e.stiffness,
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
                edge_kind: e.edge_kind,
                iso_ratio: e.iso_ratio.clamp(0.0, 1.0),
            });
        }
        self.push_contact_event_edges(
            dt,
            &entity_to_body,
            &|b| Some(body_lin_node[b]),
            &mut raw_edges,
        );

        let graph = finalize_sheaf_graph(fiber_kind, free_mask, d_mass, node_pos, raw_edges);
        let map = WorldArenaGeodeMap {
            body_lin_node,
            body_ang_node,
            sim_node,
        };
        (graph, map)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use kerf_geom::lie::{Quat, Se3};
    use kerf_oracle::{
        build_geode_capsule, CapsuleGeodeSlot, GeodeHyper, GeodeSheafEdge, SpdOperator,
        GEODE_EDGE_CONTACT, GEODE_EDGE_ELASTIC, GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_DEFORMABLE,
        GEODE_FIBER_RIGID_ANGULAR, GEODE_FIBER_RIGID_LINEAR,
    };

    use super::*;
    use crate::arena::{ArenaEventKind, ArenaImpulseEvent, BodyKind};
    use crate::coupling::CoupledMultiphysicsWorld;
    use crate::rod::{CosseratRod, CosseratRodConfig};
    use crate::surface::SurfaceMeshSpec;
    use crate::world::{RigidBody, DEFAULT_STEP_FLICKS};

    #[test]
    fn world_arena_rotated_nonspherical_inertia_is_exact_symmetric_spd() {
        let mut arena = WorldArena::new();
        // Arbitrary non-axis-aligned unit rotation quaternion + non-spherical principal inertias.
        let rot = Quat::from_axis_angle([0.3, -0.7, 0.6], 1.15);
        let inv_inertia = [0.5f32, 0.125, 2.0]; // I_loc = diag(2.0, 8.0, 0.5)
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

        let (graph, map) = arena.to_geode_sheaf_graph(&[]);
        assert_eq!(graph.num_nodes, 2);
        assert_eq!(map.body_lin_node, vec![0]);
        assert_eq!(map.body_ang_node, vec![1]);
        assert_eq!(graph.fiber_kind[0], GEODE_FIBER_RIGID_LINEAR);
        assert_eq!(graph.fiber_kind[1], GEODE_FIBER_RIGID_ANGULAR);
        assert!(graph.free_mask[0] && graph.free_mask[1]);

        let iw = graph.d_mass.as_ref().unwrap()[1];
        // Symmetry: |I_w[r,c] - I_w[c,r]| == 0.
        assert!((iw[1] - iw[3]).abs() < 1e-6);
        assert!((iw[2] - iw[6]).abs() < 1e-6);
        assert!((iw[5] - iw[7]).abs() < 1e-6);
        // Non-trivial off-diagonals confirm rotation R I_loc R^T was applied.
        assert!(
            iw[1].abs() + iw[2].abs() + iw[5].abs() > 1e-2 * inv_dt2,
            "rotated non-spherical inertia must have non-zero off-diagonals: {iw:?}"
        );
        // Trace invariance: tr(R I_loc R^T / dt^2) == (2 + 8 + 0.5) / dt^2.
        let tr = iw[0] + iw[4] + iw[8];
        let expected_tr = (2.0 + 8.0 + 0.5) * inv_dt2;
        assert!(
            (tr - expected_tr).abs() / expected_tr < 1e-5,
            "trace mismatch: got {tr}, expected {expected_tr}"
        );
        // Positive definiteness across arbitrary test directions.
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
    fn world_arena_mixed_multiphysics_builds_exact_spd_geode_operator() {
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
        coupled.cloth = Some((cloth_spec, cloth_state));
        coupled.rods.push(CosseratRod::straight(
            [0.0, 1.5, 0.0],
            [0.4, 1.5, 0.0],
            3,
            CosseratRodConfig::default(),
        ));

        let mut arena = WorldArena::new();
        arena.sync_from_coupled(&coupled, 1.0 / 60.0, 1, 1.0 / 60.0);

        // Emit an active RigidContact impulse between the two rigid bodies (entity IDs 1 and 2).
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

        // Add caller elastic cloth edges and rod segment edges using the node layout (`2*nb + i`).
        let base_sim = (arena.bodies.len() * 2) as u32;
        let extra = vec![
            GeodeSheafEdge {
                src: base_sim,
                dst: base_sim + 1,
                stiffness: 800.0,
                rest_len: 0.5,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.02,
                edge_kind: GEODE_EDGE_ELASTIC,
                iso_ratio: 1.0,
            },
            GeodeSheafEdge {
                src: base_sim + 3,
                dst: base_sim + 4,
                stiffness: 1500.0,
                rest_len: 0.133,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.0,
                edge_kind: GEODE_EDGE_ELASTIC,
                iso_ratio: 0.05,
            },
        ];

        let (graph, map) = arena.to_geode_sheaf_graph(&extra);
        // 2 bodies -> 4 rigid nodes (2 lin + 2 ang), 3 cloth verts + 4 rod nodes = 7 sim nodes => 11 total.
        assert_eq!(graph.num_nodes, 11);
        assert_eq!(map.body_lin_node.len(), 2);
        assert_eq!(map.body_ang_node.len(), 2);
        assert_eq!(map.sim_node.len(), 7);
        assert_eq!(
            graph.fiber_kind[map.body_lin_node[0] as usize],
            GEODE_FIBER_RIGID_LINEAR
        );
        assert_eq!(
            graph.fiber_kind[map.body_ang_node[0] as usize],
            GEODE_FIBER_RIGID_ANGULAR
        );
        assert_eq!(
            graph.fiber_kind[map.sim_node[0] as usize],
            GEODE_FIBER_DEFORMABLE
        );
        assert_eq!(
            graph.fiber_kind[map.sim_node[3] as usize],
            GEODE_FIBER_COSSERAT_ROD
        );

        // Contact event between bodies 0 & 1 must be projected as GEODE_EDGE_CONTACT.
        assert!(
            graph.edges.iter().any(|e| {
                e.src == map.body_lin_node[0]
                    && e.dst == map.body_lin_node[1]
                    && e.edge_kind == GEODE_EDGE_CONTACT
                    && e.stiffness > 0.0
            }),
            "expected projected GEODE_EDGE_CONTACT edge between bodies 0 and 1"
        );

        let cap = build_geode_capsule("kerf.sim.arena_geode", GeodeHyper::nano(), true, 23)
            .expect("build nano GEODE capsule");
        let slot = CapsuleGeodeSlot::new(Arc::new(cap)).expect("load GEODE slot");
        let g_phys: Vec<[f32; 3]> = (0..graph.num_nodes)
            .map(|i| [(i as f32 * 0.3).sin(), (i as f32 * 0.7).cos(), 0.25])
            .collect();
        let op = slot
            .build_spd_operator_from_graph(&graph, &g_phys)
            .expect("build SPD op from WorldArena graph");

        let dim = graph.num_nodes * 3;
        let x: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.47).sin()).collect();
        let y: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.83).cos()).collect();
        let mut px = vec![0.0; dim];
        let mut py = vec![0.0; dim];
        op.apply_spd(&x, &mut px).unwrap();
        op.apply_spd(&y, &mut py).unwrap();

        let xpy: f64 = x.iter().zip(&py).map(|(a, b)| a * b).sum();
        let ypx: f64 = y.iter().zip(&px).map(|(a, b)| a * b).sum();
        let sym_err = (xpy - ypx).abs() / xpy.abs().max(ypx.abs()).max(1e-12);
        assert!(
            sym_err < 1e-6,
            "WorldArena GEODE operator symmetry error {sym_err}"
        );
        let xpx: f64 = x.iter().zip(&px).map(|(a, b)| a * b).sum();
        assert!(
            xpx > 0.0,
            "WorldArena GEODE operator must be SPD: x^T P x = {xpx}"
        );
    }

    #[test]
    fn world_arena_three_lane_dispatch_separates_aba_mpm_contact_and_geode_variational() {
        let mut arena = WorldArena::new();
        // Body 0: free-flight Rigid (no contact) -> AnalyticalOnly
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
        // Body 1: Rigid in active ArticulationContact -> AnalyticalWithGeodeContact (free)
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
        // Body 2: idle ArticulationLink (no contact) -> AnalyticalOnly (Featherstone ABA)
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
        // Body 3: contacting ArticulationLink -> AnalyticalWithGeodeContact (pinned ABA boundary)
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
        // Node 0..2: ClothVertex -> GeodeVariational
        for i in 0..2u32 {
            arena.nodes.pos_mass.push([i as f32 * 0.2, 0.5, 0.0, 0.1]);
            arena.nodes.vel_param.push([0.0; 4]);
            arena.nodes.aux_frame.push([0.0; 4]);
            arena
                .nodes
                .kind_owner
                .push([NodeKind::ClothVertex as u32, 300, 0, i]);
        }
        // Node 2..7: 5 MPM particles -> AnalyticalOnly (excluded from GEODE active graph!)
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
        assert_eq!(summary.zero_model_bodies, 2); // free rigid 0 + idle ABA link 2
        assert_eq!(summary.geode_bodies, 2); // contacting rigid 1 + contacting ABA link 3
        assert_eq!(summary.articulation_aba_only_links, 1);
        assert_eq!(summary.articulation_contact_boundaries, 1);
        assert_eq!(summary.geode_nodes, 2); // 2 cloth verts
        assert_eq!(summary.zero_model_nodes, 5); // 5 MPM particles
        assert_eq!(summary.active_contact_events, 1);
        assert_eq!(arena.grid_solver_domain(), ArenaSolverDomain::Geode);

        let base_sim = (arena.bodies.len() * 2) as u32;
        let cloth_edge = GeodeSheafEdge {
            src: base_sim,
            dst: base_sim + 1,
            stiffness: 500.0,
            rest_len: 0.2,
            edge_dir: [1.0, 0.0, 0.0],
            strain: 0.0,
            edge_kind: GEODE_EDGE_ELASTIC,
            iso_ratio: 1.0,
        };
        let (active_graph, active_map) = arena.to_geode_active_graph(&[cloth_edge]);
        // Only contacting Rigid(1) [lin+ang=2] + contacting ABA Link(3) [lin=1, ContactBoundary] + 2 cloth verts = 5 nodes!
        // Free rigid 0, idle ABA link 2, and all 5 MPM particles are completely omitted.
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
                .any(|e| e.edge_kind == GEODE_EDGE_CONTACT),
            "ArticulationContact edge must survive active projection"
        );

        let mut reg = kerf_oracle::OracleRegistry::zero_model();
        let cap = kerf_oracle::build_geode_capsule(
            "kerf.arena.active_geode",
            kerf_oracle::GeodeHyper::nano(),
            true,
            103,
        )
        .unwrap();
        reg.embedded.variational_step = Some(std::sync::Arc::new(
            kerf_oracle::CapsuleGeodeSlot::new(std::sync::Arc::new(cap)).unwrap(),
        ));
        let g_phys: Vec<[f32; 3]> = (0..active_graph.num_nodes)
            .map(|i| [(i as f32 + 1.0) * 0.25, -0.5, 0.1])
            .collect();
        let (op, built_map) = arena
            .build_geode_active_operator(&[cloth_edge], &g_phys, &reg)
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
        world.fluid = Some(fluid);

        let mut arena = WorldArena::new();
        arena.sync_from_coupled(&world, 1.0 / 60.0, 1, 1.0 / 60.0);
        let (graph, _) = arena.to_geode_active_graph(&[]);
        assert!(
            graph.fiber_kind.contains(&GEODE_FIBER_SCALAR_FIELD),
            "active graph must contain Grade-0 fluid brick nodes"
        );
        assert!(
            graph.fiber_kind.contains(&GEODE_FIBER_RIGID_LINEAR),
            "fluid-immersed rigid body must be promoted to Grade-1"
        );
        assert!(
            graph
                .edges
                .iter()
                .any(|e| e.edge_kind == GEODE_EDGE_FSI_COUPLE),
            "active graph must emit Cross-Grade GEODE_EDGE_FSI_COUPLE edges"
        );

        let mut reg = kerf_oracle::OracleRegistry::zero_model();
        let cap = kerf_oracle::build_geode_capsule(
            "kerf.arena.fsi_geode",
            kerf_oracle::GeodeHyper::nano(),
            true,
            107,
        )
        .unwrap();
        reg.embedded.variational_step = Some(std::sync::Arc::new(
            kerf_oracle::CapsuleGeodeSlot::new(std::sync::Arc::new(cap)).unwrap(),
        ));
        let (op, _) = arena
            .build_geode_active_operator(&[], &[], &reg)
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
}
