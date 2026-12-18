//! Bridge projecting [`WorldArena`] SoA multiphysics state into a [`kerf_oracle::GeodeSheafGraph`].
//!
//! Maps 6-DOF rigid/fracture/articulation bodies (translational `GEODE_FIBER_RIGID_LINEAR` +
//! world-rotated symmetric 3×3 rotational inertia `GEODE_FIBER_RIGID_ANGULAR`), deformable
//! continuum vertices (`GEODE_FIBER_DEFORMABLE`), Cosserat rod nodes (`GEODE_FIBER_COSSERAT_ROD`),
//! caller-supplied structural edges, and active contact impulse events (`GEODE_EDGE_CONTACT`)
//! into one unified cellular-sheaf graph ready for [`kerf_oracle::CapsuleGeodeSlot::build_spd_operator_from_graph`].

use std::collections::HashMap;

use kerf_oracle::{
    GeodeSheafEdge, GeodeSheafGraph, GEODE_EDGE_CONTACT, GEODE_EDGE_COUPLING,
    GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_DEFORMABLE, GEODE_FIBER_RIGID_ANGULAR,
    GEODE_FIBER_RIGID_LINEAR,
};

use super::{ArenaEventKind, NodeKind, WorldArena};

const MAT3_EYE: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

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
fn safe_unit3(v: [f32; 3], fallback: [f32; 3]) -> ([f32; 3], f32) {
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
    /// Project the unified [`WorldArena`] SoA state, caller-supplied structural/elastic/coupling
    /// edges, and active contact impulse events into a [`GeodeSheafGraph`] and its node index map.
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

        // 1. BodySoA linear DOFs (`0..nb`).
        for (b, pos_im) in self.bodies.pos_inv_mass.iter().enumerate() {
            body_lin_node.push(b as u32);
            fiber_kind.push(GEODE_FIBER_RIGID_LINEAR);
            let inv_m = pos_im[3];
            if inv_m.is_finite() && inv_m > 0.0 {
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
            let inv_m = self.bodies.pos_inv_mass[b][3];
            let body_dynamic = inv_m.is_finite() && inv_m > 0.0;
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

        // 3. NodeSoA continuum & rod nodes (`2*nb..2*nb+nn`).
        for i in 0..nn {
            sim_node.push((nb * 2 + i) as u32);
            let kind_raw = self.nodes.kind_owner[i][0];
            let fk = if kind_raw == NodeKind::CosseratRodNode as u32 {
                GEODE_FIBER_COSSERAT_ROD
            } else {
                GEODE_FIBER_DEFORMABLE
            };
            fiber_kind.push(fk);
            let m = self.nodes.pos_mass[i][3];
            if m.is_finite() && m > 0.0 {
                free_mask.push(true);
                d_mass.push(mat3_diag(m * inv_dt2));
            } else {
                free_mask.push(false);
                d_mass.push(MAT3_EYE);
            }
        }

        // Map BodySoA entity_id (`flags_owner[b][1]`) -> body index for contact event projection.
        let mut entity_to_body: HashMap<u32, usize> = HashMap::with_capacity(nb);
        for (b, fo) in self.bodies.flags_owner.iter().enumerate() {
            entity_to_body.entry(fo[1]).or_insert(b);
        }

        // 4. Collect caller-supplied edges and projected contact edges from obs_out.events.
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
            });
        }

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
            let na = body_lin_node[ba];
            let nb_node = body_lin_node[bb];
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
            });
        }

        // Stable sort & deterministic linear merge of duplicate (src, dst) edges.
        raw_edges.sort_by_key(|e| (e.src, e.dst));
        let mut edges = Vec::with_capacity(raw_edges.len());
        let mut idx = 0usize;
        while idx < raw_edges.len() {
            let first = raw_edges[idx];
            let key = (first.src, first.dst);
            let mut k_sum = first.stiffness;
            let mut rl_sum = first.stiffness * first.rest_len;
            let mut dir_sum = [
                first.stiffness * first.edge_dir[0],
                first.stiffness * first.edge_dir[1],
                first.stiffness * first.edge_dir[2],
            ];
            let mut strain_sum = first.stiffness * first.strain;
            let mut kind = first.edge_kind;
            idx += 1;
            while idx < raw_edges.len() && (raw_edges[idx].src, raw_edges[idx].dst) == key {
                let e = raw_edges[idx];
                k_sum += e.stiffness;
                rl_sum += e.stiffness * e.rest_len;
                dir_sum[0] += e.stiffness * e.edge_dir[0];
                dir_sum[1] += e.stiffness * e.edge_dir[1];
                dir_sum[2] += e.stiffness * e.edge_dir[2];
                strain_sum += e.stiffness * e.strain;
                kind = kind.max(e.edge_kind);
                idx += 1;
            }
            let wn = k_sum.max(1e-12);
            let (edge_dir, _) = safe_unit3(dir_sum, first.edge_dir);
            edges.push(GeodeSheafEdge {
                src: key.0,
                dst: key.1,
                stiffness: wn,
                rest_len: rl_sum / wn,
                edge_dir,
                strain: (strain_sum / wn).clamp(-5.0, 5.0),
                edge_kind: kind,
            });
        }

        // 5. Accumulate edge stiffness blocks into d_stiff and assemble d_phys & stiff_ratio.
        let mut d_stiff = vec![[0.0f32; 9]; num_nodes];
        for e in &edges {
            let k_par = e.stiffness;
            let k_perp = if e.edge_kind == GEODE_EDGE_COUPLING {
                k_par
            } else {
                0.05 * k_par
            };
            let dk = k_par - k_perp;
            let n = e.edge_dir;
            let block = [
                k_perp + dk * n[0] * n[0],
                dk * n[0] * n[1],
                dk * n[0] * n[2],
                dk * n[1] * n[0],
                k_perp + dk * n[1] * n[1],
                dk * n[1] * n[2],
                dk * n[2] * n[0],
                dk * n[2] * n[1],
                k_perp + dk * n[2] * n[2],
            ];
            for node_idx in [e.src as usize, e.dst as usize] {
                if free_mask[node_idx] {
                    for c in 0..9 {
                        d_stiff[node_idx][c] += block[c];
                    }
                }
            }
        }

        let mut d_phys = vec![MAT3_EYE; num_nodes];
        let mut stiff_ratio = vec![0.0f32; num_nodes];
        for v in 0..num_nodes {
            if !free_mask[v] {
                continue;
            }
            for c in 0..9 {
                d_phys[v][c] = d_mass[v][c] + d_stiff[v][c];
            }
            let tr_s = d_stiff[v][0] + d_stiff[v][4] + d_stiff[v][8];
            let tr_p = (d_phys[v][0] + d_phys[v][4] + d_phys[v][8]).max(1e-12);
            stiff_ratio[v] = (tr_s / tr_p).clamp(0.0, 1.0);
        }

        let graph = GeodeSheafGraph {
            num_nodes,
            fiber_kind,
            free_mask,
            d_phys,
            d_mass: Some(d_mass),
            stiff_ratio,
            edges,
        };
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
            },
            GeodeSheafEdge {
                src: base_sim + 3,
                dst: base_sim + 4,
                stiffness: 1500.0,
                rest_len: 0.133,
                edge_dir: [1.0, 0.0, 0.0],
                strain: 0.0,
                edge_kind: GEODE_EDGE_ELASTIC,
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
}
