//! Unified OpenCL-compatible Structure-of-Arrays (`WorldArena`) unifying all Kerf mechanics
//! subsystems (rigid bodies, fracture shards, ABA articulation links, Cosserat rods, DEC cloth,
//! MPM particles, and Eulerian grid bricks) into **6 canonical typed buffers** (`offset == 0`,
//! 16-byte aligned) plus one unified contact/fracture impulse event stream.
//!
//! Design invariants:
//! 1. **Single source of truth**: rigid bodies, fractured shards (`BodyKind::FractureShard`),
//!    articulation links (`BodyKind::ArticulationLink`), and kinematic solids occupy one
//!    contiguous `BodySoA`; cloth vertices, rod nodes, and MPM particles occupy one `NodeSoA`.
//! 2. **OpenCL / WebGPU portability**: `WORLD_ARENA_BUFFER_COUNT == 6 <= 8` storage buffers,
//!    every record uses 16-byte aligned `[f32; 4]` / `[u32; 4]` lanes with zero sub-buffer offset.
//! 3. **Zero-copy observer & audio feeding**: `SceneGeo` holds the canonical posed triangle soup +
//!    per-triangle [`AcousticMaterial`] for shared LBVH / AOV / LiDAR / 4D-acoustics queries, while
//!    `EventAndObsOut` streams solver contact & fracture impulses directly into Modal Foley without
//!    re-running physics.

mod geode;
mod sync;
pub use geode::{ArenaDispatchSummary, ArenaSolverDomain, GeodeNodeRole, WorldArenaActiveGeodeMap};

use kerf_geom::acoustics::AcousticMaterial;
use kerf_geom::bvh::try_unit3;
use kerf_geom::lie::Se3;

/// Total GPU/OpenCL typed storage buffer count owned by [`WorldArena`] (strictly `<= 8`).
pub const WORLD_ARENA_BUFFER_COUNT: usize = 6;

/// Canonical mechanics slot discriminant stored in `BodySoA::flags_owner[i][0]`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Rigid = 0,
    FractureShard = 1,
    ArticulationLink = 2,
    KinematicSolid = 3,
}

/// Canonical point/node discriminant stored in `NodeSoA::kind_owner[i][0]`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    ClothVertex = 0,
    CosseratRodNode = 1,
    MpmParticle = 2,
    SimParticle = 3,
}

/// Canonical impulse/fracture event discriminant stored in [`ArenaImpulseEvent::kind`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaEventKind {
    RigidContact = 0,
    FractureBreak = 1,
    ArticulationContact = 2,
    ContinuumImpact = 3,
    FrictionSlip = 4,
}

/// Buffer 1: Header & simulation metadata (`#[repr(C)]`, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArenaHeader {
    pub body_count: u32,
    pub node_count: u32,
    pub brick_count: u32,
    pub tri_count: u32,
    pub event_count: u32,
    pub step: u32,
    pub _pad: [u32; 2],
    pub dt: f32,
    pub gravity: [f32; 3],
    pub time_sec: f64,
}

/// Buffer 2: Unified rigid / fracture-shard / articulation-link / kinematic-solid SoA.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BodySoA {
    /// `[px, py, pz, inv_mass]` (`inv_mass == 0` => static / kinematic).
    pub pos_inv_mass: Vec<[f32; 4]>,
    /// Unit quaternion `[qx, qy, qz, qw]`.
    pub rot_quat: Vec<[f32; 4]>,
    /// `[vx, vy, vz, friction]`.
    pub lin_vel_fric: Vec<[f32; 4]>,
    /// `[wx, wy, wz, restitution]`.
    pub ang_vel_rest: Vec<[f32; 4]>,
    /// `[ix_inv, iy_inv, iz_inv, shape_kind]` (`0=sphere, 1=box, 2=capsule, 3=polyhedron`).
    pub inv_inertia_shape: Vec<[f32; 4]>,
    /// `[ex, ey, ez, bounding_radius]`.
    pub extents_radius: Vec<[f32; 4]>,
    /// `[body_kind, entity_id, weld_group_or_art_id, sub_index]`.
    pub flags_owner: Vec<[u32; 4]>,
}

impl BodySoA {
    pub fn clear(&mut self) {
        self.pos_inv_mass.clear();
        self.rot_quat.clear();
        self.lin_vel_fric.clear();
        self.ang_vel_rest.clear();
        self.inv_inertia_shape.clear();
        self.extents_radius.clear();
        self.flags_owner.clear();
    }

    pub fn len(&self) -> usize {
        self.pos_inv_mass.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos_inv_mass.is_empty()
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "flat SoA append unpacks body attributes directly without an intermediate struct copy"
    )]
    pub fn push_body(
        &mut self,
        pose: Se3,
        inv_mass: f32,
        lin_vel: [f32; 3],
        ang_vel: [f32; 3],
        friction: f32,
        restitution: f32,
        inv_inertia: [f32; 3],
        shape_kind: u32,
        extents: [f32; 3],
        bounding_radius: f32,
        kind: BodyKind,
        entity_id: u32,
        group_id: u32,
        sub_index: u32,
    ) {
        self.pos_inv_mass.push([
            pose.trans[0] as f32,
            pose.trans[1] as f32,
            pose.trans[2] as f32,
            inv_mass,
        ]);
        self.rot_quat.push([
            pose.rot.x as f32,
            pose.rot.y as f32,
            pose.rot.z as f32,
            pose.rot.w as f32,
        ]);
        self.lin_vel_fric
            .push([lin_vel[0], lin_vel[1], lin_vel[2], friction]);
        self.ang_vel_rest
            .push([ang_vel[0], ang_vel[1], ang_vel[2], restitution]);
        self.inv_inertia_shape.push([
            inv_inertia[0],
            inv_inertia[1],
            inv_inertia[2],
            shape_kind as f32,
        ]);
        self.extents_radius
            .push([extents[0], extents[1], extents[2], bounding_radius]);
        self.flags_owner
            .push([kind as u32, entity_id, group_id, sub_index]);
    }
}

/// Buffer 3: Unified cloth-vertex / Cosserat-rod-node / MPM-particle / sim-particle SoA.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeSoA {
    /// `[x, y, z, mass]` (`mass <= 0` => pinned).
    pub pos_mass: Vec<[f32; 4]>,
    /// `[vx, vy, vz, radius_or_vol0]`.
    pub vel_param: Vec<[f32; 4]>,
    /// Auxiliary 4-lane state (Cosserat quaternion / MPM Jp / rest-offset).
    pub aux_frame: Vec<[f32; 4]>,
    /// `[node_kind, entity_id, group_id, local_index]`.
    pub kind_owner: Vec<[u32; 4]>,
}

impl NodeSoA {
    pub fn clear(&mut self) {
        self.pos_mass.clear();
        self.vel_param.clear();
        self.aux_frame.clear();
        self.kind_owner.clear();
    }

    pub fn len(&self) -> usize {
        self.pos_mass.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos_mass.is_empty()
    }
}

/// Buffer 4: Unified sparse/dense Eulerian grid brick metadata & payload view (MPM + Fluid).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GridBrickPool {
    pub dims: [u32; 3],
    pub voxel_size: f32,
    pub origin: [f32; 3],
    pub active_bricks: u32,
    /// Packed cell summary `[density, temperature, speed, mass]` for active fluid/MPM grids.
    pub cell_summary: Vec<[f32; 4]>,
}

impl GridBrickPool {
    pub fn clear(&mut self) {
        self.dims = [0; 3];
        self.voxel_size = 0.0;
        self.origin = [0.0; 3];
        self.active_bricks = 0;
        self.cell_summary.clear();
    }
}

/// Buffer 5: Canonical world-space posed triangle soup shared by LBVH, optical AOVs, LiDAR,
/// and 4D acoustics (`P_4D`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SceneGeo {
    pub positions: Vec<[f64; 3]>,
    pub prev_positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_normals: Vec<[f64; 3]>,
    pub tri_colors: Vec<[f32; 3]>,
    pub tri_entity_ids: Vec<u32>,
    pub tri_acoustic_materials: Vec<AcousticMaterial>,
}

impl SceneGeo {
    pub fn clear(&mut self) {
        self.positions.clear();
        self.prev_positions.clear();
        self.triangles.clear();
        self.tri_normals.clear();
        self.tri_colors.clear();
        self.tri_entity_ids.clear();
        self.tri_acoustic_materials.clear();
    }

    /// Append a posed closed box (12 triangles) into the canonical scene geometry soup.
    pub fn push_box(
        &mut self,
        pose: Se3,
        prev_pose: Se3,
        half_extents: [f64; 3],
        color: [f32; 3],
        entity_id: u32,
        material: AcousticMaterial,
    ) {
        let [hx, hy, hz] = half_extents;
        let corners = [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ];
        const FACES: [[usize; 3]; 12] = [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ];
        let base = self.positions.len() as u32;
        for c in corners {
            self.positions.push(pose.apply_point(c));
            self.prev_positions.push(prev_pose.apply_point(c));
        }
        for [a, b, c] in FACES {
            let p0 = self.positions[base as usize + a];
            let p1 = self.positions[base as usize + b];
            let p2 = self.positions[base as usize + c];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let n = try_unit3(cross).unwrap_or([0.0, 1.0, 0.0]);
            self.triangles
                .push([base + a as u32, base + b as u32, base + c as u32]);
            self.tri_normals.push(n);
            self.tri_colors.push(color);
            self.tri_entity_ids.push(entity_id);
            self.tri_acoustic_materials.push(material);
        }
    }

    /// Append a posed low-poly icosahedron/octahedron sphere approximation (8 triangles) into the
    /// canonical scene geometry soup.
    pub fn push_sphere(
        &mut self,
        pose: Se3,
        prev_pose: Se3,
        radius: f64,
        color: [f32; 3],
        entity_id: u32,
        material: AcousticMaterial,
    ) {
        let r = radius.max(1e-4);
        let verts = [
            [r, 0.0, 0.0],
            [-r, 0.0, 0.0],
            [0.0, r, 0.0],
            [0.0, -r, 0.0],
            [0.0, 0.0, r],
            [0.0, 0.0, -r],
        ];
        const FACES: [[usize; 3]; 8] = [
            [2, 4, 0],
            [2, 1, 4],
            [2, 5, 1],
            [2, 0, 5],
            [3, 0, 4],
            [3, 4, 1],
            [3, 1, 5],
            [3, 5, 0],
        ];
        let base = self.positions.len() as u32;
        for v in verts {
            self.positions.push(pose.apply_point(v));
            self.prev_positions.push(prev_pose.apply_point(v));
        }
        for [a, b, c] in FACES {
            let p0 = self.positions[base as usize + a];
            let p1 = self.positions[base as usize + b];
            let p2 = self.positions[base as usize + c];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let cross = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let n = try_unit3(cross).unwrap_or([0.0, 1.0, 0.0]);
            self.triangles
                .push([base + a as u32, base + b as u32, base + c as u32]);
            self.tri_normals.push(n);
            self.tri_colors.push(color);
            self.tri_entity_ids.push(entity_id);
            self.tri_acoustic_materials.push(material);
        }
    }
}

/// One unified contact, fracture-break, or continuum-impact impulse event streamed directly from
/// physics solvers into Modal Foley and telemetry observers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArenaImpulseEvent {
    pub time_sec: f64,
    pub pos: [f64; 3],
    pub normal: [f64; 3],
    pub impulse_ns: f64,
    pub body_a: u32,
    pub body_b: u32,
    pub material_tag: u32,
    pub kind: ArenaEventKind,
}

/// Buffer 6: Unified event & observer output stream.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EventAndObsOut {
    pub events: Vec<ArenaImpulseEvent>,
}

impl EventAndObsOut {
    pub fn push(&mut self, ev: ArenaImpulseEvent) {
        if ev.impulse_ns.is_finite() && ev.impulse_ns > 0.0 {
            self.events.push(ev);
        }
    }

    pub fn drain_events(&mut self) -> Vec<ArenaImpulseEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn clear(&mut self) {
        self.events.clear();
    }
}

/// Single unified mechanics arena consolidating all Kerf physics state into 6 OpenCL-compatible
/// typed buffers (`header`, `bodies`, `nodes`, `grid`, `scene_geo`, `obs_out`).
#[derive(Clone, Debug, Default)]
pub struct WorldArena {
    pub header: ArenaHeader,
    pub bodies: BodySoA,
    pub nodes: NodeSoA,
    pub grid: GridBrickPool,
    pub scene_geo: SceneGeo,
    pub obs_out: EventAndObsOut,
}

impl WorldArena {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of typed GPU/OpenCL storage buffers represented by this arena (always `6 <= 8`).
    pub const fn gpu_buffer_count() -> usize {
        WORLD_ARENA_BUFFER_COUNT
    }

    /// Refresh header counts from the populated buffers.
    pub fn refresh_header(&mut self, dt: f32, gravity: [f32; 3], step: u32, time_sec: f64) {
        self.header = ArenaHeader {
            body_count: self.bodies.len() as u32,
            node_count: self.nodes.len() as u32,
            brick_count: self.grid.active_bricks,
            tri_count: self.scene_geo.triangles.len() as u32,
            event_count: self.obs_out.events.len() as u32,
            step,
            _pad: [0; 2],
            dt,
            gravity,
            time_sec,
        };
    }

    /// Apply a passive `GEODE 0006` Mori–Zwanzig internal-state (`z_c`) GENERIC closure step over
    /// the active [`ArenaSolverDomain::Geode`] graph edges in mass-whitened coordinates
    /// $\tilde{p}_i = \sqrt{m_i}\,v_i$ (so $\tfrac{1}{2}\|\tilde{p}\|^2 = \tfrac{1}{2}\sum m_i\|v_i\|^2$
    /// identically even for unequal masses), closing all 3 velocity axes when `state_dim == 1`.
    pub fn step_mori_zwanzig_closure(
        &mut self,
        extra_edges: &[crate::accel::PhysicsEdge],
        z_c: &mut Vec<f64>,
        dt: f64,
        accel: &dyn crate::accel::PhysicsAccelerator,
    ) -> Option<crate::accel::MoriZwanzigClosureReport> {
        let (sd, id) = accel.mori_zwanzig_dims()?;
        if !(dt.is_finite() && dt > 0.0) || id == 0 || (sd != 1 && sd != 3) {
            return None;
        }
        let (graph, map) = self.to_geode_active_graph(extra_edges);
        let n = graph.num_nodes;
        if n == 0 {
            return None;
        }
        let edges: Vec<(u32, u32)> = graph.edges.iter().map(|e| (e.src, e.dst)).collect();
        let (mut pos, mut vel, mut sqrt_m) = (vec![[0.0; 3]; n], vec![[0.0; 3]; n], vec![0.0; n]);
        for (i, &nid_opt) in map.sim_node.iter().enumerate() {
            let Some(nid) = nid_opt else { continue };
            let (idx, pm, vm) = (
                nid as usize,
                self.nodes.pos_mass[i],
                self.nodes.vel_param[i],
            );
            pos[idx] = [f64::from(pm[0]), f64::from(pm[1]), f64::from(pm[2])];
            vel[idx] = [f64::from(vm[0]), f64::from(vm[1]), f64::from(vm[2])];
            sqrt_m[idx] = if graph.free_mask[idx] && pm[3] > 1e-9 {
                f64::from(pm[3]).sqrt()
            } else {
                0.0
            };
        }
        for (b, &nid_opt) in map.body_lin_node.iter().enumerate() {
            let Some(nid) = nid_opt else { continue };
            let (idx, pm, vf) = (
                nid as usize,
                self.bodies.pos_inv_mass[b],
                self.bodies.lin_vel_fric[b],
            );
            pos[idx] = [f64::from(pm[0]), f64::from(pm[1]), f64::from(pm[2])];
            vel[idx] = [f64::from(vf[0]), f64::from(vf[1]), f64::from(vf[2])];
            sqrt_m[idx] = if graph.free_mask[idx] && pm[3] > 1e-9 {
                (1.0 / f64::from(pm[3])).sqrt()
            } else {
                0.0
            };
        }
        let (axes, z_stride) = (if sd == 3 { 1 } else { 3 }, n * id);
        let mut z_work = z_c.clone();
        if z_work.len() != axes * z_stride {
            z_work.resize(axes * z_stride, 0.0);
        }
        let mut vel_out = vel.clone();
        let mut tot = crate::accel::MoriZwanzigClosureReport {
            passive: true,
            ..crate::accel::MoriZwanzigClosureReport::default()
        };
        for ax in 0..axes {
            let (mut q_c, mut p_c) = (vec![0.0; n * sd], vec![0.0; n * sd]);
            for idx in 0..n {
                for d in 0..sd {
                    q_c[idx * sd + d] = pos[idx][ax + d];
                    p_c[idx * sd + d] = sqrt_m[idx] * vel[idx][ax + d];
                }
            }
            let z_sl = &mut z_work[ax * z_stride..(ax + 1) * z_stride];
            let rep = accel.apply_mori_zwanzig_closure(&q_c, &mut p_c, z_sl, &edges, dt)?;
            if !rep.verify_passivity(1e-6) {
                return None;
            }
            tot.energy_before += rep.energy_before;
            tot.energy_after += rep.energy_after;
            tot.internal_energy_before += rep.internal_energy_before;
            tot.internal_energy_after += rep.internal_energy_after;
            tot.dissipated_energy += rep.dissipated_energy;
            tot.passive &= rep.passive;
            for idx in 0..n {
                if sqrt_m[idx] > 0.0 {
                    for d in 0..sd {
                        vel_out[idx][ax + d] = p_c[idx * sd + d] / sqrt_m[idx];
                    }
                }
            }
        }
        *z_c = z_work;
        for (i, &nid_opt) in map.sim_node.iter().enumerate() {
            if let Some(nid) = nid_opt
                && sqrt_m[nid as usize] > 0.0
            {
                let v = vel_out[nid as usize];
                self.nodes.vel_param[i][..3].copy_from_slice(&[
                    v[0] as f32,
                    v[1] as f32,
                    v[2] as f32,
                ]);
            }
        }
        for (b, &nid_opt) in map.body_lin_node.iter().enumerate() {
            if let Some(nid) = nid_opt
                && sqrt_m[nid as usize] > 0.0
            {
                let v = vel_out[nid as usize];
                self.bodies.lin_vel_fric[b][..3].copy_from_slice(&[
                    v[0] as f32,
                    v[1] as f32,
                    v[2] as f32,
                ]);
            }
        }
        Some(tot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coupling::CoupledMultiphysicsWorld;
    use crate::rod::{CosseratRod, CosseratRodConfig};
    use crate::surface::SurfaceMeshSpec;
    use crate::world::{RigidBody, DEFAULT_STEP_FLICKS};

    #[test]
    fn world_arena_unifies_multiphysics_into_six_opencl_compatible_buffers() {
        assert!(WorldArena::gpu_buffer_count() <= 8);
        let mut coupled = CoupledMultiphysicsWorld::default();
        coupled.rigid_bodies.push(RigidBody::dynamic_box(
            [0.0, 1.0, 0.0],
            [0.0; 3],
            [0.2, 0.2, 0.2],
            2.0,
        ));
        let cloth_spec = SurfaceMeshSpec::try_new(
            vec![[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 2.0, 1.0]],
            vec![[0, 1, 2]],
            DEFAULT_STEP_FLICKS,
        )
        .unwrap();
        let cloth_state = cloth_spec.initial_state();
        coupled.cloth = Some((cloth_spec, cloth_state));
        coupled.rods.push(CosseratRod::straight(
            [0.0, 1.5, 0.0],
            [0.5, 1.5, 0.0],
            4,
            CosseratRodConfig::default(),
        ));

        let mut arena = WorldArena::new();
        arena.sync_from_coupled(&coupled, 1.0 / 120.0, 1, 1.0 / 120.0);

        assert_eq!(arena.header.body_count, 1);
        assert_eq!(arena.bodies.flags_owner[0][0], BodyKind::Rigid as u32);
        // 3 cloth vertices + 5 rod nodes = 8 unified nodes
        assert_eq!(arena.header.node_count, 8);
        // 12 box tris + 1 cloth tri = 13 canonical scene triangles
        assert_eq!(arena.header.tri_count, 13);
        assert_eq!(
            arena.scene_geo.tri_acoustic_materials.len(),
            arena.scene_geo.triangles.len()
        );
    }
}
