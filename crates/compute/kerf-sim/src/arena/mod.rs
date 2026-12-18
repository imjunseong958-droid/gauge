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
pub use geode::{
    ArenaDispatchSummary, ArenaSolverDomain, GeodeNodeRole, WorldArenaActiveGeodeMap,
    WorldArenaGeodeMap,
};

use kerf_geom::acoustics::AcousticMaterial;
use kerf_geom::bvh::try_unit3;
use kerf_geom::lie::Se3;

use crate::coupling::{CoupledMultiphysicsWorld, SolidGeometry};
use crate::fracture::FractureWorld;
use crate::world::{Collider, WorldSpec, WorldState};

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

    /// Synchronize the unified arena from a [`CoupledMultiphysicsWorld`] snapshot without
    /// duplicating solver state across parallel registries.
    pub fn sync_from_coupled(
        &mut self,
        world: &CoupledMultiphysicsWorld,
        dt: f64,
        step: u32,
        time_sec: f64,
    ) {
        self.bodies.clear();
        self.nodes.clear();
        self.grid.clear();
        self.scene_geo.clear();

        let mut next_entity = 1u32;

        // 1. Dynamic / static rigid bodies
        for (bi, body) in world.rigid_bodies.iter().enumerate() {
            let (shape_kind, extents, rad) = match body.collider {
                Collider::Sphere { radius } => (0u32, [radius as f32, 0.0, 0.0], radius as f32),
                Collider::Box { half_extents } => {
                    let r = (half_extents[0] * half_extents[0]
                        + half_extents[1] * half_extents[1]
                        + half_extents[2] * half_extents[2])
                        .sqrt() as f32;
                    (
                        1u32,
                        [
                            half_extents[0] as f32,
                            half_extents[1] as f32,
                            half_extents[2] as f32,
                        ],
                        r,
                    )
                }
                _ => (3u32, [0.1, 0.1, 0.1], 0.17),
            };
            let eid = next_entity;
            next_entity += 1;
            self.bodies.push_body(
                body.pose,
                if body.is_dynamic() {
                    body.inv_mass as f32
                } else {
                    0.0
                },
                [
                    body.twist.v[0] as f32,
                    body.twist.v[1] as f32,
                    body.twist.v[2] as f32,
                ],
                [
                    body.twist.omega[0] as f32,
                    body.twist.omega[1] as f32,
                    body.twist.omega[2] as f32,
                ],
                body.friction as f32,
                body.restitution as f32,
                [
                    body.inv_inertia[0] as f32,
                    body.inv_inertia[1] as f32,
                    body.inv_inertia[2] as f32,
                ],
                shape_kind,
                extents,
                rad,
                BodyKind::Rigid,
                eid,
                0,
                bi as u32,
            );
            match body.collider {
                Collider::Box { half_extents } => {
                    self.scene_geo.push_box(
                        body.pose,
                        body.pose,
                        half_extents,
                        [0.7, 0.72, 0.76],
                        eid,
                        AcousticMaterial::CONCRETE,
                    );
                }
                Collider::Sphere { radius } => {
                    self.scene_geo.push_sphere(
                        body.pose,
                        body.pose,
                        radius,
                        [0.75, 0.55, 0.45],
                        eid,
                        AcousticMaterial::METAL,
                    );
                }
                _ => {}
            }
        }

        // 2. Articulation links
        for (ai, art) in world.articulations.iter().enumerate() {
            for (li, j) in art.skeleton.joints.iter().enumerate() {
                let pose = art.link_poses()[li];
                let twist = art.link_twists()[li];
                let eid = next_entity;
                next_entity += 1;
                let (shape_kind, extents, rad) = match j.collider {
                    Some(col) => match col.shape {
                        kerf_geom::skel::LinkShape::Sphere { radius } => {
                            (0u32, [radius as f32, 0.0, 0.0], radius as f32)
                        }
                        kerf_geom::skel::LinkShape::Box { half_extents } => (
                            1u32,
                            [
                                half_extents[0] as f32,
                                half_extents[1] as f32,
                                half_extents[2] as f32,
                            ],
                            (half_extents[0] * half_extents[0]
                                + half_extents[1] * half_extents[1]
                                + half_extents[2] * half_extents[2])
                                .sqrt() as f32,
                        ),
                        kerf_geom::skel::LinkShape::Capsule { radius, length } => (
                            2u32,
                            [radius as f32, length as f32, 0.0],
                            (0.5 * length + radius) as f32,
                        ),
                    },
                    None => (0u32, [0.05, 0.0, 0.0], 0.05),
                };
                let inv_m = if j.inertia.mass > 0.0 {
                    (1.0 / j.inertia.mass) as f32
                } else {
                    0.0
                };
                self.bodies.push_body(
                    pose,
                    inv_m,
                    [twist.v[0] as f32, twist.v[1] as f32, twist.v[2] as f32],
                    [
                        twist.omega[0] as f32,
                        twist.omega[1] as f32,
                        twist.omega[2] as f32,
                    ],
                    j.collider.map_or(0.5, |c| c.friction as f32),
                    0.0,
                    [0.0; 3],
                    shape_kind,
                    extents,
                    rad,
                    BodyKind::ArticulationLink,
                    eid,
                    ai as u32,
                    li as u32,
                );
            }
        }

        // 3. Kinematic / extra solids
        for (ki, s) in world.extra_solids.iter().enumerate() {
            let eid = next_entity;
            next_entity += 1;
            let (shape_kind, extents, rad) = match s.geometry {
                SolidGeometry::Sphere { radius } => {
                    (0u32, [radius as f32, 0.0, 0.0], radius as f32)
                }
                SolidGeometry::Box { half_extents } => (
                    1u32,
                    [
                        half_extents[0] as f32,
                        half_extents[1] as f32,
                        half_extents[2] as f32,
                    ],
                    (half_extents[0] * half_extents[0]
                        + half_extents[1] * half_extents[1]
                        + half_extents[2] * half_extents[2])
                        .sqrt() as f32,
                ),
                SolidGeometry::Capsule { radius, length } => (
                    2u32,
                    [radius as f32, length as f32, 0.0],
                    (0.5 * length + radius) as f32,
                ),
                SolidGeometry::Cup {
                    outer_radius,
                    height,
                    ..
                } => (
                    3u32,
                    [outer_radius as f32, height as f32, outer_radius as f32],
                    (outer_radius * outer_radius + 0.25 * height * height).sqrt() as f32,
                ),
                SolidGeometry::SparseSdf(_) => (3u32, [0.5, 0.5, 0.5], 0.87),
            };
            self.bodies.push_body(
                s.pose,
                0.0,
                [
                    s.twist.v[0] as f32,
                    s.twist.v[1] as f32,
                    s.twist.v[2] as f32,
                ],
                [
                    s.twist.omega[0] as f32,
                    s.twist.omega[1] as f32,
                    s.twist.omega[2] as f32,
                ],
                s.friction as f32,
                0.0,
                [0.0; 3],
                shape_kind,
                extents,
                rad,
                BodyKind::KinematicSolid,
                eid,
                0,
                ki as u32,
            );
        }

        // 4. Cloth vertices -> NodeSoA + SceneGeo
        if let Some((spec, state)) = &world.cloth {
            let eid = next_entity;
            next_entity += 1;
            let masses = spec.operator().mass();
            let base = self.scene_geo.positions.len() as u32;
            for (vi, (&p, &v)) in state
                .positions
                .iter()
                .zip(state.velocities.iter())
                .enumerate()
            {
                let m = if spec.pinned.get(vi).copied().unwrap_or(false) {
                    0.0
                } else {
                    (spec.area_density * masses[vi]) as f32
                };
                self.nodes
                    .pos_mass
                    .push([p[0] as f32, p[1] as f32, p[2] as f32, m]);
                self.nodes
                    .vel_param
                    .push([v[0] as f32, v[1] as f32, v[2] as f32, 0.0]);
                self.nodes.aux_frame.push([0.0; 4]);
                self.nodes
                    .kind_owner
                    .push([NodeKind::ClothVertex as u32, eid, 0, vi as u32]);
                self.scene_geo.positions.push(p);
                self.scene_geo.prev_positions.push(p);
            }
            for tri in spec.triangles() {
                let p0 = state.positions[tri[0] as usize];
                let p1 = state.positions[tri[1] as usize];
                let p2 = state.positions[tri[2] as usize];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let n = try_unit3([
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ])
                .unwrap_or([0.0, 1.0, 0.0]);
                self.scene_geo
                    .triangles
                    .push([base + tri[0], base + tri[1], base + tri[2]]);
                self.scene_geo.tri_normals.push(n);
                self.scene_geo.tri_colors.push([0.82, 0.78, 0.72]);
                self.scene_geo.tri_entity_ids.push(eid);
                self.scene_geo
                    .tri_acoustic_materials
                    .push(AcousticMaterial::FABRIC);
            }
        }

        // 5. Cosserat rod nodes -> NodeSoA
        for (ri, rod) in world.rods.iter().enumerate() {
            let eid = next_entity;
            next_entity += 1;
            let rad = rod.config.radius as f32;
            for (ni, (&p, &v)) in rod.positions.iter().zip(rod.velocities.iter()).enumerate() {
                let m = if rod.inv_masses[ni] > 0.0 {
                    (1.0 / rod.inv_masses[ni]) as f32
                } else {
                    0.0
                };
                let q = rod
                    .orientations
                    .get(ni.min(rod.orientations.len().saturating_sub(1)))
                    .copied()
                    .unwrap_or(kerf_geom::lie::Quat::IDENTITY);
                self.nodes
                    .pos_mass
                    .push([p[0] as f32, p[1] as f32, p[2] as f32, m]);
                self.nodes
                    .vel_param
                    .push([v[0] as f32, v[1] as f32, v[2] as f32, rad]);
                self.nodes
                    .aux_frame
                    .push([q.x as f32, q.y as f32, q.z as f32, q.w as f32]);
                self.nodes.kind_owner.push([
                    NodeKind::CosseratRodNode as u32,
                    eid,
                    ri as u32,
                    ni as u32,
                ]);
            }
        }

        // 6. MPM particles -> NodeSoA & GridBrickPool metadata
        if let Some(mpm) = &world.mpm {
            let eid = next_entity;
            let cfg = mpm.config();
            self.grid.dims = [cfg.dims[0] as u32, cfg.dims[1] as u32, cfg.dims[2] as u32];
            self.grid.voxel_size = cfg.voxel_size as f32;
            self.grid.origin = [
                cfg.origin[0] as f32,
                cfg.origin[1] as f32,
                cfg.origin[2] as f32,
            ];
            for (pi, p) in mpm.particles().iter().enumerate() {
                self.nodes.pos_mass.push([
                    p.pos[0] as f32,
                    p.pos[1] as f32,
                    p.pos[2] as f32,
                    p.mass as f32,
                ]);
                self.nodes.vel_param.push([
                    p.vel[0] as f32,
                    p.vel[1] as f32,
                    p.vel[2] as f32,
                    p.vol0 as f32,
                ]);
                self.nodes.aux_frame.push([p.jp as f32, 0.0, 0.0, 0.0]);
                self.nodes
                    .kind_owner
                    .push([NodeKind::MpmParticle as u32, eid, 0, pi as u32]);
            }
        }
        if let Some(fluid) = &world.fluid {
            let cfg = &fluid.cfg;
            if self.grid.dims == [0; 3] {
                self.grid.dims = [cfg.dims[0] as u32, cfg.dims[1] as u32, cfg.dims[2] as u32];
                self.grid.voxel_size = cfg.voxel_size;
                self.grid.origin = cfg.origin;
            }
            self.grid.active_bricks =
                fluid.extract_sparse_volumes(1e-3).0.active_block_count() as u32;
        }

        self.refresh_header(
            dt as f32,
            [
                world.gravity[0] as f32,
                world.gravity[1] as f32,
                world.gravity[2] as f32,
            ],
            step,
            time_sec,
        );
    }

    /// Synchronize the unified arena from a [`CoupledMultiphysicsWorld`] snapshot together with
    /// the contact/continuum impulse events emitted by [`crate::coupling::CouplingStepReport`].
    pub fn sync_from_coupled_with_report(
        &mut self,
        world: &CoupledMultiphysicsWorld,
        report: &crate::coupling::CouplingStepReport,
        dt: f64,
        step: u32,
        time_sec: f64,
    ) {
        self.obs_out.clear();
        for &(mut ev) in &report.impulse_events {
            ev.time_sec = time_sec;
            self.obs_out.push(ev);
        }
        self.sync_from_coupled(world, dt, step, time_sec);
    }

    /// Synchronize the unified arena from a [`FractureWorld`], mapping every Voronoi shard into
    /// `BodySoA` (`BodyKind::FractureShard`) and emitting recent [`BreakEvent`]s into `obs_out`.
    pub fn sync_from_fracture(&mut self, fw: &FractureWorld, dt: f64, step: u32, time_sec: f64) {
        self.bodies.clear();
        for (pi, piece) in fw.pieces.iter().enumerate() {
            self.bodies.push_body(
                piece.pose,
                piece.inv_mass as f32,
                [
                    piece.vel[0] as f32,
                    piece.vel[1] as f32,
                    piece.vel[2] as f32,
                ],
                [
                    piece.omega[0] as f32,
                    piece.omega[1] as f32,
                    piece.omega[2] as f32,
                ],
                fw.config.friction as f32,
                fw.config.restitution as f32,
                [
                    piece.inv_inertia_local[0] as f32,
                    piece.inv_inertia_local[1] as f32,
                    piece.inv_inertia_local[2] as f32,
                ],
                3,
                [piece.bounding_radius as f32; 3],
                piece.bounding_radius as f32,
                BodyKind::FractureShard,
                (pi + 1) as u32,
                piece.piece_id.max(0) as u32,
                pi as u32,
            );
        }
        for ev in &fw.break_events {
            self.obs_out.push(ArenaImpulseEvent {
                time_sec: ev.time.seconds(),
                pos: ev.anchor,
                normal: [0.0, 1.0, 0.0],
                impulse_ns: ev.impulse,
                body_a: ev.piece_a.max(0) as u32,
                body_b: ev.piece_b.max(0) as u32,
                material_tag: 0,
                kind: ArenaEventKind::FractureBreak,
            });
        }
        self.refresh_header(
            dt as f32,
            [
                fw.config.gravity[0] as f32,
                fw.config.gravity[1] as f32,
                fw.config.gravity[2] as f32,
            ],
            step,
            time_sec,
        );
    }

    /// Synchronize the unified arena from a rigid-body [`WorldSpec`] / [`WorldState`] snapshot.
    pub fn sync_from_world(
        &mut self,
        spec: &WorldSpec,
        state: &WorldState,
        dt: f64,
        time_sec: f64,
    ) {
        self.bodies.clear();
        self.nodes.clear();
        for (bi, body) in state.bodies.iter().enumerate() {
            let (shape_kind, extents, rad) = match body.collider {
                Collider::Sphere { radius } => (0u32, [radius as f32, 0.0, 0.0], radius as f32),
                Collider::Box { half_extents } => (
                    1u32,
                    [
                        half_extents[0] as f32,
                        half_extents[1] as f32,
                        half_extents[2] as f32,
                    ],
                    (half_extents[0] * half_extents[0]
                        + half_extents[1] * half_extents[1]
                        + half_extents[2] * half_extents[2])
                        .sqrt() as f32,
                ),
                _ => (3u32, [0.1, 0.1, 0.1], 0.17),
            };
            self.bodies.push_body(
                body.pose,
                if body.is_dynamic() {
                    body.inv_mass as f32
                } else {
                    0.0
                },
                [
                    body.twist.v[0] as f32,
                    body.twist.v[1] as f32,
                    body.twist.v[2] as f32,
                ],
                [
                    body.twist.omega[0] as f32,
                    body.twist.omega[1] as f32,
                    body.twist.omega[2] as f32,
                ],
                body.friction as f32,
                body.restitution as f32,
                [
                    body.inv_inertia[0] as f32,
                    body.inv_inertia[1] as f32,
                    body.inv_inertia[2] as f32,
                ],
                shape_kind,
                extents,
                rad,
                BodyKind::Rigid,
                (bi + 1) as u32,
                0,
                bi as u32,
            );
        }
        for (pi, p) in state.particles.iter().enumerate() {
            self.nodes
                .pos_mass
                .push([p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32, 1.0]);
            self.nodes.vel_param.push([
                p.vel[0] as f32,
                p.vel[1] as f32,
                p.vel[2] as f32,
                p.age as f32,
            ]);
            self.nodes.aux_frame.push([p.life as f32, 0.0, 0.0, 0.0]);
            self.nodes
                .kind_owner
                .push([NodeKind::SimParticle as u32, 0, 0, pi as u32]);
        }
        self.obs_out.events.clear();
        self.obs_out
            .events
            .extend_from_slice(&state.contact_impulses);
        self.refresh_header(
            dt as f32,
            [
                spec.gravity[0] as f32,
                spec.gravity[1] as f32,
                spec.gravity[2] as f32,
            ],
            state.step as u32,
            time_sec,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
