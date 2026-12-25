//! WorldArena synchronization from CoupledMultiphysicsWorld, FractureWorld, and rigid WorldSpec,
//! plus unified PhysicsGraph edge deduplication and diagonal-block assembly.

use crate::accel::{PhysicsCouplingKind, PhysicsEdge, PhysicsGraph, PhysicsNodeKind};
use gauge_geom::acoustics::AcousticMaterial;
use gauge_geom::bvh::try_unit3;

use crate::coupling::{CoupledMultiphysicsWorld, SolidGeometry};
use crate::fracture::FractureWorld;
use crate::world::{Collider, WorldSpec, WorldState};

use super::geode::{safe_unit3, MAT3_EYE};
use super::{ArenaEventKind, ArenaImpulseEvent, BodyKind, NodeKind, WorldArena};

impl WorldArena {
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
                Collider::Capsule { radius, length } => (
                    2u32,
                    [radius as f32, length as f32, 0.0],
                    (0.5 * length + radius) as f32,
                ),
                Collider::Cup {
                    outer_radius,
                    height,
                    ..
                } => (
                    3u32,
                    [outer_radius as f32, height as f32, outer_radius as f32],
                    (outer_radius * outer_radius + height * height).sqrt() as f32,
                ),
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
        for (ai, art_named) in world.articulations.iter().enumerate() {
            let art = &art_named.domain;
            for (li, j) in art.skeleton.joints.iter().enumerate() {
                let pose = art.link_poses()[li];
                let twist = art.link_twists()[li];
                let eid = next_entity;
                next_entity += 1;
                let (shape_kind, extents, rad) = match j.collider {
                    Some(col) => match col.shape {
                        gauge_geom::skel::LinkShape::Sphere { radius } => {
                            (0u32, [radius as f32, 0.0, 0.0], radius as f32)
                        }
                        gauge_geom::skel::LinkShape::Box { half_extents } => (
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
                        gauge_geom::skel::LinkShape::Capsule { radius, length } => (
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
        for (ci, cloth_named) in world.cloths.iter().enumerate() {
            let (spec, state) = (&cloth_named.domain.spec, &cloth_named.domain.state);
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
                self.nodes.kind_owner.push([
                    NodeKind::ClothVertex as u32,
                    eid,
                    ci as u32,
                    vi as u32,
                ]);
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
        for (ri, rod_named) in world.rods.iter().enumerate() {
            let rod = &rod_named.domain;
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
                    .unwrap_or(gauge_geom::lie::Quat::IDENTITY);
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

        // 5b. 3D Tet FEM nodes -> NodeSoA (deformable Grade-1)
        let cloth_group_base = world.cloths.len().max(1);
        for (ti, tet_named) in world.tet_bodies.iter().enumerate() {
            let (spec, state) = &tet_named.domain;
            let eid = next_entity;
            next_entity += 1;
            let vols = spec.nodal_volumes();
            for (vi, (&p, &v)) in state.positions.iter().zip(&state.velocities).enumerate() {
                let m = if spec.pinned.get(vi).copied().unwrap_or(false) {
                    0.0
                } else {
                    (spec.density * vols[vi]) as f32
                };
                self.nodes
                    .pos_mass
                    .push([p[0] as f32, p[1] as f32, p[2] as f32, m]);
                self.nodes
                    .vel_param
                    .push([v[0] as f32, v[1] as f32, v[2] as f32, 0.0]);
                self.nodes.aux_frame.push([0.0; 4]);
                self.nodes.kind_owner.push([
                    NodeKind::ClothVertex as u32,
                    eid,
                    (cloth_group_base + ti) as u32,
                    vi as u32,
                ]);
            }
        }
        // 5c. Voronoi fracture shards -> BodySoA
        for fw_named in &world.fractures {
            self.append_fracture_shards(&fw_named.domain, &mut next_entity);
        }

        // 6. MPM particles -> NodeSoA & GridBrickPool metadata
        for (mi, mpm_named) in world.mpms.iter().enumerate() {
            let mpm = &mpm_named.domain;
            let eid = next_entity;
            next_entity += 1;
            if mi == 0 {
                let cfg = mpm.config();
                self.grid.dims = [cfg.dims[0] as u32, cfg.dims[1] as u32, cfg.dims[2] as u32];
                self.grid.voxel_size = cfg.voxel_size as f32;
                self.grid.origin = [
                    cfg.origin[0] as f32,
                    cfg.origin[1] as f32,
                    cfg.origin[2] as f32,
                ];
            }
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
                self.nodes.kind_owner.push([
                    NodeKind::MpmParticle as u32,
                    eid,
                    mi as u32,
                    pi as u32,
                ]);
            }
        }
        if !world.fluids.is_empty() {
            let mut total_active = 0u32;
            self.grid.cell_summary.clear();
            for (fi, fluid_named) in world.fluids.iter().enumerate() {
                let fluid = &fluid_named.domain.grid;
                let (cfg, [nx, ny, nz]) = (&fluid.cfg, fluid.cfg.dims);
                if fi == 0 {
                    (self.grid.dims, self.grid.voxel_size, self.grid.origin) = (
                        [nx as u32, ny as u32, nz as u32],
                        cfg.voxel_size,
                        cfg.origin,
                    );
                }
                let ((bnx, bny, bnz), (dens, temp), (u_s, v_s, w_s)) = (
                    (nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4)),
                    (fluid.density_slice(), fluid.temperature_slice()),
                    fluid.velocity_slices(),
                );
                let (mp_rho, cell_vol) = (
                    fluid.multiphase().map(|m| m.rho.as_slice()),
                    cfg.voxel_size.powi(3),
                );
                self.grid.cell_summary.reserve(bnx * bny * bnz);
                for bz in 0..bnz {
                    for by in 0..bny {
                        for bx in 0..bnx {
                            let (mut d_sum, mut t_sum, mut s_sum, mut m_sum, mut cnt) =
                                (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0u32);
                            for k in (bz * 4)..((bz * 4 + 4).min(nz)) {
                                for j in (by * 4)..((by * 4 + 4).min(ny)) {
                                    for i in (bx * 4)..((bx * 4 + 4).min(nx)) {
                                        let cid = i + nx * (j + ny * k);
                                        let ux = 0.5
                                            * (u_s[i + (nx + 1) * (j + ny * k)]
                                                + u_s[i + 1 + (nx + 1) * (j + ny * k)]);
                                        let vy = 0.5
                                            * (v_s[i + nx * (j + (ny + 1) * k)]
                                                + v_s[i + nx * (j + 1 + (ny + 1) * k)]);
                                        let wz = 0.5
                                            * (w_s[i + nx * (j + ny * k)]
                                                + w_s[i + nx * (j + ny * (k + 1))]);
                                        d_sum += dens[cid];
                                        t_sum += temp[cid];
                                        s_sum += (ux * ux + vy * vy + wz * wz).sqrt();
                                        m_sum += mp_rho
                                            .map_or(1.2 + dens[cid].max(0.0), |r| r[cid])
                                            * cell_vol;
                                        cnt += 1;
                                    }
                                }
                            }
                            let inv_c = 1.0 / cnt.max(1) as f32;
                            let (md, mt, ms) = (d_sum * inv_c, t_sum * inv_c, s_sum * inv_c);
                            let is_act = md > 1e-4
                                || ms > 1e-4
                                || mp_rho.is_some_and(|_| m_sum > 2.4 * cell_vol * cnt as f32);
                            total_active += u32::from(is_act);
                            self.grid.cell_summary.push([
                                md,
                                mt,
                                ms,
                                if is_act { m_sum } else { 0.0 },
                            ]);
                        }
                    }
                }
            }
            self.grid.active_bricks = total_active;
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

    fn append_fracture_shards(&mut self, fw: &FractureWorld, next_entity: &mut u32) {
        for (pi, piece) in fw.pieces.iter().enumerate() {
            let eid = *next_entity;
            *next_entity += 1;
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
                eid,
                piece.piece_id.max(0) as u32,
                pi as u32,
            );
        }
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
        let mut next_entity = 1u32;
        self.append_fracture_shards(fw, &mut next_entity);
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
                Collider::Capsule { radius, length } => (
                    2u32,
                    [radius as f32, length as f32, 0.0],
                    (0.5 * length + radius) as f32,
                ),
                Collider::Cup {
                    outer_radius,
                    height,
                    ..
                } => (
                    3u32,
                    [outer_radius as f32, height as f32, outer_radius as f32],
                    (outer_radius * outer_radius + height * height).sqrt() as f32,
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

pub(super) fn finalize_physics_graph(
    node_kind: Vec<PhysicsNodeKind>,
    free_mask: Vec<bool>,
    d_mass: Vec<[f32; 9]>,
    node_pos: Vec<[f32; 3]>,
    mut raw_edges: Vec<PhysicsEdge>,
) -> PhysicsGraph {
    let num_nodes = node_kind.len();
    raw_edges.sort_by_key(|e| (e.src, e.dst));
    let mut edges = Vec::with_capacity(raw_edges.len());
    let mut idx = 0usize;
    while idx < raw_edges.len() {
        let first = raw_edges[idx];
        let key = (first.src, first.dst);
        let mut k_sum = first.stiffness;
        let mut k_rot_sum = first.stiffness_rot;
        let mut rl_sum = first.stiffness * first.rest_len;
        let mut dir_sum = [
            first.stiffness * first.edge_dir[0],
            first.stiffness * first.edge_dir[1],
            first.stiffness * first.edge_dir[2],
        ];
        let mut strain_sum = first.stiffness * first.strain;
        let mut iso_sum = first.stiffness * first.iso_ratio;
        let mut kind = first.kind;
        let midpoint = first.midpoint;
        idx += 1;
        while idx < raw_edges.len() && (raw_edges[idx].src, raw_edges[idx].dst) == key {
            let e = raw_edges[idx];
            k_sum += e.stiffness;
            k_rot_sum += e.stiffness_rot;
            rl_sum += e.stiffness * e.rest_len;
            dir_sum[0] += e.stiffness * e.edge_dir[0];
            dir_sum[1] += e.stiffness * e.edge_dir[1];
            dir_sum[2] += e.stiffness * e.edge_dir[2];
            strain_sum += e.stiffness * e.strain;
            iso_sum += e.stiffness * e.iso_ratio;
            if e.kind.as_u8() > kind.as_u8() {
                kind = e.kind;
            }
            idx += 1;
        }
        let wn = k_sum.max(1e-12);
        let (edge_dir, _) = safe_unit3(dir_sum, first.edge_dir);
        let iso = (iso_sum / wn).clamp(0.0, 1.0);
        edges.push(PhysicsEdge {
            src: key.0,
            dst: key.1,
            stiffness: wn,
            stiffness_rot: k_rot_sum,
            rest_len: rl_sum / wn,
            edge_dir,
            strain: (strain_sum / wn).clamp(-5.0, 5.0),
            kind,
            iso_ratio: iso,
            aniso: [iso, 1.0, 1.0],
            midpoint,
        });
    }

    let mut d_stiff = vec![[0.0f32; 9]; num_nodes];
    for e in &edges {
        let k_par = e.stiffness;
        let k_perp = if e.kind == PhysicsCouplingKind::Coupling
            || e.kind == PhysicsCouplingKind::Timoshenko6Dof
        {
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

    PhysicsGraph {
        num_nodes,
        node_kind,
        free_mask,
        d_phys,
        d_phys6: None,
        d_mass: Some(d_mass),
        d_ext: None,
        stiff_ratio,
        edges,
        rigid_pairs: None,
        d_rigid6: None,
        node_pos: Some(node_pos),
        nullspace_zero_mean: None,
        dof_layout_6dof: false,
    }
}

pub(super) fn graph_to_csr_and_floor(
    graph: &PhysicsGraph,
) -> crate::accel::SimSolveResult<(
    gauge_geom::dec::CsrMatrix,
    crate::accel::DimensionlessOperatorSpec,
    Vec<f64>,
)> {
    let (n, d) = (graph.num_nodes, graph.num_nodes * 3);
    let mut free_mask = Vec::with_capacity(d);
    let mut node_pos = Vec::with_capacity(d);
    let mut mass_floor = Vec::with_capacity(d);
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(d * 3 + graph.edges.len() * 6);
    for i in 0..n {
        let is_free = graph.free_mask.get(i).copied().unwrap_or(true);
        let pos = graph
            .node_pos
            .as_ref()
            .and_then(|p| p.get(i).copied())
            .unwrap_or([i as f32, 0.0, 0.0]);
        let dm = graph
            .d_mass
            .as_ref()
            .and_then(|m| m.get(i).copied())
            .unwrap_or_else(|| graph.d_phys[i]);
        for a in 0..3 {
            free_mask.push(is_free);
            node_pos.push(pos);
            let m_ii = if is_free {
                f64::from(dm[a * 3 + a]).max(1e-6)
            } else {
                1.0
            };
            mass_floor.push(m_ii);
            triplets.push((3 * i + a, 3 * i + a, m_ii));
        }
    }
    let mut axiom = crate::accel::AxiomMask::ELASTICITY;
    for e in &graph.edges {
        if matches!(
            e.kind,
            crate::accel::PhysicsCouplingKind::ScalarFlux
                | crate::accel::PhysicsCouplingKind::FsiCouple
        ) {
            axiom = axiom | crate::accel::AxiomMask::POISSON;
        }
        let (u, v, k) = (e.src as usize, e.dst as usize, f64::from(e.stiffness));
        if u >= n || v >= n || u == v || !(k.is_finite() && k > 0.0) {
            continue;
        }
        for a in 0..3 {
            let (du, dv) = (3 * u + a, 3 * v + a);
            if free_mask[du] && free_mask[dv] {
                triplets.extend([(du, du, k), (dv, dv, k), (du, dv, -k), (dv, du, -k)]);
            }
        }
    }
    let k_mat = gauge_geom::dec::CsrMatrix::from_triplets(d, d, &triplets)
        .map_err(|e| crate::accel::SimSolveError::Backend(e.to_string()))?;
    let spec =
        crate::accel::DimensionlessOperatorSpec::from_csr(&k_mat, node_pos, free_mask, 0, axiom)?;
    Ok((k_mat, spec, mass_floor))
}
