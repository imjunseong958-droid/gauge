//! Layer-1 [`gauge_model::World`] → Layer-3 [`SimEnv`] execution-surface lowering, multi-domain
//! wire compatibility, and unified triangle-soup / sparse-volume extraction.
//!
//! Bridges the canonical Right-Handed Y-up SI meter [`gauge_model::World`] + [`PhysicsSystem`]
//! IR directly into [`EnvSpec`] and [`SimEnv`] across all declared [`PhysicsDomainSpec`] variants
//! with zero fake fallbacks and full multi-instance [`NamedDomain`] support.

use gauge_geom::geo::{AttrColumn, GeoTable};
use gauge_geom::lie::Se3;
use gauge_geom::skel::{JointSpec, JointType, LinkInertia, Skeleton};
use gauge_geom::sop::{seed_box, seed_sphere};
use gauge_interchange::urdf::read_urdf;
use gauge_media::error::{EngineError, Result};
use gauge_model::world::{
    ColliderDecl, ControlAnnotation, DiracCouplingKind, DiracPortDecl, EmitterKind,
    FluidAdvectionDecl, FluidTurbulenceDecl, MpmIntegratorDecl, MpmMaterialDecl,
    MultirateClockStrata, PhysicsDomainSpec, SensorKind, SpatialFrame, World,
};
use gauge_sim::articulation::{ArticulationConfig, ArticulationState};
use gauge_sim::coupling::{CoupledMultiphysicsWorld, NamedDomain};
use gauge_sim::mpm::MpmMaterial;
use gauge_sim::sensors::{ForceTorqueSpec, ImuSpec, LidarSpec, TactileArraySpec};
use serde::{Deserialize, Serialize};

use super::{
    add3, cross3, default_ambient, default_fps, default_gravity, default_ground_y,
    default_light_color, default_light_dir, default_max_steps, default_substeps, eval_geo_graph,
    mul3, normalize_or, sub3, sync_env_arena_snapshot, ActionMode, CoupledAcousticBodySpec,
    CoupledAcousticCavitySpec, CoupledChipSpec, CoupledCircuitSpec, CoupledClothSpec,
    CoupledFluidSpec, CoupledFractureSpec, CoupledMpmSpec, CoupledRodSpec, CoupledTetFemSpec,
    DiffusionMetadata, EnvAcousticEmitterSpec, EnvCameraSpec, EnvPropSpec, EnvSpec,
    LoopConstraintSpec, PropShapeSpec, SceneMeshSoup, SensorSuiteSpec, SimEnv,
};
use crate::geo_graph::GeoGraphSpec;
use crate::sensors_foley::{deserialize_annotations, AcousticMicSpec};
use crate::sim_graph::{
    deserialize_clock_strata, deserialize_dirac_ports, seed_capsule_mesh, seed_cup_mesh,
    substep_flicks, Continua, FluidAdvectionSpec, FluidEmitterSpec, FluidMultiphaseSpec,
    FluidTurbulenceSpec, MpmIntegratorSpec, MpmMaterialSpec,
};

pub(super) fn summarize_multiphysics(
    world: &CoupledMultiphysicsWorld,
    last_momentum_residual: f64,
    current_flicks: i64,
    tel: &crate::sim_graph::Wave2Telemetry,
) -> super::MultiphysicsSummary {
    crate::sensors_foley::summarize_multiphysics(
        world,
        last_momentum_residual,
        current_flicks,
        (
            tel.chip_peak_temp_k,
            tel.chip_joule_heat_w,
            tel.chip_maxwell_residual,
            tel.multirate_audit_count,
            tel.multirate_max_balance_residual,
            tel.multirate_all_passive,
            tel.etg_island_count,
        ),
    )
}

pub(super) fn init_multiphysics_world(env: &mut SimEnv) -> Result<()> {
    let continua = Continua {
        mpms: &env.spec.mpms,
        fluids: &env.spec.fluids,
        cloths: &env.spec.cloths,
        rods: &env.spec.rods,
        fractures: &env.spec.fractures,
        tet_fems: &env.spec.tet_fems,
        chip_fields: &env.spec.chip_fields,
        acoustic_cavities: &env.spec.acoustic_cavities,
        acoustic_bodies: &env.spec.acoustic_bodies,
        analog_circuits: &env.spec.analog_circuits,
        annotations: &env.spec.annotations,
    };
    if continua.is_empty() && env.spec.dirac_ports.is_empty() {
        env.multiphysics = None;
        env.fracture_shard_meshes.clear();
        env.prev_fracture_break_counts.clear();
        return Ok(());
    }
    let (static_colliders, static_collider_materials) = env.build_static_colliders_with_materials();
    let mut world = CoupledMultiphysicsWorld {
        gravity: env.spec.gravity,
        static_colliders,
        static_collider_materials,
        ..CoupledMultiphysicsWorld::default()
    };
    world
        .set_clock_strata(env.spec.clock_strata)
        .map_err(|e| EngineError::msg(format!("invalid env clock_strata: {e}")))?;
    world.articulations.push(NamedDomain::new(
        env.primary_articulation_id.clone(),
        env.articulation.clone(),
    ));
    world
        .articulations
        .extend(env.extra_articulations.iter().cloned());
    world.rigid_bodies = env.props.clone();
    world.rigid_body_ids = env.spec.props.iter().map(|p| p.name.clone()).collect();

    let fps = if env.spec.fps.is_finite() && env.spec.fps > 0.0 {
        env.spec.fps
    } else {
        24.0
    };
    let step_flicks = substep_flicks(fps, env.spec.substeps.max(1));
    let built = continua.put_into(&mut world, step_flicks, "env")?;
    for decl in &env.spec.dirac_ports {
        world
            .attach_dirac_port(decl)
            .map_err(|e| EngineError::msg(format!("attaching env Dirac port: {e}")))?;
    }
    world.articulations.clear();
    world.rigid_bodies.clear();
    env.fracture_shard_meshes = built.fracture_shard_meshes;
    env.prev_fracture_break_counts = vec![0; world.fractures.len()];
    env.multiphysics = Some(world);
    Ok(())
}

/// Declarative articulated robot specification participating in [`EnvSpec::articulations`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvArticulationSpec {
    pub skeleton: Option<Skeleton>,
    pub urdf_xml: Option<String>,
    pub mesh_graph: Option<GeoGraphSpec>,
    pub base_pose: Se3,
    pub initial_q: Vec<f64>,
    pub use_hydroelastic: bool,
    pub enable_self_collision: bool,
    pub hydroelastic_modulus: Option<f64>,
    pub loop_constraints: Vec<LoopConstraintSpec>,
}

/// Declarative static half-space plane collider `{ p : dot(p, normal) >= offset }` (ramps, walls,
/// angled planes) participating in [`EnvSpec::static_planes`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlaneColliderSpec {
    pub normal: [f64; 3],
    pub offset: f64,
    #[serde(default = "default_plane_friction")]
    pub friction: f64,
    #[serde(default = "default_plane_restitution")]
    pub restitution: f64,
}

fn default_plane_friction() -> f64 {
    0.5
}

fn default_plane_restitution() -> f64 {
    0.2
}

/// Build the canonical visual [`GeoTable`] for any [`PropShapeSpec`] (`Box`, `Sphere`, `Capsule`
/// along local `+Z`, or hollow `Cup` along local `+Y`).
pub fn prop_shape_mesh(shape: PropShapeSpec) -> Result<GeoTable> {
    match shape {
        PropShapeSpec::Box { half_extents } => {
            seed_box(half_extents.map(|h| (2.0 * h).max(1e-4)), [1, 1, 1])
        }
        PropShapeSpec::Sphere { radius } => seed_sphere(radius.max(1e-4), 2),
        PropShapeSpec::Capsule { radius, length } => seed_capsule_mesh(radius, length),
        PropShapeSpec::Cup {
            outer_radius,
            inner_radius,
            height,
            bottom_thickness,
        } => seed_cup_mesh(outer_radius, inner_radius, height, bottom_thickness),
    }
    .map_err(|e| EngineError::msg(format!("building prop shape mesh: {e}")))
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum RodWireEntry {
    Named(NamedDomain<CoupledRodSpec>),
    Bare(CoupledRodSpec),
}

fn default_foley_mat_wire() -> String {
    "concrete".to_owned()
}

/// Backwards-compatible serde wire representation of [`EnvSpec`] accepting both canonical
/// multi-domain `Vec<NamedDomain<T>>` lists and legacy single-field JSON keys (`urdf_xml`,
/// `skeleton`, `mpm`, `fluid`, `cloth`, bare `rods`).
#[derive(Clone, Debug, Deserialize)]
pub(super) struct EnvSpecWire {
    pub name: String,
    #[serde(default)]
    pub articulations: Vec<NamedDomain<EnvArticulationSpec>>,
    #[serde(default)]
    pub skeleton: Option<Skeleton>,
    #[serde(default)]
    pub urdf_xml: Option<String>,
    #[serde(default)]
    pub mesh_graph: Option<GeoGraphSpec>,
    #[serde(default)]
    pub base_pose: Se3,
    #[serde(default)]
    pub initial_q: Vec<f64>,
    #[serde(default)]
    pub props: Vec<EnvPropSpec>,
    #[serde(default)]
    pub static_planes: Vec<NamedDomain<PlaneColliderSpec>>,
    #[serde(default = "default_ground_y")]
    pub ground_y: f64,
    #[serde(default = "default_gravity")]
    pub gravity: [f64; 3],
    #[serde(default = "default_fps")]
    pub fps: f64,
    #[serde(default = "default_substeps")]
    pub substeps: usize,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default)]
    pub action_mode: ActionMode,
    #[serde(default)]
    pub cameras: Vec<EnvCameraSpec>,
    #[serde(default = "default_light_dir")]
    pub light_dir: [f64; 3],
    #[serde(default = "default_light_color")]
    pub light_color: [f64; 3],
    #[serde(default = "default_ambient")]
    pub ambient: [f64; 3],
    #[serde(default)]
    pub goal_pos: Option<[f64; 3]>,
    #[serde(default)]
    pub diffusion: DiffusionMetadata,
    #[serde(default)]
    pub sensors: SensorSuiteSpec,
    #[serde(default)]
    pub record_foley: bool,
    #[serde(default = "default_foley_mat_wire")]
    pub foley_material: String,
    #[serde(default)]
    pub mpms: Vec<NamedDomain<CoupledMpmSpec>>,
    #[serde(default)]
    pub fluids: Vec<NamedDomain<CoupledFluidSpec>>,
    #[serde(default)]
    pub cloths: Vec<NamedDomain<CoupledClothSpec>>,
    #[serde(default)]
    pub rods: Vec<RodWireEntry>,
    #[serde(default)]
    pub fractures: Vec<NamedDomain<CoupledFractureSpec>>,
    #[serde(default)]
    pub tet_fems: Vec<NamedDomain<CoupledTetFemSpec>>,
    #[serde(default)]
    pub chip_fields: Vec<NamedDomain<CoupledChipSpec>>,
    #[serde(default)]
    pub acoustic_cavities: Vec<NamedDomain<CoupledAcousticCavitySpec>>,
    #[serde(default)]
    pub acoustic_bodies: Vec<NamedDomain<CoupledAcousticBodySpec>>,
    #[serde(default)]
    pub analog_circuits: Vec<NamedDomain<CoupledCircuitSpec>>,
    #[serde(default, deserialize_with = "deserialize_annotations")]
    pub annotations: Vec<ControlAnnotation>,
    #[serde(default, deserialize_with = "deserialize_dirac_ports")]
    pub dirac_ports: Vec<DiracPortDecl>,
    #[serde(default, deserialize_with = "deserialize_clock_strata")]
    pub clock_strata: MultirateClockStrata,
    // Legacy single-domain JSON fallbacks merged into canonical `Vec<NamedDomain<T>>` lists.
    #[serde(default)]
    pub mpm: Option<CoupledMpmSpec>,
    #[serde(default)]
    pub fluid: Option<CoupledFluidSpec>,
    #[serde(default)]
    pub cloth: Option<CoupledClothSpec>,
    #[serde(default)]
    pub field_wrangle: Option<String>,
    #[serde(default)]
    pub field_params: [f32; 8],
    #[serde(default)]
    pub acoustic_emitters: Vec<EnvAcousticEmitterSpec>,
    #[serde(default)]
    pub use_hydroelastic: bool,
    #[serde(default)]
    pub loop_constraints: Vec<LoopConstraintSpec>,
    #[serde(default)]
    pub transport: serde_json::Value,
}

impl From<EnvSpecWire> for EnvSpec {
    fn from(mut w: EnvSpecWire) -> Self {
        if w.articulations.is_empty() && (w.urdf_xml.is_some() || w.skeleton.is_some()) {
            w.articulations.push(NamedDomain::new(
                "articulation_0",
                EnvArticulationSpec {
                    skeleton: w.skeleton,
                    urdf_xml: w.urdf_xml,
                    mesh_graph: w.mesh_graph,
                    base_pose: w.base_pose,
                    initial_q: w.initial_q,
                    use_hydroelastic: w.use_hydroelastic,
                    enable_self_collision: false,
                    hydroelastic_modulus: None,
                    loop_constraints: w.loop_constraints,
                },
            ));
        }
        if let Some(m) = w.mpm {
            w.mpms.push(NamedDomain::new("mpm_0", m));
        }
        if let Some(f) = w.fluid {
            w.fluids.push(NamedDomain::new("fluid_0", f));
        }
        if let Some(c) = w.cloth {
            w.cloths.push(NamedDomain::new("cloth_0", c));
        }
        let rods = w
            .rods
            .into_iter()
            .enumerate()
            .map(|(i, entry)| match entry {
                RodWireEntry::Named(n) => n,
                RodWireEntry::Bare(r) => NamedDomain::new(format!("rod_{i}"), r),
            })
            .collect();
        let transport = if w.transport.is_null() {
            Default::default()
        } else {
            serde_json::from_value(w.transport).unwrap_or_default()
        };
        EnvSpec {
            name: w.name,
            articulations: w.articulations,
            props: w.props,
            static_planes: w.static_planes,
            ground_y: w.ground_y,
            gravity: w.gravity,
            fps: w.fps,
            substeps: w.substeps,
            max_steps: w.max_steps,
            action_mode: w.action_mode,
            cameras: w.cameras,
            light_dir: w.light_dir,
            light_color: w.light_color,
            ambient: w.ambient,
            goal_pos: w.goal_pos,
            diffusion: w.diffusion,
            sensors: w.sensors,
            record_foley: w.record_foley,
            foley_material: w.foley_material,
            mpms: w.mpms,
            fluids: w.fluids,
            cloths: w.cloths,
            rods,
            fractures: w.fractures,
            tet_fems: w.tet_fems,
            chip_fields: w.chip_fields,
            acoustic_cavities: w.acoustic_cavities,
            acoustic_bodies: w.acoustic_bodies,
            analog_circuits: w.analog_circuits,
            annotations: w.annotations,
            dirac_ports: w.dirac_ports,
            clock_strata: w.clock_strata,
            field_wrangle: w.field_wrangle,
            field_params: w.field_params,
            acoustic_emitters: w.acoustic_emitters,
            transport,
        }
    }
}

pub(super) fn default_root_skeleton() -> Skeleton {
    Skeleton {
        name: "world_root".to_owned(),
        joints: vec![JointSpec {
            name: "root".to_owned(),
            parent: None,
            rest_local: Se3::IDENTITY,
            joint_type: JointType::Fixed,
            limits: None,
            inertia: LinkInertia::default(),
            collider: None,
            extra_colliders: Vec::new(),
        }],
    }
}

pub(super) fn load_articulation_template(
    spec: &EnvArticulationSpec,
) -> Result<(Skeleton, GeoTable)> {
    let (skel, mut geo) = if let Some(xml) = &spec.urdf_xml {
        let robot =
            read_urdf(xml).map_err(|e| EngineError::msg(format!("parsing env URDF: {e}")))?;
        (robot.skeleton, robot.visual_geo)
    } else if let Some(skel) = &spec.skeleton {
        skel.validate()
            .map_err(|e| EngineError::msg(format!("invalid env skeleton: {e}")))?;
        (skel.clone(), GeoTable::new())
    } else {
        (default_root_skeleton(), GeoTable::new())
    };
    if let Some(graph) = &spec.mesh_graph {
        geo = eval_geo_graph(graph)?.geo;
    }
    Ok((skel, geo))
}

pub(super) fn build_articulation_state(
    base_skeleton: &Skeleton,
    spec: &EnvArticulationSpec,
    gravity: [f64; 3],
    mass_scale: f64,
    friction_scale: f64,
    mut noise_fn: impl FnMut() -> f64,
) -> ArticulationState {
    let mut skel = base_skeleton.clone();
    for j in &mut skel.joints {
        j.inertia.mass *= mass_scale;
        for row in &mut j.inertia.inertia {
            for v in row {
                *v *= mass_scale;
            }
        }
        if let Some(col) = &mut j.collider {
            col.friction *= friction_scale;
        }
        if let Some(lim) = &mut j.limits {
            lim.friction *= friction_scale;
        }
    }
    let mut cfg = ArticulationConfig {
        gravity,
        use_hydroelastic: spec.use_hydroelastic,
        enable_self_collision: spec.enable_self_collision,
        ..ArticulationConfig::default()
    };
    if let Some(e) = spec.hydroelastic_modulus {
        cfg.hydroelastic_modulus = e.max(1.0);
    }
    let mut art = ArticulationState::new(skel, cfg);
    for &lc in &spec.loop_constraints {
        art.add_loop_constraint(lc.to_sim());
    }
    art.base_pose = spec.base_pose;
    for i in 0..art.q.len() {
        let base_q = spec.initial_q.get(i).copied().unwrap_or(0.0);
        art.q[i] = base_q + noise_fn();
    }
    art.skeleton.clamp_q(&mut art.q);
    art.refresh_kinematics();
    art
}

pub(super) fn append_articulation_mesh_soup(
    soup: &mut SceneMeshSoup,
    art: &ArticulationState,
    rest_geo: &GeoTable,
    prev_link_poses: &[Se3],
    entity_base: u32,
) -> Result<()> {
    if rest_geo.point_count() == 0 {
        return Ok(());
    }
    let cur_robot = art
        .skeleton
        .skin_geo_dqs(rest_geo, &art.q)
        .map_err(|e| EngineError::msg(format!("skinning env robot geo: {e}")))?;
    let rest_world = art.skeleton.rest_world_poses();
    let cur_world = art.link_poses();
    let joint_attr = match rest_geo.point_attrs.get("joint_index") {
        Some(AttrColumn::Int(v)) => Some(v),
        _ => None,
    };
    let color_attr = match rest_geo.point_attrs.get("Cd") {
        Some(AttrColumn::Vec3(v)) => Some(v),
        _ => None,
    };
    let base_pt = soup.positions.len() as u32;
    for (pt, &pos) in cur_robot.positions.iter().enumerate() {
        let p_cur = art.base_pose.apply_point(pos);
        soup.positions.push(p_cur);
        let ji = joint_attr
            .and_then(|c| c.get(pt).copied())
            .unwrap_or(0)
            .max(0) as usize;
        let p_prev = if ji < cur_world.len() && ji < prev_link_poses.len() && ji < rest_world.len()
        {
            let p_local = cur_world[ji].inverse().apply_point(p_cur);
            prev_link_poses[ji].apply_point(p_local)
        } else {
            p_cur
        };
        soup.prev_positions.push(p_prev);
        soup.rest_positions
            .push(rest_geo.positions.get(pt).copied().unwrap_or(p_cur));
    }
    for tri in cur_robot.triangulate_point_indices() {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let p0 = soup.positions[base_pt as usize + a];
        let p1 = soup.positions[base_pt as usize + b];
        let p2 = soup.positions[base_pt as usize + c];
        let n = normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 1.0, 0.0]);
        let ji = joint_attr
            .and_then(|col| col.get(a).copied())
            .unwrap_or(0)
            .max(0) as u32;
        let rgb = color_attr
            .and_then(|col| col.get(a).copied())
            .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
            .unwrap_or([0.52, 0.58, 0.66]);
        soup.push_tri_pbr(
            [base_pt + tri[0], base_pt + tri[1], base_pt + tri[2]],
            n,
            entity_base + ji,
            gauge_geom::acoustics::AcousticMaterial::METAL,
            (rgb, [0.32, 0.65, 0.0, 1.5], [0.0; 3]),
        );
    }
    Ok(())
}

/// Emit ALL multiphysics substrates (cloths, Cosserat rods, MPM particles, 3D Tet FEM surfaces,
/// and Voronoi RBD fracture shards) into the unified [`SceneMeshSoup`].
pub(super) fn append_multiphysics_soup(
    soup: &mut SceneMeshSoup,
    mp: &gauge_sim::coupling::CoupledMultiphysicsWorld,
    fracture_shard_meshes: &[Vec<GeoTable>],
    dt_frame: f64,
) {
    use gauge_geom::acoustics::AcousticMaterial;
    let push_tri = |soup: &mut SceneMeshSoup,
                    tri: [u32; 3],
                    eid: u32,
                    mat: AcousticMaterial,
                    pbr: ([f32; 3], [f32; 4], [f32; 3])| {
        let [p0, p1, p2] = tri.map(|i| soup.positions[i as usize]);
        let n = normalize_or(cross3(sub3(p1, p0), sub3(p2, p0)), [0.0, 1.0, 0.0]);
        soup.push_tri_pbr(tri, n, eid, mat, pbr);
    };

    // 3a. Coupled DEC cloths (`entity_id = 7000 + ci`).
    for (ci, cloth_named) in mp.cloths.iter().enumerate() {
        let (spec, state) = (&cloth_named.domain.spec, &cloth_named.domain.state);
        let (eid, base_pt, rest) = (
            7000 + ci as u32,
            soup.positions.len() as u32,
            spec.rest_positions(),
        );
        for (vi, (&p, &v)) in state.positions.iter().zip(&state.velocities).enumerate() {
            soup.positions.push(p);
            soup.prev_positions.push(sub3(p, mul3(v, dt_frame)));
            soup.rest_positions.push(rest.get(vi).copied().unwrap_or(p));
        }
        let pbr = ([0.82, 0.76, 0.68], [0.85, 0.0, 0.0, 1.5], [0.0; 3]);
        for &tri in spec.triangles() {
            push_tri(
                soup,
                tri.map(|i| base_pt + i),
                eid,
                AcousticMaterial::FABRIC,
                pbr,
            );
        }
    }

    // 3b. Cosserat rods (`entity_id = 7500 + ri`) tessellated into closed 4-sided tubes.
    for (ri, rod_named) in mp.rods.iter().enumerate() {
        let rod = &rod_named.domain;
        let (rad, eid) = (rod.config.radius.max(0.008), 7500 + ri as u32);
        let pbr = ([0.88f32, 0.62, 0.24], [0.55, 0.0, 0.0, 1.5], [0.0; 3]);
        for seg in 0..rod.positions.len().saturating_sub(1) {
            let (a, b) = (rod.positions[seg], rod.positions[seg + 1]);
            let va = rod.velocities.get(seg).copied().unwrap_or([0.0; 3]);
            let vb = rod.velocities.get(seg + 1).copied().unwrap_or([0.0; 3]);
            let (a_prev, b_prev) = (sub3(a, mul3(va, dt_frame)), sub3(b, mul3(vb, dt_frame)));
            let tangent = normalize_or(sub3(b, a), [0.0, 1.0, 0.0]);
            let ref_up = if tangent[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let u_ax = normalize_or(cross3(tangent, ref_up), [1.0, 0.0, 0.0]);
            let v_ax = cross3(tangent, u_ax);
            let ring = [
                mul3(u_ax, rad),
                mul3(v_ax, rad),
                mul3(u_ax, -rad),
                mul3(v_ax, -rad),
            ];
            let base = soup.positions.len() as u32;
            for (pt, prev, s) in [
                (a, a_prev, seg as f64 * rad * 2.0),
                (b, b_prev, (seg + 1) as f64 * rad * 2.0),
            ] {
                for (k, &off) in ring.iter().enumerate() {
                    let ang = (k as f64) * std::f64::consts::FRAC_PI_2;
                    soup.positions.push(add3(pt, off));
                    soup.prev_positions.push(add3(prev, off));
                    soup.rest_positions
                        .push([rad * ang.cos(), s, rad * ang.sin()]);
                }
            }
            for k in 0..4u32 {
                let kn = (k + 1) & 3;
                for tri in [
                    [base + k, base + kn, base + 4 + kn],
                    [base + k, base + 4 + kn, base + 4 + k],
                ] {
                    push_tri(soup, tri, eid, AcousticMaterial::FABRIC, pbr);
                }
            }
        }
    }

    // 3c. MPM continuum particles (`entity_id = 8000 + mi`).
    const OCT_VERTS: [[f64; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    const OCT_FACES: [[u32; 3]; 8] = [
        [2, 4, 0],
        [2, 1, 4],
        [2, 5, 1],
        [2, 0, 5],
        [3, 0, 4],
        [3, 4, 1],
        [3, 1, 5],
        [3, 5, 0],
    ];
    for (mi, mpm_named) in mp.mpms.iter().enumerate() {
        let mpm = &mpm_named.domain;
        let particles = mpm.particles();
        if particles.is_empty() {
            continue;
        }
        let (eid, stride, r) = (
            8000 + mi as u32,
            (particles.len() / 2048).max(1),
            (mpm.config().voxel_size * 0.45).max(0.015),
        );
        let (color, mat, pbr, sss) = match mpm.config().material {
            MpmMaterial::Liquid { .. } => (
                [0.22f32, 0.54, 0.86],
                AcousticMaterial::GLASS,
                [0.08, 0.0, 0.75, 1.333],
                [0.0; 3],
            ),
            MpmMaterial::Snow { .. } => (
                [0.92f32, 0.94, 0.97],
                AcousticMaterial::WOOD,
                [0.85, 0.0, 0.0, 1.5],
                [0.025, 0.028, 0.032],
            ),
            MpmMaterial::NeoHookean { .. } => (
                [0.82f32, 0.34, 0.48],
                AcousticMaterial::WOOD,
                [0.55, 0.0, 0.0, 1.5],
                [0.0; 3],
            ),
            MpmMaterial::Sand { .. } => (
                [0.84f32, 0.72, 0.46],
                AcousticMaterial::WOOD,
                [0.55, 0.0, 0.0, 1.5],
                [0.0; 3],
            ),
            MpmMaterial::Metal { .. } => (
                [0.74f32, 0.76, 0.80],
                AcousticMaterial::WOOD,
                [0.22, 0.9, 0.0, 1.5],
                [0.0; 3],
            ),
        };
        for p in particles.iter().step_by(stride) {
            let (p_prev, base) = (
                sub3(p.pos, mul3(p.vel, dt_frame)),
                soup.positions.len() as u32,
            );
            for v in OCT_VERTS {
                let off = mul3(v, r);
                soup.positions.push(add3(p.pos, off));
                soup.prev_positions.push(add3(p_prev, off));
                soup.rest_positions.push(off);
            }
            for face in OCT_FACES {
                push_tri(soup, face.map(|i| base + i), eid, mat, (color, pbr, sss));
            }
        }
    }

    // 3d. 3D Volumetric Tet FEM bodies (`entity_id = 6000 + ti`, boundary surface via `to_geo_table`).
    for (ti, tet_named) in mp.tet_bodies.iter().enumerate() {
        let (spec, state) = &tet_named.domain;
        let Ok(geo) = spec.to_geo_table(state) else {
            continue;
        };
        let (eid, base_pt, rest) = (
            6000 + ti as u32,
            soup.positions.len() as u32,
            spec.rest_positions(),
        );
        for (vi, &p) in geo.positions.iter().enumerate() {
            let v = state.velocities.get(vi).copied().unwrap_or([0.0; 3]);
            soup.positions.push(p);
            soup.prev_positions.push(sub3(p, mul3(v, dt_frame)));
            soup.rest_positions.push(rest.get(vi).copied().unwrap_or(p));
        }
        let pbr = ([0.36f32, 0.72, 0.56], [0.42, 0.0, 0.0, 1.5], [0.0; 3]);
        for tri in geo.triangulate_point_indices() {
            push_tri(
                soup,
                tri.map(|i| base_pt + i),
                eid,
                AcousticMaterial::WOOD,
                pbr,
            );
        }
    }

    // 3e. Voronoi RBD Fracture shards (`entity_id = 5000 + fi * 100 + pi`).
    for (fi, fw_named) in mp.fractures.iter().enumerate() {
        let Some(shard_meshes) = fracture_shard_meshes.get(fi) else {
            continue;
        };
        let pbr = ([0.68f32, 0.64, 0.58], [0.68, 0.0, 0.0, 1.5], [0.0; 3]);
        for (pi, (piece, mesh)) in fw_named.domain.pieces.iter().zip(shard_meshes).enumerate() {
            if mesh.positions.is_empty() {
                continue;
            }
            let (eid, base_pt) = (
                5000 + (fi as u32) * 100 + pi as u32,
                soup.positions.len() as u32,
            );
            let prev_pose = Se3::new(
                piece.pose.rot,
                sub3(piece.pose.trans, mul3(piece.vel, dt_frame)),
            );
            for &p_local in &mesh.positions {
                soup.positions.push(piece.pose.apply_point(p_local));
                soup.prev_positions.push(prev_pose.apply_point(p_local));
                soup.rest_positions.push(p_local);
            }
            for tri in mesh.triangulate_point_indices() {
                push_tri(
                    soup,
                    tri.map(|i| base_pt + i),
                    eid,
                    AcousticMaterial::CONCRETE,
                    pbr,
                );
            }
        }
    }
}

fn lower_mpm_material(mat: MpmMaterialDecl) -> MpmMaterialSpec {
    use MpmMaterialDecl as D;
    use MpmMaterialSpec as S;
    match mat {
        D::Liquid {
            bulk_modulus,
            gamma,
            viscosity,
        } => S::Liquid {
            bulk_modulus,
            gamma,
            viscosity,
        },
        D::NeoHookean {
            youngs_modulus,
            poisson_ratio,
        } => S::NeoHookean {
            youngs_modulus,
            poisson_ratio,
        },
        D::Snow {
            youngs_modulus,
            poisson_ratio,
            critical_compression,
            critical_stretch,
            hardening,
        } => S::Snow {
            youngs_modulus,
            poisson_ratio,
            critical_compression,
            critical_stretch,
            hardening,
        },
        D::Sand {
            youngs_modulus,
            poisson_ratio,
            friction_angle_deg,
            cohesion,
        } => S::Sand {
            youngs_modulus,
            poisson_ratio,
            friction_angle_deg,
            cohesion,
        },
        D::Metal {
            youngs_modulus,
            poisson_ratio,
            yield_stress,
            hardening: hardening_modulus,
        } => S::Metal {
            youngs_modulus,
            poisson_ratio,
            yield_stress,
            hardening_modulus,
        },
    }
}

fn lower_fluid_advection(adv: FluidAdvectionDecl) -> FluidAdvectionSpec {
    match adv {
        FluidAdvectionDecl::MacCormack => FluidAdvectionSpec::MacCormack,
        FluidAdvectionDecl::CovectorFlowMap { reinit_interval } => {
            FluidAdvectionSpec::CovectorFlowMap { reinit_interval }
        }
    }
}

fn lower_fluid_turbulence(turb: FluidTurbulenceDecl) -> FluidTurbulenceSpec {
    use FluidTurbulenceDecl as D;
    use FluidTurbulenceSpec as S;
    match turb {
        D::LegacyVorticity => S::LegacyVorticity,
        D::None => S::None,
        D::WavePacketSgs {
            strength: s,
            viscosity: v,
            energy_budget_eta: e,
        } => S::WavePacketSgs {
            strength: s as f32,
            viscosity: v as f32,
            energy_budget_eta: e as f32,
        },
        D::SymplecticReservoirSgs {
            gamma_helical,
            gamma_curl,
            eddy_viscosity,
            t_sgs_scale,
            vorticity_mode,
            seed,
        } => S::SymplecticReservoirSgs {
            gamma_helical,
            gamma_curl,
            eddy_viscosity,
            t_sgs_scale,
            vorticity_mode,
            seed,
        },
    }
}

fn lower_mpm_integrator(int: MpmIntegratorDecl) -> MpmIntegratorSpec {
    match int {
        MpmIntegratorDecl::ExplicitApic => MpmIntegratorSpec::ExplicitApic,
        MpmIntegratorDecl::ImplicitCg { max_cg_iters, tol } => {
            MpmIntegratorSpec::ImplicitCg { max_cg_iters, tol }
        }
    }
}

fn emitter_inside_fluid(em: &FluidEmitterSpec, fs: &CoupledFluidSpec) -> bool {
    let margin = em.radius.max(fs.voxel_size);
    for k in 0..3 {
        let lo = fs.origin[k] - margin;
        let hi = fs.origin[k] + fs.dims[k] as f32 * fs.voxel_size + margin;
        if em.center[k] < lo || em.center[k] > hi {
            return false;
        }
    }
    true
}

impl EnvSpec {
    /// Lower a Layer-1 [`gauge_model::World`] (and its optional [`PhysicsSystem`] +
    /// [`MultirateClockStrata`]) into a Y-up SI meter [`EnvSpec`] ready for [`SimEnv`].
    ///
    /// Every [`PhysicsDomainSpec`] variant lowers into its real physical solver with zero fake
    /// fallbacks and full multi-instance [`NamedDomain`] support.
    pub fn from_world(
        name: impl Into<String>,
        world: &World,
        metres_per_frame_height: f64,
    ) -> Self {
        let is_metric = world.frame == SpatialFrame::MetricYUp;
        let lift_pt = |p: [f64; 3]| {
            if is_metric {
                p
            } else {
                gauge_geom::place::legacy_world_to_metric(p, metres_per_frame_height)
            }
        };
        let lift_se3 = |t: Se3| {
            if is_metric {
                t
            } else {
                gauge_geom::space::legacy_world_to_metric_se3(t, metres_per_frame_height)
            }
        };

        let fps = world
            .fps
            .or_else(|| {
                world
                    .clock_strata
                    .as_deref()
                    .map(|s| f64::from(s.optical_hz))
            })
            .unwrap_or(24.0);
        let substeps = world
            .clock_strata
            .as_deref()
            .map(|s| ((s.macro_hz as f64) / fps.max(1.0)).round().max(1.0) as usize)
            .unwrap_or(6);
        let max_steps = world
            .seconds
            .map(|s| (s * fps).round().max(1.0) as usize)
            .unwrap_or(120);
        let mut spec = EnvSpec {
            name: name.into(),
            ground_y: 0.0,
            gravity: [0.0, -9.81, 0.0],
            fps,
            substeps,
            max_steps,
            light_dir: [0.45, 0.82, 0.35],
            light_color: [1.0, 0.98, 0.94],
            ambient: [0.14, 0.16, 0.20],
            foley_material: "concrete".to_owned(),
            clock_strata: world.clock_strata.as_deref().copied().unwrap_or_default(),
            ..EnvSpec::default()
        };
        let make_prop = |name: String,
                         entity_id: u32,
                         shape: PropShapeSpec,
                         mass: f64,
                         pose: Se3,
                         vel: ([f64; 3], [f64; 3]),
                         color: [f64; 3],
                         mat: (f64, f64, String)| EnvPropSpec {
            name,
            entity_id,
            shape,
            mass,
            initial_pos: pose.trans,
            initial_rot: pose.rot,
            initial_linear_vel: vel.0,
            initial_angular_vel: vel.1,
            color,
            friction: mat.0,
            restitution: mat.1,
            acoustic_material: mat.2,
            roughness: 0.45,
            metallic: 0.0,
            transmission: 0.0,
            ior: 1.5,
            sss_mfp: [0.0; 3],
        };

        if let Some(phys) = &world.physics {
            spec.gravity = phys.gravity;
            let mut has_ground = phys.ground_y.is_some();
            if let Some(gy) = phys.ground_y {
                spec.ground_y = gy;
            }
            if world.clock_strata.is_none()
                || phys.substeps != gauge_model::world::PhysicsSystem::default().substeps
            {
                spec.substeps = phys.substeps.max(1) as usize;
            }
            spec.dirac_ports = phys.ports.clone();
            spec.annotations = phys.annotations.clone();
            if !is_metric {
                for ann in &mut spec.annotations {
                    if let gauge_model::world::AnnotationValue::Se3Spline(pts) = &mut ann.value {
                        pts.iter_mut().for_each(|(_, p)| *p = lift_se3(*p));
                    }
                }
            }

            let mut set_primary_light = false;
            use gauge_model::world::LightKind as LK;
            for light in &phys.lights {
                if matches!(light.kind, LK::EnvironmentIbl | LK::Ambient) {
                    spec.ambient = light.color_rgb.map(|c| (c * light.intensity).max(0.0));
                } else if !set_primary_light {
                    set_primary_light = true;
                    let mut pos = lift_pt(light.pose.trans);
                    if !is_metric && light.kind == LK::Directional {
                        pos = pos.map(|v| -v);
                    }
                    let fwd = lift_se3(light.pose).rot.rotate_vec([0.0, 0.0, 1.0]);
                    spec.light_dir =
                        super::normalize_or(pos, super::normalize_or(fwd, spec.light_dir));
                    spec.light_color = light.color_rgb.map(|c| (c * light.intensity).max(0.0));
                }
            }
            for ms in &phys.media_sources {
                if !ms.enabled {
                    continue;
                }
                if ms.kind == gauge_model::world::MediaSourceKind::AcousticTransducer {
                    spec.record_foley = true;
                    spec.acoustic_emitters.push(EnvAcousticEmitterSpec {
                        id: ms.id.clone(),
                        position: lift_pt(ms.pose.trans),
                        velocity: [0.0; 3],
                        gain: 10.0_f64.powf(ms.gain_db / 20.0).max(0.0),
                        directivity: 0.0,
                        freq_hz: None,
                    });
                }
            }

            let mut fluid_emitters = Vec::new();
            for emitter in &phys.emitters {
                let pos = lift_pt(emitter.position);
                match emitter.kind {
                    EmitterKind::AcousticSource => {
                        spec.record_foley = true;
                        spec.acoustic_emitters.push(EnvAcousticEmitterSpec {
                            id: emitter.id.clone(),
                            position: pos,
                            velocity: emitter.velocity,
                            gain: emitter.intensity,
                            directivity: 0.0,
                            freq_hz: emitter.freq_hz,
                        });
                    }
                    EmitterKind::FluidSmoke => fluid_emitters.push(FluidEmitterSpec {
                        center: pos.map(|v| v as f32),
                        radius: emitter.radius.unwrap_or(0.12) as f32,
                        density_rate: emitter.intensity.max(0.0) as f32,
                        temperature: 650.0,
                        fuel_rate: 0.0,
                        velocity: emitter.velocity.map(|v| v as f32),
                    }),
                }
            }
            if phys
                .ports
                .iter()
                .any(|p| p.kind == DiracCouplingKind::VibroAcoustic)
            {
                spec.record_foley = true;
            }

            for (idx, domain) in phys.domains.iter().enumerate() {
                match domain {
                    PhysicsDomainSpec::RigidBody {
                        id,
                        pose,
                        linear_vel,
                        angular_vel,
                        mass,
                        restitution,
                        friction,
                        collider,
                        color,
                        is_static,
                    } => {
                        if let ColliderDecl::Plane { normal, offset } = *collider {
                            let n_len =
                                (normal[0].powi(2) + normal[1].powi(2) + normal[2].powi(2)).sqrt();
                            let (n, eff_offset) = if n_len > 1e-12 && n_len.is_finite() {
                                (normal.map(|c| c / n_len), offset / n_len)
                            } else {
                                ([0.0, 1.0, 0.0], offset)
                            };
                            let horiz = n[1] > 0.999 && n[0].abs() < 1e-4 && n[2].abs() < 1e-4;
                            let def_mat = (*friction - 0.5).abs() < 1e-6 && *restitution <= 1e-6;
                            if *is_static && horiz && !has_ground && def_mat {
                                (spec.ground_y, has_ground) = (eff_offset / n[1], true);
                            } else {
                                if *is_static && horiz && !has_ground {
                                    (spec.ground_y, has_ground) = (f64::NEG_INFINITY, true);
                                }
                                spec.static_planes.push(NamedDomain::new(
                                    id.clone(),
                                    PlaneColliderSpec {
                                        normal: n,
                                        offset: eff_offset,
                                        friction: *friction,
                                        restitution: *restitution,
                                    },
                                ));
                            }
                            continue;
                        }
                        let shape = match *collider {
                            ColliderDecl::Box { half_extents } => {
                                PropShapeSpec::Box { half_extents }
                            }
                            ColliderDecl::Sphere { radius } => PropShapeSpec::Sphere { radius },
                            ColliderDecl::Capsule { radius, length } => {
                                PropShapeSpec::Capsule { radius, length }
                            }
                            ColliderDecl::Cup {
                                outer_radius,
                                inner_radius,
                                height,
                                bottom_thickness,
                            } => PropShapeSpec::Cup {
                                outer_radius,
                                inner_radius,
                                height,
                                bottom_thickness,
                            },
                            ColliderDecl::Plane { .. } => unreachable!(),
                        };
                        let m = if *is_static { 0.0 } else { (*mass).max(1e-3) };
                        spec.props.push(make_prop(
                            id.clone(),
                            1000 + idx as u32,
                            shape,
                            m,
                            lift_se3(*pose),
                            (*linear_vel, *angular_vel),
                            color.map(f64::from),
                            (*friction, *restitution, "concrete".to_owned()),
                        ));
                    }
                    PhysicsDomainSpec::Articulation {
                        id,
                        urdf_xml: xml,
                        base_pose: bp,
                        initial_q: q0,
                        use_hydroelastic,
                        enable_self_collision,
                        hydroelastic_modulus,
                    } => spec.articulations.push(NamedDomain::new(
                        id.clone(),
                        EnvArticulationSpec {
                            urdf_xml: xml.clone(),
                            base_pose: lift_se3(*bp),
                            initial_q: q0.clone(),
                            use_hydroelastic: *use_hydroelastic,
                            enable_self_collision: *enable_self_collision,
                            hydroelastic_modulus: *hydroelastic_modulus,
                            ..EnvArticulationSpec::default()
                        },
                    )),
                    PhysicsDomainSpec::Mpm {
                        id,
                        graph,
                        material,
                        dims,
                        voxel_size,
                        origin,
                        density,
                        field_wrangle: fw,
                        particle_spacing,
                        initial_velocity,
                        integrator,
                        flip_ratio,
                        boundary_friction,
                        cfl,
                    } => spec.mpms.push(NamedDomain::new(
                        id.clone(),
                        CoupledMpmSpec {
                            graph: graph.clone(),
                            material: lower_mpm_material(*material),
                            dims: *dims,
                            voxel_size: *voxel_size,
                            origin: lift_pt(*origin),
                            particle_spacing: particle_spacing
                                .unwrap_or_else(|| (voxel_size * 0.65).max(1e-3)),
                            density: *density,
                            initial_velocity: *initial_velocity,
                            integrator: lower_mpm_integrator(*integrator),
                            flip_ratio: *flip_ratio,
                            boundary_friction: *boundary_friction,
                            cfl: *cfl,
                            field_wrangle: fw.clone(),
                        },
                    )),
                    PhysicsDomainSpec::Fluid {
                        id,
                        dims,
                        voxel_size,
                        origin,
                        buoyancy_beta,
                        vorticity_confinement,
                        field_wrangle: fw,
                        advection,
                        turbulence,
                        open_top,
                        use_mgpcg,
                        density_dissipation,
                        temperature_cooling,
                        multiphase,
                    } => spec.fluids.push(NamedDomain::new(
                        id.clone(),
                        CoupledFluidSpec {
                            dims: *dims,
                            voxel_size: *voxel_size as f32,
                            origin: lift_pt(*origin).map(|v| v as f32),
                            buoyancy_beta: *buoyancy_beta as f32,
                            vorticity_confinement: *vorticity_confinement as f32,
                            emitters: Vec::new(),
                            advection: lower_fluid_advection(*advection),
                            turbulence: lower_fluid_turbulence(*turbulence),
                            open_top: *open_top,
                            use_mgpcg: *use_mgpcg,
                            density_dissipation: density_dissipation.map(|d| d as f32),
                            temperature_cooling: temperature_cooling.map(|c| c as f32),
                            multiphase: multiphase.map(|mp| FluidMultiphaseSpec {
                                rho_heavy: mp.rho_heavy as f32,
                                rho_light: mp.rho_light as f32,
                                surface_tension_sigma: mp.surface_tension_sigma as f32,
                                interface_y: lift_pt([0.0, mp.interface_y, 0.0])[1] as f32,
                            }),
                            field_wrangle: fw.clone(),
                        },
                    )),
                    PhysicsDomainSpec::Cloth {
                        id,
                        graph,
                        stretch_stiffness,
                        bending_stiffness,
                        damping,
                        use_ipc,
                        pinned_vertices,
                        area_density,
                        contact_margin,
                        self_collision,
                    } => spec.cloths.push(NamedDomain::new(
                        id.clone(),
                        CoupledClothSpec {
                            graph: graph.clone(),
                            stretch_stiffness: *stretch_stiffness,
                            bending_stiffness: *bending_stiffness,
                            area_density: area_density.unwrap_or(1.0),
                            linear_damping: *damping,
                            pinned_vertices: pinned_vertices.clone(),
                            contact_margin: contact_margin.unwrap_or(0.015),
                            use_ipc: *use_ipc,
                            self_collision: *self_collision,
                        },
                    )),
                    PhysicsDomainSpec::CosseratRod {
                        id,
                        points,
                        radius,
                        density,
                        stretch_compliance,
                        bend_compliance,
                        twist_compliance,
                        pinned_nodes,
                    } => {
                        let lifted_pts: Vec<[f64; 3]> =
                            points.iter().map(|&p| lift_pt(p)).collect();
                        let start = lifted_pts.first().copied().unwrap_or([0.0, 1.0, 0.0]);
                        let end = lifted_pts.last().copied().unwrap_or([0.5, 1.0, 0.0]);
                        let segments = lifted_pts.len().saturating_sub(1).max(4);
                        spec.rods.push(NamedDomain::new(
                            id.clone(),
                            CoupledRodSpec {
                                points: lifted_pts,
                                start,
                                end,
                                segments,
                                radius: *radius,
                                density: *density,
                                stretch_compliance: *stretch_compliance,
                                bend_compliance: *bend_compliance,
                                twist_compliance: *twist_compliance,
                                linear_damping: 0.05,
                                angular_damping: 0.05,
                                friction: 0.4,
                                enable_self_collision: false,
                                pinned_nodes: pinned_nodes.clone(),
                                pinned_orientations: Vec::new(),
                            },
                        ));
                    }
                    PhysicsDomainSpec::Fracture {
                        id,
                        graph,
                        density,
                        glue_strength,
                        restitution,
                        friction,
                    } => spec.fractures.push(NamedDomain::new(
                        id.clone(),
                        CoupledFractureSpec {
                            graph: graph.clone(),
                            density: *density,
                            glue_strength: *glue_strength,
                            restitution: *restitution,
                            friction: *friction,
                            pinned_pieces: Vec::new(),
                            enable_static_equilibrium: true,
                        },
                    )),
                    PhysicsDomainSpec::TetFem {
                        id,
                        graph,
                        youngs_modulus,
                        poisson_ratio,
                        density,
                        damping,
                        pinned_vertices,
                    } => spec.tet_fems.push(NamedDomain::new(
                        id.clone(),
                        CoupledTetFemSpec {
                            graph: graph.clone(),
                            youngs_modulus: *youngs_modulus,
                            poisson_ratio: *poisson_ratio,
                            density: *density,
                            linear_damping: damping.unwrap_or(0.02),
                            pinned_vertices: pinned_vertices.clone(),
                        },
                    )),
                    PhysicsDomainSpec::AcousticCavity {
                        id,
                        dims,
                        voxel_size,
                        origin,
                        speed_of_sound,
                        air_density,
                        absorption,
                        material,
                    } => {
                        spec.record_foley = true;
                        spec.acoustic_cavities.push(NamedDomain::new(
                            id.clone(),
                            CoupledAcousticCavitySpec {
                                dims: *dims,
                                voxel_size: *voxel_size,
                                origin: lift_pt(*origin),
                                speed_of_sound: *speed_of_sound,
                                air_density: *air_density,
                                absorption: *absorption,
                                material: material.clone(),
                            },
                        ));
                    }
                    PhysicsDomainSpec::ChipCochainField {
                        id,
                        axiom_mask,
                        dims,
                        voxel_size,
                        origin,
                    } => {
                        let mask = if *axiom_mask == 0 {
                            gauge_sim::AxiomMask::CHIP_PDE.0
                        } else {
                            *axiom_mask
                        };
                        let drv = f64::from(!phys.annotations.iter().any(|a| a.domain == *id));
                        spec.chip_fields.push(NamedDomain::new(
                            id.clone(),
                            CoupledChipSpec {
                                dims: *dims,
                                voxel_size: *voxel_size,
                                origin: lift_pt(*origin),
                                axiom_mask: *axiom_mask,
                                drive_current_a: f64::from(
                                    (mask & gauge_sim::AxiomMask::POISSON.0) != 0,
                                ) * drv,
                                drive_edge_current_a: f64::from(
                                    (mask & gauge_sim::AxiomMask::MAXWELL.0) != 0,
                                ) * 5.0
                                    * drv,
                            },
                        ));
                    }
                    PhysicsDomainSpec::AcousticBody {
                        id,
                        pose,
                        graph_json,
                        material,
                    } => {
                        spec.record_foley = true;
                        spec.acoustic_bodies.push(NamedDomain::new(
                            id.clone(),
                            CoupledAcousticBodySpec {
                                pose: lift_se3(*pose),
                                graph_json: graph_json.clone(),
                                material: material.clone(),
                            },
                        ));
                    }
                    PhysicsDomainSpec::AnalogCircuit {
                        id,
                        pose,
                        graph_json,
                    } => {
                        spec.record_foley = true;
                        spec.analog_circuits.push(NamedDomain::new(
                            id.clone(),
                            CoupledCircuitSpec {
                                pose: lift_se3(*pose),
                                graph_json: graph_json.clone(),
                            },
                        ));
                    }
                    PhysicsDomainSpec::VisualMesh {
                        id,
                        geo_graph,
                        pose,
                        scale,
                        is_environment_shell,
                        material_override,
                        props,
                        ..
                    } => {
                        if !*is_environment_shell
                            && props.as_deref().and_then(|p| p.enabled) != Some(false)
                            && !phys.domains.iter().any(|d| {
                                matches!(d, PhysicsDomainSpec::RigidBody { id: r, .. } if r == id)
                            })
                            && let Some(g) = geo_graph
                            && let Some(half) = crate::geo_graph::geo_graph_half_extents(g, *scale)
                        {
                            let mat = material_override.as_deref().unwrap_or("concrete").to_owned();
                            spec.props.push(make_prop(
                                id.clone(),
                                1000 + idx as u32,
                                PropShapeSpec::Box { half_extents: half },
                                0.0,
                                lift_se3(*pose),
                                ([0.0; 3], [0.0; 3]),
                                [0.75, 0.75, 0.78],
                                (0.5, 0.2, mat),
                            ));
                        }
                    }
                    PhysicsDomainSpec::VisualText { .. } => {}
                }
            }
            if !has_ground {
                spec.ground_y = f64::NEG_INFINITY;
            }
            for em in &fluid_emitters {
                let mut any = false;
                for f in &mut spec.fluids {
                    if emitter_inside_fluid(em, &f.domain) {
                        f.domain.emitters.push(em.clone());
                        any = true;
                    }
                }
                if !any {
                    spec.fluids
                        .iter_mut()
                        .for_each(|f| f.domain.emitters.push(em.clone()));
                }
            }

            let mut art_joints: Vec<(usize, usize, String)> = Vec::new();
            let mut art_link_counts: Vec<usize> = Vec::with_capacity(spec.articulations.len());
            for (ai, art) in spec.articulations.iter().enumerate() {
                let joints: Vec<String> = if let Some(xml) = art.domain.urdf_xml.as_deref()
                    && let Ok(robot) = read_urdf(xml)
                {
                    robot.skeleton.joints.into_iter().map(|j| j.name).collect()
                } else if let Some(skel) = &art.domain.skeleton {
                    skel.joints.iter().map(|j| j.name.clone()).collect()
                } else {
                    Vec::new()
                };
                art_link_counts.push(joints.len());
                art_joints.extend(joints.into_iter().enumerate().map(|(li, jn)| (ai, li, jn)));
            }
            let resolve_mount = |mount: Option<&str>| -> Option<(usize, usize)> {
                let name = mount?;
                if let Some((a_name, j_name)) =
                    name.split_once('/').or_else(|| name.split_once(':'))
                    && let Some(ai) = spec.articulations.iter().position(|a| a.id == a_name)
                {
                    if let Some((_, li, _)) = art_joints
                        .iter()
                        .find(|(a, _, jn)| *a == ai && jn == j_name)
                    {
                        return Some((ai, *li));
                    }
                    if let Ok(li) = j_name.parse::<usize>()
                        && li < art_link_counts[ai]
                    {
                        return Some((ai, li));
                    }
                }
                if let Some((ai, li, _)) = art_joints.iter().find(|(_, _, jn)| jn == name) {
                    return Some((*ai, *li));
                }
                if let Some(ai) = spec.articulations.iter().position(|a| a.id == name) {
                    return Some((
                        ai,
                        art_link_counts
                            .get(ai)
                            .copied()
                            .unwrap_or(0)
                            .saturating_sub(1),
                    ));
                }
                name.parse::<usize>()
                    .ok()
                    .filter(|&li| li < art_link_counts.first().copied().unwrap_or(0))
                    .map(|li| (0, li))
            };

            for sensor in &phys.sensors {
                let pose = lift_se3(sensor.pose);
                let (mount_art, mount_link) = resolve_mount(sensor.mount_domain.as_deref())
                    .map_or((0, None), |(ai, li)| (ai, Some(li)));
                match sensor.kind {
                    SensorKind::Camera => spec.cameras.push(EnvCameraSpec {
                        name: sensor.id.clone(),
                        width: sensor.width.unwrap_or(64),
                        height: sensor.height.unwrap_or(64),
                        fov_y_deg: sensor.fov_y_deg.unwrap_or(50.0),
                        eye: pose.trans,
                        target: add3(pose.trans, pose.rot.rotate_vec([0.0, 0.0, -1.0])),
                        mount_articulation: mount_art,
                        mount_link,
                        mount_offset: mount_link.map_or(Se3::IDENTITY, |_| pose),
                        pose: mount_link
                            .is_none()
                            .then(|| super::gl_pose_to_opencv_cam(pose)),
                    }),
                    SensorKind::Lidar => spec.sensors.lidars.push(LidarSpec {
                        name: sensor.id.clone(),
                        articulation_index: mount_art,
                        mount_link,
                        pose,
                        h_beams: sensor.width.unwrap_or(64).max(1) as usize,
                        v_beams: sensor.height.unwrap_or(16).max(1) as usize,
                        h_fov_deg: sensor.fov_y_deg.unwrap_or(120.0),
                        v_fov_deg: [-15.0, 15.0],
                        min_range: 0.05,
                        max_range: 20.0,
                        range_noise_std: 0.0,
                    }),
                    SensorKind::ForceTorque => spec.sensors.force_torque.push(ForceTorqueSpec {
                        name: sensor.id.clone(),
                        articulation_index: mount_art,
                        link_index: mount_link.unwrap_or(0),
                        local_pose: pose,
                        force_noise_std: 0.0,
                        torque_noise_std: 0.0,
                    }),
                    SensorKind::Tactile => spec.sensors.tactile.push(TactileArraySpec {
                        name: sensor.id.clone(),
                        articulation_index: mount_art,
                        link_index: mount_link.unwrap_or(0),
                        local_pose: pose,
                        rows: sensor.height.unwrap_or(4).max(1) as usize,
                        cols: sensor.width.unwrap_or(4).max(1) as usize,
                        size: [0.04, 0.04],
                        kernel_sigma: 0.02,
                    }),
                    SensorKind::Imu => spec.sensors.imus.push(ImuSpec {
                        name: sensor.id.clone(),
                        articulation_index: mount_art,
                        link_index: mount_link.unwrap_or(0),
                        local_pose: pose,
                        accel_noise_std: 0.0,
                        gyro_noise_std: 0.0,
                        accel_bias_walk: 0.0,
                        gyro_bias_walk: 0.0,
                    }),
                    SensorKind::AcousticMic => {
                        spec.record_foley = true;
                        spec.sensors.acoustic_mics.push(AcousticMicSpec {
                            name: sensor.id.clone(),
                            articulation_index: mount_art,
                            mount_link,
                            pose,
                        });
                    }
                }
            }
        }

        if spec.cameras.is_empty() {
            spec.cameras.push(EnvCameraSpec {
                name: "main".to_owned(),
                width: 64,
                height: 64,
                fov_y_deg: 50.0,
                eye: [0.0, 1.2, 2.5],
                target: [0.0, 0.5, 0.0],
                mount_articulation: 0,
                mount_link: None,
                mount_offset: Se3::IDENTITY,
                pose: None,
            });
        }
        if spec.articulations.is_empty() {
            spec.articulations.push(NamedDomain::new(
                "world_root",
                EnvArticulationSpec {
                    skeleton: Some(default_root_skeleton()),
                    ..EnvArticulationSpec::default()
                },
            ));
        }
        spec
    }

    /// Deterministic 64-bit FNV-1a content digest of this [`EnvSpec`] for timeline cache keying.
    pub fn content_digest(&self) -> u64 {
        serde_json::to_vec(self)
            .unwrap_or_default()
            .into_iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            })
    }
}

impl SimEnv {
    /// Construct a closed-loop [`SimEnv`] directly from a Layer-1 [`gauge_model::World`] IR,
    /// unifying the Physical AI and Cinema/NLE execution surfaces on one Y-up SI meter world.
    pub fn from_world(
        name: impl Into<String>,
        world: &World,
        metres_per_frame_height: f64,
        seed: u64,
    ) -> Result<Self> {
        let spec = EnvSpec::from_world(name, world, metres_per_frame_height);
        let mut env = Self::new(spec)?;
        let _ = env.reset(seed, None)?;
        Ok(env)
    }

    /// Extract active sparse volumetric fields from ALL coupled fluid `(density, temperature)`
    /// domains and ALL MPM continuum `density` domains for unified volumetric raymarching.
    pub fn extract_volume_fields(
        &self,
    ) -> (
        Vec<(gauge_geom::vdb::SparseVolume, gauge_geom::vdb::SparseVolume)>,
        Vec<gauge_geom::vdb::SparseVolume>,
    ) {
        let Some(mp) = self.multiphysics.as_ref() else {
            return (Vec::new(), Vec::new());
        };
        let fluids = mp
            .fluids
            .iter()
            .filter_map(|f| {
                let (rho, temp) = f.domain.grid.extract_sparse_volumes(1e-3);
                (rho.active_block_count() > 0 || temp.active_block_count() > 0)
                    .then_some((rho, temp))
            })
            .collect();
        let mpms = mp
            .mpms
            .iter()
            .filter_map(|m| {
                let rho = m.domain.extract_density_volume();
                (rho.active_block_count() > 0).then_some(rho)
            })
            .collect();
        (fluids, mpms)
    }

    /// Snapshot this environment into a unified 6-buffer [`gauge_sim::WorldArena`].
    pub fn arena_snapshot(&self) -> gauge_sim::WorldArena {
        sync_env_arena_snapshot(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::EnvAction;
    use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
    use gauge_geom::lie::Quat;
    use gauge_model::world::{DiracPortDecl, EmitterDecl, PhysicsSystem, SensorDecl};

    #[test]
    fn sim_env_lowers_from_layer1_metric_world_with_all_continuum_domains() {
        let box_graph = GeoGraphSpec {
            nodes: vec![GeoNode {
                id: "box".to_owned(),
                op: GeoOp::SeedBox {
                    size: [0.2, 0.2, 0.2],
                    divs: [1, 1, 1],
                },
            }],
            output: "box".to_owned(),
        };
        let cloth_graph = GeoGraphSpec {
            nodes: vec![GeoNode {
                id: "cloth".to_owned(),
                op: GeoOp::SeedGrid {
                    width: 0.4,
                    depth: 0.4,
                    rows: 3,
                    cols: 3,
                },
            }],
            output: "cloth".to_owned(),
        };
        let mut world = World::metric_y_up();
        world.fps = Some(30.0);
        world.seconds = Some(2.0);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 4,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "crate_01".to_owned(),
                    pose: Se3::from_translation([0.0, 0.6, 0.0]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 2.0,
                    restitution: 0.2,
                    friction: 0.5,
                    collider: ColliderDecl::Box {
                        half_extents: [0.15, 0.15, 0.15],
                    },
                    color: [0.8, 0.3, 0.2],
                    is_static: false,
                },
                PhysicsDomainSpec::Mpm {
                    id: "water".to_owned(),
                    graph: box_graph,
                    material: MpmMaterialDecl::Liquid {
                        bulk_modulus: 300.0,
                        gamma: 3.0,
                        viscosity: 0.04,
                    },
                    dims: [10, 10, 10],
                    voxel_size: 0.1,
                    origin: [-0.5, 0.0, -0.5],
                    density: 1000.0,
                    field_wrangle: None,
                    particle_spacing: None,
                    initial_velocity: [0.0; 3],
                    integrator: MpmIntegratorDecl::ExplicitApic,
                    flip_ratio: 0.0,
                    boundary_friction: None,
                    cfl: None,
                },
                PhysicsDomainSpec::Fluid {
                    id: "plume".to_owned(),
                    dims: [8, 8, 8],
                    voxel_size: 0.1,
                    origin: [-0.4, 0.0, -0.4],
                    buoyancy_beta: 1.5,
                    vorticity_confinement: 0.2,
                    field_wrangle: None,
                    advection: FluidAdvectionDecl::MacCormack,
                    turbulence: FluidTurbulenceDecl::LegacyVorticity,
                    open_top: true,
                    use_mgpcg: true,
                    density_dissipation: None,
                    temperature_cooling: None,
                    multiphase: None,
                },
                PhysicsDomainSpec::Cloth {
                    id: "flag".to_owned(),
                    graph: cloth_graph,
                    stretch_stiffness: 12.0,
                    bending_stiffness: 0.2,
                    damping: 0.02,
                    use_ipc: false,
                    pinned_vertices: vec![0, 3],
                    area_density: None,
                    contact_margin: None,
                    self_collision: false,
                },
                PhysicsDomainSpec::CosseratRod {
                    id: "cable".to_owned(),
                    points: vec![[0.0, 0.8, 0.0], [0.4, 0.8, 0.0]],
                    radius: 0.01,
                    density: 1200.0,
                    stretch_compliance: 1e-4,
                    bend_compliance: 1e-3,
                    twist_compliance: 1e-3,
                    pinned_nodes: Vec::new(),
                },
                PhysicsDomainSpec::AcousticCavity {
                    id: "room".to_owned(),
                    dims: [8, 8, 8],
                    voxel_size: 0.25,
                    origin: [-1.0, 0.0, -1.0],
                    speed_of_sound: 343.0,
                    air_density: 1.225,
                    absorption: None,
                    material: None,
                },
            ],
            ports: vec![DiracPortDecl {
                id: "p0".to_owned(),
                endpoint_a: "crate_01".to_owned(),
                endpoint_b: "room".to_owned(),
                kind: DiracCouplingKind::VibroAcoustic,
                z0_impedance: 413.0,
                multirate_substeps: Some(200),
            }],
            sensors: vec![SensorDecl {
                id: "cam0".to_owned(),
                kind: SensorKind::Camera,
                pose: Se3::from_translation([0.0, 0.8, 2.0]),
                mount_domain: None,
                width: Some(32),
                height: Some(24),
                fov_y_deg: Some(48.0),
                toric: None,
            }],
            emitters: vec![
                EmitterDecl {
                    id: "hum".to_owned(),
                    kind: EmitterKind::AcousticSource,
                    position: [0.5, 0.4, -0.3],
                    velocity: [0.0; 3],
                    intensity: 0.9,
                    radius: None,
                    freq_hz: Some(220.0),
                },
                EmitterDecl {
                    id: "smoke".to_owned(),
                    kind: EmitterKind::FluidSmoke,
                    position: [0.0, 0.2, 0.0],
                    velocity: [0.0, 0.8, 0.0],
                    intensity: 6.0,
                    radius: Some(0.12),
                    freq_hz: None,
                },
            ],
            lights: Vec::new(),
            media_sources: Vec::new(),
            annotations: Vec::new(),
        }));

        let mut env =
            SimEnv::from_world("layer1_world", &world, 1.0, 7).expect("SimEnv from_world");
        assert_eq!(env.spec.gravity, [0.0, -9.81, 0.0]);
        assert_eq!(env.spec.props.len(), 1);
        assert_eq!(env.spec.mpms.len(), 1);
        assert_eq!(env.spec.fluids.len(), 1);
        assert_eq!(env.spec.fluids[0].domain.emitters.len(), 1);
        assert_eq!(env.spec.cloths.len(), 1);
        assert_eq!(env.spec.rods.len(), 1);
        assert!(env.spec.record_foley);
        assert_eq!(env.spec.cameras.len(), 1);
        assert_eq!(env.spec.acoustic_emitters.len(), 1);
        let res = env
            .step(&EnvAction { values: Vec::new() })
            .expect("step SimEnv built from Layer-1 World");
        assert!(res.obs.time_sec > 0.0);
    }

    #[test]
    fn wave1_zero_fake_multi_instance_world_lowers_and_steps_every_domain() {
        let simple_urdf = |name: &str| {
            format!(
                r#"<robot name="{name}">
                <link name="base"><inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
                <collision><geometry><sphere radius="0.08"/></geometry></collision>
                <visual><geometry><sphere radius="0.08"/></geometry></visual></link>
                <link name="arm"><inertial><mass value="0.5"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
                <collision><geometry><capsule radius="0.04" length="0.2"/></geometry></collision>
                <visual><geometry><box size="0.08 0.2 0.08"/></geometry></visual></link>
                <joint name="{name}_j1" type="revolute">
                  <parent link="base"/><child link="arm"/>
                  <origin xyz="0 0.2 0"/><axis xyz="0 0 1"/>
                  <limit lower="-1.5" upper="1.5" effort="50" velocity="5"/>
                </joint>
            </robot>"#
            )
        };
        let box_g = |size: [f64; 3], shift_y: f64| GeoGraphSpec {
            nodes: vec![
                GeoNode {
                    id: "b".to_owned(),
                    op: GeoOp::SeedBox {
                        size,
                        divs: [1, 1, 1],
                    },
                },
                GeoNode {
                    id: "x".to_owned(),
                    op: GeoOp::Transform {
                        input: "b".to_owned(),
                        translate: [0.0, shift_y, 0.0],
                        rotate_deg: [0.0; 3],
                        scale: [1.0; 3],
                    },
                },
            ],
            output: "x".to_owned(),
        };
        let sheet_g = |tx: f64| GeoGraphSpec {
            nodes: vec![
                GeoNode {
                    id: "g".to_owned(),
                    op: GeoOp::SeedGrid {
                        width: 0.3,
                        depth: 0.3,
                        rows: 2,
                        cols: 2,
                    },
                },
                GeoNode {
                    id: "x".to_owned(),
                    op: GeoOp::Transform {
                        input: "g".to_owned(),
                        translate: [tx, 0.4, 0.0],
                        rotate_deg: [0.0; 3],
                        scale: [1.0; 3],
                    },
                },
            ],
            output: "x".to_owned(),
        };

        let mut world = World::metric_y_up();
        world.fps = Some(30.0);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 2,
            domains: vec![
                // 1. Capsule with non-zero initial rotation + linear/angular vel
                PhysicsDomainSpec::RigidBody {
                    id: "cap_0".to_owned(),
                    pose: Se3::new(
                        Quat::from_axis_angle([0.0, 0.0, 1.0], 0.4),
                        [-1.0, 0.6, 0.0],
                    ),
                    linear_vel: [1.2, 0.0, 0.0],
                    angular_vel: [0.0, 2.0, 0.0],
                    mass: 1.5,
                    restitution: 0.3,
                    friction: 0.5,
                    collider: ColliderDecl::Capsule {
                        radius: 0.06,
                        length: 0.24,
                    },
                    color: [0.8, 0.5, 0.2],
                    is_static: false,
                },
                // 2. Hollow Cup
                PhysicsDomainSpec::RigidBody {
                    id: "cup_0".to_owned(),
                    pose: Se3::from_translation([1.0, 0.0, 0.0]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 2.0,
                    restitution: 0.2,
                    friction: 0.5,
                    collider: ColliderDecl::Cup {
                        outer_radius: 0.16,
                        inner_radius: 0.12,
                        height: 0.24,
                        bottom_thickness: 0.04,
                    },
                    color: [0.3, 0.6, 0.9],
                    is_static: true,
                },
                // 3. Angled static ramp plane -> static_planes (not ground_y!)
                PhysicsDomainSpec::RigidBody {
                    id: "ramp".to_owned(),
                    pose: Se3::IDENTITY,
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 0.0,
                    restitution: 0.1,
                    friction: 0.6,
                    collider: ColliderDecl::Plane {
                        normal: [0.5, 0.8660254, 0.0],
                        offset: -2.0,
                    },
                    color: [0.5, 0.5, 0.5],
                    is_static: true,
                },
                // 4. Two Fluid domains with vorticity_confinement + SGS turbulence + separate emitters
                PhysicsDomainSpec::Fluid {
                    id: "fluid_a".to_owned(),
                    dims: [6, 6, 6],
                    voxel_size: 0.15,
                    origin: [-3.0, 0.0, -0.45],
                    buoyancy_beta: 1.8,
                    vorticity_confinement: 0.35,
                    field_wrangle: None,
                    advection: FluidAdvectionDecl::CovectorFlowMap { reinit_interval: 4 },
                    turbulence: FluidTurbulenceDecl::WavePacketSgs {
                        strength: 0.2,
                        viscosity: 1e-4,
                        energy_budget_eta: 0.0,
                    },
                    open_top: false,
                    use_mgpcg: true,
                    density_dissipation: Some(0.02),
                    temperature_cooling: Some(0.25),
                    multiphase: None,
                },
                PhysicsDomainSpec::Fluid {
                    id: "fluid_b".to_owned(),
                    dims: [6, 6, 6],
                    voxel_size: 0.15,
                    origin: [2.1, 0.0, -0.45],
                    buoyancy_beta: 1.2,
                    vorticity_confinement: 0.45,
                    field_wrangle: None,
                    advection: FluidAdvectionDecl::MacCormack,
                    turbulence: FluidTurbulenceDecl::LegacyVorticity,
                    open_top: true,
                    use_mgpcg: true,
                    density_dissipation: None,
                    temperature_cooling: None,
                    multiphase: None,
                },
                // 5. Two Cloths (one IPC, one variational)
                PhysicsDomainSpec::Cloth {
                    id: "cloth_ipc".to_owned(),
                    graph: sheet_g(-0.4),
                    stretch_stiffness: 40.0,
                    bending_stiffness: 0.2,
                    damping: 0.02,
                    use_ipc: true,
                    pinned_vertices: vec![0],
                    area_density: Some(0.6),
                    contact_margin: Some(0.012),
                    self_collision: true,
                },
                PhysicsDomainSpec::Cloth {
                    id: "cloth_var".to_owned(),
                    graph: sheet_g(0.4),
                    stretch_stiffness: 40.0,
                    bending_stiffness: 0.2,
                    damping: 0.02,
                    use_ipc: false,
                    pinned_vertices: vec![0],
                    area_density: Some(0.8),
                    contact_margin: Some(0.01),
                    self_collision: false,
                },
                // 6. Real Voronoi Fracture (from plain box -> deterministic voronoi_fracture, ZERO box fake!)
                PhysicsDomainSpec::Fracture {
                    id: "brick_wall".to_owned(),
                    graph: box_g([0.4, 0.4, 0.2], 0.4),
                    density: 2200.0,
                    glue_strength: 1e-2,
                    restitution: 0.2,
                    friction: 0.5,
                },
                // 7. Real 3D Volumetric TetFem (ZERO 2D cloth fake!)
                PhysicsDomainSpec::TetFem {
                    id: "jello".to_owned(),
                    graph: box_g([0.3, 0.3, 0.3], 0.5),
                    youngs_modulus: 4000.0,
                    poisson_ratio: 0.35,
                    density: 950.0,
                    damping: Some(0.04),
                    pinned_vertices: vec![0, 1],
                },
                // 8. Curved 4-point CosseratRod polyline with pins & compliance
                PhysicsDomainSpec::CosseratRod {
                    id: "arch_cable".to_owned(),
                    points: vec![
                        [0.0, 0.6, -0.6],
                        [0.15, 0.8, -0.6],
                        [0.3, 0.8, -0.6],
                        [0.45, 0.6, -0.6],
                    ],
                    radius: 0.012,
                    density: 900.0,
                    stretch_compliance: 1e-5,
                    bend_compliance: 2e-3,
                    twist_compliance: 3e-3,
                    pinned_nodes: vec![0, 3],
                },
                // 9. MPM with explicit spacing, initial vel, flip_ratio, friction, cfl
                PhysicsDomainSpec::Mpm {
                    id: "sand_pile".to_owned(),
                    graph: box_g([0.2, 0.2, 0.2], 0.4),
                    material: MpmMaterialDecl::Sand {
                        youngs_modulus: 8000.0,
                        poisson_ratio: 0.3,
                        friction_angle_deg: 30.0,
                        cohesion: 0.0,
                    },
                    dims: [10, 10, 10],
                    voxel_size: 0.1,
                    origin: [-0.5, 0.0, -0.5],
                    density: 1600.0,
                    field_wrangle: None,
                    particle_spacing: Some(0.07),
                    initial_velocity: [0.3, 0.0, -0.2],
                    integrator: MpmIntegratorDecl::ExplicitApic,
                    flip_ratio: 0.25,
                    boundary_friction: Some(0.6),
                    cfl: Some(0.35),
                },
                // 10. Two Articulations with hydroelastic & self-collision options
                PhysicsDomainSpec::Articulation {
                    id: "robot_a".to_owned(),
                    urdf_xml: Some(simple_urdf("robot_a")),
                    base_pose: Se3::from_translation([-0.6, 0.5, 1.2]),
                    initial_q: vec![0.2],
                    use_hydroelastic: true,
                    enable_self_collision: true,
                    hydroelastic_modulus: Some(3.0e6),
                },
                PhysicsDomainSpec::Articulation {
                    id: "robot_b".to_owned(),
                    urdf_xml: Some(simple_urdf("robot_b")),
                    base_pose: Se3::from_translation([0.6, 0.5, 1.2]),
                    initial_q: vec![-0.3],
                    use_hydroelastic: false,
                    enable_self_collision: false,
                    hydroelastic_modulus: None,
                },
            ],
            emitters: vec![
                EmitterDecl {
                    id: "smoke_a".to_owned(),
                    kind: EmitterKind::FluidSmoke,
                    position: [-2.55, 0.3, 0.0],
                    velocity: [0.0, 1.0, 0.0],
                    intensity: 5.0,
                    radius: Some(0.2),
                    freq_hz: None,
                },
                EmitterDecl {
                    id: "smoke_b".to_owned(),
                    kind: EmitterKind::FluidSmoke,
                    position: [2.55, 0.3, 0.0],
                    velocity: [0.0, 1.0, 0.0],
                    intensity: 5.0,
                    radius: Some(0.2),
                    freq_hz: None,
                },
            ],
            ..Default::default()
        }));

        let mut env = SimEnv::from_world("wave1_e2e", &world, 1.0, 0).expect("SimEnv::from_world");

        // Verify ZERO fake lowering across every domain!
        assert_eq!(env.spec.props.len(), 2);
        assert!(matches!(
            env.props[0].collider,
            gauge_sim::Collider::Capsule { .. }
        ));
        assert!(matches!(
            env.props[1].collider,
            gauge_sim::Collider::Cup { .. }
        ));
        assert!((env.props[0].twist.v[0] - 1.2).abs() < 1e-9);
        assert!((env.props[0].twist.omega[1] - 2.0).abs() < 1e-9);
        assert_eq!(env.spec.static_planes.len(), 1);
        assert_eq!(env.spec.articulations.len(), 2);
        assert_eq!(env.extra_articulations.len(), 1);
        assert!(env.articulation.config.use_hydroelastic);
        assert!(env.articulation.config.enable_self_collision);
        assert!((env.articulation.config.hydroelastic_modulus - 3.0e6).abs() < 1.0);

        let mp = env.multiphysics.as_ref().expect("multiphysics active");
        assert_eq!(mp.fluids.len(), 2);
        assert!((mp.fluids[0].domain.grid.cfg.vorticity_confinement - 0.35).abs() < 1e-6);
        assert!(!mp.fluids[0].domain.grid.cfg.open_top);
        assert_eq!(mp.fluids[0].domain.emitters.len(), 1);
        assert_eq!(mp.fluids[1].domain.emitters.len(), 1);
        assert_eq!(mp.cloths.len(), 2);
        assert!(mp.cloths[0].domain.use_ipc);
        assert!(!mp.cloths[1].domain.use_ipc);
        assert_eq!(mp.fractures.len(), 1);
        assert!(mp.fractures[0].domain.pieces.len() >= 4);
        assert_eq!(mp.tet_bodies.len(), 1);
        assert!(mp.tet_bodies[0].domain.0.tets().len() >= 40);
        assert!((mp.tet_bodies[0].domain.0.linear_damping - 0.04).abs() < 1e-9);
        assert!(mp.tet_bodies[0].domain.0.pinned[0] && mp.tet_bodies[0].domain.0.pinned[1]);
        assert_eq!(mp.rods.len(), 1);
        assert_eq!(mp.rods[0].domain.positions.len(), 4);
        assert_eq!(mp.mpms.len(), 1);
        assert!((mp.mpms[0].domain.config().flip_ratio - 0.25).abs() < 1e-9);
        assert!((mp.mpms[0].domain.config().boundary_friction - 0.6).abs() < 1e-9);

        // Step twice and confirm second articulation survives, all volumes & scene soup populate!
        let _ = env.step(&EnvAction::default()).unwrap();
        let _ = env.step(&EnvAction::default()).unwrap();
        assert_eq!(
            env.extra_articulations.len(),
            1,
            "2nd articulation must not be wiped!"
        );
        assert!(env.extra_articulations[0].domain.q[0].is_finite());

        let soup = env.build_scene_soup().unwrap();
        assert!(
            soup.tri_entity_ids
                .iter()
                .any(|&id| (5000..6000).contains(&id)),
            "fracture shards in soup"
        );
        assert!(
            soup.tri_entity_ids
                .iter()
                .any(|&id| (6000..7000).contains(&id)),
            "tet_fem in soup"
        );
        assert!(soup.tri_entity_ids.contains(&7000), "cloth 0 in soup");
        assert!(soup.tri_entity_ids.contains(&7001), "cloth 1 in soup");
        assert!(soup.tri_entity_ids.contains(&7500), "rod 0 in soup");
        assert!(soup.tri_entity_ids.contains(&8000), "mpm 0 in soup");

        let (fluid_vols, mpm_vols) = env.extract_volume_fields();
        assert_eq!(
            fluid_vols.len(),
            2,
            "both active fluid volumes must be extracted"
        );
        assert_eq!(
            mpm_vols.len(),
            1,
            "active MPM density volume must be extracted"
        );
    }

    #[test]
    fn legacy_single_field_env_spec_json_deserializes_into_multi_domain_lists() {
        let json = serde_json::json!({
            "name": "legacy_env",
            "skeleton": default_root_skeleton(),
            "fluid": {
                "dims": [6, 6, 6],
                "voxel_size": 0.1,
                "origin": [-0.3, 0.0, -0.3],
                "buoyancy_beta": 1.2
            },
            "rods": [
                { "start": [0.0, 0.5, 0.0], "end": [0.3, 0.5, 0.0], "segments": 4, "radius": 0.01 }
            ]
        });
        let spec: EnvSpec = serde_json::from_value(json).expect("legacy EnvSpec JSON");
        assert_eq!(spec.articulations.len(), 1);
        assert_eq!(spec.fluids.len(), 1);
        assert_eq!(spec.rods.len(), 1);
        assert_eq!(spec.rods[0].id, "rod_0");
    }

    #[test]
    fn per_domain_field_wrangle_does_not_leak_to_rigid_bodies_or_other_domains() {
        let box_g = |tx: f64| GeoGraphSpec {
            nodes: vec![
                GeoNode {
                    id: "b".to_owned(),
                    op: GeoOp::SeedBox {
                        size: [0.16, 0.16, 0.16],
                        divs: [1, 1, 1],
                    },
                },
                GeoNode {
                    id: "x".to_owned(),
                    op: GeoOp::Transform {
                        input: "b".to_owned(),
                        translate: [tx, 0.4, 0.0],
                        rotate_deg: [0.0; 3],
                        scale: [1.0; 3],
                    },
                },
            ],
            output: "x".to_owned(),
        };
        let mut world = World::metric_y_up();
        world.fps = Some(30.0);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, 0.0, 0.0],
            ground_y: Some(-5.0),
            substeps: 2,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "idle_ball".to_owned(),
                    pose: Se3::from_translation([0.0, 0.4, 2.0]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 1.0,
                    restitution: 0.2,
                    friction: 0.5,
                    collider: ColliderDecl::Sphere { radius: 0.1 },
                    color: [0.8, 0.2, 0.2],
                    is_static: false,
                },
                PhysicsDomainSpec::Mpm {
                    id: "wind_mpm".to_owned(),
                    graph: box_g(-1.0),
                    material: MpmMaterialDecl::Liquid {
                        bulk_modulus: 200.0,
                        gamma: 3.0,
                        viscosity: 0.02,
                    },
                    dims: [8, 8, 8],
                    voxel_size: 0.1,
                    origin: [-1.4, 0.0, -0.4],
                    density: 1000.0,
                    field_wrangle: Some("vec4(100.0, 0.0, 0.0, 0.0)".to_owned()),
                    particle_spacing: Some(0.08),
                    initial_velocity: [0.0; 3],
                    integrator: MpmIntegratorDecl::ExplicitApic,
                    flip_ratio: 0.0,
                    boundary_friction: None,
                    cfl: None,
                },
                PhysicsDomainSpec::Mpm {
                    id: "calm_mpm".to_owned(),
                    graph: box_g(1.0),
                    material: MpmMaterialDecl::Liquid {
                        bulk_modulus: 200.0,
                        gamma: 3.0,
                        viscosity: 0.02,
                    },
                    dims: [8, 8, 8],
                    voxel_size: 0.1,
                    origin: [0.6, 0.0, -0.4],
                    density: 1000.0,
                    field_wrangle: None,
                    particle_spacing: Some(0.08),
                    initial_velocity: [0.0; 3],
                    integrator: MpmIntegratorDecl::ExplicitApic,
                    flip_ratio: 0.0,
                    boundary_friction: None,
                    cfl: None,
                },
            ],
            ..Default::default()
        }));

        let mut env = SimEnv::from_world("wrangle_isolation", &world, 1.0, 0).unwrap();
        assert!(env.spec.field_wrangle.is_none());
        let _ = env.step(&EnvAction::default()).unwrap();
        assert!(
            env.props[0].twist.v[0].abs() < 1e-9,
            "MPM wrangle must NOT leak onto idle_ball: v={:?}",
            env.props[0].twist.v
        );
        let mp = env.multiphysics.as_ref().unwrap();
        let wind_vx = mp.mpms[0].domain.particles()[0].vel[0];
        let calm_vx = mp.mpms[1].domain.particles()[0].vel[0];
        assert!(wind_vx > 1.0, "wind_mpm must be accelerated: vx={wind_vx}");
        assert!(
            calm_vx.abs() < 1e-3,
            "wind_mpm wrangle must NOT leak onto calm_mpm: vx={calm_vx}"
        );
    }

    #[test]
    fn static_planes_preserve_multiple_floors_and_rescale_non_unit_normals() {
        // Case A: Two static horizontal +Y planes with phys.ground_y == None -> top_floor kept!
        let mut world_a = World::metric_y_up();
        world_a.fps = Some(30.0);
        world_a.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: None,
            substeps: 4,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "top_floor".to_owned(),
                    pose: Se3::IDENTITY,
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 0.0,
                    restitution: 0.0,
                    friction: 0.5,
                    collider: ColliderDecl::Plane {
                        normal: [0.0, 1.0, 0.0],
                        offset: 0.0,
                    },
                    color: [0.5; 3],
                    is_static: true,
                },
                PhysicsDomainSpec::RigidBody {
                    id: "sub_floor".to_owned(),
                    pose: Se3::IDENTITY,
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 0.0,
                    restitution: 0.0,
                    friction: 0.5,
                    collider: ColliderDecl::Plane {
                        normal: [0.0, 1.0, 0.0],
                        offset: -2.0,
                    },
                    color: [0.5; 3],
                    is_static: true,
                },
                PhysicsDomainSpec::RigidBody {
                    id: "ball".to_owned(),
                    pose: Se3::from_translation([0.0, 0.3, 0.0]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 1.0,
                    restitution: 0.0,
                    friction: 0.5,
                    collider: ColliderDecl::Sphere { radius: 0.1 },
                    color: [0.9, 0.2, 0.2],
                    is_static: false,
                },
            ],
            ..Default::default()
        }));
        let mut env_a = SimEnv::from_world("multi_floor", &world_a, 1.0, 0).unwrap();
        assert!((env_a.spec.ground_y - 0.0).abs() < 1e-9);
        assert_eq!(env_a.spec.static_planes.len(), 1);
        for _ in 0..15 {
            let _ = env_a.step(&EnvAction::default()).unwrap();
        }
        assert!(
            env_a.props[0].pose.trans[1] >= 0.05,
            "ball must rest on top_floor (y=0), not fall through: y={}",
            env_a.props[0].pose.trans[1]
        );

        // Case B: Non-unit plane normal (0, 2, 0), offset=2.0 -> 2y=2 => y=1.0!
        let mut world_b = World::metric_y_up();
        world_b.fps = Some(30.0);
        world_b.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: None,
            substeps: 4,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "scaled_floor".to_owned(),
                    pose: Se3::IDENTITY,
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 0.0,
                    restitution: 0.0,
                    friction: 0.5,
                    collider: ColliderDecl::Plane {
                        normal: [0.0, 2.0, 0.0],
                        offset: 2.0,
                    },
                    color: [0.5; 3],
                    is_static: true,
                },
                PhysicsDomainSpec::RigidBody {
                    id: "ball".to_owned(),
                    pose: Se3::from_translation([0.0, 1.3, 0.0]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 1.0,
                    restitution: 0.0,
                    friction: 0.5,
                    collider: ColliderDecl::Sphere { radius: 0.1 },
                    color: [0.9, 0.2, 0.2],
                    is_static: false,
                },
            ],
            ..Default::default()
        }));
        let mut env_b = SimEnv::from_world("scaled_plane", &world_b, 1.0, 0).unwrap();
        assert!((env_b.spec.ground_y - 1.0).abs() < 1e-9);
        for _ in 0..10 {
            let _ = env_b.step(&EnvAction::default()).unwrap();
        }
        assert!(
            (env_b.props[0].pose.trans[1] - 1.1).abs() < 0.15,
            "ball on scaled plane 2y=2 must settle near y=1.1, got y={}",
            env_b.props[0].pose.trans[1]
        );
    }

    #[test]
    fn multi_urdf_sensors_mount_to_second_articulation_and_record_extra_contact_foley() {
        let make_urdf = |name: &str| {
            format!(
                r#"<robot name="{name}">
                <link name="base"><inertial><mass value="2.0"/><inertia ixx="0.02" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial>
                <collision><geometry><sphere radius="0.1"/></geometry></collision></link>
                <link name="foot"><inertial><mass value="1.5"/><inertia ixx="0.02" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial>
                <collision><geometry><sphere radius="0.1"/></geometry></collision></link>
                <joint name="{name}_j1" type="prismatic">
                  <parent link="base"/><child link="foot"/>
                  <origin xyz="0 0.12 0"/><axis xyz="0 1 0"/>
                  <limit lower="-0.5" upper="0.5" effort="50" velocity="5"/>
                </joint>
            </robot>"#
            )
        };
        let mut world = World::metric_y_up();
        world.fps = Some(24.0);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 6,
            domains: vec![
                // Robot A high in air (no ground contact)
                PhysicsDomainSpec::Articulation {
                    id: "bot_a".to_owned(),
                    urdf_xml: Some(make_urdf("bot_a")),
                    base_pose: Se3::from_translation([-3.0, 5.0, 0.0]),
                    initial_q: vec![0.0],
                    use_hydroelastic: false,
                    enable_self_collision: false,
                    hydroelastic_modulus: None,
                },
                // Robot B touching ground at x = +4.0!
                PhysicsDomainSpec::Articulation {
                    id: "bot_b".to_owned(),
                    urdf_xml: Some(make_urdf("bot_b")),
                    base_pose: Se3::from_translation([4.0, 0.0, 0.0]),
                    initial_q: vec![0.0],
                    use_hydroelastic: false,
                    enable_self_collision: false,
                    hydroelastic_modulus: None,
                },
            ],
            sensors: vec![
                SensorDecl {
                    id: "cam_b".to_owned(),
                    kind: SensorKind::Camera,
                    pose: Se3::from_translation([0.0, 0.05, 0.0]),
                    mount_domain: Some("bot_b_j1".to_owned()),
                    width: Some(16),
                    height: Some(16),
                    fov_y_deg: Some(50.0),
                    toric: None,
                },
                SensorDecl {
                    id: "unmatched_room_cam".to_owned(),
                    kind: SensorKind::Camera,
                    pose: Se3::from_translation([0.0, 2.0, 3.0]),
                    mount_domain: Some("room".to_owned()),
                    width: Some(16),
                    height: Some(16),
                    fov_y_deg: Some(50.0),
                    toric: None,
                },
                SensorDecl {
                    id: "ft_b".to_owned(),
                    kind: SensorKind::ForceTorque,
                    pose: Se3::IDENTITY,
                    mount_domain: Some("bot_b_j1".to_owned()),
                    width: None,
                    height: None,
                    fov_y_deg: None,
                    toric: None,
                },
                SensorDecl {
                    id: "mic".to_owned(),
                    kind: SensorKind::AcousticMic,
                    pose: Se3::IDENTITY,
                    mount_domain: None,
                    width: None,
                    height: None,
                    fov_y_deg: None,
                    toric: None,
                },
            ],
            ..Default::default()
        }));

        let mut env = SimEnv::from_world("multi_urdf_sensors", &world, 1.0, 0).unwrap();
        assert_eq!(env.spec.cameras[0].mount_articulation, 1);
        assert_eq!(env.spec.cameras[0].mount_link, Some(1));
        assert!(
            env.spec.cameras[1].mount_link.is_none(),
            "non-joint mount_domain `room` must NOT bind to arbitrary joint!"
        );
        assert_eq!(env.spec.sensors.force_torque[0].articulation_index, 1);
        assert_eq!(env.spec.sensors.force_torque[0].link_index, 1);

        let cam_poses = env.resolved_camera_poses();
        assert!(
            (cam_poses[0].trans[0] - 4.0).abs() < 0.2,
            "camera mounted on bot_b must resolve at x~4.0, got {:?}",
            cam_poses[0].trans
        );

        let mut saw_ft_force = false;
        for _ in 0..8 {
            let res = env.step(&EnvAction { values: vec![0.0] }).unwrap();
            if res
                .obs
                .sensors
                .as_ref()
                .is_some_and(|s| s.force_torque[0].normal_force_norm > 1.0)
            {
                saw_ft_force = true;
            }
        }
        assert!(
            saw_ft_force,
            "ForceTorque sensor mounted on 2nd articulation `bot_b` must read ground contact"
        );
        assert!(
            !env.foley_events().is_empty(),
            "2nd articulation ground contact must emit synchronized foley events"
        );
    }

    #[test]
    fn wave2_chip_acoustics_all_four_dirac_ports_flicks_1mhz_and_etg_islands() {
        use gauge_model::world::DiracPortDecl;

        let sheet_g = GeoGraphSpec {
            nodes: vec![
                GeoNode {
                    id: "g".to_owned(),
                    op: GeoOp::SeedGrid {
                        width: 0.4,
                        depth: 0.4,
                        rows: 2,
                        cols: 2,
                    },
                },
                GeoNode {
                    id: "x".to_owned(),
                    op: GeoOp::Transform {
                        input: "g".to_owned(),
                        translate: [0.0, 0.9, 0.0],
                        rotate_deg: [0.0; 3],
                        scale: [1.0; 3],
                    },
                },
            ],
            output: "x".to_owned(),
        };
        let box_g = GeoGraphSpec {
            nodes: vec![
                GeoNode {
                    id: "b".to_owned(),
                    op: GeoOp::SeedBox {
                        size: [0.25, 0.25, 0.25],
                        divs: [1, 1, 1],
                    },
                },
                GeoNode {
                    id: "x".to_owned(),
                    op: GeoOp::Transform {
                        input: "b".to_owned(),
                        translate: [0.4, 0.5, 0.0],
                        rotate_deg: [0.0; 3],
                        scale: [1.0; 3],
                    },
                },
            ],
            output: "x".to_owned(),
        };

        let mut world = World::metric_y_up();
        world.fps = Some(60.0);
        world.clock_strata = Some(Box::new(MultirateClockStrata {
            optical_hz: 60,
            macro_hz: 240,
            acoustic_hz: 48_000,
            micro_hz: Some(1_000_000), // Non-divisor of 705_600_000 Flicks!
        }));
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 4, // 60 * 4 = 240 Hz macro
            domains: vec![
                // Dynamic striker ball moving inside the acoustic cavity
                PhysicsDomainSpec::RigidBody {
                    id: "striker".to_owned(),
                    pose: Se3::from_translation([0.0, 0.8, 0.0]),
                    linear_vel: [0.0, -2.5, 0.0],
                    angular_vel: [0.0; 3],
                    mass: 1.5,
                    restitution: 0.4,
                    friction: 0.4,
                    collider: ColliderDecl::Box {
                        half_extents: [0.45, 0.45, 0.45],
                    },
                    color: [0.8, 0.3, 0.2],
                    is_static: false,
                },
                PhysicsDomainSpec::Cloth {
                    id: "drape".to_owned(),
                    graph: sheet_g,
                    stretch_stiffness: 40.0,
                    bending_stiffness: 0.2,
                    damping: 0.02,
                    use_ipc: false,
                    pinned_vertices: vec![0],
                    area_density: Some(0.5),
                    contact_margin: Some(0.01),
                    self_collision: false,
                },
                PhysicsDomainSpec::Fluid {
                    id: "plume".to_owned(),
                    dims: [6, 6, 6],
                    voxel_size: 0.15,
                    origin: [-0.45, 0.0, -0.45],
                    buoyancy_beta: 1.5,
                    vorticity_confinement: 0.2,
                    field_wrangle: None,
                    advection: FluidAdvectionDecl::MacCormack,
                    turbulence: FluidTurbulenceDecl::LegacyVorticity,
                    open_top: true,
                    use_mgpcg: true,
                    density_dissipation: None,
                    temperature_cooling: None,
                    multiphase: None,
                },
                PhysicsDomainSpec::TetFem {
                    id: "heatsink".to_owned(),
                    graph: box_g,
                    youngs_modulus: 5000.0,
                    poisson_ratio: 0.3,
                    density: 1200.0,
                    damping: Some(0.03),
                    pinned_vertices: vec![0],
                },
                // 2D Poisson+Diffusion+Elasticity chip (axiom_mask=0 -> CHIP_PDE)
                PhysicsDomainSpec::ChipCochainField {
                    id: "die_2d".to_owned(),
                    axiom_mask: 0,
                    dims: [5, 5, 1],
                    voxel_size: 1.0e-3,
                    origin: [0.0, 0.2, 0.0],
                },
                // 3D Maxwell+Diffusion+Elasticity chip (d2 B == 0, HodgeAuxPreconditioner)
                PhysicsDomainSpec::ChipCochainField {
                    id: "inductor_3d".to_owned(),
                    axiom_mask: gauge_sim::AxiomMask::MAXWELL
                        .union(gauge_sim::AxiomMask::DIFFUSION)
                        .union(gauge_sim::AxiomMask::ELASTICITY)
                        .0,
                    dims: [4, 4, 3],
                    voxel_size: 2.0e-3,
                    origin: [0.1, 0.2, 0.0],
                },
                // Custom-medium AcousticCavity (c = 686 m/s = 2x air!) carved by `striker` box!
                PhysicsDomainSpec::AcousticCavity {
                    id: "helium_room".to_owned(),
                    dims: [5, 4, 5],
                    voxel_size: 0.45,
                    origin: [-1.125, 0.0, -1.125],
                    speed_of_sound: 686.0,
                    air_density: 0.25,
                    absorption: None,
                    material: None,
                },
            ],
            ports: vec![
                DiracPortDecl {
                    id: "p_mech".to_owned(),
                    endpoint_a: "striker".to_owned(),
                    endpoint_b: "drape".to_owned(),
                    kind: DiracCouplingKind::Mechanical,
                    z0_impedance: 12.0,
                    multirate_substeps: None,
                },
                DiracPortDecl {
                    id: "p_fsi".to_owned(),
                    endpoint_a: "plume".to_owned(),
                    endpoint_b: "striker".to_owned(),
                    kind: DiracCouplingKind::FluidStructure,
                    z0_impedance: 8.0,
                    multirate_substeps: None,
                },
                DiracPortDecl {
                    id: "p_ete".to_owned(),
                    endpoint_a: "die_2d".to_owned(),
                    endpoint_b: "heatsink".to_owned(),
                    kind: DiracCouplingKind::ElectroThermoElastic,
                    z0_impedance: 5.0,
                    multirate_substeps: None,
                },
                DiracPortDecl {
                    id: "p_vibro".to_owned(),
                    endpoint_a: "striker".to_owned(),
                    endpoint_b: "helium_room".to_owned(),
                    kind: DiracCouplingKind::VibroAcoustic,
                    z0_impedance: 15.0,
                    multirate_substeps: Some(200),
                },
            ],
            ..Default::default()
        }));

        let mut env = SimEnv::from_world("wave2_e2e", &world, 1.0, 0).expect("Wave 2 SimEnv");
        assert_eq!(env.spec.clock_strata.micro_hz, Some(1_000_000));
        assert_eq!(env.spec.dirac_ports.len(), 4);

        // Verify custom medium + solid carving inside CoupledAcousticCavity!
        {
            let mp = env.multiphysics.as_ref().expect("multiphysics active");
            assert_eq!(mp.chip_fields.len(), 2);
            assert_eq!(mp.acoustic_cavities.len(), 1);
            assert_eq!(mp.dirac_ports.len(), 4);
            let cav = &mp.acoustic_cavities[0].domain;
            assert!((cav.speed_of_sound - 686.0).abs() < 1e-6);
            assert!((cav.air_density - 0.25).abs() < 1e-6);
            assert!(
                cav.air_cell_count() < 5 * 4 * 5,
                "striker box inside cavity must carve air cells: {}",
                cav.air_cell_count()
            );
        }

        let res = env.step(&EnvAction::default()).expect("Wave 2 step 1");
        assert!(res.obs.current_flicks > 0);
        let summary = res.obs.multiphysics.as_ref().expect("multiphysics summary");
        assert_eq!(summary.current_flicks, res.obs.current_flicks);
        assert_eq!(summary.acoustic_cavity_count, 1);
        assert!(
            summary.chip_peak_temp_k.unwrap_or(0.0) > 298.15,
            "Poisson+Maxwell Joule heating must warm chip die: {:?}",
            summary.chip_peak_temp_k
        );
        assert!(summary.chip_joule_heat_w > 0.0);
        assert!(summary.chip_maxwell_residual < 1e-9);
        assert!(
            summary.multirate_audit_count >= 4,
            "VibroAcoustic port must emit per-substep MultirateEnergyAudits: {}",
            summary.multirate_audit_count
        );
        assert!(summary.multirate_all_passive);
        assert!(
            summary.etg_island_count >= 3,
            "ETG partitioner must separate MHz chip, 48 kHz cavity, and 240 Hz mechanics into >=3 islands, got {}",
            summary.etg_island_count
        );

        // Verify 3D Maxwell chip preserves exact d2 B2 == 0 and HodgeAuxPreconditioner!
        {
            let mp = env.multiphysics.as_ref().unwrap();
            let ind = &mp.chip_fields[1].domain;
            assert!(ind.hodge_precond.is_some());
            assert!(
                ind.last_metrics.max_div_b < 1e-12,
                "3D Maxwell chip must satisfy d2 B == 0: {}",
                ind.last_metrics.max_div_b
            );
        }

        // Verify VibroAcoustic excitation rendered non-silent stereo audio out of the 3D cavity!
        let audio = env.render_acoustic_cavity_audio([0.5, 0.8, 0.5], 512);
        assert_eq!(audio.len(), 1024);
        let peak = audio.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        assert!(
            peak.is_finite() && peak > 1e-5,
            "VibroAcoustic-excited 3D cavity must render audible stereo audio, peak={peak}"
        );
    }

    #[test]
    fn dirac_port_with_unknown_endpoint_id_returns_explicit_error() {
        use gauge_model::world::DiracPortDecl;

        let mut world = World::metric_y_up();
        world.physics = Some(Box::new(PhysicsSystem {
            domains: vec![PhysicsDomainSpec::RigidBody {
                id: "box_a".to_owned(),
                pose: Se3::from_translation([0.0, 0.5, 0.0]),
                linear_vel: [0.0; 3],
                angular_vel: [0.0; 3],
                mass: 1.0,
                restitution: 0.2,
                friction: 0.5,
                collider: ColliderDecl::Box {
                    half_extents: [0.1; 3],
                },
                color: [0.7; 3],
                is_static: false,
            }],
            ports: vec![DiracPortDecl {
                id: "broken_port".to_owned(),
                endpoint_a: "box_a".to_owned(),
                endpoint_b: "nonexistent_domain".to_owned(),
                kind: DiracCouplingKind::Mechanical,
                z0_impedance: 10.0,
                multirate_substeps: None,
            }],
            ..Default::default()
        }));

        let err = SimEnv::from_world("bad_port", &world, 1.0, 0)
            .expect_err("unknown Dirac port endpoint must return an explicit error");
        let msg = err.to_string();
        assert!(
            msg.contains("broken_port") && msg.contains("nonexistent_domain"),
            "error must name port and missing endpoint, got: {msg}"
        );
    }

    #[test]
    fn wave2_flicks_50mhz_o1_speed_and_660hz_zero_drift() {
        // 1a. 50 MHz micro_hz with 4x4x1 chip must finish 1/60s frame in O(1) (< 200ms even debug).
        let mut world_50m = World::metric_y_up();
        world_50m.fps = Some(60.0);
        world_50m.clock_strata = Some(Box::new(MultirateClockStrata {
            optical_hz: 60,
            macro_hz: 240,
            acoustic_hz: 48_000,
            micro_hz: Some(50_000_000),
        }));
        world_50m.physics = Some(Box::new(PhysicsSystem {
            substeps: 4,
            domains: vec![PhysicsDomainSpec::ChipCochainField {
                id: "fast_chip".to_owned(),
                axiom_mask: 0,
                dims: [4, 4, 1],
                voxel_size: 1.0e-3,
                origin: [0.0; 3],
            }],
            ..Default::default()
        }));
        let mut env_50m = SimEnv::from_world("fast_50mhz", &world_50m, 1.0, 0).unwrap();
        let t0 = std::time::Instant::now();
        let res = env_50m.step(&EnvAction::default()).unwrap();
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(
            elapsed_ms < 250,
            "50 MHz micro_hz must advance in O(1) without busy-spinning: took {elapsed_ms} ms"
        );
        assert_eq!(res.obs.current_flicks, 705_600_000 / 60);

        // 1b. 60 frames at 60 fps with substeps=11 (660 Hz) must land on EXACT 705_600_000 flicks!
        let mut world_660 = World::metric_y_up();
        world_660.fps = Some(60.0);
        world_660.clock_strata = Some(Box::new(MultirateClockStrata {
            optical_hz: 60,
            macro_hz: 660,
            acoustic_hz: 48_000,
            micro_hz: None,
        }));
        world_660.physics = Some(Box::new(PhysicsSystem {
            substeps: 11,
            domains: vec![PhysicsDomainSpec::ChipCochainField {
                id: "clk_chip".to_owned(),
                axiom_mask: gauge_sim::AxiomMask::DIFFUSION.0,
                dims: [3, 3, 1],
                voxel_size: 1.0e-3,
                origin: [0.0; 3],
            }],
            ..Default::default()
        }));
        let mut env_660 = SimEnv::from_world("exact_660hz", &world_660, 2.0, 0).unwrap();
        for _ in 0..60 {
            let _ = env_660.step(&EnvAction::default()).unwrap();
        }
        assert_eq!(
            env_660.current_flicks, 705_600_000,
            "60 frames at 60 fps / 660 Hz must accumulate EXACT 1.0s with 0 flick drift"
        );
        assert!((env_660.time_sec - 1.0).abs() < 1e-12);
    }

    #[test]
    fn wave2_render_spatial_audio_reads_latest_cavity_tail_not_stale_step1() {
        use gauge_model::world::DiracPortDecl;

        let mut world = World::metric_y_up();
        world.fps = Some(60.0);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0; 3],
            ground_y: Some(-5.0),
            substeps: 1,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "quiet_striker".to_owned(),
                    pose: Se3::from_translation([0.0, 0.8, 0.0]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 2.0,
                    restitution: 0.2,
                    friction: 0.4,
                    collider: ColliderDecl::Sphere { radius: 0.1 },
                    color: [0.8, 0.3, 0.2],
                    is_static: false,
                },
                PhysicsDomainSpec::AcousticCavity {
                    id: "hall".to_owned(),
                    dims: [5, 4, 5],
                    voxel_size: 0.45,
                    origin: [-1.125, 0.0, -1.125],
                    speed_of_sound: 343.0,
                    air_density: 1.225,
                    absorption: None,
                    material: None,
                },
            ],
            ports: vec![DiracPortDecl {
                id: "va_port".to_owned(),
                endpoint_a: "quiet_striker".to_owned(),
                endpoint_b: "hall".to_owned(),
                kind: DiracCouplingKind::VibroAcoustic,
                z0_impedance: 15.0,
                multirate_substeps: Some(200),
            }],
            ..Default::default()
        }));

        let mut env = SimEnv::from_world("delayed_impact", &world, 1.0, 0).unwrap();
        let _ = env.step(&EnvAction::default()).unwrap();
        let frame_step1 = env.render_spatial_audio(0, 48_000, 512, None).unwrap();
        let peak_step1 = frame_step1
            .interleaved_f32
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max);

        for _ in 2..=9 {
            let _ = env.step(&EnvAction::default()).unwrap();
        }
        // Delayed impact at Step 10: strike the rigid body so VibroAcoustic excites the cavity!
        env.props[0].twist.v = [0.0, -4.0, 0.0];
        let _ = env.step(&EnvAction::default()).unwrap();
        let frame_step10 = env.render_spatial_audio(0, 48_000, 512, None).unwrap();
        let peak_step10 = frame_step10
            .interleaved_f32
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!(
            peak_step10 > peak_step1 + 1e-4,
            "render_spatial_audio must reflect fresh Step-10 impact from ring tail, not stale Step 1: step1={peak_step1}, step10={peak_step10}"
        );
    }

    #[test]
    fn post_daw_gate4_unified_annotations_acoustic_mic_5atom_foley_and_auto_recording() {
        use gauge_model::time::FLICKS_PER_SECOND;
        use gauge_model::world::{
            AnnotationInterpolation as Interp, AnnotationOrigin, AnnotationValue as Val,
            ControlAnnotation,
        };
        use std::collections::BTreeMap;

        const ARM_URDF: &str = r#"<?xml version="1.0"?>
<robot name="post_daw_arm">
  <link name="base">
    <inertial><mass value="4.0"/><inertia ixx="0.08" ixy="0" ixz="0" iyy="0.08" iyz="0" izz="0.08"/></inertial>
    <visual><geometry><box size="0.2 0.15 0.2"/></geometry></visual>
  </link>
  <link name="forearm">
    <inertial><origin xyz="0.25 0 0"/><mass value="1.0"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="0.03"/></inertial>
    <visual><origin xyz="0.25 0 0"/><geometry><box size="0.5 0.08 0.08"/></geometry></visual>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/>
    <child link="forearm"/>
    <origin xyz="0 0.2 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0" effort="80" velocity="6"/>
  </joint>
</robot>"#;

        let mut world = World::metric_y_up();
        world.fps = Some(24.0);
        world.seconds = Some(1.0);
        let mut bow_map = BTreeMap::new();
        bow_map.insert("bow_vel".to_owned(), 0.65);
        bow_map.insert("bow_force".to_owned(), 1.8);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 4,
            domains: vec![
                PhysicsDomainSpec::Articulation {
                    id: "arm".to_owned(),
                    urdf_xml: Some(ARM_URDF.to_owned()),
                    base_pose: Se3::from_translation([0.0, 0.2, 0.0]),
                    initial_q: vec![0.0],
                    use_hydroelastic: false,
                    enable_self_collision: false,
                    hydroelastic_modulus: None,
                },
                PhysicsDomainSpec::RigidBody {
                    id: "steel_ball".to_owned(),
                    pose: Se3::from_translation([0.0, 0.45, 0.0]),
                    linear_vel: [0.0, -3.5, 0.0],
                    angular_vel: [0.0; 3],
                    mass: 2.0,
                    restitution: 0.4,
                    friction: 0.4,
                    collider: ColliderDecl::Sphere { radius: 0.12 },
                    color: [0.7, 0.7, 0.8],
                    is_static: false,
                },
                PhysicsDomainSpec::AcousticBody {
                    id: "cello".to_owned(),
                    pose: Se3::from_translation([1.2, 0.6, 0.0]),
                    graph_json: String::new(),
                    material: "wood".to_owned(),
                },
                PhysicsDomainSpec::AnalogCircuit {
                    id: "moog".to_owned(),
                    pose: Se3::from_translation([1.2, 0.4, 0.0]),
                    graph_json: String::new(),
                },
                PhysicsDomainSpec::ChipCochainField {
                    id: "die".to_owned(),
                    axiom_mask: gauge_sim::AxiomMask::CHIP_PDE.0,
                    dims: [4, 4, 2],
                    voxel_size: 1e-4,
                    origin: [0.0; 3],
                },
                PhysicsDomainSpec::AcousticCavity {
                    id: "studio".to_owned(),
                    dims: [5, 4, 5],
                    voxel_size: 0.45,
                    origin: [-1.125, 0.0, -1.125],
                    speed_of_sound: 343.0,
                    air_density: 1.225,
                    absorption: None,
                    material: None,
                },
            ],
            ports: vec![DiracPortDecl {
                id: "cello_room".to_owned(),
                endpoint_a: "cello".to_owned(),
                endpoint_b: "studio".to_owned(),
                kind: DiracCouplingKind::VibroAcoustic,
                z0_impedance: 413.0,
                multirate_substeps: Some(200),
            }],
            sensors: vec![
                SensorDecl {
                    id: "cam0".to_owned(),
                    kind: SensorKind::Camera,
                    pose: Se3::from_translation([0.0, 1.0, 2.5]),
                    mount_domain: None,
                    width: Some(32),
                    height: Some(24),
                    fov_y_deg: Some(50.0),
                    toric: None,
                },
                SensorDecl {
                    id: "boom_mic".to_owned(),
                    kind: SensorKind::AcousticMic,
                    pose: Se3::from_translation([0.0, 0.6, 1.0]),
                    mount_domain: Some("shoulder".to_owned()),
                    width: None,
                    height: None,
                    fov_y_deg: None,
                    toric: None,
                },
            ],
            emitters: Vec::new(),
            lights: Vec::new(),
            media_sources: Vec::new(),
            annotations: vec![
                ControlAnnotation {
                    id: "arm_tau".to_owned(),
                    domain: "arm".to_owned(),
                    port: "joint_torque".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(FLICKS_PER_SECOND),
                    value: Val::Scalar(18.0),
                    interpolation: Interp::StepZoh,
                    origin: AnnotationOrigin::UserControl,
                    tags: BTreeMap::new(),
                },
                ControlAnnotation {
                    id: "cello_bow".to_owned(),
                    domain: "cello".to_owned(),
                    port: "bow_contact".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(FLICKS_PER_SECOND),
                    value: Val::Map(bow_map),
                    interpolation: Interp::Linear,
                    origin: AnnotationOrigin::UserControl,
                    tags: BTreeMap::new(),
                },
                ControlAnnotation {
                    id: "cello_hit".to_owned(),
                    domain: "cello".to_owned(),
                    port: "hammer".to_owned(),
                    t_flicks: 0,
                    duration_flicks: None,
                    value: Val::Scalar(0.25),
                    interpolation: Interp::Impulse,
                    origin: AnnotationOrigin::UserControl,
                    tags: BTreeMap::new(),
                },
                ControlAnnotation {
                    id: "moog_drive".to_owned(),
                    domain: "moog".to_owned(),
                    port: "v_in".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(FLICKS_PER_SECOND),
                    value: Val::Curve(vec![(0, vec![2.0]), (FLICKS_PER_SECOND, vec![4.0])]),
                    interpolation: Interp::Pchip,
                    origin: AnnotationOrigin::UserControl,
                    tags: BTreeMap::new(),
                },
                ControlAnnotation {
                    id: "chip_vdd".to_owned(),
                    domain: "die".to_owned(),
                    port: "vdd_pulse".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(FLICKS_PER_SECOND),
                    value: Val::Scalar(5.0),
                    interpolation: Interp::StepZoh,
                    origin: AnnotationOrigin::UserControl,
                    tags: BTreeMap::new(),
                },
                ControlAnnotation {
                    id: "cam_dolly".to_owned(),
                    domain: "cam0".to_owned(),
                    port: "se3_pose".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(FLICKS_PER_SECOND),
                    value: Val::Se3Spline(vec![
                        (0, Se3::from_translation([0.0, 1.0, 2.5])),
                        (
                            FLICKS_PER_SECOND / 3,
                            Se3::from_translation([0.5, 1.1, 2.3]),
                        ),
                        (
                            (2 * FLICKS_PER_SECOND) / 3,
                            Se3::from_translation([1.0, 1.2, 2.1]),
                        ),
                        (FLICKS_PER_SECOND, Se3::from_translation([1.5, 1.3, 1.9])),
                    ]),
                    interpolation: Interp::Se3LieSpline,
                    origin: AnnotationOrigin::UserControl,
                    tags: BTreeMap::new(),
                },
            ],
        }));

        let mut env = SimEnv::from_world("post_daw_world", &world, 1.0, 0).expect("SimEnv");
        let mic_pose_0 = env.resolved_mic_poses()[0];
        let mut max_cello_rms = 0.0f64;
        let mut max_moog_rms = 0.0f64;
        for _ in 0..8 {
            env.step(&EnvAction::default()).expect("step");
            if let Some(mp) = env.multiphysics.as_ref() {
                max_cello_rms = max_cello_rms.max(mp.acoustic_bodies[0].domain.last_rms);
                max_moog_rms = max_moog_rms.max(mp.analog_circuits[0].domain.last_rms);
            }
        }
        // 1. All 5 domains responded to the single Flicks ControlAnnotation timeline:
        assert!(
            env.articulation.q[0].abs() > 0.05,
            "Articulation must move under joint_torque annotation, got q={:?}",
            env.articulation.q
        );
        assert!(
            max_cello_rms > 1e-4,
            "AcousticBody must radiate 5-Atom audio, got rms={max_cello_rms}"
        );
        assert!(
            max_moog_rms > 1e-4,
            "AnalogCircuit must produce nonlinear output, got rms={max_moog_rms}"
        );
        let chip_temp = env.multiphysics.as_ref().unwrap().chip_fields[0]
            .domain
            .last_metrics
            .peak_temp_k;
        assert!(
            chip_temp > 293.0,
            "ChipCochainField must heat under vdd_pulse annotation, got T={chip_temp}"
        );
        let cam_pose = env.resolved_camera_poses()[0];
        assert!(
            cam_pose.trans[0] > 0.15,
            "Camera must follow SE(3) Lie spline annotation, got {:?}",
            cam_pose.trans
        );

        // 2. Mounted AcousticMic pose tracks the moving robot shoulder link!
        let mic_pose_8 = env.resolved_mic_poses()[0];
        let mic_disp = crate::env::len3(sub3(mic_pose_8.trans, mic_pose_0.trans));
        assert!(
            mic_disp > 0.02,
            "mounted AcousticMic must move with robot link, disp={mic_disp}"
        );

        // 3. Moving AcousticMic left vs right of the sounding AcousticBody flips stereo pan!
        env.spec.sensors.acoustic_mics[0].mount_link = None;
        env.spec.sensors.acoustic_mics[0].pose = Se3::from_translation([0.0, 0.6, 0.5]); // body at x=+1.2 => RIGHT!
        let audio_right = env.render_spatial_audio(0, 48_000, 400, None).unwrap();
        let (l_r, r_r) = stereo_rms(&audio_right.interleaved_f32);
        env.spec.sensors.acoustic_mics[0].pose = Se3::from_translation([2.4, 0.6, 0.5]); // body at x=+1.2 => LEFT!
        let audio_left = env.render_spatial_audio(0, 48_000, 400, None).unwrap();
        let (l_l, r_l) = stereo_rms(&audio_left.interleaved_f32);
        assert!(
            r_r > l_r * 1.15 && l_l > r_l * 1.15,
            "moving AcousticMic must flip stereo pan: body-right=({l_r:.5},{r_r:.5}), body-left=({l_l:.5},{r_l:.5})"
        );

        // 4. SimEnv::render_foley_wav() uses 5-Atom engine and produces valid non-silent WAV!
        let wav = env.render_foley_wav().expect("5-Atom render_foley_wav");
        assert!(wav.len() > 44 && &wav[0..4] == b"RIFF");
        let max_pcm = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b).unsigned_abs())
            .max()
            .unwrap_or(0);
        assert!(
            max_pcm > 10,
            "5-Atom render_foley_wav must be audible, max_pcm={max_pcm}"
        );

        // 5. Auto-recorded AnnotationTable captured physical impacts & acoustic peaks in Flicks!
        let table = env.recorded_annotations().expect("AnnotationTable");
        assert!(
            table
                .records
                .iter()
                .any(|r| r.origin == AnnotationOrigin::AutoRecordedEvent && r.port == "impact"),
            "AnnotationTable must auto-record rigid body impact"
        );
        assert!(
            table
                .records
                .iter()
                .any(|r| r.origin == AnnotationOrigin::AutoRecordedEvent
                    && r.port == "acoustic_peak"),
            "AnnotationTable must auto-record AcousticBody energy peak"
        );
        let json_val: serde_json::Value =
            serde_json::from_str(&table.to_json()).expect("valid JSON export");
        assert!(json_val.as_array().unwrap().len() >= 2);
    }

    fn stereo_rms(interleaved: &[f32]) -> (f64, f64) {
        let mut sl = 0.0f64;
        let mut sr = 0.0f64;
        let mut n = 0usize;
        for ch in interleaved.as_chunks::<2>().0 {
            sl += f64::from(ch[0]) * f64::from(ch[0]);
            sr += f64::from(ch[1]) * f64::from(ch[1]);
            n += 1;
        }
        let d = n.max(1) as f64;
        ((sl / d).sqrt(), (sr / d).sqrt())
    }

    #[test]
    fn chip_cochain_field_renders_into_scene_soup_with_thermal_color_shift() {
        use gauge_model::time::FLICKS_PER_SECOND;
        use gauge_model::world::{
            AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ControlAnnotation,
        };
        let mut world = World::metric_y_up();
        world.fps = Some(30.0);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, 0.0, 0.0],
            ground_y: None,
            substeps: 2,
            domains: vec![PhysicsDomainSpec::ChipCochainField {
                id: "soc_die".to_owned(),
                axiom_mask: gauge_sim::accel::AxiomMask::CHIP_PDE.0,
                dims: [4, 4, 2],
                voxel_size: 1e-4,
                origin: [-0.0002, 0.2, -0.0001],
            }],
            annotations: vec![ControlAnnotation {
                id: "vdd_heat".to_owned(),
                domain: "soc_die".to_owned(),
                port: "vdd_pulse".to_owned(),
                t_flicks: 0,
                duration_flicks: Some(FLICKS_PER_SECOND),
                value: AnnotationValue::Scalar(10.0),
                interpolation: AnnotationInterpolation::StepZoh,
                origin: AnnotationOrigin::UserControl,
                tags: Default::default(),
            }],
            ..Default::default()
        }));

        let mut env = SimEnv::from_world("chip_optical", &world, 1.0, 0).expect("SimEnv");
        let soup0 = env.build_scene_soup().expect("initial soup");
        let mean_red = |soup: &crate::env::SceneMeshSoup| -> f32 {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for (&eid, col) in soup.tri_entity_ids.iter().zip(&soup.tri_colors) {
                if eid == 8500 {
                    sum += col[0];
                    cnt += 1;
                }
            }
            assert!(
                cnt > 0,
                "ChipCochainField triangles (eid=8500) must be present in soup"
            );
            sum / cnt as f32
        };
        let r0 = mean_red(&soup0);

        for _ in 0..4 {
            env.step(&EnvAction::default()).expect("step chip");
        }
        let soup1 = env.build_scene_soup().expect("heated soup");
        let r1 = mean_red(&soup1);
        assert!(
            r1 > r0 + 1e-4,
            "Joule-heated ChipCochainField must shift thermal RGB radiance in SceneMeshSoup: r0={r0:.4}, r1={r1:.4}"
        );
    }

    #[test]
    fn p0_ground_none_plane_materials_and_glint_session_isolation() {
        // 1. ground_y == None with NO static plane must let a falling sphere pass below y = 0.
        let mut world_no_floor = World::metric_y_up();
        world_no_floor.fps = Some(30.0);
        world_no_floor.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: None,
            substeps: 2,
            domains: vec![PhysicsDomainSpec::RigidBody {
                id: "free_ball".to_owned(),
                pose: Se3::from_translation([0.0, 0.2, 0.0]),
                linear_vel: [0.0; 3],
                angular_vel: [0.0; 3],
                mass: 1.0,
                restitution: 0.0,
                friction: 0.5,
                collider: ColliderDecl::Sphere { radius: 0.1 },
                color: [0.8, 0.3, 0.2],
                is_static: false,
            }],
            ..Default::default()
        }));
        let mut env_free = SimEnv::from_world("no_floor", &world_no_floor, 1.0, 0).unwrap();
        assert!(!env_free.spec.ground_y.is_finite());
        for _ in 0..15 {
            env_free.step(&EnvAction::default()).unwrap();
        }
        assert!(
            env_free.props[0].pose.trans[1] < -0.5,
            "ball with ground_y=None must fall freely below y=0, got y={}",
            env_free.props[0].pose.trans[1]
        );

        // 2. PlaneColliderSpec friction & restitution must be honored in XPBD contact resolution.
        let run_with_plane_friction = |plane_mu: f64| -> f64 {
            let mut w = World::metric_y_up();
            w.fps = Some(60.0);
            w.physics = Some(Box::new(PhysicsSystem {
                gravity: [0.0, -9.81, 0.0],
                ground_y: Some(-10.0),
                substeps: 4,
                domains: vec![
                    PhysicsDomainSpec::RigidBody {
                        id: "ramp".to_owned(),
                        pose: Se3::IDENTITY,
                        linear_vel: [0.0; 3],
                        angular_vel: [0.0; 3],
                        mass: 0.0,
                        restitution: 0.0,
                        friction: plane_mu,
                        collider: ColliderDecl::Plane {
                            normal: [0.0, 1.0, 0.0],
                            offset: 0.0,
                        },
                        color: [0.5; 3],
                        is_static: true,
                    },
                    PhysicsDomainSpec::RigidBody {
                        id: "slider".to_owned(),
                        pose: Se3::from_translation([0.0, 0.1, 0.0]),
                        linear_vel: [4.0, 0.0, 0.0],
                        angular_vel: [0.0; 3],
                        mass: 1.0,
                        restitution: 0.0,
                        friction: 0.8,
                        collider: ColliderDecl::Box {
                            half_extents: [0.1, 0.1, 0.1],
                        },
                        color: [0.2, 0.6, 0.9],
                        is_static: false,
                    },
                ],
                ..Default::default()
            }));
            let mut env = SimEnv::from_world("plane_mu", &w, 1.0, 0).unwrap();
            for _ in 0..20 {
                env.step(&EnvAction::default()).unwrap();
            }
            env.props[0].pose.trans[0]
        };
        let x_ice = run_with_plane_friction(0.0);
        let x_rubber = run_with_plane_friction(1.2);
        assert!(
            x_ice > x_rubber + 0.05,
            "zero-friction plane must let slider travel further than high-friction plane: x_ice={x_ice:.4}, x_rubber={x_rubber:.4}"
        );

        // 3. Per-env GLINT session token must be distinct across Clone and reset().
        let id0 = env_free.glint_session.id();
        let cloned = env_free.clone();
        assert_ne!(id0, cloned.glint_session.id());
        env_free.reset(1, None).unwrap();
        assert_ne!(id0, env_free.glint_session.id());
    }

    #[test]
    fn unified_layer_p_visual_mesh_lights_media_sources_and_annotations_lower_into_env() {
        use gauge_model::time::FLICKS_PER_SECOND;
        use gauge_model::world::{
            AnnotationInterpolation, AnnotationOrigin, AnnotationValue, BezierAnnotationKey,
            ControlAnnotation, LightDecl, LightKind, MediaSourceDecl, MediaSourceKind,
        };
        use std::collections::BTreeMap;

        let mut world = World::metric_y_up();
        let box_g = gauge_model::GeoGraphSpec::parse_json(
            r#"{"nodes":[{"id":"b","op":"seed_box","size":[0.6,0.4,0.2],"divs":[1,1,1]}]}"#,
        )
        .unwrap();
        world
            .add_visual_mesh(
                "plinth",
                Se3::from_translation([0.0, 0.2, -1.0]),
                None,
                Some(box_g),
                false,
            )
            .add_light(LightDecl {
                id: "sun".into(),
                kind: LightKind::Directional,
                pose: Se3::from_translation([0.0, 6.0, 3.0]),
                color_rgb: [1.0, 0.9, 0.8],
                intensity: 2.0,
                radius_m: None,
                spot_cone_deg: None,
                shadow: true,
                environment_path: None,
                ..Default::default()
            })
            .add_light(LightDecl {
                id: "sky".into(),
                kind: LightKind::EnvironmentIbl,
                pose: Se3::IDENTITY,
                color_rgb: [0.2, 0.3, 0.4],
                intensity: 0.5,
                radius_m: None,
                spot_cone_deg: None,
                shadow: false,
                environment_path: None,
                ..Default::default()
            })
            .add_media_source(MediaSourceDecl {
                id: "pa_speaker".into(),
                kind: MediaSourceKind::AcousticTransducer,
                media_path: "audio/voice.wav".into(),
                pose: Se3::from_translation([1.0, 1.2, -0.5]),
                size_m: [0.3, 0.5],
                start_flicks: 0,
                rate_scale: 1.0,
                gain_db: 0.0,
                ..MediaSourceDecl::default()
            })
            .annotate(ControlAnnotation {
                id: "fade".into(),
                domain: "sun".into(),
                port: "intensity".into(),
                t_flicks: 0,
                duration_flicks: Some(FLICKS_PER_SECOND),
                value: AnnotationValue::BezierCurve(vec![
                    BezierAnnotationKey {
                        t_flicks: 0,
                        values: vec![0.0],
                        out_tangent: [0.42, 0.0],
                        in_tangent: [0.0, 0.0],
                    },
                    BezierAnnotationKey {
                        t_flicks: FLICKS_PER_SECOND,
                        values: vec![2.0],
                        out_tangent: [1.0, 1.0],
                        in_tangent: [0.58, 1.0],
                    },
                ]),
                interpolation: AnnotationInterpolation::Bezier,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            })
            .annotate(ControlAnnotation {
                id: "tint".into(),
                domain: "sun".into(),
                port: "color".into(),
                t_flicks: 0,
                duration_flicks: None,
                value: AnnotationValue::Color([0.9, 0.8, 0.7, 1.0]),
                interpolation: AnnotationInterpolation::MinimumJerk,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            });

        let spec = EnvSpec::from_world("unified_p", &world, 1.0);
        assert_eq!(spec.props.len(), 1);
        assert_eq!(spec.props[0].name, "plinth");
        assert!((spec.light_color[0] - 2.0).abs() < 1e-9);
        assert!((spec.ambient[2] - 0.2).abs() < 1e-9);
        assert!(spec.record_foley);
        assert!(spec.acoustic_emitters.iter().any(|e| e.id == "pa_speaker"));

        // Verify EnvSpec JSON serde roundtrip preserves BezierCurve, Color, Bezier, MinimumJerk.
        let json = serde_json::to_string(&spec).expect("serialize EnvSpec");
        let rt: EnvSpec = serde_json::from_str(&json).expect("deserialize EnvSpec");
        assert_eq!(rt.annotations, spec.annotations);
    }

    #[test]
    fn camera_static_roll_and_animated_se3_pose_preserve_gltf_to_opencv_basis() {
        use gauge_geom::lie::{Quat, Se3};
        use gauge_model::time::FLICKS_PER_SECOND;
        use gauge_model::world::{
            AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ColliderDecl,
            ControlAnnotation, PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind,
            SpatialFrame, World,
        };
        use std::collections::BTreeMap;

        let roll_45 = Quat::from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_4);
        let roll_90 = Quat::from_axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2);
        let static_gl = Se3::new(roll_45, [0.0, 1.0, 3.0]);
        let anim_gl = Se3::new(roll_90, [1.5, 1.0, 3.0]);

        let phys = PhysicsSystem {
            gravity: [0.0, -9.81, 0.0],
            ground_y: None,
            substeps: 2,
            domains: vec![PhysicsDomainSpec::RigidBody {
                id: "falling_cube".into(),
                collider: ColliderDecl::Box {
                    half_extents: [0.2, 0.2, 0.2],
                },
                mass: 1.0,
                pose: Se3::from_translation([0.0, 2.0, 0.0]),
                linear_vel: [0.0; 3],
                angular_vel: [0.0; 3],
                friction: 0.5,
                restitution: 0.2,
                color: [0.8, 0.3, 0.2],
                is_static: false,
            }],
            sensors: vec![SensorDecl {
                id: "cam0".into(),
                kind: SensorKind::Camera,
                pose: static_gl,
                mount_domain: None,
                width: Some(32),
                height: Some(24),
                fov_y_deg: Some(50.0),
                toric: None,
            }],
            annotations: vec![ControlAnnotation {
                id: "cam_roll_move".into(),
                domain: "cam0".into(),
                port: "se3_pose".into(),
                t_flicks: FLICKS_PER_SECOND / 2,
                duration_flicks: Some(FLICKS_PER_SECOND),
                value: AnnotationValue::Se3Spline(vec![
                    (0, static_gl),
                    (FLICKS_PER_SECOND / 2, anim_gl),
                ]),
                interpolation: AnnotationInterpolation::StepZoh,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            }],
            ..Default::default()
        };
        let world = World {
            frame: SpatialFrame::MetricYUp,
            fps: Some(24.0),
            seconds: Some(1.0),
            physics: Some(Box::new(phys)),
            ..Default::default()
        };

        let mut env = SimEnv::from_world("cam_roll_test", &world, 1.0, 0).expect("SimEnv");
        // At t = 0, static camera preserves 45° glTF roll in OpenCV camera basis (+X right, +Y down, +Z forward).
        let p0 = env.resolved_camera_poses()[0];
        let expected_p0 = crate::env::gl_pose_to_opencv_cam(static_gl);
        let right0 = p0.rot.rotate_vec([1.0, 0.0, 0.0]);
        let exp_right0 = expected_p0.rot.rotate_vec([1.0, 0.0, 0.0]);
        assert!(
            (right0[0] - exp_right0[0]).abs() < 1e-6
                && (right0[1] - exp_right0[1]).abs() < 1e-6
                && right0[1].abs() > 0.5,
            "static roll must be preserved in resolved_camera_poses: got {right0:?}, expected {exp_right0:?}"
        );

        // Step past t = 0.5s: animated se3_pose uses the exact same glTF->OpenCV basis conversion,
        // and prop_world_poses() reflects the falling dynamic RigidBody.
        for _ in 0..14 {
            let _ = env.step(&EnvAction::default()).unwrap();
        }
        let p1 = env.resolved_camera_poses()[0];
        let expected_p1 = crate::env::gl_pose_to_opencv_cam(anim_gl);
        let right1 = p1.rot.rotate_vec([1.0, 0.0, 0.0]);
        let exp_right1 = expected_p1.rot.rotate_vec([1.0, 0.0, 0.0]);
        assert!(
            (p1.trans[0] - 1.5).abs() < 1e-6
                && (right1[0] - exp_right1[0]).abs() < 1e-6
                && (right1[1] - exp_right1[1]).abs() < 1e-6,
            "animated se3_pose must match gl_pose_to_opencv_cam: got pos={:?} right={right1:?}, exp right={exp_right1:?}",
            p1.trans
        );
        let props = env.prop_world_poses();
        let (cur_cube, prev_cube) = props["falling_cube"];
        assert!(
            cur_cube.trans[1] < 1.5 && cur_cube.trans[1] < prev_cube.trans[1],
            "prop_world_poses must track live & previous falling RigidBody poses: cur={:?} prev={:?}",
            cur_cube.trans,
            prev_cube.trans
        );
    }
}
