//! Integration test for Stage 3 (`CompiledWorldsheet <-> SimEnv` visual, volume, AOV,
//! WorldArena, and 48 kHz acoustic/foley bridge).

use std::sync::Arc;

use kerf_audio::{Library, Mixer};
use kerf_compose::{CompiledWorldsheet, ComposeOptions, Compositor, Pass};
use kerf_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
use kerf_geom::lie::Se3;
use kerf_model::world::{
    ColliderDecl, DiracCouplingKind, DiracPortDecl, EmitterDecl, EmitterKind, MpmMaterialDecl,
    PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind, SpatialFrame, World,
};
use kerf_model::{Catalog, Project, Time};
use kerf_world::env::{EnvAction, SimEnv};

struct SilentLibrary;
impl Library for SilentLibrary {
    fn open(&self, _path: &str) -> Option<Box<dyn kerf_audio::Reader>> {
        None
    }
}

const MINI_ARM_URDF: &str = r#"<?xml version="1.0"?>
<robot name="mini_arm">
  <link name="base">
    <inertial><mass value="4.0"/><inertia ixx="0.08" ixy="0" ixz="0" iyy="0.08" iyz="0" izz="0.08"/></inertial>
    <visual><geometry><box size="0.2 0.15 0.2"/></geometry></visual>
  </link>
  <link name="arm_link">
    <inertial><origin xyz="0.2 0 0"/><mass value="1.0"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="0.03"/></inertial>
    <visual><origin xyz="0.2 0 0"/><geometry><box size="0.4 0.08 0.08"/></geometry></visual>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/>
    <child link="arm_link"/>
    <origin xyz="0 0.12 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.5" upper="1.5" effort="40" velocity="4"/>
  </joint>
</robot>"#;

fn build_unified_metric_project() -> (Project, World) {
    let mpm_box = GeoGraphSpec {
        nodes: vec![GeoNode {
            id: "seed".to_owned(),
            op: GeoOp::SeedBox {
                size: [0.18, 0.18, 0.18],
                divs: [1, 1, 1],
            },
        }],
        output: "seed".to_owned(),
    };

    let mut world = World::metric_y_up();
    world.fps = Some(24.0);
    world.seconds = Some(1.0);
    world.physics = Some(Box::new(PhysicsSystem {
        gravity: [0.0, -9.81, 0.0],
        ground_y: Some(0.0),
        substeps: 4,
        domains: vec![
            // Dynamic falling metal ball that hits the floor and produces audible foley impact.
            PhysicsDomainSpec::RigidBody {
                id: "hero_ball".to_owned(),
                pose: Se3::from_translation([0.0, 0.75, 0.0]),
                linear_vel: [0.0, -1.5, 0.0],
                angular_vel: [0.0; 3],
                mass: 2.5,
                restitution: 0.55,
                friction: 0.4,
                collider: ColliderDecl::Sphere { radius: 0.14 },
                color: [0.92, 0.28, 0.18],
                is_static: false,
            },
            // Static obstacle box (must NOT be skipped or fall under gravity).
            PhysicsDomainSpec::RigidBody {
                id: "pedestal".to_owned(),
                pose: Se3::from_translation([0.65, 0.25, -0.2]),
                linear_vel: [0.0; 3],
                angular_vel: [0.0; 3],
                mass: 0.0,
                restitution: 0.2,
                friction: 0.7,
                collider: ColliderDecl::Box {
                    half_extents: [0.22, 0.25, 0.22],
                },
                color: [0.45, 0.52, 0.62],
                is_static: true,
            },
            // Articulated robot arm.
            PhysicsDomainSpec::Articulation {
                id: "arm".to_owned(),
                urdf_xml: Some(MINI_ARM_URDF.to_owned()),
                base_pose: Se3::from_translation([-0.6, 0.08, -0.15]),
                initial_q: vec![0.35],
                use_hydroelastic: false,
                enable_self_collision: false,
                hydroelastic_modulus: None,
            },
            // Coupled MPM liquid blob.
            PhysicsDomainSpec::Mpm {
                id: "coffee".to_owned(),
                graph: mpm_box,
                material: MpmMaterialDecl::Liquid {
                    bulk_modulus: 250.0,
                    gamma: 3.0,
                    viscosity: 0.04,
                },
                dims: [8, 8, 8],
                voxel_size: 0.1,
                origin: [-0.4, 0.0, -0.4],
                density: 1000.0,
                field_wrangle: None,
                particle_spacing: None,
                initial_velocity: [0.0; 3],
                integrator: kerf_model::world::MpmIntegratorDecl::ExplicitApic,
                flip_ratio: 0.0,
                boundary_friction: None,
                cfl: None,
            },
            // Coupled Eulerian smoke plume.
            PhysicsDomainSpec::Fluid {
                id: "plume".to_owned(),
                dims: [8, 8, 8],
                voxel_size: 0.12,
                origin: [-0.48, 0.0, -0.48],
                buoyancy_beta: 1.5,
                vorticity_confinement: 0.2,
                field_wrangle: None,
                advection: kerf_model::world::FluidAdvectionDecl::MacCormack,
                turbulence: kerf_model::world::FluidTurbulenceDecl::LegacyVorticity,
                open_top: true,
                use_mgpcg: true,
                density_dissipation: None,
                temperature_cooling: None,
            },
            // Acoustic cavity for 5-Atom / room coupling.
            PhysicsDomainSpec::AcousticCavity {
                id: "room".to_owned(),
                dims: [8, 8, 8],
                voxel_size: 0.3,
                origin: [-1.2, 0.0, -1.2],
                speed_of_sound: 343.0,
                air_density: 1.225,
            },
        ],
        ports: vec![DiracPortDecl {
            id: "ball_sound".to_owned(),
            endpoint_a: "hero_ball".to_owned(),
            endpoint_b: "room".to_owned(),
            kind: DiracCouplingKind::VibroAcoustic,
            z0_impedance: 415.0,
            multirate_substeps: Some(200),
        }],
        sensors: vec![
            SensorDecl {
                id: "cam0".to_owned(),
                kind: SensorKind::Camera,
                pose: Se3::from_translation([0.0, 0.65, 2.2]),
                mount_domain: None,
                width: Some(160),
                height: Some(90),
                fov_y_deg: Some(48.0),
            },
            SensorDecl {
                id: "wrist_ft".to_owned(),
                kind: SensorKind::ForceTorque,
                pose: Se3::IDENTITY,
                mount_domain: Some("shoulder".to_owned()),
                width: None,
                height: None,
                fov_y_deg: None,
            },
            SensorDecl {
                id: "top_lidar".to_owned(),
                kind: SensorKind::Lidar,
                pose: Se3::from_translation([0.0, 1.0, 1.5]),
                mount_domain: None,
                width: Some(16),
                height: Some(4),
                fov_y_deg: Some(90.0),
            },
            SensorDecl {
                id: "base_imu".to_owned(),
                kind: SensorKind::Imu,
                pose: Se3::IDENTITY,
                mount_domain: Some("base".to_owned()),
                width: None,
                height: None,
                fov_y_deg: None,
            },
            SensorDecl {
                id: "room_mic".to_owned(),
                kind: SensorKind::AcousticMic,
                pose: Se3::from_translation([0.0, 0.7, 1.8]),
                mount_domain: None,
                width: None,
                height: None,
                fov_y_deg: None,
            },
        ],
        emitters: vec![
            EmitterDecl {
                id: "smoke_src".to_owned(),
                kind: EmitterKind::FluidSmoke,
                position: [0.0, 0.25, 0.0],
                velocity: [0.0, 0.9, 0.0],
                intensity: 8.0,
                radius: Some(0.14),
                freq_hz: None,
            },
            EmitterDecl {
                id: "hum".to_owned(),
                kind: EmitterKind::AcousticSource,
                position: [-0.4, 0.5, -0.2],
                velocity: [0.0; 3],
                intensity: 0.85,
                radius: None,
                freq_hz: Some(220.0),
            },
        ],
    }));

    let doc_src = r#"kerf 1

project name="UnifiedMetricWorld"

sequence main rate=24 size=160x90 audio=48000
  track a1 audio
    clip foley_live gen=audio.foley@1 at=0s dur=1s
      set events="physics"
      set material=metal
"#;
    let mut project = kerf_lang::parse_document(doc_src, Catalog::builtin())
        .expect("parse unified metric project")
        .project;
    project.sequences[0].world = Some(world.clone());
    // Verify lossless `.kerf` print + parse round-trip of the full PhysicsSystem!
    let printed = kerf_lang::print_document(
        &project,
        Catalog::builtin(),
        kerf_lang::PrintOptions::default(),
    );
    let reparsed = kerf_lang::parse_document(&printed, Catalog::builtin())
        .expect("reparse printed MetricYUp PhysicsSystem project")
        .project;
    (reparsed, world)
}

#[test]
fn single_metric_world_renders_visuals_aovs_arena_and_48khz_audio_matching_simenv() {
    let (project, world) = build_unified_metric_project();
    let ws = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
        .expect("compile unified metric worldsheet");

    // 1. Verify runtime spatial frame and full sensor lowering on EnvSpec.
    let rt = ws.world_runtime().expect("world runtime");
    assert_eq!(rt.frame, SpatialFrame::MetricYUp);
    let spec = rt.env_spec().expect("lowered env_spec");
    assert_eq!(
        spec.props.len(),
        2,
        "both dynamic ball and static pedestal must lower"
    );
    assert_eq!(
        spec.props[1].mass, 0.0,
        "static pedestal must have mass=0.0"
    );
    assert_eq!(spec.sensors.force_torque.len(), 1);
    assert_eq!(spec.sensors.lidars.len(), 1);
    assert_eq!(spec.sensors.imus.len(), 1);
    assert!(spec.record_foley);

    // 2. Render Picture, Depth, Normals, Ids passes via Compositor::from_worldsheet.
    let opts = ComposeOptions {
        sequence: Some("main".to_owned()),
        ..ComposeOptions::default()
    };
    let comp = Compositor::from_worldsheet(&ws, &opts).expect("picture compositor");
    let t0 = Time::ZERO;
    let t_mid = Time::from_seconds(0.5).unwrap(); // tick 12 at 24 fps
    let t_late = Time::from_seconds(0.75).unwrap(); // tick 18

    let frame0 = comp.frame(t0, 1.0);
    let frame_mid = comp.frame(t_mid, 1.0);
    let _frame_late = comp.frame(t_late, 1.0);
    // Random backward scrub to t_mid must be bit-identical to forward playback!
    let frame_mid_scrub = comp.frame(t_mid, 1.0);

    assert_eq!(frame0.width, 160);
    assert_eq!(frame0.height, 90);
    assert_eq!(
        frame_mid.rgba, frame_mid_scrub.rgba,
        "checkpointed random scrub must be bit-identical to sequential playback"
    );
    assert_ne!(
        frame0.rgba, frame_mid.rgba,
        "rendered pixels must evolve over time as rigid body falls and fluid/MPM advance"
    );

    let depth_comp = Compositor::from_worldsheet(
        &ws,
        &ComposeOptions {
            pass: Pass::Depth,
            ..opts.clone()
        },
    )
    .expect("depth compositor");
    let depth_frame = depth_comp.frame(t_mid, 1.0);
    assert!(
        depth_frame.rgba.iter().step_by(4).any(|&r| r > 0),
        "depth pass must contain non-empty SimEnv surfaces"
    );

    let ids_comp = Compositor::from_worldsheet(
        &ws,
        &ComposeOptions {
            pass: Pass::Ids,
            ..opts.clone()
        },
    )
    .expect("ids compositor");
    let ids_frame = ids_comp.frame(t_mid, 1.0);
    assert!(
        ids_frame.rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 0),
        "ids pass must draw SimEnv entities"
    );

    // Lossless visibility AOVs must include SimEnv triangles.
    let mesh_aovs = comp.mesh_aovs(t_mid, 1.0);
    assert_eq!(mesh_aovs.pixels.w, 160);
    assert_eq!(mesh_aovs.pixels.h, 90);
    let hit_pixels = (0..(160 * 90))
        .filter(|&i| mesh_aovs.pixels.at(i % 160, i / 160).triangle.is_some())
        .count();
    assert!(
        hit_pixels > 50,
        "mesh_aovs must rasterize SimEnv geometry (got {hit_pixels} hit pixels)"
    );

    // 3. Verify CompiledWorldsheet::physics_arena_at matches direct SimEnv::step positions!
    let mut direct_env = SimEnv::from_world("main", &world, 1.0, 0).expect("direct SimEnv");
    for _ in 0..12 {
        direct_env
            .step(&EnvAction { values: Vec::new() })
            .expect("step direct SimEnv");
    }
    let arena = ws
        .physics_arena_at(t_mid)
        .expect("WorldArena snapshot from CompiledWorldsheet");
    // Static pedestal must stay fixed at its initial position [0.65, 0.25, -0.2].
    let ped = direct_env.props[1].pose.trans;
    assert!(
        (ped[0] - 0.65).abs() < 1e-6 && (ped[1] - 0.25).abs() < 1e-6 && (ped[2] + 0.2).abs() < 1e-6,
        "static pedestal moved unexpectedly: {ped:?}"
    );
    // Dynamic hero_ball position in WorldArena must match direct SimEnv::step!
    let ball_env = direct_env.props[0].pose.trans;
    assert!(
        arena.bodies.pos_inv_mass.iter().any(|p| {
            (f64::from(p[0]) - ball_env[0]).abs() < 1e-4
                && (f64::from(p[1]) - ball_env[1]).abs() < 1e-4
                && (f64::from(p[2]) - ball_env[2]).abs() < 1e-4
        }),
        "CompiledWorldsheet WorldArena body poses must match direct SimEnv::step ({ball_env:?})"
    );

    // 4. Verify 48 kHz stereo audio/foley mix is synthesized from the same SimEnv trajectory.
    let prog = ws.sound().expect("unified sound program");
    let mut mixer = Mixer::new(prog, Arc::new(SilentLibrary), 0);
    let mut pcm = vec![0.0f32; 48_000 * 2];
    mixer.pull(&mut pcm);
    let peak = pcm.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    assert!(
        peak > 1e-3,
        "expected audible 48 kHz foley audio from unified SimEnv worldsheet, got peak={peak}"
    );
}
