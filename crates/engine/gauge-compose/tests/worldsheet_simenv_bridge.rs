//! Integration test for Stage 3 (`CompiledWorldsheet <-> SimEnv` visual, volume, AOV,
//! WorldArena, and 48 kHz acoustic/foley bridge).

use std::sync::Arc;

use gauge_audio::{Library, Mixer};
use gauge_compose::{CompiledWorldsheet, ComposeOptions, Compositor, Pass};
use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
use gauge_geom::lie::Se3;
use gauge_model::world::{
    ColliderDecl, DiracCouplingKind, DiracPortDecl, EmitterDecl, EmitterKind, MpmMaterialDecl,
    PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind, SpatialFrame, World,
};
use gauge_model::{Catalog, Project, Time};
use gauge_world::env::{EnvAction, SimEnv};

struct SilentLibrary;
impl Library for SilentLibrary {
    fn open(&self, _path: &str) -> Option<Box<dyn gauge_audio::Reader>> {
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
                integrator: gauge_model::world::MpmIntegratorDecl::ExplicitApic,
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
                advection: gauge_model::world::FluidAdvectionDecl::MacCormack,
                turbulence: gauge_model::world::FluidTurbulenceDecl::LegacyVorticity,
                open_top: true,
                use_mgpcg: true,
                density_dissipation: None,
                temperature_cooling: None,
                multiphase: None,
            },
            // Acoustic cavity for 5-Atom / room coupling.
            PhysicsDomainSpec::AcousticCavity {
                id: "room".to_owned(),
                dims: [8, 8, 8],
                voxel_size: 0.3,
                origin: [-1.2, 0.0, -1.2],
                speed_of_sound: 343.0,
                air_density: 1.225,
                absorption: None,
                material: None,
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
                toric: None,
            },
            SensorDecl {
                id: "wrist_ft".to_owned(),
                kind: SensorKind::ForceTorque,
                pose: Se3::IDENTITY,
                mount_domain: Some("shoulder".to_owned()),
                width: None,
                height: None,
                fov_y_deg: None,
                toric: None,
            },
            SensorDecl {
                id: "top_lidar".to_owned(),
                kind: SensorKind::Lidar,
                pose: Se3::from_translation([0.0, 1.0, 1.5]),
                mount_domain: None,
                width: Some(16),
                height: Some(4),
                fov_y_deg: Some(90.0),
                toric: None,
            },
            SensorDecl {
                id: "base_imu".to_owned(),
                kind: SensorKind::Imu,
                pose: Se3::IDENTITY,
                mount_domain: Some("base".to_owned()),
                width: None,
                height: None,
                fov_y_deg: None,
                toric: None,
            },
            SensorDecl {
                id: "room_mic".to_owned(),
                kind: SensorKind::AcousticMic,
                pose: Se3::from_translation([0.0, 0.7, 1.8]),
                mount_domain: None,
                width: None,
                height: None,
                fov_y_deg: None,
                toric: None,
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
        annotations: Vec::new(),
        lights: Vec::new(),
        media_sources: Vec::new(),
    }));

    let doc_src = r#"gauge 1

project name="UnifiedMetricWorld"

sequence main rate=24 size=160x90 audio=48000
  track a1 audio
    clip foley_live gen=audio.foley@1 at=0s dur=1s
      set events="physics"
      set material=metal
"#;
    let mut project = gauge_lang::parse_document(doc_src, Catalog::builtin())
        .expect("parse unified metric project")
        .project;
    project.sequences[0].world = Some(world.clone());
    // Verify lossless `.gauge` print + parse round-trip of the full PhysicsSystem!
    let printed = gauge_lang::print_document(
        &project,
        Catalog::builtin(),
        gauge_lang::PrintOptions::default(),
    );
    let reparsed = gauge_lang::parse_document(&printed, Catalog::builtin())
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
    let mut mixer = Mixer::new(&prog, Arc::new(SilentLibrary), 0);
    let mut pcm = vec![0.0f32; 48_000 * 2];
    mixer.pull(&mut pcm);
    let peak = pcm.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    assert!(
        peak > 1e-3,
        "expected audible 48 kHz foley audio from unified SimEnv worldsheet, got peak={peak}"
    );
}

#[test]
fn sheaf_single_runtime_ptr_eq_and_step_physics_env_visibility() {
    let (project, _) = build_unified_metric_project();
    let ws = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
        .expect("compile worldsheet");
    let opts = ComposeOptions {
        sequence: Some("main".to_owned()),
        ..ComposeOptions::default()
    };
    let comp = Compositor::from_worldsheet(&ws, &opts).expect("compositor");
    let rt = ws.world_runtime().expect("world runtime");

    // Pointer identity across CompiledWorldsheet, WorldRuntime, and Compositor.
    let ws_ptr = ws.env_cache_ptr().expect("ws env_cache_ptr");
    assert_eq!(rt.env_cache_ptr(), Some(ws_ptr));
    assert_eq!(comp.env_cache_ptr(), Some(ws_ptr));

    // Mutate via step_physics_env (applying non-zero joint action on the URDF arm) and verify
    // the exact stepped SimEnv state is immediately visible to Compositor::frame and physics_arena_at.
    let action = EnvAction { values: vec![1.2] };
    for _ in 0..6 {
        let res = ws
            .step_physics_env(&action)
            .expect("step shared SimEnv via CompiledWorldsheet");
        assert!(res.obs.time_sec > 0.0);
    }
    let (tick, t_stepped) = rt.physics_tick_and_time().expect("stepped tick");
    assert_eq!(tick, 6);
    let stepped_ball_y = rt
        .with_physics_env(|env| env.props[0].pose.trans[1])
        .expect("ball y from shared SimEnv");
    let stepped_arm_q = rt
        .with_physics_env(|env| env.articulation.q[0])
        .expect("arm q from shared SimEnv");
    let arena = ws
        .physics_arena_at(t_stepped)
        .expect("WorldArena at stepped tick");
    assert!(
        arena
            .bodies
            .pos_inv_mass
            .iter()
            .any(|p| (f64::from(p[1]) - stepped_ball_y).abs() < 1e-4),
        "WorldArena must see the exact stepped body y={stepped_ball_y}"
    );
    let frame_stepped = comp.frame(t_stepped, 1.0);
    // Scrub back to t=0 and forward again to t_stepped: recorded action history must reproduce
    // the exact same arm angle and pixels!
    let _frame0 = comp.frame(Time::ZERO, 1.0);
    let frame_replayed = comp.frame(t_stepped, 1.0);
    let replayed_arm_q = rt
        .with_physics_env(|env| env.articulation.q[0])
        .expect("replayed arm q");
    assert!(
        (replayed_arm_q - stepped_arm_q).abs() < 1e-9,
        "scrub replay must preserve recorded action trajectory: {replayed_arm_q} vs {stepped_arm_q}"
    );
    assert_eq!(
        frame_stepped.rgba, frame_replayed.rgba,
        "scrubbing back and forth must be bit-identical under recorded actions"
    );

    // Direct mutable modification through WorldRuntime must be immediately visible to Compositor
    // AND survive both `ws.sound()` (`foley_events_up_to`) and scrubbing forward then back!
    rt.with_physics_env_mut(|env| {
        env.props[0].pose.trans = [0.0, 20.0, 0.0];
    });
    let frame_mutated = comp.frame(t_stepped, 1.0);
    assert_ne!(
        frame_stepped.rgba, frame_mutated.rgba,
        "mutating shared SimEnv must immediately change Compositor::frame output"
    );
    let _sound = ws.sound().expect("compile sound after mutation");
    assert_eq!(
        rt.physics_tick_and_time().map(|(t, _)| t),
        Some(tick),
        "ws.sound() foley lookahead must preserve active tick"
    );
    let y_after_sound = rt
        .with_physics_env(|env| env.props[0].pose.trans[1])
        .expect("y after sound");
    assert!(
        (y_after_sound - 20.0).abs() < 1e-9,
        "ws.sound() must not wipe with_physics_env_mut mutation (got y={y_after_sound})"
    );
    // Scrub forward to tick 14 and back to t_stepped: mutation at checkpoints[t_stepped] must persist!
    let _frame_later = comp.frame(Time::from_seconds(0.6).unwrap(), 1.0);
    let frame_scrubbed_back = comp.frame(t_stepped, 1.0);
    let y_after_scrub = rt
        .with_physics_env(|env| env.props[0].pose.trans[1])
        .expect("y after scrub");
    assert!(
        (y_after_scrub - 20.0).abs() < 1e-9,
        "scrubbing forward and back must preserve with_physics_env_mut mutation (got y={y_after_scrub})"
    );
    assert_eq!(
        frame_mutated.rgba, frame_scrubbed_back.rgba,
        "mutated frame must remain bit-identical after forward/backward scrub"
    );
}

fn build_zbuf_project(
    mesh_z_legacy: f64,
    sim_z_metric: f64,
    sim_x_metric: f64,
    mesh_x_legacy: f64,
) -> Project {
    let doc_src = r#"gauge 1

project name="UnifiedZBuf"

sequence main rate=24 size=160x90 audio=48000
"#;
    let mut project = gauge_lang::parse_document(doc_src, Catalog::builtin())
        .expect("parse zbuf project")
        .project;
    let aspect = 160.0 / 90.0;
    let mut world = World::metric_y_up();
    world.fps = Some(24.0);
    world.seconds = Some(1.0);
    world.physics = Some(Box::new(PhysicsSystem {
        gravity: [0.0, 0.0, 0.0],
        ground_y: Some(-50.0),
        substeps: 1,
        domains: vec![
            PhysicsDomainSpec::RigidBody {
                id: "red_slab".to_owned(),
                pose: Se3::from_translation([sim_x_metric, 0.0, sim_z_metric]),
                linear_vel: [0.0; 3],
                angular_vel: [0.0; 3],
                mass: 0.0,
                restitution: 0.2,
                friction: 0.5,
                collider: ColliderDecl::Box {
                    half_extents: [0.28, 0.28, 0.05],
                },
                color: [0.95, 0.1, 0.08],
                is_static: true,
            },
            PhysicsDomainSpec::VisualMesh {
                id: "blue_box".to_owned(),
                asset_path: None,
                geo_graph: Some(gauge_geom::graph::GeoGraphSpec {
                    nodes: vec![gauge_geom::graph::GeoNode {
                        id: "seed".to_owned(),
                        op: gauge_geom::graph::GeoOp::SeedBox {
                            size: [0.55, 0.55, 0.1],
                            divs: [1, 1, 1],
                        },
                    }],
                    output: "seed".to_owned(),
                }),
                pose: Se3::from_translation([mesh_x_legacy * aspect, 0.0, -mesh_z_legacy]),
                scale: [1.0; 3],
                is_environment_shell: false,
                material_override: None,
                props: Some(Box::new(gauge_model::world::VisualMeshProps {
                    color_rgb: Some([16.0 / 255.0, 48.0 / 255.0, 1.0]),
                    ..Default::default()
                })),
            },
        ],
        ports: Vec::new(),
        sensors: vec![gauge_model::world::SensorDecl {
            id: "cam".to_owned(),
            kind: gauge_model::world::SensorKind::Camera,
            pose: Se3::from_translation([
                0.0,
                0.0,
                gauge_geom::place::Camera::resting_distance_norm(),
            ]),
            fov_y_deg: Some(gauge_geom::place::Camera::RESTING_FOV),
            ..gauge_model::world::SensorDecl::default()
        }],
        emitters: Vec::new(),
        annotations: Vec::new(),
        lights: Vec::new(),
        media_sources: Vec::new(),
    }));
    project.sequences[0].world = Some(world);
    project
}

fn pixel_rgb(frame: &gauge_compose::Frame, x: u32, y: u32) -> [u8; 3] {
    let i = ((y * frame.width + x) * 4) as usize;
    [frame.rgba[i], frame.rgba[i + 1], frame.rgba[i + 2]]
}

#[test]
fn unified_metric_zbuffer_bidirectional_occlusion_and_continuous_depth_cpu_and_gpu() {
    use gauge_compose::Accel;

    // Resting camera (mpfh=1.0) sits at legacy z = -1/(2 tan 20 deg) ≈ -1.3737 (metric z ≈ +1.3737).
    // Closer to camera = MORE NEGATIVE legacy z = MORE POSITIVE metric z!
    //
    // Case A: Blue 3D track mesh in FRONT (legacy z = -0.35 -> metric z = +0.35),
    //         Red SimEnv slab BEHIND (metric z = -0.35 -> legacy z = +0.35).
    let proj_mesh_front = build_zbuf_project(-0.35, -0.35, 0.0, 0.0);
    // Case B: Red SimEnv slab in FRONT (metric z = +0.35 -> legacy z = -0.35),
    //         Blue 3D track mesh BEHIND (legacy z = +0.35 -> metric z = -0.35).
    let proj_sim_front = build_zbuf_project(0.35, 0.35, 0.0, 0.0);
    // Case C: Side-by-side at the EXACT same depth plane (z = 0 in both frames) for Pass::Depth!
    // `SimEnv` x=-0.38 m projects to px=46; clip `x=0.22` (fraction of width 160) projects to px=115.
    let proj_side_by_side = build_zbuf_project(0.0, 0.0, -0.38, 0.22);

    for accel in [Accel::Never, Accel::Always] {
        if accel == Accel::Always && std::env::var("GAUGE_GPU").ok().as_deref() == Some("software")
        {
            assert!(
                gauge_gpu::shared().is_some(),
                "Gate 3: GAUGE_GPU=software requires a live wgpu software device (must not silently fall back to CPU)"
            );
        }
        let opts = ComposeOptions {
            sequence: Some("main".to_owned()),
            accel,
            ..ComposeOptions::default()
        };

        // Case A: Blue 3D mesh must occlude Red SimEnv slab at screen center (80, 45).
        let ws_a = CompiledWorldsheet::compile(&proj_mesh_front, Catalog::builtin(), Some("main"))
            .expect("compile case A");
        let comp_a = Compositor::from_worldsheet(&ws_a, &opts).expect("comp A");
        let f_a = comp_a.frame(Time::ZERO, 1.0);
        let c_a = pixel_rgb(&f_a, 80, 45);
        assert!(
            c_a[2] > c_a[0].saturating_add(40),
            "{accel:?} Case A (3D mesh in front): expected BLUE center pixel, got {c_a:?}"
        );

        // Case B: Red SimEnv slab must occlude Blue 3D mesh at screen center (80, 45).
        let ws_b = CompiledWorldsheet::compile(&proj_sim_front, Catalog::builtin(), Some("main"))
            .expect("compile case B");
        let comp_b = Compositor::from_worldsheet(&ws_b, &opts).expect("comp B");
        let f_b = comp_b.frame(Time::ZERO, 1.0);
        let c_b = pixel_rgb(&f_b, 80, 45);
        assert!(
            c_b[0] > c_b[2].saturating_add(40),
            "{accel:?} Case B (SimEnv in front): expected RED center pixel, got {c_b:?}"
        );

        // Case C: Continuous Pass::Depth — SimEnv left slab and 3D mesh right slab at the same Z
        // plane must produce matching depth pass luminance!
        let ws_c =
            CompiledWorldsheet::compile(&proj_side_by_side, Catalog::builtin(), Some("main"))
                .expect("compile case C");
        let depth_comp = Compositor::from_worldsheet(
            &ws_c,
            &ComposeOptions {
                pass: Pass::Depth,
                ..opts.clone()
            },
        )
        .expect("depth comp C");
        let f_d = depth_comp.frame(Time::ZERO, 1.0);
        let left_sim_d = pixel_rgb(&f_d, 46, 45)[0];
        let right_mesh_d = pixel_rgb(&f_d, 115, 45)[0];
        assert!(
            left_sim_d > 80 && right_mesh_d > 80,
            "{accel:?} Case C: both slabs must write non-zero depth: sim={left_sim_d}, mesh={right_mesh_d}"
        );
        assert!(
            left_sim_d.abs_diff(right_mesh_d) <= 6,
            "{accel:?} Case C: Pass::Depth must match continuously across SimEnv ({left_sim_d}) and 3D mesh ({right_mesh_d})"
        );
    }
}

#[test]
fn mesh_aovs_metric_yup_unit_and_basis_consistency() {
    // Use non-unit metres_per_frame_height = 2.0 to expose any raw meters vs frame-heights bug!
    // Resting camera sits at legacy z = -1.3737 fh => metric z = +2.7475 m.
    // Place blue 3D track mesh at legacy y = -0.25 fh (above center => metric y = +0.50 m),
    // legacy z = +0.20 fh (depth_fh = 1.5737 - 0.05 = 1.5237 fh => depth_m = 3.0475 m).
    // Place red SimEnv slab at metric (0.35, 0.50, 0.20) => depth_m = 2.7475 - 0.20 - 0.05 = 2.4975 m!
    // Notice: raw env_d (2.4975 m) > raw cur_d (1.5237 fh) — the old raw compare picked the
    // FARTHER mesh! With mpfh=2.0 scaling, 2.4975 m < 3.0475 m so SimEnv MUST win!
    let doc_src = r#"gauge 1

project name="MetricAovConsistency"

sequence main rate=24 size=160x90 audio=48000
"#;
    let mut project = gauge_lang::parse_document(doc_src, Catalog::builtin())
        .expect("parse metric aov doc")
        .project;
    project.sequences[0].metres = Some(2.0);
    let aspect = 160.0 / 90.0;
    let mut world = World::metric_y_up();
    world.fps = Some(24.0);
    world.seconds = Some(1.0);
    world.physics = Some(Box::new(PhysicsSystem {
        gravity: [0.0; 3],
        ground_y: Some(-50.0),
        substeps: 1,
        domains: vec![
            PhysicsDomainSpec::RigidBody {
                id: "near_slab".to_owned(),
                pose: Se3::from_translation([0.35, 0.50, 0.20]),
                linear_vel: [0.0; 3],
                angular_vel: [0.0; 3],
                mass: 0.0,
                restitution: 0.2,
                friction: 0.5,
                collider: ColliderDecl::Box {
                    half_extents: [0.45, 0.45, 0.05],
                },
                color: [0.9, 0.1, 0.1],
                is_static: true,
            },
            PhysicsDomainSpec::VisualMesh {
                id: "mesh_bg".to_owned(),
                asset_path: None,
                geo_graph: Some(gauge_geom::graph::GeoGraphSpec {
                    nodes: vec![gauge_geom::graph::GeoNode {
                        id: "seed".to_owned(),
                        op: gauge_geom::graph::GeoOp::SeedBox {
                            size: [1.0, 1.0, 0.2],
                            divs: [1, 1, 1],
                        },
                    }],
                    output: "seed".to_owned(),
                }),
                pose: Se3::from_translation([-0.15 * aspect * 2.0, 0.50, -0.40]),
                scale: [1.0; 3],
                is_environment_shell: false,
                material_override: None,
                props: Some(Box::new(gauge_model::world::VisualMeshProps {
                    color_rgb: Some([16.0 / 255.0, 48.0 / 255.0, 1.0]),
                    ..Default::default()
                })),
            },
        ],
        ports: Vec::new(),
        sensors: vec![gauge_model::world::SensorDecl {
            id: "cam".to_owned(),
            kind: gauge_model::world::SensorKind::Camera,
            pose: Se3::from_translation([
                0.0,
                0.0,
                gauge_geom::place::Camera::resting_distance_norm() * 2.0,
            ]),
            fov_y_deg: Some(gauge_geom::place::Camera::RESTING_FOV),
            ..gauge_model::world::SensorDecl::default()
        }],
        emitters: Vec::new(),
        annotations: Vec::new(),
        lights: Vec::new(),
        media_sources: Vec::new(),
    }));
    project.sequences[0].world = Some(world);

    let ws = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
        .expect("compile metric aov ws");
    let comp = Compositor::from_worldsheet(
        &ws,
        &ComposeOptions {
            sequence: Some("main".to_owned()),
            ..ComposeOptions::default()
        },
    )
    .expect("comp");
    let aovs = comp.mesh_aovs(Time::ZERO, 1.0);

    // Overlap region around x=80, y=22 (upper half, both boxes project here): SimEnv (2.50 m) must
    // win over gen=mesh (3.05 m) despite 2.50 > 1.52 fh!
    let overlap_px = aovs.pixels.at(80, 22);
    assert!(overlap_px.entity.is_some(), "overlap pixel must be covered");
    assert!(
        overlap_px.depth > 2.2 && overlap_px.depth < 2.7,
        "SimEnv near slab (~2.50 m) must beat mesh (~3.05 m) in MetricYUp SI meters, got depth={}",
        overlap_px.depth
    );
    assert!(
        overlap_px.world[1] > 0.1,
        "SimEnv pixel in upper half must have +Y up in MetricYUp, got world={:?}",
        overlap_px.world
    );

    // Mesh-only region on the far left (x=54, y=22): gen=mesh must also be normalized into
    // MetricYUp SI meters (~3.05 m depth, +Y up world_y > 0.1)!
    let mesh_only_px = aovs.pixels.at(54, 22);
    assert!(
        mesh_only_px.entity.is_some(),
        "mesh-only pixel must be covered"
    );
    assert!(
        mesh_only_px.depth > 2.8 && mesh_only_px.depth < 3.3,
        "gen=mesh pixel must be converted to MetricYUp SI meters (~3.05 m), got depth={}",
        mesh_only_px.depth
    );
    assert!(
        mesh_only_px.world[1] > 0.1,
        "gen=mesh pixel in upper half must have +Y up in MetricYUp, got world={:?}",
        mesh_only_px.world
    );

    // Also verify LegacyFrameHeightsYDown normalizes SimEnv pixels into legacy frame heights (-Y up).
    // In LegacyFrameHeightsYDown, World::physics coordinates are legacy Y-down frame heights, so
    // the exact same physical slab sits at [0.35 / 2.0, -0.50 / 2.0, -0.20 / 2.0] fh!
    let leg_world = project.sequences[0].world.as_mut().unwrap();
    leg_world.frame = SpatialFrame::LegacyFrameHeightsYDown;
    if let Some(phys) = leg_world.physics.as_deref_mut() {
        for dom in &mut phys.domains {
            match dom {
                PhysicsDomainSpec::RigidBody { pose, .. } => {
                    *pose = Se3::from_translation([0.175, -0.25, -0.10]);
                }
                PhysicsDomainSpec::VisualMesh { pose, scale, .. } => {
                    *pose = Se3::from_translation([-0.15 * aspect, -0.25, 0.20]);
                    *scale = [0.5, 0.5, 0.5];
                }
                _ => {}
            }
        }
        if let Some(cam) = phys.sensors.first_mut() {
            cam.pose = Se3::from_translation([
                0.0,
                0.0,
                -gauge_geom::place::Camera::resting_distance_norm(),
            ]);
        }
    }
    let ws_leg = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
        .expect("compile legacy aov ws");
    let comp_leg = Compositor::from_worldsheet(
        &ws_leg,
        &ComposeOptions {
            sequence: Some("main".to_owned()),
            ..ComposeOptions::default()
        },
    )
    .expect("comp leg");
    let aovs_leg = comp_leg.mesh_aovs(Time::ZERO, 1.0);
    let leg_overlap = aovs_leg.pixels.at(80, 22);
    assert!(
        leg_overlap.depth > 1.1 && leg_overlap.depth < 1.35,
        "Legacy frame-heights mode must convert SimEnv depth (~2.50 m / 2.0 = ~1.25 fh), got {}",
        leg_overlap.depth
    );
    assert!(
        leg_overlap.world[1] < -0.05,
        "Legacy Y-down mode must have negative world_y in upper half, got {:?}",
        leg_overlap.world
    );
}

#[test]
fn pr4_sound_refreshes_on_simenv_mutation_and_compile_cached_isolates_mutated_entries() {
    let doc_src = r#"gauge 1

project name="SoundEpochAndCacheIsolation"

sequence main rate=24 size=128x72 audio=48000
  track v1 video
    clip bg gen=solid@1 at=0f dur=24f
      set color=#101014
  track a1 audio
    clip foley gen=audio.foley@1 at=0f dur=24f
      set events="physics"
"#;
    let mut project = gauge_lang::parse_document(doc_src, Catalog::builtin())
        .expect("parse")
        .project;
    let mut world = World::metric_y_up();
    world.fps = Some(24.0);
    world.seconds = Some(1.0);
    world.physics = Some(Box::new(PhysicsSystem {
        gravity: [0.0, -9.81, 0.0],
        ground_y: Some(0.0),
        substeps: 2,
        domains: vec![PhysicsDomainSpec::RigidBody {
            id: "drop_ball".to_owned(),
            pose: Se3::from_translation([0.0, 0.35, 0.0]),
            linear_vel: [0.0, -2.0, 0.0],
            angular_vel: [0.0; 3],
            mass: 1.5,
            restitution: 0.4,
            friction: 0.4,
            collider: ColliderDecl::Sphere { radius: 0.1 },
            color: [0.9, 0.3, 0.2],
            is_static: false,
        }],
        ports: Vec::new(),
        sensors: vec![SensorDecl {
            id: "mic0".to_owned(),
            kind: SensorKind::AcousticMic,
            pose: Se3::from_translation([0.0, 0.5, 1.0]),
            mount_domain: None,
            width: None,
            height: None,
            fov_y_deg: None,
            toric: None,
        }],
        emitters: vec![EmitterDecl {
            id: "hum".to_owned(),
            kind: EmitterKind::AcousticSource,
            position: [0.0, 0.5, 0.0],
            velocity: [0.0; 3],
            intensity: 0.8,
            radius: None,
            freq_hz: Some(330.0),
        }],
        annotations: Vec::new(),
        lights: Vec::new(),
        media_sources: Vec::new(),
    }));
    project.sequences[0].world = Some(world);

    let ws1 = CompiledWorldsheet::compile_cached(&project, Catalog::builtin(), Some("main"))
        .expect("compile_cached 1");
    let prog_before = ws1.sound().expect("sound before mutation");
    let digest_before = prog_before.scene_digest();
    let mix_peak = |prog: &gauge_audio::Program| -> f32 {
        let mut mixer = Mixer::new(prog, Arc::new(SilentLibrary), 0);
        let mut buf = vec![0.0f32; 48_000 * 2];
        mixer.pull(&mut buf);
        buf.iter().fold(0.0f32, |m, s| m.max(s.abs()))
    };
    let peak_before = mix_peak(&prog_before);
    assert!(
        peak_before > 1e-3,
        "initial dropping ball must produce audible impact foley, got peak={peak_before}"
    );

    // Unmutated compile_cached hits the same Arc<CompiledWorldsheet>.
    let ws1_hit = CompiledWorldsheet::compile_cached(&project, Catalog::builtin(), Some("main"))
        .expect("compile_cached hit");
    assert!(
        Arc::ptr_eq(&ws1, &ws1_hit),
        "unmutated CompiledWorldsheet must preserve O(1) cache hits"
    );

    // Mutate SimEnv: move drop_ball high above the ground so it cannot impact within 1.0 s!
    let rt1 = ws1.world_runtime().expect("world runtime 1");
    rt1.with_physics_env_mut(|env| {
        env.props[0].pose.trans = [0.0, 40.0, 0.0];
        env.props[0].twist.v = [0.0; 3];
    });
    let prog_after = ws1.sound().expect("sound after mutation");
    assert_ne!(
        digest_before,
        prog_after.scene_digest(),
        "CompiledWorldsheet::sound() must invalidate and recompile after SimEnv mutation"
    );
    let peak_after = mix_peak(&prog_after);
    assert!(
        peak_after < peak_before * 0.1,
        "recompiled sound() must reflect mutated SimEnv (no ground impact from y=40m): before={peak_before}, after={peak_after}"
    );

    // compile_cached must evict the mutated entry and return a clean, unmutated SimEnv!
    let ws2 = CompiledWorldsheet::compile_cached(&project, Catalog::builtin(), Some("main"))
        .expect("compile_cached after mutation");
    assert!(
        !Arc::ptr_eq(&ws1, &ws2),
        "compile_cached must not hand out a mutated CompiledWorldsheet"
    );
    let rt2 = ws2.world_runtime().expect("world runtime 2");
    let fresh_y = rt2
        .with_physics_env(|env| env.props[0].pose.trans[1])
        .expect("fresh env");
    assert!(
        (fresh_y - 0.35).abs() < 1e-6,
        "fresh cached worldsheet must start from unmutated initial prop y=0.35, got {fresh_y}"
    );
}

#[test]
fn pr4_pass_clay_albedo_invariance_and_3d_transition_ztest_against_simenv() {
    // Part A: Pass::Clay must shade SimEnv geometry with neutral studio clay independent of albedo.
    let proj_red = build_zbuf_project(0.35, 0.35, 0.0, 0.0);
    let mut proj_blue = build_zbuf_project(0.35, 0.35, 0.0, 0.0);
    if let Some(PhysicsDomainSpec::RigidBody { color, .. }) = proj_blue.sequences[0]
        .world
        .as_mut()
        .and_then(|w| w.physics.as_deref_mut())
        .and_then(|p| p.domains.first_mut())
    {
        *color = [0.05, 0.08, 0.95];
    }
    let clay_opts = ComposeOptions {
        sequence: Some("main".to_owned()),
        pass: Pass::Clay,
        ..ComposeOptions::default()
    };
    let ws_red = CompiledWorldsheet::compile(&proj_red, Catalog::builtin(), Some("main"))
        .expect("compile red");
    let ws_blue = CompiledWorldsheet::compile(&proj_blue, Catalog::builtin(), Some("main"))
        .expect("compile blue");
    let c_red = pixel_rgb(
        &Compositor::from_worldsheet(&ws_red, &clay_opts)
            .unwrap()
            .frame(Time::ZERO, 1.0),
        80,
        45,
    );
    let c_blue = pixel_rgb(
        &Compositor::from_worldsheet(&ws_blue, &clay_opts)
            .unwrap()
            .frame(Time::ZERO, 1.0),
        80,
        45,
    );
    assert_eq!(
        c_red, c_blue,
        "Pass::Clay must be independent of SimEnv prop albedo: red={c_red:?} vs blue={c_blue:?}"
    );
    assert!(
        c_red[0] > 40 && c_red[0].abs_diff(c_red[1]) <= 12 && c_red[1].abs_diff(c_red[2]) <= 12,
        "Pass::Clay must render neutral warm studio clay, got {c_red:?}"
    );

    // Part B: Layer-E transition between two observer cuts with a 3D mesh BEHIND a SimEnv slab keeps Z-occlusion!
    let mut proj_t = proj_red;
    let fl_16 = gauge_model::Rate::FPS_24.time_of(16).flicks();
    let fl_8 = gauge_model::Rate::FPS_24.time_of(8).flicks();
    if let Some(w) = proj_t.sequences[0].world.as_mut() {
        w.seconds = Some(32.0 / 24.0);
        w.physics_mut()
            .sensors
            .push(gauge_model::world::SensorDecl {
                id: "cam".to_owned(),
                kind: gauge_model::world::SensorKind::Camera,
                pose: Se3::from_translation([0.0, 0.0, 1.0 / (2.0 * (20.0f64.to_radians()).tan())]),
                fov_y_deg: Some(40.0),
                ..Default::default()
            });
        w.output = Some(Box::new(gauge_model::world::OutputGraph {
            cuts: vec![
                gauge_model::world::ObserverCut {
                    id: "c_a".to_owned(),
                    observer_id: "cam".to_owned(),
                    out_start_flicks: 0,
                    duration_flicks: fl_16,
                    world_start_flicks: 0,
                    ..Default::default()
                },
                gauge_model::world::ObserverCut {
                    id: "c_b".to_owned(),
                    observer_id: "cam".to_owned(),
                    out_start_flicks: fl_16,
                    duration_flicks: fl_16,
                    world_start_flicks: fl_16,
                    transition: Some("dissolve".to_owned()),
                    transition_flicks: fl_8,
                    ..Default::default()
                },
            ],
            ..Default::default()
        }));
    }
    let ws_t = CompiledWorldsheet::compile(&proj_t, Catalog::builtin(), Some("main"))
        .expect("compile transition ws");
    let mid_cut = Time::from_seconds(16.0 / 24.0).unwrap();
    for accel in [gauge_compose::Accel::Never, gauge_compose::Accel::Always] {
        let comp = Compositor::from_worldsheet(
            &ws_t,
            &ComposeOptions {
                sequence: Some("main".to_owned()),
                accel,
                ..ComposeOptions::default()
            },
        )
        .expect("comp transition");
        let f_mid = comp.frame(mid_cut, 1.0);
        let center = pixel_rgb(&f_mid, 80, 45);
        assert!(
            center[0] > center[2].saturating_add(40) && center[0] > center[1].saturating_add(40),
            "{accel:?}: SimEnv near red slab must still occlude 3D meshes during mid-transition, got {center:?}"
        );
    }
}

#[test]
fn trackless_world_output_graph_executes_cuts_transitions_filters_overlays_and_preserves_layer_p_digest(
) {
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{
        ObserverCut, OutputGraph, OutputKernelOp, OutputOverlay, OverlayKind, OverlayStage,
    };
    use std::collections::BTreeMap;

    // Pure zero-track sequence: Layer-P World + two named cameras + Layer-E OutputGraph.
    let doc = r#"gauge 1

project name="TracklessOutputGraph"

sequence main rate=24 size=160x90 audio=48000
"#;
    let mut proj = gauge_lang::parse_document(doc, Catalog::builtin())
        .expect("parse empty sequence")
        .project;
    assert!(proj.sequences[0].tracks.is_empty());

    let (_, mut world) = build_unified_metric_project();
    world.seconds = Some(2.0);
    // Add a second wide-angle camera from the opposite side (`cam_wide`).
    if let Some(phys) = world.physics.as_mut() {
        phys.sensors.push(SensorDecl {
            id: "cam_wide".to_owned(),
            kind: SensorKind::Camera,
            pose: Se3::from_translation([-2.2, 1.4, 2.0]),
            mount_domain: None,
            width: Some(160),
            height: Some(90),
            fov_y_deg: Some(65.0),
            toric: None,
        });
    }

    let base_graph = OutputGraph {
        cuts: vec![
            ObserverCut {
                id: "cut_a".to_owned(),
                observer_id: "cam0".to_owned(),
                out_start_flicks: 0,
                duration_flicks: FLICKS_PER_SECOND,
                world_start_flicks: 0,
                ..ObserverCut::default()
            },
            ObserverCut {
                id: "cut_b".to_owned(),
                observer_id: "cam_wide".to_owned(),
                out_start_flicks: FLICKS_PER_SECOND,
                duration_flicks: FLICKS_PER_SECOND,
                world_start_flicks: FLICKS_PER_SECOND / 2,
                transition: Some("transition.dissolve".to_owned()),
                transition_flicks: FLICKS_PER_SECOND / 4,
                ..ObserverCut::default()
            },
        ],
        ..OutputGraph::default()
    };
    world.output = Some(Box::new(base_graph));
    let layer_p_before = world.physics_digest();
    let layer_e_before = world.output_digest();
    proj.sequences[0].world = Some(world);

    assert_eq!(
        proj.sequences[0].duration().flicks(),
        2 * FLICKS_PER_SECOND,
        "trackless World+OutputGraph sequence must report full 2s duration"
    );

    let ws_base = CompiledWorldsheet::compile(&proj, Catalog::builtin(), Some("main"))
        .expect("compile trackless base");
    let opts = ComposeOptions {
        sequence: Some("main".to_owned()),
        captions: true,
        ..ComposeOptions::default()
    };
    let comp_base = Compositor::from_worldsheet(&ws_base, &opts).expect("compositor base");
    let t_a = Time::from_seconds(0.25).unwrap();
    let t_x = Time::from_seconds(1.0).unwrap();
    let t_b = Time::from_seconds(1.5).unwrap();
    let frame_a = comp_base.frame(t_a, 1.0);
    let frame_x = comp_base.frame(t_x, 1.0);
    let frame_b = comp_base.frame(t_b, 1.0);
    assert_eq!((frame_a.width, frame_a.height), (160, 90));
    assert!(
        frame_a.rgba.iter().any(|&b| b > 0),
        "trackless cut_a must render non-empty SimEnv pixels"
    );
    assert_ne!(
        frame_a.rgba, frame_b.rgba,
        "switching observer from cam0 to cam_wide must render distinct views"
    );
    assert_ne!(
        frame_x.rgba, frame_b.rgba,
        "transition.dissolve midpoint must blend cut_a and cut_b"
    );
    let key_base = comp_base.frame_key(t_a, 1.0);

    // Mutate ONLY Layer-E OutputGraph: add optical ops (blur + custom tint DSL), overlays (Title +
    // Subtitle burn-in + Solid), and Layer-E audio finishing (audio.kernel + audio.limiter).
    let mut proj_graded = proj.clone();
    {
        let w = proj_graded.sequences[0].world.as_mut().unwrap();
        let g = w.output.as_deref_mut().unwrap();
        g.optical_ops.push(OutputKernelOp {
            id: "soft_blur".to_owned(),
            kind: "blur".to_owned(),
            op: Some("blur".to_owned()),
            params: BTreeMap::from([("p0".to_owned(), 2.0)]),
            ..OutputKernelOp::default()
        });
        g.optical_ops.push(OutputKernelOp {
            id: "warm_tint".to_owned(),
            kind: "kernel.fx".to_owned(),
            op: Some("map".to_owned()),
            code: Some("vec4(color.x * 1.4, color.y * 0.7, color.z * 0.5, color.w)".to_owned()),
            ..OutputKernelOp::default()
        });
        g.audio_ops.push(OutputKernelOp {
            id: "gain_k".to_owned(),
            kind: "audio.kernel".to_owned(),
            code: Some("vec4(sample.x * 0.8, sample.y * 0.8, 0.0, 0.0)".to_owned()),
            ..OutputKernelOp::default()
        });
        g.audio_ops.push(OutputKernelOp {
            id: "master_lim".to_owned(),
            kind: "audio.limiter".to_owned(),
            params: BTreeMap::from([("ceiling".to_owned(), -1.0)]),
            ..OutputKernelOp::default()
        });
        g.overlays.push(OutputOverlay {
            id: "badge".to_owned(),
            kind: OverlayKind::Solid,
            stage: OverlayStage::PostGrade,
            z_order: 1,
            start_flicks: 0,
            duration_flicks: FLICKS_PER_SECOND,
            rect_norm: [0.0, 0.0, 0.2, 0.2],
            style: BTreeMap::from([("color".to_owned(), "#10ff30ff".to_owned())]),
            ..OutputOverlay::default()
        });
        g.overlays.push(OutputOverlay {
            id: "title_main".to_owned(),
            kind: OverlayKind::Title,
            stage: OverlayStage::PostGrade,
            z_order: 2,
            start_flicks: 0,
            duration_flicks: FLICKS_PER_SECOND,
            text: Some("GAUGE".to_owned()),
            ..OutputOverlay::default()
        });
        g.overlays.push(OutputOverlay {
            id: "sub1".to_owned(),
            kind: OverlayKind::Subtitle,
            stage: OverlayStage::BurnIn,
            z_order: 3,
            start_flicks: 0,
            duration_flicks: FLICKS_PER_SECOND,
            text: Some("Trackless OutputGraph".to_owned()),
            ..OutputOverlay::default()
        });

        // Skew-Product Causal Isolation: Layer-P digest MUST be bit-identical while Layer-E changes!
        assert_eq!(
            w.physics_digest(),
            layer_p_before,
            "Layer-E OutputGraph edits must NEVER change Layer-P physics_digest"
        );
        assert_ne!(
            w.output_digest(),
            layer_e_before,
            "Layer-E OutputGraph edits must update output_digest"
        );
    }

    assert!(
        gauge_compose::validate_kernels(&proj_graded).is_empty(),
        "valid OutputGraph optical and audio kernels must pass validate_kernels"
    );

    let ws_graded = CompiledWorldsheet::compile(&proj_graded, Catalog::builtin(), Some("main"))
        .expect("compile graded trackless");
    let comp_graded = Compositor::from_worldsheet(&ws_graded, &opts).expect("compositor graded");
    assert_ne!(
        comp_graded.frame_key(t_a, 1.0),
        key_base,
        "Layer-E output_digest must invalidate compositor frame_key"
    );
    let frame_graded = comp_graded.frame(t_a, 1.0);
    assert_ne!(
        frame_graded.rgba, frame_a.rgba,
        "Layer-E optical_ops and overlays must visibly modify rendered output"
    );
    // Top-left green badge overlay (`rect_norm=[0, 0, 0.2, 0.2]`, `#10ff30`) must appear cleanly post-grade.
    let badge_px = pixel_rgb(&frame_graded, 8, 4);
    assert!(
        badge_px[1] > 200 && badge_px[1] > badge_px[0].saturating_add(120),
        "PostGrade Solid overlay must appear un-tinted in top-left corner, got {badge_px:?}"
    );

    // Unified Layer-P -> Layer-E audio graph compiles and mixes cleanly on the same trackless project.
    let audio_prog = ws_graded
        .sound()
        .expect("compile trackless OutputGraph audio");
    let mut mixer = Mixer::new(&audio_prog, Arc::new(SilentLibrary), 0);
    let mut pcm = vec![0.0f32; 48_000 * 2];
    mixer.pull(&mut pcm);
    assert!(
        pcm.iter().all(|s| s.is_finite()),
        "trackless World+OutputGraph audio mix must be finite"
    );
}

fn write_test_glb_quad(path: &std::path::Path, base_color: [f32; 4], half: f32) {
    // Facing +Z in Metric Y-Up (visible from a camera at z > 0 looking along -Z).
    let positions: [[f32; 3]; 4] = [
        [-half, -half, 0.0],
        [half, -half, 0.0],
        [half, half, 0.0],
        [-half, half, 0.0],
    ];
    let normals: [[f32; 3]; 4] = [[0.0, 0.0, 1.0]; 4];
    let indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut bin = Vec::new();
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let norm_off = bin.len();
    for n in normals {
        for c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let idx_off = bin.len();
    for i in indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let json_str = format!(
        r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"materials":[{{"doubleSided":true,"pbrMetallicRoughness":{{"baseColorFactor":[{},{},{},{}],"metallicFactor":0.0,"roughnessFactor":0.6}}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1}},"indices":2,"material":0}}]}}],"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":48}},{{"buffer":0,"byteOffset":{},"byteLength":48}},{{"buffer":0,"byteOffset":{},"byteLength":12}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[{},{},0],"max":[{},{},0]}},{{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"}},{{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}}]}}"#,
        base_color[0],
        base_color[1],
        base_color[2],
        base_color[3],
        bin.len(),
        norm_off,
        idx_off,
        -half,
        -half,
        half,
        half,
    );
    let mut json = json_str.into_bytes();
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let total = (12 + 8 + json.len() + 8 + bin.len()) as u32;
    let mut glb = Vec::with_capacity(total as usize);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&total.to_le_bytes());
    glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin);
    std::fs::write(path, glb).expect("write test glb");
}

#[test]
fn trackless_visual_mesh_glb_geo_shell_lights_shadows_and_aovs() {
    use gauge_geom::lie::Quat;
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{LightDecl, LightKind, ObserverCut, OutputGraph};

    let dir = tempfile::tempdir().expect("tempdir");
    let glb_path = dir.path().join("crimson_card.glb");
    write_test_glb_quad(&glb_path, [0.92, 0.08, 0.08, 1.0], 0.35);

    let box_graph = GeoGraphSpec {
        nodes: vec![GeoNode {
            id: "wall".to_owned(),
            op: GeoOp::SeedBox {
                size: [3.2, 2.2, 0.15],
                divs: [1, 1, 1],
            },
        }],
        output: "wall".to_owned(),
    };

    let build_project = |shadow: bool, shell: bool, spot_yaw_rad: f64| {
        let doc = "gauge 1\n\nproject name=\"VisualMeshWorld\"\n\nsequence main rate=24 size=128x96 audio=48000\n";
        let mut proj = gauge_lang::parse_document(doc, Catalog::builtin())
            .expect("parse empty seq")
            .project;
        assert!(proj.sequences[0].tracks.is_empty());

        let mut phys = PhysicsSystem {
            gravity: [0.0, 0.0, 0.0],
            ground_y: None,
            substeps: 2,
            ..PhysicsSystem::default()
        };
        // Procedural geo_graph white wall at z = -1.5 (front face at z = -1.425, behind foreground props).
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "geo_wall".to_owned(),
            asset_path: None,
            geo_graph: Some(box_graph.clone()),
            pose: Se3::from_translation([0.0, 0.0, -1.5]),
            scale: [1.0, 1.0, 1.0],
            is_environment_shell: shell,
            material_override: Some("matte".to_owned()),
            props: None,
        });
        // GLB crimson card on the left at z = 0.0 (3.0m in front of camera; casts diagonal shadow onto wall center).
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "glb_card".to_owned(),
            asset_path: Some(glb_path.to_string_lossy().into_owned()),
            geo_graph: None,
            pose: Se3::from_translation([-0.65, 0.0, 0.0]),
            scale: [1.0, 1.0, 1.0],
            is_environment_shell: false,
            material_override: None,
            props: None,
        });
        // SimEnv green rigid body on the right at z = 0.0 (Z-occludes geo_wall).
        phys.domains.push(PhysicsDomainSpec::RigidBody {
            id: "sim_cube".to_owned(),
            collider: ColliderDecl::Box {
                half_extents: [0.35, 0.35, 0.35],
            },
            mass: 0.0,
            pose: Se3::from_translation([0.75, 0.0, 0.0]),
            linear_vel: [0.0; 3],
            angular_vel: [0.0; 3],
            friction: 0.5,
            restitution: 0.1,
            color: [0.1, 0.85, 0.2],
            is_static: true,
        });
        // Camera at z = +3.0 looking along -Z (`SensorKind::Camera` forward is local `-Z`).
        phys.sensors.push(SensorDecl {
            id: "cam_main".to_owned(),
            kind: SensorKind::Camera,
            pose: Se3::from_translation([0.0, 0.0, 3.0]),
            mount_domain: None,
            width: Some(128),
            height: Some(96),
            fov_y_deg: Some(50.0),
            toric: None,
        });
        // Diagonal directional key light from (-0.75, 0, +1.5) so glb_card casts a shadow onto geo_wall center (0, 0, -1.425).
        phys.lights.push(LightDecl {
            id: "key_dir".to_owned(),
            kind: LightKind::Directional,
            pose: Se3::from_translation([-0.75, 0.0, 1.5]),
            color_rgb: [0.95, 0.95, 0.95],
            intensity: 1.2,
            radius_m: None,
            spot_cone_deg: None,
            shadow,
            environment_path: None,
            ..Default::default()
        });
        // Spot light at z = +2.0 aimed along -Z when spot_yaw_rad = 0 (since LightDecl forward is +Z).
        phys.lights.push(LightDecl {
            id: "hero_spot".to_owned(),
            kind: LightKind::Spot,
            pose: Se3::new(
                Quat::from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::PI + spot_yaw_rad),
                [0.0, 0.0, 2.0],
            ),
            color_rgb: [1.0, 1.0, 1.0],
            intensity: 1.8,
            radius_m: None,
            spot_cone_deg: Some(24.0),
            shadow: false,
            environment_path: None,
            ..Default::default()
        });
        phys.lights.push(LightDecl {
            id: "env_amb".to_owned(),
            kind: LightKind::EnvironmentIbl,
            pose: Se3::IDENTITY,
            color_rgb: [0.08, 0.08, 0.10],
            intensity: 1.0,
            radius_m: None,
            spot_cone_deg: None,
            shadow: false,
            environment_path: None,
            ..Default::default()
        });

        let world = World {
            frame: SpatialFrame::MetricYUp,
            fps: Some(24.0),
            seconds: Some(1.0),
            physics: Some(Box::new(phys)),
            output: Some(Box::new(OutputGraph {
                cuts: vec![ObserverCut {
                    id: "main_cut".to_owned(),
                    observer_id: "cam_main".to_owned(),
                    out_start_flicks: 0,
                    duration_flicks: FLICKS_PER_SECOND,
                    world_start_flicks: 0,
                    ..ObserverCut::default()
                }],
                ..OutputGraph::default()
            })),
            ..World::default()
        };
        proj.sequences[0].world = Some(world);
        proj
    };

    let t = Time::from_seconds(0.25).unwrap();
    let render_pass = |proj: &Project, pass: Pass| {
        let ws = CompiledWorldsheet::compile(proj, Catalog::builtin(), Some("main"))
            .expect("compile VisualMesh world");
        let opts = ComposeOptions {
            sequence: Some("main".to_owned()),
            pass,
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        };
        let comp = Compositor::from_worldsheet(&ws, &opts).expect("compositor");
        (comp.frame(t, 1.0), comp.ids(), comp.mesh_aovs(t, 1.0))
    };

    let proj_lit = build_project(true, false, 0.0);
    let (pic_lit, ids, aovs) = render_pass(&proj_lit, Pass::Picture);
    // 1) GLB crimson card renders on the left side (x ~ 42, y = 48).
    let glb_px = pixel_rgb(&pic_lit, 42, 48);
    assert!(
        glb_px[0] > 120 && glb_px[0] > glb_px[1].saturating_add(60),
        "GLB crimson VisualMesh must render red on left, got {glb_px:?}"
    );
    // 2) SimEnv green cube renders on the right side (x ~ 90, y = 48) in front of geo_wall.
    let sim_px = pixel_rgb(&pic_lit, 90, 48);
    assert!(
        sim_px[1] > 80 && sim_px[1] > sim_px[0].saturating_add(30),
        "SimEnv green RigidBody must Z-occlude geo_wall on right, got {sim_px:?}"
    );
    // 3) Spot cone brightens center of geo_wall (x=64, y=48) when aimed straight vs rotated away.
    let center_spot_on = pixel_rgb(&pic_lit, 64, 48);
    let proj_spot_away = build_project(true, false, 1.3);
    let (pic_spot_away, _, _) = render_pass(&proj_spot_away, Pass::Picture);
    let center_spot_off = pixel_rgb(&pic_spot_away, 64, 48);
    assert!(
        center_spot_on[0] > center_spot_off[0].saturating_add(20),
        "Spot cone must brighten center when aimed straight vs rotated away: on={center_spot_on:?} off={center_spot_off:?}"
    );
    // 4) Raytraced shadow from glb_card darkens geo_wall center (with spot rotated away).
    let proj_no_shadow = build_project(false, false, 1.3);
    let (pic_no_shadow, _, _) = render_pass(&proj_no_shadow, Pass::Picture);
    let center_unshadowed = pixel_rgb(&pic_no_shadow, 64, 48);
    assert!(
        center_unshadowed[0] > center_spot_off[0].saturating_add(30),
        "GLB VisualMesh must cast raytraced shadow onto geo_wall center: unshadowed={center_unshadowed:?} shadowed={center_spot_off:?}"
    );

    // 5) Environment shell suppresses procedural blue sky on top-left corner pixel (0, 0).
    let sky_without_shell = pixel_rgb(&pic_lit, 0, 0);
    let proj_shell = build_project(true, true, 0.0);
    let (pic_shell, _, _) = render_pass(&proj_shell, Pass::Picture);
    let sky_with_shell = pixel_rgb(&pic_shell, 0, 0);
    assert!(
        sky_without_shell[2] > 60 && sky_with_shell[2] < 10,
        "is_environment_shell must suppress procedural sky: without={sky_without_shell:?} with={sky_with_shell:?}"
    );

    // 6) Multi-pass coverage (Depth, Normals, Motion, Ids, Clay, Cue) + Compositor::ids parity.
    assert!(ids.iter().any(|(name, _)| name == "glb_card"));
    assert!(ids.iter().any(|(name, _)| name == "geo_wall"));
    for pass in [
        Pass::Depth,
        Pass::Normals,
        Pass::Motion,
        Pass::Ids,
        Pass::Clay,
        Pass::Cue,
    ] {
        let (f, _, _) = render_pass(&proj_lit, pass);
        let center_px = pixel_rgb(&f, 42, 48);
        assert!(
            center_px != [0, 0, 0] || pass == Pass::Motion,
            "pass {pass:?} must cover GLB VisualMesh at (42, 48), got {center_px:?}"
        );
    }

    // 7) Lossless mesh_aovs includes VisualMesh clips and valid positive metric depth (~3.0m).
    assert!(
        aovs.clips.iter().any(|c| c == "glb_card") && aovs.clips.iter().any(|c| c == "geo_wall"),
        "mesh_aovs must include VisualMesh ids, got {:?}",
        aovs.clips
    );
    let sp = aovs.pixels.at(42, 48);
    assert!(
        sp.depth.is_finite() && sp.depth > 2.5 && sp.depth < 3.5,
        "mesh_aovs metric depth at GLB card (z=0 from cam z=+3 -> 3.0m) expected ~3.0m, got {}",
        sp.depth
    );
}

fn write_test_png(
    path: &std::path::Path,
    width: u32,
    height: u32,
    color: impl Fn(u32, u32) -> [u8; 3],
) {
    fn crc(bytes: &[u8]) -> u32 {
        let mut crc = !0u32;
        for byte in bytes {
            crc ^= u32::from(*byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xEDB8_8320 & (!(crc & 1)).wrapping_add(1));
            }
        }
        !crc
    }
    let mut raw = Vec::new();
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            raw.extend(color(x, y));
        }
    }
    let (mut a, mut b) = (1u32, 0u32);
    for byte in &raw {
        a = (a + u32::from(*byte)) % 65521;
        b = (b + a) % 65521;
    }
    let mut packed = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (index, block) in blocks.iter().enumerate() {
        packed.push(u8::from(index + 1 == blocks.len()));
        packed.extend((block.len() as u16).to_le_bytes());
        packed.extend((!(block.len() as u16)).to_le_bytes());
        packed.extend(*block);
    }
    packed.extend(((b << 16) | a).to_be_bytes());
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        file.extend((data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend(data);
        file.extend(&body);
        file.extend(crc(&body).to_be_bytes());
    };
    let mut header = Vec::new();
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(b"IHDR", &header);
    chunk(b"IDAT", &packed);
    chunk(b"IEND", &[]);
    std::fs::write(path, file).expect("write test png");
}

#[test]
fn trackless_world_backdrop_plate_and_video_screen_z_occlusion_and_timing() {
    use gauge_geom::lie::Quat;
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{MediaSourceDecl, MediaSourceKind, ObserverCut, OutputGraph};

    let dir = tempfile::tempdir().expect("tempdir");
    // Amber backdrop plate (32x24 -> EWA-scaled to 128x96) and cyan-magenta angled VideoScreen.
    let plate_path = dir.path().join("plate.png");
    write_test_png(&plate_path, 32, 24, |_, _| [220, 145, 25]);
    let screen_path = dir.path().join("screen.png");
    write_test_png(&screen_path, 32, 24, |x, _| {
        if x < 16 {
            [20, 235, 235]
        } else {
            [235, 25, 220]
        }
    });

    let build_project = |screen_z: f64| {
        let doc = "gauge 1\n\nproject name=\"WorldMediaScreens\"\n\nsequence main rate=24 size=128x96 audio=48000\n";
        let mut proj = gauge_lang::parse_document(doc, Catalog::builtin())
            .expect("parse empty seq")
            .project;
        assert!(proj.sequences[0].tracks.is_empty());

        let mut phys = PhysicsSystem {
            gravity: [0.0, 0.0, 0.0],
            ground_y: None,
            substeps: 2,
            ..PhysicsSystem::default()
        };
        // Foreground green RigidBody centered at (0, 0, +0.4) — sits in front of screen_z = -0.3.
        phys.domains.push(PhysicsDomainSpec::RigidBody {
            id: "pillar".to_owned(),
            collider: ColliderDecl::Box {
                half_extents: [0.18, 0.45, 0.12],
            },
            mass: 0.0,
            pose: Se3::from_translation([0.0, 0.0, 0.4]),
            linear_vel: [0.0; 3],
            angular_vel: [0.0; 3],
            friction: 0.5,
            restitution: 0.1,
            color: [0.1, 0.85, 0.2],
            is_static: true,
        });
        phys.sensors.push(SensorDecl {
            id: "cam_main".to_owned(),
            kind: SensorKind::Camera,
            pose: Se3::from_translation([0.0, 0.0, 3.0]),
            mount_domain: None,
            width: Some(128),
            height: Some(96),
            fov_y_deg: Some(50.0),
            toric: None,
        });
        // Camera-plane BackdropPlate covering whole 1s window.
        phys.media_sources.push(MediaSourceDecl {
            id: "plate_bg".to_owned(),
            kind: MediaSourceKind::BackdropPlate,
            media_path: plate_path.to_string_lossy().into_owned(),
            pose: Se3::IDENTITY,
            size_m: [1.0, 1.0],
            start_flicks: 0,
            source_in_flicks: 0,
            duration_flicks: Some(FLICKS_PER_SECOND),
            rate_scale: 1.0,
            gain_db: 0.0,
            loop_media: false,
            enabled: true,
        });
        // Angled emissive 3D VideoScreen active only in [0.25s, 0.75s).
        phys.media_sources.push(MediaSourceDecl {
            id: "hero_led".to_owned(),
            kind: MediaSourceKind::VideoScreen,
            media_path: screen_path.to_string_lossy().into_owned(),
            pose: Se3::new(
                Quat::from_axis_angle([0.0, 1.0, 0.0], 0.2),
                [0.0, 0.0, screen_z],
            ),
            size_m: [1.8, 1.0],
            start_flicks: FLICKS_PER_SECOND / 4,
            source_in_flicks: 0,
            duration_flicks: Some(FLICKS_PER_SECOND / 2),
            rate_scale: 1.0,
            gain_db: 0.0,
            loop_media: false,
            enabled: true,
        });

        let world = World {
            frame: SpatialFrame::MetricYUp,
            fps: Some(24.0),
            seconds: Some(1.0),
            physics: Some(Box::new(phys)),
            output: Some(Box::new(OutputGraph {
                cuts: vec![ObserverCut {
                    id: "main_cut".to_owned(),
                    observer_id: "cam_main".to_owned(),
                    out_start_flicks: 0,
                    duration_flicks: FLICKS_PER_SECOND,
                    world_start_flicks: 0,
                    ..ObserverCut::default()
                }],
                ..OutputGraph::default()
            })),
            ..World::default()
        };
        proj.sequences[0].world = Some(world);
        proj
    };

    let render = |proj: &Project, t_s: f64, pass: Pass| {
        let ws = CompiledWorldsheet::compile(proj, Catalog::builtin(), Some("main"))
            .expect("compile WorldMedia world");
        let opts = ComposeOptions {
            sequence: Some("main".to_owned()),
            pass,
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        };
        let comp = Compositor::from_worldsheet(&ws, &opts).expect("compositor");
        let t = Time::from_seconds(t_s).unwrap();
        (comp.frame(t, 1.0), comp.ids(), comp.frame_key(t, 1.0))
    };

    // Screen behind green pillar (screen_z = -0.3 vs pillar z = +0.4).
    let proj_behind = build_project(-0.3);
    let (pic_active, ids, key_behind) = render(&proj_behind, 0.5, Pass::Picture);

    // 1) Top-left corner (4, 4) shows EWA-scaled amber BackdropPlate (NOT procedural blue sky!).
    let corner_px = pixel_rgb(&pic_active, 4, 4);
    assert!(
        corner_px[0] > 180 && corner_px[1] > 110 && corner_px[2] < 60,
        "BackdropPlate must replace procedural sky with amber plate, got {corner_px:?}"
    );
    // 2) Left half of angled VideoScreen (x=42, y=48) shows emissive cyan; right half (x=86, y=48) shows magenta.
    let left_screen = pixel_rgb(&pic_active, 42, 48);
    let right_screen = pixel_rgb(&pic_active, 86, 48);
    assert!(
        left_screen[1] > 180 && left_screen[2] > 180 && left_screen[0] < 60,
        "VideoScreen left half must render emissive cyan, got {left_screen:?}"
    );
    assert!(
        right_screen[0] > 180 && right_screen[2] > 170 && right_screen[1] < 60,
        "VideoScreen right half must render emissive magenta, got {right_screen:?}"
    );
    // 3) Center (x=64, y=48) is Z-occluded by green RigidBody pillar in front of the screen!
    let center_behind = pixel_rgb(&pic_active, 64, 48);
    assert!(
        center_behind[1] > 80 && center_behind[1] > center_behind[0].saturating_add(30),
        "RigidBody pillar in front of VideoScreen must Z-occlude center, got {center_behind:?}"
    );

    // 4) Move VideoScreen in front of pillar (screen_z = +0.9): screen now occludes pillar AND frame_key changes!
    let proj_front = build_project(0.9);
    let (pic_front, _, key_front) = render(&proj_front, 0.5, Pass::Picture);
    assert_ne!(
        key_front, key_behind,
        "Moving VideoScreen pose must invalidate Compositor::frame_key"
    );
    let center_front = pixel_rgb(&pic_front, 64, 48);
    assert!(
        center_front[2] > 170,
        "VideoScreen moved in front of RigidBody must Z-occlude pillar (cyan/magenta B>170), got {center_front:?}"
    );

    // 5) Timing window: before start_flicks (t = 0.1s), VideoScreen is inactive and amber BackdropPlate shows through.
    let (pic_early, _, _) = render(&proj_behind, 0.1, Pass::Picture);
    let left_early = pixel_rgb(&pic_early, 42, 48);
    assert!(
        left_early[0] > 180 && left_early[2] < 60,
        "Before VideoScreen start_flicks, BackdropPlate amber must show at (42, 48), got {left_early:?}"
    );

    // 6) Compositor::ids() + multi-pass coverage on VideoScreen pixel (42, 48).
    assert!(ids.iter().any(|(name, _)| name == "hero_led"));
    assert!(ids.iter().any(|(name, _)| name == "plate_bg"));
    for pass in [
        Pass::Depth,
        Pass::Normals,
        Pass::Motion,
        Pass::Ids,
        Pass::Clay,
        Pass::Cue,
    ] {
        let (f, _, _) = render(&proj_behind, 0.5, pass);
        let px = pixel_rgb(&f, 42, 48);
        assert!(
            px != [0, 0, 0] || pass == Pass::Motion,
            "VideoScreen pass {pass:?} must cover (42, 48), got {px:?}"
        );
    }
}

#[test]
fn trackless_output_graph_gpu_matches_cpu_across_cuts_transitions_filters_masks_and_overlays() {
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{
        ObserverCut, OutputGraph, OutputKernelOp, OutputOverlay, OverlayKind, OverlayStage,
    };
    use gauge_model::{Id, Mask, MaskShape, Param, Rgba, Value};
    use std::collections::BTreeMap;

    let doc = "gauge 1\n\nproject name=\"GpuOutputGraphParity\"\n\nsequence main rate=24 size=128x96 audio=48000\n";
    let mut proj = gauge_lang::parse_document(doc, Catalog::builtin())
        .expect("parse empty seq")
        .project;
    assert!(proj.sequences[0].tracks.is_empty());

    let mut phys = PhysicsSystem {
        gravity: [0.0, 0.0, 0.0],
        ground_y: None,
        substeps: 2,
        ..PhysicsSystem::default()
    };
    phys.domains.push(PhysicsDomainSpec::RigidBody {
        id: "hero_box".to_owned(),
        collider: ColliderDecl::Box {
            half_extents: [0.4, 0.4, 0.4],
        },
        mass: 0.0,
        pose: Se3::from_translation([0.0, 0.0, 0.0]),
        linear_vel: [0.0; 3],
        angular_vel: [0.0; 3],
        friction: 0.5,
        restitution: 0.1,
        color: [0.85, 0.35, 0.15],
        is_static: true,
    });
    phys.sensors.push(SensorDecl {
        id: "cam_a".to_owned(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 0.0, 3.0]),
        mount_domain: None,
        width: Some(128),
        height: Some(96),
        fov_y_deg: Some(50.0),
        toric: None,
    });
    phys.sensors.push(SensorDecl {
        id: "cam_b".to_owned(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.8, 0.2, 2.8]),
        mount_domain: None,
        width: Some(128),
        height: Some(96),
        fov_y_deg: Some(50.0),
        toric: None,
    });

    let mut solid_params = gauge_model::Params::new();
    solid_params.insert(
        "color".into(),
        Param::Static(Value::Color(Rgba {
            r: 20,
            g: 230,
            b: 70,
            a: 255,
        })),
    );
    let mut shape_params = gauge_model::Params::new();
    shape_params.insert("shape".into(), Param::Static(Value::Enum("circle".into())));
    shape_params.insert("radius".into(), Param::Static(Value::Number(0.25)));
    shape_params.insert(
        "fill".into(),
        Param::Static(Value::Color(Rgba {
            r: 240,
            g: 200,
            b: 30,
            a: 255,
        })),
    );

    let cut_a = ObserverCut {
        id: "cut_a".to_owned(),
        observer_id: "cam_a".to_owned(),
        out_start_flicks: 0,
        duration_flicks: FLICKS_PER_SECOND,
        world_start_flicks: 0,
        optical_ops: vec![OutputKernelOp {
            id: "cut_grade".to_owned(),
            kind: "kernel.fx".to_owned(),
            op: Some("map".to_owned()),
            code: Some("vec4(color.x * 1.15, color.y * 0.95, color.z * 1.05, color.w)".to_owned()),
            enabled: true,
            ..OutputKernelOp::default()
        }],
        ..ObserverCut::default()
    };
    let cut_b = ObserverCut {
        id: "cut_b".to_owned(),
        observer_id: "cam_b".to_owned(),
        out_start_flicks: FLICKS_PER_SECOND,
        duration_flicks: FLICKS_PER_SECOND,
        world_start_flicks: FLICKS_PER_SECOND / 2,
        transition: Some("transition.dissolve".to_owned()),
        transition_flicks: FLICKS_PER_SECOND / 2,
        ..ObserverCut::default()
    };

    let output = OutputGraph {
        cuts: vec![cut_a, cut_b],
        optical_ops: vec![
            OutputKernelOp {
                id: "master_blur".to_owned(),
                kind: "blur".to_owned(),
                op: Some("blur".to_owned()),
                params: BTreeMap::from([("p0".to_owned(), 1.5)]),
                enabled: true,
                ..OutputKernelOp::default()
            },
            OutputKernelOp {
                id: "master_masked_dim".to_owned(),
                kind: "kernel.fx".to_owned(),
                op: Some("map".to_owned()),
                code: Some("vec4(color.x * 0.6, color.y * 0.6, color.z * 0.6, color.w)".to_owned()),
                masks: vec![Mask::new(
                    Id::new("left_half").unwrap(),
                    MaskShape::Rect([0.0, 0.0, 0.5, 1.0]),
                )],
                opacity: 0.75,
                enabled: true,
                ..OutputKernelOp::default()
            },
        ],
        overlays: vec![
            OutputOverlay {
                id: "badge_solid".to_owned(),
                kind: OverlayKind::Solid,
                stage: OverlayStage::PostGrade,
                rect_norm: [0.02, 0.02, 0.2, 0.2],
                params: solid_params,
                opacity: 0.9,
                duration_flicks: FLICKS_PER_SECOND * 2,
                ..OutputOverlay::default()
            },
            OutputOverlay {
                id: "badge_shape".to_owned(),
                kind: OverlayKind::Shape,
                stage: OverlayStage::PostGrade,
                rect_norm: [0.6, 0.1, 0.35, 0.35],
                params: shape_params,
                opacity: 1.0,
                duration_flicks: FLICKS_PER_SECOND * 2,
                ..OutputOverlay::default()
            },
        ],
        ..OutputGraph::default()
    };

    proj.sequences[0].world = Some(World {
        frame: SpatialFrame::MetricYUp,
        fps: Some(24.0),
        seconds: Some(2.0),
        physics: Some(Box::new(phys)),
        output: Some(Box::new(output)),
        ..World::default()
    });

    let ws = CompiledWorldsheet::compile(&proj, Catalog::builtin(), Some("main"))
        .expect("compile GPU OutputGraph parity world");
    let comp_cpu = Compositor::from_worldsheet(
        &ws,
        &ComposeOptions {
            sequence: Some("main".to_owned()),
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("cpu compositor");
    let comp_gpu = Compositor::from_worldsheet(
        &ws,
        &ComposeOptions {
            sequence: Some("main".to_owned()),
            accel: gauge_compose::Accel::Always,
            ..ComposeOptions::default()
        },
    )
    .expect("gpu compositor");

    // Sample single-cut time (0.25s) and mid-transition time (1.0s).
    for t_s in [0.25, 1.0] {
        let t = Time::from_seconds(t_s).unwrap();
        let cpu_f = comp_cpu.frame(t, 1.0);
        let gpu_f = comp_gpu.frame(t, 1.0);
        assert_eq!(cpu_f.rgba.len(), gpu_f.rgba.len());
        let mut max_diff = 0u8;
        let mut sum_diff = 0u64;
        for (&a, &b) in cpu_f.rgba.iter().zip(&gpu_f.rgba) {
            let d = a.abs_diff(b);
            max_diff = max_diff.max(d);
            sum_diff += u64::from(d);
        }
        let mean_diff = sum_diff as f64 / cpu_f.rgba.len().max(1) as f64;
        assert!(
            max_diff <= 12 && mean_diff < 1.0,
            "GPU OutputGraph must match CPU reference at t={t_s}s: max_diff={max_diff}, mean_diff={mean_diff:.4}"
        );
    }
    if gauge_gpu::shared().is_some() {
        let t = Time::from_seconds(1.0).unwrap();
        assert!(
            comp_gpu.draws_on_gpu(t, 1.0),
            "trackless OutputGraph must execute on GPU when GPU is available; why={:?}",
            comp_gpu.why_on_cpu(t, 1.0)
        );
    }
}

#[test]
fn trackless_world_ids_palette_radiance_scene_at_and_twists_parity() {
    use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{LightDecl, LightKind, ObserverCut, OutputGraph};

    let doc = "gauge 1\n\nproject name=\"WorldPr5Parity\"\n\nsequence main rate=24 size=128x96 metres=2.0 audio=48000\n";
    let mut proj = gauge_lang::parse_document(doc, Catalog::builtin())
        .expect("parse empty seq")
        .project;
    assert!(proj.sequences[0].tracks.is_empty());

    let mut phys = PhysicsSystem {
        gravity: [0.0, 0.0, 0.0],
        ground_y: None,
        substeps: 2,
        ..PhysicsSystem::default()
    };
    // Moving SimEnv RigidBody on the left (`x = -0.65, z = 0.0`), velocity vx = +1.5 m/s.
    phys.domains.push(PhysicsDomainSpec::RigidBody {
        id: "moving_box".to_owned(),
        collider: ColliderDecl::Box {
            half_extents: [0.35, 0.35, 0.25],
        },
        mass: 2.0,
        pose: Se3::from_translation([-0.65, 0.0, 0.0]),
        linear_vel: [1.5, 0.0, 0.0],
        angular_vel: [0.0, 0.25, 0.0],
        friction: 0.5,
        restitution: 0.1,
        color: [0.2, 0.75, 0.3],
        is_static: false,
    });
    // Procedural VisualMesh on the right (`x = +0.65, z = 0.0`).
    let hero_graph = GeoGraphSpec {
        nodes: vec![GeoNode {
            id: "box0".to_owned(),
            op: GeoOp::SeedBox {
                size: [0.7, 0.7, 0.5],
                divs: [1, 1, 1],
            },
        }],
        output: "box0".to_owned(),
    };
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "hero_mesh".to_owned(),
        asset_path: None,
        geo_graph: Some(hero_graph),
        pose: Se3::from_translation([0.65, 0.0, 0.0]),
        scale: [1.0, 1.0, 1.0],
        is_environment_shell: false,
        material_override: Some("plastic".to_owned()),
        props: None,
    });
    phys.lights.push(LightDecl {
        id: "key_point".to_owned(),
        kind: LightKind::Point,
        pose: Se3::from_translation([0.0, 2.0, 2.0]),
        color_rgb: [1.0, 0.95, 0.9],
        intensity: 6.0,
        radius_m: Some(0.25),
        spot_cone_deg: None,
        environment_path: None,
        shadow: false,
        ..Default::default()
    });
    phys.sensors.push(SensorDecl {
        id: "cam_a".to_owned(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 0.0, 3.0]),
        mount_domain: None,
        width: Some(128),
        height: Some(96),
        fov_y_deg: Some(50.0),
        toric: None,
    });
    phys.sensors.push(SensorDecl {
        id: "cam_b".to_owned(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([1.0, 0.0, 3.0]),
        mount_domain: None,
        width: Some(128),
        height: Some(96),
        fov_y_deg: Some(50.0),
        toric: None,
    });

    let output = OutputGraph {
        cuts: vec![
            ObserverCut {
                id: "cut_a".to_owned(),
                observer_id: "cam_a".to_owned(),
                out_start_flicks: 0,
                duration_flicks: FLICKS_PER_SECOND / 2,
                world_start_flicks: 0,
                ..ObserverCut::default()
            },
            ObserverCut {
                id: "cut_b".to_owned(),
                observer_id: "cam_b".to_owned(),
                out_start_flicks: FLICKS_PER_SECOND / 2,
                duration_flicks: FLICKS_PER_SECOND / 2,
                world_start_flicks: FLICKS_PER_SECOND / 2,
                ..ObserverCut::default()
            },
        ],
        ..OutputGraph::default()
    };
    proj.sequences[0].world = Some(World {
        frame: SpatialFrame::MetricYUp,
        fps: Some(24.0),
        seconds: Some(1.0),
        physics: Some(Box::new(phys)),
        output: Some(Box::new(output)),
        ..World::default()
    });

    let ws = CompiledWorldsheet::compile(&proj, Catalog::builtin(), Some("main"))
        .expect("compile PR 5 parity world");
    let comp_ids = Compositor::from_worldsheet(
        &ws,
        &ComposeOptions {
            sequence: Some("main".to_owned()),
            pass: Pass::Ids,
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("ids compositor");

    let ids = comp_ids.ids();
    let box_rgb = ids
        .iter()
        .find(|(name, _)| name == "moving_box")
        .map(|(_, c)| *c)
        .expect("Compositor::ids() must contain SimEnv moving_box");
    let hero_rgb = ids
        .iter()
        .find(|(name, _)| name == "hero_mesh")
        .map(|(_, c)| *c)
        .expect("Compositor::ids() must contain VisualMesh hero_mesh");
    assert_ne!(box_rgb, hero_rgb);

    // 1) Pass::Ids pixel colors match Compositor::ids() for BOTH SimEnv and VisualMesh.
    let ids_frame = comp_ids.frame(Time::ZERO, 1.0);
    let left_px = pixel_rgb(&ids_frame, 38, 48);
    let right_px = pixel_rgb(&ids_frame, 90, 48);
    for ch in 0..3 {
        assert!(
            left_px[ch].abs_diff(box_rgb[ch]) <= 2,
            "SimEnv Pass::Ids pixel {left_px:?} must match Compositor::ids() {box_rgb:?}"
        );
        assert!(
            right_px[ch].abs_diff(hero_rgb[ch]) <= 2,
            "VisualMesh Pass::Ids pixel {right_px:?} must match Compositor::ids() {hero_rgb:?}"
        );
    }

    // 2) Matte targeting SimEnv `moving_box` selects left box and rejects right VisualMesh.
    let comp_matte = Compositor::from_worldsheet(
        &ws,
        &ComposeOptions {
            sequence: Some("main".to_owned()),
            matte: vec!["moving_box".to_owned()],
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("matte compositor");
    let matte_frame = comp_matte.frame(Time::ZERO, 1.0);
    assert!(
        pixel_rgb(&matte_frame, 38, 48)[0] > 240 && pixel_rgb(&matte_frame, 90, 48)[0] < 10,
        "matte must isolate SimEnv moving_box: left={:?} right={:?}",
        pixel_rgb(&matte_frame, 38, 48),
        pixel_rgb(&matte_frame, 90, 48)
    );

    // 3) scene_radiance & scene_radiance_parts cover BOTH SimEnv and VisualMesh on trackless world.
    let rad = comp_ids.scene_radiance(Time::ZERO, 1.0);
    let parts = comp_ids.scene_radiance_parts(Time::ZERO, 1.0);
    let idx_left = 48 * 128 + 38;
    let idx_right = 48 * 128 + 90;
    assert!(rad.alpha[idx_left] > 0.9 && rad.alpha[idx_right] > 0.9);
    assert!(
        rad.rgb[idx_left * 3 + 1] > 0.01 && rad.rgb[idx_right * 3] > 0.01,
        "scene_radiance must light both SimEnv and VisualMesh"
    );
    assert!(
        parts.albedo[idx_left * 3 + 1] > 0.2 && parts.albedo[idx_right * 3] > 0.2,
        "scene_radiance_parts must emit non-zero albedo for both domains"
    );
    assert!(
        parts.pbr[idx_left * 4].is_finite() && parts.pbr[idx_right * 4].is_finite(),
        "scene_radiance_parts must emit finite PBR finish for both domains"
    );

    // 4) scene_at honors active OutputGraph cuts and exact MetricYUp SI meter units (mpfh = 2.0).
    let scene_a = comp_ids.scene_at(Time::ZERO, 1.0);
    let scene_b = comp_ids.scene_at(Time::from_seconds(0.6).unwrap(), 1.0);
    assert_eq!(scene_a.camera_clip.as_deref(), Some("cam_a"));
    assert_eq!(scene_b.camera_clip.as_deref(), Some("cam_b"));
    assert!(
        (scene_a.camera.eye[2] - 3.0).abs() < 1e-6 && (scene_b.camera.eye[0] - 1.0).abs() < 1e-6,
        "scene_at MetricYUp camera eye must be in exact SI meters: a={:?} b={:?}",
        scene_a.camera.eye,
        scene_b.camera.eye
    );
    assert!(
        scene_a.lights.iter().any(|l| matches!(
            l,
            gauge_compose::SceneLight::Point { place, radius, .. }
            if (place[1] - 2.0).abs() < 1e-6 && (place[2] - 2.0).abs() < 1e-6 && (*radius - 0.25).abs() < 1e-6
        )),
        "scene_at must expose Layer-P Point light in exact SI meters: {:?}",
        scene_a.lights
    );

    // 5) physics_twists_at returns SimEnv RigidBody velocity in MetricYUp SI m/s.
    let twists = comp_ids.physics_twists_at(Time::ZERO);
    let tw = twists
        .get("moving_box")
        .expect("physics_twists_at must include SimEnv RigidBody moving_box");
    assert!(
        (tw.v[0] - 1.5).abs() < 1e-3 && (tw.omega[1] - 0.25).abs() < 1e-3,
        "SimEnv twist must match MetricYUp SI m/s & rad/s, got {tw:?}"
    );

    // 6) mesh_aovs exposes canonical domain names (not `sim_env:entity:*`).
    let aovs = comp_ids.mesh_aovs(Time::ZERO, 1.0);
    assert!(
        aovs.clips.iter().any(|c| c == "moving_box") && aovs.clips.iter().any(|c| c == "hero_mesh"),
        "mesh_aovs.clips must use canonical domain names, got {:?}",
        aovs.clips
    );
}

#[test]
fn wave3c_1a_layer_p_visual_mesh_props_toric_visual_text_lights_and_parent_hierarchy() {
    use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{
        AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ControlAnnotation, LightDecl,
        LightKind, ObserverCut, OutputGraph, ToricFramingDecl, VisualMeshProps,
    };
    use std::collections::BTreeMap;

    let box_graph = |size: [f64; 3]| GeoGraphSpec {
        nodes: vec![GeoNode {
            id: "b".to_owned(),
            op: GeoOp::SeedBox {
                size,
                divs: [1, 1, 1],
            },
        }],
        output: "b".to_owned(),
    };

    // Part A: Parent-child SE(3) composition + dynamic SimEnv prop coupling + enabled=false +
    // opacity + surface_shader + Ambient/SH/Bounce lights + animated light intensity + VisualText.
    let doc = "gauge 1\n\nproject name=\"Wave3C1AComplete\"\n\nsequence main rate=24 size=160x120 audio=48000\n";
    let mut proj = gauge_lang::parse_document(doc, Catalog::builtin())
        .expect("parse empty seq")
        .project;
    assert!(proj.sequences[0].tracks.is_empty());

    let mut phys = PhysicsSystem {
        gravity: [0.0, 0.0, 0.0],
        ground_y: None,
        substeps: 2,
        ..PhysicsSystem::default()
    };
    // Moving RigidBody paired with same-ID VisualMesh (`parent_pod`) drifting right at vx = +1.0 m/s.
    phys.domains.push(PhysicsDomainSpec::RigidBody {
        id: "parent_pod".into(),
        collider: ColliderDecl::Box {
            half_extents: [0.22, 0.22, 0.22],
        },
        mass: 1.0,
        pose: Se3::from_translation([-0.55, 0.0, 0.0]),
        linear_vel: [1.0, 0.0, 0.0],
        angular_vel: [0.0; 3],
        friction: 0.4,
        restitution: 0.1,
        color: [0.2, 0.2, 0.2],
        is_static: false,
    });
    // High-res VisualMesh coupled to `parent_pod` with custom bright red surface_shader.
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "parent_pod".into(),
        asset_path: None,
        geo_graph: Some(box_graph([0.44, 0.44, 0.44])),
        pose: Se3::from_translation([-0.55, 0.0, 0.0]),
        scale: [1.0, 1.0, 1.0],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([0.05, 0.05, 0.95]),
            emissive: Some(0.9),
            surface_shader: Some("vec4(0.95, 0.05, 0.05, 1.0)".into()),
            ..Default::default()
        })),
    });
    // Child mesh parented to `parent_pod` at local +0.65m Y (bright emissive green) -> follows dynamic parent!
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "child_beacon".into(),
        asset_path: None,
        geo_graph: Some(box_graph([0.36, 0.36, 0.36])),
        pose: Se3::from_translation([0.0, 0.65, 0.0]),
        scale: [1.0, 1.0, 1.0],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            parent: Some("parent_pod".into()),
            color_rgb: Some([0.1, 0.95, 0.2]),
            emissive: Some(1.0),
            ..Default::default()
        })),
    });
    // Disabled mesh right at camera center: must NOT render!
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "hidden_blocker".into(),
        asset_path: None,
        geo_graph: Some(box_graph([2.0, 2.0, 0.2])),
        pose: Se3::from_translation([0.0, 0.0, 1.2]),
        scale: [1.0, 1.0, 1.0],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([0.9, 0.9, 0.9]),
            emissive: Some(1.0),
            enabled: Some(false),
            ..Default::default()
        })),
    });
    // Relightable white slab on the right (+0.75, 0.0, 0.0) lit by SH + animated directional light.
    phys.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "lit_slab".into(),
        asset_path: None,
        geo_graph: Some(box_graph([0.5, 0.5, 0.2])),
        pose: Se3::from_translation([0.75, 0.0, 0.0]),
        scale: [1.0, 1.0, 1.0],
        is_environment_shell: false,
        material_override: Some("matte".into()),
        props: Some(Box::new(VisualMeshProps {
            color_rgb: Some([0.9, 0.9, 0.9]),
            roughness: Some(0.9),
            ..Default::default()
        })),
    });
    // 3D VisualText banner in the lower half of the frame (`y = -0.65`, bright yellow).
    phys.domains.push(PhysicsDomainSpec::VisualText {
        id: "banner_txt".into(),
        text: "GAUGE".into(),
        pose: Se3::from_translation([0.0, -0.65, 0.2]),
        scale: [1.0, 1.0, 1.0],
        parent: None,
        font: None,
        size_m: 0.42,
        color_rgb: [1.0, 0.95, 0.1],
        opacity: 1.0,
        enabled: true,
    });
    // Camera at z = +3.2 looking along -Z.
    phys.sensors.push(SensorDecl {
        id: "cam0".into(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 0.0, 3.2]),
        mount_domain: None,
        width: Some(160),
        height: Some(120),
        fov_y_deg: Some(50.0),
        toric: None,
    });
    let mut sh = [0.0; 27];
    sh[0] = 0.08;
    sh[9] = 0.08;
    sh[18] = 0.12;
    phys.lights.push(LightDecl {
        id: "key_anim".into(),
        kind: LightKind::Directional,
        pose: Se3::from_translation([0.5, 1.0, 2.5]),
        color_rgb: [1.0, 1.0, 1.0],
        intensity: 0.2,
        shadow: true,
        shadow_strength: Some(0.5),
        ..Default::default()
    });
    phys.lights.push(LightDecl {
        id: "probe_sh".into(),
        kind: LightKind::Sh,
        color_rgb: [1.0, 1.0, 1.0],
        intensity: 1.0,
        sh_coeffs: Some(sh),
        ..Default::default()
    });
    phys.lights.push(LightDecl {
        id: "amb_fill".into(),
        kind: LightKind::Ambient,
        color_rgb: [0.04, 0.04, 0.05],
        intensity: 1.0,
        ..Default::default()
    });
    phys.lights.push(LightDecl {
        id: "bounce_gi".into(),
        kind: LightKind::Bounce,
        intensity: 0.25,
        ..Default::default()
    });
    // Animate key_anim intensity from 0.2 at t=0s to 2.2 at t=0.5s.
    phys.annotations.push(ControlAnnotation {
        id: "key_ramp".into(),
        domain: "key_anim".into(),
        port: "intensity".into(),
        t_flicks: 0,
        duration_flicks: Some(FLICKS_PER_SECOND),
        value: AnnotationValue::Curve(vec![(0, vec![0.2]), (FLICKS_PER_SECOND / 2, vec![2.2])]),
        interpolation: AnnotationInterpolation::Linear,
        origin: AnnotationOrigin::UserControl,
        tags: BTreeMap::new(),
    });

    proj.sequences[0].world = Some(World {
        frame: SpatialFrame::MetricYUp,
        fps: Some(24.0),
        seconds: Some(1.0),
        physics: Some(Box::new(phys)),
        output: Some(Box::new(OutputGraph {
            cuts: vec![ObserverCut {
                id: "c0".into(),
                observer_id: "cam0".into(),
                out_start_flicks: 0,
                duration_flicks: FLICKS_PER_SECOND,
                world_start_flicks: 0,
                ..ObserverCut::default()
            }],
            ..OutputGraph::default()
        })),
        ..World::default()
    });

    let ws = CompiledWorldsheet::compile(&proj, Catalog::builtin(), Some("main"))
        .expect("compile Wave 3C 1A world");
    let comp_pic = Compositor::from_worldsheet(
        &ws,
        &ComposeOptions {
            sequence: Some("main".into()),
            pass: Pass::Picture,
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("picture compositor");
    let comp_ids = Compositor::from_worldsheet(
        &ws,
        &ComposeOptions {
            sequence: Some("main".into()),
            pass: Pass::Ids,
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("ids compositor");

    let f0 = comp_pic.frame(Time::ZERO, 1.0);
    let f_mid = comp_pic.frame(Time::from_seconds(0.5).unwrap(), 1.0);

    // 1) Hidden blocker is NOT drawn, and surface_shader red parent_pod moves right with SimEnv RigidBody.
    let red_centroid_x = |frame: &gauge_compose::Frame| -> f64 {
        let (mut sum_x, mut count) = (0.0, 0usize);
        for y in 40..80 {
            for x in 10..150 {
                let px = pixel_rgb(frame, x, y);
                if px[0] > 200
                    && px[0] > px[1].saturating_add(100)
                    && px[0] > px[2].saturating_add(100)
                {
                    sum_x += x as f64;
                    count += 1;
                }
            }
        }
        assert!(
            count > 10,
            "expected surface_shader red parent_pod pixels (got count={count})"
        );
        sum_x / count as f64
    };
    let green_centroid_x = |frame: &gauge_compose::Frame| -> f64 {
        let (mut sum_x, mut count) = (0.0, 0usize);
        for y in 5..60 {
            for x in 10..150 {
                let px = pixel_rgb(frame, x, y);
                if px[1] > 200
                    && px[1] > px[0].saturating_add(60)
                    && px[1] > px[2].saturating_add(30)
                {
                    sum_x += x as f64;
                    count += 1;
                }
            }
        }
        assert!(
            count > 10,
            "expected emissive green child_beacon pixels (got count={count})"
        );
        sum_x / count as f64
    };
    let rx0 = red_centroid_x(&f0);
    let rx1 = red_centroid_x(&f_mid);
    let gx0 = green_centroid_x(&f0);
    let gx1 = green_centroid_x(&f_mid);
    assert!(
        rx1 > rx0 + 12.0,
        "coupled VisualMesh parent_pod must move right with RigidBody: x0={rx0:.1} x1={rx1:.1}"
    );
    assert!(
        gx1 > gx0 + 12.0 && (gx1 - rx1).abs() < 4.0,
        "child_beacon parented to dynamic parent_pod must follow it: gx0={gx0:.1} gx1={gx1:.1} rx1={rx1:.1}"
    );

    // 2) Animated directional light brightens lit_slab at t=0.5s vs t=0s.
    let slab_px0 = pixel_rgb(&f0, 112, 60);
    let slab_px1 = pixel_rgb(&f_mid, 112, 60);
    assert!(
        slab_px1[0] > slab_px0[0].saturating_add(40),
        "animated key_anim intensity must brighten lit_slab: t0={slab_px0:?} t0.5={slab_px1:?}"
    );

    // 3) VisualText (`banner_txt`) renders bright yellow pixels in lower frame & registers in Compositor::ids().
    let mut yellow_text_px = 0usize;
    for y in 75..118 {
        for x in 20..140 {
            let px = pixel_rgb(&f0, x, y);
            if px[0] > 180 && px[1] > 170 && px[2] < 80 {
                yellow_text_px += 1;
            }
        }
    }
    assert!(
        yellow_text_px > 12,
        "VisualText banner_txt must render bright yellow glyphs in 3D, got {yellow_text_px} px"
    );
    assert!(
        comp_ids.ids().iter().any(|(name, _)| name == "banner_txt"),
        "Compositor::ids() must register VisualText banner_txt"
    );

    // Part B: Toric camera framing automatically aims and centers an off-axis target.
    let mut proj_toric = gauge_lang::parse_document(doc, Catalog::builtin())
        .expect("parse toric seq")
        .project;
    let mut phys_t = PhysicsSystem {
        gravity: [0.0; 3],
        ground_y: None,
        substeps: 1,
        ..PhysicsSystem::default()
    };
    phys_t.domains.push(PhysicsDomainSpec::VisualMesh {
        id: "off_axis_target".into(),
        asset_path: None,
        geo_graph: Some(box_graph([0.6, 1.0, 0.6])),
        pose: Se3::from_translation([5.0, 0.5, -2.0]),
        scale: [1.0, 1.0, 1.0],
        is_environment_shell: false,
        material_override: None,
        props: Some(Box::new(VisualMeshProps {
            fit_height: Some(1.0),
            color_rgb: Some([0.95, 0.15, 0.85]),
            emissive: Some(1.0),
            ..Default::default()
        })),
    });
    // Raw camera at origin looking along -Z would completely miss `off_axis_target` at x = +5m,
    // but Toric `look_at + framing=medium` aims and frames it right in the center!
    phys_t.sensors.push(SensorDecl {
        id: "cam_toric".into(),
        kind: SensorKind::Camera,
        pose: Se3::from_translation([0.0, 0.5, 3.0]),
        mount_domain: None,
        width: Some(160),
        height: Some(120),
        fov_y_deg: Some(50.0),
        toric: Some(ToricFramingDecl {
            look_at: "off_axis_target".into(),
            framing: Some("medium".into()),
            headroom: Some(0.12),
            frame_x: Some(0.0),
            avoid: Some("bottom".into()),
        }),
    });
    proj_toric.sequences[0].world = Some(World {
        frame: SpatialFrame::MetricYUp,
        fps: Some(24.0),
        seconds: Some(1.0),
        physics: Some(Box::new(phys_t)),
        output: Some(Box::new(OutputGraph {
            cuts: vec![ObserverCut {
                id: "c0".into(),
                observer_id: "cam_toric".into(),
                out_start_flicks: 0,
                duration_flicks: FLICKS_PER_SECOND,
                world_start_flicks: 0,
                ..ObserverCut::default()
            }],
            ..OutputGraph::default()
        })),
        ..World::default()
    });
    let ws_t = CompiledWorldsheet::compile(&proj_toric, Catalog::builtin(), Some("main"))
        .expect("compile Toric world");
    let comp_t = Compositor::from_worldsheet(
        &ws_t,
        &ComposeOptions {
            sequence: Some("main".into()),
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        },
    )
    .expect("toric compositor");
    let ft = comp_t.frame(Time::ZERO, 1.0);
    let center_t = pixel_rgb(&ft, 80, 60);
    assert!(
        center_t[0] > 200
            && center_t[2] > 200
            && center_t[0] > center_t[1].saturating_add(80)
            && center_t[2] > center_t[1].saturating_add(80),
        "Toric framing must center off-axis magenta target in frame center, got {center_t:?}"
    );
}
