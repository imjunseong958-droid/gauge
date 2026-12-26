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
    let doc_src = format!(
        r#"gauge 1

project name="UnifiedZBuf"

sequence main rate=24 size=160x90 audio=48000
  track v1 video
    clip blue_box gen=mesh@1 at=0f dur=24f
      set kind=box width=0.55 height=0.55 length=0.1 color=#1030ff x={mesh_x_legacy} y=0 z={mesh_z_legacy}
"#
    );
    let mut project = gauge_lang::parse_document(&doc_src, Catalog::builtin())
        .expect("parse zbuf project")
        .project;
    let mut world = World::metric_y_up();
    world.fps = Some(24.0);
    world.seconds = Some(1.0);
    world.physics = Some(Box::new(PhysicsSystem {
        gravity: [0.0, 0.0, 0.0],
        ground_y: Some(-50.0),
        substeps: 1,
        domains: vec![PhysicsDomainSpec::RigidBody {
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
        }],
        ports: Vec::new(),
        sensors: Vec::new(),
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
  track v1 video
    clip mesh_bg gen=mesh@1 at=0f dur=24f
      set kind=box width=0.5 height=0.5 length=0.1 color=#1030ff x=-0.15 y=-0.25 z=0.20
"#;
    let mut project = gauge_lang::parse_document(doc_src, Catalog::builtin())
        .expect("parse metric aov doc")
        .project;
    project.sequences[0].metres = Some(2.0);
    let mut world = World::metric_y_up();
    world.fps = Some(24.0);
    world.seconds = Some(1.0);
    world.physics = Some(Box::new(PhysicsSystem {
        gravity: [0.0; 3],
        ground_y: Some(-50.0),
        substeps: 1,
        domains: vec![PhysicsDomainSpec::RigidBody {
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
        }],
        ports: Vec::new(),
        sensors: Vec::new(),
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
    if let Some(PhysicsDomainSpec::RigidBody { pose, .. }) = leg_world
        .physics
        .as_deref_mut()
        .and_then(|p| p.domains.first_mut())
    {
        *pose = Se3::from_translation([0.175, -0.25, -0.10]);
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
    let mut proj_red = build_zbuf_project(0.35, 0.35, 0.0, 0.0);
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

    // Part B: 3D transition between two 3D mesh clips BEHIND a SimEnv slab must stay Z-occluded!
    let trans_doc = r#"gauge 1

project name="TransitionZTest"

sequence main rate=24 size=160x90 audio=48000
  track v1 video
    clip blue_a gen=mesh@1 at=0f dur=16f
      set kind=box width=0.55 height=0.55 length=0.1 color=#1030ff x=0 y=0 z=0.35
    clip green_b gen=mesh@1 at=16f dur=16f
      set kind=box width=0.55 height=0.55 length=0.1 color=#10dd40 x=0 y=0 z=0.35
    transition t1 from=blue_a to=green_b fx=kernel.transition@1 dur=8f
"#;
    let mut proj_t = gauge_lang::parse_document(trans_doc, Catalog::builtin())
        .expect("parse transition doc")
        .project;
    proj_t.sequences[0].world = proj_red.sequences[0].world.take();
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
