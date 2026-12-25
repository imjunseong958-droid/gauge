//! Phase 4 cross-crate bidirectional 240 Hz `gauge-sim::CoupledPhsWorld` <-> 48 kHz
//! `gauge-audio::atomic::MultirateDiracBridge` integration test.
//!
//! Demonstrates the complete 4D unified physics loop with zero extra crate wires:
//! 1. Macro -> Audio: a 240 Hz rigid body in `CoupledPhsWorld` strikes/drives a 48 kHz 3D DEC
//!    elastic plate through a symplectic Dirac coupling port, generating finite modal audio.
//! 2. Audio -> Macro: a strongly vibrating 48 kHz 3D DEC modal body pushes back through the same
//!    Dirac port, transferring acoustic recoil impulse onto a resting 240 Hz `CoupledPhsWorld`
//!    rigid body and setting it in physical motion.

use gauge_audio::atomic::{
    build_rectangular_plate_mesh, compile_dec_mesh_to_modal, AtomicNetwork, DecCompileSpec,
    ModalField, MultirateDiracBridge, Port,
};
use gauge_sim::port_hamiltonian::{CoupledPhsWorld, CouplingPort, PhsRigidBody, PortEndpoint};
use gauge_sim::surface::SurfaceMeshSpec;

fn build_dec_plate_network(initial_mode0_vel: f64) -> AtomicNetwork {
    let (pos, tris, pinned) = build_rectangular_plate_mesh(6, 5, 0.32, 0.24, true);
    let data = compile_dec_mesh_to_modal(
        &pos,
        &tris,
        &pinned,
        DecCompileSpec {
            k_stretch: 0.25,
            k_bend: 0.85,
            freq_scale_hz: 190.0,
            decay_base: 0.0,
            decay_hf: 0.0,
            num_modes: 12,
            airy_channels: 2,
            airy_rank: 2,
            airy_strength: 0.35,
        },
    )
    .expect("compile DEC plate");
    let k = data.omega.len();
    let center_v = (5 / 2) * 6 + (6 / 2);
    let phi: Vec<f64> = (0..k)
        .map(|m| data.mode_shapes[m][center_v] * 2.5)
        .collect();
    let mut modal = ModalField::new(
        data.omega,
        vec![0.0; k],
        data.airy,
        vec![(Port::grounded(1), phi)],
        vec![1.0; k],
    );
    modal.v[0] = initial_mode0_vel;
    let mut net = AtomicNetwork::new(2, 1);
    net.add_modal(modal);
    net
}

fn build_240hz_phs_world(initial_vz: f64) -> CoupledPhsWorld {
    // Minimal 4-vertex DEC patch pinned at corners + 1 dynamic rigid mallet body (`mass = 0.25 kg`).
    let rest_pos = vec![
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.0, 0.2, 0.0],
        [0.2, 0.2, 0.0],
    ];
    let tris = vec![[0, 1, 2], [1, 3, 2]];
    let mut spec = SurfaceMeshSpec::try_new(rest_pos, tris, 2_940_000).expect("surface spec");
    spec.pinned = vec![true, true, true, true];
    let state = spec.initial_state();
    let mallet = PhsRigidBody {
        position: [0.1, 0.1, 0.0],
        velocity: [0.0, 0.0, initial_vz],
        mass: 0.25,
        damping: 0.0,
    };
    let port = CouplingPort {
        a: PortEndpoint::RigidBody(0),
        b: PortEndpoint::SurfaceVertex(0),
        rest_offset: [0.1, 0.1, 0.0],
        stiffness: 15.0,
        damping: 0.0,
    };
    CoupledPhsWorld::new(vec![mallet], spec, state, vec![port]).expect("CoupledPhsWorld")
}

#[test]
fn bidirectional_240hz_phs_world_and_48khz_atomic_dec_plate() {
    let dt_macro = 1.0 / 240.0;

    // Direction 1: 240 Hz macro mallet in CoupledPhsWorld excites 48 kHz 3D DEC plate.
    let mut world = build_240hz_phs_world(1.8);
    let mut bridge = MultirateDiracBridge::attach(
        build_dec_plate_network(0.0),
        1,
        world.bodies[0].mass,
        1.2e4,
        0.0,
        240.0,
    )
    .expect("attach bridge");

    let mut audio = vec![0.0f32; bridge.substeps_per_macro];
    let mut audio_energy = 0.0f64;
    let mut max_step_drift = 0.0f64;

    for _ in 0..24 {
        let phs_rep = world.step(dt_macro, 64, 1e-12).expect("phs step");
        assert!(phs_rep.converged && phs_rep.balance_residual < 1e-10);
        // Sync macro velocity into the 48 kHz Dirac bridge and advance 200 audio substeps.
        bridge.set_macro_state(world.bodies[0].position[2], world.bodies[0].velocity[2]);
        let rep = bridge.step_macro(0.0, &mut audio);
        max_step_drift = max_step_drift.max(rep.energy_rel_drift);
        // Feed acoustic recoil velocity back into the 240 Hz PHS rigid body!
        world.bodies[0].position[2] = rep.macro_pos;
        world.bodies[0].velocity[2] = rep.macro_vel;
        for &s in &audio {
            assert!(s.is_finite());
            audio_energy += f64::from(s) * f64::from(s);
        }
    }
    assert!(
        max_step_drift < 1e-9,
        "240 Hz <-> 48 kHz Dirac bridge step drift must stay < 1e-9, got {max_step_drift:.3e}"
    );
    assert!(
        audio_energy > 1e-4,
        "240 Hz rigid mallet must excite audible 48 kHz DEC plate vibration, got {audio_energy:.3e}"
    );

    // Direction 2: Vibrating 48 kHz 3D DEC plate pushes back on a RESTING 240 Hz PHS body!
    let mut world_rest = build_240hz_phs_world(0.0);
    let mut bridge_rev = MultirateDiracBridge::attach(
        build_dec_plate_network(8.0),
        1,
        world_rest.bodies[0].mass,
        1.2e4,
        0.0,
        240.0,
    )
    .expect("attach reverse bridge");

    let mut peak_body_vel = 0.0f64;
    for _ in 0..16 {
        let _ = world_rest.step(dt_macro, 64, 1e-12).expect("phs step");
        bridge_rev.set_macro_state(
            world_rest.bodies[0].position[2],
            world_rest.bodies[0].velocity[2],
        );
        let rep = bridge_rev.step_macro(0.0, &mut audio);
        world_rest.bodies[0].position[2] = rep.macro_pos;
        world_rest.bodies[0].velocity[2] = rep.macro_vel;
        peak_body_vel = peak_body_vel.max(world_rest.bodies[0].velocity[2].abs());
    }
    assert!(
        peak_body_vel > 1e-3,
        "48 kHz vibrating DEC plate must physically recoil resting 240 Hz rigid body, got peak_vel={peak_body_vel:.4e}"
    );
}

#[test]
fn world_env_caches_btm_edges_and_renders_atomic_foley_wav() {
    use gauge_audio::foley::{FoleyEvent, ModalMaterial};
    use gauge_geom::acoustics::{AcousticListener, AcousticScene};
    use gauge_geom::lie::Se3;
    use gauge_model::Time;
    use gauge_world::env::{EnvSpec, SimEnv};
    use gauge_world::sensors_foley::{MultimodalSensorRig, SensorSuiteSpec};

    const MINIMAL_URDF: &str = r#"<?xml version="1.0"?>
<robot name="acoustic_probe">
  <link name="base">
    <inertial><mass value="1.0"/><inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>
  </link>
</robot>"#;

    // Build a SimEnv with a concrete obstacle wall so AcousticBvhMesh caches convex diffracting edges.
    let spec: EnvSpec = serde_json::from_value(serde_json::json!({
        "name": "btm_atomic_foley_env",
        "urdf_xml": MINIMAL_URDF,
        "props": [{
            "name": "acoustic_wall",
            "entity_id": 1001,
            "shape": { "kind": "box", "half_extents": [1.0, 1.0, 0.1] },
            "mass": 0.0,
            "initial_pos": [0.0, 1.0, 0.0],
            "color": [0.7, 0.7, 0.7],
            "friction": 0.5,
            "restitution": 0.2,
            "acoustic_material": "concrete"
        }],
        "cameras": [{
            "name": "front",
            "width": 32,
            "height": 24,
            "fov_y_deg": 50.0,
            "eye": [-0.5, 1.0, 1.8],
            "target": [0.0, 1.0, 0.0]
        }]
    }))
    .expect("deserialize EnvSpec");

    let env = SimEnv::new(spec).expect("build SimEnv");
    let mesh = env.cached_acoustic_bvh_mesh();
    assert!(
        !mesh.diffracting_edges.is_empty(),
        "SimEnv AcousticBvhMesh must cache convex BTM diffracting edges"
    );

    // Verify synthesize_atomic_foley_spatial produces non-empty stereo PCM through MultirateDiracBridge + SPR + BTM!
    let mut scene = AcousticScene::new(&mesh.bvh, &mesh.normals);
    scene.diffracting_edges = Some(&mesh.diffracting_edges);
    let listener = AcousticListener::new(Se3::from_translation([-0.5, 1.0, 1.8]), [0.0; 3]);
    let events = vec![FoleyEvent::Impact {
        time: Time::ZERO,
        impulse: 4.5,
        position: [1.5, 1.0, -1.5],
        material: ModalMaterial::Metal,
        pitch_scale: 1.0,
    }];
    let pcm = gauge_audio::synthesize_atomic_foley_spatial(&events, 0.12, &scene, listener);
    let rms = (pcm
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / pcm.len() as f64)
        .sqrt();
    assert!(
        rms > 1e-4 && rms.is_finite(),
        "5-Atom multirate atomic foley must render audible stereo PCM around wall, rms={rms:.3e}"
    );

    // Also verify MultimodalSensorRig::render_atomic_foley_wav returns a valid RIFF WAV header.
    let rig = MultimodalSensorRig::new(SensorSuiteSpec::default(), 7);
    let wav = rig.render_atomic_foley_wav(&env, 0, 0.08);
    assert!(wav.len() > 44 && &wav[..4] == b"RIFF");
}
