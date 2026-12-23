//! Integration & mathematical invariant verification tests for `kerf_audio::atomic`.

use std::f64::consts::{PI, TAU};

use kerf_audio::atomic::{
    build_circular_membrane_modes, build_cymbal_mesh, build_twisted_sculpture_mesh,
    compile_dec_mesh_to_modal, render_atomic_graph, AtomicAutomationCurve, AtomicAutomationTarget,
    AtomicEventSpec, AtomicGraphSpec, AtomicNetwork, CircularMembraneSpec, CompiledAtomicGraph,
    DecCompileSpec, DecPortBindingSpec, Junction, MeshSourceSpec, ModalField, ModalFieldSpec,
    ModalRadiationProjection, OutputTapSpec, Port, PortLaw, PortLawKind, PortLawSpec, PortSpec,
    RmtDiffuseSpec, RmtDiffuseTail, StereoMicArray, Storage, StorageSpec, TaperedSpec, WaveLine,
};
use kerf_audio::studio::{run_studio_request, AudioStudioRequest};
use kerf_audio::{CHANNELS, RATE};

const SR: f64 = RATE as f64;

#[test]
fn rank_r_airy_qav_conserves_discrete_energy_to_machine_precision() {
    let (pos, tris, pinned) = build_cymbal_mesh(6, 12, 0.22);
    let mut data = compile_dec_mesh_to_modal(
        &pos,
        &tris,
        &pinned,
        DecCompileSpec {
            k_stretch: 0.02,
            k_bend: 1.0,
            freq_scale_hz: 220.0,
            decay_base: 0.0,
            decay_hf: 0.0,
            num_modes: 32,
            airy_channels: 8,
            airy_rank: 3,
            airy_strength: 0.25,
        },
    )
    .expect("compile DEC mesh");
    data.sigma.fill(0.0);

    let mut net = AtomicNetwork::new(2, 1);
    let mid = net.add_modal(ModalField::new(
        data.omega,
        data.sigma,
        data.airy,
        Vec::new(),
        vec![1.0; 32],
    ));
    net.modals[mid].v[0] = 3.5;
    net.modals[mid].v[1] = -2.2;
    net.modals[mid].v[2] = 1.8;
    net.modals[mid].sync_qav_from_q();

    let h0 = net.total_energy();
    let mut max_rel_err = 0.0f64;
    for _ in 0..24_000 {
        net.step(SR);
        let h = net.total_energy();
        max_rel_err = max_rel_err.max((h - h0).abs() / h0);
    }
    assert!(
        max_rel_err < 1e-11,
        "Rank-8 Airy QAV relative energy drift {max_rel_err:.3e} exceeded 1e-11"
    );
}

#[test]
fn gonzalez_discrete_gradient_unilateral_contact_conserves_energy() {
    let mut net = AtomicNetwork::new(3, 1);
    let omega: Vec<f64> = (1..=8).map(|i| TAU * 180.0 * i as f64).collect();
    let sigma = vec![0.0; 8];
    let phi = vec![0.6; 8];
    net.add_modal(ModalField::new(
        omega,
        sigma,
        Vec::new(),
        vec![(Port::grounded(2), phi)],
        vec![1.0; 8],
    ));
    let m_id = net.add_storage(Storage::capacitive(Port::grounded(1), 0.02));
    net.add_port_law(PortLaw::new(
        Port::diff(1, 2),
        PortLawKind::UnilateralContact {
            stiffness: 1.5e7,
            alpha: 1.5,
            beta: 0.0,
            gap: 0.0005,
            disp: 0.00045,
            drive_pos: 0.0,
            drive_vel: 0.0,
            rattle_gain: 0.0,
        },
        77,
    ));
    net.storages[m_id].e_prev = 4.0;
    let stats = net.compile().clone();
    // Single-body hammer + modal eliminates BOTH nodes analytically -> zero dense LU!
    assert_eq!(stats.max_core_dim, 0);
    assert_eq!(stats.eliminated_leaf_nodes, 1);
    assert_eq!(stats.eliminated_modal_nodes, 1);

    let h0 = net.total_energy();
    let mut max_rel_err = 0.0f64;
    for _ in 0..12_000 {
        net.step(SR);
        let h = net.total_energy();
        max_rel_err = max_rel_err.max((h - h0).abs() / h0);
    }
    assert!(
        max_rel_err < 1e-10,
        "Unilateral contact discrete energy drift {max_rel_err:.3e} exceeded 1e-10"
    );
}

#[test]
fn airy_qav_cascades_energy_from_low_modes_into_zero_high_modes() {
    let run_case = |use_airy: bool| -> f64 {
        let (pos, tris, pinned) = build_cymbal_mesh(7, 16, 0.22);
        let data = compile_dec_mesh_to_modal(
            &pos,
            &tris,
            &pinned,
            DecCompileSpec {
                k_stretch: 0.015,
                k_bend: 1.0,
                freq_scale_hz: 210.0,
                decay_base: 0.4,
                decay_hf: 0.05,
                num_modes: 64,
                airy_channels: if use_airy { 8 } else { 0 },
                airy_rank: 3,
                airy_strength: if use_airy { 0.35 } else { 0.0 },
            },
        )
        .expect("compile cymbal");
        let mut net = AtomicNetwork::new(2, 1);
        let mid = net.add_modal(ModalField::new(
            data.omega,
            data.sigma,
            data.airy,
            Vec::new(),
            vec![1.0; 64],
        ));
        for (i, slot) in net.modals[mid].v.iter_mut().enumerate().take(4) {
            *slot = 4.5 * if i % 2 == 0 { 1.0 } else { -0.85 };
        }
        net.modals[mid].sync_qav_from_q();
        let h_init = net.modals[mid].energy();
        let mut peak_hf_ratio = 0.0f64;
        for _ in 0..24_000 {
            net.step(SR);
            let hf = net.modals[mid].high_band_energy(3_000.0);
            peak_hf_ratio = peak_hf_ratio.max(hf / h_init.max(1e-18));
        }
        peak_hf_ratio
    };
    let lin = run_case(false);
    let qav = run_case(true);
    let boost_db = 10.0 * ((qav + 1e-15) / (lin + 1e-15)).log10();
    assert!(
        lin < 1e-12,
        "linear plate leaked into high modes: {lin:.3e}"
    );
    assert!(
        qav > 1e-4 && boost_db > 40.0,
        "Airy QAV must cascade energy into high modes (got {qav:.3e}, +{boost_db:.1} dB)"
    );
}

#[test]
fn asymmetric_bjt_ladder_circuit_is_strictly_passive_at_zero_input() {
    let mut net = AtomicNetwork::new(5, 4);
    let c_nom = 1.0 / (TAU * 900.0);
    let mut cap_ids = [0usize; 4];
    for (stage, slot) in cap_ids.iter_mut().enumerate() {
        let node = stage + 1;
        *slot = net.add_storage(Storage::capacitive(Port::grounded(node), c_nom));
        net.add_port_law(PortLaw::new(
            Port::grounded(node),
            PortLawKind::TanhJunction {
                i_sat: 1.0,
                v_t: 1.0,
                bias: 0.0,
                asym: 0.12 * if stage % 2 == 0 { 1.0 } else { -0.7 },
            },
            500 + stage as u64,
        ));
        net.add_port_law(PortLaw::new(
            Port::grounded(node),
            PortLawKind::LinearConductance { g: 0.04 },
            510 + stage as u64,
        ));
    }
    for stage in 0..3 {
        net.add_junction(Junction::Gyrator {
            a: Port::grounded(stage + 1),
            b: Port::grounded(stage + 2),
            g: -0.5,
        });
        net.add_port_law(PortLaw::new(
            Port::diff(stage + 1, stage + 2),
            PortLawKind::LinearConductance { g: 0.5 },
            520 + stage as u64,
        ));
    }
    net.add_junction(Junction::Gyrator {
        a: Port::grounded(1),
        b: Port::grounded(4),
        g: 1.8,
    });
    for &cid in &cap_ids {
        net.storages[cid].e_prev = 1.5;
    }
    let e_start = net.total_energy();
    let mut peak = 0.0f64;
    for _ in 0..4_800 {
        net.step(SR);
        peak = peak.max(net.total_energy());
    }
    let e_end = net.total_energy();
    assert!(e_end.is_finite() && e_end < e_start * 0.1 && peak <= e_start * 1.01);
}

#[test]
fn three_pass_compiler_reduces_snare_and_partitions_hybrid_islands() {
    // 1. Snare topology: 3 modals + 8 preloaded wires -> 34 full DOFs shrunk to 7x7 core!
    let n_wires = 8usize;
    let mut snare = AtomicNetwork::new(6 + 2 * n_wires, 1);
    let top = build_circular_membrane_modes(
        CircularMembraneSpec {
            f01_hz: 188.0,
            num_modes: 16,
            decay_base: 10.0,
            decay_hf: 2.0,
            lug_asymmetry: 0.02,
            qav_strength: 1.2e7,
            radius_m: 0.175,
            z_offset_m: 0.07,
            normal_z: 1.0,
        },
        &[(0.22, 0.35), (0.08, 0.0)],
    );
    snare.add_modal(ModalField::new(
        top.omega,
        top.sigma,
        top.airy,
        vec![
            (Port::grounded(2), top.port_phis[0].clone()),
            (Port::grounded(3), top.port_phis[1].clone()),
        ],
        top.readout,
    ));
    snare.add_modal(ModalField::new(
        vec![TAU * 310.0, TAU * 520.0],
        vec![16.0, 18.0],
        Vec::new(),
        vec![
            (Port::grounded(4), vec![0.6, 0.5]),
            (Port::grounded(4), vec![0.6, -0.5]),
        ],
        vec![0.4, 0.3],
    ));
    let mut bot_coords = vec![(0.06, 0.0)];
    for w in 0..n_wires {
        bot_coords.push((0.2 + 0.07 * w as f64, PI * (w % 2) as f64));
    }
    let bot = build_circular_membrane_modes(
        CircularMembraneSpec {
            f01_hz: 255.0,
            num_modes: 16,
            decay_base: 12.0,
            decay_hf: 2.2,
            lug_asymmetry: 0.02,
            qav_strength: 4.0e6,
            radius_m: 0.175,
            z_offset_m: -0.07,
            normal_z: -1.0,
        },
        &bot_coords,
    );
    let mut bot_ports = vec![(Port::grounded(5), bot.port_phis[0].clone())];
    for w in 0..n_wires {
        bot_ports.push((Port::grounded(6 + w), bot.port_phis[1 + w].clone()));
    }
    snare.add_modal(ModalField::new(
        bot.omega,
        bot.sigma,
        bot.airy,
        bot_ports,
        bot.readout,
    ));
    snare.add_junction(Junction::Gyrator {
        a: Port::grounded(3),
        b: Port::grounded(4),
        g: 52.0,
    });
    snare.add_junction(Junction::Gyrator {
        a: Port::grounded(5),
        b: Port::grounded(4),
        g: 48.0,
    });
    snare.add_port_law(PortLaw::new(
        Port::grounded(4),
        PortLawKind::LinearConductance { g: 2.2 },
        1,
    ));
    snare.add_storage(Storage::capacitive(Port::grounded(1), 0.014));
    snare.add_port_law(PortLaw::new(
        Port::diff(1, 2),
        PortLawKind::UnilateralContact {
            stiffness: 2.0e7,
            alpha: 1.5,
            beta: 0.0003,
            gap: 0.0005,
            disp: 0.0,
            drive_pos: 0.0,
            drive_vel: 0.0,
            rattle_gain: 0.0,
        },
        2,
    ));
    for w in 0..n_wires {
        let wn = 6 + n_wires + w;
        snare.add_storage(Storage::capacitive(Port::grounded(wn), 0.00022));
        snare.add_storage(Storage::inductive(Port::grounded(wn), 1e-6));
        snare.add_port_law(PortLaw::new(
            Port::diff(6 + w, wn),
            PortLawKind::UnilateralContact {
                stiffness: 1.6e6,
                alpha: 1.35,
                beta: 0.0004,
                gap: 0.0,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.5,
            },
            10 + w as u64,
        ));
    }
    let st = snare.compile().clone();
    assert_eq!(
        st.eliminated_leaf_nodes, 9,
        "stick + 8 wires must be eliminated"
    );
    assert_eq!(
        st.eliminated_modal_nodes, 9,
        "top strike + 8 bottom wire nodes must be eliminated"
    );
    assert_eq!(st.max_core_dim, 7, "34-DOF snare core must shrink to 7x7");

    // 2. Hybrid DEC Sculpture -> Tapered WaveLine Horn -> 4-Line FDN splits into 2 islands!
    let mut hyb = AtomicNetwork::new(9, 1);
    let (pos, tris, pinned) = build_twisted_sculpture_mesh(6, 5);
    let data = compile_dec_mesh_to_modal(
        &pos,
        &tris,
        &pinned,
        DecCompileSpec {
            k_stretch: 0.3,
            k_bend: 1.0,
            freq_scale_hz: 180.0,
            decay_base: 1.0,
            decay_hf: 2.0,
            num_modes: 12,
            airy_channels: 0,
            airy_rank: 0,
            airy_strength: 0.0,
        },
    )
    .expect("compile sculpture");
    let k = data.omega.len();
    hyb.add_modal(ModalField::new(
        data.omega,
        data.sigma,
        Vec::new(),
        vec![
            (Port::grounded(1), vec![1.0; k]),
            (Port::grounded(2), vec![0.8; k]),
        ],
        vec![1.0; k],
    ));
    hyb.add_junction(Junction::Gyrator {
        a: Port::grounded(2),
        b: Port::grounded(3),
        g: 1.5,
    });
    hyb.add_waveline(WaveLine::tapered(
        Port::grounded(3),
        Port::grounded(4),
        TaperedSpec {
            z_base: 1.0,
            areas: vec![1.0, 4.0, 12.0],
            total_delay_samples: 30.0,
            loss_gain: 0.96,
            lp_alpha: 0.2,
            burgers: 0.1,
        },
    ));
    hyb.add_port_law(PortLaw::new(
        Port::grounded(4),
        PortLawKind::LinearConductance { g: 4.0 },
        1,
    ));
    for i in 0..4 {
        let tap = 5 + i;
        hyb.add_junction(Junction::Gyrator {
            a: Port::grounded(4),
            b: Port::grounded(tap),
            g: 0.2,
        });
        hyb.add_port_law(PortLaw::new(
            Port::grounded(tap),
            PortLawKind::LinearConductance { g: 1.0 },
            20 + i as u64,
        ));
    }
    let hst = hyb.compile().clone();
    assert_eq!(
        hst.num_islands, 2,
        "WaveLine must cut sculpture island from horn+FDN island"
    );
}

#[test]
fn rayleigh_radiation_and_rmt_diffuse_tail_are_passive_and_stereo() {
    // 1. RMT diffuse tail strict zero-input decay passivity.
    let mut tail = RmtDiffuseTail::new(RmtDiffuseSpec::default(), SR);
    let mut max_out = 0.0f64;
    for i in 0..1_200 {
        let flux = if i < 64 { 2.5 } else { 0.0 };
        let (l, r) = tail.step(flux, if i == 0 { 1.0 } else { 0.0 });
        assert!(l.is_finite() && r.is_finite());
        max_out = max_out.max(l.abs()).max(r.abs());
    }
    assert!(max_out > 1e-3, "RMT tail must respond to Airy-QAV flux");
    let e_excited = tail.energy();
    for _ in 0..96_000 {
        let _ = tail.step(0.0, 0.0);
    }
    let e_decayed = tail.energy();
    assert!(
        e_decayed < e_excited * 0.02,
        "RMT tail must decay passively at zero input ({e_decayed:.3e} vs {e_excited:.3e})"
    );

    // 2. Rayleigh–Kirchhoff projection produces genuine L/R stereo difference on off-center hit.
    let (pos, tris, pinned) = build_cymbal_mesh(6, 14, 0.22);
    let data = compile_dec_mesh_to_modal(
        &pos,
        &tris,
        &pinned,
        DecCompileSpec {
            k_stretch: 0.01,
            k_bend: 1.0,
            freq_scale_hz: 280.0,
            decay_base: 0.6,
            decay_hf: 0.05,
            num_modes: 24,
            airy_channels: 0,
            airy_rank: 0,
            airy_strength: 0.0,
        },
    )
    .expect("compile cymbal");
    let proj = ModalRadiationProjection::compile(
        &pos,
        &data.normals,
        &data.areas,
        &data.mode_shapes,
        &data.omega,
        &StereoMicArray::ortf(0.45, -0.18),
        SR,
    );
    let mut modal = ModalField::new(
        data.omega,
        data.sigma,
        Vec::new(),
        Vec::new(),
        vec![1.0; 24],
    )
    .with_radiation(proj);
    modal.v[1] = 2.5;
    modal.v[4] = -1.8;
    let mut diff_energy = 0.0;
    let mut sum_energy = 0.0;
    let dt = 1.0 / SR;
    for _ in 0..2_400 {
        modal.prepare(dt);
        let (_, (l, r)) = modal.commit(&[], dt);
        diff_energy += (l - r) * (l - r);
        sum_energy += (l + r) * (l + r);
    }
    assert!(
        sum_energy > 1e-4 && diff_energy > 1e-6,
        "Rayleigh ORTF mics must yield non-trivial stereo difference (sum={sum_energy:.3e}, diff={diff_energy:.3e})"
    );
}

#[test]
fn declarative_atomic_graph_spec_roundtrips_json_and_is_chunk_invariant() {
    let spec = AtomicGraphSpec {
        num_nodes: 3,
        oversample: 1,
        storages: vec![StorageSpec::Capacitive {
            port: PortSpec { pos: 1, neg: 0 },
            c: 0.011,
            initial_e: 0.0,
        }],
        wavelines: Vec::new(),
        modals: vec![ModalFieldSpec {
            source: MeshSourceSpec::CymbalMesh {
                n_rad: 5,
                n_ang: 12,
                radius_m: 0.22,
                compile: DecCompileSpec {
                    k_stretch: 0.01,
                    k_bend: 1.0,
                    freq_scale_hz: 280.0,
                    decay_base: 0.6,
                    decay_hf: 0.06,
                    num_modes: 24,
                    airy_channels: 4,
                    airy_rank: 2,
                    airy_strength: 0.9,
                },
                ports: vec![DecPortBindingSpec {
                    port: PortSpec { pos: 2, neg: 0 },
                    vertex: 1 + 4 * 12 + 2,
                    gain: 1.4,
                    hf_rolloff: 0.0,
                    rms_normalize: true,
                }],
            },
            mics: Some(StereoMicArray::ortf(0.45, -0.15)),
            rmt_tail: Some(RmtDiffuseSpec::default()),
            initial_v: Vec::new(),
        }],
        port_laws: vec![
            PortLawSpec::LinearConductance {
                port: PortSpec { pos: 1, neg: 0 },
                g: 0.25,
                seed: 1,
            },
            PortLawSpec::UnilateralContact {
                port: PortSpec { pos: 1, neg: 2 },
                stiffness: 2.0e7,
                alpha: 1.5,
                beta: 0.0002,
                gap: 0.0004,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.0,
                seed: 2,
            },
        ],
        junctions: Vec::new(),
        outputs: vec![OutputTapSpec::ModalStereo {
            modal_id: 0,
            gain_l: 1.0,
            gain_r: 1.0,
        }],
        events: vec![AtomicEventSpec::Strike {
            time_sec: 0.01,
            storage_id: 0,
            velocity: 9.5,
            contact_id: Some(1),
            reset_disp: Some(0.00038),
        }],
        curves: vec![AtomicAutomationCurve {
            target: AtomicAutomationTarget::ModalPitchRatio { modal_id: 0 },
            points: vec![(0.0, 1.0), (0.05, 1.02)],
        }],
        output_gain: 0.85,
        soft_clip: true,
    };

    // 1. JSON round-trip.
    let json = serde_json::to_string(&spec).expect("serialize AtomicGraphSpec");
    let decoded: AtomicGraphSpec = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(spec, decoded);

    // 2. Bit-exact chunk-size invariance across irregular block cuts!
    let total_frames = 2_400usize;
    let one_shot = render_atomic_graph(&decoded, total_frames as f64 / SR).expect("render");
    assert_eq!(one_shot.len(), total_frames * CHANNELS);

    let mut streamed = vec![0.0f32; total_frames * CHANNELS];
    let mut compiled = CompiledAtomicGraph::compile(&decoded).expect("compile");
    let chunks = [17usize, 64, 513, 1, 255, 1024, 526];
    let mut cursor = 0usize;
    for &c in &chunks {
        let take = c.min(total_frames - cursor);
        compiled.render_block(
            take,
            &mut streamed[cursor * CHANNELS..(cursor + take) * CHANNELS],
        );
        cursor += take;
    }
    assert_eq!(cursor, total_frames);
    assert_eq!(
        one_shot, streamed,
        "CompiledAtomicGraph must be bit-exact chunk-size invariant"
    );

    // 3. End-to-end AudioStudioRequest::RenderAtomic runner.
    let dir = std::env::temp_dir().join(format!("kerf_atomic_studio_{}", std::process::id()));
    let res = run_studio_request(
        &AudioStudioRequest::RenderAtomic {
            graph: Box::new(decoded),
            duration_sec: 0.15,
            spatial: None,
            out: "atomic_cymbal.wav".to_owned(),
        },
        &dir,
    )
    .expect("RenderAtomic succeeds");
    assert_eq!(res["op"], "render_atomic");
    assert_eq!(res["compiler"]["max_core_dim"], 0);
    assert!(res["rms_db"].as_f64().unwrap() > -50.0);
    let _ = std::fs::remove_dir_all(&dir);
}
