//! Integration & mathematical invariant verification tests for `kerf_audio::atomic`.

#![expect(
    deprecated,
    reason = "exercises legacy studio RenderAtomic compatibility"
)]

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
            spr_radiation: None,
            pseudospectral_qav: None,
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
            input_wav: None,
            input_flow_source_id: 0,
            input_gain: 1.0,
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

#[test]
fn phase2_micro_analog_passivity_opto_triode_and_rail_sag() {
    use kerf_audio::atomic::{
        fet_1176_chain_spec, neve_bjt_ladder_spec, opto_la2a_chain_spec,
        power_rail_sag_dual_voice_spec, pultec_eq_spec,
    };

    // 1. Strict zero-input passivity & energy decay across all 4 vintage 5-atom circuits.
    for (name, mut spec) in [
        ("neve_ladder", neve_bjt_ladder_spec(2400.0, 1.8, 2.2, 4)),
        ("fet_1176", fet_1176_chain_spec(2.0, 0.55, 4)),
        ("opto_la2a", opto_la2a_chain_spec(1.8, 0.7, 4)),
        ("pultec_eq", pultec_eq_spec(0.7, 0.4, 0.6, 4)),
    ] {
        // Zero input from rest must stay identically silent (finite & zero).
        let mut rest = CompiledAtomicGraph::compile(&spec).expect(name);
        let mut out = vec![0.0f32; 1024 * CHANNELS];
        rest.render_block(1024, &mut out);
        let peak_rest = out.iter().map(|&x| x.abs()).fold(0.0f32, f32::max);
        assert!(
            peak_rest < 1e-12,
            "{name} must stay silent with zero input, got {peak_rest}"
        );

        // Perturb initial capacitor voltage -> total output energy must decay strictly to ~0.
        if let Some(StorageSpec::Capacitive { initial_e, .. }) = spec.storages.first_mut() {
            *initial_e = 1.0;
        }
        let mut excited = CompiledAtomicGraph::compile(&spec).expect(name);
        let mut buf = vec![0.0f32; 16_000 * CHANNELS];
        excited.render_block(16_000, &mut buf);
        assert!(
            buf.iter().all(|x| x.is_finite()),
            "{name} produced non-finite samples"
        );
        let e_early: f64 = buf[0..2000 * CHANNELS]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        let e_late: f64 = buf[14_000 * CHANNELS..16_000 * CHANNELS]
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum();
        assert!(
            e_late <= e_early * 1e-3 + 1e-12,
            "{name} failed zero-input passive decay: e_early={e_early:.3e}, e_late={e_late:.3e}"
        );
    }

    // 2. LA-2A T4B OptoCell dual-stage release & TriodeValve asymmetric 2nd harmonic generation.
    let la2a_spec = opto_la2a_chain_spec(2.2, 0.85, 4);
    let mut la2a = CompiledAtomicGraph::compile(&la2a_spec).expect("compile la2a");
    let n_total = 48_000usize; // 1.0 s: loud 200ms burst + 800ms low probe tone
    let mut drive_in = vec![0.0f64; n_total];
    for (i, x) in drive_in.iter_mut().enumerate() {
        let t = i as f64 / SR;
        let amp = if t < 0.22 { 2.4 } else { 0.14 };
        *x = amp * (TAU * 440.0 * t).sin();
    }
    let mut la2a_out = vec![0.0f32; n_total * CHANNELS];
    la2a.render_block_reamp(&drive_in, 0, 1.0, &mut la2a_out);

    let rms_window = |start_s: f64, end_s: f64| -> f64 {
        let a = (start_s * SR) as usize;
        let b = (end_s * SR) as usize;
        let sum: f64 = (a..b)
            .map(|i| {
                let v = f64::from(la2a_out[i * CHANNELS]);
                v * v
            })
            .sum();
        (sum / (b - a).max(1) as f64).sqrt()
    };
    let rms_just_after = rms_window(0.23, 0.27);
    let rms_mid_rel = rms_window(0.38, 0.44);
    let rms_late_rel = rms_window(0.85, 0.95);
    assert!(
        rms_mid_rel > rms_just_after * 1.05 && rms_late_rel > rms_mid_rel * 1.02,
        "LA-2A T4B must exhibit genuine dual-stage fast + slow release recovery: just_after={rms_just_after:.4}, mid={rms_mid_rel:.4}, late={rms_late_rel:.4}"
    );

    // Measure 2nd harmonic (880 Hz) vs fundamental (440 Hz) during loud burst -> triode asymmetry!
    let mut re1 = 0.0;
    let mut im1 = 0.0;
    let mut re2 = 0.0;
    let mut im2 = 0.0;
    let a = (0.08 * SR) as usize;
    let b = (0.20 * SR) as usize;
    for i in a..b {
        let t = i as f64 / SR;
        let y = f64::from(la2a_out[i * CHANNELS]);
        re1 += y * (TAU * 440.0 * t).cos();
        im1 += y * (TAU * 440.0 * t).sin();
        re2 += y * (TAU * 880.0 * t).cos();
        im2 += y * (TAU * 880.0 * t).sin();
    }
    let h1 = re1.hypot(im1);
    let h2 = re2.hypot(im2);
    let h2_db = 20.0 * (h2 / h1.max(1e-12)).log10();
    assert!(
        h2_db > -40.0 && h2_db < -2.0,
        "TriodeValve must generate audible asymmetric even-order (2nd) harmonic warmth, got {h2_db:.1} dBc"
    );

    // 3. Shared B+ power-rail sag cross-modulates Voice B when Voice A gets slammed.
    let sag_spec = power_rail_sag_dual_voice_spec(8.0e-4, 2.5, 4);
    let mut sag_quiet = CompiledAtomicGraph::compile(&sag_spec).expect("sag quiet");
    let mut sag_slammed = CompiledAtomicGraph::compile(&sag_spec).expect("sag slammed");
    let n_sag = 4_800usize;
    let mut out_q = vec![0.0f32; n_sag * CHANNELS];
    let mut out_s = vec![0.0f32; n_sag * CHANNELS];
    let dt = 1.0 / (SR * 4.0);
    for f in 0..n_sag {
        let t = f as f64 / SR;
        let voice_b = 0.25 * (TAU * 330.0 * t).sin();
        let voice_a_slam = if (0.02..0.07).contains(&t) {
            2.6 * (TAU * 90.0 * t).sin()
        } else {
            0.0
        };
        if let kerf_audio::atomic::PortLawKind::FlowSource { value } =
            &mut sag_quiet.net.port_laws[1].kind
        {
            *value = voice_b;
        }
        if let kerf_audio::atomic::PortLawKind::FlowSource { value } =
            &mut sag_slammed.net.port_laws[0].kind
        {
            *value = voice_a_slam;
        }
        if let kerf_audio::atomic::PortLawKind::FlowSource { value } =
            &mut sag_slammed.net.port_laws[1].kind
        {
            *value = voice_b;
        }
        for _ in 0..4 {
            sag_quiet.net.step_sub(dt);
            sag_slammed.net.step_sub(dt);
        }
        out_q[f * CHANNELS + 1] = sag_quiet.net.last_efforts[2] as f32;
        out_s[f * CHANNELS + 1] = sag_slammed.net.last_efforts[2] as f32;
    }
    let max_sag_diff = (1_200..3_200)
        .map(|f| (out_s[f * CHANNELS + 1] - out_q[f * CHANNELS + 1]).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_sag_diff > 0.02,
        "Shared B+ rail must produce measurable cross-voice voltage sag on Voice B, got {max_sag_diff:.4}"
    );
}

#[test]
fn phase2_resonant_ladder_5khz_aliasing_gate() {
    use kerf_audio::atomic::neve_bjt_ladder_spec;

    // Measure non-harmonic foldback aliasing of a hard-driven 5 kHz sine through the resonant
    // 4-pole BJT ladder + MagneticCore iron at 1x vs 8x elliptic half-band AA decimation.
    let measure_aliasing_db = |oversample: usize| -> f64 {
        let mut spec = neve_bjt_ladder_spec(5_000.0, 2.2, 5.5, oversample);
        // Tap stage 2 output (strong nonlinear clipping right inside the resonant ladder)
        spec.outputs = vec![OutputTapSpec::NodeEffort {
            node: 2,
            gain_l: 1.0,
            gain_r: 1.0,
        }];
        let mut g = CompiledAtomicGraph::compile(&spec).expect("compile ladder");
        let n_settle = 4_096usize;
        let n_fft = 4_096usize;
        let total = n_settle + n_fft;
        // Pick an exact FFT bin frequency close to 5 kHz so spectral leakage is zero!
        let bin_f0 = 427usize; // 427 * 48000 / 4096 = 5003.90625 Hz
        let f0 = bin_f0 as f64 * SR / n_fft as f64;
        let mut drive_in = vec![0.0f64; total];
        for (i, x) in drive_in.iter_mut().enumerate() {
            *x = 3.8 * (TAU * f0 * i as f64 / SR).sin();
        }
        let mut out = vec![0.0f32; total * CHANNELS];
        g.render_block_reamp(&drive_in, 0, 1.0, &mut out);

        // Hann-windowed coherent FFT on the steady-state tail.
        let mut re = vec![0.0f64; n_fft];
        let mut im = vec![0.0f64; n_fft];
        for i in 0..n_fft {
            let w = 0.5 * (1.0 - (TAU * i as f64 / n_fft as f64).cos());
            re[i] = f64::from(out[(n_settle + i) * CHANNELS]) * w;
        }
        let plan = kerf_geom::fft::Plan::new(n_fft);
        plan.execute(&mut re, &mut im, false);

        // Fundamental (bin_f0) + valid in-band harmonics (2*f0=10k, 3*f0=15k, 4*f0=20k).
        // Any bin outside +/-4 bins of {0, f0, 2f0, 3f0, 4f0} is folded alias energy!
        let valid_centers = [0usize, bin_f0, 2 * bin_f0, 3 * bin_f0, 4 * bin_f0];
        let mut fund_pow = 0.0f64;
        let mut alias_peak_pow = 0.0f64;
        for k in 1..(n_fft / 2) {
            let p = re[k] * re[k] + im[k] * im[k];
            if k.abs_diff(bin_f0) <= 3 {
                fund_pow += p;
            } else if valid_centers.iter().all(|&c| k.abs_diff(c) > 4) && k < (n_fft * 19 / 48) {
                alias_peak_pow = alias_peak_pow.max(p);
            }
        }
        10.0 * (alias_peak_pow / fund_pow.max(1e-24)).log10()
    };

    let alias_1x = measure_aliasing_db(1);
    let alias_8x = measure_aliasing_db(8);
    assert!(
        alias_8x < -85.0 && alias_8x < alias_1x - 25.0,
        "8x elliptic AA ladder must push 5 kHz foldback aliasing below -85 dB (1x={alias_1x:.1} dB, 8x={alias_8x:.1} dB)"
    );
}

#[test]
fn phase3_performance_physics_kuramoto_and_minimum_jerk() {
    use kerf_audio::atomic::{
        generate_kuramoto_pocket, humanize_strikes, minimum_jerk, minimum_jerk_phrase,
        KuramotoGrooveSpec, StrikeHumanizeSpec,
    };

    // 1. Minimum-Jerk boundary & monotonicity properties.
    assert!((minimum_jerk(0.0) - 0.0).abs() < 1e-12);
    assert!((minimum_jerk(0.5) - 0.5).abs() < 1e-12);
    assert!((minimum_jerk(1.0) - 1.0).abs() < 1e-12);
    assert!(minimum_jerk(0.01) < 1e-4, "zero start velocity/accel");
    assert!(1.0 - minimum_jerk(0.99) < 1e-4, "zero end velocity/accel");
    let phrase = minimum_jerk_phrase(
        AtomicAutomationTarget::BowVelocity { port_law_id: 0 },
        &[(0.0, 0.0), (0.2, 0.8), (0.5, 0.2)],
        10,
    );
    assert_eq!(phrase.points.len(), 21);

    // 2. Kuramoto 3-player ensemble groove (kick, laid-back snare, pushed hi-hat).
    let spec = KuramotoGrooveSpec {
        bpm: 120.0,
        players: 3,
        coupling_k: 6.0,
        phase_offsets_rad: vec![0.0, 0.14, -0.07],
        natural_detune_rad_s: vec![0.0, -0.05, 0.04],
        pink_jitter_ms: 4.0,
        swing_ratio: 0.56,
        seed: 777,
    };
    let beats: Vec<f64> = (0..16).map(|i| i as f64 * 0.5).collect();
    let res1 = generate_kuramoto_pocket(&spec, &beats);
    let res2 = generate_kuramoto_pocket(&spec, &beats);
    assert_eq!(res1, res2, "Kuramoto groove must be bit-deterministic");
    assert!(
        res1.mean_order_parameter > 0.88,
        "coupled ensemble must stay phase-locked, got R={:.3}",
        res1.mean_order_parameter
    );
    // Snare (player 1, laid back +0.14 rad) should average later than kick (0) and hat (2).
    let mean_snare_minus_kick: f64 = res1.onsets_sec[1]
        .iter()
        .zip(res1.onsets_sec[0].iter())
        .skip(2)
        .map(|(s, k)| s - k)
        .sum::<f64>()
        / 14.0;
    let mean_hat_minus_kick: f64 = res1.onsets_sec[2]
        .iter()
        .zip(res1.onsets_sec[0].iter())
        .skip(2)
        .map(|(h, k)| h - k)
        .sum::<f64>()
        / 14.0;
    assert!(
        mean_snare_minus_kick > 0.005 && mean_hat_minus_kick < -0.002,
        "pocket lags must persist: snare-kick={:.4}s, hat-kick={:.4}s",
        mean_snare_minus_kick,
        mean_hat_minus_kick
    );

    // 3. Ornstein-Uhlenbeck strike humanization.
    let strikes = humanize_strikes(
        &StrikeHumanizeSpec {
            base_r: 0.25,
            base_theta: 0.4,
            base_vel: 5.5,
            r_sigma: 0.06,
            theta_sigma: 0.2,
            vel_sigma: 0.6,
            ou_theta_hz: 1.5,
            seed: 42,
        },
        &res1.onsets_sec[1],
    );
    assert_eq!(strikes.len(), beats.len());
    let r_min = strikes
        .iter()
        .map(|s| s.radius)
        .fold(f64::INFINITY, f64::min);
    let r_max = strikes
        .iter()
        .map(|s| s.radius)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(r_min >= 0.01 && r_max <= 0.96 && (r_max - r_min) > 0.02);
}

#[test]
fn phase3_match_timbre_and_live_reamp() {
    use kerf_audio::atomic::{
        atomic_snare_spec, match_timbre, opto_la2a_chain_spec, reamp_audio_through_graph,
        TimbreMatchConfig, TimbreParamBound,
    };

    // 1. Automatic physical parameter recovery via Separable CMA-ES + ERB-W1 Optimal Transport.
    let duration = 0.22;
    let target_spec = atomic_snare_spec(215.0, 9.5, 0.72, 0.28, 6.2);
    let target_pcm = render_atomic_graph(&target_spec, duration).expect("render target");

    let bounds = vec![
        TimbreParamBound {
            name: "f01_hz".to_owned(),
            min: 115.0,
            max: 340.0,
            log_scale: true,
        },
        TimbreParamBound {
            name: "decay_base".to_owned(),
            min: 2.5,
            max: 20.0,
            log_scale: true,
        },
        TimbreParamBound {
            name: "snare_rattle".to_owned(),
            min: 0.05,
            max: 1.35,
            log_scale: false,
        },
    ];
    let cfg = TimbreMatchConfig {
        duration_sec: duration,
        population: 10,
        generations: 10,
        local_polish_iters: 3,
        ..TimbreMatchConfig::default()
    };
    let matched = match_timbre(&target_pcm, &bounds, &cfg, |p| {
        atomic_snare_spec(p[0], p[1], p[2], 0.28, 6.2)
    })
    .expect("match_timbre");

    assert!(
        matched.erb_w1 < 0.08,
        "match_timbre must converge below ERB-W1 < 0.08, got {:.4} (params={:?})",
        matched.erb_w1,
        matched.best_params
    );
    assert!(
        matched.history_best_loss.last().unwrap() <= matched.history_best_loss.first().unwrap(),
        "CMA-ES best loss must improve monotonically"
    );

    // 2. Live audio re-amping: inject a recorded synthetic handclap directly into an LA-2A chain.
    let n_clap = 4_800usize;
    let mut clap = vec![0.0f64; n_clap];
    let mut seed = 0x1234_5678u64;
    for (i, x) in clap.iter_mut().enumerate() {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let white = ((seed >> 33) as f64 / u32::MAX as f64) * 2.0 - 1.0;
        let t = i as f64 / SR;
        *x = white * (-t * 26.0).exp() * 1.4;
    }
    let la2a = opto_la2a_chain_spec(2.0, 0.7, 4);
    let reamped = reamp_audio_through_graph(&la2a, &clap, 0, 1.0).expect("reamp");
    assert_eq!(reamped.len(), n_clap * CHANNELS);
    let peak = reamped.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    assert!(peak.is_finite() && peak > 0.05 && peak < 20.0);
}

#[test]
fn phase4_3d_volumetric_cavity_modes_shoebox_and_l_room_diffraction() {
    use kerf_audio::atomic::{compile_3d_cavity_modes, HybridRoomAcoustics, VoxelRoomGrid};
    use kerf_geom::acoustics::{AcousticMaterial, SPEED_OF_SOUND_MPS};

    // 1. Shoebox 4.8m x 4.0m x 3.2m discretized at h = 0.4m (12x10x8 = 960 interior air cells).
    let shoebox = VoxelRoomGrid::shoebox(12, 10, 8, 0.4);
    let cav = compile_3d_cavity_modes(&shoebox, 10, 0.08, 300.0).expect("compile shoebox");
    let [lx, ly, lz] = shoebox.extents_m();
    let c0 = SPEED_OF_SOUND_MPS;
    let mut analytic: Vec<f64> = Vec::new();
    for l in 0..=3 {
        for m in 0..=3 {
            for n in 0..=3 {
                if l == 0 && m == 0 && n == 0 {
                    continue;
                }
                let f = 0.5
                    * c0
                    * ((l as f64 / lx).powi(2) + (m as f64 / ly).powi(2) + (n as f64 / lz).powi(2))
                        .sqrt();
                analytic.push(f);
            }
        }
    }
    analytic.sort_by(|a, b| a.total_cmp(b));
    assert!(cav.freqs_hz.len() >= 5);
    for k in 0..5 {
        let rel_err = (cav.freqs_hz[k] - analytic[k]).abs() / analytic[k];
        assert!(
            rel_err < 0.01,
            "3D shoebox cavity mode {k} must match analytic within 1%: got {:.3} Hz vs {:.3} Hz (err={:.3}%)",
            cav.freqs_hz[k],
            analytic[k],
            rel_err * 100.0
        );
    }

    // 2. L-shaped occluded room (emitter and listener around an opaque concrete corner!).
    let l_room = VoxelRoomGrid::l_shaped(10, 10, 5, 5, 5, 0.5);
    let emitter_pos = [4.0, 1.0, 1.25];
    let listener_pos = [1.0, 4.0, 1.25];
    let mut hybrid = HybridRoomAcoustics::from_voxel_room(
        &l_room,
        emitter_pos,
        listener_pos,
        AcousticMaterial::CONCRETE,
        280.0,
        16,
    )
    .expect("build L-room hybrid acoustics");

    assert!(
        hybrid.arc_transfer.direct.occlusion_factor > 0.5,
        "L-room corner must occlude direct line of sight (got occlusion={:.3})",
        hybrid.arc_transfer.direct.occlusion_factor
    );

    // Feed a broadband impulse + 65 Hz LF tone into the occluded L-shaped room.
    let n_samp = 4_800usize;
    let mut lf_energy = 0.0f64;
    let mut stereo_diff = 0.0f64;
    for i in 0..n_samp {
        let t = i as f64 / SR;
        let dry = if i < 16 { 1.0 } else { 0.0 } + 0.35 * (TAU * 65.0 * t).sin() * (-t * 6.0).exp();
        let [l, r] = hybrid.process_sample(dry);
        assert!(l.is_finite() && r.is_finite());
        lf_energy += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
        stereo_diff += f64::from((l - r).abs());
    }
    assert!(
        lf_energy > 1e-4,
        "3D volumetric modes must diffract low-frequency energy around the L-corner, got {lf_energy:.3e}"
    );
    assert!(
        stereo_diff > 1e-5,
        "Hybrid 3D room must produce spatialized binaural/stereo L-R difference"
    );
}

#[test]
fn phase4_multirate_dirac_240hz_to_48khz_energy_conservation() {
    use kerf_audio::atomic::MultirateDiracBridge;

    // Lossless 48 kHz nonlinear Rank-2 Airy-QAV modal membrane coupled to a 240 Hz macro body.
    let mut net = AtomicNetwork::new(2, 1);
    let cm = build_circular_membrane_modes(
        CircularMembraneSpec {
            f01_hz: 165.0,
            num_modes: 12,
            decay_base: 0.0,
            decay_hf: 0.0,
            lug_asymmetry: 0.02,
            qav_strength: 1.5e6,
            radius_m: 0.175,
            z_offset_m: 0.0,
            normal_z: 1.0,
        },
        &[(0.22, 0.4)],
    );
    net.add_modal(ModalField::new(
        cm.omega,
        vec![0.0; 12], // strictly lossless for exact Hamiltonian conservation audit
        cm.airy,
        vec![(Port::grounded(1), cm.port_phis[0].clone())],
        cm.readout,
    ));

    let mut bridge = MultirateDiracBridge::attach(net, 1, 0.5, 2.0e4, 0.0, 240.0)
        .expect("attach 240 Hz <-> 48 kHz bridge");
    assert_eq!(bridge.substeps_per_macro, 200);
    bridge.set_macro_state(0.0, 1.5);
    let h0 = bridge.total_hamiltonian();
    assert!(h0 > 0.5);

    let mut audio_chunk = vec![0.0f32; 200];
    let mut max_rel_drift = 0.0f64;
    let mut max_recoil = 0.0f64;
    let mut audio_rms_acc = 0.0f64;

    for _tick in 0..48 {
        let rep = bridge.step_macro(0.0, &mut audio_chunk);
        let rel_total = (rep.h_after - h0).abs() / h0;
        max_rel_drift = max_rel_drift.max(rep.energy_rel_drift).max(rel_total);
        max_recoil = max_recoil.max(rep.recoil_impulse.abs());
        for &s in &audio_chunk {
            audio_rms_acc += f64::from(s) * f64::from(s);
        }
    }

    assert!(
        max_rel_drift < 1e-9,
        "240 Hz <-> 48 kHz lossless MultirateDiracBridge drift must stay < 1e-9, got {max_rel_drift:.3e}"
    );
    assert!(
        max_recoil > 0.02 && audio_rms_acc > 1e-4,
        "bidirectional energy exchange must occur: recoil={max_recoil:.4}, audio_e={audio_rms_acc:.3e}"
    );
}
