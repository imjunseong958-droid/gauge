//! Pure-data 5-Atom declarative graph recipes (`AtomicGraphSpec` builders).
//!
//! These helpers construct editable [`AtomicGraphSpec`] graphs strictly from the 5 physical
//! primitives (`Storage`, `WaveLine`, `ModalField`, `PortLaw`, `Junction`) — zero hardcoded
//! instrument or effect classes exist in the engine. Agents and users may inspect, mutate,
//! serialize, or compose any returned spec before passing it to [`crate::acoustics::CompiledAtomicGraph`].

use std::f64::consts::TAU;

use crate::acoustics::dec::DecCompileSpec;
use crate::acoustics::fdn::RmtDiffuseSpec;
use crate::acoustics::radiation::StereoMicArray;
use crate::acoustics::spec::{
    AtomicEventSpec, AtomicGraphSpec, DecPortBindingSpec, JunctionSpec, MeshSourceSpec,
    ModalFieldSpec, OutputTapSpec, PortLawSpec, PortSpec, StorageSpec,
};

#[inline]
const fn gnd(pos: usize) -> PortSpec {
    PortSpec { pos, neg: 0 }
}

#[inline]
const fn diff(pos: usize, neg: usize) -> PortSpec {
    PortSpec { pos, neg }
}

#[inline]
const fn cap(pos: usize, neg: usize, c: f64, initial_e: f64) -> StorageSpec {
    StorageSpec::Capacitive {
        port: diff(pos, neg),
        c,
        initial_e,
    }
}

#[inline]
const fn cond(pos: usize, neg: usize, g: f64, seed: u64) -> PortLawSpec {
    PortLawSpec::LinearConductance {
        port: diff(pos, neg),
        g,
        seed,
    }
}

/// 4-Pole asymmetric BJT transistor ladder + Jiles–Atherton [`PortLawSpec::MagneticCore`] output
/// transformer (`port_law_id = 0` is the input [`PortLawSpec::FlowSource`]).
pub fn neve_bjt_ladder_spec(
    cutoff_hz: f64,
    resonance: f64,
    drive: f64,
    oversample: usize,
) -> AtomicGraphSpec {
    let fc = cutoff_hz.clamp(40.0, 14_000.0);
    let c_stage = 1.0 / (TAU * fc);
    let fb_k = resonance.clamp(0.0, 3.6);
    let drv = drive.clamp(0.2, 8.0);
    let os = oversample.max(1);

    // Nodes: 1=in_sum, 2..5=4 ladder capacitor stages, 6=transformer output stage
    let mut port_laws = vec![
        PortLawSpec::FlowSource {
            port: gnd(1),
            value: 0.0,
            seed: 1,
        },
        cond(1, 0, 1.0, 2),
    ];

    // 4 mismatched BJT stages (subtle even-harmonic thermal/beta mismatch across stages)
    let asym_mismatches = [0.045, -0.032, 0.058, -0.028];
    for (stage, &asym) in asym_mismatches.iter().enumerate() {
        let src = stage + 1;
        let dst = stage + 2;
        port_laws.push(PortLawSpec::TanhJunction {
            port: diff(src, dst),
            i_sat: 1.0 / drv,
            v_t: 1.0 / drv,
            bias: 0.0,
            asym,
            adaa: false,
            seed: 10 + stage as u64,
        });
        port_laws.push(cond(dst, 0, 1.0, 20 + stage as u64));
    }

    // Output Jiles-Atherton magnetic core transformer loading node 6
    port_laws.push(cond(5, 6, 1.5, 30));
    port_laws.push(PortLawSpec::MagneticCore {
        port: gnd(6),
        l_unsat: 0.008,
        mu_ratio: 6.5,
        phi_sat: 0.012,
        k_pin: 0.35,
        c_rev: 0.25,
        g_loss: 0.45,
        seed: 31,
    });
    port_laws.push(cond(6, 0, 0.65, 32));

    let junctions = if fb_k > 1e-4 {
        vec![JunctionSpec::Gyrator {
            a: gnd(5),
            b: gnd(1),
            g: fb_k,
        }]
    } else {
        Vec::new()
    };

    AtomicGraphSpec {
        num_nodes: 7,
        oversample: os,
        storages: vec![
            cap(2, 0, c_stage, 0.0),
            cap(3, 0, c_stage, 0.0),
            cap(4, 0, c_stage, 0.0),
            cap(5, 0, c_stage, 0.0),
        ],
        wavelines: Vec::new(),
        modals: Vec::new(),
        port_laws,
        junctions,
        outputs: vec![OutputTapSpec::NodeEffort {
            node: 6,
            gain_l: 1.25,
            gain_r: 1.25,
        }],
        events: Vec::new(),
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: false,
    }
}

/// Vintage 1176-style JFET attenuator + step-up transformer + [`PortLawSpec::MagneticCore`]
/// iron stage (`port_law_id = 0` = input flow source, `port_law_id = 2` = JFET channel).
pub fn fet_1176_chain_spec(drive: f64, ctrl: f64, oversample: usize) -> AtomicGraphSpec {
    let drv = drive.clamp(0.25, 10.0);
    let ctl = ctrl.clamp(0.0, 1.0);
    let os = oversample.max(1);

    let port_laws = vec![
        PortLawSpec::FlowSource {
            port: gnd(1),
            value: 0.0,
            seed: 1,
        },
        cond(1, 2, 1.0, 2),
        PortLawSpec::JfetChannel {
            port: gnd(2),
            g_max: 6.0,
            ctrl: ctl,
            asym: 0.14 * drv.min(2.5),
            seed: 3,
        },
        cond(1, 0, 0.25, 4),
        PortLawSpec::MagneticCore {
            port: gnd(3),
            l_unsat: 0.010,
            mu_ratio: 7.5,
            phi_sat: 0.014 / drv.sqrt(),
            k_pin: 0.42,
            c_rev: 0.22,
            g_loss: 0.40,
            seed: 5,
        },
        cond(3, 0, 0.85, 6),
    ];

    AtomicGraphSpec {
        num_nodes: 4,
        oversample: os,
        storages: vec![cap(2, 0, 1.2e-6, 0.0)],
        wavelines: Vec::new(),
        modals: Vec::new(),
        port_laws,
        junctions: vec![JunctionSpec::Transformer {
            a: gnd(2),
            b: gnd(3),
            ratio: 1.55,
        }],
        outputs: vec![OutputTapSpec::NodeEffort {
            node: 3,
            gain_l: 1.1,
            gain_r: 1.1,
        }],
        events: Vec::new(),
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: false,
    }
}

/// LA-2A-style T4B optical attenuator ([`PortLawSpec::OptoCell`]) + asymmetric [`PortLawSpec::TriodeValve`]
/// makeup stage + [`PortLawSpec::MagneticCore`] output iron (`port_law_id = 0` = input source,
/// `port_law_id = 2` = `OptoCell`).
pub fn opto_la2a_chain_spec(drive: f64, peak_reduction: f64, oversample: usize) -> AtomicGraphSpec {
    let drv = drive.clamp(0.25, 10.0);
    let pr = peak_reduction.clamp(0.0, 1.0);
    let os = oversample.max(1);

    let port_laws = vec![
        PortLawSpec::FlowSource {
            port: gnd(1),
            value: 0.0,
            seed: 1,
        },
        cond(1, 2, 1.0, 2),
        PortLawSpec::OptoCell {
            port: gnd(2),
            g_dark: 0.05,
            g_max: 2.0 + 18.0 * pr,
            v_thresh: (0.18 - 0.14 * pr).max(0.02),
            gamma: 1.45,
            tau_attack: 0.010,
            tau_fast: 0.060,
            tau_slow: 0.800,
            slow_mix: 0.40,
            sidechain_drive: -1.0,
            seed: 7,
        },
        cond(1, 0, 0.15, 8),
        PortLawSpec::TriodeValve {
            port: diff(3, 4),
            g_plate: 0.45 * drv,
            v_sat: 0.35,
            asym: 0.36,
            v_grid_knee: 0.18,
            g_grid: 0.55,
            adaa: false,
            seed: 11,
        },
        PortLawSpec::MagneticCore {
            port: gnd(4),
            l_unsat: 0.04,
            mu_ratio: 6.0,
            phi_sat: 0.025,
            k_pin: 0.36,
            c_rev: 0.24,
            g_loss: 0.18,
            seed: 12,
        },
        cond(4, 0, 0.22, 13),
    ];

    AtomicGraphSpec {
        num_nodes: 5,
        oversample: os,
        storages: vec![cap(3, 0, 1.5e-6, 0.0)],
        wavelines: Vec::new(),
        modals: Vec::new(),
        port_laws,
        junctions: vec![JunctionSpec::Transformer {
            a: gnd(2),
            b: gnd(3),
            ratio: 2.2,
        }],
        outputs: vec![OutputTapSpec::NodeEffort {
            node: 4,
            gain_l: 1.2,
            gain_r: 1.2,
        }],
        events: Vec::new(),
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: false,
    }
}

/// Passive Pultec EQP-1A RLC low-shelf (simultaneous boost + attenuation) & resonant LC
/// high-shelf network followed by a [`PortLawSpec::TriodeValve`] + [`PortLawSpec::MagneticCore`]
/// makeup amplifier (`port_law_id = 0` = input flow source).
pub fn pultec_eq_spec(
    low_boost: f64,
    low_atten: f64,
    high_boost: f64,
    oversample: usize,
) -> AtomicGraphSpec {
    let lb = low_boost.clamp(0.0, 1.0);
    let la = low_atten.clamp(0.0, 1.0);
    let hb = high_boost.clamp(0.0, 1.0);
    let os = oversample.max(1);

    // Passive LC frequencies: low shelf ~65-130 Hz, high peak ~4 kHz
    let c_low_boost = 1.0 / (TAU * 65.0);
    let c_low_atten = 1.0 / (TAU * 130.0);
    let f_hi = 4_000.0;
    let c_hi = 1.0 / (TAU * f_hi * 1.5);
    let l_hi = 1.5 / (TAU * f_hi);

    // Nodes: 1=in, 2=low-boost RC tap, 3=EQ bus sum, 4=high-band RLC node, 5=makeup output
    let port_laws = vec![
        // id 0: input flow source
        PortLawSpec::FlowSource {
            port: PortSpec { pos: 1, neg: 0 },
            value: 0.0,
            seed: 1,
        },
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 1, neg: 0 },
            g: 1.0,
            seed: 2,
        },
        // Main dry resistive path (attenuated like a real passive EQ pad)
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 1, neg: 3 },
            g: 0.45,
            seed: 3,
        },
        // Low-shelf boost path (passes DC/bass around shunt cap on node 2)
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 1, neg: 2 },
            g: 0.25 + 1.8 * lb,
            seed: 4,
        },
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 2, neg: 3 },
            g: 0.25 + 1.4 * lb,
            seed: 5,
        },
        // Low-shelf attenuation leg (shunts upper bass slightly higher than boost corner)
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 3, neg: 0 },
            g: 0.35 + 1.6 * la,
            seed: 6,
        },
        // High-shelf resonant RLC coupling from node 1 through node 4 to bus 3
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 1, neg: 4 },
            g: 0.15 + 1.6 * hb,
            seed: 7,
        },
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 4, neg: 3 },
            g: 0.15 + 1.6 * hb,
            seed: 8,
        },
        // Triode valve makeup + output magnetic iron
        PortLawSpec::TriodeValve {
            port: PortSpec { pos: 3, neg: 5 },
            g_plate: 2.1,
            v_sat: 0.95,
            asym: 0.18,
            v_grid_knee: 0.65,
            g_grid: 0.30,
            adaa: false,
            seed: 19,
        },
        PortLawSpec::MagneticCore {
            port: PortSpec { pos: 5, neg: 0 },
            l_unsat: 0.015,
            mu_ratio: 5.5,
            phi_sat: 0.016,
            k_pin: 0.32,
            c_rev: 0.25,
            g_loss: 0.36,
            seed: 20,
        },
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 5, neg: 0 },
            g: 0.85,
            seed: 21,
        },
    ];

    AtomicGraphSpec {
        num_nodes: 6,
        oversample: os,
        storages: vec![
            StorageSpec::Capacitive {
                port: PortSpec { pos: 2, neg: 0 },
                c: c_low_boost,
                initial_e: 0.0,
            },
            StorageSpec::Capacitive {
                port: PortSpec { pos: 3, neg: 0 },
                c: c_low_atten * (0.25 + la),
                initial_e: 0.0,
            },
            StorageSpec::Capacitive {
                port: PortSpec { pos: 1, neg: 4 },
                c: c_hi,
                initial_e: 0.0,
            },
            StorageSpec::Inductive {
                port: PortSpec { pos: 4, neg: 0 },
                l: l_hi,
                initial_f: 0.0,
            },
        ],
        wavelines: Vec::new(),
        modals: Vec::new(),
        port_laws,
        junctions: Vec::new(),
        outputs: vec![OutputTapSpec::NodeEffort {
            node: 5,
            gain_l: 1.35,
            gain_r: 1.35,
        }],
        events: Vec::new(),
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: false,
    }
}

/// Dual-voice analog circuit sharing one finite B+ power-rail capacitor reservoir (`node 3`) and
/// series supply impedance (`rail_r_ohm`), exhibiting true cross-voice power-rail sag when Voice A
/// draws heavy current (`port_law_id = 0` = Voice A drive, `port_law_id = 1` = Voice B drive,
/// `port_law_id = 2` = B+ DC rail current feed).
pub fn power_rail_sag_dual_voice_spec(
    rail_cap_f: f64,
    rail_r_ohm: f64,
    oversample: usize,
) -> AtomicGraphSpec {
    let c_rail = rail_cap_f.clamp(1e-5, 0.5);
    let g_rail = 1.0 / rail_r_ohm.clamp(0.05, 50.0);
    let os = oversample.max(1);

    // Nodes: 1=Voice A plate, 2=Voice B plate, 3=Shared B+ power rail
    let port_laws = vec![
        // id 0: Voice A input flow source
        PortLawSpec::FlowSource {
            port: PortSpec { pos: 1, neg: 0 },
            value: 0.0,
            seed: 1,
        },
        // id 1: Voice B input flow source
        PortLawSpec::FlowSource {
            port: PortSpec { pos: 2, neg: 0 },
            value: 0.0,
            seed: 2,
        },
        // id 2: B+ power supply Norton current source (I = V_rail * g_rail)
        PortLawSpec::FlowSource {
            port: PortSpec { pos: 3, neg: 0 },
            value: 2.0 * g_rail,
            seed: 3,
        },
        // B+ supply series internal resistance (Norton conductance to ground)
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 3, neg: 0 },
            g: g_rail,
            seed: 4,
        },
        // Voice A nonlinear stage drawing current from shared B+ rail node 3
        PortLawSpec::TriodeValve {
            port: PortSpec { pos: 3, neg: 1 },
            g_plate: 1.8,
            v_sat: 0.85,
            asym: 0.25,
            v_grid_knee: 0.5,
            g_grid: 0.65,
            adaa: false,
            seed: 5,
        },
        // Voice B nonlinear stage drawing current from shared B+ rail node 3
        PortLawSpec::TriodeValve {
            port: PortSpec { pos: 3, neg: 2 },
            g_plate: 1.8,
            v_sat: 0.85,
            asym: 0.25,
            v_grid_knee: 0.5,
            g_grid: 0.65,
            adaa: false,
            seed: 6,
        },
        // Cathode/load resistors on Voice A and Voice B
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 1, neg: 0 },
            g: 1.0,
            seed: 7,
        },
        PortLawSpec::LinearConductance {
            port: PortSpec { pos: 2, neg: 0 },
            g: 1.0,
            seed: 8,
        },
    ];

    AtomicGraphSpec {
        num_nodes: 4,
        oversample: os,
        storages: vec![
            // Shared B+ reservoir capacitor (initialized at nominal 2.0 V)
            StorageSpec::Capacitive {
                port: PortSpec { pos: 3, neg: 0 },
                c: c_rail,
                initial_e: 2.0,
            },
            StorageSpec::Capacitive {
                port: PortSpec { pos: 1, neg: 0 },
                c: 4.0e-5,
                initial_e: 0.0,
            },
            StorageSpec::Capacitive {
                port: PortSpec { pos: 2, neg: 0 },
                c: 4.0e-5,
                initial_e: 0.0,
            },
        ],
        wavelines: Vec::new(),
        modals: Vec::new(),
        port_laws,
        junctions: Vec::new(),
        // Left = Voice A plate, Right = Voice B plate
        outputs: vec![
            OutputTapSpec::NodeEffort {
                node: 1,
                gain_l: 1.0,
                gain_r: 0.0,
            },
            OutputTapSpec::NodeEffort {
                node: 2,
                gain_l: 0.0,
                gain_r: 1.0,
            },
        ],
        events: Vec::new(),
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: false,
    }
}

/// Pure-data declarative 5-Atom snare drum spec (batter membrane + Airy QAV + wood-tip
/// Hunt–Crossley stick + shell air cavity gyrator + resonant head + snare wire rattle + top/bottom
/// stereo close mics).
pub fn atomic_snare_spec(
    f01_hz: f64,
    decay_base: f64,
    snare_rattle: f64,
    strike_r: f64,
    strike_vel: f64,
) -> AtomicGraphSpec {
    let f_top = f01_hz.clamp(90.0, 380.0);
    let f_bot = f_top * 1.18;
    let d_base = decay_base.clamp(1.2, 24.0);
    let rattle = snare_rattle.clamp(0.0, 1.5);
    let sr = strike_r.clamp(0.02, 0.85);
    let vel = strike_vel.clamp(0.2, 12.0);

    // Nodes: 1=stick, 2=batter strike, 3=batter air, 4=shell cavity, 5=reso air, 6=reso wire, 7=wire mass
    AtomicGraphSpec {
        num_nodes: 8,
        oversample: 1,
        storages: vec![
            // id 0: stick mass
            StorageSpec::Capacitive {
                port: PortSpec { pos: 1, neg: 0 },
                c: 0.012,
                initial_e: 0.0,
            },
            // id 1: shell air cavity compliance
            StorageSpec::Capacitive {
                port: PortSpec { pos: 4, neg: 0 },
                c: 0.0005,
                initial_e: 0.0,
            },
            // id 2: snare wire mass
            StorageSpec::Capacitive {
                port: PortSpec { pos: 7, neg: 0 },
                c: 0.0025,
                initial_e: 0.0,
            },
        ],
        wavelines: Vec::new(),
        modals: vec![
            // Batter head (top)
            ModalFieldSpec {
                source: MeshSourceSpec::CircularMembrane {
                    f01_hz: f_top,
                    num_modes: 36,
                    decay_base: d_base,
                    decay_hf: 2.2,
                    lug_asymmetry: 0.018,
                    qav_strength: 3.5e6,
                    ports: vec![
                        (PortSpec { pos: 2, neg: 0 }, sr, 0.3),
                        (PortSpec { pos: 3, neg: 0 }, 0.05, 0.0),
                    ],
                    radius_m: 0.175,
                    z_offset_m: 0.07,
                    normal_z: 1.0,
                },
                mics: Some(StereoMicArray::drum_head_close(1.0, 1.0)),
                rmt_tail: None,
                spr_radiation: None,
                pseudospectral_qav: None,
                initial_v: Vec::new(),
            },
            // Resonant head (bottom, phase-inverted close mic)
            ModalFieldSpec {
                source: MeshSourceSpec::CircularMembrane {
                    f01_hz: f_bot,
                    num_modes: 24,
                    decay_base: d_base * 1.15,
                    decay_hf: 2.6,
                    lug_asymmetry: 0.014,
                    qav_strength: 2.0e6,
                    ports: vec![
                        (PortSpec { pos: 5, neg: 0 }, 0.05, 0.0),
                        (PortSpec { pos: 6, neg: 0 }, 0.35, 1.1),
                    ],
                    radius_m: 0.175,
                    z_offset_m: -0.07,
                    normal_z: -1.0,
                },
                mics: Some(StereoMicArray::drum_head_close(-1.0, -1.0)),
                rmt_tail: None,
                spr_radiation: None,
                pseudospectral_qav: None,
                initial_v: Vec::new(),
            },
        ],
        port_laws: vec![
            // id 0: wood-tip Hunt-Crossley stick impact
            PortLawSpec::UnilateralContact {
                port: PortSpec { pos: 1, neg: 2 },
                stiffness: 2.0e7,
                alpha: 1.5,
                beta: 0.0003,
                gap: 0.0001,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.0,
                seed: 1,
            },
            // id 1: stick hand return damping
            PortLawSpec::LinearConductance {
                port: PortSpec { pos: 1, neg: 0 },
                g: 1.5,
                seed: 2,
            },
            // id 2: shell air vent loss
            PortLawSpec::LinearConductance {
                port: PortSpec { pos: 4, neg: 0 },
                g: 0.12,
                seed: 3,
            },
            // id 3: snare wire unilateral rattle contact
            PortLawSpec::UnilateralContact {
                port: PortSpec { pos: 6, neg: 7 },
                stiffness: 1.6e6,
                alpha: 1.5,
                beta: 0.0004,
                gap: 0.00002,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: rattle,
                seed: 13,
            },
            // id 4: snare wire suspension damping
            PortLawSpec::LinearConductance {
                port: PortSpec { pos: 7, neg: 0 },
                g: 2.0,
                seed: 14,
            },
        ],
        junctions: vec![
            JunctionSpec::Gyrator {
                a: PortSpec { pos: 3, neg: 0 },
                b: PortSpec { pos: 4, neg: 0 },
                g: 42.0,
            },
            JunctionSpec::Gyrator {
                a: PortSpec { pos: 4, neg: 0 },
                b: PortSpec { pos: 5, neg: 0 },
                g: 38.0,
            },
        ],
        outputs: vec![
            OutputTapSpec::ModalStereo {
                modal_id: 0,
                gain_l: 1.4,
                gain_r: 1.4,
            },
            OutputTapSpec::ModalStereo {
                modal_id: 1,
                gain_l: 0.65,
                gain_r: 0.65,
            },
        ],
        events: vec![AtomicEventSpec::Strike {
            time_sec: 0.002,
            storage_id: 0,
            velocity: vel,
            contact_id: Some(0),
            reset_disp: Some(0.0),
        }],
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: true,
    }
}

/// Pure-data declarative 5-Atom 3D DEC bronze cymbal spec (curved 3D DEC bell+bow mesh +
/// Airy QAV nonlinear shimmer cascade + GOE RMT high-frequency diffuse tail + ORTF overhead mics).
pub fn atomic_cymbal_spec(
    f0_hz: f64,
    decay_base: f64,
    qav_strength: f64,
    rmt_shimmer: f64,
    strike_vel: f64,
) -> AtomicGraphSpec {
    let f0 = f0_hz.clamp(140.0, 750.0);
    let d_base = decay_base.clamp(0.25, 8.0);
    let qav = qav_strength.clamp(0.0, 2.0e8);
    let rmt_gain = rmt_shimmer.clamp(0.0, 1.5);
    let vel = strike_vel.clamp(0.2, 12.0);

    AtomicGraphSpec {
        num_nodes: 3,
        oversample: 1,
        storages: vec![StorageSpec::Capacitive {
            port: PortSpec { pos: 1, neg: 0 },
            c: 0.010,
            initial_e: 0.0,
        }],
        wavelines: Vec::new(),
        modals: vec![ModalFieldSpec {
            source: MeshSourceSpec::CymbalMesh {
                n_rad: 7,
                n_ang: 14,
                radius_m: 0.24,
                compile: DecCompileSpec {
                    k_stretch: 0.14,
                    k_bend: 0.86,
                    freq_scale_hz: f0,
                    decay_base: d_base,
                    decay_hf: 1.8,
                    num_modes: 48,
                    airy_channels: 6,
                    airy_rank: 4,
                    airy_strength: qav,
                },
                ports: vec![DecPortBindingSpec {
                    port: PortSpec { pos: 2, neg: 0 },
                    vertex: 5 * 14 + 3,
                    gain: 1.0,
                    hf_rolloff: 0.02,
                    rms_normalize: true,
                }],
            },
            mics: Some(StereoMicArray::ortf(0.45, -0.15)),
            rmt_tail: if rmt_gain > 1e-4 {
                Some(RmtDiffuseSpec {
                    crossover_hz: 3_600.0,
                    upper_hz: 16_000.0,
                    decay_rate: d_base.clamp(0.4, 6.0),
                    qav_coupling: 0.42,
                    direct_coupling: 0.16,
                    wet_gain: rmt_gain,
                    seed: 42,
                })
            } else {
                None
            },
            spr_radiation: None,
            pseudospectral_qav: None,
            initial_v: Vec::new(),
        }],
        port_laws: vec![
            PortLawSpec::UnilateralContact {
                port: PortSpec { pos: 1, neg: 2 },
                stiffness: 2.5e7,
                alpha: 1.5,
                beta: 0.0002,
                gap: 0.0001,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.0,
                seed: 2,
            },
            PortLawSpec::LinearConductance {
                port: PortSpec { pos: 1, neg: 0 },
                g: 1.4,
                seed: 3,
            },
        ],
        junctions: Vec::new(),
        outputs: vec![OutputTapSpec::ModalStereo {
            modal_id: 0,
            gain_l: 1.2,
            gain_r: 1.2,
        }],
        events: vec![AtomicEventSpec::Strike {
            time_sec: 0.002,
            storage_id: 0,
            velocity: vel,
            contact_id: Some(0),
            reset_disp: Some(0.0),
        }],
        curves: Vec::new(),
        output_gain: 1.0,
        soft_clip: true,
    }
}
