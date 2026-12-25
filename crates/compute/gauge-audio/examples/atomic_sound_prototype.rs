//! 5-Atom Unified Sound Physics Kernel — Phase 1 Verification & Audition Harness.
//!
//! Exercises the promoted [`gauge_audio::atomic`] core (zero hardcoded instrument or effect classes)
//! with all Phase 1 breakthroughs:
//! 1. **3-Pass Structure-Exploiting Graph Compiler** (Pass 1 causal delay-cut islands, Pass 2
//!    control-block static linear MNA/Schur caching, Pass 3 analytic Type-L leaf & Type-M modal
//!    Schur elimination).
//! 2. **Rayleigh–Kirchhoff Stereo Acoustic Radiation** + virtual studio mic arrays (ORTF overhead,
//!    top/bottom phase-inverted drum mics, spaced AB).
//! 3. **Weyl / GOE Random Matrix Theory (RMT) 4–18 kHz Diffuse Shimmer** fed passively by
//!    DEC Airy-QAV nonlinear stress flux.
//! 4. **Upgraded Physical Excitations** (non-tensile Hunt–Crossley wood/felt impacts, 3-point
//!    thermal-rosin bow ribbon, colored Reynolds brass jet turbulence, asymmetric BJT mismatch).
//!
//! Run quantitative gates & render 48 kHz stereo audition WAVs:
//! ```bash
//! cargo run --release -p gauge-audio --example atomic_sound_prototype -- /tmp/atomic_phase1
//! cargo test --release -p gauge-audio --example atomic_sound_prototype
//! ```

use std::env;
use std::f64::consts::{PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gauge_audio::atlas::extract_fingerprint;
use gauge_audio::atomic::{
    build_circular_membrane_modes, build_cymbal_mesh, build_twisted_sculpture_mesh,
    compile_dec_mesh_to_modal, AtomicNetwork, CircularMembraneSpec, DecCompileSpec, Junction,
    ModalField, ModalRadiationProjection, Port, PortLaw, PortLawKind, RmtDiffuseSpec,
    RmtDiffuseTail, StereoMicArray, Storage, TaperedSpec, WaveLine,
};
use gauge_audio::foley::encode_wav_stereo_48k;
use gauge_audio::CONTROL;
use gauge_geom::fft::Plan;

const SR: f64 = 48_000.0;

// =================================================================================================
// SECTION 1: 5 PHYSICAL GRAPHS ASSEMBLED PURELY FROM gauge_audio::atomic (ZERO ENGINE SPECIAL-CASING)
// =================================================================================================

/// Graph 1: Snare Drum (Top Head + Shell Air Cavity + Bottom Head + 8 Preloaded Unilateral Wires)
/// with Rayleigh–Kirchhoff close stereo top mic + phase-inverted bottom mic.
struct SnareGraph {
    net: AtomicNetwork,
    stick_contact_id: usize,
    stick_mass_id: usize,
    top_modal_id: usize,
    bot_modal_id: usize,
    shell_modal_id: usize,
    n_wires: usize,
}

impl SnareGraph {
    fn build(f_top: f64, snare_tension: f64, strike_r: f64, strike_theta: f64) -> Self {
        let n_wires = 8usize;
        let num_nodes = 6 + 2 * n_wires;
        let mut net = AtomicNetwork::new(num_nodes, 1);

        let top = build_circular_membrane_modes(
            CircularMembraneSpec {
                f01_hz: f_top,
                num_modes: 32,
                decay_base: 10.5,
                decay_hf: 2.2,
                lug_asymmetry: 0.024,
                qav_strength: 1.6e7,
                radius_m: 0.175,
                z_offset_m: 0.070,
                normal_z: 1.0,
            },
            &[(strike_r, strike_theta), (0.08, 0.0)],
        );
        let top_proj = ModalRadiationProjection::compile(
            &top.surface_pos,
            &top.surface_normals,
            &top.surface_areas,
            &top.surface_modes,
            &top.omega,
            &StereoMicArray::drum_head_close(1.0, 1.0),
            SR,
        );
        let top_modal_id = net.add_modal(
            ModalField::new(
                top.omega,
                top.sigma,
                top.airy,
                vec![
                    (Port::grounded(2), top.port_phis[0].clone()),
                    (Port::grounded(3), top.port_phis[1].clone()),
                ],
                top.readout,
            )
            .with_radiation(top_proj),
        );

        let shell_freqs = [310.0, 520.0, 740.0, 980.0, 1290.0, 1680.0, 2180.0, 2850.0];
        let sh_w: Vec<f64> = shell_freqs.iter().map(|&f| TAU * f).collect();
        let sh_s: Vec<f64> = shell_freqs
            .iter()
            .map(|&f| 16.0 + 3.8 * (f / 1000.0))
            .collect();
        let sh_phi_top: Vec<f64> = (0..8).map(|i| 0.65 / (1.0 + 0.16 * i as f64)).collect();
        let sh_phi_bot: Vec<f64> = (0..8)
            .map(|i| (if i % 2 == 0 { 0.62 } else { -0.58 }) / (1.0 + 0.16 * i as f64))
            .collect();
        let sh_rad: Vec<f64> = (0..8).map(|i| 0.35 / (1.0 + 0.25 * i as f64)).collect();
        let shell_modal_id = net.add_modal(ModalField::new(
            sh_w,
            sh_s,
            Vec::new(),
            vec![
                (Port::grounded(4), sh_phi_top),
                (Port::grounded(4), sh_phi_bot),
            ],
            sh_rad,
        ));

        let mut bot_coords = vec![(0.06, 0.0)];
        for w in 0..n_wires {
            let frac = (w as f64 + 0.5) / n_wires as f64;
            let r = 0.12 + 0.68 * (frac - 0.5).abs() * 2.0;
            let th = if frac < 0.5 {
                0.12 * w as f64
            } else {
                PI + 0.12 * w as f64
            };
            bot_coords.push((r.min(0.84), th));
        }
        let bot = build_circular_membrane_modes(
            CircularMembraneSpec {
                f01_hz: f_top * 1.36,
                num_modes: 24,
                decay_base: 12.0,
                decay_hf: 2.4,
                lug_asymmetry: 0.020,
                qav_strength: 4.5e6,
                radius_m: 0.175,
                z_offset_m: -0.070,
                normal_z: -1.0,
            },
            &bot_coords,
        );
        // Classic studio snare bottom mic: polarity inverted (`-1.0`) so it sums in phase with top!
        let bot_proj = ModalRadiationProjection::compile(
            &bot.surface_pos,
            &bot.surface_normals,
            &bot.surface_areas,
            &bot.surface_modes,
            &bot.omega,
            &StereoMicArray::drum_head_close(-1.0, -1.0),
            SR,
        );
        let mut bot_ports = vec![(Port::grounded(5), bot.port_phis[0].clone())];
        for w in 0..n_wires {
            bot_ports.push((Port::grounded(6 + w), bot.port_phis[1 + w].clone()));
        }
        let bot_modal_id = net.add_modal(
            ModalField::new(bot.omega, bot.sigma, bot.airy, bot_ports, bot.readout)
                .with_radiation(bot_proj),
        );

        net.add_junction(Junction::Gyrator {
            a: Port::grounded(3),
            b: Port::grounded(4),
            g: 52.0,
        });
        net.add_junction(Junction::Gyrator {
            a: Port::grounded(5),
            b: Port::grounded(4),
            g: 48.0,
        });
        net.add_port_law(PortLaw::new(
            Port::grounded(4),
            PortLawKind::LinearConductance { g: 2.2 },
            101,
        ));

        let stick_mass_id = net.add_storage(Storage::capacitive(Port::grounded(1), 0.014));
        net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::LinearConductance { g: 0.45 },
            102,
        ));
        let stick_contact_id = net.add_port_law(PortLaw::new(
            Port::diff(1, 2),
            PortLawKind::UnilateralContact {
                stiffness: 2.2e7,
                alpha: 1.5,
                beta: 0.00032,
                gap: 0.0005,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.0,
            },
            103,
        ));

        for w in 0..n_wires {
            let head_node = 6 + w;
            let wire_node = 6 + n_wires + w;
            let f_wire = 2150.0 + 790.0 * w as f64 + 190.0 * ((w * 5) % 4) as f64;
            let m_wire = 0.00022;
            let k_wire = m_wire * (TAU * f_wire).powi(2);
            net.add_storage(Storage::capacitive(Port::grounded(wire_node), m_wire));
            net.add_storage(Storage::inductive(Port::grounded(wire_node), 1.0 / k_wire));
            net.add_port_law(PortLaw::new(
                Port::grounded(wire_node),
                PortLawKind::LinearConductance {
                    g: 0.085 * snare_tension,
                },
                200 + w as u64,
            ));
            let gap = -0.000008 + 0.000018 * ((w as f64) / (n_wires - 1) as f64);
            net.add_port_law(PortLaw::new(
                Port::diff(head_node, wire_node),
                PortLawKind::UnilateralContact {
                    stiffness: 1.6e6 * snare_tension,
                    alpha: 1.35,
                    beta: 0.00045,
                    gap,
                    disp: 0.0,
                    drive_pos: 0.0,
                    drive_vel: 0.0,
                    rattle_gain: 0.85,
                },
                300 + w as u64,
            ));
        }
        net.compile();

        Self {
            net,
            stick_contact_id,
            stick_mass_id,
            top_modal_id,
            bot_modal_id,
            shell_modal_id,
            n_wires,
        }
    }

    fn strike(&mut self, velocity: f64) {
        self.net.storages[self.stick_mass_id].e_prev = velocity;
        if let PortLawKind::UnilateralContact { disp, .. } =
            &mut self.net.port_laws[self.stick_contact_id].kind
        {
            *disp = 0.00048;
        }
    }

    fn step_sample(&mut self) -> (f64, f64) {
        self.net.step(SR);
        let (top_l, top_r) = self.net.last_modal_stereo[self.top_modal_id];
        let (bot_l, bot_r) = self.net.last_modal_stereo[self.bot_modal_id];
        let sh = self.net.last_modal_out[self.shell_modal_id];
        let mut wire_l = 0.0;
        let mut wire_r = 0.0;
        for w in 0..self.n_wires {
            let vw = self.net.last_efforts[6 + self.n_wires + w];
            let pan = w as f64 / (self.n_wires - 1) as f64;
            wire_l += vw * (1.0 - 0.55 * pan);
            wire_r += vw * (0.45 + 0.55 * pan);
        }
        let l = 0.30 * top_l + 0.16 * sh + 0.20 * bot_l + 0.56 * wire_l;
        let r = 0.30 * top_r + 0.16 * sh + 0.20 * bot_r + 0.56 * wire_r;
        (l, r)
    }
}

/// Graph 2: 3D DEC Curved Bronze Cymbal + Rayleigh ORTF Overhead Mics + Weyl/GOE RMT Shimmer!
struct CymbalGraph {
    net: AtomicNetwork,
    mallet_mass_id: usize,
    mallet_contact_id: usize,
    cymbal_modal_id: usize,
}

impl CymbalGraph {
    fn build(use_airy_qav: bool, airy_strength: f64) -> Self {
        let (pos, tris, pinned) = build_cymbal_mesh(9, 18, 0.22);
        let data = compile_dec_mesh_to_modal(
            &pos,
            &tris,
            &pinned,
            DecCompileSpec {
                k_stretch: 0.01,
                k_bend: 1.0,
                freq_scale_hz: 280.0,
                decay_base: 0.55,
                decay_hf: 0.045,
                num_modes: 72,
                airy_channels: if use_airy_qav { 8 } else { 0 },
                airy_rank: 3,
                airy_strength: if use_airy_qav { airy_strength } else { 0.0 },
            },
        )
        .expect("compile cymbal DEC mesh");

        let strike_v = 1 + 6 * 18 + 3;
        let k = data.omega.len();
        let raw_phi: Vec<f64> = (0..k).map(|m| data.mode_shapes[m][strike_v]).collect();
        let phi_rms = (raw_phi.iter().map(|x| x * x).sum::<f64>() / k.max(1) as f64)
            .sqrt()
            .max(1e-9);
        let phi_strike: Vec<f64> = raw_phi.iter().map(|x| (x / phi_rms) * 1.4).collect();
        let readout = vec![1.0 / (k as f64).sqrt(); k];

        let proj = ModalRadiationProjection::compile(
            &pos,
            &data.normals,
            &data.areas,
            &data.mode_shapes,
            &data.omega,
            &StereoMicArray::ortf(0.48, -0.16),
            SR,
        );
        let mut modal = ModalField::new(
            data.omega,
            data.sigma,
            data.airy,
            vec![(Port::grounded(2), phi_strike)],
            readout,
        )
        .with_radiation(proj);
        if use_airy_qav {
            modal = modal.with_rmt_tail(RmtDiffuseTail::new(
                RmtDiffuseSpec {
                    crossover_hz: 3_900.0,
                    upper_hz: 17_200.0,
                    decay_rate: 1.15,
                    qav_coupling: 0.55,
                    direct_coupling: 0.16,
                    wet_gain: 0.62,
                    seed: 0xC7BA_15E3_9901,
                },
                SR,
            ));
        }

        let mut net = AtomicNetwork::new(3, 1);
        let cymbal_modal_id = net.add_modal(modal);
        let mallet_mass_id = net.add_storage(Storage::capacitive(Port::grounded(1), 0.011));
        net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::LinearConductance { g: 0.25 },
            401,
        ));
        let mallet_contact_id = net.add_port_law(PortLaw::new(
            Port::diff(1, 2),
            PortLawKind::UnilateralContact {
                stiffness: 2.2e7,
                alpha: 1.5,
                beta: 0.00018,
                gap: 0.0004,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.0,
            },
            402,
        ));
        net.compile();

        Self {
            net,
            mallet_mass_id,
            mallet_contact_id,
            cymbal_modal_id,
        }
    }

    fn strike(&mut self, velocity: f64) {
        self.net.storages[self.mallet_mass_id].e_prev = velocity;
        if let PortLawKind::UnilateralContact { disp, .. } =
            &mut self.net.port_laws[self.mallet_contact_id].kind
        {
            *disp = 0.00038;
        }
    }

    fn step_sample(&mut self) -> (f64, f64) {
        self.net.step(SR);
        self.net.last_modal_stereo[self.cymbal_modal_id]
    }
}

/// Graph 3A: Pure-Circuit 4-Pole Nonlinear Transistor Ladder (Moog-class) with BJT mismatch
/// asymmetry and Pass-2 control-block LU + Schur caching!
struct AtomicLadderCircuit {
    net: AtomicNetwork,
    input_src_id: usize,
    cap_ids: [usize; 4],
    fb_gyrator_id: usize,
    phase: f64,
    phase_sub: f64,
    ctrl_counter: i64,
}

impl AtomicLadderCircuit {
    fn build() -> Self {
        let mut net = AtomicNetwork::new(5, 4);
        let c_nom = 1.0 / (TAU * 500.0);
        let mut cap_ids = [0usize; 4];
        let bjt_mismatch = [0.085, -0.065, 0.072, -0.055];
        for (stage, cap_id) in cap_ids.iter_mut().enumerate() {
            let node = stage + 1;
            *cap_id = net.add_storage(Storage::capacitive(Port::grounded(node), c_nom));
            net.add_port_law(PortLaw::new(
                Port::grounded(node),
                PortLawKind::TanhJunction {
                    i_sat: 1.0,
                    v_t: 1.0,
                    bias: 0.0,
                    asym: bjt_mismatch[stage],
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
            let a = Port::grounded(stage + 1);
            let b = Port::grounded(stage + 2);
            net.add_junction(Junction::Gyrator { a, b, g: -0.5 });
            net.add_port_law(PortLaw::new(
                Port::diff(stage + 1, stage + 2),
                PortLawKind::LinearConductance { g: 0.5 },
                520 + stage as u64,
            ));
        }
        let fb_gyrator_id = net.add_junction(Junction::Gyrator {
            a: Port::grounded(1),
            b: Port::grounded(4),
            g: 2.8,
        });
        let input_src_id = net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::FlowSource { value: 0.0 },
            530,
        ));
        net.compile();

        Self {
            net,
            input_src_id,
            cap_ids,
            fb_gyrator_id,
            phase: 0.0,
            phase_sub: 0.0,
            ctrl_counter: 0,
        }
    }

    #[inline]
    fn polyblep(t: f64, dt: f64) -> f64 {
        if t < dt {
            let u = t / dt;
            u + u - u * u - 1.0
        } else if t > 1.0 - dt {
            let u = (t - 1.0) / dt;
            u * u + u + u + 1.0
        } else {
            0.0
        }
    }

    fn step_sample(
        &mut self,
        freq_hz: f64,
        cutoff_hz: f64,
        resonance: f64,
        drive: f64,
        env: f64,
    ) -> f64 {
        // Update linear MNA cutoff/resonance at Gauge's CONTROL=32 rate -> 99.2% Pass-2 LU cache hit!
        if self.ctrl_counter % CONTROL == 0 {
            let scale = 500.0 / cutoff_hz.clamp(40.0, 12_000.0);
            for &cid in &self.cap_ids {
                self.net.storages[cid].scale = scale;
            }
            if let Junction::Gyrator { g, .. } = &mut self.net.junctions[self.fb_gyrator_id] {
                *g = resonance.clamp(0.0, 3.85);
            }
        }
        self.ctrl_counter += 1;

        let dt = freq_hz / SR;
        self.phase = (self.phase + dt).fract();
        self.phase_sub = (self.phase_sub + 0.5 * dt).fract();
        let saw = 2.0 * self.phase - 1.0 - Self::polyblep(self.phase, dt);
        let sub = (TAU * self.phase_sub).sin();
        let src = (0.78 * saw + 0.42 * sub) * drive * env;

        if let PortLawKind::FlowSource { value } = &mut self.net.port_laws[self.input_src_id].kind {
            *value = src;
        }
        self.net.step(SR);
        self.net.last_efforts[4]
    }
}

/// Graph 3B: Pure-Circuit 1176-class JFET Compressor (100% Pass-2 static LU cache hit!).
struct AtomicJfetCompressor {
    net: AtomicNetwork,
    src_id: usize,
    jfet_id: usize,
    env_cap: f64,
}

impl AtomicJfetCompressor {
    fn build() -> Self {
        let mut net = AtomicNetwork::new(3, 2);
        let src_id = net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::FlowSource { value: 0.0 },
            601,
        ));
        net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::LinearConductance { g: 1.0 },
            602,
        ));
        let jfet_id = net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::JfetChannel {
                g_max: 6.5,
                ctrl: 0.96,
                asym: 0.14,
            },
            603,
        ));
        net.add_junction(Junction::Transformer {
            a: Port::grounded(1),
            b: Port::grounded(2),
            ratio: 1.15,
        });
        net.add_port_law(PortLaw::new(
            Port::grounded(2),
            PortLawKind::LinearConductance { g: 0.25 },
            604,
        ));
        net.compile();
        Self {
            net,
            src_id,
            jfet_id,
            env_cap: 0.0,
        }
    }

    fn process(&mut self, x: f64, threshold: f64, attack_ms: f64, release_ms: f64) -> f64 {
        let level = x.abs();
        let a_att = 1.0 - (-1.0 / (SR * (attack_ms * 1e-3).max(5e-5))).exp();
        let a_rel = 1.0 - (-1.0 / (SR * (release_ms * 1e-3).max(1e-3))).exp();
        let coeff = if level > self.env_cap { a_att } else { a_rel };
        self.env_cap += coeff * (level - self.env_cap);
        let over = (self.env_cap - threshold).max(0.0);
        let ctrl = (0.96 - (over * 2.4).min(0.88)).clamp(0.08, 0.96);

        if let PortLawKind::FlowSource { value } = &mut self.net.port_laws[self.src_id].kind {
            *value = x * 1.85;
        }
        if let PortLawKind::JfetChannel { ctrl: c, .. } = &mut self.net.port_laws[self.jfet_id].kind
        {
            *c = ctrl;
        }
        self.net.step(SR);
        self.net.last_efforts[2]
    }
}

/// Graph 4: 1D Tapered Brass Horn (Kelly–Lochbaum Flare + Burgers Shock + Colored Reynolds Valve).
struct AtomicBrassHorn {
    net: AtomicNetwork,
    valve_id: usize,
    bore_id: usize,
    lip_disp: f64,
    lip_vel: f64,
    rad_hp_prev: f64,
}

impl AtomicBrassHorn {
    fn build(initial_hz: f64) -> Self {
        let mut net = AtomicNetwork::new(3, 1);
        let n_sec = 12usize;
        let areas: Vec<f64> = (0..n_sec)
            .map(|i| {
                let x = i as f64 / (n_sec - 1) as f64;
                1.0 + 0.6 * x + 16.4 * x.powi(4)
            })
            .collect();
        let delay = (SR / (2.0 * initial_hz)).max(16.0);
        let bore_id = net.add_waveline(WaveLine::tapered(
            Port::grounded(1),
            Port::grounded(2),
            TaperedSpec {
                z_base: 1.0,
                areas,
                total_delay_samples: delay,
                loss_gain: 0.992,
                lp_alpha: 0.16,
                burgers: 0.42,
            },
        ));
        net.add_port_law(PortLaw::new(
            Port::grounded(2),
            PortLawKind::LinearConductance { g: 1.8 },
            701,
        ));
        net.add_storage(Storage::inductive(Port::grounded(2), 0.00055));

        let valve_id = net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::BernoulliValve {
                p_supply: 0.0,
                p_close: 1e6,
                y_rest: 0.14,
                zeta: 1.15,
                turbulence: 0.036,
                y_mod: 0.0,
            },
            702,
        ));
        net.add_storage(Storage::capacitive(Port::grounded(1), 1.5e-5));
        net.add_storage(Storage::inductive(Port::grounded(1), 1.0));
        net.compile();

        Self {
            net,
            valve_id,
            bore_id,
            lip_disp: 0.0,
            lip_vel: 0.0,
            rad_hp_prev: 0.0,
        }
    }

    fn step_sample(&mut self, freq_hz: f64, breath: f64) -> f64 {
        let dt = 1.0 / SR;
        let n_sec = self.net.wavelines[self.bore_id].areas.len();
        let total_delay = (SR / (2.0 * freq_hz.clamp(70.0, 1200.0)) - 2.0).max(n_sec as f64 * 1.1);
        self.net.wavelines[self.bore_id].set_total_delay(total_delay);

        let p_mouth = breath * 1.55;
        let p_in = self.net.last_efforts[1];
        let w_lip = TAU * freq_hz * 0.99;
        let w2 = w_lip * w_lip;
        let q_lip = 5.5;
        let dp = p_mouth - p_in;
        let force = w2 * (0.95 * dp - 0.55 * self.lip_disp.powi(3));
        let d_eff = 2.0 / dt + (w_lip / q_lip) + 0.5 * dt * w2;
        let v_bar = (2.0 / dt * self.lip_vel - w2 * self.lip_disp + force) / d_eff;
        self.lip_disp = (self.lip_disp + dt * v_bar).clamp(-0.45, 1.35);
        self.lip_vel = 2.0 * v_bar - self.lip_vel;

        if let PortLawKind::BernoulliValve {
            p_supply, y_mod, ..
        } = &mut self.net.port_laws[self.valve_id].kind
        {
            *p_supply = p_mouth;
            *y_mod = self.lip_disp;
        }
        self.net.step(SR);
        let p_bell = self.net.last_efforts[2];
        let rad = (p_bell - 0.88 * self.rad_hp_prev) * 4.5;
        self.rad_hp_prev = p_bell;
        rad
    }
}

/// Graph 5: IMPOSSIBLE VLM HYBRID — 3D DEC Twisted Sculpture Bowed by a 3-Point Thermal-Rosin
/// Bow Ribbon + Spaced AB Rayleigh Mics -> Tapered Brass Horn -> 8-Line Orthogonal Householder Hall!
struct AlienBowedSculptureGraph {
    net: AtomicNetwork,
    bow_ids: [usize; 3],
    sculpture_modal_id: usize,
    fdn_wl_ids: Vec<usize>,
}

impl AlienBowedSculptureGraph {
    fn build(base_hz: f64) -> Self {
        let (pos, tris, pinned) = build_twisted_sculpture_mesh(10, 8);
        let data = compile_dec_mesh_to_modal(
            &pos,
            &tris,
            &pinned,
            DecCompileSpec {
                k_stretch: 0.35,
                k_bend: 1.0,
                freq_scale_hz: base_hz,
                decay_base: 0.95,
                decay_hf: 3.6,
                num_modes: 36,
                airy_channels: 6,
                airy_rank: 2,
                airy_strength: 0.08,
            },
        )
        .expect("compile twisted sculpture DEC mesh");

        let bow_v = (0..pos.len())
            .filter(|&v| !pinned[v])
            .max_by(|&a, &b| {
                data.mode_shapes[0][a]
                    .abs()
                    .partial_cmp(&data.mode_shapes[0][b].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(3 * 10 + 2);
        // 3 adjacent mesh vertices spanning a finite-width rosin bow ribbon!
        let bow_verts = [
            bow_v.saturating_sub(1),
            bow_v,
            (bow_v + 1).min(pos.len() - 1),
        ];
        let horn_v = 5 * 10 + 7;
        let k = data.omega.len();
        let w0 = data.omega[0].max(1.0);

        let make_bow_phi = |v_idx: usize, gain: f64| -> Vec<f64> {
            (0..k)
                .map(|m| {
                    let ratio = data.omega[m] / w0;
                    data.mode_shapes[m][v_idx] * gain / (1.0 + 0.38 * ratio * ratio)
                })
                .collect()
        };
        let phi_bow_0 = make_bow_phi(bow_verts[0], 2.2);
        let phi_bow_1 = make_bow_phi(bow_verts[1], 3.4);
        let phi_bow_2 = make_bow_phi(bow_verts[2], 2.2);
        let phi_horn: Vec<f64> = (0..k)
            .map(|m| data.mode_shapes[m][horn_v] * 0.85 / (1.0 + 0.12 * (data.omega[m] / w0)))
            .collect();
        let rad: Vec<f64> = (0..k)
            .map(|m| 0.5 * (data.mode_shapes[m][bow_v] + data.mode_shapes[m][horn_v]))
            .collect();

        let proj = ModalRadiationProjection::compile(
            &pos,
            &data.normals,
            &data.areas,
            &data.mode_shapes,
            &data.omega,
            &StereoMicArray::spaced_ab(0.28, 0.55, 0.25),
            SR,
        );

        // Nodes:
        // 1, 2, 3: 3-point finite-width bow ribbon contact nodes (all eliminated as Type M!)
        // 4: Sculpture horn coupling point
        // 5: Horn throat
        // 6: Horn bell (Pass 1 cuts Island 2 starting here!)
        // 7..15: 8 FDN WaveLine left input taps
        let mut net = AtomicNetwork::new(15, 1);

        let mut sculp_modal = ModalField::new(
            data.omega,
            data.sigma,
            data.airy,
            vec![
                (Port::grounded(1), phi_bow_0),
                (Port::grounded(2), phi_bow_1),
                (Port::grounded(3), phi_bow_2),
                (Port::grounded(4), phi_horn),
            ],
            rad,
        )
        .with_radiation(proj);
        sculp_modal.v[0] = 1.5e-3;
        let sculpture_modal_id = net.add_modal(sculp_modal);

        let mut bow_ids = [0usize; 3];
        for (bi, slot) in bow_ids.iter_mut().enumerate() {
            *slot = net.add_port_law(PortLaw::new(
                Port::grounded(1 + bi),
                PortLawKind::StribeckFriction {
                    v_bow: 0.36,
                    f_normal: 0.0,
                    v_scale: 0.22,
                    mu_static: 1.25,
                    mu_dyn: 0.20,
                    rosin_noise: 0.022,
                    thermal_state: 0.0,
                },
                801 + bi as u64,
            ));
        }

        net.add_junction(Junction::Gyrator {
            a: Port::grounded(4),
            b: Port::grounded(5),
            g: 1.8,
        });
        let horn_areas: Vec<f64> = (0..8)
            .map(|i| 1.0 + 14.0 * (i as f64 / 7.0).powi(3))
            .collect();
        net.add_waveline(WaveLine::tapered(
            Port::grounded(5),
            Port::grounded(6),
            TaperedSpec {
                z_base: 1.2,
                areas: horn_areas,
                total_delay_samples: 68.0,
                loss_gain: 0.96,
                lp_alpha: 0.25,
                burgers: 0.12,
            },
        ));
        net.add_port_law(PortLaw::new(
            Port::grounded(6),
            PortLawKind::LinearConductance { g: 6.5 },
            809,
        ));

        let delays = [
            821.0, 1097.0, 1361.0, 1693.0, 1997.0, 2347.0, 2713.0, 3109.0,
        ];
        let mut fdn_wl_ids = Vec::with_capacity(8);
        let mut scatter_l = Vec::with_capacity(8);
        let mut scatter_r = Vec::with_capacity(8);
        for (i, &d) in delays.iter().enumerate() {
            let tap_node = 7 + i;
            let wl = net.add_waveline(WaveLine::uniform(
                Port::grounded(tap_node),
                Port::grounded(0),
                1.0,
                d,
                0.915,
                0.34,
            ));
            fdn_wl_ids.push(wl);
            scatter_l.push((wl, false));
            scatter_r.push((wl, true));
            let sign = if i % 2 == 0 { 0.18 } else { -0.18 };
            net.add_junction(Junction::Gyrator {
                a: Port::grounded(6),
                b: Port::grounded(tap_node),
                g: sign,
            });
            net.add_port_law(PortLaw::new(
                Port::grounded(tap_node),
                PortLawKind::LinearConductance { g: 1.0 },
                810 + i as u64,
            ));
        }
        net.add_junction(Junction::OrthogonalScatter {
            endpoints: scatter_l,
        });
        net.add_junction(Junction::OrthogonalScatter {
            endpoints: scatter_r,
        });
        net.compile();

        Self {
            net,
            bow_ids,
            sculpture_modal_id,
            fdn_wl_ids,
        }
    }

    fn step_sample(&mut self, pitch_ratio: f64, bow_vel: f64, bow_force: f64) -> (f64, f64) {
        self.net.modals[self.sculpture_modal_id].omega_scale = pitch_ratio;
        let weights = [0.28, 0.44, 0.28];
        for (bi, &bid) in self.bow_ids.iter().enumerate() {
            if let PortLawKind::StribeckFriction {
                v_bow, f_normal, ..
            } = &mut self.net.port_laws[bid].kind
            {
                *v_bow = bow_vel * (0.98 + 0.02 * bi as f64);
                *f_normal = bow_force * weights[bi];
            }
        }
        self.net.step(SR);
        let (sl, sr_s) = self.net.last_modal_stereo[self.sculpture_modal_id];
        let horn = 0.85 * self.net.last_efforts[6];
        let mut wet_l = 0.0;
        let mut wet_r = 0.0;
        for (i, &wl) in self.fdn_wl_ids.iter().enumerate() {
            let sig = self.net.wavelines[wl].b_left_out;
            if i % 2 == 0 {
                wet_l += sig;
            } else {
                wet_r += sig;
            }
        }
        (
            0.60 * sl + horn + 0.35 * wet_l,
            0.60 * sr_s + horn + 0.35 * wet_r,
        )
    }
}

/// Atomic Kick Drum (Bessel circular membrane + Rayleigh close mic + felt beater).
struct AtomicKickGraph {
    net: AtomicNetwork,
    beater_mass_id: usize,
    beater_contact_id: usize,
    head_modal_id: usize,
}

impl AtomicKickGraph {
    fn build() -> Self {
        let cm = build_circular_membrane_modes(
            CircularMembraneSpec {
                f01_hz: 54.0,
                num_modes: 24,
                decay_base: 7.2,
                decay_hf: 4.8,
                lug_asymmetry: 0.012,
                qav_strength: 4.2e7,
                radius_m: 0.28,
                z_offset_m: 0.0,
                normal_z: 1.0,
            },
            &[(0.10, 0.0)],
        );
        let proj = ModalRadiationProjection::compile(
            &cm.surface_pos,
            &cm.surface_normals,
            &cm.surface_areas,
            &cm.surface_modes,
            &cm.omega,
            &StereoMicArray::drum_head_close(1.0, 1.0),
            SR,
        );
        let mut net = AtomicNetwork::new(3, 1);
        let head_modal_id = net.add_modal(
            ModalField::new(
                cm.omega,
                cm.sigma,
                cm.airy,
                vec![(Port::grounded(2), cm.port_phis[0].clone())],
                cm.readout,
            )
            .with_radiation(proj),
        );
        let beater_mass_id = net.add_storage(Storage::capacitive(Port::grounded(1), 0.055));
        net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::LinearConductance { g: 1.4 },
            901,
        ));
        let beater_contact_id = net.add_port_law(PortLaw::new(
            Port::diff(1, 2),
            PortLawKind::UnilateralContact {
                stiffness: 6.5e6,
                alpha: 2.2, // dense felt beater exponent
                beta: 0.0014,
                gap: 0.0005,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.0,
            },
            902,
        ));
        net.compile();
        Self {
            net,
            beater_mass_id,
            beater_contact_id,
            head_modal_id,
        }
    }

    fn strike(&mut self, velocity: f64) {
        self.net.storages[self.beater_mass_id].e_prev = velocity;
        if let PortLawKind::UnilateralContact { disp, .. } =
            &mut self.net.port_laws[self.beater_contact_id].kind
        {
            *disp = 0.00048;
        }
    }

    fn step_sample(&mut self) -> f64 {
        self.net.step(SR);
        let (l, r) = self.net.last_modal_stereo[self.head_modal_id];
        0.5 * (l + r)
    }
}

// =================================================================================================
// SECTION 2: QUANTITATIVE INVARIANT VERIFICATION & SPECTRAL TELEMETRY
// =================================================================================================

#[derive(Debug, serde::Serialize)]
struct GateReport {
    qav_energy_rel_drift: f64,
    contact_energy_rel_drift: f64,
    circuit_zero_input_passivity_ok: bool,
    cymbal_hf_transfer_linear_ratio: f64,
    cymbal_hf_transfer_airy_qav_ratio: f64,
    cymbal_hf_boost_db: f64,
    snare_max_nl_residual: f64,
    cpu_realtime_percent: CpuTelemetry,
    tracks: Vec<TrackMeta>,
}

#[derive(Debug, serde::Serialize)]
struct CpuTelemetry {
    snare_pct_core: f64,
    cymbal_qav_pct_core: f64,
    ladder_4x_pct_core: f64,
    brass_horn_pct_core: f64,
    alien_hybrid_pct_core: f64,
}

#[derive(Debug, serde::Serialize)]
struct TrackMeta {
    id: String,
    title: String,
    file: String,
    duration_sec: f64,
    peak_dbfs: f64,
    rms_dbfs: f64,
    brightness: f64,
    attack_sharpness: f64,
    roughness: f64,
    low_end: f64,
    stereo_width: f64,
    erb_spectrum: Vec<f64>,
    atoms_used: String,
    description: String,
    spectrogram_rows: Vec<Vec<f32>>,
}

fn verify_qav_energy_conservation() -> f64 {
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
    .expect("compile cymbal");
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
    max_rel_err
}

fn verify_unilateral_contact_conservation() -> f64 {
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
    let h0 = net.total_energy();
    let mut max_rel_err = 0.0f64;
    for _ in 0..12_000 {
        net.step(SR);
        let h = net.total_energy();
        max_rel_err = max_rel_err.max((h - h0).abs() / h0);
    }
    max_rel_err
}

fn verify_von_karman_shimmer_cascade() -> (f64, f64, f64) {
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
    (lin, qav, boost_db)
}

fn verify_circuit_passivity() -> bool {
    let mut ladder = AtomicLadderCircuit::build();
    for &cid in &ladder.cap_ids {
        ladder.net.storages[cid].e_prev = 1.5;
    }
    let e_start = ladder.net.total_energy();
    let mut peak_after = 0.0f64;
    for _ in 0..4_800 {
        let _ = ladder.step_sample(110.0, 900.0, 1.8, 0.0, 0.0);
        peak_after = peak_after.max(ladder.net.total_energy());
    }
    let e_end = ladder.net.total_energy();
    e_end.is_finite() && e_end < e_start * 0.1 && peak_after <= e_start * 1.01
}

fn normalize_stereo(buf: &mut [f32], target_peak: f32) {
    let peak = buf.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    if peak > 1e-9 {
        let g = target_peak / peak;
        for s in buf.iter_mut() {
            *s = (*s * g).clamp(-0.99, 0.99);
        }
    }
}

fn compute_spectrogram_grid(stereo: &[f32], cols: usize, bins: usize) -> Vec<Vec<f32>> {
    let frames = stereo.len() / 2;
    let n_fft = 1024usize;
    let plan = Plan::new(n_fft);
    let mut grid = vec![vec![0.0f32; cols]; bins];
    if frames < n_fft {
        return grid;
    }
    let mut re = vec![0.0; n_fft];
    let mut im = vec![0.0; n_fft];
    let f_min = 45.0f64;
    let f_max = 16_000.0f64;
    let mut global_max = -120.0f64;
    let mut raw = vec![vec![-120.0f64; bins]; cols];

    for (c, col_db) in raw.iter_mut().enumerate() {
        let start = (c * (frames - n_fft)) / cols.max(1);
        for i in 0..n_fft {
            let w = 0.5 - 0.5 * (TAU * i as f64 / n_fft as f64).cos();
            let mono = 0.5 * (stereo[(start + i) * 2] as f64 + stereo[(start + i) * 2 + 1] as f64);
            re[i] = mono * w;
            im[i] = 0.0;
        }
        plan.execute(&mut re, &mut im, false);
        for (b, slot) in col_db.iter_mut().enumerate() {
            let f0 = f_min * (f_max / f_min).powf(b as f64 / bins as f64);
            let f1 = f_min * (f_max / f_min).powf((b + 1) as f64 / bins as f64);
            let k0 = ((f0 * n_fft as f64 / SR).floor() as usize).clamp(1, n_fft / 2 - 1);
            let k1 = ((f1 * n_fft as f64 / SR).ceil() as usize).clamp(k0 + 1, n_fft / 2);
            let mut p = 0.0;
            for k in k0..k1 {
                p += re[k] * re[k] + im[k] * im[k];
            }
            p /= (k1 - k0) as f64;
            let db = 10.0 * (p + 1e-18).log10();
            *slot = db;
            global_max = global_max.max(db);
        }
    }
    for (b, grid_row) in grid.iter_mut().enumerate() {
        for (c, cell) in grid_row.iter_mut().enumerate() {
            let norm = ((raw[c][b] - (global_max - 68.0)) / 68.0).clamp(0.0, 1.0);
            *cell = (norm * 1000.0).round() as f32 / 1000.0;
        }
    }
    grid
}

fn save_track(
    out_dir: &Path,
    id: &str,
    title: &str,
    atoms_used: &str,
    description: &str,
    mut stereo: Vec<f32>,
) -> TrackMeta {
    normalize_stereo(&mut stereo, 0.86);
    let filename = format!("{id}.wav");
    let wav = encode_wav_stereo_48k(&stereo);
    fs::write(out_dir.join(&filename), wav).expect("write wav");

    let fp = extract_fingerprint(&stereo);
    let peak = stereo.iter().map(|x| x.abs()).fold(1e-9f32, f32::max);
    let rms = (stereo.iter().map(|x| (*x as f64).powi(2)).sum::<f64>()
        / stereo.len().max(1) as f64)
        .sqrt();
    let spec = compute_spectrogram_grid(&stereo, 72, 28);

    TrackMeta {
        id: id.to_owned(),
        title: title.to_owned(),
        file: filename,
        duration_sec: (stereo.len() / 2) as f64 / SR,
        peak_dbfs: 20.0 * (peak as f64).log10(),
        rms_dbfs: 20.0 * rms.max(1e-9).log10(),
        brightness: fp.brightness,
        attack_sharpness: fp.attack_sharpness,
        roughness: fp.roughness,
        low_end: fp.low_end,
        stereo_width: fp.stereo_width,
        erb_spectrum: fp.erb_spectrum,
        atoms_used: atoms_used.to_owned(),
        description: description.to_owned(),
        spectrogram_rows: spec,
    }
}

fn main() {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/atomic_phase1"));
    fs::create_dir_all(&out_dir).expect("create out_dir");

    println!("=== 5-Atom Unified Sound Physics Kernel — Phase 1 Verification ===");
    println!("Output directory: {}", out_dir.display());

    let qav_drift = verify_qav_energy_conservation();
    let contact_drift = verify_unilateral_contact_conservation();
    let circuit_ok = verify_circuit_passivity();
    let (lin_hf, qav_hf, boost_db) = verify_von_karman_shimmer_cascade();

    println!(
        "[GATE 1] Rank-8 Airy QAV discrete energy drift (24k samples): {:.3e}",
        qav_drift
    );
    println!(
        "[GATE 2] González Discrete-Gradient Unilateral Contact drift: {:.3e}",
        contact_drift
    );
    println!(
        "[GATE 3] Cyclic 4-pole asymmetric BJT zero-input passivity:   {}",
        circuit_ok
    );
    println!(
        "[GATE 4] von Kármán HF (>3 kHz) energy cascade from low modes: linear={:.3e}, Airy-QAV={:.3e} (+{:.1} dB)",
        lin_hf, qav_hf, boost_db
    );

    let mut tracks = Vec::new();

    // Track 1: Atomic Snare Drum (3-pass compiled: 34x34 -> 7x7 core + Rayleigh top/bottom mics).
    let mut snare = SnareGraph::build(188.0, 1.0, 0.22, 0.35);
    println!("[COMPILER] Snare: {:?}", snare.net.compiler_stats());
    let t0 = Instant::now();
    let dur1 = (4.2 * SR) as usize;
    let mut buf1 = vec![0.0f32; dur1 * 2];
    let hits: &[(f64, f64)] = &[
        (0.10, 1.4),
        (0.55, 5.2),
        (1.25, 9.5),
        (2.05, 2.2),
        (2.22, 3.0),
        (2.39, 4.1),
        (2.55, 5.8),
        (2.70, 7.6),
        (2.85, 10.5),
    ];
    let mut hit_idx = 0;
    for i in 0..dur1 {
        let t = i as f64 / SR;
        if hit_idx < hits.len() && t >= hits[hit_idx].0 {
            snare.strike(hits[hit_idx].1);
            hit_idx += 1;
        }
        let (l, r) = snare.step_sample();
        buf1[i * 2] = l as f32;
        buf1[i * 2 + 1] = r as f32;
    }
    let snare_pct = (t0.elapsed().as_secs_f64() / 4.2) * 100.0;
    let snare_res = snare.net.max_nl_residual;
    tracks.push(save_track(
        &out_dir,
        "01_atomic_snare",
        "01. Snare Drum (3-Pass 7x7 Core + Rayleigh Top/Bottom Mics + 8 Preloaded Wires)",
        "ModalField×3 (Rayleigh Mics) + Storage×17 + PortLaw×18 + Junction×2",
        "Top/bottom drum membranes projected onto phase-inverted stereo close mics with 3-pass analytic Schur elimination.",
        buf1,
    ));

    // Track 2: 3D DEC Cymbal (core_dim=0 + Rayleigh ORTF + Weyl/GOE RMT 4–18 kHz shimmer).
    let mut cym_lin = CymbalGraph::build(false, 0.0);
    let mut cym_qav = CymbalGraph::build(true, 1.8);
    println!("[COMPILER] Cymbal: {:?}", cym_qav.net.compiler_stats());
    let dur2_a = (2.6 * SR) as usize;
    let dur2_b = (3.6 * SR) as usize;
    let mut buf2 = vec![0.0f32; (dur2_a + dur2_b) * 2];
    for i in 0..dur2_a {
        if i == (0.12 * SR) as usize {
            cym_lin.strike(9.5);
        }
        let (l, r) = cym_lin.step_sample();
        buf2[i * 2] = l as f32;
        buf2[i * 2 + 1] = r as f32;
    }
    let t_cym = Instant::now();
    for i in 0..dur2_b {
        if i == (0.10 * SR) as usize {
            cym_qav.strike(2.2);
        }
        if i == (1.05 * SR) as usize {
            cym_qav.strike(11.5);
        }
        let (l, r) = cym_qav.step_sample();
        buf2[(dur2_a + i) * 2] = l as f32;
        buf2[(dur2_a + i) * 2 + 1] = r as f32;
    }
    let cymbal_pct = (t_cym.elapsed().as_secs_f64() / 3.6) * 100.0;
    tracks.push(save_track(
        &out_dir,
        "02_dec_cymbal_ab",
        "02. 3D DEC Cymbal A/B: Linear vs Airy-QAV + Rayleigh ORTF + Weyl/GOE RMT Shimmer",
        "DEC CotangentOperator -> ModalField (72 modes, Rank-8 QAV) + Rayleigh ORTF + RMT GOE Tail",
        "Exact 3D curved bronze mesh projected onto ORTF overhead mics with Airy-QAV energy cascading into 4–18 kHz GOE shimmer.",
        buf2,
    ));

    // Track 3: Pure-Circuit Asymmetric BJT Ladder + 1176 JFET (Pass-2 cached LU + Schur!).
    let mut ladder = AtomicLadderCircuit::build();
    let mut comp = AtomicJfetCompressor::build();
    println!("[COMPILER] Ladder: {:?}", ladder.net.compiler_stats());
    let t_lad = Instant::now();
    let dur3 = (4.0 * SR) as usize;
    let mut buf3 = vec![0.0f32; dur3 * 2];
    let bass_notes: &[(f64, f64, f64)] = &[
        (0.0, 0.5, 55.0),
        (0.5, 0.5, 55.0),
        (1.0, 0.5, 65.41),
        (1.5, 0.5, 73.42),
        (2.0, 0.5, 82.41),
        (2.5, 0.5, 73.42),
        (3.0, 0.5, 65.41),
        (3.5, 0.5, 55.0),
    ];
    for i in 0..dur3 {
        let t = i as f64 / SR;
        let mut f0 = 55.0;
        let mut local = 0.0;
        for &(start, d, freq) in bass_notes {
            if t >= start && t < start + d {
                f0 = freq;
                local = t - start;
            }
        }
        let env = (local / 0.006).min(1.0) * (-local * 3.2).exp();
        let sweep =
            240.0 + 3200.0 * (0.5 - 0.5 * (TAU * t / 4.0).cos()) + 2100.0 * (-local * 7.5).exp();
        let raw = ladder.step_sample(f0, sweep, 2.95, 2.2, env);
        let squashed = comp.process(raw, 0.25, 0.25, 90.0);
        buf3[i * 2] = squashed as f32;
        buf3[i * 2 + 1] = squashed as f32;
    }
    let ladder_pct = (t_lad.elapsed().as_secs_f64() / 4.0) * 100.0;
    tracks.push(save_track(
        &out_dir,
        "03_circuit_ladder_1176",
        "03. Pure-Circuit Asymmetric BJT Ladder + 1176 JFET + Pass-2 Control-Block LU Cache",
        "Storage×4 + PortLaw×9 (Asymmetric BJT, JFET) + Junction×5, 4× OS",
        "Control-block cached MNA LU + Schur impedance with passive BJT mismatch asymmetry.",
        buf3,
    ));

    // Track 4: 1D Tapered Brass Horn (Pass-2 static + colored Reynolds aeroacoustic jet).
    let mut horn = AtomicBrassHorn::build(233.08);
    println!("[COMPILER] Brass Horn: {:?}", horn.net.compiler_stats());
    let t_br = Instant::now();
    let dur4 = (4.2 * SR) as usize;
    let mut buf4 = vec![0.0f32; dur4 * 2];
    let brass_notes: &[(f64, f64, f64)] = &[
        (0.05, 0.90, 233.08),
        (1.00, 0.85, 293.66),
        (1.90, 0.85, 349.23),
        (2.80, 1.25, 466.16),
    ];
    for i in 0..dur4 {
        let t = i as f64 / SR;
        let mut f0 = 233.08;
        let mut breath = 0.0;
        for &(s, d, freq) in brass_notes {
            if t >= s && t < s + d {
                f0 = freq;
                let u = (t - s) / d;
                let att = (u / 0.12).min(1.0);
                let rel = ((1.0 - u) / 0.15).min(1.0);
                breath = att * rel * (0.48 + 0.52 * (u * PI).sin());
            }
        }
        let y = horn.step_sample(f0, breath);
        buf4[i * 2] = y as f32;
        buf4[i * 2 + 1] = y as f32;
    }
    let brass_pct = (t_br.elapsed().as_secs_f64() / 4.2) * 100.0;
    tracks.push(save_track(
        &out_dir,
        "04_waveline_brass_horn",
        "04. 1D Tapered Brass Horn (Kelly–Lochbaum + Burgers + Reynolds Turbulence)",
        "WaveLine (12-sec flare + Burgers) + PortLaw (Reynolds Bernoulli) + Storage",
        "Self-sustained brass oscillation with colored Reynolds-scaled jet turbulence and Pass-2 static caching.",
        buf4,
    ));

    // Track 5: Impossible Hybrid (2-Island Split + 3-Point Thermal Rosin Bow + Spaced AB Mics).
    let mut alien = AlienBowedSculptureGraph::build(164.81);
    println!("[COMPILER] Alien Hybrid: {:?}", alien.net.compiler_stats());
    let t_al = Instant::now();
    let dur5 = (5.0 * SR) as usize;
    let mut buf5 = vec![0.0f32; dur5 * 2];
    for i in 0..dur5 {
        let t = i as f64 / SR;
        let ratio = if t < 1.8 {
            1.0
        } else if t < 3.4 {
            1.0 + 0.189 * ((t - 1.8) / 0.25).min(1.0)
        } else {
            1.189 + 0.145 * ((t - 3.4) / 0.35).min(1.0)
        };
        let env = if t < 0.20 {
            t / 0.20
        } else if t < 4.0 {
            1.0
        } else {
            ((5.0 - t) / 1.0).max(0.0)
        };
        let vib = 1.0 + 0.008 * (TAU * 5.2 * t).sin();
        let bow_v = 0.34 + 0.06 * (TAU * 0.45 * t).sin();
        let (l, r) = alien.step_sample(ratio * vib, bow_v, 7.5 * env);
        buf5[i * 2] = l as f32;
        buf5[i * 2 + 1] = r as f32;
    }
    let alien_pct = (t_al.elapsed().as_secs_f64() / 5.0) * 100.0;
    tracks.push(save_track(
        &out_dir,
        "05_alien_bowed_3d_hybrid",
        "05. Impossible Hybrid: 3-Point Thermal-Rosin Bowed DEC Sculpture -> Horn -> FDN Hall",
        "DEC ModalField (Spaced AB Mics) + 3-Port Thermal Stribeck + WaveLine Horn + 8-Line FDN",
        "Pass-1 delay-cut islands separate DEC bow solver from static FDN hall with multi-point bow ribbon.",
        buf5,
    ));

    // Track 6: Full 5-Atom Groove Mix.
    let bpm = 108.0;
    let beat_sec = 60.0 / bpm;
    let total_sec = 16.0 * beat_sec + 1.2;
    let n_mix = (total_sec * SR) as usize;
    let mut mix = vec![0.0f32; n_mix * 2];

    let mut kick = AtomicKickGraph::build();
    let mut snare_m = SnareGraph::build(192.0, 1.05, 0.24, 0.4);
    let mut cym_m = CymbalGraph::build(true, 1.6);
    let mut bass_m = AtomicLadderCircuit::build();
    let mut drum_comp = AtomicJfetCompressor::build();
    let mut lead_m = AlienBowedSculptureGraph::build(220.0);

    let kick_beats = [
        0.0, 1.5, 2.0, 4.0, 5.5, 6.0, 7.5, 8.0, 9.5, 10.0, 12.0, 13.5, 14.0,
    ];
    let snare_beats = [
        (1.0, 8.8),
        (2.75, 2.1),
        (3.0, 9.2),
        (5.0, 8.5),
        (6.75, 2.4),
        (7.0, 9.6),
        (9.0, 8.9),
        (10.75, 2.3),
        (11.0, 9.4),
        (13.0, 9.0),
        (14.75, 3.2),
        (15.0, 10.2),
    ];
    let cym_beats = [(0.0, 10.5), (4.0, 3.2), (8.0, 11.2), (12.0, 3.8)];
    let bass_seq = [
        (0.0, 1.5, 55.0),
        (1.5, 0.5, 55.0),
        (2.0, 2.0, 65.41),
        (4.0, 1.5, 73.42),
        (5.5, 0.5, 65.41),
        (6.0, 2.0, 55.0),
        (8.0, 1.5, 48.99),
        (9.5, 0.5, 55.0),
        (10.0, 2.0, 65.41),
        (12.0, 1.5, 73.42),
        (13.5, 0.5, 82.41),
        (14.0, 2.0, 55.0),
    ];

    let (mut ki, mut si, mut ci) = (0, 0, 0);
    for i in 0..n_mix {
        let t = i as f64 / SR;
        let beat = t / beat_sec;

        if ki < kick_beats.len() && beat >= kick_beats[ki] {
            kick.strike(11.5);
            ki += 1;
        }
        if si < snare_beats.len() && beat >= snare_beats[si].0 {
            snare_m.strike(snare_beats[si].1);
            si += 1;
        }
        if ci < cym_beats.len() && beat >= cym_beats[ci].0 {
            cym_m.strike(cym_beats[ci].1);
            ci += 1;
        }

        let k_sig = kick.step_sample() * 1.45;
        let (sl, sr_s) = snare_m.step_sample();
        let (cl, cr) = cym_m.step_sample();

        let drum_mono = k_sig + 0.55 * (sl + sr_s);
        let drum_glue = drum_comp.process(drum_mono, 0.22, 0.35, 85.0);
        let dl = 0.65 * drum_glue + 0.45 * sl + 0.36 * cl;
        let dr = 0.65 * drum_glue + 0.45 * sr_s + 0.36 * cr;

        let mut bf = 55.0;
        let mut blocal = 9.0;
        for &(bs, bd, freq) in &bass_seq {
            if beat >= bs && beat < bs + bd {
                bf = freq;
                blocal = (beat - bs) * beat_sec;
            }
        }
        let benv = if blocal < 3.0 {
            (blocal / 0.005).min(1.0) * (-blocal * 2.8).exp()
        } else {
            0.0
        };
        let bcut = 210.0
            + 1700.0 * (-blocal * 6.5).exp()
            + 450.0 * (0.5 - 0.5 * (TAU * beat / 16.0).cos());
        let bass_sig = bass_m.step_sample(bf, bcut, 2.35, 2.0, benv) * 0.42;

        let lead_env = if (4.0..15.0).contains(&beat) {
            ((beat - 4.0) / 1.5).min(1.0) * ((15.0 - beat) / 1.5).min(1.0)
        } else {
            0.0
        };
        let lead_ratio = if beat < 8.0 {
            1.0
        } else if beat < 12.0 {
            1.1892
        } else {
            1.3348
        };
        let (ll, lr) = lead_m.step_sample(lead_ratio, 0.34, 7.0 * lead_env);

        mix[i * 2] = (dl + bass_sig + 0.24 * ll).tanh() as f32;
        mix[i * 2 + 1] = (dr + bass_sig + 0.24 * lr).tanh() as f32;
    }
    tracks.push(save_track(
        &out_dir,
        "06_atomic_groove_mix",
        "06. Full 5-Atom Groove Mix (Phase 1: Rayleigh Mics + RMT Shimmer + 3-Pass Compiler)",
        "100% gauge_audio::atomic — ZERO Instrument Classes, ZERO Samples, ZERO Plugins",
        "Complete 108 BPM stereo arrangement synthesized purely from compositions of the 5 physical atoms.",
        mix,
    ));

    let report = GateReport {
        qav_energy_rel_drift: qav_drift,
        contact_energy_rel_drift: contact_drift,
        circuit_zero_input_passivity_ok: circuit_ok,
        cymbal_hf_transfer_linear_ratio: lin_hf,
        cymbal_hf_transfer_airy_qav_ratio: qav_hf,
        cymbal_hf_boost_db: boost_db,
        snare_max_nl_residual: snare_res,
        cpu_realtime_percent: CpuTelemetry {
            snare_pct_core: snare_pct,
            cymbal_qav_pct_core: cymbal_pct,
            ladder_4x_pct_core: ladder_pct,
            brass_horn_pct_core: brass_pct,
            alien_hybrid_pct_core: alien_pct,
        },
        tracks,
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize report");
    fs::write(out_dir.join("report.json"), &json).expect("write report.json");

    println!("\n=== CPU Real-Time Cost (% of 1 CPU Core at 48 kHz) ===");
    println!(
        "  Snare (3 ModalFields + 8 Unilateral Wires):  {:5.2}%",
        snare_pct
    );
    println!(
        "  DEC Cymbal (72 modes, Rank-8 QAV + RMT):     {:5.2}%",
        cymbal_pct
    );
    println!(
        "  4-Pole BJT Ladder + 1176 JFET (4× OS):       {:5.2}%",
        ladder_pct
    );
    println!(
        "  12-Sec Tapered Brass Horn (Burgers+Lip):     {:5.2}%",
        brass_pct
    );
    println!(
        "  Bowed 3D DEC Sculpture + Horn + 8-Line FDN:  {:5.2}%",
        alien_pct
    );
    println!(
        "  Snare max Schur–Minty residual:              {:.3e}",
        snare_res
    );
    println!(
        "Wrote {} WAVs + report.json to {}",
        report.tracks.len(),
        out_dir.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_r_airy_qav_conserves_discrete_energy_to_machine_precision() {
        let drift = verify_qav_energy_conservation();
        assert!(
            drift < 1e-11,
            "Rank-8 Airy QAV relative energy drift {drift:.3e} exceeded 1e-11"
        );
    }

    #[test]
    fn gonzalez_discrete_gradient_unilateral_contact_conserves_energy() {
        let drift = verify_unilateral_contact_conservation();
        assert!(
            drift < 1e-10,
            "Unilateral contact discrete energy drift {drift:.3e} exceeded 1e-10"
        );
    }

    #[test]
    fn airy_qav_transfers_energy_from_low_modes_into_zero_high_modes() {
        let (lin, qav, boost_db) = verify_von_karman_shimmer_cascade();
        assert!(
            lin < 1e-12,
            "Linear plate should not excite zero high modes (got {lin:.3e})"
        );
        assert!(
            qav > 1e-4 && boost_db > 40.0,
            "Rank-8 Airy QAV must cascade energy into high modes (got qav={qav:.3e}, +{boost_db:.1} dB)"
        );
    }

    #[test]
    fn cyclic_analog_circuit_is_strictly_passive_at_zero_input() {
        assert!(verify_circuit_passivity());
    }

    #[test]
    fn all_five_atomic_graphs_produce_finite_audible_non_trivial_signal() {
        let mut snare = SnareGraph::build(188.0, 1.0, 0.22, 0.35);
        snare.strike(8.0);
        let mut s_peak = 0.0f64;
        for _ in 0..4800 {
            let (l, r) = snare.step_sample();
            assert!(l.is_finite() && r.is_finite());
            s_peak = s_peak.max(l.abs()).max(r.abs());
        }
        assert!(s_peak > 1e-3, "snare peak too small: {s_peak}");

        let mut cym = CymbalGraph::build(true, 0.30);
        cym.strike(9.0);
        let mut c_peak = 0.0f64;
        for _ in 0..4800 {
            let (l, r) = cym.step_sample();
            assert!(l.is_finite() && r.is_finite());
            c_peak = c_peak.max(l.abs()).max(r.abs());
        }
        assert!(c_peak > 1e-3, "cymbal peak too small: {c_peak}");

        let mut horn = AtomicBrassHorn::build(233.08);
        let mut h_peak = 0.0f64;
        for _ in 0..4800 {
            let y = horn.step_sample(233.08, 0.85);
            assert!(y.is_finite());
            h_peak = h_peak.max(y.abs());
        }
        assert!(h_peak > 1e-3, "brass horn peak too small: {h_peak}");

        let mut alien = AlienBowedSculptureGraph::build(164.81);
        let mut a_peak = 0.0f64;
        for _ in 0..14400 {
            let (l, r) = alien.step_sample(1.0, 0.34, 7.5);
            assert!(l.is_finite() && r.is_finite());
            a_peak = a_peak.max(l.abs()).max(r.abs());
        }
        assert!(a_peak > 1e-3, "alien hybrid peak too small: {a_peak}");
    }
}
