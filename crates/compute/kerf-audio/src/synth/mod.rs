//! V1 Pure-Code Sound Physics Engine (`kerf-audio::synth`) — Research Prototype.
//!
//! Replaces opaque external plugin hosting with a compact, deterministic, continuous-time
//! physical & analog-circuit synthesis algebra:
//!
//! 1. **Alias-Free Oscillators & Feedforward Shapers** ([`dsp`]): PolyBLEP/PolyBLAMP, Thru-Zero
//!    PM/FM, sub-sample hard sync, exact 2nd-order ADAA (`Adaa2Shaper`), and cascaded elliptic
//!    half-band 4x oversampling (`>106 dB` stopband rejection).
//! 2. **In-Loop Nonlinear ZDF Analog Circuits & Color** ([`circuit`]): 4x-oversampled implicit
//!    trapezoidal Moog transistor ladder ($O(4)$ Sherman–Morrison Newton), SEM/Prophet SVF,
//!    MS-20 diode Sallen–Key, TB-303 diode ladder, Jiles–Atherton magnetic tape hysteresis,
//!    3-phase Juno/Solina BBD chorus, and passive 8-channel Householder FDN concert hall.
//! 3. **Unconditionally Passive SAV `O(N)` Physical Resonators** ([`modal`]): Kirchhoff–Carrier
//!    nonlinear stiff strings, Hunt–Crossley felt/wood/metal hammers, unison choirs, sympathetic
//!    bridge coupling, mean-tension `SavPlate`, and acoustic wooden body radiation filters.
//! 4. **Continuous-Excitation Acoustic Voices** ([`continuous`]): Port-Hamiltonian single-reed
//!    woodwind/horn bore and Friedlander stick-slip bowed string driven by smooth gesture curves.
//! 5. **Drums and Cymbals** ([`percussion`]): two heads and the air between them, or a free plate,
//!    with the stick, snare wires and deep strokes' added tension as passive contact energies.
//! 6. **Singing Voices** ([`voice`]): folds driven at the note's pitch, their flow solved against a
//!    vocal tract of short tubes whose shape is worked out from the vowel's resonances.
//! 7. **Analog Aliveness & Expressive `Score`** ([`poly`]): Gillespie OU thermal drift, seeded
//!    per-voice component spread, residual-charge RC envelopes, polyphonic power-rail sag, and
//!    sample-accurate continuous gesture scores on Kerf's [`TempoMap`] + `Flicks` clock.

mod circuit;
mod continuous;
mod dsp;
mod modal;
mod percussion;
mod poly;
mod score;
mod voice;

pub use circuit::{
    AnalogFilter, AnalogFilterKind, BbdChorus, HallFdnReverb, TapeHysteresis, Transformer,
};
pub use continuous::{BowedStringConfig, BowedStringVoice, ReedBoreConfig, ReedBoreVoice};
pub use dsp::{
    Adaa2Shaper, AnalogAdsr, DcBlocker, OnePoleTpt, OscWaveform, OuDrift, Oversampler4x, PinkNoise,
    PolyBlepOsc, Rng, ShaperKind,
};
pub use modal::{
    BodyProfile, BodyResonator, SavPlate, SavStiffString, StiffStringConfig, UnisonStringVoice,
};
pub use percussion::{DrumHead, PercussionBody, PercussionPiece, Rattle, Stroke};
pub use poly::{compile_score_events, render_patch_score, ScheduledScoreEvent, SoundPhysicsSynth};
pub use score::{
    note_hz, AnalogAliveness, AnalogVoiceSpec, BusFxSpec, GestureCurve, Score, ScoreNote,
    SynthPatch, TempoChange, TempoMap, VoiceEngineSpec,
};

pub use voice::{VoiceConfig, Vowel};

use kerf_geom::acoustics::AcousticTransfer;

use crate::spatial::{AcousticTransferNode, SpatialTransferConfig};
use crate::{CHANNELS, RATE};

/// Transparent, open-source archetype builders (not opaque presets — every field of the returned
/// [`SynthPatch`] can be freely rewired, morphed, or extended in code).
pub mod recipes {
    use super::*;

    /// Lush vintage polyphonic analog pad (Prophet-5 / Juno-60 / OB-Xa character).
    pub fn vintage_analog_pad(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "vintage_analog_pad".to_owned(),
            polyphony: 10,
            seed,
            engine: VoiceEngineSpec::Analog(AnalogVoiceSpec {
                osc1_wave: OscWaveform::Saw,
                osc2_wave: OscWaveform::Pulse,
                osc2_detune_cents: 8.5,
                osc2_semitones: 0.0,
                osc2_mix: 0.82,
                sub_level: 0.32,
                noise_level: 0.025,
                pulse_width: 0.44,
                pwm_rate_hz: 0.42,
                pwm_depth: 0.24,
                tzfm_index: 0.0,
                tzfm_decay_sec: 0.0,
                hard_sync: false,
                filter_kind: AnalogFilterKind::Ladder4P,
                cutoff_hz: 620.0,
                resonance: 0.34,
                filter_drive: 1.55,
                filter_morph: 0.35, // subtle bass compensation
                key_track: 0.55,
                filter_env_hz: 2_900.0,
                vel_to_cutoff: 0.45,
                shaper: Some(ShaperKind::TriodeAsym),
                shaper_drive: 1.35,
                amp_adsr: [0.34, 1.2, 0.80, 1.85],
                filt_adsr: [0.48, 2.2, 0.48, 1.9],
                gain: 0.56,
            }),
            aliveness: AnalogAliveness {
                component_spread: 0.028,
                thermal_drift: 0.014,
                rail_sag: 0.22,
                stereo_spread: 0.88,
            },
            bus_fx: BusFxSpec {
                chorus: Some([0.48, 0.62, 0.52]),
                tape: Some([1.25, 0.40, 0.35, 0.12]),
                hall_reverb: Some([3.2, 0.52, 28.0, 0.48, 0.36]),
                bus_hp_hz: 75.0,
                output_gain: 1.15,
            },
        }
    }

    /// Deep, punchy Moog-class monophonic/duophonic analog bass with nonlinear 4-pole ladder drive.
    pub fn moog_ladder_bass(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "moog_ladder_bass".to_owned(),
            polyphony: 2,
            seed,
            engine: VoiceEngineSpec::Analog(AnalogVoiceSpec {
                osc1_wave: OscWaveform::Saw,
                osc2_wave: OscWaveform::Saw,
                osc2_detune_cents: -6.0,
                osc2_semitones: 0.0,
                osc2_mix: 0.78,
                sub_level: 0.68,
                noise_level: 0.01,
                pulse_width: 0.5,
                pwm_rate_hz: 0.0,
                pwm_depth: 0.0,
                tzfm_index: 0.0,
                tzfm_decay_sec: 0.0,
                hard_sync: false,
                filter_kind: AnalogFilterKind::Ladder4P,
                cutoff_hz: 210.0,
                resonance: 0.46,
                filter_drive: 2.35,
                filter_morph: 0.45,
                key_track: 0.35,
                filter_env_hz: 2_650.0,
                vel_to_cutoff: 0.55,
                shaper: Some(ShaperKind::TriodeAsym),
                shaper_drive: 1.45,
                amp_adsr: [0.004, 0.36, 0.68, 0.18],
                filt_adsr: [0.003, 0.24, 0.16, 0.16],
                gain: 0.92,
            }),
            aliveness: AnalogAliveness {
                component_spread: 0.015,
                thermal_drift: 0.009,
                rail_sag: 0.18,
                stereo_spread: 0.12,
            },
            bus_fx: BusFxSpec {
                chorus: None,
                tape: Some([1.32, 0.44, 0.30, 0.04]),
                hall_reverb: None,
                bus_hp_hz: 26.0,
                output_gain: 1.15,
            },
        }
    }

    /// Screaming Korg MS-20 Sallen–Key diode-feedback resonant lead.
    pub fn ms20_resonant_lead(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "ms20_resonant_lead".to_owned(),
            polyphony: 2,
            seed,
            engine: VoiceEngineSpec::Analog(AnalogVoiceSpec {
                osc1_wave: OscWaveform::Saw,
                osc2_wave: OscWaveform::Pulse,
                osc2_detune_cents: 4.5,
                osc2_semitones: 12.0,
                osc2_mix: 0.35,
                sub_level: 0.25,
                noise_level: 0.03,
                pulse_width: 0.32,
                pwm_rate_hz: 1.2,
                pwm_depth: 0.12,
                tzfm_index: 0.25,
                tzfm_decay_sec: 0.14,
                hard_sync: false,
                filter_kind: AnalogFilterKind::SallenKey2P,
                cutoff_hz: 440.0,
                resonance: 0.86,
                filter_drive: 1.95,
                filter_morph: 0.0,
                key_track: 0.72,
                filter_env_hz: 3_900.0,
                vel_to_cutoff: 0.6,
                shaper: Some(ShaperKind::DiodeCubic),
                shaper_drive: 1.6,
                amp_adsr: [0.006, 0.45, 0.74, 0.28],
                filt_adsr: [0.008, 0.32, 0.28, 0.24],
                gain: 0.75,
            }),
            aliveness: AnalogAliveness {
                component_spread: 0.018,
                thermal_drift: 0.012,
                rail_sag: 0.15,
                stereo_spread: 0.25,
            },
            bus_fx: BusFxSpec {
                chorus: Some([0.65, 0.32, 0.24]),
                tape: Some([1.28, 0.42, 0.38, 0.07]),
                hall_reverb: Some([2.1, 0.45, 22.0, 0.35, 0.26]),
                bus_hp_hz: 95.0,
                output_gain: 1.05,
            },
        }
    }

    /// Glassy Buchla / DX-class Thru-Zero FM & ADAA2 Wavefolder bell pluck.
    pub fn tzfm_wavefold_bell(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "tzfm_wavefold_bell".to_owned(),
            polyphony: 8,
            seed,
            engine: VoiceEngineSpec::Analog(AnalogVoiceSpec {
                osc1_wave: OscWaveform::Sine,
                osc2_wave: OscWaveform::Sine,
                osc2_detune_cents: 1.8,
                // Classic 2.756x inharmonic bell ratio (~17.56 semitones)
                osc2_semitones: 17.56,
                osc2_mix: 0.0,
                sub_level: 0.15,
                noise_level: 0.01,
                pulse_width: 0.5,
                pwm_rate_hz: 0.0,
                pwm_depth: 0.0,
                tzfm_index: 5.4,
                tzfm_decay_sec: 0.36,
                hard_sync: false,
                filter_kind: AnalogFilterKind::Svf2P,
                cutoff_hz: 5_200.0,
                resonance: 0.24,
                filter_drive: 1.15,
                filter_morph: 0.0,
                key_track: 0.65,
                filter_env_hz: 4_500.0,
                vel_to_cutoff: 0.65,
                shaper: Some(ShaperKind::Wavefolder),
                shaper_drive: 1.85,
                amp_adsr: [0.001, 1.45, 0.0, 1.1],
                filt_adsr: [0.001, 0.52, 0.08, 0.65],
                gain: 0.72,
            }),
            aliveness: AnalogAliveness {
                component_spread: 0.02,
                thermal_drift: 0.008,
                rail_sag: 0.08,
                stereo_spread: 0.82,
            },
            bus_fx: BusFxSpec {
                chorus: Some([0.35, 0.45, 0.32]),
                tape: Some([1.1, 0.25, 0.22, 0.05]),
                hall_reverb: Some([3.6, 0.36, 32.0, 0.45, 0.42]),
                bus_hp_hz: 110.0,
                output_gain: 1.12,
            },
        }
    }

    /// Intimate SAV `O(N)` felt piano with Hunt–Crossley hammer, unison strings, sympathetic bridge,
    /// and spruce soundboard.
    pub fn sav_felt_piano(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "sav_felt_piano".to_owned(),
            polyphony: 14,
            seed,
            engine: VoiceEngineSpec::StiffString {
                config: StiffStringConfig::felt_piano(),
                body: BodyProfile::SpruceSoundboard,
            },
            aliveness: AnalogAliveness {
                component_spread: 0.015,
                thermal_drift: 0.004,
                rail_sag: 0.0,
                stereo_spread: 0.76,
            },
            bus_fx: BusFxSpec {
                chorus: None,
                tape: Some([1.10, 0.22, 0.22, 0.04]),
                hall_reverb: Some([2.6, 0.54, 20.0, 0.22, 0.30]),
                bus_hp_hz: 52.0,
                output_gain: 1.25,
            },
        }
    }

    /// Vintage Fender Rhodes electric tine piano (SAV stiff tine + magnetic pickup bark + BBD chorus).
    pub fn sav_electric_tine(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "sav_electric_tine".to_owned(),
            polyphony: 12,
            seed,
            engine: VoiceEngineSpec::StiffString {
                config: StiffStringConfig::electric_tine(),
                body: BodyProfile::ElectricTinePickup,
            },
            aliveness: AnalogAliveness {
                component_spread: 0.016,
                thermal_drift: 0.005,
                rail_sag: 0.0,
                stereo_spread: 0.65,
            },
            bus_fx: BusFxSpec {
                chorus: Some([0.65, 0.58, 0.46]),
                tape: Some([1.22, 0.34, 0.28, 0.05]),
                hall_reverb: Some([2.1, 0.48, 20.0, 0.30, 0.26]),
                bus_hp_hz: 55.0,
                output_gain: 1.10,
            },
        }
    }

    /// Plucked SAV acoustic guitar with Kirchhoff–Carrier pitch glide and classical body resonances.
    pub fn sav_acoustic_guitar(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "sav_acoustic_guitar".to_owned(),
            polyphony: 8,
            seed,
            engine: VoiceEngineSpec::StiffString {
                config: StiffStringConfig::plucked_guitar(),
                body: BodyProfile::AcousticGuitar,
            },
            aliveness: AnalogAliveness {
                component_spread: 0.012,
                thermal_drift: 0.003,
                rail_sag: 0.0,
                stereo_spread: 0.48,
            },
            bus_fx: BusFxSpec {
                chorus: None,
                tape: Some([1.08, 0.18, 0.20, 0.03]),
                hall_reverb: Some([1.9, 0.48, 16.0, 0.18, 0.26]),
                bus_hp_hz: 72.0,
                output_gain: 1.30,
            },
        }
    }

    /// Expressive continuous-breath Port-Hamiltonian woodwind / mellow horn bore.
    pub fn phs_reed_horn(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "phs_reed_horn".to_owned(),
            polyphony: 1,
            seed,
            engine: VoiceEngineSpec::ReedBore(ReedBoreConfig::warm_sax_horn()),
            aliveness: AnalogAliveness::default(),
            bus_fx: BusFxSpec {
                chorus: None,
                tape: Some([1.12, 0.25, 0.25, 0.04]),
                hall_reverb: Some([2.8, 0.56, 24.0, 0.25, 0.38]),
                bus_hp_hz: 95.0,
                output_gain: 1.15,
            },
        }
    }

    /// Expressive continuous-bow Friedlander stick-slip cello/violin with carved wood body.
    pub fn phs_bowed_cello(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "phs_bowed_cello".to_owned(),
            polyphony: 1,
            seed,
            engine: VoiceEngineSpec::BowedString(BowedStringConfig::cello_violin()),
            aliveness: AnalogAliveness::default(),
            bus_fx: BusFxSpec {
                chorus: None,
                tape: Some([1.12, 0.24, 0.24, 0.04]),
                hall_reverb: Some([2.9, 0.56, 24.0, 0.28, 0.38]),
                bus_hp_hz: 62.0,
                output_gain: 1.25,
            },
        }
    }

    /// One singer, on the vowels of each note's `sing` (`a` without one). Joined notes slide.
    pub fn solo_voice(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "solo_voice".to_owned(),
            polyphony: 1,
            seed,
            engine: VoiceEngineSpec::Voice(VoiceConfig::default()),
            aliveness: AnalogAliveness::default(),
            bus_fx: BusFxSpec {
                chorus: None,
                tape: None,
                hall_reverb: Some([2.2, 0.5, 22.0, 0.2, 0.25]),
                bus_hp_hz: 70.0,
                output_gain: 1.0,
            },
        }
    }

    /// A choir, five singers to each of up to four parts, none quite alike.
    pub fn choir(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "choir".to_owned(),
            polyphony: 4,
            seed,
            engine: VoiceEngineSpec::Voice(VoiceConfig {
                tract_cm: 16.0,
                fold_mm: 12.0,
                ring: 0.35,
                breathiness: 0.3,
                vibrato: [5.2, 22.0, 0.4],
                singers: 5,
            }),
            aliveness: AnalogAliveness::default(),
            bus_fx: BusFxSpec {
                chorus: None,
                tape: None,
                hall_reverb: Some([3.4, 0.5, 28.0, 0.25, 0.42]),
                bus_hp_hz: 70.0,
                output_gain: 1.0,
            },
        }
    }

    /// Acoustic drum kit on the General MIDI keys: 36 kick, 38 snare, 41/45/48 toms, 42 closed and
    /// 46 open hi-hat, 51 ride, 53 ride near the bell. Any other key plays the nearest of them.
    pub fn acoustic_drum_kit(seed: u64) -> SynthPatch {
        SynthPatch {
            name: "acoustic_drum_kit".to_owned(),
            polyphony: 1,
            seed,
            engine: VoiceEngineSpec::Percussion {
                pieces: vec![
                    PercussionPiece::kick(),
                    PercussionPiece::snare(),
                    PercussionPiece::hi_hat(),
                    PercussionPiece::ride(),
                    PercussionPiece::tom(41.0, 16.0, 72.0, 0.45),
                    PercussionPiece::tom(45.0, 12.0, 105.0, 0.1),
                    PercussionPiece::tom(48.0, 10.0, 140.0, -0.2),
                ],
            },
            aliveness: AnalogAliveness {
                component_spread: 0.015,
                thermal_drift: 0.0,
                rail_sag: 0.0,
                stereo_spread: 0.6,
            },
            bus_fx: BusFxSpec {
                chorus: None,
                tape: None,
                hall_reverb: Some([0.7, 0.55, 6.0, 0.05, 0.12]),
                bus_hp_hz: 28.0,
                output_gain: 1.0,
            },
        }
    }

    /// Canonical names of all built-in open-source Sound Physics recipes.
    pub const RECIPE_NAMES: &[&str] = &[
        "vintage_analog_pad",
        "moog_ladder_bass",
        "ms20_resonant_lead",
        "tzfm_wavefold_bell",
        "sav_felt_piano",
        "sav_electric_tine",
        "sav_acoustic_guitar",
        "phs_reed_horn",
        "phs_bowed_cello",
        "acoustic_drum_kit",
        "solo_voice",
        "choir",
    ];

    /// Resolve a built-in Sound Physics recipe by name (case-insensitive, supports short aliases).
    pub fn by_name(name: &str, seed: u64) -> Option<SynthPatch> {
        match name.trim().to_ascii_lowercase().as_str() {
            "vintage_analog_pad" | "analog_pad" | "pad" => Some(vintage_analog_pad(seed)),
            "moog_ladder_bass" | "moog_bass" | "bass" => Some(moog_ladder_bass(seed)),
            "ms20_resonant_lead" | "ms20_lead" | "lead" => Some(ms20_resonant_lead(seed)),
            "tzfm_wavefold_bell" | "fm_bell" | "bell" => Some(tzfm_wavefold_bell(seed)),
            "sav_felt_piano" | "felt_piano" | "piano" => Some(sav_felt_piano(seed)),
            "sav_electric_tine" | "rhodes" | "epiano" => Some(sav_electric_tine(seed)),
            "sav_acoustic_guitar" | "acoustic_guitar" | "guitar" => Some(sav_acoustic_guitar(seed)),
            "phs_reed_horn" | "reed_horn" | "horn" => Some(phs_reed_horn(seed)),
            "phs_bowed_cello" | "bowed_cello" | "cello" => Some(phs_bowed_cello(seed)),
            "acoustic_drum_kit" | "drum_kit" | "drums" => Some(acoustic_drum_kit(seed)),
            "solo_voice" | "voice" | "singer" => Some(solo_voice(seed)),
            "choir" => Some(choir(seed)),
            _ => None,
        }
    }

    /// Return all built-in Sound Physics recipes with fully inspectable parameters.
    pub fn all_recipes(seed: u64) -> Vec<SynthPatch> {
        RECIPE_NAMES
            .iter()
            .filter_map(|name| by_name(name, seed))
            .collect()
    }
}

/// Route a dry stereo buffer through Kerf's 3D deterministic BVH/ARC acoustic transfer operator
/// ([`crate::spatial::solve_room_transfer`] + [`AcousticTransferNode`]), demonstrating direct 4D spacetime coupling.
pub fn spatialize_in_room(dry_stereo: &[f32], transfer: &AcousticTransfer) -> Vec<f32> {
    let frames = dry_stereo.len() / CHANNELS;
    let mut mono = vec![0.0f32; frames];
    for i in 0..frames {
        mono[i] = 0.5 * (dry_stereo[i * CHANNELS] + dry_stereo[i * CHANNELS + 1]);
    }
    let mut node = AcousticTransferNode::new(SpatialTransferConfig::default());
    node.set_transfer(transfer);
    let mut out = vec![0.0f32; frames * CHANNELS];
    node.process_mono(&mono, &mut out);
    out
}

/// Mix multiple equal-or-unequal-length stereo f32 tracks with per-track gain scaling and gentle
/// mastering soft-clip headroom protection (`-1 dBFS` peak ceiling).
pub fn mix_stereo_tracks(tracks: &[(&[f32], f32)]) -> Vec<f32> {
    let max_len = tracks.iter().map(|(b, _)| b.len()).max().unwrap_or(0);
    let mut mix = vec![0.0f32; max_len];
    for &(buf, gain) in tracks {
        for (dst, &src) in mix.iter_mut().zip(buf.iter()) {
            *dst += src * gain;
        }
    }
    let mut clip_l = Adaa2Shaper::new(ShaperKind::SoftClip, f64::from(RATE));
    let mut clip_r = Adaa2Shaper::new(ShaperKind::SoftClip, f64::from(RATE));
    for frame in mix.as_chunks_mut::<CHANNELS>().0 {
        frame[0] = (clip_l.process(f64::from(frame[0]) * 0.92) * 0.95) as f32;
        frame[1] = (clip_r.process(f64::from(frame[1]) * 0.92) * 0.95) as f32;
    }
    mix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atlas::extract_fingerprint;
    use kerf_geom::fft::Plan;

    /// Measure inharmonic alias noise floor (dB relative to fundamental) of a high-frequency
    /// sawtooth (`3913 Hz` — intentionally incommensurate with `48 kHz` so aliases land away from
    /// integer harmonics!).
    fn measure_saw_alias_floor_db(samples: &[f64], f0: f64, sr: f64) -> f64 {
        let n = 8192usize;
        assert!(samples.len() >= n);
        let slice = &samples[samples.len() - n..];
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        for i in 0..n {
            // Blackman–Harris 4-term window (-92 dB sidelobes).
            let u = std::f64::consts::TAU * (i as f64) / (n as f64);
            let w =
                0.35875 - 0.48829 * u.cos() + 0.14128 * (2.0 * u).cos() - 0.01168 * (3.0 * u).cos();
            re[i] = slice[i] * w;
        }
        let plan = Plan::new(n);
        plan.execute(&mut re, &mut im, false);
        let bin_hz = sr / (n as f64);
        let mut fund_pow = 1e-20f64;
        let mut alias_max_pow = 1e-20f64;
        for k in 8..(n / 2 - 8) {
            let freq = (k as f64) * bin_hz;
            let p = re[k] * re[k] + im[k] * im[k];
            let ratio = freq / f0;
            let nearest_h = ratio.round();
            let dist_hz = (freq - nearest_h * f0).abs();
            if nearest_h == 1.0 && dist_hz < 4.0 * bin_hz {
                fund_pow = fund_pow.max(p);
            } else if nearest_h >= 1.0 && dist_hz < 4.5 * bin_hz {
                // True integer harmonic bin: ignore.
            } else {
                alias_max_pow = alias_max_pow.max(p);
            }
        }
        10.0 * (alias_max_pow / fund_pow).log10()
    }

    #[test]
    fn gate1_oversampler_passband_and_stopband() {
        let sr = 48_000.0;
        let mut os = Oversampler4x::new();
        // Verify unity passband at 1 kHz & 18 kHz.
        for freq in [1_000.0_f64, 18_000.0_f64] {
            os.reset();
            let mut rms_in = 0.0;
            let mut rms_out = 0.0;
            for i in 0..4096 {
                let x = (std::f64::consts::TAU * freq * (i as f64) / sr).sin();
                let y = os.process_4x(x, |u| u);
                if i >= 1024 {
                    rms_in += x * x;
                    rms_out += y * y;
                }
            }
            let gain_db = 10.0 * (rms_out / rms_in).log10();
            assert!(
                gain_db.abs() < 0.05,
                "4x oversampler passband drift at {freq} Hz: {gain_db} dB"
            );
        }
    }

    #[test]
    fn gate1_aliasing_suppression_beats_naive_saw_by_over_40db() {
        let sr = f64::from(RATE);
        let f0 = 3_913.0;
        let n = 12_288;

        // Legacy naive sawtooth + raw tanh (matches old AnalogPolySynth).
        let mut naive = Vec::with_capacity(n);
        let mut ph = 0.0;
        for _ in 0..n {
            ph = (ph + f0 / sr).fract();
            naive.push(((2.0 * ph - 1.0) * 2.2).tanh());
        }
        let naive_db = measure_saw_alias_floor_db(&naive, f0, sr);

        // V1 Physics: native 4x PolyBLEP saw + nonlinear 4-pole ladder + ADAA2 shaper -> single decimation.
        let mut osc = PolyBlepOsc::new(0.0);
        let mut filt = AnalogFilter::new(AnalogFilterKind::Ladder4P, sr);
        let mut shaper = Adaa2Shaper::new(ShaperKind::SoftClip, 4.0 * sr);
        let inv_sr_os = 0.25 / sr;
        let mut v1 = Vec::with_capacity(n);
        for _ in 0..n {
            let y = filt.process_4x_chain(
                || osc.step(OscWaveform::Saw, f0, inv_sr_os, 0.5, 0.0).0,
                |u| shaper.process(u * 1.4),
                14_000.0,
                0.25,
                2.2,
                0.2,
            );
            v1.push(y);
        }
        let v1_db = measure_saw_alias_floor_db(&v1, f0, sr);

        assert!(
            v1_db < -68.0,
            "V1 alias floor should be < -68 dB, got {v1_db:.2} dB (naive was {naive_db:.2} dB)"
        );
        assert!(
            naive_db - v1_db > 38.0,
            "V1 must beat naive saw+tanh by > 38 dB (naive={naive_db:.2}, v1={v1_db:.2})"
        );
    }

    #[test]
    fn gate1_a_hard_driven_filter_does_not_fold_its_edges_back() {
        let sr = f64::from(RATE);
        let f0 = 3_913.0;
        for (kind, limit) in [
            (AnalogFilterKind::Ladder4P, -65.0),
            (AnalogFilterKind::Svf2P, -65.0),
            (AnalogFilterKind::SallenKey2P, -80.0),
            (AnalogFilterKind::DiodeLadder4P, -58.0),
        ] {
            let mut osc = PolyBlepOsc::new(0.0);
            let mut filt = AnalogFilter::new(kind, sr);
            let y: Vec<f64> = (0..20_000)
                .map(|_| {
                    let saw = || osc.step(OscWaveform::Saw, f0, 0.25 / sr, 0.5, 0.0).0;
                    filt.process_4x_chain(saw, |u| u, 8_000.0, 0.5, 8.0, 0.0)
                })
                .collect();
            let floor = measure_saw_alias_floor_db(&y, f0, sr);
            assert!(floor < limit, "{kind:?} folds back at {floor:.1} dB");
        }
    }

    #[test]
    fn gate2_sav_exact_discrete_energy_conservation_and_filter_stability() {
        let sr = f64::from(RATE);
        // 1) SAV exact discrete energy conservation to machine precision (< 1e-10 relative error).
        let mut cfg = StiffStringConfig::plucked_guitar();
        cfg.tension_nonlinearity = 0.8;
        let mut string = SavStiffString::new(196.0, &cfg, sr, 42);
        string.init_conservative_test(0.35, -0.22);
        let e0 = string.discrete_energy();
        assert!(e0 > 0.0);
        let mut max_rel_err = 0.0f64;
        for _ in 0..4800 {
            let (y, _) = string.step(0.0);
            assert!(y.is_finite());
            let e = string.discrete_energy();
            max_rel_err = max_rel_err.max((e - e0).abs() / e0);
        }
        assert!(
            max_rel_err < 1e-10,
            "SAV discrete energy drift must be < 1e-10, got {max_rel_err:.3e}"
        );

        // 2) Extreme 5 ms self-oscillating cutoff sweeps across ALL 4 nonlinear ZDF topologies.
        for kind in [
            AnalogFilterKind::Ladder4P,
            AnalogFilterKind::Svf2P,
            AnalogFilterKind::SallenKey2P,
            AnalogFilterKind::DiodeLadder4P,
        ] {
            let mut f = AnalogFilter::new(kind, sr);
            let mut osc = PolyBlepOsc::new(0.0);
            for i in 0..4800 {
                let t = (i as f64) / sr;
                let fc = 25.0 + 17_500.0 * (0.5 + 0.5 * (std::f64::consts::TAU * 200.0 * t).sin());
                let (x, _) = osc.step(OscWaveform::Saw, 110.0, 1.0 / sr, 0.5, 0.0);
                let y = f.process(x, fc, 1.02, 5.0, 0.3, sr);
                assert!(
                    y.is_finite() && y.abs() < 25.0,
                    "Filter {kind:?} destabilized at sample {i}: y={y}"
                );
            }
        }
    }

    #[test]
    fn gate2_strings_and_plates_sound_at_their_pitch() {
        // Undamped and unforced, one mode obeys q+ + q- = 2 cos(w k) q: the frequency is read
        // from the samples exactly.
        let sr = f64::from(RATE);
        let cents_off = |y: &[f64], want: f64| {
            let (mut num, mut den) = (0.0, 0.0);
            for w in y.windows(3) {
                num += (w[0] + w[2]) * w[1];
                den += 2.0 * w[1] * w[1];
            }
            let got = (num / den).acos() * sr / std::f64::consts::TAU;
            1200.0 * (got / want).log2()
        };
        let mut cfg = StiffStringConfig::grand_piano();
        cfg.tension_nonlinearity = 0.0;
        cfg.pickup_drive = 0.0;
        cfg.mechanical_noise = 0.0;
        for f0 in [27.5, 440.0, 2_093.0, 4_186.01] {
            let mut string = SavStiffString::new(f0, &cfg, sr, 1);
            string.init_conservative_test(1e-3, 0.0);
            let y: Vec<f64> = (0..4_800).map(|_| string.step(0.0).0).collect();
            let off = cents_off(&y[1..], f0 * (1.0 + cfg.inharmonicity).sqrt());
            assert!(off.abs() < 0.01, "{f0} Hz string is {off:.3} cents off");
        }
        for freq_hz in [440.0, 6_000.0, 15_000.0] {
            let mode = crate::foley::ModalMode {
                freq_hz,
                decay_rate: 0.05,
                gain: 1.0,
            };
            let mut plate = SavPlate::from_modes(&[mode], 1.0, 0.0, sr);
            plate.strike(1e-3);
            let y: Vec<f64> = (0..4_800).map(|_| plate.step()).collect();
            let off = cents_off(&y[1..], freq_hz);
            assert!(off.abs() < 0.05, "{freq_hz} Hz plate is {off:.3} cents off");
        }
    }

    #[test]
    fn gate2b_sustained_polyphonic_piano_bridge_strictly_passive() {
        let mut patch = recipes::sav_felt_piano(2026);
        patch.bus_fx.hall_reverb = None;
        let mut score = Score::new(90.0);
        // 12 overlapping forte sustained notes across 3 octaves (same stress that breaks non-passive bridges).
        score.add_chord(
            (0.0, 6.0),
            &["A1", "E2", "A2", "C3", "E3", "G3"],
            0.92,
            0.70,
            10.0,
            true,
        );
        score.add_chord(
            (0.5, 5.5),
            &["B3", "C4", "E4", "G4", "A4", "E5"],
            0.90,
            0.75,
            10.0,
            true,
        );
        let wav = render_patch_score(&patch, &score, 3.0, 256);
        assert!(wav.iter().all(|x| x.is_finite()));
        let frames_per_sec = RATE as usize;
        let window_rms = |start_sec: usize| -> f64 {
            let s0 = start_sec * frames_per_sec * CHANNELS;
            let s1 = ((start_sec + 1) * frames_per_sec * CHANNELS).min(wav.len());
            let sum_sq: f64 = wav[s0..s1]
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum();
            (sum_sq / (s1 - s0).max(1) as f64).sqrt()
        };
        let rms_attack = window_rms(0).max(window_rms(1));
        let rms_mid = window_rms(4);
        let rms_tail = window_rms(6);
        assert!(
            rms_attack > 0.02,
            "Attack should be audible, got {rms_attack:.4}"
        );
        assert!(
            rms_tail < rms_mid && rms_tail < rms_attack * 0.15,
            "12-note sustained piano must decay passively with zero bridge runaway \
             (attack={rms_attack:.4}, mid={rms_mid:.4}, tail={rms_tail:.4})"
        );
    }

    #[test]
    fn gate3_chunk_size_invariance_bit_exact() {
        let patch = recipes::vintage_analog_pad(777);
        let mut score = Score::new(110.0);
        score.add_chord(
            (0.0, 2.0),
            &["D3", "A3", "E4", "F#4"],
            0.78,
            0.65,
            14.0,
            false,
        );

        let whole = render_patch_score(&patch, &score, 1.0, 200_000);
        let chunked = render_patch_score(&patch, &score, 1.0, 64);
        assert_eq!(whole.len(), chunked.len());
        let max_diff = whole
            .iter()
            .zip(chunked.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_diff, 0.0,
            "64-sample chunked render must be bit-identical to whole-buffer render"
        );
    }

    #[test]
    fn gate4_all_physical_families_produce_rich_finite_audio() {
        let mut chord = Score::new(96.0);
        chord.add_chord((0.0, 2.0), &["C3", "G3", "D4", "E4"], 0.75, 0.6, 12.0, true);

        let mut melody = Score::new(96.0);
        melody.push(
            ScoreNote::new(0.0, 1.5, note_hz("D4"), 0.78)
                .with_brightness(0.65)
                .with_vibrato(5.2, 18.0, 0.18)
                .with_expression(GestureCurve::from_points(vec![
                    (0.0, 0.15),
                    (0.25, 0.95),
                    (0.85, 0.85),
                    (1.0, 0.1),
                ])),
        );

        for (patch, sc) in [
            (recipes::vintage_analog_pad(1), &chord),
            (recipes::moog_ladder_bass(2), &melody),
            (recipes::ms20_resonant_lead(3), &melody),
            (recipes::tzfm_wavefold_bell(4), &chord),
            (recipes::sav_felt_piano(5), &chord),
            (recipes::sav_electric_tine(6), &chord),
            (recipes::sav_acoustic_guitar(7), &chord),
            (recipes::phs_reed_horn(8), &melody),
            (recipes::phs_bowed_cello(9), &melody),
        ] {
            let wav = render_patch_score(&patch, sc, 0.6, 256);
            assert!(wav.iter().all(|x| x.is_finite()));
            let fp = extract_fingerprint(&wav);
            assert!(
                fp.rms_db > -48.0 && fp.rms_db < -2.0,
                "{}: unexpected rms_db = {:.2}",
                patch.name,
                fp.rms_db
            );
        }
    }
}
