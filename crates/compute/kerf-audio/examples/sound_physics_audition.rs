//! V1 Sound Physics Audition Suite — renders lossless 48 kHz stereo PCM `.wav` tracks comparing
//! legacy built-ins vs. the new continuous-time physical & analog-circuit engine, plus full
//! multi-track pure-code musical demos and quantitative gate telemetry.
//!
//! Run:
//!   cargo run --release -p kerf-audio --example sound_physics_audition -- <out_dir>

#![expect(deprecated, reason = "legacy V1 Sound Physics audition example")]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use kerf_audio::atlas::extract_fingerprint;
use kerf_audio::foley::{encode_wav_stereo_48k, FoleyListener, ModalMaterial};
use kerf_audio::sfx::{synthesize_sfx, SfxEvent};
use kerf_audio::spatial::solve_room_transfer;
use kerf_audio::synth::recipes;
use kerf_audio::synth::{
    mix_stereo_tracks, note_hz, render_patch_score, spatialize_in_room, AnalogFilter,
    AnalogFilterKind, GestureCurve, OscWaveform, PolyBlepOsc, SavPlate, SavStiffString, Score,
    ScoreNote, StiffStringConfig, TempoMap, VoiceEngineSpec,
};
use kerf_geom::acoustics::{AcousticEmitter, AcousticListener, AcousticMaterial, AcousticScene};
use kerf_geom::bvh::TriangleBvh;
use kerf_geom::fft::Plan;
use kerf_model::Time;

const SR: f64 = 48_000.0;

fn render_naive_baseline(score: &Score, tail_sec: f64, piano_3sine: bool) -> Vec<f32> {
    let total_s = score.tempo_map.beat_to_seconds(score.duration_beats()) + tail_sec;
    let total_frames = (total_s * SR).round() as usize;
    let mut out = vec![0.0f32; total_frames * 2];
    let pts = score.tempo_map.normalized();
    for (idx, n) in score.notes.iter().enumerate() {
        let t0 = TempoMap::beat_to_seconds_normalized(&pts, n.beat);
        let t1 = TempoMap::beat_to_seconds_normalized(&pts, n.beat + n.duration_beats);
        let s0 = (t0 * SR).round() as usize;
        let s1 = ((t1 + tail_sec * 0.7) * SR)
            .round()
            .min(total_frames as f64) as usize;
        let pan = (((idx % 7) as f64 / 6.0) - 0.5) * 0.5;
        let gl = ((1.0 - pan) * 0.5).sqrt();
        let gr = ((1.0 + pan) * 0.5).sqrt();
        let mut ph = 0.0;
        let mut lp = 0.0;
        for s in s0..s1 {
            let dt = (s - s0) as f64 / SR;
            let env = if dt < 0.015 {
                dt / 0.015
            } else if (s as f64 / SR) < t1 {
                (-dt * if piano_3sine { 1.4 } else { 0.35 }).exp()
            } else {
                let rel = (s as f64 / SR) - t1;
                (-dt * if piano_3sine { 1.4 } else { 0.35 }).exp() * (-rel * 3.0).exp()
            };
            ph = (ph + n.freq_hz / SR).fract();
            let raw = if piano_3sine {
                let w = std::f64::consts::TAU * ph;
                w.sin() + 0.32 * (2.0 * w).sin() + 0.12 * (3.0 * w).sin()
            } else {
                let saw = 2.0 * ph - 1.0;
                lp += 0.16 * (saw - lp);
                (lp * 2.2).tanh()
            };
            let v = raw * env * n.velocity * 0.22;
            out[s * 2] += (v * gl) as f32;
            out[s * 2 + 1] += (v * gr) as f32;
        }
    }
    out
}

fn write_wav(dir: &Path, filename: &str, samples: &[f32]) -> PathBuf {
    let path = dir.join(filename);
    let wav = encode_wav_stereo_48k(samples);
    fs::write(&path, wav).expect("write wav");
    path
}

fn measure_alias_floor(samples: &[f64], f0: f64) -> f64 {
    let n = 8192usize;
    let slice = &samples[samples.len() - n..];
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    for i in 0..n {
        let u = std::f64::consts::TAU * (i as f64) / (n as f64);
        let w = 0.35875 - 0.48829 * u.cos() + 0.14128 * (2.0 * u).cos() - 0.01168 * (3.0 * u).cos();
        re[i] = slice[i] * w;
    }
    Plan::new(n).execute(&mut re, &mut im, false);
    let bin_hz = SR / (n as f64);
    let mut fund = 1e-20f64;
    let mut alias = 1e-20f64;
    for k in 8..(n / 2 - 8) {
        let freq = (k as f64) * bin_hz;
        let p = re[k] * re[k] + im[k] * im[k];
        let nh = (freq / f0).round();
        let dist = (freq - nh * f0).abs();
        if nh == 1.0 && dist < 4.0 * bin_hz {
            fund = fund.max(p);
        } else if nh >= 1.0 && dist < 4.5 * bin_hz {
            // integer harmonic
        } else {
            alias = alias.max(p);
        }
    }
    10.0 * (alias / fund).log10()
}

fn build_blade_pad_score(bpm: f64) -> Score {
    // Melancholic cinematic progression: Dm9 -> Bbmaj7(#11) -> Gm9 -> A7(sus4->b9)
    let chords: &[(f64, f64, &[&str], f64, f64)] = &[
        (0.0, 4.0, &["D3", "A3", "C4", "E4", "F4"], 0.78, 0.45),
        (4.0, 4.0, &["Bb2", "F3", "A3", "D4", "E4"], 0.84, 0.68),
        (8.0, 4.0, &["G2", "D3", "F3", "A3", "Bb3"], 0.82, 0.78),
        (12.0, 2.0, &["A2", "E3", "G3", "D4", "E4"], 0.86, 0.85),
        (14.0, 2.0, &["A2", "E3", "G3", "C#4", "Bb3"], 0.76, 0.55),
    ];
    let mut score = Score::new(bpm);
    score.macro_brightness = Some(GestureCurve::from_points(vec![
        (0.0, 0.35),
        (0.45, 0.78),
        (0.75, 0.92),
        (1.0, 0.40),
    ]));
    for &(beat, dur, notes, vel, bright) in chords {
        score.add_chord((beat, dur - 0.08), notes, vel, bright, 16.0, false);
    }
    score
}

fn build_moog_bass_score(bpm: f64) -> Score {
    let mut s = Score::new(bpm);
    // Warm rolling octave-synced bass under Dm9 -> Bbmaj7 -> Gm9 -> A7
    let pattern: &[(f64, f64, &str, f64, f64)] = &[
        (0.0, 1.5, "D2", 0.92, 0.65),
        (1.5, 0.5, "D3", 0.72, 0.78),
        (2.0, 1.5, "D2", 0.85, 0.55),
        (3.5, 0.5, "C2", 0.78, 0.70),
        (4.0, 1.5, "Bb1", 0.95, 0.72),
        (5.5, 0.5, "Bb2", 0.76, 0.82),
        (6.0, 1.5, "Bb1", 0.86, 0.60),
        (7.5, 0.5, "A1", 0.80, 0.75),
        (8.0, 1.5, "G1", 0.96, 0.75),
        (9.5, 0.5, "G2", 0.78, 0.86),
        (10.0, 1.5, "G1", 0.88, 0.68),
        (11.5, 0.5, "F1", 0.82, 0.72),
        (12.0, 2.0, "A1", 0.94, 0.82),
        (14.0, 1.5, "A1", 0.86, 0.60),
        (15.5, 0.5, "G1", 0.72, 0.55),
    ];
    for &(beat, dur, n, vel, br) in pattern {
        s.push(
            ScoreNote::new(beat, dur * 0.92, note_hz(n), vel)
                .with_brightness(br)
                .with_glide_ms(22.0),
        );
    }
    s
}

fn build_felt_piano_score(bpm: f64) -> Score {
    // Lyrical Nils Frahm / Sakamoto F#m9 -> Dmaj9 -> Bm7 -> C#7sus4 -> F#m9
    // Dynamic swell from whisper-soft (vel 0.30, soft felt) to singing peak (vel 0.88).
    let events: &[(f64, f64, &str, f64, f64, f64)] = &[
        // Bar 1: F#m9 soft intimate opening
        (0.0, 3.8, "F#2", 0.42, 0.28, 0.0),
        (0.0, 3.8, "C#3", 0.36, 0.25, 14.0),
        (0.5, 1.2, "A3", 0.45, 0.32, 6.0),
        (1.0, 1.4, "G#4", 0.52, 0.38, -4.0),
        (1.5, 1.0, "A4", 0.40, 0.30, 8.0),
        (2.0, 1.8, "E4", 0.48, 0.34, 2.0),
        (3.0, 1.0, "C#4", 0.38, 0.28, 10.0),
        // Bar 2: Dmaj9 warm bloom
        (4.0, 3.8, "D2", 0.56, 0.38, 0.0),
        (4.0, 3.8, "A2", 0.48, 0.35, 12.0),
        (4.5, 1.2, "F#3", 0.54, 0.42, 5.0),
        (5.0, 1.5, "E4", 0.68, 0.52, -3.0),
        (5.5, 1.0, "F#4", 0.60, 0.46, 7.0),
        (6.0, 1.8, "A4", 0.74, 0.58, 0.0),
        (7.0, 1.0, "C#5", 0.64, 0.50, 9.0),
        // Bar 3: Bm9 emotional forte peak -> proves Hunt-Crossley hammer nonlinear brightness!
        (8.0, 3.8, "B1", 0.82, 0.72, 0.0),
        (8.0, 3.8, "F#2", 0.72, 0.65, 10.0),
        (8.0, 3.6, "D3", 0.66, 0.62, 18.0),
        (8.5, 1.4, "A3", 0.76, 0.70, 4.0),
        (9.0, 1.6, "C#5", 0.88, 0.82, -2.0),
        (9.75, 0.8, "B4", 0.74, 0.68, 6.0),
        (10.5, 1.5, "A4", 0.70, 0.62, 4.0),
        (11.25, 0.9, "F#4", 0.58, 0.48, 8.0),
        // Bar 4: C#m7 -> F#m9 gentle whisper resolution with sympathetic sustain bloom
        (12.0, 1.9, "C#2", 0.64, 0.50, 0.0),
        (12.0, 1.9, "G#2", 0.54, 0.45, 12.0),
        (12.5, 1.4, "E4", 0.60, 0.48, 4.0),
        (13.25, 0.8, "G#4", 0.52, 0.42, 7.0),
        (14.0, 2.5, "F#2", 0.46, 0.26, 0.0),
        (14.0, 2.5, "C#3", 0.38, 0.24, 16.0),
        (14.0, 2.5, "A3", 0.42, 0.26, 30.0),
        (14.0, 2.5, "G#4", 0.48, 0.30, 46.0),
    ];

    let mut score = Score::new(bpm);
    for &(beat, dur, n, vel, felt, micro) in events {
        score.push(
            ScoreNote::new(beat, dur, note_hz(n), vel)
                .with_brightness(felt)
                .with_micro_ms(micro)
                .with_sustain(true),
        );
    }
    score
}

fn build_acid_and_bells_demo() -> Vec<f32> {
    let bpm = 118.0;
    // 1) TB-303 diode ladder squelch bassline
    let mut acid_patch = recipes::moog_ladder_bass(303);
    if let VoiceEngineSpec::Analog(ref mut a) = acid_patch.engine {
        a.filter_kind = AnalogFilterKind::DiodeLadder4P;
        a.osc2_mix = 0.0;
        a.sub_level = 0.18;
        a.cutoff_hz = 240.0;
        a.resonance = 0.88;
        a.filter_drive = 2.8;
        a.filter_env_hz = 4_800.0;
        a.filt_adsr = [0.002, 0.17, 0.06, 0.12];
        a.amp_adsr = [0.002, 0.22, 0.52, 0.10];
        a.gain = 0.72;
    }
    acid_patch.bus_fx.hall_reverb = Some([1.4, 0.5, 16.0, 0.25, 0.14]);

    let acid_steps: &[(&str, f64, f64, f64)] = &[
        ("C2", 0.95, 0.85, 0.0),
        ("C2", 0.55, 0.45, 0.0),
        ("C3", 0.90, 0.92, 48.0),
        ("G2", 0.72, 0.60, 0.0),
        ("Eb2", 0.88, 0.80, 0.0),
        ("C2", 0.58, 0.42, 0.0),
        ("Bb2", 0.92, 0.95, 55.0),
        ("G2", 0.76, 0.65, 0.0),
        ("F2", 0.94, 0.88, 0.0),
        ("F2", 0.55, 0.45, 0.0),
        ("C3", 0.85, 0.85, 42.0),
        ("Bb2", 0.72, 0.62, 0.0),
        ("G2", 0.96, 0.95, 0.0),
        ("F2", 0.68, 0.55, 35.0),
        ("Eb2", 0.88, 0.82, 0.0),
        ("G2", 0.80, 0.74, 0.0),
    ];
    let mut acid_score = Score::new(bpm);
    acid_score.macro_brightness = Some(GestureCurve::from_points(vec![
        (0.0, 0.35),
        (0.55, 0.95),
        (0.85, 0.85),
        (1.0, 0.45),
    ]));
    for bar in 0..4 {
        for (i, &(n, vel, br, glide)) in acid_steps.iter().enumerate() {
            let beat = (bar as f64) * 4.0 + (i as f64) * 0.25;
            acid_score.push(
                ScoreNote::new(beat, 0.21, note_hz(n), vel)
                    .with_brightness(br)
                    .with_glide_ms(glide),
            );
        }
    }

    // 2) Screaming MS-20 Sallen-Key diode lead over the top
    let ms20_patch = recipes::ms20_resonant_lead(2020);
    let mut lead_score = Score::new(bpm);
    let lead_notes: &[(f64, f64, &str, f64, f64, f64)] = &[
        (2.0, 1.25, "G4", 0.88, 0.72, 0.0),
        (3.25, 0.75, "Bb4", 0.92, 0.88, 55.0),
        (4.0, 1.5, "C5", 0.95, 0.92, 65.0),
        (5.5, 0.5, "Eb5", 0.85, 0.85, 35.0),
        (6.0, 1.75, "D5", 0.92, 0.78, 70.0),
        (7.75, 1.25, "C5", 0.84, 0.62, 50.0),
        (10.0, 1.5, "Eb5", 0.94, 0.90, 45.0),
        (11.5, 0.5, "F5", 0.90, 0.95, 35.0),
        (12.0, 2.0, "G5", 0.98, 0.96, 80.0),
        (14.0, 1.75, "C5", 0.88, 0.72, 95.0),
    ];
    for &(b, d, n, v, br, gl) in lead_notes {
        lead_score.push(
            ScoreNote::new(b, d, note_hz(n), v)
                .with_brightness(br)
                .with_glide_ms(gl)
                .with_vibrato(5.6, 22.0, 0.16),
        );
    }

    // 3) Glassy Buchla/DX Thru-Zero FM + ADAA2 Wavefolder Bell Arp
    let bell_patch = recipes::tzfm_wavefold_bell(777);
    let mut bell_score = Score::new(bpm);
    let arp = ["C5", "G5", "Bb5", "D6", "G5", "Eb5", "C6", "Bb5"];
    for i in 0..32 {
        let beat = (i as f64) * 0.5;
        let n = arp[i % arp.len()];
        bell_score.push(
            ScoreNote::new(
                beat,
                0.45,
                note_hz(n),
                0.58 + 0.30 * ((i % 4 == 0) as u8 as f64),
            )
            .with_brightness(0.55 + 0.38 * ((i as f64) / 32.0)),
        );
    }

    let acid_wav = render_patch_score(&acid_patch, &acid_score, 1.8, 256);
    let lead_wav = render_patch_score(&ms20_patch, &lead_score, 2.0, 256);
    let bell_wav = render_patch_score(&bell_patch, &bell_score, 2.2, 256);
    mix_stereo_tracks(&[(&acid_wav, 0.88), (&lead_wav, 0.58), (&bell_wav, 0.62)])
}

fn build_rhodes_guitar_groove() -> Vec<f32> {
    let bpm = 92.0;
    // Neo-Soul Rhodes: Em9 -> A13 -> Dmaj9 -> B7(#9)
    let rhodes = recipes::sav_electric_tine(1973);
    let mut r_score = Score::new(bpm);
    r_score.add_chord(
        (0.0, 3.6),
        &["E2", "B2", "D3", "F#3", "G3"],
        0.76,
        0.62,
        18.0,
        true,
    );
    r_score.add_chord(
        (3.5, 0.45),
        &["E3", "G3", "B3", "D4"],
        0.58,
        0.48,
        8.0,
        false,
    );
    r_score.add_chord(
        (4.0, 3.6),
        &["A2", "G3", "C#4", "F#4"],
        0.84,
        0.74,
        20.0,
        true,
    );
    r_score.add_chord(
        (8.0, 3.6),
        &["D2", "A2", "C#3", "E3", "F#3"],
        0.74,
        0.58,
        16.0,
        true,
    );
    r_score.add_chord(
        (12.0, 3.4),
        &["B2", "D#3", "A3", "D4"],
        0.88,
        0.78,
        22.0,
        true,
    );

    // Plucked SAV acoustic guitar counter-arpeggio (strong plucks show Kirchhoff-Carrier glide!)
    let guitar = recipes::sav_acoustic_guitar(1968);
    let mut g_score = Score::new(bpm);
    let g_notes: &[(f64, f64, &str, f64, f64)] = &[
        (0.5, 1.8, "E3", 0.82, 0.76),
        (1.0, 1.4, "B3", 0.68, 0.68),
        (1.5, 1.4, "F#4", 0.74, 0.74),
        (2.25, 1.2, "G4", 0.68, 0.66),
        (2.75, 1.2, "D4", 0.64, 0.62),
        (4.5, 1.8, "A2", 0.90, 0.82),
        (5.0, 1.5, "E3", 0.72, 0.70),
        (5.5, 1.4, "C#4", 0.78, 0.75),
        (6.25, 1.3, "G4", 0.76, 0.74),
        (6.75, 1.2, "F#4", 0.68, 0.66),
        (8.5, 1.8, "D3", 0.85, 0.78),
        (9.0, 1.5, "A3", 0.70, 0.68),
        (9.5, 1.4, "E4", 0.76, 0.74),
        (10.25, 1.3, "F#4", 0.78, 0.76),
        (10.75, 1.2, "A4", 0.74, 0.72),
        (12.5, 1.8, "B2", 0.92, 0.84),
        (13.0, 1.5, "F#3", 0.74, 0.72),
        (13.5, 1.4, "D#4", 0.80, 0.78),
        (14.25, 1.6, "A4", 0.84, 0.80),
    ];
    for &(b, d, n, v, br) in g_notes {
        g_score.push(
            ScoreNote::new(b, d, note_hz(n), v)
                .with_brightness(br)
                .with_sustain(true),
        );
    }

    // Silky Moog sub-bass anchor
    let mut sub_patch = recipes::moog_ladder_bass(909);
    if let VoiceEngineSpec::Analog(ref mut a) = sub_patch.engine {
        a.cutoff_hz = 135.0;
        a.filter_env_hz = 480.0;
        a.resonance = 0.22;
        a.filter_drive = 1.6;
        a.amp_adsr = [0.012, 0.5, 0.75, 0.25];
    }
    let mut b_score = Score::new(bpm);
    for &(b, d, n, v) in &[
        (0.0, 3.5, "E1", 0.86),
        (4.0, 3.5, "A1", 0.88),
        (8.0, 3.5, "D2", 0.84),
        (12.0, 3.5, "B1", 0.88),
    ] {
        b_score.push(ScoreNote::new(b, d, note_hz(n), v).with_brightness(0.45));
    }

    let r_wav = render_patch_score(&rhodes, &r_score, 2.0, 256);
    let g_wav = render_patch_score(&guitar, &g_score, 2.0, 256);
    let b_wav = render_patch_score(&sub_patch, &b_score, 1.5, 256);
    mix_stereo_tracks(&[(&r_wav, 0.76), (&g_wav, 0.84), (&b_wav, 0.54)])
}

fn build_continuous_gesture_chamber() -> Vec<f32> {
    let bpm = 74.0;
    let swell = GestureCurve::from_points(vec![
        (0.0, 0.08),
        (0.20, 0.74),
        (0.56, 0.94),
        (0.84, 0.72),
        (1.0, 0.04),
    ]);

    // Expressive bowed cello line (continuous bow velocity + force + delayed vibrato)
    let cello = recipes::phs_bowed_cello(1715);
    let mut c_score = Score::new(bpm);
    for &(b, d, n, v, br) in &[
        (0.0, 3.0, "D3", 0.78, 0.58),
        (3.0, 1.0, "E3", 0.70, 0.54),
        (4.0, 3.0, "F3", 0.86, 0.68),
        (7.0, 1.0, "G3", 0.80, 0.64),
        (8.0, 4.0, "A3", 0.90, 0.74),
        (12.0, 3.5, "D3", 0.74, 0.50),
    ] {
        c_score.push(
            ScoreNote::new(b, d, note_hz(n), v)
                .with_brightness(br)
                .with_vibrato(5.0, 18.0, 0.30)
                .with_expression(swell.clone()),
        );
    }

    // Warm mellow conical horn answering melody in upper register (soft breath bloom)
    let horn = recipes::phs_reed_horn(1955);
    let mut h_score = Score::new(bpm);
    for &(b, d, n, v, br) in &[
        (2.0, 2.0, "A4", 0.58, 0.38),
        (4.0, 2.5, "C5", 0.68, 0.48),
        (6.5, 1.5, "Bb4", 0.62, 0.44),
        (8.0, 2.5, "A4", 0.72, 0.54),
        (10.5, 1.5, "G4", 0.60, 0.42),
        (12.0, 3.5, "F4", 0.54, 0.34),
    ] {
        h_score.push(
            ScoreNote::new(b, d, note_hz(n), v)
                .with_brightness(br)
                .with_vibrato(4.6, 13.0, 0.28)
                .with_expression(swell.clone()),
        );
    }

    // Luminous SAV felt piano bed
    let piano = recipes::sav_felt_piano(888);
    let mut p_score = Score::new(bpm);
    p_score.add_chord(
        (0.0, 3.8),
        &["D2", "A2", "F3", "C4", "E4"],
        0.48,
        0.38,
        22.0,
        true,
    );
    p_score.add_chord(
        (4.0, 3.8),
        &["Bb1", "F2", "D3", "A3", "C4"],
        0.52,
        0.44,
        22.0,
        true,
    );
    p_score.add_chord(
        (8.0, 3.8),
        &["A1", "E2", "C3", "G3", "B3"],
        0.54,
        0.46,
        22.0,
        true,
    );
    p_score.add_chord(
        (12.0, 3.5),
        &["D2", "A2", "F3", "A3", "E4"],
        0.44,
        0.34,
        26.0,
        true,
    );

    let c_wav = render_patch_score(&cello, &c_score, 2.2, 256);
    let h_wav = render_patch_score(&horn, &h_score, 2.2, 256);
    let p_wav = render_patch_score(&piano, &p_score, 2.2, 256);
    mix_stereo_tracks(&[(&p_wav, 0.90), (&c_wav, 0.85), (&h_wav, 0.40)])
}

fn build_full_cinematic_arc_cue() -> Vec<f32> {
    let bpm = 88.0;
    // Complete 16-beat (~11 s + 3.5 s tail) cinema cue uniting ALL Kerf pure-code engines:
    // 1) Vintage Analog Pad + 2) Moog Ladder Bass + 3) SAV Felt Piano placed in a real 3D BVH/ARC
    // concert hall + 4) Bowed Cello swell + 5) SAV nonlinear metallic plate chime + 6) Procedural SFX!
    let pad_score = build_blade_pad_score(bpm);
    let pad_wav = render_patch_score(&recipes::vintage_analog_pad(101), &pad_score, 3.2, 256);
    let bass_wav = render_patch_score(
        &recipes::moog_ladder_bass(202),
        &build_moog_bass_score(bpm),
        2.5,
        256,
    );

    // Dry SAV felt piano placed inside a real 3D physical concert room via Kerf BVH/ARC Acoustics!
    let mut dry_piano = recipes::sav_felt_piano(303);
    dry_piano.bus_fx.hall_reverb = None; // let the 3D room ARC provide the space!
    let mut p_score = Score::new(bpm);
    for &(b, d, n, v, felt) in &[
        (0.5, 2.0, "A4", 0.68, 0.56),
        (2.0, 2.0, "F4", 0.64, 0.50),
        (3.5, 1.5, "E4", 0.68, 0.56),
        (4.5, 2.5, "D5", 0.78, 0.68),
        (7.0, 1.5, "A4", 0.70, 0.60),
        (8.5, 2.5, "Bb4", 0.84, 0.74),
        (11.0, 1.5, "A4", 0.74, 0.64),
        (12.5, 2.0, "G4", 0.76, 0.66),
        (14.0, 2.5, "E4", 0.66, 0.48),
    ] {
        p_score.push(
            ScoreNote::new(b, d, note_hz(n), v)
                .with_brightness(felt)
                .with_sustain(true),
        );
    }
    let dry_piano_wav = render_patch_score(&dry_piano, &p_score, 3.4, 256);
    let [hx, hy, hz] = [8.0, 4.25, 11.0];
    let positions = vec![
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
    ];
    let faces: [([u32; 3], [u32; 3], [f64; 3]); 6] = [
        ([0, 1, 2], [0, 2, 3], [0.0, 0.0, 1.0]),
        ([4, 6, 5], [4, 7, 6], [0.0, 0.0, -1.0]),
        ([0, 3, 7], [0, 7, 4], [1.0, 0.0, 0.0]),
        ([1, 5, 6], [1, 6, 2], [-1.0, 0.0, 0.0]),
        ([0, 4, 5], [0, 5, 1], [0.0, 1.0, 0.0]),
        ([3, 2, 6], [3, 6, 7], [0.0, -1.0, 0.0]),
    ];
    let mut triangles = Vec::with_capacity(12);
    let mut normals = Vec::with_capacity(12);
    let wood = AcousticMaterial::from_name("wood");
    let mut mats = Vec::with_capacity(12);
    for (t0, t1, n) in faces {
        triangles.push(t0);
        triangles.push(t1);
        normals.push(n);
        normals.push(n);
        mats.push(wood);
        mats.push(wood);
    }
    let bvh = TriangleBvh::build(&positions, &triangles);
    let mut room = AcousticScene::new(&bvh, &normals);
    room.tri_materials = Some(&mats);
    let mut emitter = AcousticEmitter::new("concert_piano", [-1.6, 0.3, 3.6], [0.0; 3]);
    emitter.gain = 3.2;
    emitter.directivity = 0.25;
    emitter.forward = [0.3, 0.0, -1.0];
    let transfer = solve_room_transfer(&room, &emitter, &AcousticListener::default());
    let piano_arc_wav = spatialize_in_room(&dry_piano_wav, &transfer);

    // Expressive bowed cello entering on the bar 3 impact drop!
    let swell =
        GestureCurve::from_points(vec![(0.0, 0.10), (0.22, 0.85), (0.65, 0.96), (1.0, 0.08)]);
    let mut cello_score = Score::new(bpm);
    for &(b, d, n, v) in &[
        (8.0, 3.8, "G3", 0.88),
        (12.0, 2.0, "A3", 0.90),
        (14.0, 2.0, "F3", 0.78),
    ] {
        cello_score.push(
            ScoreNote::new(b, d, note_hz(n), v)
                .with_brightness(0.68)
                .with_vibrato(5.2, 20.0, 0.28)
                .with_expression(swell.clone()),
        );
    }
    let cello_wav = render_patch_score(&recipes::phs_bowed_cello(1715), &cello_score, 3.0, 256);

    // SAV nonlinear metal plate/bell shimmer hits on downbeats 1 & 9
    let total_frames = pad_wav.len() / 2;
    let mut plate_wav = vec![0.0f32; total_frames * 2];
    let mut plate = SavPlate::from_modes(ModalMaterial::Metal.modes(), 1.335, 0.55, SR);
    let hit1 = (0.0 * SR) as usize;
    let hit2 = ((8.0 * 60.0 / bpm) * SR) as usize;
    for i in 0..total_frames {
        if i == hit1 {
            plate.strike(1.2);
        } else if i == hit2 {
            plate.strike(1.55);
        }
        let y = plate.step() as f32;
        plate_wav[i * 2] = y * 0.65;
        plate_wav[i * 2 + 1] = y * 0.82;
    }

    // Procedural Kerf SFX riser into bar 3 downbeat + cinematic sub impact!
    let beat_sec = 60.0 / bpm;
    let sfx_wav = synthesize_sfx(
        &[
            SfxEvent::Riser {
                time: Time::from_seconds(4.0 * beat_sec).unwrap(),
                duration_sec: 4.0 * beat_sec,
                start_hz: 110.0,
                end_hz: 2_600.0,
                curve: 2.6,
                noise_mix: 0.55,
                stereo_spread: 0.75,
                gain: 0.26,
            },
            SfxEvent::Impact {
                time: Time::from_seconds(8.0 * beat_sec).unwrap(),
                sub_hz: 110.0,
                sub_end_hz: 36.0,
                decay_sec: 1.4,
                punch: 0.75,
                brightness: 0.35,
                gain: 0.42,
            },
        ],
        (total_frames as f64) / SR,
        FoleyListener::default(),
    );

    mix_stereo_tracks(&[
        (&pad_wav, 0.72),
        (&bass_wav, 0.58),
        (&piano_arc_wav, 1.35),
        (&cello_wav, 0.62),
        (&plate_wav, 0.28),
        (&sfx_wav, 0.78),
    ])
}

/// Transparent loudness-matching mastering trim so A/B tracks play at identical perceived RMS
/// (`target_rms_db`) with clean `-1.2 dBFS` peak headroom protection.
fn master_trim(wav: &mut [f32], target_rms_db: f64, peak_ceil_db: f64) {
    if wav.is_empty() {
        return;
    }
    let sum_sq: f64 = wav.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let rms = (sum_sq / (wav.len() as f64)).sqrt().max(1e-7);
    let rms_db = 20.0 * rms.log10();
    let gain_rms = 10.0_f64.powf((target_rms_db - rms_db).clamp(-12.0, 20.0) / 20.0);
    let peak = wav
        .iter()
        .map(|x| f64::from(x.abs()))
        .fold(1e-7_f64, f64::max);
    let peak_ceil = 10.0_f64.powf(peak_ceil_db / 20.0);
    let gain = gain_rms.min(peak_ceil / peak);
    for s in wav.iter_mut() {
        *s = (f64::from(*s) * gain) as f32;
    }
}

fn report_track(name: &str, wav: &[f32], elapsed_sec: f64) {
    let dur_sec = (wav.len() / 2) as f64 / SR;
    let rtf = elapsed_sec / dur_sec.max(1e-6);
    let fp = extract_fingerprint(wav);
    let peak = wav.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let peak_db = 20.0 * f64::from(peak.max(1e-7)).log10();
    println!(
        "  {name:<38} dur={dur_sec:5.2}s  RTF={rtf:5.3}  RMS={:6.2} dBFS  Peak={peak_db:6.2} dBFS  Bright={:.2}  Width={:.2}",
        fp.rms_db, fp.brightness, fp.stereo_width
    );
}

fn main() {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/sound_physics_audition"));
    fs::create_dir_all(&out_dir).expect("create output dir");
    println!("=== Industrial Kerf V1 Sound Physics Audition Suite ===");
    println!("Output dir: {}\n", out_dir.display());

    // Quantitative Gate 1: Aliasing A/B at 3913 Hz sawtooth + 2.2x nonlinear drive
    let f0 = 3_913.0;
    let n = 12_288;
    let mut naive = Vec::with_capacity(n);
    let mut ph = 0.0;
    for _ in 0..n {
        ph = (ph + f0 / SR).fract();
        naive.push(((2.0 * ph - 1.0) * 2.2).tanh());
    }
    let naive_alias = measure_alias_floor(&naive, f0);
    let mut osc = PolyBlepOsc::new(0.0);
    let mut filt = AnalogFilter::new(AnalogFilterKind::Ladder4P, SR);
    let inv_sr_os = 0.25 / SR;
    let mut v1_sig = Vec::with_capacity(n);
    for _ in 0..n {
        let y = filt.process_4x_chain(
            || osc.step(OscWaveform::Saw, f0, inv_sr_os, 0.5, 0.0).0,
            |u| u,
            14_000.0,
            0.25,
            2.2,
            0.2,
        );
        v1_sig.push(y);
    }
    let v1_alias = measure_alias_floor(&v1_sig, f0);

    // Quantitative Gate 2: SAV Exact Discrete Energy Conservation
    let mut cfg = StiffStringConfig::plucked_guitar();
    cfg.tension_nonlinearity = 0.8;
    let mut str_test = SavStiffString::new(196.0, &cfg, SR, 42);
    str_test.init_conservative_test(0.35, -0.22);
    let e0 = str_test.discrete_energy();
    let mut max_e_err = 0.0f64;
    for _ in 0..4800 {
        let _ = str_test.step(0.0);
        max_e_err = max_e_err.max((str_test.discrete_energy() - e0).abs() / e0);
    }
    println!(
        "Quantitative Gates:\n  Aliasing floor @ 3913 Hz: Legacy Naive = {naive_alias:.2} dB  ->  V1 Physics = {v1_alias:.2} dB  (Delta = {:+.2} dB)\n  SAV Discrete Energy Conservation Drift (4800 steps): {max_e_err:.3e}\n",
        v1_alias - naive_alias
    );

    // Track 01A vs 01B: Naive saw+tanh vs V1 Vintage Analog Pad + Moog Bass (matched -15 dBFS)
    let pad_score = build_blade_pad_score(88.0);
    let t0 = Instant::now();
    let mut leg_pad = render_naive_baseline(&pad_score, 2.2, false);
    master_trim(&mut leg_pad, -15.0, -1.2);
    report_track(
        "01a_legacy_analog_poly.wav",
        &leg_pad,
        t0.elapsed().as_secs_f64(),
    );
    write_wav(&out_dir, "01a_legacy_analog_poly.wav", &leg_pad);

    let t0 = Instant::now();
    let v1_pad = render_patch_score(&recipes::vintage_analog_pad(42), &pad_score, 2.8, 256);
    let v1_bass = render_patch_score(
        &recipes::moog_ladder_bass(99),
        &build_moog_bass_score(88.0),
        2.0,
        256,
    );
    let mut v1_blade = mix_stereo_tracks(&[(&v1_pad, 0.90), (&v1_bass, 0.62)]);
    master_trim(&mut v1_blade, -15.0, -1.2);
    report_track(
        "01b_v1_vintage_analog_blade.wav",
        &v1_blade,
        t0.elapsed().as_secs_f64(),
    );
    write_wav(&out_dir, "01b_v1_vintage_analog_blade.wav", &v1_blade);

    // Track 02A vs 02B: Naive 3-sine vs V1 SAV Nonlinear Felt Piano (matched -17.5 dBFS)
    let piano_score = build_felt_piano_score(84.0);
    let t0 = Instant::now();
    let mut leg_p_wav = render_naive_baseline(&piano_score, 2.5, true);
    master_trim(&mut leg_p_wav, -17.5, -1.2);
    report_track(
        "02a_legacy_felt_piano.wav",
        &leg_p_wav,
        t0.elapsed().as_secs_f64(),
    );
    write_wav(&out_dir, "02a_legacy_felt_piano.wav", &leg_p_wav);

    let t0 = Instant::now();
    let mut v1_piano = render_patch_score(&recipes::sav_felt_piano(77), &piano_score, 2.8, 256);
    master_trim(&mut v1_piano, -17.5, -1.2);
    report_track(
        "02b_v1_sav_felt_piano.wav",
        &v1_piano,
        t0.elapsed().as_secs_f64(),
    );
    write_wav(&out_dir, "02b_v1_sav_felt_piano.wav", &v1_piano);

    // Track 03: MS-20 Sallen-Key + TB-303 Diode Ladder + Buchla/DX TZFM Wavefolder Bells
    let t0 = Instant::now();
    let mut t3 = build_acid_and_bells_demo();
    master_trim(&mut t3, -14.5, -1.2);
    report_track(
        "03_v1_ms20_acid_tzfm_bells.wav",
        &t3,
        t0.elapsed().as_secs_f64(),
    );
    write_wav(&out_dir, "03_v1_ms20_acid_tzfm_bells.wav", &t3);

    // Track 04: Neo-Soul Rhodes Electric Tine + Plucked SAV Acoustic Guitar + Moog Sub
    let t0 = Instant::now();
    let mut t4 = build_rhodes_guitar_groove();
    master_trim(&mut t4, -15.5, -1.2);
    report_track(
        "04_v1_rhodes_sav_guitar_groove.wav",
        &t4,
        t0.elapsed().as_secs_f64(),
    );
    write_wav(&out_dir, "04_v1_rhodes_sav_guitar_groove.wav", &t4);

    // Track 05: Continuous-Gesture Port-Hamiltonian Bowed Cello + Conical Reed Horn + Piano
    let t0 = Instant::now();
    let mut t5 = build_continuous_gesture_chamber();
    master_trim(&mut t5, -16.0, -1.2);
    report_track(
        "05_v1_continuous_gesture_chamber.wav",
        &t5,
        t0.elapsed().as_secs_f64(),
    );
    write_wav(&out_dir, "05_v1_continuous_gesture_chamber.wav", &t5);

    // Track 06: Full Multi-Track Pure-Code Cinema Cue inside 3D BVH/ARC Hall + SFX
    let t0 = Instant::now();
    let mut t6 = build_full_cinematic_arc_cue();
    master_trim(&mut t6, -14.5, -1.2);
    report_track(
        "06_v1_full_cinematic_arc_cue.wav",
        &t6,
        t0.elapsed().as_secs_f64(),
    );
    write_wav(&out_dir, "06_v1_full_cinematic_arc_cue.wav", &t6);
}
