//! Declarative sound-physics instrument specifications ([`SynthPatch`]), exact flick-coupled
//! musical [`TempoMap`], and continuous-gesture expressive [`Score`] data model.

use kerf_model::Time;
use serde::{Deserialize, Serialize};

use crate::{sample_of, time_of};

use super::circuit::AnalogFilterKind;
use super::continuous::{BowedStringConfig, ReedBoreConfig};
use super::dsp::{OscWaveform, ShaperKind};
use super::modal::{BodyProfile, StiffStringConfig};
use super::percussion::PercussionPiece;
use super::voice::{VoiceConfig, Vowel};

/// A tempo marker beginning at musical beat `beat` (quarter notes from clip start).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempoChange {
    pub beat: f64,
    pub bpm: f64,
}

/// Piecewise-constant musical tempo map converting between beats and Kerf [`Time`] (flicks).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempoMap {
    /// Sorted by ascending `beat`; first entry defines initial tempo (defaults to 120 BPM).
    pub changes: Vec<TempoChange>,
}

impl Default for TempoMap {
    fn default() -> Self {
        Self::constant(120.0)
    }
}

impl TempoMap {
    pub fn constant(bpm: f64) -> Self {
        Self {
            changes: vec![TempoChange {
                beat: 0.0,
                bpm: bpm.clamp(20.0, 400.0),
            }],
        }
    }

    /// Normalize and sort tempo changes, guaranteeing at least one positive tempo at beat 0.
    pub fn normalized(&self) -> Vec<TempoChange> {
        let mut pts: Vec<TempoChange> = self
            .changes
            .iter()
            .copied()
            .filter(|c| c.beat.is_finite() && c.beat >= 0.0 && c.bpm.is_finite() && c.bpm > 0.0)
            .map(|c| TempoChange {
                beat: c.beat,
                bpm: c.bpm.clamp(20.0, 400.0),
            })
            .collect();
        pts.sort_by(|a, b| a.beat.total_cmp(&b.beat));
        if pts.is_empty() || pts[0].beat > 0.0 {
            let initial_bpm = pts.first().map_or(120.0, |c| c.bpm);
            pts.insert(
                0,
                TempoChange {
                    beat: 0.0,
                    bpm: initial_bpm,
                },
            );
        }
        pts
    }

    /// Convert a musical beat position to seconds using a pre-normalized tempo point slice.
    #[inline]
    pub fn beat_to_seconds_normalized(pts: &[TempoChange], beat: f64) -> f64 {
        if !beat.is_finite() || beat <= 0.0 {
            return 0.0;
        }
        let mut secs = 0.0;
        for i in 0..pts.len() {
            let cur = pts[i];
            let next_beat = pts.get(i + 1).map_or(f64::INFINITY, |n| n.beat);
            if beat <= next_beat {
                secs += (beat - cur.beat) * (60.0 / cur.bpm);
                break;
            }
            secs += (next_beat - cur.beat) * (60.0 / cur.bpm);
        }
        secs
    }

    /// Convert a musical beat position to seconds from clip start.
    pub fn beat_to_seconds(&self, beat: f64) -> f64 {
        if !beat.is_finite() || beat <= 0.0 {
            return 0.0;
        }
        let pts = self.normalized();
        Self::beat_to_seconds_normalized(&pts, beat)
    }

    /// Convert seconds from clip start back to musical beats.
    pub fn seconds_to_beat(&self, seconds: f64) -> f64 {
        if !seconds.is_finite() || seconds <= 0.0 {
            return 0.0;
        }
        let pts = self.normalized();
        let mut rem = seconds;
        for i in 0..pts.len() {
            let cur = pts[i];
            let next_beat = pts.get(i + 1).map_or(f64::INFINITY, |n| n.beat);
            let seg_secs = if next_beat.is_finite() {
                (next_beat - cur.beat) * (60.0 / cur.bpm)
            } else {
                f64::INFINITY
            };
            if rem <= seg_secs {
                return cur.beat + rem * (cur.bpm / 60.0);
            }
            rem -= seg_secs;
        }
        pts.last().map_or(0.0, |c| c.beat)
    }

    /// Convert musical beat to exact Kerf [`Time`] (flicks).
    pub fn beat_to_time(&self, beat: f64) -> Time {
        Time::from_seconds(self.beat_to_seconds(beat)).unwrap_or(Time::ZERO)
    }

    /// Convert exact Kerf [`Time`] back to musical beats.
    pub fn time_to_beat(&self, time: Time) -> f64 {
        self.seconds_to_beat(time.seconds())
    }

    /// Convert musical beat to nearest 48 kHz sample index.
    pub fn beat_to_sample(&self, beat: f64) -> i64 {
        sample_of(self.beat_to_time(beat))
    }

    /// Convert musical beat to nearest 48 kHz sample index using pre-normalized tempo points.
    #[inline]
    pub fn beat_to_sample_normalized(pts: &[TempoChange], beat: f64) -> i64 {
        let secs = Self::beat_to_seconds_normalized(pts, beat);
        sample_of(Time::from_seconds(secs).unwrap_or(Time::ZERO))
    }

    /// Convert 48 kHz sample index to musical beat.
    pub fn sample_to_beat(&self, sample: i64) -> f64 {
        self.time_to_beat(time_of(sample))
    }
}

/// Analog aliveness & polyphonic physical coupling parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnalogAliveness {
    /// Static per-voice component tolerance std-dev (`0.0` = sterile identical voices,
    /// `0.025` = classic vintage Prophet/Jupiter voice-card dispersion).
    pub component_spread: f64,
    /// Continuous Gillespie Ornstein–Uhlenbeck pitch & filter thermal drift (`0.0..0.05`).
    pub thermal_drift: f64,
    /// Shared polyphonic power-rail sag strength (`0.0..0.5`): loud bass/chords gently compress
    /// and breathe across all voices simultaneously.
    pub rail_sag: f64,
    /// Stereo voice panning spread across voice slots in `[0.0, 1.0]`.
    pub stereo_spread: f64,
}

impl Default for AnalogAliveness {
    fn default() -> Self {
        Self {
            component_spread: 0.022,
            thermal_drift: 0.012,
            rail_sag: 0.16,
            stereo_spread: 0.65,
        }
    }
}

/// Declarative analog/FM/wavefolder voice architecture (all continuous-time alias-free).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnalogVoiceSpec {
    pub osc1_wave: OscWaveform,
    pub osc2_wave: OscWaveform,
    pub osc2_detune_cents: f64,
    pub osc2_semitones: f64,
    pub osc2_mix: f64,
    /// Sub-oscillator (-1 octave sine/tri blend) level in `[0, 1]`.
    pub sub_level: f64,
    /// Pink noise breath/grit level in `[0, 0.4]`.
    pub noise_level: f64,
    /// Pulse width base in `[0.1, 0.9]` and PWM LFO depth in `[0, 0.4]`.
    pub pulse_width: f64,
    pub pwm_rate_hz: f64,
    pub pwm_depth: f64,
    /// Thru-Zero Phase Modulation index (radians) from Osc2 -> Osc1 (`0.0` = classic subtractive,
    /// `1.5..8.0` = glassy DX/Buchla FM bells, metallic plucks, growling basses!).
    pub tzfm_index: f64,
    /// Decay time (s) of the FM modulation index envelope (`0.0` = follows filter env).
    pub tzfm_decay_sec: f64,
    /// Enable exact sub-sample hard sync from Osc1 -> Osc2.
    pub hard_sync: bool,
    /// Nonlinear 4x-oversampled ZDF filter topology.
    pub filter_kind: AnalogFilterKind,
    pub cutoff_hz: f64,
    pub resonance: f64,
    pub filter_drive: f64,
    pub filter_morph: f64,
    /// Keyboard cutoff tracking `[0, 1]` (`1.0` = 1:1 octave tracking around C4).
    pub key_track: f64,
    /// Filter envelope modulation depth in Hz (can be positive or negative!).
    pub filter_env_hz: f64,
    /// Velocity sensitivity to filter cutoff (`0..1`).
    pub vel_to_cutoff: f64,
    /// Optional feedforward 2nd-order ADAA waveshaper after filter.
    pub shaper: Option<ShaperKind>,
    pub shaper_drive: f64,
    /// Amplitude ADSR `(attack, decay, sustain, release)` in seconds.
    pub amp_adsr: [f64; 4],
    /// Filter / FM ADSR `(attack, decay, sustain, release)` in seconds.
    pub filt_adsr: [f64; 4],
    /// Output voice level trim.
    pub gain: f64,
}

/// Master bus analog coloration & acoustic space configuration.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BusFxSpec {
    /// Optional 3-phase BBD stereo chorus `(rate_hz, depth, mix)`.
    pub chorus: Option<[f64; 3]>,
    /// Optional Jiles–Atherton magnetic tape hysteresis `(drive, saturation, width, flutter)`.
    pub tape: Option<[f64; 4]>,
    /// Optional 8-channel Householder FDN concert hall `(rt60_sec, damping, pre_delay_ms, mod_depth, mix)`.
    pub hall_reverb: Option<[f64; 5]>,
    /// High-pass clean-up cutoff (Hz) on the track bus (e.g. `28.0` for bass, `120.0` for pads).
    pub bus_hp_hz: f64,
    /// Output track gain multiplier.
    pub output_gain: f64,
}

impl Default for BusFxSpec {
    fn default() -> Self {
        Self {
            chorus: None,
            tape: Some([1.15, 0.35, 0.35, 0.08]),
            hall_reverb: None,
            bus_hp_hz: 24.0,
            output_gain: 0.85,
        }
    }
}

/// Core voice engine family inside a declarative [`SynthPatch`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "engine", rename_all = "snake_case")]
pub enum VoiceEngineSpec {
    Analog(AnalogVoiceSpec),
    StiffString {
        config: StiffStringConfig,
        body: BodyProfile,
    },
    ReedBore(ReedBoreConfig),
    BowedString(BowedStringConfig),
    Voice(VoiceConfig),
    /// A kit whose notes pick the stroke with the nearest key.
    Percussion {
        pieces: Vec<PercussionPiece>,
    },
}

/// Complete declarative, JSON-serializable, zero-external-plugin sound physics instrument patch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SynthPatch {
    pub name: String,
    #[serde(default = "default_polyphony")]
    pub polyphony: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    pub engine: VoiceEngineSpec,
    #[serde(default)]
    pub aliveness: AnalogAliveness,
    #[serde(default)]
    pub bus_fx: BusFxSpec,
}

fn default_polyphony() -> usize {
    8
}

fn default_seed() -> u64 {
    1
}

/// Piecewise-linear normalized gesture curve `(t_norm in [0, 1], value)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GestureCurve {
    pub points: Vec<(f64, f64)>,
}

impl Default for GestureCurve {
    fn default() -> Self {
        Self::constant(1.0)
    }
}

impl GestureCurve {
    pub fn constant(v: f64) -> Self {
        Self {
            points: vec![(0.0, v), (1.0, v)],
        }
    }

    pub fn from_points(mut points: Vec<(f64, f64)>) -> Self {
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { points }
    }

    #[inline]
    pub fn sample(&self, t_norm: f64) -> f64 {
        if self.points.is_empty() {
            return 1.0;
        }
        let t = t_norm.clamp(0.0, 1.0);
        if t <= self.points[0].0 {
            return self.points[0].1;
        }
        for w in self.points.windows(2) {
            if t <= w[1].0 {
                let span = (w[1].0 - w[0].0).max(1e-9);
                let u = (t - w[0].0) / span;
                return w[0].1 + (w[1].1 - w[0].1) * u;
            }
        }
        self.points.last().map_or(1.0, |p| p.1)
    }
}

/// One expressive continuous-gesture musical event (superseding flat 7-bit MIDI notes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScoreNote {
    /// Start beat in quarter notes.
    pub beat: f64,
    /// Held duration in quarter notes.
    pub duration_beats: f64,
    /// Exact fundamental frequency in Hz (supports 12-TET, Just Intonation, or microtonal cents).
    pub freq_hz: f64,
    /// Strike/attack intensity in `(0, 1]`.
    #[serde(default = "default_velocity")]
    pub velocity: f64,
    /// Continuous timbre/felt-hardness/brightness expression in `[0, 1]`.
    #[serde(default = "default_brightness")]
    pub brightness: f64,
    /// Optional micro-timing offset in milliseconds (expressive humanization / groove).
    #[serde(default)]
    pub micro_ms: f64,
    /// Portamento / pitch glide time in milliseconds from previous note on monophonic/legato tracks.
    #[serde(default)]
    pub glide_ms: f64,
    /// Natural vibrato `(rate_hz, depth_cents, onset_delay_sec)`.
    #[serde(default = "default_vibrato")]
    pub vibrato: [f64; 3],
    /// Sustain pedal held during/after release (lets acoustic strings ring sympathetically).
    #[serde(default)]
    pub sustain_pedal: bool,
    /// Continuous expression trajectory over note duration (breath pressure, bow velocity, or filter lift).
    #[serde(default)]
    pub expression: GestureCurve,
    /// Vowels a voice sings through the note, each for an equal share of it; none is `a`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sing: Vec<Vowel>,
}

fn default_velocity() -> f64 {
    0.78
}

fn default_brightness() -> f64 {
    0.55
}

fn default_vibrato() -> [f64; 3] {
    [0.0, 0.0, 0.25]
}

impl ScoreNote {
    pub fn new(beat: f64, duration_beats: f64, freq_hz: f64, velocity: f64) -> Self {
        Self {
            beat,
            duration_beats,
            freq_hz,
            velocity: velocity.clamp(0.02, 1.0),
            brightness: 0.55,
            micro_ms: 0.0,
            glide_ms: 0.0,
            vibrato: [0.0, 0.0, 0.25],
            sustain_pedal: false,
            expression: GestureCurve::constant(1.0),
            sing: Vec::new(),
        }
    }

    pub fn with_brightness(mut self, b: f64) -> Self {
        self.brightness = b.clamp(0.0, 1.0);
        self
    }

    pub fn with_micro_ms(mut self, ms: f64) -> Self {
        self.micro_ms = ms;
        self
    }

    pub fn with_glide_ms(mut self, ms: f64) -> Self {
        self.glide_ms = ms.max(0.0);
        self
    }

    pub fn with_vibrato(mut self, rate_hz: f64, depth_cents: f64, delay_sec: f64) -> Self {
        self.vibrato = [rate_hz.max(0.0), depth_cents.max(0.0), delay_sec.max(0.0)];
        self
    }

    pub fn with_sustain(mut self, sustain: bool) -> Self {
        self.sustain_pedal = sustain;
        self
    }

    pub fn with_vowels(mut self, vowels: &[Vowel]) -> Self {
        self.sing = vowels.to_vec();
        self
    }

    pub fn with_expression(mut self, curve: GestureCurve) -> Self {
        self.expression = curve;
        self
    }
}

/// Convert a musical note name like `"C4"`, `"F#3"`, `"Bb2"`, `"D5"` to exact Hz (`A4 = 440 Hz`).
pub fn note_hz(name: &str) -> f64 {
    let bytes = name.as_bytes();
    if bytes.is_empty() {
        return 440.0;
    }
    let base: i32 = match bytes[0].to_ascii_uppercase() {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => 9,
    };
    let mut idx = 1usize;
    let mut accidental = 0i32;
    while idx < bytes.len() {
        match bytes[idx] {
            b'#' => {
                accidental += 1;
                idx += 1;
            }
            b'b' | b'B' => {
                accidental -= 1;
                idx += 1;
            }
            _ => break,
        }
    }
    let octave: i32 = name[idx..].parse().unwrap_or(4);
    let midi = (octave + 1) * 12 + base + accidental;
    440.0 * 2.0_f64.powf((midi - 69) as f64 / 12.0)
}

/// Expressive continuous-gesture score on Kerf's exact [`TempoMap`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Score {
    pub tempo_map: TempoMap,
    pub notes: Vec<ScoreNote>,
    /// Optional global track-level macro brightness curve over `[0, total_beats]`.
    pub macro_brightness: Option<GestureCurve>,
}

impl Score {
    pub fn new(bpm: f64) -> Self {
        Self {
            tempo_map: TempoMap::constant(bpm),
            notes: Vec::new(),
            macro_brightness: None,
        }
    }

    pub fn push(&mut self, note: ScoreNote) {
        self.notes.push(note);
    }

    /// Total spanned musical length in quarter notes.
    pub fn duration_beats(&self) -> f64 {
        self.notes
            .iter()
            .map(|n| (n.beat + n.duration_beats).max(0.0))
            .fold(0.0, f64::max)
    }

    /// Return a copy of this score with all note beats offset by `offset_beats`.
    pub fn shifted(&self, offset_beats: f64) -> Self {
        let mut out = self.clone();
        if offset_beats.abs() > 1e-12 {
            for n in &mut out.notes {
                n.beat = (n.beat + offset_beats).max(0.0);
            }
        }
        out
    }

    /// Add an expressive voiced chord with gentle harp-like micro-roll (`roll_ms`) and deterministic
    /// humanization.
    pub fn add_chord(
        &mut self,
        beat_span: (f64, f64),
        note_names: &[&str],
        velocity: f64,
        brightness: f64,
        roll_ms: f64,
        sustain_pedal: bool,
    ) {
        let (beat, duration_beats) = beat_span;
        for (i, &n) in note_names.iter().enumerate() {
            // Natural pianist voicing: top melody note slightly clearer, inner voices softer.
            let voice_bal = if i + 1 == note_names.len() {
                1.05
            } else if i == 0 {
                0.96
            } else {
                0.86
            };
            self.notes.push(
                ScoreNote::new(
                    beat,
                    duration_beats,
                    note_hz(n),
                    (velocity * voice_bal).clamp(0.05, 1.0),
                )
                .with_brightness(brightness)
                .with_micro_ms((i as f64) * roll_ms)
                .with_sustain(sustain_pedal),
            );
        }
    }
}
