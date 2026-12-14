//! Procedural physics-texture & musical-transition SFX synthesizer at [`crate::RATE`]
//! (48 kHz stereo).
//!
//! Companion to [`crate::foley`]: raw code-based sound synthesis in Kerf is deliberately focused
//! on procedural SFX and exact timeline transitions — sounds that are tedious to hunt for in
//! sample libraries and dramatically better synthesized to exact cut, impact, or chorus-drop
//! timestamps (fire crackling, wind gusts, risers, downlifters, cinematic impacts, whooshes).
//!
//! Zero external plugin or sample-library dependencies: always available across video editing,
//! 4D physics simulations, and music production without exposing any DAW plugin catalog.

use crate::foley::FoleyListener;
use crate::{sample_of, CHANNELS, RATE};
use kerf_model::Time;
use serde::{Deserialize, Serialize};
use std::f64::consts::{PI, TAU};

/// Parametric procedural SFX event synchronized to Kerf timeline [`Time`] (flicks).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SfxEvent {
    /// Physical fire crackling & flame roar (Poisson impulse crackle + resonant turbulent roar +
    /// convective low rumble).
    Fire {
        #[serde(with = "time_secs_serde")]
        time: Time,
        duration_sec: f64,
        /// Overall flame intensity in `(0, 1]`.
        #[serde(default = "default_intensity")]
        intensity: f64,
        /// Mean crackle pops per second (typical campfire: 15–45).
        #[serde(default = "default_crackle_rate")]
        crackle_rate: f64,
        #[serde(default)]
        position: [f64; 3],
        #[serde(default = "default_gain")]
        gain: f64,
    },
    /// Aerodynamic wind gust with dual-formant swept bandpass turbulence.
    Wind {
        #[serde(with = "time_secs_serde")]
        time: Time,
        duration_sec: f64,
        /// Wind speed factor in `(0, 1]`.
        #[serde(default = "default_intensity")]
        speed: f64,
        /// Slow gust modulation depth in `[0, 1]`.
        #[serde(default = "default_gustiness")]
        gustiness: f64,
        #[serde(default)]
        position: [f64; 3],
        #[serde(default = "default_gain")]
        gain: f64,
    },
    /// Musical / cinematic buildup peaking *precisely* at `time + duration_sec` (e.g. right
    /// before a chorus drop or editorial cut).
    Riser {
        #[serde(with = "time_secs_serde")]
        time: Time,
        duration_sec: f64,
        #[serde(default = "default_riser_start_hz")]
        start_hz: f64,
        #[serde(default = "default_riser_end_hz")]
        end_hz: f64,
        /// Acceleration exponent (`> 1.0` builds tension rapidly into the final beat).
        #[serde(default = "default_curve")]
        curve: f64,
        /// Blend between tonal harmonic sweep (`0.0`) and filtered noise rush (`1.0`).
        #[serde(default = "default_noise_mix")]
        noise_mix: f64,
        /// Stereo widening amount in `[0, 1]`.
        #[serde(default = "default_stereo_spread")]
        stereo_spread: f64,
        #[serde(default = "default_gain")]
        gain: f64,
    },
    /// Post-drop release sweep falling from `start_hz` to `end_hz` over `duration_sec`.
    Downlifter {
        #[serde(with = "time_secs_serde")]
        time: Time,
        duration_sec: f64,
        #[serde(default = "default_riser_end_hz")]
        start_hz: f64,
        #[serde(default = "default_down_end_hz")]
        end_hz: f64,
        #[serde(default = "default_curve")]
        curve: f64,
        #[serde(default = "default_noise_mix")]
        noise_mix: f64,
        #[serde(default = "default_gain")]
        gain: f64,
    },
    /// Cinematic impact / sub-drop hit at exact timestamp `time` (pitch-enveloped sub sine +
    /// transient crack + soft harmonic saturation).
    Impact {
        #[serde(with = "time_secs_serde")]
        time: Time,
        #[serde(default = "default_sub_start_hz")]
        sub_hz: f64,
        #[serde(default = "default_sub_end_hz")]
        sub_end_hz: f64,
        #[serde(default = "default_impact_decay")]
        decay_sec: f64,
        /// Saturation / punch drive in `[0, 1]`.
        #[serde(default = "default_intensity")]
        punch: f64,
        /// High-frequency transient crack level in `[0, 1]`.
        #[serde(default = "default_noise_mix")]
        brightness: f64,
        #[serde(default = "default_gain")]
        gain: f64,
    },
    /// Editorial cut / motion whoosh panning smoothly from `pan_from` to `pan_to` (`[-1, 1]`)
    /// with a Doppler-like resonant bandpass arch peaking at the midpoint.
    Whoosh {
        #[serde(with = "time_secs_serde")]
        time: Time,
        duration_sec: f64,
        #[serde(default = "default_pan_from")]
        pan_from: f64,
        #[serde(default = "default_pan_to")]
        pan_to: f64,
        #[serde(default = "default_whoosh_peak_hz")]
        peak_hz: f64,
        /// Filter bandwidth ratio in `(0.1, 2.0]`.
        #[serde(default = "default_whoosh_width")]
        width: f64,
        #[serde(default = "default_gain")]
        gain: f64,
    },
}

fn default_intensity() -> f64 {
    0.7
}
fn default_crackle_rate() -> f64 {
    28.0
}
fn default_gustiness() -> f64 {
    0.5
}
fn default_gain() -> f64 {
    0.85
}
fn default_riser_start_hz() -> f64 {
    90.0
}
fn default_riser_end_hz() -> f64 {
    2400.0
}
fn default_down_end_hz() -> f64 {
    65.0
}
fn default_curve() -> f64 {
    2.4
}
fn default_noise_mix() -> f64 {
    0.45
}
fn default_stereo_spread() -> f64 {
    0.6
}
fn default_sub_start_hz() -> f64 {
    120.0
}
fn default_sub_end_hz() -> f64 {
    36.0
}
fn default_impact_decay() -> f64 {
    1.2
}
fn default_pan_from() -> f64 {
    -0.85
}
fn default_pan_to() -> f64 {
    0.85
}
fn default_whoosh_peak_hz() -> f64 {
    1400.0
}
fn default_whoosh_width() -> f64 {
    0.55
}

mod time_secs_serde {
    use kerf_model::Time;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(time: &Time, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(time.seconds())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Time, D::Error> {
        let secs = f64::deserialize(d)?;
        Time::from_seconds(secs)
            .ok_or_else(|| serde::de::Error::custom("SFX time_sec out of range or non-finite"))
    }
}

/// Deterministic splitmix/LCG PRNG for repeatable stochastic physical textures.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// Uniform in `(-1, 1)`.
    #[inline]
    fn bipolar(&mut self) -> f64 {
        let u = (self.next_u64() >> 33) as f64 / (u32::MAX as f64);
        u * 2.0 - 1.0
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Minimal state-variable filter (Chamberlin SVF) for clean time-varying sweeps without clicks.
#[derive(Default)]
struct Svf {
    low: f64,
    band: f64,
}

impl Svf {
    #[inline]
    fn step(&mut self, input: f64, freq_hz: f64, q: f64, sr: f64) -> (f64, f64, f64) {
        let fc = freq_hz.clamp(20.0, 0.38 * sr);
        let f = (2.0 * (PI * fc / sr).sin()).min(1.2);
        let damp = (1.0 / q.max(0.5)).clamp(0.05, 2.0);
        let high = input - self.low - damp * self.band;
        self.band += f * high;
        self.low += f * self.band;
        (self.low, self.band, high)
    }
}

/// Synthesize a deterministic 48 kHz interleaved stereo PCM buffer (`len == frames * 2`) from
/// procedural [`SfxEvent`]s synchronized bit-accurately to every event's [`Time`].
pub fn synthesize_sfx(events: &[SfxEvent], duration_sec: f64, listener: FoleyListener) -> Vec<f32> {
    let sr = f64::from(RATE);
    let inv_sr = 1.0 / sr;
    let total_frames = ((duration_sec.max(0.0) * sr).ceil() as usize).max(1);
    let mut out = vec![0.0f32; total_frames * CHANNELS];

    for (ev_idx, ev) in events.iter().enumerate() {
        let mut rng = Rng::new(
            (ev_idx as u64)
                .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                .wrapping_add(0x27d4_eb2f_1656_67c5),
        );
        match *ev {
            SfxEvent::Fire {
                time,
                duration_sec: dur,
                intensity,
                crackle_rate,
                position,
                gain,
            } => {
                if !dur.is_finite() || dur <= 0.0 || gain <= 0.0 {
                    continue;
                }
                let start = sample_of(time).max(0) as usize;
                if start >= total_frames {
                    continue;
                }
                let n = ((dur * sr).ceil() as usize).min(total_frames - start);
                let (pan_l, pan_r, atten) = spatial_gains(position, listener);
                let amp = gain.clamp(0.0, 2.0) * intensity.clamp(0.05, 1.5) * atten;
                let crackle_prob = (crackle_rate.clamp(0.0, 400.0) * inv_sr).min(0.05);

                let mut rumble_lp = 0.0;
                let mut roar_svf = Svf::default();
                let mut crackle_env = 0.0;
                let mut crackle_pan = 0.5;
                let mut crackle_freq = 3200.0;
                let mut crackle_phase = 0.0;
                let mut mod_lp = 0.0;
                let fade = ((0.03 * sr) as usize).min(n / 4).max(1);

                for s in 0..n {
                    let env = edge_envelope(s, n, fade);
                    let w = rng.bipolar();
                    // Slow convective modulation (4–10 Hz flicker).
                    mod_lp = 0.9985 * mod_lp + 0.0015 * rng.bipolar();
                    let flicker = (0.75 + 0.65 * mod_lp.abs()).clamp(0.35, 1.4);

                    // Low flame rumble (< 130 Hz).
                    rumble_lp = 0.985 * rumble_lp + 0.015 * w;
                    // Mid-band turbulent flame roar (250–700 Hz).
                    let (_, roar, _) =
                        roar_svf.step(rng.bipolar(), 280.0 + 380.0 * mod_lp.abs(), 1.4, sr);

                    // Poisson crackle pop micro-transients.
                    if rng.unit() < crackle_prob {
                        crackle_env = (0.5 + 0.5 * rng.unit()).max(crackle_env);
                        crackle_pan = rng.unit();
                        crackle_freq = 2200.0 + 5200.0 * rng.unit();
                        crackle_phase = 0.0;
                    }
                    let pop = if crackle_env > 1e-4 {
                        crackle_phase += TAU * crackle_freq * inv_sr;
                        let sig = crackle_env * (0.65 * crackle_phase.sin() + 0.35 * rng.bipolar());
                        crackle_env *= (-inv_sr / 0.0022).exp();
                        sig
                    } else {
                        0.0
                    };

                    let base = (0.55 * rumble_lp * 3.2 + 0.35 * roar * 1.4) * flicker;
                    let l = amp * env * (base * pan_l + pop * 0.55 * (1.0 - crackle_pan * 0.6));
                    let r = amp * env * (base * pan_r + pop * 0.55 * (0.4 + crackle_pan * 0.6));
                    let idx = (start + s) * CHANNELS;
                    out[idx] += l as f32;
                    out[idx + 1] += r as f32;
                }
            }
            SfxEvent::Wind {
                time,
                duration_sec: dur,
                speed,
                gustiness,
                position,
                gain,
            } => {
                if !dur.is_finite() || dur <= 0.0 || gain <= 0.0 {
                    continue;
                }
                let start = sample_of(time).max(0) as usize;
                if start >= total_frames {
                    continue;
                }
                let n = ((dur * sr).ceil() as usize).min(total_frames - start);
                let (pan_l, pan_r, atten) = spatial_gains(position, listener);
                let amp = gain.clamp(0.0, 2.0) * speed.clamp(0.05, 1.5) * atten;
                let gust_depth = gustiness.clamp(0.0, 1.0);
                let mut svf_l = Svf::default();
                let mut svf_r = Svf::default();
                let mut gust_lp = 0.0;
                let fade = ((0.06 * sr) as usize).min(n / 4).max(1);

                for s in 0..n {
                    let t = s as f64 * inv_sr;
                    let env = edge_envelope(s, n, fade);
                    gust_lp = 0.9994 * gust_lp + 0.0006 * rng.bipolar();
                    let gust = 1.0
                        + gust_depth
                            * (0.45 * (TAU * 0.27 * t).sin() + 0.8 * gust_lp.clamp(-0.6, 0.6));
                    let f_base = 180.0 + 750.0 * speed.clamp(0.0, 1.5) * gust.clamp(0.3, 2.0);
                    let (_, bl, _) = svf_l.step(rng.bipolar(), f_base, 2.8, sr);
                    let (_, br, _) = svf_r.step(rng.bipolar(), f_base * 1.18, 2.5, sr);
                    let level = amp * env * gust.clamp(0.25, 1.8) * 0.45;
                    let idx = (start + s) * CHANNELS;
                    out[idx] += (level * bl * pan_l) as f32;
                    out[idx + 1] += (level * br * pan_r) as f32;
                }
            }
            SfxEvent::Riser {
                time,
                duration_sec: dur,
                start_hz,
                end_hz,
                curve,
                noise_mix,
                stereo_spread,
                gain,
            } => {
                if !dur.is_finite() || dur <= 0.0 || gain <= 0.0 {
                    continue;
                }
                let start = sample_of(time).max(0) as usize;
                if start >= total_frames {
                    continue;
                }
                let n = ((dur * sr).ceil() as usize).min(total_frames - start);
                let f0 = start_hz.clamp(25.0, 12_000.0);
                let f1 = end_hz.clamp(25.0, 16_000.0);
                let exp = curve.clamp(0.4, 6.0);
                let nmix = noise_mix.clamp(0.0, 1.0);
                let spread = stereo_spread.clamp(0.0, 1.0);
                let amp = gain.clamp(0.0, 2.0);

                let mut phase_l = 0.0;
                let mut phase_r = 0.0;
                let mut svf_l = Svf::default();
                let mut svf_r = Svf::default();
                // Short 5ms tail fade right at the exact peak boundary to avoid DC pop.
                let tail_fade = ((0.005 * sr) as usize).min(n / 8).max(1);

                for s in 0..n {
                    let u = s as f64 / (n.max(1) as f64);
                    let shaped = u.powf(exp);
                    let freq = f0 * (f1 / f0).powf(shaped);
                    let detune = 1.0 + 0.012 * spread * (0.3 + 0.7 * shaped);
                    phase_l = (phase_l + TAU * freq * inv_sr) % TAU;
                    phase_r = (phase_r + TAU * (freq * detune) * inv_sr) % TAU;

                    // Rich harmonic saw-like stack (1st + 2nd + 3rd harmonic) without aliasing.
                    let tone_l = harmonic_stack(phase_l, freq, sr);
                    let tone_r = harmonic_stack(phase_r, freq * detune, sr);

                    let filter_hz = (250.0 + 8500.0 * shaped).min(0.36 * sr);
                    let (_, nl, _) = svf_l.step(rng.bipolar(), filter_hz, 2.2 + 3.0 * shaped, sr);
                    let (_, nr, _) =
                        svf_r.step(rng.bipolar(), filter_hz * 1.06, 2.2 + 3.0 * shaped, sr);

                    // Rising amplitude envelope peaking at u -> 1, with 5ms anti-click taper.
                    let env = (0.04 + 0.96 * u.powf(1.5))
                        * if s + tail_fade >= n {
                            (n - s) as f64 / (tail_fade as f64)
                        } else {
                            1.0
                        };
                    let l = amp * env * ((1.0 - nmix) * tone_l * 0.55 + nmix * nl * 0.75);
                    let r = amp * env * ((1.0 - nmix) * tone_r * 0.55 + nmix * nr * 0.75);
                    let idx = (start + s) * CHANNELS;
                    out[idx] += l as f32;
                    out[idx + 1] += r as f32;
                }
            }
            SfxEvent::Downlifter {
                time,
                duration_sec: dur,
                start_hz,
                end_hz,
                curve,
                noise_mix,
                gain,
            } => {
                if !dur.is_finite() || dur <= 0.0 || gain <= 0.0 {
                    continue;
                }
                let start = sample_of(time).max(0) as usize;
                if start >= total_frames {
                    continue;
                }
                let n = ((dur * sr).ceil() as usize).min(total_frames - start);
                let f0 = start_hz.clamp(25.0, 16_000.0);
                let f1 = end_hz.clamp(20.0, 12_000.0);
                let exp = curve.clamp(0.4, 6.0);
                let nmix = noise_mix.clamp(0.0, 1.0);
                let amp = gain.clamp(0.0, 2.0);
                let mut phase = 0.0;
                let mut svf_l = Svf::default();
                let mut svf_r = Svf::default();
                let attack = ((0.008 * sr) as usize).min(n / 8).max(1);

                for s in 0..n {
                    let u = s as f64 / (n.max(1) as f64);
                    let shaped = (1.0 - u).powf(exp);
                    let freq = f1 * (f0 / f1).powf(shaped);
                    phase = (phase + TAU * freq * inv_sr) % TAU;
                    let tone = harmonic_stack(phase, freq, sr);
                    let filter_hz = (180.0 + 7500.0 * shaped).min(0.36 * sr);
                    let (_, nl, _) = svf_l.step(rng.bipolar(), filter_hz, 2.0, sr);
                    let (_, nr, _) = svf_r.step(rng.bipolar(), filter_hz * 1.05, 2.0, sr);
                    let env = (1.0 - u).powf(1.6)
                        * if s < attack {
                            s as f64 / (attack as f64)
                        } else {
                            1.0
                        };
                    let l = amp * env * ((1.0 - nmix) * tone * 0.55 + nmix * nl * 0.7);
                    let r = amp * env * ((1.0 - nmix) * tone * 0.55 + nmix * nr * 0.7);
                    let idx = (start + s) * CHANNELS;
                    out[idx] += l as f32;
                    out[idx + 1] += r as f32;
                }
            }
            SfxEvent::Impact {
                time,
                sub_hz,
                sub_end_hz,
                decay_sec,
                punch,
                brightness,
                gain,
            } => {
                if !decay_sec.is_finite() || decay_sec <= 0.0 || gain <= 0.0 {
                    continue;
                }
                let start = sample_of(time).max(0) as usize;
                if start >= total_frames {
                    continue;
                }
                let n = ((decay_sec * sr).ceil() as usize).min(total_frames - start);
                let f0 = sub_hz.clamp(30.0, 500.0);
                let f1 = sub_end_hz.clamp(20.0, f0);
                let drive = 1.0 + 3.5 * punch.clamp(0.0, 1.0);
                let bright = brightness.clamp(0.0, 1.0);
                let amp = gain.clamp(0.0, 2.0);
                let mut phase = 0.0;
                let mut svf_l = Svf::default();
                let mut svf_r = Svf::default();

                for s in 0..n {
                    let t = s as f64 * inv_sr;
                    let pitch_env = (-t / (0.14 * decay_sec).max(0.025)).exp();
                    let freq = f1 + (f0 - f1) * pitch_env;
                    phase += TAU * freq * inv_sr;
                    let sub_env = (-t / (0.35 * decay_sec).max(0.05)).exp();
                    let sub = (phase.sin() * drive).tanh() * sub_env * 0.8;

                    let noise_env = (-t / (0.12 * decay_sec).max(0.015)).exp();
                    let crack_hz = 400.0 + 4200.0 * (-t / 0.035).exp();
                    let (_, nl, _) = svf_l.step(rng.bipolar(), crack_hz, 1.1, sr);
                    let (_, nr, _) = svf_r.step(rng.bipolar(), crack_hz * 1.08, 1.1, sr);

                    let l = amp * (sub + bright * nl * noise_env * 0.85);
                    let r = amp * (sub + bright * nr * noise_env * 0.85);
                    let idx = (start + s) * CHANNELS;
                    out[idx] += l as f32;
                    out[idx + 1] += r as f32;
                }
            }
            SfxEvent::Whoosh {
                time,
                duration_sec: dur,
                pan_from,
                pan_to,
                peak_hz,
                width,
                gain,
            } => {
                if !dur.is_finite() || dur <= 0.0 || gain <= 0.0 {
                    continue;
                }
                let start = sample_of(time).max(0) as usize;
                if start >= total_frames {
                    continue;
                }
                let n = ((dur * sr).ceil() as usize).min(total_frames - start);
                let p0 = pan_from.clamp(-1.0, 1.0);
                let p1 = pan_to.clamp(-1.0, 1.0);
                let f_peak = peak_hz.clamp(120.0, 12_000.0);
                let q = (1.0 / width.clamp(0.1, 2.0)).clamp(0.6, 8.0);
                let amp = gain.clamp(0.0, 2.0);
                let mut svf_l = Svf::default();
                let mut svf_r = Svf::default();

                for s in 0..n {
                    let u = s as f64 / (n.max(1) as f64);
                    // Smooth Hann-like arch peaking at midpoint.
                    let arch = (PI * u).sin().powf(1.5);
                    let fc = (0.18 * f_peak + 0.82 * f_peak * arch).clamp(60.0, 0.36 * sr);
                    let (_, bl, _) = svf_l.step(rng.bipolar(), fc, q, sr);
                    let (_, br, _) = svf_r.step(rng.bipolar(), fc * 1.04, q, sr);
                    let pan = p0 + (p1 - p0) * u;
                    let angle = 0.25 * PI * (pan + 1.0);
                    let idx = (start + s) * CHANNELS;
                    out[idx] += (amp * arch * bl * angle.cos() * 0.9) as f32;
                    out[idx + 1] += (amp * arch * br * angle.sin() * 0.9) as f32;
                }
            }
        }
    }

    for s in &mut out {
        *s = s.tanh();
    }
    out
}

/// Decode a standard 16-bit PCM WAV file (mono or stereo) into interleaved stereo `f32` samples.
///
/// Used by Sound Atlas and Audio Contact Sheets to read local WAV samples and backing mixes
/// without requiring external codec binaries.
pub fn decode_wav_pcm16_stereo(bytes: &[u8]) -> Result<(u32, Vec<f32>), String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".to_owned());
    }
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits_per_sample = 0u16;
    let mut audio_format = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + size > bytes.len() {
            return Err("truncated WAV chunk".to_owned());
        }
        if id == b"fmt " && size >= 16 {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[pos + 4],
                bytes[pos + 5],
                bytes[pos + 6],
                bytes[pos + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..pos + size]);
        }
        pos += size + (size & 1);
    }

    if audio_format != 1 || bits_per_sample != 16 || sample_rate == 0 {
        return Err(format!(
            "unsupported WAV format (fmt={audio_format}, bits={bits_per_sample}, sr={sample_rate}); expected 16-bit PCM"
        ));
    }
    if channels != 1 && channels != 2 {
        return Err(format!(
            "unsupported channel count {channels}; expected 1 or 2"
        ));
    }
    let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_owned())?;
    let inv = 1.0f32 / 32768.0;
    let mut out = Vec::with_capacity((data.len() / 2) * if channels == 1 { 2 } else { 1 });
    if channels == 1 {
        for chunk in data.as_chunks::<2>().0 {
            let v = f32::from(i16::from_le_bytes([chunk[0], chunk[1]])) * inv;
            out.push(v);
            out.push(v);
        }
    } else {
        for chunk in data.as_chunks::<2>().0 {
            out.push(f32::from(i16::from_le_bytes([chunk[0], chunk[1]])) * inv);
        }
    }
    Ok((sample_rate, out))
}

#[inline]
fn harmonic_stack(phase: f64, freq: f64, sr: f64) -> f64 {
    let mut sum = phase.sin();
    if freq * 2.0 < 0.42 * sr {
        sum += 0.45 * (2.0 * phase).sin();
    }
    if freq * 3.0 < 0.42 * sr {
        sum += 0.25 * (3.0 * phase).sin();
    }
    if freq * 4.0 < 0.42 * sr {
        sum += 0.14 * (4.0 * phase).sin();
    }
    sum * 0.58
}

#[inline]
fn edge_envelope(s: usize, n: usize, fade: usize) -> f64 {
    if s < fade {
        s as f64 / (fade as f64)
    } else if s + fade >= n {
        (n - s) as f64 / (fade as f64)
    } else {
        1.0
    }
}

fn spatial_gains(pos: [f64; 3], listener: FoleyListener) -> (f64, f64, f64) {
    let dx = pos[0] - listener.position[0];
    let dy = pos[1] - listener.position[1];
    let dz = pos[2] - listener.position[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    let atten = 1.0 / (1.0 + 0.35 * dist);
    let pan = if dist > 1e-6 {
        let dot_r =
            (dx * listener.right[0] + dy * listener.right[1] + dz * listener.right[2]) / dist;
        dot_r.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let angle = 0.25 * PI * (pan + 1.0);
    (angle.cos(), angle.sin(), atten)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foley::encode_wav_stereo_48k;
    use kerf_model::time::FLICKS_PER_SECOND;

    #[test]
    fn riser_builds_monotonically_into_exact_drop_and_impact_hits_on_sample() {
        let drop_t = Time::from_flicks(FLICKS_PER_SECOND); // t = 1.0 s -> sample 48_000
        let events = [
            SfxEvent::Riser {
                time: Time::ZERO,
                duration_sec: 1.0,
                start_hz: 100.0,
                end_hz: 2000.0,
                curve: 2.2,
                noise_mix: 0.4,
                stereo_spread: 0.7,
                gain: 0.9,
            },
            SfxEvent::Impact {
                time: drop_t,
                sub_hz: 110.0,
                sub_end_hz: 38.0,
                decay_sec: 0.6,
                punch: 0.8,
                brightness: 0.5,
                gain: 1.0,
            },
        ];
        let pcm = synthesize_sfx(&events, 1.8, FoleyListener::default());
        assert_eq!(pcm.len(), (1.8 * 48_000.0) as usize * 2);

        let rms = |lo: usize, hi: usize| -> f64 {
            let slice = &pcm[lo * 2..hi * 2];
            let sum: f64 = slice.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            (sum / slice.len().max(1) as f64).sqrt()
        };
        let early = rms(4_000, 12_000);
        let late = rms(36_000, 46_000);
        let impact = rms(48_000, 52_000);
        assert!(
            late > early * 3.0,
            "riser must crescendo sharply toward drop: early={early}, late={late}"
        );
        assert!(impact > 0.25, "impact hit must carry strong energy at drop");

        // WAV encode/decode round-trip check.
        let wav = encode_wav_stereo_48k(&pcm);
        let (sr, decoded) = decode_wav_pcm16_stereo(&wav).expect("valid wav");
        assert_eq!(sr, RATE);
        assert_eq!(decoded.len(), pcm.len());
    }

    #[test]
    fn fire_and_whoosh_are_deterministic_and_panned() {
        let events = [
            SfxEvent::Fire {
                time: Time::ZERO,
                duration_sec: 0.5,
                intensity: 0.8,
                crackle_rate: 40.0,
                position: [0.0, 1.0, 1.0],
                gain: 0.8,
            },
            SfxEvent::Whoosh {
                time: Time::from_flicks(FLICKS_PER_SECOND / 2),
                duration_sec: 0.4,
                pan_from: -1.0,
                pan_to: 1.0,
                peak_hz: 1500.0,
                width: 0.5,
                gain: 0.9,
            },
        ];
        let a = synthesize_sfx(&events, 1.0, FoleyListener::default());
        let b = synthesize_sfx(&events, 1.0, FoleyListener::default());
        assert_eq!(a, b, "procedural SFX synthesis must be bit-deterministic");

        // Whoosh begins at 0.5 s (sample 24_000) panned left, ends panned right.
        let mut start_l = 0.0f64;
        let mut start_r = 0.0f64;
        for f in a[24_500 * 2..28_500 * 2].as_chunks::<2>().0 {
            start_l += f64::from(f[0] * f[0]);
            start_r += f64::from(f[1] * f[1]);
        }
        let mut end_l = 0.0f64;
        let mut end_r = 0.0f64;
        for f in a[38_500 * 2..42_500 * 2].as_chunks::<2>().0 {
            end_l += f64::from(f[0] * f[0]);
            end_r += f64::from(f[1] * f[1]);
        }
        assert!(start_l > start_r * 2.0, "whoosh must start on the left");
        assert!(end_r > end_l * 2.0, "whoosh must finish on the right");
    }
}
