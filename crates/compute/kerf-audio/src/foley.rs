//! Physics-synchronized Modal Impact & Stick-Slip Friction Foley synthesizer at [`crate::RATE`]
//! (48 kHz stereo).
//!
//! Converts physical fracture events (`BreakEvent`s mapped by callers in `kerf-world`) and
//! rigid-body/articulation collision impulses into sample-accurate stereo PCM foley tracks using
//! damped modal resonator banks:
//! $$y(t) = \sum_{k} A_k \, e^{-d_k t} \sin(2\pi f_k t + \phi_k)$$
//! plus band-shaped stick-slip friction bursts, with equal-power stereo panning and inverse-distance
//! attenuation. Zero external audio-codec or FFI dependencies; includes a pure-Rust 16-bit PCM
//! `.wav` writer for multimodal datasets and film foley stems.

use kerf_model::Time;
use serde::{Deserialize, Serialize};

use crate::{sample_of, CHANNELS, RATE};

/// One resonant vibrational mode `(frequency_hz, decay_rate_per_sec, relative_gain)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModalMode {
    pub freq_hz: f64,
    pub decay_rate: f64,
    pub gain: f64,
}

/// Physical material modal profile for impact and friction synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModalMaterial {
    Concrete,
    Metal,
    Wood,
    Glass,
    Ceramic,
}

impl ModalMaterial {
    /// Representative modal bank `(freq_hz, decay_rate, gain)` per material class.
    pub const fn modes(self) -> &'static [ModalMode] {
        match self {
            Self::Concrete => &[
                ModalMode {
                    freq_hz: 135.0,
                    decay_rate: 42.0,
                    gain: 1.0,
                },
                ModalMode {
                    freq_hz: 290.0,
                    decay_rate: 65.0,
                    gain: 0.65,
                },
                ModalMode {
                    freq_hz: 620.0,
                    decay_rate: 110.0,
                    gain: 0.40,
                },
                ModalMode {
                    freq_hz: 1450.0,
                    decay_rate: 180.0,
                    gain: 0.22,
                },
            ],
            Self::Metal => &[
                ModalMode {
                    freq_hz: 440.0,
                    decay_rate: 4.5,
                    gain: 1.0,
                },
                ModalMode {
                    freq_hz: 1185.0,
                    decay_rate: 6.5,
                    gain: 0.72,
                },
                ModalMode {
                    freq_hz: 2310.0,
                    decay_rate: 10.0,
                    gain: 0.50,
                },
                ModalMode {
                    freq_hz: 4120.0,
                    decay_rate: 16.0,
                    gain: 0.30,
                },
            ],
            Self::Wood => &[
                ModalMode {
                    freq_hz: 180.0,
                    decay_rate: 28.0,
                    gain: 1.0,
                },
                ModalMode {
                    freq_hz: 410.0,
                    decay_rate: 44.0,
                    gain: 0.55,
                },
                ModalMode {
                    freq_hz: 860.0,
                    decay_rate: 75.0,
                    gain: 0.32,
                },
                ModalMode {
                    freq_hz: 1720.0,
                    decay_rate: 130.0,
                    gain: 0.15,
                },
            ],
            Self::Glass => &[
                ModalMode {
                    freq_hz: 980.0,
                    decay_rate: 7.0,
                    gain: 1.0,
                },
                ModalMode {
                    freq_hz: 2140.0,
                    decay_rate: 11.0,
                    gain: 0.75,
                },
                ModalMode {
                    freq_hz: 3890.0,
                    decay_rate: 18.0,
                    gain: 0.55,
                },
                ModalMode {
                    freq_hz: 6100.0,
                    decay_rate: 28.0,
                    gain: 0.35,
                },
            ],
            Self::Ceramic => &[
                ModalMode {
                    freq_hz: 680.0,
                    decay_rate: 12.0,
                    gain: 1.0,
                },
                ModalMode {
                    freq_hz: 1520.0,
                    decay_rate: 20.0,
                    gain: 0.68,
                },
                ModalMode {
                    freq_hz: 2980.0,
                    decay_rate: 32.0,
                    gain: 0.42,
                },
                ModalMode {
                    freq_hz: 4950.0,
                    decay_rate: 52.0,
                    gain: 0.25,
                },
            ],
        }
    }
}

/// Physics-timestamped acoustic event synthesized by [`synthesize_foley`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FoleyEvent {
    /// Instantaneous impact or fracture crack excited by impulse magnitude `impulse` (N·s).
    Impact {
        #[serde(with = "time_secs_serde")]
        time: Time,
        impulse: f64,
        #[serde(default)]
        position: [f64; 3],
        material: ModalMaterial,
        /// Optional pitch multiplier (e.g. smaller fracture shards ring higher).
        #[serde(default = "default_pitch_scale")]
        pitch_scale: f64,
    },
    /// Continuous scraping / sliding friction burst over `duration_sec`.
    Friction {
        #[serde(with = "time_secs_serde")]
        time: Time,
        duration_sec: f64,
        normal_force: f64,
        slip_speed: f64,
        #[serde(default)]
        position: [f64; 3],
        material: ModalMaterial,
    },
}

fn default_pitch_scale() -> f64 {
    1.0
}

mod time_secs_serde {
    use kerf_model::Time;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(t: &Time, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(t.seconds())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Time, D::Error> {
        let secs = f64::deserialize(d)?;
        Time::from_seconds(secs.max(0.0))
            .ok_or_else(|| serde::de::Error::custom("invalid foley timestamp"))
    }
}

/// Listener pose & reference gain configuration for stereo foley synthesis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoleyListener {
    pub position: [f64; 3],
    /// Unit vector pointing to the listener's right ear (used for equal-power stereo panning).
    pub right: [f64; 3],
    /// Impulse (N·s) that maps to unity amplitude before distance attenuation.
    pub reference_impulse: f64,
}

impl Default for FoleyListener {
    fn default() -> Self {
        Self {
            position: [0.0, 1.0, 2.5],
            right: [1.0, 0.0, 0.0],
            reference_impulse: 25.0,
        }
    }
}

use rayon::prelude::*;

/// Geometry-driven or custom modal bank event (e.g. extracted from a 3D mesh's DEC
/// `CotangentOperator` generalized eigenmodes $K \phi = \omega^2 M \phi$).
#[derive(Clone, Debug, PartialEq)]
pub struct CustomModalImpact {
    pub time: Time,
    pub impulse: f64,
    pub position: [f64; 3],
    pub modes: Vec<ModalMode>,
    pub pitch_scale: f64,
}

/// Precomputed 2-pole damped complex resonator ($z_{n+1} = z_n \cdot r e^{i\omega}$).
#[derive(Clone, Copy)]
struct ModalPhasor {
    re: f64,
    im: f64,
    step_re: f64,
    step_im: f64,
}

impl ModalPhasor {
    #[inline]
    fn new(freq_hz: f64, decay_rate: f64, gain: f64, phase: f64, inv_sr: f64) -> Self {
        let r = (-decay_rate * inv_sr).exp();
        let omega = std::f64::consts::TAU * freq_hz * inv_sr;
        let (s_w, c_w) = omega.sin_cos();
        let (s_p, c_p) = phase.sin_cos();
        Self {
            re: gain * c_p,
            im: gain * s_p,
            step_re: r * c_w,
            step_im: r * s_w,
        }
    }

    #[inline(always)]
    fn next_sin(&mut self) -> f64 {
        let out = self.im;
        let next_re = self.re * self.step_re - self.im * self.step_im;
        let next_im = self.re * self.step_im + self.im * self.step_re;
        self.re = next_re;
        self.im = next_im;
        out
    }
}

struct ModalImpactSpec<'a> {
    ev_idx: usize,
    start_sample: usize,
    impulse: f64,
    position: [f64; 3],
    modes: &'a [ModalMode],
    pitch_scale: f64,
}

fn render_modal_impact_slice(
    spec: ModalImpactSpec<'_>,
    total_frames: usize,
    listener: FoleyListener,
) -> Option<(usize, Vec<f32>)> {
    let ModalImpactSpec {
        ev_idx,
        start_sample,
        impulse,
        position,
        modes,
        pitch_scale,
    } = spec;
    if !impulse.is_finite() || impulse <= 0.0 || start_sample >= total_frames || modes.is_empty() {
        return None;
    }
    let inv_sr = 1.0 / f64::from(RATE);
    let nyquist_guard = 0.45 * f64::from(RATE);
    let ref_imp = listener.reference_impulse.max(1e-6);
    let (pan_l, pan_r, atten) = spatial_gains(position, listener);
    // Soft-saturated loudness mapping so huge fracture impulses stay musical.
    let amp = (impulse / (impulse + ref_imp)).clamp(0.0, 1.0) * atten * 0.45;
    let pitch = pitch_scale.clamp(0.25, 4.0);

    let mut phasors = Vec::with_capacity(modes.len());
    let mut min_decay = f64::INFINITY;
    for (mi, m) in modes.iter().enumerate() {
        let f = m.freq_hz * pitch;
        if f.is_finite() && f > 1.0 && f < nyquist_guard && m.gain.is_finite() && m.gain != 0.0 {
            let decay = m.decay_rate.max(0.5);
            min_decay = min_decay.min(decay);
            let phase = mi as f64 * 0.618;
            phasors.push(ModalPhasor::new(f, decay, m.gain, phase, inv_sr));
        }
    }
    if phasors.is_empty() {
        return None;
    }

    // Synthesize until lowest-decay mode drops below -60 dB (max 1.5 s).
    let tail_sec = (6.9 / min_decay.max(1.0)).min(1.5);
    let n_samples = ((tail_sec * f64::from(RATE)).ceil() as usize).min(total_frames - start_sample);
    if n_samples == 0 {
        return None;
    }

    let mut buf = vec![0.0f32; n_samples * CHANNELS];
    let gain_l = (amp * pan_l) as f32;
    let gain_r = (amp * pan_r) as f32;

    // Short 4ms broadband impact transient using multiplicative exponential decay (zero exp/sample).
    let click_samples = ((0.004 * f64::from(RATE)).ceil() as usize).min(n_samples);
    let click_mul = (-inv_sr / 0.0012).exp();
    let mut click_env = 0.35f64;
    let mut noise_state = (ev_idx as u64)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(start_sample as u64 ^ 0xbf58_476d_1ce4_e5b9);

    for s in 0..n_samples {
        let mut sample = 0.0;
        for ph in &mut phasors {
            sample += ph.next_sin();
        }
        if s < click_samples {
            noise_state = noise_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let white = ((noise_state >> 33) as f64 / (u32::MAX as f64)) * 2.0 - 1.0;
            sample += white * click_env;
            click_env *= click_mul;
        }
        let val = sample as f32;
        let idx = s * CHANNELS;
        buf[idx] = val * gain_l;
        buf[idx + 1] = val * gain_r;
    }
    Some((start_sample, buf))
}

fn render_foley_event(
    ev_idx: usize,
    ev: FoleyEvent,
    total_frames: usize,
    listener: FoleyListener,
) -> Option<(usize, Vec<f32>)> {
    let inv_sr = 1.0 / f64::from(RATE);
    match ev {
        FoleyEvent::Impact {
            time,
            impulse,
            position,
            material,
            pitch_scale,
        } => {
            let start_sample = sample_of(time).max(0) as usize;
            render_modal_impact_slice(
                ModalImpactSpec {
                    ev_idx,
                    start_sample,
                    impulse,
                    position,
                    modes: material.modes(),
                    pitch_scale,
                },
                total_frames,
                listener,
            )
        }
        FoleyEvent::Friction {
            time,
            duration_sec: dur,
            normal_force,
            slip_speed,
            position,
            material,
        } => {
            if normal_force <= 0.0 || slip_speed <= 1e-4 || dur <= 0.0 {
                return None;
            }
            let start_sample = sample_of(time).max(0) as usize;
            if start_sample >= total_frames {
                return None;
            }
            let n_samples =
                ((dur * f64::from(RATE)).ceil() as usize).min(total_frames - start_sample);
            if n_samples == 0 {
                return None;
            }
            let (pan_l, pan_r, atten) = spatial_gains(position, listener);
            let power =
                (normal_force * slip_speed / (normal_force * slip_speed + 20.0)).clamp(0.0, 1.0);
            let amp = 0.25 * power * atten;
            let gain_l = (amp * pan_l) as f32;
            let gain_r = (amp * pan_r) as f32;
            let base_freq = material.modes()[0].freq_hz * (0.8 + 0.4 * slip_speed.min(3.0));

            // 2-pole unit-circle phasors eliminate per-sample `sin()` for both envelope & carrier.
            let mut env_ph = ModalPhasor::new(
                0.5 * f64::from(RATE) / (n_samples.max(1) as f64),
                0.0,
                1.0,
                0.0,
                inv_sr,
            );
            let mut car_ph = ModalPhasor::new(base_freq, 0.0, 1.0, 0.0, inv_sr);

            let mut lp = 0.0;
            let mut noise_state = (ev_idx as u64).wrapping_add(0x517c_c1b7_2722_0a95);
            let mut buf = vec![0.0f32; n_samples * CHANNELS];
            for s in 0..n_samples {
                let env = env_ph.next_sin().clamp(0.0, 1.0);
                noise_state = noise_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let white = ((noise_state >> 33) as f64 / (u32::MAX as f64)) * 2.0 - 1.0;
                lp = 0.85 * lp + 0.15 * white;
                let mod_sig = lp * (0.6 + 0.4 * car_ph.next_sin());
                let val = (env * mod_sig) as f32;
                let idx = s * CHANNELS;
                buf[idx] = val * gain_l;
                buf[idx + 1] = val * gain_r;
            }
            Some((start_sample, buf))
        }
    }
}

/// Synthesize a deterministic 48 kHz interleaved stereo PCM buffer (`len == frames * 2`) of
/// length `duration_sec` synchronized bit-accurately to every [`FoleyEvent`]'s `Time`.
///
/// Uses exact 2-pole complex phasor recurrences (zero per-sample `exp()`/`sin()`) and Rayon
/// parallelism across events with deterministic ordered accumulation.
pub fn synthesize_foley(
    events: &[FoleyEvent],
    duration_sec: f64,
    listener: FoleyListener,
) -> Vec<f32> {
    let total_frames = ((duration_sec.max(0.0) * f64::from(RATE)).ceil() as usize).max(1);
    let mut out = vec![0.0f32; total_frames * CHANNELS];

    let rendered: Vec<Option<(usize, Vec<f32>)>> = if events.len() >= 4 {
        events
            .par_iter()
            .enumerate()
            .map(|(i, &ev)| render_foley_event(i, ev, total_frames, listener))
            .collect()
    } else {
        events
            .iter()
            .enumerate()
            .map(|(i, &ev)| render_foley_event(i, ev, total_frames, listener))
            .collect()
    };

    for (start_sample, slice) in rendered.into_iter().flatten() {
        let base = start_sample * CHANNELS;
        for (dst, &src) in out[base..base + slice.len()].iter_mut().zip(&slice) {
            *dst += src;
        }
    }

    // Soft-clip limiter prevents harsh digital wrap while keeping quiet impacts linear.
    for s in &mut out {
        *s = s.tanh();
    }
    out
}

/// Synthesize geometry-driven [`CustomModalImpact`] events (e.g. from DEC mesh eigenmodes) into a
/// deterministic 48 kHz stereo PCM buffer using the same 2-pole complex phasor bank.
pub fn synthesize_custom_modal_foley(
    events: &[CustomModalImpact],
    duration_sec: f64,
    listener: FoleyListener,
) -> Vec<f32> {
    let total_frames = ((duration_sec.max(0.0) * f64::from(RATE)).ceil() as usize).max(1);
    let mut out = vec![0.0f32; total_frames * CHANNELS];

    let rendered: Vec<Option<(usize, Vec<f32>)>> = if events.len() >= 4 {
        events
            .par_iter()
            .enumerate()
            .map(|(i, ev)| {
                let start = sample_of(ev.time).max(0) as usize;
                render_modal_impact_slice(
                    ModalImpactSpec {
                        ev_idx: i,
                        start_sample: start,
                        impulse: ev.impulse,
                        position: ev.position,
                        modes: &ev.modes,
                        pitch_scale: ev.pitch_scale,
                    },
                    total_frames,
                    listener,
                )
            })
            .collect()
    } else {
        events
            .iter()
            .enumerate()
            .map(|(i, ev)| {
                let start = sample_of(ev.time).max(0) as usize;
                render_modal_impact_slice(
                    ModalImpactSpec {
                        ev_idx: i,
                        start_sample: start,
                        impulse: ev.impulse,
                        position: ev.position,
                        modes: &ev.modes,
                        pitch_scale: ev.pitch_scale,
                    },
                    total_frames,
                    listener,
                )
            })
            .collect()
    };

    for (start_sample, slice) in rendered.into_iter().flatten() {
        let base = start_sample * CHANNELS;
        for (dst, &src) in out[base..base + slice.len()].iter_mut().zip(&slice) {
            *dst += src;
        }
    }
    for s in &mut out {
        *s = s.tanh();
    }
    out
}

/// Encode interleaved 48 kHz stereo `f32` samples (`[-1, 1]`) as a standard 16-bit PCM RIFF/WAV file.
pub fn encode_wav_stereo_48k(samples: &[f32]) -> Vec<u8> {
    let n_samples = samples.len();
    let data_bytes = (n_samples * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let mut buf = Vec::with_capacity(44 + n_samples * 2);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    buf.extend_from_slice(&(CHANNELS as u16).to_le_bytes());
    buf.extend_from_slice(&RATE.to_le_bytes());
    let byte_rate = RATE * (CHANNELS as u32) * 2;
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    let block_align = (CHANNELS as u16) * 2;
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    buf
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
    let angle = 0.25 * std::f64::consts::PI * (pan + 1.0);
    (angle.cos(), angle.sin(), atten)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_model::time::FLICKS_PER_SECOND;

    #[test]
    fn modal_impact_foley_aligns_to_exact_physics_timestamp_and_encodes_wav() {
        let impact_t = Time::from_flicks(FLICKS_PER_SECOND / 4); // t = 0.25 s -> sample 12_000
        let events = [FoleyEvent::Impact {
            time: impact_t,
            impulse: 40.0,
            position: [1.5, 0.5, 0.0], // To listener's right -> right channel louder
            material: ModalMaterial::Metal,
            pitch_scale: 1.0,
        }];
        let pcm = synthesize_foley(&events, 0.5, FoleyListener::default());
        assert_eq!(pcm.len(), 24_000 * 2);

        // Strictly silent before impact timestamp (sample 12_000).
        let pre_peak = pcm[..12_000 * 2]
            .iter()
            .map(|s| s.abs())
            .fold(0.0f32, f32::max);
        assert_eq!(pre_peak, 0.0, "foley must be silent prior to impact time");

        // Strong acoustic onset immediately after sample 12_000, panned toward right ear.
        let mut l_energy = 0.0f64;
        let mut r_energy = 0.0f64;
        for frame in pcm[12_000 * 2..14_000 * 2].as_chunks::<2>().0 {
            l_energy += f64::from(frame[0] * frame[0]);
            r_energy += f64::from(frame[1] * frame[1]);
        }
        assert!(r_energy > l_energy && r_energy > 1.0);

        let wav = encode_wav_stereo_48k(&pcm);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + pcm.len() * 2);
    }
}
