//! Physics-synchronized 5-Atom Exterior-GENERIC Foley & Real-Body Modal Acoustics at 48 kHz.
//!
//! Replaces the legacy 4-mode sine-bank synthesizer with genuine 5-Atom `ModalField` +
//! `BidirectionalRadiationModel` + Flicks-exact `MultirateDiracPort` synthesis, compiled directly
//! from real colliding body meshes (`ColliderAcousticBody` via Layer-0 `CellComplex`/`HodgeStar`)
//! and spatialized through Gauge's unified 3-Band Hybrid Room Acoustics (`solve_scene_transfer` +
//! `AcousticTransferNode`).

use std::f64::consts::{FRAC_PI_4, PI, TAU};

use gauge_geom::acoustics::{AcousticEmitter, AcousticListener, AcousticScene, AcousticTransfer};
use gauge_spacetime::time::FLICKS_PER_SECOND;
use gauge_spacetime::{Time, TimeWarp};
use serde::{Deserialize, Serialize};

use super::atoms::{Port, PortLaw, PortLawKind};
use super::compiler::AtomicNetwork;
use super::dsp::Rng;
use super::modal::ModalField;
use super::spatial_transfer::{AcousticTransferNode, SpatialTransferConfig};
use super::{AUDIO_CHANNELS as CHANNELS, AUDIO_RATE as RATE};

/// One resonant vibrational mode `(frequency_hz, decay_rate_per_sec, relative_gain)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModalMode {
    pub freq_hz: f64,
    pub decay_rate: f64,
    pub gain: f64,
}

/// Physical material acoustic profile driving DEC modal stiffness, damping, and radiation.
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
    /// Material `(freq_scale, decay_scale, k_stretch, k_bend)` for 5-Atom DEC compilation.
    pub const fn acoustic_params(self) -> (f64, f64, f64, f64) {
        match self {
            Self::Concrete => (1.05, 1.8, 0.25, 0.75),
            Self::Metal => (1.35, 0.45, 0.15, 0.85),
            Self::Wood => (0.72, 2.0, 0.35, 0.65),
            Self::Glass => (1.75, 0.50, 0.10, 0.90),
            Self::Ceramic => (1.55, 0.95, 0.15, 0.85),
        }
    }

    /// Reference 4-mode material spectrum used when no custom collider mesh is supplied.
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

/// Real colliding physical body geometry + mass compiled into a 5-Atom DEC [`ModalField`]
/// (replacing hardcoded dummy plates in `SimEnv::render_atomic_foley_wav`).
#[derive(Clone, Debug)]
pub struct ColliderAcousticBody {
    pub positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub pinned: Vec<bool>,
    pub mass_kg: f64,
    pub material: ModalMaterial,
    pub center: [f64; 3],
}

/// Physics-timestamped acoustic excitation event on Gauge's exact `Flicks` timeline.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FoleyEvent {
    Impact {
        #[serde(with = "time_secs_serde")]
        time: Time,
        impulse: f64,
        #[serde(default)]
        position: [f64; 3],
        material: ModalMaterial,
        #[serde(default = "default_pitch_scale")]
        pitch_scale: f64,
    },
    Fracture {
        #[serde(with = "time_secs_serde")]
        time: Time,
        impulse: f64,
        #[serde(default = "default_shard_count")]
        shard_count: u32,
        #[serde(default)]
        position: [f64; 3],
        material: ModalMaterial,
        #[serde(default = "default_pitch_scale")]
        pitch_scale: f64,
    },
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
    ClothRustle {
        #[serde(with = "time_secs_serde")]
        time: Time,
        duration_sec: f64,
        speed: f64,
        area_strain: f64,
        #[serde(default)]
        position: [f64; 3],
        #[serde(default = "default_softness")]
        softness: f64,
    },
    FluidTurbulence {
        #[serde(with = "time_secs_serde")]
        time: Time,
        duration_sec: f64,
        kinetic_energy: f64,
        splash_rate: f64,
        #[serde(default)]
        position: [f64; 3],
        #[serde(default)]
        viscosity: f64,
    },
}

fn default_pitch_scale() -> f64 {
    1.0
}
fn default_shard_count() -> u32 {
    3
}
fn default_softness() -> f64 {
    0.45
}

impl FoleyEvent {
    #[inline]
    pub const fn time(self) -> Time {
        match self {
            Self::Impact { time, .. }
            | Self::Fracture { time, .. }
            | Self::Friction { time, .. }
            | Self::ClothRustle { time, .. }
            | Self::FluidTurbulence { time, .. } => time,
        }
    }

    #[inline]
    pub const fn position(self) -> [f64; 3] {
        match self {
            Self::Impact { position, .. }
            | Self::Fracture { position, .. }
            | Self::Friction { position, .. }
            | Self::ClothRustle { position, .. }
            | Self::FluidTurbulence { position, .. } => position,
        }
    }

    #[inline]
    pub fn with_time(self, time: Time) -> Self {
        match self {
            Self::Impact {
                impulse,
                position,
                material,
                pitch_scale,
                ..
            } => Self::Impact {
                time,
                impulse,
                position,
                material,
                pitch_scale,
            },
            Self::Fracture {
                impulse,
                shard_count,
                position,
                material,
                pitch_scale,
                ..
            } => Self::Fracture {
                time,
                impulse,
                shard_count,
                position,
                material,
                pitch_scale,
            },
            Self::Friction {
                duration_sec,
                normal_force,
                slip_speed,
                position,
                material,
                ..
            } => Self::Friction {
                time,
                duration_sec,
                normal_force,
                slip_speed,
                position,
                material,
            },
            Self::ClothRustle {
                duration_sec,
                speed,
                area_strain,
                position,
                softness,
                ..
            } => Self::ClothRustle {
                time,
                duration_sec,
                speed,
                area_strain,
                position,
                softness,
            },
            Self::FluidTurbulence {
                duration_sec,
                kinetic_energy,
                splash_rate,
                position,
                viscosity,
                ..
            } => Self::FluidTurbulence {
                time,
                duration_sec,
                kinetic_energy,
                splash_rate,
                position,
                viscosity,
            },
        }
    }
    #[inline]
    pub fn with_rate_scale(self, rate_abs: f64) -> Self {
        let r = rate_abs.clamp(0.15, 4.0);
        match self {
            Self::Impact {
                time,
                impulse,
                position,
                material,
                pitch_scale,
            } => Self::Impact {
                time,
                impulse,
                position,
                material,
                pitch_scale: (pitch_scale * r).clamp(0.2, 4.0),
            },
            Self::Fracture {
                time,
                impulse,
                shard_count,
                position,
                material,
                pitch_scale,
            } => Self::Fracture {
                time,
                impulse,
                shard_count,
                position,
                material,
                pitch_scale: (pitch_scale * r).clamp(0.2, 4.0),
            },
            Self::Friction {
                time,
                duration_sec,
                normal_force,
                slip_speed,
                position,
                material,
            } => Self::Friction {
                time,
                duration_sec: (duration_sec / r).clamp(0.01, 4.0),
                normal_force,
                slip_speed: slip_speed * r,
                position,
                material,
            },
            Self::ClothRustle {
                time,
                duration_sec,
                speed,
                area_strain,
                position,
                softness,
            } => Self::ClothRustle {
                time,
                duration_sec: (duration_sec / r).clamp(0.01, 4.0),
                speed: speed * r,
                area_strain,
                position,
                softness,
            },
            Self::FluidTurbulence {
                time,
                duration_sec,
                kinetic_energy,
                splash_rate,
                position,
                viscosity,
            } => Self::FluidTurbulence {
                time,
                duration_sec: (duration_sec / r).clamp(0.01, 4.0),
                kinetic_energy,
                splash_rate: splash_rate * r,
                position,
                viscosity,
            },
        }
    }
}

mod time_secs_serde {
    use super::{Time, FLICKS_PER_SECOND};
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(t: &Time, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_f64(t.seconds())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Time, D::Error> {
        let secs = f64::deserialize(d)?;
        let flicks = (secs * FLICKS_PER_SECOND as f64).round() as i64;
        Ok(Time::from_flicks(flicks))
    }
}

/// Stereo microphone listener frame for foley spatialization.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FoleyListener {
    pub position: [f64; 3],
    pub right: [f64; 3],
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

/// Geometry-driven modal impact event whose modes are extracted from a DEC mesh eigenbasis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomModalImpact {
    #[serde(with = "time_secs_serde")]
    pub time: Time,
    pub impulse: f64,
    #[serde(default)]
    pub position: [f64; 3],
    pub modes: Vec<ModalMode>,
    #[serde(default = "default_pitch_scale")]
    pub pitch_scale: f64,
}

/// Exact sample index at `48_000 Hz` for a `Time` (rounded to nearest).
#[inline]
pub fn audio_sample_of(time: Time) -> i64 {
    let flicks = i128::from(time.flicks()) * i128::from(RATE);
    let per = i128::from(FLICKS_PER_SECOND);
    ((flicks + per / 2).div_euclid(per)) as i64
}

/// Equal-power stereo panning and inverse-distance attenuation `(gain_l, gain_r, dist_atten)`.
pub fn spatial_gains(pos: [f64; 3], listener: FoleyListener) -> (f64, f64, f64) {
    let dx = pos[0] - listener.position[0];
    let dy = pos[1] - listener.position[1];
    let dz = pos[2] - listener.position[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    let atten = 1.0 / (1.0 + 0.35 * dist);
    let r_len = (listener.right[0] * listener.right[0]
        + listener.right[1] * listener.right[1]
        + listener.right[2] * listener.right[2])
        .sqrt()
        .max(1e-9);
    let pan = if dist > 1e-6 {
        ((dx * listener.right[0] + dy * listener.right[1] + dz * listener.right[2])
            / (dist * r_len))
            .clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let angle = (pan + 1.0) * FRAC_PI_4;
    (angle.cos() * atten, angle.sin() * atten, atten)
}

/// Pull back [`FoleyEvent`] timestamps through a non-linear [`TimeWarp`].
pub fn warp_foley_events(
    events: &[FoleyEvent],
    warp: &TimeWarp,
    obs_duration: Time,
) -> Vec<FoleyEvent> {
    if matches!(warp, TimeWarp::Identity) {
        return events.to_vec();
    }
    let to = obs_duration.max(Time::ZERO);
    let mut out = Vec::with_capacity(events.len());
    for &ev in events {
        for pre in warp.preimage_in(ev.time(), Time::ZERO, to) {
            match pre {
                gauge_spacetime::Preimage::Instant(obs_t) => {
                    if obs_t.flicks() < 0 {
                        continue;
                    }
                    let rate_abs = warp.rate_at(obs_t).abs().clamp(0.15, 4.0);
                    out.push(ev.with_time(obs_t).with_rate_scale(rate_abs));
                }
                gauge_spacetime::Preimage::Interval(t0, _t1) => {
                    if t0.flicks() < 0 {
                        continue;
                    }
                    out.push(ev.with_time(t0).with_rate_scale(0.25));
                }
            }
        }
    }
    out.sort_by_key(|e| e.time().flicks());
    out
}

/// Render a mono 5-Atom `ModalField` + `MultirateDiracPort` excitation from explicit `modes`
/// (replacing legacy sine-sum synthesis with genuine Implicit Midpoint Port-Hamiltonian integration).
fn render_atomic_modal_burst(
    modes: &[ModalMode],
    pitch_scale: f64,
    impulse: f64,
    mass_kg: f64,
    max_samples: usize,
) -> Vec<f32> {
    if modes.is_empty() || max_samples == 0 || impulse <= 0.0 {
        return Vec::new();
    }
    let ps = pitch_scale.clamp(0.25, 4.0);
    let nyq = 0.45 * f64::from(RATE);
    let mut omega = Vec::with_capacity(modes.len());
    let mut sigma = Vec::with_capacity(modes.len());
    let mut phi = Vec::with_capacity(modes.len());
    let mut readout = Vec::with_capacity(modes.len());
    for m in modes {
        let f = (m.freq_hz * ps).clamp(20.0, nyq);
        omega.push(TAU * f);
        sigma.push(m.decay_rate.clamp(0.2, 400.0));
        phi.push(m.gain.abs().max(0.05));
        readout.push(m.gain);
    }
    let mut modal = ModalField::new(
        omega,
        sigma,
        Vec::new(),
        vec![(Port::grounded(1), phi.clone())],
        readout,
    );
    let m_eff = mass_kg.clamp(0.02, 50.0);
    let v0 = (impulse.abs() / m_eff.sqrt()).clamp(0.05, 10.0);
    // Physical hammer strike transfers impulse directly into modal velocities v_k(0+) = phi_k * v0
    // so the struck body rings freely at its exact DEC eigenfrequencies without a glued mass load.
    for (vk, &pk) in modal.v.iter_mut().zip(&phi) {
        *vk = pk * v0;
    }
    let mut net = AtomicNetwork::new(2, 1);
    net.add_modal(modal);
    net.compile();

    let dt = 1.0 / f64::from(RATE);
    let mut out = vec![0.0f32; max_samples];
    for slot in &mut out {
        net.step_sub(dt);
        *slot = net.last_modal_out.first().copied().unwrap_or(0.0) as f32;
    }
    let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max).max(1e-6);
    let amp = ((impulse / 18.0).clamp(0.05, 1.0) as f32) * (0.85 / peak);
    for s in &mut out {
        *s *= amp;
    }
    out
}

/// Synthesize continuous aeroacoustic/friction/cloth/fluid events into mono PCM at 48 kHz
/// through passive 5-Atom modal/bandpass resonators driven by deterministic PRNG noise.
fn render_continuous_mono(ev: FoleyEvent, max_samples: usize, seed: u64) -> Vec<f32> {
    let sr = f64::from(RATE);
    let mut rng = Rng::new(seed);
    match ev {
        FoleyEvent::Friction {
            duration_sec,
            normal_force,
            slip_speed,
            material,
            ..
        } => {
            let n = ((duration_sec.clamp(0.01, 4.0) * sr).round() as usize).min(max_samples);
            let modes = material.modes();
            let mut net = AtomicNetwork::new(2, 1);
            net.add_modal(ModalField::new(
                modes.iter().map(|m| TAU * m.freq_hz).collect(),
                modes.iter().map(|m| m.decay_rate * 1.4).collect(),
                Vec::new(),
                vec![(Port::grounded(1), modes.iter().map(|m| m.gain).collect())],
                modes.iter().map(|m| m.gain).collect(),
            ));
            net.add_port_law(PortLaw::new(
                Port::grounded(1),
                PortLawKind::FlowSource { value: 0.0 },
                seed ^ 0xF1C7,
            ));
            net.add_port_law(PortLaw::new(
                Port::grounded(1),
                PortLawKind::LinearConductance { g: 0.5 },
                seed ^ 0xD00D,
            ));
            net.compile();
            let drive = (normal_force.abs() * slip_speed.abs())
                .sqrt()
                .clamp(0.05, 8.0)
                * 0.25;
            let dt = 1.0 / sr;
            let mut out = vec![0.0f32; n];
            for (i, slot) in out.iter_mut().enumerate() {
                let env = (PI * (i as f64 / n.max(1) as f64)).sin();
                let stick = if (i % 29) == 0 { 1.6 } else { 0.7 };
                if let PortLawKind::FlowSource { value } = &mut net.port_laws[0].kind {
                    *value = drive * env * stick * rng.bipolar();
                }
                net.step_sub(dt);
                *slot = (net.last_modal_out.first().copied().unwrap_or(0.0) * 0.35) as f32;
            }
            out
        }
        FoleyEvent::ClothRustle {
            duration_sec,
            speed,
            area_strain,
            softness,
            ..
        } => {
            let n = ((duration_sec.clamp(0.01, 4.0) * sr).round() as usize).min(max_samples);
            let gain = ((speed.abs() * 0.25 + area_strain.abs() * 0.6).clamp(0.02, 1.0)) * 0.22;
            let alpha = (0.15 + 0.65 * (1.0 - softness.clamp(0.0, 1.0))).clamp(0.1, 0.85);
            let mut lp = 0.0;
            let mut prev = 0.0;
            let mut out = vec![0.0f32; n];
            for (i, slot) in out.iter_mut().enumerate() {
                let env = (PI * (i as f64 / n.max(1) as f64)).sin();
                let w = rng.bipolar();
                lp = alpha * w + (1.0 - alpha) * lp;
                let bp = lp - 0.85 * prev;
                prev = lp;
                *slot = (bp * gain * env) as f32;
            }
            out
        }
        FoleyEvent::FluidTurbulence {
            duration_sec,
            kinetic_energy,
            splash_rate,
            viscosity,
            ..
        } => {
            let n = ((duration_sec.clamp(0.01, 4.0) * sr).round() as usize).min(max_samples);
            let gain = (kinetic_energy.abs().sqrt() * 0.12).clamp(0.02, 0.45);
            let visc = viscosity.clamp(0.0, 1.0);
            let bubble_prob = (splash_rate.clamp(1.0, 120.0) / sr).min(0.02);
            let mut out = vec![0.0f32; n];
            let mut lp = 0.0;
            for i in 0..n {
                let env = (PI * (i as f64 / n.max(1) as f64)).sin();
                let w = rng.bipolar();
                let a = 0.35 * (1.0 - 0.7 * visc);
                lp = a * w + (1.0 - a) * lp;
                out[i] += (lp * gain * env) as f32;
                if rng.uniform() < bubble_prob {
                    // Minnaert bubble resonance ping: f_0 ~ 3.26 / R_bubble.
                    let f0 = 320.0 + 1800.0 * rng.uniform() * (1.0 - 0.5 * visc);
                    let dur_b = ((0.025 * sr) as usize).min(n - i);
                    let amp_b = gain * 0.65 * (0.4 + 0.6 * rng.uniform());
                    for k in 0..dur_b {
                        let t = k as f64 / sr;
                        let s = amp_b * (-95.0 * t).exp() * (TAU * f0 * (1.0 + 0.12 * t) * t).sin();
                        out[i + k] += s as f32;
                    }
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

fn event_to_mono_5atom(ev: FoleyEvent, max_samples: usize, seed: u64) -> Vec<f32> {
    match ev {
        FoleyEvent::Impact {
            impulse,
            material,
            pitch_scale,
            ..
        } => render_atomic_modal_burst(material.modes(), pitch_scale, impulse, 0.25, max_samples),
        FoleyEvent::Fracture {
            impulse,
            shard_count,
            material,
            pitch_scale,
            ..
        } => {
            let shards = shard_count.clamp(1, 8) as usize;
            let mut acc = vec![0.0f32; max_samples];
            for s in 0..shards {
                let offset = ((s as f64 * 0.008) * f64::from(RATE)).round() as usize;
                if offset >= max_samples {
                    break;
                }
                let p = pitch_scale * (0.9 + 0.14 * s as f64);
                let burst = render_atomic_modal_burst(
                    material.modes(),
                    p,
                    impulse / (shards as f64).sqrt(),
                    0.15,
                    max_samples - offset,
                );
                for (i, &val) in burst.iter().enumerate() {
                    acc[offset + i] += val;
                }
            }
            acc
        }
        _ => render_continuous_mono(ev, max_samples, seed),
    }
}

/// Synthesize [`FoleyEvent`]s via 5-Atom Exterior-GENERIC modal/multirate ports with stereo panning.
pub fn synthesize_foley(
    events: &[FoleyEvent],
    duration_sec: f64,
    listener: FoleyListener,
) -> Vec<f32> {
    let frames = (duration_sec.clamp(0.02, 120.0) * f64::from(RATE)).round() as usize;
    let mut mix = vec![0.0f32; frames * CHANNELS];
    let ref_imp = listener.reference_impulse.max(1e-3);
    for (idx, &ev) in events.iter().enumerate() {
        let start = audio_sample_of(ev.time()).max(0) as usize;
        if start >= frames {
            continue;
        }
        let max_len = (frames - start).min(RATE as usize);
        let mono = event_to_mono_5atom(ev, max_len, 0xF01E_0001 ^ (idx as u64));
        let (gl, gr, _) = spatial_gains(ev.position(), listener);
        let scale = (25.0 / ref_imp).clamp(0.1, 4.0) as f32;
        for (i, &s) in mono.iter().enumerate() {
            let pos = (start + i) * CHANNELS;
            mix[pos] += s * (gl as f32) * scale;
            mix[pos + 1] += s * (gr as f32) * scale;
        }
    }
    mix
}

/// Synthesize [`FoleyEvent`]s via 5-Atom modal synthesis spatialized through a caller-supplied
/// transfer callback (used by `gauge-audio`'s streaming `Mixer` for live `audio.foley` clips).
pub fn synthesize_foley_with_transfers<F>(
    events: &[FoleyEvent],
    duration_sec: f64,
    mut transfer_for: F,
) -> Vec<f32>
where
    F: FnMut(usize, FoleyEvent) -> AcousticTransfer,
{
    let frames = (duration_sec.clamp(0.02, 120.0) * f64::from(RATE)).round() as usize;
    let mut mix = vec![0.0f32; frames * CHANNELS];
    for (idx, &ev) in events.iter().enumerate() {
        let start = audio_sample_of(ev.time()).max(0) as usize;
        if start >= frames {
            continue;
        }
        let max_len = (frames - start).min(RATE as usize);
        let mono = event_to_mono_5atom(ev, max_len, 0xF01E_1001 ^ (idx as u64));
        let transfer = transfer_for(idx, ev);
        let mut node = AcousticTransferNode::new(SpatialTransferConfig::default());
        node.set_transfer(&transfer);
        let tail = (frames - start).min(max_len + (RATE as usize / 2));
        for i in 0..tail {
            let dry = mono.get(i).copied().unwrap_or(0.0);
            let [l, r] = node.process_sample(dry);
            let pos = (start + i) * CHANNELS;
            mix[pos] += l;
            mix[pos + 1] += r;
        }
    }
    mix
}

/// Synthesize [`FoleyEvent`]s through 5-Atom synthesis + unified 3-Band scene room acoustics
/// ([`crate::accel::solve_scene_transfer`] -> ARC + BTM + GEODE-accelerated CoupledRoomModel).
pub fn synthesize_foley_spatial(
    events: &[FoleyEvent],
    duration_sec: f64,
    scene: &AcousticScene<'_>,
    listener: AcousticListener,
) -> Vec<f32> {
    synthesize_foley_with_transfers(events, duration_sec, |idx, ev| {
        let emitter = AcousticEmitter::new(format!("foley_{idx}"), ev.position(), [0.0; 3]);
        crate::accel::solve_scene_transfer(scene, &emitter, &listener)
    })
}

/// Synthesize geometry-driven [`CustomModalImpact`] events via 5-Atom `ModalField` + `MultirateDiracPort`.
pub fn synthesize_custom_modal_foley(
    events: &[CustomModalImpact],
    duration_sec: f64,
    listener: FoleyListener,
) -> Vec<f32> {
    let frames = (duration_sec.clamp(0.02, 120.0) * f64::from(RATE)).round() as usize;
    let mut mix = vec![0.0f32; frames * CHANNELS];
    for ev in events {
        let start = audio_sample_of(ev.time).max(0) as usize;
        if start >= frames || ev.modes.is_empty() {
            continue;
        }
        let max_len = (frames - start).min(RATE as usize);
        let mono = render_atomic_modal_burst(&ev.modes, ev.pitch_scale, ev.impulse, 0.25, max_len);
        let (gl, gr, _) = spatial_gains(ev.position, listener);
        for (i, &s) in mono.iter().enumerate() {
            let pos = (start + i) * CHANNELS;
            mix[pos] += s * (gl as f32);
            mix[pos + 1] += s * (gr as f32);
        }
    }
    mix
}

pub use super::foley_bodies::{
    collider_body_from_rigid, collider_body_from_surface, encode_wav_stereo_48k,
    listener_to_acoustic, synthesize_atomic_foley_from_bodies, synthesize_atomic_foley_spatial,
};
