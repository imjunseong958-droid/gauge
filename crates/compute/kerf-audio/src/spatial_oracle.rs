//! Zero-model deterministic 4D spatial acoustics implementation of [`AudioOracle`]
//! powered by [`kerf_geom::acoustics::AcousticTransfer`] and [`crate::spatial::AcousticTransferNode`].
//!
//! Renders arbitrary dry mono signals (`req.dry_signals`) or phase-continuous multi-mode harmonic
//! excitations through the full 4D acoustic transfer operator $\mathcal{P}_{4\text{D}}$:
//! - **Retarded acoustic cone & exact Doppler shift** via fractional cubic delay line,
//! - **BVH wall occlusion low-pass biquad** (`direct.lowpass_cutoff_hz`) + per-band transmission,
//! - **Listener-frame `Se3` equal-power stereo panning + ITD**,
//! - **Deterministic 1–3 bounce early reflection taps**, and
//! - **Passive 4-channel Hadamard FDN late reverb tail** parameterized by Eyring $RT_{60}$.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use kerf_geom::acoustics::{
    solve_retarded_direct_path, AcousticEmitter, AcousticListener, AcousticTransfer,
    LateReverbEstimate, SPEED_OF_SOUND_MPS,
};
use kerf_geom::lie::Se3;
use serde::{Deserialize, Serialize};

use crate::spatial::{AcousticTransferNode, SpatialTransferConfig};

/// Execution provenance of a 4D spatial audio renderer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioBackendKind {
    ZeroModel,
    LocalModel,
    Composite,
}

/// Self-describing metadata for 4D spatial audio rendering provenance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioDescriptor {
    pub id: String,
    pub name: String,
    pub kind: AudioBackendKind,
    pub deterministic: bool,
    pub version: String,
}

/// Shared execution context passed to 4D spatial audio calls.
#[derive(Clone, Debug, Default)]
pub struct AudioContext {
    pub seed: u64,
    pub cancel: Arc<AtomicBool>,
    pub budget_ms: Option<u64>,
}

impl AudioContext {
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Error returned by 4D spatial audio synthesis/spatialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioError {
    Cancelled,
    InvalidInput(String),
    Backend(String),
}

impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("spatial audio rendering cancelled"),
            Self::InvalidInput(msg) => write!(f, "invalid spatial audio input: {msg}"),
            Self::Backend(msg) => write!(f, "spatial audio backend error: {msg}"),
        }
    }
}

impl std::error::Error for AudioError {}

pub type AudioResult<T> = Result<T, AudioError>;

/// A sound-emitting 4D scene entity positioned in Kerf world coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialAudioSource {
    pub id: String,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub gain: f32,
    pub directivity: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq_hz: Option<f64>,
}

/// Request to synthesize or spatialize one acoustic audio block at `time_secs`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticFrameRequest {
    pub time_secs: f64,
    pub sample_rate: u32,
    pub num_samples: usize,
    pub listener_pose: Se3,
    #[serde(default)]
    pub listener_velocity: [f64; 3],
    pub sources: Vec<SpatialAudioSource>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transfers: Vec<AcousticTransfer>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dry_signals: Vec<Vec<f32>>,
}

/// Rendered interleaved PCM float32 audio block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticFrame {
    pub sample_rate: u32,
    pub channels: u16,
    pub interleaved_f32: Vec<f32>,
    pub source: AudioDescriptor,
}

/// 4D spatial acoustics renderer contract.
pub trait AudioOracle: Send + Sync {
    fn descriptor(&self) -> AudioDescriptor;

    fn render_spatial_audio(
        &self,
        req: &AcousticFrameRequest,
        ctx: &AudioContext,
    ) -> AudioResult<AcousticFrame>;
}

/// Deterministic zero-model 4D spatial acoustics renderer coupling [`SpatialAudioSource`]
/// kinematics and BVH [`AcousticTransfer`] packets to the listener's `Se3` frame
/// (`+X` right, `+Y` down, `+Z` forward).
#[derive(Clone, Debug)]
pub struct SpatialFoleyAudioOracle {
    /// Distance rolloff coefficient $\alpha$ in $1 / (1 + \alpha r^2)$ (used when no pre-solved
    /// [`AcousticTransfer`] is supplied on the request).
    pub distance_rolloff: f64,
    /// Optional explicit fundamental frequency (Hz) per source ID for synthetic modal carriers.
    pub source_frequencies: BTreeMap<String, f64>,
    /// Enable spherical-head ITD on top of equal-power stereo panning.
    pub enable_itd: bool,
}

impl Default for SpatialFoleyAudioOracle {
    fn default() -> Self {
        Self {
            distance_rolloff: 0.35,
            source_frequencies: BTreeMap::new(),
            enable_itd: true,
        }
    }
}

impl SpatialFoleyAudioOracle {
    pub fn new() -> Self {
        Self::default()
    }

    /// Assign an explicit carrier/modal fundamental frequency (Hz) for `source_id`.
    pub fn with_source_freq(mut self, source_id: impl Into<String>, freq_hz: f64) -> Self {
        self.source_frequencies
            .insert(source_id.into(), freq_hz.clamp(20.0, 12_000.0));
        self
    }

    fn base_freq_for(&self, id: &str) -> f64 {
        if let Some(&hz) = self.source_frequencies.get(id) {
            return hz;
        }
        // Deterministic hash mapping source ID -> musical modal fundamental in [140 Hz, 620 Hz].
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in id.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        140.0 + ((h % 480) as f64)
    }

    /// Multi-mode harmonic modal body carrier spanning fundamental through bright upper partials
    /// so wall-occlusion low-pass filtering audibly and measurably attenuates high frequencies.
    #[inline]
    fn synthesize_modal_sample(f0: f64, t: f64, sr: f64) -> f32 {
        let nyquist = 0.45 * sr;
        let mut sig = 0.52 * (TAU * f0 * t).sin();
        let f1 = f0 * 2.41;
        if f1 < nyquist {
            sig += 0.24 * (TAU * f1 * t).sin();
        }
        let f2 = f0 * 4.18;
        if f2 < nyquist {
            sig += 0.14 * (TAU * f2 * t).sin();
        }
        let f3 = f0 * 6.73;
        if f3 < nyquist {
            sig += 0.10 * (TAU * f3 * t).sin();
        }
        sig as f32
    }

    fn resolve_transfer(
        &self,
        req: &AcousticFrameRequest,
        src_idx: usize,
        src: &SpatialAudioSource,
    ) -> AcousticTransfer {
        if let Some(t) = req
            .transfers
            .get(src_idx)
            .filter(|t| t.emitter_id == src.id)
            .or_else(|| req.transfers.iter().find(|t| t.emitter_id == src.id))
        {
            return t.clone();
        }
        let emitter = AcousticEmitter {
            id: src.id.clone(),
            position: src.position,
            velocity: src.velocity,
            forward: [0.0, 0.0, 1.0],
            directivity: f64::from(src.directivity.clamp(0.0, 1.0)),
            gain: f64::from(src.gain),
            entity_id: None,
        };
        let listener = AcousticListener::new(req.listener_pose, req.listener_velocity);
        let (direct, _) = solve_retarded_direct_path(
            &emitter,
            &listener,
            self.distance_rolloff.max(0.0),
            SPEED_OF_SOUND_MPS,
        );
        AcousticTransfer {
            emitter_id: src.id.clone(),
            direct,
            early_reflections: Vec::new(),
            late_reverb: LateReverbEstimate::default(),
            diffraction_edges: Vec::new(),
        }
    }
}

impl AudioOracle for SpatialFoleyAudioOracle {
    fn descriptor(&self) -> AudioDescriptor {
        AudioDescriptor {
            id: "kerf.audio.spatial_4d".to_owned(),
            name: "Kerf Zero-Model 4D Spatial Acoustics Renderer".to_owned(),
            kind: AudioBackendKind::ZeroModel,
            deterministic: true,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn render_spatial_audio(
        &self,
        req: &AcousticFrameRequest,
        ctx: &AudioContext,
    ) -> AudioResult<AcousticFrame> {
        if ctx.is_cancelled() {
            return Err(AudioError::Cancelled);
        }
        if req.sample_rate == 0 {
            return Err(AudioError::InvalidInput(
                "sample_rate must be positive".to_owned(),
            ));
        }
        let channels: u16 = 2;
        let len = req
            .num_samples
            .checked_mul(usize::from(channels))
            .ok_or_else(|| AudioError::InvalidInput("audio buffer length overflow".to_owned()))?;
        let mut out = vec![0.0f32; len];
        let sr_f = f64::from(req.sample_rate);
        let inv_sr = 1.0 / sr_f;

        for (src_idx, src) in req.sources.iter().enumerate() {
            if !src.gain.is_finite() || src.gain <= 0.0 {
                continue;
            }
            let transfer = self.resolve_transfer(req, src_idx, src);
            let max_tap_delay = transfer
                .early_reflections
                .iter()
                .map(|r| r.delay_sec)
                .fold(transfer.direct.delay_sec, f64::max);
            let cfg = SpatialTransferConfig {
                sample_rate: req.sample_rate,
                max_delay_sec: (max_tap_delay + 0.15).clamp(0.25, 2.0),
                enable_itd: self.enable_itd,
                enable_early_reflections: !transfer.early_reflections.is_empty(),
                enable_late_reverb: transfer.late_reverb.wet_gain > 1e-4
                    && transfer.late_reverb.rt60_sec > 0.03,
                param_smooth_ms: 4.0,
                enable_doppler_slew: true,
            };
            let mut node = AcousticTransferNode::new(cfg);
            node.set_transfer(&transfer);

            if let Some(dry) = req.dry_signals.get(src_idx).filter(|s| !s.is_empty()) {
                // Spatialize arbitrary caller-provided dry mono PCM through P_4D.
                // If caller supplies extra leading history (`dry.len() > req.num_samples`), prime
                // the delay line with the leading prefix first. If a stateless single-block call
                // has propagation delay larger than 75% of the block window, evaluate in the
                // retarded wavefront frame (shifting direct delay to 0 while preserving exact
                // occlusion, distance gain, panning, ITD, Doppler, and relative early-tap offsets)
                // so short blocks do not return pure leading silence.
                let prefix = dry.len().saturating_sub(req.num_samples);
                if prefix > 0 {
                    for &s in &dry[..prefix] {
                        let _ = node.process_sample(s);
                    }
                } else {
                    let direct_samples = transfer.direct.delay_sec * sr_f;
                    if direct_samples >= (req.num_samples as f64) * 0.75 {
                        let mut shifted = transfer.clone();
                        let t0 = shifted.direct.delay_sec;
                        shifted.direct.delay_sec = 0.0;
                        for r in &mut shifted.early_reflections {
                            r.delay_sec = (r.delay_sec - t0).max(0.0);
                        }
                        node.set_transfer(&shifted);
                        node.set_delay_cursor_samples(0.0);
                    }
                }
                for i in 0..req.num_samples {
                    let s = dry.get(prefix + i).copied().unwrap_or(0.0);
                    let [l, r] = node.process_sample(s);
                    out[2 * i] += l;
                    out[2 * i + 1] += r;
                }
            } else {
                // Continuous modal carrier: pre-fill the retarded delay line + early reflection
                // history so the retarded wavefront arrives phase-continuously at `req.time_secs`.
                let f0 = src
                    .freq_hz
                    .filter(|f| f.is_finite() && *f > 0.0)
                    .unwrap_or_else(|| self.base_freq_for(&src.id));
                let doppler = transfer.direct.doppler_ratio.clamp(0.25, 4.0);
                // Ensure approaching Doppler slew (1 - D < 0) has positive delay headroom over the block.
                let slew_headroom = if doppler > 1.0 {
                    ((doppler - 1.0) * (req.num_samples as f64)).ceil() as usize + 32
                } else {
                    0
                };
                let prefill = (node.required_prefill_samples() + slew_headroom + 64).min(24_000);
                if slew_headroom > 0 {
                    let base_d = (transfer.direct.delay_sec * sr_f) + (slew_headroom as f64);
                    node.set_delay_cursor_samples(base_d);
                }
                // Temporarily hold delay cursor fixed during pre-fill, then render the live block
                // through the primed occlusion filter, early reflection taps, and passive FDN.
                node.set_doppler_slew_enabled(false);
                for p in 0..prefill {
                    let t_past = req.time_secs - ((prefill - p) as f64) * inv_sr;
                    let sig = Self::synthesize_modal_sample(f0 * doppler, t_past, sr_f);
                    let _ = node.process_sample(sig);
                }
                for i in 0..req.num_samples {
                    let t = req.time_secs + (i as f64) * inv_sr;
                    let sig = Self::synthesize_modal_sample(f0 * doppler, t, sr_f);
                    let [l, r] = node.process_sample(sig);
                    out[2 * i] += l;
                    out[2 * i + 1] += r;
                }
            }
        }

        // Soft limiter to guarantee finite [-1, 1] output under dense multi-source mixes.
        for s in &mut out {
            *s = s.tanh();
        }

        Ok(AcousticFrame {
            sample_rate: req.sample_rate,
            channels,
            interleaved_f32: out,
            source: self.descriptor(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::acoustics::{solve_acoustic_transfer, AcousticMaterial, AcousticScene};
    use kerf_geom::bvh::TriangleBvh;
    use kerf_geom::lie::Se3;

    fn channel_rms(interleaved: &[f32]) -> (f32, f32) {
        let n = (interleaved.len() / 2).max(1) as f32;
        let mut l2 = 0.0f32;
        let mut r2 = 0.0f32;
        for ch in interleaved.as_chunks::<2>().0 {
            l2 += ch[0] * ch[0];
            r2 += ch[1] * ch[1];
        }
        ((l2 / n).sqrt(), (r2 / n).sqrt())
    }

    #[test]
    fn spatial_audio_oracle_couples_se3_pose_panning_and_distance_attenuation() {
        let oracle = SpatialFoleyAudioOracle::new().with_source_freq("bell", 440.0);
        let ctx = AudioContext::default();

        // Source placed to listener's right (+X = 2.0 m, +Z = 1.0 m).
        let req_right = AcousticFrameRequest {
            time_secs: 0.0,
            sample_rate: 48_000,
            num_samples: 1024,
            listener_pose: Default::default(),
            listener_velocity: [0.0; 3],
            sources: vec![SpatialAudioSource {
                id: "bell".to_owned(),
                position: [2.0, 0.0, 1.0],
                velocity: [0.0, 0.0, 0.0],
                gain: 0.8,
                directivity: 0.2,
                freq_hz: None,
            }],
            transfers: Vec::new(),
            dry_signals: Vec::new(),
        };
        let frame_right = oracle.render_spatial_audio(&req_right, &ctx).unwrap();
        let (l_r, r_r) = channel_rms(&frame_right.interleaved_f32);
        assert!(
            r_r > l_r * 1.5,
            "source at +X must be louder in right ear: L={l_r}, R={r_r}"
        );

        // Rotate listener 180 deg around Y: +X world now lies in listener's -X (left ear).
        let mut req_flipped = req_right.clone();
        req_flipped.listener_pose.rot.w = 0.0;
        req_flipped.listener_pose.rot.x = 0.0;
        req_flipped.listener_pose.rot.y = 1.0;
        req_flipped.listener_pose.rot.z = 0.0;
        let frame_flipped = oracle.render_spatial_audio(&req_flipped, &ctx).unwrap();
        let (l_f, r_f) = channel_rms(&frame_flipped.interleaved_f32);
        assert!(
            l_f > r_f * 1.5,
            "180-deg listener rotation must flip dominance to left ear: L={l_f}, R={r_f}"
        );

        // Move source 5x farther away: total stereo energy must strictly attenuate.
        let mut req_far = req_right;
        req_far.sources[0].position = [10.0, 0.0, 5.0];
        let frame_far = oracle.render_spatial_audio(&req_far, &ctx).unwrap();
        let (l_far, r_far) = channel_rms(&frame_far.interleaved_f32);
        assert!(l_far + r_far < (l_r + r_r) * 0.25);

        // Cooperative cancellation must return Cancelled immediately.
        ctx.request_cancel();
        assert!(matches!(
            oracle.render_spatial_audio(&req_far, &ctx),
            Err(AudioError::Cancelled)
        ));
    }

    #[test]
    fn spatial_oracle_applies_bvh_wall_occlusion_and_spatializes_arbitrary_dry_signals() {
        let oracle = SpatialFoleyAudioOracle::new().with_source_freq("siren", 600.0);
        let ctx = AudioContext::default();

        // Concrete wall at z = 0 between emitter (z = -2) and listener (z = +2).
        let wall_pos = vec![
            [-4.0, -4.0, 0.0],
            [4.0, -4.0, 0.0],
            [4.0, 4.0, 0.0],
            [-4.0, 4.0, 0.0],
        ];
        let wall_tris = vec![[0, 1, 2], [0, 2, 3]];
        let wall_normals = vec![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]];
        let wall_bvh = TriangleBvh::build(&wall_pos, &wall_tris);
        let empty_bvh = TriangleBvh::default();

        let emitter = AcousticEmitter::new("siren", [0.0, 0.0, -2.0], [0.0; 3]);
        let listener = AcousticListener::new(Se3::from_translation([0.0, 0.0, 2.0]), [0.0; 3]);

        let clear_transfer =
            solve_acoustic_transfer(&AcousticScene::new(&empty_bvh, &[]), &emitter, &listener);
        let mut wall_scene = AcousticScene::new(&wall_bvh, &wall_normals);
        wall_scene.default_material = AcousticMaterial::CONCRETE;
        let wall_transfer = solve_acoustic_transfer(&wall_scene, &emitter, &listener);

        let base_req = AcousticFrameRequest {
            time_secs: 0.0,
            sample_rate: 48_000,
            num_samples: 2048,
            listener_pose: listener.pose,
            listener_velocity: [0.0; 3],
            sources: vec![SpatialAudioSource {
                id: "siren".to_owned(),
                position: emitter.position,
                velocity: [0.0; 3],
                gain: 1.0,
                directivity: 0.0,
                freq_hz: None,
            }],
            transfers: vec![clear_transfer],
            dry_signals: Vec::new(),
        };
        let mut occ_req = base_req.clone();
        occ_req.transfers = vec![wall_transfer];

        let clear_frame = oracle.render_spatial_audio(&base_req, &ctx).unwrap();
        let occ_frame = oracle.render_spatial_audio(&occ_req, &ctx).unwrap();
        let (cl, cr) = channel_rms(&clear_frame.interleaved_f32);
        let (ol, or) = channel_rms(&occ_frame.interleaved_f32);
        assert!(
            ol + or < (cl + cr) * 0.35,
            "BVH concrete wall must attenuate spatial oracle output: clear={} occ={}",
            cl + cr,
            ol + or
        );

        // Arbitrary dry signal (e.g. from Layer-1 synth/riser/CLAP) spatializes cleanly.
        let dry: Vec<f32> = (0..4096)
            .map(|i| (TAU * 880.0 * i as f64 / 48_000.0).sin() as f32)
            .collect();
        let mut dry_req = base_req;
        dry_req.num_samples = 4096;
        dry_req.dry_signals = vec![dry];
        let dry_frame = oracle.render_spatial_audio(&dry_req, &ctx).unwrap();
        let (dl, dr) = channel_rms(&dry_frame.interleaved_f32);
        assert!(dl + dr > 0.05, "arbitrary dry signal must render audibly");
    }
}
