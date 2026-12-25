//! Unified 4D Spatial Acoustics Oracle ([`AudioOracle`], [`AtomicSpatialAudioOracle`])
//! backed by 5-Atom Exterior-GENERIC modal resonators and [`AcousticTransferNode`]
//! (replacing the legacy 4-partial sine-bank `SpatialFoleyAudioOracle`).

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use gauge_geom::acoustics::{
    solve_retarded_direct_path, AcousticEmitter, AcousticListener, AcousticTransfer,
    LateReverbEstimate, SPEED_OF_SOUND_MPS,
};
use gauge_geom::lie::Se3;
use serde::{Deserialize, Serialize};

use super::atoms::Port;
use super::compiler::AtomicNetwork;
use super::modal::ModalField;
use super::spatial_transfer::{AcousticTransferNode, SpatialTransferConfig};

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

/// A sound-emitting 4D scene entity positioned in Gauge world coordinates.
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

/// Deterministic 5-Atom 4D spatial acoustics renderer coupling [`SpatialAudioSource`] kinematics
/// and 3-Band BVH/ARC/Coupled-Room [`AcousticTransfer`] packets to the listener's `Se3` frame.
#[derive(Clone, Debug)]
pub struct AtomicSpatialAudioOracle {
    pub distance_rolloff: f64,
    pub source_frequencies: BTreeMap<String, f64>,
    pub enable_itd: bool,
}

/// Backwards-compatible alias replacing the deleted legacy 4-partial sine `SpatialFoleyAudioOracle`.
pub type SpatialFoleyAudioOracle = AtomicSpatialAudioOracle;

impl Default for AtomicSpatialAudioOracle {
    fn default() -> Self {
        Self {
            distance_rolloff: 0.35,
            source_frequencies: BTreeMap::new(),
            enable_itd: true,
        }
    }
}

impl AtomicSpatialAudioOracle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_source_freq(mut self, source_id: impl Into<String>, freq_hz: f64) -> Self {
        self.source_frequencies
            .insert(source_id.into(), freq_hz.clamp(20.0, 12_000.0));
        self
    }

    fn base_freq_for(&self, id: &str) -> f64 {
        if let Some(&hz) = self.source_frequencies.get(id) {
            return hz;
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in id.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        140.0 + ((h % 480) as f64)
    }

    /// Build a phase-continuous 5-Atom [`AtomicNetwork`] + lossless [`ModalField`] carrier
    /// initialized at exact time `t0` (replacing ad-hoc sine sums with symplectic modal integration).
    fn build_modal_carrier(f0: f64, sr: f64, t0: f64) -> AtomicNetwork {
        const RATIOS: [(f64, f64); 4] = [(1.0, 0.52), (2.41, 0.24), (4.18, 0.14), (6.73, 0.10)];
        let nyquist = 0.45 * sr;
        let (mut omega, mut sigma, mut phi, mut readout) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut q0, mut v0) = (Vec::new(), Vec::new());
        for (ratio, amp) in RATIOS {
            let f = f0 * ratio;
            if f < nyquist {
                let w = TAU * f;
                omega.push(w);
                sigma.push(0.0);
                phi.push(0.0);
                readout.push(amp);
                let (s, c) = (w * t0).sin_cos();
                q0.push(s / w);
                v0.push(c);
            }
        }
        let mut net = AtomicNetwork::new(2, 1);
        let mut modal = ModalField::new(
            omega,
            sigma,
            Vec::new(),
            vec![(Port::grounded(1), phi)],
            readout,
        );
        modal.q = q0;
        modal.v = v0;
        net.add_modal(modal);
        net.compile();
        net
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

impl AudioOracle for AtomicSpatialAudioOracle {
    fn descriptor(&self) -> AudioDescriptor {
        AudioDescriptor {
            id: "gauge.sim.acoustics.spatial_4d".to_owned(),
            name: "Gauge 5-Atom Exterior-GENERIC 4D Spatial Acoustics Renderer".to_owned(),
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
        let dt = 1.0 / sr_f;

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
                let prefix = dry.len().saturating_sub(req.num_samples);
                if prefix > 0 {
                    for &s in &dry[..prefix] {
                        let _ = node.process_sample(s);
                    }
                } else if transfer.direct.delay_sec * sr_f >= (req.num_samples as f64) * 0.75 {
                    let mut shifted = transfer.clone();
                    let t0 = shifted.direct.delay_sec;
                    shifted.direct.delay_sec = 0.0;
                    for r in &mut shifted.early_reflections {
                        r.delay_sec = (r.delay_sec - t0).max(0.0);
                    }
                    node.reset();
                    node.set_transfer(&shifted);
                }
                for (i, &s) in dry[prefix..].iter().take(req.num_samples).enumerate() {
                    let [l, r] = node.process_sample(s);
                    out[i * 2] += l;
                    out[i * 2 + 1] += r;
                }
            } else {
                let f0 = src
                    .freq_hz
                    .filter(|f| f.is_finite() && *f > 20.0)
                    .unwrap_or_else(|| self.base_freq_for(&src.id));
                let prefill = node.required_prefill_samples().min((sr_f * 0.5) as usize);
                let t_start = req.time_secs - (prefill as f64) * dt;
                let mut carrier = Self::build_modal_carrier(f0, sr_f, t_start);
                for _ in 0..prefill {
                    carrier.step_sub(dt);
                    let s = carrier.last_modal_out.first().copied().unwrap_or(0.0) as f32;
                    let _ = node.process_sample(s);
                }
                for i in 0..req.num_samples {
                    carrier.step_sub(dt);
                    let s = carrier.last_modal_out.first().copied().unwrap_or(0.0) as f32;
                    let [l, r] = node.process_sample(s);
                    out[i * 2] += l;
                    out[i * 2 + 1] += r;
                }
            }
        }

        Ok(AcousticFrame {
            sample_rate: req.sample_rate,
            channels,
            interleaved_f32: out,
            source: self.descriptor(),
        })
    }
}
