//! Future 4D spatial audio / acoustic wavefield oracle contract coupled to listener `Se3`.

use crate::{OracleBackendKind, OracleContext, OracleDescriptor, OracleError, OracleResult};
use kerf_geom::acoustics::AcousticTransfer;
use kerf_geom::lie::Se3;
use serde::{Deserialize, Serialize};

/// A sound-emitting 4D scene entity positioned in Kerf world coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpatialAudioSource {
    pub id: String,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub gain: f32,
    pub directivity: f32,
    /// Optional fundamental frequency (Hz) for zero-model deterministic synthesis when no dry PCM
    /// buffer is attached for this source.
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
    /// Listener linear velocity in world coordinates (m/s) for exact acoustic Doppler.
    #[serde(default)]
    pub listener_velocity: [f64; 3],
    pub sources: Vec<SpatialAudioSource>,
    /// Optional BVH-solved 4D [`AcousticTransfer`] packets (indexed aligned with `sources` or
    /// matched by `emitter_id`). When empty, free-field retarded-cone transfer is derived on the
    /// fly from `sources` and `listener_pose`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub transfers: Vec<AcousticTransfer>,
    /// Optional mono dry source PCM signals (one `Vec<f32>` per source, at `sample_rate`) to
    /// spatialize through `transfers` instead of synthesizing a fallback modal excitation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dry_signals: Vec<Vec<f32>>,
}

/// Rendered interleaved PCM float32 audio block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcousticFrame {
    pub sample_rate: u32,
    pub channels: u16,
    pub interleaved_f32: Vec<f32>,
    pub source: OracleDescriptor,
}

/// Pluggable 4D spatial acoustics / neural audio renderer.
pub trait AudioOracle: Send + Sync {
    fn descriptor(&self) -> OracleDescriptor;

    /// Returns `true` only for the silent no-op stub (`SilentAudioOracle`), letting callers
    /// substitute an audible analytical spatial acoustics renderer without matching descriptor IDs.
    fn is_silent_stub(&self) -> bool {
        false
    }

    fn render_spatial_audio(
        &self,
        req: &AcousticFrameRequest,
        ctx: &OracleContext,
    ) -> OracleResult<AcousticFrame>;
}

/// Zero-model deterministic silent stereo audio oracle.
#[derive(Clone, Copy, Debug, Default)]
pub struct SilentAudioOracle;

impl AudioOracle for SilentAudioOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: "kerf.zero_model.silent_audio".to_owned(),
            name: "Silent Zero-Model Spatial Audio".to_owned(),
            kind: OracleBackendKind::ZeroModel,
            deterministic: true,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn is_silent_stub(&self) -> bool {
        true
    }

    fn render_spatial_audio(
        &self,
        req: &AcousticFrameRequest,
        ctx: &OracleContext,
    ) -> OracleResult<AcousticFrame> {
        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        let channels: u16 = 2;
        let len = req
            .num_samples
            .checked_mul(usize::from(channels))
            .ok_or_else(|| OracleError::InvalidInput("audio buffer length overflow".to_owned()))?;
        Ok(AcousticFrame {
            sample_rate: req.sample_rate,
            channels,
            interleaved_f32: vec![0.0; len],
            source: self.descriptor(),
        })
    }
}

/// How an external generative music model is used inside Kerf's unified audio pipeline.
///
/// External music models are opt-in oracles — never a forced replacement for vintage VST3/CLAP
/// instruments or sample libraries:
/// - [`Self::TimbreQuery`]: synthesize a short (2–4 s) target audio clip used purely as an
///   acoustic query vector to reverse-search the user's local vintage plugins, `.kerfpatch`
///   vault, and sample libraries.
/// - [`Self::ArrangementSketch`]: generate a rough musical sketch for stem/MIDI extraction and
///   re-orchestration through the user's own instruments and effects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MusicSketchRole {
    #[default]
    TimbreQuery,
    ArrangementSketch,
}

/// Request to an external generative music oracle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MusicSketchRequest {
    /// Model name (as configured in `generation.json` or the oracle's catalog).
    pub model: String,
    /// Natural-language musical/timbral description.
    pub prompt: String,
    /// Optional exclusion description (e.g. "no drums, not harsh, not bright").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// Target tempo in beats per minute, if rhythmic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bpm: Option<f64>,
    /// Optional musical key/scale label (e.g. `"F minor"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Requested clip length in seconds (clamped/validated by the oracle).
    pub duration_secs: f64,
    /// Whether this generation serves as a short acoustic search query or a fuller sketch.
    #[serde(default)]
    pub role: MusicSketchRole,
    /// Optional local reference audio path for style/timbre conditioning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_audio_path: Option<String>,
    /// Optional output file path for file-producing backends.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_path: Option<String>,
}

/// Rendered audio or artifact returned by a [`MusicSketchOracle`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MusicSketchResponse {
    pub sample_rate: u32,
    pub channels: u16,
    /// Optional in-memory interleaved PCM float32 samples (`[-1, 1]`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interleaved_f32: Vec<f32>,
    /// Optional path to the written audio artifact (e.g. `.wav`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_path: Option<String>,
    pub role: MusicSketchRole,
    pub source: OracleDescriptor,
}

/// Pluggable external music generation oracle (Audio-as-Query / Sketch Oracle).
///
/// Mirrors [`crate::RenderOracle`]: external audio/music generation models plug in here
/// without pulling HTTP or model SDK code into the core engine.
pub trait MusicSketchOracle: Send + Sync {
    fn descriptor(&self) -> OracleDescriptor;

    fn generate_sketch(
        &self,
        req: &MusicSketchRequest,
        ctx: &OracleContext,
    ) -> OracleResult<MusicSketchResponse>;
}

/// Adapts any [`kerf_generate_api::Generator`] (e.g. `kerf-generate`'s providers configured in
/// `generation.json`) into a [`MusicSketchOracle`] usable inside [`crate::OracleRegistry`].
#[cfg(feature = "render")]
pub struct GeneratorMusicOracle<G> {
    id: String,
    name: String,
    kind: OracleBackendKind,
    generator: G,
}

#[cfg(feature = "render")]
impl<G> GeneratorMusicOracle<G> {
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        kind: OracleBackendKind,
        generator: G,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            kind,
            generator,
        }
    }

    pub fn inner(&self) -> &G {
        &self.generator
    }
}

#[cfg(feature = "render")]
impl<G: kerf_generate_api::Generator + Send + Sync> MusicSketchOracle for GeneratorMusicOracle<G> {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: self.id.clone(),
            name: self.name.clone(),
            kind: self.kind,
            deterministic: false,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn generate_sketch(
        &self,
        req: &MusicSketchRequest,
        ctx: &OracleContext,
    ) -> OracleResult<MusicSketchResponse> {
        use kerf_generate_api::{GenerateError, GenerateRequest, Generation, REQUEST_VERSION};
        use kerf_sidecar::CancellationToken;
        use std::collections::BTreeMap;
        use std::sync::Arc;

        if ctx.is_cancelled() {
            return Err(OracleError::Cancelled);
        }
        if !req.duration_secs.is_finite() || req.duration_secs <= 0.0 {
            return Err(OracleError::InvalidInput(
                "duration_secs must be finite and positive".to_owned(),
            ));
        }

        let work_dir = ctx.work_dir.clone().unwrap_or_else(std::env::temp_dir);
        let out_path = req.output_path.clone().unwrap_or_else(|| {
            work_dir
                .join(format!("kerf-music-sketch-{}.wav", ctx.seed))
                .to_string_lossy()
                .into_owned()
        });
        let request_file = work_dir.join(kerf_generate_api::REQUEST_FILE);

        let mut more = BTreeMap::new();
        more.insert(
            "role".to_owned(),
            match req.role {
                MusicSketchRole::TimbreQuery => "timbre_query".to_owned(),
                MusicSketchRole::ArrangementSketch => "arrangement_sketch".to_owned(),
            },
        );
        if let Some(neg) = &req.negative_prompt {
            more.insert("negative_prompt".to_owned(), neg.clone());
        }
        if let Some(bpm) = req.bpm {
            more.insert("bpm".to_owned(), format!("{bpm:.3}"));
        }
        if let Some(key) = &req.key {
            more.insert("key".to_owned(), key.clone());
        }

        let gen_req = GenerateRequest {
            version: REQUEST_VERSION,
            model: req.model.clone(),
            prompt: req.prompt.clone(),
            guide: None,
            guides: Vec::new(),
            first: None,
            last: None,
            references: req.reference_audio_path.clone().into_iter().collect(),
            seconds: Some(req.duration_secs),
            size: None,
            seed: Some(ctx.seed),
            signals: Vec::new(),
            moves: Vec::new(),
            regions: Vec::new(),
            more,
            out: out_path.clone(),
            from: None,
        };

        let token = CancellationToken::from_flag(Arc::clone(&ctx.cancel));
        let generation = Generation {
            request: &gen_req,
            file: request_file.as_path(),
            directory: work_dir.as_path(),
            cancellation: &token,
        };
        let mut on_line = |_line: &str| {};
        self.generator
            .generate(&generation, &mut on_line)
            .map_err(|err| match err {
                GenerateError::Cancelled => OracleError::Cancelled,
                GenerateError::NoModel { .. } => OracleError::Unavailable(err.to_string()),
                other => OracleError::Backend(other.to_string()),
            })?;

        Ok(MusicSketchResponse {
            sample_rate: 48_000,
            channels: 2,
            interleaved_f32: Vec::new(),
            audio_path: Some(out_path),
            role: req.role,
            source: self.descriptor(),
        })
    }
}
