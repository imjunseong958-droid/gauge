//! Gauge media engine facade: media, compositor, world, render, recipe, and 4D solvers.
//!
//! Each subsystem lives in its own focused crate under `crates/engine/`
//! (`gauge-media`, `gauge-decode`, `gauge-world`, `gauge-compose`, `gauge-render`,
//! `gauge-recipe`, `gauge-solve`), alongside compute crates (`gauge-sim`, `gauge-geode`, `gauge-audio`),
//! and is re-exported here for a single coherent API. (Live hardware audio/video playback
//! stays in `gauge-playback` so headless CLI/MCP builds never pull audio drivers.)

pub use gauge_audio as audio;
pub use gauge_compose as compose;
pub use gauge_media::{error, media, process};
pub use gauge_recipe as recipe;
pub use gauge_render as render;
pub use gauge_world as world;
pub mod analysis;

pub use analysis::loudness::{measure_file, measure_program, Loudness};
pub use analysis::qc::{picture_qc, PictureCheck, PictureQc, QcRange};
pub use analysis::transcription::{
    cached_transcripts, extract_audio_clip_cached, listen_cached, parse_whisper_json,
    transcribe_cached, transcription_available, AudioClipResult, TimeRange, Transcript,
    TranscriptCue, TranscriptWord, TranscriptionBackend, TranscriptionOptions,
    TranscriptionProgress, TranscriptionResult, TranscriptionStage, MAX_LISTEN_RANGE_SECONDS,
    MAX_TRANSCRIPTION_RANGE_SECONDS, TRANSCRIPTION_SAMPLE_RATE, TRANSCRIPTION_SCHEMA_VERSION,
};
pub use analysis::unheard::{unheard_speech, Unheard};
pub use error::{EngineError, Result};
pub use media::index::{
    bright_frames, cached_media_index, cached_media_sound, media_index, small_grey_frames,
    MediaIndex, Peak, Tempo,
};
pub use media::probe::{
    cached_exact_frames, create_contact_sheet, create_labelled_contact_sheet, detect_scenes,
    extract_exact_frames, extract_frames, info, media_info, parse_scene_times, parse_silencedetect,
    FrameGrab, FrameGrabSet, MediaInfo, ProbeInfo, SceneRange, SilenceRange,
};
pub use media::proxy::{
    cached_proxy, create_proxy_cache_key, make_proxy, proxy_ffmpeg_args, PROXY_WIDTH,
};
pub use process::resources::{budget, budget_for_cpus, HardwareEncodePolicy, ResourceBudget};
pub use process::sidecar::CancellationToken;
pub use render::encoder::{
    encoder_args, parse_encoder_capabilities, select_video_encoder, EncoderCapabilities,
    EncoderCapability, EncoderSelection, HardwareEncoderFamily, SelectEncoderOptions, VideoCodec,
};

pub use gauge_gpu::optical::{
    load_optical_residual_override, optical_residual, optical_residual_digest_u64,
    optical_residual_manifest, resolve_optical_residual, OpticalBackendKind, OpticalMode,
    OpticalOracleDescriptor, OpticalOracleManifest,
};

/// Locate the default GEODE `.gmdl` capsule (`GAUGE_GEODE_GMDL` or `~/.gauge/models/geode*.gmdl`).
pub fn resolve_default_geode_gmdl() -> Option<std::path::PathBuf> {
    gauge_geode::resolve_default_geode_gmdl()
}

/// Locate the default GLINT `.gmdl` capsule (`GAUGE_GLINT_GMDL` or `~/.gauge/models/glint*.gmdl`).
pub fn resolve_default_glint_gmdl() -> Option<std::path::PathBuf> {
    gauge_glint::resolve_default_glint_gmdl()
}

/// Snapshot manifest of the process-wide installed physics accelerator (`ZeroModel` or GEODE 0006).
pub fn physics_accelerator_manifest() -> gauge_sim::accel::SolverManifest {
    gauge_sim::accel::physics_accelerator_manifest()
}

/// RAII guard restoring the prior process-wide physics accelerator override on drop.
pub struct GeodeOverrideGuard {
    _inner: gauge_sim::accel::PhysicsAcceleratorOverrideGuard,
}

/// Resolve a `--geode` mode string (`auto`, `off`/`0`/`none`/`false`, or `.gmdl` path) and install
/// a scoped [`GeodeOverrideGuard`] when overriding the default accelerator.
pub fn apply_physics_accelerator_mode(raw: &str) -> Result<Option<GeodeOverrideGuard>> {
    let mode = OpticalMode::parse_str(raw);
    if let OpticalMode::Path(ref path) = mode
        && !path.is_file()
    {
        return Err(EngineError::msg(format!(
            "capsule not found at {}",
            path.display()
        )));
    }
    match mode {
        OpticalMode::Auto => Ok(None),
        OpticalMode::Off | OpticalMode::Path(_) => {
            let accel = gauge_sim::accel::resolve_physics_accelerator_mode(raw)
                .map_err(EngineError::msg)?;
            Ok(Some(GeodeOverrideGuard {
                _inner: gauge_sim::accel::push_physics_accelerator_override(accel),
            }))
        }
    }
}

/// Register unified GPU simulation (`GpuMpmSession`, Graph-Colored VBD cloth, 3D MAC Fluid),
/// AOV rendering backends, the Tier-1 physics accelerator (`gauge-geode` GEODE 0006 `.gmdl`),
/// and the Tier-2 optical residual oracle (`gauge-glint` GLINT 0003+ `.gmdl`, with
/// `GAUGE_GLINT_GMDL=off` / absent `ZeroModelOpticalResidual` fallback) so every CLI, worker,
/// MCP, editor, and `SimEnv` entry point shares ONE unified 3-tier runtime.
#[expect(
    clippy::disallowed_methods,
    reason = "the one place the engine's backends and accelerators are installed"
)]
pub fn init_unified_backends() {
    gauge_world::backend::register_sim_gpu_backend(gauge_compose::sim_gpu::wgpu_sim_backend());
    gauge_world::backend::register_aov_render_backend(
        gauge_compose::sim_gpu::wgpu_aov_render_backend(),
    );
    gauge_sim::accel::register_physics_accelerator_loader(std::sync::Arc::new(
        gauge_geode::GeodeLoader,
    ));
    gauge_sim::accel::register_physics_accelerator(gauge_geode::init_default_physics_accelerator());
    gauge_gpu::optical::register_optical_residual_loader(std::sync::Arc::new(
        gauge_glint::GlintLoader,
    ));
    gauge_gpu::optical::register_optical_residual(gauge_glint::init_default_optical_residual());
}
