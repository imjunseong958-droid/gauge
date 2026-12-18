//! Kerf media engine facade: media, compositor, world, render, recipe, and 4D solvers.
//!
//! Each subsystem lives in its own focused crate under `crates/engine/`
//! (`kerf-media`, `kerf-decode`, `kerf-world`, `kerf-compose`, `kerf-render`,
//! `kerf-recipe`, `kerf-solve`), alongside core oracle contracts (`kerf-oracle`),
//! and is re-exported here for a single coherent API. (Live hardware audio/video playback
//! stays in `kerf-playback` so headless CLI/MCP builds never pull audio drivers.)

pub use kerf_audio as audio;
pub use kerf_compose as compose;
pub use kerf_media::{error, media, process};
pub use kerf_oracle as oracle;
pub use kerf_recipe as recipe;
pub use kerf_render as render;
pub use kerf_world as world;
pub mod analysis;
pub mod bundle_io;

pub use bundle_io::{load_kpb_extra_pass, KpbExtraLoadOptions, OwnedKpbExtraPass};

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

/// Register unified GPU simulation (`GpuMpmSession`, Graph-Colored VBD cloth, 3D MAC Fluid),
/// AOV rendering backends, and the unified physics (GEODE `.kmdl` + L-BFGS fallback) + 4D spatial
/// audio [`kerf_oracle::OracleRegistry`] so every CLI, worker, MCP, editor, and `SimEnv` entry
/// point shares ONE unified runtime.
#[expect(
    clippy::disallowed_methods,
    reason = "the one place the engine's backends and oracles are installed"
)]
pub fn init_unified_backends() {
    kerf_world::backend::register_sim_gpu_backend(kerf_compose::sim_gpu::wgpu_sim_backend());
    kerf_world::backend::register_aov_render_backend(
        kerf_compose::sim_gpu::wgpu_aov_render_backend(),
    );
    kerf_oracle::register_global_oracle_registry_if_unset(default_oracle_registry);
}

/// Construct the default unified [`kerf_oracle::OracleRegistry`] wired with Plane 1 embedded
/// operators (GEODE `.kmdl` variational capsule when installed under `~/.kerf/models/` or
/// `KERF_GEODE_KMDL`, MG V-cycle preconditioner, and guarded Wave-Packet SGS) plus deterministic
/// L-BFGS fallback and [`kerf_audio::SpatialFoleyAudioOracle`] spatial acoustics.
pub fn default_oracle_registry() -> kerf_oracle::OracleRegistry {
    let mut embedded = kerf_world::backend::default_embedded_registry();
    let lbfgs: std::sync::Arc<dyn kerf_oracle::PhysicsOptimizer> =
        std::sync::Arc::new(kerf_oracle::LbfgsPhysicsOptimizer::default());
    let mut physics = std::sync::Arc::clone(&lbfgs);
    if let Some(kmdl_path) = kerf_compose::resolve_default_geode_kmdl() {
        match kerf_world::backend::load_kmdl_file(&kmdl_path)
            .and_then(|cap| kerf_world::backend::install_kmdl_capsule(&mut embedded, cap))
        {
            Ok(_) => {
                if let Some(slot) = embedded.variational_step.clone() {
                    physics = std::sync::Arc::new(kerf_oracle::GuardedVariationalDriver::new(
                        slot, None, lbfgs,
                    ));
                }
            }
            Err(err) => {
                eprintln!(
                    "[kerf-oracle] failed to load GEODE capsule `{}` ({err}); using analytical L-BFGS fallback",
                    kmdl_path.display()
                );
            }
        }
    }
    kerf_oracle::OracleRegistry::zero_model()
        .with_embedded(embedded)
        .with_physics(physics)
        .with_audio(std::sync::Arc::new(
            kerf_audio::SpatialFoleyAudioOracle::new(),
        ))
}
