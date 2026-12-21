//! A program's sound, mixed in Rust: what playback plays, a render writes, and audio-reactive
//! pictures read, so that the three hear the same.
//!
//! A [`Program`] is a sequence's sound as the model says it: every clip heard with its gain,
//! pan, effects, crossfades, and speed, the nested sequences it holds, and its buses. A
//! [`Mixer`] plays it block by block from any sample on, stereo at [`RATE`], reading media's
//! sound through a [`Library`] the caller gives (decoding is not this crate's).
//!
//! - **Exact envelopes.** Gain, pan, and every effect parameter are read from the model's own
//!   curves ([`kerf_model::Param::value_at`]) at the time of each sample, keyframes, eases,
//!   bezier curves, and expressions alike. Effect parameters are read every [`CONTROL`]
//!   samples, counted from the program's start.
//! - **Chunk-size invariance.** A mixer cut into blocks of any size plays the same samples as
//!   one that plays them in one pass: every piece of state (filters, detectors, delay lines,
//!   the grains of a speed change, a nested sequence's own mixer) is held explicitly and moves
//!   one sample at a time, and nothing depends on where a block starts.
//! - **Buses hear their sum.** A bus, in a program or in a nested sequence, runs its effects on
//!   the sum of what feeds it, so a compressor on a bus is one compressor on the submix, not
//!   one on each clip. A nested sequence is mixed whole, buses and all, and that mix plays as a
//!   clip's sound does, at its clip's speed.
//! - **Delay compensated.** An effect that looks ahead (the limiter, the denoiser) says how far,
//!   and what holds it is read that far ahead, so nothing it outputs is late.

pub mod atlas;
pub mod atlas_db;
mod curve;
pub mod daw;
pub mod foley;
mod fx;
pub mod midi;
mod mixer;
pub mod plugin;
pub mod plugin_bridge;
mod program;
pub mod sfx;
mod source;
pub mod spatial;
pub mod spatial_oracle;
mod stretch;
pub mod studio;
pub mod synth;

pub use atlas::{
    apply_stiff_macros, build_audio_contact_sheet, erb_w1_slices, extract_fingerprint,
    extract_stiff_macros, multi_condition_probe_midi, probe_fx_operator, refine_query_by_choice,
    refine_query_cutting_plane, search_atlas, AcousticFingerprint, AtlasSearchHit,
    AtlasSearchQuery, AudioContactSheet, AuditionCandidate, ContactSheetSlotManifest,
    DiscreteStratumGate, FxOperatorCard, PreferenceConstraint, PreferencePolytope, SoundAtlasEntry,
    StiffMacroAxis, StiffMacroBasis,
};
pub use atlas_db::{
    build_archetype_clusters, cluster_members, ArchetypeCluster, AtlasSyncStats,
    IndexedSoundRecord, SoundAtlasIndex,
};
pub use daw::{
    daw_project_to_kerf_project, load_daw_plugin, render_daw_project, BusSend, DawBus,
    DawMixResult, DawProject, DawTrack, DawTrackSource, PlacedMidiClip, PreparedPluginInstance,
    PreparedPluginPool, TrackMixSummary,
};
pub use foley::{
    encode_wav_stereo_48k, synthesize_custom_modal_foley, synthesize_foley,
    synthesize_foley_spatial, warp_foley_events, CustomModalImpact, FoleyEvent, FoleyListener,
    ModalMaterial, ModalMode,
};
pub use fx::KWeighting;
pub use midi::{
    decode_smf, decode_smf_tracks, encode_smf, midi_pitch_f64_to_hz, midi_pitch_to_hz,
    sort_scheduled_events, MidiAftertouch, MidiCC, MidiClip, MidiNote, MidiNoteExpression,
    MidiParamAutomation, MidiPitchBend, MidiProgramChange, ScheduledMidiEvent, ScheduledMidiKind,
    TempoChange, TempoMap,
};
pub use mixer::Mixer;
pub use plugin::{
    builtin_plugin_descriptors, instantiate_builtin, process_fx_chunked, render_midi_clip,
    render_scheduled_events, scan_plugin_ecosystem, system_plugin_dirs, DiscoveredAsset,
    EcosystemScanReport, KerfPatch, PluginDescriptor, PluginFormat, PluginInstance, PluginKind,
    PluginMidiEvent, PluginParamInfo, PluginPresetMeta, RemoteControlPage,
    DEFAULT_PLUGIN_BLOCK_FRAMES,
};
pub use plugin_bridge::{
    discover_plugin_presets, resolve_plugin_host_cmd, PluginWorkerPool, PooledPluginInstance,
    SubprocessPluginBridge, PLUGIN_HOST_ENV,
};
pub use program::{PhysicsFoleyProvider, PlanError, Program};
pub use sfx::{
    decode_wav_pcm16_stereo, decode_wav_pcm16_stereo_48k, resample_stereo_to_48k, synthesize_sfx,
    SfxEvent,
};
pub use source::{Decoded, Library, Reader};
pub use spatial::{
    AcousticTransferNode, AcousticTransferProvider, SpatialStage, SpatialTransferConfig,
};
pub use spatial_oracle::{
    AcousticFrame, AcousticFrameRequest, AudioBackendKind, AudioContext, AudioDescriptor,
    AudioError, AudioOracle, AudioResult, SpatialAudioSource, SpatialFoleyAudioOracle,
};
pub use studio::{
    run_studio_request, AcousticWallSpec, AudioStudioRequest, ContactSheetCandidateSpec,
    FxStageSpec,
};

use kerf_model::time::FLICKS_PER_SECOND;
use kerf_model::Time;

/// The rate everything is mixed at.
pub const RATE: u32 = 48_000;

/// The mix is stereo, interleaved.
pub const CHANNELS: usize = 2;

/// How often, in samples, effect parameters are read again. Counted from the start of the
/// sequence (or clip) they are keyed to, so a block may start anywhere.
pub const CONTROL: i64 = 32;

/// Flicks in a sample at [`RATE`]: a whole number.
pub const FLICKS_PER_SAMPLE: i64 = FLICKS_PER_SECOND / RATE as i64;

/// The sample at [`RATE`] a time falls on, rounded to the nearest.
pub fn sample_of(time: Time) -> i64 {
    let flicks = i128::from(time.flicks()) * i128::from(RATE);
    let per = i128::from(FLICKS_PER_SECOND);
    ((flicks + per / 2).div_euclid(per)) as i64
}

/// The time sample `sample` at [`RATE`] starts at.
pub fn time_of(sample: i64) -> Time {
    Time::from_flicks(sample * FLICKS_PER_SAMPLE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_model::Rate;

    #[test]
    fn a_time_falls_on_its_nearest_sample() {
        assert_eq!(sample_of(Rate::FPS_23_976.time_of(1)), 2002);
        assert_eq!(sample_of(Rate::FPS_24.time_of(24)), 48_000);
        assert_eq!(
            time_of(sample_of(Rate::FPS_24.time_of(7))),
            Rate::FPS_24.time_of(7)
        );
    }
}
