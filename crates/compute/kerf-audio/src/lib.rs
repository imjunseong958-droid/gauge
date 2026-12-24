//! 48 kHz Layer-E Editorial Audio Mixer, Bus Graph, PDC, Mastering FX & PCM I/O (`kerf-audio`).
//!
//! All physical acoustics (5-Atom Exterior-GENERIC sound physics, DEC modal compilers,
//! 3-Band Hybrid Room Acoustics, Flicks-exact Multirate Dirac coupling, and real-body foley)
//! live in [`kerf_sim::acoustics`] (Layer P); this crate is Kerf's Layer-E editorial/mastering
//! mixer ([`Program`] / [`Mixer`]), perceptual ERB analysis ([`atlas`]), spatial adapter
//! ([`spatial`]), and 16-bit PCM WAV I/O (`source`). Legacy MIDI/DAW/synth/SFX modules (`daw`,
//! `studio`, `synth`, `sfx`) are deprecated in favor of Post-DAW `World` physics entities and
//! `ControlAnnotation` streams.

#![expect(
    deprecated,
    reason = "legacy Post-DAW deprecation shim for internal audio.synth/audio.sfx/audio.analog_fx compatibility"
)]

pub mod atlas;
pub mod atomic;
mod curve;
#[deprecated(
    since = "0.2.0",
    note = "Post-DAW: use World.add_acoustic_body / World.add_circuit / World.annotate in Layer P; kerf-audio is Layer E editorial/mastering + PCM I/O"
)]
pub mod daw;
mod fx;
mod mixer;
mod program;
#[deprecated(
    since = "0.2.0",
    note = "Post-DAW: use World.add_acoustic_body / World.add_circuit / World.annotate in Layer P; kerf-audio is Layer E editorial/mastering + PCM I/O"
)]
pub mod sfx;
mod source;
pub mod spatial;
mod stretch;
#[deprecated(
    since = "0.2.0",
    note = "Post-DAW: use World.add_acoustic_body / World.add_circuit / World.annotate in Layer P; kerf-audio is Layer E editorial/mastering + PCM I/O"
)]
pub mod studio;
#[deprecated(
    since = "0.2.0",
    note = "Post-DAW: use World.add_acoustic_body / World.add_circuit / World.annotate in Layer P; kerf-audio is Layer E editorial/mastering + PCM I/O"
)]
pub mod synth;

pub use atlas::{
    build_audio_contact_sheet, erb_w1_slices, extract_fingerprint, AcousticFingerprint,
    AudioContactSheet, AuditionCandidate, ContactSheetSlotManifest,
};
pub use atomic::{
    render_atomic_graph, synthesize_atomic_foley_spatial, AtomicGraphSpec, CompiledAtomicGraph,
};
#[deprecated(
    since = "0.2.0",
    note = "Post-DAW: use World.add_acoustic_body / World.add_circuit / World.annotate in Layer P; kerf-audio is Layer E editorial/mastering + PCM I/O"
)]
pub use daw::{
    daw_project_to_kerf_project, render_daw_project, BusSend, DawBus, DawFxStage, DawMixResult,
    DawProject, DawTrack, DawTrackSource, PlacedScore, TrackMixSummary,
};
pub use fx::KWeighting;
pub use kerf_sim::acoustics::foley;
pub use kerf_sim::acoustics::{
    encode_wav_stereo_48k, synthesize_custom_modal_foley, synthesize_foley,
    synthesize_foley_spatial, warp_foley_events, AcousticFrame, AcousticFrameRequest,
    AtomicSpatialAudioOracle, AudioBackendKind, AudioContext, AudioDescriptor, AudioError,
    AudioOracle, AudioResult, ColliderAcousticBody, CustomModalImpact, FoleyEvent, FoleyListener,
    ModalMaterial, ModalMode, SpatialAudioSource, SpatialFoleyAudioOracle,
};
pub use mixer::Mixer;
pub use program::{PhysicsFoleyProvider, PlanError, Program};
#[deprecated(
    since = "0.2.0",
    note = "Post-DAW: use World.add_acoustic_body / World.add_circuit / World.annotate in Layer P; kerf-audio is Layer E editorial/mastering + PCM I/O"
)]
pub use sfx::{synthesize_sfx, SfxEvent};
pub use source::{
    decode_wav_pcm16_stereo, decode_wav_pcm16_stereo_48k, read_wav_pcm16_stereo_48k,
    resample_stereo_to_48k, Decoded, Library, Reader,
};
pub use spatial::{
    AcousticTransferNode, AcousticTransferProvider, SpatialStage, SpatialTransferConfig,
};
#[deprecated(
    since = "0.2.0",
    note = "Post-DAW: use World.add_acoustic_body / World.add_circuit / World.annotate in Layer P; kerf-audio is Layer E editorial/mastering + PCM I/O"
)]
pub use studio::{
    run_studio_request, AcousticWallSpec, AudioStudioRequest, AuditionCandidateSpec,
    SpatialRoomSpec,
};
#[deprecated(
    since = "0.2.0",
    note = "Post-DAW: use World.add_acoustic_body / World.add_circuit / World.annotate in Layer P; kerf-audio is Layer E editorial/mastering + PCM I/O"
)]
pub use synth::{TempoChange, TempoMap};

use kerf_model::time::FLICKS_PER_SECOND;
use kerf_model::Time;

/// The rate everything is mixed at.
pub const RATE: u32 = kerf_sim::acoustics::AUDIO_RATE;

/// The mix is stereo, interleaved.
pub const CHANNELS: usize = kerf_sim::acoustics::AUDIO_CHANNELS;

/// How often, in samples, effect parameters are read again. Counted from the start of the
/// sequence (or clip) they are keyed to, so a block may start anywhere.
pub const CONTROL: i64 = kerf_sim::acoustics::AUDIO_CONTROL;

/// Flicks in a sample at [`RATE`]: a whole number.
pub const FLICKS_PER_SAMPLE: i64 = FLICKS_PER_SECOND / RATE as i64;

/// The sample at [`RATE`] a time falls on, rounded to the nearest.
pub fn sample_of(time: Time) -> i64 {
    kerf_sim::acoustics::audio_sample_of(time)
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
