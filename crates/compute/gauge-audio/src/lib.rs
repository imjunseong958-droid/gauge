//! 48 kHz Layer-E Editorial Audio Mixer, Bus Graph, PDC, Mastering FX & PCM I/O (`gauge-audio`).
//!
//! All physical acoustics (5-Atom Exterior-GENERIC sound physics, DEC modal compilers,
//! 3-Band Hybrid Room Acoustics, Flicks-exact Multirate Dirac coupling, and real-body foley)
//! live in [`gauge_sim::acoustics`] (Layer P); this crate is Gauge's pure Layer-E editorial and
//! mastering mixer ([`Program`] / [`Mixer`]), perceptual ERB analysis ([`atlas`]), spatial
//! adapter ([`spatial`]), 5-Atom studio/analysis runner ([`studio`]), and 16-bit PCM WAV I/O
//! (`source`).

pub mod atlas;
pub mod atomic;
mod curve;
mod fx;
mod mixer;
mod program;
mod source;
pub mod spatial;
mod stretch;
pub mod studio;

pub use atlas::{
    build_audio_contact_sheet, erb_w1_slices, extract_fingerprint, AcousticFingerprint,
    AudioContactSheet, AuditionCandidate, ContactSheetSlotManifest,
};
pub use atomic::{
    render_atomic_graph, synthesize_atomic_foley_spatial, AtomicGraphSpec, CompiledAtomicGraph,
};
pub use fx::KWeighting;
pub use gauge_sim::acoustics::foley;
pub use gauge_sim::acoustics::{
    encode_wav_stereo_48k, synthesize_custom_modal_foley, synthesize_foley,
    synthesize_foley_spatial, warp_foley_events, AcousticFrame, AcousticFrameRequest,
    AtomicSpatialAudioOracle, AudioBackendKind, AudioContext, AudioDescriptor, AudioError,
    AudioOracle, AudioResult, ColliderAcousticBody, CustomModalImpact, FoleyEvent, FoleyListener,
    ModalMaterial, ModalMode, SpatialAudioSource, SpatialFoleyAudioOracle,
};
pub use mixer::Mixer;
pub use program::{PhysicsFoleyProvider, PlanError, Program, WorldAudioProvider};
pub use source::{
    decode_wav_pcm16_stereo, decode_wav_pcm16_stereo_48k, read_wav_pcm16_stereo_48k,
    resample_stereo_to_48k, Decoded, Library, Reader,
};
pub use spatial::{
    AcousticTransferNode, AcousticTransferProvider, SpatialStage, SpatialTransferConfig,
};
pub use studio::{run_studio_request, AcousticWallSpec, AudioStudioRequest, SpatialRoomSpec};

use gauge_model::time::FLICKS_PER_SECOND;
use gauge_model::Time;

/// The rate everything is mixed at.
pub const RATE: u32 = gauge_sim::acoustics::AUDIO_RATE;

/// The mix is stereo, interleaved.
pub const CHANNELS: usize = gauge_sim::acoustics::AUDIO_CHANNELS;

/// How often, in samples, effect parameters are read again. Counted from the start of the
/// sequence (or clip) they are keyed to, so a block may start anywhere.
pub const CONTROL: i64 = gauge_sim::acoustics::AUDIO_CONTROL;

/// Flicks in a sample at [`RATE`]: a whole number.
pub const FLICKS_PER_SAMPLE: i64 = FLICKS_PER_SECOND / RATE as i64;

/// The sample at [`RATE`] a time falls on, rounded to the nearest.
pub fn sample_of(time: Time) -> i64 {
    gauge_sim::acoustics::audio_sample_of(time)
}

/// The time sample `sample` at [`RATE`] starts at.
pub fn time_of(sample: i64) -> Time {
    Time::from_flicks(sample * FLICKS_PER_SAMPLE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_model::Rate;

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
