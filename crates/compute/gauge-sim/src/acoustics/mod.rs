//! Unified 5-Atom Exterior-GENERIC Acoustics & 3-Band Hybrid Room Acoustics Kernel
//! (`gauge-sim::acoustics`).
//!
//! Absorbs all physical acoustics into Gauge's single Layer-2 Exterior-GENERIC physics crate:
//! - **5-Atom Acoustic Physics**: `Storage`, `WaveLine` (promoted as `AtomWaveLine`), `ModalField`
//!   (Galerkin eigenbasis reduced mode of `AtomCochainField`), `PortLaw`, `Junction`, ADAA1,
//!   Rayleigh–Kirchhoff + bidirectional Beranek SPR radiation, and symplectic adjoints.
//! - **Unified 3-Band Hybrid Room Acoustics** ([`HybridRoomAcoustics`]): Band 1 3D volumetric DEC
//!   cavity modes (`CellComplex::from_voxel_mask_3d`) + Band 2 BVH/ARC + exact BTM edge diffraction
//!   + Band 3 GEODE 0006 multi-room diffusion PDE feeding ONE canonical [`PassiveOrthogonalFdn`].
//! - **Flicks-Exact Multirate Dirac Coupler** ([`MultirateClock`], [`MultirateDiracPort`]):
//!   integer `Flicks` macro↔micro coupling (`240 Hz ↔ 48 kHz`, `N_sub = 200`, zero float drift,
//!   `|ΔE_mech + ΔE_acoust + ΔU_port + D - W_ext| < 1e-10`).

mod adaa;
mod adjoint;
mod atoms;
mod compiler;
mod dec;
mod dsp;
mod fdn;
pub mod foley;
mod foley_bodies;
mod modal;
pub(crate) mod multirate;
mod oracle;
mod radiation;
mod radiation_spr;
mod recipes;
mod room;
mod runtime;
mod solver;
mod spatial_transfer;
mod spec;
mod vocal;

use gauge_spacetime::time::FLICKS_PER_SECOND;

/// Canonical audio sample rate (Hz) shared across `gauge-sim::acoustics` and `gauge-audio`.
pub const AUDIO_RATE: u32 = 48_000;
/// Canonical stereo channel count.
pub const AUDIO_CHANNELS: usize = 2;
/// Control-rate update period in samples.
pub const AUDIO_CONTROL: i64 = 32;
/// Exact integer flicks per 48 kHz audio sample (`14_700`).
pub const FLICKS_PER_AUDIO_SAMPLE: i64 = FLICKS_PER_SECOND / AUDIO_RATE as i64;

pub use adaa::{
    eval_ramp_conductance_adaa, eval_tanh_adaa1_sym, inv_langevin, langevin_and_deriv, log_cosh,
    magnetic_psi_an, GibbsMagneticCore,
};
pub use adjoint::{
    build_2d_tf_cost_matrix, debiased_sinkhorn_divergence_and_grad, smooth_erb_w1_loss_and_grad,
    AdjointStepRecord, InversePlateLuthier, InversePlateResult, SymplecticAdjointGrad,
    SymplecticAdjointParams, SymplecticModalAdjoint,
};
pub use atoms::{
    Junction, Port, PortLaw, PortLawKind, Storage, StorageKind, TaperedSpec, WaveLine,
};
pub use compiler::{AtomicNetwork, CompilerStats};
pub use dec::{
    build_circular_membrane_modes, build_cymbal_mesh, build_rectangular_plate_mesh,
    build_twisted_sculpture_mesh, compile_cochain_to_modal, compile_dec_mesh_to_modal,
    compile_tet_mesh_to_modal, CircularMembraneModes, CircularMembraneSpec, DecCompileSpec,
    DecModalData,
};
pub use dsp::{
    read_cubic, FractionalDelayLine, OnePoleTpt, OuDrift, Oversampler4x, PinkNoise, Rng,
    TptButterworth2,
};
pub use fdn::{householder8, PassiveOrthogonalFdn, RmtDiffuseSpec, RmtDiffuseTail};
pub use foley::{
    audio_sample_of, collider_body_from_rigid, collider_body_from_surface, encode_wav_stereo_48k,
    listener_to_acoustic, spatial_gains, synthesize_atomic_foley_from_bodies,
    synthesize_atomic_foley_spatial, synthesize_custom_modal_foley, synthesize_foley,
    synthesize_foley_spatial, synthesize_foley_with_transfers, warp_foley_events,
    ColliderAcousticBody, CustomModalImpact, FoleyEvent, FoleyListener, ModalMaterial, ModalMode,
};
pub use foley_bodies::{break_events_to_foley, contact_patches_to_foley, multiphysics_to_foley};
pub use modal::{AiryChannel, ModalField, PseudospectralQav};
pub use multirate::{
    clamp_spurious_port_waves, clamp_spurious_port_waves_with_temp, ClockStratum,
    FlicksMultirateScheduler, MultirateClock, MultirateDiracBridge, MultirateDiracPort,
    MultirateEnergyAudit, MultirateStepReport, PassivityClampReport, StratumClock, StratumEvent,
    StratumTickCounts, DEFAULT_AMBIENT_TEMP_K,
};
pub use oracle::{
    AcousticFrame, AcousticFrameRequest, AtomicSpatialAudioOracle, AudioBackendKind, AudioContext,
    AudioDescriptor, AudioError, AudioOracle, AudioResult, SpatialAudioSource,
    SpatialFoleyAudioOracle,
};
pub use radiation::{MicCapsule, ModalRadiationProjection, StereoMicArray, SPEED_OF_SOUND};
pub use radiation_spr::{
    BeranekRlcBranch, BidirectionalRadiationModel, BidirectionalRadiationSpec,
    CoupledRadiationMode, DiagonalAirLoad, AIR_DENSITY,
};
pub use recipes::{
    atomic_cymbal_spec, atomic_snare_spec, fet_1176_chain_spec, neve_bjt_ladder_spec,
    opto_la2a_chain_spec, power_rail_sag_dual_voice_spec, pultec_eq_spec,
};
pub use room::{
    compile_3d_cavity_modes, compile_3d_cavity_modes_with_medium, CavityModalData,
    CoupledAcousticCavity, HybridRoomAcoustics, VoxelRoomGrid, VoxelWallMesh,
};
pub use runtime::{render_atomic_graph, CompiledAtomicGraph};
pub use spatial_transfer::{AcousticTransferNode, SpatialStage, SpatialTransferConfig};
pub use spec::{
    AtomicAutomationCurve, AtomicAutomationTarget, AtomicEventSpec, AtomicGraphSpec,
    DecPortBindingSpec, JunctionSpec, MeshSourceSpec, ModalFieldSpec, OutputTapSpec, PortLawSpec,
    PortSpec, PseudospectralQavSpec, StorageSpec, WaveLineSpec,
};
pub use vocal::{
    measure_vowel_tract_ir, synthesize_closed_loop_bowed, CardinalVowel, ClosedLoopBowedConfig,
    ClosedLoopBowedResult, SchellengBowObserver, VocalTractSynthesizer,
};
