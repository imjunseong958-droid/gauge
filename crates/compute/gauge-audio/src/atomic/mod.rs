//! Layer-E Editorial & Perceptual ERB Bridge over `gauge-sim::acoustics` (Layer P).
//!
//! All 5-Atom Exterior-GENERIC physics (`AtomStorage`/`Storage`, `AtomWaveLine`/`WaveLine`,
//! `AtomCochainField`/`ModalField`, `AtomPortLaw`/`PortLaw`, `AtomDiracPort`/`Junction`),
//! DEC modal compilers, 3-Band Hybrid Room Acoustics, and Flicks-exact Multirate Dirac couplers
//! live in `gauge-sim` (`port_hamiltonian` + `acoustics`). This Layer-E module retains only
//! perceptual ERB timbre fitting (`perform`) and timeline `audio.atomic` clip lowering.

mod daw_clip;
mod perform;

pub(crate) use daw_clip::{parse_atomic_clip_spec, AtomicVoicePlan};
pub use gauge_sim::acoustics::{
    atomic_cymbal_spec, atomic_snare_spec, build_2d_tf_cost_matrix, build_circular_membrane_modes,
    build_cymbal_mesh, build_rectangular_plate_mesh, build_twisted_sculpture_mesh,
    compile_3d_cavity_modes, compile_cochain_to_modal, compile_dec_mesh_to_modal,
    compile_tet_mesh_to_modal, debiased_sinkhorn_divergence_and_grad, eval_ramp_conductance_adaa,
    eval_tanh_adaa1_sym, fet_1176_chain_spec, inv_langevin, langevin_and_deriv, log_cosh,
    magnetic_psi_an, measure_vowel_tract_ir, neve_bjt_ladder_spec, opto_la2a_chain_spec,
    power_rail_sag_dual_voice_spec, pultec_eq_spec, render_atomic_graph,
    smooth_erb_w1_loss_and_grad, synthesize_atomic_foley_from_bodies,
    synthesize_atomic_foley_spatial, synthesize_closed_loop_bowed, AdjointStepRecord, AiryChannel,
    AtomicAutomationCurve, AtomicAutomationTarget, AtomicEventSpec, AtomicGraphSpec, AtomicNetwork,
    BeranekRlcBranch, BidirectionalRadiationModel, BidirectionalRadiationSpec, CardinalVowel,
    CavityModalData, CircularMembraneModes, CircularMembraneSpec, ClosedLoopBowedConfig,
    ClosedLoopBowedResult, ColliderAcousticBody, CompiledAtomicGraph, CompilerStats,
    CoupledRadiationMode, DecCompileSpec, DecModalData, DecPortBindingSpec, DiagonalAirLoad,
    GibbsMagneticCore, HybridRoomAcoustics, InversePlateLuthier, InversePlateResult, Junction,
    JunctionSpec, MeshSourceSpec, MicCapsule, ModalField, ModalFieldSpec, ModalRadiationProjection,
    MultirateClock, MultirateDiracBridge, MultirateDiracPort, MultirateEnergyAudit,
    MultirateStepReport, OutputTapSpec, PassiveOrthogonalFdn, Port, PortLaw, PortLawKind,
    PortLawSpec, PortSpec, PseudospectralQav, PseudospectralQavSpec, RmtDiffuseSpec,
    RmtDiffuseTail, SchellengBowObserver, StereoMicArray, Storage, StorageKind, StorageSpec,
    SymplecticAdjointGrad, SymplecticAdjointParams, SymplecticModalAdjoint, TaperedSpec,
    VocalTractSynthesizer, VoxelRoomGrid, VoxelWallMesh, WaveLine, WaveLineSpec, AIR_DENSITY,
};
pub use perform::{
    generate_kuramoto_pocket, humanize_strikes, match_modal_timbre_adjoint, match_timbre,
    minimum_jerk, minimum_jerk_curve, minimum_jerk_phrase, reamp_audio_through_graph,
    HumanizedStrike, KuramotoGrooveResult, KuramotoGrooveSpec, StrikeHumanizeSpec,
    TimbreMatchConfig, TimbreMatchResult, TimbreParamBound,
};
