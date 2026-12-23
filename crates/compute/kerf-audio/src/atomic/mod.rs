//! 5-Atom Unified Sound Physics Kernel (`kerf-audio::atomic`).
//!
//! Compiles any physical sound system — 0D nonlinear analog circuits, 1D waveguides and tapered
//! horns, 2D/3D elastic continua compiled via DEC [`kerf_geom::dec::CotangentOperator`],
//! unilateral contacts, stick-slip bows, aeroacoustic valves, and orthogonal scattering spaces —
//! onto one unified Port-Hamiltonian / Kirchhoff–Dirac kernel with **zero** hardcoded instrument
//! or effect classes.

mod adaa;
mod adjoint;
mod atoms;
mod compiler;
mod dec;
mod modal;
mod perform;
mod radiation;
mod radiation_spr;
mod recipes;
mod runtime;
mod solver;
mod spec;
mod vocal;
mod volume3d;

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
    build_twisted_sculpture_mesh, compile_dec_mesh_to_modal, CircularMembraneModes,
    CircularMembraneSpec, DecCompileSpec, DecModalData,
};
pub use modal::{AiryChannel, ModalField, PseudospectralQav};
pub use perform::{
    generate_kuramoto_pocket, humanize_strikes, match_modal_timbre_adjoint, match_timbre,
    minimum_jerk, minimum_jerk_curve, minimum_jerk_phrase, reamp_audio_through_graph,
    HumanizedStrike, KuramotoGrooveResult, KuramotoGrooveSpec, StrikeHumanizeSpec,
    TimbreMatchConfig, TimbreMatchResult, TimbreParamBound,
};
pub use radiation::{
    MicCapsule, ModalRadiationProjection, RmtDiffuseSpec, RmtDiffuseTail, StereoMicArray,
};
pub use radiation_spr::{
    synthesize_atomic_foley_spatial, BeranekRlcBranch, BidirectionalRadiationModel,
    BidirectionalRadiationSpec, CoupledRadiationMode, DiagonalAirLoad, AIR_DENSITY,
};
pub use recipes::{
    atomic_cymbal_spec, atomic_snare_spec, fet_1176_chain_spec, neve_bjt_ladder_spec,
    opto_la2a_chain_spec, power_rail_sag_dual_voice_spec, pultec_eq_spec,
};
pub(crate) use runtime::{build_atomic_daw_clip, parse_atomic_clip_spec, AtomicVoicePlan};
pub use runtime::{render_atomic_graph, CompiledAtomicGraph};
pub use spec::{
    AtomicAutomationCurve, AtomicAutomationTarget, AtomicEventSpec, AtomicGraphSpec,
    DecPortBindingSpec, JunctionSpec, MeshSourceSpec, ModalFieldSpec, OutputTapSpec, PortLawSpec,
    PortSpec, PseudospectralQavSpec, StorageSpec, WaveLineSpec,
};
pub use vocal::{
    measure_vowel_tract_ir, synthesize_closed_loop_bowed, CardinalVowel, ClosedLoopBowedConfig,
    ClosedLoopBowedResult, SchellengBowObserver, VocalTractSynthesizer,
};
pub use volume3d::{
    compile_3d_cavity_modes, CavityModalData, HybridRoomAcoustics, MultirateDiracBridge,
    MultirateStepReport, VoxelRoomGrid, VoxelWallMesh,
};
