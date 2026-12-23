//! 5-Atom Unified Sound Physics Kernel (`kerf-audio::atomic`).
//!
//! Compiles any physical sound system — 0D nonlinear analog circuits, 1D waveguides and tapered
//! horns, 2D/3D elastic continua compiled via DEC [`kerf_geom::dec::CotangentOperator`],
//! unilateral contacts, stick-slip bows, aeroacoustic valves, and orthogonal scattering spaces —
//! onto one unified Port-Hamiltonian / Kirchhoff–Dirac kernel with **zero** hardcoded instrument
//! or effect classes.

mod atoms;
mod compiler;
mod dec;
mod modal;
mod perform;
mod radiation;
mod recipes;
mod runtime;
mod solver;
mod spec;
mod volume3d;

pub use atoms::{
    Junction, Port, PortLaw, PortLawKind, Storage, StorageKind, TaperedSpec, WaveLine,
};
pub use compiler::{AtomicNetwork, CompilerStats};
pub use dec::{
    build_circular_membrane_modes, build_cymbal_mesh, build_rectangular_plate_mesh,
    build_twisted_sculpture_mesh, compile_dec_mesh_to_modal, CircularMembraneModes,
    CircularMembraneSpec, DecCompileSpec, DecModalData,
};
pub use modal::{AiryChannel, ModalField};
pub use perform::{
    generate_kuramoto_pocket, humanize_strikes, match_timbre, minimum_jerk, minimum_jerk_curve,
    minimum_jerk_phrase, reamp_audio_through_graph, HumanizedStrike, KuramotoGrooveResult,
    KuramotoGrooveSpec, StrikeHumanizeSpec, TimbreMatchConfig, TimbreMatchResult, TimbreParamBound,
};
pub use radiation::{
    MicCapsule, ModalRadiationProjection, RmtDiffuseSpec, RmtDiffuseTail, StereoMicArray,
};
pub use recipes::{
    atomic_cymbal_spec, atomic_snare_spec, fet_1176_chain_spec, neve_bjt_ladder_spec,
    opto_la2a_chain_spec, power_rail_sag_dual_voice_spec, pultec_eq_spec,
};
pub use runtime::{render_atomic_graph, CompiledAtomicGraph};
pub use spec::{
    AtomicAutomationCurve, AtomicAutomationTarget, AtomicEventSpec, AtomicGraphSpec,
    DecPortBindingSpec, JunctionSpec, MeshSourceSpec, ModalFieldSpec, OutputTapSpec, PortLawSpec,
    PortSpec, StorageSpec, WaveLineSpec,
};
pub use volume3d::{
    compile_3d_cavity_modes, CavityModalData, HybridRoomAcoustics, MultirateDiracBridge,
    MultirateStepReport, VoxelRoomGrid, VoxelWallMesh,
};
