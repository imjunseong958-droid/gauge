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
mod radiation;
mod runtime;
mod solver;
mod spec;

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
pub use radiation::{
    MicCapsule, ModalRadiationProjection, RmtDiffuseSpec, RmtDiffuseTail, StereoMicArray,
};
pub use runtime::{render_atomic_graph, CompiledAtomicGraph};
pub use spec::{
    AtomicAutomationCurve, AtomicAutomationTarget, AtomicEventSpec, AtomicGraphSpec,
    DecPortBindingSpec, JunctionSpec, MeshSourceSpec, ModalFieldSpec, OutputTapSpec, PortLawSpec,
    PortSpec, StorageSpec, WaveLineSpec,
};
