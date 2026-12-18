//! Two-plane pluggable learned and analytical oracle vessel for Industrial Kerf's 4D spacetime engine.
//!
//! Kerf pairs native zero-Python embedded physics models (GEODE `.kmdl` capsules) with
//! deterministic analytical fallbacks and mathematical invariant guards across two explicit planes:
//!
//! - **Plane 1 — Embedded In-Loop Vessel (`0.05–0.5 ms`, [`EmbeddedRegistry`], `.kmdl` [`ModelCapsule`])**:
//!   - [`VariationalStepSlot`] + per-iteration [`GeometricFilter`] (Planar-DAT / CCD) inside [`GuardedVariationalDriver`],
//!   - [`LinearPreconditionerSlot`] inside [`SpdGuardedPreconditioner`] (Krylov SPD guard $r^\top z > 0$),
//!   - [`SubgridClosureSlot`] inside [`ConservativeClosureGuard`] (momentum + energy passivity),
//!   - [`FieldTransformSlot`] and portable Level-B [`OpGraph`] capsules with [`ComputeBudget`] pre-flight checks.
//! - **Plane 2 — External / Out-of-Band Oracles (`100 ms–30 s`)**:
//!   - [`PhysicsOptimizer`] + [`MonotoneGuardedOptimizer`], [`RenderOracle`], [`PosteriorOracle`] (`.kpb2`),
//!     [`AudioOracle`], and [`MusicSketchOracle`].

#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unimplemented,
        clippy::todo,
        clippy::unreachable
    )
)]

pub mod audio;
mod capsule;
mod embedded;
pub mod physics;
pub mod registry;
#[cfg(feature = "render")]
pub mod render;

#[cfg(feature = "render")]
pub use audio::GeneratorMusicOracle;
pub use audio::{
    AcousticFrame, AcousticFrameRequest, AudioOracle, MusicSketchOracle, MusicSketchRequest,
    MusicSketchResponse, MusicSketchRole, SilentAudioOracle, SpatialAudioSource,
};
pub use capsule::{
    f16_to_f32, f32_to_f16, ActivationKind, EmbeddedSlotKind, ModelArchitecture, ModelCapsule,
    ModelCapsuleBuilder, ModelManifest, OpGraph, OpNode, TensorDType, TensorF32InputMap,
    TensorF32Map, TensorPort, TensorSchema, TensorSpec, KMDL_ALIGNMENT, KMDL_MAGIC,
};
pub use embedded::{
    build_geode_amg_hierarchy, build_geode_capsule, check_geode_model_version,
    extract_geode_level_edge_features, parse_geode_model_version, preflight_capsule, robust_scale,
    sym_sqrt_and_inv_sqrt_3x3, CapsuleGeodeSlot, CapsuleOpGraphSlot, CapsuleStencilPreconditioner,
    ClosureMetrics, ComputeBudget, ConservativeClosureGuard, DeviceBufferId, DiagnosticCode,
    EmbeddedExecMode, EmbeddedManifest, EmbeddedRegistry, FieldTransformSlot, FluidFieldSpec,
    GeodeAmgHierarchy, GeodeAmgLevel, GeodeHyper, GeodeLinearOperator, GeodePreparedStep,
    GeodeSgsReport, GeodeSheafEdge, GeodeSheafGraph, GeometricFilter, GraphTopologyOwned,
    GraphTopologyRef, GuardedVariationalDriver, LinearGridSpec, LinearPreconditionerSlot,
    NoopGeometricFilter, OracleDiagnostic, SlotTelemetry, SlotTelemetrySnapshot,
    SpdGuardedPreconditioner, SubgridClosureSlot, VariationalDriverMode, VariationalStepInput,
    VariationalStepMemory, VariationalStepSlot, GEODE_EDGE_BENDING, GEODE_EDGE_CONTACT,
    GEODE_EDGE_COUPLING, GEODE_EDGE_ELASTIC, GEODE_EDGE_FSI_COUPLE, GEODE_EDGE_SCALARS,
    GEODE_EDGE_SCALARS_V1, GEODE_EDGE_SCALAR_FLUX, GEODE_FIBER_COSSERAT_ROD,
    GEODE_FIBER_DEFORMABLE, GEODE_FIBER_RIGID_ANGULAR, GEODE_FIBER_RIGID_LINEAR,
    GEODE_FIBER_SCALAR_FIELD, GEODE_MODEL_GENERATION, GEODE_MODEL_VERSION, GEODE_NODE_SCALARS,
    GEODE_NODE_SCALARS_V1, GEODE_NONCOMMERCIAL_LICENSE,
};
pub use physics::{
    solve_implicit_adjoint, solve_implicit_adjoint_preconditioned, AdjointConfig, AdjointSolution,
    BacktrackingGradientOptimizer, EnergyEvaluation, LbfgsPhysicsOptimizer,
    MonotoneGuardedOptimizer, OptimizeConfig, OptimizeOutcome, PhysicsOptimizer, SpdOperator,
    VariationalEnergy, VariationalState,
};
pub use registry::{
    global_oracle_registry, register_global_oracle_registry,
    register_global_oracle_registry_if_unset, OracleManifest, OracleRegistry,
};
#[cfg(feature = "render")]
pub use render::{
    stream_clock, GeneratorRenderOracle, PosteriorOracle, PosteriorSession, RenderOracle, SlabPut,
};

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use thiserror::Error;

/// Execution provenance of an oracle implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OracleBackendKind {
    /// Deterministic analytical / geometric built-in solver with zero external models.
    ZeroModel,
    /// Local supervised sidecar or in-process neural runtime (ONNX / WGSL / Python).
    LocalModel,
    /// Remote HTTP/RPC inference endpoint.
    RemoteApi,
    /// Cascaded composite (e.g., neural proposer guarded by an analytical fallback).
    Composite,
}

/// Self-describing metadata for provenance, caching, and agent inspection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleDescriptor {
    pub id: String,
    pub name: String,
    pub kind: OracleBackendKind,
    pub deterministic: bool,
    pub version: String,
}

/// Shared execution context passed to every oracle invocation.
#[derive(Clone, Debug, Default)]
pub struct OracleContext {
    /// Deterministic RNG seed for stochastic oracles.
    pub seed: u64,
    /// Cooperative cancellation flag checked between iterations or RPC polls.
    pub cancel: Arc<AtomicBool>,
    /// Optional wall-clock budget in milliseconds.
    pub budget_ms: Option<u64>,
    /// Optional scratch/cache directory owned by the caller.
    pub work_dir: Option<PathBuf>,
}

impl OracleContext {
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Uniform error contract across all oracle traits.
#[derive(Debug, Error)]
pub enum OracleError {
    #[error("oracle unavailable: {0}")]
    Unavailable(String),
    #[error("oracle execution cancelled")]
    Cancelled,
    #[error("invalid oracle input: {0}")]
    InvalidInput(String),
    #[error("oracle failed to converge: {0}")]
    ConvergenceFailed(String),
    #[error("oracle backend error: {0}")]
    Backend(String),
}

pub type OracleResult<T> = Result<T, OracleError>;
