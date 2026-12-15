//! Pluggable neural and zero-model oracle traits for Industrial Kerf's 4D spacetime engine.
//!
//! Kerf's symplectic/XPBD physics operates strictly **zero-model by default** — deterministic,
//! offline, and exact. Where a problem asks more than that (fast equilibrium finding for stiff
//! nonlinear potentials such as NeDO-style neural descent optimizers, generative synthesis, or
//! future 4D spatial acoustics), external models plug in strictly through the traits
//! defined here:
//!
//! - [`PhysicsOptimizer`]: variational incremental-potential minimization ($\nabla E(q^*) = 0$)
//!   with [`MonotoneGuardedOptimizer`] enforcing strict Lyapunov energy decrease ($E(q) \le E(q_0)$).
//! - [`RenderOracle`]: generative guide/video/inpaint synthesis bridged to `kerf-generate-api`.
//! - [`PosteriorOracle`]: a render model that makes frames from the engine's packets, frame by
//!   frame in a session or a `.kpb2` file at a time (Posterior v2), whichever model it is.
//! - [`AudioOracle`]: future 4D spatial audio & acoustic rendering coupled to camera `Se3`.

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
pub use physics::{
    solve_implicit_adjoint, AdjointConfig, AdjointSolution, BacktrackingGradientOptimizer,
    EnergyEvaluation, LbfgsPhysicsOptimizer, MonotoneGuardedOptimizer, OptimizeConfig,
    OptimizeOutcome, PhysicsOptimizer, VariationalEnergy, VariationalState,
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
