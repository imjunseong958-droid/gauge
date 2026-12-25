//! Engine-native mathematical acceleration contracts, invariant guards, and global registry for
//! `gauge-sim`.
//!
//! `gauge-sim` itself is 100% pure `ZeroModel` physics with zero model-format or neural-runtime
//! dependencies. First-party accelerators (such as `gauge-geode`) implement [`PhysicsAccelerator`]
//! and install themselves once in `gauge_engine::init_unified_backends()`. Every learned operator
//! is mathematically guarded inside `gauge-sim`:
//! - **Mode 1 (`Solver / Preconditioner`)**: SPD inner-product checks ($r^\top z > 0$), pinned-DOF
//!   bitwise invariance, Planar-DAT / IPC CCD feasibility, and Lyapunov descent $E(q_{k+1}) \le E(q_k)$.
//! - **Mode 2 (`Subgrid Closure`)**: linear momentum conservation and discrete-time total energy
//!   passivity $E_{\text{kin}}' + E_{\text{sgs}}' \le E_{\text{kin}} + E_{\text{sgs}}$ over an
//!   existential [`SubgridClosureState`].

mod deflation;
mod driver;
mod lbfgs;
mod minres;
mod transport;

pub use deflation::*;
pub use driver::{PreconditionedVariationalDriver, VariationalDriverMode};
pub use lbfgs::{
    solve_implicit_adjoint, solve_implicit_adjoint_preconditioned, AdjointConfig, AdjointSolution,
    LbfgsPhysicsOptimizer,
};
pub use minres::{
    solve_csr_pcg, solve_preconditioned_minres, verify_metriplectic_closure_passivity,
    ClosureMetrics, MinresConfig, MinresSolution, MoriZwanzigClosureReport, SubgridClosureReport,
};
pub use transport::{
    admittance_to_scattering, cayley_admittance_block_2port, cayley_admittance_to_redheffer,
    power_wave_exchange, power_waves_to_effort_flow, redheffer_slab_2port,
    redheffer_star_merge_2port, redheffer_star_product, redheffer_to_cayley_admittance,
    scattering_to_admittance, solve_fgmres_dsa, solve_mesh_sss, solve_multiroom_acoustic_diffusion,
    solve_multiroom_acoustic_laplace_decay, solve_radiative_adjoint_ift, solve_scene_transfer,
    solve_spd_scalar_pcg, solve_tet_sss, solve_volumetric_rc_dsa,
    solve_volumetric_rc_dsa_adjoint_ift, solve_volumetric_rc_dsa_clumped,
    solve_volumetric_rc_dsa_grid, solve_volumetric_rc_dsa_grid_clumped,
    solve_volumetric_rc_dsa_grid_on, solve_volumetric_rc_redheffer_single_shot,
    AcousticDiffusionConfig, AcousticDiffusionResult, AcousticLaplaceDecayConfig,
    AcousticLaplaceDecayResult, AcousticRoomGrid, CayleyDiracPort, CoupledRoomModel,
    DsaPrecondMode, FgmresDsaResult, MeshSssConfig, MeshSssResult, PortScatteringMatrix,
    RadiativeAdjointResult, ScalarPcgResult, ScalarSpdPreconditioner, SceneTransferSolver,
    SparseSpdScalarSystem, VolumetricGridInput, VolumetricLightProblem, VolumetricLightSolution,
    VolumetricLightSolver, VolumetricRcAdjointResult, VolumetricRcDsaConfig, VolumetricRcDsaResult,
    VolumetricSeep, VolumetricStencil, VolumetricSurroundings, VolumetricWalls,
};

use serde::{Deserialize, Serialize};
use std::any::Any;
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Errors returned by variational, Krylov, or accelerator-assisted physics solves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SimSolveError {
    InvalidInput(String),
    ConvergenceFailed(String),
    Backend(String),
    Cancelled,
}

impl fmt::Display for SimSolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid physics solve input: {msg}"),
            Self::ConvergenceFailed(msg) => write!(f, "physics solve failed to converge: {msg}"),
            Self::Backend(msg) => write!(f, "physics accelerator backend error: {msg}"),
            Self::Cancelled => f.write_str("physics solve cancelled"),
        }
    }
}

impl std::error::Error for SimSolveError {}

pub type SimSolveResult<T> = Result<T, SimSolveError>;

/// Cooperative cancellation token passed through iterative variational solves.
#[derive(Clone, Debug, Default)]
pub struct SolveContext {
    pub cancel: Option<Arc<AtomicBool>>,
}

impl SolveContext {
    #[inline]
    pub fn with_cancel(cancel: Arc<AtomicBool>) -> Self {
        Self {
            cancel: Some(cancel),
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }
}

/// Classification of a solver or accelerator backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverBackendKind {
    ZeroModel,
    EmbeddedAccelerator,
    Composite,
}

/// Metadata identifying a solver or accelerator implementation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverDescriptor {
    pub id: String,
    pub name: String,
    pub kind: SolverBackendKind,
    pub deterministic: bool,
    pub version: String,
}

/// Serializable manifest snapshot describing the currently installed process-wide physics
/// accelerator (for telemetry, worker handshakes, and reproducibility logs).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverManifest {
    pub accelerator: SolverDescriptor,
    pub digest_hex: Option<String>,
}

/// Lock-free runtime telemetry recorded by guarded accelerator drivers.
#[derive(Debug, Default)]
pub struct SlotTelemetry {
    calls: AtomicU64,
    fallbacks: AtomicU64,
    last_guard_pass: AtomicBool,
}

/// Immutable snapshot of [`SlotTelemetry`] for diagnostics and benchmarks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotTelemetrySnapshot {
    pub calls: u64,
    pub fallbacks: u64,
    pub last_guard_pass: bool,
}

impl Clone for SlotTelemetry {
    fn clone(&self) -> Self {
        let snap = self.snapshot();
        Self {
            calls: AtomicU64::new(snap.calls),
            fallbacks: AtomicU64::new(snap.fallbacks),
            last_guard_pass: AtomicBool::new(snap.last_guard_pass),
        }
    }
}

impl SlotTelemetry {
    pub fn record(&self, fallback_used: bool) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if fallback_used {
            self.fallbacks.fetch_add(1, Ordering::Relaxed);
        }
        self.last_guard_pass
            .store(!fallback_used, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> SlotTelemetrySnapshot {
        SlotTelemetrySnapshot {
            calls: self.calls.load(Ordering::Relaxed),
            fallbacks: self.fallbacks.load(Ordering::Relaxed),
            last_guard_pass: self.last_guard_pass.load(Ordering::Relaxed),
        }
    }
}

/// Specific Tier-1 Adelic dual-error guard violation (Open Problem #904) that triggered an
/// automatic rollback / re-solve on pure FP64 `ZeroModel`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdelicGuardReason {
    #[default]
    None,
    NonFiniteBasis,
    GalerkinCholeskyShiftExceeded,
    ResidualDriftExceeded,
    RitzCertificateFailed,
    NonConvergedResidual,
    MoriZwanzigPassivityViolation,
}

/// Telemetry snapshot emitted by the Tier-1 Adelic dual-error guard monitoring archimedean
/// PDE residual convergence alongside non-archimedean FP16 weight quantization and passivity drift.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AdelicGuardTelemetry {
    /// Whether the queried accelerator stores any FP16-quantized tensors (`TensorDType::F16`).
    pub quantized_fp16: bool,
    /// Whether the guard rejected the learned basis / closure and fell back to FP64 `ZeroModel`.
    pub fallback_triggered: bool,
    /// Specific guard violation reason (`None` when learned pass succeeded or `ZeroModel` ran).
    pub reason: AdelicGuardReason,
    /// True FP64 residual drift $|\|b - K x\|_2 - \|r_{\text{rec}}\|_2| / (\|b\|_2 + 10^{-30})$.
    pub residual_drift: f64,
    /// Certified true FP64 relative residual $\|b - K x\|_2 / (\|b\|_2 + 10^{-30})$ of the returned solution.
    pub true_rel_res: f64,
    /// Relative Galerkin Cholesky shift applied during basis assembly (`0.0` = exact SPD).
    pub galerkin_shift: f64,
    /// Zero-extra-matvec Lanczos–Sturm spectral certificate from the guarded PCG solve.
    pub ritz_cert: LanczosRitzCertificate,
    /// Cumulative slot call / fallback counters.
    pub slot: SlotTelemetrySnapshot,
}

/// Symmetric positive-definite (SPD) linear operator $z = P r$ usable as a Krylov preconditioner
/// in PCG, P-LBFGS, IFT adjoint solves, and Variable-Metric PDHG.
pub trait SpdOperator: Send + Sync {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()>;

    /// Solve all of `system` for `rhs`, where the operator holds more than its own part of the
    /// solve, as in a GPU's memory. `None` where it does not, with `x_out` as it was.
    fn solve_scalar_system(
        &self,
        _system: &SparseSpdScalarSystem,
        _rhs: &[f64],
        _x_out: &mut [f64],
        _tol: f64,
        _max_iters: usize,
    ) -> Option<ScalarPcgResult> {
        None
    }
}

/// Symmetric positive-definite 2-block saddle-point preconditioner
/// $\operatorname{blkdiag}(P_u, P_p)$ for Track 9 Paige–Saunders Preconditioned MINRES on
/// symmetric indefinite systems (e.g. monolithic Added-Mass FSI).
pub trait SaddlePreconditioner: Send + Sync {
    fn apply_saddle(
        &self,
        r_u: &[f64],
        r_p: &[f64],
        z_u: &mut [f64],
        z_p: &mut [f64],
    ) -> SimSolveResult<()>;
}

/// Apply an optional [`SpdOperator`] with exact Krylov SPD verification ($r^\top z > 0$, all
/// finite, pinned DOFs zeroed). Returns `true` if the operator succeeded and passed the SPD guard.
pub fn apply_spd_guarded(
    op: &dyn SpdOperator,
    r: &[f64],
    z_out: &mut [f64],
    free_mask: Option<&[bool]>,
) -> bool {
    if r.len() != z_out.len() || op.apply_spd(r, z_out).is_err() {
        return false;
    }
    let mut rz = 0.0f64;
    let mut r2 = 0.0f64;
    let mut z2 = 0.0f64;
    for i in 0..r.len() {
        if free_mask.is_some_and(|m| !m.get(i).copied().unwrap_or(false)) {
            z_out[i] = 0.0;
            continue;
        }
        let zi = z_out[i];
        if !zi.is_finite() {
            return false;
        }
        let ri = r[i];
        rz += ri * zi;
        r2 += ri * ri;
        z2 += zi * zi;
    }
    rz.is_finite() && (r2 <= 1e-30 || (rz > 1e-30 && z2.is_finite()))
}

pub(crate) fn apply_scalar_op_guarded(op: &dyn SpdOperator, r: &[f64], z: &mut [f64]) -> bool {
    if apply_spd_guarded(op, r, z, None) {
        return true;
    }
    let n = r.len();
    let r3: Vec<f64> = r.iter().flat_map(|&v| [v, 0.0, 0.0]).collect();
    let mut z3 = vec![0.0f64; n * 3];
    if !apply_spd_guarded(op, &r3, &mut z3, None) {
        return false;
    }
    let (mut rz, mut r2) = (0.0, 0.0);
    for i in 0..n {
        z[i] = z3[3 * i];
        rz += r[i] * z[i];
        r2 += r[i] * r[i];
    }
    rz.is_finite() && (r2 <= 1e-30 || rz > 1e-30)
}

/// Grid dimensions & boundary metadata for 3D Eulerian pressure preconditioners.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearGridSpec {
    pub dims: [usize; 3],
    pub open_top: bool,
}

/// Preconditioner for 3D MAC Poisson pressure solves ($z = M^{-1} r$).
pub trait LinearGridPreconditioner: Send + Sync {
    fn descriptor(&self) -> SolverDescriptor;

    fn digest(&self) -> Option<[u8; 32]> {
        None
    }

    fn apply(
        &self,
        spec: &LinearGridSpec,
        solid_mask: Option<&[u8]>,
        residual: &[f32],
        out_z: &mut [f32],
    ) -> SimSolveResult<()>;
}

/// Existential per-grid state token owned by [`crate::fluid::FluidGrid`] for non-Markovian
/// subgrid closures (such as Metriplectic `(L, M, e_sgs)` turbulent energy reservoirs).
///
/// Keeping the concrete reservoir state behind a trait object ensures `gauge-sim` stays agnostic to
/// model-specific tensor layouts while preserving `Clone` and `Debug` on `FluidGrid`.
pub trait SubgridClosureState: Send + Sync + fmt::Debug {
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn reset(&mut self);
    fn total_subgrid_energy(&self) -> f32;
    fn optical_clumping_field(&self) -> Option<&[f32]> {
        None
    }
    fn internal_state(&self) -> Option<&[f32]> {
        None
    }
    fn internal_state_mut(&mut self) -> Option<&mut [f32]> {
        None
    }
    fn clone_box(&self) -> Box<dyn SubgridClosureState>;
}

impl Clone for Box<dyn SubgridClosureState> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

/// Physical degree-of-freedom stalk classification on a [`PhysicsGraph`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PhysicsNodeKind {
    /// Deformable vertex / continuum particle ($\mathbb{R}^3$ polar vector).
    Deformable = 0,
    /// Rigid body linear translation ($\mathbb{R}^3$ polar vector).
    RigidLinear = 1,
    /// Rigid body rotation ($\mathfrak{so}(3)$ axial vector).
    RigidAngular = 2,
    /// Cosserat rod material frame ($\mathfrak{so}(3)$ axial vector).
    CosseratRod = 3,
    /// Grade-0 scalar field (fluid pressure / thermal / acoustics in lane 0).
    ScalarField = 4,
    /// Native 6-DOF $SE(3)$ rigid / Timoshenko body stalk `(translation, rotation)`.
    Rigid6Dof = 5,
}

impl PhysicsNodeKind {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Deformable,
            1 => Self::RigidLinear,
            2 => Self::RigidAngular,
            3 => Self::CosseratRod,
            4 => Self::ScalarField,
            5 => Self::Rigid6Dof,
            _ => Self::Deformable,
        }
    }
}

/// Physical 1-cell interaction classification on a [`PhysicsGraph`] or CSR topology.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PhysicsCouplingKind {
    Elastic = 0,
    Bending = 1,
    Contact = 2,
    Coupling = 3,
    ScalarFlux = 4,
    FsiCouple = 5,
    Timoshenko6Dof = 6,
    /// Anisotropic radiative VEF / curved-mesh SSS / RHD $P_1$ flux (GEODE 0006).
    RadiativeAniso = 7,
    /// Multi-room acoustic energy diffusion across rooms & apertures (GEODE 0006).
    AcousticFlux = 8,
}

impl PhysicsCouplingKind {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Elastic,
            1 => Self::Bending,
            2 => Self::Contact,
            3 => Self::Coupling,
            4 => Self::ScalarFlux,
            5 => Self::FsiCouple,
            6 => Self::Timoshenko6Dof,
            7 => Self::RadiativeAniso,
            8 => Self::AcousticFlux,
            _ => Self::Elastic,
        }
    }
}

/// Undirected physical interaction edge on a [`PhysicsGraph`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsEdge {
    pub src: u32,
    pub dst: u32,
    /// Translational / scalar stiffness $k_{\parallel}$ (N/m or conductance).
    pub stiffness: f32,
    /// Rotational / bending stiffness $k_{\text{rot}}$ (N·m/rad, `0.0` for pure 3-DOF edges).
    pub stiffness_rot: f32,
    pub rest_len: f32,
    pub edge_dir: [f32; 3],
    pub strain: f32,
    pub kind: PhysicsCouplingKind,
    /// Transverse-to-axial isotropy ratio $\rho_{\perp/\parallel} \in [0, 1]$.
    pub iso_ratio: f32,
    /// Anisotropy ratios `[k_shear / k_axial, k_torsion / k_rot, k_bend / k_rot]`.
    pub aniso: [f32; 3],
    /// Optional contact or bond midpoint in world coordinates for exact Steiner lever arms.
    pub midpoint: Option<[f32; 3]>,
}

impl PhysicsEdge {
    /// Construct a standard 3-DOF or scalar edge with default zero rotational stiffness.
    #[inline]
    pub const fn new(
        endpoints: [u32; 2],
        stiffness: f32,
        rest_len: f32,
        edge_dir: [f32; 3],
        strain: f32,
        kind: PhysicsCouplingKind,
        iso_ratio: f32,
    ) -> Self {
        Self {
            src: endpoints[0],
            dst: endpoints[1],
            stiffness,
            stiffness_rot: 0.0,
            rest_len,
            edge_dir,
            strain,
            kind,
            iso_ratio,
            aniso: [iso_ratio, 1.0, 1.0],
            midpoint: None,
        }
    }
}

/// Engine-native multiphysics sparse graph IR lowered to [`DimensionlessOperatorSpec`] for GEODE 0006.
#[derive(Clone, Debug)]
pub struct PhysicsGraph {
    pub num_nodes: usize,
    pub node_kind: Vec<PhysicsNodeKind>,
    pub free_mask: Vec<bool>,
    /// Per-node symmetric positive-definite 3×3 block (translation / scalar / angular).
    pub d_phys: Vec<[f32; 9]>,
    /// Optional per-node 6×6 SPD block for native [`PhysicsNodeKind::Rigid6Dof`] nodes.
    pub d_phys6: Option<Vec<[f32; 36]>>,
    /// Optional pure mass-inertia diagonal block $M / h^2$.
    pub d_mass: Option<Vec<[f32; 9]>>,
    /// Optional non-edge nodal grounding diagonal block (open-top Dirichlet fluid faces,
    /// Schur-complement $C + \operatorname{diag}(B D_A^{-1} B^\top)$, or external barriers).
    pub d_ext: Option<Vec<[f32; 9]>>,
    /// Per-node stiffness dominance ratio $\operatorname{tr}(K) / \operatorname{tr}(D) \in [0, 1]$.
    pub stiff_ratio: Vec<f32>,
    pub edges: Vec<PhysicsEdge>,
    /// Optional paired `[lin_node, ang_node]` indices representing split 6-DOF rigid bodies.
    pub rigid_pairs: Option<Vec<[u32; 2]>>,
    /// Optional 6×6 SPD diagonal blocks aligned with `rigid_pairs`.
    pub d_rigid6: Option<Vec<[f32; 36]>>,
    /// Optional world-space nodal positions for Steiner 6-DOF coarsening and lever arms.
    pub node_pos: Option<Vec<[f32; 3]>>,
    /// Optional zero-mean nullspace projection mask (e.g. closed-Neumann pressure domain).
    pub nullspace_zero_mean: Option<Vec<bool>>,
    /// When `true`, vectors passed to the built [`SpdOperator`] use 6 DOFs per node (`6 * num_nodes`);
    /// when `false`, vectors use 3 DOFs per node (`3 * num_nodes`).
    pub dof_layout_6dof: bool,
}

/// Sparse CSR mesh/constraint topology handed to mesh preconditioners.
#[derive(Clone, Copy, Debug)]
pub struct GraphTopologyRef<'a> {
    pub row_ptr: &'a [u32],
    pub col_idx: &'a [u32],
    pub edge_rest_len: &'a [f32],
    pub edge_stiffness: &'a [f32],
    /// Optional per-CSR-entry [`PhysicsCouplingKind`] byte (`None` defaults to `Elastic = 0`).
    pub edge_kind: Option<&'a [u8]>,
    /// Transverse-to-axial stiffness ratio $k_\perp / k_\parallel \in [0, 1]$.
    pub transverse_stiffness_ratio: f32,
}

/// Owned CSR topology snapshot (e.g. dynamic contact-augmented mesh graphs).
#[derive(Clone, Debug, Default)]
pub struct GraphTopologyOwned {
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub edge_rest_len: Vec<f32>,
    pub edge_stiffness: Vec<f32>,
    pub edge_kind: Vec<u8>,
    pub transverse_stiffness_ratio: f32,
}

impl GraphTopologyOwned {
    pub fn from_csr_weights(
        row_ptr: &[usize],
        col_idx: &[usize],
        weights: &[f64],
        rest_pos: &[[f64; 3]],
        scale: f64,
    ) -> Self {
        let mut edge_rest_len = Vec::with_capacity(col_idx.len());
        let mut edge_stiffness = Vec::with_capacity(col_idx.len());
        for (i, row) in row_ptr.windows(2).enumerate() {
            for (local, &col) in col_idx[row[0]..row[1]].iter().enumerate() {
                let d = match (rest_pos.get(i), rest_pos.get(col)) {
                    (Some(a), Some(b)) => {
                        let dx = a[0] - b[0];
                        let dy = a[1] - b[1];
                        let dz = a[2] - b[2];
                        ((dx * dx + dy * dy + dz * dz).sqrt() as f32).max(1e-6)
                    }
                    _ => 1.0,
                };
                edge_rest_len.push(d);
                let w = weights.get(row[0] + local).copied().unwrap_or(1.0);
                edge_stiffness.push((scale * w).max(0.0) as f32);
            }
        }
        Self {
            row_ptr: row_ptr.iter().map(|&r| r as u32).collect(),
            col_idx: col_idx.iter().map(|&c| c as u32).collect(),
            edge_rest_len,
            edge_stiffness,
            edge_kind: Vec::new(),
            transverse_stiffness_ratio: 1.0,
        }
    }

    pub fn with_edge_kind(mut self, edge_kind: Vec<u8>) -> Self {
        self.edge_kind = edge_kind;
        self
    }

    pub fn with_transverse_ratio(mut self, ratio: f32) -> Self {
        self.transverse_stiffness_ratio = ratio.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn as_ref(&self) -> GraphTopologyRef<'_> {
        GraphTopologyRef {
            row_ptr: &self.row_ptr,
            col_idx: &self.col_idx,
            edge_rest_len: &self.edge_rest_len,
            edge_stiffness: &self.edge_stiffness,
            edge_kind: (!self.edge_kind.is_empty()).then_some(self.edge_kind.as_slice()),
            transverse_stiffness_ratio: self.transverse_stiffness_ratio,
        }
    }
}

/// Generalized mechanical state for one variational time step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VariationalState {
    pub q: Vec<f64>,
    pub q_tilde: Vec<f64>,
    pub inv_mass: Vec<f64>,
    pub dt: f64,
}

/// Scalar incremental potential $E(q)$ and its gradient residual $g = \nabla E(q)$.
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyEvaluation {
    pub energy: f64,
    pub residual_grad: Vec<f64>,
}

impl EnergyEvaluation {
    #[inline]
    pub fn grad_norm(&self) -> f64 {
        self.residual_grad
            .iter()
            .map(|&g| g * g)
            .sum::<f64>()
            .sqrt()
    }

    #[inline]
    pub fn free_grad_norm(&self, inv_mass: &[f64]) -> f64 {
        inv_mass
            .iter()
            .zip(&self.residual_grad)
            .filter(|(w, _)| **w > 0.0)
            .map(|(_, &g)| g * g)
            .sum::<f64>()
            .sqrt()
    }
}

/// Exact analytical potential energy and gradient residual supplied by the physics engine.
pub trait VariationalEnergy: Send + Sync {
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation;

    fn hessian_vec(&self, q: &[f64], v: &[f64]) -> Vec<f64> {
        let d = q.len();
        if v.len() != d || d == 0 {
            return vec![0.0; d];
        }
        let v_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(v_norm > 1e-15 && v_norm.is_finite()) {
            return vec![0.0; d];
        }
        let eps = 1e-6 * (1.0 + q.iter().map(|x| x * x).sum::<f64>().sqrt()) / v_norm;
        let mut q_plus = vec![0.0; d];
        let mut q_minus = vec![0.0; d];
        for i in 0..d {
            q_plus[i] = q[i] + eps * v[i];
            q_minus[i] = q[i] - eps * v[i];
        }
        let g_plus = self.evaluate(&q_plus).residual_grad;
        let g_minus = self.evaluate(&q_minus).residual_grad;
        let inv_2eps = 0.5 / eps;
        (0..d)
            .map(|i| {
                let gp = g_plus.get(i).copied().unwrap_or(0.0);
                let gm = g_minus.get(i).copied().unwrap_or(0.0);
                (gp - gm) * inv_2eps
            })
            .collect()
    }

    fn max_feasible_step(&self, _q: &[f64], _dq: &[f64]) -> f64 {
        1.0
    }

    fn graph_topology(&self) -> Option<GraphTopologyRef<'_>> {
        None
    }

    fn diagonal_hessian(&self, _q: &[f64]) -> Option<Vec<f64>> {
        None
    }

    /// Optional SPD sparse block Hessian CSR (`d x d`) at configuration `q` for exact
    /// GEODE 0006 operator whitening and BNN deflation (replaces isotropic surrogate Laplacians).
    fn sparse_hessian(&self, _q: &[f64]) -> Option<gauge_geom::dec::CsrMatrix> {
        None
    }

    /// Optional deterministic near-nullspace columns (e.g., 6 rigid-body modes) injected into
    /// GEODE 0006 BNN deflation bases.
    fn near_nullspace(&self, _q: &[f64]) -> Vec<Vec<f64>> {
        Vec::new()
    }

    fn node_kinds(&self) -> Option<&[u8]> {
        None
    }
}

/// Stopping and safety controls for [`PhysicsOptimizer::minimize`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizeConfig {
    pub max_iters: usize,
    pub grad_tol: f64,
    pub require_monotone_descent: bool,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            max_iters: 32,
            grad_tol: 1e-6,
            require_monotone_descent: true,
        }
    }
}

/// Result of one variational equilibrium solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimizeOutcome {
    pub q: Vec<f64>,
    pub initial_energy: f64,
    pub final_energy: f64,
    pub grad_norm: f64,
    pub iterations: usize,
    pub converged: bool,
    pub fallback_used: bool,
    pub source: SolverDescriptor,
}

/// Solver finding $\arg\min_q E(q)$ where $\nabla E(q^*) = 0$.
pub trait PhysicsOptimizer: Send + Sync {
    fn descriptor(&self) -> SolverDescriptor;

    fn minimize(
        &self,
        state: &VariationalState,
        energy: &dyn VariationalEnergy,
        cfg: &OptimizeConfig,
        ctx: &SolveContext,
    ) -> SimSolveResult<OptimizeOutcome>;
}

/// Per-iteration geometric feasibility filter executed inside iterative descent loops
/// (e.g. Planar-DAT projection and Continuous Collision Detection clamping).
pub trait GeometricFilter: Send + Sync {
    fn filter_step(&self, q: &[f64], dq: &mut [f64]) -> f64;

    /// Project a vector `vec` (displacement `s_k` or gradient difference `y_k`) orthogonally onto
    /// the local tangent space of active tight contact constraints at configuration `q` so
    /// Active-Manifold P-LBFGS retains tangential curvature across sliding contact steps.
    fn project_tangent(&self, _q: &[f64], _vec: &mut [f64]) {}
}

/// Pass-through geometric filter for unconstrained potentials.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopGeometricFilter;

impl GeometricFilter for NoopGeometricFilter {
    #[inline]
    fn filter_step(&self, _q: &[f64], _dq: &mut [f64]) -> f64 {
        1.0
    }
}

/// Engine-native hook trait for first-party GEODE 0006 physics accelerators (e.g. `gauge-geode`).
///
/// All methods default to `None` (`ZeroModel` behavior), keeping `gauge-sim` strictly pure
/// `ZeroModel` with zero legacy 0004 Sheaf hooks.
pub trait PhysicsAccelerator: Send + Sync {
    fn descriptor(&self) -> SolverDescriptor;

    fn digest(&self) -> Option<[u8; 32]> {
        None
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.descriptor().kind != SolverBackendKind::ZeroModel
    }

    /// Whether this accelerator loads any FP16-quantized (`TensorDType::F16`) weight tensors,
    /// enabling heightened Tier-1 Adelic dual-error monitoring (Open Problem #904).
    #[inline]
    fn is_quantized(&self) -> bool {
        false
    }

    /// Optional latest Tier-1 Adelic dual-error guard telemetry snapshot reported by this
    /// accelerator (`None` for pure analytical `ZeroModel`).
    fn adelic_guard_telemetry(&self) -> Option<AdelicGuardTelemetry> {
        None
    }

    /// Mode 1 (GEODE 0006): Build an amortized smoothed low-rank deflation subspace $V_s$ over a
    /// dimensionless whitened operator $\tilde{K} = D^{-1/2} K D^{-1/2}$ with deterministic
    /// near-nullspace injection `v_null`.
    fn build_deflation_basis(
        &self,
        _op: &DimensionlessOperatorSpec,
        _v_null: &[Vec<f64>],
    ) -> Option<SimSolveResult<DeflationBasis>> {
        None
    }

    /// Optional GEODE 0006 warm-start prediction $u_0 \in \mathbb{R}^N$ (`fm.warm_head.*`) in
    /// whitened coordinates when the loaded capsule enables `use_warm_start`.
    fn predict_warm_start(
        &self,
        _op: &DimensionlessOperatorSpec,
    ) -> Option<SimSolveResult<Vec<f64>>> {
        None
    }

    /// Optional Grassmannian subspace drift tolerance recommended by this accelerator's deflation head.
    fn deflation_drift_tol(&self) -> Option<f64> {
        None
    }

    /// Whether this accelerator recommends composing [`crate::port_hamiltonian::HodgeAuxPreconditioner`]
    /// as the local smoother on $C^1$ curl-curl operators.
    fn prefers_hodge_aux(&self) -> bool {
        false
    }

    /// Mode 2 (GEODE 0006): Allocate an existential per-grid subgrid closure state (`mz_internal`).
    fn create_subgrid_closure_state(
        &self,
        _num_bricks: usize,
    ) -> Option<Box<dyn SubgridClosureState>> {
        None
    }

    /// Optional `(state_dim, internal_dim)` per-node dimensions for [`Self::apply_mori_zwanzig_closure`].
    fn mori_zwanzig_dims(&self) -> Option<(usize, usize)> {
        None
    }

    /// Mode 2 (GEODE 0006): Apply Mori–Zwanzig internal-state (`z_c`) + 2-hop nonlocal GENERIC
    /// passive velocity-memory closure ($\Delta H_{\text{tot}} \le 0$) to reduced momentum `p_c`
    /// over undirected graph adjacency `edges` (`ZeroModel` owns physical potential $U(q)$).
    fn apply_mori_zwanzig_closure(
        &self,
        _p_c: &mut [f64],
        _z_c: &mut [f64],
        _edges: &[(u32, u32)],
        _dt: f64,
    ) -> Option<MoriZwanzigClosureReport> {
        None
    }
}

/// Factory hook registered once by `gauge_engine::init_unified_backends()` so callers with a
/// per-clip `.gmdl` path can load an accelerator override without depending on a model crate.
pub trait PhysicsAcceleratorLoader: Send + Sync {
    fn load_from_path(&self, path: &Path) -> Result<Arc<dyn PhysicsAccelerator>, String>;
}

/// Built-in deterministic `ZeroModel` accelerator (returns `None` for all learned hooks).
#[derive(Clone, Copy, Debug, Default)]
pub struct ZeroModelAccelerator;

impl PhysicsAccelerator for ZeroModelAccelerator {
    fn descriptor(&self) -> SolverDescriptor {
        SolverDescriptor {
            id: "gauge.zero_model.physics".to_owned(),
            name: "Deterministic Zero-Model Physics".to_owned(),
            kind: SolverBackendKind::ZeroModel,
            deterministic: true,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }
}

static GLOBAL_ACCELERATOR: RwLock<Option<Arc<dyn PhysicsAccelerator>>> = RwLock::new(None);
static GLOBAL_LOADER: RwLock<Option<Arc<dyn PhysicsAcceleratorLoader>>> = RwLock::new(None);

/// Install the process-wide [`PhysicsAccelerator`].
///
/// Must only be called from `gauge_engine::init_unified_backends()` (enforced via `clippy.toml`).
pub fn register_physics_accelerator(accel: Arc<dyn PhysicsAccelerator>) {
    let mut guard = GLOBAL_ACCELERATOR
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(accel);
}

/// Install the process-wide per-path [`PhysicsAcceleratorLoader`].
///
/// Must only be called from `gauge_engine::init_unified_backends()` (enforced via `clippy.toml`).
pub fn register_physics_accelerator_loader(loader: Arc<dyn PhysicsAcceleratorLoader>) {
    let mut guard = GLOBAL_LOADER
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(loader);
}

static OVERRIDE_ACCELERATORS: RwLock<Vec<Arc<dyn PhysicsAccelerator>>> = RwLock::new(Vec::new());

/// RAII guard restoring the previous scoped [`PhysicsAccelerator`] override on drop.
pub struct PhysicsAcceleratorOverrideGuard {
    active: bool,
}

impl Drop for PhysicsAcceleratorOverrideGuard {
    fn drop(&mut self) {
        if self.active {
            let mut stack = OVERRIDE_ACCELERATORS
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = stack.pop();
        }
    }
}

/// Temporarily override the process-wide [`PhysicsAccelerator`] for the lifetime of the returned
/// guard (used by CLI `--geode` overrides without re-registering global backends).
pub fn push_physics_accelerator_override(
    accel: Arc<dyn PhysicsAccelerator>,
) -> PhysicsAcceleratorOverrideGuard {
    let mut stack = OVERRIDE_ACCELERATORS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    stack.push(accel);
    PhysicsAcceleratorOverrideGuard { active: true }
}

/// Resolve a `--geode` / `geode` mode string (`auto`, `off`/`0`/`none`/`false`, or `.gmdl` path)
/// into a [`PhysicsAccelerator`] instance.
pub fn resolve_physics_accelerator_mode(raw: &str) -> Result<Arc<dyn PhysicsAccelerator>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(physics_accelerator());
    }
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "off" | "0" | "none" | "false"
    ) {
        return Ok(Arc::new(ZeroModelAccelerator));
    }
    load_physics_accelerator_override(Path::new(trimmed))
}

/// Return the active process-wide [`PhysicsAccelerator`], defaulting to [`ZeroModelAccelerator`].
pub fn physics_accelerator() -> Arc<dyn PhysicsAccelerator> {
    {
        let stack = OVERRIDE_ACCELERATORS
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(top) = stack.last() {
            return Arc::clone(top);
        }
    }
    let guard = GLOBAL_ACCELERATOR
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .as_ref()
        .map(Arc::clone)
        .unwrap_or_else(|| Arc::new(ZeroModelAccelerator))
}

/// Load a clip-specific accelerator override from `path` via the registered loader.
pub fn load_physics_accelerator_override(
    path: &Path,
) -> Result<Arc<dyn PhysicsAccelerator>, String> {
    let loader = {
        let guard = GLOBAL_LOADER
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.as_ref().map(Arc::clone)
    };
    let Some(loader) = loader else {
        return Err(format!(
            "no physics accelerator loader registered to load '{}'",
            path.display()
        ));
    };
    loader.load_from_path(path)
}

/// Return the 32-byte digest of the currently active physics accelerator, if any.
pub fn physics_accelerator_digest() -> Option<[u8; 32]> {
    physics_accelerator().digest()
}

/// Deterministic 64-bit FNV-1a digest identifying the active physics accelerator and weight hash
/// for worldsheet/frame cache invalidation.
pub fn physics_accelerator_digest_u64() -> u64 {
    let accel = physics_accelerator();
    let desc = accel.descriptor();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(desc.id.as_bytes());
    mix(desc.version.as_bytes());
    mix(&[desc.kind as u8, u8::from(desc.deterministic)]);
    if let Some(d) = accel.digest() {
        mix(&d);
    }
    h
}

/// Build a serializable [`SolverManifest`] for the currently active physics accelerator.
pub fn physics_accelerator_manifest() -> SolverManifest {
    let accel = physics_accelerator();
    let digest_hex = accel.digest().map(encode_hex_32);
    SolverManifest {
        accelerator: accel.descriptor(),
        digest_hex,
    }
}

/// Build the default deterministic-or-accelerated [`PhysicsOptimizer`] for variational solves.
pub fn default_physics_optimizer(
    accel: Option<&Arc<dyn PhysicsAccelerator>>,
) -> Arc<dyn PhysicsOptimizer> {
    let candidate = accel.cloned().unwrap_or_else(physics_accelerator);
    if candidate.is_active() {
        Arc::new(PreconditionedVariationalDriver::with_default_fallback(
            candidate, None,
        ))
    } else {
        Arc::new(LbfgsPhysicsOptimizer::default())
    }
}

fn encode_hex_32(bytes: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub(crate) fn validate_variational_inputs(
    state: &VariationalState,
    cfg: &OptimizeConfig,
) -> SimSolveResult<()> {
    let d = state.q.len();
    if state.q_tilde.len() != d || state.inv_mass.len() != d {
        return Err(SimSolveError::InvalidInput(
            "variational state vector lengths mismatch".to_owned(),
        ));
    }
    if !(state.dt.is_finite() && state.dt > 0.0) {
        return Err(SimSolveError::InvalidInput(
            "variational state dt must be finite and positive".to_owned(),
        ));
    }
    if !(cfg.grad_tol.is_finite() && cfg.grad_tol >= 0.0) {
        return Err(SimSolveError::InvalidInput(
            "optimize grad_tol must be finite and non-negative".to_owned(),
        ));
    }
    if !state.q.iter().all(|v| v.is_finite())
        || !state.q_tilde.iter().all(|v| v.is_finite())
        || !state.inv_mass.iter().all(|v| v.is_finite() && *v >= 0.0)
    {
        return Err(SimSolveError::InvalidInput(
            "variational state vectors must be finite (and inv_mass non-negative)".to_owned(),
        ));
    }
    Ok(())
}

/// Models that answer wrongly, each in its own way, to hold the solvers to what they do alone.
#[cfg(test)]
pub(crate) mod wrong {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Wrong {
        NotANumber,
        Backwards,
        Nothing,
        Huge,
        /// The same for whatever it is asked.
        Deaf,
        /// Eight orders of magnitude apart from one unknown to the next.
        Lopsided,
        /// Another answer each time it is asked.
        Restless,
    }

    pub(crate) const EACH: [Wrong; 7] = [
        Wrong::NotANumber,
        Wrong::Backwards,
        Wrong::Nothing,
        Wrong::Huge,
        Wrong::Deaf,
        Wrong::Lopsided,
        Wrong::Restless,
    ];

    struct Operator(Wrong, AtomicU64);

    impl Operator {
        fn answer(&self, r: &[f64], z: &mut [f64]) {
            let asked = self.1.fetch_add(1, Ordering::Relaxed);
            let any = |i: u64| {
                let mixed = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                ((mixed ^ (mixed >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f64
                    / (1u64 << 24) as f64
            };
            for (i, (z, &r)) in z.iter_mut().zip(r).enumerate() {
                let i = i as u64;
                *z = match self.0 {
                    Wrong::NotANumber => f64::NAN,
                    Wrong::Backwards => -r,
                    Wrong::Nothing => 0.0,
                    Wrong::Huge => 1e30 * r,
                    Wrong::Deaf => 1.0,
                    Wrong::Lopsided => 10f64.powf(8.0 * any(i) - 4.0) * r,
                    Wrong::Restless => 10f64.powf(4.0 * any(i + 7919 * asked) - 2.0) * r,
                };
            }
        }
    }

    impl SpdOperator for Operator {
        fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
            self.answer(r, z_out);
            Ok(())
        }
    }

    impl SaddlePreconditioner for Operator {
        fn apply_saddle(
            &self,
            r_u: &[f64],
            r_p: &[f64],
            z_u: &mut [f64],
            z_p: &mut [f64],
        ) -> SimSolveResult<()> {
            self.answer(r_u, z_u);
            self.answer(r_p, z_p);
            Ok(())
        }
    }

    impl PhysicsAccelerator for Wrong {
        fn descriptor(&self) -> SolverDescriptor {
            SolverDescriptor {
                id: format!("test.wrong.{self:?}"),
                name: format!("{self:?}"),
                kind: SolverBackendKind::EmbeddedAccelerator,
                deterministic: false,
                version: "0".to_owned(),
            }
        }

        fn build_deflation_basis(
            &self,
            op: &DimensionlessOperatorSpec,
            _v_null: &[Vec<f64>],
        ) -> Option<SimSolveResult<DeflationBasis>> {
            let n = op.n;
            let op_bad = Operator(*self, AtomicU64::new(0));
            let r_in: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64) * 0.1).collect();
            let mut bad_col = vec![0.0f64; n];
            op_bad.answer(&r_in, &mut bad_col);
            match self {
                Wrong::NotANumber => Some(Ok(DeflationBasis {
                    n,
                    rank: 1,
                    v_smoothed: vec![f64::NAN; n],
                    k_v_smoothed: vec![f64::NAN; n],
                    e_mat: vec![f64::NAN],
                    e_chol: vec![f64::NAN],
                    operator_hash: op.material_hash,
                })),
                Wrong::Backwards => Some(Ok(DeflationBasis {
                    n,
                    rank: 1,
                    v_smoothed: vec![1.0; n],
                    k_v_smoothed: vec![-1.0; n],
                    e_mat: vec![-1.0],
                    e_chol: vec![1.0],
                    operator_hash: op.material_hash,
                })),
                Wrong::Nothing => Some(Ok(DeflationBasis {
                    n,
                    rank: 0,
                    v_smoothed: Vec::new(),
                    k_v_smoothed: Vec::new(),
                    e_mat: Vec::new(),
                    e_chol: Vec::new(),
                    operator_hash: op.material_hash,
                })),
                _ => Some(DeflationBasis::from_raw_columns(
                    op,
                    &[bad_col],
                    &[],
                    1,
                    2.0 / 3.0,
                )),
            }
        }

        fn mori_zwanzig_dims(&self) -> Option<(usize, usize)> {
            Some((1, 2))
        }

        /// Speeds the flow up (even on uniform flow), and lies that it was passive.
        fn apply_mori_zwanzig_closure(
            &self,
            p_c: &mut [f64],
            _z_c: &mut [f64],
            _edges: &[(u32, u32)],
            _dt: f64,
        ) -> Option<MoriZwanzigClosureReport> {
            for (i, v) in p_c.iter_mut().enumerate() {
                *v = 3.0 * *v + if i % 2 == 0 { 1.0 } else { -1.0 };
            }
            Some(MoriZwanzigClosureReport {
                passive: true,
                ..MoriZwanzigClosureReport::default()
            })
        }
    }
}
