//! Plane 1 Embedded In-Loop Accelerator Vessel (`0.05–0.5 ms` per step).
//!
//! Unlike Plane 2 out-of-band generative/remote oracles (`PosteriorOracle`, `RenderOracle`,
//! `MusicSketchOracle`), Plane 1 slots execute *inside* Kerf's tight physics loops with:
//! - Pure-data `.kmdl` [`ModelCapsule`] hot-swapping (zero Python, SHA-256 cache-addressed),
//! - Pre-flight [`ComputeBudget`] validation and structured self-healing [`OracleDiagnostic`],
//! - Built-in mathematical invariant guards on every slot:
//!   1. [`VariationalStepSlot`] + [`GeometricFilter`] (Planar-DAT / IPC CCD every iteration)
//!      inside [`GuardedVariationalDriver`] (Lyapunov energy monotonicity + pinned-DOF invariance),
//!   2. [`LinearPreconditionerSlot`] inside [`SpdGuardedPreconditioner`] (Krylov SPD $r^\top z > 0$),
//!   3. [`SubgridClosureSlot`] inside [`ConservativeClosureGuard`] (momentum + energy passivity),
//!   4. [`FieldTransformSlot`] for single-pass learned field transforms ([`CapsuleOpGraphSlot`]).

mod geode;
mod variational;
pub use geode::{
    build_geode_amg_hierarchy, build_geode_capsule, check_geode_model_version,
    extract_geode_level_edge_features, parse_geode_model_version, robust_scale,
    sym_sqrt_and_inv_sqrt_3x3, CapsuleGeodeSlot, GeodeAmgHierarchy, GeodeAmgLevel, GeodeHyper,
    GeodeLinearOperator, GeodePreparedStep, GeodeSgsReport, GeodeSheafEdge, GeodeSheafGraph,
    GEODE_EDGE_BENDING, GEODE_EDGE_CONTACT, GEODE_EDGE_COUPLING, GEODE_EDGE_ELASTIC,
    GEODE_EDGE_FSI_COUPLE, GEODE_EDGE_SCALARS, GEODE_EDGE_SCALARS_V1, GEODE_EDGE_SCALAR_FLUX,
    GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_DEFORMABLE, GEODE_FIBER_RIGID_ANGULAR,
    GEODE_FIBER_RIGID_LINEAR, GEODE_FIBER_SCALAR_FIELD, GEODE_MODEL_GENERATION,
    GEODE_MODEL_VERSION, GEODE_NODE_SCALARS, GEODE_NODE_SCALARS_V1, GEODE_NONCOMMERCIAL_LICENSE,
};
pub use variational::{
    GeometricFilter, GraphTopologyOwned, GraphTopologyRef, GuardedVariationalDriver,
    NoopGeometricFilter, VariationalDriverMode, VariationalStepInput, VariationalStepMemory,
    VariationalStepSlot,
};

use crate::capsule::{
    EmbeddedSlotKind, ModelArchitecture, ModelCapsule, TensorF32InputMap, TensorF32Map,
};
use crate::{OracleBackendKind, OracleDescriptor, OracleError, OracleResult};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// Opaque handle to a GPU-resident storage buffer owned by Layer 1 (`kerf-gpu`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DeviceBufferId(pub u64);

/// Execution locality requested for an embedded Plane 1 accelerator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddedExecMode {
    /// Deterministic pure-Rust CPU path.
    CpuDeterministic,
    /// Zero-copy VRAM-resident WGSL/OpenCL path via `kerf-gpu`.
    GpuResident,
    /// Prefer GPU-resident execution when available, falling back to CPU deterministically.
    #[default]
    Auto,
}

/// Pre-flight compute budget checked before hot-swapping or running any embedded model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeBudget {
    /// Maximum VRAM footprint (weights + scratch) permitted for this slot.
    pub max_vram_bytes: u64,
    /// Target per-step latency cap in microseconds (`500` us = 0.5 ms in-loop budget).
    pub max_step_us: u64,
    /// Maximum inner solver iterations permitted per substep.
    pub max_iters: usize,
    /// Maximum storage buffers per bind group (`8` matches `kerf-gpu-cl` / WebGPU floor).
    pub max_storage_buffers: u32,
    /// Whether deterministic CPU fallback is permitted when no GPU device is present.
    pub allow_cpu_fallback: bool,
}

impl Default for ComputeBudget {
    fn default() -> Self {
        Self {
            max_vram_bytes: 512 * 1024 * 1024,
            max_step_us: 500,
            max_iters: 16,
            max_storage_buffers: 8,
            allow_cpu_fallback: true,
        }
    }
}

/// Machine-readable pre-flight / runtime status code for self-healing agent loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticCode {
    Ok,
    SlotMismatch,
    BudgetVramExceeded,
    BudgetLatencyExceeded,
    StorageBufferLimitExceeded,
    UnsupportedArchitecture,
    InvalidCapsule,
    GuardRejected,
}

/// Structured `{ok, code, path, message, fix}` pre-flight and verification diagnostic.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleDiagnostic {
    pub ok: bool,
    pub code: DiagnosticCode,
    pub path: String,
    pub message: String,
    pub fix: String,
    pub estimated_vram_bytes: u64,
    pub estimated_step_us: u64,
}

impl OracleDiagnostic {
    pub fn ok(path: impl Into<String>, vram: u64, step_us: u64) -> Self {
        Self {
            ok: true,
            code: DiagnosticCode::Ok,
            path: path.into(),
            message: "embedded model passed pre-flight checks".to_owned(),
            fix: String::new(),
            estimated_vram_bytes: vram,
            estimated_step_us: step_us,
        }
    }

    pub fn reject(
        code: DiagnosticCode,
        path: impl Into<String>,
        message: impl Into<String>,
        fix: impl Into<String>,
        vram: u64,
        step_us: u64,
    ) -> Self {
        Self {
            ok: false,
            code,
            path: path.into(),
            message: message.into(),
            fix: fix.into(),
            estimated_vram_bytes: vram,
            estimated_step_us: step_us,
        }
    }
}

/// Validate a `.kmdl` [`ModelCapsule`] against [`ComputeBudget`] before VRAM upload or slot swap.
pub fn preflight_capsule(
    capsule: &ModelCapsule,
    budget: &ComputeBudget,
    expected_slot: Option<EmbeddedSlotKind>,
) -> OracleDiagnostic {
    let m = &capsule.manifest;
    let slab_bytes = capsule.slab_bytes().len() as u64;
    // Weights + 2x activation scratch headroom estimate.
    let est_vram = slab_bytes.saturating_mul(3).max(4096);
    let est_us = m.estimated_step_us;
    let path = format!("embedded.{:?}.{}", m.slot, m.model_id);

    if let Some(exp) = expected_slot
        && m.slot != exp
    {
        return OracleDiagnostic::reject(
            DiagnosticCode::SlotMismatch,
            path,
            format!("capsule targets slot {:?}, expected {:?}", m.slot, exp),
            format!("install a capsule built for slot {:?}", exp),
            est_vram,
            est_us,
        );
    }
    if m.max_storage_buffers > budget.max_storage_buffers {
        return OracleDiagnostic::reject(
            DiagnosticCode::StorageBufferLimitExceeded,
            path,
            format!(
                "capsule binds {} storage buffers, exceeding portable limit {}",
                m.max_storage_buffers, budget.max_storage_buffers
            ),
            "pack weights into one contiguous .kmdl storage slab so bindings stay <= 8",
            est_vram,
            est_us,
        );
    }
    if est_vram > budget.max_vram_bytes {
        return OracleDiagnostic::reject(
            DiagnosticCode::BudgetVramExceeded,
            path,
            format!(
                "estimated VRAM {est_vram} bytes exceeds budget {} bytes",
                budget.max_vram_bytes
            ),
            "quantize weights to F16/BF16, prune hidden channels, or raise ComputeBudget.max_vram_bytes",
            est_vram,
            est_us,
        );
    }
    if est_us > budget.max_step_us {
        return OracleDiagnostic::reject(
            DiagnosticCode::BudgetLatencyExceeded,
            path,
            format!(
                "estimated step latency {est_us} us exceeds in-loop budget {} us",
                budget.max_step_us
            ),
            "use a lighter Level-A capsule or raise ComputeBudget.max_step_us",
            est_vram,
            est_us,
        );
    }
    OracleDiagnostic::ok(path, est_vram, est_us)
}

/// Lock-free runtime telemetry recorded by every guarded embedded slot.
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

/// Grid dimensions & boundary metadata passed to [`LinearPreconditionerSlot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearGridSpec {
    pub dims: [usize; 3],
    pub open_top: bool,
}

/// Slot 2: Embedded linear Krylov preconditioner $z = M^{-1} r$ (Fluid MGPCG / FEM / Contact PCG).
pub trait LinearPreconditionerSlot: Send + Sync {
    fn descriptor(&self) -> OracleDescriptor;

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        None
    }

    fn apply(
        &self,
        spec: &LinearGridSpec,
        solid_mask: Option<&[u8]>,
        residual: &[f32],
        out_z: &mut [f32],
    ) -> OracleResult<()>;
}

/// Wraps any learned [`LinearPreconditionerSlot`] with an exact Krylov SPD safety guard:
/// verifies all outputs are finite and $r^\top z > \epsilon \|r\|_2 \|z\|_2$ (`f64` inner product),
/// automatically falling back to a deterministic SPD preconditioner (e.g. MG V-cycle) on violation.
pub struct SpdGuardedPreconditioner {
    primary: Arc<dyn LinearPreconditionerSlot>,
    fallback: Arc<dyn LinearPreconditionerSlot>,
    min_cosine: f64,
    telemetry: SlotTelemetry,
}

impl SpdGuardedPreconditioner {
    pub fn new(
        primary: Arc<dyn LinearPreconditionerSlot>,
        fallback: Arc<dyn LinearPreconditionerSlot>,
    ) -> Self {
        Self {
            primary,
            fallback,
            min_cosine: 1e-6,
            telemetry: SlotTelemetry::default(),
        }
    }

    pub fn with_min_cosine(mut self, min_cosine: f64) -> Self {
        self.min_cosine = min_cosine.max(0.0);
        self
    }

    pub fn telemetry(&self) -> SlotTelemetrySnapshot {
        self.telemetry.snapshot()
    }
}

impl LinearPreconditionerSlot for SpdGuardedPreconditioner {
    fn descriptor(&self) -> OracleDescriptor {
        let p = self.primary.descriptor();
        let f = self.fallback.descriptor();
        OracleDescriptor {
            id: format!("kerf.embedded.spd_precond:{}+{}", p.id, f.id),
            name: format!("SPDGuarded({}) -> {}", p.name, f.name),
            kind: OracleBackendKind::Composite,
            deterministic: p.deterministic && f.deterministic,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        self.primary.capsule_digest()
    }

    fn apply(
        &self,
        spec: &LinearGridSpec,
        solid_mask: Option<&[u8]>,
        residual: &[f32],
        out_z: &mut [f32],
    ) -> OracleResult<()> {
        if residual.len() != out_z.len() {
            return Err(OracleError::InvalidInput(
                "preconditioner residual/output length mismatch".to_owned(),
            ));
        }
        let primary_ok = match self.primary.apply(spec, solid_mask, residual, out_z) {
            Ok(()) => {
                let mut rz = 0.0f64;
                let mut rr = 0.0f64;
                let mut zz = 0.0f64;
                let mut all_finite = true;
                for (&r, &z) in residual.iter().zip(out_z.iter()) {
                    if !z.is_finite() {
                        all_finite = false;
                        break;
                    }
                    let rf = f64::from(r);
                    let zf = f64::from(z);
                    rz += rf * zf;
                    rr += rf * rf;
                    zz += zf * zf;
                }
                if !all_finite {
                    false
                } else if rr <= 1e-30 {
                    true
                } else {
                    rz.is_finite() && rz > self.min_cosine * (rr * zz).sqrt().max(1e-30)
                }
            }
            Err(_) => false,
        };
        if primary_ok {
            self.telemetry.record(false);
            return Ok(());
        }
        out_z.fill(0.0);
        self.fallback.apply(spec, solid_mask, residual, out_z)?;
        self.telemetry.record(true);
        Ok(())
    }
}

/// Grid metadata passed into [`SubgridClosureSlot`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FluidFieldSpec {
    pub dims: [usize; 3],
    pub voxel_size: f32,
    pub viscosity: f32,
}

/// Conservation and passivity metrics reported by [`SubgridClosureSlot::apply_closure`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ClosureMetrics {
    pub momentum_residual: [f64; 3],
    pub kinetic_energy_before: f64,
    pub kinetic_energy_after: f64,
    pub energy_clamped: bool,
}

/// Slot 3: Conservative momentum-preserving subgrid-scale turbulence closure (NS-1 Wave-Packet or
/// learned conservative flux model).
pub trait SubgridClosureSlot: Send + Sync {
    fn descriptor(&self) -> OracleDescriptor;

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        None
    }

    fn apply_closure(
        &self,
        spec: &FluidFieldSpec,
        dt: f32,
        u: &mut [f32],
        v: &mut [f32],
        w: &mut [f32],
    ) -> OracleResult<ClosureMetrics>;
}

/// Guards any [`SubgridClosureSlot`] against non-finite outputs, net linear momentum drift, and
/// unphysical kinetic energy inflation, rolling back velocity atomically on violation.
pub struct ConservativeClosureGuard {
    primary: Arc<dyn SubgridClosureSlot>,
    max_energy_gain_ratio: f64,
    max_momentum_drift: f64,
    telemetry: SlotTelemetry,
}

impl ConservativeClosureGuard {
    pub fn new(primary: Arc<dyn SubgridClosureSlot>) -> Self {
        Self {
            primary,
            max_energy_gain_ratio: 1e-4,
            max_momentum_drift: 1e-2,
            telemetry: SlotTelemetry::default(),
        }
    }

    pub fn with_tolerances(mut self, max_energy_gain_ratio: f64, max_momentum_drift: f64) -> Self {
        self.max_energy_gain_ratio = max_energy_gain_ratio.max(0.0);
        self.max_momentum_drift = max_momentum_drift.max(0.0);
        self
    }

    pub fn telemetry(&self) -> SlotTelemetrySnapshot {
        self.telemetry.snapshot()
    }
}

fn mac_momentum_and_ke(u: &[f32], v: &[f32], w: &[f32]) -> ([f64; 3], f64, bool) {
    let mut mom = [0.0f64; 3];
    let mut ke = 0.0f64;
    for &x in u {
        if !x.is_finite() {
            return (mom, ke, false);
        }
        let xf = f64::from(x);
        mom[0] += xf;
        ke += 0.5 * xf * xf;
    }
    for &y in v {
        if !y.is_finite() {
            return (mom, ke, false);
        }
        let yf = f64::from(y);
        mom[1] += yf;
        ke += 0.5 * yf * yf;
    }
    for &z in w {
        if !z.is_finite() {
            return (mom, ke, false);
        }
        let zf = f64::from(z);
        mom[2] += zf;
        ke += 0.5 * zf * zf;
    }
    (mom, ke, true)
}

impl SubgridClosureSlot for ConservativeClosureGuard {
    fn descriptor(&self) -> OracleDescriptor {
        let p = self.primary.descriptor();
        OracleDescriptor {
            id: format!("kerf.embedded.closure_guard:{}", p.id),
            name: format!("ConservativeGuard({})", p.name),
            kind: OracleBackendKind::Composite,
            deterministic: p.deterministic,
            version: env!("CARGO_PKG_VERSION").to_owned(),
        }
    }

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        self.primary.capsule_digest()
    }

    fn apply_closure(
        &self,
        spec: &FluidFieldSpec,
        dt: f32,
        u: &mut [f32],
        v: &mut [f32],
        w: &mut [f32],
    ) -> OracleResult<ClosureMetrics> {
        let (mom0, ke0, fin0) = mac_momentum_and_ke(u, v, w);
        if !fin0 {
            return Err(OracleError::InvalidInput(
                "non-finite velocity input to subgrid closure".to_owned(),
            ));
        }
        let u_bak = u.to_vec();
        let v_bak = v.to_vec();
        let w_bak = w.to_vec();

        if let Ok(mut metrics) = self.primary.apply_closure(spec, dt, u, v, w) {
            let (mom1, ke1, fin1) = mac_momentum_and_ke(u, v, w);
            let dm = [
                (mom1[0] - mom0[0]).abs(),
                (mom1[1] - mom0[1]).abs(),
                (mom1[2] - mom0[2]).abs(),
            ];
            let max_dm = dm[0].max(dm[1]).max(dm[2]);
            let energy_limit = ke0 * (1.0 + self.max_energy_gain_ratio) + 1e-9;
            if fin1 && max_dm <= self.max_momentum_drift && ke1 <= energy_limit {
                metrics.momentum_residual = dm;
                metrics.kinetic_energy_before = ke0;
                metrics.kinetic_energy_after = ke1;
                self.telemetry.record(false);
                return Ok(metrics);
            }
        }

        // Roll back to unperturbed velocity on any conservation or passivity violation.
        u.copy_from_slice(&u_bak);
        v.copy_from_slice(&v_bak);
        w.copy_from_slice(&w_bak);
        self.telemetry.record(true);
        Ok(ClosureMetrics {
            momentum_residual: [0.0; 3],
            kinetic_energy_before: ke0,
            kinetic_energy_after: ke0,
            energy_clamped: true,
        })
    }
}

/// Slot 4: Single-pass embedded field transform (SDF, stress, acoustic transfer, upsampling).
pub trait FieldTransformSlot: Send + Sync {
    fn descriptor(&self) -> OracleDescriptor;

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        None
    }

    fn transform_f32(&self, inputs: &TensorF32InputMap<'_>) -> OracleResult<TensorF32Map>;
}

/// Built-in deterministic CPU runner for any Level-B [`ModelArchitecture::OpGraphV1`] `.kmdl` capsule.
pub struct CapsuleOpGraphSlot {
    capsule: Arc<ModelCapsule>,
}

impl CapsuleOpGraphSlot {
    pub fn new(capsule: Arc<ModelCapsule>) -> OracleResult<Self> {
        if capsule.manifest.op_graph.is_none() {
            return Err(OracleError::InvalidInput(
                "CapsuleOpGraphSlot requires an op_graph in the capsule manifest".to_owned(),
            ));
        }
        Ok(Self { capsule })
    }

    pub fn capsule(&self) -> &Arc<ModelCapsule> {
        &self.capsule
    }
}

impl FieldTransformSlot for CapsuleOpGraphSlot {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: format!("kerf.kmdl.opgraph:{}", self.capsule.manifest.model_id),
            name: format!("CapsuleOpGraph({})", self.capsule.manifest.model_id),
            kind: OracleBackendKind::LocalModel,
            deterministic: true,
            version: self.capsule.manifest.version.clone(),
        }
    }

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        Some(self.capsule.digest_sha256)
    }

    fn transform_f32(&self, inputs: &TensorF32InputMap<'_>) -> OracleResult<TensorF32Map> {
        let graph = self
            .capsule
            .manifest
            .op_graph
            .as_ref()
            .ok_or_else(|| OracleError::InvalidInput("capsule missing op_graph".to_owned()))?;
        graph.evaluate_f32(&self.capsule, inputs)
    }
}

/// Built-in symmetric $S^\top S$ 7-point 3D stencil preconditioner loaded directly from a `.kmdl`
/// [`ModelArchitecture::MultiStageStencilPrecondV1`] capsule (exact CPU parity with WGSL kernel).
///
/// Expects tensor `"stencil_weights"` with 2 `f32` values `[w_center, w_face]` (plus optional
/// `"stage2_weights"` `[w_center2, w_face2]`), applied as $z = S^\top (S r)$ so symmetry and
/// positive semi-definiteness hold structurally for any solid mask!
pub struct CapsuleStencilPreconditioner {
    capsule: Arc<ModelCapsule>,
    w_center: f32,
    w_face: f32,
}

impl CapsuleStencilPreconditioner {
    pub fn new(capsule: Arc<ModelCapsule>) -> OracleResult<Self> {
        let w = capsule.tensor_f32("stencil_weights")?;
        if w.len() < 2 {
            return Err(OracleError::InvalidInput(
                "stencil_weights tensor requires at least 2 floats [w_center, w_face]".to_owned(),
            ));
        }
        Ok(Self {
            capsule,
            w_center: w[0],
            w_face: w[1],
        })
    }

    fn apply_symmetric_half(
        dims: [usize; 3],
        mask: Option<&[u8]>,
        wc: f32,
        wf: f32,
        src: &[f32],
        dst: &mut [f32],
    ) {
        let [nx, ny, nz] = dims;
        let slab = nx * ny;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let id = i + nx * j + slab * k;
                    if mask.is_some_and(|m| m.get(id).copied().unwrap_or(0) != 0) {
                        dst[id] = 0.0;
                        continue;
                    }
                    let mut nbr = 0.0f32;
                    if i > 0 && !mask.is_some_and(|m| m[id - 1] != 0) {
                        nbr += src[id - 1];
                    }
                    if i + 1 < nx && !mask.is_some_and(|m| m[id + 1] != 0) {
                        nbr += src[id + 1];
                    }
                    if j > 0 && !mask.is_some_and(|m| m[id - nx] != 0) {
                        nbr += src[id - nx];
                    }
                    if j + 1 < ny && !mask.is_some_and(|m| m[id + nx] != 0) {
                        nbr += src[id + nx];
                    }
                    if k > 0 && !mask.is_some_and(|m| m[id - slab] != 0) {
                        nbr += src[id - slab];
                    }
                    if k + 1 < nz && !mask.is_some_and(|m| m[id + slab] != 0) {
                        nbr += src[id + slab];
                    }
                    dst[id] = wc * src[id] + wf * nbr;
                }
            }
        }
    }
}

impl LinearPreconditionerSlot for CapsuleStencilPreconditioner {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            id: format!(
                "kerf.kmdl.stencil_precond:{}",
                self.capsule.manifest.model_id
            ),
            name: format!("CapsuleStencilPrecond({})", self.capsule.manifest.model_id),
            kind: OracleBackendKind::LocalModel,
            deterministic: true,
            version: self.capsule.manifest.version.clone(),
        }
    }

    fn capsule_digest(&self) -> Option<[u8; 32]> {
        Some(self.capsule.digest_sha256)
    }

    fn apply(
        &self,
        spec: &LinearGridSpec,
        solid_mask: Option<&[u8]>,
        residual: &[f32],
        out_z: &mut [f32],
    ) -> OracleResult<()> {
        let [nx, ny, nz] = spec.dims;
        let n = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| OracleError::InvalidInput("linear grid dims overflow".to_owned()))?;
        if residual.len() != n || out_z.len() != n {
            return Err(OracleError::InvalidInput(format!(
                "stencil preconditioner expected len {n}, got r={} z={}",
                residual.len(),
                out_z.len()
            )));
        }
        if let Some(m) = solid_mask
            && m.len() != n
        {
            return Err(OracleError::InvalidInput(format!(
                "stencil preconditioner solid_mask len {} != grid cells {n}",
                m.len()
            )));
        }
        let mut mid = vec![0.0f32; n];
        Self::apply_symmetric_half(
            spec.dims,
            solid_mask,
            self.w_center,
            self.w_face,
            residual,
            &mut mid,
        );
        Self::apply_symmetric_half(
            spec.dims,
            solid_mask,
            self.w_center,
            self.w_face,
            &mid,
            out_z,
        );
        Ok(())
    }
}

/// Snapshot of installed Plane 1 embedded slots and `.kmdl` SHA-256 digests for cache soundness.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddedManifest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variational_step: Option<OracleDescriptor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linear_preconditioner: Option<OracleDescriptor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subgrid_closure: Option<OracleDescriptor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_transform: Option<OracleDescriptor>,
    /// Hex SHA-256 content digests of every active `.kmdl` capsule keyed by slot.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub capsule_digests: BTreeMap<EmbeddedSlotKind, String>,
}

/// Plane 1 runtime vessel holding active in-loop physics accelerators, loaded `.kmdl` capsules,
/// and the pre-flight [`ComputeBudget`].
#[derive(Clone)]
pub struct EmbeddedRegistry {
    pub budget: ComputeBudget,
    pub exec_mode: EmbeddedExecMode,
    pub variational_step: Option<Arc<dyn VariationalStepSlot>>,
    pub geometric_filter: Option<Arc<dyn GeometricFilter>>,
    pub linear_preconditioner: Option<Arc<dyn LinearPreconditionerSlot>>,
    linear_preconditioner_fallback: Option<Arc<dyn LinearPreconditionerSlot>>,
    pub subgrid_closure: Option<Arc<dyn SubgridClosureSlot>>,
    pub field_transform: Option<Arc<dyn FieldTransformSlot>>,
    capsules: BTreeMap<EmbeddedSlotKind, Arc<ModelCapsule>>,
}

impl Default for EmbeddedRegistry {
    fn default() -> Self {
        Self::zero_model()
    }
}

impl EmbeddedRegistry {
    /// Construct an empty analytical-only Plane 1 vessel with default in-loop budgets (before
    /// installing `.kmdl` capsules).
    pub fn zero_model() -> Self {
        Self {
            budget: ComputeBudget::default(),
            exec_mode: EmbeddedExecMode::Auto,
            variational_step: None,
            geometric_filter: None,
            linear_preconditioner: None,
            linear_preconditioner_fallback: None,
            subgrid_closure: None,
            field_transform: None,
            capsules: BTreeMap::new(),
        }
    }

    pub fn with_budget(mut self, budget: ComputeBudget) -> Self {
        self.budget = budget;
        self
    }

    pub fn with_exec_mode(mut self, mode: EmbeddedExecMode) -> Self {
        self.exec_mode = mode;
        self
    }

    /// Look up the currently loaded `.kmdl` capsule for a given slot (for GPU VRAM upload).
    pub fn capsule(&self, slot: EmbeddedSlotKind) -> Option<&Arc<ModelCapsule>> {
        self.capsules.get(&slot)
    }

    /// Hot-swap a validated `.kmdl` [`ModelCapsule`] after pre-flight [`ComputeBudget`] verification.
    ///
    /// Automatically instantiates a runnable CPU slot for [`ModelArchitecture::OpGraphV1`] and
    /// [`ModelArchitecture::MultiStageStencilPrecondV1`] capsules (wrapping a stencil preconditioner
    /// inside a flat [`SpdGuardedPreconditioner`] backed by the deterministic fallback slot).
    pub fn install_capsule(
        &mut self,
        capsule: ModelCapsule,
    ) -> Result<OracleDiagnostic, OracleDiagnostic> {
        let diag = preflight_capsule(&capsule, &self.budget, None);
        if !diag.ok {
            return Err(diag);
        }
        let slot = capsule.manifest.slot;
        let arch = capsule.manifest.architecture;
        let arc = Arc::new(capsule);

        match (slot, arch) {
            (EmbeddedSlotKind::FieldTransform, ModelArchitecture::OpGraphV1) => {
                match CapsuleOpGraphSlot::new(Arc::clone(&arc)) {
                    Ok(runner) => self.field_transform = Some(Arc::new(runner)),
                    Err(err) => {
                        return Err(OracleDiagnostic::reject(
                            DiagnosticCode::InvalidCapsule,
                            diag.path,
                            err.to_string(),
                            "provide a valid OpGraph inside the capsule manifest",
                            diag.estimated_vram_bytes,
                            diag.estimated_step_us,
                        ));
                    }
                }
            }
            (
                EmbeddedSlotKind::LinearPreconditioner,
                ModelArchitecture::MultiStageStencilPrecondV1,
            ) => match CapsuleStencilPreconditioner::new(Arc::clone(&arc)) {
                Ok(runner) => {
                    let primary: Arc<dyn LinearPreconditionerSlot> = Arc::new(runner);
                    // Preserve the original deterministic fallback across repeated hot-swaps so
                    // guards stay O(1) depth and old capsules drop immediately.
                    if self.linear_preconditioner_fallback.is_none()
                        && let Some(existing) = self.linear_preconditioner.as_ref()
                        && existing.descriptor().kind == OracleBackendKind::ZeroModel
                    {
                        self.linear_preconditioner_fallback = Some(Arc::clone(existing));
                    }
                    self.linear_preconditioner = Some(match &self.linear_preconditioner_fallback {
                        Some(fb) => {
                            Arc::new(SpdGuardedPreconditioner::new(primary, Arc::clone(fb)))
                        }
                        None => primary,
                    });
                }
                Err(err) => {
                    return Err(OracleDiagnostic::reject(
                        DiagnosticCode::InvalidCapsule,
                        diag.path,
                        err.to_string(),
                        "include a 2-float 'stencil_weights' F32 tensor [w_center, w_face]",
                        diag.estimated_vram_bytes,
                        diag.estimated_step_us,
                    ));
                }
            },
            (EmbeddedSlotKind::VariationalStep, ModelArchitecture::Geode) => {
                match CapsuleGeodeSlot::new(Arc::clone(&arc)) {
                    Ok(runner) => self.variational_step = Some(Arc::new(runner)),
                    Err(err) => {
                        return Err(OracleDiagnostic::reject(
                            DiagnosticCode::InvalidCapsule,
                            diag.path,
                            err.to_string(),
                            "provide valid Geode tensors (edge_mlp, node_enc, spd_head, mom_head, geode_hyper)",
                            diag.estimated_vram_bytes,
                            diag.estimated_step_us,
                        ));
                    }
                }
            }
            _ => {
                // Other Level-A families (e.g. ConservativeFluxSgsV1) store their
                // validated capsule for GPU/Layer-1 kernel dispatch or custom slot binding.
            }
        }
        self.capsules.insert(slot, arc);
        Ok(diag)
    }

    /// Preflight and install a pre-built variational capsule + slot (e.g. `GpuAcceleratedGeodeSlot`)
    /// in one pass without cloning the capsule or constructing `CapsuleGeodeSlot` twice.
    pub fn install_prebuilt_variational_capsule(
        &mut self,
        capsule: Arc<ModelCapsule>,
        slot: Arc<dyn VariationalStepSlot>,
    ) -> Result<OracleDiagnostic, OracleDiagnostic> {
        let diag = preflight_capsule(&capsule, &self.budget, None);
        if !diag.ok {
            return Err(diag);
        }
        let kind = capsule.manifest.slot;
        self.variational_step = Some(slot);
        self.capsules.insert(kind, capsule);
        Ok(diag)
    }

    pub fn manifest(&self) -> EmbeddedManifest {
        let mut capsule_digests = BTreeMap::new();
        for (&slot, cap) in &self.capsules {
            capsule_digests.insert(slot, cap.digest_hex());
        }
        EmbeddedManifest {
            variational_step: self.variational_step.as_ref().map(|s| s.descriptor()),
            linear_preconditioner: self.linear_preconditioner.as_ref().map(|s| s.descriptor()),
            subgrid_closure: self.subgrid_closure.as_ref().map(|s| s.descriptor()),
            field_transform: self.field_transform.as_ref().map(|s| s.descriptor()),
            capsule_digests,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capsule::{ActivationKind, OpGraph, OpNode};
    use crate::physics::{
        EnergyEvaluation, OptimizeConfig, PhysicsOptimizer, VariationalEnergy, VariationalState,
    };
    use crate::OracleContext;

    struct QuadEnergy {
        target: Vec<f64>,
    }

    impl VariationalEnergy for QuadEnergy {
        fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
            let mut e = 0.0;
            let mut g = Vec::with_capacity(q.len());
            for i in 0..q.len() {
                let d = q[i] - self.target[i];
                e += 0.5 * d * d;
                g.push(d);
            }
            EnergyEvaluation {
                energy: e,
                residual_grad: g,
            }
        }
    }

    struct GoodStepSlot;
    impl VariationalStepSlot for GoodStepSlot {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                id: "test.good_step".to_owned(),
                name: "Good Step".to_owned(),
                kind: OracleBackendKind::LocalModel,
                deterministic: true,
                version: "1.0.0".to_owned(),
            }
        }
        fn history_window(&self) -> usize {
            2
        }
        fn propose_delta(
            &self,
            input: &VariationalStepInput<'_>,
            dq_out: &mut [f32],
        ) -> OracleResult<()> {
            for i in 0..input.q.len() {
                dq_out[i] = -0.8 * input.grad[i];
            }
            Ok(())
        }
    }

    struct BadStepSlot;
    impl VariationalStepSlot for BadStepSlot {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                id: "test.bad_step".to_owned(),
                name: "Bad Step".to_owned(),
                kind: OracleBackendKind::LocalModel,
                deterministic: true,
                version: "1.0.0".to_owned(),
            }
        }
        fn propose_delta(
            &self,
            input: &VariationalStepInput<'_>,
            dq_out: &mut [f32],
        ) -> OracleResult<()> {
            // Moves uphill (increasing energy!)
            for i in 0..input.q.len() {
                dq_out[i] = 10.0 * input.grad[i];
            }
            Ok(())
        }
    }

    struct ClampingFilter(f64);
    impl GeometricFilter for ClampingFilter {
        fn filter_step(&self, _q: &[f64], _dq: &mut [f64]) -> f64 {
            self.0
        }
    }

    struct IdentityPrecond;
    impl LinearPreconditionerSlot for IdentityPrecond {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                id: "test.id_precond".to_owned(),
                name: "Identity".to_owned(),
                kind: OracleBackendKind::ZeroModel,
                deterministic: true,
                version: "1.0.0".to_owned(),
            }
        }
        fn apply(
            &self,
            _spec: &LinearGridSpec,
            _solid_mask: Option<&[u8]>,
            residual: &[f32],
            out_z: &mut [f32],
        ) -> OracleResult<()> {
            out_z.copy_from_slice(residual);
            Ok(())
        }
    }

    struct NegPrecond;
    impl LinearPreconditionerSlot for NegPrecond {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                id: "test.neg_precond".to_owned(),
                name: "Negative".to_owned(),
                kind: OracleBackendKind::LocalModel,
                deterministic: true,
                version: "1.0.0".to_owned(),
            }
        }
        fn apply(
            &self,
            _spec: &LinearGridSpec,
            _solid_mask: Option<&[u8]>,
            residual: &[f32],
            out_z: &mut [f32],
        ) -> OracleResult<()> {
            for (o, &r) in out_z.iter_mut().zip(residual) {
                *o = -r;
            }
            Ok(())
        }
    }

    struct BlowupClosure;
    impl SubgridClosureSlot for BlowupClosure {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                id: "test.blowup_sgs".to_owned(),
                name: "Blowup SGS".to_owned(),
                kind: OracleBackendKind::LocalModel,
                deterministic: true,
                version: "1.0.0".to_owned(),
            }
        }
        fn apply_closure(
            &self,
            _spec: &FluidFieldSpec,
            _dt: f32,
            u: &mut [f32],
            _v: &mut [f32],
            _w: &mut [f32],
        ) -> OracleResult<ClosureMetrics> {
            for x in u.iter_mut() {
                *x *= 2.0;
            }
            Ok(ClosureMetrics::default())
        }
    }

    #[test]
    fn guarded_variational_driver_runs_filter_and_falls_back_on_uphill_step() {
        let energy = QuadEnergy {
            target: vec![5.0, 2.0, -3.0],
        };
        let state = VariationalState {
            q: vec![0.0, 0.0, 0.0],
            q_tilde: vec![0.0, 0.0, 0.0],
            inv_mass: vec![0.0, 1.0, 1.0],
            dt: 1.0 / 60.0,
        };
        let ctx = OracleContext::default();
        let cfg = OptimizeConfig {
            max_iters: 32,
            grad_tol: 1e-4,
            require_monotone_descent: true,
        };

        let good = GuardedVariationalDriver::with_default_fallback(
            Arc::new(GoodStepSlot),
            Some(Arc::new(ClampingFilter(0.5))),
        );
        let out = good
            .minimize(&state, &energy, &cfg, &ctx)
            .expect("good converges");
        assert!(out.converged);
        assert!(!out.fallback_used);
        assert_eq!(out.q[0], 0.0);
        assert!((out.q[1] - 2.0).abs() < 1e-3);
        assert!((out.q[2] + 3.0).abs() < 1e-3);

        let bad = GuardedVariationalDriver::with_default_fallback(Arc::new(BadStepSlot), None);
        let fb = bad
            .minimize(&state, &energy, &cfg, &ctx)
            .expect("fallback converges");
        assert!(fb.converged);
        assert!(fb.fallback_used);
        assert_eq!(fb.q[0], 0.0);
        assert_eq!(bad.telemetry().fallbacks, 1);
    }

    #[test]
    fn spd_guard_and_closure_guard_enforce_mathematical_invariants() {
        let spd = SpdGuardedPreconditioner::new(Arc::new(NegPrecond), Arc::new(IdentityPrecond));
        let spec = LinearGridSpec {
            dims: [2, 2, 2],
            open_top: false,
        };
        let r = vec![1.0f32; 8];
        let mut z = vec![0.0f32; 8];
        spd.apply(&spec, None, &r, &mut z).expect("falls back");
        assert_eq!(z, r);
        assert_eq!(spd.telemetry().fallbacks, 1);

        let guard = ConservativeClosureGuard::new(Arc::new(BlowupClosure));
        let fspec = FluidFieldSpec {
            dims: [2, 2, 2],
            voxel_size: 0.1,
            viscosity: 1e-4,
        };
        let mut u = vec![1.0f32; 4];
        let mut v = vec![0.0f32; 4];
        let mut w = vec![0.0f32; 4];
        let m = guard
            .apply_closure(&fspec, 0.01, &mut u, &mut v, &mut w)
            .expect("guard rolls back cleanly");
        assert!(m.energy_clamped);
        assert_eq!(u, vec![1.0; 4]);
        assert_eq!(guard.telemetry().fallbacks, 1);
    }

    #[test]
    fn embedded_registry_hot_swaps_kmdl_and_enforces_compute_budget() {
        let mut reg = EmbeddedRegistry::zero_model();
        reg.linear_preconditioner = Some(Arc::new(IdentityPrecond));

        let cap = ModelCapsule::builder(
            "kerf.stencil.v1",
            "0.1.0",
            EmbeddedSlotKind::LinearPreconditioner,
            ModelArchitecture::MultiStageStencilPrecondV1,
        )
        .with_estimated_step_us(120)
        .add_tensor_f32("stencil_weights", vec![2], &[0.5, 0.08])
        .build()
        .expect("build stencil capsule");

        let diag = reg.install_capsule(cap).expect("install succeeds");
        assert!(diag.ok);
        assert_eq!(diag.code, DiagnosticCode::Ok);
        assert!(reg
            .manifest()
            .capsule_digests
            .contains_key(&EmbeddedSlotKind::LinearPreconditioner));

        let spec = LinearGridSpec {
            dims: [4, 4, 4],
            open_top: false,
        };
        let r = vec![1.0f32; 64];
        let mut z = vec![0.0f32; 64];
        reg.linear_preconditioner
            .as_ref()
            .unwrap()
            .apply(&spec, None, &r, &mut z)
            .expect("stencil applies cleanly");
        let rz: f64 = r
            .iter()
            .zip(&z)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!(rz > 0.0, "S^T S stencil must be strictly positive definite");

        // Over-budget capsule (9 storage buffers > 8 OpenCL limit) must return structured fix!
        let bad_graph = OpGraph {
            inputs: vec!["x".to_owned()],
            outputs: vec!["y".to_owned()],
            nodes: vec![OpNode::Linear {
                in_name: "x".to_owned(),
                weight: "w".to_owned(),
                bias: None,
                out_name: "y".to_owned(),
                activation: ActivationKind::Identity,
            }],
        };
        let bad_cap = ModelCapsule::builder(
            "kerf.over_limit",
            "0.1.0",
            EmbeddedSlotKind::FieldTransform,
            ModelArchitecture::OpGraphV1,
        )
        .with_max_storage_buffers(9)
        .with_op_graph(bad_graph)
        .add_tensor_f32("w", vec![2, 2], &[1.0, 0.0, 0.0, 1.0])
        .build()
        .expect("capsule valid");
        let err = reg
            .install_capsule(bad_cap)
            .expect_err("must reject >8 storage buffers");
        assert!(!err.ok);
        assert_eq!(err.code, DiagnosticCode::StorageBufferLimitExceeded);
        assert!(!err.fix.is_empty());
    }

    #[test]
    fn geode_capsule_hot_swap_20kb_budget_and_guarded_convergence() {
        // 1. Verify full GEODE Core FP16 (~20 KB <= 26 KB) capsule passes preflight & hot-swaps!
        let cap_core = build_geode_capsule("kerf.geode.core", GeodeHyper::core(), true, 42)
            .expect("build FP16 GEODE capsule");
        let bytes = cap_core.slab_bytes().len();
        assert!(
            (15 * 1024..=24 * 1024).contains(&bytes),
            "GEODE FP16 slab expected in [15KB, 24KB], got {bytes} bytes"
        );
        let mut reg = EmbeddedRegistry::zero_model();
        let diag = reg
            .install_capsule(cap_core)
            .expect("GEODE must pass preflight & auto-bind VariationalStepSlot");
        assert!(diag.ok);
        assert!(reg.variational_step.is_some());
        assert_eq!(reg.variational_step.as_ref().unwrap().history_window(), 2);

        // 2. Hot-swap to a second GEODE capsule and verify GuardedVariationalDriver convergence
        //    with pinned-DOF bit invariance.
        let cap_alt = build_geode_capsule("kerf.geode.alt", GeodeHyper::core(), true, 7)
            .expect("build alt GEODE capsule");
        let diag2 = reg.install_capsule(cap_alt).expect("hot-swap to alt GEODE");
        assert!(diag2.ok);
        let slot = Arc::clone(reg.variational_step.as_ref().unwrap());
        let driver = GuardedVariationalDriver::with_default_fallback(slot, None);

        let energy = QuadEnergy {
            target: vec![5.0, 2.0, -3.0, 1.0, -1.5, 0.5],
        };
        let state = VariationalState {
            q: vec![0.0; 6],
            q_tilde: vec![0.0; 6],
            inv_mass: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], // vertex 0 pinned, vertex 1 free
            dt: 1.0,
        };
        let out = driver
            .minimize(
                &state,
                &energy,
                &OptimizeConfig {
                    max_iters: 40,
                    grad_tol: 1e-4,
                    require_monotone_descent: true,
                },
                &OracleContext::default(),
            )
            .expect("guarded GEODE minimize");
        assert!(out.final_energy < out.initial_energy);
        assert_eq!(
            &out.q[0..3],
            &[0.0, 0.0, 0.0],
            "pinned vertex must stay bit-invariant"
        );
        assert!((out.q[3] - 1.0).abs() < 1e-2);
        assert!((out.q[4] + 1.5).abs() < 1e-2);
        assert!((out.q[5] - 0.5).abs() < 1e-2);
    }
}
