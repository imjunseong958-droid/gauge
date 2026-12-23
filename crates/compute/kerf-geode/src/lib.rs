//! First-party GEODE 0006 Physics Accelerator (`kerf-geode`).
//!
//! Owns GEODE's entire vertical slice — code-generated schema & 7-kernel WGSL MLP shaders from
//! `geode/spec.py`, GEODE 0006 Transolver-3 associative/tiled Physics-Token smoothed deflation
//! (`fm.*`), GEODE 0006 Mori–Zwanzig internal-state (`z_c`) 2-hop passive GENERIC closure (`mz.*`),
//! Track 7A Native 6-DOF $SE(3)$ Steiner gauge bundle, Track 8 Adaptive Wilsonian RG hierarchy
//! (`L <= 8`), Track 9/20 2-block SPD Saddle-Point operator, Track 10/19 WKB-aligned Metriplectic
//! SGS closure, Track 11 Anderson–Duffin anisotropic edge sheaf, Track 12 Galerkin Steiner V-cycle,
//! FP64 coarsest Cholesky, and native 1-DOF Grade-0 scalar V-cycle fast path — implementing
//! [`kerf_sim::accel::PhysicsAccelerator`] while keeping `kerf-sim` 100% pure `ZeroModel`.

mod deflation;
mod generated;
#[cfg(feature = "gpu")]
mod gpu;
mod math;
mod operator;
mod prepare;
mod sgs;
mod sheaf_coarsen;
mod sheaf_gauge;
mod sheaf_graph;
mod sheaf_ops;
mod sheaf_rg;
mod weights;

pub use generated::{
    GeodeConfig, GeodeFMConfig, MoriZwanzigConfig, GEODE_AXIOM_COUNT, GEODE_AXIOM_DIFFUSION,
    GEODE_AXIOM_ELASTICITY, GEODE_AXIOM_MAXWELL, GEODE_AXIOM_POISSON, GEODE_AXIOM_REACTION,
    GEODE_AXIOM_STOKES, GEODE_AXIOM_TRANSPORT, GEODE_AXIOM_WAVE, GEODE_COARSEST_REG_FLOOR,
    GEODE_COARSEST_REG_SPAN, GEODE_EDGE_ACOUSTIC_FLUX, GEODE_EDGE_OUT_CHANNELS,
    GEODE_EDGE_RADIATIVE_ANISO, GEODE_EDGE_SCALARS, GEODE_FM_NODE_FEATURES, GEODE_MLP_WGSL,
    GEODE_MODEL_FAMILY, GEODE_MODEL_GENERATION, GEODE_MODEL_VERSION, GEODE_NODE_SCALARS,
    GEODE_NONCOMMERCIAL_LICENSE, GEODE_RG_GAIN_DELTA_MAX, GEODE_RG_GAIN_SCALARS,
    GEODE_SCALE_DELTA_MAX, GEODE_SGS_CLUMPING_MAX, GEODE_SGS_OUT_CHANNELS, GEODE_SGS_SCALARS,
    GEODE_SPD_OUT_CHANNELS, GPU_TENSOR_SLOTS, GPU_TENSOR_SLOT_COUNT,
};
#[cfg(feature = "gpu")]
pub use gpu::GEODE_GPU_MIN_NODES;
pub use operator::{GeodeLinearOperator, GeodeSaddlePointOperator};
pub use sgs::GeodeMetriplecticState;
pub use weights::{
    build_geode_0006_capsule, build_geode_capsule, parse_geode_version, GeodeWeights, SheafWeights,
};

use kerf_kmdl::ModelCapsule;
use kerf_sim::accel::{
    DeflationBasis, DimensionlessOperatorSpec, MeshStepProblem, MoriZwanzigClosureReport,
    PhysicsAccelerator, PhysicsAcceleratorLoader, PhysicsGraph, SaddlePreconditioner,
    SaddleProblem, SimSolveError, SimSolveResult, SolverBackendKind, SolverDescriptor, SpdOperator,
    SubgridClosureReport, SubgridClosureState, ZeroModelAccelerator,
};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Built-in pure GEODE 0006 Nano `.kmdl` capsule compiled directly into `kerf-geode`.
///
/// Contains active `fm.*` (Transolver-3 multi-head deflation) and `mz.*` (Mori–Zwanzig graph
/// passive GENERIC closure) weights with zero legacy 0004 Sheaf weights. Activated automatically
/// by [`init_default_physics_accelerator`] whenever no external capsule is configured via
/// `KERF_GEODE_KMDL` or `~/.kerf/models/`, unless explicitly disabled (`KERF_GEODE_KMDL=off`/`0`).
pub const EMBEDDED_GEODE_NANO_KMDL: &[u8] = include_bytes!("../models/geode_nano.kmdl");

/// Parse and SHA-256-verify the built-in GEODE 0006 Nano [`ModelCapsule`].
pub fn embedded_nano_capsule() -> Result<ModelCapsule, String> {
    ModelCapsule::from_bytes(EMBEDDED_GEODE_NANO_KMDL).map_err(|e| e.to_string())
}

/// Ordered GEODE capsule filenames searched inside `~/.kerf/models/`.
///
/// An explicit `geode.kmdl` wins first, followed by higher-capacity capsules down to `geode_nano.kmdl`.
pub const GEODE_DEFAULT_FILENAMES: &[&str] = &[
    "geode.kmdl",
    "geode_pro.kmdl",
    "geode_core.kmdl",
    "geode_spd_core.kmdl",
    "geode_nano.kmdl",
];

/// Locate the highest-priority GEODE `.kmdl` capsule inside `models_dir`.
pub fn resolve_default_geode_kmdl_in(models_dir: &Path) -> Option<PathBuf> {
    GEODE_DEFAULT_FILENAMES
        .iter()
        .map(|name| models_dir.join(name))
        .find(|p| p.is_file())
}

/// Locate an installed GEODE `.kmdl` capsule (`KERF_GEODE_KMDL`, or the first existing file in
/// `~/.kerf/models/{geode,geode_pro,geode_core,geode_spd_core,geode_nano}.kmdl` via
/// [`kerf_paths::user_dir`]). Returns `None` when disabled (`KERF_GEODE_KMDL=off`/`0`) or absent.
pub fn resolve_default_geode_kmdl() -> Option<PathBuf> {
    if let Some(val) = std::env::var_os("KERF_GEODE_KMDL") {
        let s = val.to_string_lossy();
        if s.is_empty() || s.eq_ignore_ascii_case("off") || s == "0" {
            return None;
        }
        let p = PathBuf::from(val);
        return p.is_file().then_some(p);
    }
    kerf_paths::user_dir().and_then(|d| resolve_default_geode_kmdl_in(&d.join("models")))
}

/// Standalone GEODE 0006 runtime implementing [`kerf_sim::accel::PhysicsAccelerator`] with
/// automatic GPU VRAM offload for large Sheaf graphs (`num_nodes >= GEODE_GPU_MIN_NODES`) and
/// exact deterministic CPU execution.
pub struct GeodeRuntime {
    weights: Arc<GeodeWeights>,
    #[cfg(feature = "gpu")]
    gpu: gpu::GeodeGpuRunner,
}

impl GeodeRuntime {
    /// Construct a validated GEODE 0006 runtime from a verified [`ModelCapsule`].
    pub fn from_capsule(capsule: Arc<ModelCapsule>) -> Result<Self, String> {
        let weights = Arc::new(GeodeWeights::from_capsule(&capsule)?);
        Ok(Self {
            weights,
            #[cfg(feature = "gpu")]
            gpu: gpu::GeodeGpuRunner::new(capsule),
        })
    }

    /// Read, SHA-256-verify, and instantiate a GEODE 0006 `.kmdl` capsule from disk.
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let capsule = ModelCapsule::from_file(path).map_err(|e| e.to_string())?;
        Self::from_capsule(Arc::new(capsule))
    }

    /// SHA-256-verify and instantiate the built-in pure GEODE 0006 Nano runtime.
    pub fn embedded_nano() -> Result<Self, String> {
        let capsule = embedded_nano_capsule()?;
        Self::from_capsule(Arc::new(capsule))
    }

    #[inline]
    pub fn weights(&self) -> &GeodeWeights {
        &self.weights
    }

    #[inline]
    pub fn config(&self) -> GeodeConfig {
        self.weights.cfg
    }

    fn finish_prepared_operator(
        &self,
        sheaf: &SheafWeights,
        prep: prepare::GeodePreparedOp,
    ) -> GeodeLinearOperator {
        #[cfg(feature = "gpu")]
        if prep.hierarchy.levels[0].num_nodes >= gpu::GEODE_GPU_MIN_NODES
            && let Some((edge_w, spd_raw)) = self.gpu.run_level0(&self.weights, &prep)
        {
            return prepare::finish_operator_with_level0(
                &self.weights,
                sheaf,
                prep,
                edge_w,
                &spd_raw,
            );
        }
        prepare::build_operator_cpu(&self.weights, sheaf, prep)
    }

    /// Build a strictly residual-free concrete [`GeodeLinearOperator`] over `graph` when optional
    /// Sheaf weights are present; returns `None` for pure GEODE 0006 (`fm.*` + `mz.*`) capsules.
    pub fn build_operator_from_graph(
        &self,
        graph: &PhysicsGraph,
        _g_phys: &[[f32; 3]],
        _g_ang: Option<&[[f32; 3]]>,
    ) -> Option<GeodeLinearOperator> {
        let sheaf = self.weights.sheaf.as_ref()?;
        let prep = prepare::prepare_operator_from_physics_graph(&self.weights, graph);
        Some(self.finish_prepared_operator(sheaf, prep))
    }

    /// Build a strictly residual-free concrete [`GeodeLinearOperator`] for a mesh variational step
    /// when optional Sheaf weights are present; returns `None` for pure GEODE 0006 capsules.
    pub fn build_operator_from_mesh(
        &self,
        problem: &MeshStepProblem<'_>,
    ) -> Option<GeodeLinearOperator> {
        let sheaf = self.weights.sheaf.as_ref()?;
        let prep = prepare::prepare_operator_from_mesh_step(&self.weights, problem);
        Some(self.finish_prepared_operator(sheaf, prep))
    }

    /// Build a Track 9 [`GeodeSaddlePointOperator`] sharing this runtime's Sheaf weights across
    /// both primal and dual graphs; returns `None` for pure GEODE 0006 capsules.
    pub fn build_saddle_operator(
        &self,
        problem: &SaddleProblem<'_>,
    ) -> Option<GeodeSaddlePointOperator> {
        let op_primal = self.build_operator_from_graph(
            problem.primal_graph,
            problem.primal_residual,
            problem.primal_ang_residual,
        )?;
        let op_dual = self.build_operator_from_graph(
            problem.dual_graph,
            problem.dual_residual,
            problem.dual_ang_residual,
        )?;
        Some(GeodeSaddlePointOperator::new(
            op_primal,
            op_dual,
            problem.dual_graph.num_nodes,
        ))
    }

    /// Evaluate the raw `GeodeFM` Transolver-3 forward pass (unsmoothed `V_theta` columns) when
    /// `fm.*` weights are loaded.
    pub fn eval_fm_raw_basis(
        &self,
        feats_12: &[f32],
        num_nodes: usize,
        axiom_mask: kerf_sim::accel::AxiomMask,
    ) -> Option<Vec<Vec<f64>>> {
        let fm = self.weights.fm.as_ref()?;
        Some(deflation::forward_fm_raw_cpu(
            fm, feats_12, num_nodes, axiom_mask,
        ))
    }

    /// Apply Track 10 WKB-aligned Metriplectic `(L, M, e_sgs)` closure with optional per-brick
    /// wavevector `k_wave`.
    pub fn apply_subgrid_closure_with_wkb(
        &self,
        u_bricks: &mut [[f32; 3]],
        edges: &[(u32, u32, [f32; 3], f32)],
        k_wave: Option<&[[f32; 3]]>,
        dt: f32,
        voxel_size: f32,
        state: Option<&mut dyn SubgridClosureState>,
    ) -> Option<SubgridClosureReport> {
        let sgs_w = self.weights.sgs_flux.as_ref()?;
        if !self.weights.cfg.use_sgs_flux_head {
            return None;
        }
        let params = sgs::MetriplecticParams {
            dt,
            use_metriplectic: self.weights.cfg.use_metriplectic_sgs,
            rev_max_angle: self.weights.cfg.sgs_rev_max_angle,
        };
        #[cfg(feature = "gpu")]
        let mut state = state;
        #[cfg(feature = "gpu")]
        if edges.len() >= gpu::GEODE_GPU_MIN_NODES {
            let mut e_snap = vec![0.0f32; u_bricks.len()];
            if let Some(st) = state
                .as_deref_mut()
                .and_then(|s| s.as_any_mut().downcast_mut::<GeodeMetriplecticState>())
            {
                for (dst, &val) in e_snap.iter_mut().zip(&st.e_sgs) {
                    *dst = val.max(0.0);
                }
            }
            let prep =
                sgs::extract_sgs_edge_features(u_bricks, edges, &e_snap, k_wave, dt, voxel_size);
            if let Some(raw) = self
                .gpu
                .run_sgs_head(&prep.feats, edges.len(), sgs_w.hidden)
            {
                return Some(sgs::apply_metriplectic_from_raw(
                    u_bricks, edges, &prep, &raw, params, state,
                ));
            }
        }
        Some(sgs::apply_metriplectic_sgs_cpu(
            sgs_w, u_bricks, edges, k_wave, voxel_size, params, state,
        ))
    }
}

impl PhysicsAccelerator for GeodeRuntime {
    fn descriptor(&self) -> SolverDescriptor {
        SolverDescriptor {
            id: self.weights.model_id.clone(),
            name: format!("GEODE {} ({})", self.weights.version, self.weights.model_id),
            kind: SolverBackendKind::EmbeddedAccelerator,
            deterministic: true,
            version: self.weights.version.clone(),
        }
    }

    fn digest(&self) -> Option<[u8; 32]> {
        Some(self.weights.digest_sha256)
    }

    fn build_mesh_preconditioner(
        &self,
        problem: &MeshStepProblem<'_>,
    ) -> Option<SimSolveResult<Box<dyn SpdOperator>>> {
        if !self.weights.has_sheaf() {
            return None;
        }
        if problem.q.is_empty() || !problem.q.len().is_multiple_of(3) {
            return Some(Err(SimSolveError::InvalidInput(
                "GEODE mesh step requires non-empty 3*N coordinates".to_owned(),
            )));
        }
        let op = self.build_operator_from_mesh(problem)?;
        Some(Ok(Box::new(op)))
    }

    fn build_graph_preconditioner(
        &self,
        graph: &PhysicsGraph,
        g_phys: &[[f32; 3]],
        g_ang: Option<&[[f32; 3]]>,
    ) -> Option<SimSolveResult<Box<dyn SpdOperator>>> {
        let op = self.build_operator_from_graph(graph, g_phys, g_ang)?;
        Some(Ok(Box::new(op)))
    }

    fn build_deflation_basis(
        &self,
        op: &DimensionlessOperatorSpec,
        v_null: &[Vec<f64>],
    ) -> Option<SimSolveResult<DeflationBasis>> {
        let fm = self.weights.fm.as_ref()?;
        Some(deflation::build_fm_deflation_basis_cpu(fm, op, v_null))
    }

    fn deflation_drift_tol(&self) -> Option<f64> {
        self.weights
            .fm
            .as_ref()
            .map(|fm| f64::from(fm.cfg.grassmann_drift_tol))
    }

    fn prefers_hodge_aux(&self) -> bool {
        self.weights
            .fm
            .as_ref()
            .is_some_and(|fm| fm.cfg.use_hodge_aux)
    }

    fn build_saddle_preconditioner(
        &self,
        problem: &SaddleProblem<'_>,
    ) -> Option<SimSolveResult<Box<dyn SaddlePreconditioner>>> {
        let op = self.build_saddle_operator(problem)?;
        Some(Ok(Box::new(op)))
    }

    fn create_subgrid_closure_state(
        &self,
        num_bricks: usize,
    ) -> Option<Box<dyn SubgridClosureState>> {
        let has_sgs = self.weights.has_sgs_flux_head();
        let mz_len = self.mori_zwanzig_dims().map_or(0, |(sd, id)| {
            let axes = if sd == 3 { 1 } else { 3 };
            axes * num_bricks * id
        });
        (has_sgs || mz_len > 0).then(|| {
            Box::new(GeodeMetriplecticState::with_mz_internal(num_bricks, mz_len))
                as Box<dyn SubgridClosureState>
        })
    }

    fn mori_zwanzig_dims(&self) -> Option<(usize, usize)> {
        self.weights
            .mz
            .as_ref()
            .map(|mz| (mz.cfg.state_dim.max(1), mz.cfg.internal_dim.max(1)))
    }

    fn apply_mori_zwanzig_closure(
        &self,
        q_c: &[f64],
        p_c: &mut [f64],
        z_c: &mut [f64],
        edges: &[(u32, u32)],
        dt: f64,
    ) -> Option<MoriZwanzigClosureReport> {
        let mz = self.weights.mz.as_ref()?;
        Some(sgs::apply_mori_zwanzig_cpu(mz, q_c, p_c, z_c, edges, dt))
    }

    fn apply_subgrid_closure(
        &self,
        u_bricks: &mut [[f32; 3]],
        edges: &[(u32, u32, [f32; 3], f32)],
        dt: f32,
        voxel_size: f32,
        state: Option<&mut dyn SubgridClosureState>,
    ) -> Option<SubgridClosureReport> {
        self.apply_subgrid_closure_with_wkb(u_bricks, edges, None, dt, voxel_size, state)
    }

    fn apply_subgrid_closure_with_wavevector(
        &self,
        u_bricks: &mut [[f32; 3]],
        edges: &[(u32, u32, [f32; 3], f32)],
        k_wave: Option<&[[f32; 3]]>,
        dt: f32,
        voxel_size: f32,
        state: Option<&mut dyn SubgridClosureState>,
    ) -> Option<SubgridClosureReport> {
        self.apply_subgrid_closure_with_wkb(u_bricks, edges, k_wave, dt, voxel_size, state)
    }
}

/// Loader installed in `kerf_engine::init_unified_backends()` to load per-clip `.kmdl` GEODE
/// overrides without coupling `kerf-world` to `kerf-geode`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GeodeLoader;

impl PhysicsAcceleratorLoader for GeodeLoader {
    fn load_from_path(&self, path: &Path) -> Result<Arc<dyn PhysicsAccelerator>, String> {
        let rt = GeodeRuntime::load_file(path)?;
        Ok(Arc::new(rt))
    }
}

fn is_geode_disabled_env(val: &OsStr) -> bool {
    let s = val.to_string_lossy();
    s.is_empty() || s.eq_ignore_ascii_case("off") || s == "0"
}

fn init_default_physics_accelerator_with(
    env_override: Option<&OsStr>,
    models_dir: Option<&Path>,
) -> Arc<dyn PhysicsAccelerator> {
    if let Some(val) = env_override {
        if is_geode_disabled_env(val) {
            return Arc::new(ZeroModelAccelerator);
        }
        let path = Path::new(val);
        match GeodeRuntime::load_file(path) {
            Ok(rt) => return Arc::new(rt),
            Err(err) => {
                eprintln!(
                    "[kerf-geode] failed to load KERF_GEODE_KMDL `{}` ({err}); falling back to embedded GEODE {GEODE_MODEL_VERSION} Nano",
                    path.display()
                );
            }
        }
    } else if let Some(path) = models_dir.and_then(resolve_default_geode_kmdl_in) {
        match GeodeRuntime::load_file(&path) {
            Ok(rt) => return Arc::new(rt),
            Err(err) => {
                eprintln!(
                    "[kerf-geode] failed to load GEODE {GEODE_MODEL_VERSION} capsule `{}` ({err}); falling back to embedded GEODE {GEODE_MODEL_VERSION} Nano",
                    path.display()
                );
            }
        }
    }
    match GeodeRuntime::embedded_nano() {
        Ok(rt) => Arc::new(rt),
        Err(err) => {
            eprintln!(
                "[kerf-geode] failed to load embedded GEODE {GEODE_MODEL_VERSION} Nano ({err}); using ZeroModel physics"
            );
            Arc::new(ZeroModelAccelerator)
        }
    }
}

/// Discover and load the default GEODE 0006 `.kmdl` capsule:
/// 1. `KERF_GEODE_KMDL=off`/`0`/empty forces pure analytical [`ZeroModelAccelerator`].
/// 2. Explicit `KERF_GEODE_KMDL=<path>` or installed external capsules in `~/.kerf/models/`
///    (`geode.kmdl`, `geode_pro.kmdl`, `geode_core.kmdl`, `geode_spd_core.kmdl`, `geode_nano.kmdl`)
///    override the built-in weights.
/// 3. Otherwise loads the built-in pure GEODE 0006 Nano capsule ([`EMBEDDED_GEODE_NANO_KMDL`]),
///    falling back cleanly to [`ZeroModelAccelerator`] if validation ever fails.
pub fn init_default_physics_accelerator() -> Arc<dyn PhysicsAccelerator> {
    let env_val = std::env::var_os("KERF_GEODE_KMDL");
    let models_dir = kerf_paths::user_dir().map(|d| d.join("models"));
    init_default_physics_accelerator_with(env_val.as_deref(), models_dir.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_sim::accel::SparseSpdScalarSystem;

    /// Light spreading `reach` over a torus of `around` by `across` nodes.
    pub(crate) fn torus(around: usize, across: usize, reach: f64) -> SparseSpdScalarSystem {
        let turn = |i: usize, of: usize| i as f32 * std::f32::consts::TAU / of as f32;
        let at = |i: usize, j: usize| ((i % around) * across + j % across) as u32;
        let (mut nodes, mut triangles) = (Vec::new(), Vec::new());
        for i in 0..around {
            for j in 0..across {
                let (p, t) = (turn(i, around), turn(j, across));
                let r = 0.8 + 0.25 * t.cos();
                nodes.push([r * p.cos(), 0.25 * t.sin(), r * p.sin()]);
                let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                triangles.extend([[a, b, c], [a, c, d]]);
            }
        }
        let n = nodes.len();
        let spread = vec![reach * reach; n];
        SparseSpdScalarSystem::build_mesh_screened_poisson(
            &nodes,
            &triangles,
            &vec![1.0; n],
            &spread,
        )
        .0
    }

    #[test]
    fn a_fine_smooth_mesh_is_coarsened_all_the_way_down() {
        // Every node's strongest tie is to the next one round, so few are chosen back.
        let system = torus(384, 192, 0.05);
        let cap = build_geode_capsule("geode.sheaf.test", GeodeConfig::core(), true, 42)
            .expect("sheaf test capsule");
        let geode = GeodeRuntime::from_capsule(Arc::new(cap)).expect("sheaf runtime");
        let operator = geode
            .build_operator_from_graph(&system.to_physics_graph(), &[], None)
            .expect("sheaf operator");
        let coarsest = &operator.caches.last().expect("a level").level;
        assert!(coarsest.num_nodes < 200, "{}", coarsest.num_nodes);
    }

    #[test]
    fn embedded_nano_capsule_verifies_and_overrides_follow_precedence() {
        let cap = embedded_nano_capsule().expect("embedded GEODE 0006 Nano verifies SHA-256");
        assert_eq!(cap.manifest.model_id, "kerf.geode.nano");
        assert_eq!(cap.manifest.version, GEODE_MODEL_VERSION);
        assert_eq!(cap.manifest.family, GEODE_MODEL_FAMILY);
        assert!(
            cap.manifest
                .tensors
                .iter()
                .all(|t| t.name.starts_with("fm.") || t.name.starts_with("mz.")),
            "embedded GEODE 0006 Nano must contain zero legacy 0004 Sheaf tensors"
        );

        let rt = GeodeRuntime::embedded_nano().expect("embedded GEODE 0006 Nano runtime loads");
        assert!(!rt.weights().has_sheaf());
        assert!(rt.weights().has_fm_deflation());
        assert!(rt.weights().has_mori_zwanzig());
        assert_eq!(rt.mori_zwanzig_dims(), Some((1, 4)));
        assert!(rt.deflation_drift_tol().is_some());
        assert!(rt.prefers_hodge_aux());
        assert_eq!(rt.weights().version, GEODE_MODEL_VERSION);
        assert_eq!(rt.descriptor().kind, SolverBackendKind::EmbeddedAccelerator);
        assert_eq!(rt.descriptor().id, "kerf.geode.nano");

        // Pure 0006 runtime gracefully falls back to None on legacy Sheaf hooks.
        let system = torus(8, 8, 0.2);
        assert!(rt
            .build_graph_preconditioner(&system.to_physics_graph(), &[], None)
            .is_none());

        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();

        // 1. Empty models dir + unset env -> activates embedded GEODE 0006 Nano.
        let acc_default = init_default_physics_accelerator_with(None, Some(dir));
        assert_eq!(
            acc_default.descriptor().kind,
            SolverBackendKind::EmbeddedAccelerator
        );
        assert_eq!(acc_default.descriptor().id, "kerf.geode.nano");

        // 2. KERF_GEODE_KMDL=off / 0 / "" -> forces pure analytical ZeroModel fallback.
        for off in ["off", "OFF", "0", ""] {
            let acc_off = init_default_physics_accelerator_with(Some(OsStr::new(off)), Some(dir));
            assert_eq!(acc_off.descriptor().kind, SolverBackendKind::ZeroModel);
        }

        // 3. Corrupt capsule in models_dir -> falls back gracefully to embedded Nano.
        let bad_core = dir.join("geode_core.kmdl");
        std::fs::write(&bad_core, b"corrupt").unwrap();
        let acc_fallback = init_default_physics_accelerator_with(None, Some(dir));
        assert_eq!(acc_fallback.descriptor().id, "kerf.geode.nano");

        // 4. Valid higher-capacity Core capsule in models_dir -> overrides embedded Nano.
        let core_cap = build_geode_capsule("kerf.geode.core", GeodeConfig::core(), true, 42)
            .expect("core capsule");
        std::fs::write(&bad_core, core_cap.to_bytes().expect("bytes")).unwrap();
        let acc_core = init_default_physics_accelerator_with(None, Some(dir));
        assert_eq!(acc_core.descriptor().id, "kerf.geode.core");

        // 5. Explicit env override takes precedence over models_dir.
        let explicit_path = dir.join("custom_pro.kmdl");
        let pro_cap = build_geode_capsule("kerf.geode.pro", GeodeConfig::pro(), true, 99)
            .expect("pro capsule");
        std::fs::write(&explicit_path, pro_cap.to_bytes().expect("bytes")).unwrap();
        let acc_explicit =
            init_default_physics_accelerator_with(Some(explicit_path.as_os_str()), Some(dir));
        assert_eq!(acc_explicit.descriptor().id, "kerf.geode.pro");
    }

    #[test]
    fn resolve_default_geode_kmdl_in_follows_priority_order() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();
        assert_eq!(resolve_default_geode_kmdl_in(dir), None);

        let nano = dir.join("geode_nano.kmdl");
        std::fs::write(&nano, b"nano").unwrap();
        assert_eq!(resolve_default_geode_kmdl_in(dir), Some(nano));

        let spd_core = dir.join("geode_spd_core.kmdl");
        std::fs::write(&spd_core, b"spd_core").unwrap();
        assert_eq!(resolve_default_geode_kmdl_in(dir), Some(spd_core));

        let core = dir.join("geode_core.kmdl");
        std::fs::write(&core, b"core").unwrap();
        assert_eq!(resolve_default_geode_kmdl_in(dir), Some(core));

        let pro = dir.join("geode_pro.kmdl");
        std::fs::write(&pro, b"pro").unwrap();
        assert_eq!(resolve_default_geode_kmdl_in(dir), Some(pro));

        let explicit = dir.join("geode.kmdl");
        std::fs::write(&explicit, b"explicit").unwrap();
        assert_eq!(resolve_default_geode_kmdl_in(dir), Some(explicit));
    }

    #[test]
    fn planar_axial_zero_out_of_plane_stiffness_coarsens_and_computes_exact_d_intra() {
        use crate::generated::{GEODE_EDGE_ELASTIC, GEODE_FIBER_DEFORMABLE};
        use crate::sheaf_graph::{InternalEdge, InternalGraph};
        use crate::sheaf_rg::build_amg_hierarchy;

        let n_side = 4usize;
        let n = n_side * n_side;
        let mut pos = Vec::with_capacity(n);
        for r in 0..n_side {
            for c in 0..n_side {
                pos.push([c as f32 * 0.25, 0.0, r as f32 * 0.25]);
            }
        }
        let make_hier = |iso_val: f32| {
            let k_val = 1.0e5f32;
            let mut d_phys = vec![0.0f32; n * 9];
            let mut d_mass = vec![0.0f32; n * 9];
            for i in 0..n {
                for a in 0..3 {
                    d_phys[i * 9 + a * 3 + a] = 1.0;
                    d_mass[i * 9 + a * 3 + a] = 1.0;
                }
            }
            let mut edges = Vec::new();
            for r in 0..n_side {
                for c in 0..n_side {
                    let u = r * n_side + c;
                    for (v, eh) in [
                        (c + 1 < n_side).then_some((u + 1, [1.0f32, 0.0, 0.0])),
                        (r + 1 < n_side).then_some((u + n_side, [0.0f32, 0.0, 1.0])),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        for r0 in 0..3 {
                            for c0 in 0..3 {
                                let delta = if r0 == c0 { iso_val } else { 0.0 };
                                let blk = k_val * ((1.0 - iso_val) * eh[r0] * eh[c0] + delta);
                                d_phys[u * 9 + r0 * 3 + c0] += blk;
                                d_phys[v * 9 + r0 * 3 + c0] += blk;
                            }
                        }
                        edges.push(InternalEdge {
                            src: u as u32,
                            dst: v as u32,
                            stiffness: k_val,
                            stiffness_rot: 0.0,
                            rest_len: 0.25,
                            edge_dir: eh,
                            strain: 0.0,
                            edge_kind: GEODE_EDGE_ELASTIC,
                            iso_ratio: iso_val,
                            edge_aniso: 1.0 - iso_val,
                            rot_aniso: [1.0, 1.0],
                            edge_mid: None,
                        });
                    }
                }
            }
            let g = InternalGraph {
                num_nodes: n,
                dof_dim: 3,
                external_6dof: false,
                fiber_kind: vec![GEODE_FIBER_DEFORMABLE; n],
                free_mask: vec![true; n],
                lane_free_mask: None,
                d_phys,
                d_mass: Some(d_mass),
                d_ext: None,
                stiff_ratio: vec![0.9999; n],
                edges,
                node_pos: Some(pos.clone()),
                node_radius: None,
                j_src: None,
                j_dst: None,
                rigid_pairs: None,
                d_rigid6: None,
                nullspace_zero_mean: None,
            };
            let mut cfg = GeodeConfig::core();
            cfg.min_coarse_nodes = 4;
            build_amg_hierarchy(&g, &cfg)
        };

        let h_fem = make_hier(0.5);
        let h_ax = make_hier(0.0);
        let h_iso = make_hier(1.0);
        assert!(h_fem.levels.len() >= 2 && h_ax.levels.len() >= 2 && h_iso.levels.len() >= 2);
        assert_eq!(h_fem.levels[1].dof_dim, 6);
        assert_eq!(h_ax.levels[1].dof_dim, 6);
        assert_eq!(h_iso.levels[1].dof_dim, 3);
        let rot_trace = |de: &[f32], nc: usize| -> f32 {
            (0..nc)
                .map(|c| de[c * 36 + 3 * 6 + 3] + de[c * 36 + 4 * 6 + 4] + de[c * 36 + 5 * 6 + 5])
                .sum()
        };
        let de_fem = h_fem.levels[1]
            .d_ext
            .as_deref()
            .expect("expected D_intra on iso=0.5");
        assert!(rot_trace(de_fem, h_fem.levels[1].num_nodes) > 1.0e3);
        if let Some(de_ax) = h_ax.levels[1].d_ext.as_deref() {
            assert!(rot_trace(de_ax, h_ax.levels[1].num_nodes) < 1.0e-5);
        }
    }

    #[test]
    fn geode_0006_fm_deflation_and_mori_zwanzig_500_step_passivity() {
        use kerf_geom::dec::{CellComplex, HodgeStar};
        use kerf_sim::accel::{
            solve_csr_pcg, AmortizedDeflationCache, AxiomMask, BnnDeflatedOperator,
            DimensionlessOperatorSpec,
        };

        let cap = build_geode_0006_capsule(
            "geode-0006-fm-small",
            Some(GeodeFMConfig::small()),
            Some(MoriZwanzigConfig::default_closure()),
            true,
            42,
        )
        .expect("build pure 0006 fm_small");
        let bytes = cap.to_bytes().expect("serialize 0006");
        let reloaded = ModelCapsule::from_bytes(&bytes).expect("reload 0006");
        let rt = GeodeRuntime::from_capsule(Arc::new(reloaded)).expect("runtime 0006");
        assert!(!rt.weights().has_sheaf());
        assert!(rt.weights().has_fm_deflation());
        assert!(rt.weights().has_mori_zwanzig());

        // 1. Verify GEODE 0006 FM Transolver-3 deflation basis + BNN SPD PCG solve.
        let c = CellComplex::from_grid_2d(8, 8, 1.0, 1.0).expect("grid");
        let hs = HodgeStar::unit(&c);
        let n = c.n0;
        let k = c
            .assemble_laplacian_0(&hs.star1, Some(&vec![0.25; n]))
            .expect("K");
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let spec =
            DimensionlessOperatorSpec::from_csr(&k, pos, vec![true; n], 0, AxiomMask::CHIP_PDE)
                .expect("spec");
        let mut cache = AmortizedDeflationCache::default();
        let v_null = vec![vec![1.0; n]];
        let basis = cache
            .get_or_build(&spec, &rt, &v_null)
            .expect("GEODE 0006 deflation basis")
            .clone();
        assert!(basis.rank >= 2);
        let bnn = BnnDeflatedOperator::new(&spec, &basis, None, true);
        let rhs: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * (i % 5) as f64).collect();
        let mut x = vec![0.0; n];
        let (_iters, rel_res) =
            solve_csr_pcg(&k, &rhs, &mut x, Some(&bnn), None, 1e-10, 400).expect("pcg");
        assert!(rel_res <= 1e-10, "BNN PCG residual failed: {rel_res}");

        // 2. Verify 500-step Mori-Zwanzig internal-state (z_c) graph GENERIC strict passivity Delta H <= 0.
        let q_c = vec![0.0; 12];
        let mut p_c: Vec<f64> = (0..12).map(|i| ((i as f64) * 0.7).sin() * 2.5).collect();
        let dz = rt.config().mz_config.unwrap().internal_dim;
        let mut z_c = vec![0.0; 12 * dz];
        // Arbitrary non-1D graph topology (cycle + chords)
        let mut edges: Vec<(u32, u32)> = (0..11).map(|i| (i as u32, (i + 1) as u32)).collect();
        edges.extend([(11, 0), (0, 5), (2, 8), (3, 10)]);
        let mut prev_h = 0.5 * p_c.iter().map(|v| v * v).sum::<f64>();
        for step in 0..500 {
            let rep = rt
                .apply_mori_zwanzig_closure(&q_c, &mut p_c, &mut z_c, &edges, 0.02)
                .expect("mz closure");
            assert!(
                rep.verify_passivity(1e-10),
                "step {step} violated passivity: {rep:?}"
            );
            assert!(
                rep.energy_after <= prev_h + 1e-10,
                "energy grew at step {step}: {} > {}",
                rep.energy_after,
                prev_h
            );
            prev_h = rep.energy_after;
        }
    }
}
