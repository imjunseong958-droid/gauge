//! First-party GEODE 0006 Physics Accelerator (`kerf-geode`).
//!
//! Pure GEODE 0006 Zero-Legacy vertical slice:
//! - Mode 1 (`fm.*`): Transolver-3 associative/tiled Physics-Token smoothed deflation basis
//!   (plus optional `fm.warm_head.*` warm-start prediction) conditioned on canonical 8-Axiom masks.
//! - Mode 2 (`mz.*`): Mori–Zwanzig internal-state (`z_c`) 2-hop passive GENERIC velocity-memory
//!   closure ($\Delta H_{\text{tot}} \le 0$).
//!
//! Implements [`kerf_sim::accel::PhysicsAccelerator`] while keeping `kerf-sim` 100% pure `ZeroModel`.

mod deflation;
mod generated;
mod sgs;
mod weights;

pub use generated::{
    GeodeConfig, GeodeFMConfig, MoriZwanzigConfig, GEODE_AXIOM_COUNT, GEODE_AXIOM_DIFFUSION,
    GEODE_AXIOM_ELASTICITY, GEODE_AXIOM_MAXWELL, GEODE_AXIOM_POISSON, GEODE_AXIOM_REACTION,
    GEODE_AXIOM_STOKES, GEODE_AXIOM_TRANSPORT, GEODE_AXIOM_WAVE, GEODE_FM_NODE_FEATURES,
    GEODE_MODEL_FAMILY, GEODE_MODEL_GENERATION, GEODE_MODEL_VERSION, GEODE_MZ_TENSOR_NAMES,
    GEODE_NONCOMMERCIAL_LICENSE,
};
pub use sgs::GeodeMzState;
pub use weights::{build_geode_0006_capsule, parse_geode_version, GeodeWeights};

use kerf_kmdl::ModelCapsule;
use kerf_sim::accel::{
    AxiomMask, DeflationBasis, DimensionlessOperatorSpec, MoriZwanzigClosureReport,
    PhysicsAccelerator, PhysicsAcceleratorLoader, SimSolveResult, SolverBackendKind,
    SolverDescriptor, SubgridClosureState, ZeroModelAccelerator,
};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Built-in pure GEODE 0006 Nano `.kmdl` capsule compiled directly into `kerf-geode`.
///
/// Contains trained `fm.*` (Transolver-3 multi-head deflation) and `mz.*` (Mori–Zwanzig graph
/// passive GENERIC closure) weights with zero legacy 0004 Sheaf weights. Activated automatically
/// by [`init_default_physics_accelerator`] whenever no external capsule is configured via
/// `KERF_GEODE_KMDL` or `~/.kerf/models/`, unless explicitly disabled (`KERF_GEODE_KMDL=off`/`0`).
pub const EMBEDDED_GEODE_NANO_KMDL: &[u8] = include_bytes!("../models/geode_nano.kmdl");

/// Parse and SHA-256-verify the built-in GEODE 0006 Nano [`ModelCapsule`].
pub fn embedded_nano_capsule() -> Result<ModelCapsule, String> {
    ModelCapsule::from_bytes(EMBEDDED_GEODE_NANO_KMDL).map_err(|e| e.to_string())
}

/// Ordered GEODE capsule filenames searched inside `~/.kerf/models/`.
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

/// Standalone pure GEODE 0006 runtime implementing [`kerf_sim::accel::PhysicsAccelerator`].
pub struct GeodeRuntime {
    weights: Arc<GeodeWeights>,
}

impl GeodeRuntime {
    /// Construct a validated GEODE 0006 runtime from a verified [`ModelCapsule`].
    pub fn from_capsule(capsule: Arc<ModelCapsule>) -> Result<Self, String> {
        let weights = Arc::new(GeodeWeights::from_capsule(&capsule)?);
        Ok(Self { weights })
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

    /// Evaluate the raw `GeodeFM` Transolver-3 forward pass (unsmoothed `V_theta` columns) when
    /// `fm.*` weights are loaded.
    pub fn eval_fm_raw_basis(
        &self,
        feats_12: &[f32],
        num_nodes: usize,
        axiom_mask: AxiomMask,
    ) -> Option<Vec<Vec<f64>>> {
        let fm = self.weights.fm.as_ref()?;
        Some(deflation::forward_fm_raw_cpu(
            fm, feats_12, num_nodes, axiom_mask,
        ))
    }

    /// Evaluate optional `fm.warm_head.*` warm-start prediction `u0` in whitened coordinates.
    pub fn eval_fm_warm_start(
        &self,
        op: &DimensionlessOperatorSpec,
    ) -> Option<SimSolveResult<Vec<f64>>> {
        let fm = self.weights.fm.as_ref()?;
        deflation::eval_fm_warm_start_cpu(fm, op)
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

    fn build_deflation_basis(
        &self,
        op: &DimensionlessOperatorSpec,
        v_null: &[Vec<f64>],
    ) -> Option<SimSolveResult<DeflationBasis>> {
        let fm = self.weights.fm.as_ref()?;
        Some(deflation::build_fm_deflation_basis_cpu(fm, op, v_null))
    }

    fn predict_warm_start(
        &self,
        op: &DimensionlessOperatorSpec,
    ) -> Option<SimSolveResult<Vec<f64>>> {
        self.eval_fm_warm_start(op)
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

    fn create_subgrid_closure_state(
        &self,
        num_bricks: usize,
    ) -> Option<Box<dyn SubgridClosureState>> {
        let mz_len = self.mori_zwanzig_dims().map_or(0, |(sd, id)| {
            let axes = if sd == 3 { 1 } else { 3 };
            axes * num_bricks * id
        });
        (mz_len > 0).then(|| Box::new(GeodeMzState::new(mz_len)) as Box<dyn SubgridClosureState>)
    }

    fn mori_zwanzig_dims(&self) -> Option<(usize, usize)> {
        self.weights
            .mz
            .as_ref()
            .map(|mz| (mz.cfg.state_dim.max(1), mz.cfg.internal_dim.max(1)))
    }

    fn apply_mori_zwanzig_closure(
        &self,
        p_c: &mut [f64],
        z_c: &mut [f64],
        edges: &[(u32, u32)],
        dt: f64,
    ) -> Option<MoriZwanzigClosureReport> {
        let mz = self.weights.mz.as_ref()?;
        Some(sgs::apply_mori_zwanzig_cpu(mz, p_c, z_c, edges, dt))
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
    use kerf_geom::dec::CsrMatrix;
    use kerf_sim::accel::{
        solve_csr_pcg, AmortizedDeflationCache, BnnDeflatedOperator, DimensionlessOperatorSpec,
    };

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
        assert!(rt.weights().has_fm_deflation());
        assert!(rt.weights().has_mori_zwanzig());
        assert_eq!(rt.mori_zwanzig_dims(), Some((1, 4)));
        assert!(rt.deflation_drift_tol().is_some());
        assert!(rt.prefers_hodge_aux());
        assert_eq!(rt.weights().version, GEODE_MODEL_VERSION);
        assert_eq!(rt.descriptor().kind, SolverBackendKind::EmbeddedAccelerator);
        assert_eq!(rt.descriptor().id, "kerf.geode.nano");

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

        // 4. Valid higher-capacity 0006 capsule in models_dir -> overrides embedded Nano.
        let med_cap = build_geode_0006_capsule(
            "kerf.geode.medium",
            Some(GeodeFMConfig::medium()),
            Some(MoriZwanzigConfig::default_closure()),
            true,
            42,
        )
        .expect("medium 0006 capsule");
        std::fs::write(&bad_core, med_cap.to_bytes().expect("bytes")).unwrap();
        let acc_core = init_default_physics_accelerator_with(None, Some(dir));
        assert_eq!(acc_core.descriptor().id, "kerf.geode.medium");

        // 5. Explicit env override takes precedence over models_dir.
        let explicit_path = dir.join("custom_large.kmdl");
        let large_cap = build_geode_0006_capsule(
            "kerf.geode.large",
            Some(GeodeFMConfig::large()),
            Some(MoriZwanzigConfig::default_closure()),
            true,
            99,
        )
        .expect("large 0006 capsule");
        std::fs::write(&explicit_path, large_cap.to_bytes().expect("bytes")).unwrap();
        let acc_explicit =
            init_default_physics_accelerator_with(Some(explicit_path.as_os_str()), Some(dir));
        assert_eq!(acc_explicit.descriptor().id, "kerf.geode.large");
    }

    #[test]
    fn resolve_default_geode_kmdl_in_follows_priority_order() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();
        assert_eq!(resolve_default_geode_kmdl_in(dir), None);

        for name in [
            "geode_nano.kmdl",
            "geode_spd_core.kmdl",
            "geode_core.kmdl",
            "geode_pro.kmdl",
            "geode.kmdl",
        ] {
            let p = dir.join(name);
            std::fs::write(&p, name.as_bytes()).unwrap();
            assert_eq!(resolve_default_geode_kmdl_in(dir), Some(p));
        }
    }

    #[test]
    fn geode_0006_fm_deflation_warm_start_and_mz_passivity() {
        let mut fm_cfg = GeodeFMConfig::small();
        fm_cfg.use_warm_start = true;
        fm_cfg.smooth_steps = 0;
        let cap = build_geode_0006_capsule(
            "kerf.geode.0006.warm",
            Some(fm_cfg),
            Some(MoriZwanzigConfig::default_closure()),
            false,
            7,
        )
        .expect("capsule");
        let rt = GeodeRuntime::from_capsule(Arc::new(cap)).expect("runtime");
        assert!(rt.weights().has_fm_warm_start());

        let n = 16usize;
        let mut triplets = Vec::new();
        let mut pos = Vec::with_capacity(n);
        for i in 0..n {
            let diag = if i == 0 || i + 1 == n { 2.5 } else { 2.1 };
            triplets.push((i, i, diag));
            if i + 1 < n {
                triplets.push((i, i + 1, -1.0));
                triplets.push((i + 1, i, -1.0));
            }
            pos.push([i as f32 / (n as f32), 0.0, 0.0]);
        }
        let k = CsrMatrix::from_triplets(n, n, &triplets).unwrap();
        let spec =
            DimensionlessOperatorSpec::from_csr(&k, pos, vec![true; n], 0, AxiomMask::CHIP_PDE)
                .unwrap();
        let u0 = rt
            .predict_warm_start(&spec)
            .expect("warm start present")
            .expect("warm start ok");
        assert_eq!(u0.len(), n);
        assert!(u0.iter().all(|v| v.is_finite()));

        let mut cache = AmortizedDeflationCache::default();
        let basis = cache.get_or_build(&spec, &rt, &[]).expect("basis").clone();
        let bnn = BnnDeflatedOperator::new(&spec, &basis, None, true);
        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.4).sin()).collect();
        let mut x = vec![0.0; n];
        let (iters, res) = solve_csr_pcg(&k, &rhs, &mut x, Some(&bnn), None, 1e-10, 200).unwrap();
        assert!(iters < 200 && res <= 1e-9 && x.iter().all(|v| v.is_finite()));

        // Mori-Zwanzig strict passivity without unused q_c.
        let edges: Vec<(u32, u32)> = (0..n.saturating_sub(1))
            .map(|i| (i as u32, (i + 1) as u32))
            .collect();
        let mut p_c: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.3).cos()).collect();
        let mut z_c = vec![0.0f64; n * 4];
        for _ in 0..20 {
            let rep = rt
                .apply_mori_zwanzig_closure(&mut p_c, &mut z_c, &edges, 0.05)
                .expect("mz");
            assert!(rep.verify_passivity(1e-9));
        }
    }
}
