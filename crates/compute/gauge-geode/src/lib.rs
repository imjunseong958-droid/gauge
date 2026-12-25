//! First-party GEODE 0006 Physics Accelerator (`gauge-geode`).
//!
//! Pure GEODE 0006 Zero-Legacy vertical slice:
//! - Mode 1 (`fm.*`): Transolver-3 associative/tiled Physics-Token smoothed deflation basis
//!   (plus optional `fm.warm_head.*` warm-start prediction) conditioned on canonical 8-Axiom masks.
//! - Mode 2 (`mz.*`): Mori–Zwanzig internal-state (`z_c`) 2-hop passive GENERIC velocity-memory
//!   closure ($\Delta H_{\text{tot}} \le 0$).
//!
//! Implements [`gauge_sim::accel::PhysicsAccelerator`] while keeping `gauge-sim` 100% pure `ZeroModel`.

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

use gauge_gmdl::{LocalModelsConfig, ModelCapsule};
use gauge_sim::accel::{
    AdelicGuardTelemetry, AxiomMask, DeflationBasis, DimensionlessOperatorSpec,
    MoriZwanzigClosureReport, PhysicsAccelerator, PhysicsAcceleratorLoader, SimSolveResult,
    SolverBackendKind, SolverDescriptor, SubgridClosureState, ZeroModelAccelerator,
};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Built-in pure GEODE 0006 Nano `.gmdl` capsule compiled directly into `gauge-geode`.
///
/// Contains trained `fm.*` (Transolver-3 multi-head deflation) and `mz.*` (Mori–Zwanzig graph
/// passive GENERIC closure) weights with zero legacy 0004 Sheaf weights. Activated automatically
/// by [`init_default_physics_accelerator`] whenever no external capsule is configured via
/// `GAUGE_GEODE_GMDL`, `~/.gauge/generation.json`, or `~/.gauge/models/`, unless explicitly disabled.
pub const EMBEDDED_GEODE_NANO_GMDL: &[u8] = include_bytes!("../models/geode_nano.gmdl");

/// Parse and SHA-256-verify the built-in GEODE 0006 Nano [`ModelCapsule`].
pub fn embedded_nano_capsule() -> Result<ModelCapsule, String> {
    ModelCapsule::from_bytes(EMBEDDED_GEODE_NANO_GMDL).map_err(|e| e.to_string())
}

/// Ordered GEODE capsule filenames searched inside `~/.gauge/models/`.
pub const GEODE_DEFAULT_FILENAMES: &[&str] = &[
    "geode.gmdl",
    "geode_pro.gmdl",
    "geode_core.gmdl",
    "geode_spd_core.gmdl",
    "geode_nano.gmdl",
];

/// Locate the highest-priority GEODE `.gmdl` capsule inside `models_dir`.
pub fn resolve_default_geode_gmdl_in(models_dir: &Path) -> Option<PathBuf> {
    GEODE_DEFAULT_FILENAMES
        .iter()
        .map(|name| models_dir.join(name))
        .find(|p| p.is_file())
}

fn resolve_default_geode_gmdl_with(
    env_override: Option<&OsStr>,
    local_models: &LocalModelsConfig,
    models_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(val) = env_override {
        if is_geode_disabled_env(val) {
            return None;
        }
        let p = PathBuf::from(val);
        return p.is_file().then_some(p);
    }
    if local_models.zero_model {
        return None;
    }
    if let Some(ref custom) = local_models.geode {
        if is_geode_disabled_env(OsStr::new(custom)) {
            return None;
        }
        let p = PathBuf::from(custom);
        if p.is_file() {
            return Some(p);
        }
    }
    models_dir.and_then(resolve_default_geode_gmdl_in)
}

/// Locate an installed GEODE `.gmdl` capsule honoring precedence:
/// `GAUGE_GEODE_GMDL` env > `~/.gauge/generation.json` (`models.zero_model` / `models.geode`) >
/// `~/.gauge/models/{geode,geode_pro,geode_core,geode_spd_core,geode_nano}.gmdl` via
/// [`gauge_paths::user_dir`]. Returns `None` when disabled or absent.
pub fn resolve_default_geode_gmdl() -> Option<PathBuf> {
    let env_val = std::env::var_os("GAUGE_GEODE_GMDL");
    let user_dir = gauge_paths::user_dir();
    let local_models = LocalModelsConfig::load_from_user_dir(user_dir.as_deref());
    let models_dir = user_dir.map(|d| d.join("models"));
    resolve_default_geode_gmdl_with(env_val.as_deref(), &local_models, models_dir.as_deref())
}

/// Standalone pure GEODE 0006 runtime implementing [`gauge_sim::accel::PhysicsAccelerator`].
pub struct GeodeRuntime {
    weights: Arc<GeodeWeights>,
}

impl GeodeRuntime {
    /// Construct a validated GEODE 0006 runtime from a verified [`ModelCapsule`].
    pub fn from_capsule(capsule: Arc<ModelCapsule>) -> Result<Self, String> {
        let weights = Arc::new(GeodeWeights::from_capsule(&capsule)?);
        Ok(Self { weights })
    }

    /// Read, SHA-256-verify, and instantiate a GEODE 0006 `.gmdl` capsule from disk.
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

    fn is_quantized(&self) -> bool {
        self.weights.quantized_fp16
    }

    fn adelic_guard_telemetry(&self) -> Option<AdelicGuardTelemetry> {
        Some(AdelicGuardTelemetry {
            quantized_fp16: self.weights.quantized_fp16,
            ..AdelicGuardTelemetry::default()
        })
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

/// Loader installed in `gauge_engine::init_unified_backends()` to load per-clip `.gmdl` GEODE
/// overrides without coupling `gauge-world` to `gauge-geode`.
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
    let s = s.trim();
    s.is_empty()
        || s.eq_ignore_ascii_case("off")
        || s == "0"
        || s.eq_ignore_ascii_case("none")
        || s.eq_ignore_ascii_case("false")
}

fn init_default_physics_accelerator_with(
    env_override: Option<&OsStr>,
    local_models: &LocalModelsConfig,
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
                    "[gauge-geode] failed to load GAUGE_GEODE_GMDL `{}` ({err}); falling back to embedded GEODE {GEODE_MODEL_VERSION} Nano",
                    path.display()
                );
            }
        }
    } else {
        if local_models.zero_model {
            return Arc::new(ZeroModelAccelerator);
        }
        if let Some(ref custom) = local_models.geode {
            if is_geode_disabled_env(OsStr::new(custom)) {
                return Arc::new(ZeroModelAccelerator);
            }
            let path = Path::new(custom);
            match GeodeRuntime::load_file(path) {
                Ok(rt) => return Arc::new(rt),
                Err(err) => {
                    eprintln!(
                        "[gauge-geode] failed to load generation.json models.geode `{}` ({err}); falling back to default GEODE discovery",
                        path.display()
                    );
                }
            }
        }
        if let Some(path) = models_dir.and_then(resolve_default_geode_gmdl_in) {
            match GeodeRuntime::load_file(&path) {
                Ok(rt) => return Arc::new(rt),
                Err(err) => {
                    eprintln!(
                        "[gauge-geode] failed to load GEODE {GEODE_MODEL_VERSION} capsule `{}` ({err}); falling back to embedded GEODE {GEODE_MODEL_VERSION} Nano",
                        path.display()
                    );
                }
            }
        }
    }
    match GeodeRuntime::embedded_nano() {
        Ok(rt) => Arc::new(rt),
        Err(err) => {
            eprintln!(
                "[gauge-geode] failed to load embedded GEODE {GEODE_MODEL_VERSION} Nano ({err}); using ZeroModel physics"
            );
            Arc::new(ZeroModelAccelerator)
        }
    }
}

/// Discover and load the default GEODE 0006 `.gmdl` capsule honoring strict precedence:
/// 1. Explicit `GAUGE_GEODE_GMDL` env (`off`/`0`/empty forces [`ZeroModelAccelerator`], path loads override).
/// 2. `~/.gauge/generation.json` (or `GAUGE_GENERATION` override): `models.zero_model = true` forces
///    [`ZeroModelAccelerator`]; `models.geode = "<path>"` loads a custom `.gmdl` capsule.
/// 3. Installed external capsules in `~/.gauge/models/`.
/// 4. Built-in pure GEODE 0006 Nano capsule ([`EMBEDDED_GEODE_NANO_GMDL`]), falling back cleanly
///    to [`ZeroModelAccelerator`] if validation ever fails.
pub fn init_default_physics_accelerator() -> Arc<dyn PhysicsAccelerator> {
    let env_val = std::env::var_os("GAUGE_GEODE_GMDL");
    let user_dir = gauge_paths::user_dir();
    let local_models = LocalModelsConfig::load_from_user_dir(user_dir.as_deref());
    let models_dir = user_dir.map(|d| d.join("models"));
    init_default_physics_accelerator_with(env_val.as_deref(), &local_models, models_dir.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_geom::dec::CsrMatrix;
    use gauge_sim::accel::{
        solve_csr_pcg, AmortizedDeflationCache, BnnDeflatedOperator, DimensionlessOperatorSpec,
    };

    #[test]
    fn embedded_nano_capsule_verifies_and_overrides_follow_precedence() {
        let cap = embedded_nano_capsule().expect("embedded GEODE 0006 Nano verifies SHA-256");
        assert_eq!(cap.manifest.model_id, "gauge.geode.nano");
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
        assert_eq!(rt.descriptor().id, "gauge.geode.nano");

        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();
        let default_cfg = LocalModelsConfig::default();

        // 1. Empty models dir + unset env + default generation.json -> embedded GEODE 0006 Nano.
        let acc_default = init_default_physics_accelerator_with(None, &default_cfg, Some(dir));
        assert_eq!(
            acc_default.descriptor().kind,
            SolverBackendKind::EmbeddedAccelerator
        );
        assert_eq!(acc_default.descriptor().id, "gauge.geode.nano");

        // 2. GAUGE_GEODE_GMDL=off / 0 / "" -> forces pure analytical ZeroModel fallback.
        for off in ["off", "OFF", "0", ""] {
            let acc_off = init_default_physics_accelerator_with(
                Some(OsStr::new(off)),
                &default_cfg,
                Some(dir),
            );
            assert_eq!(acc_off.descriptor().kind, SolverBackendKind::ZeroModel);
        }

        // 3. Corrupt capsule in models_dir -> falls back gracefully to embedded Nano.
        let bad_core = dir.join("geode_core.gmdl");
        std::fs::write(&bad_core, b"corrupt").unwrap();
        let acc_fallback = init_default_physics_accelerator_with(None, &default_cfg, Some(dir));
        assert_eq!(acc_fallback.descriptor().id, "gauge.geode.nano");

        // 4. Valid higher-capacity 0006 capsule in models_dir -> overrides embedded Nano.
        let med_cap = build_geode_0006_capsule(
            "gauge.geode.medium",
            Some(GeodeFMConfig::medium()),
            Some(MoriZwanzigConfig::default_closure()),
            true,
            42,
        )
        .expect("medium 0006 capsule");
        std::fs::write(&bad_core, med_cap.to_bytes().expect("bytes")).unwrap();
        let acc_core = init_default_physics_accelerator_with(None, &default_cfg, Some(dir));
        assert_eq!(acc_core.descriptor().id, "gauge.geode.medium");
        assert!(
            acc_core.is_quantized(),
            "FP16 capsule must set is_quantized=true"
        );

        // 5. generation.json zero_model=true overrides models_dir discovery & embedded Nano!
        let zm_cfg = LocalModelsConfig {
            geode: Some(bad_core.display().to_string()),
            glint: None,
            zero_model: true,
        };
        let acc_zm = init_default_physics_accelerator_with(None, &zm_cfg, Some(dir));
        assert_eq!(acc_zm.descriptor().kind, SolverBackendKind::ZeroModel);
        assert_eq!(
            resolve_default_geode_gmdl_with(None, &zm_cfg, Some(dir)),
            None
        );

        // 6. generation.json custom models.geode overrides ~/.gauge/models/* discovery.
        let custom_path = dir.join("custom_from_gen.gmdl");
        let custom_cap = build_geode_0006_capsule(
            "gauge.geode.gen_custom",
            Some(GeodeFMConfig::small()),
            Some(MoriZwanzigConfig::default_closure()),
            false,
            77,
        )
        .expect("custom FP32 0006 capsule");
        std::fs::write(&custom_path, custom_cap.to_bytes().expect("bytes")).unwrap();
        let custom_cfg = LocalModelsConfig {
            geode: Some(custom_path.display().to_string()),
            glint: None,
            zero_model: false,
        };
        let acc_gen_custom = init_default_physics_accelerator_with(None, &custom_cfg, Some(dir));
        assert_eq!(acc_gen_custom.descriptor().id, "gauge.geode.gen_custom");
        assert!(
            !acc_gen_custom.is_quantized(),
            "FP32 capsule must set is_quantized=false"
        );
        assert_eq!(
            resolve_default_geode_gmdl_with(None, &custom_cfg, Some(dir)),
            Some(custom_path.clone())
        );

        // 7. Explicit GAUGE_GEODE_GMDL env override wins over BOTH generation.json zero_model=true
        //    and custom generation.json models.geode AND models_dir!
        let explicit_path = dir.join("custom_large.gmdl");
        let large_cap = build_geode_0006_capsule(
            "gauge.geode.large",
            Some(GeodeFMConfig::large()),
            Some(MoriZwanzigConfig::default_closure()),
            true,
            99,
        )
        .expect("large 0006 capsule");
        std::fs::write(&explicit_path, large_cap.to_bytes().expect("bytes")).unwrap();
        let acc_explicit_over_zm = init_default_physics_accelerator_with(
            Some(explicit_path.as_os_str()),
            &zm_cfg,
            Some(dir),
        );
        assert_eq!(acc_explicit_over_zm.descriptor().id, "gauge.geode.large");
        let acc_explicit_over_custom = init_default_physics_accelerator_with(
            Some(explicit_path.as_os_str()),
            &custom_cfg,
            Some(dir),
        );
        assert_eq!(
            acc_explicit_over_custom.descriptor().id,
            "gauge.geode.large"
        );
    }

    #[test]
    fn resolve_default_geode_gmdl_in_follows_priority_order() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();
        assert_eq!(resolve_default_geode_gmdl_in(dir), None);

        for name in [
            "geode_nano.gmdl",
            "geode_spd_core.gmdl",
            "geode_core.gmdl",
            "geode_pro.gmdl",
            "geode.gmdl",
        ] {
            let p = dir.join(name);
            std::fs::write(&p, name.as_bytes()).unwrap();
            assert_eq!(resolve_default_geode_gmdl_in(dir), Some(p));
        }
    }

    #[test]
    fn geode_0006_fm_deflation_warm_start_and_mz_passivity() {
        let mut fm_cfg = GeodeFMConfig::small();
        fm_cfg.use_warm_start = true;
        fm_cfg.smooth_steps = 0;
        let cap = build_geode_0006_capsule(
            "gauge.geode.0006.warm",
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

    #[test]
    fn gate7_fp16_geode_capsule_reports_quantized_and_passes_adelic_certified_solve() {
        use gauge_sim::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};

        let cap_f16 = build_geode_0006_capsule(
            "gauge.geode.0006.fp16",
            Some(GeodeFMConfig::small()),
            Some(MoriZwanzigConfig::default_closure()),
            true,
            123,
        )
        .expect("fp16 capsule");
        let rt_f16 = GeodeRuntime::from_capsule(Arc::new(cap_f16)).expect("fp16 runtime");
        assert!(rt_f16.weights().quantized_fp16);
        assert!(rt_f16.is_quantized());
        assert!(rt_f16
            .adelic_guard_telemetry()
            .is_some_and(|t| t.quantized_fp16));

        let n = 20usize;
        let mut triplets = Vec::new();
        let mut pos = Vec::with_capacity(n);
        for i in 0..n {
            let diag = if i == 0 || i + 1 == n { 2.5 } else { 2.05 };
            triplets.push((i, i, diag));
            if i + 1 < n {
                triplets.push((i, i + 1, -1.0));
                triplets.push((i + 1, i, -1.0));
            }
            pos.push([i as f32 / (n as f32), 0.0, 0.0]);
        }
        let k = CsrMatrix::from_triplets(n, n, &triplets).unwrap();
        let prob = GenericLinearProblem {
            k_mat: k,
            free_mask: vec![true; n],
            node_pos: pos,
            cochain_grade: 0,
            axiom_mask: AxiomMask::POISSON,
        };
        let rhs: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * (i as f64).sin()).collect();
        let mut u = vec![0.0; n];
        let v_null = vec![vec![1.0; n]];
        let mut cache = AmortizedDeflationCache::default();
        let mut ctx = AmortizedSolveCtx {
            accel: &rt_f16,
            cache: &mut cache,
            v_null: &v_null,
            local_precond: None,
            tol: 1e-10,
            max_iters: 200,
        };
        let (iters, rel_res) = prob
            .solve_amortized(&rhs, &mut u, &mut ctx)
            .expect("FP16 GEODE certified solve");
        assert!(iters > 0 && rel_res <= 1e-10 && u.iter().all(|v| v.is_finite()));
        let guard = cache.last_adelic_guard();
        assert!(guard.quantized_fp16);
        assert!(!guard.fallback_triggered);
        assert!(guard.true_rel_res <= 1e-10);
        assert!(guard.ritz_cert.lambda_min_est > 0.0 && guard.ritz_cert.cond_est.is_finite());
    }
}
