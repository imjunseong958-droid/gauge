//! First-party GLINT 0003+ Observation-Nullspace Optical Residual Oracle (`gauge-glint`).
//!
//! Tier-2 counterpart to `gauge-geode` (Tier-1 physics):
//! - Loads SHA-256-verified `.gmdl` v2 capsules (`family = "glint"`, generation `3`, version `0003+`).
//! - Implements [`gauge_gpu::optical::OpticalResidualOracle`] with Zero-Copy WGPU compute shaders
//!   (`codec_cond`, `conv_gn_ada`, `spectral_dct`, `canonical_ref`, `warp_mem`, `ewa_woodbury`)
//!   recording directly onto `gauge_gpu::Frame`'s `CommandEncoder` plus a deterministic CPU path.
//! - Keeps `gauge-gpu`, `gauge-compose`, and `gauge-render` 100% pure `ZeroModel` with zero
//!   model-format dependencies; installed once in `gauge_engine::init_unified_backends()`.

mod flow;
mod generated;
mod projector;
mod unet;
mod weights;

pub use flow::{
    chw_to_hwc, hwc_to_chw, sample_ode_chw_cpu, OdeSampleInputs, OdeSampleOptions, OdeSampleOutput,
};
pub use generated::{
    glint_mode_id, GlintConfig, GLINT_COND_BEFORE_SURFACES, GLINT_COND_PHYS_CHANNELS,
    GLINT_IN_PHYS_CHANNELS, GLINT_MODEL_FAMILY, GLINT_MODEL_GENERATION, GLINT_MODEL_VERSION,
    GLINT_MODES, GLINT_POSTERIOR_PROTOCOL_VERSION,
};
pub use projector::{
    LogRadianceCodec, MetricNyquistBaseInputs, MetricNyquistGates, MetricNyquistProjector,
};
pub use unet::{
    forward_velocity_net_cpu, pack_conditioning_tensors, CondPhysInputs, VelocityNetInputs,
};
pub use weights::{build_glint_0003_capsule, GlintGpuWeights, GlintWeights};

use flow::{GlintGpuPipelines, GlintSession};
use gauge_gmdl::ModelCapsule;
use gauge_gpu::optical::{
    OpticalBackendKind, OpticalOracleDescriptor, OpticalResidualLoader, OpticalResidualOracle,
    OpticalResidualSession, OpticalResult, OpticalSessionSpec, ZeroModelOpticalResidual,
};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Ordered GLINT capsule filenames searched inside `~/.gauge/models/`.
pub const GLINT_DEFAULT_FILENAMES: &[&str] = &[
    "glint.gmdl",
    "glint_scaled.gmdl",
    "glint_pro.gmdl",
    "glint_research.gmdl",
    "glint_nano.gmdl",
];

/// Locate the highest-priority GLINT `.gmdl` capsule inside `models_dir`.
pub fn resolve_default_glint_gmdl_in(models_dir: &Path) -> Option<PathBuf> {
    GLINT_DEFAULT_FILENAMES
        .iter()
        .map(|name| models_dir.join(name))
        .find(|p| p.is_file())
}

fn is_glint_disabled_env(val: &OsStr) -> bool {
    let s = val.to_string_lossy();
    let s = s.trim();
    s.is_empty()
        || s.eq_ignore_ascii_case("off")
        || s == "0"
        || s.eq_ignore_ascii_case("none")
        || s.eq_ignore_ascii_case("false")
}

/// Locate an installed GLINT `.gmdl` capsule with precedence:
/// 1. `GAUGE_GLINT_GMDL` env (`off`/`0`/empty -> `None`, else explicit path).
/// 2. `~/.gauge/generation.json` (`models.zero_model` -> `None`; `models.glint` -> explicit path or `off`).
/// 3. First existing file in `~/.gauge/models/{glint,glint_scaled,glint_pro,glint_research,glint_nano}.gmdl`
///    via [`gauge_paths::user_dir`].
pub fn resolve_default_glint_gmdl() -> Option<PathBuf> {
    if let Some(val) = std::env::var_os("GAUGE_GLINT_GMDL") {
        if is_glint_disabled_env(&val) {
            return None;
        }
        let p = PathBuf::from(val);
        return p.is_file().then_some(p);
    }
    let user_dir = gauge_paths::user_dir();
    let local_cfg = gauge_gmdl::LocalModelsConfig::load_from_user_dir(user_dir.as_deref());
    if local_cfg.zero_model {
        return None;
    }
    if let Some(raw) = local_cfg.glint.as_deref() {
        if is_glint_disabled_env(OsStr::new(raw)) {
            return None;
        }
        let p = PathBuf::from(raw);
        return p.is_file().then_some(p);
    }
    user_dir.and_then(|d| resolve_default_glint_gmdl_in(&d.join("models")))
}

/// Standalone GLINT 0003+ runtime implementing [`OpticalResidualOracle`].
pub struct GlintRuntime {
    weights: Arc<GlintWeights>,
    source_path: Option<PathBuf>,
    gpu_pipes: OnceLock<Option<Arc<GlintGpuPipelines>>>,
}

impl GlintRuntime {
    /// Construct a validated GLINT 0003+ runtime from a verified [`ModelCapsule`].
    pub fn from_capsule(
        capsule: Arc<ModelCapsule>,
        source_path: Option<PathBuf>,
    ) -> Result<Self, String> {
        let weights = Arc::new(GlintWeights::from_capsule(&capsule)?);
        Ok(Self {
            weights,
            source_path,
            gpu_pipes: OnceLock::new(),
        })
    }

    /// Read, SHA-256-verify, and instantiate a GLINT `.gmdl` capsule from disk.
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let capsule = ModelCapsule::from_file(path).map_err(|e| e.to_string())?;
        Self::from_capsule(Arc::new(capsule), Some(path.to_path_buf()))
    }

    #[inline]
    pub fn weights(&self) -> &GlintWeights {
        &self.weights
    }

    #[inline]
    pub fn config(&self) -> &GlintConfig {
        &self.weights.cfg
    }

    fn get_or_build_gpu_pipes(&self, gpu: &gauge_gpu::Gpu) -> Option<Arc<GlintGpuPipelines>> {
        self.gpu_pipes
            .get_or_init(|| match GlintGpuPipelines::build(gpu, &self.weights) {
                Ok(pipes) => Some(Arc::new(pipes)),
                Err(err) => {
                    eprintln!("[gauge-glint] GPU pipeline initialization failed ({err}); CPU fallback active");
                    None
                }
            })
            .clone()
    }
}

impl OpticalResidualOracle for GlintRuntime {
    fn descriptor(&self) -> OpticalOracleDescriptor {
        let preset = match (self.weights.cfg.base_dim, self.weights.cfg.depth) {
            (24, 1) => Some("research".to_owned()),
            (96, 2) => Some("scaled".to_owned()),
            (w, d) => Some(format!("w{w}d{d}")),
        };
        OpticalOracleDescriptor {
            id: self.weights.model_id.clone(),
            name: format!("GLINT {} ({})", self.weights.version, self.weights.model_id),
            kind: OpticalBackendKind::EmbeddedGlint,
            deterministic: true,
            version: self.weights.version.clone(),
            preset,
        }
    }

    fn digest(&self) -> Option<[u8; 32]> {
        Some(self.weights.digest_sha256)
    }

    fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    fn open_session(
        &self,
        gpu: Option<&gauge_gpu::Gpu>,
        spec: &OpticalSessionSpec,
    ) -> OpticalResult<Box<dyn OpticalResidualSession>> {
        let pipes = gpu.and_then(|g| self.get_or_build_gpu_pipes(g));
        Ok(Box::new(GlintSession::new(
            Arc::clone(&self.weights),
            pipes,
            spec.clone(),
        )))
    }
}

/// Loader installed in `gauge_engine::init_unified_backends()` to load explicit `.gmdl` GLINT
/// overrides (`--glint /path/to/glint.gmdl`) without coupling `gauge-compose` or `gauge-render`
/// to `gauge-glint`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GlintLoader;

impl OpticalResidualLoader for GlintLoader {
    fn load_from_path(&self, path: &Path) -> Result<Arc<dyn OpticalResidualOracle>, String> {
        let rt = GlintRuntime::load_file(path)?;
        Ok(Arc::new(rt))
    }
}

fn init_default_optical_residual_with(
    env_override: Option<&OsStr>,
    local_cfg: &gauge_gmdl::LocalModelsConfig,
    models_dir: Option<&Path>,
) -> Arc<dyn OpticalResidualOracle> {
    if let Some(val) = env_override {
        if is_glint_disabled_env(val) {
            return Arc::new(ZeroModelOpticalResidual);
        }
        let path = Path::new(val);
        match GlintRuntime::load_file(path) {
            Ok(rt) => return Arc::new(rt),
            Err(err) => {
                eprintln!(
                    "[gauge-glint] failed to load GAUGE_GLINT_GMDL `{}` ({err}); falling back to ZeroModel optics",
                    path.display()
                );
                return Arc::new(ZeroModelOpticalResidual);
            }
        }
    }
    if local_cfg.zero_model {
        return Arc::new(ZeroModelOpticalResidual);
    }
    if let Some(raw) = local_cfg.glint.as_deref() {
        if is_glint_disabled_env(OsStr::new(raw)) {
            return Arc::new(ZeroModelOpticalResidual);
        }
        let path = Path::new(raw);
        match GlintRuntime::load_file(path) {
            Ok(rt) => return Arc::new(rt),
            Err(err) => {
                eprintln!(
                    "[gauge-glint] failed to load generation.json models.glint `{}` ({err}); falling back to ZeroModel optics",
                    path.display()
                );
                return Arc::new(ZeroModelOpticalResidual);
            }
        }
    }
    if let Some(path) = models_dir.and_then(resolve_default_glint_gmdl_in) {
        match GlintRuntime::load_file(&path) {
            Ok(rt) => return Arc::new(rt),
            Err(err) => {
                eprintln!(
                    "[gauge-glint] failed to load GLINT capsule `{}` ({err}); falling back to ZeroModel optics",
                    path.display()
                );
            }
        }
    }
    Arc::new(ZeroModelOpticalResidual)
}

/// Discover and load the default GLINT `.gmdl` capsule:
/// 1. `GAUGE_GLINT_GMDL=off`/`0`/empty forces pure analytical [`ZeroModelOpticalResidual`].
/// 2. Explicit `GAUGE_GLINT_GMDL=<path>` overrides `~/.gauge/generation.json`.
/// 3. `~/.gauge/generation.json` (`models.zero_model` / `models.glint`) overrides `~/.gauge/models/`.
/// 4. Installed capsules in `~/.gauge/models/` load GLINT; otherwise falls back to
///    [`ZeroModelOpticalResidual`].
pub fn init_default_optical_residual() -> Arc<dyn OpticalResidualOracle> {
    let env_val = std::env::var_os("GAUGE_GLINT_GMDL");
    let user_dir = gauge_paths::user_dir();
    let local_cfg = gauge_gmdl::LocalModelsConfig::load_from_user_dir(user_dir.as_deref());
    let models_dir = user_dir.map(|d| d.join("models"));
    init_default_optical_residual_with(env_val.as_deref(), &local_cfg, models_dir.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_gpu::optical::OpticalFrameCpuInputs;

    #[test]
    fn discovery_precedence_and_zero_model_fallback() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();
        let default_cfg = gauge_gmdl::LocalModelsConfig::default();

        // 1. Empty models dir + unset env -> ZeroModelOpticalResidual.
        let o_empty = init_default_optical_residual_with(None, &default_cfg, Some(dir));
        assert_eq!(o_empty.descriptor().kind, OpticalBackendKind::ZeroModel);
        assert!(!o_empty.is_active());

        // 2. Corrupt file -> graceful ZeroModel fallback.
        let bad = dir.join("glint_research.gmdl");
        std::fs::write(&bad, b"corrupt").unwrap();
        let o_bad = init_default_optical_residual_with(None, &default_cfg, Some(dir));
        assert_eq!(o_bad.descriptor().kind, OpticalBackendKind::ZeroModel);

        // 3. Valid capsule in models_dir -> loads EmbeddedGlint.
        let cfg = GlintConfig::sized(8, 1);
        let cap = build_glint_0003_capsule("gauge.glint.test", &cfg, true, true, 7).unwrap();
        std::fs::write(&bad, cap.to_bytes().unwrap()).unwrap();
        let o_dir = init_default_optical_residual_with(None, &default_cfg, Some(dir));
        assert_eq!(o_dir.descriptor().kind, OpticalBackendKind::EmbeddedGlint);
        assert_eq!(o_dir.descriptor().id, "gauge.glint.test");
        assert!(o_dir.is_active());

        // 4. generation.json `zero_model = true` overrides models_dir -> ZeroModel.
        let zm_cfg = gauge_gmdl::LocalModelsConfig {
            zero_model: true,
            ..Default::default()
        };
        let o_zm = init_default_optical_residual_with(None, &zm_cfg, Some(dir));
        assert_eq!(o_zm.descriptor().kind, OpticalBackendKind::ZeroModel);

        // 5. generation.json `models.glint` custom path overrides models_dir.
        let explicit = dir.join("custom.gmdl");
        let cap2 = build_glint_0003_capsule("gauge.glint.explicit", &cfg, false, false, 9).unwrap();
        std::fs::write(&explicit, cap2.to_bytes().unwrap()).unwrap();
        let gen_cfg = gauge_gmdl::LocalModelsConfig {
            glint: Some(explicit.display().to_string()),
            ..Default::default()
        };
        let o_gen = init_default_optical_residual_with(None, &gen_cfg, Some(dir));
        assert_eq!(o_gen.descriptor().id, "gauge.glint.explicit");

        // 6. GAUGE_GLINT_GMDL=off/0/"" overrides generation.json and models_dir -> ZeroModel.
        for off in ["off", "OFF", "0", ""] {
            let o_off =
                init_default_optical_residual_with(Some(OsStr::new(off)), &gen_cfg, Some(dir));
            assert_eq!(o_off.descriptor().kind, OpticalBackendKind::ZeroModel);
        }

        // 7. Explicit GAUGE_GLINT_GMDL env path overrides even `generation.json` zero_model=true.
        let o_exp =
            init_default_optical_residual_with(Some(explicit.as_os_str()), &zm_cfg, Some(dir));
        assert_eq!(o_exp.descriptor().id, "gauge.glint.explicit");
    }

    #[test]
    fn resolve_default_glint_gmdl_in_follows_priority_order() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();
        assert_eq!(resolve_default_glint_gmdl_in(dir), None);
        for name in [
            "glint_nano.gmdl",
            "glint_research.gmdl",
            "glint_pro.gmdl",
            "glint_scaled.gmdl",
            "glint.gmdl",
        ] {
            let p = dir.join(name);
            std::fs::write(&p, name.as_bytes()).unwrap();
            assert_eq!(resolve_default_glint_gmdl_in(dir), Some(p));
        }
    }

    #[test]
    fn zero_init_homotopy_matches_zero_model_bit_exactly() {
        let mut cfg = GlintConfig::sized(8, 1);
        cfg.init_noise_sigma = 0.0;
        let cap = build_glint_0003_capsule("gauge.glint.zero", &cfg, true, false, 11).unwrap();
        let rt = GlintRuntime::from_capsule(Arc::new(cap), None).unwrap();
        assert!(rt.weights().is_zero_out_proj());

        let (w, h) = (16usize, 12usize);
        let base_rgb: Vec<f32> = (0..(w * h * 3))
            .map(|i| ((i as f32) * 0.017).sin().abs() * 3.5)
            .collect();
        let spec = OpticalSessionSpec {
            width: w as u32,
            height: h as u32,
            ..Default::default()
        };
        let mut sess = rt.open_session(None, &spec).unwrap();
        let out = sess
            .refine_cpu(&OpticalFrameCpuInputs {
                width: w as u32,
                height: h as u32,
                frame_index: 0,
                is_cut_or_seek: true,
                base_is_beauty: false,
                base_rgb: &base_rgb,
                indirect_diffuse: None,
                indirect_specular: None,
                volume_radiance: None,
                sss_radiance: None,
                albedo: None,
                normals_cam: None,
                depth: None,
                pbr: None,
                motion_bwd: None,
                disocclusion: None,
                canonical_xyz: None,
                entity_id: None,
                footage_rgb: None,
                footage_alpha: None,
                precision: None,
                anisotropy: None,
                fixed_noise: None,
                nfe_override: None,
            })
            .unwrap();
        assert_eq!(out.hdr_rgb, base_rgb);
    }

    #[test]
    fn ewa_adjoint_inner_product_is_exact() {
        let cfg = GlintConfig::sized(8, 1);
        let proj = projector::MetricNyquistProjector::from_config(&cfg);
        let (h, w) = (11usize, 13usize);
        let hw = h * w;
        let mut aniso = vec![0.0f32; 3 * hw];
        for i in 0..hw {
            aniso[i] = 0.2 + 0.6 * ((i % 7) as f32 / 7.0);
            aniso[hw + i] = 0.1 * (((i % 5) as f32) - 2.0) / 2.0;
            aniso[2 * hw + i] = 0.3 + 0.5 * ((i % 11) as f32 / 11.0);
        }
        let prec = vec![10.0f32; hw];
        let gates = proj.build_gates(Some(&prec), Some(&aniso), h, w, Some(5.0), true);
        let ew = gates.ewa_weights.as_deref().expect("sub_nyquist EWA");
        let x: Vec<f32> = (0..(3 * hw)).map(|i| ((i as f32) * 0.31).sin()).collect();
        let y: Vec<f32> = (0..(3 * hw)).map(|i| ((i as f32) * 0.27).cos()).collect();
        let lx = proj.apply_ewa(&x, ew, 3, h, w);
        let lty = proj.apply_ewa_adjoint(&y, ew, 3, h, w);
        let lhs: f64 = y
            .iter()
            .zip(lx.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let rhs: f64 = lty
            .iter()
            .zip(x.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let rel = (lhs - rhs).abs() / lhs.abs().max(1.0);
        assert!(
            rel < 1e-6,
            "adjoint mismatch: lhs={lhs}, rhs={rhs}, rel={rel}"
        );
    }
}
