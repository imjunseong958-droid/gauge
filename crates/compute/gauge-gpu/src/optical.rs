//! Engine-native Tier-2 optical residual oracle contract, Zero-Copy GPU/CPU session traits,
//! and process-wide registry (`ZeroModel` -> `GLINT .gmdl`).
//!
//! Mirrors `gauge_sim::accel::PhysicsAccelerator` for Tier-1 physics:
//! - `gauge-gpu` itself carries zero model-format or neural-runtime dependencies.
//! - First-party `crates/compute/gauge-glint` implements [`OpticalResidualOracle`] and
//!   [`OpticalResidualLoader`] and installs them once inside
//!   `gauge_engine::init_unified_backends()` (enforced via `clippy.toml`).
//! - When GLINT is disabled (`GAUGE_GLINT_GMDL=off` / `OpticalMode::Off`) or no `.gmdl` capsule
//!   is installed, [`ZeroModelOpticalResidual`] provides a deterministic zero-overhead identity
//!   pass-through.

pub use gauge_raster::zbuf::SurfaceCamera;
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, RwLock};

/// Classification of an optical residual oracle backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpticalBackendKind {
    ZeroModel,
    EmbeddedGlint,
    Composite,
}

/// Caller-requested optical residual mode (`--glint <auto|off|path>` / `RenderOptions.glint`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpticalMode {
    /// Use the process-wide installed optical residual oracle (`GLINT .gmdl` if available, else
    /// [`ZeroModelOpticalResidual`]).
    #[default]
    Auto,
    /// Force pure analytical [`ZeroModelOpticalResidual`] (bypass GLINT).
    Off,
    /// Load an explicit `.gmdl` capsule override from disk via the registered loader.
    Path(PathBuf),
}

impl OpticalMode {
    /// Parse a CLI/RPC string (`"auto"`, `"off"`, `"0"`, `"none"`, or a `.gmdl` filesystem path).
    pub fn parse_str(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            Self::Auto
        } else if trimmed.eq_ignore_ascii_case("off")
            || trimmed == "0"
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("false")
        {
            Self::Off
        } else {
            Self::Path(PathBuf::from(trimmed))
        }
    }

    #[inline]
    pub fn is_off(&self) -> bool {
        matches!(self, Self::Off)
    }
}

impl FromStr for OpticalMode {
    type Err = Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self::parse_str(s))
    }
}

impl fmt::Display for OpticalMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Off => f.write_str("off"),
            Self::Path(path) => write!(f, "{}", path.display()),
        }
    }
}

/// Metadata identifying an optical residual oracle implementation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpticalOracleDescriptor {
    pub id: String,
    pub name: String,
    pub kind: OpticalBackendKind,
    pub deterministic: bool,
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
}

/// Serializable manifest snapshot describing an installed or resolved optical residual oracle
/// (for `gauge contract`, worker handshakes, editor settings, and reproducibility logs).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpticalOracleManifest {
    pub oracle: OpticalOracleDescriptor,
    pub digest_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_path: Option<String>,
}

/// Errors returned by Tier-2 optical residual session setup or per-frame refinement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpticalError {
    InvalidInput(String),
    GpuUnavailable(String),
    Backend(String),
    Cancelled,
}

impl fmt::Display for OpticalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid optical residual input: {msg}"),
            Self::GpuUnavailable(msg) => write!(f, "optical residual GPU unavailable: {msg}"),
            Self::Backend(msg) => write!(f, "optical residual backend error: {msg}"),
            Self::Cancelled => f.write_str("optical residual refinement cancelled"),
        }
    }
}

impl std::error::Error for OpticalError {}

pub type OpticalResult<T> = Result<T, OpticalError>;

/// One paired canonical reference frame (`ref_rgb`, `ref_canonical_xyz`, `ref_mask`) held by a
/// session for non-parametric `CanonicalRefFusion`.
#[derive(Clone, Debug, PartialEq)]
pub struct OpticalPairedRef {
    pub width: u32,
    pub height: u32,
    pub entity_id: u32,
    /// Linear HDR RGB `[height * width * 3]`.
    pub rgb: Vec<f32>,
    /// Rest-pose canonical 3D coordinates `[height * width * 3]`.
    pub canonical_xyz: Vec<f32>,
    /// Foreground coverage mask `[height * width]`.
    pub mask: Vec<f32>,
}

/// Configuration for opening a per-sequence / per-shot [`OpticalResidualSession`].
#[derive(Clone, Debug, PartialEq)]
pub struct OpticalSessionSpec {
    pub width: u32,
    pub height: u32,
    /// GLINT mode index (`0=forward, 1=inverse, 2=relight, 3=harmonize, 4=complete, 5=compose_4d`).
    pub mode: u8,
    /// Optional NFE step count (`1..=4`; `None` uses the capsule config default).
    pub nfe: Option<u32>,
    /// Deterministic RNG seed for Lagrangian noise transport.
    pub seed: u64,
    /// Minimum precision threshold for hard-lock observed pixel preservation.
    pub preserve_observed_min_precision: f32,
    /// Enable Metric-Nyquist orthogonal projection when observations are present.
    pub use_metric_nyquist_gating: bool,
    /// Optional paired canonical references cached for the duration of the session.
    pub paired_refs: Vec<OpticalPairedRef>,
}

impl Default for OpticalSessionSpec {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            mode: 0,
            nfe: None,
            seed: 0,
            preserve_observed_min_precision: 1e6,
            use_metric_nyquist_gating: true,
            paired_refs: Vec::new(),
        }
    }
}

/// Zero-Copy GPU AOV & linear radiance views handed from `gauge-compose` directly to
/// [`OpticalResidualSession::refine_gpu`] with zero CPU readback.
pub struct OpticalFrameGpuInputs<'a> {
    pub width: u32,
    pub height: u32,
    pub frame_index: u64,
    pub is_cut_or_seek: bool,
    /// When `true`, `base_radiance` already contains combined direct + indirect beauty radiance
    /// (e.g. `gauge-compose` beauty canvas) so decomposed indirect passes condition the network
    /// without being double-counted into `L_init`.
    pub base_is_beauty: bool,
    /// Premultiplied linear-light RGBA32Float working texture from `gauge-compose`.
    pub base_radiance: &'a wgpu::TextureView,
    /// Optional GPU decomposed radiance & surface AOV textures (`Rgba32Float`).
    pub indirect_diffuse: Option<&'a wgpu::TextureView>,
    pub indirect_specular: Option<&'a wgpu::TextureView>,
    pub volume_radiance: Option<&'a wgpu::TextureView>,
    pub sss_radiance: Option<&'a wgpu::TextureView>,
    pub albedo: Option<&'a wgpu::TextureView>,
    pub pbr: Option<&'a wgpu::TextureView>,
    pub depth: Option<&'a wgpu::TextureView>,
    pub normals: Option<&'a wgpu::TextureView>,
    pub motion_bwd: Option<&'a wgpu::TextureView>,
    pub ids: Option<&'a wgpu::TextureView>,
    /// Optional GPU observation / conditioning views (`Rgba32Float`):
    /// `footage_rgb` (RGB linear radiance), `footage_alpha` (R coverage in `[0, 1]`),
    /// `precision` (R observation precision $\Lambda$), `anisotropy` (RGB `[Gxx, Gxy, Gyy]`),
    /// `disocclusion` (R in `[0, 1]`), and `canonical_xyz` (RGB rest-pose coordinates, `NaN` where invalid).
    pub footage_rgb: Option<&'a wgpu::TextureView>,
    pub footage_alpha: Option<&'a wgpu::TextureView>,
    pub precision: Option<&'a wgpu::TextureView>,
    pub anisotropy: Option<&'a wgpu::TextureView>,
    pub disocclusion: Option<&'a wgpu::TextureView>,
    pub canonical_xyz: Option<&'a wgpu::TextureView>,
    /// Optional per-pixel entity IDs `[height * width]` when `surface_aovs` is absent.
    pub entity_id: Option<&'a [u32]>,
    /// Optional GPU-resident banded visibility AOVs emitted by [`crate::Frame::vis_emit_aovs`].
    pub surface_aovs: Option<&'a crate::depth::SurfaceAovsOnGpu>,
    /// Optional pre-generated unit Gaussian noise `[3 * height * width]` (CHW layout) for
    /// deterministic parity testing.
    pub fixed_noise: Option<&'a [f32]>,
    /// Optional per-frame NFE override (`1..=4`).
    pub nfe_override: Option<u32>,
}

/// CPU-resident physical conditioning & observation slices handed to
/// [`OpticalResidualSession::refine_cpu`] (headless CI, software fallback, and numerical parity).
pub struct OpticalFrameCpuInputs<'a> {
    pub width: u32,
    pub height: u32,
    pub frame_index: u64,
    pub is_cut_or_seek: bool,
    /// When `true`, `base_rgb` already contains combined direct + indirect beauty radiance so
    /// decomposed indirect passes condition the network without double-counting into `L_init`.
    pub base_is_beauty: bool,
    /// Linear HDR RGB `[height * width * 3]` (direct or combined base radiance).
    pub base_rgb: &'a [f32],
    /// Optional decomposed linear RGB passes `[height * width * 3]` each.
    pub indirect_diffuse: Option<&'a [f32]>,
    pub indirect_specular: Option<&'a [f32]>,
    pub volume_radiance: Option<&'a [f32]>,
    pub sss_radiance: Option<&'a [f32]>,
    pub albedo: Option<&'a [f32]>,
    /// Camera-space normals `[height * width * 3]`.
    pub normals_cam: Option<&'a [f32]>,
    /// Linear metric depth `[height * width]`.
    pub depth: Option<&'a [f32]>,
    /// PBR `[roughness, metallic, ao, emission]` `[height * width * 4]`.
    pub pbr: Option<&'a [f32]>,
    /// Backward optical flow `[dx, dy]` in pixels `[height * width * 2]`.
    pub motion_bwd: Option<&'a [f32]>,
    /// Disocclusion mask `[height * width]`.
    pub disocclusion: Option<&'a [f32]>,
    /// Canonical rest-pose coordinates `[height * width * 3]` and entity IDs `[height * width]`.
    pub canonical_xyz: Option<&'a [f32]>,
    pub entity_id: Option<&'a [u32]>,
    /// Observed footage RGB `[height * width * 3]`, optional footage alpha `[height * width]`,
    /// observation precision `[height * width]`, and Pullback Metric anisotropy `[Gxx, Gxy, Gyy]`
    /// `[height * width * 3]`.
    pub footage_rgb: Option<&'a [f32]>,
    pub footage_alpha: Option<&'a [f32]>,
    pub precision: Option<&'a [f32]>,
    pub anisotropy: Option<&'a [f32]>,
    /// Optional pre-generated unit Gaussian noise `[3 * height * width]` (CHW layout) for
    /// deterministic parity testing.
    pub fixed_noise: Option<&'a [f32]>,
    /// Optional per-frame NFE override (`1..=4`).
    pub nfe_override: Option<u32>,
}

/// Telemetry reported for a single refined frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpticalFrameStats {
    pub nfe: u32,
    pub used_gpu: bool,
    pub zero_model_passthrough: bool,
    pub guard_fallback: bool,
    pub pcg_iters: u32,
    pub observed_pixels_locked: u64,
}

/// Output of [`OpticalResidualSession::refine_cpu`].
#[derive(Clone, Debug, PartialEq)]
pub struct OpticalFrameCpuOutput {
    pub width: u32,
    pub height: u32,
    /// Refined linear HDR RGB `[height * width * 3]`.
    pub hdr_rgb: Vec<f32>,
    pub stats: OpticalFrameStats,
}

/// Per-sequence / per-shot stateful optical residual session holding 1-frame causal temporal
/// memory and optional cached paired canonical references.
pub trait OpticalResidualSession: Send {
    /// Zero-Copy GPU pass: record compute work onto `encoder` reading `frame` AOV texture views
    /// and writing linear HDR premultiplied RGBA32Float into `out_hdr` with zero CPU readback.
    fn refine_gpu(
        &mut self,
        gpu: &crate::Gpu,
        encoder: &mut wgpu::CommandEncoder,
        frame: &OpticalFrameGpuInputs<'_>,
        out_hdr: &wgpu::TextureView,
    ) -> OpticalResult<OpticalFrameStats>;

    /// CPU fallback / reference path for headless CI, software mode, and parity verification.
    fn refine_cpu(
        &mut self,
        frame: &OpticalFrameCpuInputs<'_>,
    ) -> OpticalResult<OpticalFrameCpuOutput>;

    /// Flush 1-frame causal temporal memory and noise state on shot cuts or random seeks.
    fn reset_temporal_state(&mut self);
}

/// Tier-2 observation null-space optical residual oracle (`ZeroModel` or embedded `GLINT .gmdl`).
pub trait OpticalResidualOracle: Send + Sync {
    fn descriptor(&self) -> OpticalOracleDescriptor;

    fn digest(&self) -> Option<[u8; 32]> {
        None
    }

    fn source_path(&self) -> Option<&Path> {
        None
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.descriptor().kind != OpticalBackendKind::ZeroModel
    }

    /// Open a stateful sequence/shot refinement session (holding 1-frame causal memory and
    /// optional `paired_refs`).
    fn open_session(
        &self,
        gpu: Option<&crate::Gpu>,
        spec: &OpticalSessionSpec,
    ) -> OpticalResult<Box<dyn OpticalResidualSession>>;
}

/// Factory hook registered once by `gauge_engine::init_unified_backends()` so callers with an
/// explicit `.gmdl` path (`OpticalMode::Path`) can load a GLINT capsule without depending on
/// `gauge-glint`.
pub trait OpticalResidualLoader: Send + Sync {
    fn load_from_path(&self, path: &Path) -> Result<Arc<dyn OpticalResidualOracle>, String>;
}

/// Built-in deterministic `ZeroModel` optical oracle (zero weights, bit-exact identity
/// pass-through of rendered linear HDR radiance).
#[derive(Clone, Copy, Debug, Default)]
pub struct ZeroModelOpticalResidual;

struct ZeroModelOpticalSession;

impl OpticalResidualSession for ZeroModelOpticalSession {
    fn refine_gpu(
        &mut self,
        gpu: &crate::Gpu,
        encoder: &mut wgpu::CommandEncoder,
        frame: &OpticalFrameGpuInputs<'_>,
        out_hdr: &wgpu::TextureView,
    ) -> OpticalResult<OpticalFrameStats> {
        use wgpu::util::DeviceExt;
        let uniforms = crate::Uniforms::default();
        let ubytes = uniforms.bytes();
        let ubuf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-optical-copy-u"),
                contents: &ubytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-optical-copy-bg"),
            layout: &gpu.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(frame.base_radiance),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&gpu.dummy),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(out_hdr),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gauge-optical-copy"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&gpu.between);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(frame.width.div_ceil(16), frame.height.div_ceil(16), 1);
        Ok(OpticalFrameStats {
            nfe: 0,
            used_gpu: true,
            zero_model_passthrough: true,
            guard_fallback: false,
            pcg_iters: 0,
            observed_pixels_locked: 0,
        })
    }

    fn refine_cpu(
        &mut self,
        frame: &OpticalFrameCpuInputs<'_>,
    ) -> OpticalResult<OpticalFrameCpuOutput> {
        let expected = frame.width as usize * frame.height as usize * 3;
        if frame.base_rgb.len() != expected {
            return Err(OpticalError::InvalidInput(format!(
                "base_rgb length {} does not match {}x{}x3 ({expected})",
                frame.base_rgb.len(),
                frame.width,
                frame.height
            )));
        }
        Ok(OpticalFrameCpuOutput {
            width: frame.width,
            height: frame.height,
            hdr_rgb: frame.base_rgb.to_vec(),
            stats: OpticalFrameStats {
                nfe: 0,
                used_gpu: false,
                zero_model_passthrough: true,
                guard_fallback: false,
                pcg_iters: 0,
                observed_pixels_locked: 0,
            },
        })
    }

    fn reset_temporal_state(&mut self) {}
}

impl OpticalResidualOracle for ZeroModelOpticalResidual {
    fn descriptor(&self) -> OpticalOracleDescriptor {
        OpticalOracleDescriptor {
            id: "gauge.zero_model.optical".to_owned(),
            name: "Deterministic Zero-Model Optics".to_owned(),
            kind: OpticalBackendKind::ZeroModel,
            deterministic: true,
            version: env!("CARGO_PKG_VERSION").to_owned(),
            preset: None,
        }
    }

    fn open_session(
        &self,
        _gpu: Option<&crate::Gpu>,
        _spec: &OpticalSessionSpec,
    ) -> OpticalResult<Box<dyn OpticalResidualSession>> {
        Ok(Box::new(ZeroModelOpticalSession))
    }
}

static GLOBAL_OPTICAL_ORACLE: RwLock<Option<Arc<dyn OpticalResidualOracle>>> = RwLock::new(None);
static GLOBAL_OPTICAL_LOADER: RwLock<Option<Arc<dyn OpticalResidualLoader>>> = RwLock::new(None);

/// Install the process-wide [`OpticalResidualOracle`].
///
/// Must only be called from `gauge_engine::init_unified_backends()` (enforced via `clippy.toml`).
pub fn register_optical_residual(oracle: Arc<dyn OpticalResidualOracle>) {
    let mut guard = GLOBAL_OPTICAL_ORACLE
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(oracle);
}

/// Install the process-wide per-path [`OpticalResidualLoader`].
///
/// Must only be called from `gauge_engine::init_unified_backends()` (enforced via `clippy.toml`).
pub fn register_optical_residual_loader(loader: Arc<dyn OpticalResidualLoader>) {
    let mut guard = GLOBAL_OPTICAL_LOADER
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(loader);
}

/// Return the active process-wide [`OpticalResidualOracle`], defaulting to
/// [`ZeroModelOpticalResidual`].
pub fn optical_residual() -> Arc<dyn OpticalResidualOracle> {
    let guard = GLOBAL_OPTICAL_ORACLE
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .as_ref()
        .map(Arc::clone)
        .unwrap_or_else(|| Arc::new(ZeroModelOpticalResidual))
}

/// Load a per-render or per-call optical residual override from `path` via the registered loader.
pub fn load_optical_residual_override(
    path: &Path,
) -> Result<Arc<dyn OpticalResidualOracle>, String> {
    let loader = {
        let guard = GLOBAL_OPTICAL_LOADER
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.as_ref().map(Arc::clone)
    };
    let Some(loader) = loader else {
        return Err(format!(
            "no optical residual loader registered to load '{}'",
            path.display()
        ));
    };
    loader.load_from_path(path)
}

/// Resolve an [`OpticalMode`] into a concrete [`OpticalResidualOracle`] handle.
pub fn resolve_optical_residual(
    mode: &OpticalMode,
) -> Result<Arc<dyn OpticalResidualOracle>, String> {
    match mode {
        OpticalMode::Auto => Ok(optical_residual()),
        OpticalMode::Off => Ok(Arc::new(ZeroModelOpticalResidual)),
        OpticalMode::Path(path) => load_optical_residual_override(path),
    }
}

/// Return the 32-byte SHA-256 digest of the active process-wide optical oracle, if any.
pub fn optical_residual_digest() -> Option<[u8; 32]> {
    optical_residual().digest()
}

/// Deterministic 64-bit FNV-1a digest identifying an optical oracle and weight hash for
/// frame/section cache invalidation.
pub fn optical_residual_digest_u64_for(oracle: &dyn OpticalResidualOracle) -> u64 {
    let desc = oracle.descriptor();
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
    if let Some(preset) = desc.preset.as_deref() {
        mix(preset.as_bytes());
    }
    if let Some(d) = oracle.digest() {
        mix(&d);
    }
    h
}

/// Deterministic 64-bit FNV-1a digest for the currently active process-wide optical oracle.
pub fn optical_residual_digest_u64() -> u64 {
    let oracle = optical_residual();
    optical_residual_digest_u64_for(oracle.as_ref())
}

/// Build a serializable [`OpticalOracleManifest`] for a specific oracle.
pub fn optical_residual_manifest_for(oracle: &dyn OpticalResidualOracle) -> OpticalOracleManifest {
    let digest_hex = oracle.digest().map(encode_hex_32);
    let source_path = oracle.source_path().map(|p| p.display().to_string());
    OpticalOracleManifest {
        oracle: oracle.descriptor(),
        digest_hex,
        source_path,
    }
}

/// Build a serializable [`OpticalOracleManifest`] for the active process-wide optical oracle.
pub fn optical_residual_manifest() -> OpticalOracleManifest {
    let oracle = optical_residual();
    optical_residual_manifest_for(oracle.as_ref())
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
