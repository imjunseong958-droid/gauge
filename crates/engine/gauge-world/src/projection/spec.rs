//! JSON spec and PNG/binary file I/O adapter for `gauge scene` with `op: "project"`.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::scene_glb::textures::{png_grey_of, png_of};
use gauge_media::error::{EngineError, Result};

use super::intrinsic::{
    estimate_tangential_displacement, separate_shadow_albedo, validate_displacement_config,
    validate_shadow_albedo_config, DisplacementConfig, ShadowAlbedoConfig,
};
use super::lighting::ShLightProbe;
use super::sheaf::SheafHarmonization;
use super::vdtm::{
    render_vdtm_view, validate_vdtm_config, validate_vdtm_config_scalars, VdtmConfig, VdtmMeshRef,
};
use super::{
    project_multiframe_uv, FrameObservation, ProjectionConfig, ProjectionMeshRef, RigidFramePose,
    WorldCameraKey, MAX_ATLAS_SIDE, MAX_OBSERVATIONS, MAX_TOTAL_OBS_PIXELS,
};

const MAX_OBS_SIDE: u32 = 16384;
const MAX_MESH_VERTS: usize = 1 << 24;
const MAX_MESH_TRIS: usize = 1 << 24;

/// Optional BVH soft-shadow / ratio-image albedo separation request nested inside [`ProjectSpec`].
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowAlbedoSpec {
    #[serde(default)]
    pub config: ShadowAlbedoConfig,
    /// Optional sRGB PNG output for separated diffuse albedo.
    #[serde(default)]
    pub albedo_out: Option<PathBuf>,
    /// Optional 8-bit greyscale PNG output for golden-angle BVH soft-shadow visibility matte.
    #[serde(default)]
    pub visibility_out: Option<PathBuf>,
    /// Optional raw little-endian `f32` irradiance buffer (`W * H * 3`).
    #[serde(default)]
    pub irradiance_out: Option<PathBuf>,
}

/// Optional tangential residual micro-displacement diagnostic request nested inside [`ProjectSpec`].
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DisplacementSpec {
    #[serde(default)]
    pub config: DisplacementConfig,
    /// Optional 8-bit greyscale PNG output for tangential slip ghosting heatmap.
    #[serde(default)]
    pub ghosting_out: Option<PathBuf>,
    /// Optional raw little-endian `f32` atlas-texel displacement vectors (`W * H * 2`).
    #[serde(default)]
    pub displacement_uv_out: Option<PathBuf>,
    /// Optional raw little-endian `f32` world-tangent displacement vectors (`W * H * 2`).
    #[serde(default)]
    pub displacement_world_out: Option<PathBuf>,
    /// Optional raw little-endian `f32` symmetric slip RMS in world units (`W * H`).
    #[serde(default)]
    pub slip_out: Option<PathBuf>,
    /// Optional raw little-endian `f32` signed normal-parallax offset (`W * H`).
    #[serde(default)]
    pub normal_offset_out: Option<PathBuf>,
    /// Optional raw little-endian `f32` 2×2 structure-tensor conditioning (`W * H`).
    #[serde(default)]
    pub condition_out: Option<PathBuf>,
}

/// One calibrated reference frame passed to `gauge scene` `op: "project"` or `op: "vdtm"`.
///
/// Provide either `png_path` (RGB/RGBA/greyscale 8-bit PNG) **or** raw packed RGB `rgb_path`
/// together with `width` and `height`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectObservationSpec {
    /// Optional PNG frame path (resolved relative to the spec directory).
    #[serde(default)]
    pub png_path: Option<PathBuf>,
    /// Optional raw `u8` RGB buffer path (`width * height * 3` bytes).
    #[serde(default)]
    pub rgb_path: Option<PathBuf>,
    /// Required when using `rgb_path`; validated against PNG header when using `png_path`.
    #[serde(default)]
    pub width: Option<u32>,
    /// Required when using `rgb_path`; validated against PNG header when using `png_path`.
    #[serde(default)]
    pub height: Option<u32>,
    /// Calibrated Gauge camera (`gen=camera@1`) for this frame.
    #[serde(default)]
    pub camera: WorldCameraKey,
    /// Optional rigid object pose `T = (R, t)` mapping canonical mesh vertices to world space.
    #[serde(default)]
    pub object_pose: Option<RigidFramePose>,
    /// Optional per-pixel validity mask PNG (opaque non-black = valid; transparent or black = invalid).
    #[serde(default)]
    pub mask_png_path: Option<PathBuf>,
    /// Optional raw `u8` validity mask (`width * height` bytes; `0` = invalid).
    #[serde(default)]
    pub mask_path: Option<PathBuf>,
    /// Optional per-frame non-rigid deformed canonical vertices (`N × 3`).
    #[serde(default)]
    pub deformed_positions: Option<Vec<[f64; 3]>>,
}

/// What `gauge scene <spec.json>` reads with `op: "project"`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectSpec {
    /// Canonical mesh vertex positions in Gauge world space (frame heights, `+X` right, `+Y` down,
    /// `+Z` away). Supply either `positions` or `positions_f64_path`.
    #[serde(default)]
    pub positions: Option<Vec<[f64; 3]>>,
    /// Raw little-endian `f64` vertex positions (`N * 3 * 8` bytes).
    #[serde(default)]
    pub positions_f64_path: Option<PathBuf>,
    /// Optional vertex normals (`N × 3`). Computed from triangle areas when omitted.
    #[serde(default)]
    pub normals: Option<Vec<[f64; 3]>>,
    /// Per-vertex normalized UV coordinates in `[0, 1]²`. Supply either `uvs` or `uvs_f32_path`.
    #[serde(default)]
    pub uvs: Option<Vec<[f32; 2]>>,
    /// Raw little-endian `f32` vertex UVs (`N * 2 * 4` bytes).
    #[serde(default)]
    pub uvs_f32_path: Option<PathBuf>,
    /// Triangle index triples. Supply either `triangles` or `triangles_u32_path`.
    #[serde(default)]
    pub triangles: Option<Vec<[u32; 3]>>,
    /// Raw little-endian `u32` triangle indices (`M * 3 * 4` bytes).
    #[serde(default)]
    pub triangles_u32_path: Option<PathBuf>,
    /// Calibrated reference frame observations.
    pub observations: Vec<ProjectObservationSpec>,
    /// Output UV atlas width (`1..=4096`).
    pub width: u32,
    /// Output UV atlas height (`1..=4096`).
    pub height: u32,
    /// Projection, exposure-harmonization, specular, and optional hole-fill parameters.
    #[serde(default)]
    pub config: ProjectionConfig,
    /// Required output PNG for raw observed sRGB radiance (unobserved texels remain `[0, 0, 0]`).
    pub out: PathBuf,
    /// Optional output PNG for hole-filled / gutter-extended preview (written when `config.fill_holes`
    /// is not `none`).
    #[serde(default)]
    pub filled_out: Option<PathBuf>,
    /// Optional 8-bit greyscale PNG output for continuous epistemic trust (`0` strictly unobserved).
    #[serde(default)]
    pub trust_out: Option<PathBuf>,
    /// Optional 8-bit greyscale PNG output for multi-view RMS residual (`255` = `residual_scale`).
    #[serde(default)]
    pub residual_out: Option<PathBuf>,
    /// Linear RGB residual value mapped to `255` in `residual_out` (default `0.25`).
    #[serde(default = "default_residual_scale")]
    pub residual_scale: f32,
    /// Optional sRGB PNG output for the normalized Rank-2 Blinn-Phong specular map (written only
    /// when a specular lobe is accepted).
    #[serde(default)]
    pub specular_out: Option<PathBuf>,
    /// Optional raw little-endian `f32` output for per-texel natural-parameter precision (`W * H`).
    #[serde(default)]
    pub precision_out: Option<PathBuf>,
    /// Optional raw little-endian `f32` output for symmetric 2×2 pullback metric `[guu, guv, gvv]`
    /// (`W * H * 3`).
    #[serde(default)]
    pub anisotropy_out: Option<PathBuf>,
    /// Whether to estimate and report a precision-weighted Order-1/Order-2 SH lighting probe.
    #[serde(default)]
    pub estimate_lighting: bool,
    /// Optional 32-ray golden-angle BVH ratio-image shadow/albedo separation pass.
    #[serde(default)]
    pub shadow_albedo: Option<ShadowAlbedoSpec>,
    /// Optional tangential residual micro-displacement ghosting diagnostic pass.
    #[serde(default)]
    pub displacement: Option<DisplacementSpec>,
}

/// What `gauge scene <spec.json>` reads with `op: "vdtm"` (UV-free render-time novel-view camera
/// projection via BVH + Unstructured Lumigraph Rendering + depth-gated EWA).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VdtmSpec {
    #[serde(default)]
    pub positions: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    pub positions_f64_path: Option<PathBuf>,
    #[serde(default)]
    pub normals: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    pub triangles: Option<Vec<[u32; 3]>>,
    #[serde(default)]
    pub triangles_u32_path: Option<PathBuf>,
    pub observations: Vec<ProjectObservationSpec>,
    /// Target novel camera to render.
    #[serde(default)]
    pub novel_camera: WorldCameraKey,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub config: VdtmConfig,
    /// Required sRGB PNG output for rendered novel view (`[0, 0, 0]` on background/unobserved).
    pub out: PathBuf,
    /// Optional 8-bit greyscale silhouette coverage PNG (`255` on mesh hit, `0` on background).
    #[serde(default)]
    pub alpha_out: Option<PathBuf>,
    /// Optional 8-bit greyscale continuous epistemic trust PNG (`0` on background/unobserved).
    #[serde(default)]
    pub trust_out: Option<PathBuf>,
    /// Optional 8-bit greyscale multi-view RMS residual PNG (`255` = `residual_scale`).
    #[serde(default)]
    pub residual_out: Option<PathBuf>,
    #[serde(default = "default_residual_scale")]
    pub residual_scale: f32,
    /// Optional raw little-endian `f32` forward depth buffer (`W * H`, `inf` on background).
    #[serde(default)]
    pub depth_out: Option<PathBuf>,
    /// Optional raw little-endian `f32` observation precision buffer (`W * H`).
    #[serde(default)]
    pub precision_out: Option<PathBuf>,
}

const fn default_residual_scale() -> f32 {
    0.25
}

/// Metadata matching glTF `materials[].extras.specularImage` when Rank-2 specular is accepted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpecularReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out: Option<PathBuf>,
    pub gain: f64,
    pub exponent: f64,
    pub direction_world: [f64; 3],
}

/// JSON summary for the optional `shadow_albedo` pass in [`ProjectReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShadowAlbedoReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub albedo_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub visibility_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub irradiance_out: Option<PathBuf>,
    pub estimated_ambient_rgb: [f64; 3],
    pub estimated_key_rgb: [f64; 3],
    pub key_to_light_dir: [f64; 3],
    pub mean_visibility: f64,
    pub shadowed_ratio: f64,
    pub observed_texels: usize,
    /// Whether the light between surfaces told the lights and the albedo in absolute terms.
    pub absolute: bool,
}

/// JSON summary for the optional `displacement` diagnostic pass in [`ProjectReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DisplacementReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ghosting_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub displacement_uv_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub displacement_world_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slip_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normal_offset_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition_out: Option<PathBuf>,
    pub evaluated_texels: usize,
    pub well_conditioned_texels: usize,
    pub ghosted_texels: usize,
    pub mean_slip_world: f64,
    pub p95_slip_world: f64,
    pub max_slip_world: f64,
    pub mean_abs_normal_offset: f64,
}

/// JSON report printed by `gauge scene` for `op: "project"`.
#[derive(Clone, Debug, Serialize)]
pub struct ProjectReport {
    pub out: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filled_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trust_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub residual_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precision_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anisotropy_out: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub bytes: usize,
    pub total_mesh_texels: usize,
    pub observed_texels: usize,
    pub unobserved_texels: usize,
    pub observed_ratio: f64,
    pub mean_precision: f64,
    pub mean_residual: f64,
    pub max_residual: f64,
    pub sheaf: SheafHarmonization,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub specular: Option<SpecularReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sh_probe: Option<ShLightProbe>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shadow_albedo: Option<ShadowAlbedoReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub displacement: Option<DisplacementReport>,
}

/// JSON report printed by `gauge scene` for `op: "vdtm"`.
#[derive(Clone, Debug, Serialize)]
pub struct VdtmReport {
    pub out: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alpha_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trust_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub residual_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_out: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub precision_out: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub bytes: usize,
    pub mesh_pixels: usize,
    pub observed_pixels: usize,
    pub observed_ratio: f64,
    pub mean_precision: f64,
    pub mean_residual: f64,
    pub max_residual: f64,
    pub sheaf: SheafHarmonization,
}

fn ensure_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::msg(format!("making {}: {e}", parent.display())))?;
    }
    Ok(())
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    ensure_parent(path)?;
    std::fs::write(path, bytes)
        .map_err(|e| EngineError::msg(format!("writing {}: {e}", path.display())))
}

/// Open a regular file without blocking on FIFOs: pre-check `metadata(path)?.is_file()` before
/// `File::open`, then re-verify `file.metadata()?.is_file()` on the opened descriptor.
fn open_regular_file(path: &Path) -> Result<(File, std::fs::Metadata)> {
    let pre = std::fs::metadata(path)
        .map_err(|e| EngineError::msg(format!("reading {}: {e}", path.display())))?;
    if !pre.is_file() {
        return Err(EngineError::msg(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    let file = File::open(path)
        .map_err(|e| EngineError::msg(format!("opening {}: {e}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|e| EngineError::msg(format!("reading {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(EngineError::msg(format!(
            "{} is not a regular file",
            path.display()
        )));
    }
    Ok((file, meta))
}

/// Read a regular file with an upper bound (`exact == None`) or exact required length (`exact == Some(n)`).
///
/// Rejects non-regular files (FIFOs, sockets, `/dev/zero`) and reads through `Read::take` so a
/// concurrently growing file cannot cause unbounded memory allocation.
fn read_regular_bytes(path: &Path, max_bytes: u64, exact: Option<u64>) -> Result<Vec<u8>> {
    let reading = |e: std::io::Error| EngineError::msg(format!("reading {}: {e}", path.display()));
    let (file, meta) = open_regular_file(path)?;
    let stat_len = meta.len();
    if let Some(want) = exact {
        if stat_len != want {
            return Err(EngineError::msg(format!(
                "{} is {stat_len} bytes, expected {want}",
                path.display()
            )));
        }
    } else if stat_len > max_bytes {
        return Err(EngineError::msg(format!(
            "{} is {stat_len} bytes, above the {max_bytes}-byte limit",
            path.display()
        )));
    }
    let limit = exact.unwrap_or(max_bytes);
    let cap = usize::try_from(stat_len.min(limit)).unwrap_or(0);
    let mut out = Vec::with_capacity(cap);
    file.take(limit.saturating_add(1))
        .read_to_end(&mut out)
        .map_err(reading)?;
    if out.len() as u64 > limit {
        return Err(EngineError::msg(format!(
            "{} grew above {limit} bytes while being read",
            path.display()
        )));
    }
    if let Some(want) = exact
        && out.len() as u64 != want
    {
        return Err(EngineError::msg(format!(
            "{} changed while being read ({} bytes, expected {want})",
            path.display(),
            out.len()
        )));
    }
    Ok(out)
}

/// Read a regular file whose length must be bounded by `max_bytes` and a multiple of `stride`,
/// rejecting misaligned files on `stat_len` before allocating any buffer.
fn read_regular_bytes_strided(
    path: &Path,
    max_bytes: u64,
    stride: u64,
    stride_desc: &str,
) -> Result<Vec<u8>> {
    let reading = |e: std::io::Error| EngineError::msg(format!("reading {}: {e}", path.display()));
    let (file, meta) = open_regular_file(path)?;
    let stat_len = meta.len();
    if stat_len > max_bytes {
        return Err(EngineError::msg(format!(
            "{} is {stat_len} bytes, above the {max_bytes}-byte limit",
            path.display()
        )));
    }
    if stride > 0 && !stat_len.is_multiple_of(stride) {
        return Err(EngineError::msg(format!(
            "{} length {stat_len} is not a multiple of {stride} bytes ({stride_desc})",
            path.display()
        )));
    }
    let cap = usize::try_from(stat_len.min(max_bytes)).unwrap_or(0);
    let mut out = Vec::with_capacity(cap);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut out)
        .map_err(reading)?;
    if out.len() as u64 > max_bytes {
        return Err(EngineError::msg(format!(
            "{} grew above {max_bytes} bytes while being read",
            path.display()
        )));
    }
    if stride > 0 && !(out.len() as u64).is_multiple_of(stride) {
        return Err(EngineError::msg(format!(
            "{} length {} is not a multiple of {stride} bytes ({stride_desc})",
            path.display(),
            out.len()
        )));
    }
    Ok(out)
}

fn open_png_checked(
    path: &Path,
    expected_w: Option<u32>,
    expected_h: Option<u32>,
    remaining_pixels: u64,
) -> Result<(u32, u32, png::ColorType, Vec<u8>)> {
    let (file, meta) = open_regular_file(path)?;
    // Cap compressed PNG file bytes proportionally to the remaining pixel budget (+4 MiB header/chunk
    // slack) so crafted files padded with huge ancillary chunks cannot stall `read_info()`.
    let max_compressed = remaining_pixels.saturating_mul(8).saturating_add(4 << 20);
    if meta.len() > max_compressed {
        return Err(EngineError::msg(format!(
            "PNG {} is {} bytes, above the {max_compressed}-byte compressed limit",
            path.display(),
            meta.len()
        )));
    }
    let mut decoder = png::Decoder::new(BufReader::new(file.take(max_compressed)));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| EngineError::msg(format!("reading PNG {}: {e}", path.display())))?;
    let info = reader.info();
    let (w, h) = (info.width, info.height);
    if w == 0 || h == 0 || w > MAX_OBS_SIDE || h > MAX_OBS_SIDE {
        return Err(EngineError::msg(format!(
            "PNG {} is {w}×{h}, outside 1..={MAX_OBS_SIDE}",
            path.display()
        )));
    }
    if let Some(ew) = expected_w
        && ew != w
    {
        return Err(EngineError::msg(format!(
            "PNG {} width {w} != expected {ew}",
            path.display()
        )));
    }
    if let Some(eh) = expected_h
        && eh != h
    {
        return Err(EngineError::msg(format!(
            "PNG {} height {h} != expected {eh}",
            path.display()
        )));
    }
    let pixels = u64::from(w) * u64::from(h);
    if pixels > remaining_pixels {
        return Err(EngineError::msg(format!(
            "PNG {} ({w}×{h} = {pixels} px) exceeds remaining observation pixel budget ({remaining_pixels} px)",
            path.display()
        )));
    }
    // Check buffer size against pixel budget before allocating (guards crafted tiny PNG headers).
    let max_buf = pixels
        .checked_mul(4)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| EngineError::msg(format!("PNG {} buffer size overflow", path.display())))?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| EngineError::msg(format!("PNG {} buffer size overflow", path.display())))?;
    if buf_size > max_buf {
        return Err(EngineError::msg(format!(
            "PNG {} output buffer ({buf_size} bytes) exceeds 4 B/px limit ({max_buf})",
            path.display()
        )));
    }
    let mut buf = vec![0u8; buf_size];
    let frame = reader
        .next_frame(&mut buf)
        .map_err(|e| EngineError::msg(format!("decoding PNG {}: {e}", path.display())))?;
    buf.truncate(frame.buffer_size());
    Ok((w, h, frame.color_type, buf))
}

fn decode_png_rgb(
    path: &Path,
    expected_w: Option<u32>,
    expected_h: Option<u32>,
    remaining_pixels: u64,
) -> Result<(u32, u32, Vec<u8>)> {
    let (w, h, color_type, data) =
        open_png_checked(path, expected_w, expected_h, remaining_pixels)?;
    let npix = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| EngineError::msg("PNG dimensions overflow"))?;
    let rgb_len = npix
        .checked_mul(3)
        .ok_or_else(|| EngineError::msg("PNG RGB byte length overflow"))?;
    let rgb = match color_type {
        png::ColorType::Rgb => data,
        png::ColorType::Rgba => {
            let mut out = Vec::with_capacity(rgb_len);
            for px in data.as_chunks::<4>().0 {
                out.extend_from_slice(&px[..3]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(rgb_len);
            for &g in &data {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(rgb_len);
            for px in data.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0]]);
            }
            out
        }
        png::ColorType::Indexed => {
            return Err(EngineError::msg(format!(
                "PNG {} remained indexed after EXPAND",
                path.display()
            )));
        }
    };
    if rgb.len() != rgb_len {
        return Err(EngineError::msg(format!(
            "PNG {} decoded to {} RGB bytes, expected {rgb_len}",
            path.display(),
            rgb.len()
        )));
    }
    Ok((w, h, rgb))
}

/// Decode a PNG validity mask, honoring both alpha transparency and intensity so both opaque
/// black/white mattes and transparent-background RGBA cutouts decode cleanly.
fn decode_png_mask(path: &Path, expected_w: u32, expected_h: u32) -> Result<Vec<u8>> {
    let npix_u64 = u64::from(expected_w) * u64::from(expected_h);
    let (_, _, color_type, data) =
        open_png_checked(path, Some(expected_w), Some(expected_h), npix_u64)?;
    let npix = (expected_w as usize)
        .checked_mul(expected_h as usize)
        .ok_or_else(|| EngineError::msg("mask dimensions overflow"))?;
    let mask: Vec<u8> = match color_type {
        png::ColorType::Grayscale => data
            .into_iter()
            .map(|g| if g > 0 { 255 } else { 0 })
            .collect(),
        png::ColorType::GrayscaleAlpha => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|px| if px[1] > 0 && px[0] > 0 { 255 } else { 0 })
            .collect(),
        png::ColorType::Rgb => data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|px| {
                if px[0] > 0 || px[1] > 0 || px[2] > 0 {
                    255
                } else {
                    0
                }
            })
            .collect(),
        png::ColorType::Rgba => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| {
                if px[3] > 0 && (px[0] > 0 || px[1] > 0 || px[2] > 0) {
                    255
                } else {
                    0
                }
            })
            .collect(),
        png::ColorType::Indexed => {
            return Err(EngineError::msg(format!(
                "mask PNG {} remained indexed after EXPAND",
                path.display()
            )));
        }
    };
    if mask.len() != npix {
        return Err(EngineError::msg(format!(
            "mask PNG {} decoded to {} pixels, expected {npix}",
            path.display(),
            mask.len()
        )));
    }
    Ok(mask)
}

fn load_positions_from(
    positions: Option<&Vec<[f64; 3]>>,
    positions_f64_path: Option<&PathBuf>,
    base_dir: &Path,
) -> Result<Vec<[f64; 3]>> {
    match (positions, positions_f64_path) {
        (Some(p), None) => Ok(p.clone()),
        (None, Some(rel)) => {
            let path = base_dir.join(rel);
            let max_bytes = (MAX_MESH_VERTS as u64) * 3 * 8;
            let bytes = read_regular_bytes_strided(&path, max_bytes, 24, "3 × f64")?;
            let mut out = Vec::with_capacity(bytes.len() / 24);
            for (vi, c) in bytes.as_chunks::<24>().0.iter().enumerate() {
                let x = f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                let y = f64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
                let z =
                    f64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
                if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                    return Err(EngineError::msg(format!(
                        "{}: vertex {vi} contains non-finite coordinates",
                        path.display()
                    )));
                }
                out.push([x, y, z]);
            }
            Ok(out)
        }
        (Some(_), Some(_)) => Err(EngineError::msg(
            "give either `positions` or `positions_f64_path`, not both",
        )),
        (None, None) => Err(EngineError::msg(
            "spec requires `positions` or `positions_f64_path`",
        )),
    }
}

fn load_uvs(spec: &ProjectSpec, base_dir: &Path) -> Result<Vec<[f32; 2]>> {
    match (&spec.uvs, &spec.uvs_f32_path) {
        (Some(u), None) => Ok(u.clone()),
        (None, Some(rel)) => {
            let path = base_dir.join(rel);
            let max_bytes = (MAX_MESH_VERTS as u64) * 2 * 4;
            let bytes = read_regular_bytes_strided(&path, max_bytes, 8, "2 × f32")?;
            let mut out = Vec::with_capacity(bytes.len() / 8);
            for (vi, c) in bytes.as_chunks::<8>().0.iter().enumerate() {
                let u = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let v = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                if !(u.is_finite() && v.is_finite()) {
                    return Err(EngineError::msg(format!(
                        "{}: UV {vi} contains non-finite coordinates",
                        path.display()
                    )));
                }
                out.push([u, v]);
            }
            Ok(out)
        }
        (Some(_), Some(_)) => Err(EngineError::msg(
            "give either `uvs` or `uvs_f32_path`, not both",
        )),
        (None, None) => Err(EngineError::msg(
            "project spec requires `uvs` or `uvs_f32_path`",
        )),
    }
}

fn load_triangles_from(
    triangles: Option<&Vec<[u32; 3]>>,
    triangles_u32_path: Option<&PathBuf>,
    base_dir: &Path,
) -> Result<Vec<[u32; 3]>> {
    match (triangles, triangles_u32_path) {
        (Some(t), None) => Ok(t.clone()),
        (None, Some(rel)) => {
            let path = base_dir.join(rel);
            let max_bytes = (MAX_MESH_TRIS as u64) * 3 * 4;
            let bytes = read_regular_bytes_strided(&path, max_bytes, 12, "3 × u32")?;
            Ok(bytes
                .as_chunks::<12>()
                .0
                .iter()
                .map(|c| {
                    let a = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    let b = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                    let d = u32::from_le_bytes([c[8], c[9], c[10], c[11]]);
                    [a, b, d]
                })
                .collect())
        }
        (Some(_), Some(_)) => Err(EngineError::msg(
            "give either `triangles` or `triangles_u32_path`, not both",
        )),
        (None, None) => Err(EngineError::msg(
            "spec requires `triangles` or `triangles_u32_path`",
        )),
    }
}

fn load_observations_from(
    specs: &[ProjectObservationSpec],
    n_verts: usize,
    base_dir: &Path,
) -> Result<Vec<FrameObservation>> {
    for (idx, obs) in specs.iter().enumerate() {
        if let Some(dp) = &obs.deformed_positions {
            if dp.len() != n_verts {
                return Err(EngineError::msg(format!(
                    "observation {idx} deformed vertex count {} != {n_verts}",
                    dp.len()
                )));
            }
            for (vi, p) in dp.iter().enumerate() {
                if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                    return Err(EngineError::msg(format!(
                        "observation {idx} deformed vertex {vi} contains non-finite coordinates"
                    )));
                }
            }
        }
    }

    let mut remaining_pixels = MAX_TOTAL_OBS_PIXELS;
    let mut observations = Vec::with_capacity(specs.len());
    for (idx, obs) in specs.iter().enumerate() {
        let (width, height, rgb_u8) = match (&obs.png_path, &obs.rgb_path) {
            (Some(rel), None) => {
                decode_png_rgb(&base_dir.join(rel), obs.width, obs.height, remaining_pixels)?
            }
            (None, Some(rel)) => {
                let (Some(w), Some(h)) = (obs.width, obs.height) else {
                    return Err(EngineError::msg(format!(
                        "observation {idx} with `rgb_path` requires `width` and `height`"
                    )));
                };
                if w == 0 || h == 0 || w > MAX_OBS_SIDE || h > MAX_OBS_SIDE {
                    return Err(EngineError::msg(format!(
                        "observation {idx} size {w}×{h} outside 1..={MAX_OBS_SIDE}"
                    )));
                }
                let pixels = u64::from(w) * u64::from(h);
                if pixels > remaining_pixels {
                    return Err(EngineError::msg(format!(
                        "observation {idx} ({w}×{h} = {pixels} px) exceeds remaining observation pixel budget ({remaining_pixels} px)"
                    )));
                }
                let want = pixels * 3;
                let rgb = read_regular_bytes(&base_dir.join(rel), want, Some(want))?;
                (w, h, rgb)
            }
            (Some(_), Some(_)) => {
                return Err(EngineError::msg(format!(
                    "observation {idx}: give either `png_path` or `rgb_path`, not both"
                )));
            }
            (None, None) => {
                return Err(EngineError::msg(format!(
                    "observation {idx}: requires `png_path` or `rgb_path`"
                )));
            }
        };
        remaining_pixels = remaining_pixels.saturating_sub(u64::from(width) * u64::from(height));

        let valid_mask = match (&obs.mask_png_path, &obs.mask_path) {
            (Some(rel), None) => Some(decode_png_mask(&base_dir.join(rel), width, height)?),
            (None, Some(rel)) => {
                let want = u64::from(width) * u64::from(height);
                let raw = read_regular_bytes(&base_dir.join(rel), want, Some(want))?;
                Some(raw)
            }
            (Some(_), Some(_)) => {
                return Err(EngineError::msg(format!(
                    "observation {idx}: give either `mask_png_path` or `mask_path`, not both"
                )));
            }
            (None, None) => None,
        };

        observations.push(FrameObservation {
            width,
            height,
            rgb_u8,
            camera: obs.camera,
            object_pose: obs.object_pose,
            valid_mask,
            deformed_positions: obs.deformed_positions.clone(),
        });
    }
    Ok(observations)
}

fn write_f32_slice(path: &Path, values: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    write_file(path, &bytes)
}

fn write_f32_array<const N: usize>(path: &Path, values: &[[f32; N]]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * N * 4);
    for arr in values {
        for &v in arr {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    write_file(path, &bytes)
}

fn write_residual_png(
    path: &Path,
    residual: &[f32],
    observation_count: &[u16],
    width: u32,
    height: u32,
    residual_scale: f32,
) -> Result<()> {
    let scale = f64::from(residual_scale);
    let grey: Vec<u8> = residual
        .iter()
        .zip(observation_count)
        .map(|(&r, &cnt)| {
            if cnt == 0 || !r.is_finite() {
                0
            } else {
                ((f64::from(r) / scale).clamp(0.0, 1.0) * 255.0).round() as u8
            }
        })
        .collect();
    let png = png_grey_of(&grey, width, height)?;
    write_file(path, &png)
}

/// Run a [`ProjectSpec`] with paths resolved relative to `base_dir` and write requested outputs.
pub fn run_project_spec(spec: &ProjectSpec, base_dir: &Path) -> Result<ProjectReport> {
    // Validate cheap scalar bounds before touching any binary/image files on disk.
    if spec.width == 0
        || spec.height == 0
        || spec.width > MAX_ATLAS_SIDE
        || spec.height > MAX_ATLAS_SIDE
    {
        return Err(EngineError::msg(format!(
            "atlas size {}×{} must be within 1..={MAX_ATLAS_SIDE}",
            spec.width, spec.height
        )));
    }
    if spec.observations.is_empty() {
        return Err(EngineError::msg(
            "at least one reference frame observation is required",
        ));
    }
    if spec.observations.len() > MAX_OBSERVATIONS {
        return Err(EngineError::msg(format!(
            "{} observations exceed the {MAX_OBSERVATIONS}-frame limit",
            spec.observations.len()
        )));
    }
    if !(spec.residual_scale > 0.0 && spec.residual_scale.is_finite()) {
        return Err(EngineError::msg(
            "residual_scale must be finite and positive",
        ));
    }
    super::validate_config(&spec.config)?;
    if let Some(sa) = &spec.shadow_albedo {
        validate_shadow_albedo_config(&sa.config)?;
    }
    if let Some(disp) = &spec.displacement {
        validate_displacement_config(&disp.config, spec.observations.len())?;
    }
    for (idx, obs) in spec.observations.iter().enumerate() {
        super::validate_camera(idx, obs.camera)?;
        if let Some(pose) = obs.object_pose {
            super::validate_pose(idx, pose)?;
        }
    }

    let positions = load_positions_from(
        spec.positions.as_ref(),
        spec.positions_f64_path.as_ref(),
        base_dir,
    )?;
    let uvs = load_uvs(spec, base_dir)?;
    let triangles = load_triangles_from(
        spec.triangles.as_ref(),
        spec.triangles_u32_path.as_ref(),
        base_dir,
    )?;

    if positions.len() > MAX_MESH_VERTS || triangles.len() > MAX_MESH_TRIS {
        return Err(EngineError::msg(format!(
            "mesh ({} verts, {} tris) exceeds engine limits ({MAX_MESH_VERTS}, {MAX_MESH_TRIS})",
            positions.len(),
            triangles.len()
        )));
    }
    let mesh = ProjectionMeshRef {
        positions: &positions,
        normals: spec.normals.as_deref(),
        uvs: &uvs,
        triangles: &triangles,
    };
    super::validate_mesh(mesh)?;
    let observations = load_observations_from(&spec.observations, positions.len(), base_dir)?;

    let result = project_multiframe_uv(mesh, &observations, spec.width, spec.height, &spec.config)?;

    let out_path = base_dir.join(&spec.out);
    let out_png = png_of(&result.rgb_u8, result.width, result.height)?;
    write_file(&out_path, &out_png)?;

    let filled_out = match (&spec.filled_out, &result.filled_rgb_u8) {
        (Some(rel), Some(rgb)) => {
            let p = base_dir.join(rel);
            let png = png_of(rgb, result.width, result.height)?;
            write_file(&p, &png)?;
            Some(p)
        }
        _ => None,
    };

    let trust_out = if let Some(rel) = &spec.trust_out {
        let p = base_dir.join(rel);
        let png = png_grey_of(&result.trust_u8, result.width, result.height)?;
        write_file(&p, &png)?;
        Some(p)
    } else {
        None
    };

    let residual_out = if let Some(rel) = &spec.residual_out {
        let p = base_dir.join(rel);
        write_residual_png(
            &p,
            &result.residual,
            &result.observation_count,
            result.width,
            result.height,
            spec.residual_scale,
        )?;
        Some(p)
    } else {
        None
    };

    let precision_out = if let Some(rel) = &spec.precision_out {
        let p = base_dir.join(rel);
        write_f32_slice(&p, &result.precision)?;
        Some(p)
    } else {
        None
    };

    let anisotropy_out = if let Some(rel) = &spec.anisotropy_out {
        let p = base_dir.join(rel);
        write_f32_array(&p, &result.anisotropy)?;
        Some(p)
    } else {
        None
    };

    let specular = if let Some(spec_rgb) = &result.specular_rgb_u8 {
        let written = if let Some(rel) = &spec.specular_out {
            let p = base_dir.join(rel);
            let png = png_of(spec_rgb, result.width, result.height)?;
            write_file(&p, &png)?;
            Some(p)
        } else {
            None
        };
        Some(SpecularReport {
            out: written,
            gain: result.specular_gain,
            exponent: result.specular_exponent,
            direction_world: result.specular_dir_world,
        })
    } else {
        None
    };

    let sh_probe = if spec.estimate_lighting {
        Some(result.estimate_sh_lighting(mesh))
    } else {
        None
    };

    let shadow_albedo = if let Some(sa_spec) = &spec.shadow_albedo {
        let sa = separate_shadow_albedo(mesh, &result, sh_probe.as_ref(), &sa_spec.config)?;
        let albedo_out = if let Some(rel) = &sa_spec.albedo_out {
            let p = base_dir.join(rel);
            let png = png_of(&sa.albedo_rgb_u8, sa.width, sa.height)?;
            write_file(&p, &png)?;
            Some(p)
        } else {
            None
        };
        let visibility_out = if let Some(rel) = &sa_spec.visibility_out {
            let p = base_dir.join(rel);
            let png = png_grey_of(&sa.visibility_u8, sa.width, sa.height)?;
            write_file(&p, &png)?;
            Some(p)
        } else {
            None
        };
        let irradiance_out = if let Some(rel) = &sa_spec.irradiance_out {
            let p = base_dir.join(rel);
            write_f32_array(&p, &sa.irradiance_linear)?;
            Some(p)
        } else {
            None
        };
        Some(ShadowAlbedoReport {
            albedo_out,
            visibility_out,
            irradiance_out,
            estimated_ambient_rgb: sa.estimated_ambient_rgb,
            estimated_key_rgb: sa.estimated_key_rgb,
            key_to_light_dir: sa.key_to_light_dir,
            mean_visibility: sa.mean_visibility,
            shadowed_ratio: sa.shadowed_ratio,
            observed_texels: sa.observed_texels,
            absolute: sa.absolute,
        })
    } else {
        None
    };

    let displacement = if let Some(d_spec) = &spec.displacement {
        let disp = estimate_tangential_displacement(mesh, &observations, &result, &d_spec.config)?;
        let ghosting_out = if let Some(rel) = &d_spec.ghosting_out {
            let p = base_dir.join(rel);
            let png = png_grey_of(&disp.ghosting_u8, disp.width, disp.height)?;
            write_file(&p, &png)?;
            Some(p)
        } else {
            None
        };
        let displacement_uv_out = if let Some(rel) = &d_spec.displacement_uv_out {
            let p = base_dir.join(rel);
            write_f32_array(&p, &disp.displacement_uv)?;
            Some(p)
        } else {
            None
        };
        let displacement_world_out = if let Some(rel) = &d_spec.displacement_world_out {
            let p = base_dir.join(rel);
            write_f32_array(&p, &disp.displacement_world)?;
            Some(p)
        } else {
            None
        };
        let slip_out = if let Some(rel) = &d_spec.slip_out {
            let p = base_dir.join(rel);
            write_f32_slice(&p, &disp.slip_rms)?;
            Some(p)
        } else {
            None
        };
        let normal_offset_out = if let Some(rel) = &d_spec.normal_offset_out {
            let p = base_dir.join(rel);
            write_f32_slice(&p, &disp.normal_offset)?;
            Some(p)
        } else {
            None
        };
        let condition_out = if let Some(rel) = &d_spec.condition_out {
            let p = base_dir.join(rel);
            write_f32_slice(&p, &disp.condition)?;
            Some(p)
        } else {
            None
        };
        Some(DisplacementReport {
            ghosting_out,
            displacement_uv_out,
            displacement_world_out,
            slip_out,
            normal_offset_out,
            condition_out,
            evaluated_texels: disp.evaluated_texels,
            well_conditioned_texels: disp.well_conditioned_texels,
            ghosted_texels: disp.ghosted_texels,
            mean_slip_world: disp.mean_slip_world,
            p95_slip_world: disp.p95_slip_world,
            max_slip_world: disp.max_slip_world,
            mean_abs_normal_offset: disp.mean_abs_normal_offset,
        })
    } else {
        None
    };

    let (mean_precision, mean_residual, max_residual) = result.summary_stats();

    Ok(ProjectReport {
        out: out_path,
        filled_out,
        trust_out,
        residual_out,
        precision_out,
        anisotropy_out,
        width: result.width,
        height: result.height,
        bytes: out_png.len(),
        total_mesh_texels: result.total_mesh_texels,
        observed_texels: result.observed_texels,
        unobserved_texels: result.unobserved_texels,
        observed_ratio: result.observed_ratio,
        mean_precision,
        mean_residual,
        max_residual,
        sheaf: result.sheaf,
        specular,
        sh_probe,
        shadow_albedo,
        displacement,
    })
}

/// Run a UV-free [`VdtmSpec`] with paths resolved relative to `base_dir` and write outputs.
pub fn run_vdtm_spec(spec: &VdtmSpec, base_dir: &Path) -> Result<VdtmReport> {
    if spec.width == 0
        || spec.height == 0
        || spec.width > MAX_ATLAS_SIDE
        || spec.height > MAX_ATLAS_SIDE
    {
        return Err(EngineError::msg(format!(
            "render size {}×{} must be within 1..={MAX_ATLAS_SIDE}",
            spec.width, spec.height
        )));
    }
    if spec.observations.is_empty() {
        return Err(EngineError::msg(
            "at least one reference frame observation is required",
        ));
    }
    if spec.observations.len() > MAX_OBSERVATIONS {
        return Err(EngineError::msg(format!(
            "{} observations exceed the {MAX_OBSERVATIONS}-frame limit",
            spec.observations.len()
        )));
    }
    if !(spec.residual_scale > 0.0 && spec.residual_scale.is_finite()) {
        return Err(EngineError::msg(
            "residual_scale must be finite and positive",
        ));
    }
    super::validate_camera_labeled("novel_camera", spec.novel_camera)?;
    validate_vdtm_config_scalars(&spec.config)?;
    for (idx, obs) in spec.observations.iter().enumerate() {
        super::validate_camera(idx, obs.camera)?;
        if let Some(pose) = obs.object_pose {
            super::validate_pose(idx, pose)?;
        }
    }

    let positions = load_positions_from(
        spec.positions.as_ref(),
        spec.positions_f64_path.as_ref(),
        base_dir,
    )?;
    let triangles = load_triangles_from(
        spec.triangles.as_ref(),
        spec.triangles_u32_path.as_ref(),
        base_dir,
    )?;
    if positions.len() > MAX_MESH_VERTS || triangles.len() > MAX_MESH_TRIS {
        return Err(EngineError::msg(format!(
            "mesh ({} verts, {} tris) exceeds engine limits ({MAX_MESH_VERTS}, {MAX_MESH_TRIS})",
            positions.len(),
            triangles.len()
        )));
    }
    super::validate_geometry(&positions, spec.normals.as_deref(), &triangles)?;
    validate_vdtm_config(&spec.config, positions.len())?;
    let observations = load_observations_from(&spec.observations, positions.len(), base_dir)?;

    let mesh = VdtmMeshRef {
        positions: &positions,
        normals: spec.normals.as_deref(),
        triangles: &triangles,
    };
    let result = render_vdtm_view(
        mesh,
        &observations,
        spec.novel_camera,
        spec.width,
        spec.height,
        &spec.config,
    )?;

    let out_path = base_dir.join(&spec.out);
    let out_png = png_of(&result.rgb_u8, result.width, result.height)?;
    write_file(&out_path, &out_png)?;

    let alpha_out = if let Some(rel) = &spec.alpha_out {
        let p = base_dir.join(rel);
        let png = png_grey_of(&result.alpha_u8, result.width, result.height)?;
        write_file(&p, &png)?;
        Some(p)
    } else {
        None
    };

    let trust_out = if let Some(rel) = &spec.trust_out {
        let p = base_dir.join(rel);
        let png = png_grey_of(&result.trust_u8, result.width, result.height)?;
        write_file(&p, &png)?;
        Some(p)
    } else {
        None
    };

    let residual_out = if let Some(rel) = &spec.residual_out {
        let p = base_dir.join(rel);
        write_residual_png(
            &p,
            &result.residual,
            &result.observation_count,
            result.width,
            result.height,
            spec.residual_scale,
        )?;
        Some(p)
    } else {
        None
    };

    let depth_out = if let Some(rel) = &spec.depth_out {
        let p = base_dir.join(rel);
        write_f32_slice(&p, &result.depth_f32)?;
        Some(p)
    } else {
        None
    };

    let precision_out = if let Some(rel) = &spec.precision_out {
        let p = base_dir.join(rel);
        write_f32_slice(&p, &result.precision)?;
        Some(p)
    } else {
        None
    };

    let (mean_precision, mean_residual, max_residual) = result.summary_stats();
    Ok(VdtmReport {
        out: out_path,
        alpha_out,
        trust_out,
        residual_out,
        depth_out,
        precision_out,
        width: result.width,
        height: result.height,
        bytes: out_png.len(),
        mesh_pixels: result.mesh_pixels,
        observed_pixels: result.observed_pixels,
        observed_ratio: result.observed_ratio,
        mean_precision,
        mean_residual,
        max_residual,
        sheaf: result.sheaf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_rgba_png(path: &Path, w: u32, h: u32, rgba: &[u8]) {
        let mut out = Vec::new();
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(rgba).unwrap();
        writer.finish().unwrap();
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn decode_png_mask_respects_rgba_alpha_and_rejects_header_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("mask.png");
        // (white transparent, white opaque, black opaque, red semi-transparent)
        let rgba = [
            255, 255, 255, 0, // invalid (transparent!)
            255, 255, 255, 255, // valid
            0, 0, 0, 255, // invalid (black)
            200, 0, 0, 128, // valid
        ];
        write_rgba_png(&p, 2, 2, &rgba);
        let mask = decode_png_mask(&p, 2, 2).unwrap();
        assert_eq!(mask, vec![0, 255, 0, 255]);
        assert!(decode_png_mask(&p, 4, 2).is_err());
    }

    #[test]
    fn run_project_spec_reads_binary_mesh_and_rejects_bad_indices_and_unknown_fields() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();

        // Unknown field is rejected by deny_unknown_fields.
        let bad_json = r#"{"positions":[[0,0,0]],"uvs":[[0,0]],"triangles":[[0,0,0]],"observations":[],"width":8,"height":8,"out":"a.png","typo":1}"#;
        assert!(serde_json::from_str::<ProjectSpec>(bad_json).is_err());

        // Write valid binary quad mesh + raw observation.
        let positions: [[f64; 3]; 4] = [
            [-0.4, -0.35, 0.0],
            [0.4, -0.35, 0.0],
            [0.4, 0.35, 0.0],
            [-0.4, 0.35, 0.0],
        ];
        let uvs: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let tris: [[u32; 3]; 2] = [[0, 1, 2], [0, 2, 3]];
        std::fs::write(
            base.join("pos.bin"),
            positions
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        std::fs::write(
            base.join("uv.bin"),
            uvs.iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        std::fs::write(
            base.join("tri.bin"),
            tris.iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        std::fs::write(base.join("obs.rgb"), vec![180u8; 32 * 24 * 3]).unwrap();

        let spec: ProjectSpec = serde_json::from_str(
            r#"{
                "positions_f64_path": "pos.bin",
                "uvs_f32_path": "uv.bin",
                "triangles_u32_path": "tri.bin",
                "observations": [{"rgb_path": "obs.rgb", "width": 32, "height": 24}],
                "width": 16,
                "height": 16,
                "out": "out.png",
                "trust_out": "trust.png",
                "residual_out": "res.png",
                "residual_scale": 1e-40
            }"#,
        )
        .unwrap();
        let report = run_project_spec(&spec, base).unwrap();
        assert!(report.observed_ratio > 0.99);
        assert!(base.join("out.png").is_file());
        assert!(base.join("trust.png").is_file());
        assert!(base.join("res.png").is_file());

        // Corrupt triangle index out of range -> rejected.
        let bad_tris: [[u32; 3]; 1] = [[0, 1, 99]];
        std::fs::write(
            base.join("bad_tri.bin"),
            bad_tris
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut bad_spec = spec.clone();
        bad_spec.triangles_u32_path = Some(PathBuf::from("bad_tri.bin"));
        assert!(run_project_spec(&bad_spec, base).is_err());

        // Non-finite binary vertex -> rejected.
        let mut nan_pos = positions;
        nan_pos[0][0] = f64::NAN;
        std::fs::write(
            base.join("nan_pos.bin"),
            nan_pos
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut nan_spec = spec;
        nan_spec.positions_f64_path = Some(PathBuf::from("nan_pos.bin"));
        assert!(run_project_spec(&nan_spec, base).is_err());
    }

    #[test]
    fn run_vdtm_and_intrinsic_spec_outputs_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        std::fs::write(base.join("obs0.rgb"), vec![180u8; 32 * 24 * 3]).unwrap();
        std::fs::write(base.join("obs1.rgb"), vec![180u8; 32 * 24 * 3]).unwrap();

        let vdtm_spec: VdtmSpec = serde_json::from_str(
            r#"{
                "positions": [[-0.4, -0.35, 0.2], [0.4, -0.35, 0.2], [0.4, 0.35, 0.2], [-0.4, 0.35, 0.2]],
                "triangles": [[0, 1, 2], [0, 2, 3]],
                "observations": [
                    {"rgb_path": "obs0.rgb", "width": 32, "height": 24, "camera": {"x": -0.05}},
                    {"rgb_path": "obs1.rgb", "width": 32, "height": 24, "camera": {"x": 0.05}}
                ],
                "novel_camera": {"x": 0.0},
                "width": 24,
                "height": 18,
                "out": "vdtm.png",
                "alpha_out": "alpha.png",
                "trust_out": "trust.png",
                "residual_out": "res.png",
                "depth_out": "depth.f32",
                "precision_out": "prec.f32"
            }"#,
        )
        .unwrap();
        let vrep = run_vdtm_spec(&vdtm_spec, base).unwrap();
        assert!(vrep.mesh_pixels > 50);
        assert_eq!(vrep.observed_pixels, vrep.mesh_pixels);
        assert_eq!(
            std::fs::metadata(base.join("depth.f32")).unwrap().len(),
            24 * 18 * 4
        );
        assert_eq!(
            std::fs::metadata(base.join("prec.f32")).unwrap().len(),
            24 * 18 * 4
        );

        let proj_spec: ProjectSpec = serde_json::from_str(
            r#"{
                "positions": [[-0.4, -0.35, 0.2], [0.4, -0.35, 0.2], [0.4, 0.35, 0.2], [-0.4, 0.35, 0.2]],
                "normals": [[0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, -1]],
                "uvs": [[0, 0], [1, 0], [1, 1], [0, 1]],
                "triangles": [[0, 1, 2], [0, 2, 3]],
                "observations": [
                    {"rgb_path": "obs0.rgb", "width": 32, "height": 24, "camera": {"x": -0.05}},
                    {"rgb_path": "obs1.rgb", "width": 32, "height": 24, "camera": {"x": 0.05}}
                ],
                "width": 16,
                "height": 16,
                "out": "proj.png",
                "shadow_albedo": {
                    "config": {"key_to_light_dir": [0, 0, -1], "shadow_rays": 16},
                    "albedo_out": "sa_albedo.png",
                    "visibility_out": "sa_vis.png",
                    "irradiance_out": "sa_irr.f32"
                },
                "displacement": {
                    "ghosting_out": "ghost.png",
                    "displacement_uv_out": "duv.f32",
                    "slip_out": "slip.f32",
                    "normal_offset_out": "dn.f32",
                    "condition_out": "cond.f32"
                }
            }"#,
        )
        .unwrap();
        let prep = run_project_spec(&proj_spec, base).unwrap();
        let sa = prep.shadow_albedo.expect("shadow_albedo report");
        assert!(sa.mean_visibility > 0.99);
        assert_eq!(
            std::fs::metadata(base.join("sa_irr.f32")).unwrap().len(),
            16 * 16 * 12
        );
        let disp = prep.displacement.expect("displacement report");
        assert!(disp.evaluated_texels > 64);
        assert!(disp.mean_slip_world < 1e-4);
        assert_eq!(
            std::fs::metadata(base.join("duv.f32")).unwrap().len(),
            16 * 16 * 8
        );
    }
}
