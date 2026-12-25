//! Sandboxed MCP adapters for multi-frame camera projection (`proxy.project`) and UV-free
//! novel-view VDTM rendering (`proxy.vdtm`).
//!
//! Every input and output path inside a `ProjectSpec` or `VdtmSpec` is strictly validated top-down against the canonical
//! project folder (rejecting absolute paths, `.`/`..`, trailing separators, Windows prefixes,
//! escaping/dangling symlinks, and protected project/runtime files) before touching disk.

use super::tools::ProxySpecInput;
use crate::{engine_error, McpCode, McpError};
use gauge_engine::world::projection::{
    run_project_spec, run_vdtm_spec, DisplacementSpec, ProjectObservationSpec, ProjectReport,
    ProjectSpec, ShadowAlbedoSpec, VdtmReport, VdtmSpec,
};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// Maximum JSON spec file size accepted via `specPath` (64 MiB).
const MAX_SPEC_FILE_BYTES: u64 = 64 * 1024 * 1024;

const PNG_EXTS: &[&str] = &["png"];
const BIN_EXTS: &[&str] = &["f32", "bin", "raw"];

/// Validate that `rel` is a strict downward relative path (only `Component::Normal` segments, no
/// `.`, `..`, root, prefix, or trailing separator) and verify every existing prefix segment
/// top-down via `symlink_metadata` + `canonicalize` so neither symlinks nor dangling symlinks can
/// escape `project_dir`.
pub(super) fn validate_contained_path(
    project_dir: &Path,
    base_dir: &Path,
    field: &str,
    rel: &Path,
) -> Result<PathBuf, McpError> {
    let raw = rel.to_str().ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` must be valid UTF-8 inside the project folder"),
        )
    })?;
    if raw.is_empty()
        || raw.contains('\0')
        || raw.starts_with('/')
        || raw.starts_with('\\')
        || raw.ends_with('/')
        || raw.ends_with('\\')
        || rel.is_absolute()
    {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` must be a relative path inside the project folder: `{raw}`"),
        ));
    }

    let mut segments = Vec::new();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => segments.push(seg),
            _ => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("`{field}` must be a clean relative path inside the project folder: `{raw}`"),
                ));
            }
        }
    }
    if segments.is_empty() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` cannot be empty"),
        ));
    }

    let root_canon = gauge_paths::canonicalize(project_dir).map_err(|e| {
        McpError::new(
            McpCode::HandlerFailed,
            format!("canonicalizing project folder: {e}"),
        )
    })?;
    let base_canon = gauge_paths::canonicalize(base_dir).map_err(|e| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` base directory could not be resolved: {e}"),
        )
    })?;
    if !base_canon.starts_with(&root_canon) {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` base directory escapes the project folder"),
        ));
    }

    let mut cur = base_canon;
    let mut still_existing = true;
    for seg in segments {
        cur.push(seg);
        if still_existing {
            if cur.symlink_metadata().is_ok() {
                let canon = gauge_paths::canonicalize(&cur).map_err(|e| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        format!("`{field}` could not be resolved safely: {e}"),
                    )
                })?;
                if !canon.starts_with(&root_canon) {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        format!("`{field}` resolves outside the project folder: `{raw}`"),
                    ));
                }
                cur = canon;
            } else {
                still_existing = false;
            }
        }
    }
    Ok(cur)
}

/// Validate a project-contained output file path, additionally blocking hidden/runtime paths
/// (`.gauge`, `.gauge-runtime*`, `.git`), `.gauge` / `.gpreset` documents, and enforcing an
/// expected file extension.
pub(super) fn validate_safe_output_path(
    project_dir: &Path,
    base_dir: &Path,
    field: &str,
    rel: &Path,
    allowed_exts: &[&str],
) -> Result<PathBuf, McpError> {
    let resolved = validate_contained_path(project_dir, base_dir, field, rel)?;
    let root_canon = gauge_paths::canonicalize(project_dir).map_err(|e| {
        McpError::new(
            McpCode::HandlerFailed,
            format!("canonicalizing project folder: {e}"),
        )
    })?;
    let under_root = resolved.strip_prefix(&root_canon).map_err(|_| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` escapes the project folder"),
        )
    })?;
    for comp in under_root.components() {
        if let Component::Normal(seg) = comp {
            let s = seg.to_string_lossy();
            if s.starts_with('.') {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!(
                        "`{field}` cannot write to hidden/runtime path `{}`",
                        rel.display()
                    ),
                ));
            }
        }
    }
    super::not_over_media(
        project_dir,
        &under_root.to_string_lossy().replace('\\', "/"),
    )
    .map_err(|why| McpError::new(McpCode::InvalidArguments, format!("`{field}` {why}")))?;
    let ext = resolved
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if ext == "gauge" || ext == "gpreset" || !allowed_exts.iter().any(|&ok| ok == ext) {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!(
                "`{field}` must use one of [{}] extension(s), got `{}`",
                allowed_exts.join(", "),
                rel.display()
            ),
        ));
    }
    Ok(resolved)
}

fn validate_opt_in_path(
    project_dir: &Path,
    base_dir: &Path,
    field: &str,
    rel: &Option<PathBuf>,
) -> Result<(), McpError> {
    if let Some(p) = rel.as_deref() {
        validate_contained_path(project_dir, base_dir, field, p)?;
    }
    Ok(())
}

fn validate_opt_out_path(
    project_dir: &Path,
    base_dir: &Path,
    field: &str,
    rel: &Option<PathBuf>,
    allowed_exts: &[&str],
) -> Result<(), McpError> {
    if let Some(p) = rel.as_deref() {
        validate_safe_output_path(project_dir, base_dir, field, p, allowed_exts)?;
    }
    Ok(())
}

fn validate_observation_paths(
    project_dir: &Path,
    base_dir: &Path,
    prefix: &str,
    idx: usize,
    obs: &ProjectObservationSpec,
) -> Result<(), McpError> {
    // Exhaustive destructure so any future path field added to `ProjectObservationSpec` causes a
    // compile error until validated here.
    let ProjectObservationSpec {
        png_path,
        rgb_path,
        width: _,
        height: _,
        camera: _,
        object_pose: _,
        mask_png_path,
        mask_path,
        deformed_positions: _,
    } = obs;
    validate_opt_in_path(
        project_dir,
        base_dir,
        &format!("{prefix}.observations[{idx}].png_path"),
        png_path,
    )?;
    validate_opt_in_path(
        project_dir,
        base_dir,
        &format!("{prefix}.observations[{idx}].rgb_path"),
        rgb_path,
    )?;
    validate_opt_in_path(
        project_dir,
        base_dir,
        &format!("{prefix}.observations[{idx}].mask_png_path"),
        mask_png_path,
    )?;
    validate_opt_in_path(
        project_dir,
        base_dir,
        &format!("{prefix}.observations[{idx}].mask_path"),
        mask_path,
    )?;
    Ok(())
}

fn validate_project_spec_paths(
    project_dir: &Path,
    base_dir: &Path,
    spec: &ProjectSpec,
) -> Result<(), McpError> {
    let ProjectSpec {
        positions: _,
        positions_f64_path,
        normals: _,
        uvs: _,
        uvs_f32_path,
        triangles: _,
        triangles_u32_path,
        observations,
        width: _,
        height: _,
        config: _,
        out,
        filled_out,
        trust_out,
        residual_out,
        residual_scale: _,
        specular_out,
        precision_out,
        anisotropy_out,
        estimate_lighting: _,
        shadow_albedo,
        displacement,
    } = spec;

    validate_opt_in_path(
        project_dir,
        base_dir,
        "proxy.project.positions_f64_path",
        positions_f64_path,
    )?;
    validate_opt_in_path(
        project_dir,
        base_dir,
        "proxy.project.uvs_f32_path",
        uvs_f32_path,
    )?;
    validate_opt_in_path(
        project_dir,
        base_dir,
        "proxy.project.triangles_u32_path",
        triangles_u32_path,
    )?;
    for (idx, obs) in observations.iter().enumerate() {
        validate_observation_paths(project_dir, base_dir, "proxy.project", idx, obs)?;
    }
    validate_safe_output_path(project_dir, base_dir, "proxy.project.out", out, PNG_EXTS)?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.project.filled_out",
        filled_out,
        PNG_EXTS,
    )?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.project.trust_out",
        trust_out,
        PNG_EXTS,
    )?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.project.residual_out",
        residual_out,
        PNG_EXTS,
    )?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.project.specular_out",
        specular_out,
        PNG_EXTS,
    )?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.project.precision_out",
        precision_out,
        BIN_EXTS,
    )?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.project.anisotropy_out",
        anisotropy_out,
        BIN_EXTS,
    )?;
    if let Some(sa) = shadow_albedo {
        let ShadowAlbedoSpec {
            config: _,
            albedo_out,
            visibility_out,
            irradiance_out,
        } = sa;
        validate_opt_out_path(
            project_dir,
            base_dir,
            "proxy.project.shadow_albedo.albedo_out",
            albedo_out,
            PNG_EXTS,
        )?;
        validate_opt_out_path(
            project_dir,
            base_dir,
            "proxy.project.shadow_albedo.visibility_out",
            visibility_out,
            PNG_EXTS,
        )?;
        validate_opt_out_path(
            project_dir,
            base_dir,
            "proxy.project.shadow_albedo.irradiance_out",
            irradiance_out,
            BIN_EXTS,
        )?;
    }
    if let Some(disp) = displacement {
        let DisplacementSpec {
            config: _,
            ghosting_out,
            displacement_uv_out,
            displacement_world_out,
            slip_out,
            normal_offset_out,
            condition_out,
        } = disp;
        validate_opt_out_path(
            project_dir,
            base_dir,
            "proxy.project.displacement.ghosting_out",
            ghosting_out,
            PNG_EXTS,
        )?;
        validate_opt_out_path(
            project_dir,
            base_dir,
            "proxy.project.displacement.displacement_uv_out",
            displacement_uv_out,
            BIN_EXTS,
        )?;
        validate_opt_out_path(
            project_dir,
            base_dir,
            "proxy.project.displacement.displacement_world_out",
            displacement_world_out,
            BIN_EXTS,
        )?;
        validate_opt_out_path(
            project_dir,
            base_dir,
            "proxy.project.displacement.slip_out",
            slip_out,
            BIN_EXTS,
        )?;
        validate_opt_out_path(
            project_dir,
            base_dir,
            "proxy.project.displacement.normal_offset_out",
            normal_offset_out,
            BIN_EXTS,
        )?;
        validate_opt_out_path(
            project_dir,
            base_dir,
            "proxy.project.displacement.condition_out",
            condition_out,
            BIN_EXTS,
        )?;
    }
    Ok(())
}

fn validate_vdtm_spec_paths(
    project_dir: &Path,
    base_dir: &Path,
    spec: &VdtmSpec,
) -> Result<(), McpError> {
    let VdtmSpec {
        positions: _,
        positions_f64_path,
        normals: _,
        triangles: _,
        triangles_u32_path,
        observations,
        novel_camera: _,
        width: _,
        height: _,
        config: _,
        out,
        alpha_out,
        trust_out,
        residual_out,
        residual_scale: _,
        depth_out,
        precision_out,
    } = spec;

    validate_opt_in_path(
        project_dir,
        base_dir,
        "proxy.vdtm.positions_f64_path",
        positions_f64_path,
    )?;
    validate_opt_in_path(
        project_dir,
        base_dir,
        "proxy.vdtm.triangles_u32_path",
        triangles_u32_path,
    )?;
    for (idx, obs) in observations.iter().enumerate() {
        validate_observation_paths(project_dir, base_dir, "proxy.vdtm", idx, obs)?;
    }
    validate_safe_output_path(project_dir, base_dir, "proxy.vdtm.out", out, PNG_EXTS)?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.vdtm.alpha_out",
        alpha_out,
        PNG_EXTS,
    )?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.vdtm.trust_out",
        trust_out,
        PNG_EXTS,
    )?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.vdtm.residual_out",
        residual_out,
        PNG_EXTS,
    )?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.vdtm.depth_out",
        depth_out,
        BIN_EXTS,
    )?;
    validate_opt_out_path(
        project_dir,
        base_dir,
        "proxy.vdtm.precision_out",
        precision_out,
        BIN_EXTS,
    )?;
    Ok(())
}

fn load_spec_json<T: DeserializeOwned>(
    project_dir: &Path,
    field: &str,
    expected_op: &str,
    req: &ProxySpecInput,
) -> Result<(T, PathBuf), McpError> {
    let (mut val, base_dir) = match (&req.spec, &req.spec_path) {
        (Some(spec), None) => (spec.clone(), project_dir.to_path_buf()),
        (None, Some(rel)) => {
            let spec_file = validate_contained_path(
                project_dir,
                project_dir,
                &format!("{field}.specPath"),
                Path::new(rel),
            )?;
            let pre = std::fs::metadata(&spec_file).map_err(|e| {
                McpError::new(
                    McpCode::InvalidArguments,
                    format!("`{field}.specPath` `{rel}` could not be read: {e}"),
                )
            })?;
            if !pre.is_file() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("`{field}.specPath` `{rel}` is not a regular file"),
                ));
            }
            let file = std::fs::File::open(&spec_file).map_err(|e| {
                McpError::new(
                    McpCode::InvalidArguments,
                    format!("opening `{field}.specPath` `{rel}`: {e}"),
                )
            })?;
            let post = file.metadata().map_err(|e| {
                McpError::new(
                    McpCode::InvalidArguments,
                    format!("stat `{field}.specPath` `{rel}`: {e}"),
                )
            })?;
            if !post.is_file() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("`{field}.specPath` `{rel}` is not a regular file"),
                ));
            }
            let mut raw = String::new();
            file.take(MAX_SPEC_FILE_BYTES + 1)
                .read_to_string(&mut raw)
                .map_err(|e| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        format!("reading `{field}.specPath` `{rel}`: {e}"),
                    )
                })?;
            if raw.len() as u64 > MAX_SPEC_FILE_BYTES {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!(
                        "`{field}.specPath` `{rel}` exceeds the {} MiB limit",
                        MAX_SPEC_FILE_BYTES / (1024 * 1024)
                    ),
                ));
            }
            let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
                McpError::new(
                    McpCode::InvalidArguments,
                    format!("invalid JSON in `{field}.specPath` `{rel}`: {e}"),
                )
            })?;
            let base = spec_file
                .parent()
                .map_or_else(|| project_dir.to_path_buf(), Path::to_path_buf);
            (parsed, base)
        }
        (Some(_), Some(_)) => {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`{field}` takes either `spec` or `specPath`, not both"),
            ));
        }
        (None, None) => {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`{field}` requires either inline `spec` or project-relative `specPath`"),
            ));
        }
    };

    // Accept `gauge scene`-compatible JSON specs carrying `"op": "project"` / `"op": "vdtm"`.
    if let Some(obj) = val.as_object_mut()
        && let Some(op_val) = obj.remove("op")
        && op_val.as_str() != Some(expected_op)
    {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` spec has mismatched `op`: expected `{expected_op}`, got {op_val}"),
        ));
    }

    let parsed: T = serde_json::from_value(val).map_err(|e| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("invalid `{field}` spec: {e}"),
        )
    })?;
    Ok((parsed, base_dir))
}

fn rel_display(project_dir: &Path, path: &Path) -> String {
    let root = gauge_paths::canonicalize(project_dir).unwrap_or_else(|_| project_dir.to_path_buf());
    let rel = path
        .strip_prefix(&root)
        .or_else(|_| path.strip_prefix(project_dir))
        .unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

fn opt_rel_display(project_dir: &Path, path: &Option<PathBuf>) -> Option<String> {
    path.as_deref().map(|p| rel_display(project_dir, p))
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Run a sandboxed multi-frame UV camera projection (`op: "project"`) inside `project_dir`.
pub(super) fn run_mcp_project(project_dir: &Path, req: &ProxySpecInput) -> Result<Value, McpError> {
    let (spec, base_dir): (ProjectSpec, PathBuf) =
        load_spec_json(project_dir, "proxy.project", "project", req)?;
    validate_project_spec_paths(project_dir, &base_dir, &spec)?;
    let report: ProjectReport = run_project_spec(&spec, &base_dir).map_err(engine_error)?;

    let mut out = json!({
        "out": rel_display(project_dir, &report.out),
        "width": report.width,
        "height": report.height,
        "bytes": report.bytes,
        "totalMeshTexels": report.total_mesh_texels,
        "observedTexels": report.observed_texels,
        "unobservedTexels": report.unobserved_texels,
        "observedRatio": round4(report.observed_ratio),
        "meanPrecision": round4(report.mean_precision),
        "meanResidual": round4(report.mean_residual),
        "maxResidual": round4(report.max_residual),
        "sheaf": report.sheaf,
    });
    if let Some(p) = opt_rel_display(project_dir, &report.filled_out) {
        out["filledOut"] = json!(p);
    }
    if let Some(p) = opt_rel_display(project_dir, &report.trust_out) {
        out["trustOut"] = json!(p);
    }
    if let Some(p) = opt_rel_display(project_dir, &report.residual_out) {
        out["residualOut"] = json!(p);
    }
    if let Some(p) = opt_rel_display(project_dir, &report.precision_out) {
        out["precisionOut"] = json!(p);
    }
    if let Some(p) = opt_rel_display(project_dir, &report.anisotropy_out) {
        out["anisotropyOut"] = json!(p);
    }
    if let Some(mut spec_rep) = report.specular {
        if let Some(p) = spec_rep.out.take() {
            spec_rep.out = Some(PathBuf::from(rel_display(project_dir, &p)));
        }
        out["specular"] = json!(spec_rep);
    }
    if let Some(sh) = report.sh_probe {
        out["shProbe"] = json!(sh);
    }
    if let Some(mut sa) = report.shadow_albedo {
        sa.albedo_out = sa
            .albedo_out
            .map(|p| PathBuf::from(rel_display(project_dir, &p)));
        sa.visibility_out = sa
            .visibility_out
            .map(|p| PathBuf::from(rel_display(project_dir, &p)));
        sa.irradiance_out = sa
            .irradiance_out
            .map(|p| PathBuf::from(rel_display(project_dir, &p)));
        out["shadowAlbedo"] = json!(sa);
    }
    if let Some(mut disp) = report.displacement {
        disp.ghosting_out = disp
            .ghosting_out
            .map(|p| PathBuf::from(rel_display(project_dir, &p)));
        disp.displacement_uv_out = disp
            .displacement_uv_out
            .map(|p| PathBuf::from(rel_display(project_dir, &p)));
        disp.displacement_world_out = disp
            .displacement_world_out
            .map(|p| PathBuf::from(rel_display(project_dir, &p)));
        disp.slip_out = disp
            .slip_out
            .map(|p| PathBuf::from(rel_display(project_dir, &p)));
        disp.normal_offset_out = disp
            .normal_offset_out
            .map(|p| PathBuf::from(rel_display(project_dir, &p)));
        disp.condition_out = disp
            .condition_out
            .map(|p| PathBuf::from(rel_display(project_dir, &p)));
        out["displacement"] = json!(disp);
    }
    Ok(out)
}

/// Run a sandboxed UV-free novel-view VDTM projection (`op: "vdtm"`) inside `project_dir`.
pub(super) fn run_mcp_vdtm(project_dir: &Path, req: &ProxySpecInput) -> Result<Value, McpError> {
    let (spec, base_dir): (VdtmSpec, PathBuf) =
        load_spec_json(project_dir, "proxy.vdtm", "vdtm", req)?;
    validate_vdtm_spec_paths(project_dir, &base_dir, &spec)?;
    let report: VdtmReport = run_vdtm_spec(&spec, &base_dir).map_err(engine_error)?;

    let mut out = json!({
        "out": rel_display(project_dir, &report.out),
        "width": report.width,
        "height": report.height,
        "bytes": report.bytes,
        "meshPixels": report.mesh_pixels,
        "observedPixels": report.observed_pixels,
        "observedRatio": round4(report.observed_ratio),
        "meanPrecision": round4(report.mean_precision),
        "meanResidual": round4(report.mean_residual),
        "maxResidual": round4(report.max_residual),
        "sheaf": report.sheaf,
    });
    if let Some(p) = opt_rel_display(project_dir, &report.alpha_out) {
        out["alphaOut"] = json!(p);
    }
    if let Some(p) = opt_rel_display(project_dir, &report.trust_out) {
        out["trustOut"] = json!(p);
    }
    if let Some(p) = opt_rel_display(project_dir, &report.residual_out) {
        out["residualOut"] = json!(p);
    }
    if let Some(p) = opt_rel_display(project_dir, &report.depth_out) {
        out["depthOut"] = json!(p);
    }
    if let Some(p) = opt_rel_display(project_dir, &report.precision_out) {
        out["precisionOut"] = json!(p);
    }
    Ok(out)
}
