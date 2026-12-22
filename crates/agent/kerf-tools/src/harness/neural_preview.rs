//! Synchronous low-latency neural lookdev preview (`POST /v1/preview`, `auto` permissions)
//! for `make(preview=...)`, delegating shared shot discovery and multi-pass guide preparation
//! to [`crate::neural_preview`].

use super::tools::PreviewInput;
use super::{
    cannot_said, inline_image, no_model_said, program, program_position,
    resolve_project_source_path,
};
use crate::neural_preview::{
    prepare_preview_request, preview_shot_spec, PreviewPrepareArgs, TempDirGuard,
    DEFAULT_PREVIEW_SECONDS, PREVIEW_FPS,
};
use crate::{engine_error, KerfMcpRouter, McpCode, McpError};
use kerf_engine::recipe::model::{Generation, Generator as _};
use kerf_engine::render::still::extract_anchor_frame;
use kerf_model::making::FrameAnchor;
use kerf_model::{Project, Sequence, Time};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static PREVIEW_RUN_ID: AtomicU64 = AtomicU64::new(0);

/// Where a source named by a relative path is read: inside the project folder.
fn safe_project_input(dir: &Path, field: &str, rel: &str) -> Result<PathBuf, McpError> {
    let path = Path::new(rel);
    if path.is_absolute()
        || path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
    {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` must be a relative path inside the project folder: `{rel}`"),
        ));
    }
    Ok(dir.join(path))
}

fn resolve_preview_source(
    project: &Project,
    dir: &Path,
    field: &str,
    raw: &str,
    work_dir: &Path,
    tag: &str,
) -> Result<String, McpError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` must not be empty"),
        ));
    }
    let (file_part, anchor) = match trimmed.rsplit_once('@') {
        Some((head, tail)) if !head.is_empty() => match FrameAnchor::parse(tail) {
            Some(a) => (head, Some(a)),
            None => (trimmed, None),
        },
        _ => (trimmed, None),
    };
    let path = if let Some(media) = project.media(file_part) {
        resolve_project_source_path(dir, &media.path)
    } else {
        safe_project_input(dir, field, file_part)?
    };
    if !path.is_file() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!(
                "`{field}` source `{raw}` was not found at `{}`",
                path.display()
            ),
        ));
    }
    match anchor {
        None => Ok(path.to_string_lossy().into_owned()),
        Some(a) => {
            let out_png = work_dir.join(format!("{tag}.png"));
            extract_anchor_frame(&path, a, &out_png).map_err(engine_error)?;
            Ok(out_png.to_string_lossy().into_owned())
        }
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0 + 0.0
}

impl KerfMcpRouter {
    /// Handle `make(preview=...)`: synchronous low-latency neural lookdev preview (`POST /v1/preview`).
    pub(crate) fn make_preview(
        &self,
        sequence: Option<&str>,
        proposal: Option<&str>,
        pv: &PreviewInput,
    ) -> Result<Value, McpError> {
        let catalog = self.catalog();
        let (revision, project) = self.project_at(proposal)?;
        let mut resolved = project.clone();
        kerf_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        let explicit_spec = if pv.media.is_some() && sequence.is_none() {
            Some(
                preview_shot_spec(&resolved, None, pv.media.as_deref())
                    .map_err(|msg| McpError::new(McpCode::InvalidArguments, msg))?,
            )
        } else {
            None
        };
        let target_seq = sequence.or_else(|| {
            explicit_spec
                .as_ref()
                .and_then(|s| s.sequence.as_deref())
                .filter(|sid| resolved.sequence(sid).is_some())
        });
        let seq = program(&resolved, target_seq)?;
        let seq_id = seq.id.as_str();
        let preview = self.run_neural_preview(&resolved, seq, pv, explicit_spec)?;
        let mut out = json!({
            "sequence": seq_id,
            "revision": revision,
            "preview": preview,
        });
        if let Some(id) = proposal {
            out["proposal"] = json!(id);
        }
        Ok(out)
    }

    fn run_neural_preview(
        &self,
        resolved: &Project,
        seq: &Sequence,
        pv: &PreviewInput,
        explicit_spec: Option<crate::neural_preview::PreviewShotSpec>,
    ) -> Result<Value, McpError> {
        let seq_id = seq.id.as_str();
        let still = pv.still.unwrap_or(true);
        let decode = pv
            .decode
            .as_deref()
            .unwrap_or("vae")
            .trim()
            .to_ascii_lowercase();
        if decode != "vae" && decode != "surrogate" {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`make.preview.decode` must be \"vae\" or \"surrogate\", got `{decode}`"),
            ));
        }
        let bg_preserve = pv.bg_preserve.unwrap_or(true);
        let clean_plate_req = pv.clean_plate.unwrap_or(false);
        let seconds_req = pv.seconds.unwrap_or(DEFAULT_PREVIEW_SECONDS);
        if !seconds_req.is_finite() || seconds_req <= 0.0 {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`make.preview.seconds` must be a positive finite number",
            ));
        }
        let seconds = seconds_req
            .min(seq.duration().seconds().max(0.25))
            .clamp(0.25, 2.0);
        // Wan frames are 4k + 1 (0.5s @ 16fps -> 9 frames).
        let frames =
            (((seconds * f64::from(PREVIEW_FPS) / 4.0).round() as usize) * 4 + 1).clamp(5, 33);
        let still_at = if still {
            let at = match pv.at.as_deref() {
                Some(raw) => program_position(resolved, seq, raw)?,
                None => Time::ZERO,
            };
            let dur = seq.duration();
            if at.is_negative() || (dur > Time::ZERO && at >= dur) {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("`make.preview.at` is outside sequence `{seq_id}`"),
                ));
            }
            Some(at)
        } else {
            None
        };

        let saved_rel: Option<String> = match pv.out.as_deref() {
            Some(raw) => {
                let rel = raw.trim();
                let expected_ext = if still { ".png" } else { ".mp4" };
                if rel.is_empty() || !rel.to_ascii_lowercase().ends_with(expected_ext) {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        format!(
                            "`make.preview.out` must be a project-relative `{expected_ext}` path"
                        ),
                    ));
                }
                let _ = super::safe_project_output(&self.dir, "preview.out", rel)?;
                Some(rel.to_owned())
            }
            None => None,
        };

        let mut extra_more = BTreeMap::new();
        if let Some(lam) = pv.edit_lambda {
            if !lam.is_finite() || !(0.0..=1.0).contains(&lam) {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`make.preview.editLambda` must be in 0.0..=1.0",
                ));
            }
            extra_more.insert("edit_lambda".to_owned(), format!("{lam:.4}"));
        }
        if let Some(ref rl) = pv.region_lambdas
            && !rl.trim().is_empty()
        {
            extra_more.insert("region_lambdas".to_owned(), rl.trim().to_owned());
        }
        if pv.code_only.unwrap_or(false) {
            extra_more.insert("code_only".to_owned(), "true".to_owned());
        }

        // Fail fast before loading models or rendering G-buffers if session permissions disallow
        // autonomous preview calls.
        self.authorize_preview(false)?;

        let generator = kerf_generate::Generator::load()
            .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
        let spec = match explicit_spec {
            Some(spec) => spec,
            None => preview_shot_spec(resolved, Some(seq_id), pv.media.as_deref())
                .map_err(|msg| McpError::new(McpCode::InvalidArguments, msg))?,
        };
        let model = pv
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| spec.model.clone())
            .or_else(|| generator.neural_preview_model())
            .ok_or_else(|| {
                McpError::new(
                    McpCode::HandlerFailed,
                    "no neural preview model is set up; a person sets one up in Settings ▸ Generation",
                )
            })?;
        if generator.catalog().find(&model).is_err() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                no_model_said(&model, &generator),
            ));
        }

        let run_id = PREVIEW_RUN_ID.fetch_add(1, Ordering::Relaxed);
        let stamp = format!("kerf-mcp-preview-{}-{run_id}", std::process::id());
        let work_dir = std::env::temp_dir().join(&stamp);
        std::fs::create_dir_all(&work_dir)
            .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
        let _work_guard = TempDirGuard(work_dir.clone());

        let cache_dir = self.dir.join(".kerf").join("cache").join("neural-preview");
        std::fs::create_dir_all(&cache_dir)
            .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
        let out_path = match saved_rel.as_deref() {
            Some(rel) => {
                let p = super::safe_project_output(&self.dir, "preview.out", rel)?;
                if let Some(parent) = p.parent() {
                    std::fs::create_dir_all(parent).map_err(|error| {
                        McpError::new(McpCode::HandlerFailed, error.to_string())
                    })?;
                }
                p
            }
            None => cache_dir.join(format!("{stamp}.{}", if still { "png" } else { "mp4" })),
        };

        let first_override = match pv.first.as_deref() {
            Some(raw) => Some(resolve_preview_source(
                resolved,
                &self.dir,
                "preview.first",
                raw,
                &work_dir,
                "first",
            )?),
            None => None,
        };
        let mut extra_references = Vec::with_capacity(pv.refs.len());
        for (i, raw_ref) in pv.refs.iter().enumerate() {
            extra_references.push(resolve_preview_source(
                resolved,
                &self.dir,
                "preview.refs",
                raw_ref,
                &work_dir,
                &format!("arg_ref_{i}"),
            )?);
        }

        let model_reads = generator.model_reads(&model);
        let model_more = generator.model_more(&model);
        let catalog = self.catalog();
        let prompt_override = pv
            .prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let prepared = prepare_preview_request(PreviewPrepareArgs {
            project: resolved,
            catalog: &catalog,
            dir: &self.dir,
            seq,
            spec: &spec,
            model: &model,
            model_reads: &model_reads,
            model_more: &model_more,
            still,
            still_at,
            seconds,
            frames,
            decode: &decode,
            bg_preserve,
            clean_plate: clean_plate_req,
            prompt_override,
            first_override,
            extra_references,
            seed_override: pv.seed,
            extra_more,
            work_dir: &work_dir,
            out_path: &out_path,
            cancellation: Some(&self.cancel),
        })
        .map_err(engine_error)?;

        // Reserve one preview slot right before invoking the external/local preview model.
        self.authorize_preview(true)?;

        let generation = Generation {
            request: &prepared.request,
            file: &prepared.request_file,
            directory: &self.dir,
            cancellation: &self.cancel,
        };
        let preview_res = generator
            .preview(&generation, &mut |_| {})
            .map_err(|error| {
                let engine_err: kerf_engine::EngineError = error.into();
                if matches!(engine_err, kerf_engine::EngineError::Cancelled) {
                    return engine_error(engine_err);
                }
                McpError::new(
                    McpCode::HandlerFailed,
                    cannot_said(engine_err, Some(&generator)),
                )
            })?;

        let warm_started = preview_res
            .stats
            .as_ref()
            .and_then(|s| s.get("warm_started"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        // How it decoded, as the server says, else as it was asked: none where the model
        // takes no `decode`, so was never asked one.
        let decode_mode = preview_res
            .stats
            .as_ref()
            .and_then(|s| s.get("decode_mode"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| prepared.request.more.get("decode").cloned());

        let mut preview_json = json!({
            "model": model,
            "still": still,
            "decode": decode_mode,
            "bgPreserve": bg_preserve,
            "cleanPlate": prepared.clean_plate_active,
            "elapsedMs": round2(preview_res.elapsed_ms),
            "warmStarted": warm_started,
        });
        if let Some(rel) = saved_rel {
            preview_json["savedTo"] = json!(rel);
        }
        // The session the server keeps warm, which is also the branch its checkpoints are by.
        if let Some(session) = prepared.request.more.get("session") {
            preview_json["session"] = json!(session);
        }
        if let Some(ref rep) = prepared.bundle_report {
            preview_json["bundlePasses"] = json!(rep.passes);
            if let Some(gr) = rep.clean_plate_ghost_reduction {
                preview_json["cleanPlateGhostReduction"] = json!(gr);
            }
            if let Some(ip) = rep.clean_plate_inpainted_fraction {
                preview_json["cleanPlateInpaintedFraction"] = json!(ip);
            }
        }
        if let Some(stats) = preview_res.stats {
            preview_json["stats"] = stats;
        }

        if still {
            preview_json["path"] = json!(out_path.to_string_lossy());
            inline_image(&mut preview_json)?;
        } else {
            preview_json["videoPath"] = json!(out_path.to_string_lossy());
            let mid_time = Time::from_seconds(seconds * 0.5).unwrap_or(Time::ZERO);
            let anchors = [
                ("first", FrameAnchor::First),
                ("middle", FrameAnchor::Time(mid_time)),
                ("last", FrameAnchor::Last),
            ];
            let mut extracted = Vec::new();
            for (label, anchor) in anchors {
                let frame_png = cache_dir.join(format!("{stamp}-{label}.png"));
                if extract_anchor_frame(&out_path, anchor, &frame_png).is_ok() {
                    let mut entry = json!({
                        "at": label,
                        "path": frame_png.to_string_lossy(),
                    });
                    if inline_image(&mut entry).is_ok() {
                        extracted.push(entry);
                    }
                }
            }
            if !extracted.is_empty() {
                preview_json["frames"] = json!(extracted);
            }
        }

        Ok(preview_json)
    }
}
