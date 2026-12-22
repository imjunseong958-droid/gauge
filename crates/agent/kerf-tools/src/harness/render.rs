//! `render`: the sequence, a range of it, or what a pending proposal would make, rendered to a
//! file by a job; or written whole as a timeline file another editor opens.

use super::tools::{input, BundleInput, Kpb2Input, LiveInput, RenderInput};
use super::{program, program_position};
use crate::{engine_error, Begins, KerfMcpRouter, McpCode, McpError};
use kerf_engine::render::kpb2::{
    pack, parse_frames, parse_holdout, parse_policy, parse_ref, PackOptions, PacketOptions, RefAsk,
};
use kerf_engine::render::still::{write_multipass_bundle_with_catalog, MultipassBundleSpec};
use kerf_generate::api::posterior::PosteriorPolicy;
use kerf_generate::live::LiveOptions;
use kerf_model::Time;
use kerf_runtime::{ErrorCode, RenderJob, RenderQuality, RenderStatus};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The most frames one `.kpb2` file `produce` writes holds: as many as a `.kpb` bundle.
const MAX_KPB2_FRAMES: i64 = 4096;

/// The most frames one `kpb2.live` stream sends a render model: as many as a neural preview
/// makes (4k + 1 frames of up to 2 s at 16 fps).
const MAX_STREAM_FRAMES: usize = 33;

/// The folders made for a file a call writes: taken away again, where empty, unless the call
/// [`kept`](Self::kept) them, so a refused call leaves no folder behind.
struct MadeFolders(Vec<PathBuf>);

impl MadeFolders {
    fn kept(mut self) {
        self.0.clear();
    }
}

impl Drop for MadeFolders {
    fn drop(&mut self) {
        // The deepest first; a folder something was written into stays.
        for folder in self.0.iter().rev() {
            let _ = std::fs::remove_dir(folder);
        }
    }
}

/// The folder `out` is written in, made where it is not there yet.
fn make_parent(out: &Path) -> Result<MadeFolders, McpError> {
    let mut missing = Vec::new();
    let mut at = out.parent();
    while let Some(folder) = at.filter(|folder| !folder.as_os_str().is_empty() && !folder.exists())
    {
        missing.push(folder.to_path_buf());
        at = folder.parent();
    }
    missing.reverse();
    let made = MadeFolders(missing);
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
    }
    Ok(made)
}

/// `why`, of a file `out` at `rel` in the project, naming it as the agent did.
fn as_named(why: String, out: &Path, rel: &str) -> String {
    why.replace(&out.display().to_string(), rel)
}

/// The policy `said` as `field.policy`: a mode or a whole policy, read as `kerf posterior pack`
/// reads `--policy`; the default where none is said.
/// `kpb2.refs`, each as [`parse_ref`] reads it.
fn refs_of(asked: &Kpb2Input) -> Result<Vec<RefAsk>, McpError> {
    asked
        .refs
        .iter()
        .map(|said| parse_ref(said, "kpb2.refs"))
        .collect::<Result<_, _>>()
        .map_err(|why| McpError::new(McpCode::InvalidArguments, why))
}

fn policy_of(field: &str, said: Option<&Value>) -> Result<PosteriorPolicy, McpError> {
    let named = format!("{field}.policy");
    let refused = |why: String| McpError::new(McpCode::InvalidArguments, why);
    match said {
        None => Ok(PosteriorPolicy::default()),
        Some(Value::String(said)) => parse_policy(said, &named).map_err(refused),
        Some(said @ Value::Object(_)) => parse_policy(&said.to_string(), &named).map_err(refused),
        Some(_) => Err(refused(format!("`{named}` is a mode or a policy object"))),
    }
}

/// `why` the person's generation settings refused, naming their file without its folder.
fn settings_said(why: String) -> String {
    let file = kerf_generate::Generator::default_file();
    match file.file_name() {
        Some(name) => why.replace(&file.display().to_string(), &name.to_string_lossy()),
        None => why,
    }
}

impl KerfMcpRouter {
    /// Start a render job of the project, or of a pending proposal, in the
    /// background and return it queued. It runs in this process, which
    /// waits for it or cancels it before exiting (see `finish_renders`).
    fn render_start(
        &self,
        options: kerf_runtime::StartRenderOptions,
    ) -> Result<(RenderJob, PathBuf), McpError> {
        // A preview-quality render is a draft from proxies.
        let draft = options.quality == RenderQuality::Preview;
        let (job, document, output) = self
            .runtime
            .start_render_with(&options)
            .map_err(McpError::from)?;
        // The host this runs in lets the render begin, or it is not begun: kerfd is told the
        // job is off.
        let drawing = match self.begin_drawing(Begins::Render(&job.job_id)) {
            Ok(drawing) => drawing,
            Err(refused) => {
                if let Err(error) = self.runtime.cancel_render(&job.job_id) {
                    log::warn!(
                        "render {} stays queued with kerfd, with nobody to render it: {}",
                        job.job_id,
                        error.message
                    );
                }
                // kerfd wrote the job's marker for a render to stop on; none will.
                let marker =
                    kerf_runtime::render_cancel_path(self.runtime.directory(), &job.job_id);
                let _ = std::fs::remove_file(marker);
                return Err(refused);
            }
        };
        let runtime = self.runtime.clone();
        let worker_job = job.clone();
        let worker_output = output.clone();
        self.spawn_render(job.job_id.clone(), drawing, move || {
            let mut last_progress = -1.0_f64;
            let rendered = kerf_runtime::run_render_job(
                &runtime,
                &worker_job,
                &document,
                &worker_output,
                draft,
                |progress| {
                    if progress < 1.0 && progress - last_progress < 0.01 {
                        return;
                    }
                    last_progress = progress;
                    // A progress kerfd did not take is made up for by the next one, and how
                    // the job ended is recorded by run_render_job.
                    let _ = runtime.update_job_with_progress(
                        &worker_job.job_id,
                        RenderStatus::Running,
                        None,
                        None,
                        Some(progress),
                    );
                },
            );
            // kerfd has the job's end, which the agent asks it for; a render that failed, or
            // whose end kerfd could not be told, is said here too. A cancel is not a failure.
            if let Err(error) = rendered
                && error.code != ErrorCode::Cancelled
            {
                log::warn!(
                    "render {} failed, or kerfd was not told how it ended: {}",
                    worker_job.job_id,
                    error.message
                );
            }
        });
        Ok((job, output))
    }

    /// Write a sequence of the project, or of what a pending proposal would
    /// make, as a timeline file another editor opens, and say what the file
    /// does not carry.
    fn handoff(
        &self,
        format: &str,
        sequence: Option<&str>,
        proposal: Option<&str>,
    ) -> Result<Value, McpError> {
        if let "srt" | "vtt" = format {
            return self.captions_file(format, sequence, proposal);
        }
        let format = kerf_interchange::Format::ALL
            .into_iter()
            .find(|known| known.name() == format)
            .ok_or_else(|| {
                McpError::new(
                    McpCode::InvalidArguments,
                    format!("handoff `{format}` is not otio, fcpxml, srt or vtt"),
                )
            })?;
        let (revision, mut project) = self.project_at(proposal)?;
        let sequence = program(&project, sequence)?;
        let (id, name) = (sequence.id.to_string(), sequence.name.clone());
        // Another editor finds a file by where it is, not by where the project is.
        let catalog = self.catalog();
        let directory = self.runtime.directory();
        kerf_runtime::resolve_media_paths_with_catalog(&mut project, &catalog, directory);
        let output = directory.join("deliveries").join(format!(
            "{}.{}",
            file_stem(&name, &id),
            format.name()
        ));
        let written = kerf_interchange::export(&project, Some(&id), &output, format)
            .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
        let listed = |issues: &[kerf_interchange::InterchangeIssue]| -> Vec<Value> {
            issues
                .iter()
                .map(|issue| json!({"code": issue.code, "at": issue.path, "what": issue.message}))
                .collect()
        };
        let mut result = json!({
            "output": written.output_path,
            "handoff": format.name(),
            "sequence": id,
            "revision": revision,
            "notCarried": listed(&written.report.losses),
            "check": listed(&written.report.warnings),
        });
        if let Some(proposal) = proposal {
            result["proposal"] = json!(proposal);
        }
        Ok(result)
    }

    /// Write a sequence's captions, or what a pending proposal would make of
    /// them, as subtitles (`srt` or `vtt`) in `deliveries/` under the
    /// sequence's name. A sequence with no captions is refused.
    fn captions_file(
        &self,
        format: &str,
        sequence: Option<&str>,
        proposal: Option<&str>,
    ) -> Result<Value, McpError> {
        let (revision, project) = self.project_at(proposal)?;
        let sequence = program(&project, sequence)?;
        let id = sequence.id.to_string();
        let text = match format {
            "srt" => kerf_lang::to_srt(sequence, None),
            _ => kerf_lang::to_vtt(sequence, None),
        };
        if kerf_lang::to_srt(sequence, None).is_empty() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("sequence `{id}` has no captions to export"),
            ));
        }
        let folder = self.runtime.directory().join("deliveries");
        let output = folder.join(format!("{}.{format}", file_stem(&sequence.name, &id)));
        std::fs::create_dir_all(&folder)
            .and_then(|()| std::fs::write(&output, text))
            .map_err(|error| {
                McpError::new(
                    McpCode::HandlerFailed,
                    format!("{}: {error}", output.display()),
                )
            })?;
        let mut result = json!({
            "output": output,
            "handoff": format,
            "sequence": id,
            "revision": revision,
        });
        if let Some(proposal) = proposal {
            result["proposal"] = json!(proposal);
        }
        Ok(result)
    }

    /// Write a single-batch lossless `.kpb` multi-pass G-buffer bundle (zero FFmpeg).
    fn render_bundle(
        &self,
        b: &BundleInput,
        sequence: Option<&str>,
        proposal: Option<&str>,
    ) -> Result<Value, McpError> {
        let rel = b.out.trim();
        if rel.is_empty() || !rel.to_ascii_lowercase().ends_with(".kpb") {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`render.bundle.out` must be a project-relative `.kpb` path",
            ));
        }
        let out_path = super::projection::validate_safe_output_path(
            &self.dir,
            &self.dir,
            "bundle.out",
            Path::new(rel),
            &["kpb"],
        )?;
        let width = b.width.unwrap_or(320);
        let height = b.height.unwrap_or(192);
        let fps = b.fps.unwrap_or(16);
        let frame_count = b.frames.unwrap_or(9);
        if width == 0 || width > 8192 || height == 0 || height > 8192 {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`bundle` dimensions {width}x{height} must be within 1..=8192"),
            ));
        }
        if fps == 0 || fps > 240 {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`bundle.fps` ({fps}) must be within 1..=240"),
            ));
        }
        if frame_count == 0 || frame_count > 4096 {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`bundle.frames` ({frame_count}) must be within 1..=4096"),
            ));
        }
        let catalog = self.catalog();
        let (revision, project) = self.project_at(proposal)?;
        let mut resolved = project.clone();
        kerf_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        let seq = program(&resolved, sequence)?;
        let seq_id = seq.id.as_str();
        let still_at =
            b.at.as_deref()
                .map(|text| program_position(&project, seq, text))
                .transpose()?;
        let names: Vec<String> = if b.passes.is_empty() {
            if still_at.is_some() {
                vec![
                    "clay".to_owned(),
                    "depth".to_owned(),
                    "normals".to_owned(),
                    "ids".to_owned(),
                ]
            } else {
                vec![
                    "clay".to_owned(),
                    "depth".to_owned(),
                    "normals".to_owned(),
                    "ids".to_owned(),
                    "motion".to_owned(),
                ]
            }
        } else {
            b.passes.clone()
        };
        let mut pass_specs: Vec<(&'static str, kerf_compose::Pass)> =
            Vec::with_capacity(names.len());
        for name in &names {
            let p =
                kerf_compose::Pass::parse(&name.trim().to_ascii_lowercase()).ok_or_else(|| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        format!("unknown bundle pass `{}`", name.trim()),
                    )
                })?;
            pass_specs.push((p.name(), p));
        }
        let size = (width, height);
        let mut owned_extras = Vec::new();
        if let Some(projected) = b.projected.as_deref() {
            owned_extras.push(super::projection::load_bundle_extra_pass(
                &project,
                &self.dir,
                "bundle.projected",
                projected,
                &kerf_engine::KpbExtraLoadOptions {
                    name: "projected",
                    target_size: size,
                    fps,
                    frame_count,
                    still_at,
                    channels: 3,
                    nearest: false,
                },
            )?);
        }
        if let Some(trust) = b.trust.as_deref() {
            owned_extras.push(super::projection::load_bundle_extra_pass(
                &project,
                &self.dir,
                "bundle.trust",
                trust,
                &kerf_engine::KpbExtraLoadOptions {
                    name: "trust",
                    target_size: size,
                    fps,
                    frame_count,
                    still_at,
                    channels: 1,
                    nearest: false,
                },
            )?);
        }
        let extra_passes: Vec<_> = owned_extras
            .iter()
            .map(kerf_engine::OwnedKpbExtraPass::as_kpb)
            .collect();
        let rep = write_multipass_bundle_with_catalog(
            &resolved,
            &catalog,
            &MultipassBundleSpec {
                sequence: Some(seq_id),
                passes: &pass_specs,
                size,
                fps,
                frame_count,
                still_at,
                include_clean_bg: b.include_bg.unwrap_or(false),
                clean_plate: b.clean_plate.unwrap_or(false),
                extra_passes: &extra_passes,
            },
            &out_path,
        )
        .map_err(engine_error)?;
        let mut bundle_json = json!({
            "path": rel,
            "width": rep.width,
            "height": rep.height,
            "frames": rep.frames,
            "fps": rep.fps,
            "passes": rep.passes,
            "bytes": rep.bytes,
            "elapsedMs": rep.elapsed_ms,
        });
        if let Some(gr) = rep.clean_plate_ghost_reduction {
            bundle_json["cleanPlateGhostReduction"] = json!(gr);
        }
        if let Some(ip) = rep.clean_plate_inpainted_fraction {
            bundle_json["cleanPlateInpaintedFraction"] = json!(ip);
        }
        let mut result = json!({
            "sequence": seq_id,
            "revision": revision,
            "bundle": bundle_json,
        });
        if let Some(proposal) = proposal {
            result["proposal"] = json!(proposal);
        }
        Ok(result)
    }

    /// Write the frames of a sequence of the project, or of what a pending proposal would make,
    /// as a Posterior v2 `.kpb2` file: by the one packer `kerf posterior pack` writes with, its
    /// options read as that command reads them. The file is placed as a `.kpb` bundle is, and
    /// written over only where a `.kpb2` file or an empty one is there.
    fn render_kpb2(
        &self,
        asked: &Kpb2Input,
        sequence: Option<&str>,
        proposal: Option<&str>,
    ) -> Result<Value, McpError> {
        let invalid = |field: &str, why: String| {
            McpError::new(McpCode::InvalidArguments, format!("`kpb2.{field}`: {why}"))
        };
        let (rel, out_path) = self.kpb2_out("kpb2", &asked.out)?;
        let policy = policy_of("kpb2", asked.policy.as_ref())?;
        let refused = |why: String| McpError::new(McpCode::InvalidArguments, why);
        let frames = asked
            .frames
            .as_deref()
            .map(|said| parse_frames(said, "kpb2.frames"))
            .transpose()
            .map_err(refused)?;
        let holdout = asked
            .holdout
            .as_deref()
            .map(|said| parse_holdout(said, "kpb2.holdout"))
            .transpose()
            .map_err(refused)?;
        let catalog = self.catalog();
        let (revision, project) = self.project_at(proposal)?;
        let mut resolved = project;
        kerf_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        let seq = program(&resolved, sequence)?;
        let seq_id = seq.id.to_string();
        // As many frames as a `.kpb` bundle takes in one call.
        let count = match &frames {
            Some(range) => range.end.saturating_sub(range.start),
            None => seq.rate.frames_floor(seq.duration()).max(1),
        };
        if count > MAX_KPB2_FRAMES {
            return Err(invalid(
                "frames",
                format!("{count} frames are more than the {MAX_KPB2_FRAMES} one file takes here"),
            ));
        }
        let options = PackOptions {
            target: None,
            packets: PacketOptions {
                sequence: Some(seq_id.clone()),
                scale: asked.scale.unwrap_or(1.0),
                policy,
                metres_per_frame_height: asked.metres_per_frame_height,
                accel: kerf_engine::compose::Accel::Settled,
                refs: refs_of(asked)?,
                warp: None,
            },
            frames,
            holdout,
        };
        // Made for the file, and taken away again where the packer refuses.
        let folders = make_parent(&out_path)?;
        let report = pack(&resolved, &catalog, &options, &out_path).map_err(|why| {
            McpError::new(McpCode::InvalidArguments, as_named(why, &out_path, rel))
        })?;
        folders.kept();
        let mut kpb2 = serde_json::to_value(&report)
            .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
        kpb2["path"] = json!(rel);
        let mut result = json!({
            "sequence": seq_id,
            "revision": revision,
            "kpb2": kpb2,
        });
        if let Some(proposal) = proposal {
            result["proposal"] = json!(proposal);
        }
        Ok(result)
    }

    /// Where a `.kpb2` file `produce` writes as `field.out` goes: a project-relative `.kpb2`
    /// path, placed as a `.kpb` bundle is.
    fn kpb2_out<'a>(&self, field: &str, out: &'a str) -> Result<(&'a str, PathBuf), McpError> {
        let rel = out.trim();
        if rel.is_empty() || !rel.to_ascii_lowercase().ends_with(".kpb2") {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`{field}.out` must be a project-relative `.kpb2` path"),
            ));
        }
        let out_path = super::projection::validate_safe_output_path(
            &self.dir,
            &self.dir,
            &format!("{field}.out"),
            Path::new(rel),
            &["kpb2"],
        )?;
        Ok((rel, out_path))
    }

    /// Stream frames of a sequence of the project, or of what a pending proposal would make,
    /// live through a Posterior v2 render model of the person's generation settings, as
    /// `kerf posterior stream` streams them ([`crate::posterior::stream`]), and write those the
    /// model made as a `.kpb2` file. It sends the project's frames to the provider with the
    /// person's key, as a neural `preview` does, so it runs as one does: only where the person
    /// lets an agent run previews on its own (`auto`), counted against the same allowance, and
    /// of no more frames than one preview makes. The key is in no answer or error.
    fn posterior_stream(
        &self,
        asked: &Kpb2Input,
        live: &LiveInput,
        sequence: Option<&str>,
        proposal: Option<&str>,
    ) -> Result<Value, McpError> {
        let invalid = |field: &str, why: String| {
            McpError::new(McpCode::InvalidArguments, format!("`kpb2.{field}`: {why}"))
        };
        if asked.holdout.is_some() {
            return Err(invalid(
                "holdout",
                "a frame the model makes is no training data to hold out of; `holdout` is for a packed file, without `live`".to_owned(),
            ));
        }
        let (rel, out_path) = self.kpb2_out("kpb2", &asked.out)?;
        let policy = policy_of("kpb2", asked.policy.as_ref())?;
        let catalog = self.catalog();
        let (revision, project) = self.project_at(proposal)?;
        let mut resolved = project;
        kerf_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        let seq = program(&resolved, sequence)?;
        let seq_id = seq.id.to_string();
        // Refused in a mode that keeps previews for the person, before anything is drawn.
        self.authorize_preview(false)?;
        let whole = 0..seq.rate.frames_floor(seq.duration()).max(1);
        let count = match asked.frames.as_deref() {
            Some(frames) => crate::posterior::asks(frames, &whole, "kpb2.frames")
                .map_err(|why| McpError::new(McpCode::InvalidArguments, why))?
                .len(),
            None => whole.clone().count(),
        };
        if count > MAX_STREAM_FRAMES {
            return Err(invalid(
                "frames",
                format!(
                    "{count} frames are more than the {MAX_STREAM_FRAMES} one stream sends here, \
                     as many as a neural preview makes"
                ),
            ));
        }
        // All that needs no provider, checked: the sequence, scale, frame height, frames and
        // the file written over.
        let prepared = crate::posterior::prepare(
            &resolved,
            &catalog,
            &PacketOptions {
                sequence: Some(seq_id.clone()),
                scale: asked.scale.unwrap_or(1.0),
                policy,
                metres_per_frame_height: asked.metres_per_frame_height,
                accel: kerf_engine::compose::Accel::Settled,
                refs: refs_of(asked)?,
                warp: None,
            },
            asked.frames.as_deref(),
            "kpb2.frames",
            &out_path,
        )
        .map_err(|why| McpError::new(McpCode::InvalidArguments, as_named(why, &out_path, rel)))?;
        let client = kerf_generate::posterior::client(live.provider.as_deref())
            .map_err(|why| McpError::new(McpCode::HandlerFailed, settings_said(why)))?;
        let folders = make_parent(&out_path)?;
        // The slot is taken last, just before the provider is asked, as `preview` takes it.
        self.authorize_preview(true)?;
        let streamed = crate::posterior::stream(
            prepared,
            &resolved,
            &client,
            &LiveOptions {
                model: live.model.clone(),
                chunk: live.chunk,
                prompt: live.prompt.clone(),
                ..LiveOptions::default()
            },
            &out_path,
        )
        .map_err(|not| McpError::new(McpCode::HandlerFailed, as_named(not.why, &out_path, rel)))?;
        folders.kept();
        let mut streamed = streamed;
        streamed["out"] = json!(rel);
        let mut result = json!({
            "sequence": seq_id,
            "revision": revision,
            "live": streamed,
        });
        if let Some(proposal) = proposal {
            result["proposal"] = json!(proposal);
        }
        Ok(result)
    }

    pub(crate) fn render(&self, arguments: Value) -> Result<Value, McpError> {
        let input: RenderInput = input(arguments)?;
        if let Some(ref kpb2) = input.kpb2 {
            if input.bundle.is_some()
                || input.handoff.is_some()
                || input.job.is_some()
                || input.cancel
                || input.quality.is_some()
                || input.from.is_some()
                || input.to.is_some()
            {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`kpb2` writes a Posterior v2 `.kpb2` file; it takes no bundle, handoff, job, quality, or range (its `frames` say which)",
                ));
            }
            if let Some(ref live) = kpb2.live {
                return self.posterior_stream(
                    kpb2,
                    live,
                    input.sequence.as_deref(),
                    input.proposal.as_deref(),
                );
            }
            return self.render_kpb2(kpb2, input.sequence.as_deref(), input.proposal.as_deref());
        }
        if let Some(ref bundle) = input.bundle {
            if input.handoff.is_some()
                || input.job.is_some()
                || input.cancel
                || input.quality.is_some()
                || input.from.is_some()
                || input.to.is_some()
            {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`bundle` writes a lossless `.kpb` G-buffer bundle; it takes no handoff, job, quality, or range",
                ));
            }
            return self.render_bundle(
                bundle,
                input.sequence.as_deref(),
                input.proposal.as_deref(),
            );
        }
        if let Some(format) = input.handoff.as_deref() {
            if input.job.is_some()
                || input.cancel
                || input.quality.is_some()
                || input.from.is_some()
                || input.to.is_some()
            {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`handoff` writes the whole sequence as a timeline file; it takes no job, quality, or range",
                ));
            }
            return self.handoff(format, input.sequence.as_deref(), input.proposal.as_deref());
        }
        if let Some(job) = input.job.as_deref() {
            if input.quality.is_some()
                || input.from.is_some()
                || input.to.is_some()
                || input.sequence.is_some()
                || input.proposal.is_some()
            {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`job` reads a render; it takes no quality, range, sequence, or proposal",
                ));
            }
            let job = if input.cancel {
                self.runtime.cancel_render(job)?
            } else if input.wait {
                const MOST_WAIT: std::time::Duration = std::time::Duration::from_secs(20 * 60);
                const WAIT_PAUSE: std::time::Duration = std::time::Duration::from_millis(100);
                let started = std::time::Instant::now();
                loop {
                    let current = self.runtime.render_job(job)?;
                    let active =
                        matches!(current.status, RenderStatus::Queued | RenderStatus::Running);
                    if !active || self.cancel.is_cancelled() || started.elapsed() >= MOST_WAIT {
                        break current;
                    }
                    std::thread::sleep(WAIT_PAUSE);
                }
            } else {
                self.runtime.render_job(job)?
            };
            // Only the cut itself, whole and not a draft, is sent to the deliveries: a file
            // there is what the person keeps, as the answer that started it said.
            let deliveries = self.runtime.directory().join("deliveries");
            let deliverable = job
                .output_path
                .as_deref()
                .and_then(|output| std::path::Path::new(output).parent())
                .is_some_and(|folder| same_folder(folder, &deliveries));
            return Ok(json!({
                "job": job.job_id,
                "status": job.status,
                "progress": job.progress,
                "output": job.output_path,
                "error": job.error,
                "deliverable": deliverable,
            }));
        }
        if input.cancel {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "cancel needs `job`",
            ));
        }
        if input.wait {
            return Err(McpError::new(McpCode::InvalidArguments, "wait needs `job`"));
        }
        let quality = match input.quality.as_deref() {
            None | Some("draft") => RenderQuality::Preview,
            Some("full") => RenderQuality::Full,
            Some("review") => RenderQuality::Review,
            Some("master") => RenderQuality::Master,
            Some(other) => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("quality `{other}` is not draft, full, review or master"),
                ))
            }
        };
        let draft = quality == RenderQuality::Preview;
        let codec = match input.codec.as_deref() {
            None => None,
            Some(name @ ("h264" | "hevc" | "hevc_hdr" | "prores_hq")) => {
                Some(kerf_runtime::RenderCodec::from_name(name))
            }
            Some(other) => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("codec `{other}` is not h264, hevc, hevc_hdr or prores_hq"),
                ))
            }
        };
        let (_, project) = self.project_at(input.proposal.as_deref())?;
        let sequence = program(&project, input.sequence.as_deref())?;
        if !sequence.duration().is_positive() {
            return Err(McpError::new(
                McpCode::EmptySequence,
                format!(
                    "sequence `{}` is empty{}",
                    sequence.id,
                    self.any_pending("proposal")
                ),
            ));
        }
        let mut range = None;
        if input.from.is_some() || input.to.is_some() {
            let from = match &input.from {
                Some(text) => program_position(&project, sequence, text)?,
                None => Time::ZERO,
            };
            let to = match &input.to {
                Some(text) => program_position(&project, sequence, text)?,
                None => sequence.duration(),
            };
            range = Some(kerf_runtime::RenderRange::new(
                from.seconds(),
                (to - from).seconds(),
            )?);
        }
        // The cut itself, whole and at full quality: what the person will
        // keep, not a check of a range, a draft, or a proposal.
        let deliverable = !draft && range.is_none() && input.proposal.is_none();
        // What the person keeps goes where deliveries are kept, under a name
        // they would know it by; a check stays where kerfd puts it.
        let named = input.name.clone().or_else(|| {
            let stem = file_stem(&sequence.name, sequence.id.as_ref());
            deliverable.then(|| match quality {
                RenderQuality::Master => format!("{stem}_master"),
                RenderQuality::Review => format!("{stem}_review"),
                _ => stem,
            })
        });
        let (job, output) = self.render_start(kerf_runtime::StartRenderOptions {
            quality,
            range,
            proposal: input.proposal.clone(),
            sequence: input.sequence.clone(),
            codec,
            output: deliverable.then(|| "deliveries/".to_owned()),
            name: named,
        })?;
        let mut result = json!({
            "job": job.job_id,
            "status": job.status,
            "output": output,
            "sequence": sequence.id.to_string(),
            "revision": self.runtime.get_state()?.revision,
            "deliverable": deliverable,
        });
        if let Some(id) = input.proposal {
            result["proposal"] = json!(id);
        }
        Ok(result)
    }
}

/// Whether two paths name one folder, however each was written.
fn same_folder(one: &std::path::Path, other: &std::path::Path) -> bool {
    one == other
        || matches!(
            (kerf_paths::canonicalize(one), kerf_paths::canonicalize(other)),
            (Ok(one), Ok(other)) if one == other
        )
}

/// A file name for a sequence's hand-off: its name without what a path or a
/// file system keeps for itself, or its id where that leaves nothing.
fn file_stem(name: &str, id: &str) -> String {
    let stem: String = name
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '-',
            c if c.is_control() => ' ',
            c => c,
        })
        .collect();
    let stem = stem.trim().trim_matches('.').trim();
    if stem.is_empty() {
        id.to_owned()
    } else {
        stem.to_owned()
    }
}
