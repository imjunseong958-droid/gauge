//! Neural lookdev preview preparation for the agent MCP harness.
//!
//! Centralizes shot-spec discovery (sequence-aware and explicit-media-aware for multi-shot
//! projects), guide rendering, Frame 0 photographic anchor extraction, reference resolution, and
//! `GenerateRequest` construction.

use gauge_compose::{ComposeOptions, Compositor, Pass};
use gauge_engine::render::gpb2::without_foreground;
use gauge_engine::render::still::{extract_anchor_frame, write_guide_mp4_with_catalog, write_png};
use gauge_engine::CancellationToken;
use gauge_generate::api::{reads, GenerateRequest, REQUEST_FILE, REQUEST_VERSION};
use gauge_model::making::{Source, Step};
use gauge_model::{Catalog, Content, Media, Project, Sequence, Time, TrackKind};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const PREVIEW_WIDTH: u32 = 320;
pub const PREVIEW_HEIGHT: u32 = 192;
pub const PREVIEW_FPS: u32 = 16;
pub const DEFAULT_PREVIEW_SECONDS: f64 = 0.5;
pub const DEFAULT_PREVIEW_PROMPT: &str =
    "photorealistic cinema scene faithful to the first frame lighting and 3D proxy layout";

/// RAII cleanup for per-call temporary preview work folders.
pub struct TempDirGuard(pub PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Extracted `generate` shot parameters used to seed a neural preview.
#[derive(Clone, Debug)]
pub struct PreviewShotSpec {
    pub sequence: Option<String>,
    pub pass: Pass,
    pub model: Option<String>,
    pub prompt: Option<String>,
    pub first: Option<Source>,
    pub references: Vec<Source>,
    pub guides: Vec<(String, Source)>,
    pub seed: Option<u64>,
    /// What else the step sets for its model, by the names the model reads.
    pub more: BTreeMap<String, String>,
}

impl Default for PreviewShotSpec {
    fn default() -> Self {
        Self {
            sequence: None,
            pass: Pass::Clay,
            model: None,
            prompt: None,
            first: None,
            references: Vec::new(),
            guides: Vec::new(),
            seed: None,
            more: BTreeMap::new(),
        }
    }
}

fn extract_shot_spec(media: &Media) -> Option<PreviewShotSpec> {
    for step in &media.steps {
        if let Step::Generate(ask) = step {
            let mut guide_seq = None;
            let mut guide_pass = Pass::Clay;
            if let Some(guide_name) = ask.guide.as_ref().and_then(Source::made) {
                for earlier in &media.steps {
                    if let Step::Render {
                        sequence, to, pass, ..
                    } = earlier
                        && to == guide_name
                    {
                        guide_seq = Some(sequence.clone());
                        guide_pass = *pass;
                    }
                }
            }
            return Some(PreviewShotSpec {
                sequence: guide_seq,
                pass: guide_pass,
                model: (!ask.model.is_empty()).then(|| ask.model.clone()),
                prompt: (!ask.prompt.trim().is_empty()).then(|| ask.prompt.clone()),
                first: ask.first.clone(),
                references: ask.references.clone(),
                guides: ask.guides.clone(),
                seed: ask.seed,
                more: ask.more.clone(),
            });
        }
    }
    None
}

/// Inspect `project` for a `generate` shot to seed neural preview defaults.
///
/// Selection order:
/// 1. If `explicit_media` is `Some(id)`, read that media's `generate` step (error if missing or
///    not a generated media).
/// 2. If `target_sequence` is `Some(seq_id)`, prefer a generated media whose rendered guide step
///    targets `seq_id`.
/// 3. Otherwise fall back to the first media in `project.media` with a `generate` step, or a
///    default `Pass::Clay` spec when none exist.
pub fn preview_shot_spec(
    project: &Project,
    target_sequence: Option<&str>,
    explicit_media: Option<&str>,
) -> Result<PreviewShotSpec, String> {
    if let Some(media_id) = explicit_media {
        let trimmed = media_id.trim();
        let media = project
            .media(trimmed)
            .ok_or_else(|| format!("no media `{trimmed}` in project"))?;
        return extract_shot_spec(media).ok_or_else(|| {
            format!("media `{trimmed}` has no `generate` step to seed neural preview")
        });
    }
    if let Some(seq_id) = target_sequence {
        for media in &project.media {
            if let Some(spec) = extract_shot_spec(media)
                && spec.sequence.as_deref() == Some(seq_id)
            {
                return Ok(spec);
            }
        }
    }
    for media in &project.media {
        if let Some(spec) = extract_shot_spec(media) {
            return Ok(spec);
        }
    }
    Ok(PreviewShotSpec::default())
}

/// Resolve a project-relative or absolute source path inside `dir`.
pub fn resolve_source_path(dir: &Path, raw: &str) -> PathBuf {
    let path = Path::new(raw);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        dir.join(path)
    }
}

/// Resolve a `Step` [`Source`] file (extracting its [`gauge_model::making::FrameAnchor`] PNG into
/// `work_dir` when anchored).
pub fn resolve_step_source(dir: &Path, src: &Source, work_dir: &Path, tag: &str) -> Option<String> {
    let raw = src.file()?;
    let path = resolve_source_path(dir, raw);
    if !path.is_file() {
        return None;
    }
    match src.anchor() {
        None => Some(path.to_string_lossy().into_owned()),
        Some(anchor) => {
            let out_png = work_dir.join(format!("{tag}.png"));
            extract_anchor_frame(&path, anchor, &out_png).ok()?;
            Some(out_png.to_string_lossy().into_owned())
        }
    }
}

/// The passes a model that reads `model_reads` is handed beside a guide of `primary`: each pass
/// Gauge draws ([`Pass::ALL`]) it reads as `guide_<pass>` (as [`gauge_generate::api::reads`]
/// names them), which is not the guide itself, not given already by the step
/// (`existing_guides`, by name), and drawn at all for a `still`.
fn side_passes<'a>(
    primary: Pass,
    model_reads: &'a [String],
    existing_guides: &'a [(String, String)],
    still: bool,
) -> impl Iterator<Item = Pass> + 'a {
    Pass::ALL.into_iter().filter(move |&pass| {
        pass != primary
            && (!still || pass.in_a_still())
            && reads::has_guide(model_reads, pass.name())
            && !existing_guides
                .iter()
                .any(|(existing, _)| existing == pass.name())
    })
}

/// Inputs to [`prepare_preview_request`].
pub struct PreviewPrepareArgs<'a> {
    pub project: &'a Project,
    pub catalog: &'a Catalog,
    pub dir: &'a Path,
    pub seq: &'a Sequence,
    pub spec: &'a PreviewShotSpec,
    pub model: &'a str,
    pub model_reads: &'a [String],
    /// The names the model says a line can set for it (`takes.more`).
    pub model_more: &'a [String],
    pub still: bool,
    pub still_at: Option<Time>,
    pub seconds: f64,
    pub frames: usize,
    pub decode: &'a str,
    pub bg_preserve: bool,
    pub prompt_override: Option<String>,
    pub first_override: Option<String>,
    pub extra_references: Vec<String>,
    pub seed_override: Option<u64>,
    pub extra_more: BTreeMap<String, String>,
    pub work_dir: &'a Path,
    pub out_path: &'a Path,
    pub cancellation: Option<&'a CancellationToken>,
}

/// Ready-to-submit `GenerateRequest`.
pub struct PreparedPreview {
    pub request: GenerateRequest,
    /// Where the request's file is, written.
    pub request_file: PathBuf,
}

/// Render the guide and each pass the model reads beside it, resolve anchor & reference images,
/// and construct its [`GenerateRequest`].
pub fn prepare_preview_request(
    args: PreviewPrepareArgs<'_>,
) -> Result<PreparedPreview, gauge_engine::EngineError> {
    if args
        .cancellation
        .is_some_and(CancellationToken::is_cancelled)
    {
        return Err(gauge_engine::EngineError::Cancelled);
    }
    let seq_id = args.seq.id.as_str();
    let mut guides: Vec<(String, String)> = args
        .spec
        .guides
        .iter()
        .filter_map(|(name, src)| {
            let path =
                resolve_step_source(args.dir, src, args.work_dir, &format!("shot_guide_{name}"))?;
            Some((name.clone(), path))
        })
        .collect();
    let scale = (f64::from(PREVIEW_WIDTH) / f64::from(args.seq.width.max(1)))
        .max(f64::from(PREVIEW_HEIGHT) / f64::from(args.seq.height.max(1)))
        .min(1.0);
    // `pass` of the sequence as `project` has it: a picture of a still, else a video.
    let draw = |project: &Project, pass: Pass, name: &str| {
        if !args.still {
            let video = args.work_dir.join(format!("{name}.mp4"));
            write_guide_mp4_with_catalog(
                project,
                args.catalog,
                Some(seq_id),
                pass,
                (PREVIEW_WIDTH, PREVIEW_HEIGHT),
                PREVIEW_FPS,
                args.frames,
                &video,
            )?;
            return Ok(video);
        }
        let picture = args.work_dir.join(format!("{name}.png"));
        let compositor = Compositor::new(
            project,
            args.catalog,
            &ComposeOptions {
                sequence: Some(seq_id.to_owned()),
                pass,
                hard_edges: pass == Pass::Ids,
                captions: false,
                ..ComposeOptions::default()
            },
        )
        .map_err(|error| gauge_engine::EngineError::msg(error.to_string()))?;
        write_png(
            &compositor.frame(args.still_at.unwrap_or(Time::ZERO), scale),
            &picture,
        )?;
        Ok::<PathBuf, gauge_engine::EngineError>(picture)
    };
    let guide_path = draw(args.project, args.spec.pass, "guide")?;

    if args
        .cancellation
        .is_some_and(CancellationToken::is_cancelled)
    {
        return Err(gauge_engine::EngineError::Cancelled);
    }

    // Only synthesize a Frame 0 `Pass::Picture` fallback when the sequence actually displays
    // photographic `Content::Media` at frame 0; feeding untextured flat-colored 3D proxy blocks
    // as `first` would force diffusion to preserve cartoon proxy shading.
    let has_media_at_zero = args.seq.tracks.iter().any(|track| {
        track.kind == TrackKind::Video
            && track.clips.iter().any(|clip| {
                matches!(clip.content, Content::Media { .. })
                    && clip.start == Time::ZERO
                    && clip.duration > Time::ZERO
            })
    }) || args.seq.world.as_ref().is_some_and(|w| {
        w.physics.as_deref().is_some_and(|p| {
            p.media_sources.iter().any(|ms| {
                ms.enabled
                    && matches!(
                        ms.kind,
                        gauge_model::world::MediaSourceKind::BackdropPlate
                            | gauge_model::world::MediaSourceKind::VideoScreen
                    )
                    && ms.start_flicks <= 0
                    && ms.duration_flicks.is_none_or(|d| d > 0)
            })
        })
    });
    let first = args.first_override.or_else(|| {
        args.spec
            .first
            .as_ref()
            .and_then(|s| resolve_step_source(args.dir, s, args.work_dir, "first"))
            .or_else(|| {
                if !has_media_at_zero {
                    return None;
                }
                let png = args.work_dir.join("first.png");
                let comp = Compositor::new(
                    args.project,
                    args.catalog,
                    &ComposeOptions {
                        sequence: Some(seq_id.to_owned()),
                        pass: Pass::Picture,
                        captions: false,
                        ..ComposeOptions::default()
                    },
                )
                .ok()?;
                let frame0 = comp.frame(Time::ZERO, scale);
                write_png(&frame0, &png).ok()?;
                Some(png.to_string_lossy().into_owned())
            })
    });

    let mut references = Vec::new();
    for resolved_ref in args.extra_references {
        if !references.iter().any(|existing| existing == &resolved_ref) {
            references.push(resolved_ref);
        }
    }
    for (i, s) in args.spec.references.iter().enumerate() {
        if let Some(resolved_ref) =
            resolve_step_source(args.dir, s, args.work_dir, &format!("shot_ref_{i}"))
            && !references.iter().any(|existing| existing == &resolved_ref)
        {
            references.push(resolved_ref);
        }
    }

    let side: Vec<Pass> =
        side_passes(args.spec.pass, args.model_reads, &guides, args.still).collect();
    for pass in side {
        if args
            .cancellation
            .is_some_and(CancellationToken::is_cancelled)
        {
            return Err(gauge_engine::EngineError::Cancelled);
        }
        let name = pass.name();
        if let Ok(path) = draw(args.project, pass, &format!("guide_{name}")) {
            guides.push((name.to_owned(), path.to_string_lossy().into_owned()));
        }
    }
    // What is behind the meshes, for a model that keeps it.
    if args.bg_preserve
        && reads::has_guide(args.model_reads, reads::BG)
        && !guides.iter().any(|(name, _)| name == reads::BG)
        && let Some(behind) = without_foreground(args.project, args.seq)
    {
        let path = draw(&behind, Pass::Picture, "guide_bg")?;
        guides.push((reads::BG.to_owned(), path.to_string_lossy().into_owned()));
    }

    // What a model is asked for speed, each only of one that says it takes it (`takes.more`):
    // a model that names none is asked for a preview alone, as its own defaults make it. The
    // session a server keeps warm between previews is the project's and sequence's, said as a
    // digest so no path of this computer leaves it and a server can name a branch by it.
    let session = hex::encode(Sha256::digest(format!("{}:{seq_id}", args.dir.display())));
    let speed = [
        ("warm_start", "true".to_owned()),
        ("steps", "4".to_owned()),
        ("warm_steps", "2".to_owned()),
        ("decode", args.decode.to_owned()),
        ("bg_preserve", args.bg_preserve.to_string()),
        ("session", session[..16].to_owned()),
    ];
    let mut more = BTreeMap::from([("preview".to_owned(), "true".to_owned())]);
    for (name, value) in speed {
        if args.model_more.iter().any(|said| said == name) {
            more.insert(name.to_owned(), value);
        }
    }
    for (name, value) in &args.spec.more {
        if args.model_more.iter().any(|said| said == name) {
            more.insert(name.clone(), value.clone());
        }
    }
    for (k, v) in args.extra_more {
        more.insert(k, v);
    }

    let prompt = args
        .prompt_override
        .or_else(|| args.spec.prompt.clone())
        .unwrap_or_else(|| DEFAULT_PREVIEW_PROMPT.to_owned());

    let request = GenerateRequest {
        version: REQUEST_VERSION,
        model: args.model.to_owned(),
        prompt,
        guide: Some(guide_path.to_string_lossy().into_owned()),
        guides,
        first,
        last: None,
        references,
        seconds: (!args.still).then_some(args.seconds),
        size: Some([PREVIEW_WIDTH, PREVIEW_HEIGHT]),
        seed: Some(args.seed_override.or(args.spec.seed).unwrap_or(7)),
        signals: Vec::new(),
        moves: Vec::new(),
        regions: Vec::new(),
        more,
        out: args.out_path.to_string_lossy().into_owned(),
        from: None,
    };

    // The request's file, written before the model is asked, as a take's is: a program set up
    // for the model is handed it (`{request}`).
    let request_file = args.work_dir.join(REQUEST_FILE);
    let written = request
        .file()
        .map_err(|error| gauge_engine::EngineError::msg(error.to_string()))?;
    std::fs::write(&request_file, written).map_err(|error| {
        gauge_engine::EngineError::msg(format!("cannot write {}: {error}", request_file.display()))
    })?;

    Ok(PreparedPreview {
        request,
        request_file,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_model::Catalog;

    #[test]
    fn preview_shot_spec_prefers_target_sequence_and_explicit_media_in_multishot_projects() {
        let doc = concat!(
            "gauge 1\n",
            "project name=\"multishot_preview\"\n",
            "media m_a path=\"media/a.mp4\" dur=24f video=320x192 rate=24\n",
            "  render s1 {g_a.mp4} pass=depth\n",
            "  generate model=wan prompt=\"shot A\" guide={g_a.mp4}\n",
            "media m_b path=\"media/b.mp4\" dur=24f video=320x192 rate=24\n",
            "  render s2 {g_b.mp4} pass=normals\n",
            "  generate model=ltx prompt=\"shot B\" guide={g_b.mp4} seed=42\n",
            "sequence s1 rate=24 size=320x192 audio=48000\n",
            "  track V1 video\n",
            "    clip c1 gen=solid@1 at=0f dur=24f\n",
            "sequence s2 rate=24 size=320x192 audio=48000\n",
            "  track V2 video\n",
            "    clip c2 gen=solid@1 at=0f dur=24f\n",
        );
        let project = gauge_lang::parse_document(doc, Catalog::builtin())
            .expect("valid multishot project")
            .project;

        let s2_spec = preview_shot_spec(&project, Some("s2"), None).expect("s2 spec");
        assert_eq!(s2_spec.sequence.as_deref(), Some("s2"));
        assert_eq!(s2_spec.pass, Pass::Normals);
        assert_eq!(s2_spec.model.as_deref(), Some("ltx"));
        assert_eq!(s2_spec.prompt.as_deref(), Some("shot B"));
        assert_eq!(s2_spec.seed, Some(42));

        let explicit_a =
            preview_shot_spec(&project, Some("s2"), Some("m_a")).expect("explicit m_a");
        assert_eq!(explicit_a.pass, Pass::Depth);
        assert_eq!(explicit_a.model.as_deref(), Some("wan"));
        assert_eq!(explicit_a.prompt.as_deref(), Some("shot A"));

        assert!(preview_shot_spec(&project, Some("s2"), Some("missing")).is_err());
    }

    #[test]
    fn side_passes_are_those_the_model_reads_beside_the_guide() {
        let reads = ["guide_depth", "guide_motion"].map(str::to_owned);
        let named =
            |primary, still| -> Vec<Pass> { side_passes(primary, &reads, &[], still).collect() };
        assert_eq!(named(Pass::Depth, true), [], "a still has no motion");
        assert_eq!(named(Pass::Clay, false), [Pass::Depth, Pass::Motion]);
    }
}
