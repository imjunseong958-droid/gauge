//! Direct project commands on the `kerf` CLI: `frame`, `render`, `bundle`, `check`,
//! `loudness`, `qc`, `inspect`, `edit`, `world`, `run`, `catalog`, and `cache clean`.
//!
//! Each command works on either a `.kerf` file directly or a project folder containing
//! `project.kerf` (defaulting to `--dir`, `KERF_PROJECT_DIR`, or the current directory) without
//! starting `kerfd`, making scripting and agent iteration single-binary and self-contained.
//! The one that reaches `kerfd` is `edit --propose`, which stages its script for review
//! instead of writing the file; `run` passes `--kerfd` on to the Python script it runs.

use anyhow::{anyhow, bail, Result};
use kerf_engine::media::derivatives::DerivativeCache;
use kerf_engine::render::still::{
    load_project_document, load_project_document_with_catalog, parse_pass,
    render_frame_png_with_catalog, write_multipass_bundle_with_catalog, FrameOptions,
    MultipassBundleSpec,
};
use kerf_engine::CancellationToken;
use kerf_model::{Catalog, Domain, FxDef, FxKind, ParamDef};
use kerf_runtime::{
    describe_param, document_view, extract_suggested_scripts, fx_json, param_json, script_sets,
    CATALOG_MACROS,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, clap::Args)]
pub(crate) struct FrameArgs {
    /// `.kerf` document or project directory (defaults to `--dir` or `.`).
    pub(crate) project: Option<PathBuf>,
    /// Where in the sequence: seconds, frames with `f` (`48f`), or comma-separated list (`18f,70f,112f`) for a contact sheet.
    #[arg(long, default_value = "0f")]
    pub(crate) at: String,
    /// Sequence id to draw; the first sequence when omitted.
    #[arg(long)]
    pub(crate) sequence: Option<String>,
    /// Render pass: `picture`, `clay`, `depth`, `relative`, `normals`, `ids`, or `motion`.
    #[arg(long, default_value = "picture")]
    pub(crate) pass: String,
    /// Render only these clip ids as a white-on-black matte.
    #[arg(long)]
    pub(crate) matte: Vec<String>,
    /// Output scale as a fraction of the canvas (`1.0` is full size).
    #[arg(long, default_value_t = 1.0)]
    pub(crate) scale: f64,
    /// Burn captions into the picture.
    #[arg(long)]
    pub(crate) captions: bool,
    /// Draw this many frames on from `--at` and time them; the last is written.
    #[arg(long, default_value_t = 1)]
    pub(crate) frames: u32,
    /// Sample this many evenly spaced frames across the sequence and tile them into one PNG contact sheet.
    #[arg(long, value_name = "N")]
    pub(crate) sheet: Option<u32>,
    /// Enable GPU acceleration even when drawing a single frame.
    #[arg(long)]
    pub(crate) gpu: bool,
    /// Write a 13-channel 32-bit float linear ACEScg OpenEXR film AOV plate (`R/G/B/A`, `depth.Z`, `normal.X/Y/Z`, `id.R/G/B`, `velocity.X/Y`).
    #[arg(long)]
    pub(crate) aov: bool,
    /// Output PNG or OpenEXR (`.exr`) path.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

#[derive(Debug, clap::Args)]
pub(crate) struct RenderArgs {
    /// `.kerf` document or project directory (defaults to `--dir` or `.`).
    pub(crate) project: Option<PathBuf>,
    /// Sequence id to render; the first sequence when omitted.
    #[arg(long)]
    pub(crate) sequence: Option<String>,
    /// 360p at 15 fps, encoded fast.
    #[arg(long)]
    pub(crate) draft: bool,
    /// `standard`, `review`, `prores_hq`, or `hevc_hdr`.
    #[arg(long, default_value = "standard")]
    pub(crate) preset: String,
    /// Render pass: `picture`, `clay`, `depth`, `relative`, `normals`, `ids`, or `motion`.
    #[arg(long, default_value = "picture")]
    pub(crate) pass: String,
    /// Render only these clip ids as a white-on-black matte.
    #[arg(long)]
    pub(crate) matte: Vec<String>,
    /// Omit audio from the rendered output.
    #[arg(long)]
    pub(crate) no_sound: bool,
    /// Bypass and do not populate disk frame and section caches (for true cold benchmarks).
    #[arg(long)]
    pub(crate) no_cache: bool,
    /// Output video file path.
    #[arg(long)]
    pub(crate) out: PathBuf,
}

#[derive(Debug, clap::Args)]
pub(crate) struct BundleArgs {
    /// `.kerf` document or project directory (defaults to `--dir` or `.`).
    pub(crate) project: Option<PathBuf>,
    /// Output lossless `.kpb` Kerf Pass Bundle path.
    #[arg(long)]
    pub(crate) out: PathBuf,
    /// Sequence id to render; the first sequence when omitted.
    #[arg(long)]
    pub(crate) sequence: Option<String>,
    /// Output dimensions `<W>x<H>` (defaults to sequence size).
    #[arg(long, value_name = "WxH")]
    pub(crate) size: Option<String>,
    /// Frame rate for multi-frame bundle sampling (defaults to sequence rate).
    #[arg(long, value_name = "N")]
    pub(crate) fps: Option<u32>,
    /// Number of frames to pack starting at `0f` (defaults to sequence duration at `--fps`).
    #[arg(long, value_name = "N")]
    pub(crate) frames: Option<usize>,
    /// Sequence timestamp for a 1-frame still bundle (e.g. `0f`, `1.5s`, or anchor).
    #[arg(long, value_name = "TIME")]
    pub(crate) at: Option<String>,
    /// Pack a 1-frame still bundle (at `--at`, or `0f` when omitted).
    #[arg(long)]
    pub(crate) still: bool,
    /// Comma-separated G-buffer passes to pack (default: `clay,depth,normals,ids,motion`).
    #[arg(long, value_name = "csv")]
    pub(crate) passes: Option<String>,
    /// Pack a clean `"bg"` pass when 2D/media layers or environment meshes (`role=shell|plate`) exist alongside 3D clips (default: true; pass `--include-bg=false` to disable).
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        default_value_t = true,
        require_equals = true,
    )]
    pub(crate) include_bg: bool,
    /// Run zero-model PGL(3) clean-plate reconstruction + harmonic PDE fill on `"bg"` and pack foreground erasure `"mask"`.
    #[arg(long)]
    pub(crate) clean_plate: bool,
    /// Optional projected-appearance PNG or video (e.g. from `kerf scene` `op: "vdtm"`) packed as `"projected"` (RGB8).
    #[arg(long, value_name = "PATH")]
    pub(crate) projected: Option<PathBuf>,
    /// Optional epistemic trust PNG or video (continuous `0` = unobserved .. `255` = observed, e.g. from `kerf scene` `op: "vdtm"`/`"project"`) packed as `"trust"` (L8).
    #[arg(long, value_name = "PATH")]
    pub(crate) trust: Option<PathBuf>,
}

#[derive(Debug, clap::Args)]
pub(crate) struct CatalogArgs {
    /// Exact catalog id (e.g. `kernel.fx`, `kernel.transition`, `particles`) or search keyword.
    pub(crate) query: Option<String>,
    /// Filter by kind: `effect`, `transition`, `generator`, `prop`, or `macro`.
    #[arg(long)]
    pub(crate) kind: Option<String>,
    /// Print structured JSON instead of a readable summary.
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Debug, clap::Args)]
pub(crate) struct InspectArgs {
    /// `.kerf` document or project directory (defaults to `--dir` or `.`).
    pub(crate) project: Option<PathBuf>,
    /// Sequence timestamp(s) to inspect: e.g. `18f`, `1.5s`, or comma-separated `18f,70f,112f`.
    #[arg(long, default_value = "0f")]
    pub(crate) at: String,
    /// Sequence id to inspect; the first sequence when omitted.
    #[arg(long)]
    pub(crate) sequence: Option<String>,
}

#[derive(Debug, clap::Args)]
pub(crate) struct EditArgs {
    /// `.kerf` document or project directory (defaults to `--dir` or `.`).
    pub(crate) project: Option<PathBuf>,
    /// Edit script file (supports `let`, `for`, `grid`, `pills` macros), or `-` to read stdin.
    #[arg(long)]
    pub(crate) script: PathBuf,
    /// Validate and print diff without writing `project.kerf` or staging a proposal.
    #[arg(long)]
    pub(crate) dry_run: bool,
    /// Include the macro-expanded canonical script in the JSON output.
    #[arg(long)]
    pub(crate) show_expanded: bool,
    /// Also print the document the script leaves, as the engine reads it (`view`, as
    /// `kerf check --view` gives it), and what the script set (`sets`): each clip it set
    /// something of with the names of what it set and of what it put back to unsaid
    /// (`cleared`), or `whole` for one it put there, and the keyed values it wrote as it
    /// wrote them (`written`).
    #[arg(long)]
    pub(crate) view: bool,
    /// With `--view`: tell each clip's pose keys (`poseKeys`) on the frames of this rate
    /// where a sequence has another, for a program that counts its own frames.
    #[arg(long, requires = "view")]
    pub(crate) view_fps: Option<f64>,
    /// Stage the edit script as a reviewable `kerfd` proposal instead of modifying `project.kerf` directly.
    #[arg(long)]
    pub(crate) propose: bool,
    /// Proposal author name when `--propose` is set (default: `"kerf-cli"`).
    #[arg(long)]
    pub(crate) author: Option<String>,
    /// Existing pending proposal id to revise as its next version when `--propose` is set.
    #[arg(long)]
    pub(crate) revise: Option<String>,
}

#[derive(Debug, clap::Args)]
pub(crate) struct WorldArgs {
    #[command(subcommand)]
    pub(crate) action: WorldAction,
}

#[derive(Debug, clap::Subcommand)]
pub(crate) enum WorldAction {
    /// Track moving-camera SE(3)/SO(3) poses (with automatic cut splitting and cross-shot Sim(3) relocalization) from a standalone video file.
    Track {
        /// Path to a local video file (e.g. `.mp4`, `.mov`).
        video: PathBuf,
        /// Disable automatic scene-cut splitting and track the video as a single shot.
        #[arg(long)]
        no_split_cuts: bool,
        /// Maximum number of frames to sample per solve.
        #[arg(long, value_name = "N")]
        max_frames: Option<usize>,
        /// Fixed vertical field of view in degrees (auto-estimated when omitted).
        #[arg(long, value_name = "DEG")]
        fov: Option<f64>,
        /// Times in seconds, with commas between, to say the camera at as well, or `@` and a file that holds them: the answer's `sampled` has a camera for each, on the shortest way between the two keys around it. Needs `--frame-size`.
        #[arg(
            long,
            value_name = "SECS,...|@FILE",
            allow_hyphen_values = true,
            requires = "frame_size"
        )]
        sample_at: Option<String>,
        /// The size in pixels of the frames the `--sample-at` cameras are for, as `WIDTHxHEIGHT`.
        #[arg(long, value_name = "WxH")]
        frame_size: Option<String>,
    },
    /// Print the compact `< 4 KB` Sovereign 4D World Matrix Sheet (`kerf.world.sheet.v1`), computed from a world's `project.kerf` and the `.glb` files its clips name.
    Sheet {
        /// World directory, or its `.kerf` document.
        world: PathBuf,
    },
    /// Split a video into motion layers: the background as a chain of homographies, each flat thing that moves another way, and the pixels neither accounts for. Writes one raw label map per sampled frame and prints the layers as one line of JSON.
    Segment {
        /// Path to a local video file (e.g. `.mp4`, `.mov`).
        video: PathBuf,
        /// Number of frames to sample, evenly from `--from` to `--to` (3 to 24).
        #[arg(long, value_name = "N", default_value_t = 12)]
        max_frames: usize,
        /// Most layers to find, the background among them (1 to 8).
        #[arg(long, value_name = "L", default_value_t = 3)]
        max_layers: usize,
        /// Width in pixels the frames are read at and the label maps are written at (64 to 1024, and never wider than the video).
        #[arg(long, value_name = "PX", default_value_t = 384)]
        work_width: u32,
        /// Where in the video to start, in seconds (its first frame when omitted).
        #[arg(long, value_name = "SECS")]
        from: Option<f64>,
        /// Where in the video to end, in seconds (its last frame when omitted).
        #[arg(long, value_name = "SECS")]
        to: Option<f64>,
        /// The rate, in frames a second, the answer's `frame_numbers` count the sampled frames at (the video's own when omitted).
        #[arg(long, value_name = "FPS")]
        frame_rate: Option<f64>,
        /// Folder for the label maps `labels_0000.u8`, `labels_0001.u8`, ...: `width*height` bytes each, 0 for the background, 1 and up for further layers, 255 for unassigned. Defaults to `<video name>_segment` under `--dir`, or under the current directory.
        #[arg(long, value_name = "DIR")]
        out_dir: Option<PathBuf>,
        /// Also write each label map as a grayscale PNG to look at.
        #[arg(long)]
        png: bool,
    },
}

#[derive(Debug, clap::Args)]
pub(crate) struct RunArgs {
    /// Python authoring script to execute with the `kerf` SDK on `PYTHONPATH`.
    pub(crate) script: PathBuf,
    /// Explicit Python interpreter override (defaults to `KERF_PYTHON`, workspace venv, then `python3`).
    #[arg(long)]
    pub(crate) python: Option<PathBuf>,
    /// Extra arguments forwarded verbatim to the Python script.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub(crate) args: Vec<String>,
}

pub(crate) fn resolve_document(
    project: Option<&Path>,
    requested_dir: Option<&Path>,
) -> Result<PathBuf> {
    let candidate = project
        .map(Path::to_path_buf)
        .or_else(|| requested_dir.map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let path = if candidate.is_dir() {
        candidate.join("project.kerf")
    } else {
        candidate
    };
    if !path.is_file() {
        bail!("no .kerf document at {}", path.display());
    }
    Ok(std::path::absolute(&path).unwrap_or(path))
}

/// `path` as another program is given it, FFmpeg above all: in full, from the root. FFmpeg
/// reads a name that starts with a word and a colon (`file:`, `pipe:`, `concat:`) as a
/// protocol, and one that starts with `-` as an option, so a file named so is written or read
/// as that file only from the root; and in full it is the very path a script's `kerf` checked
/// ([`crate::acting`]).
pub(crate) fn for_a_program(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

fn project_folder(document: &Path) -> &Path {
    document
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

pub(crate) fn run_frame(args: &FrameArgs, requested_dir: Option<&Path>) -> Result<()> {
    let path = resolve_document(args.project.as_deref(), requested_dir)?;
    let (project, catalog, _) = load_project_document_with_catalog(&path)?;
    if args.aov {
        let report = kerf_engine::render::still::render_exr_aov_acescg(
            &project,
            args.sequence.as_deref(),
            &args.at,
            args.scale,
            &for_a_program(&args.out),
        )?;
        crate::say!("{}", serde_json::to_string(&report)?);
        return Ok(());
    }
    let pass = parse_pass(&args.pass)?;
    let report = render_frame_png_with_catalog(
        &project,
        &catalog,
        &FrameOptions {
            sequence: args.sequence.clone(),
            at: args.at.clone(),
            scale: args.scale,
            captions: args.captions,
            frames: args.frames,
            sheet: args.sheet,
            pass,
            matte: args.matte.clone(),
            gpu: args.gpu,
            out: for_a_program(&args.out),
        },
    )?;
    crate::say!("{}", serde_json::to_string(&report)?);
    Ok(())
}

pub(crate) fn run_render(args: &RenderArgs, requested_dir: Option<&Path>) -> Result<()> {
    let Some(preset) = kerf_engine::render::RenderPreset::parse(&args.preset) else {
        bail!(
            "unknown preset `{}`: use standard, review, prores_hq or hevc_hdr",
            args.preset
        );
    };
    let path = resolve_document(args.project.as_deref(), requested_dir)?;
    let pass = parse_pass(&args.pass)?;
    let (document, catalog, _) = load_project_document_with_catalog(&path)?;
    let out = for_a_program(&args.out);
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let started = std::time::Instant::now();
    let sound = !args.no_sound && pass == kerf_model::Pass::Picture && args.matte.is_empty();
    kerf_engine::render::render_program::<fn(f64)>(
        &document,
        args.sequence.as_deref(),
        None,
        &kerf_engine::render::RenderOptions {
            output: out.to_string_lossy().into_owned(),
            draft: args.draft,
            preset,
            pass,
            matte: args.matte.clone(),
            sound,
            project_dir: Some(project_folder(&path).to_path_buf()),
            catalog: Some(catalog),
            frame_cache: if args.no_cache {
                kerf_engine::render::CacheFolder::Off
            } else {
                kerf_engine::render::CacheFolder::Default
            },
            section_cache: if args.no_cache {
                kerf_engine::render::CacheFolder::Off
            } else {
                kerf_engine::render::CacheFolder::Default
            },
            ..kerf_engine::render::RenderOptions::default()
        },
        None,
    )?;
    crate::say!(
        "{}",
        serde_json::to_string(&json!({
            "out": args.out,
            "pass": pass.name(),
            "seconds": (started.elapsed().as_secs_f64() * 100.0).round() / 100.0,
        }))?
    );
    Ok(())
}

fn parse_size(raw: &str) -> Result<(u32, u32)> {
    let trimmed = raw.trim();
    let Some((w_s, h_s)) = trimmed.split_once('x').or_else(|| trimmed.split_once('X')) else {
        bail!("invalid --size `{raw}`: expected <W>x<H>, e.g. 640x360");
    };
    let w: u32 = w_s
        .trim()
        .parse()
        .map_err(|_| anyhow!("invalid width in --size `{raw}`"))?;
    let h: u32 = h_s
        .trim()
        .parse()
        .map_err(|_| anyhow!("invalid height in --size `{raw}`"))?;
    if w == 0 || h == 0 {
        bail!("--size dimensions must be positive, got `{raw}`");
    }
    Ok((w, h))
}

pub(crate) fn run_bundle(args: &BundleArgs, requested_dir: Option<&Path>) -> Result<()> {
    let path = resolve_document(args.project.as_deref(), requested_dir)?;
    let (project, catalog, _) = load_project_document_with_catalog(&path)?;
    let seq = match args.sequence.as_deref() {
        Some(id) => project
            .sequence(id)
            .ok_or_else(|| anyhow!("sequence `{id}` not found"))?,
        None => project
            .sequences
            .first()
            .ok_or_else(|| anyhow!("project has no sequences"))?,
    };
    let size = match args.size.as_deref() {
        Some(raw) => parse_size(raw)?,
        None => (seq.width, seq.height),
    };
    let fps = match args.fps {
        Some(0) => bail!("--fps must be >= 1"),
        Some(n) => n,
        None => (seq.rate.fps().round() as u32).max(1),
    };
    let frame_count = match args.frames {
        Some(0) => bail!("--frames must be >= 1"),
        Some(n) => n,
        None => ((seq.duration().seconds() * f64::from(fps)).round() as usize).max(1),
    };
    let still_at = match (args.at.as_deref(), args.still) {
        (Some(tok), _) => {
            let t = match kerf_lang::sequence_position(&project, seq, tok) {
                Ok(pos) => pos,
                Err(_) => {
                    let frame_idx = kerf_engine::render::still::parse_at_token(tok, seq.rate)?;
                    seq.rate.time_of(frame_idx)
                }
            };
            Some(t)
        }
        (None, true) => Some(kerf_model::Time::ZERO),
        (None, false) => None,
    };
    let raw_passes = args
        .passes
        .as_deref()
        .unwrap_or("clay,depth,normals,ids,motion");
    let mut pass_specs: Vec<(&'static str, kerf_model::Pass)> = Vec::new();
    for tok in raw_passes
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let pass = parse_pass(tok)?;
        pass_specs.push((pass.name(), pass));
    }
    if pass_specs.is_empty() {
        bail!("--passes cannot be empty");
    }
    let out = for_a_program(&args.out);
    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let proj_dir = project_folder(&path);
    let resolve_extra = |p: &Path| -> PathBuf {
        if p.is_file() || p.is_absolute() {
            p.to_path_buf()
        } else {
            let under_proj = proj_dir.join(p);
            if under_proj.is_file() {
                under_proj
            } else {
                p.to_path_buf()
            }
        }
    };
    let mut owned_extras = Vec::new();
    if let Some(projected) = args.projected.as_deref() {
        let src = resolve_extra(projected);
        owned_extras.push(kerf_engine::load_kpb_extra_pass(
            &src,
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
    if let Some(trust) = args.trust.as_deref() {
        let src = resolve_extra(trust);
        owned_extras.push(kerf_engine::load_kpb_extra_pass(
            &src,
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
    let report = write_multipass_bundle_with_catalog(
        &project,
        &catalog,
        &MultipassBundleSpec {
            sequence: Some(seq.id.as_str()),
            passes: &pass_specs,
            size,
            fps,
            frame_count,
            still_at,
            include_clean_bg: args.include_bg,
            clean_plate: args.clean_plate,
            extra_passes: &extra_passes,
        },
        &out,
    )?;
    let mut payload = json!({
        "out": args.out,
        "sequence": seq.id.as_str(),
        "width": report.width,
        "height": report.height,
        "frames": report.frames,
        "fps": report.fps,
        "passes": report.passes,
        "bytes": report.bytes,
        "elapsed_ms": report.elapsed_ms,
    });
    if let Some(gr) = report.clean_plate_ghost_reduction {
        payload["clean_plate_ghost_reduction"] = json!(gr);
    }
    if let Some(ip) = report.clean_plate_inpainted_fraction {
        payload["clean_plate_inpainted_fraction"] = json!(ip);
    }
    crate::say!("{}", serde_json::to_string(&payload)?);
    Ok(())
}

/// Whether the resolved project folder defines custom project-local font directories
/// (`fonts/` or `.kerf/fonts/`), which `run_check` and `run_inspect` register into the
/// process-global font table.
pub(crate) fn has_project_fonts(project: Option<&Path>, requested_dir: Option<&Path>) -> bool {
    // A document read from the input is as the `project.kerf` of the folder asked for.
    let path = if project == Some(Path::new("-")) {
        requested_dir.unwrap_or(Path::new(".")).join("project.kerf")
    } else if let Ok(path) = resolve_document(project, requested_dir) {
        path
    } else {
        return false;
    };
    let folder = project_folder(&path);
    folder.join("fonts").is_dir() || folder.join(".kerf").join("fonts").is_dir()
}

/// [`document_view`], with what each sequence's 4D world keeps beyond its clips (`world`, as
/// [`kerf_lang::legacy::world_json`] gives it, or null), and each clip's role where it is not a
/// thing in front (`role`). A world of before, kept in the anchor `.glb` its `world_meta` clip
/// names from `folder`, is given as the world it says, and the clip as `legacyAnchor`
/// (`clip`, `file`, and `read`: `lifted`, `missing`, or `unread` with `why`), for a program that
/// writes the world as a document says it now to take the clip away.
fn document_view_in(
    project: &kerf_model::Project,
    catalog: &Catalog,
    text: &str,
    pose_fps: Option<f64>,
    folder: &Path,
) -> Value {
    use kerf_lang::legacy::{is_anchor_id, world_json, Lifted};
    let mut view = document_view(project, catalog, text, pose_fps);
    let has_anchor = project
        .sequences
        .iter()
        .flat_map(|sequence| &sequence.tracks)
        .flat_map(|track| &track.clips)
        .any(|clip| is_anchor_id(clip.id.as_str()));
    let mut lifted = None;
    let mut did = Vec::new();
    if has_anchor {
        let mut project = project.clone();
        did = kerf_engine::analysis::world_sheet::lift_world_anchors(&mut project, folder);
        lifted = Some(project);
    }
    let worlds = lifted.as_ref().unwrap_or(project);
    let Some(said) = view.get_mut("sequences").and_then(Value::as_array_mut) else {
        return view;
    };
    for (index, said) in said.iter_mut().enumerate() {
        let Some(sequence) = project.sequences.get(index) else {
            continue;
        };
        said["world"] = worlds.sequences[index]
            .world
            .as_ref()
            .map_or(Value::Null, world_json);
        let anchor = match did.get(index) {
            Some(Lifted::Lifted { clip, file }) => {
                Some(json!({"clip": clip.as_str(), "file": file, "read": "lifted"}))
            }
            Some(Lifted::Missing { clip, file }) => {
                Some(json!({"clip": clip.as_str(), "file": file, "read": "missing"}))
            }
            Some(Lifted::Unread { clip, file, why }) => {
                Some(json!({"clip": clip.as_str(), "file": file, "read": "unread", "why": why}))
            }
            Some(Lifted::Nothing) | None => None,
        };
        if let Some(anchor) = anchor {
            said["legacyAnchor"] = anchor;
        }
        let roles: std::collections::HashMap<&str, &str> = sequence
            .tracks
            .iter()
            .flat_map(|track| &track.clips)
            .filter(|clip| clip.role != kerf_model::EntityRole::Foreground)
            .map(|clip| (clip.id.as_str(), clip.role.id()))
            .collect();
        if roles.is_empty() {
            continue;
        }
        for clip in said
            .get_mut("tracks")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
            .filter_map(|track| track.get_mut("clips")?.as_array_mut())
            .flatten()
        {
            let role = clip
                .get("id")
                .and_then(Value::as_str)
                .and_then(|id| roles.get(id));
            if let Some(role) = role {
                clip["role"] = json!(role);
            }
        }
    }
    view
}

pub(crate) fn run_check(
    project: Option<&Path>,
    requested_dir: Option<&Path>,
    apply_fixes: bool,
    view: bool,
    view_fps: Option<f64>,
) -> Result<()> {
    // `-` is the document on stdin, for a program that holds one it has not written.
    let piped = project == Some(Path::new("-"));
    if piped && apply_fixes {
        bail!("--fix writes the document back, and one read from stdin has no file");
    }
    let path = if piped {
        // Where the document would be in its folder, in full as a document on disk is named.
        let named = requested_dir.unwrap_or(Path::new(".")).join("project.kerf");
        std::path::absolute(&named).unwrap_or(named)
    } else {
        resolve_document(project, requested_dir)?
    };
    let text = if piped {
        crate::worker::input()
            .map_err(|error| anyhow!("reading the document from stdin: {error}"))?
    } else {
        std::fs::read_to_string(&path)
            .map_err(|error| anyhow!("reading {}: {error}", path.display()))?
    };
    let folder = project_folder(&path);
    let catalog = Catalog::builtin();
    kerf_engine::render::still::install_project_fonts(folder);

    let mut applied_scripts: Vec<String> = Vec::new();
    let mut failed_fixes: Vec<Value> = Vec::new();
    let mut current_text = text;

    if apply_fixes
        && let Ok((proj, errors, warnings)) =
            kerf_lang::parse_document_relaxed(&current_text, catalog)
    {
        let mut all_diags = errors;
        all_diags.extend(warnings);
        let fixes = extract_suggested_scripts(&all_diags);
        if !fixes.is_empty() {
            let mut working = proj;
            let mut changed = false;
            for fix in &fixes {
                let Some(script) = fix.get("script").and_then(Value::as_str) else {
                    continue;
                };
                match kerf_lang::apply_script(&working, catalog, script) {
                    Ok(applied) => {
                        working = applied.project;
                        applied_scripts.push(script.to_owned());
                        changed = true;
                    }
                    Err(diags) => {
                        failed_fixes.push(json!({
                            "script": script,
                            "errors": diags.iter().map(ToString::to_string).collect::<Vec<_>>(),
                        }));
                    }
                }
            }
            if changed {
                let updated = kerf_lang::print_document(
                    &working,
                    catalog,
                    kerf_lang::PrintOptions::default(),
                );
                std::fs::write(&path, &updated)?;
                current_text = updated;
            }
        }
    }

    match kerf_lang::parse_document(&current_text, catalog) {
        Ok(mut parsed) => {
            let kernel_errors = kerf_engine::compose::validate_kernels(&parsed.project);
            if !kernel_errors.is_empty() {
                let formatted: Vec<Value> = kernel_errors
                    .iter()
                    .map(|err| {
                        json!({
                            "code": "kernel.compile",
                            "sequence": err.sequence,
                            "entity": err.entity,
                            "line": Value::Null,
                            "column": Value::Null,
                            "message": err.message,
                        })
                    })
                    .collect();
                let mut out = json!({
                    "ok": false,
                    "path": path,
                    "errors": formatted,
                    "fixes": extract_suggested_scripts(&parsed.warnings),
                    "applied_fixes": applied_scripts,
                });
                if !failed_fixes.is_empty() {
                    out["failed_fixes"] = json!(failed_fixes);
                }
                if view {
                    out["view"] =
                        document_view_in(&parsed.project, catalog, &current_text, view_fps, folder);
                }
                crate::say!("{}", serde_json::to_string(&out)?);
                bail!(
                    "{} validation error(s) in {}",
                    kernel_errors.len(),
                    path.display()
                );
            }
            let fixes = extract_suggested_scripts(&parsed.warnings);
            // As the document writes it: before its paths are made the folder's.
            let read = view.then(|| {
                document_view_in(&parsed.project, catalog, &current_text, view_fps, folder)
            });
            parsed.project.resolve_paths(catalog, folder);
            let missing_media: Vec<Value> = parsed
                .project
                .media
                .iter()
                .filter(|media| media.steps.is_empty() && !Path::new(&media.path).is_file())
                .map(|media| json!({ "id": media.id.as_str(), "path": media.path }))
                .collect();
            let sequences: Vec<Value> = parsed
                .project
                .sequences
                .iter()
                .map(|seq| {
                    let clips: usize = seq.tracks.iter().map(|t| t.clips.len()).sum();
                    json!({
                        "id": seq.id.as_str(),
                        "name": seq.name,
                        "size": format!("{}x{}", seq.width, seq.height),
                        "rate": seq.rate.fps(),
                        "duration_s": (seq.duration().seconds() * 1000.0).round() / 1000.0,
                        "tracks": seq.tracks.len(),
                        "clips": clips,
                        "markers": seq.markers.len(),
                    })
                })
                .collect();
            let mut warnings: Vec<String> =
                parsed.warnings.iter().map(ToString::to_string).collect();
            warnings.extend(kerf_engine::render::still::missing_glyph_warnings(
                &parsed.project,
            ));
            warnings.extend(
                kerf_engine::compose::kernel_scene_warnings(&parsed.project)
                    .into_iter()
                    .map(|warning| warning.message),
            );
            let mut out = json!({
                "ok": true,
                "path": path,
                "project": parsed.project.name,
                "media": parsed.project.media.len(),
                "missing_media": missing_media,
                "sequences": sequences,
                "warnings": warnings,
                "fixes": fixes,
                "applied_fixes": applied_scripts,
            });
            if !failed_fixes.is_empty() {
                out["failed_fixes"] = json!(failed_fixes);
            }
            if let Some(read) = read {
                out["view"] = read;
            }
            crate::say!("{}", serde_json::to_string(&out)?);
            Ok(())
        }
        Err(errors) => {
            let fixes = extract_suggested_scripts(&errors);
            let formatted: Vec<Value> = errors
                .iter()
                .map(|diag| {
                    json!({
                        "code": diag.code,
                        "entity": diag.entity.as_ref().map(kerf_model::Id::as_str),
                        "line": diag.span.map(|span| span.line),
                        "column": diag.span.map(|span| span.column),
                        "message": diag.message,
                    })
                })
                .collect();
            let mut out = json!({
                "ok": false,
                "path": path,
                "errors": formatted,
                "fixes": fixes,
                "applied_fixes": applied_scripts,
            });
            if !failed_fixes.is_empty() {
                out["failed_fixes"] = json!(failed_fixes);
            }
            // A document that is written as one and says what cannot be is still read, for
            // a program that would mend it: what it holds, beside why it is not taken.
            if view
                && let Ok((project, _)) =
                    kerf_lang::parse_document_as_far_as_read(&current_text, catalog)
            {
                out["view"] = document_view_in(&project, catalog, &current_text, view_fps, folder);
            }
            crate::say!("{}", serde_json::to_string(&out)?);
            bail!("{} validation error(s) in {}", errors.len(), path.display());
        }
    }
}

pub(crate) fn run_loudness(
    project: Option<&Path>,
    sequence: Option<&str>,
    requested_dir: Option<&Path>,
) -> Result<()> {
    let path = resolve_document(project, requested_dir)?;
    let (document, _) = load_project_document(&path)?;
    let loudness = kerf_engine::analysis::loudness::measure_program(
        &document,
        sequence,
        project_folder(&path),
        &CancellationToken::new(),
    )?;
    crate::say!("{}", serde_json::to_string(&loudness.to_json())?);
    Ok(())
}

/// The folder of Kerf's cache that keeps what is derived of a file with no project.
const DERIVED_WITH_NO_PROJECT: &str = "derived";

/// `kerf picture <spec.json>`: what the engine makes of one picture, as one line of JSON.
/// `requested` is the project folder named, against which an agent's script has its outputs
/// checked ([`crate::acting::spec_written_where_a_tool_may`]).
pub(crate) fn run_picture(spec: &Path, requested: Option<&Path>) -> Result<()> {
    let raw =
        std::fs::read_to_string(spec).map_err(|e| anyhow!("reading {}: {e}", spec.display()))?;
    let abs = std::path::absolute(spec).unwrap_or_else(|_| spec.to_path_buf());
    let base = abs
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    crate::acting::spec_written_where_a_tool_may(&raw, &base, requested)?;
    let parsed: kerf_engine::analysis::picture::PictureSpec = serde_json::from_str(&raw)
        .map_err(|e| crate::coded(crate::USAGE, format!("parsing PictureSpec JSON: {e}")))?;
    let report = kerf_engine::analysis::picture::run_picture_spec(&parsed, &base)
        .map_err(|e| anyhow!("{e}"))?;
    crate::say!("{}", serde_json::to_string(&report)?);
    Ok(())
}

/// `kerf scene <spec>`: a 3D scene's `.glb`, a procedural texture, a PNG, a multi-frame UV
/// camera projection (`op: "project"`), or a UV-free novel-view VDTM render (`op: "vdtm"`).
/// `requested` is the project folder named, against which an agent's script has its outputs
/// checked ([`crate::acting::spec_written_where_a_tool_may`]).
pub(crate) fn run_scene(spec: &Path, requested: Option<&Path>) -> Result<()> {
    let raw =
        std::fs::read_to_string(spec).map_err(|e| anyhow!("reading {}: {e}", spec.display()))?;
    let abs = std::path::absolute(spec).unwrap_or_else(|_| spec.to_path_buf());
    let base = abs
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    crate::acting::spec_written_where_a_tool_may(&raw, &base, requested)?;
    let parsed: kerf_engine::analysis::scene_glb::SceneRequest = serde_json::from_str(&raw)
        .map_err(|e| crate::coded(crate::USAGE, format!("parsing the scene spec's JSON: {e}")))?;
    kerf_engine::init_unified_backends();
    let said = kerf_engine::analysis::scene_glb::run_scene_request(&parsed, &base)
        .map_err(|e| anyhow!("{e}"))?;
    crate::say!("{said}");
    Ok(())
}

/// `kerf audio <spec>`: run procedural SFX (`sfx_render`) or DAW/music Sound Atlas operations
/// (`scan_plugins`, `render_midi`, `extract_macros`, `probe_fx`, `snap_patch`,
/// `audio_contact_sheet`, `search_atlas`, `refine_search`, `index_atlas`, `list_archetypes`,
/// `search_indexed_atlas`, `render_arrangement`).
pub(crate) fn run_audio(spec: &Path, requested: Option<&Path>) -> Result<()> {
    let raw =
        std::fs::read_to_string(spec).map_err(|e| anyhow!("reading {}: {e}", spec.display()))?;
    let abs = std::path::absolute(spec).unwrap_or_else(|_| spec.to_path_buf());
    let base = abs
        .parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    crate::acting::spec_written_where_a_tool_may(&raw, &base, requested)?;
    let parsed: kerf_engine::audio::AudioStudioRequest = serde_json::from_str(&raw)
        .map_err(|e| crate::coded(crate::USAGE, format!("parsing the audio spec's JSON: {e}")))?;
    let val = kerf_engine::audio::run_studio_request(&parsed, &base).map_err(|e| anyhow!("{e}"))?;
    crate::say!("{}", serde_json::to_string(&val)?);
    Ok(())
}

/// No picture has more frames a second than this: a rate above it is a clock's.
const MOST_FRAMES_A_SECOND: f64 = 1000.0;

/// `kerf index <media>`: what the engine reads of a media file by itself, as one line of JSON.
/// What it makes is kept in the project's cache (`--dir`), or in Kerf's own with no project.
pub(crate) fn run_index(
    media: &Path,
    flash_luma: Option<f64>,
    requested_dir: Option<&Path>,
) -> Result<()> {
    if !media.is_file() {
        return Err(crate::coded(
            "MEDIA_NOT_FOUND",
            format!("{} is no file", media.display()),
        ));
    }
    if flash_luma.is_some_and(|luma| !(0.0..=255.0).contains(&luma)) {
        return Err(crate::coded(crate::USAGE, "--flash-luma is from 0 to 255"));
    }
    // In the project's cache with a project, else in Kerf's own (`kerf cache clean` empties it).
    let cache = match requested_dir {
        Some(directory) if directory.is_dir() => DerivativeCache::new(directory),
        Some(directory) => {
            return Err(crate::coded(
                crate::USAGE,
                format!("--dir {} is no folder", directory.display()),
            ));
        }
        None => DerivativeCache::at(
            kerf_paths::cache_dir()
                .unwrap_or_else(|| std::env::temp_dir().join("kerf"))
                .join(DERIVED_WITH_NO_PROJECT),
        ),
    };
    let media = &for_a_program(media);
    let probe = kerf_engine::info(&media.to_string_lossy())?;
    let index = kerf_engine::media_index(media, &cache, &CancellationToken::new())?;
    let mut said = serde_json::to_value(&index)?;
    // Every list is there to read, an empty one included.
    for list in ["beats", "kicks", "snares"] {
        if said.get(list).is_none() {
            said[list] = serde_json::json!([]);
        }
    }
    said["media"] = serde_json::json!(kerf_paths::canonicalize(media)?);
    said["duration"] = serde_json::json!(probe.duration);
    // A picture that is a cover on a sound file has a clock's rate and no frames a second.
    let rate = probe
        .fps
        .filter(|rate| probe.width.is_some() && *rate > 0.0 && *rate <= MOST_FRAMES_A_SECOND);
    said["rate"] = serde_json::json!(rate);
    if let Some(luma) = flash_luma {
        said["flashes"] = match rate {
            Some(rate) => serde_json::json!(kerf_engine::bright_frames(media, rate, luma)?),
            None => serde_json::json!([]),
        };
    }
    crate::say!("{}", serde_json::to_string(&said)?);
    Ok(())
}

pub(crate) fn run_qc(
    project: Option<&Path>,
    sequence: Option<&str>,
    requested_dir: Option<&Path>,
) -> Result<()> {
    let path = resolve_document(project, requested_dir)?;
    let (document, _) = load_project_document(&path)?;
    let qc = kerf_engine::analysis::qc::picture_qc(
        &document,
        sequence,
        project_folder(&path),
        &CancellationToken::new(),
    )?;
    crate::say!("{}", serde_json::to_string(&qc)?);
    Ok(())
}

pub(crate) fn run_inspect(args: &InspectArgs, requested_dir: Option<&Path>) -> Result<()> {
    let path = resolve_document(args.project.as_deref(), requested_dir)?;
    let (document, catalog, _) = load_project_document_with_catalog(&path)?;
    let seq = match args.sequence.as_deref() {
        Some(id) => document
            .sequence(id)
            .ok_or_else(|| anyhow!("sequence `{id}` not found"))?,
        None => document
            .sequences
            .first()
            .ok_or_else(|| anyhow!("project has no sequences"))?,
    };
    let rate = seq.rate;
    let tokens: Vec<&str> = args
        .at
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        bail!("--at cannot be empty");
    }
    let mut frames = Vec::with_capacity(tokens.len());
    for tok in tokens {
        let time = match kerf_lang::sequence_position(&document, seq, tok) {
            Ok(pos) => pos,
            Err(_) => {
                let frame_idx = kerf_engine::render::still::parse_at_token(tok, rate)?;
                rate.time_of(frame_idx)
            }
        };
        let report = kerf_engine::analysis::shows::inspect_frame_with_catalog(
            &document,
            &catalog,
            Some(seq.id.as_str()),
            time,
        )?;
        frames.push(report);
    }
    if frames.len() == 1 {
        crate::say!("{}", serde_json::to_string_pretty(&frames[0])?);
    } else {
        crate::say!(
            "{}",
            serde_json::to_string_pretty(&json!({ "frames": frames }))?
        );
    }
    Ok(())
}

pub(crate) fn run_edit(
    args: &EditArgs,
    requested_dir: Option<&Path>,
    kerfd: Option<&Path>,
) -> Result<()> {
    if !args.propose && (args.author.is_some() || args.revise.is_some()) {
        bail!("`--author` and `--revise` require `--propose`");
    }
    let path = resolve_document(args.project.as_deref(), requested_dir)?;
    let script_raw = if args.script.as_os_str() == "-" {
        crate::worker::input()?
    } else {
        std::fs::read_to_string(&args.script)
            .map_err(|error| anyhow!("reading {}: {error}", args.script.display()))?
    };
    let folder = project_folder(&path);
    let catalog = Catalog::builtin();

    let (runtime, base_revision, before_text) = if args.propose {
        let canonical_doc = folder.join("project.kerf");
        if path != canonical_doc {
            bail!(
                "`--propose` stages edits against the project's `project.kerf` ({}), not `{}`",
                canonical_doc.display(),
                path.display()
            );
        }
        let runtime = crate::runtime_for(folder, kerfd)?;
        let state = runtime.get_state().map_err(crate::runtime_error)?;
        crate::in_step(&state)?;
        let (revision, document) = runtime.get_document(false).map_err(crate::runtime_error)?;
        (Some(runtime), Some(revision), document)
    } else {
        let text = std::fs::read_to_string(&path)
            .map_err(|error| anyhow!("reading {}: {error}", path.display()))?;
        (None, None, text)
    };

    let parsed = kerf_lang::parse_document(&before_text, catalog).map_err(|errs| {
        anyhow!(
            "parsing {}: {}",
            path.display(),
            errs.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        )
    })?;
    let expanded =
        kerf_lang::expand_script_for(Some(&parsed.project), &script_raw).map_err(|errs| {
            anyhow!(
                "macro expansion failed: {}",
                errs.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            )
        })?;
    let facts = kerf_runtime::CachedFacts::new(folder);
    let applied =
        kerf_lang::apply_script_expanded_with(&parsed.project, catalog, &facts, &expanded)
            .map_err(|errs| {
                anyhow!(
                    "edit script failed: {}",
                    errs.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("; ")
                )
            })?;
    let after_text = kerf_lang::print_document(
        &applied.project,
        catalog,
        kerf_lang::PrintOptions::default(),
    );
    let post_warnings: Vec<String> = kerf_model::validate(&applied.project, catalog)
        .into_iter()
        .filter(|d| d.severity == kerf_model::Severity::Warning)
        .map(|d| d.to_string())
        .collect();
    let diff = kerf_lang::diff_text(&before_text, &after_text);
    let input_lines = script_raw
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
        .count();
    let expanded_lines = expanded.lines().filter(|l| !l.trim().is_empty()).count();

    let mut payload = if let (Some(runtime), Some(base_revision)) = (runtime, base_revision) {
        if args.dry_run {
            json!({
                "ok": true,
                "mode": "proposal_dry_run",
                "path": path,
                "dry_run": true,
                "baseRevision": base_revision,
                "ops": applied.ops.len(),
                "input_lines": input_lines,
                "expanded_lines": expanded_lines,
                "warnings": post_warnings,
                "diff": diff,
            })
        } else {
            // Where an agent's script runs this, what it stages is that agent's, in its
            // session: the agent revises and decides it with `tx`, and it revises only the
            // agent's own. One named by an author of its own (the Python SDK's) is an agent's
            // of that name, which the person decides. What the person stages at their own
            // command line, naming none, is theirs.
            let agent = crate::acting()?;
            let by = agent.as_ref().and_then(|agent| agent.session.clone());
            let author = match (agent, args.author.as_deref()) {
                (Some(agent), _) => agent,
                (None, Some(name)) => kerf_tools::client_author(Some(name)),
                (None, None) => kerf_runtime::Author {
                    role: Some("CLI".to_owned()),
                    ..kerf_runtime::Author::new(kerf_runtime::AuthorKind::Person, "kerf-cli")
                },
            };
            let staged = runtime
                .stage_proposal_writing_by(
                    &crate::operation_key("cli-edit"),
                    base_revision,
                    &expanded,
                    Some(&script_raw),
                    &author,
                    args.revise.as_deref(),
                    &[],
                    by.as_deref(),
                )
                .map_err(crate::runtime_error)?;
            let entry = staged
                .proposals
                .first()
                .ok_or_else(|| anyhow!("kerfd did not return the staged proposal"))?;
            json!({
                "ok": true,
                "mode": "proposal",
                "status": kerf_providers::status::AWAITING_REVIEW,
                "path": path,
                "dry_run": false,
                "proposalId": entry.proposal_id,
                "version": entry.version,
                "supersedes": entry.supersedes,
                "author": entry.author.name,
                "baseRevision": entry.base_revision,
                "ops": applied.ops.len(),
                "input_lines": input_lines,
                "expanded_lines": expanded_lines,
                "warnings": post_warnings,
                "diff": entry.document_diff,
            })
        }
    } else {
        if !args.dry_run {
            std::fs::write(&path, &after_text)?;
        }
        json!({
            "ok": true,
            "mode": "direct",
            "path": path,
            "dry_run": args.dry_run,
            "ops": applied.ops.len(),
            "input_lines": input_lines,
            "expanded_lines": expanded_lines,
            "warnings": post_warnings,
            "diff": diff,
        })
    };
    if args.show_expanded {
        payload["expanded"] = json!(expanded);
    }
    if args.view {
        payload["view"] = document_view_in(
            &applied.project,
            catalog,
            &after_text,
            args.view_fps,
            folder,
        );
        payload["sets"] = json!(script_sets(&applied, &expanded));
    }
    crate::say!("{}", serde_json::to_string_pretty(&payload)?);
    Ok(())
}

pub(crate) fn run_world(args: &WorldArgs, requested_dir: Option<&Path>) -> Result<()> {
    match &args.action {
        WorldAction::Track {
            video,
            no_split_cuts,
            max_frames,
            fov,
            sample_at,
            frame_size,
        } => {
            let aspect = match frame_size {
                Some(size) => {
                    let (w, h) = parse_size(size).map_err(|_| {
                        crate::coded(crate::USAGE, "--frame-size is WIDTHxHEIGHT, in pixels")
                    })?;
                    Some(f64::from(w) / f64::from(h))
                }
                None => None,
            };
            let sample_at: Option<Vec<f64>> = match sample_at {
                None => None,
                Some(asked) => {
                    let listed = match asked.strip_prefix('@') {
                        Some(file) => std::fs::read_to_string(file)
                            .map_err(|e| anyhow!("reading {file}: {e}"))?,
                        None => asked.clone(),
                    };
                    let times: Option<Vec<f64>> = listed
                        .split(|c: char| c == ',' || c.is_whitespace())
                        .filter(|word| !word.is_empty())
                        .map(|word| word.parse::<f64>().ok().filter(|t| t.is_finite()))
                        .collect();
                    Some(times.ok_or_else(|| {
                        crate::coded(
                            crate::USAGE,
                            "--sample-at is times in seconds, with commas between",
                        )
                    })?)
                }
            };
            if let Some(deg) = fov
                && (!deg.is_finite() || !(1.0..=170.0).contains(deg))
            {
                bail!("--fov must be between 1 and 170 degrees, got {deg}");
            }
            let resolved = if video.is_absolute() {
                video.clone()
            } else if let Some(dir) = requested_dir {
                let under_dir = dir.join(video);
                if under_dir.is_file() || !video.is_file() {
                    under_dir
                } else {
                    video.clone()
                }
            } else {
                video.clone()
            };
            let result = kerf_engine::analysis::camera_track::track_video_file_cameras(
                &for_a_program(&resolved),
                !*no_split_cuts,
                *max_frames,
                *fov,
            )
            .map_err(|e| anyhow!("{e}"))?;
            let mut said = serde_json::to_value(&result)?;
            if let (Some(times), Some(aspect)) = (&sample_at, aspect) {
                said["sampled"] = serde_json::to_value(
                    kerf_engine::analysis::world_frames::sample_track(&result, times, aspect),
                )?;
            }
            crate::say!("{}", serde_json::to_string(&said)?);
            Ok(())
        }
        WorldAction::Sheet { world } => {
            let resolved = if world.is_absolute() {
                world.clone()
            } else if let Some(dir) = requested_dir {
                dir.join(world)
            } else {
                world.clone()
            };
            let sheet = kerf_engine::analysis::world_sheet::sheet_at(&resolved)?;
            crate::say!("{}", serde_json::to_string(&sheet)?);
            Ok(())
        }
        WorldAction::Segment {
            video,
            max_frames,
            max_layers,
            work_width,
            from,
            to,
            frame_rate,
            out_dir,
            png,
        } => {
            // In full, so the video and the label maps are named from the root to FFmpeg.
            let base_dir = for_a_program(
                &requested_dir
                    .map(Path::to_path_buf)
                    .or_else(|| std::env::current_dir().ok())
                    .unwrap_or_else(|| PathBuf::from(".")),
            );
            // As `world track` reads its video: under `--dir`, unless it is only found from here.
            let video_path = match requested_dir {
                Some(dir)
                    if video.is_relative() && !dir.join(video).is_file() && video.is_file() =>
                {
                    std::path::absolute(video).unwrap_or_else(|_| video.clone())
                }
                _ => video.clone(),
            };
            let spec = kerf_engine::analysis::world_segment::WorldSegmentSpec {
                video_path,
                max_frames: *max_frames,
                max_layers: *max_layers,
                work_width: *work_width,
                from: *from,
                to: *to,
                frame_rate: *frame_rate,
                out_dir: out_dir.clone(),
                png: *png,
            };
            let report =
                kerf_engine::analysis::world_segment::segment_video_layers(&spec, &base_dir)
                    .map_err(|e| anyhow!("{e}"))?;
            crate::say!("{}", serde_json::to_string(&report)?);
            Ok(())
        }
    }
}

pub(crate) fn run_python(
    args: &RunArgs,
    requested_dir: Option<&Path>,
    kerfd: Option<&Path>,
) -> Result<()> {
    if !args.script.is_file() {
        bail!("python script not found: {}", args.script.display());
    }
    let mut cmd = kerf_tools::script::python_command(
        &for_a_program(&args.script),
        &args.args,
        args.python.as_deref(),
        requested_dir,
        kerfd,
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "`kerf run` executes the user's Python authoring script directly in the foreground terminal with inherited stdio and Ctrl-C"
    )]
    let status = cmd
        .status()
        .map_err(|e| anyhow!("launching `{}`: {e}", cmd.get_program().to_string_lossy()))?;
    if !status.success() {
        bail!("script `{}` exited with {status}", args.script.display());
    }
    Ok(())
}

pub(crate) fn run_catalog(args: &CatalogArgs) -> Result<()> {
    let catalog = Catalog::builtin();
    let kind_filter = match args.kind.as_deref().map(str::to_ascii_lowercase).as_deref() {
        None => None,
        Some("effect") => Some("effect"),
        Some("transition") => Some("transition"),
        Some("generator") => Some("generator"),
        Some("prop" | "property") => Some("prop"),
        Some("macro" | "macros") => Some("macro"),
        Some(other) => {
            bail!(
                "unknown --kind `{other}`: expected effect, transition, generator, prop, or macro"
            )
        }
    };
    let needle = args.query.as_deref().map(str::to_ascii_lowercase);

    if kind_filter == Some("macro") {
        let matched: Vec<_> = CATALOG_MACROS
            .iter()
            .copied()
            .filter(|(n, s, d)| {
                needle.as_ref().is_none_or(|q| {
                    n.contains(q.as_str())
                        || s.to_ascii_lowercase().contains(q)
                        || d.to_ascii_lowercase().contains(q)
                })
            })
            .collect();
        if args.json {
            crate::say!(
                "{}",
                serde_json::to_string_pretty(
                    &matched
                        .iter()
                        .map(|(n, s, d)| json!({"name": n, "syntax": s, "doc": d}))
                        .collect::<Vec<_>>()
                )?
            );
        } else {
            for (n, s, d) in matched {
                crate::say!("{n:10} {s}\n           {d}");
            }
        }
        return Ok(());
    }

    if kind_filter == Some("prop") {
        let props: Vec<(&str, &ParamDef)> = catalog
            .props(Domain::Video)
            .iter()
            .map(|p| ("video", p))
            .chain(catalog.props(Domain::Audio).iter().map(|p| ("audio", p)))
            .filter(|(_, p)| {
                needle.as_ref().is_none_or(|q| {
                    p.name.to_ascii_lowercase().contains(q)
                        || p.doc.to_ascii_lowercase().contains(q)
                })
            })
            .collect();
        if args.json {
            let entries: Vec<Value> = props
                .iter()
                .map(|(domain, p)| param_json(p, Some(domain)))
                .collect();
            crate::say!("{}", serde_json::to_string_pretty(&entries)?);
        } else {
            for (domain, p) in props {
                crate::say!("{domain:5} {:18} {}", p.name, describe_param(p));
            }
        }
        return Ok(());
    }

    let exact_id = args
        .query
        .as_deref()
        .map(|q| q.split('@').next().unwrap_or(q));
    if let Some(id) = exact_id
        && let Some(def) = catalog.fx(id)
        && kind_filter.is_none_or(|k| k == def.kind.name())
    {
        if args.json {
            crate::say!("{}", serde_json::to_string_pretty(&fx_json(def, true))?);
        } else {
            print_fx_detail(def);
        }
        return Ok(());
    }

    let matches: Vec<&FxDef> = catalog
        .all()
        .filter(|fx| kind_filter.is_none_or(|k| k == fx.kind.name()))
        .filter(|fx| {
            needle.as_ref().is_none_or(|q| {
                fx.id.as_str().to_ascii_lowercase().contains(q)
                    || fx.category.to_ascii_lowercase().contains(q)
                    || fx.doc.to_ascii_lowercase().contains(q)
            })
        })
        .collect();

    if args.json {
        let detailed = matches.len() <= 8;
        let entries: Vec<Value> = matches.iter().map(|fx| fx_json(fx, detailed)).collect();
        crate::say!("{}", serde_json::to_string_pretty(&entries)?);
    } else if matches.len() == 1 {
        print_fx_detail(matches[0]);
    } else {
        for fx in &matches {
            crate::say!(
                "{:10} {:30} {:18} {}",
                fx.kind.name(),
                format!("{}@{}", fx.id, fx.version),
                fx.category,
                fx.doc
            );
        }
        if matches.is_empty() {
            crate::say!("no catalog entries matched");
        }
    }
    Ok(())
}

fn print_fx_detail(def: &FxDef) {
    let kind_word = match def.kind {
        FxKind::Effect => "effect",
        FxKind::Transition => "transition",
        FxKind::Generator => "generator",
    };
    crate::say!("{}@{} ({kind_word}, {})", def.id, def.version, def.category);
    if !def.doc.is_empty() {
        crate::say!("  {}", def.doc);
    }
    for p in &def.params {
        crate::say!("  {:24} {}", p.name, describe_param(p));
    }
}

pub(crate) fn run_cache_clean() -> Result<()> {
    let Some(root) = kerf_paths::cache_dir() else {
        crate::say!(
            "{}",
            serde_json::to_string(&json!({
                "cache_dir": null,
                "removed_files": 0,
                "removed_bytes": 0,
            }))?
        );
        return Ok(());
    };
    let mut removed_files = 0u64;
    let mut removed_bytes = 0u64;
    for sub in ["frames", "sections", DERIVED_WITH_NO_PROJECT] {
        let dir = root.join(sub);
        if !dir.exists() {
            continue;
        }
        let mut stack = vec![dir.clone()];
        let mut dirs_post = Vec::new();
        while let Some(cur) = stack.pop() {
            dirs_post.push(cur.clone());
            if let Ok(rd) = std::fs::read_dir(&cur) {
                for entry in rd.flatten() {
                    let path = entry.path();
                    if let Ok(meta) = entry.metadata() {
                        if meta.is_dir() {
                            stack.push(path);
                        } else if std::fs::remove_file(&path).is_ok() {
                            removed_files += 1;
                            removed_bytes += meta.len();
                        }
                    }
                }
            }
        }
        // Best-effort prune empty directories bottom-up so concurrent renderers writing new
        // cache entries never fail `kerf cache clean` with `Directory not empty`.
        for d in dirs_post.into_iter().rev() {
            let _ = std::fs::remove_dir(&d);
        }
    }
    crate::say!(
        "{}",
        serde_json::to_string(&json!({
            "cache_dir": root,
            "removed_files": removed_files,
            "removed_bytes": removed_bytes,
        }))?
    );
    Ok(())
}
