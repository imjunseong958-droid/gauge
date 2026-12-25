//! Native Gauge launcher and terminal entry point.
//!
//! `gauge` opens the native editor by default: on the project `--dir` names,
//! or, without one, on its project launcher. `--terminal` keeps the
//! project-scoped terminal agent available for scripts and interactive
//! shells. `gauge new` makes a project folder and `gauge sync` shares a
//! project's edits through Git. `gauge load` takes a `project.gauge` changed
//! outside Gauge as the project, and `gauge proposals`, `gauge accept` and
//! `gauge reject` answer what an agent proposed, so a project is worked on
//! from a terminal with no editor open. `gauge export` writes a sequence as a
//! timeline file another editor opens, and says what the file leaves out.
//! `gauge posterior` packs and verifies offline Posterior v2 (`.gpb2`) files.

mod acting;
mod agent;
mod direct;
mod editor;
mod files;
mod kernel_contract;
mod llm;
mod making;
mod media;
mod posterior;
mod proposals;
mod sharing;
mod worker;

use agent::{finish_renders, print_skills, run_prompt, run_repl};
use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, Subcommand};
use editor::{editor_project, run_gui};
use files::{export_format, run_export, run_preset};
use gauge_collab::scaffold::{GitHubRepository, NewProject, Template};
use gauge_mcp::inbound;
use gauge_providers::{AgentSession, AgentSessionOptions};
use gauge_runtime::{ProjectionStatus, RuntimeClient};
use gauge_tools::{docs::add_agents_pointer, load_project_skills, GaugeMcpRouter};
use llm::resolve_llm;
use making::{run_carry, run_make, run_shots, run_takes};
use media::import_media;
use proposals::{run_answer, run_load, run_proposals, Answer};
use sharing::{run_new, run_sync};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// The terminal agent's tools and `gauge make` draw their frames in this process: `mimalloc`
// in the workspace's Cargo.toml says what that asks of an allocator.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// The version of what `gauge`'s commands take and print for a program to read: their names
/// and flags, and the JSON they write (`check --view`, `edit`, `inspect`, `world
/// track`, `world segment`, `world sheet`, `index`, `picture`, `scene`, `look`).
///
/// It goes up when what is already there changes its meaning: a command or flag renamed or
/// taken away, a field of that JSON renamed, retyped or taken away. Adding a command, a
/// flag or a field does not move it. The Python SDK names the one it was written against
/// and refuses a `gauge` of another, rather than misread it.
const CLI_CONTRACT: u32 = 3;

/// What this `gauge` has, each by a name: a program that relies on one looks for it here, where
/// the contract's version, which additions do not move, cannot tell it. A name is never taken
/// back within a contract's version. Version 2 took back what made a world out of a video
/// (`world-build`, `world-observe`, `world-frames`, `world-build-sizes`, `world-cage`): Gauge
/// authors its scenes and measures its references, and makes no 3D of footage. Version 3 took back
/// the `bundle` command: `posterior pack` writes a sequence's passes.
const FEATURES: [&str; 16] = [
    // `--errors json`: a failure as one last line of stderr, with its code.
    "errors-json",
    // `--json` on `proposals`, `accept` and `reject`.
    "proposals-json",
    // `gauge index <media>`: a media file's cuts, sound and beats, as JSON.
    "index",
    // `gauge picture <spec>`: a picture's foreground, and pictures, depths and masks resized and
    // cropped.
    "picture",
    // `gauge scene <spec>`: a scene's `.glb` and its textures made by the engine.
    "scene",
    // `gauge worker`: commands asked for a line at a time and answered by one process.
    "worker",
    // `gauge check --view`: a clip's keyed parameters as the document writes them
    // (`written`), and the view of a document that is refused for what it says.
    "view-written",
    // `gauge edit --view`: the document a script leaves as the engine reads it, and what
    // the script set of each clip.
    "edit-view",
    // `gauge scene` with `op: "png"`: a picture's raw bytes written as a PNG.
    "scene-png",
    // `gauge check --view` with `lines`: each line's words as the lexer takes them.
    "view-lines",
    // `gauge check --view` with `poseKeys`: a clip's pose numbers keyed frame by frame, on
    // the frames of `--view-fps` where a sequence has another rate.
    "view-pose-keys",
    // `gauge look [json|-]`: read-only bridge to Gauge's built-in `look` analyzers and Rust
    // solvers (`scopes`, `shows`, `matchGrade`, `matchSensor`, `direct`, `fit`, `trackCamera`,
    // `flicker`, `cuts`, `sync`, `world`, ...).
    "look",
    // `gauge scene` with `op: "project"`: multi-frame camera projection onto an authored mesh's
    // UV atlas with continuous precision, residual, pullback metric, trust, sheaf exposure
    // harmonization, optional Rank-2 specular separation, and optional preview hole fill.
    "scene-project",
    // `gauge scene` with `op: "vdtm"` (UV-free render-time multi-view camera projection) and
    // optional `shadow_albedo` / `displacement` diagnostics on `op: "project"`.
    "scene-vdtm",
    // A sequence's `world` block and a clip's `role=` in a document and a script, and in
    // `gauge check --view` and `gauge edit --view` each sequence's `world`, a clip's `role`, and
    // the anchor clip of a world of before (`legacyAnchor`), read as the world it says.
    "world-block",
    // `gauge observe [json|-]` and `gauge tx <json|->`: the project read as an agent's `observe`
    // reads it, and one `TransactionEnvelope` submitted as its `tx` takes it, each answered as
    // that tool answers; as the agent a script acts for, where one does.
    "tx-observe",
];

/// What `gauge contract` prints.
fn contract() -> serde_json::Value {
    use gauge_engine::analysis::world_sheet;
    serde_json::json!({
        "gauge": env!("CARGO_PKG_VERSION"),
        "cli": CLI_CONTRACT,
        "ipc": gauge_protocol::RequestEnvelope::PROTOCOL_VERSION,
        "mcp": gauge_tools::docs::MCP_PROTOCOL_VERSION,
        "generation": gauge_generate::api::REQUEST_VERSION,
        "posterior": gauge_generate::api::posterior::POSTERIOR_VERSION,
        "oracles": {
            "physics": gauge_engine::physics_accelerator_manifest(),
            "optical": gauge_engine::optical_residual_manifest(),
            "defaultGeodeGmdl": gauge_engine::resolve_default_geode_gmdl(),
            "defaultGlintGmdl": gauge_engine::resolve_default_glint_gmdl(),
        },
        "schemas": [
            world_sheet::ANCHOR_SCHEMA,
            world_sheet::SCHEMA,
        ],
        "features": FEATURES,
    })
}

#[derive(Debug, Parser)]
#[command(
    name = "gauge",
    version,
    about = "GAUGE native editor and terminal agent"
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
    /// Local media file to import before opening the editor/session.
    media: Option<String>,

    /// LLM API key. Prefer the provider-specific environment variable.
    #[arg(short = 'k', long = "key")]
    key: Option<String>,

    /// anthropic or openai.
    #[arg(long)]
    provider: Option<String>,

    /// Provider model id.
    #[arg(long)]
    model: Option<String>,

    /// OpenAI transport: chat or responses.
    #[arg(long = "api-mode")]
    api_mode: Option<String>,

    /// Reasoning effort: OpenAI Responses reasoning, or Anthropic effort.
    #[arg(long = "reasoning-effort")]
    reasoning_effort: Option<String>,

    /// OpenAI-compatible API root.
    #[arg(long = "base-url")]
    base_url: Option<String>,

    /// Project directory owned by gauged. Defaults to GAUGE_PROJECT_DIR, then
    /// the current directory; without either, the editor opens its project
    /// launcher.
    #[arg(long, global = true)]
    dir: Option<PathBuf>,

    /// Explicit gauged sidecar path.
    #[arg(long, global = true)]
    gauged: Option<PathBuf>,

    /// How a failure is said on stderr: `text` for a person, or `json` for a program, which
    /// then reads one last line, `{"error": {"code", "message"}}`, and decides by the code.
    #[arg(long, global = true, value_enum, default_value_t)]
    errors: ErrorFormat,

    /// Execute one instruction and exit.
    #[arg(short = 'p', long = "prompt")]
    prompt: Option<String>,

    /// Use the terminal agent instead of opening the native editor.
    #[arg(long)]
    terminal: bool,

    /// List loaded skills and exit.
    #[arg(long)]
    skills: bool,

    /// List native and configured inbound MCP tools and exit.
    #[arg(long)]
    mcp: bool,

    /// Generate the project-local agent documentation bundle and exit.
    #[arg(long = "generate-docs")]
    generate_docs: bool,

    /// Explicitly append a pointer to the generated docs in AGENTS.md.
    #[arg(long = "add-agents-pointer")]
    add_agents_pointer: bool,

    /// Attach configured inbound MCP servers through mcp_search/mcp_call.
    #[arg(long = "mcp-tools")]
    mcp_tools: bool,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Save, inspect, share and apply portable editing patterns. No API key needed.
    Preset {
        #[command(subcommand)]
        action: PresetAction,
    },
    /// Make a project folder, optionally shared through Git or GitHub.
    New(NewArgs),
    /// Commit local edits, merge what collaborators pushed, and push.
    Sync {
        /// Commit message for local edits; described from the edits when absent.
        #[arg(short = 'm', long)]
        message: Option<String>,
    },
    /// Make a take of a media by running the steps under its line in the document.
    Make {
        /// The media's id, as its line in the document names it.
        media: String,
        /// Run the steps without asking first.
        #[arg(long)]
        yes: bool,
        /// Make this many takes, one after another, each with its seeds one on from the
        /// last: several of the same shot to choose among.
        #[arg(long, value_name = "N", default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=16))]
        rolls: u32,
    },
    /// List the takes a media's steps have made, or have the media be another of them.
    Takes {
        /// The media's id, as its line in the document names it.
        media: String,
        /// The take the media is to be, by its number.
        #[arg(long = "use", value_name = "TAKE")]
        choose: Option<u32>,
    },
    /// List every media its steps make: its take, its cast, and whether it wants making.
    Shots,
    /// Carry a media's recipe file into the document: its steps are written under the
    /// media's line, where an edit changes them, and its takes stay as they are.
    Carry {
        /// The media to carry, by their ids.
        media: Vec<String>,
        /// Every media that names a recipe file.
        #[arg(long)]
        all: bool,
        /// Carry them without asking first.
        #[arg(long)]
        yes: bool,
    },
    /// Take `project.gauge` as it is on disk, changed by hand or by another program, as the project.
    Load {
        /// Load it without asking first.
        #[arg(long)]
        yes: bool,
    },
    /// List the proposals waiting for an answer, or show what one would change.
    Proposals {
        /// A waiting proposal's id.
        proposal: Option<String>,
        /// Print JSON: `{"revision", "proposals": [...]}`, or `{"revision", "proposal"}` for
        /// the one named, each proposal as gauged holds it.
        #[arg(long)]
        json: bool,
    },
    /// Accept a proposal: the one waiting, or the one named. The project becomes what it proposed.
    Accept {
        /// The proposal's id, where more than one waits.
        proposal: Option<String>,
        /// Accept it without asking first.
        #[arg(long)]
        yes: bool,
        /// Print JSON, `{"accepted", "revision"}`, and accept without asking, as `--yes`.
        #[arg(long)]
        json: bool,
    },
    /// Reject a proposal: the one waiting, or the one named. The project stays as it is.
    Reject {
        /// The proposal's id, where more than one waits.
        proposal: Option<String>,
        /// Print JSON: `{"rejected", "revision"}`.
        #[arg(long)]
        json: bool,
    },
    /// Write a sequence as a timeline file another editor opens, and list what the file
    /// does not carry: .otio for DaVinci Resolve and Premiere Pro, .fcpxml for Final Cut
    /// Pro and DaVinci Resolve. No Python or daemon needed.
    Export {
        /// Output file (`.otio`/`.fcpxml`), or `.gauge` document/directory when `--out` is given.
        target: Option<PathBuf>,
        /// Output `.otio` or `.fcpxml` file path (allows passing a `.gauge` project path positionally).
        #[arg(long)]
        out: Option<PathBuf>,
        /// otio or fcpxml, for a file whose extension does not say.
        #[arg(long)]
        format: Option<String>,
        /// The sequence to write, by its id; the first when absent.
        #[arg(long)]
        sequence: Option<String>,
    },
    /// Draw a single frame (or G-buffer pass: clay, depth, normals, ids, motion) directly to PNG. No daemon needed.
    Frame(direct::FrameArgs),
    /// Render a sequence (or G-buffer pass) directly to a video file. No daemon needed.
    Render(direct::RenderArgs),
    /// Parse and validate a `.gauge` document without starting gauged, printing structured JSON.
    Check {
        /// `.gauge` document or project directory (defaults to `--dir` or `.`), or `-` for a
        /// document on stdin, read as the `project.gauge` of `--dir`.
        project: Option<PathBuf>,
        /// Automatically apply safe deterministic fixes (e.g., degenerate pattern units) and re-check.
        #[arg(long)]
        fix: bool,
        /// Also print the document as the engine reads it (`view`): every sequence's tracks
        /// and clips with their times in seconds and frames and their parameters' values
        /// and keyframes (and the keyframes as they are written), the media and the retired
        /// ids. A document that is refused for what it says, not for how it is written, is
        /// read too, beside its errors. `-` as the document reads it from stdin, with `--dir`
        /// as its project folder.
        #[arg(long)]
        view: bool,
        /// With `--view`: tell each clip's pose keys (`poseKeys`) on the frames of this rate
        /// where a sequence has another, for a program that counts its own frames.
        #[arg(long, requires = "view")]
        view_fps: Option<f64>,
    },
    /// Inspect screen-space bounding boxes, off-frame clipping, headroom, and text-face collisions at `--at` (JSON, no daemon needed).
    Inspect(direct::InspectArgs),
    /// Apply an edit script (supporting `let`, `for`, `grid`, `pills` macros) directly to a `.gauge` document. No daemon needed.
    Edit(direct::EditArgs),
    /// Measure a sequence's EBU R128 loudness directly without starting gauged.
    Loudness {
        /// `.gauge` document or project directory (defaults to `--dir` or `.`).
        project: Option<PathBuf>,
        /// Sequence id to measure; the first sequence when omitted.
        #[arg(long)]
        sequence: Option<String>,
    },
    /// Read a media file, as one line of JSON: where its picture cuts, where its sound pauses, its loudest moments, the onsets of its sound, its tempo and beats, and with `--flash-luma` the frames that are bright all over. No project or daemon needed.
    Index {
        /// The media file.
        media: PathBuf,
        /// Also list the frames whose mean grey, of 255, is this or more.
        #[arg(long, value_name = "0-255")]
        flash_luma: Option<f64>,
    },
    /// Work on one picture as a JSON spec asks, by its `op`: `mask` (what is not the border's colour), `resize` (a picture, depth or mask at another size) or `crop` (what a mask covers, fitted in a square). Pictures are raw bytes in files the spec names; paths are from the spec's folder. No project or daemon needed.
    Picture {
        /// The JSON spec.
        spec: PathBuf,
    },
    /// Make what a 3D scene script asks for, as a JSON spec says by its `op`: `build` (a `.glb` of its nodes, shapes, meshes, materials, textures, skins and animations, in the order they were added), `texture` (a PNG of wood, concrete, a checkerboard, stripes, water or a gradient), `png` (a picture's raw RGB bytes as a PNG), `project` (multi-frame camera projection onto an authored mesh's UV atlas with continuous precision, residual, pullback metric, trust and optional Rank-2 specular/hole fill, BVH shadow/albedo separation and tangential displacement diagnostics) or `vdtm` (UV-free render-time novel-view multi-view camera projection via BVH + Unstructured Lumigraph Rendering). Paths are from the spec's folder. No project or daemon needed.
    Scene {
        /// The JSON spec.
        spec: PathBuf,
    },
    /// Run a 5-Atom physical acoustics or sound-physics op from a JSON spec (`render_atomic`, `render_vocal`, `render_bowed`, `analyze_wav`). Paths are from the spec's folder. No project or daemon needed.
    Audio {
        /// The JSON spec.
        spec: PathBuf,
    },
    /// Run broadcast Picture QC (gamut, luma levels, flashing, black frames) without starting gauged.
    Qc {
        /// `.gauge` document or project directory (defaults to `--dir` or `.`).
        project: Option<PathBuf>,
        /// Sequence id to check; the first sequence when omitted.
        #[arg(long)]
        sequence: Option<String>,
    },
    /// Search or inspect built-in effects, transitions, generators, and clip properties.
    Catalog(direct::CatalogArgs),
    /// Run the built-in `look` analyzers and Rust solvers (`scopes`, `shows`, `matchGrade`, `matchSensor`, `trackCamera`, `direct`, `fit`, `flicker`, `cuts`, `sync`, `world`, ...) and print structured JSON.
    Look {
        /// JSON object of `look` arguments, `-` to read JSON from stdin, or omit for `{}`.
        query: Option<String>,
        /// Keep inline base64 PNG `imageBase64` fields in the JSON output (omitted by default).
        #[arg(long)]
        images: bool,
    },
    /// Read the project as an agent's `observe` tool reads it, and print its answer as JSON:
    /// what it is now, frames, measures or the catalog. Where an agent's script runs it, it
    /// reads as that agent.
    Observe {
        /// JSON object of `observe` arguments, `-` to read JSON from stdin, or omit for
        /// `{"op": "state"}`.
        query: Option<String>,
        /// Keep inline base64 PNG `imageBase64` fields in the JSON output (omitted by default).
        #[arg(long)]
        images: bool,
    },
    /// Submit one transaction, a `TransactionEnvelope` as an agent's `tx` tool takes it
    /// (`baseRevision`, `mode`, `ops`, `attachments`, `verify`), and print its answer as JSON.
    /// Where an agent's script runs it, it is that agent's: staged as its proposal, and
    /// decided only as its own `tx` would decide it.
    Tx {
        /// The envelope as JSON, or `-` to read it from stdin.
        envelope: String,
    },
    /// Measure a reference video and read an authored world: camera tracking (`track`), motion layers (`segment`), and a world's matrix sheet (`sheet`).
    World(direct::WorldArgs),
    /// Execute a standard Python authoring script with the `gpy` SDK (`sdk/python/gpy`, alias `gauge`) on `PYTHONPATH`.
    Run(direct::RunArgs),
    /// Print, as one line of JSON, what this `gauge` speaks: its version, the version of
    /// what its commands print (`cli`), gauged's protocol (`ipc`), MCP's (`mcp`), the
    /// request a model is handed (`generation`), the Posterior v2 protocol it
    /// asks render models through (`posterior`), the schemas its world files name, and by
    /// name the `features` a program may look for.
    /// What a script or an SDK checks before relying on it.
    Contract {
        #[command(subcommand)]
        part: Option<ContractPart>,
    },
    /// Run a persistent NDJSON local IPC worker over one project router (`--dir <proj> [--stdio | --socket <path>]`) to keep Phase 3 caches warm across calls, or legacy stdio CLI dispatch when invoked without project flags.
    Worker(worker::WorkerArgs),
    /// Inspect or clear Gauge's disk frame and section render caches.
    Cache {
        #[command(subcommand)]
        action: CacheAction,
    },
    /// Offline Posterior v2 (`.gpb2`) container tools: print the contract, pack frames or a
    /// multi-project dataset into `.gpb2`, and inspect/verify `.gpb2` files.
    Posterior {
        #[command(subcommand)]
        action: posterior::PosteriorAction,
    },
}

#[derive(Debug, Subcommand)]
enum ContractPart {
    /// Print the programmable kernel surface as the engine's catalog says it: the operators
    /// of `kernel.fx`, the parameters of `kernel.fx` and `kernel.transition`, and every
    /// standard-library kernel with its kind, the effect and `op` that run it, and its
    /// defaults.
    Kernel {
        /// Print the Python module the SDK builds `gpy.kernel` from
        /// (`sdk/python/gpy/_kernel_catalog.py`) instead of JSON.
        #[arg(long)]
        python: bool,
        /// Write it to this file, as UTF-8 with one newline at the end, instead of printing
        /// it: what a shell's redirection writes is not the same everywhere.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum CacheAction {
    /// Remove cached rendered frames and encoded sections from Gauge's cache directory.
    Clean,
}

#[derive(Debug, clap::Args)]
struct NewArgs {
    /// Project name; the folder is named after it.
    name: String,
    /// Folder to make the project folder in.
    #[arg(long, default_value = ".")]
    location: PathBuf,
    /// 1080×1920 (9:16) instead of 1920×1080 (16:9).
    #[arg(long, conflicts_with = "square")]
    vertical: bool,
    /// 1080×1080 (1:1) instead of 1920×1080 (16:9).
    #[arg(long)]
    square: bool,
    /// Frames per second: 23.976, 24, 25, 29.97, 30 (the default), or 60.
    #[arg(long)]
    rate: Option<String>,
    /// Make the project a Git repository with a first commit.
    #[arg(long)]
    git: bool,
    /// Publish the repository to this remote (implies --git).
    #[arg(long, conflicts_with = "github")]
    remote: Option<String>,
    /// Create a private GitHub repository with gh and publish to it (implies --git).
    #[arg(long)]
    github: bool,
    /// Make the GitHub repository public.
    #[arg(long, requires = "github")]
    public: bool,
}

impl NewArgs {
    /// The project these arguments describe, made at an absolute location.
    fn project(&self) -> Result<NewProject> {
        let template = if self.vertical {
            Template::Vertical
        } else if self.square {
            Template::Square
        } else {
            Template::Standard
        };
        Ok(NewProject {
            name: self.name.clone(),
            location: std::path::absolute(&self.location).context("resolve --location")?,
            template,
            rate: self.rate.clone(),
            git: self.git,
            remote: self.remote.clone(),
            github: self.github.then_some(GitHubRepository {
                name: None,
                private: !self.public,
            }),
        })
    }
}

#[derive(Debug, Subcommand)]
enum PresetAction {
    /// List presets in presets/, .gauge/presets, and the project folder.
    List,
    /// Save the accepted sequence to a new .gpreset file.
    Save {
        file: String,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        sequence: Option<String>,
    },
    /// Inspect the pattern, minimum source lengths, text slots, and the media it makes from steps.
    Show { file: String },
    /// Stage a proposal replacing a sequence; accept it with `gauge accept` or in the editor.
    Apply {
        file: String,
        /// SLOT=MEDIA or SLOT=MEDIA@FROM (e.g. slot1=m2@1.5s). A media the preset makes takes none.
        #[arg(long = "bind")]
        bindings: Vec<String>,
        /// TEMPLATE_CLIP=TEXT; quote values containing spaces.
        #[arg(long = "text")]
        texts: Vec<String>,
        /// NAME=VALUE parameter override for `.gpreset` v2 (`param <name>: ...`).
        #[arg(long = "param")]
        params: Vec<String>,
        /// SLOT of music: move the markers over its clips to its beats.
        #[arg(long = "beats")]
        beats: Vec<String>,
        #[arg(long)]
        sequence: Option<String>,
    },
}

fn main() {
    gauge_runtime::crash::install("gauge");
    gauge_runtime::logging::to_stderr();
    gauge_engine::process::sidecar::forward_termination_signals();
    gauge_engine::init_unified_backends();
    let ran = run();
    // A making or an agent's tool that drew in this process may have had the GPU brought up
    // on a thread of its own.
    gauge_engine::render::settle_gpu("gauge");
    if let Err(error) = ran {
        match ERRORS.get().copied().unwrap_or_default() {
            ErrorFormat::Text => eprintln!("gauge: {error:#}"),
            ErrorFormat::Json => eprintln!("{}", error_json(&error)),
        }
        std::process::exit(1);
    }
}

/// Whether the command line asks for failures as JSON, read before the line itself is: a
/// line that does not read is a failure too, and is said as it asks.
fn asks_for_json_errors(words: &[std::ffi::OsString]) -> bool {
    let words: Vec<&str> = words.iter().filter_map(|word| word.to_str()).collect();
    words.contains(&"--errors=json")
        || words
            .windows(2)
            .any(|pair| pair[0] == "--errors" && pair[1] == "json")
}

fn run() -> Result<()> {
    let args = match Args::try_parse() {
        Ok(args) => args,
        Err(unread) => {
            let words: Vec<_> = env::args_os().collect();
            // `--help` and `--version` are no failure, and are printed as they are.
            if unread.use_stderr() && asks_for_json_errors(&words) {
                eprintln!(
                    "{}",
                    serde_json::json!({ "error": { "code": USAGE, "message": unread.to_string() } })
                );
                std::process::exit(2);
            }
            unread.exit();
        }
    };
    let _ = ERRORS.set(args.errors);
    let requested = requested_project(&args, env::var_os("GAUGE_PROJECT_DIR"));
    // Where an agent's script runs this, only what that agent may.
    acting::may_run(&args, requested.as_deref())?;
    let current = || PathBuf::from(".");

    match &args.command {
        Some(Command::New(new)) => return run_new(new),
        Some(Command::Sync { message }) => {
            let directory = requested.unwrap_or_else(current);
            let directory = gauge_paths::canonicalize(&directory)
                .with_context(|| format!("no project at {}", directory.display()))?;
            return run_sync(&directory, args.gauged.as_deref(), message.as_deref());
        }
        Some(Command::Make { media, yes, rolls }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_make(&directory, args.gauged.as_deref(), media, *yes, *rolls);
        }
        Some(Command::Takes { media, choose }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_takes(&directory, args.gauged.as_deref(), media, *choose);
        }
        Some(Command::Shots) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_shots(&directory, args.gauged.as_deref());
        }
        Some(Command::Carry { media, all, yes }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_carry(&directory, args.gauged.as_deref(), media, *all, *yes);
        }
        Some(Command::Load { yes }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_load(&directory, args.gauged.as_deref(), *yes);
        }
        Some(Command::Proposals { proposal, json }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_proposals(
                &directory,
                args.gauged.as_deref(),
                proposal.as_deref(),
                *json,
            );
        }
        Some(Command::Accept {
            proposal,
            yes,
            json,
        }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            let answer = if *yes || *json {
                Answer::Accept
            } else {
                Answer::AcceptAsked
            };
            return run_answer(
                &directory,
                args.gauged.as_deref(),
                proposal.as_deref(),
                answer,
                *json,
            );
        }
        Some(Command::Reject { proposal, json }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_answer(
                &directory,
                args.gauged.as_deref(),
                proposal.as_deref(),
                Answer::Reject,
                *json,
            );
        }
        Some(Command::Preset { action }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_preset(action, &directory, args.gauged.as_deref());
        }
        Some(Command::Export {
            target,
            out,
            format,
            sequence,
        }) => {
            let (project_arg, file): (Option<&Path>, &Path) = match (target.as_deref(), out.as_deref()) {
                (proj, Some(out_file)) => (proj, out_file),
                (Some(out_file), None) => (None, out_file),
                (None, None) => bail!("export requires an output file (`gauge export out.otio` or `gauge export project.gauge --out out.otio`)"),
            };
            let format = export_format(file, format.as_deref())?;
            let directory = if project_arg.is_some() {
                requested.unwrap_or_else(current)
            } else {
                resolve_directory(&requested.unwrap_or_else(current))?
            };
            return run_export(
                project_arg,
                &directory,
                args.gauged.as_deref(),
                file,
                format,
                sequence.as_deref(),
            );
        }
        Some(Command::Frame(frame)) => return direct::run_frame(frame, requested.as_deref()),
        Some(Command::Render(render)) => return direct::run_render(render, requested.as_deref()),
        Some(Command::Check {
            project,
            fix,
            view,
            view_fps,
        }) => {
            return direct::run_check(
                project.as_deref(),
                requested.as_deref(),
                *fix,
                *view,
                *view_fps,
            );
        }
        Some(Command::Inspect(inspect)) => {
            return direct::run_inspect(inspect, requested.as_deref());
        }
        Some(Command::Edit(edit)) => {
            return direct::run_edit(edit, requested.as_deref(), args.gauged.as_deref());
        }
        Some(Command::Loudness { project, sequence }) => {
            return direct::run_loudness(
                project.as_deref(),
                sequence.as_deref(),
                requested.as_deref(),
            );
        }
        Some(Command::Index { media, flash_luma }) => {
            return direct::run_index(media, *flash_luma, requested.as_deref());
        }
        Some(Command::Picture { spec }) => return direct::run_picture(spec, requested.as_deref()),
        Some(Command::Scene { spec }) => return direct::run_scene(spec, requested.as_deref()),
        Some(Command::Audio { spec }) => return direct::run_audio(spec, requested.as_deref()),
        Some(Command::Qc { project, sequence }) => {
            return direct::run_qc(
                project.as_deref(),
                sequence.as_deref(),
                requested.as_deref(),
            );
        }
        Some(Command::Catalog(catalog)) => return direct::run_catalog(catalog),
        Some(Command::Look { query, images }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_tool(
                "look",
                &directory,
                args.gauged.as_deref(),
                query.as_deref().unwrap_or("{}"),
                *images,
            );
        }
        Some(Command::Observe { query, images }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_tool(
                "observe",
                &directory,
                args.gauged.as_deref(),
                query.as_deref().unwrap_or(r#"{"op": "state"}"#),
                *images,
            );
        }
        Some(Command::Tx { envelope }) => {
            let directory = resolve_directory(&requested.unwrap_or_else(current))?;
            return run_tool("tx", &directory, args.gauged.as_deref(), envelope, false);
        }
        Some(Command::World(world)) => return direct::run_world(world, requested.as_deref()),
        Some(Command::Run(run_args)) => {
            return direct::run_python(run_args, requested.as_deref(), args.gauged.as_deref())
        }
        Some(Command::Cache {
            action: CacheAction::Clean,
        }) => return direct::run_cache_clean(),
        Some(Command::Contract { part }) => {
            match part {
                None => crate::say!("{}", contract()),
                Some(ContractPart::Kernel { python, out }) => {
                    let said = if *python {
                        kernel_contract::python()
                    } else {
                        kernel_contract::contract().to_string()
                    };
                    match out {
                        Some(path) => std::fs::write(path, format!("{said}\n"))
                            .with_context(|| format!("cannot write {}", path.display()))?,
                        None => crate::say!("{said}"),
                    }
                }
            }
            return Ok(());
        }
        Some(Command::Worker(worker_args)) => {
            gauge_engine::init_unified_backends();
            worker::register_cli_exec_handler();
            if worker_args.stdio || worker_args.socket.is_some() || args.dir.is_some() {
                let directory = resolve_directory(&requested.unwrap_or_else(current))?;
                let router = open_router(&directory, args.gauged.as_deref())?.held();
                let served = match worker_args.socket.as_deref() {
                    Some(socket) => gauge_tools::worker::serve_socket(
                        &router,
                        socket,
                        gauge_tools::worker::WorkerConfig::standalone(),
                    ),
                    None => worker::serve_stdio_with_cli(
                        &router,
                        gauge_tools::worker::WorkerConfig::standalone(),
                    )
                    .map_err(|error| error.to_string()),
                };
                router.finish_renders(true);
                router.finish_makings(true);
                return served.map_err(|error| anyhow!(error));
            }
            return worker::run();
        }
        Some(Command::Posterior { action }) => return posterior::run(action),
        None => {}
    }

    if !uses_terminal(&args) {
        let directory = editor_project(&args, requested)
            .map(|directory| resolve_directory(&directory))
            .transpose()?;
        return run_gui(&args, directory.as_deref());
    }

    let directory = resolve_directory(&requested.unwrap_or_else(current))?;
    let skills = load_project_skills(&directory)?;

    if args.skills {
        print_skills(&skills);
        return Ok(());
    }

    if args.generate_docs || args.add_agents_pointer {
        let router = open_router(&directory, args.gauged.as_deref())?;
        let generated = router
            .generate_agent_docs()
            .map_err(|error| anyhow!(error))?;
        println!(
            "generated {} agent doc(s) at {} (revision {})",
            generated.files.len(),
            generated.directory.display(),
            generated.revision
        );
        if args.add_agents_pointer {
            let path = add_agents_pointer(&directory).map_err(|error| anyhow!(error))?;
            println!("ensured generated-docs pointer at {}", path.display());
        }
        return Ok(());
    }

    let inbound_mcp_enabled = inbound::enabled(args.mcp_tools);
    if args.mcp {
        let router = open_router(&directory, args.gauged.as_deref())?;
        let inbound = inbound::InboundMcpRegistry::connect(&directory, |line| eprintln!("{line}"))
            .map_err(|error| anyhow!(error))?;
        let inbound_servers = inbound.describe();
        if !inbound_servers.is_empty() {
            println!("configured inbound:");
        }
        for server in &inbound_servers {
            println!("{}:", server.server);
            if server.tools.is_empty() {
                println!("  (no tools)");
            }
            for tool in &server.tools {
                println!(
                    "  mcp_{}_{}{}",
                    server.server,
                    tool.name,
                    tool.description
                        .as_deref()
                        .map(|description| format!(" · {description}"))
                        .unwrap_or_default()
                );
            }
        }
        if inbound_servers.is_empty() {
            println!("no configured inbound MCP tools");
        }
        println!("native:");
        for tool in router.list_tools() {
            println!("{}\t{}", tool.name, tool.description);
        }
        return Ok(());
    }

    if let Some(media) = args.media.as_deref() {
        let path = import_media(&directory, args.gauged.as_deref(), media)?;
        println!("imported {}", path.display());
    }

    let router = agent_router(&directory, args.gauged.as_deref())?;
    let llm = resolve_llm(&args)?;
    if llm.api_key.is_none() {
        // The media is in the project: with no instruction to carry out, that is done.
        if args.media.is_some() && args.prompt.is_none() {
            eprintln!(
                "no agent session started: no API key configured; set ANTHROPIC_API_KEY or OPENAI_API_KEY, or pass --key"
            );
            return Ok(());
        }
        if args.prompt.is_some() || args.terminal || inbound_mcp_enabled {
            bail!("no API key configured; set ANTHROPIC_API_KEY or OPENAI_API_KEY, or pass --key");
        }
        print_snapshot(router.runtime(), "session ready");
        return Ok(());
    }

    // The agent holds gauged for the whole session.
    let router = router.held();
    // Keep a local worker IPC endpoint open so sandboxed `python` tool runs reuse this process's
    // warm Phase 3 caches across turns instead of spawning a fresh worker per script.
    let _worker = match router.start_worker_server() {
        Ok(handle) => Some(handle),
        Err(error) => {
            eprintln!("gauge agent: worker IPC endpoint unavailable: {error}");
            None
        }
    };
    let mut tools = router.agent_tools();
    inbound::add_agent_tools(&mut tools, &directory, args.mcp_tools, |line| {
        eprintln!("{line}")
    })
    .map_err(|error| anyhow!(error))?;
    gauge_providers::web::add_web_tools(
        &mut tools,
        gauge_providers::web::WebOptions {
            provider: llm.provider,
            api_mode: llm.api_mode,
            api_key: llm.api_key.clone(),
            base_url: llm.base_url.clone(),
            model: llm.model.clone(),
        },
    );
    let mut session = AgentSession::new(AgentSessionOptions {
        provider: llm.provider,
        api_mode: llm.api_mode,
        reasoning_effort: llm.reasoning_effort,
        api_key: llm.api_key,
        base_url: llm.base_url,
        model: llm.model,
        system_prompt: Some(router.agent_system_prompt()),
        tools,
        context: Some(router.agent_context()),
        ..AgentSessionOptions::default()
    });

    let result = match args.prompt.as_deref() {
        Some(prompt) => run_prompt(&mut session, prompt).map(|text| {
            if !text.is_empty() {
                println!("\n{text}");
            }
        }),
        None => run_repl(&mut session, &directory),
    };
    finish_renders(&router);
    result
}

/// The project `--dir` names, else the one `GAUGE_PROJECT_DIR` (`environment`)
/// names.
fn requested_project(args: &Args, environment: Option<OsString>) -> Option<PathBuf> {
    args.dir.clone().or_else(|| {
        environment
            .filter(|directory| !directory.is_empty())
            .map(PathBuf::from)
    })
}

/// `directory` as an absolute path, made first when it does not exist.
fn resolve_directory(directory: &Path) -> Result<PathBuf> {
    gauge_paths::canonicalize(directory)
        .or_else(|_| {
            fs::create_dir_all(directory)?;
            gauge_paths::canonicalize(directory)
        })
        .context("resolve project directory")
}

// Optional MCP configuration belongs to the agent, not the UI selection.
fn uses_terminal(args: &Args) -> bool {
    args.command.is_some()
        || args.terminal
        || args.prompt.is_some()
        || args.skills
        || args.mcp
        || args.generate_docs
        || args.add_agents_pointer
        || args.mcp_tools
}

/// Whether the person at the terminal says yes to `question`; no where
/// there is no terminal to ask.
fn confirmed(question: &str) -> bool {
    use std::io::{BufRead, IsTerminal, Write};
    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        return false;
    }
    print!("{question} [y/N] ");
    // Should the question not show, the answer is still read.
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    stdin.lock().read_line(&mut answer).is_ok()
        && matches!(answer.trim(), "y" | "Y" | "yes" | "Yes")
}

/// A connection to the project's gauged, started if it is not running.
fn runtime_for(directory: &Path, gauged: Option<&Path>) -> Result<RuntimeClient> {
    let gauged = gauge_paths::find_gauged_or_default(gauged);
    Ok(RuntimeClient::connect_or_spawn(directory, Some(&gauged))
        .map_err(runtime_error)?
        .with_request_timeout(Duration::from_secs(60)))
}

/// Refuse to go on while `project.gauge` is not what Gauge has: Gauge reads its own state, not
/// the file, and writes nothing to the document until one of the two is chosen. Said before
/// anything runs, so a making is not paid for and then lost.
pub(crate) fn in_step(state: &gauge_runtime::StateSnapshot) -> Result<()> {
    if state.projection_status == ProjectionStatus::Diverged {
        return Err(coded(
            gauge_runtime::ErrorCode::ProjectionDiverged,
            "project.gauge was changed outside Gauge, so the project Gauge has is not the one the file says; `gauge load` takes the file as the project (the editor's Load from Disk), and Keep Editor Version there puts back what Gauge has",
        ));
    }
    Ok(())
}

/// The agent this run of `gauge` acts as, where an agent's script started it
/// ([`gauge_tools::ACTING_AS`]); none where the person did.
pub(crate) fn acting() -> Result<Option<gauge_runtime::Author>> {
    gauge_tools::acting_as().map_err(|error| coded(USAGE, error))
}

/// The router of the person's own commands: what it stages is theirs, and it decides any
/// proposal, as they do in the editor. Where an agent's script runs `gauge`, it is that
/// agent's ([`acting`]), and decides only what the agent's own tools would.
fn open_router(directory: &Path, gauged: Option<&Path>) -> Result<GaugeMcpRouter> {
    let gauged = gauge_paths::find_gauged(gauged);
    let router =
        GaugeMcpRouter::new(directory, gauged.as_deref()).map_err(|error| anyhow!(error))?;
    match acting()? {
        Some(agent) => router.act_as(agent),
        None => router.set_author(gauge_runtime::Author {
            role: Some("CLI".to_owned()),
            ..gauge_runtime::Author::new(gauge_runtime::AuthorKind::Person, "gauge-cli")
        }),
    }
    Ok(router)
}

/// The router of the agent a terminal session runs (`gauge --prompt`, the REPL): Gauge's own
/// agent in a session of its own, never the person, so it decides only its own proposals and
/// steps, as the editor's built-in agent does.
fn agent_router(directory: &Path, gauged: Option<&Path>) -> Result<GaugeMcpRouter> {
    let gauged = gauge_paths::find_gauged(gauged);
    GaugeMcpRouter::new(directory, gauged.as_deref()).map_err(|error| anyhow!(error))
}

/// `gauge look`, `gauge observe` and `gauge tx`: the agent tool `tool` asked `said` (JSON, or `-`
/// for stdin, `{}` where stdin is empty) through [`open_router`], so that where an agent's
/// script runs it, it is that agent's call with that agent's gates; its answer printed as JSON.
fn run_tool(
    tool: &str,
    directory: &Path,
    gauged: Option<&Path>,
    said: &str,
    include_images: bool,
) -> Result<()> {
    let raw = match said {
        "-" => {
            let mut buf = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)
                .with_context(|| format!("reading `gauge {tool}` JSON from stdin"))?;
            if buf.trim().is_empty() {
                "{}".to_owned()
            } else {
                buf
            }
        }
        text => text.to_owned(),
    };
    let arguments: serde_json::Value = serde_json::from_str(&raw).map_err(|err| {
        coded(
            USAGE,
            format!("`gauge {tool}` query is not valid JSON: {err}"),
        )
    })?;
    if !arguments.is_object() {
        return Err(coded(
            USAGE,
            format!("`gauge {tool}` expects a JSON object"),
        ));
    }
    let router = open_router(directory, gauged)?;
    let mut response = router.call(tool, arguments);
    if response["ok"] != true {
        let code = response["error"]["code"].as_str().unwrap_or("LOOK_ERROR");
        let message = response["error"]["message"]
            .as_str()
            .unwrap_or("the tool failed");
        if let Some(details) = response["error"].get("details")
            && let Some(rc_val) = details.get("runtimeCode")
            && let Ok(runtime_code) =
                serde_json::from_value::<gauge_runtime::ErrorCode>(rc_val.clone())
        {
            return Err(runtime_error(gauge_runtime::RuntimeError {
                code: runtime_code,
                message: message.to_owned(),
                expected_revision: details.get("expectedRevision").and_then(|v| v.as_u64()),
                actual_revision: details.get("actualRevision").and_then(|v| v.as_u64()),
            }));
        }
        return Err(coded(code, format!("{code}: {message}")));
    }
    let mut result = response["result"].take();
    if !include_images {
        fn omit_images(value: &mut serde_json::Value) {
            match value {
                serde_json::Value::Object(fields) => {
                    fields.remove("imageBase64");
                    fields.remove("audioBase64");
                    for v in fields.values_mut() {
                        omit_images(v);
                    }
                }
                serde_json::Value::Array(values) => {
                    for v in values {
                        omit_images(v);
                    }
                }
                _ => {}
            }
        }
        omit_images(&mut result);
    }
    crate::say!("{}", serde_json::to_string(&result)?);
    Ok(())
}

/// The checkout this `gauge` was built in, whose `target` holds the gauged and the editor
/// built with it: the folder that holds the workspace, two above this crate (`apps/gauge`).
fn checkout() -> Option<&'static Path> {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2)
}

fn binary_name(name: &str) -> String {
    gauge_paths::binary_name(name)
}

fn print_snapshot(runtime: &RuntimeClient, label: &str) {
    match runtime.get_state() {
        Ok(snapshot) => println!(
            "{label}: revision {}, duration {:.1}s, {} media",
            snapshot.revision,
            snapshot.duration,
            snapshot.timeline["sources"].as_array().map_or(0, Vec::len)
        ),
        Err(error) => eprintln!("{label}: {}: {}", error.code, error.message),
    }
}

/// A refusal of gauged's, kept as what it is under the words it is said in: `--errors json`
/// gives its code for a program to decide by, where the message is for a person.
#[derive(Debug)]
struct Refused(gauge_runtime::RuntimeError);

impl std::fmt::Display for Refused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.0.code, self.0.message)
    }
}

impl std::error::Error for Refused {}

fn runtime_error(error: gauge_runtime::RuntimeError) -> anyhow::Error {
    anyhow::Error::new(Refused(error))
}

/// A failure this program says in words of its own, with the code it is told by under
/// them: what gauged would have called it, or a tool's own name for it.
#[derive(Debug)]
struct Coded {
    code: String,
    said: String,
}

impl std::fmt::Display for Coded {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.said)
    }
}

impl std::error::Error for Coded {}

/// `said`, as a failure of `code`.
pub(crate) fn coded(code: impl std::fmt::Display, said: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(Coded {
        code: code.to_string(),
        said: said.into(),
    })
}

/// How a failure is said on stderr.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
enum ErrorFormat {
    /// `gauge: ` and the words, for a person.
    #[default]
    Text,
    /// One line of JSON, last on stderr: `{"error": {"code", "message"}}`, with
    /// `unreachable: true` where gauged could not be started or reached, and
    /// `expectedRevision` and `actualRevision` where gauged gave them.
    Json,
}

/// The code of a failure that is no refusal of gauged's.
const FAILED: &str = "FAILED";
/// The code of an invalid CLI argument or spec input.
pub(crate) const USAGE: &str = "USAGE";

/// A failure as `--errors json` writes it. `code` is gauged's own where the failure is a
/// refusal of gauged's or of reaching it (`IPC_CONNECT_ERROR`, `REVISION_CONFLICT`, ...),
/// a tool's own where a tool refused (`INVALID_PRESET`, ...), `USAGE` for a command line
/// that does not read, and `FAILED` for every other.
fn error_json(error: &anyhow::Error) -> serde_json::Value {
    let refused = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<Refused>());
    let coded = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<Coded>());
    let code = match (refused, coded) {
        (Some(refused), _) => refused.0.code.to_string(),
        (None, Some(coded)) => coded.code.clone(),
        (None, None) => FAILED.to_owned(),
    };
    // The words without the code they open with, which has a field of its own.
    let message = format!("{error:#}").replacen(&format!("{code}: "), "", 1);
    let mut said = serde_json::json!({ "code": code, "message": message });
    if let Some(Refused(refused)) = refused {
        if refused.is_transport() {
            said["unreachable"] = true.into();
        }
        if let Some(expected) = refused.expected_revision {
            said["expectedRevision"] = expected.into();
        }
        if let Some(actual) = refused.actual_revision {
            said["actualRevision"] = actual.into();
        }
    }
    serde_json::json!({ "error": said })
}

/// How this run says a failure, once its arguments are read.
static ERRORS: std::sync::OnceLock<ErrorFormat> = std::sync::OnceLock::new();

fn operation_key(kind: &str) -> String {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("cli-{kind}-{}-{timestamp}", std::process::id())
}

#[cfg(test)]
mod tests {
    use super::{checkout, in_step};
    use serde_json::json;

    /// `gauge` looks in the checkout it was built in for the gauged and the editor built
    /// with it (`target/debug`, `target/release`): that is the folder that holds the
    /// workspace, not one of the folders the crates are sorted into.
    #[test]
    fn the_checkout_is_the_folder_that_holds_the_workspace() {
        let checkout = checkout().expect("this crate is two folders into its checkout");
        assert!(
            checkout.join("rust-toolchain.toml").is_file(),
            "{}",
            checkout.display()
        );
        assert!(checkout.join("apps/gauge/Cargo.toml").is_file());
    }

    /// A snapshot at `revision` whose proposals are `proposals`, newest first as gauged lists
    /// them: each an id, its status, and the revision it was made for.
    fn snapshot(
        revision: u64,
        status: &str,
        proposals: &[(&str, &str, u64)],
    ) -> gauge_runtime::StateSnapshot {
        serde_json::from_value(json!({
            "document": "gauge 1\n",
            "timeline": {},
            "revision": revision,
            "canUndo": false,
            "canRedo": false,
            "duration": 0.0,
            "pendingProposal": null,
            "projectionStatus": status,
            "proposals": proposals.iter().map(|(id, status, base)| json!({
                "proposalId": id,
                "status": status,
                "freshness": "current",
                "baseRevision": base,
                "script": "set c1 opacity=0.5\n",
                "source": "",
                "documentDiff": "--- before\n+++ after\n+      set opacity=0.5\n",
                "author": {"kind": "agent", "name": "Claude"},
                "version": 2,
                "staged": "2026-11-11T15:12:56Z",
            })).collect::<Vec<_>>(),
        }))
        .expect("a snapshot as gauged sends one")
    }

    #[test]
    fn nothing_is_made_or_answered_while_the_file_is_not_what_gauge_has() {
        assert!(in_step(&snapshot(1, "current", &[])).is_ok());
        let refused = in_step(&snapshot(1, "diverged", &[]))
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains("`gauge load` takes the file as the project"),
            "{refused}"
        );
    }
}
