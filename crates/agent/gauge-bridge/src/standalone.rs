//! What the editor calls without a bridge, all synchronous: about and updates, the FFmpeg
//! gauged runs, Gauge's tools served over MCP, termination signals, crash reports, the system
//! keychain, the project launcher and the command registry.

use crate::registry;
use crate::tasks::{PresetCheck, ProjectInfo};
use crate::{secrets, tasks, Command, SERVE_MCP};
pub use gauge_cloud::updates::{
    CheckOutcome, DownloadProgress, DownloadedUpdate, InstallKind, ReleaseAsset, UpdateCheck,
    UpdateRelease,
};
pub use gauge_runtime::crash::Report as CrashReport;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

// ---- about ---------------------------------------------------------------------

/// Where Gauge's source and releases are.
pub const REPOSITORY: &str = "https://github.com/imjunseong958-droid/gauge";

/// What Help > About Gauge shows: Gauge's name, version and license, and where its source is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct About {
    pub name: &'static str,
    pub version: &'static str,
    pub license: &'static str,
    pub repository: &'static str,
}

/// What Help > About Gauge shows.
pub fn about() -> About {
    About {
        name: "GAUGE",
        version: env!("CARGO_PKG_VERSION"),
        license: env!("CARGO_PKG_LICENSE"),
        repository: REPOSITORY,
    }
}

/// Whether a newer Gauge is released on GitHub, or why GitHub could not be asked
/// (`GAUGE_UPDATE_CHECK=off` asks nothing). It asks the network and may block for up to
/// 10 s, so call it off the UI thread.
pub fn update_check() -> Result<UpdateCheck, String> {
    gauge_cloud::updates::check()
}

/// Conditional release check with optional `If-None-Match` ETag, returning release assets.
pub fn update_check_with_etag(etag: Option<&str>) -> Result<CheckOutcome, String> {
    gauge_cloud::updates::check_with_etag(etag)
}

/// How this running copy of Gauge is installed.
pub fn update_install_kind() -> InstallKind {
    gauge_cloud::updates::detect_install_kind()
}

/// Whether this release has a verified self-update package for `install`.
pub fn update_can_self_update(release: &UpdateRelease, install: &InstallKind) -> bool {
    gauge_cloud::updates::can_self_update(release, install)
}

/// Download the release package matching `install` into Gauge's cache and verify its SHA-256.
pub fn update_download_and_verify(
    release: &UpdateRelease,
    install: &InstallKind,
    on_progress: impl FnMut(DownloadProgress),
) -> Result<DownloadedUpdate, String> {
    gauge_cloud::updates::download_and_verify(release, install, on_progress)
}

/// Stage the verified download and spawn the platform swapper/relauncher.
pub fn update_stage_and_install(
    downloaded: &DownloadedUpdate,
    relaunch_project: Option<&Path>,
) -> Result<(), String> {
    gauge_cloud::updates::stage_and_install(downloaded, relaunch_project)
}

// ---- FFmpeg -----------------------------------------------------------------------

/// The FFmpeg Gauge runs, as gauged finds it (`gauge_engine::process::ffmpeg::resolve_ffmpeg_bin`): the
/// first that runs of `GAUGE_FFMPEG`, the one beside the program (where each package puts it,
/// the macOS app's Contents/MacOS among them), Homebrew's ffmpeg-full, then `ffmpeg` on the
/// PATH; `ffmpeg` when none runs, to say so as it fails. Found once, by running each with
/// `-version`, so call it off the UI thread the first time.
pub fn ffmpeg_bin() -> &'static str {
    gauge_engine::process::ffmpeg::resolve_ffmpeg_bin()
}

// ---- Gauge's tools, served by the editor ------------------------------------------

/// Serve Gauge's tools over MCP on stdin and stdout, as `gauge-mcp` does, when `args` (the
/// program's, without its name) begin with [`SERVE_MCP`]: `gauge-editor --serve-mcp --dir
/// <project>`. Claude Code is given the editor to run this way where no `gauge-mcp` is found.
/// Returns the status to exit with, or `None` when the arguments ask for no such thing and
/// the editor should start.
pub fn serve_mcp(args: &[String]) -> Option<i32> {
    let directory = served_directory(args)?;
    gauge_engine::process::sidecar::forward_termination_signals();
    let gauged = gauge_paths::find_gauged(None);
    Some(
        match directory.and_then(|directory| gauge_mcp::serve_stdio(&directory, gauged.as_deref()))
        {
            Ok(()) => 0,
            Err(error) => {
                eprintln!("gauge-editor {SERVE_MCP}: {error}");
                1
            }
        },
    )
}

/// The project `--serve-mcp --dir <project>` names; `None` when the arguments do not ask the
/// editor to serve.
fn served_directory(arguments: &[String]) -> Option<Result<PathBuf, String>> {
    let (first, rest) = arguments.split_first()?;
    if first != SERVE_MCP {
        return None;
    }
    Some(match rest {
        [option, directory] if option == "--dir" => Ok(directory.into()),
        _ => Err("expected --dir <project-directory>".into()),
    })
}

// ---- termination signals ---------------------------------------------------------

/// Pass a terminal's Ctrl-C, a hangup, SIGTERM and SIGQUIT on to the programs the editor
/// runs as sidecars, then end as each would have ended it. They run in process groups of
/// their own, Claude Code's turns among them, out of reach of the terminal's signal. Does
/// nothing elsewhere than Unix. Call once, at start.
pub fn forward_termination_signals() {
    gauge_engine::process::sidecar::forward_termination_signals();
}

// ---- crash reports ---------------------------------------------------------------

/// Report every panic in the editor's process to the crash folder, as gauged and the CLI do,
/// and every crash of its native code too: a bad memory access, or an abort (signals on
/// macOS and Linux; an unhandled-exception filter and `SIGABRT` on Windows). Call once,
/// before any other thread starts.
pub fn crash_install() {
    gauge_runtime::crash::install("editor");
}

/// Register unified GPU simulation, AOV rendering, and default oracle backends once per process.
pub fn init_unified_backends() {
    gauge_tools::init_unified_backends();
}

/// The crash folder, where there is one to keep reports in, and its reports.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrashReports {
    /// None when there is nowhere to keep them.
    pub folder: Option<PathBuf>,
    /// Newest first.
    pub reports: Vec<CrashReport>,
}

/// The crash folder's reports, newest first.
pub fn crash_reports() -> CrashReports {
    let folder = gauge_runtime::crash::folder();
    CrashReports {
        reports: folder
            .as_deref()
            .map(gauge_runtime::crash::reports)
            .unwrap_or_default(),
        folder,
    }
}

/// The system keychain: `{op: get|set|delete, name, value?}` -> `{ok: true, value?}` (`value`
/// null when `get` finds none) or `{error}` when it cannot be used (`GAUGE_SECRETS=off` turns
/// it off).
pub fn secret(request: &Value) -> Value {
    secrets::request(request)
}

/// Read a named secret from the system keychain without JSON round-tripping.
pub fn secret_get(name: &str) -> Result<Option<String>, String> {
    secrets::get(name)
}

/// Write a named secret to the system keychain without JSON round-tripping.
pub fn secret_set(name: &str, value: &str) -> Result<(), String> {
    secrets::set(name, value)
}

/// Delete a named secret from the system keychain without JSON round-tripping.
pub fn secret_delete(name: &str) -> Result<(), String> {
    secrets::delete(name)
}

/// Keep this process out of the system keychain from here on, as `GAUGE_SECRETS=off` does, without
/// changing its environment: [`secret`] then refuses everything, and the agent and Gauge Cloud keep
/// their keys and token as they do where there is no keychain.
pub fn keychain_off() {
    secrets::turn_off();
}

// ---- project launcher ------------------------------------------------------------

/// What the launcher shows of the project folder at `path`, before any bridge exists;
/// synchronous and local.
pub fn project_inspect(path: &Path) -> ProjectInfo {
    tasks::inspect_project(path)
}

/// The preset file at `path`, its slots and texts, and how each of `files` would fill them;
/// or why it cannot be read. It probes the files with ffprobe, so it may take a moment.
pub fn preset_inspect(path: &Path, files: &[PathBuf]) -> Result<PresetCheck, String> {
    tasks::inspect_preset(path, files)
}

// ---- command registry ----------------------------------------------------------

pub use registry::{Context as CommandContext, ProposalState as CommandProposalState};

fn command_context(value: &Value) -> registry::Context {
    serde_json::from_value(value.clone()).unwrap_or_default()
}

/// The command registry, with shortcuts in the keymap `keymap` names (such as `premiere`; an
/// unknown one is the default): `{keymap, keymaps, menus, commands}`. Synchronous and pure, as
/// the other registry functions are, so it can be called before a bridge exists.
pub fn commands_catalog(keymap: &str) -> Value {
    registry::catalog(keymap)
}

/// `{commandId: reason or null}`: why each command is unavailable in the editor's JSON
/// `context`, or null when it is available.
pub fn commands_states(context: &Value) -> Value {
    registry::states(&command_context(context))
}

/// Typed in-process version of [`commands_states`] avoiding `serde_json::Value` allocations.
pub fn commands_states_typed(
    context: &CommandContext,
) -> BTreeMap<&'static str, Option<&'static str>> {
    registry::states_typed(context)
}

/// Resolve an engine command directly into a typed [`Command`] without a JSON round-trip.
pub fn commands_resolve_typed(
    id: &str,
    context: &CommandContext,
    params: &Value,
) -> Result<Command, String> {
    registry::run(id, context, params)
}

/// Resolve `{command, params, context}` to `{request}`, the command for
/// [`Bridge::send`](crate::Bridge::send) that carries it out, or `{error}`.
pub fn commands_run(invocation: &Value) -> Value {
    let id = invocation["command"].as_str().unwrap_or_default();
    let context = command_context(&invocation["context"]);
    match registry::run(id, &context, &invocation["params"]) {
        Ok(request) => json!({"request": request}),
        Err(error) => json!({"error": error}),
    }
}
