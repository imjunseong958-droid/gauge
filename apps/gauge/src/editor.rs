//! `gauge` with nothing that asks for the terminal: the native editor, found and started on a
//! project or on its launcher.

use crate::llm::{resolve_llm, LlmConfig};
use crate::media::import_media;
use crate::{binary_name, checkout, Args};
use anyhow::{anyhow, bail, Context, Result};
use gauge_collab::git;
use gauge_providers::ProviderName;
use std::env;
use std::path::{Path, PathBuf};

/// The project the editor opens: the requested one, else the current
/// directory when media is to be imported into it, else none, and the
/// editor shows its project launcher.
pub(crate) fn editor_project(args: &Args, requested: Option<PathBuf>) -> Option<PathBuf> {
    requested.or_else(|| args.media.is_some().then(|| PathBuf::from(".")))
}

pub(crate) fn run_gui(args: &Args, directory: Option<&Path>) -> Result<()> {
    let keep_editor_provider = args.provider.is_none()
        && env::var("GAUGE_PROVIDER")
            .ok()
            .is_some_and(|value| gauge_providers::config::is_editor_only_provider(&value));
    let agent = gui_agent_env(&resolve_llm(args)?, keep_editor_provider);

    if let (Some(media), Some(directory)) = (args.media.as_deref(), directory) {
        let path = import_media(directory, args.gauged.as_deref(), media)?;
        println!("imported {}", path.display());
    }

    let editor = discover_editor()?;
    let gauged = gauge_paths::find_gauged_or_default(args.gauged.as_deref());
    #[expect(
        clippy::disallowed_methods,
        reason = "the editor is the program the person asked to run: it stays in the terminal's group, ends with its Ctrl-C, and runs its own sidecars"
    )]
    let status = editor_command(&editor, directory, &gauged)
        .envs(agent)
        .status()
        .with_context(|| format!("could not launch {}", editor.display()))?;
    if !status.success() {
        bail!("editor exited with {status}");
    }
    Ok(())
}

/// The editor's command line: the project, when there is one, as its only
/// argument, and gauged through `GAUGED_BIN`, so that without a project the
/// gauged path is never read as one and the editor shows its launcher.
fn editor_command(editor: &Path, project: Option<&Path>, gauged: &Path) -> std::process::Command {
    let mut command = std::process::Command::new(editor);
    // The editor has no terminal for git to prompt in.
    command
        .env("GAUGED_BIN", gauged)
        .env_remove(git::INTERACTIVE_ENV);
    match project {
        Some(project) => {
            command.arg(project);
        }
        // An empty GAUGE_PROJECT_DIR names no project here; neither may it there.
        None => {
            command.env_remove("GAUGE_PROJECT_DIR");
        }
    }
    command
}

/// What the editor's own agent reads from its environment, as `llm` has it:
/// the editor is started with these set.
fn gui_agent_env(llm: &LlmConfig, keep_editor_provider: bool) -> Vec<(&'static str, String)> {
    let mut env = Vec::new();
    if !keep_editor_provider {
        env.push(("GAUGE_PROVIDER", llm.provider.name().to_owned()));
    }
    if let Some(api_key) = llm.api_key.as_deref() {
        let key_name = match llm.provider {
            ProviderName::Anthropic => "ANTHROPIC_API_KEY",
            ProviderName::Openai => "OPENAI_API_KEY",
        };
        env.push((key_name, api_key.to_owned()));
    }
    if let Some(model) = llm.model.as_deref() {
        env.push(("GAUGE_MODEL", model.to_owned()));
    }
    if let Some(base_url) = llm.base_url.as_deref() {
        let base_var = match llm.provider {
            ProviderName::Anthropic => "ANTHROPIC_BASE_URL",
            ProviderName::Openai => "OPENAI_BASE_URL",
        };
        env.push((base_var, base_url.to_owned()));
    }
    env.push(("OPENAI_API_MODE", llm.api_mode.name().to_owned()));
    if let Some(reasoning_effort) = llm.reasoning_effort {
        env.push((
            "OPENAI_REASONING_EFFORT",
            reasoning_effort.name().to_owned(),
        ));
    }
    env
}

fn discover_editor() -> Result<PathBuf> {
    if let Some(path) = env::var_os("GAUGE_EDITOR_BIN").map(PathBuf::from) {
        if path.is_file() {
            return Ok(path);
        }
        bail!("configured editor does not exist: {}", path.display());
    }
    let root = checkout().context("could not resolve repository root")?;
    let current = env::current_exe().ok();
    let home = gauge_paths::home();
    editor_candidates(current.as_deref(), root, home.as_deref())
        .into_iter()
        .find(|path| path.is_file())
        .ok_or_else(|| {
            anyhow!(
                "editor not found; build it with `cargo build -p gauge-editor --bin gauge-editor` or set GAUGE_EDITOR_BIN"
            )
        })
}

/// Where the editor may be, in the order tried: beside `gauge`; on macOS the
/// installed app (the install's only editor there); and the build in the
/// checkout (`target/debug`, then `target/release`). A `gauge` run from the
/// checkout itself tries the checkout's build before the installed app.
fn editor_candidates(current: Option<&Path>, root: &Path, home: Option<&Path>) -> Vec<PathBuf> {
    let mut beside = Vec::new();
    if let Some(parent) = current.and_then(Path::parent) {
        beside.push(parent.join(binary_name("gauge-editor")));
    }
    let mut installed = Vec::new();
    if cfg!(target_os = "macos") {
        const APP: &str = "GAUGE.app/Contents/MacOS/gauge-editor";
        if let Some(home) = home {
            installed.push(home.join("Applications").join(APP));
        }
        installed.push(Path::new("/Applications").join(APP));
    }
    let built = [
        root.join("target/debug").join(binary_name("gauge-editor")),
        root.join("target/release")
            .join(binary_name("gauge-editor")),
    ];
    let from_checkout = current.is_some_and(|path| path.starts_with(root));
    if from_checkout {
        beside.into_iter().chain(built).chain(installed).collect()
    } else {
        beside.into_iter().chain(installed).chain(built).collect()
    }
}
