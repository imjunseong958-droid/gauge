//! `gauge` with nothing that asks for the terminal: the standalone GRAIN desktop studio,
//! found and started on a project or on its launcher.

use crate::llm::{resolve_llm, LlmConfig};
use crate::media::import_media;
use crate::{binary_name, checkout, Args};
use anyhow::{anyhow, bail, Context, Result};
use gauge_collab::git;
use gauge_providers::ProviderName;
use std::env;
use std::path::{Path, PathBuf};

/// The project the studio opens: the requested one, else the current
/// directory when media is to be imported into it, else none, and GRAIN
/// shows its project launcher.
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
    let bridge = env::current_exe()
        .ok()
        .and_then(|exe| {
            exe.parent()
                .map(|dir| dir.join(binary_name("gauge-bridge")))
        })
        .filter(|path| path.is_file());
    #[expect(
        clippy::disallowed_methods,
        reason = "GRAIN is the desktop app the person asked to run: it stays in the terminal's group, ends with its Ctrl-C, and runs its own sidecars"
    )]
    let status = editor_command(&editor, directory, &gauged, bridge.as_deref())
        .envs(agent)
        .status()
        .with_context(|| format!("could not launch {}", editor.display()))?;
    if !status.success() {
        bail!("GRAIN exited with {status}");
    }
    Ok(())
}

/// GRAIN's command line: the project, when there is one, as its only
/// argument, and `gauged` / `gauge-bridge` through `GAUGED_BIN` / `GAUGE_BRIDGE_BIN`,
/// so that without a project the daemon path is never read as one and GRAIN shows its launcher.
fn editor_command(
    editor: &Path,
    project: Option<&Path>,
    gauged: &Path,
    bridge: Option<&Path>,
) -> std::process::Command {
    let mut command = std::process::Command::new(editor);
    // The desktop app has no terminal for git to prompt in.
    command
        .env("GAUGED_BIN", gauged)
        .env_remove(git::INTERACTIVE_ENV);
    if let Some(bridge) = bridge {
        command.env("GAUGE_BRIDGE_BIN", bridge);
    }
    match project {
        Some(project) => {
            command.arg(project);
        }
        // An empty GAUGE_PROJECT_DIR/GRAIN_PROJECT_DIR names no project here; neither may it there.
        None => {
            command
                .env_remove("GAUGE_PROJECT_DIR")
                .env_remove("GRAIN_PROJECT_DIR");
        }
    }
    command
}

/// What the studio's own agent reads from its environment, as `llm` has it:
/// GRAIN is started with these set.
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
    for var in ["GRAIN_BIN", "GAUGE_EDITOR_BIN"] {
        if let Some(path) = env::var_os(var)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
        {
            if path.is_file() {
                return Ok(path);
            }
            bail!("configured {var} does not exist: {}", path.display());
        }
    }
    let root = checkout();
    let current = env::current_exe().ok();
    let home = gauge_paths::home();
    let path_env = env::var_os("PATH");
    editor_candidates(
        current.as_deref(),
        root,
        home.as_deref(),
        path_env.as_deref(),
    )
    .into_iter()
    .find(|path| path.is_file())
    .ok_or_else(|| {
        anyhow!(
            "GRAIN desktop studio not found; install GRAIN (https://github.com/imjunseong958-droid/grain) or set GRAIN_BIN"
        )
    })
}

/// Where GRAIN may be, in the order tried: beside `gauge`; on macOS the
/// installed `GRAIN.app`; a sibling `../grain/target/{debug,release}/grain` checkout build
/// (prioritized when running from a checkout); and `PATH`.
fn editor_candidates(
    current: Option<&Path>,
    root: Option<&Path>,
    home: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
) -> Vec<PathBuf> {
    let bin = binary_name("grain");
    let mut beside = Vec::new();
    if let Some(parent) = current.and_then(Path::parent) {
        beside.push(parent.join(&bin));
    }
    let mut installed = Vec::new();
    if cfg!(target_os = "macos") {
        const APP: &str = "GRAIN.app/Contents/MacOS/grain";
        if let Some(home) = home {
            installed.push(home.join("Applications").join(APP));
        }
        installed.push(Path::new("/Applications").join(APP));
    }
    let mut built = Vec::new();
    if let Some(sibling_grain) = root.and_then(Path::parent).map(|p| p.join("grain")) {
        built.push(sibling_grain.join("target/debug").join(&bin));
        built.push(sibling_grain.join("target/release").join(&bin));
    }
    let on_path: Vec<PathBuf> = path_env
        .into_iter()
        .flat_map(env::split_paths)
        .filter(|dir| !dir.as_os_str().is_empty())
        .map(|dir| dir.join(&bin))
        .collect();
    let from_checkout = current
        .zip(root)
        .is_some_and(|(path, root)| path.starts_with(root));
    if from_checkout {
        beside
            .into_iter()
            .chain(built)
            .chain(on_path)
            .chain(installed)
            .collect()
    } else {
        beside
            .into_iter()
            .chain(installed)
            .chain(on_path)
            .chain(built)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn editor_candidates_find_grain_from_checkout_and_path() {
        let root = Path::new("/workspace/gauge");
        let current = Path::new("/workspace/gauge/target/debug/gauge");
        let path_env = std::ffi::OsStr::new("/usr/local/bin");
        let found = editor_candidates(Some(current), Some(root), None, Some(path_env));
        let bin = binary_name("grain");
        assert_eq!(
            found[0],
            PathBuf::from(format!("/workspace/gauge/target/debug/{bin}"))
        );
        assert!(found.contains(&PathBuf::from(format!(
            "/workspace/grain/target/debug/{bin}"
        ))));
        assert!(found.contains(&PathBuf::from(format!("/usr/local/bin/{bin}"))));
    }
}
