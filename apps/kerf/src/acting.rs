//! What `kerf` does where an agent's script runs it, told the agent by `KERF_ACTING_AS`
//! ([`kerf_tools::ACTING_AS`]).
//!
//! Every command is classed here by a match that names each one and has no catch-all, so
//! a command added later is classed before it builds:
//! - one that changes nothing runs as it does for the person;
//! - one that checks the agent itself runs too: it decides, stages or edits through kerfd in
//!   the agent's session and mode, or through the agent's own tools, or it starts a script
//!   that inherits the same variables;
//! - one that writes files writes one inside a project only where a tool may write it
//!   ([`kerf_tools::check_output`]): the project the file lies in, by where it really is, the
//!   project the command works on, and the one the script was started in; and never a link,
//!   nor a file with another name, wherever it is. That is each file it names: an `--out`, a
//!   folder of label maps and each map, a project's cache it writes into, and every output a
//!   `scene` or `picture` spec names ([`spec_written_where_a_tool_may`], on the very bytes it
//!   then runs);
//! - every command keeps Kerf's caches, and its crash reports, out of a project but for that
//!   project's `.kerf/cache`, wherever a variable moves them ([`caches_where_a_script_may`]);
//! - and what only the person does (a direct write of the document, the history, the remote,
//!   a making that may spend their money, a session or the editor of their own) is refused
//!   with `PERMISSIONS`.
//!
//! What this holds, and what it does not:
//! - Held: every file this `kerf` writes by a name it is given (an argument, a spec), while it
//!   is started with `KERF_ACTING_AS`. A file it writes in a cache folder below one checked here
//!   (a frame, a stretch, an index entry) is written under a name of its own and renamed into
//!   place, so a link planted at its name is replaced, not written through, and a cache entry
//!   that is a link is not written in.
//! - Not held: anything the script does without this `kerf`. It runs as the person's own OS
//!   user, in an environment it controls: one that drops `KERF_ACTING_AS`, or writes a file
//!   itself, or speaks to kerfd itself, has the person's authority. That is why running scripts
//!   is a permission the person grants (`runs`, or `auto`).
//! - Not held: what changes between a check here and the write. A name is checked once, then
//!   written, often in place by FFmpeg or a renderer: a folder on its way swapped for a link
//!   in that window is not seen. It takes a process racing this one as the same user, which
//!   could write the file itself anyway.

use crate::direct::WorldAction;
use crate::posterior::PosteriorAction;
use crate::{Args, CacheAction, Command, ContractPart, PresetAction};
use anyhow::Result;
use std::path::{Component, Path, PathBuf};

/// The most label maps `world segment` writes (`kerf-solve`'s `MOST_FRAMES`).
const MOST_LABEL_MAPS: usize = 24;

/// How a command is let run where an agent's script runs it.
enum Class {
    /// Changes nothing: it reads and prints.
    Reads,
    /// Checks the agent itself, as the agent's tool does.
    Gated,
    /// Writes these files and folders, and nothing kerfd keeps; `of` is the project the
    /// command works on, where it names one.
    Writes {
        outputs: Vec<PathBuf>,
        of: Vec<PathBuf>,
    },
    /// What only the person does.
    Refused(&'static str),
}

/// Writes `outputs`, for the project named by `of`.
fn writes<'a>(
    outputs: impl IntoIterator<Item = &'a Path>,
    of: impl IntoIterator<Item = &'a Path>,
) -> Class {
    Class::Writes {
        outputs: outputs.into_iter().map(Path::to_path_buf).collect(),
        of: of.into_iter().map(Path::to_path_buf).collect(),
    }
}

/// `requested` is the project folder named (`--dir`, `KERF_PROJECT_DIR`), where one is.
fn class(command: Option<&Command>, requested: Option<&Path>) -> Class {
    use Class::{Gated, Reads, Refused};
    let here = || {
        requested
            .map(Path::to_path_buf)
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."))
    };
    let Some(command) = command else {
        return Refused(
            "starts a session, the editor or a media import of the person's own, which only \
             the person does",
        );
    };
    match command {
        Command::Preset { action } => match action {
            PresetAction::List | PresetAction::Show { .. } => Reads,
            // Through the agent's own tools, as its `tx` would.
            PresetAction::Save { .. } | PresetAction::Apply { .. } => Gated,
        },
        Command::New(_) => Refused("makes a project, and a repository, which only the person does"),
        Command::Sync { .. } => {
            Refused("commits, merges and pushes the project's history, which only the person does")
        }
        Command::Make { .. } => Refused(
            "runs a making, which may spend the person's money; an agent makes takes with \
             its `produce` tool, under the person's limits",
        ),
        Command::Takes { choose: None, .. } | Command::Shots | Command::Proposals { .. } => Reads,
        Command::Takes {
            choose: Some(_), ..
        } => Refused(
            "changes which take a media is, in the person's name, without a proposal; an \
             agent proposes it with `tx`",
        ),
        Command::Carry { .. } => Refused(
            "writes a recipe into the document in the person's name, without a proposal; an \
             agent proposes it with `tx`",
        ),
        Command::Load { .. } => {
            Refused("takes the file on disk as the project, which only the person does")
        }
        Command::Accept { .. } | Command::Reject { .. } => Gated,
        Command::Export { target, out, .. } => match out {
            Some(out) => writes(
                [out.as_path()],
                target.as_deref().into_iter().chain(requested),
            ),
            None => writes(target.as_deref(), requested),
        },
        Command::Frame(frame) => writes(
            [frame.out.as_path()],
            frame.project.as_deref().into_iter().chain(requested),
        ),
        Command::Render(render) => writes(
            [render.out.as_path()],
            render.project.as_deref().into_iter().chain(requested),
        ),
        Command::Bundle(bundle) => writes(
            [bundle.out.as_path()],
            bundle.project.as_deref().into_iter().chain(requested),
        ),
        Command::Check { fix: true, .. } => {
            Refused("`--fix` writes the document directly; an agent proposes a change with `tx`")
        }
        Command::Check { fix: false, .. } | Command::Inspect(_) | Command::Catalog(_) => Reads,
        // Their measures are kept in the project's cache, `.kerf/cache/qc`.
        Command::Loudness { project, .. } | Command::Qc { project, .. } => {
            let candidate = project
                .as_deref()
                .map(Path::to_path_buf)
                .unwrap_or_else(here);
            let folder = if candidate.is_dir() {
                candidate
            } else {
                folder_of(&candidate).to_path_buf()
            };
            Class::Writes {
                outputs: vec![folder.join(".kerf/cache/qc")],
                of: vec![folder],
            }
        }
        // Into the derived cache of the project `--dir` names, else Kerf's own.
        Command::Index { .. } => match requested {
            Some(dir) => Class::Writes {
                outputs: vec![dir.join(".kerf/cache/derived")],
                of: vec![dir.to_path_buf()],
            },
            None => Reads,
        },
        Command::Edit(edit) if edit.propose => Gated,
        Command::Edit(edit) if edit.dry_run => Reads,
        Command::Edit(_) => {
            Refused("writes the document directly; `--propose` stages it as the agent's proposal")
        }
        // Each output a spec names is checked where the command reads the spec, on the bytes it
        // runs ([`spec_written_where_a_tool_may`]): read here, it could change before then.
        Command::Picture { .. } | Command::Scene { .. } | Command::Audio { .. } => {
            writes([], requested)
        }
        Command::World(world) => match &world.action {
            WorldAction::Track { .. } | WorldAction::Sheet { .. } => Reads,
            // Its folder as the command finds it (`kerf-solve`'s `segment_video_layers`), and
            // every label map it may write there.
            WorldAction::Segment { video, out_dir, .. } => {
                let base = here();
                let folder = match out_dir {
                    Some(folder) if folder.is_absolute() => folder.clone(),
                    Some(folder) => base.join(folder),
                    None => base.join(format!(
                        "{}_segment",
                        video.file_stem().unwrap_or_default().to_string_lossy()
                    )),
                };
                let mut outputs = vec![folder.clone()];
                for index in 0..MOST_LABEL_MAPS {
                    let map = folder.join(format!("labels_{index:04}.u8"));
                    outputs.push(map.with_extension("png"));
                    outputs.push(map);
                }
                Class::Writes {
                    outputs,
                    of: vec![base],
                }
            }
        },
        // Through the agent's own tools: `look`, `observe` and `tx` are that agent's calls of
        // them, with their gates. What `tx` stages is the agent's proposal, and it accepts,
        // rejects, revises or undoes only what the agent's own `tx` would, in its mode.
        Command::Look { .. } | Command::Observe { .. } | Command::Tx { .. } => Gated,
        // The script it starts inherits the variables.
        Command::Run(_) => Gated,
        Command::Contract { part } => match part {
            None | Some(ContractPart::Kernel { out: None, .. }) => Reads,
            Some(ContractPart::Kernel { out: Some(out), .. }) => writes([out.as_path()], requested),
        },
        // Each command or RPC request it answers runs through the router's own gates.
        Command::Worker(_) => Gated,
        Command::Cache {
            action: CacheAction::Clean,
        } => Refused("clears Kerf's caches, which are the person's"),
        Command::Posterior { action } => match action {
            PosteriorAction::Contract | PosteriorAction::Inspect { .. } => Reads,
            PosteriorAction::Pack { out, project, .. } => writes(
                [out.as_path()],
                [project.as_path()].into_iter().chain(requested),
            ),
            PosteriorAction::Check { .. }
            | PosteriorAction::Probe { .. }
            | PosteriorAction::Stream { .. } => Refused(
                "asks a render model's provider with the person's credentials, which only the \
                 person does",
            ),
        },
    }
}

/// Whether this command may run as `KERF_ACTING_AS` tells: always where the person runs it;
/// where an agent's script does, as [`class`] says. `requested` is the project folder named
/// (`--dir`, `KERF_PROJECT_DIR`), where one is.
pub(crate) fn may_run(args: &Args, requested: Option<&Path>) -> Result<()> {
    let Some(agent) = crate::acting()? else {
        return Ok(());
    };
    let class = class(args.command.as_ref(), requested);
    if !matches!(class, Class::Refused(_)) {
        caches_where_a_script_may(&projects_named(requested))?;
    }
    match class {
        Class::Reads | Class::Gated => Ok(()),
        Class::Refused(why) => Err(crate::coded(
            "PERMISSIONS",
            format!(
                "`{}` {why}; a script {} runs acts as that agent and no more",
                said(args),
                agent.name
            ),
        )),
        Class::Writes { outputs, of } => {
            let projects = projects_named(of.iter().map(PathBuf::as_path));
            for output in outputs {
                written_where_a_tool_may(&output, &projects)?;
            }
            Ok(())
        }
    }
}

/// The folder a document named `named` is in: `.` for a bare name.
fn folder_of(named: &Path) -> &Path {
    named
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

/// The projects a file a command writes is checked against, besides the ones above it: the
/// ones `named` (a document or its folder: what the command works on), as the system finds
/// them, and the one the script was started in ([`kerf_tools::ACTING_IN`]).
fn projects_named<'a>(named: impl IntoIterator<Item = &'a Path>) -> Vec<PathBuf> {
    let mut projects: Vec<PathBuf> = named
        .into_iter()
        .map(|named| {
            if named.is_dir() {
                named
            } else {
                folder_of(named)
            }
        })
        .filter_map(|folder| kerf_paths::canonicalize(folder).ok())
        .filter(|folder| folder.join("project.kerf").is_file())
        .collect();
    if let Some(started_in) = std::env::var_os(kerf_tools::ACTING_IN)
        .and_then(|folder| kerf_paths::canonicalize(PathBuf::from(folder)).ok())
    {
        projects.push(started_in);
    }
    projects
}

/// Refuse a `scene` or `picture` spec, `raw`, whose paths are from `base`, that names an output
/// where no tool of the agent may write ([`written_where_a_tool_may`]), where an agent's script
/// runs it; `requested` is the project folder named. Its outputs are the values of every key
/// `out`, or ending in `_out`, however deep: every file `kerf-world` writes for a spec is named
/// by such a key (`out`, `filled_out`, `trust_out`, `albedo_out`, ...), from `base` as the
/// command reads it. A key of that form with a value that is no path is refused, as is a spec
/// that does not read as JSON: neither can be told.
pub(crate) fn spec_written_where_a_tool_may(
    raw: &str,
    base: &Path,
    requested: Option<&Path>,
) -> Result<()> {
    if crate::acting()?.is_none() {
        return Ok(());
    }
    let spec: serde_json::Value = serde_json::from_str(raw)
        .map_err(|error| refused(format!("the spec does not read as JSON ({error})")))?;
    let mut outputs = Vec::new();
    let mut pending = vec![&spec];
    while let Some(value) = pending.pop() {
        match value {
            serde_json::Value::Object(fields) => {
                let is_index_atlas =
                    fields.get("op").and_then(serde_json::Value::as_str) == Some("index_atlas");
                for (key, value) in fields {
                    let is_output_key = key == "out"
                        || key.ends_with("_out")
                        || matches!(
                            key.as_str(),
                            "output_dir" | "output_wav" | "output_patch" | "output_kerf"
                        )
                        || (is_index_atlas && key == "index_path");
                    if is_output_key {
                        match value {
                            serde_json::Value::String(named) => outputs.push(base.join(named)),
                            serde_json::Value::Null => {}
                            _ => {
                                return Err(refused(format!(
                                    "the spec's `{key}` is no path to check"
                                )))
                            }
                        }
                    } else {
                        pending.push(value);
                    }
                }
            }
            serde_json::Value::Array(items) => pending.extend(items),
            _ => {}
        }
    }
    let projects = projects_named(requested);
    for output in outputs {
        written_where_a_tool_may(&output, &projects)?;
    }
    Ok(())
}

/// Where a folder Kerf keeps files in, and takes them away from, is, as the variables that
/// move it say now: `KERF_FRAME_CACHE` for frames, `KERF_SECTION_CACHE` for stretches,
/// `KERF_GENERATION_CACHE` for a server's models (each `off` for none), `KERF_CRASH_DIR` for
/// crash reports (empty for the default); Kerf's cache folder for the rest (derived files with no project, sound,
/// ramped sound, OpenCL programs, and the three above where they are not moved), which
/// `XDG_CACHE_HOME` or `HOME` place (`LOCALAPPDATA` on Windows, [`kerf_paths::cache_dir`]); and
/// Kerf's crash folder where it is not moved, which `XDG_STATE_HOME` or `HOME` place
/// ([`kerf_paths::crash_dir`]).
fn cache_roots() -> Vec<(&'static str, PathBuf)> {
    let mut roots = Vec::new();
    for variable in [
        "KERF_FRAME_CACHE",
        "KERF_SECTION_CACHE",
        "KERF_GENERATION_CACHE",
    ] {
        match std::env::var_os(variable) {
            Some(value) if value == "off" || value == "0" || value.is_empty() => {}
            Some(value) => roots.push((variable, PathBuf::from(value))),
            None => {}
        }
    }
    // As `kerf_runtime::crash::folder` reads it.
    let crashes = std::env::var_os("KERF_CRASH_DIR").filter(|value| !value.is_empty());
    let moved = crashes.is_some();
    if let Some(value) = crashes {
        roots.push(("KERF_CRASH_DIR", PathBuf::from(value)));
    }
    if let Some(folder) = kerf_paths::cache_dir() {
        roots.push((
            "Kerf's cache folder (XDG_CACHE_HOME, HOME or LOCALAPPDATA)",
            folder,
        ));
    }
    if let Some(folder) = kerf_paths::crash_dir().filter(|_| !moved) {
        roots.push((
            "Kerf's crash folder (XDG_STATE_HOME, HOME or LOCALAPPDATA)",
            folder,
        ));
    }
    roots
}

/// Refuse a cache placed in a project but for that project's `.kerf/cache` ([`cache_roots`]):
/// Kerf writes in a cache and takes away what it kept there, and a variable is the script's to
/// set. A project is one above the cache, as the system finds it, or one of `projects`.
fn caches_where_a_script_may(projects: &[PathBuf]) -> Result<()> {
    for (variable, root) in cache_roots() {
        let shown = root.display().to_string();
        let real = real_place(&root, &shown)?.0;
        for project in within(&real, projects) {
            let cache = project.join(".kerf").join("cache");
            if !real.starts_with(&cache) {
                return Err(refused(format!(
                    "{variable} puts a folder Kerf keeps files in at `{shown}`, in the project \
                     `{}` but not in its `.kerf/cache`: Kerf writes files there and takes them \
                     away",
                    project.display()
                )));
            }
        }
    }
    Ok(())
}

/// Where `path` really is: the deepest folder of it that is there, read through every link,
/// and the rest of it as it is spelled; with that folder. Refused where a part of it is a link
/// that leads nowhere, or it cannot be told.
fn real_place(path: &Path, shown: &str) -> Result<(PathBuf, PathBuf)> {
    let named = std::path::absolute(path)?;
    let mut there = named.clone();
    let mut rest = Vec::new();
    let real_there = loop {
        if let Ok(real) = kerf_paths::canonicalize(&there) {
            break real;
        }
        // A link that leads nowhere yet: what is made through it lands where it leads.
        if std::fs::symlink_metadata(&there).is_ok() {
            return Err(refused(format!(
                "`{shown}` goes through `{}`, a link that leads nowhere",
                there.display()
            )));
        }
        match (there.file_name(), there.parent()) {
            (Some(part), Some(up)) => {
                rest.push(part.to_owned());
                there = up.to_path_buf();
            }
            _ => return Err(refused(format!("`{shown}` cannot be told where it is"))),
        }
    };
    let mut real = real_there.clone();
    for part in rest.iter().rev() {
        real.push(part);
    }
    Ok((real, real_there))
}

/// The projects `real` lies in, or is: each folder of it or above it, as the system finds it,
/// that holds a `project.kerf`, and each of `projects` it is inside.
fn within(real: &Path, projects: &[PathBuf]) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = real
        .ancestors()
        .filter(|folder| folder.join("project.kerf").is_file())
        .map(Path::to_path_buf)
        .collect();
    found.extend(
        projects
            .iter()
            .filter(|project| real.starts_with(project))
            .cloned(),
    );
    found
}

/// The command as it was asked for: `kerf` and its name.
fn said(args: &Args) -> String {
    match &args.command {
        Some(command) => format!(
            "kerf {}",
            format!("{command:?}")
                .split(|c: char| !c.is_alphanumeric())
                .next()
                .unwrap_or_default()
                .to_lowercase()
        ),
        None => "kerf".to_owned(),
    }
}

fn refused(why: String) -> anyhow::Error {
    crate::coded(
        "PERMISSIONS",
        format!("{why}; a script an agent runs writes in a project only where its tools may"),
    )
}

/// Refuse a file or folder `path` a command writes where no tool of the agent may: one that is
/// a link, or a file with another name (a hard link), wherever it is, since what is written
/// there lands where it leads; and, inside a project (the nearest folders above it, as the
/// system finds them, that hold a `project.kerf`, and each of `projects`), one that is no place
/// a tool may write in that project. Only a file in no project is the script's own. A name
/// that is not UTF-8, or that climbs out of a folder (`..`), is refused: neither can be told.
fn written_where_a_tool_may(path: &Path, projects: &[PathBuf]) -> Result<()> {
    let shown = path.display();
    if path.to_str().is_none() {
        return Err(refused(format!("`{shown}` is no name written in UTF-8")));
    }
    if path.components().any(|part| part == Component::ParentDir) {
        return Err(refused(format!(
            "`{shown}` climbs out of a folder with `..`"
        )));
    }
    let named = std::path::absolute(path)?;
    if let Ok(meta) = std::fs::symlink_metadata(&named) {
        if meta.file_type().is_symlink() {
            return Err(refused(format!("`{shown}` is a link")));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.file_type().is_file() && meta.nlink() > 1 {
                return Err(refused(format!(
                    "`{shown}` has another name as well (a hard link)"
                )));
            }
        }
    }
    let (real, _) = real_place(&named, &shown.to_string())?;
    for project in within(&real, projects) {
        let Ok(inside) = real.strip_prefix(&project) else {
            continue;
        };
        let Some(relative) = inside.to_str() else {
            return Err(refused(format!("`{shown}` is no name written in UTF-8")));
        };
        let relative = relative.replace('\\', "/");
        kerf_tools::check_output(&project, &relative).map_err(refused)?;
    }
    Ok(())
}
