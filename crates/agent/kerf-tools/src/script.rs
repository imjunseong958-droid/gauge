//! `run`: a Python authoring script, run with the `kerf` SDK.
//!
//! Writing code that builds and steers the project's 3D and 4D world is what an agent is
//! for, so it is a tool of the harness and every agent has it: the built-in one, an MCP
//! client with no shell of its own (the editor's chat on Claude Code), and any other. The
//! script is kept in the project's `scripts/` folder, so what made an asset stays beside it.
//!
//! A script is a program run as the person: it runs only where they let an agent act on its
//! own (`auto`). Anywhere else it is saved and the person is asked, as a making is.
//!
//! The `kerf` a script calls acts as the agent that ran it ([`super::ACTING_AS`]): it stages
//! that agent's proposals and decides only what the agent's own tools would. That binds Kerf's
//! programs, not the script: code running as the user can drop the variable, or write the
//! project's files itself, and nothing in Kerf can stop it. That is why `runs` is the person's
//! explicit grant.
//!
//! A script an agent runs is started without the variables a provider's key is read from
//! ([`KEY_VARIABLES`]), and with the keychain off for the `kerf` it calls: a key it printed
//! would be in the agent's transcript. The person's own `/run` keeps their environment.
//!
//! How Python and the SDK are found is here too, and `kerf run` uses the same.

use super::harness::{inline_image_bytes, input, input_schema};
use super::{KerfMcpRouter, McpCode, McpError, ToolAnnotations};
use kerf_engine::error::EngineError;
use kerf_engine::process::sidecar::output_cancellable;
pub use kerf_engine::process::sidecar::CancellationToken;
#[cfg(unix)]
use kerf_engine::process::sidecar::Sidecar;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

/// The folder of a project its scripts are kept in.
const SCRIPTS: &str = "scripts";

/// Environment variable pointing to the JSONL manifest populated by `kpy.show_image(...)`.
const SHOW_IMAGES_ENV: &str = "KERF_SHOW_IMAGES_FILE";

/// Sensitive environment variables stripped before running agent-authored Python scripts so
/// printing `os.environ` never leaks provider/cloud/git credentials into tool transcripts.
pub const KEY_VARIABLES: &[&str] = &[
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "GOOGLE_APPLICATION_CREDENTIALS",
    kerf_generate::KEY_ENV,
];

/// Max bytes a sandboxed agent Python script may write to a single file (`RLIMIT_FSIZE`).
const SANDBOX_MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
/// Max open file descriptors for a sandboxed agent Python process (`RLIMIT_NOFILE`).
const SANDBOX_MAX_NOFILE: u64 = 4096;

impl KerfMcpRouter {
    /// What a script this router's agent runs is started with: who it acts as
    /// ([`Self::acting_env`]), no provider/cloud keys ([`KEY_VARIABLES`]), hardened Python
    /// flags, and the keychain off for the `kerf` it calls (`KERF_SECRETS=off`).
    fn agents_env(&self) -> Result<Vec<(&'static str, Option<String>)>, McpError> {
        let mut told = self.acting_env()?;
        told.extend(KEY_VARIABLES.iter().map(|name| (*name, None)));
        told.push(("KERF_SECRETS", Some("off".to_owned())));
        told.push(("PYTHONDONTWRITEBYTECODE", Some("1".to_owned())));
        told.push(("PYTHONNOUSERSITE", Some("1".to_owned())));
        told.push(("PYTHONUTF8", Some("1".to_owned())));
        if let Some(endpoint) = self.worker_endpoint() {
            told.push((crate::worker::WORKER_ENDPOINT_ENV, Some(endpoint)));
        }
        // Pin `KERF_RUNTIME_DIR` before overriding `TMPDIR` so child `kpy` -> `kerf` processes
        // still find the parent `kerfd` Unix socket on macOS and long project paths.
        if std::env::var_os("KERF_RUNTIME_DIR").is_none()
            && let Some(sock) = self.runtime.endpoint().as_path()
            && let Some(parent) = sock.parent()
            && parent != self.dir
            && let Some(dir) = parent.to_str()
        {
            told.push(("KERF_RUNTIME_DIR", Some(dir.to_owned())));
        }
        Ok(told)
    }

    /// Snapshot pending/settled proposals keyed by `proposal_id -> version` so the `python` tool
    /// can automatically collect any proposals (and CAS attachments) staged during the script run.
    /// Avoids booting `kerfd` when no runtime state exists yet so read-only scripts never touch
    /// `project.kerf` or pay daemon startup overhead.
    fn proposal_versions(&self) -> BTreeMap<String, u32> {
        if !has_runtime_state(&self.dir, self.runtime.endpoint()) {
            return BTreeMap::new();
        }
        let Ok(state) = self.runtime.get_state() else {
            return BTreeMap::new();
        };
        state
            .proposals
            .into_iter()
            .map(|entry| (entry.proposal_id, entry.version))
            .collect()
    }

    /// Collect proposals created or advanced while a `python` script ran, along with their CAS
    /// attachment paths.
    fn collect_staged_proposals(
        &self,
        before: &BTreeMap<String, u32>,
    ) -> (Vec<Value>, Vec<String>) {
        if !has_runtime_state(&self.dir, self.runtime.endpoint()) {
            return (Vec::new(), Vec::new());
        }
        let Ok(state) = self.runtime.get_state() else {
            return (Vec::new(), Vec::new());
        };
        let mut collected = Vec::new();
        let mut cas_files = Vec::new();
        for entry in state.proposals {
            let changed = match before.get(&entry.proposal_id) {
                None => true,
                Some(&prev_ver) => entry.version > prev_ver,
            };
            if !changed {
                continue;
            }
            let files: Vec<String> = entry.files.iter().map(|f| f.path.clone()).collect();
            for path in &files {
                if !cas_files.contains(path) {
                    cas_files.push(path.clone());
                }
            }
            collected.push(json!({
                "proposal": entry.proposal_id,
                "version": entry.version,
                "status": entry.status,
                "baseRevision": entry.base_revision,
                "author": entry.author.name,
                "diff": entry.document_diff,
                "files": files,
            }));
        }
        (collected, cas_files)
    }
}
const DEFAULT_TIMEOUT_SECONDS: u64 = 300;
const MAX_TIMEOUT_SECONDS: u64 = 1800;
/// The end of what a script printed that an agent is shown, of each stream.
const MAX_OUTPUT_BYTES: usize = 12 * 1024;
const MAX_SCRIPT_BYTES: usize = 512 * 1024;
/// As many changed files as a result names.
const MAX_WROTE: usize = 50;
/// As many files as are looked at to find the changed ones.
const MAX_SEEN: usize = 20_000;
const MAX_DEPTH: usize = 6;
/// Folders a script's work is not looked for in.
const UNSEEN: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
];

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct RunInput {
    /// Python source to save as `scripts/<name>.py` and run. `import kpy` (`Scene3D`, `Material`, `Project`, `World`, `Kernel`, `Transition`, `kpy.solve`, `kpy.posterior`, `kpy.show_image`) is available (`observe(op="catalog", help="python")`).
    script: Option<String>,
    /// Instead of `script`: a `.py` file already in the project (relative path) to run.
    file: Option<String>,
    /// With `script`: file name without `.py` (letters, digits, `.`, `_`, `-`). Reuse a name to replace that script; default is derived from the source.
    name: Option<String>,
    /// Arguments passed to the script (`sys.argv[1:]`).
    #[serde(default)]
    args: Vec<String>,
    /// Seconds the script may run (default 300, at most 1800).
    #[serde(rename = "timeoutSeconds")]
    #[schemars(range(min = 1, max = 1800))]
    timeout_seconds: Option<u64>,
}

pub(super) fn metadata() -> (&'static str, Value, ToolAnnotations) {
    (
        "Run a sandboxed Python authoring script with the `kpy` SDK in the project folder: procedural 3D `.glb` scenes (`Scene3D`), authored 4D scenes (`World`), math-computed filters/transitions (`Kernel`/`Transition`), Rust solvers (`kpy.solve`), Posterior v2 (`kpy.posterior`), inline visual inspection (`kpy.show_image`), and atomic CAS proposals (`Project.submit()` / `World.submit()`). Returns exit status, stdout/stderr, `wrote`, `sandbox`, optional inline `images`, and automatically collected `proposals` + `casAttachments`. Runs in `auto` mode; otherwise nothing is written and the user is asked (`asked`). See `observe` `catalog` `help: \"python\"`.",
        input_schema::<RunInput>(),
        ToolAnnotations {
            read_only_hint: Some(false),
            destructive_hint: Some(false),
            idempotent_hint: Some(false),
        },
    )
}

impl KerfMcpRouter {
    pub(super) fn run(&self, arguments: Value) -> Result<Value, McpError> {
        let input: RunInput = input(arguments)?;
        let invalid = |message: String| McpError::new(McpCode::InvalidArguments, message);
        let permissions = self.permissions().map_err(|error| {
            McpError::new(
                McpCode::Permissions,
                format!("{error}; the person mends their own permissions file"),
            )
        })?;
        let script = match (&input.script, &input.file) {
            (Some(source), None) => {
                let path = self.script_path(source, input.name.as_deref())?;
                // Nothing is written into the project before the person lets it run: one they
                // are asked about waits outside it, and is kept in `scripts/` by their `/run`.
                if !permissions.runs_scripts() {
                    let shown = shown(&self.dir, &path);
                    pend(&self.dir, &shown, source)?;
                    return Ok(asked(&shown));
                }
                keep(&self.dir, &path, source.as_bytes()).map_err(|error| {
                    McpError::new(
                        McpCode::HandlerFailed,
                        format!("could not save {}: {error}", path.display()),
                    )
                })?;
                path
            }
            (None, Some(file)) => {
                if input.name.is_some() {
                    return Err(invalid(
                        "`name` names a `script`; `file` has its own".into(),
                    ));
                }
                let path = inside(&self.dir, file).map_err(invalid)?;
                if path.extension().and_then(|e| e.to_str()) != Some("py") || !path.is_file() {
                    return Err(invalid(format!(
                        "`file` is not a .py file in the project: {file}"
                    )));
                }
                path
            }
            _ => return Err(invalid("give exactly one of `script` or `file`".into())),
        };
        let shown = shown(&self.dir, &script);
        if !permissions.runs_scripts() {
            return Ok(asked(&shown));
        }
        let before_proposals = self.proposal_versions();
        let mut answer = execute(
            &self.dir,
            &shown,
            &input.args,
            input.timeout_seconds,
            Some(&self.cancel),
            &self.agents_env()?,
            true,
            Some(&self.py_zygote),
        )?;
        let (proposals, cas_files) = self.collect_staged_proposals(&before_proposals);
        // `kerf-runtime` lists proposals newest-first, so index 0 is the latest staged proposal.
        if let Some(latest) = proposals.first().and_then(|p| p.get("proposal")).cloned() {
            answer["proposal"] = latest;
        }
        answer["proposals"] = json!(proposals);
        answer["casAttachments"] = json!(cas_files);
        Ok(answer)
    }

    /// Where `source` is kept: `scripts/<name>.py`. Nothing is written.
    fn script_path(&self, source: &str, name: Option<&str>) -> Result<PathBuf, McpError> {
        let invalid = |message: String| McpError::new(McpCode::InvalidArguments, message);
        if source.trim().is_empty() {
            return Err(invalid("`script` is empty".into()));
        }
        if source.len() > MAX_SCRIPT_BYTES {
            return Err(invalid(format!(
                "`script` is {} bytes; at most {MAX_SCRIPT_BYTES}",
                source.len()
            )));
        }
        let name = match name {
            Some(name) => {
                let name = name.strip_suffix(".py").unwrap_or(name);
                let first = name
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
                let rest = name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
                if !first || !rest || name.len() > 64 || name.contains("..") {
                    return Err(invalid(format!(
                        "`name` is letters, digits, `.`, `_`, `-` (at most 64, starting with a \
                         letter or digit), not {name:?}"
                    )));
                }
                name.to_owned()
            }
            None => format!("run-{:08x}", fnv1a(source.as_bytes())),
        };
        let folder = self.dir.join(SCRIPTS);
        let path = folder.join(format!("{name}.py"));
        // A project is opened from anywhere: a `scripts` or a script in it that is a link
        // would have the source written wherever it points. One not made yet is no link.
        let leaves = match (
            kerf_paths::canonicalize(&folder),
            kerf_paths::canonicalize(&self.dir),
        ) {
            (Ok(real), Ok(root)) => !real.starts_with(&root),
            (Err(_), Ok(_)) => fs::symlink_metadata(&folder).is_ok(),
            _ => true,
        };
        let linked = fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_symlink());
        if leaves || linked {
            return Err(invalid(format!(
                "`{SCRIPTS}/{name}.py` is a link out of the project; scripts are kept in it"
            )));
        }
        Ok(path)
    }
}

/// Keep `source` as the project's file `path` (in `directory`), as a tool's output is kept:
/// never through a link on its way or at it, nor into a file with another name as well (a
/// hard link), which may be the document or a file outside the project. It is written whole
/// to a name of its own beside and moved into place, so a file there by another name is left
/// as it was even where one is made between the check and the write.
fn keep(directory: &Path, path: &Path, source: &[u8]) -> Result<(), String> {
    let relative = path
        .strip_prefix(directory)
        .ok()
        .and_then(|inside| {
            inside
                .components()
                .filter(|part| !matches!(part, Component::CurDir))
                .map(|part| part.as_os_str().to_str())
                .collect::<Option<Vec<_>>>()
        })
        .map(|parts| parts.join("/"))
        .ok_or_else(|| format!("{} is no file named in the project", path.display()))?;
    let checked = || -> Result<(), String> {
        kerf_runtime::cas::check_one_name(directory, &relative).map_err(|error| error.message)?;
        match kerf_runtime::cas::real_path(directory, &relative) {
            Ok(real) if real == relative => Ok(()),
            Ok(real) => Err(format!(
                "`{relative}` is `{real}` through a link; a script is kept by its own name"
            )),
            Err(error) => Err(error.message),
        }
    };
    checked()?;
    let (Some(folder), Some(name)) = (path.parent(), path.file_name()) else {
        return Err(format!("{} is no file", path.display()));
    };
    fs::create_dir_all(folder).map_err(|error| error.to_string())?;
    checked()?;
    let stamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos());
    let staged = folder.join(format!(
        ".{}.{}-{stamp:x}",
        name.to_string_lossy(),
        std::process::id()
    ));
    let written = (|| {
        use std::io::Write;
        let mut out = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged)?;
        out.write_all(source)?;
        out.sync_all()?;
        fs::rename(&staged, path)
    })();
    written.map_err(|error| {
        let _ = fs::remove_file(&staged);
        error.to_string()
    })
}

/// What `run` answers where the person has not let a script run: what they send to run it.
fn asked(shown: &str) -> Value {
    json!({
        "status": kerf_providers::status::ASKED,
        "script": shown,
        "ask": format!(
            "The script was not run, and nothing was written: a script runs as the person, so \
             it is theirs to start. Tell the user they can run it by sending \
             `{PERSON_RUNS} {shown}` in the chat (it is then kept in the project and run, and \
             you are given what it did), or switch the chat to Auto (or set `\"runs\": true` \
             in ~/.kerf/agent.json) and ask again."
        ),
    })
}

/// Where a script the person was asked to run waits, outside the project, until they run it:
/// in Kerf's cache folder, by the project's folder and the script's place in it.
fn pending(directory: &Path, script: &str) -> Option<PathBuf> {
    let project = kerf_paths::canonicalize(directory).unwrap_or_else(|_| directory.to_path_buf());
    let key = hex::encode(&Sha256::digest(project.to_string_lossy().as_bytes())[..8]);
    Some(
        kerf_paths::cache_dir()?
            .join("pending-scripts")
            .join(key)
            .join(script.replace(['/', '\\'], "__")),
    )
}

/// Keep `source` as the script `shown` the person is asked to run.
fn pend(directory: &Path, shown: &str, source: &str) -> Result<(), McpError> {
    let failed = |error: String| McpError::new(McpCode::HandlerFailed, error);
    let path = pending(directory, shown)
        .ok_or_else(|| failed("no cache folder to keep the script in".into()))?;
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder).map_err(|error| failed(error.to_string()))?;
    }
    fs::write(&path, source)
        .map_err(|error| failed(format!("could not keep {}: {error}", path.display())))
}

/// What a person sends in a chat to run a script themself: `/run scripts/<name>.py`.
pub const PERSON_RUNS: &str = "/run";

/// A script a person's chat message asks to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersonRun<'a> {
    /// The file, as they named it.
    pub file: &'a str,
    /// What the file held when it was offered to them, where the message says
    /// ([`person_request`]): it runs only if it still holds that.
    pub held: Option<&'a str>,
}

/// The script a person's chat message asks to run, when it is `/run <file>.py` and nothing
/// else. An agent never sends a person's messages, so this is the person's own yes,
/// whatever mode the chat is in. Any other message, `/run` of something that is no script
/// among them, is for the agent.
pub fn asked_by_person(message: &str) -> Option<PersonRun<'_>> {
    let rest = message.trim().strip_prefix(PERSON_RUNS)?;
    let named = rest.trim();
    if !rest.starts_with(char::is_whitespace) || named.contains(char::is_whitespace) {
        return None;
    }
    let (file, held) = match named.rsplit_once('#') {
        Some((file, held)) => (file, Some(held)),
        None => (named, None),
    };
    file.ends_with(".py").then_some(PersonRun { file, held })
}

/// What the project's `script` holds, shortly: enough to tell that it has changed. One the
/// person is asked to run and has not is read where it waits.
fn held(directory: &Path, script: &str) -> Option<String> {
    let waiting = pending(directory, script).and_then(|path| fs::read(path).ok());
    let bytes = match waiting {
        Some(bytes) => bytes,
        None => fs::read(inside(directory, script).ok()?).ok()?,
    };
    Some(hex::encode(&Sha256::digest(&bytes)[..8]))
}

/// The message that runs the project's `script` as it is now, for a button offered to the
/// person: `/run <script>#<what it holds>`. One changed after it was offered does not run
/// by that button, so what they were shown a name for is what runs.
pub fn person_request(directory: &Path, script: &str) -> Option<String> {
    let held = held(directory, script)?;
    let request = format!("{PERSON_RUNS} {script}#{held}");
    // A name the message would not be read back from gets no button.
    (asked_by_person(&request).map(|asked| asked.file) == Some(script)).then_some(request)
}

/// Run the project's script because its person said to: what `run` answers an agent with,
/// as it would have had the agent been let to run it. `stop` ends it early.
pub fn run_for_person(
    directory: &Path,
    asked: PersonRun<'_>,
    stop: &CancellationToken,
) -> Result<Value, String> {
    let file = asked.file;
    let path = inside(directory, file)?;
    // A script the person was asked to run is kept in the project now that they run it.
    if let Some(waiting) = pending(directory, file)
        && let Ok(source) = fs::read(&waiting)
    {
        let offered = hex::encode(&Sha256::digest(&source)[..8]);
        if asked.held.is_none_or(|held| held == offered) {
            keep(directory, &path, &source)
                .map_err(|error| format!("could not save {file}: {error}"))?;
            let _ = fs::remove_file(&waiting);
        }
    }
    if !path.is_file() {
        return Err(format!("{file} is not a script in the project"));
    }
    if let Some(offered) = asked.held
        && held(directory, file).as_deref() != Some(offered)
    {
        return Err(format!(
            "{file} has changed since it was offered, so it was not run. Read it, then send \
             `{PERSON_RUNS} {file}` to run it as it is now."
        ));
    }
    // The person's own: the `kerf` it calls acts as them.
    execute(
        directory,
        &shown(directory, &path),
        &[],
        None,
        Some(stop),
        &[
            (super::ACTING_AS, None),
            (super::ACTING_IN, None),
            (crate::worker::WORKER_ENDPOINT_ENV, None),
        ],
        false,
        None,
    )
    .map_err(|error| error.message)
}

/// Whether `kerfd` has already initialized state in `directory` (so querying proposals will
/// not spawn a fresh daemon or normalize `project.kerf` on read-only script runs).
fn has_runtime_state(directory: &Path, endpoint: &kerf_runtime::EndpointAddress) -> bool {
    endpoint.as_path().is_some_and(Path::exists)
        || directory.join(".kerfd.sock").exists()
        || directory.join(".kerf-runtime.journal").exists()
        || directory.join(".kerf-runtime.checkpoint.json").exists()
}

/// RAII temporary scratch directory inside `.kerf/cache/py-tmp/` (or user cache dir if `.kerf`
/// or `.kerf/cache` is symlinked) cleaned up when the script exits.
struct IsolatedTmp(Option<PathBuf>);

impl IsolatedTmp {
    fn new(project: &Path) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let run_name = format!(
            "run-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let safe_project_tmp = || -> Option<PathBuf> {
            let root = kerf_paths::canonicalize(project).ok()?;
            for rel in [".kerf", ".kerf/cache", ".kerf/cache/py-tmp"] {
                let candidate = project.join(rel);
                if let Ok(meta) = fs::symlink_metadata(&candidate) {
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        return None;
                    }
                    let real = kerf_paths::canonicalize(&candidate).ok()?;
                    if !real.starts_with(&root) {
                        return None;
                    }
                }
            }
            let base = project.join(".kerf/cache/py-tmp");
            fs::create_dir_all(&base).ok()?;
            let dir = base.join(&run_name);
            // Exclusive leaf creation ensures an existing symlink or pre-created directory
            // cannot redirect writes.
            fs::create_dir(&dir).ok()?;
            if fs::symlink_metadata(&dir).ok()?.file_type().is_symlink() {
                return None;
            }
            let real = kerf_paths::canonicalize(&dir).ok()?;
            real.starts_with(&root).then_some(dir)
        };
        if let Some(dir) = safe_project_tmp() {
            return Self(Some(dir));
        }
        if let Some(base) = kerf_paths::cache_dir() {
            let parent = base.join("py-tmp");
            if fs::create_dir_all(&parent).is_ok() {
                let dir = parent.join(&run_name);
                if fs::create_dir(&dir).is_ok() {
                    return Self(Some(dir));
                }
            }
        }
        Self(None)
    }

    fn path(&self) -> Option<&Path> {
        self.0.as_deref()
    }
}

impl Drop for IsolatedTmp {
    fn drop(&mut self) {
        if let Some(dir) = self.0.take() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

/// Zero-`unsafe` Python bootstrap that applies OS POSIX `setrlimit` caps (`RLIMIT_CPU`,
/// `RLIMIT_FSIZE`, `RLIMIT_CORE`, `RLIMIT_NOFILE`) inside the child Python process while
/// preserving `KERF_WORKER_ENDPOINT` before executing the user script via `runpy.run_path`.
const SANDBOX_BOOTSTRAP: &str = r#"import os, runpy, sys
_kerf_worker_endpoint = os.environ.get('KERF_WORKER_ENDPOINT')
try:
    import resource
    def _cap(res, soft, hard):
        try:
            cur_s, cur_h = resource.getrlimit(res)
            if cur_h != resource.RLIM_INFINITY:
                hard = min(hard, cur_h)
            if cur_s != resource.RLIM_INFINITY:
                soft = min(soft, cur_s)
            soft = min(soft, hard)
            resource.setrlimit(res, (soft, hard))
        except (OSError, ValueError):
            pass
    cpu = int(sys.argv[1])
    fsize = int(sys.argv[2])
    nofile = int(sys.argv[3])
    _cap(resource.RLIMIT_CPU, cpu, cpu + 5)
    _cap(resource.RLIMIT_FSIZE, fsize, fsize)
    _cap(resource.RLIMIT_CORE, 0, 0)
    _cap(resource.RLIMIT_NOFILE, nofile, nofile)
except ImportError:
    pass
if _kerf_worker_endpoint:
    os.environ['KERF_WORKER_ENDPOINT'] = _kerf_worker_endpoint
target = sys.argv[4]
sys.argv = [target] + sys.argv[5:]
script_dir = os.path.dirname(os.path.abspath(target))
if script_dir:
    if sys.path and sys.path[0] == '':
        sys.path[0] = script_dir
    elif script_dir not in sys.path:
        sys.path.insert(0, script_dir)
runpy.run_path(target, run_name='__main__')
"#;

#[cfg(unix)]
const SANDBOX_ZYGOTE: &str = r#"import atexit, json, os, resource, runpy, select, signal, sys, time, traceback

# Pre-import kpy core before forking so children inherit compiled bytecode via CoW with
# zero open sockets or background threads.
try:
    import kpy  # noqa: F401
    import kpy.project  # noqa: F401
except Exception:
    pass

_sig_r, _sig_w = os.pipe()
os.set_blocking(_sig_r, False)
os.set_blocking(_sig_w, False)
signal.signal(signal.SIGCHLD, lambda _s, _f: None)
signal.set_wakeup_fd(_sig_w, warn_on_full_buffer=False)

def _cap(res, soft, hard):
    try:
        cur_s, cur_h = resource.getrlimit(res)
        if cur_h != resource.RLIM_INFINITY:
            hard = min(hard, cur_h)
        if cur_s != resource.RLIM_INFINITY:
            soft = min(soft, cur_s)
        soft = min(soft, hard)
        resource.setrlimit(res, (soft, hard))
    except (OSError, ValueError):
        pass

def _kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

def _drain_pipe(fd):
    while True:
        try:
            if not os.read(fd, 4096):
                break
        except BlockingIOError:
            break
        except OSError:
            break

sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()

_stdin_fd = sys.stdin.fileno()
_buf = b""

def _read_line():
    global _buf
    while b"\n" not in _buf:
        chunk = os.read(_stdin_fd, 65536)
        if not chunk:
            return None
        _buf += chunk
    line, _buf = _buf.split(b"\n", 1)
    return line.decode("utf-8", errors="replace")

while True:
    raw = _read_line()
    if raw is None:
        break
    raw = raw.strip()
    if not raw or raw == "cancel":
        continue
    req = json.loads(raw)
    target = req["target"]
    args = req["args"]
    tmpdir = req.get("tmpdir")
    show_images = req.get("show_images")
    cpu = int(req["cpu"])
    fsize = int(req["fsize"])
    nofile = int(req["nofile"])
    out_path = req["stdout"]
    err_path = req["stderr"]
    timeout_s = float(req["timeout"])
    _drain_pipe(_sig_r)
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        code = 0
        try:
            signal.set_wakeup_fd(-1)
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            os.close(_sig_r)
            os.close(_sig_w)
            try:
                os.setsid()
            except OSError:
                pass
            _cap(resource.RLIMIT_CPU, cpu, cpu + 5)
            _cap(resource.RLIMIT_FSIZE, fsize, fsize)
            _cap(resource.RLIMIT_CORE, 0, 0)
            _cap(resource.RLIMIT_NOFILE, nofile, nofile)
            if tmpdir:
                os.environ["TMPDIR"] = tmpdir
                os.environ["TEMP"] = tmpdir
                os.environ["TMP"] = tmpdir
            if show_images:
                os.environ["KERF_SHOW_IMAGES_FILE"] = show_images
            else:
                os.environ.pop("KERF_SHOW_IMAGES_FILE", None)
            devnull = os.open(os.devnull, os.O_RDONLY)
            out_fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            err_fd = os.open(err_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.dup2(devnull, 0)
            os.dup2(out_fd, 1)
            os.dup2(err_fd, 2)
            os.close(devnull)
            os.close(out_fd)
            os.close(err_fd)
            sys.argv = [target] + list(args)
            script_dir = os.path.dirname(os.path.abspath(target))
            if script_dir:
                if sys.path and sys.path[0] == "":
                    sys.path[0] = script_dir
                elif script_dir not in sys.path:
                    sys.path.insert(0, script_dir)
            runpy.run_path(target, run_name="__main__")
        except SystemExit as exc:
            if exc.code is None:
                code = 0
            elif isinstance(exc.code, int):
                code = exc.code
            else:
                sys.stderr.write(f"{exc.code}\n")
                code = 1
        except BaseException:
            traceback.print_exc()
            code = 1
        finally:
            try:
                atexit._run_exitfuncs()
            except BaseException:
                pass
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except BaseException:
                pass
        os._exit(code & 0xFF)
    deadline = time.monotonic() + timeout_s
    timed_out = False
    cancelled = False
    exit_code = None
    while True:
        wpid, status = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            if os.WIFEXITED(status):
                exit_code = os.WEXITSTATUS(status)
            elif os.WIFSIGNALED(status):
                exit_code = -os.WTERMSIG(status)
            else:
                exit_code = 1
            break
        rem = deadline - time.monotonic()
        if rem <= 0:
            timed_out = True
            _kill_group(pid)
            os.waitpid(pid, 0)
            break
        if _buf:
            cancelled = True
            _kill_group(pid)
            os.waitpid(pid, 0)
            break
        try:
            rlist, _, _ = select.select([_sig_r, _stdin_fd], [], [], rem)
        except InterruptedError:
            continue
        if _sig_r in rlist:
            _drain_pipe(_sig_r)
        if _stdin_fd in rlist:
            chunk = os.read(_stdin_fd, 4096)
            if not chunk or b"cancel" in chunk:
                cancelled = True
                _kill_group(pid)
                os.waitpid(pid, 0)
                if not chunk:
                    sys.exit(0)
                break
            _buf += chunk
    sys.stdout.write(json.dumps({
        "exit": exit_code,
        "timedOut": timed_out,
        "cancelled": cancelled,
    }) + "\n")
    sys.stdout.flush()
"#;

#[cfg(unix)]
#[derive(PartialEq, Eq)]
struct ZygoteKey {
    program: OsString,
    cwd: PathBuf,
    envs: Vec<(OsString, Option<OsString>)>,
}

/// Resident pre-forking Python sandbox worker (Unix) that keeps `kpy` imported in memory
/// while isolating every script execution in a fresh `os.fork()` child with OS `setrlimit` caps.
#[cfg(unix)]
pub(crate) struct PythonZygote {
    key: ZygoteKey,
    _sidecar: Sidecar,
    stdin: Arc<Mutex<std::process::ChildStdin>>,
    stdout: std::io::BufReader<std::process::ChildStdout>,
}

#[cfg(not(unix))]
pub(crate) struct PythonZygote;

#[cfg(unix)]
enum ZygoteRun {
    Ran {
        exit_code: Option<i32>,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    TimedOut,
    Cancelled,
}

#[cfg(unix)]
fn zygote_disabled() -> bool {
    matches!(
        std::env::var("KERF_PYTHON_NO_ZYGOTE")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

#[cfg(unix)]
impl PythonZygote {
    fn spawn(
        key: ZygoteKey,
        directory: &Path,
        program: &std::ffi::OsStr,
        envs: &[(OsString, Option<OsString>)],
    ) -> Option<Self> {
        use std::io::BufRead;
        use std::process::Stdio;
        let mut cmd = Command::new(program);
        cmd.current_dir(directory);
        for (k, v) in envs {
            match v {
                Some(val) => {
                    cmd.env(k, val);
                }
                None => {
                    cmd.env_remove(k);
                }
            }
        }
        cmd.args(["-u", "-c", SANDBOX_ZYGOTE])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut sidecar = Sidecar::start_uncancellable(&mut cmd).ok()?;
        let stdin = sidecar.stdin.take()?;
        let mut stdout = std::io::BufReader::new(sidecar.stdout.take()?);
        let mut ready_line = String::new();
        let read_ok = stdout.read_line(&mut ready_line).ok().unwrap_or(0) > 0;
        let ready = read_ok
            && serde_json::from_str::<Value>(ready_line.trim())
                .ok()
                .and_then(|v| v.get("ready").and_then(Value::as_bool))
                == Some(true);
        if !ready {
            sidecar.kill();
            return None;
        }
        Some(Self {
            key,
            _sidecar: sidecar,
            stdin: Arc::new(Mutex::new(stdin)),
            stdout,
        })
    }

    fn run_script(
        &mut self,
        shown: &str,
        args: &[String],
        tmpdir: &Path,
        show_images_manifest: Option<&Path>,
        timeout: Duration,
        stop: Option<&CancellationToken>,
    ) -> Option<ZygoteRun> {
        use std::io::{BufRead, Write};
        if stop.is_some_and(CancellationToken::is_cancelled) {
            return Some(ZygoteRun::Cancelled);
        }
        let stdout_path = tmpdir.join(".kerf-stdout");
        let stderr_path = tmpdir.join(".kerf-stderr");
        let req = json!({
            "target": shown,
            "args": args,
            "tmpdir": tmpdir.to_string_lossy(),
            "show_images": show_images_manifest.map(|p| p.to_string_lossy().into_owned()),
            "cpu": timeout.as_secs(),
            "fsize": SANDBOX_MAX_FILE_BYTES,
            "nofile": SANDBOX_MAX_NOFILE,
            "stdout": stdout_path.to_string_lossy(),
            "stderr": stderr_path.to_string_lossy(),
            "timeout": timeout.as_secs_f64(),
        });
        let mut line = serde_json::to_vec(&req).ok()?;
        line.push(b'\n');
        {
            let mut stdin = self.stdin.lock().unwrap_or_else(PoisonError::into_inner);
            if stdin.write_all(&line).is_err() || stdin.flush().is_err() {
                return None;
            }
        }
        // Only spawn a cancel-watcher thread if a cancellation token is supplied; wake it
        // immediately via Condvar when the child finishes so there is zero exit latency.
        let done_signal = stop.map(|token| {
            let pair = Arc::new((Mutex::new(false), Condvar::new()));
            let pair_bg = pair.clone();
            let stdin_bg = self.stdin.clone();
            let token_bg = token.clone();
            let handle = thread::spawn(move || {
                let (lock, cvar) = &*pair_bg;
                let mut done = lock.lock().unwrap_or_else(PoisonError::into_inner);
                while !*done {
                    if token_bg.is_cancelled() {
                        let mut stdin = stdin_bg.lock().unwrap_or_else(PoisonError::into_inner);
                        let _ = stdin.write_all(b"cancel\n");
                        let _ = stdin.flush();
                        break;
                    }
                    let (guard, _) = cvar
                        .wait_timeout(done, Duration::from_millis(25))
                        .unwrap_or_else(PoisonError::into_inner);
                    done = guard;
                }
            });
            (pair, handle)
        });
        let mut resp_line = String::new();
        let bytes = self.stdout.read_line(&mut resp_line).ok().unwrap_or(0);
        if let Some((pair, handle)) = done_signal {
            {
                let mut done = pair.0.lock().unwrap_or_else(PoisonError::into_inner);
                *done = true;
                pair.1.notify_all();
            }
            let _ = handle.join();
        }
        if bytes == 0 {
            return None;
        }
        let resp: Value = serde_json::from_str(resp_line.trim()).ok()?;
        if resp.get("cancelled").and_then(Value::as_bool) == Some(true) {
            return Some(ZygoteRun::Cancelled);
        }
        if resp.get("timedOut").and_then(Value::as_bool) == Some(true) {
            return Some(ZygoteRun::TimedOut);
        }
        let exit_code = resp.get("exit").and_then(Value::as_i64).map(|c| c as i32);
        let stdout = fs::read(&stdout_path).unwrap_or_default();
        let stderr = fs::read(&stderr_path).unwrap_or_default();
        Some(ZygoteRun::Ran {
            exit_code,
            stdout,
            stderr,
        })
    }
}

/// Run the script `shown` names from `directory`, in it, and say what it did. It is started
/// with the variables `told` names set, or removed where they have no value: who it acts as
/// ([`super::ACTING_AS`]). When `sandboxed` is true, isolates `TMPDIR` inside `.kerf/cache/py-tmp`
/// and applies OS resource limits (`RLIMIT_CPU`, `RLIMIT_FSIZE`, `RLIMIT_CORE`, `RLIMIT_NOFILE`).
#[expect(
    clippy::too_many_arguments,
    reason = "script runner threads directory, target, args, timeout, cancel token, env overrides, sandbox flag, and optional zygote pool"
)]
fn execute(
    directory: &Path,
    shown: &str,
    args: &[String],
    timeout_seconds: Option<u64>,
    stop: Option<&CancellationToken>,
    told: &[(&str, Option<String>)],
    sandboxed: bool,
    zygote_slot: Option<&Arc<Mutex<Option<PythonZygote>>>>,
) -> Result<Value, McpError> {
    let timeout = Duration::from_secs(
        timeout_seconds
            .unwrap_or(DEFAULT_TIMEOUT_SECONDS)
            .clamp(1, MAX_TIMEOUT_SECONDS),
    );
    let started = SystemTime::now();
    let before = seen(directory);
    // It runs in the project folder, so it is named from there: the folder itself may be
    // a relative path, which would be read from inside it otherwise.
    let project = std::path::absolute(directory).unwrap_or_else(|_| directory.to_path_buf());
    let isolated_tmp = if sandboxed {
        Some(IsolatedTmp::new(&project))
    } else {
        None
    };
    let isolated_tmp_active = isolated_tmp.as_ref().is_some_and(|t| t.path().is_some());

    let show_images_manifest = isolated_tmp
        .as_ref()
        .and_then(IsolatedTmp::path)
        .map(|tmp_path| tmp_path.join(".kerf-show-images.jsonl"));

    // Fast path (Unix, sandboxed): fork from the router's pre-warmed PythonZygote so `kpy`
    // is inherited via CoW without re-parsing ~12k LOC per call while keeping full process
    // and RLIMIT isolation. Falls back seamlessly if busy, disabled, or non-standard Python.
    #[cfg(unix)]
    if sandboxed
        && !zygote_disabled()
        && let Some(slot) = zygote_slot
        && let Some(tmp_path) = isolated_tmp.as_ref().and_then(IsolatedTmp::path)
        && let Ok(mut guard) = slot.try_lock()
    {
        let base_cmd = python_command(Path::new(shown), &[], None, Some(&project), None);
        let program = base_cmd.get_program().to_os_string();
        let mut envs: Vec<(OsString, Option<OsString>)> = base_cmd
            .get_envs()
            .map(|(k, v)| (k.to_os_string(), v.map(std::ffi::OsStr::to_os_string)))
            .collect();
        for (name, value) in told {
            let key = OsString::from(name);
            envs.retain(|(k, _)| k != &key);
            envs.push((key, value.as_ref().map(OsString::from)));
        }
        envs.sort_by(|a, b| a.0.cmp(&b.0));
        let key = ZygoteKey {
            program: program.clone(),
            cwd: project.clone(),
            envs: envs.clone(),
        };
        let needs_spawn = guard.as_ref().is_none_or(|z| z.key != key);
        if needs_spawn {
            *guard = PythonZygote::spawn(key, directory, &program, &envs);
        }
        if let Some(zygote) = guard.as_mut() {
            match zygote.run_script(
                shown,
                args,
                tmp_path,
                show_images_manifest.as_deref(),
                timeout,
                stop,
            ) {
                Some(run) => {
                    drop(guard);
                    let shown_images = show_images_manifest
                        .as_deref()
                        .map(|manifest| collect_shown_images(&project, Some(tmp_path), manifest))
                        .unwrap_or_default();
                    drop(isolated_tmp);
                    let wrote = wrote(directory, &before, started);
                    let mut answer = json!({
                        "script": shown,
                        "wrote": wrote,
                        "sandbox": {
                            "isolatedTmp": isolated_tmp_active,
                            "rlimits": true,
                            "cpuLimitSeconds": timeout.as_secs(),
                            "maxFileBytes": SANDBOX_MAX_FILE_BYTES,
                        },
                    });
                    if !shown_images.is_empty() {
                        answer["images"] = json!(shown_images);
                    }
                    match run {
                        ZygoteRun::Ran {
                            exit_code,
                            stdout,
                            stderr,
                        } => {
                            answer["status"] = json!(if exit_code == Some(0) {
                                "ran"
                            } else {
                                "failed"
                            });
                            answer["exit"] = json!(exit_code);
                            answer["stdout"] = json!(tail(&stdout));
                            answer["stderr"] = json!(tail(&stderr));
                        }
                        ZygoteRun::Cancelled => {
                            answer["status"] = json!("stopped");
                            answer["error"] = json!("stopped before it ended");
                        }
                        ZygoteRun::TimedOut => {
                            answer["status"] = json!("timedOut");
                            answer["error"] = json!(format!(
                                "stopped after {}s; raise `timeoutSeconds` (at most {MAX_TIMEOUT_SECONDS}) \
                                 or do less in one script",
                                timeout.as_secs()
                            ));
                        }
                    }
                    return Ok(answer);
                }
                None => {
                    // Zygote died or failed unexpectedly; clear it and fall back to fresh spawn.
                    *guard = None;
                }
            }
        }
    }
    #[cfg(not(unix))]
    let _ = zygote_slot;

    let mut command = if sandboxed {
        let mut cmd = python_command(Path::new(shown), &[], None, Some(&project), None);
        // Replace the trailing script arg with `-c <SANDBOX_BOOTSTRAP> <cpu> <fsize> <nofile> <shown> <args...>`
        // while keeping `python_command`'s exact interpreter & PYTHONPATH/KERF_BIN setup.
        let program = cmd.get_program().to_os_string();
        let envs: Vec<(OsString, Option<OsString>)> = cmd
            .get_envs()
            .map(|(k, v)| (k.to_os_string(), v.map(std::ffi::OsStr::to_os_string)))
            .collect();
        let mut boxed = Command::new(program);
        for (k, v) in envs {
            match v {
                Some(val) => boxed.env(k, val),
                None => boxed.env_remove(k),
            };
        }
        boxed.args([
            "-c",
            SANDBOX_BOOTSTRAP,
            &timeout.as_secs().to_string(),
            &SANDBOX_MAX_FILE_BYTES.to_string(),
            &SANDBOX_MAX_NOFILE.to_string(),
            shown,
        ]);
        boxed.args(args);
        cmd = boxed;
        cmd
    } else {
        python_command(Path::new(shown), args, None, Some(&project), None)
    };
    command.current_dir(directory);
    for (name, value) in told {
        match value {
            Some(value) => command.env(name, value),
            None => command.env_remove(name),
        };
    }
    if let Some(tmp_path) = isolated_tmp.as_ref().and_then(IsolatedTmp::path) {
        command.env("TMPDIR", tmp_path);
        command.env("TEMP", tmp_path);
        command.env("TMP", tmp_path);
    }
    if let Some(manifest) = &show_images_manifest {
        command.env(SHOW_IMAGES_ENV, manifest);
    } else {
        command.env_remove(SHOW_IMAGES_ENV);
    }
    // It ends when it is done, when its time is up, or when it is stopped: whichever is first.
    // Condvar wakes the watchdog immediately on process exit (eliminating up to 50 ms idle wait).
    let ending = CancellationToken::new();
    let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
    let timed_out = Arc::new(AtomicBool::new(false));
    let watch = {
        let (ending, done_pair, timed_out) = (ending.clone(), done_pair.clone(), timed_out.clone());
        let stop = stop.cloned();
        let deadline = Instant::now() + timeout;
        thread::spawn(move || {
            let (lock, cvar) = &*done_pair;
            let mut done = lock.lock().unwrap_or_else(PoisonError::into_inner);
            while !*done {
                if stop.as_ref().is_some_and(CancellationToken::is_cancelled) {
                    return ending.cancel();
                }
                let now = Instant::now();
                if now >= deadline {
                    timed_out.store(true, Ordering::SeqCst);
                    return ending.cancel();
                }
                let step = (deadline - now).min(Duration::from_millis(50));
                let (guard, _) = cvar
                    .wait_timeout(done, step)
                    .unwrap_or_else(PoisonError::into_inner);
                done = guard;
            }
        })
    };
    let output = output_cancellable(&mut command, &ending);
    {
        let mut done = done_pair.0.lock().unwrap_or_else(PoisonError::into_inner);
        *done = true;
        done_pair.1.notify_all();
    }
    let _ = watch.join();
    let shown_images = show_images_manifest
        .as_deref()
        .map(|manifest| {
            collect_shown_images(
                &project,
                isolated_tmp.as_ref().and_then(IsolatedTmp::path),
                manifest,
            )
        })
        .unwrap_or_default();
    drop(isolated_tmp);
    let output = match output {
        Ok(output) => Some(output),
        Err(EngineError::Cancelled) => None,
        Err(error) => {
            return Err(McpError::new(
                McpCode::CapabilityUnavailable,
                format!(
                    "could not start Python (`{}`): {error}. Install Python 3 or set KERF_PYTHON.",
                    command.get_program().to_string_lossy()
                ),
            ))
        }
    };
    let wrote = wrote(directory, &before, started);
    let mut answer = json!({"script": shown, "wrote": wrote});
    if !shown_images.is_empty() {
        answer["images"] = json!(shown_images);
    }
    if sandboxed {
        answer["sandbox"] = json!({
            "isolatedTmp": isolated_tmp_active,
            "rlimits": cfg!(unix),
            "cpuLimitSeconds": timeout.as_secs(),
            "maxFileBytes": SANDBOX_MAX_FILE_BYTES,
        });
    }
    match output {
        Some(output) => {
            answer["status"] = json!(if output.status.success() {
                "ran"
            } else {
                "failed"
            });
            answer["exit"] = json!(output.status.code());
            answer["stdout"] = json!(tail(&output.stdout));
            answer["stderr"] = json!(tail(&output.stderr));
        }
        None if !timed_out.load(Ordering::SeqCst) => {
            answer["status"] = json!("stopped");
            answer["error"] = json!("stopped before it ended");
        }
        None => {
            answer["status"] = json!("timedOut");
            answer["error"] = json!(format!(
                "stopped after {}s; raise `timeoutSeconds` (at most {MAX_TIMEOUT_SECONDS}) \
                 or do less in one script",
                timeout.as_secs()
            ));
        }
    }
    Ok(answer)
}

/// Collect images recorded via `kpy.show_image(...)` into `manifest`, restricting paths to the
/// project directory or this run's isolated scratch directory and enforcing multimodal byte/count
/// budgets.
fn collect_shown_images(
    project: &Path,
    isolated_tmp: Option<&Path>,
    manifest: &Path,
) -> Vec<Value> {
    let Ok(raw) = fs::read_to_string(manifest) else {
        return Vec::new();
    };
    let proj_root = kerf_paths::canonicalize(project).ok();
    let tmp_root = isolated_tmp.and_then(|p| kerf_paths::canonicalize(p).ok());
    let mut images = Vec::new();
    let mut total_bytes = 0usize;
    for line in raw.lines() {
        if images.len() >= kerf_providers::MAX_TOOL_RESULT_IMAGES {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(raw_path) = entry.get("path").and_then(Value::as_str) else {
            continue;
        };
        let Ok(real) = kerf_paths::canonicalize(Path::new(raw_path)) else {
            continue;
        };
        let in_project = proj_root
            .as_ref()
            .is_some_and(|root| real.starts_with(root));
        let in_tmp = tmp_root.as_ref().is_some_and(|root| real.starts_with(root));
        if !in_project && !in_tmp {
            continue;
        }
        let media_type = match real.extension().and_then(|ext| ext.to_str()) {
            Some(ext) if ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg") => {
                "image/jpeg"
            }
            Some(ext) if ext.eq_ignore_ascii_case("png") => "image/png",
            _ => continue,
        };
        let Ok(meta) = fs::metadata(&real) else {
            continue;
        };
        let len = meta.len() as usize;
        if len == 0
            || len > kerf_providers::MAX_TOOL_RESULT_IMAGE_BYTES
            || total_bytes.saturating_add(len) > kerf_providers::MAX_TOOL_RESULT_TOTAL_IMAGE_BYTES
        {
            continue;
        }
        let Ok(bytes) = fs::read(&real) else {
            continue;
        };
        let display_path = if in_tmp {
            real.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| raw_path.to_owned())
        } else {
            // `real` has its links followed, so it is named against the root that has too:
            // the project as it was given may reach the same folder through a link.
            shown(proj_root.as_deref().unwrap_or(project), &real)
        };
        let mut item = json!({ "path": display_path });
        if let Some(label) = entry.get("label").and_then(Value::as_str)
            && !label.is_empty()
        {
            item["label"] = json!(label);
        }
        if inline_image_bytes(&mut item, &bytes, media_type).is_ok() {
            total_bytes += bytes.len();
            images.push(item);
        }
    }
    images
}

/// FNV-1a of `bytes`, folded to 32 bits: a short name for a script given none, the same for
/// the same source.
fn fnv1a(bytes: &[u8]) -> u32 {
    let hash = bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    (hash ^ (hash >> 32)) as u32
}

/// `path` as a result names it: relative to the project, with `/`.
fn shown(directory: &Path, path: &Path) -> String {
    path.strip_prefix(directory)
        .unwrap_or(path)
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// The file `relative` names inside `directory`; a path that leaves it is refused.
pub(crate) fn inside(directory: &Path, relative: &str) -> Result<PathBuf, String> {
    let path = Path::new(relative);
    let stays = !relative.trim().is_empty()
        && path
            .components()
            .all(|part| matches!(part, Component::Normal(_) | Component::CurDir));
    if !stays {
        return Err(format!(
            "`file` is a relative path inside the project, not {relative:?}"
        ));
    }
    let joined = directory.join(path);
    // A link in the project may point out of it.
    if let (Ok(real), Ok(root)) = (
        kerf_paths::canonicalize(&joined),
        kerf_paths::canonicalize(directory),
    ) && !real.starts_with(&root)
    {
        return Err(format!("`file` leads outside the project: {relative:?}"));
    }
    Ok(joined)
}

/// The end of what a script printed, as text.
fn tail(bytes: &[u8]) -> String {
    let text = String::from_utf8_lossy(bytes);
    if text.len() <= MAX_OUTPUT_BYTES {
        return text.into_owned();
    }
    let mut start = text.len() - MAX_OUTPUT_BYTES;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    format!("… (earlier output left out)\n{}", &text[start..])
}

type Seen = HashMap<PathBuf, (u64, Option<SystemTime>)>;

/// The project's files, each with its size and when it was last written.
fn seen_with_capacity(directory: &Path, capacity: usize) -> Seen {
    fn walk(folder: &Path, depth: usize, found: &mut Seen) {
        let Ok(entries) = fs::read_dir(folder) else {
            return;
        };
        for entry in entries.flatten() {
            if found.len() >= MAX_SEEN {
                return;
            }
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            // Kerf's own state (`.kerf/`, kerfd's journal) is not the script's work.
            let skipped = entry
                .file_name()
                .to_str()
                .is_some_and(|name| UNSEEN.contains(&name) || name.starts_with(".kerf"));
            if skipped {
                continue;
            }
            let path = entry.path();
            if kind.is_dir() {
                if depth < MAX_DEPTH {
                    walk(&path, depth + 1, found);
                }
            } else if let Ok(meta) = entry.metadata() {
                found.insert(path, (meta.len(), meta.modified().ok()));
            }
        }
    }
    let mut found = Seen::with_capacity(capacity);
    walk(directory, 0, &mut found);
    found
}

fn seen(directory: &Path) -> Seen {
    seen_with_capacity(directory, 64)
}

/// The files that are new or changed since `before`, taken at `started`, as results name
/// them. Where the project has more files than are looked at, the two looks may not be of
/// the same ones, so a file counts only if it was also written since.
fn wrote(directory: &Path, before: &Seen, started: SystemTime) -> Vec<String> {
    let partial = before.len() >= MAX_SEEN;
    let since = started
        .checked_sub(Duration::from_secs(2))
        .unwrap_or(started);
    let mut changed: Vec<String> = seen_with_capacity(directory, before.len())
        .into_iter()
        .filter(|(path, now)| before.get(path) != Some(now))
        .filter(|(_, (_, modified))| !partial || modified.is_some_and(|at| at >= since))
        .map(|(path, _)| shown(directory, &path))
        .collect();
    changed.sort();
    changed.truncate(MAX_WROTE);
    changed
}

/// The checkout this crate was built in (`crates/agent/kerf-tools`, three below it), whose
/// `sdk/python/` holds the SDK when Kerf is run from source.
fn checkout() -> Option<&'static Path> {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3)
}

/// The `kpy` Python package, carried in the program: an installed Kerf has no checkout beside
/// it, and a package no installer remembered to copy is one a script cannot import. A test holds
/// this list to the files of `sdk/python/kpy`.
const SDK_FILES: &[(&str, &str)] = &[
    (
        "kpy/__init__.py",
        include_str!("../../../../sdk/python/kpy/__init__.py"),
    ),
    (
        "kpy/_kernel_catalog.py",
        include_str!("../../../../sdk/python/kpy/_kernel_catalog.py"),
    ),
    (
        "kpy/_worker.py",
        include_str!("../../../../sdk/python/kpy/_worker.py"),
    ),
    (
        "kpy/contract.py",
        include_str!("../../../../sdk/python/kpy/contract.py"),
    ),
    (
        "kpy/env.py",
        include_str!("../../../../sdk/python/kpy/env.py"),
    ),
    (
        "kpy/geo.py",
        include_str!("../../../../sdk/python/kpy/geo.py"),
    ),
    (
        "kpy/glb.py",
        include_str!("../../../../sdk/python/kpy/glb.py"),
    ),
    (
        "kpy/kernel.py",
        include_str!("../../../../sdk/python/kpy/kernel.py"),
    ),
    (
        "kpy/music.py",
        include_str!("../../../../sdk/python/kpy/music.py"),
    ),
    (
        "kpy/posterior.py",
        include_str!("../../../../sdk/python/kpy/posterior.py"),
    ),
    (
        "kpy/project.py",
        include_str!("../../../../sdk/python/kpy/project.py"),
    ),
    (
        "kpy/sfx.py",
        include_str!("../../../../sdk/python/kpy/sfx.py"),
    ),
    (
        "kpy/sim.py",
        include_str!("../../../../sdk/python/kpy/sim.py"),
    ),
    (
        "kpy/solve.py",
        include_str!("../../../../sdk/python/kpy/solve.py"),
    ),
    (
        "kpy/vision.py",
        include_str!("../../../../sdk/python/kpy/vision.py"),
    ),
    (
        "kpy/world.py",
        include_str!("../../../../sdk/python/kpy/world.py"),
    ),
];

/// The folder in `cache` that holds the carried `kpy` package, written there once for each
/// version of it: the folder is named by what the files hold, so a newer Kerf writes its own
/// and an older one still running keeps the one it reads.
fn carried_sdk_in(cache: &Path) -> Option<PathBuf> {
    let mut hash = Sha256::new();
    for (rel, source) in SDK_FILES {
        hash.update(rel.as_bytes());
        hash.update([0]);
        hash.update(source.as_bytes());
        hash.update([0]);
    }
    let held = hex::encode(&hash.finalize()[..8]);
    let folder = cache.join("python-sdk").join(&held);
    // Held to what the program carries, not to its length alone: a module changed in the
    // cache is written again, not run.
    let whole = |folder: &Path| {
        SDK_FILES.iter().all(|(rel, source)| {
            fs::read(folder.join(rel)).is_ok_and(|kept| kept == source.as_bytes())
        })
    };
    if whole(&folder) {
        return Some(folder);
    }
    // Written beside it and moved into place, so a script started meanwhile never imports
    // half a package. Its own folder for each writer: two in one program, or a program
    // given the number of one that was stopped, never write into the same one.
    static WRITERS: AtomicU64 = AtomicU64::new(0);
    let making = cache.join("python-sdk").join(format!(
        ".{held}-{}-{}",
        std::process::id(),
        WRITERS.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| {
        if making.exists() {
            fs::remove_dir_all(&making)?;
        }
        fs::create_dir_all(making.join("kpy"))?;
        fs::create_dir_all(making.join("kerf"))?;
        for (rel, source) in SDK_FILES {
            fs::write(making.join(rel), source)?;
        }
        // One left unfinished by a program that was stopped, or changed since; one another
        // program finished meanwhile is kept.
        if folder.exists() && !whole(&folder) {
            fs::remove_dir_all(&folder)?;
        }
        fs::rename(&making, &folder)
    })();
    if written.is_err() {
        let _ = fs::remove_dir_all(&making);
    }
    // Another program may have written it first, or be moving its own into place just now:
    // what counts is that it is there.
    (0..20).find_map(|tried| {
        if tried > 0 {
            thread::sleep(Duration::from_millis(25));
        }
        whole(&folder).then(|| folder.clone())
    })
}

/// The folder that holds the `kpy` (and `kerf` alias) Python packages: `KERF_PYTHON_SDK`, the
/// checkout's `sdk/python/` when Kerf is run from source, one beside or above the running program,
/// the packages the program carries (written to Kerf's cache folder), or `./sdk/python`.
pub fn python_sdk_dir() -> Option<PathBuf> {
    let holds = |folder: PathBuf| {
        (folder.join("kpy").is_dir() || folder.join("kerf").is_dir())
            .then(|| kerf_paths::canonicalize(&folder).unwrap_or(folder))
    };
    if let Some(explicit) = std::env::var_os("KERF_PYTHON_SDK")
        && let Some(found) = holds(PathBuf::from(explicit))
    {
        return Some(found);
    }
    if let Some(found) = checkout().and_then(|root| holds(root.join("sdk/python"))) {
        return Some(found);
    }
    if let Ok(exe) = std::env::current_exe() {
        for above in exe.ancestors().skip(1).take(4) {
            if let Some(found) = holds(above.join("sdk/python")) {
                return Some(found);
            }
        }
    }
    if let Some(found) = kerf_paths::cache_dir().and_then(|cache| carried_sdk_in(&cache)) {
        return Some(found);
    }
    holds(PathBuf::from("sdk/python"))
}

fn venv_python(venv: &Path) -> Option<PathBuf> {
    ["bin/python3", "bin/python", "Scripts/python.exe"]
        .iter()
        .map(|relative| venv.join(relative))
        .find(|candidate| candidate.is_file())
}

/// The Python to run scripts with: `chosen`, `KERF_PYTHON`, the active virtual environment,
/// one in the checkout, then the one on `PATH`.
pub fn python_exe(chosen: Option<&Path>) -> PathBuf {
    if let Some(chosen) = chosen {
        return chosen.to_path_buf();
    }
    let said = |name: &str| {
        std::env::var(name)
            .ok()
            .filter(|value| !value.trim().is_empty())
    };
    if let Some(python) = said("KERF_PYTHON") {
        return PathBuf::from(python);
    }
    if let Some(python) = said("VIRTUAL_ENV").and_then(|venv| venv_python(Path::new(&venv))) {
        return python;
    }
    if let Some(root) = checkout() {
        let above = root.parent().map(|parent| parent.join("venv"));
        for venv in [Some(root.join("venv")), Some(root.join(".venv")), above]
            .into_iter()
            .flatten()
        {
            if let Some(python) = venv_python(&venv) {
                return python;
            }
        }
    }
    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
}

/// The `kerf` program the SDK stages proposals and asks the engine with: the running program
/// when it is `kerf` (`kerf run`), else `KERF_BIN`, else the one beside the running program.
fn kerf_bin() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok();
    let name = if cfg!(windows) { "kerf.exe" } else { "kerf" };
    // `kerf run` works with the `kerf` that runs it, whatever the environment names.
    if let Some(exe) = exe
        .as_ref()
        .filter(|exe| exe.file_name().is_some_and(|file| file == name))
    {
        return Some(exe.clone());
    }
    if let Some(named) = std::env::var_os("KERF_BIN").map(PathBuf::from)
        && named.is_file()
    {
        return Some(named);
    }
    let exe = exe?;
    // A test program is in `deps`, one below the programs built with it.
    exe.ancestors()
        .skip(1)
        .take(2)
        .map(|folder| folder.join(name))
        .find(|candidate| candidate.is_file())
}

/// Python running `script` with `args`, the SDK on its `PYTHONPATH`, and told the `kerf`
/// program, the project folder, and kerfd it works with.
pub fn python_command(
    script: &Path,
    args: &[String],
    python: Option<&Path>,
    project: Option<&Path>,
    kerfd: Option<&Path>,
) -> Command {
    // A relative name that starts with `-` would be read by Python as a flag.
    let script = if script.is_relative() && script.to_str().is_some_and(|s| s.starts_with('-')) {
        Path::new(".").join(script)
    } else {
        script.to_path_buf()
    };
    let mut command = Command::new(python_exe(python));
    command.arg(script).args(args);
    if let Some(sdk) = python_sdk_dir() {
        let mut paths = vec![sdk];
        if let Some(existing) = std::env::var_os("PYTHONPATH") {
            paths.extend(std::env::split_paths(&existing).filter(|p| !p.as_os_str().is_empty()));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            command.env("PYTHONPATH", joined);
        }
    }
    if let Some(kerf) = kerf_bin() {
        command.env("KERF_BIN", kerf);
    }
    if let Some(project) = project {
        command.env("KERF_PROJECT_DIR", OsString::from(project));
    }
    if let Some(kerfd) = kerfd {
        command.env("KERFD_BIN", kerfd);
    }
    command
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An installed Kerf has only what the program carries: it is the whole of
    /// `sdk/python/kpy`, file for file, so a module added there is carried too.
    #[test]
    fn the_program_carries_the_whole_python_package() {
        let cache = tempfile::tempdir().expect("a folder");
        let carried = carried_sdk_in(cache.path()).expect("the package is written");
        let read = |folder: &Path| -> BTreeMap<String, Vec<u8>> {
            fs::read_dir(folder)
                .expect("the package's folder")
                .map(|entry| entry.expect("an entry").path())
                .filter(|path| path.extension().is_some_and(|e| e == "py"))
                .map(|path| {
                    let name = path.file_name().expect("a name").to_string_lossy();
                    (name.into_owned(), fs::read(&path).expect("a module"))
                })
                .collect()
        };
        let source_kpy = checkout().expect("the checkout").join("sdk/python/kpy");
        assert_eq!(read(&carried.join("kpy")), read(&source_kpy));
        // A module changed in the cache is put back as carried, whoever asks and however
        // many at once, and nothing of the writing is left beside it.
        let module = carried.join("kpy/glb.py");
        let changed = fs::read(&module).expect("a module").to_ascii_uppercase();
        fs::write(&module, changed).expect("the module is changed");
        let asked: Vec<_> = (0..8)
            .map(|_| {
                let cache = cache.path().to_path_buf();
                thread::spawn(move || carried_sdk_in(&cache))
            })
            .collect();
        for one in asked {
            assert_eq!(one.join().expect("it answers"), Some(carried.clone()));
        }
        assert_eq!(read(&carried.join("kpy")), read(&source_kpy));
        let beside: Vec<_> = fs::read_dir(cache.path().join("python-sdk"))
            .expect("the cache")
            .map(|entry| entry.expect("an entry").path())
            .collect();
        assert_eq!(beside, vec![carried]);
    }

    #[test]
    fn collect_shown_images_confines_paths_and_inlines_images() {
        let project = tempfile::tempdir().expect("project");
        let outside = tempfile::tempdir().expect("outside");
        let tmp = IsolatedTmp::new(project.path());
        let tmp_dir = tmp.path().expect("isolated tmp");

        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 80)
            .encode(&[255u8, 0, 0], 1, 1, image::ExtendedColorType::Rgb8)
            .expect("encode jpeg");

        let proj_img = project.path().join("diag.jpg");
        let tmp_img = tmp_dir.join("plot.jpg");
        let outside_img = outside.path().join("secret.jpg");
        fs::write(&proj_img, &jpeg).expect("write proj img");
        fs::write(&tmp_img, &jpeg).expect("write tmp img");
        fs::write(&outside_img, &jpeg).expect("write outside img");

        let manifest = tmp_dir.join(".kerf-show-images.jsonl");
        fs::write(
            &manifest,
            format!(
                "{}\n{}\n{}\n",
                json!({"path": proj_img, "label": "in-project"}),
                json!({"path": tmp_img, "label": "in-tmp"}),
                json!({"path": outside_img, "label": "must-reject"}),
            ),
        )
        .expect("write manifest");

        let collected = collect_shown_images(project.path(), Some(tmp_dir), &manifest);
        assert_eq!(
            collected.len(),
            2,
            "outside image must be rejected: {collected:?}"
        );
        assert_eq!(collected[0]["label"], "in-project");
        assert_eq!(collected[0]["path"], "diag.jpg");
        assert_eq!(collected[0]["mediaType"], "image/jpeg");
        assert_eq!(collected[1]["label"], "in-tmp");
        assert_eq!(collected[1]["path"], "plot.jpg");

        let mut payload = json!({"images": collected});
        let extracted = kerf_providers::take_inline_images(&mut payload, "imageIndex");
        assert_eq!(extracted.len(), 2);
        assert_eq!(extracted[0].media_type, "image/jpeg");
        assert_eq!(extracted[1].media_type, "image/jpeg");
    }
}
