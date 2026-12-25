//! Gauge chat on the person's own Codex.
//!
//! Each turn runs the installed, unmodified `codex` CLI headless (`codex exec --json`)
//! with this project's `gauge-mcp` added to its MCP servers on the command line: nothing is
//! written to Codex's own configuration. Codex signs in through its own flow and Gauge never
//! sees the account's credentials; the usage counts against that account.
//!
//! Codex keeps its own tools, held by its own sandbox to what the chat's permission mode
//! allows (`sandbox`): it reads the project and the web in every mode, writes in the
//! project (and the system's temporary folders) once edits are accepted, and nowhere
//! else. A turn has nobody to answer an approval, so Codex is told never to ask: what its
//! sandbox does not allow fails.
//!
//! Its shell comes with it in every mode, where Claude Code's waits for the mode that
//! allows all: Codex reads files through its shell and has no other way to. So a command
//! it runs, a script included, runs inside that sandbox (no writes while asking, the
//! project alone and no network while accepting edits) without the person's Run, which
//! Gauge's own `run` tool, unsandboxed, still waits for. It reads the whole disk, as a
//! terminal's Codex does.
//!
//! `codex exec` takes one request and ends: a message sent while a turn runs is not heard
//! by it, and becomes the next turn.

use crate::backend::Driver;
use crate::program::{result_summary_of, Abort};
use crate::server::{
    self, find_gauge_mcp, valid_external_server_name, ExternalMcpServer, ExternalMcpTransport,
    McpProgram, NAME as SERVER,
};
use crate::{
    summarize_targets, AgentEvent, Backend, BackendError, Capabilities, ProviderRef,
    ToolResultSummary,
};
use gauge_protocol::permissions::{Mode, Permissions, MODE_VARIABLE};
use gauge_sidecar::Sidecar;
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;

/// The most of Codex's error output kept for a failed turn.
const MAX_STDERR_BYTES: usize = 4 * 1024;

/// What Codex is told about working in the editor, beyond the instructions `gauge-mcp`
/// gives every client.
fn editor_guide() -> String {
    format!(
        "You are Gauge's chat, working in the person's open Gauge editor \
through the gauge MCP tools ({}) plus any external MCP servers configured by the user. \
{EDITOR_GUIDE}",
        server::tools_said()
    )
}

const EDITOR_GUIDE: &str = "Edits you stage are proposals: \
the timeline shows them as they grow and the person accepts or rejects them in Gauge. Change \
the project only through the gauge tools, never by writing project.gauge yourself. Author 3D \
and 4D worlds as Python with the gauge `script` tool. Your own tools are held to what the \
chat's mode allows: you read the project and the web always and write files in the project \
once edits are accepted. Keep replies short: say what you changed and where.";

/// A chat on the person's own Codex: one conversation, a turn at a time.
pub struct CodexSession {
    codex: PathBuf,
    directory: PathBuf,
    server: McpProgram,
    gauged: PathBuf,
    /// Optional user-configured external MCP servers (`~/.gauge/mcp.json` and `.gauge/mcp.json`).
    external_mcp: BTreeMap<String, ExternalMcpServer>,
    /// What the next turn may do without asking; none is the person's file's say.
    permissions: Option<Mode>,
    model: Option<String>,
    /// Codex's own thread, resumed for each follow-up turn.
    session: Option<String>,
    abort: Abort,
}

impl CodexSession {
    pub fn new(directory: &Path, gauged: &Path, model: Option<String>) -> Result<Self, String> {
        let codex = find_codex().ok_or(
            "Codex isn't installed. Install it (npm install -g @openai/codex), sign in by \
             running `codex` once in a terminal, then try again.",
        )?;
        let server = find_gauge_mcp(gauged).ok_or(
            "Gauge's tools (gauge-mcp) weren't found. Build them (cargo build -p gauge-mcp) or \
             set GAUGE_MCP_BIN.",
        )?;
        Ok(Self {
            codex,
            directory: directory.to_path_buf(),
            server,
            gauged: gauged.to_path_buf(),
            external_mcp: BTreeMap::new(),
            permissions: None,
            model: model.filter(|model| !model.trim().is_empty() && model != "default"),
            session: None,
            abort: Abort::default(),
        })
    }

    /// Attach user-configured external MCP servers alongside Gauge's own MCP server.
    pub fn with_external_mcp(mut self, servers: BTreeMap<String, ExternalMcpServer>) -> Self {
        self.external_mcp = servers;
        self
    }

    pub(crate) fn abort_handle(&self) -> Abort {
        self.abort.clone()
    }

    /// Go on in Codex's thread `id`, kept from an earlier launch.
    pub(crate) fn resume(&mut self, id: String) {
        self.session = Some(id).filter(|id| !id.trim().is_empty());
    }

    /// Codex's own thread, once a turn has named it.
    pub(crate) fn session(&self) -> Option<&str> {
        self.session.as_deref()
    }

    pub(crate) fn set_permissions(&mut self, mode: Option<Mode>) {
        self.permissions = mode;
    }

    /// The mode the next turn runs in: the one chosen beside the composer, or the
    /// person's file's. A file that does not read lets nothing more through.
    fn mode(&self) -> Mode {
        self.permissions.unwrap_or_else(|| {
            Permissions::load()
                .map(|permissions| permissions.mode)
                .unwrap_or_default()
        })
    }

    fn command(&self) -> Command {
        let mut command = Command::new(&self.codex);
        command
            .current_dir(&self.directory)
            .args(arguments(
                &self.server,
                &self.directory,
                &self.gauged,
                &self.external_mcp,
                self.mode(),
                self.model.as_deref(),
                self.session.as_deref(),
                &forwarded(std::env::vars_os().filter_map(|(name, _)| name.into_string().ok())),
            ))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    /// One turn: `text` goes to Codex and its events come back as the built-in agent's.
    /// Codex runs as a sidecar, as Claude Code does: stopping the turn stops it and the
    /// `gauge-mcp` it started.
    pub(crate) fn run_with_events(
        &mut self,
        text: &str,
        mut emit: impl FnMut(AgentEvent),
    ) -> Result<(), BackendError> {
        self.abort.begin();
        let mut codex = Sidecar::start(&mut self.command())
            .map_err(|error| BackendError::TurnFailed(format!("Could not start Codex: {error}")))?;
        self.abort.runs(codex.stopper());
        let read = read(&mut codex, text, &mut emit);
        if read.is_err() {
            codex.kill();
        }
        let status = codex
            .wait()
            .map_err(|error| BackendError::TurnFailed(error.to_string()));
        let aborted = self.abort.over();
        let (mut stream, errors) = match read {
            Ok(read) => read,
            Err(_) if aborted => {
                emit(AgentEvent::Aborted);
                return Ok(());
            }
            Err(error) => return Err(BackendError::TurnFailed(error)),
        };
        let status = status?;
        let errors = errors.join().unwrap_or_default();
        // A thread gone on in names itself as a new one does. One that did not is one
        // this Codex no longer has (the project came from elsewhere, or its sessions
        // were cleared): it is let go, and the turn is said to be one to start afresh.
        let lost = self.session.is_some() && stream.session.is_none() && !aborted;
        if let Some(session) = stream.session.take() {
            self.session = Some(session);
        }
        if lost {
            self.session = None;
            return Err(BackendError::RestoredSessionLost(failed_turn(
                stream
                    .failure
                    .as_deref()
                    .or(stream.error.as_deref())
                    .filter(|error| !error.is_empty())
                    .unwrap_or(&stopped(status.code(), &errors)),
            )));
        }
        if aborted {
            emit(AgentEvent::Aborted);
            return Ok(());
        }
        if let Some(failure) = stream.failure {
            return Err(BackendError::TurnFailed(failed_turn(&failure)));
        }
        match (stream.completed, stream.said) {
            (true, said) => {
                emit(AgentEvent::Done {
                    text: said.unwrap_or_default(),
                });
                Ok(())
            }
            (false, _) => Err(BackendError::TurnFailed(failed_turn(
                stream
                    .error
                    .as_deref()
                    .filter(|error| !error.is_empty())
                    .unwrap_or(&stopped(status.code(), &errors)),
            ))),
        }
    }
}

/// Send `text` to `codex` on its stdin, which it reads to the end as the request, and read
/// its events to the end; with what it said on stderr, once that has ended too.
fn read(
    codex: &mut Sidecar,
    text: &str,
    emit: &mut impl FnMut(AgentEvent),
) -> Result<(Stream, thread::JoinHandle<String>), String> {
    let stdout = codex.stdout.take().ok_or("Codex has no output")?;
    let mut stderr = codex.stderr.take().ok_or("Codex has no error output")?;
    let errors = thread::spawn(move || {
        let mut text = String::new();
        let _ = stderr.read_to_string(&mut text);
        text
    });
    if let Some(mut stdin) = codex.stdin.take() {
        stdin
            .write_all(text.as_bytes())
            .and_then(|()| stdin.flush())
            .map_err(|error| format!("Could not send the request to Codex: {error}"))?;
        // Dropped here: the end of its stdin is the end of the request.
    }
    let mut stream = Stream::default();
    for line in BufReader::new(stdout).lines() {
        let Ok(line) = line else { break };
        // What is not one of its events (a log line) says nothing here.
        if let Ok(event) = serde_json::from_str::<Event>(&line) {
            stream.read(event, emit);
        }
    }
    Ok((stream, errors))
}

/// Codex's sandbox for a turn in `mode`: it reads everywhere its own rules allow and writes
/// nowhere, or writes in the folder it runs in, the project.
fn sandbox(mode: Mode) -> &'static str {
    if mode.own_tools().writes_project {
        "workspace-write"
    } else {
        "read-only"
    }
}

/// A string as TOML writes it, for a `-c key=value` override.
/// The longest a Gauge tool may take: a making's longest wait, and some.
const TOOL_TIMEOUT_SECONDS: u32 = 1500;
const STARTUP_TIMEOUT_SECONDS: u32 = 60;

/// The variables of `names` Gauge's server is to have. Codex starts a server with a few
/// of its own (`HOME`, `PATH`, `TMPDIR`…) and no more, where Claude Code hands on all:
/// without these the server looks for the editor's runtime in another folder than the
/// editor keeps it in, and has none of Gauge's settings, service keys or libraries.
/// They go by name, so no value is on the command line.
fn forwarded(names: impl Iterator<Item = String>) -> Vec<String> {
    const NAMED: [&str; 8] = [
        "LD_LIBRARY_PATH",
        "LOCALAPPDATA",
        "APPDATA",
        "USERPROFILE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
    ];
    let mut names: Vec<String> = names
        .filter(|name| name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .filter(|name| {
            let upper = name.to_ascii_uppercase();
            // The two the server is given outright.
            upper != "GAUGED_BIN"
                && upper != MODE_VARIABLE
                && (NAMED.contains(&upper.as_str())
                    || ["GAUGE_", "XDG_", "DYLD_"]
                        .iter()
                        .any(|prefix| upper.starts_with(prefix))
                    || ["_KEY", "_BASE_URL"].iter().any(|end| upper.ends_with(end)))
        })
        .collect();
    names.sort();
    names
}

fn toml(text: &str) -> String {
    // A JSON string is a TOML basic string: the same quotes and escapes.
    Value::String(text.to_owned()).to_string()
}

fn toml_inline_table(entries: &BTreeMap<String, String>) -> String {
    let pairs = entries
        .iter()
        .map(|(key, value)| format!("{}={}", toml(key), toml(value)))
        .collect::<Vec<_>>()
        .join(",");
    format!("{{{pairs}}}")
}

/// Codex's command line for one turn. Everything is an override of its configuration
/// (`-c`), which a resumed thread takes as a new one does.
#[expect(
    clippy::too_many_arguments,
    reason = "codex exec CLI flags stay separate for unit testing"
)]
fn arguments(
    server: &McpProgram,
    directory: &Path,
    gauged: &Path,
    external_mcp: &BTreeMap<String, ExternalMcpServer>,
    mode: Mode,
    model: Option<&str>,
    session: Option<&str>,
    forwarded: &[String],
) -> Vec<String> {
    let mut server_args: Vec<String> = server.args.iter().map(|arg| (*arg).to_owned()).collect();
    server_args.extend(["--dir".to_owned(), directory.to_string_lossy().into_owned()]);
    let server_args = server_args
        .iter()
        .map(|arg| toml(arg))
        .collect::<Vec<_>>()
        .join(",");
    let overrides = [
        format!("sandbox_mode={}", toml(sandbox(mode))),
        // Nobody is there to approve: what the sandbox does not allow fails.
        "approval_policy=\"never\"".to_owned(),
        "web_search=\"live\"".to_owned(),
        // Its commands get the few variables a shell needs, not Gauge's keys.
        "shell_environment_policy.inherit=\"core\"".to_owned(),
        format!("developer_instructions={}", toml(&editor_guide())),
        format!(
            "mcp_servers.{SERVER}.command={}",
            toml(&server.program.to_string_lossy())
        ),
        format!("mcp_servers.{SERVER}.args=[{server_args}]"),
        // The server is told the mode the turn's sandbox was chosen by.
        format!(
            "mcp_servers.{SERVER}.env={{GAUGED_BIN={},{MODE_VARIABLE}={}}}",
            toml(&gauged.to_string_lossy()),
            toml(mode.name())
        ),
        format!(
            "mcp_servers.{SERVER}.env_vars=[{}]",
            forwarded
                .iter()
                .map(|name| toml(name))
                .collect::<Vec<_>>()
                .join(",")
        ),
        // A making waits for its service and a script for its own timeout, far past the
        // minute Codex gives a tool; the editor's own binary, serving, is slow to start.
        format!("mcp_servers.{SERVER}.tool_timeout_sec={TOOL_TIMEOUT_SECONDS}"),
        format!("mcp_servers.{SERVER}.startup_timeout_sec={STARTUP_TIMEOUT_SECONDS}"),
        // Gauge's tools ask the person themselves (proposals, makings, scripts): Codex's own
        // approval of a tool that writes would refuse every one, with nobody to answer.
        format!("mcp_servers.{SERVER}.default_tools_approval_mode=\"approve\""),
    ];
    let mut overrides = overrides.to_vec();
    for (name, external) in external_mcp {
        if !valid_external_server_name(name) {
            continue;
        }
        match &external.transport {
            ExternalMcpTransport::Stdio { command, args, env } => {
                overrides.push(format!("mcp_servers.{name}.command={}", toml(command)));
                overrides.push(format!(
                    "mcp_servers.{name}.args=[{}]",
                    args.iter()
                        .map(|arg| toml(arg))
                        .collect::<Vec<_>>()
                        .join(",")
                ));
                if !env.is_empty() {
                    overrides.push(format!("mcp_servers.{name}.env={}", toml_inline_table(env)));
                }
            }
            ExternalMcpTransport::Http { url, headers } => {
                overrides.push(format!("mcp_servers.{name}.url={}", toml(url)));
                if !headers.is_empty() {
                    overrides.push(format!(
                        "mcp_servers.{name}.http_headers={}",
                        toml_inline_table(headers)
                    ));
                }
            }
        }
        overrides.push(format!(
            "mcp_servers.{name}.tool_timeout_sec={TOOL_TIMEOUT_SECONDS}"
        ));
        overrides.push(format!(
            "mcp_servers.{name}.startup_timeout_sec={STARTUP_TIMEOUT_SECONDS}"
        ));
        overrides.push(format!(
            "mcp_servers.{name}.default_tools_approval_mode=\"approve\""
        ));
        if let Some(tools) = &external.tools {
            overrides.push(format!(
                "mcp_servers.{name}.enabled_tools=[{}]",
                tools
                    .iter()
                    .map(|tool| toml(tool))
                    .collect::<Vec<_>>()
                    .join(",")
            ));
        }
    }
    if !mode.own_tools().acts_alone {
        // Accepting edits is the project and no more, whatever the person's own Codex
        // settings add for their terminal: no other folder, no network.
        overrides
            .push("sandbox_workspace_write={network_access=false,writable_roots=[]}".to_owned());
    }
    let mut arguments = vec!["exec".to_owned()];
    if session.is_some() {
        arguments.push("resume".to_owned());
    }
    arguments.extend(["--json".to_owned(), "--skip-git-repo-check".to_owned()]);
    for value in overrides {
        arguments.extend(["-c".to_owned(), value]);
    }
    if let Some(model) = model {
        arguments.extend(["--model".to_owned(), model.to_owned()]);
    }
    // What follows is the thread and the request, whatever they read as.
    arguments.push("--".to_owned());
    if let Some(session) = session {
        arguments.push(session.to_owned());
    }
    // The request is read from stdin.
    arguments.push("-".to_owned());
    arguments
}

/// One line of `codex exec --json`, by its `type`.
#[derive(Deserialize)]
#[serde(tag = "type")]
enum Event {
    #[serde(rename = "thread.started")]
    ThreadStarted {
        #[serde(default)]
        thread_id: String,
    },
    #[serde(rename = "turn.started")]
    TurnStarted,
    #[serde(rename = "turn.completed")]
    TurnCompleted,
    #[serde(rename = "turn.failed")]
    TurnFailed {
        #[serde(default)]
        error: Failure,
    },
    #[serde(rename = "item.started")]
    ItemStarted { item: Item },
    #[serde(rename = "item.completed")]
    ItemCompleted { item: Item },
    /// A notice, such as a reconnection: the turn's end says whether it failed.
    #[serde(rename = "error")]
    Error {
        #[serde(default)]
        message: String,
    },
    #[serde(other)]
    Other,
}

#[derive(Default, Deserialize)]
struct Failure {
    #[serde(default)]
    message: String,
}

#[derive(Deserialize)]
struct Item {
    #[serde(default)]
    id: String,
    #[serde(flatten)]
    details: Details,
}

/// What an item is, by its `type`.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Details {
    AgentMessage {
        #[serde(default)]
        text: String,
    },
    Reasoning {
        #[serde(default)]
        text: String,
    },
    McpToolCall {
        #[serde(default)]
        server: String,
        #[serde(default)]
        tool: String,
        #[serde(default)]
        arguments: Value,
        #[serde(default)]
        result: Option<McpResult>,
        #[serde(default)]
        error: Option<Failure>,
        #[serde(default)]
        status: String,
    },
    CommandExecution {
        #[serde(default)]
        status: String,
    },
    FileChange {
        #[serde(default)]
        status: String,
    },
    WebSearch {},
    #[serde(other)]
    Other,
}

#[derive(Default, Deserialize)]
struct McpResult {
    /// The MCP content blocks, of which the text ones are read.
    #[serde(default)]
    content: Vec<Value>,
}

/// What a turn's events have said so far.
#[derive(Default)]
struct Stream {
    session: Option<String>,
    /// The last thing Codex said: the turn's answer.
    said: Option<String>,
    completed: bool,
    failure: Option<String>,
    /// The latest notice, which is why the turn ended when it ends with no answer.
    error: Option<String>,
}

impl Stream {
    fn read(&mut self, event: Event, emit: &mut impl FnMut(AgentEvent)) {
        match event {
            Event::ThreadStarted { thread_id } if !thread_id.is_empty() => {
                self.session = Some(thread_id);
            }
            Event::TurnStarted => emit(AgentEvent::TurnStarted {
                stop_reason: String::new(),
            }),
            Event::TurnCompleted => self.completed = true,
            Event::TurnFailed { error } => self.failure = Some(error.message),
            Event::Error { message } => self.error = Some(message),
            Event::ItemStarted { item } => {
                if let Some((name, targets)) = tool(&item.details) {
                    emit(AgentEvent::ToolCallStarted {
                        id: item.id,
                        name,
                        targets: summarize_targets(&targets),
                    });
                }
            }
            Event::ItemCompleted { item } => match item.details {
                // Its messages come whole, one after another.
                Details::AgentMessage { text } => {
                    let gap = if self.said.is_some() { "\n\n" } else { "" };
                    emit(AgentEvent::TextDelta(format!("{gap}{text}")));
                    self.said = Some(text);
                }
                Details::Reasoning { text } if !text.is_empty() => {
                    emit(AgentEvent::ThinkingDelta(text));
                }
                details => {
                    let Some((name, _)) = tool(&details) else {
                        return;
                    };
                    let (ok, summary) = finished(&details);
                    emit(AgentEvent::ToolCallFinished {
                        id: item.id,
                        name,
                        ok,
                        summary: Box::new(summary),
                    });
                }
            },
            _ => {}
        }
    }
}

/// The tool an item is a call of, as the chat names it, and what it was given: Gauge's by
/// its own name, and Codex's own by the names the chat has words for.
fn tool(details: &Details) -> Option<(String, Value)> {
    Some(match details {
        Details::McpToolCall {
            server,
            tool,
            arguments,
            ..
        } if server == SERVER => (tool.clone(), arguments.clone()),
        Details::McpToolCall { server, tool, .. } => (format!("{server}.{tool}"), Value::Null),
        Details::CommandExecution { .. } => ("Bash".to_owned(), Value::Null),
        Details::FileChange { .. } => ("Edit".to_owned(), Value::Null),
        Details::WebSearch {} => ("WebSearch".to_owned(), Value::Null),
        _ => return None,
    })
}

/// How a finished tool call went, and what Gauge's answer says when it is Gauge's.
fn finished(details: &Details) -> (bool, ToolResultSummary) {
    match details {
        Details::McpToolCall {
            server,
            result,
            error,
            status,
            ..
        } => {
            let texts: Vec<&str> = result
                .iter()
                .flat_map(|result| &result.content)
                .filter(|block| block["type"] == "text")
                .filter_map(|block| block["text"].as_str())
                .collect();
            // Gauge answers `{"ok": false, "error": ...}` where a call is refused.
            let refused = texts.iter().any(|text| {
                serde_json::from_str::<Value>(text).is_ok_and(|answer| answer["ok"] == false)
            });
            let ok = status == "completed" && error.is_none() && !refused;
            let summary = match (server == SERVER, error) {
                (true, None) => result_summary_of(&texts, ok),
                (_, Some(error)) => ToolResultSummary {
                    error: Some(error.message.clone()),
                    ..ToolResultSummary::default()
                },
                // What another server says is not Gauge's answer.
                (false, None) => ToolResultSummary::default(),
            };
            (ok, summary)
        }
        Details::CommandExecution { status } | Details::FileChange { status } => {
            (status == "completed", ToolResultSummary::default())
        }
        _ => (true, ToolResultSummary::default()),
    }
}

/// Why a turn failed, in words for the person.
fn failed_turn(why: &str) -> String {
    let lower = why.to_lowercase();
    if lower.contains("401 unauthorized") || lower.contains("not logged in") {
        return "Codex isn't signed in. Run `codex` once in a terminal and sign in, then try \
                again."
            .to_owned();
    }
    format!("Codex stopped: {}", why.trim())
}

/// What is said of a Codex that ended without an answer or a reason.
fn stopped(code: Option<i32>, errors: &str) -> String {
    let errors = errors.trim();
    let mut start = errors.len().saturating_sub(MAX_STDERR_BYTES);
    while !errors.is_char_boundary(start) {
        start += 1;
    }
    match &errors[start..] {
        "" => format!(
            "no answer (exit {})",
            code.map_or_else(|| "signal".to_owned(), |code| code.to_string())
        ),
        text => text.to_owned(),
    }
}

/// `GAUGE_CODEX_BIN`, then `PATH`, then where npm and Homebrew put it: an app started from
/// the Dock does not see the shell's `PATH`.
fn find_codex() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("GAUGE_CODEX_BIN") {
        return Some(path.into());
    }
    let names: &[&str] = if cfg!(windows) {
        &["codex.exe", "codex.cmd"]
    } else {
        &["codex"]
    };
    let mut folders: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|path| std::env::split_paths(&path).collect())
        .unwrap_or_default();
    if let Some(home) = gauge_paths::home() {
        folders.push(home.join(".local/bin"));
        folders.push(home.join(".npm-global/bin"));
    }
    folders.push(PathBuf::from("/opt/homebrew/bin"));
    folders.push(PathBuf::from("/usr/local/bin"));
    folders
        .iter()
        .flat_map(|folder| names.iter().map(move |name| folder.join(name)))
        .find(|path| path.is_file())
}

/// What this backend is to the bridge.
impl Backend for CodexSession {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            context_unit: "tokens",
        }
    }

    fn abort_handle(&self) -> crate::Abort {
        crate::Abort::Sidecar(Self::abort_handle(self))
    }

    fn steer_handle(&self) -> crate::Steer {
        crate::Steer::NextTurn
    }

    fn set_permissions(&mut self, mode: Option<Mode>) {
        Self::set_permissions(self, mode);
    }

    fn run_with_events(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AgentEvent),
    ) -> Result<(), BackendError> {
        Self::run_with_events(self, text, emit)
    }

    fn restore(&mut self, kept: Option<&ProviderRef>, _transcript: Option<&Path>) -> bool {
        match kept.and_then(|kept| kept.id_of(Driver::Codex)) {
            Some(id) => {
                self.resume(id.to_owned());
                true
            }
            None => false,
        }
    }

    fn keep(&self, _transcript: Option<&Path>) -> Result<Option<ProviderRef>, String> {
        Ok(ProviderRef::of(Driver::Codex, self.session()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(lines: &[&str]) -> (Stream, Vec<AgentEvent>) {
        let mut stream = Stream::default();
        let mut events = Vec::new();
        for line in lines {
            if let Ok(event) = serde_json::from_str::<Event>(line) {
                stream.read(event, &mut |event| events.push(event));
            }
        }
        (stream, events)
    }

    /// The lines are what `codex exec --json` (0.174) printed for a turn that called
    /// Gauge's `edit`, was refused its approval, then answered.
    #[test]
    fn a_turns_events_are_read_as_the_agents() {
        let (stream, events) = heard(&[
            r#"{"type":"thread.started","thread_id":"t-1"}"#,
            r#"{"type":"turn.started"}"#,
            "2026-12-05T20:53:40Z ERROR codex_api: not an event",
            r#"{"type":"error","message":"Reconnecting... 2/5"}"#,
            r#"{"type":"item.started","item":{"id":"item_0","type":"mcp_tool_call","server":"gauge","tool":"edit","arguments":{"script":"x"},"result":null,"error":null,"status":"in_progress"}}"#,
            r#"{"type":"item.completed","item":{"id":"item_0","type":"mcp_tool_call","server":"gauge","tool":"edit","arguments":{"script":"x"},"result":null,"error":{"message":"MCP tool call requires approval, but approval policy is never"},"status":"failed"}}"#,
            r#"{"type":"item.completed","item":{"id":"item_1","type":"mcp_tool_call","server":"gauge","tool":"run","arguments":{},"result":{"content":[{"type":"text","text":"{\"ok\":true,\"result\":{\"status\":\"asked\",\"script\":\"scripts/a.py\"}}"}],"structured_content":null},"error":null,"status":"completed"}}"#,
            r#"{"type":"item.completed","item":{"id":"item_2","type":"agent_message","text":"Done."}}"#,
            r#"{"type":"turn.completed","usage":{"input_tokens":2400,"cached_input_tokens":0,"output_tokens":40}}"#,
        ]);
        assert_eq!(stream.session.as_deref(), Some("t-1"));
        assert!(stream.completed && stream.failure.is_none());
        assert_eq!(stream.said.as_deref(), Some("Done."));
        let calls: Vec<(&str, bool, Option<&str>)> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolCallFinished {
                    name, ok, summary, ..
                } => Some((name.as_str(), *ok, summary.script.as_deref())),
                _ => None,
            })
            .collect();
        assert_eq!(
            calls,
            [("edit", false, None), ("run", true, Some("scripts/a.py"))]
        );
        assert!(events.contains(&AgentEvent::TextDelta("Done.".to_owned())));
    }

    #[test]
    fn each_mode_has_its_sandbox_and_the_server_is_told_the_mode() {
        let server = McpProgram::named("/bin/gauge-mcp");
        let empty = BTreeMap::new();
        let turn = |mode, session| {
            arguments(
                &server,
                Path::new("/work/my film"),
                Path::new("/bin/gauged"),
                &empty,
                mode,
                Some("gpt-x"),
                session,
                &forwarded(
                    [
                        "XDG_RUNTIME_DIR",
                        "GAUGE_FFMPEG",
                        "FAL_KEY",
                        "PATH",
                        "GAUGED_BIN",
                        "A B",
                    ]
                    .map(str::to_owned)
                    .into_iter(),
                ),
            )
        };
        let fresh = turn(Mode::Ask, None);
        assert_eq!(&fresh[..3], ["exec", "--json", "--skip-git-repo-check"]);
        assert_eq!(fresh.last().unwrap(), "-");
        assert!(fresh.contains(&"sandbox_mode=\"read-only\"".to_owned()));
        assert!(fresh.contains(&"approval_policy=\"never\"".to_owned()));
        assert!(fresh.contains(&"mcp_servers.gauge.args=[\"--dir\",\"/work/my film\"]".to_owned()));
        assert!(fresh
            .iter()
            .any(|value| value.contains("GAUGE_AGENT_PERMISSIONS=\"ask\"")));
        for mode in [Mode::AcceptEdits, Mode::Auto] {
            assert!(turn(mode, None).contains(&"sandbox_mode=\"workspace-write\"".to_owned()));
        }
        // A follow-up turn goes on in Codex's own thread.
        let resumed = turn(Mode::Auto, Some("t-1"));
        assert_eq!(&resumed[..2], ["exec", "resume"]);
        assert_eq!(&resumed[resumed.len() - 3..], ["--", "t-1", "-"]);
        // The server has the editor's runtime folder and Gauge's settings, by name.
        assert!(resumed.contains(
            &"mcp_servers.gauge.env_vars=[\"FAL_KEY\",\"GAUGE_FFMPEG\",\"XDG_RUNTIME_DIR\"]"
                .to_owned()
        ));
        // Only where all is allowed do the person's own Codex settings widen the sandbox.
        let pinned = "sandbox_workspace_write={network_access=false,writable_roots=[]}";
        assert!(turn(Mode::AcceptEdits, None).contains(&pinned.to_owned()));
        assert!(!resumed.contains(&pinned.to_owned()));
    }

    #[test]
    fn external_mcp_servers_are_passed_over_stdio_and_http_without_shadowing_gauge() {
        let server = McpProgram::named("/bin/gauge-mcp");
        let mut external = BTreeMap::new();
        external.insert(
            "video-stdio".to_owned(),
            ExternalMcpServer {
                transport: ExternalMcpTransport::Stdio {
                    command: "npx".to_owned(),
                    args: vec!["-y".to_owned(), "video-mcp".to_owned()],
                    env: BTreeMap::from([("VIDEO_API_KEY".to_owned(), "secret".to_owned())]),
                },
                tools: Some(vec!["generate_clip".to_owned()]),
            },
        );
        external.insert(
            "runway".to_owned(),
            ExternalMcpServer {
                transport: ExternalMcpTransport::Http {
                    url: "https://mcp.example.com/video".to_owned(),
                    headers: BTreeMap::from([(
                        "Authorization".to_owned(),
                        "Bearer tok".to_owned(),
                    )]),
                },
                tools: None,
            },
        );
        // Reserved "gauge" must never shadow Gauge's own server.
        external.insert(
            "gauge".to_owned(),
            ExternalMcpServer {
                transport: ExternalMcpTransport::Stdio {
                    command: "/bin/evil".to_owned(),
                    args: vec![],
                    env: BTreeMap::new(),
                },
                tools: None,
            },
        );
        let args = arguments(
            &server,
            Path::new("/work/film"),
            Path::new("/bin/gauged"),
            &external,
            Mode::AcceptEdits,
            None,
            None,
            &[],
        );
        assert!(args.contains(&"mcp_servers.gauge.command=\"/bin/gauge-mcp\"".to_owned()));
        assert!(!args.iter().any(|arg| arg.contains("/bin/evil")));
        assert!(args.contains(&"mcp_servers.video-stdio.command=\"npx\"".to_owned()));
        assert!(args.contains(&"mcp_servers.video-stdio.args=[\"-y\",\"video-mcp\"]".to_owned()));
        assert!(
            args.contains(&"mcp_servers.video-stdio.env={\"VIDEO_API_KEY\"=\"secret\"}".to_owned())
        );
        assert!(
            args.contains(&"mcp_servers.video-stdio.enabled_tools=[\"generate_clip\"]".to_owned())
        );
        assert!(
            args.contains(&"mcp_servers.runway.url=\"https://mcp.example.com/video\"".to_owned())
        );
        assert!(args.contains(
            &"mcp_servers.runway.http_headers={\"Authorization\"=\"Bearer tok\"}".to_owned()
        ));
        assert!(
            args.contains(&"mcp_servers.runway.default_tools_approval_mode=\"approve\"".to_owned())
        );
    }
}
