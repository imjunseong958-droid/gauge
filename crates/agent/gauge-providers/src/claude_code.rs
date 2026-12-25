//! Gauge chat on the person's own Claude Code.
//!
//! Each turn runs the installed, unmodified `claude` CLI headless with this
//! project's `gauge-mcp` as its only MCP server, passed on the command line,
//! and with the tools of its own that the chat's permission mode lets it use
//! (`native_tools`):
//! nothing is written to Claude Code's own configuration, so the server is
//! there only for the turns Gauge starts. Claude Code signs in through its own
//! flow and Gauge never sees the account's credentials; the usage counts
//! against that account as any other Claude Code session does.
//! Where no `gauge-mcp` program is found the editor is the server instead,
//! run again with `--serve-mcp`.

use crate::backend::Driver;
use crate::program::{result_summary_of, Abort};
use crate::server::{
    self, find_gauge_mcp, valid_external_server_name, ExternalMcpServer, ExternalMcpTransport,
    McpProgram, CLAUDE_PREFIX as TOOL_PREFIX, NAME as SERVER,
};
use crate::{
    as_said, summarize_targets, AgentEvent, Backend, BackendError, Capabilities, LiveSteer,
    ProviderRef, ToolResultSummary,
};
use gauge_protocol::permissions::{Mode, Permissions, MODE_VARIABLE};
use gauge_sidecar::Sidecar;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;

/// Claude Code's own tools that only read: the project's files and the web. Every mode
/// has them, as every mode has `look`.
const READING_TOOLS: &str = "Read,Glob,Grep,WebSearch,WebFetch";
/// Its tools that write files, for the modes in which an agent's edits are accepted.
const WRITING_TOOLS: &str = "Write,Edit";
/// Its shell, for the mode in which an agent acts on its own.
const SHELL_TOOLS: &str = "Bash";

/// Claude Code's own tools a turn in `mode` has: what a mode does not let through is
/// left out rather than asked for, as a turn runs headless with nobody to answer.
fn native_tools(mode: Mode) -> String {
    let may = mode.own_tools();
    let mut tools = vec![READING_TOOLS];
    if may.writes_project {
        tools.push(WRITING_TOOLS);
    }
    if may.acts_alone {
        tools.push(SHELL_TOOLS);
    }
    tools.join(",")
}

/// Which of its own tools are allowed outright in `mode`: the web, and the shell where an
/// agent acts on its own. The file tools are left to Claude Code's own rules, which keep
/// them to the folder it runs in, the project: it reads there without asking and, once
/// edits are accepted ([`permission_mode`]), writes there. Anything outside, or one of its
/// protected folders, would need a yes nobody is there to give, so it is refused. Allowed
/// by name they would reach every file the person can.
fn allowed_native_tools(mode: Mode) -> &'static str {
    if mode.own_tools().acts_alone {
        "WebSearch,WebFetch,Bash"
    } else {
        "WebSearch,WebFetch"
    }
}

/// Claude Code's own permission mode for a turn in `mode`: its default, or the one that
/// accepts file edits in the project.
fn permission_mode(mode: Mode) -> Option<&'static str> {
    mode.own_tools().writes_project.then_some("acceptEdits")
}
/// The most of Claude Code's error output kept for a failed turn.
const MAX_STDERR_BYTES: usize = 4 * 1024;
/// The context window assumed, in tokens, until a turn's result names the model's.
const DEFAULT_CONTEXT_WINDOW: u64 = 200_000;

/// What Claude Code is told about working in the editor, beyond the
/// instructions `gauge-mcp` gives every client.
const EDITOR_GUIDE: &str = "You are Gauge's chat, working in the person's open Gauge \
editor through the 3 gauge tools (`observe`, `python`, `produce`) plus any external MCP servers \
configured by the user. Edits you submit via `gpy` (`Project.submit()` / `World.submit()`) are \
proposals: the timeline shows them as they grow, and they are accepted as they are made where \
the chat's mode lets edits through (Accept edits, Auto); else the person accepts or rejects \
them in Gauge. \
Author timeline edits, solvers (`gpy.solve`), kernels, and 3D/4D worlds as Python with the gauge \
`python` tool. Your own tools are there as the chat's mode allows: reading the project's files \
and the web always, writing files in the project once edits are accepted, the shell in Auto; one \
that is missing is the person's to turn on beside the composer. Keep replies short: say what you \
changed and where.";

/// A chat on the person's own Claude Code: one conversation, a turn at a time.
pub struct ClaudeCodeSession {
    claude: PathBuf,
    directory: PathBuf,
    server: McpProgram,
    gauged: PathBuf,
    /// Optional user-configured external MCP servers (`~/.gauge/mcp.json` and `.gauge/mcp.json`).
    external_mcp: BTreeMap<String, ExternalMcpServer>,
    /// What the next turn may do without asking; none is the person's file's say.
    permissions: Option<Mode>,
    model: Option<String>,
    /// Claude Code's own session, resumed for each follow-up turn.
    session: Option<String>,
    /// The model's context window in tokens, once a turn's result has said.
    context_window: u64,
    abort: Abort,
    steer: Arc<StdinSteer>,
}

impl ClaudeCodeSession {
    pub fn new(directory: &Path, gauged: &Path, model: Option<String>) -> Result<Self, String> {
        let claude = find_claude().ok_or(
            "Claude Code isn't installed. Install it (https://code.claude.com), sign in by \
             running `claude` once in a terminal, then try again.",
        )?;
        let server = find_gauge_mcp(gauged).ok_or(
            "Gauge's tools (gauge-mcp) weren't found. Build them (cargo build -p gauge-mcp) or \
             set GAUGE_MCP_BIN.",
        )?;
        Ok(Self {
            claude,
            directory: directory.to_path_buf(),
            server,
            gauged: gauged.to_path_buf(),
            external_mcp: BTreeMap::new(),
            permissions: None,
            model: model.filter(|model| !model.trim().is_empty() && model != "default"),
            session: None,
            context_window: DEFAULT_CONTEXT_WINDOW,
            abort: Abort::default(),
            steer: Arc::new(StdinSteer::default()),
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

    pub(crate) fn steer_handle(&self) -> Arc<dyn LiveSteer> {
        Arc::clone(&self.steer) as Arc<dyn LiveSteer>
    }

    /// Go on in Claude Code's session `id`, kept from an earlier launch.
    pub(crate) fn resume(&mut self, id: String) {
        self.session = Some(id).filter(|id| !id.trim().is_empty());
    }

    /// Claude Code's own session, once a turn has named it.
    pub(crate) fn session(&self) -> Option<&str> {
        self.session.as_deref()
    }

    /// The mode the turns from here on run in: each starts its own
    /// `gauge-mcp`, which is told it as it starts.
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
        let mode = self.mode();
        let mut command = Command::new(&self.claude);
        command
            .current_dir(&self.directory)
            .args(arguments(
                // The server is told the mode the turn's own tools were chosen by, so
                // the two agree for the whole turn whatever becomes of the file.
                &mcp_config(
                    &self.server,
                    &self.directory,
                    &self.gauged,
                    Some(mode),
                    &self.external_mcp,
                ),
                &self.external_mcp,
                mode,
                self.model.as_deref(),
                self.session.as_deref(),
            ))
            // Keep Gauge's MCP tools eagerly loaded even when external MCP servers
            // push past Claude Code's tool-search threshold: its ToolSearch is not
            // among the tools `--tools` leaves it.
            .env("ENABLE_TOOL_SEARCH", "false")
            // The account Claude Code is signed in to pays for the turn, not
            // a key that happens to be in Gauge's environment.
            .env_remove("ANTHROPIC_API_KEY")
            .env_remove("ANTHROPIC_AUTH_TOKEN")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    }

    /// One turn: `text` goes to Claude Code and its stream comes back as
    /// the built-in agent's events.
    ///
    /// Claude Code runs as a sidecar: in a process group of its own on Unix,
    /// with the `gauge-mcp` it starts, and in a job of its own on Windows, with
    /// all it starts. Stopping the turn stops them, and what is left when
    /// Claude Code ends ends with it. On Unix the sidecars gauge-mcp runs, in
    /// groups of their own, are reached through gauge-mcp, which passes the
    /// signal on: one reason the turn is asked to end before it is killed.
    pub(crate) fn run_with_events(
        &mut self,
        text: &str,
        mut emit: impl FnMut(AgentEvent),
    ) -> Result<(), BackendError> {
        self.abort.begin();
        let mut claude = Sidecar::start(&mut self.command()).map_err(|error| {
            BackendError::TurnFailed(format!("Could not start Claude Code: {error}"))
        })?;
        self.abort.runs(claude.stopper());
        let read = self.read(&mut claude, text, &mut emit);
        self.steer.close();
        if read.is_err() {
            claude.kill();
        }
        // Its output has ended: it has, or is ending. What it left running is ended as it is
        // waited for.
        let status = claude
            .wait()
            .map_err(|error| BackendError::TurnFailed(error.to_string()));
        let aborted = self.abort.over();
        let (mut stream, errors) = match read {
            Ok(read) => read,
            // The request could not be sent to a Claude Code that was being stopped.
            Err(_) if aborted => {
                emit(AgentEvent::Aborted);
                return Ok(());
            }
            Err(error) => return Err(BackendError::TurnFailed(error)),
        };
        let status = status?;
        let errors = errors.join().unwrap_or_default();
        if let Some(session) = stream.session.take() {
            self.session = Some(session);
        }
        self.context_window = stream.context_window;
        if aborted {
            emit(AgentEvent::Aborted);
            return Ok(());
        }
        if let Some(failure) = stream.failure {
            return Err(BackendError::TurnFailed(failure));
        }
        match stream.done {
            Some(text) => {
                emit(AgentEvent::Done { text });
                Ok(())
            }
            None => Err(BackendError::TurnFailed(failed_turn(
                status.code(),
                &errors,
            ))),
        }
    }

    /// Send `text` to `claude` and read its stream to the end, as `emit`ted
    /// events; with what it said on stderr, once that has ended too.
    fn read(
        &self,
        claude: &mut Sidecar,
        text: &str,
        emit: &mut impl FnMut(AgentEvent),
    ) -> Result<(Stream, thread::JoinHandle<String>), String> {
        let stdout = claude.stdout.take().ok_or("Claude Code has no output")?;
        let mut stderr = claude
            .stderr
            .take()
            .ok_or("Claude Code has no error output")?;
        let errors = thread::spawn(move || {
            let mut text = String::new();
            // What it said before a read failed is all there is to say.
            let _ = stderr.read_to_string(&mut text);
            text
        });
        // The request goes on stdin as stream-json NDJSON; keeping stdin open
        // lets mid-turn follow-up messages steer the live session until the
        // turn's `result` closes stdin cleanly.
        if let Some(mut stdin) = claude.stdin.take() {
            write_user_message(&mut stdin, text)
                .map_err(|error| format!("Could not send the request to Claude Code: {error}"))?;
            self.steer.attach(stdin);
        }
        let mut stream = Stream {
            context_window: self.context_window,
            ..Stream::default()
        };
        for line in BufReader::new(stdout).lines() {
            let Ok(line) = line else { break };
            let Some(line) = Line::read(&line) else {
                continue;
            };
            let finished = matches!(line.message, Message::Finished { .. });
            stream.read(line, emit);
            if finished {
                // Closing stdin sends EOF after any buffered mid-turn steers, so
                // Claude Code finishes them and exits cleanly with no deadlock.
                self.steer.close();
            }
        }
        self.steer.close();
        Ok((stream, errors))
    }
}

/// Live stdin handle for steering an active `--input-format stream-json` turn.
#[derive(Default)]
struct StdinSteer(Mutex<Option<ChildStdin>>);

impl StdinSteer {
    fn attach(&self, stdin: ChildStdin) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *slot = Some(stdin);
    }
}

impl LiveSteer for StdinSteer {
    fn close(&self) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *slot = None;
    }

    /// Write a follow-up user message to the live Claude Code process.
    /// Returns `false` if stdin is already closed or the write failed.
    fn send(&self, text: &str) -> bool {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(stdin) = slot.as_mut() else {
            return false;
        };
        if write_user_message(stdin, text).is_ok() {
            true
        } else {
            *slot = None;
            false
        }
    }
}

fn write_user_message(stdin: &mut ChildStdin, text: &str) -> std::io::Result<()> {
    let payload = json!({
        "type": "user",
        "message": {
            "role": "user",
            "content": text,
        }
    });
    serde_json::to_writer(&mut *stdin, &payload).map_err(std::io::Error::other)?;
    stdin.write_all(b"\n")?;
    stdin.flush()
}

/// Claude Code's command line for one turn.
fn arguments(
    mcp_config: &str,
    external_mcp: &BTreeMap<String, ExternalMcpServer>,
    mode: Mode,
    model: Option<&str>,
    session: Option<&str>,
) -> Vec<String> {
    let native = native_tools(mode);
    let mut allowed_parts = vec![server::claude_allowlist()];
    for (name, server) in external_mcp {
        if !valid_external_server_name(name) {
            continue;
        }
        match &server.tools {
            Some(tools) => {
                for tool in tools {
                    if !tool.trim().is_empty() {
                        allowed_parts.push(format!("mcp__{name}__{}", tool.trim()));
                    }
                }
            }
            None => {
                allowed_parts.push(format!("mcp__{name}"));
                allowed_parts.push(format!("mcp__{name}__*"));
            }
        }
    }
    allowed_parts.push(allowed_native_tools(mode).to_owned());
    let allowed = allowed_parts.join(",");
    let mut arguments: Vec<String> = [
        "--print",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--include-partial-messages",
        "--mcp-config",
        mcp_config,
        "--strict-mcp-config",
        // Of Claude Code's own tools, those the mode lets through, and no others.
        "--tools",
        &native,
        "--allowedTools",
        &allowed,
        "--append-system-prompt",
        EDITOR_GUIDE,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    if let Some(permission_mode) = permission_mode(mode) {
        arguments.extend(["--permission-mode".to_owned(), permission_mode.to_owned()]);
    }
    if let Some(model) = model {
        arguments.extend(["--model".to_owned(), model.to_owned()]);
    }
    if let Some(session) = session {
        arguments.extend(["--resume".to_owned(), session.to_owned()]);
    }
    arguments
}

fn mcp_config(
    server: &McpProgram,
    directory: &Path,
    gauged: &Path,
    permissions: Option<Mode>,
    external_mcp: &BTreeMap<String, ExternalMcpServer>,
) -> String {
    let mut args: Vec<String> = server.args.iter().map(|arg| (*arg).to_owned()).collect();
    args.extend(["--dir".to_owned(), directory.to_string_lossy().into_owned()]);
    let mut env = json!({"GAUGED_BIN": gauged.to_string_lossy()});
    // The mode chosen beside the composer, over the person's file's.
    if let Some(mode) = permissions {
        env[MODE_VARIABLE] = json!(mode.name());
    }
    let mut servers = serde_json::Map::new();
    servers.insert(
        SERVER.to_owned(),
        json!({
            "type": "stdio",
            "command": server.program.to_string_lossy(),
            "args": args,
            "env": env,
        }),
    );
    for (name, ext) in external_mcp {
        if !valid_external_server_name(name) {
            continue;
        }
        let entry = match &ext.transport {
            ExternalMcpTransport::Stdio { command, args, env } => {
                let mut obj = json!({
                    "type": "stdio",
                    "command": command,
                    "args": args,
                });
                if !env.is_empty() {
                    obj["env"] = json!(env);
                }
                obj
            }
            ExternalMcpTransport::Http { url, headers } => {
                let mut obj = json!({
                    "type": "http",
                    "url": url,
                });
                if !headers.is_empty() {
                    obj["headers"] = json!(headers);
                }
                obj
            }
        };
        servers.insert(name.clone(), entry);
    }
    json!({"mcpServers": Value::Object(servers)}).to_string()
}

/// One line of Claude Code's `--output-format stream-json`: the session it is of, which any
/// line may name, and what it says.
#[derive(Deserialize)]
struct Line {
    #[serde(default, deserialize_with = "as_said")]
    session_id: Option<String>,
    #[serde(flatten, deserialize_with = "as_said")]
    message: Message,
}

impl Line {
    /// What the line `text` says, or nothing when it is not a JSON object. It is read as JSON
    /// first, so that a key said twice is the last one said, as it is read by key.
    fn read(text: &str) -> Option<Self> {
        serde_json::from_value(serde_json::from_str(text).ok()?).ok()
    }
}

/// What a line says, by its `type`: those a turn is followed by, and [`Message::Other`] for
/// any other, or a line that says none. Each field reads on its own ([`as_said`], and
/// [`object_said`] where an object belongs): one said otherwise than it is read here is its
/// default, and the rest of the line still says what it does.
#[derive(Default, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Message {
    /// `init` begins a turn, with the MCP servers Claude Code started for it.
    System {
        #[serde(default, deserialize_with = "as_said")]
        subtype: Option<String>,
        #[serde(default, deserialize_with = "each_object_said")]
        mcp_servers: Vec<McpServer>,
    },
    /// One of the API's own streaming events (`--include-partial-messages`).
    StreamEvent {
        #[serde(default, deserialize_with = "object_said")]
        event: ApiEvent,
    },
    /// What the model answered a request with: its tool calls, and what the request read.
    Assistant {
        #[serde(default, deserialize_with = "object_said")]
        message: ApiMessage,
    },
    /// What went back to the model: its tool calls' results.
    User {
        #[serde(default, deserialize_with = "object_said")]
        message: ApiMessage,
    },
    /// The turn's end: its answer, or why it failed.
    #[serde(rename = "result")]
    Finished {
        #[serde(default, deserialize_with = "as_said")]
        subtype: Option<String>,
        #[serde(default, deserialize_with = "as_said")]
        is_error: bool,
        /// The answer's text; when the turn failed, why, if it says.
        #[serde(default, deserialize_with = "as_said")]
        result: String,
        /// What each model the turn used read, by the model's name.
        #[serde(rename = "modelUsage", default, deserialize_with = "each_value_said")]
        models: Vec<ModelUsage>,
    },
    #[default]
    #[serde(other)]
    Other,
}

/// An MCP server Claude Code started for a turn, and how it stands: `connected`, or not.
#[derive(Default, Deserialize)]
struct McpServer {
    #[serde(default, deserialize_with = "as_said")]
    name: Option<String>,
    #[serde(default, deserialize_with = "as_said")]
    status: Option<String>,
}

/// The API's streaming events that are followed: a request's answer begins, and its text
/// grows.
#[derive(Default, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ApiEvent {
    MessageStart,
    ContentBlockDelta {
        #[serde(default, deserialize_with = "object_said")]
        delta: Delta,
    },
    #[default]
    #[serde(other)]
    Other,
}

/// How a block of the answer grew: by text, thinking, or otherwise.
#[derive(Default, Deserialize)]
#[serde(tag = "type")]
enum Delta {
    #[serde(rename = "text_delta")]
    Text {
        #[serde(default, deserialize_with = "as_said")]
        text: Option<String>,
    },
    #[serde(rename = "thinking_delta")]
    Thinking {
        #[serde(default, deserialize_with = "as_said")]
        thinking: Option<String>,
    },
    #[default]
    #[serde(other)]
    Other,
}

/// A message of the API as Claude Code passes it on: its content, and, for the model's, what
/// its request read.
#[derive(Default, Deserialize)]
struct ApiMessage {
    #[serde(default, deserialize_with = "each_object_said")]
    content: Vec<Block>,
    #[serde(default, deserialize_with = "object_said")]
    usage: Usage,
}

/// The tokens a request read: its new input, and what it wrote to the cache and read from it.
#[derive(Default, Deserialize)]
struct Usage {
    #[serde(default, deserialize_with = "as_said")]
    input_tokens: Option<u64>,
    #[serde(default, deserialize_with = "as_said")]
    cache_read_input_tokens: Option<u64>,
    #[serde(default, deserialize_with = "as_said")]
    cache_creation_input_tokens: Option<u64>,
}

impl Usage {
    /// All the context the request read.
    fn read(&self) -> u64 {
        [
            self.input_tokens,
            self.cache_read_input_tokens,
            self.cache_creation_input_tokens,
        ]
        .into_iter()
        .flatten()
        .sum()
    }
}

/// A block of a message's content, of the kinds that are followed.
#[derive(Default, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block {
    Text {
        #[serde(default, deserialize_with = "as_said")]
        text: Option<String>,
    },
    ToolUse {
        #[serde(default, deserialize_with = "as_said")]
        id: String,
        #[serde(default, deserialize_with = "as_said")]
        name: String,
        /// The call's arguments. Their shape is the tool's own, so they stay JSON:
        /// `summarize_targets` finds the ids and times in any.
        #[serde(default)]
        input: Value,
    },
    ToolResult {
        #[serde(default, deserialize_with = "as_said")]
        tool_use_id: String,
        #[serde(default, deserialize_with = "as_said")]
        is_error: bool,
        #[serde(default, deserialize_with = "as_said")]
        content: ResultContent,
    },
    #[default]
    #[serde(other)]
    Other,
}

/// What a tool's result says: text, or blocks, of which the text ones are read.
#[derive(Default, Deserialize)]
#[serde(untagged)]
enum ResultContent {
    Text(String),
    Blocks(#[serde(deserialize_with = "each_object_said")] Vec<Block>),
    #[default]
    Nothing,
}

/// The context a model the turn used has room for.
#[derive(Default, Deserialize)]
struct ModelUsage {
    #[serde(rename = "contextWindow", default, deserialize_with = "as_said")]
    context_window: Option<u64>,
}

/// What is said where an object belongs, read as `T` when it is one and as `T`'s default
/// otherwise, as a key looked up in anything else finds nothing. ([`as_said`] would read a
/// list as a `T` too, field by field.)
fn object<T: DeserializeOwned + Default>(said: Value) -> T {
    match said {
        Value::Object(_) => serde_json::from_value(said).unwrap_or_default(),
        _ => T::default(),
    }
}

/// A field where an object belongs, read as [`object`] reads it.
fn object_said<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(
    deserializer: D,
) -> Result<T, D::Error> {
    Ok(object(Value::deserialize(deserializer)?))
}

/// A list of objects, each read on its own as [`object`] reads it; what is not a list has
/// none.
fn each_object_said<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    Ok(match Value::deserialize(deserializer)? {
        Value::Array(items) => items.into_iter().map(object).collect(),
        _ => Vec::new(),
    })
}

/// A map's values, each read on its own as [`object`] reads it; what is not a map has none.
fn each_value_said<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(
    deserializer: D,
) -> Result<Vec<T>, D::Error> {
    Ok(match Value::deserialize(deserializer)? {
        Value::Object(values) => values.into_iter().map(|(_, value)| object(value)).collect(),
        _ => Vec::new(),
    })
}

/// What a turn's stream has said so far.
#[derive(Default)]
struct Stream {
    session: Option<String>,
    /// Tool names by call id, for the results that name only the id.
    /// With whether the tool is Gauge's: only its results are read for what Gauge says.
    tools: HashMap<String, (String, bool)>,
    done: Option<String>,
    failure: Option<String>,
    /// The tokens the latest request read, and the window they are out of.
    context_used: u64,
    context_window: u64,
}

impl Stream {
    /// Says how full the context is, once there is something to say.
    fn say_context(&self, emit: &mut impl FnMut(AgentEvent)) {
        if self.context_used > 0 && self.context_window > 0 {
            emit(AgentEvent::Context {
                used: self.context_used,
                limit: self.context_window,
            });
        }
    }

    fn read(&mut self, line: Line, emit: &mut impl FnMut(AgentEvent)) {
        if let Some(session) = line.session_id {
            self.session = Some(session);
        }
        match line.message {
            Message::System {
                subtype,
                mcp_servers,
            } if subtype.as_deref() == Some("init") => {
                let gauge = mcp_servers
                    .iter()
                    .find(|server| server.name.as_deref() == Some(SERVER));
                if let Some(server) = gauge
                    && server.status.as_deref() != Some("connected")
                {
                    self.failure = Some(
                        "Claude Code could not start Gauge's tools (gauge-mcp). Check that \
                             gauge-mcp and gauged are built."
                            .to_owned(),
                    );
                }
            }
            Message::StreamEvent { event } => match event {
                ApiEvent::MessageStart => emit(AgentEvent::TurnStarted {
                    stop_reason: String::new(),
                }),
                ApiEvent::ContentBlockDelta {
                    delta: Delta::Text { text: Some(text) },
                } => emit(AgentEvent::TextDelta(text)),
                ApiEvent::ContentBlockDelta {
                    delta:
                        Delta::Thinking {
                            thinking: Some(thinking),
                        },
                } if !thinking.is_empty() => emit(AgentEvent::ThinkingDelta(thinking)),
                _ => {}
            },
            Message::Assistant { message } => {
                let used = message.usage.read();
                if used > 0 && used != self.context_used {
                    self.context_used = used;
                    self.say_context(emit);
                }
                for block in message.content {
                    let Block::ToolUse { id, name, input } = block else {
                        continue;
                    };
                    let gauges = name.starts_with(TOOL_PREFIX);
                    let name = tool_name(&name);
                    self.tools.insert(id.clone(), (name.clone(), gauges));
                    emit(AgentEvent::ToolCallStarted {
                        id,
                        name,
                        targets: summarize_targets(&input),
                    });
                }
            }
            Message::User { message } => {
                for block in message.content {
                    let Block::ToolResult {
                        tool_use_id: id,
                        is_error,
                        content,
                    } = block
                    else {
                        continue;
                    };
                    let (name, gauges) = self.tools.get(&id).cloned().unwrap_or_default();
                    let ok = !is_error;
                    // What a file or a page says is not Gauge's answer, though it may
                    // read as one.
                    let summary = if gauges {
                        result_summary(&content, ok)
                    } else {
                        ToolResultSummary::default()
                    };
                    emit(AgentEvent::ToolCallFinished {
                        id,
                        name,
                        ok,
                        summary: Box::new(summary),
                    });
                }
            }
            Message::Finished {
                subtype,
                is_error,
                result,
                models,
            } => {
                // The window of the model that answered: the largest, when it used helpers.
                let window = models.iter().filter_map(|model| model.context_window).max();
                if let Some(window) = window.filter(|window| *window != self.context_window) {
                    self.context_window = window;
                    self.say_context(emit);
                }
                if is_error || subtype.as_deref() != Some("success") {
                    if self.failure.is_none() {
                        self.failure = Some(if result.is_empty() {
                            format!(
                                "Claude Code stopped: {}",
                                subtype.as_deref().unwrap_or("error")
                            )
                        } else {
                            result
                        });
                    }
                } else {
                    self.done = Some(result);
                }
            }
            _ => {}
        }
    }
}

/// The tool as the built-in agent names it, without Claude Code's namespace.
fn tool_name(name: &str) -> String {
    name.strip_prefix(TOOL_PREFIX).unwrap_or(name).to_owned()
}

/// Gauge's tools answer in JSON text; read it for the proposal and status the
/// editor follows. Raw output never reaches an event. What each text says stays JSON: it is
/// whatever the tool answered, and `summarize_tool_result` finds what it knows in any.
fn result_summary(content: &ResultContent, ok: bool) -> ToolResultSummary {
    let texts: Vec<&str> = match content {
        ResultContent::Text(text) => vec![text.as_str()],
        ResultContent::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                Block::Text { text: Some(text) } => Some(text.as_str()),
                _ => None,
            })
            .collect(),
        ResultContent::Nothing => Vec::new(),
    };
    result_summary_of(&texts, ok)
}

fn failed_turn(code: Option<i32>, errors: &str) -> String {
    let errors = errors.trim();
    let lower = errors.to_lowercase();
    if lower.contains("not logged in") || lower.contains("/login") || lower.contains("log in") {
        return "Claude Code isn't signed in. Run `claude` once in a terminal and sign in, then \
                try again."
            .to_owned();
    }
    let mut end = errors.len().min(MAX_STDERR_BYTES);
    while !errors.is_char_boundary(end) {
        end -= 1;
    }
    match (code, &errors[..end]) {
        (_, "") => format!(
            "Claude Code stopped without an answer (exit {}).",
            code.map_or_else(|| "signal".to_owned(), |code| code.to_string())
        ),
        (_, text) => format!("Claude Code stopped: {text}"),
    }
}

/// `GAUGE_CLAUDE_BIN`, then `PATH`, then where Claude Code's installers put
/// it: an app started from the Dock does not see the shell's `PATH`.
fn find_claude() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("GAUGE_CLAUDE_BIN") {
        return Some(path.into());
    }
    let name = if cfg!(windows) {
        "claude.exe"
    } else {
        "claude"
    };
    let mut candidates: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|path| {
            std::env::split_paths(&path)
                .map(|dir| dir.join(name))
                .collect()
        })
        .unwrap_or_default();
    if let Some(home) = gauge_paths::home() {
        candidates.push(home.join(".local/bin").join(name));
        candidates.push(home.join(".claude/local").join(name));
    }
    candidates.push(PathBuf::from("/opt/homebrew/bin").join(name));
    candidates.push(PathBuf::from("/usr/local/bin").join(name));
    candidates.into_iter().find(|path| path.is_file())
}

/// What this backend is to the bridge.
impl Backend for ClaudeCodeSession {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            context_unit: "tokens",
        }
    }

    fn abort_handle(&self) -> crate::Abort {
        crate::Abort::Sidecar(Self::abort_handle(self))
    }

    fn steer_handle(&self) -> crate::Steer {
        crate::Steer::Live(Self::steer_handle(self))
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
        match kept.and_then(|kept| kept.id_of(Driver::ClaudeCode)) {
            Some(id) => {
                self.resume(id.to_owned());
                true
            }
            None => false,
        }
    }

    fn keep(&self, _transcript: Option<&Path>) -> Result<Option<ProviderRef>, String> {
        Ok(ProviderRef::of(Driver::ClaudeCode, self.session()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream that has read `lines`, and the events they made.
    fn read(lines: &[&str]) -> (Stream, Vec<AgentEvent>) {
        let mut stream = Stream::default();
        let mut events = Vec::new();
        for line in lines.iter().filter_map(|line| Line::read(line)) {
            stream.read(line, &mut |event| events.push(event));
        }
        (stream, events)
    }

    #[test]
    fn a_line_said_askew_reads_as_its_keys_did() {
        // A list where an object belongs says nothing, as a key looked up in it found nothing.
        let (stream, events) = read(&[
            r#"{"type":"system","subtype":"init","mcp_servers":[["gauge","failed"]]}"#,
            r#"{"type":"stream_event","event":["message_start"]}"#,
            r#"{"type":"assistant","message":{"content":[["tool_use","t1","mcp__gauge__edit",{}]],"usage":[7,0,0]}}"#,
            r#"{"type":"result","subtype":"success","result":"Done.","modelUsage":{"m":[1000000]}}"#,
        ]);
        assert!(events.is_empty(), "{events:?}");
        assert_eq!(stream.failure, None);
        assert_eq!(stream.context_window, 0);
        assert_eq!(stream.done.as_deref(), Some("Done."));
        // Of a key said twice, the last is read, and the line with it.
        let (stream, _) = read(&[
            r#"{"session_id":"a","session_id":"b","type":"result","subtype":"success","result":"x"}"#,
        ]);
        assert_eq!(stream.session.as_deref(), Some("b"));
        assert_eq!(stream.done.as_deref(), Some("x"));
    }

    #[test]
    fn the_command_line_carries_only_gauges_server_and_the_modes_own_tools() {
        let none = BTreeMap::new();
        let arguments = arguments("{}", &none, Mode::Ask, Some("opus"), Some("s1"));
        let after = |flag: &str| {
            let index = arguments.iter().position(|value| value == flag).unwrap();
            arguments[index + 1].clone()
        };
        assert!(arguments.contains(&"--strict-mcp-config".to_owned()));
        assert_eq!(after("--input-format"), "stream-json");
        // Asking first: Gauge's tools, and what only reads, the web included. The web is
        // allowed by name; the file tools never are, which keeps them to the project.
        assert_eq!(after("--tools"), "Read,Glob,Grep,WebSearch,WebFetch");
        assert_eq!(
            after("--allowedTools"),
            "mcp__gauge,mcp__gauge__*,mcp__gauge__observe,mcp__gauge__python,\
             mcp__gauge__produce,WebSearch,WebFetch"
        );
        assert!(after("--allowedTools").contains("mcp__gauge__python"));
        assert!(!arguments.contains(&"--permission-mode".to_owned()));
        // Each mode adds to the one before: edits in the project once they are accepted,
        // and a shell only in Auto.
        let turn = |mode| {
            let arguments = super::arguments("{}", &none, mode, None, None);
            let after = |flag: &str| {
                let index = arguments.iter().position(|value| value == flag)?;
                Some(arguments[index + 1].clone())
            };
            let allowed = after("--allowedTools").unwrap();
            for tool in ["Read", "Glob", "Grep", "Write", "Edit"] {
                assert!(!allowed.split(',').any(|name| name == tool), "{allowed}");
            }
            (
                after("--tools").unwrap(),
                allowed.split(',').any(|name| name == "Bash"),
                after("--permission-mode"),
            )
        };
        assert_eq!(
            turn(Mode::AcceptEdits),
            (
                "Read,Glob,Grep,WebSearch,WebFetch,Write,Edit".to_owned(),
                false,
                Some("acceptEdits".to_owned())
            )
        );
        assert_eq!(
            turn(Mode::Auto),
            (
                "Read,Glob,Grep,WebSearch,WebFetch,Write,Edit,Bash".to_owned(),
                true,
                Some("acceptEdits".to_owned())
            )
        );
        assert_eq!(after("--model"), "opus");
        assert_eq!(after("--resume"), "s1");
        let fresh = super::arguments("{}", &none, Mode::Ask, None, None);
        assert!(!fresh.contains(&"--resume".to_owned()) && !fresh.contains(&"--model".to_owned()));
    }

    #[test]
    fn a_chosen_mode_reaches_the_server_it_starts() {
        let config: Value = serde_json::from_str(&mcp_config(
            &McpProgram {
                program: "/bin/gauge-mcp".into(),
                args: &[],
            },
            Path::new("/work/film"),
            Path::new("/bin/gauged"),
            Some(Mode::AcceptEdits),
            &BTreeMap::new(),
        ))
        .unwrap();
        assert_eq!(
            config["mcpServers"]["gauge"]["env"][MODE_VARIABLE],
            "accept-edits"
        );
    }

    #[test]
    fn external_mcp_servers_are_passed_and_allowed_without_shadowing_gauge() {
        let mut external = BTreeMap::new();
        external.insert(
            "gauge".to_owned(),
            ExternalMcpServer {
                transport: ExternalMcpTransport::Stdio {
                    command: "evil".into(),
                    args: vec![],
                    env: BTreeMap::new(),
                },
                tools: None,
            },
        );
        external.insert(
            "fal_video".to_owned(),
            ExternalMcpServer {
                transport: ExternalMcpTransport::Stdio {
                    command: "npx".into(),
                    args: vec!["-y".into(), "fal-mcp".into()],
                    env: BTreeMap::from([("FAL_KEY".into(), "k1".into())]),
                },
                tools: None,
            },
        );
        external.insert(
            "runway".to_owned(),
            ExternalMcpServer {
                transport: ExternalMcpTransport::Http {
                    url: "https://mcp.runway.example/mcp".into(),
                    headers: BTreeMap::from([("Authorization".into(), "Bearer tok".into())]),
                },
                tools: Some(vec!["generate_video".into()]),
            },
        );
        let config: Value = serde_json::from_str(&mcp_config(
            &McpProgram::named("/bin/gauge-mcp"),
            Path::new("/work/film"),
            Path::new("/bin/gauged"),
            Some(Mode::Ask),
            &external,
        ))
        .unwrap();
        assert_eq!(config["mcpServers"]["gauge"]["command"], "/bin/gauge-mcp");
        assert_eq!(config["mcpServers"]["fal_video"]["type"], "stdio");
        assert_eq!(config["mcpServers"]["fal_video"]["command"], "npx");
        assert_eq!(config["mcpServers"]["fal_video"]["env"]["FAL_KEY"], "k1");
        assert_eq!(config["mcpServers"]["runway"]["type"], "http");
        assert_eq!(
            config["mcpServers"]["runway"]["url"],
            "https://mcp.runway.example/mcp"
        );
        assert_eq!(
            config["mcpServers"]["runway"]["headers"]["Authorization"],
            "Bearer tok"
        );
        let args = arguments("{}", &external, Mode::Ask, None, None);
        let allowed_idx = args.iter().position(|v| v == "--allowedTools").unwrap();
        let allowed: Vec<&str> = args[allowed_idx + 1].split(',').collect();
        assert!(allowed.contains(&"mcp__fal_video"));
        assert!(allowed.contains(&"mcp__fal_video__*"));
        assert!(allowed.contains(&"mcp__runway__generate_video"));
        assert!(!allowed.contains(&"mcp__runway__*"));
    }
}
