//! Project-scoped agent tool router and kernel harness (`look`, `edit`, `render`, `make`, `run`).
//!
//! Every mutation goes through gauged. The router reads the current document for
//! each request and stages every edit as a proposal for the user.

mod camera_file;
pub mod docs;
mod eye;
pub mod harness;
mod making;
mod media_facts;
mod mesh_camera;
pub mod neural_preview;
pub use gauge_protocol::permissions;
mod presets;
pub mod script;
mod set_scale;
mod stands;
pub mod three_d;
pub mod worker;

pub use making::{kept_ask, MakingAsk, MakingEvent, MakingWatcher};
pub use presets::{
    InspectedAsset, InspectedKernel, InspectedMade, InspectedParam, InspectedSlot,
    PresetInspection, SlotClip, SlotFit, PRESET_FOLDERS,
};

use gauge_providers::{AgentTool, ToolMap};
use gauge_runtime::{Author, AuthorKind, ErrorCode, RuntimeClient, RuntimeError, RuntimeLease};
use gauge_skills::{load_skills_with_bundled, Skill};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};
use std::any::Any;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    pub annotations: ToolAnnotations,
}

#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolAnnotations {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_only_hint: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub destructive_hint: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idempotent_hint: Option<bool>,
}

/// A tool's refusal, as [`GaugeMcpRouter::call`] says it under `error`.
#[derive(Clone, Debug, Serialize)]
pub struct McpErrorShape {
    pub code: McpCode,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<Value>,
}

/// Why [`GaugeMcpRouter::call_as`] has no answer of the type it was asked for.
#[derive(Debug)]
pub enum ToolError {
    /// The tool refused, as [`GaugeMcpRouter::call`] says it under `error`: its code says
    /// which refusal it is.
    Refused(McpErrorShape),
    /// The tool answered, but not as the type asked for.
    Unread(serde_json::Error),
}

/// Which refusal a tool answers with: what an agent decides by, where the message is what it
/// reads. An agent is told a code by its name ([`McpCode::as_str`]), so a name stays as it is
/// once given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum McpCode {
    Cancelled,
    CannotMake,
    CapabilityUnavailable,
    EmptySequence,
    HandlerFailed,
    HistoryStale,
    InvalidArguments,
    InvalidCast,
    InvalidPreset,
    InvalidProject,
    InvalidRecipe,
    InvalidSteps,
    Making,
    MediaFailed,
    MediaUnavailable,
    NotPending,
    NoAudio,
    NoChange,
    NoSequence,
    NoVideo,
    Permissions,
    PresetIo,
    ProposalBaseGone,
    ProposalNotForwarded,
    ProposalNotStale,
    ProposalPending,
    ProposalStale,
    ProposalSuperseded,
    RenderFailed,
    ResultTooLarge,
    RevisionConflict,
    RuntimeError,
    ScriptRefused,
    UnknownFile,
    UnknownJob,
    UnknownMedia,
    UnknownSequence,
    UnknownTool,
    UnreadableFile,
    Unrenderable,
}

impl McpCode {
    // Two codes with one name would be two arms the same.
    #[deny(clippy::match_same_arms)]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cancelled => "CANCELLED",
            Self::CannotMake => "CANNOT_MAKE",
            Self::CapabilityUnavailable => "CAPABILITY_UNAVAILABLE",
            Self::EmptySequence => "EMPTY_SEQUENCE",
            Self::HandlerFailed => "HANDLER_FAILED",
            Self::HistoryStale => "HISTORY_STALE",
            Self::InvalidArguments => "INVALID_ARGUMENTS",
            Self::InvalidCast => "INVALID_CAST",
            Self::InvalidPreset => "INVALID_PRESET",
            Self::InvalidProject => "INVALID_PROJECT",
            Self::InvalidRecipe => "INVALID_RECIPE",
            Self::InvalidSteps => "INVALID_STEPS",
            Self::Making => "MAKING",
            Self::MediaFailed => "MEDIA_FAILED",
            Self::MediaUnavailable => "MEDIA_UNAVAILABLE",
            Self::NotPending => "NOT_PENDING",
            Self::NoAudio => "NO_AUDIO",
            Self::NoChange => "NO_CHANGE",
            Self::NoSequence => "NO_SEQUENCE",
            Self::NoVideo => "NO_VIDEO",
            Self::Permissions => "PERMISSIONS",
            Self::PresetIo => "PRESET_IO",
            Self::ProposalBaseGone => "PROPOSAL_BASE_GONE",
            Self::ProposalNotForwarded => "PROPOSAL_NOT_FORWARDED",
            Self::ProposalNotStale => "PROPOSAL_NOT_STALE",
            Self::ProposalPending => "PROPOSAL_PENDING",
            Self::ProposalStale => "PROPOSAL_STALE",
            Self::ProposalSuperseded => "PROPOSAL_SUPERSEDED",
            Self::RenderFailed => "RENDER_FAILED",
            Self::ResultTooLarge => "RESULT_TOO_LARGE",
            Self::RevisionConflict => "REVISION_CONFLICT",
            Self::RuntimeError => "RUNTIME_ERROR",
            Self::ScriptRefused => "SCRIPT_REFUSED",
            Self::UnknownFile => "UNKNOWN_FILE",
            Self::UnknownJob => "UNKNOWN_JOB",
            Self::UnknownMedia => "UNKNOWN_MEDIA",
            Self::UnknownSequence => "UNKNOWN_SEQUENCE",
            Self::UnknownTool => "UNKNOWN_TOOL",
            Self::UnreadableFile => "UNREADABLE_FILE",
            Self::Unrenderable => "UNRENDERABLE",
        }
    }
}

impl fmt::Display for McpCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl Serialize for McpCode {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

#[derive(Clone, Debug)]
struct McpError {
    code: McpCode,
    message: String,
    details: Option<Box<Value>>,
    /// What a refused script named that is not there, as the language and the model said it
    /// ([`gauge_model::Missing`]): for the harness to act on, and not sent.
    missing: Vec<gauge_model::Missing>,
}

impl McpError {
    fn new(code: McpCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: None,
            missing: Vec::new(),
        }
    }

    fn with_details(mut self, details: Value) -> Self {
        self.details = Some(Box::new(details));
        self
    }

    fn shape(&self) -> McpErrorShape {
        McpErrorShape {
            code: self.code,
            message: self.message.clone(),
            details: self.details.as_deref().cloned(),
        }
    }
}

impl fmt::Display for McpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.code, self.message)
    }
}

impl From<RuntimeError> for McpError {
    fn from(error: RuntimeError) -> Self {
        // The refusals an agent acts on keep their own code.
        let code = match error.code {
            ErrorCode::RevisionConflict => McpCode::RevisionConflict,
            // What gauged leaves to the person under its lock: another's proposal, or a step of
            // the history that is not this agent's.
            ErrorCode::ProposalNotYours | ErrorCode::HistoryNotYours => McpCode::Permissions,
            ErrorCode::ProposalSuperseded => McpCode::ProposalSuperseded,
            ErrorCode::HistoryStale => McpCode::HistoryStale,
            _ => McpCode::RuntimeError,
        };
        Self::new(code, error.message).with_details(json!({
            "runtimeCode": error.code,
            "expectedRevision": error.expected_revision,
            "actualRevision": error.actual_revision,
        }))
    }
}

/// Project-scoped capability router.
#[derive(Clone)]
pub struct GaugeMcpRouter {
    dir: PathBuf,
    runtime: RuntimeClient,
    /// Holds gauged while any copy of a long-lived router lives; see
    /// [`GaugeMcpRouter::held`].
    _lease: Option<Arc<RuntimeLease>>,
    skills: Vec<Skill>,
    namespace: String,
    /// The render jobs `render` started, shared by every copy; see
    /// [`GaugeMcpRouter::finish_renders`].
    renders: Arc<Mutex<Vec<RenderWorker>>>,
    /// The makings `make` started, shared by every copy; see
    /// [`GaugeMcpRouter::finish_makings`].
    makings: Arc<Mutex<making::Makings>>,
    /// Permissions given in place of the person's file, as a test gives them.
    permissions: Arc<Mutex<Option<permissions::Permissions>>>,
    /// Who the proposals and notes made through this router are by,
    /// shared by every copy: Gauge for the built-in agents, or the client
    /// `gauge_mcp::McpServer` serves once it has said who it is. Its `session` is minted when
    /// the router is made and never changes: gauged holds an agent to the proposals and the
    /// steps of the history of that session, which no client can name for itself.
    author: Arc<Mutex<Author>>,
    /// Who is asked before anything here begins, shared by every copy; see
    /// [`GaugeMcpRouter::draw_through`].
    drawing: Arc<Mutex<Option<DrawingGate>>>,
    /// Cooperative cancellation token for synchronous tool calls (scripts, neural previews,
    /// indexing, transcription, loudness).
    cancel: gauge_engine::CancellationToken,
    /// Active local worker IPC endpoint attached to this router, shared by every copy so
    /// sandboxed `python` tool runs reuse this process's warm Phase 3 caches.
    worker_endpoint: Arc<Mutex<Option<String>>>,
    /// Resident pre-forking Python sandbox zygote (Unix) that keeps `gpy` warm in memory
    /// across `python` tool calls while preserving per-run OS process & RLIMIT isolation.
    py_zygote: Arc<Mutex<Option<script::PythonZygote>>>,
}

/// What a router is about to begin, for the host it runs in to let or refuse
/// ([`GaugeMcpRouter::draw_through`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Begins<'a> {
    /// A tool call, over when it has answered.
    Call,
    /// The render of this job, on a thread that goes on after the call that started it. The
    /// file [`gauge_runtime::render_cancel_path`] names for the job stops it.
    Render(&'a str),
    /// A making of this media, on a thread that goes on likewise. Whoever watches the
    /// router's makings ([`GaugeMcpRouter::watch_makings`]) is given what stops it.
    Making(&'a str),
}

/// What a host gives for the length of what it let begin: dropped when that is over.
pub type Held = Box<dyn Any + Send>;

type DrawingGate = Arc<dyn Fn(Begins<'_>) -> Result<Held, String> + Send + Sync>;

/// A render job running on a thread of this process.
struct RenderWorker {
    job_id: String,
    thread: thread::JoinHandle<()>,
}

impl fmt::Debug for GaugeMcpRouter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GaugeMcpRouter")
            .field("dir", &self.dir)
            .field("namespace", &self.namespace)
            .finish_non_exhaustive()
    }
}

impl GaugeMcpRouter {
    pub fn new(directory: impl AsRef<Path>, gauged_binary: Option<&Path>) -> Result<Self, String> {
        let dir = directory.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
        let runtime =
            RuntimeClient::connect_or_spawn(&dir, gauged_binary).map_err(runtime_error_text)?;
        let skills = load_project_skills(&dir).map_err(|error| error.to_string())?;
        gauge_engine::render::still::install_project_fonts(&dir);
        let namespace = std::env::var("GAUGE_MCP_NAMESPACE")
            .unwrap_or_default()
            .trim()
            .trim_end_matches('.')
            .to_owned();
        Ok(Self {
            _lease: None,
            dir,
            runtime,
            skills,
            namespace,
            renders: Arc::default(),
            makings: Arc::default(),
            permissions: Arc::default(),
            author: Arc::new(Mutex::new(Author {
                session: Some(gauge_runtime::author::random_id()),
                ..Author::gauge()
            })),
            drawing: Arc::default(),
            cancel: gauge_engine::CancellationToken::new(),
            worker_endpoint: Arc::default(),
            py_zygote: Arc::default(),
        })
    }

    /// Return the active local worker IPC endpoint attached to this router, if any.
    pub fn worker_endpoint(&self) -> Option<String> {
        self.worker_endpoint
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn set_worker_endpoint(&self, endpoint: String) {
        *self
            .worker_endpoint
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(endpoint);
    }

    pub(crate) fn clear_worker_endpoint(&self, endpoint: &str) {
        let mut guard = self
            .worker_endpoint
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if guard.as_deref() == Some(endpoint) {
            *guard = None;
        }
    }

    /// Start a managed background local worker socket/pipe attached to this router so
    /// sandboxed `python` tool runs reuse this process's warm Phase 3 caches across turns.
    pub fn start_worker_server(&self) -> Result<worker::WorkerServerHandle, String> {
        worker::spawn_background_server(self, None, worker::WorkerConfig::managed())
    }

    /// Start a managed background local worker server bound to an explicit socket/pipe path.
    pub fn start_worker_server_at(
        &self,
        socket_path: &Path,
    ) -> Result<worker::WorkerServerHandle, String> {
        worker::spawn_background_server(self, Some(socket_path), worker::WorkerConfig::managed())
    }

    /// Return a cloned router sharing this connection and state but bound to `cancel` for
    /// cooperative cancellation of synchronous tool calls.
    pub fn with_cancellation(&self, cancel: gauge_engine::CancellationToken) -> Self {
        let mut next = self.clone();
        next.cancel = cancel;
        next
    }

    /// Built-in catalog snapshot.
    pub fn catalog(&self) -> Arc<gauge_model::Catalog> {
        gauge_model::Catalog::builtin_arc()
    }

    /// Built-in catalog snapshot.
    pub fn refreshed_catalog(&self) -> Arc<gauge_model::Catalog> {
        gauge_model::Catalog::builtin_arc()
    }

    /// Have `gate` asked before a tool call, a render or a making begins, through this router
    /// and every copy of it: what it gives is held until that is over, and when it refuses,
    /// saying why, the call is refused as cancelled with those words. A render refused once
    /// its call had begun has a job with gauged by then, which is cancelled; nothing else is
    /// left of what was refused.
    ///
    /// A tool draws in the process its router is in, and the renders and makings it starts
    /// go on there after it has answered. A host that will exit while they may be at it (an
    /// editor, whose person closes a project when they like) has them counted here, so that
    /// it can stop them and wait for them before it does. `gauge-mcp` and `gauge` set none:
    /// they finish what they started before they end
    /// ([`finish_renders`](Self::finish_renders), [`finish_makings`](Self::finish_makings)).
    ///
    /// The gate is asked from inside the router, for a making with the router's makings
    /// held: it must not call the router back.
    pub fn draw_through(
        &self,
        gate: impl Fn(Begins<'_>) -> Result<Held, String> + Send + Sync + 'static,
    ) {
        *self.drawing.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::new(gate));
    }

    /// Ask the host, where there is one to ask, whether `what` may begin: what to hold until
    /// it is over, or the refusal when it may not.
    fn begin_drawing(&self, what: Begins<'_>) -> Result<Option<Held>, McpError> {
        let gate = self
            .drawing
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        match gate {
            None => Ok(None),
            Some(gate) => gate(what)
                .map(Some)
                .map_err(|why| McpError::new(McpCode::Cancelled, why)),
        }
    }

    /// Who the proposals and notes made through this router are by.
    pub fn author(&self) -> Author {
        self.author
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Make the proposals and notes from now on, through this router and
    /// every copy of it, by `author`: under the name and kind it says, and in this router's
    /// own session whatever session it names. An author of kind [`AuthorKind::Person`] is the
    /// person's own host (the editor's controls, the command line), which decides any proposal.
    pub fn set_author(&self, author: Author) {
        let mut held = self.author.lock().unwrap_or_else(PoisonError::into_inner);
        let session = held.session.clone();
        *held = Author { session, ..author };
    }

    /// Act from now on, through this router and every copy of it, as the agent a program
    /// was started by ([`acting_as`]): under its author and in its session, so that what this
    /// router stages is that agent's, and it decides only what that agent may.
    pub fn act_as(&self, agent: Author) {
        *self.author.lock().unwrap_or_else(PoisonError::into_inner) = agent;
    }

    /// What a program this router starts for its agent (a `script`) is told, so that the
    /// `gauge` it calls acts as that agent and no more ([`ACTING_AS`]): the agent's author and
    /// session, and the mode it is in. A program the person's own router starts is told
    /// nothing, and acts as the person. Each pair is a variable and its value; no value
    /// removes the variable.
    pub(crate) fn acting_env(&self) -> Result<Vec<(&'static str, Option<String>)>, McpError> {
        // An agent with no session is refused here, never told on as the person.
        if self.decider()?.is_none() {
            return Ok(vec![(ACTING_AS, None), (ACTING_IN, None)]);
        }
        let in_project = gauge_paths::canonicalize(&self.dir).unwrap_or_else(|_| self.dir.clone());
        let mut told = vec![
            (ACTING_AS, serde_json::to_string(&self.author()).ok()),
            (ACTING_IN, in_project.to_str().map(str::to_owned)),
        ];
        if let Ok(permissions) = self.permissions() {
            told.push((
                permissions::MODE_VARIABLE,
                Some(permissions.mode.name().to_owned()),
            ));
            told.push((
                permissions::RUN_SCRIPTS_VARIABLE,
                Some(permissions.runs_scripts().to_string()),
            ));
        }
        Ok(told)
    }

    /// The session gauged holds this router's agent to, or none where the router is the
    /// person's own. None is the person's authority, so an agent with no session is refused,
    /// never taken for them.
    pub(crate) fn decider(&self) -> Result<Option<String>, McpError> {
        let author = self.author();
        if author.kind == AuthorKind::Person {
            return Ok(None);
        }
        match author.session {
            Some(session) if !session.is_empty() => Ok(Some(session)),
            _ => Err(McpError::new(
                McpCode::Permissions,
                format!(
                    "{} has no session to act in, so it decides nothing",
                    author.name
                ),
            )),
        }
    }

    /// What the person lets an agent do without asking, read from their own
    /// file at each asking, so a change to it holds from the next.
    pub fn permissions(&self) -> Result<permissions::Permissions, String> {
        match &*self
            .permissions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
        {
            Some(given) => Ok(given.clone()),
            None => permissions::Permissions::load(),
        }
    }

    /// Have every copy of this router act on `permissions` in place of the
    /// person's file, or on the file again with `None`.
    pub fn set_permissions(&self, permissions: Option<permissions::Permissions>) {
        *self
            .permissions
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = permissions;
    }

    /// This router, holding gauged open for as long as it or a copy of it
    /// lives: for the MCP server and agent sessions. A router used for one
    /// command holds nothing, so a run of them shares one gauged.
    pub fn held(mut self) -> Self {
        self._lease = Some(Arc::new(self.runtime.hold()));
        self
    }

    pub fn directory(&self) -> &Path {
        &self.dir
    }

    /// Wait for the render jobs `render` started, cancelling them first
    /// when `cancel`. They run on this process's threads, so a process
    /// that returns from `main` with one running kills it mid-job: its job
    /// never finishes and its ffmpeg, in a process group of its own, runs
    /// on unwatched. Call this before exiting.
    pub fn finish_renders(&self, cancel: bool) {
        let workers =
            std::mem::take(&mut *self.renders.lock().unwrap_or_else(PoisonError::into_inner));
        if cancel {
            for worker in workers.iter().filter(|w| !w.thread.is_finished()) {
                // The cancel file stops the job's ffmpeg; gauged writes it
                // and records the job cancelled, else write it here.
                if self.runtime.cancel_render(&worker.job_id).is_err() {
                    let path =
                        gauge_runtime::render_cancel_path(self.runtime.directory(), &worker.job_id);
                    if let Err(error) = fs::write(&path, b"cancelled\n") {
                        log::warn!(
                            "render {} runs on to its end: {} was not written: {error}",
                            worker.job_id,
                            path.display()
                        );
                    }
                }
            }
        }
        for worker in workers {
            // A render thread that panicked has said so already; it is only waited for here.
            let _ = worker.thread.join();
        }
    }

    /// Run `job_id`'s render on a thread [`GaugeMcpRouter::finish_renders`]
    /// waits for, dropping the ones that have finished. The thread holds `drawing`, what the
    /// host gave for the render, until it ends.
    fn spawn_render(
        &self,
        job_id: String,
        drawing: Option<Held>,
        render: impl FnOnce() + Send + 'static,
    ) {
        let mut workers = self.renders.lock().unwrap_or_else(PoisonError::into_inner);
        workers.retain(|worker| !worker.thread.is_finished());
        workers.push(RenderWorker {
            job_id,
            thread: thread::spawn(move || {
                let _drawing = drawing;
                render();
            }),
        });
    }

    /// How many render jobs this process is still running.
    pub fn running_renders(&self) -> usize {
        self.renders
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|worker| !worker.thread.is_finished())
            .count()
    }

    pub fn runtime(&self) -> &RuntimeClient {
        &self.runtime
    }

    /// Return the skills available to this project-scoped adapter.
    pub fn skills(&self) -> &[Skill] {
        &self.skills
    }

    /// Generate the deterministic project-local agent documentation bundle.
    pub fn generate_agent_docs(&self) -> Result<docs::GeneratedDocs, docs::DocsError> {
        docs::generate_agent_docs(self)
    }

    pub fn list_tools(&self) -> Vec<ToolDefinition> {
        harness::TOOL_NAMES
            .iter()
            .map(|name| self.definition(name))
            .collect()
    }

    /// The fixed system prompt for an agent on this project.
    pub fn agent_system_prompt(&self) -> String {
        harness::system_prompt(&self.skills)
    }

    /// The current annotated document and proposal state, read before
    /// every model request.
    pub fn agent_context(&self) -> gauge_providers::ContextSource {
        let runtime = self.runtime.clone();
        std::sync::Arc::new(move || harness::context(&runtime))
    }

    /// The tools for the built-in agent, named without the MCP namespace: the five it is
    /// shown, and the names they had before, which a chat begun then still calls, unlisted:
    /// each of those is an alias of the tool that does it now, with that tool's gates.
    pub fn agent_tools(&self) -> ToolMap {
        let mut tools = ToolMap::new();
        for name in harness::FORMER_TOOL_NAMES {
            let router = self.clone();
            tools.insert(
                (*name).to_owned(),
                AgentTool::cancellable_flag(
                    *name,
                    format!(
                        "Former name of a tool; see `{}`.",
                        harness::TOOL_NAMES.join("`, `")
                    ),
                    json!({"type": "object"}),
                    move |input, cancelled| {
                        let token =
                            gauge_engine::CancellationToken::from_flag(Arc::clone(cancelled));
                        if token.is_cancelled() {
                            return Err(McpError::new(McpCode::Cancelled, "operation cancelled")
                                .to_string());
                        }
                        let scoped = router.with_cancellation(token);
                        scoped
                            .call_former(name, input)
                            .map_err(|error| error.to_string())
                    },
                )
                .unlisted(),
            );
        }
        for name in harness::TOOL_NAMES {
            let definition = self.definition(name);
            let router = self.clone();
            tools.insert(
                (*name).to_owned(),
                AgentTool::cancellable_flag(
                    *name,
                    definition.description,
                    definition.input_schema,
                    move |input, cancelled| {
                        let token =
                            gauge_engine::CancellationToken::from_flag(Arc::clone(cancelled));
                        if token.is_cancelled() {
                            return Err(McpError::new(McpCode::Cancelled, "operation cancelled")
                                .to_string());
                        }
                        let scoped = router.with_cancellation(token);
                        scoped
                            .call_base(name, input)
                            .map_err(|error| error.to_string())
                    },
                ),
            );
        }
        tools
    }

    /// Run a tool `tools/list` lists, by the name it presented, for an MCP client: one of the
    /// five, and no other. The names the tools had before are not served; what an agent did
    /// by them, it does by the five, through their gates.
    pub fn call_listed(&self, presented_name: &str, arguments: Value) -> Value {
        let name = self.base_name(presented_name);
        let answer = if harness::TOOL_NAMES.contains(&name) {
            self.call_base(name, arguments)
        } else {
            Err(unknown_tool(name))
        };
        match answer {
            Ok(result) => json!({"ok": true, "result": result}),
            Err(error) => json!({"ok": false, "error": error.shape()}),
        }
    }

    /// Run a tool by the name `tools/list` presented, or by the name it had before, for a host
    /// in this process. The document and frames come back whole: the document is the agent's
    /// context and frames travel as images.
    pub fn call(&self, presented_name: &str, arguments: Value) -> Value {
        match self.answer(presented_name, arguments) {
            Ok(result) => json!({"ok": true, "result": result}),
            Err(error) => json!({"ok": false, "error": error.shape()}),
        }
    }

    /// Run a tool as [`call`](Self::call) does, and read what it answers as `T`: for a host
    /// in this process, which has the answer as its type and a refusal with its code, not
    /// `call`'s JSON to read by key.
    pub fn call_as<T: DeserializeOwned>(
        &self,
        presented_name: &str,
        arguments: Value,
    ) -> Result<T, ToolError> {
        let result = self
            .answer(presented_name, arguments)
            .map_err(|error| ToolError::Refused(error.shape()))?;
        serde_json::from_value(result).map_err(ToolError::Unread)
    }

    /// What the tool `tools/list` presented as `presented_name` answers, or its refusal.
    pub(crate) fn answer(&self, presented_name: &str, arguments: Value) -> Result<Value, McpError> {
        self.call_base(self.base_name(presented_name), arguments)
    }

    /// `presented_name` without the MCP namespace.
    fn base_name<'a>(&self, presented_name: &'a str) -> &'a str {
        if self.namespace.is_empty() {
            presented_name
        } else {
            presented_name
                .strip_prefix(&format!("{}.", self.namespace))
                .unwrap_or(presented_name)
        }
    }

    /// A tool by the name it had before the five, as the built-in agent calls it: an alias of
    /// the one that does it now.
    fn call_former(&self, name: &str, arguments: Value) -> Result<Value, McpError> {
        if self.cancel.is_cancelled() {
            return Err(McpError::new(McpCode::Cancelled, "operation cancelled"));
        }
        let _drawing = self.begin_drawing(Begins::Call)?;
        self.former(name, arguments)
    }

    fn definition(&self, base_name: &str) -> ToolDefinition {
        let name = if self.namespace.is_empty() {
            base_name.to_owned()
        } else {
            format!("{}.{}", self.namespace, base_name)
        };
        let (description, input_schema, annotations) = match base_name {
            "make" => making::metadata(),
            "run" => script::metadata(),
            _ => harness::metadata(base_name).expect(
                "callers pass only harness::TOOL_NAMES, and harness::metadata has an arm for \
                 each of them",
            ),
        };
        ToolDefinition {
            name,
            description: description.into(),
            input_schema: harness::disclosed(input_schema),
            annotations,
        }
    }

    fn call_base(&self, name: &str, arguments: Value) -> Result<Value, McpError> {
        if self.cancel.is_cancelled() {
            return Err(McpError::new(McpCode::Cancelled, "operation cancelled"));
        }
        let _drawing = self.begin_drawing(Begins::Call)?;
        match name {
            "look" => self.look(arguments),
            "edit" => self.edit(arguments),
            "render" => self.render(arguments),
            "make" => self.make(arguments),
            "run" | "script" | "python" => self.run(arguments),
            "tx" => self.tx(arguments),
            "observe" => self.observe(arguments),
            "solve" => self.solve(arguments),
            "produce" => self.produce(arguments),
            _ => Err(unknown_tool(name)),
        }
    }
}

/// The refusal of a tool by a name no tool has.
fn unknown_tool(name: &str) -> McpError {
    McpError::new(
        McpCode::UnknownTool,
        format!(
            "unknown tool `{name}`: the tools are {}",
            harness::TOOL_NAMES.join(", ")
        ),
    )
}

/// Bundled skills, then the user's (`~/.gauge/skills`), then the project's.
pub fn load_project_skills(dir: &Path) -> io::Result<Vec<Skill>> {
    let mut directories = Vec::new();
    if let Some(folder) = gauge_paths::user_dir() {
        directories.push(folder.join("skills"));
    }
    directories.push(dir.join(".gauge").join("skills"));
    load_skills_with_bundled(&directories)
}

/// The variable a program an agent's `script` runs is started with: that agent's author and
/// session, as JSON, beside the agent's mode (`GAUGE_AGENT_PERMISSIONS`). The `gauge` such a
/// program calls acts as that agent ([`acting_as`]): what it stages is the agent's; it
/// decides only what the agent's own tools would let it, in that mode; it writes into the
/// project only where those tools may; and every command of it that only the person runs (the
/// history, the remote, a making, a direct write of the document) is refused, each command
/// classed by name where `gauge` dispatches it.
///
/// What holds is that: Gauge's own tools, and the `gauge` CLI where it is started with the
/// variables a script inherits. A script runs as the person's OS user, so one that drops the
/// variables, or speaks to gauged or writes the project's files itself, has the person's
/// authority. That is why running scripts is a permission the person grants (`runs`, or
/// `auto`).
pub const ACTING_AS: &str = "GAUGE_ACTING_AS";

/// The project an agent's `script` was started in, as its real path, beside [`ACTING_AS`].
/// The `gauge` such a program calls holds every output inside it to what the agent's tools
/// may write there, even where no `project.gauge` is found above the output.
pub const ACTING_IN: &str = "GAUGE_ACTING_IN";

/// The agent this program acts as, where an agent's `script` started it ([`ACTING_AS`]);
/// none where the variable is not set, or names the person. A value that does not read as an
/// agent with a session is refused, never taken as the person.
pub fn acting_as() -> Result<Option<Author>, String> {
    let Some(raw) = std::env::var_os(ACTING_AS).filter(|raw| !raw.is_empty()) else {
        return Ok(None);
    };
    let author: Author = serde_json::from_str(&raw.to_string_lossy())
        .map_err(|error| format!("{ACTING_AS} does not read as an agent: {error}"))?;
    if author.kind == AuthorKind::Person {
        return Ok(None);
    }
    if author.session.as_deref().is_none_or(str::is_empty) {
        return Err(format!("{ACTING_AS} names an agent with no session"));
    }
    author.validate().map_err(|error| error.message)?;
    Ok(Some(author))
}

/// Where a tool may write the file `path` of the project in `dir` (from its folder, with
/// `/`), as it checks the files an agent names it: in the cache, or where an edit may write,
/// never through a link out of the project nor over its media. For a program an agent's
/// script runs, which writes in the project only where the agent's tools may.
pub fn check_output(dir: &Path, path: &str) -> Result<PathBuf, String> {
    harness::safe_project_output(dir, "output", path).map_err(|error| error.message)
}

/// What an MCP client's proposals and notes are by: `{kind: mcp, name,
/// id, role: MCP}`. `name` is the client's own `clientInfo.name`, kept as
/// `id`; the agents the editor shows by name (Claude Code, Cursor, Codex,
/// Claude) read as they spell themselves, any other client as it named
/// itself, and one that gave no name as "MCP client".
pub fn client_author(name: Option<&str>) -> Author {
    let given = name
        .and_then(|name| name.lines().map(str::trim).find(|line| !line.is_empty()))
        .map(|name| bounded_chars(name, MAX_CLIENT_NAME_CHARS));
    let key: String = given
        .as_deref()
        .unwrap_or_default()
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>()
        .to_ascii_lowercase();
    let known = KNOWN_CLIENTS
        .iter()
        .find(|(prefix, _)| key.starts_with(prefix))
        .map(|(_, name)| (*name).to_owned());
    let mut author = Author::new(
        AuthorKind::Mcp,
        known
            .or_else(|| given.clone())
            .unwrap_or_else(|| "MCP client".to_owned()),
    );
    author.id = given;
    author.role = Some("MCP".to_owned());
    author
}

/// Clients by the start of their `clientInfo.name`, letters and digits
/// only, lowercased: `claude-code`, `cursor-vscode`, `codex-mcp-client`,
/// `claude-ai` (the desktop app).
const KNOWN_CLIENTS: &[(&str, &str)] = &[
    ("claudecode", "Claude Code"),
    ("claudeai", "Claude"),
    ("cursor", "Cursor"),
    ("codex", "Codex"),
];
const MAX_CLIENT_NAME_CHARS: usize = 64;

/// `text`, cut to at most `max` characters.
fn bounded_chars(text: &str, max: usize) -> String {
    text.chars()
        .take(max)
        .collect::<String>()
        .trim_end()
        .to_owned()
}

fn runtime_error_text(error: RuntimeError) -> String {
    format!("{}: {}", error.code, error.message)
}

fn engine_error(error: gauge_engine::EngineError) -> McpError {
    match error {
        gauge_engine::EngineError::CapabilityUnavailable {
            capability,
            message,
        } => McpError::new(McpCode::CapabilityUnavailable, message)
            .with_details(json!({"capability": capability})),
        gauge_engine::EngineError::Cancelled => {
            McpError::new(McpCode::Cancelled, "operation cancelled")
        }
        error => McpError::new(McpCode::HandlerFailed, error.to_string()),
    }
}

/// Register unified GPU simulation, AOV rendering, and default oracle backends once per process.
pub fn init_unified_backends() {
    gauge_engine::init_unified_backends();
}

/// Wait for any in-process GPU context initialized by tool handlers to settle before process exit.
pub fn settle_gpu(name: &str) {
    gauge_engine::render::settle_gpu(name);
}
