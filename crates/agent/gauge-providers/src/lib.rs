//! Native agent loop and provider boundary.
//!
//! The session stores one canonical Anthropic-shaped history. Provider
//! adapters translate at the boundary, so tool execution and proposal
//! handling stay independent from a vendor SDK.

use gauge_skills::{compose_system_prompt, Skill};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

mod backend;
pub mod claude_code;
pub mod codex;
pub mod config;
mod context;
mod focus;
pub mod program;
mod provider;
pub mod server;
mod summary;
pub mod web;

pub use backend::{Abort, Backend, BackendError, Capabilities, LiveSteer, ProviderRef, Steer};
pub use context::ContextBudget;
pub use focus::{focused_request, Focus, FocusScope};
pub use provider::as_said;
pub use provider::{
    to_openai_messages, to_openai_responses_input, to_openai_responses_tool, to_openai_tool,
    AnthropicProvider, JsonHttpClient, LivePiece, LlmProvider, NormalizedTool, OpenAiProvider,
    OpenAiResponsesProvider, ProviderChunk, ProviderError, ProviderRequest, UreqHttpClient,
    DEFAULT_ANTHROPIC_MODEL, DEFAULT_OPENAI_MODEL, DEFAULT_RESPONSES_MODEL,
};
pub use summary::status;
pub use summary::{
    summarize_targets, summarize_tool_result, AgentTargetSummary, ToolResultSummary,
};

use provider::{is_tool_use, text_from_blocks};
use summary::MAX_AGENT_SUMMARY_TEXT_BYTES;

const DEFAULT_SYSTEM_PROMPT: &str = "You are a video editing assistant for Gauge. \
Edits you make are proposals: do not claim one is applied until the user accepts it.";

pub const MAX_TOOL_RESULT_IMAGES: usize = 8;
pub const MAX_TOOL_RESULT_IMAGE_BYTES: usize = 5 * 1024 * 1024;
pub const MAX_TOOL_RESULT_TOTAL_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_AGENT_EVENT_TEXT_BYTES: usize = 8 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderName {
    Anthropic,
    Openai,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiApiMode {
    Chat,
    Responses,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ProviderName {
    pub const ALL: [Self; 2] = [Self::Anthropic, Self::Openai];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::Openai => "openai",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|provider| provider.name() == text)
    }
}

impl OpenAiApiMode {
    pub const ALL: [Self; 2] = [Self::Chat, Self::Responses];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Responses => "responses",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.name() == text)
    }
}

impl ReasoningEffort {
    pub const ALL: [Self; 7] = [
        Self::None,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Xhigh,
        Self::Max,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|effort| effort.name() == text)
    }
}

/// A structured tool available to AgentSession.
pub struct AgentTool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    /// Callable by its name but not shown to a model: a former name a saved chat still calls.
    pub unlisted: bool,
    executor: Arc<ToolExecutor>,
}

type ToolExecutor = dyn Fn(Value, &Arc<AtomicBool>) -> Result<Value, String> + Send + Sync;

impl AgentTool {
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
        executor: impl Fn(Value) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
            unlisted: false,
            executor: Arc::new(move |input, _| executor(input)),
        }
    }

    pub fn cancellable(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
        executor: impl Fn(Value, &AtomicBool) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
            unlisted: false,
            executor: Arc::new(move |input, cancelled| executor(input, cancelled)),
        }
    }

    pub fn cancellable_flag(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
        executor: impl Fn(Value, &Arc<AtomicBool>) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
            unlisted: false,
            executor: Arc::new(executor),
        }
    }

    /// This tool, callable but not shown to a model.
    pub fn unlisted(mut self) -> Self {
        self.unlisted = true;
        self
    }

    fn execute(&self, input: Value, cancelled: &Arc<AtomicBool>) -> Result<Value, String> {
        (self.executor)(input, cancelled)
    }
}

pub type ToolMap = BTreeMap<String, AgentTool>;

/// Context read fresh for every model request, such as the current project
/// document. When it changes it is added to the conversation as a new
/// message, so the system prompt and everything already sent stay the same
/// and stay cached.
pub type ContextSource = Arc<dyn Fn() -> Result<String, String> + Send + Sync>;

/// Progress emitted by an agent session. Payloads intended for a UI are
/// bounded and contain summaries rather than provider or tool JSON.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgentEvent {
    TextDelta(String),
    ThinkingDelta(String),
    Steered {
        text: String,
    },
    TurnStarted {
        stop_reason: String,
    },
    ToolCallStarted {
        id: String,
        name: String,
        targets: AgentTargetSummary,
    },
    ToolCallFinished {
        id: String,
        name: String,
        ok: bool,
        summary: Box<ToolResultSummary>,
    },
    Done {
        text: String,
    },
    Aborted,
    /// How much of its input allowance the request just sent took, in the
    /// allowance's own units (see [`ContextBudget`]): what a meter shows.
    Context {
        used: u64,
        limit: u64,
    },
}

#[derive(Debug)]
pub enum AgentError {
    Provider(ProviderError),
    Tool(String),
    Serialization(String),
    TurnLimit(usize),
    ContextBudget(String),
}

impl fmt::Display for AgentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Provider(error) => error.fmt(formatter),
            Self::Tool(error) => write!(formatter, "tool error: {error}"),
            Self::Serialization(error) => write!(formatter, "serialization error: {error}"),
            Self::TurnLimit(limit) => write!(formatter, "agent reached the {limit}-turn limit"),
            Self::ContextBudget(error) => write!(formatter, "agent input budget: {error}"),
        }
    }
}

impl std::error::Error for AgentError {}

/// A provider refused thinking blocks made for a different view of the
/// conversation.
fn is_thinking_mismatch(error: &ProviderError) -> bool {
    let text = format!("{} {}", error.code, error.message);
    text.contains("`thinking` block") && text.contains("signature")
}

fn is_context_limit(error: &ProviderError) -> bool {
    let text = format!("{} {}", error.code, error.message).to_lowercase();
    [
        "context_length_exceeded",
        "maximum context length",
        "prompt is too long",
        "input is too long",
        "context window",
    ]
    .iter()
    .any(|needle| text.contains(needle))
}

pub struct AgentSession {
    pub model: String,
    pub provider: ProviderName,
    pub api_mode: OpenAiApiMode,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub system_prompt: String,
    pub messages: Vec<Value>,
    tools: ToolMap,
    context: Option<ContextSource>,
    llm: Box<dyn LlmProvider>,
    max_turns: usize,
    context_budget: ContextBudget,
    view: context::View,
    /// The context last added to the conversation.
    snapshot: Option<String>,
    /// What the last request took of its input allowance, and the allowance.
    context_use: (usize, usize),
    aborted: Arc<AtomicBool>,
    /// Follow-up messages sent while a turn is running, injected at the next tool
    /// or turn boundary so the user can steer Gauge mid-turn.
    steer: Arc<Mutex<VecDeque<String>>>,
}

impl fmt::Debug for AgentSession {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentSession")
            .field("model", &self.model)
            .field("provider", &self.provider)
            .field("api_mode", &self.api_mode)
            .field("message_count", &self.messages.len())
            .finish_non_exhaustive()
    }
}

pub struct AgentSessionOptions {
    pub provider: ProviderName,
    pub api_mode: OpenAiApiMode,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub system_prompt: Option<String>,
    pub skills: Vec<Skill>,
    pub tools: ToolMap,
    pub context: Option<ContextSource>,
    pub max_turns: usize,
    pub context_budget: ContextBudget,
}

impl Default for AgentSessionOptions {
    fn default() -> Self {
        Self {
            provider: ProviderName::Anthropic,
            api_mode: OpenAiApiMode::Chat,
            reasoning_effort: None,
            api_key: None,
            base_url: None,
            model: None,
            system_prompt: None,
            skills: Vec::new(),
            tools: BTreeMap::new(),
            context: None,
            max_turns: 32,
            context_budget: ContextBudget::from_env(),
        }
    }
}

impl AgentSession {
    pub fn new(options: AgentSessionOptions) -> Self {
        let llm: Box<dyn LlmProvider> = match (options.provider, options.api_mode) {
            (ProviderName::Anthropic, _) => Box::new(
                AnthropicProvider::new(options.api_key.clone(), options.base_url.clone())
                    .with_effort(options.reasoning_effort),
            ),
            (ProviderName::Openai, OpenAiApiMode::Chat) => Box::new(OpenAiProvider::new(
                options.api_key.clone(),
                options.base_url.clone(),
            )),
            (ProviderName::Openai, OpenAiApiMode::Responses) => {
                Box::new(OpenAiResponsesProvider::new(
                    options.api_key.clone(),
                    options.base_url.clone(),
                    options.reasoning_effort,
                ))
            }
        };
        let mut session = Self::from_provider(
            llm,
            options.model,
            options.system_prompt,
            options.skills,
            options.tools,
            options.max_turns,
            options.api_mode,
            options.reasoning_effort,
        );
        session.context_budget = options.context_budget;
        session.context = options.context;
        session
    }

    /// Read `context` before every model request.
    pub fn with_context(mut self, context: ContextSource) -> Self {
        self.context = Some(context);
        self
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "each argument is a separate setting of a new session"
    )]
    pub fn from_provider(
        llm: Box<dyn LlmProvider>,
        model: Option<String>,
        system_prompt: Option<String>,
        skills: Vec<Skill>,
        tools: ToolMap,
        max_turns: usize,
        api_mode: OpenAiApiMode,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Self {
        let provider = llm.name();
        let model = model.unwrap_or_else(|| llm.default_model().into());
        let system_prompt = compose_system_prompt(
            system_prompt.as_deref().unwrap_or(DEFAULT_SYSTEM_PROMPT),
            &skills,
        );
        Self {
            model,
            provider,
            api_mode,
            reasoning_effort,
            system_prompt,
            messages: Vec::new(),
            tools,
            context: None,
            llm,
            max_turns: max_turns.max(1),
            context_budget: ContextBudget::default(),
            view: context::View::default(),
            snapshot: None,
            context_use: (0, 0),
            aborted: Arc::new(AtomicBool::new(false)),
            steer: Arc::new(Mutex::new(VecDeque::new())),
        }
    }

    pub fn abort(&self) {
        self.aborted.store(true, Ordering::SeqCst);
        self.steer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::SeqCst)
    }

    pub fn abort_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.aborted)
    }

    /// Queue a follow-up message to steer an in-flight turn at the next boundary.
    pub fn steer(&self, message: impl Into<String>) {
        let message = message.into();
        if message.trim().is_empty() {
            return;
        }
        self.steer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(message);
    }

    /// Shared handle for injecting mid-turn steering messages from another thread.
    pub fn steer_handle(&self) -> Arc<Mutex<VecDeque<String>>> {
        Arc::clone(&self.steer)
    }

    fn has_steer(&self) -> bool {
        !self
            .steer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }

    fn take_steers(&self) -> Vec<String> {
        self.steer
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
            .filter(|text| !text.trim().is_empty())
            .collect()
    }

    pub fn normalized_tools(&self) -> Vec<NormalizedTool> {
        let mut tools = self
            .tools
            .values()
            .filter(|tool| tool.name != "session.read" && !tool.unlisted)
            .map(|tool| NormalizedTool {
                name: tool.name.clone(),
                description: tool.description.clone(),
                input_schema: tool.input_schema.clone(),
            })
            .collect::<Vec<_>>();
        tools.push(context::read_tool());
        tools
    }

    fn execute_tool(&self, name: &str, input: Value) -> Result<Value, String> {
        if name == "session.read" {
            return context::read(&self.messages, input);
        }
        self.tools
            .get(name)
            .ok_or_else(|| format!("unknown tool: {name}"))?
            .execute(input, &self.aborted)
    }

    /// Add the current context to the conversation when it differs from
    /// the last one added. The conversation only grows.
    fn add_context(&mut self) {
        let Some(context) = self.context.as_ref() else {
            return;
        };
        let text = context()
            .unwrap_or_else(|error| format!("The current project could not be read: {error}"));
        if text.is_empty() || self.snapshot.as_deref() == Some(text.as_str()) {
            return;
        }
        self.messages.push(json!({"role": "user", "content": [{
            "type": "text",
            "text": format!("{}\n\n{text}", context::SNAPSHOT_HEADER),
        }]}));
        self.snapshot = Some(text);
    }

    fn fixed_input_units(&self, tools: &[NormalizedTool]) -> Result<usize, AgentError> {
        Ok(self.system_prompt.len()
            + context::units(
                &serde_json::to_value(tools)
                    .map_err(|error| AgentError::Serialization(error.to_string()))?,
            )
            + tools.len() * 256
            + 1024)
    }

    fn provider_request(&mut self, budget: &ContextBudget) -> Result<ProviderRequest, AgentError> {
        let tools = self.normalized_tools();
        let system = self.system_prompt.clone();
        let fixed = self.fixed_input_units(&tools)?;
        let available = budget.max_input_units.checked_sub(fixed)
            .ok_or_else(|| AgentError::ContextBudget("System prompt and tool definitions exceed the input allowance. Increase the budget for this model.".into()))?;
        self.add_context();
        let view = context::fit(&self.messages, self.view, available, budget)
            .map_err(AgentError::ContextBudget)?;
        if view.archived != self.view.archived {
            // Compacting archived the project context; show it again.
            self.snapshot = None;
            self.add_context();
        }
        self.view = context::fit(&self.messages, view, available, budget)
            .map_err(AgentError::ContextBudget)?;
        let messages = context::render(&self.messages, &self.view, budget);
        self.context_use = (
            fixed.saturating_add(context::cost(&messages)),
            budget.max_input_units,
        );
        Ok(ProviderRequest {
            model: self.model.clone(),
            system,
            tools,
            messages,
        })
    }

    /// One request to the model, its text and thinking told as they arrive.
    fn stream_bounded(
        &mut self,
        on_piece: &mut dyn FnMut(LivePiece<'_>),
    ) -> Result<Vec<ProviderChunk>, AgentError> {
        /// Minimum dynamic conversation headroom preserved above fixed prompt/tool cost on a
        /// context-limit retry before switching from halving the total budget to halving the
        /// dynamic budget above `fixed`.
        const MIN_RETRY_HEADROOM: usize = 8 * 1024;

        let budget = self.context_budget.clone();
        let request = self.provider_request(&budget)?;
        let aborted = self.aborted.clone();
        let stop = move || aborted.load(Ordering::SeqCst);
        // No tools have run for a refused request. Retry once; never restart
        // an edit or replay a mutating tool call. A refusal comes before any
        // of the reply, so nothing has been told twice.
        match self.llm.stream_live_pieces(&request, on_piece, &stop) {
            Ok(chunks) => Ok(chunks),
            Err(error) if is_context_limit(&error) => {
                let fixed = self.fixed_input_units(&request.tools)?;
                let mut smaller = budget.clone();
                let halved = budget.max_input_units / 2;
                smaller.max_input_units = if halved >= fixed.saturating_add(MIN_RETRY_HEADROOM) {
                    halved
                } else {
                    fixed.saturating_add(budget.max_input_units.saturating_sub(fixed) / 2)
                };
                self.context_budget = smaller.clone();
                let request = self.provider_request(&smaller)?;
                self.llm
                    .stream_live_pieces(&request, on_piece, &stop)
                    .map_err(AgentError::Provider)
            }
            Err(error) if is_thinking_mismatch(&error) => {
                // Earlier thinking no longer matches the conversation it was
                // made in; leave it out from here on.
                self.view.thinking_from = self.messages.len();
                let request = self.provider_request(&budget)?;
                self.llm
                    .stream_live_pieces(&request, on_piece, &stop)
                    .map_err(AgentError::Provider)
            }
            Err(error) => Err(AgentError::Provider(error)),
        }
    }

    pub fn run(&mut self, user_message: &str) -> Result<String, AgentError> {
        self.run_with_events(user_message, |_| {})
    }

    pub fn run_with_events(
        &mut self,
        user_message: &str,
        mut emit: impl FnMut(AgentEvent),
    ) -> Result<String, AgentError> {
        self.messages
            .push(json!({"role": "user", "content": user_message}));
        self.aborted.store(false, Ordering::SeqCst);
        let mut final_text = String::new();

        for _ in 0..self.max_turns {
            if self.is_aborted() {
                emit(AgentEvent::Aborted);
                emit(AgentEvent::Done {
                    text: bounded_text(&final_text, MAX_AGENT_EVENT_TEXT_BYTES),
                });
                return Ok(final_text);
            }
            let chunks = self.stream_bounded(&mut |piece| match piece {
                LivePiece::Text(text) => emit(AgentEvent::TextDelta(bounded_text(
                    text,
                    MAX_AGENT_EVENT_TEXT_BYTES,
                ))),
                LivePiece::Thinking(thinking) => emit(AgentEvent::ThinkingDelta(bounded_text(
                    thinking,
                    MAX_AGENT_EVENT_TEXT_BYTES,
                ))),
            })?;
            let (used, limit) = self.context_use;
            emit(AgentEvent::Context {
                used: used as u64,
                limit: limit as u64,
            });
            if self.is_aborted() {
                // Stopped while the model wrote: what it was writing is not
                // kept, and none of the tools it was asking for runs.
                emit(AgentEvent::Aborted);
                emit(AgentEvent::Done {
                    text: bounded_text(&final_text, MAX_AGENT_EVENT_TEXT_BYTES),
                });
                return Ok(final_text);
            }
            let mut stop_reason = "end_turn".to_owned();
            let mut content = Vec::new();
            for chunk in chunks {
                if let ProviderChunk::MessageEnd {
                    stop_reason: reason,
                    content: blocks,
                } = chunk
                {
                    stop_reason = reason;
                    content = blocks;
                }
            }
            let calls = content
                .iter()
                .filter(|block| is_tool_use(block))
                .collect::<Vec<_>>();
            let mut ids = std::collections::HashSet::new();
            if (stop_reason == "tool_use") != !calls.is_empty()
                || calls.iter().any(|block| {
                    let id = block.get("id").and_then(Value::as_str).unwrap_or_default();
                    id.is_empty()
                        || !ids.insert(id)
                        || block
                            .get("name")
                            .and_then(Value::as_str)
                            .is_none_or(str::is_empty)
                        || !block.get("input").is_some_and(Value::is_object)
                })
            {
                return Err(AgentError::Provider(ProviderError::new("INVALID_PROVIDER_RESPONSE","Tool calls must have unique non-empty IDs, names, object inputs, and a tool-use stop reason. No tools were executed.")));
            }
            if stop_reason == "refusal" {
                return Err(AgentError::Provider(ProviderError::new(
                    "REFUSED",
                    "The model declined this request.",
                )));
            }
            if stop_reason == "error" {
                let err_msg = text_from_blocks(&content);
                return Err(AgentError::Provider(ProviderError::new(
                    "PROVIDER_STREAM_ERROR",
                    if err_msg.is_empty() {
                        "The provider stream ended with an error.".to_owned()
                    } else {
                        err_msg
                    },
                )));
            }
            emit(AgentEvent::TurnStarted {
                stop_reason: bounded_text(&stop_reason, MAX_AGENT_SUMMARY_TEXT_BYTES),
            });
            self.messages
                .push(json!({"role": "assistant", "content": content}));
            let text = text_from_blocks(&content);
            if stop_reason != "tool_use" {
                let steers = self.take_steers();
                if !steers.is_empty() {
                    let mut blocks = Vec::with_capacity(steers.len());
                    for steer in steers {
                        emit(AgentEvent::Steered {
                            text: bounded_text(&steer, MAX_AGENT_EVENT_TEXT_BYTES),
                        });
                        blocks.push(json!({"type": "text", "text": steer}));
                    }
                    self.messages
                        .push(json!({"role": "user", "content": blocks}));
                    continue;
                }
                final_text.push_str(&text);
                emit(AgentEvent::Done {
                    text: bounded_text(&final_text, MAX_AGENT_EVENT_TEXT_BYTES),
                });
                return Ok(final_text);
            }

            let mut result_blocks = Vec::new();
            for block in content.iter().filter(|block| is_tool_use(block)) {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("call_tool")
                    .to_owned();
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                if !self.is_aborted() && self.has_steer() {
                    // Close the unexecuted tool call cleanly so provider transcripts
                    // keep a matching tool_result for every tool_use block, then hand
                    // control immediately to the user's follow-up message.
                    result_blocks.push(json!({
                        "type": "tool_result",
                        "tool_use_id": id,
                        "content": "{\"skipped\":\"User sent a follow-up message.\"}",
                        "is_error": false,
                    }));
                    continue;
                }
                let event_name = name.clone();
                let targets = summarize_targets(&input);
                emit(AgentEvent::ToolCallStarted {
                    id: bounded_text(&id, MAX_AGENT_SUMMARY_TEXT_BYTES),
                    name: bounded_text(&event_name, MAX_AGENT_SUMMARY_TEXT_BYTES),
                    targets,
                });
                let output = if self.is_aborted() {
                    Err("Agent aborted before this tool executed".into())
                } else {
                    self.execute_tool(&name, input)
                };
                let (ok, summary, canonical) = match output {
                    Ok(value) => {
                        let ok = value.get("isError").and_then(Value::as_bool) != Some(true);
                        let summary = summarize_tool_result(&value);
                        match normalize_tool_result(value) {
                            Ok(canonical) => (ok, summary, canonical),
                            Err(error) => (false, ToolResultSummary::from_error(&error), Value::String(json!({"error":error,"note":"Tool execution finished but its evidence could not be represented. Recheck project state before retrying a mutation."}).to_string())),
                        }
                    }
                    Err(error) => {
                        let canonical = Value::String(
                            serde_json::to_string(&json!({"error": error}))
                                .unwrap_or_else(|_| "{\"error\":\"tool failed\"}".into()),
                        );
                        (false, ToolResultSummary::from_error(&error), canonical)
                    }
                };
                emit(AgentEvent::ToolCallFinished {
                    id: bounded_text(&id, MAX_AGENT_SUMMARY_TEXT_BYTES),
                    name: bounded_text(&event_name, MAX_AGENT_SUMMARY_TEXT_BYTES),
                    ok,
                    summary: Box::new(summary),
                });
                result_blocks.push(json!({
                    "type": "tool_result",
                    "tool_use_id": id,
                    "content": canonical,
                    "is_error": !ok,
                }));
            }
            if !self.is_aborted() {
                for steer in self.take_steers() {
                    emit(AgentEvent::Steered {
                        text: bounded_text(&steer, MAX_AGENT_EVENT_TEXT_BYTES),
                    });
                    result_blocks.push(json!({"type": "text", "text": steer}));
                }
            }
            self.messages
                .push(json!({"role": "user", "content": result_blocks}));
            if self.is_aborted() {
                emit(AgentEvent::Aborted);
                emit(AgentEvent::Done {
                    text: bounded_text(&final_text, MAX_AGENT_EVENT_TEXT_BYTES),
                });
                return Ok(final_text);
            }
        }
        Err(AgentError::TurnLimit(self.max_turns))
    }

    pub fn save(&self, path: &Path) -> Result<(), AgentError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|error| AgentError::Serialization(error.to_string()))?;
        }
        let json = serde_json::to_vec_pretty(&self.messages)
            .map_err(|error| AgentError::Serialization(error.to_string()))?;
        fs::write(path, json).map_err(|error| AgentError::Serialization(error.to_string()))
    }

    pub fn load(path: &Path, options: AgentSessionOptions) -> Result<Self, AgentError> {
        let mut session = Self::new(options);
        session.restore(path)?;
        Ok(session)
    }

    /// Keep the conversation so far at `path`, to [`AgentSession::restore`]
    /// in a later session: written whole and then renamed over the one
    /// before, so a reader never finds half of it. Pictures older than the
    /// last few messages give way to a line saying so, which keeps the file
    /// small; what the model said of them stays.
    pub fn keep(&self, path: &Path) -> Result<(), AgentError> {
        let error = |error: std::io::Error| AgentError::Serialization(error.to_string());
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(error)?;
        }
        let recent = self.messages.len().saturating_sub(KEPT_PICTURE_MESSAGES);
        let messages: Vec<Value> = self
            .messages
            .iter()
            .enumerate()
            .map(|(index, message)| {
                if index >= recent {
                    message.clone()
                } else {
                    without_pictures(message)
                }
            })
            .collect();
        let json = serde_json::to_vec(&messages)
            .map_err(|error| AgentError::Serialization(error.to_string()))?;
        let partial = path.with_extension("partial");
        fs::write(&partial, json).map_err(error)?;
        fs::rename(&partial, path).map_err(error)
    }

    /// Go on from a conversation kept with [`AgentSession::keep`] (or
    /// [`AgentSession::save`]), in place of this session's own.
    pub fn restore(&mut self, path: &Path) -> Result<(), AgentError> {
        let bytes = fs::read(path).map_err(|error| AgentError::Serialization(error.to_string()))?;
        let messages: Vec<Value> = serde_json::from_slice(&bytes)
            .map_err(|error| AgentError::Serialization(error.to_string()))?;
        if messages.iter().any(|message| !message.is_object()) {
            return Err(AgentError::Serialization(
                "a kept conversation holds something other than messages".into(),
            ));
        }
        self.messages = messages;
        // Thinking from the earlier session was made for a view of it this
        // session does not reproduce, and the project is read afresh.
        self.view = context::View {
            thinking_from: self.messages.len(),
            ..context::View::default()
        };
        self.snapshot = None;
        Ok(())
    }

    /// How many messages the conversation holds.
    pub fn message_count(&self) -> usize {
        self.messages.len()
    }
}

/// The last messages whose pictures [`AgentSession::keep`] keeps.
const KEPT_PICTURE_MESSAGES: usize = 8;

/// `message` with each picture in it, at any depth, as a line saying one
/// was there.
fn without_pictures(message: &Value) -> Value {
    match message {
        Value::Object(object) if object.get("type").and_then(Value::as_str) == Some("image") => {
            json!({"type": "text", "text": "[a picture shown here is not kept]"})
        }
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, value)| (key.clone(), without_pictures(value)))
                .collect(),
        ),
        Value::Array(values) => Value::Array(values.iter().map(without_pictures).collect()),
        other => other.clone(),
    }
}

fn bounded_text(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_owned();
    }
    let suffix = "…";
    let limit = max_bytes.saturating_sub(suffix.len());
    let mut end = 0;
    for (index, character) in value.char_indices() {
        let next = index + character.len_utf8();
        if next > limit {
            break;
        }
        end = next;
    }
    format!("{}{}", &value[..end], suffix)
}

fn normalize_tool_result(mut value: Value) -> Result<Value, String> {
    // Native observations use imageBase64/audioBase64 beside path/time metadata.
    // Promote images to image blocks, and drop inline audio bytes for text/vision
    // built-in chat sessions (MCP clients receive audio as `type: "audio"` blocks;
    // the cached WAV remains on disk at `path`).
    if value.get("type").and_then(Value::as_str) != Some("multimodal_tool_result") {
        let _ = take_inline_audio(&mut value, "audioIndex");
        let images: Vec<Value> = take_inline_images(&mut value, "imageIndex")
            .into_iter()
            .map(|image| json!({"mediaType": image.media_type, "data": image.data, "label": image.label}))
            .collect();
        if !images.is_empty() {
            value = json!({"type":"multimodal_tool_result","metadata":value,"images":images});
        }
    }
    if value.get("type").and_then(Value::as_str) != Some("multimodal_tool_result") {
        return Ok(Value::String(
            serde_json::to_string(&value).map_err(|error| error.to_string())?,
        ));
    }
    let images = value
        .get("images")
        .and_then(Value::as_array)
        .ok_or_else(|| "multimodal tool result images must be an array".to_owned())?;
    if images.is_empty() {
        return Err("a multimodal tool result must contain an image".into());
    }
    if images.len() > MAX_TOOL_RESULT_IMAGES {
        return Err(format!(
            "a tool result may contain at most {MAX_TOOL_RESULT_IMAGES} images"
        ));
    }
    let mut total = 0usize;
    let mut blocks = Vec::new();
    if let Some(text) = value.get("text").and_then(Value::as_str)
        && !text.is_empty()
    {
        blocks.push(json!({"type": "text", "text": text}));
    }
    if let Some(metadata) = value.get("metadata") {
        blocks.push(json!({
            "type": "text",
            "text": serde_json::to_string(metadata).map_err(|error| error.to_string())?,
        }));
    }
    for (index, image) in images.iter().enumerate() {
        let encoded = image
            .get("data")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("tool result image {} has no data", index + 1))?;
        let (media_type, encoded) = if let Some((header, data)) = encoded.split_once(",") {
            if !header.starts_with("data:image/") || !header.ends_with(";base64") {
                return Err(format!(
                    "tool result image {} has invalid data URL",
                    index + 1
                ));
            }
            let media_type = header
                .strip_prefix("data:")
                .unwrap_or_default()
                .strip_suffix(";base64")
                .unwrap_or_default();
            (media_type.to_owned(), data)
        } else {
            (
                image
                    .get("mediaType")
                    .or_else(|| image.get("media_type"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                encoded,
            )
        };
        if !matches!(media_type.as_str(), "image/png" | "image/jpeg") {
            return Err(format!(
                "tool result image {} has unsupported media type",
                index + 1
            ));
        }
        let compact: std::borrow::Cow<'_, str> = if encoded.bytes().any(|b| b.is_ascii_whitespace())
        {
            std::borrow::Cow::Owned(encoded.split_whitespace().collect())
        } else {
            std::borrow::Cow::Borrowed(encoded)
        };
        let decoded_len = validated_base64_decoded_len(&compact)
            .ok_or_else(|| format!("tool result image {} is not valid base64", index + 1))?;
        if decoded_len == 0 || decoded_len > MAX_TOOL_RESULT_IMAGE_BYTES {
            return Err(format!(
                "tool result image {} exceeds its byte limit",
                index + 1
            ));
        }
        total += decoded_len;
        if total > MAX_TOOL_RESULT_TOTAL_IMAGE_BYTES {
            return Err("tool result images exceed their total byte limit".into());
        }
        // Which image this is, said right before it: several in a row say
        // nothing of themselves.
        if let Some(label) = image.get("label").and_then(Value::as_str) {
            blocks.push(json!({"type": "text", "text": label}));
        }
        blocks.push(json!({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": compact,
            }
        }));
    }
    if !blocks
        .iter()
        .any(|block| block.get("type").and_then(Value::as_str) == Some("text"))
    {
        blocks.insert(
            0,
            json!({"type": "text", "text": format!("Tool returned {} image(s).", images.len())}),
        );
    }
    Ok(Value::Array(blocks))
}

/// Validate canonical padded standard base64 (RFC 4648) and return its exact decoded byte length
/// without allocating a decoded buffer.
fn validated_base64_decoded_len(encoded: &str) -> Option<usize> {
    let bytes = encoded.as_bytes();
    if bytes.is_empty() {
        return Some(0);
    }
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let pad = if bytes.ends_with(b"==") {
        2
    } else if bytes.ends_with(b"=") {
        1
    } else {
        0
    };
    let data = &bytes[..bytes.len() - pad];
    for &b in data {
        val(b)?;
    }
    if pad == 1 && (val(*data.last()?)? & 0x03) != 0 {
        return None;
    }
    if pad == 2 && (val(*data.last()?)? & 0x0f) != 0 {
        return None;
    }
    Some((bytes.len() / 4) * 3 - pad)
}

/// An image a tool's answer carried inline, taken out of it.
pub struct InlineImage {
    /// Which image it is and what it shows: its number, where it was in the
    /// answer, and the time or frames given beside it, such as `image 0:
    /// preview.before, frames 00:00:03:23, 00:00:04:00`.
    pub label: String,
    /// `image/png` unless the answer said otherwise beside it.
    pub media_type: String,
    /// The image, base64.
    pub data: String,
}

/// Take every `imageBase64` out of `value`, leaving under `index_key` the
/// image's number where its data was. The images come in the order the
/// answer reads, a `before` ahead of its `after`, each with a label that
/// says which it is.
pub fn take_inline_images(value: &mut Value, index_key: &str) -> Vec<InlineImage> {
    let mut images = Vec::new();
    collect_inline_images(value, index_key, &mut String::new(), &mut images);
    images
}

fn collect_inline_images(
    value: &mut Value,
    index_key: &str,
    path: &mut String,
    images: &mut Vec<InlineImage>,
) {
    match value {
        Value::Object(object) => {
            if let Some(Value::String(data)) = object.remove("imageBase64") {
                let media_type = object
                    .get("mediaType")
                    .and_then(Value::as_str)
                    .unwrap_or("image/png")
                    .to_owned();
                // What the answer says beside the image of what it shows.
                let shows = if let Some(at) = object.get("at").and_then(Value::as_str) {
                    format!(" at {at}")
                } else if let Some(time) = object.get("time").and_then(Value::as_f64) {
                    format!(" at {time}s")
                } else if let Some(frames) = object.get("frames").and_then(Value::as_array) {
                    let frames: Vec<&str> = frames.iter().filter_map(Value::as_str).collect();
                    if frames.is_empty() {
                        String::new()
                    } else {
                        format!(", frames {}", frames.join(", "))
                    }
                } else {
                    String::new()
                };
                let place = if path.is_empty() {
                    "the answer"
                } else {
                    path.as_str()
                };
                object.insert(index_key.to_owned(), json!(images.len()));
                images.push(InlineImage {
                    label: format!("image {}: {place}{shows}", images.len()),
                    media_type,
                    data,
                });
            }
            // As they are written, but what was before ahead of what is
            // after: an answer's keys are otherwise read in letter order.
            let mut keys: Vec<String> = object.keys().cloned().collect();
            if let (Some(before), Some(after)) = (
                keys.iter().position(|key| key == "before"),
                keys.iter().position(|key| key == "after"),
            ) && after < before
            {
                keys.swap(before, after);
            }
            for key in keys {
                let length = path.len();
                if !path.is_empty() {
                    path.push('.');
                }
                path.push_str(&key);
                if let Some(nested) = object.get_mut(&key) {
                    collect_inline_images(nested, index_key, path, images);
                }
                path.truncate(length);
            }
        }
        Value::Array(values) => {
            for (index, nested) in values.iter_mut().enumerate() {
                let length = path.len();
                path.push_str(&format!("[{index}]"));
                collect_inline_images(nested, index_key, path, images);
                path.truncate(length);
            }
        }
        _ => {}
    }
}

/// An audio clip a tool's answer carried inline, taken out of it.
pub struct InlineAudio {
    /// Which clip it is and what range it covers, such as
    /// `audio 0: the answer (00:00:00:00–00:00:05:00)`.
    pub label: String,
    /// `audio/wav` unless the answer said otherwise beside it.
    pub media_type: String,
    /// The audio bytes, base64.
    pub data: String,
}

/// Take every `audioBase64` out of `value`, leaving under `index_key` the
/// clip's number where its data was.
pub fn take_inline_audio(value: &mut Value, index_key: &str) -> Vec<InlineAudio> {
    let mut clips = Vec::new();
    collect_inline_audio(value, index_key, &mut String::new(), &mut clips);
    clips
}

fn collect_inline_audio(
    value: &mut Value,
    index_key: &str,
    path: &mut String,
    clips: &mut Vec<InlineAudio>,
) {
    match value {
        Value::Object(object) => {
            if let Some(Value::String(data)) = object.remove("audioBase64") {
                let media_type = object
                    .get("mediaType")
                    .and_then(Value::as_str)
                    .unwrap_or("audio/wav")
                    .to_owned();
                let range = match (
                    object.get("from").and_then(Value::as_str),
                    object.get("to").and_then(Value::as_str),
                ) {
                    (Some(from), Some(to)) => format!(" ({from}–{to})"),
                    _ => String::new(),
                };
                let place = if path.is_empty() {
                    "the answer"
                } else {
                    path.as_str()
                };
                object.insert(index_key.to_owned(), json!(clips.len()));
                clips.push(InlineAudio {
                    label: format!("audio {}: {place}{range}", clips.len()),
                    media_type,
                    data,
                });
            }
            let mut keys: Vec<String> = object.keys().cloned().collect();
            if let (Some(before), Some(after)) = (
                keys.iter().position(|key| key == "before"),
                keys.iter().position(|key| key == "after"),
            ) && after < before
            {
                keys.swap(before, after);
            }
            for key in keys {
                let length = path.len();
                if !path.is_empty() {
                    path.push('.');
                }
                path.push_str(&key);
                if let Some(nested) = object.get_mut(&key) {
                    collect_inline_audio(nested, index_key, path, clips);
                }
                path.truncate(length);
            }
        }
        Value::Array(values) => {
            for (index, nested) in values.iter_mut().enumerate() {
                let length = path.len();
                path.push_str(&format!("[{index}]"));
                collect_inline_audio(nested, index_key, path, clips);
                path.truncate(length);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct FakeProvider {
        chunks: Vec<ProviderChunk>,
    }

    impl LlmProvider for FakeProvider {
        fn name(&self) -> ProviderName {
            ProviderName::Anthropic
        }

        fn default_model(&self) -> &'static str {
            DEFAULT_ANTHROPIC_MODEL
        }

        fn stream(&self, _request: &ProviderRequest) -> Result<Vec<ProviderChunk>, ProviderError> {
            Ok(self.chunks.clone())
        }
    }

    #[test]
    fn protocol_conformance_fixture_matches_provider_translations() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../fixtures/protocol/conformance.json"
        ))
        .expect("protocol fixture");
        let provider = &fixture["provider"];
        let tool: NormalizedTool =
            serde_json::from_value(provider["tool"].clone()).expect("normalized tool");
        assert_eq!(to_openai_tool(&tool), provider["expected_chat_tools"][0]);
        assert_eq!(
            to_openai_responses_tool(&tool),
            provider["expected_responses_tools"][0]
        );
        let messages = provider["messages"].as_array().expect("messages");
        assert_eq!(
            Value::Array(to_openai_messages(messages)),
            provider["expected_chat_messages"]
        );
        assert_eq!(
            Value::Array(to_openai_responses_input(messages)),
            provider["expected_responses_input"]
        );
    }

    #[test]
    fn a_thinking_mismatch_retries_once_without_earlier_thinking() {
        struct Strict {
            requests: Arc<Mutex<Vec<ProviderRequest>>>,
        }
        impl LlmProvider for Strict {
            fn name(&self) -> ProviderName {
                ProviderName::Anthropic
            }
            fn default_model(&self) -> &'static str {
                "test"
            }
            fn stream(
                &self,
                request: &ProviderRequest,
            ) -> Result<Vec<ProviderChunk>, ProviderError> {
                self.requests.lock().unwrap().push(request.clone());
                if request
                    .messages
                    .iter()
                    .any(|m| m.to_string().contains("\"thinking\""))
                {
                    return Err(ProviderError::new(
                        "invalid_request_error",
                        "messages.1.content.0: Invalid `signature` in `thinking` block.",
                    ));
                }
                Ok(vec![ProviderChunk::MessageEnd {
                    stop_reason: "end_turn".into(),
                    content: vec![json!({"type":"text","text":"done"})],
                }])
            }
        }
        let requests = Arc::new(Mutex::new(Vec::new()));
        let mut session = AgentSession::from_provider(
            Box::new(Strict {
                requests: Arc::clone(&requests),
            }),
            None,
            None,
            vec![],
            ToolMap::new(),
            2,
            OpenAiApiMode::Chat,
            None,
        );
        session.messages = vec![
            json!({"role":"user","content":"first"}),
            json!({"role":"assistant","content":[{"type":"thinking","thinking":"","signature":"old"},{"type":"text","text":"ok"}]}),
        ];
        assert_eq!(session.run("again").unwrap(), "done");
        assert_eq!(requests.lock().unwrap().len(), 2);
        assert!(
            session.messages[1].to_string().contains("old"),
            "the transcript keeps it"
        );
    }

    #[test]
    fn context_is_added_when_it_changes_and_the_conversation_only_grows() {
        struct RecordingProvider {
            requests: Arc<Mutex<Vec<ProviderRequest>>>,
        }
        impl LlmProvider for RecordingProvider {
            fn name(&self) -> ProviderName {
                ProviderName::Anthropic
            }
            fn default_model(&self) -> &'static str {
                "test"
            }
            fn stream(
                &self,
                request: &ProviderRequest,
            ) -> Result<Vec<ProviderChunk>, ProviderError> {
                let mut requests = self.requests.lock().unwrap();
                requests.push(request.clone());
                // Two edits, then a look that changes nothing, then done.
                let (stop, content) = match requests.len() {
                    1 | 2 => (
                        "tool_use",
                        json!({"type":"tool_use","id":format!("edit_{}", requests.len()),"name":"edit","input":{}}),
                    ),
                    3 => (
                        "tool_use",
                        json!({"type":"tool_use","id":"look_3","name":"look","input":{}}),
                    ),
                    _ => ("end_turn", json!({"type":"text","text":"done"})),
                };
                Ok(vec![ProviderChunk::MessageEnd {
                    stop_reason: stop.into(),
                    content: vec![
                        json!({"type":"thinking","thinking":"","signature":"sig"}),
                        content,
                    ],
                }])
            }
        }
        let requests = Arc::new(Mutex::new(Vec::new()));
        let revision = Arc::new(std::sync::atomic::AtomicU64::new(1));
        let mut tools = ToolMap::new();
        let edited = Arc::clone(&revision);
        tools.insert(
            "edit".into(),
            AgentTool::new("edit", "edit", json!({"type":"object"}), move |_| {
                edited.fetch_add(1, Ordering::SeqCst);
                Ok(json!({"staged":true}))
            }),
        );
        tools.insert(
            "look".into(),
            AgentTool::new("look", "look", json!({"type":"object"}), |_| Ok(json!({}))),
        );
        let read = Arc::clone(&revision);
        let mut session = AgentSession::from_provider(
            Box::new(RecordingProvider {
                requests: Arc::clone(&requests),
            }),
            None,
            Some("fixed".into()),
            vec![],
            tools,
            8,
            OpenAiApiMode::Chat,
            None,
        )
        .with_context(Arc::new(move || {
            Ok(format!("revision {}", read.load(Ordering::SeqCst)))
        }));
        assert_eq!(session.run("cut it").unwrap(), "done");
        let requests = requests.lock().unwrap();
        assert!(requests.iter().all(|request| request.system == "fixed"));
        for pair in requests.windows(2) {
            assert_eq!(
                pair[1].messages[..pair[0].messages.len()],
                pair[0].messages[..],
                "every request extends the one before it"
            );
        }
        let snapshots = requests
            .last()
            .unwrap()
            .messages
            .iter()
            .filter_map(|message| message["content"][0]["text"].as_str())
            .filter(|text| text.starts_with(context::SNAPSHOT_HEADER))
            .map(|text| text.lines().last().unwrap().to_owned())
            .collect::<Vec<_>>();
        // A snapshot for each revision, none for the look that changed nothing.
        assert_eq!(snapshots, ["revision 1", "revision 2", "revision 3"]);
        assert_eq!(
            requests[3].messages[2]["content"][0]["signature"], "sig",
            "thinking goes back unchanged"
        );
        let names = session
            .normalized_tools()
            .into_iter()
            .map(|tool| tool.name)
            .collect::<Vec<_>>();
        assert_eq!(names, ["edit", "look", "session.read"]);
        assert!(session.execute_tool("tools.call", json!({})).is_err());
    }

    #[test]
    fn context_retry_shrinks_only_provider_view_and_never_repeats_an_edit() {
        struct LimitedProvider {
            requests: Arc<Mutex<Vec<ProviderRequest>>>,
        }
        impl LlmProvider for LimitedProvider {
            fn name(&self) -> ProviderName {
                ProviderName::Anthropic
            }
            fn default_model(&self) -> &'static str {
                "test"
            }
            fn stream(
                &self,
                request: &ProviderRequest,
            ) -> Result<Vec<ProviderChunk>, ProviderError> {
                let mut requests = self.requests.lock().unwrap();
                requests.push(request.clone());
                match requests.len() {
                    1 => Err(ProviderError::new(
                        "context_length_exceeded",
                        "prompt is too long",
                    )),
                    2 => Ok(vec![ProviderChunk::MessageEnd {
                        stop_reason: "tool_use".into(),
                        content: vec![
                            json!({"type":"tool_use","id":"edit-1","name":"edit","input":{}}),
                        ],
                    }]),
                    _ => Ok(vec![ProviderChunk::MessageEnd {
                        stop_reason: "end_turn".into(),
                        content: vec![json!({"type":"text","text":"awaiting review"})],
                    }]),
                }
            }
        }
        let requests = Arc::new(Mutex::new(Vec::new()));
        let executions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = executions.clone();
        let mut tools = ToolMap::new();
        tools.insert(
            "edit".into(),
            AgentTool::new("edit", "stage", json!({"type":"object"}), move |_| {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok(json!({"status":"awaiting_review","revision":7,"evidence":"x".repeat(100_000)}))
            }),
        );
        let mut session = AgentSession::from_provider(
            Box::new(LimitedProvider {
                requests: requests.clone(),
            }),
            None,
            None,
            vec![],
            tools,
            3,
            OpenAiApiMode::Chat,
            None,
        );
        assert_eq!(
            session
                .run("Preserve the music and trim the opening")
                .unwrap(),
            "awaiting review"
        );
        assert_eq!(executions.load(Ordering::SeqCst), 1);
        assert_eq!(
            session.context_budget.max_input_units,
            ContextBudget::default().max_input_units / 2
        );
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 3);
        assert!(
            requests[2].messages.last().unwrap()["content"][0]["content"]
                .as_str()
                .unwrap()
                .contains("session.read")
        );
        assert!(
            session.messages[2]["content"][0]["content"]
                .as_str()
                .unwrap()
                .len()
                > 100_000
        );
    }

    #[test]
    fn context_limit_retry_stays_above_fixed_prompt_and_tools_cost() {
        struct RejectOnceProvider {
            calls: Arc<Mutex<usize>>,
            seen_messages: Arc<Mutex<Vec<usize>>>,
        }
        impl LlmProvider for RejectOnceProvider {
            fn name(&self) -> ProviderName {
                ProviderName::Anthropic
            }
            fn default_model(&self) -> &'static str {
                "test"
            }
            fn stream(
                &self,
                request: &ProviderRequest,
            ) -> Result<Vec<ProviderChunk>, ProviderError> {
                let mut calls = self.calls.lock().unwrap();
                *calls += 1;
                self.seen_messages
                    .lock()
                    .unwrap()
                    .push(context::cost(&request.messages));
                match *calls {
                    1 => Ok(vec![ProviderChunk::MessageEnd {
                        stop_reason: "tool_use".into(),
                        content: vec![
                            json!({"type":"tool_use","id":"call-1","name":"look","input":{}}),
                        ],
                    }]),
                    2 => Err(ProviderError::new(
                        "HTTP_400",
                        "prompt is too long: maximum context length exceeded",
                    )),
                    _ => Ok(vec![ProviderChunk::MessageEnd {
                        stop_reason: "end_turn".into(),
                        content: vec![json!({"type":"text","text":"recovered after compaction"})],
                    }]),
                }
            }
        }

        let calls = Arc::new(Mutex::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut tools = ToolMap::new();
        tools.insert(
            "look".into(),
            AgentTool::new("look", "inspect", json!({"type":"object"}), |_| {
                Ok(json!({"evidence": "z".repeat(40_000)}))
            }),
        );
        // Large fixed system prompt (> half of default 192 KiB budget) simulating extra MCP servers.
        let mut session = AgentSession::from_provider(
            Box::new(RejectOnceProvider {
                calls: Arc::clone(&calls),
                seen_messages: Arc::clone(&seen),
            }),
            None,
            Some("s".repeat(120_000)),
            vec![],
            tools,
            3,
            OpenAiApiMode::Chat,
            None,
        );
        let reply = session.run("inspect the sequence").unwrap();
        assert_eq!(reply, "recovered after compaction");
        assert_eq!(*calls.lock().unwrap(), 3);
        let fixed = session
            .fixed_input_units(&session.normalized_tools())
            .unwrap();
        assert!(
            session.context_budget.max_input_units > fixed,
            "retry budget {} must remain above fixed cost {}",
            session.context_budget.max_input_units,
            fixed
        );
        assert!(
            session.context_budget.max_input_units < ContextBudget::default().max_input_units,
            "retry budget must strictly shrink"
        );
    }

    #[test]
    fn cancellation_keeps_results_of_completed_tools_and_closes_pending_calls() {
        let provider = FakeProvider {
            chunks: vec![ProviderChunk::MessageEnd {
                stop_reason: "tool_use".into(),
                content: vec![
                    json!({"type":"tool_use","id":"first","name":"first","input":{}}),
                    json!({"type":"tool_use","id":"second","name":"second","input":{}}),
                ],
            }],
        };
        let token = Arc::new(Mutex::new(None::<Arc<AtomicBool>>));
        let stop = token.clone();
        let mut tools = ToolMap::new();
        tools.insert(
            "first".into(),
            AgentTool::new("first", "stage", json!({"type":"object"}), move |_| {
                stop.lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .store(true, Ordering::SeqCst);
                Ok(json!({"status":"awaiting_review","proposalId":"p1"}))
            }),
        );
        tools.insert(
            "second".into(),
            AgentTool::new("second", "must not run", json!({"type":"object"}), |_| {
                panic!("cancelled tool executed")
            }),
        );
        let mut session = AgentSession::from_provider(
            Box::new(provider),
            None,
            None,
            vec![],
            tools,
            2,
            OpenAiApiMode::Chat,
            None,
        );
        *token.lock().unwrap() = Some(session.abort_handle());
        session.run("make a proposal").unwrap();
        let blocks = session.messages[2]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["is_error"], false);
        assert_eq!(blocks[1]["is_error"], true);
        assert!(blocks[0]["content"].as_str().unwrap().contains("p1"));
    }

    #[test]
    fn malformed_tool_turn_is_rejected_before_execution_or_history_append() {
        for content in [
            vec![],
            vec![
                json!({"type":"tool_use","id":"duplicate","name":"edit","input":{}}),
                json!({"type":"tool_use","id":"duplicate","name":"edit","input":{}}),
            ],
        ] {
            let provider = FakeProvider {
                chunks: vec![ProviderChunk::MessageEnd {
                    stop_reason: "tool_use".into(),
                    content,
                }],
            };
            let mut session = AgentSession::from_provider(
                Box::new(provider),
                None,
                None,
                vec![],
                ToolMap::new(),
                2,
                OpenAiApiMode::Chat,
                None,
            );
            assert!(session
                .run("edit")
                .unwrap_err()
                .to_string()
                .contains("INVALID_PROVIDER_RESPONSE"));
            assert_eq!(session.messages.len(), 1);
        }
    }

    #[test]
    fn a_summary_says_what_was_handed_off_and_what_is_the_cut_itself() {
        // A hand-off names its format; a render says whether it is the cut the person keeps.
        let handed = summarize_tool_result(&json!({
            "result": {"handoff": "srt", "output": "/project/deliveries/Cut.srt"},
        }));
        assert!(handed.handoff && !handed.deliverable);
        assert_eq!(handed.artifact_paths, vec!["/project/deliveries/Cut.srt"]);
        let rendered = summarize_tool_result(&json!({
            "result": {"status": "completed", "deliverable": true, "output": "/project/deliveries/Cut.mov"},
        }));
        assert!(rendered.deliverable && !rendered.handoff);
        // A key of that name that names no format hands nothing off.
        let other = summarize_tool_result(&json!({"result": {"handoff": null}}));
        assert!(!other.handoff);
    }

    #[test]
    fn agent_events_expose_bounded_tool_summaries_without_raw_payloads() {
        let targets = summarize_targets(&json!({
            "command": {
                "type": "update_clip",
                "clipId": "clip-1",
                "trackId": "track-1",
            },
            "sourceId": "source-1",
        }));
        assert_eq!(targets.sources, vec!["source-1"]);
        assert_eq!(targets.clips, vec!["clip-1"]);
        assert_eq!(targets.tracks, vec!["track-1"]);
        // A target named by its key alone, as a tool's input or envelope names it.
        let targets = summarize_targets(&json!({
            "ops": [{"op": "split", "clip": "c1"}, {"op": "delete", "clips": ["c2", "c3"]}],
            "targets": {"clips": ["c4"], "tracks": ["V2"], "times": ["00:00:01:00"]},
        }));
        assert_eq!(targets.clips, vec!["c1", "c2", "c3", "c4"]);
        assert_eq!(targets.tracks, vec!["V2"]);
        assert_eq!(targets.times, vec!["00:00:01:00"]);
        // What a result says at its top is read however long the rest of it is.
        let long: Vec<Value> = (0..400).map(|index| json!({"n": index})).collect();
        let summary = summarize_tool_result(&json!({
            "a": long,
            "proposal": "p-7",
            "status": "awaiting_review",
            "revision": 4,
        }));
        assert_eq!(summary.proposal.as_deref(), Some("p-7"));
        assert_eq!(summary.status.as_deref(), Some("awaiting_review"));
        assert_eq!(summary.revision, Some(4));
        // And so is what it says under keys that sort after a long list, at any depth: the
        // list is held to its share of the walk.
        let clips: Vec<Value> = (0..400)
            .map(|index| json!({"id": format!("c{index}"), "detail": {"metrics": [1, 2, 3]}}))
            .collect();
        let summary = summarize_tool_result(&json!({
            "result": {
                "clips": clips,
                "made": {"media": "plate", "output": "/project/out.mp4", "script": "grade.py"},
                "render": {"deliverable": true},
                "targets": {"tracks": ["V9"]},
                "zz": {"error": "the last thing said"},
            },
        }));
        assert_eq!(summary.media.as_deref(), Some("plate"));
        assert_eq!(summary.script.as_deref(), Some("grade.py"));
        assert_eq!(summary.artifact_paths, vec!["/project/out.mp4"]);
        assert!(summary.deliverable);
        assert_eq!(summary.targets.tracks, vec!["V9"]);
        assert_eq!(summary.error.as_deref(), Some("the last thing said"));
        assert!(summary.truncated);
        // A result within the bound is read whole, whatever lies beside its lists.
        let tracks: Vec<Value> = (0..30)
            .map(|index| json!({"trackId": format!("t{index}"), "detail": {"n": [1, 2, 3]}}))
            .collect();
        let summary = summarize_tool_result(&json!({
            "result": {"a": tracks, "last": {"clipId": "c9"}, "status": "ok"},
        }));
        assert!(!summary.truncated);
        assert_eq!(summary.targets.tracks.len(), 8);
        assert_eq!(summary.targets.clips, vec!["c9"]);

        let summary = summarize_tool_result(&json!({
            "revision": 9,
            "status": "completed",
            "clipId": "clip-1",
            "frames": [{
                "path": "/project/.gauge/cache/derived/frame.png",
                "imageBase64": "should-not-be-retained",
            }],
        }));
        assert_eq!(summary.revision, Some(9));
        assert_eq!(summary.status.as_deref(), Some("completed"));
        assert_eq!(
            summary.artifact_paths,
            vec!["/project/.gauge/cache/derived/frame.png"]
        );
        assert!(!format!("{summary:?}").contains("should-not-be-retained"));

        let sensitive = ToolResultSummary::from_error("authorization: bearer secret");
        assert_eq!(
            sensitive.error.as_deref(),
            Some("sensitive tool error redacted")
        );
    }

    #[test]
    fn mid_turn_steer_skips_remaining_tools_preserves_matching_results_and_continues_after_end_turn(
    ) {
        type SteerQueue = Arc<Mutex<VecDeque<String>>>;

        struct ScriptedProvider {
            requests: Arc<Mutex<Vec<ProviderRequest>>>,
            steer_on_end_turn: Arc<Mutex<Option<SteerQueue>>>,
        }
        impl LlmProvider for ScriptedProvider {
            fn name(&self) -> ProviderName {
                ProviderName::Anthropic
            }
            fn default_model(&self) -> &'static str {
                "test"
            }
            fn stream(
                &self,
                request: &ProviderRequest,
            ) -> Result<Vec<ProviderChunk>, ProviderError> {
                let mut requests = self.requests.lock().unwrap();
                requests.push(request.clone());
                match requests.len() {
                    1 => Ok(vec![
                        ProviderChunk::ThinkingDelta {
                            text: "Plan first.".into(),
                        },
                        ProviderChunk::MessageEnd {
                            stop_reason: "tool_use".into(),
                            content: vec![
                                json!({"type":"tool_use","id":"t1","name":"first","input":{}}),
                                json!({"type":"tool_use","id":"t2","name":"second","input":{}}),
                            ],
                        },
                    ]),
                    2 => {
                        // Simulate a steer arriving during a non-tool-use reply.
                        if let Some(handle) = self.steer_on_end_turn.lock().unwrap().take() {
                            handle
                                .lock()
                                .unwrap()
                                .push_back("also brighten clip 2".into());
                        }
                        Ok(vec![ProviderChunk::MessageEnd {
                            stop_reason: "end_turn".into(),
                            content: vec![json!({"type":"text","text":"First steer handled."})],
                        }])
                    }
                    _ => Ok(vec![ProviderChunk::MessageEnd {
                        stop_reason: "end_turn".into(),
                        content: vec![json!({"type":"text","text":"All done."})],
                    }]),
                }
            }
        }

        let requests = Arc::new(Mutex::new(Vec::new()));
        let steer_slot = Arc::new(Mutex::new(None::<Arc<Mutex<VecDeque<String>>>>));
        let steer_for_tool = Arc::clone(&steer_slot);
        let steer_for_provider = Arc::new(Mutex::new(None::<Arc<Mutex<VecDeque<String>>>>));
        let mut tools = ToolMap::new();
        tools.insert(
            "first".into(),
            AgentTool::new("first", "runs first", json!({"type":"object"}), move |_| {
                steer_for_tool
                    .lock()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .lock()
                    .unwrap()
                    .push_back("keep the first 2 seconds".into());
                Ok(json!({"ok": true}))
            }),
        );
        tools.insert(
            "second".into(),
            AgentTool::new(
                "second",
                "must be skipped on steer",
                json!({"type":"object"}),
                |_| panic!("second tool should have been skipped after mid-turn steer"),
            ),
        );
        let mut session = AgentSession::from_provider(
            Box::new(ScriptedProvider {
                requests: Arc::clone(&requests),
                steer_on_end_turn: Arc::clone(&steer_for_provider),
            }),
            None,
            None,
            vec![],
            tools,
            6,
            OpenAiApiMode::Chat,
            None,
        );
        *steer_slot.lock().unwrap() = Some(session.steer_handle());
        *steer_for_provider.lock().unwrap() = Some(session.steer_handle());

        let mut events = Vec::new();
        let answer = session
            .run_with_events("trim intro", |event| events.push(event))
            .unwrap();
        assert_eq!(answer, "All done.");
        assert!(events
            .iter()
            .any(|e| matches!(e, AgentEvent::ThinkingDelta(t) if t == "Plan first.")));
        let steers: Vec<&str> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::Steered { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(steers, ["keep the first 2 seconds", "also brighten clip 2"]);

        // Invariant: every tool_use_id has a matching tool_result before the steer text block,
        // and user/assistant roles alternate cleanly.
        let reqs = requests.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        let tool_reply = &reqs[1].messages[2];
        assert_eq!(tool_reply["role"], "user");
        let blocks = tool_reply["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0]["tool_use_id"], "t1");
        assert_eq!(blocks[0]["is_error"], false);
        assert_eq!(blocks[1]["tool_use_id"], "t2");
        assert_eq!(blocks[1]["is_error"], false);
        assert_eq!(blocks[2]["type"], "text");
        assert_eq!(blocks[2]["text"], "keep the first 2 seconds");
        // Roles alternate strictly across all 3 requests.
        let roles: Vec<&str> = reqs[2]
            .messages
            .iter()
            .filter_map(|m| m["role"].as_str())
            .collect();
        assert_eq!(roles, ["user", "assistant", "user", "assistant", "user"]);
    }

    #[test]
    fn validated_base64_decoded_len_matches_standard_decoder() {
        use base64::Engine;
        let samples: &[&[u8]] = &[
            b"",
            b"a",
            b"ab",
            b"abc",
            b"abcd",
            b"\x00\xff\x7f\x80\x01\x02\x03\x04\x05",
        ];
        for bytes in samples {
            let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
            assert_eq!(validated_base64_decoded_len(&encoded), Some(bytes.len()));
        }
        for invalid in [
            "A",    // bad length
            "AB",   // missing padding
            "ABC",  // missing padding
            "AB==", // non-canonical trailing bits (0x01 != 0 in low 4 bits)
            "ABB=", // non-canonical trailing bits (0x01 != 0 in low 2 bits)
            "A=AA", // padding in middle
            "====", // all padding
            "AB$D", // invalid alphabet
            "AB-D", // URL-safe alphabet rejected by STANDARD
        ] {
            assert_eq!(
                validated_base64_decoded_len(invalid).is_some(),
                base64::engine::general_purpose::STANDARD
                    .decode(invalid)
                    .is_ok(),
                "mismatch on {invalid:?}"
            );
        }
    }

    #[test]
    fn take_inline_audio_extracts_blocks_and_normalize_strips_audio_bytes() {
        let mut payload = json!({
            "media": "m1",
            "audio": {
                "path": "/tmp/clip.wav",
                "from": "00:00:00:00",
                "to": "00:00:02:00",
                "mediaType": "audio/wav",
                "audioBase64": "UklGRg==",
            }
        });
        let clips = take_inline_audio(&mut payload, "audio");
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].media_type, "audio/wav");
        assert_eq!(clips[0].data, "UklGRg==");
        assert_eq!(clips[0].label, "audio 0: audio (00:00:00:00–00:00:02:00)");
        assert_eq!(payload["audio"]["audio"], 0);
        assert!(payload["audio"].get("audioBase64").is_none());

        // Text/vision built-in sessions strip audioBase64 while retaining path & metadata.
        let normalized = normalize_tool_result(json!({
            "sequence": "s1",
            "path": "/tmp/sound.wav",
            "from": "00:00:00:00",
            "to": "00:00:02:00",
            "mediaType": "audio/wav",
            "audioBase64": "UklGRg==",
        }))
        .expect("normalize");
        let text = normalized.as_str().expect("string tool result");
        assert!(!text.contains("UklGRg=="));
        assert!(text.contains("/tmp/sound.wav"));
        assert!(text.contains("\"audioIndex\":0"));
    }
}
