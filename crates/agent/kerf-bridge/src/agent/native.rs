//! Kerf's own agent loop on a model API: the provider, key and model it runs with, the
//! tools it has (Kerf's, the person's MCP servers' and `suggest`), and what it is told of
//! the editor.

use super::chosen_permissions;
use crate::event::{AgentUpdate, NextStep};
use crate::wake::Outbox;
use crate::{cloud_session, emit, media, secrets, AgentSettings, ChatProvider, Event, Shared};
use kerf_mcp::inbound;
use kerf_protocol::permissions::Mode;
use kerf_providers::config::{resolve_llm, LlmOverrides};
use kerf_providers::{
    Abort, AgentEvent, AgentSession, AgentSessionOptions, AgentTool, Backend, BackendError,
    Capabilities, ProviderName, ProviderRef, Steer,
};
use kerf_tools::KerfMcpRouter;
use serde_json::json;
use std::path::Path;
use std::sync::Arc;

pub(super) fn native_agent(
    shared: &Arc<Shared>,
    directory: &std::path::Path,
    binary: &std::path::Path,
    settings: &AgentSettings,
    tx: &Outbox,
) -> Result<Native, String> {
    // Kerf Cloud speaks the Anthropic Messages protocol with the account token.
    let cloud = if settings.cloud {
        let store = kerf_cloud::Store::default_path()
            .map(|path| cloud_session::load(&path, &secrets::SystemKeychain::new()))
            .unwrap_or_default();
        Some(kerf_cloud::model_credentials(&store).map_err(|error| error.to_string())?)
    } else {
        None
    };
    let hosted = cloud.is_some();
    let cfg = resolve_llm(&LlmOverrides {
        provider: if hosted {
            Some(ProviderName::Anthropic.name().to_owned())
        } else {
            settings
                .provider
                .and_then(ChatProvider::api)
                .map(|p| p.name().to_owned())
        },
        api_mode: settings.api_mode.map(|mode| mode.name().to_owned()),
        reasoning_effort: None,
        api_key: cloud
            .as_ref()
            .map(|(_, token)| token.clone())
            .or_else(|| settings.api_key.clone()),
        base_url: cloud
            .as_ref()
            .map(|(url, _)| url.clone())
            .or_else(|| settings.base_url.clone()),
        model: settings.model.clone(),
        read_user_config: false,
        explicit_key_defaults_to_openai: true,
    })?;
    let key_name = cfg.key_env();
    let api_key = cfg
        .api_key
        .ok_or_else(|| format!("Add an API key in Settings ▸ Chat or set {key_name}"))?;
    let provider = cfg.provider;
    let api_mode = cfg.api_mode;
    let reasoning_effort = cfg.reasoning_effort;
    let model = cfg.model;
    let base_url = cfg.base_url;
    // The editor's own lease covers it too, but an agent session holds
    // kerfd for as long as it lives wherever it runs.
    let router = KerfMcpRouter::new(directory, Some(binary))?.held();
    // Keep a local worker IPC endpoint open so sandboxed `python` tool runs reuse this process's
    // warm Phase 3 caches (`SharedFootage`, `CompiledWorldsheet`, `QcCache`, frame LRUs) across turns.
    let worker = match router.start_worker_server() {
        Ok(handle) => Some(handle),
        Err(error) => {
            log::warn!("native agent: worker IPC endpoint unavailable: {error}");
            None
        }
    };
    crate::tools::begin_on_drawers(&router, shared);
    // What it makes on its own, where its person lets it, shows as their own making does.
    router.watch_makings(media::agent_makings(shared.clone(), tx.clone()));
    let mut tools = router.agent_tools();
    inbound::add_agent_tools(&mut tools, directory, settings.mcp_enabled, |line| {
        // Connection errors may contain command arguments or server responses.
        // Never forward raw names, paths, or error details to chat activity.
        emit(
            tx,
            Event::Agent(AgentUpdate::Status {
                text: mcp_connection_status(&line).to_owned(),
            }),
        );
    })
    .map_err(|_| {
        "Could not load MCP configuration. Check ~/.kerf/mcp.json and project .kerf/mcp.json."
            .to_owned()
    })?;
    let next = tx.clone();
    tools.insert(
        "suggest".to_owned(),
        AgentTool::new(
            "suggest",
            SUGGEST_DOC,
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": ["steps"],
                "properties": {"steps": {
                    "type": "array", "minItems": 1, "maxItems": MAX_NEXT_STEPS,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["label", "request"],
                        "properties": {
                            "label": {"type": "string", "maxLength": 40, "description": "The button: a few words, such as \"Stronger glow\"."},
                            "request": {"type": "string", "description": "What the person asks by pressing it, in their words."}
                        }
                    }
                }}
            }),
            move |input| {
                let steps: Vec<NextStep> = input["steps"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|step| {
                        let label = step["label"].as_str()?.trim();
                        let request = step["request"].as_str()?.trim();
                        // A button is the person's words once pressed: none of an agent's
                        // may be the ones that start a script as them.
                        let runs = kerf_mcp::script::asked_by_person(request).is_some();
                        (!label.is_empty() && !request.is_empty() && !runs).then(|| NextStep {
                            label: label.chars().take(40).collect(),
                            request: request.to_owned(),
                        })
                    })
                    .take(MAX_NEXT_STEPS)
                    .collect();
                if steps.is_empty() {
                    return Err("give one to three steps, each with a label and a request".into());
                }
                let shown = steps.len();
                emit(&next, Event::AgentNext { steps });
                Ok(json!({"shown": shown}))
            },
        ),
    );
    // The web, as Claude Code and Codex have it in the chat.
    kerf_providers::web::add_web_tools(
        &mut tools,
        kerf_providers::web::WebOptions {
            provider,
            api_mode,
            api_key: Some(api_key.clone()),
            base_url: base_url.clone(),
            model: model.clone(),
            hosted,
        },
    );
    let session = AgentSession::new(AgentSessionOptions {
        provider,
        api_mode,
        reasoning_effort,
        api_key: Some(api_key),
        model,
        base_url,
        system_prompt: Some(format!(
            "{}\n\n{EDITOR_GUIDE}",
            router.agent_system_prompt()
        )),
        tools,
        context: Some(router.agent_context()),
        ..Default::default()
    });
    Ok(Native(Box::new(session), router, worker))
}

/// The most next steps the editor shows at once.
const MAX_NEXT_STEPS: usize = 3;

const SUGGEST_DOC: &str = "Offer the person one to three next steps as buttons in the editor. \
Pressing one sends its request to you as if they had typed it.";

/// What the built-in agent does in the editor beyond the shared guide.
const EDITOR_GUIDE: &str = "# In the editor\n\n\
The person works in Kerf's editor and answers with buttons more easily than \
by typing. End each turn by calling `suggest` with one to three next steps \
they are likely to want: a variation on what you just did (another effect or \
transition for that moment, stronger or subtler), the next part of the edit, \
or checking the result. Labels are a few words; requests are what the person \
would say. Do not repeat a step they just took.\n\n\
The timeline shows your proposal as it grows, so they watch you work. Build a \
longer edit in steps: stage the first part with `tx`, check it, then `extend` \
the proposal with the next part, rather than one large script at the end.\n\n\
Asked for a vertical or square cut, set the format first in the same proposal \
(`sequence set s1 size=1080x1920`) and frame footage of another shape to fill it; \
the picture takes the proposal's format as it grows.";

fn mcp_connection_status(line: &str) -> &'static str {
    if line.starts_with("mcp: connected ") {
        "MCP server connected"
    } else if line == inbound::TRACKED_PROJECT_CONFIG {
        "Skipped the project's .kerf/mcp.json: Git tracks it, so it came with the repository \
         rather than from you. Untrack it (git rm --cached .kerf/mcp.json) to use its servers."
    } else {
        "MCP server unavailable; skipped. Check its local command and configuration."
    }
}

/// Kerf's own loop on a model API, with the router its tools run on.
pub(super) struct Native(
    Box<AgentSession>,
    KerfMcpRouter,
    #[expect(
        dead_code,
        reason = "keeps local worker socket alive for this agent session"
    )]
    Option<kerf_tools::worker::WorkerServerHandle>,
);

impl Backend for Native {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            context_unit: "units",
        }
    }

    fn abort_handle(&self) -> Abort {
        Abort::Flag(self.0.abort_handle())
    }

    fn steer_handle(&self) -> Steer {
        Steer::BetweenSteps(self.0.steer_handle())
    }

    fn set_permissions(&mut self, mode: Option<Mode>) {
        self.1.set_permissions(mode.map(chosen_permissions));
    }

    fn run_with_events(
        &mut self,
        text: &str,
        emit: &mut dyn FnMut(AgentEvent),
    ) -> Result<(), BackendError> {
        self.0
            .run_with_events(text, emit)
            .map(|_| ())
            .map_err(|error| BackendError::TurnFailed(error.to_string()))
    }

    fn restore(&mut self, _kept: Option<&ProviderRef>, transcript: Option<&Path>) -> bool {
        transcript.is_some_and(|path| path.is_file() && self.0.restore(path).is_ok())
    }

    fn keep(&self, transcript: Option<&Path>) -> Result<Option<ProviderRef>, String> {
        if self.0.message_count() > 0
            && let Some(path) = transcript
        {
            self.0.keep(path).map_err(|error| error.to_string())?;
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn mcp_connection_activity_omits_untrusted_details() {
        assert_eq!(
            super::mcp_connection_status("mcp: connected secret (2 tools)"),
            "MCP server connected"
        );
        let status = super::mcp_connection_status(
            "warning: mcp server 'secret' unavailable (token=secret), skipping",
        );
        assert!(status.contains("unavailable"));
        assert!(!status.contains("secret"));
        let skipped = super::mcp_connection_status(kerf_mcp::inbound::TRACKED_PROJECT_CONFIG);
        assert!(
            skipped.contains(".kerf/mcp.json") && skipped.contains("Git tracks it"),
            "{skipped}"
        );
    }
}
