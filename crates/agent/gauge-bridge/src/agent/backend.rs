//! The one place a backend is chosen by name. What a backend is, and the agent CLIs that
//! are one, are `gauge-providers`'; Gauge's own loop is [`super::native`].

use super::native::{mcp_connection_status, native_agent};
use super::Agent;
use crate::event::AgentUpdate;
use crate::wake::Outbox;
use crate::{emit, AgentSettings, ChatProvider, Event, Shared};
use gauge_mcp::inbound;
use gauge_providers::server::ExternalMcpServer;
use gauge_providers::{claude_code, codex};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// Load user-configured external MCP servers when enabled for this session,
/// forwarding sanitized warnings (such as Git-tracked project configs) to chat activity.
fn external_mcp_servers(
    directory: &Path,
    settings: &AgentSettings,
    tx: &Outbox,
) -> Result<BTreeMap<String, ExternalMcpServer>, String> {
    if !inbound::enabled(settings.mcp_enabled) {
        return Ok(BTreeMap::new());
    }
    inbound::load_external_servers(directory, &mut |line| {
        emit(
            tx,
            Event::Agent(AgentUpdate::Status {
                text: mcp_connection_status(&line).to_owned(),
            }),
        );
    })
    .map_err(|_| {
        "Could not load MCP configuration. Check ~/.gauge/mcp.json and project .gauge/mcp.json."
            .to_owned()
    })
}

/// The agent `settings` asks for, opened on the project in `directory`: the one place a
/// backend is chosen by name. Gauge's own is the one for a provider that is no program of
/// the person's own.
pub(super) fn open(
    shared: &Arc<Shared>,
    directory: &Path,
    binary: &Path,
    settings: &AgentSettings,
    tx: &Outbox,
) -> Result<Agent, String> {
    let own = |provider| settings.provider == Some(provider);
    Ok(if own(ChatProvider::ClaudeCode) {
        let external = external_mcp_servers(directory, settings, tx)?;
        Box::new(
            claude_code::ClaudeCodeSession::new(directory, binary, settings.model.clone())?
                .with_external_mcp(external),
        )
    } else if own(ChatProvider::Codex) {
        let external = external_mcp_servers(directory, settings, tx)?;
        Box::new(
            codex::CodexSession::new(directory, binary, settings.model.clone())?
                .with_external_mcp(external),
        )
    } else {
        Box::new(native_agent(shared, directory, binary, settings, tx)?)
    })
}
