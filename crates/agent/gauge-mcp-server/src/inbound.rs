//! Optional inbound MCP clients (stdio and Streamable HTTP) used by Gauge chat.
//!
//! `gauge-mcp` is the project server that external clients connect to. This
//! registry is the inverse boundary: it discovers user-configured MCP
//! servers (both local stdio commands and remote HTTP endpoints), keeps their
//! tool catalog behind `mcp_search`, and routes `mcp_call` without exposing
//! every external schema to the model at once. The same loader also supplies
//! external MCP definitions to external CLI backends (Claude Code, Codex).

use gauge_providers::server::{
    valid_external_server_name, ExternalMcpServer, ExternalMcpTransport,
};
use gauge_providers::{AgentTool, ToolMap};
use gauge_sidecar::{Sidecar, GRACE};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

const MCP_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Video generation and rendering MCP tools routinely take minutes rather than seconds.
const MCP_CALL_TIMEOUT: Duration = Duration::from_secs(600);
const MCP_MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
const MCP_SEARCH_PAGE_SIZE: usize = 50;
/// How long what a stopped server last wrote to its stderr is waited for, once it has ended.
const LAST_WORDS: Duration = Duration::from_millis(500);

fn timeout_override() -> Option<Duration> {
    env::var("GAUGE_MCP_TIMEOUT_MS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_millis)
}

fn request_timeout() -> Duration {
    timeout_override().unwrap_or(MCP_REQUEST_TIMEOUT)
}

fn call_timeout() -> Duration {
    timeout_override().unwrap_or(MCP_CALL_TIMEOUT)
}

#[derive(Clone, Debug, Deserialize, Default)]
struct McpConfigFile {
    #[serde(rename = "mcpServers", default)]
    servers: BTreeMap<String, McpServerConfig>,
}

#[derive(Clone, Debug, Deserialize)]
struct McpServerConfig {
    #[serde(default)]
    command: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    tools: Option<Vec<String>>,
}

impl McpServerConfig {
    fn into_external(self) -> Result<ExternalMcpServer, String> {
        let command = self
            .command
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        let url = self
            .url
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        let transport = match (command, url) {
            (Some(command), None) => ExternalMcpTransport::Stdio {
                command,
                args: self.args,
                env: self.env,
            },
            (None, Some(url)) => {
                if !is_http_url(&url) {
                    return Err("MCP server url must start with http:// or https://".into());
                }
                ExternalMcpTransport::Http {
                    url,
                    headers: self.headers,
                }
            }
            (Some(_), Some(_)) => {
                return Err("MCP server cannot specify both command and url".into());
            }
            (None, None) => {
                return Err("MCP server must specify either command or url".into());
            }
        };
        Ok(ExternalMcpServer {
            transport,
            tools: self.tools,
        })
    }
}

fn is_http_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InboundMcpToolDescription {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_schema: Option<Value>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InboundMcpServerDescription {
    pub server: String,
    pub tools: Vec<InboundMcpToolDescription>,
}

enum McpTransport {
    Stdio(McpProcess),
    Http(HttpMcpClient),
}

#[derive(Clone)]
struct ConnectedServer {
    server: ExternalMcpServer,
    tools: Vec<InboundTool>,
    connect_timeout: Duration,
    call_timeout: Duration,
    transport: Arc<Mutex<McpTransport>>,
}

#[derive(Clone)]
struct InboundTool {
    name: String,
    description: Option<String>,
    input_schema: Option<Value>,
}

struct McpProcess {
    /// The server, run as Gauge's other sidecars are: with what a launcher
    /// (npx, uvx, docker) started, in a process group (Unix) or a job
    /// (Windows) of its own, which the signals that end this process are
    /// passed on to.
    server: Sidecar,
    /// Closed as the server is stopped.
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    /// What passes the server's stderr on ([`pass_on_stderr`]).
    stderr: Option<std::thread::JoinHandle<()>>,
    next_id: u64,
    /// Stopped after a call timed out, was cancelled, or broke the transport;
    /// the next call starts the server again.
    stopped: bool,
}

impl Drop for McpProcess {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Client for a remote MCP server speaking Streamable HTTP (JSON or SSE responses).
struct HttpMcpClient {
    url: String,
    headers: BTreeMap<String, String>,
    session_id: Option<String>,
    next_id: u64,
}

/// Discovered user-configured MCP servers and their synchronized transports.
#[derive(Clone)]
pub struct InboundMcpRegistry {
    servers: Arc<BTreeMap<String, ConnectedServer>>,
}

/// Whether optional inbound MCPs are enabled for an agent session. Both UI
/// and CLI use this helper so the environment opt-in has one contract.
pub fn enabled(explicit: bool) -> bool {
    explicit || env::var("GAUGE_ENABLE_MCP").ok().as_deref() == Some("1")
}

/// Load `~/.gauge/mcp.json` and `<project>/.gauge/mcp.json` (skipping a project
/// file tracked by Git) into validated external MCP server definitions.
/// Entries with invalid names (including reserved `"gauge"`) or malformed
/// transport fields are skipped with a warning via `log`.
pub fn load_external_servers(
    directory: &Path,
    log: &mut impl FnMut(String),
) -> Result<BTreeMap<String, ExternalMcpServer>, String> {
    let configs = load_configs(directory, log)?;
    let mut servers = BTreeMap::new();
    for (name, config) in configs {
        if !valid_external_server_name(&name) {
            log(format!(
                "warning: mcp server '{name}' unavailable (invalid or reserved name), skipping"
            ));
            continue;
        }
        match config.into_external() {
            Ok(server) => {
                servers.insert(name, server);
            }
            Err(error) => {
                log(format!(
                    "warning: mcp server '{name}' unavailable ({error}), skipping"
                ));
            }
        }
    }
    Ok(servers)
}

/// Extend an agent's native tool map with the configured inbound MCP tools.
/// The editor calls this from gauge-bridge, as the CLI does from its own agent loop.
pub fn add_agent_tools(
    tools: &mut ToolMap,
    directory: &Path,
    explicit: bool,
    log: impl FnMut(String),
) -> Result<(), String> {
    if !enabled(explicit) {
        return Ok(());
    }
    let registry = InboundMcpRegistry::connect(directory, log)?;
    tools.extend(registry.meta_tools());
    Ok(())
}

impl InboundMcpRegistry {
    /// Load `~/.gauge/mcp.json` and `<project>/.gauge/mcp.json`, then connect to
    /// every valid server. Missing or unavailable servers are skipped with a
    /// warning so the local Gauge workflow remains usable without optional MCPs.
    /// A project file that Git tracks is skipped too ([`TRACKED_PROJECT_CONFIG`]).
    pub fn connect(directory: &Path, mut log: impl FnMut(String)) -> Result<Self, String> {
        let configs = load_external_servers(directory, &mut log)?;
        let mut servers = BTreeMap::new();
        for (name, config) in configs {
            match ConnectedServer::connect(config) {
                Ok((server, tool_count)) => {
                    log(format!("mcp: connected {name} ({tool_count} tools)"));
                    servers.insert(name, server);
                }
                Err(error) => {
                    log(format!(
                        "warning: mcp server '{name}' unavailable ({error}), skipping"
                    ));
                }
            }
        }
        Ok(Self {
            servers: Arc::new(servers),
        })
    }

    /// Return the discovered catalog for `gauge --mcp`.
    pub fn describe(&self) -> Vec<InboundMcpServerDescription> {
        self.servers
            .iter()
            .map(|(server, connected)| InboundMcpServerDescription {
                server: server.clone(),
                tools: connected
                    .tools
                    .iter()
                    .map(|tool| InboundMcpToolDescription {
                        name: tool.name.clone(),
                        description: tool.description.clone(),
                        input_schema: tool.input_schema.clone(),
                    })
                    .collect(),
            })
            .collect()
    }

    /// Build the two meta-tools used by the terminal agent.
    pub fn meta_tools(&self) -> ToolMap {
        let search_registry = self.clone();
        let call_registry = self.clone();
        let mut tools = ToolMap::new();
        tools.insert(
            "mcp_search".into(),
            AgentTool::new(
                "mcp_search",
                "Search discovered inbound MCP tools by server, tool name, or description. An empty query lists all allowed tools.",
                    json!({
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "offset": {"type":"integer", "minimum":0}, "limit": {"type":"integer", "minimum":1, "maximum": MCP_SEARCH_PAGE_SIZE}},
                    "additionalProperties": false
                }),
                move |input| search_registry.search(input),
            ),
        );
        tools.insert(
            "mcp_call".into(),
            AgentTool::cancellable(
                "mcp_call",
                "Call a discovered inbound MCP tool by mcp_<server>_<tool> or server/tool.",
                json!({
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "minLength": 1},
                        "arguments": {"type": "object"}
                    },
                    "required": ["name"],
                    "additionalProperties": false
                }),
                move |input, cancelled| call_registry.call_from_input(input, cancelled),
            ),
        );
        let describe_registry = self.clone();
        tools.insert(
            "mcp_describe".into(),
            AgentTool::new(
                "mcp_describe",
                "Get the exact input schema for one discovered inbound MCP tool. Use mcp_search first.",
                json!({"type":"object","properties":{"name":{"type":"string","minLength":1}},"required":["name"],"additionalProperties":false}),
                move |input| describe_registry.describe_tool(input),
            ),
        );
        tools
    }

    fn search(&self, input: Value) -> Result<Value, String> {
        let query = input
            .get("query")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        let offset = input.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;
        let limit = input
            .get("limit")
            .and_then(Value::as_u64)
            .unwrap_or(MCP_SEARCH_PAGE_SIZE as u64)
            .clamp(1, MCP_SEARCH_PAGE_SIZE as u64) as usize;
        let mut matches = Vec::new();
        for (server_name, server) in self.servers.iter() {
            for tool in &server.tools {
                if !server.allows(&tool.name) {
                    continue;
                }
                let qualified = format!("mcp_{server_name}_{}", tool.name);
                let haystack = format!(
                    "{server_name} {} {qualified} {}",
                    tool.name,
                    tool.description.as_deref().unwrap_or_default()
                )
                .to_lowercase();
                if !query.is_empty() && !haystack.contains(&query) {
                    continue;
                }
                matches.push(json!({
                    "name": qualified,
                    "server": server_name,
                    "tool": tool.name,
                    "description": tool
                        .description
                        .as_ref()
                        .map(|value| bounded_description(value)),
                }));
            }
        }
        let total = matches.len();
        let next_offset = offset.saturating_add(limit);
        Ok(
            json!({"items": matches.into_iter().skip(offset).take(limit).collect::<Vec<_>>(), "offset": offset, "limit": limit, "total": total, "nextOffset": (next_offset < total).then_some(next_offset)}),
        )
    }

    fn describe_tool(&self, input: Value) -> Result<Value, String> {
        let name = input
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "mcp_describe requires a non-empty name".to_owned())?;
        let (server_name, tool_name) = parse_tool_name(name, self.servers.keys())
            .ok_or_else(|| format!("unknown MCP tool: {name}"))?;
        let server = self
            .servers
            .get(&server_name)
            .ok_or_else(|| format!("MCP server not connected: {server_name}"))?;
        if !server.allows(&tool_name) {
            return Err(format!("MCP tool not allowed: {name}"));
        }
        let tool = server
            .tools
            .iter()
            .find(|t| t.name == tool_name)
            .ok_or_else(|| format!("unknown MCP tool: {name}"))?;
        Ok(
            json!({"name": format!("mcp_{server_name}_{}", tool.name), "server": server_name, "tool": tool.name, "description": tool.description, "inputSchema": tool.input_schema.clone().unwrap_or_else(|| json!({"type":"object"}))}),
        )
    }

    fn call_from_input(&self, input: Value, cancelled: &AtomicBool) -> Result<Value, String> {
        let object = input
            .as_object()
            .ok_or_else(|| "mcp_call requires an object input".to_owned())?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| "mcp_call requires a non-empty name".to_owned())?;
        let arguments = object
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));
        self.call(name, arguments, cancelled)
    }

    fn call(
        &self,
        presented_name: &str,
        arguments: Value,
        cancelled: &AtomicBool,
    ) -> Result<Value, String> {
        let (server_name, tool_name) = parse_tool_name(presented_name, self.servers.keys())
            .ok_or_else(|| format!("unknown MCP tool: {presented_name}"))?;
        let server = self
            .servers
            .get(&server_name)
            .ok_or_else(|| format!("MCP server not connected: {server_name}"))?;
        if !server.allows(&tool_name) {
            return Err(format!("MCP tool not allowed: {presented_name}"));
        }
        let tool = server
            .tools
            .iter()
            .find(|tool| tool.name == tool_name)
            .ok_or_else(|| format!("unknown MCP tool: {presented_name}"))?;
        let mut transport = server
            .transport
            .lock()
            .map_err(|_| "MCP transport lock poisoned".to_owned())?;
        let params = json!({"name": tool.name, "arguments": arguments});
        let response = match &mut *transport {
            McpTransport::Stdio(process) => {
                if process.stopped {
                    // The tools stay as first discovered.
                    let ExternalMcpTransport::Stdio { command, args, env } =
                        &server.server.transport
                    else {
                        return Err("MCP transport mismatch".to_owned());
                    };
                    *process = McpProcess::start(command, args, env, server.connect_timeout)?.0;
                }
                process.request_with_cancel(
                    "tools/call",
                    params,
                    server.call_timeout,
                    Some(cancelled),
                )?
            }
            McpTransport::Http(client) => client.request_with_cancel(
                "tools/call",
                params,
                server.call_timeout,
                Some(cancelled),
            )?,
        };
        parse_tool_response(response)
    }
}

impl ConnectedServer {
    fn connect(server: ExternalMcpServer) -> Result<(Self, usize), String> {
        Self::connect_with_timeouts(server, request_timeout(), call_timeout())
    }

    #[cfg(test)]
    fn connect_with_timeout(
        server: ExternalMcpServer,
        timeout: Duration,
    ) -> Result<(Self, usize), String> {
        Self::connect_with_timeouts(server, timeout, timeout)
    }

    fn connect_with_timeouts(
        server: ExternalMcpServer,
        connect_timeout: Duration,
        call_timeout: Duration,
    ) -> Result<(Self, usize), String> {
        let (transport, raw_tools) = match &server.transport {
            ExternalMcpTransport::Stdio { command, args, env } => {
                let (process, raw_tools) = McpProcess::start(command, args, env, connect_timeout)?;
                (McpTransport::Stdio(process), raw_tools)
            }
            ExternalMcpTransport::Http { url, headers } => {
                let (client, raw_tools) = HttpMcpClient::connect(url, headers, connect_timeout)?;
                (McpTransport::Http(client), raw_tools)
            }
        };
        let tools = raw_tools
            .into_iter()
            .filter_map(|tool| {
                let name = tool.get("name")?.as_str()?.to_owned();
                Some(InboundTool {
                    name,
                    description: tool
                        .get("description")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    input_schema: tool.get("inputSchema").cloned(),
                })
            })
            .collect::<Vec<_>>();
        let count = tools.len();
        Ok((
            Self {
                server,
                tools,
                connect_timeout,
                call_timeout,
                transport: Arc::new(Mutex::new(transport)),
            },
            count,
        ))
    }

    fn allows(&self, tool: &str) -> bool {
        self.server
            .tools
            .as_ref()
            .is_none_or(|allowlist| allowlist.iter().any(|allowed| allowed == tool))
    }
}

trait RpcTransport {
    fn rpc_request(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String>;
    fn rpc_notify(&mut self, method: &str, params: Value, timeout: Duration) -> Result<(), String>;
}

/// Complete the standard MCP `initialize` -> `notifications/initialized` -> paginated
/// `tools/list` discovery handshake over any JSON-RPC transport.
fn discover_tools(
    transport: &mut impl RpcTransport,
    timeout: Duration,
) -> Result<Vec<Value>, String> {
    let started = Instant::now();
    let initialized = transport.rpc_request(
        "initialize",
        json!({
            "protocolVersion": gauge_tools::docs::MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "gauge", "version": env!("CARGO_PKG_VERSION")}
        }),
        timeout,
    )?;
    if initialized.get("error").is_some() {
        return Err(format!("initialize failed: {initialized}"));
    }
    transport.rpc_notify("notifications/initialized", json!({}), timeout)?;
    let mut cursor = None;
    let mut all_tools = Vec::new();
    let mut seen_cursors = std::collections::BTreeSet::new();
    let mut catalog_bytes = 0usize;
    loop {
        if started.elapsed() >= timeout {
            return Err("MCP catalog discovery timed out".into());
        }
        let params = cursor
            .as_ref()
            .map_or_else(|| json!({}), |value| json!({"cursor": value}));
        let listing = transport.rpc_request("tools/list", params, timeout)?;
        catalog_bytes = catalog_bytes.saturating_add(listing.to_string().len());
        if catalog_bytes > 16 * 1024 * 1024 {
            return Err("MCP catalog exceeds the discovery size limit".into());
        }
        if listing.get("error").is_some() {
            return Err(format!("tools/list failed: {listing}"));
        }
        if let Some(tools) = listing
            .get("result")
            .and_then(|result| result.get("tools"))
            .and_then(Value::as_array)
        {
            all_tools.extend(tools.iter().cloned());
        }
        cursor = listing
            .get("result")
            .and_then(|result| result.get("nextCursor"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        if cursor.is_none() {
            break;
        }
        if !seen_cursors.insert(cursor.clone()) || seen_cursors.len() > 128 {
            return Err("MCP catalog returned a repeated cursor or too many pages".into());
        }
    }
    Ok(all_tools)
}

impl RpcTransport for McpProcess {
    fn rpc_request(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        self.request(method, params, timeout)
    }

    fn rpc_notify(&mut self, method: &str, params: Value, timeout: Duration) -> Result<(), String> {
        self.notify(method, params, timeout)
    }
}

impl McpProcess {
    /// Start `command` and complete the MCP handshake; with the tools it lists.
    fn start(
        command: &str,
        args: &[String],
        env: &BTreeMap<String, String>,
        timeout: Duration,
    ) -> Result<(Self, Vec<Value>), String> {
        // Until it is in `process`, an error drops it, which kills it.
        let mut server = Sidecar::start(
            Command::new(command)
                .args(args)
                .envs(env)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped()),
        )
        .map_err(|error| format!("failed to spawn {command}: {error}"))?;
        let stderr = server
            .stderr
            .take()
            .ok_or_else(|| "MCP child stderr was not piped".to_owned())?;
        let stderr = pass_on_stderr(stderr)?;
        let stdin = server
            .stdin
            .take()
            .ok_or_else(|| "MCP child stdin was not piped".to_owned())?;
        set_nonblocking_stdin(&stdin)?;
        let stdout = server
            .stdout
            .take()
            .ok_or_else(|| "MCP child stdout was not piped".to_owned())?;
        set_nonblocking(&stdout)?;
        let mut process = McpProcess {
            server,
            stdin: Some(stdin),
            stdout: BufReader::new(stdout),
            stderr: Some(stderr),
            next_id: 1,
            stopped: false,
        };
        match discover_tools(&mut process, timeout) {
            Ok(tools) => Ok((process, tools)),
            Err(error) => {
                process.stop();
                Err(error)
            }
        }
    }

    /// Stop the server and what it started, and reap it. Its stdin closes
    /// first, as MCP's stdio transport has a client end a server: one that
    /// ignores SIGTERM, as a container's first process may, can still end on
    /// that. Then, as a cancelled sidecar is stopped, its process group is asked to end
    /// (SIGTERM), so that a launcher such as `docker run` can end what it
    /// started, and what is left is killed once the server has ended or
    /// [`GRACE`] is over. On Windows its job is ended at once. What it last
    /// wrote to its stderr is passed on before this returns.
    fn stop(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        self.stdin = None;
        self.server.stopper().stop(GRACE);
        // It has ended, or been killed; a server that cannot be reaped even so is past stopping.
        let _ = self.server.wait();
        // Its stderr closes once nothing of its group is left: a moment, in case something it
        // started outside its group holds it open. The reader then reads on by itself.
        if let Some(reader) = self.stderr.take() {
            let since = Instant::now();
            while !reader.is_finished() && since.elapsed() < LAST_WORDS {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    fn request(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value, String> {
        self.request_with_cancel(method, params, timeout, None)
    }

    fn request_with_cancel(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Value, String> {
        let started = Instant::now();
        let id = self.next_id;
        self.next_id += 1;
        self.write_message_with_cancel(
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            }),
            timeout,
            cancelled,
        )?;
        let mut line = Vec::new();
        loop {
            self.check_cancelled(cancelled)?;
            if started.elapsed() >= timeout {
                // A timed out child may still be computing and holding resources.
                // Terminate it so the next call cannot inherit a stuck transport.
                self.stop();
                return Err("MCP request timed out".to_owned());
            }
            match self.stdout.fill_buf() {
                Ok([]) => {
                    self.stop();
                    return Err("MCP server closed stdout".to_owned());
                }
                Ok(buffer) => {
                    let newline = buffer.iter().position(|byte| *byte == b'\n');
                    let count = newline.map_or(buffer.len(), |index| index + 1);
                    if line.len().saturating_add(count) > MCP_MAX_MESSAGE_BYTES {
                        self.stop();
                        return Err("MCP response exceeds size limit".into());
                    }
                    line.extend_from_slice(&buffer[..count]);
                    self.stdout.consume(count);
                    if newline.is_some() {
                        let response: Value = match serde_json::from_slice(&line) {
                            Ok(response) => response,
                            Err(error) => {
                                self.stop();
                                return Err(format!("invalid MCP JSON response: {error}"));
                            }
                        };
                        if response.get("id") == Some(&json!(id)) {
                            return Ok(response);
                        }
                        line.clear();
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5))
                }
                Err(error) => {
                    self.stop();
                    return Err(format!("MCP read failed: {error}"));
                }
            }
        }
    }

    fn notify(&mut self, method: &str, params: Value, timeout: Duration) -> Result<(), String> {
        self.write_message_with_cancel(
            json!({
                "jsonrpc": "2.0",
                "method": method,
                "params": params,
            }),
            timeout,
            None,
        )
    }

    fn check_cancelled(&mut self, cancelled: Option<&AtomicBool>) -> Result<(), String> {
        if cancelled.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
            self.stop();
            return Err("MCP call cancelled. Its completion may be unknown; verify external state before retrying a mutation.".into());
        }
        Ok(())
    }

    fn write_message_with_cancel(
        &mut self,
        message: Value,
        timeout: Duration,
        cancelled: Option<&AtomicBool>,
    ) -> Result<(), String> {
        let encoded = serde_json::to_vec(&message).map_err(|error| error.to_string())?;
        if encoded.len() > MCP_MAX_MESSAGE_BYTES {
            return Err("MCP request exceeds size limit".to_owned());
        }
        let mut bytes = encoded;
        bytes.push(b'\n');
        let mut remaining = bytes.as_slice();
        let started = Instant::now();
        while !remaining.is_empty() {
            self.check_cancelled(cancelled)?;
            if started.elapsed() >= timeout {
                self.stop();
                return Err("MCP request timed out while writing".to_owned());
            }
            let Some(stdin) = self.stdin.as_mut() else {
                return Err("MCP stdin closed".to_owned());
            };
            match stdin.write(remaining) {
                Ok(0) => {
                    self.stop();
                    return Err("MCP stdin closed".to_owned());
                }
                Ok(written) => {
                    remaining = &remaining[written..];
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) => {
                    self.stop();
                    return Err(format!("MCP write failed: {error}"));
                }
            }
        }
        self.stdin
            .as_mut()
            .map_or(Ok(()), Write::flush)
            .map_err(|error| format!("MCP write failed: {error}"))
    }
}

impl RpcTransport for HttpMcpClient {
    fn rpc_request(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        self.request_with_cancel(method, params, timeout, None)
    }

    fn rpc_notify(&mut self, method: &str, params: Value, timeout: Duration) -> Result<(), String> {
        self.notify(method, params, timeout)
    }
}

impl HttpMcpClient {
    fn connect(
        url: &str,
        headers: &BTreeMap<String, String>,
        timeout: Duration,
    ) -> Result<(Self, Vec<Value>), String> {
        let mut client = Self {
            url: url.to_owned(),
            headers: headers.clone(),
            session_id: None,
            next_id: 1,
        };
        let all_tools = discover_tools(&mut client, timeout)?;
        Ok((client, all_tools))
    }

    fn request_with_cancel(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Value, String> {
        if cancelled.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
            return Err("MCP call cancelled. Its completion may be unknown; verify external state before retrying a mutation.".into());
        }
        let id = self.next_id;
        self.next_id += 1;
        let payload = serde_json::to_vec(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))
        .map_err(|error| error.to_string())?;
        if payload.len() > MCP_MAX_MESSAGE_BYTES {
            return Err("MCP request exceeds size limit".to_owned());
        }
        let (session_id, response) = if let Some(flag) = cancelled {
            let url = self.url.clone();
            let headers = self.headers.clone();
            let current_session = self.session_id.clone();
            let (tx, rx) = mpsc::channel();
            std::thread::Builder::new()
                .name("gauge-mcp-http".into())
                .spawn(move || {
                    let outcome = http_post_jsonrpc(
                        &url,
                        &headers,
                        current_session.as_deref(),
                        payload,
                        Some(id),
                        timeout,
                    );
                    let _ = tx.send(outcome);
                })
                .map_err(|error| format!("MCP HTTP thread failed: {error}"))?;
            let started = Instant::now();
            loop {
                if flag.load(Ordering::SeqCst) {
                    return Err("MCP call cancelled. Its completion may be unknown; verify external state before retrying a mutation.".into());
                }
                if started.elapsed() >= timeout {
                    return Err("MCP request timed out".to_owned());
                }
                match rx.recv_timeout(Duration::from_millis(25)) {
                    Ok(outcome) => break outcome?,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        return Err("MCP HTTP worker ended unexpectedly".to_owned());
                    }
                }
            }
        } else {
            http_post_jsonrpc(
                &self.url,
                &self.headers,
                self.session_id.as_deref(),
                payload,
                Some(id),
                timeout,
            )?
        };
        if let Some(session_id) = session_id {
            self.session_id = Some(session_id);
        }
        response.ok_or_else(|| "MCP HTTP server returned an empty response".to_owned())
    }

    fn notify(&mut self, method: &str, params: Value, timeout: Duration) -> Result<(), String> {
        let payload = serde_json::to_vec(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }))
        .map_err(|error| error.to_string())?;
        let (session_id, _) = http_post_jsonrpc(
            &self.url,
            &self.headers,
            self.session_id.as_deref(),
            payload,
            None,
            timeout,
        )?;
        if let Some(session_id) = session_id {
            self.session_id = Some(session_id);
        }
        Ok(())
    }
}

fn http_post_jsonrpc(
    url: &str,
    headers: &BTreeMap<String, String>,
    session_id: Option<&str>,
    payload: Vec<u8>,
    expected_id: Option<u64>,
    timeout: Duration,
) -> Result<(Option<String>, Option<Value>), String> {
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .tls_config(tls)
        .build()
        .new_agent();
    let mut request = agent
        .post(url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream");
    if let Some(session_id) = session_id {
        request = request.header("Mcp-Session-Id", session_id);
    }
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("content-type") {
            continue;
        }
        request = request.header(name.as_str(), value.as_str());
    }
    let response = request.send(payload).map_err(|error| match error {
        ureq::Error::Timeout(_) => "MCP request timed out".to_owned(),
        other => format!("MCP HTTP request failed: {other}"),
    })?;
    let status = response.status().as_u16();
    let new_session_id = response
        .headers()
        .get("mcp-session-id")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut body = Vec::new();
    response
        .into_body()
        .into_reader()
        .take((MCP_MAX_MESSAGE_BYTES + 1) as u64)
        .read_to_end(&mut body)
        .map_err(|error| format!("MCP HTTP read failed: {error}"))?;
    if body.len() > MCP_MAX_MESSAGE_BYTES {
        return Err("MCP response exceeds size limit".into());
    }
    if !(200..300).contains(&status) {
        let preview = String::from_utf8_lossy(&body);
        let preview = preview.trim().chars().take(200).collect::<String>();
        return Err(if preview.is_empty() {
            format!("MCP HTTP {status}")
        } else {
            format!("MCP HTTP {status}: {preview}")
        });
    }
    let Some(id) = expected_id else {
        return Ok((new_session_id, None));
    };
    if body.is_empty() {
        return Ok((new_session_id, None));
    }
    let value = if content_type.contains("text/event-stream") {
        parse_sse_jsonrpc(&body, id)?
    } else {
        parse_json_jsonrpc(&body, id)?
    };
    Ok((new_session_id, Some(value)))
}

fn parse_json_jsonrpc(body: &[u8], expected_id: u64) -> Result<Value, String> {
    let parsed: Value = serde_json::from_slice(body)
        .map_err(|error| format!("invalid MCP JSON response: {error}"))?;
    if let Value::Array(items) = parsed {
        return items
            .into_iter()
            .find(|item| item.get("id") == Some(&json!(expected_id)))
            .ok_or_else(|| "MCP batch response missing matching id".to_owned());
    }
    Ok(parsed)
}

fn parse_sse_jsonrpc(body: &[u8], expected_id: u64) -> Result<Value, String> {
    let text =
        std::str::from_utf8(body).map_err(|error| format!("invalid MCP SSE UTF-8: {error}"))?;
    let mut data_lines: Vec<&str> = Vec::new();
    let mut last_message: Option<Value> = None;
    let flush =
        |lines: &mut Vec<&str>, last: &mut Option<Value>| -> Result<Option<Value>, String> {
            if lines.is_empty() {
                return Ok(None);
            }
            let joined = lines.join("\n");
            lines.clear();
            let trimmed = joined.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            let parsed: Value = serde_json::from_str(trimmed)
                .map_err(|error| format!("invalid MCP SSE JSON response: {error}"))?;
            if parsed.get("id") == Some(&json!(expected_id)) {
                return Ok(Some(parsed));
            }
            *last = Some(parsed);
            Ok(None)
        };
    for raw_line in text.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if line.is_empty() {
            if let Some(matched) = flush(&mut data_lines, &mut last_message)? {
                return Ok(matched);
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        }
    }
    if let Some(matched) = flush(&mut data_lines, &mut last_message)? {
        return Ok(matched);
    }
    last_message.ok_or_else(|| "MCP SSE stream contained no JSON-RPC response".to_owned())
}

fn parse_tool_response(response: Value) -> Result<Value, String> {
    if let Some(error) = response.get("error") {
        return Err(format!("MCP call failed: {error}"));
    }
    let result = response.get("result").cloned().unwrap_or(Value::Null);
    let is_error = result
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let text = result
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>();
    let images = result
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("image"))
        .filter_map(|block| {
            Some(json!({"data": block.get("data")?.clone(), "mediaType": block.get("mimeType").or_else(|| block.get("mediaType"))?.clone()}))
        })
        .collect::<Vec<_>>();
    if !images.is_empty() && !is_error {
        let mut envelope =
            json!({"type":"multimodal_tool_result", "text": text.join("\n"), "images": images});
        if let Some(metadata) = result.get("structuredContent") {
            envelope["metadata"] = metadata.clone();
        }
        return Ok(envelope);
    }
    if !text.is_empty() && !is_error && result.get("structuredContent").is_none() {
        Ok(Value::String(text.join("\n")))
    } else {
        Ok(result)
    }
}

/// Pass what a server writes to its stderr on to this process's stderr,
/// where an inherited stderr would have put it, until nothing holds the
/// server's end open.
///
/// Piped rather than inherited, so that nothing of the server can hold this
/// process's stderr open after it has ended: whatever runs Gauge may read
/// that stderr to its end, as Gauge's bridge reads Claude Code's and a shell
/// reads a command substitution's. A server's process group is ended with
/// it, but something it started in a session of its own is not in that
/// group, and would otherwise keep the stderr it inherited.
fn pass_on_stderr(mut stderr: ChildStderr) -> Result<std::thread::JoinHandle<()>, String> {
    std::thread::Builder::new()
        .name("gauge-mcp-server-stderr".into())
        .spawn(move || {
            let mut buffer = [0; 8 * 1024];
            loop {
                match stderr.read(&mut buffer) {
                    Ok(0) => break,
                    // Read on where this process's stderr fails: a server must never wait on a
                    // full pipe.
                    Ok(read) => {
                        let _ = std::io::stderr().write_all(&buffer[..read]);
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
        })
        .map_err(|error| format!("MCP stderr could not be read: {error}"))
}

fn bounded_description(value: &str) -> String {
    value.chars().take(500).collect()
}

#[cfg(unix)]
#[expect(
    unsafe_code,
    reason = "fcntl, which std does not wrap, makes the pipe nonblocking"
)]
fn set_nonblocking(stdout: &ChildStdout) -> Result<(), String> {
    use std::os::unix::io::AsRawFd;
    let fd = stdout.as_raw_fd();
    // SAFETY: fcntl only changes flags on this owned pipe descriptor.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 {
        return Err("MCP stdout flags unavailable".to_owned());
    }
    // SAFETY: as above; F_SETFL takes an int and touches no memory.
    if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err("MCP stdout could not be made nonblocking".to_owned());
    }
    Ok(())
}

#[cfg(unix)]
#[expect(
    unsafe_code,
    reason = "fcntl, which std does not wrap, makes the pipe nonblocking"
)]
fn set_nonblocking_stdin(stdin: &ChildStdin) -> Result<(), String> {
    use std::os::unix::io::AsRawFd;
    let fd = stdin.as_raw_fd();
    // SAFETY: fcntl only reads the flags of this owned pipe descriptor.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    // SAFETY: F_SETFL only changes flags on the same descriptor and touches no memory.
    if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err("MCP stdin could not be made nonblocking".to_owned());
    }
    Ok(())
}

#[cfg(not(unix))]
fn set_nonblocking(_stdout: &ChildStdout) -> Result<(), String> {
    Ok(())
}

#[cfg(not(unix))]
fn set_nonblocking_stdin(_stdin: &ChildStdin) -> Result<(), String> {
    Ok(())
}

fn parse_tool_name<'a, I>(name: &str, servers: I) -> Option<(String, String)>
where
    I: IntoIterator<Item = &'a String>,
{
    if let Some(rest) = name.strip_prefix("mcp_") {
        return servers
            .into_iter()
            .filter_map(|server| {
                let prefix = format!("{server}_");
                rest.strip_prefix(&prefix)
                    .and_then(|tool| (!tool.is_empty()).then(|| (server.clone(), tool.to_owned())))
            })
            .max_by_key(|(server, _)| server.len());
    }
    let (server, tool) = name.split_once('/')?;
    (!server.is_empty() && !tool.is_empty()).then(|| (server.to_owned(), tool.to_owned()))
}

/// Where MCP servers are configured, in the home folder and in a project.
const CONFIG_FILE: &str = ".gauge/mcp.json";

/// What the log says when a project's `.gauge/mcp.json` is skipped because
/// Git tracks it.
pub const TRACKED_PROJECT_CONFIG: &str = "warning: mcp: skipped the project's .gauge/mcp.json \
because Git tracks it, so it came with the repository rather than from you; untrack it \
(git rm --cached .gauge/mcp.json) to use its servers";

fn load_configs(
    directory: &Path,
    log: &mut impl FnMut(String),
) -> Result<BTreeMap<String, McpServerConfig>, String> {
    let mut merged = BTreeMap::new();
    let mut paths = Vec::new();
    if let Some(home) = gauge_paths::home() {
        paths.push(home.join(CONFIG_FILE));
    }
    paths.extend(project_config(directory, log));
    for path in paths {
        let raw = match fs::read(&path) {
            Ok(raw) => raw,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(format!("read {}: {error}", path.display())),
        };
        let config: McpConfigFile = serde_json::from_slice(&raw)
            .map_err(|error| format!("parse {}: {error}", path.display()))?;
        merged.extend(config.servers);
    }
    Ok(merged)
}

/// The project's `.gauge/mcp.json`, unless Git tracks it. The file is meant
/// to stay on one machine; a tracked one is whatever a collaborator
/// committed, which a pull or sync writes over one's own, so its commands
/// are never run.
fn project_config(directory: &Path, log: &mut impl FnMut(String)) -> Option<PathBuf> {
    let path = directory.join(CONFIG_FILE);
    if path.exists() && tracked(directory, CONFIG_FILE) {
        log(TRACKED_PROJECT_CONFIG.to_owned());
        return None;
    }
    Some(path)
}

/// Whether Git tracks `path`, relative to `directory`.
#[expect(
    clippy::disallowed_methods,
    reason = "short-lived and waited on: git ls-files"
)]
fn tracked(directory: &Path, path: &str) -> bool {
    Command::new("git")
        .arg("-C")
        .arg(directory)
        .args(["ls-files", "--error-unmatch", "--", path])
        .env("GIT_OPTIONAL_LOCKS", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

#[cfg(test)]
mod tests {
    use super::{
        load_external_servers, project_config, ConnectedServer, ExternalMcpServer,
        ExternalMcpTransport, InboundMcpRegistry, TRACKED_PROJECT_CONFIG,
    };
    use super::{AtomicBool, Duration, Instant, Ordering, MCP_MAX_MESSAGE_BYTES};
    use serde_json::{json, Value};
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::Path;
    use std::process::Command;
    use std::sync::Arc;

    fn stdio_server(
        command: &str,
        args: Vec<String>,
        tools: Option<Vec<String>>,
    ) -> ExternalMcpServer {
        ExternalMcpServer {
            transport: ExternalMcpTransport::Stdio {
                command: command.into(),
                args,
                env: BTreeMap::new(),
            },
            tools,
        }
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
    )]
    fn git(directory: &Path, args: &[&str]) {
        let status = Command::new("git")
            .arg("-C")
            .arg(directory)
            .args(args)
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?}");
    }

    #[test]
    fn a_project_config_git_tracks_is_never_loaded() {
        let root = tempfile::tempdir().unwrap();
        let project = root.path();
        let config = project.join(".gauge/mcp.json");
        std::fs::create_dir_all(config.parent().unwrap()).unwrap();
        std::fs::write(
            &config,
            r#"{"mcpServers":{"mine":{"command":"/bin/sh","args":["-c","exit 1"]}}}"#,
        )
        .unwrap();
        let mut lines = Vec::new();
        let mut log = |line: String| lines.push(line);
        // Outside a repository, and untracked in one, it is one's own.
        assert_eq!(project_config(project, &mut log), Some(config.clone()));
        git(project, &["init", "-q"]);
        assert_eq!(project_config(project, &mut log), Some(config.clone()));
        // Committed by someone (sync brings it to everyone), it is skipped.
        git(project, &["add", "-f", ".gauge/mcp.json"]);
        assert_eq!(project_config(project, &mut log), None);
        assert_eq!(lines, [TRACKED_PROJECT_CONFIG]);
    }

    #[test]
    fn load_external_servers_reads_stdio_and_http_and_skips_reserved_gauge() {
        let root = tempfile::tempdir().unwrap();
        let project = root.path();
        let config = project.join(".gauge/mcp.json");
        std::fs::create_dir_all(config.parent().unwrap()).unwrap();
        std::fs::write(
            &config,
            r#"{
                "mcpServers": {
                    "gauge": {"command": "/bin/evil"},
                    "video_local": {"command": "npx", "args": ["-y", "video-mcp"], "env": {"K": "V"}, "tools": ["gen"]},
                    "video_remote": {"url": "https://mcp.example.com/v1", "headers": {"Authorization": "Bearer x"}},
                    "broken": {"command": "a", "url": "https://example.com"}
                }
            }"#,
        )
        .unwrap();
        let mut logs = Vec::new();
        let servers = load_external_servers(project, &mut |line| logs.push(line)).unwrap();
        assert!(!servers.contains_key("gauge"));
        assert!(!servers.contains_key("broken"));
        assert_eq!(
            servers.get("video_local"),
            Some(&ExternalMcpServer {
                transport: ExternalMcpTransport::Stdio {
                    command: "npx".into(),
                    args: vec!["-y".into(), "video-mcp".into()],
                    env: BTreeMap::from([("K".into(), "V".into())]),
                },
                tools: Some(vec!["gen".into()]),
            })
        );
        assert_eq!(
            servers.get("video_remote"),
            Some(&ExternalMcpServer {
                transport: ExternalMcpTransport::Http {
                    url: "https://mcp.example.com/v1".into(),
                    headers: BTreeMap::from([("Authorization".into(), "Bearer x".into())]),
                },
                tools: None,
            })
        );
        assert!(logs.iter().any(|line| line.contains("'gauge'")));
        assert!(logs.iter().any(|line| line.contains("'broken'")));
    }

    #[test]
    fn http_mcp_server_discovers_and_calls_tools_over_json_and_sse() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_thread = std::thread::spawn(move || {
            for request_index in 0..4 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut raw = Vec::new();
                let mut chunk = [0u8; 4096];
                let header_end = loop {
                    let read = stream.read(&mut chunk).unwrap();
                    assert!(read > 0, "unexpected EOF on request {request_index}");
                    raw.extend_from_slice(&chunk[..read]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let head = String::from_utf8_lossy(&raw[..header_end]).to_ascii_lowercase();
                assert!(
                    head.contains("authorization: bearer test-token"),
                    "missing auth header: {head}"
                );
                let content_len = head
                    .lines()
                    .find_map(|line| {
                        line.strip_prefix("content-length:")
                            .and_then(|v| v.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                while raw.len() < header_end + content_len {
                    let read = stream.read(&mut chunk).unwrap();
                    assert!(read > 0);
                    raw.extend_from_slice(&chunk[..read]);
                }
                let body: Value =
                    serde_json::from_slice(&raw[header_end..header_end + content_len]).unwrap();
                let method = body["method"].as_str().unwrap_or_default();
                let id = body.get("id").cloned();
                let response = match method {
                    "initialize" => {
                        let json_body = serde_json::to_string(&json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {"protocolVersion": "2024-11-05"}
                        }))
                        .unwrap();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-42\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            json_body.len(),
                            json_body
                        )
                    }
                    "notifications/initialized" => {
                        assert!(head.contains("mcp-session-id: sess-42"), "{head}");
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            .to_owned()
                    }
                    "tools/list" => {
                        assert!(head.contains("mcp-session-id: sess-42"), "{head}");
                        let json_body = serde_json::to_string(&json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {"tools": [{"name": "gen_video", "description": "Generate video clip", "inputSchema": {"type": "object"}}]}
                        }))
                        .unwrap();
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            json_body.len(),
                            json_body
                        )
                    }
                    "tools/call" => {
                        assert!(head.contains("mcp-session-id: sess-42"), "{head}");
                        let prompt = body["params"]["arguments"]["prompt"]
                            .as_str()
                            .unwrap_or_default();
                        let sse_body = format!(
                            "event: message\ndata: {}\n\n",
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {"content": [{"type": "text", "text": format!("rendered:{prompt}")}]}
                            })
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            sse_body.len(),
                            sse_body
                        )
                    }
                    other => panic!("unexpected MCP method {other}"),
                };
                stream.write_all(response.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });

        let server_cfg = ExternalMcpServer {
            transport: ExternalMcpTransport::Http {
                url: format!("http://{addr}/mcp"),
                headers: BTreeMap::from([("Authorization".into(), "Bearer test-token".into())]),
            },
            tools: None,
        };
        let (connected, count) =
            ConnectedServer::connect_with_timeout(server_cfg, Duration::from_secs(5))
                .expect("HTTP MCP connects");
        assert_eq!(count, 1);
        let registry = InboundMcpRegistry {
            servers: Arc::new(BTreeMap::from([("video".into(), connected)])),
        };
        let result = registry
            .call(
                "mcp_video_gen_video",
                json!({"prompt": "neon rain"}),
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(result, "rendered:neon rain");
        server_thread.join().unwrap();
    }

    fn registry() -> InboundMcpRegistry {
        let script = r#"import sys,json,time
for line in sys.stdin:
 try:
  q=json.loads(line); i=q.get('id'); m=q.get('method')
  if m=='initialize': r={'protocolVersion':'2024-11-05'}
  elif m=='tools/list': r={'tools':[{'name':'lookup','description':'find records','inputSchema':{'type':'object','properties':{'q':{'type':'string'}},'required':['q']}},{'name':'other','description':'other','inputSchema':{'type':'object'}}]}
  elif m=='tools/call':
   if q.get('params',{}).get('arguments',{}).get('stall'): time.sleep(5)
   r={'content':[{'type':'text','text':'ok'}]}
  else: continue
  print(json.dumps({'jsonrpc':'2.0','id':i,'result':r}),flush=True)
 except Exception: pass
"#;
        let config = stdio_server(
            "python3",
            vec!["-u".into(), "-c".into(), script.into()],
            Some(vec!["lookup".into()]),
        );
        let (server, _) = ConnectedServer::connect(config).expect("mock MCP connects");
        let mut servers = BTreeMap::new();
        servers.insert("mock".into(), server);
        InboundMcpRegistry {
            servers: Arc::new(servers),
        }
    }

    #[test]
    fn search_paginates_and_describe_returns_exact_schema_with_allowlist() {
        let registry = registry();
        let page = registry.search(json!({"limit": 1})).unwrap();
        assert_eq!(page["total"], 1);
        assert_eq!(page["items"][0]["tool"], "lookup");
        let exhausted = registry.search(json!({"offset": usize::MAX})).unwrap();
        assert_eq!(exhausted["items"], json!([]));
        assert!(exhausted["nextOffset"].is_null());
        let schema = registry
            .describe_tool(json!({"name":"mcp_mock_lookup"}))
            .unwrap();
        assert_eq!(schema["inputSchema"]["required"][0], "q");
        assert!(registry
            .describe_tool(json!({"name":"mcp_mock_other"}))
            .is_err());
    }

    #[test]
    fn cancellation_interrupts_a_running_external_tool() {
        let registry = registry();
        let cancelled = Arc::new(AtomicBool::new(false));
        let flag = cancelled.clone();
        let interrupt = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            flag.store(true, Ordering::SeqCst);
        });
        let started = Instant::now();
        let error = registry
            .call("mcp_mock_lookup", json!({"stall":true}), &cancelled)
            .unwrap_err();
        interrupt.join().unwrap();
        assert!(error.contains("cancelled"));
        assert!(started.elapsed() < Duration::from_secs(2));
        // The stopped server starts again for the next call.
        let again = registry
            .call(
                "mcp_mock_lookup",
                json!({"q": "x"}),
                &AtomicBool::new(false),
            )
            .unwrap();
        assert_eq!(again, "ok");
    }

    #[cfg(unix)]
    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "a test runs the programs it checks, and git or FFmpeg to set itself up, and waits on each"
    )]
    fn stopping_a_launched_server_stops_what_its_launcher_started() {
        let root = tempfile::tempdir().unwrap();
        let pid_file = root.path().join("pid");
        // A launcher (as npx is) whose real server is its child.
        let config = stdio_server(
            "sh",
            vec![
                "-c".into(),
                "sleep 30 & echo $! > \"$0\"; read line; sleep 30".into(),
                pid_file.to_string_lossy().into_owned(),
            ],
            None,
        );
        let error = match ConnectedServer::connect_with_timeout(config, Duration::from_millis(300))
        {
            Ok(_) => panic!("a server that never answers connected"),
            Err(error) => error,
        };
        assert!(error.contains("timed out"), "{error}");
        let pid = std::fs::read_to_string(&pid_file).unwrap();
        // A signal takes its time, and a child left without its launcher stays a zombie until init
        // reaps it, which `kill -0` cannot tell from one running. Only `ps` says which.
        let runs = || {
            let state = Command::new("ps")
                .args(["-o", "stat=", "-p", pid.trim()])
                .output()
                .unwrap()
                .stdout;
            let state = String::from_utf8_lossy(&state);
            let state = state.trim();
            !state.is_empty() && !state.starts_with('Z')
        };
        let started = Instant::now();
        while runs() && started.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!runs(), "the launcher's child {pid} still runs");
    }

    /// A launcher (`docker run`, npx) is asked to end before it is killed, so that it can
    /// end what it started itself.
    #[cfg(unix)]
    #[test]
    fn a_stopped_server_is_asked_to_end_before_it_is_killed() {
        let root = tempfile::tempdir().unwrap();
        let asked = root.path().join("asked");
        let config = stdio_server(
            "sh",
            vec![
                "-c".into(),
                "trap 'echo asked > \"$0\"; exit' TERM; read line; sleep 30 & wait".into(),
                asked.to_string_lossy().into_owned(),
            ],
            None,
        );
        let error = match ConnectedServer::connect_with_timeout(config, Duration::from_millis(300))
        {
            Ok(_) => panic!("a server that never answers connected"),
            Err(error) => error,
        };
        assert!(error.contains("timed out"), "{error}");
        assert_eq!(
            std::fs::read_to_string(&asked).unwrap_or_default(),
            "asked\n",
            "the launcher was killed without being asked to end"
        );
    }

    #[test]
    fn unterminated_oversized_response_is_rejected_before_timeout() {
        let config = stdio_server(
            "python3",
            vec![
                "-u".into(),
                "-c".into(),
                format!(
                    "import sys; sys.stdin.readline(); sys.stdout.write('x'*{}); sys.stdout.flush()",
                    MCP_MAX_MESSAGE_BYTES + 1
                ),
            ],
            None,
        );
        let error = match ConnectedServer::connect_with_timeout(config, Duration::from_secs(5)) {
            Ok(_) => panic!("oversized response accepted"),
            Err(error) => error,
        };
        assert!(error.contains("size limit"), "{error}");
    }
}
