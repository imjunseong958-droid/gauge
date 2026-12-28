//! Standard MCP JSON-RPC server (stdio + Streamable HTTP) and inbound MCP client bridge over [`gauge_tools`].

mod http;
pub mod inbound;

pub use gauge_qc::{
    check, check_full, check_full_with, qc, CheckReport, Finding, QcLimits, Rect, Row, RowDef,
    Severity, Summary, CAPTION_GAP_FRAMES, FULL_ROWS, READING_SPEED, SHORT_CAPTION_SIXTHS,
    TITLE_SAFE,
};
pub use gauge_tools::*;
pub use http::{endpoint_url as http_endpoint_url, serve_http};

use serde_json::{json, Value};
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

/// The longest message a client sends, on its one line: a longer one is answered with an
/// error and not read. A transaction's file attached as `base64` fits in it up to about
/// 48 MiB; a bigger one is attached by the `sha256` `solve` gave, or `from` a project file.
pub const MAX_LINE_BYTES: usize = 64 * 1024 * 1024;

/// Supported MCP protocol versions, newest first, for `initialize` version negotiation.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

const DOCUMENT_URI: &str = "gauge://document";
const REFERENCE_URI: &str = "gauge://reference";
const SKILL_URI_PREFIX: &str = "gauge://skill/";
const MANUAL_URI_PREFIX: &str = "gauge://manual/";
const SKILL_URI_TEMPLATE: &str = "gauge://skill/{name}";
const MANUAL_URI_TEMPLATE: &str = "gauge://manual/{topic}";
const INSPECT_PROJECT_PROMPT: &str = "inspect-project";

/// RFC 5424 MCP logging levels, ordered from most to least verbose.
const LOG_LEVELS: &[&str] = &[
    "debug",
    "info",
    "notice",
    "warning",
    "error",
    "critical",
    "alert",
    "emergency",
];

/// Serve the project in `directory` to the MCP client on this process's stdin and stdout,
/// until it closes stdin. It is what `gauge-mcp` runs in stdio mode.
pub fn serve_stdio(directory: &Path, gauged: Option<&Path>) -> Result<(), String> {
    let router = GaugeMcpRouter::new(directory, gauged)?.held();
    let server = McpServer::new(router.clone());
    let served = server
        .serve(
            std::io::BufReader::new(std::io::stdin().lock()),
            std::io::BufWriter::new(std::io::stdout().lock()),
        )
        .map_err(|error| error.to_string());
    // Stop the local worker endpoint and clean up its socket before shutting down background jobs.
    drop(server);
    // The client closed stdin: nobody is left to read a render's job, so
    // stop the ones still running rather than orphan their ffmpeg.
    router.finish_renders(true);
    // The same of a making, whose model's program then takes back what it asked a server for.
    router.finish_makings(true);
    served
}

/// MCP JSON-RPC server over newline-delimited stdin/stdout or Streamable HTTP.
pub struct McpServer {
    router: GaugeMcpRouter,
    name: String,
    version: String,
    instructions: String,
    /// Whether the client has named itself: it does so once, in its first `initialize`.
    named: AtomicBool,
    /// Negotiated RFC 5424 MCP log level index into [`LOG_LEVELS`] (default: `"info"`).
    log_level: AtomicU8,
    /// Persistent local worker endpoint attached to `router` so sandboxed `python` tool runs
    /// reuse this process's warm Phase 3 caches across turns; cleaned up when dropped.
    worker: Option<gauge_tools::worker::WorkerServerHandle>,
}

impl McpServer {
    /// Serve `router` to one MCP client. Until the client names itself in
    /// `initialize`, what it does is by an unnamed MCP client.
    pub fn new(router: GaugeMcpRouter) -> Self {
        router.set_author(client_author(None));
        let worker = match router.start_worker_server() {
            Ok(handle) => Some(handle),
            Err(error) => {
                eprintln!("gauge-mcp: worker IPC endpoint unavailable: {error}");
                None
            }
        };
        Self {
            name: "gauge-mcp".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            instructions: format!(
                "{}\n\nRead the project with `observe` `op: \"state\"` (`include: [\"document\"]` for the \
                 annotated document), or the resource {DOCUMENT_URI}.",
                router.agent_system_prompt()
            ),
            router,
            named: AtomicBool::new(false),
            log_level: AtomicU8::new(1), // "info"
            worker,
        }
    }

    /// Return the currently negotiated MCP RFC 5424 log level.
    pub fn log_level(&self) -> &'static str {
        let idx = self.log_level.load(Ordering::Relaxed) as usize;
        LOG_LEVELS.get(idx).copied().unwrap_or("info")
    }

    /// Return the local worker IPC endpoint (Unix socket path or Windows named pipe) exposed to
    /// sandboxed `python` tool runs, when active.
    pub fn worker_endpoint(&self) -> Option<&str> {
        self.worker
            .as_ref()
            .map(gauge_tools::worker::WorkerServerHandle::endpoint)
    }

    /// Handle either a single JSON-RPC 2.0 object or a JSON-RPC 2.0 batch array.
    pub fn handle_message(&self, message: &Value) -> Option<Value> {
        if let Some(batch) = message.as_array() {
            if batch.is_empty() {
                return Some(json_rpc_error(Value::Null, -32600, "empty JSON-RPC batch"));
            }
            let responses: Vec<Value> = batch.iter().filter_map(|item| self.handle(item)).collect();
            if responses.is_empty() {
                None
            } else {
                Some(Value::Array(responses))
            }
        } else {
            self.handle(message)
        }
    }

    pub fn handle(&self, request: &Value) -> Option<Value> {
        let id = request.get("id").cloned();
        let method = request
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if id.is_none() && method.starts_with("notifications/") {
            return None;
        }
        let Some(id) = id else {
            return Some(json_rpc_error(
                Value::Null,
                -32600,
                "request id is required",
            ));
        };
        match method {
            "initialize" => {
                let client = request
                    .get("params")
                    .and_then(|params| params.get("clientInfo"))
                    .and_then(|info| info.get("name"))
                    .and_then(Value::as_str);
                // A client names itself once. What its proposals are held to is the session
                // the router was made with, which no name changes; a later `initialize` does
                // not change the name either.
                if !self.named.swap(true, Ordering::SeqCst) {
                    self.router.set_author(client_author(client));
                }
                let requested_version = request
                    .get("params")
                    .and_then(|params| params.get("protocolVersion"))
                    .and_then(Value::as_str);
                let negotiated = negotiate_protocol_version(requested_version);
                Some(json_rpc_result(
                    id,
                    json!({
                        "protocolVersion": negotiated,
                        "capabilities": {
                            "tools": {"listChanged": false},
                            "resources": {},
                            "prompts": {"listChanged": false},
                            "completions": {},
                            "logging": {},
                        },
                        "serverInfo": {"name": self.name, "version": self.version},
                        "instructions": self.instructions,
                    }),
                ))
            }
            "ping" => Some(json_rpc_result(id, json!({}))),
            "tools/list" => Some(json_rpc_result(
                id,
                json!({"tools": self.router.list_tools()}),
            )),
            "tools/call" => {
                let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
                let name = params
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let arguments = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let mut structured = self.router.call_listed(name, arguments);
                let is_error = structured.get("ok").and_then(Value::as_bool) == Some(false);
                let content = tool_call_content(&mut structured);
                Some(json_rpc_result(
                    id,
                    json!({
                        "content": content,
                        "structuredContent": structured,
                        "isError": is_error,
                    }),
                ))
            }
            "resources/list" => {
                let mut resources = vec![
                    json!({"uri": DOCUMENT_URI, "name": "project.gauge", "mimeType": "text/plain",
                     "description": "The current project document, annotated with each clip's end and source out."}),
                    json!({"uri": REFERENCE_URI, "name": "Gauge language reference", "mimeType": "text/markdown",
                     "description": "Complete edit script grammar and every property, effect, transition, and generator."}),
                ];
                for skill in self.router.skills() {
                    resources.push(json!({
                        "uri": format!("{SKILL_URI_PREFIX}{}", skill.name),
                        "name": format!("Playbook: {}", skill.name),
                        "mimeType": "text/markdown",
                        "description": skill.description,
                    }));
                }
                for topic in harness::manual::TOPICS {
                    resources.push(json!({
                        "uri": format!("{MANUAL_URI_PREFIX}{}", topic.name),
                        "name": format!("Manual: {}", topic.name),
                        "mimeType": "text/markdown",
                        "description": topic.summary,
                    }));
                }
                Some(json_rpc_result(id, json!({"resources": resources})))
            }
            "resources/templates/list" => Some(json_rpc_result(
                id,
                json!({
                    "resourceTemplates": [
                        {
                            "uriTemplate": SKILL_URI_TEMPLATE,
                            "name": "Gauge Playbook",
                            "description": "Read a Gauge workflow playbook by skill name.",
                            "mimeType": "text/markdown",
                        },
                        {
                            "uriTemplate": MANUAL_URI_TEMPLATE,
                            "name": "Gauge Manual",
                            "description": "Read a Gauge reference manual topic.",
                            "mimeType": "text/markdown",
                        },
                    ]
                }),
            )),
            "resources/read" => {
                let uri = request
                    .get("params")
                    .and_then(|params| params.get("uri"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let text = if uri == DOCUMENT_URI {
                    match self.router.runtime().get_document(true) {
                        Ok((_, document)) => document,
                        Err(error) => {
                            return Some(json_rpc_error(
                                id,
                                -32603,
                                format!("{}: {}", error.code, error.message),
                            ))
                        }
                    }
                } else if uri == REFERENCE_URI {
                    let catalog = self.router.refreshed_catalog();
                    gauge_lang::reference(&catalog)
                } else if let Some(name) = uri.strip_prefix(SKILL_URI_PREFIX) {
                    let Some(skill) = gauge_skills::find_skill(self.router.skills(), name) else {
                        return Some(json_rpc_error(
                            id,
                            -32002,
                            format!("unknown skill resource {uri}"),
                        ));
                    };
                    gauge_skills::format_skill(skill)
                } else if let Some(topic) = uri.strip_prefix(MANUAL_URI_PREFIX) {
                    let catalog = self.router.refreshed_catalog();
                    let Some((_, body)) = harness::manual::lookup(topic, &catalog) else {
                        return Some(json_rpc_error(
                            id,
                            -32002,
                            format!("unknown manual resource {uri}"),
                        ));
                    };
                    body
                } else {
                    return Some(json_rpc_error(
                        id,
                        -32002,
                        format!("unknown resource {uri}"),
                    ));
                };
                let mime = if uri == DOCUMENT_URI {
                    "text/plain"
                } else {
                    "text/markdown"
                };
                Some(json_rpc_result(
                    id,
                    json!({"contents": [{"uri": uri, "mimeType": mime, "text": text}]}),
                ))
            }
            "prompts/list" => {
                let mut prompts = vec![json!({
                    "name": INSPECT_PROJECT_PROMPT,
                    "description": "Inspect the current Gauge project state, document, and available workflows.",
                    "arguments": [{
                        "name": "focus",
                        "description": "Optional area to focus on (for example: world, audio, optics, or render).",
                        "required": false,
                    }],
                })];
                for skill in self.router.skills() {
                    prompts.push(json!({
                        "name": skill.name,
                        "description": skill.description,
                        "arguments": [{
                            "name": "goal",
                            "description": "Optional goal or context for applying this playbook.",
                            "required": false,
                        }],
                    }));
                }
                Some(json_rpc_result(id, json!({"prompts": prompts})))
            }
            "prompts/get" => {
                let params = request.get("params");
                let name = params
                    .and_then(|p| p.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let arguments = params.and_then(|p| p.get("arguments"));
                if name == INSPECT_PROJECT_PROMPT {
                    let focus = arguments
                        .and_then(|a| a.get("focus"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty());
                    let text = match focus {
                        Some(focus) => format!(
                            "Inspect the current Gauge project using `observe` (`op: \"state\"`, `include: [\"document\"]`) \
                             and summarize findings with a focus on: {focus}."
                        ),
                        None => "Inspect the current Gauge project using `observe` (`op: \"state\"`, `include: [\"document\"]`) \
                                 and summarize its current revision, worlds/sequences, and any issues."
                            .to_owned(),
                    };
                    return Some(json_rpc_result(
                        id,
                        json!({
                            "description": "Inspect the current Gauge project state.",
                            "messages": [{
                                "role": "user",
                                "content": {"type": "text", "text": text},
                            }],
                        }),
                    ));
                }
                let Some(skill) = gauge_skills::find_skill(self.router.skills(), name) else {
                    return Some(json_rpc_error(
                        id,
                        -32602,
                        format!("unknown prompt: {name}"),
                    ));
                };
                let goal = arguments
                    .and_then(|a| a.get("goal"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty());
                let mut text = gauge_skills::format_skill(skill);
                if let Some(goal) = goal {
                    text.push_str("\n\nGoal:\n");
                    text.push_str(goal);
                }
                Some(json_rpc_result(
                    id,
                    json!({
                        "description": skill.description,
                        "messages": [{
                            "role": "user",
                            "content": {"type": "text", "text": text},
                        }],
                    }),
                ))
            }
            "completion/complete" => {
                let params = request.get("params");
                let ref_obj = params.and_then(|p| p.get("ref"));
                let ref_type = ref_obj
                    .and_then(|r| r.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let arg_name = params
                    .and_then(|p| p.get("argument"))
                    .and_then(|a| a.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let prefix = params
                    .and_then(|p| p.get("argument"))
                    .and_then(|a| a.get("value"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let candidates: Vec<&str> = match ref_type {
                    "ref/resource" => {
                        let uri = ref_obj
                            .and_then(|r| r.get("uri"))
                            .and_then(Value::as_str)
                            .unwrap_or_default();
                        if uri == SKILL_URI_TEMPLATE && arg_name == "name" {
                            self.router
                                .skills()
                                .iter()
                                .map(|s| s.name.as_str())
                                .filter(|name| name.starts_with(prefix))
                                .collect()
                        } else if uri == MANUAL_URI_TEMPLATE && arg_name == "topic" {
                            harness::manual::TOPICS
                                .iter()
                                .map(|t| t.name)
                                .filter(|name| name.starts_with(prefix))
                                .collect()
                        } else {
                            Vec::new()
                        }
                    }
                    "ref/prompt" => {
                        let prompt_name = ref_obj
                            .and_then(|r| r.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or_default();
                        if prompt_name == INSPECT_PROJECT_PROMPT && arg_name == "focus" {
                            harness::manual::TOPICS
                                .iter()
                                .map(|t| t.name)
                                .filter(|name| name.starts_with(prefix))
                                .collect()
                        } else {
                            Vec::new()
                        }
                    }
                    _ => Vec::new(),
                };
                let total = candidates.len();
                let has_more = total > 100;
                let values: Vec<&str> = candidates.into_iter().take(100).collect();
                Some(json_rpc_result(
                    id,
                    json!({
                        "completion": {
                            "values": values,
                            "total": total,
                            "hasMore": has_more,
                        }
                    }),
                ))
            }
            "logging/setLevel" => {
                let level = request
                    .get("params")
                    .and_then(|p| p.get("level"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let Some(idx) = LOG_LEVELS.iter().position(|candidate| *candidate == level) else {
                    return Some(json_rpc_error(
                        id,
                        -32602,
                        format!("invalid log level: {level}"),
                    ));
                };
                self.log_level.store(idx as u8, Ordering::Relaxed);
                Some(json_rpc_result(id, json!({})))
            }
            _ => Some(json_rpc_error(id, -32601, "method not found")),
        }
    }

    pub fn serve<R: BufRead, W: Write>(&self, mut input: R, mut output: W) -> io::Result<()> {
        let mut line = Vec::new();
        loop {
            line.clear();
            let read = (&mut input)
                .take(MAX_LINE_BYTES as u64 + 1)
                .read_until(b'\n', &mut line)?;
            if read == 0 {
                break;
            }
            let response = if line.len() > MAX_LINE_BYTES && line.last() != Some(&b'\n') {
                skip_line(&mut input)?;
                Some(json_rpc_error(
                    Value::Null,
                    -32600,
                    format!(
                        "a message is at most {} MiB, on one line: this one was not read. Attach \
                         a big file by the `sha256` `solve` gave or `from` a project file, not \
                         as `base64`",
                        MAX_LINE_BYTES / (1024 * 1024)
                    ),
                ))
            } else if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            } else {
                match serde_json::from_slice::<Value>(&line) {
                    Ok(request) => self.handle_message(&request),
                    Err(error) => Some(json_rpc_error(
                        Value::Null,
                        -32700,
                        format!("invalid JSON: {error}"),
                    )),
                }
            };
            if let Some(response) = response {
                serde_json::to_writer(&mut output, &response)?;
                output.write_all(b"\n")?;
                output.flush()?;
            }
        }
        Ok(())
    }
}

fn negotiate_protocol_version(requested: Option<&str>) -> &'static str {
    let Some(requested) = requested else {
        return docs::MCP_PROTOCOL_VERSION;
    };
    if let Some(&matched) = SUPPORTED_PROTOCOL_VERSIONS
        .iter()
        .find(|&&supported| supported == requested)
    {
        return matched;
    }
    SUPPORTED_PROTOCOL_VERSIONS[0]
}

/// Extract inline `imageBase64` and `audioBase64` fields from a router response
/// into typed MCP `content` blocks, leaving indices in `structured`.
fn tool_call_content(structured: &mut Value) -> Vec<Value> {
    // Images and audio travel as typed MCP content blocks, the index of each
    // left where its data was; each comes after a line that says which it is,
    // a preview's before ahead of its after.
    let images = match structured.get_mut("result") {
        Some(result) => gauge_providers::take_inline_images(result, "image"),
        None => gauge_providers::take_inline_images(structured, "image"),
    };
    let audios = match structured.get_mut("result") {
        Some(result) => gauge_providers::take_inline_audio(result, "audio"),
        None => gauge_providers::take_inline_audio(structured, "audio"),
    };
    let text = serde_json::to_string(structured).unwrap_or_else(|_| {
        "{\"ok\":false,\"error\":{\"code\":\"SERIALIZATION_FAILED\",\"message\":\"result could not be serialized\"}}".into()
    });
    let mut content = vec![json!({"type": "text", "text": text})];
    for image in images {
        content.push(json!({"type": "text", "text": image.label}));
        content.push(json!({
            "type": "image",
            "data": image.data,
            "mimeType": image.media_type,
        }));
    }
    for audio in audios {
        content.push(json!({"type": "text", "text": audio.label}));
        content.push(json!({
            "type": "audio",
            "data": audio.data,
            "mimeType": audio.media_type,
        }));
    }
    content
}

/// Read on to the end of the line `input` is in, keeping none of it.
fn skip_line<R: BufRead>(input: &mut R) -> io::Result<()> {
    loop {
        let buffer = input.fill_buf()?;
        if buffer.is_empty() {
            return Ok(());
        }
        if let Some(end) = buffer.iter().position(|byte| *byte == b'\n') {
            input.consume(end + 1);
            return Ok(());
        }
        let length = buffer.len();
        input.consume(length);
    }
}

fn json_rpc_result(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn json_rpc_error(id: Value, code: i32, message: impl Into<String>) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message.into()}})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_conformance_fixture_lists_the_harness_tools() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../fixtures/protocol/conformance.json"
        ))
        .expect("protocol fixture");
        assert_eq!(
            fixture["mcp"]["protocol_version"],
            docs::MCP_PROTOCOL_VERSION
        );
        let expected = fixture["mcp"]["tools"]
            .as_array()
            .expect("tool names")
            .iter()
            .map(Value::as_str)
            .collect::<Option<Vec<_>>>()
            .expect("string tool names");
        // The shared fixture lists the tools every client relies on, in
        // order.
        assert_eq!(harness::TOOL_NAMES.to_vec(), expected);
    }

    #[test]
    fn observe_measure_audio_emits_mcp_audio_blocks_and_is_listed_in_schema() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = GaugeMcpRouter::new(tmp.path(), None).expect("router");
        let server = McpServer::new(router);

        // 1. `tools/list` advertises `audio` on `observe` (`measure` op).
        let listed = server
            .handle(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
            .expect("tools/list");
        let observe = listed["result"]["tools"]
            .as_array()
            .expect("tools")
            .iter()
            .find(|tool| tool["name"] == "observe")
            .expect("observe tool");
        assert!(
            observe["inputSchema"]["properties"].get("audio").is_some(),
            "observe schema missing `audio` property"
        );

        // 2. `tool_call_content` extracts `audioBase64` into MCP `type: "audio"` blocks
        //    and replaces it with an index in `structuredContent`.
        let mut structured = json!({
            "ok": true,
            "result": {
                "sequence": "s1",
                "from": "00:00:00:00",
                "to": "00:00:01:00",
                "mediaType": "audio/wav",
                "audioBase64": "UklGRg==",
            }
        });
        let content = tool_call_content(&mut structured);
        assert_eq!(structured["result"]["audio"], 0);
        assert!(structured["result"].get("audioBase64").is_none());
        let audio_block = content
            .iter()
            .find(|block| block["type"] == "audio")
            .expect("MCP audio block");
        assert_eq!(audio_block["mimeType"], "audio/wav");
        assert_eq!(audio_block["data"], "UklGRg==");
        assert!(content.iter().any(|block| block["type"] == "text"
            && block["text"]
                .as_str()
                .is_some_and(|t| t.contains("00:00:00:00–00:00:01:00"))));
    }

    #[test]
    fn standard_mcp_capabilities_prompts_templates_completions_logging_and_batches() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = GaugeMcpRouter::new(tmp.path(), None).expect("router");
        let server = McpServer::new(router);

        // 1. initialize negotiates supported versions and advertises standard capabilities.
        let init = server
            .handle(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "cursor"}},
            }))
            .expect("initialize");
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        let caps = &init["result"]["capabilities"];
        assert!(caps["tools"].is_object());
        assert!(caps["resources"].is_object());
        assert!(caps["prompts"].is_object());
        assert!(caps["completions"].is_object());
        assert!(caps["logging"].is_object());

        // Unknown future version falls back to latest supported version.
        let init_fallback = server
            .handle(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "initialize",
                "params": {"protocolVersion": "2099-01-01"},
            }))
            .expect("initialize fallback");
        assert_eq!(
            init_fallback["result"]["protocolVersion"],
            SUPPORTED_PROTOCOL_VERSIONS[0]
        );

        // 2. resources/templates/list exposes skill and manual URI templates.
        let templates = server
            .handle(&json!({"jsonrpc": "2.0", "id": 3, "method": "resources/templates/list"}))
            .expect("templates");
        let template_uris: Vec<&str> = templates["result"]["resourceTemplates"]
            .as_array()
            .expect("resourceTemplates array")
            .iter()
            .filter_map(|t| t["uriTemplate"].as_str())
            .collect();
        assert!(template_uris.contains(&SKILL_URI_TEMPLATE));
        assert!(template_uris.contains(&MANUAL_URI_TEMPLATE));

        // 3. prompts/list + prompts/get expose built-in inspect-project prompt.
        let prompts = server
            .handle(&json!({"jsonrpc": "2.0", "id": 4, "method": "prompts/list"}))
            .expect("prompts/list");
        assert!(prompts["result"]["prompts"]
            .as_array()
            .expect("prompts")
            .iter()
            .any(|p| p["name"] == INSPECT_PROJECT_PROMPT));

        let prompt = server
            .handle(&json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "prompts/get",
                "params": {"name": INSPECT_PROJECT_PROMPT, "arguments": {"focus": "audio"}},
            }))
            .expect("prompts/get");
        let msg_text = prompt["result"]["messages"][0]["content"]["text"]
            .as_str()
            .expect("prompt text");
        assert!(msg_text.contains("audio"));

        // 4. completion/complete resolves manual topics by prefix.
        let completed = server
            .handle(&json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "completion/complete",
                "params": {
                    "ref": {"type": "ref/resource", "uri": MANUAL_URI_TEMPLATE},
                    "argument": {"name": "topic", "value": ""},
                },
            }))
            .expect("completion/complete");
        assert!(
            completed["result"]["completion"]["total"]
                .as_u64()
                .unwrap_or(0)
                > 0
        );

        // 5. logging/setLevel updates log level and rejects unknown levels.
        assert_eq!(server.log_level(), "info");
        let ok_log = server
            .handle(&json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "logging/setLevel",
                "params": {"level": "warning"},
            }))
            .expect("logging/setLevel");
        assert!(ok_log.get("result").is_some());
        assert_eq!(server.log_level(), "warning");

        let bad_log = server
            .handle(&json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "logging/setLevel",
                "params": {"level": "verbose"},
            }))
            .expect("bad log level");
        assert_eq!(bad_log["error"]["code"], -32602);

        // 6. handle_message supports JSON-RPC 2.0 batch arrays and skips notifications.
        let batch = server
            .handle_message(&json!([
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 9, "method": "ping"},
            ]))
            .expect("batch response");
        let arr = batch.as_array().expect("batch array");
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["id"], 9);
    }

    #[test]
    fn streamable_http_endpoint_handles_initialize_and_rejects_foreign_origin() {
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};

        let tmp = tempfile::tempdir().expect("tempdir");
        let router = GaugeMcpRouter::new(tmp.path(), None).expect("router");
        let server = std::sync::Arc::new(McpServer::new(router));
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("local_addr");

        // Spawn a worker handling exactly 2 requests: valid POST /mcp and forbidden Origin.
        let server_bg = std::sync::Arc::clone(&server);
        let handle = std::thread::spawn(move || {
            for _ in 0..2 {
                let (stream, _) = listener.accept().expect("accept");
                http::handle_connection(stream, &server_bg, "test-session").expect("handle");
            }
        });

        // 1. Valid POST /mcp with JSON-RPC ping.
        let mut client = TcpStream::connect(addr).expect("connect");
        let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        write!(
            client,
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nOrigin: http://localhost:3000\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .expect("write");
        let mut raw = String::new();
        client.read_to_string(&mut raw).expect("read");
        assert!(raw.starts_with("HTTP/1.1 200 OK\r\n"), "{raw}");
        assert!(raw.contains("Mcp-Session-Id: test-session\r\n"), "{raw}");
        let (_, json_body) = raw.split_once("\r\n\r\n").expect("http body");
        let parsed: Value = serde_json::from_str(json_body).expect("json body");
        assert_eq!(parsed["id"], 1);
        assert!(parsed.get("result").is_some());

        // 2. Foreign Origin is rejected with 403 Forbidden.
        let mut client2 = TcpStream::connect(addr).expect("connect2");
        write!(
            client2,
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nOrigin: https://evil.example.com\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .expect("write2");
        let mut raw2 = String::new();
        client2.read_to_string(&mut raw2).expect("read2");
        assert!(raw2.starts_with("HTTP/1.1 403 Forbidden\r\n"), "{raw2}");

        handle.join().expect("server thread");
    }
}
