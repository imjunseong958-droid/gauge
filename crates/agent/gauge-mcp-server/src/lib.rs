//! Thin MCP stdio JSON-RPC server and inbound MCP client bridge over [`gauge_tools`].

pub mod inbound;

pub use gauge_qc::{
    check, check_full, check_full_with, qc, CheckReport, Finding, QcLimits, Rect, Row, RowDef,
    Severity, Summary, CAPTION_GAP_FRAMES, FULL_ROWS, READING_SPEED, SHORT_CAPTION_SIXTHS,
    TITLE_SAFE,
};
pub use gauge_tools::*;

use serde_json::{json, Value};
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/// The longest message a client sends, on its one line: a longer one is answered with an
/// error and not read. A transaction's file attached as `base64` fits in it up to about
/// 48 MiB; a bigger one is attached by the `sha256` `solve` gave, or `from` a project file.
pub const MAX_LINE_BYTES: usize = 64 * 1024 * 1024;

const DOCUMENT_URI: &str = "gauge://document";
const REFERENCE_URI: &str = "gauge://reference";
const SKILL_URI_PREFIX: &str = "gauge://skill/";
const MANUAL_URI_PREFIX: &str = "gauge://manual/";

/// Serve the project in `directory` to the MCP client on this process's stdin and stdout,
/// until it closes stdin. It is what the `gauge-mcp` program does, and what the editor does
/// when it is run as one.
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

/// MCP JSON-RPC server over newline-delimited stdin/stdout.
pub struct McpServer {
    router: GaugeMcpRouter,
    name: String,
    version: String,
    instructions: String,
    /// Whether the client has named itself: it does so once, in its first `initialize`.
    named: AtomicBool,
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
            worker,
        }
    }

    /// Return the local worker IPC endpoint (Unix socket path or Windows named pipe) exposed to
    /// sandboxed `python` tool runs, when active.
    pub fn worker_endpoint(&self) -> Option<&str> {
        self.worker
            .as_ref()
            .map(gauge_tools::worker::WorkerServerHandle::endpoint)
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
                Some(json_rpc_result(
                    id,
                    json!({
                        "protocolVersion": request
                            .get("params")
                            .and_then(|params| params.get("protocolVersion"))
                            .and_then(Value::as_str)
                            .unwrap_or(docs::MCP_PROTOCOL_VERSION),
                        "capabilities": {"tools": {"listChanged": false}, "resources": {}},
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
                    Ok(request) => self.handle(&request),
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
}
