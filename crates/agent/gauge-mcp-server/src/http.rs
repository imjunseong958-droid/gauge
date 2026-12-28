//! Standard MCP Streamable HTTP transport (`POST /mcp`, `DELETE /mcp`, `GET /health`).
//!
//! Binds loopback addresses by default and validates the `Origin` header on incoming
//! requests to protect against DNS rebinding attacks per the MCP Streamable HTTP
//! security specification.

use crate::{json_rpc_error, McpServer, MAX_LINE_BYTES};
use gauge_tools::GaugeMcpRouter;
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const DEFAULT_HTTP_PATH: &str = "/mcp";
const HEALTH_PATH: &str = "/health";

/// Serve the project in `directory` over MCP Streamable HTTP on `bind_addr` (for example
/// `"127.0.0.1:7700"`). Prints the bound endpoint URL to stderr once listening.
pub fn serve_http(directory: &Path, gauged: Option<&Path>, bind_addr: &str) -> Result<(), String> {
    let listener =
        TcpListener::bind(bind_addr).map_err(|error| format!("bind {bind_addr}: {error}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|error| format!("local_addr: {error}"))?;
    let router = GaugeMcpRouter::new(directory, gauged)?.held();
    let server = Arc::new(McpServer::new(router.clone()));
    let session_id = new_session_id();
    eprintln!("gauge-mcp: listening on http://{local_addr}{DEFAULT_HTTP_PATH}");
    let served = serve_listener(&listener, &server, &session_id).map_err(|e| e.to_string());
    drop(server);
    router.finish_renders(true);
    router.finish_makings(true);
    served
}

/// Accept and handle Streamable HTTP requests on an already-bound [`TcpListener`].
pub(crate) fn serve_listener(
    listener: &TcpListener,
    server: &Arc<McpServer>,
    session_id: &str,
) -> io::Result<()> {
    for stream in listener.incoming() {
        let stream = match stream {
            Ok(stream) => stream,
            Err(error) => {
                eprintln!("gauge-mcp: accept error: {error}");
                continue;
            }
        };
        if let Err(error) = handle_connection(stream, server, session_id) {
            eprintln!("gauge-mcp: http connection error: {error}");
        }
    }
    Ok(())
}

/// Handle a single HTTP/1.1 connection (one request per connection, `Connection: close`).
pub(crate) fn handle_connection(
    mut stream: TcpStream,
    server: &McpServer,
    session_id: &str,
) -> io::Result<()> {
    let request = match read_http_request(&mut stream) {
        Ok(Some(req)) => req,
        Ok(None) => return Ok(()),
        Err(HttpReadError::TooLarge) => {
            return write_json_response(
                &mut stream,
                413,
                "Payload Too Large",
                session_id,
                &json_rpc_error(
                    Value::Null,
                    -32600,
                    format!(
                        "request body exceeds {} MiB limit",
                        MAX_LINE_BYTES / (1024 * 1024)
                    ),
                ),
            );
        }
        Err(HttpReadError::BadRequest(msg)) => {
            return write_json_response(
                &mut stream,
                400,
                "Bad Request",
                session_id,
                &json_rpc_error(Value::Null, -32600, msg),
            );
        }
        Err(HttpReadError::Io(error)) => return Err(error),
    };

    if let Some(origin) = request.header("origin")
        && !is_allowed_origin(origin)
    {
        return write_json_response(
            &mut stream,
            403,
            "Forbidden",
            session_id,
            &json_rpc_error(
                Value::Null,
                -32600,
                "Origin header is not an allowed localhost origin",
            ),
        );
    }

    let path = request.path.split('?').next().unwrap_or(&request.path);
    match (request.method.as_str(), path) {
        ("GET", HEALTH_PATH) => write_json_response(
            &mut stream,
            200,
            "OK",
            session_id,
            &json!({
                "status": "ok",
                "server": "gauge-mcp",
                "version": env!("CARGO_PKG_VERSION"),
            }),
        ),
        ("OPTIONS" | "DELETE", DEFAULT_HTTP_PATH) => {
            write_empty_response(&mut stream, 204, "No Content", session_id)
        }
        ("POST", DEFAULT_HTTP_PATH) => {
            let parsed = match serde_json::from_slice::<Value>(&request.body) {
                Ok(value) => value,
                Err(error) => {
                    return write_json_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        session_id,
                        &json_rpc_error(Value::Null, -32700, format!("invalid JSON: {error}")),
                    );
                }
            };
            match server.handle_message(&parsed) {
                Some(response) => {
                    write_json_response(&mut stream, 200, "OK", session_id, &response)
                }
                None => write_empty_response(&mut stream, 202, "Accepted", session_id),
            }
        }
        ("GET", DEFAULT_HTTP_PATH) => write_json_response(
            &mut stream,
            405,
            "Method Not Allowed",
            session_id,
            &json_rpc_error(
                Value::Null,
                -32600,
                "SSE event stream on GET /mcp is not offered; send JSON-RPC requests via POST /mcp",
            ),
        ),
        _ => write_json_response(
            &mut stream,
            404,
            "Not Found",
            session_id,
            &json_rpc_error(Value::Null, -32600, format!("unknown endpoint {path}")),
        ),
    }
}

/// Format an HTTP bind address into a client-facing Streamable HTTP MCP URL.
pub fn endpoint_url(bind_addr: &str) -> String {
    if let Ok(addr) = bind_addr.parse::<SocketAddr>() {
        if addr.is_ipv6() {
            return format!("http://[{}]:{}{DEFAULT_HTTP_PATH}", addr.ip(), addr.port());
        }
        return format!("http://{addr}{DEFAULT_HTTP_PATH}");
    }
    format!("http://{bind_addr}{DEFAULT_HTTP_PATH}")
}

/// Validate that an `Origin` header points to localhost / loopback to mitigate DNS rebinding.
pub(crate) fn is_allowed_origin(origin: &str) -> bool {
    let trimmed = origin.trim();
    if trimmed.eq_ignore_ascii_case("null") {
        return true;
    }
    let Some(rest) = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
    else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

fn new_session_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("gauge-{nanos:x}-{seq:x}")
}

struct HttpRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

enum HttpReadError {
    TooLarge,
    BadRequest(String),
    Io(io::Error),
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, HttpReadError> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let read = reader
        .read_line(&mut request_line)
        .map_err(HttpReadError::Io)?;
    if read == 0 {
        return Ok(None);
    }
    let mut parts = request_line.split_whitespace();
    let Some(method) = parts.next().map(str::to_owned) else {
        return Err(HttpReadError::BadRequest("empty HTTP request line".into()));
    };
    let Some(path) = parts.next().map(str::to_owned) else {
        return Err(HttpReadError::BadRequest(
            "missing HTTP request path".into(),
        ));
    };

    let mut headers = Vec::new();
    let mut header_bytes = read;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(HttpReadError::Io)?;
        header_bytes += n;
        if header_bytes > MAX_HEADER_BYTES {
            return Err(HttpReadError::BadRequest("HTTP headers too large".into()));
        }
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), value.trim().to_owned()));
        }
    }

    let content_length = headers
        .iter()
        .find(|(k, _)| k == "content-length")
        .map(|(_, v)| {
            v.parse::<usize>()
                .map_err(|_| HttpReadError::BadRequest("invalid Content-Length".into()))
        })
        .transpose()?
        .unwrap_or(0);

    if content_length > MAX_LINE_BYTES {
        return Err(HttpReadError::TooLarge);
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).map_err(HttpReadError::Io)?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
    }))
}

fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    session_id: &str,
    payload: &Value,
) -> io::Result<()> {
    let body = serde_json::to_vec(payload).unwrap_or_else(|_| {
        br#"{"jsonrpc":"2.0","id":null,"error":{"code":-32603,"message":"serialization failed"}}"#
            .to_vec()
    });
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Mcp-Session-Id: {session_id}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(&body)?;
    stream.flush()
}

fn write_empty_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    session_id: &str,
) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Length: 0\r\n\
         Mcp-Session-Id: {session_id}\r\n\
         Connection: close\r\n\r\n"
    )?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_validation_allows_localhost_and_blocks_remote_origins() {
        assert!(is_allowed_origin("http://localhost:3000"));
        assert!(is_allowed_origin("https://localhost"));
        assert!(is_allowed_origin("http://127.0.0.1:7700"));
        assert!(is_allowed_origin("http://[::1]:7700"));
        assert!(is_allowed_origin("null"));

        assert!(!is_allowed_origin("https://evil.example.com"));
        assert!(!is_allowed_origin("http://localhost.evil.com"));
        assert!(!is_allowed_origin("http://192.168.1.10:7700"));
        assert!(!is_allowed_origin("file:///etc/passwd"));
    }

    #[test]
    fn endpoint_url_formats_ipv4_and_ipv6_addresses() {
        assert_eq!(endpoint_url("127.0.0.1:7700"), "http://127.0.0.1:7700/mcp");
        assert_eq!(endpoint_url("[::1]:7700"), "http://[::1]:7700/mcp");
    }
}
