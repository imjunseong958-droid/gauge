//! Persistent NDJSON local IPC worker over a single [`GaugeMcpRouter`] instance.
//!
//! Eliminates per-call CLI process startup overhead (~20–50 ms) and preserves Phase 3
//! process-wide caches (`SharedFootage`, `CompiledWorldsheet::compile_cached`, `QcCache`,
//! `PREVIEW_FRAME_CACHE`) across `gpy` calls and multi-turn MCP `python` tool executions.
//!
//! Wire format: newline-delimited JSON (`\n`), bounded by [`WorkerConfig::max_request_bytes`].
//! - Request:  `{"id": <any>, "method": "<name>", "params": {...}}`
//! - Response: `{"id": <any>, "ok": true, "result": ...}`
//!   or `{"id": <any>, "ok": false, "error": {"code": "...", "message": "...", "details"?: ...}}`
//!
//! Security:
//! - Unix domain sockets are created with mode `0600` and enforce same-UID peer verification via
//!   [`gauge_runtime::verify_unix_peer`] (`SO_PEERCRED` on Linux, `getpeereid` on macOS).
//! - Windows named pipes use [`gauge_runtime::PipeListener`], which enforces a current-user-only
//!   SDDL DACL and `PIPE_REJECT_REMOTE_CLIENTS`.
//! - Request line length is strictly bounded before allocation; oversized lines are drained to
//!   the next `\n` to preserve stream framing without unbounded buffering.

use crate::{GaugeMcpRouter, McpCode, McpError};
use gauge_engine::render::still::{
    load_project_document_with_catalog, parse_pass, render_frame_png_with_catalog, FrameOptions,
};
use gauge_model::Catalog;
use gauge_runtime::{
    document_view, extract_suggested_scripts, AuthorKind, EndpointAddress, RuntimeClient,
};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};

/// Worker NDJSON RPC protocol version.
pub const WORKER_PROTOCOL_VERSION: u32 = 1;

/// Environment variable carrying the local worker endpoint to child `gpy` processes.
pub const WORKER_ENDPOINT_ENV: &str = "GAUGE_WORKER_ENDPOINT";

/// Maximum request line size accepted by the worker (64 MiB: accommodates `tx` base64
/// attachments up to ~48 MiB while preventing unbounded memory allocation).
pub const MAX_WORKER_REQUEST_BYTES: usize = 64 * 1024 * 1024;

/// How often a socket/pipe accept loop polls for a shutdown signal.
const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Buffer chunk size for [`BufferedRw`].
const IO_CHUNK_BYTES: usize = 8192;

mod world_rpc;

/// Supported worker methods advertised in `ping`.
const CAPABILITIES: &[&str] = &[
    "ping",
    "tx",
    "observe",
    "solve",
    "preset",
    "look",
    "check",
    "frame",
    "picture",
    "index",
    "scene",
    "audio",
    "env.create",
    "env.create_from_world",
    "env.reset",
    "env.step",
    "env.spatial_audio",
    "env.foley_events",
    "env.render_foley_wav",
    "env.real2sim",
    "env.close",
    "env.vec_create",
    "env.vec_create_from_world",
    "env.vec_reset",
    "env.vec_step",
    "env.vec_spatial_audio",
    "env.vec_shm_open",
    "env.vec_shm_step",
    "env.vec_shm_close",
    "env.vec_close",
    "world.optimize",
    "world.bake",
    "world.export_dataset",
    "cli.exec",
    "gauged",
    "shutdown",
];

type CliExecFn = Arc<dyn Fn(&Value) -> Value + Send + Sync>;
static CLI_EXEC_HANDLER: OnceLock<CliExecFn> = OnceLock::new();

/// Register an in-process `cli.exec` handler (installed by `apps/gauge` so both stdio and socket
/// worker modes execute CLI subcommands in the same process).
pub fn register_cli_exec_handler(f: impl Fn(&Value) -> Value + Send + Sync + 'static) {
    let _ = CLI_EXEC_HANDLER.set(Arc::new(f));
}

/// Configuration for a persistent NDJSON worker server.
#[derive(Clone, Copy, Debug)]
pub struct WorkerConfig {
    /// Maximum allowed bytes per single NDJSON request line.
    pub max_request_bytes: usize,
    /// Whether a client's `shutdown` request terminates the entire worker server (`true` for
    /// standalone `gauge worker`) or only closes that client connection (`false` when embedded
    /// inside `gauge-mcp`).
    pub allow_shutdown: bool,
}

impl WorkerConfig {
    /// Default configuration for a standalone `gauge worker` process.
    pub const fn standalone() -> Self {
        Self {
            max_request_bytes: MAX_WORKER_REQUEST_BYTES,
            allow_shutdown: true,
        }
    }

    /// Default configuration for a host-managed worker endpoint embedded in `gauge-mcp`.
    pub const fn managed() -> Self {
        Self {
            max_request_bytes: MAX_WORKER_REQUEST_BYTES,
            allow_shutdown: false,
        }
    }
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self::standalone()
    }
}

/// RAII handle owning a background local worker server attached to a [`GaugeMcpRouter`].
///
/// Dropping this handle stops the accept loop, removes the Unix socket file (when applicable),
/// and clears the router's advertised worker endpoint.
pub struct WorkerServerHandle {
    endpoint: String,
    #[cfg(unix)]
    socket_path: PathBuf,
    router: GaugeMcpRouter,
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl WorkerServerHandle {
    /// The endpoint string clients pass to `GAUGE_WORKER_ENDPOINT` (Unix socket path or Windows
    /// named pipe path).
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
}

impl std::fmt::Debug for WorkerServerHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WorkerServerHandle")
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

impl Drop for WorkerServerHandle {
    fn drop(&mut self) {
        self.router.clear_worker_endpoint(&self.endpoint);
        self.stop.store(true, Ordering::SeqCst);
        #[cfg(unix)]
        {
            // Connect once so `poll`/`accept` wakes up immediately instead of waiting a full
            // poll interval.
            let _ = UnixStream::connect(&self.socket_path);
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        #[cfg(unix)]
        {
            let _ = fs::remove_file(&self.socket_path);
        }
    }
}

/// Serve NDJSON worker requests over stdin/stdout until EOF or `shutdown`.
pub fn serve_stdio(router: &GaugeMcpRouter, config: WorkerConfig) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut sessions = ConnectionEnvSessions::default();
    serve_stream_scoped(
        router,
        io::BufReader::new(stdin.lock()),
        io::BufWriter::new(stdout.lock()),
        config,
        Some(&mut sessions),
    )
    .map(|_| ())
    .map_err(|error| error.to_string())
}

/// Serve NDJSON worker requests on a blocking local Unix socket (or Windows named pipe) until
/// a client sends `shutdown` (when `config.allow_shutdown` is true) or the listener fails.
pub fn serve_socket(
    router: &GaugeMcpRouter,
    socket_path: &Path,
    config: WorkerConfig,
) -> Result<(), String> {
    let stop = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    {
        let listener = gauge_runtime::bind_unix_listener_named(socket_path, "gauge worker")
            .map_err(crate::runtime_error_text)?;
        listener
            .set_nonblocking(true)
            .map_err(|error| format!("configure worker socket: {error}"))?;
        let socket_buf = socket_path.to_path_buf();
        let result = run_unix_accept_loop(
            listener,
            &socket_buf,
            router.clone(),
            config,
            Arc::clone(&stop),
        );
        let _ = fs::remove_file(&socket_buf);
        result
    }
    #[cfg(windows)]
    {
        let pipe_name = windows_pipe_name(socket_path);
        let listener = gauge_runtime::PipeListener::bind(&pipe_name)
            .map_err(|error| format!("bind worker named pipe {pipe_name}: {error}"))?;
        run_pipe_accept_loop(listener, router.clone(), config, stop)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (router, socket_path, config, stop);
        Err("socket worker mode is unsupported on this platform".into())
    }
}

/// Start a background local worker server attached to `router` and advertise its endpoint on
/// `router` for sandboxed Python tool runs.
pub fn spawn_background_server(
    router: &GaugeMcpRouter,
    explicit_socket: Option<&Path>,
    config: WorkerConfig,
) -> Result<WorkerServerHandle, String> {
    let stop = Arc::new(AtomicBool::new(false));
    #[cfg(unix)]
    {
        let socket_path = match explicit_socket {
            Some(path) => path.to_path_buf(),
            None => default_unix_socket_path(router.directory()),
        };
        let listener = gauge_runtime::bind_unix_listener_named(&socket_path, "gauge worker")
            .map_err(crate::runtime_error_text)?;
        listener
            .set_nonblocking(true)
            .map_err(|error| format!("configure worker socket: {error}"))?;
        let endpoint = socket_path.to_string_lossy().into_owned();
        let thread_router = router.clone();
        let thread_stop = Arc::clone(&stop);
        let thread_path = socket_path.clone();
        let thread = thread::Builder::new()
            .name("gauge-worker-ipc".into())
            .spawn(move || {
                if let Err(error) =
                    run_unix_accept_loop(listener, &thread_path, thread_router, config, thread_stop)
                {
                    log::warn!("gauge worker listener exited: {error}");
                }
                let _ = fs::remove_file(&thread_path);
            })
            .map_err(|error| {
                let _ = fs::remove_file(&socket_path);
                format!("spawn worker accept thread: {error}")
            })?;
        router.set_worker_endpoint(endpoint.clone());
        Ok(WorkerServerHandle {
            endpoint,
            socket_path,
            router: router.clone(),
            stop,
            thread: Some(thread),
        })
    }
    #[cfg(windows)]
    {
        let pipe_name = match explicit_socket {
            Some(path) => windows_pipe_name(path),
            None => default_windows_pipe_name(router.directory()),
        };
        let endpoint = pipe_name.clone();
        let thread_router = router.clone();
        let thread_stop = Arc::clone(&stop);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let thread = thread::Builder::new()
            .name("gauge-worker-ipc".into())
            .spawn(move || {
                // Bind inside the accept thread because `PipeListener` owns an `OVERLAPPED`
                // buffer (`*mut c_void`) and is `!Send`.
                let listener = match gauge_runtime::PipeListener::bind(&pipe_name) {
                    Ok(listener) => {
                        let _ = ready_tx.send(Ok(()));
                        listener
                    }
                    Err(error) => {
                        let _ = ready_tx
                            .send(Err(format!("bind worker named pipe {pipe_name}: {error}")));
                        return;
                    }
                };
                if let Err(error) =
                    run_pipe_accept_loop(listener, thread_router, config, thread_stop)
                {
                    log::warn!("gauge worker pipe listener exited: {error}");
                }
            })
            .map_err(|error| format!("spawn worker pipe thread: {error}"))?;
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                let _ = thread.join();
                return Err(error);
            }
            Err(_) => {
                let _ = thread.join();
                return Err(format!(
                    "worker pipe thread exited before binding {endpoint}"
                ));
            }
        }
        router.set_worker_endpoint(endpoint.clone());
        Ok(WorkerServerHandle {
            endpoint,
            router: router.clone(),
            stop,
            thread: Some(thread),
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (router, explicit_socket, config, stop);
        Err("background worker server is unsupported on this platform".into())
    }
}

fn project_hash(directory: &Path) -> String {
    let canonical =
        gauge_paths::canonicalize(directory).unwrap_or_else(|_| directory.to_path_buf());
    let digest = Sha256::digest(canonical.to_string_lossy().as_bytes());
    hex::encode(&digest[..8])
}

#[cfg(unix)]
fn default_unix_socket_path(directory: &Path) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let hash = project_hash(directory);
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let candidate =
        gauge_runtime::user_runtime_directory().join(format!("kw-{hash}-{pid}-{seq}.sock"));
    if gauge_runtime::unix_path_len(&candidate) < gauge_runtime::UNIX_SOCKET_PATH_LIMIT {
        candidate
    } else {
        std::env::temp_dir().join(format!("kw-{pid}-{seq}.sock"))
    }
}

#[cfg(windows)]
fn default_windows_pipe_name(directory: &Path) -> String {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let hash = project_hash(directory);
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!(r"\\.\pipe\gauge-worker-{hash}-{pid}-{seq}")
}

#[cfg(windows)]
fn windows_pipe_name(path: &Path) -> String {
    let raw = path.to_string_lossy();
    if raw.starts_with(r"\\.\pipe\") {
        raw.into_owned()
    } else {
        let digest = Sha256::digest(raw.as_bytes());
        format!(r"\\.\pipe\gauge-worker-{}", hex::encode(&digest[..8]))
    }
}

#[cfg(unix)]
fn run_unix_accept_loop(
    listener: UnixListener,
    socket_path: &Path,
    router: GaugeMcpRouter,
    config: WorkerConfig,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let mut clients: Vec<thread::JoinHandle<()>> = Vec::new();
    while !stop.load(Ordering::SeqCst) {
        clients.retain(|handle| !handle.is_finished());
        match gauge_runtime::wait_for_connection(&listener, ACCEPT_POLL_INTERVAL) {
            Ok(false) => continue,
            Ok(true) => {}
            Err(error) => return Err(crate::runtime_error_text(error)),
        }
        if stop.load(Ordering::SeqCst) {
            break;
        }
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let client_router = router.clone();
                    let client_stop = Arc::clone(&stop);
                    let wake_path = socket_path.to_path_buf();
                    match thread::Builder::new()
                        .name("gauge-worker-conn".into())
                        .spawn(move || {
                            serve_unix_connection(
                                stream,
                                client_router,
                                config,
                                client_stop,
                                wake_path,
                            );
                        }) {
                        Ok(handle) => clients.push(handle),
                        Err(error) => log::warn!("could not spawn worker client thread: {error}"),
                    }
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(format!("accept worker client: {error}")),
            }
        }
    }
    for handle in clients {
        let _ = handle.join();
    }
    Ok(())
}

#[cfg(unix)]
fn serve_unix_connection(
    mut stream: UnixStream,
    router: GaugeMcpRouter,
    config: WorkerConfig,
    stop: Arc<AtomicBool>,
    wake_path: PathBuf,
) {
    if stream.set_nonblocking(false).is_err() {
        return;
    }
    if let Err(error) = gauge_runtime::verify_unix_peer(&stream) {
        let _ = write_json_line(
            &mut stream,
            &error_envelope(Value::Null, "IPC_UNAUTHORIZED_PEER", &error.message, None),
        );
        return;
    }
    match serve_rw(&router, &mut stream, config) {
        Ok(true) if config.allow_shutdown => {
            stop.store(true, Ordering::SeqCst);
            let _ = UnixStream::connect(&wake_path);
        }
        Ok(_) => {}
        Err(error) if is_disconnect(&error) => {}
        Err(error) => log::debug!("worker unix connection closed with error: {error}"),
    }
}

#[cfg(windows)]
fn run_pipe_accept_loop(
    mut listener: gauge_runtime::PipeListener,
    router: GaugeMcpRouter,
    config: WorkerConfig,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let mut clients: Vec<thread::JoinHandle<()>> = Vec::new();
    while !stop.load(Ordering::SeqCst) {
        clients.retain(|handle| !handle.is_finished());
        match listener.accept(ACCEPT_POLL_INTERVAL) {
            Ok(None) => continue,
            Ok(Some(mut stream)) => {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let client_router = router.clone();
                let client_stop = Arc::clone(&stop);
                match thread::Builder::new()
                    .name("gauge-worker-conn".into())
                    .spawn(move || {
                        match serve_rw(&client_router, &mut stream, config) {
                            Ok(true) if config.allow_shutdown => {
                                client_stop.store(true, Ordering::SeqCst);
                            }
                            Ok(_) => {}
                            Err(error) if is_disconnect(&error) => {}
                            Err(error) => {
                                log::debug!("worker pipe connection closed with error: {error}")
                            }
                        }
                        stream.wait_until_read();
                    }) {
                    Ok(handle) => clients.push(handle),
                    Err(error) => log::warn!("could not spawn worker pipe client thread: {error}"),
                }
            }
            Err(error) => return Err(format!("accept worker pipe client: {error}")),
        }
    }
    for handle in clients {
        let _ = handle.join();
    }
    Ok(())
}

fn is_disconnect(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::UnexpectedEof
    )
}

/// Tracks `SimEnv` and `VecSimEnv` (+ `VecShm`) IDs created on one client connection and
/// automatically frees them (including unlinking `/dev/shm/gauge_vec_*.shm`) when the connection
/// disconnects or errors out.
#[derive(Default)]
struct ConnectionEnvSessions {
    env_ids: Vec<String>,
    vec_ids: Vec<String>,
}

impl ConnectionEnvSessions {
    fn track_env(&mut self, id: String) {
        if !self.env_ids.contains(&id) {
            self.env_ids.push(id);
        }
    }

    fn untrack_env(&mut self, id: &str) {
        self.env_ids.retain(|x| x != id);
    }

    fn track_vec(&mut self, id: String) {
        if !self.vec_ids.contains(&id) {
            self.vec_ids.push(id);
        }
    }

    fn untrack_vec(&mut self, id: &str) {
        self.vec_ids.retain(|x| x != id);
    }
}

impl Drop for ConnectionEnvSessions {
    fn drop(&mut self) {
        if !self.env_ids.is_empty() {
            let mut guard = env_sessions()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for id in self.env_ids.drain(..) {
                guard.remove(&id);
            }
        }
        if !self.vec_ids.is_empty() {
            let mut shm_guard = vec_shm_sessions()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut vec_guard = vec_env_sessions()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for id in self.vec_ids.drain(..) {
                shm_guard.remove(&id);
                vec_guard.remove(&id);
            }
        }
    }
}

/// Remove all live `SimEnv`, `VecSimEnv`, and `VecShmSession` entries (unlinking any backing
/// `/dev/shm/gauge_vec_*.shm` files). Intended for standalone `gauge worker` process shutdown.
pub fn cleanup_all_env_sessions() {
    vec_shm_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    vec_env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
}

/// Serve NDJSON requests on a split `BufRead` + `Write` stream (unit tests).
///
/// Returns `Ok(true)` if the client requested `shutdown` and `config.allow_shutdown` is true.
pub fn serve_stream<R: BufRead, W: Write>(
    router: &GaugeMcpRouter,
    input: R,
    output: W,
    config: WorkerConfig,
) -> io::Result<bool> {
    serve_stream_scoped(router, input, output, config, None)
}

fn serve_stream_scoped<R: BufRead, W: Write>(
    router: &GaugeMcpRouter,
    mut input: R,
    mut output: W,
    config: WorkerConfig,
    mut sessions: Option<&mut ConnectionEnvSessions>,
) -> io::Result<bool> {
    gauge_engine::init_unified_backends();
    let mut line = Vec::new();
    loop {
        line.clear();
        let read = (&mut input)
            .take(config.max_request_bytes as u64 + 1)
            .read_until(b'\n', &mut line)?;
        if read == 0 {
            return Ok(false);
        }
        if line.len() > config.max_request_bytes && line.last() != Some(&b'\n') {
            skip_buf_line(&mut input)?;
            let resp = too_large_envelope(config.max_request_bytes);
            write_json_line(&mut output, &resp)?;
            continue;
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let (response, close_connection, stop_server) =
            dispatch_line(router, &line, config, sessions.as_deref_mut());
        write_json_line(&mut output, &response)?;
        if close_connection {
            return Ok(stop_server);
        }
    }
}

/// Buffered reader/writer over a bidirectional `Read + Write` transport (Unix socket or Windows
/// named pipe) that requires no descriptor cloning.
struct BufferedRw<'a, S: Read + Write> {
    inner: &'a mut S,
    buf: Vec<u8>,
    pos: usize,
    filled: usize,
}

enum LineRead {
    Eof,
    Line,
    TooLarge,
}

impl<'a, S: Read + Write> BufferedRw<'a, S> {
    fn new(inner: &'a mut S) -> Self {
        Self {
            inner,
            buf: vec![0_u8; IO_CHUNK_BYTES],
            pos: 0,
            filled: 0,
        }
    }

    fn read_line_bounded(&mut self, max_bytes: usize, out: &mut Vec<u8>) -> io::Result<LineRead> {
        out.clear();
        let mut total = 0usize;
        let mut too_large = false;
        loop {
            if self.pos < self.filled {
                let avail = &self.buf[self.pos..self.filled];
                if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
                    let take = nl + 1;
                    total = total.saturating_add(take);
                    if !too_large && total <= max_bytes + 1 {
                        // Allow up to `max_bytes` payload plus the trailing `\n`.
                        let payload_len = if nl > 0 && avail[nl - 1] == b'\r' {
                            nl - 1
                        } else {
                            nl
                        };
                        if out.len() + payload_len > max_bytes {
                            too_large = true;
                        } else {
                            out.extend_from_slice(&avail[..take]);
                        }
                    } else {
                        too_large = true;
                    }
                    self.pos += take;
                    return Ok(if too_large {
                        LineRead::TooLarge
                    } else {
                        LineRead::Line
                    });
                }
                total = total.saturating_add(avail.len());
                if !too_large && total <= max_bytes {
                    out.extend_from_slice(avail);
                } else {
                    too_large = true;
                }
                self.pos = self.filled;
            }
            match self.inner.read(&mut self.buf) {
                Ok(0) => {
                    if total == 0 {
                        return Ok(LineRead::Eof);
                    }
                    return Ok(if too_large {
                        LineRead::TooLarge
                    } else {
                        LineRead::Line
                    });
                }
                Ok(n) => {
                    self.pos = 0;
                    self.filled = n;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
    }
}

fn serve_rw<S: Read + Write>(
    router: &GaugeMcpRouter,
    stream: &mut S,
    config: WorkerConfig,
) -> io::Result<bool> {
    gauge_engine::init_unified_backends();
    let mut sessions = ConnectionEnvSessions::default();
    let mut rw = BufferedRw::new(stream);
    let mut line = Vec::new();
    loop {
        match rw.read_line_bounded(config.max_request_bytes, &mut line)? {
            LineRead::Eof => return Ok(false),
            LineRead::TooLarge => {
                let resp = too_large_envelope(config.max_request_bytes);
                write_json_line(rw.inner, &resp)?;
                continue;
            }
            LineRead::Line => {}
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let (response, close_connection, stop_server) =
            dispatch_line(router, &line, config, Some(&mut sessions));
        write_json_line(rw.inner, &response)?;
        if close_connection {
            return Ok(stop_server);
        }
    }
}

fn skip_buf_line<R: BufRead>(input: &mut R) -> io::Result<()> {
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

fn write_json_line<W: Write>(output: &mut W, value: &Value) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(value).unwrap_or_else(|_| {
        b"{\"id\":null,\"ok\":false,\"error\":{\"code\":\"SERIALIZATION_FAILED\",\"message\":\"worker response could not be serialized\"}}".to_vec()
    });
    bytes.push(b'\n');
    output.write_all(&bytes)?;
    output.flush()
}

fn ok_envelope(id: Value, result: Value) -> Value {
    json!({"id": id, "ok": true, "result": result})
}

fn error_envelope(id: Value, code: &str, message: &str, details: Option<Value>) -> Value {
    let mut err = json!({"code": code, "message": message});
    if let Some(details) = details {
        err["details"] = details;
    }
    json!({"id": id, "ok": false, "error": err})
}

fn too_large_envelope(max_bytes: usize) -> Value {
    error_envelope(
        Value::Null,
        "REQUEST_TOO_LARGE",
        &format!("worker request exceeds maximum size of {max_bytes} bytes"),
        Some(json!({"maxBytes": max_bytes})),
    )
}

/// Dispatch one parsed NDJSON RPC request line against `router`.
///
/// Exposed publicly so the unified `gauge worker` CLI process can dispatch both legacy argv
/// envelopes and stateful NDJSON RPC envelopes inside the exact same process and cache space.
/// Returns `(response_json, close_this_connection, stop_entire_server)`.
pub fn dispatch_json_line(
    router: &GaugeMcpRouter,
    line: &[u8],
    config: WorkerConfig,
) -> (Value, bool, bool) {
    gauge_engine::init_unified_backends();
    dispatch_line(router, line, config, None)
}

/// Dispatch one parsed NDJSON request line.
/// Returns `(response_json, close_this_connection, stop_entire_server)`.
fn dispatch_line(
    router: &GaugeMcpRouter,
    line: &[u8],
    config: WorkerConfig,
    sessions: Option<&mut ConnectionEnvSessions>,
) -> (Value, bool, bool) {
    let request: Value = match serde_json::from_slice(line) {
        Ok(value) => value,
        Err(error) => {
            return (
                error_envelope(
                    Value::Null,
                    "INVALID_JSON",
                    &format!("invalid JSON request: {error}"),
                    None,
                ),
                false,
                false,
            );
        }
    };
    let Value::Object(mut obj) = request else {
        return (
            error_envelope(
                Value::Null,
                "INVALID_REQUEST",
                "worker request must be a JSON object",
                None,
            ),
            false,
            false,
        );
    };
    let id = obj.remove("id").unwrap_or(Value::Null);
    let Some(method) = obj.remove("method").and_then(|value| match value {
        Value::String(s) => Some(s),
        _ => None,
    }) else {
        return (
            error_envelope(
                id,
                "INVALID_REQUEST",
                "worker request requires string `method`",
                None,
            ),
            false,
            false,
        );
    };
    let params = match obj.remove("params") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(map)) => map,
        Some(_) => {
            return (
                error_envelope(
                    id,
                    "INVALID_ARGUMENTS",
                    "worker request `params` must be a JSON object",
                    None,
                ),
                false,
                false,
            );
        }
    };

    if method == "shutdown" {
        return if config.allow_shutdown {
            (ok_envelope(id, json!({"shutdown": true})), true, true)
        } else {
            (
                ok_envelope(id, json!({"shutdown": false, "managed": true})),
                true,
                false,
            )
        };
    }

    let id_for_panic = id.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle_method(router, &method, params, sessions)
    }));
    match result {
        Ok(Ok(value)) => (ok_envelope(id, value), false, false),
        Ok(Err(error)) => {
            let shape = error.shape();
            (
                error_envelope(id, shape.code.as_str(), &shape.message, shape.details),
                false,
                false,
            )
        }
        Err(_) => (
            error_envelope(
                id_for_panic,
                "INTERNAL_PANIC",
                "gauge worker panicked while handling request",
                None,
            ),
            false,
            false,
        ),
    }
}

fn handle_method(
    router: &GaugeMcpRouter,
    method: &str,
    params: Map<String, Value>,
    sessions: Option<&mut ConnectionEnvSessions>,
) -> Result<Value, McpError> {
    match method {
        "ping" => Ok(handle_ping(router)),
        "gauged" | "gauged.status" => Ok(handle_gauged(router, &params)),
        "observe" => handle_observe(router, params),
        "look" => handle_look(router, params),
        "tx" => handle_tx(router, params),
        "check" => handle_check(router, params, false),
        "frame" => handle_frame(router, params),
        "solve" => handle_solve(router, params),
        "preset" => handle_preset(router, params),
        "picture" => handle_picture(router, params),
        "index" => handle_index(router, params),
        "scene" => handle_scene(router, params),
        "audio" => handle_audio(router, params),
        "env.create" | "env.create_from_world" => {
            let res = if method == "env.create" {
                handle_env_create(params)?
            } else {
                world_rpc::handle_env_create_from_world(params)?
            };
            if let (Some(track), Some(env_id)) =
                (sessions, res.get("env_id").and_then(Value::as_str))
            {
                track.track_env(env_id.to_owned());
            }
            Ok(res)
        }
        "env.reset" => handle_env_reset(params),
        "env.step" => handle_env_step(params),
        "env.spatial_audio" => handle_env_spatial_audio(params),
        "env.foley_events" => handle_env_foley_events(params),
        "env.render_foley_wav" => handle_env_render_foley_wav(router, params),
        "env.real2sim" => handle_env_real2sim(params),
        "env.close" => {
            let closed_id = params
                .get("env_id")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let res = handle_env_close(params)?;
            if let (Some(track), Some(id)) = (sessions, closed_id.as_deref()) {
                track.untrack_env(id);
            }
            Ok(res)
        }
        "env.vec_create" | "env.vec_create_from_world" => {
            let res = if method == "env.vec_create" {
                handle_env_vec_create(params)?
            } else {
                world_rpc::handle_env_vec_create_from_world(params)?
            };
            if let (Some(track), Some(vec_id)) =
                (sessions, res.get("vec_id").and_then(Value::as_str))
            {
                track.track_vec(vec_id.to_owned());
            }
            Ok(res)
        }
        "env.vec_reset" => handle_env_vec_reset(params),
        "env.vec_step" => handle_env_vec_step(params),
        "env.vec_spatial_audio" => handle_env_vec_spatial_audio(params),
        "env.vec_shm_open" => handle_env_vec_shm_open(params),
        "env.vec_shm_step" => handle_env_vec_shm_step(params),
        "env.vec_shm_close" => handle_env_vec_shm_close(params),
        "env.vec_close" => {
            let closed_id = params
                .get("vec_id")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let res = handle_env_vec_close(params)?;
            if let (Some(track), Some(id)) = (sessions, closed_id.as_deref()) {
                track.untrack_vec(id);
            }
            Ok(res)
        }
        "world.optimize" => world_rpc::handle_world_optimize(router, params),
        "world.bake" => world_rpc::handle_world_bake(router, params),
        "world.export_dataset" => world_rpc::handle_world_export_dataset(router, params),
        "cli.exec" => {
            if let Some(handler) = CLI_EXEC_HANDLER.get() {
                Ok(handler(&Value::Object(params)))
            } else {
                Ok(json!({ "unsupported": true }))
            }
        }
        other => Err(McpError::new(
            McpCode::UnknownTool,
            format!(
                "unknown worker method `{other}`; supported: {}",
                CAPABILITIES.join(", ")
            ),
        )),
    }
}

fn handle_ping(router: &GaugeMcpRouter) -> Value {
    let dir = gauge_paths::canonicalize(router.directory())
        .unwrap_or_else(|_| router.directory().to_path_buf());
    let (qc_hits, qc_misses) = gauge_qc::qc_cache_stats();
    let (ws_hits, ws_misses) = gauge_compose::CompiledWorldsheet::cache_stats();
    let (pf_hits, pf_misses) = crate::harness::preview_frame_cache_stats();
    let (sf_hits, sf_misses) = crate::harness::source_frame_cache_stats();
    let oracles = gauge_engine::physics_accelerator_manifest();
    let optical = gauge_engine::optical_residual_manifest();
    json!({
        "pong": true,
        "pid": std::process::id(),
        "protocol": WORKER_PROTOCOL_VERSION,
        "dir": dir.to_string_lossy(),
        "version": env!("CARGO_PKG_VERSION"),
        "capabilities": CAPABILITIES,
        "oracles": oracles,
        "opticalOracles": optical,
        "cacheStats": {
            "qc": {"hits": qc_hits, "misses": qc_misses},
            "worldsheet": {"hits": ws_hits, "misses": ws_misses},
            "previewFrame": {"hits": pf_hits, "misses": pf_misses},
            "sourceFrame": {"hits": sf_hits, "misses": sf_misses},
        },
    })
}

fn handle_gauged(router: &GaugeMcpRouter, params: &Map<String, Value>) -> Value {
    let endpoint_str = match router.runtime().endpoint() {
        EndpointAddress::Unix { path } => path.to_string_lossy().into_owned(),
        EndpointAddress::WindowsNamedPipe { name } => name.clone(),
    };
    let dir = router.runtime().directory().to_string_lossy().into_owned();
    let ensure = params
        .get("ensure")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let snapshot = if ensure {
        router.runtime().get_state()
    } else {
        RuntimeClient::new(router.directory()).and_then(|client| client.get_state())
    };
    match snapshot {
        Ok(state) => {
            let pending = state
                .proposals
                .iter()
                .filter(|entry| entry.is_pending())
                .count();
            json!({
                "running": true,
                "endpoint": endpoint_str,
                "dir": dir,
                "revision": state.revision,
                "projectionStatus": state.projection_status,
                "pendingProposals": pending,
                "canUndo": state.can_undo,
                "canRedo": state.can_redo,
                "duration": state.duration,
            })
        }
        Err(error) => json!({
            "running": false,
            "endpoint": endpoint_str,
            "dir": dir,
            "error": {
                "code": error.code,
                "message": error.message,
            },
        }),
    }
}

fn take_bool_flag(params: &mut Map<String, Value>, names: &[&str], default: bool) -> bool {
    for name in names {
        if let Some(value) = params.remove(*name)
            && let Some(flag) = value.as_bool()
        {
            return flag;
        }
    }
    default
}

fn omit_images(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            fields.remove("imageBase64");
            fields.remove("audioBase64");
            for child in fields.values_mut() {
                omit_images(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                omit_images(item);
            }
        }
        _ => {}
    }
}

fn call_router_tool(
    router: &GaugeMcpRouter,
    tool: &str,
    arguments: Value,
    include_images: bool,
) -> Result<Value, McpError> {
    let mut result = router.answer(tool, arguments)?;
    if !include_images {
        omit_images(&mut result);
    }
    Ok(result)
}

fn handle_observe(
    router: &GaugeMcpRouter,
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let include_images = take_bool_flag(&mut params, &["includeImages", "include_images"], false);
    if !params.contains_key("op") {
        params.insert("op".into(), json!("state"));
    }
    let mut res = call_router_tool(router, "observe", Value::Object(params), include_images)?;
    if let Some(obj) = res.as_object_mut() {
        if !obj.contains_key("oracles") {
            obj.insert(
                "oracles".into(),
                serde_json::to_value(gauge_engine::physics_accelerator_manifest())
                    .unwrap_or(Value::Null),
            );
        }
        if !obj.contains_key("opticalOracles") {
            obj.insert(
                "opticalOracles".into(),
                serde_json::to_value(gauge_engine::optical_residual_manifest())
                    .unwrap_or(Value::Null),
            );
        }
    }
    Ok(res)
}

fn handle_look(router: &GaugeMcpRouter, mut params: Map<String, Value>) -> Result<Value, McpError> {
    let include_images = take_bool_flag(&mut params, &["includeImages", "include_images"], false);
    call_router_tool(router, "look", Value::Object(params), include_images)
}

fn handle_tx(router: &GaugeMcpRouter, mut params: Map<String, Value>) -> Result<Value, McpError> {
    let include_images = take_bool_flag(&mut params, &["includeImages", "include_images"], false);
    let mode = params
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("apply")
        .to_owned();
    if mode == "check" || mode == "validate" {
        let has_ops = params
            .get("ops")
            .and_then(Value::as_array)
            .is_some_and(|ops| !ops.is_empty());
        let has_doc_target = params.contains_key("document") || params.contains_key("path");
        if has_ops && !has_doc_target {
            let base_revision = params
                .get("baseRevision")
                .or_else(|| params.get("base_revision"))
                .and_then(Value::as_u64);
            let proposal = params
                .get("proposal")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let ops = params.remove("ops").unwrap_or_else(|| json!([]));
            let attachments = params.remove("attachments");
            return router.validate_tx_ops(base_revision, proposal.as_deref(), ops, attachments);
        }
        return handle_check(router, params, mode == "validate");
    }
    let mut result = router.tx_with_preview(Value::Object(params), include_images)?;
    if !include_images {
        omit_images(&mut result);
    }
    Ok(result)
}

fn handle_check(
    router: &GaugeMcpRouter,
    params: Map<String, Value>,
    default_qc: bool,
) -> Result<Value, McpError> {
    let apply_fixes = params.get("fix").and_then(Value::as_bool).unwrap_or(false);
    let view = params.get("view").and_then(Value::as_bool).unwrap_or(false);
    let view_fps = params
        .get("viewFps")
        .or_else(|| params.get("view_fps"))
        .and_then(Value::as_f64);
    let run_qc = params
        .get("qc")
        .and_then(Value::as_bool)
        .unwrap_or(default_qc);
    let inline_doc = params
        .get("document")
        .and_then(Value::as_str)
        .map(str::to_owned);

    if apply_fixes {
        if inline_doc.is_some() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`fix: true` writes the document back, and an inline `document` has no file",
            ));
        }
        if router.author().kind != AuthorKind::Person {
            return Err(McpError::new(
                McpCode::Permissions,
                "`check` with `fix: true` writes the document directly; an agent proposes changes with `tx`",
            ));
        }
    }

    let path = match params.get("path").and_then(Value::as_str) {
        Some(raw) if !raw.is_empty() => {
            let candidate = Path::new(raw);
            let joined = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else {
                router.directory().join(candidate)
            };
            let resolved = if joined.is_dir() {
                joined.join("project.gauge")
            } else {
                joined
            };
            std::path::absolute(&resolved).unwrap_or(resolved)
        }
        _ => {
            let default_path = router.directory().join("project.gauge");
            std::path::absolute(&default_path).unwrap_or(default_path)
        }
    };

    let mut current_text = match inline_doc {
        Some(text) => text,
        None => {
            if !path.is_file() {
                return Err(McpError::new(
                    McpCode::UnreadableFile,
                    format!("no .gauge document at {}", path.display()),
                ));
            }
            fs::read_to_string(&path).map_err(|error| {
                McpError::new(
                    McpCode::UnreadableFile,
                    format!("reading {}: {error}", path.display()),
                )
            })?
        }
    };

    let folder = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| router.directory());
    let catalog = router.catalog();

    let mut applied_scripts: Vec<String> = Vec::new();
    let mut failed_fixes: Vec<Value> = Vec::new();

    if apply_fixes
        && let Ok((proj, errors, warnings)) =
            gauge_lang::parse_document_relaxed(&current_text, &catalog)
    {
        let mut all_diags = errors;
        all_diags.extend(warnings);
        let fixes = extract_suggested_scripts(&all_diags);
        if !fixes.is_empty() {
            let mut working = proj;
            let mut changed = false;
            for fix in &fixes {
                let Some(script) = fix.get("script").and_then(Value::as_str) else {
                    continue;
                };
                match gauge_lang::apply_script(&working, &catalog, script) {
                    Ok(applied) => {
                        working = applied.project;
                        applied_scripts.push(script.to_owned());
                        changed = true;
                    }
                    Err(diags) => {
                        failed_fixes.push(json!({
                            "script": script,
                            "errors": diags.iter().map(ToString::to_string).collect::<Vec<_>>(),
                        }));
                    }
                }
            }
            if changed {
                let updated = gauge_lang::print_document(
                    &working,
                    &catalog,
                    gauge_lang::PrintOptions::default(),
                );
                fs::write(&path, &updated).map_err(|error| {
                    McpError::new(
                        McpCode::HandlerFailed,
                        format!("writing {}: {error}", path.display()),
                    )
                })?;
                current_text = updated;
            }
        }
    }

    match gauge_lang::parse_document(&current_text, &catalog) {
        Ok(mut parsed) => {
            let kernel_errors = gauge_engine::compose::validate_kernels(&parsed.project);
            if !kernel_errors.is_empty() {
                let formatted: Vec<Value> = kernel_errors
                    .iter()
                    .map(|err| {
                        json!({
                            "code": "kernel.compile",
                            "sequence": err.sequence,
                            "entity": err.entity,
                            "line": Value::Null,
                            "column": Value::Null,
                            "message": err.message,
                        })
                    })
                    .collect();
                let mut out = json!({
                    "ok": false,
                    "path": path,
                    "errors": formatted,
                    "fixes": extract_suggested_scripts(&parsed.warnings),
                    "applied_fixes": applied_scripts,
                });
                if !failed_fixes.is_empty() {
                    out["failed_fixes"] = json!(failed_fixes);
                }
                if view {
                    out["view"] = document_view_in(
                        &parsed.project,
                        &catalog,
                        &current_text,
                        view_fps,
                        folder,
                    );
                }
                return Ok(out);
            }
            let fixes = extract_suggested_scripts(&parsed.warnings);
            let read = view.then(|| {
                document_view_in(&parsed.project, &catalog, &current_text, view_fps, folder)
            });
            parsed.project.resolve_paths(&catalog, folder);
            let missing_media: Vec<Value> = parsed
                .project
                .media
                .iter()
                .filter(|media| media.steps.is_empty() && !Path::new(&media.path).is_file())
                .map(|media| json!({ "id": media.id.as_str(), "path": media.path }))
                .collect();
            let sequences: Vec<Value> = parsed
                .project
                .sequences
                .iter()
                .map(|seq| {
                    let clips: usize = seq.tracks.iter().map(|t| t.clips.len()).sum();
                    let (domains, sensors, lights, cuts, overlays) =
                        seq.world.as_ref().map_or((0, 0, 0, 0, 0), |w| {
                            let phys = w.physics.as_deref();
                            let out = w.output.as_deref();
                            (
                                phys.map_or(0, |p| p.domains.len()),
                                phys.map_or(0, |p| p.sensors.len()),
                                phys.map_or(0, |p| p.lights.len()),
                                out.map_or(0, |o| o.cuts.len()),
                                out.map_or(0, |o| o.overlays.len()),
                            )
                        });
                    json!({
                        "id": seq.id.as_str(),
                        "name": seq.name,
                        "size": format!("{}x{}", seq.width, seq.height),
                        "rate": seq.rate.fps(),
                        "duration_s": (seq.duration().seconds() * 1000.0).round() / 1000.0,
                        "tracks": seq.tracks.len(),
                        "clips": clips,
                        "markers": seq.markers.len(),
                        "world": {
                            "domains": domains,
                            "sensors": sensors,
                            "lights": lights,
                            "cuts": cuts,
                            "overlays": overlays,
                        },
                    })
                })
                .collect();
            let mut warnings: Vec<String> =
                parsed.warnings.iter().map(ToString::to_string).collect();
            warnings.extend(gauge_engine::render::still::missing_glyph_warnings(
                &parsed.project,
            ));
            warnings.extend(
                gauge_engine::compose::kernel_scene_warnings(&parsed.project)
                    .into_iter()
                    .map(|warning| warning.message),
            );
            let mut out = json!({
                "ok": true,
                "path": path,
                "project": parsed.project.name,
                "media": parsed.project.media.len(),
                "missing_media": missing_media,
                "sequences": sequences,
                "warnings": warnings,
                "fixes": fixes,
                "applied_fixes": applied_scripts,
            });
            if !failed_fixes.is_empty() {
                out["failed_fixes"] = json!(failed_fixes);
            }
            if let Some(read) = read {
                out["view"] = read;
            }
            if run_qc {
                let qc_report = gauge_qc::check_with_catalog(&parsed.project, &catalog, folder);
                out["valid"] = json!(qc_report.valid);
                out["check"] = serde_json::to_value(&qc_report).unwrap_or(Value::Null);
            }
            Ok(out)
        }
        Err(errors) => {
            let fixes = extract_suggested_scripts(&errors);
            let formatted: Vec<Value> = errors
                .iter()
                .map(|diag| {
                    json!({
                        "code": diag.code,
                        "entity": diag.entity.as_ref().map(gauge_model::Id::as_str),
                        "line": diag.span.map(|span| span.line),
                        "column": diag.span.map(|span| span.column),
                        "message": diag.message,
                    })
                })
                .collect();
            let mut out = json!({
                "ok": false,
                "path": path,
                "errors": formatted,
                "fixes": fixes,
                "applied_fixes": applied_scripts,
            });
            if !failed_fixes.is_empty() {
                out["failed_fixes"] = json!(failed_fixes);
            }
            if view
                && let Ok((project, _)) =
                    gauge_lang::parse_document_as_far_as_read(&current_text, &catalog)
            {
                out["view"] = document_view_in(&project, &catalog, &current_text, view_fps, folder);
            }
            Ok(out)
        }
    }
}

/// [`document_view`] annotated with each sequence's 4D `world` block, legacy anchor lifting, and
/// non-foreground clip `role`s — matching `gauge check --view`.
fn document_view_in(
    project: &gauge_model::Project,
    catalog: &Catalog,
    text: &str,
    pose_fps: Option<f64>,
    folder: &Path,
) -> Value {
    use gauge_lang::legacy::{is_anchor_id, world_json, Lifted};
    let mut view = document_view(project, catalog, text, pose_fps);
    let has_anchor = project
        .sequences
        .iter()
        .flat_map(|sequence| &sequence.tracks)
        .flat_map(|track| &track.clips)
        .any(|clip| is_anchor_id(clip.id.as_str()));
    let mut lifted = None;
    let mut did = Vec::new();
    if has_anchor {
        let mut copy = project.clone();
        did = gauge_engine::analysis::world_sheet::lift_world_anchors(&mut copy, folder);
        lifted = Some(copy);
    }
    let worlds = lifted.as_ref().unwrap_or(project);
    let Some(said) = view.get_mut("sequences").and_then(Value::as_array_mut) else {
        return view;
    };
    for (index, said) in said.iter_mut().enumerate() {
        let Some(sequence) = project.sequences.get(index) else {
            continue;
        };
        said["world"] = worlds.sequences[index]
            .world
            .as_ref()
            .map_or(Value::Null, world_json);
        let anchor = match did.get(index) {
            Some(Lifted::Lifted { clip, file }) => {
                Some(json!({"clip": clip.as_str(), "file": file, "read": "lifted"}))
            }
            Some(Lifted::Missing { clip, file }) => {
                Some(json!({"clip": clip.as_str(), "file": file, "read": "missing"}))
            }
            Some(Lifted::Unread { clip, file, why }) => {
                Some(json!({"clip": clip.as_str(), "file": file, "read": "unread", "why": why}))
            }
            Some(Lifted::Nothing) | None => None,
        };
        if let Some(anchor) = anchor {
            said["legacyAnchor"] = anchor;
        }
        let roles: HashMap<&str, &str> = sequence
            .tracks
            .iter()
            .flat_map(|track| &track.clips)
            .filter(|clip| clip.role != gauge_model::EntityRole::Foreground)
            .map(|clip| (clip.id.as_str(), clip.role.id()))
            .collect();
        if roles.is_empty() {
            continue;
        }
        for clip in said
            .get_mut("tracks")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
            .filter_map(|track| track.get_mut("clips")?.as_array_mut())
            .flatten()
        {
            let role = clip
                .get("id")
                .and_then(Value::as_str)
                .and_then(|id| roles.get(id));
            if let Some(role) = role {
                clip["role"] = json!(role);
            }
        }
    }
    view
}

fn handle_frame(router: &GaugeMcpRouter, params: Map<String, Value>) -> Result<Value, McpError> {
    let out_raw = params
        .get("out")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`frame` requires a non-empty `out` PNG path",
            )
        })?;
    let out_path = resolve_write_path(router, out_raw, "out")?;

    let doc_path = match params
        .get("project")
        .or_else(|| params.get("path"))
        .and_then(Value::as_str)
    {
        Some(raw) if !raw.is_empty() => {
            let candidate = Path::new(raw);
            let joined = if candidate.is_absolute() {
                candidate.to_path_buf()
            } else {
                router.directory().join(candidate)
            };
            if joined.is_dir() {
                joined.join("project.gauge")
            } else {
                joined
            }
        }
        _ => router.directory().join("project.gauge"),
    };
    let doc_path = std::path::absolute(&doc_path).unwrap_or(doc_path);
    if !doc_path.is_file() {
        return Err(McpError::new(
            McpCode::UnreadableFile,
            format!("no .gauge document at {}", doc_path.display()),
        ));
    }
    let pass_str = params
        .get("pass")
        .or_else(|| params.get("passKind"))
        .and_then(Value::as_str)
        .unwrap_or("picture");
    let pass = parse_pass(pass_str)
        .map_err(|error| McpError::new(McpCode::InvalidArguments, error.to_string()))?;
    let at = params
        .get("at")
        .and_then(Value::as_str)
        .unwrap_or("0f")
        .to_owned();
    let sequence = params
        .get("sequence")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let scale = params.get("scale").and_then(Value::as_f64).unwrap_or(1.0);
    let captions = params
        .get("captions")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let frames = params
        .get("frames")
        .and_then(Value::as_u64)
        .map(|n| n as u32)
        .unwrap_or(1);
    let sheet = params
        .get("sheet")
        .and_then(Value::as_u64)
        .map(|n| n as u32);
    let gpu = params.get("gpu").and_then(Value::as_bool).unwrap_or(false);
    let matte: Vec<String> = match params.get("matte") {
        Some(Value::String(one)) => vec![one.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect(),
        _ => Vec::new(),
    };
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| {
            McpError::new(
                McpCode::HandlerFailed,
                format!("creating {}: {error}", parent.display()),
            )
        })?;
    }
    let (project, catalog, _) = load_project_document_with_catalog(&doc_path)
        .map_err(|error| McpError::new(McpCode::InvalidProject, error.to_string()))?;
    let report = render_frame_png_with_catalog(
        &project,
        &catalog,
        &FrameOptions {
            sequence,
            at,
            scale,
            captions,
            frames,
            sheet,
            pass,
            matte,
            gpu,
            out: out_path,
            ..FrameOptions::default()
        },
    )
    .map_err(|error| McpError::new(McpCode::RenderFailed, error.to_string()))?;
    serde_json::to_value(&report)
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))
}

/// Resolve an output file path, enforcing [`crate::check_output`] when acting on behalf of an
/// agent (matching `apps/gauge/src/acting.rs`).
fn resolve_write_path(
    router: &GaugeMcpRouter,
    raw: &str,
    field: &str,
) -> Result<PathBuf, McpError> {
    let candidate = Path::new(raw);
    let abs = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        router.directory().join(candidate)
    };
    let abs = std::path::absolute(&abs).unwrap_or(abs);
    if router.author().kind != AuthorKind::Person {
        let project_root = gauge_paths::canonicalize(router.directory())
            .unwrap_or_else(|_| router.directory().to_path_buf());
        let rel = if let Ok(stripped) = abs.strip_prefix(&project_root) {
            stripped.to_string_lossy().replace('\\', "/")
        } else if let Ok(stripped) = abs.strip_prefix(router.directory()) {
            stripped.to_string_lossy().replace('\\', "/")
        } else {
            return Err(McpError::new(
                McpCode::Permissions,
                format!(
                    "`{field}` cannot be written outside the project ({}) while acting as an agent",
                    abs.display()
                ),
            ));
        };
        return crate::check_output(router.directory(), &rel)
            .map_err(|message| McpError::new(McpCode::Permissions, message));
    }
    Ok(abs)
}

fn handle_solve(
    router: &GaugeMcpRouter,
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let include_images = take_bool_flag(&mut params, &["includeImages", "include_images"], false);
    let raw = take_bool_flag(&mut params, &["raw"], false);
    let op = params
        .remove("op")
        .or_else(|| params.remove("solver"))
        .and_then(|v| v.as_str().map(str::to_owned));

    if let Some(op_name) = op.as_deref() {
        match op_name {
            "camera-track" | "track-camera" | "trackCamera" if params.contains_key("video") => {
                return handle_standalone_camera_track(router, &params);
            }
            "segment-layers" | "segment" => {
                return handle_standalone_segment(router, &params);
            }
            "world-sheet" | "worldSheet" => {
                return handle_standalone_world_sheet(router, &params);
            }
            _ => {}
        }

        let payload = build_solver_payload(op_name, params)?;
        let tool = if raw { "look" } else { "solve" };
        return call_router_tool(router, tool, Value::Object(payload), include_images);
    }

    let tool = if raw { "look" } else { "solve" };
    call_router_tool(router, tool, Value::Object(params), include_images)
}

const SOLVE_CONTEXT_KEYS: &[&str] = &["media", "at", "from", "to", "width", "sequence", "proposal"];

fn build_solver_payload(
    op_name: &str,
    mut params: Map<String, Value>,
) -> Result<Map<String, Value>, McpError> {
    let mut payload = Map::new();
    for key in SOLVE_CONTEXT_KEYS {
        if let Some(value) = params.remove(*key) {
            payload.insert((*key).to_owned(), value);
        }
    }
    match op_name {
        "camera-track" | "track-camera" | "trackCamera" => {
            let spec = params
                .remove("trackCamera")
                .unwrap_or(Value::Object(params));
            payload.insert("trackCamera".into(), spec);
        }
        "fit-scene" | "fitScene" => {
            let spec = params.remove("fitScene").unwrap_or(Value::Object(params));
            payload.insert("proxy".into(), json!({"fitScene": spec}));
        }
        "match-grade" | "matchGrade" => {
            let spec = params.remove("matchGrade").unwrap_or(Value::Object(params));
            payload.insert("matchGrade".into(), spec);
        }
        "match-sensor" | "matchSensor" => {
            let spec = params
                .remove("matchSensor")
                .unwrap_or(Value::Object(params));
            payload.insert("matchSensor".into(), spec);
        }
        "direct" => {
            let spec = params.remove("direct").unwrap_or(Value::Object(params));
            payload.insert("direct".into(), spec);
        }
        "proxy" => {
            let spec = params.remove("proxy").unwrap_or(Value::Object(params));
            payload.insert("proxy".into(), spec);
        }
        "fit" | "track" | "sync" | "mesh" | "signal" => {
            let spec = params.remove(op_name).unwrap_or(Value::Object(params));
            payload.insert(op_name.to_owned(), spec);
        }
        other => {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "unknown `solve` op `{other}`: expected camera-track, fit-scene, match-grade, \
                     match-sensor, direct, proxy, fit, track, sync, mesh, signal, segment-layers, or world-sheet"
                ),
            ));
        }
    }
    Ok(payload)
}

fn handle_standalone_camera_track(
    router: &GaugeMcpRouter,
    params: &Map<String, Value>,
) -> Result<Value, McpError> {
    let video_str = params
        .get("video")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`solve` `camera-track` requires `video` path",
            )
        })?;
    let video = Path::new(video_str);
    let resolved = if video.is_absolute() {
        video.to_path_buf()
    } else {
        let under_dir = router.directory().join(video);
        if under_dir.is_file() || !video.is_file() {
            under_dir
        } else {
            video.to_path_buf()
        }
    };
    let resolved = std::path::absolute(&resolved).unwrap_or(resolved);
    let split_cuts = params
        .get("splitCuts")
        .or_else(|| params.get("split_cuts"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let max_frames = params
        .get("maxFrames")
        .or_else(|| params.get("max_frames"))
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let fov = params.get("fov").and_then(Value::as_f64);
    if let Some(deg) = fov
        && (!deg.is_finite() || !(1.0..=170.0).contains(&deg))
    {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("`fov` must be between 1 and 170 degrees, got {deg}"),
        ));
    }
    let aspect = match params.get("frameSize").or_else(|| params.get("frame_size")) {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => {
            let (w, h) = parse_wxh(raw)?;
            Some(f64::from(w) / f64::from(h))
        }
        Some(Value::Array(pair)) if pair.len() == 2 => {
            let w = pair[0].as_u64().unwrap_or(0) as u32;
            let h = pair[1].as_u64().unwrap_or(0) as u32;
            if w == 0 || h == 0 {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`frameSize` dimensions must be positive",
                ));
            }
            Some(f64::from(w) / f64::from(h))
        }
        Some(_) => {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`frameSize` must be `WIDTHxHEIGHT` or `[width, height]`",
            ));
        }
    };
    let sample_at: Option<Vec<f64>> =
        match params.get("sampleAt").or_else(|| params.get("sample_at")) {
            None | Some(Value::Null) => None,
            Some(Value::Array(items)) => {
                let mut times = Vec::with_capacity(items.len());
                for item in items {
                    let Some(t) = item.as_f64().filter(|t| t.is_finite()) else {
                        return Err(McpError::new(
                            McpCode::InvalidArguments,
                            "`sampleAt` entries must be finite numbers",
                        ));
                    };
                    times.push(t);
                }
                Some(times)
            }
            Some(Value::String(asked)) => {
                let listed = match asked.strip_prefix('@') {
                    Some(file) => fs::read_to_string(file).map_err(|error| {
                        McpError::new(McpCode::UnreadableFile, format!("reading {file}: {error}"))
                    })?,
                    None => asked.clone(),
                };
                let times: Option<Vec<f64>> = listed
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|word| !word.is_empty())
                    .map(|word| word.parse::<f64>().ok().filter(|t| t.is_finite()))
                    .collect();
                Some(times.ok_or_else(|| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        "`sampleAt` must be finite times in seconds",
                    )
                })?)
            }
            Some(_) => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "`sampleAt` must be an array of seconds or comma-separated string",
                ));
            }
        };
    let result = gauge_engine::analysis::camera_track::track_video_file_cameras(
        &resolved, split_cuts, max_frames, fov,
    )
    .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
    let mut said = serde_json::to_value(&result)
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
    if let (Some(times), Some(aspect)) = (&sample_at, aspect) {
        said["sampled"] = serde_json::to_value(gauge_engine::analysis::world_frames::sample_track(
            &result, times, aspect,
        ))
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
    }
    Ok(said)
}

fn parse_wxh(raw: &str) -> Result<(u32, u32), McpError> {
    let trimmed = raw.trim();
    let Some((w_s, h_s)) = trimmed.split_once('x').or_else(|| trimmed.split_once('X')) else {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("invalid frame size `{raw}`: expected <W>x<H>"),
        ));
    };
    let w: u32 = w_s.trim().parse().map_err(|_| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("invalid width in `{raw}`"),
        )
    })?;
    let h: u32 = h_s.trim().parse().map_err(|_| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("invalid height in `{raw}`"),
        )
    })?;
    if w == 0 || h == 0 {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("frame size dimensions must be positive, got `{raw}`"),
        ));
    }
    Ok((w, h))
}

fn handle_standalone_segment(
    router: &GaugeMcpRouter,
    params: &Map<String, Value>,
) -> Result<Value, McpError> {
    let video_str = params
        .get("video")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`solve` `segment-layers` requires `video` path",
            )
        })?;
    let video = Path::new(video_str);
    let video_path =
        if video.is_relative() && !router.directory().join(video).is_file() && video.is_file() {
            std::path::absolute(video).unwrap_or_else(|_| video.to_path_buf())
        } else {
            video.to_path_buf()
        };
    let base_dir = std::path::absolute(router.directory())
        .unwrap_or_else(|_| router.directory().to_path_buf());
    let out_dir = match params
        .get("outDir")
        .or_else(|| params.get("out_dir"))
        .and_then(Value::as_str)
    {
        Some(raw) if !raw.is_empty() => Some(resolve_write_path(router, raw, "outDir")?),
        _ => None,
    };
    let spec = gauge_engine::analysis::world_segment::WorldSegmentSpec {
        video_path,
        max_frames: params
            .get("maxFrames")
            .or_else(|| params.get("max_frames"))
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(12),
        max_layers: params
            .get("maxLayers")
            .or_else(|| params.get("max_layers"))
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(3),
        work_width: params
            .get("workWidth")
            .or_else(|| params.get("work_width"))
            .and_then(Value::as_u64)
            .map(|n| n as u32)
            .unwrap_or(384),
        from: params
            .get("from")
            .or_else(|| params.get("fromSecs"))
            .or_else(|| params.get("from_secs"))
            .and_then(Value::as_f64),
        to: params
            .get("to")
            .or_else(|| params.get("toSecs"))
            .or_else(|| params.get("to_secs"))
            .and_then(Value::as_f64),
        frame_rate: params
            .get("frameRate")
            .or_else(|| params.get("frame_rate"))
            .and_then(Value::as_f64),
        out_dir,
        png: params.get("png").and_then(Value::as_bool).unwrap_or(false),
    };
    let report = gauge_engine::analysis::world_segment::segment_video_layers(&spec, &base_dir)
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
    serde_json::to_value(&report)
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))
}

fn handle_standalone_world_sheet(
    router: &GaugeMcpRouter,
    params: &Map<String, Value>,
) -> Result<Value, McpError> {
    let world_raw = params
        .get("world")
        .or_else(|| params.get("path"))
        .and_then(Value::as_str)
        .unwrap_or(".");
    let world = Path::new(world_raw);
    let resolved = if world.is_absolute() {
        world.to_path_buf()
    } else {
        router.directory().join(world)
    };
    let sheet = gauge_engine::analysis::world_sheet::sheet_at(&resolved)
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
    serde_json::to_value(&sheet)
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))
}

fn handle_preset(
    router: &GaugeMcpRouter,
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let include_images = take_bool_flag(&mut params, &["includeImages", "include_images"], false);
    let op = params
        .remove("op")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`preset` requires `op`: `list`, `show`, `save`, or `apply`",
            )
        })?;
    match op.as_str() {
        "list" => call_router_tool(router, "look", json!({"presets": true}), include_images),
        "show" | "inspect" => {
            let file = params
                .get("file")
                .or_else(|| params.get("preset"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        "`preset` `show` requires `file` (or `preset`)",
                    )
                })?;
            call_router_tool(router, "look", json!({"preset": file}), include_images)
        }
        "save" => {
            let file = params
                .get("file")
                .or_else(|| params.get("savePreset"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    McpError::new(McpCode::InvalidArguments, "`preset` `save` requires `file`")
                })?;
            let mut args = json!({"savePreset": file});
            if let Some(name) = params.get("name").and_then(Value::as_str) {
                args["name"] = json!(name);
            }
            if let Some(sequence) = params.get("sequence").and_then(Value::as_str) {
                args["sequence"] = json!(sequence);
            }
            call_router_tool(router, "edit", args, include_images)
        }
        "apply" => {
            let file = params
                .get("file")
                .or_else(|| params.get("preset"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        "`preset` `apply` requires `file` (or `preset`)",
                    )
                })?
                .to_owned();
            // When `baseRevision` or `mode` is specified, execute via atomic `tx` `apply-preset`.
            if params.contains_key("baseRevision")
                || params.contains_key("base_revision")
                || params.contains_key("mode")
            {
                let base_revision = match params
                    .get("baseRevision")
                    .or_else(|| params.get("base_revision"))
                    .and_then(Value::as_u64)
                {
                    Some(rev) => rev,
                    None => router.runtime().get_state()?.revision,
                };
                let mode = params
                    .get("mode")
                    .and_then(Value::as_str)
                    .unwrap_or("apply");
                let mut tx_op = json!({"op": "apply-preset", "preset": file});
                for key in ["bindings", "texts", "params", "sequence"] {
                    if let Some(val) = params.get(key)
                        && !val.is_null()
                    {
                        tx_op[key] = val.clone();
                    }
                }
                let envelope = json!({
                    "baseRevision": base_revision,
                    "mode": mode,
                    "ops": [tx_op],
                });
                return call_router_tool(router, "tx", envelope, include_images);
            }
            let mut args = json!({"preset": file});
            for key in ["bindings", "texts", "params", "sequence"] {
                if let Some(val) = params.get(key)
                    && !val.is_null()
                {
                    args[key] = val.clone();
                }
            }
            call_router_tool(router, "edit", args, include_images)
        }
        other => Err(McpError::new(
            McpCode::InvalidArguments,
            format!("unknown `preset` op `{other}`: `list`, `show`, `save`, or `apply`"),
        )),
    }
}

/// Resolve `path` to its real on-disk location (canonicalizing the deepest existing ancestor so
/// symlinks cannot escape), rejecting `..` traversal, symlinks, broken links, and hard links.
fn real_worker_write_place(path: &Path, field: &str) -> Result<PathBuf, McpError> {
    let refused = |why: String| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("`{field}` cannot write `{}`: {why}", path.display()),
        )
    };
    if path.to_str().is_none() {
        return Err(refused("path is not valid UTF-8".to_owned()));
    }
    if path
        .components()
        .any(|c| c == std::path::Component::ParentDir)
    {
        return Err(refused("path climbs out of a folder with `..`".to_owned()));
    }
    let abs = std::path::absolute(path).map_err(|e| refused(e.to_string()))?;
    if let Ok(meta) = fs::symlink_metadata(&abs) {
        if meta.file_type().is_symlink() {
            return Err(refused("target is a symbolic link".to_owned()));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.file_type().is_file() && meta.nlink() > 1 {
                return Err(refused("target is a hard link".to_owned()));
            }
        }
    }
    let mut there = abs.clone();
    let mut rest = Vec::new();
    let real_there = loop {
        if let Ok(real) = gauge_paths::canonicalize(&there) {
            break real;
        }
        if fs::symlink_metadata(&there).is_ok() {
            return Err(refused(format!(
                "path traverses a dangling symbolic link `{}`",
                there.display()
            )));
        }
        match (there.file_name(), there.parent()) {
            (Some(part), Some(up)) => {
                rest.push(part.to_owned());
                there = up.to_path_buf();
            }
            _ => return Err(refused("cannot resolve parent directory".to_owned())),
        }
    };
    let mut real = real_there;
    for part in rest.iter().rev() {
        real.push(part);
    }
    Ok(real)
}

/// Unified write-target sandbox for worker `picture`, `scene`, and `audio` RPCs.
///
/// Regardless of `baseDir`, any resolved output path that lands inside the router's project folder
/// (or any ancestor directory containing a `project.gauge`) must pass [`crate::harness::safe_project_output`]
/// so `project.gauge`, `.gauge/` internals outside `.gauge/cache/`, and source media can never be overwritten.
fn check_worker_write_paths(
    router: &GaugeMcpRouter,
    field: &str,
    outputs: &[PathBuf],
) -> Result<(), McpError> {
    if outputs.is_empty() {
        return Ok(());
    }
    let real_router_proj = gauge_paths::canonicalize(router.directory()).ok();
    let acting_as_agent = std::env::var_os(crate::ACTING_AS).is_some();
    for out_path in outputs {
        let real = real_worker_write_place(out_path, field)?;
        let mut projects: Vec<PathBuf> = real
            .ancestors()
            .filter(|dir| dir.join("project.gauge").is_file())
            .map(Path::to_path_buf)
            .collect();
        if let Some(ref proj) = real_router_proj
            && (proj.join("project.gauge").is_file() || acting_as_agent)
            && real.starts_with(proj)
            && !projects.iter().any(|p| p == proj)
        {
            projects.push(proj.clone());
        }
        for proj in projects {
            if let Ok(rel) = real.strip_prefix(&proj) {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                crate::harness::safe_project_output(&proj, field, &rel_str)?;
            }
        }
    }
    Ok(())
}

/// Run a `PictureSpec` (`mask`, `resize`, or `crop`) in-process without spawning `gauge picture`.
fn handle_picture(router: &GaugeMcpRouter, params: Map<String, Value>) -> Result<Value, McpError> {
    let spec_val = params.get("spec").ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            "`picture` requires `spec` object",
        )
    })?;
    let base_dir_str = params
        .get("baseDir")
        .or_else(|| params.get("base_dir"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`picture` requires non-empty `baseDir`",
            )
        })?;
    let base_dir = PathBuf::from(base_dir_str);
    if !base_dir.is_dir() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("`picture` `baseDir` is not a directory: {base_dir_str}"),
        ));
    }
    let parsed: gauge_engine::analysis::picture::PictureSpec =
        serde_json::from_value(spec_val.clone()).map_err(|error| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("parsing PictureSpec JSON: {error}"),
            )
        })?;
    let outputs = parsed.output_paths(&base_dir);
    check_worker_write_paths(router, "picture.out", &outputs)?;
    let report = gauge_engine::analysis::picture::run_picture_spec(&parsed, &base_dir)
        .map_err(crate::engine_error)?;
    serde_json::to_value(&report)
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))
}

/// Read a media file's index (beats, onsets, cuts, pauses, tempo, optional white flashes)
/// in-process without spawning `gauge index`.
fn handle_index(router: &GaugeMcpRouter, params: Map<String, Value>) -> Result<Value, McpError> {
    const MOST_FRAMES_A_SECOND: f64 = 1000.0;
    let raw_path = params
        .get("path")
        .or_else(|| params.get("media"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| McpError::new(McpCode::InvalidArguments, "`index` requires `path`"))?;
    let path = {
        let candidate = Path::new(raw_path);
        if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            router.directory().join(candidate)
        }
    };
    if !path.is_file() {
        return Err(McpError::new(
            McpCode::UnknownFile,
            format!("{} is no file", path.display()),
        ));
    }
    let flash_luma = params
        .get("flashLuma")
        .or_else(|| params.get("flash_luma"))
        .and_then(Value::as_f64);
    if flash_luma.is_some_and(|luma| !(0.0..=255.0).contains(&luma)) {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "`flashLuma` must be between 0 and 255",
        ));
    }
    let cache = gauge_engine::media::derivatives::DerivativeCache::new(router.directory());
    let probe = gauge_engine::info(&path.to_string_lossy()).map_err(crate::engine_error)?;
    let index =
        gauge_engine::media_index(&path, &cache, &router.cancel).map_err(crate::engine_error)?;
    let mut said = serde_json::to_value(&index)
        .map_err(|error| McpError::new(McpCode::HandlerFailed, error.to_string()))?;
    for list in ["beats", "kicks", "snares"] {
        if said.get(list).is_none() {
            said[list] = json!([]);
        }
    }
    let canonical = gauge_paths::canonicalize(&path).unwrap_or(path.clone());
    said["media"] = json!(canonical);
    said["duration"] = json!(probe.duration);
    let rate = probe
        .fps
        .filter(|rate| probe.width.is_some() && *rate > 0.0 && *rate <= MOST_FRAMES_A_SECOND);
    said["rate"] = json!(rate);
    if let Some(luma) = flash_luma {
        said["flashes"] = match rate {
            Some(rate) => {
                json!(gauge_engine::bright_frames(&path, rate, luma).map_err(crate::engine_error)?)
            }
            None => json!([]),
        };
    }
    Ok(said)
}

const MAX_ACTIVE_ENV_SESSIONS: usize = 256;

fn env_sessions() -> &'static Mutex<HashMap<String, gauge_engine::world::env::SimEnv>> {
    static SESSIONS: OnceLock<Mutex<HashMap<String, gauge_engine::world::env::SimEnv>>> =
        OnceLock::new();
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn next_env_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("env_{n}")
}

fn handle_scene(
    router: &GaugeMcpRouter,
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let base_dir = params
        .remove("baseDir")
        .or_else(|| params.remove("base_dir"))
        .and_then(|v| v.as_str().map(PathBuf::from))
        .unwrap_or_else(|| router.directory().to_path_buf());
    let request = params.remove("request");
    let spec_val = request.unwrap_or(Value::Object(params));
    let parsed: gauge_engine::analysis::scene_glb::SceneRequest = serde_json::from_value(spec_val)
        .map_err(|e| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("parsing scene spec: {e}"),
            )
        })?;
    let outputs = parsed.output_paths(&base_dir);
    check_worker_write_paths(router, "scene.out", &outputs)?;
    gauge_engine::init_unified_backends();
    let said = gauge_engine::analysis::scene_glb::run_scene_request(&parsed, &base_dir)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    serde_json::from_str(&said)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, format!("parsing scene answer: {e}")))
}

fn handle_audio(
    router: &GaugeMcpRouter,
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let base_dir = params
        .remove("baseDir")
        .or_else(|| params.remove("base_dir"))
        .and_then(|v| v.as_str().map(PathBuf::from))
        .unwrap_or_else(|| router.directory().to_path_buf());
    let request = params.remove("request");
    let spec_val = request.unwrap_or(Value::Object(params));
    let parsed: gauge_engine::audio::AudioStudioRequest = serde_json::from_value(spec_val)
        .map_err(|e| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("parsing audio spec: {e}"),
            )
        })?;
    let outputs = parsed.output_paths(&base_dir);
    check_worker_write_paths(router, "audio.out", &outputs)?;
    gauge_engine::audio::run_studio_request(&parsed, &base_dir)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e))
}

fn handle_env_create(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let env_val = params
        .remove("env")
        .ok_or_else(|| McpError::new(McpCode::InvalidArguments, "`env.create` requires `env`"))?;
    let spec: gauge_engine::world::env::EnvSpec = serde_json::from_value(env_val)
        .map_err(|e| McpError::new(McpCode::InvalidArguments, format!("invalid env spec: {e}")))?;
    let env = gauge_engine::world::env::SimEnv::new(spec)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    let dof = env.articulation.q.len();
    let id = next_env_id();
    let mut guard = env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= MAX_ACTIVE_ENV_SESSIONS {
        return Err(McpError::new(
            McpCode::HandlerFailed,
            format!("env session limit ({MAX_ACTIVE_ENV_SESSIONS}) reached; close unused envs"),
        ));
    }
    guard.insert(id.clone(), env);
    Ok(json!({ "env_id": id, "dof": dof }))
}

fn handle_env_reset(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let env_id = params
        .remove("env_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| McpError::new(McpCode::InvalidArguments, "`env.reset` requires `env_id`"))?;
    let seed = params.get("seed").and_then(Value::as_u64).unwrap_or(0);
    let render_aovs = params
        .get("render_aovs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let rand: Option<gauge_engine::world::env::DomainRandomizationSpec> =
        match params.remove("randomization") {
            None | Some(Value::Null) => None,
            Some(v) => Some(serde_json::from_value(v).map_err(|e| {
                McpError::new(
                    McpCode::InvalidArguments,
                    format!("invalid randomization spec: {e}"),
                )
            })?),
        };

    let mut guard = env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let env = guard.get_mut(&env_id).ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("unknown env_id `{env_id}`"),
        )
    })?;
    let mut obs = env
        .reset(seed, rand.as_ref())
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    if render_aovs && !env.spec.cameras.is_empty() {
        let aovs = env
            .render_multiview_aovs()
            .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
        obs.cameras = aovs
            .iter()
            .map(gauge_engine::world::env::CameraAovFrame::summary)
            .collect();
    }
    Ok(json!({ "obs": obs, "sampled": env.sampled }))
}

fn handle_env_step(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let env_id = params
        .remove("env_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| McpError::new(McpCode::InvalidArguments, "`env.step` requires `env_id`"))?;
    let render_aovs = params
        .get("render_aovs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let action: gauge_engine::world::env::EnvAction = match params.remove("action") {
        Some(v) => serde_json::from_value(v).map_err(|e| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("invalid env action: {e}"),
            )
        })?,
        None => gauge_engine::world::env::EnvAction::default(),
    };

    let mut guard = env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let env = guard.get_mut(&env_id).ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("unknown env_id `{env_id}`"),
        )
    })?;
    let mut res = env
        .step(&action)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    if render_aovs && !env.spec.cameras.is_empty() {
        let aovs = env
            .render_multiview_aovs()
            .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
        res.obs.cameras = aovs
            .iter()
            .map(gauge_engine::world::env::CameraAovFrame::summary)
            .collect();
    }
    serde_json::to_value(res).map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))
}

fn handle_env_spatial_audio(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let env_id = params
        .remove("env_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.spatial_audio` requires `env_id`",
            )
        })?;
    let camera_idx = params
        .get("camera_idx")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let sample_rate = params
        .get("sample_rate")
        .and_then(Value::as_u64)
        .unwrap_or(48_000)
        .clamp(8_000, 192_000) as u32;
    let num_samples = params
        .get("num_samples")
        .and_then(Value::as_u64)
        .unwrap_or(1024)
        .clamp(1, 48_000) as usize;

    let guard = env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let env = guard.get(&env_id).ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("unknown env_id `{env_id}`"),
        )
    })?;
    let transfers = env.solve_acoustic_transfers(camera_idx);
    let frame = env
        .render_spatial_audio(camera_idx, sample_rate, num_samples, None)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    let peak = frame
        .interleaved_f32
        .iter()
        .copied()
        .map(f32::abs)
        .fold(0.0f32, f32::max);
    let rms = if frame.interleaved_f32.is_empty() {
        0.0f32
    } else {
        (frame
            .interleaved_f32
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / frame.interleaved_f32.len() as f64)
            .sqrt() as f32
    };
    Ok(json!({
        "sample_rate": frame.sample_rate,
        "channels": frame.channels,
        "num_samples": num_samples,
        "peak": peak,
        "rms": rms,
        "source": frame.source.id,
        "transfers": transfers,
        "samples_f32": frame.interleaved_f32,
    }))
}

fn handle_env_foley_events(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let env_id = params
        .remove("env_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.foley_events` requires `env_id`",
            )
        })?;
    let guard = env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let env = guard.get(&env_id).ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("unknown env_id `{env_id}`"),
        )
    })?;
    let events = env.foley_events();
    let count = events.len();
    let events_json = serde_json::to_value(events)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    Ok(json!({
        "count": count,
        "events": events_json,
    }))
}

fn handle_env_render_foley_wav(
    router: &GaugeMcpRouter,
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    use base64::Engine as _;
    let env_id = params
        .remove("env_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.render_foley_wav` requires `env_id`",
            )
        })?;
    let output_wav = params
        .remove("output_wav")
        .or_else(|| params.remove("outputWav"))
        .and_then(|v| v.as_str().map(str::to_owned))
        .filter(|s| !s.is_empty());
    let resolved_out = if let Some(raw) = output_wav {
        let p = PathBuf::from(&raw);
        let full = if p.is_absolute() {
            p
        } else {
            router.directory().join(p)
        };
        check_worker_write_paths(
            router,
            "env.render_foley_wav.output_wav",
            std::slice::from_ref(&full),
        )?;
        Some(full)
    } else {
        None
    };

    let wav_opt = {
        let guard = env_sessions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let env = guard.get(&env_id).ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("unknown env_id `{env_id}`"),
            )
        })?;
        env.render_foley_wav()
    };

    let Some(wav_bytes) = wav_opt else {
        return Ok(json!({
            "has_audio": false,
            "bytes": 0,
        }));
    };

    if let Some(path) = resolved_out {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                McpError::new(
                    McpCode::HandlerFailed,
                    format!("creating foley output dir: {e}"),
                )
            })?;
        }
        fs::write(&path, &wav_bytes).map_err(|e| {
            McpError::new(
                McpCode::HandlerFailed,
                format!("writing foley wav `{}`: {e}", path.display()),
            )
        })?;
        return Ok(json!({
            "has_audio": true,
            "bytes": wav_bytes.len(),
            "output_wav": path.to_string_lossy(),
        }));
    }

    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
    Ok(json!({
        "has_audio": true,
        "bytes": wav_bytes.len(),
        "wav_b64": wav_b64,
    }))
}

fn handle_env_vec_spatial_audio(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let vec_id = params
        .remove("vec_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.vec_spatial_audio` requires `vec_id`",
            )
        })?;
    let camera_idx = params
        .get("camera_idx")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let sample_rate = params
        .get("sample_rate")
        .and_then(Value::as_u64)
        .unwrap_or(48_000)
        .clamp(8_000, 192_000) as u32;
    let num_samples = params
        .get("num_samples")
        .and_then(Value::as_u64)
        .unwrap_or(1024)
        .clamp(1, 48_000) as usize;

    let guard = vec_env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let vec_env = guard.get(&vec_id).ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("unknown vec_id `{vec_id}`"),
        )
    })?;
    let frames = vec_env
        .render_spatial_audio_all(camera_idx, sample_rate, num_samples)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    let out: Vec<Value> = frames
        .into_iter()
        .map(|frame| {
            let peak = frame
                .interleaved_f32
                .iter()
                .copied()
                .map(f32::abs)
                .fold(0.0f32, f32::max);
            let rms = if frame.interleaved_f32.is_empty() {
                0.0f32
            } else {
                (frame
                    .interleaved_f32
                    .iter()
                    .map(|&s| f64::from(s) * f64::from(s))
                    .sum::<f64>()
                    / frame.interleaved_f32.len() as f64)
                    .sqrt() as f32
            };
            json!({
                "sample_rate": frame.sample_rate,
                "channels": frame.channels,
                "num_samples": num_samples,
                "peak": peak,
                "rms": rms,
                "source": frame.source.id,
                "samples_f32": frame.interleaved_f32,
            })
        })
        .collect();
    Ok(json!({
        "batch_size": out.len(),
        "frames": out,
    }))
}

fn handle_env_real2sim(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let id = params
        .remove("env_id")
        .and_then(|v| v.as_str().map(str::to_owned));
    let id = id.ok_or_else(|| McpError::new(McpCode::InvalidArguments, "missing env_id"))?;
    let mut g = env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(env) = g.get_mut(&id) else {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("unknown env_id `{id}`"),
        ));
    };
    env.run_real2sim_json(&Value::Object(params))
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))
}

fn handle_env_close(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let env_id = params
        .remove("env_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| McpError::new(McpCode::InvalidArguments, "`env.close` requires `env_id`"))?;
    let mut guard = env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let removed = guard.remove(&env_id).is_some();
    Ok(json!({ "closed": removed }))
}

fn vec_env_sessions() -> &'static Mutex<HashMap<String, gauge_engine::world::env::VecSimEnv>> {
    static SESSIONS: OnceLock<Mutex<HashMap<String, gauge_engine::world::env::VecSimEnv>>> =
        OnceLock::new();
    SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn next_vec_env_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("vec_{n}")
}

fn handle_env_vec_create(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let env_val = params.remove("env").ok_or_else(|| {
        McpError::new(McpCode::InvalidArguments, "`env.vec_create` requires `env`")
    })?;
    let batch_size = params
        .get("batch_size")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .clamp(1, 256) as usize;
    let spec: gauge_engine::world::env::EnvSpec = serde_json::from_value(env_val)
        .map_err(|e| McpError::new(McpCode::InvalidArguments, format!("invalid env spec: {e}")))?;
    let vec_env = gauge_engine::world::env::VecSimEnv::new(spec, batch_size)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    let dof = vec_env
        .envs()
        .first()
        .map_or(0, |env| env.articulation.q.len());
    let id = next_vec_env_id();
    let mut guard = vec_env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= MAX_ACTIVE_ENV_SESSIONS {
        return Err(McpError::new(
            McpCode::HandlerFailed,
            format!("vec env session limit ({MAX_ACTIVE_ENV_SESSIONS}) reached; close unused envs"),
        ));
    }
    guard.insert(id.clone(), vec_env);
    Ok(json!({ "vec_id": id, "batch_size": batch_size, "dof": dof }))
}

fn handle_env_vec_reset(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let vec_id = params
        .remove("vec_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.vec_reset` requires `vec_id`",
            )
        })?;
    let render_aovs = params
        .get("render_aovs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let seeds: Vec<u64> = params
        .remove("seeds")
        .and_then(|v| serde_json::from_value(v).ok())
        .unwrap_or_default();
    let rand: Option<gauge_engine::world::env::DomainRandomizationSpec> =
        match params.remove("randomization") {
            None | Some(Value::Null) => None,
            Some(v) => Some(serde_json::from_value(v).map_err(|e| {
                McpError::new(
                    McpCode::InvalidArguments,
                    format!("invalid randomization spec: {e}"),
                )
            })?),
        };

    let mut guard = vec_env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let vec_env = guard.get_mut(&vec_id).ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("unknown vec_id `{vec_id}`"),
        )
    })?;
    let batch = vec_env.len();
    let seeds: Vec<u64> = if seeds.is_empty() {
        (0..batch as u64).collect()
    } else {
        seeds
    };
    let mut obs_list = vec_env
        .reset_all(&seeds, rand.as_ref())
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    if render_aovs {
        for (env, obs) in vec_env.envs().iter().zip(obs_list.iter_mut()) {
            if !env.spec.cameras.is_empty() {
                let aovs = env
                    .render_multiview_aovs()
                    .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
                obs.cameras = aovs
                    .iter()
                    .map(gauge_engine::world::env::CameraAovFrame::summary)
                    .collect();
            }
        }
    }
    let extras: Vec<([f64; 3], f64, f64, f64)> = vec_env
        .envs()
        .iter()
        .map(gauge_engine::world::env::SimEnv::shm_obs_extras)
        .collect();
    drop(guard);
    refresh_vec_shm_from_reset(&vec_id, &obs_list, &extras);
    Ok(json!({ "obs": obs_list }))
}

fn handle_env_vec_step(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let vec_id = params
        .remove("vec_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.vec_step` requires `vec_id`",
            )
        })?;
    let render_aovs = params
        .get("render_aovs")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let actions: Vec<gauge_engine::world::env::EnvAction> = match params.remove("actions") {
        Some(v) => serde_json::from_value(v).map_err(|e| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("invalid vec env actions: {e}"),
            )
        })?,
        None => Vec::new(),
    };

    let mut guard = vec_env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let vec_env = guard.get_mut(&vec_id).ok_or_else(|| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("unknown vec_id `{vec_id}`"),
        )
    })?;
    let actions = if actions.is_empty() {
        vec![gauge_engine::world::env::EnvAction::default(); vec_env.len()]
    } else {
        actions
    };
    let mut results = vec_env
        .step_all(&actions)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    if render_aovs {
        for (env, res) in vec_env.envs().iter().zip(results.iter_mut()) {
            if !env.spec.cameras.is_empty() {
                let aovs = env
                    .render_multiview_aovs()
                    .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
                res.obs.cameras = aovs
                    .iter()
                    .map(gauge_engine::world::env::CameraAovFrame::summary)
                    .collect();
            }
        }
    }
    Ok(json!({ "results": results }))
}

const VEC_SHM_MAGIC: &[u8; 4] = b"KVSH";
const VEC_SHM_VERSION: u32 = 1;
const VEC_SHM_HEADER_BYTES: u64 = 64;
const VEC_SHM_OBS_EXTRA_COLS: u32 = 8;

struct VecShmSession {
    path: PathBuf,
    file: Option<fs::File>,
    batch_size: u32,
    dof: u32,
    obs_stride: u32,
    action_offset: u64,
    obs_offset: u64,
    total_bytes: u64,
    step_seq: u64,
    action_buf: Vec<u8>,
    obs_buf: Vec<u8>,
}

impl Drop for VecShmSession {
    fn drop(&mut self) {
        // Close handle before removing so Windows unlinks cleanly too.
        self.file.take();
        let _ = fs::remove_file(&self.path);
    }
}

impl VecShmSession {
    fn encode_header(&self) -> [u8; 64] {
        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(VEC_SHM_MAGIC);
        hdr[4..8].copy_from_slice(&VEC_SHM_VERSION.to_le_bytes());
        hdr[8..12].copy_from_slice(&self.batch_size.to_le_bytes());
        hdr[12..16].copy_from_slice(&self.dof.to_le_bytes());
        hdr[16..20].copy_from_slice(&self.obs_stride.to_le_bytes());
        hdr[20..24].copy_from_slice(&0u32.to_le_bytes());
        hdr[24..32].copy_from_slice(&self.action_offset.to_le_bytes());
        hdr[32..40].copy_from_slice(&self.obs_offset.to_le_bytes());
        hdr[40..48].copy_from_slice(&self.total_bytes.to_le_bytes());
        hdr[48..56].copy_from_slice(&self.step_seq.to_le_bytes());
        hdr[56..64].copy_from_slice(&0u64.to_le_bytes());
        hdr
    }

    fn write_obs_and_seq(&mut self) -> io::Result<()> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| io::Error::other("closed vec shm file"))?;
        file.seek(SeekFrom::Start(self.obs_offset))?;
        file.write_all(&self.obs_buf)?;
        file.seek(SeekFrom::Start(48))?;
        file.write_all(&self.step_seq.to_le_bytes())?;
        file.flush()
    }

    fn read_actions(&mut self) -> io::Result<Vec<gauge_engine::world::env::EnvAction>> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| io::Error::other("closed vec shm file"))?;
        let expected = (self.batch_size as usize) * (self.dof as usize) * 8;
        self.action_buf.resize(expected, 0);
        if expected > 0 {
            file.seek(SeekFrom::Start(self.action_offset))?;
            file.read_exact(&mut self.action_buf)?;
        }
        let b = self.batch_size as usize;
        let d = self.dof as usize;
        let mut actions = Vec::with_capacity(b);
        for env_idx in 0..b {
            let mut vals = Vec::with_capacity(d);
            let row_byte = env_idx * d * 8;
            for j in 0..d {
                let off = row_byte + j * 8;
                let bytes: [u8; 8] = self.action_buf[off..off + 8]
                    .try_into()
                    .expect("8-byte f64 slice");
                vals.push(f64::from_le_bytes(bytes));
            }
            actions.push(gauge_engine::world::env::EnvAction { values: vals });
        }
        Ok(actions)
    }
}

fn align64(n: u64) -> u64 {
    (n + 63) & !63
}

fn vec_shm_sessions() -> &'static Mutex<HashMap<String, VecShmSession>> {
    static SHM: OnceLock<Mutex<HashMap<String, VecShmSession>>> = OnceLock::new();
    SHM.get_or_init(|| Mutex::new(HashMap::new()))
}

fn create_vec_shm_file(vec_id: &str) -> io::Result<(PathBuf, fs::File)> {
    static NEXT_SHM: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT_SHM.fetch_add(1, Ordering::Relaxed);
    let filename = format!("gauge_vec_{}_{}_{}.shm", std::process::id(), vec_id, seq);

    let open_private = |path: &Path| -> io::Result<fs::File> {
        let mut opts = fs::OpenOptions::new();
        opts.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(path)
    };

    #[cfg(target_os = "linux")]
    {
        let dev_shm = Path::new("/dev/shm");
        if dev_shm.is_dir() {
            let candidate = dev_shm.join(&filename);
            if let Ok(file) = open_private(&candidate) {
                return Ok((candidate, file));
            }
        }
    }

    let fallback = std::env::temp_dir().join(filename);
    let file = open_private(&fallback)?;
    Ok((fallback, file))
}

fn write_f64_row(dst: &mut [u8], row_idx: usize, stride: usize, values: &[f64]) {
    let base = row_idx * stride * 8;
    for (col, &val) in values.iter().enumerate().take(stride) {
        let off = base + col * 8;
        dst[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }
}

fn pack_step_results_into_obs(
    session: &mut VecShmSession,
    results: &[gauge_engine::world::env::EnvStepResult],
) -> usize {
    let d = session.dof as usize;
    let s = session.obs_stride as usize;
    session.obs_buf.fill(0);
    let mut row = vec![0.0f64; s];
    let mut done_count = 0usize;
    for (i, res) in results.iter().enumerate().take(session.batch_size as usize) {
        row.fill(0.0);
        for (j, &q) in res.obs.q.iter().enumerate().take(d) {
            row[j] = q;
        }
        for (j, &qd) in res.obs.qd.iter().enumerate().take(d) {
            row[d + j] = qd;
        }
        let ee = res.obs.link_poses.last().map_or([0.0; 3], |pose| pose.pos);
        row[2 * d] = ee[0];
        row[2 * d + 1] = ee[1];
        row[2 * d + 2] = ee[2];
        row[2 * d + 3] = res.metrics.goal_distance.unwrap_or(0.0);
        row[2 * d + 4] = res.obs.contacts_count as f64;
        row[2 * d + 5] = res.metrics.min_prop_y;
        row[2 * d + 6] = res.metrics.action_l2;
        if res.done {
            row[2 * d + 7] = 1.0;
            done_count += 1;
        }
        write_f64_row(&mut session.obs_buf, i, s, &row);
    }
    done_count
}

fn refresh_vec_shm_from_reset(
    vec_id: &str,
    obs_list: &[gauge_engine::world::env::EnvObservation],
    extras: &[([f64; 3], f64, f64, f64)],
) {
    let mut guard = vec_shm_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(session) = guard.get_mut(vec_id) else {
        return;
    };
    let d = session.dof as usize;
    let s = session.obs_stride as usize;
    session.obs_buf.fill(0);
    let mut row = vec![0.0f64; s];
    for (i, obs) in obs_list
        .iter()
        .enumerate()
        .take(session.batch_size as usize)
    {
        row.fill(0.0);
        for (j, &q) in obs.q.iter().enumerate().take(d) {
            row[j] = q;
        }
        for (j, &qd) in obs.qd.iter().enumerate().take(d) {
            row[d + j] = qd;
        }
        let (ee, goal_dist, contacts, min_prop_y) = extras.get(i).copied().unwrap_or_else(|| {
            let ee = obs.link_poses.last().map_or([0.0; 3], |pose| pose.pos);
            (ee, 0.0, obs.contacts_count as f64, 0.0)
        });
        row[2 * d] = ee[0];
        row[2 * d + 1] = ee[1];
        row[2 * d + 2] = ee[2];
        row[2 * d + 3] = goal_dist;
        row[2 * d + 4] = contacts;
        row[2 * d + 5] = min_prop_y;
        write_f64_row(&mut session.obs_buf, i, s, &row);
    }
    session.step_seq = session.step_seq.saturating_add(1);
    let _ = session.write_obs_and_seq();
}

fn handle_env_vec_shm_open(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let vec_id = params
        .remove("vec_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.vec_shm_open` requires `vec_id`",
            )
        })?;

    let (batch_size, dof, initial_states) = {
        let guard = vec_env_sessions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let vec_env = guard.get(&vec_id).ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("unknown vec_id `{vec_id}`"),
            )
        })?;
        let b = vec_env.len() as u32;
        let d = vec_env
            .envs()
            .first()
            .map_or(0, |env| env.articulation.q.len()) as u32;
        let states: Vec<_> = vec_env
            .envs()
            .iter()
            .map(|env| {
                (
                    env.articulation.q.clone(),
                    env.articulation.qd.clone(),
                    env.shm_obs_extras(),
                )
            })
            .collect();
        (b, d, states)
    };

    let obs_stride = 2 * dof + VEC_SHM_OBS_EXTRA_COLS;
    let action_offset = VEC_SHM_HEADER_BYTES;
    let action_bytes = u64::from(batch_size) * u64::from(dof) * 8;
    let obs_offset = align64(action_offset + action_bytes);
    let obs_bytes = u64::from(batch_size) * u64::from(obs_stride) * 8;
    let total_bytes = obs_offset + obs_bytes;

    let (path, mut file) = create_vec_shm_file(&vec_id).map_err(|e| {
        McpError::new(
            McpCode::HandlerFailed,
            format!("creating vec shm file: {e}"),
        )
    })?;

    let mut obs_buf = vec![0u8; obs_bytes as usize];
    let mut row = vec![0.0f64; obs_stride as usize];
    let d = dof as usize;
    for (i, (q, qd, (ee, goal_dist, contacts, min_prop_y))) in initial_states.iter().enumerate() {
        row.fill(0.0);
        for (j, &val) in q.iter().enumerate().take(d) {
            row[j] = val;
        }
        for (j, &val) in qd.iter().enumerate().take(d) {
            row[d + j] = val;
        }
        row[2 * d] = ee[0];
        row[2 * d + 1] = ee[1];
        row[2 * d + 2] = ee[2];
        row[2 * d + 3] = *goal_dist;
        row[2 * d + 4] = *contacts;
        row[2 * d + 5] = *min_prop_y;
        write_f64_row(&mut obs_buf, i, obs_stride as usize, &row);
    }

    let mut session = VecShmSession {
        path: path.clone(),
        file: None,
        batch_size,
        dof,
        obs_stride,
        action_offset,
        obs_offset,
        total_bytes,
        step_seq: 0,
        action_buf: vec![0u8; action_bytes as usize],
        obs_buf,
    };

    let init_res = (|| -> io::Result<()> {
        file.set_len(total_bytes)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&session.encode_header())?;
        file.seek(SeekFrom::Start(obs_offset))?;
        file.write_all(&session.obs_buf)?;
        file.flush()
    })();
    if let Err(e) = init_res {
        drop(file);
        let _ = fs::remove_file(&path);
        return Err(McpError::new(
            McpCode::HandlerFailed,
            format!("initializing vec shm file: {e}"),
        ));
    }
    session.file = Some(file);

    let payload = json!({
        "vec_id": vec_id,
        "path": path.to_string_lossy(),
        "version": VEC_SHM_VERSION,
        "batch_size": batch_size,
        "dof": dof,
        "obs_stride": obs_stride,
        "action_offset": action_offset,
        "obs_offset": obs_offset,
        "total_bytes": total_bytes,
        "step_seq": 0,
    });

    let mut shm_guard = vec_shm_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    shm_guard.insert(vec_id, session);
    Ok(payload)
}

fn handle_env_vec_shm_step(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let vec_id = params
        .remove("vec_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.vec_shm_step` requires `vec_id`",
            )
        })?;

    // 1. Read binary f64 actions from shared memory without holding vec_env lock.
    let actions = {
        let mut shm_guard = vec_shm_sessions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let session = shm_guard.get_mut(&vec_id).ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("no open SHM session for vec_id `{vec_id}`; call `env.vec_shm_open` first"),
            )
        })?;
        session.read_actions().map_err(|e| {
            McpError::new(
                McpCode::HandlerFailed,
                format!("reading vec shm actions: {e}"),
            )
        })?
    };

    // 2. Step all batched environments in parallel via Rayon.
    let results = {
        let mut env_guard = vec_env_sessions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let vec_env = env_guard.get_mut(&vec_id).ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("unknown vec_id `{vec_id}`"),
            )
        })?;
        vec_env
            .step_all(&actions)
            .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?
    };

    // 3. Write binary f64 observations and monotonic step_seq back to shared memory.
    let (step_seq, done_count) = {
        let mut shm_guard = vec_shm_sessions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let session = shm_guard.get_mut(&vec_id).ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("SHM session for vec_id `{vec_id}` was closed concurrently"),
            )
        })?;
        let done_count = pack_step_results_into_obs(session, &results);
        session.step_seq = session.step_seq.saturating_add(1);
        session.write_obs_and_seq().map_err(|e| {
            McpError::new(
                McpCode::HandlerFailed,
                format!("writing vec shm observations: {e}"),
            )
        })?;
        (session.step_seq, done_count)
    };

    Ok(json!({
        "vec_id": vec_id,
        "step_seq": step_seq,
        "done_count": done_count,
    }))
}

fn handle_env_vec_shm_close(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let vec_id = params
        .remove("vec_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.vec_shm_close` requires `vec_id`",
            )
        })?;
    let mut shm_guard = vec_shm_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let closed = shm_guard.remove(&vec_id).is_some();
    Ok(json!({ "closed": closed }))
}

fn handle_env_vec_close(mut params: Map<String, Value>) -> Result<Value, McpError> {
    let vec_id = params
        .remove("vec_id")
        .and_then(|v| v.as_str().map(str::to_owned))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`env.vec_close` requires `vec_id`",
            )
        })?;
    let removed = {
        let mut guard = vec_env_sessions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.remove(&vec_id).is_some()
    };
    let shm_closed = {
        let mut shm_guard = vec_shm_sessions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        shm_guard.remove(&vec_id).is_some()
    };
    Ok(json!({ "closed": removed, "shm_closed": shm_closed }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn sample_doc() -> &'static str {
        concat!(
            "gauge 1\n",
            "project name=\"WorkerTest\"\n",
            "sequence s1 name=\"Main\" rate=24 size=160x90 audio=48000 start=00:00:00:00\n",
            "  track V1 video\n",
            "    clip bg gen=solid@1 at=0f dur=24f\n",
            "      set color=#224466\n",
        )
    }

    fn test_router(dir: &Path) -> GaugeMcpRouter {
        fs::write(dir.join("project.gauge"), sample_doc()).expect("write project.gauge");
        let router = GaugeMcpRouter::new(dir, None).expect("router");
        router.set_author(gauge_runtime::Author::new(
            AuthorKind::Person,
            "worker-test",
        ));
        router
    }

    fn round_trip(router: &GaugeMcpRouter, requests: &[Value], config: WorkerConfig) -> Vec<Value> {
        let mut raw_in = String::new();
        for req in requests {
            raw_in.push_str(&req.to_string());
            raw_in.push('\n');
        }
        let mut raw_out = Vec::new();
        serve_stream(router, Cursor::new(raw_in.as_bytes()), &mut raw_out, config)
            .expect("serve_stream");
        String::from_utf8(raw_out)
            .expect("utf8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("json line"))
            .collect()
    }

    #[test]
    fn worker_handles_ping_check_frame_gauged_and_shutdown() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = test_router(tmp.path());
        let png_out = tmp.path().join("frame.png");
        let responses = round_trip(
            &router,
            &[
                json!({"id": 1, "method": "ping"}),
                json!({"id": 2, "method": "tx", "params": {"mode": "check"}}),
                json!({"id": 3, "method": "tx", "params": {"mode": "validate"}}),
                json!({"id": 4, "method": "frame", "params": {"out": png_out.to_str().unwrap(), "at": "0f"}}),
                json!({"id": 5, "method": "gauged"}),
                json!({"id": 6, "method": "shutdown"}),
                // Never executed because shutdown closed the stream.
                json!({"id": 7, "method": "ping"}),
            ],
            WorkerConfig::standalone(),
        );
        assert_eq!(responses.len(), 6, "{responses:?}");
        assert_eq!(responses[0]["ok"], true);
        assert_eq!(responses[0]["result"]["pong"], true);
        assert_eq!(responses[0]["result"]["pid"], std::process::id());
        assert_eq!(responses[1]["ok"], true, "{:?}", responses[1]);
        assert_eq!(responses[1]["result"]["ok"], true);
        assert_eq!(responses[2]["ok"], true, "{:?}", responses[2]);
        assert_eq!(responses[2]["result"]["valid"], true);
        assert_eq!(responses[3]["ok"], true, "{:?}", responses[3]);
        assert!(png_out.is_file());
        assert_eq!(responses[4]["ok"], true);
        assert_eq!(responses[4]["result"]["running"], false);
        assert_eq!(responses[5]["result"]["shutdown"], true);
    }

    #[test]
    fn worker_rejects_oversized_request_and_resyncs_stream() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = test_router(tmp.path());
        let big = format!(
            "{{\"id\":1,\"method\":\"ping\",\"params\":{{\"pad\":\"{}\"}}}}\n{{\"id\":2,\"method\":\"ping\"}}\n",
            "x".repeat(512)
        );
        let mut out = Vec::new();
        let config = WorkerConfig {
            max_request_bytes: 128,
            allow_shutdown: true,
        };
        serve_stream(&router, Cursor::new(big.as_bytes()), &mut out, config).expect("serve");
        let lines: Vec<Value> = String::from_utf8(out)
            .expect("utf8")
            .lines()
            .map(|l| serde_json::from_str(l).expect("json"))
            .collect();
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[0]["ok"], false);
        assert_eq!(lines[0]["error"]["code"], "REQUEST_TOO_LARGE");
        assert_eq!(lines[1]["id"], 2);
        assert_eq!(lines[1]["ok"], true);
        assert_eq!(lines[1]["result"]["pong"], true);
    }

    #[test]
    fn managed_worker_refuses_global_shutdown_and_agent_cannot_check_fix() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = test_router(tmp.path());
        router.set_author(gauge_runtime::Author::new(AuthorKind::Mcp, "Claude Code"));
        let responses = round_trip(
            &router,
            &[
                json!({"id": 1, "method": "check", "params": {"fix": true}}),
                json!({"id": 2, "method": "shutdown"}),
            ],
            WorkerConfig::managed(),
        );
        assert_eq!(responses.len(), 2, "{responses:?}");
        assert_eq!(responses[0]["ok"], false);
        assert_eq!(responses[0]["error"]["code"], "PERMISSIONS");
        assert_eq!(responses[1]["ok"], true);
        assert_eq!(responses[1]["result"]["shutdown"], false);
        assert_eq!(responses[1]["result"]["managed"], true);
    }

    #[cfg(unix)]
    #[test]
    fn background_unix_socket_enforces_0600_mode_and_cleans_up_on_drop() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = test_router(tmp.path());
        let handle =
            spawn_background_server(&router, None, WorkerConfig::managed()).expect("spawn worker");
        let sock_path = PathBuf::from(handle.endpoint());
        assert!(sock_path.exists());
        assert_eq!(router.worker_endpoint().as_deref(), Some(handle.endpoint()));
        let mode = fs::metadata(&sock_path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "socket permissions must be 0600, got {mode:o}");

        // Two sequential client connections hit the same server process and warm QcCache.
        let mut stream = UnixStream::connect(&sock_path).expect("connect 1");
        stream
            .write_all(b"{\"id\":1,\"method\":\"tx\",\"params\":{\"mode\":\"validate\"}}\n")
            .expect("write 1");
        stream.flush().expect("flush 1");
        let mut reader = io::BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).expect("read 1");
        let resp1: Value = serde_json::from_str(&line).expect("json 1");
        assert_eq!(resp1["ok"], true, "{resp1}");
        drop(reader);

        // Second connection checks ping cacheStats after a second validate call.
        let mut stream2 = UnixStream::connect(&sock_path).expect("connect 2");
        stream2
            .write_all(
                b"{\"id\":2,\"method\":\"ping\"}\n{\"id\":3,\"method\":\"tx\",\"params\":{\"mode\":\"validate\"}}\n{\"id\":4,\"method\":\"ping\"}\n",
            )
            .expect("write 2");
        stream2.flush().expect("flush 2");
        let mut reader2 = io::BufReader::new(stream2);
        let mut replies = Vec::new();
        for _ in 0..3 {
            let mut l = String::new();
            reader2.read_line(&mut l).expect("read 2");
            replies.push(serde_json::from_str::<Value>(&l).expect("json 2"));
        }
        let before_qc_hits = replies[0]["result"]["cacheStats"]["qc"]["hits"]
            .as_u64()
            .unwrap();
        let after_qc_hits = replies[2]["result"]["cacheStats"]["qc"]["hits"]
            .as_u64()
            .unwrap();
        assert!(
            after_qc_hits > before_qc_hits,
            "expected warm QcCache hit across connections: before={before_qc_hits}, after={after_qc_hits}"
        );
        drop(reader2);

        drop(handle);
        assert!(
            !sock_path.exists(),
            "socket should be cleaned up on drop: {}",
            sock_path.display()
        );
        assert_eq!(router.worker_endpoint(), None);
    }

    #[test]
    fn picture_worker_method_runs_in_process_and_ping_reports_source_frame_stats() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = test_router(tmp.path());
        let scratch = tempfile::tempdir().expect("scratch");
        // 16x16 dark border with bright 6x6 center foreground.
        let (w, h) = (16usize, 16usize);
        let mut rgb = vec![10u8; w * h * 3];
        for y in 5..11 {
            for x in 5..11 {
                let idx = (y * w + x) * 3;
                rgb[idx] = 240;
                rgb[idx + 1] = 240;
                rgb[idx + 2] = 240;
            }
        }
        fs::write(scratch.path().join("rgb.u8"), &rgb).expect("write rgb");

        let responses = round_trip(
            &router,
            &[
                json!({"id": 1, "method": "ping"}),
                json!({
                    "id": 2,
                    "method": "picture",
                    "params": {
                        "baseDir": scratch.path().to_string_lossy(),
                        "spec": {
                            "op": "mask",
                            "rgb_path": "rgb.u8",
                            "width": w,
                            "height": h,
                            "border_frac": 0.1,
                            "threshold": 30.0,
                            "out": "mask.u8"
                        }
                    }
                }),
            ],
            WorkerConfig::managed(),
        );
        assert_eq!(responses[0]["ok"], true, "{responses:?}");
        assert!(responses[0]["result"]["cacheStats"]["sourceFrame"]["hits"].is_u64());
        let caps = responses[0]["result"]["capabilities"].as_array().unwrap();
        assert!(caps.iter().any(|c| c == "picture"));
        assert!(caps.iter().any(|c| c == "index"));

        assert_eq!(responses[1]["ok"], true, "{responses:?}");
        let mask = fs::read(scratch.path().join("mask.u8")).expect("read mask");
        assert_eq!(mask.len(), w * h);
        // Corner pixel is background (0), center pixel is foreground (>0).
        assert_eq!(mask[0], 0);
        assert!(mask[8 * w + 8] > 0);
    }

    #[test]
    fn worker_vec_env_and_spatial_audio_round_trip() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = test_router(tmp.path());
        let urdf = r#"
<robot name="vec_arm">
  <link name="base"/>
  <link name="arm">
    <inertial><origin xyz="0.3 0 0"/><mass value="1.5"/><inertia ixx="0.05" iyy="0.25" izz="0.25"/></inertial>
  </link>
  <joint name="j0" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0 0.5 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0" effort="50.0" velocity="10.0"/>
  </joint>
</robot>"#;
        let env_spec = json!({
            "name": "vec_bot",
            "urdf_xml": urdf,
            "props": [{
                "name": "box0",
                "shape": { "kind": "box", "half_extents": [0.1, 0.1, 0.1] },
                "mass": 0.5,
                "initial_pos": [0.4, 0.3, 0.0]
            }],
            "cameras": [{
                "name": "front",
                "width": 16,
                "height": 12,
                "eye": [0.0, 0.5, 1.5],
                "target": [0.0, 0.3, 0.0]
            }],
            "fps": 24.0,
            "substeps": 4,
            "max_steps": 16
        });

        // 1. Batched VecSimEnv RPC lifecycle.
        let create = round_trip(
            &router,
            &[json!({
                "id": 1,
                "method": "env.vec_create",
                "params": { "env": env_spec, "batch_size": 3 }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(create[0]["ok"], true, "{create:?}");
        let vec_id = create[0]["result"]["vec_id"].as_str().unwrap().to_owned();
        assert_eq!(create[0]["result"]["batch_size"], 3);

        let vec_ops = round_trip(
            &router,
            &[
                json!({
                    "id": 2,
                    "method": "env.vec_reset",
                    "params": { "vec_id": vec_id, "seeds": [1, 2, 3] }
                }),
                json!({
                    "id": 3,
                    "method": "env.vec_step",
                    "params": {
                        "vec_id": vec_id,
                        "actions": [
                            { "values": [0.6] },
                            { "values": [-0.6] },
                            { "values": [0.0] }
                        ]
                    }
                }),
                json!({
                    "id": 4,
                    "method": "env.vec_close",
                    "params": { "vec_id": vec_id }
                }),
            ],
            WorkerConfig::managed(),
        );
        assert_eq!(vec_ops[0]["ok"], true, "{vec_ops:?}");
        assert_eq!(vec_ops[0]["result"]["obs"].as_array().unwrap().len(), 3);
        assert_eq!(vec_ops[1]["ok"], true, "{vec_ops:?}");
        let res = vec_ops[1]["result"]["results"].as_array().unwrap();
        assert_eq!(res.len(), 3);
        let q0 = res[0]["obs"]["q"][0].as_f64().unwrap();
        let q1 = res[1]["obs"]["q"][0].as_f64().unwrap();
        assert!(
            q0 > q1,
            "distinct batched actions must diverge: q0={q0} q1={q1}"
        );
        assert_eq!(vec_ops[2]["result"]["closed"], true);

        // 2. Single SimEnv 4D spatial audio oracle RPC.
        let env_create = round_trip(
            &router,
            &[json!({
                "id": 10,
                "method": "env.create",
                "params": { "env": env_spec }
            })],
            WorkerConfig::managed(),
        );
        let env_id = env_create[0]["result"]["env_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let audio_ops = round_trip(
            &router,
            &[
                json!({
                    "id": 11,
                    "method": "env.spatial_audio",
                    "params": { "env_id": env_id, "camera_idx": 0, "sample_rate": 48000, "num_samples": 256 }
                }),
                json!({
                    "id": 12,
                    "method": "env.close",
                    "params": { "env_id": env_id }
                }),
            ],
            WorkerConfig::managed(),
        );
        assert_eq!(audio_ops[0]["ok"], true, "{audio_ops:?}");
        assert_eq!(audio_ops[0]["result"]["channels"], 2);
        assert_eq!(
            audio_ops[0]["result"]["samples_f32"]
                .as_array()
                .unwrap()
                .len(),
            512
        );
        assert!(audio_ops[0]["result"]["peak"].as_f64().unwrap() > 1e-3);
        assert_eq!(audio_ops[1]["result"]["closed"], true);
    }

    #[test]
    fn worker_vec_shm_zero_copy_tensor_bridge_round_trip() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = test_router(tmp.path());
        let urdf = r#"
<robot name="shm_arm">
  <link name="base"/>
  <link name="arm">
    <inertial><origin xyz="0.3 0 0"/><mass value="1.5"/><inertia ixx="0.05" iyy="0.25" izz="0.25"/></inertial>
  </link>
  <joint name="j0" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0 0.5 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.0" upper="2.0" effort="50.0" velocity="10.0"/>
  </joint>
</robot>"#;
        let env_spec = json!({
            "name": "shm_bot",
            "urdf_xml": urdf,
            "fps": 24.0,
            "substeps": 4,
            "max_steps": 16
        });

        let create = round_trip(
            &router,
            &[json!({
                "id": 1,
                "method": "env.vec_create",
                "params": { "env": env_spec, "batch_size": 3 }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(create[0]["ok"], true, "{create:?}");
        let vec_id = create[0]["result"]["vec_id"].as_str().unwrap().to_owned();

        let opened = round_trip(
            &router,
            &[json!({
                "id": 2,
                "method": "env.vec_shm_open",
                "params": { "vec_id": vec_id }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(opened[0]["ok"], true, "{opened:?}");
        let meta = &opened[0]["result"];
        let shm_path = PathBuf::from(meta["path"].as_str().unwrap());
        let batch_size = meta["batch_size"].as_u64().unwrap() as usize;
        let dof = meta["dof"].as_u64().unwrap() as usize;
        let obs_stride = meta["obs_stride"].as_u64().unwrap() as usize;
        let action_offset = meta["action_offset"].as_u64().unwrap();
        let obs_offset = meta["obs_offset"].as_u64().unwrap();
        let total_bytes = meta["total_bytes"].as_u64().unwrap();
        assert_eq!((batch_size, dof, obs_stride), (3, 1, 10));
        assert_eq!(action_offset, 64);
        assert_eq!(obs_offset % 64, 0);
        assert!(shm_path.is_file());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&shm_path)
                .expect("shm metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "SHM file must be 0600, got {mode:o}");
        }

        // Verify KVSH header bytes directly.
        let raw0 = fs::read(&shm_path).expect("read shm");
        assert_eq!(raw0.len() as u64, total_bytes);
        assert_eq!(&raw0[0..4], b"KVSH");
        assert_eq!(u32::from_le_bytes(raw0[4..8].try_into().unwrap()), 1);
        assert_eq!(u64::from_le_bytes(raw0[48..56].try_into().unwrap()), 0);

        // env.vec_reset refreshes the open SHM buffer and advances step_seq -> 1.
        let reset = round_trip(
            &router,
            &[json!({
                "id": 3,
                "method": "env.vec_reset",
                "params": { "vec_id": vec_id, "seeds": [10, 20, 30] }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(reset[0]["ok"], true, "{reset:?}");

        // Write raw LE f64 actions [0.8, -0.8, 0.0] directly into the SHM tensor region.
        {
            let mut f = fs::OpenOptions::new()
                .write(true)
                .open(&shm_path)
                .expect("open shm for actions");
            f.seek(SeekFrom::Start(action_offset)).expect("seek");
            for &act in &[0.8f64, -0.8f64, 0.0f64] {
                f.write_all(&act.to_le_bytes()).expect("write action");
            }
            f.flush().expect("flush");
        }

        // Step via zero-copy SHM trigger (no action/obs JSON payload on the wire).
        let stepped = round_trip(
            &router,
            &[json!({
                "id": 4,
                "method": "env.vec_shm_step",
                "params": { "vec_id": vec_id }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(stepped[0]["ok"], true, "{stepped:?}");
        assert_eq!(stepped[0]["result"]["step_seq"], 2);
        assert_eq!(stepped[0]["result"]["done_count"], 0);

        let raw1 = fs::read(&shm_path).expect("read shm post-step");
        assert_eq!(u64::from_le_bytes(raw1[48..56].try_into().unwrap()), 2);
        let read_obs = |env_idx: usize, col: usize| -> f64 {
            let off = obs_offset as usize + (env_idx * obs_stride + col) * 8;
            f64::from_le_bytes(raw1[off..off + 8].try_into().unwrap())
        };
        let q0 = read_obs(0, 0);
        let q1 = read_obs(1, 0);
        let action_l2_0 = read_obs(0, 2 * dof + 6);
        let done_0 = read_obs(0, 2 * dof + 7);
        assert!(
            q0 > q1,
            "zero-copy SHM binary actions must diverge batched envs: q0={q0}, q1={q1}"
        );
        assert!(
            action_l2_0 > 0.0,
            "expected positive action_l2, got {action_l2_0}"
        );
        assert_eq!(done_0, 0.0);

        // Closing the vec arena automatically tears down and removes the SHM file.
        let closed = round_trip(
            &router,
            &[json!({
                "id": 5,
                "method": "env.vec_close",
                "params": { "vec_id": vec_id }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(closed[0]["ok"], true, "{closed:?}");
        assert_eq!(closed[0]["result"]["closed"], true);
        assert_eq!(closed[0]["result"]["shm_closed"], true);
        assert!(
            !shm_path.exists(),
            "SHM backing file must be unlinked on env.vec_close: {}",
            shm_path.display()
        );
    }

    #[test]
    fn worker_sandbox_blocks_project_gauge_overwrites_even_with_external_base_dir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let external = tempfile::tempdir().expect("external dir");
        let router = test_router(tmp.path());
        let project_gauge = tmp.path().join("project.gauge");
        let before = fs::read_to_string(&project_gauge).expect("read project.gauge");

        let audio_resp = round_trip(
            &router,
            &[json!({
                "id": 1,
                "method": "audio",
                "params": {
                    "baseDir": external.path(),
                    "request": {
                        "op": "render_vocal",
                        "out": project_gauge
                    }
                }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(
            audio_resp[0]["ok"], false,
            "audio RPC must refuse overwriting project.gauge: {audio_resp:?}"
        );
        let audio_err = audio_resp[0]["error"]["message"]
            .as_str()
            .unwrap_or_default();
        assert!(
            !audio_err.contains("parsing audio spec"),
            "audio sandbox test must reach write guard instead of failing serde: {audio_err}"
        );

        let scene_resp = round_trip(
            &router,
            &[json!({
                "id": 2,
                "method": "scene",
                "params": {
                    "baseDir": external.path(),
                    "request": {
                        "op": "build",
                        "name": "evil",
                        "ops": [],
                        "out": project_gauge
                    }
                }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(
            scene_resp[0]["ok"], false,
            "scene RPC must refuse overwriting project.gauge: {scene_resp:?}"
        );

        let dummy_rgb = external.path().join("in.rgb");
        fs::write(&dummy_rgb, vec![0u8; 4 * 4 * 3]).expect("write dummy rgb");
        let pic_resp = round_trip(
            &router,
            &[json!({
                "id": 3,
                "method": "picture",
                "params": {
                    "baseDir": external.path(),
                    "spec": {
                        "op": "mask",
                        "rgb_path": dummy_rgb,
                        "width": 4,
                        "height": 4,
                        "border_frac": 0.1,
                        "threshold": 10.0,
                        "out": project_gauge
                    }
                }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(
            pic_resp[0]["ok"], false,
            "picture RPC must refuse overwriting project.gauge from external baseDir: {pic_resp:?}"
        );
        assert_eq!(
            fs::read_to_string(&project_gauge).expect("re-read project.gauge"),
            before,
            "project.gauge must remain untouched"
        );
    }

    #[cfg(unix)]
    #[test]
    fn worker_connection_drop_cleans_up_vec_shm_and_env_sessions() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let router = test_router(tmp.path());
        let urdf = r#"<?xml version="1.0"?>
<robot name="cleanup_arm">
  <link name="base"/>
  <link name="arm">
    <inertial><origin xyz="0 0.2 0"/><mass value="1.0"/><inertia ixx="0.02" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0 0.5 0"/><axis xyz="0 0 1"/>
    <limit lower="-1.5" upper="1.5" effort="50" velocity="10"/>
  </joint>
</robot>"#;

        let (mut client, mut server) = UnixStream::pair().expect("unix pair");
        let router_clone = router.clone();
        let server_thread = thread::spawn(move || {
            let _ = serve_rw(&router_clone, &mut server, WorkerConfig::managed());
        });

        let mut reader = io::BufReader::new(client.try_clone().expect("clone stream"));
        let mut send_req = |req: Value| -> Value {
            let mut bytes = serde_json::to_vec(&req).expect("json");
            bytes.push(b'\n');
            client.write_all(&bytes).expect("write");
            client.flush().expect("flush");
            let mut line = String::new();
            reader.read_line(&mut line).expect("read");
            serde_json::from_str(&line).expect("parse resp")
        };

        let created = send_req(json!({
            "id": 1,
            "method": "env.vec_create",
            "params": {
                "batch_size": 2,
                "env": {
                    "name": "cleanup_test",
                    "urdf_xml": urdf,
                    "goal_pos": [1.0, 0.5, 0.0],
                    "fps": 30.0,
                    "substeps": 2,
                    "max_steps": 10
                }
            }
        }));
        assert_eq!(created["ok"], true, "{created:?}");
        let vec_id = created["result"]["vec_id"].as_str().unwrap().to_owned();

        let opened = send_req(json!({
            "id": 2,
            "method": "env.vec_shm_open",
            "params": { "vec_id": vec_id }
        }));
        assert_eq!(opened["ok"], true, "{opened:?}");
        let shm_path = PathBuf::from(opened["result"]["path"].as_str().unwrap());
        let obs_offset = opened["result"]["obs_offset"].as_u64().unwrap() as usize;
        let dof = opened["result"]["dof"].as_u64().unwrap() as usize;
        assert!(shm_path.is_file());

        let raw0 = fs::read(&shm_path).expect("read initial shm");
        let goal_dist_0 = f64::from_le_bytes(
            raw0[obs_offset + (2 * dof + 3) * 8..obs_offset + (2 * dof + 4) * 8]
                .try_into()
                .unwrap(),
        );
        assert!(
            goal_dist_0 > 0.1,
            "env.vec_shm_open must populate initial goal_dist, got {goal_dist_0}"
        );

        drop(reader);
        drop(client);
        server_thread.join().expect("server thread exits cleanly");

        assert!(
            !shm_path.exists(),
            "disconnecting client must automatically unlink leaked SHM file {}",
            shm_path.display()
        );
        assert!(
            !vec_env_sessions()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains_key(&vec_id),
            "disconnecting client must remove leaked vec_env session `{vec_id}`"
        );
    }

    #[test]
    fn worker_env_real2sim_and_scene_real2sim_round_trip() {
        let dir = tempfile::tempdir().expect("tempdir");
        fs::write(
            dir.path().join("project.gauge"),
            "gauge 1\nproject name=\"R2S\"\n",
        )
        .unwrap();
        let router = GaugeMcpRouter::new(dir.path(), None).expect("router");

        let urdf = r#"<robot name="r2s"><link name="base"><inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link><link name="arm"><inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link><joint name="j0" type="revolute"><parent link="base"/><child link="arm"/><origin xyz="0 0.2 0"/><axis xyz="0 0 1"/></joint></robot>"#;
        let created = round_trip(
            &router,
            &[json!({
                "id": 1,
                "method": "env.create",
                "params": {
                    "env": {
                        "name": "r2s_test",
                        "urdf_xml": urdf,
                        "fps": 24.0,
                        "substeps": 1,
                        "max_steps": 4
                    }
                }
            })],
            WorkerConfig::managed(),
        );
        assert_eq!(created[0]["ok"], true, "{created:?}");
        let env_id = created[0]["result"]["env_id"].as_str().unwrap().to_owned();

        let ops = round_trip(
            &router,
            &[
                json!({
                    "id": 2,
                    "method": "env.real2sim",
                    "params": {
                        "env_id": env_id,
                        "mode": "source",
                        "grid": [8, 8],
                        "robin_h": 0.2,
                        "sensor": "grid_downsample",
                        "stride": 4,
                        "prior": "irls_sparse",
                        "y_obs": [2.0, 2.0, 2.0, 5.0]
                    }
                }),
                json!({
                    "id": 3,
                    "method": "env.real2sim",
                    "params": {
                        "env_id": env_id,
                        "mode": "conductivity",
                        "grid": [8, 8],
                        "robin_h": 0.2,
                        "sensor": "grid_downsample",
                        "stride": 4,
                        "f_nom": vec![1.0; 64],
                        "y_obs": [4.5, 4.8, 4.9, 5.2],
                        "gn_steps": 2
                    }
                }),
                json!({
                    "id": 4,
                    "method": "env.close",
                    "params": { "env_id": env_id }
                }),
            ],
            WorkerConfig::managed(),
        );
        assert_eq!(ops[0]["ok"], true, "{ops:?}");
        assert!(ops[0]["result"]["pde_rel_residual"].as_f64().unwrap() < 1e-10);
        assert_eq!(
            ops[0]["result"]["u_posterior"].as_array().unwrap().len(),
            64
        );
        assert_eq!(
            ops[0]["result"]["u_uncertainty"].as_array().unwrap().len(),
            64
        );
        assert_eq!(ops[1]["ok"], true, "{ops:?}");
        assert!(ops[1]["result"]["pde_rel_residual"].as_f64().unwrap() < 1e-10);
        assert_eq!(ops[2]["ok"], true, "{ops:?}");

        // Also verify standalone `SceneRequest::Real2Sim` (`op: "real2sim"`) JSON deserialization & execution.
        let req: gauge_engine::world::scene_glb::SceneRequest = serde_json::from_value(json!({
            "op": "real2sim",
            "mode": "source",
            "grid": [8, 8],
            "robin_h": 0.2,
            "sensor": "grid_downsample",
            "stride": 4,
            "prior": "spde_matern",
            "y_obs": [2.0, 2.0, 2.0, 5.0]
        }))
        .expect("parse SceneRequest::Real2Sim");
        let raw = gauge_engine::world::scene_glb::run_scene_request(&req, dir.path())
            .expect("run_scene_request real2sim");
        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert!(parsed["pde_rel_residual"].as_f64().unwrap() < 1e-10);
    }
}
