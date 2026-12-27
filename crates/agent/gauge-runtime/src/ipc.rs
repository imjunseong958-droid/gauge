//! The project-scoped local transport: the endpoint a project's daemon
//! listens on, the request-scoped client, and the JSONL server.

use crate::{
    io_error, kernel, unique_id, Author, EditOp, ErrorCode, RenderJob, RenderQuality, RenderRange,
    RenderStatus, RequestEnvelope, RuntimeError, RuntimeHandle, RuntimeRequest, RuntimeResponse,
    StartRenderOptions, StateSnapshot,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::fs;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::FileTypeExt;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};

#[cfg(windows)]
use crate::named_pipe::{PipeListener, PipeStream};

/// A connection to the project's daemon.
#[cfg(unix)]
type LocalStream = UnixStream;
#[cfg(windows)]
type LocalStream = PipeStream;

/// The largest JSONL request accepted by the local IPC boundary.
pub const MAX_REQUEST_BYTES: usize = 1024 * 1024;

/// Conservative limit for a Unix-domain socket path.  Linux permits 108
/// bytes and macOS permits fewer bytes on some SDKs, so leave room for the
/// terminating NUL and use the same threshold on both platforms.
pub const UNIX_SOCKET_PATH_LIMIT: usize = 100;
#[cfg(unix)]
const SOCKET_FILE: &str = ".gauged.sock";
const CLIENT_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const SERVER_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const CLIENT_STARTUP_TIMEOUT: Duration = Duration::from_secs(5);
/// How often an idle daemon checks whether it has been orphaned.
#[cfg(any(unix, windows))]
const ORPHAN_CHECK_INTERVAL: Duration = Duration::from_secs(1);
/// The operation a client sends to hold the daemon open. It never reaches
/// the runtime: the connection is the lease.
#[cfg(any(unix, windows))]
const HOLD_OPERATION: &str = "hold";
/// How long gauged stays after its last lease closes, so a client that
/// restarts straight away finds it still running.
const LEASE_GRACE: Duration = Duration::from_secs(5);
/// How long gauged stays after its last request when no client leases it,
/// so a run of one-shot commands does not start it every time.
const IDLE_TIMEOUT: Duration = Duration::from_secs(10 * 60);
/// How long a new gauged waits for one on its way out to let go of the
/// project.
#[cfg(any(unix, windows))]
const STARTUP_LOCK_WAIT: Duration = Duration::from_secs(3);
/// How often a lease whose daemon has gone tries to attach again.
#[cfg(any(unix, windows))]
const LEASE_RETRY_INTERVAL: Duration = Duration::from_secs(1);
/// How long a lease leaves a gauged too old to hold before asking again.
#[cfg(any(unix, windows))]
const LEASE_UNSUPPORTED_RETRY: Duration = Duration::from_secs(30);
/// How long a held lease reads before checking whether it was dropped.
#[cfg(any(unix, windows))]
const LEASE_POLL_INTERVAL: Duration = Duration::from_millis(250);
/// How long a lease waits for gauged to answer it.
#[cfg(any(unix, windows))]
const LEASE_ANSWER_TIMEOUT: Duration = Duration::from_secs(2);
#[cfg(any(unix, windows))]
static TEST_RESPONSE_DROPPED: AtomicBool = AtomicBool::new(false);

/// Address for the project-scoped local runtime endpoint.
///
/// A Unix socket on Unix and a named pipe on Windows, each reachable only
/// by the user the daemon runs as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointAddress {
    Unix { path: PathBuf },
    WindowsNamedPipe { name: String },
}

impl EndpointAddress {
    fn for_canonical_directory(directory: &Path) -> Self {
        #[cfg(unix)]
        {
            let direct = directory.join(SOCKET_FILE);
            if unix_path_len(&direct) < UNIX_SOCKET_PATH_LIMIT {
                return Self::Unix { path: direct };
            }
            return Self::Unix {
                path: user_runtime_directory()
                    .join(format!("gauged-{}.sock", project_directory_hash(directory))),
            };
        }

        #[cfg(windows)]
        {
            // Keep the namespace stable and independent of path length.  The
            // pipe's ACL, not its name, keeps other users out.
            return Self::WindowsNamedPipe {
                name: format!(r"\\.\pipe\gauged-{}", project_directory_hash(directory)),
            };
        }

        #[cfg_attr(
            any(unix, windows),
            expect(
                unreachable_code,
                reason = "Unix and Windows each return their endpoint above"
            )
        )]
        Self::WindowsNamedPipe {
            name: format!("gauged-{}", project_directory_hash(directory)),
        }
    }

    pub fn as_path(&self) -> Option<&Path> {
        match self {
            Self::Unix { path } => Some(path),
            Self::WindowsNamedPipe { .. } => None,
        }
    }
}

fn canonical_project_directory(directory: &Path) -> Result<PathBuf, RuntimeError> {
    fs::create_dir_all(directory).map_err(io_error)?;
    gauge_paths::canonicalize(directory).map_err(io_error)
}

#[cfg(unix)]
pub fn unix_path_len(path: &Path) -> usize {
    path.as_os_str().as_encoded_bytes().len()
}

fn project_directory_hash(directory: &Path) -> String {
    let mut hasher = Sha256::new();
    hasher.update(directory.as_os_str().to_string_lossy().as_bytes());
    let digest = hasher.finalize();
    digest[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[cfg(unix)]
pub fn user_runtime_directory() -> PathBuf {
    let directory = std::env::var_os("GAUGE_RUNTIME_DIR")
        .or_else(|| std::env::var_os("XDG_RUNTIME_DIR"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            #[cfg(target_os = "macos")]
            {
                // macOS TMPDIR is already a private per-user runtime root;
                // adding another component can exceed sockaddr_un's limit.
                std::env::temp_dir()
            }
            #[cfg(not(target_os = "macos"))]
            {
                let uid = current_user_id()
                    .map(|uid| uid.to_string())
                    .unwrap_or_else(|| "user".into());
                std::env::temp_dir().join(format!("gauge-runtime-{uid}"))
            }
        });
    let directory = if directory.is_absolute() {
        directory
    } else {
        std::env::current_dir()
            .map(|current| current.join(&directory))
            .unwrap_or(directory)
    };
    // Binding the socket makes the folder again, and says why it cannot.
    let _ = fs::create_dir_all(&directory);
    #[cfg(unix)]
    {
        // Private where it can be; where not, the socket's own mode and the
        // peer check still keep other users out.
        let _ = fs::set_permissions(&directory, fs::Permissions::from_mode(0o700));
    }
    directory
}

#[cfg(all(unix, not(target_os = "macos")))]
#[expect(unsafe_code, reason = "calls libc's geteuid, which std does not wrap")]
fn current_user_id() -> Option<u32> {
    // SAFETY: `geteuid` has no Rust wrapper on the supported Unix targets and
    // does not dereference pointers or depend on process-owned state.
    Some(unsafe { libc::geteuid() })
}

/// Request-scoped client for the project daemon.
///
/// The client owns no project state and never owns the daemon process.  Every
/// request opens a fresh local connection, which keeps a disconnected client
/// from affecting other clients or jobs.  When a binary is configured, the
/// first request that cannot connect starts it and waits for the endpoint to
/// become ready.
#[derive(Clone)]
pub struct RuntimeClient {
    inner: Arc<RuntimeClientInner>,
}

#[derive(Clone)]
struct RuntimeClientInner {
    directory: PathBuf,
    endpoint: EndpointAddress,
    binary: Option<PathBuf>,
    /// Variables a daemon this client starts is given over this process's
    /// environment.
    daemon_env: Vec<(OsString, OsString)>,
    request_timeout: Duration,
    startup_timeout: Duration,
    #[cfg(unix)]
    pool: Arc<Mutex<Option<(LocalStream, Instant)>>>,
}

impl std::fmt::Debug for RuntimeClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RuntimeClient")
            .field("directory", &self.inner.directory)
            .field("endpoint", &self.inner.endpoint)
            .finish_non_exhaustive()
    }
}

/// Why a gauged stopped, from the JSON it writes on stderr, if it said.
#[cfg(any(unix, windows))]
fn stopped_because(said: &Path) -> Option<RuntimeError> {
    let bytes = fs::read(said).ok()?;
    serde_json::from_slice(bytes.trim_ascii()).ok()
}

impl RuntimeClient {
    /// Create a client that connects only to an already-running daemon.
    pub fn new(directory: &Path) -> Result<Self, RuntimeError> {
        Self::with_binary(directory, None)
    }

    /// Create a client that connects first and starts `binary` only when no
    /// daemon is listening.  The spawned process is intentionally detached
    /// from the client lifetime; dropping this value never kills `gauged`.  The
    /// daemon exits on its own once nothing holds it (see [`run_ipc`]); the
    /// next request starts it again.
    pub fn connect_or_spawn(directory: &Path, binary: Option<&Path>) -> Result<Self, RuntimeError> {
        Self::with_binary(directory, binary)
    }

    fn with_binary(directory: &Path, binary: Option<&Path>) -> Result<Self, RuntimeError> {
        let directory = canonical_project_directory(directory)?;
        let endpoint = EndpointAddress::for_canonical_directory(&directory);
        Ok(Self {
            inner: Arc::new(RuntimeClientInner {
                directory,
                endpoint,
                binary: binary.map(Path::to_path_buf),
                daemon_env: Vec::new(),
                request_timeout: CLIENT_REQUEST_TIMEOUT,
                startup_timeout: CLIENT_STARTUP_TIMEOUT,
                #[cfg(unix)]
                pool: Arc::new(Mutex::new(None)),
            }),
        })
    }

    /// This client, waiting up to `timeout` for each answer instead of 10
    /// seconds, for requests that do slow work inside gauged, such as a git
    /// merge.
    pub fn with_request_timeout(self, timeout: Duration) -> Self {
        let mut inner = Arc::unwrap_or_clone(self.inner);
        inner.request_timeout = timeout;
        Self {
            inner: Arc::new(inner),
        }
    }

    /// This client, waiting up to `timeout` for a freshly spawned gauged to
    /// accept its first connection instead of 5 seconds. The one gauged it
    /// starts in place of one that gave up is waited for as long again.
    pub fn with_startup_timeout(self, timeout: Duration) -> Self {
        let mut inner = Arc::unwrap_or_clone(self.inner);
        inner.startup_timeout = timeout;
        Self {
            inner: Arc::new(inner),
        }
    }

    /// This client, starting a daemon with `vars` set in its environment over
    /// this process's: what a host hands gauged, and the git it runs, without
    /// changing its own environment. A daemon already listening keeps the
    /// environment it was started with.
    pub fn with_daemon_env<K, V>(self, vars: impl IntoIterator<Item = (K, V)>) -> Self
    where
        K: Into<OsString>,
        V: Into<OsString>,
    {
        let mut inner = Arc::unwrap_or_clone(self.inner);
        inner.daemon_env.extend(
            vars.into_iter()
                .map(|(name, value)| (name.into(), value.into())),
        );
        Self {
            inner: Arc::new(inner),
        }
    }

    /// The longest this client waits for an answer.
    pub fn request_timeout(&self) -> Duration {
        self.inner.request_timeout
    }

    /// Return the canonical project directory used by this client.
    pub fn directory(&self) -> &Path {
        &self.inner.directory
    }

    /// Return the derived project-scoped endpoint.
    pub fn endpoint(&self) -> &EndpointAddress {
        &self.inner.endpoint
    }

    /// Hold the project's daemon open until the returned lease is dropped.
    ///
    /// The lease never starts gauged, so it cannot make a deleted project
    /// folder again: it attaches to a daemon a request has started, and
    /// attaches again within a second once a later request starts another.
    /// The OS closes its connection when this process ends, however it
    /// ends, so a lease cannot outlive its client.
    pub fn hold(&self) -> RuntimeLease {
        let state = Arc::new(LeaseState::default());
        #[cfg(any(unix, windows))]
        let thread = {
            let client = self.clone();
            let state = state.clone();
            // Without a thread the lease holds nothing, and gauged falls
            // back on its idle timeout.
            thread::Builder::new()
                .name("gauge-lease".into())
                .spawn(move || client.keep_lease(&state))
                .ok()
        };
        #[cfg(not(any(unix, windows)))]
        let thread = None;
        RuntimeLease { state, thread }
    }

    /// Send one versioned request over a fresh connection.
    pub fn request(&self, request: RuntimeRequest) -> Result<RuntimeResponse, RuntimeError> {
        let retryable = request_has_stable_idempotency_key(&request);
        match self.request_attempt(&request) {
            Ok(response) => Ok(response),
            // Reading again changes nothing. A gauged that exited as this
            // connected has gone by now, so the retry starts another; one
            // that could not be started is not tried twice.
            Err(Failed {
                connected: true,
                error,
            }) if request_is_read_only(&request)
                && matches!(
                    error.code,
                    ErrorCode::IpcError | ErrorCode::RuntimeUnavailable
                ) =>
            {
                self.request_once(&request)
            }
            Err(Failed { error, .. }) if retryable && error.is_transport() => {
                // The first request may have committed before its response
                // was lost.  Re-read authoritative state before retrying so
                // the caller observes a current revision and the retry can
                // safely resolve through the durable receipt.
                self.request_once(&RuntimeRequest::GetState { sequence: None })
                    .map_err(|_| error.clone())?;
                self.request_once(&request)
            }
            Err(Failed { error, .. }) => Err(error),
        }
    }

    /// The documents before and after a pending proposal, with media paths
    /// resolved for a renderer.
    pub fn proposal_documents(&self, proposal_id: &str) -> Result<(String, String), RuntimeError> {
        match self.request(RuntimeRequest::GetProposalDocuments {
            proposal_id: proposal_id.to_owned(),
        })? {
            RuntimeResponse::ProposalDocuments { before, after } => Ok((before, after)),
            _ => Err(unexpected_response("proposal-documents")),
        }
    }

    pub fn get_state(&self) -> Result<StateSnapshot, RuntimeError> {
        self.get_state_for(None)
    }

    /// The change the project's state is at once it is other than `after` (the number gauged
    /// last answered), or once `timeout` has passed (at most [`crate::MAX_WAIT_CHANGE`]); with
    /// no `after`, the one it is at now. It waits at most half the time this client gives an
    /// answer. A gauged too old to tell refuses it as `UNKNOWN_OPERATION`.
    pub fn wait_change(&self, after: Option<u64>, timeout: Duration) -> Result<u64, RuntimeError> {
        let timeout_ms = timeout
            .min(crate::MAX_WAIT_CHANGE)
            .min(self.inner.request_timeout / 2)
            .as_millis() as u64;
        match self.request(RuntimeRequest::WaitChange { after, timeout_ms })? {
            RuntimeResponse::Change(change) => Ok(change),
            _ => Err(unexpected_response("change")),
        }
    }

    /// Authoritative project state with `timeline` and `duration` projected for `sequence`
    /// (or the first sequence when `None`).
    pub fn get_state_for(&self, sequence: Option<&str>) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::GetState {
            sequence: sequence.map(str::to_owned),
        })?)
    }

    /// The canonical `.gauge` document and the revision it describes.
    pub fn get_document(&self, annotated: bool) -> Result<(u64, String), RuntimeError> {
        match self.request(RuntimeRequest::GetDocument { annotated })? {
            RuntimeResponse::Document { revision, document } => Ok((revision, document)),
            _ => Err(unexpected_response("document")),
        }
    }

    /// Query 4-class Geometry Spreadsheet summaries for procedural `gen=mesh@1` clips.
    pub fn get_geo_spreadsheet(
        &self,
        sequence: Option<&str>,
        clip: Option<&str>,
        at_flicks: i64,
        max_rows: usize,
    ) -> Result<
        (
            u64,
            std::collections::BTreeMap<String, gauge_model::GeoSpreadsheet>,
        ),
        RuntimeError,
    > {
        match self.request(RuntimeRequest::GetGeoSpreadsheet {
            sequence: sequence.map(str::to_owned),
            clip: clip.map(str::to_owned),
            at_flicks,
            max_rows,
        })? {
            RuntimeResponse::GeoSpreadsheet { revision, clips } => Ok((revision, clips)),
            _ => Err(unexpected_response("geoSpreadsheet")),
        }
    }

    pub fn apply_script_request(
        &self,
        actor: &str,
        key: &str,
        script: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::ApplyScript {
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            base_revision,
            script: script.to_owned(),
        })?)
    }

    pub fn apply_ops_request(
        &self,
        actor: &str,
        key: &str,
        ops: Vec<EditOp>,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::ApplyOps {
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            base_revision,
            ops,
        })?)
    }

    /// Stage `script` as a proposal that keeps `source` as the script it
    /// was written as, when that is not `script` itself.
    pub fn stage_script_proposal(
        &self,
        request_key: &str,
        base_revision: u64,
        script: &str,
        source: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::StageScriptProposal {
            request_key: request_key.to_owned(),
            base_revision,
            script: script.to_owned(),
            source: source.map(str::to_owned),
            author: None,
            revises: None,
            files: Vec::new(),
            by_session: None,
        })?)
    }

    /// Stage `script` as a proposal by `author`, beside the ones already
    /// open; with `revises`, as the next version of that open proposal.
    pub fn stage_script_proposal_by(
        &self,
        request_key: &str,
        base_revision: u64,
        script: &str,
        source: Option<&str>,
        author: &Author,
        revises: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.stage_proposal_writing(
            request_key,
            base_revision,
            script,
            source,
            author,
            revises,
            &[],
        )
    }

    /// [`stage_script_proposal_by`](Self::stage_script_proposal_by), for a proposal that also
    /// writes `files` besides the document when it is accepted, each blob already in the
    /// project's content store ([`crate::cas`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "the fields of one staging request"
    )]
    pub fn stage_proposal_writing(
        &self,
        request_key: &str,
        base_revision: u64,
        script: &str,
        source: Option<&str>,
        author: &Author,
        revises: Option<&str>,
        files: &[crate::FileChange],
    ) -> Result<StateSnapshot, RuntimeError> {
        self.stage_proposal_writing_by(
            request_key,
            base_revision,
            script,
            source,
            author,
            revises,
            files,
            None,
        )
    }

    /// [`stage_proposal_writing`](Self::stage_proposal_writing), asked by the agent of the
    /// session `by`, which gauged holds the proposal to and lets revise only its own.
    #[expect(
        clippy::too_many_arguments,
        reason = "the fields of one staging request"
    )]
    pub fn stage_proposal_writing_by(
        &self,
        request_key: &str,
        base_revision: u64,
        script: &str,
        source: Option<&str>,
        author: &Author,
        revises: Option<&str>,
        files: &[crate::FileChange],
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::StageScriptProposal {
            request_key: request_key.to_owned(),
            base_revision,
            script: script.to_owned(),
            source: source.map(str::to_owned),
            author: Some(author.clone()),
            revises: revises.map(str::to_owned),
            files: files.to_vec(),
            by_session: by.map(str::to_owned),
        })?)
    }

    /// Bring the stale open proposal `proposal_id` onto the project at
    /// `base_revision`, as its next version
    /// ([`RuntimeRequest::ForwardProposal`]).
    pub fn forward_proposal(
        &self,
        request_key: &str,
        base_revision: u64,
        proposal_id: &str,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.forward_proposal_by(request_key, base_revision, proposal_id, None)
    }

    /// [`forward_proposal`](Self::forward_proposal), asked by the agent of the session `by`.
    pub fn forward_proposal_by(
        &self,
        request_key: &str,
        base_revision: u64,
        proposal_id: &str,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::ForwardProposal {
            proposal_id: proposal_id.to_owned(),
            request_key: request_key.to_owned(),
            base_revision,
            by_session: by.map(str::to_owned),
        })?)
    }

    /// Load a `project.gauge` changed outside gauged as one revision.
    pub fn import_projection_request(
        &self,
        actor: &str,
        key: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::ImportProjection {
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            base_revision,
        })?)
    }

    /// Write the authoritative project over a `project.gauge` changed
    /// outside gauged.
    pub fn repair_projection(&self) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::RepairProjection)?)
    }

    /// Commit local edits and merge the fetched upstream branch; the state
    /// after it and what it did.
    pub fn collab_integrate(
        &self,
        actor: &str,
        key: &str,
        message: Option<&str>,
    ) -> Result<(StateSnapshot, Value), RuntimeError> {
        expect_collab(self.request(RuntimeRequest::CollabIntegrate {
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            message: message.map(str::to_owned),
        })?)
    }

    /// Commit local edits and switch to `branch`, creating it when `create`.
    pub fn collab_switch(
        &self,
        actor: &str,
        key: &str,
        branch: &str,
        create: bool,
        message: Option<&str>,
    ) -> Result<(StateSnapshot, Value), RuntimeError> {
        expect_collab(self.request(RuntimeRequest::CollabSwitch {
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            branch: branch.to_owned(),
            create,
            message: message.map(str::to_owned),
        })?)
    }

    pub fn undo_request(
        &self,
        actor: &str,
        key: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.undo_request_by(actor, key, base_revision, None)
    }

    /// Undo the last step, asked by the agent of the session `by`: gauged refuses unless that
    /// session took it.
    pub fn undo_request_by(
        &self,
        actor: &str,
        key: &str,
        base_revision: u64,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::Undo {
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            base_revision,
            by_session: by.map(str::to_owned),
        })?)
    }

    pub fn redo_request(
        &self,
        actor: &str,
        key: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.redo_request_by(actor, key, base_revision, None)
    }

    /// Redo the last undone step, asked by the agent of the session `by`: gauged refuses unless
    /// that session undid it.
    pub fn redo_request_by(
        &self,
        actor: &str,
        key: &str,
        base_revision: u64,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::Redo {
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            base_revision,
            by_session: by.map(str::to_owned),
        })?)
    }

    pub fn import_media_request(
        &self,
        actor: &str,
        key: &str,
        path: &str,
        base_revision: u64,
    ) -> Result<(StateSnapshot, String, String), RuntimeError> {
        self.import_request(actor, key, path, base_revision, false)
    }

    /// Add the file at `path` as media, without cutting it into the program.
    pub fn add_media_request(
        &self,
        actor: &str,
        key: &str,
        path: &str,
        base_revision: u64,
    ) -> Result<(StateSnapshot, String, String), RuntimeError> {
        self.import_request(actor, key, path, base_revision, true)
    }

    fn import_request(
        &self,
        actor: &str,
        key: &str,
        path: &str,
        base_revision: u64,
        media_only: bool,
    ) -> Result<(StateSnapshot, String, String), RuntimeError> {
        match self.request(RuntimeRequest::Import {
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            base_revision,
            path: path.to_owned(),
            media_only,
        })? {
            RuntimeResponse::Import {
                state,
                media_id,
                clip_id,
            } => Ok((state, media_id, clip_id)),
            _ => Err(unexpected_response("import")),
        }
    }

    /// Swap the file behind `media` for the one at `path`, keeping every
    /// clip's timing.
    pub fn replace_media_request(
        &self,
        actor: &str,
        key: &str,
        media: &str,
        path: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::ReplaceMedia {
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            base_revision,
            media: media.to_owned(),
            path: path.to_owned(),
        })?)
    }

    /// Queue a render job of the project, or of what a pending `proposal`
    /// would make of it. The returned document is what to render.
    pub fn start_render_range(
        &self,
        quality: RenderQuality,
        range: Option<RenderRange>,
        proposal: Option<&str>,
        sequence: Option<&str>,
    ) -> Result<(RenderJob, String, PathBuf), RuntimeError> {
        self.start_render_with(&StartRenderOptions {
            quality,
            range,
            proposal: proposal.map(str::to_owned),
            sequence: sequence.map(str::to_owned),
            ..StartRenderOptions::default()
        })
    }

    /// Queue a render job as `options` describe it: its quality and codec
    /// (a ProRes 422 HQ master, a review copy), where its file goes, and its
    /// name. Returns the job, the document to render, and the file to write;
    /// [`crate::run_render_job`] renders it.
    pub fn start_render_with(
        &self,
        options: &StartRenderOptions,
    ) -> Result<(RenderJob, String, PathBuf), RuntimeError> {
        let (start, duration) = options
            .range
            .as_ref()
            .map(|range| (Some(range.start), Some(range.duration)))
            .unwrap_or((None, None));
        match self.request(RuntimeRequest::StartRender {
            quality: options.quality.clone(),
            start,
            duration,
            proposal_id: options.proposal.clone(),
            sequence: options.sequence.clone(),
            codec: options.codec.clone(),
            output: options.output.clone(),
            name: options.name.clone(),
        })? {
            RuntimeResponse::RenderStarted {
                job,
                document,
                output,
            } => Ok((job, document, output)),
            _ => Err(unexpected_response("render-start")),
        }
    }

    /// Every render job kept: queued, running, and the newest finished,
    /// oldest first.
    pub fn list_renders(&self) -> Result<Vec<RenderJob>, RuntimeError> {
        match self.request(RuntimeRequest::ListRenders)? {
            RuntimeResponse::RenderJobs(jobs) => Ok(jobs),
            _ => Err(unexpected_response("render-jobs")),
        }
    }

    pub fn render_job(&self, job_id: &str) -> Result<RenderJob, RuntimeError> {
        expect_job(self.request(RuntimeRequest::GetRender {
            job_id: job_id.to_owned(),
        })?)
    }

    pub fn update_job(
        &self,
        job_id: &str,
        status: RenderStatus,
        error: Option<String>,
        output_url: Option<String>,
    ) -> Result<(), RuntimeError> {
        self.update_job_with_progress(job_id, status, error, output_url, None)
    }

    pub fn update_job_with_progress(
        &self,
        job_id: &str,
        status: RenderStatus,
        error: Option<String>,
        output_url: Option<String>,
        progress: Option<f64>,
    ) -> Result<(), RuntimeError> {
        match self.request(RuntimeRequest::UpdateJob {
            job_id: job_id.to_owned(),
            status,
            error,
            output_url,
            progress,
        })? {
            RuntimeResponse::Empty => Ok(()),
            _ => Err(unexpected_response("empty")),
        }
    }

    pub fn cancel_render(&self, job_id: &str) -> Result<RenderJob, RuntimeError> {
        expect_job(self.request(RuntimeRequest::CancelRender {
            job_id: job_id.to_owned(),
        })?)
    }

    pub fn accept_proposal(
        &self,
        proposal_id: &str,
        actor: &str,
        key: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.accept_proposal_by(proposal_id, actor, key, base_revision, None)
    }

    /// Accept `proposal_id`, asked by the agent of the session `by`: gauged refuses, under its
    /// lock, unless that session staged it, `proposal_id` is its newest version and none of
    /// it was brought forward.
    pub fn accept_proposal_by(
        &self,
        proposal_id: &str,
        actor: &str,
        key: &str,
        base_revision: u64,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::AcceptProposal {
            proposal_id: proposal_id.to_owned(),
            actor: actor.to_owned(),
            idempotency_key: key.to_owned(),
            base_revision,
            by_session: by.map(str::to_owned),
        })?)
    }

    pub fn reject_proposal(&self, proposal_id: &str) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::RejectProposal {
            proposal_id: proposal_id.to_owned(),
            actor: None,
            idempotency_key: None,
            base_revision: None,
            by_session: None,
        })?)
    }

    pub fn reject_proposal_request(
        &self,
        proposal_id: &str,
        actor: &str,
        key: &str,
        base_revision: u64,
    ) -> Result<StateSnapshot, RuntimeError> {
        self.reject_proposal_request_by(proposal_id, actor, key, base_revision, None)
    }

    /// Reject `proposal_id`, asked by the agent of the session `by`: gauged refuses, under its
    /// lock, unless that session staged it and `proposal_id` is its newest version.
    pub fn reject_proposal_request_by(
        &self,
        proposal_id: &str,
        actor: &str,
        key: &str,
        base_revision: u64,
        by: Option<&str>,
    ) -> Result<StateSnapshot, RuntimeError> {
        expect_state(self.request(RuntimeRequest::RejectProposal {
            proposal_id: proposal_id.to_owned(),
            actor: Some(actor.to_owned()),
            idempotency_key: Some(key.to_owned()),
            base_revision: Some(base_revision),
            by_session: by.map(str::to_owned),
        })?)
    }

    fn request_once(&self, request: &RuntimeRequest) -> Result<RuntimeResponse, RuntimeError> {
        self.request_attempt(request).map_err(|failed| failed.error)
    }

    #[cfg(any(unix, windows))]
    fn request_attempt(&self, request: &RuntimeRequest) -> Result<RuntimeResponse, Failed> {
        let envelope = RequestEnvelope::new(format!("request-{}", unique_id()), request.clone());
        let mut payload = serde_json::to_vec(&envelope)
            .map_err(|error| RuntimeError::new(ErrorCode::SerializeError, error.to_string()))
            .map_err(Failed::unconnected)?;
        payload.push(b'\n');
        if payload.len() > MAX_REQUEST_BYTES {
            return Err(Failed::unconnected(RuntimeError::new(
                ErrorCode::RequestTooLarge,
                format!("request exceeds {MAX_REQUEST_BYTES} bytes"),
            )));
        }
        #[cfg(unix)]
        {
            const POOL_TTL: Duration = Duration::from_millis(1500);
            let cached = self
                .inner
                .pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .filter(|(_, used_at)| used_at.elapsed() < POOL_TTL)
                .map(|(stream, _)| stream);
            if let Some(mut stream) = cached {
                match self.exchange(&mut stream, &payload, &envelope.id) {
                    Ok(response) => {
                        *self
                            .inner
                            .pool
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner) =
                            Some((stream, Instant::now()));
                        return Ok(response);
                    }
                    Err(error) if error.code == ErrorCode::IpcError => {
                        // Server closed idle keep-alive socket or restarted; reconnect cleanly.
                    }
                    Err(error) => {
                        return Err(Failed {
                            connected: true,
                            error,
                        });
                    }
                }
            }
        }
        let mut stream = self.connect_or_start().map_err(Failed::unconnected)?;
        let response = self
            .exchange(&mut stream, &payload, &envelope.id)
            .map_err(|error| Failed {
                connected: true,
                error,
            })?;
        #[cfg(unix)]
        {
            *self
                .inner
                .pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some((stream, Instant::now()));
        }
        Ok(response)
    }

    /// Send `payload` on `stream` and read the response to request `id`.
    #[cfg(any(unix, windows))]
    fn exchange(
        &self,
        stream: &mut LocalStream,
        payload: &[u8],
        id: &str,
    ) -> Result<RuntimeResponse, RuntimeError> {
        stream
            .set_read_timeout(Some(self.inner.request_timeout))
            .map_err(ipc_error)?;
        stream
            .set_write_timeout(Some(self.inner.request_timeout))
            .map_err(ipc_error)?;
        stream.write_all(payload).map_err(ipc_error)?;
        stream.flush().map_err(ipc_error)?;
        let line = read_bounded_line(stream)?;
        let value: Value = serde_json::from_slice(&line)
            .map_err(|error| RuntimeError::new(ErrorCode::InvalidJson, error.to_string()))?;
        decode_response(&value, id)
    }

    #[cfg(any(unix, windows))]
    fn connect_or_start(&self) -> Result<LocalStream, RuntimeError> {
        match self.connect_once() {
            Ok(stream) => return Ok(stream),
            Err(error) if error.code == ErrorCode::IpcPermissionDenied => return Err(error),
            Err(_) => {}
        }
        let binary = self.inner.binary.as_ref().ok_or_else(|| {
            RuntimeError::new(
                ErrorCode::RuntimeUnavailable,
                format!("no gauged daemon is listening at {}", self.endpoint_label()),
            )
        })?;
        let (mut child, mut said) = self.spawn_daemon(binary)?;
        let mut respawned = false;
        let mut deadline = std::time::Instant::now() + self.inner.startup_timeout;
        let result = loop {
            match self.connect_once() {
                Ok(stream) => break Ok(stream),
                Err(error) if std::time::Instant::now() < deadline => {
                    // A competing client may have started the daemon, or the
                    // child may still be loading its checkpoint.
                    if error.code == ErrorCode::IpcPermissionDenied {
                        break Err(error);
                    }
                    if matches!(child.try_wait(), Ok(Some(_))) {
                        // A document it cannot read stays so, and says why:
                        // waiting cannot help, and that is what to show.
                        if let Some(stopped) = stopped_because(&said)
                            .filter(|stopped| stopped.code == ErrorCode::InvalidProject)
                        {
                            break Err(stopped);
                        }
                        // A gauged on its way out can hold the project longer
                        // than the child waits for it; start one more once.
                        if !respawned {
                            respawned = true;
                            // The last start's stderr; one left in the temp
                            // folder harms nothing.
                            let _ = fs::remove_file(&said);
                            (child, said) = match self.spawn_daemon(binary) {
                                Ok(next) => next,
                                Err(error) => {
                                    said = PathBuf::new();
                                    break Err(error);
                                }
                            };
                            // It has as long to become ready as the first had. What
                            // the first left can be less than a start takes: it waits
                            // `STARTUP_LOCK_WAIT` for the project before it gives up.
                            deadline = std::time::Instant::now() + self.inner.startup_timeout;
                        }
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                Err(error) => {
                    break Err(stopped_because(&said).unwrap_or_else(|| {
                        RuntimeError::new(
                            ErrorCode::RuntimeUnavailable,
                            format!("gauged did not become ready: {}", error.message),
                        )
                    }));
                }
            }
        };
        // Gone from the folder while gauged may still hold it open, which is fine.
        let _ = fs::remove_file(&said);
        // gauged exits once it is idle, while this process may live on; reap
        // it then so it does not linger as a zombie. With no thread to wait
        // for it, it is reaped when this process ends.
        let _ = thread::Builder::new()
            .name("gauged-reaper".into())
            .spawn(move || child.wait());
        result
    }

    /// Start gauged, and the file its stderr goes to: it says there why it
    /// cannot run at all, as JSON. A file and not a pipe, since gauged outlives
    /// this client, and would be left writing to a pipe with nobody on it.
    #[cfg(any(unix, windows))]
    fn spawn_daemon(&self, binary: &Path) -> Result<(std::process::Child, PathBuf), RuntimeError> {
        let said = std::env::temp_dir().join(format!(
            "gauged-{}-{:016x}.stderr",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |since| since.as_nanos() as u64)
        ));
        let stderr = fs::File::create(&said).map_or_else(|_| Stdio::null(), Stdio::from);
        let mut command = Command::new(binary);
        command
            .arg("--dir")
            .arg(&self.inner.directory)
            .envs(
                self.inner
                    .daemon_env
                    .iter()
                    .map(|(name, value)| (name, value)),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr);
        // gauged outlives the client that starts it, so it leaves the client's
        // process group, or its job on Windows, rather than end with it: the
        // client may be a sidecar, as the gauge-mcp Claude Code starts for a
        // turn is, and a stopped turn stops its whole group.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        #[cfg(windows)]
        use windows_sys::Win32::System::Threading::{CREATE_BREAKAWAY_FROM_JOB, CREATE_NO_WINDOW};
        #[cfg(windows)]
        let mut breakaway = true;
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // gauged is a console program; started from the editor it would
            // otherwise open a console window of its own.
            command.creation_flags(CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB);
        }
        // A binary just written can stay busy for a moment: a process another
        // thread is forking holds it open for writing until its exec.
        let mut busy = 0;
        loop {
            #[expect(
                clippy::disallowed_methods,
                reason = "deliberately detached: gauged outlives the client that starts it, so it is no sidecar of that client's"
            )]
            let started = command.spawn();
            match started {
                // In a job that lets nothing leave it, gauged starts in it.
                #[cfg(windows)]
                Err(error) if breakaway && error.kind() == std::io::ErrorKind::PermissionDenied => {
                    use std::os::windows::process::CommandExt;
                    breakaway = false;
                    command.creation_flags(CREATE_NO_WINDOW);
                }
                Err(error)
                    if error.kind() == std::io::ErrorKind::ExecutableFileBusy && busy < 25 =>
                {
                    busy += 1;
                    std::thread::sleep(Duration::from_millis(20));
                }
                result => {
                    let child = result.map_err(|error| {
                        // Empty, as nothing started to write to it.
                        let _ = fs::remove_file(&said);
                        RuntimeError::new(
                            ErrorCode::RuntimeUnavailable,
                            format!("failed to start gauged at {}: {error}", binary.display()),
                        )
                    })?;
                    return Ok((child, said));
                }
            }
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn request_attempt(&self, _request: &RuntimeRequest) -> Result<RuntimeResponse, Failed> {
        Err(Failed::unconnected(RuntimeError::new(
            ErrorCode::IpcUnsupported,
            "no local transport on this platform",
        )))
    }

    #[cfg(any(unix, windows))]
    fn connect_once(&self) -> Result<LocalStream, RuntimeError> {
        self.connect_within(self.inner.request_timeout)
    }

    /// Connect to a running daemon, waiting up to `timeout` for a free
    /// pipe instance on Windows.
    #[cfg(unix)]
    fn connect_within(&self, _timeout: Duration) -> Result<UnixStream, RuntimeError> {
        let path = self.inner.endpoint.as_path().ok_or_else(|| {
            RuntimeError::new(ErrorCode::IpcUnsupported, "endpoint is not Unix IPC")
        })?;
        UnixStream::connect(path).map_err(|error| {
            let code = match error.kind() {
                std::io::ErrorKind::PermissionDenied => ErrorCode::IpcPermissionDenied,
                _ => ErrorCode::IpcConnectError,
            };
            RuntimeError::new(
                code,
                format!("cannot connect to {}: {error}", path.display()),
            )
        })
    }

    #[cfg(windows)]
    fn connect_within(&self, timeout: Duration) -> Result<PipeStream, RuntimeError> {
        let EndpointAddress::WindowsNamedPipe { name } = &self.inner.endpoint else {
            return Err(RuntimeError::new(
                ErrorCode::IpcUnsupported,
                "endpoint is not a named pipe",
            ));
        };
        crate::named_pipe::connect(name, timeout).map_err(|error| {
            let code = match error.kind() {
                std::io::ErrorKind::PermissionDenied => ErrorCode::IpcPermissionDenied,
                _ => ErrorCode::IpcConnectError,
            };
            RuntimeError::new(code, format!("cannot connect to {name}: {error}"))
        })
    }

    #[cfg(any(unix, windows))]
    fn endpoint_label(&self) -> String {
        match &self.inner.endpoint {
            EndpointAddress::Unix { path } => path.display().to_string(),
            EndpointAddress::WindowsNamedPipe { name } => name.clone(),
        }
    }

    /// Keep a lease on whichever daemon is running until it is dropped.
    #[cfg(any(unix, windows))]
    fn keep_lease(&self, state: &LeaseState) {
        let stop = &state.stop;
        while !stop.load(Ordering::Acquire) {
            let retry = match self.attach_lease() {
                Ok(mut stream) => {
                    state.held.store(true, Ordering::Release);
                    wait_while_held(&mut stream, stop);
                    state.held.store(false, Ordering::Release);
                    LEASE_RETRY_INTERVAL
                }
                // An older gauged lives until its folder goes, so there is
                // nothing to hold; ask again in case a newer one replaces it.
                Err(error) if error.code == ErrorCode::UnknownOperation => LEASE_UNSUPPORTED_RETRY,
                Err(_) => LEASE_RETRY_INTERVAL,
            };
            let deadline = Instant::now() + retry;
            while !stop.load(Ordering::Acquire) && Instant::now() < deadline {
                thread::sleep(LEASE_POLL_INTERVAL.min(deadline - Instant::now()));
            }
        }
    }

    /// Open a lease on the running daemon, never starting one.
    #[cfg(any(unix, windows))]
    fn attach_lease(&self) -> Result<LocalStream, RuntimeError> {
        let id = format!("lease-{}", unique_id());
        let mut line = serde_json::to_vec(&json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "operation": HOLD_OPERATION,
        }))
        .map_err(|error| RuntimeError::new(ErrorCode::SerializeError, error.to_string()))?;
        line.push(b'\n');
        let mut stream = self.connect_within(LEASE_ANSWER_TIMEOUT)?;
        stream
            .set_read_timeout(Some(LEASE_ANSWER_TIMEOUT))
            .map_err(ipc_error)?;
        stream
            .set_write_timeout(Some(LEASE_ANSWER_TIMEOUT))
            .map_err(ipc_error)?;
        stream.write_all(&line).map_err(ipc_error)?;
        stream.flush().map_err(ipc_error)?;
        let answer = read_bounded_line(&mut stream)?;
        let value: Value = serde_json::from_slice(&answer)
            .map_err(|error| RuntimeError::new(ErrorCode::InvalidJson, error.to_string()))?;
        decode_response(&value, &id)?;
        // Short reads, so a dropped lease stops promptly.
        stream
            .set_read_timeout(Some(LEASE_POLL_INTERVAL))
            .map_err(ipc_error)?;
        Ok(stream)
    }
}

/// Holds a project's daemon open while it lives; see [`RuntimeClient::hold`].
/// Dropping it lets the daemon go once nothing else needs it.
pub struct RuntimeLease {
    state: Arc<LeaseState>,
    thread: Option<thread::JoinHandle<()>>,
}

#[derive(Default)]
struct LeaseState {
    stop: AtomicBool,
    held: AtomicBool,
}

impl RuntimeLease {
    /// Whether a running daemon holds this lease right now.
    pub fn is_held(&self) -> bool {
        self.state.held.load(Ordering::Acquire)
    }
}

impl std::fmt::Debug for RuntimeLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RuntimeLease")
            .field("held", &self.is_held())
            .finish()
    }
}

impl Drop for RuntimeLease {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            // One that panicked has stopped holding the lease all the same.
            let _ = thread.join();
        }
    }
}

/// Wait while the daemon holds the lease open, until it goes or `stop` is
/// set.
#[cfg(any(unix, windows))]
fn wait_while_held<R: Read>(stream: &mut R, stop: &AtomicBool) {
    let mut buffer = [0_u8; 64];
    while !stop.load(Ordering::Acquire) {
        match stream.read(&mut buffer) {
            Ok(0) => return,
            Ok(_) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::Interrupted
                ) => {}
            Err(_) => return,
        }
    }
}

/// A request that failed, and whether it reached a daemon first.
struct Failed {
    connected: bool,
    error: RuntimeError,
}

impl Failed {
    fn unconnected(error: RuntimeError) -> Self {
        Self {
            connected: false,
            error,
        }
    }
}

fn request_is_read_only(request: &RuntimeRequest) -> bool {
    matches!(
        request,
        RuntimeRequest::GetState { .. }
            | RuntimeRequest::GetDocument { .. }
            | RuntimeRequest::GetGeoSpreadsheet { .. }
            | RuntimeRequest::GetProposalDocuments { .. }
            | RuntimeRequest::GetRender { .. }
            | RuntimeRequest::ListRenders
            | RuntimeRequest::WaitChange { .. }
    )
}

fn request_has_stable_idempotency_key(request: &RuntimeRequest) -> bool {
    match request {
        RuntimeRequest::ApplyScript {
            idempotency_key, ..
        }
        | RuntimeRequest::ApplyOps {
            idempotency_key, ..
        }
        | RuntimeRequest::Undo {
            idempotency_key, ..
        }
        | RuntimeRequest::Redo {
            idempotency_key, ..
        }
        | RuntimeRequest::Import {
            idempotency_key, ..
        }
        | RuntimeRequest::ReplaceMedia {
            idempotency_key, ..
        }
        | RuntimeRequest::ImportProjection {
            idempotency_key, ..
        }
        // Git converges: committing and merging again after a lost
        // response changes nothing more.
        | RuntimeRequest::CollabIntegrate {
            idempotency_key, ..
        }
        | RuntimeRequest::CollabSwitch {
            idempotency_key, ..
        }
        | RuntimeRequest::AcceptProposal {
            idempotency_key, ..
        } => !idempotency_key.trim().is_empty(),
        // Staging has a request key, but it is not backed by the durable
        // operation-receipt table. A lost response is therefore ambiguous
        // and must not be replayed automatically.
        RuntimeRequest::StageScriptProposal { .. } | RuntimeRequest::ForwardProposal { .. } => false,
        RuntimeRequest::RejectProposal {
            idempotency_key: Some(idempotency_key),
            ..
        } => !idempotency_key.trim().is_empty(),
        RuntimeRequest::GetState { .. }
        | RuntimeRequest::GetDocument { .. }
        | RuntimeRequest::GetGeoSpreadsheet { .. }
        | RuntimeRequest::GetProposalDocuments { .. }
        | RuntimeRequest::StartRender { .. }
        | RuntimeRequest::GetRender { .. }
        | RuntimeRequest::ListRenders
        | RuntimeRequest::UpdateJob { .. }
        | RuntimeRequest::CancelRender { .. }
        | RuntimeRequest::RepairProjection
        | RuntimeRequest::WaitChange { .. }
        | RuntimeRequest::RejectProposal {
            idempotency_key: None,
            ..
        } => false,
    }
}

fn decode_response(value: &Value, expected_id: &str) -> Result<RuntimeResponse, RuntimeError> {
    let object = value.as_object().ok_or_else(|| {
        RuntimeError::new(
            ErrorCode::RuntimeProtocolError,
            "runtime response must be an object",
        )
    })?;
    if object.get("protocolVersion").and_then(Value::as_u64)
        != Some(RequestEnvelope::PROTOCOL_VERSION)
    {
        return Err(RuntimeError::new(
            ErrorCode::ProtocolVersionUnsupported,
            "runtime response protocolVersion must be 1",
        ));
    }
    if object.get("id").and_then(Value::as_str) != Some(expected_id) {
        return Err(RuntimeError::new(
            ErrorCode::RuntimeProtocolError,
            "runtime response id does not match request",
        ));
    }
    if !object.get("ok").and_then(Value::as_bool).unwrap_or(false) {
        return Err(object
            .get("error")
            .cloned()
            .and_then(|error| serde_json::from_value::<RuntimeError>(error).ok())
            .unwrap_or_else(|| {
                RuntimeError::new(ErrorCode::Unspecified, "runtime request failed")
            }));
    }
    if let (Some(revision), Some(geo_clips)) = (
        object.get("revision").and_then(Value::as_u64),
        object.get("geoSpreadsheet"),
    ) {
        let clips = serde_json::from_value::<
            std::collections::BTreeMap<String, gauge_model::GeoSpreadsheet>,
        >(geo_clips.clone())
        .map_err(|error| RuntimeError::new(ErrorCode::RuntimeProtocolError, error.to_string()))?;
        return Ok(RuntimeResponse::GeoSpreadsheet { revision, clips });
    }
    if let (Some(revision), Some(document)) = (
        object.get("revision").and_then(Value::as_u64),
        object.get("document").and_then(Value::as_str),
    ) {
        return Ok(RuntimeResponse::Document {
            revision,
            document: document.to_owned(),
        });
    }
    if let (Some(before), Some(after)) = (
        object.get("beforeDocument").and_then(Value::as_str),
        object.get("afterDocument").and_then(Value::as_str),
    ) {
        return Ok(RuntimeResponse::ProposalDocuments {
            before: before.to_owned(),
            after: after.to_owned(),
        });
    }
    if let Some(state) = object.get("state") {
        let state = serde_json::from_value::<StateSnapshot>(state.clone()).map_err(|error| {
            RuntimeError::new(ErrorCode::RuntimeProtocolError, error.to_string())
        })?;
        if let Some(report) = object.get("collab") {
            return Ok(RuntimeResponse::Collab {
                state,
                report: report.clone(),
            });
        }
        if let (Some(media_id), Some(clip_id)) = (
            object.get("mediaId").and_then(Value::as_str),
            object.get("clipId").and_then(Value::as_str),
        ) {
            return Ok(RuntimeResponse::Import {
                state,
                media_id: media_id.to_owned(),
                clip_id: clip_id.to_owned(),
            });
        }
        return Ok(RuntimeResponse::State(state));
    }
    if let Some(change) = object.get("change").and_then(Value::as_u64) {
        return Ok(RuntimeResponse::Change(change));
    }
    if let Some(jobs) = object.get("jobs") {
        let jobs = serde_json::from_value::<Vec<RenderJob>>(jobs.clone()).map_err(|error| {
            RuntimeError::new(ErrorCode::RuntimeProtocolError, error.to_string())
        })?;
        return Ok(RuntimeResponse::RenderJobs(jobs));
    }
    if let Some(job) = object.get("job") {
        let job = serde_json::from_value::<RenderJob>(job.clone()).map_err(|error| {
            RuntimeError::new(ErrorCode::RuntimeProtocolError, error.to_string())
        })?;
        if let (Some(document), Some(output)) = (
            object.get("document").and_then(Value::as_str),
            object.get("output"),
        ) {
            let output = serde_json::from_value::<PathBuf>(output.clone()).map_err(|error| {
                RuntimeError::new(ErrorCode::RuntimeProtocolError, error.to_string())
            })?;
            return Ok(RuntimeResponse::RenderStarted {
                job,
                document: document.to_owned(),
                output,
            });
        }
        return Ok(RuntimeResponse::RenderJob(job));
    }
    Ok(RuntimeResponse::Empty)
}

fn ipc_error(error: std::io::Error) -> RuntimeError {
    let code = match error.kind() {
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => ErrorCode::IpcTimeout,
        _ => ErrorCode::IpcError,
    };
    RuntimeError::new(code, error.to_string())
}

fn read_bounded_line<R: Read>(reader: &mut R) -> Result<Vec<u8>, RuntimeError> {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        // A signal can cut a read short when the socket has a timeout, whatever
        // SA_RESTART says; that is no answer from gauged, so read again.
        let count = match reader.read(&mut chunk) {
            Ok(count) => count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(ipc_error(error)),
        };
        if count == 0 {
            break;
        }
        if let Some(index) = chunk[..count].iter().position(|byte| *byte == b'\n') {
            bytes.extend_from_slice(&chunk[..index]);
            break;
        }
        bytes.extend_from_slice(&chunk[..count]);
        if bytes.len() > MAX_REQUEST_BYTES {
            return Err(RuntimeError::new(
                ErrorCode::RequestTooLarge,
                format!("request exceeds {MAX_REQUEST_BYTES} bytes"),
            ));
        }
    }
    if bytes.len() > MAX_REQUEST_BYTES {
        return Err(RuntimeError::new(
            ErrorCode::RequestTooLarge,
            format!("request exceeds {MAX_REQUEST_BYTES} bytes"),
        ));
    }
    if bytes.is_empty() {
        return Err(RuntimeError::new(
            ErrorCode::RuntimeUnavailable,
            "runtime connection closed before a response",
        ));
    }
    Ok(bytes)
}

fn read_bounded_bufread_line<R: BufRead>(reader: &mut R) -> Result<Option<Vec<u8>>, RuntimeError> {
    let mut bytes = Vec::new();
    loop {
        let buffer = reader.fill_buf().map_err(io_error)?;
        if buffer.is_empty() {
            return if bytes.is_empty() {
                Ok(None)
            } else {
                Ok(Some(bytes))
            };
        }
        let newline = buffer.iter().position(|byte| *byte == b'\n');
        let length = newline.unwrap_or(buffer.len());
        if bytes.len() + length > MAX_REQUEST_BYTES {
            return Err(RuntimeError::new(
                ErrorCode::RequestTooLarge,
                format!("request exceeds {MAX_REQUEST_BYTES} bytes"),
            ));
        }
        bytes.extend_from_slice(&buffer[..length]);
        reader.consume(newline.map_or(length, |index| index + 1));
        if newline.is_some() {
            return Ok(Some(bytes));
        }
    }
}

pub(crate) fn expect_state(response: RuntimeResponse) -> Result<StateSnapshot, RuntimeError> {
    match response {
        RuntimeResponse::State(state) => Ok(state),
        _ => Err(unexpected_response("state")),
    }
}

fn expect_collab(response: RuntimeResponse) -> Result<(StateSnapshot, Value), RuntimeError> {
    match response {
        RuntimeResponse::Collab { state, report } => Ok((state, report)),
        _ => Err(unexpected_response("collab")),
    }
}

fn expect_job(response: RuntimeResponse) -> Result<RenderJob, RuntimeError> {
    match response {
        RuntimeResponse::RenderJob(job) => Ok(job),
        _ => Err(unexpected_response("render-job")),
    }
}

fn unexpected_response(expected: &str) -> RuntimeError {
    RuntimeError::new(
        ErrorCode::RuntimeProtocolError,
        format!("expected {expected} response"),
    )
}

/// Convert an internal typed result to the stable JSONL response shape.  The
/// transport is intentionally kept here so every executable uses one protocol
/// implementation and one runtime owner.
pub fn response_value(id: &str, result: Result<RuntimeResponse, RuntimeError>) -> Value {
    match result {
        Ok(RuntimeResponse::State(state)) => {
            json!({ "protocolVersion": RequestEnvelope::PROTOCOL_VERSION, "id": id, "ok": true, "state": state })
        }
        Ok(RuntimeResponse::Document { revision, document }) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true,
            "revision": revision,
            "document": document
        }),
        Ok(RuntimeResponse::GeoSpreadsheet { revision, clips }) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true,
            "revision": revision,
            "geoSpreadsheet": clips
        }),
        Ok(RuntimeResponse::ProposalDocuments { before, after }) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true,
            "beforeDocument": before,
            "afterDocument": after
        }),
        Ok(RuntimeResponse::Import {
            state,
            media_id,
            clip_id,
        }) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true,
            "state": state,
            "mediaId": media_id,
            "clipId": clip_id
        }),
        Ok(RuntimeResponse::RenderStarted {
            job,
            document,
            output,
        }) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true,
            "job": job,
            "document": document,
            "output": output
        }),
        Ok(RuntimeResponse::RenderJob(job)) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true,
            "job": job
        }),
        Ok(RuntimeResponse::RenderJobs(jobs)) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true,
            "jobs": jobs
        }),
        Ok(RuntimeResponse::Collab { state, report }) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true,
            "state": state,
            "collab": report
        }),
        Ok(RuntimeResponse::Change(change)) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true,
            "change": change
        }),
        Ok(RuntimeResponse::Empty) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": true
        }),
        Err(error) => json!({
            "protocolVersion": RequestEnvelope::PROTOCOL_VERSION,
            "id": id,
            "ok": false,
            "error": error
        }),
    }
}

/// When an idle daemon exits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpcOptions {
    /// How long the daemon stays once its last lease has closed.
    pub lease_grace: Duration,
    /// How long it stays after its last request otherwise, for clients that
    /// never lease; `None` keeps it until a lease releases it.
    pub idle_timeout: Option<Duration>,
}

impl Default for IpcOptions {
    fn default() -> Self {
        Self {
            lease_grace: LEASE_GRACE,
            idle_timeout: Some(IDLE_TIMEOUT),
        }
    }
}

impl IpcOptions {
    /// The defaults, with the idle timeout taken from `GAUGED_IDLE_TIMEOUT`
    /// in seconds, where `0` turns it off. A value that does not read as
    /// seconds keeps the default.
    pub fn from_env() -> Self {
        Self::with_idle_timeout(std::env::var("GAUGED_IDLE_TIMEOUT").ok().as_deref())
    }

    fn with_idle_timeout(seconds: Option<&str>) -> Self {
        let mut options = Self::default();
        if let Some(seconds) = seconds.and_then(|value| value.trim().parse::<u64>().ok()) {
            options.idle_timeout = (seconds > 0).then(|| Duration::from_secs(seconds));
        }
        options
    }
}

/// Run the canonical project-scoped local IPC daemon.
///
/// One `RuntimeHandle` is created for the canonical project directory and is
/// shared by short-lived connection workers.  Each worker handles one JSONL
/// request and then closes its connection, except a `hold`, which it keeps
/// open as a lease until the client closes it.
///
/// The daemon runs while a request is in flight, a lease is open, or it
/// prepares media in the background. With none of those it exits five
/// seconds after the last lease closed, or, once a client that held no
/// lease has made a request since, `GAUGED_IDLE_TIMEOUT` seconds after its
/// last request (ten minutes unless set; `0` waits for a lease to release
/// it instead). It also returns once
/// it is orphaned: its project directory is gone, or its socket was removed
/// or replaced, so no client can reach it again. A later request starts it
/// again.
pub fn run_ipc(directory: &Path) -> Result<(), RuntimeError> {
    run_ipc_with(directory, IpcOptions::from_env())
}

/// [`run_ipc`] with the idle times given rather than read from the
/// environment.
pub fn run_ipc_with(directory: &Path, options: IpcOptions) -> Result<(), RuntimeError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        let directory = canonical_project_directory(directory)?;
        let endpoint = EndpointAddress::for_canonical_directory(&directory);
        // However this ends, media work still running for the project is
        // stopped: its FFmpeg leads a process group of its own and would
        // outlive gauged.  Declared before the handle so it drops after it:
        // the project lock goes first, and a gauged that replaced this one
        // need not wait out the media work to open the project.
        let _media: StopMediaOnExit;
        let handle = open_runtime(&directory)?;
        _media = StopMediaOnExit(&directory);
        let path = endpoint.as_path().ok_or_else(|| {
            RuntimeError::new(
                ErrorCode::IpcUnsupported,
                "Unix daemon requires a Unix endpoint",
            )
        })?;
        let listener = bind_unix_listener(path)?;
        // Poll with a timeout instead of blocking in `accept` so the daemon
        // notices when it is orphaned or idle.  Accepted streams would
        // inherit non-blocking mode on BSDs, so each one is reset below.
        listener.set_nonblocking(true).map_err(io_error)?;
        let socket = fs::symlink_metadata(path).map_err(io_error)?;
        let owns_socket = || {
            fs::symlink_metadata(path)
                .is_ok_and(|current| current.dev() == socket.dev() && current.ino() == socket.ino())
        };
        let activity = Arc::new(Activity::new());
        loop {
            if !directory.is_dir() || !owns_socket() {
                // A socket left behind refuses connections, and the next
                // gauged binds over it.
                if owns_socket() {
                    let _ = fs::remove_file(path);
                }
                return Ok(());
            }
            let wait = match activity.idle_wait(&directory, &options) {
                Some(wait) => wait,
                // Idle long enough, unless a client is already waiting.
                None if !wait_for_connection(&listener, Duration::ZERO)? => {
                    // As above: a socket left behind is bound over.
                    if owns_socket() {
                        let _ = fs::remove_file(path);
                    }
                    // A client may have connected just before the socket
                    // went; serve it rather than drop it.
                    serve_pending(&listener, &handle, &activity);
                    // Let go of the project so a client that finds no
                    // socket can start another gauged at once, then wait
                    // out any media work those requests began: ending the
                    // process would leave its FFmpeg running.
                    drop(handle);
                    while kernel::background_work(&directory).0 && directory.is_dir() {
                        thread::sleep(ORPHAN_CHECK_INTERVAL / 10);
                    }
                    return Ok(());
                }
                None => Duration::ZERO,
            };
            if !wait_for_connection(&listener, wait)? {
                continue;
            }
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false).map_err(io_error)?;
                    spawn_unix_worker(stream, &handle, &activity, false).map_err(io_error)?;
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::Interrupted
                            | std::io::ErrorKind::ConnectionAborted
                    ) => {}
                // Out of descriptors or buffers for now: the connection
                // waits, and the next look may find room for it.
                Err(error)
                    if matches!(
                        error.raw_os_error(),
                        Some(libc::EMFILE | libc::ENFILE | libc::ENOBUFS | libc::ENOMEM)
                    ) =>
                {
                    thread::sleep(ORPHAN_CHECK_INTERVAL / 10);
                }
                Err(error) => return Err(io_error(error)),
            }
        }
    }

    #[cfg(windows)]
    {
        let directory = canonical_project_directory(directory)?;
        let endpoint = EndpointAddress::for_canonical_directory(&directory);
        // However this ends, media work still running for the project is
        // stopped: its FFmpeg leads a process group of its own and would
        // outlive gauged.  Declared before the handle so it drops after it:
        // the project lock goes first, and a gauged that replaced this one
        // need not wait out the media work to open the project.
        let _media: StopMediaOnExit;
        let handle = open_runtime(&directory)?;
        _media = StopMediaOnExit(&directory);
        let EndpointAddress::WindowsNamedPipe { name } = &endpoint else {
            return Err(RuntimeError::new(
                ErrorCode::IpcUnsupported,
                "Windows daemon requires a named-pipe endpoint",
            ));
        };
        // The pipe goes away with this process, so there is no stale
        // endpoint to clear, and no other process can take its name while
        // it lives.
        let mut listener = PipeListener::bind(name).map_err(|error| {
            if error.kind() == std::io::ErrorKind::AddrInUse {
                RuntimeError::new(
                    ErrorCode::RuntimeAlreadyRunning,
                    format!("another process already listens at {name}"),
                )
            } else {
                io_error(error)
            }
        })?;
        let activity = Arc::new(Activity::new());
        loop {
            if !directory.is_dir() {
                return Ok(());
            }
            let wait = match activity.idle_wait(&directory, &options) {
                Some(wait) => wait,
                // Idle long enough, unless a client is already waiting.
                // The pipe closes with the listener, and a client that
                // connects after that starts a new gauged. One that opens
                // the pipe in the instant between is cut off; a read that
                // fails that way is tried again (see `request`).
                None => match listener.accept(Duration::ZERO).map_err(io_error)? {
                    Some(stream) => {
                        spawn_pipe_worker(stream, &handle, &activity).map_err(io_error)?;
                        continue;
                    }
                    None => return Ok(()),
                },
            };
            let Some(stream) = listener.accept(wait).map_err(io_error)? else {
                continue;
            };
            spawn_pipe_worker(stream, &handle, &activity).map_err(io_error)?;
        }
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = (directory, options);
        Err(RuntimeError::new(
            ErrorCode::IpcUnsupported,
            "no local transport on this platform",
        ))
    }
}

/// Open the project's runtime, waiting briefly for a gauged that is exiting
/// to let go of it: a client that finds its socket gone starts this one
/// straight away.
#[cfg(any(unix, windows))]
fn open_runtime(directory: &Path) -> Result<RuntimeHandle, RuntimeError> {
    let deadline = Instant::now() + STARTUP_LOCK_WAIT;
    loop {
        match RuntimeHandle::open(directory) {
            Err(error)
                if error.code == ErrorCode::RuntimeAlreadyRunning && Instant::now() < deadline =>
            {
                thread::sleep(Duration::from_millis(50));
            }
            result => return result,
        }
    }
}

/// How long an exiting gauged waits for the media work it stops.
#[cfg(any(unix, windows))]
const MEDIA_STOP_WAIT: Duration = Duration::from_secs(2);

/// Stops a project's media work when dropped.
#[cfg(any(unix, windows))]
struct StopMediaOnExit<'a>(&'a Path);

#[cfg(any(unix, windows))]
impl Drop for StopMediaOnExit<'_> {
    fn drop(&mut self) {
        kernel::stop_media(self.0, MEDIA_STOP_WAIT);
    }
}

/// What keeps a daemon running: its open connections, each a request in
/// flight or a lease, and when the last one closed.
#[cfg(any(unix, windows))]
struct Activity {
    state: Mutex<ActivityState>,
}

#[cfg(any(unix, windows))]
struct ActivityState {
    open: usize,
    leases: usize,
    last: Instant,
    /// Whether a lease released the daemon, and no client that never held
    /// one has come since.
    lease_released: bool,
}

#[cfg(any(unix, windows))]
impl Activity {
    fn new() -> Self {
        Self {
            state: Mutex::new(ActivityState {
                open: 0,
                leases: 0,
                last: Instant::now(),
                lease_released: false,
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, ActivityState> {
        // Every update is one statement, so a panic cannot leave it torn.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Count a connection from the moment it is accepted, before its
    /// worker runs, so the daemon never looks idle in between.
    fn open(self: &Arc<Self>) -> Connection {
        let mut state = self.lock();
        state.open += 1;
        Connection {
            activity: self.clone(),
            lease: false,
            // A leasing client's own requests can close after its lease
            // when it exits; they do not make it a one-shot client.
            under_lease: state.leases > 0,
            busy: true,
        }
    }

    /// How long to wait for a connection before looking again, or `None`
    /// once the daemon has been idle long enough to exit.
    fn idle_wait(&self, directory: &Path, options: &IpcOptions) -> Option<Duration> {
        let state = self.lock();
        if state.open > 0 {
            return Some(ORPHAN_CHECK_INTERVAL);
        }
        // Work starts inside a request, before its connection closes, so
        // looking after the count misses none.
        let (working, finished) = kernel::background_work(directory);
        if working {
            return Some(ORPHAN_CHECK_INTERVAL);
        }
        let since = finished.map_or(state.last, |finished| finished.max(state.last));
        let timeout = if state.lease_released {
            Some(options.lease_grace)
        } else {
            options.idle_timeout
        };
        let Some(deadline) = timeout.and_then(|timeout| since.checked_add(timeout)) else {
            return Some(ORPHAN_CHECK_INTERVAL);
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        (!remaining.is_zero()).then(|| remaining.min(ORPHAN_CHECK_INTERVAL))
    }
}

/// One accepted connection; it stops counting when dropped or parked idle for keep-alive.
#[cfg(any(unix, windows))]
struct Connection {
    activity: Arc<Activity>,
    lease: bool,
    under_lease: bool,
    busy: bool,
}

#[cfg(any(unix, windows))]
impl Connection {
    /// Hold the daemon open until this connection closes.
    fn hold(&mut self) {
        self.lease = true;
        self.activity.lock().leases += 1;
    }

    /// Park a keep-alive connection between requests so it never holds the daemon open past
    /// its idle timeout.
    #[cfg(unix)]
    fn set_idle(&mut self) {
        if self.busy {
            let mut state = self.activity.lock();
            state.open = state.open.saturating_sub(1);
            state.last = Instant::now();
            if !self.under_lease {
                state.lease_released = false;
            }
            self.busy = false;
        }
    }

    /// Mark a parked keep-alive connection active again as a new request arrives.
    #[cfg(unix)]
    fn set_busy(&mut self) {
        if !self.busy {
            let mut state = self.activity.lock();
            state.open += 1;
            self.under_lease = state.leases > 0;
            self.busy = true;
        }
    }
}

#[cfg(any(unix, windows))]
impl Drop for Connection {
    fn drop(&mut self) {
        let mut state = self.activity.lock();
        if self.busy {
            state.open = state.open.saturating_sub(1);
            state.last = Instant::now();
        }
        if self.lease {
            state.leases = state.leases.saturating_sub(1);
            state.lease_released = true;
        } else if self.busy && !self.under_lease {
            state.lease_released = false;
        }
    }
}

/// Wait up to `timeout` for a pending connection on `listener`.
#[cfg(unix)]
pub fn wait_for_connection(
    listener: &UnixListener,
    timeout: Duration,
) -> Result<bool, RuntimeError> {
    let mut descriptor = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let timeout = libc::c_int::try_from(timeout.as_millis()).unwrap_or(libc::c_int::MAX);
    #[expect(
        unsafe_code,
        reason = "waits with libc's poll, which std does not wrap"
    )]
    // SAFETY: the single `pollfd` is valid for this synchronous call, and the
    // socket descriptor is borrowed from `listener`.
    let ready = unsafe { libc::poll(&mut descriptor, 1, timeout) };
    if ready < 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() == std::io::ErrorKind::Interrupted {
            return Ok(false);
        }
        return Err(io_error(error));
    }
    Ok(ready > 0)
}

#[cfg(unix)]
fn bind_unix_listener(path: &Path) -> Result<UnixListener, RuntimeError> {
    bind_unix_listener_named(path, "gauged")
}

/// Bind a local Unix-domain socket at `path` with `0600` permissions, replacing a stale socket
/// file if no live listener answers on it.
#[cfg(unix)]
pub fn bind_unix_listener_named(path: &Path, service: &str) -> Result<UnixListener, RuntimeError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    match UnixListener::bind(path) {
        Ok(listener) => {
            fs::set_permissions(path, fs::Permissions::from_mode(0o600)).map_err(io_error)?;
            Ok(listener)
        }
        Err(error) if error.kind() == std::io::ErrorKind::AddrInUse => {
            let stale_socket = fs::symlink_metadata(path)
                .map(|metadata| metadata.file_type().is_socket())
                .unwrap_or(false);
            if !stale_socket {
                return Err(io_error(error));
            }
            match UnixStream::connect(path) {
                Ok(_) => Err(RuntimeError::new(
                    ErrorCode::RuntimeAlreadyRunning,
                    format!("another {service} is listening at {}", path.display()),
                )),
                Err(connect_error)
                    if matches!(
                        connect_error.kind(),
                        std::io::ErrorKind::ConnectionRefused
                            | std::io::ErrorKind::NotFound
                            | std::io::ErrorKind::ConnectionAborted
                    ) =>
                {
                    fs::remove_file(path).map_err(io_error)?;
                    let listener = UnixListener::bind(path).map_err(io_error)?;
                    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
                        .map_err(io_error)?;
                    Ok(listener)
                }
                Err(connect_error) => Err(io_error(connect_error)),
            }
        }
        Err(error) => Err(io_error(error)),
    }
}

/// Serve `stream` on a thread of its own. `closing` says the daemon is
/// exiting, so a lease is refused rather than held.
#[cfg(unix)]
fn spawn_unix_worker(
    stream: UnixStream,
    handle: &RuntimeHandle,
    activity: &Arc<Activity>,
    closing: bool,
) -> std::io::Result<thread::JoinHandle<()>> {
    let connection = activity.open();
    let handle = handle.clone();
    thread::Builder::new()
        .name("gauged-client".into())
        .spawn(move || serve_unix_connection(stream, handle, connection, closing))
}

/// Serve the clients that connected before the socket was removed, and
/// wait for them.
#[cfg(unix)]
fn serve_pending(listener: &UnixListener, handle: &RuntimeHandle, activity: &Arc<Activity>) {
    let mut workers = Vec::new();
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                if stream.set_nonblocking(false).is_err() {
                    continue;
                }
                if let Ok(worker) = spawn_unix_worker(stream, handle, activity, true) {
                    workers.push(worker);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    for worker in workers {
        // One that panicked has ended, which is all this waits for.
        let _ = worker.join();
    }
}

#[cfg(unix)]
fn serve_unix_connection(
    mut stream: UnixStream,
    handle: RuntimeHandle,
    mut connection: Connection,
    closing: bool,
) {
    if let Err(error) = verify_unix_peer(&stream) {
        // Told why, if it still listens; it is not served either way.
        let _ = write_ipc_response(&mut stream, "", Err(error));
        return;
    }
    // A client writes its request as soon as it connects, and an exiting
    // daemon holds the project while it waits.
    let read_timeout = if closing {
        LEASE_ANSWER_TIMEOUT
    } else {
        SERVER_REQUEST_TIMEOUT
    };
    if let Err(error) = stream.set_read_timeout(Some(read_timeout)) {
        log::warn!("a client's request is read with no time limit: {error}");
    }
    if let Err(error) = stream.set_write_timeout(Some(SERVER_REQUEST_TIMEOUT)) {
        log::warn!("a client's answer is written with no time limit: {error}");
    }
    match serve_request(&mut stream, &handle, closing) {
        ServeOutcome::Hold => {
            connection.hold();
            // A lease has no deadline: it ends when its client goes.
            if let Err(error) = stream.set_read_timeout(None) {
                log::warn!("a lease may end before its client goes: {error}");
            }
            read_until_closed(&mut stream);
            return;
        }
        ServeOutcome::Close => return,
        ServeOutcome::Continue if closing => return,
        ServeOutcome::Continue => {}
    }
    // Keep-alive loop: reuse the already-authenticated socket and thread for subsequent
    // requests from the same client while parking the connection idle between reads so the
    // daemon's idle shutdown timer stays exact.
    const KEEP_ALIVE_IDLE: Duration = Duration::from_secs(2);
    loop {
        connection.set_idle();
        if stream.set_read_timeout(Some(KEEP_ALIVE_IDLE)).is_err() {
            return;
        }
        let line = match read_keepalive_line(&mut stream) {
            Ok(Some(line)) => line,
            Ok(None) => return,
            Err(error) => {
                let _ = write_ipc_response(&mut stream, "", Err(error));
                return;
            }
        };
        connection.set_busy();
        let _ = stream.set_read_timeout(Some(SERVER_REQUEST_TIMEOUT));
        match serve_request_bytes(&mut stream, &line, &handle, false) {
            ServeOutcome::Hold => {
                connection.hold();
                let _ = stream.set_read_timeout(None);
                read_until_closed(&mut stream);
                return;
            }
            ServeOutcome::Continue => {}
            ServeOutcome::Close => return,
        }
    }
}

#[cfg(windows)]
fn spawn_pipe_worker(
    stream: PipeStream,
    handle: &RuntimeHandle,
    activity: &Arc<Activity>,
) -> std::io::Result<thread::JoinHandle<()>> {
    let connection = activity.open();
    let handle = handle.clone();
    thread::Builder::new()
        .name("gauged-client".into())
        .spawn(move || serve_pipe_connection(stream, handle, connection))
}

/// Serve one client of the pipe. Only the user gauged runs as can open it,
/// which the pipe's ACL enforces, so there is no peer to check here.
#[cfg(windows)]
fn serve_pipe_connection(
    mut stream: PipeStream,
    handle: RuntimeHandle,
    mut connection: Connection,
) {
    // A pipe stream only keeps its time limits, so setting them here and
    // below cannot fail.
    let _ = stream.set_read_timeout(Some(SERVER_REQUEST_TIMEOUT));
    let _ = stream.set_write_timeout(Some(SERVER_REQUEST_TIMEOUT));
    if matches!(
        serve_request(&mut stream, &handle, false),
        ServeOutcome::Hold
    ) {
        connection.hold();
        // A lease has no deadline: it ends when its client goes, which
        // breaks the pipe.
        let _ = stream.set_read_timeout(None);
        read_until_closed(&mut stream);
        return;
    }
    stream.wait_until_read();
}

#[cfg(any(unix, windows))]
enum ServeOutcome {
    Hold,
    Continue,
    Close,
}

#[cfg(unix)]
fn read_keepalive_line<R: Read>(reader: &mut R) -> Result<Option<Vec<u8>>, RuntimeError> {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 8192];
    loop {
        let count = match reader.read(&mut chunk) {
            Ok(count) => count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(error)
                if bytes.is_empty()
                    && matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock
                            | std::io::ErrorKind::TimedOut
                            | std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::BrokenPipe
                    ) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(ipc_error(error)),
        };
        if count == 0 {
            return if bytes.is_empty() {
                Ok(None)
            } else {
                Ok(Some(bytes))
            };
        }
        if let Some(index) = chunk[..count].iter().position(|byte| *byte == b'\n') {
            bytes.extend_from_slice(&chunk[..index]);
            return Ok(Some(bytes));
        }
        bytes.extend_from_slice(&chunk[..count]);
        if bytes.len() > MAX_REQUEST_BYTES {
            return Err(RuntimeError::new(
                ErrorCode::RequestTooLarge,
                format!("request exceeds {MAX_REQUEST_BYTES} bytes"),
            ));
        }
    }
}

/// Read one JSONL request from `stream` and write its response.
#[cfg(any(unix, windows))]
fn serve_request<S: Read + Write>(
    stream: &mut S,
    handle: &RuntimeHandle,
    closing: bool,
) -> ServeOutcome {
    let line = match read_bounded_line(stream) {
        Ok(line) => line,
        Err(error) => {
            // Told why, if it still listens.
            let _ = write_ipc_response(stream, "", Err(error));
            return ServeOutcome::Close;
        }
    };
    serve_request_bytes(stream, &line, handle, closing)
}

#[cfg(any(unix, windows))]
fn serve_request_bytes<S: Read + Write>(
    stream: &mut S,
    line: &[u8],
    handle: &RuntimeHandle,
    closing: bool,
) -> ServeOutcome {
    // Parse the request JSON once and reuse the parsed Value for lease check, test hook,
    // and RequestEnvelope dispatch instead of parsing the line 2-3 times.
    let value: Value = match serde_json::from_slice(line) {
        Ok(value) => value,
        Err(error) => {
            let _ = write_ipc_response(
                stream,
                "",
                Err(RuntimeError::new(ErrorCode::InvalidJson, error.to_string())),
            );
            return ServeOutcome::Close;
        }
    };
    if let Some(id) = hold_id_of(&value) {
        return if !closing && write_ipc_response(stream, &id, Ok(RuntimeResponse::Empty)).is_ok() {
            ServeOutcome::Hold
        } else {
            ServeOutcome::Close
        };
    }
    let drop_response = should_drop_test_response_of(&value);
    let (id, result) = process_request_value(value, handle);
    if drop_response {
        return ServeOutcome::Close;
    }
    // A client that stopped waiting gets no answer; what it asked for is
    // done all the same.
    if write_ipc_response(stream, &id, result).is_ok() {
        ServeOutcome::Continue
    } else {
        ServeOutcome::Close
    }
}

/// The id of `value` when it asks for a lease.
#[cfg(any(unix, windows))]
fn hold_id_of(value: &Value) -> Option<String> {
    let object = value.as_object()?;
    let holds = object.get("operation").and_then(Value::as_str) == Some(HOLD_OPERATION)
        && object.get("protocolVersion").and_then(Value::as_u64)
            == Some(RequestEnvelope::PROTOCOL_VERSION);
    let id = object.get("id").and_then(Value::as_str)?;
    (holds && !id.trim().is_empty()).then(|| id.to_owned())
}

/// Read and discard until the other end closes.
#[cfg(any(unix, windows))]
fn read_until_closed<R: Read>(stream: &mut R) {
    let mut buffer = [0_u8; 64];
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => return,
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return,
        }
    }
}

#[cfg(any(unix, windows))]
fn should_drop_test_response_of(value: &Value) -> bool {
    let Some(key) = std::env::var_os("GAUGED_TEST_DROP_RESPONSE_KEY") else {
        return false;
    };
    let matches = value
        .get("idempotencyKey")
        .and_then(Value::as_str)
        .is_some_and(|candidate| candidate == key.to_string_lossy());
    matches && !TEST_RESPONSE_DROPPED.swap(true, Ordering::SeqCst)
}

#[cfg(any(unix, windows))]
fn write_ipc_response<W: Write>(
    stream: &mut W,
    id: &str,
    result: Result<RuntimeResponse, RuntimeError>,
) -> Result<(), RuntimeError> {
    let value = response_value(id, result);
    let bytes = serde_json::to_vec(&value)
        .map_err(|error| RuntimeError::new(ErrorCode::SerializeError, error.to_string()))?;
    stream.write_all(&bytes).map_err(ipc_error)?;
    stream.write_all(b"\n").map_err(ipc_error)?;
    stream.flush().map_err(ipc_error)
}

/// Verify that the peer on a Unix-domain stream has the same effective UID as this process
/// (`SO_PEERCRED` on Linux, `getpeereid` on macOS).
#[cfg(unix)]
#[cfg_attr(
    any(target_os = "linux", target_os = "macos"),
    expect(
        unsafe_code,
        reason = "asks libc for the peer's user and this process's, which stable std does not"
    )
)]
pub fn verify_unix_peer(stream: &UnixStream) -> Result<(), RuntimeError> {
    #[cfg(target_os = "linux")]
    {
        let mut credentials = libc::ucred {
            pid: 0,
            uid: 0,
            gid: 0,
        };
        let mut length = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: the buffer and length are valid for this synchronous libc
        // call, and the socket descriptor is borrowed from `stream`.
        let result = unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&mut credentials as *mut libc::ucred).cast(),
                &mut length,
            )
        };
        if result != 0 {
            return Err(ipc_error(std::io::Error::last_os_error()));
        }
        // SAFETY: `geteuid` is a side-effect-free libc query with no pointer argument.
        if credentials.uid != unsafe { libc::geteuid() } {
            return Err(RuntimeError::new(
                ErrorCode::IpcUnauthorizedPeer,
                "gauged rejected a connection from a different user",
            ));
        }
    }

    #[cfg(target_os = "macos")]
    {
        let mut effective_uid = 0;
        let mut effective_gid = 0;
        // SAFETY: `getpeereid` writes only to the two local uid/gid values and
        // uses the borrowed socket descriptor for the duration of this call.
        let result =
            unsafe { libc::getpeereid(stream.as_raw_fd(), &mut effective_uid, &mut effective_gid) };
        if result != 0 {
            return Err(ipc_error(std::io::Error::last_os_error()));
        }
        // SAFETY: `geteuid` is a side-effect-free libc query with no pointer argument.
        if effective_uid != unsafe { libc::geteuid() } {
            return Err(RuntimeError::new(
                ErrorCode::IpcUnauthorizedPeer,
                "gauged rejected a connection from a different user",
            ));
        }
    }

    Ok(())
}

fn process_request_value(
    value: Value,
    handle: &RuntimeHandle,
) -> (String, Result<RuntimeResponse, RuntimeError>) {
    let id = value
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    match RequestEnvelope::from_value(value) {
        Ok(envelope) => {
            let result = envelope
                .validate()
                .and_then(|()| handle.request(envelope.request));
            (id, result)
        }
        Err(error) => (id, Err(error)),
    }
}

fn process_request_line(
    line: &[u8],
    handle: &RuntimeHandle,
) -> (String, Result<RuntimeResponse, RuntimeError>) {
    match serde_json::from_slice::<Value>(line) {
        Err(error) => (
            String::new(),
            Err(RuntimeError::new(ErrorCode::InvalidJson, error.to_string())),
        ),
        Ok(value) => process_request_value(value, handle),
    }
}

/// Run the persistent JSONL daemon over stdin/stdout.  A single actor owns
/// the runtime; malformed requests are rejected at this transport boundary.
pub fn run_stdio<R: BufRead, W: Write>(
    directory: &Path,
    mut input: R,
    mut output: W,
) -> Result<(), RuntimeError> {
    let handle = RuntimeHandle::open(directory)?;
    while let Some(line) = read_bounded_bufread_line(&mut input)? {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let (id, result) = process_request_line(&line, &handle);
        writeln!(output, "{}", response_value(&id, result)).map_err(io_error)?;
        output.flush().map_err(io_error)?;
    }
    Ok(())
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    //! The idle lifetime, with gauged running on a thread of the test and
    //! times short enough to wait out. Deadlines are generous; what must
    //! not happen is checked well past the time it would.

    use super::*;
    use std::time::SystemTime;

    /// Long enough for any exit that should happen to have happened.
    const EXIT_DEADLINE: Duration = Duration::from_secs(15);

    struct Daemon {
        client: RuntimeClient,
        thread: Option<thread::JoinHandle<Result<(), RuntimeError>>>,
    }

    impl Daemon {
        fn start(label: &str, options: IpcOptions) -> Self {
            let stamp = SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let directory = std::env::temp_dir().join(format!("gauged-idle-{label}-{stamp}"));
            let client = RuntimeClient::new(&directory).unwrap();
            let canonical = client.directory().to_path_buf();
            let thread = Some(thread::spawn(move || run_ipc_with(&canonical, options)));
            let mut daemon = Self { client, thread };
            daemon.wait_until_ready();
            daemon
        }

        fn wait_until_ready(&mut self) {
            let deadline = Instant::now() + EXIT_DEADLINE;
            while let Err(error) = self.client.get_state() {
                assert!(Instant::now() < deadline, "gauged did not start: {error:?}");
                if !self.running() {
                    let ended = self.thread.take().unwrap().join();
                    panic!("gauged stopped while starting: {ended:?}");
                }
                thread::sleep(Duration::from_millis(20));
            }
        }

        fn running(&self) -> bool {
            self.thread
                .as_ref()
                .is_some_and(|thread| !thread.is_finished())
        }

        /// Wait for the daemon to exit on its own, and check it exited
        /// cleanly.
        fn wait_for_exit(mut self) -> RuntimeClient {
            let deadline = Instant::now() + EXIT_DEADLINE;
            while self.running() {
                assert!(Instant::now() < deadline, "gauged did not exit when idle");
                thread::sleep(Duration::from_millis(20));
            }
            let thread = self.thread.take().unwrap();
            thread.join().unwrap().unwrap();
            self.client.clone()
        }
    }

    impl Drop for Daemon {
        fn drop(&mut self) {
            // Removing the folder ends a daemon a failed test left running.
            if self.thread.is_some() {
                let _ = fs::remove_dir_all(self.client.directory());
            }
        }
    }

    fn options(lease_grace: Duration, idle_timeout: Option<Duration>) -> IpcOptions {
        IpcOptions {
            lease_grace,
            idle_timeout,
        }
    }

    fn wait_until_held(lease: &RuntimeLease) {
        let deadline = Instant::now() + EXIT_DEADLINE;
        while !lease.is_held() {
            assert!(Instant::now() < deadline, "the lease never attached");
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn remove_project(client: &RuntimeClient) {
        let _ = fs::remove_dir_all(client.directory());
    }

    /// A client waiting for a change is answered as a proposal is staged, not once its wait
    /// runs out; one that reads, or waits with nothing changing, is answered with the change
    /// as it was.
    #[test]
    fn a_wait_for_a_change_is_answered_as_a_proposal_is_staged() {
        let daemon = Daemon::start("change", IpcOptions::default());
        let client = daemon.client.clone();
        let at = client.wait_change(None, crate::MAX_WAIT_CHANGE).unwrap();
        client.get_state().unwrap();
        let quiet = Instant::now();
        assert_eq!(
            client
                .wait_change(Some(at), Duration::from_millis(300))
                .unwrap(),
            at,
            "reading changes nothing"
        );
        assert!(quiet.elapsed() >= Duration::from_millis(300));

        let waiting = {
            let client = client.clone();
            thread::spawn(move || {
                let asked = Instant::now();
                let change = client
                    .wait_change(Some(at), crate::MAX_WAIT_CHANGE)
                    .unwrap();
                (change, asked)
            })
        };
        // Long enough for the wait to have reached gauged, well short of its end.
        thread::sleep(Duration::from_millis(300));
        let staged = Instant::now();
        let revision = client.get_state().unwrap().revision;
        client
            .stage_script_proposal(
                "agent-1",
                revision,
                "output overlay one kind=title start=0 dur=705600000 text=\"one\"",
                None,
            )
            .unwrap();
        let (change, asked) = waiting.join().unwrap();
        assert_ne!(change, at);
        let answered = asked.elapsed();
        assert!(
            answered < crate::MAX_WAIT_CHANGE - Duration::from_secs(1),
            "answered after {answered:?}, {:?} after the proposal was staged",
            staged.elapsed()
        );
        // Waiting from the change it was told of, the client is told of the next.
        assert_eq!(
            client.wait_change(None, crate::MAX_WAIT_CHANGE).unwrap(),
            change
        );
        drop(daemon);
        remove_project(&client);
    }

    #[test]
    #[ignore = "slow: multi-second gauged lease idle-timeout test"]
    fn a_held_lease_outlasts_the_idle_timeout() {
        // The idle timeout leaves the lease ample time to attach, and the
        // wait is well past it.
        let daemon = Daemon::start(
            "outlast",
            options(Duration::from_millis(200), Some(Duration::from_secs(2))),
        );
        let lease = daemon.client.hold();
        wait_until_held(&lease);
        thread::sleep(Duration::from_secs(5));
        assert!(daemon.running(), "gauged exited while a lease was held");
        assert!(lease.is_held());
        drop(lease);
        remove_project(&daemon.wait_for_exit());
    }

    #[test]
    #[ignore = "slow: multi-second gauged idle-timeout retention during background work"]
    fn background_work_keeps_it_running_until_the_work_ends() {
        let daemon = Daemon::start(
            "work",
            options(Duration::from_millis(200), Some(Duration::from_secs(2))),
        );
        let lease = daemon.client.hold();
        wait_until_held(&lease);
        let work = kernel::BackgroundWork::start(daemon.client.directory());
        drop(lease);
        thread::sleep(Duration::from_secs(5));
        assert!(daemon.running(), "gauged exited under its background work");
        let finished = Instant::now();
        drop(work);
        let client = daemon.wait_for_exit();
        assert!(finished.elapsed() >= Duration::from_millis(200));
        remove_project(&client);
    }

    /// What reads like a socket that a signal interrupts once before gauged's answer.
    struct InterruptedOnce {
        interrupted: bool,
        answer: std::io::Cursor<Vec<u8>>,
    }

    impl std::io::Read for InterruptedOnce {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            if !self.interrupted {
                self.interrupted = true;
                return Err(std::io::ErrorKind::Interrupted.into());
            }
            self.answer.read(buffer)
        }
    }

    #[test]
    fn a_signal_during_a_read_is_not_an_answer() {
        let mut reader = InterruptedOnce {
            interrupted: false,
            answer: std::io::Cursor::new(b"{\"ok\":true}\n".to_vec()),
        };
        assert_eq!(
            super::read_bounded_line(&mut reader).expect("read again after the signal"),
            b"{\"ok\":true}"
        );
    }
}
