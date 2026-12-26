//! Desktop-owned editing runtime.
//!
//! This is deliberately a semantic boundary.  UI and MCP clients send project
//! commands and receive snapshots; they never mutate a local copy of the
//! timeline. `gauged` owns one `RuntimeHandle` and serves those clients through
//! the project-scoped IPC transport (`ipc`). The actor that owns the state is
//! in `runtime`; its journal and checkpoints are in `store`.
//!
//! The canonical project is a `gauge_model::Project` stored as the `.gauge`
//! document `project.gauge`. Edits arrive as scripts or typed
//! operations (see `kernel`) and are journaled as scripts. Snapshots carry
//! the document and a timeline view of the model; proposals carry the script
//! and the document diff. Renders and proposal previews hand renderers the
//! document with media paths resolved.
//!
//! What a client asks and is answered with (requests, snapshots, typed edits, errors) is
//! gauge-protocol's, given out again from here; this crate is what carries it out.

pub mod author;
pub mod cas;
pub mod crash;
mod ipc;
mod kernel;
pub mod logging;
#[cfg(windows)]
mod named_pipe;
pub mod projection;
mod render;
mod runtime;
mod store;
mod timeline;

/// For a client's own names to read as gauged's do: one this build does not know is kept.
pub use gauge_protocol::named;
pub use gauge_protocol::{
    validate_actor, Author, AuthorKind, EditKey, EditOp, EditParam, EditWarp, EditWarpKnot,
    ErrorCode, FileChange, GeneratorSpec, Interp, MaskOutline, PendingProposal, Preimage,
    ProjectionStatus, ProposalEntry, ProposalFreshness, ProposalStatus, ProposalVersion, RateSpec,
    RenderCodec, RenderJob, RenderQuality, RenderRange, RenderStatus, RequestEnvelope,
    RuntimeError, RuntimeRequest, RuntimeResponse, SpeedKeySpec, StartRenderOptions, StateSnapshot,
    TimelineView, TrimSide, ViewClip, ViewEffect, ViewKey, ViewMarker, ViewMask, ViewObserverCut,
    ViewOutline, ViewOutlineKey, ViewOutputGraph, ViewOutputKernelOp, ViewOutputOverlay, ViewParam,
    ViewParamDef, ViewSequence, ViewSource, ViewSpeedKey, ViewTake, ViewTrack, ViewTrackKind,
    ViewTransition, ViewWarp, ViewWarpKnot, ViewWorld, MAX_PROPOSALS, MAX_RENDER_RANGE_SECONDS,
};
#[cfg(unix)]
pub use ipc::{
    bind_unix_listener_named, unix_path_len, user_runtime_directory, verify_unix_peer,
    wait_for_connection,
};
pub use ipc::{
    response_value, run_ipc, run_ipc_with, run_stdio, EndpointAddress, IpcOptions, RuntimeClient,
    RuntimeLease, MAX_REQUEST_BYTES, UNIX_SOCKET_PATH_LIMIT,
};
pub use kernel::{
    lower_ops, resolve_media_paths, resolve_media_paths_with_catalog, use_proxies, CachedFacts,
    RATE_NEEDS_EMPTY,
};
#[cfg(windows)]
pub use named_pipe::{connect as connect_named_pipe, PipeListener, PipeStream};
pub use projection::{
    describe_param, document_view, extract_suggested_scripts, format_value, fx_json, param_json,
    pose_keys, pose_names, script_sets, CATALOG_MACROS,
};
pub use render::{render_cancel_path, run_render_job};
pub use store::directory_owned;
pub use timeline::{timeline_view_for, timeline_view_for_with_catalog};

use gauge_model::{Catalog, Project};
use runtime::runtime_actor;
use std::path::Path;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// Install the engine's backends and oracles in a process that serves a runtime, once, before
/// it serves: the runtime reads a clip's geometry itself, and is to read it as a render does.
pub fn init_unified_backends() {
    gauge_engine::init_unified_backends();
}

struct MailboxMessage {
    request: RuntimeRequest,
    reply: Sender<Result<RuntimeResponse, RuntimeError>>,
}

/// A cloneable handle to the one runtime actor that owns project state,
/// history, jobs, and persistence.  Calls block only until this operation is
/// applied by the actor; concurrent callers are serialized by the mailbox.
#[derive(Clone)]
pub struct RuntimeHandle {
    sender: Sender<MailboxMessage>,
    changes: Arc<Changes>,
}

/// The longest a `wait_change` waits before it answers with the change the state is at: well
/// within the time a client gives an answer ([`RuntimeClient`] waits 10 s by default).
pub const MAX_WAIT_CHANGE: Duration = Duration::from_secs(5);

/// The change the project's state is at, and what a `wait_change` waits on. The runtime moves
/// it on each change it commits; it starts at a number of its own, so that a client that waited
/// on an earlier gauged's number is answered by this one at once.
#[derive(Debug)]
pub(crate) struct Changes {
    at: Mutex<u64>,
    moved: Condvar,
}

impl Changes {
    fn new() -> Self {
        let start = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        Self {
            at: Mutex::new(start),
            moved: Condvar::new(),
        }
    }

    /// The change the state is at now.
    pub(crate) fn now(&self) -> u64 {
        *self.at.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The state has changed: the next number, and whoever waits is woken.
    pub(crate) fn moved(&self) {
        let mut at = self.at.lock().unwrap_or_else(PoisonError::into_inner);
        *at = at.wrapping_add(1);
        self.moved.notify_all();
    }

    /// The change the state is at once it is other than `after`, or after `timeout` (at most
    /// [`MAX_WAIT_CHANGE`]); with no `after`, at once.
    fn wait(&self, after: Option<u64>, timeout: Duration) -> u64 {
        let deadline = Instant::now() + timeout.min(MAX_WAIT_CHANGE);
        let mut at = self.at.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(after) = after else {
            return *at;
        };
        while *at == after {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            at = self
                .moved
                .wait_timeout(at, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        *at
    }
}

impl std::fmt::Debug for RuntimeHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RuntimeHandle")
            .finish_non_exhaustive()
    }
}

impl RuntimeHandle {
    pub fn open(directory: &Path) -> Result<Self, RuntimeError> {
        let directory = directory.to_path_buf();
        let (sender, receiver) = mpsc::channel::<MailboxMessage>();
        let (ready_sender, ready_receiver) = mpsc::sync_channel(1);
        let changes = Arc::new(Changes::new());
        let moved = changes.clone();
        thread::Builder::new()
            .name("gauge-runtime".into())
            .spawn(move || runtime_actor(directory, receiver, ready_sender, &moved))
            .map_err(io_error)?;
        match ready_receiver.recv() {
            Ok(Ok(())) => Ok(Self { sender, changes }),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(RuntimeError::new(
                ErrorCode::RuntimeUnavailable,
                "runtime actor exited during startup",
            )),
        }
    }

    pub fn request(&self, request: RuntimeRequest) -> Result<RuntimeResponse, RuntimeError> {
        // A wait is answered here, on the caller's thread: the runtime goes on meanwhile.
        if let RuntimeRequest::WaitChange { after, timeout_ms } = request {
            return Ok(RuntimeResponse::Change(
                self.changes.wait(after, Duration::from_millis(timeout_ms)),
            ));
        }
        let (reply, response) = mpsc::channel();
        self.sender
            .send(MailboxMessage { request, reply })
            .map_err(|_| {
                RuntimeError::new(ErrorCode::RuntimeUnavailable, "runtime actor is stopped")
            })?;
        response.recv().map_err(|_| {
            RuntimeError::new(
                ErrorCode::RuntimeUnavailable,
                "runtime actor dropped the response",
            )
        })?
    }
}

fn io_error(error: std::io::Error) -> RuntimeError {
    RuntimeError::new(ErrorCode::IoError, error.to_string())
}

fn unique_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{nanos:x}-{:x}", SEQUENCE.fetch_add(1, Ordering::Relaxed))
}

/// Read a `.gauge` document, such as one a render job or a snapshot carries.
pub fn parse_document(text: &str) -> Result<Project, RuntimeError> {
    parse_document_with_catalog(text, Catalog::bundled())
}

/// [`parse_document`] using an explicit project-scoped `catalog`.
pub fn parse_document_with_catalog(text: &str, catalog: &Catalog) -> Result<Project, RuntimeError> {
    kernel::parse(text, catalog)
}

/// The project accepting a proposal makes of `project`, the project as it is, kept in the
/// folder `directory`: the proposal version's `script` run on it with the facts the project's
/// caches hold, as gauged runs it when the proposal is accepted. Nothing is written; the files
/// a proposal writes besides the document are not read.
pub fn proposal_applied(
    project: &Project,
    script: &str,
    catalog: &Catalog,
    directory: &Path,
) -> Result<Project, RuntimeError> {
    let edit = kernel::Edit::Script {
        script: script.to_owned(),
    };
    Ok(edit
        .run(project, catalog, &kernel::CachedFacts::new(directory))?
        .project)
}

/// The timeline view of `document` as a proposal's `script` would leave it,
/// so an editor can show a proposal in place before it is accepted. It has
/// no takes and no cast or styles shown.
pub fn proposal_timeline_view(document: &str, script: &str) -> Result<TimelineView, RuntimeError> {
    proposal_timeline_view_for(document, script, None)
}

/// [`proposal_timeline_view`] for a specific `sequence` (or the first sequence when `None`).
pub fn proposal_timeline_view_for(
    document: &str,
    script: &str,
    sequence: Option<&str>,
) -> Result<TimelineView, RuntimeError> {
    proposal_timeline_view_for_with_catalog(document, script, Catalog::bundled(), sequence)
}

/// [`proposal_timeline_view_for`] using an explicit project-scoped `catalog`.
pub fn proposal_timeline_view_for_with_catalog(
    document: &str,
    script: &str,
    catalog: &Catalog,
    sequence: Option<&str>,
) -> Result<TimelineView, RuntimeError> {
    let project = kernel::parse(document, catalog)?;
    let edited = kernel::Edit::Script {
        script: script.to_string(),
    }
    .run(&project, catalog, &gauge_lang::NoFacts)?;
    Ok(timeline::timeline_view_for_with_catalog(
        &edited.project,
        catalog,
        sequence,
    ))
}
