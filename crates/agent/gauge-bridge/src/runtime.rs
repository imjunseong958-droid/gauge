//! The runtime worker: gauged reached and held, the editor's commands carried out on it in
//! the order they come, and the state each leaves published as a `state` event, the
//! viewer's project with it.

use crate::event::{ConnectionStatus, Snapshot};
use crate::viewer::live;
use crate::viewer::preview::{self, preview_unstarted};
use crate::wake::Outbox;
use crate::{
    emit, error, key, media, paperwork, proposed, queue, Command, CommandName, Event, Shared,
};
use gauge_model::Project;
use gauge_runtime::{RuntimeClient, StateSnapshot};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How often [`let_go`] looks whether gauged has left.
const LEFT_POLL: Duration = Duration::from_millis(40);

/// Has the gauged of `directory` leave, and waits up to `patience` for it to have left: true
/// once none owns the folder, which may then be moved or taken away whole. Nothing of the
/// caller's may be holding it (its [`crate::Bridge`] is closed first).
///
/// On Unix its socket is taken away, which gauged takes as being orphaned at its next look,
/// within a second. A gauged reached by a named pipe has no socket to take away, and leaves a
/// few seconds after the last lease on it closed.
pub fn let_go(directory: &Path, patience: Duration) -> bool {
    #[cfg(unix)]
    if let Ok(client) = RuntimeClient::new(directory)
        && let Some(socket) = client.endpoint().as_path()
    {
        let _ = std::fs::remove_file(socket);
    }
    let until = Instant::now() + patience;
    while gauge_runtime::directory_owned(directory) {
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(LEFT_POLL);
    }
    true
}

/// What the runtime worker published last: the snapshot as JSON, to publish again only what
/// changed; the state it was of; what the open proposals make of its document, each worked
/// out once; and the project as it is, its media paths resolved, as the viewer plays it.
#[derive(Default)]
struct Published {
    snapshot: Option<Value>,
    state: Option<StateSnapshot>,
    made: proposed::Made,
    committed: Option<Arc<Project>>,
}

impl Published {
    /// Publish the next state in full, as though none had been published: the viewer's
    /// project is opened again.
    fn forget(&mut self) {
        self.snapshot = None;
    }
}

fn publish(state: StateSnapshot, shared: &Arc<Shared>, tx: &Outbox, published: &mut Published) {
    publish_snapshot(state, shared, tx, published, false);
}

fn publish_force(
    state: StateSnapshot,
    shared: &Arc<Shared>,
    tx: &Outbox,
    published: &mut Published,
) {
    publish_snapshot(state, shared, tx, published, true);
}

fn publish_snapshot(
    state: StateSnapshot,
    shared: &Arc<Shared>,
    tx: &Outbox,
    published: &mut Published,
    force: bool,
) {
    let snapshot = serde_json::to_value(&state).unwrap_or_default();
    if !force && published.snapshot.as_ref() == Some(&snapshot) {
        return;
    }

    let active_seq = state
        .timeline
        .get("sequence")
        .and_then(Value::as_str)
        .map(str::to_owned);
    // Proposal-only refreshes must not reopen decoders or interrupt playback,
    // while document edits OR switching active sequences must reopen playback.
    let previous = published.snapshot.as_ref();
    let prev_doc = previous
        .and_then(|snapshot| snapshot.get("document"))
        .and_then(Value::as_str);
    let prev_seq = previous
        .and_then(|snapshot| snapshot.get("timeline"))
        .and_then(|tl| tl.get("sequence"))
        .and_then(Value::as_str);
    let project_changed =
        prev_doc != Some(state.document.as_str()) || prev_seq != active_seq.as_deref();
    let catalog = shared.catalog();
    if project_changed {
        match gauge_runtime::parse_document_with_catalog(&state.document, &catalog) {
            Ok(mut project) => {
                media::publish_status(shared, tx, &project);
                gauge_runtime::resolve_media_paths_with_catalog(
                    &mut project,
                    &catalog,
                    &shared.directory,
                );
                if let Ok(mut model) = shared.model.lock() {
                    *model = Some(project.clone());
                }
                published.committed = Some(Arc::new(project));
            }
            Err(err) => {
                published.committed = None;
                // A version previewed live was made on the project as it read: it is left.
                live::end(shared, tx);
                error(tx, err.message);
            }
        }
    }
    let (proposal_timeline, proposal_timelines) =
        published
            .made
            .timelines(&state, &catalog, active_seq.as_deref(), &shared.directory);
    if let Some(committed) = published.committed.clone() {
        show_program(
            shared,
            tx,
            &state,
            committed,
            &mut published.made,
            project_changed,
        );
    }
    published.snapshot = Some(snapshot);
    emit(
        tx,
        Event::State {
            snapshot: Box::new(snapshot_of(&state, proposal_timeline, proposal_timelines)),
        },
    );
    published.state = Some(state);
}

/// What the viewer shows of the project as `state` has it (`committed`): the project itself,
/// opened again where it changed (`changed`), or the proposal previewed live, made again on it
/// while it can still be accepted as it is, and ended where it cannot (`viewer::live`).
fn show_program(
    shared: &Shared,
    tx: &Outbox,
    state: &StateSnapshot,
    committed: Arc<Project>,
    made: &mut proposed::Made,
    changed: bool,
) {
    let Some((id, made_on)) = live::previewed(shared) else {
        if changed {
            live::program(shared, tx, committed, state.revision, None, true);
        }
        return;
    };
    match proposed::acceptable(state, &id) {
        // Previewed on this very project: it goes on as it is.
        Some(_) if !changed && made_on == state.revision => {}
        Some(script) => {
            let proposed = made
                .project(&id, script, &shared.catalog(), &shared.directory)
                .map(|proposed| (id, resolved(shared, &proposed)));
            live::program(shared, tx, committed, state.revision, proposed, changed);
        }
        None => live::program(shared, tx, committed, state.revision, None, changed),
    }
}

/// `project` with its media paths resolved against the project folder, as the viewer plays it.
fn resolved(shared: &Shared, project: &Project) -> Arc<Project> {
    let mut project = project.clone();
    gauge_runtime::resolve_media_paths_with_catalog(
        &mut project,
        &shared.catalog(),
        &shared.directory,
    );
    Arc::new(project)
}

/// The `state` event's snapshot: the state, and each open proposal's timeline beside the
/// current one, so the editor can show proposals on the timeline before they are
/// accepted: `proposalTimelines` by proposal id (an open proposal's earlier versions too,
/// while they were made on this revision), and `proposalTimeline` for the pending
/// proposal ([`proposed::Made::timelines`]). The lists a state leaves out while empty are
/// always there.
fn snapshot_of(
    state: &StateSnapshot,
    proposal_timeline: Option<gauge_runtime::TimelineView>,
    proposal_timelines: std::collections::BTreeMap<String, gauge_runtime::TimelineView>,
) -> Snapshot {
    Snapshot {
        document: state.document.clone(),
        // gauged's timeline view, as its own TimelineView wrote it.
        timeline: serde_json::from_value(state.timeline.clone()).unwrap_or_default(),
        revision: state.revision,
        can_undo: state.can_undo,
        can_redo: state.can_redo,
        duration: state.duration,
        pending_proposal: state.pending_proposal.clone(),
        source_version: state.source_version,
        projection_status: state.projection_status.clone(),
        import_warnings: state.import_warnings.clone(),
        proposals: state.proposals.clone(),
        revision_time: state.revision_time.clone(),
        proposal_timeline,
        proposal_timelines,
    }
}

fn connection_event(tx: &Outbox, status: ConnectionStatus, message: Option<&str>) {
    emit(
        tx,
        Event::Connection {
            status,
            message: message.map(str::to_owned),
        },
    );
}

fn connect_runtime(
    directory: &std::path::Path,
    binary: &std::path::Path,
    tx: &Outbox,
    shared: &Arc<Shared>,
    published: &mut Published,
) -> Option<RuntimeClient> {
    connection_event(tx, ConnectionStatus::Connecting, None);
    let bootstrap = match RuntimeClient::connect_or_spawn(directory, Some(binary)) {
        Ok(client) => client.with_startup_timeout(Duration::from_secs(15)),
        Err(error) => {
            connection_event(tx, ConnectionStatus::Disconnected, Some(&error.message));
            return None;
        }
    };
    let state = match bootstrap.get_state() {
        Ok(state) => state,
        Err(error) => {
            connection_event(tx, ConnectionStatus::Disconnected, Some(&error.message));
            return None;
        }
    };
    // Do not retain the binary on the steady-state client: a daemon that
    // disappears must be reported as disconnected until the user reconnects.
    let client = match RuntimeClient::new(directory) {
        Ok(client) => client,
        Err(error) => {
            connection_event(tx, ConnectionStatus::Disconnected, Some(&error.message));
            return None;
        }
    };
    // Rebuild the viewer after a reconnect even when the canonical snapshot
    // did not change while the transport was down.
    published.forget();
    publish(state, shared, tx, published);
    connection_event(tx, ConnectionStatus::Ready, None);
    Some(client)
}

/// How often the state is asked of gauged while gauged says when the project changes: for what
/// its changes do not count, such as takes and the document on disk as another program leaves
/// them.
const UNTOLD_POLL: Duration = Duration::from_secs(5);

/// What the runtime worker and the thread that waits on gauged for changes share.
#[derive(Default)]
struct Changes {
    /// Whether gauged says when the project changes.
    told: AtomicBool,
    /// A `changed` is on the worker's queue or being read: gauged is not asked again until
    /// that read finishes, so changes arriving during a slow read coalesce into one wait.
    pending: AtomicBool,
    /// How many times the worker reached gauged again: one that does not say when the project
    /// changes is asked again once it has, as another gauged may answer now.
    reconnects: std::sync::atomic::AtomicU64,
}

/// Wait on gauged for each change to the project, and have the runtime worker publish the state
/// as it comes (`changed`). One too old to tell (it does not know `wait_change`) is not asked
/// again until the worker reaches gauged again; one gone or not yet reached is asked again every
/// half second. Until gauged tells, the worker asks every half second itself. Each change is a
/// number gauged moves, and a wait from the last number told is answered at once when it has
/// moved, so none is missed: one the worker's queue has no room for is sent again once it has,
/// without asking gauged.
fn follow_changes(
    directory: &Path,
    commands: &SyncSender<Command>,
    shared: &Shared,
    changes: &Changes,
) {
    let Ok(client) = RuntimeClient::new(directory) else {
        return;
    };
    let pause = || std::thread::sleep(Duration::from_millis(20));
    let mut after = None;
    // A change told that is not on the worker's queue yet.
    let mut unsent = None;
    while !shared.closed.load(Ordering::Relaxed) {
        if changes.pending.load(Ordering::SeqCst) {
            pause();
            continue;
        }
        if let Some(change) = unsent {
            // Marked pending before it is sent: the worker clears the mark as it takes it.
            changes.pending.store(true, Ordering::SeqCst);
            match commands.try_send(Command::Changed) {
                Ok(()) => {
                    after = Some(change);
                    unsent = None;
                }
                Err(TrySendError::Full(_)) => {
                    changes.pending.store(false, Ordering::SeqCst);
                    pause();
                }
                Err(TrySendError::Disconnected(_)) => return,
            }
            continue;
        }
        match client.wait_change(after, gauge_runtime::MAX_WAIT_CHANGE) {
            Ok(change) => {
                changes.told.store(true, Ordering::Relaxed);
                if after != Some(change) {
                    unsent = Some(change);
                }
            }
            Err(error)
                if matches!(
                    error.code,
                    gauge_runtime::ErrorCode::UnknownOperation
                        | gauge_runtime::ErrorCode::InvalidRequest
                ) =>
            {
                changes.told.store(false, Ordering::Relaxed);
                after = None;
                let reconnects = changes.reconnects.load(Ordering::SeqCst);
                while changes.reconnects.load(Ordering::SeqCst) == reconnects {
                    if shared.closed.load(Ordering::Relaxed) {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
            Err(_) => {
                changes.told.store(false, Ordering::Relaxed);
                after = None;
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }
}

/// Reach gauged for the project in `directory` (starting `binary` when none runs for it yet),
/// then carry out the editor's commands on it in the order they come, publishing the state
/// each leaves; with none for a while, publish the state gauged has now.
pub(crate) fn runtime_worker(
    directory: PathBuf,
    binary: PathBuf,
    rx: Receiver<Command>,
    commands: SyncSender<Command>,
    media: SyncSender<Command>,
    tx: Outbox,
    shared: Arc<Shared>,
) {
    let mut published = Published::default();
    let client = connect_runtime(&directory, &binary, &tx, &shared, &mut published);
    let mut worker = Worker {
        directory,
        binary,
        commands,
        media,
        tx,
        shared,
        published,
        client,
        polled: Instant::now(),
        changes: Arc::default(),
    };
    // Hold gauged for as long as the editor is open; it exits on its own
    // once the editor and every other client are gone.
    let _lease = RuntimeClient::new(&worker.directory)
        .ok()
        .map(|lease| lease.hold());
    // gauged says when the project changes, and the state is published then.
    {
        let directory = worker.directory.clone();
        let commands = worker.commands.clone();
        let shared = worker.shared.clone();
        let changes = worker.changes.clone();
        worker
            .shared
            .workers
            .clone()
            .spawn("bridge:changes", move || {
                follow_changes(&directory, &commands, &shared, &changes)
            });
    }
    while !worker.shared.closed.load(Ordering::Relaxed) {
        // What `gauge make` or an agent's own gauge-mcp is making of this project shows as the
        // editor's own makings do.
        media::follow_others_makings(&worker.shared, std::process::id(), &worker.tx);
        let command = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(command) => command,
            Err(RecvTimeoutError::Timeout) => {
                // Asked of gauged every half second only while it does not say when the
                // project changes; else now and then, for what its changes do not count.
                let every = if worker.changes.told.load(Ordering::Relaxed) {
                    UNTOLD_POLL
                } else {
                    Duration::from_millis(500)
                };
                if worker.polled.elapsed() >= every {
                    worker.poll();
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if worker.shared.closed.load(Ordering::Relaxed) {
            break;
        }
        worker.command(command);
    }
}

/// The runtime worker's own: what it was started with, the snapshot it published last, and
/// gauged while it is reached.
///
/// The fields drop in the order they are declared, which is the order the worker's own
/// locals and arguments dropped in before they were gathered here: gauged's client first.
struct Worker {
    client: Option<RuntimeClient>,
    published: Published,
    /// When the state was last asked of gauged.
    polled: Instant,
    /// What it shares with the thread that waits on gauged for changes.
    changes: Arc<Changes>,
    shared: Arc<Shared>,
    tx: Outbox,
    /// The media worker's queue: playback pauses when gauged goes.
    media: SyncSender<Command>,
    /// The runtime worker's own queue, for the commands a copy into `media/` or a making
    /// sends once it is done.
    commands: SyncSender<Command>,
    binary: PathBuf,
    directory: PathBuf,
}

/// What a command carried out on gauged comes to.
struct Answer {
    /// The state it leaves, or why it left none.
    result: Result<StateSnapshot, gauge_runtime::RuntimeError>,
    /// The command a refusal of it names; with none, a refusal is a plain error.
    refusal: Option<CommandName>,
}

impl Worker {
    /// With no command for a while: the state gauged has now, published when it changed, or
    /// gauged said to be gone.
    fn poll(&mut self) {
        self.polled = Instant::now();
        if let Some(active_client) = self.client.as_ref() {
            match active_client.get_state() {
                Ok(state) => publish(state, &self.shared, &self.tx, &mut self.published),
                Err(error) if error.is_transport() => self.disconnect(&error.message),
                Err(_) => {}
            }
        }
        self.polled = Instant::now();
    }

    /// gauged is gone (`message` says how): playback pauses, the editor is told, and commands
    /// wait for a reconnect.
    fn disconnect(&mut self, message: &str) {
        // Never waits on the media worker: it is gone only as the bridge closes, and a pause
        // lost to its full queue leaves playback going until the person stops it.
        let _ = self.media.try_send(Command::Pause);
        connection_event(&self.tx, ConnectionStatus::Disconnected, Some(message));
        self.client = None;
    }

    /// `reconnect`: reach gauged again, pausing playback first while it was reached.
    fn reconnect(&mut self) {
        if self.client.is_some() {
            // As in `disconnect`: never waits on the media worker.
            let _ = self.media.try_send(Command::Pause);
        }
        self.client = connect_runtime(
            &self.directory,
            &self.binary,
            &self.tx,
            &self.shared,
            &mut self.published,
        );
        self.changes.reconnects.fetch_add(1, Ordering::SeqCst);
    }

    /// Carry out one command from the editor, and publish the state it leaves.
    fn command(&mut self, command: Command) {
        // A preview's place among those sent, which a stop goes by; and a live preview's,
        // which a leave goes by.
        let turn = match command {
            Command::Preview { .. } => Some(self.shared.preview.turns.take()),
            Command::PreviewLive { .. } => Some(self.shared.viewer.asks.take()),
            _ => None,
        };
        if matches!(command, Command::Reconnect) {
            self.reconnect();
            return;
        }
        // gauged said the project changed: finish reading the project before allowing the next
        // change wait so edits arriving during a slow read coalesce into one wait and one read.
        if matches!(command, Command::Changed) {
            self.poll();
            self.changes.pending.store(false, Ordering::SeqCst);
            return;
        }
        let Some(active_client) = self.client.clone() else {
            error(&self.tx, "Runtime is disconnected; reconnect to continue");
            if let (Some(turn), Command::Preview { proposal_id, .. }) = (turn, command) {
                preview_unstarted(&self.shared, &self.tx, turn, proposal_id);
            }
            return;
        };
        let operation = key();
        let force_refresh = matches!(&command, Command::Refresh);
        // Render queue, paperwork files and saved looks answer with their
        // own events, never a state.
        let Some(command) = self.side(command, &active_client) else {
            return;
        };
        let Some(answer) = self.carry_out(command, &active_client, &operation, turn) else {
            return;
        };
        self.answered(answer, force_refresh, &active_client);
    }

    /// Carry out a command for the render queue, a paperwork file or a saved look, which
    /// answers with its own events, never a state. Any other command is given back.
    fn side(&mut self, command: Command, active_client: &RuntimeClient) -> Option<Command> {
        // A refusal names the command it refused.
        let refused = command.name();
        let result = match command {
            Command::Export(request) => {
                let renders: Arc<dyn queue::Renders> = Arc::new(active_client.clone());
                queue::submit(&self.shared, renders, &request, &self.tx)
            }
            Command::ExportCancel { job_id } => {
                queue::cancel(&self.shared, active_client, &job_id, &self.tx)
            }
            Command::RenderQueue => queue::publish(&self.shared, active_client, &self.tx),
            Command::ExportCaptions(request) => {
                paperwork::export_captions(active_client, &self.shared, &request, &self.tx)
            }
            command => return Some(command),
        };
        match result {
            Ok(()) => {}
            Err(error) if error.is_transport() => self.disconnect(&error.message),
            Err(error) => {
                queue::refused(&self.tx, refused.clone(), &error);
            }
        }
        None
    }

    /// Carry out a command that leaves a state on gauged: what it comes to, or `None` when it
    /// said what it had to with events of its own.
    fn carry_out(
        &mut self,
        command: Command,
        active_client: &RuntimeClient,
        operation: &str,
        turn: Option<u64>,
    ) -> Option<Answer> {
        // The command a refusal names.
        let mut refusal: Option<CommandName> = None;
        let result = match command {
            Command::Refresh => active_client.get_state(),
            Command::Reload => {
                self.published.forget();
                active_client.get_state()
            }
            // A shared project copies the file into media/ on another
            // thread, then imports the copy.
            Command::Import { path, media_only }
                if media::needs_copy(&self.directory, Path::new(&path)) =>
            {
                media::copy_then(
                    &self.shared,
                    &path,
                    &self.commands,
                    &self.tx,
                    media::probe,
                    move |path| Command::Import { path, media_only },
                );
                return None;
            }
            Command::Import { path, media_only } => active_client.get_state().and_then(|state| {
                if media_only {
                    active_client.add_media_request("ui", operation, &path, state.revision)
                } else {
                    active_client.import_media_request("ui", operation, &path, state.revision)
                }
                .map(|(state, _, _)| state)
            }),
            Command::ProjectionImport => active_client.get_state().and_then(|state| {
                active_client.import_projection_request("ui", operation, state.revision)
            }),
            Command::ProjectionRepair => active_client.repair_projection(),
            Command::Undo { revision } => active_client.undo_request("ui", operation, revision),
            Command::Redo { revision } => active_client.redo_request("ui", operation, revision),
            Command::Accept {
                proposal_id,
                revision,
            } => active_client.accept_proposal(&proposal_id, "ui", operation, revision),
            Command::Reject {
                proposal_id,
                revision,
            } => active_client.reject_proposal_request(&proposal_id, "ui", operation, revision),
            Command::Forward {
                proposal_id,
                revision,
            } => {
                // Its refusal is said as one, with the clip that stopped it.
                refusal = Some(CommandName::Forward);
                active_client.forward_proposal(operation, revision, &proposal_id)
            }
            Command::ApplyOps { ops, revision } => {
                refusal = Some(CommandName::ApplyOps);
                active_client.apply_ops_request("ui", operation, ops, revision)
            }
            Command::Preview {
                proposal_id,
                start,
                duration,
            } => {
                let turn = turn.expect(
                    "`command` takes a turn for every Command::Preview, and `side` hands the \
                     command on unchanged",
                );
                preview::start(
                    turn,
                    proposal_id,
                    start,
                    duration,
                    active_client,
                    &self.tx,
                    &self.shared,
                );
                return None;
            }
            Command::PreviewLive { proposal_id } => {
                let turn = turn.expect(
                    "`command` takes a turn for every Command::PreviewLive, and `side` hands \
                     the command on unchanged",
                );
                self.preview_live(turn, proposal_id, active_client);
                return None;
            }
            // No other command is queued for this worker.
            _ => return None,
        };
        Some(Answer { result, refusal })
    }

    /// Publish the state a command left; or say why it left none, and
    /// publish the state as it is.
    fn answered(&mut self, answer: Answer, force_refresh: bool, active_client: &RuntimeClient) {
        let Answer { result, refusal } = answer;
        match result {
            Ok(state) => {
                if force_refresh {
                    publish_force(state, &self.shared, &self.tx, &mut self.published);
                } else {
                    publish(state, &self.shared, &self.tx, &mut self.published);
                }
            }
            Err(error) if error.is_transport() => self.disconnect(&error.message),
            Err(runtime_error) => {
                match refusal {
                    Some(name) => {
                        queue::refused(&self.tx, name, &runtime_error);
                    }
                    None => error(&self.tx, runtime_error.message),
                }
                self.publish_as_it_is(active_client);
            }
        }
    }

    /// `preview_live`: the state as gauged has it now is published, then the version `proposal`
    /// is previewed live on it (`viewer::live`), or with none the one previewed is left. `turn`
    /// is its place among those sent, which a leave sent after it goes by.
    fn preview_live(&mut self, turn: u64, proposal: Option<String>, active_client: &RuntimeClient) {
        // The rendered previews sent before it were asked to stop as it was sent.
        preview::cancel_preview(&self.shared);
        match active_client.get_state() {
            Ok(state) => publish(state, &self.shared, &self.tx, &mut self.published),
            Err(error) if error.is_transport() => return self.disconnect(&error.message),
            Err(error) => {
                queue::refused(&self.tx, CommandName::PreviewLive, &error);
                return;
            }
        }
        let Some(id) = proposal else {
            live::end(&self.shared, &self.tx);
            return;
        };
        let refused = |code, message: String| {
            queue::refused(
                &self.tx,
                CommandName::PreviewLive,
                &gauge_runtime::RuntimeError::new(code, message),
            );
        };
        let Published {
            state,
            made,
            committed,
            ..
        } = &mut self.published;
        let (Some(state), Some(committed)) = (state.as_ref(), committed.clone()) else {
            refused(
                gauge_runtime::ErrorCode::InvalidRequest,
                "the project does not read, so nothing can be previewed on it".to_owned(),
            );
            return;
        };
        let Some(script) = proposed::acceptable(state, &id) else {
            refused(
                gauge_runtime::ErrorCode::ProposalStale,
                format!(
                    "{id} is not open on the project as it is: only a version made on revision {} \
                     can be previewed live",
                    state.revision
                ),
            );
            return;
        };
        let catalog = self.shared.catalog();
        let Some(project) = made.project(&id, script, &catalog, &self.shared.directory) else {
            refused(
                gauge_runtime::ErrorCode::InvalidRequest,
                format!("{id} does not run on the project as it is"),
            );
            return;
        };
        live::select(
            &self.shared,
            &self.tx,
            turn,
            id,
            state.revision,
            committed,
            resolved(&self.shared, &project),
        );
    }

    /// Publish the state as it is, after a command that left none; or say gauged is gone.
    fn publish_as_it_is(&mut self, active_client: &RuntimeClient) {
        if let Ok(state) = active_client.get_state() {
            publish_force(state, &self.shared, &self.tx, &mut self.published);
        } else {
            self.disconnect("runtime became unavailable");
        }
    }
}
