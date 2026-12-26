//! The editor's bridge to Gauge: [`Command`]s in, [`Event`]s out, over gauged and Rust
//! workers.
//!
//! Out-of-process studios (`grain`) or in-process callers open a project with [`Bridge::open`], sends it [`Command`]s with
//! [`Bridge::send`], and takes its [`Event`]s with [`Bridge::poll`] and its pictures with
//! [`Bridge::frame`], waiting for them on [`Bridge::wake`]. Every
//! call returns at once and never waits on
//! project I/O: canonical edits stay in gauged, and runtime, media, agent and render
//! work run on Rust workers. Media frames travel through a latest-frame slot
//! rather than an event or an accumulating queue. All text is UTF-8.
//!
//! Dropping the bridge closes it without waiting for its workers: the agent's turn, the
//! viewer preview rendering, the render queue's jobs
//! and the renders its agent's tools started are stopped. A making another program runs on
//! the project goes on.
//! The threads it starts itself are named for what they do and counted
//! ([`Bridge::workers`]), so that whoever let it go can find out that they are done.
//!
//! One thing an editor waits for, just before its process exits, with [`drawing_settled`]:
//! the frames a closed bridge was still drawing, and the GPU a frame had begun to bring up.
//! A process that exits under a thread at work in the GPU's libraries now and then dies as
//! it ends. The frames are its playback's, its effect previews', its renders' (the viewer's
//! preview and the render queue's jobs) and those of the tools its agent runs in this
//! process: a closed bridge begins none of them, and a render it or a
//! tool was on is cancelled, so the wait is for the frames under way and for what was
//! cancelled to stop. A tool call under way is the one thing with nothing to stop it: it is
//! waited for to its end, for as long as the editor will wait.
//!
//! # Commands and events
//!
//! [`Command`] and [`Event`] are the protocol: each variant says what it asks or tells,
//! what answers a command, and when one is refused. On the wire each is one JSON object
//! whose `type` names it, such as `{"type": "seek", "position": 2.5}`; [`commands_run`]
//! gives commands in that form. An event of a type this build does not know reads as
//! [`Event::Unknown`].
//!
//! [`Bridge::send`] returns `false` when a command is refused: it cannot be taken as it is
//! (a seek before 0, an agent turn while one runs), or its bounded queue is full. Show an
//! error then; never silently drop edits.
//!
//! # Pictures
//!
//! [`Bridge::frame`] takes the latest playback frame only ([`Frame`]: RGBA8). It does not
//! copy the pixels.
//!
//! # Without a bridge
//!
//! These are synchronous, and can be called before a bridge exists:
//!
//! - The command registry (`registry`), pure: [`commands_catalog`], [`commands_states`],
//!   [`commands_run`].
//! - [`about`]; [`update_check`], which asks the network: call it off the UI thread.
//! - [`ffmpeg_bin`]: the FFmpeg gauged runs, for the editor's own pictures (found once, by
//!   running the candidates: call it off the UI thread the first time).
//! - Crash reports: [`crash_install`], [`crash_reports`].
//! - The system keychain: [`secret`].
//! - The project launcher, local: [`project_inspect`], [`preset_inspect`] (which probes files
//!   with ffprobe and may take a moment).
//! - Serving Gauge's tools over MCP from the editor's own binary: [`serve_mcp`].
//!
//! ## Project tasks
//!
//! Project tasks may take a while: [`Task::start`] runs one on a thread of its own, and
//! [`Task::status`] is polled from the UI thread. Dropping a task leaves one still running to
//! finish on its own. The request is one of:
//!
//! - `{type: "create", name, location, template: standard|vertical|square, rate:
//!   "23.976"|"24"|"25"|"29.97"|"30"|"60", git, remote?, github?: {name?, private}, gauged?,
//!   preset?: {path, bindings: {slotId: {file, from? (a time such as "2s" or "48f")}}, texts?:
//!   {clipId: text}}}` makes the folder and, with a preset, copies it into `presets/`, copies
//!   each file into `media/`, imports them with gauged and applies the preset with those
//!   bindings as the project's first edit.
//! - `{type: "clone", url, location}`.
//! - `{type: "tools"}`, which finds what there is to share a project with.
//!
//! Its [`TaskStatus`] is running (with what it is doing, where it says), done (the project
//! made or cloned, or the tools found: a [`TaskDone`]), or failed, and why.

// No unsafe code in the library; the workspace's `deny` would let an item allow it, this does not.
#![forbid(unsafe_code)]

/// The version of the bridge's wire: its commands and events as JSON
/// (`fixtures/protocol/bridge-v3` holds each of them, and each value a field of theirs
/// takes from a closed list, as this version writes them).
///
/// It goes up when what is already written changes its meaning: a command or event renamed
/// or taken away, a field renamed, retyped or newly required, or a new value given to a
/// field whose values are a closed list (a status, a stage), which an older reader cannot
/// read the event of. Adding a command, an event, a kind of agent update or a field does
/// not move it: a reader passes over an event, an agent update or a field it does not know
/// ([`Event::Unknown`]), and a new command is refused by an older bridge as any command it
/// cannot read is. So a window written against version 3 goes on working with every bridge
/// that still says 3, in this language or another.
pub const WIRE_VERSION: u32 = 3;

mod agent;
mod collab;
mod command;
mod conversations;
mod error;
pub mod event;
mod media;
mod meter;
mod paperwork;
mod presets;
mod preview_turns;
mod previews;
mod proposed;
mod queue;
mod registry;
mod runtime;
mod secrets;
mod serve;
mod sessions;
mod standalone;
mod steps;
mod tasks;
#[cfg(test)]
mod tests_support;
mod tools;
mod viewer;
mod wake;
mod workers;

pub use command::{AgentSettings, ChatProvider, Command, CommandName, UnnamedCommand};
pub use conversations::Request as ConversationsRequest;
pub use event::{Event, InteractionKind, InteractionMarker, Snapshot};
pub use gauge_collab::git::Tools as GitTools;
pub use gauge_collab::scaffold::Created as CreatedProject;
pub use gauge_model::Pass;
pub use gauge_playback::drawing_settled;
pub use gauge_protocol::permissions::Mode;
pub use gauge_providers::server::SERVE_MCP;
pub use gauge_providers::{Focus, FocusScope, OpenAiApiMode};
pub use paperwork::CaptionsRequest;
pub use previews::{PreviewEffect, Request as EffectPreviewsRequest};
pub use queue::ExportRequest;
pub use runtime::let_go;
pub use serve::{hello, serve, serve_stdio, serve_with_frame_slot, Ended, FRAME_SLOT_MAGIC};
pub use standalone::{
    about, commands_catalog, commands_resolve_typed, commands_run, commands_states,
    commands_states_typed, crash_install, crash_reports, ffmpeg_bin, forward_termination_signals,
    init_unified_backends, keychain_off, preset_inspect, project_inspect, secret, secret_delete,
    secret_get, secret_set, serve_mcp, update_can_self_update, update_check,
    update_check_with_etag, update_download_and_verify, update_install_kind,
    update_stage_and_install, About, CheckOutcome, CommandContext, CommandProposalState,
    CrashReport, CrashReports, DownloadProgress, DownloadedUpdate, InstallKind, ReleaseAsset,
    UpdateCheck, UpdateRelease, REPOSITORY,
};
pub use tasks::{CheckedFile, PresetCheck, ProjectInfo, Task, TaskDone, TaskStatus};
pub use wake::Wake;
pub use workers::Workers;

use agent::{agent_worker, Agent};
use event::ErrorEvent;
use gauge_model::Project;
use runtime::runtime_worker;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use viewer::media_worker;
use viewer::preview::{cancel_preview, discard_previews, exit_preview, stop_preview};
use wake::Outbox;

/// What the viewer plays: the project itself; a rendered preview of it, the file that
/// preview plays, and the proposal it previews; or one side of a proposal previewed live
/// (`viewer::live`), shared rather than copied, the proposal, and which side it is. Each has
/// its media paths resolved.
#[derive(Clone)]
enum MediaProject {
    Native(Project),
    Rendered(Project, PathBuf, Option<String>),
    Live(Arc<Project>, String, event::PreviewSide),
}

struct PendingSeek {
    position: f64,
    exact: bool,
}

/// What a bridge's workers share. What only one kind of work touches is that work's own,
/// in a group its module keeps; what is left here is the bridge's as a whole.
struct Shared {
    closed: AtomicBool,
    revision: AtomicU64,
    /// The project directory, which relative media paths are resolved
    /// against.
    directory: PathBuf,
    /// The project as edited, its media paths resolved.
    model: Mutex<Option<Project>>,
    /// Gauge's agent: whether a turn runs, and what stops it.
    agent: agent::Turns,
    /// What the viewer plays, shows and was asked to seek to.
    viewer: viewer::Showing,
    /// The viewer's preview renders.
    preview: viewer::preview::Previews,
    /// The latest effect preview request; older ones stop.
    effect_previews: AtomicU64,
    /// The media files, as last seen, and the copies of them under way.
    media: media::Files,
    /// The makings running.
    makings: media::Makings,
    /// The render queue the export thread works through.
    renders: queue::Queue,
    /// The renders Gauge's own tools started in this process and are still on.
    tool_renders: tools::Renders,
    /// The threads the bridge started itself and whose work is not over.
    workers: Workers,
    /// What lets the bridge draw a frame with the compositor in this process, for its
    /// playback, an effect preview, a render, and what Gauge's own tools do here for its
    /// agent ([`tools`]). Closed with the bridge, so that [`drawing_settled`] can wait for
    /// the ones under way before the process exits.
    drawers: gauge_playback::Drawers,
}

impl Shared {
    pub(crate) fn catalog(&self) -> Arc<gauge_model::Catalog> {
        gauge_model::Catalog::builtin_arc()
    }
}

/// One project open in the editor: commands in through [`Bridge::send`], events out through
/// [`Bridge::poll`], and pictures through [`Bridge::frame`]. Every
/// call returns at once; gauged, playback, the agent and the other workers run on threads of
/// their own. Dropping it closes the project without waiting for them.
pub struct Bridge {
    /// The project folder, where its conversations are kept.
    directory: PathBuf,
    events_tx: Outbox,
    commands: SyncSender<Command>,
    media: SyncSender<Command>,
    prompts: SyncSender<AgentRequest>,
    /// The conversations' own worker: their files are read and written off
    /// the caller's thread, in the order asked.
    conversations: SyncSender<conversations::Request>,
    events: Receiver<Event>,
    shared: Arc<Shared>,
}

struct AgentRequest {
    text: String,
    settings: AgentSettings,
    /// The person's own words, the conversation the turn goes on in (none
    /// starts one), and the playhead when it was asked.
    turn: Option<(String, Option<String>, Option<f64>)>,
    /// What this turn may do without asking; none is the person's file's say.
    permissions: Option<Mode>,
}

fn emit(tx: &Outbox, event: Event) {
    // Nobody takes events any more only once the editor has closed the bridge.
    let _ = tx.send(event);
}

/// [`emit`] from where the editor may be sending a command, which never waits on the events
/// queue the editor itself empties: at once while it has room, else from a thread of its own.
fn emit_unwaiting(shared: &Shared, tx: &Outbox, event: Event) {
    if tx.try_send(event.clone()).is_err() {
        let tx = tx.clone();
        shared
            .workers
            .spawn("bridge:emit", move || emit(&tx, event));
    }
}

fn error(tx: &Outbox, value: impl std::fmt::Display) {
    emit(
        tx,
        Event::Error(ErrorEvent {
            message: value.to_string(),
            ..ErrorEvent::default()
        }),
    );
}

fn key() -> String {
    static SEQUENCE: AtomicU64 = AtomicU64::new(1);
    format!(
        "editor-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    )
}

/// The models event: where the person's generation file is, whether it is
/// there, and each model its providers reach as `look` lists them. Nothing is
/// run.
fn models_event() -> Event {
    let file = gauge_generate::Generator::default_file();
    models_value(gauge_generate::Generator::read(&file), &file)
}

fn models_value(
    read: gauge_generate::api::HostResult<gauge_generate::Generator>,
    file: &Path,
) -> Event {
    use gauge_engine::recipe::model::Generator as _;
    let (models, error) = match read {
        Ok(models) => (gauge_mcp::harness::models_listed(models.catalog()), None),
        // A file that does not read: said, and what to mend.
        Err(error) => (Vec::new(), Some(error.to_string())),
    };
    Event::Models {
        file: file.display().to_string(),
        exists: file.is_file(),
        models,
        error,
    }
}

/// Why the bridge did not take a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// It cannot be taken as it is, whenever it is sent: a seek before 0, an agent turn
    /// that says nothing.
    Invalid,
    /// It cannot be taken now, for what the bridge is doing: an agent turn while one runs,
    /// something said to a turn that takes nothing more. Sent again once that is over, it
    /// may be taken.
    Busy,
    /// Its bounded queue is full. Sent again in a moment, it is taken.
    Full,
    /// The worker that would do it is gone, and takes nothing more.
    Gone,
}

/// Whether a bounded queue took what it was sent.
fn room<T>(sent: Result<(), std::sync::mpsc::TrySendError<T>>) -> Result<(), Refused> {
    use std::sync::mpsc::TrySendError;
    sent.map_err(|refused| match refused {
        TrySendError::Full(_) => Refused::Full,
        TrySendError::Disconnected(_) => Refused::Gone,
    })
}

impl Bridge {
    /// Open the project in `project_directory` and start the workers behind it, without
    /// waiting for project I/O: gauged (`gauged_binary`, started when none runs for the
    /// project yet) is reached on a worker, which says how that went with `connection` and
    /// `state` events. Never blocks.
    pub fn open(project_directory: &Path, gauged_binary: &Path) -> Bridge {
        let directory = project_directory.to_path_buf();
        let project_folder = directory.clone();
        let binary = gauged_binary.to_path_buf();
        gauge_engine::render::still::install_project_fonts(&directory);
        let (commands, rx) = mpsc::sync_channel(32);
        let (media, media_rx) = mpsc::sync_channel(32);
        let (prompts, prompt_rx) = mpsc::sync_channel(1);
        let (conversations, conversations_rx) = mpsc::sync_channel(64);
        let (emit, events) = wake::outbox(256);
        let shared = Arc::new(Shared {
            closed: AtomicBool::new(false),
            revision: AtomicU64::new(0),
            directory: directory.clone(),
            model: Mutex::new(None),
            agent: Default::default(),
            viewer: Default::default(),
            preview: Default::default(),
            effect_previews: AtomicU64::new(0),
            media: Default::default(),
            makings: Default::default(),
            renders: queue::Queue::default(),
            tool_renders: Default::default(),
            workers: Workers::new(),
            drawers: Default::default(),
        });
        let workers = shared.workers.clone();
        {
            let directory = directory.clone();
            let binary = binary.clone();
            let commands = commands.clone();
            let media = media.clone();
            let tx = emit.clone();
            let shared = shared.clone();
            workers.spawn("bridge:runtime", move || {
                runtime_worker(directory, binary, rx, commands, media, tx, shared)
            });
        }
        {
            let directory = directory.clone();
            let binary = binary.clone();
            workers.spawn("bridge:collab", move || {
                collab::ensure_merge_driver(&directory, &binary)
            });
        }
        {
            let tx = emit.clone();
            let shared = shared.clone();
            workers.spawn("bridge:media", move || media_worker(media_rx, tx, shared));
        }
        {
            let tx = emit.clone();
            let shared = shared.clone();
            workers.spawn("bridge:renders", move || queue::worker(shared, tx));
        }
        {
            let tx = emit.clone();
            let shared = shared.clone();
            let commands = commands.clone();
            workers.spawn("bridge:agent", move || {
                agent_worker(directory, binary, prompt_rx, commands, tx, shared)
            });
        }
        {
            // Their events wait for room in the event queue here, never on
            // the caller's thread, which is the one that empties it.
            let tx = emit.clone();
            let store = conversations::Store::of(&project_folder);
            workers.spawn("bridge:chats", move || {
                for request in conversations_rx {
                    conversations::command(&store, request, &tx);
                }
            });
        }
        Bridge {
            directory: project_folder,
            events_tx: emit,
            commands,
            media,
            prompts,
            conversations,
            events,
            shared,
        }
    }

    /// Queue a command (see [`Command`] for every command). `false` means it was refused: it
    /// cannot be taken as it is or for what the bridge is doing, or its bounded queue is full. Show an error then; an edit is
    /// never dropped silently. Never blocks. [`Bridge::offer`] says which it was.
    pub fn send(&mut self, command: Command) -> bool {
        self.offer(command).is_ok()
    }

    /// Leave the proposal previewed live, and keep a `preview_live` sent before now from
    /// starting: the program shows again, said with `preview {status: exited, proposalId}`.
    fn leave_live(&self) {
        self.shared.viewer.asks.leave();
        viewer::live::end(&self.shared, &self.events_tx);
    }

    /// [`Bridge::send`], saying why a command was not taken ([`Refused`]). Never blocks.
    pub fn offer(&mut self, command: Command) -> Result<(), Refused> {
        match command {
            Command::Seek { position, scrub } => {
                if !position.is_finite() || position < 0.0 {
                    return Err(Refused::Invalid);
                }
                // The worker holds this only to take the seek out, and a seek
                // refused for that moment would be lost.
                match self.shared.viewer.seek.lock() {
                    Ok(mut slot) => {
                        *slot = Some(PendingSeek {
                            position,
                            exact: !scrub,
                        });
                        Ok(())
                    }
                    _ => Err(Refused::Busy),
                }
            }
            Command::Play
            | Command::Pause
            | Command::Volume { .. }
            | Command::ViewerPass { .. } => room(self.media.try_send(command)),
            Command::Interactions => {
                let shared = self.shared.clone();
                let tx = self.events_tx.clone();
                self.shared.workers.spawn("bridge:interactions", move || {
                    emit(&tx, interactions_event(&shared));
                });
                Ok(())
            }
            Command::GeoSpreadsheet {
                sequence,
                clip,
                at_flicks,
                max_rows,
            } => {
                let shared = self.shared.clone();
                let tx = self.events_tx.clone();
                self.shared.workers.spawn("bridge:geo-sheet", move || {
                    emit(
                        &tx,
                        geo_spreadsheet_event(
                            &shared,
                            sequence.as_deref(),
                            clip.as_deref(),
                            at_flicks,
                            max_rows,
                        ),
                    );
                });
                Ok(())
            }
            Command::Abort => self
                .shared
                .agent
                .try_stop()
                .then_some(())
                .ok_or(Refused::Busy),
            Command::EffectPreviews(request) => {
                let generation = self.shared.effect_previews.fetch_add(1, Ordering::SeqCst) + 1;
                let shared = self.shared.clone();
                let tx = self.events_tx.clone();
                self.shared.workers.spawn("bridge:effects", move || {
                    if let Err(message) = previews::run(&shared, generation, &request, &tx) {
                        error(&tx, message);
                    }
                });
                Ok(())
            }
            Command::Models => {
                let tx = self.events_tx.clone();
                self.shared
                    .workers
                    .spawn("bridge:models", move || emit(&tx, models_event()));
                Ok(())
            }
            // A preview is counted as it is sent, and a stop or an exit acts
            // here rather than behind the runtime worker's queue: it stops the
            // previews sent before it, wherever they have got to.
            // A rendered preview, or a stop, also leaves a proposal previewed live, at once.
            Command::Preview { .. } => {
                let commands = &self.commands;
                let mut sent = Ok(());
                self.shared.preview.turns.send(|| {
                    sent = room(commands.try_send(command));
                    sent.is_ok()
                });
                if sent.is_ok() {
                    self.leave_live();
                }
                sent
            }
            Command::PreviewStop => {
                self.leave_live();
                stop_preview(&self.shared, &self.events_tx);
                Ok(())
            }
            // A proposal previewed live takes the viewer from the rendered previews sent
            // before it, wherever they have got to, which say nothing more of themselves.
            // One that names none stops the rendered
            // previews as a stop does, and leaves the proposal previewed live at once, keeping
            // those sent before it from starting.
            Command::PreviewLive { .. } => {
                let leaves = matches!(command, Command::PreviewLive { proposal_id: None });
                let commands = &self.commands;
                let mut sent = Ok(());
                self.shared.viewer.asks.send(|| {
                    sent = room(commands.try_send(command));
                    sent.is_ok()
                });
                if sent.is_ok() && leaves {
                    self.shared.preview.turns.stop();
                    self.leave_live();
                } else if sent.is_ok() {
                    self.shared.preview.turns.supersede();
                }
                sent
            }
            // A swap of what the viewer plays, here rather than behind the runtime worker's
            // queue: nothing it does waits on gauged.
            Command::PreviewSide { side } => {
                if side == event::PreviewSide::Other {
                    return Err(Refused::Invalid);
                }
                viewer::live::show(&self.shared, side)
                    .then_some(())
                    .ok_or(Refused::Busy)
            }
            Command::PreviewExit => {
                self.shared.viewer.asks.leave();
                exit_preview(&self.shared, &self.events_tx);
                Ok(())
            }
            Command::Agent {
                text,
                focus,
                conversation,
                at,
                permissions,
                settings,
            } => {
                if text.trim().is_empty() {
                    return Err(Refused::Invalid);
                }
                if !self.shared.agent.begin() {
                    return Err(Refused::Busy);
                }
                let turn = Some((text.clone(), conversation, at));
                let text = match &focus {
                    Some(focus) => gauge_providers::focused_request(&text, focus),
                    None => text,
                };
                let sent = room(self.prompts.try_send(AgentRequest {
                    text,
                    settings,
                    turn,
                    permissions,
                }));
                if sent.is_err() {
                    self.shared.agent.end();
                }
                sent
            }
            Command::AgentSteer { text, focus, at } => {
                if text.trim().is_empty() {
                    return Err(Refused::Invalid);
                }
                let focused = match &focus {
                    Some(focus) => gauge_providers::focused_request(&text, focus),
                    None => text.clone(),
                };
                match self.shared.agent.steer(text, focused, at, &self.events_tx) {
                    agent::SteerOutcome::Refused => Err(Refused::Busy),
                    agent::SteerOutcome::EmittedLive => Ok(()),
                    agent::SteerOutcome::SentLive { prompt, at } => {
                        let tx = self.events_tx.clone();
                        self.shared.workers.spawn("bridge:steer", move || {
                            emit(
                                &tx,
                                Event::Agent(event::AgentUpdate::Steered { text: prompt, at }),
                            );
                        });
                        Ok(())
                    }
                    agent::SteerOutcome::Queued => Ok(()),
                }
            }
            Command::Conversations(request) => room(self.conversations.try_send(request)),
            _ => room(self.commands.try_send(command)),
        }
    }

    /// The next event (see [`Event`] for every event), or `None` when none is waiting.
    /// Never blocks.
    pub fn poll(&mut self) -> Option<Event> {
        self.events.try_recv().ok()
    }

    /// What rings when an event or a new playback frame is waiting:
    /// await [`Wake::wait`], then take them with [`Bridge::poll`] and [`Bridge::frame`].
    pub fn wake(&self) -> Wake {
        self.events_tx.wake()
    }

    /// The newest playback frame not taken yet, without copying its pixels; `None` when no
    /// newer one has come. Only the latest frame is kept: one not taken before the next
    /// arrives is never seen.
    pub fn frame(&mut self) -> Option<Frame> {
        let frame = self
            .shared
            .viewer
            .frame
            .try_lock()
            .ok()
            .and_then(|mut frame| frame.take())?;
        frame.has_valid_pixels().then_some(Frame {
            pixels: frame.pixels,
            width: frame.width,
            height: frame.height,
            time: frame.timeline_time,
        })
    }

    /// The project folder the bridge was opened on.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// The threads the bridge started itself, which go on being counted once it is let go:
    /// for finding out that they are done.
    pub fn workers(&self) -> Workers {
        self.shared.workers.clone()
    }
}

impl Drop for Bridge {
    /// Close the bridge and signal the workers to shut down, without blocking the editor.
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::SeqCst);
        // Nothing that draws through them begins a frame from here on; [`drawing_settled`]
        // waits for those that had, and for the renders, the check and the makings
        // cancelled below to stop, the bridge's own and its tools'.
        self.shared.drawers.close();
        // Nobody would see a preview still rendering, or the one playing. The
        // process may exit before the media worker stops, so the files go now;
        // one a playback worker still holds open is left for the media worker.
        cancel_preview(&self.shared);
        discard_previews(&self.shared);
        // A making nobody would see the end of: its program is asked to end.
        media::cancel_makings(&self.shared);
        self.shared.renders.close(&self.shared.directory);
        tools::stop_renders(&self.shared);
        self.shared.agent.stop();
    }
}

/// A playback frame: RGBA8, `width * height * 4` bytes.
#[derive(Clone)]
pub struct Frame {
    pub pixels: Arc<[u8]>,
    pub width: u32,
    pub height: u32,
    /// Where it is on the program, in seconds.
    pub time: f64,
}

/// Compute spatiotemporal interaction markers (3D contacts, Z-order swaps, and screen-only
/// overlaps) for the active project revision so the viewer can overlay them on the picture.
fn interactions_event(shared: &Shared) -> Event {
    let revision = shared.revision.load(Ordering::Relaxed);
    let project = shared.model.lock().ok().and_then(|slot| slot.clone());
    let Some(project) = project else {
        return Event::Interactions {
            revision,
            markers: Vec::new(),
        };
    };
    let catalog = shared.catalog();
    let opts = gauge_engine::analysis::interaction_report::ReportOptions {
        max_samples: 96,
        ..Default::default()
    };
    let report = match gauge_engine::analysis::interaction_report::report_project_with_catalog(
        &project, &catalog, None, &opts,
    ) {
        Ok(report) => report,
        Err(err) => {
            log::debug!("interactions report unavailable: {err}");
            return Event::Interactions {
                revision,
                markers: Vec::new(),
            };
        }
    };
    let mut markers =
        Vec::with_capacity(report.contacts.len() + report.z_swaps.len() + report.overlaps.len());
    for c in &report.contacts {
        markers.push(InteractionMarker {
            kind: InteractionKind::Contact3d,
            start_sec: c.start_sec,
            end_sec: c.end_sec,
            peak_sec: c.peak_at_sec,
            clips: vec![c.a.clone(), c.b.clone()],
            screen_xy: c.screen_xy,
            penetrates: c.penetrates,
            note: if c.penetrates {
                format!("3D penetration: {} × {}", c.a, c.b)
            } else {
                format!("3D contact: {} × {}", c.a, c.b)
            },
        });
    }
    for z in &report.z_swaps {
        markers.push(InteractionMarker {
            kind: InteractionKind::ZSwap,
            start_sec: z.at_sec,
            end_sec: z.at_sec,
            peak_sec: z.at_sec,
            clips: vec![z.a.clone(), z.b.clone()],
            screen_xy: z.screen_xy,
            penetrates: false,
            note: format!("Z-swap: {} → {}", z.was_front, z.now_front),
        });
    }
    for o in &report.overlaps {
        if o.is_3d_contact {
            continue;
        }
        markers.push(InteractionMarker {
            kind: InteractionKind::ScreenOverlap,
            start_sec: o.start_sec,
            end_sec: o.end_sec,
            peak_sec: o.peak_at_sec,
            clips: vec![o.a.clone(), o.b.clone()],
            screen_xy: o.screen_xy,
            penetrates: false,
            note: format!("2D overlap ({} in front): {} × {}", o.front, o.a, o.b),
        });
    }
    Event::Interactions { revision, markers }
}

/// Evaluate the 4-class Geometry Spreadsheet (`Detail`/`Primitive`/`Point`/`Vertex`) for
/// procedural `gen=mesh@1` clips in the active sequence at `at_flicks`.
fn geo_spreadsheet_event(
    shared: &Shared,
    sequence: Option<&str>,
    clip: Option<&str>,
    at_flicks: i64,
    max_rows: usize,
) -> Event {
    let revision = shared.revision.load(Ordering::Relaxed);
    let project = shared.model.lock().ok().and_then(|slot| slot.clone());
    let Some(project) = project else {
        return Event::GeoSpreadsheet {
            revision,
            clips: std::collections::BTreeMap::new(),
        };
    };
    let seq = match sequence {
        Some(id) => project.sequence(id),
        None => project.sequences.first(),
    };
    let Some(seq) = seq else {
        return Event::GeoSpreadsheet {
            revision,
            clips: std::collections::BTreeMap::new(),
        };
    };
    let at = gauge_model::Time::from_flicks(at_flicks.max(0));
    let rows = max_rows.clamp(1, 256);
    let mut clips = std::collections::BTreeMap::new();
    for track in &seq.tracks {
        for c in &track.clips {
            if let Some(target_id) = clip
                && c.id.as_str() != target_id
            {
                continue;
            }
            if let Some(sheet) = gauge_engine::compose::clip_geo_spreadsheet(c, at, rows) {
                clips.insert(c.id.to_string(), sheet);
            }
        }
    }
    Event::GeoSpreadsheet { revision, clips }
}
