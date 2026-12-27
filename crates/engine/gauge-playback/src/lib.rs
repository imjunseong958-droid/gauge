//! Native playback boundary for the Gauge editor.
//!
//! The playback crate owns no project state. It receives a validated typed
//! project, compiles its 4D `World` / `OutputGraph` via `gauge-compose`, mixes
//! audio in-process through `gauge-audio` + libav, and emits bounded
//! frame/clock events from a worker thread. Native clients own the adapter
//! that presents delivered RGBA frames.

mod audio;
mod drawn;
mod libav;
mod loudness;
mod mix;
mod preview;
mod timeline;

pub use drawn::{drawing_settled, Drawers, OnFrame};
pub use loudness::LEVEL_FLOOR_DB;
pub use mix::live_mix;
pub use preview::{
    FindingSeverity, PreviewMode, PreviewPlan, PreviewRange, PreviewReason, MAX_PREVIEW_REASONS,
};

pub use timeline::{
    preview_plan, preview_plan_for, preview_plan_for_with_catalog,
    preview_plan_for_with_catalog_in_dir, preview_plan_of, CaptionCue, PlaybackSource,
    PlaybackTimeline,
};

use audio::{AudioRuntime, LevelTap};
use drawn::Drawn;
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Maximum number of decoded frames kept ahead of the UI.
pub const DEFAULT_DECODE_QUEUE_CAPACITY: usize = 4;
/// Maximum number of events waiting for the UI adapter.
pub const DEFAULT_EVENT_QUEUE_CAPACITY: usize = 64;
const COMMAND_QUEUE_CAPACITY: usize = 32;
const CLOCK_EVENT_INTERVAL: Duration = Duration::from_millis(50);
const WORKER_TICK: Duration = Duration::from_millis(2);

/// Playback failures are kept independent from the runtime protocol. The app
/// maps them to its UI/runtime error type at the adapter boundary.
#[derive(Debug, thiserror::Error)]
pub enum PlaybackError {
    #[error("invalid playback project: {0}")]
    InvalidProject(String),
    #[error("invalid playback value: {0}")]
    InvalidValue(String),
    #[error("playback command queue is full")]
    CommandQueueFull,
    #[error("playback worker is unavailable")]
    WorkerUnavailable,
    #[error("ffmpeg error: {0}")]
    Ffmpeg(String),
    #[error("audio output unavailable: {0}")]
    Audio(String),
}

/// The source used for the playback clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockSource {
    /// The platform audio callback advances the clock.
    AudioDevice,
    /// Monotonic time, when no output device is available or the one that
    /// is has stopped asking for sound.
    MonotonicFallback,
}

/// Playback state visible to the editor adapter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlaybackState {
    #[default]
    Ready,
    Playing,
    Paused,
    Ended,
}

/// A clock update emitted while a session is open.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaybackClock {
    pub position: f64,
    pub duration: f64,
    pub source: ClockSource,
    /// Frames the presenter skipped because they were late: drawn after a
    /// later frame was already due, or never delivered because the client was
    /// not taking frames. Counted while playing, and reset when a project
    /// opens and on every seek.
    pub dropped: u64,
}

/// The program's level where it is being heard, read from the sound as it
/// is mixed. Levels are in dBFS (0 dB is a full-scale sample, so they are
/// zero or below) and loudness in LUFS; anything quieter than
/// [`LEVEL_FLOOR_DB`] reads as the floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    /// The sample peak of left and right over the blocks of the mix
    /// (1024 frames at 48 kHz, about 21 ms each) heard since the previous
    /// reading, so a transient between two polls is never missed.
    pub peak: [f32; 2],
    /// The RMS of left and right over the same blocks, unweighted: a
    /// full-scale sine reads −3.01 dBFS.
    pub rms: [f32; 2],
    /// BS.1770-4 loudness of the last 400 ms; `None` until 400 ms have
    /// been mixed since playback started or moved.
    pub momentary: Option<f32>,
    /// BS.1770-4 loudness of the last 3 s; `None` until 3 s have been
    /// mixed since playback started or moved.
    pub short_term: Option<f32>,
    /// The program time, in seconds, at the end of the newest block heard.
    pub at: f64,
}

/// One composited RGBA video frame.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaybackFrame {
    pub sequence: u64,
    pub timeline_time: f64,
    pub source_time: f64,
    pub clip_id: String,
    pub width: u32,
    pub height: u32,
    pub pixels: Arc<[u8]>,
    pub captions: Vec<CaptionCue>,
}

impl PlaybackFrame {
    /// Return the expected byte length for an RGBA frame.
    pub fn byte_len(&self) -> Option<usize> {
        usize::try_from(self.width)
            .ok()
            .and_then(|width| {
                usize::try_from(self.height)
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(4))
    }

    /// Whether the frame contains exactly one RGBA byte per channel per pixel.
    pub fn has_valid_pixels(&self) -> bool {
        self.byte_len() == Some(self.pixels.len())
    }
}

/// Events delivered to the UI adapter. Frame events may be dropped when the
/// bounded event queue is full; control events are retained in a small bounded
/// pending queue so a slow UI can never stall decoding or lose terminal state.
#[derive(Debug)]
pub enum PlaybackEvent {
    Opened {
        duration: f64,
        width: u32,
        height: u32,
    },
    StateChanged(PlaybackState),
    Clock(PlaybackClock),
    Frame(PlaybackFrame),
    Ended,
    Error(PlaybackError),
}

#[derive(Debug)]
enum WorkerCommand {
    Open {
        project: Box<gauge_model::Project>,
        catalog: Option<Arc<gauge_model::Catalog>>,
        request_id: u64,
    },
    Play,
    Pause,
    Seek(SeekRequest),
    SeekWake,
    SetVolume(f32),
    Shutdown,
}

#[derive(Debug)]
struct SeekRequest {
    position: f64,
    request_id: u64,
    /// The draw epoch the seek is served under: its own request, or for a
    /// scrub that follows a scrub, the one the run of scrubs began under, so
    /// the picture being drawn for the pointer's last position is finished
    /// and shown, not cancelled by the next position.
    serve_epoch: u64,
    /// False while the pointer is still moving. The worker then shows the
    /// quick moving-scale picture and leaves the full-resolution frame for
    /// the seek that follows once the pointer settles.
    exact: bool,
}

#[derive(Debug)]
struct ControlState {
    next_request_id: u64,
    visible_epoch: u64,
    latest_seek: Option<SeekRequest>,
    /// The last open asked for that the worker has not come to yet: a seek asked for after
    /// it is of the program it opens, and waits for it.
    pending_open: Option<u64>,
    /// Bumped on every open and exact seek, and on the first scrub of a run,
    /// so an in-flight draw can stop.
    epoch: Arc<AtomicU64>,
    /// The last seek asked for was a scrub.
    scrubbing: bool,
    /// The worker is playing, as it last said: a scrub then is a seek like
    /// any other, and starts no run.
    playing: bool,
    /// Set once the session is closed. The worker stops on it even when
    /// its command queue was too full to take the Shutdown.
    shutdown: bool,
}

impl ControlState {
    fn new() -> Self {
        Self {
            // Epoch zero belongs to the initial project events. Start
            // requests at one so the first seek/open can invalidate them.
            next_request_id: 1,
            visible_epoch: 0,
            latest_seek: None,
            pending_open: None,
            epoch: Arc::new(AtomicU64::new(0)),
            scrubbing: false,
            playing: false,
            shutdown: false,
        }
    }

    fn allocate_request_id(&mut self) -> u64 {
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        self.epoch.store(request_id, Ordering::Release);
        request_id
    }
}

/// Cloneable control handle for a playback worker.
#[derive(Clone, Debug)]
pub struct PlaybackHandle {
    commands: SyncSender<WorkerCommand>,
    control: Arc<Mutex<ControlState>>,
}

impl PlaybackHandle {
    /// Replace the project without touching the editor's canonical runtime.
    pub fn open(&self, project: gauge_model::Project) -> Result<(), PlaybackError> {
        self.open_impl(project, None)
    }

    /// Replace the project and its project-scoped catalog without touching the canonical runtime.
    pub fn open_with_catalog(
        &self,
        project: gauge_model::Project,
        catalog: Arc<gauge_model::Catalog>,
    ) -> Result<(), PlaybackError> {
        self.open_impl(project, Some(catalog))
    }

    fn open_impl(
        &self,
        project: gauge_model::Project,
        catalog: Option<Arc<gauge_model::Catalog>>,
    ) -> Result<(), PlaybackError> {
        let mut control = self.lock_control();
        let request_id = control.allocate_request_id();
        control.scrubbing = false;
        let result = self.send(WorkerCommand::Open {
            project: Box::new(project),
            catalog,
            request_id,
        });
        if result.is_ok() {
            // Publish the boundary when the command is accepted so events
            // from an earlier open cannot escape while this one is queued.
            control.visible_epoch = control.visible_epoch.max(request_id);
            control.pending_open = Some(request_id);
        }
        result
    }

    pub fn play(&self) -> Result<(), PlaybackError> {
        self.lock_control().scrubbing = false;
        self.send(WorkerCommand::Play)
    }

    pub fn pause(&self) -> Result<(), PlaybackError> {
        self.lock_control().scrubbing = false;
        self.send(WorkerCommand::Pause)
    }

    pub fn seek(&self, position: f64) -> Result<(), PlaybackError> {
        self.enqueue_seek(position, true)
    }

    /// Show a quick preview picture for `position` while scrubbing. A later
    /// [`Self::seek`] fills in the exact full-resolution frame.
    pub fn scrub(&self, position: f64) -> Result<(), PlaybackError> {
        self.enqueue_seek(position, false)
    }

    fn enqueue_seek(&self, position: f64, exact: bool) -> Result<(), PlaybackError> {
        if !position.is_finite() || position < 0.0 {
            return Err(PlaybackError::InvalidValue(
                "seek position must be finite and nonnegative".into(),
            ));
        }
        let mut control = self.lock_control();
        // A scrub after a scrub joins the run: the rough picture in flight
        // is finished and stays visible, and this position is served next.
        let joins = !exact && control.scrubbing && !control.playing;
        let (request_id, serve_epoch) = if joins {
            let request_id = control.next_request_id;
            control.next_request_id = request_id.wrapping_add(1);
            (request_id, control.epoch.load(Ordering::Acquire))
        } else {
            let request_id = control.allocate_request_id();
            (request_id, request_id)
        };
        let result = self.commands.try_send(WorkerCommand::SeekWake);
        match result {
            Ok(()) | Err(TrySendError::Full(_)) => {
                control.scrubbing = !exact;
                control.latest_seek = Some(SeekRequest {
                    position,
                    request_id,
                    serve_epoch,
                    exact,
                });
                if !joins {
                    control.visible_epoch = request_id;
                }
                Ok(())
            }
            Err(TrySendError::Disconnected(_)) => Err(PlaybackError::WorkerUnavailable),
        }
    }

    pub fn set_volume(&self, volume: f32) -> Result<(), PlaybackError> {
        if !volume.is_finite() || !(0.0..=1.0).contains(&volume) {
            return Err(PlaybackError::InvalidValue(
                "volume must be finite and between 0 and 1".into(),
            ));
        }
        self.send(WorkerCommand::SetVolume(volume))
    }

    /// Stop the worker. A new epoch cancels the draw under way, and the
    /// command only wakes the worker, so a full queue cannot keep it running.
    pub fn shutdown(&self) -> Result<(), PlaybackError> {
        let mut control = self.lock_control();
        control.shutdown = true;
        control.allocate_request_id();
        match self.commands.try_send(WorkerCommand::Shutdown) {
            Ok(()) | Err(TrySendError::Full(_)) => Ok(()),
            Err(TrySendError::Disconnected(_)) => Err(PlaybackError::WorkerUnavailable),
        }
    }

    fn send(&self, command: WorkerCommand) -> Result<(), PlaybackError> {
        self.commands
            .try_send(command)
            .map_err(|error| match error {
                TrySendError::Full(_) => PlaybackError::CommandQueueFull,
                TrySendError::Disconnected(_) => PlaybackError::WorkerUnavailable,
            })
    }

    fn lock_control(&self) -> std::sync::MutexGuard<'_, ControlState> {
        self.control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// A worker-backed playback session.
pub struct PlaybackSession {
    handle: PlaybackHandle,
    events: Receiver<QueuedEvent>,
    control: Arc<Mutex<ControlState>>,
    levels: Option<LevelTap>,
}

struct QueuedEvent {
    epoch: u64,
    event: PlaybackEvent,
}

impl PlaybackSession {
    /// Open a typed project and start its non-UI playback worker.
    pub fn open(
        project: gauge_model::Project,
        config: PlaybackConfig,
    ) -> Result<Self, PlaybackError> {
        // The program is compiled once, for its sound and for its pictures.
        let timeline = PlaybackTimeline::compiled_in_dir(
            &project,
            config.resolved_catalog(),
            config.sequence.as_deref(),
            config.base_dir.clone(),
        )?;
        let (command_tx, command_rx) = mpsc::sync_channel(COMMAND_QUEUE_CAPACITY);
        let event_queue_capacity = config.event_queue_capacity.max(8);
        let (event_tx, event_rx) = mpsc::sync_channel::<QueuedEvent>(event_queue_capacity);
        let control = Arc::new(Mutex::new(ControlState::new()));
        let epoch = Arc::clone(
            &control
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .epoch,
        );
        let drawn = if timeline.plan().is_some() {
            Some(Drawn::open_for(
                &timeline,
                config.sequence.as_deref(),
                config.frame_size(),
                config.pass,
                Arc::clone(&epoch),
                &config.drawers,
            )?)
        } else {
            None
        };
        let audio = AudioRuntime::spawn(timeline.clone(), config.audio_enabled)?;
        let levels = audio.levels();
        let worker = Worker {
            timeline,
            config,
            commands: command_rx,
            events: event_tx,
            audio,
            state: PlaybackState::Ready,
            position: 0.0,
            sequence: 0,
            preview_requested: true,
            last_clock_event: Instant::now(),
            volume: 1.0,
            pending_events: VecDeque::new(),
            pending_event_capacity: event_queue_capacity,
            control: Arc::clone(&control),
            event_epoch: 0,
            deferred_command: None,
            preview_rough: false,
            serve_epoch: 0,
            epoch,
            drawn,
            drawn_ready: BTreeMap::new(),
            drawn_shown: None,
            rough_shown: None,
            dropped: 0,
        };
        thread::Builder::new()
            .name("gauge-playback".into())
            .spawn(move || worker.run())
            .map_err(|error| PlaybackError::Ffmpeg(format!("failed to start worker: {error}")))?;
        Ok(Self {
            handle: PlaybackHandle {
                commands: command_tx,
                control: Arc::clone(&control),
            },
            events: event_rx,
            control,
            levels: Some(levels),
        })
    }

    pub fn handle(&self) -> PlaybackHandle {
        self.handle.clone()
    }

    pub fn play(&self) -> Result<(), PlaybackError> {
        self.handle.play()
    }

    pub fn pause(&self) -> Result<(), PlaybackError> {
        self.handle.pause()
    }

    pub fn seek(&self, position: f64) -> Result<(), PlaybackError> {
        self.handle.seek(position)
    }

    pub fn scrub(&self, position: f64) -> Result<(), PlaybackError> {
        self.handle.scrub(position)
    }

    /// The program's level now, a reading meant to be polled (about 20
    /// times a second is plenty) by one reader: each reading covers what
    /// was heard since the previous one, and repeats it while nothing newer
    /// has been heard. `None` while nothing mixed is
    /// being heard: paused, stopped, just started or moved, or with audio
    /// disabled in the [`PlaybackConfig`]. Without an output device the
    /// program is still mixed in real time and metered.
    pub fn levels(&self) -> Option<Levels> {
        self.levels.as_ref().and_then(LevelTap::latest)
    }

    pub fn try_next_event(&self) -> Option<PlaybackEvent> {
        loop {
            let event = self.events.try_recv().ok()?;
            if event.epoch >= self.current_epoch() {
                return Some(event.event);
            }
        }
    }

    pub fn next_event_timeout(&self, timeout: Duration) -> Option<PlaybackEvent> {
        let started = Instant::now();
        loop {
            let remaining = timeout.saturating_sub(started.elapsed());
            let event = self.events.recv_timeout(remaining).ok()?;
            if event.epoch >= self.current_epoch() {
                return Some(event.event);
            }
        }
    }

    pub fn drain_events(&self) -> impl Iterator<Item = PlaybackEvent> + '_ {
        std::iter::from_fn(move || self.try_next_event())
    }

    fn current_epoch(&self) -> u64 {
        self.control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .visible_epoch
    }
}

impl Drop for PlaybackSession {
    fn drop(&mut self) {
        // It fails only for a worker that is gone already, which has nothing left to stop.
        let _ = self.handle.shutdown();
    }
}

/// The first frame to draw while frame `now` is due. The one showing is not drawn again: it would take a
/// drawer from those ahead.
fn first_to_draw(now: i64, shown: Option<i64>) -> i64 {
    shown.map_or(now, |shown| now.max(shown + 1))
}

/// Configuration for the playback worker and compositor drawers.
#[derive(Clone, Debug)]
pub struct PlaybackConfig {
    pub decode_queue_capacity: usize,
    pub event_queue_capacity: usize,
    pub frame_width: Option<u32>,
    pub frame_height: Option<u32>,
    pub audio_enabled: bool,
    /// Retained for caller compatibility; playback always draws through `gauge-compose`.
    pub composited: bool,
    /// Which compositor pass to draw live (`Picture` by default; `Clay`, `Relative`/`Depth`,
    /// `Normals`, `Ids`, `Motion`).
    pub pass: gauge_model::Pass,
    /// Active sequence id to play (first sequence when `None`).
    pub sequence: Option<String>,
    /// What lets the compositor's frames begin, for whoever opened the session to close
    /// before the process exits. Its own unless one is given.
    pub drawers: Drawers,
    /// Project-scoped catalog (with project-local looks) used to expand and draw this session.
    pub catalog: Option<Arc<gauge_model::Catalog>>,
    /// Optional project directory used to resolve relative sidecars.
    pub base_dir: Option<PathBuf>,
}

impl Default for PlaybackConfig {
    fn default() -> Self {
        Self {
            decode_queue_capacity: DEFAULT_DECODE_QUEUE_CAPACITY,
            event_queue_capacity: DEFAULT_EVENT_QUEUE_CAPACITY,
            frame_width: None,
            frame_height: None,
            audio_enabled: true,
            composited: true,
            pass: gauge_model::Pass::Picture,
            sequence: None,
            drawers: Drawers::default(),
            catalog: None,
            base_dir: None,
        }
    }
}

impl PlaybackConfig {
    fn resolved_catalog(&self) -> Arc<gauge_model::Catalog> {
        self.catalog
            .clone()
            .unwrap_or_else(gauge_model::Catalog::bundled_arc)
    }

    /// Bound the number of drawn video frames kept ahead of the UI.
    pub fn with_decode_queue_capacity(mut self, capacity: usize) -> Self {
        self.decode_queue_capacity = capacity.max(1);
        self
    }

    pub fn with_audio_enabled(mut self, enabled: bool) -> Self {
        self.audio_enabled = enabled;
        self
    }

    pub fn with_frame_size(mut self, width: u32, height: u32) -> Self {
        self.frame_width = Some(width.max(2));
        self.frame_height = Some(height.max(2));
        self
    }

    /// Draw the picture with the compositor (always active).
    pub fn with_composited(mut self, composited: bool) -> Self {
        self.composited = composited;
        self
    }

    /// Select which compositor pass to draw live.
    pub fn with_pass(mut self, pass: gauge_model::Pass) -> Self {
        self.pass = pass;
        self
    }

    /// Select which sequence of the project to play (defaults to the first sequence when `None`).
    pub fn with_sequence(mut self, sequence: Option<String>) -> Self {
        self.sequence = sequence;
        self
    }

    /// Draw the compositor's frames only while `drawers` lets them begin: one set for every
    /// session of an owner that closes them all at once.
    pub fn with_drawers(mut self, drawers: Drawers) -> Self {
        self.drawers = drawers;
        self
    }

    /// Use an explicit project-scoped [`Catalog`] for look expansion and effect lookup.
    pub fn with_catalog(mut self, catalog: Arc<gauge_model::Catalog>) -> Self {
        self.catalog = Some(catalog);
        self
    }

    /// Resolve relative sidecars against `base_dir`.
    pub fn with_base_dir(mut self, base_dir: impl Into<PathBuf>) -> Self {
        self.base_dir = Some(base_dir.into());
        self
    }

    fn frame_size(&self) -> Option<(u32, u32)> {
        self.frame_width.zip(self.frame_height)
    }
}

struct Worker {
    timeline: PlaybackTimeline,
    config: PlaybackConfig,
    commands: Receiver<WorkerCommand>,
    events: SyncSender<QueuedEvent>,
    audio: AudioRuntime,
    state: PlaybackState,
    position: f64,
    sequence: u64,
    preview_requested: bool,
    last_clock_event: Instant,
    volume: f32,
    pending_events: VecDeque<QueuedEvent>,
    pending_event_capacity: usize,
    control: Arc<Mutex<ControlState>>,
    event_epoch: u64,
    deferred_command: Option<WorkerCommand>,
    preview_rough: bool,
    serve_epoch: u64,
    epoch: Arc<AtomicU64>,
    /// The compositor's pictures, and those drawn for the current seek by
    /// frame, with the share of the canvas each was drawn at.
    drawn: Option<Drawn>,
    drawn_ready: BTreeMap<i64, (PlaybackFrame, f64)>,
    drawn_shown: Option<i64>,
    /// The frame a scrub's rough picture last showed, drawn for the pointer's position or
    /// one near it.
    rough_shown: Option<i64>,
    /// Frames skipped as late since the last open or seek.
    dropped: u64,
}

impl Worker {
    fn run(mut self) {
        self.emit(PlaybackEvent::Opened {
            duration: self.timeline.duration,
            width: self.timeline.width,
            height: self.timeline.height,
        });
        self.emit(PlaybackEvent::StateChanged(self.state));
        self.emit_clock(true);

        loop {
            self.flush_pending_events();
            let timeout = if self.state == PlaybackState::Playing || self.preview_requested {
                WORKER_TICK
            } else {
                Duration::from_millis(100)
            };
            let command = self.next_command(timeout);
            if let Some(command) = command
                && !self.handle_command(command)
            {
                break;
            }
            if self.pending_events.is_empty() {
                if self.state == PlaybackState::Playing {
                    self.tick_playing();
                } else if self.preview_requested {
                    self.tick_preview();
                }
            }
            if self.last_clock_event.elapsed() >= CLOCK_EVENT_INTERVAL {
                self.emit_clock(false);
            }
            self.flush_pending_events();
        }
        self.audio.shutdown();
    }

    fn next_command(&mut self, timeout: Duration) -> Option<WorkerCommand> {
        if self.shutdown_requested() {
            return Some(WorkerCommand::Shutdown);
        }
        if let Some(command) = self.deferred_command.take() {
            return Some(command);
        }
        // With every sender gone nothing can reach the worker again.
        let command = match self.commands.try_recv() {
            Ok(command) => Some(command),
            Err(TryRecvError::Disconnected) => return Some(WorkerCommand::Shutdown),
            Err(TryRecvError::Empty) => {
                self.take_seek_request()
                    .map(WorkerCommand::Seek)
                    .or_else(|| match self.commands.recv_timeout(timeout) {
                        Ok(command) => Some(command),
                        Err(RecvTimeoutError::Disconnected) => Some(WorkerCommand::Shutdown),
                        Err(RecvTimeoutError::Timeout) => None,
                    })
            }
        }?;
        if let WorkerCommand::Open { request_id, .. } = &command
            && let Some(request) = self.take_seek_request_before(*request_id)
        {
            self.deferred_command = Some(command);
            return Some(WorkerCommand::Seek(request));
        }
        Some(command)
    }

    fn shutdown_requested(&self) -> bool {
        self.control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .shutdown
    }

    /// The seek that waits, unless it was asked for after an open the worker has not come
    /// to: served now, by a wake left from before that open, it would show the program
    /// being replaced, and the one opened would be left where it opens.
    fn take_seek_request(&mut self) -> Option<SeekRequest> {
        let mut control = self
            .control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let after_open = control.pending_open.is_some_and(|open| {
            control
                .latest_seek
                .as_ref()
                .is_some_and(|request| request.request_id > open)
        });
        if after_open {
            return None;
        }
        control.latest_seek.take()
    }

    fn take_seek_request_before(&mut self, request_id: u64) -> Option<SeekRequest> {
        let mut control = self
            .control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if control
            .latest_seek
            .as_ref()
            .is_some_and(|request| request.request_id < request_id)
        {
            control.latest_seek.take()
        } else {
            None
        }
    }

    fn accept_open(&mut self, request_id: u64) {
        self.event_epoch = request_id;
        self.pending_events.clear();
        let mut control = self
            .control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        control.visible_epoch = control.visible_epoch.max(request_id);
        if control.pending_open == Some(request_id) {
            control.pending_open = None;
        }
    }

    fn handle_command(&mut self, command: WorkerCommand) -> bool {
        match command {
            WorkerCommand::Open {
                project,
                catalog,
                request_id,
            } => {
                if let Some(catalog) = catalog {
                    self.config.catalog = Some(catalog);
                }
                match PlaybackTimeline::compiled_in_dir(
                    &project,
                    self.config.resolved_catalog(),
                    self.config.sequence.as_deref(),
                    self.config.base_dir.clone(),
                ) {
                    Ok(timeline) => {
                        self.accept_open(request_id);
                        self.drawn = None;
                        if timeline.plan().is_some() {
                            let size = self.config.frame_size();
                            let drawers = &self.config.drawers;
                            let pass = self.config.pass;
                            let seq = self.config.sequence.as_deref();
                            match Drawn::open_for(
                                &timeline,
                                seq,
                                size,
                                pass,
                                Arc::clone(&self.epoch),
                                drawers,
                            ) {
                                Ok(drawn) => self.drawn = Some(drawn),
                                Err(error) => self.emit(PlaybackEvent::Error(error)),
                            }
                        }
                        self.reset_drawn();
                        self.timeline = timeline.clone();
                        self.audio.open(timeline);
                        self.dropped = 0;
                        self.position = 0.0;
                        self.preview_requested = true;
                        self.set_state(PlaybackState::Ready);
                        self.emit(PlaybackEvent::Opened {
                            duration: self.timeline.duration,
                            width: self.timeline.width,
                            height: self.timeline.height,
                        });
                        self.emit_clock(true);
                    }
                    Err(error) => {
                        self.accept_open(request_id);
                        self.emit(PlaybackEvent::Error(error));
                    }
                }
            }
            WorkerCommand::Play => self.start_playing(),
            WorkerCommand::Pause => self.pause_playing(),
            WorkerCommand::SeekWake => {
                if let Some(request) = self.take_seek_request() {
                    self.seek_to(request);
                }
            }
            WorkerCommand::Seek(request) => self.seek_to(request),
            WorkerCommand::SetVolume(volume) => {
                self.volume = volume;
                self.audio.set_volume(volume);
            }
            WorkerCommand::Shutdown => return false,
        }
        true
    }

    fn start_playing(&mut self) {
        if self.timeline.duration <= 0.0 {
            return;
        }
        if self.position >= self.timeline.duration {
            self.position = 0.0;
        }
        self.audio.play(self.position);
        // The composited picture showing, a paused seek's or the last played before a pause,
        // is not drawn or shown again: playing goes on after it, as it does after each frame
        // it shows. Started over from the beginning, the playhead is before it: forgotten.
        let now = self
            .drawn
            .as_ref()
            .map(|drawn| drawn.index_at(self.position));
        let showing = self
            .drawn_shown
            .filter(|shown| now.is_some_and(|now| *shown <= now));
        self.reset_drawn();
        self.drawn_shown = showing;
        self.preview_requested = false;
        self.set_state(PlaybackState::Playing);
        self.emit_clock(true);
    }

    fn pause_playing(&mut self) {
        if self.state == PlaybackState::Playing {
            self.position = self.clock().position;
            self.audio.pause();
            self.set_state(PlaybackState::Paused);
            self.preview_requested = false;
            self.emit_clock(true);
        }
    }

    fn seek_to(&mut self, request: SeekRequest) {
        let SeekRequest {
            position,
            request_id,
            serve_epoch,
            exact,
        } = request;
        // A newer pointer position already replaced this one.
        if self.seek_waiting() {
            return;
        }
        self.event_epoch = request_id;
        self.serve_epoch = serve_epoch;
        self.pending_events.clear();
        let next = position.min(self.timeline.duration.max(0.0));
        let was_playing = self.state == PlaybackState::Playing;
        self.audio.seek(next);
        self.position = next;
        self.dropped = 0;
        self.reset_drawn();
        let scrub = !exact && !was_playing;
        self.preview_rough = scrub;
        if !scrub {
            self.rough_shown = None;
        }
        self.preview_requested = !was_playing;
        if was_playing {
            self.audio.play(next);
            self.preview_requested = false;
            self.preview_rough = false;
        }
        self.emit_clock(true);
        // A seek advances the visible event epoch. Repeat the current state
        // so a state transition queued before the seek cannot be filtered
        // away without leaving clients with an out-of-date state.
        self.emit(PlaybackEvent::StateChanged(self.state));
    }

    fn seek_waiting(&self) -> bool {
        self.control
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .latest_seek
            .is_some()
    }

    /// Playing composited: draw the frames just ahead of the clock and show
    /// the newest one due.
    fn tick_playing(&mut self) {
        let position = self.clock().position.min(self.timeline.duration.max(0.0));
        self.position = position;
        if position >= self.timeline.duration && self.timeline.duration > 0.0 {
            self.audio.pause();
            self.set_state(PlaybackState::Ended);
            self.reset_drawn();
            self.emit(PlaybackEvent::Ended);
            self.emit_clock(true);
            return;
        }
        self.collect_drawn(true);
        let Some(drawn) = self.drawn.as_mut() else {
            return;
        };
        let now = drawn.index_at(position);
        let ahead = self.config.decode_queue_capacity.max(1) as i64;
        let scale = drawn.moving();
        for index in first_to_draw(now, self.drawn_shown)..=(now + ahead).min(drawn.last()) {
            if !self.drawn_ready.contains_key(&index)
                && !drawn.request(index, scale, self.serve_epoch)
            {
                break;
            }
        }
        let due = self
            .drawn_ready
            .range(..=now)
            .next_back()
            .map(|(index, _)| *index);
        if let Some(index) = due {
            let later = self.drawn_ready.split_off(&(index + 1));
            let (frame, _) = std::mem::replace(&mut self.drawn_ready, later)
                .remove(&index)
                .expect(
                    "`index` is a key of `drawn_ready`, and `split_off` takes only those after it",
                );
            if self.drawn_shown.is_none_or(|shown| index > shown) {
                // The frames between the last one shown and this were not
                // drawn in time.
                if let Some(shown) = self.drawn_shown {
                    self.dropped += (index - shown - 1).max(0) as u64;
                }
                self.drawn_shown = Some(index);
                self.emit(PlaybackEvent::Frame(frame));
            }
        }
    }

    /// Paused composited: draw the frame at the position, quickly first when
    /// scrubbing.
    fn tick_preview(&mut self) {
        // A rough picture is drawn through even with the pointer's next
        // position waiting: dropped for it, a moving pointer would show none.
        // Not once an exact seek or an open has cancelled it, though.
        let cancelled = self.epoch.load(Ordering::Acquire) != self.serve_epoch;
        if self.seek_waiting() && (!self.preview_rough || cancelled) {
            self.preview_requested = false;
            self.preview_rough = false;
            return;
        }
        self.collect_drawn(false);
        let Some(drawn) = self.drawn.as_mut() else {
            self.preview_requested = false;
            return;
        };
        let index = drawn.index_at(self.position);
        let wanted = if self.preview_rough {
            drawn.moving()
        } else {
            drawn.still()
        };
        if let Some((frame, scale)) = self.drawn_ready.remove(&index) {
            self.drawn_shown = Some(index);
            self.rough_shown = Some(index);
            self.drawn_ready.clear();
            self.emit(PlaybackEvent::Frame(frame));
            if scale >= wanted {
                self.preview_requested = false;
                self.preview_rough = false;
                return;
            }
        } else if self.preview_rough
            && let Some(near) = self
                .drawn_ready
                .keys()
                .copied()
                .min_by_key(|ready| (ready - index).abs())
            // Never one farther from the pointer than the last shown.
            && self
                .rough_shown
                .is_none_or(|shown| (near - index).abs() < (shown - index).abs())
            && let Some((frame, _)) = self.drawn_ready.remove(&near)
        {
            self.rough_shown = Some(near);
            // Drawn for where the pointer was a moment ago in this run of
            // scrubs: shown meanwhile, so the picture follows the pointer.
            self.drawn_ready.clear();
            self.emit(PlaybackEvent::Frame(frame));
        }
        let Some(drawn) = self.drawn.as_mut() else {
            return;
        };
        if !drawn.is_drawing(index, self.serve_epoch) {
            drawn.request(index, wanted, self.serve_epoch);
        }
    }

    /// Keep the frames drawn for the current seek.
    fn collect_drawn(&mut self, playing: bool) {
        let Some(drawn) = self.drawn.as_mut() else {
            return;
        };
        for drawing in drawn.take(playing) {
            let Some(picture) = drawing.frame else {
                continue;
            };
            let late = playing && self.drawn_shown.is_some_and(|shown| drawing.index <= shown);
            if drawing.epoch != self.serve_epoch || late {
                continue;
            }
            let timeline_time = drawn.seconds(drawing.index);
            let frame = PlaybackFrame {
                sequence: self.sequence,
                timeline_time,
                source_time: timeline_time,
                clip_id: String::new(),
                width: picture.width,
                height: picture.height,
                pixels: Arc::from(picture.rgba.into_boxed_slice()),
                captions: self.timeline.captions_at(timeline_time),
            };
            self.sequence += 1;
            let sharper = self
                .drawn_ready
                .get(&drawing.index)
                .is_none_or(|(_, scale)| *scale < drawing.scale);
            if sharper {
                self.drawn_ready
                    .insert(drawing.index, (frame, drawing.scale));
            }
        }
    }

    fn reset_drawn(&mut self) {
        self.drawn_ready.clear();
        self.drawn_shown = None;
    }

    fn set_state(&mut self, state: PlaybackState) {
        if self.state != state {
            self.state = state;
            {
                // A run of scrubs is of one paused stretch: what is drawn for it would
                // pass for the frames of the playing before or after.
                let mut control = self
                    .control
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                control.playing = state == PlaybackState::Playing;
                control.scrubbing = false;
            }
            self.emit(PlaybackEvent::StateChanged(state));
        }
    }

    fn clock(&self) -> PlaybackClock {
        PlaybackClock {
            dropped: self.dropped,
            ..self.audio.clock(self.timeline.duration)
        }
    }

    fn emit_clock(&mut self, force: bool) {
        if force || self.last_clock_event.elapsed() >= CLOCK_EVENT_INTERVAL {
            self.last_clock_event = Instant::now();
            self.emit(PlaybackEvent::Clock(self.clock()));
        }
    }

    fn emit(&mut self, event: PlaybackEvent) {
        self.flush_pending_events();
        let event = QueuedEvent {
            epoch: self.event_epoch,
            event,
        };
        match self.events.try_send(event) {
            Ok(()) | Err(TrySendError::Disconnected(_)) => {}
            Err(TrySendError::Full(event)) => {
                if matches!(&event.event, PlaybackEvent::Frame(_)) {
                    // The client is not keeping up: this frame is never seen.
                    if self.state == PlaybackState::Playing {
                        self.dropped += 1;
                    }
                    return;
                }
                if matches!(&event.event, PlaybackEvent::Clock(_)) {
                    if let Some(existing) = self
                        .pending_events
                        .iter_mut()
                        .find(|pending| matches!(&pending.event, PlaybackEvent::Clock(_)))
                    {
                        *existing = event;
                    } else {
                        self.queue_pending(event);
                    }
                } else {
                    self.queue_pending(event);
                }
            }
        }
    }

    fn flush_pending_events(&mut self) {
        while let Some(event) = self.pending_events.pop_front() {
            match self.events.try_send(event) {
                Ok(()) | Err(TrySendError::Disconnected(_)) => {}
                Err(TrySendError::Full(event)) => {
                    self.pending_events.push_front(event);
                    break;
                }
            }
        }
    }

    fn queue_pending(&mut self, event: QueuedEvent) {
        if self.pending_events.len() >= self.pending_event_capacity {
            if let Some(index) = self
                .pending_events
                .iter()
                .position(|pending| matches!(&pending.event, PlaybackEvent::Clock(_)))
            {
                self.pending_events.remove(index);
            } else {
                self.pending_events.pop_front();
            }
        }
        self.pending_events.push_back(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project_with_world() -> gauge_model::Project {
        let mut world = gauge_model::World::metric_y_up();
        world.seconds = Some(3.0);
        let mut project = gauge_model::Project::new("Playback");
        project.sequences.push(gauge_model::Sequence {
            id: gauge_model::Id::new("s1").expect("id"),
            name: "Main".into(),
            rate: gauge_model::Rate::FPS_30,
            drop_frame: false,
            width: 320,
            height: 180,
            sample_rate: 48_000,
            color: gauge_model::ColorSpace::Rec709,
            start: gauge_model::Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            world: Some(world),
            warp: None,
        });
        project
    }

    #[test]
    fn frame_byte_validation_rejects_truncated_rgba() {
        let frame = PlaybackFrame {
            sequence: 0,
            timeline_time: 0.0,
            source_time: 0.0,
            clip_id: String::new(),
            width: 2,
            height: 2,
            pixels: Arc::from(vec![0_u8; 3].into_boxed_slice()),
            captions: Vec::new(),
        };
        assert!(!frame.has_valid_pixels());
    }

    fn worker_on(
        command_receiver: Receiver<WorkerCommand>,
        control: Arc<Mutex<ControlState>>,
    ) -> (Worker, Receiver<QueuedEvent>) {
        let timeline = PlaybackTimeline::from_project(&project_with_world()).expect("timeline");
        let (events, event_receiver) = mpsc::sync_channel(16);
        let epoch = Arc::clone(&control.lock().expect("control").epoch);
        let audio = AudioRuntime::spawn(timeline.clone(), false).expect("audio worker");
        let worker = Worker {
            timeline,
            config: PlaybackConfig::default().with_audio_enabled(false),
            commands: command_receiver,
            events,
            audio,
            state: PlaybackState::Ready,
            position: 0.0,
            sequence: 0,
            preview_requested: false,
            last_clock_event: Instant::now(),
            volume: 1.0,
            pending_events: VecDeque::new(),
            pending_event_capacity: 16,
            control: Arc::clone(&control),
            event_epoch: 0,
            deferred_command: None,
            preview_rough: false,
            serve_epoch: 0,
            epoch,
            drawn: None,
            drawn_ready: BTreeMap::new(),
            drawn_shown: None,
            rough_shown: None,
            dropped: 0,
        };
        (worker, event_receiver)
    }

    /// Run `worker` and wait a while for it to return.
    fn worker_exits(worker: Worker) -> bool {
        let thread = thread::spawn(move || worker.run());
        let deadline = Instant::now() + Duration::from_secs(5);
        while !thread.is_finished() {
            if Instant::now() >= deadline {
                return false;
            }
            thread::sleep(Duration::from_millis(5));
        }
        thread.join().is_ok()
    }

    #[test]
    fn worker_stops_when_its_full_queue_cannot_take_the_shutdown() {
        let (commands, command_receiver) = mpsc::sync_channel(COMMAND_QUEUE_CAPACITY);
        let control = Arc::new(Mutex::new(ControlState::new()));
        let (worker, _events) = worker_on(command_receiver, Arc::clone(&control));
        let handle = PlaybackHandle { commands, control };
        for _ in 0..COMMAND_QUEUE_CAPACITY {
            handle
                .commands
                .try_send(WorkerCommand::SeekWake)
                .expect("room in the queue");
        }
        assert!(matches!(
            handle.commands.try_send(WorkerCommand::SeekWake),
            Err(TrySendError::Full(_))
        ));
        handle.shutdown().expect("shutdown with a full queue");
        // A clone still holds the queue open, so only the flag stops it.
        let _kept = handle.clone();
        assert!(worker_exits(worker));
    }

    /// A program's frame shows from its first flick to its last, as the compositor counts the
    /// frame it draws: at its start in seconds, at every sample of the sound in it, a flick
    /// before the next frame starts, and not a flick earlier; and the frame after a time is the
    /// next frame's start.
    #[test]
    fn a_frame_shows_from_its_first_flick_to_its_last() {
        use gauge_model::time::FLICKS_PER_SECOND;
        for rate in [
            "16",
            "24",
            "25",
            "24000/1001",
            "30000/1001",
            "60",
            "60000/1001",
        ] {
            let project = gauge_lang::parse_document(
                &format!(
                    "gauge 1\nproject name=\"t\"\nsequence s1 rate={rate} size=64x36 audio=48000\n"
                ),
                gauge_model::Catalog::builtin(),
            )
            .expect("valid project")
            .project;
            let timeline = PlaybackTimeline::from_project(&project).expect("timeline");
            let rate = timeline.rate();
            let per_sample = FLICKS_PER_SECOND / 48_000;
            for frame in (0..200_000).step_by(997) {
                let (start, next) = (rate.time_of(frame), rate.time_of(frame + 1));
                let seconds = |flicks: i64| gauge_model::Time::from_flicks(flicks).seconds();
                assert_eq!(
                    timeline.frame_at(start.seconds()),
                    frame,
                    "{rate:?} {frame}"
                );
                assert_eq!(
                    timeline.frame_at(seconds(next.flicks() - 1)),
                    frame,
                    "{rate:?} {frame}"
                );
                assert_eq!(
                    timeline.frame_at(seconds(start.flicks() - 1)),
                    (frame - 1).max(0),
                    "{rate:?} {frame}"
                );
                assert_eq!(timeline.next_frame_start(start.seconds()), next.seconds());
                let first = -(-start.flicks()).div_euclid(per_sample);
                for sample in (first..).take_while(|sample| sample * per_sample < next.flicks()) {
                    let at = sample as f64 / 48_000.0;
                    assert_eq!(timeline.frame_at(at), frame, "{rate:?} {sample}");
                }
            }
        }
    }

    #[test]
    fn worker_stops_once_every_sender_is_gone() {
        let (commands, command_receiver) = mpsc::sync_channel(COMMAND_QUEUE_CAPACITY);
        let control = Arc::new(Mutex::new(ControlState::new()));
        let (worker, _events) = worker_on(command_receiver, control);
        for _ in 0..COMMAND_QUEUE_CAPACITY {
            commands
                .try_send(WorkerCommand::SeekWake)
                .expect("room in the queue");
        }
        drop(commands);
        assert!(worker_exits(worker));
    }

    #[test]
    fn rapid_opens_hide_events_from_superseded_projects() {
        let (command_tx, _command_rx) = mpsc::sync_channel(4);
        let (event_tx, event_rx) = mpsc::sync_channel(4);
        let control = Arc::new(Mutex::new(ControlState::new()));
        let handle = PlaybackHandle {
            commands: command_tx,
            control: Arc::clone(&control),
        };
        handle
            .open(gauge_model::Project::default())
            .expect("first open");
        handle
            .open(gauge_model::Project::default())
            .expect("second open");
        event_tx
            .send(QueuedEvent {
                epoch: 1,
                event: PlaybackEvent::Opened {
                    duration: 1.0,
                    width: 2,
                    height: 2,
                },
            })
            .expect("first event");
        event_tx
            .send(QueuedEvent {
                epoch: 2,
                event: PlaybackEvent::Opened {
                    duration: 2.0,
                    width: 2,
                    height: 2,
                },
            })
            .expect("second event");
        let session = PlaybackSession {
            handle,
            events: event_rx,
            control,
            levels: None,
        };
        assert!(matches!(
            session.try_next_event(),
            Some(PlaybackEvent::Opened { duration, .. }) if duration == 2.0
        ));
    }

    #[test]
    fn events_from_before_a_seek_are_filtered_at_the_session_boundary() {
        let (command_tx, _command_rx) = mpsc::sync_channel(1);
        let (event_tx, event_rx) = mpsc::sync_channel(2);
        let control = Arc::new(Mutex::new(ControlState::new()));
        event_tx
            .send(QueuedEvent {
                epoch: 0,
                event: PlaybackEvent::Frame(PlaybackFrame {
                    sequence: 0,
                    timeline_time: 0.0,
                    source_time: 0.0,
                    clip_id: String::new(),
                    width: 2,
                    height: 2,
                    pixels: Arc::from(vec![0_u8; 16].into_boxed_slice()),
                    captions: Vec::new(),
                }),
            })
            .expect("queued event");
        control.lock().expect("control").visible_epoch = 1;
        let session = PlaybackSession {
            handle: PlaybackHandle {
                commands: command_tx,
                control: Arc::clone(&control),
            },
            events: event_rx,
            control,
            levels: None,
        };
        assert!(session.try_next_event().is_none());
    }
}
