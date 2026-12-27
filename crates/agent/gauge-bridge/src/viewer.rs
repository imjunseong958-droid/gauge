//! The viewer's media worker: the program, or a rendered preview in its place, played as a
//! playback session, its frames put where the editor takes them and its clock, state and
//! levels said as events.

pub(crate) mod live;
pub(crate) mod preview;

use crate::event::{Preview, PreviewSide, PreviewStatus};
use crate::wake::Outbox;
use crate::{emit, error, meter, Command, Event, MediaProject, PendingSeek, Shared};
use gauge_model::Project;
use gauge_playback::{
    PlaybackConfig, PlaybackEvent, PlaybackFrame, PlaybackSession, PlaybackState,
};
use preview::{discard_preview, discard_previews, sweep_previews};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn dimension(value: f64) -> u32 {
    value.round().clamp(2.0, u32::MAX as f64) as u32
}

/// The viewer frame: the canvas of the project's first sequence, with its longest edge at
/// most 1920 pixels.
fn preview_frame_size(project: &Project) -> (u32, u32) {
    let (width, height) = project.sequences.first().map_or((1920, 1080), |sequence| {
        (sequence.width.max(2), sequence.height.max(2))
    });
    let scale = (1920.0 / f64::from(width.max(height))).min(1.0);
    (
        dimension(f64::from(width) * scale),
        dimension(f64::from(height) * scale),
    )
}

/// What the viewer plays and shows: the newest frame not taken yet, the seek it was last
/// asked for, the project to open next (the program, or a rendered preview of it), and the
/// proposal previewed live. Whoever holds both locks takes `project`'s first.
#[derive(Default)]
pub(crate) struct Showing {
    pub(crate) frame: Mutex<Option<PlaybackFrame>>,
    pub(crate) seek: Mutex<Option<PendingSeek>>,
    pub(crate) project: Mutex<Option<MediaProject>>,
    pub(crate) live: Mutex<Option<live::Previewed>>,
    /// The order `preview_live`s and the leaves of them were sent in.
    pub(crate) asks: live::Asks,
}

/// With `GAUGE_PLAYBACK_STATS` set, a line on stderr every 5 seconds of playing: frames shown and
/// dropped, and the size they came at, for measuring playback in the real editor.
struct PlaybackStats {
    on: bool,
    since: Instant,
    shown: u64,
    dropped: u64,
    dropped_before: u64,
    size: (u32, u32),
}

impl PlaybackStats {
    fn new() -> Self {
        Self {
            on: std::env::var_os("GAUGE_PLAYBACK_STATS").is_some(),
            since: Instant::now(),
            shown: 0,
            dropped: 0,
            dropped_before: 0,
            size: (0, 0),
        }
    }

    fn frame(&mut self, width: u32, height: u32) {
        self.shown += 1;
        self.size = (width, height);
    }

    fn clock(&mut self, dropped: u64) {
        self.dropped = dropped;
        if !self.on || self.since.elapsed() < Duration::from_secs(5) {
            return;
        }
        let spent = self.since.elapsed().as_secs_f64();
        eprintln!(
            "playback: {:.1} shown/s, {:.1} dropped/s, {}x{}",
            self.shown as f64 / spent,
            dropped.saturating_sub(self.dropped_before) as f64 / spent,
            self.size.0,
            self.size.1
        );
        self.shown = 0;
        self.dropped_before = dropped;
        self.since = Instant::now();
    }
}

/// Play what the viewer shows until the bridge closes: the program, or a rendered preview in
/// its place, each as it is put in the media slot.
pub(crate) fn media_worker(rx: Receiver<Command>, tx: Outbox, shared: Arc<Shared>) {
    let mut player = Player {
        stats: PlaybackStats::new(),
        session: None,
        opened: None,
        position: 0.0,
        playing: false,
        volume: 1.0,
        native: false,
        pass: gauge_model::Pass::Picture,
        last_project: None,
    };
    let mut swept = Instant::now();
    let mut meter = meter::Meter::default();
    while !shared.closed.load(Ordering::Relaxed) {
        // Apply any queued seek before `play`/`pause`/`show` so `seek` followed immediately by
        // `play` never starts from the stale playhead and flushes the audio buffer mid-stream.
        player.apply_seek(&tx, &shared);
        for command in rx.try_iter() {
            player.command(command, &tx, &shared);
        }
        // What waits in the slot becomes what is shown with the slot held,
        // so `preview_exit` finds a preview in one place or the other.
        let taken = take_waiting(&shared);
        if let Some((project, shows, old)) = taken
            && !player.show(project, shows, old, &tx, &shared)
        {
            thread::sleep(Duration::from_millis(4));
            continue;
        }
        player.follow(&tx, &shared);
        meter.tick(
            Instant::now(),
            player.playing && player.session.is_some(),
            || player.session.as_ref().and_then(PlaybackSession::levels),
            &tx,
        );
        if swept.elapsed() >= Duration::from_millis(250) {
            sweep_previews(&shared);
            swept = Instant::now();
        }
        thread::sleep(if player.session.is_some() {
            Duration::from_millis(1)
        } else {
            Duration::from_millis(4)
        });
    }
    drop(player.session);
    discard_previews(&shared);
    // A playback worker that is shutting down may hold its file open a
    // little longer.
    for _ in 0..40 {
        if sweep_previews(&shared) {
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }
}

/// What the viewer plays, and what carries over from one playback session to the next.
struct Player {
    stats: PlaybackStats,
    session: Option<PlaybackSession>,
    /// What the session playing was opened as, where it plays a program and no preview file:
    /// a program shown as the same is opened in it, in place of the one it plays.
    opened: Option<Opened>,
    position: f64,
    playing: bool,
    volume: f32,
    /// What plays is the program itself, not a rendered preview of it.
    native: bool,
    /// Active compositor render pass for live playback (`Picture` by default, or `Cue`, etc.).
    pass: gauge_model::Pass,
    /// Last native project shown, kept so switching `pass` can reopen live at the current playhead.
    last_project: Option<(Project, Shows)>,
}

/// What a session of a program was opened as. A session takes another program in place of
/// its own; none of these can it change.
#[derive(Clone, PartialEq)]
struct Opened {
    size: (u32, u32),
    composited: bool,
    pass: gauge_model::Pass,
}

/// What the viewer shows of a project: whether it is a rendered preview, and the proposal it
/// shows, rendered or previewed live (with the side of it shown).
#[derive(Clone, Default)]
struct Shows {
    rendered: bool,
    proposal: Option<String>,
    side: Option<PreviewSide>,
}

/// Take what waits in the media slot and make it what is shown, with the slot held: the
/// project, what it shows, and the preview file shown until now.
fn take_waiting(shared: &Shared) -> Option<(Project, Shows, Option<PathBuf>)> {
    shared.viewer.project.lock().ok().and_then(|mut slot| {
        let (project, file, shows) = match slot.take()? {
            MediaProject::Native(project) => (project, None, Shows::default()),
            MediaProject::Rendered(project, file, proposal) => (
                project,
                Some(file),
                Shows {
                    rendered: true,
                    proposal,
                    side: None,
                },
            ),
            // A side of a proposal previewed live: the playback session takes its own copy.
            MediaProject::Live(project, proposal, side) => (
                Project::clone(&project),
                None,
                Shows {
                    rendered: false,
                    proposal: Some(proposal),
                    side: Some(side),
                },
            ),
        };
        let old = shared
            .preview
            .shown
            .lock()
            .ok()
            .and_then(|mut shown| std::mem::replace(&mut *shown, file));
        Some((project, shows, old))
    })
}

impl Player {
    /// Carry out `play`, `pause`, `volume`, or `viewer_pass` on the session playing; what it sets
    /// carries over to the next session.
    fn command(&mut self, command: Command, tx: &Outbox, shared: &Shared) {
        let handle = self.session.as_ref().map(PlaybackSession::handle);
        let result = match command {
            Command::Play => {
                self.playing = true;
                handle.map(|handle| handle.play())
            }
            Command::Pause => {
                self.playing = false;
                handle.map(|handle| handle.pause())
            }
            Command::Volume { value } => {
                self.volume = value;
                handle.map(|handle| handle.set_volume(value))
            }
            Command::ViewerPass { pass } => {
                let Some(parsed) = gauge_model::Pass::parse(pass.trim()) else {
                    error(tx, format!("unknown viewer pass `{pass}`"));
                    return;
                };
                if parsed != self.pass {
                    self.pass = parsed;
                    if let Some((project, shows)) = self.last_project.clone() {
                        self.show(project, shows, None, tx, shared);
                    }
                }
                None
            }
            _ => None,
        };
        if let Some(Err(err)) = result {
            error(tx, err);
        }
    }

    /// Show `project` in place of what was shown: the program, a rendered preview of it, or a
    /// side of a proposal previewed live, as `shows` says. `old`, the preview file shown until
    /// now, goes. `false` when the program cannot be played here, which leaves nothing
    /// playing.
    fn show(
        &mut self,
        project: Project,
        shows: Shows,
        old: Option<PathBuf>,
        tx: &Outbox,
        shared: &Shared,
    ) -> bool {
        let rendered = shows.rendered;
        self.native = !rendered;
        self.last_project = (!rendered).then(|| (project.clone(), shows.clone()));
        // A proposal previewed live says which proposal, and which side, every status of it.
        let live = |status: PreviewStatus, message: Option<String>| Preview {
            status,
            message,
            proposal_id: shows.side.and(shows.proposal.clone()),
            side: shows.side,
            ..Preview::default()
        };
        // Close the old session before the preview it played goes. One that plays a program
        // is kept for the program shown next, which may be opened in it.
        if rendered || self.opened.is_none() {
            self.opened = None;
            drop(self.session.take());
        }
        if let Some(old) = old {
            discard_preview(shared, old);
        }
        if let Ok(mut frame) = shared.viewer.frame.lock() {
            *frame = None;
        }
        emit(tx, Event::ViewerReset);
        emit(
            tx,
            Event::Caption {
                text: String::new(),
            },
        );
        let catalog = shared.catalog();
        let plan = gauge_playback::preview_plan_for_with_catalog_in_dir(
            &project,
            &catalog,
            None,
            Some(&shared.directory),
        );
        let message = plan
            .reasons
            .iter()
            .map(|reason| reason.message.as_str())
            .collect::<Vec<_>>()
            .join("; ");
        let composited =
            !rendered && (plan.composited() || self.pass != gauge_model::Pass::Picture);
        if !rendered && !plan.native_exact() && !composited {
            self.session = None;
            self.opened = None;
            self.playing = false;
            emit(tx, Event::Playback { playing: false });
            emit(
                tx,
                Event::Preview(live(
                    if plan.unavailable() {
                        PreviewStatus::Unavailable
                    } else {
                        PreviewStatus::Required
                    },
                    Some(message),
                )),
            );
            return false;
        }
        // The compositor draws a program cuts cannot show, live; what it
        // or an export does not match yet comes along as a note.
        emit(
            tx,
            Event::Preview(if composited && plan.composited() {
                live(PreviewStatus::Live, Some(message))
            } else if rendered && let Some(proposal) = &shows.proposal {
                Preview {
                    status: PreviewStatus::Ready,
                    proposal_id: Some(proposal.clone()),
                    ..Preview::default()
                }
            } else {
                live(PreviewStatus::Ready, None)
            }),
        );
        self.open(project, composited, !plan.unavailable(), tx, shared);
        true
    }

    /// Open a playback session of `project` where the last one was, at its volume, and
    /// playing if it played.
    fn open(
        &mut self,
        project: Project,
        composited: bool,
        playable: bool,
        tx: &Outbox,
        shared: &Shared,
    ) {
        if shared.closed.load(Ordering::Acquire) {
            return;
        }
        let Some(_opening) = shared.drawers.begin() else {
            return;
        };
        let size = preview_frame_size(&project);
        let active_pass = if self.native {
            self.pass
        } else {
            gauge_model::Pass::Picture
        };
        let opened = self.native.then_some(Opened {
            size,
            composited,
            pass: active_pass,
        });
        // A session that plays a program shown the same way takes this one in its place: its
        // worker, its sound and what draws for it stay, and nothing it showed of the program
        // before is shown after (`PlaybackHandle::open`). Anything else is a new session, and
        // so is a program that may not play: a new session says so as it is opened.
        let kept = self
            .session
            .take()
            .filter(|_| playable && opened.is_some() && self.opened == opened);
        let session = match kept {
            Some(session) => session
                .handle()
                .open_with_catalog(project, shared.catalog())
                .map(|()| session),
            None => PlaybackSession::open(
                project,
                PlaybackConfig::default()
                    .with_frame_size(size.0, size.1)
                    .with_composited(composited)
                    .with_pass(active_pass)
                    .with_drawers(shared.drawers.clone())
                    .with_catalog(shared.catalog())
                    .with_base_dir(shared.directory.clone()),
            ),
        };
        self.session = match session {
            Ok(session) => {
                // The session goes on as the last one was; where it cannot, it plays as it
                // opened, and why is logged.
                let carried = |what: &str, result: Result<(), gauge_playback::PlaybackError>| {
                    if let Err(error) = result {
                        log::warn!("the reopened playback did not take its {what}: {error}");
                    }
                };
                carried("volume", session.handle().set_volume(self.volume));
                carried("position", session.handle().seek(self.position));
                if self.playing {
                    carried("playing", session.handle().play());
                }
                self.opened = opened;
                Some(session)
            }
            Err(err) => {
                self.opened = None;
                error(tx, err);
                None
            }
        };
    }

    /// Carry out any pending seek, updating `self.position` even before a session opens.
    fn apply_seek(&mut self, tx: &Outbox, shared: &Shared) {
        let seek = shared
            .viewer
            .seek
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        let Some(seek) = seek else {
            return;
        };
        // Where the viewer was asked to be, before the session says
        // so itself: an edit that replaces this session first opens
        // the next one here, not where the last frame was.
        self.position = seek.position;
        if let Some(session) = &self.session {
            let handle = session.handle();
            // Keep the picture that is already on screen. The UI drops a
            // frame only when a newer one is closer to the pointer, so
            // clearing this slot just freezes the viewer during a scrub.
            let result = if seek.exact {
                handle.seek(seek.position)
            } else {
                handle.scrub(seek.position)
            };
            if let Err(err) = result {
                error(tx, err);
            }
        }
    }

    /// Carry out the seek asked for, and pass on what the session playing says: its frames
    /// to the frame slot, and its clock, its state and its errors as events.
    fn follow(&mut self, tx: &Outbox, shared: &Shared) {
        self.apply_seek(tx, shared);
        if let Some(session) = &self.session {
            for event in session.drain_events() {
                match event {
                    PlaybackEvent::Frame(frame) => {
                        self.stats.frame(frame.width, frame.height);
                        self.position = frame.timeline_time;
                        show_frame(frame, tx, shared);
                    }
                    PlaybackEvent::Clock(clock) => {
                        self.stats.clock(clock.dropped);
                        self.position = clock.position;
                        // Replaceable: the next clock comes soon.
                        let _ = tx.try_send(Event::Clock {
                            position: clock.position,
                            duration: clock.duration,
                            dropped: clock.dropped,
                        });
                    }
                    PlaybackEvent::StateChanged(state) => {
                        self.playing = state == PlaybackState::Playing;
                        emit(
                            tx,
                            Event::Playback {
                                playing: self.playing,
                            },
                        );
                    }
                    PlaybackEvent::Error(err) => error(tx, err),
                    PlaybackEvent::Ended => emit(tx, Event::Playback { playing: false }),
                    PlaybackEvent::Opened { duration, .. } => {
                        self.position = self.position.min(duration);
                        emit(
                            tx,
                            Event::Clock {
                                position: self.position,
                                duration,
                                dropped: 0,
                            },
                        );
                    }
                }
            }
        }
    }
}

/// A frame the session drew: its captions said, and the frame put in the slot the editor
/// takes frames from.
fn show_frame(frame: PlaybackFrame, tx: &Outbox, shared: &Shared) {
    let caption = frame
        .captions
        .iter()
        .map(|cue| cue.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    // Replaceable: every frame says its captions again.
    let _ = tx.try_send(Event::Caption { text: caption });
    if let Ok(mut slot) = shared.viewer.frame.lock() {
        *slot = Some(frame);
    }
    tx.ring();
}
