//! Pictures the compositor draws, for programs native decoding cannot show.
//!
//! A few threads draw frames in the background: the frames just ahead of
//! the clock while playing, the frame asked for after a seek. A frame drawn
//! for an earlier seek is dropped, and one that arrives after its time is
//! never shown. Playback draws smaller than a still frame, and smaller
//! again while frames take longer than their time, but not so small as to
//! leave a GPU that can draw the frame: the CPU drawing a scene in depth at a
//! fifth of the size took every core and gave fewer frames than the GPU at
//! half of it.

use crate::PlaybackError;
use crate::PlaybackTimeline;
use gauge_compose::{ComposeOptions, Compositor, Frame};
use gauge_model::Rate;
#[cfg(test)]
use gauge_model::{Catalog, Project};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// Frames drawn at once.
const DRAWERS: usize = 3;

/// Playback draws at most this many pixels on the long edge.
const MOVING_EDGE: f64 = 1280.0;

/// The smallest share of the canvas playback draws at.
const SMALLEST: f64 = 0.2;

/// How far playback's size goes at a time, across and down.
const SIZE_STEP: f64 = 0.8;

/// Frames a size is given before it changes. A size that changed with each frame cost more than any
/// one of them, since each new size builds its conversion and its textures anew: at a steady 960x540
/// a scene played every frame on 160% of a core, and wandering around 750x420 it dropped 10% on 250%.
const SETTLE_FRAMES: u32 = 12;

/// The share of its time a frame may take for playback to stay at a size. Past that, frames come late
/// now and then.
const HEADROOM: f64 = 0.9;

/// The share of its time a frame would take at the size above for playback to go up to it. Well under
/// [`HEADROOM`], since how long a frame takes does not follow its area closely, and going up to a size
/// and straight back drops frames each time.
const ROOM_TO_GROW: f64 = 0.6;

/// Whether one owner's frames may be drawn, and how many are being drawn now, so that the owner
/// can keep the process from exiting under them: it [`close`](Self::close)s these when it is
/// done, and whoever is about to exit waits with [`drawing_settled`].
///
/// A frame is drawn inside the GPU's libraries, and asking the compositor whether the GPU can
/// draw one has it start bringing the device up on a thread of its own, which loads them
/// ([`gauge_compose::gpu_settled`]). A process that exits meanwhile runs those libraries'
/// destructors under the threads at work in them, and now and then dies of it as it ends.
///
/// They are not a playback's alone. A playback draws its frames through the ones it is given
/// ([`PlaybackConfig::with_drawers`](crate::PlaybackConfig::with_drawers)), and whatever else
/// their owner has the compositor draw in this process (a still, a thumbnail, a render)
/// [`begin`](Self::begin)s on them too: a frame drawn without is one nothing waits for.
#[derive(Clone, Debug, Default)]
pub struct Drawers(Arc<Gate>);

#[derive(Debug, Default)]
struct Gate {
    state: Mutex<GateState>,
    /// Rung when the last frame being drawn is done.
    idle: Condvar,
}

#[derive(Debug, Default)]
struct GateState {
    drawing: usize,
    closed: bool,
}

/// What [`Drawers::begin`] gives, counted until it is dropped: a frame being drawn, the
/// compositor being asked about one, or a whole piece of work that draws (a render, a check,
/// a making), which its owner cancels as it closes the drawers. [`drawing_settled`] waits for
/// it, so whatever holds one is to end soon after the drawers close; work its owner cannot
/// stop is waited for only as long as whoever waits will.
#[derive(Debug)]
#[must_use = "the frame is counted as being drawn only until this is dropped"]
pub struct OnFrame(Drawers);

/// The drawers closed while a frame of theirs was being drawn, for [`drawing_settled`] to wait
/// for. One whose frames are done is forgotten the next time this is looked at.
static CLOSED: Mutex<Vec<Drawers>> = Mutex::new(Vec::new());

impl Drawers {
    /// Count a frame as being drawn until what this returns is dropped. `None` once
    /// [`close`](Self::close)d: the frame is to be left undrawn, and the compositor unasked.
    #[must_use = "the frame is counted as being drawn only while what this gives is held"]
    pub fn begin(&self) -> Option<OnFrame> {
        let mut state = self.state();
        if state.closed {
            return None;
        }
        state.drawing += 1;
        Some(OnFrame(self.clone()))
    }

    /// Let no more frames begin. Those being drawn are finished, and [`drawing_settled`] waits
    /// for them.
    pub fn close(&self) {
        let drawing = {
            let mut state = self.state();
            state.closed = true;
            state.drawing > 0
        };
        let mut closed = CLOSED.lock().unwrap_or_else(PoisonError::into_inner);
        closed.retain(|drawers| !Arc::ptr_eq(&drawers.0, &self.0) && drawers.state().drawing > 0);
        if drawing {
            closed.push(self.clone());
        }
    }

    /// Wait until no frame is being drawn, until `until` at most (for ever, with none). `false`
    /// when one still is.
    fn idle_by(&self, until: Option<Instant>) -> bool {
        let mut state = self.state();
        while state.drawing > 0 {
            let Some(until) = until else {
                state = self
                    .0
                    .idle
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            };
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            state = self
                .0
                .idle
                .wait_timeout(state, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        true
    }

    fn state(&self) -> MutexGuard<'_, GateState> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for OnFrame {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.drawing -= 1;
        if state.drawing == 0 {
            self.0 .0.idle.notify_all();
        }
    }
}

/// Wait, for at most `within`, until no closed [`Drawers`] has a frame being drawn and the
/// compositor is not bringing the GPU up: `false` when either is still under way. For the moment
/// before the process exits, once whatever owned drawers has closed them.
pub fn drawing_settled(within: Duration) -> bool {
    // No end, for a time too long to count to.
    let until = Instant::now().checked_add(within);
    let closed = CLOSED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    // After the frames, since one of them may have been the first to ask for the device.
    closed.iter().all(|drawers| drawers.idle_by(until))
        && gauge_compose::gpu_settled(until.map_or(within, |until| {
            until.saturating_duration_since(Instant::now())
        }))
}

pub(crate) struct Drawn {
    rate: Rate,
    last: i64,
    /// What draws them, to ask what it can draw.
    compositor: Arc<Compositor>,
    /// The share of the canvas a still frame is drawn at, and the share
    /// playback draws at now.
    still: f64,
    moving: f64,
    /// How long the frames at this size have taken, and how many there were.
    took: f64,
    frames: u32,
    jobs: Option<Sender<Job>>,
    /// Set when the pictures are no longer wanted, so the drawers leave the
    /// jobs still queued undrawn.
    closed: Arc<AtomicBool>,
    results: Receiver<Drawing>,
    /// Frames asked for and not back yet, with the seek they were asked
    /// for.
    drawing: HashSet<(i64, u64)>,
    /// What lets the drawers draw, which asking the compositor about a frame waits on too.
    drawers: Drawers,
}

struct Job {
    index: i64,
    scale: f64,
    epoch: u64,
}

/// A frame drawn, or skipped because a later seek replaced its own.
pub(crate) struct Drawing {
    pub index: i64,
    pub epoch: u64,
    pub scale: f64,
    pub frame: Option<Frame>,
    pub took: Duration,
}

impl Drawn {
    /// The named `sequence` (or first sequence) of `project`, drawn at most `frame_size`. `epoch`
    /// is the playback's seek counter: work asked for before the latest
    /// seek is skipped. A frame is drawn only while `drawers` lets it begin.
    #[cfg(test)]
    pub fn open(
        project: &Project,
        sequence: Option<&str>,
        frame_size: Option<(u32, u32)>,
        pass: gauge_model::Pass,
        epoch: Arc<AtomicU64>,
        drawers: &Drawers,
    ) -> Result<Self, PlaybackError> {
        let timeline =
            PlaybackTimeline::compiled_in_dir(project, Catalog::bundled_arc(), sequence, None)?;
        Self::open_for(&timeline, sequence, frame_size, pass, epoch, drawers)
    }

    /// [`Self::open`] of the program `timeline` plays, drawn from the plan it plays it by: the
    /// sequence named, which is the one it plays, or its first when `None`.
    pub fn open_for(
        timeline: &PlaybackTimeline,
        sequence: Option<&str>,
        frame_size: Option<(u32, u32)>,
        pass: gauge_model::Pass,
        epoch: Arc<AtomicU64>,
        drawers: &Drawers,
    ) -> Result<Self, PlaybackError> {
        let Some(plan) = timeline.plan() else {
            return Err(PlaybackError::InvalidProject(
                "the project has no sequence".to_owned(),
            ));
        };
        // A sequence named that is not there is not drawn, though the first one plays.
        if let Some(id) = sequence
            && plan.project().sequence(id).is_none()
        {
            return Err(PlaybackError::InvalidProject(format!("no sequence `{id}`")));
        }
        let options = ComposeOptions {
            pass,
            hard_edges: pass == gauge_model::Pass::Ids,
            keep_frames: true,
            frame_folder: gauge_compose::default_frame_folder(),
            ..ComposeOptions::default()
        };
        let compositor = Compositor::from_worldsheet(plan, &options)
            .map_err(|error| PlaybackError::InvalidProject(error.to_string()))?;
        let (width, height) = compositor.size();
        let (width, height) = (f64::from(width.max(1)), f64::from(height.max(1)));
        let still = frame_size.map_or(1.0, |(w, h)| {
            (f64::from(w) / width).min(f64::from(h) / height).min(1.0)
        });
        let rate = compositor.rate();
        let frame = rate.frame_duration().flicks().max(1);
        let frames = -(-compositor.duration().flicks()).div_euclid(frame);
        let compositor = Arc::new(compositor);
        let (jobs, queue) = mpsc::channel::<Job>();
        let (done, results) = mpsc::channel::<Drawing>();
        let queue = Arc::new(Mutex::new(queue));
        let closed = Arc::new(AtomicBool::new(false));
        for drawer in 0..DRAWERS {
            let (compositor, queue, done, epoch, closed, drawers) = (
                Arc::clone(&compositor),
                Arc::clone(&queue),
                done.clone(),
                Arc::clone(&epoch),
                Arc::clone(&closed),
                drawers.clone(),
            );
            thread::Builder::new()
                .name(format!("gauge-draw-{drawer}"))
                .spawn(move || loop {
                    let job = match queue.lock() {
                        Ok(queue) => queue.recv(),
                        Err(_) => return,
                    };
                    let Ok(job) = job else {
                        return;
                    };
                    if closed.load(Ordering::Acquire) {
                        return;
                    }
                    let started = Instant::now();
                    let frame = if job.epoch >= epoch.load(Ordering::Acquire) {
                        // Their owner has closed them: it may be about to exit, and waits
                        // only for the frames that had begun.
                        let Some(_on_frame) = drawers.begin() else {
                            return;
                        };
                        Some(compositor.frame(rate.time_of(job.index), job.scale))
                    } else {
                        None
                    };
                    let drawing = Drawing {
                        index: job.index,
                        epoch: job.epoch,
                        scale: job.scale,
                        frame,
                        took: started.elapsed(),
                    };
                    if done.send(drawing).is_err() {
                        return;
                    }
                })
                .map_err(|error| {
                    PlaybackError::Ffmpeg(format!("failed to start a drawing thread: {error}"))
                })?;
        }
        Ok(Self {
            rate,
            last: frames.max(1) - 1,
            compositor,
            still,
            moving: still.min(MOVING_EDGE / width.max(height)),
            took: 0.0,
            frames: 0,
            jobs: Some(jobs),
            closed,
            results,
            drawing: HashSet::new(),
            drawers: drawers.clone(),
        })
    }

    /// The frame showing at `seconds`.
    pub fn index_at(&self, seconds: f64) -> i64 {
        crate::timeline::frame_at(self.rate, seconds).clamp(0, self.last)
    }

    pub fn last(&self) -> i64 {
        self.last
    }

    pub fn seconds(&self, index: i64) -> f64 {
        self.rate.time_of(index).seconds()
    }

    pub fn still(&self) -> f64 {
        self.still
    }

    pub fn moving(&self) -> f64 {
        self.moving
    }

    /// Draw frame `index` at `scale` for seek `epoch`, unless it is being
    /// drawn. False when every drawer is busy.
    pub fn request(&mut self, index: i64, scale: f64, epoch: u64) -> bool {
        if self.drawing.contains(&(index, epoch)) {
            return true;
        }
        if self.drawing.len() >= DRAWERS {
            return false;
        }
        let Some(jobs) = &self.jobs else {
            return false;
        };
        if jobs
            .send(Job {
                index,
                scale,
                epoch,
            })
            .is_err()
        {
            return false;
        }
        self.drawing.insert((index, epoch));
        true
    }

    /// Whether frame `index` is being drawn for `epoch`.
    pub fn is_drawing(&self, index: i64, epoch: u64) -> bool {
        self.drawing.contains(&(index, epoch))
    }

    /// The frames drawn since the last call. While playing, frames that
    /// take longer than their share of the time make playback draw
    /// smaller, and quick ones let it grow back.
    pub fn take(&mut self, playing: bool) -> Vec<Drawing> {
        let mut drawn = Vec::new();
        loop {
            match self.results.try_recv() {
                Ok(drawing) => {
                    self.drawing.remove(&(drawing.index, drawing.epoch));
                    // Asking is what first brings the GPU up, which drawers that are closed
                    // are not to start: nothing would wait for it.
                    if playing
                        && drawing.frame.is_some()
                        && let Some(_asking) = self.drawers.begin()
                    {
                        let on_gpu = self
                            .compositor
                            .draws_on_gpu(self.rate.time_of(drawing.index), drawing.scale);
                        self.adapt(drawing.took, on_gpu);
                    }
                    drawn.push(drawing);
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return drawn,
            }
        }
    }

    /// `on_gpu` says whether the GPU could draw that frame, once it is ready.
    fn adapt(&mut self, took: Duration, on_gpu: bool) {
        let budget = DRAWERS as f64 * f64::from(self.rate.den()) / f64::from(self.rate.num());
        let took = took.as_secs_f64();
        self.took += took;
        self.frames += 1;
        let smallest = smallest_moving(on_gpu, self.compositor.smallest_on_gpu(), self.still);
        // A frame far over its time says so at once: that is no moment to wait and see.
        let mean = (self.frames >= SETTLE_FRAMES || took > 2.0 * budget)
            .then(|| self.took / f64::from(self.frames));
        if mean.is_some() {
            (self.took, self.frames) = (0.0, 0);
        }
        self.moving = next_moving(self.moving, mean, budget, smallest, self.still);
    }
}

/// The least playback may draw at. What the GPU can draw stays large enough for it: shrinking past that
/// hands the frame to the CPU, which is slower still, and from where the frames rarely come quickly
/// enough to grow back.
fn smallest_moving(on_gpu: bool, smallest_on_gpu: f64, still: f64) -> f64 {
    let least = if on_gpu {
        smallest_on_gpu.max(SMALLEST)
    } else {
        SMALLEST
    };
    least.min(still)
}

/// The size to draw at next: down a step when frames at this one take too long on `mean`, up one when
/// they would still be on time at that size, as it goes by area. A size under `smallest` comes up to
/// it, as one shrunk while the kernels were building does once they are ready.
fn next_moving(moving: f64, mean: Option<f64>, budget: f64, smallest: f64, still: f64) -> f64 {
    let next = match mean {
        Some(mean) if mean > budget * HEADROOM => moving * SIZE_STEP,
        Some(mean) if mean / (SIZE_STEP * SIZE_STEP) < budget * ROOM_TO_GROW => moving / SIZE_STEP,
        _ => moving,
    };
    next.clamp(smallest, still)
}

impl Drop for Drawn {
    fn drop(&mut self) {
        // Closing the queue lets the drawers finish, and the flag keeps them
        // from drawing what was still queued.
        self.closed.store(true, Ordering::Release);
        self.jobs = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compositor_moves_between_threads() {
        fn shared<T: Send + Sync>() {}
        shared::<Compositor>();
    }

    #[test]
    fn closed_drawers_leave_the_frames_asked_for_undrawn() {
        // A solid, which needs no media to draw.
        let project = gauge_lang::parse_document(
            "gauge 1\nproject name=\"Drawn\"\n\
             sequence s1 rate=10 size=64x36 audio=48000\n\
             \x20 world frame=metric_y_up seconds=2\n\
             \x20   physics gravity=0,-9.81,0 substeps=2\n\
             \x20     body block mass=1 static=true pos=0,0,0 q=1,0,0,0 shape=\"box:0.5,0.5,0.5\" color=0.88,0.5,0.19\n\
             \x20     sensor cam1 kind=camera pos=0,0,3 q=1,0,0,0\n\
             \x20   output\n\
             \x20     cut c1 observer=cam1 out=0 dur=1411200000 world=0\n",
            Catalog::builtin(),
        )
        .unwrap_or_else(|errors| panic!("{errors:?}"))
        .project;
        let drawers = Drawers::default();
        let epoch = Arc::new(AtomicU64::new(0));
        let mut drawn = Drawn::open(
            &project,
            None,
            None,
            gauge_model::Pass::Picture,
            epoch,
            &drawers,
        )
        .expect("open");

        // Open, they draw the frame asked for.
        assert!(drawn.request(0, drawn.still(), 0));
        let first = loop {
            if let Some(drawing) = drawn.take(false).pop() {
                break drawing;
            }
            thread::sleep(Duration::from_millis(1));
        };
        assert!(first.frame.is_some());

        drawers.close();
        // A frame for each drawer: each leaves its own undrawn and ends, so none comes back,
        // and the last to end closes what they send their frames on.
        for index in 1..=DRAWERS as i64 {
            assert!(drawn.request(index, drawn.still(), 0));
        }
        assert!(matches!(
            drawn.results.recv_timeout(Duration::from_secs(30)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ));
    }

    #[test]
    fn drawers_closed_on_a_frame_are_waited_for_until_it_is_done() {
        let drawers = Drawers::default();
        let on_frame = drawers.begin().expect("open drawers let a frame begin");
        drawers.close();
        assert!(drawers.begin().is_none());
        // The frame is still being drawn: what is about to exit is told so, in its time.
        let soon = Some(Instant::now() + Duration::from_millis(20));
        assert!(!drawers.idle_by(soon));
        assert!(CLOSED
            .lock()
            .unwrap()
            .iter()
            .any(|closed| Arc::ptr_eq(&closed.0, &drawers.0)));
        // Done on another thread while this one waits, it lets the wait go.
        let done = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            drop(on_frame);
        });
        assert!(drawers.idle_by(Some(Instant::now() + Duration::from_secs(30))));
        done.join().expect("the frame's thread");
        // Drawers closed with no frame on are not kept: there is nothing of theirs to wait for.
        let idle = Drawers::default();
        idle.close();
        assert!(!CLOSED
            .lock()
            .unwrap()
            .iter()
            .any(|closed| Arc::ptr_eq(&closed.0, &idle.0)));
    }

    #[test]
    fn drawn_renders_distinct_live_gbuffer_passes_for_3d_mesh_scene() {
        use gauge_model::world::{
            ObserverCut, OutputGraph, PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind,
            VisualMeshProps, World,
        };
        use gauge_model::{GeoGraphSpec, GeoNode, GeoOp};
        let dur_flicks = Rate::FPS_24.time_of(10).flicks();
        let mut phys = PhysicsSystem::default();
        phys.sensors.push(SensorDecl {
            id: "cam".into(),
            kind: SensorKind::Camera,
            fov_y_deg: Some(50.0),
            ..SensorDecl::default()
        });
        let mut cube_pose = SensorDecl::default().pose;
        cube_pose.trans = [0.0, 0.0, -3.0];
        let half = 14.0_f64.to_radians();
        cube_pose.rot.w = half.cos();
        cube_pose.rot.y = half.sin();
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "cube".into(),
            asset_path: None,
            geo_graph: Some(GeoGraphSpec {
                nodes: vec![GeoNode {
                    id: "box".into(),
                    op: GeoOp::SeedBox {
                        size: [1.0, 1.0, 1.0],
                        divs: [1, 1, 1],
                    },
                }],
                output: "box".into(),
            }),
            pose: cube_pose,
            scale: [1.0, 1.0, 1.0],
            is_environment_shell: false,
            material_override: None,
            props: Some(Box::new(VisualMeshProps {
                color_rgb: Some([0.88, 0.50, 0.19]),
                ..VisualMeshProps::default()
            })),
        });
        let mut world = World::metric_y_up();
        world.physics = Some(Box::new(phys));
        world.output = Some(Box::new(OutputGraph {
            cuts: vec![ObserverCut {
                id: "c1".into(),
                observer_id: "cam".into(),
                out_start_flicks: 0,
                duration_flicks: dur_flicks,
                ..ObserverCut::default()
            }],
            ..OutputGraph::default()
        }));
        let mut project = Project::new("Gbuffer");
        project.sequences.push(gauge_model::Sequence {
            id: gauge_model::Id::new("s1").unwrap(),
            name: "s1".into(),
            rate: Rate::FPS_24,
            drop_frame: false,
            width: 160,
            height: 96,
            sample_rate: 48_000,
            color: gauge_model::ColorSpace::Rec709,
            start: gauge_model::Time::ZERO,
            metres: None,
            world: Some(world),
            warp: None,
        });
        let render_pass = |pass: gauge_model::Pass| -> Vec<u8> {
            let drawers = Drawers::default();
            let epoch = Arc::new(AtomicU64::new(0));
            let mut drawn =
                Drawn::open(&project, None, Some((160, 96)), pass, epoch, &drawers).expect("open");
            assert!(drawn.request(0, drawn.still(), 0));
            loop {
                if let Some(drawing) = drawn.take(false).pop() {
                    return drawing.frame.expect("frame").rgba;
                }
                thread::sleep(Duration::from_millis(1));
            }
        };
        let clay = render_pass(gauge_model::Pass::Clay);
        let normals = render_pass(gauge_model::Pass::Normals);
        let depth = render_pass(gauge_model::Pass::Relative);
        assert_eq!(clay.len(), 160 * 96 * 4);
        assert_ne!(
            clay, normals,
            "Clay and Normals G-buffer passes must differ"
        );
        assert_ne!(
            clay, depth,
            "Clay and Relative Depth G-buffer passes must differ"
        );
        assert_ne!(
            normals, depth,
            "Normals and Relative Depth G-buffer passes must differ"
        );
    }
}
