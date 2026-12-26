//! The runtime's edits on the kernel model.
//!
//! The canonical project is a `gauge_model::Project`. Every change reaches it
//! as an edit script or as typed operations from the editor, and is
//! journaled as the script of the operations it ran.

mod output;

use crate::{EditOp, EditWarp, ErrorCode, RateSpec, RuntimeError};
use gauge_engine::ProbeInfo;
use gauge_lang::{
    apply_script_with, bring_forward, parse_document, print_document, print_ops, Breaks, Facts,
    NoFacts, PrintOptions, Sound, Speech,
};
use gauge_model::{
    apply, AudioInfo, Catalog, ClipChange, ColorSpace, Content, Diagnostic, Id, Media, NewClip, Op,
    Param, ParamType, Project, Rate, Ratio, Rejected, Sequence, SequenceChange, Time, TimeWarp,
    TrackKind, Value, WarpInterp, WarpKnot,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// The canonical text of a project.
pub(crate) fn print(project: &Project, catalog: &Catalog) -> String {
    print_document(project, catalog, PrintOptions::default())
}

/// The length of the program: the first sequence.
pub(crate) fn program_duration(project: &Project) -> Time {
    project
        .sequences
        .first()
        .map_or(Time::ZERO, gauge_model::Sequence::duration)
}

/// The sequence a render plays: `id`, or the first.
pub(crate) fn render_sequence<'a>(
    project: &'a Project,
    id: Option<&str>,
) -> Result<&'a gauge_model::Sequence, RuntimeError> {
    match id {
        Some(id) => project.sequence(id).ok_or_else(|| {
            RuntimeError::new(ErrorCode::UnknownSequence, format!("no sequence `{id}`"))
        }),
        None => project.sequences.first().ok_or_else(|| {
            RuntimeError::new(ErrorCode::InvalidRenderRange, "the project has no sequence")
        }),
    }
}

/// `[start, end)` seconds of `sequence` as frame-aligned times.
pub(crate) fn time_range(
    sequence: &gauge_model::Sequence,
    start: f64,
    end: f64,
) -> Result<(Time, Time), RuntimeError> {
    let rate = sequence.rate;
    let time = |seconds: f64| {
        Time::from_seconds(seconds)
            .map(|time| rate.round(time))
            .ok_or_else(|| {
                RuntimeError::new(ErrorCode::InvalidRenderRange, "the range is out of bounds")
            })
    };
    let (from, to) = (time(start)?, time(end)?);
    if to <= from {
        return Err(RuntimeError::new(
            ErrorCode::InvalidRenderRange,
            "the range is shorter than a frame",
        ));
    }
    Ok((from, to))
}

/// Make relative paths absolute against `directory`: media and the files
/// effects read, such as LUTs. Documents keep paths relative to the
/// project so it can move; renderers and players run elsewhere and need
/// them resolved.
pub fn resolve_media_paths(project: &mut Project, directory: &std::path::Path) {
    resolve_media_paths_with_catalog(project, Catalog::bundled(), directory);
}

/// [`resolve_media_paths`] using an explicit project-scoped `catalog`.
pub fn resolve_media_paths_with_catalog(
    project: &mut Project,
    catalog: &Catalog,
    directory: &std::path::Path,
) {
    project.resolve_paths(catalog, directory);
}

/// Point media at their proxies where `directory`'s cache has one. Paths
/// must already be resolved. For drafts: a proxy is smaller, frame for
/// frame.
pub fn use_proxies(project: &mut Project, directory: &std::path::Path) {
    let cache = gauge_engine::media::derivatives::DerivativeCache::new(directory);
    for media in &mut project.media {
        if let Some(proxy) = gauge_engine::cached_proxy(std::path::Path::new(&media.path), &cache) {
            media.path = proxy.to_string_lossy().into_owned();
        }
    }
}

#[derive(Default)]
struct FactsMemo {
    speech: BTreeMap<String, Speech>,
    unheard: BTreeMap<String, Vec<(f64, f64)>>,
    sound: BTreeMap<String, Option<Sound>>,
    breaks: BTreeMap<String, Option<Breaks>>,
}

/// What analysis already made of a project's media, read from the
/// project's cache when a script line asks. Nothing is analysed here.
///
/// Each instance is scoped to one edit, check, or reading and memoizes lookups
/// per media path so multi-line scripts do not re-read and re-parse derivative
/// caches for every line.
pub struct CachedFacts {
    directory: PathBuf,
    memo: Mutex<FactsMemo>,
}

impl CachedFacts {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
            memo: Mutex::new(FactsMemo::default()),
        }
    }

    fn memo(&self) -> MutexGuard<'_, FactsMemo> {
        self.memo.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Facts for CachedFacts {
    /// The words transcripts already made of `media` heard, and the ranges
    /// they cover. Nothing is transcribed.
    fn speech(&self, media: &Media) -> Speech {
        if let Some(found) = self.memo().speech.get(&media.path) {
            return found.clone();
        }
        let path = self.directory.join(&media.path);
        let cache = gauge_engine::media::derivatives::DerivativeCache::new(&self.directory);
        let transcripts =
            gauge_engine::cached_transcripts(&path.to_string_lossy(), &cache).unwrap_or_default();
        let speech = Speech {
            covered: transcripts
                .iter()
                .map(|transcript| (transcript.range.start, transcript.range.end))
                .collect(),
            words: transcripts
                .into_iter()
                .flat_map(|transcript| transcript.cues)
                .flat_map(|cue| cue.words)
                .map(|word| gauge_lang::Word {
                    start: word.start,
                    end: word.end,
                    text: word.text.trim().to_owned(),
                })
                .collect(),
        };
        self.memo()
            .speech
            .insert(media.path.clone(), speech.clone());
        speech
    }

    /// Where the sound the transcripts kept reads as speech and they have no
    /// words. Nothing is transcribed.
    fn unheard(&self, media: &Media) -> Vec<(f64, f64)> {
        if let Some(found) = self.memo().unheard.get(&media.path) {
            return found.clone();
        }
        let path = self.directory.join(&media.path);
        let cache = gauge_engine::media::derivatives::DerivativeCache::new(&self.directory);
        let unheard: Vec<(f64, f64)> =
            gauge_engine::unheard_speech(&path.to_string_lossy(), &cache)
                .into_iter()
                .map(|stretch| (stretch.start, stretch.end))
                .collect();
        self.memo()
            .unheard
            .insert(media.path.clone(), unheard.clone());
        unheard
    }

    /// Where the media index made on import found cuts, and the pauses its
    /// sound has between words and longer, with the shorter gaps two words
    /// said in one breath part for. Nothing is indexed here.
    fn breaks(&self, media: &Media) -> Option<Breaks> {
        if let Some(found) = self.memo().breaks.get(&media.path) {
            return found.clone();
        }
        let path = self.directory.join(&media.path);
        let cache = gauge_engine::media::derivatives::DerivativeCache::new(&self.directory);
        let breaks = gauge_engine::cached_media_index(&path, &cache).map(|index| {
            let sound = self.sound(media);
            Breaks {
                pauses: sound.as_ref().map(Sound::pauses).unwrap_or_default(),
                gaps: sound.as_ref().map(Sound::gaps).unwrap_or_default(),
                cuts: index.cuts,
                onsets: index.onsets,
                beats: index.beats,
            }
        });
        self.memo()
            .breaks
            .insert(media.path.clone(), breaks.clone());
        breaks
    }

    /// How loud the media's sound is, as its index measured it.
    fn sound(&self, media: &Media) -> Option<Sound> {
        if let Some(found) = self.memo().sound.get(&media.path) {
            return found.clone();
        }
        let path = self.directory.join(&media.path);
        let cache = gauge_engine::media::derivatives::DerivativeCache::new(&self.directory);
        let sound = gauge_engine::cached_media_sound(&path, &cache);
        self.memo().sound.insert(media.path.clone(), sound.clone());
        sound
    }
}

/// Index `path` and make its proxy, in the background, so agents and
/// drafts find them ready. Failures leave nothing behind; the work is
/// done again when it is asked for.
///
/// Files wait their turn: a few workers prepare them one at a time each,
/// so importing a folder of clips does not start an FFmpeg for every one
/// at once. A file already waiting or being prepared is not queued again.
/// Each file is indexed first and goes back to the end of the queue for
/// its proxy, so the last file of a folder is indexed without waiting for
/// every proxy before it. Posterior v2 packets (`.gpb2`) are not prepared: FFmpeg, which
/// indexes a file and makes its proxy, does not read them.
pub(crate) fn prepare_media(path: String, directory: PathBuf) {
    if gauge_model::making::names_packets(&path) {
        return;
    }
    let path = PathBuf::from(path);
    let file = gauge_paths::canonicalize(&path).unwrap_or_else(|_| path.clone());
    let mut queue = media_queue();
    if !queue.pending.insert((directory.clone(), file.clone())) {
        return;
    }
    let cancellation = queue
        .cancellations
        .entry(directory.clone())
        .or_default()
        .clone();
    queue.waiting.push_back(MediaJob {
        // Counted before the request that asked for it answers, so an
        // idle gauged never sees a moment with neither.
        _work: BackgroundWork::start(&directory),
        directory,
        file,
        path,
        cancellation,
        indexed: false,
    });
    if queue.workers >= media_workers() {
        return;
    }
    queue.workers += 1;
    let spawned = std::thread::Builder::new()
        .name("gauge-media".into())
        .spawn(prepare_queued_media);
    if spawned.is_err() {
        queue.workers -= 1;
        if queue.workers == 0 {
            // Nothing would ever take what waits, and it would keep gauged
            // running; the work is done again when it is asked for.
            let waiting: Vec<MediaJob> = queue.waiting.drain(..).collect();
            for job in &waiting {
                queue.forget(job);
            }
            drop(queue);
            drop(waiting);
        }
    }
}

/// Stop preparing media for `directory`, waiting up to `wait` for the
/// FFmpeg running for it to be killed. gauged calls this as it exits: its
/// sidecars run in process groups of their own, which would otherwise
/// outlive it. Media imported later is prepared afresh.
pub(crate) fn stop_media(directory: &Path, wait: std::time::Duration) {
    let dropped: VecDeque<MediaJob> = {
        let mut queue = media_queue();
        if let Some(cancellation) = queue.cancellations.remove(directory) {
            cancellation.cancel();
        }
        let (dropped, kept) = queue
            .waiting
            .drain(..)
            .partition(|job| job.directory == directory);
        queue.waiting = kept;
        for job in &dropped {
            queue.forget(job);
        }
        dropped
    };
    drop(dropped);
    let deadline = Instant::now() + wait;
    while media_queue().preparing(directory) && Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// How many files are prepared at once. Each FFmpeg already uses several
/// cores.
fn media_workers() -> usize {
    std::thread::available_parallelism().map_or(1, |cores| (cores.get() / 4).clamp(1, 2))
}

/// Prepare queued files until none is left.
fn prepare_queued_media() {
    loop {
        let mut job = {
            let mut queue = media_queue();
            let Some(job) = queue.waiting.pop_front() else {
                queue.workers -= 1;
                return;
            };
            job
        };
        // A panic in one file's work must not stop the queue, or what
        // waits behind it would keep gauged running forever.
        let indexed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let cache = gauge_engine::media::derivatives::DerivativeCache::new(&job.directory);
            let (made, what) = if job.indexed {
                let made = gauge_engine::make_proxy(&job.path, &cache, &job.cancellation);
                (made.map(drop), "proxy")
            } else {
                let made = gauge_engine::media_index(&job.path, &cache, &job.cancellation);
                (made.map(drop), "media index")
            };
            // The queue goes on either way; a stopped project's work says
            // only that it was stopped.
            if let Err(error) = made
                && !job.cancellation.is_cancelled()
            {
                log::warn!("{}: its {what} was not made: {error}", job.path.display());
            }
        }))
        .is_ok()
            && !job.indexed;
        let mut queue = media_queue();
        // Checked under the lock: stop_media cancels under it before it
        // drops what waits, so a job put back here is either dropped by it
        // or was never stopped.
        if indexed && !job.cancellation.is_cancelled() {
            job.indexed = true;
            queue.waiting.push_back(job);
        } else {
            queue.forget(&job);
            drop(queue);
            drop(job);
        }
    }
}

/// One file to prepare.
struct MediaJob {
    directory: PathBuf,
    /// The file as the import named it, which is how the cache knows it.
    path: PathBuf,
    /// The file itself, which keeps it from being queued twice.
    file: PathBuf,
    cancellation: gauge_engine::CancellationToken,
    /// Its index is made, and its proxy is next.
    indexed: bool,
    _work: BackgroundWork,
}

/// Files waiting to be prepared, and those being prepared.
static MEDIA_QUEUE: Mutex<MediaQueue> = Mutex::new(MediaQueue {
    waiting: VecDeque::new(),
    pending: BTreeSet::new(),
    cancellations: BTreeMap::new(),
    workers: 0,
});

struct MediaQueue {
    waiting: VecDeque<MediaJob>,
    /// Each project folder and file waiting or being prepared.
    pending: BTreeSet<(PathBuf, PathBuf)>,
    /// What stops each folder's work, while it has some.
    cancellations: BTreeMap<PathBuf, gauge_engine::CancellationToken>,
    workers: usize,
}

impl MediaQueue {
    /// `job` is no longer waiting or being prepared.
    fn forget(&mut self, job: &MediaJob) {
        self.pending
            .remove(&(job.directory.clone(), job.file.clone()));
        if !self.preparing(&job.directory) {
            self.cancellations.remove(&job.directory);
        }
    }

    fn preparing(&self, directory: &Path) -> bool {
        self.pending.iter().any(|(pending, _)| pending == directory)
    }
}

fn media_queue() -> MutexGuard<'static, MediaQueue> {
    // Every update leaves the queue consistent, and work runs outside the
    // lock, so a panic leaves nothing half-done in it.
    MEDIA_QUEUE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Work gauged does for each project folder after the request that started
/// it has answered, so the daemon does not exit under it.
static BACKGROUND_WORK: Mutex<BTreeMap<PathBuf, BackgroundState>> = Mutex::new(BTreeMap::new());

#[derive(Default)]
struct BackgroundState {
    running: usize,
    finished: Option<Instant>,
}

fn background_state() -> MutexGuard<'static, BTreeMap<PathBuf, BackgroundState>> {
    // The map is consistent between statements, so a panic elsewhere
    // leaves nothing half-done in it.
    BACKGROUND_WORK
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// One piece of background work for a project folder. It ends when
/// dropped, by a panic too.
pub(crate) struct BackgroundWork {
    directory: PathBuf,
}

impl BackgroundWork {
    pub(crate) fn start(directory: &Path) -> Self {
        background_state()
            .entry(directory.to_path_buf())
            .or_default()
            .running += 1;
        Self {
            directory: directory.to_path_buf(),
        }
    }
}

impl Drop for BackgroundWork {
    fn drop(&mut self) {
        if let Some(state) = background_state().get_mut(&self.directory) {
            state.running = state.running.saturating_sub(1);
            state.finished = Some(Instant::now());
        }
    }
}

/// Whether background work runs for `directory`, and when the last piece
/// finished.
pub(crate) fn background_work(directory: &Path) -> (bool, Option<Instant>) {
    background_state()
        .get(directory)
        .map_or((false, None), |state| (state.running > 0, state.finished))
}

/// The document of `project` with media paths resolved, for a renderer.
pub(crate) fn renderable(
    project: &Project,
    catalog: &Catalog,
    directory: &std::path::Path,
) -> String {
    let mut project = project.clone();
    resolve_media_paths_with_catalog(&mut project, catalog, directory);
    print(&project, catalog)
}

pub(crate) fn print_annotated(project: &Project, catalog: &Catalog) -> String {
    print_document(project, catalog, PrintOptions { annotate: true })
}

pub(crate) fn parse(text: &str, catalog: &Catalog) -> Result<Project, RuntimeError> {
    parse_document(text, catalog)
        .map(|document| document.project)
        .map_err(|errors| diagnostics_error(ErrorCode::InvalidProject, &errors))
}

pub(crate) fn diagnostics_error(code: ErrorCode, diagnostics: &[Diagnostic]) -> RuntimeError {
    let message: Vec<String> = diagnostics.iter().map(ToString::to_string).collect();
    RuntimeError::new(code, message.join("; "))
}

fn rejected_error(rejected: Rejected) -> RuntimeError {
    diagnostics_error(ErrorCode::EditRejected, &rejected.diagnostics)
}

/// A new project: one empty 1920x1080, 30 fps sequence.
pub(crate) fn empty_project() -> Project {
    let mut project = Project::new("Untitled project");
    project.sequences.push(Sequence {
        id: Id::new("s1").expect("`s1` is a letter and a digit, which an id may be"),
        name: project.name.clone(),
        rate: Rate::FPS_30,
        drop_frame: false,
        width: 1920,
        height: 1080,
        sample_rate: 48_000,
        color: Default::default(),
        start: Time::ZERO,
        metres: None,
        tracks: Vec::new(),
        markers: Vec::new(),
        world: None,
        warp: None,
    });
    project
}

/// Restore `target` (a snapshot from history) over `current`, keeping every
/// retired id retired and retiring ids that only `current` uses.
pub(crate) fn restore(target: &Project, current: &Project) -> Project {
    let mut restored = target.clone();
    restored.retired.extend(current.retired.iter().cloned());
    restored.retire_missing(current.ids());
    restored
}

/// One change requested of the runtime.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Edit {
    Script { script: String },
    Ops { ops: Vec<EditOp> },
}

/// The outcome of an edit: the new project and the operations it ran as
/// script.
#[derive(Clone, Debug)]
pub(crate) struct Edited {
    pub project: Project,
    pub script: String,
}

impl Edit {
    pub fn fingerprint(&self) -> String {
        match self {
            Self::Script { .. } => serde_json::to_string(self).unwrap_or_default(),
            Self::Ops { ops } => {
                let mut canonical = ops.clone();
                for op in &mut canonical {
                    op.canonicalize_json();
                }
                serde_json::to_string(&Self::Ops { ops: canonical }).unwrap_or_default()
            }
        }
    }

    /// Run a canonical (already macro-expanded / `print_ops`-serialized) script on `project`
    /// without re-running macro expansion, so literal `${...}` or `let ...` in strings never fail
    /// journal replay or proposal acceptance.
    pub fn run_canonical_script(
        project: &Project,
        catalog: &Catalog,
        script: &str,
    ) -> Result<Edited, RuntimeError> {
        let applied = gauge_lang::apply_script_expanded_with(project, catalog, &NoFacts, script)
            .map_err(|errors| diagnostics_error(ErrorCode::EditRejected, &errors))?;
        Ok(Edited {
            script: print_ops(project, catalog, &applied.ops),
            project: applied.project,
        })
    }

    /// Run the edit on `project`; script lines that read analysis read it
    /// from `facts`.
    pub fn run(
        &self,
        project: &Project,
        catalog: &Catalog,
        facts: &dyn Facts,
    ) -> Result<Edited, RuntimeError> {
        match self {
            Self::Script { script } => {
                let applied = apply_script_with(project, catalog, facts, script)
                    .map_err(|errors| diagnostics_error(ErrorCode::EditRejected, &errors))?;
                Ok(Edited {
                    script: print_ops(project, catalog, &applied.ops),
                    project: applied.project,
                })
            }
            Self::Ops { ops } => {
                let ops = lower_ops(project, catalog, ops)?;
                apply_ops(project, catalog, &ops)
            }
        }
    }
}

/// The edit `script` made on `base`, as it is on `current`, the same project
/// edited since: its operations run again, each place it names moved with
/// the clips that held it. Refused where a line would not be the edit it
/// was (`gauge_lang::bring_forward`), with the line and the clip that stopped
/// it.
pub(crate) fn forward(
    base: &Project,
    current: &Project,
    catalog: &Catalog,
    script: &str,
) -> Result<Edited, RuntimeError> {
    let refused =
        |errors: Vec<Diagnostic>| diagnostics_error(ErrorCode::ProposalNotForwarded, &errors);
    let forwarded = bring_forward(base, current, catalog, script).map_err(refused)?;
    // What is kept is the script, so it is the script that has to make this
    // project.
    let edited = Edit::Script {
        script: print_ops(current, catalog, &forwarded.ops),
    }
    .run(current, catalog, &NoFacts)
    .map_err(|error| RuntimeError::new(ErrorCode::ProposalNotForwarded, error.message))?;
    if edited.project != forwarded.project {
        return Err(RuntimeError::new(
            ErrorCode::ProposalNotForwarded,
            "the operations do not read back as the edit they made on the project as it is",
        ));
    }
    Ok(edited)
}

pub(crate) fn apply_ops(
    project: &Project,
    catalog: &Catalog,
    ops: &[Op],
) -> Result<Edited, RuntimeError> {
    let (next, _) = apply(project, catalog, ops).map_err(rejected_error)?;
    Ok(Edited {
        script: print_ops(project, catalog, ops),
        project: next,
    })
}

// ---- media import -------------------------------------------------------------

/// The operation that adds the media file at `path` (described by `probe`
/// when it could be read), and its id, leaving the program as it is.
pub(crate) fn add_media(
    project: &Project,
    path: &str,
    probe: Option<&ProbeInfo>,
) -> Result<(Vec<Op>, Id), RuntimeError> {
    let sequence = project.sequences.first().ok_or_else(|| {
        RuntimeError::new(ErrorCode::InvalidImport, "the project has no sequence")
    })?;
    let id = project.id_gen().next("m");
    let media = match probe.map(|probe| media_from_probe(id.clone(), path, probe, sequence.rate)) {
        Some(Ok(media)) => media,
        _ => assumed_media(id, path, probe, sequence)?,
    };
    let id = media.id.clone();
    Ok((vec![Op::AddMedia(media)], id))
}

/// The operations that add the media file at `path` (described by `probe`
/// when it could be read) and cut all of it in at the end of the program.
/// Picture goes on the first video track and sound, linked to it, on the
/// first audio track free there; missing tracks are added. Returns the
/// operations and the ids of the media and of its first clip.
pub(crate) fn import_media(
    project: &Project,
    path: &str,
    probe: Option<&ProbeInfo>,
) -> Result<(Vec<Op>, Id, Id), RuntimeError> {
    let sequence = project.sequences.first().ok_or_else(|| {
        RuntimeError::new(ErrorCode::InvalidImport, "the project has no sequence")
    })?;
    let mut ids = project.id_gen();
    let id = ids.next("m");
    let media = match probe.map(|probe| media_from_probe(id.clone(), path, probe, sequence.rate)) {
        Some(Ok(media)) => media,
        _ => assumed_media(id, path, probe, sequence)?,
    };
    let at = program_duration(project);
    // The whole frames of the sequence the media fills: a 24 a second file in a 30 a second
    // sequence ends between the sequence's frames, and the nearer frame can be past its end.
    let length = sequence
        .rate
        .time_of(sequence.rate.frames_floor(media.duration))
        .max(sequence.rate.frame_duration());
    let content = Content::Media {
        media: media.id.clone(),
        source_in: Time::ZERO,
        speed: Ratio::ONE.into(),
    };
    let clip = ids.next("c");
    let mut ops = vec![Op::AddMedia(media.clone())];
    if sequence.tracks.is_empty()
        && let Some(mut world) = sequence.world.clone()
    {
        use gauge_model::world::{
            MediaSourceDecl, MediaSourceKind, ObserverCut, OutputGraph, SensorDecl, SensorKind,
        };
        let end_flicks = (at + length).flicks();
        world.seconds = Some(world.seconds.unwrap_or(0.0).max((at + length).seconds()));
        let phys = world.physics_mut();
        if media.video.is_some() {
            phys.media_sources.push(MediaSourceDecl {
                id: clip.as_str().to_owned(),
                kind: MediaSourceKind::BackdropPlate,
                media_path: media.path.clone(),
                start_flicks: at.flicks(),
                duration_flicks: Some(length.flicks()),
                ..MediaSourceDecl::default()
            });
        }
        if media.audio.is_some() {
            let audio_id = if media.video.is_some() {
                format!("{}_audio", clip.as_str())
            } else {
                clip.as_str().to_owned()
            };
            phys.media_sources.push(MediaSourceDecl {
                id: audio_id,
                kind: MediaSourceKind::AudioBed,
                media_path: media.path.clone(),
                start_flicks: at.flicks(),
                duration_flicks: Some(length.flicks()),
                ..MediaSourceDecl::default()
            });
        }
        let cam_id = if let Some(cam) = phys.sensors.iter().find(|s| s.kind == SensorKind::Camera) {
            cam.id.clone()
        } else {
            phys.sensors.push(SensorDecl {
                id: "cam".to_owned(),
                kind: SensorKind::Camera,
                ..SensorDecl::default()
            });
            "cam".to_owned()
        };
        let out = world
            .output
            .get_or_insert_with(|| Box::new(OutputGraph::default()));
        if out.duration_flicks() < end_flicks {
            let cut_id = format!("cut_{}", out.cuts.len());
            out.cuts.push(ObserverCut {
                id: cut_id,
                observer_id: cam_id,
                out_start_flicks: at.flicks(),
                duration_flicks: length.flicks(),
                world_start_flicks: at.flicks(),
                ..ObserverCut::default()
            });
        }
        ops.push(Op::SetWorld {
            sequence: sequence.id.clone(),
            world: Some(world),
        });
        return Ok((ops, media.id, clip));
    }
    let track_for = |kind: TrackKind, ops: &mut Vec<Op>| {
        let found = sequence.tracks.iter().find(|track| {
            track.kind == kind
                && !track.locked
                && (kind == TrackKind::Video || track.is_free(at, at + length, &[]))
        });
        match found {
            Some(track) => track.id.clone(),
            None => {
                let id = new_track_id(sequence, kind);
                ops.push(Op::AddTrack {
                    sequence: sequence.id.clone(),
                    id: id.clone(),
                    kind,
                    index: None,
                });
                id
            }
        }
    };
    let mut targets = Vec::new();
    for (kind, present) in [
        (TrackKind::Video, media.video.is_some()),
        (TrackKind::Audio, media.audio.is_some()),
    ] {
        if present {
            let track = track_for(kind, &mut ops);
            let mut placed = NewClip::new(content.clone());
            if targets.is_empty() {
                placed.id = Some(clip.clone());
            }
            targets.push((track, placed));
        }
    }
    ops.push(Op::Overwrite {
        sequence: sequence.id.clone(),
        at,
        duration: length,
        targets,
    });
    Ok((ops, media.id, clip))
}

/// The media `probe` found in the file at `path`, under `id`: its picture
/// rate (`rate` when it has no picture), size, sound, and length on whole
/// frames. Sound is recorded as stereo at 48 kHz, which is what playback
/// and renders make of it. A probe that found no length, or neither picture
/// nor sound, is refused rather than guessed.
pub(crate) fn media_from_probe(
    id: Id,
    path: &str,
    probe: &ProbeInfo,
    rate: Rate,
) -> Result<Media, RuntimeError> {
    let unreadable =
        |what: &str| RuntimeError::new(ErrorCode::MediaUnreadable, format!("{path} {what}"));
    let rate = probe
        .fps
        .and_then(|fps| Rate::from_fps(fps).ok())
        .unwrap_or(rate);
    let seconds = probe
        .duration
        .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
        .ok_or_else(|| unreadable("has no length that can be read"))?;
    let duration = Time::from_seconds(seconds)
        .filter(|time| time.in_range())
        .map(|time| rate.round(time).max(rate.frame_duration()))
        .ok_or_else(|| unreadable("is too long"))?;
    let video = probe
        .width
        .zip(probe.height)
        .filter(|(width, height)| *width > 0 && *height > 0)
        .map(|(width, height)| probe.video_info(width, height));
    let audio = (probe.has_audio == Some(true)).then_some(AudioInfo {
        channels: 2,
        sample_rate: 48_000,
    });
    if video.is_none() && audio.is_none() {
        return Err(unreadable("has neither picture nor sound"));
    }
    Ok(Media {
        id,
        path: path.to_owned(),
        rate,
        drop_frame: false,
        start: Time::ZERO,
        duration,
        video,
        audio,
        reel: None,
        recipe: None,
        steps: Vec::new(),
        sync: None,
    })
}

/// What an import assumes of a file `probe` could not fully read: picture
/// at the sequence's size and rate unless it found sound, lasting one
/// second unless it found a length.
fn assumed_media(
    id: Id,
    path: &str,
    probe: Option<&ProbeInfo>,
    sequence: &Sequence,
) -> Result<Media, RuntimeError> {
    let mut assumed = probe.cloned().unwrap_or_default();
    if !assumed
        .duration
        .is_some_and(|seconds| seconds.is_finite() && seconds > 0.0)
    {
        assumed.duration = Some(1.0);
    }
    let sized = assumed
        .width
        .zip(assumed.height)
        .is_some_and(|(width, height)| width > 0 && height > 0);
    if !sized && assumed.has_audio != Some(true) {
        assumed.width = Some(sequence.width);
        assumed.height = Some(sequence.height);
        assumed.alpha = None;
    }
    media_from_probe(id, path, &assumed, sequence.rate)
}

/// Swap the file behind `media.id` for the one `media` describes. Every
/// clip keeps its timing; a file one no longer fits is refused with the
/// clips (and transitions) it would break.
pub(crate) fn replace_media(
    project: &Project,
    catalog: &Catalog,
    mut media: Media,
) -> Result<Edited, RuntimeError> {
    let (id, path) = (media.id.clone(), media.path.clone());
    // Clips keep their timing, so the file is taken to keep its own: what the media was lined
    // up with, a file read from disk having nothing to say of it, it still is.
    if media.sync.is_none() {
        media.sync = project.media(id.as_str()).and_then(|was| was.sync.clone());
    }
    // A generator that reads the media's file by its path, as a mesh clip
    // reads a set a model made, reads the new one with it: a take made
    // again, or an earlier one chosen, is what the clip then shows.
    let before = project.media(id.as_str()).map(|media| media.path.clone());
    let mut ops = vec![Op::ReplaceMedia(media)];
    if let Some(before) = before.filter(|before| *before != path) {
        ops.extend(
            clips_reading_file(project, catalog, &before)
                .into_iter()
                .map(|(clip, name)| Op::Set {
                    clip,
                    changes: vec![ClipChange::Param(
                        name,
                        Some(Param::Static(Value::Text(path.clone()))),
                    )],
                }),
        );
        for seq in &project.sequences {
            let Some(mut world) = seq.world.clone() else {
                continue;
            };
            let mut changed = false;
            if let Some(phys) = world.physics.as_deref_mut() {
                for d in &mut phys.domains {
                    if let gauge_model::world::PhysicsDomainSpec::VisualMesh { asset_path, .. } = d
                        && asset_path.as_deref() == Some(before.as_str())
                    {
                        *asset_path = Some(path.clone());
                        changed = true;
                    }
                }
                for l in &mut phys.lights {
                    if l.environment_path.as_deref() == Some(before.as_str()) {
                        l.environment_path = Some(path.clone());
                        changed = true;
                    }
                }
                for m in &mut phys.media_sources {
                    if m.media_path == before {
                        m.media_path = path.clone();
                        changed = true;
                    }
                }
            }
            if let Some(out) = world.output.as_deref_mut() {
                for ov in &mut out.overlays {
                    if ov.asset_path.as_deref() == Some(before.as_str()) {
                        ov.asset_path = Some(path.clone());
                        changed = true;
                    }
                }
            }
            if changed {
                ops.push(Op::SetWorld {
                    sequence: seq.id.clone(),
                    world: Some(world),
                });
            }
        }
    }
    let (next, _) = apply(project, catalog, &ops).map_err(|rejected| {
        let reasons: Vec<String> = rejected
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.message.clone())
            .collect();
        RuntimeError::new(
            ErrorCode::MediaDoesNotFit,
            format!("{path} cannot replace media `{id}`: {}", reasons.join("; ")),
        )
    })?;
    Ok(Edited {
        script: print_ops(project, catalog, &ops),
        project: next,
    })
}

/// Each generator clip, with the name of its file parameter, that reads the
/// file at `path` (a path as the document writes it).
fn clips_reading_file(project: &Project, catalog: &Catalog, path: &str) -> Vec<(Id, String)> {
    let mut found = Vec::new();
    for clip in project
        .sequences
        .iter()
        .flat_map(|sequence| &sequence.tracks)
        .flat_map(|track| &track.clips)
    {
        let Content::Generator { fx, params, .. } = &clip.content else {
            continue;
        };
        let Some(def) = catalog.fx(fx.as_str()) else {
            continue;
        };
        for (name, param) in params {
            let file = def
                .find(name)
                .is_some_and(|param| matches!(param.ty, ParamType::File(_)));
            if file && matches!(param, Param::Static(Value::Text(read)) if read == path) {
                found.push((clip.id.clone(), name.clone()));
            }
        }
    }
    found
}

/// The first free `V<n>`, `A<n>`, or `S<n>` track id of `sequence`.
fn new_track_id(sequence: &Sequence, kind: TrackKind) -> Id {
    let prefix = match kind {
        TrackKind::Video => "V",
        TrackKind::Audio => "A",
        TrackKind::Subtitle => "S",
    };
    (1..)
        .map(|n| format!("{prefix}{n}"))
        .find(|name| sequence.track(name).is_none())
        .and_then(|name| Id::new(name).ok())
        .expect("a sequence has finitely many tracks, and a letter and digits make an id")
}

// ---- typed operations ----------------------------------------------------------

/// Why `set-sequence` refuses a new frame rate for a sequence with content.
pub const RATE_NEEDS_EMPTY: &str = "Frame rate can change only while the sequence is empty";

/// The rate a [`RateSpec`] names.
fn spec_rate(spec: &RateSpec) -> Result<Rate, RuntimeError> {
    match spec {
        RateSpec::Fraction { num, den } => Rate::new(*num, *den),
        RateSpec::Text(text) => Rate::parse(text.trim()),
        RateSpec::Fps(fps) => Rate::from_fps(*fps),
    }
    .map_err(|error| invalid(format!("frame rate: {error}")))
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    RuntimeError::new(ErrorCode::InvalidEdit, message)
}

fn edit_id(text: &str) -> Result<Id, RuntimeError> {
    Id::new(text).map_err(|error| invalid(error.to_string()))
}

/// Lower typed operations to kernel operations. Each one is read against the
/// project as the earlier ones leave it, so later operations may name sequences
/// or output nodes that earlier ones created.
pub fn lower_ops(
    project: &Project,
    catalog: &Catalog,
    ops: &[EditOp],
) -> Result<Vec<Op>, RuntimeError> {
    let mut state = project.clone();
    let mut lowered = Vec::with_capacity(ops.len());
    for op in ops {
        let ops = lower(&state, op)?;
        state = apply(&state, catalog, &ops).map_err(rejected_error)?.0;
        lowered.extend(ops);
    }
    Ok(lowered)
}

/// Lower one typed operation, read against `project`.
fn lower(project: &Project, op: &EditOp) -> Result<Vec<Op>, RuntimeError> {
    Ok(vec![match op {
        EditOp::AddSequence { .. } => lower_add_sequence(project, op)?,
        EditOp::SetSequence { .. } => lower_set_sequence(project, op)?,
        EditOp::RemoveSequence { sequence } => Op::RemoveSequence {
            sequence: edit_id(sequence)?,
        },
        EditOp::OutputCutSet { .. }
        | EditOp::OutputCutRemove { .. }
        | EditOp::OutputOpSet { .. }
        | EditOp::OutputOpToggle { .. }
        | EditOp::OutputOpRemove { .. }
        | EditOp::OutputOverlaySet { .. }
        | EditOp::OutputOverlayRemove { .. } => output::lower_output_edit(project, op)?,
    }])
}

/// The sequence `id` names, or the project's first.
fn sequence_or_first<'a>(
    project: &'a Project,
    id: &Option<String>,
) -> Result<&'a Sequence, RuntimeError> {
    match id {
        Some(id) => project
            .sequence(id)
            .ok_or_else(|| invalid(format!("no sequence `{id}`"))),
        None => project
            .sequences
            .first()
            .ok_or_else(|| invalid("the project has no sequence")),
    }
}

/// Lower `EditOp::AddSequence`.
fn lower_add_sequence(project: &Project, op: &EditOp) -> Result<Op, RuntimeError> {
    let EditOp::AddSequence {
        id,
        name,
        width,
        height,
        rate,
        sample_rate,
        color,
        start,
        metres,
    } = op
    else {
        return Err(invalid("expected AddSequence"));
    };
    let name = name.trim();
    if name.is_empty() {
        return Err(invalid("a sequence needs a name"));
    }
    let id = match id {
        Some(id) => edit_id(id)?,
        None => project.id_gen().next("s"),
    };
    let rate = spec_rate(rate)?;
    let (start_time, drop_frame) = match start.as_deref() {
        Some(text) => gauge_model::time::parse_timecode(text.trim(), rate)
            .map_err(|error| invalid(format!("start timecode: {error}")))?,
        None => (Time::ZERO, false),
    };
    let color = match color.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(c) => {
            ColorSpace::from_id(c).ok_or_else(|| invalid(format!("`{c}` is not a color space")))?
        }
        None => ColorSpace::default(),
    };
    Ok(Op::AddSequence(Sequence {
        id,
        name: name.to_owned(),
        rate,
        drop_frame,
        width: *width,
        height: *height,
        sample_rate: sample_rate.unwrap_or(48_000),
        color,
        start: start_time,
        metres: edit_metres(*metres)?,
        tracks: Vec::new(),
        markers: Vec::new(),
        world: None,
        warp: None,
    }))
}

/// `metres`: how many metres a frame height is, a number above 0.
fn edit_metres(metres: Option<f64>) -> Result<Option<f64>, RuntimeError> {
    match metres {
        Some(metres) if !(metres.is_finite() && metres > 0.0) => Err(invalid(format!(
            "`{metres}` is not a number of metres above 0"
        ))),
        metres => Ok(metres),
    }
}

/// Lower `EditOp::SetSequence` on `target`. Its frame rate changes only
/// while it is empty.
fn lower_set_sequence(project: &Project, op: &EditOp) -> Result<Op, RuntimeError> {
    let EditOp::SetSequence {
        width,
        height,
        name,
        rate,
        sample_rate,
        color,
        start,
        metres,
        warp,
        sequence: id,
    } = op
    else {
        return Err(invalid("expected SetSequence"));
    };
    let target = sequence_or_first(project, id)?;
    let size = match (*width, *height) {
        (Some(width), Some(height)) => Some((width, height)),
        (None, None) => None,
        _ => return Err(invalid("give the width and the height together")),
    };
    let rate = rate
        .as_ref()
        .map(spec_rate)
        .transpose()?
        .filter(|rate| *rate != target.rate);
    let world_empty = target.world.as_ref().is_none_or(|w| {
        w.physics
            .as_deref()
            .is_none_or(|p| p.domains.is_empty() && p.media_sources.is_empty())
            && w.output.as_deref().is_none_or(|o| o.is_empty())
    });
    let empty = target.tracks.iter().all(|track| track.clips.is_empty())
        && target.markers.is_empty()
        && world_empty;
    if rate.is_some() && !empty {
        return Err(invalid(RATE_NEEDS_EMPTY));
    }
    let name = name
        .as_deref()
        .map(|name| match name.trim() {
            "" => Err(invalid("a sequence needs a name")),
            name => Ok(name.to_owned()),
        })
        .transpose()?;
    let color = color
        .as_deref()
        .map(|c| {
            ColorSpace::from_id(c.trim())
                .ok_or_else(|| invalid(format!("`{c}` is not a color space")))
        })
        .transpose()?;
    let start = start
        .as_deref()
        .map(|text| {
            gauge_model::time::parse_timecode(text.trim(), rate.unwrap_or(target.rate))
                .map_err(|error| invalid(format!("start timecode: {error}")))
        })
        .transpose()?;
    let warp = match warp {
        None => None,
        Some(EditWarp::Clear { clear }) => {
            if !clear {
                return Err(invalid("warp clear must be true"));
            }
            Some(None)
        }
        Some(EditWarp::Knots {
            knots,
            before_rate,
            after_rate,
        }) => {
            let mut parsed = Vec::with_capacity(knots.len());
            for knot in knots {
                let obs = Time::from_seconds(knot.obs)
                    .ok_or_else(|| invalid(format!("invalid warp obs time `{}`", knot.obs)))?;
                let world = Time::from_seconds(knot.world)
                    .ok_or_else(|| invalid(format!("invalid warp world time `{}`", knot.world)))?;
                let interp = match knot.interp.as_deref().map(str::trim) {
                    None | Some("" | "linear") => WarpInterp::Linear,
                    Some("hold" | "step") => WarpInterp::Hold,
                    Some("ease_in") => WarpInterp::QuadEaseIn,
                    Some("ease_out") => WarpInterp::QuadEaseOut,
                    Some("smoothstep" | "smooth") => WarpInterp::Smoothstep,
                    Some(other) => {
                        return Err(invalid(format!("unknown warp interpolation `{other}`")))
                    }
                };
                parsed.push(WarpKnot::new(obs, world, interp));
            }
            let spec = TimeWarp::piecewise(parsed, *before_rate, *after_rate).ok_or_else(|| {
                invalid("invalid warp: need >= 1 knot with strictly increasing obs times and finite rates")
            })?;
            Some(Some(spec))
        }
    };
    Ok(Op::SetSequence {
        sequence: target.id.clone(),
        change: SequenceChange {
            name,
            rate,
            size,
            sample_rate: *sample_rate,
            color,
            start,
            metres: edit_metres(*metres)?.map(Some),
            warp,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    fn running(directory: &Path) -> usize {
        background_state()
            .get(directory)
            .map_or(0, |state| state.running)
    }

    /// How much work `directory` still counts once its workers have let go
    /// of it. A worker forgets its file before its work stops counting, so
    /// an idle gauged never sees a moment with neither.
    fn settled(directory: &Path) -> usize {
        let deadline = Instant::now() + Duration::from_secs(10);
        while running(directory) > 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        running(directory)
    }

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("gauge-media-{name}-{}", crate::unique_id()))
    }

    fn missing(directory: &Path, name: &str) -> String {
        directory.join(name).to_string_lossy().into_owned()
    }

    #[test]
    fn media_is_prepared_once_by_a_bounded_set_of_workers() {
        let directory = scratch("queue");
        prepare_media(missing(&directory, "twice.mov"), directory.clone());
        prepare_media(missing(&directory, "twice.mov"), directory.clone());
        // The file counts once, whether or not a worker has taken it yet.
        assert!(running(&directory) <= 1);
        for index in 0..8 {
            prepare_media(
                missing(&directory, &format!("{index}.mov")),
                directory.clone(),
            );
            assert!(media_queue().workers <= media_workers());
        }
        stop_media(&directory, Duration::from_secs(10));
        assert!(!media_queue().preparing(&directory));
        assert_eq!(settled(&directory), 0);
    }
}
