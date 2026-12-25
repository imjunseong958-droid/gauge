//! The runtime's edits on the kernel model.
//!
//! The canonical project is a `gauge_model::Project`. Every change reaches it
//! as an edit script or as typed operations from the editor, and is
//! journaled as the script of the operations it ran.

use crate::{
    EditOp, EditParam, EditTempo, EditWarp, ErrorCode, GeneratorSpec, MaskOutline, RateSpec,
    RuntimeError, SpeedKeySpec, TrimSide,
};
use gauge_engine::ProbeInfo;
use gauge_lang::{
    apply_script_with, bring_forward, parse_document, print_document, print_ops, Breaks, Facts,
    NoFacts, PrintOptions, Sound, Speech,
};
use gauge_model::{
    apply, track_role, Align, AudioInfo, AudioSend, Bus, BusChange, BusFx, Catalog, ClipChange,
    ColorSpace, Content, Diagnostic, Domain, Edge, Effect, FxDef, FxKind, Id, Interp, Keyframe,
    MarkerChange, MarkerColor, Mask, MaskMode, MaskShape, Media, NewClip, Op, Param, ParamDef,
    ParamType, Project, RampKey, Rate, Ratio, Rejected, Retime, SendChange, SendTarget, Sequence,
    SequenceChange, Speed, TempoPoint, TempoSpec, Time, TimeWarp, TrackChange, TrackKind,
    TrackRoleChange, Value, WarpInterp, WarpKnot,
};
use serde::Serialize;
use serde_json::Value as Json;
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
        buses: Vec::new(),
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
        tempo: None,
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

/// The clip content a generator makes; keyframes count frames of `rate`.
fn generator_content(
    catalog: &Catalog,
    spec: &GeneratorSpec,
    rate: Rate,
) -> Result<Content, RuntimeError> {
    let def = catalog
        .fx(&spec.fx)
        .ok_or_else(|| invalid(format!("no generator `{}`", spec.fx)))?;
    if def.kind != FxKind::Generator {
        return Err(invalid(format!(
            "`{}` is {} {}, not a generator",
            spec.fx,
            if def.kind == FxKind::Effect {
                "an"
            } else {
                "a"
            },
            def.kind.name()
        )));
    }
    let params = fx_params(def, &spec.params, Some(rate))?
        .into_iter()
        .filter_map(|(name, param)| param.map(|param| (name, param)))
        .collect();
    Ok(Content::Generator {
        fx: def.id.clone(),
        version: def.version,
        params,
    })
}

/// The rate a [`RateSpec`] names.
fn spec_rate(spec: &RateSpec) -> Result<Rate, RuntimeError> {
    match spec {
        RateSpec::Fraction { num, den } => Rate::new(*num, *den),
        RateSpec::Text(text) => Rate::parse(text.trim()),
        RateSpec::Fps(fps) => Rate::from_fps(*fps),
    }
    .map_err(|error| invalid(format!("frame rate: {error}")))
}

/// The outline a [`MaskOutline`] gives, or `None` when it gives none.
fn outline_shape(outline: &MaskOutline) -> Result<Option<MaskShape>, RuntimeError> {
    let given = [
        outline.rect.is_some(),
        outline.ellipse.is_some(),
        outline.points.is_some(),
    ];
    if given.into_iter().filter(|given| *given).count() > 1 {
        return Err(invalid("a mask has one outline: rect, ellipse, or points"));
    }
    if (outline.closed.is_some() || outline.soft.is_some()) && outline.points.is_none() {
        return Err(invalid("`closed` and `soft` go with `points`"));
    }
    Ok(match (outline.rect, outline.ellipse, &outline.points) {
        (Some(rect), _, _) => Some(MaskShape::Rect(rect)),
        (_, Some(ellipse), _) => Some(MaskShape::Ellipse(ellipse)),
        (_, _, Some(points)) => Some(MaskShape::Polygon {
            points: points.clone(),
            closed: outline.closed.unwrap_or(true),
            soft: outline.soft.clone().unwrap_or_default(),
        }),
        _ => None,
    })
}

/// `shape` for a mask being given new corners without a word of how soft they are, as dragging them
/// does: as soft as they were, if there are as many as there were.
fn kept_soft(
    project: &Project,
    clip: &str,
    name: &str,
    outline: &MaskOutline,
    shape: MaskShape,
) -> MaskShape {
    let was = project
        .sequences
        .iter()
        .flat_map(|sequence| &sequence.tracks)
        .flat_map(|track| &track.clips)
        .filter(|found| found.id.as_str() == clip)
        .flat_map(|found| &found.masks)
        .find(|mask| mask.name.as_str() == name);
    match (shape, was.map(|mask| &mask.shape), &outline.soft) {
        (
            MaskShape::Polygon { points, closed, .. },
            Some(MaskShape::Polygon {
                points: before,
                soft,
                ..
            }),
            None,
        ) if points.len() == before.len() => MaskShape::Polygon {
            points,
            closed,
            soft: soft.clone(),
        },
        (shape, _, _) => shape,
    }
}

fn mask_mode(mode: &Option<String>) -> Result<Option<MaskMode>, RuntimeError> {
    mode.as_deref()
        .map(|mode| {
            MaskMode::parse(mode).ok_or_else(|| invalid(format!("`{mode}` is not a mask mode")))
        })
        .transpose()
}

/// A mask's properties, as `fx_params` reads an effect's.
/// Keyframes count frames of `rate`, the rate of the clip's sequence.
fn mask_params(
    catalog: &Catalog,
    params: &BTreeMap<String, EditParam>,
    rate: Option<Rate>,
) -> Result<Vec<(String, Option<Param>)>, RuntimeError> {
    params
        .iter()
        .map(|(name, value)| {
            let def = catalog
                .mask_prop(name)
                .ok_or_else(|| invalid(format!("a mask has no property `{name}`")))?;
            Ok((name.clone(), param_value(name, def, value, rate)?))
        })
        .collect()
}

/// The first of `k1`, `k2`, … that none of the clip's masks is named.
fn new_mask_name(project: &Project, clip: &str) -> Result<Id, RuntimeError> {
    let target = project
        .clip(clip)
        .ok_or_else(|| invalid(format!("no clip `{clip}`")))?;
    let name = (1..)
        .map(|n| format!("k{n}"))
        .find(|name| target.mask(name).is_none())
        .expect("a clip has finitely many masks, so some `k<n>` is free");
    edit_id(&name)
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    RuntimeError::new(ErrorCode::InvalidEdit, message)
}

fn edit_id(text: &str) -> Result<Id, RuntimeError> {
    Id::new(text).map_err(|error| invalid(error.to_string()))
}

fn edit_ids(texts: &[String]) -> Result<Vec<Id>, RuntimeError> {
    texts.iter().map(|text| edit_id(text)).collect()
}

/// Lower typed operations to kernel operations. Each one is read against the
/// project as the earlier ones leave it, so later operations may name clips
/// that earlier ones created.
pub fn lower_ops(
    project: &Project,
    catalog: &Catalog,
    ops: &[EditOp],
) -> Result<Vec<Op>, RuntimeError> {
    let mut state = project.clone();
    let mut lowered = Vec::with_capacity(ops.len());
    for op in ops {
        let ops = lower(&state, catalog, op)?;
        state = apply(&state, catalog, &ops).map_err(rejected_error)?.0;
        lowered.extend(ops);
    }
    Ok(lowered)
}

/// Lower one typed operation, read against `project`. Most lower to one
/// kernel operation; `set-track` and `add-track` may lower to two.
fn lower(project: &Project, catalog: &Catalog, op: &EditOp) -> Result<Vec<Op>, RuntimeError> {
    Ok(vec![match op {
        EditOp::Trim {
            clip,
            edge,
            frames,
            ripple,
        } => Op::Trim {
            clip: edit_id(clip)?,
            edge: match edge {
                TrimSide::In => Edge::In,
                TrimSide::Out => Edge::Out,
            },
            delta: clip_rate(project, clip)?.time_of(*frames),
            ripple: *ripple,
        },
        EditOp::Roll {
            clip,
            frames,
            alone,
        } => Op::Roll {
            clip: edit_id(clip)?,
            delta: clip_rate(project, clip)?.time_of(*frames),
            alone: *alone,
        },
        EditOp::Slip { clip, frames } => Op::Slip {
            clip: edit_id(clip)?,
            delta: clip_rate(project, clip)?.time_of(*frames),
        },
        EditOp::Slide { clip, frames } => Op::Slide {
            clip: edit_id(clip)?,
            delta: clip_rate(project, clip)?.time_of(*frames),
        },
        EditOp::Move {
            clip,
            frames,
            track,
        } => Op::Move {
            clip: edit_id(clip)?,
            track: track.as_deref().map(edit_id).transpose()?,
            delta: clip_rate(project, clip)?.time_of(*frames),
        },
        EditOp::Split { clip, at, tail } => Op::Split {
            clip: edit_id(clip)?,
            at: clip_rate(project, clip)?.time_of(*at),
            tail: tail.as_deref().map(edit_id).transpose()?,
        },
        EditOp::Blade {
            at,
            tracks,
            sequence: id,
        } => lower_blade(sequence_or_first(project, id)?, *at, tracks)?,
        EditOp::Delete { clips } => Op::Delete {
            clips: edit_ids(clips)?,
        },
        EditOp::RippleDelete { clips } => Op::RippleDelete {
            clips: edit_ids(clips)?,
        },
        EditOp::Extract { clips } => lower_extract(project, clips)?,
        EditOp::Lift {
            from,
            to,
            tracks,
            sequence: id,
        } => {
            let seq = sequence_or_first(project, id)?;
            Op::Lift {
                sequence: seq.id.clone(),
                from: seq.rate.time_of(*from),
                to: seq.rate.time_of(*to),
                tracks: tracks.as_deref().map(edit_ids).transpose()?,
            }
        }
        EditOp::Set { .. } => lower_set(project, catalog, op)?,
        EditOp::Speed { clip, speed, ramp } => lower_speed(project, clip, speed, ramp)?,
        EditOp::FxAdd {
            clip,
            fx,
            params,
            index,
        } => lower_fx_add(project, catalog, clip, fx, params, *index)?,
        EditOp::FxSet {
            clip,
            index,
            enabled,
            params,
        } => lower_fx_set(project, catalog, clip, *index, *enabled, params)?,
        EditOp::FxRemove { clip, index } => Op::FxRemove {
            clip: edit_id(clip)?,
            index: *index,
        },
        EditOp::FxMove { clip, index, to } => Op::FxMove {
            clip: edit_id(clip)?,
            index: *index,
            to: *to,
        },
        EditOp::TransitionAdd { .. } => lower_transition_add(project, catalog, op)?,
        EditOp::TransitionSet {
            id,
            frames,
            align,
            params,
        } => lower_transition_set(project, catalog, id, *frames, align, params)?,
        EditOp::TransitionRemove { id } => Op::RemoveTransition { id: edit_id(id)? },
        EditOp::BusAdd {
            id,
            name,
            to,
            sequence: seq_id,
        } => {
            let seq = sequence_or_first(project, seq_id)?;
            let mut bus = Bus::new(edit_id(id)?);
            bus.name = name
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            bus.to = to
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(edit_id)
                .transpose()?;
            Op::AddBus {
                sequence: seq.id.clone(),
                bus,
            }
        }
        EditOp::BusSet { .. } => lower_bus_set(project, catalog, op)?,
        EditOp::BusRemove {
            bus,
            sequence: seq_id,
        } => Op::RemoveBus {
            sequence: sequence_or_first(project, seq_id)?.id.clone(),
            bus: edit_id(bus)?,
        },
        EditOp::BusFxAdd {
            bus,
            fx,
            params,
            index,
            sequence: seq_id,
        } => lower_bus_fx_add(
            sequence_or_first(project, seq_id)?,
            catalog,
            bus,
            fx,
            params,
            *index,
        )?,
        EditOp::BusFxSet {
            bus,
            index,
            enabled,
            params,
            sequence: seq_id,
        } => lower_bus_fx_set(
            sequence_or_first(project, seq_id)?,
            catalog,
            bus,
            *index,
            *enabled,
            params,
        )?,
        EditOp::BusFxRemove {
            bus,
            index,
            sequence: seq_id,
        } => Op::BusFx {
            sequence: sequence_or_first(project, seq_id)?.id.clone(),
            bus: edit_id(bus)?,
            change: BusFx::Remove { index: *index },
        },
        EditOp::BusSendSet {
            bus,
            to,
            level,
            pre_fader,
            sequence: seq_id,
        } => lower_send_set(
            sequence_or_first(project, seq_id)?,
            catalog,
            SendTarget::Bus(edit_id(bus)?),
            to,
            level.as_ref(),
            pre_fader.unwrap_or(false),
        )?,
        EditOp::BusSendRemove {
            bus,
            to,
            sequence: seq_id,
        } => Op::SetSend {
            sequence: sequence_or_first(project, seq_id)?.id.clone(),
            target: SendTarget::Bus(edit_id(bus)?),
            change: SendChange::Remove(edit_id(to)?),
        },
        EditOp::BusSendClear {
            bus,
            sequence: seq_id,
        } => Op::SetSend {
            sequence: sequence_or_first(project, seq_id)?.id.clone(),
            target: SendTarget::Bus(edit_id(bus)?),
            change: SendChange::Clear,
        },
        EditOp::TrackFxAdd {
            track,
            fx,
            params,
            index,
            sequence: seq_id,
        } => lower_track_fx_add(
            sequence_or_first(project, seq_id)?,
            catalog,
            track,
            fx,
            params,
            *index,
        )?,
        EditOp::TrackFxSet {
            track,
            index,
            enabled,
            params,
            sequence: seq_id,
        } => lower_track_fx_set(
            sequence_or_first(project, seq_id)?,
            catalog,
            track,
            *index,
            *enabled,
            params,
        )?,
        EditOp::TrackFxRemove {
            track,
            index,
            sequence: seq_id,
        } => Op::TrackFx {
            sequence: sequence_or_first(project, seq_id)?.id.clone(),
            track: edit_id(track)?,
            change: BusFx::Remove { index: *index },
        },
        EditOp::TrackSendSet {
            track,
            to,
            level,
            pre_fader,
            sequence: seq_id,
        } => lower_send_set(
            sequence_or_first(project, seq_id)?,
            catalog,
            SendTarget::Track(edit_id(track)?),
            to,
            level.as_ref(),
            pre_fader.unwrap_or(false),
        )?,
        EditOp::TrackSendRemove {
            track,
            to,
            sequence: seq_id,
        } => Op::SetSend {
            sequence: sequence_or_first(project, seq_id)?.id.clone(),
            target: SendTarget::Track(edit_id(track)?),
            change: SendChange::Remove(edit_id(to)?),
        },
        EditOp::TrackSendClear {
            track,
            sequence: seq_id,
        } => Op::SetSend {
            sequence: sequence_or_first(project, seq_id)?.id.clone(),
            target: SendTarget::Track(edit_id(track)?),
            change: SendChange::Clear,
        },
        // Outlines and values are checked with the rest of the project.
        EditOp::MaskAdd { .. } => lower_mask_add(project, catalog, op)?,
        EditOp::MaskSet {
            clip,
            name,
            outline,
            mode,
            inverted,
            params,
        } => Op::MaskSet {
            clip: edit_id(clip)?,
            name: edit_id(name)?,
            shape: outline_shape(outline)?
                .map(|shape| kept_soft(project, clip, name, outline, shape)),
            mode: mask_mode(mode)?,
            inverted: *inverted,
            params: mask_params(catalog, params, rate_of(project, clip))?,
        },
        EditOp::MaskRemove { clip, name } => Op::MaskRemove {
            clip: edit_id(clip)?,
            name: edit_id(name)?,
        },
        EditOp::Insert {
            media,
            source_in,
            generator,
            frames,
            at,
            tracks,
            ids,
            sequence: id,
            mode,
        }
        | EditOp::Overwrite {
            media,
            source_in,
            generator,
            frames,
            at,
            tracks,
            ids,
            sequence: id,
            mode,
        } => {
            let sequence = sequence_or_first(project, id)?;
            if ids.len() > tracks.len() {
                return Err(invalid("give at most one id per track"));
            }
            let content = placed_content(
                project,
                catalog,
                sequence.rate,
                media,
                generator,
                *source_in,
            )?;
            let overwrite = overwrites(op, mode)?;
            lower_placement(sequence, overwrite, content, tracks, ids, *at, *frames)?
        }
        EditOp::AddMarker {
            at,
            frames,
            id,
            name,
            color,
            note,
            sequence: sequence_id,
        } => lower_add_marker(
            sequence_or_first(project, sequence_id)?,
            *at,
            *frames,
            id,
            name,
            color,
            note,
        )?,
        EditOp::SetMarker {
            marker,
            at,
            frames,
            name,
            note,
            color,
        } => lower_set_marker(project, marker, *at, *frames, name, note, color)?,
        EditOp::RemoveMarker { id } => Op::RemoveMarker { id: edit_id(id)? },
        EditOp::Link { clips } => Op::Link {
            clips: edit_ids(clips)?,
            group: None,
        },
        EditOp::Unlink { clips } => Op::Unlink {
            clips: edit_ids(clips)?,
        },
        EditOp::Attach { clips, to } => Op::Attach {
            clips: edit_ids(clips)?,
            to: edit_id(to)?,
        },
        EditOp::Detach { clips } => Op::Detach {
            clips: edit_ids(clips)?,
        },
        EditOp::SetTrack { .. } => return lower_set_track(project, catalog, op),
        EditOp::AddTrack {
            kind,
            id,
            name,
            sequence: sequence_id,
        } => return lower_add_track(sequence_or_first(project, sequence_id)?, kind, id, name),
        EditOp::RemoveTrack {
            track,
            sequence: seq_id,
        } => Op::RemoveTrack {
            sequence: sequence_or_first(project, seq_id)?.id.clone(),
            track: edit_id(track)?,
        },
        EditOp::AddSequence { .. } => lower_add_sequence(project, op)?,
        EditOp::SetSequence { .. } => lower_set_sequence(project, op)?,
        EditOp::RemoveSequence { sequence } => Op::RemoveSequence {
            sequence: edit_id(sequence)?,
        },
    }])
}

/// The rate of the sequence that holds `clip`, when there is that clip.
fn rate_of(project: &Project, clip: &str) -> Option<Rate> {
    project
        .locate(clip)
        .map(|at| project.sequences[at.sequence].rate)
}

/// The rate of the sequence that holds `clip`, which must be there.
fn clip_rate(project: &Project, clip: &str) -> Result<Rate, RuntimeError> {
    rate_of(project, clip).ok_or_else(|| invalid(format!("no clip `{clip}`")))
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

/// Lower `EditOp::Blade` on `sequence`, the one it names or the first.
fn lower_blade(
    sequence: &Sequence,
    at: i64,
    tracks: &Option<Vec<String>>,
) -> Result<Op, RuntimeError> {
    Ok(Op::Blade {
        sequence: sequence.id.clone(),
        at: sequence.rate.time_of(at),
        tracks: tracks.as_deref().map(edit_ids).transpose()?,
    })
}

/// Lower `EditOp::Extract`: the span `clips` cover, from the earliest start
/// among them to the latest end. They must be in one sequence.
fn lower_extract(project: &Project, clips: &[String]) -> Result<Op, RuntimeError> {
    let mut range: Option<(usize, Time, Time)> = None;
    for clip in clips {
        let at = project
            .locate(clip)
            .ok_or_else(|| invalid(format!("no clip `{clip}`")))?;
        let found = project.clip_at(at);
        let (start, end) = (found.start, found.end());
        range = Some(match range {
            None => (at.sequence, start, end),
            Some((sequence, _, _)) if sequence != at.sequence => {
                return Err(invalid("extract takes clips of one sequence"));
            }
            Some((sequence, from, to)) => (sequence, from.min(start), to.max(end)),
        });
    }
    let (sequence, from, to) = range.ok_or_else(|| invalid("extract needs a clip"))?;
    Ok(Op::Extract {
        sequence: project.sequences[sequence].id.clone(),
        from,
        to,
        tracks: None,
    })
}

/// Lower `EditOp::Set`: each of `props` is a property of the clip's track
/// kind or a parameter of its generator, alongside optional clip flags.
fn lower_set(project: &Project, catalog: &Catalog, op: &EditOp) -> Result<Op, RuntimeError> {
    let EditOp::Set {
        clip,
        props,
        name,
        enabled,
        parent,
        retime,
        angle,
        caption,
    } = op
    else {
        return Err(invalid("expected Set"));
    };
    let at = project
        .locate(clip)
        .ok_or_else(|| invalid(format!("no clip `{clip}`")))?;
    let target = project.clip_at(at);
    let rate = project.sequences[at.sequence].rate;
    let domain = project.sequences[at.sequence].tracks[at.track]
        .kind
        .domain();
    let mut changes = Vec::new();
    for (name, value) in props {
        let prop = domain.and_then(|domain| catalog.prop(domain, name));
        let def = prop
            .or_else(|| match &target.content {
                Content::Generator { fx, .. } => {
                    catalog.fx(fx.as_str()).and_then(|def| def.find(name))
                }
                _ => None,
            })
            .ok_or_else(|| invalid(format!("clip `{clip}` has no property `{name}`")))?;
        let param = param_value(name, def, value, Some(rate))?;
        changes.push(ClipChange::Param(name.clone(), param));
    }
    if let Some(name) = name {
        let name = name.trim();
        changes.push(ClipChange::Name(
            (!name.is_empty()).then(|| name.to_owned()),
        ));
    }
    if let Some(enabled) = *enabled {
        changes.push(ClipChange::Enabled(enabled));
    }
    if let Some(parent) = parent {
        let parent = parent.trim();
        let id = (!parent.is_empty()).then(|| edit_id(parent)).transpose()?;
        changes.push(ClipChange::Parent(id));
    }
    if let Some(retime) = retime {
        let parsed = Retime::from_id(retime.trim())
            .ok_or_else(|| invalid(format!("`{retime}` is not a retime mode")))?;
        changes.push(ClipChange::Retime(parsed));
    }
    if let Some(angle) = angle {
        let angle = angle.trim();
        let id = (!angle.is_empty()).then(|| edit_id(angle)).transpose()?;
        changes.push(ClipChange::Angle(id));
    }
    if let Some(caption) = caption {
        changes.push(ClipChange::Caption(caption.clone()));
    }
    Ok(Op::Set {
        clip: edit_id(clip)?,
        changes,
    })
}

/// Lower `EditOp::Speed`: either a constant ratio string or a keyframed speed ramp.
fn lower_speed(
    project: &Project,
    clip: &str,
    speed: &str,
    ramp: &Option<Vec<SpeedKeySpec>>,
) -> Result<Op, RuntimeError> {
    let parsed = if let Some(keys) = ramp {
        let rate = clip_rate(project, clip)?;
        let ramp_keys: Vec<RampKey> = keys
            .iter()
            .map(|k| {
                let ratio = Ratio::parse(&k.speed).map_err(|e| invalid(e.to_string()))?;
                let interp = match k.interp.as_deref() {
                    None => Interp::Linear,
                    Some(name) => Interp::parse(name)
                        .ok_or_else(|| invalid(format!("`{name}` is not an interpolation")))?,
                };
                Ok(RampKey {
                    at: rate.time_of(k.at),
                    speed: ratio,
                    interp,
                })
            })
            .collect::<Result<Vec<_>, RuntimeError>>()?;
        Speed::ramp(ramp_keys).map_err(invalid)?
    } else {
        Ratio::parse(speed)
            .map_err(|error| invalid(error.to_string()))?
            .into()
    };
    Ok(Op::Speed {
        clip: edit_id(clip)?,
        speed: parsed,
    })
}

fn lower_transition_add(
    project: &Project,
    catalog: &Catalog,
    op: &EditOp,
) -> Result<Op, RuntimeError> {
    let EditOp::TransitionAdd {
        id,
        from,
        to,
        fx,
        frames,
        align,
        params,
    } = op
    else {
        return Err(invalid("expected TransitionAdd"));
    };
    let rate = clip_rate(project, from)?;
    let def = catalog
        .fx(fx)
        .filter(|def| def.kind == FxKind::Transition)
        .ok_or_else(|| invalid(format!("no transition `{fx}`")))?;
    let align = match align.as_deref().map(str::trim) {
        None | Some("") => Align::Center,
        Some(text) => Align::parse(text)
            .ok_or_else(|| invalid(format!("`{text}` is not a transition alignment")))?,
    };
    let params = fx_params(def, params, Some(rate))?
        .into_iter()
        .filter_map(|(name, param)| param.map(|param| (name, param)))
        .collect();
    Ok(Op::AddTransition {
        id: id.as_deref().map(edit_id).transpose()?,
        from: edit_id(from)?,
        to: edit_id(to)?,
        fx: def.id.clone(),
        version: def.version,
        duration: rate.time_of(*frames),
        align,
        params,
    })
}

fn lower_transition_set(
    project: &Project,
    catalog: &Catalog,
    id: &str,
    frames: Option<i64>,
    align: &Option<String>,
    params: &BTreeMap<String, EditParam>,
) -> Result<Op, RuntimeError> {
    let (sequence, transition) = project
        .sequences
        .iter()
        .find_map(|seq| {
            seq.tracks
                .iter()
                .find_map(|track| track.transitions.iter().find(|tr| tr.id == id))
                .map(|tr| (seq, tr))
        })
        .ok_or_else(|| invalid(format!("no transition `{id}`")))?;
    let def = catalog
        .fx(transition.fx.as_str())
        .ok_or_else(|| invalid(format!("no transition `{}`", transition.fx)))?;
    let align = align
        .as_deref()
        .map(|text| {
            Align::parse(text.trim())
                .ok_or_else(|| invalid(format!("`{text}` is not a transition alignment")))
        })
        .transpose()?;
    Ok(Op::SetTransition {
        id: edit_id(id)?,
        duration: frames.map(|f| sequence.rate.time_of(f)),
        align,
        params: fx_params(def, params, Some(sequence.rate))?,
    })
}

fn lower_bus_set(project: &Project, catalog: &Catalog, op: &EditOp) -> Result<Op, RuntimeError> {
    let EditOp::BusSet {
        bus,
        sequence: seq_id,
        name,
        to,
        params,
    } = op
    else {
        return Err(invalid("expected BusSet"));
    };
    let sequence = sequence_or_first(project, seq_id)?;
    let mut parsed_params = Vec::new();
    for (key, value) in params {
        let def = catalog
            .prop(Domain::Audio, key)
            .ok_or_else(|| invalid(format!("audio bus `{bus}` has no property `{key}`")))?;
        let param = param_value(key, def, value, Some(sequence.rate))?;
        parsed_params.push((key.clone(), param));
    }
    let name = name
        .as_deref()
        .map(|s| (!s.trim().is_empty()).then(|| s.trim().to_owned()));
    let to = to
        .as_deref()
        .map(|s| {
            let s = s.trim();
            (!s.is_empty()).then(|| edit_id(s)).transpose()
        })
        .transpose()?;
    Ok(Op::SetBus {
        sequence: sequence.id.clone(),
        bus: edit_id(bus)?,
        change: BusChange {
            name,
            to,
            params: parsed_params,
        },
    })
}

fn lower_bus_fx_add(
    sequence: &Sequence,
    catalog: &Catalog,
    bus: &str,
    fx: &str,
    params: &BTreeMap<String, EditParam>,
    index: Option<usize>,
) -> Result<Op, RuntimeError> {
    let def = catalog
        .fx(fx)
        .ok_or_else(|| invalid(format!("no effect `{fx}`")))?;
    let params = fx_params(def, params, Some(sequence.rate))?
        .into_iter()
        .filter_map(|(name, param)| param.map(|param| (name, param)))
        .collect();
    Ok(Op::BusFx {
        sequence: sequence.id.clone(),
        bus: edit_id(bus)?,
        change: BusFx::Add {
            effect: Effect {
                fx: def.id.clone(),
                version: def.version,
                enabled: true,
                params,
            },
            index,
        },
    })
}

fn lower_bus_fx_set(
    sequence: &Sequence,
    catalog: &Catalog,
    bus: &str,
    index: usize,
    enabled: Option<bool>,
    params: &BTreeMap<String, EditParam>,
) -> Result<Op, RuntimeError> {
    let effect = sequence
        .bus(bus)
        .and_then(|found| found.effects.get(index))
        .ok_or_else(|| invalid(format!("bus `{bus}` has no effect {index}")))?;
    let def = catalog
        .fx(effect.fx.as_str())
        .ok_or_else(|| invalid(format!("no effect `{}`", effect.fx)))?;
    Ok(Op::BusFx {
        sequence: sequence.id.clone(),
        bus: edit_id(bus)?,
        change: BusFx::Set {
            index,
            enabled,
            params: fx_params(def, params, Some(sequence.rate))?,
        },
    })
}

fn lower_track_fx_add(
    sequence: &Sequence,
    catalog: &Catalog,
    track: &str,
    fx: &str,
    params: &BTreeMap<String, EditParam>,
    index: Option<usize>,
) -> Result<Op, RuntimeError> {
    let def = catalog
        .fx(fx)
        .ok_or_else(|| invalid(format!("no effect `{fx}`")))?;
    let params = fx_params(def, params, Some(sequence.rate))?
        .into_iter()
        .filter_map(|(name, param)| param.map(|param| (name, param)))
        .collect();
    Ok(Op::TrackFx {
        sequence: sequence.id.clone(),
        track: edit_id(track)?,
        change: BusFx::Add {
            effect: Effect {
                fx: def.id.clone(),
                version: def.version,
                enabled: true,
                params,
            },
            index,
        },
    })
}

fn lower_track_fx_set(
    sequence: &Sequence,
    catalog: &Catalog,
    track: &str,
    index: usize,
    enabled: Option<bool>,
    params: &BTreeMap<String, EditParam>,
) -> Result<Op, RuntimeError> {
    let effect = sequence
        .track(track)
        .and_then(|found| found.effects.get(index))
        .ok_or_else(|| invalid(format!("track `{track}` has no effect {index}")))?;
    let def = catalog
        .fx(effect.fx.as_str())
        .ok_or_else(|| invalid(format!("no effect `{}`", effect.fx)))?;
    Ok(Op::TrackFx {
        sequence: sequence.id.clone(),
        track: edit_id(track)?,
        change: BusFx::Set {
            index,
            enabled,
            params: fx_params(def, params, Some(sequence.rate))?,
        },
    })
}

fn lower_send_set(
    sequence: &Sequence,
    catalog: &Catalog,
    target: SendTarget,
    to: &str,
    level: Option<&EditParam>,
    pre_fader: bool,
) -> Result<Op, RuntimeError> {
    let level = match level {
        Some(value) => {
            let def = catalog
                .prop(Domain::Audio, "gain")
                .ok_or_else(|| invalid("audio gain definition missing"))?;
            param_value("level", def, value, Some(sequence.rate))?
                .unwrap_or_else(|| Param::Static(Value::Number(-12.0)))
        }
        None => Param::Static(Value::Number(-12.0)),
    };
    Ok(Op::SetSend {
        sequence: sequence.id.clone(),
        target,
        change: SendChange::Set(AudioSend {
            to: edit_id(to)?,
            level,
            pre_fader,
        }),
    })
}

/// Lower `EditOp::FxAdd` of the effect `fx`.
fn lower_fx_add(
    project: &Project,
    catalog: &Catalog,
    clip: &str,
    fx: &str,
    params: &BTreeMap<String, EditParam>,
    index: Option<usize>,
) -> Result<Op, RuntimeError> {
    let def = catalog
        .fx(fx)
        .ok_or_else(|| invalid(format!("no effect `{fx}`")))?;
    let params = fx_params(def, params, rate_of(project, clip))?
        .into_iter()
        .filter_map(|(name, param)| param.map(|param| (name, param)))
        .collect();
    Ok(Op::FxAdd {
        clip: edit_id(clip)?,
        effect: Effect {
            fx: def.id.clone(),
            version: def.version,
            enabled: true,
            params,
        },
        index,
    })
}

/// Lower `EditOp::FxSet` on the effect at `index` of `clip`.
fn lower_fx_set(
    project: &Project,
    catalog: &Catalog,
    clip: &str,
    index: usize,
    enabled: Option<bool>,
    params: &BTreeMap<String, EditParam>,
) -> Result<Op, RuntimeError> {
    let effect = project
        .clip(clip)
        .and_then(|found| found.effects.get(index))
        .ok_or_else(|| invalid(format!("clip `{clip}` has no effect {index}")))?;
    let def = catalog
        .fx(effect.fx.as_str())
        .ok_or_else(|| invalid(format!("no effect `{}`", effect.fx)))?;
    Ok(Op::FxSet {
        clip: edit_id(clip)?,
        index,
        enabled,
        params: fx_params(def, params, rate_of(project, clip))?,
    })
}

/// Lower `EditOp::MaskAdd`: the mask added to `clip`, with its mode,
/// inversion, and properties, else their defaults.
fn lower_mask_add(project: &Project, catalog: &Catalog, op: &EditOp) -> Result<Op, RuntimeError> {
    let EditOp::MaskAdd {
        clip,
        name,
        outline,
        mode,
        inverted,
        params,
        index,
    } = op
    else {
        return Err(invalid("expected MaskAdd"));
    };
    let name = match name {
        Some(name) => edit_id(name)?,
        None => new_mask_name(project, clip)?,
    };
    let shape =
        outline_shape(outline)?.ok_or_else(|| invalid("a mask needs rect, ellipse, or points"))?;
    let mask = Mask {
        name,
        shape,
        mode: mask_mode(mode)?.unwrap_or_default(),
        inverted: inverted.unwrap_or(false),
        params: mask_params(catalog, params, rate_of(project, clip))?
            .into_iter()
            .filter_map(|(name, param)| param.map(|param| (name, param)))
            .collect(),
    };
    Ok(Op::MaskAdd {
        clip: edit_id(clip)?,
        mask,
        index: *index,
    })
}

/// What an insert or overwrite places in each clip it makes: `media` from
/// frame `source_in` of it, or `generator`, its keyframes counting frames
/// of `rate`, the sequence's.
fn placed_content(
    project: &Project,
    catalog: &Catalog,
    rate: Rate,
    media: &Option<String>,
    generator: &Option<GeneratorSpec>,
    source_in: i64,
) -> Result<Content, RuntimeError> {
    Ok(match (media, generator) {
        (Some(media), None) => {
            let found = project
                .media(media)
                .ok_or_else(|| invalid(format!("no media `{media}`")))?;
            Content::Media {
                media: found.id.clone(),
                source_in: found.rate.time_of(source_in),
                speed: Ratio::ONE.into(),
            }
        }
        (None, Some(generator)) => {
            if source_in != 0 {
                return Err(invalid("a generator has no source in point"));
            }
            generator_content(catalog, generator, rate)?
        }
        (Some(_), Some(_)) => {
            return Err(invalid("place media or a generator, not both"));
        }
        (None, None) => return Err(invalid("give the media or the generator to place")),
    })
}

/// Whether `op`, an insert or overwrite, overwrites: as `mode` says, else
/// as `op` is named.
fn overwrites(op: &EditOp, mode: &Option<String>) -> Result<bool, RuntimeError> {
    Ok(match mode.as_deref().map(str::trim) {
        None => matches!(op, EditOp::Overwrite { .. }),
        Some("insert") => false,
        Some("overwrite") => true,
        Some(other) => {
            return Err(invalid(format!(
                "`{other}` is not an edit mode; use insert or overwrite"
            )))
        }
    })
}

/// Lower an insert, or an overwrite when `overwrite`, of `content` on
/// `tracks` of `sequence`: one clip a track, with the id `ids` gives it,
/// `frames` long from frame `at`.
fn lower_placement(
    sequence: &Sequence,
    overwrite: bool,
    content: Content,
    tracks: &[String],
    ids: &[String],
    at: i64,
    frames: i64,
) -> Result<Op, RuntimeError> {
    let mut targets = Vec::new();
    for (index, track) in tracks.iter().enumerate() {
        let mut clip = NewClip::new(content.clone());
        clip.id = ids.get(index).map(|id| edit_id(id)).transpose()?;
        targets.push((edit_id(track)?, clip));
    }
    let (at, duration) = (sequence.rate.time_of(at), sequence.rate.time_of(frames));
    Ok(if !overwrite {
        Op::Insert {
            sequence: sequence.id.clone(),
            at,
            duration,
            targets,
        }
    } else {
        Op::Overwrite {
            sequence: sequence.id.clone(),
            at,
            duration,
            targets,
        }
    })
}

/// Lower `EditOp::AddMarker` on `sequence`, the one it names or the first.
fn lower_add_marker(
    sequence: &Sequence,
    at: i64,
    frames: i64,
    id: &Option<String>,
    name: &Option<String>,
    color: &Option<String>,
    note: &Option<String>,
) -> Result<Op, RuntimeError> {
    Ok(Op::AddMarker {
        sequence: sequence.id.clone(),
        id: id.as_deref().map(edit_id).transpose()?,
        at: sequence.rate.time_of(at),
        duration: sequence.rate.time_of(frames),
        name: name.clone(),
        color: color
            .as_deref()
            .map(|color| {
                MarkerColor::parse(color)
                    .ok_or_else(|| invalid(format!("`{color}` is not a marker color")))
            })
            .transpose()?,
        note: note.clone(),
    })
}

/// Lower `EditOp::SetMarker` on `marker`, in the sequence that holds it.
fn lower_set_marker(
    project: &Project,
    marker: &str,
    at: Option<i64>,
    frames: Option<i64>,
    name: &Option<String>,
    note: &Option<String>,
    color: &Option<String>,
) -> Result<Op, RuntimeError> {
    let sequence = project
        .sequences
        .iter()
        .find(|sequence| sequence.marker(marker).is_some())
        .ok_or_else(|| invalid(format!("no marker `{marker}`")))?;
    // Blank text clears; absent text leaves what is there.
    let text = |text: &Option<String>| {
        text.as_ref()
            .map(|text| (!text.trim().is_empty()).then(|| text.clone()))
    };
    let color = match color.as_deref().map(str::trim) {
        None => None,
        Some("") => Some(None),
        Some(color) => {
            Some(Some(MarkerColor::parse(color).ok_or_else(|| {
                invalid(format!("`{color}` is not a marker color"))
            })?))
        }
    };
    Ok(Op::SetMarker {
        id: edit_id(marker)?,
        change: MarkerChange {
            at: at.map(|at| sequence.rate.time_of(at)),
            duration: frames.map(|frames| sequence.rate.time_of(frames)),
            name: text(name),
            color,
            note: text(note),
        },
    })
}

/// Lower `EditOp::SetTrack` on `track` of `sequence`: its switches, name, bus,
/// solo, audio params, and its role and sync lock, are kernel operations of their own.
fn lower_set_track(
    project: &Project,
    catalog: &Catalog,
    op: &EditOp,
) -> Result<Vec<Op>, RuntimeError> {
    let EditOp::SetTrack {
        track,
        sequence: id,
        name,
        bus,
        enabled,
        locked,
        muted,
        solo,
        params,
        role,
        sync_locked,
    } = op
    else {
        return Err(invalid("expected SetTrack"));
    };
    let sequence = sequence_or_first(project, id)?;
    let (seq_id, rate) = (sequence.id.clone(), sequence.rate);
    let track_id = edit_id(track)?;
    let parsed_name = name
        .as_deref()
        .map(|s| (!s.trim().is_empty()).then(|| s.trim().to_owned()));
    let parsed_bus = bus
        .as_deref()
        .map(|s| {
            let s = s.trim();
            (!s.is_empty()).then(|| edit_id(s)).transpose()
        })
        .transpose()?;
    let mut parsed_params = Vec::new();
    for (key, value) in params {
        let def = catalog
            .prop(Domain::Audio, key)
            .ok_or_else(|| invalid(format!("audio track `{track}` has no property `{key}`")))?;
        let param = param_value(key, def, value, Some(rate))?;
        parsed_params.push((key.clone(), param));
    }
    let switches = TrackChange {
        bus: parsed_bus,
        name: parsed_name,
        enabled: *enabled,
        locked: *locked,
        muted: *muted,
        solo: *solo,
        params: parsed_params,
    };
    let roles = TrackRoleChange {
        role: role
            .as_deref()
            .map(|role| track_role(role).map_err(invalid))
            .transpose()?,
        sync_locked: *sync_locked,
    };
    let mut ops = Vec::new();
    // An op that names nothing to change still names the track,
    // which must exist, as `set-track` always has.
    if switches != TrackChange::default() || roles == TrackRoleChange::default() {
        ops.push(Op::SetTrack {
            sequence: seq_id.clone(),
            track: track_id.clone(),
            change: switches,
        });
    }
    if roles != TrackRoleChange::default() {
        ops.push(Op::SetTrackRole {
            sequence: seq_id,
            track: track_id,
            change: roles,
        });
    }
    Ok(ops)
}

/// Lower `EditOp::AddTrack` to `sequence`, and the name it gives the track.
fn lower_add_track(
    sequence: &Sequence,
    kind: &str,
    id: &Option<String>,
    name: &Option<String>,
) -> Result<Vec<Op>, RuntimeError> {
    let kind =
        TrackKind::parse(kind).ok_or_else(|| invalid(format!("`{kind}` is not a track kind")))?;
    let id = match id {
        Some(id) => edit_id(id)?,
        None => new_track_id(sequence, kind),
    };
    let mut ops = vec![Op::AddTrack {
        sequence: sequence.id.clone(),
        id: id.clone(),
        kind,
        index: None,
    }];
    if let Some(name) = name {
        ops.push(Op::SetTrack {
            sequence: sequence.id.clone(),
            track: id,
            change: TrackChange {
                name: Some(Some(name.clone())),
                ..TrackChange::default()
            },
        });
    }
    Ok(ops)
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
        buses: Vec::new(),
        tracks: Vec::new(),
        markers: Vec::new(),
        world: None,
        warp: None,
        tempo: None,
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
        tempo,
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
    let empty =
        target.tracks.iter().all(|track| track.clips.is_empty()) && target.markers.is_empty();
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
    let tempo = match tempo {
        None => None,
        Some(EditTempo::Clear { clear }) => {
            if !clear {
                return Err(invalid("tempo clear must be true"));
            }
            Some(None)
        }
        Some(EditTempo::Bpm(bpm)) => {
            if !bpm.is_finite() || *bpm <= 0.0 {
                return Err(invalid(format!("invalid tempo bpm `{bpm}`")));
            }
            Some(Some(TempoSpec::constant(*bpm)))
        }
        Some(EditTempo::Points { points }) => {
            if points.is_empty() {
                return Err(invalid("tempo points cannot be empty"));
            }
            let pts: Vec<TempoPoint> = points
                .iter()
                .map(|pt| TempoPoint {
                    beat: pt.beat,
                    bpm: pt.bpm,
                })
                .collect();
            Some(Some(TempoSpec { points: pts }))
        }
    };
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
            tempo,
            warp,
        },
    })
}

/// An effect's parameters: a static value or keyframes each (see
/// `edit_param`), or `None` (for `null`) to restore the default.
/// Keyframes count frames of `rate`, the rate of the clip's sequence.
fn fx_params(
    def: &FxDef,
    params: &BTreeMap<String, EditParam>,
    rate: Option<Rate>,
) -> Result<Vec<(String, Option<Param>)>, RuntimeError> {
    params
        .iter()
        .map(|(name, value)| {
            let param = def
                .find(name)
                .ok_or_else(|| invalid(format!("`{}` has no parameter `{name}`", def.id)))?;
            let value = param_value(name, param, value, rate)?;
            if def.domain == Domain::Audio {
                sound_keyframes(def.id.as_str(), name, value.as_ref())?;
            }
            Ok((name.clone(), value))
        })
        .collect()
}

/// A property or parameter value a typed op gives: `None` for `null`, which
/// restores the default, else a static value or keyframes. `rate` is the
/// rate of the clip's sequence, or `None` when there is no such clip.
fn param_value(
    name: &str,
    def: &ParamDef,
    value: &EditParam,
    rate: Option<Rate>,
) -> Result<Option<Param>, RuntimeError> {
    if value.is_default() {
        return Ok(None);
    }
    let keyed = value.is_keyed();
    if keyed && !def.animatable {
        return Err(invalid(format!("`{name}` cannot be animated")));
    }
    let param = match rate {
        Some(rate) => edit_param(&def.ty, value, rate),
        None if keyed => return Err(invalid("keyframes need a clip to count frames on")),
        None => static_param(&def.ty, value),
    };
    param.map(Some).ok_or_else(|| {
        invalid(if keyed {
            format!(
                "`{name}` keyframes are {{\"keys\": [{{\"at\": <frame>, \"value\": <{}>, \
                 \"interp\": {}}}]}}, at least one, at whole frames",
                def.ty.name(),
                Interp::ALL.map(Interp::name).join("|"),
            )
        } else {
            format!("`{name}` expects a {}", def.ty.name())
        })
    })
}

/// Refuse keyframes on the parameters of the sound effect `fx` that the mixer
/// cannot move without a click; it follows keyframes on every other, as on
/// gain and pan. An edit that makes them is refused here, with the reason,
/// before it lands.
///
/// An echo is read a whole number of samples back and plays from a level of
/// 0.01 up, so one that moves or comes in does so by a step (`audio.delay`,
/// the size of `audio.reverb`). The limiter has already set its gain for the
/// peaks it holds when its limit changes. The low cut of `audio.eq` is off at
/// 0 and starts afresh above it, so its keyframes stay above 0.
fn sound_keyframes(fx: &str, name: &str, param: Option<&Param>) -> Result<(), RuntimeError> {
    let Some(Param::Animated(keys)) = param else {
        return Ok(());
    };
    let why = match (fx, name) {
        ("audio.delay", _) => "an echo that moves or comes in clicks",
        ("audio.reverb", "size") => "a reflection that moves clicks",
        ("audio.limiter", "limit_db") => "peaks already looked at would pass a limit that falls",
        ("audio.eq", "lowcut_hz") => {
            let reaches_off = keys.iter().any(|key| {
                key.value.as_number().is_none_or(|hertz| hertz <= 0.0)
                    || matches!(key.interp, Interp::Bezier(curve) if curve.overshoots())
            });
            if reaches_off {
                return Err(invalid(
                    "`audio.eq` lowcut_hz keyframes stay above 0, with no curve that \
                     overshoots: the low cut turning on or off clicks",
                ));
            }
            return Ok(());
        }
        _ => return Ok(()),
    };
    Err(invalid(format!("`{fx}` {name} cannot be animated: {why}")))
}

/// The largest keyframe offset a typed op takes, in frames: well past any
/// clip, and far inside what a time holds.
const MAX_KEY_FRAMES: i64 = 1 << 30;

/// A parameter of type `ty` from an [`EditParam`]: a static value, or its
/// keys, however they are written ([`EditParam::keys`]). A key's `at` counts
/// whole frames of `rate` (the clip's sequence) from the clip's first frame,
/// as the model keeps keyframes clip-relative, up to [`MAX_KEY_FRAMES`]
/// either way; its `interp` says how the value moves toward the next key.
/// Keys are put in time order; two at one frame are refused when the edit
/// is checked. `None` for anything else.
fn edit_param(ty: &ParamType, value: &EditParam, rate: Rate) -> Option<Param> {
    if !value.is_keyed() {
        return static_param(ty, value);
    }
    let mut keys = value
        .keys()?
        .iter()
        .map(|key| {
            if key.at.unsigned_abs() > MAX_KEY_FRAMES.unsigned_abs() {
                return None;
            }
            Some(Keyframe {
                at: rate.time_of(key.at),
                value: json_value(ty, &key.value)?,
                interp: key.interp,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    if keys.is_empty() {
        return None;
    }
    keys.sort_by_key(|key| key.at);
    Some(Param::Animated(keys))
}

/// One value of type `ty` throughout.
fn static_param(ty: &ParamType, value: &EditParam) -> Option<Param> {
    match value {
        EditParam::Value(value) => json_value(ty, value).map(Param::Static),
        EditParam::Default | EditParam::Keyed(_) => None,
    }
}

fn json_value(ty: &ParamType, value: &Json) -> Option<Value> {
    Some(match (ty, value) {
        (ParamType::Number | ParamType::Time, Json::Number(n)) => Value::Number(n.as_f64()?),
        (ParamType::Bool, Json::Bool(b)) => Value::Bool(*b),
        (
            ParamType::Text
            | ParamType::File(_)
            | ParamType::Track
            | ParamType::Sound
            | ParamType::Mask
            | ParamType::Features
            // A time given as text names a marker to land on.
            | ParamType::Time,
            Json::String(s),
        ) => Value::Text(s.clone()),
        (ParamType::Enum(_), Json::String(s)) => Value::Enum(s.clone()),
        (ParamType::Color, Json::String(s)) => Value::Color(gauge_model::Rgba::parse(s)?),
        _ => return None,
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
