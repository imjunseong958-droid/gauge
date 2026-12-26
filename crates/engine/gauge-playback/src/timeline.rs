use crate::preview::{FindingSeverity, PreviewMode, PreviewPlan, PreviewRange, PreviewReason};
use crate::PlaybackError;
use gauge_compose::CompiledWorldsheet;
use gauge_model::program::ProgramError;
use gauge_model::{
    Catalog, Clip, Content, Domain, Effect, Id, Mask, Param, Project, Rate, Sequence, Time,
    TimeChain, TimeMap, TrackKind, Value,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

/// Nested sequences deeper than this are not played natively.
const MAX_NESTING: usize = 16;

/// Whether a clip shows picture or plays sound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClipKind {
    Video,
    Audio,
}

/// An inline caption cue in timeline coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptionCue {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Source metadata needed by the playback backend.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaybackSource {
    pub id: String,
    pub path: PathBuf,
    pub duration: Option<f64>,
    /// The rate its frames are counted at.
    pub rate: Rate,
    pub has_audio: bool,
    pub subtitles: Vec<PathBuf>,
}

/// A source-backed clip normalized for playback: the part of a media clip the program plays,
/// where it plays it.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaybackClip {
    pub id: String,
    pub track_id: String,
    pub track_kind: ClipKind,
    pub source_id: String,
    pub timeline_start: f64,
    pub duration: f64,
    pub volume: f32,
    pub track_muted: bool,
    /// Raster effects run on each picture, in stack order; empty for sound.
    pub effects: Vec<Effect>,
    /// Masks that cut each picture before its effects run; empty for sound.
    pub masks: Vec<Mask>,
    /// The picture size the effects measure against: the media's.
    pub layer: (u32, u32),
    /// The seed of its random effects, as a bake uses.
    pub seed: u32,
    /// The part of the program it plays over, `[from, to)`.
    span: (Time, Time),
    /// How the program's time maps onto the media's: down the clips holding the sequence the
    /// clip is in, and by the clip itself.
    plays: TimeChain<'static>,
}

impl PlaybackClip {
    /// Where the clip ends in the program, from its span: the start and length added in
    /// seconds can land a hair past a cut, and take in the next frame.
    pub fn timeline_end(&self) -> f64 {
        self.span.1.seconds()
    }

    pub fn contains(&self, timeline_time: f64) -> bool {
        timeline_time.is_finite()
            && timeline_time >= self.timeline_start
            && timeline_time < self.timeline_end()
    }

    /// The second of its media the clip plays at `timeline_time`, kept within the part of the
    /// program it plays over.
    pub fn source_time_at(&self, timeline_time: f64) -> f64 {
        let at = Time::from_seconds(timeline_time).unwrap_or(self.span.0);
        self.plays
            .apply(at.clamp(self.span.0, self.span.1))
            .seconds()
    }

    /// The frame of its media, at the media's `rate`, the clip shows at `at` of the program:
    /// the one the compositor draws there.
    pub fn source_frame_at(&self, at: Time, rate: Rate) -> i64 {
        self.plays.frame(at, rate).max(0)
    }

    /// Map a source timestamp back into this clip's timeline interval.
    pub fn timeline_time_for_source(&self, source_time: f64) -> f64 {
        Time::from_seconds(source_time)
            .map_or(self.timeline_start, |source| {
                self.plays.played_at(source).seconds()
            })
            .clamp(self.timeline_start, self.timeline_end())
    }

    /// The clip's own time at `at` of the program, where its keyframes are read.
    pub(crate) fn clip_time_at(&self, at: Time) -> Time {
        self.plays
            .last_clip()
            .map_or(Time::ZERO, |clip| clip.time(self.plays.own(at)))
    }

    /// The clip's own time where it plays second `source_time` of its media.
    pub(crate) fn clip_time_of_source(&self, source_time: f64) -> Time {
        match (self.plays.last_clip(), Time::from_seconds(source_time)) {
            (Some(own), Some(source)) => own.time(own.played_at(source)),
            _ => Time::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ClipIndexEntry {
    clip_index: usize,
    start: f64,
    end: f64,
}

/// Immutable playback plan derived from a `gauge-model` project.
///
/// The plan is deliberately separate from the project: it contains only the
/// resolved media data required by a decoder and can be moved to a worker
/// thread without giving that worker ownership of project state. It plays
/// the first sequence: the topmost picture as cuts, and the sound as a
/// render mixes it. [`preview_plan`] says when that is not the whole
/// program.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaybackTimeline {
    pub fps: f64,
    /// The rate `fps` is of, which the program's frames are counted at.
    rate: Rate,
    pub width: u32,
    pub height: u32,
    pub duration: f64,
    sources: Vec<PlaybackSource>,
    clips: Vec<PlaybackClip>,
    captions: Vec<CaptionCue>,
    pub subtitles: Vec<PathBuf>,
    source_indices: HashMap<String, usize>,
    caption_prefix_max_end: Vec<f64>,
    clip_index: Vec<ClipIndexEntry>,
    clip_prefix_max_end: Vec<f64>,
    /// The program compiled once, which its sound and pictures are played from: `None` for a
    /// project without a sequence, which plays nothing.
    plan: Planned,
}

/// A program's plan. It is made from the timeline's project and sequence, so timelines that are
/// the same in those have the same.
#[derive(Clone, Debug)]
struct Planned(Option<Arc<CompiledWorldsheet>>);

impl PartialEq for Planned {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl PlaybackTimeline {
    /// Sources resolved by this immutable playback plan.
    pub fn sources(&self) -> &[PlaybackSource] {
        &self.sources
    }

    /// Clips in their original project order, which defines overlap priority.
    pub fn clips(&self) -> &[PlaybackClip] {
        &self.clips
    }

    /// The program's frame showing at `seconds`, as the compositor counts it when it draws
    /// the picture ([`crate::drawn`]).
    pub(crate) fn frame_at(&self, seconds: f64) -> i64 {
        frame_at(self.rate, seconds).max(0)
    }

    /// When the program's frame after the one showing at `seconds` starts. A time stepped on
    /// by this lands on each frame's start, and on a cut there, where one stepped on by adding
    /// a frame's length in seconds drifts a hair to either side.
    pub(crate) fn next_frame_start(&self, seconds: f64) -> f64 {
        self.rate.time_of(self.frame_at(seconds) + 1).seconds()
    }

    /// The rate the program's frames are counted at.
    pub(crate) fn rate(&self) -> Rate {
        self.rate
    }

    /// The program's sound, as a render mixes it: `None` for one the mixer cannot mix, which
    /// plays silence.
    pub(crate) fn sounds(&self) -> Option<gauge_audio::Program> {
        self.plan()?.sound().ok()
    }

    /// The program compiled once, which it plays: `None` for a project without a sequence.
    pub(crate) fn plan(&self) -> Option<&CompiledWorldsheet> {
        self.plan.0.as_deref()
    }

    /// The program's sound with only the audio tracks `solo` heard; the
    /// whole mix when `solo` names none of them (see
    /// [`crate::mix::soloed_sounds`]).
    pub(crate) fn soloed_sounds(&self, solo: &[Id]) -> Option<gauge_audio::Program> {
        let plan = self.plan()?;
        if solo.is_empty() {
            return self.sounds();
        }
        crate::mix::soloed_sounds(plan, solo).unwrap_or_else(|| self.sounds())
    }

    /// Build a playback plan from the first sequence of a validated project.
    /// A project without a sequence plays nothing.
    pub fn from_project(project: &Project) -> Result<Self, PlaybackError> {
        Self::from_project_sequence(project, None)
    }

    /// Build a playback plan from `sequence_id` (or the first sequence when `None`).
    pub fn from_project_sequence(
        project: &Project,
        sequence_id: Option<&str>,
    ) -> Result<Self, PlaybackError> {
        Self::from_project_sequence_with_catalog(project, Catalog::builtin(), sequence_id)
    }

    /// [`Self::from_project_sequence`] using an explicit `catalog`.
    pub fn from_project_sequence_with_catalog(
        project: &Project,
        catalog: &Catalog,
        sequence_id: Option<&str>,
    ) -> Result<Self, PlaybackError> {
        Self::compiled_in_dir(project, Arc::new(catalog.clone()), sequence_id, None)
    }

    /// [`Self::from_project_sequence_with_catalog`] resolving relative audio/MIDI/patch/foley
    /// sidecars against `base_dir`.
    pub fn from_project_sequence_in_dir(
        project: &Project,
        catalog: &Catalog,
        sequence_id: Option<&str>,
        base_dir: Option<&std::path::Path>,
    ) -> Result<Self, PlaybackError> {
        Self::compiled_in_dir(
            project,
            Arc::new(catalog.clone()),
            sequence_id,
            base_dir.map(std::path::Path::to_path_buf),
        )
    }

    /// The playback plan of `sequence_id` of `project` (the first sequence when `None`, or when
    /// it names none), compiled once ([`CompiledWorldsheet`]) for its sound and its pictures,
    /// resolving relative sidecars against `base_dir` when set.
    pub(crate) fn compiled_in_dir(
        project: &Project,
        catalog: Arc<Catalog>,
        sequence_id: Option<&str>,
        base_dir: Option<std::path::PathBuf>,
    ) -> Result<Self, PlaybackError> {
        let sequence = sequence_id
            .and_then(|id| project.sequence(id))
            .or_else(|| project.sequences.first());
        let plan = match sequence {
            Some(sequence) => Some(
                CompiledWorldsheet::compile_shared_in_dir(
                    Arc::new(project.clone()),
                    catalog,
                    Some(sequence.id.as_str()),
                    base_dir,
                )
                .map_err(|error| PlaybackError::InvalidProject(error.to_string()))?,
            ),
            None => None,
        };
        Ok(Self::of(project, plan.map(Arc::new)))
    }

    /// The playback plan of the program `plan` compiled ([`CompiledWorldsheet`]).
    pub fn from_worldsheet(plan: Arc<CompiledWorldsheet>) -> Self {
        Self::of(&Arc::clone(plan.project()), Some(plan))
    }

    /// The playback plan of `project`, whose program `plan` is: `None` for a project without a
    /// sequence, which plays nothing.
    fn of(project: &Project, plan: Option<Arc<CompiledWorldsheet>>) -> Self {
        let sequence = plan.as_deref().map(CompiledWorldsheet::sequence);
        let sources: Vec<PlaybackSource> = project
            .media
            .iter()
            .map(|media| PlaybackSource {
                id: media.id.to_string(),
                path: PathBuf::from(&media.path),
                duration: Some(media.duration.seconds()),
                rate: media.rate,
                has_audio: media.audio.is_some(),
                subtitles: Vec::new(),
            })
            .collect();
        let mut flattener = Flattener {
            project,
            clips: Vec::new(),
            captions: Vec::new(),
            holders: Vec::new(),
        };
        let duration = sequence.map_or(Time::ZERO, Sequence::duration);
        if let Some(sequence) = sequence {
            flattener.sequence(sequence, Time::ZERO, duration, Time::ZERO, false);
        }
        let Flattener {
            clips,
            mut captions,
            ..
        } = flattener;
        captions.sort_by(|left, right| left.start.total_cmp(&right.start));

        let caption_prefix_max_end = captions
            .iter()
            .scan(f64::NEG_INFINITY, |max_end, cue| {
                *max_end = (*max_end).max(cue.end);
                Some(*max_end)
            })
            .collect();
        let source_indices = sources
            .iter()
            .enumerate()
            .map(|(index, source)| (source.id.clone(), index))
            .collect();
        let mut clip_index: Vec<_> = clips
            .iter()
            .enumerate()
            .map(|(clip_index, clip)| ClipIndexEntry {
                clip_index,
                start: clip.timeline_start,
                end: clip.timeline_end(),
            })
            .collect();
        clip_index.sort_by(|left, right| {
            left.start
                .total_cmp(&right.start)
                .then(left.clip_index.cmp(&right.clip_index))
        });
        let clip_prefix_max_end = clip_index
            .iter()
            .scan(f64::NEG_INFINITY, |max_end, entry| {
                *max_end = (*max_end).max(entry.end);
                Some(*max_end)
            })
            .collect();
        let (width, height) = plan
            .as_deref()
            .map_or((1920, 1080), CompiledWorldsheet::size);
        // A program a render cannot mix plays no sound; the preview plan
        // says why. The mixer plays a clip that ramps as it is, with its
        // pitch kept, as a render does.
        if let Some(Err(error)) = plan.as_deref().map(CompiledWorldsheet::sound) {
            log::warn!("the program plays no sound: {error}");
        }
        let rate = sequence.map_or(Rate::FPS_30, |sequence| sequence.rate);
        Self {
            fps: rate.fps(),
            rate,
            width,
            height,
            duration: duration.seconds(),
            sources,
            clips,
            captions,
            subtitles: Vec::new(),
            source_indices,
            caption_prefix_max_end,
            clip_index,
            clip_prefix_max_end,
            plan: Planned(plan),
        }
    }

    /// Resolve the active video clip without cloning media metadata. Decoder
    /// workers use this on every frame.
    pub(crate) fn video_at_ref(
        &self,
        timeline_time: f64,
    ) -> Option<(&PlaybackClip, &PlaybackSource)> {
        let entry = self
            .indexed_entries_at(timeline_time)?
            .filter(|entry| self.clips[entry.clip_index].track_kind == ClipKind::Video)
            .max_by_key(|entry| entry.clip_index)?;
        let clip = &self.clips[entry.clip_index];
        let source = self
            .source_indices
            .get(&clip.source_id)
            .and_then(|index| self.sources.get(*index))?;
        Some((clip, source))
    }

    pub(crate) fn video_at_indices(&self, timeline_time: f64) -> Option<(usize, usize)> {
        let entry = self
            .indexed_entries_at(timeline_time)?
            .filter(|entry| self.clips[entry.clip_index].track_kind == ClipKind::Video)
            .max_by_key(|entry| entry.clip_index)?;
        let source_index = self
            .source_indices
            .get(&self.clips[entry.clip_index].source_id)
            .copied()?;
        Some((entry.clip_index, source_index))
    }

    pub fn next_video_start_after(&self, timeline_time: f64) -> Option<f64> {
        if !timeline_time.is_finite() {
            return None;
        }
        let first = self
            .clip_index
            .partition_point(|entry| entry.start <= timeline_time);
        self.clip_index[first..]
            .iter()
            .find(|entry| self.clips[entry.clip_index].track_kind == ClipKind::Video)
            .map(|entry| entry.start)
    }

    fn indexed_entries_at(
        &self,
        timeline_time: f64,
    ) -> Option<impl Iterator<Item = &ClipIndexEntry>> {
        if !timeline_time.is_finite() {
            return None;
        }
        let end = self
            .clip_index
            .partition_point(|entry| entry.start <= timeline_time);
        let first =
            self.clip_prefix_max_end[..end].partition_point(|max_end| *max_end <= timeline_time);
        Some(
            self.clip_index[first..end]
                .iter()
                .filter(move |entry| entry.end > timeline_time),
        )
    }

    pub fn captions_at(&self, timeline_time: f64) -> Vec<CaptionCue> {
        if !timeline_time.is_finite() {
            return Vec::new();
        }
        let first = self
            .caption_prefix_max_end
            .partition_point(|end| *end <= timeline_time);
        let end = self
            .captions
            .partition_point(|cue| cue.start <= timeline_time);
        self.captions[first.min(end)..end]
            .iter()
            .filter(|cue| timeline_time >= cue.start && timeline_time < cue.end)
            .cloned()
            .collect()
    }
}

/// The frame of a program at `rate` showing at `seconds` of it: counted in flicks, as the
/// compositor counts the frame it draws at a time, from the flick `seconds` is nearest. A time
/// a flick can not hold is counted in seconds.
pub(crate) fn frame_at(rate: Rate, seconds: f64) -> i64 {
    match Time::from_seconds(seconds) {
        Some(time) => rate.frames_floor(time),
        None => (seconds * f64::from(rate.num()) / f64::from(rate.den())).floor() as i64,
    }
}

/// Lays the clips of a sequence, and of the sequences nested in it, on the
/// program timeline.
struct Flattener<'a> {
    project: &'a Project,
    clips: Vec<PlaybackClip>,
    captions: Vec<CaptionCue>,
    /// The clips holding the sequence being laid, from the program's in, each with the rate
    /// of the sequence it holds.
    holders: Vec<(TimeMap<'static>, Rate)>,
}

impl Flattener<'_> {
    /// Add `[from, to)` of `sequence`, starting at program time `at`.
    fn sequence(&mut self, sequence: &Sequence, from: Time, to: Time, at: Time, muted: bool) {
        if self.holders.len() > MAX_NESTING {
            return;
        }
        let place = |time: Time| time - from + at;
        for track in &sequence.tracks {
            if !track.enabled {
                continue;
            }
            for clip in track.clips.iter().filter(|clip| clip.enabled) {
                let (lo, hi) = (clip.start.max(from), clip.end().min(to));
                if lo >= hi {
                    continue;
                }
                let Some(map) = clip.time_map() else {
                    if let (TrackKind::Subtitle, Content::Caption { text }) =
                        (track.kind, &clip.content)
                        && !text.trim().is_empty()
                    {
                        self.captions.push(CaptionCue {
                            start: place(lo).seconds(),
                            end: place(hi).seconds(),
                            text: text.trim().to_owned(),
                        });
                    }
                    continue;
                };
                if map.is_reverse() {
                    continue;
                }
                match &clip.content {
                    Content::Media { media, .. } => {
                        let kind = match track.kind {
                            TrackKind::Video => ClipKind::Video,
                            TrackKind::Audio => ClipKind::Audio,
                            TrackKind::Subtitle => continue,
                        };
                        let gain = match clip.props.get("gain") {
                            Some(Param::Static(Value::Number(gain))) => *gain,
                            _ => 0.0,
                        };
                        let video = self
                            .project
                            .media(media.as_str())
                            .and_then(|media| media.video)
                            .filter(|_| kind == ClipKind::Video);
                        let masks = match video {
                            Some(_) => clip.masks.clone(),
                            None => Vec::new(),
                        };
                        self.clips.push(PlaybackClip {
                            id: clip.id.to_string(),
                            track_id: track.id.to_string(),
                            track_kind: kind,
                            source_id: media.to_string(),
                            timeline_start: place(lo).seconds(),
                            duration: (hi - lo).seconds(),
                            volume: 10f64.powf(gain / 20.0) as f32,
                            track_muted: muted || track.muted,
                            effects: Vec::new(),
                            masks,
                            layer: video.map_or((0, 0), |video| (video.width, video.height)),
                            seed: gauge_model::program::seed(clip.id.as_str()),
                            span: (place(lo), place(hi)),
                            plays: TimeChain::new(self.holders.clone(), map.into_owned()),
                        });
                    }
                    Content::Sequence { sequence: id, .. } if map.speed().is_one() => {
                        if let Some(nested) = self.project.sequence(id.as_str()) {
                            let (inner_from, inner_to) = map.window(lo, hi);
                            self.holders.push((map.into_owned(), nested.rate));
                            self.sequence(
                                nested,
                                inner_from,
                                inner_to,
                                place(lo),
                                muted || track.muted,
                            );
                            self.holders.pop();
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Some(output) = sequence
            .world
            .as_ref()
            .and_then(|world| world.output.as_deref())
        {
            for overlay in &output.overlays {
                if !overlay.enabled || overlay.kind != gauge_model::world::OverlayKind::Subtitle {
                    continue;
                }
                let Some(text) = overlay
                    .text
                    .as_deref()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                else {
                    continue;
                };
                let lo = Time::from_flicks(overlay.start_flicks).max(from);
                let hi = Time::from_flicks(overlay.end_flicks()).min(to);
                if lo < hi {
                    self.captions.push(CaptionCue {
                        start: place(lo).seconds(),
                        end: place(hi).seconds(),
                        text: text.to_owned(),
                    });
                }
            }
        }
    }
}

/// How the viewer plays the first sequence: natively when that shows it
/// exactly as a render would, otherwise with the compositor drawing the
/// picture live. Its reasons then say what neither playback nor an export
/// does yet: sound the mixer cannot mix. Nothing plays when the compositor
/// cannot draw the program, which no render can then either.
pub fn preview_plan(project: &Project) -> PreviewPlan {
    preview_plan_for(project, None)
}

/// How the viewer plays `sequence_id` (or the first sequence when `None`).
pub fn preview_plan_for(project: &Project, sequence_id: Option<&str>) -> PreviewPlan {
    preview_plan_for_with_catalog(project, Catalog::builtin(), sequence_id)
}

/// [`preview_plan_for`] using an explicit `catalog`.
pub fn preview_plan_for_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence_id: Option<&str>,
) -> PreviewPlan {
    preview_plan_for_with_catalog_in_dir(project, catalog, sequence_id, None)
}

/// [`preview_plan_for_with_catalog`] resolving relative audio/MIDI/patch/foley sidecars against
/// `base_dir` when provided.
pub fn preview_plan_for_with_catalog_in_dir(
    project: &Project,
    catalog: &Catalog,
    sequence_id: Option<&str>,
    base_dir: Option<&std::path::Path>,
) -> PreviewPlan {
    match CompiledWorldsheet::compile_in_dir(project, catalog, sequence_id, base_dir) {
        Ok(compiled) => preview_plan_of(&compiled),
        Err(ProgramError::Invalid(message) | ProgramError::Unsupported { what: message, .. }) => {
            plan(
                PreviewMode::Unavailable,
                vec![reason(
                    "compiler_rejected_feature",
                    None,
                    None,
                    message,
                    FindingSeverity::Error,
                )],
            )
        }
    }
}

/// How the viewer plays the program `compiled` is the plan of: [`preview_plan_for`] of what it
/// was compiled from, judged by the parts it holds compiled.
pub fn preview_plan_of(compiled: &CompiledWorldsheet) -> PreviewPlan {
    let (project, sequence) = (compiled.project(), compiled.sequence());
    if !sequence.duration().is_positive() {
        return plan(PreviewMode::NativeExact, Vec::new());
    }
    // Playback and a render mix the sound with gauge-audio, and draw the picture with the
    // compositor.
    let unmixed = compiled.sound().err().map(|error| {
        let entity = match &error {
            gauge_audio::PlanError::Unsupported { entity, .. } => Some(entity.as_str()),
            gauge_audio::PlanError::Invalid(_) => None,
        };
        reason(
            "compiler_rejected_feature",
            entity,
            None,
            error.to_string(),
            FindingSeverity::Error,
        )
    });
    let drawn = compiled.drawable();
    let mut check = NativeCheck {
        project,
        picture: Vec::new(),
        shown: Vec::new(),
        depth: 0,
    };
    check.sequence(sequence, Time::ZERO, (Time::ZERO, sequence.duration()));
    let NativeCheck { picture, .. } = check;
    match drawn {
        Ok(()) if unmixed.is_none() && picture.is_empty() => {
            plan(PreviewMode::NativeExact, Vec::new())
        }
        Ok(()) => {
            let reasons = unmixed.map(|reason| PreviewReason {
                severity: FindingSeverity::Warning,
                ..reason
            });
            plan(PreviewMode::Composited, reasons.into_iter().collect())
        }
        Err(error) => {
            let mut reasons = picture;
            reasons.push(reason(
                "compositor_rejected_feature",
                error.entity(),
                None,
                error.to_string(),
                FindingSeverity::Error,
            ));
            reasons.extend(unmixed);
            plan(PreviewMode::Unavailable, reasons)
        }
    }
}

fn plan(mode: PreviewMode, mut reasons: Vec<PreviewReason>) -> PreviewPlan {
    let reasons_truncated = reasons.len() > crate::preview::MAX_PREVIEW_REASONS;
    reasons.truncate(crate::preview::MAX_PREVIEW_REASONS);
    PreviewPlan {
        mode,
        range: None,
        reasons,
        reasons_truncated,
    }
}

fn reason(
    code: &str,
    entity: Option<&str>,
    range: Option<PreviewRange>,
    message: String,
    severity: FindingSeverity,
) -> PreviewReason {
    PreviewReason {
        code: code.into(),
        entity_path: entity.map_or_else(|| "/".into(), |id| format!("/{id}")),
        entity_id: entity.map(str::to_owned),
        time_range: range,
        message,
        severity,
    }
}

/// What native playback does not show of a sequence's picture.
struct NativeCheck<'a> {
    project: &'a Project,
    picture: Vec<PreviewReason>,
    /// When the pictures checked so far show, in program time: what shows
    /// beneath the clips of later tracks.
    shown: Vec<(Time, Time)>,
    depth: usize,
}

impl NativeCheck<'_> {
    /// Check `sequence` placed at program time `at`, where it shows during
    /// `window`.
    fn sequence(&mut self, sequence: &Sequence, at: Time, window: (Time, Time)) {
        if self.depth > MAX_NESTING {
            return;
        }
        if sequence
            .world
            .as_ref()
            .is_some_and(|world| world.physics.is_some() || world.output.is_some())
        {
            self.push(
                &sequence.id,
                PreviewRange::new(window.0.seconds(), window.1.seconds()),
                "a 4D world program",
            );
        }
        for track in sequence.tracks.iter().filter(|track| track.enabled) {
            // Sound, crossfades too, plays as a render mixes it.
            if track.kind != TrackKind::Audio {
                for transition in &track.transitions {
                    self.push(&transition.id, None, "a transition");
                }
            }
            for clip in track.clips.iter().filter(|clip| clip.enabled) {
                let range =
                    PreviewRange::new((clip.start + at).seconds(), (clip.end() + at).seconds());
                let shows = (
                    (clip.start + at).max(window.0),
                    (clip.end() + at).min(window.1),
                );
                if let Some(what) = self.unsupported(track.kind, clip) {
                    self.push(&clip.id, range, what);
                } else if track.kind == TrackKind::Video
                    && !clip.masks.is_empty()
                    && self.covers(shows)
                {
                    // Native playback shows one picture at a time: black,
                    // not the tracks below, where masks leave it clear.
                    self.push(&clip.id, range, "a mask over another picture");
                }
                if track.kind == TrackKind::Video && shows.0 < shows.1 && self.has_picture(clip) {
                    self.shown.push(shows);
                }
                if let Content::Sequence { sequence: id, .. } = &clip.content
                    && let Some(nested) = self.project.sequence(id.as_str())
                {
                    self.depth += 1;
                    // Where the nested sequence's own start falls in the program.
                    let starts = clip.played_at(Time::ZERO).unwrap_or(clip.start);
                    self.sequence(nested, starts + at, shows);
                    self.depth -= 1;
                }
            }
        }
    }

    /// Whether a picture checked so far shows during any of `(from, to)`.
    fn covers(&self, (from, to): (Time, Time)) -> bool {
        self.shown
            .iter()
            .any(|&(start, end)| start < to && from < end)
    }

    /// Whether a clip on a picture track draws a picture of its own; a
    /// nested sequence's are its clips'.
    fn has_picture(&self, clip: &Clip) -> bool {
        match &clip.content {
            Content::Media { media, .. } => self
                .project
                .media(media.as_str())
                .is_some_and(|media| media.video.is_some()),
            Content::Generator { .. } | Content::Caption { .. } => true,
            Content::Sequence { .. } => false,
        }
    }

    fn unsupported(&self, kind: TrackKind, clip: &Clip) -> Option<&'static str> {
        // Sound plays as a render mixes it, a nested sequence at another
        // speed too: both pull it from the same mixer.
        if kind == TrackKind::Audio {
            return None;
        }
        if clip.effects.iter().any(|effect| effect.enabled) {
            return Some("effects");
        }
        if clip.angle.is_some() {
            return Some("a multicam angle");
        }
        // Masks cut a media picture live, but not a nested sequence's.
        if matches!(clip.content, Content::Sequence { .. })
            && clip.masks.iter().any(gauge_draw::mask::cuts)
        {
            return Some("masks on a nested sequence");
        }
        match &clip.content {
            // A `.gpb2` answer is floats no native decoder reads: the compositor draws it.
            Content::Media { media, .. }
                if self.project.media(media.as_str()).is_some_and(|media| {
                    media.video.is_some() && gauge_model::making::names_packets(&media.path)
                }) =>
            {
                return Some("frames a render model made")
            }
            Content::Media { media, .. }
                if self
                    .project
                    .media(media.as_str())
                    .and_then(|media| media.video)
                    .is_some_and(|video| video.alpha) =>
            {
                return Some("a picture with transparency")
            }
            Content::Media { media, .. }
                if self
                    .project
                    .media(media.as_str())
                    .and_then(|media| media.video)
                    .is_some_and(|video| video.needs_converting()) =>
            {
                return Some("footage in another color space")
            }
            Content::Generator { .. } => return Some("a generator"),
            Content::Caption { .. } => return Some("captions"),
            Content::Sequence { .. } if !clip.speed().is_one() => {
                return Some("a speed change on a nested sequence")
            }
            Content::Media { .. } | Content::Sequence { .. } => {}
        }
        if clip.speed().is_reverse() {
            return Some("reverse playback");
        }
        if clip.speed().constant().is_none() {
            return Some("a speed ramp");
        }
        if kind != TrackKind::Video {
            return None;
        }
        let catalog = Catalog::builtin();
        clip.props.iter().find_map(|(name, param)| {
            let default = &catalog.prop(Domain::Video, name)?.default;
            let native = matches!(param, Param::Static(value) if value == default);
            (!native).then_some("a picture property (position, scale, crop, opacity, or blend)")
        })
    }

    fn push(&mut self, entity: &gauge_model::Id, range: Option<PreviewRange>, what: &str) {
        let message = format!("`{entity}` uses {what}, which native playback does not show");
        self.picture.push(reason(
            "live_offline_capability_mismatch",
            Some(entity.as_str()),
            range,
            message,
            FindingSeverity::Warning,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{
        ObserverCut, OutputGraph, OutputOverlay, OverlayKind, OverlayStage, World,
    };

    #[test]
    fn trackless_world_output_graph_uses_composited_preview_and_extracts_subtitle_overlays() {
        let mut world = World::metric_y_up();
        world.output = Some(Box::new(OutputGraph {
            cuts: vec![ObserverCut {
                id: "cut1".into(),
                observer_id: "cam0".into(),
                out_start_flicks: 0,
                duration_flicks: 2 * FLICKS_PER_SECOND,
                world_start_flicks: 0,
                ..ObserverCut::default()
            }],
            overlays: vec![OutputOverlay {
                id: "sub1".into(),
                kind: OverlayKind::Subtitle,
                stage: OverlayStage::BurnIn,
                start_flicks: FLICKS_PER_SECOND / 2,
                duration_flicks: FLICKS_PER_SECOND,
                text: Some("Hello 4D".into()),
                ..OutputOverlay::default()
            }],
            ..OutputGraph::default()
        }));
        let seq = Sequence {
            id: Id::new("main").unwrap(),
            name: "Main".into(),
            rate: Rate::FPS_24,
            drop_frame: false,
            width: 320,
            height: 180,
            sample_rate: 48_000,
            color: gauge_model::ColorSpace::Rec709,
            start: Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            world: Some(world),
            warp: None,
        };
        let mut project = Project::new("Trackless");
        project.sequences.push(seq);

        let preview = preview_plan(&project);
        assert_eq!(preview.mode, PreviewMode::Composited);

        let timeline = PlaybackTimeline::from_project(&project).expect("trackless playback plan");
        assert!((timeline.duration - 2.0).abs() < 1e-6);
        assert!(timeline.clips().is_empty());
        let texts: Vec<String> = timeline
            .captions_at(1.0)
            .into_iter()
            .map(|cue| cue.text)
            .collect();
        assert_eq!(texts, vec!["Hello 4D".to_owned()]);
    }
}
