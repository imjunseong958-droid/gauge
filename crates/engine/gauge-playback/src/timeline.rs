use crate::preview::{FindingSeverity, PreviewMode, PreviewPlan, PreviewRange, PreviewReason};
use crate::PlaybackError;
use gauge_compose::CompiledWorldsheet;
use gauge_model::program::ProgramError;
use gauge_model::{Catalog, Project, Rate, Sequence, Time};
use std::path::PathBuf;
use std::sync::Arc;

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

/// Immutable playback plan derived from a `gauge-model` project.
///
/// The plan is deliberately separate from the project: it holds the compiled
/// worldsheet (`CompiledWorldsheet`), resolved media metadata, and Layer-E
/// `OutputOverlay` subtitle cues, and can be moved to a worker thread without
/// giving that worker ownership of project state.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaybackTimeline {
    pub fps: f64,
    /// The rate `fps` is of, which the program's frames are counted at.
    rate: Rate,
    pub width: u32,
    pub height: u32,
    pub duration: f64,
    sources: Vec<PlaybackSource>,
    captions: Vec<CaptionCue>,
    pub subtitles: Vec<PathBuf>,
    caption_prefix_max_end: Vec<f64>,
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

    /// The program's frame showing at `seconds`, as the compositor counts it when it draws
    /// the picture ([`crate::drawn`]).
    #[cfg(test)]
    pub(crate) fn frame_at(&self, seconds: f64) -> i64 {
        frame_at(self.rate, seconds).max(0)
    }

    /// When the program's frame after the one showing at `seconds` starts.
    #[cfg(test)]
    pub(crate) fn next_frame_start(&self, seconds: f64) -> f64 {
        self.rate.time_of(self.frame_at(seconds) + 1).seconds()
    }

    /// The rate the program's frames are counted at.
    #[cfg(test)]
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

    /// [`Self::from_project_sequence_with_catalog`] resolving relative sidecars against
    /// `base_dir`.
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
        let duration = sequence.map_or(Time::ZERO, Sequence::duration);
        let mut captions = Vec::new();
        if let Some(sequence) = sequence
            && let Some(output) = sequence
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
                let lo = Time::from_flicks(overlay.start_flicks).max(Time::ZERO);
                let hi = Time::from_flicks(overlay.end_flicks()).min(duration);
                if lo < hi {
                    captions.push(CaptionCue {
                        start: lo.seconds(),
                        end: hi.seconds(),
                        text: text.to_owned(),
                    });
                }
            }
        }
        captions.sort_by(|left, right| left.start.total_cmp(&right.start));

        let caption_prefix_max_end = captions
            .iter()
            .scan(f64::NEG_INFINITY, |max_end, cue| {
                *max_end = (*max_end).max(cue.end);
                Some(*max_end)
            })
            .collect();
        let (width, height) = plan
            .as_deref()
            .map_or((1920, 1080), CompiledWorldsheet::size);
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
            captions,
            subtitles: Vec::new(),
            caption_prefix_max_end,
            plan: Planned(plan),
        }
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

/// How the viewer plays the first sequence: composited live via `gauge-compose` while sound
/// mixes via `gauge-audio`. Nothing plays when the compositor cannot draw the program.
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

/// [`preview_plan_for_with_catalog`] resolving relative sidecars against `base_dir` when provided.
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

/// How the viewer plays the program `compiled` is the plan of.
pub fn preview_plan_of(compiled: &CompiledWorldsheet) -> PreviewPlan {
    let sequence = compiled.sequence();
    if !sequence.duration().is_positive() {
        return plan(PreviewMode::NativeExact, Vec::new());
    }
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
    match compiled.drawable() {
        Ok(()) => {
            let reasons = unmixed.map(|reason| PreviewReason {
                severity: FindingSeverity::Warning,
                ..reason
            });
            plan(PreviewMode::Composited, reasons.into_iter().collect())
        }
        Err(error) => {
            let mut reasons = vec![reason(
                "compositor_rejected_feature",
                error.entity(),
                None,
                error.to_string(),
                FindingSeverity::Error,
            )];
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

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{
        ObserverCut, OutputGraph, OutputOverlay, OverlayKind, OverlayStage, World,
    };
    use gauge_model::Id;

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
        let texts: Vec<String> = timeline
            .captions_at(1.0)
            .into_iter()
            .map(|cue| cue.text)
            .collect();
        assert_eq!(texts, vec!["Hello 4D".to_owned()]);
    }
}
