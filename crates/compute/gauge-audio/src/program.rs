//! A sequence's sound as the 4D World and OutputGraph specify it: Layer-P `MediaSourceDecl`
//! (`AcousticTransducer` via 4D BVH + `AudioBed`), unified Layer-P `WorldAudioProvider` PCM
//! sliced through `OutputGraph::cuts`, and Layer-E `OutputGraph::audio_ops` master finishing.
//!
//! Made once; a [`Mixer`](crate::Mixer) plays it block by block from any sample on with exact
//! chunk-size invariance and topological longest-path delay compensation.

use crate::curve::Fade;
use crate::fx::EffectPlan;
use crate::sample_of;
use gauge_model::{Catalog, Id, Param, Project, Sequence, Speed, Time, TimeMap, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Why a sequence's sound cannot be planned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    Invalid(String),
    /// An output op or source uses what sound has no meaning for.
    Unsupported {
        entity: String,
        what: String,
    },
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(what) => f.write_str(what),
            Self::Unsupported { entity, what } => write!(f, "{entity}: {what} cannot be mixed"),
        }
    }
}

impl std::error::Error for PlanError {}

fn unsupported(entity: &Id, what: impl Into<String>) -> PlanError {
    PlanError::Unsupported {
        entity: entity.to_string(),
        what: what.into(),
    }
}

/// A sequence's sound, ready to mix.
#[derive(Clone)]
pub struct Program {
    pub(crate) sequence: Arc<SeqPlan>,
    /// Optional content digest covering 3D acoustic scene geometry/materials/transforms and
    /// `TimeWarp` so audio render caches invalidate when the 4D scene changes.
    pub(crate) scene_digest: Option<u64>,
}

impl std::fmt::Debug for Program {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Program");
        s.field("sequence", &self.sequence);
        if let Some(digest) = self.scene_digest {
            s.field("scene_digest", &digest);
        }
        s.finish_non_exhaustive()
    }
}

/// A sequence's sound: its heard buses plus Layer-E `OutputGraph::audio_ops` master chain.
#[derive(Debug)]
pub(crate) struct SeqPlan {
    pub tracks: Vec<TrackPlan>,
    pub master_effects: Vec<EffectPlan>,
    pub duration: Time,
}

#[derive(Clone, Debug)]
pub(crate) struct TrackPlan {
    pub id: Id,
    pub gain: Param,
    pub pan: Param,
    pub effects: Vec<EffectPlan>,
    /// By where they are first heard.
    pub voices: Vec<VoicePlan>,
}

/// What a voice plays.
#[derive(Clone, Debug)]
pub(crate) enum SourcePlan {
    Media(String),
    /// Unified Layer-P 48 kHz stereo PCM streamed directly from the sequence's shared 4D `World`
    /// (`AcousticBody` + `AnalogCircuit` + `AcousticCavity` + collider foley at `AcousticMic`).
    WorldPcm(Arc<Vec<f32>>),
}

/// A Layer-P media or world audio source as it is heard.
#[derive(Clone, Debug)]
pub(crate) struct VoicePlan {
    /// Samples of its sequence it is heard over, `[lo, hi)`.
    pub lo: i64,
    pub hi: i64,
    /// Where its span starts with the handle before it, which its grains are counted from.
    pub from: Time,
    /// Its first frame: the zero of its own time, which its keyframes are read at.
    pub start: Time,
    pub map: TimeMap<'static>,
    pub source: SourcePlan,
    pub gain: Param,
    pub pan: Param,
    /// Optional Layer-P 4D BVH spatial acoustic transfer (`AcousticTransducer -> AcousticMic`).
    pub spatial: Option<crate::spatial::SpatialTransducerPlan>,
    pub effects: Vec<EffectPlan>,
    pub fade_in: Option<Fade>,
    pub fade_out: Option<Fade>,
}

/// Callback supplying unified Layer-P 48 kHz interleaved stereo PCM (`AcousticBody` +
/// `AnalogCircuit` + `AcousticCavity` + collider foley captured by `AcousticMic`) directly from
/// a sequence's shared 4D [`gauge_model::World`] runtime.
pub type WorldAudioProvider = dyn Fn(&str, Time) -> Option<Arc<Vec<f32>>> + Send + Sync;

impl Program {
    /// The sound of `sequence` of `project` (the first when `None`).
    pub fn new(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
    ) -> Result<Self, PlanError> {
        Self::new_in_dir(project, catalog, sequence, None)
    }

    /// The sound of `sequence` of `project`, resolving relative sidecar paths against `base_dir`.
    pub fn new_in_dir(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
    ) -> Result<Self, PlanError> {
        Self::new_in_dir_with_providers(project, catalog, sequence, base_dir, None)
    }

    /// [`Self::new_in_dir`] with an optional 4D BVH acoustic transfer provider.
    pub fn new_in_dir_with_providers(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
        acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
    ) -> Result<Self, PlanError> {
        Self::new_in_dir_with_world_audio(
            project,
            catalog,
            sequence,
            base_dir,
            acoustic_provider,
            None,
        )
    }

    /// [`Self::new_in_dir_with_providers`] with an optional [`WorldAudioProvider`]
    /// streaming Layer-P `AcousticBody`/`AnalogCircuit`/`AcousticCavity` PCM from the shared 4D World.
    pub fn new_in_dir_with_world_audio(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
        acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
        world_audio: Option<&WorldAudioProvider>,
    ) -> Result<Self, PlanError> {
        let sequence = first_or(project, sequence)?;
        let mut planner = Planner::new(
            project,
            catalog,
            None,
            base_dir,
            acoustic_provider,
            world_audio,
        );
        Ok(Self::of(planner.sequence(sequence)?))
    }

    fn of(sequence: Arc<SeqPlan>) -> Self {
        Self {
            sequence,
            scene_digest: None,
        }
    }

    /// Attach a deterministic content digest covering the 3D acoustic scene and time warp
    /// bound to this program's providers so downstream render caches invalidate on scene edits.
    pub fn with_scene_digest(mut self, digest: Option<u64>) -> Self {
        self.scene_digest = digest;
        self
    }

    /// Optional 4D scene/warp digest attached to this program.
    pub fn scene_digest(&self) -> Option<u64> {
        self.scene_digest
    }

    /// The sound of `sequence` as far as it can be mixed, and what could not be and was left out.
    pub fn lenient(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
    ) -> Result<(Self, Vec<PlanError>), PlanError> {
        Self::lenient_in_dir(project, catalog, sequence, None)
    }

    /// Lenient variant of [`Self::new_in_dir`].
    pub fn lenient_in_dir(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
    ) -> Result<(Self, Vec<PlanError>), PlanError> {
        Self::lenient_in_dir_with_providers(project, catalog, sequence, base_dir, None)
    }

    /// Lenient variant of [`Self::new_in_dir_with_providers`].
    pub fn lenient_in_dir_with_providers(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
        acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
    ) -> Result<(Self, Vec<PlanError>), PlanError> {
        Self::lenient_in_dir_with_world_audio(
            project,
            catalog,
            sequence,
            base_dir,
            acoustic_provider,
            None,
        )
    }

    /// Lenient variant of [`Self::new_in_dir_with_world_audio`].
    pub fn lenient_in_dir_with_world_audio(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
        acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
        world_audio: Option<&WorldAudioProvider>,
    ) -> Result<(Self, Vec<PlanError>), PlanError> {
        let sequence = first_or(project, sequence)?;
        let mut planner = Planner::new(
            project,
            catalog,
            Some(Vec::new()),
            base_dir,
            acoustic_provider,
            world_audio,
        );
        let sequence = planner.sequence(sequence)?;
        Ok((Self::of(sequence), planner.left.unwrap_or_default()))
    }

    /// How long the sequence is.
    pub fn duration(&self) -> Time {
        self.sequence.duration
    }

    /// The media files the sound reads, each once, in order.
    pub fn media(&self) -> Vec<&str> {
        let mut media = std::collections::BTreeSet::new();
        for voice in self.sequence.tracks.iter().flat_map(|track| &track.voices) {
            if let SourcePlan::Media(path) = &voice.source {
                media.insert(path.as_str());
            }
        }
        media.into_iter().collect()
    }

    /// Resolved external sidecar files referenced by audio effects, in deterministic sorted order.
    pub fn external_files(&self) -> Vec<PathBuf> {
        let mut files = std::collections::BTreeSet::new();
        for fx in &self.sequence.master_effects {
            if let Some(path) = fx.external_file() {
                files.insert(path);
            }
        }
        for track in &self.sequence.tracks {
            for fx in &track.effects {
                if let Some(path) = fx.external_file() {
                    files.insert(path);
                }
            }
            for voice in &track.voices {
                for fx in &voice.effects {
                    if let Some(path) = fx.external_file() {
                        files.insert(path);
                    }
                }
            }
        }
        files.into_iter().collect()
    }

    /// Where mixing samples `[from, to)` of the sequence reads each media file: spans of the
    /// file's samples, each widened by `margin` on both sides.
    pub fn reads(&self, from: i64, to: i64, margin: i64) -> Vec<(&str, i64, i64)> {
        let mut reads = Vec::new();
        for voice in self.sequence.tracks.iter().flat_map(|track| &track.voices) {
            let (lo, hi) = (voice.lo.max(from - margin), voice.hi.min(to + margin));
            if lo >= hi {
                continue;
            }
            if let SourcePlan::Media(path) = &voice.source {
                let (first, last) = voice.map.window(crate::time_of(lo), crate::time_of(hi));
                reads.push((
                    path.as_str(),
                    sample_of(first) - margin,
                    sample_of(last) + margin,
                ));
            }
        }
        reads
    }

    /// The ids of the audio buses heard, in order.
    pub fn tracks(&self) -> impl Iterator<Item = &str> {
        self.sequence.tracks.iter().map(|track| track.id.as_str())
    }

    /// Bus `track` alone: its voices and insert effects.
    pub fn track(&self, track: &str) -> Option<Self> {
        let plan = self.sequence.tracks.iter().find(|plan| plan.id == track)?;
        Some(Self {
            sequence: Arc::new(SeqPlan {
                tracks: vec![plan.clone()],
                master_effects: Vec::new(),
                duration: self.sequence.duration,
            }),
            scene_digest: self.scene_digest,
        })
    }

    /// The ids of audio buses that still hold at least one audible voice.
    pub fn active_tracks(&self) -> Vec<&str> {
        self.sequence
            .tracks
            .iter()
            .filter(|track| !track.voices.is_empty())
            .map(|track| track.id.as_str())
            .collect()
    }

    /// Prune this program to the causal temporal domain of dependence for rendering `[from, to)`,
    /// widened by `margin_samples` on both sides to accommodate lookahead PDC, grain stretch
    /// windows, and stateful FX tails.
    ///
    /// Returns `(pruned_program, retained_voices, pruned_voices)`.
    pub fn window(&self, from: Time, to: Time, margin_samples: i64) -> (Self, usize, usize) {
        let from_s = sample_of(from);
        let to_s = sample_of(to).max(from_s);
        let margin = margin_samples.max(0);
        let lo_bound = from_s.saturating_sub(margin);
        let hi_bound = to_s.saturating_add(margin);
        let mut retained = 0usize;
        let mut pruned = 0usize;
        let tracks = self
            .sequence
            .tracks
            .iter()
            .map(|track| {
                let mut voices = Vec::with_capacity(track.voices.len());
                for voice in &track.voices {
                    if voice.hi > lo_bound && voice.lo < hi_bound {
                        retained += 1;
                        voices.push(voice.clone());
                    } else {
                        pruned += 1;
                    }
                }
                TrackPlan {
                    voices,
                    ..track.clone()
                }
            })
            .collect();
        let sequence = Arc::new(SeqPlan {
            tracks,
            master_effects: self.sequence.master_effects.clone(),
            duration: self.sequence.duration,
        });
        let program = Self {
            sequence,
            scene_digest: self.scene_digest,
        };
        (program, retained, pruned)
    }
}

/// Sequence `id` of `project`, or its first.
fn first_or<'a>(project: &'a Project, id: Option<&str>) -> Result<&'a Sequence, PlanError> {
    match id {
        Some(id) => project
            .sequence(id)
            .ok_or_else(|| PlanError::Invalid(format!("no sequence `{id}`"))),
        None => project
            .sequences
            .first()
            .ok_or_else(|| PlanError::Invalid("the project has no sequence".into())),
    }
}

struct Planner<'a> {
    project: &'a Project,
    catalog: &'a Catalog,
    base_dir: PathBuf,
    acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
    world_audio: Option<&'a WorldAudioProvider>,
    /// What was left out, for a plan that leaves out what cannot be mixed rather than failing.
    left: Option<Vec<PlanError>>,
}

impl<'a> Planner<'a> {
    fn new(
        project: &'a Project,
        catalog: &'a Catalog,
        left: Option<Vec<PlanError>>,
        base_dir: Option<&Path>,
        acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
        world_audio: Option<&'a WorldAudioProvider>,
    ) -> Self {
        Self {
            project,
            catalog,
            base_dir: base_dir
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from(".")),
            acoustic_provider,
            world_audio,
            left,
        }
    }

    /// Fail with `error`, or leave out what it is about.
    fn leave<T>(&mut self, error: PlanError) -> Result<Option<T>, PlanError> {
        match &mut self.left {
            None => Err(error),
            Some(left) => {
                left.push(error);
                Ok(None)
            }
        }
    }

    fn sequence(&mut self, sequence: &'a Sequence) -> Result<Arc<SeqPlan>, PlanError> {
        let mut tracks = Vec::new();
        let mut duration = sequence.duration();
        if duration <= Time::ZERO
            && let Some(secs) = sequence.world.as_ref().and_then(|w| w.seconds)
            && secs.is_finite()
            && secs > 0.0
        {
            duration = Time::from_flicks(
                (secs * (gauge_model::time::FLICKS_PER_SECOND as f64)).round() as i64,
            );
        }
        let mut master_effects = Vec::new();
        if let Some(world) = &sequence.world {
            // 1. Layer-E OutputGraph master audio finishing ops (all 10 audio.* ops with PDC).
            if let Some(output) = world.output.as_deref() {
                for op in output.audio_ops.iter().filter(|op| op.enabled) {
                    if let Some(fx) = op.to_audio_effect() {
                        match EffectPlan::lower(self.catalog, &fx, Some(&self.base_dir)) {
                            Some(mut plan) => {
                                if op.start_flicks.is_some() || op.duration_flicks.is_some() {
                                    let start_f = op.start_flicks.unwrap_or(0).max(0);
                                    let lo = sample_of(Time::from_flicks(start_f));
                                    let hi = op
                                        .duration_flicks
                                        .map(|d| {
                                            sample_of(Time::from_flicks(
                                                start_f.saturating_add(d.max(0)),
                                            ))
                                        })
                                        .unwrap_or(i64::MAX);
                                    plan.window = Some((lo, hi));
                                }
                                master_effects.push(plan);
                            }
                            None => {
                                let what = format!("output audio_op `{}` ({})", op.id, op.kind);
                                self.leave::<()>(unsupported(&sequence.id, what))?;
                            }
                        }
                    }
                }
            }

            // 2. Layer-P MediaSourceDecl (`AcousticTransducer` via 4D BVH + `AudioBed` stereo).
            if let Some(phys) = world.physics.as_deref() {
                let listener_pose = phys
                    .sensors
                    .iter()
                    .find(|s| s.kind == gauge_model::world::SensorKind::AcousticMic)
                    .or_else(|| {
                        phys.sensors
                            .iter()
                            .find(|s| s.kind == gauge_model::world::SensorKind::Camera)
                    })
                    .map_or(
                        gauge_geom::lie::Se3::from_translation([0.0, 1.5, 2.0]),
                        |s| {
                            gauge_geom::lie::Se3::new(
                                gauge_geom::lie::Quat::new(
                                    s.pose.rot.w,
                                    s.pose.rot.x,
                                    s.pose.rot.y,
                                    s.pose.rot.z,
                                ),
                                s.pose.trans,
                            )
                        },
                    );
                let mut media_voices = Vec::new();
                for ms in phys.media_sources.iter().filter(|m| m.enabled) {
                    let is_spatial = match ms.kind {
                        gauge_model::world::MediaSourceKind::AcousticTransducer => true,
                        gauge_model::world::MediaSourceKind::AudioBed => false,
                        gauge_model::world::MediaSourceKind::VideoScreen
                        | gauge_model::world::MediaSourceKind::BackdropPlate => continue,
                    };
                    if ms.media_path.trim().is_empty() {
                        continue;
                    }
                    let resolved_path = self
                        .project
                        .media(ms.media_path.as_str())
                        .map(|m| m.path.clone())
                        .unwrap_or_else(|| ms.media_path.clone());
                    let start_t = Time::from_flicks(ms.start_flicks.max(0));
                    let source_in = Time::from_flicks(ms.source_in_flicks.max(0));
                    let dur_t = ms
                        .duration_flicks
                        .map(Time::from_flicks)
                        .unwrap_or_else(|| (duration - start_t).max(Time::ZERO));
                    let lo = sample_of(start_t);
                    let hi = sample_of(start_t + dur_t);
                    if hi <= lo {
                        continue;
                    }
                    let rate_mag =
                        (ms.rate_scale.abs().clamp(0.0625, 16.0) * 10_000.0).round() as i32;
                    let rate_num = if ms.rate_scale < 0.0 {
                        -rate_mag.max(1)
                    } else {
                        rate_mag.max(1)
                    };
                    let speed = Speed::Constant(
                        gauge_model::Ratio::new(rate_num, 10_000)
                            .unwrap_or(gauge_model::Ratio::ONE),
                    );
                    let map = TimeMap::new(start_t, dur_t, source_in, &speed).into_owned();
                    let spatial = is_spatial.then(|| crate::spatial::SpatialTransducerPlan {
                        sequence_id: sequence.id.as_str().to_owned(),
                        emitter_id: ms.id.clone(),
                        emitter_pos: ms.pose.trans,
                        listener_pose,
                        provider: self.acoustic_provider.clone(),
                    });
                    media_voices.push(VoicePlan {
                        lo,
                        hi,
                        from: start_t,
                        start: start_t,
                        map,
                        source: SourcePlan::Media(resolved_path),
                        gain: Param::Static(Value::Number(ms.gain_db)),
                        pan: Param::Static(Value::Number(0.0)),
                        spatial,
                        effects: Vec::new(),
                        fade_in: None,
                        fade_out: None,
                    });
                }
                if !media_voices.is_empty()
                    && let Ok(media_track_id) = Id::new("__world_media_audio")
                {
                    media_voices.sort_by_key(|v| v.lo);
                    tracks.push(TrackPlan {
                        id: media_track_id,
                        gain: Param::Static(Value::Number(0.0)),
                        pan: Param::Static(Value::Number(0.0)),
                        effects: Vec::new(),
                        voices: media_voices,
                    });
                }
            }
        }
        // 3. Unified Layer-P WorldAudioProvider PCM (or standalone AnalogCircuit synthesis when
        // no external 4D SimEnv provider is attached), sliced/retimed through OutputGraph::cuts.
        let world_pcm: Option<Arc<Vec<f32>>> = if duration > Time::ZERO {
            self.world_audio
                .and_then(|provider| provider(sequence.id.as_str(), duration))
                .or_else(|| {
                    let phys = sequence.world.as_ref()?.physics.as_deref()?;
                    let mut mixed: Vec<f32> = Vec::new();
                    for domain in &phys.domains {
                        if let gauge_model::world::PhysicsDomainSpec::AnalogCircuit {
                            graph_json,
                            ..
                        } = domain
                            && let Ok(spec) =
                                serde_json::from_str::<crate::atomic::AtomicGraphSpec>(graph_json)
                            && let Ok(buf) =
                                crate::atomic::render_atomic_graph(&spec, duration.seconds())
                        {
                            if mixed.len() < buf.len() {
                                mixed.resize(buf.len(), 0.0);
                            }
                            for (dst, src) in mixed.iter_mut().zip(&buf) {
                                *dst += *src;
                            }
                        }
                    }
                    (!mixed.is_empty()).then(|| Arc::new(mixed))
                })
        } else {
            None
        };
        if let Some(pcm) = world_pcm
            && pcm.len() >= crate::CHANNELS
        {
            let frames = (pcm.len() / crate::CHANNELS) as i64;
            let cuts = sequence
                .world
                .as_ref()
                .and_then(|w| w.output.as_deref())
                .map(|o| o.cuts.as_slice())
                .unwrap_or(&[]);
            let mut voices = Vec::new();
            if cuts.is_empty() {
                let hi = sample_of(duration).max(1).min(frames);
                if hi > 0 {
                    let voice_dur = crate::time_of(hi);
                    voices.push(VoicePlan {
                        lo: 0,
                        hi,
                        from: Time::ZERO,
                        start: Time::ZERO,
                        map: TimeMap::new(Time::ZERO, voice_dur, Time::ZERO, Speed::normal())
                            .into_owned(),
                        source: SourcePlan::WorldPcm(pcm),
                        gain: Param::Static(Value::Number(0.0)),
                        pan: Param::Static(Value::Number(0.0)),
                        spatial: None,
                        effects: Vec::new(),
                        fade_in: None,
                        fade_out: None,
                    });
                }
            } else {
                let mut primary: Vec<&gauge_model::ObserverCut> =
                    cuts.iter().filter(|c| c.layer == 0).collect();
                if primary.is_empty() {
                    primary = cuts.iter().collect();
                }
                primary.sort_by_key(|c| c.out_start_flicks);
                for cut in primary {
                    let start_f = cut
                        .out_start_flicks
                        .saturating_add(cut.audio_offset_flicks)
                        .max(0);
                    let start_t = Time::from_flicks(start_f);
                    let dur_t = Time::from_flicks(cut.duration_flicks.max(0));
                    let lo = sample_of(start_t);
                    let hi = sample_of(start_t + dur_t);
                    if hi <= lo {
                        continue;
                    }
                    let world_in = Time::from_flicks(cut.world_start_flicks.max(0));
                    let rate = if cut.time_scale.is_finite() && cut.time_scale.abs() > 1e-4 {
                        cut.time_scale.abs().clamp(0.0625, 16.0)
                    } else {
                        1.0
                    };
                    let rate_num = (rate * 10_000.0).round() as i32;
                    let speed = Speed::Constant(
                        gauge_model::Ratio::new(rate_num.max(1), 10_000)
                            .unwrap_or(gauge_model::Ratio::ONE),
                    );
                    let mut cut_effects = Vec::new();
                    for op in cut.audio_ops.iter().filter(|op| op.enabled) {
                        if let Some(fx) = op.to_audio_effect()
                            && let Some(ep) =
                                EffectPlan::lower(self.catalog, &fx, Some(&self.base_dir))
                        {
                            cut_effects.push(ep);
                        }
                    }
                    let fade_in = if cut.transition_flicks > 0
                        && (cut.audio_crossfade.is_some() || cut.transition.is_some())
                    {
                        let half = sample_of(Time::from_flicks(cut.transition_flicks));
                        Some(Fade {
                            start: lo,
                            end: (lo + half).min(hi),
                            equal_power: cut.audio_crossfade.as_deref() != Some("linear"),
                        })
                    } else {
                        None
                    };
                    voices.push(VoicePlan {
                        lo,
                        hi,
                        from: start_t,
                        start: start_t,
                        map: TimeMap::new(start_t, dur_t, world_in, &speed).into_owned(),
                        source: SourcePlan::WorldPcm(pcm.clone()),
                        gain: Param::Static(Value::Number(0.0)),
                        pan: Param::Static(Value::Number(0.0)),
                        spatial: None,
                        effects: cut_effects,
                        fade_in,
                        fade_out: None,
                    });
                }
            }
            if !voices.is_empty()
                && let Ok(world_track_id) = Id::new("__world_physics_audio")
            {
                voices.sort_by_key(|v| v.lo);
                tracks.push(TrackPlan {
                    id: world_track_id,
                    gain: Param::Static(Value::Number(0.0)),
                    pan: Param::Static(Value::Number(0.0)),
                    effects: Vec::new(),
                    voices,
                });
            }
        }
        Ok(Arc::new(SeqPlan {
            tracks,
            master_effects,
            duration,
        }))
    }
}
