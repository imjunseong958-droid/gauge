//! A sequence's sound as the model says it: every clip heard (decoded media, nested sequences,
//! pure-code Sound Physics instruments, procedural SFX, and physics-synchronized modal foley),
//! track/clip/bus effects, auxiliary sends, and sample-accurate DAG routing.
//!
//! Made once; a [`Mixer`](crate::Mixer) plays it block by block from any sample on with exact
//! chunk-size invariance and topological longest-path delay compensation.

use crate::curve::Fade;
use crate::foley::{FoleyEvent, FoleyListener, ModalMaterial};
use crate::fx::EffectPlan;
use crate::sfx::SfxEvent;
use crate::spatial::AcousticTransferProvider;
use crate::synth::{
    compile_score_events, recipes, ScheduledScoreEvent, Score, SynthPatch, TempoChange, TempoMap,
};
use crate::{sample_of, RATE};
use kerf_model::{
    Catalog, Clip, Content, Domain, Id, Param, Project, Sequence, Speed, TempoSpec, Time, TimeMap,
    Track, TrackKind, Value,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Nested sequences deeper than this are refused, as a render refuses them.
const MAX_NESTING: usize = 16;

/// Why a sequence's sound cannot be planned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    Invalid(String),
    /// A clip, transition, or bus uses what sound has no meaning for.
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
    /// The mixes of nested sequences played backward, made by the mixers of this program and
    /// kept for the others while it is.
    pub(crate) held: Arc<crate::mixer::Held>,
    /// Optional content digest covering 3D acoustic scene geometry/materials/transforms and
    /// `TimeWarp` so audio render caches invalidate when the 4D scene changes.
    pub(crate) scene_digest: Option<u64>,
}

impl std::fmt::Debug for Program {
    /// The plan alone: what it holds is what any mixer of it would make again.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Program");
        s.field("sequence", &self.sequence);
        if let Some(digest) = self.scene_digest {
            s.field("scene_digest", &digest);
        }
        s.finish_non_exhaustive()
    }
}

/// A sequence's sound: its tracks heard and its topologically ordered buses.
#[derive(Debug)]
pub(crate) struct SeqPlan {
    pub tracks: Vec<TrackPlan>,
    /// Each before every bus it feeds (via primary `to` or auxiliary `sends`).
    pub buses: Vec<BusPlan>,
    pub duration: Time,
}

/// Parallel auxiliary send from a track or bus into a target bus index in [`SeqPlan::buses`].
#[derive(Clone, Debug)]
pub(crate) struct SendPlan {
    pub bus: usize,
    pub level: Param,
    pub pre_fader: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct TrackPlan {
    pub id: Id,
    /// The bus it feeds, by place in [`SeqPlan::buses`]; `None` for the mix. `Some` of a place
    /// past the buses for a bus that is not there, which nothing hears.
    pub to: Option<usize>,
    /// Parallel auxiliary sends into buses in [`SeqPlan::buses`].
    pub sends: Vec<SendPlan>,
    pub gain: Param,
    pub pan: Param,
    pub effects: Vec<EffectPlan>,
    /// By where they are first heard.
    pub voices: Vec<VoicePlan>,
}

#[derive(Clone, Debug)]
pub(crate) struct BusPlan {
    pub to: Option<usize>,
    pub sends: Vec<SendPlan>,
    pub gain: Param,
    pub pan: Param,
    pub effects: Vec<EffectPlan>,
}

/// Planned pure-code Sound Physics instrument voice executed directly inside the unified streaming
/// [`Mixer`](crate::Mixer) with zero latency and bit-exact chunk-size invariance.
#[derive(Clone, Debug)]
pub(crate) struct SynthVoicePlan {
    pub patch: SynthPatch,
    pub score: Arc<Score>,
    pub events: Arc<Vec<ScheduledScoreEvent>>,
    pub total_samples: usize,
    pub external_files: Vec<PathBuf>,
}

/// Planned procedural SFX generator voice synthesized natively in Rust.
#[derive(Clone, Debug)]
pub(crate) struct SfxVoicePlan {
    pub events: Arc<Vec<SfxEvent>>,
    pub listener: FoleyListener,
    pub duration_sec: f64,
}

/// Planned physics-synchronized modal foley generator voice.
#[derive(Clone)]
pub(crate) struct FoleyVoicePlan {
    pub events: Arc<Vec<FoleyEvent>>,
    pub listener: FoleyListener,
    pub listener_yaw_deg: f64,
    pub scale: f32,
    pub duration_sec: f64,
    pub sequence_id: String,
    pub clip_start: Time,
    pub acoustic_provider: Option<Arc<AcousticTransferProvider>>,
}

impl std::fmt::Debug for FoleyVoicePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FoleyVoicePlan")
            .field("events", &self.events)
            .field("listener", &self.listener)
            .field("listener_yaw_deg", &self.listener_yaw_deg)
            .field("scale", &self.scale)
            .field("duration_sec", &self.duration_sec)
            .field("sequence_id", &self.sequence_id)
            .field("clip_start", &self.clip_start)
            .field("has_acoustic_provider", &self.acoustic_provider.is_some())
            .finish()
    }
}

pub(crate) use crate::atomic::AtomicVoicePlan;

/// What a clip plays.
#[derive(Clone, Debug)]
pub(crate) enum SourcePlan {
    Media(String),
    /// A nested sequence's own mix.
    Nested(Arc<SeqPlan>),
    /// Pure-code continuous-time Sound Physics instrument (`audio.synth`).
    Synth(Arc<SynthVoicePlan>),
    /// In-engine procedural SFX generator (`audio.sfx`).
    Sfx(Arc<SfxVoicePlan>),
    /// Physics-synchronized modal foley (`audio.foley`).
    Foley(Arc<FoleyVoicePlan>),
    /// 5-Atom declarative physical sound graph (`audio.atomic`).
    Atomic(Arc<AtomicVoicePlan>),
}

/// A clip as it is heard.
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
    pub effects: Vec<EffectPlan>,
    pub fade_in: Option<Fade>,
    pub fade_out: Option<Fade>,
}

/// Callback supplying live 3D-physics-synchronized [`FoleyEvent`]s (in sequence time) for an
/// `audio.foley` clip whose `events` parameter is `"physics"` or `"sequence"`.
pub type PhysicsFoleyProvider = dyn Fn(&str, ModalMaterial) -> Vec<FoleyEvent> + Send + Sync;

impl Program {
    /// The sound of `sequence` of `project` (the first when `None`).
    pub fn new(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
    ) -> Result<Self, PlanError> {
        Self::new_in_dir(project, catalog, sequence, None)
    }

    /// The sound of `sequence` of `project`, resolving relative sidecar paths (`.json` patches,
    /// scores, SFX/Foley specs) against `base_dir`.
    pub fn new_in_dir(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
    ) -> Result<Self, PlanError> {
        Self::new_in_dir_with_foley(project, catalog, sequence, base_dir, None)
    }

    /// [`Self::new_in_dir`] with an optional live 3D physics-to-foley event provider.
    pub fn new_in_dir_with_foley(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
        physics_foley: Option<&PhysicsFoleyProvider>,
    ) -> Result<Self, PlanError> {
        Self::new_in_dir_with_providers(project, catalog, sequence, base_dir, physics_foley, None)
    }

    /// [`Self::new_in_dir`] with optional live 3D physics-to-foley and 4D BVH acoustic transfer
    /// providers.
    pub fn new_in_dir_with_providers(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
        physics_foley: Option<&PhysicsFoleyProvider>,
        acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
    ) -> Result<Self, PlanError> {
        let sequence = first_or(project, sequence)?;
        let mut planner = Planner::new(
            project,
            catalog,
            None,
            base_dir,
            physics_foley,
            acoustic_provider,
        );
        Ok(Self::of(planner.sequence(sequence, None)?.0))
    }

    fn of(sequence: Arc<SeqPlan>) -> Self {
        Self {
            sequence,
            held: Arc::default(),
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

    /// The sound of `sequence` as far as it can be mixed, and what could not be and was left
    /// out: a clip (its sound and effects), a track whose transitions cannot be, a bus's effect.
    /// For what hears one track, which a fault elsewhere should not silence; a render refuses
    /// what this leaves out ([`Self::new`]).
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
        Self::lenient_in_dir_with_foley(project, catalog, sequence, base_dir, None)
    }

    /// Lenient variant of [`Self::new_in_dir_with_foley`].
    pub fn lenient_in_dir_with_foley(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
        physics_foley: Option<&PhysicsFoleyProvider>,
    ) -> Result<(Self, Vec<PlanError>), PlanError> {
        Self::lenient_in_dir_with_providers(
            project,
            catalog,
            sequence,
            base_dir,
            physics_foley,
            None,
        )
    }

    /// Lenient variant of [`Self::new_in_dir_with_providers`].
    pub fn lenient_in_dir_with_providers(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
        physics_foley: Option<&PhysicsFoleyProvider>,
        acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
    ) -> Result<(Self, Vec<PlanError>), PlanError> {
        let sequence = first_or(project, sequence)?;
        let mut planner = Planner::new(
            project,
            catalog,
            Some(Vec::new()),
            base_dir,
            physics_foley,
            acoustic_provider,
        );
        let (sequence, _) = planner.sequence(sequence, None)?;
        Ok((Self::of(sequence), planner.left.unwrap_or_default()))
    }

    /// How long the sequence is.
    pub fn duration(&self) -> Time {
        self.sequence.duration
    }

    /// The media files the sound reads, nested sequences' included, each once, in order.
    pub fn media(&self) -> Vec<&str> {
        fn walk<'a>(plan: &'a SeqPlan, into: &mut std::collections::BTreeSet<&'a str>) {
            for voice in plan.tracks.iter().flat_map(|track| &track.voices) {
                match &voice.source {
                    SourcePlan::Media(path) => {
                        into.insert(path);
                    }
                    SourcePlan::Nested(nested) => walk(nested, into),
                    _ => {}
                }
            }
        }
        let mut media = std::collections::BTreeSet::new();
        walk(&self.sequence, &mut media);
        media.into_iter().collect()
    }

    /// Resolved external sidecar files referenced by pure-code synth clips (such as JSON patch or
    /// score sidecars), nested sequences included, in deterministic sorted order.
    pub fn external_files(&self) -> Vec<PathBuf> {
        fn walk(plan: &SeqPlan, into: &mut std::collections::BTreeSet<PathBuf>) {
            for bus in &plan.buses {
                for fx in &bus.effects {
                    if let Some(path) = fx.external_file() {
                        into.insert(path);
                    }
                }
            }
            for track in &plan.tracks {
                for fx in &track.effects {
                    if let Some(path) = fx.external_file() {
                        into.insert(path);
                    }
                }
                for voice in &track.voices {
                    for fx in &voice.effects {
                        if let Some(path) = fx.external_file() {
                            into.insert(path);
                        }
                    }
                    match &voice.source {
                        SourcePlan::Nested(nested) => walk(nested, into),
                        SourcePlan::Synth(synth) => {
                            for path in &synth.external_files {
                                into.insert(path.clone());
                            }
                        }
                        SourcePlan::Atomic(atomic) => {
                            for path in &atomic.external_files {
                                into.insert(path.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut files = std::collections::BTreeSet::new();
        walk(&self.sequence, &mut files);
        files.into_iter().collect()
    }

    /// Where mixing samples `[from, to)` of the sequence reads each media file: spans of the
    /// file's samples, nested sequences' included, each widened by `margin` on both sides, as
    /// the stretch of the sequence each is read for is. That widening is what an effect looks
    /// ahead or a grain reaches back; a mixer reads further only where they reach further, so
    /// these are where to have a file's sound ready, not a bound on what is read.
    pub fn reads(&self, from: i64, to: i64, margin: i64) -> Vec<(&str, i64, i64)> {
        fn walk<'a>(
            plan: &'a SeqPlan,
            (from, to): (i64, i64),
            margin: i64,
            into: &mut Vec<(&'a str, i64, i64)>,
        ) {
            for voice in plan.tracks.iter().flat_map(|track| &track.voices) {
                let (lo, hi) = (voice.lo.max(from - margin), voice.hi.min(to + margin));
                if lo >= hi {
                    continue;
                }
                let (first, last) = voice.map.window(crate::time_of(lo), crate::time_of(hi));
                let span = (sample_of(first) - margin, sample_of(last) + margin);
                match &voice.source {
                    SourcePlan::Media(path) => into.push((path, span.0, span.1)),
                    SourcePlan::Nested(nested) => walk(nested, span, margin, into),
                    _ => {}
                }
            }
        }
        let mut reads = Vec::new();
        walk(&self.sequence, (from, to), margin, &mut reads);
        reads
    }

    /// The ids of the tracks heard, in order.
    pub fn tracks(&self) -> impl Iterator<Item = &str> {
        self.sequence.tracks.iter().map(|track| track.id.as_str())
    }

    /// Track `track` alone, as it feeds its bus: its clips and insert effects with all they do to
    /// their sound, and none of the buses or sends. `None` for a track that is not heard. It
    /// shares the mixes this program keeps.
    pub fn track(&self, track: &str) -> Option<Self> {
        let plan = self.sequence.tracks.iter().find(|plan| plan.id == track)?;
        Some(Self {
            sequence: Arc::new(SeqPlan {
                tracks: vec![TrackPlan {
                    to: None,
                    sends: Vec::new(),
                    ..plan.clone()
                }],
                buses: Vec::new(),
                duration: self.sequence.duration,
            }),
            held: self.held.clone(),
            scene_digest: self.scene_digest,
        })
    }

    /// The ids of tracks that still hold at least one audible voice.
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
    /// windows, and stateful FX tails. Recurses through [`SourcePlan::Nested`] sequences.
    ///
    /// Track and bus DAG indices are preserved intact so every surviving track/bus/send path
    /// mixes bit-identically over `[from, to)`. Returns `(pruned_program, retained_voices,
    /// pruned_voices)`.
    pub fn window(&self, from: Time, to: Time, margin_samples: i64) -> (Self, usize, usize) {
        fn prune_seq(
            plan: &SeqPlan,
            from_s: i64,
            to_s: i64,
            margin: i64,
            retained: &mut usize,
            pruned: &mut usize,
        ) -> Arc<SeqPlan> {
            let lo_bound = from_s.saturating_sub(margin);
            let hi_bound = to_s.saturating_add(margin);
            let tracks = plan
                .tracks
                .iter()
                .map(|track| {
                    let mut voices = Vec::with_capacity(track.voices.len());
                    for voice in &track.voices {
                        if voice.hi > lo_bound && voice.lo < hi_bound {
                            *retained += 1;
                            let mut cloned = voice.clone();
                            if let SourcePlan::Nested(nested) = &voice.source {
                                let clamped_lo = voice.lo.max(lo_bound);
                                let clamped_hi = voice.hi.min(hi_bound);
                                let (first, last) = voice
                                    .map
                                    .window(crate::time_of(clamped_lo), crate::time_of(clamped_hi));
                                let nested_pruned = prune_seq(
                                    nested,
                                    sample_of(first),
                                    sample_of(last),
                                    margin,
                                    retained,
                                    pruned,
                                );
                                cloned.source = SourcePlan::Nested(nested_pruned);
                            }
                            voices.push(cloned);
                        } else {
                            *pruned += 1;
                        }
                    }
                    TrackPlan {
                        voices,
                        ..track.clone()
                    }
                })
                .collect();
            Arc::new(SeqPlan {
                tracks,
                buses: plan.buses.clone(),
                duration: plan.duration,
            })
        }

        let from_s = sample_of(from);
        let to_s = sample_of(to).max(from_s);
        let margin = margin_samples.max(0);
        let mut retained = 0usize;
        let mut pruned = 0usize;
        let sequence = prune_seq(
            &self.sequence,
            from_s,
            to_s,
            margin,
            &mut retained,
            &mut pruned,
        );
        let program = Self {
            sequence,
            held: self.held.clone(),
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
    physics_foley: Option<&'a PhysicsFoleyProvider>,
    acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
    /// The nested sequences being planned, outermost first; not the one planned first, which a
    /// render's graph does not count either.
    nesting: Vec<Id>,
    /// Nested sequences planned, by id and the angle they are heard by, each with how deep the
    /// sequences nested in it go (0 for none), so that one planned where it was shallow is
    /// planned again where reusing it would nest too deep.
    planned: HashMap<(Id, Option<Id>), (Arc<SeqPlan>, usize)>,
    /// What was left out, for a plan that leaves out what cannot be mixed rather than failing.
    left: Option<Vec<PlanError>>,
    /// How many were left out for where they were nested, which a plan reused elsewhere would
    /// not have to leave out.
    left_for_nesting: usize,
}

impl<'a> Planner<'a> {
    fn new(
        project: &'a Project,
        catalog: &'a Catalog,
        left: Option<Vec<PlanError>>,
        base_dir: Option<&Path>,
        physics_foley: Option<&'a PhysicsFoleyProvider>,
        acoustic_provider: Option<Arc<crate::spatial::AcousticTransferProvider>>,
    ) -> Self {
        Self {
            project,
            catalog,
            base_dir: base_dir
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from(".")),
            physics_foley,
            acoustic_provider,
            nesting: Vec::new(),
            planned: HashMap::new(),
            left,
            left_for_nesting: 0,
        }
    }

    /// Fail with `error`, or leave out what it is about.
    fn leave<T>(&mut self, error: PlanError, for_nesting: bool) -> Result<Option<T>, PlanError> {
        match &mut self.left {
            None => Err(error),
            Some(left) => {
                left.push(error);
                self.left_for_nesting += usize::from(for_nesting);
                Ok(None)
            }
        }
    }
}

/// A clip as a track shows it: its span with transition handles and the crossfades it plays
/// through.
struct Shown<'a> {
    clip: &'a Clip,
    from: Time,
    to: Time,
    fade_in: Option<(Time, Time, bool)>,
    fade_out: Option<(Time, Time, bool)>,
}

/// Whether `track` is heard: as it says (honoring track solo when any audio track is soloed),
/// unless a clip holding its sequence names one track, which is heard even when muted.
fn heard(track: &Track, angle: Option<&Id>, any_solo: bool) -> bool {
    if track.kind != TrackKind::Audio {
        return false;
    }
    match angle {
        Some(angle) => track.id == *angle,
        None => track.enabled && !track.muted && (!any_solo || track.solo),
    }
}

fn tempo_map_from_spec(spec: &TempoSpec) -> TempoMap {
    TempoMap {
        changes: spec
            .normalized()
            .into_iter()
            .map(|p| TempoChange {
                beat: p.beat,
                bpm: p.bpm,
            })
            .collect(),
    }
}

fn resolve_sidecar(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn static_str(params: &kerf_model::Params, name: &str) -> Option<String> {
    match params.get(name) {
        Some(Param::Static(Value::Text(s))) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        Some(Param::Static(Value::Enum(s))) if !s.trim().is_empty() => Some(s.trim().to_owned()),
        _ => None,
    }
}

fn static_num(params: &kerf_model::Params, name: &str, default: f64) -> f64 {
    match params.get(name) {
        Some(Param::Static(Value::Number(v))) if v.is_finite() => *v,
        _ => default,
    }
}

fn parse_modal_material(name: &str) -> ModalMaterial {
    match name.trim().to_ascii_lowercase().as_str() {
        "metal" => ModalMaterial::Metal,
        "wood" => ModalMaterial::Wood,
        "glass" => ModalMaterial::Glass,
        "ceramic" => ModalMaterial::Ceramic,
        _ => ModalMaterial::Concrete,
    }
}

impl<'a> Planner<'a> {
    fn sequence(
        &mut self,
        sequence: &'a Sequence,
        angle: Option<&Id>,
    ) -> Result<(Arc<SeqPlan>, usize), PlanError> {
        let order = sequence.buses_in_order();
        let place = |id: &Id| order.iter().position(|bus| bus.id == *id);
        let lost = order.len();
        let mut buses = Vec::with_capacity(order.len());
        for bus in &order {
            let mut effects = Vec::new();
            for effect in bus.effects.iter().filter(|effect| effect.enabled) {
                match EffectPlan::lower_with_acoustic(
                    self.catalog,
                    effect,
                    Some(&self.base_dir),
                    sequence.id.as_str(),
                    self.acoustic_provider.clone(),
                ) {
                    Some(plan) => effects.push(plan),
                    None => {
                        let what = format!("effect `{}` on sound", effect.fx);
                        self.leave::<()>(unsupported(&bus.id, what), false)?;
                    }
                }
            }
            let sends = bus
                .sends
                .iter()
                .filter_map(|send| {
                    place(&send.to).map(|bus_idx| SendPlan {
                        bus: bus_idx,
                        level: send.level.clone(),
                        pre_fader: send.pre_fader,
                    })
                })
                .collect();
            buses.push(BusPlan {
                to: bus.to.as_ref().map(|to| place(to).unwrap_or(lost)),
                sends,
                gain: self.prop(&bus.params, "gain"),
                pan: self.prop(&bus.params, "pan"),
                effects,
            });
        }
        let any_solo = sequence
            .tracks
            .iter()
            .any(|t| t.kind == TrackKind::Audio && t.enabled && !t.muted && t.solo);
        let mut tracks = Vec::new();
        // How deep the sequences nested in this one go.
        let mut depth = 0;
        for track in sequence
            .tracks
            .iter()
            .filter(|track| heard(track, angle, any_solo))
        {
            let shown = match self.shown(track, sequence) {
                Ok(shown) => shown,
                Err(error) => {
                    self.leave::<()>(error, false)?;
                    continue;
                }
            };
            let mut voices = Vec::new();
            for item in shown {
                if item.clip.enabled
                    && let Some((voice, nested)) = self.voice(&item, sequence)?
                {
                    depth = depth.max(nested);
                    voices.push(voice);
                }
            }
            voices.sort_by_key(|voice| voice.lo);
            let mut track_effects = Vec::new();
            for effect in track.effects.iter().filter(|effect| effect.enabled) {
                match EffectPlan::lower_with_acoustic(
                    self.catalog,
                    effect,
                    Some(&self.base_dir),
                    sequence.id.as_str(),
                    self.acoustic_provider.clone(),
                ) {
                    Some(plan) => track_effects.push(plan),
                    None => {
                        let what = format!("effect `{}` on sound", effect.fx);
                        self.leave::<()>(unsupported(&track.id, what), false)?;
                    }
                }
            }
            let sends = track
                .sends
                .iter()
                .filter_map(|send| {
                    place(&send.to).map(|bus_idx| SendPlan {
                        bus: bus_idx,
                        level: send.level.clone(),
                        pre_fader: send.pre_fader,
                    })
                })
                .collect();
            tracks.push(TrackPlan {
                id: track.id.clone(),
                to: track.bus.as_ref().map(|to| place(to).unwrap_or(lost)),
                sends,
                gain: self.prop(&track.params, "gain"),
                pan: self.prop(&track.params, "pan"),
                effects: track_effects,
                voices,
            });
        }
        let plan = SeqPlan {
            tracks,
            buses,
            duration: sequence.duration(),
        };
        Ok((Arc::new(plan), depth))
    }

    /// A property of a clip, track, or bus, or the catalog's default.
    fn prop(&self, params: &kerf_model::Params, name: &str) -> Param {
        params.get(name).cloned().unwrap_or_else(|| {
            Param::Static(
                self.catalog
                    .prop(Domain::Audio, name)
                    .map_or(Value::Number(0.0), |def| def.default.clone()),
            )
        })
    }

    fn shown(&self, track: &'a Track, sequence: &Sequence) -> Result<Vec<Shown<'a>>, PlanError> {
        let mut shown: Vec<Shown<'a>> = track
            .clips
            .iter()
            .map(|clip| Shown {
                clip,
                from: clip.start,
                to: clip.end(),
                fade_in: None,
                fade_out: None,
            })
            .collect();
        for transition in &track.transitions {
            let (Some(from), Some(to)) = (
                track.clip_index(transition.from.as_str()),
                track.clip_index(transition.to.as_str()),
            ) else {
                continue;
            };
            let cut = track.clips[from].end();
            let (before, after) = transition.split_at_cut(sequence.rate);
            let (start, end) = (cut - before, cut + after);
            let fade = match transition.fx.as_str() {
                // A picture's transition, which sound does not fade through.
                "kernel.transition" => None,
                "crossfade" => {
                    let curve = match transition.params.get("curve") {
                        Some(Param::Static(Value::Enum(curve))) => curve.clone(),
                        _ => match self
                            .catalog
                            .fx("crossfade")
                            .and_then(|def| def.find("curve"))
                            .map(|def| &def.default)
                        {
                            Some(Value::Enum(curve)) => curve.clone(),
                            _ => String::new(),
                        },
                    };
                    Some((start, end, curve == "equal-power"))
                }
                other => {
                    return Err(unsupported(&transition.id, format!("transition `{other}`")));
                }
            };
            shown[from].to = end;
            shown[from].fade_out = fade;
            shown[to].from = start;
            shown[to].fade_in = fade;
        }
        Ok(shown)
    }

    fn source_length(&self, clip: &Clip) -> Option<Time> {
        match &clip.content {
            Content::Media { media, .. } => self.project.media(media.as_str()).map(|m| m.duration),
            Content::Sequence { sequence, .. } => self
                .project
                .sequence(sequence.as_str())
                .map(Sequence::duration),
            Content::Generator { .. } | Content::Caption { .. } => None,
        }
    }

    fn plan_synth_generator(
        &self,
        clip: &Clip,
        params: &kerf_model::Params,
        sequence: &Sequence,
    ) -> Result<SynthVoicePlan, PlanError> {
        let recipe = static_str(params, "recipe").unwrap_or_else(|| "sav_felt_piano".to_owned());
        let seed = static_num(params, "seed", 1.0).max(0.0).round() as u64;
        let fallback_bpm = static_num(params, "bpm", 120.0).clamp(10.0, 960.0);
        let start_beat = static_num(params, "start_beat", 0.0).max(0.0);
        let tail_s = static_num(params, "tail_s", 1.5).clamp(0.0, 60.0);

        let mut external_files = Vec::new();
        let patch: SynthPatch = if let Some(patch_json) = static_str(params, "patch") {
            serde_json::from_str(&patch_json).map_err(|e| {
                PlanError::Invalid(format!("clip `{}` audio.synth `patch` JSON: {e}", clip.id))
            })?
        } else if let Some(patch_file) = static_str(params, "patch_file") {
            let resolved = resolve_sidecar(&self.base_dir, &patch_file);
            external_files.push(resolved.clone());
            let raw = std::fs::read_to_string(&resolved).map_err(|e| {
                PlanError::Invalid(format!(
                    "clip `{}` reading audio.synth `patch_file` `{}`: {e}",
                    clip.id,
                    resolved.display()
                ))
            })?;
            serde_json::from_str(&raw).map_err(|e| {
                PlanError::Invalid(format!(
                    "clip `{}` parsing SynthPatch JSON `{patch_file}`: {e}",
                    clip.id
                ))
            })?
        } else {
            recipes::by_name(&recipe, seed).ok_or_else(|| {
                PlanError::Invalid(format!(
                    "clip `{}` unknown audio.synth recipe `{recipe}`",
                    clip.id
                ))
            })?
        };

        let seq_tempo = sequence.tempo.as_ref().map(tempo_map_from_spec);
        let mut score: Score = if let Some(score_json) = static_str(params, "score") {
            serde_json::from_str(&score_json).map_err(|e| {
                PlanError::Invalid(format!("clip `{}` audio.synth `score` JSON: {e}", clip.id))
            })?
        } else if let Some(file_raw) = static_str(params, "file") {
            let resolved = resolve_sidecar(&self.base_dir, &file_raw);
            external_files.push(resolved.clone());
            let raw = std::fs::read_to_string(&resolved).map_err(|e| {
                PlanError::Invalid(format!(
                    "clip `{}` reading audio.synth `file` `{}`: {e}",
                    clip.id,
                    resolved.display()
                ))
            })?;
            serde_json::from_str(&raw).map_err(|e| {
                PlanError::Invalid(format!(
                    "clip `{}` parsing Score JSON `{file_raw}`: {e}",
                    clip.id
                ))
            })?
        } else {
            Score::new(fallback_bpm)
        };

        let tempo = if let Some(st) = seq_tempo {
            st
        } else if !score.tempo_map.changes.is_empty() {
            score.tempo_map.clone()
        } else {
            TempoMap::constant(fallback_bpm)
        };
        score.tempo_map = tempo;
        if start_beat > 0.0 {
            score = score.shifted(start_beat);
        }

        let sr = f64::from(RATE);
        let (mut events, mut end_sample) = compile_score_events(&score, sr);
        if start_beat > 0.0 {
            let base_sample = score.tempo_map.beat_to_sample(start_beat).max(0) as usize;
            for ev in &mut events {
                ev.sample = ev.sample.saturating_sub(base_sample);
            }
            end_sample = end_sample.saturating_sub(base_sample);
        }
        let tail_samples = (tail_s * sr).round() as usize;
        let clip_samples = (clip.duration.seconds().max(0.05) * sr).round() as usize;
        let total_samples = (end_sample + tail_samples).max(clip_samples).max(1);

        Ok(SynthVoicePlan {
            patch,
            score: Arc::new(score),
            events: Arc::new(events),
            total_samples,
            external_files,
        })
    }

    fn plan_sfx_generator(
        &self,
        clip: &Clip,
        params: &kerf_model::Params,
    ) -> Result<SfxVoicePlan, PlanError> {
        let duration_sec = clip.duration.seconds().max(0.05);
        let events: Vec<SfxEvent> = if let Some(ev_json) = static_str(params, "events") {
            serde_json::from_str(&ev_json).map_err(|e| {
                PlanError::Invalid(format!("clip `{}` audio.sfx `events` JSON: {e}", clip.id))
            })?
        } else if let Some(file_raw) = static_str(params, "file") {
            let resolved = resolve_sidecar(&self.base_dir, &file_raw);
            let raw = std::fs::read_to_string(&resolved).map_err(|e| {
                PlanError::Invalid(format!(
                    "clip `{}` reading audio.sfx file `{}`: {e}",
                    clip.id,
                    resolved.display()
                ))
            })?;
            serde_json::from_str(&raw).map_err(|e| {
                PlanError::Invalid(format!("clip `{}` parsing audio.sfx JSON: {e}", clip.id))
            })?
        } else {
            let kind = static_str(params, "kind").unwrap_or_else(|| "impact".to_owned());
            let intensity = static_num(params, "intensity", 0.8).clamp(0.0, 10.0);
            let pitch_hz = static_num(params, "pitch_hz", 220.0).clamp(20.0, 12_000.0);
            match kind.as_str() {
                "fire" => vec![SfxEvent::Fire {
                    time: Time::ZERO,
                    duration_sec,
                    intensity: intensity.clamp(0.05, 1.0),
                    crackle_rate: 28.0,
                    position: [0.0; 3],
                    gain: 1.0,
                }],
                "wind" => vec![SfxEvent::Wind {
                    time: Time::ZERO,
                    duration_sec,
                    speed: intensity.clamp(0.05, 1.0),
                    gustiness: 0.45,
                    position: [0.0; 3],
                    gain: 1.0,
                }],
                "riser" => vec![SfxEvent::Riser {
                    time: Time::ZERO,
                    duration_sec,
                    start_hz: (pitch_hz * 0.5).max(30.0),
                    end_hz: (pitch_hz * 8.0).min(12_000.0),
                    curve: 2.2,
                    noise_mix: 0.55,
                    stereo_spread: 0.75,
                    gain: intensity.min(1.5),
                }],
                "downlifter" => vec![SfxEvent::Downlifter {
                    time: Time::ZERO,
                    duration_sec,
                    start_hz: (pitch_hz * 8.0).min(12_000.0),
                    end_hz: (pitch_hz * 0.25).max(25.0),
                    curve: 2.0,
                    noise_mix: 0.5,
                    gain: intensity.min(1.5),
                }],
                "whoosh" => vec![SfxEvent::Whoosh {
                    time: Time::ZERO,
                    duration_sec,
                    pan_from: -0.8,
                    pan_to: 0.8,
                    peak_hz: pitch_hz.max(120.0),
                    width: 1.0,
                    gain: intensity.min(1.5),
                }],
                _ => vec![SfxEvent::Impact {
                    time: Time::ZERO,
                    sub_hz: (pitch_hz * 0.5).clamp(40.0, 180.0),
                    sub_end_hz: 32.0,
                    decay_sec: duration_sec.min(1.5),
                    punch: intensity.clamp(0.1, 1.0),
                    brightness: 0.6,
                    gain: intensity.min(1.5),
                }],
            }
        };

        Ok(SfxVoicePlan {
            events: Arc::new(events),
            listener: FoleyListener::default(),
            duration_sec,
        })
    }

    fn plan_foley_generator(
        &self,
        clip: &Clip,
        params: &kerf_model::Params,
        sequence: &Sequence,
    ) -> Result<FoleyVoicePlan, PlanError> {
        let duration_sec = clip.duration.seconds().max(0.05);
        let default_mat = parse_modal_material(&static_str(params, "material").unwrap_or_default());
        let scale = static_num(params, "scale", 1.0).clamp(0.0, 10.0) as f32;
        let events: Vec<FoleyEvent> = if let Some(ev_raw) = static_str(params, "events") {
            let trimmed = ev_raw.trim();
            if trimmed.eq_ignore_ascii_case("physics") || trimmed.eq_ignore_ascii_case("sequence") {
                let raw_events = self
                    .physics_foley
                    .map(|provider| provider(sequence.id.as_str(), default_mat))
                    .unwrap_or_default();
                let clip_start = clip.start.flicks();
                let clip_end = clip.end().flicks();
                raw_events
                    .into_iter()
                    .filter_map(|ev| shift_foley_event_to_clip(ev, clip_start, clip_end))
                    .collect()
            } else {
                serde_json::from_str(&ev_raw).map_err(|e| {
                    PlanError::Invalid(format!("clip `{}` audio.foley `events` JSON: {e}", clip.id))
                })?
            }
        } else if let Some(file_raw) = static_str(params, "file") {
            let resolved = resolve_sidecar(&self.base_dir, &file_raw);
            let raw = std::fs::read_to_string(&resolved).map_err(|e| {
                PlanError::Invalid(format!(
                    "clip `{}` reading audio.foley file `{}`: {e}",
                    clip.id,
                    resolved.display()
                ))
            })?;
            serde_json::from_str(&raw).map_err(|e| {
                PlanError::Invalid(format!("clip `{}` parsing audio.foley JSON: {e}", clip.id))
            })?
        } else {
            vec![FoleyEvent::Impact {
                time: Time::ZERO,
                position: [0.0; 3],
                impulse: 15.0,
                material: default_mat,
                pitch_scale: 1.0,
            }]
        };
        let lx = static_num(params, "listener_x", 0.0);
        let ly = static_num(params, "listener_y", 1.0);
        let lz = static_num(params, "listener_z", 2.5);
        let listener_yaw_deg = static_num(params, "listener_yaw", 0.0);
        let yaw_rad = listener_yaw_deg.to_radians();
        let listener = FoleyListener {
            position: [lx, ly, lz],
            right: [yaw_rad.cos(), 0.0, -yaw_rad.sin()],
            ..FoleyListener::default()
        };
        Ok(FoleyVoicePlan {
            events: Arc::new(events),
            listener,
            listener_yaw_deg,
            scale,
            duration_sec,
            sequence_id: sequence.id.as_str().to_owned(),
            clip_start: clip.start,
            acoustic_provider: self.acoustic_provider.clone(),
        })
    }

    /// A clip as it is heard, and how deep the sequences nested in what it plays go, counting
    /// it (0 for media/generators); `None` for a clip not heard.
    fn voice(
        &mut self,
        item: &Shown<'a>,
        sequence: &'a Sequence,
    ) -> Result<Option<(VoicePlan, usize)>, PlanError> {
        let clip = item.clip;
        let map: TimeMap<'static> = match clip.time_map() {
            Some(m) => m.into_owned(),
            None => match &clip.content {
                Content::Generator { fx, .. }
                    if matches!(
                        fx.as_str(),
                        "audio.synth" | "audio.sfx" | "audio.foley" | "audio.atomic"
                    ) =>
                {
                    TimeMap::new(clip.start, clip.duration, Time::ZERO, Speed::normal())
                        .into_owned()
                }
                _ => return Ok(None),
            },
        };
        // Heard over its span, kept inside the length of its media or nested sequence.
        let (mut lo, mut hi) = (item.from, item.to);
        if let Some(length) = self.source_length(clip) {
            let ends = (map.played_at(Time::ZERO), map.played_at(length));
            let (earliest, latest) = if map.is_reverse() {
                (ends.1, ends.0)
            } else {
                ends
            };
            lo = lo.max(earliest);
            hi = hi.min(latest);
        }
        let (lo, hi) = (sample_of(lo), sample_of(hi));
        if lo >= hi {
            return Ok(None);
        }
        let (source, depth) = match &clip.content {
            Content::Media { media, .. } => {
                let Some(media) = self.project.media(media.as_str()) else {
                    let missing = format!("clip `{}` uses missing media", clip.id);
                    return self.leave(PlanError::Invalid(missing), false);
                };
                if media.audio.is_none() {
                    return Ok(None);
                }
                (SourcePlan::Media(media.path.clone()), 0)
            }
            Content::Sequence {
                sequence: seq_id, ..
            } => {
                if self.nesting.len() >= MAX_NESTING || self.nesting.contains(seq_id) {
                    let deep = unsupported(&clip.id, "sequences nested this deep");
                    return self.leave(deep, true);
                }
                let Some(nested) = self.project.sequence(seq_id.as_str()) else {
                    let missing = format!("clip `{}` uses missing sequence `{seq_id}`", clip.id);
                    return self.leave(PlanError::Invalid(missing), false);
                };
                let key = (seq_id.clone(), clip.angle.clone());
                // Planned here, it would be planned one deeper than those planning it now.
                let room = MAX_NESTING - self.nesting.len() - 1;
                let (plan, depth) = match self.planned.get(&key) {
                    Some((plan, depth)) if *depth <= room => (plan.clone(), *depth),
                    reused => {
                        let reused = reused.is_some();
                        let left = self.left_for_nesting;
                        self.nesting.push(seq_id.clone());
                        let planned = self.sequence(nested, clip.angle.as_ref());
                        self.nesting.pop();
                        let planned = planned?;
                        // Kept only as it would be planned anywhere.
                        if !reused && self.left_for_nesting == left {
                            self.planned.insert(key, planned.clone());
                        }
                        planned
                    }
                };
                (SourcePlan::Nested(plan), depth + 1)
            }
            Content::Generator { fx, params, .. } => match fx.as_str() {
                "audio.synth" => match self.plan_synth_generator(clip, params, sequence) {
                    Ok(spec) => (SourcePlan::Synth(Arc::new(spec)), 0),
                    Err(err) => return self.leave(err, false),
                },
                "audio.sfx" => match self.plan_sfx_generator(clip, params) {
                    Ok(spec) => (SourcePlan::Sfx(Arc::new(spec)), 0),
                    Err(err) => return self.leave(err, false),
                },
                "audio.foley" => match self.plan_foley_generator(clip, params, sequence) {
                    Ok(spec) => (SourcePlan::Foley(Arc::new(spec)), 0),
                    Err(err) => return self.leave(err, false),
                },
                "audio.atomic" => {
                    let graph_param = static_str(params, "graph");
                    let fp = if graph_param.is_none() {
                        static_str(params, "file").map(|f| resolve_sidecar(&self.base_dir, &f))
                    } else {
                        None
                    };
                    let external_files = fp.clone().into_iter().collect();
                    match crate::atomic::parse_atomic_clip_spec(clip.id.as_str(), graph_param, fp) {
                        Ok(graph) => (
                            SourcePlan::Atomic(Arc::new(AtomicVoicePlan {
                                graph,
                                external_files,
                            })),
                            0,
                        ),
                        Err(msg) => return self.leave(PlanError::Invalid(msg), false),
                    }
                }
                _ => return Ok(None),
            },
            Content::Caption { .. } => return Ok(None),
        };
        let mut effects = Vec::new();
        for effect in clip.effects.iter().filter(|effect| effect.enabled) {
            match EffectPlan::lower_with_acoustic(
                self.catalog,
                effect,
                Some(&self.base_dir),
                sequence.id.as_str(),
                self.acoustic_provider.clone(),
            ) {
                Some(plan) => effects.push(plan),
                None => {
                    let what = format!("effect `{}` on sound", effect.fx);
                    return self.leave(unsupported(&clip.id, what), false);
                }
            }
        }
        let fade = |fade: Option<(Time, Time, bool)>| {
            fade.map(|(start, end, equal_power)| Fade {
                start: sample_of(start),
                end: sample_of(end),
                equal_power,
            })
        };
        let voice = VoicePlan {
            lo,
            hi,
            from: item.from,
            start: clip.start,
            map,
            source,
            gain: self.prop(&clip.props, "gain"),
            pan: self.prop(&clip.props, "pan"),
            effects,
            fade_in: fade(item.fade_in),
            fade_out: fade(item.fade_out),
        };
        Ok(Some((voice, depth)))
    }
}

/// Shift a sequence-time [`FoleyEvent`] into clip-local time `[0, clip_end - clip_start)`,
/// dropping events outside the clip's active timeline window.
fn shift_foley_event_to_clip(ev: FoleyEvent, clip_start: i64, clip_end: i64) -> Option<FoleyEvent> {
    let f = ev.time().flicks();
    if f < clip_start || f >= clip_end {
        return None;
    }
    Some(ev.with_time(Time::from_flicks(f - clip_start)))
}
