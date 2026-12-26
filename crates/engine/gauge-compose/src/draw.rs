//! A sequence drawn from Gauge's model, in linear light, with the drawing
//! of `gauge-draw`:
//!
//! - Picture tracks stack in sequence order, and captions play over them
//!   all. A nested sequence is drawn at its own canvas and frame rate, at
//!   the time its clip maps to (`gauge_model::TimeMap::nested`).
//! - A clip's picture is fitted to the canvas as the graph fits it, its
//!   masks and crop cut it, its effects run on it, and it is scaled,
//!   flipped, rotated about its anchor, and moved onto the canvas with its
//!   opacity and blend mode. Opaque media left where fitting puts it is
//!   letterboxed with black, as the graph pads it.
//! - Video transitions (`kernel.transition@1`) mix the two clips' pictures,
//!   each drawn as it shows there, across the cut via Gauge's unified kernel
//!   runtime (`gauge-kernel`).
//! - Titles are text centered on a transparent canvas, solids a color, and
//!   an adjustment layer applies its effects to the picture beneath it.
//! - A clip's effects (`kernel.fx@1`) run on its picture in order, after its
//!   masks, via Gauge's unified programmable kernel runtime (`crate::domains`).

use crate::footage::{frame_count, ClipSource, Pictures};
use crate::{domains, frames};
use crate::{Accel, ComposeError, ComposeOptions, Frame, Pass, PassOutput};
use gauge_color::HdrOutput;
use gauge_draw::blend::{composite, composite_placed, composite_placed_ewa, composite_smeared};
use gauge_draw::effect::Files;
use gauge_draw::source::{premultiplied, PictureSource, SourceRun};
use gauge_draw::text::{self, Justify, Text};
use gauge_draw::{mask, Affine, Affine3, Blend, Image, Rect, Vec2};
use gauge_geom::place::{fitted, Camera, Geometry, Lens, Parent, Rigid, Taken};
use gauge_model::program::canvas;
use gauge_model::{
    Catalog, Clip, Content, Domain, Effect, FxDef, Id, Media, MotionPath, Param, ParamType, Params,
    PastEnd, Project, Rate, Rgba, Sequence, Time, TimeMap, Track, TrackKind, Value,
};
use rayon::prelude::*;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

mod audio_signals;
mod bevel;
mod builder;
mod dod;
mod effects;
mod focus;
mod geometry;
mod gpu;
mod heard;
mod ids;
pub(crate) mod kernel;
mod output;
mod plan;
mod ready;
mod share;
mod spare;
mod stack;
pub(crate) mod three_d;
mod titles;

pub use gpu::gpu_settled;

pub(crate) use builder::silent_to_effects;
use builder::*;
use effects::*;
use geometry::*;
use heard::*;
use ids::*;
use plan::*;
use ready::*;
use share::*;
use stack::*;
use titles::*;

pub use ids::ID_COLORS;
pub(crate) use share::{Shared, MOST_SHARING};
pub(crate) use three_d::physics::env_cache::SimEnvTimelineCache;
pub use three_d::physics::{ClothReading, SequenceWorldSpec};
pub use three_d::world::{Form, InDepth, World};

/// Extract the deterministic `gauge-sim` world specification for a sequence's `physics=dynamic|static`
/// clips without opening media decoders. Returns `None` when no clip enables physics.
pub fn sequence_world_spec(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
) -> Result<Option<SequenceWorldSpec>> {
    let plan = crate::CompiledWorldsheet::compile(project, catalog, sequence)
        .map_err(|error| ComposeError::Invalid(error.to_string()))?;
    Ok(plan.pictures()?.world_spec())
}

/// What the compositor's own simulation of the `physics=cloth` clip `clip` says of it at each
/// of `times` (sequence time), with the sequence's rigid bodies in its way as they are when it
/// is drawn. `None` when the sequence simulates no cloth of that id.
pub fn sequence_cloth_readings(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    clip: &str,
    times: &[Time],
) -> Result<Option<Vec<ClothReading>>> {
    let plan = crate::CompiledWorldsheet::compile(project, catalog, sequence)
        .map_err(|error| ComposeError::Invalid(error.to_string()))?;
    Ok(plan.pictures()?.cloth_readings(clip, times))
}

/// Extract physics-synchronized 3D contact impulse [`gauge_audio::foley::FoleyEvent`]s directly
/// from a sequence's inline `physics=dynamic|static` clips without requiring a disk sidecar.
pub fn sequence_foley_events(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    material: gauge_audio::foley::ModalMaterial,
) -> Result<Vec<gauge_audio::foley::FoleyEvent>> {
    let plan = crate::CompiledWorldsheet::compile(project, catalog, sequence)
        .map_err(|error| ComposeError::Invalid(error.to_string()))?;
    let seq = plan.sequence();
    let planned = plan.pictures()?;
    Ok(planned.extract_foley_for(seq.id.as_str(), seq.duration(), material, None))
}

/// A program's pictures as they are planned once ([`Builder`]), for every drawing of it: its
/// sequence first, then the sequences nested in it, and the media clips they decode. What a
/// drawing asks of it beyond that is its own ([`Drawing::of`]).
pub(crate) struct Planned {
    /// The program's sequence first, then the sequences nested in it.
    sequences: Vec<SequencePlan>,
    clips: Vec<ClipSource>,
    /// What the files its effects name say against drawing it, a LUT that cannot be read: what
    /// refuses a drawing of it, and not what is planned.
    files: Option<ComposeError>,
    /// The same sequences with what their effects hear of their sound bound in, made when the
    /// first drawing of them is ([`Self::bound`]): the sound mixed and measured once for all.
    bound: std::sync::OnceLock<Bound>,
}

/// [`Planned`]'s sequences as they are drawn, with what their effects hear.
struct Bound {
    sequences: Vec<SequencePlan>,
    /// The sound of media files, decoded for the mixer that makes the tracks effects draw.
    sounds: Arc<dyn gauge_audio::Library>,
}

impl Planned {
    /// Plan the pictures and 3D physics worlds of `top` (and all sequences nested in it) once,
    /// without invoking audio planning up front so [`crate::CompiledWorldsheet::heard`] can reuse
    /// this single plan for live foley and 4D BVH acoustics.
    pub(crate) fn new(project: &Project, catalog: &Catalog, top: &Sequence) -> Result<Self> {
        let mut builder = Builder {
            project,
            catalog,
            sequences: Vec::new(),
            built: HashMap::new(),
            clips: Vec::new(),
            nesting: vec![top.id.clone()],
            effects: Vec::new(),
            hdr: HdrOutput::new(top.color).is_some(),
        };
        // The program's sequence is planned first, so it is the first.
        builder.sequences.push(None);
        let plan = builder.sequence(top)?;
        builder.sequences[0] = Some(plan);
        let files = files_named(&builder.effects).err();
        let sequences = builder
            .sequences
            .into_iter()
            .map(|plan| {
                plan.expect("a sequence that could not be planned fails the build, hidden or not")
            })
            .collect();
        Ok(Self {
            sequences,
            clips: builder.clips,
            files,
            bound: std::sync::OnceLock::new(),
        })
    }

    /// Whether a drawing of it can be made: no file its effects name refuses it.
    pub(crate) fn drawable(&self) -> Result<()> {
        match &self.files {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    /// The `gauge-sim` world of the program's sequence, from its clips that take part in one.
    pub(crate) fn world_spec(&self) -> Option<SequenceWorldSpec> {
        self.world_spec_of(&self.sequences[0])
    }

    /// Single shared Layer-1 [`SimEnvTimelineCache`] of the program's top sequence, if declared.
    pub(crate) fn env_cache(&self) -> Option<Arc<std::sync::Mutex<SimEnvTimelineCache>>> {
        self.sequences
            .first()
            .and_then(|seq| seq.env_cache.as_ref().map(Arc::clone))
    }

    fn world_spec_of(&self, plan: &SequencePlan) -> Option<SequenceWorldSpec> {
        three_d::physics::build_sequence_world(
            &plan.tracks,
            &plan.rigs,
            (plan.width, plan.height),
            plan.rate,
        )
    }

    fn sequence_plan(&self, seq_id: &str) -> Option<&SequencePlan> {
        self.sequences
            .iter()
            .find(|plan| plan.id.as_str() == seq_id)
    }

    /// Extract rigid impacts, stick-slip friction, and cloth rustle excitations for `seq_id`
    /// directly from this already-planned world (reusing its cloth physics runtime and never
    /// re-running `Planned::new_in_dir`), remapped through `warp_override` or the sequence's own
    /// `TimeWarp`.
    pub(crate) fn extract_foley_for(
        &self,
        seq_id: &str,
        obs_duration: Time,
        material: gauge_audio::foley::ModalMaterial,
        warp_override: Option<&gauge_model::TimeWarp>,
    ) -> Vec<gauge_audio::foley::FoleyEvent> {
        let Some(plan) = self.sequence_plan(seq_id) else {
            return Vec::new();
        };
        let effective_warp = warp_override.or(plan.warp.as_ref());
        let world_duration = match effective_warp {
            Some(w) => {
                let mut max_w = obs_duration.max(Time::ZERO);
                let samples = 64usize;
                for k in 0..=samples {
                    let frac = (k as f64) / (samples as f64);
                    let obs_t =
                        Time::from_flicks((obs_duration.flicks() as f64 * frac).round() as i64);
                    max_w = max_w.max(w.eval(obs_t));
                }
                max_w
            }
            None => obs_duration,
        };
        let mut events = Vec::new();
        if let Some(env_arc) = plan.env_cache.as_ref() {
            let mut cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            events.extend(cache.foley_events_up_to(world_duration));
        }
        if let Some(phys_arc) = plan.physics.as_ref() {
            let mut phys = phys_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            events.extend(three_d::physics::extract_rigid_foley_events(
                &mut phys,
                world_duration,
                material,
            ));
            events.extend(three_d::physics::extract_cloth_foley_events(
                &mut phys,
                world_duration,
            ));
        } else if plan.env_cache.is_none()
            && let Some(world) = self.world_spec_of(plan)
        {
            events.extend(three_d::physics::extract_sequence_foley_events(
                &world,
                world_duration,
                material,
            ));
        }
        events.sort_by_key(|ev| ev.time().flicks());
        match effective_warp {
            Some(w) => gauge_audio::warp_foley_events(&events, w, obs_duration),
            None => events,
        }
    }

    /// Synthesize unified Layer-P 48 kHz stereo PCM (`AcousticBody` + `AnalogCircuit` +
    /// `AcousticCavity` + collider foley at `AcousticMic`) for `seq_id` from its shared
    /// [`SimEnvTimelineCache`] (with automatic [`gauge_model::TimeWarp`] pullback).
    pub(crate) fn extract_world_audio_for(
        &self,
        seq_id: &str,
        obs_duration: Time,
        warp_override: Option<&gauge_model::TimeWarp>,
        include_foley_only: bool,
    ) -> Option<Arc<Vec<f32>>> {
        let plan = self.sequence_plan(seq_id)?;
        let env_arc = plan.env_cache.as_ref()?;
        let effective_warp = warp_override.or(plan.warp.as_ref());
        let mut cache = env_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.render_world_audio_up_to(obs_duration, effective_warp, include_foley_only)
    }

    /// Snapshot the top sequence's unified 6-buffer OpenCL/GPU-ready [`gauge_sim::WorldArena`]
    /// at `at` from its shared Layer-1 [`SimEnvTimelineCache`] (when declared) or Merkle-cached
    /// [`gauge_sim::MultiphysicsTimeline`].
    pub(crate) fn physics_arena_at(&self, at: Time) -> Option<gauge_sim::WorldArena> {
        let sequence = self.sequences.first()?;
        if let Some(env_arc) = sequence.env_cache.as_ref() {
            let mut cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            return cache.arena_at(at);
        }
        let world = sequence.physics.as_ref()?;
        let shared = world
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .shared_timeline();
        let mut tl = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(tl.arena_at(at).clone())
    }

    /// Total deterministic physics steps replayed on the shared [`gauge_sim::MultiphysicsTimeline`].
    #[cfg(test)]
    pub(crate) fn physics_replay_steps(&self) -> u64 {
        let Some(sequence) = self.sequences.first() else {
            return 0;
        };
        let Some(world) = sequence.physics.as_ref() else {
            return 0;
        };
        let shared = world
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .shared_timeline();
        let tl = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tl.total_replay_steps()
    }

    /// Build a single per-`seq_id` [`gauge_audio::AcousticTransferProvider`] covering both the top
    /// sequence and every nested sequence in this plan, plus a deterministic `scene_digest` for
    /// audio cache invalidation.
    pub(crate) fn build_acoustic_provider(
        &self,
        top_warp_override: Option<&gauge_model::TimeWarp>,
    ) -> (
        Option<Arc<gauge_audio::AcousticTransferProvider>>,
        Option<u64>,
    ) {
        enum AcousticBackdrop {
            SimEnv(Arc<std::sync::Mutex<three_d::physics::env_cache::SimEnvTimelineCache>>),
            Legacy(Arc<three_d::physics::SequenceAcousticScene>),
        }
        let mut scenes: HashMap<String, (AcousticBackdrop, Option<gauge_model::TimeWarp>)> =
            HashMap::new();
        let mut hasher = DefaultHasher::new();
        let mut has_digest_material = false;
        let top_id = self
            .sequences
            .first()
            .map(|s| s.id.as_str().to_owned())
            .unwrap_or_default();

        for (idx, plan) in self.sequences.iter().enumerate() {
            let warp = if idx == 0 {
                top_warp_override.cloned().or_else(|| plan.warp.clone())
            } else {
                plan.warp.clone()
            };
            if let Some(w) = &warp {
                has_digest_material = true;
                plan.id.as_str().hash(&mut hasher);
                format!("{w:?}").hash(&mut hasher);
            }
            if let Some(env_arc) = plan.env_cache.as_ref() {
                let d = env_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .digest();
                has_digest_material = true;
                plan.id.as_str().hash(&mut hasher);
                d.hash(&mut hasher);
                scenes.insert(
                    plan.id.as_str().to_owned(),
                    (AcousticBackdrop::SimEnv(Arc::clone(env_arc)), warp),
                );
            } else if let Some(world) = self.world_spec_of(plan) {
                let shared_timeline = plan.physics.as_ref().map(|p| {
                    p.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .shared_timeline()
                });
                let scene = Arc::new(three_d::physics::SequenceAcousticScene::from_world_shared(
                    &world,
                    shared_timeline,
                ));
                has_digest_material = true;
                plan.id.as_str().hash(&mut hasher);
                scene.scene_digest.hash(&mut hasher);
                scenes.insert(
                    plan.id.as_str().to_owned(),
                    (AcousticBackdrop::Legacy(scene), warp),
                );
            }
        }

        let scene_digest = has_digest_material.then(|| hasher.finish());
        if scenes.is_empty() {
            return (None, scene_digest);
        }
        let scenes = Arc::new(scenes);
        let provider: Arc<gauge_audio::AcousticTransferProvider> = Arc::new(
            move |seq_id: &str,
                  emitter_ref: &str,
                  obs_at: Time,
                  emitter_hint: &gauge_geom::acoustics::AcousticEmitter,
                  listener_hint: &gauge_geom::acoustics::AcousticListener| {
                let entry = scenes.get(seq_id).or_else(|| scenes.get(&top_id));
                match entry {
                    Some((AcousticBackdrop::SimEnv(env_arc), warp)) => {
                        let mut cache = env_arc
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        cache.solve_acoustic_transfer(
                            emitter_ref,
                            obs_at,
                            emitter_hint,
                            listener_hint,
                            warp.as_ref(),
                        )
                    }
                    Some((AcousticBackdrop::Legacy(scene), warp)) => scene.solve_transfer(
                        emitter_ref,
                        obs_at,
                        emitter_hint,
                        listener_hint,
                        warp.as_ref(),
                    ),
                    None => {
                        let empty_bvh = gauge_geom::bvh::TriangleBvh::default();
                        let empty_scene =
                            gauge_geom::acoustics::AcousticScene::new(&empty_bvh, &[]);
                        gauge_geom::acoustics::solve_acoustic_transfer(
                            &empty_scene,
                            emitter_hint,
                            listener_hint,
                        )
                    }
                }
            },
        );
        (Some(provider), scene_digest)
    }

    /// The simulated cloth `clip` of the program's sequence at each of `times`.
    pub(crate) fn cloth_readings(&self, clip: &str, times: &[Time]) -> Option<Vec<ClothReading>> {
        let mut world = self.sequences[0].physics.as_ref()?.lock().ok()?;
        times
            .iter()
            .map(|at| world.cloth_reading(clip, *at))
            .collect()
    }

    /// Bind audio stems and precompute audio-reactive curves for `self.sequences` using the
    /// already-compiled audio from `worldsheet` (reusing its physics foley and 4D BVH acoustics
    /// providers for both top-level and nested sequences).
    fn bind_sequences(
        &self,
        worldsheet: &crate::CompiledWorldsheet,
        top_heard_override: Option<Option<gauge_audio::Program>>,
        sounds: &Arc<dyn gauge_audio::Library>,
    ) -> Vec<SequencePlan> {
        let mut sequences = self.sequences.clone();
        let top_heard = match top_heard_override {
            Some(h) => h,
            None => {
                let heard = worldsheet.heard();
                silent_to_effects(
                    worldsheet.sequence(),
                    heard.as_ref().map(|(_, left)| left.as_slice()),
                );
                heard.ok().map(|(program, _)| program)
            }
        };
        for (idx, plan) in sequences.iter_mut().enumerate() {
            let seq_heard = if idx == 0 {
                top_heard.clone()
            } else {
                let res = worldsheet.compile_nested_heard(plan.id.as_str());
                if let Some(seq_model) = worldsheet.project().sequence(plan.id.as_str()) {
                    silent_to_effects(seq_model, res.as_ref().map(|(_, left)| left.as_slice()));
                }
                res.ok().map(|(p, _)| p)
            };
            for sound in &mut plan.sounds {
                sound.stem = if sound.id == "__world_mix" {
                    seq_heard.clone()
                } else {
                    seq_heard.as_ref().and_then(|p| p.track(sound.id.as_str()))
                };
            }
            audio_signals::bind_sequence_audio(plan, sounds);
        }
        sequences
    }

    /// The sequences as they are drawn, with their sound bound in for the effects that hear it.
    fn bound(&self, worldsheet: &crate::CompiledWorldsheet) -> &Bound {
        self.bound.get_or_init(|| {
            let sounds: Arc<dyn gauge_audio::Library> = Arc::new(audio_signals::Decodes::default());
            let sequences = self.bind_sequences(worldsheet, None, &sounds);
            Bound { sequences, sounds }
        })
    }
}

type Result<T> = std::result::Result<T, ComposeError>;

thread_local! {
    static PASS_OVERRIDE: std::cell::Cell<Option<Pass>> = const { std::cell::Cell::new(None) };
}

/// A program ready to draw.
pub(crate) struct Drawing {
    /// How the program leaves, when it is an HDR sequence.
    hdr: Option<HdrOutput>,
    /// The program's sequence first, then the sequences nested in it.
    sequences: Vec<SequencePlan>,
    pictures: Pictures,
    /// The sound of media files, decoded for the mixer that makes the tracks effects draw.
    sounds: Arc<dyn gauge_audio::Library>,
    captions: bool,
    accel: Accel,
    keep_frames: bool,
    disk: Option<std::sync::Arc<crate::disk::DiskFrames>>,
    /// What is drawn of the program.
    pass: Pass,
    /// The colors of the clips a matte is of, as an ids pass writes them: none where no matte
    /// is drawn.
    matte: Vec<[u8; 3]>,
    /// An ids pass, or a matte, with each clip laid down whole or not at all at each pixel
    /// ([`ComposeOptions::hard_edges`]).
    hard: bool,
    /// The color each clip that draws has in an ids pass, in the order they are told in.
    ids: Vec<(Id, Rgba)>,
    /// Only the clips a model films are drawn ([`ComposeOptions::only_filmed`]).
    only_filmed: bool,
    /// How long a frame is, for a motion pass: the sequence's, or [`ComposeOptions::rate`]'s.
    step: Time,
    /// How much of a frame's height a file of [`ComposeOptions::shape`] keeps, which a motion
    /// pass measures by: all of it for a file of the sequence's shape or a taller one.
    kept: f64,
    /// Clear pictures the size of a frame, to draw a clip alone on and lay it down hard, kept to
    /// be drawn on again: a picture that size made anew for each clip took more than drawing it.
    clear: std::sync::Mutex<Vec<Image>>,
    /// Bounded cross-frame LRU cache for CPU title rasters keyed by [`title_key`], matching GPU's
    /// `image_kept` cache so static titles and completed reveals are rasterized once per compositor.
    titles: std::sync::Mutex<Vec<(String, Arc<Image>)>>,
    /// The work it shares with drawings of other passes of the sequence ([`crate::Compositor::passes`]).
    sharing: Option<Sharing>,
    /// Configured GLINT mode (`Auto` watches the process-wide optical oracle digest for hot-reload).
    pub(super) glint_mode: gauge_gpu::optical::OpticalMode,
    /// Resolved Tier-2 optical residual oracle (`ZeroModelOpticalResidual` or embedded `GLINT`)
    /// paired with the global digest it was resolved from.
    pub(super) optical_oracle:
        std::sync::Mutex<(u64, Arc<dyn gauge_gpu::optical::OpticalResidualOracle>)>,
    /// Optional GLINT ODE step override (`1..=4`).
    pub(super) glint_nfe: Option<u32>,
    /// Lazy stateful causal session for sequential/scrubbed Tier-2 optical refinement.
    pub(super) optical_session:
        std::sync::Mutex<Option<Box<dyn gauge_gpu::optical::OpticalResidualSession>>>,
    /// Last refined timestamp for detecting cuts/seeks and flushing causal memory.
    pub(super) optical_last_at: std::sync::Mutex<Option<Time>>,
}

impl Drawing {
    pub(super) fn current_optical_oracle(
        &self,
    ) -> Arc<dyn gauge_gpu::optical::OpticalResidualOracle> {
        let mut guard = self
            .optical_oracle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.glint_mode == gauge_gpu::optical::OpticalMode::Auto {
            let live = gauge_gpu::optical::optical_residual_digest_u64();
            if guard.0 != live
                && let Ok(fresh) = gauge_gpu::optical::resolve_optical_residual(&self.glint_mode)
            {
                guard.0 = live;
                guard.1 = fresh;
                *self
                    .optical_session
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
                *self
                    .optical_last_at
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
            }
        }
        Arc::clone(&guard.1)
    }

    pub fn new(project: &Project, catalog: &Catalog, options: &ComposeOptions) -> Result<Self> {
        let plan = crate::CompiledWorldsheet::compile_in_dir(
            project,
            catalog,
            options.sequence.as_deref(),
            options.base_dir.as_deref(),
        )
        .map_err(|error| ComposeError::Invalid(error.to_string()))?;
        Self::of(&plan, options)
    }

    /// A drawing of `plan`'s program as `options` ask, from its pictures as they are planned
    /// once. The sequence drawn is the plan's: `options` naming another is refused.
    pub fn of(plan: &crate::CompiledWorldsheet, options: &ComposeOptions) -> Result<Self> {
        let top = plan.sequence();
        if let Some(asked) = options.sequence.as_deref()
            && asked != top.id.as_str()
        {
            return Err(ComposeError::Invalid(format!(
                "sequence `{asked}` is not the one planned, `{}`",
                top.id
            )));
        }
        let optical_oracle = gauge_gpu::optical::resolve_optical_residual(&options.glint)
            .map_err(ComposeError::Invalid)?;
        let optical_digest = gauge_gpu::optical::optical_residual_digest_u64();
        // A matte is the ids pass with one clip's color made white.
        let pass = match options.matte.is_empty() {
            false => Pass::Ids,
            true => options.pass,
        };
        let planned = plan.pictures()?;
        planned.drawable()?;
        let bound = planned.bound(plan);
        let mut sequences = if let Some(warp) = options.warp.as_ref()
            && top.warp.as_ref() != Some(warp)
        {
            let warped_heard = plan
                .compile_top_heard_with_warp(Some(warp))
                .ok()
                .map(|(p, _)| p);
            planned.bind_sequences(plan, Some(warped_heard), &bound.sounds)
        } else {
            bound.sequences.clone()
        };
        // Each clip keeps the color it has with all of them drawn, whichever are left out.
        let ids = told_ids(&sequences);
        let matte = matte_colors(&options.matte, &ids)?;
        if options.only_filmed {
            only_filmed(&mut sequences[0], &top.id)?;
        }
        if let Some(seq0) = sequences.first_mut()
            && let Some(warp) = options.warp.clone()
        {
            seq0.warp = Some(warp);
        }
        Ok(Self {
            hdr: HdrOutput::new(top.color),
            sequences,
            pictures: Pictures::new(planned.clips.clone()),
            sounds: bound.sounds.clone(),
            captions: options.captions,
            accel: options.accel,
            keep_frames: options.keep_frames,
            disk: options.frame_folder.as_deref().map(crate::disk::open),
            pass,
            matte,
            hard: options.hard_edges && pass == Pass::Ids,
            ids,
            only_filmed: options.only_filmed,
            step: options.rate.unwrap_or(top.rate).time_of(1),
            kept: options.shape.map_or(1.0, |(wide, tall)| {
                let frame = f64::from(top.width.max(1)) / f64::from(top.height.max(1));
                (frame * f64::from(tall.max(1)) / f64::from(wide.max(1))).min(1.0)
            }),
            clear: std::sync::Mutex::default(),
            titles: std::sync::Mutex::default(),
            sharing: None,
            glint_mode: options.glint.clone(),
            optical_oracle: std::sync::Mutex::new((optical_digest, optical_oracle)),
            glint_nfe: options.glint_nfe,
            optical_session: std::sync::Mutex::new(None),
            optical_last_at: std::sync::Mutex::new(None),
        })
    }

    /// Share the work that is the same in every pass with the other drawings of `shared`, as
    /// drawing `me` of them.
    pub fn share_with(&mut self, shared: Arc<Shared>, me: usize) {
        self.sharing = Some(Sharing { shared, me });
    }

    /// Pointer identity of the top sequence's shared `Arc<Mutex<SimEnvTimelineCache>>`.
    pub fn env_cache_ptr(&self) -> Option<usize> {
        self.sequences
            .first()
            .and_then(|seq| seq.env_cache.as_ref().map(|arc| Arc::as_ptr(arc) as usize))
    }

    /// A clear picture of `w` by `h`: one kept, or a new one.
    fn clear_picture(&self, w: usize, h: usize) -> Image {
        let mut kept = self
            .clear
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match kept
            .iter()
            .position(|picture| (picture.w, picture.h) == (w, h))
        {
            Some(at) => kept.swap_remove(at),
            None => Image::new(w, h),
        }
    }

    /// Keep `picture`, clear again, for [`Self::clear_picture`]: as many as are drawn on at once.
    fn keep_clear(&self, picture: Image) {
        let mut kept = self
            .clear
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if kept.len() < 16 {
            kept.push(picture);
        }
    }

    /// Rasterize `title` on `run`, reusing the cached `Arc<Image>` when `title_key` matches.
    fn title_cached(&self, title: &TitlePlan, run: &SourceRun) -> Arc<Image> {
        const MAX_ENTRIES: usize = 16;
        const MAX_BYTES: usize = 128 * 1024 * 1024;
        let key = title_key(title, run);
        {
            let mut cache = self
                .titles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(pos) = cache.iter().position(|(k, _)| k == &key) {
                let entry = cache.remove(pos);
                let hit = entry.1.clone();
                cache.push(entry);
                return hit;
            }
        }
        let drawn = Arc::new(title_on(title, run));
        let entry_bytes = drawn.px.len() * std::mem::size_of::<f32>();
        if entry_bytes <= MAX_BYTES {
            let mut cache = self
                .titles
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !cache.iter().any(|(k, _)| k == &key) {
                cache.push((key, drawn.clone()));
                let mut total_bytes: usize = cache
                    .iter()
                    .map(|(_, img)| img.px.len() * std::mem::size_of::<f32>())
                    .sum();
                while cache.len() > MAX_ENTRIES || (total_bytes > MAX_BYTES && cache.len() > 1) {
                    let evicted = cache.remove(0);
                    total_bytes =
                        total_bytes.saturating_sub(evicted.1.px.len() * std::mem::size_of::<f32>());
                }
            }
        }
        drawn
    }

    /// Effective pass being drawn on this thread (allowing camera AOV sub-passes during `Picture`).
    #[inline]
    pub(super) fn current_pass(&self) -> Pass {
        PASS_OVERRIDE.with(|slot| slot.get()).unwrap_or(self.pass)
    }

    /// Whether hard-edged unblended IDs are active (either primary `Pass::Ids` with `hard_edges`
    /// or a camera `Pass::Ids` AOV sub-pass, respecting `with_pass` overrides).
    #[inline]
    pub(super) fn is_hard(&self) -> bool {
        PASS_OVERRIDE.with(|slot| match slot.get() {
            Some(pass) => pass == Pass::Ids,
            None => self.hard,
        })
    }

    /// Run `body` with `pass` active on this thread, restoring any previous override on exit/panic.
    pub(super) fn with_pass<R>(&self, pass: Pass, body: impl FnOnce() -> R) -> R {
        struct Guard(Option<Pass>);
        impl Drop for Guard {
            fn drop(&mut self) {
                PASS_OVERRIDE.with(|slot| slot.set(self.0));
            }
        }
        let prev = PASS_OVERRIDE.with(|slot| {
            let old = slot.get();
            slot.set(Some(pass));
            old
        });
        let _guard = Guard(prev);
        body()
    }

    /// A clip's blend, which a pass does not have: it is laid over what is behind it.
    fn blend(&self, blend: Blend) -> Blend {
        if self.current_pass() == Pass::Picture {
            blend
        } else {
            Blend::Normal
        }
    }

    /// `picture`, a clip's own with all done to it, which `placement` has on the output, as the
    /// pass drawn has it: where it was, in the clip's color, or by how near each of its pixels is.
    fn as_pass(
        &self,
        sequence: &SequencePlan,
        plan: &ClipPlan,
        picture: &mut Image,
        placement: &Placement,
        (at, scale): (Time, f64),
        size: (usize, usize),
    ) {
        let to_output = &placement.to_output;
        match self.current_pass() {
            Pass::Picture => {}
            Pass::Motion => {
                // The clip a frame on, and where what is at an output pixel now is then, as the
                // clip is placed then. One placed nowhere now, at no size, goes nowhere.
                let Some(moving) = sequence.moving(plan, at, scale) else {
                    three_d::shade_still(picture);
                    return;
                };
                let (there, moved) = moving.to(at + self.step);
                let height = size.1 as f64 * self.kept;
                if plan.three_d {
                    let now = three_d::Scene::at(sequence, at, size);
                    let next = three_d::Scene::ahead(sequence, at, self.step, size);
                    // The picture's own pixels a frame on, as they are now in `placement`.
                    let there = there.with(moved.then_apply(to_output));
                    three_d::shade_by_motion(
                        (&now, &next),
                        plan,
                        picture,
                        (placement, &there),
                        height,
                    );
                } else {
                    three_d::shade_by_motion_flat(picture, to_output, &moved, height);
                }
            }
            Pass::Ids => {
                let [r, g, b, _] = self.id_color(&plan.clip.id);
                flat(picture, [r, g, b]);
            }
            Pass::Depth | Pass::Relative if plan.three_d => {
                let scene = three_d::Scene::at(sequence, at, size);
                three_d::shade_by_depth(&scene, plan, picture, placement);
            }
            Pass::Depth | Pass::Relative => flat(picture, [0.0; 3]),
            Pass::Normals if plan.three_d => {
                let scene = three_d::Scene::at(sequence, at, size);
                three_d::shade_by_facing(&scene, plan, picture, placement);
            }
            Pass::Normals => flat(picture, [0.0; 3]),
            Pass::Clay if plan.three_d => {
                let scene = three_d::Scene::at(sequence, at, size);
                three_d::shade_by_clay(&scene, plan, picture, placement);
            }
            Pass::Clay => flat(picture, three_d::clay_backdrop_color()),
            Pass::Cue if plan.three_d => {
                let [r, g, b, _] = self.id_color(&plan.clip.id);
                let scene = three_d::Scene::at(sequence, at, size);
                three_d::shade_by_cue(&scene, plan, picture, placement, [r, g, b]);
            }
            Pass::Cue => {
                let [r, g, b, _] = self.id_color(&plan.clip.id);
                flat(picture, [r, g, b]);
            }
        }
    }

    pub fn size(&self) -> (u32, u32) {
        (self.sequences[0].width, self.sequences[0].height)
    }

    pub fn rate(&self) -> Rate {
        self.sequences[0].rate
    }

    pub fn duration(&self) -> Time {
        self.sequences[0].duration
    }

    pub fn problems(&self) -> Vec<String> {
        self.pictures
            .problems()
            .into_iter()
            .map(|(_, problem)| problem)
            .collect()
    }

    /// The plan of the program's mesh clip `id`, and its sequence's.
    fn mesh_plan(&self, id: &str) -> Option<(&SequencePlan, &ClipPlan)> {
        let sequence = self.sequences.first()?;
        sequence
            .tracks
            .iter()
            .flat_map(|track| &track.shown)
            .map(|shown| &shown.plan)
            .find(|plan| plan.clip.id.as_str() == id && matches!(plan.source, Source::Mesh))
            .map(|plan| (sequence, plan))
    }

    /// See [`Compositor::mesh_rest`](crate::Compositor::mesh_rest).
    pub fn mesh_rest(&self, id: &str) -> Option<crate::MeshRest> {
        if let Some((_, plan)) = self.mesh_plan(id) {
            return three_d::mesh::rest_box(&plan.clip);
        }
        let sequence = self.sequences.first()?;
        three_d::world_scene::visual_mesh_rest_box(sequence, id)
    }

    /// See [`Compositor::mesh_file`](crate::Compositor::mesh_file).
    pub fn mesh_file(&self, id: &str) -> std::result::Result<crate::MeshFile, String> {
        let (_, plan) = self.mesh_plan(id).ok_or("it is no mesh of this sequence")?;
        three_d::mesh::holds(&plan.clip)
    }

    /// See [`Compositor::mesh_camera`](crate::Compositor::mesh_camera).
    pub fn mesh_camera(&self, id: &str, camera: usize, at: Time) -> Option<crate::CameraPlace> {
        let (sequence, plan) = self.mesh_plan(id)?;
        let time = plan.clip.time_at(at);
        if time.is_negative() || time >= plan.clip.duration {
            return None;
        }
        let size = (sequence.width as usize, sequence.height as usize);
        let scene = three_d::Scene::at(sequence, at, size);
        three_d::mesh::camera(&scene, plan, &sequence.placement(plan, at), camera)
    }

    /// See [`Compositor::mesh_view`](crate::Compositor::mesh_view).
    pub fn mesh_view(
        &self,
        id: &str,
        view: &crate::FileView,
        at: Time,
    ) -> Option<crate::CameraPlace> {
        let (sequence, plan) = self.mesh_plan(id)?;
        let time = plan.clip.time_at(at);
        if time.is_negative() || time >= plan.clip.duration {
            return None;
        }
        let size = (sequence.width as usize, sequence.height as usize);
        let scene = three_d::Scene::at(sequence, at, size);
        three_d::mesh::view(&scene, plan, &sequence.placement(plan, at), view)
    }

    /// See [`Compositor::camera_at`](crate::Compositor::camera_at).
    pub fn camera_at(&self, at: Time) -> Option<crate::SceneCamera> {
        let sequence = self.sequences.first()?;
        let size = (sequence.width as usize, sequence.height as usize);
        if sequence.active_camera(at).is_none()
            && let Some((cam, _, _)) =
                three_d::world_scene::resolve_world_scene_at(sequence, at, size)
        {
            return Some(cam);
        }
        let scene = three_d::Scene::at(sequence, at, size);
        Some(
            three_d::world_scene::scene_at_in_frame(
                &scene,
                sequence.frame,
                sequence.metres_per_frame_height,
            )
            .0,
        )
    }

    /// See [`Compositor::scene_at`](crate::Compositor::scene_at).
    pub fn scene_at(&self, at: Time, scale: f64) -> crate::SceneAt {
        let Some(sequence) = self.sequences.first() else {
            return crate::SceneAt {
                camera: crate::SceneCamera {
                    eye: [0.0; 3],
                    right: [1.0, 0.0, 0.0],
                    down: [0.0, 1.0, 0.0],
                    forward: [0.0, 0.0, 1.0],
                    focal_norm: Camera::focal_norm_for_fov(Camera::RESTING_FOV),
                },
                camera_clip: None,
                lights: Vec::new(),
            };
        };
        let size = output_size(sequence.width, sequence.height, scale);
        if sequence.active_camera(at).is_none()
            && let Some((camera, camera_clip, lights)) =
                three_d::world_scene::resolve_world_scene_at(sequence, at, size)
        {
            return crate::SceneAt {
                camera,
                camera_clip,
                lights,
            };
        }
        let scene = three_d::Scene::at(sequence, at, size);
        let (camera, lights) = three_d::world_scene::scene_at_in_frame(
            &scene,
            sequence.frame,
            sequence.metres_per_frame_height,
        );
        crate::SceneAt {
            camera,
            camera_clip: sequence
                .active_camera(at)
                .map(|camera| camera.clip.id.to_string()),
            lights,
        }
    }

    /// Observer-frame $T(SE(3))$ twists (SI m/s in `MetricYUp` or frame heights/s in legacy
    /// Y-down, angular in rad/s) of every simulated rigid body at observer time `at`, pulled back
    /// through the active `OutputGraph` cut or `sequence.warp` when set.
    pub fn physics_twists_at(&self, at: Time) -> HashMap<String, gauge_geom::lie::Twist> {
        let Some(sequence) = self.sequences.first() else {
            return HashMap::new();
        };
        let mut out = HashMap::new();
        if let Some(world) = sequence.physics.as_ref()
            && let Ok(mut guard) = world.lock()
        {
            for (id, (_, twist)) in guard.sample_warped(at, sequence.warp.as_ref()).rigid {
                out.insert(id.to_string(), twist);
            }
        }
        if let Some(env_arc) = sequence.env_cache.as_ref() {
            let (_, world_at, speed_rate) =
                three_d::world_scene::resolve_world_time_and_cut(sequence, at);
            let mut cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (name, twist) in cache.sample_prop_twists(
                world_at,
                speed_rate,
                sequence.frame,
                sequence.metres_per_frame_height,
            ) {
                out.entry(name).or_insert(twist);
            }
        }
        out
    }

    /// See [`Compositor::in_depth`](crate::Compositor::in_depth).
    pub fn in_depth(&self, at: Time) -> World {
        let mut world = World::default();
        let Some(sequence) = self.sequences.first() else {
            return world;
        };
        let size = (sequence.width as usize, sequence.height as usize);
        let scene = three_d::Scene::at(sequence, at, size);
        let canvas = (f64::from(sequence.width), f64::from(sequence.height));
        for track in sequence.tracks.iter().filter(|track| track.shows) {
            for shown in track.shown.iter().filter(|shown| shown.shows(at)) {
                let plan = &shown.plan;
                let time = plan.clip.time_at(at);
                let opacity = number(&param(&plan.clip, "opacity").value_at(time));
                if matches!(plan.source, Source::Nothing | Source::Adjustment) || opacity <= 0.0 {
                    continue;
                }
                let id = plan.clip.id.to_string();
                if !plan.three_d {
                    world.flat.push(id);
                    continue;
                }
                let Some(held) = held_in_depth(plan, time) else {
                    world.unread.push(id);
                    continue;
                };
                // As the document says it and not as it is drawn: a clip that holds still is
                // drawn on whole pixels of its sequence, under a pixel from here, and what is
                // read here is to be the same at any size.
                let numbers = geometry_numbers(&plan.clip, plan.path.as_ref(), time);
                let own = numbers.placed(pixels(plan.size), plan.fit, false, canvas).0;
                let moved = sequence.moved_by_parents(&plan.clip, at);
                // One more of its own `y` is a frame's height down, before its parents move it
                // across the frame and then in depth.
                let fall = (moved.c.abs() <= 1e-9 * moved.d.abs() && moved.d.abs() > 1e-9)
                    .then_some(moved.d)
                    .and_then(|fall| scene.falls(plan, fall));
                let placement = Placement::of(plan, at, moved.then_apply(&own));
                world
                    .clips
                    .push(three_d::world::of(&scene, plan, &placement, held, fall));
            }
        }
        three_d::world::world_in_depth(sequence, at, &mut world);
        world
    }

    /// See [`Compositor::showing`](crate::Compositor::showing).
    pub fn showing(&self, at: Time) -> Vec<String> {
        let Some(sequence) = self.sequences.first() else {
            return Vec::new();
        };
        let mut out: Vec<String> = sequence
            .tracks
            .iter()
            .filter(|track| track.shows)
            .flat_map(|track| &track.shown)
            .filter(|shown| shown.shows(at))
            .map(|shown| shown.plan.clip.id.to_string())
            .collect();
        three_d::world::world_showing(sequence, at, &mut out);
        out
    }

    /// See [`Compositor::lands`](crate::Compositor::lands).
    pub fn lands(&self, id: &str, at: Time) -> std::result::Result<crate::Landing, String> {
        let sequence = self.sequences.first().ok_or("there is no sequence")?;
        if let Some(shown) = sequence
            .tracks
            .iter()
            .flat_map(|track| &track.shown)
            .find(|shown| shown.plan.clip.id.as_str() == id)
        {
            let plan = &shown.plan;
            let time = plan.clip.time_at(at);
            // Past its ends, where a transition draws it, it is placed as it is drawn then.
            let within = !time.is_negative() && time < plan.clip.duration;
            if !within && !shown.shows(at) {
                return Err("it does not show then".to_owned());
            }
            let Source::Media { picture } = plan.source else {
                return Err("it plays no footage".to_owned());
            };
            if plan.three_d {
                return Err("it is in depth, where a camera puts it on the frame".to_owned());
            }
            let frame = self
                .pictures
                .frame_shown(picture, time)
                .ok_or("it plays no footage")?;
            // The placing a frame is drawn by, from shares of the picture to shares of the canvas.
            let (wide, tall) = (f64::from(plan.size.0), f64::from(plan.size.1));
            let canvas = (f64::from(sequence.width), f64::from(sequence.height));
            let placed = Affine::scale(1.0 / canvas.0.max(1.0), 1.0 / canvas.1.max(1.0))
                .then_apply(&sequence.placement(plan, at).to_output)
                .then_apply(&Affine::scale(wide, tall));
            let [left, right, top, bottom] = ["crop_l", "crop_r", "crop_t", "crop_b"]
                .map(|name| number(&param(&plan.clip, name).value_at(time)));
            return Ok(crate::Landing {
                frame,
                kept: [left, top, 1.0 - right, 1.0 - bottom],
                opacity: number(&param(&plan.clip, "opacity").value_at(time)),
                masked: !plan.clip.masks.is_empty(),
                effects: plan
                    .effects
                    .iter()
                    .map(|effect| effect.fx.to_string())
                    .collect(),
                to_frame: [placed.a, placed.b, placed.c, placed.d, placed.e, placed.f],
            });
        }
        // Layer-E `ObserverCut` or Layer-P `BackdropPlate` media landing.
        let active_cut = sequence
            .output
            .as_ref()
            .and_then(|g| g.cuts.iter().find(|c| c.id == id));
        let world_at = active_cut.map_or_else(
            || three_d::world::resolve_world_time(sequence, at),
            |c| Time::from_flicks(c.out_to_world_flicks(at.flicks())),
        );
        if let Some(cut) = active_cut
            && !cut.contains_out_flicks(at.flicks())
        {
            return Err("it does not show then".to_owned());
        }
        let wm = sequence
            .world_media
            .iter()
            .find(|m| m.id.as_str() == id)
            .or_else(|| {
                active_cut.and_then(|_| {
                    sequence.world_media.iter().find(|m| {
                        m.kind == gauge_model::world::MediaSourceKind::BackdropPlate
                            && m.source_time_at(world_at).is_some()
                    })
                })
            })
            .ok_or("it is no clip of this sequence that draws")?;
        if wm.kind == gauge_model::world::MediaSourceKind::VideoScreen {
            return Err("it is in depth, where a camera puts it on the frame".to_owned());
        }
        let src_time = wm.source_time_at(world_at).ok_or("it does not show then")?;
        let frame = self
            .pictures
            .frame_shown(wm.clip_source_idx, src_time)
            .ok_or("it plays no footage")?;
        let [rx, ry, rw, rh] = active_cut.map_or([0.0, 0.0, 1.0, 1.0], |c| c.rect_norm);
        let opacity = active_cut.map_or(1.0, |c| c.opacity);
        let masked = active_cut.is_some_and(|c| !c.masks.is_empty());
        let effects: Vec<String> = sequence
            .output
            .as_ref()
            .map(|g| {
                g.optical_ops
                    .iter()
                    .filter(|op| op.enabled && op.is_active_at(at.flicks()))
                    .map(|op| op.kind.clone())
                    .collect()
            })
            .unwrap_or_default();
        Ok(crate::Landing {
            frame,
            kept: [0.0, 0.0, 1.0, 1.0],
            opacity,
            masked,
            effects,
            to_frame: [rw, 0.0, 0.0, rh, rx, ry],
        })
    }
}

/// Where in its own pixels the picture of a clip in depth is at clip time `time`, for
/// [`Drawing::in_depth`], and whether it fills that: none for a mesh, which has no picture of its
/// own, and nothing where its numbers cannot say.
fn held_in_depth(plan: &ClipPlan, time: Time) -> Option<Option<(Rect, bool)>> {
    // Where in its own pixels its picture is, where its numbers say: all of what
    // its crop leaves of a picture that is opaque, and a shape's own outline.
    let whole = (f64::from(plan.size.0), f64::from(plan.size.1));
    let crop = crop_rect(
        plan,
        time,
        whole,
        1.0,
        (plan.size.0 as usize, plan.size.1 as usize),
    )
    .unwrap_or_else(|| Rect::new(0.0, 0.0, whole.0, whole.1));
    match &plan.source {
        _ if !plan.clip.masks.is_empty() => None,
        Source::Mesh => Some(None),
        Source::Solid(_) => Some(Some((crop, true))),
        Source::Media { .. } if !plan.alpha => Some(Some((crop, true))),
        // Its picture reaches past its frame as far as its outline goes, which its
        // crop alone cuts ([`Drawing::reach`]).
        Source::Drawn(source) => {
            let size = (plan.size.0 as usize, plan.size.1 as usize);
            let frame = Rect::new(0.0, 0.0, whole.0, whole.1);
            source
                .extent(&plan.clip, &SourceRun::new(time, size))
                .and_then(|extent| {
                    let drawn = extent.rect;
                    let within = crop_past(plan, time, frame, drawn).unwrap_or(drawn);
                    let some = within.w > 0.0 && within.h > 0.0;
                    some.then_some(Some((within, extent.filled)))
                })
        }
        _ => None,
    }
}

/// A clip property, or its catalog default.
fn param(clip: &Clip, name: &str) -> Param {
    clip.props.get(name).cloned().unwrap_or_else(|| {
        Param::Static(
            Catalog::builtin()
                .prop(Domain::Video, name)
                .map(|def| def.default.clone())
                .unwrap_or(Value::Number(0.0)),
        )
    })
}

fn number(value: &Value) -> f64 {
    value.as_number().unwrap_or(0.0)
}

/// How far a transition has got at `time`, from 0 to 1.
fn progress(time: Time, start: Time, end: Time) -> f64 {
    let span = (end - start).flicks().max(1) as f64;
    ((time - start).flicks() as f64 / span).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table the editor's overlay of a parent's motion is to be held to, so what it draws
    /// over the picture moves as the picture does.
    #[test]
    fn a_parents_motion_is_where_the_table_says() {
        type Row = (
            &'static str,
            (u32, u32),
            bool,
            (f64, f64),
            (f64, f64),
            (f64, f64),
        );
        const HD: (u32, u32) = (1920, 1080);
        const HD_F: (f64, f64) = (1920.0, 1080.0);
        let table: [Row; 7] = [
            (
                "x=-0.25 y=0.1",
                HD,
                false,
                HD_F,
                (1200.0, 540.0),
                (720.0, 648.0),
            ),
            (
                "rotation=90",
                HD,
                false,
                HD_F,
                (1200.0, 540.0),
                (960.0, 780.0),
            ),
            (
                "scale=0.5",
                HD,
                false,
                HD_F,
                (1200.0, 300.0),
                (1080.0, 420.0),
            ),
            (
                "scale_x=2 rotation=30 anchor_x=0.25 anchor_y=-0.5 x=0.1",
                HD,
                false,
                HD_F,
                (100.0, 900.0),
                (-1138.948082142, -560.577136594),
            ),
            (
                "crop_l=0.2 crop_t=0.1 scale=1.5 y=-0.2",
                (1280, 720),
                true,
                HD_F,
                (640.0, 200.0),
                (480.0, -186.0),
            ),
            (
                "rotation=45 anchor_x=0.5 scale=0.75",
                (1000, 500),
                true,
                (1080.0, 1920.0),
                (540.0, 960.0),
                (793.621753619, 673.621753619),
            ),
            (
                "path=\"0,0 0.2,0.3 0.5,-0.1\" along=0.5 orient=true scale=0.8",
                HD,
                false,
                HD_F,
                (1000.0, 500.0),
                (1462.428694397, 793.07977502),
            ),
        ];
        for (set, size, fit, canvas, from, to) in table {
            let document = format!(
                "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=1920x1080 audio=48000\n  track V1 video\n    clip n1 gen=null@1 at=0f dur=48f\n      set {set}\n"
            );
            let project = gauge_lang::parse_document(&document, Catalog::builtin())
                .unwrap_or_else(|errors| panic!("{set}: {errors:?}"))
                .project;
            let clip = project.sequences[0].tracks[0].clips[0].clone();
            let shape = (canvas.0 as u32, canvas.1 as u32);
            let path = motion_path(&clip, shape);
            let rig = Rig {
                clip,
                size,
                fit,
                path,
                in_depth: true,
                digest: None,
            };
            let moved = Taken::by([rig.at(Time::ZERO, canvas)], canvas).moved;
            let at = moved.apply(Vec2::new(from.0, from.1));
            assert!(
                (at.x - to.0).abs() < 1e-6 && (at.y - to.1).abs() < 1e-6,
                "{set}: {at:?} against {to:?}"
            );
        }
    }

    /// A clip in depth that is nowhere in depth, moved back by nothing and turned by nothing, is
    /// where its placing on the frame has it, to the bit: that placing as it is in depth
    /// ([`Affine3::from`]), about the world's middle. Its plane is not worked out again from
    /// where its corners land, which costs its numbers their last places, so that a clip at
    /// half its size is a hair off half.
    #[test]
    fn a_clip_in_depth_that_is_nowhere_in_depth_is_where_it_is_on_the_frame() {
        for (rig, set) in [
            ("", "scale=0.5"),
            ("", "x=0.3 y=-0.2 scale=0.25"),
            ("", "x=-0.137 y=0.291 scale=0.61 rotation=33 anchor_x=0.25"),
            ("", "scale_x=1.5 scale_y=-0.5 skew=20 skew_axis=30 x=0.05"),
            // Taken to its middle and back, this one is off in its last place.
            ("", "x=-0.39 y=-0.23 scale=1.3 rotation=300 anchor_x=-0.25"),
            ("x=0.1 y=-0.3 rotation=20 scale=0.7", "x=0.21 scale=0.5"),
        ] {
            let parent = if rig.is_empty() { "" } else { " parent=n1" };
            let document = format!(
                "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size=1920x1080 audio=48000\n  track V1 video\n    clip n1 gen=null@1 at=0f dur=48f\n      set opacity=1 {rig}\n  track V2 video\n    clip c1 gen=solid@1 at=0f dur=48f{parent}\n      set three_d=true {set}\n"
            );
            let project = gauge_lang::parse_document(&document, Catalog::builtin())
                .unwrap_or_else(|errors| panic!("{set}: {errors:?}"))
                .project;
            let drawing = Drawing::new(&project, Catalog::builtin(), &ComposeOptions::default())
                .unwrap_or_else(|error| panic!("{set}: {error}"));
            let sequence = &drawing.sequences[0];
            let plan = &sequence.tracks[1].shown[0].plan;
            let scene = three_d::Scene::at(sequence, Time::ZERO, (1920, 1080));
            let placement = sequence.placement(plan, Time::ZERO);
            let place = placement.to_output;
            let plane = three_d::Plane::of(&scene, plan, (1920.0, 1080.0), &placement);
            // Its top left corner, and where one pixel across it and one down it go.
            let on_frame = [
                (place.e - 960.0, place.f - 540.0),
                (place.a, place.b),
                (place.c, place.d),
            ]
            .map(|(x, y)| [x, y, 0.0].map(f64::to_bits));
            assert_eq!(plane.bits()[..9], on_frame.concat(), "{rig} {set}");
        }
    }

    /// The table the editor's overlays are to be held to, so they land on what they are drawn
    /// over. Each row is a camera, a parent, a clip, its picture's size and whether it is fitted,
    /// and the canvas; then a point of the picture, in fractions of it, and where on the canvas it
    /// lands, or that no pixel shows it. A row with a path names the clip's anchor, which the path
    /// says the place of. The parent is a null, so its `z`, `rotate_x`, and `rotate_y` are the
    /// clip's with its own: the last rows, the first two of them landing where a clip with those
    /// numbers itself does, further up.
    #[test]
    fn a_clip_in_depth_lands_where_the_table_says() {
        type Row = (
            &'static str,
            &'static str,
            &'static str,
            (u32, u32),
            bool,
            (u32, u32),
            (f64, f64),
            Option<(f64, f64)>,
        );
        #[rustfmt::skip]
        let table: [Row; 30] = [
            ("", "", "three_d=true", (1920, 1080), false, (1920, 1080), (0.25, 0.75), Some((480.0, 810.0))),
            ("", "", "three_d=true z=1", (1920, 1080), false, (1920, 1080), (0.0, 0.0), Some((404.425304296, 227.489233666))),
            ("", "", "three_d=true z=-0.5 x=0.25 y=-0.25 scale=0.5", (1920, 1080), false, (1920, 1080), (1.0, 1.0), Some((2469.363321845, 540.0))),
            ("", "", "three_d=true rotate_y=60", (1920, 1080), false, (1920, 1080), (0.0, 0.0), Some((652.380423425, 193.927976353))),
            ("", "", "three_d=true rotate_y=60", (1920, 1080), false, (1920, 1080), (1.0, 1.0), Some((2051.824322445, 1768.30236275))),
            ("", "", "three_d=true z=0.4 rotate_x=-35 rotate_y=20 scale=0.6 rotation=30 x=0.15", (1920, 1080), false, (1920, 1080), (0.1, 0.9), Some((813.293244888, 536.56976567))),
            ("x=0.1 y=-0.1 z=-0.2", "", "three_d=true z=0.5", (1920, 1080), false, (1920, 1080), (0.75, 0.25), Some((1150.784280848, 432.683842023))),
            ("pan=15 tilt=-10 roll=20 fov=60", "", "three_d=true rotate_y=-25", (1920, 1080), false, (1920, 1080), (0.9, 0.1), Some((925.135566674, 137.609390156))),
            ("", "", "three_d=true crop_l=0.2 crop_t=0.1 anchor_x=0.25 rotate_y=30", (1920, 1080), false, (1920, 1080), (0.6, 0.6), Some((932.497292288, 597.735845172))),
            ("tilt=5", "", "three_d=true rotate_x=25 scale=0.75", (1280, 720), true, (1080, 1920), (0.2, 0.8), Some((300.339390717, 1313.504377609))),
            ("", "x=-0.1 rotation=20", "three_d=true z=0.5 rotate_y=30 x=0.2", (1920, 1080), false, (1920, 1080), (0.5, 0.5), Some((1083.787134162, 636.289297037))),
            ("pan=10", "", "three_d=true z=1 rotate_y=40 path=\"0,0 0.2,0.3 0.5,-0.1\" along=0", (1920, 1080), false, (1920, 1080), (0.5, 0.5), Some((698.394625114, 540.0))),
            ("pan=10", "", "three_d=true z=1 rotate_y=40 path=\"0,0 0.2,0.3 0.5,-0.1\" along=0.5", (1920, 1080), false, (1920, 1080), (0.5, 0.5), Some((980.39775465, 708.363349572))),
            ("pan=10", "", "three_d=true z=1 rotate_y=40 path=\"0,0 0.2,0.3 0.5,-0.1\" along=1", (1920, 1080), false, (1920, 1080), (0.5, 0.5), Some((1235.761146107, 480.464694441))),
            ("", "", "three_d=true z=0.5 rotate_y=40 anchor_x=0.25 path=\"0,0 0.2,0.3 0.5,-0.1\" along=0.25", (1920, 1080), false, (1920, 1080), (0.75, 0.5), Some((1461.484615779, 736.839478992))),
            ("", "", "three_d=true z=0.5 rotate_y=40 anchor_x=0.25 path=\"0,0 0.2,0.3 0.5,-0.1\" along=1", (1920, 1080), false, (1920, 1080), (0.75, 0.5), Some((2108.520888367, 446.575181565))),
            ("", "x=-0.1 scale=0.8", "three_d=true z=0.5 path=\"0,0 0.2,0.3\" along=1", (1920, 1080), false, (1920, 1080), (0.5, 0.5), Some((1044.45932111, 730.033472497))),
            ("", "", "three_d=true rotate_y=30 orient=true path=\"0,0 0.2,0.3 0.5,-0.1\" along=0.5", (1920, 1080), false, (1920, 1080), (0.5, 0.5), Some((1448.468778868, 836.127664149))),
            // A path it faces along, from an anchor off the middle of a turned clip: `sampledPath` in the editor.
            ("", "", "three_d=true z=0.2 rotate_y=30 orient=true anchor_x=0.25 path=\"0,0 0.2,0.3 0.5,-0.1\" along=0.5", (1920, 1080), false, (1920, 1080), (0.75, 0.5), Some((1869.824956407, 835.685078047))),
            ("", "", "three_d=true z=0.2 rotate_y=30 orient=true anchor_x=0.25 path=\"0,0 0.2,0.3 0.5,-0.1\" along=1", (1920, 1080), false, (1920, 1080), (0.75, 0.5), Some((2326.408450295, 433.723742822))),
            ("", "", "three_d=true z=-5", (1920, 1080), false, (1920, 1080), (0.5, 0.5), None),
            ("", "", "three_d=true rotate_y=90", (1920, 1080), false, (1920, 1080), (0.75, 0.5), None),
            ("", "", "three_d=true x=0.1 rotate_y=90", (1920, 1080), false, (1920, 1080), (0.75, 0.5), Some((1243.825954944, 540.0))),
            ("pan=80", "", "three_d=true", (1920, 1080), false, (1920, 1080), (0.0, 0.5), None),
            ("pan=80", "", "three_d=true", (1920, 1080), false, (1920, 1080), (1.0, 0.5), Some((-636.292895473, 540.0))),
            ("", "z=1", "three_d=true", (1920, 1080), false, (1920, 1080), (0.0, 0.0), Some((404.425304296, 227.489233666))),
            ("", "rotate_y=60", "three_d=true", (1920, 1080), false, (1920, 1080), (1.0, 1.0), Some((2051.824322445, 1768.30236275))),
            ("", "x=0.1 y=-0.05 z=0.3 rotate_x=-20 rotate_y=35", "three_d=true z=0.2 rotate_y=15 x=0.2 scale=0.5", (1920, 1080), false, (1920, 1080), (0.25, 0.75), Some((1304.251220744, 671.403611257))),
            ("pan=10 tilt=-5", "x=-0.1 rotation=20 scale=0.8 z=0.5 rotate_y=-40", "three_d=true z=-0.1 rotate_x=25 y=0.15 scale=0.6", (1920, 1080), false, (1920, 1080), (0.9, 0.2), Some((806.73633729, 481.710745385))),
            ("", "anchor_x=0.25 rotation=15 rotate_y=50 z=0.2", "three_d=true x=0.3", (1920, 1080), false, (1920, 1080), (0.5, 0.5), Some((1395.719634219, 568.948088124))),
        ];
        for (camera, rig, set, size, fit, canvas, from, to) in table {
            let line = |set: &str| {
                if set.is_empty() {
                    String::new()
                } else {
                    format!("      set {set}\n")
                }
            };
            let parent = if rig.is_empty() { "" } else { " parent=n1" };
            let document = format!(
                "gauge 1\nproject name=\"t\"\nsequence s1 rate=24 size={}x{} audio=48000\n  track V1 video\n    clip n1 gen=null@1 at=0f dur=48f\n{}  track V2 video\n    clip c1 gen=solid@1 at=0f dur=48f{parent}\n      set {set}\n  track V3 video\n    clip cam gen=camera@1 at=0f dur=48f\n{}",
                canvas.0,
                canvas.1,
                line(rig),
                line(camera),
            );
            let project = gauge_lang::parse_document(&document, Catalog::builtin())
                .unwrap_or_else(|errors| panic!("{set}: {errors:?}"))
                .project;
            let mut drawing =
                Drawing::new(&project, Catalog::builtin(), &ComposeOptions::default())
                    .unwrap_or_else(|error| panic!("{set}: {error}"));
            // What is planned for a solid, but for what a piece of media would be.
            let plan = &mut drawing.sequences[0].tracks[1].shown[0].plan;
            plan.size = size;
            plan.fit = fit;
            let sequence = &drawing.sequences[0];
            let plan = &sequence.tracks[1].shown[0].plan;
            let scene =
                three_d::Scene::at(sequence, Time::ZERO, (canvas.0 as usize, canvas.1 as usize));
            let (w, h) = (f64::from(size.0), f64::from(size.1));
            let placement = sequence.placement(plan, Time::ZERO);
            let plane = three_d::Plane::of(&scene, plan, (w, h), &placement);
            let wanted = (from.0 * w, from.1 * h);
            match to {
                Some(to) => {
                    let (hit, _) = scene
                        .meets(&plane, to)
                        .unwrap_or_else(|| panic!("{camera} {set}: nothing at {to:?}"));
                    let (u, v) = plane.at(hit);
                    assert!(
                        (u - wanted.0).abs() < 1e-6 && (v - wanted.1).abs() < 1e-6,
                        "{camera} {set}: {to:?} shows {u},{v}, not {wanted:?}"
                    );
                }
                None => {
                    for (x, y) in (0..canvas.0)
                        .step_by(4)
                        .flat_map(|x| (0..canvas.1).step_by(4).map(move |y| (x, y)))
                    {
                        let Some((hit, _)) = scene.meets(&plane, (f64::from(x), f64::from(y)))
                        else {
                            continue;
                        };
                        let (u, v) = plane.at(hit);
                        assert!(
                            (u / w - from.0).hypot(v / h - from.1) > 0.02,
                            "{camera} {set}: {x},{y} shows {u},{v}"
                        );
                    }
                }
            }
        }
    }
}
