//! A Layer-P/E sequence drawn from Gauge's model, in linear light, with 2D/3D primitives
//! (`gauge-draw`, `gauge-world`, `gauge-sim`), unified programmable kernels (`gauge-kernel` /
//! `gauge-gpu`), and media decoded by libav.

use crate::footage::{frame_count, ClipSource, Pictures};
use crate::{domains, frames};
use crate::{Accel, ComposeError, ComposeOptions, Frame, Pass, PassOutput};
use gauge_color::HdrOutput;
use gauge_draw::blend::{composite, composite_placed};
use gauge_draw::effect::Files;
use gauge_draw::source::{premultiplied, PictureSource, SourceRun};
use gauge_draw::text::{self, Justify, Text};
use gauge_draw::{mask, Affine, Affine3, Blend, Image, Rect};
use gauge_geom::place::{Camera, Lens};
use gauge_model::program::canvas;
use gauge_model::{
    Effect, Id, Param, Params, PastEnd, Project, Rate, Rgba, Sequence, Time, TimeMap, Value,
};
use rayon::prelude::*;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

mod audio_signals;
mod bevel;
mod builder;
mod effects;
mod focus;
mod gpu;
mod heard;
mod ids;
pub(crate) mod kernel;
mod output;
mod plan;
mod spare;
mod stack;
pub(crate) mod three_d;

pub use gpu::gpu_settled;

pub(crate) use builder::silent_to_effects;
use builder::*;
use effects::*;
use heard::*;
use ids::*;
use plan::*;

pub use ids::ID_COLORS;
pub(crate) use three_d::physics::env_cache::SimEnvTimelineCache;
pub use three_d::physics::{
    sequence_cloth_readings, sequence_world_spec, ClothReading, SequenceWorldSpec,
};
pub use three_d::world::{Form, InDepth, World};

pub(super) fn output_size(width: u32, height: u32, scale: f64) -> (usize, usize) {
    (
        ((f64::from(width) * scale).round() as usize).max(1),
        ((f64::from(height) * scale).round() as usize).max(1),
    )
}

/// A program's pictures as they are planned once ([`Builder`]), for every drawing of it.
pub(crate) struct Planned {
    /// The program's top sequence plan.
    sequences: Vec<SequencePlan>,
    clips: Vec<ClipSource>,
    /// What the files its effects name say against drawing it (e.g. an unreadable LUT).
    files: Option<ComposeError>,
    /// The sequence with what its effects hear of its sound bound in, computed lazily once.
    bound: std::sync::OnceLock<Bound>,
}

/// [`Planned`]'s sequences as they are drawn, with what their effects hear.
struct Bound {
    sequences: Vec<SequencePlan>,
    /// The sound of media files, decoded for the mixer that makes the stems effects draw.
    sounds: Arc<dyn gauge_audio::Library>,
}

impl Planned {
    /// Plan the Layer-P/E world and media sources of `top` once, without invoking audio planning
    /// up front so [`crate::CompiledWorldsheet::heard`] can reuse this single plan for live
    /// physics audio and 4D BVH acoustics.
    pub(crate) fn new(project: &Project, top: &Sequence) -> Result<Self> {
        let mut builder = Builder {
            project,
            clips: Vec::new(),
            effects: Vec::new(),
            hdr: HdrOutput::new(top.color).is_some(),
        };
        let plan = builder.sequence(top)?;
        let files = files_named(&builder.effects).err();
        Ok(Self {
            sequences: vec![plan],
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

    /// Single shared Layer-1 [`SimEnvTimelineCache`] of the program's top sequence, if declared.
    pub(crate) fn env_cache(&self) -> Option<Arc<std::sync::Mutex<SimEnvTimelineCache>>> {
        self.sequences
            .first()
            .and_then(|seq| seq.env_cache.as_ref().map(Arc::clone))
    }

    fn sequence_plan(&self, seq_id: &str) -> Option<&SequencePlan> {
        self.sequences
            .iter()
            .find(|plan| plan.id.as_str() == seq_id)
    }

    /// Synthesize unified Layer-P 48 kHz stereo PCM (`AcousticBody` + `AnalogCircuit` +
    /// `AcousticCavity` + collider foley at `AcousticMic`) for `seq_id` from its shared
    /// [`SimEnvTimelineCache`] (with automatic [`gauge_model::TimeWarp`] pullback).
    pub(crate) fn extract_world_audio_for(
        &self,
        seq_id: &str,
        obs_duration: Time,
        warp_override: Option<&gauge_model::TimeWarp>,
    ) -> Option<Arc<Vec<f32>>> {
        let plan = self.sequence_plan(seq_id)?;
        let env_arc = plan.env_cache.as_ref()?;
        let effective_warp = warp_override.or(plan.warp.as_ref());
        let mut cache = env_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.render_world_audio_up_to(obs_duration, effective_warp)
    }

    /// Snapshot the top sequence's unified 6-buffer OpenCL/GPU-ready [`gauge_sim::WorldArena`]
    /// at `at` from its shared Layer-1 [`SimEnvTimelineCache`].
    pub(crate) fn physics_arena_at(&self, at: Time) -> Option<gauge_sim::WorldArena> {
        let sequence = self.sequences.first()?;
        let env_arc = sequence.env_cache.as_ref()?;
        let mut cache = env_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.arena_at(at)
    }

    /// Build a per-`seq_id` [`gauge_audio::AcousticTransferProvider`] backed by the shared
    /// Layer-P [`SimEnvTimelineCache`], plus a deterministic `scene_digest` for audio cache
    /// invalidation.
    pub(crate) fn build_acoustic_provider(
        &self,
        top_warp_override: Option<&gauge_model::TimeWarp>,
    ) -> (
        Option<Arc<gauge_audio::AcousticTransferProvider>>,
        Option<u64>,
    ) {
        let mut scenes: HashMap<
            String,
            (
                Arc<std::sync::Mutex<SimEnvTimelineCache>>,
                Option<gauge_model::TimeWarp>,
            ),
        > = HashMap::new();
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
                scenes.insert(plan.id.as_str().to_owned(), (Arc::clone(env_arc), warp));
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
                    Some((env_arc, warp)) => {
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

    /// Bind audio stems and precompute audio-reactive curves for `self.sequences` using the
    /// already-compiled audio from `worldsheet`.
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
        for plan in &mut sequences {
            for sound in &mut plan.sounds {
                sound.stem = if sound.id == "__world_mix" {
                    top_heard.clone()
                } else {
                    top_heard.as_ref().and_then(|p| p.track(sound.id.as_str()))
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
    /// The program's sequence plan.
    sequences: Vec<SequencePlan>,
    pictures: Pictures,
    /// The sound of media files, decoded for the mixer that makes the stems effects draw.
    sounds: Arc<dyn gauge_audio::Library>,
    captions: bool,
    accel: Accel,
    keep_frames: bool,
    disk: Option<std::sync::Arc<crate::disk::DiskFrames>>,
    /// What is drawn of the program.
    pass: Pass,
    /// The colors of the elements a matte is of, as an ids pass writes them.
    matte: Vec<[u8; 3]>,
    /// An ids pass, or a matte, with each element laid down whole or not at all at each pixel.
    hard: bool,
    /// The color each drawable element has in an ids pass, in order.
    ids: Vec<(Id, Rgba)>,
    /// Only the elements a model films are drawn ([`ComposeOptions::only_filmed`]).
    only_filmed: bool,
    /// How long a frame is, for a motion pass: the sequence's, or [`ComposeOptions::rate`]'s.
    step: Time,
    /// How much of a frame's height a file of [`ComposeOptions::shape`] keeps.
    kept: f64,
    /// Configured GLINT mode (`Auto` watches the process-wide optical oracle digest for hot-reload).
    pub(super) glint_mode: gauge_gpu::optical::OpticalMode,
    /// Resolved Tier-2 optical residual oracle paired with the global digest it was resolved from.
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

    pub fn new(
        project: &Project,
        catalog: &gauge_model::Catalog,
        options: &ComposeOptions,
    ) -> Result<Self> {
        let plan = crate::CompiledWorldsheet::compile_in_dir(
            project,
            catalog,
            options.sequence.as_deref(),
            options.base_dir.as_deref(),
        )
        .map_err(|error| ComposeError::Invalid(error.to_string()))?;
        Self::of(&plan, options)
    }

    /// A drawing of `plan`'s program as `options` ask, from its pictures as they are planned once.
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
            glint_mode: options.glint.clone(),
            optical_oracle: std::sync::Mutex::new((optical_digest, optical_oracle)),
            glint_nfe: options.glint_nfe,
            optical_session: std::sync::Mutex::new(None),
            optical_last_at: std::sync::Mutex::new(None),
        })
    }

    /// Pointer identity of the top sequence's shared `Arc<Mutex<SimEnvTimelineCache>>`.
    pub fn env_cache_ptr(&self) -> Option<usize> {
        self.sequences
            .first()
            .and_then(|seq| seq.env_cache.as_ref().map(|arc| Arc::as_ptr(arc) as usize))
    }

    /// Effective pass being drawn on this thread.
    #[inline]
    pub(super) fn current_pass(&self) -> Pass {
        PASS_OVERRIDE.with(|slot| slot.get()).unwrap_or(self.pass)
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

    /// See [`Compositor::mesh_rest`](crate::Compositor::mesh_rest).
    pub fn mesh_rest(&self, id: &str) -> Option<crate::MeshRest> {
        let sequence = self.sequences.first()?;
        three_d::world_scene::visual_mesh_rest_box(sequence, id)
    }

    /// See [`Compositor::mesh_file`](crate::Compositor::mesh_file).
    pub fn mesh_file(&self, id: &str) -> std::result::Result<crate::MeshFile, String> {
        let sequence = self.sequences.first().ok_or("there is no sequence")?;
        three_d::world::visual_mesh_file(sequence, id)
    }

    /// See [`Compositor::mesh_handles`](crate::Compositor::mesh_handles).
    pub fn mesh_handles(&self, id: &str, at: Time) -> Vec<crate::MeshHandle> {
        let Some(sequence) = self.sequences.first() else {
            return Vec::new();
        };
        three_d::world::visual_mesh_handles(sequence, id, at)
    }

    /// See [`Compositor::mesh_camera`](crate::Compositor::mesh_camera).
    pub fn mesh_camera(&self, id: &str, camera: usize, at: Time) -> Option<crate::CameraPlace> {
        let sequence = self.sequences.first()?;
        three_d::world::visual_mesh_camera(sequence, id, camera, at)
    }

    /// See [`Compositor::mesh_view`](crate::Compositor::mesh_view).
    pub fn mesh_view(
        &self,
        id: &str,
        view: &crate::FileView,
        at: Time,
    ) -> Option<crate::CameraPlace> {
        let sequence = self.sequences.first()?;
        three_d::world::visual_mesh_view(sequence, id, view, at)
    }

    /// See [`Compositor::camera_at`](crate::Compositor::camera_at).
    pub fn camera_at(&self, at: Time) -> Option<crate::SceneCamera> {
        let sequence = self.sequences.first()?;
        let size = (sequence.width as usize, sequence.height as usize);
        if let Some((cam, _, _)) = three_d::world_scene::resolve_world_scene_at(sequence, at, size)
        {
            return Some(cam);
        }
        let scene = three_d::Scene::resting(size);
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
        if let Some((camera, camera_clip, lights)) =
            three_d::world_scene::resolve_world_scene_at(sequence, at, size)
        {
            return crate::SceneAt {
                camera,
                camera_clip,
                lights,
            };
        }
        let scene = three_d::Scene::resting(size);
        let (camera, lights) = three_d::world_scene::scene_at_in_frame(
            &scene,
            sequence.frame,
            sequence.metres_per_frame_height,
        );
        crate::SceneAt {
            camera,
            camera_clip: None,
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
        let Some(env_arc) = sequence.env_cache.as_ref() else {
            return HashMap::new();
        };
        let (_, world_at, speed_rate) =
            three_d::world_scene::resolve_world_time_and_cut(sequence, at);
        let mut cache = env_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.sample_prop_twists(
            world_at,
            speed_rate,
            sequence.frame,
            sequence.metres_per_frame_height,
        )
    }

    /// See [`Compositor::in_depth`](crate::Compositor::in_depth).
    pub fn in_depth(&self, at: Time) -> World {
        let mut world = World::default();
        let Some(sequence) = self.sequences.first() else {
            return world;
        };
        three_d::world::world_in_depth(sequence, at, &mut world);
        world
    }

    /// See [`Compositor::showing`](crate::Compositor::showing).
    pub fn showing(&self, at: Time) -> Vec<String> {
        let Some(sequence) = self.sequences.first() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        three_d::world::world_showing(sequence, at, &mut out);
        out
    }

    /// See [`Compositor::lands`](crate::Compositor::lands).
    pub fn lands(&self, id: &str, at: Time) -> std::result::Result<crate::Landing, String> {
        let sequence = self.sequences.first().ok_or("there is no sequence")?;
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
