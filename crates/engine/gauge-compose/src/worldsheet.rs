//! A program compiled once from its document, for everything that plays it: the compositor that
//! draws its pictures, playback, and a render.
//!
//! The document (`gauge_model::Project`, as `.gauge` text reads and writes it) is what is authored;
//! a [`CompiledWorldsheet`] is what is executed. It is made from a copy of the document, which it
//! keeps as it was, and nothing in it is written back. Each part is compiled when it is first
//! asked for and then kept, so that whatever asks for it again (a drawing for each pass, the
//! sound a render mixes and the sound playback plays, whether either can be made) is given that
//! same part, not another compiled from the document again:
//!
//! - its sound, as the mixer plans it ([`gauge_audio::Program`]): what playback plays and a render
//!   writes, and what effects that draw a sound track hear of it;
//! - its pictures, as the compositor plans them: each sequence with its tracks and clips, nested
//!   sequences once each, and the media they decode. A drawing of them
//!   ([`crate::Compositor::from_worldsheet`]) adds only what its own options ask.

use crate::draw::Planned;
use crate::ComposeError;
use gauge_model::merkle::{catalog_digest, file_stamps_digest_in_dir, MerkleHash, ProjectMerkle};
use gauge_model::program::{program_sequence, ProgramError};
use gauge_model::Recent;
use gauge_model::{Catalog, Project, Rate, Sequence, Time};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Maximum cached compiled worldsheets retained in process memory.
const WORLDSHEET_CACHE_CAP: usize = 32;

static WORLDSHEET_CACHE_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WORLDSHEET_CACHE_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a sequence's program is made from: the sequence, the catalog, each file it reads as it
/// is now, and the solvers installed. Whatever is kept of a program is kept by all four, so that
/// nothing one solver drew is found again once another is in its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProgramIdentity {
    pub sequence: MerkleHash,
    pub catalog: MerkleHash,
    pub files: MerkleHash,
    pub oracles: u64,
}

impl ProgramIdentity {
    /// Of `project`'s sequence `sequence`, or of all of it where it has no sequence by that id,
    /// with files it names by a relative path looked for in `base_dir`.
    pub fn of(
        project: &Project,
        catalog: &Catalog,
        sequence: &str,
        base_dir: Option<&Path>,
    ) -> Self {
        let merkle = ProjectMerkle::compute(project);
        Self {
            sequence: merkle.sequence(sequence).map_or(merkle.root, |s| s.root),
            catalog: catalog_digest(catalog),
            files: file_stamps_digest_in_dir(project, catalog, base_dir),
            oracles: gauge_sim::accel::physics_accelerator_digest_u64(),
        }
    }
}

/// A program's sound as the mixer plans it, with what it leaves out; or why it cannot plan it.
type Heard = Result<(gauge_audio::Program, Vec<gauge_audio::PlanError>), gauge_audio::PlanError>;

/// Shared 4D world runtime backing both visual (`pictures`) and acoustic (`heard`) execution
/// on a [`CompiledWorldsheet`], carrying the sequence's Layer-1 [`gauge_model::world::SpatialFrame`],
/// `metres_per_frame_height` scale, compiled [`Planned`] physics/scene graph, and (when Layer-1
/// `World::physics` is declared) its lowered [`gauge_world::env::EnvSpec`] + the single shared
/// [`crate::draw::SimEnvTimelineCache`] (Sheaf $H^0$ global section — zero duplicate `SimEnv`).
pub struct WorldRuntime {
    pub(crate) planned: Arc<Planned>,
    pub frame: gauge_model::world::SpatialFrame,
    pub metres_per_frame_height: f64,
    pub env_spec: Option<gauge_world::env::EnvSpec>,
    env_cache: Option<Arc<Mutex<crate::draw::SimEnvTimelineCache>>>,
}

impl WorldRuntime {
    /// Access the lowered [`gauge_world::env::EnvSpec`] when the sequence's Layer-1 `World`
    /// declares a [`gauge_model::world::PhysicsSystem`].
    pub fn env_spec(&self) -> Option<&gauge_world::env::EnvSpec> {
        self.env_spec.as_ref()
    }

    /// Borrow the single shared [`gauge_world::env::SimEnv`] at its active tick while holding the
    /// timeline cache lock.
    pub fn with_physics_env<R>(&self, f: impl FnOnce(&gauge_world::env::SimEnv) -> R) -> Option<R> {
        let arc = self.env_cache.as_ref()?;
        let guard = arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.current_env().map(f)
    }

    /// Mutably borrow the single shared [`gauge_world::env::SimEnv`] at its active tick while
    /// refreshing `checkpoints[cur]` and invalidating strictly future checkpoints so rendering
    /// and scrubbing stay causally consistent.
    pub fn with_physics_env_mut<R>(
        &self,
        f: impl FnOnce(&mut gauge_world::env::SimEnv) -> R,
    ) -> Option<R> {
        let arc = self.env_cache.as_ref()?;
        let mut guard = arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.with_current_env_mut(f)
    }

    /// Current integer simulation tick and corresponding sequence [`Time`] on the shared cache.
    pub fn physics_tick_and_time(&self) -> Option<(u64, Time)> {
        let arc = self.env_cache.as_ref()?;
        let guard = arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let tick = guard.current_tick();
        Some((tick, guard.time_for_tick(tick)))
    }

    /// Shared handle to the single authoritative [`crate::draw::SimEnvTimelineCache`].
    pub(crate) fn env_cache(&self) -> Option<Arc<Mutex<crate::draw::SimEnvTimelineCache>>> {
        self.env_cache.as_ref().map(Arc::clone)
    }

    /// Pointer identity of the shared `Arc<Mutex<SimEnvTimelineCache>>` (for proving Sheaf $H^0$
    /// single-instance sharing across [`CompiledWorldsheet`] and [`crate::Compositor`]).
    pub fn env_cache_ptr(&self) -> Option<usize> {
        self.env_cache.as_ref().map(|arc| Arc::as_ptr(arc) as usize)
    }
}

/// One sequence of a project compiled for playing: see the [module](self).
pub struct CompiledWorldsheet {
    project: Arc<Project>,
    catalog: Arc<Catalog>,
    /// The program's sequence, by its place in the project.
    sequence: usize,
    /// Optional project directory used to resolve relative audio, physics, and foley sidecars.
    base_dir: Option<PathBuf>,
    heard: Mutex<Option<(u64, Heard)>>,
    runtime: OnceLock<Result<Arc<WorldRuntime>, ComposeError>>,
}

impl std::fmt::Debug for CompiledWorldsheet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledWorldsheet")
            .field("sequence", &self.sequence().id)
            .finish_non_exhaustive()
    }
}

impl CompiledWorldsheet {
    /// The plan of `sequence` of `project` (its first when `None`), with `catalog`'s effects. It
    /// fails only where there is no such sequence; what of the sequence cannot be played is said
    /// by the part that cannot ([`Self::sound`], [`Self::drawable`]).
    pub fn compile(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
    ) -> Result<Self, ProgramError> {
        Self::compile_in_dir(project, catalog, sequence, None)
    }

    /// [`Self::compile`] resolving relative sidecar paths (5-Atom acoustics/physics graphs, foley
    /// and media sidecars) against `base_dir` when provided.
    pub fn compile_in_dir(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
    ) -> Result<Self, ProgramError> {
        Self::compile_shared_in_dir(
            Arc::new(project.clone()),
            Arc::new(catalog.clone()),
            sequence,
            base_dir.map(Path::to_path_buf),
        )
    }

    /// Process-wide Merkle-keyed LRU version of [`Self::compile`]. Repeated checks, proxy setups,
    /// and preview renders against the same `(sequence Merkle root, catalog digest, file stamps)`
    /// share the compiled sound and picture plans in O(1).
    pub fn compile_cached(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
    ) -> Result<Arc<Self>, ProgramError> {
        Self::compile_cached_in_dir(project, catalog, sequence, None)
    }

    /// [`Self::compile_cached`] with explicit sidecar resolution directory `base_dir`.
    pub fn compile_cached_in_dir(
        project: &Project,
        catalog: &Catalog,
        sequence: Option<&str>,
        base_dir: Option<&Path>,
    ) -> Result<Arc<Self>, ProgramError> {
        let top = program_sequence(project, sequence)?;
        let key = ProgramIdentity::of(project, catalog, top.id.as_str(), base_dir);

        static CACHE: Mutex<Recent<ProgramIdentity, Arc<CompiledWorldsheet>>> =
            Mutex::new(Recent::holding(WORLDSHEET_CACHE_CAP));
        let cache = || {
            CACHE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        let mut guard = cache();
        if let Some(hit) = guard.get(&key) {
            if hit.current_env_epoch() == 0 {
                WORLDSHEET_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(Arc::clone(hit));
            }
            // A previous caller mutated the live `SimEnv` on this cached entry; evict it so new
            // callers receive an unmutated deterministic worldsheet.
            let _ = guard.remove(&key);
        }
        drop(guard);
        WORLDSHEET_CACHE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let compiled = Arc::new(Self::compile_in_dir(
            project,
            catalog,
            Some(top.id.as_str()),
            base_dir,
        )?);
        cache().insert(key, Arc::clone(&compiled));
        Ok(compiled)
    }

    /// Return cumulative `(hits, misses)` for [`Self::compile_cached`].
    pub fn cache_stats() -> (u64, u64) {
        (
            WORLDSHEET_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed),
            WORLDSHEET_CACHE_MISSES.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// [`Self::compile`] of a document and catalog already shared, which it keeps as they are.
    pub fn compile_shared(
        project: Arc<Project>,
        catalog: Arc<Catalog>,
        sequence: Option<&str>,
    ) -> Result<Self, ProgramError> {
        Self::compile_shared_in_dir(project, catalog, sequence, None)
    }

    /// [`Self::compile_shared`] with explicit sidecar resolution directory `base_dir`.
    pub fn compile_shared_in_dir(
        project: Arc<Project>,
        catalog: Arc<Catalog>,
        sequence: Option<&str>,
        base_dir: Option<PathBuf>,
    ) -> Result<Self, ProgramError> {
        let top = program_sequence(&project, sequence)?;
        let sequence = project
            .sequences
            .iter()
            .position(|other| std::ptr::eq(other, top))
            .expect("the program's sequence is one of the project's");
        Ok(Self {
            project,
            catalog,
            sequence,
            base_dir,
            heard: Mutex::new(None),
            runtime: OnceLock::new(),
        })
    }

    /// Current live `SimEnv` mutation generation (`0` until stepped or mutated via `with_physics_env_mut`).
    fn current_env_epoch(&self) -> u64 {
        self.runtime
            .get()
            .and_then(|res| res.as_ref().ok())
            .and_then(|rt| rt.env_cache())
            .map_or(0, |arc| {
                arc.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .mutation_epoch()
            })
    }

    /// The document it was compiled from, as it was.
    pub fn project(&self) -> &Arc<Project> {
        &self.project
    }

    /// The catalog its effects were compiled with.
    pub fn catalog(&self) -> &Arc<Catalog> {
        &self.catalog
    }

    /// Optional project directory used to resolve relative sidecars.
    pub fn base_dir(&self) -> Option<&Path> {
        self.base_dir.as_deref()
    }

    /// The program's sequence.
    pub fn sequence(&self) -> &Sequence {
        &self.project.sequences[self.sequence]
    }

    /// The size of the program's frames, made even as a render encodes them.
    pub fn size(&self) -> (u32, u32) {
        gauge_model::program::canvas(self.sequence())
    }

    /// The rate the program's frames are counted at.
    pub fn rate(&self) -> Rate {
        self.sequence().rate
    }

    /// How long the program is.
    pub fn duration(&self) -> Time {
        self.sequence().duration()
    }

    /// The program's sound as a render mixes it: refused, with the first reason, where the mixer
    /// cannot mix any part of it. Automatically refreshes if the live [`SimEnv`] has been mutated.
    pub fn sound(&self) -> Result<gauge_audio::Program, gauge_audio::PlanError> {
        match self.heard() {
            Ok((program, left)) => {
                if let Some(first) = left.into_iter().next() {
                    Err(first)
                } else {
                    Ok(program)
                }
            }
            Err(error) => Err(error),
        }
    }

    /// Single unified sound compiler reusing `self.pictures()` (one `Planned::new_in_dir` per
    /// worldsheet) for live physics foley, per-sequence 4D BVH acoustics, automatic `TimeWarp`
    /// pullback, and `scene_digest` tagging.
    fn compile_sound_for(
        &self,
        seq_id: &str,
        top_warp_override: Option<&gauge_model::TimeWarp>,
        lenient: bool,
    ) -> Heard {
        let planned = self.pictures_arc().ok();
        let top_id = self.sequence().id.clone();
        let (acoustic_provider, raw_scene_digest) = match planned.as_deref() {
            Some(p) => p.build_acoustic_provider(top_warp_override),
            None => (None, None),
        };
        let env_epoch = self.current_env_epoch();
        let scene_digest = if env_epoch > 0 {
            let base = raw_scene_digest.unwrap_or(0xcbf2_9ce4_8422_2325);
            Some((base ^ env_epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(17))
        } else {
            raw_scene_digest
        };
        let foley_planned = planned.clone();
        let foley_project = Arc::clone(&self.project);
        let foley_warp_ov = top_warp_override.cloned();
        let foley_provider = move |req_seq_id: &str, mat: gauge_audio::foley::ModalMaterial| {
            let Some(p) = foley_planned.as_deref() else {
                return Vec::new();
            };
            let Some(seq) = foley_project.sequence(req_seq_id) else {
                return Vec::new();
            };
            let warp_ov = if req_seq_id == top_id.as_str() {
                foley_warp_ov.as_ref()
            } else {
                None
            };
            p.extract_foley_for(req_seq_id, seq.duration(), mat, warp_ov)
        };
        let world_audio_planned = planned.clone();
        let world_audio_project = Arc::clone(&self.project);
        let world_audio_top_id = self.sequence().id.clone();
        let world_audio_warp_ov = top_warp_override.cloned();
        let world_audio_provider =
            move |req_seq_id: &str, obs_dur: Time| -> Option<Arc<Vec<f32>>> {
                let p = world_audio_planned.as_deref()?;
                let warp_ov = if req_seq_id == world_audio_top_id.as_str() {
                    world_audio_warp_ov.as_ref()
                } else {
                    None
                };
                let has_foley_clip = world_audio_project.sequence(req_seq_id).is_some_and(|seq| {
                    seq.tracks.iter().any(|t| {
                        t.enabled
                            && t.clips.iter().any(|c| {
                                c.enabled
                                    && matches!(
                                        &c.content,
                                        gauge_model::Content::Generator { fx, .. }
                                            if fx.as_str() == "audio.foley"
                                                || fx.as_str().starts_with("audio.foley@")
                                    )
                            })
                    })
                });
                p.extract_world_audio_for(req_seq_id, obs_dur, warp_ov, !has_foley_clip)
            };
        if lenient {
            let (program, left) = gauge_audio::Program::lenient_in_dir_with_world_audio(
                &self.project,
                &self.catalog,
                Some(seq_id),
                self.base_dir.as_deref(),
                Some(&foley_provider),
                acoustic_provider,
                Some(&world_audio_provider),
            )?;
            Ok((program.with_scene_digest(scene_digest), left))
        } else {
            let program = gauge_audio::Program::new_in_dir_with_world_audio(
                &self.project,
                &self.catalog,
                Some(seq_id),
                self.base_dir.as_deref(),
                Some(&foley_provider),
                acoustic_provider,
                Some(&world_audio_provider),
            )?;
            Ok((program.with_scene_digest(scene_digest), Vec::new()))
        }
    }

    pub(crate) fn compile_top_heard_with_warp(
        &self,
        warp_override: Option<&gauge_model::TimeWarp>,
    ) -> Heard {
        self.compile_sound_for(self.sequence().id.as_str(), warp_override, true)
    }

    pub(crate) fn compile_nested_heard(&self, seq_id: &str) -> Heard {
        self.compile_sound_for(seq_id, None, true)
    }

    /// The program's sound as far as the mixer can mix it, and what it leaves out: what effects
    /// that draw a sound track hear, which a fault elsewhere should not silence. Automatically
    /// pulls back `audio.foley` and `audio.world_mic` through `sequence.warp` when present, and
    /// automatically invalidates whenever the shared live [`SimEnv`] is stepped or mutated.
    pub fn heard(&self) -> Heard {
        let epoch = self.current_env_epoch();
        {
            let guard = self
                .heard
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((cached_epoch, cached)) = guard.as_ref()
                && *cached_epoch == epoch
            {
                return cached.clone();
            }
        }
        let compiled = self.compile_sound_for(self.sequence().id.as_str(), None, true);
        let post_epoch = self.current_env_epoch();
        let mut guard = self
            .heard
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some((post_epoch, compiled.clone()));
        compiled
    }

    /// Compile the program's sound evaluated through an explicit non-monotone
    /// [`gauge_model::TimeWarp`] override (bullet-time, slow-motion, reverse playback), pulling
    /// back both live physics excitations (`audio.foley`) and 4D BVH acoustic trajectories
    /// (`audio.world_mic`) coherently.
    pub fn sound_warped(
        &self,
        warp: &gauge_model::TimeWarp,
    ) -> Result<gauge_audio::Program, gauge_audio::PlanError> {
        self.compile_sound_for(self.sequence().id.as_str(), Some(warp), false)
            .map(|(program, _)| program)
    }

    /// Whether the compositor can draw the program: why not, where it cannot.
    pub fn drawable(&self) -> Result<(), ComposeError> {
        self.pictures()?.drawable()
    }

    /// Snapshot the top sequence's unified 6-buffer OpenCL/GPU-ready [`gauge_sim::WorldArena`]
    /// at `at` from its Merkle-cached [`gauge_sim::MultiphysicsTimeline`].
    pub fn physics_arena_at(&self, at: Time) -> Option<gauge_sim::WorldArena> {
        self.pictures().ok()?.physics_arena_at(at)
    }

    fn runtime_ref(&self) -> Result<&Arc<WorldRuntime>, &ComposeError> {
        self.runtime
            .get_or_init(|| {
                let top = self.sequence();
                let planned = Planned::new(&self.project, &self.catalog, top).map(Arc::new)?;
                let metres = top.metres_per_frame_height();
                let frame = top.world.as_ref().map_or(
                    gauge_model::world::SpatialFrame::LegacyFrameHeightsYDown,
                    |w| w.frame,
                );
                let env_cache = planned.env_cache();
                let env_spec = env_cache.as_ref().map(|arc| {
                    arc.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .spec()
                        .clone()
                });
                Ok(Arc::new(WorldRuntime {
                    planned,
                    frame,
                    metres_per_frame_height: metres,
                    env_spec,
                    env_cache,
                }))
            })
            .as_ref()
    }

    /// Shared compiled [`WorldRuntime`] (physics, 3D scene, spatial frame, and acoustics) backing
    /// both visual rendering and audio synthesis for this worldsheet.
    pub fn world_runtime(&self) -> Result<Arc<WorldRuntime>, ComposeError> {
        self.runtime_ref().map(Arc::clone).map_err(Clone::clone)
    }

    /// Pointer identity of the top sequence's single shared `Arc<Mutex<SimEnvTimelineCache>>`
    /// (matches [`crate::Compositor::env_cache_ptr`] and [`WorldRuntime::env_cache_ptr`]).
    pub fn env_cache_ptr(&self) -> Option<usize> {
        self.world_runtime().ok()?.env_cache_ptr()
    }

    /// Advance the sequence's shared Layer-1 `World::physics`-backed [`gauge_world::env::SimEnv`]
    /// by one tick via [`crate::draw::SimEnvTimelineCache::step_next`], recording the action so
    /// subsequent visual/audio renders observe the exact stepped state.
    pub fn step_physics_env(
        &self,
        action: &gauge_world::env::EnvAction,
    ) -> Option<gauge_world::env::EnvStepResult> {
        let rt = self.world_runtime().ok()?;
        let cache_arc = rt.env_cache()?;
        let mut guard = cache_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.step_next(action).ok()
    }

    fn pictures_arc(&self) -> Result<Arc<Planned>, ComposeError> {
        self.world_runtime().map(|rt| Arc::clone(&rt.planned))
    }

    /// The program's pictures as they are planned once for every drawing of them.
    pub(crate) fn pictures(&self) -> Result<&Planned, ComposeError> {
        self.runtime_ref()
            .map(|rt| rt.planned.as_ref())
            .map_err(Clone::clone)
    }

    /// Prune the compiled sound program to the causal temporal domain of dependence of `window`,
    /// widened by `margin_samples` on both sides for lookahead PDC and FX tails.
    ///
    /// Returns `(pruned_program, retained_voices, pruned_voices)`.
    pub fn sound_in_window(
        &self,
        window: SpacetimeWindow,
        margin_samples: i64,
    ) -> Result<(gauge_audio::Program, usize, usize), gauge_audio::PlanError> {
        let program = self.sound()?;
        Ok(program.window(window.from, window.to, margin_samples))
    }

    /// Compute the 4D spacetime causal Domain-of-Dependence (DoD) / Region-of-Interest (RoI)
    /// slice for evaluating `window`:
    ///
    /// - active video clips overlapping `[from, to)` (closed under parent transform chains),
    /// - pruned audio voices & active audio tracks inside `[from, to)`,
    /// - forward physics integration horizon (`Some(window.to)` only when dynamic/cloth physics
    ///   begins strictly before `window.to`; future physics after `window.to` is causally pruned),
    /// - deduplicated media files read inside `[from, to)` across video and audio.
    pub fn causal_slice(
        &self,
        window: SpacetimeWindow,
        audio_margin_samples: i64,
    ) -> Result<CausalSliceReport, ComposeError> {
        use gauge_model::{Content, Param, TrackKind, Value};
        use std::collections::{BTreeSet, HashMap};

        let seq = self.sequence();

        // Index clips on enabled video tracks to close active clips under `parent` references.
        let mut video_clips: HashMap<&str, &gauge_model::Clip> = HashMap::new();
        let mut overlapping_video: Vec<&gauge_model::Clip> = Vec::new();
        let mut has_causal_physics = seq.world.as_ref().is_some_and(|w| w.physics.is_some());

        for track in &seq.tracks {
            if track.kind != TrackKind::Video || !track.enabled {
                continue;
            }
            for clip in &track.clips {
                if !clip.enabled {
                    continue;
                }
                video_clips.insert(clip.id.as_str(), clip);
                let clip_end = clip.end();
                if clip.start < window.to && clip_end > window.from {
                    overlapping_video.push(clip);
                }
                if clip.start < window.to && clip.simulated_through_time() {
                    has_causal_physics = true;
                }
            }
        }

        // Close active video clips under parent-transform dependencies while preserving order.
        let mut active_set: BTreeSet<String> = BTreeSet::new();
        for clip in &overlapping_video {
            let mut cur = Some(*clip);
            while let Some(c) = cur {
                if !active_set.insert(c.id.as_str().to_owned()) {
                    break;
                }
                cur = c
                    .parent
                    .as_ref()
                    .and_then(|pid| video_clips.get(pid.as_str()).copied());
            }
        }
        let mut active_video_clips: Vec<String> = Vec::with_capacity(active_set.len());
        let mut media_reads: BTreeSet<String> = BTreeSet::new();
        for track in &seq.tracks {
            if track.kind != TrackKind::Video || !track.enabled {
                continue;
            }
            for clip in &track.clips {
                if !active_set.contains(clip.id.as_str()) {
                    continue;
                }
                active_video_clips.push(clip.id.as_str().to_owned());
                if let Content::Media { media, .. } = &clip.content
                    && let Some(m) = self.project.media(media.as_str())
                {
                    media_reads.insert(m.path.clone());
                } else if let Content::Generator { params, .. } = &clip.content
                    && let Some(Param::Static(Value::Text(file))) = params.get("file")
                    && !file.is_empty()
                {
                    media_reads.insert(file.clone());
                }
            }
        }

        let (active_audio_tracks, retained_audio_voices, pruned_audio_voices) =
            if let Ok((program, _)) = self.heard() {
                let (pruned_prog, retained, pruned) =
                    program.window(window.from, window.to, audio_margin_samples);
                let from_s = gauge_audio::sample_of(window.from);
                let to_s = gauge_audio::sample_of(window.to).max(from_s);
                for (path, _, _) in program.reads(from_s, to_s, audio_margin_samples.max(0)) {
                    media_reads.insert(path.to_owned());
                }
                let tracks = pruned_prog
                    .active_tracks()
                    .into_iter()
                    .map(str::to_owned)
                    .collect();
                (tracks, retained, pruned)
            } else {
                (Vec::new(), 0, 0)
            };

        Ok(CausalSliceReport {
            window,
            active_video_clips,
            active_audio_tracks,
            retained_audio_voices,
            pruned_audio_voices,
            physics_horizon: has_causal_physics.then_some(window.to),
            media_reads: media_reads.into_iter().collect(),
        })
    }
}

/// Bounded 4D spacetime evaluation window `[from, to)` on a [`CompiledWorldsheet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpacetimeWindow {
    pub from: Time,
    pub to: Time,
}

impl SpacetimeWindow {
    pub fn new(from: Time, to: Time) -> Self {
        let from = from.max(Time::ZERO);
        let to = to.max(from);
        Self { from, to }
    }
}

/// Causal Domain-of-Dependence (DoD) / Region-of-Interest (RoI) analysis for evaluating a
/// [`SpacetimeWindow`] without integrating future physics or mixing out-of-window audio voices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CausalSliceReport {
    pub window: SpacetimeWindow,
    /// Video clip ids whose span overlaps `[from, to)` (closed under parent transforms).
    pub active_video_clips: Vec<String>,
    /// Audio track ids that retain at least one audible voice inside the pruned window.
    pub active_audio_tracks: Vec<String>,
    /// Number of audio voices retained in the pruned audio [`gauge_audio::Program`].
    pub retained_audio_voices: usize,
    /// Number of audio voices outside the causal window that were pruned.
    pub pruned_audio_voices: usize,
    /// Forward-simulation causal horizon (`Some(window.to)`) when any stateful physics clip
    /// starts strictly before `window.to`; `None` when no stateful physics needs integration.
    pub physics_horizon: Option<Time>,
    /// Deduplicated media paths required inside `[from, to)` across picture and sound.
    pub media_reads: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_audio::{Library, Mixer};

    struct SilentLibrary;
    impl Library for SilentLibrary {
        fn open(&self, _path: &str) -> Option<Box<dyn gauge_audio::Reader>> {
            None
        }
    }

    #[test]
    fn compile_in_dir_resolves_relative_audio_foley_sidecar_and_caches_stamps() {
        let dir = tempfile::tempdir().expect("tempdir");
        let sidecar = dir.path().join("impacts.json");
        std::fs::write(
            &sidecar,
            r#"[{"kind":"impact","time":0.05,"impulse":18.0,"position":[0.0,0.0,0.0],"material":"metal"}]"#,
        )
        .expect("write foley sidecar");

        let src = r#"gauge 1

sequence main rate=24 size=320x180 audio=48000
  track a1 audio
    clip f1 gen=audio.foley@1 at=0s dur=1s
      set file="impacts.json"
"#;
        let project = gauge_lang::parse_document(src, Catalog::builtin())
            .expect("parse project")
            .project;
        let plan = CompiledWorldsheet::compile_cached_in_dir(
            &project,
            Catalog::builtin(),
            Some("main"),
            Some(dir.path()),
        )
        .expect("compile_cached_in_dir");
        assert_eq!(plan.base_dir(), Some(dir.path()));
        let prog = plan.sound().expect("relative foley sidecar must resolve");

        let mut mixer = Mixer::new(&prog, Arc::new(SilentLibrary), 0);
        let mut buf = vec![0.0f32; 48_000 * 2];
        mixer.pull(&mut buf);
        let peak = buf.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        assert!(
            peak > 1e-3,
            "expected audible modal foley from relative sidecar, got peak={peak}"
        );
    }

    #[test]
    fn live_physics_to_foley_synthesizes_impact_audio_and_vbd_cloth_drapes() {
        let src = r#"gauge 1

sequence main rate=24 size=320x180 audio=48000
  track v1 video
    clip floor gen=mesh@1 at=0s dur=1.5s
      set kind=box
      set physics=static
      set y=0.35
      set scale_x=2.0
      set scale_y=0.1
  track v2 video
    clip ball gen=mesh@1 at=0s dur=1.5s
      set kind=sphere
      set physics=dynamic
      set y=-0.35
      set scale=0.16
      set mass=2.0
      set restitution=0.6
  track v3 video
    clip flag gen=mesh@1 at=0s dur=1.5s
      set kind=grid
      set physics=cloth
      set cloth_pin=top
      set cloth_contact=vbd
      set x=0.45
      set scale=0.3
  track a1 audio
    clip foley_live gen=audio.foley@1 at=0s dur=1.5s
      set events="physics"
      set material=metal
"#;
        let project = gauge_lang::parse_document(src, Catalog::builtin())
            .expect("parse live physics+foley project")
            .project;

        // 1. Live physics-to-foley extraction detects the ball hitting the floor without sidecars.
        let events = crate::sequence_foley_events(
            &project,
            Catalog::builtin(),
            Some("main"),
            gauge_audio::foley::ModalMaterial::Metal,
        )
        .expect("sequence_foley_events");
        assert!(
            !events.is_empty(),
            "falling dynamic sphere hitting static floor must emit at least one impact foley event"
        );

        // 2. CompiledWorldsheet wires events="physics" straight into the streaming audio mixer.
        let plan = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
            .expect("compile worldsheet");
        let prog = plan.sound().expect("live physics foley audio program");
        let mut mixer = Mixer::new(&prog, Arc::new(SilentLibrary), 0);
        let mut buf = vec![0.0f32; 72_000 * 2];
        mixer.pull(&mut buf);
        let peak = buf.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        assert!(
            peak > 1e-3,
            "expected audible live physics-synchronized modal foley, got peak={peak}"
        );

        // 3. Inline cloth_contact=vbd drapes deterministically under gravity with finite vertices.
        let readings = crate::sequence_cloth_readings(
            &project,
            Catalog::builtin(),
            Some("main"),
            "flag",
            &[Time::ZERO, Time::from_seconds(0.5).unwrap()],
        )
        .expect("cloth_readings")
        .expect("flag cloth present");
        assert_eq!(readings.len(), 2);
        assert!(readings[1].vertices > 4);
        assert!(readings[1].center.iter().all(|c| c.is_finite()));
        assert!(
            readings[1].drop > 0.0 || readings[1].speed > 0.0,
            "VBD cloth should deform under gravity, got {:?}",
            readings[1]
        );
    }

    #[test]
    fn causal_slice_prunes_out_of_window_voices_bit_identically_and_bounds_physics_horizon() {
        let src = r#"gauge 1

sequence main rate=24 size=320x180 audio=48000
  track v1 video
    clip intro gen=solid@1 at=0s dur=1s
      set color=#112233
    clip middle gen=solid@1 at=2s dur=1s
      set color=#445566
  track v2 video
    clip late_ball gen=mesh@1 at=3s dur=1s
      set kind=sphere
      set physics=dynamic
      set y=-0.3
  track a1 audio
    clip early_foley gen=audio.foley@1 at=0s dur=1s
      set material=metal
      set scale=0.8
    clip mid_foley gen=audio.foley@1 at=2s dur=1s
      set material=wood
      set scale=0.9
    clip late_foley gen=audio.foley@1 at=4s dur=1s
      set material=glass
      set scale=0.8
"#;
        let project = gauge_lang::parse_document(src, Catalog::builtin())
            .expect("parse causal slice project")
            .project;
        let ws = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
            .expect("compile worldsheet");

        // Window [2s, 3s): precedes late_ball (which starts at 3s), overlaps only middle + mid_foley.
        let win_mid = SpacetimeWindow::new(
            Time::from_seconds(2.0).unwrap(),
            Time::from_seconds(3.0).unwrap(),
        );
        let report = ws.causal_slice(win_mid, 0).expect("causal_slice");
        assert_eq!(report.active_video_clips, vec!["middle".to_owned()]);
        assert_eq!(report.active_audio_tracks, vec!["a1".to_owned()]);
        assert_eq!(report.retained_audio_voices, 1);
        assert_eq!(report.pruned_audio_voices, 2);
        assert_eq!(
            report.physics_horizon, None,
            "dynamic ball starts at 3s >= window.to, so [2s, 3s) requires zero physics integration"
        );

        // Mixing the pruned program over [2s, 3s) must match the full program bit-for-bit.
        let full_prog = ws.sound().expect("full sound");
        let (pruned_prog, retained, pruned) =
            ws.sound_in_window(win_mid, 0).expect("sound_in_window");
        assert_eq!((retained, pruned), (1, 2));

        let start_sample = gauge_audio::sample_of(win_mid.from);
        let frames = (gauge_audio::sample_of(win_mid.to) - start_sample) as usize;
        let full_pcm = full_prog.render(Arc::new(SilentLibrary), start_sample, frames);
        let pruned_pcm = pruned_prog.render(Arc::new(SilentLibrary), start_sample, frames);
        assert_eq!(
            full_pcm, pruned_pcm,
            "causally pruned audio program must mix bit-identically over the window"
        );
        let peak = pruned_pcm
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        assert!(
            peak > 1e-3,
            "expected audible foley in [2s, 3s), peak={peak}"
        );

        // Window [3s, 4s): overlaps late_ball -> physics_horizon must bound at Some(4s).
        let win_late = SpacetimeWindow::new(
            Time::from_seconds(3.0).unwrap(),
            Time::from_seconds(4.0).unwrap(),
        );
        let late_report = ws.causal_slice(win_late, 0).expect("late causal_slice");
        assert_eq!(late_report.physics_horizon, Some(win_late.to));
        assert_eq!(late_report.active_video_clips, vec!["late_ball".to_owned()]);
        assert_eq!(late_report.retained_audio_voices, 0);
        assert_eq!(late_report.pruned_audio_voices, 3);
    }

    #[test]
    fn a_slice_has_a_physics_horizon_exactly_where_the_compositor_simulates_through_time() {
        let catalog = Catalog::builtin();
        let window = SpacetimeWindow::new(Time::ZERO, Time::from_seconds(0.5).unwrap());
        for content in ["gen=solid@1", "gen=mesh@1", "seq=inner"] {
            for physics in ["none", "dynamic", "static", "cloth"] {
                for three_d in [false, true] {
                    let src = format!(
                        "gauge 1\n\n\
                         sequence inner rate=24 size=320x180\n  track v1 video\n    \
                         clip fill gen=solid@1 at=0s dur=1s\n\n\
                         sequence main rate=24 size=320x180\n  track v1 video\n    \
                         clip body {content} at=0s dur=1s\n      \
                         set physics={physics} three_d={three_d}\n"
                    );
                    let case = format!("{content} physics={physics} three_d={three_d}");
                    let project = gauge_lang::parse_document(&src, catalog)
                        .unwrap_or_else(|error| panic!("{case}: {error:?}"))
                        .project;
                    // What the compositor carries from each time to the next: a body its
                    // simulation moves, a cloth it drapes.
                    let moved = crate::sequence_world_spec(&project, catalog, Some("main"))
                        .expect("the world")
                        .is_some_and(|world| {
                            world
                                .dynamic_clips
                                .iter()
                                .any(|(id, _)| id.as_str() == "body")
                        });
                    let draped = crate::sequence_cloth_readings(
                        &project,
                        catalog,
                        Some("main"),
                        "body",
                        &[Time::ZERO],
                    )
                    .expect("the cloth")
                    .is_some();
                    let horizon = CompiledWorldsheet::compile(&project, catalog, Some("main"))
                        .expect("compile worldsheet")
                        .causal_slice(window, 0)
                        .expect("causal_slice")
                        .physics_horizon;
                    assert_eq!(horizon.is_some(), moved || draped, "{case}");
                }
            }
        }
    }

    /// Six slabs around an 8 x 5 x 10 m room: a mic in it hears the cascade beside the specular
    /// reflections, and the room's own decay for as long as the walls let it ring.
    #[test]
    fn a_world_mic_in_a_built_room_hears_its_cascade_and_its_decay() {
        let slabs = [
            ("floor", [0.0, 2.6, 0.0], [8.4, 0.2, 10.4]),
            ("roof", [0.0, -2.6, 0.0], [8.4, 0.2, 10.4]),
            ("left", [-4.1, 0.0, 0.0], [0.2, 5.4, 10.4]),
            ("right", [4.1, 0.0, 0.0], [0.2, 5.4, 10.4]),
            ("back", [0.0, 0.0, -5.1], [8.4, 5.4, 0.2]),
            ("front", [0.0, 0.0, 5.1], [8.4, 5.4, 0.2]),
        ];
        let mut src = "gauge 1\n\nsequence main rate=24 size=180x180 audio=48000\n".to_owned();
        for (i, (name, at, size)) in slabs.iter().enumerate() {
            src += &format!(
                "  track v{i} video\n    clip {name} gen=mesh@1 at=0s dur=1s\n      set kind=box\n      \
                 set physics=static\n      set x={}\n      set y={}\n      set z={}\n      \
                 set width={}\n      set height={}\n      set length={}\n",
                at[0], at[1], at[2], size[0], size[1], size[2]
            );
        }
        let project = gauge_lang::parse_document(&src, Catalog::builtin())
            .expect("parse")
            .project;
        let ws = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
            .expect("compile");
        let provider = ws
            .pictures()
            .expect("pictures")
            .build_acoustic_provider(None)
            .0
            .expect("a scene with walls");
        let emitter = gauge_geom::acoustics::AcousticEmitter::new("s", [1.0, 0.2, -2.5], [0.0; 3]);
        let listener = gauge_geom::acoustics::AcousticListener::new(
            gauge_geom::lie::Se3::from_translation([-1.0, 0.0, 2.0]),
            [0.0; 3],
        );
        let heard = provider("main", "", Time::ZERO, &emitter, &listener);
        let again = provider("main", "", Time::ZERO, &emitter, &listener);
        assert_eq!(heard, again);
        assert!(
            heard.early_reflections.len() > 24,
            "{} reflections, the cascade's among them",
            heard.early_reflections.len()
        );
        // Eyring's time for the room between the slabs, their concrete keeping 0.945 of the
        // mid-band energy: 0.161 V / (-S ln 0.945).
        let eyring = 0.161 * 400.0 / (340.0 * -(0.945f64.ln()));
        let got = heard.late_reverb.rt60_sec;
        assert!(
            (got / eyring - 1.0).abs() < 0.35,
            "{got:.2} s against {eyring:.2} s: {:?}",
            heard.late_reverb
        );
    }

    #[test]
    fn three_layer_audio_world_mic_bvh_occlusion_bypass_and_time_warp() {
        use gauge_model::{TimeWarp, WarpInterp, WarpKnot};

        // 1. Non-spatial foley vs audio.world_mic(bypass=1) must be bit-identical (P = I).
        let dry_src = r#"gauge 1

sequence main rate=24 size=320x180 audio=48000
  track a1 audio
    clip r1 gen=audio.foley@1 at=0s dur=0.5s
      set material=metal
      set scale=1.0
"#;
        let bypass_src = r#"gauge 1

sequence main rate=24 size=320x180 audio=48000
  track a1 audio
    clip r1 gen=audio.foley@1 at=0s dur=0.5s
      set material=metal
      set scale=1.0
      fx audio.world_mic@1 x=0 y=0 z=-2 bypass=1
"#;
        let dry_proj = gauge_lang::parse_document(dry_src, Catalog::builtin())
            .expect("parse dry")
            .project;
        let bypass_proj = gauge_lang::parse_document(bypass_src, Catalog::builtin())
            .expect("parse bypass")
            .project;
        let dry_ws = CompiledWorldsheet::compile(&dry_proj, Catalog::builtin(), Some("main"))
            .expect("compile dry");
        let bypass_ws = CompiledWorldsheet::compile(&bypass_proj, Catalog::builtin(), Some("main"))
            .expect("compile bypass");
        let dry_pcm = dry_ws
            .sound()
            .expect("dry sound")
            .render(Arc::new(SilentLibrary), 0, 24_000);
        let bypass_pcm =
            bypass_ws
                .sound()
                .expect("bypass sound")
                .render(Arc::new(SilentLibrary), 0, 24_000);
        assert_eq!(
            dry_pcm, bypass_pcm,
            "audio.world_mic bypass=1 (P=I) must match unbound non-spatial track bit-for-bit"
        );

        // 2. Spatialized foley behind a static 3D wall in the sequence BVH must attenuate vs open air.
        let open_src = r#"gauge 1

sequence main rate=24 size=320x180 audio=48000
  track v1 video
    clip floor gen=mesh@1 at=0s dur=1s
      set kind=box
      set physics=static
      set y=2.0
      set scale_x=4.0
      set scale_y=0.1
  track a1 audio
    clip turbine gen=audio.foley@1 at=0s dur=0.6s
      set material=metal
      set scale=1.0
      fx audio.world_mic@1 x=0 y=0 z=-2 listener_x=0 listener_y=0 listener_z=2
"#;
        let walled_src = r#"gauge 1

sequence main rate=24 size=320x180 audio=48000
  track v1 video
    clip wall gen=mesh@1 at=0s dur=1s
      set kind=box
      set physics=static
      set x=0
      set y=0
      set z=0
      set scale_x=6.0
      set scale_y=6.0
  track a1 audio
    clip turbine gen=audio.foley@1 at=0s dur=0.6s
      set material=metal
      set scale=1.0
      fx audio.world_mic@1 x=0 y=0 z=-2 listener_x=0 listener_y=0 listener_z=2
"#;
        let open_proj = gauge_lang::parse_document(open_src, Catalog::builtin())
            .expect("parse open")
            .project;
        let walled_proj = gauge_lang::parse_document(walled_src, Catalog::builtin())
            .expect("parse walled")
            .project;
        let open_ws = CompiledWorldsheet::compile(&open_proj, Catalog::builtin(), Some("main"))
            .expect("compile open");
        let walled_ws = CompiledWorldsheet::compile(&walled_proj, Catalog::builtin(), Some("main"))
            .expect("compile walled");
        let open_pcm =
            open_ws
                .sound()
                .expect("open sound")
                .render(Arc::new(SilentLibrary), 0, 28_800);
        let walled_pcm =
            walled_ws
                .sound()
                .expect("walled sound")
                .render(Arc::new(SilentLibrary), 0, 28_800);
        let rms = |buf: &[f32]| -> f64 {
            (buf.iter()
                .map(|&s| f64::from(s) * f64::from(s))
                .sum::<f64>()
                / buf.len() as f64)
                .sqrt()
        };
        assert!(
            rms(&walled_pcm) < rms(&open_pcm) * 0.45,
            "3D BVH wall must attenuate audio.world_mic stream: open={} walled={}",
            rms(&open_pcm),
            rms(&walled_pcm)
        );

        // 3. Chunk-size invariance of Mixer running audio.world_mic.
        let prog = walled_ws.sound().expect("walled sound");
        let mut chunked_mixer = Mixer::new(&prog, Arc::new(SilentLibrary), 0);
        let mut chunked_pcm = vec![0.0f32; 28_800 * 2];
        let mut pos = 0usize;
        for &sz in &[17usize, 131, 512, 2048, 7000, 19_092] {
            let take = sz.min(28_800 - pos);
            chunked_mixer.pull(&mut chunked_pcm[pos * 2..(pos + take) * 2]);
            pos += take;
        }
        assert_eq!(pos, 28_800);
        assert_eq!(
            walled_pcm, chunked_pcm,
            "audio.world_mic inside Mixer must remain strictly chunk-size invariant"
        );

        // 4. TimeWarp coherent sound_warped compilation succeeds and renders audibly.
        let warp = TimeWarp::piecewise(
            vec![
                WarpKnot::new(Time::ZERO, Time::ZERO, WarpInterp::Linear),
                WarpKnot::new(
                    Time::from_seconds(0.6).unwrap(),
                    Time::from_seconds(0.3).unwrap(),
                    WarpInterp::Linear,
                ),
            ],
            1.0,
            1.0,
        )
        .unwrap();
        let warped_prog = open_ws.sound_warped(&warp).expect("sound_warped");
        let warped_pcm = warped_prog.render(Arc::new(SilentLibrary), 0, 28_800);
        assert!(
            rms(&warped_pcm) > 1e-3,
            "warped worldsheet audio must be audible"
        );

        // 5. `CompiledWorldsheet::heard()` automatically pulls back `sequence.warp` and tags
        //    distinct `scene_digest` values whenever 3D walls or warp change.
        assert_ne!(
            open_ws.sound().unwrap().scene_digest(),
            walled_ws.sound().unwrap().scene_digest(),
            "adding/moving a 3D acoustic wall must change Program::scene_digest()"
        );
        let mut seq_warped_project = open_ws.project().as_ref().clone();
        seq_warped_project.sequences[0].warp = Some(warp);
        let auto_warped_ws =
            CompiledWorldsheet::compile(&seq_warped_project, Catalog::builtin(), None)
                .expect("compile sequence with warp");
        assert_ne!(
            open_ws.sound().unwrap().scene_digest(),
            auto_warped_ws.sound().unwrap().scene_digest(),
            "sequence.warp must automatically be reflected in heard()/sound() scene_digest"
        );
        assert_eq!(
            auto_warped_ws.sound().unwrap().scene_digest(),
            warped_prog.scene_digest(),
            "sequence.warp via heard() must match explicit sound_warped()"
        );
    }

    #[test]
    fn phase6_shared_multiphysics_timeline_deduplicates_scrub_cue_foley_and_acoustics() {
        let src = r#"gauge 1

sequence main rate=24 size=160x90 audio=48000
  track v1 video
    clip floor gen=mesh@1 at=0s dur=1.2s
      set kind=box
      set physics=static
      set y=0.6
      set scale_x=4.0
      set scale_y=0.1
  track v2 video
    clip orb gen=mesh@1 at=0s dur=1.2s
      set kind=sphere
      set physics=dynamic
      set y=-0.4
      set scale_x=0.22
      set scale_y=0.22
      set restitution=0.55
  track v3 video
    clip drape gen=mesh@1 at=0s dur=1.2s
      set kind=grid
      set physics=cloth
      set y=-0.3
      set z=0.4
      set scale_x=0.4
      set scale_y=0.4
  track a1 audio
    clip foley gen=audio.foley@1 at=0s dur=1.2s
      set events="physics"
      fx audio.world_mic@1 emitter="orb" listener_x=0 listener_y=0 listener_z=2
"#;
        let project = gauge_lang::parse_document(src, Catalog::builtin())
            .expect("parse phase6 unified physics project")
            .project;
        let ws1 = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
            .expect("compile ws1");
        // Tick 84 (0.70s at 120 Hz) is aligned with both rigid (stride 12) and cloth (stride 6)
        // checkpoints, verifying strictly 0 extra replay steps on a Merkle cache hit.
        let t_mid = Time::from_flicks(gauge_sim::DEFAULT_STEP_FLICKS * 84);

        let plan1 = ws1.pictures_arc().expect("plan1");
        let arena1 = plan1
            .physics_arena_at(t_mid)
            .expect("unified WorldArena snapshot");
        assert_eq!(arena1.header.body_count, 2);
        assert!(
            arena1.header.node_count > 10,
            "cloth vertices must populate unified NodeSoA: {}",
            arena1.header.node_count
        );
        let steps_after_ws1 = plan1.physics_replay_steps();
        assert!(steps_after_ws1 > 0);

        // 2. Compile a second worldsheet (e.g. concurrent preview/gpb2/audio consumer) over the
        //    identical project: it must attach to the exact same Merkle-cached MultiphysicsTimeline
        //    and incur zero additional physics replay steps at t_mid.
        let ws2 = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
            .expect("compile ws2");
        let plan2 = ws2.pictures_arc().expect("plan2");
        let arena2 = plan2
            .physics_arena_at(t_mid)
            .expect("shared WorldArena snapshot");
        assert_eq!(arena1.bodies.pos_inv_mass, arena2.bodies.pos_inv_mass);
        assert_eq!(arena1.nodes.pos_mass, arena2.nodes.pos_mass);
        assert_eq!(
            plan2.physics_replay_steps(),
            steps_after_ws1,
            "second worldsheet must reuse the Merkle-cached MultiphysicsTimeline with zero extra steps"
        );

        // 3. Build 4D acoustic + Foley audio stream through the exact same shared timeline.
        let prog = ws2.sound().expect("sound with foley + world_mic");
        let pcm = prog.render(Arc::new(SilentLibrary), 0, 48_000);
        let peak = pcm.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(
            peak > 1e-4,
            "unified physics -> Foley -> 4D world_mic pipeline must produce audible signal, got {peak}"
        );
    }

    #[test]
    fn layer1_world_physics_drives_sim_env_through_compiled_worldsheet() {
        let src = r#"gauge 1

sequence main rate=30 size=160x90 audio=48000
  world frame=metric_y_up strata=30,240,48000 seconds=2
    physics gravity=0,-9.81,0 ground=0 substeps=4
      body crate_01 pos=0,0.8,0 q=1,0,0,0 vel=0,0,0 omega=0,0,0 mass=2 restitution=0.2 friction=0.5 shape="box:0.15,0.15,0.15" color=0.8,0.3,0.2 static=false
  track v1 video
    clip bg gen=solid@1 at=0s dur=2s
"#;
        let project = gauge_lang::parse_document(src, Catalog::builtin())
            .expect("parse metric world physics document")
            .project;
        let ws = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
            .expect("compile worldsheet");
        let rt = ws.world_runtime().expect("world runtime");
        assert_eq!(rt.frame, gauge_model::world::SpatialFrame::MetricYUp);
        assert_eq!(rt.env_spec().expect("lowered EnvSpec").props.len(), 1);
        let rt_arc = rt.env_cache().expect("runtime env_cache");
        let plan_arc = ws
            .pictures()
            .expect("planned")
            .env_cache()
            .expect("plan env_cache");
        assert!(
            Arc::ptr_eq(&rt_arc, &plan_arc),
            "WorldRuntime and Planned must share ONE Arc<Mutex<SimEnvTimelineCache>>"
        );
        let step = ws
            .step_physics_env(&gauge_world::env::EnvAction { values: Vec::new() })
            .expect("step SimEnv from CompiledWorldsheet");
        assert!(step.obs.time_sec > 0.0);
        assert_eq!(rt.physics_tick_and_time().map(|(t, _)| t), Some(1));
    }

    #[test]
    fn post_daw_world_acoustic_body_and_circuit_stream_into_compiled_worldsheet_sound() {
        use gauge_geom::lie::Se3;
        use gauge_model::time::FLICKS_PER_SECOND;
        use gauge_model::world::{
            AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ControlAnnotation,
            DiracCouplingKind, DiracPortDecl, PhysicsDomainSpec, PhysicsSystem, SensorDecl,
            SensorKind,
        };

        let mut project = gauge_lang::parse_document(
            r#"gauge 1

sequence main rate=30 size=160x90 audio=48000
  track v1 video
    clip bg gen=solid@1 at=0s dur=0.5s
"#,
            Catalog::builtin(),
        )
        .expect("parse base sequence")
        .project;
        let mut world = gauge_model::World::metric_y_up();
        world.fps = Some(30.0);
        world.seconds = Some(0.5);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, 0.0, 0.0],
            ground_y: None,
            substeps: 2,
            domains: vec![
                PhysicsDomainSpec::AcousticBody {
                    id: "cello".to_owned(),
                    pose: Se3::from_translation([0.8, 0.5, 0.0]),
                    graph_json: "{}".to_owned(),
                    material: "wood".to_owned(),
                },
                PhysicsDomainSpec::AnalogCircuit {
                    id: "moog".to_owned(),
                    pose: Se3::from_translation([-0.6, 0.5, 0.0]),
                    graph_json: "{}".to_owned(),
                },
                PhysicsDomainSpec::AcousticCavity {
                    id: "hall".to_owned(),
                    dims: [6, 6, 6],
                    voxel_size: 0.4,
                    origin: [-1.2, 0.0, -1.2],
                    speed_of_sound: 343.0,
                    air_density: 1.225,
                    absorption: None,
                    material: None,
                },
            ],
            ports: vec![DiracPortDecl {
                id: "cello_room".to_owned(),
                endpoint_a: "cello".to_owned(),
                endpoint_b: "hall".to_owned(),
                kind: DiracCouplingKind::VibroAcoustic,
                z0_impedance: 413.0,
                multirate_substeps: Some(200),
            }],
            sensors: vec![SensorDecl {
                id: "mic0".to_owned(),
                kind: SensorKind::AcousticMic,
                pose: Se3::from_translation([0.0, 0.5, 0.5]),
                mount_domain: None,
                width: None,
                height: None,
                fov_y_deg: None,
            }],
            annotations: vec![
                ControlAnnotation {
                    id: "strike0".to_owned(),
                    domain: "cello".to_owned(),
                    port: "hammer".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(FLICKS_PER_SECOND / 4),
                    value: AnnotationValue::Scalar(4.0),
                    interpolation: AnnotationInterpolation::StepZoh,
                    origin: AnnotationOrigin::UserControl,
                    tags: Default::default(),
                },
                ControlAnnotation {
                    id: "drive0".to_owned(),
                    domain: "moog".to_owned(),
                    port: "v_in".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(FLICKS_PER_SECOND / 2),
                    value: AnnotationValue::Scalar(2.0),
                    interpolation: AnnotationInterpolation::StepZoh,
                    origin: AnnotationOrigin::UserControl,
                    tags: Default::default(),
                },
            ],
            ..Default::default()
        }));
        project.sequences[0].world = Some(world);

        // ZERO audio tracks or DAW clips in the sequence — yet CompiledWorldsheet::sound()
        // automatically streams unified Layer-P 48 kHz stereo PCM from the shared SimEnv!
        assert!(project.sequences[0].tracks.len() == 1);
        let ws = CompiledWorldsheet::compile(&project, Catalog::builtin(), Some("main"))
            .expect("compile Post-DAW worldsheet");
        let prog = ws.sound().expect("Post-DAW CompiledWorldsheet::sound()");
        assert!(
            prog.tracks().any(|id| id == "__world_physics_audio"),
            "synthetic __world_physics_audio track must be wired automatically"
        );
        let full = prog.render(Arc::new(SilentLibrary), 0, 24_000);
        let peak = full.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(
            peak > 1e-4,
            "Post-DAW Layer-P world audio must be audible through CompiledWorldsheet::sound(), peak={peak}"
        );

        // Chunk-size invariance across irregular block reads via Mixer.
        let mut mixer = gauge_audio::Mixer::new(&prog, Arc::new(SilentLibrary), 0);
        let mut streamed = vec![0.0f32; 24_000 * 2];
        let mut pos = 0usize;
        let chunks = [137usize, 513, 1024, 71, 4096];
        let mut ci = 0usize;
        while pos < 24_000 {
            let take = chunks[ci % chunks.len()].min(24_000 - pos);
            mixer.pull(&mut streamed[pos * 2..(pos + take) * 2]);
            pos += take;
            ci += 1;
        }
        assert_eq!(full.len(), streamed.len());
        for (i, (&a, &b)) in full.iter().zip(&streamed).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "chunk mismatch at sample {i}");
        }
    }
}
