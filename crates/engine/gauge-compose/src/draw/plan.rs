//! What a program is planned into before a frame is drawn ([`super::builder`] plans it): each
//! sequence with its tracks, sounds, captions, and the clips others move with, each track's clips
//! as it shows them with how they enter, its dips and the transitions that mix two clips, and each
//! clip's source and all about it that does not change over time.

use super::*;

#[derive(Clone)]
pub(super) struct SequencePlan {
    pub(super) id: Id,
    pub(super) name: String,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) rate: Rate,
    pub(super) drop_frame: bool,
    pub(super) duration: Time,
    pub(super) tracks: Vec<TrackPlan>,
    /// Its sound tracks, for effects that draw their sound.
    pub(super) sounds: Vec<SoundPlan>,
    pub(super) captions: Vec<CaptionPlan>,
    /// The clips other clips move with.
    pub(super) rigs: HashMap<Id, Rig>,
    /// Deterministic 3D rigid-body & DEC cloth world for sequences with `physics=dynamic|static|cloth` clips.
    /// Shared by every drawing of the plan: it steps the same world from its checkpoints, which
    /// gives the same state at a time whatever was asked of it before.
    pub(super) physics: Option<Arc<std::sync::Mutex<three_d::physics::PhysicsWorld>>>,
    /// Shared Flicks-checkpointed [`SimEnvTimelineCache`] lowered from Layer-1 `World::physics`.
    pub(super) env_cache:
        Option<Arc<std::sync::Mutex<three_d::physics::env_cache::SimEnvTimelineCache>>>,
    /// Spatial frame declared on the sequence's Layer-1 [`gauge_model::World`].
    pub(super) frame: gauge_model::world::SpatialFrame,
    /// Metric scale (`metres_per_frame_height`) for bridging legacy Y-down camera clips to SI meters.
    pub(super) metres_per_frame_height: f64,
    pub(super) physics_digest: Option<u64>,
    /// Content digest of precomputed audio-reactive feature curves referenced by expressions.
    pub(super) audio_digest: Option<u64>,
    /// Precomputed sequence audio feature table for audio-reactive programmable kernels.
    pub(super) audio_table: Option<Arc<gauge_model::AudioTable>>,
    /// Optional non-monotone observer-to-world time warp applied when sampling physics.
    pub(super) warp: Option<gauge_model::TimeWarp>,
    /// Thin Layer-E post-observer view and finishing DAG attached to `sequence.world`.
    pub(super) output: Option<gauge_model::world::OutputGraph>,
    /// Content digest of Layer-E `World::output` for frame-cache invalidation (strictly
    /// decoupled from `physics_digest` so editing Layer E never invalidates Layer P).
    pub(super) output_digest: Option<[u8; 32]>,
    /// Pre-registered `ClipSource` indices for `OutputOverlay { kind: Graphic | Vector }` assets.
    pub(super) overlay_pictures: HashMap<String, usize>,
    /// Pre-resolved procedural generators (`Shape` / `Particles`) for `OutputOverlay` rendering.
    pub(super) overlay_sources: HashMap<String, &'static dyn PictureSource>,
    /// Planned Layer-P `PhysicsDomainSpec::VisualMesh` domains (poses lifted to Metric Y-Up SI m).
    pub(super) visual_meshes: Vec<VisualMeshPlan>,
    /// Planned Layer-P `PhysicsDomainSpec::VisualText` 3D cards (poses lifted to Metric Y-Up SI m).
    pub(super) visual_texts: Vec<VisualTextPlan>,
    /// Planned Layer-P `LightDecl`s (poses lifted to Metric Y-Up SI m).
    pub(super) world_lights: Vec<gauge_model::world::LightDecl>,
    /// Planned Layer-P `SensorDecl`s (poses lifted to Metric Y-Up SI m).
    pub(super) world_sensors: Vec<gauge_model::world::SensorDecl>,
    /// Planned Layer-P `ControlAnnotation`s (SE(3) splines lifted to Metric Y-Up SI m).
    pub(super) world_annotations: Vec<gauge_model::world::ControlAnnotation>,
    /// True when any `VisualMesh` declares `is_environment_shell: true` (suppresses procedural sky).
    pub(super) has_environment_shell: bool,
    /// Planned Layer-P `MediaSourceDecl`s (`VideoScreen` and `BackdropPlate`, poses in Metric Y-Up SI m).
    pub(super) world_media: Vec<WorldMediaPlan>,
}

/// Planned Layer-P `PhysicsDomainSpec::VisualMesh` ready for direct metric 3D rendering.
#[derive(Clone)]
pub(super) struct VisualMeshPlan {
    pub(super) id: Id,
    pub(super) raw_id: String,
    pub(super) asset_path: Option<String>,
    pub(super) geo_graph: Option<gauge_geom::graph::GeoGraphSpec>,
    /// Pose in canonical Metric Y-Up SI meters (already lifted if sequence frame != MetricYUp).
    pub(super) pose_metric: gauge_geom::lie::Se3,
    pub(super) scale: [f64; 3],
    pub(super) is_environment_shell: bool,
    pub(super) material_override: Option<String>,
    pub(super) props: Option<gauge_model::world::VisualMeshProps>,
    pub(super) fps: f64,
}

/// Planned Layer-P `PhysicsDomainSpec::VisualText` 3D text card (pose/size in Metric Y-Up SI m).
#[derive(Clone)]
pub(super) struct VisualTextPlan {
    pub(super) id: Id,
    pub(super) raw_id: String,
    pub(super) text: String,
    pub(super) pose_metric: gauge_geom::lie::Se3,
    pub(super) scale: [f64; 3],
    pub(super) parent: Option<String>,
    pub(super) font: Option<String>,
    pub(super) size_m: f64,
    pub(super) color_rgb: [f64; 3],
    pub(super) opacity: f64,
    pub(super) enabled: bool,
}

/// Planned Layer-P `MediaSourceDecl` (`VideoScreen` or `BackdropPlate`) backed by `Pictures`.
#[derive(Clone)]
pub(super) struct WorldMediaPlan {
    pub(super) id: Id,
    pub(super) kind: gauge_model::world::MediaSourceKind,
    /// Index into `Drawing.pictures` (`ClipSource` table).
    pub(super) clip_source_idx: usize,
    pub(super) src_size: (u32, u32),
    /// Pose in canonical Metric Y-Up SI meters (already lifted if sequence frame != MetricYUp).
    pub(super) pose_metric: gauge_geom::lie::Se3,
    /// Physical `[width_m, height_m]` in SI meters for `VideoScreen`.
    pub(super) size_m: [f64; 2],
    pub(super) start_flicks: i64,
    pub(super) source_in_flicks: i64,
    pub(super) duration_flicks: Option<i64>,
    pub(super) media_duration_flicks: Option<i64>,
    pub(super) rate_scale: f64,
    pub(super) loop_media: bool,
}

impl WorldMediaPlan {
    /// Evaluate the decoded media timestamp for `world_at`, returning `None` outside the active
    /// playback window `[start_flicks, start_flicks + duration_flicks)`.
    pub(super) fn source_time_at(&self, world_at: Time) -> Option<Time> {
        let rel_flicks = world_at.flicks() - self.start_flicks;
        if rel_flicks < 0 {
            return None;
        }
        if let Some(dur) = self.duration_flicks
            && (dur <= 0 || rel_flicks >= dur)
        {
            return None;
        }
        let rate = if self.rate_scale.is_finite() && self.rate_scale > 0.0 {
            self.rate_scale
        } else {
            1.0
        };
        let scaled = (rel_flicks as f64 * rate).round() as i64;
        let offset = if self.loop_media {
            let period = self
                .media_duration_flicks
                .filter(|&d| d > 0)
                .or_else(|| self.duration_flicks.filter(|&d| d > 0));
            match period {
                Some(p) => scaled.rem_euclid(p),
                None => scaled,
            }
        } else {
            scaled
        };
        Some(Time::from_flicks(
            self.source_in_flicks.saturating_add(offset).max(0),
        ))
    }
}

/// A sound track, for the effects that draw it.
#[derive(Clone)]
pub(super) struct SoundPlan {
    pub(super) id: String,
    /// The track as it feeds its bus, with all its clips do to their sound (`gauge_audio`, the
    /// mixer playback and a render hear): `None` for a track that is not heard, which is silent.
    pub(super) stem: Option<gauge_audio::Program>,
}

#[derive(Clone)]
pub(super) struct CaptionPlan {
    pub(super) text: String,
    pub(super) from: Time,
    pub(super) to: Time,
}

#[derive(Clone)]
pub(super) struct TrackPlan {
    pub(super) id: Id,
    /// Whether it shows; a hidden track is drawn only for effects that read
    /// it.
    pub(super) shows: bool,
    pub(super) shown: Vec<Shown>,
    pub(super) pairs: Vec<Pair>,
}

/// A transition that mixes two shown clips' pictures across their cut.
#[derive(Clone)]
pub(super) struct Pair {
    /// The clips it leaves and enters, by their place in the track's shown;
    /// the same clip when only one of them shows.
    pub(super) from: usize,
    pub(super) to: usize,
    /// Only the clip it enters shows: it enters from nothing.
    pub(super) from_nothing: bool,
    pub(super) def: FxDef,
    pub(super) params: Params,
    pub(super) start: Time,
    pub(super) end: Time,
}

/// A clip as its track shows it: its span with transition handles.
#[derive(Clone)]
pub(super) struct Shown {
    pub(super) plan: ClipPlan,
    pub(super) from: Time,
    pub(super) to: Time,
}

/// A clip other clips move with: what it takes to work out how it has moved them.
#[derive(Clone)]
pub(super) struct Rig {
    pub(super) clip: Clip,
    /// The source's size in its own pixels.
    pub(super) size: (u32, u32),
    pub(super) fit: bool,
    pub(super) path: Option<MotionPath>,
    /// Its `z`, `rotate_x`, and `rotate_y` are its place in depth, which its children in depth
    /// take with it: a clip in depth, or a null. On a flat clip that draws they are nothing, to
    /// itself or to its children, and a camera and a light are turned by numbers of their own.
    pub(super) in_depth: bool,
    pub(super) digest: Option<u64>,
}

impl SequencePlan {
    /// The clips `clip` moves with, from the one it names outward.
    pub(super) fn parents_of<'a>(&'a self, clip: &'a Clip) -> impl Iterator<Item = &'a Rig> {
        let mut parent = clip.parent.as_ref();
        std::iter::from_fn(move || {
            let rig = parent.and_then(|id| self.rigs.get(id))?;
            parent = rig.clip.parent.as_ref();
            Some(rig)
        })
    }

    /// How the parents of `clip` take it at sequence time `at`, the one it names first, in one
    /// pass over them ([`Taken::by`]): each moves it across the canvas, and with it where the
    /// parents in depth before it hold what they hold.
    pub(super) fn taken_by_parents(&self, clip: &Clip, at: Time) -> Taken {
        let canvas = (f64::from(self.width), f64::from(self.height));
        let parents = self.parents_of(clip);
        Taken::by(
            parents.map(|rig| rig.at(rig.clip.time_at(at), canvas)),
            canvas,
        )
    }

    /// How the parents of `clip` take it at sequence time `at` if it holds a rigid pose of its own,
    /// each in turn as one rigid thing ([`Rigid::by`]), in a world of `per` pixels to each of the
    /// canvas's and `height` of them to its height.
    pub(super) fn rigid_by_parents(
        &self,
        clip: &Clip,
        at: Time,
        per: (f64, f64),
        height: f64,
    ) -> Rigid {
        let canvas = (f64::from(self.width), f64::from(self.height));
        let parents = self.parents_of(clip);
        Rigid::by(
            parents.map(|rig| rig.at(rig.clip.time_at(at), canvas)),
            canvas,
            per,
            height,
        )
    }

    /// How the parents of `clip` have moved it across the canvas at sequence time `at`, in
    /// canvas pixels: all that a flat clip takes of them.
    pub(super) fn moved_by_parents(&self, clip: &Clip, at: Time) -> Affine {
        self.taken_by_parents(clip, at).moved
    }

    /// Topmost showing `gen=camera` clip at `at`, matching [`three_d::Scene`]'s camera selection.
    pub(super) fn active_camera(&self, at: Time) -> Option<&ClipPlan> {
        let mut active = None;
        for track in self.tracks.iter().filter(|track| track.shows) {
            for shown in &track.shown {
                if !shown.shows(at) {
                    continue;
                }
                if matches!(
                    &shown.plan.clip.content,
                    Content::Generator { fx, .. } if fx == "camera"
                ) {
                    active = Some(&shown.plan);
                }
            }
        }
        active
    }
}

impl Rig {
    /// Its numbers at its clip time `time`, on a `canvas`, as gauge-geom works out from them how
    /// it has moved what moves with it.
    ///
    /// A mesh that holds a rigid pose of its own (`geodesic=true`) is drawn where that pose is
    /// ([`three_d::mesh_pose`]): between its keys not where its numbers each come to on their
    /// own, and nowhere moved by a motion path or turned about an anchor off its middle. Its
    /// numbers here are the pose's, so that what moves with it moves as one thing with it as it
    /// is drawn: a pose turned by `rotate_x`, `rotate_y` and `rotation` in that order is the turn
    /// its children are taken by, about its middle.
    pub(super) fn at(&self, time: Time, canvas: (f64, f64)) -> Parent {
        let mut geometry = geometry_numbers(&self.clip, self.path.as_ref(), time);
        let mut depth = ["z", "rotate_x", "rotate_y"]
            .map(|name| number(&param(&self.clip, name).value_at(time)));
        match three_d::mesh_pose(&self.clip, time, canvas) {
            Some((pose, true)) => {
                let (tilt, pan, roll) = pose.rot.to_euler_yxz_deg();
                let [x, y, z] = pose.trans;
                geometry.at = Vec2::new(x / canvas.0, y / canvas.1);
                geometry.anchor = Vec2::ZERO;
                geometry.rotation = roll;
                depth = [z / canvas.1, tilt, pan];
            }
            // On a key and off them its pose is its own numbers, which no motion path moves and
            // which turn it about its middle, as it is drawn.
            Some((_, false)) => {
                let own = |name: &str| number(&param(&self.clip, name).value_at(time));
                geometry.at = Vec2::new(own("x"), own("y"));
                geometry.anchor = Vec2::ZERO;
                geometry.rotation = own("rotation");
            }
            None => {}
        }
        Parent {
            geometry,
            size: pixels(self.size),
            fit: self.fit,
            depth: self.in_depth.then_some(depth),
        }
    }
}

#[derive(Clone)]
pub(super) struct ClipPlan {
    pub(super) clip: Clip,
    pub(super) source: Source,
    /// The source's size in its own pixels.
    pub(super) size: (u32, u32),
    /// Fitted to the canvas, keeping its aspect, as media and nested
    /// sequences are.
    pub(super) fit: bool,
    /// Padded to the canvas with black, as the graph pads it.
    pub(super) letterboxed: bool,
    /// Its source's picture may be clear in places, as a generator's is and media with alpha.
    pub(super) alpha: bool,
    /// A frame showing it alone is its media's picture as decoded.
    pub(super) plain: bool,
    /// Any of the properties that place it animate.
    pub(super) animated: bool,
    /// Placed in depth, seen by the sequence's camera.
    pub(super) three_d: bool,
    /// A model films it (`filmed=true`): where its sequence is drawn as a clip of another, it
    /// leaves its place clear.
    pub(super) filmed: bool,
    /// The most of its size it is ever shown at, when under 1: its frames
    /// are decoded at that size.
    pub(super) shown: f64,
    pub(super) blend: Blend,
    pub(super) effects: Vec<Effect>,
    pub(super) path: Option<MotionPath>,
    /// A number for everything about the clip that does not change over time, wherever it starts.
    /// `None` when it draws on something the document does not hold: another track, a sound, a file.
    pub(super) digest: Option<u64>,
    /// Its effects read the sequence's time or name, as a burn-in does.
    pub(super) reads_sequence_time: bool,
}

#[derive(Clone)]
pub(super) enum Source {
    Media {
        picture: usize,
    },
    Nested {
        sequence: usize,
        /// How the clip's own time maps onto the nested sequence's.
        map: TimeMap<'static>,
        /// The one track of it to show.
        angle: Option<Id>,
    },
    Solid(Rgba),
    Title(TitlePlan),
    /// A sound track drawn.
    Sound(SoundShow),
    /// A generator a crate draws (`crate::domains`).
    Drawn(&'static dyn PictureSource),
    Adjustment,
    /// A null: it draws nothing, and other clips move with it.
    Nothing,
    /// A mesh: it has no picture of its own, and is drawn in depth from its triangles
    /// (`three_d::mesh`).
    Mesh,
}

/// A parsed rich-text style span on a `title@1` clip.
#[derive(Clone, Debug)]
pub(super) struct TitleSpan {
    /// UTF-8 byte range in `TitlePlan::text`.
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) font: Option<String>,
    pub(super) style: Option<String>,
    /// Absolute size in frame heights (overrides `TitlePlan::size` when set).
    pub(super) size: Option<f64>,
    /// Relative size multiplier applied to `TitlePlan::size` when `size` is unset.
    pub(super) scale: Option<f64>,
    pub(super) color: Option<Rgba>,
    pub(super) tracking: Option<f32>,
    pub(super) baseline_shift: Option<f32>,
    pub(super) underline: Option<bool>,
    pub(super) caps: Option<text::Caps>,
    pub(super) faux_bold: Option<bool>,
    pub(super) faux_italic: Option<bool>,
}

#[derive(Clone)]
pub(super) struct TitlePlan {
    pub(super) text: String,
    pub(super) font: String,
    /// The face of `font`, from `style` and `weight` ([`gauge_model::title_face`]).
    pub(super) style: String,
    /// In frame heights.
    pub(super) size: f64,
    pub(super) color: Rgba,
    /// An edge around its letters, and how far it reaches past them, in frame heights.
    pub(super) outline: Option<(Rgba, f64)>,
    pub(super) justify: Justify,
    /// Where a variable font's axes are set, by tag, as they are given.
    pub(super) axes: Vec<([u8; 4], Param)>,
    /// The font's OpenType features it turns on or off, as `features` names them.
    pub(super) features: Vec<([u8; 4], u32)>,
    /// Optional rich style spans (`spans=` JSON array) rendered via `gauge_text::layout_rich`.
    pub(super) spans: Vec<TitleSpan>,
    /// How it comes in, when it does.
    pub(super) reveal: Option<Box<Reveals>>,
}

/// A title's reveal, as its parameters say.
#[derive(Clone)]
pub(super) struct Reveals {
    pub(super) reveal: Param,
    pub(super) by_word: bool,
    pub(super) soft: Param,
    /// Across and down, in frame heights.
    pub(super) from: [Param; 2],
    pub(super) scale: Param,
    /// In degrees.
    pub(super) rotation: Param,
    pub(super) opacity: Param,
}

impl TrackPlan {
    /// Whether it is drawn: as it says, unless a clip holding its sequence names one track, which
    /// is drawn even when hidden, as the angles of a multicam sequence may be.
    pub(super) fn drawn(&self, angle: Option<&Id>) -> bool {
        match angle {
            Some(angle) => self.id == *angle,
            None => self.shows,
        }
    }

    /// Whether it puts nothing on the canvas at `at`: no clip but those that draw
    /// nothing.
    pub(super) fn idle(&self, at: Time) -> bool {
        self.shown
            .iter()
            .filter(|shown| shown.shows(at))
            .all(|shown| matches!(shown.plan.source, Source::Nothing))
    }

    /// The transition mixing its clip `index` at `at`.
    pub(super) fn pair_at(&self, index: usize, at: Time) -> Option<&Pair> {
        self.pairs.iter().find(|pair| {
            pair.start <= at && at < pair.end && (pair.from == index || pair.to == index)
        })
    }

    /// Whether it shows a clip in depth at `at`: a flat clip's or an adjustment's track does
    /// not, and is a flat layer among the tracks.
    pub(super) fn in_depth(&self, at: Time) -> bool {
        self.shown
            .iter()
            .any(|shown| shown.shows(at) && shown.plan.three_d)
    }

    /// The one clip in depth it shows at `at`, drawing a picture of its own: not in a transition,
    /// whose mixes are of whole pictures, which cannot be cut.
    pub(super) fn lone_in_depth(&self, at: Time) -> Option<&Shown> {
        let mut showing = self
            .shown
            .iter()
            .enumerate()
            .filter(|(_, shown)| shown.shows(at));
        let (index, shown) = showing.next()?;
        let mixed = self.pair_at(index, at).is_some();
        let drawn = !matches!(shown.plan.source, Source::Nothing | Source::Adjustment);
        (showing.next().is_none() && shown.plan.three_d && drawn && !mixed).then_some(shown)
    }
}

impl Shown {
    pub(super) fn shows(&self, at: Time) -> bool {
        self.from <= at && at < self.to
    }
}

/// Leave out of `sequence` every clip that draws and that no model films, so that only those
/// one films (`filmed=true`) are drawn, as [`gauge_model::Sequence::only_filmed`] has it: its
/// cameras, its lights, and what its clips move with draw nothing, and stay, and so does a
/// clip on a hidden track, which draws nothing itself and is there for the light or the
/// effect that reads it. Refused where it has no clip that draws which a model films.
pub(super) fn only_filmed(sequence: &mut SequencePlan, id: &Id) -> Result<()> {
    let mut any = false;
    for shown in sequence
        .tracks
        .iter_mut()
        .filter(|track| track.shows)
        .flat_map(|track| &mut track.shown)
    {
        if matches!(shown.plan.source, Source::Nothing) {
            continue;
        }
        if shown.plan.filmed {
            any = true;
        } else {
            // It shows at no time, and is in its place for the transitions that name it.
            shown.to = shown.from;
        }
    }
    if any {
        Ok(())
    } else {
        Err(ComposeError::Invalid(format!(
            "only the clips a model films are to be drawn, and sequence `{id}` has none: a clip says so with `filmed=true`"
        )))
    }
}

impl CaptionPlan {
    pub(super) fn shows(&self, at: Time) -> bool {
        self.from <= at && at < self.to
    }
}
