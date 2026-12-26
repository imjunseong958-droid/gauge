//! A sequence drawn at a moment: its tracks laid one over another, those of clips in depth put far
//! to near and seen and lit as its camera and lights have them, clips that cross cut where they
//! meet, its transitions mixing two clips and its dips fading a color through, each clip laid down
//! as the pass drawn has it, and its captions burned in over all.

use super::*;

mod output_graph;
mod radiance;

/// What a sequence is being drawn at: when, how large, and, with clips in depth, how they are seen.
#[derive(Clone, Copy)]
pub(super) struct Moment<'a> {
    pub(super) at: Time,
    pub(super) scale: f64,
    pub(super) scene: Option<&'a three_d::Scene>,
    /// Whether a clip a model films (`filmed=true`) leaves its place clear: the sequence is
    /// drawn as a clip of another, where the take laid under that clip is to show.
    pub(super) clears: bool,
    /// Whether the scene's light alone is drawn ([`Drawing::scene_radiance_images`]): a mesh's effects
    /// beyond its surface, which grade its picture, are left out.
    pub(super) radiance: bool,
}

/// Whether a clip's picture is one the spare pictures hand out ([`spare`]), to be given back to
/// them: a clip of one color's, and a nested sequence's, which is its canvas. A title's or a
/// shape's is made new and written only where something is, the rest of it never paid for:
/// kept, it would be handed out in place of one that has been.
fn from_spare(source: &Source) -> bool {
    matches!(source, Source::Solid(_) | Source::Nested { .. })
}

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

/// Clips in depth to be drawn by the pixel ([`Drawing::crossing_run`]).
#[derive(Default)]
pub(super) struct Crossing<'p> {
    /// The clips of a run of tracks in depth, far to near as they stand.
    pub(super) run: Vec<&'p Shown>,
    /// The clips in depth under a flat layer the run is over that may be nearer than one of
    /// the run somewhere, and hide it there.
    pub(super) hides: Vec<&'p Shown>,
}

/// A step of laying a sequence's tracks down ([`Drawing::steps`]).
pub(super) struct Step<'p> {
    /// The track it starts at, among those laid.
    pub(super) first: usize,
    /// The clips in depth it draws by the pixel: none, and it is the one track.
    pub(super) crossing: Crossing<'p>,
    /// The tracks of the clips that hide those, where a picture is drawn, whose pixels may be
    /// partly one thing: the canvas without them is the canvas with these tracks left out.
    pub(super) hidden: Vec<usize>,
    /// The step the lowest of those tracks goes down at, which the canvas without them is
    /// drawn from, kept as it was before it. None where that track is under the first laid:
    /// then it is drawn from nothing.
    pub(super) kept_from: Option<usize>,
    /// True when the sequence's shared `SimEnv` layer went down in an earlier crossing step under
    /// a flat layer and therefore hides parts of this crossing run.
    pub(super) env_hides: bool,
}

impl<'p> Step<'p> {
    /// The tracks under it, those of the clips that hide its own left out.
    pub(super) fn under(&self, tracks: &[&'p TrackPlan]) -> Vec<&'p TrackPlan> {
        let under = tracks[..self.first].iter().enumerate();
        under
            .filter(|(index, _)| !self.hidden.contains(index))
            .map(|(_, track)| *track)
            .collect()
    }
}

/// Where a clip in depth stands, to tell whether it may be before another.
struct Stands {
    plane: three_d::Plane,
    crop: Rect,
    /// How far ahead the least and the most of it are.
    ahead: (f64, f64),
    mesh: bool,
}

impl Stands {
    /// Whether it is nowhere nearer than `other` as `scene` is seen: two flat clips by their
    /// planes ([`three_d::Plane::surely_behind`]), and a mesh, which has none, by the least of
    /// the one being no nearer than the most of the other.
    fn surely_behind(&self, other: &Stands, scene: &three_d::Scene) -> bool {
        if self.mesh || other.mesh {
            return self.ahead.0 >= other.ahead.1;
        }
        self.plane
            .surely_behind(self.crop, &other.plane, other.crop, scene)
    }
}

type NestedMemoKey = (usize, Pass, usize, i64, u64, Option<Id>);

struct CpuNestedMemo {
    depth: usize,
    entries: HashMap<NestedMemoKey, Arc<Image>>,
}

thread_local! {
    static CPU_NESTED_MEMO: RefCell<CpuNestedMemo> = RefCell::new(CpuNestedMemo {
        depth: 0,
        entries: HashMap::new(),
    });
}

struct CpuNestedMemoGuard;

impl CpuNestedMemoGuard {
    fn enter() -> Self {
        CPU_NESTED_MEMO.with(|memo| {
            memo.borrow_mut().depth += 1;
        });
        Self
    }
}

impl Drop for CpuNestedMemoGuard {
    fn drop(&mut self) {
        CPU_NESTED_MEMO.with(|memo| {
            let mut m = memo.borrow_mut();
            m.depth = m.depth.saturating_sub(1);
            if m.depth == 0 {
                m.entries.clear();
            }
        });
    }
}

/// Whether a clip in depth of `tracks` shows at `at`.
fn in_depth(tracks: &[&TrackPlan], at: Time) -> bool {
    let shows = |shown: &Shown| shown.shows(at) && shown.plan.three_d;
    tracks.iter().any(|track| track.shown.iter().any(shows))
}

impl Drawing {
    /// Sequence `index` at its time `at`, at `scale` of its canvas,
    /// transparent where nothing is.
    pub(super) fn draw(&self, index: usize, at: Time, scale: f64) -> Image {
        let _memo = CpuNestedMemoGuard::enter();
        self.draw_of(index, at, scale, None)
    }

    /// Evaluate a nested sequence with per-frame DAG memoization on the CPU thread, avoiding
    /// duplicate rasterization when one frame references the same `(sequence, time, scale, angle)`
    /// multiple times.
    pub(super) fn draw_nested_cached(
        &self,
        index: usize,
        at: Time,
        scale: f64,
        angle: Option<&Id>,
    ) -> Arc<Image> {
        let key: NestedMemoKey = (
            self as *const Drawing as usize,
            self.current_pass(),
            index,
            at.flicks(),
            scale.to_bits(),
            angle.cloned(),
        );
        if let Some(hit) = CPU_NESTED_MEMO.with(|memo| {
            let m = memo.borrow();
            (m.depth > 0)
                .then(|| m.entries.get(&key).cloned())
                .flatten()
        }) {
            return hit;
        }
        let drawn = Arc::new(self.draw_of(index, at, scale, angle));
        CPU_NESTED_MEMO.with(|memo| {
            let mut m = memo.borrow_mut();
            if m.depth > 0 {
                m.entries.insert(key, Arc::clone(&drawn));
            }
        });
        drawn
    }

    /// Render the sequence's Layer-1 `World::physics` [`SimEnvTimelineCache`] (meshes + fluid/MPM
    /// sparse volumes) at observer time `at` for the active [`Pass`] into a depth-bearing
    /// [`three_d::physics::env_cache::SimEnvRendered`] layer, returning `None` when the sequence
    /// declares no `World::physics`.
    pub(super) fn draw_sim_env_rendered(
        &self,
        plan: &SequencePlan,
        at: Time,
        size: (usize, usize),
        gpu: Option<&gauge_gpu::Gpu>,
        has_3d_tracks: bool,
    ) -> Option<three_d::physics::env_cache::SimEnvRendered> {
        let env_arc = plan.env_cache.as_ref()?;
        let world_at = plan
            .warp
            .as_ref()
            .map_or(at, |w| w.eval(at).max(Time::ZERO));
        let sample = {
            let mut cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.sample_frame_for_plan(plan, at, world_at)?
        };
        let cam = three_d::physics::env_cache::resolve_env_camera(
            plan,
            &sample,
            at,
            self.step,
            size,
            has_3d_tracks,
        );
        let draw_sky = self.current_pass() == Pass::Picture;
        let id_color = |id: &Id| {
            let [r, g, b, _] = self.id_color(id);
            [r, g, b]
        };
        Some(three_d::world_scene::render_world_view_rendered(
            three_d::world_scene::WorldView {
                plan,
                sample: &sample,
                cam,
                world_at,
                step: self.step,
                size,
                pass: self.current_pass(),
                gpu,
                draw_sky,
                pictures: &self.pictures,
                id_color: &id_color,
            },
        ))
    }

    /// [`Drawing::draw`], of the one track `angle` when it names one.
    pub(super) fn draw_of(&self, index: usize, at: Time, scale: f64, angle: Option<&Id>) -> Image {
        let plan = &self.sequences[index];
        let (w, h) = output_size(plan.width, plan.height, scale);
        if angle.is_none()
            && plan.tracks.is_empty()
            && let Some(graph) = plan.output.as_ref()
        {
            return self.draw_output_graph(plan, graph, at, scale, (w, h));
        }
        let tracks = self.in_order(plan, at, scale, angle);
        let has_3d_tracks = tracks.iter().any(|track| track.in_depth(at));
        let (mut canvas, env_layer) =
            match self.draw_sim_env_rendered(plan, at, (w, h), None, has_3d_tracks) {
                Some(rendered) if has_3d_tracks => {
                    let bg = rendered.sky.clone().unwrap_or_else(|| spare::clear(w, h));
                    (bg, Some(rendered))
                }
                Some(rendered) => (rendered.into_flat_image(), None),
                None => (spare::clear(w, h), None),
            };
        // Lit by the whole scene, whatever of it is drawn.
        let scene = in_depth(&tracks, at).then(|| self.scene(plan, &tracks, at, scale, (w, h), 0));
        let moment = Moment {
            at,
            scale,
            scene: scene.as_ref(),
            // The program's sequence is the first, and every other is a clip of another.
            clears: index != 0,
            radiance: false,
        };
        self.lay_tracks(&mut canvas, plan, &tracks, 0, &moment, env_layer.as_ref());
        let pass = self.current_pass();
        if pass == Pass::Picture
            && let Some(camera) = plan.active_camera(at)
            && !camera.effects.is_empty()
        {
            let mask = kernel::required_inputs(&camera.effects);
            let depth_aov = mask
                .contains(gauge_kernel::program::InputMask::DEPTH)
                .then(|| self.with_pass(Pass::Depth, || self.draw_of(index, at, scale, angle)));
            let normal_aov = mask
                .contains(gauge_kernel::program::InputMask::NORMAL)
                .then(|| self.with_pass(Pass::Normals, || self.draw_of(index, at, scale, angle)));
            let velocity_aov = mask
                .contains(gauge_kernel::program::InputMask::VELOCITY)
                .then(|| {
                    let mut motion =
                        self.with_pass(Pass::Motion, || self.draw_of(index, at, scale, angle));
                    output::whole_or_nothing(&mut motion);
                    motion
                });
            let ids_aov = mask
                .contains(gauge_kernel::program::InputMask::IDS)
                .then(|| self.with_pass(Pass::Ids, || self.draw_of(index, at, scale, angle)));
            self.camera_effects_cpu(
                &mut canvas,
                plan,
                camera,
                at,
                scale,
                (
                    depth_aov.as_ref(),
                    normal_aov.as_ref(),
                    velocity_aov.as_ref(),
                    ids_aov.as_ref(),
                ),
            );
        }
        if pass == Pass::Picture
            && angle.is_none()
            && let Some(graph) = plan.output.as_ref()
        {
            self.apply_output_graph_post(&mut canvas, plan, graph, at, scale);
        }
        if self.captions && pass == Pass::Picture {
            for caption in plan.captions.iter().filter(|caption| caption.shows(at)) {
                let text_size = caption_size(plan, scale);
                let text = caption_text(caption, text_size);
                text::draw(&mut canvas, &text, [w as f32 / 2.0, h as f32 * 0.95], 1.0);
            }
        }
        canvas
    }

    /// `tracks` from `tracks[from]` up over `canvas`, which has those under it: one by one, but
    /// for the clips in depth that are drawn by the pixel together ([`Self::crossing_run`]).
    ///
    /// Clips that hide those of such a run have gone down under a flat layer already, and where
    /// one of them lets any of the run show through it ([`three_d::seen_through`]) the run needs
    /// the canvas as it would be without them ([`three_d::composite_by_depth`]): the canvas as
    /// it was under the lowest of them, kept from then, with the tracks from there up to the
    /// run laid again without theirs. They are left out of nothing else: the scene's light
    /// still has their shadows. A run whose clips are seen through none is drawn with no such
    /// canvas, as it always was.
    fn lay_tracks(
        &self,
        canvas: &mut Image,
        plan: &SequencePlan,
        tracks: &[&TrackPlan],
        from: usize,
        moment: &Moment,
        env_layer: Option<&three_d::physics::env_cache::SimEnvRendered>,
    ) {
        let steps = self.steps(plan, tracks, from, moment, env_layer.is_some());
        // Whether a step after `after` wants the canvas as it was before step `kept`.
        let wanted = |kept: usize, after: usize| {
            steps[after + 1..]
                .iter()
                .any(|step| step.kept_from == Some(kept))
        };
        let mut kept: Vec<Option<Image>> = steps.iter().map(|_| None).collect();
        let size = (canvas.w, canvas.h);
        let mut env_laid = false;
        for (index, step) in steps.iter().enumerate() {
            if wanted(index, index) {
                kept[index] = Some(canvas.clone());
            }
            if step.crossing.run.is_empty() {
                let track = tracks[step.first];
                if let Some(env) = env_layer
                    && track.in_depth(moment.at)
                {
                    self.track_with_env(canvas, plan, track, moment, env, &mut env_laid);
                } else {
                    self.track(canvas, plan, track, moment);
                }
                continue;
            }
            let mut without = || {
                let under = step.under(tracks);
                let (mut canvas, from) = match step.kept_from {
                    Some(from) => {
                        // The last to want it has it, and any before that one a copy of it.
                        let canvas = match wanted(from, index) {
                            true => kept[from].clone(),
                            false => kept[from].take(),
                        };
                        (canvas?, steps[from].first)
                    }
                    None => (spare::clear(size.0, size.1), 0),
                };
                self.lay_tracks(&mut canvas, plan, &under, from, moment, None);
                Some(canvas)
            };
            let without: Option<&mut dyn FnMut() -> Option<Image>> =
                match step.hidden.is_empty() && !step.env_hides {
                    true => None,
                    false => Some(&mut without),
                };
            self.crossing(
                canvas,
                plan,
                &step.crossing,
                moment,
                without,
                env_layer.map(|env| (env, env_laid)),
            );
            if env_layer.is_some() {
                env_laid = true;
            }
        }
        if from == 0
            && !env_laid
            && let Some(env) = env_layer
        {
            composite(canvas, &env.picture, 1.0, self.blend(Blend::Normal));
        }
        kept.into_iter().flatten().for_each(spare::keep);
    }

    /// What goes down at each step of laying `tracks` from `tracks[from]` up: a track, or the
    /// clips in depth of a run of them that are drawn by the pixel ([`Self::crossing_run`]).
    pub(super) fn steps<'p>(
        &self,
        plan: &'p SequencePlan,
        tracks: &[&'p TrackPlan],
        from: usize,
        moment: &Moment,
        has_env: bool,
    ) -> Vec<Step<'p>> {
        // Only a picture has pixels that are partly one thing: a pass says one thing of each.
        let held_out = self.current_pass() == Pass::Picture && !self.is_hard();
        let mut firsts: Vec<usize> = Vec::new();
        let mut steps = Vec::new();
        let mut next = from;
        let mut env_step: Option<usize> = None;
        while next < tracks.len() {
            let crossing = self.crossing_run(plan, tracks, next, moment, has_env);
            let hides = crossing.hides.iter().filter(|_| held_out);
            let hidden: Vec<usize> = hides
                .filter_map(|hides| {
                    tracks.iter().position(|track| {
                        track
                            .lone_in_depth(moment.at)
                            .is_some_and(|shown| std::ptr::eq(shown, *hides))
                    })
                })
                .collect();
            let env_hides = has_env && held_out && env_step.is_some() && !crossing.run.is_empty();
            let mut kept_from = hidden
                .iter()
                .min()
                .and_then(|lowest| firsts.iter().rposition(|first| first <= lowest));
            if env_hides && let Some(es) = env_step {
                kept_from = Some(kept_from.map_or(es, |kf| kf.min(es)));
            }
            if has_env && env_step.is_none() && !crossing.run.is_empty() {
                env_step = Some(steps.len());
            }
            firsts.push(next);
            let first = next;
            next += crossing.run.len().max(1);
            steps.push(Step {
                first,
                crossing,
                hidden,
                kept_from,
                env_hides,
            });
        }
        steps
    }

    /// The tracks to draw, with adjacent ones showing clips in depth put far to near. Adjacent
    /// among those that put something on the canvas at `at`: a track of a camera, a light, a
    /// null, or a signal, and one with no clip then, is left out, so that the clips in depth
    /// under it and over it are one run, sorted and cut where they cross as if it were not
    /// there. A camera sees the whole sequence from whichever track it is on, and where it is
    /// put should not change what is before what.
    pub(super) fn in_order<'p>(
        &self,
        plan: &'p SequencePlan,
        at: Time,
        scale: f64,
        angle: Option<&Id>,
    ) -> Vec<&'p TrackPlan> {
        let mut tracks: Vec<&TrackPlan> = plan
            .tracks
            .iter()
            .filter(|track| track.drawn(angle) && !track.idle(at))
            .collect();
        fn in_depth(track: &TrackPlan, at: Time) -> Option<&ClipPlan> {
            track
                .shown
                .iter()
                .find(|shown| shown.shows(at) && shown.plan.three_d)
                .map(|shown| &shown.plan)
        }
        if !tracks.iter().any(|track| in_depth(track, at).is_some()) {
            return tracks;
        }
        let size = output_size(plan.width, plan.height, scale);
        let scene = three_d::Scene::at(plan, at, size);
        let depth = |track: &TrackPlan| {
            in_depth(track, at)
                .map(|clip| scene.depth(clip, &plan.placement(clip, at).scaled(scale)))
        };
        let mut start = 0;
        while start < tracks.len() {
            if depth(tracks[start]).is_none() {
                start += 1;
                continue;
            }
            let mut end = start + 1;
            while end < tracks.len() && depth(tracks[end]).is_some() {
                end += 1;
            }
            // Stable, so that clips at one depth stack as their tracks do.
            tracks[start..end].sort_by(|a, b| {
                let (a, b) = (depth(a).unwrap_or(0.0), depth(b).unwrap_or(0.0));
                b.total_cmp(&a)
            });
            start = end;
        }
        tracks
    }

    /// How the clips in depth of `tracks` are seen and lit at `at`, with their pictures when a light
    /// casts shadows, and only then, since it takes every one of them at once. Light by way of other
    /// surfaces is gathered by `paths` paths a place, by probes where that is 0.
    pub(super) fn scene(
        &self,
        plan: &SequencePlan,
        tracks: &[&TrackPlan],
        at: Time,
        scale: f64,
        size: (usize, usize),
        paths: u32,
    ) -> three_d::Scene {
        let mut scene = three_d::Scene::at(plan, at, size);
        if self.current_pass() != Pass::Picture {
            return scene.bare();
        }
        if scene.casts_shadows() {
            let casters = self.casters(plan, tracks, at, scale, size, &scene);
            scene.casters = casters;
            // A mesh stands in a light's way by its triangles.
            let standing = self.standing(plan, tracks, at, scale, &scene);
            scene.standing = three_d::mesh::InTheWay::of(standing);
        }
        for wanted in scene.environments() {
            let picture = plan
                .tracks
                .iter()
                .find(|track| track.id.as_str() == wanted)
                .and_then(|track| track.shown.iter().find(|shown| shown.shows(at)))
                .and_then(|shown| self.ready(plan, shown, at, scale, size, None));
            if let Some(ready) = picture {
                scene.light_from(&wanted, &ready.picture);
            }
        }
        if scene.indirect.amount > 0.0 {
            scene.indirect.paths = paths;
            let meshes = tracks
                .iter()
                .flat_map(|track| &track.shown)
                .filter(|shown| shown.shows(at) && matches!(shown.plan.source, Source::Mesh))
                .map(|shown| (&shown.plan, plan.placement(&shown.plan, at).scaled(scale)))
                .filter(|(clip, placement)| {
                    number(&param(&clip.clip, "opacity").value_at(placement.time())) >= 0.5
                });
            scene.indirect.bounce = three_d::mesh::indirect::Bounce::of(&scene, meshes, size);
        }
        scene
    }

    /// The clips in depth of `tracks` that show at `at` with a picture of their own, as the lights
    /// of `scene` cast their shadows: each through its depth, on a canvas of `size`.
    fn casters(
        &self,
        plan: &SequencePlan,
        tracks: &[&TrackPlan],
        at: Time,
        scale: f64,
        size: (usize, usize),
        scene: &three_d::Scene,
    ) -> Vec<three_d::Caster> {
        tracks
            .iter()
            .flat_map(|track| {
                // If a transition pair is active on this track at `at`, weight the
                // outgoing caster by `(1 - p)` and the incoming caster by `p` so shadows fade
                // smoothly across cuts instead of casting dual full-opacity phantom shadows.
                let active_pair = track
                    .pairs
                    .iter()
                    .find(|pair| at >= pair.start && at < pair.end);
                track
                    .shown
                    .iter()
                    .enumerate()
                    .filter_map(move |(idx, shown)| {
                        if !shown.shows(at)
                            || !shown.plan.three_d
                            || matches!(
                                shown.plan.source,
                                Source::Nothing | Source::Adjustment | Source::Mesh
                            )
                        {
                            return None;
                        }
                        let weight = if let Some(pair) = active_pair {
                            let p = progress(at, pair.start, pair.end) as f32;
                            if pair.from == pair.to {
                                if pair.from_nothing {
                                    p
                                } else {
                                    1.0 - p
                                }
                            } else if idx == pair.from {
                                1.0 - p
                            } else if idx == pair.to {
                                p
                            } else {
                                1.0
                            }
                        } else {
                            1.0
                        };
                        (weight > 1e-3).then_some((shown, weight))
                    })
            })
            .filter_map(|(shown, weight)| {
                let ready = self.ready(plan, shown, at, scale, size, Some(scene))?;
                let opacity = ready.opacity * weight;
                if opacity <= 1e-3 {
                    return None;
                }
                let time = ready.placement.time();
                let caster = three_d::Caster::new(
                    scene,
                    &shown.plan,
                    ready.picture,
                    (&ready.placement, ready.crop),
                    opacity,
                );
                let height = size.1 as f64;
                let depth = three_d::depth_of(&shown.plan, time, height);
                let bevel = three_d::bevel_of(&shown.plan, time, height);
                let round = three_d::bevel_is_round(&shown.plan);
                Some(caster.through_its_depth(depth, (bevel, round), scene.is_wide()))
            })
            .flatten()
            .collect()
    }

    /// The meshes of `tracks` that show at `at`, as they stand in the way of the lights of `scene`.
    fn standing(
        &self,
        plan: &SequencePlan,
        tracks: &[&TrackPlan],
        at: Time,
        scale: f64,
        scene: &three_d::Scene,
    ) -> Vec<three_d::mesh::Standing> {
        tracks
            .iter()
            .flat_map(|track| &track.shown)
            .filter(|shown| shown.shows(at) && matches!(shown.plan.source, Source::Mesh))
            .filter_map(|shown| {
                let placement = plan.placement(&shown.plan, at).scaled(scale);
                let opacity = param(&shown.plan.clip, "opacity").value_at(placement.time());
                let opacity = number(&opacity) as f32;
                (opacity > 0.0)
                    .then(|| three_d::mesh::Standing::of(scene, &shown.plan, &placement, opacity))
            })
            .collect()
    }

    /// The clips of the run of tracks in depth that starts at `tracks[next]`, far to near as they
    /// stand, if they are to be drawn by the pixel, with the clips that hide them: none, and they
    /// draw one by one as ever, unless two of them cross or a clip hides one of them.
    ///
    /// A clip hides those of a run when it is a clip in depth of a track under a flat layer the
    /// run is over, and may be nearer than one of them somewhere. All the clips in depth of a
    /// sequence are one scene, in which the nearer is before the farther whichever tracks they are
    /// on, and a flat layer between them is in its place among the tracks without parting them.
    /// So the clip, which went down under the flat layer, is still before the run's clips where it
    /// is the nearer, and they are drawn by as much less there ([`three_d::composite_by_depth`]).
    /// One that is nowhere the nearer hides nothing: the run goes down over it as ever.
    pub(super) fn crossing_run<'p>(
        &self,
        plan: &'p SequencePlan,
        tracks: &[&'p TrackPlan],
        next: usize,
        moment: &Moment,
        has_env: bool,
    ) -> Crossing<'p> {
        let Moment {
            at, scale, scene, ..
        } = *moment;
        let none = Crossing::default();
        let Some(scene) = scene else {
            return none;
        };
        let run: Vec<&Shown> = tracks[next..]
            .iter()
            .map_while(|track| track.lone_in_depth(at))
            .collect();
        // The clips in depth under the last flat layer the run is over.
        let under: Vec<&Shown> = match tracks[..next].iter().rposition(|track| !track.in_depth(at))
        {
            Some(flat) if !run.is_empty() => tracks[..flat]
                .iter()
                .filter_map(|track| track.lone_in_depth(at))
                .collect(),
            _ => Vec::new(),
        };
        if run.is_empty() || (!has_env && run.len() < 2 && under.is_empty()) {
            return none;
        }
        // How far ahead each is matters only where one may hide another.
        let ahead = !under.is_empty();
        let stands = |shown: &&Shown| self.stands(plan, &shown.plan, at, scale, scene, ahead);
        let planes: Vec<Stands> = run.iter().map(stands).collect();
        let hides: Vec<&Shown> = under
            .into_iter()
            .filter(|shown| {
                let under = stands(shown);
                planes.iter().any(|over| !under.surely_behind(over, scene))
            })
            .collect();
        // Two that cross are cut where they meet. Two that do not are one way round all over, but
        // not always the way their middles have them: then they too are drawn by the pixel, so
        // that a floor is not drawn over what stands on it for having its middle the nearer.
        // A mesh has no one plane to be before or behind, so what stands with one is drawn by
        // the pixel too. When `SimEnv` is active, any 3D run depth-composites against it.
        let meshes = run
            .iter()
            .any(|shown| matches!(shown.plan.source, Source::Mesh));
        let crosses = has_env
            || !hides.is_empty()
            || run.len() >= 2
                && (meshes
                    || planes.iter().enumerate().any(|(index, stands)| {
                        let (plane, crop) = (&stands.plane, stands.crop);
                        planes[index + 1..].iter().any(|other| {
                            plane.crosses(crop, &other.plane, other.crop)
                                || !plane.surely_behind(crop, &other.plane, other.crop, scene)
                        })
                    }));
        if crosses {
            Crossing { run, hides }
        } else {
            none
        }
    }

    /// Where a clip in depth stands at `at`, as `scene` sees it: its plane and what of its picture
    /// is on it ([`Self::plane_in_run`]), and, of a clip that may hide another or be hidden,
    /// how far ahead the least and the most of it are, which for a mesh are those of its corners.
    fn stands(
        &self,
        plan: &SequencePlan,
        clip: &ClipPlan,
        at: Time,
        scale: f64,
        scene: &three_d::Scene,
        ahead: bool,
    ) -> Stands {
        let (plane, crop) = self.plane_in_run(plan, clip, at, scale, scene);
        let mesh = matches!(clip.source, Source::Mesh);
        let ahead = match (ahead, mesh) {
            (false, _) => (f64::NEG_INFINITY, f64::INFINITY),
            (true, true) => {
                let placement = plan.placement(clip, at).scaled(scale);
                let points = three_d::mesh::in_the_world(scene, clip, &placement).points;
                three_d::ahead_of(scene, points.into_iter())
            }
            (true, false) => plane.ahead(crop, scene),
        };
        Stands {
            plane,
            crop,
            ahead,
            mesh,
        }
    }

    /// The plane a clip of a run in depth is on at `at`, as `scene` sees it, and what of its picture
    /// is on it, in its own pixels: as far as its picture reaches, for a generator that reaches past
    /// its frame, and what its crop leaves.
    fn plane_in_run(
        &self,
        plan: &SequencePlan,
        clip: &ClipPlan,
        at: Time,
        scale: f64,
        scene: &three_d::Scene,
    ) -> (three_d::Plane, Rect) {
        let placement = plan.placement(clip, at).scaled(scale);
        let time = placement.time();
        let (w, h) = (f64::from(clip.size.0), f64::from(clip.size.1));
        let frame = Rect::new(0.0, 0.0, w, h);
        // As far as its picture reaches, for a generator that reaches past its frame.
        let crop = match self.reach(plan, clip, at, scale, Some(scene)) {
            Some(Reach { beyond: (x, y), .. }) => {
                let whole = Rect::new(-x, -y, w + 2.0 * x, h + 2.0 * y);
                crop_past(clip, time, frame, whole).unwrap_or(whole)
            }
            None => {
                let size = (clip.size.0 as usize, clip.size.1 as usize);
                crop_rect(clip, time, (w, h), 1.0, size).unwrap_or(frame)
            }
        };
        (three_d::Plane::of(scene, clip, (w, h), &placement), crop)
    }

    /// Clips in depth that cross, each cut where it meets another, over `canvas`. `without`
    /// draws the canvas as it would be without the clips that hide them, and is asked for it
    /// only where one of those lets any of them show through it ([`three_d::seen_through`]).
    pub(super) fn crossing(
        &self,
        canvas: &mut Image,
        sequence: &SequencePlan,
        crossing: &Crossing,
        moment: &Moment,
        without: Option<&mut dyn FnMut() -> Option<Image>>,
        env_layer: Option<(&three_d::physics::env_cache::SimEnvRendered, bool)>,
    ) {
        if moment.scene.is_none() {
            return;
        }
        let size = (canvas.w, canvas.h);
        // Those that hide first, so that a clip of the run at the depth of one is over it, as
        // its track is.
        let mut layers: Vec<three_d::Layer> = Vec::with_capacity(
            crossing.hides.len() + crossing.run.len() + usize::from(env_layer.is_some()),
        );
        if let Some((env, true)) = env_layer {
            layers.push(env.to_layer(self.blend(Blend::Normal), true));
        }
        let hides = crossing.hides.iter().map(|shown| (shown, true));
        for (shown, hides) in hides {
            if let Some(mut layer) = self.in_run(sequence, shown, moment, size) {
                layer.hides = hides;
                if self.is_hard() {
                    harden(
                        &mut layer.picture,
                        layer.opacity,
                        &[self.id_color(&shown.plan.clip.id)],
                    );
                    layer.opacity = 1.0;
                }
                layers.push(layer);
            }
        }
        if let Some((env, false)) = env_layer {
            layers.push(env.to_layer(self.blend(Blend::Normal), false));
        }
        for shown in &crossing.run {
            if let Some(mut layer) = self.in_run(sequence, shown, moment, size) {
                if self.is_hard() {
                    // Whole or not at all, and so too where two cross.
                    harden(
                        &mut layer.picture,
                        layer.opacity,
                        &[self.id_color(&shown.plan.clip.id)],
                    );
                    layer.opacity = 1.0;
                }
                layer.clears = moment.clears && shown.plan.filmed;
                layers.push(layer);
            }
        }
        let without = without
            .filter(|_| three_d::seen_through(&layers, size))
            .and_then(|without| without());
        three_d::composite_by_depth(canvas, &layers, self.is_hard(), without.as_ref());
        if let Some(without) = without {
            spare::keep(without);
        }
        // A picture written all over is worth keeping. A mesh's is written only where the mesh
        // is, and the rest of it has never been paid for: kept, it would be handed out in place
        // of one that has.
        for layer in layers {
            if layer.within == three_d::Within::all(size) {
                spare::keep(layer.picture);
            }
        }
    }

    /// A clip of a run that crosses, projected, and how far ahead it is at each pixel.
    pub(super) fn in_run(
        &self,
        sequence: &SequencePlan,
        shown: &Shown,
        moment: &Moment,
        size: (usize, usize),
    ) -> Option<three_d::Layer> {
        let Moment {
            at, scale, scene, ..
        } = *moment;
        let scene = scene?;
        if matches!(shown.plan.source, Source::Mesh) {
            return self.mesh(sequence, shown, moment, size);
        }
        let ready = self.ready(sequence, shown, at, scale, size, Some(scene))?;
        let (picture, depth) = three_d::project_with_depth(
            scene,
            &shown.plan,
            &ready.picture,
            (&ready.placement, ready.crop),
            size,
            self.shared_by(ready.share),
        );
        if from_spare(&shown.plan.source) {
            spare::keep_if_alone(ready.picture);
        }
        Some(three_d::Layer {
            picture,
            within: three_d::Within::all(size),
            depth,
            opacity: ready.opacity,
            blend: self.blend(shown.plan.blend),
            clears: false,
            hides: false,
        })
    }

    /// A track of `sequence` at `moment` over `canvas`.
    pub(super) fn track(
        &self,
        canvas: &mut Image,
        sequence: &SequencePlan,
        track: &TrackPlan,
        moment: &Moment,
    ) {
        let at = moment.at;
        for (index, shown) in track.shown.iter().enumerate() {
            if !shown.shows(at) {
                continue;
            }
            match track.pair_at(index, at) {
                // Drawn once, at the first of its clips that shows.
                Some(pair) if index == pair.from || !track.shown[pair.from].shows(at) => {
                    self.pair(canvas, sequence, track, pair, moment);
                }
                Some(_) => {}
                None => self.layer(canvas, sequence, shown, moment, shown.plan.blend),
            }
        }
    }

    /// Like [`Self::track`], but Z-tests 3D clips and 3D transition pairs pixel-by-pixel against
    /// an active [`three_d::physics::env_cache::SimEnvRendered`] depth layer.
    fn track_with_env(
        &self,
        canvas: &mut Image,
        sequence: &SequencePlan,
        track: &TrackPlan,
        moment: &Moment,
        env: &three_d::physics::env_cache::SimEnvRendered,
        env_laid: &mut bool,
    ) {
        let at = moment.at;
        for (index, shown) in track.shown.iter().enumerate() {
            if !shown.shows(at) {
                continue;
            }
            match track.pair_at(index, at) {
                Some(pair) if index == pair.from || !track.shown[pair.from].shows(at) => {
                    let (from, to) = (&track.shown[pair.from], &track.shown[pair.to]);
                    if from.plan.three_d || to.plan.three_d {
                        self.pair_in_depth(canvas, (sequence, track, pair), moment, env, env_laid);
                    } else {
                        self.pair(canvas, sequence, track, pair, moment);
                    }
                }
                Some(_) => {}
                None if shown.plan.three_d => {
                    if let Some(mut layer) =
                        self.in_run(sequence, shown, moment, (canvas.w, canvas.h))
                    {
                        if self.is_hard() {
                            harden(
                                &mut layer.picture,
                                layer.opacity,
                                &[self.id_color(&shown.plan.clip.id)],
                            );
                            layer.opacity = 1.0;
                        }
                        layer.clears = moment.clears && shown.plan.filmed;
                        let layers = [env.to_layer(self.blend(Blend::Normal), *env_laid), layer];
                        three_d::composite_by_depth(canvas, &layers, self.is_hard(), None);
                        *env_laid = true;
                    }
                }
                None => self.layer(canvas, sequence, shown, moment, shown.plan.blend),
            }
        }
    }

    /// Composite a 3D transition pair pixel-by-pixel against `env` using each side's projected
    /// depth buffer so clips behind `SimEnv` stay occluded throughout cuts and dissolves.
    fn pair_in_depth(
        &self,
        canvas: &mut Image,
        (sequence, track, pair): (&SequencePlan, &TrackPlan, &Pair),
        moment: &Moment,
        env: &three_d::physics::env_cache::SimEnvRendered,
        env_laid: &mut bool,
    ) {
        let Moment { at, .. } = *moment;
        let (w, h) = (canvas.w, canvas.h);
        let n = w * h;
        let (from, to) = (&track.shown[pair.from], &track.shown[pair.to]);
        let clears = |shown: &Shown| moment.clears && shown.shows(at) && shown.plan.filmed;
        if clears(from) || clears(to) {
            if !*env_laid {
                composite(canvas, &env.picture, 1.0, self.blend(Blend::Normal));
                *env_laid = true;
            }
            self.pair(canvas, sequence, track, pair, moment);
            return;
        }
        let own = Moment {
            clears: false,
            ..*moment
        };
        let empty_d = three_d::physics::env_cache::ENV_DEPTH_EMPTY;
        let render_side = |shown: &Shown| -> (Image, Vec<f32>) {
            let mut picture = Image::new(w, h);
            let mut depth = vec![empty_d; n];
            if !shown.shows(at) {
                return (picture, depth);
            }
            if shown.plan.three_d
                && let Some(layer) = self.in_run(sequence, shown, &own, (w, h))
            {
                let op = layer.opacity;
                for y in layer.within.rows.clone() {
                    let row = y * w;
                    for x in layer.within.columns.clone() {
                        let i = row + x;
                        let b = 4 * i;
                        picture.px[b] = layer.picture.px[b] * op;
                        picture.px[b + 1] = layer.picture.px[b + 1] * op;
                        picture.px[b + 2] = layer.picture.px[b + 2] * op;
                        picture.px[b + 3] = layer.picture.px[b + 3] * op;
                        depth[i] = layer.depth[i];
                    }
                }
                return (picture, depth);
            }
            self.layer(&mut picture, sequence, shown, &own, Blend::Normal);
            (picture, depth)
        };
        let ((a, da), (b, db)) = match (pair.from == pair.to, pair.from_nothing) {
            (false, _) => (render_side(from), render_side(to)),
            (true, true) => ((Image::new(w, h), vec![empty_d; n]), render_side(to)),
            (true, false) => (render_side(from), (Image::new(w, h), vec![empty_d; n])),
        };
        let p = progress(at, pair.start, pair.end) as f32;
        let audio = kernel::sequence_audio_at(sequence, at);
        let third = kernel::transition_track(&pair.params)
            .and_then(|id| self.render_aux_track_cpu(sequence, id, at, moment.scale));
        let Some(mut mixed) =
            kernel::run_transition_cpu(&pair.params, (&a, &b, third.as_ref()), p, at, audio)
        else {
            return;
        };
        let mut mixed_depth = vec![empty_d; n];
        for i in 0..n {
            let aa = a.px[4 * i + 3] * (1.0 - p);
            let ab = b.px[4 * i + 3] * p;
            let fa = da[i] < 1e28 && da[i].is_finite();
            let fb = db[i] < 1e28 && db[i].is_finite();
            mixed_depth[i] = match (fa, fb) {
                (true, true) if aa >= ab => da[i],
                (true, true) => db[i],
                (true, false) => da[i],
                (false, true) => db[i],
                (false, false) => empty_d,
            };
        }
        if self.is_hard() {
            let colors = [&from.plan.clip.id, &to.plan.clip.id].map(|id| self.id_color(id));
            harden(&mut mixed, 1.0, &colors);
        }
        let blend = match (from.shows(at), to.shows(at)) {
            (true, false) => from.plan.blend,
            (false, true) => to.plan.blend,
            _ if pair.from == pair.to => from.plan.blend,
            _ => Blend::Normal,
        };
        let mixed_layer = three_d::Layer {
            picture: mixed,
            within: three_d::Within::all((w, h)),
            depth: mixed_depth,
            opacity: 1.0,
            blend: self.blend(blend),
            clears: false,
            hides: false,
        };
        let layers = [
            env.to_layer(self.blend(Blend::Normal), *env_laid),
            mixed_layer,
        ];
        three_d::composite_by_depth(canvas, &layers, self.is_hard(), None);
        *env_laid = true;
    }

    /// Two clips mixed by a `kernel.transition` at sequence time `at`, over `canvas`.
    pub(super) fn pair(
        &self,
        canvas: &mut Image,
        sequence: &SequencePlan,
        track: &TrackPlan,
        pair: &Pair,
        moment: &Moment,
    ) {
        let Moment { at, .. } = *moment;
        let (w, h) = (canvas.w, canvas.h);
        let (from, to) = (&track.shown[pair.from], &track.shown[pair.to]);
        // Each side is its clip's own picture, which is what a transition mixes: what the two
        // leave clear is said of the mix.
        let own = Moment {
            clears: false,
            ..*moment
        };
        let side = |shown: &Shown| {
            let mut picture = Image::new(w, h);
            if shown.shows(at) {
                self.layer(&mut picture, sequence, shown, &own, Blend::Normal);
            }
            picture
        };
        let (a, b) = match (pair.from == pair.to, pair.from_nothing) {
            (false, _) => (side(from), side(to)),
            // One clip alone: it enters from nothing, or leaves into it.
            (true, true) => (Image::new(w, h), side(to)),
            (true, false) => (side(from), Image::new(w, h)),
        };
        let p = progress(at, pair.start, pair.end) as f32;
        let lay = |canvas: &mut Image, mut mixed: Image| {
            if self.is_hard() {
                // Each pixel is the one of the two clips it is the more of.
                let colors = [&from.plan.clip.id, &to.plan.clip.id].map(|id| self.id_color(id));
                lay_hard(canvas, &mut mixed, &colors);
                return;
            }
            // A fade from or to nothing keeps the one clip's blend mode;
            // between two they mix normally.
            let blend = match (from.shows(at), to.shows(at)) {
                (true, false) => from.plan.blend,
                (false, true) => to.plan.blend,
                _ if pair.from == pair.to => from.plan.blend,
                _ => Blend::Normal,
            };
            composite(canvas, &mixed, 1.0, self.blend(blend));
        };
        // Which side is a clip a model films, where such clips leave their place clear. One
        // clip that enters from nothing or leaves into it is all there is of its pair.
        let clears = |shown: &Shown| moment.clears && shown.shows(at) && shown.plan.filmed;
        let (a_clears, b_clears) = match pair.from == pair.to {
            true => (clears(from), clears(from)),
            false => (clears(from), clears(to)),
        };
        let audio = kernel::sequence_audio_at(sequence, at);
        let third = kernel::transition_track(&pair.params)
            .and_then(|id| self.render_aux_track_cpu(sequence, id, at, moment.scale));
        let pictures = (&a, &b, third.as_ref());
        let Some(mut mixed) = kernel::run_transition_cpu(&pair.params, pictures, p, at, audio)
        else {
            return;
        };
        match (a_clears, b_clears) {
            (false, false) => lay(canvas, mixed),
            (true, true) => clear_under(canvas, &mut mixed, self.is_hard()),
            (a_filmed, _) => {
                if self.is_hard() {
                    let colors = [&from.plan.clip.id, &to.plan.clip.id].map(|id| self.id_color(id));
                    let models = usize::from(!a_filmed);
                    lay_hard_or_clear(canvas, &mut mixed, &colors, models);
                } else {
                    let empty = Image::new(w, h);
                    let (cut_a, cut_b, keep_a, keep_b) = if a_filmed {
                        (&a, &empty, &empty, &b)
                    } else {
                        (&empty, &b, &a, &empty)
                    };
                    let mix = |a, b| {
                        let pictures = (a, b, third.as_ref());
                        kernel::run_transition_cpu(&pair.params, pictures, p, at, audio)
                    };
                    if let Some(mut cut) = mix(cut_a, cut_b) {
                        clear_under(canvas, &mut cut, false);
                    }
                    if let Some(keep) = mix(keep_a, keep_b) {
                        composite(canvas, &keep, 1.0, self.blend(Blend::Normal));
                    }
                }
            }
        }
    }

    /// Draw a shown clip over `canvas` at `moment` with `blend`. Drawn hard, it is drawn by itself
    /// and laid down whole where it covers half a pixel or more. One a model films, where
    /// `moment` has such clips leave their place clear, is drawn by itself too, and what it
    /// covers of `canvas` is made clear by as much.
    pub(super) fn layer(
        &self,
        canvas: &mut Image,
        sequence: &SequencePlan,
        shown: &Shown,
        moment: &Moment,
        blend: Blend,
    ) {
        // An adjustment has no picture to leave clear, whatever it says.
        let clears =
            moment.clears && shown.plan.filmed && !matches!(shown.plan.source, Source::Adjustment);
        if !self.is_hard() && !clears {
            self.lay(canvas, sequence, shown, moment, blend);
            return;
        }
        let mut alone = self.clear_picture(canvas.w, canvas.h);
        self.lay(&mut alone, sequence, shown, moment, Blend::Normal);
        if clears {
            clear_under(canvas, &mut alone, self.is_hard());
        } else {
            lay_hard(canvas, &mut alone, &[self.id_color(&shown.plan.clip.id)]);
        }
        self.keep_clear(alone);
    }

    /// [`Self::layer`], with the clip covering as much of each pixel as it does.
    pub(super) fn lay(
        &self,
        canvas: &mut Image,
        sequence: &SequencePlan,
        shown: &Shown,
        moment: &Moment,
        blend: Blend,
    ) {
        let Moment {
            at, scale, scene, ..
        } = *moment;
        let plan = &shown.plan;
        if matches!(plan.source, Source::Nothing) {
            return;
        }
        if matches!(plan.source, Source::Adjustment) {
            if self.current_pass() == Pass::Picture {
                self.adjust(canvas, sequence, plan, at, scale);
            }
            return;
        }
        let blend = self.blend(blend);
        let (w, h) = (canvas.w, canvas.h);
        if matches!(plan.source, Source::Mesh) {
            if let Some(mesh) = self.mesh(sequence, shown, moment, (w, h)) {
                three_d::composite_within(canvas, &mesh, blend);
            }
            return;
        }
        let Some(Ready {
            picture,
            placement,
            crop,
            opacity,
            share,
        }) = self.ready(sequence, shown, at, scale, (w, h), scene)
        else {
            return;
        };
        if let (true, Some(scene)) = (plan.three_d, scene) {
            let share = self.shared_by(share);
            let projected =
                three_d::project(scene, plan, &picture, (&placement, crop), (w, h), share);
            composite(canvas, &projected, opacity, blend);
            spare::keep(projected);
            if from_spare(&plan.source) {
                spare::keep_if_alone(picture);
            }
            return;
        }
        let to_output = placement.to_output;
        let whole = Rect::new(0.0, 0.0, picture.w as f64, picture.h as f64);
        // A picture that moves while its shutter is open is smeared over where it goes; a pass,
        // which says one thing of each pixel, is not.
        if self.current_pass() == Pass::Picture {
            let kept = crop.unwrap_or(whole);
            if let Some(places) = sequence.smeared(plan, &placement, scale, kept) {
                composite_smeared(canvas, &picture, &places, kept, opacity, blend);
                if from_spare(&plan.source) {
                    spare::keep_if_alone(picture);
                }
                return;
            }
        }
        match crop {
            None if (picture.w, picture.h) == (w, h) && identity(&to_output) => {
                composite(canvas, &picture, opacity, blend);
            }
            crop => {
                let crop = crop.unwrap_or(whole);
                if self.current_pass() == Pass::Picture {
                    composite_placed_ewa(canvas, &picture, &to_output, crop, opacity, blend);
                } else {
                    composite_placed(canvas, &picture, &to_output, crop, opacity, blend);
                }
            }
        }
        if from_spare(&plan.source) {
            spare::keep_if_alone(picture);
        }
    }

    /// A shown clip that is a mesh, as the scene of `moment` sees it on a canvas of `size`: its
    /// picture, lit, or as the pass drawn has it, and how far ahead it is at each pixel.
    pub(super) fn mesh(
        &self,
        sequence: &SequencePlan,
        shown: &Shown,
        moment: &Moment,
        size: (usize, usize),
    ) -> Option<three_d::Layer> {
        let Moment {
            at, scale, scene, ..
        } = *moment;
        let scene = scene?;
        let plan = &shown.plan;
        let clip = &plan.clip;
        let placement = sequence.placement(plan, at).scaled(scale);
        let time = placement.time();
        // Its picture is the one the camera sees of it, on the canvas: that is what
        // a mask cuts, and an effect is done to.
        let opacity = number(&param(clip, "opacity").value_at(time)) as f32;
        if opacity <= 0.0 {
            return None;
        }
        // What it is drawn as in the pass drawn: lit, in its color, by how near it is, by the
        // way it faces, or by how far it goes in a frame, which is read from where the scene a
        // frame on has it, and the clip is then.
        let next;
        let shade = match self.current_pass() {
            Pass::Picture => three_d::mesh::Shade::Lit(&clip.id),
            Pass::Ids => {
                let [r, g, b, _] = self.id_color(&clip.id);
                three_d::mesh::Shade::Flat([r, g, b])
            }
            Pass::Depth | Pass::Relative => three_d::mesh::Shade::Near,
            Pass::Normals => three_d::mesh::Shade::Facing,
            Pass::Clay => three_d::mesh::Shade::Clay,
            Pass::Cue => {
                let [r, g, b, _] = self.id_color(&clip.id);
                three_d::mesh::Shade::Cue([r, g, b])
            }
            Pass::Motion => {
                next = (
                    three_d::Scene::ahead(sequence, at, self.step, size),
                    sequence.placement(plan, at + self.step).scaled(scale),
                );
                three_d::mesh::Shade::Moving(
                    &next.0,
                    Some(&next.1),
                    size.1 as f64 * self.kept,
                    self.step.seconds(),
                )
            }
        };
        // The scene's light alone is the light leaving the surface, whole: no ink drawn around
        // it, no mask cutting it, no fade (`Self::scene_radiance_images`).
        let ink_opt = (self.current_pass() == Pass::Picture && !moment.radiance)
            .then(|| three_d::mesh::clip_ink(plan, time, size.1 as f64))
            .flatten();
        let vol_gpu = if self.accel != crate::Accel::Never {
            gauge_gpu::shared()
        } else {
            None
        };
        let (mut picture, depth, mut within) = if let Some(ink) = ink_opt {
            three_d::mesh::draw_with_ink(scene, plan, &placement, size, shade, ink, vol_gpu)
        } else {
            three_d::mesh::draw(scene, plan, &placement, size, shade, vol_gpu)
        };
        let frame = (f64::from(plan.size.0), f64::from(plan.size.1));
        let masks = mask::prepare(&clip.masks, frame, scale, time);
        if let Some(covered) = mask::coverage(&masks, picture.w, picture.h)
            && !moment.radiance
        {
            picture.mul_coverage(&covered);
        }
        // A pass says which clip a pixel is of and how near it is, which no effect changes.
        if self.current_pass() == Pass::Picture
            && !moment.radiance
            && kernel::has_non_surface_effects(&plan.effects)
        {
            let placed = Placed {
                sequence,
                at,
                scale,
            };
            self.effects(&mut picture, plan, time, &placed);
            // An effect may put something anywhere in it.
            within = three_d::Within::all(size);
        }
        let (opacity, blend) = match moment.radiance {
            true => (1.0, self.blend(Blend::Normal)),
            false => (opacity, self.blend(plan.blend)),
        };
        Some(three_d::Layer {
            picture,
            within,
            depth,
            opacity,
            blend,
            clears: false,
            hides: false,
        })
    }
}
