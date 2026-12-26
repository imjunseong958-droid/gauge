//! Deterministic Flicks-indexed [`SimEnvTimelineCache`] and Metric Y-Up visual/audio bridge
//! connecting Layer-1 [`gauge_model::World::physics`] (`SimEnv`) directly into `gauge-compose`'s
//! 3D render passes, volumetric raymarcher (`gauge-gpu::volume` + CPU DDA), visibility AOVs,
//! `WorldArena`, Modal Foley, and 4D acoustics.

use std::collections::BTreeMap;

use gauge_draw::{Blend, Image};
use gauge_geom::acoustics::{AcousticEmitter, AcousticListener, AcousticScene, AcousticTransfer};
use gauge_geom::lie::{Quat, Se3};
use gauge_geom::place::Camera;
use gauge_geom::vdb::SparseVolume;
use gauge_gpu::Gpu;
use gauge_model::time::FLICKS_PER_SECOND;
use gauge_model::world::SpatialFrame;
use gauge_model::{Time, TimeWarp};
use gauge_raster::volume::{
    raymarch_sparse_volume_cpu_with_depth_and_hooks, SparseVolumeView, VolumeRaymarchParams,
    VolumeShadeMode,
};
use gauge_world::backend::{MeshAovCamera, MeshAovSceneRequest};
use gauge_world::env::{EnvAction, EnvSpec, EnvStepResult, SceneMeshSoup, SimEnv};

use crate::draw::SequencePlan;
use crate::Pass;

/// Store a cloned [`SimEnv`] checkpoint every 30 simulation ticks so random scrubbing / reverse
/// playback restores exact deterministic physics state in $O(1)\text{--}O(30)$ ticks.
const CHECKPOINT_STRIDE: u64 = 30;
/// Maximum number of retained non-zero checkpoints (tick 0 is always retained).
const MAX_CHECKPOINTS: usize = 32;
/// Uncovered pixel depth sentinel matching `gauge-gpu`'s `by_depth.wgsl` (`NOT_THERE = 1e29`).
pub(in crate::draw) const ENV_DEPTH_EMPTY: f32 = 1e30;

/// Visual & physical snapshot extracted from [`SimEnvTimelineCache`] at a single optical frame tick.
#[derive(Clone, Debug)]
pub(in crate::draw) struct SimEnvFrameSample {
    pub soup: SceneMeshSoup,
    pub fluids: Vec<(SparseVolume, SparseVolume)>,
    pub mpm_densities: Vec<SparseVolume>,
    pub ground_y: f64,
    pub light_dir: [f64; 3],
    pub light_color: [f32; 3],
    pub ambient: [f32; 3],
    pub default_camera_pose: Se3,
    pub default_prev_camera_pose: Se3,
    pub default_fov_y_deg: f64,
    /// Current and previous metric world poses of named SimEnv rigid-body props.
    pub prop_poses: std::collections::HashMap<String, (Se3, Se3)>,
}

/// Lightweight camera + default directional/ambient lighting snapshot for `scene_at`/`camera_at`.
#[derive(Clone, Debug)]
pub(in crate::draw) struct SimEnvCameraLight {
    pub cam: MetricCam,
    pub light_dir: [f64; 3],
    pub light_color: [f32; 3],
    pub ambient: [f32; 3],
    pub camera_name: Option<String>,
}

/// Rendered `SimEnv` pass separated into sky background and depth-bearing foreground layer
/// (in compositor pixel depth units `d_px = d_m * h / metres_per_frame_height`).
pub(in crate::draw) struct SimEnvRendered {
    /// Sky gradient background for `Pass::Picture` (`None` on non-picture passes).
    pub sky: Option<Image>,
    /// Premultiplied foreground (SimEnv meshes, ground, Z-occluded fluid/MPM volumes); uncovered
    /// pixels have `alpha == 0.0`.
    pub picture: Image,
    /// Camera-forward depth in compositor pixel units (`ENV_DEPTH_EMPTY` on uncovered pixels).
    pub depth_px: Vec<f32>,
}

impl SimEnvRendered {
    /// Flatten `sky` + `picture` into one image when a sequence has no 3D tracks to Z-test against.
    pub(in crate::draw) fn into_flat_image(self) -> Image {
        let Some(mut sky) = self.sky else {
            return self.picture;
        };
        let n = (sky.w * sky.h).min(self.picture.w * self.picture.h);
        for i in 0..n {
            let base = 4 * i;
            let a = self.picture.px[base + 3].clamp(0.0, 1.0);
            if a <= 0.0 {
                continue;
            }
            let inv = 1.0 - a;
            sky.px[base] = self.picture.px[base] + sky.px[base] * inv;
            sky.px[base + 1] = self.picture.px[base + 1] + sky.px[base + 1] * inv;
            sky.px[base + 2] = self.picture.px[base + 2] + sky.px[base + 2] * inv;
            sky.px[base + 3] = (a + sky.px[base + 3] * inv).clamp(0.0, 1.0);
        }
        sky
    }

    /// Borrow this rendered `SimEnv` as a CPU [`super::super::Layer`] for `composite_by_depth`.
    pub(in crate::draw) fn to_layer(&self, blend: Blend, hides: bool) -> super::super::Layer {
        super::super::Layer {
            picture: self.picture.clone(),
            within: super::super::Within::all((self.picture.w, self.picture.h)),
            depth: self.depth_px.clone(),
            opacity: 1.0,
            blend,
            clears: false,
            hides,
        }
    }
}

/// GPU-resident depth-bearing `SimEnv` foreground layer for `gauge-gpu`'s `by_depth` pass.
pub(in crate::draw) struct GpuSimEnvLayer {
    pic: gauge_gpu::Picture,
    depth_px: Vec<f32>,
    laid: bool,
}

impl GpuSimEnvLayer {
    /// Upload `rendered` into a GPU canvas base and optional depth-tested foreground layer.
    pub(in crate::draw) fn upload(
        frame: &mut gauge_gpu::Frame<'static>,
        rendered: Option<SimEnvRendered>,
        depth_enabled: bool,
        (w, h): (u32, u32),
    ) -> (gauge_gpu::Picture, Option<Self>) {
        match rendered {
            Some(r) if depth_enabled => {
                let bg = match r.sky.as_ref() {
                    Some(s) => frame.image(s),
                    None => frame.clear(w, h),
                };
                let layer = Self {
                    pic: frame.image(&r.picture),
                    depth_px: r.depth_px,
                    laid: false,
                };
                (bg, Some(layer))
            }
            Some(r) => (frame.image(&r.into_flat_image()), None),
            None => (frame.clear(w, h), None),
        }
    }

    #[inline]
    pub(in crate::draw) fn is_hiding(&self) -> bool {
        self.laid
    }

    /// Lay this `SimEnv` layer into `layers` when its role (`as_hider`) matches `self.laid`.
    pub(in crate::draw) fn lay(
        &mut self,
        frame: &mut gauge_gpu::Frame<'static>,
        layers: &mut gauge_gpu::depth::Layers,
        w: u32,
        blend: Blend,
        as_hider: bool,
    ) {
        if self.laid != as_hider {
            return;
        }
        frame.lay_depths(layers, &self.depth_px, w);
        frame.lay(layers, &self.pic, 1.0, blend);
        self.laid = true;
    }

    pub(in crate::draw) fn release(self, frame: &mut gauge_gpu::Frame<'static>) {
        frame.release(self.pic);
    }
}

/// Deterministic checkpointed timeline cache over a [`SimEnv`] lowered from Layer-1
/// [`gauge_model::World::physics`].
///
/// Keyed by [`EnvSpec::content_digest`] and exact integer `step_flicks`, supporting:
/// - $O(1)$ sequential stepping along forward playback and interactive `step_next(action)` calls,
/// - $O(1)\text{--}O(30)$ tick restoration on random timeline scrubbing,
/// - single-instance Sheaf $H^0$ sharing across `CompiledWorldsheet`, `WorldRuntime`, visual
///   (`SceneMeshSoup` + fluid/MPM `SparseVolume`), `WorldArena`, Modal Foley, and 4D BVH acoustics.
pub(crate) struct SimEnvTimelineCache {
    digest: u64,
    step_flicks: i64,
    spec: EnvSpec,
    checkpoints: BTreeMap<u64, (SimEnv, Option<Se3>)>,
    lru_order: Vec<u64>,
    actions: BTreeMap<u64, EnvAction>,
    last: Option<(u64, SimEnv)>,
    prev_cam_pose: Option<Se3>,
    transfers: gauge_sim::SceneTransferSolver,
    mutation_epoch: u64,
}

impl SimEnvTimelineCache {
    /// Initialize a deterministic timeline cache at tick `0` from `spec` and `seed`.
    pub(in crate::draw) fn new(spec: EnvSpec, seed: u64) -> Result<Self, String> {
        let digest = spec.content_digest();
        let fps = if spec.fps.is_finite() && spec.fps > 0.0 {
            spec.fps
        } else {
            24.0
        };
        let fps_int = fps.round();
        let step_flicks =
            if (fps - fps_int).abs() < 1e-9 && fps_int >= 1.0 && fps_int <= u32::MAX as f64 {
                gauge_model::world::MultirateClockStrata::exact_flicks_per_step(fps_int as u32)
                    .unwrap_or_else(|| (FLICKS_PER_SECOND as f64 / fps).round().max(1.0) as i64)
            } else {
                (FLICKS_PER_SECOND as f64 / fps).round().max(1.0) as i64
            };
        let mut env = SimEnv::new(spec.clone()).map_err(|e| e.to_string())?;
        let _ = env.reset(seed, None).map_err(|e| e.to_string())?;
        let init_cam = env.resolved_camera_poses().first().copied();
        let mut checkpoints = BTreeMap::new();
        checkpoints.insert(0, (env.clone(), init_cam));
        Ok(Self {
            digest,
            step_flicks,
            spec,
            checkpoints,
            lru_order: Vec::new(),
            actions: BTreeMap::new(),
            last: Some((0, env)),
            prev_cam_pose: init_cam,
            transfers: gauge_sim::SceneTransferSolver::default(),
            mutation_epoch: 0,
        })
    }

    #[inline]
    pub(crate) fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch
    }

    #[inline]
    pub(in crate::draw) fn digest(&self) -> u64 {
        self.digest
    }

    #[inline]
    pub(crate) fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[inline]
    pub(crate) fn current_tick(&self) -> u64 {
        self.last.as_ref().map_or(0, |(t, _)| *t)
    }

    #[inline]
    pub(crate) fn time_for_tick(&self, tick: u64) -> Time {
        Time::from_flicks((tick as i64).saturating_mul(self.step_flicks.max(1)))
    }

    #[inline]
    pub(crate) fn current_env(&self) -> Option<&SimEnv> {
        self.last.as_ref().map(|(_, e)| e)
    }

    /// Mutate the active [`SimEnv`] at its current tick, invalidating strictly future checkpoints
    /// and updating `checkpoints[cur]` with the post-mutation snapshot so scrubbing and audio
    /// lookahead stay causally consistent with the mutation.
    pub(crate) fn with_current_env_mut<R>(
        &mut self,
        f: impl FnOnce(&mut SimEnv) -> R,
    ) -> Option<R> {
        let (cur, env) = self.last.as_mut()?;
        let cur = *cur;
        let out = f(env);
        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
        self.transfers = gauge_sim::SceneTransferSolver::default();
        let snapshot = env.clone();
        self.checkpoints.retain(|&t, _| t < cur);
        self.lru_order.retain(|&t| t < cur);
        self.checkpoints.insert(cur, (snapshot, self.prev_cam_pose));
        if cur > 0 {
            self.lru_order.push(cur);
            while self.lru_order.len() > MAX_CHECKPOINTS {
                let evict = self.lru_order.remove(0);
                self.checkpoints.remove(&evict);
            }
        }
        Some(out)
    }

    /// Advance the shared [`SimEnv`] by one tick with `action`, recording the action and updating
    /// checkpoints so subsequent visual/audio evaluation observes the exact stepped trajectory.
    pub(crate) fn step_next(&mut self, action: &EnvAction) -> Result<EnvStepResult, String> {
        let (mut cur, mut env) = self
            .last
            .take()
            .ok_or_else(|| "SimEnvTimelineCache has no active SimEnv".to_owned())?;
        let prev_cam = env.resolved_camera_poses().first().copied();
        let res = match env.step(action) {
            Ok(r) => r,
            Err(e) => {
                self.last = Some((cur, env));
                return Err(e.to_string());
            }
        };
        if action.values.is_empty() {
            self.actions.remove(&cur);
        } else {
            self.actions.insert(cur, action.clone());
        }
        self.checkpoints.retain(|&t, _| t <= cur);
        self.lru_order.retain(|&t| t <= cur);
        cur += 1;
        self.prev_cam_pose = prev_cam;
        if cur.is_multiple_of(CHECKPOINT_STRIDE) {
            self.record_checkpoint(cur, &env, prev_cam);
        }
        self.last = Some((cur, env));
        self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
        Ok(res)
    }

    #[inline]
    pub(in crate::draw) fn tick_for(&self, at: Time) -> u64 {
        (at.flicks().max(0) / self.step_flicks.max(1)) as u64
    }

    fn record_checkpoint(&mut self, tick: u64, env: &SimEnv, prev_cam: Option<Se3>) {
        if tick == 0 || !tick.is_multiple_of(CHECKPOINT_STRIDE) {
            return;
        }
        self.checkpoints.insert(tick, (env.clone(), prev_cam));
        self.lru_order.retain(|&t| t != tick);
        self.lru_order.push(tick);
        while self.lru_order.len() > MAX_CHECKPOINTS {
            let evict = self.lru_order.remove(0);
            self.checkpoints.remove(&evict);
        }
    }

    /// Deterministically advance or restore [`SimEnv`] to exact integer tick `tick`.
    pub(in crate::draw) fn env_at_tick(&mut self, tick: u64) -> Option<&SimEnv> {
        let zero_action = EnvAction { values: Vec::new() };
        if let Some((cur_tick, _)) = self.last.as_ref() {
            if *cur_tick == tick {
                return self.last.as_ref().map(|(_, e)| e);
            }
            if *cur_tick < tick && tick - *cur_tick <= CHECKPOINT_STRIDE {
                let steps = tick - *cur_tick;
                let (mut cur, mut env) = self.last.take()?;
                for _ in 0..steps {
                    let prev_cam = env.resolved_camera_poses().first().copied();
                    self.prev_cam_pose = prev_cam;
                    let action = self.actions.get(&cur).unwrap_or(&zero_action);
                    if env.step(action).is_err() {
                        self.last = Some((cur, env));
                        return self.last.as_ref().map(|(_, e)| e);
                    }
                    cur += 1;
                    if cur.is_multiple_of(CHECKPOINT_STRIDE) {
                        self.record_checkpoint(cur, &env, prev_cam);
                    }
                }
                self.last = Some((cur, env));
                return self.last.as_ref().map(|(_, e)| e);
            }
        }

        let (&cp_tick, (cp_env, cp_prev_cam)) = self.checkpoints.range(..=tick).next_back()?;
        let cp_prev_cam = *cp_prev_cam;
        let mut env = cp_env.clone();
        if cp_tick > 0 {
            self.lru_order.retain(|&t| t != cp_tick);
            self.lru_order.push(cp_tick);
        }
        let mut cur = cp_tick;
        let mut prev_cam = cp_prev_cam;
        while cur < tick {
            prev_cam = env.resolved_camera_poses().first().copied();
            let action = self.actions.get(&cur).unwrap_or(&zero_action);
            if env.step(action).is_err() {
                break;
            }
            cur += 1;
            if cur.is_multiple_of(CHECKPOINT_STRIDE) {
                self.record_checkpoint(cur, &env, prev_cam);
            }
        }
        self.prev_cam_pose = prev_cam;
        self.last = Some((cur, env));
        self.last.as_ref().map(|(_, e)| e)
    }

    /// Deterministically evaluate [`SimEnv`] at observer/world time `at`.
    pub(in crate::draw) fn env_at(&mut self, at: Time) -> Option<&SimEnv> {
        let tick = self.tick_for(at);
        self.env_at_tick(tick)
    }

    /// Snapshot unified geometry soup for `plan` at `world_at`, automatically hiding proxy boxes
    /// for props already rendered as active 3D mesh clips or Layer-P `VisualMesh` domains.
    pub(in crate::draw) fn sample_frame_for_plan(
        &mut self,
        plan: &SequencePlan,
        obs_at: Time,
        world_at: Time,
    ) -> Option<SimEnvFrameSample> {
        let mut active_mesh_ids: std::collections::HashSet<&str> = plan
            .tracks
            .iter()
            .filter(|t| t.shows)
            .flat_map(|t| t.shown.iter())
            .filter(|s| {
                s.shows(obs_at)
                    && s.plan.three_d
                    && matches!(s.plan.source, crate::draw::Source::Mesh)
            })
            .map(|s| s.plan.clip.id.as_str())
            .collect();
        for vm in &plan.visual_meshes {
            active_mesh_ids.insert(vm.raw_id.as_str());
        }
        self.sample_frame_excluding(world_at, &active_mesh_ids)
    }

    /// Snapshot unified geometry soup, fluid/MPM sparse volumes, lighting, and default metric camera
    /// at sequence time `at`, excluding proxy primitive triangles for props already rendered as
    /// active 3D mesh clips (`hidden_prop_names`).
    pub(in crate::draw) fn sample_frame_excluding(
        &mut self,
        at: Time,
        hidden_prop_names: &std::collections::HashSet<&str>,
    ) -> Option<SimEnvFrameSample> {
        let mut sample = self.sample_frame(at)?;
        if hidden_prop_names.is_empty() {
            return Some(sample);
        }
        let hidden_eids: std::collections::HashSet<u32> = self
            .spec
            .props
            .iter()
            .enumerate()
            .filter(|(_, p)| hidden_prop_names.contains(p.name.as_str()))
            .map(|(pi, p)| {
                if p.entity_id != 0 {
                    p.entity_id
                } else {
                    1000 + pi as u32
                }
            })
            .collect();
        if hidden_eids.is_empty() {
            return Some(sample);
        }
        let mut keep_tris = Vec::with_capacity(sample.soup.triangles.len());
        let mut keep_normals = Vec::with_capacity(sample.soup.tri_normals.len());
        let mut keep_colors = Vec::with_capacity(sample.soup.tri_colors.len());
        let mut keep_eids = Vec::with_capacity(sample.soup.tri_entity_ids.len());
        let mut keep_mats = Vec::with_capacity(sample.soup.tri_materials.len());
        let mut keep_surf = Vec::with_capacity(sample.soup.tri_surface_materials.len());
        for ti in 0..sample.soup.triangles.len() {
            let eid = sample.soup.tri_entity_ids.get(ti).copied().unwrap_or(0);
            if hidden_eids.contains(&eid) {
                continue;
            }
            keep_tris.push(sample.soup.triangles[ti]);
            if let Some(&n) = sample.soup.tri_normals.get(ti) {
                keep_normals.push(n);
            }
            if let Some(&c) = sample.soup.tri_colors.get(ti) {
                keep_colors.push(c);
            }
            keep_eids.push(eid);
            if let Some(&m) = sample.soup.tri_materials.get(ti) {
                keep_mats.push(m);
            }
            if let Some(&sm) = sample.soup.tri_surface_materials.get(ti) {
                keep_surf.push(sm);
            }
        }
        sample.soup.triangles = keep_tris;
        sample.soup.tri_normals = keep_normals;
        sample.soup.tri_colors = keep_colors;
        sample.soup.tri_entity_ids = keep_eids;
        sample.soup.tri_materials = keep_mats;
        sample.soup.tri_surface_materials = keep_surf;
        Some(sample)
    }

    /// Sample simulated rigid-body poses and twists for all props in compositor Y-Down
    /// frame-height coordinates so 3D mesh clips mirrored via `set_collider("dynamic")` move in
    /// lockstep with `SimEnv`.
    pub(in crate::draw) fn sample_clip_poses_warped(
        &mut self,
        obs_at: Time,
        warp: Option<&TimeWarp>,
        metres_per_frame_height: f64,
    ) -> std::collections::HashMap<gauge_model::Id, (Se3, gauge_geom::lie::Twist)> {
        let world_at = warp.map_or(obs_at, |w| w.eval(obs_at).max(Time::ZERO));
        let rate = warp.map_or(1.0, |w| w.rate_at(obs_at));
        let Some(env) = self.env_at(world_at) else {
            return std::collections::HashMap::new();
        };
        let inv_m = if metres_per_frame_height.is_finite() && metres_per_frame_height > 0.0 {
            1.0 / metres_per_frame_height
        } else {
            1.0
        };
        let mut out = std::collections::HashMap::with_capacity(env.spec.props.len());
        for (pi, p) in env.spec.props.iter().enumerate() {
            let Some(body) = env.props.get(pi) else {
                continue;
            };
            let pose =
                gauge_geom::space::metric_to_legacy_world_se3(body.pose, metres_per_frame_height);
            let twist = gauge_geom::lie::Twist {
                v: [
                    body.twist.v[0] * inv_m * rate,
                    -body.twist.v[1] * inv_m * rate,
                    -body.twist.v[2] * inv_m * rate,
                ],
                omega: [
                    body.twist.omega[0] * rate,
                    -body.twist.omega[1] * rate,
                    -body.twist.omega[2] * rate,
                ],
            };
            if let Ok(id) = gauge_model::Id::new(p.name.as_str()) {
                out.insert(id, (pose, twist));
            }
        }
        out
    }

    /// Snapshot unified geometry soup, fluid/MPM sparse volumes, lighting, and default metric camera
    /// at sequence time `at`.
    pub(in crate::draw) fn sample_frame(&mut self, at: Time) -> Option<SimEnvFrameSample> {
        let tick = self.tick_for(at);
        let (
            soup,
            fluids,
            mpm_densities,
            ground_y,
            light_dir,
            light_color,
            ambient,
            cam_pose,
            default_fov_y_deg,
            prop_poses,
        ) = {
            let env = self.env_at_tick(tick)?;
            let soup = env.build_scene_soup().ok()?;
            let (fluids, mpm_densities) = env.extract_volume_fields();
            let prop_poses = env.prop_world_poses();
            let cam_pose = env
                .resolved_camera_poses()
                .first()
                .copied()
                .unwrap_or(Se3::IDENTITY);
            let default_fov_y_deg = env.active_camera_fov(0);
            let li = env.active_light_intensity();
            let lc = env.active_light_color();
            let light_color = [
                (lc[0] * li) as f32,
                (lc[1] * li) as f32,
                (lc[2] * li) as f32,
            ];
            let ambient = [
                env.spec.ambient[0] as f32,
                env.spec.ambient[1] as f32,
                env.spec.ambient[2] as f32,
            ];
            (
                soup,
                fluids,
                mpm_densities,
                env.spec.ground_y,
                env.active_light_dir(),
                light_color,
                ambient,
                cam_pose,
                default_fov_y_deg,
                prop_poses,
            )
        };
        let default_prev_camera_pose = if tick > 0 {
            self.prev_cam_pose.unwrap_or(cam_pose)
        } else {
            cam_pose
        };
        Some(SimEnvFrameSample {
            soup,
            fluids,
            mpm_densities,
            ground_y,
            light_dir,
            light_color,
            ambient,
            default_camera_pose: cam_pose,
            default_prev_camera_pose,
            default_fov_y_deg,
            prop_poses,
        })
    }

    /// Resolve a Layer-P `SensorKind::Camera` index by `observer_id`, falling back to camera `0`.
    pub(in crate::draw) fn camera_index_for(&self, observer_id: &str) -> usize {
        if observer_id.is_empty() {
            return 0;
        }
        self.spec
            .cameras
            .iter()
            .position(|cam| cam.name == observer_id)
            .unwrap_or(0)
    }

    /// Snapshot unified Layer-P geometry soup (excluding proxy primitive triangles for props in
    /// `hidden_prop_names`), volumes, lighting, and the exact [`MetricCam`] for `observer_id`.
    pub(in crate::draw) fn sample_frame_for_observer_excluding(
        &mut self,
        world_at: Time,
        observer_id: &str,
        hidden_prop_names: &std::collections::HashSet<&str>,
    ) -> Option<(SimEnvFrameSample, MetricCam)> {
        let cam_idx = self.camera_index_for(observer_id);
        let tick = self.tick_for(world_at);
        let prev_pose = if cam_idx > 0 && tick > 0 {
            self.env_at_tick(tick - 1)
                .and_then(|env| env.resolved_camera_poses().get(cam_idx).copied())
        } else {
            None
        };
        let sample = self.sample_frame_excluding(world_at, hidden_prop_names)?;
        let (pose, fov_y_deg) = if cam_idx == 0 {
            (sample.default_camera_pose, sample.default_fov_y_deg)
        } else if let Some(env) = self.env_at_tick(tick) {
            (
                env.resolved_camera_poses()
                    .get(cam_idx)
                    .copied()
                    .unwrap_or(sample.default_camera_pose),
                env.active_camera_fov(cam_idx),
            )
        } else {
            (sample.default_camera_pose, sample.default_fov_y_deg)
        };
        let cam = MetricCam {
            pose,
            prev_pose: prev_pose.unwrap_or(if cam_idx == 0 {
                sample.default_prev_camera_pose
            } else {
                pose
            }),
            fov_y_deg,
            camera_index: cam_idx,
        };
        Some((sample, cam))
    }

    /// Resolve a runtime `SimEnv` `entity_id` to its canonical domain name.
    #[inline]
    pub(in crate::draw) fn entity_name_for_id(&self, eid: u32) -> Option<&str> {
        self.spec.entity_name_for_id(eid)
    }

    /// Lightweight camera + default lighting snapshot for `scene_at`/`camera_at` without building
    /// the scene triangle soup.
    pub(in crate::draw) fn sample_camera_and_lighting(
        &mut self,
        world_at: Time,
        observer_id: &str,
    ) -> Option<SimEnvCameraLight> {
        let cam_idx = self.camera_index_for(observer_id);
        let tick = self.tick_for(world_at);
        let env = self.env_at_tick(tick)?;
        let pose = env
            .resolved_camera_poses()
            .get(cam_idx)
            .copied()
            .unwrap_or(Se3::IDENTITY);
        let fov_y_deg = env.active_camera_fov(cam_idx);
        let light_dir = env.active_light_dir();
        let li = env.active_light_intensity();
        let lc = env.active_light_color();
        let light_color = [
            (lc[0] * li) as f32,
            (lc[1] * li) as f32,
            (lc[2] * li) as f32,
        ];
        let ambient = [
            env.spec.ambient[0] as f32,
            env.spec.ambient[1] as f32,
            env.spec.ambient[2] as f32,
        ];
        let camera_name = env
            .spec
            .cameras
            .get(cam_idx)
            .map(|c| c.name.clone())
            .filter(|n| !n.is_empty());
        Some(SimEnvCameraLight {
            cam: MetricCam {
                pose,
                prev_pose: pose,
                fov_y_deg,
                camera_index: cam_idx,
            },
            light_dir,
            light_color,
            ambient,
            camera_name,
        })
    }

    /// Sample rigid-body prop twists at `world_at` scaled by `speed_rate`, expressed in `frame`
    /// (`MetricYUp` SI m/s, or `LegacyFrameHeightsYDown` frame heights/s).
    pub(in crate::draw) fn sample_prop_twists(
        &mut self,
        world_at: Time,
        speed_rate: f64,
        frame: SpatialFrame,
        mpfh: f64,
    ) -> std::collections::HashMap<String, gauge_geom::lie::Twist> {
        let Some(env) = self.env_at(world_at) else {
            return std::collections::HashMap::new();
        };
        let is_metric = frame == SpatialFrame::MetricYUp;
        let inv_m = if mpfh.is_finite() && mpfh > 0.0 {
            1.0 / mpfh
        } else {
            1.0
        };
        let mut out = std::collections::HashMap::with_capacity(env.spec.props.len());
        for (pi, p) in env.spec.props.iter().enumerate() {
            let Some(body) = env.props.get(pi) else {
                continue;
            };
            let twist = if is_metric {
                gauge_geom::lie::Twist {
                    v: body.twist.v.map(|v| v * speed_rate),
                    omega: body.twist.omega.map(|w| w * speed_rate),
                }
            } else {
                gauge_geom::lie::Twist {
                    v: [
                        body.twist.v[0] * inv_m * speed_rate,
                        -body.twist.v[1] * inv_m * speed_rate,
                        -body.twist.v[2] * inv_m * speed_rate,
                    ],
                    omega: [
                        body.twist.omega[0] * speed_rate,
                        -body.twist.omega[1] * speed_rate,
                        -body.twist.omega[2] * speed_rate,
                    ],
                }
            };
            out.insert(p.name.clone(), twist);
        }
        out
    }

    /// Run unified Layer-1 radiative transport decomposed AOVs at `world_at` when indirect
    /// transport is enabled in `self.spec.transport`.
    pub(in crate::draw) fn render_transport_radiance_at(
        &mut self,
        world_at: Time,
        cam: MetricCam,
        (w, h): (usize, usize),
    ) -> Option<gauge_world::backend::SimEnvTransportRadiance> {
        if !self.spec.has_indirect_transport() {
            return None;
        }
        let env = self.env_at(world_at)?;
        env.render_transport_radiance(cam.pose, cam.prev_pose, w as u32, h as u32, cam.fov_y_deg)
    }

    /// Snapshot the 6-buffer [`gauge_sim::WorldArena`] at sequence time `at`.
    pub(in crate::draw) fn arena_at(&mut self, at: Time) -> Option<gauge_sim::WorldArena> {
        self.env_at(at).map(SimEnv::arena_snapshot)
    }

    /// Extract accumulated physics-synchronized 48 kHz Modal Foley events over `[0, duration]`.
    pub(in crate::draw) fn foley_events_up_to(
        &mut self,
        duration: Time,
    ) -> Vec<gauge_audio::foley::FoleyEvent> {
        let saved_last = self.last.clone();
        let saved_cam = self.prev_cam_pose;
        let end_tick = self.tick_for(duration).max(1);
        let events = match self.env_at_tick(end_tick) {
            Some(env) => env.foley_events().to_vec(),
            None => Vec::new(),
        };
        self.last = saved_last;
        self.prev_cam_pose = saved_cam;
        events
    }

    /// Synthesize unified Layer-P 48 kHz stereo PCM (`AcousticBody` + `AnalogCircuit` +
    /// `AcousticCavity` + collider foley captured by the active `AcousticMic`) over `[0, obs_duration]`,
    /// applying continuous [`TimeWarp`] pullback resampling when present.
    ///
    /// When `include_foley_only` is `false` (sequence already contains an `audio.foley@1` clip),
    /// returns `None` if no sounding Layer-P domains (`AcousticBody`/`AnalogCircuit`/`AcousticCavity`)
    /// are declared so legacy foley-only timelines remain bit-identical without double-mixing.
    pub(in crate::draw) fn render_world_audio_up_to(
        &mut self,
        obs_duration: Time,
        warp: Option<&TimeWarp>,
        include_foley_only: bool,
    ) -> Option<std::sync::Arc<Vec<f32>>> {
        let has_sounding_domains = !self.spec.acoustic_bodies.is_empty()
            || !self.spec.analog_circuits.is_empty()
            || !self.spec.acoustic_cavities.is_empty();
        if !has_sounding_domains && !include_foley_only {
            return None;
        }
        let world_duration = match warp {
            Some(w) => {
                let mut max_w = obs_duration.max(Time::ZERO);
                for k in 0..=64usize {
                    let frac = (k as f64) / 64.0;
                    let obs_t =
                        Time::from_flicks((obs_duration.flicks() as f64 * frac).round() as i64);
                    max_w = max_w.max(w.eval(obs_t));
                }
                max_w
            }
            None => obs_duration,
        };
        let saved_last = self.last.clone();
        let saved_cam = self.prev_cam_pose;
        let end_tick = self.tick_for(world_duration).max(1);
        let raw_pcm = self.env_at_tick(end_tick).and_then(|env| {
            if !has_sounding_domains && env.foley_events().is_empty() {
                return None;
            }
            env.render_world_audio_pcm(world_duration.seconds())
        });
        self.last = saved_last;
        self.prev_cam_pose = saved_cam;
        let raw = raw_pcm?;
        if raw.len() < 2 {
            return None;
        }
        let Some(w) = warp else {
            return Some(std::sync::Arc::new(raw));
        };
        let src_frames = raw.len() / 2;
        let obs_frames = ((obs_duration.seconds().max(0.0) * 48_000.0).round() as usize).max(1);
        let mut out = vec![0.0f32; obs_frames * 2];
        let flicks_per_sample = FLICKS_PER_SECOND / 48_000;
        for f in 0..obs_frames {
            let obs_t = Time::from_flicks((f as i64).saturating_mul(flicks_per_sample));
            let wt = w.eval(obs_t).seconds().max(0.0);
            let pos = wt * 48_000.0;
            let i0 = (pos.floor() as usize).min(src_frames.saturating_sub(1));
            let i1 = (i0 + 1).min(src_frames.saturating_sub(1));
            let frac = (pos - i0 as f64).clamp(0.0, 1.0) as f32;
            let inv = 1.0 - frac;
            out[2 * f] = raw[2 * i0] * inv + raw[2 * i1] * frac;
            out[2 * f + 1] = raw[2 * i0 + 1] * inv + raw[2 * i1 + 1] * frac;
        }
        Some(std::sync::Arc::new(out))
    }

    /// Solve 4D BVH [`AcousticTransfer`] from the live [`SimEnv`] geometry & dynamic emitters at
    /// observer time `obs_at` (with optional [`TimeWarp`] pullback).
    pub(in crate::draw) fn solve_acoustic_transfer(
        &mut self,
        emitter_ref: &str,
        obs_at: Time,
        emitter_hint: &AcousticEmitter,
        listener_hint: &AcousticListener,
        warp: Option<&TimeWarp>,
    ) -> AcousticTransfer {
        let world_at = warp.map_or(obs_at, |w| w.eval(obs_at).max(Time::ZERO));
        let rate = warp.map_or(1.0, |w| w.rate_at(obs_at));
        let tick = self.tick_for(world_at);
        let saved_last = self.last.clone();
        let saved_cam = self.prev_cam_pose;
        let out = if let Some(env) = self.env_at_tick(tick) {
            let mut emitter = emitter_hint.clone();
            if !emitter_ref.is_empty() {
                if let Some((pi, prop_spec)) = env
                    .spec
                    .props
                    .iter()
                    .enumerate()
                    .find(|(_, p)| p.name == emitter_ref)
                    && let Some(body) = env.props.get(pi)
                {
                    emitter.position = body.pose.trans;
                    emitter.velocity = [
                        body.twist.v[0] * rate,
                        body.twist.v[1] * rate,
                        body.twist.v[2] * rate,
                    ];
                    emitter.entity_id = Some(if prop_spec.entity_id != 0 {
                        prop_spec.entity_id
                    } else {
                        1000 + pi as u32
                    });
                } else if let Some(em) = env
                    .spec
                    .acoustic_emitters
                    .iter()
                    .find(|e| e.id == emitter_ref)
                {
                    emitter.position = em.position;
                    emitter.velocity = [
                        em.velocity[0] * rate,
                        em.velocity[1] * rate,
                        em.velocity[2] * rate,
                    ];
                    emitter.gain = em.gain;
                    emitter.directivity = em.directivity;
                }
            } else if warp.is_some() {
                emitter.velocity = [
                    emitter.velocity[0] * rate,
                    emitter.velocity[1] * rate,
                    emitter.velocity[2] * rate,
                ];
            }
            let mesh = env.cached_acoustic_bvh_mesh();
            let mut scene = AcousticScene::new(&mesh.bvh, &mesh.normals);
            scene.tri_materials = (!mesh.materials.is_empty()).then_some(mesh.materials.as_slice());
            scene.tri_entity_ids =
                (!mesh.entity_ids.is_empty()).then_some(mesh.entity_ids.as_slice());
            scene.diffracting_edges =
                (!mesh.diffracting_edges.is_empty()).then_some(mesh.diffracting_edges.as_slice());
            scene.ground_y = env.spec.ground_y.is_finite().then_some(env.spec.ground_y);
            self.transfers.solve(&scene, &emitter, listener_hint)
        } else {
            let empty_bvh = gauge_geom::bvh::TriangleBvh::default();
            let empty_scene = AcousticScene::new(&empty_bvh, &[]);
            gauge_geom::acoustics::solve_acoustic_transfer(
                &empty_scene,
                emitter_hint,
                listener_hint,
            )
        };
        self.last = saved_last;
        self.prev_cam_pose = saved_cam;
        out
    }
}

/// Convert a legacy Y-down pixel-space [`gauge_geom::place::Camera`] into a Right-Handed Y-up SI
/// meter `(Se3, fov_y_deg)` pose matching [`gauge_world::env::SimEnv`]'s camera convention
/// (`+X` right, `+Y` down on image plane, `+Z` forward into scene, in Metric Y-Up world space).
fn legacy_camera_to_metric(
    cam: &gauge_geom::place::Camera,
    metres_per_frame_height: f64,
) -> (Se3, f64) {
    let h = cam.height.max(1.0);
    let eye_fh = [cam.eye[0] / h, cam.eye[1] / h, cam.eye[2] / h];
    let eye_m = gauge_geom::place::legacy_world_to_metric(eye_fh, metres_per_frame_height);
    let flip = |[x, y, z]: [f64; 3]| [x, -y, -z];
    let right = flip(cam.right);
    let down = flip(cam.down);
    let forward = flip(cam.forward);
    let rot = Quat::from_basis(right, down, forward);
    let fov_y_deg = (2.0 * (0.5 * h / cam.focal.max(1e-6)).atan())
        .to_degrees()
        .clamp(5.0, 160.0);
    (Se3::new(rot, eye_m), fov_y_deg)
}

/// Resolved Metric Y-Up camera parameters (`pose`, `prev_pose`, `fov_y_deg`, `camera_index`).
#[derive(Clone, Copy, Debug)]
pub(in crate::draw) struct MetricCam {
    pub pose: Se3,
    pub prev_pose: Se3,
    pub fov_y_deg: f64,
    pub camera_index: usize,
}

/// Resolve the active Metric Y-Up camera for rendering `sample` on `sequence` at `at`:
/// - When `sequence` declares an active `gen=camera@1` clip OR has 3D tracks to Z-composite
///   against `SimEnv`, project through the sequence's 3D camera lifted cleanly into SI meters
///   Y-up (`legacy_camera_to_metric`) so `SimEnv` and 3D tracks share one exact frustum & Z-buffer.
/// - Otherwise (e.g. a pure Layer-1 `MetricYUp` `World` using `SensorKind::Camera` or default
///   camera with no 3D tracks), use `SimEnv`'s native Metric Y-Up camera directly.
pub(in crate::draw) fn resolve_env_camera(
    sequence: &SequencePlan,
    sample: &SimEnvFrameSample,
    at: Time,
    step: Time,
    size: (usize, usize),
    has_3d_tracks: bool,
) -> MetricCam {
    if sequence.active_camera(at).is_some() || has_3d_tracks {
        let now_scene = super::super::Scene::at(sequence, at, size);
        let (pose, fov_y_deg) =
            legacy_camera_to_metric(&now_scene.camera, sequence.metres_per_frame_height);
        let before = at - step;
        let prev_pose = if before >= Time::ZERO {
            let prev_scene = super::super::Scene::ahead(sequence, at, Time::ZERO - step, size);
            legacy_camera_to_metric(&prev_scene.camera, sequence.metres_per_frame_height).0
        } else {
            pose
        };
        return MetricCam {
            pose,
            prev_pose,
            fov_y_deg,
            camera_index: 0,
        };
    }
    let _ = sequence.frame == SpatialFrame::MetricYUp;
    MetricCam {
        pose: sample.default_camera_pose,
        prev_pose: sample.default_prev_camera_pose,
        fov_y_deg: sample.default_fov_y_deg,
        camera_index: 0,
    }
}

/// Metric depth-pass normalization distance `unit_m = mpfh / (2 * tan(RESTING_FOV / 2))`,
/// matching [`super::super::Scene::near_unit`] algebraically across Metric Y-Up & Legacy scenes.
#[inline]
pub(in crate::draw) fn metric_near_unit(metres_per_frame_height: f64) -> f32 {
    let mpfh = if metres_per_frame_height.is_finite() && metres_per_frame_height > 0.0 {
        metres_per_frame_height
    } else {
        1.0
    };
    (mpfh / (2.0 * (Camera::RESTING_FOV.to_radians() * 0.5).tan())) as f32
}

/// Raymarch a Y-up SI meter [`SparseVolume`] (fluid smoke/fire or MPM density) using `gauge-gpu`
/// with CPU DDA fallback, clipping rays at per-pixel `opaque_depth` and returning
/// `(premul_rgba, depth_m)` in metric camera-forward distance.
fn raymarch_metric_volume(
    sample: &SimEnvFrameSample,
    (density, temperature): (&SparseVolume, Option<&SparseVolume>),
    cam: MetricCam,
    (w, h): (usize, usize),
    (albedo, extinction): ([f32; 3], f32),
    opaque_depth: Option<&[f32]>,
    gpu: Option<&Gpu>,
) -> (Vec<f32>, Vec<f32>) {
    let right = cam.pose.rot.rotate_vec([1.0, 0.0, 0.0]);
    let down = cam.pose.rot.rotate_vec([0.0, 1.0, 0.0]);
    let forward = cam.pose.rot.rotate_vec([0.0, 0.0, 1.0]);
    let eye = cam.pose.trans;
    let half_h = (cam.fov_y_deg.clamp(5.0, 160.0).to_radians() * 0.5).tan();
    let focal = (0.5 * h as f64 / half_h.max(1e-6)) as f32;
    let params = VolumeRaymarchParams {
        width: w as u32,
        height: h as u32,
        cam_right: [right[0] as f32, right[1] as f32, right[2] as f32],
        cam_down: [down[0] as f32, down[1] as f32, down[2] as f32],
        cam_forward: [forward[0] as f32, forward[1] as f32, forward[2] as f32],
        cam_center: [0.5 * w as f32, 0.5 * h as f32],
        cam_focal: focal,
        cam_height: h as f32,
        near_times_height: 0.0,
        eye_vol: [eye[0] as f32, eye[1] as f32, eye[2] as f32],
        world_to_vol: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        light_dir_vol: [
            sample.light_dir[0] as f32,
            sample.light_dir[1] as f32,
            sample.light_dir[2] as f32,
        ],
        key_color: sample.light_color,
        ambient: sample.ambient,
        albedo,
        flat_id: [0.0; 3],
        shade_mode: VolumeShadeMode::Picture,
        micro_step: (density.voxel_size * 0.65).max(1e-4),
        extinction,
        phase_g: 0.35,
        shadow_steps: 8,
        blackbody_t0: 850.0,
        blackbody_scale: 1.8,
    };
    if let Some(gpu) = gpu
        && let Some((rgba, depth)) = gpu.raymarch_sparse_volume_with_depth(
            &params,
            SparseVolumeView::from_sparse(density),
            temperature.map(SparseVolumeView::from_sparse),
            None,
            opaque_depth,
        )
    {
        return (rgba, depth);
    }
    let out = raymarch_sparse_volume_cpu_with_depth_and_hooks(
        &params,
        density,
        temperature,
        None,
        opaque_depth,
        None,
    );
    (out.rgba, out.depth)
}

/// Composite a premultiplied volume RGBA + metric depth pass over `image` + `mesh_depth` with
/// Z-occlusion (volumes strictly behind an opaque surface are occluded).
fn composite_volume_over(
    image: &mut Image,
    mesh_depth: &mut [f32],
    vol_rgba: &[f32],
    vol_depth: &[f32],
) {
    let n = (image.w * image.h)
        .min(mesh_depth.len())
        .min(vol_depth.len());
    for i in 0..n {
        let va = vol_rgba[4 * i + 3].clamp(0.0, 1.0);
        if va <= 1e-5 {
            continue;
        }
        let vd = vol_depth[i];
        if !vd.is_finite() || vd > mesh_depth[i] + 1e-4 {
            continue;
        }
        let inv = 1.0 - va;
        let base = 4 * i;
        image.px[base] = vol_rgba[base] + image.px[base] * inv;
        image.px[base + 1] = vol_rgba[base + 1] + image.px[base + 1] * inv;
        image.px[base + 2] = vol_rgba[base + 2] + image.px[base + 2] * inv;
        image.px[base + 3] = (va + image.px[base + 3] * inv).clamp(0.0, 1.0);
        if !mesh_depth[i].is_finite() || (va > 0.5 && vd < mesh_depth[i]) {
            mesh_depth[i] = vd;
        }
    }
}

/// Render a [`SimEnvFrameSample`] (meshes + ground + fluid/MPM sparse volumes) into a
/// depth-bearing [`SimEnvRendered`] layer (separated sky + foreground RGBA + compositor pixel
/// depth) for any `gauge-compose` [`Pass`] (`Picture`, `Depth`, `Relative`, `Normals`, `Motion`,
/// `Ids`, `Clay`, `Cue`).
pub(in crate::draw) fn render_sim_env_pass(
    sample: &SimEnvFrameSample,
    cam: MetricCam,
    (w, h): (usize, usize),
    pass: Pass,
    (metres_per_frame_height, draw_sky): (f64, bool),
    gpu: Option<&Gpu>,
    entity_colors: Option<&std::collections::HashMap<u32, [f32; 3]>>,
) -> SimEnvRendered {
    let mut out = Image::new(w, h);
    if w == 0 || h == 0 {
        return SimEnvRendered {
            sky: None,
            picture: out,
            depth_px: Vec::new(),
        };
    }
    let req = MeshAovSceneRequest {
        positions: &sample.soup.positions,
        prev_positions: &sample.soup.prev_positions,
        triangles: &sample.soup.triangles,
        tri_normals: &sample.soup.tri_normals,
        tri_colors: &sample.soup.tri_colors,
        tri_surface_materials: Some(&sample.soup.tri_surface_materials),
        tri_entity_ids: &sample.soup.tri_entity_ids,
        ground_y: sample.ground_y,
        light_dir: sample.light_dir,
        light_color: sample.light_color,
        ambient: sample.ambient,
        camera: MeshAovCamera {
            width: w as u32,
            height: h as u32,
            fov_y_deg: cam.fov_y_deg,
            pose: cam.pose,
            prev_pose: cam.prev_pose,
        },
    };
    let (surface_aovs, packed_to_src) = crate::sim_gpu::rasterize_env_scene_aovs(&req, gpu);
    let mut aov = crate::sim_gpu::shade_env_surface_aovs(&req, &surface_aovs, &packed_to_src);
    let n = w * h;
    let sky = (pass == Pass::Picture && draw_sky).then(|| {
        let mut bg = Image::new(w, h);
        for py in 0..h {
            let sky_t = (py as f32 / h as f32).clamp(0.0, 1.0);
            let r = 0.08 + 0.07 * sky_t;
            let g = 0.11 + 0.08 * sky_t;
            let b = 0.16 + 0.10 * sky_t;
            let row = py * w;
            for px in 0..w {
                let base = 4 * (row + px);
                bg.px[base] = r;
                bg.px[base + 1] = g;
                bg.px[base + 2] = b;
                bg.px[base + 3] = 1.0;
            }
        }
        bg
    });
    match pass {
        Pass::Picture => {
            for i in 0..n {
                if aov.entity_id[i] != 0 {
                    out.px[4 * i] = aov.rgb[3 * i];
                    out.px[4 * i + 1] = aov.rgb[3 * i + 1];
                    out.px[4 * i + 2] = aov.rgb[3 * i + 2];
                    out.px[4 * i + 3] = 1.0;
                }
            }
            let opaque_depth = (!sample.fluids.is_empty() || !sample.mpm_densities.is_empty())
                .then(|| aov.depth.clone());
            for (rho, temp) in &sample.fluids {
                let (vrgba, vdepth) = raymarch_metric_volume(
                    sample,
                    (rho, Some(temp)),
                    cam,
                    (w, h),
                    ([0.76, 0.78, 0.82], 3.5),
                    opaque_depth.as_deref(),
                    gpu,
                );
                composite_volume_over(&mut out, &mut aov.depth, &vrgba, &vdepth);
            }
            for mpm_rho in &sample.mpm_densities {
                let (vrgba, vdepth) = raymarch_metric_volume(
                    sample,
                    (mpm_rho, None),
                    cam,
                    (w, h),
                    ([0.32, 0.62, 0.90], 4.5),
                    opaque_depth.as_deref(),
                    gpu,
                );
                composite_volume_over(&mut out, &mut aov.depth, &vrgba, &vdepth);
            }
        }
        Pass::Depth | Pass::Relative => {
            let opaque_depth = (!sample.fluids.is_empty() || !sample.mpm_densities.is_empty())
                .then(|| aov.depth.clone());
            for (rho, temp) in &sample.fluids {
                let (vrgba, vdepth) = raymarch_metric_volume(
                    sample,
                    (rho, Some(temp)),
                    cam,
                    (w, h),
                    ([0.76, 0.78, 0.82], 3.5),
                    opaque_depth.as_deref(),
                    gpu,
                );
                for i in 0..n {
                    if vrgba[4 * i + 3] > 0.5 && vdepth[i].is_finite() && vdepth[i] < aov.depth[i] {
                        aov.depth[i] = vdepth[i];
                    }
                }
            }
            for mpm_rho in &sample.mpm_densities {
                let (vrgba, vdepth) = raymarch_metric_volume(
                    sample,
                    (mpm_rho, None),
                    cam,
                    (w, h),
                    ([0.32, 0.62, 0.90], 4.5),
                    opaque_depth.as_deref(),
                    gpu,
                );
                for i in 0..n {
                    if vrgba[4 * i + 3] > 0.5 && vdepth[i].is_finite() && vdepth[i] < aov.depth[i] {
                        aov.depth[i] = vdepth[i];
                    }
                }
            }
            let unit_m = metric_near_unit(metres_per_frame_height);
            for i in 0..n {
                let d = aov.depth[i];
                if d.is_finite() && d > 0.0 {
                    let v = gauge_draw::color::to_linear((unit_m / (unit_m + d)).clamp(0.0, 1.0));
                    out.px[4 * i] = v;
                    out.px[4 * i + 1] = v;
                    out.px[4 * i + 2] = v;
                    out.px[4 * i + 3] = 1.0;
                }
            }
        }
        Pass::Normals => {
            for i in 0..n {
                if aov.entity_id[i] != 0 {
                    let nx = aov.normals_cam[3 * i].clamp(-1.0, 1.0);
                    let ny = (-aov.normals_cam[3 * i + 1]).clamp(-1.0, 1.0);
                    let nz = (-aov.normals_cam[3 * i + 2]).clamp(-1.0, 1.0);
                    out.px[4 * i] = gauge_draw::color::to_linear(0.5 + 0.5 * nx);
                    out.px[4 * i + 1] = gauge_draw::color::to_linear(0.5 + 0.5 * ny);
                    out.px[4 * i + 2] = gauge_draw::color::to_linear(0.5 + 0.5 * nz);
                    out.px[4 * i + 3] = 1.0;
                }
            }
        }
        Pass::Motion => {
            let hf = h as f64;
            for i in 0..n {
                if aov.entity_id[i] != 0 {
                    // `Pass::Motion` encodes forward motion (t -> t + step), whereas
                    // `aov.motion_bwd` stores backward motion (t -> t - step).
                    let c = super::super::motion_color(
                        (
                            -f64::from(aov.motion_bwd[2 * i]),
                            -f64::from(aov.motion_bwd[2 * i + 1]),
                        ),
                        hf,
                    );
                    out.px[4 * i] = c[0];
                    out.px[4 * i + 1] = c[1];
                    out.px[4 * i + 2] = c[2];
                    out.px[4 * i + 3] = 1.0;
                }
            }
        }
        Pass::Ids | Pass::Cue => {
            for i in 0..n {
                let eid = aov.entity_id[i];
                if eid != 0 {
                    let id_lin = entity_colors
                        .and_then(|map| map.get(&eid).copied())
                        .unwrap_or_else(|| fallback_entity_color(eid));
                    if pass == Pass::Cue {
                        let sx = aov.normals_cam[3 * i].clamp(-1.0, 1.0);
                        let sy = (-aov.normals_cam[3 * i + 1]).clamp(-1.0, 1.0);
                        let sz = (-aov.normals_cam[3 * i + 2]).clamp(-1.0, 1.0);
                        let key = 0.5 + 0.5 * (sx * -0.35 + sy * 0.55 + sz * 0.758_287_5);
                        let fill = (sx * 0.60 + sy * 0.20 + sz * 0.774_596_7).max(0.0);
                        let shade_lin = gauge_draw::color::to_linear(
                            (0.36 + 0.50 * key + 0.14 * fill).clamp(0.0, 1.0),
                        );
                        let ndotv = sz.abs().clamp(0.0, 1.0);
                        let rim = if ndotv < 0.35 {
                            let t = (0.35 - ndotv) / 0.35;
                            t * t * 0.45
                        } else {
                            0.0
                        };
                        out.px[4 * i] = (id_lin[0] * shade_lin + rim * (0.35 + 0.65 * id_lin[0]))
                            .clamp(0.0, 1.0);
                        out.px[4 * i + 1] = (id_lin[1] * shade_lin
                            + rim * (0.35 + 0.65 * id_lin[1]))
                            .clamp(0.0, 1.0);
                        out.px[4 * i + 2] = (id_lin[2] * shade_lin
                            + rim * (0.35 + 0.65 * id_lin[2]))
                            .clamp(0.0, 1.0);
                    } else {
                        out.px[4 * i] = id_lin[0];
                        out.px[4 * i + 1] = id_lin[1];
                        out.px[4 * i + 2] = id_lin[2];
                    }
                    out.px[4 * i + 3] = 1.0;
                }
            }
        }
        Pass::Clay => {
            // Untextured neutral grey studio-shaded clay matching `Scene::clay` and `MODE_CLAY`.
            for i in 0..n {
                if aov.entity_id[i] != 0 {
                    let sx = aov.normals_cam[3 * i].clamp(-1.0, 1.0);
                    let sy = (-aov.normals_cam[3 * i + 1]).clamp(-1.0, 1.0);
                    let sz = (-aov.normals_cam[3 * i + 2]).clamp(-1.0, 1.0);
                    let key = 0.5 + 0.5 * (sx * -0.35 + sy * 0.55 + sz * 0.758_287_5);
                    let fill = (sx * 0.60 + sy * 0.20 + sz * 0.774_596_7).max(0.0);
                    let g = gauge_draw::color::to_linear(
                        (0.18 + 0.54 * key + 0.16 * fill).clamp(0.0, 1.0),
                    );
                    out.px[4 * i] = g;
                    out.px[4 * i + 1] = g;
                    out.px[4 * i + 2] = g;
                    out.px[4 * i + 3] = 1.0;
                }
            }
        }
    }
    let mpfh = if metres_per_frame_height.is_finite() && metres_per_frame_height > 0.0 {
        metres_per_frame_height
    } else {
        1.0
    };
    let px_per_m = (h as f64 / mpfh) as f32;
    let mut depth_px = vec![ENV_DEPTH_EMPTY; n];
    for i in 0..n {
        let d = aov.depth[i];
        if out.px[4 * i + 3] > 0.0 && d.is_finite() && d > 0.0 {
            depth_px[i] = d * px_per_m;
        }
    }
    SimEnvRendered {
        sky,
        picture: out,
        depth_px,
    }
}

/// Rasterize lossless visibility [`gauge_raster::zbuf::SurfaceAovs`] for `sample` (used by
/// `Drawing::mesh_aovs` to include `World.physics` geometry in lossless AOV extraction).
pub(in crate::draw) fn render_sim_env_surface_aovs(
    sample: &SimEnvFrameSample,
    cam: MetricCam,
    (w, h): (usize, usize),
    gpu: Option<&Gpu>,
) -> gauge_raster::zbuf::SurfaceAovs {
    let req = MeshAovSceneRequest {
        positions: &sample.soup.positions,
        prev_positions: &sample.soup.prev_positions,
        triangles: &sample.soup.triangles,
        tri_normals: &sample.soup.tri_normals,
        tri_colors: &sample.soup.tri_colors,
        tri_surface_materials: Some(&sample.soup.tri_surface_materials),
        tri_entity_ids: &sample.soup.tri_entity_ids,
        ground_y: sample.ground_y,
        light_dir: sample.light_dir,
        light_color: sample.light_color,
        ambient: sample.ambient,
        camera: MeshAovCamera {
            width: w as u32,
            height: h as u32,
            fov_y_deg: cam.fov_y_deg,
            pose: cam.pose,
            prev_pose: cam.prev_pose,
        },
    };
    crate::sim_gpu::rasterize_env_scene_aovs(&req, gpu).0
}

/// Extract per-pixel linear `albedo` (`[W*H*3]`) and `pbr` (`[W*H*4]`: roughness, metallic,
/// transmission, normalized ior) for a `SimEnv` frame sample so pure-`SimEnv` scenes supply
/// complete material conditioning to GLINT (`optical.rs`).
pub(in crate::draw) fn render_sim_env_albedo_pbr(
    sample: &SimEnvFrameSample,
    cam: MetricCam,
    (w, h): (usize, usize),
    gpu: Option<&Gpu>,
) -> (Vec<f32>, Vec<f32>) {
    let req = MeshAovSceneRequest {
        positions: &sample.soup.positions,
        prev_positions: &sample.soup.prev_positions,
        triangles: &sample.soup.triangles,
        tri_normals: &sample.soup.tri_normals,
        tri_colors: &sample.soup.tri_colors,
        tri_surface_materials: Some(&sample.soup.tri_surface_materials),
        tri_entity_ids: &sample.soup.tri_entity_ids,
        ground_y: sample.ground_y,
        light_dir: sample.light_dir,
        light_color: sample.light_color,
        ambient: sample.ambient,
        camera: MeshAovCamera {
            width: w as u32,
            height: h as u32,
            fov_y_deg: cam.fov_y_deg,
            pose: cam.pose,
            prev_pose: cam.prev_pose,
        },
    };
    let (aovs, packed_to_src) = crate::sim_gpu::rasterize_env_scene_aovs(&req, gpu);
    let n = w * h;
    let mut albedo = vec![0.0f32; n * 3];
    let mut pbr = vec![0.0f32; n * 4];
    for py in 0..h {
        for px in 0..w {
            let sp = aovs.at(px, py);
            if let Some(src_ti) = sp
                .triangle
                .and_then(|ti| packed_to_src.get(ti as usize).copied())
                .filter(|_| sp.depth.is_finite() && sp.depth > 0.0)
            {
                let idx = py * w + px;
                let mat = sample
                    .soup
                    .tri_surface_materials
                    .get(src_ti)
                    .copied()
                    .unwrap_or_else(|| {
                        gauge_world::backend::SurfaceMaterial::from_albedo(
                            sample.soup.tri_colors[src_ti],
                        )
                    });
                albedo[3 * idx] = mat.albedo[0];
                albedo[3 * idx + 1] = mat.albedo[1];
                albedo[3 * idx + 2] = mat.albedo[2];
                pbr[4 * idx] = mat.roughness.clamp(0.0, 1.0);
                pbr[4 * idx + 1] = mat.metallic.clamp(0.0, 1.0);
                pbr[4 * idx + 2] = mat.transmission.clamp(0.0, 1.0);
                pbr[4 * idx + 3] = ((mat.ior - 1.0) / 1.5).clamp(0.0, 1.0);
            }
        }
    }
    (albedo, pbr)
}

fn fallback_entity_color(eid: u32) -> [f32; 3] {
    let h6 = ((f32::from((eid.wrapping_mul(2_654_435_761) >> 16) as u16) / 65535.0) * 6.0) % 6.0;
    let f = h6 - h6.floor();
    let (rs, gs, bs) = match h6 as u32 {
        0 => (1.0, f, 0.15),
        1 => (1.0 - f, 1.0, 0.15),
        2 => (0.15, 1.0, f),
        3 => (0.15, 1.0 - f, 1.0),
        4 => (f, 0.15, 1.0),
        _ => (1.0, 0.15, 1.0 - f),
    };
    [
        gauge_draw::color::to_linear(rs),
        gauge_draw::color::to_linear(gs),
        gauge_draw::color::to_linear(bs),
    ]
}

/// Render decomposed linear radiance [`super::super::Layer`]s for a `SimEnv` snapshot across
/// `parts`, honoring unified `TransportConfig` (Split-RC GI, indirect specular, SSS) when
/// `transport` is present, plus raymarched fluid/MPM volumes for `All` and `Volume`.
pub(in crate::draw) fn render_sim_env_radiance_layers(
    sample: &SimEnvFrameSample,
    transport: Option<&gauge_world::backend::SimEnvTransportRadiance>,
    cam: MetricCam,
    (w, h): (usize, usize),
    parts: &[super::super::mesh::indirect::LightPart],
    metres_per_frame_height: f64,
    gpu: Option<&Gpu>,
) -> Vec<super::super::Layer> {
    use super::super::mesh::indirect::LightPart;
    let n = w * h;
    let mpfh = if metres_per_frame_height.is_finite() && metres_per_frame_height > 0.0 {
        metres_per_frame_height
    } else {
        1.0
    };
    let px_per_m = (h as f64 / mpfh) as f32;
    let empty_layer = || super::super::Layer {
        picture: Image::new(w, h),
        within: super::super::Within::all((w, h)),
        depth: vec![ENV_DEPTH_EMPTY; n],
        opacity: 1.0,
        blend: Blend::Normal,
        clears: false,
        hides: false,
    };
    if w == 0 || h == 0 {
        return parts.iter().map(|_| empty_layer()).collect();
    }

    let need_fast_raster = transport.is_none();
    let fast_data = need_fast_raster.then(|| {
        let req = MeshAovSceneRequest {
            positions: &sample.soup.positions,
            prev_positions: &sample.soup.prev_positions,
            triangles: &sample.soup.triangles,
            tri_normals: &sample.soup.tri_normals,
            tri_colors: &sample.soup.tri_colors,
            tri_surface_materials: Some(&sample.soup.tri_surface_materials),
            tri_entity_ids: &sample.soup.tri_entity_ids,
            ground_y: sample.ground_y,
            light_dir: sample.light_dir,
            light_color: sample.light_color,
            ambient: sample.ambient,
            camera: MeshAovCamera {
                width: w as u32,
                height: h as u32,
                fov_y_deg: cam.fov_y_deg,
                pose: cam.pose,
                prev_pose: cam.prev_pose,
            },
        };
        let (aovs, packed_to_src) = crate::sim_gpu::rasterize_env_scene_aovs(&req, gpu);
        let shaded = crate::sim_gpu::shade_env_surface_aovs(&req, &aovs, &packed_to_src);
        (aovs, packed_to_src, shaded)
    });

    let base_depth_m: &[f32] = match (transport, &fast_data) {
        (Some(tr), _) => &tr.depth,
        (None, Some((_, _, sh))) => &sh.depth,
        _ => &[],
    };
    let base_eids: &[u32] = match (transport, &fast_data) {
        (Some(tr), _) => &tr.entity_id,
        (None, Some((_, _, sh))) => &sh.entity_id,
        _ => &[],
    };

    let need_vol = parts
        .iter()
        .any(|p| matches!(p, LightPart::All | LightPart::Volume))
        && (!sample.fluids.is_empty() || !sample.mpm_densities.is_empty());
    let volume_layer = need_vol.then(|| {
        let mut vol_img = Image::new(w, h);
        let mut vol_depth = vec![f32::INFINITY; n];
        for (rho, temp) in &sample.fluids {
            let (vrgba, vdepth) = raymarch_metric_volume(
                sample,
                (rho, Some(temp)),
                cam,
                (w, h),
                ([0.76, 0.78, 0.82], 3.5),
                Some(base_depth_m),
                gpu,
            );
            composite_volume_over(&mut vol_img, &mut vol_depth, &vrgba, &vdepth);
        }
        for mpm_rho in &sample.mpm_densities {
            let (vrgba, vdepth) = raymarch_metric_volume(
                sample,
                (mpm_rho, None),
                cam,
                (w, h),
                ([0.32, 0.62, 0.90], 4.5),
                Some(base_depth_m),
                gpu,
            );
            composite_volume_over(&mut vol_img, &mut vol_depth, &vrgba, &vdepth);
        }
        (vol_img, vol_depth)
    });

    parts
        .iter()
        .map(|part| {
            let mut img = Image::new(w, h);
            let mut depth_m = base_depth_m.to_vec();
            match part {
                LightPart::Volume => {
                    depth_m.fill(f32::INFINITY);
                    if let Some((vimg, vdepth)) = &volume_layer {
                        img = vimg.clone();
                        depth_m = vdepth.clone();
                    }
                }
                _ => {
                    for i in 0..n {
                        let eid = base_eids.get(i).copied().unwrap_or(0);
                        if eid == 0 {
                            continue;
                        }
                        let rgb = match (part, transport, &fast_data) {
                            (LightPart::All, Some(tr), _) => {
                                [tr.rgb[3 * i], tr.rgb[3 * i + 1], tr.rgb[3 * i + 2]]
                            }
                            (LightPart::Direct, Some(tr), _) => [
                                tr.direct_rgb[3 * i],
                                tr.direct_rgb[3 * i + 1],
                                tr.direct_rgb[3 * i + 2],
                            ],
                            (LightPart::All | LightPart::Direct, None, Some((_, _, sh))) => {
                                [sh.rgb[3 * i], sh.rgb[3 * i + 1], sh.rgb[3 * i + 2]]
                            }
                            (LightPart::IndirectDiffuse, Some(tr), _) => [
                                tr.indirect_diffuse[3 * i],
                                tr.indirect_diffuse[3 * i + 1],
                                tr.indirect_diffuse[3 * i + 2],
                            ],
                            (LightPart::IndirectSpecular, Some(tr), _) => [
                                tr.indirect_specular[3 * i],
                                tr.indirect_specular[3 * i + 1],
                                tr.indirect_specular[3 * i + 2],
                            ],
                            (LightPart::Subsurface, Some(tr), _) => [
                                tr.sss_radiance[3 * i],
                                tr.sss_radiance[3 * i + 1],
                                tr.sss_radiance[3 * i + 2],
                            ],
                            (LightPart::Albedo, Some(tr), _) => {
                                let m = tr.pbr[4 * i + 1].clamp(0.0, 1.0);
                                [
                                    tr.albedo[3 * i] * (1.0 - m),
                                    tr.albedo[3 * i + 1] * (1.0 - m),
                                    tr.albedo[3 * i + 2] * (1.0 - m),
                                ]
                            }
                            (LightPart::Finish, Some(tr), _) => [
                                tr.pbr[4 * i].clamp(0.045, 1.0),
                                tr.pbr[4 * i + 1].clamp(0.0, 1.0),
                                1.0,
                            ],
                            (LightPart::Glow, _, _) => [1.0, 0.0, 0.0],
                            (
                                LightPart::Albedo | LightPart::Finish,
                                None,
                                Some((aovs, packed_to_src, _)),
                            ) => {
                                let sp = aovs.at(i % w, i / w);
                                let mat = sp
                                    .triangle
                                    .and_then(|ti| packed_to_src.get(ti as usize).copied())
                                    .and_then(|src_ti| {
                                        sample
                                            .soup
                                            .tri_surface_materials
                                            .get(src_ti)
                                            .copied()
                                            .or_else(|| {
                                                sample.soup.tri_colors.get(src_ti).copied().map(
                                                    gauge_world::backend::SurfaceMaterial::from_albedo,
                                                )
                                            })
                                    });
                                match (part, mat) {
                                    (LightPart::Albedo, Some(mat)) => {
                                        let m = mat.metallic.clamp(0.0, 1.0);
                                        mat.albedo.map(|c| c * (1.0 - m))
                                    }
                                    (LightPart::Albedo, None) => [0.45, 0.46, 0.48],
                                    (LightPart::Finish, Some(mat)) => [
                                        mat.roughness.clamp(0.045, 1.0),
                                        mat.metallic.clamp(0.0, 1.0),
                                        1.0,
                                    ],
                                    (LightPart::Finish, None) => [0.85, 0.0, 1.0],
                                    _ => [0.0; 3],
                                }
                            }
                            _ => [0.0; 3],
                        };
                        img.px[4 * i] = rgb[0];
                        img.px[4 * i + 1] = rgb[1];
                        img.px[4 * i + 2] = rgb[2];
                        img.px[4 * i + 3] = 1.0;
                    }
                    if *part == LightPart::All
                        && let Some((vimg, vdepth)) = &volume_layer
                    {
                        composite_volume_over(&mut img, &mut depth_m, &vimg.px, vdepth);
                    }
                }
            }
            let mut depth_px = vec![ENV_DEPTH_EMPTY; n];
            for i in 0..n {
                let d = depth_m.get(i).copied().unwrap_or(f32::INFINITY);
                if img.px[4 * i + 3] > 0.0 && d.is_finite() && d > 0.0 {
                    depth_px[i] = d * px_per_m;
                }
            }
            super::super::Layer {
                picture: img,
                within: super::super::Within::all((w, h)),
                depth: depth_px,
                opacity: 1.0,
                blend: Blend::Normal,
                clears: false,
                hides: false,
            }
        })
        .collect()
}
