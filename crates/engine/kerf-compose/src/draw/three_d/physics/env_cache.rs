//! Deterministic Flicks-indexed [`SimEnvTimelineCache`] and Metric Y-Up visual/audio bridge
//! connecting Layer-1 [`kerf_model::World::physics`] (`SimEnv`) directly into `kerf-compose`'s
//! 3D render passes, volumetric raymarcher (`kerf-gpu::volume` + CPU DDA), visibility AOVs,
//! `WorldArena`, Modal Foley, and 4D acoustics.

use std::collections::BTreeMap;

use kerf_draw::Image;
use kerf_geom::acoustics::{AcousticEmitter, AcousticListener, AcousticScene, AcousticTransfer};
use kerf_geom::lie::{Quat, Se3};
use kerf_geom::vdb::SparseVolume;
use kerf_gpu::Gpu;
use kerf_model::time::FLICKS_PER_SECOND;
use kerf_model::world::SpatialFrame;
use kerf_model::{Time, TimeWarp};
use kerf_raster::volume::{
    raymarch_sparse_volume_cpu_with_hooks, SparseVolumeView, VolumeRaymarchParams, VolumeShadeMode,
};
use kerf_world::backend::{MeshAovCamera, MeshAovSceneRequest};
use kerf_world::env::{EnvAction, EnvSpec, SceneMeshSoup, SimEnv};

use crate::draw::SequencePlan;
use crate::Pass;

/// Store a cloned [`SimEnv`] checkpoint every 30 simulation ticks so random scrubbing / reverse
/// playback restores exact deterministic physics state in $O(1)\text{--}O(30)$ ticks.
const CHECKPOINT_STRIDE: u64 = 30;
/// Maximum number of retained non-zero checkpoints (tick 0 is always retained).
const MAX_CHECKPOINTS: usize = 32;

/// Visual & physical snapshot extracted from [`SimEnvTimelineCache`] at a single optical frame tick.
#[derive(Clone, Debug)]
pub(in crate::draw) struct SimEnvFrameSample {
    pub soup: SceneMeshSoup,
    pub fluid: Option<(SparseVolume, SparseVolume)>,
    pub mpm_density: Option<SparseVolume>,
    pub ground_y: f64,
    pub light_dir: [f64; 3],
    pub light_color: [f32; 3],
    pub ambient: [f32; 3],
    pub default_camera_pose: Se3,
    pub default_prev_camera_pose: Se3,
    pub default_fov_y_deg: f64,
}

/// Deterministic checkpointed timeline cache over a [`SimEnv`] lowered from Layer-1
/// [`kerf_model::World::physics`].
///
/// Keyed by [`EnvSpec::content_digest`] and exact integer `step_flicks`, supporting:
/// - $O(1)$ sequential stepping along forward playback,
/// - $O(1)\text{--}O(30)$ tick restoration on random timeline scrubbing,
/// - shared visual (`SceneMeshSoup` + fluid/MPM `SparseVolume`), `WorldArena`, Modal Foley, and
///   4D BVH acoustic transfer evaluation from one physical state trajectory.
pub(in crate::draw) struct SimEnvTimelineCache {
    digest: u64,
    step_flicks: i64,
    checkpoints: BTreeMap<u64, (SimEnv, Option<Se3>)>,
    lru_order: Vec<u64>,
    last: Option<(u64, SimEnv)>,
    prev_cam_pose: Option<Se3>,
    transfers: kerf_sim::SceneTransferSolver,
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
                kerf_model::world::MultirateClockStrata::exact_flicks_per_step(fps_int as u32)
                    .unwrap_or_else(|| (FLICKS_PER_SECOND as f64 / fps).round().max(1.0) as i64)
            } else {
                (FLICKS_PER_SECOND as f64 / fps).round().max(1.0) as i64
            };
        let mut env = SimEnv::new(spec).map_err(|e| e.to_string())?;
        let _ = env.reset(seed, None).map_err(|e| e.to_string())?;
        let init_cam = env.resolved_camera_poses().first().copied();
        let mut checkpoints = BTreeMap::new();
        checkpoints.insert(0, (env.clone(), init_cam));
        Ok(Self {
            digest,
            step_flicks,
            checkpoints,
            lru_order: Vec::new(),
            last: Some((0, env)),
            prev_cam_pose: init_cam,
            transfers: kerf_sim::SceneTransferSolver::default(),
        })
    }

    #[inline]
    pub(in crate::draw) fn digest(&self) -> u64 {
        self.digest
    }

    #[inline]
    pub(in crate::draw) fn tick_for(&self, at: Time) -> u64 {
        (at.flicks().max(0) / self.step_flicks.max(1)) as u64
    }

    fn record_checkpoint(&mut self, tick: u64, env: &SimEnv, prev_cam: Option<Se3>) {
        if tick == 0 || !tick.is_multiple_of(CHECKPOINT_STRIDE) {
            return;
        }
        self.checkpoints
            .entry(tick)
            .or_insert_with(|| (env.clone(), prev_cam));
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
                    if env.step(&zero_action).is_err() {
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
            if env.step(&zero_action).is_err() {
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

    /// Snapshot unified geometry soup, fluid/MPM sparse volumes, lighting, and default metric camera
    /// at sequence time `at`.
    pub(in crate::draw) fn sample_frame(&mut self, at: Time) -> Option<SimEnvFrameSample> {
        let tick = self.tick_for(at);
        let (
            soup,
            fluid,
            mpm_density,
            ground_y,
            light_dir,
            light_color,
            ambient,
            cam_pose,
            default_fov_y_deg,
        ) = {
            let env = self.env_at_tick(tick)?;
            let soup = env.build_scene_soup().ok()?;
            let (fluid, mpm_density) = env.extract_volume_fields();
            let cam_pose = env
                .resolved_camera_poses()
                .first()
                .copied()
                .unwrap_or(Se3::IDENTITY);
            let default_fov_y_deg = env.spec.cameras.first().map_or(50.0, |c| c.fov_y_deg);
            let li = env.active_light_intensity();
            let light_color = [
                (env.spec.light_color[0] * li) as f32,
                (env.spec.light_color[1] * li) as f32,
                (env.spec.light_color[2] * li) as f32,
            ];
            let ambient = [
                env.spec.ambient[0] as f32,
                env.spec.ambient[1] as f32,
                env.spec.ambient[2] as f32,
            ];
            (
                soup,
                fluid,
                mpm_density,
                env.spec.ground_y,
                env.active_light_dir(),
                light_color,
                ambient,
                cam_pose,
                default_fov_y_deg,
            )
        };
        let default_prev_camera_pose = if tick > 0 {
            self.prev_cam_pose.unwrap_or(cam_pose)
        } else {
            cam_pose
        };
        Some(SimEnvFrameSample {
            soup,
            fluid,
            mpm_density,
            ground_y,
            light_dir,
            light_color,
            ambient,
            default_camera_pose: cam_pose,
            default_prev_camera_pose,
            default_fov_y_deg,
        })
    }

    /// Snapshot the 6-buffer [`kerf_sim::WorldArena`] at sequence time `at`.
    pub(in crate::draw) fn arena_at(&mut self, at: Time) -> Option<kerf_sim::WorldArena> {
        self.env_at(at).map(SimEnv::arena_snapshot)
    }

    /// Extract accumulated physics-synchronized 48 kHz Modal Foley events over `[0, duration]`.
    pub(in crate::draw) fn foley_events_up_to(
        &mut self,
        duration: Time,
    ) -> Vec<kerf_audio::foley::FoleyEvent> {
        let end_tick = self.tick_for(duration).max(1);
        let Some(env) = self.env_at_tick(end_tick) else {
            return Vec::new();
        };
        env.foley_events().to_vec()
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
        let Some(env) = self.env_at_tick(tick) else {
            let empty_bvh = kerf_geom::bvh::TriangleBvh::default();
            let empty_scene = AcousticScene::new(&empty_bvh, &[]);
            return kerf_geom::acoustics::solve_acoustic_transfer(
                &empty_scene,
                emitter_hint,
                listener_hint,
            );
        };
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
        scene.tri_entity_ids = (!mesh.entity_ids.is_empty()).then_some(mesh.entity_ids.as_slice());
        scene.diffracting_edges =
            (!mesh.diffracting_edges.is_empty()).then_some(mesh.diffracting_edges.as_slice());
        scene.ground_y = Some(env.spec.ground_y);
        self.transfers.solve(&scene, &emitter, listener_hint)
    }
}

/// Convert a legacy Y-down pixel-space [`kerf_geom::place::Camera`] into a Right-Handed Y-up SI
/// meter `(Se3, fov_y_deg)` pose matching [`kerf_world::env::SimEnv`]'s camera convention
/// (`+X` right, `+Y` down on image plane, `+Z` forward into scene, in Metric Y-Up world space).
fn legacy_camera_to_metric(
    cam: &kerf_geom::place::Camera,
    metres_per_frame_height: f64,
) -> (Se3, f64) {
    let h = cam.height.max(1.0);
    let eye_fh = [cam.eye[0] / h, cam.eye[1] / h, cam.eye[2] / h];
    let eye_m = kerf_geom::place::legacy_world_to_metric(eye_fh, metres_per_frame_height);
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

/// Resolved Metric Y-Up camera parameters (`pose`, `prev_pose`, `fov_y_deg`).
#[derive(Clone, Copy, Debug)]
pub(in crate::draw) struct MetricCam {
    pub pose: Se3,
    pub prev_pose: Se3,
    pub fov_y_deg: f64,
}

/// Resolve the active Metric Y-Up camera for rendering `sample` on `sequence` at `at`:
/// - When `sequence` declares an active `gen=camera@1` clip, project through that camera cleanly
///   lifted into SI meters Y-up (`SpatialFrame::MetricYUp` & `LegacyFrameHeightsYDown`).
/// - Otherwise (e.g. a pure Layer-1 `MetricYUp` `World` using `SensorKind::Camera` or default
///   camera), use `SimEnv`'s native Metric Y-Up camera directly with zero coordinate flip.
pub(in crate::draw) fn resolve_env_camera(
    sequence: &SequencePlan,
    sample: &SimEnvFrameSample,
    at: Time,
    step: Time,
    size: (usize, usize),
) -> MetricCam {
    if sequence.active_camera(at).is_some() {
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
        };
    }
    let _ = sequence.frame == SpatialFrame::MetricYUp;
    MetricCam {
        pose: sample.default_camera_pose,
        prev_pose: sample.default_prev_camera_pose,
        fov_y_deg: sample.default_fov_y_deg,
    }
}

/// Raymarch a Y-up SI meter [`SparseVolume`] (fluid smoke/fire or MPM density) using `kerf-gpu`
/// with CPU DDA fallback, returning `(premul_rgba, depth_m)` in metric camera-forward distance.
fn raymarch_metric_volume(
    sample: &SimEnvFrameSample,
    density: &SparseVolume,
    temperature: Option<&SparseVolume>,
    cam: MetricCam,
    (w, h): (usize, usize),
    (albedo, extinction): ([f32; 3], f32),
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
        && let Some((rgba, depth)) = gpu.raymarch_sparse_volume_with_fluence(
            &params,
            SparseVolumeView::from_sparse(density),
            temperature.map(SparseVolumeView::from_sparse),
            None,
        )
    {
        return (rgba, depth);
    }
    let out = raymarch_sparse_volume_cpu_with_hooks(&params, density, temperature, None, None);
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
        if !vd.is_finite() || vd > mesh_depth[i] {
            continue;
        }
        let inv = 1.0 - va;
        let base = 4 * i;
        image.px[base] = vol_rgba[base] + image.px[base] * inv;
        image.px[base + 1] = vol_rgba[base + 1] + image.px[base + 1] * inv;
        image.px[base + 2] = vol_rgba[base + 2] + image.px[base + 2] * inv;
        image.px[base + 3] = (va + image.px[base + 3] * inv).clamp(0.0, 1.0);
        if va > 0.5 && vd < mesh_depth[i] {
            mesh_depth[i] = vd;
        }
    }
}

/// Render a [`SimEnvFrameSample`] (meshes + ground + fluid/MPM sparse volumes) into an [`Image`]
/// for any `kerf-compose` [`Pass`] (`Picture`, `Depth`, `Relative`, `Normals`, `Motion`, `Ids`,
/// `Clay`, `Cue`).
pub(in crate::draw) fn render_sim_env_pass(
    sample: &SimEnvFrameSample,
    cam: MetricCam,
    (w, h): (usize, usize),
    pass: Pass,
    gpu: Option<&Gpu>,
    draw_sky: bool,
) -> Image {
    let mut out = Image::new(w, h);
    if w == 0 || h == 0 {
        return out;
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
    match pass {
        Pass::Picture => {
            for i in 0..n {
                let hit = aov.entity_id[i] != 0;
                if hit || draw_sky {
                    out.px[4 * i] = aov.rgb[3 * i];
                    out.px[4 * i + 1] = aov.rgb[3 * i + 1];
                    out.px[4 * i + 2] = aov.rgb[3 * i + 2];
                    out.px[4 * i + 3] = 1.0;
                }
            }
            if let Some((ref rho, ref temp)) = sample.fluid {
                let (vrgba, vdepth) = raymarch_metric_volume(
                    sample,
                    rho,
                    Some(temp),
                    cam,
                    (w, h),
                    ([0.76, 0.78, 0.82], 3.5),
                    gpu,
                );
                composite_volume_over(&mut out, &mut aov.depth, &vrgba, &vdepth);
            }
            if let Some(ref mpm_rho) = sample.mpm_density {
                let (vrgba, vdepth) = raymarch_metric_volume(
                    sample,
                    mpm_rho,
                    None,
                    cam,
                    (w, h),
                    ([0.32, 0.62, 0.90], 4.5),
                    gpu,
                );
                composite_volume_over(&mut out, &mut aov.depth, &vrgba, &vdepth);
            }
        }
        Pass::Depth | Pass::Relative => {
            for i in 0..n {
                let d = aov.depth[i];
                if d.is_finite() && d > 0.0 {
                    let v = (1.0 / (1.0 + d * 0.25)).clamp(0.0, 1.0);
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
                    out.px[4 * i] = (0.5 + 0.5 * aov.normals_cam[3 * i]).clamp(0.0, 1.0);
                    out.px[4 * i + 1] = (0.5 + 0.5 * aov.normals_cam[3 * i + 1]).clamp(0.0, 1.0);
                    out.px[4 * i + 2] = (0.5 + 0.5 * aov.normals_cam[3 * i + 2]).clamp(0.0, 1.0);
                    out.px[4 * i + 3] = 1.0;
                }
            }
        }
        Pass::Motion => {
            let hf = h as f64;
            for i in 0..n {
                if aov.entity_id[i] != 0 {
                    let c = super::super::motion_color(
                        (
                            f64::from(aov.motion_bwd[2 * i]),
                            f64::from(aov.motion_bwd[2 * i + 1]),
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
                    let h6 = ((f32::from((eid.wrapping_mul(2654435761) >> 16) as u16) / 65535.0)
                        * 6.0)
                        % 6.0;
                    let f = h6 - h6.floor();
                    let (r, g, b) = match h6 as u32 {
                        0 => (1.0, f, 0.15),
                        1 => (1.0 - f, 1.0, 0.15),
                        2 => (0.15, 1.0, f),
                        3 => (0.15, 1.0 - f, 1.0),
                        4 => (f, 0.15, 1.0),
                        _ => (1.0, 0.15, 1.0 - f),
                    };
                    let shade = if pass == Pass::Cue {
                        (0.45 + 0.55 * aov.normals_cam[3 * i + 2].abs()).clamp(0.2, 1.0)
                    } else {
                        1.0
                    };
                    out.px[4 * i] = r * shade;
                    out.px[4 * i + 1] = g * shade;
                    out.px[4 * i + 2] = b * shade;
                    out.px[4 * i + 3] = 1.0;
                }
            }
        }
        Pass::Clay => {
            for i in 0..n {
                if aov.entity_id[i] != 0 {
                    let luma = (0.2126 * aov.rgb[3 * i]
                        + 0.7152 * aov.rgb[3 * i + 1]
                        + 0.0722 * aov.rgb[3 * i + 2])
                        .clamp(0.05, 1.0);
                    out.px[4 * i] = luma;
                    out.px[4 * i + 1] = luma;
                    out.px[4 * i + 2] = luma;
                    out.px[4 * i + 3] = 1.0;
                }
            }
        }
    }
    out
}

/// Rasterize lossless visibility [`kerf_raster::zbuf::SurfaceAovs`] for `sample` (used by
/// `Drawing::mesh_aovs` to include `World.physics` geometry in lossless AOV extraction).
pub(in crate::draw) fn render_sim_env_surface_aovs(
    sample: &SimEnvFrameSample,
    cam: MetricCam,
    (w, h): (usize, usize),
    gpu: Option<&Gpu>,
) -> kerf_raster::zbuf::SurfaceAovs {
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
