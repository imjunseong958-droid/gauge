//! Posterior v2 `.kpb2` episode encoding, exact backward `disocclusion`, and Rayon-parallel
//! headless batch dataset export for [`SimEnv`].

use std::path::{Path, PathBuf};

use kerf_generate_api::kpb2::{
    encode_canonical_sequence_kpb2_with_options, CanonicalHoldoutFrame, CanonicalPairedRef,
    CanonicalSequenceFrame, CanonicalSequenceOptions, HOLDOUT_OBSERVATION_VERSION,
};
use kerf_generate_api::posterior::{
    AudioWindow, Camera as PosteriorCamera, Clock as PosteriorClock, Continuity, Intrinsics, Light,
    LightKind, Lighting, Pose as PosteriorPose, PosteriorPolicy, StreamC,
};
use kerf_geom::epistemic;
use kerf_media::error::{EngineError, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::holdout::{build_sim_holdout, EpisodeHoldoutSpec};
use super::{
    default_true, CameraAovFrame, DiffusionMetadata, DomainRandomizationSpec, EnvAction, EnvSpec,
    SampledRandomization, SimEnv,
};

/// Built-in deterministic rollout policies for headless batch dataset generation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BatchPolicySpec {
    Zero,
    PdTargetTrack { target_q: Vec<f64> },
    SinusoidalWave { amplitude: f64, frequency_hz: f64 },
    Scripted { actions: Vec<Vec<f64>> },
}

/// Declarative headless batch dataset export request (`kerf scene`, `op: "dataset_export"`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetExportRequest {
    pub env: EnvSpec,
    #[serde(default)]
    pub randomization: DomainRandomizationSpec,
    pub episodes: usize,
    pub steps_per_episode: usize,
    #[serde(default)]
    pub base_seed: u64,
    pub policy: BatchPolicySpec,
    pub output_dir: PathBuf,
    #[serde(default = "default_true")]
    pub write_exr: bool,
    #[serde(default = "default_true")]
    pub write_kpb2: bool,
    #[serde(default = "default_true")]
    pub write_foley_wav: bool,
    /// Optional cross-time holdout supervision config for Posterior v2 `.kpb2` training bundles.
    #[serde(default)]
    pub holdout: Option<EpisodeHoldoutSpec>,
}

/// Summary of one exported episode (also written as one line in `meta/episodes.jsonl`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeExportSummary {
    pub episode_index: usize,
    pub seed: u64,
    pub steps: usize,
    pub trajectory_path: String,
    pub kpb2_paths: Vec<String>,
    pub exr_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foley_wav_path: Option<String>,
    pub randomization: SampledRandomization,
    pub diffusion: DiffusionMetadata,
}

/// Summary returned by [`export_dataset_batch`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetExportReport {
    pub output_dir: PathBuf,
    pub episodes: usize,
    pub total_frames: usize,
    pub info_path: PathBuf,
    pub episodes_meta_path: PathBuf,
    pub summaries: Vec<EpisodeExportSummary>,
}

/// Encode a sequence of multi-AOV frames for one camera through the single canonical Posterior v2
/// encoder ([`kerf_generate_api::kpb2::encode_canonical_sequence_kpb2`]), emitting non-double-counted
/// `direct_radiance`, decomposed Layer-2 passes when present, `pbr`, exact backward `disocclusion`,
/// `depth`, `world_xyz`, `canonical_xyz`, `normals_cam`, `motion_bwd`, `entity_id`, populated
/// `StreamC::entities`, and `StreamC::audio_window`.
pub fn encode_episode_kpb2(
    frames: &[CameraAovFrame],
    fps: f64,
    episode_index: usize,
    randomization: &SampledRandomization,
    diffusion: &DiffusionMetadata,
) -> Result<Vec<u8>> {
    encode_episode_kpb2_impl(frames, fps, episode_index, randomization, diffusion, None)
}

/// Encode a sequence of multi-AOV frames into a cross-time holdout Posterior v2 `.kpb2` training
/// container verified by [`kerf_generate_api::kpb2::verify_cross_time_holdout`].
pub fn encode_episode_kpb2_with_holdout(
    frames: &[CameraAovFrame],
    fps: f64,
    episode_index: usize,
    randomization: &SampledRandomization,
    diffusion: &DiffusionMetadata,
    holdout: &EpisodeHoldoutSpec,
) -> Result<Vec<u8>> {
    encode_episode_kpb2_impl(
        frames,
        fps,
        episode_index,
        randomization,
        diffusion,
        Some(holdout),
    )
}

fn build_stream_c(
    f: &CameraAovFrame,
    fi: usize,
    fps: f64,
    dt_flicks: i64,
    shot_id: &str,
    role: Option<&str>,
    preserve_min_precision: Option<f64>,
) -> StreamC {
    const FLICKS_PER_SEC: f64 = 705_600_000.0;
    let fov_rad = f.fov_y_deg.clamp(5.0, 160.0).to_radians();
    let fy = 0.5 * (f.height.max(1) as f64) / (0.5 * fov_rad).tan();
    let fx = fy;
    let cx = 0.5 * (f.width.max(1) as f64);
    let cy = 0.5 * (f.height.max(1) as f64);
    let q = f.camera_pose.rot;
    let light_len = (f.light_dir[0] * f.light_dir[0]
        + f.light_dir[1] * f.light_dir[1]
        + f.light_dir[2] * f.light_dir[2])
        .sqrt();
    let dir = if light_len > 1e-12 {
        [
            f.light_dir[0] / light_len,
            f.light_dir[1] / light_len,
            f.light_dir[2] / light_len,
        ]
    } else {
        [0.0, 1.0, 0.0]
    };
    let time_flicks = (f.time_s * FLICKS_PER_SEC).round() as i64;
    let audio_window = (!f.audio_sources.is_empty()).then(|| AudioWindow {
        start_flicks: time_flicks,
        duration_flicks: dt_flicks,
        sample_rate: 48_000,
        channels: 2,
        pcm: None,
        features: None,
        sources: f.audio_sources.clone(),
    });
    let mut policy = PosteriorPolicy::default();
    if let Some(min_p) = preserve_min_precision {
        policy.preserve_observed_min_precision = Some(min_p);
    }
    let mut extra = Map::new();
    if let Some(r) = role {
        extra.insert("role".to_owned(), Value::String(r.to_owned()));
    }
    StreamC {
        camera: PosteriorCamera {
            intrinsics: Intrinsics {
                fx,
                fy,
                cx,
                cy,
                width: f.width,
                height: f.height,
            },
            world_from_camera: PosteriorPose {
                rotation_wxyz: [q.w, q.x, q.y, q.z],
                translation_m: f.camera_pose.trans,
            },
            focus_distance_m: None,
            f_stop: None,
            shutter_s: Some(0.5 / fps.max(1e-6)),
        },
        clock: PosteriorClock {
            time_flicks,
            dt_flicks,
            speed_ratio: 1.0,
            shot_id: shot_id.to_owned(),
            continuity: if fi == 0 {
                Continuity::Cut
            } else {
                Continuity::Continuous
            },
            transition_alpha: None,
        },
        lighting: Lighting {
            lights: vec![Light {
                kind: LightKind::Directional,
                radiance: f.light_radiance,
                position_m: None,
                direction: Some(dir),
                cone_deg: None,
                size_m: None,
                inst_id: None,
            }],
            sh: None,
        },
        entities: f.visible_entities.clone(),
        audio_window,
        paired_refs: Vec::new(),
        policy,
        extra,
    }
}

/// Each frame's `disocclusion` since the frame before it ([`epistemic::disocclusion`]).
fn compute_sequence_disocclusion(frames: &[CameraAovFrame]) -> Vec<Vec<f32>> {
    fn shown(frame: &CameraAovFrame) -> epistemic::Shown<'_> {
        epistemic::Shown {
            entity: (&frame.entity_id).into(),
            depth: (&frame.depth).into(),
            canonical: (&frame.canonical_xyz).into(),
        }
    }
    frames
        .iter()
        .enumerate()
        .map(|(fi, cur)| {
            let size = (cur.width as usize, cur.height as usize);
            let before = fi
                .checked_sub(1)
                .map(|prev| &frames[prev])
                .filter(|prev| (prev.width, prev.height) == (cur.width, cur.height));
            let before = before.map(shown);
            epistemic::disocclusion(size, &cur.motion_bwd, &shown(cur), before.as_ref())
        })
        .collect()
}

fn encode_episode_kpb2_impl(
    frames: &[CameraAovFrame],
    fps: f64,
    episode_index: usize,
    randomization: &SampledRandomization,
    diffusion: &DiffusionMetadata,
    holdout: Option<&EpisodeHoldoutSpec>,
) -> Result<Vec<u8>> {
    if frames.is_empty() {
        return Err(EngineError::msg(
            "cannot encode empty frame sequence to kpb2",
        ));
    }

    const FLICKS_PER_SEC: f64 = 705_600_000.0;
    let dt_flicks = (FLICKS_PER_SEC / fps.max(1e-6)).round().max(1.0) as i64;
    let shot_id = format!("ep_{episode_index:06}_{}", frames[0].camera_name);
    let disocclusions = compute_sequence_disocclusion(frames);

    let holdout_built = holdout
        .map(|spec| build_sim_holdout(frames, spec))
        .transpose()?;

    let canonical_frames: Vec<CanonicalSequenceFrame<'_>> = frames
        .iter()
        .enumerate()
        .map(|(fi, f)| {
            let (role, preserve_min_p) = match &holdout_built {
                Some(built) => (
                    Some(if built.is_target[fi] {
                        "target"
                    } else {
                        "anchor"
                    }),
                    Some(built.preserve_min_precision),
                ),
                None => (None, None),
            };
            CanonicalSequenceFrame {
                width: f.width,
                height: f.height,
                direct_radiance: f.direct_radiance_slice(),
                depth: &f.depth,
                world_xyz: &f.world_xyz,
                canonical_xyz: &f.canonical_xyz,
                normals_cam: &f.normals_cam,
                motion_bwd: &f.motion_bwd,
                entity_id: &f.entity_id,
                stream_c: build_stream_c(f, fi, fps, dt_flicks, &shot_id, role, preserve_min_p),
                indirect_diffuse: f.indirect_diffuse.as_deref(),
                indirect_specular: f.indirect_specular.as_deref(),
                volume_radiance: f.volume_radiance.as_deref(),
                sss_radiance: f.sss_radiance.as_deref(),
                pbr: f.pbr.as_deref(),
                disocclusion: Some(&disocclusions[fi]),
            }
        })
        .collect();

    let mut extra = Map::new();
    extra.insert(
        "format".to_owned(),
        Value::String("kerf-env-kpb2".to_owned()),
    );
    extra.insert("fps".to_owned(), serde_json::json!(fps));
    extra.insert("episode_index".to_owned(), serde_json::json!(episode_index));
    extra.insert(
        "camera".to_owned(),
        Value::String(frames[0].camera_name.clone()),
    );
    extra.insert(
        "randomization".to_owned(),
        serde_json::to_value(randomization)
            .map_err(|e| EngineError::msg(format!("serializing randomization: {e}")))?,
    );
    extra.insert(
        "diffusion".to_owned(),
        serde_json::to_value(diffusion)
            .map_err(|e| EngineError::msg(format!("serializing diffusion metadata: {e}")))?,
    );

    if let Some(ref built) = holdout_built {
        let spec = holdout.expect("holdout spec present");
        extra.insert(
            "holdout".to_owned(),
            serde_json::json!({
                "direct_radiance_is_layer1_base": true,
                "anisotropy": "G = sum(w J^T J)",
                "exposure_patch_px": spec.patch.max(1),
                "micro_detail_strength": spec.micro_detail_strength,
                "observation_version": HOLDOUT_OBSERVATION_VERSION,
            }),
        );
        let h_views: Vec<CanonicalHoldoutFrame<'_>> = built
            .frames
            .iter()
            .map(|hf| CanonicalHoldoutFrame {
                footage_rgb: &hf.footage_rgb,
                footage_alpha: &hf.footage_alpha,
                precision: &hf.precision,
                anisotropy: &hf.anisotropy,
                residual: &hf.residual,
                obs_count: &hf.obs_count,
                target_rgb: &hf.target_rgb,
                obs_source_frame: &hf.obs_source_frame,
                exposure_mask: &hf.exposure_mask,
            })
            .collect();
        let ref_views: Vec<CanonicalPairedRef<'_>> = built
            .paired_refs
            .iter()
            .map(|r| CanonicalPairedRef {
                entity_id: r.entity_id,
                width: r.width,
                height: r.height,
                ref_rgb: &r.ref_rgb,
                ref_canonical_xyz: &r.ref_canonical_xyz,
                ref_mask: &r.ref_mask,
            })
            .collect();
        let opts = CanonicalSequenceOptions {
            holdout_frames: Some(&h_views),
            cross_time_holdout: Some(built.manifest.clone()),
            paired_refs: &ref_views,
        };
        encode_canonical_sequence_kpb2_with_options(&canonical_frames, extra, &opts)
            .map_err(|e| EngineError::msg(format!("encoding holdout kpb2 container: {e}")))
    } else {
        encode_canonical_sequence_kpb2_with_options(
            &canonical_frames,
            extra,
            &CanonicalSequenceOptions::default(),
        )
        .map_err(|e| EngineError::msg(format!("encoding canonical kpb2 container: {e}")))
    }
}

fn eval_batch_policy(
    policy: &BatchPolicySpec,
    n_dof: usize,
    step_i: usize,
    time_sec: f64,
    ep_seed: u64,
) -> Vec<f64> {
    match policy {
        BatchPolicySpec::Zero => vec![0.0; n_dof],
        BatchPolicySpec::PdTargetTrack { target_q } => (0..n_dof)
            .map(|i| target_q.get(i).copied().unwrap_or(0.0))
            .collect(),
        BatchPolicySpec::SinusoidalWave {
            amplitude,
            frequency_hz,
        } => {
            let phase = (ep_seed & 0xff) as f64 * 0.02;
            (0..n_dof)
                .map(|i| {
                    amplitude
                        * (std::f64::consts::TAU * frequency_hz * time_sec + phase + i as f64 * 0.7)
                            .sin()
                })
                .collect()
        }
        BatchPolicySpec::Scripted { actions } => actions
            .get(step_i)
            .cloned()
            .unwrap_or_else(|| vec![0.0; n_dof]),
    }
}

/// Run `req.episodes` domain-randomized rollouts in parallel with Rayon (headless, zero UI),
/// writing LeRobot/RLDS-compatible JSONL trajectories, ACEScg multi-AOV `.exr` frames,
/// Posterior v2 `.kpb2` bundles (optionally with cross-time holdout supervision and Layer 1+2
/// passes), non-visual sensor traces, and physics-synchronized 48 kHz stereo modal foley `.wav`.
pub fn export_dataset_batch(
    req: &DatasetExportRequest,
    base_dir: &Path,
) -> Result<DatasetExportReport> {
    let episodes = req.episodes.max(1);
    let steps = req.steps_per_episode.max(1);
    let out_root = base_dir.join(&req.output_dir);
    std::fs::create_dir_all(out_root.join("meta"))
        .map_err(|e| EngineError::msg(format!("creating dataset meta dir: {e}")))?;
    std::fs::create_dir_all(out_root.join("data"))
        .map_err(|e| EngineError::msg(format!("creating dataset data dir: {e}")))?;
    if req.write_kpb2 {
        std::fs::create_dir_all(out_root.join("kpb2"))
            .map_err(|e| EngineError::msg(format!("creating dataset kpb2 dir: {e}")))?;
    }
    let emit_foley = req.write_foley_wav && (req.env.record_foley || !req.env.sensors.is_empty());
    if emit_foley {
        std::fs::create_dir_all(out_root.join("audio"))
            .map_err(|e| EngineError::msg(format!("creating dataset audio dir: {e}")))?;
    }

    let template_env = SimEnv::new(req.env.clone())?;
    let n_dof = template_env.articulation.q.len();

    let ep_results: Vec<Result<EpisodeExportSummary>> = (0..episodes)
        .into_par_iter()
        .map(|ep| {
            let ep_seed = req
                .base_seed
                .wrapping_add((ep as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut env = template_env.clone();
            env.spec.max_steps = steps;
            let _init_obs = env.reset(ep_seed, Some(&req.randomization))?;

            let n_cams = env.spec.cameras.len();
            let mut cam_histories: Vec<Vec<CameraAovFrame>> =
                (0..n_cams).map(|_| Vec::with_capacity(steps)).collect();
            let mut exr_count = 0usize;
            let ep_aov_dir = out_root.join(format!("aovs/episode_{ep:06}"));
            if req.write_exr && n_cams > 0 {
                std::fs::create_dir_all(&ep_aov_dir)
                    .map_err(|e| EngineError::msg(format!("creating episode aov dir: {e}")))?;
            }

            let mut jsonl_lines = String::with_capacity(steps * 256);

            for step_i in 0..steps {
                let action_vals =
                    eval_batch_policy(&req.policy, n_dof, step_i, env.time_sec, ep_seed);
                let action = EnvAction {
                    values: action_vals,
                };
                let step_res = env.step(&action)?;

                let aovs = if n_cams > 0 && (req.write_exr || req.write_kpb2) {
                    env.render_multiview_aovs()?
                } else {
                    Vec::new()
                };

                let mut exr_rel_paths = Vec::new();
                for (ci, frame) in aovs.iter().enumerate() {
                    if req.write_exr {
                        let rel =
                            format!("aovs/episode_{ep:06}/{}_{step_i:04}.exr", frame.camera_name);
                        let bytes = frame.to_exr_bytes()?;
                        std::fs::write(out_root.join(&rel), bytes)
                            .map_err(|e| EngineError::msg(format!("writing EXR `{rel}`: {e}")))?;
                        exr_rel_paths.push(rel);
                        exr_count += 1;
                    }
                    if req.write_kpb2 {
                        cam_histories[ci].push(frame.clone());
                    }
                }

                let mut state_vec =
                    Vec::with_capacity(step_res.obs.q.len() + step_res.obs.qd.len());
                state_vec.extend_from_slice(&step_res.obs.q);
                state_vec.extend_from_slice(&step_res.obs.qd);
                let row = serde_json::json!({
                    "episode_index": ep,
                    "frame_index": step_i,
                    "timestamp": step_res.obs.time_sec,
                    "observation.state": state_vec,
                    "observation.q": step_res.obs.q,
                    "observation.qd": step_res.obs.qd,
                    "observation.sensors": step_res.obs.sensors,
                    "action": action.values,
                    "link_poses_6dof": step_res.obs.link_poses,
                    "objects_6dof": step_res.obs.objects,
                    "metrics": step_res.metrics,
                    "done": step_res.done,
                    "aov_exr_paths": exr_rel_paths,
                });
                jsonl_lines.push_str(
                    &serde_json::to_string(&row).map_err(|e| {
                        EngineError::msg(format!("serializing trajectory row: {e}"))
                    })?,
                );
                jsonl_lines.push('\n');
            }

            let traj_rel = format!("data/episode_{ep:06}.jsonl");
            std::fs::write(out_root.join(&traj_rel), jsonl_lines)
                .map_err(|e| EngineError::msg(format!("writing `{traj_rel}`: {e}")))?;

            let mut kpb2_paths = Vec::new();
            if req.write_kpb2 {
                let ep_holdout = req.holdout.as_ref().map(|h| EpisodeHoldoutSpec {
                    seed: h.seed ^ ep_seed,
                    ..h.clone()
                });
                for hist in &cam_histories {
                    if hist.is_empty() {
                        continue;
                    }
                    let rel = format!("kpb2/episode_{ep:06}_{}.kpb2", hist[0].camera_name);
                    let bytes = encode_episode_kpb2_impl(
                        hist,
                        env.spec.fps,
                        ep,
                        &env.sampled,
                        &env.spec.diffusion,
                        ep_holdout.as_ref(),
                    )?;
                    std::fs::write(out_root.join(&rel), bytes)
                        .map_err(|e| EngineError::msg(format!("writing `{rel}`: {e}")))?;
                    kpb2_paths.push(rel);
                }
            }

            let foley_wav_path = if emit_foley {
                if let Some(wav_bytes) = env.render_foley_wav() {
                    let rel = format!("audio/episode_{ep:06}.wav");
                    std::fs::write(out_root.join(&rel), wav_bytes)
                        .map_err(|e| EngineError::msg(format!("writing `{rel}`: {e}")))?;
                    Some(rel)
                } else {
                    None
                }
            } else {
                None
            };

            Ok(EpisodeExportSummary {
                episode_index: ep,
                seed: ep_seed,
                steps,
                trajectory_path: traj_rel,
                kpb2_paths,
                exr_count,
                foley_wav_path,
                randomization: env.sampled,
                diffusion: env.spec.diffusion,
            })
        })
        .collect();

    let mut summaries = Vec::with_capacity(episodes);
    for r in ep_results {
        summaries.push(r?);
    }
    summaries.sort_by_key(|s| s.episode_index);

    let episodes_meta_path = out_root.join("meta/episodes.jsonl");
    let mut ep_meta_buf = String::new();
    for s in &summaries {
        ep_meta_buf.push_str(
            &serde_json::to_string(s)
                .map_err(|e| EngineError::msg(format!("serializing episode summary: {e}")))?,
        );
        ep_meta_buf.push('\n');
    }
    std::fs::write(&episodes_meta_path, ep_meta_buf)
        .map_err(|e| EngineError::msg(format!("writing episodes.jsonl: {e}")))?;

    let total_frames = episodes * steps;
    let info_path = out_root.join("meta/info.json");
    let info_json = serde_json::json!({
        "codebase_version": "kerf-dataset-v1",
        "compat": ["lerobot-v2", "rlds", "posterior-v2-kpb2"],
        "robot_name": req.env.name,
        "fps": req.env.fps,
        "total_episodes": episodes,
        "total_frames": total_frames,
        "dof_count": n_dof,
        "features": {
            "observation.state": { "dtype": "float64", "shape": [n_dof * 2] },
            "action": { "dtype": "float64", "shape": [n_dof] },
            "aovs": ["direct_radiance", "depth", "world_xyz", "normals_cam", "motion_bwd", "disocclusion", "pbr", "entity_id"],
        },
        "holdout": req.holdout,
        "cameras": req.env.cameras.iter().map(|c| serde_json::json!({
            "name": c.name, "width": c.width, "height": c.height, "fov_y_deg": c.fov_y_deg
        })).collect::<Vec<_>>(),
        "diffusion": req.env.diffusion,
    });
    std::fs::write(
        &info_path,
        serde_json::to_string_pretty(&info_json)
            .map_err(|e| EngineError::msg(format!("serializing info.json: {e}")))?,
    )
    .map_err(|e| EngineError::msg(format!("writing info.json: {e}")))?;

    Ok(DatasetExportReport {
        output_dir: out_root,
        episodes,
        total_frames,
        info_path,
        episodes_meta_path,
        summaries,
    })
}

/// Clone+Debug wrapper around a per-environment [`kerf_sim::accel::PhysicsAccelerator`] override.
#[derive(Clone)]
pub(crate) struct EnvPhysicsHandle(
    pub(crate) std::sync::Arc<dyn kerf_sim::accel::PhysicsAccelerator>,
);

impl std::fmt::Debug for EnvPhysicsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("EnvPhysicsHandle")
            .field(&self.0.descriptor().id)
            .finish()
    }
}

fn normalize_glint_mode(mode: Option<String>) -> Option<String> {
    mode.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

impl SimEnv {
    /// Builder injecting per-environment GEODE physics accelerator and GLINT optical residual mode
    /// overrides without mutating process-wide defaults.
    pub fn with_oracles(
        mut self,
        physics_accelerator: Option<std::sync::Arc<dyn kerf_sim::accel::PhysicsAccelerator>>,
        glint_mode: Option<String>,
    ) -> Self {
        self.set_oracles(physics_accelerator, glint_mode);
        self
    }

    /// Update per-environment GEODE physics accelerator and GLINT optical residual mode overrides
    /// (`None` physics = process default; `None` / `"off"` glint = disabled). Invalidates this
    /// environment's deflation cache so bases from a prior oracle are never reused.
    pub fn set_oracles(
        &mut self,
        physics_accelerator: Option<std::sync::Arc<dyn kerf_sim::accel::PhysicsAccelerator>>,
        glint_mode: Option<String>,
    ) {
        self.physics_accelerator = physics_accelerator.map(EnvPhysicsHandle);
        self.glint_mode = normalize_glint_mode(glint_mode);
        self.deflation_cache.invalidate();
    }

    /// Resolve the active [`kerf_sim::accel::PhysicsAccelerator`] for this environment (per-env
    /// override when set, otherwise the process-wide default).
    pub fn effective_physics_accelerator(
        &self,
    ) -> std::sync::Arc<dyn kerf_sim::accel::PhysicsAccelerator> {
        self.physics_accelerator
            .as_ref()
            .map(|h| std::sync::Arc::clone(&h.0))
            .unwrap_or_else(kerf_sim::accel::physics_accelerator)
    }

    /// Raw per-environment GLINT optical residual mode string, if configured.
    pub fn glint_mode(&self) -> Option<&str> {
        self.glint_mode.as_deref()
    }

    /// Active GLINT optical residual mode string when GLINT is enabled (not `None`/`"off"`/`"0"`/`"none"`).
    pub(crate) fn active_glint_mode(&self) -> Option<&str> {
        let mode = self.glint_mode.as_deref()?.trim();
        if mode.is_empty()
            || mode.eq_ignore_ascii_case("off")
            || mode == "0"
            || mode.eq_ignore_ascii_case("none")
        {
            None
        } else {
            Some(mode)
        }
    }
}

impl super::VecSimEnv {
    /// Builder injecting per-environment GEODE physics accelerator and GLINT optical residual mode
    /// overrides onto every sub-environment in this vectorized batch.
    pub fn with_oracles(
        mut self,
        physics_accelerator: Option<std::sync::Arc<dyn kerf_sim::accel::PhysicsAccelerator>>,
        glint_mode: Option<String>,
    ) -> Self {
        self.set_oracles(physics_accelerator, glint_mode);
        self
    }

    /// Update per-environment GEODE physics accelerator and GLINT optical residual mode overrides
    /// across all sub-environments in this vectorized batch.
    pub fn set_oracles(
        &mut self,
        physics_accelerator: Option<std::sync::Arc<dyn kerf_sim::accel::PhysicsAccelerator>>,
        glint_mode: Option<String>,
    ) {
        for env in self.envs_mut() {
            env.set_oracles(physics_accelerator.clone(), glint_mode.clone());
        }
    }

    /// Active [`kerf_sim::accel::PhysicsAccelerator`] shared by this vectorized batch.
    pub fn effective_physics_accelerator(
        &self,
    ) -> std::sync::Arc<dyn kerf_sim::accel::PhysicsAccelerator> {
        self.envs()
            .first()
            .map(SimEnv::effective_physics_accelerator)
            .unwrap_or_else(kerf_sim::accel::physics_accelerator)
    }

    /// Raw per-batch GLINT optical residual mode string, if configured.
    pub fn glint_mode(&self) -> Option<&str> {
        self.envs().first().and_then(SimEnv::glint_mode)
    }
}

/// Real2Sim Physics-Metric Dual Woodbury posterior update hook for `kerf-world`: inverts physical
/// sensor observations (`ObservationOperator`) onto a ZeroModel [`kerf_sim::GenericLinearProblem`]
/// using the active process-wide [`kerf_sim::accel::physics_accelerator`] (`GEODE 0006` or
/// `ZeroModel`), returning posterior state `u_hat`, passive hidden source/defect `q_hat`, and
/// certified PDE conservation residual `< 1e-10`.
pub fn run_real2sim_woodbury_update(
    pde: &kerf_sim::port_hamiltonian::GenericLinearProblem,
    f_nominal: &[f64],
    u_nominal: &[f64],
    obs_op: &dyn kerf_sim::sensors::ObservationOperator,
    y_obs: &[f64],
    cfg: kerf_sim::sensors::PhysicsWoodburyConfig,
) -> Result<kerf_sim::sensors::PhysicsWoodburyResult> {
    let mut cache = kerf_sim::accel::AmortizedDeflationCache::default();
    let accel = kerf_sim::accel::physics_accelerator();
    run_real2sim_woodbury_with_cache(
        pde,
        (f_nominal, u_nominal),
        obs_op,
        y_obs,
        None,
        (accel.as_ref(), &mut cache),
        cfg,
    )
}

fn run_real2sim_woodbury_with_cache(
    pde: &kerf_sim::port_hamiltonian::GenericLinearProblem,
    nominal: (&[f64], &[f64]),
    obs_op: &dyn kerf_sim::sensors::ObservationOperator,
    y_obs: &[f64],
    prior_diag_w: Option<&[f64]>,
    solver: (
        &dyn kerf_sim::accel::PhysicsAccelerator,
        &mut kerf_sim::accel::AmortizedDeflationCache,
    ),
    cfg: kerf_sim::sensors::PhysicsWoodburyConfig,
) -> Result<kerf_sim::sensors::PhysicsWoodburyResult> {
    let (accel, cache) = solver;
    let v_null = vec![vec![1.0; pde.k_mat.n_rows]];
    let mut ctx = kerf_sim::port_hamiltonian::AmortizedSolveCtx {
        accel,
        cache,
        v_null: &v_null,
        local_precond: None,
        tol: cfg.pde_tol,
        max_iters: cfg.pde_max_iters,
    };
    kerf_sim::sensors::solve_physics_woodbury(
        pde,
        nominal,
        obs_op,
        y_obs,
        prior_diag_w,
        &mut ctx,
        cfg,
    )
    .map_err(|e| EngineError::msg(format!("Real2Sim Woodbury update failed: {e}")))
}

fn run_real2sim_json_with_cache(
    spec: &serde_json::Value,
    accel: &dyn kerf_sim::accel::PhysicsAccelerator,
    cache: &mut kerf_sim::accel::AmortizedDeflationCache,
) -> Result<serde_json::Value> {
    let req: kerf_sim::sensors::Real2SimSpec = serde_json::from_value(spec.clone())
        .map_err(|e| EngineError::msg(format!("invalid real2sim spec: {e}")))?;
    let out = kerf_sim::sensors::run_real2sim_spec(&req, accel, cache)
        .map_err(|e| EngineError::msg(format!("Real2Sim solve failed: {e}")))?;
    serde_json::to_value(&out).map_err(|e| EngineError::msg(e.to_string()))
}

impl SimEnv {
    /// Run a ZeroModel Real2Sim Physics-Metric Dual Woodbury posterior update directly on this
    /// [`SimEnv`], amortizing `self.deflation_cache` and honoring this environment's GEODE override.
    pub fn run_real2sim_woodbury_update(
        &mut self,
        pde: &kerf_sim::port_hamiltonian::GenericLinearProblem,
        nominal: (&[f64], &[f64]),
        obs_op: &dyn kerf_sim::sensors::ObservationOperator,
        y_obs: &[f64],
        prior_diag_w: Option<&[f64]>,
        cfg: kerf_sim::sensors::PhysicsWoodburyConfig,
    ) -> Result<kerf_sim::sensors::PhysicsWoodburyResult> {
        let accel = self.effective_physics_accelerator();
        run_real2sim_woodbury_with_cache(
            pde,
            nominal,
            obs_op,
            y_obs,
            prior_diag_w,
            (accel.as_ref(), &mut self.deflation_cache),
            cfg,
        )
    }

    /// Run nonlinear IFT Gauss–Newton material conductivity inversion on this [`SimEnv`],
    /// amortizing `self.deflation_cache` and honoring this environment's GEODE override.
    pub fn invert_material_conductivity(
        &mut self,
        complex: &kerf_geom::dec::CellComplex,
        base_hodge: &kerf_geom::dec::HodgeStar,
        robin_h: &[f64],
        obs_op: &dyn kerf_sim::sensors::ObservationOperator,
        data: (&[f64], &[f64], &[f64]),
        cfg: kerf_sim::sensors::MaterialInversionConfig,
    ) -> Result<kerf_sim::sensors::MaterialInversionResult> {
        let accel = self.effective_physics_accelerator();
        let v_null = vec![vec![1.0; complex.n0]];
        let mut ctx = kerf_sim::port_hamiltonian::AmortizedSolveCtx {
            accel: accel.as_ref(),
            cache: &mut self.deflation_cache,
            v_null: &v_null,
            local_precond: None,
            tol: cfg.pde_tol,
            max_iters: cfg.pde_max_iters,
        };
        kerf_sim::sensors::invert_edge_conductivity(
            complex, base_hodge, robin_h, obs_op, data, &mut ctx, cfg,
        )
        .map_err(|e| EngineError::msg(format!("Real2Sim material inversion failed: {e}")))
    }

    /// Execute a declarative JSON Real2Sim request (`mode: "source" | "conductivity"`) reusing
    /// this [`SimEnv`]'s resident `deflation_cache` and per-env GEODE override (`env.real2sim`).
    pub fn run_real2sim_json(&mut self, spec: &serde_json::Value) -> Result<serde_json::Value> {
        let accel = self.effective_physics_accelerator();
        run_real2sim_json_with_cache(spec, accel.as_ref(), &mut self.deflation_cache)
    }

    /// Execute a standalone declarative JSON Real2Sim request (`kerf scene`, `op: "real2sim"`).
    pub fn run_standalone_real2sim_json(spec: &serde_json::Value) -> Result<serde_json::Value> {
        let mut cache = kerf_sim::accel::AmortizedDeflationCache::default();
        let accel = kerf_sim::accel::physics_accelerator();
        run_real2sim_json_with_cache(spec, accel.as_ref(), &mut cache)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::dec::{CellComplex, HodgeStar};
    use kerf_geom::skel::{JointSpec, JointType, LinkInertia, Skeleton};
    use kerf_sim::accel::AxiomMask;
    use kerf_sim::port_hamiltonian::GenericLinearProblem;
    use kerf_sim::sensors::{
        GridDownsampleOperator, ObservationModality, ObservationOperator, PhysicsWoodburyConfig,
    };

    #[test]
    fn sim_env_real2sim_woodbury_update_amortizes_deflation_cache_end_to_end() {
        let mut skel = Skeleton::new("probe");
        skel.add_joint(JointSpec {
            name: "root".into(),
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            inertia: LinkInertia::from_box(1.0, [0.2, 0.2, 0.2], [0.0; 3]),
            ..Default::default()
        })
        .unwrap();
        let spec = EnvSpec {
            name: "real2sim_env".into(),
            articulations: vec![kerf_sim::NamedDomain::new(
                "probe",
                crate::env::EnvArticulationSpec {
                    skeleton: Some(skel),
                    initial_q: vec![0.0],
                    ..Default::default()
                },
            )],
            props: Vec::new(),
            static_planes: Vec::new(),
            ground_y: 0.0,
            gravity: [0.0, -9.81, 0.0],
            fps: 24.0,
            substeps: 2,
            max_steps: 10,
            action_mode: super::super::ActionMode::default(),
            cameras: Vec::new(),
            light_dir: [0.45, 0.82, 0.35],
            light_color: [1.0, 1.0, 1.0],
            ambient: [0.1; 3],
            goal_pos: None,
            diffusion: DiffusionMetadata::default(),
            sensors: Default::default(),
            record_foley: false,
            foley_material: "concrete".into(),
            mpms: Vec::new(),
            fluids: Vec::new(),
            cloths: Vec::new(),
            rods: Vec::new(),
            fractures: Vec::new(),
            tet_fems: Vec::new(),
            chip_fields: Vec::new(),
            acoustic_cavities: Vec::new(),
            acoustic_bodies: Vec::new(),
            analog_circuits: Vec::new(),
            annotations: Vec::new(),
            dirac_ports: Vec::new(),
            clock_strata: Default::default(),
            field_wrangle: None,
            field_params: [0.0; 8],
            acoustic_emitters: Vec::new(),
            transport: Default::default(),
        };
        let mut env = SimEnv::new(spec).expect("SimEnv");

        let (nx, ny) = (8usize, 8usize);
        let complex = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).unwrap();
        let hs = HodgeStar::unit(&complex);
        let n = complex.n0;
        let k_mat = complex
            .assemble_laplacian_0(&hs.star1, Some(&vec![0.2; n]))
            .unwrap();
        let pde = GenericLinearProblem {
            k_mat,
            free_mask: vec![true; n],
            node_pos: complex
                .node_pos
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };
        let obs = GridDownsampleOperator::new(nx, ny, 4, ObservationModality::IrThermography);
        let f_nom = vec![0.4; n];
        let mut f_true = f_nom.clone();
        f_true[5 * nx + 5] += 10.0;
        let mut u_nom = vec![0.0; n];
        let mut u_true = vec![0.0; n];
        let accel = kerf_sim::accel::physics_accelerator();
        let mut tmp_cache = kerf_sim::accel::AmortizedDeflationCache::default();
        let mut ctx = kerf_sim::port_hamiltonian::AmortizedSolveCtx {
            accel: accel.as_ref(),
            cache: &mut tmp_cache,
            v_null: &[],
            local_precond: None,
            tol: 1e-13,
            max_iters: 600,
        };
        pde.solve_amortized(&f_nom, &mut u_nom, &mut ctx).unwrap();
        pde.solve_amortized(&f_true, &mut u_true, &mut ctx).unwrap();
        let mut y_obs = vec![0.0; obs.obs_dim()];
        obs.apply(&u_true, &mut y_obs).unwrap();

        let cfg = PhysicsWoodburyConfig::default();
        let r1 = env
            .run_real2sim_woodbury_update(&pde, (&f_nom, &u_nom), &obs, &y_obs, None, cfg.clone())
            .expect("first real2sim update");
        assert!(r1.pde_rel_residual < 1e-10);
        assert_eq!(r1.u_uncertainty.len(), n);
        let builds_after_1 = env.deflation_cache().builds;
        let hits_after_1 = env.deflation_cache().hits;
        assert_eq!(builds_after_1, 1);

        // Second call reuses the exact same cached deflation basis with zero new builds!
        let r2 = env
            .run_real2sim_woodbury_update(&pde, (&f_nom, &u_nom), &obs, &y_obs, None, cfg)
            .expect("second real2sim update");
        assert!(r2.pde_rel_residual < 1e-10);
        assert_eq!(env.deflation_cache().builds, 1);
        assert!(env.deflation_cache().hits > hits_after_1);

        // Verify declarative JSON Real2Sim on SimEnv (both source/irls_sparse & conductivity modes).
        let json_src = env
            .run_real2sim_json(&serde_json::json!({
                "mode": "source",
                "grid": [nx, ny],
                "robin_h": 0.2,
                "sensor": "grid_downsample",
                "stride": 4,
                "prior": "irls_sparse",
                "f_nom": f_nom,
                "u_nom": u_nom,
                "y_obs": y_obs,
            }))
            .expect("env.real2sim source JSON");
        assert!(json_src["pde_rel_residual"].as_f64().unwrap() < 1e-10);

        let json_cond = SimEnv::run_standalone_real2sim_json(&serde_json::json!({
            "mode": "conductivity",
            "grid": [nx, ny],
            "robin_h": 0.2,
            "sensor": "grid_downsample",
            "stride": 4,
            "f_nom": f_nom,
            "y_obs": y_obs,
            "gn_steps": 2,
        }))
        .expect("standalone real2sim conductivity JSON");
        assert!(json_cond["pde_rel_residual"].as_f64().unwrap() < 1e-10);
    }

    #[test]
    fn gate5_per_env_geode_and_glint_oracles_are_isolated_across_sim_and_vec_envs() {
        use kerf_sim::accel::{
            DeflationBasis, DimensionlessOperatorSpec, PhysicsAccelerator, SimSolveResult,
            SolverBackendKind, SolverDescriptor, ZeroModelAccelerator,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        struct SpyGeodeAccel {
            id: &'static str,
            calls: AtomicUsize,
        }
        impl PhysicsAccelerator for SpyGeodeAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: self.id.to_owned(),
                    name: self.id.to_owned(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".to_owned(),
                }
            }
            fn build_deflation_basis(
                &self,
                op: &DimensionlessOperatorSpec,
                v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<DeflationBasis>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let mode: Vec<f64> = (0..op.n).map(|i| ((i as f64) * 0.25).sin()).collect();
                Some(DeflationBasis::from_raw_columns(
                    op,
                    &[mode],
                    v_null,
                    1,
                    0.5,
                ))
            }
        }

        let spec = EnvSpec::from_world(
            "oracle_isolation",
            &kerf_model::world::World::default(),
            1.0,
        );

        let spy = Arc::new(SpyGeodeAccel {
            id: "test.spy.geode.env_a",
            calls: AtomicUsize::new(0),
        });
        let zm: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);

        let mut env_a = SimEnv::new(spec.clone()).expect("env_a").with_oracles(
            Some(Arc::clone(&spy) as Arc<dyn PhysicsAccelerator>),
            Some("auto".to_owned()),
        );
        let mut env_b = SimEnv::new(spec.clone())
            .expect("env_b")
            .with_oracles(Some(Arc::clone(&zm)), Some("off".to_owned()));

        assert_eq!(
            env_a.effective_physics_accelerator().descriptor().id,
            "test.spy.geode.env_a"
        );
        assert_eq!(
            env_b.effective_physics_accelerator().descriptor().id,
            "kerf.zero_model.physics"
        );
        assert_eq!(env_a.glint_mode(), Some("auto"));
        assert_eq!(env_a.active_glint_mode(), Some("auto"));
        assert_eq!(env_b.glint_mode(), Some("off"));
        assert_eq!(env_b.active_glint_mode(), None);

        // Build small PDE problem and confirm env_b uses ZeroModel (0 spy calls) while env_a uses Spy!
        let (nx, ny) = (6usize, 6usize);
        let complex = CellComplex::from_grid_2d(nx, ny, 0.2, 0.2).unwrap();
        let n = complex.n0;
        let hs = HodgeStar::unit(&complex);
        let k_mat = complex
            .assemble_laplacian_0(&hs.star1, Some(&vec![0.25; n]))
            .unwrap();
        let pde = GenericLinearProblem {
            k_mat,
            free_mask: vec![true; n],
            node_pos: complex
                .node_pos
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };
        let obs = GridDownsampleOperator::new(nx, ny, 2, ObservationModality::IrThermography);
        let f_nom = vec![0.5; n];
        let u_nom = vec![0.0; n];
        let y_obs = vec![0.2; obs.obs_dim()];
        let cfg = PhysicsWoodburyConfig::default();

        let _ = env_b
            .run_real2sim_woodbury_update(&pde, (&f_nom, &u_nom), &obs, &y_obs, None, cfg.clone())
            .expect("env_b real2sim");
        assert_eq!(
            spy.calls.load(Ordering::SeqCst),
            0,
            "env_b (ZeroModel) must not invoke env_a's custom GEODE accelerator"
        );

        let _ = env_a
            .run_real2sim_woodbury_update(&pde, (&f_nom, &u_nom), &obs, &y_obs, None, cfg)
            .expect("env_a real2sim");
        assert!(
            spy.calls.load(Ordering::SeqCst) >= 1,
            "env_a must invoke its injected per-env GEODE accelerator"
        );

        // VecSimEnv propagates per-batch oracles to every sub-environment cleanly.
        let vec_env = crate::env::VecSimEnv::new(spec, 3)
            .expect("vec_env")
            .with_oracles(Some(zm), Some("/tmp/custom_glint.kmdl".to_owned()));
        assert_eq!(
            vec_env.effective_physics_accelerator().descriptor().kind,
            SolverBackendKind::ZeroModel
        );
        assert_eq!(vec_env.glint_mode(), Some("/tmp/custom_glint.kmdl"));
        for sub in vec_env.envs() {
            assert_eq!(
                sub.effective_physics_accelerator().descriptor().kind,
                SolverBackendKind::ZeroModel
            );
            assert_eq!(sub.active_glint_mode(), Some("/tmp/custom_glint.kmdl"));
        }
    }
}
