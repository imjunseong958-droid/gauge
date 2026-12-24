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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations_path: Option<String>,
    #[serde(default)]
    pub annotation_count: usize,
    pub randomization: SampledRandomization,
    pub diffusion: DiffusionMetadata,
}

/// Summary returned by [`export_dataset_batch`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetExportReport {
    pub output_dir: PathBuf,
    pub episodes: usize,
    pub total_frames: usize,
    #[serde(default)]
    pub total_annotations: usize,
    pub info_path: PathBuf,
    pub episodes_meta_path: PathBuf,
    #[serde(default)]
    pub annotations_meta_path: PathBuf,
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
    export_dataset_batch_with_oracles(req, base_dir, None, None)
}

/// Rayon-parallel headless batch dataset export with optional per-export GEODE/GLINT oracle
/// overrides and automatic Flicks-indexed `AnnotationTable` emission.
pub fn export_dataset_batch_with_oracles(
    req: &DatasetExportRequest,
    base_dir: &Path,
    accel_override: Option<std::sync::Arc<dyn kerf_sim::accel::PhysicsAccelerator>>,
    glint_mode: Option<String>,
) -> Result<DatasetExportReport> {
    let episodes = req.episodes.max(1);
    let steps = req.steps_per_episode.max(1);
    let out_root = base_dir.join(&req.output_dir);
    std::fs::create_dir_all(out_root.join("meta"))
        .map_err(|e| EngineError::msg(format!("creating dataset meta dir: {e}")))?;
    std::fs::create_dir_all(out_root.join("data"))
        .map_err(|e| EngineError::msg(format!("creating dataset data dir: {e}")))?;
    std::fs::create_dir_all(out_root.join("annotations"))
        .map_err(|e| EngineError::msg(format!("creating dataset annotations dir: {e}")))?;
    if req.write_kpb2 {
        std::fs::create_dir_all(out_root.join("kpb2"))
            .map_err(|e| EngineError::msg(format!("creating dataset kpb2 dir: {e}")))?;
    }
    let emit_foley = req.write_foley_wav && (req.env.record_foley || !req.env.sensors.is_empty());
    if emit_foley {
        std::fs::create_dir_all(out_root.join("audio"))
            .map_err(|e| EngineError::msg(format!("creating dataset audio dir: {e}")))?;
    }

    let mut template_env = SimEnv::new(req.env.clone())?;
    if accel_override.is_some() || glint_mode.is_some() {
        template_env.set_oracles(accel_override, glint_mode);
    }
    let n_dof = template_env.articulation.q.len();

    let ep_results: Vec<Result<(EpisodeExportSummary, String)>> = (0..episodes)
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
                    "timestamp_flicks": step_res.obs.current_flicks,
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

            // Combine input UserControl annotations + auto-recorded physical event annotations
            // into one unified Flicks-indexed AnnotationTable per episode.
            let mut combined_records = env.spec.annotations.clone();
            if let Some(table) = env.recorded_annotations() {
                combined_records.extend(table.records.iter().cloned());
            }
            combined_records.sort_by_key(|a| a.t_flicks);
            let annotation_count = combined_records.len();
            let ann_table = kerf_model::world::AnnotationTable {
                records: combined_records.clone(),
            };
            let ann_rel = format!("annotations/episode_{ep:06}.jsonl");
            let ann_jsonl = ann_table.to_jsonl();
            std::fs::write(out_root.join(&ann_rel), &ann_jsonl)
                .map_err(|e| EngineError::msg(format!("writing `{ann_rel}`: {e}")))?;

            let mut agg_lines = String::new();
            for rec in &combined_records {
                let mut val: Value = serde_json::from_str(&rec.to_json())
                    .map_err(|e| EngineError::msg(format!("serializing annotation record: {e}")))?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("episode_index".to_owned(), serde_json::json!(ep));
                    obj.insert("seed".to_owned(), serde_json::json!(ep_seed));
                }
                agg_lines.push_str(&serde_json::to_string(&val).map_err(|e| {
                    EngineError::msg(format!("serializing aggregate annotation: {e}"))
                })?);
                agg_lines.push('\n');
            }

            Ok((
                EpisodeExportSummary {
                    episode_index: ep,
                    seed: ep_seed,
                    steps,
                    trajectory_path: traj_rel,
                    kpb2_paths,
                    exr_count,
                    foley_wav_path,
                    annotations_path: Some(ann_rel),
                    annotation_count,
                    randomization: env.sampled.clone(),
                    diffusion: env.spec.diffusion.clone(),
                },
                agg_lines,
            ))
        })
        .collect();

    let mut pairs = Vec::with_capacity(episodes);
    for r in ep_results {
        pairs.push(r?);
    }
    pairs.sort_by_key(|(s, _)| s.episode_index);
    let mut summaries = Vec::with_capacity(episodes);
    let mut all_annotations_buf = String::new();
    let mut total_annotations = 0usize;
    for (s, agg) in pairs {
        total_annotations += s.annotation_count;
        all_annotations_buf.push_str(&agg);
        summaries.push(s);
    }

    let episodes_meta_path = out_root.join("meta/episodes.jsonl");
    let mut ep_meta_buf = String::new();
    for s in &summaries {
        ep_meta_buf.push_str(
            &serde_json::to_string(s)
                .map_err(|e| EngineError::msg(format!("serializing episode summary: {e}")))?,
        );
        ep_meta_buf.push('\n');
    }
    std::fs::write(&episodes_meta_path, &ep_meta_buf)
        .map_err(|e| EngineError::msg(format!("writing episodes.jsonl: {e}")))?;

    let annotations_meta_path = out_root.join("meta/annotations.jsonl");
    std::fs::write(&annotations_meta_path, all_annotations_buf)
        .map_err(|e| EngineError::msg(format!("writing meta/annotations.jsonl: {e}")))?;
    let annotations_schema_path = out_root.join("meta/annotations_schema.json");
    let annotations_schema = serde_json::json!({
        "format": "kerf-annotation-table-v2",
        "time_unit": "flicks",
        "flicks_per_second": 705_600_000i64,
        "arrow_fields": [
            {"name": "episode_index", "type": "uint64", "nullable": false},
            {"name": "seed", "type": "uint64", "nullable": false},
            {"name": "id", "type": "utf8", "nullable": false},
            {"name": "domain", "type": "utf8", "nullable": false},
            {"name": "port", "type": "utf8", "nullable": false},
            {"name": "t_flicks", "type": "int64", "nullable": false},
            {"name": "duration_flicks", "type": "int64", "nullable": true},
            {"name": "interpolation", "type": "utf8", "nullable": false},
            {"name": "origin", "type": "utf8", "nullable": false},
            {"name": "value", "type": "utf8_json", "nullable": false},
            {"name": "tags", "type": "map<utf8,utf8>", "nullable": false},
        ],
    });
    std::fs::write(
        &annotations_schema_path,
        serde_json::to_string_pretty(&annotations_schema)
            .map_err(|e| EngineError::msg(format!("serializing annotations_schema.json: {e}")))?,
    )
    .map_err(|e| EngineError::msg(format!("writing annotations_schema.json: {e}")))?;

    let total_frames = episodes * steps;
    let info_path = out_root.join("meta/info.json");
    let info_json = serde_json::json!({
        "codebase_version": "kerf-dataset-v2",
        "compat": ["lerobot-v2", "rlds", "posterior-v2-kpb2", "kerf-annotation-table-v2"],
        "robot_name": req.env.name,
        "fps": req.env.fps,
        "flicks_per_second": 705_600_000i64,
        "total_episodes": episodes,
        "total_frames": total_frames,
        "total_annotations": total_annotations,
        "annotations_meta_path": "meta/annotations.jsonl",
        "annotations_schema_path": "meta/annotations_schema.json",
        "dof_count": n_dof,
        "features": {
            "observation.state": { "dtype": "float64", "shape": [n_dof * 2] },
            "action": { "dtype": "float64", "shape": [n_dof] },
            "timestamp_flicks": { "dtype": "int64", "shape": [1] },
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
        total_annotations,
        info_path,
        episodes_meta_path,
        annotations_meta_path,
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

static NEXT_ENV_GLINT_SESSION_ID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// Unique per-`SimEnv` GLINT optical session token: allocates a fresh ID on `new`, `Clone`, and
/// `rotate` so independent envs and parallel Rayon episodes never share causal optical state.
#[derive(Debug)]
pub(crate) struct EnvGlintSessionId(u64);

impl EnvGlintSessionId {
    pub(crate) fn new() -> Self {
        Self(NEXT_ENV_GLINT_SESSION_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }

    #[inline]
    pub(crate) fn id(&self) -> u64 {
        self.0
    }

    /// Replace this token with a fresh monotonic ID and return the previous ID for cache eviction.
    pub(crate) fn rotate(&mut self) -> u64 {
        let old = self.0;
        self.0 = NEXT_ENV_GLINT_SESSION_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        old
    }
}

impl Clone for EnvGlintSessionId {
    fn clone(&self) -> Self {
        Self::new()
    }
}

fn normalize_glint_mode(mode: Option<String>) -> Option<String> {
    mode.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
}

impl SimEnv {
    pub(crate) fn build_static_colliders_with_materials(
        &self,
    ) -> (Vec<kerf_sim::world::Collider>, Vec<(f64, f64)>) {
        let mut cols = Vec::with_capacity(1 + self.spec.static_planes.len());
        let mut mats = Vec::with_capacity(1 + self.spec.static_planes.len());
        if self.spec.ground_y.is_finite() {
            cols.push(kerf_sim::world::Collider::Plane {
                normal: [0.0, 1.0, 0.0],
                offset: self.spec.ground_y,
            });
            mats.push((0.6 * self.sampled.friction_scale, 0.2));
        }
        for pl in &self.spec.static_planes {
            let n = pl.domain.normal;
            let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            let (normal, offset) = if n_len > 1e-12 && n_len.is_finite() {
                (
                    [n[0] / n_len, n[1] / n_len, n[2] / n_len],
                    pl.domain.offset / n_len,
                )
            } else {
                ([0.0, 1.0, 0.0], pl.domain.offset)
            };
            cols.push(kerf_sim::world::Collider::Plane { normal, offset });
            mats.push((
                pl.domain.friction * self.sampled.friction_scale,
                pl.domain.restitution,
            ));
        }
        (cols, mats)
    }

    pub(crate) fn world_to_canonical_for_entity(
        &self,
        entity_id: u32,
        p_world: [f64; 3],
    ) -> [f64; 3] {
        if (2..200).contains(&entity_id) {
            let ji = (entity_id - 2) as usize;
            if let Some(pose) = self.articulation.link_poses().get(ji) {
                return pose.inverse().apply_point(p_world);
            }
        } else if (200..1000).contains(&entity_id) {
            let ei = ((entity_id - 200) / 64) as usize;
            let ji = ((entity_id - 200) % 64) as usize;
            if let Some(pose) = self
                .extra_articulations
                .get(ei)
                .and_then(|a| a.domain.link_poses().get(ji))
            {
                return pose.inverse().apply_point(p_world);
            }
        }
        if let Some(pi) = self.prop_ids.iter().position(|&id| id == entity_id)
            && let Some(body) = self.props.get(pi)
        {
            return body.pose.inverse().apply_point(p_world);
        }
        p_world
    }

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

/// Counts of physical domains baked into an animated OpenUSD stage by [`bake_sim_env_to_usd`].
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorldBakeDomainCounts {
    pub rigids: usize,
    pub articulations: usize,
    pub fractures: usize,
    pub fracture_shards: usize,
    pub cloths: usize,
    pub tet_fems: usize,
    pub rods: usize,
    pub fluids: usize,
    pub mpms: usize,
    #[serde(default)]
    pub chips: usize,
    #[serde(default)]
    pub acoustic_cavities: usize,
    #[serde(default)]
    pub acoustic_bodies: usize,
    #[serde(default)]
    pub analog_circuits: usize,
    #[serde(default)]
    pub cameras: usize,
}

/// Report returned by [`bake_sim_env_to_usd`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorldBakeReport {
    pub solver: String,
    pub frames: usize,
    pub fps: f64,
    pub piece_count: usize,
    pub min_y: f64,
    pub max_speed: f64,
    pub final_positions: Vec<[f64; 3]>,
    pub usd_out: Option<String>,
    pub usd_bytes: usize,
    pub gpu_accelerated: bool,
    pub foley_event_count: usize,
    pub domains_baked: WorldBakeDomainCounts,
}

fn cloth_spec_to_geo(
    spec: &kerf_sim::surface::SurfaceMeshSpec,
    positions: &[[f64; 3]],
) -> Result<kerf_geom::geo::GeoTable> {
    let mut geo = kerf_geom::geo::GeoTable::new();
    for &p in positions {
        geo.add_point(p)
            .map_err(|e| EngineError::msg(format!("cloth bake point: {e}")))?;
    }
    for &tri in spec.triangles() {
        geo.add_polygon(&tri)
            .map_err(|e| EngineError::msg(format!("cloth bake triangle: {e}")))?;
    }
    let _ = geo.compute_normals();
    Ok(geo)
}

/// Simulate a [`SimEnv`] for `frames` steps and bake ALL physical domains into an animated
/// Metric Y-Up OpenUSD (`.usda`) stage:
/// - RigidBody props (`Box`, `Sphere`, `Capsule`, `Cup`) with `xformOp:transform.timeSamples`,
/// - Articulations / URDFs as `UsdSkelRoot` + `UsdSkeleton` + `UsdSkelAnimation` + real visual mesh,
/// - Fracture worlds as `UsdXform` containers with per-shard `UsdMesh` + `TimeSampledMatrices`,
/// - Cloth & TetFEM as `UsdMesh` with per-frame `points.timeSamples`,
/// - CosseratRod as `UsdCurves` with per-frame `points.timeSamples`,
/// - Fluid as `.kvdb` sparse volumes + `UsdVolume` prims,
/// - MPM as reconstructed surface `UsdMesh` (falling back to proxy geometry when sparse).
pub fn bake_sim_env_to_usd(
    spec: EnvSpec,
    frames: usize,
    seed: u64,
    resolved_out: Option<&Path>,
) -> Result<WorldBakeReport> {
    use kerf_interchange::usd::{
        sanitize_ident, write_usda, UpAxis, UsdCurves, UsdMaterial, UsdMesh, UsdPrim,
        UsdSkelAnimation, UsdSkelRoot, UsdSkeleton, UsdStage, UsdTransform, UsdVolume, UsdXform,
    };

    type MatrixTrack = Vec<(f64, [[f64; 4]; 4])>;
    type PointsTrack = Vec<(f64, Vec<[f64; 3]>)>;

    let fps = spec.fps.max(1.0);
    let stage_name = sanitize_ident(&spec.name);
    let mut env = SimEnv::new(spec)?;
    let _initial_obs = env.reset(seed, None)?;

    let has_primary_art = !env.spec.articulations.is_empty();

    let prop_count = env.props.len();
    let mut prop_samples: Vec<MatrixTrack> = vec![Vec::with_capacity(frames + 1); prop_count];

    let art_count = usize::from(has_primary_art) + env.extra_articulations.len();
    let mut art_trajs: Vec<Vec<(f64, Vec<f64>)>> = vec![Vec::with_capacity(frames + 1); art_count];

    let (_n_fractures, n_cloths, n_tets, n_rods, n_fluids, n_mpms) = env
        .multiphysics
        .as_ref()
        .map(|mp| {
            (
                mp.fractures.len(),
                mp.cloths.len(),
                mp.tet_bodies.len(),
                mp.rods.len(),
                mp.fluids.len(),
                mp.mpms.len(),
            )
        })
        .unwrap_or((0, 0, 0, 0, 0, 0));

    let mut fracture_tracks: Vec<Vec<MatrixTrack>> = env
        .multiphysics
        .as_ref()
        .map(|mp| {
            mp.fractures
                .iter()
                .map(|fw| vec![Vec::with_capacity(frames + 1); fw.domain.pieces.len()])
                .collect()
        })
        .unwrap_or_default();
    let mut cloth_tracks: Vec<PointsTrack> = vec![Vec::with_capacity(frames + 1); n_cloths];
    let mut tet_tracks: Vec<PointsTrack> = vec![Vec::with_capacity(frames + 1); n_tets];
    let mut rod_tracks: Vec<PointsTrack> = vec![Vec::with_capacity(frames + 1); n_rods];
    let mut fluid_tracks: Vec<Vec<(f64, String)>> = vec![Vec::with_capacity(frames + 1); n_fluids];
    let mut kvdb_files: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let mut mpm_com_tracks: Vec<Vec<(f64, [f64; 3])>> =
        vec![Vec::with_capacity(frames + 1); n_mpms];
    let mut cam_tracks: Vec<MatrixTrack> =
        vec![Vec::with_capacity(frames + 1); env.spec.cameras.len()];

    let mut record_frame = |frame_idx: usize, env: &SimEnv| -> Result<()> {
        let tc = frame_idx as f64;
        for (i, body) in env.props.iter().enumerate() {
            if let Some(track) = prop_samples.get_mut(i) {
                let q = body.pose.rot;
                track.push((
                    tc,
                    UsdTransform::matrix_from_se3(body.pose.trans, [q.x, q.y, q.z, q.w]),
                ));
            }
        }
        let mut art_slot = 0usize;
        if has_primary_art {
            if let Some(traj) = art_trajs.get_mut(art_slot) {
                traj.push((tc, env.articulation.q.clone()));
            }
            art_slot += 1;
        }
        for extra in &env.extra_articulations {
            if let Some(traj) = art_trajs.get_mut(art_slot) {
                traj.push((tc, extra.domain.q.clone()));
            }
            art_slot += 1;
        }
        for (ci, pose) in env.resolved_camera_poses().into_iter().enumerate() {
            if let Some(track) = cam_tracks.get_mut(ci) {
                let q = pose.rot;
                track.push((
                    tc,
                    UsdTransform::matrix_from_se3(pose.trans, [q.x, q.y, q.z, q.w]),
                ));
            }
        }
        if let Some(ref mp) = env.multiphysics {
            for (fi, fw_named) in mp.fractures.iter().enumerate() {
                if let Some(shard_tracks) = fracture_tracks.get_mut(fi) {
                    for (pi, piece) in fw_named.domain.pieces.iter().enumerate() {
                        if let Some(track) = shard_tracks.get_mut(pi) {
                            let q = piece.pose.rot;
                            track.push((
                                tc,
                                UsdTransform::matrix_from_se3(
                                    piece.pose.trans,
                                    [q.x, q.y, q.z, q.w],
                                ),
                            ));
                        }
                    }
                }
            }
            for (ci, cloth_named) in mp.cloths.iter().enumerate() {
                if let Some(track) = cloth_tracks.get_mut(ci) {
                    track.push((tc, cloth_named.domain.state.positions.clone()));
                }
            }
            for (ti, tet_named) in mp.tet_bodies.iter().enumerate() {
                if let Some(track) = tet_tracks.get_mut(ti) {
                    let (tspec, tstate) = &tet_named.domain;
                    if let Ok(geo) = tspec.to_geo_table(tstate) {
                        track.push((tc, geo.positions));
                    }
                }
            }
            for (ri, rod_named) in mp.rods.iter().enumerate() {
                if let Some(track) = rod_tracks.get_mut(ri) {
                    track.push((tc, rod_named.domain.positions.clone()));
                }
            }
            for (fi, fluid_named) in mp.fluids.iter().enumerate() {
                let (sparse_rho, sparse_temp) =
                    fluid_named.domain.grid.extract_sparse_volumes(1e-3);
                if sparse_rho.active_block_count() == 0 && sparse_temp.active_block_count() == 0 {
                    continue;
                }
                let fid = sanitize_ident(&fluid_named.id);
                let kvdb_filename = format!("{fid}_fluid_{frame_idx:04}.kvdb");
                if let Some(target) = resolved_out {
                    let mut archive = kerf_interchange::kvdb::KvdbArchive::new();
                    archive.insert("density", sparse_rho);
                    archive.insert("temperature", sparse_temp);
                    let kvdb_bytes = kerf_interchange::kvdb::write_kvdb(&archive).map_err(|e| {
                        EngineError::msg(format!("encoding fluid kvdb `{fid}`: {e}"))
                    })?;
                    let kvdb_abs = target
                        .parent()
                        .unwrap_or(Path::new("."))
                        .join(&kvdb_filename);
                    kvdb_files.push((kvdb_abs, kvdb_bytes));
                }
                if let Some(track) = fluid_tracks.get_mut(fi) {
                    track.push((tc, kvdb_filename));
                }
            }
            for (mi, mpm_named) in mp.mpms.iter().enumerate() {
                let pts = mpm_named.domain.particles();
                if !pts.is_empty()
                    && let Some(track) = mpm_com_tracks.get_mut(mi)
                {
                    let inv_n = 1.0 / pts.len() as f64;
                    let mut com = [0.0f64; 3];
                    for p in pts {
                        com[0] += p.pos[0] * inv_n;
                        com[1] += p.pos[1] * inv_n;
                        com[2] += p.pos[2] * inv_n;
                    }
                    track.push((tc, com));
                }
            }
        }
        Ok(())
    };

    record_frame(0, &env)?;

    let mut min_y = f64::INFINITY;
    let mut max_speed = 0.0f64;
    let zero_action = EnvAction {
        values: vec![0.0; env.articulation.q.len()],
    };
    for f in 1..=frames {
        let step_res = env.step(&zero_action)?;
        record_frame(f, &env)?;
        for body in &env.props {
            min_y = min_y.min(body.pose.trans[1]);
            let v = body.twist.v;
            max_speed = max_speed.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
        }
        for lp in &step_res.obs.link_poses {
            min_y = min_y.min(lp.pos[1]);
        }
    }
    drop(record_frame);
    if !min_y.is_finite() {
        min_y = 0.0;
    }

    let mut stage = UsdStage::new(stage_name);
    stage.up_axis = UpAxis::Y;
    stage.meters_per_unit = 1.0;
    stage.fps = fps;
    stage.start_frame = Some(0.0);
    stage.end_frame = Some(frames as f64);

    let mut counts = WorldBakeDomainCounts::default();

    // 1. RigidBody props (Box, Sphere, Capsule, Cup)
    for (idx, (prop_spec, samples)) in env.spec.props.iter().zip(prop_samples).enumerate() {
        let geo = env.prop_meshes.get(idx).cloned().unwrap_or_default();
        let mat_name = format!("Mat_{idx}_{}", sanitize_ident(&prop_spec.name));
        stage.materials.push(UsdMaterial {
            name: mat_name.clone(),
            diffuse_color: prop_spec.color,
            roughness: 0.45,
            metallic: 0.0,
            opacity: 1.0,
            emissive_color: None,
            ior: 1.5,
        });
        let mut mesh = UsdMesh::from_geo(sanitize_ident(&prop_spec.name), geo);
        mesh.transform = UsdTransform::TimeSampledMatrices(samples);
        mesh.material_binding = Some(stage.material_path(&mat_name));
        stage.children.push(UsdPrim::Mesh(mesh));
        counts.rigids += 1;
    }

    // 2. Articulations / URDFs (`UsdSkelRoot` + `UsdSkeleton` + `UsdSkelAnimation` + real mesh)
    let mut art_iter_idx = 0usize;
    if has_primary_art {
        let art_id = sanitize_ident(&env.primary_articulation_id);
        let anim = UsdSkelAnimation::from_trajectory(
            format!("{art_id}_anim"),
            &env.articulation.skeleton,
            &art_trajs[art_iter_idx],
        );
        let meshes = if env.rest_robot_geo.point_count() > 0 {
            vec![UsdMesh::from_geo(
                format!("{art_id}_mesh"),
                env.rest_robot_geo.clone(),
            )]
        } else {
            Vec::new()
        };
        stage.children.push(UsdPrim::SkelRoot(UsdSkelRoot {
            name: art_id,
            transform: UsdTransform::Identity,
            skeleton: UsdSkeleton::from_skeleton(&env.articulation.skeleton),
            animation: Some(anim),
            meshes,
        }));
        art_iter_idx += 1;
        counts.articulations += 1;
    }
    for (ei, extra) in env.extra_articulations.iter().enumerate() {
        let art_id = sanitize_ident(&extra.id);
        let anim = UsdSkelAnimation::from_trajectory(
            format!("{art_id}_anim"),
            &extra.domain.skeleton,
            &art_trajs[art_iter_idx],
        );
        let meshes = env
            .extra_rest_robot_geos
            .get(ei)
            .filter(|g| g.point_count() > 0)
            .map(|g| vec![UsdMesh::from_geo(format!("{art_id}_mesh"), g.clone())])
            .unwrap_or_default();
        stage.children.push(UsdPrim::SkelRoot(UsdSkelRoot {
            name: art_id,
            transform: UsdTransform::Identity,
            skeleton: UsdSkeleton::from_skeleton(&extra.domain.skeleton),
            animation: Some(anim),
            meshes,
        }));
        art_iter_idx += 1;
        counts.articulations += 1;
    }

    // 3..7. Coupled Multiphysics domains (Fracture, Cloth, TetFEM, CosseratRod, Fluid, MPM)
    if let Some(ref mp) = env.multiphysics {
        // 3. Fracture (`UsdXform` + per-shard `UsdMesh` with `TimeSampledMatrices`)
        for (fi, fw_named) in mp.fractures.iter().enumerate() {
            let mut xform = UsdXform::new(format!("Fracture_{}", sanitize_ident(&fw_named.id)));
            let shard_geos = env.fracture_shard_meshes.get(fi);
            let shard_tracks = fracture_tracks.get(fi);
            for (pi, piece) in fw_named.domain.pieces.iter().enumerate() {
                let geo = shard_geos
                    .and_then(|v| v.get(pi))
                    .filter(|g| g.point_count() > 0)
                    .cloned()
                    .unwrap_or_else(|| {
                        let d = (piece.bounding_radius * 2.0).max(0.02);
                        kerf_geom::sop::seed_box([d, d, d], [1, 1, 1]).unwrap_or_default()
                    });
                let mut mesh = UsdMesh::from_geo(format!("Shard_{pi}"), geo);
                if let Some(track) = shard_tracks.and_then(|v| v.get(pi)) {
                    mesh.transform = UsdTransform::TimeSampledMatrices(track.clone());
                }
                xform.children.push(UsdPrim::Mesh(mesh));
                counts.fracture_shards += 1;
            }
            stage.children.push(UsdPrim::Xform(xform));
            counts.fractures += 1;
        }

        // 4. Cloth (`UsdMesh` with `points.timeSamples`)
        for (ci, cloth_named) in mp.cloths.iter().enumerate() {
            let init_pts = cloth_tracks
                .get(ci)
                .and_then(|t| t.first())
                .map(|(_, p)| p.as_slice())
                .unwrap_or(&cloth_named.domain.state.positions);
            if let Ok(geo) = cloth_spec_to_geo(&cloth_named.domain.spec, init_pts) {
                let mut mesh =
                    UsdMesh::from_geo(format!("Cloth_{}", sanitize_ident(&cloth_named.id)), geo);
                if let Some(track) = cloth_tracks.get(ci) {
                    mesh.points_time_samples = track.clone();
                }
                stage.children.push(UsdPrim::Mesh(mesh));
                counts.cloths += 1;
            }
        }

        // 5. TetFEM (`UsdMesh` with `points.timeSamples`)
        for (ti, tet_named) in mp.tet_bodies.iter().enumerate() {
            let (tspec, tstate) = &tet_named.domain;
            if let Ok(geo) = tspec.to_geo_table(tstate) {
                let mut mesh =
                    UsdMesh::from_geo(format!("TetFem_{}", sanitize_ident(&tet_named.id)), geo);
                if let Some(track) = tet_tracks.get(ti) {
                    mesh.points_time_samples = track.clone();
                }
                stage.children.push(UsdPrim::Mesh(mesh));
                counts.tet_fems += 1;
            }
        }

        // 6. CosseratRod (`UsdCurves` with `points.timeSamples`)
        for (ri, rod_named) in mp.rods.iter().enumerate() {
            if let Ok(geo) = rod_named.domain.to_geo_table() {
                let mut curves =
                    UsdCurves::from_geo(format!("Rod_{}", sanitize_ident(&rod_named.id)), geo);
                if let Some(track) = rod_tracks.get(ri) {
                    curves.points_time_samples = track.clone();
                }
                stage.children.push(UsdPrim::Curves(curves));
                counts.rods += 1;
            }
        }

        // 7. Fluid (per-frame `.kvdb` sparse volume sequence + canonical `{fid}_fluid.kvdb`
        // fallback + `UsdVolume` `filePath.timeSamples`)
        for (fi, fluid_named) in mp.fluids.iter().enumerate() {
            let Some(track) = fluid_tracks.get(fi).filter(|t| !t.is_empty()) else {
                continue;
            };
            let fid = sanitize_ident(&fluid_named.id);
            let default_kvdb = format!("{fid}_fluid.kvdb");
            if let Some(target) = resolved_out
                && let Some((_, last_name)) = track.last()
            {
                let parent = target.parent().unwrap_or(Path::new("."));
                let last_abs = parent.join(last_name);
                if let Some((_, bytes)) = kvdb_files.iter().rfind(|(p, _)| *p == last_abs) {
                    kvdb_files.push((parent.join(&default_kvdb), bytes.clone()));
                }
            }
            let cfg = &fluid_named.domain.grid.cfg;
            let lo = [
                cfg.origin[0] as f64,
                cfg.origin[1] as f64,
                cfg.origin[2] as f64,
            ];
            let vs = cfg.voxel_size as f64;
            let hi = [
                lo[0] + cfg.dims[0] as f64 * vs,
                lo[1] + cfg.dims[1] as f64 * vs,
                lo[2] + cfg.dims[2] as f64 * vs,
            ];
            stage.children.push(UsdPrim::Volume(UsdVolume {
                name: format!("Fluid_{fid}_density"),
                file_path: default_kvdb.clone(),
                file_path_time_samples: track.clone(),
                grid_name: "density".to_owned(),
                voxel_size: vs,
                extent: [lo, hi],
                transform: UsdTransform::Identity,
            }));
            stage.children.push(UsdPrim::Volume(UsdVolume {
                name: format!("Fluid_{fid}_temperature"),
                file_path: default_kvdb,
                file_path_time_samples: track.clone(),
                grid_name: "temperature".to_owned(),
                voxel_size: vs,
                extent: [lo, hi],
                transform: UsdTransform::Identity,
            }));
            counts.fluids += 1;
        }

        // 8. MPM reconstructed surface `UsdMesh` with per-frame COM `TimeSampledMatrices`
        for (mi, mpm_named) in mp.mpms.iter().enumerate() {
            let mpm = &mpm_named.domain;
            if mpm.particles().is_empty() {
                continue;
            }
            let vox = (mpm.config().voxel_size * 0.9).max(0.02);
            let rad = (vox * 1.35).max(0.025);
            let surf = mpm
                .reconstruct_surface_geo(vox, rad)
                .ok()
                .filter(|g| g.point_count() > 0)
                .or_else(|| {
                    let mut lo = [f64::INFINITY; 3];
                    let mut hi = [f64::NEG_INFINITY; 3];
                    for p in mpm.particles() {
                        for k in 0..3 {
                            lo[k] = lo[k].min(p.pos[k]);
                            hi[k] = hi[k].max(p.pos[k]);
                        }
                    }
                    let size = [
                        (hi[0] - lo[0]).max(0.04),
                        (hi[1] - lo[1]).max(0.04),
                        (hi[2] - lo[2]).max(0.04),
                    ];
                    let center = [
                        0.5 * (lo[0] + hi[0]),
                        0.5 * (lo[1] + hi[1]),
                        0.5 * (lo[2] + hi[2]),
                    ];
                    kerf_geom::sop::seed_box(size, [1, 1, 1]).ok().map(|mut g| {
                        for pos in &mut g.positions {
                            pos[0] += center[0];
                            pos[1] += center[1];
                            pos[2] += center[2];
                        }
                        g
                    })
                });
            if let Some(mut geo) = surf {
                let mut transform = UsdTransform::Identity;
                if let Some(com_track) = mpm_com_tracks.get(mi).filter(|t| !t.is_empty()) {
                    let final_com = com_track.last().map(|(_, c)| *c).unwrap_or([0.0; 3]);
                    for pos in &mut geo.positions {
                        pos[0] -= final_com[0];
                        pos[1] -= final_com[1];
                        pos[2] -= final_com[2];
                    }
                    let mats: MatrixTrack = com_track
                        .iter()
                        .map(|&(tc, c)| {
                            (tc, UsdTransform::matrix_from_se3(c, [0.0, 0.0, 0.0, 1.0]))
                        })
                        .collect();
                    transform = UsdTransform::TimeSampledMatrices(mats);
                }
                let mut mesh =
                    UsdMesh::from_geo(format!("Mpm_{}", sanitize_ident(&mpm_named.id)), geo);
                mesh.transform = transform;
                stage.children.push(UsdPrim::Mesh(mesh));
                counts.mpms += 1;
            }
        }

        // 9. Chip/EM CochainField domains (`UsdMesh` bounding die with peak temp / Joule metadata)
        for chip_named in &mp.chip_fields {
            let chip = &chip_named.domain;
            let vs = chip.config.voxel_size.max(1e-5);
            let size = [
                (chip.config.dims[0].max(1) as f64) * vs,
                (chip.config.dims[1].max(1) as f64) * vs,
                (chip.config.dims[2].max(1) as f64) * vs,
            ];
            let center = [
                chip.config.origin[0] + 0.5 * size[0],
                chip.config.origin[1] + 0.5 * size[1],
                chip.config.origin[2] + 0.5 * size[2],
            ];
            if let Ok(mut geo) = kerf_geom::sop::seed_box(size, [1, 1, 1]) {
                for p in &mut geo.positions {
                    p[0] += center[0];
                    p[1] += center[1];
                    p[2] += center[2];
                }
                let peak_t = chip
                    .temperature_field()
                    .iter()
                    .copied()
                    .fold(chip.config.ambient_temp_k, f64::max);
                geo.detail_attrs.insert(
                    "chip_peak_temp_k".to_owned(),
                    kerf_geom::geo::AttrValue::Float(peak_t),
                );
                let mesh =
                    UsdMesh::from_geo(format!("Chip_{}", sanitize_ident(&chip_named.id)), geo);
                stage.children.push(UsdPrim::Mesh(mesh));
                counts.chips += 1;
            }
        }

        // 10. AcousticCavity, AcousticBody, and AnalogCircuit domains
        for cav_named in &mp.acoustic_cavities {
            let ext = cav_named.domain.grid.extents_m();
            let orig = cav_named.domain.grid.origin_m;
            if let Ok(mut geo) = kerf_geom::sop::seed_box(ext, [1, 1, 1]) {
                for p in &mut geo.positions {
                    p[0] += orig[0] + 0.5 * ext[0];
                    p[1] += orig[1] + 0.5 * ext[1];
                    p[2] += orig[2] + 0.5 * ext[2];
                }
                geo.detail_attrs.insert(
                    "air_cells".to_owned(),
                    kerf_geom::geo::AttrValue::Float(cav_named.domain.air_cell_count() as f64),
                );
                let mesh = UsdMesh::from_geo(
                    format!("AcousticCavity_{}", sanitize_ident(&cav_named.id)),
                    geo,
                );
                stage.children.push(UsdPrim::Mesh(mesh));
                counts.acoustic_cavities += 1;
            }
        }
        for ab_named in &mp.acoustic_bodies {
            let mut xf = UsdXform::new(format!("AcousticBody_{}", sanitize_ident(&ab_named.id)));
            let p = ab_named.domain.pose;
            let q = p.rot;
            xf.transform =
                UsdTransform::Matrix(UsdTransform::matrix_from_se3(p.trans, [q.x, q.y, q.z, q.w]));
            stage.children.push(UsdPrim::Xform(xf));
            counts.acoustic_bodies += 1;
        }
        for ac_named in &mp.analog_circuits {
            let mut xf = UsdXform::new(format!("AnalogCircuit_{}", sanitize_ident(&ac_named.id)));
            let p = ac_named.domain.pose;
            let q = p.rot;
            xf.transform =
                UsdTransform::Matrix(UsdTransform::matrix_from_se3(p.trans, [q.x, q.y, q.z, q.w]));
            stage.children.push(UsdPrim::Xform(xf));
            counts.analog_circuits += 1;
        }
    }

    // 11. World Cameras (`UsdCamera` with per-frame `TimeSampledMatrices`)
    let cam_poses = env.resolved_camera_poses();
    for (ci, cam) in env.spec.cameras.iter().enumerate() {
        let pose = cam_poses
            .get(ci)
            .copied()
            .unwrap_or(kerf_geom::lie::Se3::IDENTITY);
        let q = pose.rot;
        let fov_rad = cam.fov_y_deg.clamp(5.0, 150.0).to_radians();
        let v_ap = 24.0;
        let focal = (0.5 * v_ap) / (0.5 * fov_rad).tan();
        let aspect = (cam.width.max(1) as f64) / (cam.height.max(1) as f64);
        let transform = match cam_tracks.get(ci) {
            Some(track) if track.len() > 1 => UsdTransform::TimeSampledMatrices(track.clone()),
            _ => UsdTransform::Matrix(UsdTransform::matrix_from_se3(
                pose.trans,
                [q.x, q.y, q.z, q.w],
            )),
        };
        stage
            .children
            .push(UsdPrim::Camera(kerf_interchange::usd::UsdCamera {
                name: format!("Camera_{}", sanitize_ident(&cam.name)),
                focal_length_mm: focal,
                horizontal_aperture_mm: v_ap * aspect,
                vertical_aperture_mm: v_ap,
                clipping_range: [0.05, 1000.0],
                transform,
            }));
        counts.cameras += 1;
    }

    let mut usd_bytes = 0usize;
    let usd_out = if let Some(target) = resolved_out {
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                EngineError::msg(format!(
                    "creating output directory {}: {e}",
                    parent.display()
                ))
            })?;
        }
        for (kvdb_path, bytes) in kvdb_files {
            std::fs::write(&kvdb_path, bytes).map_err(|e| {
                EngineError::msg(format!("writing fluid kvdb {}: {e}", kvdb_path.display()))
            })?;
        }
        let usda = write_usda(&stage);
        usd_bytes = usda.len();
        std::fs::write(target, usda)
            .map_err(|e| EngineError::msg(format!("writing USD bake {}: {e}", target.display())))?;
        Some(target.to_string_lossy().into_owned())
    } else {
        None
    };

    let final_positions: Vec<[f64; 3]> = env.props.iter().map(|b| b.pose.trans).collect();
    let piece_count = counts.rigids
        + counts.articulations
        + counts.fracture_shards
        + counts.cloths
        + counts.tet_fems
        + counts.rods
        + counts.fluids
        + counts.mpms;
    Ok(WorldBakeReport {
        solver: "world_bake".to_owned(),
        frames,
        fps,
        piece_count,
        min_y,
        max_speed,
        final_positions,
        usd_out,
        usd_bytes,
        gpu_accelerated: false,
        foley_event_count: env.foley_events().len(),
        domains_baked: counts,
    })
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

    #[test]
    fn p2_animated_usd_export_and_sensor_pose_annotations() {
        use kerf_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
        use kerf_geom::lie::Se3;
        use kerf_model::world::{
            AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ControlAnnotation,
            EmitterDecl, EmitterKind, FluidAdvectionDecl, FluidTurbulenceDecl, MpmIntegratorDecl,
            MpmMaterialDecl, PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind, World,
        };

        let box_graph = GeoGraphSpec {
            nodes: vec![GeoNode {
                id: "box".to_owned(),
                op: GeoOp::SeedBox {
                    size: [0.2, 0.2, 0.2],
                    divs: [1, 1, 1],
                },
            }],
            output: "box".to_owned(),
        };

        // 1. Animated Camera + Fluid + MPM USD export emits timeSamples and per-frame .kvdb files.
        let mut world = World::metric_y_up();
        world.physics = Some(Box::new(PhysicsSystem {
            ground_y: Some(0.0),
            domains: vec![
                PhysicsDomainSpec::Fluid {
                    id: "smoke".to_owned(),
                    dims: [8, 8, 8],
                    voxel_size: 0.1,
                    origin: [-0.4, 0.0, -0.4],
                    buoyancy_beta: 1.5,
                    vorticity_confinement: 0.2,
                    field_wrangle: None,
                    advection: FluidAdvectionDecl::MacCormack,
                    turbulence: FluidTurbulenceDecl::LegacyVorticity,
                    open_top: true,
                    use_mgpcg: true,
                    density_dissipation: None,
                    temperature_cooling: None,
                },
                PhysicsDomainSpec::Mpm {
                    id: "sand".to_owned(),
                    graph: box_graph,
                    material: MpmMaterialDecl::Liquid {
                        bulk_modulus: 300.0,
                        gamma: 3.0,
                        viscosity: 0.04,
                    },
                    dims: [10, 10, 10],
                    voxel_size: 0.1,
                    origin: [-0.5, -0.5, -0.5],
                    density: 1000.0,
                    field_wrangle: None,
                    particle_spacing: None,
                    initial_velocity: [0.0; 3],
                    integrator: MpmIntegratorDecl::ExplicitApic,
                    flip_ratio: 0.0,
                    boundary_friction: None,
                    cfl: None,
                },
                PhysicsDomainSpec::ChipCochainField {
                    id: "die0".to_owned(),
                    axiom_mask: kerf_sim::accel::AxiomMask::CHIP_PDE.0,
                    dims: [4, 4, 1],
                    voxel_size: 0.01,
                    origin: [0.0, 0.0, 0.0],
                },
            ],
            sensors: vec![
                SensorDecl {
                    id: "cam0".to_owned(),
                    kind: SensorKind::Camera,
                    pose: Se3::from_translation([0.0, 1.0, 3.0]),
                    mount_domain: None,
                    width: Some(32),
                    height: Some(24),
                    fov_y_deg: Some(48.0),
                },
                SensorDecl {
                    id: "mic0".to_owned(),
                    kind: SensorKind::AcousticMic,
                    pose: Se3::from_translation([0.0, 1.0, 2.0]),
                    mount_domain: None,
                    width: None,
                    height: None,
                    fov_y_deg: None,
                },
            ],
            emitters: vec![EmitterDecl {
                id: "plume_src".to_owned(),
                kind: EmitterKind::FluidSmoke,
                position: [0.0, 0.2, 0.0],
                velocity: [0.0, 0.8, 0.0],
                intensity: 6.0,
                radius: Some(0.15),
                freq_hz: None,
            }],
            annotations: vec![
                ControlAnnotation {
                    id: "move_cam".to_owned(),
                    domain: "cam0".to_owned(),
                    port: "se3_pose".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(kerf_model::time::FLICKS_PER_SECOND),
                    value: AnnotationValue::Se3Spline(vec![
                        (0, Se3::from_translation([1.5, 2.0, 4.0])),
                        (
                            kerf_model::time::FLICKS_PER_SECOND,
                            Se3::from_translation([2.5, 2.0, 4.0]),
                        ),
                    ]),
                    interpolation: AnnotationInterpolation::Linear,
                    origin: AnnotationOrigin::UserControl,
                    tags: Default::default(),
                },
                ControlAnnotation {
                    id: "move_mic".to_owned(),
                    domain: "mic0".to_owned(),
                    port: "se3_pose".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(kerf_model::time::FLICKS_PER_SECOND),
                    value: AnnotationValue::Se3Spline(vec![(
                        0,
                        Se3::from_translation([2.5, 1.2, -1.0]),
                    )]),
                    interpolation: AnnotationInterpolation::StepZoh,
                    origin: AnnotationOrigin::UserControl,
                    tags: Default::default(),
                },
                ControlAnnotation {
                    id: "chip_ctrl".to_owned(),
                    domain: "die0".to_owned(),
                    port: "heat_flux".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(kerf_model::time::FLICKS_PER_SECOND),
                    value: AnnotationValue::Scalar(0.0),
                    interpolation: AnnotationInterpolation::StepZoh,
                    origin: AnnotationOrigin::UserControl,
                    tags: Default::default(),
                },
            ],
            ..Default::default()
        }));

        let mut env = SimEnv::from_world("p2_scene", &world, 1.0, 42).expect("from_world");
        let chip_spec = &env.spec.chip_fields[0].domain;
        assert_eq!(
            chip_spec.drive_current_a, 0.0,
            "annotated chip must not receive hardcoded default drive_current_a"
        );
        assert_eq!(
            chip_spec.drive_edge_current_a, 0.0,
            "annotated chip must not receive hardcoded default drive_edge_current_a"
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let usd_path = dir.path().join("scene.usda");
        let rep = bake_sim_env_to_usd(env.spec.clone(), 2, 42, Some(&usd_path)).expect("bake_usd");
        assert_eq!(rep.domains_baked.fluids, 1);
        assert_eq!(rep.domains_baked.mpms, 1);
        assert_eq!(rep.domains_baked.cameras, 1);

        let usda = std::fs::read_to_string(&usd_path).expect("read usda");
        assert!(
            usda.contains("asset filePath.timeSamples = {"),
            "Fluid UsdVolume must emit filePath.timeSamples:\n{usda}"
        );
        assert!(
            dir.path().join("smoke_fluid_0001.kvdb").is_file()
                && dir.path().join("smoke_fluid_0002.kvdb").is_file(),
            "Per-frame fluid .kvdb sequence must be written alongside .usda"
        );
        let vols = kerf_interchange::usd::read_usda_volumes(&usda).expect("read_usda_volumes");
        assert!(
            vols.iter().any(|v| v.file_path_time_samples.len() >= 2),
            "read_usda_volumes must roundtrip filePath.timeSamples: {vols:?}"
        );
        assert!(
            usda.contains("def Camera \"Camera_cam0\"")
                && usda.contains("matrix4d xformOp:transform.timeSamples = {"),
            "Camera and MPM must emit animated TimeSampledMatrices:\n{usda}"
        );

        // 2. AcousticMic se3_pose annotation overrides resolved_mic_poses.
        let _ = env.step(&EnvAction { values: Vec::new() }).expect("step");
        let mic_poses = crate::sensors_foley::resolved_mic_poses(&env);
        assert_eq!(mic_poses.len(), 1);
        assert!(
            (mic_poses[0].trans[0] - 2.5).abs() < 1e-6
                && (mic_poses[0].trans[1] - 1.2).abs() < 1e-6
                && (mic_poses[0].trans[2] + 1.0).abs() < 1e-6,
            "AcousticMic se3_pose annotation must override mic pose: {:?}",
            mic_poses[0].trans
        );
    }
}
