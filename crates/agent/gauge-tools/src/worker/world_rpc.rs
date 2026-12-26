//! Layer-1 `World` -> persistent worker RPC handlers:
//! - `env.create_from_world`: lower `.gauge` `World` directly into a resident `SimEnv`
//! - `env.vec_create_from_world`: lower `.gauge` `World` directly into a resident `VecSimEnv` (+ optional SHM)
//! - `world.optimize`: run bi-level differentiable 4D inverse design + `ControlAnnotation`/acoustic adjoint optimization
//! - `world.bake`: step a `.gauge` `World` for `N` frames and export an animated all-domain OpenUSD `.usda` stage
//! - `world.export_dataset`: run Rayon-parallel headless batch rollouts with Flicks auto-annotations & `.gpb2`

use std::path::{Path, PathBuf};

use gauge_engine::world::env::{
    bake_sim_env_to_usd, export_dataset_batch_with_oracles, ActionMode, BatchPolicySpec,
    CameraAovFrame, DatasetExportRequest, DomainRandomizationSpec, EnvSpec, EpisodeHoldoutSpec,
    SimEnv, VecSimEnv,
};
use gauge_engine::world::scene_glb::{
    run_control_annotation_optimize_for_world_with_oracles, run_scene_request,
    ControlAnnotationOptimizeRequest, SceneRequest,
};
use gauge_model::world::{PhysicsDomainSpec, SpatialFrame, World};
use gauge_model::Catalog;
use serde_json::{json, Map, Value};

use crate::{GaugeMcpRouter, McpCode, McpError};

use super::{
    check_worker_write_paths, env_sessions, handle_env_vec_shm_open, next_env_id, next_vec_env_id,
    vec_env_sessions, MAX_ACTIVE_ENV_SESSIONS,
};

struct ParsedWorldInput {
    name: String,
    world: World,
    metres_per_frame_height: f64,
}

fn wrap_bare_world_block(text: &str) -> String {
    let mut out =
        String::from("gauge 1\nproject name=\"world\"\nsequence main rate=30 size=1280x720\n");
    for line in text.lines() {
        out.push_str("  ");
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn parse_world_from_params(params: &mut Map<String, Value>) -> Result<ParsedWorldInput, McpError> {
    let explicit_name = params
        .remove("name")
        .and_then(|v| v.as_str().map(str::to_owned));
    let target_seq = params
        .remove("sequence")
        .and_then(|v| v.as_str().map(str::to_owned));
    let override_mpfh = params
        .remove("metres_per_frame_height")
        .or_else(|| params.remove("metresPerFrameHeight"))
        .and_then(|v| v.as_f64());

    let raw_doc = params
        .remove("doc")
        .or_else(|| params.remove("gauge"))
        .or_else(|| {
            params
                .get("world")
                .and_then(|v| v.as_str())
                .map(|s| Value::String(s.to_owned()))
        });

    if let Some(doc_val) = raw_doc {
        let doc_str = doc_val.as_str().ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "`doc`/`gauge` must be a `.gauge` text string",
            )
        })?;
        let trimmed = doc_str.trim_start();
        let full_doc = if trimmed.starts_with("world") {
            wrap_bare_world_block(doc_str)
        } else {
            doc_str.to_owned()
        };
        let doc = gauge_lang::parse_document(&full_doc, Catalog::builtin()).map_err(|diags| {
            let msg = diags
                .into_iter()
                .map(|d| d.message)
                .collect::<Vec<_>>()
                .join("; ");
            McpError::new(
                McpCode::InvalidArguments,
                format!("parsing `.gauge` world document: {msg}"),
            )
        })?;
        let seq = match target_seq.as_deref() {
            Some(seq_id) => doc
                .project
                .sequences
                .iter()
                .find(|s| s.id.as_str() == seq_id)
                .ok_or_else(|| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        format!("sequence `{seq_id}` not found in `.gauge` document"),
                    )
                })?,
            None => doc.project.sequences.first().ok_or_else(|| {
                McpError::new(
                    McpCode::InvalidArguments,
                    "`.gauge` document contains no sequences",
                )
            })?,
        };
        let mut world = seq.world.clone().unwrap_or_else(World::metric_y_up);
        if world.fps.is_none() {
            world.fps = Some(seq.rate.fps());
        }
        let mpfh = override_mpfh.unwrap_or_else(|| seq.metres_per_frame_height());
        let name = explicit_name.unwrap_or_else(|| seq.id.as_str().to_owned());
        return Ok(ParsedWorldInput {
            name,
            world,
            metres_per_frame_height: mpfh,
        });
    }

    if let Some(world_val) = params.remove("world")
        && let Some(obj) = world_val.as_object()
    {
        if let Some(gauge_text) = obj
            .get("gauge")
            .or_else(|| obj.get("doc"))
            .and_then(Value::as_str)
        {
            let mut nested = Map::new();
            nested.insert("doc".into(), Value::String(gauge_text.to_owned()));
            if let Some(n) = explicit_name {
                nested.insert("name".into(), Value::String(n));
            }
            if let Some(s) = target_seq {
                nested.insert("sequence".into(), Value::String(s));
            }
            if let Some(m) = override_mpfh {
                nested.insert("metres_per_frame_height".into(), json!(m));
            }
            return parse_world_from_params(&mut nested);
        }
        let frame = obj
            .get("frame")
            .and_then(Value::as_str)
            .and_then(SpatialFrame::from_id)
            .unwrap_or(SpatialFrame::MetricYUp);
        let mut world = World {
            frame,
            fps: obj.get("fps").and_then(Value::as_f64),
            seconds: obj.get("seconds").and_then(Value::as_f64),
            ..Default::default()
        };
        if world.fps.is_none() {
            world.fps = Some(30.0);
        }
        return Ok(ParsedWorldInput {
            name: explicit_name.unwrap_or_else(|| "world_env".to_owned()),
            world,
            metres_per_frame_height: override_mpfh.unwrap_or(1.0),
        });
    }

    Err(McpError::new(
        McpCode::InvalidArguments,
        "requires `doc` / `gauge` (`.gauge` text) or `world`",
    ))
}

fn parse_action_mode(val: Option<Value>) -> Result<Option<ActionMode>, McpError> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "torque" => Ok(Some(ActionMode::Torque { max_effort: 150.0 })),
            "pd_target" | "pd" | "position" => Ok(Some(ActionMode::default())),
            other => Err(McpError::new(
                McpCode::InvalidArguments,
                format!("unknown action_mode `{other}` (expected `torque` or `pd_target`)"),
            )),
        };
    }
    let parsed: ActionMode = serde_json::from_value(v).map_err(|e| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("invalid action_mode object: {e}"),
        )
    })?;
    Ok(Some(parsed))
}

fn parse_randomization(val: Option<Value>) -> Result<Option<DomainRandomizationSpec>, McpError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(v) => serde_json::from_value(v).map(Some).map_err(|e| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("invalid randomization spec: {e}"),
            )
        }),
    }
}

struct ResolvedEnvOracles {
    physics_accelerator: std::sync::Arc<dyn gauge_sim::PhysicsAccelerator>,
    glint_mode: Option<String>,
    geode_meta: Value,
    glint_meta: Value,
}

fn digest_to_hex(digest: [u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn resolve_env_oracles(params: &mut Map<String, Value>) -> Result<ResolvedEnvOracles, McpError> {
    let geode_raw = params
        .remove("geode")
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| "auto".to_owned());
    let geode_mode = geode_raw.trim().to_owned();
    let geode_lc = geode_mode.to_ascii_lowercase();
    let physics_accelerator: std::sync::Arc<dyn gauge_sim::PhysicsAccelerator> =
        match geode_lc.as_str() {
            "off" | "0" | "none" | "false" => std::sync::Arc::new(gauge_sim::ZeroModelAccelerator),
            "" | "auto" => gauge_sim::physics_accelerator(),
            _ => {
                let p = Path::new(&geode_mode);
                if !p.is_file() {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        format!("geode `.gmdl` file not found: `{geode_mode}`"),
                    ));
                }
                gauge_sim::load_physics_accelerator_override(p).map_err(|e| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        format!("loading geode `.gmdl` `{geode_mode}`: {e}"),
                    )
                })?
            }
        };

    let glint_raw = params
        .remove("glint")
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| "off".to_owned());
    let glint_trimmed = glint_raw.trim().to_owned();
    let glint_parsed = gauge_engine::OpticalMode::parse_str(&glint_trimmed);
    let glint_resolved = gauge_engine::resolve_optical_residual(&glint_parsed).map_err(|e| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("resolving glint oracle `{glint_trimmed}`: {e}"),
        )
    })?;
    let glint_mode = if matches!(glint_parsed, gauge_engine::OpticalMode::Off) {
        None
    } else {
        Some(glint_trimmed.clone())
    };

    let geode_manifest = gauge_sim::SolverManifest {
        accelerator: physics_accelerator.descriptor(),
        digest_hex: physics_accelerator.digest().map(digest_to_hex),
    };
    let geode_meta = json!({
        "mode": geode_mode,
        "manifest": geode_manifest,
        "quantized_fp16": physics_accelerator.is_quantized(),
    });
    let glint_meta = json!({
        "mode": glint_trimmed,
        "oracle": glint_resolved.descriptor(),
        "digest_hex": glint_resolved.digest().map(digest_to_hex),
    });
    Ok(ResolvedEnvOracles {
        physics_accelerator,
        glint_mode,
        geode_meta,
        glint_meta,
    })
}

pub(super) fn handle_env_create_from_world(
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let parsed = parse_world_from_params(&mut params)?;
    let seed = params.remove("seed").and_then(|v| v.as_u64()).unwrap_or(0);
    let render_aovs = params
        .remove("render_aovs")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let action_mode = parse_action_mode(params.remove("action_mode"))?;
    let rand: Option<DomainRandomizationSpec> = match params.remove("randomization") {
        None | Some(Value::Null) => None,
        Some(v) => Some(serde_json::from_value(v).map_err(|e| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("invalid randomization spec: {e}"),
            )
        })?),
    };
    let oracles = resolve_env_oracles(&mut params)?;

    let mut spec = EnvSpec::from_world(parsed.name, &parsed.world, parsed.metres_per_frame_height);
    if let Some(mode) = action_mode {
        spec.action_mode = mode;
    }

    let mut env = SimEnv::new(spec)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?
        .with_oracles(Some(oracles.physics_accelerator), oracles.glint_mode);
    let mut obs = env
        .reset(seed, rand.as_ref())
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    if render_aovs && !env.spec.cameras.is_empty() {
        let aovs = env
            .render_multiview_aovs()
            .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
        obs.cameras = aovs.iter().map(CameraAovFrame::summary).collect();
    }
    let dof = env.articulation.q.len();
    let sampled = env.sampled.clone();
    let id = next_env_id();

    let mut guard = env_sessions()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= MAX_ACTIVE_ENV_SESSIONS {
        return Err(McpError::new(
            McpCode::HandlerFailed,
            format!("env session limit ({MAX_ACTIVE_ENV_SESSIONS}) reached; close unused envs"),
        ));
    }
    guard.insert(id.clone(), env);

    Ok(json!({
        "handle": id,
        "env_id": id,
        "dof": dof,
        "obs": obs,
        "sampled": sampled,
        "geode": oracles.geode_meta,
        "glint": oracles.glint_meta,
    }))
}

pub(super) fn handle_env_vec_create_from_world(
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let parsed = parse_world_from_params(&mut params)?;
    let num_envs = params
        .remove("num_envs")
        .or_else(|| params.remove("batch_size"))
        .and_then(|v| v.as_u64())
        .unwrap_or(4)
        .clamp(1, 256) as usize;
    let seed = params.remove("seed").and_then(|v| v.as_u64()).unwrap_or(0);
    let render_aovs = params
        .remove("render_aovs")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let open_shm = params
        .remove("shm")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let action_mode = parse_action_mode(params.remove("action_mode"))?;
    let rand: Option<DomainRandomizationSpec> = match params.remove("randomization") {
        None | Some(Value::Null) => None,
        Some(v) => Some(serde_json::from_value(v).map_err(|e| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("invalid randomization spec: {e}"),
            )
        })?),
    };
    let oracles = resolve_env_oracles(&mut params)?;

    let mut spec = EnvSpec::from_world(parsed.name, &parsed.world, parsed.metres_per_frame_height);
    if let Some(mode) = action_mode {
        spec.action_mode = mode;
    }

    let mut vec_env = VecSimEnv::new(spec, num_envs)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?
        .with_oracles(Some(oracles.physics_accelerator), oracles.glint_mode);
    let seeds: Vec<u64> = (0..num_envs).map(|i| seed.wrapping_add(i as u64)).collect();
    let mut obs_list = vec_env
        .reset_all(&seeds, rand.as_ref())
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    if render_aovs {
        for (env, obs) in vec_env.envs().iter().zip(obs_list.iter_mut()) {
            if !env.spec.cameras.is_empty() {
                let aovs = env
                    .render_multiview_aovs()
                    .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
                obs.cameras = aovs.iter().map(CameraAovFrame::summary).collect();
            }
        }
    }
    let dof = vec_env
        .envs()
        .first()
        .map_or(0, |env| env.articulation.q.len());
    let id = next_vec_env_id();

    {
        let mut guard = vec_env_sessions()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= MAX_ACTIVE_ENV_SESSIONS {
            return Err(McpError::new(
                McpCode::HandlerFailed,
                format!(
                    "vec env session limit ({MAX_ACTIVE_ENV_SESSIONS}) reached; close unused envs"
                ),
            ));
        }
        guard.insert(id.clone(), vec_env);
    }

    let shm_meta = if open_shm {
        let mut shm_params = Map::new();
        shm_params.insert("vec_id".into(), Value::String(id.clone()));
        Some(handle_env_vec_shm_open(shm_params)?)
    } else {
        None
    };

    let mut out = json!({
        "handle": id,
        "vec_id": id,
        "batch_size": num_envs,
        "num_envs": num_envs,
        "dof": dof,
        "obs": obs_list,
        "geode": oracles.geode_meta,
        "glint": oracles.glint_meta,
    });
    if let Some(shm) = shm_meta {
        out["shm"] = shm;
    }
    Ok(out)
}

fn default_seed_box_graph() -> Value {
    json!({
        "nodes": [{
            "id": "seed",
            "op": "seed_box",
            "size": [1.0, 1.0, 1.0],
            "divs": [1, 1, 1],
        }],
        "output": "seed",
    })
}

fn extract_world_graph_and_wrangle(
    world: &World,
    domain_id: Option<&str>,
) -> (Option<Value>, Option<String>) {
    let Some(phys) = world.physics.as_deref() else {
        return (None, None);
    };
    let matches_domain = |id: &str| domain_id.is_none_or(|want| want == id);
    for domain in &phys.domains {
        if !matches_domain(domain.id()) {
            continue;
        }
        match domain {
            PhysicsDomainSpec::Mpm {
                graph,
                field_wrangle,
                ..
            } => {
                return (serde_json::to_value(graph).ok(), field_wrangle.clone());
            }
            PhysicsDomainSpec::Cloth { graph, .. }
            | PhysicsDomainSpec::TetFem { graph, .. }
            | PhysicsDomainSpec::Fracture { graph, .. } => {
                return (serde_json::to_value(graph).ok(), None);
            }
            PhysicsDomainSpec::Fluid { field_wrangle, .. } => {
                if field_wrangle.is_some() {
                    return (None, field_wrangle.clone());
                }
            }
            PhysicsDomainSpec::VisualMesh { geo_graph, .. } => {
                if let Some(graph) = geo_graph {
                    return (serde_json::to_value(graph).ok(), None);
                }
            }
            PhysicsDomainSpec::RigidBody { .. }
            | PhysicsDomainSpec::Articulation { .. }
            | PhysicsDomainSpec::CosseratRod { .. }
            | PhysicsDomainSpec::AcousticCavity { .. }
            | PhysicsDomainSpec::ChipCochainField { .. }
            | PhysicsDomainSpec::AcousticBody { .. }
            | PhysicsDomainSpec::AnalogCircuit { .. }
            | PhysicsDomainSpec::VisualText { .. } => {}
        }
    }
    (None, None)
}

pub(super) fn handle_world_optimize(
    router: &GaugeMcpRouter,
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let base_dir = params
        .remove("baseDir")
        .or_else(|| params.remove("base_dir"))
        .and_then(|v| v.as_str().map(PathBuf::from))
        .unwrap_or_else(|| router.directory().to_path_buf());
    let domain_id = params
        .remove("domain")
        .and_then(|v| v.as_str().map(str::to_owned));
    let parsed = parse_world_from_params(&mut params)?;
    let oracles = resolve_env_oracles(&mut params)?;
    let (world_graph, world_wrangle) =
        extract_world_graph_and_wrangle(&parsed.world, domain_id.as_deref());

    let targets = params.remove("targets").unwrap_or_else(|| json!({}));
    let opt_params = params.remove("params").unwrap_or_else(|| json!([0, 1, 2]));
    let regime = params
        .remove("regime")
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| "auto".to_owned());
    let max_iters = params
        .remove("max_iters")
        .and_then(|v| v.as_u64())
        .unwrap_or(40) as usize;
    let grad_tol = params
        .remove("grad_tol")
        .and_then(|v| v.as_f64())
        .unwrap_or(1e-6);
    let usd_out = params
        .remove("usd_out")
        .or_else(|| params.remove("out"))
        .and_then(|v| v.as_str().map(str::to_owned));

    let explicit_graph_or_wrangle = params.contains_key("graph") || params.contains_key("wrangle");
    let graph_val = params
        .remove("graph")
        .or(world_graph)
        .unwrap_or_else(default_seed_box_graph);

    let (optimize_params, init_params, wrangle_override, regularization) = match &opt_params {
        Value::Array(arr) => {
            let indices: Vec<usize> = arr
                .iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect();
            (indices, [0.0f32; 8], None, 0.0f64)
        }
        Value::Object(map) => {
            let indices = map
                .get("optimize_params")
                .or_else(|| map.get("indices"))
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().map(|n| n as usize))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_else(|| vec![0, 1, 2]);
            let mut init = [0.0f32; 8];
            if let Some(arr) = map
                .get("init_params")
                .or_else(|| map.get("init"))
                .and_then(Value::as_array)
            {
                for (dst, src) in init.iter_mut().zip(arr.iter()) {
                    if let Some(f) = src.as_f64() {
                        *dst = f as f32;
                    }
                }
            }
            let wr = map
                .get("wrangle")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let reg = map
                .get("regularization")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            (indices, init, wr, reg)
        }
        _ => (vec![0, 1, 2], [0.0f32; 8], None, 0.0f64),
    };

    let wrangle = params
        .remove("wrangle")
        .and_then(|v| v.as_str().map(str::to_owned))
        .or(wrangle_override)
        .or(world_wrangle)
        .unwrap_or_else(|| "vec4(P.x + p0, P.y + p1, P.z + p2, 1.0)".to_owned());

    let mut req_obj = Map::new();
    req_obj.insert("op".into(), json!("inverse_design"));
    req_obj.insert("name".into(), json!(parsed.name));
    req_obj.insert("graph".into(), graph_val);
    req_obj.insert("wrangle".into(), json!(wrangle));
    req_obj.insert("init_params".into(), json!(init_params));
    req_obj.insert("optimize_params".into(), json!(optimize_params));
    req_obj.insert("regularization".into(), json!(regularization));
    req_obj.insert("max_iters".into(), json!(max_iters));
    req_obj.insert("grad_tol".into(), json!(grad_tol));
    if let Some(out) = usd_out {
        req_obj.insert("usd_out".into(), json!(out));
    }

    let mut control_report: Option<Value> = None;
    let mut has_geom_target = explicit_graph_or_wrangle;
    if let Some(tmap) = targets.as_object() {
        let control_obj = tmap
            .get("acoustic")
            .or_else(|| tmap.get("control"))
            .or_else(|| tmap.get("control_annotations"))
            .and_then(Value::as_object);
        let has_top_control = tmap.contains_key("target_waveform")
            || tmap.contains_key("target_spectrum")
            || tmap.contains_key("target_ee_pos")
            || tmap.contains_key("target_body_pos")
            || tmap.contains_key("target_chip_temp_k")
            || tmap.contains_key("target_audio_rms")
            || tmap.contains_key("target_image")
            || tmap.contains_key("target_rgb")
            || tmap
                .get("optimize_materials")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            || tmap.contains_key("param_bounds")
            || tmap
                .get("coupled_rollout")
                .and_then(Value::as_bool)
                .unwrap_or(false);
        if control_obj.is_some() || has_top_control {
            let src = control_obj.unwrap_or(tmap);
            let mut cobj = src.clone();
            cobj.entry("name".to_owned())
                .or_insert_with(|| json!(parsed.name));
            if let Some(ref dom) = domain_id {
                cobj.entry("domain".to_owned())
                    .or_insert_with(|| json!(dom));
            }
            cobj.entry("max_iters".to_owned())
                .or_insert_with(|| json!(max_iters));
            cobj.entry("grad_tol".to_owned())
                .or_insert_with(|| json!(grad_tol));
            cobj.entry("regularization".to_owned())
                .or_insert_with(|| json!(regularization));
            let ctrl_req: ControlAnnotationOptimizeRequest =
                serde_json::from_value(Value::Object(cobj)).map_err(|e| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        format!("building control annotation optimize request: {e}"),
                    )
                })?;
            let rep = run_control_annotation_optimize_for_world_with_oracles(
                &parsed.world,
                parsed.metres_per_frame_height,
                &ctrl_req,
                Some(std::sync::Arc::clone(&oracles.physics_accelerator)),
                oracles.glint_mode.clone(),
            )
            .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
            let mut ctrl_val = serde_json::to_value(&rep).map_err(|e| {
                McpError::new(
                    McpCode::HandlerFailed,
                    format!("serializing control optimize report: {e}"),
                )
            })?;
            if let Some(cobj) = ctrl_val.as_object_mut() {
                cobj.insert("geode".to_owned(), oracles.geode_meta.clone());
                cobj.insert("glint".to_owned(), oracles.glint_meta.clone());
            }
            control_report = Some(ctrl_val);
        }

        if let Some(c) = tmap.get("target_centroid").or_else(|| tmap.get("centroid")) {
            req_obj.insert("target_centroid".into(), c.clone());
            has_geom_target = true;
        }
        if let Some(r) = tmap
            .get("target_rms_extent")
            .or_else(|| tmap.get("rms_extent"))
        {
            req_obj.insert("target_rms_extent".into(), r.clone());
            has_geom_target = true;
        }
        if let Some(lm) = tmap.get("landmarks") {
            req_obj.insert("landmarks".into(), lm.clone());
            has_geom_target = true;
        }
        let mut phys_obj = tmap
            .get("physics")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let has_phys_keys = !phys_obj.is_empty()
            || tmap.contains_key("anchor_stiffness")
            || tmap.contains_key("rollout_steps")
            || tmap.contains_key("contact_plane_y")
            || (parsed.world.physics.is_some() && (has_geom_target || control_report.is_none()));
        if has_phys_keys {
            if let Some(phys) = parsed.world.physics.as_deref() {
                phys_obj
                    .entry("gravity".to_owned())
                    .or_insert_with(|| json!(phys.gravity));
                if let Some(gy) = phys.ground_y
                    && tmap.contains_key("rollout_steps")
                {
                    phys_obj
                        .entry("contact_plane_y".to_owned())
                        .or_insert_with(|| json!(gy));
                }
            }
            for k in [
                "gravity",
                "anchor_stiffness",
                "edge_stiffness",
                "stretch_stiffness",
                "bending_stiffness",
                "rollout_steps",
                "dt",
                "contact_plane_y",
            ] {
                if let Some(v) = tmap.get(k) {
                    phys_obj.insert(k.to_owned(), v.clone());
                    if matches!(
                        k,
                        "anchor_stiffness"
                            | "edge_stiffness"
                            | "stretch_stiffness"
                            | "bending_stiffness"
                    ) {
                        has_geom_target = true;
                    }
                }
            }
            let regime_variant = match regime.trim().to_ascii_lowercase().as_str() {
                "" | "auto" => "Auto",
                "finite_horizon_ift" | "ift" | "finite" => "FiniteHorizonIft",
                "long_horizon_nilsas" | "nilsas" | "long" => "LongHorizonNilsas",
                _ => regime.trim(),
            };
            phys_obj
                .entry("lyapunov_regime".to_owned())
                .or_insert_with(|| json!(regime_variant));
            req_obj.insert("physics".into(), Value::Object(phys_obj));
        }
    }

    if !has_geom_target && let Some(ctrl_val) = control_report {
        return Ok(ctrl_val);
    }

    let scene_req: SceneRequest = serde_json::from_value(Value::Object(req_obj)).map_err(|e| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("building inverse_design request: {e}"),
        )
    })?;
    let outputs = scene_req.output_paths(&base_dir);
    check_worker_write_paths(router, "world.optimize.out", &outputs)?;
    let raw = run_scene_request(&scene_req, &base_dir)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    let mut report: Value = serde_json::from_str(&raw).map_err(|e| {
        McpError::new(
            McpCode::HandlerFailed,
            format!("parsing inverse_design report JSON: {e}"),
        )
    })?;
    if let Some(obj) = report.as_object_mut() {
        obj.insert("geode".to_owned(), oracles.geode_meta);
        obj.insert("glint".to_owned(), oracles.glint_meta);
        if let Some(ctrl_val) = control_report {
            let used_adj = ctrl_val
                .get("used_acoustic_adjoint")
                .cloned()
                .unwrap_or(Value::Bool(false));
            obj.insert("used_acoustic_adjoint".to_owned(), used_adj);
            for key in [
                "used_coupled_multiphysics_rollout",
                "optimized_annotations",
                "optimized_annotation_ids",
                "achieved_ee_pos",
                "achieved_body_pos",
                "achieved_chip_temps_k",
                "achieved_audio_rms",
                "achieved_image_mse",
                "optimized_materials",
            ] {
                if let Some(val) = ctrl_val.get(key) {
                    obj.insert(key.to_owned(), val.clone());
                }
            }
            obj.insert("control_optimization".to_owned(), ctrl_val);
        }
    }
    Ok(report)
}

pub(super) fn handle_world_bake(
    router: &GaugeMcpRouter,
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let base_dir = params
        .remove("baseDir")
        .or_else(|| params.remove("base_dir"))
        .and_then(|v| v.as_str().map(PathBuf::from))
        .unwrap_or_else(|| router.directory().to_path_buf());
    let parsed = parse_world_from_params(&mut params)?;
    let frames = params
        .remove("frames")
        .and_then(|v| v.as_u64())
        .unwrap_or(120)
        .clamp(1, 10_000) as usize;
    let seed = params.remove("seed").and_then(|v| v.as_u64()).unwrap_or(0);
    let out_path = params
        .remove("out")
        .or_else(|| params.remove("usd_out"))
        .and_then(|v| v.as_str().map(PathBuf::from));

    let resolved_out = out_path.map(|p| if p.is_absolute() { p } else { base_dir.join(p) });
    if let Some(ref target) = resolved_out {
        let mut write_paths = vec![target.clone()];
        if let Some(phys) = parsed.world.physics.as_deref() {
            let parent = target.parent().unwrap_or(Path::new("."));
            for dom in &phys.domains {
                if let PhysicsDomainSpec::Fluid { id, .. } = dom {
                    let mut fid: String = id
                        .chars()
                        .map(|c| {
                            if c.is_ascii_alphanumeric() || c == '_' {
                                c
                            } else {
                                '_'
                            }
                        })
                        .collect();
                    if fid.is_empty() || fid.as_bytes()[0].is_ascii_digit() {
                        fid.insert(0, '_');
                    }
                    let prefix = format!("{fid}_fluid_");
                    write_paths.push(parent.join(format!("{prefix}0000.gvdb")));
                    if frames > 0 {
                        write_paths.push(parent.join(format!("{prefix}{frames:04}.gvdb")));
                    }
                    if let Ok(entries) = std::fs::read_dir(parent) {
                        for entry in entries.flatten() {
                            if let Some(name) = entry.file_name().to_str()
                                && name.starts_with(&prefix)
                                && name.ends_with(".gvdb")
                            {
                                write_paths.push(entry.path());
                            }
                        }
                    }
                }
            }
        }
        check_worker_write_paths(router, "world.bake.out", &write_paths)?;
    }

    let spec = EnvSpec::from_world(
        parsed.name.clone(),
        &parsed.world,
        parsed.metres_per_frame_height,
    );
    let report = bake_sim_env_to_usd(spec, frames, seed, resolved_out.as_deref())
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    serde_json::to_value(&report).map_err(|e| {
        McpError::new(
            McpCode::HandlerFailed,
            format!("serializing world_bake report: {e}"),
        )
    })
}

fn check_dataset_output_dir(router: &GaugeMcpRouter, out_dir: &Path) -> Result<(), McpError> {
    check_dataset_output_dir_with_mode(
        router,
        out_dir,
        std::env::var_os(crate::ACTING_AS).is_some(),
    )
}

fn check_dataset_output_dir_with_mode(
    router: &GaugeMcpRouter,
    out_dir: &Path,
    acting_as_agent: bool,
) -> Result<(), McpError> {
    const FIELD: &str = "world.export_dataset.out_dir";
    let real = super::real_worker_write_place(out_dir, FIELD)?;
    let _ = super::real_worker_write_place(&out_dir.join("meta/info.json"), FIELD)?;
    if real.join("project.gauge").is_file() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!(
                "`{FIELD}` cannot target a Gauge project root directly: {}",
                real.display()
            ),
        ));
    }
    if acting_as_agent {
        check_worker_write_paths(router, FIELD, &[out_dir.join("meta/info.json")])?;
    }
    for anc in real.ancestors() {
        if anc.join("project.gauge").is_file()
            && let Ok(rel) = real.strip_prefix(anc)
        {
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            let in_cache = rel_str.strip_prefix(".gauge/cache/").is_some_and(|tail| {
                !tail.is_empty() && !tail.split('/').any(|seg| seg.starts_with('.'))
            });
            let has_hidden_segment = rel_str.split('/').any(|seg| seg.starts_with('.'));
            if rel_str.is_empty()
                || rel_str == "project.gauge"
                || rel_str == "cast.gaugecast"
                || (!in_cache && has_hidden_segment)
            {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("`{FIELD}` cannot write inside protected project path `{rel_str}`"),
                ));
            }
            for probe in [
                "meta/info.json",
                "meta/episodes.jsonl",
                "meta/annotations.jsonl",
            ] {
                let rel_file = format!("{rel_str}/{probe}");
                crate::harness::not_over_media(anc, &rel_file).map_err(|why| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        format!("`{FIELD}` cannot be written at `{rel_file}`: {why}"),
                    )
                })?;
            }
        }
    }
    Ok(())
}

pub(super) fn handle_world_export_dataset(
    router: &GaugeMcpRouter,
    mut params: Map<String, Value>,
) -> Result<Value, McpError> {
    let base_dir = params
        .remove("baseDir")
        .or_else(|| params.remove("base_dir"))
        .and_then(|v| v.as_str().map(PathBuf::from))
        .unwrap_or_else(|| router.directory().to_path_buf());
    let parsed = parse_world_from_params(&mut params)?;
    let out_dir = params
        .remove("out_dir")
        .or_else(|| params.remove("output_dir"))
        .and_then(|v| v.as_str().map(PathBuf::from))
        .ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                "world.export_dataset requires `out_dir`",
            )
        })?;
    let resolved_out = if out_dir.is_absolute() {
        out_dir
    } else {
        base_dir.join(out_dir)
    };
    check_dataset_output_dir(router, &resolved_out)?;

    let episodes = params
        .remove("episodes")
        .and_then(|v| v.as_u64())
        .unwrap_or(16)
        .clamp(1, 10_000) as usize;
    let steps_per_episode = params
        .remove("steps_per_episode")
        .and_then(|v| v.as_u64())
        .unwrap_or(16)
        .clamp(1, 10_000) as usize;
    let base_seed = params
        .remove("seed")
        .or_else(|| params.remove("base_seed"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let write_exr = params
        .remove("write_exr")
        .or_else(|| params.remove("render_aovs"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let write_gpb2 = params
        .remove("write_gpb2")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let write_foley_wav = params
        .remove("write_foley_wav")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let action_mode = parse_action_mode(params.remove("action_mode"))?;
    let holdout: Option<EpisodeHoldoutSpec> = match params.remove("holdout") {
        None | Some(Value::Null) => None,
        Some(v) => Some(serde_json::from_value(v).map_err(|e| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("parsing `holdout` for world.export_dataset: {e}"),
            )
        })?),
    };
    let randomization = parse_randomization(params.remove("randomization"))?.unwrap_or_default();
    let policy: BatchPolicySpec = match params.remove("policy") {
        None | Some(Value::Null) => BatchPolicySpec::Zero,
        Some(v) => serde_json::from_value(v).map_err(|e| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("parsing `policy` for world.export_dataset: {e}"),
            )
        })?,
    };
    let oracles = resolve_env_oracles(&mut params)?;

    let mut spec = EnvSpec::from_world(
        parsed.name.clone(),
        &parsed.world,
        parsed.metres_per_frame_height,
    );
    if let Some(mode) = action_mode {
        spec.action_mode = mode;
    }
    spec.max_steps = steps_per_episode;
    if write_gpb2 && spec.cameras.is_empty() {
        // Ensure at least one default camera exists when `.gpb2` export is requested.
        spec.cameras.push(gauge_engine::world::env::EnvCameraSpec {
            name: "main_cam".to_owned(),
            width: 64,
            height: 36,
            fov_y_deg: 45.0,
            eye: [0.0, 1.5, 4.0],
            target: [0.0, 0.5, 0.0],
            mount_articulation: 0,
            mount_link: None,
            mount_offset: Default::default(),
            pose: None,
        });
    }

    let req = DatasetExportRequest {
        env: spec,
        randomization,
        episodes,
        steps_per_episode,
        base_seed,
        policy,
        output_dir: resolved_out,
        write_exr,
        write_gpb2,
        write_foley_wav,
        holdout,
    };
    let report = export_dataset_batch_with_oracles(
        &req,
        Path::new(""),
        Some(oracles.physics_accelerator),
        oracles.glint_mode,
    )
    .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    let mut val = serde_json::to_value(&report).map_err(|e| {
        McpError::new(
            McpCode::HandlerFailed,
            format!("serializing dataset export report: {e}"),
        )
    })?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("steps_per_episode".to_owned(), json!(steps_per_episode));
        obj.insert(
            "episodes_jsonl".to_owned(),
            json!(report.episodes_meta_path.to_string_lossy()),
        );
        obj.insert(
            "annotations_jsonl".to_owned(),
            json!(report.annotations_meta_path.to_string_lossy()),
        );
        if let Some(ref arrow_path) = report.annotations_arrow_path {
            obj.insert(
                "annotations_arrow".to_owned(),
                json!(arrow_path.to_string_lossy()),
            );
        }
        let all_gpb2: Vec<String> = report
            .summaries
            .iter()
            .flat_map(|s| {
                s.gpb2_paths
                    .iter()
                    .map(|rel| report.output_dir.join(rel).to_string_lossy().into_owned())
            })
            .collect();
        if let Some(first) = all_gpb2.first() {
            obj.insert("gpb2_path".to_owned(), json!(first));
        }
        obj.insert("gpb2_paths".to_owned(), json!(all_gpb2));
        obj.insert("geode".to_owned(), oracles.geode_meta);
        obj.insert("glint".to_owned(), oracles.glint_meta);
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::worker::{dispatch_json_line, WorkerConfig};
    use tempfile::TempDir;

    const SAMPLE_WORLD_DOC: &str = r#"gauge 1
project name="WorldRpcTest"
sequence main rate=30 size=160x90
  world frame=metric_y_up strata=30,240,48000 fps=30 seconds=1
    physics gravity=0,-9.81,0 ground=0 substeps=4
      body crate pos=0,0.8,0 q=1,0,0,0 vel=0,0,0 omega=0,0,0 mass=1.5 restitution=0.2 friction=0.5 shape="box:0.15,0.15,0.15" color=0.8,0.3,0.2 static=false
      cavity room dims=6,6,6 voxel=0.25 origin=-0.75,0,-0.75 c=343 rho=1.225
      port p0 a=crate b=room kind=vibro_acoustic z0=413 substeps=200
      sensor cam0 kind=camera pos=0,0.8,2 q=1,0,0,0 size=32,24 fov=48
      emitter hum kind=acoustic_source pos=0.4,0.4,-0.2 vel=0,0,0 intensity=0.8 freq=220
"#;

    fn call(router: &GaugeMcpRouter, req: &Value) -> Value {
        let line = req.to_string();
        dispatch_json_line(router, line.as_bytes(), WorkerConfig::standalone()).0
    }

    #[test]
    fn world_rpc_env_vec_optimize_and_bake_roundtrip() {
        let tmp = TempDir::new().expect("tempdir");
        let router = GaugeMcpRouter::new(tmp.path(), None).expect("router");

        // 1. env.create_from_world -> step -> close
        let resp = call(
            &router,
            &json!({
                "id": 1,
                "method": "env.create_from_world",
                "params": {
                    "doc": SAMPLE_WORLD_DOC,
                    "seed": 7,
                    "action_mode": "torque",
                    "geode": "auto",
                    "glint": "off"
                }
            }),
        );
        assert_eq!(resp["ok"], true, "create_from_world failed: {resp}");
        let env_id = resp["result"]["env_id"]
            .as_str()
            .expect("env_id")
            .to_owned();
        assert_eq!(resp["result"]["handle"].as_str(), Some(env_id.as_str()));

        let step_resp = call(
            &router,
            &json!({
                "id": 2,
                "method": "env.step",
                "params": { "env_id": env_id, "action": { "values": [] } }
            }),
        );
        assert_eq!(step_resp["ok"], true, "step failed: {step_resp}");
        assert!(
            step_resp["result"]["obs"]["time_sec"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.0
        );

        let close_resp = call(
            &router,
            &json!({
                "id": 3,
                "method": "env.close",
                "params": { "env_id": env_id }
            }),
        );
        assert_eq!(close_resp["ok"], true);

        // 2. env.vec_create_from_world (with shm: true, geode: "off", glint: "off") -> close
        let vec_resp = call(
            &router,
            &json!({
                "id": 4,
                "method": "env.vec_create_from_world",
                "params": {
                    "doc": SAMPLE_WORLD_DOC,
                    "num_envs": 2,
                    "seed": 3,
                    "shm": true,
                    "geode": "off",
                    "glint": "off"
                }
            }),
        );
        assert_eq!(
            vec_resp["ok"], true,
            "vec_create_from_world failed: {vec_resp}"
        );
        let vec_id = vec_resp["result"]["vec_id"]
            .as_str()
            .expect("vec_id")
            .to_owned();
        assert_eq!(vec_resp["result"]["batch_size"], 2);
        assert!(vec_resp["result"]["shm"]["path"].as_str().is_some());
        assert_eq!(vec_resp["result"]["geode"]["mode"], "off");
        assert_eq!(
            vec_resp["result"]["geode"]["manifest"]["accelerator"]["id"],
            "gauge.zero_model.physics"
        );
        assert_eq!(vec_resp["result"]["glint"]["mode"], "off");
        assert_eq!(
            vec_resp["result"]["glint"]["oracle"]["id"],
            "gauge.zero_model.optical"
        );

        let vclose_resp = call(
            &router,
            &json!({
                "id": 5,
                "method": "env.vec_close",
                "params": { "vec_id": vec_id }
            }),
        );
        assert_eq!(vclose_resp["ok"], true);

        // 3. world.optimize
        let opt_resp = call(
            &router,
            &json!({
                "id": 6,
                "method": "world.optimize",
                "params": {
                    "doc": SAMPLE_WORLD_DOC,
                    "targets": { "centroid": [0.25, 0.1, -0.1] },
                    "params": [0, 1, 2],
                    "max_iters": 15
                }
            }),
        );
        assert_eq!(opt_resp["ok"], true, "world.optimize failed: {opt_resp}");
        assert!(
            opt_resp["result"]["final_loss"].as_f64().unwrap()
                < opt_resp["result"]["initial_loss"].as_f64().unwrap()
        );

        // 4. world.bake -> animated .usda
        let usd_out = tmp.path().join("baked.usda");
        let bake_resp = call(
            &router,
            &json!({
                "id": 7,
                "method": "world.bake",
                "params": {
                    "doc": SAMPLE_WORLD_DOC,
                    "frames": 5,
                    "out": usd_out.to_string_lossy()
                }
            }),
        );
        assert_eq!(bake_resp["ok"], true, "world.bake failed: {bake_resp}");
        assert!(usd_out.is_file());
        let text = fs::read_to_string(&usd_out).expect("read usda");
        assert!(text.contains("xformOp:transform.timeSamples"));
        assert_eq!(bake_resp["result"]["domains_baked"]["rigids"], 1);

        // 5. world.optimize -> ControlAnnotation + SymplecticModalAdjoint
        let doc_with_ann = format!(
            "{SAMPLE_WORLD_DOC}      annotate bow_opt domain=cello port=bow_contact t=0 dur=705600000 value=\"{{\\\"kind\\\":\\\"curve\\\",\\\"data\\\":[[0,[0.05,0.05]],[705600000,[0.05,0.05]]]}}\"\n"
        );
        let target_wave: Vec<f64> = (0..24)
            .map(|n| {
                let s = n as f64 / 23.0;
                1e-4 * s * s
            })
            .collect();
        let opt_ctrl = call(
            &router,
            &json!({
                "id": 8,
                "method": "world.optimize",
                "params": {
                    "doc": doc_with_ann,
                    "domain": "cello",
                    "targets": {
                        "acoustic": {
                            "port": "bow_contact",
                            "modal_omega": [320.0, 740.0],
                            "modal_sigma": [8.0, 14.0],
                            "target_waveform": target_wave,
                            "steps": 24,
                            "sample_rate_hz": 48000.0
                        }
                    },
                    "max_iters": 40
                }
            }),
        );
        assert_eq!(
            opt_ctrl["ok"], true,
            "world.optimize acoustic failed: {opt_ctrl}"
        );
        assert_eq!(opt_ctrl["result"]["used_acoustic_adjoint"], true);
        assert!(
            opt_ctrl["result"]["final_loss"].as_f64().unwrap()
                < opt_ctrl["result"]["initial_loss"].as_f64().unwrap() * 1e-3,
            "expected acoustic adjoint descent: {opt_ctrl}"
        );
        assert_eq!(
            opt_ctrl["result"]["optimized_annotations"]
                .as_array()
                .map(|a| a.len()),
            Some(1)
        );

        // 6. world.export_dataset -> Rayon-parallel batch + meta/annotations.jsonl + timestamp_flicks
        let ds_dir = tmp.path().join("dataset_batch");
        let ds_resp = call(
            &router,
            &json!({
                "id": 9,
                "method": "world.export_dataset",
                "params": {
                    "doc": doc_with_ann,
                    "out_dir": ds_dir.to_string_lossy(),
                    "episodes": 2,
                    "steps_per_episode": 3,
                    "seed": 7,
                    "write_gpb2": false,
                    "write_exr": false,
                    "geode": "off",
                    "glint": "off"
                }
            }),
        );
        assert_eq!(
            ds_resp["ok"], true,
            "world.export_dataset failed: {ds_resp}"
        );
        assert_eq!(ds_resp["result"]["episodes"], 2);
        assert!(ds_dir.join("meta/episodes.jsonl").is_file());
        assert!(ds_dir.join("meta/annotations.jsonl").is_file());
        assert!(ds_dir.join("meta/annotations_schema.json").is_file());
        let traj0 = fs::read_to_string(ds_dir.join("data/episode_000000.jsonl")).expect("traj0");
        assert!(
            traj0.contains("\"timestamp_flicks\""),
            "expected timestamp_flicks in trajectory JSONL: {traj0}"
        );
        let ann_meta =
            fs::read_to_string(ds_dir.join("meta/annotations.jsonl")).expect("annotations.jsonl");
        assert!(
            ann_meta.contains("\"bow_opt\""),
            "expected user annotation in meta/annotations.jsonl: {ann_meta}"
        );
    }

    #[test]
    fn dataset_output_dir_allows_project_subdir_for_user_and_guards_protected_paths() {
        let tmp = TempDir::new().expect("tempdir");
        fs::write(
            tmp.path().join("project.gauge"),
            "gauge 1\nproject name=\"test\"\n",
        )
        .expect("project.gauge");
        let router = GaugeMcpRouter::new(tmp.path(), None).expect("router");

        let user_ds = tmp.path().join("dataset");
        assert!(
            check_dataset_output_dir_with_mode(&router, &user_ds, false).is_ok(),
            "non-agent user dataset export to <project>/dataset must be allowed"
        );
        assert!(
            check_dataset_output_dir_with_mode(&router, &user_ds, true).is_err(),
            "agent dataset export outside cache/edit dirs must be rejected"
        );
        let cache_ds = tmp.path().join(".gauge/cache/dataset");
        assert!(check_dataset_output_dir_with_mode(&router, &cache_ds, false).is_ok());
        assert!(check_dataset_output_dir_with_mode(&router, &cache_ds, true).is_ok());

        for bad in [
            tmp.path().to_path_buf(),
            tmp.path().join(".gauge/state"),
            tmp.path().join(".git/hooks"),
            tmp.path().join("project.gauge"),
            tmp.path().join("../escaped"),
        ] {
            assert!(
                check_dataset_output_dir_with_mode(&router, &bad, false).is_err(),
                "expected protected path {} to be rejected",
                bad.display()
            );
        }
    }
}
