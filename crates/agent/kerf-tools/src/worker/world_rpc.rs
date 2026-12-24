//! Layer-1 `World` -> persistent worker RPC handlers:
//! - `env.create_from_world`: lower `.kerf` `World` directly into a resident `SimEnv`
//! - `env.vec_create_from_world`: lower `.kerf` `World` directly into a resident `VecSimEnv` (+ optional SHM)
//! - `world.optimize`: run bi-level differentiable 4D inverse design on the warm worker
//! - `world.bake`: step a `.kerf` `World` for `N` frames and export an animated OpenUSD `.usda` stage

use std::fs;
use std::path::{Path, PathBuf};

use kerf_engine::world::env::{
    prop_shape_mesh, ActionMode, CameraAovFrame, DomainRandomizationSpec, EnvAction, EnvSpec,
    SimEnv, VecSimEnv,
};
use kerf_engine::world::scene_glb::{run_scene_request, SceneRequest};
use kerf_geom::sop::seed_box;
use kerf_interchange::usd::{
    sanitize_ident, write_usda, UpAxis, UsdMaterial, UsdMesh, UsdPrim, UsdStage, UsdTransform,
};
use kerf_model::world::{PhysicsDomainSpec, SpatialFrame, World};
use kerf_model::Catalog;
use serde_json::{json, Map, Value};

use crate::{KerfMcpRouter, McpCode, McpError};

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
        String::from("kerf 1\nproject name=\"world\"\nsequence main rate=30 size=1280x720\n");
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
        .or_else(|| params.remove("kerf"))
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
                "`doc`/`kerf` must be a `.kerf` text string",
            )
        })?;
        let trimmed = doc_str.trim_start();
        let full_doc = if trimmed.starts_with("world") {
            wrap_bare_world_block(doc_str)
        } else {
            doc_str.to_owned()
        };
        let doc = kerf_lang::parse_document(&full_doc, Catalog::builtin()).map_err(|diags| {
            let msg = diags
                .into_iter()
                .map(|d| d.message)
                .collect::<Vec<_>>()
                .join("; ");
            McpError::new(
                McpCode::InvalidArguments,
                format!("parsing `.kerf` world document: {msg}"),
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
                        format!("sequence `{seq_id}` not found in `.kerf` document"),
                    )
                })?,
            None => doc.project.sequences.first().ok_or_else(|| {
                McpError::new(
                    McpCode::InvalidArguments,
                    "`.kerf` document contains no sequences",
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
        if let Some(kerf_text) = obj
            .get("kerf")
            .or_else(|| obj.get("doc"))
            .and_then(Value::as_str)
        {
            let mut nested = Map::new();
            nested.insert("doc".into(), Value::String(kerf_text.to_owned()));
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
        "requires `doc` / `kerf` (`.kerf` text) or `world`",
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

struct ResolvedEnvOracles {
    physics_accelerator: std::sync::Arc<dyn kerf_sim::PhysicsAccelerator>,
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
    let physics_accelerator: std::sync::Arc<dyn kerf_sim::PhysicsAccelerator> =
        match geode_lc.as_str() {
            "off" | "0" | "none" => std::sync::Arc::new(kerf_sim::ZeroModelAccelerator),
            "" | "auto" => kerf_sim::physics_accelerator(),
            _ => {
                let p = Path::new(&geode_mode);
                if !p.is_file() {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        format!("geode `.kmdl` file not found: `{geode_mode}`"),
                    ));
                }
                kerf_sim::load_physics_accelerator_override(p).map_err(|e| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        format!("loading geode `.kmdl` `{geode_mode}`: {e}"),
                    )
                })?
            }
        };

    let glint_raw = params
        .remove("glint")
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| "off".to_owned());
    let glint_trimmed = glint_raw.trim().to_owned();
    let glint_parsed = kerf_engine::OpticalMode::parse_str(&glint_trimmed);
    let glint_resolved = kerf_engine::resolve_optical_residual(&glint_parsed).map_err(|e| {
        McpError::new(
            McpCode::InvalidArguments,
            format!("resolving glint oracle `{glint_trimmed}`: {e}"),
        )
    })?;
    let glint_mode = if matches!(glint_parsed, kerf_engine::OpticalMode::Off) {
        None
    } else {
        Some(glint_trimmed.clone())
    };

    let geode_manifest = kerf_sim::SolverManifest {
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
            PhysicsDomainSpec::RigidBody { .. }
            | PhysicsDomainSpec::Articulation { .. }
            | PhysicsDomainSpec::CosseratRod { .. }
            | PhysicsDomainSpec::AcousticCavity { .. }
            | PhysicsDomainSpec::ChipCochainField { .. }
            | PhysicsDomainSpec::AcousticBody { .. }
            | PhysicsDomainSpec::AnalogCircuit { .. } => {}
        }
    }
    (None, None)
}

pub(super) fn handle_world_optimize(
    router: &KerfMcpRouter,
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

    if let Some(tmap) = targets.as_object() {
        if let Some(c) = tmap.get("target_centroid").or_else(|| tmap.get("centroid")) {
            req_obj.insert("target_centroid".into(), c.clone());
        }
        if let Some(r) = tmap
            .get("target_rms_extent")
            .or_else(|| tmap.get("rms_extent"))
        {
            req_obj.insert("target_rms_extent".into(), r.clone());
        }
        if let Some(lm) = tmap.get("landmarks") {
            req_obj.insert("landmarks".into(), lm.clone());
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
            || parsed.world.physics.is_some();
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
    serde_json::from_str(&raw).map_err(|e| {
        McpError::new(
            McpCode::HandlerFailed,
            format!("parsing inverse_design report JSON: {e}"),
        )
    })
}

type MatrixTrack = Vec<(f64, [[f64; 4]; 4])>;

pub(super) fn handle_world_bake(
    router: &KerfMcpRouter,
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
        check_worker_write_paths(router, "world.bake.out", std::slice::from_ref(target))?;
    }

    let spec = EnvSpec::from_world(
        parsed.name.clone(),
        &parsed.world,
        parsed.metres_per_frame_height,
    );
    let fps = spec.fps.max(1.0);
    let mut env =
        SimEnv::new(spec).map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
    let initial_obs = env
        .reset(seed, None)
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;

    let prop_count = env.props.len();
    let link_count = initial_obs.link_poses.len();
    let mut prop_samples: Vec<MatrixTrack> = vec![Vec::with_capacity(frames + 1); prop_count];
    let mut link_samples: Vec<MatrixTrack> = vec![Vec::with_capacity(frames + 1); link_count];

    let record_frame = |frame_idx: usize,
                        env: &SimEnv,
                        obs: &kerf_engine::world::env::EnvObservation,
                        prop_samples: &mut [MatrixTrack],
                        link_samples: &mut [MatrixTrack]| {
        let tc = frame_idx as f64;
        for (i, body) in env.props.iter().enumerate() {
            if let Some(track) = prop_samples.get_mut(i) {
                let q = body.pose.rot;
                let mat = UsdTransform::matrix_from_se3(body.pose.trans, [q.x, q.y, q.z, q.w]);
                track.push((tc, mat));
            }
        }
        for (i, lp) in obs.link_poses.iter().enumerate() {
            if let Some(track) = link_samples.get_mut(i) {
                let q = lp.quat_wxyz;
                let mat = UsdTransform::matrix_from_se3(lp.pos, [q[1], q[2], q[3], q[0]]);
                track.push((tc, mat));
            }
        }
    };

    record_frame(0, &env, &initial_obs, &mut prop_samples, &mut link_samples);

    let mut min_y = f64::INFINITY;
    let mut max_speed = 0.0f64;
    let zero_action = EnvAction {
        values: vec![0.0; env.articulation.q.len()],
    };
    for f in 1..=frames {
        let step_res = env
            .step(&zero_action)
            .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?;
        let obs = step_res.obs;
        record_frame(f, &env, &obs, &mut prop_samples, &mut link_samples);
        for body in &env.props {
            min_y = min_y.min(body.pose.trans[1]);
            let v = body.twist.v;
            let spd = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            max_speed = max_speed.max(spd);
        }
        for lp in &obs.link_poses {
            min_y = min_y.min(lp.pos[1]);
        }
    }
    if !min_y.is_finite() {
        min_y = 0.0;
    }

    let mut stage = UsdStage::new(sanitize_ident(&parsed.name));
    stage.up_axis = UpAxis::Y;
    stage.meters_per_unit = 1.0;
    stage.fps = fps;
    stage.start_frame = Some(0.0);
    stage.end_frame = Some(frames as f64);

    for (idx, (prop_spec, samples)) in env.spec.props.iter().zip(prop_samples).enumerate() {
        let geo = prop_shape_mesh(prop_spec.shape)
            .map_err(|e| McpError::new(McpCode::HandlerFailed, format!("bake mesh: {e}")))?;

        let mat_name = format!("Mat_{idx}_{}", sanitize_ident(&prop_spec.name));
        let c = prop_spec.color;
        stage.materials.push(UsdMaterial {
            name: mat_name.clone(),
            diffuse_color: c,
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
    }

    for (idx, samples) in link_samples.into_iter().enumerate() {
        let geo = seed_box([0.08, 0.08, 0.08], [1, 1, 1])
            .map_err(|e| McpError::new(McpCode::HandlerFailed, format!("bake link mesh: {e}")))?;
        let mut mesh = UsdMesh::from_geo(format!("Link_{idx}"), geo);
        mesh.transform = UsdTransform::TimeSampledMatrices(samples);
        stage.children.push(UsdPrim::Mesh(mesh));
    }

    let mut usd_bytes = 0usize;
    let usd_out_str = if let Some(ref target) = resolved_out {
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                McpError::new(
                    McpCode::HandlerFailed,
                    format!("creating output directory {}: {e}", parent.display()),
                )
            })?;
        }
        let usda = write_usda(&stage);
        usd_bytes = usda.len();
        fs::write(target, usda).map_err(|e| {
            McpError::new(
                McpCode::HandlerFailed,
                format!("writing USD bake {}: {e}", target.display()),
            )
        })?;
        Some(target.to_string_lossy().into_owned())
    } else {
        None
    };

    let final_positions: Vec<[f64; 3]> = env.props.iter().map(|b| b.pose.trans).collect();
    Ok(json!({
        "solver": "world_bake",
        "frames": frames,
        "fps": fps,
        "piece_count": prop_count + link_count,
        "min_y": min_y,
        "max_speed": max_speed,
        "final_positions": final_positions,
        "usd_out": usd_out_str,
        "usd_bytes": usd_bytes,
        "gpu_accelerated": false,
        "foley_event_count": env.foley_events().len(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::{dispatch_json_line, WorkerConfig};
    use tempfile::TempDir;

    const SAMPLE_WORLD_DOC: &str = r#"kerf 1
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

    fn call(router: &KerfMcpRouter, req: &Value) -> Value {
        let line = req.to_string();
        dispatch_json_line(router, line.as_bytes(), WorkerConfig::standalone()).0
    }

    #[test]
    fn world_rpc_env_vec_optimize_and_bake_roundtrip() {
        let tmp = TempDir::new().expect("tempdir");
        let router = KerfMcpRouter::new(tmp.path(), None).expect("router");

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
            "kerf.zero_model.physics"
        );
        assert_eq!(vec_resp["result"]["glint"]["mode"], "off");
        assert_eq!(
            vec_resp["result"]["glint"]["oracle"]["id"],
            "kerf.zero_model.optical"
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
    }
}
