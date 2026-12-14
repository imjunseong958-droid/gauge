//! Houdini-style declarative DOP (Dynamics Operator) simulation pipeline (`kerf scene` op `"sim"`).
//!
//! Bridges Phase 1's procedural SOP/VDB/Voronoi [`GeoGraphSpec`] directly into Phase 2's
//! deterministic physics solvers ([`kerf_sim::fracture::FractureWorld`] and
//! [`kerf_sim::ipc::step_surface_ipc`]) and Phase 3's OpenUSD ASCII (`.usda`) animation exporter
//! (`xformOp:transform.timeSamples`), turning a single declarative JSON/Python graph into
//! film-ready simulated assets.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kerf_geom::geo::GeoTable;
use kerf_geom::sop::FractureResult;
use kerf_interchange::usd::{
    write_usda, UsdMaterial, UsdMesh, UsdPrim, UsdStage, UsdTransform, UsdXform,
};
use kerf_media::error::{EngineError, Result};
use kerf_model::time::FLICKS_PER_SECOND;
use kerf_model::Time;
use kerf_oracle::{BacktrackingGradientOptimizer, OptimizeConfig, OracleContext};
use kerf_sim::fracture::{FractureSimConfig, FractureWorld};
use kerf_sim::ipc::{step_surface_ipc, IpcConfig, IpcObstacle};
use kerf_sim::surface::{SurfaceMeshSpec, SurfaceState};
use serde::{Deserialize, Serialize};

use crate::geo_graph::{eval_geo_graph, GeoGraphSpec};

fn default_frames() -> usize {
    24
}

fn default_fps() -> f64 {
    24.0
}

fn default_substeps() -> usize {
    4
}

fn default_density() -> f64 {
    2400.0
}

fn default_gravity() -> [f64; 3] {
    [0.0, -9.81, 0.0]
}

fn default_restitution() -> f64 {
    0.25
}

fn default_friction() -> f64 {
    0.5
}

fn default_glue_strength() -> f64 {
    1200.0
}

fn default_sim_name() -> String {
    "sim".to_owned()
}

fn default_d_hat() -> f64 {
    0.04
}

fn default_kappa() -> f64 {
    500.0
}

fn default_stretch() -> f64 {
    12.0
}

fn default_bend() -> f64 {
    0.25
}

fn default_damping() -> f64 {
    0.25
}

fn default_true() -> bool {
    true
}

/// Localized shockwave/projectile impulse fired during an RBD fracture simulation.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ShardImpulseSpec {
    /// Frame index at which the impulse fires (`0..frames`).
    #[serde(default)]
    pub frame: usize,
    /// World-space impact point `[x, y, z]`.
    pub point: [f64; 3],
    /// Influence radius around `point`.
    pub radius: f64,
    /// Linear impulse vector `[jx, jy, jz]` (N·s).
    pub impulse: [f64; 3],
}

/// Static rigid obstacle for IPC deformable cloth/soft-body simulation.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IpcObstacleSpec {
    Plane { point: [f64; 3], normal: [f64; 3] },
    Sphere { center: [f64; 3], radius: f64 },
}

/// Declarative DOP simulation request (`kerf scene`, `op: "sim"`).
#[derive(Clone, Debug, Deserialize)]
pub struct SimRequest {
    /// Root stage / asset name.
    #[serde(default = "default_sim_name")]
    pub name: String,
    /// Optional animated or deformed OpenUSD (`.usda`) output path.
    #[serde(default)]
    pub usd_out: Option<PathBuf>,
    /// Solver configuration and input geometry DAG.
    #[serde(flatten)]
    pub solver: SimSolverSpec,
}

/// Tagged DOP solver specification.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "solver", rename_all = "snake_case")]
pub enum SimSolverSpec {
    /// Houdini-style RBD Voronoi fracture with breakable XPBD glue constraint network and
    /// animated `xformOp:transform.timeSamples` OpenUSD export.
    RbdFracture {
        graph: GeoGraphSpec,
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_substeps")]
        substeps: usize,
        #[serde(default = "default_density")]
        density: f64,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
        #[serde(default)]
        ground_y: Option<f64>,
        #[serde(default = "default_restitution")]
        restitution: f64,
        #[serde(default = "default_friction")]
        friction: f64,
        #[serde(default = "default_glue_strength")]
        glue_strength: f64,
        #[serde(default)]
        pinned_pieces: Vec<usize>,
        #[serde(default)]
        impulses: Vec<ShardImpulseSpec>,
    },
    /// Intersection-free Incremental Potential Contact (IPC) deformable cloth/soft-body solver
    /// over a DEC surface mesh with strict CCD step guards.
    IpcCloth {
        graph: GeoGraphSpec,
        #[serde(default = "default_frames")]
        frames: usize,
        #[serde(default = "default_fps")]
        fps: f64,
        #[serde(default = "default_substeps")]
        substeps: usize,
        #[serde(default = "default_gravity")]
        gravity: [f64; 3],
        #[serde(default = "default_stretch")]
        stretch_stiffness: f64,
        #[serde(default = "default_bend")]
        bending_stiffness: f64,
        #[serde(default = "default_damping")]
        linear_damping: f64,
        #[serde(default = "default_d_hat")]
        d_hat: f64,
        #[serde(default = "default_kappa")]
        kappa: f64,
        #[serde(default = "default_true")]
        enable_self_collision: bool,
        #[serde(default)]
        pinned_vertices: Vec<usize>,
        #[serde(default)]
        obstacles: Vec<IpcObstacleSpec>,
    },
}

/// Serializable record of one broken glue bond event.
#[derive(Clone, Debug, Serialize)]
pub struct BreakEventRecord {
    pub time_sec: f64,
    pub piece_a: i64,
    pub piece_b: i64,
    pub anchor: [f64; 3],
    pub impulse: f64,
}

/// JSON report returned by `kerf scene` (`op: "sim"`).
#[derive(Clone, Debug, Serialize)]
pub struct SimReport {
    pub solver: String,
    pub frames: usize,
    pub fps: f64,
    pub piece_count: usize,
    pub initial_bonds: usize,
    pub intact_bonds: usize,
    pub broken_bonds: usize,
    pub break_events: Vec<BreakEventRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_obstacle_clearance: Option<f64>,
    pub min_y: f64,
    pub max_speed: f64,
    pub final_positions: Vec<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usd_out: Option<PathBuf>,
    pub usd_bytes: usize,
}

fn write_usd_file(base_dir: &Path, rel: &Path, stage: &UsdStage) -> Result<(PathBuf, usize)> {
    let path = base_dir.join(rel);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::msg(format!("making {}: {e}", parent.display())))?;
    }
    let text = write_usda(stage);
    let len = text.len();
    std::fs::write(&path, text)
        .map_err(|e| EngineError::msg(format!("writing {}: {e}", path.display())))?;
    Ok((path, len))
}

fn shift_geo_to_local(geo: &GeoTable, origin: [f64; 3]) -> GeoTable {
    let mut local = geo.clone();
    for p in &mut local.positions {
        p[0] -= origin[0];
        p[1] -= origin[1];
        p[2] -= origin[2];
    }
    local
}

/// Execute a declarative DOP [`SimRequest`] (`kerf scene`, `op: "sim"`).
pub fn run_sim_request(req: &SimRequest, base_dir: &Path) -> Result<SimReport> {
    match &req.solver {
        SimSolverSpec::RbdFracture {
            graph,
            frames,
            fps,
            substeps,
            density,
            gravity,
            ground_y,
            restitution,
            friction,
            glue_strength,
            pinned_pieces,
            impulses,
        } => {
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let substeps = (*substeps).clamp(1, 32);
            let eval = eval_geo_graph(graph)?;

            let fracture_res = FractureResult {
                geo: eval.geo.clone(),
                piece_count: eval
                    .geo
                    .split_by_prim_int_attr("piece")
                    .map(|m| m.len())
                    .unwrap_or(1),
                constraints: eval.constraints.clone(),
            };

            let step_flicks = ((FLICKS_PER_SECOND as f64) / (fps * substeps as f64))
                .round()
                .max(1.0) as i64;
            let cfg = FractureSimConfig {
                density: density.max(1e-3),
                gravity: *gravity,
                glue_strength: glue_strength.max(0.0),
                restitution: restitution.clamp(0.0, 1.0),
                friction: friction.max(0.0),
                step_flicks,
                ..FractureSimConfig::default()
            };

            let mut world = FractureWorld::from_fracture_result(&fracture_res, cfg)
                .ok_or_else(|| {
                    EngineError::msg(
                        "rbd_fracture requires input GeoTable with integer primitive attribute `piece` (e.g. from `voronoi_fracture`)",
                    )
                })?;

            if let Some(gy) = *ground_y {
                world.add_plane([0.0, gy, 0.0], [0.0, 1.0, 0.0]);
            }
            for &idx in pinned_pieces {
                world.pin_piece(idx);
            }

            // Keep COM-local shard geometry for exact animated OpenUSD output.
            let split_shards: BTreeMap<i64, GeoTable> = eval
                .geo
                .split_by_prim_int_attr("piece")
                .map_err(|e| EngineError::msg(format!("splitting fracture shards: {e}")))?;
            let local_shards: Vec<(i64, GeoTable)> = world
                .pieces
                .iter()
                .filter_map(|p| {
                    split_shards
                        .get(&p.piece_id)
                        .map(|g| (p.piece_id, shift_geo_to_local(g, p.pose.trans)))
                })
                .collect();

            let initial_bonds = world.bonds.len();
            let mut trajectories: Vec<Vec<(f64, [[f64; 4]; 4])>> =
                vec![Vec::with_capacity(frames); world.pieces.len()];
            let mut max_speed = 0.0f64;

            for frame in 0..frames {
                for imp in impulses {
                    if imp.frame == frame {
                        world.apply_impact_impulse(imp.point, imp.radius, imp.impulse);
                    }
                }
                for (i, p) in world.pieces.iter().enumerate() {
                    let q = p.pose.rot;
                    let m = UsdTransform::matrix_from_se3(p.pose.trans, [q.x, q.y, q.z, q.w]);
                    trajectories[i].push((frame as f64, m));
                    let spd =
                        (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]).sqrt();
                    max_speed = max_speed.max(spd);
                }
                if frame + 1 < frames {
                    for _ in 0..substeps {
                        world.step();
                    }
                }
            }

            let intact_bonds = world.intact_bond_count();
            let broken_bonds = initial_bonds.saturating_sub(intact_bonds);
            let final_positions: Vec<[f64; 3]> =
                world.pieces.iter().map(|p| p.pose.trans).collect();
            let min_y = final_positions
                .iter()
                .map(|p| p[1])
                .fold(f64::INFINITY, f64::min);
            let break_events: Vec<BreakEventRecord> = world
                .break_events
                .iter()
                .map(|ev| BreakEventRecord {
                    time_sec: ev.time.seconds(),
                    piece_a: ev.piece_a,
                    piece_b: ev.piece_b,
                    anchor: ev.anchor,
                    impulse: ev.impulse,
                })
                .collect();

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.start_frame = Some(0.0);
                stage.end_frame = Some((frames - 1) as f64);
                stage.doc = Some(format!(
                    "Kerf RBD Fracture DOP ({} shards, {} broken bonds)",
                    world.pieces.len(),
                    broken_bonds
                ));
                let mat_name = format!("{}_mat", req.name);
                stage.materials.push(UsdMaterial {
                    name: mat_name.clone(),
                    ..UsdMaterial::default()
                });
                let mat_path = stage.material_path(&mat_name);

                let mut root_xf = UsdXform::new(&req.name);
                for (idx, (piece_id, local_geo)) in local_shards.into_iter().enumerate() {
                    let mut shard_xf = UsdXform::new(format!("Shard_{piece_id}"));
                    shard_xf.transform =
                        UsdTransform::TimeSampledMatrices(std::mem::take(&mut trajectories[idx]));
                    let mut mesh = UsdMesh::from_geo("Geo", local_geo);
                    mesh.material_binding = Some(mat_path.clone());
                    shard_xf.children.push(UsdPrim::Mesh(mesh));
                    root_xf.children.push(UsdPrim::Xform(shard_xf));
                }
                stage.children.push(UsdPrim::Xform(root_xf));
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            Ok(SimReport {
                solver: "rbd_fracture".to_owned(),
                frames,
                fps,
                piece_count: world.pieces.len(),
                initial_bonds,
                intact_bonds,
                broken_bonds,
                break_events,
                min_obstacle_clearance: None,
                min_y: if min_y.is_finite() { min_y } else { 0.0 },
                max_speed,
                final_positions,
                usd_out,
                usd_bytes,
            })
        }
        SimSolverSpec::IpcCloth {
            graph,
            frames,
            fps,
            substeps,
            gravity,
            stretch_stiffness,
            bending_stiffness,
            linear_damping,
            d_hat,
            kappa,
            enable_self_collision,
            pinned_vertices,
            obstacles,
        } => {
            let frames = (*frames).max(1);
            let fps = if fps.is_finite() && *fps > 0.0 {
                *fps
            } else {
                24.0
            };
            let substeps = (*substeps).clamp(1, 16);
            let eval = eval_geo_graph(graph)?;
            let tris = eval.geo.triangulate_point_indices();
            if tris.is_empty() {
                return Err(EngineError::msg(
                    "ipc_cloth requires input geometry with at least one polygon",
                ));
            }
            let step_flicks = ((FLICKS_PER_SECOND as f64) / (fps * substeps as f64))
                .round()
                .max(1.0) as i64;
            let dt = step_flicks as f64 / FLICKS_PER_SECOND as f64;

            let mut spec = SurfaceMeshSpec::try_new(eval.geo.positions.clone(), tris, step_flicks)
                .map_err(|e| EngineError::msg(format!("building DEC surface spec: {e}")))?;
            spec.gravity = *gravity;
            spec.stretch_stiffness = stretch_stiffness.max(0.0);
            spec.bending_stiffness = bending_stiffness.max(0.0);
            spec.linear_damping = linear_damping.max(0.0);
            for &v in pinned_vertices {
                if v < spec.pinned.len() {
                    spec.pinned[v] = true;
                }
            }

            let obs: Vec<IpcObstacle> = obstacles
                .iter()
                .map(|o| match *o {
                    IpcObstacleSpec::Plane { point, normal } => {
                        IpcObstacle::Plane { point, normal }
                    }
                    IpcObstacleSpec::Sphere { center, radius } => {
                        IpcObstacle::Sphere { center, radius }
                    }
                })
                .collect();

            let ipc_cfg = IpcConfig {
                d_hat: *d_hat,
                kappa: *kappa,
                enable_self_collision: *enable_self_collision,
                ccd_eta: 0.8,
            };
            let optimizer = BacktrackingGradientOptimizer::default();
            let opt_cfg = OptimizeConfig {
                max_iters: 60,
                grad_tol: 1e-4,
                ..OptimizeConfig::default()
            };
            let ctx = OracleContext::default();

            let mut state = SurfaceState {
                time: Time::ZERO,
                step: 0,
                positions: eval.geo.positions.clone(),
                velocities: vec![[0.0; 3]; eval.geo.positions.len()],
            };

            let mut max_speed = 0.0f64;
            for _frame in 0..frames {
                for _sub in 0..substeps {
                    let (next, _out) = step_surface_ipc(
                        &spec, &state, dt, &obs, ipc_cfg, &optimizer, &opt_cfg, &ctx,
                    )
                    .map_err(|e| EngineError::msg(format!("IPC step failed: {e}")))?;
                    state = next;
                }
                for v in &state.velocities {
                    max_speed = max_speed.max((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
                }
            }

            let mut min_clearance = f64::INFINITY;
            for &p in &state.positions {
                for o in &obs {
                    let d = match *o {
                        IpcObstacle::Plane { point, normal } => {
                            let len = (normal[0] * normal[0]
                                + normal[1] * normal[1]
                                + normal[2] * normal[2])
                                .sqrt()
                                .max(1e-12);
                            ((p[0] - point[0]) * normal[0]
                                + (p[1] - point[1]) * normal[1]
                                + (p[2] - point[2]) * normal[2])
                                / len
                        }
                        IpcObstacle::Sphere { center, radius } => {
                            let dx = p[0] - center[0];
                            let dy = p[1] - center[1];
                            let dz = p[2] - center[2];
                            (dx * dx + dy * dy + dz * dz).sqrt() - radius
                        }
                        IpcObstacle::Triangle { .. } => f64::INFINITY,
                    };
                    min_clearance = min_clearance.min(d);
                }
            }

            let mut final_geo = eval.geo;
            final_geo.positions = state.positions.clone();
            final_geo
                .compute_normals()
                .map_err(|e| EngineError::msg(format!("recomputing deformed normals: {e}")))?;

            let (usd_out, usd_bytes) = if let Some(rel) = &req.usd_out {
                let mut stage = UsdStage::new("World");
                stage.fps = fps;
                stage.doc = Some("Kerf IPC Deformable Cloth DOP output".to_owned());
                let mat_name = format!("{}_mat", req.name);
                stage.materials.push(UsdMaterial {
                    name: mat_name.clone(),
                    ..UsdMaterial::default()
                });
                let mut mesh = UsdMesh::from_geo(&req.name, final_geo);
                mesh.material_binding = Some(stage.material_path(&mat_name));
                stage.children.push(UsdPrim::Mesh(mesh));
                let (p, n) = write_usd_file(base_dir, rel, &stage)?;
                (Some(p), n)
            } else {
                (None, 0)
            };

            let min_y = state
                .positions
                .iter()
                .map(|p| p[1])
                .fold(f64::INFINITY, f64::min);

            Ok(SimReport {
                solver: "ipc_cloth".to_owned(),
                frames,
                fps,
                piece_count: 1,
                initial_bonds: 0,
                intact_bonds: 0,
                broken_bonds: 0,
                break_events: Vec::new(),
                min_obstacle_clearance: min_clearance.is_finite().then_some(min_clearance),
                min_y: if min_y.is_finite() { min_y } else { 0.0 },
                max_speed,
                final_positions: state.positions,
                usd_out,
                usd_bytes,
            })
        }
    }
}
