//! Declarative Houdini-style procedural SOP + Sparse SDF + Geometry Wrangle DAG evaluator
//! (`kerf scene` op `"geo"` and `SceneSpec` op `"geo"`).
//!
//! Evaluates a DAG of typed procedural geometry nodes deterministically in pure Rust, combining:
//! - [`kerf_geom::geo::GeoTable`] 4-class attribute geometry
//! - [`kerf_geom::vdb::SparseSdf`] narrow-band $8^3$ sparse signed distance fields + Surface Nets
//! - [`kerf_geom::sop`] composable procedural modeling, instancing, subdivision, sweep, DEC heat
//!   smoothing, and Voronoi fracture + constraint network extraction
//! - [`kerf_kernel::wrangle`] E-Graph-optimized Geometry Wrangle programs (`KernelDomain::Geometry`)

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use kerf_geom::geo::{AttrClass, GeoTable, ManifoldReport};
use kerf_geom::sop::{self, FractureConstraint, PromoteMode};
use kerf_geom::vdb::{BooleanOp, SparseSdf};
use kerf_interchange::usd::{
    write_usda, UsdCurves, UsdMaterial, UsdMesh, UsdPrim, UsdStage, UsdXform,
};
use kerf_kernel::program::{CompiledProgram, ProgramUniforms, StageParams};
use kerf_kernel::wrangle::{apply_wrangle, WrangleTarget};
use kerf_media::error::{EngineError, Result};
use serde::{Deserialize, Serialize};

use crate::scene_glb::{self, Colour, MaterialSpec, NodeSpec, Op, SceneSpec};

fn default_ones() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

fn default_divs() -> [usize; 3] {
    [1, 1, 1]
}

fn default_true() -> bool {
    true
}

fn default_half_width() -> f64 {
    3.0
}

fn default_interior_group() -> String {
    "inside".to_owned()
}

fn default_wrangle_target() -> String {
    "P".to_owned()
}

fn default_one_f64() -> f64 {
    1.0
}

/// Complete declarative SOP/VDB/Wrangle directed acyclic graph.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GeoGraphSpec {
    pub nodes: Vec<GeoNode>,
    /// Terminal node id to return (defaults to the last node when omitted or empty).
    #[serde(default)]
    pub output: String,
}

/// One named node in a [`GeoGraphSpec`].
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GeoNode {
    pub id: String,
    #[serde(flatten)]
    pub op: GeoOp,
}

/// Tagged procedural SOP / VDB / Geometry Wrangle operation.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum GeoOp {
    SeedBox {
        #[serde(default = "default_ones")]
        size: [f64; 3],
        #[serde(default = "default_divs")]
        divs: [usize; 3],
    },
    SeedGrid {
        #[serde(default = "default_one_f64")]
        width: f64,
        #[serde(default = "default_one_f64")]
        depth: f64,
        #[serde(default = "default_grid_div")]
        rows: usize,
        #[serde(default = "default_grid_div")]
        cols: usize,
    },
    SeedIcosphere {
        #[serde(default = "default_one_f64")]
        radius: f64,
        #[serde(default = "default_ico_subdiv")]
        subdivisions: usize,
    },
    SeedTube {
        #[serde(default = "default_half")]
        radius_bottom: f64,
        #[serde(default = "default_half")]
        radius_top: f64,
        #[serde(default = "default_one_f64")]
        height: f64,
        #[serde(default = "default_tube_cols")]
        cols: usize,
        #[serde(default = "default_one_usize")]
        rows: usize,
        #[serde(default = "default_true")]
        capped: bool,
    },
    SeedLine {
        #[serde(default)]
        start: [f64; 3],
        #[serde(default = "default_up_end")]
        end: [f64; 3],
        #[serde(default = "default_line_pts")]
        points: usize,
    },
    SeedCircle {
        #[serde(default = "default_half")]
        radius: f64,
        #[serde(default = "default_tube_cols")]
        points: usize,
        #[serde(default = "default_true")]
        closed: bool,
    },
    Merge {
        inputs: Vec<String>,
    },
    Transform {
        input: String,
        #[serde(default)]
        translate: [f64; 3],
        #[serde(default)]
        rotate_deg: [f64; 3],
        #[serde(default = "default_ones")]
        scale: [f64; 3],
    },
    Scatter {
        input: String,
        count: usize,
        #[serde(default)]
        seed: u64,
        #[serde(default)]
        relax_iters: usize,
    },
    CopyToPoints {
        template: String,
        targets: String,
    },
    Extrude {
        input: String,
        distance: f64,
        #[serde(default)]
        inset: f64,
        #[serde(default)]
        group: Option<String>,
    },
    Subdivide {
        input: String,
        #[serde(default = "default_one_usize")]
        levels: usize,
    },
    Sweep {
        backbone: String,
        profile: String,
        #[serde(default)]
        twist_deg: f64,
        #[serde(default = "default_one_f64")]
        scale_start: f64,
        #[serde(default = "default_one_f64")]
        scale_end: f64,
        #[serde(default = "default_true")]
        cap_ends: bool,
    },
    VdbFromGeo {
        input: String,
        voxel_size: f64,
        #[serde(default = "default_half_width")]
        half_width: f64,
    },
    VdbBoolean {
        a: String,
        b: String,
        mode: VdbBoolMode,
        #[serde(default)]
        blend_radius: f64,
    },
    VdbOffset {
        input: String,
        delta: f64,
    },
    VdbSmooth {
        input: String,
        #[serde(default = "default_one_usize")]
        iterations: usize,
        #[serde(default = "default_half")]
        strength: f64,
    },
    VdbToGeo {
        input: String,
    },
    VoronoiFracture {
        input: String,
        /// Explicit 3D Voronoi site coordinates (if empty, `count` sites are generated deterministically
        /// inside the input geometry's bounds).
        #[serde(default)]
        sites: Vec<[f64; 3]>,
        /// Optional node id whose point positions supply the Voronoi sites (e.g. a `Scatter` node).
        #[serde(default)]
        sites_input: Option<String>,
        #[serde(default = "default_fracture_count")]
        count: usize,
        #[serde(default)]
        seed: u64,
        #[serde(default = "default_interior_group")]
        interior_group: String,
    },
    Wrangle {
        input: String,
        code: String,
        #[serde(default = "default_wrangle_target")]
        target: String,
        #[serde(default)]
        group: Option<String>,
        #[serde(default)]
        time: f32,
        #[serde(default)]
        u: f32,
        #[serde(default)]
        params: [f32; 8],
        #[serde(default = "default_true")]
        recompute_normals: bool,
    },
    DecSmooth {
        input: String,
        dt: f64,
        #[serde(default = "default_one_usize")]
        steps: usize,
    },
    ComputeNormals {
        input: String,
    },
    ComputeCurvature {
        input: String,
    },
    AttribPromote {
        input: String,
        name: String,
        from: AttrClass,
        to: AttrClass,
        #[serde(default = "default_promote_mean")]
        mode: PromoteMode,
    },
    GroupByBounds {
        input: String,
        group: String,
        min: [f64; 3],
        max: [f64; 3],
    },
    DeleteByGroup {
        input: String,
        group: String,
        #[serde(default)]
        invert: bool,
    },
    BoneCaptureProximity {
        input: String,
        skeleton: kerf_geom::skel::Skeleton,
        #[serde(default = "default_capture_falloff")]
        falloff: f64,
    },
    BoneDeformDqs {
        input: String,
        skeleton: kerf_geom::skel::Skeleton,
        #[serde(default)]
        q: Vec<f64>,
        #[serde(default)]
        ik_targets: Vec<kerf_geom::skel::IkTarget>,
        #[serde(default = "default_ik_iters")]
        ik_iters: usize,
    },
    LoadUrdf {
        urdf_xml: String,
        #[serde(default)]
        q: Vec<f64>,
    },
}

fn default_capture_falloff() -> f64 {
    0.15
}

fn default_ik_iters() -> usize {
    40
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VdbBoolMode {
    Union,
    Subtract,
    Intersect,
}

fn default_grid_div() -> usize {
    4
}
fn default_ico_subdiv() -> usize {
    2
}
fn default_half() -> f64 {
    0.5
}
fn default_tube_cols() -> usize {
    24
}
fn default_one_usize() -> usize {
    1
}
fn default_up_end() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}
fn default_line_pts() -> usize {
    8
}
fn default_fracture_count() -> usize {
    8
}
fn default_promote_mean() -> PromoteMode {
    PromoteMode::Mean
}

/// Runtime value stored at each evaluated DAG node.
enum NodeValue {
    Geo(GeoTable),
    Vdb(SparseSdf),
}

/// Output of evaluating a [`GeoGraphSpec`].
#[derive(Clone, Debug)]
pub struct GeoEvalResult {
    pub geo: GeoTable,
    pub manifold: ManifoldReport,
    pub content_hash: u64,
    pub constraints: Vec<FractureConstraint>,
}

/// Request handled by `kerf scene` (`op: "geo"`).
#[derive(Clone, Debug, Deserialize)]
pub struct GeoRequest {
    pub graph: GeoGraphSpec,
    /// Optional `.glb` output path (relative to spec base dir).
    #[serde(default)]
    pub out: Option<PathBuf>,
    /// Optional OpenUSD ASCII (`.usda`) output path (relative to spec base dir), preserving exact
    /// quad/n-gon topology, 4-class `primvars:*`, polylines (`BasisCurves`), and `GeomSubset`s.
    #[serde(default)]
    pub usd_out: Option<PathBuf>,
    /// Optional JSON output path for surviving Voronoi fracture constraints.
    #[serde(default)]
    pub constraints_out: Option<PathBuf>,
    /// Optional PBR material applied when exporting `.glb` and/or `.usda`.
    #[serde(default)]
    pub material: Option<MaterialSpec>,
    /// Optional integer primitive attribute to split into separate glTF/USD nodes (e.g. `"piece"`).
    #[serde(default)]
    pub split_by: Option<String>,
    /// Optional scene / root prim name.
    #[serde(default = "default_geo_scene_name")]
    pub name: String,
}

fn default_geo_scene_name() -> String {
    "geo".to_owned()
}

/// JSON report returned by `kerf scene` (`op: "geo"`).
#[derive(Clone, Debug, Serialize)]
pub struct GeoReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out: Option<PathBuf>,
    pub bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usd_out: Option<PathBuf>,
    pub usd_bytes: usize,
    pub nodes: usize,
    pub meshes: usize,
    pub point_count: usize,
    pub prim_count: usize,
    pub polygon_count: usize,
    pub watertight: bool,
    pub euler_characteristic: i64,
    pub content_hash: String,
    pub piece_count: usize,
    pub constraints: Vec<FractureConstraint>,
}

fn map_geo_err(node_id: &str, err: impl std::fmt::Display) -> EngineError {
    EngineError::msg(format!("geo node `{node_id}`: {err}"))
}

fn require_geo<'a>(
    values: &'a HashMap<String, NodeValue>,
    from_node: &str,
    input_id: &str,
) -> Result<&'a GeoTable> {
    match values.get(input_id) {
        Some(NodeValue::Geo(g)) => Ok(g),
        Some(NodeValue::Vdb(_)) => Err(map_geo_err(
            from_node,
            format!(
                "input `{input_id}` is a SparseSdf volume, expected GeoTable (use `vdb_to_geo`)"
            ),
        )),
        None => Err(map_geo_err(
            from_node,
            format!("unknown upstream node `{input_id}`"),
        )),
    }
}

fn require_vdb<'a>(
    values: &'a HashMap<String, NodeValue>,
    from_node: &str,
    input_id: &str,
) -> Result<&'a SparseSdf> {
    match values.get(input_id) {
        Some(NodeValue::Vdb(v)) => Ok(v),
        Some(NodeValue::Geo(_)) => Err(map_geo_err(
            from_node,
            format!(
                "input `{input_id}` is a GeoTable, expected SparseSdf volume (use `vdb_from_geo`)"
            ),
        )),
        None => Err(map_geo_err(
            from_node,
            format!("unknown upstream node `{input_id}`"),
        )),
    }
}

/// Evaluate a declarative [`GeoGraphSpec`] DAG into a [`GeoEvalResult`].
pub fn eval_geo_graph(spec: &GeoGraphSpec) -> Result<GeoEvalResult> {
    if spec.nodes.is_empty() {
        return Err(EngineError::msg("geo graph has no nodes"));
    }
    let mut values: HashMap<String, NodeValue> = HashMap::with_capacity(spec.nodes.len());
    let mut constraints: Vec<FractureConstraint> = Vec::new();

    for node in &spec.nodes {
        let id = node.id.as_str();
        let val = match &node.op {
            GeoOp::SeedBox { size, divs } => {
                NodeValue::Geo(sop::seed_box(*size, *divs).map_err(|e| map_geo_err(id, e))?)
            }
            GeoOp::SeedGrid {
                width,
                depth,
                rows,
                cols,
            } => NodeValue::Geo(
                sop::seed_grid(*width, *depth, *rows, *cols).map_err(|e| map_geo_err(id, e))?,
            ),
            GeoOp::SeedIcosphere {
                radius,
                subdivisions,
            } => NodeValue::Geo(
                sop::seed_icosphere(*radius, *subdivisions).map_err(|e| map_geo_err(id, e))?,
            ),
            GeoOp::SeedTube {
                radius_bottom,
                radius_top,
                height,
                cols,
                rows,
                capped,
            } => NodeValue::Geo(
                sop::seed_tube(*radius_bottom, *radius_top, *height, *cols, *rows, *capped)
                    .map_err(|e| map_geo_err(id, e))?,
            ),
            GeoOp::SeedLine { start, end, points } => NodeValue::Geo(
                sop::seed_line(*start, *end, *points).map_err(|e| map_geo_err(id, e))?,
            ),
            GeoOp::SeedCircle {
                radius,
                points,
                closed,
            } => NodeValue::Geo(
                sop::seed_circle(*radius, *points, *closed).map_err(|e| map_geo_err(id, e))?,
            ),
            GeoOp::Merge { inputs } => {
                let mut refs = Vec::with_capacity(inputs.len());
                for inp in inputs {
                    refs.push(require_geo(&values, id, inp)?);
                }
                NodeValue::Geo(sop::merge(&refs).map_err(|e| map_geo_err(id, e))?)
            }
            GeoOp::Transform {
                input,
                translate,
                rotate_deg,
                scale,
            } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Geo(
                    sop::transform(g, *translate, *rotate_deg, *scale)
                        .map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::Scatter {
                input,
                count,
                seed,
                relax_iters,
            } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Geo(
                    sop::scatter(g, *count, *seed, *relax_iters).map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::CopyToPoints { template, targets } => {
                let tmpl = require_geo(&values, id, template)?;
                let tgts = require_geo(&values, id, targets)?;
                NodeValue::Geo(sop::copy_to_points(tmpl, tgts).map_err(|e| map_geo_err(id, e))?)
            }
            GeoOp::Extrude {
                input,
                distance,
                inset,
                group,
            } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Geo(
                    sop::extrude(g, *distance, *inset, group.as_deref())
                        .map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::Subdivide { input, levels } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Geo(
                    sop::subdivide_catmull_clark(g, *levels).map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::Sweep {
                backbone,
                profile,
                twist_deg,
                scale_start,
                scale_end,
                cap_ends,
            } => {
                let b = require_geo(&values, id, backbone)?;
                let p = require_geo(&values, id, profile)?;
                NodeValue::Geo(
                    sop::sweep(
                        b,
                        p,
                        twist_deg.to_radians(),
                        *scale_start,
                        *scale_end,
                        *cap_ends,
                    )
                    .map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::VdbFromGeo {
                input,
                voxel_size,
                half_width,
            } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Vdb(
                    SparseSdf::from_geo(g, *voxel_size, *half_width)
                        .map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::VdbBoolean {
                a,
                b,
                mode,
                blend_radius,
            } => {
                let va = require_vdb(&values, id, a)?;
                let vb = require_vdb(&values, id, b)?;
                let op = match mode {
                    VdbBoolMode::Union => BooleanOp::Union,
                    VdbBoolMode::Subtract => BooleanOp::Subtract,
                    VdbBoolMode::Intersect => BooleanOp::Intersect,
                };
                NodeValue::Vdb(
                    va.boolean(vb, op, *blend_radius)
                        .map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::VdbOffset { input, delta } => {
                let v = require_vdb(&values, id, input)?;
                NodeValue::Vdb(v.offset(*delta).map_err(|e| map_geo_err(id, e))?)
            }
            GeoOp::VdbSmooth {
                input,
                iterations,
                strength,
            } => {
                let v = require_vdb(&values, id, input)?;
                NodeValue::Vdb(
                    v.smooth(*iterations, *strength)
                        .map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::VdbToGeo { input } => {
                let v = require_vdb(&values, id, input)?;
                NodeValue::Geo(v.to_geo_surface_nets().map_err(|e| map_geo_err(id, e))?)
            }
            GeoOp::VoronoiFracture {
                input,
                sites,
                sites_input,
                count,
                seed,
                interior_group,
            } => {
                let g = require_geo(&values, id, input)?;
                let resolved_sites = if !sites.is_empty() {
                    sites.clone()
                } else if let Some(s_id) = sites_input {
                    require_geo(&values, id, s_id)?.positions.clone()
                } else {
                    generate_interior_sites(g, *count, *seed)
                };
                let res = sop::voronoi_fracture(g, &resolved_sites, interior_group)
                    .map_err(|e| map_geo_err(id, e))?;
                constraints = res.constraints;
                NodeValue::Geo(res.geo)
            }
            GeoOp::Wrangle {
                input,
                code,
                target,
                group,
                time,
                u,
                params,
                recompute_normals,
            } => {
                let g = require_geo(&values, id, input)?;
                let prog =
                    CompiledProgram::compile_geometry(code).map_err(|e| map_geo_err(id, e))?;
                let uniforms = ProgramUniforms {
                    time: *time,
                    progress: *u,
                    mix: 1.0,
                    stages: vec![StageParams {
                        p: *params,
                        c0: [1.0; 4],
                        c1: [1.0; 4],
                    }],
                    ..Default::default()
                };
                let tgt = WrangleTarget::parse(target);
                let res = apply_wrangle(
                    g,
                    &prog,
                    &uniforms,
                    &tgt,
                    group.as_deref(),
                    *recompute_normals,
                )
                .map_err(|e| map_geo_err(id, e))?;
                NodeValue::Geo(res)
            }
            GeoOp::DecSmooth { input, dt, steps } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Geo(sop::dec_smooth(g, *dt, *steps).map_err(|e| map_geo_err(id, e))?)
            }
            GeoOp::ComputeNormals { input } => {
                let mut g = require_geo(&values, id, input)?.clone();
                g.compute_normals().map_err(|e| map_geo_err(id, e))?;
                NodeValue::Geo(g)
            }
            GeoOp::ComputeCurvature { input } => {
                let mut g = require_geo(&values, id, input)?.clone();
                g.compute_dec_curvature().map_err(|e| map_geo_err(id, e))?;
                NodeValue::Geo(g)
            }
            GeoOp::AttribPromote {
                input,
                name,
                from,
                to,
                mode,
            } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Geo(
                    sop::attrib_promote(g, name, *from, *to, *mode)
                        .map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::GroupByBounds {
                input,
                group,
                min,
                max,
            } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Geo(
                    sop::group_by_bounds(g, group, *min, *max).map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::DeleteByGroup {
                input,
                group,
                invert,
            } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Geo(
                    sop::delete_by_group(g, group, *invert).map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::BoneCaptureProximity {
                input,
                skeleton,
                falloff,
            } => {
                let g = require_geo(&values, id, input)?;
                NodeValue::Geo(
                    sop::bone_capture_proximity(g, skeleton, *falloff)
                        .map_err(|e| map_geo_err(id, e))?,
                )
            }
            GeoOp::BoneDeformDqs {
                input,
                skeleton,
                q,
                ik_targets,
                ik_iters,
            } => {
                let g = require_geo(&values, id, input)?;
                let (deformed, _, _) = sop::bone_deform_dqs(g, skeleton, q, ik_targets, *ik_iters)
                    .map_err(|e| map_geo_err(id, e))?;
                NodeValue::Geo(deformed)
            }
            GeoOp::LoadUrdf { urdf_xml, q } => {
                let robot = kerf_interchange::urdf::read_urdf(urdf_xml)
                    .map_err(|e| EngineError::msg(format!("geo node `{id}` URDF error: {e}")))?;
                let geo = if q.is_empty() {
                    robot.visual_geo
                } else {
                    robot
                        .skeleton
                        .skin_geo_dqs(&robot.visual_geo, q)
                        .map_err(|e| map_geo_err(id, e))?
                };
                NodeValue::Geo(geo)
            }
        };
        values.insert(node.id.clone(), val);
    }

    let out_id = if spec.output.is_empty() {
        spec.nodes
            .last()
            .map(|n| n.id.as_str())
            .ok_or_else(|| EngineError::msg("geo graph has no nodes"))?
    } else {
        spec.output.as_str()
    };
    let geo = require_geo(&values, out_id, out_id)?.clone();
    let manifold = geo.manifold_report();
    let content_hash = geo.content_hash();

    Ok(GeoEvalResult {
        geo,
        manifold,
        content_hash,
        constraints,
    })
}

/// Deterministic interior site sampling inside `geo`'s bounding box (shrunk 10% inward so sites
/// sit cleanly inside the volume).
fn generate_interior_sites(geo: &GeoTable, count: usize, seed: u64) -> Vec<[f64; 3]> {
    let Some((lo, hi)) = geo.bounds() else {
        return Vec::new();
    };
    let n = count.clamp(1, 512);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_f64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    let mut sites = Vec::with_capacity(n);
    for _ in 0..n {
        let mut p = [0.0; 3];
        for k in 0..3 {
            let span = hi[k] - lo[k];
            let pad = 0.08 * span;
            p[k] = lo[k] + pad + next_f64() * (span - 2.0 * pad).max(1e-6);
        }
        sites.push(p);
    }
    sites
}

fn default_material() -> MaterialSpec {
    MaterialSpec {
        color: Colour::Numbers(vec![0.78, 0.78, 0.80, 1.0]),
        roughness: 0.55,
        metallic: 0.05,
        emissive: None,
        emissive_strength: 1.0,
        texture: None,
        double_sided: false,
        unlit: false,
        alpha: None,
        alpha_mode: None,
        alpha_cutoff: None,
        extras: None,
    }
}

fn colour_to_rgb(c: &Colour) -> [f64; 3] {
    match c {
        Colour::Hex(b) => [
            f64::from(b[0]) / 255.0,
            f64::from(b[1]) / 255.0,
            f64::from(b[2]) / 255.0,
        ],
        Colour::Numbers(v) => {
            let r = v.first().copied().unwrap_or(0.78);
            let g = v.get(1).copied().unwrap_or(0.78);
            let b = v.get(2).copied().unwrap_or(0.80);
            let scale = if r > 1.0 || g > 1.0 || b > 1.0 {
                1.0 / 255.0
            } else {
                1.0
            };
            [r * scale, g * scale, b * scale]
        }
    }
}

fn material_to_usd(name: &str, mat: &MaterialSpec) -> UsdMaterial {
    let emissive_color = mat.emissive.as_ref().map(|c| {
        let rgb = colour_to_rgb(c);
        [
            rgb[0] * mat.emissive_strength,
            rgb[1] * mat.emissive_strength,
            rgb[2] * mat.emissive_strength,
        ]
    });
    UsdMaterial {
        name: name.to_owned(),
        diffuse_color: colour_to_rgb(&mat.color),
        roughness: mat.roughness,
        metallic: mat.metallic,
        emissive_color,
        opacity: mat.alpha.unwrap_or(1.0),
        ior: 1.5,
    }
}

fn push_geo_prims(children: &mut Vec<UsdPrim>, name: &str, geo: GeoTable, mat_path: &str) {
    let has_polys = geo.polygon_count() > 0;
    let has_curves = geo.prim_count() > geo.polygon_count();
    if has_polys {
        let mut mesh = UsdMesh::from_geo(name, geo.clone());
        mesh.material_binding = Some(mat_path.to_owned());
        children.push(UsdPrim::Mesh(mesh));
    }
    if has_curves {
        let curve_name = if has_polys {
            format!("{name}_curves")
        } else {
            name.to_owned()
        };
        let mut curves = UsdCurves::from_geo(curve_name, geo);
        curves.material_binding = Some(mat_path.to_owned());
        children.push(UsdPrim::Curves(curves));
    }
}

fn build_geo_usd_stage(req: &GeoRequest, eval: &GeoEvalResult) -> Result<UsdStage> {
    let mut stage = UsdStage::new("World");
    stage.doc = Some(format!(
        "Generated by Kerf procedural Geo DAG (hash {:016x})",
        eval.content_hash
    ));
    let mat_spec = req.material.clone().unwrap_or_else(default_material);
    let mat_name = format!("{}_mat", req.name);
    stage.materials.push(material_to_usd(&mat_name, &mat_spec));
    let mat_path = stage.material_path(&mat_name);

    if let Some(split_attr) = req.split_by.as_deref() {
        let pieces = eval
            .geo
            .split_by_prim_int_attr(split_attr)
            .map_err(|e| EngineError::msg(format!("splitting USD geo by `{split_attr}`: {e}")))?;
        let mut group = UsdXform::new(&req.name);
        for (piece_id, piece_geo) in pieces {
            let piece_name = format!("{}_{piece_id}", req.name);
            push_geo_prims(&mut group.children, &piece_name, piece_geo, &mat_path);
        }
        stage.children.push(UsdPrim::Xform(group));
    } else {
        push_geo_prims(&mut stage.children, &req.name, eval.geo.clone(), &mat_path);
    }
    Ok(stage)
}

/// Execute a [`GeoRequest`] (`kerf scene` op `"geo"`), writing optional `.glb`, `.usda`, and
/// constraint JSON.
pub fn run_geo_request(req: &GeoRequest, base_dir: &Path) -> Result<GeoReport> {
    let eval = eval_geo_graph(&req.graph)?;
    let piece_count = if let Some(split_attr) = req.split_by.as_deref() {
        eval.geo
            .split_by_prim_int_attr(split_attr)
            .map(|m| m.len())
            .unwrap_or(1)
    } else if eval.geo.prim_attrs.contains_key("piece") {
        eval.geo
            .split_by_prim_int_attr("piece")
            .map(|m| m.len())
            .unwrap_or(1)
    } else {
        1
    };

    if let Some(c_rel) = &req.constraints_out {
        let c_path = base_dir.join(c_rel);
        if let Some(parent) = c_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| EngineError::msg(format!("making {}: {e}", parent.display())))?;
        }
        let body = serde_json::to_string_pretty(&eval.constraints)
            .map_err(|e| EngineError::msg(format!("serializing constraints: {e}")))?;
        std::fs::write(&c_path, body)
            .map_err(|e| EngineError::msg(format!("writing {}: {e}", c_path.display())))?;
    }

    let (usd_out, usd_bytes) = if let Some(u_rel) = &req.usd_out {
        let u_path = base_dir.join(u_rel);
        if let Some(parent) = u_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| EngineError::msg(format!("making {}: {e}", parent.display())))?;
        }
        let stage = build_geo_usd_stage(req, &eval)?;
        let usda = write_usda(&stage);
        let len = usda.len();
        std::fs::write(&u_path, usda)
            .map_err(|e| EngineError::msg(format!("writing {}: {e}", u_path.display())))?;
        (Some(u_path), len)
    } else {
        (None, 0)
    };

    let (out_path, bytes, nodes, meshes) = if let Some(out_rel) = &req.out {
        let material = req.material.clone().unwrap_or_else(default_material);
        let extras = serde_json::json!({
            "kerf_geo_hash": format!("{:016x}", eval.content_hash),
            "manifold": eval.manifold,
            "fracture_constraints": eval.constraints,
        });
        let spec = SceneSpec {
            name: req.name.clone(),
            asset_extras: Some(extras.to_string()),
            ops: vec![Op::Geo {
                graph: req.graph.clone(),
                split_by: req.split_by.clone(),
                node: NodeSpec {
                    name: Some(req.name.clone()),
                    pos: [0.0; 3],
                    rot: [0.0; 3],
                    scale: [1.0, 1.0, 1.0],
                    extras: None,
                    parent: None,
                },
                material,
            }],
            out: out_rel.clone(),
        };
        let rep = scene_glb::run_scene_spec(&spec, base_dir)?;
        (Some(rep.out), rep.bytes, rep.nodes, rep.meshes)
    } else {
        (None, 0, 0, 0)
    };

    Ok(GeoReport {
        out: out_path,
        bytes,
        usd_out,
        usd_bytes,
        nodes,
        meshes,
        point_count: eval.geo.point_count(),
        prim_count: eval.geo.prim_count(),
        polygon_count: eval.geo.polygon_count(),
        watertight: eval.manifold.watertight,
        euler_characteristic: eval.manifold.euler_characteristic,
        content_hash: format!("{:016x}", eval.content_hash),
        piece_count,
        constraints: eval.constraints,
    })
}
