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

use kerf_geom::geo::{GeoSpreadsheet, GeoTable, ManifoldReport};
pub use kerf_geom::graph::{GeoGraphSpec, GeoNode, GeoOp, VdbBoolMode};
use kerf_geom::sop::{self, FractureConstraint};
use kerf_geom::vdb::{BooleanOp, SparseSdf};
use kerf_interchange::usd::{
    write_usda, UsdCurves, UsdMaterial, UsdMesh, UsdPrim, UsdStage, UsdXform,
};
use kerf_kernel::program::{
    pack_geo_points, CompiledProgram, ProgramUniforms, StageParams, SURFACE_WORKGROUP_SIZE,
};
use kerf_kernel::wrangle::{apply_wrangle_with_eval, WrangleTarget};
use kerf_media::error::{EngineError, Result};
use serde::{Deserialize, Serialize};

mod strike;

use self::strike::strike_solid;
pub use self::strike::{SolidMaterial, SolidStrike};
use crate::backend::{sim_gpu_backend, PointWrangleRequest};
use crate::scene_glb::{self, Colour, MaterialSpec, NodeSpec, Op, SceneSpec};

/// Apply a compiled [`kerf_kernel::program::KernelDomain::Geometry`] Wrangle over `geo`,
/// automatically dispatching onto `kerf-gpu`'s cached `fused_geometry` WGSL compute pipeline
/// via [`sim_gpu_backend`] when a GPU is available and falling back seamlessly to Rayon-parallel
/// CPU bytecode evaluation.
pub(crate) fn apply_wrangle_accelerated(
    geo: &GeoTable,
    program: &CompiledProgram,
    uniforms: &ProgramUniforms,
    target: &WrangleTarget,
    group: Option<&str>,
    recompute_normals: bool,
) -> std::result::Result<GeoTable, kerf_geom::geo::GeoError> {
    apply_wrangle_with_eval(
        geo,
        program,
        uniforms,
        target,
        group,
        recompute_normals,
        |points, u| {
            if !points.is_empty()
                && let Some(backend) = sim_gpu_backend()
                && backend.has_gpu()
            {
                let shader = program.wgsl_cached();
                let packed_pts = pack_geo_points(points);
                let packed_u = u.pack_padded();
                if let Some(out) = backend.eval_point_wrangle(
                    PointWrangleRequest {
                        fingerprint: program.fingerprint(),
                        wgsl: &shader.wgsl,
                        entry_point: shader.entry_point,
                        workgroup_size: SURFACE_WORKGROUP_SIZE,
                    },
                    &packed_u,
                    &packed_pts,
                    points.len(),
                ) {
                    return out;
                }
            }
            program.eval_geometry_slice(points, u)
        },
    )
}

/// Runtime value stored at each evaluated DAG node.
enum NodeValue {
    Geo(GeoTable),
    Vdb(SparseSdf),
}

/// Optional live evaluation context injected by `kerf-compose` (frame time, clip progress, and
/// animated/expression-driven `p0..p7` overrides).
#[derive(Clone, Copy, Debug, Default)]
pub struct GeoEvalContext {
    pub time: Option<f32>,
    pub u: Option<f32>,
    pub param_overrides: [Option<f32>; 8],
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
    /// When set, include a 4-class Geometry Spreadsheet summary (up to this many sample rows).
    #[serde(default)]
    pub spreadsheet_rows: Option<usize>,
    /// Blows on the geometry as one solid body, whose sounds come back as `strikes`.
    #[serde(default)]
    pub strikes: Vec<SolidStrike>,
    /// What the struck body is made of.
    #[serde(default)]
    pub solid: Option<SolidMaterial>,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spreadsheet: Option<GeoSpreadsheet>,
    /// The sound of each asked strike, as `audio.foley` takes it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub strikes: Vec<kerf_audio::foley::FoleyEvent>,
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
    eval_geo_graph_with_context(spec, &GeoEvalContext::default())
}

/// Evaluate a declarative [`GeoGraphSpec`] DAG with optional live frame time / clip parameter
/// overrides injected into Geometry Wrangle nodes.
pub fn eval_geo_graph_with_context(
    spec: &GeoGraphSpec,
    ctx: &GeoEvalContext,
) -> Result<GeoEvalResult> {
    if spec.nodes.is_empty() {
        return Err(EngineError::msg("geo graph has no nodes"));
    }
    let mut values: HashMap<String, NodeValue> = HashMap::with_capacity(spec.nodes.len());
    let mut constraints: Vec<FractureConstraint> = Vec::new();

    for node in &spec.nodes {
        let id = node.id.as_str();
        let val = match &node.op {
            GeoOp::SeedLine {
                start,
                end,
                points,
                closed,
                radius,
            } => NodeValue::Geo(
                sop::seed_line(*start, *end, *points, *closed, *radius)
                    .map_err(|e| map_geo_err(id, e))?,
            ),
            GeoOp::SeedGrid {
                width,
                depth,
                rows,
                cols,
            } => NodeValue::Geo(
                sop::seed_grid(*width, *depth, *rows, *cols).map_err(|e| map_geo_err(id, e))?,
            ),
            GeoOp::SeedBox { size, divs } => {
                NodeValue::Geo(sop::seed_box(*size, *divs).map_err(|e| map_geo_err(id, e))?)
            }
            GeoOp::SeedSphere {
                radius,
                subdivisions,
            } => NodeValue::Geo(
                sop::seed_sphere(*radius, *subdivisions).map_err(|e| map_geo_err(id, e))?,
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
                let mut eff_params = *params;
                for (dst, ov) in eff_params.iter_mut().zip(ctx.param_overrides.iter()) {
                    if let Some(v) = ov {
                        *dst = *v;
                    }
                }
                let uniforms = ProgramUniforms {
                    time: ctx.time.map_or(*time, |t| *time + t),
                    progress: ctx.u.unwrap_or(*u),
                    mix: 1.0,
                    stages: vec![StageParams {
                        p: eff_params,
                        c0: [1.0; 4],
                        c1: [1.0; 4],
                    }],
                    ..Default::default()
                };
                let tgt = WrangleTarget::parse(target);
                let res = apply_wrangle_accelerated(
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

    let spreadsheet = req.spreadsheet_rows.map(|rows| eval.geo.spreadsheet(rows));
    let strikes = match (&req.solid, req.strikes.is_empty()) {
        (_, true) => Vec::new(),
        (Some(solid), false) => strike_solid(&eval.geo, solid, &req.strikes)
            .map_err(|e| EngineError::msg(format!("striking `{}`: {e}", req.name)))?,
        (None, false) => {
            return Err(EngineError::msg(format!(
                "striking `{}`: `strikes` needs `solid`, what the body is made of",
                req.name
            )))
        }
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
        spreadsheet,
        strikes,
    })
}
