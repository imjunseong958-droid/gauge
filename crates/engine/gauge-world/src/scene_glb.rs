//! A 3D scene written as a binary glTF 2.0 file (`.glb`): what `gauge scene build` does.
//!
//! A script says what the scene holds — nodes, shapes, meshes of its own, materials,
//! textures, skins, animations — in the order it adds them, and this makes the meshes,
//! the normals, the buffers and the file. The file is a pure function of the spec: no
//! timestamps, and the JSON in the order and the notation the Python SDK wrote it in.

pub mod json;
pub mod shapes;
pub mod textures;
pub use crate::inverse_design::{
    run_control_annotation_optimize, run_control_annotation_optimize_for_physics,
    run_coupled_control_and_material_optimize, run_coupled_control_annotation_optimize,
    ControlAnnotationOptimizeReport, ControlAnnotationOptimizeRequest, CoupledRolloutMetrics,
};

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use self::json::Json;
use self::shapes::{Geometry, Shape, V3};
use gauge_media::error::{EngineError, Result};

const ARRAY_BUFFER: usize = 34962;
const ELEMENT_ARRAY_BUFFER: usize = 34963;
const FLOAT: usize = 5126;
const UNSIGNED_SHORT: usize = 5123;
const UNSIGNED_INT: usize = 5125;

/// A colour as a script gave it.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Colour {
    /// The four bytes of `#rrggbbaa`.
    Hex([u8; 4]),
    /// sRGB `(r, g, b[, a])`, each from 0 to 1 or from 0 to 255.
    Numbers(Vec<f64>),
}

/// A surface, as glTF's metallic-roughness model has it.
#[derive(Clone, Debug, Deserialize)]
pub struct MaterialSpec {
    pub color: Colour,
    pub roughness: f64,
    pub metallic: f64,
    #[serde(default)]
    pub emissive: Option<Colour>,
    pub emissive_strength: f64,
    /// Which texture colours it, by its place among the scene's textures.
    #[serde(default)]
    pub texture: Option<usize>,
    pub double_sided: bool,
    pub unlit: bool,
    #[serde(default)]
    pub alpha: Option<f64>,
    #[serde(default)]
    pub alpha_mode: Option<String>,
    #[serde(default)]
    pub alpha_cutoff: Option<f64>,
    #[serde(default)]
    pub extras: Option<String>,
}

/// Where a node is and what it is called.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct NodeSpec {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub pos: V3,
    /// Turned about `x`, then `y`, then `z`, in degrees.
    #[serde(default)]
    pub rot: V3,
    #[serde(default = "ones")]
    pub scale: V3,
    #[serde(default)]
    pub extras: Option<String>,
    /// The node it is a child of, by its place among the scene's nodes.
    #[serde(default)]
    pub parent: Option<usize>,
}

fn ones() -> V3 {
    [1.0, 1.0, 1.0]
}

/// A mesh a script made itself, its arrays in files of little-endian numbers.
#[derive(Clone, Debug, Deserialize)]
pub struct MeshArrays {
    /// Three 64-bit floats for each vertex.
    pub positions: PathBuf,
    /// One 32-bit unsigned integer for each corner of each triangle.
    pub indices: PathBuf,
    /// Three 64-bit floats for each vertex; worked out from the faces where left out.
    #[serde(default)]
    pub normals: Option<PathBuf>,
    /// Two 64-bit floats for each vertex.
    #[serde(default)]
    pub uvs: Option<PathBuf>,
    /// Three 64-bit floats for each vertex.
    #[serde(default)]
    pub colors: Option<PathBuf>,
    /// Indices of 32 bits even where 16 would hold them.
    #[serde(default)]
    pub indices_u32: bool,
}

/// One thing a script added to its scene.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    /// An embedded PNG: the next of the scene's textures.
    Texture { path: PathBuf },
    /// A node with no mesh, for others to be children of.
    Group { node: NodeSpec },
    Shape {
        shape: Shape,
        node: NodeSpec,
        material: MaterialSpec,
    },
    Mesh {
        #[serde(flatten)]
        arrays: MeshArrays,
        node: NodeSpec,
        material: MaterialSpec,
    },
    /// A mesh bound to joints: a node for each joint, then the mesh's own.
    SkinnedMesh {
        #[serde(flatten)]
        arrays: MeshArrays,
        /// Four 16-bit unsigned integers for each vertex.
        joints: PathBuf,
        /// Four 64-bit floats for each vertex.
        weights: PathBuf,
        joint_anchors: Vec<V3>,
        /// A column-major 4x4 matrix of 32-bit floats for each joint; the shift by minus
        /// its anchor where left out.
        #[serde(default)]
        inverse_bind: Option<PathBuf>,
        #[serde(default)]
        joint_names: Option<Vec<String>>,
        #[serde(default)]
        joint_extras: Option<Vec<Option<String>>>,
        node: NodeSpec,
        material: MaterialSpec,
    },
    /// A bridge truss: a group node, then a node for each of its bars.
    Truss {
        node: NodeSpec,
        start: V3,
        end: V3,
        height: f64,
        width: f64,
        bays: i64,
        bar_radius: f64,
        material: MaterialSpec,
    },
    /// Procedural Houdini-style SOP + SparseSdf + Geometry Wrangle DAG node(s).
    Geo {
        graph: crate::geo_graph::GeoGraphSpec,
        #[serde(default)]
        split_by: Option<String>,
        node: NodeSpec,
        material: MaterialSpec,
    },
    Animate {
        node: usize,
        times: Vec<f64>,
        #[serde(default)]
        translations: Option<Vec<V3>>,
        #[serde(default)]
        rotations_deg: Option<Vec<V3>>,
        #[serde(default)]
        rotations_quat: Option<Vec<[f64; 4]>>,
        #[serde(default)]
        scales: Option<Vec<V3>>,
        name: String,
    },
    /// Set a node's extras, or with none take them away.
    NodeExtras {
        node: usize,
        #[serde(default)]
        extras: Option<String>,
    },
}

/// What `gauge scene build` reads.
#[derive(Clone, Debug, Deserialize)]
pub struct SceneSpec {
    pub name: String,
    #[serde(default)]
    pub asset_extras: Option<String>,
    #[serde(default)]
    pub ops: Vec<Op>,
    /// The `.glb` to write.
    pub out: PathBuf,
}

/// What `gauge scene` reads: a scene to build, a texture to make, a picture to write as a PNG,
/// reference frames to project onto an authored mesh's UV atlas, an on-the-fly UV-free VDTM
/// novel-view camera projection render, or a procedural SOP/VDB/Wrangle geometry graph (`geo`).
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SceneRequest {
    Build(SceneSpec),
    Texture(textures::TextureSpec),
    Png(textures::PngSpec),
    Project(Box<crate::projection::ProjectSpec>),
    Vdtm(Box<crate::projection::VdtmSpec>),
    Geo(Box<crate::geo_graph::GeoRequest>),
    Sim(Box<crate::sim_graph::SimRequest>),
    InverseDesign(Box<crate::inverse_design::InverseDesignRequest>),
    EnvRollout(Box<crate::env::EnvRolloutRequest>),
    DatasetExport(Box<crate::env::DatasetExportRequest>),
    #[serde(rename = "real2sim")]
    Real2Sim(serde_json::Map<String, serde_json::Value>),
}

impl SceneRequest {
    /// Every filesystem output path (file or output directory) this request writes to, resolved
    /// against `base_dir`. Exhaustively matches all variants so CLI and worker sandboxes enforce
    /// one single source of truth.
    pub fn output_paths(&self, base_dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let push = |paths: &mut Vec<PathBuf>, p: &Path| {
            paths.push(if p.is_absolute() {
                p.to_path_buf()
            } else {
                base_dir.join(p)
            });
        };
        let push_opt = |paths: &mut Vec<PathBuf>, opt: Option<&PathBuf>| {
            if let Some(p) = opt {
                push(paths, p);
            }
        };
        match self {
            Self::Build(spec) => push(&mut out, &spec.out),
            Self::Texture(spec) => push(&mut out, &spec.out),
            Self::Png(spec) => push(&mut out, &spec.out),
            Self::Project(spec) => {
                push(&mut out, &spec.out);
                push_opt(&mut out, spec.filled_out.as_ref());
                push_opt(&mut out, spec.trust_out.as_ref());
                push_opt(&mut out, spec.residual_out.as_ref());
                push_opt(&mut out, spec.specular_out.as_ref());
                push_opt(&mut out, spec.precision_out.as_ref());
                push_opt(&mut out, spec.anisotropy_out.as_ref());
                if let Some(sa) = &spec.shadow_albedo {
                    push_opt(&mut out, sa.albedo_out.as_ref());
                    push_opt(&mut out, sa.visibility_out.as_ref());
                    push_opt(&mut out, sa.irradiance_out.as_ref());
                }
                if let Some(disp) = &spec.displacement {
                    push_opt(&mut out, disp.ghosting_out.as_ref());
                    push_opt(&mut out, disp.displacement_uv_out.as_ref());
                    push_opt(&mut out, disp.displacement_world_out.as_ref());
                    push_opt(&mut out, disp.slip_out.as_ref());
                    push_opt(&mut out, disp.normal_offset_out.as_ref());
                    push_opt(&mut out, disp.condition_out.as_ref());
                }
            }
            Self::Vdtm(spec) => {
                push(&mut out, &spec.out);
                push_opt(&mut out, spec.alpha_out.as_ref());
                push_opt(&mut out, spec.trust_out.as_ref());
                push_opt(&mut out, spec.residual_out.as_ref());
                push_opt(&mut out, spec.depth_out.as_ref());
                push_opt(&mut out, spec.precision_out.as_ref());
            }
            Self::Geo(spec) => {
                push_opt(&mut out, spec.out.as_ref());
                push_opt(&mut out, spec.usd_out.as_ref());
                push_opt(&mut out, spec.constraints_out.as_ref());
            }
            Self::Sim(spec) => {
                push_opt(&mut out, spec.usd_out.as_ref());
                match &spec.solver {
                    crate::sim_graph::SimSolverSpec::SmokeFluid { exr_out, .. } => {
                        push_opt(&mut out, exr_out.as_ref());
                    }
                    crate::sim_graph::SimSolverSpec::Mpm { gvdb_out, .. } => {
                        push_opt(&mut out, gvdb_out.as_ref());
                    }
                    crate::sim_graph::SimSolverSpec::RbdFracture { .. }
                    | crate::sim_graph::SimSolverSpec::IpcCloth { .. }
                    | crate::sim_graph::SimSolverSpec::Articulation { .. }
                    | crate::sim_graph::SimSolverSpec::CosseratRod { .. }
                    | crate::sim_graph::SimSolverSpec::Coupled { .. }
                    | crate::sim_graph::SimSolverSpec::PortHamiltonian { .. }
                    | crate::sim_graph::SimSolverSpec::TetFem(_) => {}
                }
            }
            Self::InverseDesign(spec) => push_opt(&mut out, spec.usd_out.as_ref()),
            Self::EnvRollout(_) | Self::Real2Sim(_) => {}
            Self::DatasetExport(spec) => push(&mut out, &spec.output_dir),
        }
        out
    }
}

/// Run a [`SceneRequest`] whose paths are from `base_dir`; the answer as one line of JSON.
pub fn run_scene_request(request: &SceneRequest, base_dir: &Path) -> Result<String> {
    let said = match request {
        SceneRequest::Build(spec) => serde_json::to_string(&run_scene_spec(spec, base_dir)?),
        SceneRequest::Texture(spec) => {
            serde_json::to_string(&textures::run_texture_spec(spec, base_dir)?)
        }
        SceneRequest::Png(spec) => serde_json::to_string(&textures::run_png_spec(spec, base_dir)?),
        SceneRequest::Project(spec) => {
            serde_json::to_string(&crate::projection::run_project_spec(spec, base_dir)?)
        }
        SceneRequest::Vdtm(spec) => {
            serde_json::to_string(&crate::projection::run_vdtm_spec(spec, base_dir)?)
        }
        SceneRequest::Geo(spec) => {
            serde_json::to_string(&crate::geo_graph::run_geo_request(spec, base_dir)?)
        }
        SceneRequest::Sim(spec) => {
            serde_json::to_string(&crate::sim_graph::run_sim_request(spec, base_dir)?)
        }
        SceneRequest::InverseDesign(spec) => {
            serde_json::to_string(&crate::inverse_design::run_inverse_design(spec, base_dir)?)
        }
        SceneRequest::EnvRollout(spec) => {
            serde_json::to_string(&crate::env::run_env_rollout(spec)?)
        }
        SceneRequest::DatasetExport(spec) => {
            serde_json::to_string(&crate::env::export_dataset_batch(spec, base_dir)?)
        }
        SceneRequest::Real2Sim(spec) => {
            serde_json::to_string(&crate::env::SimEnv::run_standalone_real2sim_json(
                &serde_json::Value::Object(spec.clone()),
            )?)
        }
    };
    said.map_err(|e| EngineError::msg(format!("writing the answer: {e}")))
}

/// What `gauge scene build` answers.
#[derive(Clone, Debug, Serialize)]
pub struct SceneReport {
    pub out: PathBuf,
    pub bytes: usize,
    pub nodes: usize,
    pub meshes: usize,
}

/// Extras as they go in the file: the JSON a spec gives as text, kept to the letter.
/// The one who writes the spec chooses its notation, down to the digits of a number, which
/// reading it here and writing it again would not keep.
fn extras_of(text: &str) -> Result<Json> {
    if serde_json::from_str::<serde::de::IgnoredAny>(text).is_err() {
        return refuse(format!("extras are not JSON: {text}"));
    }
    Ok(Json::Raw(text.trim().to_owned()))
}

fn refuse<T>(what: impl Into<String>) -> Result<T> {
    Err(EngineError::msg(what.into()))
}

/// The buffer of a `.glb`, each run of bytes in it starting on a multiple of four.
#[derive(Default)]
struct Bin {
    buf: Vec<u8>,
    views: Vec<Json>,
    accessors: Vec<Json>,
}

impl Bin {
    fn align(&mut self) {
        while !self.buf.len().is_multiple_of(4) {
            self.buf.push(0);
        }
    }

    fn bytes(&mut self, data: &[u8], target: Option<usize>) -> usize {
        self.align();
        let offset = self.buf.len();
        self.buf.extend_from_slice(data);
        self.align();
        let mut view = Json::Object(vec![
            ("buffer".to_owned(), Json::Int(0)),
            ("byteOffset".to_owned(), Json::int(offset)),
            ("byteLength".to_owned(), Json::int(data.len())),
        ]);
        if let Some(target) = target {
            view.set("target", Json::int(target));
        }
        self.views.push(view);
        self.views.len() - 1
    }

    fn accessor(&mut self, view: usize, component: usize, count: usize, kind: &str) -> usize {
        self.accessors.push(Json::Object(vec![
            ("bufferView".to_owned(), Json::int(view)),
            ("componentType".to_owned(), Json::int(component)),
            ("count".to_owned(), Json::int(count)),
            ("type".to_owned(), Json::text(kind)),
        ]));
        self.accessors.len() - 1
    }

    /// Vectors of `arity` numbers as 32-bit floats; with `bounds`, the least and the most
    /// of each of their numbers as they were given.
    fn floats(
        &mut self,
        values: &[f64],
        arity: usize,
        bounds: bool,
        target: Option<usize>,
        what: &str,
    ) -> Result<usize> {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for v in values {
            let narrow = *v as f32;
            if v.is_finite() && !narrow.is_finite() {
                return refuse(format!("{what} hold a number too large for a 32-bit float"));
            }
            raw.extend_from_slice(&narrow.to_le_bytes());
        }
        let count = values.len() / arity;
        let view = self.bytes(&raw, target);
        let kind = ["", "SCALAR", "VEC2", "VEC3", "VEC4"][arity];
        let at = self.accessor(view, FLOAT, count, kind);
        if bounds && count > 0 {
            if values.iter().any(|v| !v.is_finite()) {
                return refuse(format!("{what} hold a number that is not finite"));
            }
            let of = |pick: fn(f64, f64) -> f64| -> Vec<f64> {
                (0..arity)
                    .map(|c| {
                        let mut found = values[c];
                        for row in values.chunks(arity).skip(1) {
                            found = pick(found, row[c]);
                        }
                        // A zero bound is written as `0.0` whichever zero came first.
                        found + 0.0
                    })
                    .collect()
            };
            let least = of(|a, b| if b < a { b } else { a });
            let most = of(|a, b| if b > a { b } else { a });
            self.accessors[at].set("min", Json::floats(&least));
            self.accessors[at].set("max", Json::floats(&most));
        }
        Ok(at)
    }

    /// Triangle corners, as 16-bit integers where they fit and `wide` does not ask for 32.
    fn indices(&mut self, indices: &[u32], wide: bool) -> usize {
        let least = indices.iter().copied().min().unwrap_or(0);
        let most = indices.iter().copied().max().unwrap_or(0);
        // 65535 is kept for a restart of the primitive, so it is not an index of 16 bits.
        let wide = wide || most >= 65535;
        let raw: Vec<u8> = if wide {
            indices.iter().flat_map(|i| i.to_le_bytes()).collect()
        } else {
            indices
                .iter()
                .flat_map(|i| (*i as u16).to_le_bytes())
                .collect()
        };
        let view = self.bytes(&raw, Some(ELEMENT_ARRAY_BUFFER));
        let component = if wide { UNSIGNED_INT } else { UNSIGNED_SHORT };
        let at = self.accessor(view, component, indices.len(), "SCALAR");
        self.accessors[at].set("min", Json::ints(&[least as usize]));
        self.accessors[at].set("max", Json::ints(&[most as usize]));
        at
    }
}

fn srgb_to_linear(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0) + 0.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl Colour {
    /// Linear red, green and blue, and the alpha as given.
    fn linear(&self) -> Result<[f64; 4]> {
        match self {
            Self::Hex(bytes) => {
                let [r, g, b, a] = bytes.map(|v| f64::from(v) / 255.0);
                Ok([
                    srgb_to_linear(r),
                    srgb_to_linear(g),
                    srgb_to_linear(b),
                    a.clamp(0.0, 1.0) + 0.0,
                ])
            }
            Self::Numbers(values) => {
                if values.len() < 3 {
                    return refuse("a colour has fewer than three numbers");
                }
                let mut rgb = [values[0], values[1], values[2]];
                if rgb.iter().any(|v| *v > 1.0) {
                    rgb = rgb.map(|v| v / 255.0);
                }
                let a = match values.get(3) {
                    Some(a) if *a > 1.0 => a / 255.0,
                    Some(a) => *a,
                    None => 1.0,
                };
                Ok([
                    srgb_to_linear(rgb[0]),
                    srgb_to_linear(rgb[1]),
                    srgb_to_linear(rgb[2]),
                    a.clamp(0.0, 1.0) + 0.0,
                ])
            }
        }
    }
}

/// `value` to `places` decimals, for telling two materials apart: one zero for both.
fn rounded(value: f64, places: usize) -> String {
    let text = format!("{value:.places$}");
    if text
        .trim_start_matches('-')
        .chars()
        .all(|c| c == '0' || c == '.')
    {
        return text.trim_start_matches('-').to_owned();
    }
    text
}

fn clamped(value: f64, least: f64, most: f64) -> f64 {
    // Nought comes out as plain nought, whichever sign it went in with.
    value.min(most).max(least) + 0.0
}

/// Unit quaternion `(x, y, z, w)` of a turn about `x`, then `y`, then `z`, in degrees.
fn quaternion_of_euler(rot: V3) -> [f64; 4] {
    gauge_geom::lie::Quat::euler_zyx_deg_product(rot[0], rot[1], rot[2]).to_xyzw()
}

#[derive(Default)]
struct Scene {
    bin: Bin,
    nodes: Vec<Json>,
    roots: Vec<usize>,
    meshes: Vec<Json>,
    materials: Vec<Json>,
    material_of: HashMap<String, usize>,
    textures: Vec<Json>,
    images: Vec<Json>,
    skins: Vec<Json>,
    animations: Vec<Json>,
    extensions: BTreeSet<&'static str>,
}

/// The arrays of a mesh, read.
struct Arrays {
    positions: Vec<V3>,
    indices: Vec<u32>,
    normals: Option<Vec<f64>>,
    uvs: Option<Vec<f64>>,
    colors: Option<Vec<f64>>,
    wide: bool,
}

fn read_f64(path: &Path, what: &str) -> Result<Vec<f64>> {
    let raw = std::fs::read(path)
        .map_err(|e| EngineError::msg(format!("reading {what} {}: {e}", path.display())))?;
    let (numbers, rest) = raw.as_chunks::<8>();
    if !rest.is_empty() {
        return refuse(format!("{what} {} are not 64-bit floats", path.display()));
    }
    Ok(numbers.iter().map(|b| f64::from_le_bytes(*b)).collect())
}

fn read_per_vertex(path: &Path, arity: usize, vertices: usize, what: &str) -> Result<Vec<f64>> {
    let values = read_f64(path, what)?;
    if values.len() != vertices * arity {
        return refuse(format!(
            "{what} {} hold {} numbers, not {arity} for each of {vertices} vertices",
            path.display(),
            values.len()
        ));
    }
    Ok(values)
}

impl Arrays {
    fn read(arrays: &MeshArrays, base: &Path) -> Result<Self> {
        let flat = read_f64(&base.join(&arrays.positions), "positions")?;
        let (rows, rest) = flat.as_chunks::<3>();
        if rows.is_empty() || !rest.is_empty() {
            return refuse("a mesh's positions are not three numbers for each of some vertices");
        }
        let positions = rows.to_vec();
        let path = base.join(&arrays.indices);
        let raw = std::fs::read(&path)
            .map_err(|e| EngineError::msg(format!("reading indices {}: {e}", path.display())))?;
        let (words, rest) = raw.as_chunks::<4>();
        if words.is_empty() || !rest.is_empty() || !words.len().is_multiple_of(3) {
            return refuse("a mesh's indices are not three for each of some triangles");
        }
        let indices: Vec<u32> = words.iter().map(|b| u32::from_le_bytes(*b)).collect();
        if indices.iter().any(|i| *i as usize >= positions.len()) {
            return refuse(format!(
                "a mesh's indices reach past its {} vertices",
                positions.len()
            ));
        }
        let per_vertex = |path: &Option<PathBuf>, arity: usize, what: &str| {
            path.as_ref()
                .map(|p| read_per_vertex(&base.join(p), arity, positions.len(), what))
                .transpose()
        };
        Ok(Self {
            normals: per_vertex(&arrays.normals, 3, "normals")?,
            uvs: per_vertex(&arrays.uvs, 2, "uvs")?,
            colors: per_vertex(&arrays.colors, 3, "colors")?,
            wide: arrays.indices_u32,
            positions,
            indices,
        })
    }

    fn of(geometry: Geometry) -> Self {
        Self {
            normals: Some(geometry.normals.into_iter().flatten().collect()),
            uvs: Some(geometry.uvs.into_iter().flatten().collect()),
            colors: None,
            wide: false,
            positions: geometry.positions,
            indices: geometry.indices,
        }
    }
}

impl Scene {
    fn texture(&mut self, png: &[u8]) {
        let view = self.bin.bytes(png, None);
        self.images.push(Json::Object(vec![
            ("bufferView".to_owned(), Json::int(view)),
            ("mimeType".to_owned(), Json::text("image/png")),
        ]));
        self.textures.push(Json::Object(vec![
            ("source".to_owned(), Json::int(self.images.len() - 1)),
            ("sampler".to_owned(), Json::Int(0)),
        ]));
    }

    /// The place of `spec` among the scene's materials: the one already there that it is
    /// the same as, or a new one.
    fn material(&mut self, spec: &MaterialSpec) -> Result<usize> {
        let mut rgba = spec.color.linear()?;
        if let Some(alpha) = spec.alpha {
            rgba[3] = clamped(alpha, 0.0, 1.0);
        }
        let emissive = spec.emissive.as_ref().map(Colour::linear).transpose()?;
        let roughness = clamped(spec.roughness, 0.045, 1.0);
        let metallic = clamped(spec.metallic, 0.0, 1.0);
        let strength = if spec.emissive_strength > 0.0 {
            spec.emissive_strength
        } else {
            0.0
        };
        let mode = spec
            .alpha_mode
            .as_deref()
            .filter(|m| !m.is_empty())
            .map(str::to_uppercase);
        if let Some(mode) = &mode
            && !["OPAQUE", "MASK", "BLEND"].contains(&mode.as_str())
        {
            return refuse(format!(
                "a material's alpha mode is {mode}: not opaque, mask or blend"
            ));
        }
        if let Some(texture) = spec.texture
            && texture >= self.textures.len()
        {
            return refuse(format!(
                "a material is coloured by texture {texture}, and there are {}",
                self.textures.len()
            ));
        }
        let extras = spec.extras.as_deref().map(extras_of).transpose()?;
        let key = format!(
            "{}|{}|{}|{}|{}|{:?}|{}|{}|{}|{}|{}",
            rgba.map(|v| rounded(v, 5)).join(","),
            rounded(roughness, 4),
            rounded(metallic, 4),
            emissive.map_or("-".to_owned(), |e| [e[0], e[1], e[2]]
                .map(|v| rounded(v, 5))
                .join(",")),
            rounded(strength, 4),
            spec.texture,
            spec.double_sided,
            spec.unlit,
            mode.clone()
                .unwrap_or_else(|| if rgba[3] < 0.999 { "BLEND" } else { "OPAQUE" }.to_owned()),
            spec.alpha_cutoff.map_or("-".to_owned(), |c| rounded(c, 4)),
            extras.as_ref().map_or("-".to_owned(), Json::to_text),
        );
        if let Some(at) = self.material_of.get(&key) {
            return Ok(*at);
        }
        let mut pbr = Json::Object(vec![
            ("baseColorFactor".to_owned(), Json::floats(&rgba)),
            ("metallicFactor".to_owned(), Json::Float(metallic)),
            ("roughnessFactor".to_owned(), Json::Float(roughness)),
        ]);
        if let Some(texture) = spec.texture {
            pbr.set(
                "baseColorTexture",
                Json::Object(vec![("index".to_owned(), Json::int(texture))]),
            );
        }
        let mut entry = Json::Object(vec![
            ("pbrMetallicRoughness".to_owned(), pbr),
            ("doubleSided".to_owned(), Json::Bool(spec.double_sided)),
        ]);
        let mode = mode.or_else(|| (rgba[3] < 0.999).then(|| "BLEND".to_owned()));
        if let Some(mode) = mode.filter(|m| m != "OPAQUE") {
            entry.set("alphaMode", Json::text(&mode));
            if let (true, Some(cutoff)) = (mode == "MASK", spec.alpha_cutoff) {
                entry.set("alphaCutoff", Json::Float(clamped(cutoff, 0.0, 1.0)));
            }
        }
        let mut extensions = Json::object();
        if let Some(e) = emissive {
            entry.set("emissiveFactor", Json::floats(&e[..3]));
            if spec.emissive_strength != 1.0 {
                extensions.set(
                    "KHR_materials_emissive_strength",
                    Json::Object(vec![("emissiveStrength".to_owned(), Json::Float(strength))]),
                );
                self.extensions.insert("KHR_materials_emissive_strength");
            }
        }
        if spec.unlit {
            extensions.set("KHR_materials_unlit", Json::object());
            self.extensions.insert("KHR_materials_unlit");
        }
        if extensions != Json::object() {
            entry.set("extensions", extensions);
        }
        if let Some(extras) = extras {
            entry.set("extras", extras);
        }
        self.materials.push(entry);
        self.material_of.insert(key, self.materials.len() - 1);
        Ok(self.materials.len() - 1)
    }

    fn node(&mut self, spec: &NodeSpec, mesh: Option<usize>) -> Result<usize> {
        let mut node = Json::object();
        if let Some(name) = spec.name.as_deref().filter(|n| !n.is_empty()) {
            node.set("name", Json::text(name));
        }
        if let Some(mesh) = mesh {
            node.set("mesh", Json::int(mesh));
        }
        if spec.pos.iter().any(|v| v.abs() > 1e-9) {
            node.set("translation", Json::floats(&spec.pos));
        }
        if spec.rot.iter().any(|v| v.abs() > 1e-9) {
            node.set("rotation", Json::floats(&quaternion_of_euler(spec.rot)));
        }
        if spec.scale.iter().any(|v| (v - 1.0).abs() > 1e-9) {
            node.set("scale", Json::floats(&spec.scale));
        }
        if let Some(extras) = &spec.extras {
            node.set("extras", extras_of(extras)?);
        }
        let at = self.nodes.len();
        match spec.parent {
            Some(parent) => {
                let Some(parent) = self.nodes.get_mut(parent) else {
                    return refuse(format!("a node is a child of node {parent}, not yet made"));
                };
                if parent.get("children").is_none() {
                    parent.set("children", Json::List(Vec::new()));
                }
                if let Some(Json::List(children)) = parent.get_mut("children") {
                    children.push(Json::int(at));
                }
            }
            None => self.roots.push(at),
        }
        self.nodes.push(node);
        Ok(at)
    }

    /// The attributes of a mesh's one primitive, pushed in the order a `.glb` has them.
    fn primitive(
        &mut self,
        arrays: &Arrays,
        skin: Option<(&[u8], &[f64])>,
        material: usize,
    ) -> Result<usize> {
        if arrays.positions.is_empty() || arrays.indices.is_empty() {
            return refuse("a mesh has no triangles");
        }
        let flat: Vec<f64> = arrays.positions.iter().flatten().copied().collect();
        let normals = match &arrays.normals {
            Some(given) => given.clone(),
            None => shapes::vertex_normals(&arrays.positions, &arrays.indices)
                .into_iter()
                .flatten()
                .collect(),
        };
        let buffer = Some(ARRAY_BUFFER);
        let position = self.bin.floats(&flat, 3, true, buffer, "positions")?;
        let normal = self.bin.floats(&normals, 3, false, buffer, "normals")?;
        let indices = self.bin.indices(&arrays.indices, arrays.wide);
        let mut attributes = Json::Object(vec![
            ("POSITION".to_owned(), Json::int(position)),
            ("NORMAL".to_owned(), Json::int(normal)),
        ]);
        if let Some((joints, weights)) = skin {
            let view = self.bin.bytes(joints, buffer);
            let at = self
                .bin
                .accessor(view, UNSIGNED_SHORT, joints.len() / 8, "VEC4");
            attributes.set("JOINTS_0", Json::int(at));
            let at = self.bin.floats(weights, 4, false, buffer, "weights")?;
            attributes.set("WEIGHTS_0", Json::int(at));
        }
        if let Some(uvs) = &arrays.uvs {
            let at = self.bin.floats(uvs, 2, false, buffer, "uvs")?;
            attributes.set("TEXCOORD_0", Json::int(at));
        }
        if let Some(colors) = &arrays.colors {
            let at = self.bin.floats(colors, 3, false, buffer, "colors")?;
            attributes.set("COLOR_0", Json::int(at));
        }
        Ok(self.mesh_of(attributes, indices, material))
    }

    fn mesh_of(&mut self, attributes: Json, indices: usize, material: usize) -> usize {
        self.meshes.push(Json::Object(vec![(
            "primitives".to_owned(),
            Json::List(vec![Json::Object(vec![
                ("attributes".to_owned(), attributes),
                ("indices".to_owned(), Json::int(indices)),
                ("material".to_owned(), Json::int(material)),
            ])]),
        )]));
        self.meshes.len() - 1
    }

    fn mesh(&mut self, arrays: &Arrays, node: &NodeSpec, material: &MaterialSpec) -> Result<usize> {
        let material = self.material(material)?;
        let mesh = self.primitive(arrays, None, material)?;
        self.node(node, Some(mesh))
    }

    #[expect(clippy::too_many_arguments, reason = "the parts of one skinned mesh")]
    fn skinned(
        &mut self,
        arrays: &Arrays,
        joints: &[u8],
        weights: &[f64],
        anchors: &[V3],
        inverse_bind: Option<Vec<u8>>,
        names: Option<&[String]>,
        extras: Option<&[Option<String>]>,
        node: &NodeSpec,
        material: &MaterialSpec,
    ) -> Result<()> {
        let material = self.material(material)?;
        // Built before its joints are: its attributes come first in the buffer.
        let mesh_attributes = self.primitive(arrays, Some((joints, weights)), material)?;
        let mut joint_nodes = Vec::with_capacity(anchors.len());
        let mut matrices = Vec::with_capacity(anchors.len() * 64);
        for (k, anchor) in anchors.iter().enumerate() {
            let name = match names {
                Some(names) => names[k].clone(),
                None => format!("handle_{k}"),
            };
            let joint = NodeSpec {
                name: Some(name),
                pos: *anchor,
                rot: [0.0; 3],
                scale: ones(),
                extras: extras.and_then(|e| e[k].clone()),
                parent: node.parent,
            };
            joint_nodes.push(self.node(&joint, None)?);
            // The shift by minus the anchor, column-major: a joint at rest undoes it.
            let mut m = [0.0f32; 16];
            (m[0], m[5], m[10], m[15]) = (1.0, 1.0, 1.0, 1.0);
            (m[12], m[13], m[14]) = (-anchor[0] as f32, -anchor[1] as f32, -anchor[2] as f32);
            if m[12..15].iter().any(|v| !v.is_finite()) {
                return refuse(format!(
                    "joint {k} is anchored further off than a file can say"
                ));
            }
            matrices.extend(m.iter().flat_map(|v| v.to_le_bytes()));
        }
        let matrices = inverse_bind.unwrap_or(matrices);
        // Bind matrices are no vertex attribute, and their view says no target.
        let view = self.bin.bytes(&matrices, None);
        let bind = self.bin.accessor(view, FLOAT, anchors.len(), "MAT4");
        self.skins.push(Json::Object(vec![
            ("joints".to_owned(), Json::ints(&joint_nodes)),
            ("inverseBindMatrices".to_owned(), Json::int(bind)),
        ]));
        let skin = self.skins.len() - 1;
        let mesh_node = NodeSpec {
            pos: [0.0; 3],
            rot: [0.0; 3],
            scale: ones(),
            ..node.clone()
        };
        let at = self.node(&mesh_node, Some(mesh_attributes))?;
        self.nodes[at].set("skin", Json::int(skin));
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "the channels of one node")]
    fn animate(
        &mut self,
        node: usize,
        times: &[f64],
        translations: Option<&[V3]>,
        rotations_deg: Option<&[V3]>,
        rotations_quat: Option<&[[f64; 4]]>,
        scales: Option<&[V3]>,
        name: &str,
    ) -> Result<()> {
        if translations.is_none()
            && rotations_deg.is_none()
            && rotations_quat.is_none()
            && scales.is_none()
        {
            return Ok(());
        }
        if node >= self.nodes.len() {
            return refuse(format!("node {node} is animated, and there is none"));
        }
        let keys = times.len();
        let lengths = [
            translations.map(<[V3]>::len),
            rotations_deg.map(<[V3]>::len),
            rotations_quat.map(<[[f64; 4]]>::len),
            scales.map(<[V3]>::len),
        ];
        if keys == 0 || lengths.iter().flatten().any(|n| *n != keys) {
            return refuse("an animation has not one value for each of its times");
        }
        if times[0] < 0.0 || times.windows(2).any(|pair| pair[1] < pair[0]) {
            return refuse(
                "an animation's times do not start at nought or later and go on from there",
            );
        }
        let input = self
            .bin
            .floats(times, 1, true, None, "an animation's times")?;
        let mut samplers = Vec::new();
        let mut channels: Vec<(usize, &str)> = Vec::new();
        let mut channel = |samplers: &mut Vec<Json>, output: usize, path: &'static str| {
            samplers.push(Json::Object(vec![
                ("input".to_owned(), Json::int(input)),
                ("output".to_owned(), Json::int(output)),
                ("interpolation".to_owned(), Json::text("LINEAR")),
            ]));
            channels.push((samplers.len() - 1, path));
        };
        let flat3 = |rows: &[V3]| -> Vec<f64> { rows.iter().flatten().copied().collect() };
        if let Some(rows) = translations {
            let output = self
                .bin
                .floats(&flat3(rows), 3, false, None, "translations")?;
            channel(&mut samplers, output, "translation");
        }
        let raw: Option<Vec<[f64; 4]>> = match (rotations_deg, rotations_quat) {
            (Some(deg), _) => Some(deg.iter().map(|r| quaternion_of_euler(*r)).collect()),
            (None, Some(quat)) => Some(quat.to_vec()),
            (None, None) => None,
        };
        if let Some(raw) = raw {
            let mut quats: Vec<[f64; 4]> = Vec::with_capacity(raw.len());
            for q in raw {
                let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
                let mut q = if n > 1e-12 {
                    q.map(|v| v / n)
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                };
                // Of the two quaternions of one turn, the one nearer the key before: a
                // player then turns the short way between them.
                if let Some(prev) = quats.last()
                    && prev[0] * q[0] + prev[1] * q[1] + prev[2] * q[2] + prev[3] * q[3] < 0.0
                {
                    q = q.map(|v| -v);
                }
                quats.push(q);
            }
            let flat: Vec<f64> = quats.iter().flatten().copied().collect();
            let output = self.bin.floats(&flat, 4, false, None, "rotations")?;
            channel(&mut samplers, output, "rotation");
        }
        if let Some(rows) = scales {
            let output = self.bin.floats(&flat3(rows), 3, false, None, "scales")?;
            channel(&mut samplers, output, "scale");
        }
        let target = |path: &str| {
            Json::Object(vec![
                ("node".to_owned(), Json::int(node)),
                ("path".to_owned(), Json::text(path)),
            ])
        };
        let made = |base: usize| -> Vec<Json> {
            channels
                .iter()
                .map(|(sampler, path)| {
                    Json::Object(vec![
                        ("sampler".to_owned(), Json::int(base + sampler)),
                        ("target".to_owned(), target(path)),
                    ])
                })
                .collect()
        };
        let existing = self
            .animations
            .iter_mut()
            .find(|a| a.get("name") == Some(&Json::text(name)));
        match existing {
            Some(animation) => {
                let base = match animation.get("samplers") {
                    Some(Json::List(list)) => list.len(),
                    _ => 0,
                };
                if let Some(Json::List(list)) = animation.get_mut("samplers") {
                    list.extend(samplers);
                }
                // One channel for a node's path: a new one takes the place of the old.
                let taken: Vec<Json> = channels.iter().map(|(_, path)| target(path)).collect();
                if let Some(Json::List(list)) = animation.get_mut("channels") {
                    list.retain(|c| c.get("target").is_none_or(|t| !taken.contains(t)));
                    list.extend(made(base));
                }
            }
            None => self.animations.push(Json::Object(vec![
                ("name".to_owned(), Json::text(name)),
                ("channels".to_owned(), Json::List(made(0))),
                ("samplers".to_owned(), Json::List(samplers)),
            ])),
        }
        Ok(())
    }

    fn apply(&mut self, op: &Op, base: &Path) -> Result<()> {
        match op {
            Op::Texture { path } => {
                let path = base.join(path);
                let png = std::fs::read(&path).map_err(|e| {
                    EngineError::msg(format!("reading texture {}: {e}", path.display()))
                })?;
                if !png.starts_with(b"\x89PNG\r\n\x1a\n") {
                    return refuse(format!("texture {} is not a PNG", path.display()));
                }
                self.texture(&png);
            }
            Op::Group { node } => {
                self.node(node, None)?;
            }
            Op::Shape {
                shape,
                node,
                material,
            } => {
                let geometry = shape.geometry().map_err(EngineError::msg)?;
                self.mesh(&Arrays::of(geometry), node, material)?;
            }
            Op::Mesh {
                arrays,
                node,
                material,
            } => {
                self.mesh(&Arrays::read(arrays, base)?, node, material)?;
            }
            Op::SkinnedMesh {
                arrays,
                joints,
                weights,
                joint_anchors,
                inverse_bind,
                joint_names,
                joint_extras,
                node,
                material,
            } => {
                let arrays = Arrays::read(arrays, base)?;
                let vertices = arrays.positions.len();
                let count = joint_anchors.len();
                let path = base.join(joints);
                let joints = std::fs::read(&path).map_err(|e| {
                    EngineError::msg(format!("reading joints {}: {e}", path.display()))
                })?;
                if joints.len() != vertices * 8 {
                    return refuse(format!(
                        "joints are {} bytes, not 8 for each of {vertices} vertices",
                        joints.len()
                    ));
                }
                let (each, _) = joints.as_chunks::<2>();
                if count == 0
                    || each
                        .iter()
                        .any(|j| u16::from_le_bytes(*j) as usize >= count)
                {
                    return refuse(format!(
                        "a vertex is bound to a joint past the {count} there are"
                    ));
                }
                let weights = read_per_vertex(&base.join(weights), 4, vertices, "weights")?;
                let named = |n: usize| n == count;
                if !joint_names.as_ref().is_none_or(|n| named(n.len()))
                    || !joint_extras.as_ref().is_none_or(|e| named(e.len()))
                {
                    return refuse(format!(
                        "not one name and one extras for each of {count} joints"
                    ));
                }
                let inverse_bind = match inverse_bind {
                    Some(path) => {
                        let path = base.join(path);
                        let raw = std::fs::read(&path).map_err(|e| {
                            EngineError::msg(format!("reading {}: {e}", path.display()))
                        })?;
                        if raw.len() != count * 64 {
                            return refuse(format!(
                                "bind matrices are {} bytes, not 64 for each of {count} joints",
                                raw.len()
                            ));
                        }
                        Some(raw)
                    }
                    None => None,
                };
                self.skinned(
                    &arrays,
                    &joints,
                    &weights,
                    joint_anchors,
                    inverse_bind,
                    joint_names.as_deref(),
                    joint_extras.as_deref(),
                    node,
                    material,
                )?;
            }
            Op::Truss {
                node,
                start,
                end,
                height,
                width,
                bays,
                bar_radius,
                material,
            } => {
                let bars = shapes::truss_bars(*start, *end, *height, *width, *bays, *bar_radius)
                    .map_err(EngineError::msg)?;
                let group = self.node(node, None)?;
                let inside = NodeSpec {
                    parent: Some(group),
                    scale: ones(),
                    ..NodeSpec::default()
                };
                for (ends, radius) in bars {
                    let geometry = shapes::bar(ends, radius).map_err(EngineError::msg)?;
                    self.mesh(&Arrays::of(geometry), &inside, material)?;
                }
            }
            Op::Geo {
                graph,
                split_by,
                node,
                material,
            } => {
                let eval = crate::geo_graph::eval_geo_graph(graph)?;
                let geo_to_arrays = |g: &gauge_geom::geo::GeoTable| -> Result<Arrays> {
                    let idx = g
                        .to_indexed_triangles()
                        .map_err(|e| EngineError::msg(e.to_string()))?;
                    let wide = idx.positions.len() > u16::MAX as usize;
                    Ok(Arrays {
                        positions: idx.positions,
                        indices: idx.indices,
                        normals: Some(idx.normals.into_iter().flatten().collect()),
                        uvs: Some(idx.uvs.into_iter().flatten().collect()),
                        colors: idx.colors.map(|cs| cs.into_iter().flatten().collect()),
                        wide,
                    })
                };
                if let Some(attr) = split_by.as_deref() {
                    let parts = eval
                        .geo
                        .split_by_prim_int_attr(attr)
                        .map_err(|e| EngineError::msg(e.to_string()))?;
                    let group = self.node(node, None)?;
                    for (piece_id, part_geo) in parts {
                        if part_geo.polygon_count() == 0 {
                            continue;
                        }
                        let arrays = geo_to_arrays(&part_geo)?;
                        let child = NodeSpec {
                            name: Some(format!("{attr}_{piece_id}")),
                            parent: Some(group),
                            scale: ones(),
                            ..NodeSpec::default()
                        };
                        self.mesh(&arrays, &child, material)?;
                    }
                } else if eval.geo.polygon_count() > 0 {
                    let arrays = geo_to_arrays(&eval.geo)?;
                    self.mesh(&arrays, node, material)?;
                } else {
                    self.node(node, None)?;
                }
            }
            Op::Animate {
                node,
                times,
                translations,
                rotations_deg,
                rotations_quat,
                scales,
                name,
            } => self.animate(
                *node,
                times,
                translations.as_deref(),
                rotations_deg.as_deref(),
                rotations_quat.as_deref(),
                scales.as_deref(),
                name,
            )?,
            Op::NodeExtras { node, extras } => {
                let Some(node) = self.nodes.get_mut(*node) else {
                    return refuse(format!("node {node} is given extras, and there is none"));
                };
                match extras {
                    Some(extras) => node.set("extras", extras_of(extras)?),
                    None => node.remove("extras"),
                }
            }
        }
        Ok(())
    }

    fn into_glb(self, name: &str, asset_extras: Option<Json>) -> Vec<u8> {
        let mut scene = Json::Object(vec![("name".to_owned(), Json::text(name))]);
        if !self.roots.is_empty() {
            scene.set("nodes", Json::ints(&self.roots));
        }
        let mut asset = Json::Object(vec![
            ("version".to_owned(), Json::text("2.0")),
            ("generator".to_owned(), Json::text("gauge-python-sdk")),
        ]);
        if let Some(extras) = asset_extras {
            asset.set("extras", extras);
        }
        let mut gltf = Json::Object(vec![
            ("asset".to_owned(), asset),
            ("scene".to_owned(), Json::Int(0)),
            ("scenes".to_owned(), Json::List(vec![scene])),
        ]);
        let mut list = |key: &str, items: Vec<Json>| {
            if !items.is_empty() {
                gltf.set(key, Json::List(items));
            }
        };
        list("nodes", self.nodes);
        list("meshes", self.meshes);
        list("materials", self.materials);
        list("skins", self.skins);
        if !self.bin.buf.is_empty() {
            list(
                "buffers",
                vec![Json::Object(vec![(
                    "byteLength".to_owned(),
                    Json::int(self.bin.buf.len()),
                )])],
            );
        }
        list("bufferViews", self.bin.views);
        list("accessors", self.bin.accessors);
        if !self.textures.is_empty() {
            list("textures", self.textures);
            list("images", self.images);
            list(
                "samplers",
                vec![Json::Object(vec![
                    ("magFilter".to_owned(), Json::Int(9729)),
                    ("minFilter".to_owned(), Json::Int(9987)),
                    ("wrapS".to_owned(), Json::Int(10497)),
                    ("wrapT".to_owned(), Json::Int(10497)),
                ])],
            );
        }
        list("animations", self.animations);
        list(
            "extensionsUsed",
            self.extensions.iter().map(|e| Json::text(e)).collect(),
        );
        gauge_geom::glb::write(gltf.to_text().as_bytes(), &self.bin.buf)
    }
}

/// The `.glb` of a scene whose spec's paths are from `base_dir`.
pub fn scene_glb(spec: &SceneSpec, base_dir: &Path) -> Result<Vec<u8>> {
    let mut scene = Scene::default();
    for op in &spec.ops {
        scene.apply(op, base_dir)?;
    }
    Ok(scene.into_glb(
        &spec.name,
        spec.asset_extras.as_deref().map(extras_of).transpose()?,
    ))
}

/// Run a [`SceneSpec`] whose paths are from `base_dir`, and write its file.
pub fn run_scene_spec(spec: &SceneSpec, base_dir: &Path) -> Result<SceneReport> {
    let mut scene = Scene::default();
    for op in &spec.ops {
        scene.apply(op, base_dir)?;
    }
    let (nodes, meshes) = (scene.nodes.len(), scene.meshes.len());
    let glb = scene.into_glb(
        &spec.name,
        spec.asset_extras.as_deref().map(extras_of).transpose()?,
    );
    let out = base_dir.join(&spec.out);
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::msg(format!("making {}: {e}", parent.display())))?;
    }
    std::fs::write(&out, &glb)
        .map_err(|e| EngineError::msg(format!("writing {}: {e}", out.display())))?;
    Ok(SceneReport {
        out,
        bytes: glb.len(),
        nodes,
        meshes,
    })
}

/// Unified `World.optimize()` entry point for `ControlAnnotation` curves across ALL Layer-P
/// domains:
/// - Acoustic waveform / ERB spectrum targets use exact discrete `SymplecticModalAdjoint` IFT.
/// - Multi-domain physical targets (`target_ee_pos`, `target_body_pos`, `target_chip_temp_k`,
///   `target_audio_rms`, `target_image`, or `coupled_rollout = true`) roll out the full coupled
///   [`crate::env::SimEnv`] with Rayon-parallel L-BFGS optimization.
pub fn run_control_annotation_optimize_for_world(
    world: &gauge_model::World,
    metres_per_frame_height: f64,
    req: &ControlAnnotationOptimizeRequest,
) -> Result<ControlAnnotationOptimizeReport> {
    run_control_annotation_optimize_for_world_with_oracles(
        world,
        metres_per_frame_height,
        req,
        None,
        None,
    )
}

#[derive(Clone, Debug)]
enum WorldMaterialSlot {
    PropColor(usize, usize),
    PropRoughness(usize),
    PropMetallic(usize),
    PropFriction(usize),
    PropRestitution(usize),
    ChipDriveCurrent(usize),
}

fn collect_world_material_slots(
    spec: &crate::env::EnvSpec,
    domain_filter: Option<&str>,
    visual_target: bool,
) -> (Vec<(String, WorldMaterialSlot)>, Vec<f64>) {
    let mut slots = Vec::new();
    let mut vals = Vec::new();
    for (i, prop) in spec.props.iter().enumerate() {
        if let Some(dom) = domain_filter
            && prop.name != dom
        {
            continue;
        }
        if visual_target {
            for (c, ch) in ["r", "g", "b"].into_iter().enumerate() {
                slots.push((
                    format!("{}.color.{ch}", prop.name),
                    WorldMaterialSlot::PropColor(i, c),
                ));
                vals.push(prop.color[c]);
            }
            slots.push((
                format!("{}.roughness", prop.name),
                WorldMaterialSlot::PropRoughness(i),
            ));
            vals.push(f64::from(prop.roughness));
            slots.push((
                format!("{}.metallic", prop.name),
                WorldMaterialSlot::PropMetallic(i),
            ));
            vals.push(f64::from(prop.metallic));
        } else {
            slots.push((
                format!("{}.friction", prop.name),
                WorldMaterialSlot::PropFriction(i),
            ));
            vals.push(prop.friction);
            slots.push((
                format!("{}.restitution", prop.name),
                WorldMaterialSlot::PropRestitution(i),
            ));
            vals.push(prop.restitution);
        }
    }
    for (i, ch) in spec.chip_fields.iter().enumerate() {
        if let Some(dom) = domain_filter
            && ch.id != dom
        {
            continue;
        }
        slots.push((
            format!("{}.drive_current_a", ch.id),
            WorldMaterialSlot::ChipDriveCurrent(i),
        ));
        vals.push(ch.domain.drive_current_a);
    }
    (slots, vals)
}

fn apply_world_material_slots(
    spec: &mut crate::env::EnvSpec,
    slots: &[(String, WorldMaterialSlot)],
    vals: &[f64],
) {
    for ((_, slot), &v) in slots.iter().zip(vals) {
        if !v.is_finite() {
            continue;
        }
        match *slot {
            WorldMaterialSlot::PropColor(i, c) => spec.props[i].color[c] = v.clamp(0.0, 1.0),
            WorldMaterialSlot::PropRoughness(i) => {
                spec.props[i].roughness = v.clamp(0.04, 1.0) as f32;
            }
            WorldMaterialSlot::PropMetallic(i) => {
                spec.props[i].metallic = v.clamp(0.0, 1.0) as f32;
            }
            WorldMaterialSlot::PropFriction(i) => spec.props[i].friction = v.clamp(0.0, 4.0),
            WorldMaterialSlot::PropRestitution(i) => spec.props[i].restitution = v.clamp(0.0, 1.0),
            WorldMaterialSlot::ChipDriveCurrent(i) => {
                spec.chip_fields[i].domain.drive_current_a = v;
            }
        }
    }
}

/// Oracle-aware `World.optimize()` entry point supporting per-request GEODE/GLINT overrides,
/// coupled camera pixel MSE targets (`target_image`), acoustic waveform/spectrum targets, and
/// joint Layer-1 physical material optimization (`optimize_materials`).
pub fn run_control_annotation_optimize_for_world_with_oracles(
    world: &gauge_model::World,
    metres_per_frame_height: f64,
    req: &ControlAnnotationOptimizeRequest,
    accel_override: Option<std::sync::Arc<dyn gauge_sim::accel::PhysicsAccelerator>>,
    glint_mode: Option<String>,
) -> Result<ControlAnnotationOptimizeReport> {
    if !req.needs_coupled_rollout() {
        return run_control_annotation_optimize_for_physics(world.physics.as_deref(), req);
    }
    let Some(phys) = world.physics.as_deref() else {
        return Err(EngineError::msg(
            "coupled control optimization requires a Layer-1 World::physics block",
        ));
    };
    let steps = req.rollout_steps.unwrap_or(6).clamp(1, 240);
    let seed = req.seed.unwrap_or(0);
    let mut base_spec =
        crate::env::EnvSpec::from_world(req.name.clone(), world, metres_per_frame_height);
    let needs_image = req.target_image.as_ref().is_some_and(|img| !img.is_empty());
    let needs_audio_wave = !req.target_waveform.is_empty() || !req.target_spectrum.is_empty();
    if needs_image && base_spec.cameras.is_empty() {
        let n_px = req
            .target_image
            .as_ref()
            .map_or(32 * 24, |img| (img.len() / 3).max(1));
        let (w, h) = if n_px == 32 * 24 {
            (32, 24)
        } else if n_px == 64 * 36 {
            (64, 36)
        } else {
            let s = (n_px as f64).sqrt().round() as usize;
            if s > 0 && s * s == n_px {
                (s as u32, s as u32)
            } else {
                (n_px as u32, 1)
            }
        };
        base_spec.cameras.push(crate::env::EnvCameraSpec {
            name: req
                .target_camera
                .clone()
                .unwrap_or_else(|| "opt_cam".to_owned()),
            width: w,
            height: h,
            fov_y_deg: 45.0,
            eye: [0.0, 1.0, 3.0],
            target: [0.0, 0.5, 0.0],
            mount_articulation: 0,
            mount_link: None,
            mount_offset: Default::default(),
            pose: None,
        });
    }
    if needs_audio_wave {
        base_spec.record_foley = true;
    }

    let (mat_slots, init_mat_vals) = if req.optimize_materials {
        collect_world_material_slots(&base_spec, req.domain.as_deref(), needs_image)
    } else {
        (Vec::new(), Vec::new())
    };

    let (mut report, opt_mats) = run_coupled_control_and_material_optimize(
        &phys.annotations,
        &init_mat_vals,
        req,
        |candidate_anns, mat_q| {
            let mut spec = base_spec.clone();
            spec.annotations = candidate_anns.to_vec();
            spec.max_steps = steps.max(1);
            if !mat_slots.is_empty() {
                apply_world_material_slots(&mut spec, &mat_slots, mat_q);
            }
            let mut env = crate::env::SimEnv::new(spec)?
                .with_oracles(accel_override.clone(), glint_mode.clone());
            let _ = env.reset(seed, None)?;
            let mut max_audio_rms = 0.0f64;
            for _ in 0..steps {
                let _ = env.step(&crate::env::EnvAction::default())?;
                if let Some(mp) = env.multiphysics.as_ref() {
                    for ab in &mp.acoustic_bodies {
                        max_audio_rms = max_audio_rms.max(ab.domain.last_rms);
                    }
                    for ac in &mp.analog_circuits {
                        max_audio_rms = max_audio_rms.max(ac.domain.last_rms);
                    }
                }
            }
            let ee_pos = env.articulation.link_poses().last().map(|p| p.trans);
            let mut body_pos = std::collections::BTreeMap::new();
            for (prop_spec, body) in env.spec.props.iter().zip(&env.props) {
                body_pos.insert(prop_spec.name.clone(), body.pose.trans);
            }
            let mut chip_peak_temp_k = std::collections::BTreeMap::new();
            if let Some(mp) = env.multiphysics.as_ref() {
                for ch in &mp.chip_fields {
                    let peak = ch
                        .domain
                        .temperature_field()
                        .iter()
                        .copied()
                        .fold(ch.domain.config.ambient_temp_k, f64::max);
                    chip_peak_temp_k.insert(ch.id.clone(), peak);
                }
            }
            let camera_rgb = if needs_image {
                let frames = env.render_multiview_aovs()?;
                let chosen = req
                    .target_camera
                    .as_deref()
                    .and_then(|name| frames.iter().find(|f| f.camera_name == name))
                    .or_else(|| frames.first());
                chosen.map(|f| f.rgb.clone()).unwrap_or_default()
            } else {
                Vec::new()
            };
            let waveform = if needs_audio_wave {
                let dur = env.time_sec.max(0.05);
                let want = req
                    .target_waveform
                    .len()
                    .max(req.steps.unwrap_or(256))
                    .min(4096);
                env.render_world_audio_pcm(dur)
                    .map(|pcm| {
                        pcm.as_chunks::<2>()
                            .0
                            .iter()
                            .take(want)
                            .map(|lr| 0.5 * (f64::from(lr[0]) + f64::from(lr[1])))
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            Ok(CoupledRolloutMetrics {
                ee_pos,
                body_pos,
                chip_peak_temp_k,
                audio_rms: max_audio_rms,
                camera_rgb,
                waveform,
            })
        },
    )?;

    if !mat_slots.is_empty() {
        let mut final_spec = base_spec;
        apply_world_material_slots(&mut final_spec, &mat_slots, &opt_mats);
        let mut map = serde_json::Map::new();
        for (name, slot) in &mat_slots {
            let val = match *slot {
                WorldMaterialSlot::PropColor(i, c) => final_spec.props[i].color[c],
                WorldMaterialSlot::PropRoughness(i) => f64::from(final_spec.props[i].roughness),
                WorldMaterialSlot::PropMetallic(i) => f64::from(final_spec.props[i].metallic),
                WorldMaterialSlot::PropFriction(i) => final_spec.props[i].friction,
                WorldMaterialSlot::PropRestitution(i) => final_spec.props[i].restitution,
                WorldMaterialSlot::ChipDriveCurrent(i) => {
                    final_spec.chip_fields[i].domain.drive_current_a
                }
            };
            map.insert(name.clone(), serde_json::json!(val));
        }
        report.optimized_materials = Some(serde_json::Value::Object(map));
    }
    Ok(report)
}

#[cfg(test)]
mod coupled_opt_tests {
    use super::*;
    use gauge_geom::lie::Se3;
    use gauge_model::time::FLICKS_PER_SECOND;
    use gauge_model::world::{
        AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ColliderDecl,
        ControlAnnotation, PhysicsDomainSpec, PhysicsSystem,
    };

    #[test]
    fn coupled_world_control_optimize_jointly_converges_chip_thermal_and_rigid_body_force() {
        let mut world = gauge_model::World::metric_y_up();
        world.fps = Some(30.0);
        world.physics = Some(Box::new(PhysicsSystem {
            gravity: [0.0, 0.0, 0.0],
            ground_y: None,
            substeps: 2,
            domains: vec![
                PhysicsDomainSpec::RigidBody {
                    id: "slider".to_owned(),
                    pose: Se3::from_translation([0.0, 0.5, 0.0]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 1.0,
                    restitution: 0.2,
                    friction: 0.0,
                    collider: ColliderDecl::Sphere { radius: 0.1 },
                    color: [0.8, 0.3, 0.2],
                    is_static: false,
                },
                PhysicsDomainSpec::ChipCochainField {
                    id: "soc_die".to_owned(),
                    axiom_mask: gauge_sim::accel::AxiomMask::CHIP_PDE.0,
                    dims: [4, 4, 2],
                    voxel_size: 1e-4,
                    origin: [0.0, 0.0, 0.0],
                },
            ],
            annotations: vec![
                ControlAnnotation {
                    id: "push_x".to_owned(),
                    domain: "slider".to_owned(),
                    port: "force".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(FLICKS_PER_SECOND),
                    value: AnnotationValue::Vec(vec![1.0, 0.0, 0.0]),
                    interpolation: AnnotationInterpolation::StepZoh,
                    origin: AnnotationOrigin::UserControl,
                    tags: Default::default(),
                },
                ControlAnnotation {
                    id: "chip_vdd".to_owned(),
                    domain: "soc_die".to_owned(),
                    port: "vdd_pulse".to_owned(),
                    t_flicks: 0,
                    duration_flicks: Some(FLICKS_PER_SECOND),
                    value: AnnotationValue::Scalar(1.0),
                    interpolation: AnnotationInterpolation::StepZoh,
                    origin: AnnotationOrigin::UserControl,
                    tags: Default::default(),
                },
            ],
            ..Default::default()
        }));

        // First measure a ground-truth coupled rollout with (force_x = 6.0, vdd = 3.0) so target is reachable.
        let mut target_world = world.clone();
        if let Some(phys) = target_world.physics.as_deref_mut() {
            phys.annotations[0].value = AnnotationValue::Vec(vec![6.0, 0.0, 0.0]);
            phys.annotations[1].value = AnnotationValue::Scalar(3.0);
        }
        let mut env_gt = crate::env::SimEnv::from_world("gt", &target_world, 1.0, 0).expect("gt");
        for _ in 0..4 {
            env_gt
                .step(&crate::env::EnvAction::default())
                .expect("step gt");
        }
        let gt_pos = env_gt.props[0].pose.trans;
        let ch_gt = &env_gt.multiphysics.as_ref().unwrap().chip_fields[0].domain;
        let gt_temp = ch_gt
            .temperature_field()
            .iter()
            .copied()
            .fold(ch_gt.config.ambient_temp_k, f64::max);
        assert!(
            gt_temp > ch_gt.config.ambient_temp_k + 0.1,
            "gt_temp={gt_temp}"
        );

        let mut req: ControlAnnotationOptimizeRequest = serde_json::from_value(serde_json::json!({
            "name": "joint_chip_rigid",
            "target_body_pos": { "slider": gt_pos },
            "target_chip_temp_k": { "soc_die": gt_temp },
            "rollout_steps": 4,
            "max_iters": 16,
            "grad_tol": 1e-6
        }))
        .expect("parse req");
        req.seed = Some(0);

        let rep = run_control_annotation_optimize_for_world(&world, 1.0, &req)
            .expect("coupled world control optimize");
        assert!(rep.used_coupled_multiphysics_rollout);
        assert_eq!(rep.optimized_annotation_ids.len(), 2);
        assert!(
            rep.final_loss < rep.initial_loss * 1e-2,
            "coupled chip+rigid optimization must converge >100x: init={:.4e} final={:.4e}",
            rep.initial_loss,
            rep.final_loss
        );
    }

    #[test]
    fn coupled_world_optimize_target_image_and_materials_converges() {
        let make_world = |albedo: [f32; 3]| {
            let mut w = gauge_model::World::metric_y_up();
            w.fps = Some(30.0);
            w.physics = Some(Box::new(PhysicsSystem {
                gravity: [0.0, 0.0, 0.0],
                ground_y: Some(-10.0),
                substeps: 1,
                domains: vec![PhysicsDomainSpec::RigidBody {
                    id: "panel".to_owned(),
                    pose: Se3::from_translation([0.0, 0.5, 0.0]),
                    linear_vel: [0.0; 3],
                    angular_vel: [0.0; 3],
                    mass: 0.0,
                    restitution: 0.2,
                    friction: 0.5,
                    collider: ColliderDecl::Box {
                        half_extents: [0.8, 0.8, 0.1],
                    },
                    color: albedo,
                    is_static: true,
                }],
                sensors: vec![gauge_model::world::SensorDecl {
                    id: "cam0".to_owned(),
                    kind: gauge_model::world::SensorKind::Camera,
                    pose: Se3::from_translation([0.0, 0.5, 1.5]),
                    mount_domain: None,
                    width: Some(16),
                    height: Some(12),
                    fov_y_deg: Some(45.0),
                    toric: None,
                }],
                ..Default::default()
            }));
            w
        };
        let target_world = make_world([0.85, 0.20, 0.15]);
        let gt_env =
            crate::env::SimEnv::from_world("gt_img", &target_world, 1.0, 0).expect("gt img env");
        let gt_rgb: Vec<f64> = gt_env.render_multiview_aovs().expect("gt aovs")[0]
            .rgb
            .iter()
            .map(|&v| f64::from(v))
            .collect();

        let init_world = make_world([0.20, 0.75, 0.70]);
        let req: ControlAnnotationOptimizeRequest = serde_json::from_value(serde_json::json!({
            "name": "img_mat_opt",
            "domain": "panel",
            "target_image": gt_rgb,
            "target_camera": "cam0",
            "optimize_materials": true,
            "rollout_steps": 1,
            "max_iters": 12,
            "grad_tol": 1e-6
        }))
        .expect("parse img req");

        let rep = run_control_annotation_optimize_for_world_with_oracles(
            &init_world,
            1.0,
            &req,
            Some(std::sync::Arc::new(gauge_sim::ZeroModelAccelerator)),
            None,
        )
        .expect("image + material optimize");
        assert!(rep.used_coupled_multiphysics_rollout);
        assert!(rep.achieved_image_mse.is_some());
        assert!(rep.optimized_materials.is_some());
        assert!(
            rep.final_loss < rep.initial_loss * 0.25,
            "target_image + optimize_materials must reduce pixel MSE: init={:.4e} final={:.4e}",
            rep.initial_loss,
            rep.final_loss
        );
    }
}
