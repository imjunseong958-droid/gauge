//! Pure-Rust OpenUSD ASCII (`.usda`) stage writer and mesh round-trip reader.
//!
//! Preserves Gauge's Houdini-style [`GeoTable`] cell complex losslessly into OpenUSD primitives:
//! - Exact quad and n-gon polygon topology (`faceVertexCounts` + `faceVertexIndices`) without
//!   destructive triangulation.
//! - 4-class attributes mapped to USD `primvars:*` with exact interpolation semantics:
//!   - `Point` → `vertex`
//!   - `Vertex` (face corners) → `faceVarying`
//!   - `Prim` (polygons) → `uniform`
//!   - `Detail` → `constant`
//! - `GeoTable::prim_groups` → child `UsdGeomSubset` prims (`elementType = "face"`), allowing
//!   per-group shading (e.g. `inside` vs `outside` Voronoi fracture surfaces).
//! - `PrimKind::Polyline` → `UsdGeomBasisCurves` (`type = "linear"`).
//! - Rigid-body or keyframed animation → `xformOp:transform.timeSamples` using USD's row-vector
//!   `matrix4d` convention ($p' = p M$).
//! - `UsdShadeMaterial` (`UsdPreviewSurface`), `UsdGeomCamera`, and `UsdVolVolume`
//!   (`OpenVDBAsset`) prims for film-pipeline handoff (Houdini Solaris, usdview, Maya, Blender).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use gauge_geom::geo::{AttrColumn, AttrValue, GeoTable, PrimKind};

pub use crate::usd_physics::{
    read_usd_physics_stage, skeleton_to_usd_physics, usd_physics_to_skeleton,
    write_usd_physics_stage, UsdPhysicsBody, UsdPhysicsJoint, UsdPhysicsJointKind, UsdPhysicsScene,
};
use crate::{InterchangeCode, InterchangeError};

/// Stage vertical axis (`upAxis` metadata).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UpAxis {
    #[default]
    Y,
    Z,
}

impl UpAxis {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }
}

/// Subdivision scheme emitted on `UsdGeomMesh`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubdivisionScheme {
    #[default]
    None,
    CatmullClark,
    Loop,
    Bilinear,
}

impl SubdivisionScheme {
    const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CatmullClark => "catmullClark",
            Self::Loop => "loop",
            Self::Bilinear => "bilinear",
        }
    }
}

/// Transform specification for `UsdGeomXformable` prims.
///
/// Matrices follow USD's row-vector convention ($p' = p M$), where translation sits in row 3
/// (`m[3][0..3]`). Use [`UsdTransform::matrix_from_se3`] to convert position + quaternion directly.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum UsdTransform {
    #[default]
    Identity,
    /// Static 4×4 row-vector transform (`matrix4d xformOp:transform`).
    Matrix([[f64; 4]; 4]),
    /// Static TRS stack (`translate`, `rotateXYZ` in degrees, `scale`).
    Trs {
        translate: [f64; 3],
        rotate_xyz_deg: [f64; 3],
        scale: [f64; 3],
    },
    /// Time-sampled 4×4 row-vector transforms (`(time_code, matrix4d)`).
    TimeSampledMatrices(Vec<(f64, [[f64; 4]; 4])>),
}

impl UsdTransform {
    /// Build a USD row-vector `matrix4d` from world translation `pos` and unit quaternion
    /// `quat_xyzw = [qx, qy, qz, qw]`.
    pub fn matrix_from_se3(pos: [f64; 3], quat_xyzw: [f64; 4]) -> [[f64; 4]; 4] {
        let [mut x, mut y, mut z, mut w] = quat_xyzw;
        let norm = (x * x + y * y + z * z + w * w).sqrt();
        if norm > 1e-12 {
            x /= norm;
            y /= norm;
            z /= norm;
            w /= norm;
        } else {
            x = 0.0;
            y = 0.0;
            z = 0.0;
            w = 1.0;
        }
        // Standard column-vector rotation matrix R:
        let r00 = 1.0 - 2.0 * (y * y + z * z);
        let r01 = 2.0 * (x * y - z * w);
        let r02 = 2.0 * (x * z + y * w);
        let r10 = 2.0 * (x * y + z * w);
        let r11 = 1.0 - 2.0 * (x * x + z * z);
        let r12 = 2.0 * (y * z - x * w);
        let r20 = 2.0 * (x * z - y * w);
        let r21 = 2.0 * (y * z + x * w);
        let r22 = 1.0 - 2.0 * (x * x + y * y);
        // USD uses row-vectors p' = p * M, so the linear 3x3 block is R^T and row 3 is translation.
        [
            [r00, r10, r20, 0.0],
            [r01, r11, r21, 0.0],
            [r02, r12, r22, 0.0],
            [pos[0], pos[1], pos[2], 1.0],
        ]
    }

    /// Decompose a USD row-vector `matrix4d` ($p' = p M$) into `(translation, quat_xyzw, scale)`
    /// using Shepperd's numerically stable rotation-matrix-to-quaternion extraction.
    pub fn decompose_matrix4d(m: &[[f64; 4]; 4]) -> ([f64; 3], [f64; 4], [f64; 3]) {
        let trans = [m[3][0], m[3][1], m[3][2]];
        // In row-vector convention, row i of upper 3x3 is transformed basis axis i (= col i of R*S).
        let sx = (m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2]).sqrt();
        let sy = (m[1][0] * m[1][0] + m[1][1] * m[1][1] + m[1][2] * m[1][2]).sqrt();
        let sz = (m[2][0] * m[2][0] + m[2][1] * m[2][1] + m[2][2] * m[2][2]).sqrt();
        let inv_x = if sx > 1e-12 { 1.0 / sx } else { 0.0 };
        let inv_y = if sy > 1e-12 { 1.0 / sy } else { 0.0 };
        let inv_z = if sz > 1e-12 { 1.0 / sz } else { 0.0 };
        // Column-vector rotation matrix R = (M_3x3 * S^{-1})^T: R[row][col] = M[col][row] * inv_s[col].
        let r00 = m[0][0] * inv_x;
        let r10 = m[0][1] * inv_x;
        let r20 = m[0][2] * inv_x;
        let r01 = m[1][0] * inv_y;
        let r11 = m[1][1] * inv_y;
        let r21 = m[1][2] * inv_y;
        let r02 = m[2][0] * inv_z;
        let r12 = m[2][1] * inv_z;
        let r22 = m[2][2] * inv_z;

        let trace = r00 + r11 + r22;
        let (x, y, z, w) = if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            ((r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, 0.25 * s)
        } else if r00 > r11 && r00 > r22 {
            let s = (1.0 + r00 - r11 - r22).sqrt() * 2.0;
            (0.25 * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s)
        } else if r11 > r22 {
            let s = (1.0 + r11 - r00 - r22).sqrt() * 2.0;
            ((r01 + r10) / s, 0.25 * s, (r12 + r21) / s, (r02 - r20) / s)
        } else {
            let s = (1.0 + r22 - r00 - r11).sqrt() * 2.0;
            ((r02 + r20) / s, (r12 + r21) / s, 0.25 * s, (r10 - r01) / s)
        };
        let qn = (x * x + y * y + z * z + w * w).sqrt().max(1e-12);
        (trans, [x / qn, y / qn, z / qn, w / qn], [sx, sy, sz])
    }
}

/// `UsdPreviewSurface` PBR material definition.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdMaterial {
    pub name: String,
    pub diffuse_color: [f64; 3],
    pub roughness: f64,
    pub metallic: f64,
    pub emissive_color: Option<[f64; 3]>,
    pub opacity: f64,
    pub ior: f64,
}

impl Default for UsdMaterial {
    fn default() -> Self {
        Self {
            name: "DefaultMaterial".to_owned(),
            diffuse_color: [0.78, 0.78, 0.80],
            roughness: 0.55,
            metallic: 0.05,
            emissive_color: None,
            opacity: 1.0,
            ior: 1.5,
        }
    }
}

/// `UsdGeomCamera` definition (millimeter filmback + focal length).
#[derive(Clone, Debug, PartialEq)]
pub struct UsdCamera {
    pub name: String,
    pub focal_length_mm: f64,
    pub horizontal_aperture_mm: f64,
    pub vertical_aperture_mm: f64,
    pub clipping_range: [f64; 2],
    pub transform: UsdTransform,
}

impl Default for UsdCamera {
    fn default() -> Self {
        Self {
            name: "Camera".to_owned(),
            focal_length_mm: 35.0,
            horizontal_aperture_mm: 36.0,
            vertical_aperture_mm: 20.25,
            clipping_range: [0.1, 10000.0],
            transform: UsdTransform::Identity,
        }
    }
}

/// `UsdVolVolume` referencing an external OpenVDB sparse volume file.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdVolume {
    pub name: String,
    pub file_path: String,
    /// Optional per-frame sparse volume asset sequence (`asset filePath.timeSamples`).
    pub file_path_time_samples: Vec<(f64, String)>,
    pub grid_name: String,
    pub voxel_size: f64,
    pub extent: [[f64; 3]; 2],
    pub transform: UsdTransform,
}

/// `UsdGeomMesh` wrapper around a [`GeoTable`] plus USD shading/subdivision metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdMesh {
    pub name: String,
    pub geo: GeoTable,
    pub subdivision_scheme: SubdivisionScheme,
    pub transform: UsdTransform,
    /// Optional per-frame deforming vertex positions (`point3f[] points.timeSamples`).
    pub points_time_samples: Vec<(f64, Vec<[f64; 3]>)>,
    /// Optional SdfPath to a `UsdShadeMaterial`, e.g. `"/World/Materials/Concrete"`.
    pub material_binding: Option<String>,
    /// Optional per-`prim_group` material bindings emitted on each `UsdGeomSubset`.
    pub subset_material_bindings: BTreeMap<String, String>,
}

impl UsdMesh {
    /// Wrap a [`GeoTable`] as a `UsdGeomMesh` with identity transform and `none` subdivision.
    pub fn from_geo(name: impl Into<String>, geo: GeoTable) -> Self {
        Self {
            name: name.into(),
            geo,
            subdivision_scheme: SubdivisionScheme::None,
            transform: UsdTransform::Identity,
            points_time_samples: Vec::new(),
            material_binding: None,
            subset_material_bindings: BTreeMap::new(),
        }
    }
}

/// `UsdGeomBasisCurves` wrapper around polyline primitives in a [`GeoTable`].
#[derive(Clone, Debug, PartialEq)]
pub struct UsdCurves {
    pub name: String,
    pub geo: GeoTable,
    pub default_width: f64,
    pub transform: UsdTransform,
    /// Optional per-frame deforming curve vertex positions (`point3f[] points.timeSamples`).
    pub points_time_samples: Vec<(f64, Vec<[f64; 3]>)>,
    pub material_binding: Option<String>,
}

impl UsdCurves {
    pub fn from_geo(name: impl Into<String>, geo: GeoTable) -> Self {
        Self {
            name: name.into(),
            geo,
            default_width: 0.01,
            transform: UsdTransform::Identity,
            points_time_samples: Vec::new(),
            material_binding: None,
        }
    }
}

/// `UsdGeomXform` container holding child prims and an optional static/animated transform.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UsdXform {
    pub name: String,
    pub transform: UsdTransform,
    pub material_binding: Option<String>,
    pub children: Vec<UsdPrim>,
}

impl UsdXform {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            transform: UsdTransform::Identity,
            material_binding: None,
            children: Vec::new(),
        }
    }
}

/// OpenUSD `UsdSkelSkeleton` prim (`uniform token[] joints`, `bindTransforms`, `restTransforms`).
#[derive(Clone, Debug, PartialEq)]
pub struct UsdSkeleton {
    pub name: String,
    /// Canonical USD hierarchical joint paths (e.g. `["root", "root/shoulder", "root/shoulder/elbow"]`).
    pub joints: Vec<String>,
    /// World-space bind transforms (`matrix4d`, row-vector convention).
    pub bind_transforms: Vec<[[f64; 4]; 4]>,
    /// Local rest transforms (`matrix4d`, row-vector convention).
    pub rest_transforms: Vec<[[f64; 4]; 4]>,
}

impl UsdSkeleton {
    /// Convert a unified [`gauge_geom::skel::Skeleton`] into an OpenUSD `UsdSkeleton`.
    pub fn from_skeleton(skel: &gauge_geom::skel::Skeleton) -> Self {
        let mut paths: Vec<String> = Vec::with_capacity(skel.joints.len());
        for (i, j) in skel.joints.iter().enumerate() {
            let ident = sanitize_ident(&j.name);
            let p = match j.parent.and_then(|pi| paths.get(pi)) {
                Some(parent_path) => format!("{parent_path}/{ident}"),
                None => ident,
            };
            let _ = i;
            paths.push(p);
        }
        let world_rest = skel.rest_world_poses();
        let bind_transforms = world_rest
            .iter()
            .map(|se3| UsdTransform::matrix_from_se3(se3.trans, se3.rot.to_xyzw()))
            .collect();
        let rest_transforms = skel
            .joints
            .iter()
            .map(|j| UsdTransform::matrix_from_se3(j.rest_local.trans, j.rest_local.rot.to_xyzw()))
            .collect();
        Self {
            name: sanitize_ident(if skel.name.is_empty() {
                "Skeleton"
            } else {
                &skel.name
            }),
            joints: paths,
            bind_transforms,
            rest_transforms,
        }
    }

    /// Reconstruct a [`gauge_geom::skel::Skeleton`] from this `UsdSkeleton` (rest poses and
    /// parent hierarchy preserved from hierarchical joint token paths).
    pub fn to_skeleton(&self) -> gauge_geom::skel::Skeleton {
        let mut skel = gauge_geom::skel::Skeleton::new(&self.name);
        let mut path_to_idx: BTreeMap<String, usize> = BTreeMap::new();
        for (i, joint_path) in self.joints.iter().enumerate() {
            let (parent, leaf_name) = match joint_path.rsplit_once('/') {
                Some((parent_path, leaf)) => (path_to_idx.get(parent_path).copied(), leaf),
                None => (None, joint_path.as_str()),
            };
            let rest_local = self
                .rest_transforms
                .get(i)
                .map(|m| {
                    let (t, q_xyzw, _) = UsdTransform::decompose_matrix4d(m);
                    gauge_geom::lie::Se3::new(gauge_geom::lie::Quat::from_xyzw(q_xyzw), t)
                })
                .unwrap_or(gauge_geom::lie::Se3::IDENTITY);
            let _ = skel.add_joint(gauge_geom::skel::JointSpec {
                name: leaf_name.to_owned(),
                parent,
                rest_local,
                joint_type: gauge_geom::skel::JointType::Spherical,
                limits: None,
                inertia: gauge_geom::skel::LinkInertia::default(),
                collider: None,
                extra_colliders: Vec::new(),
            });
            path_to_idx.insert(joint_path.clone(), i);
        }
        skel
    }
}

/// One time-sampled frame inside a [`UsdSkelAnimation`] (local joint TRS in USD conventions).
#[derive(Clone, Debug, PartialEq)]
pub struct UsdSkelAnimSample {
    pub time_code: f64,
    pub translations: Vec<[f64; 3]>,
    /// Joint local rotations in USD `quatf` `(w, x, y, z)` order.
    pub rotations_wxyz: Vec<[f64; 4]>,
    pub scales: Vec<[f64; 3]>,
}

/// OpenUSD `UsdSkelAnimation` prim holding time-sampled local joint transforms.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdSkelAnimation {
    pub name: String,
    pub joints: Vec<String>,
    pub samples: Vec<UsdSkelAnimSample>,
}

impl UsdSkelAnimation {
    /// Sample a trajectory of `(time_code, q)` generalized poses on `skel` into a
    /// [`UsdSkelAnimation`].
    pub fn from_trajectory(
        name: impl Into<String>,
        skel: &gauge_geom::skel::Skeleton,
        frames: &[(f64, Vec<f64>)],
    ) -> Self {
        let usd_skel = UsdSkeleton::from_skeleton(skel);
        let mut samples = Vec::with_capacity(frames.len());
        for (time_code, q) in frames {
            let mut translations = Vec::with_capacity(skel.joints.len());
            let mut rotations_wxyz = Vec::with_capacity(skel.joints.len());
            let mut scales = Vec::with_capacity(skel.joints.len());
            let mut off = 0usize;
            for j in &skel.joints {
                let n = j.joint_type.dof_count();
                let q_slice = if off + n <= q.len() {
                    &q[off..off + n]
                } else {
                    &[]
                };
                off += n;
                let local = j.rest_local.compose(&j.joint_type.local_motion(q_slice));
                let r = local.rot.normalized();
                translations.push(local.trans);
                rotations_wxyz.push([r.w, r.x, r.y, r.z]);
                scales.push([1.0, 1.0, 1.0]);
            }
            samples.push(UsdSkelAnimSample {
                time_code: *time_code,
                translations,
                rotations_wxyz,
                scales,
            });
        }
        Self {
            name: sanitize_ident(&name.into()),
            joints: usd_skel.joints,
            samples,
        }
    }
}

/// OpenUSD `UsdSkelRoot` container grouping a [`UsdSkeleton`], optional [`UsdSkelAnimation`],
/// and bound [`UsdMesh`] prims.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdSkelRoot {
    pub name: String,
    pub transform: UsdTransform,
    pub skeleton: UsdSkeleton,
    pub animation: Option<UsdSkelAnimation>,
    pub meshes: Vec<UsdMesh>,
}

/// Any scene-graph prim inside a [`UsdStage`].
#[derive(Clone, Debug, PartialEq)]
pub enum UsdPrim {
    Xform(UsdXform),
    Mesh(UsdMesh),
    Curves(UsdCurves),
    Camera(UsdCamera),
    Volume(UsdVolume),
    SkelRoot(UsdSkelRoot),
}

/// Complete OpenUSD stage serialized to canonical ASCII `#usda 1.0`.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdStage {
    pub default_prim: String,
    pub up_axis: UpAxis,
    pub meters_per_unit: f64,
    pub fps: f64,
    pub start_frame: Option<f64>,
    pub end_frame: Option<f64>,
    pub doc: Option<String>,
    pub materials: Vec<UsdMaterial>,
    pub children: Vec<UsdPrim>,
}

impl Default for UsdStage {
    fn default() -> Self {
        Self::new("World")
    }
}

impl UsdStage {
    pub fn new(default_prim: impl Into<String>) -> Self {
        Self {
            default_prim: default_prim.into(),
            up_axis: UpAxis::Y,
            meters_per_unit: 1.0,
            fps: 24.0,
            start_frame: None,
            end_frame: None,
            doc: None,
            materials: Vec::new(),
            children: Vec::new(),
        }
    }

    /// Canonical SdfPath of a material defined in [`Self::materials`].
    pub fn material_path(&self, material_name: &str) -> String {
        format!(
            "/{}/Materials/{}",
            sanitize_ident(&self.default_prim),
            sanitize_ident(material_name)
        )
    }
}

/// Sanitize a string into a valid OpenUSD SdfPath identifier (`[A-Za-z_][A-Za-z0-9_]*`).
pub fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().max(1));
    for (i, ch) in raw.chars().enumerate() {
        let ok = if i == 0 {
            ch.is_ascii_alphabetic() || ch == '_'
        } else {
            ch.is_ascii_alphanumeric() || ch == '_'
        };
        if ok {
            out.push(ch);
        } else if i == 0 && ch.is_ascii_digit() {
            out.push('_');
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "_prim".to_owned()
    } else {
        out
    }
}

fn fmt_f64(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_owned();
    }
    let v = if v == 0.0 { 0.0 } else { v };
    // Full round-trip precision without trailing noise on integers.
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

fn escape_usd_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn write_indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("    ");
    }
}

fn write_matrix4d(out: &mut String, m: &[[f64; 4]; 4]) {
    out.push('(');
    for (r, row) in m.iter().enumerate() {
        if r > 0 {
            out.push_str(", ");
        }
        let _ = write!(
            out,
            "({}, {}, {}, {})",
            fmt_f64(row[0]),
            fmt_f64(row[1]),
            fmt_f64(row[2]),
            fmt_f64(row[3])
        );
    }
    out.push(')');
}

fn write_transform(out: &mut String, xf: &UsdTransform, depth: usize) {
    match xf {
        UsdTransform::Identity => {}
        UsdTransform::Matrix(m) => {
            write_indent(out, depth);
            out.push_str("matrix4d xformOp:transform = ");
            write_matrix4d(out, m);
            out.push('\n');
            write_indent(out, depth);
            out.push_str("uniform token[] xformOpOrder = [\"xformOp:transform\"]\n");
        }
        UsdTransform::Trs {
            translate,
            rotate_xyz_deg,
            scale,
        } => {
            write_indent(out, depth);
            let _ = writeln!(
                out,
                "double3 xformOp:translate = ({}, {}, {})",
                fmt_f64(translate[0]),
                fmt_f64(translate[1]),
                fmt_f64(translate[2])
            );
            write_indent(out, depth);
            let _ = writeln!(
                out,
                "float3 xformOp:rotateXYZ = ({}, {}, {})",
                fmt_f64(rotate_xyz_deg[0]),
                fmt_f64(rotate_xyz_deg[1]),
                fmt_f64(rotate_xyz_deg[2])
            );
            write_indent(out, depth);
            let _ = writeln!(
                out,
                "float3 xformOp:scale = ({}, {}, {})",
                fmt_f64(scale[0]),
                fmt_f64(scale[1]),
                fmt_f64(scale[2])
            );
            write_indent(out, depth);
            out.push_str(
                "uniform token[] xformOpOrder = [\"xformOp:translate\", \"xformOp:rotateXYZ\", \"xformOp:scale\"]\n",
            );
        }
        UsdTransform::TimeSampledMatrices(samples) => {
            if samples.is_empty() {
                return;
            }
            write_indent(out, depth);
            out.push_str("matrix4d xformOp:transform.timeSamples = {\n");
            for (frame, m) in samples {
                write_indent(out, depth + 1);
                let _ = write!(out, "{}: ", fmt_f64(*frame));
                write_matrix4d(out, m);
                out.push_str(",\n");
            }
            write_indent(out, depth);
            out.push_str("}\n");
            write_indent(out, depth);
            out.push_str("uniform token[] xformOpOrder = [\"xformOp:transform\"]\n");
        }
    }
}

fn write_sep<T>(out: &mut String, items: &[T], mut f: impl FnMut(&mut String, &T)) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        f(out, item);
    }
    out.push(']');
}

fn write_vec3_array(out: &mut String, pts: &[[f64; 3]]) {
    write_sep(out, pts, |o, p| {
        let _ = write!(
            o,
            "({}, {}, {})",
            fmt_f64(p[0]),
            fmt_f64(p[1]),
            fmt_f64(p[2])
        );
    });
}

fn write_vec2_array(out: &mut String, pts: &[[f64; 2]]) {
    write_sep(out, pts, |o, p| {
        let _ = write!(o, "({}, {})", fmt_f64(p[0]), fmt_f64(p[1]));
    });
}

fn write_vec4_array(out: &mut String, pts: &[[f64; 4]]) {
    write_sep(out, pts, |o, p| {
        let _ = write!(
            o,
            "({}, {}, {}, {})",
            fmt_f64(p[0]),
            fmt_f64(p[1]),
            fmt_f64(p[2]),
            fmt_f64(p[3])
        );
    });
}

fn write_f64_array(out: &mut String, vals: &[f64]) {
    write_sep(out, vals, |o, &v| o.push_str(&fmt_f64(v)));
}

fn write_i64_array(out: &mut String, vals: &[i64]) {
    write_sep(out, vals, |o, &v| {
        let _ = write!(o, "{v}");
    });
}

fn write_usize_array(out: &mut String, vals: &[usize]) {
    write_sep(out, vals, |o, &v| {
        let _ = write!(o, "{v}");
    });
}

fn write_u32_array(out: &mut String, vals: &[u32]) {
    write_sep(out, vals, |o, &v| {
        let _ = write!(o, "{v}");
    });
}

fn write_primvar_column(
    out: &mut String,
    usd_name: &str,
    col: &AttrColumn,
    interpolation: &str,
    depth: usize,
) {
    let type_name = match col {
        AttrColumn::Float(_) => "float[]",
        AttrColumn::Vec2(_) => "float2[]",
        AttrColumn::Vec3(_) => "float3[]",
        AttrColumn::Vec4(_) => "float4[]",
        AttrColumn::Int(_) => "int[]",
    };
    write_indent(out, depth);
    let _ = write!(out, "{type_name} primvars:{usd_name} = ");
    match col {
        AttrColumn::Float(v) => write_f64_array(out, v),
        AttrColumn::Vec2(v) => write_vec2_array(out, v),
        AttrColumn::Vec3(v) => write_vec3_array(out, v),
        AttrColumn::Vec4(v) => write_vec4_array(out, v),
        AttrColumn::Int(v) => write_i64_array(out, v),
    }
    let _ = writeln!(
        out,
        " (\n{}    interpolation = \"{interpolation}\"\n{})",
        "    ".repeat(depth),
        "    ".repeat(depth)
    );
}

fn write_detail_primvar(out: &mut String, name: &str, val: AttrValue, depth: usize) {
    let safe = sanitize_ident(name);
    write_indent(out, depth);
    match val {
        AttrValue::Float(v) => {
            let _ = write!(out, "float primvars:{safe} = {}", fmt_f64(v));
        }
        AttrValue::Vec2(v) => {
            let _ = write!(
                out,
                "float2 primvars:{safe} = ({}, {})",
                fmt_f64(v[0]),
                fmt_f64(v[1])
            );
        }
        AttrValue::Vec3(v) => {
            let _ = write!(
                out,
                "float3 primvars:{safe} = ({}, {}, {})",
                fmt_f64(v[0]),
                fmt_f64(v[1]),
                fmt_f64(v[2])
            );
        }
        AttrValue::Vec4(v) => {
            let _ = write!(
                out,
                "float4 primvars:{safe} = ({}, {}, {}, {})",
                fmt_f64(v[0]),
                fmt_f64(v[1]),
                fmt_f64(v[2]),
                fmt_f64(v[3])
            );
        }
        AttrValue::Int(v) => {
            let _ = write!(out, "int primvars:{safe} = {v}");
        }
    }
    let _ = writeln!(
        out,
        " (\n{}    interpolation = \"constant\"\n{})",
        "    ".repeat(depth),
        "    ".repeat(depth)
    );
}

fn write_material(out: &mut String, root_ident: &str, mat: &UsdMaterial, depth: usize) {
    let name = sanitize_ident(&mat.name);
    let shader_path = format!("/{root_ident}/Materials/{name}/PBRShader");
    write_indent(out, depth);
    let _ = writeln!(out, "def Material \"{name}\"");
    write_indent(out, depth);
    out.push_str("{\n");
    write_indent(out, depth + 1);
    let _ = writeln!(
        out,
        "token outputs:surface.connect = <{shader_path}.outputs:surface>"
    );
    out.push('\n');
    write_indent(out, depth + 1);
    out.push_str("def Shader \"PBRShader\"\n");
    write_indent(out, depth + 1);
    out.push_str("{\n");
    write_indent(out, depth + 2);
    out.push_str("uniform token info:id = \"UsdPreviewSurface\"\n");
    write_indent(out, depth + 2);
    let _ = writeln!(
        out,
        "color3f inputs:diffuseColor = ({}, {}, {})",
        fmt_f64(mat.diffuse_color[0]),
        fmt_f64(mat.diffuse_color[1]),
        fmt_f64(mat.diffuse_color[2])
    );
    write_indent(out, depth + 2);
    let _ = writeln!(out, "float inputs:roughness = {}", fmt_f64(mat.roughness));
    write_indent(out, depth + 2);
    let _ = writeln!(out, "float inputs:metallic = {}", fmt_f64(mat.metallic));
    if let Some(em) = mat.emissive_color {
        write_indent(out, depth + 2);
        let _ = writeln!(
            out,
            "color3f inputs:emissiveColor = ({}, {}, {})",
            fmt_f64(em[0]),
            fmt_f64(em[1]),
            fmt_f64(em[2])
        );
    }
    write_indent(out, depth + 2);
    let _ = writeln!(out, "float inputs:opacity = {}", fmt_f64(mat.opacity));
    write_indent(out, depth + 2);
    let _ = writeln!(out, "float inputs:ior = {}", fmt_f64(mat.ior));
    write_indent(out, depth + 2);
    out.push_str("token outputs:surface\n");
    write_indent(out, depth + 1);
    out.push_str("}\n");
    write_indent(out, depth);
    out.push_str("}\n");
}

fn write_mesh(out: &mut String, mesh: &UsdMesh, depth: usize) {
    write_mesh_bound(out, mesh, None, depth);
}

fn write_mesh_bound(out: &mut String, mesh: &UsdMesh, skel_path: Option<&str>, depth: usize) {
    let name = sanitize_ident(&mesh.name);
    let geo = &mesh.geo;
    let mut face_counts: Vec<usize> = Vec::new();
    let mut face_indices: Vec<u32> = Vec::new();
    let mut poly_vertex_slots: Vec<usize> = Vec::new();
    let mut poly_prims: Vec<usize> = Vec::new();
    let mut prim_to_face: Vec<Option<usize>> = vec![None; geo.prim_count()];

    for prim_idx in 0..geo.prim_count() {
        if geo.prim_kinds[prim_idx] != PrimKind::Polygon {
            continue;
        }
        let start = geo.prim_offsets[prim_idx] as usize;
        let end = geo.prim_offsets[prim_idx + 1] as usize;
        if end < start + 3 {
            continue;
        }
        let face_idx = face_counts.len();
        prim_to_face[prim_idx] = Some(face_idx);
        poly_prims.push(prim_idx);
        face_counts.push(end - start);
        for (offset, &pt_idx) in geo.vertices[start..end].iter().enumerate() {
            face_indices.push(pt_idx);
            poly_vertex_slots.push(start + offset);
        }
    }

    let schemas: &[&str] = match (mesh.material_binding.is_some(), skel_path.is_some()) {
        (true, true) => &["\"MaterialBindingAPI\"", "\"SkelBindingAPI\""],
        (true, false) => &["\"MaterialBindingAPI\""],
        (false, true) => &["\"SkelBindingAPI\""],
        (false, false) => &[],
    };
    write_indent(out, depth);
    if !schemas.is_empty() {
        let ind = "    ".repeat(depth + 1);
        let ind0 = "    ".repeat(depth);
        let _ = write!(
            out,
            "def Mesh \"{name}\" (\n{ind}prepend apiSchemas = [{}]\n{ind0})\n{ind0}{{\n",
            schemas.join(", ")
        );
    } else {
        let _ = write!(out, "def Mesh \"{name}\"\n{}{{\n", "    ".repeat(depth));
    }
    if let Some(sp) = skel_path {
        let i1 = "    ".repeat(depth + 1);
        let i2 = "    ".repeat(depth + 2);
        let _ = writeln!(out, "{i1}rel skel:skeleton = <{sp}>");
        if let Some(AttrColumn::Int(ji)) = geo.point_attrs.get("joint_index")
            && !ji.is_empty()
            && ji.len() == geo.positions.len()
        {
            let _ = write!(out, "{i1}int[] primvars:skel:jointIndices = ");
            write_i64_array(out, ji);
            let _ = write!(
                out,
                " (\n{i2}elementSize = 1\n{i2}interpolation = \"vertex\"\n{i1})\n{i1}float[] primvars:skel:jointWeights = "
            );
            write_f64_array(out, &vec![1.0; ji.len()]);
            let _ = writeln!(
                out,
                " (\n{i2}elementSize = 1\n{i2}interpolation = \"vertex\"\n{i1})"
            );
        } else {
            let _ = write!(
                out,
                "{i1}int[] primvars:skel:jointIndices = [0] (\n{i2}elementSize = 1\n{i2}interpolation = \"constant\"\n{i1})\n\
                 {i1}float[] primvars:skel:jointWeights = [1] (\n{i2}elementSize = 1\n{i2}interpolation = \"constant\"\n{i1})\n"
            );
        }
    }

    if let Some((lo, hi)) = union_bounds(&geo.positions, &mesh.points_time_samples) {
        write_indent(out, depth + 1);
        let _ = writeln!(
            out,
            "float3[] extent = [({}, {}, {}), ({}, {}, {})]",
            fmt_f64(lo[0]),
            fmt_f64(lo[1]),
            fmt_f64(lo[2]),
            fmt_f64(hi[0]),
            fmt_f64(hi[1]),
            fmt_f64(hi[2])
        );
    }

    write_indent(out, depth + 1);
    out.push_str("int[] faceVertexCounts = ");
    write_usize_array(out, &face_counts);
    out.push('\n');

    write_indent(out, depth + 1);
    out.push_str("int[] faceVertexIndices = ");
    write_u32_array(out, &face_indices);
    out.push('\n');

    write_indent(out, depth + 1);
    out.push_str("point3f[] points = ");
    write_vec3_array(out, &geo.positions);
    out.push('\n');
    write_points_time_samples(out, &mesh.points_time_samples, depth + 1);

    write_indent(out, depth + 1);
    let _ = writeln!(
        out,
        "uniform token subdivisionScheme = \"{}\"",
        mesh.subdivision_scheme.as_str()
    );

    // Normals: omit frozen rest normals on deforming meshes (`points.timeSamples`) so DCC renderers
    // recompute smooth per-frame normals instead of shading with stale rest-pose normals.
    if mesh.points_time_samples.is_empty() {
        if let Some(AttrColumn::Vec3(n_vert)) = geo.vertex_attrs.get("N") {
            let gathered: Vec<[f64; 3]> = poly_vertex_slots
                .iter()
                .filter_map(|&slot| n_vert.get(slot).copied())
                .collect();
            if gathered.len() == face_indices.len() {
                write_indent(out, depth + 1);
                out.push_str("normal3f[] normals = ");
                write_vec3_array(out, &gathered);
                let _ = writeln!(
                    out,
                    " (\n{}    interpolation = \"faceVarying\"\n{})",
                    "    ".repeat(depth + 1),
                    "    ".repeat(depth + 1)
                );
            }
        } else if let Some(AttrColumn::Vec3(n_pt)) = geo.point_attrs.get("N")
            && n_pt.len() == geo.positions.len()
        {
            write_indent(out, depth + 1);
            out.push_str("normal3f[] normals = ");
            write_vec3_array(out, n_pt);
            let _ = writeln!(
                out,
                " (\n{}    interpolation = \"vertex\"\n{})",
                "    ".repeat(depth + 1),
                "    ".repeat(depth + 1)
            );
        }
    }

    // UVs (`uv` or `st`) -> `texCoord2f[] primvars:st`
    if let Some(AttrColumn::Vec2(uv_vert)) = geo
        .vertex_attrs
        .get("uv")
        .or_else(|| geo.vertex_attrs.get("st"))
    {
        let gathered: Vec<[f64; 2]> = poly_vertex_slots
            .iter()
            .filter_map(|&slot| uv_vert.get(slot).copied())
            .collect();
        if gathered.len() == face_indices.len() {
            write_indent(out, depth + 1);
            out.push_str("texCoord2f[] primvars:st = ");
            write_vec2_array(out, &gathered);
            let _ = writeln!(
                out,
                " (\n{}    interpolation = \"faceVarying\"\n{})",
                "    ".repeat(depth + 1),
                "    ".repeat(depth + 1)
            );
        }
    } else if let Some(AttrColumn::Vec2(uv_pt)) = geo
        .point_attrs
        .get("uv")
        .or_else(|| geo.point_attrs.get("st"))
        && uv_pt.len() == geo.positions.len()
    {
        write_indent(out, depth + 1);
        out.push_str("texCoord2f[] primvars:st = ");
        write_vec2_array(out, uv_pt);
        let _ = writeln!(
            out,
            " (\n{}    interpolation = \"vertex\"\n{})",
            "    ".repeat(depth + 1),
            "    ".repeat(depth + 1)
        );
    }

    // Display color (`Cd`) -> `color3f[] primvars:displayColor`
    if let Some(AttrColumn::Vec3(cd_pt)) = geo.point_attrs.get("Cd") {
        if cd_pt.len() == geo.positions.len() {
            write_indent(out, depth + 1);
            out.push_str("color3f[] primvars:displayColor = ");
            write_vec3_array(out, cd_pt);
            let _ = writeln!(
                out,
                " (\n{}    interpolation = \"vertex\"\n{})",
                "    ".repeat(depth + 1),
                "    ".repeat(depth + 1)
            );
        }
    } else if let Some(AttrColumn::Vec3(cd_prim)) = geo.prim_attrs.get("Cd") {
        let gathered: Vec<[f64; 3]> = poly_prims
            .iter()
            .filter_map(|&p| cd_prim.get(p).copied())
            .collect();
        if gathered.len() == face_counts.len() {
            write_indent(out, depth + 1);
            out.push_str("color3f[] primvars:displayColor = ");
            write_vec3_array(out, &gathered);
            let _ = writeln!(
                out,
                " (\n{}    interpolation = \"uniform\"\n{})",
                "    ".repeat(depth + 1),
                "    ".repeat(depth + 1)
            );
        }
    }

    // Remaining custom Point attributes -> `interpolation = "vertex"`
    for (attr_name, col) in &geo.point_attrs {
        if matches!(attr_name.as_str(), "N" | "uv" | "st" | "Cd") {
            continue;
        }
        write_primvar_column(out, &sanitize_ident(attr_name), col, "vertex", depth + 1);
    }

    // Remaining custom Vertex attributes -> `interpolation = "faceVarying"`
    for (attr_name, col) in &geo.vertex_attrs {
        if matches!(attr_name.as_str(), "N" | "uv" | "st") {
            continue;
        }
        if let Ok(gathered) = col.gather(&poly_vertex_slots) {
            write_primvar_column(
                out,
                &sanitize_ident(attr_name),
                &gathered,
                "faceVarying",
                depth + 1,
            );
        }
    }

    // Remaining custom Prim attributes -> `interpolation = "uniform"`
    for (attr_name, col) in &geo.prim_attrs {
        if attr_name == "Cd" {
            continue;
        }
        if let Ok(gathered) = col.gather(&poly_prims) {
            write_primvar_column(
                out,
                &sanitize_ident(attr_name),
                &gathered,
                "uniform",
                depth + 1,
            );
        }
    }

    // Detail attributes -> `interpolation = "constant"`
    for (attr_name, &val) in &geo.detail_attrs {
        write_detail_primvar(out, attr_name, val, depth + 1);
    }

    if let Some(mat_path) = &mesh.material_binding {
        write_indent(out, depth + 1);
        let _ = writeln!(out, "rel material:binding = <{mat_path}>");
    }

    write_transform(out, &mesh.transform, depth + 1);

    // Prim groups -> `UsdGeomSubset` children
    for (group_name, mask) in &geo.prim_groups {
        let mut subset_indices = Vec::new();
        for (prim_idx, &member) in mask.iter().enumerate() {
            if member && let Some(face_idx) = prim_to_face.get(prim_idx).copied().flatten() {
                subset_indices.push(face_idx);
            }
        }
        let g_ident = sanitize_ident(group_name);
        let subset_mat = mesh.subset_material_bindings.get(group_name);
        out.push('\n');
        write_indent(out, depth + 1);
        if subset_mat.is_some() {
            let _ = writeln!(out, "def GeomSubset \"{g_ident}\" (");
            write_indent(out, depth + 2);
            out.push_str("prepend apiSchemas = [\"MaterialBindingAPI\"]\n");
            write_indent(out, depth + 1);
            out.push_str(")\n");
        } else {
            let _ = writeln!(out, "def GeomSubset \"{g_ident}\"");
        }
        write_indent(out, depth + 1);
        out.push_str("{\n");
        write_indent(out, depth + 2);
        out.push_str("uniform token elementType = \"face\"\n");
        write_indent(out, depth + 2);
        out.push_str("uniform token familyName = \"gaugeGroup\"\n");
        write_indent(out, depth + 2);
        out.push_str("int[] indices = ");
        write_usize_array(out, &subset_indices);
        out.push('\n');
        if let Some(mat_path) = subset_mat {
            write_indent(out, depth + 2);
            let _ = writeln!(out, "rel material:binding = <{mat_path}>");
        }
        write_indent(out, depth + 1);
        out.push_str("}\n");
    }

    write_indent(out, depth);
    out.push_str("}\n");
}

fn union_bounds(pts: &[[f64; 3]], ts: &[(f64, Vec<[f64; 3]>)]) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts.iter().chain(ts.iter().flat_map(|(_, v)| v.iter())) {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    lo[0].is_finite().then_some((lo, hi))
}

fn write_points_time_samples(out: &mut String, samples: &[(f64, Vec<[f64; 3]>)], depth: usize) {
    if samples.is_empty() {
        return;
    }
    write_indent(out, depth);
    out.push_str("point3f[] points.timeSamples = {\n");
    for (idx, (t, pts)) in samples.iter().enumerate() {
        write_indent(out, depth + 1);
        let _ = write!(out, "{}: ", fmt_f64(*t));
        write_vec3_array(out, pts);
        if idx + 1 < samples.len() {
            out.push(',');
        }
        out.push('\n');
    }
    write_indent(out, depth);
    out.push_str("}\n");
}

fn write_curves(out: &mut String, curves: &UsdCurves, depth: usize) {
    let name = sanitize_ident(&curves.name);
    let geo = &curves.geo;
    let mut curve_counts: Vec<usize> = Vec::new();
    let mut curve_points: Vec<[f64; 3]> = Vec::new();
    let mut curve_widths: Vec<f64> = Vec::new();
    let mut any_closed = false;

    let width_col = match geo
        .point_attrs
        .get("width")
        .or_else(|| geo.point_attrs.get("pscale"))
    {
        Some(AttrColumn::Float(v)) => Some(v),
        _ => None,
    };

    for prim_idx in 0..geo.prim_count() {
        let PrimKind::Polyline { closed } = geo.prim_kinds[prim_idx] else {
            continue;
        };
        if closed {
            any_closed = true;
        }
        let start = geo.prim_offsets[prim_idx] as usize;
        let end = geo.prim_offsets[prim_idx + 1] as usize;
        if end < start + 2 {
            continue;
        }
        curve_counts.push(end - start);
        for &pt_u32 in &geo.vertices[start..end] {
            let pt = pt_u32 as usize;
            if let Some(&pos) = geo.positions.get(pt) {
                curve_points.push(pos);
                let w = width_col
                    .and_then(|c| c.get(pt).copied())
                    .unwrap_or(curves.default_width);
                curve_widths.push(w);
            }
        }
    }

    write_indent(out, depth);
    if curves.material_binding.is_some() {
        let _ = writeln!(out, "def BasisCurves \"{name}\" (");
        write_indent(out, depth + 1);
        out.push_str("prepend apiSchemas = [\"MaterialBindingAPI\"]\n");
        write_indent(out, depth);
        out.push_str(")\n");
    } else {
        let _ = writeln!(out, "def BasisCurves \"{name}\"");
    }
    write_indent(out, depth);
    out.push_str("{\n");
    write_indent(out, depth + 1);
    out.push_str("uniform token type = \"linear\"\n");
    write_indent(out, depth + 1);
    let wrap = if any_closed {
        "periodic"
    } else {
        "nonperiodic"
    };
    let _ = writeln!(out, "uniform token wrap = \"{wrap}\"");
    if let Some((lo, hi)) = union_bounds(&curve_points, &curves.points_time_samples) {
        write_indent(out, depth + 1);
        let _ = writeln!(
            out,
            "float3[] extent = [({}, {}, {}), ({}, {}, {})]",
            fmt_f64(lo[0]),
            fmt_f64(lo[1]),
            fmt_f64(lo[2]),
            fmt_f64(hi[0]),
            fmt_f64(hi[1]),
            fmt_f64(hi[2])
        );
    }
    write_indent(out, depth + 1);
    out.push_str("int[] curveVertexCounts = ");
    write_usize_array(out, &curve_counts);
    out.push('\n');
    write_indent(out, depth + 1);
    out.push_str("point3f[] points = ");
    write_vec3_array(out, &curve_points);
    out.push('\n');
    write_points_time_samples(out, &curves.points_time_samples, depth + 1);
    write_indent(out, depth + 1);
    out.push_str("float[] widths = ");
    write_f64_array(out, &curve_widths);
    let _ = writeln!(
        out,
        " (\n{}    interpolation = \"vertex\"\n{})",
        "    ".repeat(depth + 1),
        "    ".repeat(depth + 1)
    );
    if let Some(mat_path) = &curves.material_binding {
        write_indent(out, depth + 1);
        let _ = writeln!(out, "rel material:binding = <{mat_path}>");
    }
    write_transform(out, &curves.transform, depth + 1);
    write_indent(out, depth);
    out.push_str("}\n");
}

fn write_camera(out: &mut String, cam: &UsdCamera, depth: usize) {
    let (ind, ind1) = ("    ".repeat(depth), "    ".repeat(depth + 1));
    let _ = writeln!(
        out,
        "{ind}def Camera \"{}\"\n{ind}{{\n{ind1}float2 clippingRange = ({}, {})\n{ind1}float focalLength = {}\n{ind1}float horizontalAperture = {}\n{ind1}float verticalAperture = {}",
        sanitize_ident(&cam.name),
        fmt_f64(cam.clipping_range[0]),
        fmt_f64(cam.clipping_range[1]),
        fmt_f64(cam.focal_length_mm),
        fmt_f64(cam.horizontal_aperture_mm),
        fmt_f64(cam.vertical_aperture_mm),
    );
    write_transform(out, &cam.transform, depth + 1);
    let _ = writeln!(out, "{ind}}}");
}

fn write_volume(out: &mut String, vol: &UsdVolume, parent_path: &str, depth: usize) {
    let (ind, ind1, ind2) = (
        "    ".repeat(depth),
        "    ".repeat(depth + 1),
        "    ".repeat(depth + 2),
    );
    let name = sanitize_ident(&vol.name);
    let grid = sanitize_ident(&vol.grid_name);
    let _ = writeln!(
        out,
        "{ind}def Volume \"{name}\"\n{ind}{{\n{ind1}float3[] extent = [({}, {}, {}), ({}, {}, {})]\n{ind1}rel field:{grid} = <{parent_path}/{name}/field>\n{ind1}custom double gauge:voxelSize = {}",
        fmt_f64(vol.extent[0][0]), fmt_f64(vol.extent[0][1]), fmt_f64(vol.extent[0][2]),
        fmt_f64(vol.extent[1][0]), fmt_f64(vol.extent[1][1]), fmt_f64(vol.extent[1][2]),
        fmt_f64(vol.voxel_size),
    );
    write_transform(out, &vol.transform, depth + 1);
    let _ = writeln!(
        out,
        "\n{ind1}def OpenVDBAsset \"field\"\n{ind1}{{\n{ind2}token fieldName = \"{}\"\n{ind2}asset filePath = @{}@",
        escape_usd_string(&vol.grid_name),
        vol.file_path,
    );
    if !vol.file_path_time_samples.is_empty() {
        let _ = writeln!(out, "{ind2}asset filePath.timeSamples = {{");
        for (tc, path) in &vol.file_path_time_samples {
            let _ = writeln!(out, "{ind2}    {}: @{}@,", fmt_f64(*tc), path);
        }
        let _ = writeln!(out, "{ind2}}}");
    }
    let _ = writeln!(out, "{ind1}}}\n{ind}}}");
}

fn write_token_array(out: &mut String, tokens: &[String]) {
    write_sep(out, tokens, |o, tok| {
        let _ = write!(o, "\"{}\"", escape_usd_string(tok));
    });
}

fn write_matrix4d_array(out: &mut String, mats: &[[[f64; 4]; 4]]) {
    write_sep(out, mats, write_matrix4d);
}

fn write_skel_root(out: &mut String, root: &UsdSkelRoot, parent_path: &str, depth: usize) {
    let name = sanitize_ident(&root.name);
    let root_path = format!("{parent_path}/{name}");
    let skel_name = sanitize_ident(&root.skeleton.name);
    let skel_path = format!("{root_path}/{skel_name}");

    write_indent(out, depth);
    let _ = writeln!(out, "def SkelRoot \"{name}\"");
    write_indent(out, depth);
    out.push_str("{\n");
    write_transform(out, &root.transform, depth + 1);

    // Child `Skeleton` prim
    out.push('\n');
    write_indent(out, depth + 1);
    if root.animation.is_some() {
        let _ = writeln!(out, "def Skeleton \"{skel_name}\" (");
        write_indent(out, depth + 2);
        out.push_str("prepend apiSchemas = [\"SkelBindingAPI\"]\n");
        write_indent(out, depth + 1);
        out.push_str(")\n");
    } else {
        let _ = writeln!(out, "def Skeleton \"{skel_name}\"");
    }
    write_indent(out, depth + 1);
    out.push_str("{\n");
    write_indent(out, depth + 2);
    out.push_str("uniform token[] joints = ");
    write_token_array(out, &root.skeleton.joints);
    out.push('\n');
    write_indent(out, depth + 2);
    out.push_str("uniform matrix4d[] bindTransforms = ");
    write_matrix4d_array(out, &root.skeleton.bind_transforms);
    out.push('\n');
    write_indent(out, depth + 2);
    out.push_str("uniform matrix4d[] restTransforms = ");
    write_matrix4d_array(out, &root.skeleton.rest_transforms);
    out.push('\n');
    if let Some(anim) = &root.animation {
        let anim_name = sanitize_ident(&anim.name);
        write_indent(out, depth + 2);
        let _ = writeln!(out, "rel skel:animationSource = <{root_path}/{anim_name}>");
    }
    write_indent(out, depth + 1);
    out.push_str("}\n");

    // Optional child `SkelAnimation` prim
    if let Some(anim) = &root.animation {
        let anim_name = sanitize_ident(&anim.name);
        out.push('\n');
        write_indent(out, depth + 1);
        let _ = writeln!(out, "def SkelAnimation \"{anim_name}\"");
        write_indent(out, depth + 1);
        out.push_str("{\n");
        write_indent(out, depth + 2);
        out.push_str("uniform token[] joints = ");
        write_token_array(out, &anim.joints);
        out.push('\n');

        if !anim.samples.is_empty() {
            write_indent(out, depth + 2);
            out.push_str("float3[] translations.timeSamples = {\n");
            for s in &anim.samples {
                write_indent(out, depth + 3);
                let _ = write!(out, "{}: ", fmt_f64(s.time_code));
                write_vec3_array(out, &s.translations);
                out.push_str(",\n");
            }
            write_indent(out, depth + 2);
            out.push_str("}\n");

            write_indent(out, depth + 2);
            out.push_str("quatf[] rotations.timeSamples = {\n");
            for s in &anim.samples {
                write_indent(out, depth + 3);
                let _ = write!(out, "{}: ", fmt_f64(s.time_code));
                write_vec4_array(out, &s.rotations_wxyz);
                out.push_str(",\n");
            }
            write_indent(out, depth + 2);
            out.push_str("}\n");

            write_indent(out, depth + 2);
            out.push_str("half3[] scales.timeSamples = {\n");
            for s in &anim.samples {
                write_indent(out, depth + 3);
                let _ = write!(out, "{}: ", fmt_f64(s.time_code));
                write_vec3_array(out, &s.scales);
                out.push_str(",\n");
            }
            write_indent(out, depth + 2);
            out.push_str("}\n");
        }

        write_indent(out, depth + 1);
        out.push_str("}\n");
    }

    // Bound child meshes referencing `skel_path` via `SkelBindingAPI`.
    for mesh in &root.meshes {
        out.push('\n');
        write_mesh_bound(out, mesh, Some(&skel_path), depth + 1);
    }

    write_indent(out, depth);
    out.push_str("}\n");
}

fn write_prim(out: &mut String, prim: &UsdPrim, parent_path: &str, depth: usize) {
    match prim {
        UsdPrim::Xform(xf) => {
            let name = sanitize_ident(&xf.name);
            let this_path = format!("{parent_path}/{name}");
            write_indent(out, depth);
            if xf.material_binding.is_some() {
                let _ = writeln!(out, "def Xform \"{name}\" (");
                write_indent(out, depth + 1);
                out.push_str("prepend apiSchemas = [\"MaterialBindingAPI\"]\n");
                write_indent(out, depth);
                out.push_str(")\n");
            } else {
                let _ = writeln!(out, "def Xform \"{name}\"");
            }
            write_indent(out, depth);
            out.push_str("{\n");
            if let Some(mat_path) = &xf.material_binding {
                write_indent(out, depth + 1);
                let _ = writeln!(out, "rel material:binding = <{mat_path}>");
            }
            write_transform(out, &xf.transform, depth + 1);
            for child in &xf.children {
                out.push('\n');
                write_prim(out, child, &this_path, depth + 1);
            }
            write_indent(out, depth);
            out.push_str("}\n");
        }
        UsdPrim::Mesh(mesh) => write_mesh(out, mesh, depth),
        UsdPrim::Curves(curves) => write_curves(out, curves, depth),
        UsdPrim::Camera(cam) => write_camera(out, cam, depth),
        UsdPrim::Volume(vol) => write_volume(out, vol, parent_path, depth),
        UsdPrim::SkelRoot(root) => write_skel_root(out, root, parent_path, depth),
    }
}

/// Serialize a [`UsdStage`] into canonical ASCII OpenUSD (`#usda 1.0`).
pub fn write_usda(stage: &UsdStage) -> String {
    let root = sanitize_ident(&stage.default_prim);
    let mut out = String::with_capacity(4096);
    out.push_str("#usda 1.0\n(\n");
    let _ = writeln!(out, "    defaultPrim = \"{root}\"");
    if let Some(doc) = &stage.doc {
        let _ = writeln!(out, "    doc = \"{}\"", escape_usd_string(doc));
    }
    let _ = writeln!(out, "    framesPerSecond = {}", fmt_f64(stage.fps));
    let _ = writeln!(
        out,
        "    metersPerUnit = {}",
        fmt_f64(stage.meters_per_unit)
    );
    if let Some(start) = stage.start_frame {
        let _ = writeln!(out, "    startTimeCode = {}", fmt_f64(start));
    }
    if let Some(end) = stage.end_frame {
        let _ = writeln!(out, "    endTimeCode = {}", fmt_f64(end));
    }
    let _ = writeln!(out, "    timeCodesPerSecond = {}", fmt_f64(stage.fps));
    let _ = writeln!(out, "    upAxis = \"{}\"", stage.up_axis.as_str());
    out.push_str(")\n\n");

    let root_path = format!("/{root}");
    let _ = writeln!(out, "def Xform \"{root}\"");
    out.push_str("{\n");

    if !stage.materials.is_empty() {
        out.push_str("    def Scope \"Materials\"\n    {\n");
        for (i, mat) in stage.materials.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            write_material(&mut out, &root, mat, 2);
        }
        out.push_str("    }\n");
    }

    for child in &stage.children {
        out.push('\n');
        write_prim(&mut out, child, &root_path, 1);
    }

    out.push_str("}\n");
    out
}

// --------------------------------------------------------------------------- Round-trip `.usda` parser

fn err_invalid(msg: impl Into<String>) -> InterchangeError {
    InterchangeError::new(InterchangeCode::InputInvalid, msg)
}

fn find_matching_delim(bytes: &[u8], start: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn parse_quoted_after(s: &str) -> Option<(String, usize)> {
    let q1 = s.find('"')?;
    let rest = &s[q1 + 1..];
    let q2 = rest.find('"')?;
    Some((rest[..q2].to_owned(), q1 + 1 + q2 + 1))
}

fn parse_i64_list(inner: &str) -> Result<Vec<i64>, InterchangeError> {
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v = t
            .parse::<i64>()
            .map_err(|e| err_invalid(format!("invalid integer `{t}` in usda array: {e}")))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_f64_list(inner: &str) -> Result<Vec<f64>, InterchangeError> {
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v = t
            .parse::<f64>()
            .map_err(|e| err_invalid(format!("invalid float `{t}` in usda array: {e}")))?;
        out.push(v);
    }
    Ok(out)
}

fn parse_tuple_list<const N: usize>(inner: &str) -> Result<Vec<[f64; N]>, InterchangeError> {
    let mut out = Vec::new();
    let bytes = inner.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'(' {
            let end = find_matching_delim(bytes, i, b'(', b')')
                .ok_or_else(|| err_invalid("unterminated tuple in usda array"))?;
            let vals = parse_f64_list(&inner[i + 1..end])?;
            if vals.len() != N {
                return Err(err_invalid(format!(
                    "expected {N}-tuple in usda array, got {}",
                    vals.len()
                )));
            }
            let mut arr = [0.0; N];
            arr.copy_from_slice(&vals);
            out.push(arr);
            i = end + 1;
        } else {
            i += 1;
        }
    }
    Ok(out)
}

fn parse_interpolation_meta(after_val: &str) -> (Option<String>, usize) {
    let trimmed_start = after_val.len() - after_val.trim_start().len();
    let rest = &after_val[trimmed_start..];
    if !rest.starts_with('(') {
        return (None, 0);
    }
    let Some(end) = find_matching_delim(rest.as_bytes(), 0, b'(', b')') else {
        return (None, 0);
    };
    let meta = &rest[1..end];
    let interp = meta
        .find("interpolation")
        .and_then(|pos| parse_quoted_after(&meta[pos..]).map(|(s, _)| s));
    (interp, trimmed_start + end + 1)
}

fn parse_geom_subset(body: &str) -> Result<Vec<usize>, InterchangeError> {
    let Some(idx_pos) = body.find("indices") else {
        return Ok(Vec::new());
    };
    let rest = &body[idx_pos..];
    let Some(eq) = rest.find('=') else {
        return Ok(Vec::new());
    };
    let after_eq = &rest[eq + 1..];
    let Some(lb) = after_eq.find('[') else {
        return Ok(Vec::new());
    };
    let rb = find_matching_delim(after_eq.as_bytes(), lb, b'[', b']')
        .ok_or_else(|| err_invalid("unterminated GeomSubset indices array"))?;
    let ints = parse_i64_list(&after_eq[lb + 1..rb])?;
    ints.into_iter()
        .map(|v| usize::try_from(v).map_err(|_| err_invalid(format!("negative subset index {v}"))))
        .collect()
}

fn parse_mesh_block(body: &str) -> Result<GeoTable, InterchangeError> {
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut face_counts: Vec<usize> = Vec::new();
    let mut face_indices: Vec<u32> = Vec::new();
    let mut pending_attrs: Vec<(String, AttrColumn, String)> = Vec::new();
    let mut pending_details: Vec<(String, AttrValue)> = Vec::new();
    let mut subsets: Vec<(String, Vec<usize>)> = Vec::new();

    // Walk top-level statements inside the Mesh `{ ... }` body.
    let bytes = body.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        // Skip whitespace and line comments.
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        if bytes[pos] == b'#' {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }

        let rest = &body[pos..];

        // Nested `def GeomSubset "<name>" ... { ... }` (or any other nested `def ... { ... }`).
        if rest.starts_with("def ") {
            let Some(lb) = rest.find('{') else {
                break;
            };
            let rb = find_matching_delim(rest.as_bytes(), lb, b'{', b'}')
                .ok_or_else(|| err_invalid("unterminated nested def block in Mesh"))?;
            let header = &rest[..lb];
            if header.starts_with("def GeomSubset")
                && let Some((gname, _)) = parse_quoted_after(header)
            {
                let indices = parse_geom_subset(&rest[lb + 1..rb])?;
                subsets.push((gname, indices));
            }
            pos += rb + 1;
            continue;
        }

        // Find end of statement (either array `[...]` + optional `(...)`, or line end).
        let line_end = rest.find('\n').unwrap_or(rest.len());
        let line = rest[..line_end].trim();
        let Some(eq_rel) = rest.find('=') else {
            pos += line_end.saturating_add(1);
            continue;
        };
        if eq_rel > line_end {
            pos += line_end.saturating_add(1);
            continue;
        }

        let lhs = rest[..eq_rel].trim();
        let mut lhs_parts = lhs.split_whitespace();
        let Some(first_tok) = lhs_parts.next() else {
            pos += line_end.saturating_add(1);
            continue;
        };
        let (type_tok, attr_tok) = if first_tok == "uniform" || first_tok == "custom" {
            let Some(t) = lhs_parts.next() else {
                pos += line_end.saturating_add(1);
                continue;
            };
            let Some(a) = lhs_parts.next() else {
                pos += line_end.saturating_add(1);
                continue;
            };
            (t, a)
        } else if first_tok == "rel" {
            pos += line_end.saturating_add(1);
            continue;
        } else {
            let Some(a) = lhs_parts.next() else {
                pos += line_end.saturating_add(1);
                continue;
            };
            (first_tok, a)
        };

        let after_eq = &rest[eq_rel + 1..];
        let after_eq_ws = after_eq.len() - after_eq.trim_start().len();
        let val_start = eq_rel + 1 + after_eq_ws;
        let val_rest = &rest[val_start..];

        if val_rest.starts_with('[') {
            let rb = find_matching_delim(val_rest.as_bytes(), 0, b'[', b']')
                .ok_or_else(|| err_invalid(format!("unterminated array for `{attr_tok}`")))?;
            let inner = &val_rest[1..rb];
            let (interp, meta_consumed) = parse_interpolation_meta(&val_rest[rb + 1..]);
            let interp = interp.unwrap_or_else(|| "vertex".to_owned());

            match attr_tok {
                "points" => {
                    positions = parse_tuple_list::<3>(inner)?;
                }
                "faceVertexCounts" => {
                    let ints = parse_i64_list(inner)?;
                    face_counts = ints
                        .into_iter()
                        .map(|v| {
                            usize::try_from(v)
                                .map_err(|_| err_invalid(format!("negative face count {v}")))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                }
                "faceVertexIndices" => {
                    let ints = parse_i64_list(inner)?;
                    face_indices = ints
                        .into_iter()
                        .map(|v| {
                            u32::try_from(v)
                                .map_err(|_| err_invalid(format!("invalid vertex index {v}")))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                }
                "normals" => {
                    let vals = parse_tuple_list::<3>(inner)?;
                    pending_attrs.push(("N".to_owned(), AttrColumn::Vec3(vals), interp));
                }
                "primvars:st" => {
                    let vals = parse_tuple_list::<2>(inner)?;
                    pending_attrs.push(("uv".to_owned(), AttrColumn::Vec2(vals), interp));
                }
                "primvars:displayColor" => {
                    let vals = parse_tuple_list::<3>(inner)?;
                    pending_attrs.push(("Cd".to_owned(), AttrColumn::Vec3(vals), interp));
                }
                other if other.starts_with("primvars:") => {
                    let name = other.trim_start_matches("primvars:").to_owned();
                    let col = match type_tok {
                        "float[]" | "double[]" => AttrColumn::Float(parse_f64_list(inner)?),
                        "float2[]" | "double2[]" | "texCoord2f[]" => {
                            AttrColumn::Vec2(parse_tuple_list::<2>(inner)?)
                        }
                        "float3[]" | "double3[]" | "color3f[]" | "normal3f[]" | "vector3f[]" => {
                            AttrColumn::Vec3(parse_tuple_list::<3>(inner)?)
                        }
                        "float4[]" | "double4[]" | "quatf[]" => {
                            AttrColumn::Vec4(parse_tuple_list::<4>(inner)?)
                        }
                        "int[]" => AttrColumn::Int(parse_i64_list(inner)?),
                        _ => {
                            pos += val_start + rb + 1 + meta_consumed;
                            continue;
                        }
                    };
                    pending_attrs.push((name, col, interp));
                }
                _ => {}
            }
            pos += val_start + rb + 1 + meta_consumed;
        } else if attr_tok.starts_with("primvars:") {
            // Constant (detail) scalar/tuple primvar.
            let name = attr_tok.trim_start_matches("primvars:").to_owned();
            let (val_str, val_end_rel) = if val_rest.starts_with('(') {
                let rp = find_matching_delim(val_rest.as_bytes(), 0, b'(', b')')
                    .ok_or_else(|| err_invalid(format!("unterminated tuple for `{attr_tok}`")))?;
                (&val_rest[..=rp], rp + 1)
            } else {
                let end = val_rest
                    .find(|c: char| c.is_whitespace() || c == '(')
                    .unwrap_or(val_rest.len());
                (&val_rest[..end], end)
            };
            let (_interp, meta_consumed) = parse_interpolation_meta(&val_rest[val_end_rel..]);
            let maybe_val = match type_tok {
                "float" | "double" => val_str.trim().parse::<f64>().ok().map(AttrValue::Float),
                "int" => val_str.trim().parse::<i64>().ok().map(AttrValue::Int),
                "float2" | "double2" => parse_f64_list(val_str.trim_matches(['(', ')']))
                    .ok()
                    .filter(|v| v.len() == 2)
                    .map(|v| AttrValue::Vec2([v[0], v[1]])),
                "float3" | "double3" => parse_f64_list(val_str.trim_matches(['(', ')']))
                    .ok()
                    .filter(|v| v.len() == 3)
                    .map(|v| AttrValue::Vec3([v[0], v[1], v[2]])),
                "float4" | "double4" => parse_f64_list(val_str.trim_matches(['(', ')']))
                    .ok()
                    .filter(|v| v.len() == 4)
                    .map(|v| AttrValue::Vec4([v[0], v[1], v[2], v[3]])),
                _ => None,
            };
            if let Some(v) = maybe_val {
                pending_details.push((name, v));
            }
            pos += val_start + val_end_rel + meta_consumed;
        } else if val_rest.starts_with('{') {
            let rb = find_matching_delim(val_rest.as_bytes(), 0, b'{', b'}')
                .ok_or_else(|| err_invalid(format!("unterminated block for `{attr_tok}`")))?;
            pos += val_start + rb + 1;
        } else {
            let _ = line;
            pos += line_end.saturating_add(1);
        }
    }

    let mut geo = GeoTable::new();
    for p in positions {
        geo.add_point(p)
            .map_err(|e| err_invalid(format!("invalid point in usda Mesh: {e}")))?;
    }
    let mut cursor = 0usize;
    for count in face_counts {
        if cursor + count > face_indices.len() {
            return Err(err_invalid(
                "faceVertexIndices shorter than sum of faceVertexCounts",
            ));
        }
        geo.add_polygon(&face_indices[cursor..cursor + count])
            .map_err(|e| err_invalid(format!("invalid polygon in usda Mesh: {e}")))?;
        cursor += count;
    }

    for (name, col, interp) in pending_attrs {
        let res = match interp.as_str() {
            "vertex" | "varying" => geo.set_point_attr(name, col),
            "faceVarying" => geo.set_vertex_attr(name, col),
            "uniform" => geo.set_prim_attr(name, col),
            _ => continue,
        };
        res.map_err(|e| err_invalid(format!("invalid primvar in usda Mesh: {e}")))?;
    }

    for (name, val) in pending_details {
        geo.set_detail_attr(name, val)
            .map_err(|e| err_invalid(format!("invalid detail primvar in usda Mesh: {e}")))?;
    }

    for (group_name, indices) in subsets {
        let mut mask = vec![false; geo.prim_count()];
        for idx in indices {
            if idx < mask.len() {
                mask[idx] = true;
            }
        }
        geo.set_prim_group(group_name, mask)
            .map_err(|e| err_invalid(format!("invalid GeomSubset in usda Mesh: {e}")))?;
    }

    geo.validate()
        .map_err(|e| err_invalid(format!("parsed usda Mesh failed validation: {e}")))?;
    Ok(geo)
}

/// Parse all `def Mesh "<name>"` prims from an ASCII `#usda 1.0` document back into [`GeoTable`]s.
///
/// Preserves exact quad/n-gon topology, point coordinates, normals, UVs, display colors, custom
/// `primvars:*` across all 4 attribute classes, and `UsdGeomSubset` face groups.
pub fn read_usda_meshes(text: &str) -> Result<Vec<(String, GeoTable)>, InterchangeError> {
    let trimmed = text.trim_start();
    if !trimmed.starts_with("#usda 1.0") {
        return Err(err_invalid("expected `#usda 1.0` header"));
    }
    let mut meshes = Vec::new();
    let mut search_pos = 0usize;
    let needle = "def Mesh ";
    while let Some(rel) = text[search_pos..].find(needle) {
        let start = search_pos + rel;
        let rest = &text[start..];
        let Some((name, _)) = parse_quoted_after(rest) else {
            return Err(err_invalid("missing quoted name after `def Mesh`"));
        };
        let Some(lb) = rest.find('{') else {
            return Err(err_invalid(format!("missing `{{` for Mesh `{name}`")));
        };
        let rb = find_matching_delim(rest.as_bytes(), lb, b'{', b'}')
            .ok_or_else(|| err_invalid(format!("unterminated `{{` for Mesh `{name}`")))?;
        let geo = parse_mesh_block(&rest[lb + 1..rb])?;
        meshes.push((name, geo));
        search_pos = start + rb + 1;
    }
    Ok(meshes)
}

/// One mesh prim parsed from a `.usda` stage along with any `xformOp:transform.timeSamples`
/// inherited from its enclosing `UsdGeomXform` (or defined directly on the mesh).
#[derive(Clone, Debug, PartialEq)]
pub struct UsdAnimatedMesh {
    pub name: String,
    pub geo: GeoTable,
    /// Ordered `(frame_time_code, row_vector_matrix4d)` keyframes (empty when static).
    pub time_samples: Vec<(f64, [[f64; 4]; 4])>,
    /// Ordered `(frame_time_code, vertex_positions)` keyframes from `points.timeSamples`.
    pub points_time_samples: Vec<(f64, Vec<[f64; 3]>)>,
}

/// Parsed `.usda` stage carrying stage frame rate and all static/animated meshes.
#[derive(Clone, Debug, PartialEq)]
pub struct UsdAnimatedStage {
    pub fps: f64,
    pub meshes: Vec<UsdAnimatedMesh>,
}

fn parse_matrix4d_literal(text: &str) -> Result<[[f64; 4]; 4], InterchangeError> {
    let trimmed = text.trim();
    if !trimmed.starts_with('(') {
        return Err(err_invalid("expected `(` starting matrix4d literal"));
    }
    let end = find_matching_delim(trimmed.as_bytes(), 0, b'(', b')')
        .ok_or_else(|| err_invalid("unterminated matrix4d literal"))?;
    let rows = parse_tuple_list::<4>(&trimmed[1..end])?;
    if rows.len() != 4 {
        return Err(err_invalid(format!(
            "expected 4 rows in matrix4d literal, got {}",
            rows.len()
        )));
    }
    Ok([rows[0], rows[1], rows[2], rows[3]])
}

type Matrix4dTimeSamples = Vec<(f64, [[f64; 4]; 4])>;

fn parse_time_samples_block(block: &str) -> Result<Matrix4dTimeSamples, InterchangeError> {
    let mut out = Vec::new();
    let bytes = block.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',') {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let rest = &block[pos..];
        let Some(colon) = rest.find(':') else {
            break;
        };
        let frame_str = rest[..colon].trim();
        let frame = frame_str
            .parse::<f64>()
            .map_err(|e| err_invalid(format!("invalid timeSample frame `{frame_str}`: {e}")))?;
        let after_colon = &rest[colon + 1..];
        let Some(lp) = after_colon.find('(') else {
            return Err(err_invalid("expected matrix4d after timeSample `:`"));
        };
        let rp = find_matching_delim(after_colon.as_bytes(), lp, b'(', b')')
            .ok_or_else(|| err_invalid("unterminated matrix4d in timeSamples"))?;
        let mat = parse_matrix4d_literal(&after_colon[lp..=rp])?;
        out.push((frame, mat));
        pos += colon + 1 + rp + 1;
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(out)
}

fn extract_block_time_samples(body: &str) -> Result<Matrix4dTimeSamples, InterchangeError> {
    // Only inspect statements directly inside `body` (skipping nested `def ... { ... }` children).
    let bytes = body.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let rest = &body[pos..];
        if rest.starts_with("def ") {
            let Some(lb) = rest.find('{') else {
                break;
            };
            let rb = find_matching_delim(rest.as_bytes(), lb, b'{', b'}')
                .ok_or_else(|| err_invalid("unterminated nested block"))?;
            pos += rb + 1;
            continue;
        }
        let line_end = rest.find('\n').unwrap_or(rest.len());
        let line = &rest[..line_end];
        if line.contains("xformOp:transform.timeSamples") {
            let Some(lb) = rest.find('{') else {
                return Err(err_invalid("missing `{` for xformOp:transform.timeSamples"));
            };
            let rb = find_matching_delim(rest.as_bytes(), lb, b'{', b'}')
                .ok_or_else(|| err_invalid("unterminated xformOp:transform.timeSamples"))?;
            return parse_time_samples_block(&rest[lb + 1..rb]);
        }
        if line.contains("matrix4d xformOp:transform =")
            && let Some(eq) = line.find('=')
        {
            let mat = parse_matrix4d_literal(&line[eq + 1..])?;
            return Ok(vec![(0.0, mat)]);
        }
        pos += line_end.saturating_add(1);
    }
    Ok(Vec::new())
}

fn walk_usda_blocks(
    body: &str,
    inherited: &[(f64, [[f64; 4]; 4])],
    out: &mut Vec<UsdAnimatedMesh>,
) -> Result<(), InterchangeError> {
    let bytes = body.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let rest = &body[pos..];
        if rest.starts_with("def ") {
            let Some(lb) = rest.find('{') else {
                break;
            };
            let rb = find_matching_delim(rest.as_bytes(), lb, b'{', b'}')
                .ok_or_else(|| err_invalid("unterminated `def` block in usda"))?;
            let header = &rest[..lb];
            let inner = &rest[lb + 1..rb];
            let prim_name = parse_quoted_after(header)
                .map(|(n, _)| n)
                .unwrap_or_else(|| "prim".to_owned());

            if header.starts_with("def Mesh ") {
                let geo = parse_mesh_block(inner)?;
                let own = extract_block_time_samples(inner)?;
                let time_samples = if own.is_empty() {
                    inherited.to_vec()
                } else {
                    own
                };
                let points_time_samples = match extract_brace_field(inner, "points.timeSamples") {
                    Some(block) => parse_tuple_time_samples::<3>(block)?,
                    None => Vec::new(),
                };
                out.push(UsdAnimatedMesh {
                    name: prim_name,
                    geo,
                    time_samples,
                    points_time_samples,
                });
            } else if header.starts_with("def Xform ")
                || header.starts_with("def Scope ")
                || header.starts_with("def SkelRoot ")
            {
                let own = extract_block_time_samples(inner)?;
                let next_samples = if own.is_empty() { inherited } else { &own };
                walk_usda_blocks(inner, next_samples, out)?;
            }
            pos += rb + 1;
            continue;
        }
        let line_end = rest.find('\n').unwrap_or(rest.len());
        pos += line_end.saturating_add(1);
    }
    Ok(())
}

/// Parse an ASCII `#usda 1.0` stage preserving stage FPS and per-mesh `xformOp:transform.timeSamples`
/// (including transforms authored on parent `UsdGeomXform` prims such as RBD fracture shards).
pub fn read_usda_animated(text: &str) -> Result<UsdAnimatedStage, InterchangeError> {
    let trimmed = text.trim_start();
    if !trimmed.starts_with("#usda 1.0") {
        return Err(err_invalid("expected `#usda 1.0` header"));
    }
    let mut fps = 24.0;
    if let Some(lp) = trimmed.find('(')
        && let Some(rp) = find_matching_delim(trimmed.as_bytes(), lp, b'(', b')')
    {
        let meta = &trimmed[lp + 1..rp];
        for key in ["timeCodesPerSecond", "framesPerSecond"] {
            if let Some(pos) = meta.find(key) {
                let line_end = meta[pos..].find('\n').unwrap_or(meta.len() - pos);
                let line = &meta[pos..pos + line_end];
                if let Some(eq) = line.find('=')
                    && let Ok(v) = line[eq + 1..].trim().parse::<f64>()
                    && v.is_finite()
                    && v > 0.0
                {
                    fps = v;
                    break;
                }
            }
        }
    }
    let mut meshes = Vec::new();
    walk_usda_blocks(trimmed, &[], &mut meshes)?;
    Ok(UsdAnimatedStage { fps, meshes })
}

/// Extract all `def Volume "..."` prims (with `asset filePath = @...@` and `string fieldName`)
/// from an ASCII `#usda 1.0` stage.
pub fn read_usda_volumes(text: &str) -> Result<Vec<UsdVolume>, InterchangeError> {
    let trimmed = text.trim_start();
    if !trimmed.starts_with("#usda 1.0") {
        return Err(err_invalid("expected `#usda 1.0` header"));
    }
    let mut out = Vec::new();
    let mut search = trimmed;
    while let Some(idx) = search.find("def Volume") {
        let rest = &search[idx + "def Volume".len()..];
        let Some(q1) = rest.find('"') else {
            break;
        };
        let after_q1 = &rest[q1 + 1..];
        let Some(q2) = after_q1.find('"') else {
            break;
        };
        let name = after_q1[..q2].to_owned();
        let Some(lb) = after_q1[q2 + 1..].find('{') else {
            break;
        };
        let body_start = q2 + 1 + lb;
        let Some(rb) = find_matching_delim(after_q1.as_bytes(), body_start, b'{', b'}') else {
            return Err(err_invalid(format!("unterminated Volume `{name}`")));
        };
        let body = &after_q1[body_start + 1..rb];
        let mut file_path = String::new();
        let mut file_path_time_samples = Vec::new();
        let mut in_fp_ts = false;
        let mut grid_name = "density".to_owned();
        let mut voxel_size = 0.05;
        let mut extent = [[0.0; 3]; 2];
        if let Some(ext_inner) = extract_bracket_field(body, "extent")
            && let Ok(pts) = parse_tuple_list::<3>(ext_inner)
            && pts.len() >= 2
        {
            extent = [pts[0], pts[1]];
        }
        let transform = match extract_block_time_samples(body).unwrap_or_default() {
            v if v.len() > 1 => UsdTransform::TimeSampledMatrices(v),
            v if v.len() == 1 => UsdTransform::Matrix(v[0].1),
            _ => UsdTransform::Identity,
        };
        for line in body.lines() {
            let l = line.trim();
            if l.contains("filePath.timeSamples") {
                in_fp_ts = true;
                continue;
            }
            if in_fp_ts {
                if l.starts_with('}') {
                    in_fp_ts = false;
                } else if let Some(colon) = l.find(':')
                    && let Ok(tc) = l[..colon].trim().parse::<f64>()
                    && let Some(a1) = l[colon + 1..].find('@')
                    && let Some(a2) = l[colon + 1 + a1 + 1..].find('@')
                {
                    let p = &l[colon + 1 + a1 + 1..colon + 1 + a1 + 1 + a2];
                    file_path_time_samples.push((tc, p.to_owned()));
                    if file_path.is_empty() {
                        file_path = p.to_owned();
                    }
                }
                continue;
            }
            if l.contains("gauge:voxelSize")
                && let Some(eq) = l.find('=')
                && let Ok(vs) = l[eq + 1..].trim().parse::<f64>()
                && vs.is_finite()
                && vs > 0.0
            {
                voxel_size = vs;
            } else if l.contains("filePath")
                && let Some(a1) = l.find('@')
                && let Some(a2) = l[a1 + 1..].find('@')
            {
                file_path = l[a1 + 1..a1 + 1 + a2].to_owned();
            } else if l.contains("fieldName")
                && let Some(fq1) = l.find('"')
                && let Some(fq2) = l[fq1 + 1..].find('"')
            {
                grid_name = l[fq1 + 1..fq1 + 1 + fq2].to_owned();
            }
        }
        if !file_path.is_empty() {
            out.push(UsdVolume {
                name,
                file_path,
                file_path_time_samples,
                grid_name,
                voxel_size,
                extent,
                transform,
            });
        }
        search = &after_q1[rb + 1..];
    }
    Ok(out)
}

fn parse_quoted_string_list(inner: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = inner;
    while let Some((s, consumed)) = parse_quoted_after(rest) {
        out.push(s);
        rest = &rest[consumed..];
    }
    out
}

fn parse_matrix4d_array(inner: &str) -> Result<Vec<[[f64; 4]; 4]>, InterchangeError> {
    let mut out = Vec::new();
    let bytes = inner.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos] != b'(' {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let end = find_matching_delim(bytes, pos, b'(', b')')
            .ok_or_else(|| err_invalid("unterminated matrix4d in matrix4d[]"))?;
        out.push(parse_matrix4d_literal(&inner[pos..=end])?);
        pos = end + 1;
    }
    Ok(out)
}

type TupleTimeSamples<const N: usize> = Vec<(f64, Vec<[f64; N]>)>;

fn parse_tuple_time_samples<const N: usize>(
    block: &str,
) -> Result<TupleTimeSamples<N>, InterchangeError> {
    let mut out = Vec::new();
    let bytes = block.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',') {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let rest = &block[pos..];
        let Some(colon) = rest.find(':') else {
            break;
        };
        let frame_str = rest[..colon].trim();
        let frame = frame_str.parse::<f64>().map_err(|e| {
            err_invalid(format!(
                "invalid SkelAnimation timeSample `{frame_str}`: {e}"
            ))
        })?;
        let after_colon = &rest[colon + 1..];
        let Some(lb) = after_colon.find('[') else {
            return Err(err_invalid(
                "expected array `[...]` after SkelAnimation timeSample `:`",
            ));
        };
        let rb = find_matching_delim(after_colon.as_bytes(), lb, b'[', b']')
            .ok_or_else(|| err_invalid("unterminated array in SkelAnimation timeSamples"))?;
        let vals = parse_tuple_list::<N>(&after_colon[lb + 1..rb])?;
        out.push((frame, vals));
        pos += colon + 1 + rb + 1;
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(out)
}

fn extract_bracket_field<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let idx = body.find(key)?;
    let after = &body[idx + key.len()..];
    let eq = after.find('=')?;
    let val = &after[eq + 1..];
    let lb = val.find('[')?;
    let rb = find_matching_delim(val.as_bytes(), lb, b'[', b']')?;
    Some(&val[lb + 1..rb])
}

fn extract_brace_field<'a>(body: &'a str, key: &str) -> Option<&'a str> {
    let idx = body.find(key)?;
    let after = &body[idx + key.len()..];
    let eq = after.find('=')?;
    let val = &after[eq + 1..];
    let lb = val.find('{')?;
    let rb = find_matching_delim(val.as_bytes(), lb, b'{', b'}')?;
    Some(&val[lb + 1..rb])
}

fn parse_skeleton_block(name: String, body: &str) -> Result<UsdSkeleton, InterchangeError> {
    let joints = extract_bracket_field(body, "joints")
        .map(parse_quoted_string_list)
        .unwrap_or_default();
    let bind_transforms = extract_bracket_field(body, "bindTransforms")
        .map(parse_matrix4d_array)
        .transpose()?
        .unwrap_or_default();
    let rest_transforms = extract_bracket_field(body, "restTransforms")
        .map(parse_matrix4d_array)
        .transpose()?
        .unwrap_or_default();
    Ok(UsdSkeleton {
        name,
        joints,
        bind_transforms,
        rest_transforms,
    })
}

fn parse_skel_anim_block(name: String, body: &str) -> Result<UsdSkelAnimation, InterchangeError> {
    let joints = extract_bracket_field(body, "joints")
        .map(parse_quoted_string_list)
        .unwrap_or_default();
    let trans_samples = extract_brace_field(body, "translations.timeSamples")
        .map(parse_tuple_time_samples::<3>)
        .transpose()?
        .unwrap_or_default();
    let rot_samples = extract_brace_field(body, "rotations.timeSamples")
        .map(parse_tuple_time_samples::<4>)
        .transpose()?
        .unwrap_or_default();
    let scale_samples = extract_brace_field(body, "scales.timeSamples")
        .map(parse_tuple_time_samples::<3>)
        .transpose()?
        .unwrap_or_default();

    let n_joints = joints.len();
    let mut by_frame: BTreeMap<u64, UsdSkelAnimSample> = BTreeMap::new();
    for (t, v) in trans_samples {
        let entry = by_frame
            .entry(t.to_bits())
            .or_insert_with(|| UsdSkelAnimSample {
                time_code: t,
                translations: vec![[0.0; 3]; n_joints],
                rotations_wxyz: vec![[1.0, 0.0, 0.0, 0.0]; n_joints],
                scales: vec![[1.0, 1.0, 1.0]; n_joints],
            });
        entry.translations = v;
    }
    for (t, v) in rot_samples {
        let entry = by_frame
            .entry(t.to_bits())
            .or_insert_with(|| UsdSkelAnimSample {
                time_code: t,
                translations: vec![[0.0; 3]; n_joints],
                rotations_wxyz: vec![[1.0, 0.0, 0.0, 0.0]; n_joints],
                scales: vec![[1.0, 1.0, 1.0]; n_joints],
            });
        entry.rotations_wxyz = v;
    }
    for (t, v) in scale_samples {
        let entry = by_frame
            .entry(t.to_bits())
            .or_insert_with(|| UsdSkelAnimSample {
                time_code: t,
                translations: vec![[0.0; 3]; n_joints],
                rotations_wxyz: vec![[1.0, 0.0, 0.0, 0.0]; n_joints],
                scales: vec![[1.0, 1.0, 1.0]; n_joints],
            });
        entry.scales = v;
    }

    let mut samples: Vec<UsdSkelAnimSample> = by_frame.into_values().collect();
    samples.sort_by(|a, b| a.time_code.total_cmp(&b.time_code));
    Ok(UsdSkelAnimation {
        name,
        joints,
        samples,
    })
}

/// Extract all `def SkelRoot "..."` prims (with child `Skeleton`, optional `SkelAnimation`, and
/// bound `Mesh` prims) from an ASCII `#usda 1.0` stage.
pub fn read_usda_skel_roots(text: &str) -> Result<Vec<UsdSkelRoot>, InterchangeError> {
    let trimmed = text.trim_start();
    if !trimmed.starts_with("#usda 1.0") {
        return Err(err_invalid("expected `#usda 1.0` header"));
    }
    let mut roots = Vec::new();
    let mut search_pos = 0usize;
    let needle = "def SkelRoot ";
    while let Some(rel) = trimmed[search_pos..].find(needle) {
        let start = search_pos + rel;
        let rest = &trimmed[start..];
        let Some((root_name, _)) = parse_quoted_after(rest) else {
            return Err(err_invalid("missing quoted name after `def SkelRoot`"));
        };
        let Some(lb) = rest.find('{') else {
            return Err(err_invalid(format!(
                "missing `{{` for SkelRoot `{root_name}`"
            )));
        };
        let rb = find_matching_delim(rest.as_bytes(), lb, b'{', b'}')
            .ok_or_else(|| err_invalid(format!("unterminated SkelRoot `{root_name}`")))?;
        let body = &rest[lb + 1..rb];

        let mut skeleton: Option<UsdSkeleton> = None;
        let mut animation: Option<UsdSkelAnimation> = None;
        let mut meshes: Vec<UsdMesh> = Vec::new();

        let mut cursor = 0usize;
        while let Some(d_rel) = body[cursor..].find("def ") {
            let d_start = cursor + d_rel;
            let sub = &body[d_start..];
            let Some(slb) = sub.find('{') else {
                break;
            };
            let srb = find_matching_delim(sub.as_bytes(), slb, b'{', b'}')
                .ok_or_else(|| err_invalid("unterminated child prim in SkelRoot"))?;
            let header = &sub[..slb];
            let child_body = &sub[slb + 1..srb];
            if header.starts_with("def Skeleton ")
                && let Some((name, _)) = parse_quoted_after(header)
            {
                skeleton = Some(parse_skeleton_block(name, child_body)?);
            } else if header.starts_with("def SkelAnimation ")
                && let Some((name, _)) = parse_quoted_after(header)
            {
                animation = Some(parse_skel_anim_block(name, child_body)?);
            } else if header.starts_with("def Mesh ")
                && let Some((name, _)) = parse_quoted_after(header)
            {
                let geo = parse_mesh_block(child_body)?;
                meshes.push(UsdMesh::from_geo(name, geo));
            }
            cursor = d_start + srb + 1;
        }

        let skel = skeleton.ok_or_else(|| {
            err_invalid(format!(
                "SkelRoot `{root_name}` has no child `Skeleton` prim"
            ))
        })?;
        roots.push(UsdSkelRoot {
            name: root_name,
            transform: UsdTransform::Identity,
            skeleton: skel,
            animation,
            meshes,
        });
        search_pos = start + rb + 1;
    }
    Ok(roots)
}

#[cfg(test)]
mod skel_tests {
    use super::*;
    use gauge_geom::lie::Se3;
    use gauge_geom::skel::{JointSpec, JointType, LinkInertia, Skeleton};
    use gauge_geom::sop::seed_box;

    #[test]
    fn usda_skel_root_roundtrips_skeleton_animation_and_mesh() {
        let mut skel = Skeleton::new("ArmRig");
        skel.add_joint(JointSpec {
            name: "root".into(),
            parent: None,
            rest_local: Se3::IDENTITY,
            joint_type: JointType::Fixed,
            limits: None,
            inertia: LinkInertia::default(),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();
        skel.add_joint(JointSpec {
            name: "elbow".into(),
            parent: Some(0),
            rest_local: Se3::from_translation([0.0, 1.0, 0.0]),
            joint_type: JointType::Revolute {
                axis: [0.0, 0.0, 1.0],
            },
            limits: None,
            inertia: LinkInertia::default(),
            collider: None,
            extra_colliders: Vec::new(),
        })
        .unwrap();

        let anim = UsdSkelAnimation::from_trajectory(
            "ArmAnim",
            &skel,
            &[(0.0, vec![0.0]), (1.0, vec![0.5]), (2.0, vec![1.0])],
        );
        let mesh = UsdMesh::from_geo("ArmMesh", seed_box([0.2, 1.0, 0.2], [1, 1, 1]).unwrap());
        let mut stage = UsdStage::new("World");
        stage.fps = 24.0;
        stage.children.push(UsdPrim::SkelRoot(UsdSkelRoot {
            name: "Character".into(),
            transform: UsdTransform::Identity,
            skeleton: UsdSkeleton::from_skeleton(&skel),
            animation: Some(anim.clone()),
            meshes: vec![mesh],
        }));

        let text = write_usda(&stage);
        assert!(text.contains("def SkelRoot \"Character\""));
        assert!(text.contains("def Skeleton \"ArmRig\""));
        assert!(text.contains("def SkelAnimation \"ArmAnim\""));

        let parsed = read_usda_skel_roots(&text).unwrap();
        assert_eq!(parsed.len(), 1);
        let root = &parsed[0];
        assert_eq!(root.skeleton.joints, vec!["root", "root/elbow"]);
        assert_eq!(root.skeleton.bind_transforms.len(), 2);
        assert_eq!(root.skeleton.rest_transforms.len(), 2);
        let p_anim = root.animation.as_ref().unwrap();
        assert_eq!(p_anim.samples.len(), 3);
        assert!((p_anim.samples[2].time_code - 2.0).abs() < 1e-12);
        for k in 0..4 {
            assert!(
                (p_anim.samples[2].rotations_wxyz[1][k] - anim.samples[2].rotations_wxyz[1][k])
                    .abs()
                    < 1e-9
            );
        }
        assert_eq!(root.meshes.len(), 1);
        assert_eq!(root.meshes[0].geo.point_count(), 8);

        let rebuilt = root.skeleton.to_skeleton();
        assert_eq!(rebuilt.joints.len(), 2);
        assert_eq!(rebuilt.joints[1].parent, Some(0));
        assert!((rebuilt.joints[1].rest_local.trans[1] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn usd_mesh_and_curves_points_time_samples_round_trip() {
        let mut geo = GeoTable::new();
        geo.add_point([0.0, 0.0, 0.0]).unwrap();
        geo.add_point([1.0, 0.0, 0.0]).unwrap();
        geo.add_point([0.0, 1.0, 0.0]).unwrap();
        geo.add_polygon(&[0, 1, 2]).unwrap();
        let mut mesh = UsdMesh::from_geo("DeformingCloth", geo.clone());
        mesh.points_time_samples = vec![
            (0.0, vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            (1.0, vec![[0.0, 0.1, 0.0], [1.0, 0.2, 0.0], [0.0, 1.3, 0.0]]),
        ];

        let mut rod_geo = GeoTable::new();
        rod_geo.add_point([0.0, 0.0, 0.0]).unwrap();
        rod_geo.add_point([0.0, 1.0, 0.0]).unwrap();
        rod_geo.add_polyline(&[0, 1], false).unwrap();
        let mut curves = UsdCurves::from_geo("DeformingRod", rod_geo);
        curves.points_time_samples = vec![
            (0.0, vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            (1.0, vec![[0.0, 0.0, 0.0], [0.25, 0.95, 0.0]]),
        ];

        let mut stage = UsdStage::new("World");
        stage.fps = 60.0;
        stage.children.push(UsdPrim::Mesh(mesh));
        stage.children.push(UsdPrim::Curves(curves));

        let text = write_usda(&stage);
        assert!(text.contains("point3f[] points.timeSamples = {"));
        assert!(text.contains("def BasisCurves \"DeformingRod\""));

        let parsed = read_usda_animated(&text).unwrap();
        assert_eq!(parsed.meshes.len(), 1);
        assert_eq!(parsed.meshes[0].name, "DeformingCloth");
        assert_eq!(parsed.meshes[0].geo.point_count(), 3);
        assert_eq!(parsed.meshes[0].points_time_samples.len(), 2);
        assert!((parsed.meshes[0].points_time_samples[1].1[2][1] - 1.3).abs() < 1e-6);
    }

    #[test]
    fn usd_per_vertex_skinning_union_extent_and_volume_metadata_roundtrip() {
        let mut skel_geo = GeoTable::new();
        skel_geo.add_point([0.0, 0.0, 0.0]).unwrap();
        skel_geo.add_point([1.0, 0.0, 0.0]).unwrap();
        skel_geo.add_point([0.0, 1.0, 0.0]).unwrap();
        skel_geo.add_polygon(&[0, 1, 2]).unwrap();
        skel_geo.compute_normals().unwrap();
        skel_geo
            .set_point_attr("joint_index", AttrColumn::Int(vec![0, 1, 1]))
            .unwrap();
        let mut def_mesh = UsdMesh::from_geo("Deforming", skel_geo.clone());
        def_mesh.points_time_samples = vec![
            (0.0, vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            (1.0, vec![[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 3.0, 0.0]]),
        ];
        let skel = UsdSkeleton {
            name: "Rig".into(),
            joints: vec!["root".into(), "root/tip".into()],
            bind_transforms: vec![UsdTransform::matrix_from_se3([0.0; 3], [0.0, 0.0, 0.0, 1.0]); 2],
            rest_transforms: vec![UsdTransform::matrix_from_se3([0.0; 3], [0.0, 0.0, 0.0, 1.0]); 2],
        };
        let mut stage = UsdStage::new("World");
        stage.children.push(UsdPrim::SkelRoot(UsdSkelRoot {
            name: "Bot".into(),
            transform: UsdTransform::Identity,
            skeleton: skel,
            animation: None,
            meshes: vec![UsdMesh::from_geo("BotMesh", skel_geo)],
        }));
        stage.children.push(UsdPrim::Mesh(def_mesh));
        stage.children.push(UsdPrim::Volume(UsdVolume {
            name: "Smoke".into(),
            file_path: "smoke.gvdb".into(),
            file_path_time_samples: vec![(0.0, "smoke_0000.gvdb".into())],
            grid_name: "density".into(),
            voxel_size: 0.125,
            extent: [[-1.0, 0.0, -2.0], [1.0, 3.0, 2.0]],
            transform: UsdTransform::Matrix(UsdTransform::matrix_from_se3(
                [1.5, 2.0, -0.5],
                [0.0, 0.0, 0.0, 1.0],
            )),
        }));
        let usda = write_usda(&stage);
        assert!(usda.contains("int[] primvars:skel:jointIndices = [0, 1, 1]"));
        assert!(usda.contains("float[] primvars:skel:jointWeights = [1.0, 1.0, 1.0]"));
        assert!(usda.contains("interpolation = \"vertex\""));
        let def_block = usda.split("def Mesh \"Deforming\"").nth(1).unwrap();
        let def_body = def_block.split("def Volume").next().unwrap();
        assert!(
            def_body.contains("(2.5, 3.0, 0.0)"),
            "expected union extent: {def_body}"
        );
        assert!(
            !def_body.contains("normal3f[] normals"),
            "deforming mesh must omit frozen normals"
        );

        let vols = read_usda_volumes(&usda).unwrap();
        assert_eq!(vols.len(), 1);
        assert!((vols[0].voxel_size - 0.125).abs() < 1e-12);
        assert_eq!(vols[0].extent, [[-1.0, 0.0, -2.0], [1.0, 3.0, 2.0]]);
        match &vols[0].transform {
            UsdTransform::Matrix(m) => {
                assert!((m[3][0] - 1.5).abs() < 1e-9 && (m[3][1] - 2.0).abs() < 1e-9);
            }
            other => panic!("expected Matrix transform on volume, got {other:?}"),
        }
    }
}
