//! Houdini-style 4-class attribute geometry (`GeoTable`) over a 2D polygonal/polyline cell complex.
//!
//! Models procedural 3D geometry as a cellular complex $\mathcal{K} = (V_0, E_1, F_2)$ carrying
//! arbitrary typed attribute columns at four topological levels:
//! - **Detail**: global scalar/vector metadata on the whole geometry.
//! - **Point**: shared 3D positions (`P`) and per-point attributes (`N`, `v`, `Cd`, `pscale`,
//!   `orient`, `curvature`, `id`, ...).
//! - **Vertex**: face-corner slots (each pointing into `Points`), supporting hard normal creases
//!   and UV seams without tearing shared point topology.
//! - **Primitive**: polygons (triangles, quads, n-gons) or open/closed polylines stored in CSR
//!   offset layout with per-primitive attributes (`piece`, `mat_id`, `rest_area`, ...).
//!
//! All attribute maps and group maps use [`BTreeMap`] for deterministic iteration and canonical
//! structural hashing.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::bvh::try_unit3;
use crate::dec::{CotangentOperator, DecError};

/// Topological level on which an attribute or group lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttrClass {
    Detail,
    Prim,
    Point,
    Vertex,
}

/// Scalar/vector storage type of an attribute column.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttrType {
    Float,
    Vec2,
    Vec3,
    Vec4,
    Int,
}

/// Single typed attribute value (used for Detail attributes and element queries).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum AttrValue {
    Float(f64),
    Vec2([f64; 2]),
    Vec3([f64; 3]),
    Vec4([f64; 4]),
    Int(i64),
}

impl AttrValue {
    #[inline]
    pub const fn attr_type(self) -> AttrType {
        match self {
            Self::Float(_) => AttrType::Float,
            Self::Vec2(_) => AttrType::Vec2,
            Self::Vec3(_) => AttrType::Vec3,
            Self::Vec4(_) => AttrType::Vec4,
            Self::Int(_) => AttrType::Int,
        }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        match self {
            Self::Float(v) => v.is_finite(),
            Self::Vec2(v) => v[0].is_finite() && v[1].is_finite(),
            Self::Vec3(v) => v[0].is_finite() && v[1].is_finite() && v[2].is_finite(),
            Self::Vec4(v) => {
                v[0].is_finite() && v[1].is_finite() && v[2].is_finite() && v[3].is_finite()
            }
            Self::Int(_) => true,
        }
    }

    #[inline]
    pub const fn default_for(kind: AttrType) -> Self {
        match kind {
            AttrType::Float => Self::Float(0.0),
            AttrType::Vec2 => Self::Vec2([0.0; 2]),
            AttrType::Vec3 => Self::Vec3([0.0; 3]),
            AttrType::Vec4 => Self::Vec4([0.0; 4]),
            AttrType::Int => Self::Int(0),
        }
    }
}

/// Homogeneous typed attribute column attached to `Points`, `Vertices`, or `Primitives`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "values", rename_all = "snake_case")]
pub enum AttrColumn {
    Float(Vec<f64>),
    Vec2(Vec<[f64; 2]>),
    Vec3(Vec<[f64; 3]>),
    Vec4(Vec<[f64; 4]>),
    Int(Vec<i64>),
}

impl AttrColumn {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Vec2(v) => v.len(),
            Self::Vec3(v) => v.len(),
            Self::Vec4(v) => v.len(),
            Self::Int(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub const fn attr_type(&self) -> AttrType {
        match self {
            Self::Float(_) => AttrType::Float,
            Self::Vec2(_) => AttrType::Vec2,
            Self::Vec3(_) => AttrType::Vec3,
            Self::Vec4(_) => AttrType::Vec4,
            Self::Int(_) => AttrType::Int,
        }
    }

    pub fn new_default(kind: AttrType, len: usize) -> Self {
        match kind {
            AttrType::Float => Self::Float(vec![0.0; len]),
            AttrType::Vec2 => Self::Vec2(vec![[0.0; 2]; len]),
            AttrType::Vec3 => Self::Vec3(vec![[0.0; 3]; len]),
            AttrType::Vec4 => Self::Vec4(vec![[0.0; 4]; len]),
            AttrType::Int => Self::Int(vec![0; len]),
        }
    }

    pub fn get(&self, idx: usize) -> Option<AttrValue> {
        match self {
            Self::Float(v) => v.get(idx).copied().map(AttrValue::Float),
            Self::Vec2(v) => v.get(idx).copied().map(AttrValue::Vec2),
            Self::Vec3(v) => v.get(idx).copied().map(AttrValue::Vec3),
            Self::Vec4(v) => v.get(idx).copied().map(AttrValue::Vec4),
            Self::Int(v) => v.get(idx).copied().map(AttrValue::Int),
        }
    }

    pub fn push_default(&mut self) {
        match self {
            Self::Float(v) => v.push(0.0),
            Self::Vec2(v) => v.push([0.0; 2]),
            Self::Vec3(v) => v.push([0.0; 3]),
            Self::Vec4(v) => v.push([0.0; 4]),
            Self::Int(v) => v.push(0),
        }
    }

    pub fn push_value(&mut self, value: AttrValue) -> Result<(), GeoError> {
        match (self, value) {
            (Self::Float(v), AttrValue::Float(x)) => v.push(x),
            (Self::Vec2(v), AttrValue::Vec2(x)) => v.push(x),
            (Self::Vec3(v), AttrValue::Vec3(x)) => v.push(x),
            (Self::Vec4(v), AttrValue::Vec4(x)) => v.push(x),
            (Self::Int(v), AttrValue::Int(x)) => v.push(x),
            (col, val) => {
                return Err(GeoError::AttributeTypeMismatch {
                    name: String::new(),
                    expected: col.attr_type(),
                    actual: val.attr_type(),
                });
            }
        }
        Ok(())
    }

    pub fn push_repeated_default(&mut self, count: usize) {
        match self {
            Self::Float(v) => v.resize(v.len().saturating_add(count), 0.0),
            Self::Vec2(v) => v.resize(v.len().saturating_add(count), [0.0; 2]),
            Self::Vec3(v) => v.resize(v.len().saturating_add(count), [0.0; 3]),
            Self::Vec4(v) => v.resize(v.len().saturating_add(count), [0.0; 4]),
            Self::Int(v) => v.resize(v.len().saturating_add(count), 0),
        }
    }

    pub fn extend_from(&mut self, other: &Self) -> Result<(), GeoError> {
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => a.extend_from_slice(b),
            (Self::Vec2(a), Self::Vec2(b)) => a.extend_from_slice(b),
            (Self::Vec3(a), Self::Vec3(b)) => a.extend_from_slice(b),
            (Self::Vec4(a), Self::Vec4(b)) => a.extend_from_slice(b),
            (Self::Int(a), Self::Int(b)) => a.extend_from_slice(b),
            (a, b) => {
                return Err(GeoError::AttributeTypeMismatch {
                    name: String::new(),
                    expected: a.attr_type(),
                    actual: b.attr_type(),
                });
            }
        }
        Ok(())
    }

    /// Gather elements by index list.
    pub fn gather(&self, indices: &[usize]) -> Result<Self, GeoError> {
        let len = self.len();
        match self {
            Self::Float(v) => {
                let mut out = Vec::with_capacity(indices.len());
                for &i in indices {
                    let Some(&val) = v.get(i) else {
                        return Err(GeoError::OutOfBounds {
                            what: "attribute gather",
                            index: i,
                            len,
                        });
                    };
                    out.push(val);
                }
                Ok(Self::Float(out))
            }
            Self::Vec2(v) => {
                let mut out = Vec::with_capacity(indices.len());
                for &i in indices {
                    let Some(&val) = v.get(i) else {
                        return Err(GeoError::OutOfBounds {
                            what: "attribute gather",
                            index: i,
                            len,
                        });
                    };
                    out.push(val);
                }
                Ok(Self::Vec2(out))
            }
            Self::Vec3(v) => {
                let mut out = Vec::with_capacity(indices.len());
                for &i in indices {
                    let Some(&val) = v.get(i) else {
                        return Err(GeoError::OutOfBounds {
                            what: "attribute gather",
                            index: i,
                            len,
                        });
                    };
                    out.push(val);
                }
                Ok(Self::Vec3(out))
            }
            Self::Vec4(v) => {
                let mut out = Vec::with_capacity(indices.len());
                for &i in indices {
                    let Some(&val) = v.get(i) else {
                        return Err(GeoError::OutOfBounds {
                            what: "attribute gather",
                            index: i,
                            len,
                        });
                    };
                    out.push(val);
                }
                Ok(Self::Vec4(out))
            }
            Self::Int(v) => {
                let mut out = Vec::with_capacity(indices.len());
                for &i in indices {
                    let Some(&val) = v.get(i) else {
                        return Err(GeoError::OutOfBounds {
                            what: "attribute gather",
                            index: i,
                            len,
                        });
                    };
                    out.push(val);
                }
                Ok(Self::Int(out))
            }
        }
    }

    pub fn all_finite(&self) -> bool {
        match self {
            Self::Float(v) => v.iter().all(|x| x.is_finite()),
            Self::Vec2(v) => v.iter().all(|x| x[0].is_finite() && x[1].is_finite()),
            Self::Vec3(v) => v
                .iter()
                .all(|x| x[0].is_finite() && x[1].is_finite() && x[2].is_finite()),
            Self::Vec4(v) => v.iter().all(|x| {
                x[0].is_finite() && x[1].is_finite() && x[2].is_finite() && x[3].is_finite()
            }),
            Self::Int(_) => true,
        }
    }

    /// Weighted convex combination of elements in this column (falls back to first element for `Int`).
    pub fn weighted_average(&self, pairs: &[(usize, f64)]) -> Option<AttrValue> {
        if pairs.is_empty() {
            return None;
        }
        let w_sum: f64 = pairs.iter().map(|(_, w)| *w).sum();
        let inv = if w_sum.abs() > 1e-15 {
            1.0 / w_sum
        } else {
            1.0 / (pairs.len() as f64)
        };
        let uniform = w_sum.abs() <= 1e-15;
        match self {
            Self::Float(v) => {
                let mut acc = 0.0;
                for &(i, w) in pairs {
                    acc += *v.get(i)? * if uniform { inv } else { w * inv };
                }
                Some(AttrValue::Float(acc))
            }
            Self::Vec2(v) => {
                let mut acc = [0.0; 2];
                for &(i, w) in pairs {
                    let x = *v.get(i)?;
                    let k = if uniform { inv } else { w * inv };
                    acc[0] += x[0] * k;
                    acc[1] += x[1] * k;
                }
                Some(AttrValue::Vec2(acc))
            }
            Self::Vec3(v) => {
                let mut acc = [0.0; 3];
                for &(i, w) in pairs {
                    let x = *v.get(i)?;
                    let k = if uniform { inv } else { w * inv };
                    acc[0] += x[0] * k;
                    acc[1] += x[1] * k;
                    acc[2] += x[2] * k;
                }
                Some(AttrValue::Vec3(acc))
            }
            Self::Vec4(v) => {
                let mut acc = [0.0; 4];
                for &(i, w) in pairs {
                    let x = *v.get(i)?;
                    let k = if uniform { inv } else { w * inv };
                    for c in 0..4 {
                        acc[c] += x[c] * k;
                    }
                }
                Some(AttrValue::Vec4(acc))
            }
            Self::Int(v) => {
                let best = pairs
                    .iter()
                    .copied()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(i, _)| i)?;
                v.get(best).copied().map(AttrValue::Int)
            }
        }
    }
}

/// Topological type of one primitive in [`GeoTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PrimKind {
    /// Filled planar/curved polygon with $\ge 3$ vertices (CCW outward winding).
    Polygon,
    /// 1D curve (polyline) with $\ge 2$ vertices, optionally closed into a loop.
    Polyline { closed: bool },
}

/// Errors produced by [`GeoTable`], [`crate::vdb::SparseSdf`], and [`crate::sop`] operations.
#[derive(Clone, Debug, PartialEq)]
pub enum GeoError {
    OutOfBounds {
        what: &'static str,
        index: usize,
        len: usize,
    },
    AttributeLengthMismatch {
        class: AttrClass,
        name: String,
        expected: usize,
        actual: usize,
    },
    AttributeTypeMismatch {
        name: String,
        expected: AttrType,
        actual: AttrType,
    },
    NonFiniteCoordinate {
        what: &'static str,
        index: usize,
    },
    EmptyGeometry {
        op: &'static str,
    },
    InvalidParameter {
        op: &'static str,
        reason: String,
    },
    Dec(DecError),
}

impl fmt::Display for GeoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfBounds { what, index, len } => {
                write!(f, "{what}: index {index} out of bounds for length {len}")
            }
            Self::AttributeLengthMismatch {
                class,
                name,
                expected,
                actual,
            } => write!(
                f,
                "{class:?} attribute `{name}` length {actual} does not match expected {expected}"
            ),
            Self::AttributeTypeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "attribute `{name}` type mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::NonFiniteCoordinate { what, index } => {
                write!(f, "{what} at index {index} contains non-finite values")
            }
            Self::EmptyGeometry { op } => write!(f, "{op}: input geometry is empty"),
            Self::InvalidParameter { op, reason } => write!(f, "{op}: {reason}"),
            Self::Dec(err) => write!(f, "DEC operator error: {err}"),
        }
    }
}

impl std::error::Error for GeoError {}

impl From<DecError> for GeoError {
    fn from(value: DecError) -> Self {
        Self::Dec(value)
    }
}

/// Topological manifold health diagnostics for a [`GeoTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifoldReport {
    pub point_count: usize,
    pub edge_count: usize,
    pub face_count: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub inconsistent_winding_edges: usize,
    pub euler_characteristic: i64,
    pub watertight: bool,
}

/// Triangulated GPU/glTF-ready mesh extracted from a [`GeoTable`].
#[derive(Clone, Debug, PartialEq)]
pub struct IndexedTriangles {
    pub positions: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub uvs: Vec<[f64; 2]>,
    pub colors: Option<Vec<[f64; 3]>>,
    pub indices: Vec<u32>,
    /// Source primitive index in the originating [`GeoTable`] for each emitted triangle.
    pub prim_of_tri: Vec<u32>,
}

/// Houdini-style 4-class attribute geometry table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeoTable {
    /// Canonical 3D point positions (`@P`).
    pub positions: Vec<[f64; 3]>,
    /// Face/curve corners; each entry is a point index in `0..positions.len()`.
    pub vertices: Vec<u32>,
    /// CSR offsets into `vertices` (`prim_offsets.len() == prim_kinds.len() + 1`).
    pub prim_offsets: Vec<u32>,
    /// Kind of each primitive (`Polygon` or `Polyline`).
    pub prim_kinds: Vec<PrimKind>,
    pub point_attrs: BTreeMap<String, AttrColumn>,
    pub vertex_attrs: BTreeMap<String, AttrColumn>,
    pub prim_attrs: BTreeMap<String, AttrColumn>,
    pub detail_attrs: BTreeMap<String, AttrValue>,
    pub point_groups: BTreeMap<String, Vec<bool>>,
    pub prim_groups: BTreeMap<String, Vec<bool>>,
}

impl Default for GeoTable {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn finite3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl GeoTable {
    /// Create an empty geometry table.
    pub fn new() -> Self {
        Self {
            positions: Vec::new(),
            vertices: Vec::new(),
            prim_offsets: vec![0],
            prim_kinds: Vec::new(),
            point_attrs: BTreeMap::new(),
            vertex_attrs: BTreeMap::new(),
            prim_attrs: BTreeMap::new(),
            detail_attrs: BTreeMap::new(),
            point_groups: BTreeMap::new(),
            prim_groups: BTreeMap::new(),
        }
    }

    #[inline]
    pub fn point_count(&self) -> usize {
        self.positions.len()
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[inline]
    pub fn prim_count(&self) -> usize {
        self.prim_kinds.len()
    }

    pub fn polygon_count(&self) -> usize {
        self.prim_kinds
            .iter()
            .filter(|k| matches!(k, PrimKind::Polygon))
            .count()
    }

    pub fn polyline_count(&self) -> usize {
        self.prim_kinds
            .iter()
            .filter(|k| matches!(k, PrimKind::Polyline { .. }))
            .count()
    }

    /// Append one 3D point and extend all existing point attributes/groups with default values.
    pub fn add_point(&mut self, pos: [f64; 3]) -> Result<u32, GeoError> {
        if !finite3(pos) {
            return Err(GeoError::NonFiniteCoordinate {
                what: "point position",
                index: self.positions.len(),
            });
        }
        let idx = u32::try_from(self.positions.len()).map_err(|_| GeoError::InvalidParameter {
            op: "add_point",
            reason: "point count exceeds u32::MAX".to_owned(),
        })?;
        self.positions.push(pos);
        for col in self.point_attrs.values_mut() {
            col.push_default();
        }
        for grp in self.point_groups.values_mut() {
            grp.push(false);
        }
        Ok(idx)
    }

    /// Append one polygon primitive referencing existing point indices (`len >= 3`).
    pub fn add_polygon(&mut self, pts: &[u32]) -> Result<u32, GeoError> {
        if pts.len() < 3 {
            return Err(GeoError::InvalidParameter {
                op: "add_polygon",
                reason: format!("polygon requires at least 3 vertices, got {}", pts.len()),
            });
        }
        self.add_prim_raw(pts, PrimKind::Polygon)
    }

    /// Append one polyline primitive referencing existing point indices (`len >= 2`).
    pub fn add_polyline(&mut self, pts: &[u32], closed: bool) -> Result<u32, GeoError> {
        if pts.len() < 2 {
            return Err(GeoError::InvalidParameter {
                op: "add_polyline",
                reason: format!("polyline requires at least 2 vertices, got {}", pts.len()),
            });
        }
        self.add_prim_raw(pts, PrimKind::Polyline { closed })
    }

    fn add_prim_raw(&mut self, pts: &[u32], kind: PrimKind) -> Result<u32, GeoError> {
        let pcount = self.positions.len();
        for &p in pts {
            if (p as usize) >= pcount {
                return Err(GeoError::OutOfBounds {
                    what: "primitive point index",
                    index: p as usize,
                    len: pcount,
                });
            }
        }
        let next_off =
            u32::try_from(self.vertices.len().saturating_add(pts.len())).map_err(|_| {
                GeoError::InvalidParameter {
                    op: "add_prim",
                    reason: "vertex count exceeds u32::MAX".to_owned(),
                }
            })?;
        let prim_idx =
            u32::try_from(self.prim_kinds.len()).map_err(|_| GeoError::InvalidParameter {
                op: "add_prim",
                reason: "primitive count exceeds u32::MAX".to_owned(),
            })?;
        self.vertices.extend_from_slice(pts);
        self.prim_offsets.push(next_off);
        self.prim_kinds.push(kind);
        for col in self.vertex_attrs.values_mut() {
            col.push_repeated_default(pts.len());
        }
        for col in self.prim_attrs.values_mut() {
            col.push_default();
        }
        for grp in self.prim_groups.values_mut() {
            grp.push(false);
        }
        Ok(prim_idx)
    }

    /// Vertex slice (point indices) belonging to primitive `prim`.
    pub fn prim_points(&self, prim: usize) -> Option<&[u32]> {
        let start = *self.prim_offsets.get(prim)? as usize;
        let end = *self.prim_offsets.get(prim + 1)? as usize;
        self.vertices.get(start..end)
    }

    /// Range of vertex-table indices belonging to primitive `prim`.
    pub fn prim_vertex_range(&self, prim: usize) -> Option<std::ops::Range<usize>> {
        let start = *self.prim_offsets.get(prim)? as usize;
        let end = *self.prim_offsets.get(prim + 1)? as usize;
        (start <= end && end <= self.vertices.len()).then_some(start..end)
    }

    pub fn set_point_attr(
        &mut self,
        name: impl Into<String>,
        col: AttrColumn,
    ) -> Result<(), GeoError> {
        let name = name.into();
        if col.len() != self.point_count() {
            return Err(GeoError::AttributeLengthMismatch {
                class: AttrClass::Point,
                name,
                expected: self.point_count(),
                actual: col.len(),
            });
        }
        if !col.all_finite() {
            return Err(GeoError::NonFiniteCoordinate {
                what: "point attribute",
                index: 0,
            });
        }
        self.point_attrs.insert(name, col);
        Ok(())
    }

    pub fn set_vertex_attr(
        &mut self,
        name: impl Into<String>,
        col: AttrColumn,
    ) -> Result<(), GeoError> {
        let name = name.into();
        if col.len() != self.vertex_count() {
            return Err(GeoError::AttributeLengthMismatch {
                class: AttrClass::Vertex,
                name,
                expected: self.vertex_count(),
                actual: col.len(),
            });
        }
        if !col.all_finite() {
            return Err(GeoError::NonFiniteCoordinate {
                what: "vertex attribute",
                index: 0,
            });
        }
        self.vertex_attrs.insert(name, col);
        Ok(())
    }

    pub fn set_prim_attr(
        &mut self,
        name: impl Into<String>,
        col: AttrColumn,
    ) -> Result<(), GeoError> {
        let name = name.into();
        if col.len() != self.prim_count() {
            return Err(GeoError::AttributeLengthMismatch {
                class: AttrClass::Prim,
                name,
                expected: self.prim_count(),
                actual: col.len(),
            });
        }
        if !col.all_finite() {
            return Err(GeoError::NonFiniteCoordinate {
                what: "primitive attribute",
                index: 0,
            });
        }
        self.prim_attrs.insert(name, col);
        Ok(())
    }

    pub fn set_detail_attr(
        &mut self,
        name: impl Into<String>,
        val: AttrValue,
    ) -> Result<(), GeoError> {
        if !val.is_finite() {
            return Err(GeoError::NonFiniteCoordinate {
                what: "detail attribute",
                index: 0,
            });
        }
        self.detail_attrs.insert(name.into(), val);
        Ok(())
    }

    pub fn set_point_group(
        &mut self,
        name: impl Into<String>,
        mask: Vec<bool>,
    ) -> Result<(), GeoError> {
        let name = name.into();
        if mask.len() != self.point_count() {
            return Err(GeoError::AttributeLengthMismatch {
                class: AttrClass::Point,
                name,
                expected: self.point_count(),
                actual: mask.len(),
            });
        }
        self.point_groups.insert(name, mask);
        Ok(())
    }

    pub fn set_prim_group(
        &mut self,
        name: impl Into<String>,
        mask: Vec<bool>,
    ) -> Result<(), GeoError> {
        let name = name.into();
        if mask.len() != self.prim_count() {
            return Err(GeoError::AttributeLengthMismatch {
                class: AttrClass::Prim,
                name,
                expected: self.prim_count(),
                actual: mask.len(),
            });
        }
        self.prim_groups.insert(name, mask);
        Ok(())
    }

    /// Validate all structural, index, length, and finiteness invariants of this geometry table.
    pub fn validate(&self) -> Result<(), GeoError> {
        for (i, &p) in self.positions.iter().enumerate() {
            if !finite3(p) {
                return Err(GeoError::NonFiniteCoordinate {
                    what: "point position",
                    index: i,
                });
            }
        }
        if self.prim_offsets.len() != self.prim_kinds.len() + 1 {
            return Err(GeoError::InvalidParameter {
                op: "validate",
                reason: format!(
                    "prim_offsets length {} must be prim_kinds length + 1 ({})",
                    self.prim_offsets.len(),
                    self.prim_kinds.len() + 1
                ),
            });
        }
        if self.prim_offsets.first().copied() != Some(0)
            || self.prim_offsets.last().copied() != Some(self.vertices.len() as u32)
        {
            return Err(GeoError::InvalidParameter {
                op: "validate",
                reason: "prim_offsets endpoints do not span vertices".to_owned(),
            });
        }
        for (pi, kind) in self.prim_kinds.iter().enumerate() {
            let s = self.prim_offsets[pi] as usize;
            let e = self.prim_offsets[pi + 1] as usize;
            if e < s {
                return Err(GeoError::InvalidParameter {
                    op: "validate",
                    reason: format!("prim {pi} has decreasing offset range {s}..{e}"),
                });
            }
            let min_len = match kind {
                PrimKind::Polygon => 3,
                PrimKind::Polyline { .. } => 2,
            };
            if e - s < min_len {
                return Err(GeoError::InvalidParameter {
                    op: "validate",
                    reason: format!("prim {pi} has {} vertices, need >= {min_len}", e - s),
                });
            }
        }
        for (vi, &p) in self.vertices.iter().enumerate() {
            if (p as usize) >= self.positions.len() {
                return Err(GeoError::OutOfBounds {
                    what: "vertex point index",
                    index: vi,
                    len: self.positions.len(),
                });
            }
        }
        for (name, col) in &self.point_attrs {
            if col.len() != self.point_count() {
                return Err(GeoError::AttributeLengthMismatch {
                    class: AttrClass::Point,
                    name: name.clone(),
                    expected: self.point_count(),
                    actual: col.len(),
                });
            }
            if !col.all_finite() {
                return Err(GeoError::NonFiniteCoordinate {
                    what: "point attribute",
                    index: 0,
                });
            }
        }
        for (name, col) in &self.vertex_attrs {
            if col.len() != self.vertex_count() {
                return Err(GeoError::AttributeLengthMismatch {
                    class: AttrClass::Vertex,
                    name: name.clone(),
                    expected: self.vertex_count(),
                    actual: col.len(),
                });
            }
            if !col.all_finite() {
                return Err(GeoError::NonFiniteCoordinate {
                    what: "vertex attribute",
                    index: 0,
                });
            }
        }
        for (name, col) in &self.prim_attrs {
            if col.len() != self.prim_count() {
                return Err(GeoError::AttributeLengthMismatch {
                    class: AttrClass::Prim,
                    name: name.clone(),
                    expected: self.prim_count(),
                    actual: col.len(),
                });
            }
            if !col.all_finite() {
                return Err(GeoError::NonFiniteCoordinate {
                    what: "primitive attribute",
                    index: 0,
                });
            }
        }
        for (name, grp) in &self.point_groups {
            if grp.len() != self.point_count() {
                return Err(GeoError::AttributeLengthMismatch {
                    class: AttrClass::Point,
                    name: name.clone(),
                    expected: self.point_count(),
                    actual: grp.len(),
                });
            }
        }
        for (name, grp) in &self.prim_groups {
            if grp.len() != self.prim_count() {
                return Err(GeoError::AttributeLengthMismatch {
                    class: AttrClass::Prim,
                    name: name.clone(),
                    expected: self.prim_count(),
                    actual: grp.len(),
                });
            }
        }
        Ok(())
    }

    /// Axis-aligned bounding box `[min, max]` of all points, or `None` when empty.
    pub fn bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        let first = *self.positions.first()?;
        let mut lo = first;
        let mut hi = first;
        for &p in &self.positions[1..] {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        Some((lo, hi))
    }

    /// Compute polygon face normal (unnormalized area-doubled vector via Newell's method).
    pub fn polygon_newell_normal(&self, prim: usize) -> Option<[f64; 3]> {
        if !matches!(self.prim_kinds.get(prim), Some(PrimKind::Polygon)) {
            return None;
        }
        let pts = self.prim_points(prim)?;
        let n = pts.len();
        let mut acc = [0.0; 3];
        for i in 0..n {
            let a = *self.positions.get(pts[i] as usize)?;
            let b = *self.positions.get(pts[(i + 1) % n] as usize)?;
            acc[0] += (a[1] - b[1]) * (a[2] + b[2]);
            acc[1] += (a[2] - b[2]) * (a[0] + b[0]);
            acc[2] += (a[0] - b[0]) * (a[1] + b[1]);
        }
        Some(acc)
    }

    /// Compute polygon centroid as arithmetic mean of its corner points.
    pub fn prim_centroid(&self, prim: usize) -> Option<[f64; 3]> {
        let pts = self.prim_points(prim)?;
        if pts.is_empty() {
            return None;
        }
        let mut sum = [0.0; 3];
        for &pi in pts {
            let p = *self.positions.get(pi as usize)?;
            sum = add3(sum, p);
        }
        let inv = 1.0 / (pts.len() as f64);
        Some([sum[0] * inv, sum[1] * inv, sum[2] * inv])
    }

    /// Compute area-weighted smooth point normals and write them to point attribute `"N"`.
    pub fn compute_normals(&mut self) -> Result<(), GeoError> {
        let mut acc = vec![[0.0; 3]; self.point_count()];
        for pi in 0..self.prim_count() {
            let Some(face_n) = self.polygon_newell_normal(pi) else {
                continue;
            };
            if let Some(pts) = self.prim_points(pi) {
                for &pt in pts {
                    if let Some(slot) = acc.get_mut(pt as usize) {
                        *slot = add3(*slot, face_n);
                    }
                }
            }
        }
        let normals: Vec<[f64; 3]> = acc
            .into_iter()
            .map(|n| try_unit3(n).unwrap_or([0.0, 1.0, 0.0]))
            .collect();
        self.set_point_attr("N", AttrColumn::Vec3(normals))
    }

    /// Compute discrete mean curvature $H_i$ at every point via [`CotangentOperator`] and store it
    /// in the scalar point attribute `"curvature"`.
    pub fn compute_dec_curvature(&mut self) -> Result<(), GeoError> {
        self.validate()?;
        let tris = self.triangulate_point_indices();
        if tris.is_empty() {
            return self.set_point_attr(
                "curvature",
                AttrColumn::Float(vec![0.0; self.point_count()]),
            );
        }
        let op = CotangentOperator::build(&self.positions, &tris)?;
        let mut out_n = vec![[0.0; 3]; self.point_count()];
        for &[a, b, c] in &tris {
            let pa = self.positions[a as usize];
            let pb = self.positions[b as usize];
            let pc = self.positions[c as usize];
            let fnv = cross3(sub3(pb, pa), sub3(pc, pa));
            out_n[a as usize] = add3(out_n[a as usize], fnv);
            out_n[b as usize] = add3(out_n[b as usize], fnv);
            out_n[c as usize] = add3(out_n[c as usize], fnv);
        }
        let unit_n: Vec<[f64; 3]> = out_n
            .into_iter()
            .map(|n| try_unit3(n).unwrap_or([0.0, 1.0, 0.0]))
            .collect();
        let curv = op.signed_mean_curvature(&self.positions, &unit_n)?;
        self.set_point_attr("curvature", AttrColumn::Float(curv))
    }

    /// Triangulate all polygon primitives directly in point-index space (no seam splitting).
    pub fn triangulate_point_indices(&self) -> Vec<[u32; 3]> {
        let mut out = Vec::new();
        for pi in 0..self.prim_count() {
            if !matches!(self.prim_kinds.get(pi), Some(PrimKind::Polygon)) {
                continue;
            }
            let Some(pts) = self.prim_points(pi) else {
                continue;
            };
            for tri in triangulate_polygon_local(pts, &self.positions) {
                out.push([pts[tri[0]], pts[tri[1]], pts[tri[2]]]);
            }
        }
        out
    }

    /// Inspect topological manifoldness, winding consistency, and Euler characteristic $\chi = V - E + F$.
    pub fn manifold_report(&self) -> ManifoldReport {
        let mut undirected: HashMap<(u32, u32), usize> = HashMap::new();
        let mut directed: HashMap<(u32, u32), usize> = HashMap::new();
        let mut used_points: HashMap<u32, ()> = HashMap::new();
        let mut face_count = 0usize;

        for pi in 0..self.prim_count() {
            if !matches!(self.prim_kinds.get(pi), Some(PrimKind::Polygon)) {
                continue;
            }
            let Some(pts) = self.prim_points(pi) else {
                continue;
            };
            face_count += 1;
            let n = pts.len();
            for i in 0..n {
                let a = pts[i];
                let b = pts[(i + 1) % n];
                used_points.insert(a, ());
                let key = if a < b { (a, b) } else { (b, a) };
                *undirected.entry(key).or_insert(0) += 1;
                *directed.entry((a, b)).or_insert(0) += 1;
            }
        }

        let mut boundary_edges = 0usize;
        let mut non_manifold_edges = 0usize;
        let mut inconsistent_winding_edges = 0usize;
        for (&(a, b), &count) in &undirected {
            if count == 1 {
                boundary_edges += 1;
            } else if count > 2 {
                non_manifold_edges += 1;
            } else if count == 2 {
                let fwd = directed.get(&(a, b)).copied().unwrap_or(0);
                let rev = directed.get(&(b, a)).copied().unwrap_or(0);
                if !(fwd == 1 && rev == 1) {
                    inconsistent_winding_edges += 1;
                }
            }
        }

        let v = used_points.len() as i64;
        let e = undirected.len() as i64;
        let f = face_count as i64;
        let watertight = face_count > 0
            && boundary_edges == 0
            && non_manifold_edges == 0
            && inconsistent_winding_edges == 0;

        ManifoldReport {
            point_count: used_points.len(),
            edge_count: undirected.len(),
            face_count,
            boundary_edges,
            non_manifold_edges,
            inconsistent_winding_edges,
            euler_characteristic: v - e + f,
            watertight,
        }
    }

    /// Weld coincident points within tolerance `eps` (`eps >= 0`) while preserving vertex attributes
    /// and polygon/polyline topology.
    pub fn weld_points(&self, eps: f64) -> Result<Self, GeoError> {
        self.validate()?;
        if !eps.is_finite() || eps < 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "weld_points",
                reason: format!("tolerance must be finite and >= 0, got {eps}"),
            });
        }
        let scale = if eps > 0.0 { 1.0 / eps } else { 0.0 };
        let mut grid: HashMap<[i64; 3], u32> = HashMap::new();
        let mut remap = vec![0u32; self.point_count()];
        let mut new_positions = Vec::new();
        let mut first_source_point = Vec::new();

        for (i, &p) in self.positions.iter().enumerate() {
            let key = if eps > 0.0 {
                [
                    (p[0] * scale).round() as i64,
                    (p[1] * scale).round() as i64,
                    (p[2] * scale).round() as i64,
                ]
            } else {
                [
                    p[0].to_bits() as i64,
                    p[1].to_bits() as i64,
                    p[2].to_bits() as i64,
                ]
            };
            if let Some(&existing) = grid.get(&key) {
                remap[i] = existing;
            } else {
                let id = new_positions.len() as u32;
                grid.insert(key, id);
                new_positions.push(p);
                first_source_point.push(i);
                remap[i] = id;
            }
        }

        let mut out = Self::new();
        out.positions = new_positions;
        out.detail_attrs = self.detail_attrs.clone();

        for (name, col) in &self.point_attrs {
            out.point_attrs
                .insert(name.clone(), col.gather(&first_source_point)?);
        }
        for (name, grp) in &self.point_groups {
            let mut new_grp = vec![false; out.point_count()];
            for (old_i, &flag) in grp.iter().enumerate() {
                if flag {
                    new_grp[remap[old_i] as usize] = true;
                }
            }
            out.point_groups.insert(name.clone(), new_grp);
        }

        // Rebuild primitives, dropping degenerate zero-area/collapsed polygons cleanly.
        let mut kept_prims = Vec::new();
        let mut kept_verts = Vec::new();
        for pi in 0..self.prim_count() {
            let Some(vrange) = self.prim_vertex_range(pi) else {
                continue;
            };
            let kind = self.prim_kinds[pi];
            let mut prim_pts = Vec::with_capacity(vrange.len());
            let mut prim_vids = Vec::with_capacity(vrange.len());
            for vi in vrange {
                let new_p = remap[self.vertices[vi] as usize];
                if prim_pts.last().copied() != Some(new_p) {
                    prim_pts.push(new_p);
                    prim_vids.push(vi);
                }
            }
            if matches!(kind, PrimKind::Polygon)
                && prim_pts.len() > 1
                && prim_pts.first() == prim_pts.last()
            {
                prim_pts.pop();
                prim_vids.pop();
            }
            let min_len = match kind {
                PrimKind::Polygon => 3,
                PrimKind::Polyline { .. } => 2,
            };
            if prim_pts.len() < min_len {
                continue;
            }
            out.vertices.extend_from_slice(&prim_pts);
            out.prim_offsets.push(out.vertices.len() as u32);
            out.prim_kinds.push(kind);
            kept_prims.push(pi);
            kept_verts.extend_from_slice(&prim_vids);
        }

        for (name, col) in &self.vertex_attrs {
            out.vertex_attrs
                .insert(name.clone(), col.gather(&kept_verts)?);
        }
        for (name, col) in &self.prim_attrs {
            out.prim_attrs
                .insert(name.clone(), col.gather(&kept_prims)?);
        }
        for (name, grp) in &self.prim_groups {
            let new_grp = kept_prims.iter().map(|&pi| grp[pi]).collect();
            out.prim_groups.insert(name.clone(), new_grp);
        }

        Ok(out)
    }

    /// Construct a [`GeoTable`] from raw triangle positions and indices, optionally welding coincident
    /// vertices (`weld_eps = Some(1e-7)`).
    pub fn from_triangles(
        positions: &[[f64; 3]],
        indices: &[[u32; 3]],
        weld_eps: Option<f64>,
    ) -> Result<Self, GeoError> {
        let mut geo = Self::new();
        for &p in positions {
            geo.add_point(p)?;
        }
        for &tri in indices {
            geo.add_polygon(&tri)?;
        }
        if let Some(eps) = weld_eps {
            geo.weld_points(eps)
        } else {
            Ok(geo)
        }
    }

    /// Convert all polygons into GPU/glTF-ready indexed triangles, splitting corners cleanly across
    /// vertex-attribute (`uv`, `N`, `Cd`) seams while sharing smooth vertices.
    pub fn to_indexed_triangles(&self) -> Result<IndexedTriangles, GeoError> {
        self.validate()?;

        // Resolve source attributes (vertex overrides point, point overrides default).
        let v_uv = match self.vertex_attrs.get("uv") {
            Some(AttrColumn::Vec2(v)) => Some(v.as_slice()),
            _ => None,
        };
        let p_uv = match self.point_attrs.get("uv") {
            Some(AttrColumn::Vec2(v)) => Some(v.as_slice()),
            _ => None,
        };
        let v_n = match self.vertex_attrs.get("N") {
            Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
            _ => None,
        };
        let p_n = match self.point_attrs.get("N") {
            Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
            _ => None,
        };
        let v_cd = match self.vertex_attrs.get("Cd") {
            Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
            _ => None,
        };
        let p_cd = match self.point_attrs.get("Cd") {
            Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
            _ => None,
        };
        let prim_cd = match self.prim_attrs.get("Cd") {
            Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
            _ => None,
        };
        let has_color = v_cd.is_some() || p_cd.is_some() || prim_cd.is_some();

        // Precompute fallback smooth point normals if neither vertex nor point normals exist.
        let computed_n = if v_n.is_none() && p_n.is_none() {
            let mut tmp = self.clone();
            tmp.compute_normals()?;
            match tmp.point_attrs.remove("N") {
                Some(AttrColumn::Vec3(v)) => Some(v),
                _ => None,
            }
        } else {
            None
        };

        let mut out_pos = Vec::new();
        let mut out_nrm = Vec::new();
        let mut out_uv = Vec::new();
        let mut out_col: Option<Vec<[f64; 3]>> = has_color.then(Vec::new);
        let mut out_idx = Vec::new();
        let mut prim_of_tri = Vec::new();

        // Deduplicate vertices that share (point_id, quantized normal, uv, color).
        type Key = (u32, [u64; 3], [u64; 2], [u64; 3]);
        let mut cache: HashMap<Key, u32> = HashMap::new();

        for pi in 0..self.prim_count() {
            if !matches!(self.prim_kinds.get(pi), Some(PrimKind::Polygon)) {
                continue;
            }
            let Some(vrange) = self.prim_vertex_range(pi) else {
                continue;
            };
            let pts = &self.vertices[vrange.clone()];
            let face_normal = self
                .polygon_newell_normal(pi)
                .and_then(try_unit3)
                .unwrap_or([0.0, 1.0, 0.0]);
            let local_tris = triangulate_polygon_local(pts, &self.positions);
            for tri in local_tris {
                for local_k in tri {
                    let vi = vrange.start + local_k;
                    let pt = pts[local_k];
                    let pos = self.positions[pt as usize];
                    let nrm = v_n
                        .and_then(|s| s.get(vi).copied())
                        .or_else(|| p_n.and_then(|s| s.get(pt as usize).copied()))
                        .or_else(|| {
                            computed_n
                                .as_ref()
                                .and_then(|s| s.get(pt as usize).copied())
                        })
                        .and_then(try_unit3)
                        .unwrap_or(face_normal);
                    let uv = v_uv
                        .and_then(|s| s.get(vi).copied())
                        .or_else(|| p_uv.and_then(|s| s.get(pt as usize).copied()))
                        .unwrap_or([0.0, 0.0]);
                    let col = v_cd
                        .and_then(|s| s.get(vi).copied())
                        .or_else(|| p_cd.and_then(|s| s.get(pt as usize).copied()))
                        .or_else(|| prim_cd.and_then(|s| s.get(pi).copied()))
                        .unwrap_or([1.0, 1.0, 1.0]);

                    let key: Key = (
                        pt,
                        [
                            canon_f64_bits(nrm[0]),
                            canon_f64_bits(nrm[1]),
                            canon_f64_bits(nrm[2]),
                        ],
                        [canon_f64_bits(uv[0]), canon_f64_bits(uv[1])],
                        if has_color {
                            [
                                canon_f64_bits(col[0]),
                                canon_f64_bits(col[1]),
                                canon_f64_bits(col[2]),
                            ]
                        } else {
                            [0, 0, 0]
                        },
                    );
                    let vid = if let Some(&existing) = cache.get(&key) {
                        existing
                    } else {
                        let id = out_pos.len() as u32;
                        out_pos.push(pos);
                        out_nrm.push(nrm);
                        out_uv.push(uv);
                        if let Some(cols) = &mut out_col {
                            cols.push(col);
                        }
                        cache.insert(key, id);
                        id
                    };
                    out_idx.push(vid);
                }
                prim_of_tri.push(pi as u32);
            }
        }

        Ok(IndexedTriangles {
            positions: out_pos,
            normals: out_nrm,
            uvs: out_uv,
            colors: out_col,
            indices: out_idx,
            prim_of_tri,
        })
    }

    /// Split primitives by an integer primitive attribute (e.g. `"piece"` from Voronoi fracture)
    /// into compact per-value [`GeoTable`]s.
    pub fn split_by_prim_int_attr(&self, attr_name: &str) -> Result<BTreeMap<i64, Self>, GeoError> {
        self.validate()?;
        let Some(col) = self.prim_attrs.get(attr_name) else {
            return Err(GeoError::InvalidParameter {
                op: "split_by_prim_int_attr",
                reason: format!("primitive attribute `{attr_name}` not found"),
            });
        };
        let AttrColumn::Int(values) = col else {
            return Err(GeoError::AttributeTypeMismatch {
                name: attr_name.to_owned(),
                expected: AttrType::Int,
                actual: col.attr_type(),
            });
        };
        let mut buckets: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for (pi, &val) in values.iter().enumerate() {
            buckets.entry(val).or_default().push(pi);
        }
        let mut out = BTreeMap::new();
        for (val, prim_ids) in buckets {
            out.insert(val, self.extract_prims(&prim_ids)?);
        }
        Ok(out)
    }

    /// Extract a subset of primitives by index into a new compact [`GeoTable`], preserving all
    /// attributes and groups.
    pub fn extract_prims(&self, prim_ids: &[usize]) -> Result<Self, GeoError> {
        let mut point_map: HashMap<u32, u32> = HashMap::new();
        let mut kept_points = Vec::new();
        let mut kept_verts = Vec::new();
        let mut out = Self::new();
        out.detail_attrs = self.detail_attrs.clone();

        for &pi in prim_ids {
            let Some(&kind) = self.prim_kinds.get(pi) else {
                return Err(GeoError::OutOfBounds {
                    what: "extract_prims",
                    index: pi,
                    len: self.prim_count(),
                });
            };
            let Some(vrange) = self.prim_vertex_range(pi) else {
                continue;
            };
            for vi in vrange {
                let old_pt = self.vertices[vi];
                let new_pt = if let Some(&mapped) = point_map.get(&old_pt) {
                    mapped
                } else {
                    let id = kept_points.len() as u32;
                    point_map.insert(old_pt, id);
                    kept_points.push(old_pt as usize);
                    out.positions.push(self.positions[old_pt as usize]);
                    id
                };
                out.vertices.push(new_pt);
                kept_verts.push(vi);
            }
            out.prim_offsets.push(out.vertices.len() as u32);
            out.prim_kinds.push(kind);
        }

        for (name, col) in &self.point_attrs {
            out.point_attrs
                .insert(name.clone(), col.gather(&kept_points)?);
        }
        for (name, col) in &self.vertex_attrs {
            out.vertex_attrs
                .insert(name.clone(), col.gather(&kept_verts)?);
        }
        for (name, col) in &self.prim_attrs {
            out.prim_attrs.insert(name.clone(), col.gather(prim_ids)?);
        }
        for (name, grp) in &self.point_groups {
            out.point_groups
                .insert(name.clone(), kept_points.iter().map(|&i| grp[i]).collect());
        }
        for (name, grp) in &self.prim_groups {
            out.prim_groups
                .insert(name.clone(), prim_ids.iter().map(|&i| grp[i]).collect());
        }
        Ok(out)
    }

    /// Deterministic canonical 64-bit FNV-1a structural digest of topology, coordinates, attributes,
    /// and groups (useful for Merkle-DAG cache keys).
    pub fn content_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        fn mix_f64(h: &mut u64, x: f64) {
            mix(h, &canon_f64_bits(x).to_le_bytes());
        }
        fn mix_col(h: &mut u64, name: &str, col: &AttrColumn) {
            mix(h, name.as_bytes());
            mix(h, &[col.attr_type() as u8]);
            match col {
                AttrColumn::Float(v) => {
                    for &x in v {
                        mix_f64(h, x);
                    }
                }
                AttrColumn::Vec2(v) => {
                    for x in v {
                        mix_f64(h, x[0]);
                        mix_f64(h, x[1]);
                    }
                }
                AttrColumn::Vec3(v) => {
                    for x in v {
                        mix_f64(h, x[0]);
                        mix_f64(h, x[1]);
                        mix_f64(h, x[2]);
                    }
                }
                AttrColumn::Vec4(v) => {
                    for x in v {
                        for c in x {
                            mix_f64(h, *c);
                        }
                    }
                }
                AttrColumn::Int(v) => {
                    for &x in v {
                        mix(h, &x.to_le_bytes());
                    }
                }
            }
        }

        mix(&mut h, &(self.positions.len() as u64).to_le_bytes());
        for p in &self.positions {
            mix_f64(&mut h, p[0]);
            mix_f64(&mut h, p[1]);
            mix_f64(&mut h, p[2]);
        }
        mix(&mut h, &(self.vertices.len() as u64).to_le_bytes());
        for &v in &self.vertices {
            mix(&mut h, &v.to_le_bytes());
        }
        for &off in &self.prim_offsets {
            mix(&mut h, &off.to_le_bytes());
        }
        for &k in &self.prim_kinds {
            let tag = match k {
                PrimKind::Polygon => 1u8,
                PrimKind::Polyline { closed: false } => 2u8,
                PrimKind::Polyline { closed: true } => 3u8,
            };
            mix(&mut h, &[tag]);
        }
        for (name, col) in &self.point_attrs {
            mix(&mut h, b"P:");
            mix_col(&mut h, name, col);
        }
        for (name, col) in &self.vertex_attrs {
            mix(&mut h, b"V:");
            mix_col(&mut h, name, col);
        }
        for (name, col) in &self.prim_attrs {
            mix(&mut h, b"R:");
            mix_col(&mut h, name, col);
        }
        for (name, val) in &self.detail_attrs {
            mix(&mut h, b"D:");
            mix(&mut h, name.as_bytes());
            match *val {
                AttrValue::Float(x) => mix_f64(&mut h, x),
                AttrValue::Vec2(x) => {
                    mix_f64(&mut h, x[0]);
                    mix_f64(&mut h, x[1]);
                }
                AttrValue::Vec3(x) => {
                    mix_f64(&mut h, x[0]);
                    mix_f64(&mut h, x[1]);
                    mix_f64(&mut h, x[2]);
                }
                AttrValue::Vec4(x) => {
                    for c in x {
                        mix_f64(&mut h, c);
                    }
                }
                AttrValue::Int(x) => mix(&mut h, &x.to_le_bytes()),
            }
        }
        for (name, grp) in &self.point_groups {
            mix(&mut h, b"PG:");
            mix(&mut h, name.as_bytes());
            for &b in grp {
                mix(&mut h, &[u8::from(b)]);
            }
        }
        for (name, grp) in &self.prim_groups {
            mix(&mut h, b"RG:");
            mix(&mut h, name.as_bytes());
            for &b in grp {
                mix(&mut h, &[u8::from(b)]);
            }
        }
        h
    }

    /// Build a bounded Houdini-style 4-class Geometry Spreadsheet summary (Detail / Primitive /
    /// Point / Vertex schemas, sample rows, groups, bounds, manifold health, and content hash).
    pub fn spreadsheet(&self, max_rows: usize) -> GeoSpreadsheet {
        let cap = max_rows.min(256);
        let point_count = self.point_count();
        let vertex_count = self.vertex_count();
        let prim_count = self.prim_count();
        let polygon_count = self.polygon_count();
        let polyline_count = prim_count.saturating_sub(polygon_count);

        let sample_col = |name: &String, col: &AttrColumn| -> AttrColumnSummary {
            let len = col.len();
            let take = len.min(cap);
            let mut sample = Vec::with_capacity(take);
            for i in 0..take {
                if let Some(v) = col.get(i) {
                    sample.push(v);
                }
            }
            AttrColumnSummary {
                name: name.clone(),
                attr_type: col.attr_type(),
                len,
                sample,
            }
        };

        let mut point_attrs = Vec::with_capacity(self.point_attrs.len() + 1);
        point_attrs.push(AttrColumnSummary {
            name: "P".to_owned(),
            attr_type: AttrType::Vec3,
            len: point_count,
            sample: self
                .positions
                .iter()
                .take(cap)
                .copied()
                .map(AttrValue::Vec3)
                .collect(),
        });
        for (k, c) in &self.point_attrs {
            point_attrs.push(sample_col(k, c));
        }

        let vertex_attrs = self
            .vertex_attrs
            .iter()
            .map(|(k, c)| sample_col(k, c))
            .collect();
        let prim_attrs = self
            .prim_attrs
            .iter()
            .map(|(k, c)| sample_col(k, c))
            .collect();

        let point_groups = self
            .point_groups
            .iter()
            .map(|(name, mask)| GroupSummary {
                name: name.clone(),
                active: mask.iter().filter(|&&b| b).count(),
                total: mask.len(),
            })
            .collect();
        let prim_groups = self
            .prim_groups
            .iter()
            .map(|(name, mask)| GroupSummary {
                name: name.clone(),
                active: mask.iter().filter(|&&b| b).count(),
                total: mask.len(),
            })
            .collect();

        let manifold = self.manifold_report();

        GeoSpreadsheet {
            point_count,
            vertex_count,
            prim_count,
            polygon_count,
            polyline_count,
            bounds: self.bounds(),
            manifold,
            content_hash: format!("{:016x}", self.content_hash()),
            detail: self.detail_attrs.clone(),
            point_attrs,
            vertex_attrs,
            prim_attrs,
            point_groups,
            prim_groups,
        }
    }
}

/// Summary of one typed attribute column in a [`GeoSpreadsheet`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AttrColumnSummary {
    pub name: String,
    pub attr_type: AttrType,
    pub len: usize,
    pub sample: Vec<AttrValue>,
}

/// Summary of one named point or primitive group in a [`GeoSpreadsheet`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupSummary {
    pub name: String,
    pub active: usize,
    pub total: usize,
}

/// Complete 4-class Geometry Spreadsheet view (Detail / Primitive / Point / Vertex) of a
/// [`GeoTable`], suitable for MCP `observe`, `gpy`, and the `gauge-editor` Inspector.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeoSpreadsheet {
    pub point_count: usize,
    pub vertex_count: usize,
    pub prim_count: usize,
    pub polygon_count: usize,
    pub polyline_count: usize,
    pub bounds: Option<([f64; 3], [f64; 3])>,
    pub manifold: ManifoldReport,
    pub content_hash: String,
    pub detail: BTreeMap<String, AttrValue>,
    pub point_attrs: Vec<AttrColumnSummary>,
    pub vertex_attrs: Vec<AttrColumnSummary>,
    pub prim_attrs: Vec<AttrColumnSummary>,
    pub point_groups: Vec<GroupSummary>,
    pub prim_groups: Vec<GroupSummary>,
}

#[inline]
fn canon_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Triangulate a polygon into local corner index triples `[a, b, c]` in `0..pts.len()`.
///
/// Uses ear-clipping projected onto the polygon's Newell plane for general simple polygons ($n \ge 4$),
/// falling back cleanly to a fan if degenerate.
fn triangulate_polygon_local(pts: &[u32], positions: &[[f64; 3]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    if n == 4 {
        // Choose the shorter diagonal to avoid sliver triangles on non-planar quads.
        let p0 = positions[pts[0] as usize];
        let p1 = positions[pts[1] as usize];
        let p2 = positions[pts[2] as usize];
        let p3 = positions[pts[3] as usize];
        let d02 = dot3(sub3(p2, p0), sub3(p2, p0));
        let d13 = dot3(sub3(p3, p1), sub3(p3, p1));
        return if d02 <= d13 {
            vec![[0, 1, 2], [0, 2, 3]]
        } else {
            vec![[0, 1, 3], [1, 2, 3]]
        };
    }

    // Newell plane normal -> orthonormal 2D basis (u, v).
    let mut newell = [0.0; 3];
    for i in 0..n {
        let a = positions[pts[i] as usize];
        let b = positions[pts[(i + 1) % n] as usize];
        newell[0] += (a[1] - b[1]) * (a[2] + b[2]);
        newell[1] += (a[2] - b[2]) * (a[0] + b[0]);
        newell[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let Some(normal) = try_unit3(newell) else {
        return (1..n - 1).map(|i| [0, i, i + 1]).collect();
    };
    let ref_axis = if normal[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = try_unit3(cross3(ref_axis, normal)).unwrap_or([1.0, 0.0, 0.0]);
    let v = cross3(normal, u);
    let p_origin = positions[pts[0] as usize];
    let poly2d: Vec<[f64; 2]> = pts
        .iter()
        .map(|&pi| {
            let d = sub3(positions[pi as usize], p_origin);
            [dot3(d, u), dot3(d, v)]
        })
        .collect();

    let mut ring: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = 0usize;
    let max_steps = n * n;

    while ring.len() > 3 && guard < max_steps {
        guard += 1;
        let m = ring.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = ring[(i + m - 1) % m];
            let curr = ring[i];
            let next = ring[(i + 1) % m];
            let a = poly2d[prev];
            let b = poly2d[curr];
            let c = poly2d[next];
            if cross2(sub2(b, a), sub2(c, a)) <= 1e-12 {
                continue;
            }
            let mut contains_other = false;
            for &other in &ring {
                if other == prev || other == curr || other == next {
                    continue;
                }
                if point_in_tri_2d(poly2d[other], a, b, c) {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                tris.push([prev, curr, next]);
                ring.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate / self-intersecting fallback: finish remaining ring as a fan.
            for i in 1..ring.len() - 1 {
                tris.push([ring[0], ring[i], ring[i + 1]]);
            }
            return tris;
        }
    }
    if ring.len() == 3 {
        tris.push([ring[0], ring[1], ring[2]]);
    }
    tris
}

#[inline]
fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = cross2(sub2(b, a), sub2(p, a));
    let c2 = cross2(sub2(c, b), sub2(p, b));
    let c3 = cross2(sub2(a, c), sub2(p, c));
    c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12
}
