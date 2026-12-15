//! Composable Houdini-style Surface Operators (SOPs) over [`GeoTable`] and [`SparseSdf`].
//!
//! Every operator is a pure deterministic function transforming [`GeoTable`] instances while
//! preserving topological manifoldness and typed 4-class attributes:
//! - **5 atomic topological seeds**: [`seed_line`] (1D curve / closed circle), [`seed_grid`]
//!   (2D planar grid; `1×1` is a quad sheet), [`seed_box`] (3D cuboid), [`seed_sphere`] (3D
//!   isotropic geodesic icosphere), [`seed_tube`] (3D $S^1 \times I$ cylinder/cone/pipe with
//!   watertight caps and UVs).
//! - **Modeling & instancing**: [`merge`], [`transform`], [`scatter`], [`copy_to_points`],
//!   [`extrude`], [`subdivide_catmull_clark`], [`sweep`] (Rotation-Minimizing Frames, Wang et al.
//!   2008).
//! - **Destruction**: [`voronoi_fracture`] (exact 3D half-space mesh clipping + surviving-area
//!   fracture constraint network).
//! - **Differential geometry & attributes**: [`dec_smooth`] (implicit backward-Euler DEC heat
//!   flow via [`CotangentOperator`]), [`attrib_promote`], [`group_by_bounds`], [`delete_by_group`].

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

use crate::bvh::try_unit3;
use crate::dec::CotangentOperator;
use crate::geo::{AttrClass, AttrColumn, AttrValue, GeoError, GeoTable, PrimKind};
use crate::lie::Quat;

/// Aggregation mode for [`attrib_promote`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromoteMode {
    Mean,
    Min,
    Max,
    Sum,
}

/// Glue/contact constraint edge connecting two adjacent fractured shards, ready for RBD physics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FractureConstraint {
    pub piece_a: i64,
    pub piece_b: i64,
    /// Shared contact interface area (determines bond break threshold).
    pub contact_area: f64,
    /// Unit normal pointing from `piece_a` toward `piece_b`.
    pub normal: [f64; 3],
    /// World-space anchor point at the centroid of the shared cut interface.
    pub anchor: [f64; 3],
}

/// Output of [`voronoi_fracture`]: fractured watertight shards plus their adjacency constraint graph.
#[derive(Clone, Debug, PartialEq)]
pub struct FractureResult {
    /// Merged geometry of all shards with primitive attribute `"piece"` (`Int`) and groups
    /// `"outside"` / `interior_group`.
    pub geo: GeoTable,
    /// Number of non-empty shards produced.
    pub piece_count: usize,
    /// Surviving shared-interface constraint network between adjacent pieces.
    pub constraints: Vec<FractureConstraint>,
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Deterministic SplitMix64 PRNG (zero external dependencies, platform-invariant).
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Atomic subdivided watertight quad box centered at the origin with vertex UVs.
pub fn seed_box(size: [f64; 3], divs: [usize; 3]) -> Result<GeoTable, GeoError> {
    if !size.iter().all(|s| s.is_finite() && *s > 0.0) {
        return Err(GeoError::InvalidParameter {
            op: "seed_box",
            reason: "size components must be finite and > 0".to_owned(),
        });
    }
    let dx = divs[0].clamp(1, 256);
    let dy = divs[1].clamp(1, 256);
    let dz = divs[2].clamp(1, 256);
    let hx = 0.5 * size[0];
    let hy = 0.5 * size[1];
    let hz = 0.5 * size[2];

    let mut geo = GeoTable::new();
    let mut uvs: Vec<[f64; 2]> = Vec::new();
    let mut v_normals: Vec<[f64; 3]> = Vec::new();

    type BoxFaceSpec = ([f64; 3], [f64; 3], [f64; 3], [f64; 3], usize, usize);
    // 6 faces defined by (origin, u_vec, v_vec, outward_normal, u_divs, v_divs) with outward CCW winding.
    let faces: [BoxFaceSpec; 6] = [
        // +Z front
        (
            [-hx, -hy, hz],
            [size[0], 0.0, 0.0],
            [0.0, size[1], 0.0],
            [0.0, 0.0, 1.0],
            dx,
            dy,
        ),
        // -Z back
        (
            [hx, -hy, -hz],
            [-size[0], 0.0, 0.0],
            [0.0, size[1], 0.0],
            [0.0, 0.0, -1.0],
            dx,
            dy,
        ),
        // +X right
        (
            [hx, -hy, hz],
            [0.0, 0.0, -size[2]],
            [0.0, size[1], 0.0],
            [1.0, 0.0, 0.0],
            dz,
            dy,
        ),
        // -X left
        (
            [-hx, -hy, -hz],
            [0.0, 0.0, size[2]],
            [0.0, size[1], 0.0],
            [-1.0, 0.0, 0.0],
            dz,
            dy,
        ),
        // +Y top
        (
            [-hx, hy, hz],
            [size[0], 0.0, 0.0],
            [0.0, 0.0, -size[2]],
            [0.0, 1.0, 0.0],
            dx,
            dz,
        ),
        // -Y bottom
        (
            [-hx, -hy, -hz],
            [size[0], 0.0, 0.0],
            [0.0, 0.0, size[2]],
            [0.0, -1.0, 0.0],
            dx,
            dz,
        ),
    ];

    for (orig, u_dir, v_dir, face_n, nu, nv) in faces {
        let base = geo.point_count() as u32;
        for iv in 0..=nv {
            let tv = iv as f64 / nv as f64;
            for iu in 0..=nu {
                let tu = iu as f64 / nu as f64;
                let p = add3(orig, add3(mul3(u_dir, tu), mul3(v_dir, tv)));
                geo.add_point(p)?;
            }
        }
        let stride = (nu + 1) as u32;
        for iv in 0..nv {
            let v0 = iv as f64 / nv as f64;
            let v1 = (iv + 1) as f64 / nv as f64;
            for iu in 0..nu {
                let u0 = iu as f64 / nu as f64;
                let u1 = (iu + 1) as f64 / nu as f64;
                let a = base + (iv as u32) * stride + (iu as u32);
                let b = a + 1;
                let c = a + stride + 1;
                let d = a + stride;
                geo.add_polygon(&[a, b, c, d])?;
                uvs.extend_from_slice(&[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]);
                v_normals.extend_from_slice(&[face_n, face_n, face_n, face_n]);
            }
        }
    }
    geo.set_vertex_attr("uv", AttrColumn::Vec2(uvs))?;
    geo.set_vertex_attr("N", AttrColumn::Vec3(v_normals))?;
    // Weld shared cube edge/corner points while keeping per-vertex UV seams and hard normals intact.
    let min_step = (size[0] / dx as f64)
        .min(size[1] / dy as f64)
        .min(size[2] / dz as f64);
    let mut welded = geo.weld_points(min_step * 1e-4)?;
    welded.compute_normals()?;
    Ok(welded)
}

/// Atomic subdivided planar quad grid on $y = 0$ with outward $+Y$ normal and UVs.
pub fn seed_grid(width: f64, depth: f64, rows: usize, cols: usize) -> Result<GeoTable, GeoError> {
    if !width.is_finite() || !depth.is_finite() || width <= 0.0 || depth <= 0.0 {
        return Err(GeoError::InvalidParameter {
            op: "seed_grid",
            reason: "width and depth must be finite and > 0".to_owned(),
        });
    }
    let rows = rows.clamp(1, 512);
    let cols = cols.clamp(1, 512);
    let mut geo = GeoTable::new();
    let mut p_uvs = Vec::with_capacity((rows + 1) * (cols + 1));

    for iz in 0..=rows {
        let tz = iz as f64 / rows as f64;
        let z = (tz - 0.5) * depth;
        for ix in 0..=cols {
            let tx = ix as f64 / cols as f64;
            let x = (tx - 0.5) * width;
            geo.add_point([x, 0.0, z])?;
            p_uvs.push([tx, tz]);
        }
    }
    let stride = (cols + 1) as u32;
    for iz in 0..rows {
        for ix in 0..cols {
            let a = (iz as u32) * stride + (ix as u32);
            let b = a + stride;
            let c = b + 1;
            let d = a + 1;
            // CCW viewed from +Y: (x0,z0) -> (x0,z1) -> (x1,z1) -> (x1,z0).
            geo.add_polygon(&[a, b, c, d])?;
        }
    }
    geo.set_point_attr("uv", AttrColumn::Vec2(p_uvs))?;
    geo.compute_normals()?;
    Ok(geo)
}

/// Atomic geodesic icosphere (uniform triangles, zero polar pinching, watertight $\chi = 2$).
pub fn seed_sphere(radius: f64, subdivisions: usize) -> Result<GeoTable, GeoError> {
    if !radius.is_finite() || radius <= 0.0 {
        return Err(GeoError::InvalidParameter {
            op: "seed_sphere",
            reason: format!("radius must be finite and > 0, got {radius}"),
        });
    }
    let subdivs = subdivisions.min(5);
    let phi = 0.5 * (1.0 + 5.0f64.sqrt());
    let mut pts: Vec<[f64; 3]> = vec![
        [-1.0, phi, 0.0],
        [1.0, phi, 0.0],
        [-1.0, -phi, 0.0],
        [1.0, -phi, 0.0],
        [0.0, -1.0, phi],
        [0.0, 1.0, phi],
        [0.0, -1.0, -phi],
        [0.0, 1.0, -phi],
        [phi, 0.0, -1.0],
        [phi, 0.0, 1.0],
        [-phi, 0.0, -1.0],
        [-phi, 0.0, 1.0],
    ]
    .into_iter()
    .map(|v| mul3(try_unit3(v).unwrap_or([0.0, 1.0, 0.0]), radius))
    .collect();

    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    for _ in 0..subdivs {
        let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next_tris = Vec::with_capacity(tris.len() * 4);
        let mut midpoint = |a: u32, b: u32, pts: &mut Vec<[f64; 3]>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let m = mul3(add3(pts[a as usize], pts[b as usize]), 0.5);
            let on_sphere = mul3(try_unit3(m).unwrap_or([0.0, 1.0, 0.0]), radius);
            let idx = pts.len() as u32;
            pts.push(on_sphere);
            mid_cache.insert(key, idx);
            idx
        };
        for [a, b, c] in tris {
            let ab = midpoint(a, b, &mut pts);
            let bc = midpoint(b, c, &mut pts);
            let ca = midpoint(c, a, &mut pts);
            next_tris.push([a, ab, ca]);
            next_tris.push([b, bc, ab]);
            next_tris.push([c, ca, bc]);
            next_tris.push([ab, bc, ca]);
        }
        tris = next_tris;
    }

    let mut geo = GeoTable::new();
    let mut normals = Vec::with_capacity(pts.len());
    let mut uvs = Vec::with_capacity(pts.len());
    for p in pts {
        geo.add_point(p)?;
        let n = try_unit3(p).unwrap_or([0.0, 1.0, 0.0]);
        normals.push(n);
        let u = 0.5 + n[2].atan2(n[0]) / TAU;
        let v = 0.5 - n[1].clamp(-1.0, 1.0).asin() / PI;
        uvs.push([u, v]);
    }
    for tri in tris {
        geo.add_polygon(&tri)?;
    }
    geo.set_point_attr("N", AttrColumn::Vec3(normals))?;
    geo.set_point_attr("uv", AttrColumn::Vec2(uvs))?;
    Ok(geo)
}

/// Atomic quad-walled $S^1 \times I$ tube/cylinder/frustum along the Y axis with watertight caps,
/// seam-free per-vertex UVs, and crisp wall/cap vertex normals when `capped == true`.
pub fn seed_tube(
    radius_bottom: f64,
    radius_top: f64,
    height: f64,
    cols: usize,
    rows: usize,
    capped: bool,
) -> Result<GeoTable, GeoError> {
    if !radius_bottom.is_finite()
        || !radius_top.is_finite()
        || !height.is_finite()
        || radius_bottom < 0.0
        || radius_top < 0.0
        || (radius_bottom == 0.0 && radius_top == 0.0)
        || height <= 0.0
    {
        return Err(GeoError::InvalidParameter {
            op: "seed_tube",
            reason: "radii must be non-negative (at least one > 0) and height > 0".to_owned(),
        });
    }
    let cols = cols.clamp(3, 256);
    let rows = rows.clamp(1, 128);
    let mut geo = GeoTable::new();

    let slope_y = (radius_bottom - radius_top) / height;
    let mut ring_dirs = Vec::with_capacity(cols);
    let mut ring_wall_n = Vec::with_capacity(cols);
    for ic in 0..cols {
        let ang = (ic as f64 / cols as f64) * TAU;
        let (sin, cos) = ang.sin_cos();
        ring_dirs.push((cos, sin));
        ring_wall_n.push(try_unit3([cos, slope_y, -sin]).unwrap_or([cos, 0.0, -sin]));
    }

    for ir in 0..=rows {
        let t = ir as f64 / rows as f64;
        let y = (t - 0.5) * height;
        let r = radius_bottom * (1.0 - t) + radius_top * t;
        for &(cos, sin) in &ring_dirs {
            geo.add_point([r * cos, y, -r * sin])?;
        }
    }

    let stride = cols as u32;
    let mut v_uvs: Vec<[f64; 2]> = Vec::new();
    let mut v_normals: Vec<[f64; 3]> = Vec::new();
    for ir in 0..rows {
        let v0 = ir as f64 / rows as f64;
        let v1 = (ir + 1) as f64 / rows as f64;
        let r0 = (ir as u32) * stride;
        let r1 = ((ir + 1) as u32) * stride;
        for ic in 0..cols {
            let u0 = ic as f64 / cols as f64;
            let u1 = (ic + 1) as f64 / cols as f64;
            let c0 = ic as u32;
            let c1 = ((ic + 1) % cols) as u32;
            geo.add_polygon(&[r0 + c0, r0 + c1, r1 + c1, r1 + c0])?;
            v_uvs.extend_from_slice(&[[u0, v0], [u1, v0], [u1, v1], [u0, v1]]);
            let n0 = ring_wall_n[ic];
            let n1 = ring_wall_n[(ic + 1) % cols];
            v_normals.extend_from_slice(&[n0, n1, n1, n0]);
        }
    }

    if capped {
        if radius_bottom > 1e-12 {
            let bot_ring: Vec<u32> = (0..cols as u32).rev().collect();
            geo.add_polygon(&bot_ring)?;
            for &idx in &bot_ring {
                let (cos, sin) = ring_dirs[idx as usize];
                v_uvs.push([0.5 + 0.5 * cos, 0.5 + 0.5 * sin]);
                v_normals.push([0.0, -1.0, 0.0]);
            }
        }
        if radius_top > 1e-12 {
            let top_base = (rows as u32) * stride;
            let top_ring: Vec<u32> = (0..cols as u32).map(|c| top_base + c).collect();
            geo.add_polygon(&top_ring)?;
            for &(cos, sin) in &ring_dirs {
                v_uvs.push([0.5 + 0.5 * cos, 0.5 - 0.5 * sin]);
                v_normals.push([0.0, 1.0, 0.0]);
            }
        }
    }
    geo.set_vertex_attr("uv", AttrColumn::Vec2(v_uvs))?;
    geo.set_vertex_attr("N", AttrColumn::Vec3(v_normals))?;
    geo.compute_normals()?;
    Ok(geo)
}

/// Atomic 1D curve seed with point attribute `"curveu"` in `[0, 1]`.
///
/// - When `radius` is `Some(r)`: generates an open or closed circle in the XY plane centered at
///   `start` (absorbs circular sweep profiles).
/// - When `radius` is `None`: generates a straight polyline from `start` to `end` (open or closed).
pub fn seed_line(
    start: [f64; 3],
    end: [f64; 3],
    points: usize,
    closed: bool,
    radius: Option<f64>,
) -> Result<GeoTable, GeoError> {
    let mut geo = GeoTable::new();
    if let Some(r) = radius {
        if !r.is_finite() || r <= 0.0 {
            return Err(GeoError::InvalidParameter {
                op: "seed_line",
                reason: format!("radius must be finite and > 0, got {r}"),
            });
        }
        let n = points.clamp(3, 1024);
        let mut ids = Vec::with_capacity(n);
        let mut curveu = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / n as f64;
            let ang = t * TAU;
            ids.push(geo.add_point([
                start[0] + r * ang.cos(),
                start[1] + r * ang.sin(),
                start[2],
            ])?);
            curveu.push(t);
        }
        geo.add_polyline(&ids, closed)?;
        geo.set_point_attr("curveu", AttrColumn::Float(curveu))?;
        return Ok(geo);
    }

    let n = points.clamp(2, 4096);
    let mut curveu = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / (n - 1) as f64;
        let p = add3(mul3(start, 1.0 - t), mul3(end, t));
        ids.push(geo.add_point(p)?);
        curveu.push(t);
    }
    geo.add_polyline(&ids, closed)?;
    geo.set_point_attr("curveu", AttrColumn::Float(curveu))?;
    Ok(geo)
}

/// Merge multiple [`GeoTable`] instances into one, harmonizing all attribute columns and groups.
pub fn merge(geos: &[&GeoTable]) -> Result<GeoTable, GeoError> {
    let mut out = GeoTable::new();
    if geos.is_empty() {
        return Ok(out);
    }
    for g in geos {
        g.validate()?;
    }

    // Collect union of attribute schemas and group names across all inputs.
    let mut p_schema = BTreeMap::new();
    let mut v_schema = BTreeMap::new();
    let mut r_schema = BTreeMap::new();
    let mut p_groups = BTreeSet::new();
    let mut r_groups = BTreeSet::new();

    for g in geos {
        for (k, c) in &g.point_attrs {
            if let Some(&prev) = p_schema.get(k) {
                if prev != c.attr_type() {
                    return Err(GeoError::AttributeTypeMismatch {
                        name: k.clone(),
                        expected: prev,
                        actual: c.attr_type(),
                    });
                }
            } else {
                p_schema.insert(k.clone(), c.attr_type());
            }
        }
        for (k, c) in &g.vertex_attrs {
            if let Some(&prev) = v_schema.get(k) {
                if prev != c.attr_type() {
                    return Err(GeoError::AttributeTypeMismatch {
                        name: k.clone(),
                        expected: prev,
                        actual: c.attr_type(),
                    });
                }
            } else {
                v_schema.insert(k.clone(), c.attr_type());
            }
        }
        for (k, c) in &g.prim_attrs {
            if let Some(&prev) = r_schema.get(k) {
                if prev != c.attr_type() {
                    return Err(GeoError::AttributeTypeMismatch {
                        name: k.clone(),
                        expected: prev,
                        actual: c.attr_type(),
                    });
                }
            } else {
                r_schema.insert(k.clone(), c.attr_type());
            }
        }
        for k in g.point_groups.keys() {
            p_groups.insert(k.clone());
        }
        for k in g.prim_groups.keys() {
            r_groups.insert(k.clone());
        }
    }

    for (k, t) in &p_schema {
        out.point_attrs
            .insert(k.clone(), AttrColumn::new_default(*t, 0));
    }
    for (k, t) in &v_schema {
        out.vertex_attrs
            .insert(k.clone(), AttrColumn::new_default(*t, 0));
    }
    for (k, t) in &r_schema {
        out.prim_attrs
            .insert(k.clone(), AttrColumn::new_default(*t, 0));
    }
    for k in &p_groups {
        out.point_groups.insert(k.clone(), Vec::new());
    }
    for k in &r_groups {
        out.prim_groups.insert(k.clone(), Vec::new());
    }

    for g in geos {
        let p_off = out.positions.len() as u32;
        let v_off = out.vertices.len() as u32;
        out.positions.extend_from_slice(&g.positions);
        out.vertices.extend(g.vertices.iter().map(|&v| v + p_off));
        out.prim_offsets
            .extend(g.prim_offsets.iter().skip(1).map(|&o| o + v_off));
        out.prim_kinds.extend_from_slice(&g.prim_kinds);
        for (k, v) in &g.detail_attrs {
            out.detail_attrs.insert(k.clone(), *v);
        }
        for (k, col) in &mut out.point_attrs {
            if let Some(src) = g.point_attrs.get(k) {
                col.extend_from(src)?;
            } else {
                col.push_repeated_default(g.point_count());
            }
        }
        for (k, col) in &mut out.vertex_attrs {
            if let Some(src) = g.vertex_attrs.get(k) {
                col.extend_from(src)?;
            } else {
                col.push_repeated_default(g.vertex_count());
            }
        }
        for (k, col) in &mut out.prim_attrs {
            if let Some(src) = g.prim_attrs.get(k) {
                col.extend_from(src)?;
            } else {
                col.push_repeated_default(g.prim_count());
            }
        }
        for (k, grp) in &mut out.point_groups {
            if let Some(src) = g.point_groups.get(k) {
                grp.extend_from_slice(src);
            } else {
                grp.resize(grp.len() + g.point_count(), false);
            }
        }
        for (k, grp) in &mut out.prim_groups {
            if let Some(src) = g.prim_groups.get(k) {
                grp.extend_from_slice(src);
            } else {
                grp.resize(grp.len() + g.prim_count(), false);
            }
        }
    }
    Ok(out)
}

/// Apply TRS transform (`scale`, then XYZ Euler `rotate_deg`, then `translate`), updating normals
/// via inverse-transpose and flipping winding on negative-determinant reflections.
pub fn transform(
    geo: &GeoTable,
    translate: [f64; 3],
    rotate_deg: [f64; 3],
    scale: [f64; 3],
) -> Result<GeoTable, GeoError> {
    geo.validate()?;
    if !translate.iter().all(|v| v.is_finite())
        || !rotate_deg.iter().all(|v| v.is_finite())
        || !scale.iter().all(|v| v.is_finite())
    {
        return Err(GeoError::InvalidParameter {
            op: "transform",
            reason: "transform parameters must be finite".to_owned(),
        });
    }
    let rot = euler_xyz_quat(rotate_deg);
    let mut out = geo.clone();
    for p in &mut out.positions {
        let sp = [p[0] * scale[0], p[1] * scale[1], p[2] * scale[2]];
        *p = add3(rot.rotate_vec(sp), translate);
    }

    let inv_scale = [
        if scale[0].abs() > 1e-12 {
            1.0 / scale[0]
        } else {
            1.0
        },
        if scale[1].abs() > 1e-12 {
            1.0 / scale[1]
        } else {
            1.0
        },
        if scale[2].abs() > 1e-12 {
            1.0 / scale[2]
        } else {
            1.0
        },
    ];
    let det = scale[0] * scale[1] * scale[2];
    if det < 0.0 {
        for pi in 0..out.prim_count() {
            if matches!(out.prim_kinds[pi], PrimKind::Polygon)
                && let Some(range) = out.prim_vertex_range(pi)
            {
                out.vertices[range.clone()].reverse();
                for col in out.vertex_attrs.values_mut() {
                    reverse_col_range(col, range.clone());
                }
            }
        }
    }
    let sign = if det < 0.0 { -1.0 } else { 1.0 };
    if let Some(AttrColumn::Vec3(ns)) = out.point_attrs.get_mut("N") {
        for n in ns {
            let tn = rot.rotate_vec([
                n[0] * inv_scale[0] * sign,
                n[1] * inv_scale[1] * sign,
                n[2] * inv_scale[2] * sign,
            ]);
            *n = try_unit3(tn).unwrap_or([0.0, 1.0, 0.0]);
        }
    }
    if let Some(AttrColumn::Vec3(ns)) = out.vertex_attrs.get_mut("N") {
        for n in ns {
            let tn = rot.rotate_vec([
                n[0] * inv_scale[0] * sign,
                n[1] * inv_scale[1] * sign,
                n[2] * inv_scale[2] * sign,
            ]);
            *n = try_unit3(tn).unwrap_or([0.0, 1.0, 0.0]);
        }
    }
    Ok(out)
}

fn reverse_col_range(col: &mut AttrColumn, range: std::ops::Range<usize>) {
    match col {
        AttrColumn::Float(v) => v[range].reverse(),
        AttrColumn::Vec2(v) => v[range].reverse(),
        AttrColumn::Vec3(v) => v[range].reverse(),
        AttrColumn::Vec4(v) => v[range].reverse(),
        AttrColumn::Int(v) => v[range].reverse(),
    }
}

fn euler_xyz_quat(deg: [f64; 3]) -> Quat {
    let rx = Quat::from_axis_angle([1.0, 0.0, 0.0], deg[0].to_radians());
    let ry = Quat::from_axis_angle([0.0, 1.0, 0.0], deg[1].to_radians());
    let rz = Quat::from_axis_angle([0.0, 0.0, 1.0], deg[2].to_radians());
    (rz * ry * rx).normalized()
}

/// Deterministic surface-area-weighted point scatter over any polygonal [`GeoTable`].
///
/// Emits a point-cloud [`GeoTable`] carrying interpolated `"N"`, `"uv"`, `"Cd"`, plus `"id"`,
/// `"pscale"`, and `"rest"`. Optional `relax_iters > 0` runs repulsive Lloyd-style blue-noise
/// relaxation projected back onto the input surface.
pub fn scatter(
    geo: &GeoTable,
    count: usize,
    seed: u64,
    relax_iters: usize,
) -> Result<GeoTable, GeoError> {
    geo.validate()?;
    if count == 0 {
        return Ok(GeoTable::new());
    }
    let idx = geo.to_indexed_triangles()?;
    let tri_count = idx.indices.len() / 3;
    if tri_count == 0 {
        return Err(GeoError::EmptyGeometry { op: "scatter" });
    }

    let mut cdf = Vec::with_capacity(tri_count);
    let mut total_area = 0.0;
    for t in 0..tri_count {
        let a = idx.positions[idx.indices[3 * t] as usize];
        let b = idx.positions[idx.indices[3 * t + 1] as usize];
        let c = idx.positions[idx.indices[3 * t + 2] as usize];
        let area = 0.5 * len3(cross3(sub3(b, a), sub3(c, a)));
        total_area += area;
        cdf.push(total_area);
    }
    if total_area <= 1e-15 {
        return Err(GeoError::InvalidParameter {
            op: "scatter",
            reason: "input geometry has zero surface area".to_owned(),
        });
    }

    let mut rng = SplitMix64::new(seed);
    let mut out = GeoTable::new();
    let mut normals = Vec::with_capacity(count);
    let mut uvs = Vec::with_capacity(count);
    let mut colors: Option<Vec<[f64; 3]>> = idx.colors.as_ref().map(|_| Vec::with_capacity(count));
    let mut ids = Vec::with_capacity(count);
    let mut pscales = Vec::with_capacity(count);

    for k in 0..count {
        let target = rng.next_f64() * total_area;
        let t = cdf.partition_point(|&a| a < target).min(tri_count - 1);
        let r1 = rng.next_f64().sqrt();
        let r2 = rng.next_f64();
        let w0 = 1.0 - r1;
        let w1 = r1 * (1.0 - r2);
        let w2 = r1 * r2;

        let i0 = idx.indices[3 * t] as usize;
        let i1 = idx.indices[3 * t + 1] as usize;
        let i2 = idx.indices[3 * t + 2] as usize;

        let p = add3(
            add3(mul3(idx.positions[i0], w0), mul3(idx.positions[i1], w1)),
            mul3(idx.positions[i2], w2),
        );
        let n = try_unit3(add3(
            add3(mul3(idx.normals[i0], w0), mul3(idx.normals[i1], w1)),
            mul3(idx.normals[i2], w2),
        ))
        .unwrap_or([0.0, 1.0, 0.0]);
        let uv = [
            idx.uvs[i0][0] * w0 + idx.uvs[i1][0] * w1 + idx.uvs[i2][0] * w2,
            idx.uvs[i0][1] * w0 + idx.uvs[i1][1] * w1 + idx.uvs[i2][1] * w2,
        ];
        out.add_point(p)?;
        normals.push(n);
        uvs.push(uv);
        if let (Some(src_c), Some(dst_c)) = (&idx.colors, &mut colors) {
            dst_c.push(add3(
                add3(mul3(src_c[i0], w0), mul3(src_c[i1], w1)),
                mul3(src_c[i2], w2),
            ));
        }
        ids.push(k as i64);
        pscales.push(1.0);
    }

    // Optional tangent-plane repulsive relaxation projected back onto nearest triangle.
    if relax_iters > 0 && count > 1 && count <= 2048 {
        let radius = (total_area / (count as f64)).sqrt();
        let radius_sq = radius * radius;
        for _ in 0..relax_iters.min(8) {
            let mut disp = vec![[0.0; 3]; count];
            for i in 0..count {
                for j in (i + 1)..count {
                    let d = sub3(out.positions[i], out.positions[j]);
                    let d2 = dot3(d, d);
                    if d2 > 1e-12 && d2 < radius_sq {
                        let dist = d2.sqrt();
                        let push = 0.25 * (radius - dist) / dist;
                        let f = mul3(d, push);
                        disp[i] = add3(disp[i], f);
                        disp[j] = sub3(disp[j], f);
                    }
                }
            }
            for i in 0..count {
                // Project displacement onto tangent plane and snap back onto closest triangle.
                let n = normals[i];
                let d_tan = sub3(disp[i], mul3(n, dot3(disp[i], n)));
                let cand = add3(out.positions[i], d_tan);
                if let Some((snapped, sn)) = closest_point_on_indexed(&idx, cand) {
                    out.positions[i] = snapped;
                    normals[i] = sn;
                }
            }
        }
    }

    let rest = out.positions.clone();
    out.set_point_attr("N", AttrColumn::Vec3(normals))?;
    out.set_point_attr("uv", AttrColumn::Vec2(uvs))?;
    if let Some(c) = colors {
        out.set_point_attr("Cd", AttrColumn::Vec3(c))?;
    }
    out.set_point_attr("id", AttrColumn::Int(ids))?;
    out.set_point_attr("pscale", AttrColumn::Float(pscales))?;
    out.set_point_attr("rest", AttrColumn::Vec3(rest))?;
    Ok(out)
}

fn closest_point_on_indexed(
    idx: &crate::geo::IndexedTriangles,
    p: [f64; 3],
) -> Option<([f64; 3], [f64; 3])> {
    let tri_count = idx.indices.len() / 3;
    let mut best_d2 = f64::INFINITY;
    let mut best_p = p;
    let mut best_n = [0.0, 1.0, 0.0];
    for t in 0..tri_count {
        let i0 = idx.indices[3 * t] as usize;
        let i1 = idx.indices[3 * t + 1] as usize;
        let i2 = idx.indices[3 * t + 2] as usize;
        let a = idx.positions[i0];
        let b = idx.positions[i1];
        let c = idx.positions[i2];
        let (q, bary) = closest_point_and_bary_on_tri(p, a, b, c);
        let d = sub3(p, q);
        let d2 = dot3(d, d);
        if d2 < best_d2 {
            best_d2 = d2;
            best_p = q;
            best_n = try_unit3(add3(
                add3(
                    mul3(idx.normals[i0], bary[0]),
                    mul3(idx.normals[i1], bary[1]),
                ),
                mul3(idx.normals[i2], bary[2]),
            ))
            .unwrap_or([0.0, 1.0, 0.0]);
        }
    }
    best_d2.is_finite().then_some((best_p, best_n))
}

fn closest_point_and_bary_on_tri(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (add3(a, mul3(ab, v)), [1.0 - v, v, 0.0]);
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (add3(a, mul3(ac, w)), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add3(b, mul3(sub3(c, b), w)), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (add3(a, add3(mul3(ab, v), mul3(ac, w))), [u, v, w])
}

/// Houdini `Copy to Points`: stamp `template` onto every point of `targets`, reading standard
/// point attributes `P`, `orient` (`Vec4` xyzw), `N` + `up`, `pscale`, `scale`, `Cd`, and `id`.
pub fn copy_to_points(template: &GeoTable, targets: &GeoTable) -> Result<GeoTable, GeoError> {
    template.validate()?;
    targets.validate()?;
    if targets.point_count() == 0 || template.point_count() == 0 {
        return Ok(GeoTable::new());
    }

    let orient_col = match targets.point_attrs.get("orient") {
        Some(AttrColumn::Vec4(v)) => Some(v.as_slice()),
        _ => None,
    };
    let n_col = match targets.point_attrs.get("N") {
        Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
        _ => None,
    };
    let up_col = match targets.point_attrs.get("up") {
        Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
        _ => None,
    };
    let pscale_col = match targets.point_attrs.get("pscale") {
        Some(AttrColumn::Float(v)) => Some(v.as_slice()),
        _ => None,
    };
    let scale_col = match targets.point_attrs.get("scale") {
        Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
        _ => None,
    };
    let cd_col = match targets.point_attrs.get("Cd") {
        Some(AttrColumn::Vec3(v)) => Some(v.as_slice()),
        _ => None,
    };
    let id_col = match targets.point_attrs.get("id") {
        Some(AttrColumn::Int(v)) => Some(v.as_slice()),
        _ => None,
    };

    let mut copies = Vec::with_capacity(targets.point_count());
    for (ti, &pos) in targets.positions.iter().enumerate() {
        let pscale = pscale_col.map_or(1.0, |v| v[ti]);
        let s3 = scale_col.map_or([1.0, 1.0, 1.0], |v| v[ti]);
        let scale = [s3[0] * pscale, s3[1] * pscale, s3[2] * pscale];

        let rot = if let Some(oq) = orient_col {
            let q = oq[ti];
            Quat::new(q[3], q[0], q[1], q[2]).normalized()
        } else if let Some(ns) = n_col {
            let y_axis = try_unit3(ns[ti]).unwrap_or([0.0, 1.0, 0.0]);
            let hint = up_col
                .and_then(|u| try_unit3(u[ti]))
                .unwrap_or([0.0, 0.0, 1.0]);
            frame_from_y_up(y_axis, hint)
        } else {
            Quat::IDENTITY
        };

        let mut inst = template.clone();
        for p in &mut inst.positions {
            let sp = [p[0] * scale[0], p[1] * scale[1], p[2] * scale[2]];
            *p = add3(rot.rotate_vec(sp), pos);
        }
        if let Some(AttrColumn::Vec3(ns)) = inst.point_attrs.get_mut("N") {
            for n in ns {
                *n = try_unit3(rot.rotate_vec(*n)).unwrap_or([0.0, 1.0, 0.0]);
            }
        }
        let copy_id = id_col.map_or(ti as i64, |v| v[ti]);
        inst.set_prim_attr("copy_id", AttrColumn::Int(vec![copy_id; inst.prim_count()]))?;
        if let Some(cds) = cd_col {
            inst.set_prim_attr("Cd", AttrColumn::Vec3(vec![cds[ti]; inst.prim_count()]))?;
        }
        copies.push(inst);
    }

    let refs: Vec<&GeoTable> = copies.iter().collect();
    merge(&refs)
}

/// Build an orthonormal rotation quaternion aligning local `+Y` with `y_axis`.
fn frame_from_y_up(y_axis: [f64; 3], z_hint: [f64; 3]) -> Quat {
    let y = try_unit3(y_axis).unwrap_or([0.0, 1.0, 0.0]);
    let ref_v = if dot3(y, z_hint).abs() < 0.99 {
        z_hint
    } else if y[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let x = try_unit3(cross3(y, ref_v)).unwrap_or([1.0, 0.0, 0.0]);
    let z = cross3(x, y);
    quat_from_basis(x, y, z)
}

/// Convert a right-handed orthonormal 3x3 column basis `(x, y, z)` into a unit quaternion.
fn quat_from_basis(x: [f64; 3], y: [f64; 3], z: [f64; 3]) -> Quat {
    let m00 = x[0];
    let m01 = y[0];
    let m02 = z[0];
    let m10 = x[1];
    let m11 = y[1];
    let m12 = z[1];
    let m20 = x[2];
    let m21 = y[2];
    let m22 = z[2];
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        Quat::new(0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        Quat::new((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        Quat::new((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        Quat::new((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
    };
    q.normalized()
}

/// Houdini `PolyExtrude`: extrude selected polygons (or all polygons if `group` is `None`) along
/// their face normals by `distance` with optional fractional `inset` in `[0, 0.99]`.
///
/// Emits primitive groups `"extrude_front"` and `"extrude_side"`.
pub fn extrude(
    geo: &GeoTable,
    distance: f64,
    inset: f64,
    group: Option<&str>,
) -> Result<GeoTable, GeoError> {
    geo.validate()?;
    if !distance.is_finite() || !inset.is_finite() || !(0.0..0.999).contains(&inset) {
        return Err(GeoError::InvalidParameter {
            op: "extrude",
            reason: format!("distance must be finite and inset in [0, 0.999), got inset={inset}"),
        });
    }
    let mask = if let Some(gname) = group {
        let Some(m) = geo.prim_groups.get(gname) else {
            return Err(GeoError::InvalidParameter {
                op: "extrude",
                reason: format!("primitive group `{gname}` not found"),
            });
        };
        Some(m.as_slice())
    } else {
        None
    };

    let mut out = GeoTable::new();
    for &p in &geo.positions {
        out.add_point(p)?;
    }
    let mut front_grp = Vec::new();
    let mut side_grp = Vec::new();

    for pi in 0..geo.prim_count() {
        let selected = mask.is_none_or(|m| m[pi]);
        let kind = geo.prim_kinds[pi];
        let Some(pts) = geo.prim_points(pi) else {
            continue;
        };
        if !selected || !matches!(kind, PrimKind::Polygon) {
            match kind {
                PrimKind::Polygon => {
                    out.add_polygon(pts)?;
                }
                PrimKind::Polyline { closed } => {
                    out.add_polyline(pts, closed)?;
                }
            }
            front_grp.push(false);
            side_grp.push(false);
            continue;
        }
        let n = geo
            .polygon_newell_normal(pi)
            .and_then(try_unit3)
            .unwrap_or([0.0, 1.0, 0.0]);
        let center = geo.prim_centroid(pi).unwrap_or([0.0; 3]);
        let mut new_ring = Vec::with_capacity(pts.len());
        for &pt in pts {
            let p = geo.positions[pt as usize];
            let inset_p = add3(mul3(p, 1.0 - inset), mul3(center, inset));
            let ext_p = add3(inset_p, mul3(n, distance));
            new_ring.push(out.add_point(ext_p)?);
        }
        // Emit side quads connecting original ring -> extruded ring.
        let m = pts.len();
        for i in 0..m {
            let next = (i + 1) % m;
            out.add_polygon(&[pts[i], pts[next], new_ring[next], new_ring[i]])?;
            front_grp.push(false);
            side_grp.push(true);
        }
        // Emit front cap.
        out.add_polygon(&new_ring)?;
        front_grp.push(true);
        side_grp.push(false);
    }

    out.set_prim_group("extrude_front", front_grp)?;
    out.set_prim_group("extrude_side", side_grp)?;
    out.compute_normals()?;
    Ok(out)
}

/// Exact Catmull–Clark (1978) subdivision for general polygonal meshes (supports n-gons, quads,
/// triangles, and open boundary creases).
pub fn subdivide_catmull_clark(geo: &GeoTable, levels: usize) -> Result<GeoTable, GeoError> {
    geo.validate()?;
    let mut cur = geo.clone();
    for _ in 0..levels.min(5) {
        cur = catmull_clark_once(&cur)?;
    }
    cur.compute_normals()?;
    Ok(cur)
}

fn catmull_clark_once(geo: &GeoTable) -> Result<GeoTable, GeoError> {
    let mut poly_prims = Vec::new();
    for (pi, kind) in geo.prim_kinds.iter().enumerate() {
        if matches!(kind, PrimKind::Polygon) {
            poly_prims.push(pi);
        }
    }
    if poly_prims.is_empty() {
        return Ok(geo.clone());
    }

    // 1. Face points: centroid of each polygon.
    let mut face_pts: Vec<[f64; 3]> = Vec::with_capacity(poly_prims.len());
    let mut edge_faces: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
    let mut vert_faces: Vec<Vec<usize>> = vec![Vec::new(); geo.point_count()];
    let mut vert_edges: Vec<BTreeSet<(u32, u32)>> = vec![BTreeSet::new(); geo.point_count()];

    for (fi, &pi) in poly_prims.iter().enumerate() {
        let Some(pts) = geo.prim_points(pi) else {
            continue;
        };
        let c = geo.prim_centroid(pi).unwrap_or([0.0; 3]);
        face_pts.push(c);
        let n = pts.len();
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            vert_faces[a as usize].push(fi);
            let e = if a < b { (a, b) } else { (b, a) };
            edge_faces.entry(e).or_default().push(fi);
            vert_edges[a as usize].insert(e);
            vert_edges[b as usize].insert(e);
        }
    }

    // 2. Edge points: interior = (v0 + v1 + f0 + f1)/4, boundary = (v0 + v1)/2.
    let mut edge_point_pos: BTreeMap<(u32, u32), [f64; 3]> = BTreeMap::new();
    let mut edge_mid_pos: BTreeMap<(u32, u32), [f64; 3]> = BTreeMap::new();
    for (&(a, b), fs) in &edge_faces {
        let pa = geo.positions[a as usize];
        let pb = geo.positions[b as usize];
        let mid = mul3(add3(pa, pb), 0.5);
        edge_mid_pos.insert((a, b), mid);
        let ep = if fs.len() == 2 {
            mul3(
                add3(add3(pa, pb), add3(face_pts[fs[0]], face_pts[fs[1]])),
                0.25,
            )
        } else {
            mid
        };
        edge_point_pos.insert((a, b), ep);
    }

    // 3. Updated original vertices.
    let mut out = GeoTable::new();
    for vi in 0..geo.point_count() {
        let p = geo.positions[vi];
        let incident_edges = &vert_edges[vi];
        let incident_faces = &vert_faces[vi];
        if incident_edges.is_empty() {
            out.add_point(p)?;
            continue;
        }
        let boundary_nbrs: Vec<u32> = incident_edges
            .iter()
            .filter(|e| edge_faces.get(e).map_or(0, Vec::len) == 1)
            .map(|&(a, b)| if a as usize == vi { b } else { a })
            .collect();

        let new_p = if !boundary_nbrs.is_empty() {
            if boundary_nbrs.len() == 2 {
                let n0 = geo.positions[boundary_nbrs[0] as usize];
                let n1 = geo.positions[boundary_nbrs[1] as usize];
                mul3(add3(add3(n0, n1), mul3(p, 6.0)), 0.125)
            } else {
                p
            }
        } else {
            let n = incident_faces.len() as f64;
            let mut f_avg = [0.0; 3];
            for &fi in incident_faces {
                f_avg = add3(f_avg, face_pts[fi]);
            }
            f_avg = mul3(f_avg, 1.0 / n);

            let mut r_avg = [0.0; 3];
            for e in incident_edges {
                if let Some(&mid) = edge_mid_pos.get(e) {
                    r_avg = add3(r_avg, mid);
                }
            }
            r_avg = mul3(r_avg, 1.0 / (incident_edges.len() as f64));
            mul3(
                add3(add3(f_avg, mul3(r_avg, 2.0)), mul3(p, n - 3.0)),
                1.0 / n,
            )
        };
        out.add_point(new_p)?;
    }

    // Add face points & edge points.
    let mut face_pt_ids = Vec::with_capacity(face_pts.len());
    for fp in face_pts {
        face_pt_ids.push(out.add_point(fp)?);
    }
    let mut edge_pt_ids: HashMap<(u32, u32), u32> = HashMap::new();
    for (e, ep) in edge_point_pos {
        edge_pt_ids.insert(e, out.add_point(ep)?);
    }

    // 4. Emit one quad per original polygon corner.
    for (fi, &pi) in poly_prims.iter().enumerate() {
        let Some(pts) = geo.prim_points(pi) else {
            continue;
        };
        let n = pts.len();
        let f_id = face_pt_ids[fi];
        for i in 0..n {
            let prev = pts[(i + n - 1) % n];
            let curr = pts[i];
            let next = pts[(i + 1) % n];
            let e_prev = if prev < curr {
                (prev, curr)
            } else {
                (curr, prev)
            };
            let e_next = if curr < next {
                (curr, next)
            } else {
                (next, curr)
            };
            if let (Some(&ep_prev), Some(&ep_next)) =
                (edge_pt_ids.get(&e_prev), edge_pt_ids.get(&e_next))
            {
                out.add_polygon(&[curr, ep_next, f_id, ep_prev])?;
            }
        }
    }
    Ok(out)
}

/// Sweep a 2D/3D cross-section polyline (`profile`) along a 3D backbone polyline (`backbone`)
/// using Double-Reflection Rotation-Minimizing Frames (Wang et al. 2008).
pub fn sweep(
    backbone: &GeoTable,
    profile: &GeoTable,
    twist_rad: f64,
    scale_start: f64,
    scale_end: f64,
    cap_ends: bool,
) -> Result<GeoTable, GeoError> {
    backbone.validate()?;
    profile.validate()?;
    let Some(path_prim) = backbone
        .prim_kinds
        .iter()
        .position(|k| matches!(k, PrimKind::Polyline { .. }))
    else {
        return Err(GeoError::InvalidParameter {
            op: "sweep",
            reason: "backbone must contain at least one polyline".to_owned(),
        });
    };
    let Some(prof_prim) = profile
        .prim_kinds
        .iter()
        .position(|k| matches!(k, PrimKind::Polyline { .. }))
    else {
        return Err(GeoError::InvalidParameter {
            op: "sweep",
            reason: "profile must contain at least one polyline".to_owned(),
        });
    };
    let path_closed = matches!(
        backbone.prim_kinds[path_prim],
        PrimKind::Polyline { closed: true }
    );
    let prof_closed = matches!(
        profile.prim_kinds[prof_prim],
        PrimKind::Polyline { closed: true }
    );
    let path_pts: Vec<[f64; 3]> = backbone
        .prim_points(path_prim)
        .unwrap_or(&[])
        .iter()
        .map(|&i| backbone.positions[i as usize])
        .collect();
    let prof_pts: Vec<[f64; 3]> = profile
        .prim_points(prof_prim)
        .unwrap_or(&[])
        .iter()
        .map(|&i| profile.positions[i as usize])
        .collect();
    if path_pts.len() < 2 || prof_pts.len() < 2 {
        return Err(GeoError::InvalidParameter {
            op: "sweep",
            reason: "backbone and profile need >= 2 points".to_owned(),
        });
    }

    let n_path = path_pts.len();
    let n_prof = prof_pts.len();

    // Compute tangents along backbone.
    let mut tangents = Vec::with_capacity(n_path);
    for i in 0..n_path {
        let dir = if path_closed {
            sub3(
                path_pts[(i + 1) % n_path],
                path_pts[(i + n_path - 1) % n_path],
            )
        } else if i == 0 {
            sub3(path_pts[1], path_pts[0])
        } else if i + 1 == n_path {
            sub3(path_pts[n_path - 1], path_pts[n_path - 2])
        } else {
            sub3(path_pts[i + 1], path_pts[i - 1])
        };
        tangents.push(try_unit3(dir).unwrap_or([0.0, 1.0, 0.0]));
    }

    // Wang et al. (2008) Double-Reflection Rotation-Minimizing Frames (r_i, s_i, t_i).
    let t0 = tangents[0];
    let ref_v = if t0[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let mut r_frame = vec![try_unit3(cross3(t0, ref_v)).unwrap_or([1.0, 0.0, 0.0])];
    let mut s_frame = vec![cross3(t0, r_frame[0])];

    for i in 0..(n_path - 1) {
        let v1 = sub3(path_pts[i + 1], path_pts[i]);
        let c1 = dot3(v1, v1);
        let (r_l, t_l) = if c1 > 1e-14 {
            let r_l = sub3(r_frame[i], mul3(v1, 2.0 * dot3(v1, r_frame[i]) / c1));
            let t_l = sub3(tangents[i], mul3(v1, 2.0 * dot3(v1, tangents[i]) / c1));
            (r_l, t_l)
        } else {
            (r_frame[i], tangents[i])
        };
        let v2 = sub3(tangents[i + 1], t_l);
        let c2 = dot3(v2, v2);
        let r_next = if c2 > 1e-14 {
            sub3(r_l, mul3(v2, 2.0 * dot3(v2, r_l) / c2))
        } else {
            r_l
        };
        let r_unit = try_unit3(sub3(
            r_next,
            mul3(tangents[i + 1], dot3(r_next, tangents[i + 1])),
        ))
        .unwrap_or(r_frame[i]);
        let s_unit = cross3(tangents[i + 1], r_unit);
        r_frame.push(r_unit);
        s_frame.push(s_unit);
    }

    let mut out = GeoTable::new();
    let mut uvs = Vec::with_capacity(n_path * n_prof);
    for i in 0..n_path {
        let u = if n_path > 1 {
            i as f64 / (n_path - 1) as f64
        } else {
            0.0
        };
        let scale = scale_start * (1.0 - u) + scale_end * u;
        let ang = twist_rad * u;
        let (sa, ca) = ang.sin_cos();
        let rx = add3(mul3(r_frame[i], ca), mul3(s_frame[i], sa));
        let sy = add3(mul3(r_frame[i], -sa), mul3(s_frame[i], ca));
        for (j, &q) in prof_pts.iter().enumerate() {
            let v = j as f64 / n_prof as f64;
            let p = add3(
                path_pts[i],
                add3(mul3(rx, q[0] * scale), mul3(sy, q[1] * scale)),
            );
            out.add_point(p)?;
            uvs.push([u, v]);
        }
    }

    let stride = n_prof as u32;
    let ring_segs = if path_closed { n_path } else { n_path - 1 };
    let prof_segs = if prof_closed { n_prof } else { n_prof - 1 };
    for i in 0..ring_segs {
        let r0 = (i as u32) * stride;
        let r1 = (((i + 1) % n_path) as u32) * stride;
        for j in 0..prof_segs {
            let c0 = j as u32;
            let c1 = ((j + 1) % n_prof) as u32;
            out.add_polygon(&[r0 + c0, r0 + c1, r1 + c1, r1 + c0])?;
        }
    }

    if cap_ends && !path_closed && prof_closed && n_prof >= 3 {
        let start_cap: Vec<u32> = (0..n_prof as u32).rev().collect();
        out.add_polygon(&start_cap)?;
        let end_base = ((n_path - 1) as u32) * stride;
        let end_cap: Vec<u32> = (0..n_prof as u32).map(|c| end_base + c).collect();
        out.add_polygon(&end_cap)?;
    }

    out.set_point_attr("uv", AttrColumn::Vec2(uvs))?;
    out.compute_normals()?;
    Ok(out)
}

/// Exact 3D Voronoi fracture by sequential half-space Sutherland–Hodgman clipping with manifold cap
/// reconstruction and surviving-interface constraint network extraction.
pub fn voronoi_fracture(
    geo: &GeoTable,
    sites: &[[f64; 3]],
    interior_group: &str,
) -> Result<FractureResult, GeoError> {
    geo.validate()?;
    if sites.is_empty() {
        return Err(GeoError::InvalidParameter {
            op: "voronoi_fracture",
            reason: "at least one Voronoi site is required".to_owned(),
        });
    }
    if geo.polygon_count() == 0 {
        return Err(GeoError::EmptyGeometry {
            op: "voronoi_fracture",
        });
    }

    #[derive(Clone)]
    struct ClipFace {
        verts: Vec<[f64; 3]>,
        inside: bool,
        neighbor: Option<usize>,
    }

    let mut base_faces = Vec::with_capacity(geo.polygon_count());
    for pi in 0..geo.prim_count() {
        if !matches!(geo.prim_kinds[pi], PrimKind::Polygon) {
            continue;
        }
        let Some(pts) = geo.prim_points(pi) else {
            continue;
        };
        base_faces.push(ClipFace {
            verts: pts.iter().map(|&idx| geo.positions[idx as usize]).collect(),
            inside: false,
            neighbor: None,
        });
    }

    type ConstraintAcc = (f64, [f64; 3], [f64; 3]);
    let mut piece_geos: Vec<GeoTable> = Vec::new();
    // Keyed by unordered (site_a < site_b) -> (area, weighted_anchor, normal_a_to_b).
    let mut constraint_acc: BTreeMap<(usize, usize), ConstraintAcc> = BTreeMap::new();
    let mut site_to_piece: HashMap<usize, i64> = HashMap::new();

    for (i, &si) in sites.iter().enumerate() {
        let mut faces = base_faces.clone();
        for (j, &sj) in sites.iter().enumerate() {
            if i == j || faces.is_empty() {
                continue;
            }
            let diff = sub3(sj, si);
            let Some(normal) = try_unit3(diff) else {
                continue;
            };
            let mid = mul3(add3(si, sj), 0.5);
            let plane_d = dot3(normal, mid);

            // Fast AABB reject: if all vertices are already strictly on the kept side, skip.
            let mut max_signed = f64::NEG_INFINITY;
            let mut min_signed = f64::INFINITY;
            for f in &faces {
                for &v in &f.verts {
                    let s = dot3(normal, v) - plane_d;
                    max_signed = max_signed.max(s);
                    min_signed = min_signed.min(s);
                }
            }
            if max_signed <= 1e-9 {
                continue;
            }
            if min_signed >= -1e-9 {
                faces.clear();
                break;
            }

            let mut next_faces = Vec::with_capacity(faces.len() + 2);
            let mut cut_segments: Vec<CutSegment> = Vec::new();

            for f in faces {
                let (clipped, segs) = clip_polygon_halfspace(&f.verts, normal, plane_d);
                if clipped.len() >= 3 {
                    next_faces.push(ClipFace {
                        verts: clipped,
                        inside: f.inside,
                        neighbor: f.neighbor,
                    });
                }
                cut_segments.extend(segs);
            }

            // Stitch cut segments into closed cap polygon(s) wound outward along +normal.
            for loop_pts in stitch_cut_loops(&cut_segments, 1e-6) {
                if loop_pts.len() >= 3 {
                    next_faces.push(ClipFace {
                        verts: loop_pts,
                        inside: true,
                        neighbor: Some(j),
                    });
                }
            }
            faces = next_faces;
        }

        if faces.is_empty() {
            continue;
        }

        let piece_id = piece_geos.len() as i64;
        site_to_piece.insert(i, piece_id);

        let mut shard = GeoTable::new();
        let mut inside_mask = Vec::with_capacity(faces.len());
        let mut outside_mask = Vec::with_capacity(faces.len());
        for f in &faces {
            let mut ring = Vec::with_capacity(f.verts.len());
            for &v in &f.verts {
                ring.push(shard.add_point(v)?);
            }
            shard.add_polygon(&ring)?;
            inside_mask.push(f.inside);
            outside_mask.push(!f.inside);

            if let Some(nbr) = f.neighbor
                && i < nbr
            {
                let (area, centroid) = polygon_area_and_centroid(&f.verts);
                if area > 1e-10 {
                    let n_ij = try_unit3(sub3(sites[nbr], si)).unwrap_or([0.0, 1.0, 0.0]);
                    let entry = constraint_acc
                        .entry((i, nbr))
                        .or_insert((0.0, [0.0; 3], n_ij));
                    entry.0 += area;
                    entry.1 = add3(entry.1, mul3(centroid, area));
                }
            }
        }

        shard.set_prim_attr("piece", AttrColumn::Int(vec![piece_id; shard.prim_count()]))?;
        shard.set_prim_group(interior_group, inside_mask)?;
        shard.set_prim_group("outside", outside_mask)?;
        let mut welded = shard.weld_points(1e-6)?;
        welded.compute_normals()?;
        piece_geos.push(welded);
    }

    let refs: Vec<&GeoTable> = piece_geos.iter().collect();
    let merged = merge(&refs)?;

    let mut constraints = Vec::new();
    for ((sa, sb), (area, weighted_c, normal)) in constraint_acc {
        if let (Some(&pa), Some(&pb)) = (site_to_piece.get(&sa), site_to_piece.get(&sb))
            && area > 1e-10
        {
            constraints.push(FractureConstraint {
                piece_a: pa,
                piece_b: pb,
                contact_area: area,
                normal,
                anchor: mul3(weighted_c, 1.0 / area),
            });
        }
    }

    Ok(FractureResult {
        geo: merged,
        piece_count: piece_geos.len(),
        constraints,
    })
}

type CutSegment = ([f64; 3], [f64; 3]);

/// Clip polygon against half-space `dot(n, x) <= plane_d`.
/// Returns `(kept_polygon, cut_segments_oriented_for_cap)` where each cut segment is oriented
/// `(enter -> exit)` so stitching yields a cap polygon wound CCW around `+n`.
fn clip_polygon_halfspace(
    verts: &[[f64; 3]],
    normal: [f64; 3],
    plane_d: f64,
) -> (Vec<[f64; 3]>, Vec<CutSegment>) {
    const EPS: f64 = 1e-9;
    let n = verts.len();
    if n < 3 {
        return (Vec::new(), Vec::new());
    }
    let dists: Vec<f64> = verts.iter().map(|&v| dot3(normal, v) - plane_d).collect();
    let mut out = Vec::with_capacity(n + 1);
    let mut exits = Vec::new();
    let mut enters = Vec::new();

    for i in 0..n {
        let j = (i + 1) % n;
        let a = verts[i];
        let b = verts[j];
        let da = dists[i];
        let db = dists[j];
        let a_in = da <= EPS;
        let b_in = db <= EPS;

        if a_in && b_in {
            out.push(b);
        } else if a_in && !b_in {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            let p = add3(mul3(a, 1.0 - t), mul3(b, t));
            out.push(p);
            exits.push(p);
        } else if !a_in && b_in {
            let t = (da / (da - db)).clamp(0.0, 1.0);
            let p = add3(mul3(a, 1.0 - t), mul3(b, t));
            out.push(p);
            out.push(b);
            enters.push(p);
        }
    }

    // Remove consecutive duplicate points.
    let mut clean: Vec<[f64; 3]> = Vec::with_capacity(out.len());
    for p in out {
        if clean.last().is_none_or(|&prev| len3(sub3(prev, p)) > 1e-8) {
            clean.push(p);
        }
    }
    if clean.len() > 1 && len3(sub3(clean[0], clean[clean.len() - 1])) <= 1e-8 {
        clean.pop();
    }

    let mut segs = Vec::new();
    let pair_count = exits.len().min(enters.len());
    for k in 0..pair_count {
        // Reversed relative to kept polygon edge (exit -> enter) => cap runs (enter -> exit).
        if len3(sub3(enters[k], exits[k])) > 1e-8 {
            segs.push((enters[k], exits[k]));
        }
    }
    (clean, segs)
}

/// Stitch directed coplanar boundary segments into closed polygon loops.
fn stitch_cut_loops(segments: &[([f64; 3], [f64; 3])], tol: f64) -> Vec<Vec<[f64; 3]>> {
    if segments.len() < 3 {
        return Vec::new();
    }
    let tol_sq = tol * tol;
    let mut used = vec![false; segments.len()];
    let mut loops = Vec::new();

    for start_idx in 0..segments.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let mut ring = vec![segments[start_idx].0, segments[start_idx].1];

        loop {
            let tail = *ring.last().unwrap_or(&segments[start_idx].1);
            let head = ring[0];
            if ring.len() >= 3 && dot3(sub3(tail, head), sub3(tail, head)) <= tol_sq {
                ring.pop();
                loops.push(ring);
                break;
            }
            let mut best: Option<(usize, f64)> = None;
            for (k, &(a, _)) in segments.iter().enumerate() {
                if used[k] {
                    continue;
                }
                let d2 = dot3(sub3(tail, a), sub3(tail, a));
                if d2 <= tol_sq && best.is_none_or(|(_, bd)| d2 < bd) {
                    best = Some((k, d2));
                }
            }
            let Some((next_k, _)) = best else {
                break;
            };
            used[next_k] = true;
            ring.push(segments[next_k].1);
        }
    }
    loops
}

fn polygon_area_and_centroid(verts: &[[f64; 3]]) -> (f64, [f64; 3]) {
    if verts.len() < 3 {
        return (0.0, [0.0; 3]);
    }
    let p0 = verts[0];
    let mut total_area = 0.0;
    let mut weighted = [0.0; 3];
    for i in 1..(verts.len() - 1) {
        let a = verts[i];
        let b = verts[i + 1];
        let area = 0.5 * len3(cross3(sub3(a, p0), sub3(b, p0)));
        let c = mul3(add3(add3(p0, a), b), 1.0 / 3.0);
        total_area += area;
        weighted = add3(weighted, mul3(c, area));
    }
    if total_area > 1e-15 {
        (total_area, mul3(weighted, 1.0 / total_area))
    } else {
        (0.0, p0)
    }
}

/// Implicit backward-Euler DEC heat-flow smoothing $(M + \Delta t L_+) u^{(c)} = M x^{(c)}$ built
/// directly on [`CotangentOperator`].
///
/// Unconditionally stable, preserves lumped-mass center of mass, satisfies the discrete maximum
/// principle, and monotonically reduces Dirichlet energy.
pub fn dec_smooth(geo: &GeoTable, dt: f64, steps: usize) -> Result<GeoTable, GeoError> {
    geo.validate()?;
    if !dt.is_finite() || dt < 0.0 {
        return Err(GeoError::InvalidParameter {
            op: "dec_smooth",
            reason: format!("dt must be finite and >= 0, got {dt}"),
        });
    }
    if dt == 0.0 || steps == 0 || geo.polygon_count() == 0 {
        return Ok(geo.clone());
    }
    let tris = geo.triangulate_point_indices();
    let op = CotangentOperator::build(&geo.positions, &tris)?;
    let n = geo.point_count();
    let mut xs: Vec<f64> = geo.positions.iter().map(|p| p[0]).collect();
    let mut ys: Vec<f64> = geo.positions.iter().map(|p| p[1]).collect();
    let mut zs: Vec<f64> = geo.positions.iter().map(|p| p[2]).collect();

    for _ in 0..steps.min(64) {
        xs = op.solve_heat_step(&xs, dt, 256, 1e-8)?;
        ys = op.solve_heat_step(&ys, dt, 256, 1e-8)?;
        zs = op.solve_heat_step(&zs, dt, 256, 1e-8)?;
    }

    let mut out = geo.clone();
    for i in 0..n {
        out.positions[i] = [xs[i], ys[i], zs[i]];
    }
    out.compute_normals()?;
    Ok(out)
}

/// Promote a numeric attribute between `Point`, `Prim`, and `Detail` classes (`AttribPromote`).
pub fn attrib_promote(
    geo: &GeoTable,
    name: &str,
    from: AttrClass,
    to: AttrClass,
    mode: PromoteMode,
) -> Result<GeoTable, GeoError> {
    geo.validate()?;
    if from == to {
        return Ok(geo.clone());
    }
    let mut out = geo.clone();
    match (from, to) {
        (AttrClass::Point, AttrClass::Prim) => {
            let Some(src) = geo.point_attrs.get(name) else {
                return Err(GeoError::InvalidParameter {
                    op: "attrib_promote",
                    reason: format!("point attribute `{name}` not found"),
                });
            };
            let mut promoted = AttrColumn::new_default(src.attr_type(), 0);
            for pi in 0..geo.prim_count() {
                let pts: Vec<usize> = geo
                    .prim_points(pi)
                    .unwrap_or(&[])
                    .iter()
                    .map(|&i| i as usize)
                    .collect();
                let val = reduce_column(src, &pts, mode);
                promoted.push_value(val)?;
            }
            out.set_prim_attr(name, promoted)?;
        }
        (AttrClass::Prim, AttrClass::Point) => {
            let Some(src) = geo.prim_attrs.get(name) else {
                return Err(GeoError::InvalidParameter {
                    op: "attrib_promote",
                    reason: format!("primitive attribute `{name}` not found"),
                });
            };
            let mut incident: Vec<Vec<usize>> = vec![Vec::new(); geo.point_count()];
            for pi in 0..geo.prim_count() {
                for &pt in geo.prim_points(pi).unwrap_or(&[]) {
                    incident[pt as usize].push(pi);
                }
            }
            let mut promoted = AttrColumn::new_default(src.attr_type(), 0);
            for list in &incident {
                let val = reduce_column(src, list, mode);
                promoted.push_value(val)?;
            }
            out.set_point_attr(name, promoted)?;
        }
        (AttrClass::Point, AttrClass::Detail) => {
            let Some(src) = geo.point_attrs.get(name) else {
                return Err(GeoError::InvalidParameter {
                    op: "attrib_promote",
                    reason: format!("point attribute `{name}` not found"),
                });
            };
            let all: Vec<usize> = (0..geo.point_count()).collect();
            out.set_detail_attr(name, reduce_column(src, &all, mode))?;
        }
        (AttrClass::Prim, AttrClass::Detail) => {
            let Some(src) = geo.prim_attrs.get(name) else {
                return Err(GeoError::InvalidParameter {
                    op: "attrib_promote",
                    reason: format!("primitive attribute `{name}` not found"),
                });
            };
            let all: Vec<usize> = (0..geo.prim_count()).collect();
            out.set_detail_attr(name, reduce_column(src, &all, mode))?;
        }
        _ => {
            return Err(GeoError::InvalidParameter {
                op: "attrib_promote",
                reason: format!("unsupported promotion {from:?} -> {to:?}"),
            });
        }
    }
    Ok(out)
}

fn reduce_column(col: &AttrColumn, indices: &[usize], mode: PromoteMode) -> AttrValue {
    if indices.is_empty() {
        return AttrValue::default_for(col.attr_type());
    }
    match col {
        AttrColumn::Float(v) => {
            let vals = indices.iter().filter_map(|&i| v.get(i).copied());
            let res = match mode {
                PromoteMode::Mean => {
                    let (s, c) = vals.fold((0.0, 0usize), |(s, c), x| (s + x, c + 1));
                    if c > 0 {
                        s / c as f64
                    } else {
                        0.0
                    }
                }
                PromoteMode::Sum => vals.sum(),
                PromoteMode::Min => vals.fold(f64::INFINITY, f64::min),
                PromoteMode::Max => vals.fold(f64::NEG_INFINITY, f64::max),
            };
            AttrValue::Float(if res.is_finite() { res } else { 0.0 })
        }
        AttrColumn::Vec2(v) => {
            let mut acc = match mode {
                PromoteMode::Min => [f64::INFINITY; 2],
                PromoteMode::Max => [f64::NEG_INFINITY; 2],
                PromoteMode::Mean | PromoteMode::Sum => [0.0; 2],
            };
            let mut count = 0usize;
            for &i in indices {
                if let Some(&x) = v.get(i) {
                    count += 1;
                    for c in 0..2 {
                        acc[c] = match mode {
                            PromoteMode::Mean | PromoteMode::Sum => acc[c] + x[c],
                            PromoteMode::Min => acc[c].min(x[c]),
                            PromoteMode::Max => acc[c].max(x[c]),
                        };
                    }
                }
            }
            if mode == PromoteMode::Mean && count > 0 {
                acc[0] /= count as f64;
                acc[1] /= count as f64;
            }
            AttrValue::Vec2(acc)
        }
        AttrColumn::Vec3(v) => {
            let mut acc = match mode {
                PromoteMode::Min => [f64::INFINITY; 3],
                PromoteMode::Max => [f64::NEG_INFINITY; 3],
                PromoteMode::Mean | PromoteMode::Sum => [0.0; 3],
            };
            let mut count = 0usize;
            for &i in indices {
                if let Some(&x) = v.get(i) {
                    count += 1;
                    for c in 0..3 {
                        acc[c] = match mode {
                            PromoteMode::Mean | PromoteMode::Sum => acc[c] + x[c],
                            PromoteMode::Min => acc[c].min(x[c]),
                            PromoteMode::Max => acc[c].max(x[c]),
                        };
                    }
                }
            }
            if mode == PromoteMode::Mean && count > 0 {
                for slot in &mut acc {
                    *slot /= count as f64;
                }
            }
            AttrValue::Vec3(acc)
        }
        AttrColumn::Vec4(v) => {
            let mut acc = match mode {
                PromoteMode::Min => [f64::INFINITY; 4],
                PromoteMode::Max => [f64::NEG_INFINITY; 4],
                PromoteMode::Mean | PromoteMode::Sum => [0.0; 4],
            };
            let mut count = 0usize;
            for &i in indices {
                if let Some(&x) = v.get(i) {
                    count += 1;
                    for c in 0..4 {
                        acc[c] = match mode {
                            PromoteMode::Mean | PromoteMode::Sum => acc[c] + x[c],
                            PromoteMode::Min => acc[c].min(x[c]),
                            PromoteMode::Max => acc[c].max(x[c]),
                        };
                    }
                }
            }
            if mode == PromoteMode::Mean && count > 0 {
                for slot in &mut acc {
                    *slot /= count as f64;
                }
            }
            AttrValue::Vec4(acc)
        }
        AttrColumn::Int(v) => {
            let vals = indices.iter().filter_map(|&i| v.get(i).copied());
            let res = match mode {
                PromoteMode::Mean => {
                    let (s, c) = vals.fold((0i128, 0i128), |(s, c), x| (s + x as i128, c + 1));
                    if c > 0 {
                        (s / c) as i64
                    } else {
                        0
                    }
                }
                PromoteMode::Sum => vals.fold(0i64, i64::saturating_add),
                PromoteMode::Min => vals.min().unwrap_or(0),
                PromoteMode::Max => vals.max().unwrap_or(0),
            };
            AttrValue::Int(res)
        }
    }
}

/// Tag primitives whose centroids fall inside axis-aligned box `[min, max]` into `group`.
pub fn group_by_bounds(
    geo: &GeoTable,
    group: &str,
    min: [f64; 3],
    max: [f64; 3],
) -> Result<GeoTable, GeoError> {
    geo.validate()?;
    let mut out = geo.clone();
    let mut mask = vec![false; out.prim_count()];
    for (pi, slot) in mask.iter_mut().enumerate() {
        if let Some(c) = out.prim_centroid(pi) {
            *slot = c[0] >= min[0]
                && c[0] <= max[0]
                && c[1] >= min[1]
                && c[1] <= max[1]
                && c[2] >= min[2]
                && c[2] <= max[2];
        }
    }
    out.set_prim_group(group, mask)?;
    Ok(out)
}

/// Delete primitives in `group` (or keep only `group` when `invert == true`).
pub fn delete_by_group(geo: &GeoTable, group: &str, invert: bool) -> Result<GeoTable, GeoError> {
    geo.validate()?;
    let Some(mask) = geo.prim_groups.get(group) else {
        return Err(GeoError::InvalidParameter {
            op: "delete_by_group",
            reason: format!("primitive group `{group}` not found"),
        });
    };
    let kept: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(pi, &in_group)| {
            let keep = if invert { in_group } else { !in_group };
            keep.then_some(pi)
        })
        .collect();
    geo.extract_prims(&kept)
}

/// Houdini KineFX-style proximity bone capture SOP: writes `"bone_indices"` and `"bone_weights"`
/// point attributes on a clone of `geo` from `skeleton`'s rest bone segments.
pub fn bone_capture_proximity(
    geo: &GeoTable,
    skeleton: &crate::skel::Skeleton,
    falloff: f64,
) -> Result<GeoTable, GeoError> {
    geo.validate()?;
    skeleton.validate()?;
    let mut out = geo.clone();
    skeleton.bind_geo_proximity(&mut out, falloff)?;
    Ok(out)
}

/// Houdini KineFX-style Dual-Quaternion Skinning (DQS) deformation SOP: deforms `rest_geo` by
/// `skeleton` at generalized pose `q`, optionally solving multi-end-effector DLS Full-Body IK
/// targets first.
pub fn bone_deform_dqs(
    rest_geo: &GeoTable,
    skeleton: &crate::skel::Skeleton,
    q: &[f64],
    ik_targets: &[crate::skel::IkTarget],
    ik_iters: usize,
) -> Result<(GeoTable, Vec<f64>, Option<crate::skel::IkReport>), GeoError> {
    rest_geo.validate()?;
    skeleton.validate()?;
    let mut solved_q = if q.len() == skeleton.dof_count() {
        q.to_vec()
    } else {
        let mut padded = skeleton.zero_q();
        let n = padded.len().min(q.len());
        padded[..n].copy_from_slice(&q[..n]);
        padded
    };
    let report = if !ik_targets.is_empty() {
        Some(skeleton.solve_ik_dls(ik_targets, &mut solved_q, ik_iters.max(1), 0.05, 1e-5)?)
    } else {
        None
    };
    let deformed = skeleton.skin_geo_dqs(rest_geo, &solved_q)?;
    Ok((deformed, solved_q, report))
}
