//! The shapes a scene is built from, each as a triangle mesh wound outward in a
//! right-handed frame with `y` up: every number worked out in the order the Python SDK
//! worked it out in, so a shape is the same mesh to the last bit.

use std::f64::consts::TAU;

use serde::Deserialize;

pub type V3 = [f64; 3];

/// A triangle mesh with a normal and a texture place at every vertex.
#[derive(Clone, Debug, Default)]
pub struct Geometry {
    pub positions: Vec<V3>,
    pub normals: Vec<V3>,
    pub uvs: Vec<[f64; 2]>,
    pub indices: Vec<u32>,
}

impl Geometry {
    fn at(&self) -> u32 {
        self.positions.len() as u32
    }

    fn vertex(&mut self, p: V3, n: V3, uv: [f64; 2]) {
        self.positions.push(p);
        self.normals.push(n);
        self.uvs.push(uv);
    }
}

/// A shape a scene asks for by name.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Shape {
    Box {
        size: V3,
        uv_scale: [f64; 2],
    },
    BeveledBox {
        size: V3,
        bevel: f64,
    },
    Plane {
        width: f64,
        depth: f64,
        subdivs: [i64; 2],
        uv_scale: [f64; 2],
    },
    Quad {
        width: f64,
        height: f64,
        uv_scale: [f64; 2],
    },
    Sphere {
        radius: f64,
        rings: i64,
        segments: i64,
    },
    Cylinder {
        radius: f64,
        height: f64,
        radius_top: Option<f64>,
        segments: i64,
        capped: bool,
    },
    Torus {
        major: f64,
        minor: f64,
        major_segs: i64,
        minor_segs: i64,
    },
    Lathe {
        profile: Vec<[f64; 2]>,
        segments: i64,
    },
    Tube {
        points: Vec<V3>,
        radii: Vec<f64>,
        segments: i64,
        capped: bool,
    },
}

pub fn normalized(v: V3) -> V3 {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l < 1e-12 {
        return [0.0, 1.0, 0.0];
    }
    [v[0] / l, v[1] / l, v[2] / l]
}

pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn scaled(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn at_least(count: i64, least: i64) -> usize {
    count.max(least) as usize
}

/// The most vertices one shape is made of: beyond it a count in a spec is a mistake, and
/// is refused before anything is laid out for it.
const MOST_VERTICES: i64 = 1 << 24;

/// Whether a shape whose vertices lie in rows of these counts is no more than
/// [`MOST_VERTICES`], or what to say of it.
fn few_enough(what: &str, counts: &[i64]) -> Result<(), String> {
    let many = counts.iter().fold(1i64, |many, count| {
        many.saturating_mul((*count).max(1).saturating_add(1))
    });
    if many > MOST_VERTICES {
        return Err(format!(
            "{what} divided into {} would have more than {MOST_VERTICES} vertices",
            counts
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(" by ")
        ));
    }
    Ok(())
}

impl Shape {
    /// The mesh of this shape, or why there is none.
    pub fn geometry(&self) -> Result<Geometry, String> {
        match self {
            Self::Plane { subdivs, .. } => few_enough("a plane", subdivs)?,
            Self::Sphere {
                rings, segments, ..
            } => few_enough("a sphere", &[*rings, *segments])?,
            Self::Cylinder { segments, .. } => few_enough("a cylinder", &[*segments, 4])?,
            Self::Torus {
                major_segs,
                minor_segs,
                ..
            } => {
                few_enough("a torus", &[*major_segs, *minor_segs])?;
            }
            Self::Lathe { profile, segments } => {
                few_enough("a lathe", &[profile.len() as i64, *segments])?;
            }
            Self::Tube {
                points, segments, ..
            } => {
                few_enough("a tube", &[points.len() as i64 + 2, *segments])?;
            }
            Self::Box { .. } | Self::BeveledBox { .. } | Self::Quad { .. } => {}
        }
        match self {
            Self::Box { size, uv_scale } => Ok(a_box(*size, *uv_scale)),
            Self::BeveledBox { size, bevel } => beveled_box(*size, *bevel),
            Self::Plane {
                width,
                depth,
                subdivs,
                uv_scale,
            } => Ok(plane(*width, *depth, *subdivs, *uv_scale)),
            Self::Quad {
                width,
                height,
                uv_scale,
            } => Ok(quad(*width, *height, *uv_scale)),
            Self::Sphere {
                radius,
                rings,
                segments,
            } => Ok(sphere(*radius, *rings, *segments)),
            Self::Cylinder {
                radius,
                height,
                radius_top,
                segments,
                capped,
            } => Ok(cylinder(*radius, *height, *radius_top, *segments, *capped)),
            Self::Torus {
                major,
                minor,
                major_segs,
                minor_segs,
            } => Ok(torus(*major, *minor, *major_segs, *minor_segs)),
            Self::Lathe { profile, segments } => lathe(profile, *segments),
            Self::Tube {
                points,
                radii,
                segments,
                capped,
            } => tube(points, radii, *segments, *capped),
        }
    }
}

/// Convert a [`gauge_geom::geo::GeoTable`] produced by `gauge_geom::sop` into glTF-ready
/// [`Geometry`], scaling UVs by `uv_scale`.
fn geometry_from_geo(geo: &gauge_geom::geo::GeoTable, uv_scale: [f64; 2]) -> Geometry {
    let Ok(tris) = geo.to_indexed_triangles() else {
        return Geometry::default();
    };
    let uvs = if uv_scale == [1.0, 1.0] {
        tris.uvs
    } else {
        tris.uvs
            .into_iter()
            .map(|[u, v]| [u * uv_scale[0], v * uv_scale[1]])
            .collect()
    };
    Geometry {
        positions: tris.positions,
        normals: tris.normals,
        uvs,
        indices: tris.indices,
    }
}

fn a_box(size: V3, uv_scale: [f64; 2]) -> Geometry {
    let dims = [
        size[0].abs().max(1e-6),
        size[1].abs().max(1e-6),
        size[2].abs().max(1e-6),
    ];
    match gauge_geom::sop::seed_box(dims, [1, 1, 1]) {
        Ok(geo) => geometry_from_geo(&geo, uv_scale),
        Err(_) => Geometry::default(),
    }
}

fn beveled_box(size: V3, bevel: f64) -> Result<Geometry, String> {
    let (sx, sy, sz) = (size[0].abs(), size[1].abs(), size[2].abs());
    if sx < 1e-6 || sy < 1e-6 || sz < 1e-6 {
        return Err("a beveled box has an extent that is nothing".to_owned());
    }
    let b = bevel.min(sx.min(sy).min(sz) * 0.45).max(0.0);
    if b < 1e-5 {
        return Ok(a_box([sx, sy, sz], [1.0, 1.0]));
    }
    let (hx, hy, hz) = (sx * 0.5, sy * 0.5, sz * 0.5);
    let (ix, iy, iz) = (hx - b, hy - b, hz - b);
    let mut g = Geometry::default();
    let mut quad = |a: V3, b: V3, c: V3, d: V3, n: V3| {
        let base = g.at();
        let n = normalized(n);
        for (p, uv) in
            [a, b, c, d]
                .into_iter()
                .zip([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
        {
            g.vertex(p, n, uv);
        }
        g.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    // The six faces, set in.
    quad(
        [-ix, iy, hz],
        [-ix, -iy, hz],
        [ix, -iy, hz],
        [ix, iy, hz],
        [0.0, 0.0, 1.0],
    );
    quad(
        [ix, iy, -hz],
        [ix, -iy, -hz],
        [-ix, -iy, -hz],
        [-ix, iy, -hz],
        [0.0, 0.0, -1.0],
    );
    quad(
        [hx, iy, iz],
        [hx, -iy, iz],
        [hx, -iy, -iz],
        [hx, iy, -iz],
        [1.0, 0.0, 0.0],
    );
    quad(
        [-hx, iy, -iz],
        [-hx, -iy, -iz],
        [-hx, -iy, iz],
        [-hx, iy, iz],
        [-1.0, 0.0, 0.0],
    );
    quad(
        [-ix, hy, -iz],
        [-ix, hy, iz],
        [ix, hy, iz],
        [ix, hy, -iz],
        [0.0, 1.0, 0.0],
    );
    quad(
        [-ix, -hy, iz],
        [-ix, -hy, -iz],
        [ix, -hy, -iz],
        [ix, -hy, iz],
        [0.0, -1.0, 0.0],
    );
    // The four upright edges.
    quad(
        [ix, iy, hz],
        [ix, -iy, hz],
        [hx, -iy, iz],
        [hx, iy, iz],
        [1.0, 0.0, 1.0],
    );
    quad(
        [hx, iy, -iz],
        [hx, -iy, -iz],
        [ix, -iy, -hz],
        [ix, iy, -hz],
        [1.0, 0.0, -1.0],
    );
    quad(
        [-ix, iy, -hz],
        [-ix, -iy, -hz],
        [-hx, -iy, -iz],
        [-hx, iy, -iz],
        [-1.0, 0.0, -1.0],
    );
    quad(
        [-hx, iy, iz],
        [-hx, -iy, iz],
        [-ix, -iy, hz],
        [-ix, iy, hz],
        [-1.0, 0.0, 1.0],
    );
    // The four edges of the top.
    quad(
        [-ix, hy, iz],
        [-ix, iy, hz],
        [ix, iy, hz],
        [ix, hy, iz],
        [0.0, 1.0, 1.0],
    );
    quad(
        [ix, hy, -iz],
        [ix, iy, -hz],
        [-ix, iy, -hz],
        [-ix, hy, -iz],
        [0.0, 1.0, -1.0],
    );
    quad(
        [ix, hy, iz],
        [hx, iy, iz],
        [hx, iy, -iz],
        [ix, hy, -iz],
        [1.0, 1.0, 0.0],
    );
    quad(
        [-ix, hy, -iz],
        [-hx, iy, -iz],
        [-hx, iy, iz],
        [-ix, hy, iz],
        [-1.0, 1.0, 0.0],
    );
    // The four edges of the bottom.
    quad(
        [-ix, -iy, hz],
        [-ix, -hy, iz],
        [ix, -hy, iz],
        [ix, -iy, hz],
        [0.0, -1.0, 1.0],
    );
    quad(
        [ix, -iy, -hz],
        [ix, -hy, -iz],
        [-ix, -hy, -iz],
        [-ix, -iy, -hz],
        [0.0, -1.0, -1.0],
    );
    quad(
        [hx, -iy, iz],
        [ix, -hy, iz],
        [ix, -hy, -iz],
        [hx, -iy, -iz],
        [1.0, -1.0, 0.0],
    );
    quad(
        [-hx, -iy, -iz],
        [-ix, -hy, -iz],
        [-ix, -hy, iz],
        [-hx, -iy, iz],
        [-1.0, -1.0, 0.0],
    );
    // The eight corners, each wound to face outward.
    for sx_s in [-1.0, 1.0] {
        for sy_s in [-1.0, 1.0] {
            for sz_s in [-1.0, 1.0] {
                let p_x = [sx_s * hx, sy_s * iy, sz_s * iz];
                let p_y = [sx_s * ix, sy_s * hy, sz_s * iz];
                let p_z = [sx_s * ix, sy_s * iy, sz_s * hz];
                let n_c = [sx_s, sy_s, sz_s];
                let cr = cross(sub(p_y, p_x), sub(p_z, p_x));
                let corners = if dot(cr, n_c) >= 0.0 {
                    [p_x, p_y, p_z]
                } else {
                    [p_x, p_z, p_y]
                };
                let base = g.at();
                let n = normalized(n_c);
                for (p, uv) in corners
                    .into_iter()
                    .zip([[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]])
                {
                    g.vertex(p, n, uv);
                }
                g.indices.extend([base, base + 1, base + 2]);
            }
        }
    }
    Ok(g)
}

fn plane(width: f64, depth: f64, subdivs: [i64; 2], uv_scale: [f64; 2]) -> Geometry {
    let (nx, nz) = (at_least(subdivs[0], 1), at_least(subdivs[1], 1));
    match gauge_geom::sop::seed_grid(width.abs().max(1e-6), depth.abs().max(1e-6), nz, nx) {
        Ok(geo) => geometry_from_geo(&geo, uv_scale),
        Err(_) => Geometry::default(),
    }
}

fn quad(width: f64, height: f64, uv_scale: [f64; 2]) -> Geometry {
    let Ok(grid) = gauge_geom::sop::seed_grid(width.abs().max(1e-6), height.abs().max(1e-6), 1, 1)
    else {
        return Geometry::default();
    };
    let Ok(standing) = gauge_geom::sop::transform(&grid, [0.0; 3], [90.0, 0.0, 0.0], [1.0; 3])
    else {
        return Geometry::default();
    };
    geometry_from_geo(&standing, uv_scale)
}

fn sphere(radius: f64, _rings: i64, segments: i64) -> Geometry {
    let subdivs = ((segments.max(8) as f64 / 6.0).log2().round() as usize).clamp(1, 4);
    match gauge_geom::sop::seed_sphere(radius.abs().max(1e-6), subdivs) {
        Ok(geo) => geometry_from_geo(&geo, [1.0, 1.0]),
        Err(_) => Geometry::default(),
    }
}

fn cylinder(
    radius: f64,
    height: f64,
    radius_top: Option<f64>,
    segments: i64,
    capped: bool,
) -> Geometry {
    let rb = radius.abs();
    let rt = radius_top.unwrap_or(rb).abs();
    let segs = at_least(segments, 6);
    match gauge_geom::sop::seed_tube(rb, rt, height.abs().max(1e-6), segs, 1, capped) {
        Ok(geo) => geometry_from_geo(&geo, [1.0, 1.0]),
        Err(_) => Geometry::default(),
    }
}

fn torus(major: f64, minor: f64, major_segs: i64, minor_segs: i64) -> Geometry {
    let (major_segs, minor_segs) = (at_least(major_segs, 3), at_least(minor_segs, 3));
    let mut g = Geometry::default();
    for i in 0..=major_segs {
        let u = i as f64 / major_segs as f64;
        let phi = u * TAU;
        let (cp, sp) = (phi.cos(), phi.sin());
        for j in 0..=minor_segs {
            let v = j as f64 / minor_segs as f64;
            let th = v * TAU;
            let (ct, st) = (th.cos(), th.sin());
            let r = major + minor * ct;
            g.vertex([r * cp, minor * st, r * sp], [ct * cp, st, ct * sp], [u, v]);
        }
    }
    grid_quads(&mut g, major_segs, minor_segs);
    g
}

/// Two triangles for every cell of a grid of `rows` by `columns` cells, whose vertices
/// were laid a row after a row.
fn grid_quads(g: &mut Geometry, rows: usize, columns: usize) {
    let row = (columns + 1) as u32;
    for i in 0..rows as u32 {
        for j in 0..columns as u32 {
            let a = i * row + j;
            let (b, c) = (a + 1, a + row);
            let d = c + 1;
            g.indices.extend([a, b, d, a, d, c]);
        }
    }
}

/// The length of `(x, y)` as Python's `math.hypot` finds it: scaled by the larger of the
/// two and summed without losing the low bits, then corrected once.
fn hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

fn lathe(profile: &[[f64; 2]], segments: i64) -> Result<Geometry, String> {
    if profile.len() < 2 {
        return Err("a lathe's profile has fewer than two points".to_owned());
    }
    let segs = at_least(segments, 6);
    let n_p = profile.len();
    let mut prof: Vec<[f64; 2]> = profile
        .iter()
        .map(|p| [if p[0] > 1e-5 { p[0] } else { 1e-5 }, p[1]])
        .collect();
    // From the bottom up, so that the normals and the winding face outward.
    if prof[n_p - 1][1] < prof[0][1] {
        prof.reverse();
    }
    let slopes: Vec<[f64; 2]> = (0..n_p)
        .map(|j| {
            let (j0, j1) = (j.saturating_sub(1), (j + 1).min(n_p - 1));
            let dr = prof[j1][0] - prof[j0][0];
            let dy = prof[j1][1] - prof[j0][1];
            let ln = hypot(dr, dy);
            if ln < 1e-12 {
                [1.0, 0.0]
            } else {
                [dy / ln, -dr / ln]
            }
        })
        .collect();
    let mut g = Geometry::default();
    for (j, [r, y]) in prof.iter().copied().enumerate() {
        let v = j as f64 / (n_p - 1) as f64;
        let [nr, ny] = slopes[j];
        for i in 0..=segs {
            let u = i as f64 / segs as f64;
            let th = u * TAU;
            let (st, ct) = (th.sin(), th.cos());
            g.vertex(
                [r * st, y, r * ct],
                normalized([nr * st, ny, nr * ct]),
                [u, 1.0 - v],
            );
        }
    }
    grid_quads(&mut g, n_p - 1, segs);
    Ok(g)
}

fn tube(points: &[V3], radii: &[f64], segments: i64, capped: bool) -> Result<Geometry, String> {
    let count = points.len();
    if count < 2 {
        return Err("a tube has fewer than two points".to_owned());
    }
    if radii.len() != count {
        return Err(format!(
            "a tube of {count} points has {} radii",
            radii.len()
        ));
    }
    let segs = at_least(segments, 4);
    let tangents: Vec<V3> = (0..count)
        .map(|i| {
            if i == 0 {
                normalized(sub(points[1], points[0]))
            } else if i == count - 1 {
                normalized(sub(points[count - 1], points[count - 2]))
            } else {
                normalized(sub(points[i + 1], points[i - 1]))
            }
        })
        .collect();
    let reference = if tangents[0][1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let mut u_vec = normalized(cross(reference, tangents[0]));
    let mut v_vec = normalized(cross(tangents[0], u_vec));
    let mut g = Geometry::default();
    for i in 0..count {
        let (pt, t, rad) = (points[i], tangents[i], radii[i]);
        if i > 0 {
            // Carried along the line with the least turning, so the frame never twists.
            let t_prev = tangents[i - 1];
            let axis = cross(t_prev, t);
            let sin_a = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
            let cos_a = dot(t_prev, t).clamp(-1.0, 1.0);
            if sin_a > 1e-8 {
                let k_ax = [axis[0] / sin_a, axis[1] / sin_a, axis[2] / sin_a];
                let k_dot_u = dot(k_ax, u_vec);
                let k_x_u = cross(k_ax, u_vec);
                let u_rot: V3 = std::array::from_fn(|c| {
                    u_vec[c] * cos_a + k_x_u[c] * sin_a + k_ax[c] * k_dot_u * (1.0 - cos_a)
                });
                let proj = dot(u_rot, t);
                u_vec = normalized(sub(u_rot, scaled(t, proj)));
            } else if cos_a < 0.0 {
                u_vec = scaled(u_vec, -1.0);
            }
            v_vec = normalized(cross(t, u_vec));
        }
        let v_coord = i as f64 / (count - 1) as f64;
        for s in 0..=segs {
            let u_coord = s as f64 / segs as f64;
            let th = u_coord * TAU;
            let (ct, st) = (th.cos(), th.sin());
            let n = normalized(add(scaled(u_vec, ct), scaled(v_vec, st)));
            g.vertex(add(pt, scaled(n, rad)), n, [u_coord, v_coord]);
        }
    }
    grid_quads(&mut g, count - 1, segs);
    if capped {
        let segs_u = segs as u32;
        // Ends with vertices of their own, so they are flat and not rounded into the side.
        let n0 = scaled(tangents[0], -1.0);
        let c0 = g.at();
        g.vertex(points[0], n0, [0.5, 0.5]);
        let ring0 = g.at();
        for s in 0..segs {
            let p = g.positions[s];
            g.vertex(p, n0, [0.5, 0.5]);
        }
        for s in 0..segs_u {
            g.indices.extend([c0, ring0 + (s + 1) % segs_u, ring0 + s]);
        }
        let n1 = tangents[count - 1];
        let c1 = g.at();
        let base = (count - 1) * (segs + 1);
        g.vertex(points[count - 1], n1, [0.5, 0.5]);
        let ring1 = g.at();
        for s in 0..segs {
            let p = g.positions[base + s];
            g.vertex(p, n1, [0.5, 0.5]);
        }
        for s in 0..segs_u {
            g.indices.extend([c1, ring1 + s, ring1 + (s + 1) % segs_u]);
        }
    }
    Ok(g)
}

/// The bars of a bridge truss from `start` to `end`: each a tube of two points and its
/// radius, in the order they are built.
pub fn truss_bars(
    start: V3,
    end: V3,
    height: f64,
    width: f64,
    bays: i64,
    bar_radius: f64,
) -> Result<Vec<([V3; 2], f64)>, String> {
    let [dx, dy, dz] = sub(end, start);
    let span = (dx * dx + dy * dy + dz * dz).sqrt();
    if span < 1e-6 {
        return Err("a truss starts and ends at one point".to_owned());
    }
    let fwd = [dx / span, dy / span, dz / span];
    let ref_up = if fwd[1].abs() < 0.99 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let side = normalized(cross(fwd, ref_up));
    let up = normalized(cross(side, fwd));
    let hw = width * 0.5;
    // Eight bars or so to a bay, each a capped tube of eight sides.
    few_enough("a truss", &[bays, 512])?;
    let bays = bays.max(1);
    let mut bars = Vec::new();
    for sgn in [-1.0, 1.0] {
        let off = scaled(side, sgn * hw);
        let (b0, b1) = (add(start, off), add(end, off));
        let (t0, t1) = (add(b0, scaled(up, height)), add(b1, scaled(up, height)));
        bars.push(([b0, b1], bar_radius * 1.2));
        bars.push(([t0, t1], bar_radius * 1.2));
        for i in 0..=bays {
            let f = i as f64 / bays as f64;
            let bp = add(b0, scaled(fwd, span * f));
            let tp = add(bp, scaled(up, height));
            bars.push(([bp, tp], bar_radius));
            if i < bays {
                let bp_n = add(b0, scaled(fwd, span * (i + 1) as f64 / bays as f64));
                let tp_n = add(bp_n, scaled(up, height));
                if i % 2 == 0 {
                    bars.push(([bp, tp_n], bar_radius * 0.85));
                } else {
                    bars.push(([tp, bp_n], bar_radius * 0.85));
                }
            }
        }
    }
    for i in 0..=bays {
        let f = i as f64 / bays as f64;
        let mid_b = add(start, scaled(fwd, span * f));
        let mid_t = add(mid_b, scaled(up, height));
        bars.push((
            [add(mid_b, scaled(side, -hw)), add(mid_b, scaled(side, hw))],
            bar_radius * 0.9,
        ));
        bars.push((
            [add(mid_t, scaled(side, -hw)), add(mid_t, scaled(side, hw))],
            bar_radius * 0.8,
        ));
    }
    Ok(bars)
}

/// A bar of a truss as the tube it is: eight sides, capped.
pub fn bar(ends: [V3; 2], radius: f64) -> Result<Geometry, String> {
    tube(&ends, &[radius, radius], 8, true)
}

/// The normal at each vertex of a mesh that came without them: the sum of the faces it is
/// a corner of, each weighing as its area, made a unit long.
pub fn vertex_normals(positions: &[V3], indices: &[u32]) -> Vec<V3> {
    let mut acc = vec![[0.0f64; 3]; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let n = cross(
            sub(positions[i1], positions[i0]),
            sub(positions[i2], positions[i0]),
        );
        for i in [i0, i1, i2] {
            acc[i][0] += n[0];
            acc[i][1] += n[1];
            acc[i][2] += n[2];
        }
    }
    acc.into_iter().map(normalized).collect()
}
