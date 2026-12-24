//! One-way contact of a soft surface with rigid shapes.
//!
//! After a tick's elastic solve, every free vertex found inside an obstacle (or nearer to it
//! than the obstacle's `margin`) is moved to the nearest point of the obstacle's offset surface,
//! and its velocity is taken from where it ended, without the outward speed the correction of
//! its depth alone would give it ([`project_obstacles`]). This is the position projection of a
//! unilateral contact constraint (Müller et al. 2007, *Position Based Dynamics*; the collision
//! constraint of Bouaziz et al. 2014, *Projective Dynamics*, applied after the global step in
//! place of inside it). Friction is the position-level Coulomb rule of Macklin et al. 2014
//! (*Unified Particle Physics for Real-Time Applications*, eq. 24): the tangential slide of the
//! vertex against the obstacle over the tick is removed whole when it is shorter than
//! `friction * depth`, and shortened by that much otherwise.
//!
//! A vertex is tested along its whole path over the tick, not only where it ended: the segment
//! from where the tick found it, in the shape's frame of one tick earlier, to where the solve
//! left it, in the shape's frame now. A vertex whose segment enters a sphere, a box or a mesh
//! face from outside is kept on the side it came from, so a free vertex never crosses one of
//! them whose motion relative to it over the tick is a translation, however fast and however
//! thin the shape (a half-space has no far side to reach). The segment is the chord of the
//! true relative path: when the shape turns by `w` a second about a point `r` away from the
//! vertex, the path bows away from it by `O(w^2 dt^2 r)`, and a shape thinner than that, or the
//! rim of one, can still pass a vertex. That case is not guaranteed.
//!
//! Vertices alone leave the faces between them open to anything smaller than a face: the
//! corner of a box, a ball smaller than an edge. So the centre of each sphere and the eight
//! corners of each box are also kept off the faces: where one is nearer to a triangle than it
//! may be (the sphere's radius and the margin; the margin), the triangle's three vertices are
//! moved by the position correction of the point-triangle distance constraint of Müller et al.
//! 2007, section 4.3: vertex `i` by `w_i b_i / sum_j w_j b_j^2` of the missing distance, where
//! `b` are the barycentric coordinates of the triangle's nearest point and `w` the inverse
//! masses (none for a pinned vertex). A centre or corner that went through a face over the tick
//! is put back on the side it came from. That crossing is found with the point taken to move in
//! a straight line in the triangle's own coordinates, which is exact for a triangle that only
//! translates and an approximation for one that turns or stretches. The rounds of face
//! corrections are no more than [`MAX_SWEEPS`], and the vertices they move are tested against
//! the shapes again after each, so the vertex contact always has the last word: a face may be
//! left nearer than its gap where the two disagree, a vertex is not left inside a shape. A box's
//! edges are not tested against the cloth's edges: a fold of cloth can still hang across the
//! edge of a box between two of its corners.
//!
//! The surface never pushes back: an obstacle's motion is given, not solved for.

use crate::solver::closest_point_on_triangle;
use crate::surface::{SurfaceMeshSpec, SurfaceState};
use crate::world::{Collider, TriangleMeshCollider};

type V3 = [f64; 3];

/// Rounds of projection over all obstacles a tick runs at most for a vertex, and rounds of
/// corrections of the faces. A vertex one obstacle moves into another is taken out again by the
/// next round.
const MAX_SWEEPS: usize = 4;

/// A vertex nearer than this to where it would be put is left alone, so one that already rests
/// on an obstacle is not a contact again in every round.
const SKIN: f64 = 1e-12;

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scaled(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// A rigid shape a soft surface cannot enter, placed in the surface's own space for one tick.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceObstacle {
    /// The shape, in its own space: a sphere or a box about the origin, a half-space, or a
    /// triangle mesh.
    pub collider: Collider,
    /// The rotation (rows) that takes the shape's space to the surface's.
    pub rot: [[f64; 3]; 3],
    /// The translation that follows `rot`.
    pub trans: [f64; 3],
    /// Coulomb friction coefficient of the contact, `>= 0`.
    pub friction: f64,
    /// How far outside the shape a vertex is kept, `>= 0`.
    pub margin: f64,
    /// `false` leaves the obstacle out of the tick (a body that has not spawned yet).
    pub active: bool,
}

/// Where a vertex goes to leave a shape: the point, the unit normal there, and how far the
/// vertex was inside the offset surface, all in the shape's space.
struct Exit {
    point: V3,
    normal: V3,
    depth: f64,
}

/// A vertex taken out of an obstacle, in the surface's space: where it was put, the unit
/// normal of the obstacle there, and how far along that normal the obstacle's own motion over
/// the tick carried the point of it the vertex met.
struct Contact {
    point: V3,
    normal: V3,
    carried: f64,
}

impl SurfaceObstacle {
    pub(crate) fn is_valid(&self) -> bool {
        let shape = match &self.collider {
            Collider::Sphere { radius } => radius.is_finite() && *radius >= 0.0,
            Collider::Plane { normal, offset } => {
                normal.iter().all(|v| v.is_finite()) && offset.is_finite()
            }
            Collider::Box { half_extents } => half_extents.iter().all(|v| v.is_finite()),
            Collider::Capsule { radius, length } => {
                radius.is_finite() && *radius >= 0.0 && length.is_finite() && *length >= 0.0
            }
            Collider::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            } => {
                outer_radius.is_finite()
                    && *outer_radius > 0.0
                    && inner_radius.is_finite()
                    && *inner_radius >= 0.0
                    && height.is_finite()
                    && *height > 0.0
                    && bottom_thickness.is_finite()
                    && *bottom_thickness > 0.0
            }
            Collider::TriangleMesh(_) | Collider::SignedDistanceField(_) => true,
            Collider::ConvexHull {
                bounding_radius, ..
            } => bounding_radius.is_finite() && *bounding_radius >= 0.0,
            Collider::Compound(_) => true,
        };
        shape
            && self
                .rot
                .iter()
                .flatten()
                .chain(&self.trans)
                .all(|v| v.is_finite())
            && self.friction.is_finite()
            && self.friction >= 0.0
            && self.margin.is_finite()
            && self.margin >= 0.0
    }

    #[inline]
    fn to_shape(&self, p: V3) -> V3 {
        let d = sub(p, self.trans);
        [0, 1, 2]
            .map(|col| self.rot[0][col] * d[0] + self.rot[1][col] * d[1] + self.rot[2][col] * d[2])
    }

    #[inline]
    fn turned(&self, v: V3) -> V3 {
        [0, 1, 2].map(|row| dot(self.rot[row], v))
    }

    #[inline]
    fn to_surface(&self, p: V3) -> V3 {
        add(self.turned(p), self.trans)
    }

    /// Signed distance of the point `p` (surface space) from the shape: negative inside.
    /// `None` for a triangle mesh, which has no inside.
    pub fn clearance(&self, p: [f64; 3]) -> Option<f64> {
        let l = self.to_shape(p);
        match &self.collider {
            Collider::Sphere { radius } => Some(dot(l, l).sqrt() - radius),
            Collider::Plane { normal, offset } => Some(dot(l, *normal) - offset),
            Collider::Box { half_extents } => {
                let q = [0, 1, 2].map(|k| l[k].abs() - half_extents[k]);
                let outside = q.map(|v| v.max(0.0));
                let far = dot(outside, outside).sqrt();
                Some(if far > 0.0 {
                    far
                } else {
                    q[0].max(q[1]).max(q[2])
                })
            }
            Collider::Capsule { radius, length } => {
                Some(crate::world::capsule_sdf_and_normal(l, *radius, *length).0)
            }
            Collider::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            } => Some(crate::world::cup_sdf(
                l,
                *outer_radius,
                *inner_radius,
                *height,
                *bottom_thickness,
            )),
            Collider::SignedDistanceField(sdf) => Some(sdf.sample(l)),
            Collider::TriangleMesh(_) | Collider::ConvexHull { .. } | Collider::Compound(_) => None,
        }
    }

    /// How far the triangle (surface space) is from the shape where a face is kept off it:
    /// from a sphere's centre, less the radius, and from the nearest corner of a box. A face
    /// at rest on either is `margin` away by this. `None` for the other shapes.
    pub fn face_clearance(&self, triangle: [[f64; 3]; 3]) -> Option<f64> {
        let (points, count, reach) = self.features();
        let mut nearest: Option<f64> = None;
        for local in points.iter().take(count) {
            let point = self.to_surface(*local);
            let on = closest_point_on_triangle(point, triangle[0], triangle[1], triangle[2]);
            let off = sub(on, point);
            let far = dot(off, off).sqrt() - reach;
            nearest = Some(nearest.map_or(far, |least| least.min(far)));
        }
        nearest
    }

    /// Where the vertex at `l` (shape space), which the tick found at `from`, leaves the shape:
    /// by where its path entered a sphere, a box or a mesh face when it did, and by the nearest
    /// point of the shape's offset surface otherwise.
    fn exit(&self, from: V3, l: V3) -> Option<Exit> {
        let margin = self.margin;
        match &self.collider {
            Collider::Sphere { radius } => {
                if let Some(exit) = sphere_entry(*radius, margin, from, l) {
                    return Some(exit);
                }
                let dist = dot(l, l).sqrt();
                let depth = radius + margin - dist;
                if depth <= SKIN {
                    return None;
                }
                // A vertex at the centre leaves upward (`-y`).
                let normal = if dist > 1e-12 {
                    scaled(l, 1.0 / dist)
                } else {
                    [0.0, -1.0, 0.0]
                };
                Some(Exit {
                    point: scaled(normal, radius + margin),
                    normal,
                    depth,
                })
            }
            Collider::Plane { normal, offset } => {
                let depth = margin - (dot(l, *normal) - offset);
                (depth > SKIN).then(|| Exit {
                    point: add(l, scaled(*normal, depth)),
                    normal: *normal,
                    depth,
                })
            }
            Collider::Box { half_extents } => {
                if let Some(exit) = box_entry(*half_extents, margin, from, l) {
                    return Some(exit);
                }
                let side = l.map(|v| if v >= 0.0 { 1.0 } else { -1.0 });
                let q = [0, 1, 2].map(|k| l[k].abs() - half_extents[k]);
                let outside = q.map(|v| v.max(0.0));
                let far = dot(outside, outside).sqrt();
                if far > 0.0 {
                    // Outside the box: the offset surface is the box rounded by `margin`.
                    let depth = margin - far;
                    if depth <= SKIN {
                        return None;
                    }
                    let normal = [0, 1, 2].map(|k| side[k] * outside[k] / far);
                    return Some(Exit {
                        point: add(l, scaled(normal, depth)),
                        normal,
                        depth,
                    });
                }
                // Inside: out through the nearest face.
                let axis = if q[0] >= q[1] && q[0] >= q[2] {
                    0
                } else if q[1] >= q[2] {
                    1
                } else {
                    2
                };
                let mut normal = [0.0; 3];
                normal[axis] = side[axis];
                let mut point = l;
                point[axis] = side[axis] * (half_extents[axis] + margin);
                let depth = margin - q[axis];
                (depth > SKIN).then_some(Exit {
                    point,
                    normal,
                    depth,
                })
            }
            Collider::Capsule { radius, length } => {
                let (d, normal) = crate::world::capsule_sdf_and_normal(l, *radius, *length);
                let depth = margin - d;
                (depth > SKIN).then(|| Exit {
                    point: add(l, scaled(normal, depth)),
                    normal,
                    depth,
                })
            }
            Collider::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            } => {
                let (d, normal) = crate::world::cup_sdf_and_normal(
                    l,
                    *outer_radius,
                    *inner_radius,
                    *height,
                    *bottom_thickness,
                );
                let depth = margin - d;
                (depth > SKIN).then(|| Exit {
                    point: add(l, scaled(normal, depth)),
                    normal,
                    depth,
                })
            }
            Collider::TriangleMesh(mesh) => mesh_exit(mesh, margin, from, l),
            Collider::SignedDistanceField(sdf) => {
                let d = sdf.sample(l);
                let depth = margin - d;
                if depth <= SKIN {
                    return None;
                }
                let g = sdf.gradient(l);
                let gl = dot(g, g).sqrt();
                let normal = if gl > 1e-12 {
                    scaled(g, 1.0 / gl)
                } else {
                    [0.0, -1.0, 0.0]
                };
                Some(Exit {
                    point: add(l, scaled(normal, depth)),
                    normal,
                    depth,
                })
            }
            Collider::ConvexHull { .. } | Collider::Compound(_) => None,
        }
    }

    /// The vertex the tick found at `old` and the solve left at `x`, moved out of the obstacle
    /// and held by friction against it. `before` is the obstacle one tick earlier. `None` when
    /// the vertex is clear.
    fn resolve(&self, before: &Self, old: V3, x: V3) -> Option<Contact> {
        let from = before.to_shape(old);
        let exit = self.exit(from, self.to_shape(x))?;
        // Where the obstacle would have carried the vertex had it been stuck to it.
        let carried = self.to_surface(from);
        let normal = self.turned(exit.normal);
        let out = self.held(self.to_surface(exit.point), carried, normal, exit.depth);
        out.iter().all(|v| v.is_finite()).then_some(Contact {
            point: out,
            normal,
            carried: dot(sub(carried, old), normal),
        })
    }

    /// `out`, where a contact of the given depth along `normal` put a vertex the obstacle
    /// would have carried to `carried`, after friction: its slide along the obstacle over the
    /// tick is removed whole when shorter than `friction * depth`, and shortened by that
    /// otherwise.
    fn held(&self, out: V3, carried: V3, normal: V3, depth: f64) -> V3 {
        if self.friction <= 0.0 {
            return out;
        }
        let slide = sub(out, carried);
        let along = sub(slide, scaled(normal, dot(slide, normal)));
        let length = dot(along, along).sqrt();
        let held = self.friction * depth;
        if length <= held {
            sub(out, along)
        } else {
            sub(out, scaled(along, held / length))
        }
    }

    /// The unit normal of the shape's offset surface through `p` (surface space), away from
    /// the shape. `None` for a mesh, and where there is none to name (a sphere's centre, the
    /// inside of a box).
    fn outward(&self, p: V3) -> Option<V3> {
        let l = self.to_shape(p);
        let normal = match &self.collider {
            Collider::Sphere { .. } => {
                let dist = dot(l, l).sqrt();
                (dist > 1e-12).then(|| scaled(l, 1.0 / dist))?
            }
            Collider::Plane { normal, .. } => *normal,
            Collider::Box { half_extents } => {
                let outside = [0, 1, 2].map(|k| (l[k].abs() - half_extents[k]).max(0.0));
                let far = dot(outside, outside).sqrt();
                if far <= 1e-12 {
                    return None;
                }
                [0, 1, 2].map(|k| l[k].signum() * outside[k] / far)
            }
            Collider::Capsule { radius, length } => {
                crate::world::capsule_sdf_and_normal(l, *radius, *length).1
            }
            Collider::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            } => {
                crate::world::cup_sdf_and_normal(
                    l,
                    *outer_radius,
                    *inner_radius,
                    *height,
                    *bottom_thickness,
                )
                .1
            }
            Collider::SignedDistanceField(sdf) => {
                let g = sdf.gradient(l);
                let gl = dot(g, g).sqrt();
                (gl > 1e-12).then(|| scaled(g, 1.0 / gl))?
            }
            Collider::TriangleMesh(_) | Collider::ConvexHull { .. } | Collider::Compound(_) => {
                return None;
            }
        };
        Some(self.turned(normal))
    }

    /// The points of the shape the cloth's faces are kept off, in the shape's space, how many
    /// of them, and how far from each the shape reaches: a sphere's centre and its radius, a
    /// box's corners, a capsule's endpoints.
    fn features(&self) -> ([V3; 8], usize, f64) {
        match &self.collider {
            Collider::Sphere { radius } => ([[0.0; 3]; 8], 1, *radius),
            Collider::Capsule { radius, length } => {
                let half = 0.5 * length.max(0.0);
                let mut pts = [[0.0; 3]; 8];
                pts[0] = [0.0, 0.0, -half];
                pts[1] = [0.0, 0.0, half];
                (pts, 2, *radius)
            }
            Collider::Box { half_extents: h } if h.iter().all(|v| *v >= 0.0) => {
                let corner =
                    |n: usize| [0, 1, 2].map(|k| if (n >> k) & 1 == 0 { -h[k] } else { h[k] });
                ([0, 1, 2, 3, 4, 5, 6, 7].map(corner), 8, 0.0)
            }
            _ => ([[0.0; 3]; 8], 0, 0.0),
        }
    }
}

/// A vertex that moved from `from`, outside a sphere about the origin, to `to` along a segment
/// that enters the sphere: it stays on the side it came from, `margin` off the plane that
/// touches the sphere where it entered. `None` when the segment does not enter, or starts
/// inside.
fn sphere_entry(radius: f64, margin: f64, from: V3, to: V3) -> Option<Exit> {
    let c = dot(from, from) - radius * radius;
    if c < 0.0 {
        return None;
    }
    let d = sub(to, from);
    let a = dot(d, d);
    let b = dot(from, d);
    if a <= 0.0 || b >= 0.0 {
        return None;
    }
    let disc = b * b - a * c;
    if disc < 0.0 {
        return None;
    }
    let t = (-b - disc.sqrt()) / a;
    if !(0.0..=1.0).contains(&t) {
        return None;
    }
    let entry = add(from, scaled(d, t));
    let length = dot(entry, entry).sqrt();
    if length <= 1e-12 {
        return None;
    }
    let normal = scaled(entry, 1.0 / length);
    let depth = radius + margin - dot(to, normal);
    (depth > SKIN).then(|| Exit {
        point: add(to, scaled(normal, depth)),
        normal,
        depth,
    })
}

/// A vertex that moved from `from`, outside a box about the origin, to `to` along a segment
/// that enters the box: it stays `margin` outside the face it entered by. `None` when the
/// segment does not enter, or starts inside.
fn box_entry(half: V3, margin: f64, from: V3, to: V3) -> Option<Exit> {
    if half.iter().any(|h| *h < 0.0) || (0..3).all(|k| from[k].abs() < half[k]) {
        return None;
    }
    // The slab test (Kay and Kajiya 1986): the segment is in the box between the last of the
    // times it enters a pair of faces and the first of the times it leaves one.
    let (mut enter, mut leave) = (f64::NEG_INFINITY, 1.0f64);
    let mut axis = None;
    for k in 0..3 {
        let d = to[k] - from[k];
        if d == 0.0 {
            if from[k].abs() > half[k] {
                return None;
            }
            continue;
        }
        let (t0, t1) = ((-half[k] - from[k]) / d, (half[k] - from[k]) / d);
        let (t0, t1) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
        if t0 > enter {
            enter = t0;
            axis = Some(k);
        }
        leave = leave.min(t1);
        if enter > leave {
            return None;
        }
    }
    let axis = axis.filter(|_| enter >= 0.0)?;
    let side = if from[axis] >= 0.0 { 1.0 } else { -1.0 };
    let depth = half[axis] + margin - side * to[axis];
    let mut normal = [0.0; 3];
    normal[axis] = side;
    let mut point = to;
    point[axis] = side * (half[axis] + margin);
    (depth > SKIN).then_some(Exit {
        point,
        normal,
        depth,
    })
}

/// Whether `p`, a point of the plane of the triangle, lies in it (edges included).
fn in_triangle(p: V3, [a, b, c]: [V3; 3], normal: V3) -> bool {
    let s0 = dot(cross(sub(b, a), sub(p, a)), normal);
    let s1 = dot(cross(sub(c, b), sub(p, b)), normal);
    let s2 = dot(cross(sub(a, c), sub(p, c)), normal);
    let eps = 1e-9;
    (s0 >= -eps && s1 >= -eps && s2 >= -eps) || (s0 <= eps && s1 <= eps && s2 <= eps)
}

/// A vertex that moved from `from` to `to` against a triangle mesh: it stays on the side of
/// each face it came from, `margin` away from it. Of the faces it would have passed or come
/// too near, the one it is deepest behind decides.
fn mesh_exit(mesh: &TriangleMeshCollider, margin: f64, from: V3, to: V3) -> Option<Exit> {
    if mesh.is_empty() {
        return None;
    }
    let pad = margin + 1e-9;
    let low = [0, 1, 2].map(|k| from[k].min(to[k]) - pad);
    let high = [0, 1, 2].map(|k| from[k].max(to[k]) + pad);
    let mut best: Option<Exit> = None;
    mesh.query_aabb(low, high, |index| {
        let triangle = mesh.triangles()[index];
        let face = mesh.normals()[index];
        let d0 = dot(sub(from, triangle[0]), face);
        let d1 = dot(sub(to, triangle[0]), face);
        let side = if d0 >= 0.0 { 1.0 } else { -1.0 };
        let depth = margin - side * d1;
        if depth <= SKIN || best.as_ref().is_some_and(|b| b.depth >= depth) {
            return;
        }
        // Where the vertex meets the face: where its path crosses the plane, or the foot of
        // where it ended when it stayed on its side.
        let foot = if side * d1 < 0.0 && (d0 - d1).abs() > 1e-300 {
            add(from, scaled(sub(to, from), d0 / (d0 - d1)))
        } else {
            sub(to, scaled(face, d1))
        };
        if in_triangle(foot, triangle, face) {
            let normal = scaled(face, side);
            best = Some(Exit {
                point: add(to, scaled(normal, depth)),
                normal,
                depth,
            });
        }
    });
    best
}

/// The barycentric coordinates of `q`, a point of the triangle. `None` for a triangle with no
/// area.
fn barycentric(q: V3, [a, b, c]: [V3; 3]) -> Option<V3> {
    let (ab, ac, aq) = (sub(b, a), sub(c, a), sub(q, a));
    let (d00, d01, d11) = (dot(ab, ab), dot(ab, ac), dot(ac, ac));
    let (d20, d21) = (dot(aq, ab), dot(aq, ac));
    let denom = d00 * d11 - d01 * d01;
    if denom <= 1e-300 || !denom.is_finite() {
        return None;
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    Some([1.0 - v - w, v, w])
}

/// The unit normal of a triangle and the height of `p` over its plane. `None` for a triangle
/// with no area.
fn over_triangle(p: V3, [a, b, c]: [V3; 3]) -> Option<(V3, f64)> {
    let n = cross(sub(b, a), sub(c, a));
    let length = dot(n, n).sqrt();
    if length <= 1e-150 || !length.is_finite() {
        return None;
    }
    let n = scaled(n, 1.0 / length);
    Some((n, dot(sub(p, a), n)))
}

/// How a triangle moves off a point of an obstacle that is nearer to it than `gap`: the
/// barycentric coordinates of the point of the triangle that is moved, the unit direction it
/// moves in, and how far. `was` and `before` are the triangle and the point one tick earlier,
/// which say the side the point came from when it went through the triangle since.
fn face_push(
    point: V3,
    before: V3,
    triangle: [V3; 3],
    was: [V3; 3],
    gap: f64,
) -> Option<(V3, V3, f64)> {
    let nearest = closest_point_on_triangle(point, triangle[0], triangle[1], triangle[2]);
    let off = sub(nearest, point);
    let dist = dot(off, off).sqrt();
    // The side of the triangle the point came from, as the triangle's normal now, and whether
    // it went through since: its height changed sign at a place inside the triangle.
    let side = over_triangle(before, was)
        .zip(over_triangle(point, triangle))
        .filter(|((_, h0), _)| *h0 != 0.0)
        .map(|((n0, h0), (n1, h1))| {
            let normal = if h0 > 0.0 { n1 } else { scaled(n1, -1.0) };
            let through = h1 != 0.0 && (h0 > 0.0) != (h1 > 0.0) && {
                let foot =
                    |p: V3, n: V3, h: f64, of: [V3; 3]| barycentric(sub(p, scaled(n, h)), of);
                let t = h0 / (h0 - h1);
                foot(before, n0, h0, was)
                    .zip(foot(point, n1, h1, triangle))
                    .is_some_and(|(b0, b1)| (0..3).all(|k| b0[k] + t * (b1[k] - b0[k]) >= -1e-9))
            };
            (normal, through)
        });
    if dist >= gap - SKIN && !matches!(side, Some((_, true))) {
        return None;
    }
    let weights = barycentric(nearest, triangle)?.map(|b| b.clamp(0.0, 1.0));
    match side {
        Some((normal, true)) => {
            // Back to its own side, and `gap` off the triangle there.
            let travel = gap + dot(off, normal);
            (travel > SKIN).then(|| (weights, scaled(normal, -1.0), travel))
        }
        _ if dist >= gap - SKIN => None,
        _ if dist > 1e-12 => Some((weights, scaled(off, 1.0 / dist), gap - dist)),
        // On the triangle: off it away from the side the point came from.
        Some((normal, false)) => Some((weights, scaled(normal, -1.0), gap)),
        None => None,
    }
}

/// What the projection of one tick works on.
struct Projection<'a> {
    spec: &'a SurfaceMeshSpec,
    old: &'a [V3],
    now: &'a [SurfaceObstacle],
    before: &'a [SurfaceObstacle],
    /// Where the vertices are.
    positions: &'a mut [V3],
    /// For each vertex, the last of its contacts with each obstacle that moved it, by the
    /// obstacle's place and which point of it (`0` for the contact of the vertex itself).
    met: Vec<Vec<((usize, usize), Contact)>>,
}

/// The obstacle at `at` one tick earlier: itself when it has no earlier placement, and is so
/// taken to have stood still.
fn earlier<'a>(
    now: &'a [SurfaceObstacle],
    before: &'a [SurfaceObstacle],
    at: usize,
) -> &'a SurfaceObstacle {
    before.get(at).filter(|b| b.active).unwrap_or(&now[at])
}

impl Projection<'_> {
    fn note(&mut self, vertex: usize, key: (usize, usize), contact: Contact) {
        match self.met[vertex].iter_mut().find(|(which, _)| *which == key) {
            Some((_, last)) => *last = contact,
            None => self.met[vertex].push((key, contact)),
        }
    }

    /// Take the free vertex `i` out of every obstacle.
    fn vertex(&mut self, i: usize) {
        let (now, before) = (self.now, self.before);
        for _ in 0..MAX_SWEEPS {
            let mut hit = false;
            for (at, obstacle) in now.iter().enumerate() {
                if !obstacle.active {
                    continue;
                }
                let found =
                    obstacle.resolve(earlier(now, before, at), self.old[i], self.positions[i]);
                if let Some(contact) = found {
                    self.positions[i] = contact.point;
                    hit = true;
                    self.note(i, (at, 0), contact);
                }
            }
            if !hit {
                break;
            }
        }
    }

    /// Move the faces off the centre or corners of the obstacle at `at`, in the order of the
    /// triangles. `touched` is set for each vertex that moved. Whether any did. After the first
    /// round, `fresh` says the vertices the round before moved: a triangle none of whose
    /// vertices moved since it was last looked at is as it was found then.
    fn faces(
        &mut self,
        at: usize,
        free: &[f64],
        touched: &mut [bool],
        fresh: Option<&[bool]>,
    ) -> bool {
        let (spec, old) = (self.spec, self.old);
        let obstacle = &self.now[at];
        let earlier = earlier(self.now, self.before, at);
        let (points, count, reach) = obstacle.features();
        let gap = reach + obstacle.margin;
        let mut any = false;
        // Each point now and one tick earlier, and the box that holds all a face can meet.
        let placed = points.map(|local| (obstacle.to_surface(local), earlier.to_surface(local)));
        let placed = &placed[..count];
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for (point, before) in placed {
            for k in 0..3 {
                low[k] = low[k].min(point[k].min(before[k]) - gap);
                high[k] = high[k].max(point[k].max(before[k]) + gap);
            }
        }
        for corners in spec.triangles() {
            let ids = corners.map(|v| v as usize);
            if fresh.is_some_and(|fresh| !ids.iter().any(|v| fresh[*v] || touched[*v])) {
                continue;
            }
            let was = ids.map(|v| old[v]);
            let held = ids.map(|v| self.positions[v]);
            // The box of the triangle over the tick, against the obstacle's and each point's.
            let least = |k: usize| {
                was.iter()
                    .chain(&held)
                    .fold(f64::INFINITY, |m, p| m.min(p[k]))
            };
            let most = |k: usize| {
                was.iter()
                    .chain(&held)
                    .fold(f64::NEG_INFINITY, |m, p| m.max(p[k]))
            };
            let (least, most) = ([0, 1, 2].map(least), [0, 1, 2].map(most));
            if (0..3).any(|k| least[k] > high[k] || most[k] < low[k]) {
                continue;
            }
            for (which, (point, before)) in placed.iter().enumerate() {
                let (point, before) = (*point, *before);
                if (0..3).any(|k| {
                    least[k] > point[k].max(before[k]) + gap
                        || most[k] < point[k].min(before[k]) - gap
                }) {
                    continue;
                }
                let triangle = ids.map(|v| self.positions[v]);
                let Some((weights, away, travel)) = face_push(point, before, triangle, was, gap)
                else {
                    continue;
                };
                let share: f64 = (0..3).map(|k| free[ids[k]] * weights[k] * weights[k]).sum();
                if share <= 0.0 || !share.is_finite() {
                    continue;
                }
                for k in 0..3 {
                    let i = ids[k];
                    let depth = travel * free[i] * weights[k] / share;
                    if depth <= 0.0 {
                        continue;
                    }
                    let carried = obstacle.to_surface(earlier.to_shape(old[i]));
                    let out = add(self.positions[i], scaled(away, depth));
                    let out = obstacle.held(out, carried, away, depth);
                    if !out.iter().all(|v| v.is_finite()) {
                        continue;
                    }
                    self.positions[i] = out;
                    touched[i] = true;
                    any = true;
                    let contact = Contact {
                        point: out,
                        normal: away,
                        carried: dot(sub(carried, old[i]), away),
                    };
                    self.note(i, (at, which + 1), contact);
                }
            }
        }
        any
    }
}

/// Move the free vertices of `state` out of `now`, the obstacles at the end of the tick that
/// took them from `old`, where `before` are the same obstacles one tick earlier, and the faces
/// off the obstacles' centres and corners. A vertex that is moved takes the velocity of its
/// whole move over the tick, less what of it along each obstacle's normal is faster outward
/// than the obstacle itself moves there: the move holds the whole of how deep the vertex was,
/// which is a correction of where it is and no speed it has. So a vertex at rest put out of a
/// body that stands still ends at rest along the normal, and one a moving body pushes goes with
/// the body; what it has along the surface is what friction left it.
pub(crate) fn project_obstacles(
    spec: &SurfaceMeshSpec,
    old: &[[f64; 3]],
    state: &mut SurfaceState,
    now: &[SurfaceObstacle],
    before: &[SurfaceObstacle],
) {
    if now.iter().all(|obstacle| !obstacle.active) {
        return;
    }
    let dt = spec.dt_seconds();
    let mass = spec.operator().mass();
    let count = state.positions.len();
    // The inverse mass of each vertex that moves, and none for one that does not.
    let free: Vec<f64> = (0..count)
        .map(|i| {
            if spec.pinned[i] || mass[i] <= 0.0 {
                0.0
            } else {
                1.0 / mass[i]
            }
        })
        .collect();
    // The obstacles with a centre or a corner near enough to the cloth to meet a face of it.
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for p in state.positions.iter().chain(old) {
        for k in 0..3 {
            low[k] = low[k].min(p[k]);
            high[k] = high[k].max(p[k]);
        }
    }
    let near: Vec<usize> = (0..now.len())
        .filter(|&at| {
            let obstacle = &now[at];
            let earlier = earlier(now, before, at);
            let (points, count, reach) = obstacle.features();
            let gap = reach + obstacle.margin;
            obstacle.active
                && points.iter().take(count).any(|local| {
                    let (a, b) = (obstacle.to_surface(*local), earlier.to_surface(*local));
                    (0..3)
                        .all(|k| a[k].min(b[k]) - gap <= high[k] && a[k].max(b[k]) + gap >= low[k])
                })
        })
        .collect();
    let mut work = Projection {
        spec,
        old,
        now,
        before,
        positions: &mut state.positions,
        met: (0..count).map(|_| Vec::new()).collect(),
    };
    for (i, inverse) in free.iter().enumerate() {
        if *inverse > 0.0 {
            work.vertex(i);
        }
    }
    if !near.is_empty() {
        let mut touched = vec![false; count];
        let mut fresh = vec![false; count];
        for round in 0..MAX_SWEEPS {
            let mut any = false;
            for &at in &near {
                let fresh = (round > 0).then_some(&fresh[..]);
                any |= work.faces(at, &free, &mut touched, fresh);
            }
            if !any {
                break;
            }
            // The vertices have the last word: one a face took into a shape leaves it again.
            for (i, moved) in touched.iter().enumerate() {
                if *moved {
                    work.vertex(i);
                }
            }
            std::mem::swap(&mut touched, &mut fresh);
            touched.fill(false);
        }
    }
    let Projection { positions, met, .. } = work;
    for (i, met) in met.iter().enumerate() {
        if met.is_empty() {
            continue;
        }
        let mut moved = sub(positions[i], old[i]);
        // Outward no faster than the obstacle carries its own surface: along the normal of
        // each contact, then along the obstacle's own where the vertex ended.
        let mut cap = |normal: V3, carried: f64| {
            let along = dot(moved, normal);
            if along > carried {
                moved = sub(moved, scaled(normal, along - carried));
            }
        };
        for (_, contact) in met {
            cap(contact.normal, contact.carried);
        }
        for (n, ((at, _), _)) in met.iter().enumerate() {
            if met[..n].iter().any(|((seen, _), _)| seen == at) {
                continue;
            }
            let obstacle = &now[*at];
            if let Some(normal) = obstacle.outward(positions[i]) {
                let carried = obstacle.to_surface(earlier(now, before, *at).to_shape(old[i]));
                cap(normal, dot(sub(carried, old[i]), normal));
            }
        }
        state.velocities[i] = scaled(moved, 1.0 / dt);
    }
}

/// Step a slice of [`crate::world::RigidBody`]s against `static_colliders` using Kerf's full XPBD
/// rigid-body solver (`crate::solver::step_world`), returning all emitted contact impact and
/// sliding-friction [`crate::arena::ArenaImpulseEvent`]s.
pub fn step_rigid_bodies_xpbd(
    bodies: &mut [crate::world::RigidBody],
    static_colliders: &[crate::world::Collider],
    gravity: [f64; 3],
    dt: f64,
    substeps: u32,
) -> Vec<crate::arena::ArenaImpulseEvent> {
    step_rigid_bodies_xpbd_with_materials(bodies, static_colliders, &[], gravity, dt, substeps)
}

/// Variant of [`step_rigid_bodies_xpbd`] honoring per-static-collider `(friction, restitution)`
/// material pairs (falling back to `(0.6, 0.2)` for any unspecified trailing entries).
pub fn step_rigid_bodies_xpbd_with_materials(
    bodies: &mut [crate::world::RigidBody],
    static_colliders: &[crate::world::Collider],
    static_materials: &[(f64, f64)],
    gravity: [f64; 3],
    dt: f64,
    substeps: u32,
) -> Vec<crate::arena::ArenaImpulseEvent> {
    if bodies.is_empty() || !(dt.is_finite() && dt > 0.0) {
        return Vec::new();
    }
    let dyn_count = bodies.len();
    let mut all_bodies = Vec::with_capacity(dyn_count + static_colliders.len());
    all_bodies.extend_from_slice(bodies);
    for (ci, col) in static_colliders.iter().enumerate() {
        let (friction, restitution) = static_materials.get(ci).copied().unwrap_or((0.6, 0.2));
        all_bodies.push(crate::world::RigidBody {
            pose: kerf_geom::lie::Se3::IDENTITY,
            twist: kerf_geom::lie::Twist::ZERO,
            inv_mass: 0.0,
            inv_inertia: [0.0; 3],
            collider: col.clone(),
            restitution: restitution.clamp(0.0, 1.0),
            friction: friction.max(0.0),
            linear_damping: 0.0,
            angular_damping: 0.0,
            spawn_flicks: 0,
        });
    }
    let step_flicks = ((dt * kerf_model::time::FLICKS_PER_SECOND as f64).round() as i64).max(1);
    let spec = crate::world::WorldSpec {
        gravity,
        substeps: substeps.max(1),
        step_flicks,
        bodies: Vec::new(),
        constraints: Vec::new(),
        particles: None,
    };
    let mut state = crate::world::WorldState {
        step: 0,
        time: kerf_model::Time::ZERO,
        bodies: all_bodies,
        particles: Vec::new(),
        next_particle_id: 0,
        contact_impulses: Vec::new(),
    };
    crate::solver::step_world(&spec, &mut state);
    bodies.clone_from_slice(&state.bodies[..dyn_count]);
    state.contact_impulses
}

pub(crate) fn accumulate_reactions(
    total: &mut [crate::coupling::SolidReaction],
    delta: &[crate::coupling::SolidReaction],
) -> f64 {
    let mut norm_sum = 0.0;
    for (acc, r) in total.iter_mut().zip(delta.iter()) {
        acc.linear_impulse = add(acc.linear_impulse, r.linear_impulse);
        acc.angular_impulse = add(acc.angular_impulse, r.angular_impulse);
        acc.contact_samples += r.contact_samples;
        acc.added_mass += r.added_mass;
        norm_sum += dot(r.linear_impulse, r.linear_impulse).sqrt();
    }
    norm_sum
}

pub(crate) fn solid_char_radius(geom: &crate::coupling::SolidGeometry) -> f64 {
    match *geom {
        crate::coupling::SolidGeometry::Sphere { radius } => radius.max(0.02),
        crate::coupling::SolidGeometry::Box { half_extents } => {
            ((half_extents[0] + half_extents[1] + half_extents[2]) / 3.0).max(0.02)
        }
        crate::coupling::SolidGeometry::Capsule { radius, length } => {
            (radius + 0.5 * length).max(0.02)
        }
        crate::coupling::SolidGeometry::Cup {
            outer_radius,
            height,
            ..
        } => outer_radius.max(0.5 * height).max(0.02),
        crate::coupling::SolidGeometry::SparseSdf(_) => 0.1,
    }
}
