//! Plane geometry for Gauge's drawing and effects, and its extension into depth.
//!
//! - [`Vec2`] and [`Rect`]: points, offsets and boxes on the frame.
//! - [`Affine`]: the six-number map of the plane a clip's motion makes, and [`Affine3`], the
//!   twelve-number map of space of which it is the case that leaves z alone.
//! - [`Mat3`] and [`Bounds`]: the homogeneous 3×3 matrix of a perspective warp of the plane,
//!   and the box its image covers.
//! - [`place`]: where a clip's picture lands, from its numbers.
//!
//! The frame's y axis points down, so a positive angle turns clockwise as seen on screen.
//!
//! Frames are drawn from these numbers and compared bit for bit, so each function here fixes
//! not only what it computes but the order of the floating-point operations that compute it.

#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unimplemented,
        clippy::todo,
        clippy::unreachable
    )
)]

use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

pub mod acoustics;
pub mod bvh;
pub mod dec;
pub mod dual;
pub mod epistemic;
pub mod fft;
pub mod gauge;
pub mod geo;
pub mod glb;
pub mod graph;
pub mod lie;
pub mod linalg;
pub mod mat4;
pub mod place;
pub mod skel;
pub mod sop;
pub mod space;
pub mod vdb;

pub use mat4::Mat4;

/// A point or an offset on the frame, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const ZERO: Vec2 = vec2(0.0, 0.0);
    pub const fn new(x: f64, y: f64) -> Self {
        vec2(x, y)
    }
    /// Euclidean length, without overflow in the squares.
    pub fn length(self) -> f64 {
        f64::hypot(self.x, self.y)
    }
    /// Both coordinates through `op`, pairwise with `rhs`'s.
    fn zip_with(self, rhs: Vec2, op: impl Fn(f64, f64) -> f64) -> Vec2 {
        vec2(op(self.x, rhs.x), op(self.y, rhs.y))
    }
}

/// Shorthand for [`Vec2::new`].
pub const fn vec2(x: f64, y: f64) -> Vec2 {
    Vec2 { x, y }
}

impl Add for Vec2 {
    type Output = Vec2;
    fn add(self, rhs: Vec2) -> Vec2 {
        self.zip_with(rhs, |p, q| p + q)
    }
}
impl AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Vec2) {
        *self = *self + rhs;
    }
}
impl Sub for Vec2 {
    type Output = Vec2;
    fn sub(self, rhs: Vec2) -> Vec2 {
        self.zip_with(rhs, |p, q| p - q)
    }
}
impl Neg for Vec2 {
    type Output = Vec2;
    fn neg(self) -> Vec2 {
        vec2(-self.x, -self.y)
    }
}
impl Mul<f64> for Vec2 {
    type Output = Vec2;
    fn mul(self, k: f64) -> Vec2 {
        self.zip_with(vec2(k, k), |p, q| p * q)
    }
}
impl Div<f64> for Vec2 {
    type Output = Vec2;
    fn div(self, k: f64) -> Vec2 {
        self.zip_with(vec2(k, k), |p, q| p / q)
    }
}

/// A box on the frame: its top-left corner and its width and height.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self { x, y, w, h }
    }
    /// The x of its right edge.
    pub fn right(&self) -> f64 {
        self.x + self.w
    }
    /// The y of its bottom edge.
    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }
}

/// A map of the plane that keeps straight lines and parallels: the matrix
/// `[a c e; b d f; 0 0 1]` on `(x, y, 1)`, so `(x, y)` goes to `(a x + c y + e, b x + d y + f)`.
/// `(a, b)` is where the x axis goes, `(c, d)` the y axis, and `(e, f)` the origin.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Affine {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Affine {
    pub const IDENTITY: Affine = Affine::linear_part(1.0, 0.0, 0.0, 1.0);

    /// The map with axes `(a, b)` and `(c, d)` that leaves the origin where it is.
    const fn linear_part(a: f64, b: f64, c: f64, d: f64) -> Affine {
        Affine {
            a,
            b,
            c,
            d,
            e: 0.0,
            f: 0.0,
        }
    }
    /// A shift by `(x, y)`.
    pub fn translate(x: f64, y: f64) -> Self {
        Affine {
            e: x,
            f: y,
            ..Self::IDENTITY
        }
    }
    /// A stretch by `sx` across and `sy` down, about the origin.
    pub fn scale(sx: f64, sy: f64) -> Self {
        Self::linear_part(sx, 0.0, 0.0, sy)
    }
    /// A turn about the origin by `deg` degrees, clockwise on screen since y points down, as an
    /// editor's Rotation control turns a clip.
    pub fn rotate_deg(deg: f64) -> Self {
        let (sin, cos) = deg.to_radians().sin_cos();
        Self::linear_part(cos, sin, -sin, cos)
    }
    /// Where the offset `v` goes: the linear part alone, without the shift.
    fn map_offset(&self, v: Vec2) -> Vec2 {
        vec2(self.a * v.x + self.c * v.y, self.b * v.x + self.d * v.y)
    }
    /// The product `self · o`, which applies `o` first and `self` after: `o`'s axes go through
    /// `self` as offsets and its origin as a point.
    pub fn then_apply(&self, o: &Affine) -> Affine {
        let x_axis = self.map_offset(vec2(o.a, o.b));
        let y_axis = self.map_offset(vec2(o.c, o.d));
        let origin = self.apply(vec2(o.e, o.f));
        Affine {
            a: x_axis.x,
            b: x_axis.y,
            c: y_axis.x,
            d: y_axis.y,
            e: origin.x,
            f: origin.y,
        }
    }
    /// Where the point `p` goes.
    pub fn apply(&self, p: Vec2) -> Vec2 {
        self.map_offset(p) + vec2(self.e, self.f)
    }
    /// The signed area factor: `a d − b c`.
    pub fn determinant(&self) -> f64 {
        let Affine { a, b, c, d, .. } = *self;
        a * d - b * c
    }
    /// The map that undoes this one, or `None` when it squashes the plane flat (`|det| < 1e-12`).
    /// The linear part inverts by the adjugate over the determinant, and the shift is then
    /// whatever sends this map's origin back to zero.
    pub fn inverse(&self) -> Option<Affine> {
        let det = self.determinant();
        if det.abs() < 1e-12 {
            return None;
        }
        let r = 1.0 / det;
        let undo = Self::linear_part(self.d * r, -self.b * r, -self.c * r, self.a * r);
        let back = undo.map_offset(vec2(self.e, self.f));
        Some(Affine {
            e: -back.x,
            f: -back.y,
            ..undo
        })
    }
    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }
    /// The smallest axis-aligned box holding the image of `r`.
    pub fn bounds(&self, r: &Rect) -> Rect {
        let (left, top, right, bottom) = (r.x, r.y, r.right(), r.bottom());
        let mut hull = Bounds::EMPTY;
        for corner in [(left, top), (right, top), (left, bottom), (right, bottom)] {
            hull.include(self.apply(vec2(corner.0, corner.1)));
        }
        Rect::new(hull.x0, hull.y0, hull.x1 - hull.x0, hull.y1 - hull.y0)
    }

    /// A clip's motion as an editor sets it: the source pixel at `anchor` is stretched by
    /// `scale` (1.0 is 100%) and turned by `rotation_deg` about itself, and lands at `position`
    /// on the sequence's frame. As a product, read right to left: shift the anchor to the
    /// origin, stretch, turn, then shift to the position.
    pub fn motion(position: Vec2, scale: Vec2, rotation_deg: f64, anchor: Vec2) -> Affine {
        let steps = [
            Affine::rotate_deg(rotation_deg),
            Affine::scale(scale.x, scale.y),
            Affine::translate(-anchor.x, -anchor.y),
        ];
        steps
            .iter()
            .fold(Affine::translate(position.x, position.y), |done, step| {
                done.then_apply(step)
            })
    }
}

impl Default for Affine {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Affine transform of space: where the x, y, and z axes go and where the origin goes, so that
/// `(px, py, pz)` → `x·px + y·py + z·pz + t`. x runs right, y down, and z away from the viewer.
///
/// What an [`Affine`] is on the frame this is in depth, and an [`Affine`] is the one of these
/// that leaves z alone ([`Affine3::from`], [`Affine3::flat`]). A point and a way are `[f64; 3]`,
/// as the compositor's clips in depth have them.
///
/// The order of the sums in each of these is part of what it is, and is written by it: frames
/// are drawn from them, and a sum taken in another order draws another picture in its last bits.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Affine3 {
    pub x: [f64; 3],
    pub y: [f64; 3],
    pub z: [f64; 3],
    pub t: [f64; 3],
}

impl Default for Affine3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// On the frame, at z = 0 and keeping z.
impl From<Affine> for Affine3 {
    fn from(m: Affine) -> Self {
        Affine3 {
            x: [m.a, m.b, 0.0],
            y: [m.c, m.d, 0.0],
            z: [0.0, 0.0, 1.0],
            t: [m.e, m.f, 0.0],
        }
    }
}

impl Affine3 {
    pub const IDENTITY: Affine3 = Affine3 {
        x: [1.0, 0.0, 0.0],
        y: [0.0, 1.0, 0.0],
        z: [0.0, 0.0, 1.0],
        t: [0.0; 3],
    };
    /// What it is on the frame, when it leaves z alone: none for one that tips the frame or
    /// moves it back.
    pub fn flat(&self) -> Option<Affine> {
        let keeps_z = self.x[2] == 0.0 && self.y[2] == 0.0 && self.t[2] == 0.0;
        (keeps_z && self.z == [0.0, 0.0, 1.0]).then_some(Affine {
            a: self.x[0],
            b: self.x[1],
            c: self.y[0],
            d: self.y[1],
            e: self.t[0],
            f: self.t[1],
        })
    }
    /// Where a way goes, which has no place: `(x·v.x + y·v.y) + z·v.z`.
    pub fn apply_vec(&self, v: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|k| (self.x[k] * v[0] + self.y[k] * v[1]) + self.z[k] * v[2])
    }
    /// Where a point goes: [`Self::apply_vec`] of it, and then `+ t`.
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        let v = self.apply_vec(p);
        [v[0] + self.t[0], v[1] + self.t[1], v[2] + self.t[2]]
    }
    /// `self * o`: apply `o` first, then `self`. Each axis of `o` as [`Self::apply_vec`] takes
    /// it, and its origin as [`Self::apply`] does.
    pub fn then_apply(&self, o: &Affine3) -> Affine3 {
        Affine3 {
            x: self.apply_vec(o.x),
            y: self.apply_vec(o.y),
            z: self.apply_vec(o.z),
            t: self.apply(o.t),
        }
    }
    /// This, and then moved by `by`: `t + by`.
    pub fn moved(self, by: [f64; 3]) -> Affine3 {
        Affine3 {
            t: [self.t[0] + by[0], self.t[1] + by[1], self.t[2] + by[2]],
            ..self
        }
    }
    /// This, and then turned about the x axis by `deg` degrees, from y toward z: what is below
    /// the axis goes away from the viewer. `(y, z)` → `(y·cos − z·sin, y·sin + z·cos)`.
    pub fn turned_x_deg(self, deg: f64) -> Affine3 {
        let (s, c) = deg.to_radians().sin_cos();
        let turn = |[x, y, z]: [f64; 3]| [x, y * c - z * s, y * s + z * c];
        Affine3 {
            x: turn(self.x),
            y: turn(self.y),
            z: turn(self.z),
            t: turn(self.t),
        }
    }
    /// This, and then turned about the y axis by `deg` degrees, from z toward x: what is to the
    /// right of the axis comes toward the viewer. `(x, z)` → `(x·cos + z·sin, −x·sin + z·cos)`.
    pub fn turned_y_deg(self, deg: f64) -> Affine3 {
        let (s, c) = deg.to_radians().sin_cos();
        let turn = |[x, y, z]: [f64; 3]| [x * c + z * s, y, -x * s + z * c];
        Affine3 {
            x: turn(self.x),
            y: turn(self.y),
            z: turn(self.z),
            t: turn(self.t),
        }
    }
    /// Determinant of the 3×3 linear part whose columns are `(x, y, z)`.
    pub fn determinant(&self) -> f64 {
        let [x0, x1, x2] = self.x;
        let [y0, y1, y2] = self.y;
        let [z0, z1, z2] = self.z;
        x0 * (y1 * z2 - y2 * z1) + x1 * (y2 * z0 - y0 * z2) + x2 * (y0 * z1 - y1 * z0)
    }
    /// Exact inverse of this 3D affine transform via the 3×3 determinant and adjugate of the
    /// linear columns `(x, y, z)` and translation `-A^{-1} t`. Returns `None` when
    /// `|det| <= 1e-15` or any result component is non-finite.
    pub fn inverse(&self) -> Option<Affine3> {
        let [x0, x1, x2] = self.x;
        let [y0, y1, y2] = self.y;
        let [z0, z1, z2] = self.z;
        // Rows of adj(A): r0 = y × z, r1 = z × x, r2 = x × y.
        let r0 = [y1 * z2 - y2 * z1, y2 * z0 - y0 * z2, y0 * z1 - y1 * z0];
        let r1 = [z1 * x2 - z2 * x1, z2 * x0 - z0 * x2, z0 * x1 - z1 * x0];
        let r2 = [x1 * y2 - x2 * y1, x2 * y0 - x0 * y2, x0 * y1 - x1 * y0];
        let det = x0 * r0[0] + x1 * r0[1] + x2 * r0[2];
        if !det.is_finite() || det.abs() <= 1e-15 {
            return None;
        }
        let inv_det = 1.0 / det;
        let linear = Affine3 {
            x: [r0[0] * inv_det, r1[0] * inv_det, r2[0] * inv_det],
            y: [r0[1] * inv_det, r1[1] * inv_det, r2[1] * inv_det],
            z: [r0[2] * inv_det, r1[2] * inv_det, r2[2] * inv_det],
            t: [0.0; 3],
        };
        let t = linear.apply_vec(self.t);
        let inv = Affine3 {
            t: [-t[0], -t[1], -t[2]],
            ..linear
        };
        let all_finite = [inv.x, inv.y, inv.z, inv.t]
            .into_iter()
            .flatten()
            .all(f64::is_finite);
        all_finite.then_some(inv)
    }
}

/// A box on the frame by its two opposite corners, `(x0, y0)` top-left and `(x1, y1)`
/// bottom-right; for pixels the first is inside and the second just outside. A perspective warp
/// bounds what it draws with one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Bounds {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Bounds {
    /// Holds nothing, and grows to hold exactly what [`Bounds::include`] adds to it.
    pub const EMPTY: Bounds = Bounds {
        x0: f64::INFINITY,
        y0: f64::INFINITY,
        x1: f64::NEG_INFINITY,
        y1: f64::NEG_INFINITY,
    };
    pub fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Bounds {
        Bounds { x0, y0, x1, y1 }
    }
    /// The box from the origin to `(w, h)`.
    pub fn from_size(w: f64, h: f64) -> Bounds {
        Bounds::new(0.0, 0.0, w, h)
    }
    /// Whether it has no area: an edge not past its opposite one, or a coordinate that is NaN.
    pub fn is_empty(&self) -> bool {
        let wide = self.x1 > self.x0;
        let tall = self.y1 > self.y0;
        !wide || !tall
    }
    /// What lies in both.
    pub fn intersect(&self, o: &Bounds) -> Bounds {
        Bounds {
            x0: self.x0.max(o.x0),
            y0: self.y0.max(o.y0),
            x1: self.x1.min(o.x1),
            y1: self.y1.min(o.y1),
        }
    }
    /// Grow to hold `p`.
    pub fn include(&mut self, p: Vec2) {
        let Bounds { x0, y0, x1, y1 } = *self;
        *self = Bounds {
            x0: x0.min(p.x),
            y0: y0.min(p.y),
            x1: x1.max(p.x),
            y1: y1.max(p.y),
        };
    }
    /// Grown by `d` on every side.
    pub fn inflate(&self, d: f64) -> Bounds {
        Bounds {
            x0: self.x0 - d,
            y0: self.y0 - d,
            x1: self.x1 + d,
            y1: self.y1 + d,
        }
    }
    /// Its corners going round: top-left, top-right, bottom-right, bottom-left.
    pub fn corners(&self) -> [Vec2; 4] {
        let Bounds { x0, y0, x1, y1 } = *self;
        [vec2(x0, y0), vec2(x1, y0), vec2(x1, y1), vec2(x0, y1)]
    }
    /// The smallest box with whole-number edges that holds this one.
    pub fn round_out(&self) -> Bounds {
        Bounds {
            x0: self.x0.floor(),
            y0: self.y0.floor(),
            x1: self.x1.ceil(),
            y1: self.y1.ceil(),
        }
    }
}

/// A perspective map of the plane as a homogeneous matrix, stored row by row and applied to
/// the column `(x, y, 1)`: the result `(X, Y, W)` is the point `(X / W, Y / W)`. A bottom row of
/// `(0, 0, 1)` makes it an [`Affine`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mat3(pub [[f64; 3]; 3]);

impl Default for Mat3 {
    fn default() -> Self {
        Mat3::IDENTITY
    }
}

/// An affine map is the perspective one whose bottom row is `(0, 0, 1)`; it keeps parallels.
impl From<Affine> for Mat3 {
    fn from(m: Affine) -> Self {
        Mat3::from_columns(
            vec2(m.a, m.b),
            vec2(m.c, m.d),
            vec2(m.e, m.f),
            [0.0, 0.0, 1.0],
        )
    }
}

/// `p s − q r`, the determinant of the 2×2 matrix with rows `(p, q)` and `(r, s)`.
#[inline]
fn det2(p: f64, q: f64, r: f64, s: f64) -> f64 {
    p * s - q * r
}

impl Mat3 {
    pub const IDENTITY: Mat3 = Mat3::from_columns(
        vec2(1.0, 0.0),
        vec2(0.0, 1.0),
        vec2(0.0, 0.0),
        [0.0, 0.0, 1.0],
    );

    /// The matrix whose top two rows have the columns `x`, `y` and `t` (where the axes and the
    /// origin go before the divide), over the bottom row `w`.
    const fn from_columns(x: Vec2, y: Vec2, t: Vec2, w: [f64; 3]) -> Mat3 {
        Mat3([[x.x, y.x, t.x], [x.y, y.y, t.y], w])
    }
    /// A shift by `t`.
    pub fn translate(t: Vec2) -> Mat3 {
        Mat3::from(Affine::translate(t.x, t.y))
    }
    /// A stretch by `s.x` across and `s.y` down, about the origin.
    pub fn scale(s: Vec2) -> Mat3 {
        Mat3::from(Affine::scale(s.x, s.y))
    }
    /// A turn about the origin, clockwise on screen (y down) for positive `deg`.
    pub fn rotate_deg(deg: f64) -> Mat3 {
        Mat3::from(Affine::rotate_deg(deg))
    }
    #[cfg(test)]
    /// A compositor's 2D layer placement, from the layer's pixels to its parent's: stretch by
    /// `scale_pct` percent and turn by `rotation_deg` about `anchor`, which lands at `position`.
    pub fn layer_2d(anchor: Vec2, position: Vec2, scale_pct: Vec2, rotation_deg: f64) -> Mat3 {
        [
            Mat3::rotate_deg(rotation_deg),
            Mat3::scale(scale_pct / 100.0),
            Mat3::translate(-anchor),
        ]
        .into_iter()
        .fold(Mat3::translate(position), |done, step| done * step)
    }
    /// Where `p` goes before it is divided: across, down, and what the two are divided by.
    #[inline]
    pub fn undivided(&self, p: Vec2) -> [f64; 3] {
        self.0.map(|[px, py, one]| px * p.x + py * p.y + one)
    }
    /// Where the point `p` goes. The divide is skipped where `W` is 1, and where it is 0, which
    /// leaves a point at infinity at its undivided place rather than at infinity.
    pub fn apply(&self, p: Vec2) -> Vec2 {
        let [x, y, w] = self.undivided(p);
        if w == 1.0 || w == 0.0 {
            return vec2(x, y);
        }
        vec2(x / w, y / w)
    }
    /// Where the offset `v` goes under the top-left 2×2 block, without shift or divide: the
    /// derivative of an affine matrix.
    pub fn apply_vec(&self, v: Vec2) -> Vec2 {
        let [[xx, yx, _], [xy, yy, _], _] = self.0;
        vec2(xx * v.x + yx * v.y, xy * v.x + yy * v.y)
    }
    /// Whether the bottom row is `(0, 0, 1)`, its last entry to within `1e-12`.
    pub fn is_affine(&self) -> bool {
        let [g, h, k] = self.0[2];
        g == 0.0 && h == 0.0 && (k - 1.0).abs() < 1e-12
    }
    /// Expanded along the top row.
    pub fn determinant(&self) -> f64 {
        let [[a, b, c], [d, e, f], [g, h, i]] = self.0;
        a * det2(e, f, h, i) - b * det2(d, f, g, i) + c * det2(d, e, g, h)
    }
    /// The adjugate over the determinant, or `None` when the determinant is not finite or is
    /// below `1e-300` in size.
    pub fn inverse(&self) -> Option<Mat3> {
        let det = self.determinant();
        if !(det.is_finite() && det.abs() >= 1e-300) {
            return None;
        }
        let m = &self.0;
        // Entry (i, j) of the adjugate is the cofactor of (j, i): the 2×2 determinant of the
        // rows other than j, top first, and of the columns other than i, in cyclic order from
        // i + 1 and swapped when j is the middle row. The cyclic order flips the sign when i is
        // the middle column and the swap when j is the middle row, which makes (−1)^(i+j).
        let cofactor = |i: usize, j: usize| {
            let (top, bottom) = match j {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            let (mut left, mut right) = ((i + 1) % 3, (i + 2) % 3);
            if j == 1 {
                std::mem::swap(&mut left, &mut right);
            }
            det2(
                m[top][left],
                m[top][right],
                m[bottom][left],
                m[bottom][right],
            )
        };
        Some(Mat3(std::array::from_fn(|i| {
            std::array::from_fn(|j| cofactor(i, j) / det)
        })))
    }
    /// The smallest axis-aligned box holding the image of `r`'s corners.
    pub fn map_rect(&self, r: &Bounds) -> Bounds {
        r.corners()
            .into_iter()
            .fold(Bounds::EMPTY, |mut hull, corner| {
                hull.include(self.apply(corner));
                hull
            })
    }
    /// The geometric mean of how much the map stretches lengths, `√|det|`, for stroke widths and
    /// blur radii in mapped space.
    pub fn mean_scale(&self) -> f64 {
        f64::sqrt(self.determinant().abs())
    }
    /// The perspective map taking the unit square's corners `(0,0), (1,0), (1,1), (0,1)` to
    /// `q[0..4]` in that order (Heckbert, *Fundamentals of Texture Mapping*, 1989, 2.2.3).
    ///
    /// With `Σ = q0 − q1 + q2 − q3`, a zero `Σ` makes `q` a parallelogram and the map affine.
    /// Otherwise the bottom row `(g, h, 1)` solves
    /// `[q1 − q2 | q3 − q2] (g, h)ᵀ = Σ` by Cramer's rule.
    pub fn square_to_quad(q: [Vec2; 4]) -> Mat3 {
        let [q0, q1, q2, q3] = q;
        let (u, v) = (q1 - q0, q3 - q0);
        let skew = q0 - q1 + q2 - q3;
        if skew.x.abs() < 1e-12 && skew.y.abs() < 1e-12 {
            return Mat3::from_columns(u, v, q0, [0.0, 0.0, 1.0]);
        }
        let (l, r) = (q1 - q2, q3 - q2);
        let den = det2(l.x, r.x, l.y, r.y);
        let g = det2(skew.x, r.x, skew.y, r.y) / den;
        let h = det2(l.x, skew.x, l.y, skew.y) / den;
        let x_axis = vec2(u.x + g * q1.x, u.y + g * q1.y);
        let y_axis = vec2(v.x + h * q3.x, v.y + h * q3.y);
        Mat3::from_columns(x_axis, y_axis, q0, [g, h, 1.0])
    }
}

/// The matrix product: `(self · o) p = self (o p)`.
impl Mul for Mat3 {
    type Output = Mat3;
    fn mul(self, o: Mat3) -> Mat3 {
        Mat3(self.0.map(|row| {
            std::array::from_fn(|j| row.iter().zip(&o.0).map(|(x, o_row)| x * o_row[j]).sum())
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How far `there` lands from `here` once `forward` and then `back` move it.
    fn round_trip_error(
        forward: impl Fn(Vec2) -> Vec2,
        back: impl Fn(Vec2) -> Vec2,
        here: Vec2,
    ) -> f64 {
        (back(forward(here)) - here).length()
    }

    #[test]
    fn inverse_roundtrip() {
        let motion = Affine::motion(vec2(960.0, 540.0), vec2(1.5, 0.75), 33.0, vec2(100.0, 50.0));
        let undo = motion
            .inverse()
            .expect("a motion with nonzero scale inverts");
        let error = round_trip_error(|v| motion.apply(v), |v| undo.apply(v), vec2(12.0, -7.0));
        assert!(error < 1e-9, "round trip is off by {error}");
    }

    #[test]
    fn rotation_is_clockwise_on_screen() {
        // With y pointing down, a quarter turn takes +x to +y.
        let turned = Mat3::rotate_deg(90.0).apply(vec2(1.0, 0.0));
        assert!((turned - vec2(0.0, 1.0)).length() < 1e-9, "{turned:?}");
    }

    proptest::proptest! {
        #[test]
        fn mat3_inverse(
            ax in -100.0f64..100.0,
            ay in -100.0f64..100.0,
            size in 10.0f64..400.0,
            turn in -720.0f64..720.0,
        ) {
            let layer = Mat3::layer_2d(vec2(ax, ay), vec2(3.0, 4.0), vec2(size, size * 0.7), turn);
            let undo = layer.inverse().expect("a scaled layer inverts");
            let error = round_trip_error(|v| layer.apply(v), |v| undo.apply(v), vec2(17.0, 23.0));
            proptest::prop_assert!(error < 1e-6);
        }
    }

    fn close3(a: [f64; 3], b: [f64; 3]) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9 * (1.0 + a[k].abs()))
    }

    #[test]
    fn turns_in_depth_go_from_y_to_z_and_from_z_to_x() {
        let about_x = Affine3::IDENTITY.turned_x_deg(90.0);
        assert!(close3(about_x.apply_vec([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]));
        let about_y = Affine3::IDENTITY.turned_y_deg(90.0);
        assert!(close3(about_y.apply_vec([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]));
    }

    /// A placing on the frame, as a clip's geometry makes one.
    fn on_frame() -> impl proptest::strategy::Strategy<Value = Affine> {
        use proptest::strategy::Strategy;
        (
            (-2000.0f64..2000.0, -2000.0f64..2000.0),
            (-4.0f64..4.0, -4.0f64..4.0),
            -720.0f64..720.0,
            (-500.0f64..500.0, -500.0f64..500.0),
        )
            .prop_map(|(position, scale, rotation, anchor)| {
                Affine::motion(
                    vec2(position.0, position.1),
                    vec2(scale.0, scale.1),
                    rotation,
                    vec2(anchor.0, anchor.1),
                )
            })
    }

    /// A placing in depth: one on the frame, turned about x and y and moved.
    fn in_depth() -> impl proptest::strategy::Strategy<Value = Affine3> {
        use proptest::strategy::Strategy;
        (
            on_frame(),
            -360.0f64..360.0,
            -360.0f64..360.0,
            proptest::array::uniform3(-1000.0f64..1000.0),
        )
            .prop_map(|(flat, pitch, yaw, by)| {
                Affine3::from(flat)
                    .turned_x_deg(pitch)
                    .turned_y_deg(yaw)
                    .moved(by)
            })
    }

    proptest::proptest! {
        /// What is on the frame is in depth the case that keeps z: it goes there and back as
        /// it was, and there it places a point, and follows another, to the same numbers.
        #[test]
        fn a_flat_placing_is_the_one_in_depth_that_keeps_z(
            a in on_frame(),
            b in on_frame(),
            p in proptest::array::uniform3(-3000.0f64..3000.0),
        ) {
            proptest::prop_assert_eq!(Affine3::from(a).flat(), Some(a));
            let on = a.apply(vec2(p[0], p[1]));
            proptest::prop_assert_eq!(Affine3::from(a).apply(p), [on.x, on.y, p[2]]);
            let both = Affine3::from(a).then_apply(&Affine3::from(b));
            proptest::prop_assert_eq!(both.flat(), Some(a.then_apply(&b)));
        }

        /// And one that does not keep z is none on the frame.
        #[test]
        fn a_placing_off_the_frame_is_not_flat(
            a in on_frame(),
            back in 0.001f64..1000.0,
            turn in 0.1f64..179.9,
        ) {
            proptest::prop_assert_eq!(Affine3::from(a).moved([0.0, 0.0, back]).flat(), None);
            proptest::prop_assert_eq!(Affine3::from(a).turned_x_deg(turn).flat(), None);
            proptest::prop_assert_eq!(Affine3::from(a).turned_y_deg(turn).flat(), None);
        }

        #[test]
        fn one_placing_after_another_is_their_product(
            a in in_depth(),
            b in in_depth(),
            p in proptest::array::uniform3(-100.0f64..100.0),
        ) {
            let both = a.then_apply(&b);
            let (one, other) = (both.apply(p), a.apply(b.apply(p)));
            proptest::prop_assert!((0..3).all(|k| (one[k] - other[k]).abs() < 1e-6), "{one:?} {other:?}");
            let (one, other) = (both.apply_vec(p), a.apply_vec(b.apply_vec(p)));
            proptest::prop_assert!((0..3).all(|k| (one[k] - other[k]).abs() < 1e-6), "{one:?} {other:?}");
        }

        /// A turn keeps its axis and every length, a point it is made about stays where it
        /// was, and turning back undoes it.
        #[test]
        fn a_turn_about_a_point_is_rigid_and_leaves_the_point(
            about in proptest::array::uniform3(-1000.0f64..1000.0),
            p in proptest::array::uniform3(-1000.0f64..1000.0),
            pitch in -360.0f64..360.0,
            yaw in -360.0f64..360.0,
        ) {
            let away = [-about[0], -about[1], -about[2]];
            let turn = Affine3::IDENTITY.moved(away).turned_x_deg(pitch).turned_y_deg(yaw).moved(about);
            proptest::prop_assert!(close3(turn.apply(about), about));
            let length = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let from = [p[0] - about[0], p[1] - about[1], p[2] - about[2]];
            let to = turn.apply(p);
            let to = [to[0] - about[0], to[1] - about[1], to[2] - about[2]];
            proptest::prop_assert!((length(from) - length(to)).abs() < 1e-6);
            proptest::prop_assert_eq!(Affine3::IDENTITY.turned_x_deg(pitch).apply(p)[0], p[0]);
            proptest::prop_assert_eq!(Affine3::IDENTITY.turned_y_deg(yaw).apply(p)[1], p[1]);
            let back = turn.moved(away).turned_y_deg(-yaw).turned_x_deg(-pitch).moved(about);
            let home = back.apply(p);
            proptest::prop_assert!((0..3).all(|k| (home[k] - p[k]).abs() < 1e-6), "{home:?} {p:?}");
        }
    }
}
