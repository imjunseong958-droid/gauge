//! Unified 3D rigid-body and similarity kinematics on the Lie groups $SE(3)$, $\mathrm{Sim}(3)$,
//! and the 3D Projective Geometric Algebra even subalgebra $\mathbb{R}_{3,0,1}^+$ ([`Motor`]).
//!
//! Gauge's world coordinates are right-handed: `x` runs right, `y` runs down, and `z` runs away
//! from the viewer (`x × y = z`). This module provides:
//! - [`Quat`]: unit quaternions on $SU(2) \to SO(3)$ with $\exp/\log$ and shortest-arc `slerp`.
//! - [`Twist`]: 6-DOF spatial/body velocity $\xi = (\omega, v) \in \mathfrak{se}(3)$.
//! - [`Se3`]: rigid poses with closed-form Rodrigues $\exp/\log$, geodesic interpolation,
//!   Kim–Kim–Shin cumulative cubic Hermite spline interpolation, Adjoint action $\mathrm{Ad}_T$,
//!   lossless bridges to [`Affine3`], [`Camera`], and [`Lens`], and analytical screen-space
//!   optical flow with zoom ([`screen_velocity_with_zoom`], [`screen_velocity`]).
//! - [`Sim3`] and [`Sim3Twist`]: 7-DOF similarity group with exact closed-form $\exp/\log$,
//!   left-invariant geodesic interpolation, and Umeyama closed-form 3D point-cloud alignment.
//! - [`Motor`]: 3D PGA even subalgebra $\mathbb{R}_{3,0,1}^+ \cong \mathrm{Spin}(3)\ltimes\mathbb{R}^3$
//!   with exact $SE(3)$ isomorphism, Plücker-renormalized motor blending (DLB), and the blend of
//!   a weighted sum of motors with its forward and reverse derivative in the sum ([`MotorBlend`]).
//! - [`Ray3`] and [`Plane3`]: exact ray-plane and plane-plane geometric primitives.

use crate::place::{Camera, Lens};
use crate::Affine3;
use serde::{Deserialize, Serialize};
use std::f64::consts::FRAC_PI_2;
use std::ops::{Add, Mul, Neg, Sub};

type Vector = [f64; 3];

#[inline]
fn add(a: Vector, b: Vector) -> Vector {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub(a: Vector, b: Vector) -> Vector {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale(a: Vector, s: f64) -> Vector {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: Vector) -> f64 {
    dot(a, a).sqrt()
}

/// `a · b` of two `[w, x, y, z]` quadruples, summed vector part first and scalar part last.
///
/// That is the order the glTF skinning loop summed in when it held its own `[x, y, z, w]` dual
/// quaternions. [`Motor`] keeps it, so that the hemisphere a bone's rotor is found in (a dot
/// within rounding of zero, at a half turn) and every corner a skin places are bit for bit what
/// they were.
#[inline]
fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[0] * b[0]
}

/// Unit quaternion `[w, x, y, z]` representing a 3D rotation in $SO(3)$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    pub const fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    /// Construct from glTF `[x, y, z, w]` quaternion storage order.
    #[inline]
    pub const fn from_xyzw([x, y, z, w]: [f64; 4]) -> Self {
        Self { w, x, y, z }
    }

    /// Export to glTF `[x, y, z, w]` quaternion storage order.
    #[inline]
    pub const fn to_xyzw(self) -> [f64; 4] {
        [self.x, self.y, self.z, self.w]
    }

    /// Conjugate by $C = \operatorname{diag}(1, -1, -1)$ (glTF ↔ Gauge World involution).
    #[inline]
    pub const fn conjugate_gltf_world(self) -> Self {
        Self {
            w: self.w,
            x: self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    /// Build a unit quaternion from intrinsic ZYX (roll-yaw-pitch) Euler angles in degrees:
    /// `R_z(rz) * R_y(ry) * R_x(rx)`.
    pub fn from_euler_zyx_deg(rx_deg: f64, ry_deg: f64, rz_deg: f64) -> Self {
        Self::euler_zyx_deg_product(rx_deg, ry_deg, rz_deg).normalized()
    }

    /// The product `R_z(rz) * R_y(ry) * R_x(rx)` written out, in degrees, as it comes:
    /// [`Self::from_euler_zyx_deg`] before it is brought to unit length, which it has but for
    /// rounding. A writer that has always put these numbers down as they come (a glTF node's
    /// rotation) takes them from here, and so writes what it wrote.
    pub fn euler_zyx_deg_product(rx_deg: f64, ry_deg: f64, rz_deg: f64) -> Self {
        let (sx, cx) = (rx_deg.to_radians() * 0.5).sin_cos();
        let (sy, cy) = (ry_deg.to_radians() * 0.5).sin_cos();
        let (sz, cz) = (rz_deg.to_radians() * 0.5).sin_cos();
        Self {
            w: cx * cy * cz + sx * sy * sz,
            x: sx * cy * cz - cx * sy * sz,
            y: cx * sy * cz + sx * cy * sz,
            z: cx * cy * sz - sx * sy * cz,
        }
    }

    /// Normalize to unit length, returning [`Self::IDENTITY`] for degenerate zero quaternions.
    pub fn normalized(self) -> Self {
        let len = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if len <= 1e-15 || !len.is_finite() {
            return Self::IDENTITY;
        }
        let inv = 1.0 / len;
        Self {
            w: self.w * inv,
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
        }
    }

    /// Conjugate (equals the inverse for unit quaternions).
    #[inline]
    pub const fn conjugate(self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    /// Inverse rotation.
    #[inline]
    pub fn inverse(self) -> Self {
        self.normalized().conjugate()
    }

    /// Rotation by `angle_rad` radians around `axis` (right-handed).
    pub fn from_axis_angle(axis: Vector, angle_rad: f64) -> Self {
        let len = norm(axis);
        if len <= 1e-15 {
            return Self::IDENTITY;
        }
        let (s, c) = (0.5 * angle_rad).sin_cos();
        let k = s / len;
        Self {
            w: c,
            x: axis[0] * k,
            y: axis[1] * k,
            z: axis[2] * k,
        }
        .normalized()
    }

    /// Exponential map $\exp: \mathfrak{so}(3) \to SO(3)$ mapping a rotation vector `omega`
    /// (axis times angle in radians) to a unit quaternion.
    pub fn exp(omega: Vector) -> Self {
        let theta2 = dot(omega, omega);
        let (c, sinc_half) = if theta2 < 1e-10 {
            let t2 = theta2;
            (
                1.0 - t2 / 8.0 + t2 * t2 / 384.0,
                0.5 - t2 / 48.0 + t2 * t2 / 3840.0,
            )
        } else {
            let theta = theta2.sqrt();
            let half = 0.5 * theta;
            (half.cos(), half.sin() / theta)
        };
        Self {
            w: c,
            x: omega[0] * sinc_half,
            y: omega[1] * sinc_half,
            z: omega[2] * sinc_half,
        }
        .normalized()
    }

    /// Logarithm map $\log: SO(3) \to \mathfrak{so}(3)$ returning the minimal rotation vector
    /// with $\|\omega\| \le \pi$.
    pub fn log(self) -> Vector {
        let q = self.normalized();
        // Canonical hemisphere w >= 0 gives the shortest geodesic (angle in [0, pi]).
        let (w, v) = if q.w < 0.0 {
            (-q.w, [-q.x, -q.y, -q.z])
        } else {
            (q.w, [q.x, q.y, q.z])
        };
        let v_norm = norm(v);
        if v_norm < 1e-10 {
            // 2 * atan2(v_norm, w) / v_norm = 2 / w * (1 - v_norm^2 / (3 w^2) + ...)
            let inv_w = 1.0 / w.max(1e-15);
            let ratio = v_norm * inv_w;
            let factor = 2.0 * inv_w * (1.0 - ratio * ratio / 3.0);
            scale(v, factor)
        } else {
            let theta = 2.0 * v_norm.atan2(w);
            scale(v, theta / v_norm)
        }
    }

    /// Rotate a 3D vector by this unit quaternion (`q * [0, v] * q^{-1}`).
    #[inline]
    pub fn rotate_vec(self, v: Vector) -> Vector {
        let u = [self.x, self.y, self.z];
        let t = scale(cross(u, v), 2.0);
        add(add(v, scale(t, self.w)), cross(u, t))
    }

    /// Shortest-arc geodesic spherical linear interpolation on $SO(3)$.
    pub fn slerp(self, other: Self, t: f64) -> Self {
        let a = self.normalized();
        let b = other.normalized();
        let d = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
        let b = if d < 0.0 {
            Self::new(-b.w, -b.x, -b.y, -b.z)
        } else {
            b
        };
        let d = d.abs().min(1.0);
        if d > 1.0 - 1e-8 {
            return Self::new(
                a.w + (b.w - a.w) * t,
                a.x + (b.x - a.x) * t,
                a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t,
            )
            .normalized();
        }
        let theta = d.acos();
        let sin_theta = theta.sin();
        let wa = ((1.0 - t) * theta).sin() / sin_theta;
        let wb = (t * theta).sin() / sin_theta;
        Self::new(
            wa * a.w + wb * b.w,
            wa * a.x + wb * b.x,
            wa * a.y + wb * b.y,
            wa * a.z + wb * b.z,
        )
        .normalized()
    }

    /// Basis columns `[x, y, z]` of the 3×3 rotation matrix.
    pub fn to_basis(self) -> [Vector; 3] {
        [
            self.rotate_vec([1.0, 0.0, 0.0]),
            self.rotate_vec([0.0, 1.0, 0.0]),
            self.rotate_vec([0.0, 0.0, 1.0]),
        ]
    }

    /// Construct a unit quaternion from right-handed orthonormal basis columns `(x, y, z)` using
    /// Shepperd's numerically stable extraction.
    pub fn from_basis(x: Vector, y: Vector, z: Vector) -> Self {
        Self::shepperd(x, y, z).normalized()
    }

    /// Shepperd's extraction from basis columns `(x, y, z)`, not yet brought to unit length: a
    /// basis that is not quite orthonormal gives a quaternion that is not quite unit.
    fn shepperd(x: Vector, y: Vector, z: Vector) -> Self {
        // Matrix entries R[row][col] where columns are x, y, z.
        let (m00, m10, m20) = (x[0], x[1], x[2]);
        let (m01, m11, m21) = (y[0], y[1], y[2]);
        let (m02, m12, m22) = (z[0], z[1], z[2]);
        let trace = m00 + m11 + m22;
        if trace > 0.0 {
            let s = (trace + 1.0).max(1e-18).sqrt() * 2.0;
            Self::new(0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).max(1e-18).sqrt() * 2.0;
            Self::new((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).max(1e-18).sqrt() * 2.0;
            Self::new((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
        } else {
            let s = (1.0 + m22 - m00 - m11).max(1e-18).sqrt() * 2.0;
            Self::new((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
        }
    }

    /// Gauge's camera Euler convention: `Ry(pan) * Rx(tilt) * Rz(roll)` in degrees.
    pub fn from_euler_yxz_deg(tilt: f64, pan: f64, roll: f64) -> Self {
        let qy = Self::from_axis_angle([0.0, 1.0, 0.0], pan.to_radians());
        let qx = Self::from_axis_angle([1.0, 0.0, 0.0], tilt.to_radians());
        let qz = Self::from_axis_angle([0.0, 0.0, 1.0], roll.to_radians());
        qy * qx * qz
    }

    /// Extract `(tilt, pan, roll)` in degrees matching [`Self::from_euler_yxz_deg`].
    pub fn to_euler_yxz_deg(self) -> (f64, f64, f64) {
        let [right, down, forward] = self.to_basis();
        // forward = [sin(pan)*cos(tilt), -sin(tilt), cos(pan)*cos(tilt)]
        // Check: Rx(tilt) * [0,0,1] = [0, -sin(tilt), cos(tilt)], then Ry(pan) maps that to
        // [sin(pan)*cos(tilt), -sin(tilt), cos(pan)*cos(tilt)].
        // The tilt from its sine and its cosine both, which is exact close to the pole, where
        // the arcsine of the sine alone has lost half its digits.
        let cos_tilt = right[1].hypot(down[1]);
        let tilt = if cos_tilt <= 1e-14 {
            FRAC_PI_2.copysign(-forward[1])
        } else {
            (-forward[1]).atan2(cos_tilt)
        };
        if cos_tilt <= 1e-7 {
            // At the pole pan and roll turn about one axis, and the pan is given all of it.
            // So it is this close to the pole too, where which of the two a turn is would
            // hang on what rounding left of `forward`: the turn read back is then off by
            // as much as the tilt is short of the pole, which is under 6e-6 of a degree.
            let pan = (-right[2]).atan2(right[0]);
            return (tilt.to_degrees(), pan.to_degrees(), 0.0);
        }
        let pan = forward[0].atan2(forward[2]);
        // The roll is what is left of the turn once the tilt and the pan are undone, so the
        // three together are the turn to the last digit: near the pole the pan alone is not
        // known that well, and the roll makes up what it is off by.
        let (sin_pan, cos_pan) = pan.sin_cos();
        let (sin_tilt, cos_of_tilt) = tilt.sin_cos();
        let roll = (cos_of_tilt * right[1] + sin_tilt * (sin_pan * right[0] + cos_pan * right[2]))
            .atan2(cos_pan * right[0] - sin_pan * right[2])
            + 0.0;
        (tilt.to_degrees(), pan.to_degrees(), roll.to_degrees())
    }
}

impl Mul for Quat {
    type Output = Self;
    #[inline]
    fn mul(self, r: Self) -> Self {
        Self {
            w: self.w * r.w - self.x * r.x - self.y * r.y - self.z * r.z,
            x: self.w * r.x + self.x * r.w + self.y * r.z - self.z * r.y,
            y: self.w * r.y - self.x * r.z + self.y * r.w + self.z * r.x,
            z: self.w * r.z + self.x * r.y - self.y * r.x + self.z * r.w,
        }
    }
}

/// 6-DOF Lie algebra element $\xi = (\omega, v) \in \mathfrak{se}(3)$: angular velocity `omega`
/// (rad/s) and linear velocity `v` (world units/s).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Twist {
    pub omega: Vector,
    pub v: Vector,
}

impl Twist {
    pub const ZERO: Self = Self {
        omega: [0.0; 3],
        v: [0.0; 3],
    };

    pub const fn new(omega: Vector, v: Vector) -> Self {
        Self { omega, v }
    }

    pub const fn linear(v: Vector) -> Self {
        Self { omega: [0.0; 3], v }
    }

    pub const fn angular(omega: Vector) -> Self {
        Self { omega, v: [0.0; 3] }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            omega: scale(self.omega, s),
            v: scale(self.v, s),
        }
    }

    /// Spatial velocity $\dot{p} = \omega \times p + v$ of a point `p` rigidly moving under this
    /// spatial twist.
    #[inline]
    pub fn point_velocity(self, p: Vector) -> Vector {
        add(cross(self.omega, p), self.v)
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        dot(self.omega, self.omega) + dot(self.v, self.v)
    }
}

impl Add for Twist {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            omega: add(self.omega, rhs.omega),
            v: add(self.v, rhs.v),
        }
    }
}

impl Sub for Twist {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            omega: sub(self.omega, rhs.omega),
            v: sub(self.v, rhs.v),
        }
    }
}

impl Neg for Twist {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            omega: scale(self.omega, -1.0),
            v: scale(self.v, -1.0),
        }
    }
}

// The numbers a turn by an angle `th` is written with, and the one its inverse needs, each
// as accurate as a float is at every angle. Written as they stand in a textbook
// (`(1 - cos th) / th^2`, `(th - sin th) / th^3`, `(1 - (th/2) cot(th/2)) / th^2`) they take
// the difference of two nearly equal numbers at a small angle and lose most of their digits:
// so the first is written as a square, which has no difference in it, and the other two are
// summed as series below half a radian, to as many terms as are exact to the last digit
// there.
// The Python package's `world.py` does the same.

/// `(1 - cos(th)) / th^2`, as `2 sin^2(th/2) / th^2`.
fn cosc(theta2: f64) -> f64 {
    if theta2 < 1e-10 {
        return 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0;
    }
    let half = 0.5 * theta2.sqrt();
    let s = half.sin() / half;
    0.5 * s * s
}

/// `(th - sin(th)) / th^3`.
fn sincc(theta2: f64) -> f64 {
    if theta2 < 0.25 {
        return 1.0 / 6.0
            + theta2
                * (-1.0 / 120.0
                    + theta2
                        * (1.0 / 5040.0
                            + theta2
                                * (-1.0 / 362_880.0
                                    + theta2 * (1.0 / 39_916_800.0 - theta2 / 6_227_020_800.0))));
    }
    let theta = theta2.sqrt();
    (theta - theta.sin()) / (theta2 * theta)
}

/// `(1 - (th/2) cot(th/2)) / th^2`.
fn cotc(theta2: f64) -> f64 {
    if theta2 < 0.25 {
        let h2 = 0.25 * theta2;
        return 1.0 / 12.0
            + h2 * (1.0 / 180.0
                + h2 * (1.0 / 1890.0
                    + h2 * (1.0 / 18_900.0
                        + h2 * (1.0 / 187_110.0
                            + h2 * (691.0 / 1_277_025_750.0
                                + h2 * (1.0 / 18_243_225.0
                                    + h2 * (3617.0 / 651_283_132_500.0)))))));
    }
    let half = 0.5 * theta2.sqrt();
    (1.0 - half * half.cos() / half.sin()) / theta2
}

/// Apply the $SO(3)$ left Jacobian $V(\omega)$ to `v`.
pub fn left_jacobian_apply(omega: Vector, v: Vector) -> Vector {
    let theta2 = dot(omega, omega);
    let w_x_v = cross(omega, v);
    let w_x_w_x_v = cross(omega, w_x_v);
    add(
        add(v, scale(w_x_v, cosc(theta2))),
        scale(w_x_w_x_v, sincc(theta2)),
    )
}

/// Apply the inverse $SO(3)$ left Jacobian $V(\omega)^{-1}$ to `t`.
pub fn left_jacobian_inv_apply(omega: Vector, t: Vector) -> Vector {
    let theta2 = dot(omega, omega);
    let w_x_t = cross(omega, t);
    let w_x_w_x_t = cross(omega, w_x_t);
    add(sub(t, scale(w_x_t, 0.5)), scale(w_x_w_x_t, cotc(theta2)))
}

/// A 3D rigid-body pose $T = (R, t) \in SE(3)$ acting on points as $p \mapsto R p + t$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Se3 {
    pub rot: Quat,
    pub trans: Vector,
}

impl Se3 {
    pub const IDENTITY: Self = Self {
        rot: Quat::IDENTITY,
        trans: [0.0; 3],
    };

    pub const fn new(rot: Quat, trans: Vector) -> Self {
        Self { rot, trans }
    }

    pub const fn from_translation(trans: Vector) -> Self {
        Self {
            rot: Quat::IDENTITY,
            trans,
        }
    }

    pub const fn from_rotation(rot: Quat) -> Self {
        Self {
            rot,
            trans: [0.0; 3],
        }
    }

    /// Build an orthonormal right-handed Gauge camera pose (`+X` right, `+Y` down, `+Z` forward)
    /// placed at `eye` and looking directly at `target`.
    pub fn look_at(eye: Vector, target: Vector) -> Self {
        let f = sub(target, eye);
        let f_len = norm(f);
        if f_len <= 1e-12 || !f_len.is_finite() {
            return Self::from_translation(eye);
        }
        let forward = scale(f, 1.0 / f_len);
        // World down is +Y in Gauge coordinates; right = down × forward (x × y = z => y × z = x).
        let world_down = [0.0, 1.0, 0.0];
        let mut right = cross(world_down, forward);
        let r_len = norm(right);
        if r_len <= 1e-9 || !r_len.is_finite() {
            // Near vertical pole: pick a reference orthogonal to forward (world +Z) so the basis
            // remains strictly orthonormal even for tiny non-zero horizontal components.
            let alt = cross([0.0, 0.0, 1.0], forward);
            let a_len = norm(alt);
            right = if a_len > 1e-12 && a_len.is_finite() {
                scale(alt, 1.0 / a_len)
            } else {
                [1.0, 0.0, 0.0]
            };
        } else {
            right = scale(right, 1.0 / r_len);
        }
        let down_raw = cross(forward, right);
        let d_len = norm(down_raw);
        let down = if d_len > 1e-12 && d_len.is_finite() {
            scale(down_raw, 1.0 / d_len)
        } else {
            down_raw
        };
        Self::new(Quat::from_basis(right, down, forward), eye)
    }

    /// Group product `self * rhs`: apply `rhs` first, then `self`.
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        Self {
            rot: (self.rot * rhs.rot).normalized(),
            trans: add(self.rot.rotate_vec(rhs.trans), self.trans),
        }
    }

    /// Group inverse $T^{-1} = (R^T, -R^T t)$.
    #[inline]
    pub fn inverse(&self) -> Self {
        let inv_rot = self.rot.inverse();
        Self {
            rot: inv_rot,
            trans: scale(inv_rot.rotate_vec(self.trans), -1.0),
        }
    }

    /// Transform a 3D point: $R p + t$.
    #[inline]
    pub fn apply_point(&self, p: Vector) -> Vector {
        add(self.rot.rotate_vec(p), self.trans)
    }

    /// Transform a 3D direction vector: $R v$.
    #[inline]
    pub fn apply_vec(&self, v: Vector) -> Vector {
        self.rot.rotate_vec(v)
    }

    /// Exponential map $\exp: \mathfrak{se}(3) \to SE(3)$ (exact screw motion).
    pub fn exp(twist: Twist) -> Self {
        Self {
            rot: Quat::exp(twist.omega),
            trans: left_jacobian_apply(twist.omega, twist.v),
        }
    }

    /// Logarithm map $\log: SE(3) \to \mathfrak{se}(3)$.
    pub fn log(&self) -> Twist {
        let omega = self.rot.log();
        let v = left_jacobian_inv_apply(omega, self.trans);
        Twist { omega, v }
    }

    /// Left-invariant geodesic interpolation on $SE(3)$ with constant body-frame twist.
    pub fn interpolate(&self, other: &Self, t: f64) -> Self {
        let delta = self.inverse().compose(other).log();
        self.compose(&Self::exp(delta.scale(t)))
    }

    /// Cumulative cubic Hermite interpolation on $SE(3)$ (Kim–Kim–Shin / Crouch–Silva Leite)
    /// between `self` (body-frame tangent twist `v0` in units/s) and `other` (body-frame tangent
    /// twist `v1` in units/s) over a segment of duration `dt` at normalized parameter `u` in `[0, 1]`.
    ///
    /// Uses cumulative Bernstein basis functions $\tilde{\beta}_1(u) = 1 - (1 - u)^3$,
    /// $\tilde{\beta}_2(u) = 3u^2 - 2u^3$, $\tilde{\beta}_3(u) = u^3$, guaranteeing exact endpoint
    /// interpolation, exact endpoint body-frame twists $v_0, v_1$, and exact $SE(3)$ left-invariance.
    pub fn interpolate_cubic(&self, v0: Twist, other: &Self, v1: Twist, dt: f64, u: f64) -> Self {
        if !dt.is_finite() || dt <= 1e-12 {
            return self.interpolate(other, u);
        }
        let w1 = v0.scale(dt / 3.0);
        let w3 = v1.scale(dt / 3.0);
        let rel = self.inverse().compose(other);
        let w2 = Self::exp(-w1).compose(&rel).compose(&Self::exp(-w3)).log();
        let one_minus_u = 1.0 - u;
        let u2 = u * u;
        let u3 = u2 * u;
        let b1 = 1.0 - one_minus_u * one_minus_u * one_minus_u;
        let b2 = 3.0 * u2 - 2.0 * u3;
        let b3 = u3;
        self.compose(&Self::exp(w1.scale(b1)))
            .compose(&Self::exp(w2.scale(b2)))
            .compose(&Self::exp(w3.scale(b3)))
    }

    /// Evaluate a cumulative cubic Hermite spline on $SE(3)$ through time-sorted keyframes
    /// `keys: &[(f64, Se3)]` at time `t`.
    ///
    /// - Empty `keys` returns [`Self::IDENTITY`]; 1 key returns that pose; `t` outside the time
    ///   range clamps to the boundary pose; 2 keys reduces identically to [`Self::interpolate`].
    /// - For $\ge 3$ keys, interior body-frame tangent twists $\xi_i$ are the time-weighted
    ///   Catmull–Rom average of adjacent chord twists (reducing to $\frac{1}{2}(\xi_i^- + \xi_i^+)$
    ///   on uniform intervals) and boundary twists equal their adjacent chord twist, giving exact
    ///   keyframe interpolation, $C^1$ body-frame twist continuity across all interior keyframes,
    ///   and exact $SE(3)$ left-invariance.
    pub fn eval_cubic_spline(keys: &[(f64, Self)], t: f64) -> Self {
        let Some(&(first_t, first_pose)) = keys.first() else {
            return Self::IDENTITY;
        };
        let Some(&(last_t, last_pose)) = keys.last() else {
            return first_pose;
        };
        if keys.len() == 1 || !t.is_finite() || t <= first_t {
            return first_pose;
        }
        if t >= last_t {
            return last_pose;
        }
        if keys.len() == 2 {
            let dt = last_t - first_t;
            if dt <= 1e-12 {
                return first_pose;
            }
            return first_pose.interpolate(&last_pose, (t - first_t) / dt);
        }

        let idx = keys.partition_point(|&(kt, _)| kt <= t);
        let seg = idx.saturating_sub(1).min(keys.len() - 2);
        let (t0, p0) = keys[seg];
        let (t1, p1) = keys[seg + 1];
        let dt = t1 - t0;
        if dt <= 1e-12 {
            return p0;
        }

        let chord = |a: usize, b: usize| -> Option<(f64, Twist)> {
            let span = keys[b].0 - keys[a].0;
            if span > 1e-12 {
                let delta = keys[a].1.inverse().compose(&keys[b].1).log();
                Some((span, delta.scale(1.0 / span)))
            } else {
                None
            }
        };

        let last_idx = keys.len() - 1;
        let tangent = |k: usize| -> Twist {
            if k == 0 {
                chord(0, 1).map_or(Twist::ZERO, |(_, xi)| xi)
            } else if k == last_idx {
                chord(last_idx - 1, last_idx).map_or(Twist::ZERO, |(_, xi)| xi)
            } else {
                match (chord(k - 1, k), chord(k, k + 1)) {
                    (Some((dt_l, xi_l)), Some((dt_r, xi_r))) => {
                        let inv_sum = 1.0 / (dt_l + dt_r);
                        xi_l.scale(dt_r * inv_sum) + xi_r.scale(dt_l * inv_sum)
                    }
                    (Some((_, xi)), None) | (None, Some((_, xi))) => xi,
                    (None, None) => Twist::ZERO,
                }
            }
        };

        let v0 = tangent(seg);
        let v1 = tangent(seg + 1);
        let u = (t - t0) / dt;
        p0.interpolate_cubic(v0, &p1, v1, dt, u)
    }

    /// Adjoint action $\mathrm{Ad}_T(\xi)$ mapping a twist in the child frame to the parent frame:
    /// $\omega' = R \omega$, $v' = t \times (R \omega) + R v$.
    pub fn adjoint(&self, twist: Twist) -> Twist {
        let omega = self.rot.rotate_vec(twist.omega);
        let v = add(cross(self.trans, omega), self.rot.rotate_vec(twist.v));
        Twist { omega, v }
    }

    /// 6×6 Adjoint matrix $\mathrm{Ad}_T$ acting on $[\omega_x, \omega_y, \omega_z, v_x, v_y, v_z]^T$.
    pub fn adjoint_matrix(&self) -> [[f64; 6]; 6] {
        let cols = self.rot.to_basis();
        let mut m = [[0.0; 6]; 6];
        for (col, basis) in cols.iter().enumerate() {
            let t_x_r = cross(self.trans, *basis);
            for row in 0..3 {
                m[row][col] = basis[row];
                m[row + 3][col] = t_x_r[row];
                m[row + 3][col + 3] = basis[row];
            }
        }
        m
    }

    /// Lossless conversion to Gauge's [`Affine3`].
    pub fn to_affine3(&self) -> Affine3 {
        let [x, y, z] = self.rot.to_basis();
        Affine3 {
            x,
            y,
            z,
            t: self.trans,
        }
    }

    /// Extract a rigid [`Se3`] from an [`Affine3`] when its linear part is a proper right-handed
    /// orthonormal basis (`R^T R = I`, `det(R) = +1`) within `1e-5`.
    pub fn try_from_affine3(a: &Affine3) -> Option<Self> {
        let eps = 1e-5;
        let ok_unit = |v: Vector| (dot(v, v) - 1.0).abs() <= eps;
        let ok_orth = |u: Vector, v: Vector| dot(u, v).abs() <= eps;
        if !(ok_unit(a.x) && ok_unit(a.y) && ok_unit(a.z))
            || !(ok_orth(a.x, a.y) && ok_orth(a.y, a.z) && ok_orth(a.z, a.x))
        {
            return None;
        }
        let det = dot(cross(a.x, a.y), a.z);
        if (det - 1.0).abs() > eps {
            return None;
        }
        Some(Self {
            rot: Quat::from_basis(a.x, a.y, a.z),
            trans: a.t,
        })
    }

    /// Pose of a [`Camera`] in world coordinates (maps camera-local `[right, down, forward]` to
    /// world points).
    pub fn from_camera(camera: &Camera) -> Self {
        Self {
            rot: Quat::from_basis(camera.right, camera.down, camera.forward),
            trans: camera.eye,
        }
    }

    /// Build a [`Camera`] from this world-from-camera pose and optical intrinsics.
    pub fn to_camera(&self, focal: f64, center: (f64, f64), height: f64) -> Camera {
        let [right, down, forward] = self.rot.to_basis();
        Camera {
            eye: self.trans,
            right,
            down,
            forward,
            focal,
            center,
            height,
        }
    }

    /// World pose of a [`Lens`] on a frame of `(width, height)` pixels, matching
    /// [`Camera::of`] with no parent rig.
    pub fn from_lens(lens: &Lens, (width, height): (f64, f64)) -> Self {
        let rest_dist = height / 2.0 / (Camera::RESTING_FOV.to_radians() / 2.0).tan();
        let eye = [
            lens.at[0] * width,
            lens.at[1] * height,
            lens.at[2] * height - rest_dist,
        ];
        Self {
            rot: Quat::from_euler_yxz_deg(lens.tilt, lens.pan, lens.roll),
            trans: eye,
        }
    }

    /// Convert this camera world pose back into a [`Lens`] on a frame of `(width, height)` pixels.
    pub fn to_lens(&self, (width, height): (f64, f64), fov: f64) -> Lens {
        let rest_dist = height / 2.0 / (Camera::RESTING_FOV.to_radians() / 2.0).tan();
        let (tilt, pan, roll) = self.rot.to_euler_yxz_deg();
        let w = width.max(1e-9);
        let h = height.max(1e-9);
        Lens {
            at: [
                self.trans[0] / w,
                self.trans[1] / h,
                (self.trans[2] + rest_dist) / h,
            ],
            tilt,
            pan,
            roll,
            fov,
        }
    }
}

impl Mul for Se3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.compose(&rhs)
    }
}

/// 7-DOF Lie algebra element $\xi = (\omega, v, \sigma) \in \mathfrak{sim}(3)$: angular velocity
/// `omega` (rad/s), linear velocity `v` (world units/s), and log-scale velocity `sigma`
/// ($\dot{s}/s$).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sim3Twist {
    pub omega: Vector,
    pub v: Vector,
    pub sigma: f64,
}

impl Sim3Twist {
    pub const ZERO: Self = Self {
        omega: [0.0; 3],
        v: [0.0; 3],
        sigma: 0.0,
    };

    pub const fn new(omega: Vector, v: Vector, sigma: f64) -> Self {
        Self { omega, v, sigma }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            omega: scale(self.omega, s),
            v: scale(self.v, s),
            sigma: self.sigma * s,
        }
    }
}

impl Add for Sim3Twist {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            omega: add(self.omega, rhs.omega),
            v: add(self.v, rhs.v),
            sigma: self.sigma + rhs.sigma,
        }
    }
}

impl Sub for Sim3Twist {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            omega: sub(self.omega, rhs.omega),
            v: sub(self.v, rhs.v),
            sigma: self.sigma - rhs.sigma,
        }
    }
}

impl Neg for Sim3Twist {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            omega: scale(self.omega, -1.0),
            v: scale(self.v, -1.0),
            sigma: -self.sigma,
        }
    }
}

/// Exact coefficients `(c0, c1, c2)` of the $\mathrm{Sim}(3)$ translation Jacobian
/// $W(\sigma, \omega) = \int_0^1 e^{(\sigma I + [\omega]_\times) s} ds = c_0 I + c_1 [\omega]_\times + c_2 [\omega]_\times^2$.
///
/// Uses the exact 14-term commutative power series inside $\sqrt{\sigma^2 + \|\omega\|^2} < 0.05$
/// (error $< 10^{-28}$) and the algebraic cancellation-free closed form outside.
fn sim3_w_coeffs(sigma: f64, theta2: f64) -> (f64, f64, f64) {
    let r2 = sigma * sigma + theta2;
    if r2 < 2.5e-3 {
        let mut c0 = 1.0;
        let mut c1 = 0.0;
        let mut c2 = 0.0;
        let (mut p0, mut p1, mut p2) = (1.0, 0.0, 0.0);
        for k in 1..=14 {
            let inv_denom = 1.0 / ((k + 1) as f64);
            let n0 = (sigma * p0) * inv_denom;
            let n1 = (sigma * p1 + p0 - theta2 * p2) * inv_denom;
            let n2 = (sigma * p2 + p1) * inv_denom;
            p0 = n0;
            p1 = n1;
            p2 = n2;
            c0 += p0;
            c1 += p1;
            c2 += p2;
        }
        return (c0, c1, c2);
    }

    let e_sig = sigma.exp();
    let exp_m1 = sigma.exp_m1();
    let c0 = if sigma.abs() < 1e-6 {
        1.0 + sigma * (0.5 + sigma * (1.0 / 6.0 + sigma * (1.0 / 24.0 + sigma / 120.0)))
    } else {
        exp_m1 / sigma
    };
    let (sinc, cosc) = if theta2 < 1e-8 {
        (
            1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0,
            0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
        )
    } else {
        let theta = theta2.sqrt();
        let sin_half = (0.5 * theta).sin();
        (theta.sin() / theta, 2.0 * sin_half * sin_half / theta2)
    };
    let inv_r2 = 1.0 / r2;
    // 1 - e^sigma * cos(theta) = -(e^sigma - 1) + e^sigma * (1 - cos(theta)).
    let one_minus_e_cos = -exp_m1 + e_sig * (theta2 * cosc);
    let c1 = (one_minus_e_cos + sigma * e_sig * sinc) * inv_r2;
    let c2 = (c0 + sigma * e_sig * cosc - e_sig * sinc) * inv_r2;
    (c0, c1, c2)
}

/// Exact inverse coefficients `(d0, d1, d2)` of $W(\sigma, \omega)^{-1}$ in the algebra
/// $\mathrm{span}\{I, [\omega]_\times, [\omega]_\times^2\}$.
fn sim3_w_inv_coeffs(sigma: f64, theta2: f64) -> (f64, f64, f64) {
    let (c0, c1, c2) = sim3_w_coeffs(sigma, theta2);
    let m = c0.abs().max(c1.abs()).max(c2.abs()).max(1e-300);
    let sc0 = c0 / m;
    let sc1 = c1 / m;
    let sc2 = c2 / m;
    let a = sc0 - theta2 * sc2;
    let delta = a * a + theta2 * sc1 * sc1;
    let d0 = 1.0 / c0;
    let d1 = -sc1 / (m * delta);
    let d2 = (sc1 * sc1 - a * sc2) / (m * sc0 * delta);
    (d0, d1, d2)
}

#[inline]
fn apply_rodrigues_poly(omega: Vector, v: Vector, c0: f64, c1: f64, c2: f64) -> Vector {
    let w_x_v = cross(omega, v);
    let w_x_w_x_v = cross(omega, w_x_v);
    add(add(scale(v, c0), scale(w_x_v, c1)), scale(w_x_w_x_v, c2))
}

/// Deterministic cyclic Jacobi eigendecomposition of a 3×3 real symmetric matrix `m`.
/// Returns `(eigenvalues, eigenvectors)` where column `c` of `eigenvectors` (`v[row][c]`)
/// is the unit eigenvector for `eigenvalues[c]`.
fn jacobi_eigen_sym3(mut m: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const PAIRS: [(usize, usize, usize); 3] = [(0, 1, 2), (0, 2, 1), (1, 2, 0)];
    for _ in 0..50 {
        let mut max_off = 0.0f64;
        for &(p, q, r) in &PAIRS {
            let mpq = m[p][q];
            max_off = max_off.max(mpq.abs());
            let scale_pq = (m[p][p].abs() + m[q][q].abs()).max(1e-300);
            if mpq.abs() <= 1e-15 * scale_pq {
                continue;
            }
            let tau = (m[q][q] - m[p][p]) / (2.0 * mpq);
            let t = if tau >= 0.0 {
                1.0 / (tau + tau.hypot(1.0))
            } else {
                -1.0 / (-tau + tau.hypot(1.0))
            };
            let c = 1.0 / t.hypot(1.0);
            let s = t * c;

            let mpp = m[p][p];
            let mqq = m[q][q];
            let mrp = m[r][p];
            let mrq = m[r][q];
            m[p][p] = mpp - t * mpq;
            m[q][q] = mqq + t * mpq;
            m[p][q] = 0.0;
            m[q][p] = 0.0;
            let new_rp = c * mrp - s * mrq;
            let new_rq = s * mrp + c * mrq;
            m[r][p] = new_rp;
            m[p][r] = new_rp;
            m[r][q] = new_rq;
            m[q][r] = new_rq;

            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
        let diag_scale = (m[0][0].abs() + m[1][1].abs() + m[2][2].abs()).max(1e-300);
        if max_off <= 1e-15 * diag_scale {
            break;
        }
    }
    ([m[0][0], m[1][1], m[2][2]], v)
}

/// A 3D similarity transform $S = (s, R, t) \in \mathrm{Sim}(3)$ with uniform positive scale
/// `scale > 0`, acting on points as $p \mapsto s R p + t$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sim3 {
    pub scale: f64,
    pub rot: Quat,
    pub trans: Vector,
}

impl Default for Sim3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Sim3 {
    pub const IDENTITY: Self = Self {
        scale: 1.0,
        rot: Quat::IDENTITY,
        trans: [0.0; 3],
    };

    pub const fn new(scale: f64, rot: Quat, trans: Vector) -> Self {
        Self { scale, rot, trans }
    }

    /// Embed a rigid [`Se3`] pose into $\mathrm{Sim}(3)$ with unit scale.
    pub const fn from_se3(pose: &Se3) -> Self {
        Self {
            scale: 1.0,
            rot: pose.rot,
            trans: pose.trans,
        }
    }

    /// Project to [`Se3`] by dropping the uniform scale factor.
    pub const fn to_se3(&self) -> Se3 {
        Se3 {
            rot: self.rot,
            trans: self.trans,
        }
    }

    /// Group product `self * rhs`: apply `rhs` first, then `self`.
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        Self {
            scale: self.scale * rhs.scale,
            rot: (self.rot * rhs.rot).normalized(),
            trans: add(
                scale(self.rot.rotate_vec(rhs.trans), self.scale),
                self.trans,
            ),
        }
    }

    /// Group inverse $S^{-1} = (s^{-1}, R^T, -s^{-1} R^T t)$.
    #[inline]
    pub fn inverse(&self) -> Self {
        let inv_scale = 1.0 / self.scale.max(1e-300);
        let inv_rot = self.rot.inverse();
        Self {
            scale: inv_scale,
            rot: inv_rot,
            trans: scale(inv_rot.rotate_vec(self.trans), -inv_scale),
        }
    }

    /// Transform a 3D point: $s R p + t$.
    #[inline]
    pub fn apply_point(&self, p: Vector) -> Vector {
        add(scale(self.rot.rotate_vec(p), self.scale), self.trans)
    }

    /// Transform a 3D direction vector: $s R v$.
    #[inline]
    pub fn apply_vec(&self, v: Vector) -> Vector {
        scale(self.rot.rotate_vec(v), self.scale)
    }

    /// Lossless conversion to Gauge's [`Affine3`].
    pub fn to_affine3(&self) -> Affine3 {
        let [x, y, z] = self.rot.to_basis();
        Affine3 {
            x: scale(x, self.scale),
            y: scale(y, self.scale),
            z: scale(z, self.scale),
            t: self.trans,
        }
    }

    /// Extract a [`Sim3`] from an [`Affine3`] when its linear part is a right-handed orthogonal
    /// similarity with uniform positive scale (`R^T R = s^2 I`, `det > 0`) within `1e-4`.
    pub fn try_from_affine3(a: &Affine3) -> Option<Self> {
        let all_finite = [a.x, a.y, a.z, a.t]
            .into_iter()
            .flatten()
            .all(f64::is_finite);
        if !all_finite {
            return None;
        }
        let nx = norm(a.x);
        let ny = norm(a.y);
        let nz = norm(a.z);
        if nx <= 1e-12 || ny <= 1e-12 || nz <= 1e-12 {
            return None;
        }
        let s = (nx + ny + nz) / 3.0;
        let eps = 1e-4;
        if (nx - s).abs() > eps * s || (ny - s).abs() > eps * s || (nz - s).abs() > eps * s {
            return None;
        }
        let ux = scale(a.x, 1.0 / nx);
        let uy = scale(a.y, 1.0 / ny);
        let uz = scale(a.z, 1.0 / nz);
        if dot(ux, uy).abs() > eps || dot(uy, uz).abs() > eps || dot(uz, ux).abs() > eps {
            return None;
        }
        let det = dot(cross(ux, uy), uz);
        if (det - 1.0).abs() > eps {
            return None;
        }
        Some(Self {
            scale: s,
            rot: Quat::from_basis(ux, uy, uz),
            trans: a.t,
        })
    }

    /// Exponential map $\exp: \mathfrak{sim}(3) \to \mathrm{Sim}(3)$.
    pub fn exp(twist: Sim3Twist) -> Self {
        let theta2 = dot(twist.omega, twist.omega);
        let (c0, c1, c2) = sim3_w_coeffs(twist.sigma, theta2);
        Self {
            scale: twist.sigma.exp(),
            rot: Quat::exp(twist.omega),
            trans: apply_rodrigues_poly(twist.omega, twist.v, c0, c1, c2),
        }
    }

    /// Logarithm map $\log: \mathrm{Sim}(3) \to \mathfrak{sim}(3)$.
    pub fn log(&self) -> Sim3Twist {
        let sigma = self.scale.max(1e-300).ln();
        let omega = self.rot.log();
        let theta2 = dot(omega, omega);
        let (d0, d1, d2) = sim3_w_inv_coeffs(sigma, theta2);
        let v = apply_rodrigues_poly(omega, self.trans, d0, d1, d2);
        Sim3Twist { omega, v, sigma }
    }

    /// Left-invariant geodesic interpolation on $\mathrm{Sim}(3)$.
    pub fn interpolate(&self, other: &Self, t: f64) -> Self {
        let delta = self.inverse().compose(other).log();
        self.compose(&Self::exp(delta.scale(t)))
    }

    /// Exact Umeyama (1991) closed-form least-squares 3D-to-3D similarity transform minimizing
    /// $\sum_i \|s R p_i + t - q_i\|^2$ over $s > 0, R \in SO(3), t \in \mathbb{R}^3$.
    ///
    /// Returns `None` if `src.len() != dst.len()`, fewer than 3 points are provided, the source
    /// points are degenerate or collinear (rank $< 2$), or the optimal scale is non-positive.
    pub fn align_points(src: &[Vector], dst: &[Vector]) -> Option<Self> {
        let n = src.len();
        if n != dst.len() || n < 3 {
            return None;
        }
        let inv_n = 1.0 / (n as f64);

        let mut mu_p = [0.0; 3];
        let mut mu_q = [0.0; 3];
        for (&p, &q) in src.iter().zip(dst.iter()) {
            for k in 0..3 {
                if !p[k].is_finite() || !q[k].is_finite() {
                    return None;
                }
                mu_p[k] += p[k];
                mu_q[k] += q[k];
            }
        }
        mu_p = scale(mu_p, inv_n);
        mu_q = scale(mu_q, inv_n);

        // Cross-covariance Sigma = (1/n) sum (q_i - mu_q)(p_i - mu_p)^T and source variance.
        let mut sigma_p2 = 0.0;
        let mut cov = [[0.0; 3]; 3];
        for (&p, &q) in src.iter().zip(dst.iter()) {
            let dp = sub(p, mu_p);
            let dq = sub(q, mu_q);
            sigma_p2 += dot(dp, dp);
            for a in 0..3 {
                for b in 0..3 {
                    cov[a][b] += dq[a] * dp[b];
                }
            }
        }
        sigma_p2 *= inv_n;
        if !sigma_p2.is_finite() || sigma_p2 <= 1e-30 {
            return None;
        }
        for row in &mut cov {
            for entry in row.iter_mut() {
                *entry *= inv_n;
            }
        }

        // Right singular vectors via symmetric Jacobi eigendecomposition of Sigma^T * Sigma.
        let mut ata = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                ata[a][b] = cov[0][a] * cov[0][b] + cov[1][a] * cov[1][b] + cov[2][a] * cov[2][b];
            }
        }
        let (eigvals, v_mat) = jacobi_eigen_sym3(ata);

        // Sort eigenvalues descending.
        let mut idx = [0usize, 1, 2];
        if eigvals[idx[0]] < eigvals[idx[1]] {
            idx.swap(0, 1);
        }
        if eigvals[idx[1]] < eigvals[idx[2]] {
            idx.swap(1, 2);
        }
        if eigvals[idx[0]] < eigvals[idx[1]] {
            idx.swap(0, 1);
        }

        let col_of = |c: usize| -> Vector { [v_mat[0][c], v_mat[1][c], v_mat[2][c]] };
        let v0 = col_of(idx[0]);
        let v1 = col_of(idx[1]);
        let mut v2 = col_of(idx[2]);
        if dot(cross(v0, v1), v2) < 0.0 {
            v2 = scale(v2, -1.0);
        }

        let cov_mul = |x: Vector| -> Vector {
            [
                cov[0][0] * x[0] + cov[0][1] * x[1] + cov[0][2] * x[2],
                cov[1][0] * x[0] + cov[1][1] * x[1] + cov[1][2] * x[2],
                cov[2][0] * x[0] + cov[2][1] * x[1] + cov[2][2] * x[2],
            ]
        };

        let sv0 = cov_mul(v0);
        let s0 = norm(sv0);
        if !s0.is_finite() || s0 <= 1e-30 {
            return None;
        }
        let u0 = scale(sv0, 1.0 / s0);

        let sv1 = cov_mul(v1);
        let sv1_orth = sub(sv1, scale(u0, dot(u0, sv1)));
        let s1 = norm(sv1_orth);
        if !s1.is_finite() || s1 <= 1e-12 * s0 {
            return None;
        }
        let u1 = scale(sv1_orth, 1.0 / s1);
        // Completing u2 = u0 x u1 enforces det(U) = +1 and automatically applies Umeyama's
        // S = diag(1, 1, -1) reflection guard on the smallest singular value while staying exact
        // for coplanar (rank-2) point sets.
        let u2 = cross(u0, u1);

        let u_cols = [u0, u1, u2];
        let v_cols = [v0, v1, v2];
        let mut r_mat = [[0.0; 3]; 3];
        let mut trace_r_cov_t = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                let rij = u_cols[0][i] * v_cols[0][j]
                    + u_cols[1][i] * v_cols[1][j]
                    + u_cols[2][i] * v_cols[2][j];
                r_mat[i][j] = rij;
                trace_r_cov_t += rij * cov[i][j];
            }
        }

        let opt_scale = trace_r_cov_t / sigma_p2;
        if !opt_scale.is_finite() || opt_scale <= 1e-15 {
            return None;
        }

        let rx = [r_mat[0][0], r_mat[1][0], r_mat[2][0]];
        let ry = [r_mat[0][1], r_mat[1][1], r_mat[2][1]];
        let rz = [r_mat[0][2], r_mat[1][2], r_mat[2][2]];
        let rot = Quat::from_basis(rx, ry, rz);
        let trans = sub(mu_q, scale(rot.rotate_vec(mu_p), opt_scale));
        Some(Self {
            scale: opt_scale,
            rot,
            trans,
        })
    }
}

impl Mul for Sim3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.compose(&rhs)
    }
}

/// 3D Projective Geometric Algebra (PGA) motor in the even subalgebra
/// $\mathbb{R}_{3,0,1}^+ \cong \mathrm{Spin}(3) \ltimes \mathbb{R}^3$ (equivalently a unit dual
/// quaternion $M = r + \varepsilon d$ with $\varepsilon = e_{0123}$, $\varepsilon^2 = 0$).
///
/// Component ordering matches [`Quat`]:
/// - `r = [w, x, y, z]` encodes the real rotor $w + x(-e_{23}) + y(-e_{31}) + z(-e_{12})$.
/// - `d = [w, x, y, z]` encodes the ideal/dual part $w\,e_{0123} + x\,e_{01} + y\,e_{02} + z\,e_{03}$,
///   with $d = \frac{1}{2} t_q r$ for translation $t_q = (0, t_x, t_y, t_z)$.
///
/// Unit motors satisfy $\|r\| = 1$ and the Plücker condition $r \cdot d = 0$.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Motor {
    pub r: [f64; 4],
    pub d: [f64; 4],
}

impl Default for Motor {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Motor {
    pub const IDENTITY: Self = Self {
        r: [1.0, 0.0, 0.0, 0.0],
        d: [0.0; 4],
    };

    /// The zero of the algebra, which is no motor: what a weighted sum of motors
    /// ([`Self::add_scaled`]) starts from.
    pub const ZERO: Self = Self {
        r: [0.0; 4],
        d: [0.0; 4],
    };

    /// The motor $(1 + \frac{1}{2}\varepsilon t_q)\, r$ of a unit rotor `r` and a translation.
    fn lifted(r: Quat, trans: Vector) -> Self {
        let t_q = Quat::new(0.0, trans[0], trans[1], trans[2]);
        let d = t_q * r;
        Self {
            r: [r.w, r.x, r.y, r.z],
            d: [0.5 * d.w, 0.5 * d.x, 0.5 * d.y, 0.5 * d.z],
        }
    }

    /// Convert a rigid [`Se3`] pose $(R, t)$ into a unit PGA motor $M = (1 + \frac{1}{2}\varepsilon t_q) q_R$.
    pub fn from_se3(pose: &Se3) -> Self {
        Self::lifted(pose.rot.normalized(), pose.trans)
    }

    /// Convert this PGA motor back to an [`Se3`] pose (normalizing first).
    pub fn to_se3(&self) -> Se3 {
        let m = self.normalized();
        Se3 {
            rot: m.rotor(),
            trans: m.translation(),
        }
    }

    /// Extract a unit [`Motor`] from a rigid [`Affine3`] (delegates to [`Se3::try_from_affine3`]).
    pub fn from_rigid_affine3(a: &Affine3) -> Option<Self> {
        Se3::try_from_affine3(a).map(|pose| Self::from_se3(&pose))
    }

    /// The motor of an [`Affine3`] that its caller has already judged rigid, by a rule of the
    /// caller's own. Nothing is judged here, where [`Self::from_rigid_affine3`] refuses what is
    /// off orthonormal by `1e-5`: a linear part that is a little off is read as the rotation
    /// Shepperd's extraction finds in it.
    ///
    /// The rotor is divided through by its length, vector part summed first ([`dot4`]), and not
    /// multiplied by a reciprocal as [`Quat::normalized`] does: the rounding of the glTF skinning
    /// loop this lifts bones for, kept so that what it places is bit for bit what it was.
    pub fn from_affine3_unchecked(a: &Affine3) -> Self {
        let q = Quat::shepperd(a.x, a.y, a.z);
        let raw = [q.w, q.x, q.y, q.z];
        let len = dot4(raw, raw).sqrt().max(1e-300);
        let [w, x, y, z] = raw.map(|v| v / len);
        Self::lifted(Quat::new(w, x, y, z), a.t)
    }

    /// Geometric product `self * rhs` in $\mathbb{R}_{3,0,1}^+$ (apply `rhs` first, then `self`).
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        let r1 = Quat::new(self.r[0], self.r[1], self.r[2], self.r[3]);
        let d1 = Quat::new(self.d[0], self.d[1], self.d[2], self.d[3]);
        let r2 = Quat::new(rhs.r[0], rhs.r[1], rhs.r[2], rhs.r[3]);
        let d2 = Quat::new(rhs.d[0], rhs.d[1], rhs.d[2], rhs.d[3]);
        let r = r1 * r2;
        let a = r1 * d2;
        let b = d1 * r2;
        Self {
            r: [r.w, r.x, r.y, r.z],
            d: [a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z],
        }
        .normalized()
    }

    /// PGA reversion $\tilde{M}$ (negates all grade-2 bivectors while preserving grade-0 scalar and
    /// grade-4 pseudoscalar; equals the group inverse $M^{-1}$ for unit motors).
    #[inline]
    pub const fn reverse(&self) -> Self {
        Self {
            r: [self.r[0], -self.r[1], -self.r[2], -self.r[3]],
            d: [self.d[0], -self.d[1], -self.d[2], -self.d[3]],
        }
    }

    /// Study-norm renormalization: enforces $\|r\| = 1$ and the Plücker condition $r \cdot d = 0$.
    /// Returns [`Self::IDENTITY`] for degenerate zero/non-finite motors.
    pub fn normalized(&self) -> Self {
        let r_len = dot4(self.r, self.r).sqrt();
        if !r_len.is_finite() || r_len <= 1e-15 {
            return Self::IDENTITY;
        }
        let (unit, rd) = self.over_length(1.0 / r_len);
        if !rd.is_finite() {
            return Self::IDENTITY;
        }
        unit
    }

    /// This motor with its rotor's length divided out (`inv` is one over it) and what of `d`
    /// lay along `r` taken out of it (the Plücker condition), with how much that was.
    #[inline]
    fn over_length(&self, inv: f64) -> (Self, f64) {
        let r = self.r.map(|v| v * inv);
        let d_scaled = self.d.map(|v| v * inv);
        let rd = dot4(r, d_scaled);
        let d = [0, 1, 2, 3].map(|k| d_scaled[k] - rd * r[k]);
        (Self { r, d }, rd)
    }

    /// The rotor of a motor, as a [`Quat`].
    #[inline]
    const fn rotor(&self) -> Quat {
        Quat::new(self.r[0], self.r[1], self.r[2], self.r[3])
    }

    /// How far a unit motor moves the origin: the vector part of $2\, d\, \tilde{r}$.
    #[inline]
    fn translation(&self) -> Vector {
        let (r, d) = (self.r, self.d);
        [
            2.0 * (r[0] * d[1] - d[0] * r[1] + r[2] * d[3] - r[3] * d[2]),
            2.0 * (r[0] * d[2] - d[0] * r[2] + r[3] * d[1] - r[1] * d[3]),
            2.0 * (r[0] * d[3] - d[0] * r[3] + r[1] * d[2] - r[2] * d[1]),
        ]
    }

    /// Transform a 3D point via the PGA sandwich product $M P \tilde{M}$.
    #[inline]
    pub fn apply_point(&self, p: Vector) -> Vector {
        let m = self.normalized();
        add(m.rotor().rotate_vec(p), m.translation())
    }

    /// Transform a 3D direction vector (ideal point at infinity): rotates by `r` only.
    #[inline]
    pub fn apply_vec(&self, v: Vector) -> Vector {
        self.normalized().rotor().rotate_vec(v)
    }

    /// The dot of the two rotors, `self.r · other.r`. Below zero, `other` lies in the other
    /// hemisphere of the double cover: it and `-other` are one motion, and it is `-other` that
    /// blends with `self` the short way round.
    #[inline]
    pub fn rotor_dot(&self, other: &Self) -> f64 {
        dot4(self.r, other.r)
    }

    /// Adds `weight` of `other` to a weighted sum of motors, part by part. A caller that keeps
    /// its terms in one hemisphere ([`Self::rotor_dot`]) gives a term on the far side a weight
    /// of the other sign. The sum is no motion until it is brought back to a unit motor
    /// ([`Self::blend_apply`], [`Self::normalized`]).
    #[inline]
    pub fn add_scaled(&mut self, other: &Self, weight: f64) {
        for k in 0..4 {
            self.r[k] += other.r[k] * weight;
            self.d[k] += other.d[k] * weight;
        }
    }

    /// Where a weighted sum of motors ([`Self::add_scaled`]) takes the point `p`, and which way
    /// it turns the direction `n`: the sum brought back to a unit motor (the Study-norm and
    /// Plücker renormalization of [`Self::normalized`]) and applied once to both.
    ///
    /// `None` where the sum's rotor is too short to say a motion (`‖r‖² <= 1e-12`): weights that
    /// come to all but nothing. `self` and `-self` are one motion, and give the same answer.
    #[inline]
    pub fn blend_apply(&self, p: Vector, n: Vector) -> Option<(Vector, Vector)> {
        let len_sq = dot4(self.r, self.r);
        if len_sq <= 1e-12 {
            return None;
        }
        let (unit, _) = self.over_length(1.0 / len_sq.sqrt());
        let rotor = unit.rotor();
        Some((
            add(rotor.rotate_vec(p), unit.translation()),
            rotor.rotate_vec(n),
        ))
    }

    /// Where a weighted sum of motors ([`Self::add_scaled`]) takes the point `p`, written as one
    /// quotient so it can be differentiated in the sum, with that derivative ([`MotorBlend`]):
    ///
    /// $$x = \operatorname{vec}\big((r\,p + 2d)\,\tilde r\big) / \lVert r \rVert^2,$$
    ///
    /// `r` and `d` the sum's parts and `p` a pure quaternion. It is the point
    /// [`Self::blend_apply`] gives (dividing `r` through by its length and taking `d` onto the
    /// Plücker condition changes neither the turn nor the vector part of `2 d r̃`), rounded
    /// otherwise: this is the form `gauge-solve`'s cage fit bends a mesh with, kept bit for bit,
    /// `‖r‖²` summed scalar part first.
    ///
    /// `None` where the sum's rotor is too short to say a motion (`‖r‖² <= 1e-12`).
    #[inline]
    pub fn blend_with_jacobian(&self, p: Vector) -> Option<MotorBlend> {
        let r = self.r;
        let length_sq = dot4_scalar_first(r, r);
        if length_sq <= 1e-12 {
            return None;
        }
        let turned = quat_product(r, [0.0, p[0], p[1], p[2]]);
        let carried = [0, 1, 2, 3].map(|i| turned[i] + 2.0 * self.d[i]);
        let placed = quat_product(carried, reverse4(r));
        Some(MotorBlend {
            point: [
                placed[1] / length_sq,
                placed[2] / length_sq,
                placed[3] / length_sq,
            ],
            at: p,
            r,
            carried,
            length_sq,
        })
    }

    /// Normalized linear blend (DLB / PGA motor blending) with antipodal sign alignment and
    /// Study-norm / Plücker renormalization. Always yields a rigid $SE(3)$ isometry, preventing
    /// candy-wrapper volume collapse even under $180^\circ$ twist.
    pub fn blend_normalized(weighted: &[(Self, f64)]) -> Self {
        let Some((ref_motor, _)) = weighted
            .iter()
            .filter(|(_, w)| w.is_finite() && *w != 0.0)
            .max_by(|(_, wa), (_, wb)| wa.abs().total_cmp(&wb.abs()))
        else {
            return Self::IDENTITY;
        };
        let pivot = ref_motor.normalized();
        let mut sum = Self::ZERO;
        for &(m, w) in weighted {
            if !w.is_finite() || w == 0.0 {
                continue;
            }
            let unit = m.normalized();
            let signed_w = if unit.rotor_dot(&pivot) < 0.0 { -w } else { w };
            sum.add_scaled(&unit, signed_w);
        }
        sum.normalized()
    }
}

/// `a b` of two `[w, x, y, z]` quaternions, in the order of [`Quat`]'s product.
#[inline]
fn quat_product(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// The quaternion conjugate (reversion) of `[w, x, y, z]`.
#[inline]
fn reverse4(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

/// `a · b` of two `[w, x, y, z]` quadruples, scalar part first.
#[inline]
fn dot4_scalar_first(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// A point carried by a weighted sum of motors ([`Motor::blend_with_jacobian`]), and how it moves
/// with the sum's eight numbers `(r, d)`: forward along a change of the sum ([`Self::jvp`]), and
/// back from a change wanted of the point ([`Self::vjp`]), the adjoint a reverse-mode fit takes,
/// one product whatever the number of parameters behind the sum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorBlend {
    /// Where the sum takes the point.
    pub point: Vector,
    at: Vector,
    r: [f64; 4],
    /// `r p + 2 d`.
    carried: [f64; 4],
    length_sq: f64,
}

impl MotorBlend {
    /// How [`Self::point`] moves when the sum's rotor moves by `dr` and its dual part by `dd`:
    /// with `C = r p + 2d` and `Ċ = ṙ p + 2ḋ`,
    /// `ẋ = (vec(Ċ r̃ + C ṙ̃) − x · 2 (r · ṙ)) / ‖r‖²`.
    #[inline]
    pub fn jvp(&self, dr: [f64; 4], dd: [f64; 4]) -> Vector {
        let turned = quat_product(dr, [0.0, self.at[0], self.at[1], self.at[2]]);
        let d_carried = [0, 1, 2, 3].map(|i| turned[i] + 2.0 * dd[i]);
        let a = quat_product(d_carried, reverse4(self.r));
        let b = quat_product(self.carried, reverse4(dr));
        let d_length = 2.0 * dot4_scalar_first(self.r, dr);
        [1, 2, 3].map(|i| (a[i] + b[i] - self.point[i - 1] * d_length) / self.length_sq)
    }

    /// The change `(r̄, d̄)` of the sum's parts whose dot with any `(dr, dd)` is the dot of
    /// `x_bar` with [`Self::jvp`] of it. With `ȳ = x̄ / ‖r‖²` as a pure quaternion and
    /// `g = ȳ r`: `r̄ = g p̃ + (C̃ ȳ)~ − 2 (x · x̄ / ‖r‖²) r` and `d̄ = 2 g`, from the adjoint of
    /// right multiplication by `q` being right multiplication by `q̃` (and of left by left).
    #[inline]
    pub fn vjp(&self, x_bar: Vector) -> ([f64; 4], [f64; 4]) {
        let inv = 1.0 / self.length_sq;
        let y = [0.0, x_bar[0] * inv, x_bar[1] * inv, x_bar[2] * inv];
        let g = quat_product(y, self.r);
        let along_p = quat_product(g, [0.0, -self.at[0], -self.at[1], -self.at[2]]);
        let along_c = reverse4(quat_product(reverse4(self.carried), y));
        let shrink = 2.0 * dot(self.point, x_bar) * inv;
        let r_bar = [0, 1, 2, 3].map(|i| along_p[i] + along_c[i] - shrink * self.r[i]);
        (r_bar, g.map(|v| 2.0 * v))
    }
}

impl Mul for Motor {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.compose(&rhs)
    }
}

/// Analytical instantaneous screen-space velocity `(du/dt, dv/dt)` in pixels/second of a 3D world
/// point `world_point` moving at `world_vel` when viewed by `camera` whose world pose evolves
/// under the spatial twist `cam_twist` (`T_cam(dt) = exp(cam_twist * dt) * T_cam`) while its
/// focal length changes at rate `focal_dot` (`df/dt`, pixels/second).
///
/// Returns `None` if `world_point` is at or behind the camera plane (`ahead <= 1e-9`).
pub fn screen_velocity_with_zoom(
    camera: &Camera,
    cam_twist: Twist,
    focal_dot: f64,
    world_point: Vector,
    world_vel: Vector,
) -> Option<(f64, f64)> {
    let rel = sub(world_point, camera.eye);
    let qx = dot(rel, camera.right);
    let qy = dot(rel, camera.down);
    let qz = dot(rel, camera.forward);
    if qz <= 1e-9 {
        return None;
    }
    let v_rel = sub(world_vel, cam_twist.point_velocity(world_point));
    let dqx = dot(v_rel, camera.right);
    let dqy = dot(v_rel, camera.down);
    let dqz = dot(v_rel, camera.forward);
    let inv_qz = 1.0 / qz;
    let inv_qz2 = inv_qz * inv_qz;
    Some((
        camera.focal * (dqx * qz - qx * dqz) * inv_qz2 + focal_dot * qx * inv_qz,
        camera.focal * (dqy * qz - qy * dqz) * inv_qz2 + focal_dot * qy * inv_qz,
    ))
}

/// Analytical instantaneous screen-space velocity `(du/dt, dv/dt)` in pixels/second of a 3D world
/// point `world_point` moving at `world_vel` when viewed by `camera` whose world pose evolves
/// under the spatial twist `cam_twist` (`T_cam(dt) = exp(cam_twist * dt) * T_cam`).
///
/// Delegates to [`screen_velocity_with_zoom`] with `focal_dot = 0.0`.
/// Returns `None` if `world_point` is at or behind the camera plane (`ahead <= 1e-9`).
pub fn screen_velocity(
    camera: &Camera,
    cam_twist: Twist,
    world_point: Vector,
    world_vel: Vector,
) -> Option<(f64, f64)> {
    screen_velocity_with_zoom(camera, cam_twist, 0.0, world_point, world_vel)
}

/// A 3D ray `origin + t * dir`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ray3 {
    pub origin: Vector,
    pub dir: Vector,
}

impl Ray3 {
    pub const fn new(origin: Vector, dir: Vector) -> Self {
        Self { origin, dir }
    }

    #[inline]
    pub fn at(&self, t: f64) -> Vector {
        add(self.origin, scale(self.dir, t))
    }

    /// Unit ray from `camera.eye` through output pixel `(x, y)`.
    pub fn from_camera_pixel(camera: &Camera, (x, y): (f64, f64)) -> Self {
        let raw = add(
            add(
                scale(camera.right, x - camera.center.0),
                scale(camera.down, y - camera.center.1),
            ),
            scale(camera.forward, camera.focal),
        );
        let len = norm(raw).max(1e-15);
        Self {
            origin: camera.eye,
            dir: scale(raw, 1.0 / len),
        }
    }

    /// Intersect this ray with `plane`, returning `(t, hit_point)` when non-parallel (`|dir·n| > 1e-12`).
    pub fn intersect_plane(&self, plane: &Plane3) -> Option<(f64, Vector)> {
        let denom = dot(self.dir, plane.normal);
        if denom.abs() < 1e-12 {
            return None;
        }
        let t = dot(sub(plane.origin, self.origin), plane.normal) / denom;
        Some((t, self.at(t)))
    }
}

/// An oriented 3D plane defined by a point `origin` and a unit `normal`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plane3 {
    pub origin: Vector,
    pub normal: Vector,
}

impl Plane3 {
    pub fn new(origin: Vector, normal: Vector) -> Option<Self> {
        let len = norm(normal);
        (len > 1e-12).then(|| Self {
            origin,
            normal: scale(normal, 1.0 / len),
        })
    }

    #[inline]
    pub fn signed_distance(&self, point: Vector) -> f64 {
        dot(sub(point, self.origin), self.normal)
    }

    /// Line of intersection of two non-parallel planes, returned as a unit-direction [`Ray3`].
    pub fn intersect_plane(&self, other: &Self) -> Option<Ray3> {
        let dir = cross(self.normal, other.normal);
        let denom = dot(dir, dir);
        if denom < 1e-12 {
            return None;
        }
        let d1 = dot(self.normal, self.origin);
        let d2 = dot(other.normal, other.origin);
        let origin = scale(
            cross(sub(scale(other.normal, d1), scale(self.normal, d2)), dir),
            1.0 / denom,
        );
        Some(Ray3 {
            origin,
            dir: scale(dir, 1.0 / denom.sqrt()),
        })
    }
}
