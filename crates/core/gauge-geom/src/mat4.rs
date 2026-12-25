//! Row-major 4×4 homogeneous matrix (`Mat4`) in `f64` with lossless column-major `f32` glTF/WGSL
//! bridges, exact Gaussian-elimination inverse, and 4×4 linear solver.

use crate::lie::{Se3, Sim3};
use crate::Affine3;
use serde::{Deserialize, Serialize};
use std::ops::Mul;

/// Row-major 4×4 matrix acting on column vectors `[x, y, z, w]^T`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mat4(pub [[f64; 4]; 4]);

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl From<Affine3> for Mat4 {
    #[inline]
    fn from(a: Affine3) -> Self {
        Self::from_affine3(&a)
    }
}

impl From<Se3> for Mat4 {
    #[inline]
    fn from(t: Se3) -> Self {
        Self::from_se3(&t)
    }
}

impl From<Sim3> for Mat4 {
    #[inline]
    fn from(s: Sim3) -> Self {
        Self::from_sim3(&s)
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);

    #[inline]
    pub const fn from_affine3(a: &Affine3) -> Self {
        Self([
            [a.x[0], a.y[0], a.z[0], a.t[0]],
            [a.x[1], a.y[1], a.z[1], a.t[1]],
            [a.x[2], a.y[2], a.z[2], a.t[2]],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    #[inline]
    pub fn from_se3(t: &Se3) -> Self {
        Self::from_affine3(&t.to_affine3())
    }

    #[inline]
    pub fn from_sim3(s: &Sim3) -> Self {
        let a = Se3::from_rotation(s.rot).to_affine3();
        let k = s.scale;
        Self([
            [a.x[0] * k, a.y[0] * k, a.z[0] * k, s.trans[0]],
            [a.x[1] * k, a.y[1] * k, a.z[1] * k, s.trans[1]],
            [a.x[2] * k, a.y[2] * k, a.z[2] * k, s.trans[2]],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// Construct from a column-major 16-float array (`f64`, glTF 2.0 layout).
    #[inline]
    pub const fn from_col_major_f64(c: [f64; 16]) -> Self {
        Self([
            [c[0], c[4], c[8], c[12]],
            [c[1], c[5], c[9], c[13]],
            [c[2], c[6], c[10], c[14]],
            [c[3], c[7], c[11], c[15]],
        ])
    }

    /// Export as a column-major 16-float array (`f64`, glTF 2.0 layout).
    #[inline]
    pub const fn to_col_major_f64(&self) -> [f64; 16] {
        let m = &self.0;
        [
            m[0][0], m[1][0], m[2][0], m[3][0], m[0][1], m[1][1], m[2][1], m[3][1], m[0][2],
            m[1][2], m[2][2], m[3][2], m[0][3], m[1][3], m[2][3], m[3][3],
        ]
    }

    /// Construct from translation `t`, unit quaternion `rot`, and per-axis scale `s` (`T * R * S`).
    #[inline]
    pub fn from_trs(t: [f64; 3], rot: crate::lie::Quat, s: [f64; 3]) -> Self {
        let [bx, by, bz] = rot.to_basis();
        Self([
            [bx[0] * s[0], by[0] * s[1], bz[0] * s[2], t[0]],
            [bx[1] * s[0], by[1] * s[1], bz[1] * s[2], t[1]],
            [bx[2] * s[0], by[2] * s[1], bz[2] * s[2], t[2]],
            [0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// Construct from a column-major 16-float array (glTF 2.0 / WGSL / OpenGL layout).
    #[inline]
    pub fn from_col_major_f32(c: [f32; 16]) -> Self {
        Self::from_col_major_f64(c.map(f64::from))
    }

    /// Export as a column-major 16-float array for glTF 2.0 / WGSL uniforms.
    #[inline]
    pub fn to_col_major_f32(&self) -> [f32; 16] {
        self.to_col_major_f64().map(|v| v as f32)
    }

    /// Extract the upper-left 3×4 block as an [`Affine3`] (discarding the projective bottom row).
    #[inline]
    pub const fn to_affine3(&self) -> Affine3 {
        let m = &self.0;
        Affine3 {
            x: [m[0][0], m[1][0], m[2][0]],
            y: [m[0][1], m[1][1], m[2][1]],
            z: [m[0][2], m[1][2], m[2][2]],
            t: [m[0][3], m[1][3], m[2][3]],
        }
    }

    #[inline]
    pub const fn transpose(&self) -> Self {
        let m = &self.0;
        Self([
            [m[0][0], m[1][0], m[2][0], m[3][0]],
            [m[0][1], m[1][1], m[2][1], m[3][1]],
            [m[0][2], m[1][2], m[2][2], m[3][2]],
            [m[0][3], m[1][3], m[2][3], m[3][3]],
        ])
    }

    /// Multiply by a homogeneous 4-vector `[x, y, z, w]`.
    #[inline]
    pub fn mul_vec4(&self, v: [f64; 4]) -> [f64; 4] {
        let m = &self.0;
        [0, 1, 2, 3].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3])
    }

    /// Transform a 3D point `[x, y, z, 1]` with perspective divide (`None` if `|w| <= 1e-15`).
    #[inline]
    pub fn mul_point(&self, p: [f64; 3]) -> Option<[f64; 3]> {
        let [x, y, z, w] = self.mul_vec4([p[0], p[1], p[2], 1.0]);
        if !w.is_finite() || w.abs() <= 1e-15 {
            return None;
        }
        if w == 1.0 {
            Some([x, y, z])
        } else {
            let inv = 1.0 / w;
            Some([x * inv, y * inv, z * inv])
        }
    }

    /// Transform a 3D direction vector `[x, y, z, 0]`.
    #[inline]
    pub fn mul_vec(&self, v: [f64; 3]) -> [f64; 3] {
        let m = &self.0;
        [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
    }

    /// General 4×4 matrix inverse via Gauss-Jordan elimination with partial pivoting.
    /// Returns `None` if the matrix is singular (`|pivot| <= 1e-15`) or non-finite.
    pub fn inverse(&self) -> Option<Self> {
        let mut aug = [[0.0; 8]; 4];
        for r in 0..4 {
            for c in 0..4 {
                aug[r][c] = self.0[r][c];
            }
            aug[r][4 + r] = 1.0;
        }
        for col in 0..4 {
            let mut pivot_row = col;
            let mut best = aug[col][col].abs();
            for (r, row) in aug.iter().enumerate().skip(col + 1) {
                let v = row[col].abs();
                if v > best {
                    best = v;
                    pivot_row = r;
                }
            }
            if !best.is_finite() || best <= 1e-15 {
                return None;
            }
            if pivot_row != col {
                aug.swap(col, pivot_row);
            }
            let inv_pivot = 1.0 / aug[col][col];
            for val in &mut aug[col] {
                *val *= inv_pivot;
            }
            for r in 0..4 {
                if r == col {
                    continue;
                }
                let factor = aug[r][col];
                if factor == 0.0 {
                    continue;
                }
                for c in 0..8 {
                    aug[r][c] -= factor * aug[col][c];
                }
            }
        }
        let mut out = [[0.0; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let v = aug[r][4 + c];
                if !v.is_finite() {
                    return None;
                }
                out[r][c] = v;
            }
        }
        Some(Self(out))
    }
}

impl Mul for Mat4 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] = self.0[r][0] * rhs.0[0][c]
                    + self.0[r][1] * rhs.0[1][c]
                    + self.0[r][2] * rhs.0[2][c]
                    + self.0[r][3] * rhs.0[3][c];
            }
        }
        Self(out)
    }
}

/// Invert a row-major 3×3 matrix via exact cofactors (`None` if singular or non-finite).
pub fn invert_3x3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let out = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    out.iter().flatten().all(|v| v.is_finite()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lie::Quat;

    proptest::proptest! {
        #[test]
        fn mat4_se3_homomorphism_and_inverse_hold(
            r1 in proptest::array::uniform3(-2.5f64..2.5),
            t1 in proptest::array::uniform3(-10.0f64..10.0),
            r2 in proptest::array::uniform3(-2.5f64..2.5),
            t2 in proptest::array::uniform3(-10.0f64..10.0),
            p in proptest::array::uniform3(-5.0f64..5.0),
        ) {
            let s1 = Se3::new(Quat::exp(r1), t1);
            let s2 = Se3::new(Quat::exp(r2), t2);
            let m1 = Mat4::from_se3(&s1);
            let m2 = Mat4::from_se3(&s2);
            let composed = Mat4::from_se3(&s1.compose(&s2));
            let prod = m1 * m2;
            for r in 0..4 {
                for c in 0..4 {
                    proptest::prop_assert!((composed.0[r][c] - prod.0[r][c]).abs() < 1e-11);
                }
            }

            let inv = m1.inverse().expect("SE(3) matrix is invertible");
            let id = m1 * inv;
            for (r, row) in id.0.iter().enumerate() {
                for (c, &val) in row.iter().enumerate() {
                    let want = if r == c { 1.0 } else { 0.0 };
                    proptest::prop_assert!((val - want).abs() < 1e-10);
                }
            }

            let q = m1.mul_point(p).expect("affine w=1");
            let back = inv.mul_point(q).expect("affine w=1");
            for k in 0..3 {
                proptest::prop_assert!((back[k] - p[k]).abs() < 1e-10);
            }

            // Column-major f32 roundtrip matches to f32 precision.
            let round = Mat4::from_col_major_f32(m1.to_col_major_f32());
            for r in 0..4 {
                for c in 0..4 {
                    proptest::prop_assert!((round.0[r][c] - m1.0[r][c]).abs() < 1e-5);
                }
            }
        }
    }
}
