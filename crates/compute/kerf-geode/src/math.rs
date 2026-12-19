//! Exact $O(3)$/SE(3) linear algebra, cyclic Jacobi spectral square roots, and Schatten-64 bounds.

use crate::generated::{
    GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_DEFORMABLE, GEODE_FIBER_RIGID_6DOF,
    GEODE_FIBER_RIGID_ANGULAR, GEODE_FIBER_RIGID_LINEAR, GEODE_FIBER_SCALAR_FIELD,
};

#[inline]
pub(crate) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn dot6(a: [f32; 6], b: [f32; 6]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
pub(crate) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn safe_unit3(v: [f32; 3], eps: f32) -> ([f32; 3], f32) {
    let n = (dot3(v, v) + eps * eps).sqrt();
    let inv = 1.0 / n;
    ([v[0] * inv, v[1] * inv, v[2] * inv], n)
}

#[inline]
pub(crate) fn safe_unit6(v: [f32; 6], eps: f32) -> ([f32; 6], f32) {
    let n = (dot6(v, v) + eps * eps).sqrt();
    let inv = 1.0 / n;
    (
        [
            v[0] * inv,
            v[1] * inv,
            v[2] * inv,
            v[3] * inv,
            v[4] * inv,
            v[5] * inv,
        ],
        n,
    )
}

#[inline]
pub(crate) fn mat3_eye() -> [f32; 9] {
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
}

#[inline]
pub(crate) fn mat_d_mul_vec6(m: &[f32], d: usize, v: [f32; 6]) -> [f32; 6] {
    let mut out = [0.0f32; 6];
    for r in 0..d {
        let row = &m[r * d..r * d + d];
        let mut acc = 0.0f32;
        for c in 0..d {
            acc += row[c] * v[c];
        }
        out[r] = acc;
    }
    out
}

#[inline]
pub(crate) fn mat_d_t_mul_vec6(m: &[f32], d: usize, v: [f32; 6]) -> [f32; 6] {
    let mut out = [0.0f32; 6];
    for r in 0..d {
        let vr = v[r];
        let row = &m[r * d..r * d + d];
        for c in 0..d {
            out[c] += row[c] * vr;
        }
    }
    out
}

pub(crate) fn mat_d_mul_into(a: &[f32], b: &[f32], d: usize, out: &mut [f32]) {
    for r in 0..d {
        for col in 0..d {
            let mut acc = 0.0f32;
            for k in 0..d {
                acc += a[r * d + k] * b[k * d + col];
            }
            out[r * d + col] = acc;
        }
    }
}

#[inline]
pub(crate) fn is_polar_fiber(fk: u8) -> bool {
    fk == GEODE_FIBER_DEFORMABLE || fk == GEODE_FIBER_RIGID_LINEAR
}

#[inline]
pub(crate) fn is_axial_fiber(fk: u8) -> bool {
    fk == GEODE_FIBER_RIGID_ANGULAR || fk == GEODE_FIBER_COSSERAT_ROD
}

#[inline]
pub(crate) fn fiber_parity_group(fk: u8) -> u8 {
    match fk {
        GEODE_FIBER_SCALAR_FIELD => 0,
        GEODE_FIBER_RIGID_ANGULAR | GEODE_FIBER_COSSERAT_ROD => 2,
        GEODE_FIBER_RIGID_6DOF => 3,
        _ => 1,
    }
}

/// Degree-1 homogeneous robust scale (lower median of active positive norms, matching `torch.median`).
pub fn robust_scale(norms: &[f32], eps: f32) -> f32 {
    let max_val = norms.iter().copied().fold(0.0f32, f32::max);
    if max_val <= eps {
        return 1.0;
    }
    let thresh = max_val * 1e-7;
    let mut active: Vec<f32> = norms.iter().copied().filter(|&x| x > thresh).collect();
    if active.is_empty() {
        return max_val.max(eps);
    }
    active.sort_by(|a, b| a.total_cmp(b));
    active[(active.len() - 1) / 2].max(eps)
}

/// Exact Rodrigues exponential map $\exp([\omega]_\times) \in SO(3)$ with small-angle Taylor series.
pub fn so3_exp(omega: [f32; 3]) -> [f32; 9] {
    let t2 = f64::from(dot3(omega, omega));
    let (a, b) = if t2 < 1e-8 {
        (
            1.0 - t2 / 6.0 + (t2 * t2) / 120.0,
            0.5 - t2 / 24.0 + (t2 * t2) / 720.0,
        )
    } else {
        let t = t2.sqrt();
        (t.sin() / t, (1.0 - t.cos()) / t2)
    };
    let (wx, wy, wz) = (
        f64::from(omega[0]),
        f64::from(omega[1]),
        f64::from(omega[2]),
    );
    let k = [0.0, -wz, wy, wz, 0.0, -wx, -wy, wx, 0.0];
    let mut k2 = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            k2[r * 3 + c] = k[r * 3] * k[c] + k[r * 3 + 1] * k[3 + c] + k[r * 3 + 2] * k[6 + c];
        }
    }
    let mut out = [0.0f32; 9];
    for r in 0..3 {
        for c in 0..3 {
            let eye = if r == c { 1.0 } else { 0.0 };
            out[r * 3 + c] = (eye + a * k[r * 3 + c] + b * k2[r * 3 + c]) as f32;
        }
    }
    out
}

/// Exact `f64` cyclic Jacobi eigendecomposition for symmetric `D×D` (`D = 3` or `6`) blocks.
pub(crate) fn sym_jacobi<const D: usize>(a: &[f32]) -> ([f64; D], [[f64; D]; D]) {
    let mut m = [[0.0f64; D]; D];
    let mut scale = 0.0f64;
    for i in 0..D {
        m[i][i] = f64::from(a[i * D + i]);
        scale += m[i][i].abs();
        for j in (i + 1)..D {
            let s = 0.5 * (f64::from(a[i * D + j]) + f64::from(a[j * D + i]));
            m[i][j] = s;
            m[j][i] = s;
            scale += s.abs();
        }
    }
    scale = scale.max(1e-30);
    let mut q = [[0.0f64; D]; D];
    for (i, row) in q.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let sweeps = if D <= 3 { 12 } else { 24 };
    for _ in 0..sweeps {
        let mut max_off = 0.0f64;
        for (p, row) in m.iter().enumerate() {
            for &val in &row[(p + 1)..] {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off <= 1e-15 * scale {
            break;
        }
        for p in 0..D {
            for r in (p + 1)..D {
                let apq = m[p][r];
                if apq.abs() <= 1e-16 * scale {
                    continue;
                }
                let tau = (m[r][r] - m[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let (app, arr) = (m[p][p], m[r][r]);
                m[p][p] = app - t * apq;
                m[r][r] = arr + t * apq;
                m[p][r] = 0.0;
                m[r][p] = 0.0;
                for k in 0..D {
                    if k == p || k == r {
                        continue;
                    }
                    let (apk, ark) = (m[p][k], m[r][k]);
                    m[p][k] = c * apk - s * ark;
                    m[k][p] = m[p][k];
                    m[r][k] = s * apk + c * ark;
                    m[k][r] = m[r][k];
                }
                for row in &mut q {
                    let (qp, qr) = (row[p], row[r]);
                    row[p] = c * qp - s * qr;
                    row[r] = s * qp + c * qr;
                }
            }
        }
    }
    let mut eigs = [0.0f64; D];
    for i in 0..D {
        eigs[i] = m[i][i];
    }
    (eigs, q)
}

fn reconstruct_sym<const D: usize, const DD: usize>(
    q: &[[f64; D]; D],
    vals: &[f64; D],
) -> [f32; DD] {
    let mut out = [0.0f32; DD];
    for i in 0..D {
        for j in 0..D {
            let mut acc = 0.0f64;
            for k in 0..D {
                acc += q[i][k] * q[j][k] * vals[k];
            }
            out[i * D + j] = acc as f32;
        }
    }
    out
}

/// Exact $O(3)$-equivariant $(A^{1/2}, A^{-1/2})$ for a 3×3 SPD matrix via `f64` cyclic Jacobi.
pub fn sym_sqrt_and_inv_sqrt_3x3(a: [f32; 9], eps: f32) -> ([f32; 9], [f32; 9]) {
    let (eigs, q) = sym_jacobi::<3>(&a);
    let eps64 = f64::from(eps).max(1e-12);
    let (mut s_val, mut inv_val) = ([0.0f64; 3], [0.0f64; 3]);
    for k in 0..3 {
        s_val[k] = eigs[k].max(eps64).sqrt();
        inv_val[k] = 1.0 / s_val[k];
    }
    (
        reconstruct_sym::<3, 9>(&q, &s_val),
        reconstruct_sym::<3, 9>(&q, &inv_val),
    )
}

/// Exact $O(6)$-equivariant $(A^{1/2}, A^{-1/2})$ for a 6×6 SPD block.
pub(crate) fn sym_sqrt_and_inv_sqrt_6x6(a: &[f32; 36], eps: f32) -> ([f32; 36], [f32; 36]) {
    let (eigs, q) = sym_jacobi::<6>(a);
    let eps64 = f64::from(eps).max(1e-12);
    let (mut s_val, mut inv_val) = ([0.0f64; 6], [0.0f64; 6]);
    for k in 0..6 {
        s_val[k] = eigs[k].max(eps64).sqrt();
        inv_val[k] = 1.0 / s_val[k];
    }
    (
        reconstruct_sym::<6, 36>(&q, &s_val),
        reconstruct_sym::<6, 36>(&q, &inv_val),
    )
}

/// Exact $O(6)$-equivariant symmetric pseudoinverse square root $(A^{1/2}, A^{+1/2}, P_{\text{active}})$.
pub(crate) fn sym_pinv_sqrt_6x6(
    a: &[f32; 36],
    rel_tol: f64,
    abs_eps: f64,
) -> ([f32; 36], [f32; 36], [f32; 36]) {
    let (eigs, q) = sym_jacobi::<6>(a);
    let lam_max = eigs.iter().copied().fold(abs_eps, f64::max);
    let thresh = (rel_tol * lam_max).max(abs_eps);
    let (mut s_val, mut pinv_val, mut act_val) = ([0.0f64; 6], [0.0f64; 6], [0.0f64; 6]);
    for k in 0..6 {
        if eigs[k] > thresh {
            let s = eigs[k].sqrt();
            s_val[k] = s;
            pinv_val[k] = 1.0 / s;
            act_val[k] = 1.0;
        }
    }
    (
        reconstruct_sym::<6, 36>(&q, &s_val),
        reconstruct_sym::<6, 36>(&q, &pinv_val),
        reconstruct_sym::<6, 36>(&q, &act_val),
    )
}

/// Eigensolver-free $O(d)$-invariant Schatten-64 upper bound on $\|B\|_2$ (matches `geode/math_utils.py`).
pub(crate) fn sym_psd_spectral_radius_bound_d(b: &[f32], d: usize) -> f32 {
    let mut bs = [0.0f64; 36];
    let mut max_abs = 0.0f64;
    for r in 0..d {
        for c in 0..d {
            let v = 0.5 * (f64::from(b[r * d + c]) + f64::from(b[c * d + r]));
            bs[r * d + c] = v;
            max_abs = max_abs.max(v.abs());
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let mut frob2 = 0.0f64;
    for v in bs.iter_mut().take(d * d) {
        *v /= max_abs;
        frob2 += *v * *v;
    }
    let frob = frob2.max(1e-30).sqrt();
    let s0 = max_abs * frob;
    let inv_f = 1.0 / frob;
    for v in bs.iter_mut().take(d * d) {
        *v *= inv_f;
    }
    let mut m = [0.0f64; 36];
    for r in 0..d {
        for c in 0..d {
            let mut acc = 0.0f64;
            for k in 0..d {
                acc += bs[r * d + k] * bs[k * d + c];
            }
            m[r * d + c] = acc;
        }
    }
    let mut log_factor = 0.0f64;
    let mut weight = 0.25f64;
    for step in 0..5 {
        let mut c_val = 0.0f64;
        for &v in m.iter().take(d * d) {
            c_val += v * v;
        }
        c_val = c_val.max(1e-30);
        log_factor += weight * c_val.ln();
        if step + 1 < 5 {
            let mut next = [0.0f64; 36];
            let inv_c = 1.0 / c_val;
            for r in 0..d {
                for c in 0..d {
                    let mut acc = 0.0f64;
                    for k in 0..d {
                        acc += m[r * d + k] * m[k * d + c];
                    }
                    next[r * d + c] = acc * inv_c;
                }
            }
            for r in 0..d {
                for c in 0..d {
                    m[r * d + c] = 0.5 * (next[r * d + c] + next[c * d + r]);
                }
            }
            weight *= 0.5;
        }
    }
    (s0 * log_factor.exp() * (1.0 + 1e-5)) as f32
}

#[inline]
pub(crate) fn set_neg_skew_into(
    dst: &mut [f32],
    stride: usize,
    row_off: usize,
    col_off: usize,
    r: [f32; 3],
) {
    dst[row_off * stride + col_off + 1] = r[2];
    dst[row_off * stride + col_off + 2] = -r[1];
    dst[(row_off + 1) * stride + col_off] = -r[2];
    dst[(row_off + 1) * stride + col_off + 2] = r[0];
    dst[(row_off + 2) * stride + col_off] = r[1];
    dst[(row_off + 2) * stride + col_off + 1] = -r[0];
}

#[inline]
pub(crate) fn neg_n_cross_skew(n_e: [f32; 3], r: [f32; 3]) -> [f32; 3] {
    [
        r[1] * n_e[2] - r[2] * n_e[1],
        r[2] * n_e[0] - r[0] * n_e[2],
        r[0] * n_e[1] - r[1] * n_e[0],
    ]
}
