//! Exact $O(3)$/SE(3) linear algebra, cyclic Jacobi spectral square roots, and Schatten-64 bounds.

use crate::generated::{
    GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_DEFORMABLE, GEODE_FIBER_RIGID_ANGULAR,
    GEODE_FIBER_RIGID_LINEAR, GEODE_FIBER_SCALAR_FIELD,
};
use crate::sheaf_ops::PAR_MIN;
use rayon::prelude::*;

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
pub(crate) fn is_diag_f32(a: &[f32], d: usize) -> bool {
    // Each coupling against the two axes it couples: against the stiffest axis alone, one that
    // outweighs a soft axis 1e6 times below would pass for none.
    (0..d).all(|r| {
        (r + 1..d).all(|c| {
            let tol = 1e-6 * a[r * d + r].abs().sqrt() * a[c * d + c].abs().sqrt();
            a[r * d + c].abs() <= tol && a[c * d + r].abs() <= tol
        })
    })
}

#[inline]
fn is_diag_f64(a: &[f64], d: usize) -> bool {
    let mut max_d = 0.0f64;
    for i in 0..d {
        max_d = max_d.max(a[i * d + i].abs());
    }
    let tol = 1e-12 * max_d.max(1e-300);
    for r in 0..d {
        for c in (r + 1)..d {
            if a[r * d + c].abs() > tol || a[c * d + r].abs() > tol {
                return false;
            }
        }
    }
    true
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

/// Scale-invariant `f64` cyclic Jacobi eigendecomposition for symmetric `D×D` (`D = 3` or `6`)
/// blocks, matching `geode/math_utils.py::_safe_sym_eigh` across `1e-35 .. 1e+35`.
pub(crate) fn sym_jacobi_f64<const D: usize>(a: &[f64]) -> ([f64; D], [[f64; D]; D]) {
    let mut m = [[0.0f64; D]; D];
    let mut max_abs = 0.0f64;
    for i in 0..D {
        m[i][i] = a[i * D + i];
        max_abs = max_abs.max(m[i][i].abs());
        for j in (i + 1)..D {
            let s = 0.5 * (a[i * D + j] + a[j * D + i]);
            m[i][j] = s;
            m[j][i] = s;
            max_abs = max_abs.max(s.abs());
        }
    }
    let mut q = [[0.0f64; D]; D];
    for (i, row) in q.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    if max_abs == 0.0 {
        return ([0.0f64; D], q);
    }
    let inv_max = 1.0 / max_abs;
    let mut frob2 = 0.0f64;
    for row in &mut m {
        for v in row.iter_mut() {
            *v *= inv_max;
            frob2 += *v * *v;
        }
    }
    let frob_tmp = frob2.max(1e-300).sqrt();
    let frob = max_abs * frob_tmp;
    let inv_f = 1.0 / frob_tmp;
    for row in &mut m {
        for v in row.iter_mut() {
            *v *= inv_f;
        }
    }

    let sweeps = if D <= 3 { 16 } else { 32 };
    for _ in 0..sweeps {
        let mut max_off = 0.0f64;
        for (p, row) in m.iter().enumerate() {
            for &val in &row[(p + 1)..] {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        for p in 0..D {
            for r in (p + 1)..D {
                let apq = m[p][r];
                if apq.abs() <= 1e-16 {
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
        eigs[i] = m[i][i] * frob;
    }
    (eigs, q)
}

/// Exact `f64` cyclic Jacobi eigendecomposition for symmetric `f32` `D×D` blocks.
pub(crate) fn sym_jacobi<const D: usize>(a: &[f32]) -> ([f64; D], [[f64; D]; D]) {
    let mut buf = [0.0f64; 36];
    for i in 0..(D * D) {
        buf[i] = f64::from(a[i]);
    }
    sym_jacobi_f64::<D>(&buf[..D * D])
}

pub(crate) fn reconstruct_sym_f64<const D: usize, const DD: usize>(
    q: &[[f64; D]; D],
    vals: &[f64; D],
) -> [f64; DD] {
    let mut out = [0.0f64; DD];
    for i in 0..D {
        for j in 0..D {
            let mut acc = 0.0f64;
            for k in 0..D {
                acc += q[i][k] * q[j][k] * vals[k];
            }
            out[i * D + j] = acc;
        }
    }
    out
}

fn reconstruct_sym<const D: usize, const DD: usize>(
    q: &[[f64; D]; D],
    vals: &[f64; D],
) -> [f32; DD] {
    let raw = reconstruct_sym_f64::<D, DD>(q, vals);
    let mut out = [0.0f32; DD];
    for i in 0..DD {
        out[i] = raw[i] as f32;
    }
    out
}

pub(crate) fn mat_d_mul_into_f64(a: &[f64], b: &[f64], d: usize, out: &mut [f64]) {
    for r in 0..d {
        for col in 0..d {
            let mut acc = 0.0f64;
            for k in 0..d {
                acc += a[r * d + k] * b[k * d + col];
            }
            out[r * d + col] = acc;
        }
    }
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

/// Exact FP64 $O(D)$-equivariant symmetric pseudoinverse square root $(A^{1/2}, A^{+1/2}, P_{\text{active}})$.
pub(crate) fn sym_pinv_sqrt_f64<const D: usize, const DD: usize>(
    a: &[f64; DD],
    rel_tol: f64,
    abs_eps: f64,
) -> ([f64; DD], [f64; DD], [f64; DD]) {
    let (eigs, q) = sym_jacobi_f64::<D>(a);
    let lam_max = eigs.iter().copied().fold(abs_eps, f64::max);
    let thresh = (rel_tol * lam_max).max(abs_eps);
    let (mut s_val, mut pinv_val, mut act_val) = ([0.0f64; D], [0.0f64; D], [0.0f64; D]);
    for k in 0..D {
        if eigs[k] > thresh {
            let s = eigs[k].sqrt();
            s_val[k] = s;
            pinv_val[k] = 1.0 / s;
            act_val[k] = 1.0;
        }
    }
    (
        reconstruct_sym_f64::<D, DD>(&q, &s_val),
        reconstruct_sym_f64::<D, DD>(&q, &pinv_val),
        reconstruct_sym_f64::<D, DD>(&q, &act_val),
    )
}

/// Exact $O(6)$-equivariant symmetric pseudoinverse square root $(A^{1/2}, A^{+1/2}, P_{\text{active}})$.
pub(crate) fn sym_pinv_sqrt_6x6(
    a: &[f32; 36],
    rel_tol: f64,
    abs_eps: f64,
) -> ([f32; 36], [f32; 36], [f32; 36]) {
    let mut a64 = [0.0f64; 36];
    for i in 0..36 {
        a64[i] = f64::from(a[i]);
    }
    let (s64, p64, act64) = sym_pinv_sqrt_f64::<6, 36>(&a64, rel_tol, abs_eps);
    let (mut s, mut p, mut act) = ([0.0f32; 36], [0.0f32; 36], [0.0f32; 36]);
    for i in 0..36 {
        s[i] = s64[i] as f32;
        p[i] = p64[i] as f32;
        act[i] = act64[i] as f32;
    }
    (s, p, act)
}

/// Exact FP64 $O(d)$-equivariant degree-1/2 homogeneous symmetric PSD square root $A^{1/2}$
/// (matching `geode/math_utils.py::sym_psd_sqrt`).
pub(crate) fn sym_psd_sqrt_d(a: &[f32], d: usize, rel_tol: f64) -> [f32; 36] {
    let mut out = [0.0f32; 36];
    if is_diag_f32(a, d) {
        let mut lam_max = 0.0f64;
        for k in 0..d {
            lam_max = lam_max.max(f64::from(a[k * d + k]));
        }
        let thresh = rel_tol * lam_max;
        for k in 0..d {
            let v = f64::from(a[k * d + k]);
            if v > thresh && v > 0.0 {
                out[k * d + k] = v.sqrt() as f32;
            }
        }
        return out;
    }
    if d == 3 {
        let (eigs, q) = sym_jacobi::<3>(a);
        let lam_max = eigs.iter().copied().fold(0.0f64, f64::max);
        let thresh = rel_tol * lam_max;
        let mut s = [0.0f64; 3];
        for k in 0..3 {
            if eigs[k] > thresh && eigs[k] > 0.0 {
                s[k] = eigs[k].sqrt();
            }
        }
        let r = reconstruct_sym::<3, 9>(&q, &s);
        out[..9].copy_from_slice(&r);
    } else {
        let (eigs, q) = sym_jacobi::<6>(a);
        let lam_max = eigs.iter().copied().fold(0.0f64, f64::max);
        let thresh = rel_tol * lam_max;
        let mut s = [0.0f64; 6];
        for k in 0..6 {
            if eigs[k] > thresh && eigs[k] > 0.0 {
                s[k] = eigs[k].sqrt();
            }
        }
        out = reconstruct_sym::<6, 36>(&q, &s);
    }
    out
}

fn anderson_duffin_impl<const D: usize, const DD: usize>(
    a: &[f32],
    b: &[f32],
    rel_tol: f64,
    is_a_scalar_eye: bool,
    a_scalar: f32,
) -> [f32; DD] {
    if is_a_scalar_eye && is_diag_f32(b, D) {
        let mut b_max = 0.0f64;
        for k in 0..D {
            b_max = b_max.max(f64::from(b[k * D + k]));
        }
        let b_thresh = rel_tol * b_max;
        let w64 = f64::from(a_scalar).max(0.0);
        let mut out = [0.0f32; DD];
        for k in 0..D {
            let bk = f64::from(b[k * D + k]);
            if bk > b_thresh && bk > 0.0 {
                out[k * D + k] = (w64 / (1.0 + w64 * bk)) as f32;
            }
        }
        return out;
    }
    let (eig_b, ub) = sym_jacobi::<D>(b);
    let b_max = eig_b.iter().copied().fold(0.0f64, f64::max);
    let b_thresh = rel_tol * b_max;
    if is_a_scalar_eye {
        let w64 = f64::from(a_scalar).max(0.0);
        let mut w_eff = [0.0f64; D];
        for k in 0..D {
            if eig_b[k] > b_thresh && eig_b[k] > 0.0 {
                w_eff[k] = w64 / (1.0 + w64 * eig_b[k]);
            }
        }
        return reconstruct_sym::<D, DD>(&ub, &w_eff);
    }
    let (mut b_sqrt_ev, mut b_inv_ev) = ([0.0f64; D], [0.0f64; D]);
    for k in 0..D {
        if eig_b[k] > b_thresh && eig_b[k] > 0.0 {
            let s = eig_b[k].sqrt();
            b_sqrt_ev[k] = s;
            b_inv_ev[k] = 1.0 / s;
        }
    }
    let b_sqrt = reconstruct_sym_f64::<D, DD>(&ub, &b_sqrt_ev);
    let b_inv = reconstruct_sym_f64::<D, DD>(&ub, &b_inv_ev);
    let mut a64 = [0.0f64; DD];
    for r in 0..D {
        for c in 0..D {
            a64[r * D + c] = 0.5 * (f64::from(a[r * D + c]) + f64::from(a[c * D + r]));
        }
    }
    let (mut tmp, mut x) = ([0.0f64; DD], [0.0f64; DD]);
    mat_d_mul_into_f64(&a64, &b_sqrt, D, &mut tmp);
    mat_d_mul_into_f64(&b_sqrt, &tmp, D, &mut x);
    let (sig, vx) = sym_jacobi_f64::<D>(&x);
    let mut f_sig = [0.0f64; D];
    for k in 0..D {
        let s = sig[k].max(0.0);
        f_sig[k] = s / (1.0 + s);
    }
    let y = reconstruct_sym_f64::<D, DD>(&vx, &f_sig);
    let mut out64 = [0.0f64; DD];
    mat_d_mul_into_f64(&y, &b_inv, D, &mut tmp);
    mat_d_mul_into_f64(&b_inv, &tmp, D, &mut out64);
    let mut out = [0.0f32; DD];
    for r in 0..D {
        for c in 0..D {
            out[r * D + c] = (0.5 * (out64[r * D + c] + out64[c * D + r])) as f32;
        }
    }
    out
}

/// Exact FP64 $O(d)$-equivariant Anderson–Duffin matrix parallel sum $A : B^+$ for PSD $A, B$
/// (matching `geode/math_utils.py::anderson_duffin_parallel_sum`).
pub(crate) fn anderson_duffin_parallel_sum_d(
    a: &[f32],
    b: &[f32],
    d: usize,
    rel_tol: f64,
    is_a_scalar_eye: bool,
    a_scalar: f32,
) -> [f32; 36] {
    let mut out = [0.0f32; 36];
    if d == 3 {
        let r = anderson_duffin_impl::<3, 9>(a, b, rel_tol, is_a_scalar_eye, a_scalar);
        out[..9].copy_from_slice(&r);
    } else {
        out = anderson_duffin_impl::<6, 36>(a, b, rel_tol, is_a_scalar_eye, a_scalar);
    }
    out
}

/// Dense FP64 lower-triangular Cholesky factorization $A = L L^\top$ for coarsest direct solve.
pub(crate) fn cholesky_factor_f64(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return None;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Solve $L L^\top x = b$ in-place (`x` starts as `b` and is overwritten with the solution).
pub(crate) fn cholesky_solve_f64_in_place(l: &[f64], x: &mut [f64], n: usize) {
    for i in 0..n {
        let mut sum = x[i];
        let row = &l[i * n..i * n + i];
        for (k, &lik) in row.iter().enumerate() {
            sum -= lik * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut sum = x[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
}

/// Eigensolver-free $O(d)$-invariant Schatten-64 upper bound on $\|B\|_2$ (matches `geode/math_utils.py`).
pub(crate) fn sym_psd_spectral_radius_bound_d(b: &[f32], d: usize) -> f32 {
    if is_diag_f32(b, d) {
        // The same bound, not the largest entry alone: a block and the block turned must agree.
        let entry = |k: usize| f64::from(b[k * d + k].abs());
        let max_d = (0..d).map(entry).fold(0.0f64, f64::max);
        if max_d == 0.0 {
            return 0.0;
        }
        let sum: f64 = (0..d).map(|k| (entry(k) / max_d).powi(64)).sum();
        return (max_d * sum.powf(1.0 / 64.0) * (1.0 + 1e-5)) as f32;
    }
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

#[inline]
pub(crate) fn set_neg_skew_f64(
    dst: &mut [f64],
    stride: usize,
    row_off: usize,
    col_off: usize,
    r: [f64; 3],
) {
    dst[row_off * stride + col_off + 1] = r[2];
    dst[row_off * stride + col_off + 2] = -r[1];
    dst[(row_off + 1) * stride + col_off] = -r[2];
    dst[(row_off + 1) * stride + col_off + 2] = r[0];
    dst[(row_off + 2) * stride + col_off] = r[1];
    dst[(row_off + 2) * stride + col_off + 1] = -r[0];
}

pub(crate) struct CommutingMassPhi {
    pub m_tilde: Vec<f32>,
    pub phi: Vec<f32>,
    pub phi_sqrt: Vec<f32>,
    pub phi_inv_safe: Vec<f32>,
    pub q_inv_sqrt: Vec<f32>,
}

pub(crate) fn stalk_active_proj(
    fk: u8,
    free: bool,
    d: usize,
    lane_free: Option<[bool; 6]>,
) -> Vec<f32> {
    let mut p = vec![0.0f32; d * d];
    if !free {
        return p;
    }
    if d == 3 {
        let mask = if fk == GEODE_FIBER_SCALAR_FIELD {
            [true, false, false]
        } else {
            [true, true, true]
        };
        for a in 0..3 {
            if mask[a] && lane_free.is_none_or(|lf| lf[a]) {
                p[a * 3 + a] = 1.0;
            }
        }
    } else {
        let base = if fk == GEODE_FIBER_SCALAR_FIELD {
            [true, false, false, false, false, false]
        } else if is_polar_fiber(fk) {
            [true, true, true, false, false, false]
        } else if is_axial_fiber(fk) {
            [false, false, false, true, true, true]
        } else {
            [true; 6]
        };
        for a in 0..6 {
            if base[a] && lane_free.is_none_or(|lf| lf[a]) {
                p[a * 6 + a] = 1.0;
            }
        }
    }
    p
}

pub(crate) fn combine_nodal_metric(
    d_mass: Option<&[f32]>,
    d_ext: Option<&[f32]>,
) -> Option<Vec<f32>> {
    match (d_mass, d_ext) {
        (None, None) => None,
        (Some(m), None) => Some(m.to_vec()),
        (None, Some(e)) => Some(e.to_vec()),
        (Some(m), Some(e)) => Some(m.iter().zip(e).map(|(&a, &b)| a + b).collect()),
    }
}

fn fill_mass_phi_block<const D: usize, const DD: usize>(
    s_mat: &[f64],
    [m_tilde, phi, phi_sqrt, phi_inv_safe, q_inv_sqrt]: [&mut [f32]; 5],
) {
    if is_diag_f64(s_mat, D) {
        for k in 0..D {
            let ev = s_mat[k * D + k];
            if ev > 0.5 {
                let mu = (ev - 1.0).clamp(0.0, 1.0);
                let pe = (1.0 - mu).max(0.0);
                let idx = k * D + k;
                m_tilde[idx] = mu as f32;
                phi[idx] = pe as f32;
                phi_sqrt[idx] = pe.sqrt() as f32;
                phi_inv_safe[idx] = if pe > 1e-8 { (1.0 / pe) as f32 } else { 0.0 };
                q_inv_sqrt[idx] = (1.0 / (1.0 - 0.5 * mu).max(0.25).sqrt()) as f32;
            }
        }
        return;
    }
    let (eigs, q) = sym_jacobi_f64::<D>(s_mat);
    let (mut mu, mut pe, mut ps, mut pinv, mut qi) = (
        [0.0f64; D],
        [0.0f64; D],
        [0.0f64; D],
        [0.0f64; D],
        [0.0f64; D],
    );
    for k in 0..D {
        if eigs[k] > 0.5 {
            mu[k] = (eigs[k] - 1.0).clamp(0.0, 1.0);
            pe[k] = (1.0 - mu[k]).max(0.0);
            ps[k] = pe[k].sqrt();
            pinv[k] = if pe[k] > 1e-8 { 1.0 / pe[k] } else { 0.0 };
            qi[k] = 1.0 / (1.0 - 0.5 * mu[k]).max(0.25).sqrt();
        }
    }
    let r_mu = reconstruct_sym_f64::<D, DD>(&q, &mu);
    let r_pe = reconstruct_sym_f64::<D, DD>(&q, &pe);
    let r_ps = reconstruct_sym_f64::<D, DD>(&q, &ps);
    let r_pi = reconstruct_sym_f64::<D, DD>(&q, &pinv);
    let r_qi = reconstruct_sym_f64::<D, DD>(&q, &qi);
    for k in 0..DD {
        m_tilde[k] = r_mu[k] as f32;
        phi[k] = r_pe[k] as f32;
        phi_sqrt[k] = r_ps[k] as f32;
        phi_inv_safe[k] = r_pi[k] as f32;
        q_inv_sqrt[k] = r_qi[k] as f32;
    }
}

/// Compute exact commuting `(M_tilde, Phi, Phi_sqrt, Phi_inv_safe, Q_inv_sqrt)` via spectral-gap
/// shift `S = P_active + M_raw` in FP64 (matching `geode/sheaf.py::_compute_mass_and_phi_blocks`).
pub(crate) fn compute_mass_and_phi(
    n: usize,
    d: usize,
    d_inv_sqrt: &[f32],
    d_nodal: Option<&[f32]>,
    p_active: &[f32],
) -> CommutingMassPhi {
    let dd = d * d;
    let has_nz = d_nodal.is_some_and(|dn| dn.iter().any(|&v| v != 0.0));
    let Some(dn) = d_nodal.filter(|_| has_nz) else {
        return CommutingMassPhi {
            m_tilde: vec![0.0f32; n * dd],
            phi: p_active.to_vec(),
            phi_sqrt: p_active.to_vec(),
            phi_inv_safe: p_active.to_vec(),
            q_inv_sqrt: p_active.to_vec(),
        };
    };

    let mut out = CommutingMassPhi {
        m_tilde: vec![0.0f32; n * dd],
        phi: vec![0.0f32; n * dd],
        phi_sqrt: vec![0.0f32; n * dd],
        phi_inv_safe: vec![0.0f32; n * dd],
        q_inv_sqrt: vec![0.0f32; n * dd],
    };
    let each = (
        out.m_tilde.par_chunks_mut(dd),
        out.phi.par_chunks_mut(dd),
        out.phi_sqrt.par_chunks_mut(dd),
        out.phi_inv_safe.par_chunks_mut(dd),
        out.q_inv_sqrt.par_chunks_mut(dd),
    );
    let each = each.into_par_iter().with_min_len(PAR_MIN).enumerate();
    each.for_each(|(i, (m_tilde, phi, phi_sqrt, phi_inv_safe, q_inv_sqrt))| {
        let (mut t1, mut m_raw, mut t2, mut m_p) =
            ([0.0f32; 36], [0.0f32; 36], [0.0f32; 36], [0.0f32; 36]);
        let mut s_mat = [0.0f64; 36];
        let base = i * dd;
        let di = &d_inv_sqrt[base..base + dd];
        let mi = &dn[base..base + dd];
        let pi = &p_active[base..base + dd];
        mat_d_mul_into(mi, di, d, &mut t1[..dd]);
        mat_d_mul_into(di, &t1[..dd], d, &mut m_raw[..dd]);
        mat_d_mul_into(&m_raw[..dd], pi, d, &mut t2[..dd]);
        mat_d_mul_into(pi, &t2[..dd], d, &mut m_p[..dd]);
        for r in 0..d {
            for c in 0..d {
                let sym = 0.5 * (f64::from(m_p[r * d + c]) + f64::from(m_p[c * d + r]));
                s_mat[r * d + c] = f64::from(pi[r * d + c]) + sym;
            }
        }
        let blocks = [m_tilde, phi, phi_sqrt, phi_inv_safe, q_inv_sqrt];
        if d == 3 {
            fill_mass_phi_block::<3, 9>(&s_mat[..9], blocks);
        } else {
            fill_mass_phi_block::<6, 36>(&s_mat, blocks);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_and_the_block_turned_have_one_spectral_bound() {
        // The same two stiffnesses, along the axes and turned by 45 degrees.
        let straight = [3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 2.9];
        let turned = [2.95, 0.0, 0.05, 0.0, 3.0, 0.0, 0.05, 0.0, 2.95];
        let a = sym_psd_spectral_radius_bound_d(&straight, 3);
        let b = sym_psd_spectral_radius_bound_d(&turned, 3);
        assert!((a / b - 1.0).abs() < 1e-5, "{a} and {b}");
        assert!(a > 3.0 && a < 3.0 * 3.0f32.powf(1.0 / 64.0) * 1.001);
    }

    #[test]
    fn a_coupling_is_weighed_against_the_axes_it_couples() {
        // 8 is nothing beside 3e7 and twice the axis it reaches.
        let sheared = [3.0e7, 0.0, 8.0, 0.0, 3.0e7, 0.0, 8.0, 0.0, 4.0];
        assert!(!is_diag_f32(&sheared, 3));
        assert!(is_diag_f32(
            &[3.0e7, 1.0, 0.0, 1.0, 3.0e7, 0.0, 0.0, 0.0, 4.0],
            3
        ));
    }
}
