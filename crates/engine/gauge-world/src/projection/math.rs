//! Low-level linear algebra, color-transfer LUTs, robust Huber consensus fusion,
//! analytical surface-to-image pullback metrics $G_t = J_t^\top J_t$, and calibrated
//! epistemic trust mapping for multi-frame camera projection.

use std::sync::LazyLock;

// How well a point is known from the cameras that saw it, as the Posterior v2 packer has it too.
pub(crate) use gauge_geom::epistemic::{
    accumulate_metric, border_weight, camera_pullback_jacobian, clamp_metric_f32, footprint_weight,
    fuse_multiview_huber, metric_from_jacobian, weighted_median_sorted,
};

pub(crate) static SRGB_TO_LINEAR_LUT: LazyLock<[f32; 256]> = LazyLock::new(srgb_to_linear_lut);

fn srgb_to_linear_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let c = i as f64 / 255.0;
        let lin = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
        *slot = lin as f32;
    }
    lut
}

#[inline]
pub(crate) fn linear_to_srgb_u8(lin: f32) -> u8 {
    let c = if lin.is_finite() {
        f64::from(lin.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub(crate) fn unit3(a: [f64; 3]) -> [f64; 3] {
    let l = norm3(a);
    if l > 1e-12 && l.is_finite() {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, -1.0]
    }
}

#[inline]
pub(crate) fn luma709(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[inline]
pub(crate) fn edge2d(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

/// Compute constant world-space surface tangents `(\partial p / \partial u, \partial p / \partial v)`
/// over one triangle with world positions `(p0, p1, p2)` and normalized UV coords `(uv0, uv1, uv2)`.
/// Returns `None` for degenerate UV triangles.
#[inline]
pub(crate) fn triangle_uv_tangents(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    uv0: [f32; 2],
    uv1: [f32; 2],
    uv2: [f32; 2],
) -> Option<([f64; 3], [f64; 3])> {
    let du1 = f64::from(uv1[0]) - f64::from(uv0[0]);
    let dv1 = f64::from(uv1[1]) - f64::from(uv0[1]);
    let du2 = f64::from(uv2[0]) - f64::from(uv0[0]);
    let dv2 = f64::from(uv2[1]) - f64::from(uv0[1]);
    let det = du1 * dv2 - du2 * dv1;
    if !(det.is_finite() && det.abs() > 1e-16) {
        return None;
    }
    let inv = 1.0 / det;
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let dp_du = [0, 1, 2].map(|a| (dv2 * e1[a] - dv1 * e2[a]) * inv);
    let dp_dv = [0, 1, 2].map(|a| (-du2 * e1[a] + du1 * e2[a]) * inv);
    if dp_du.iter().all(|v| v.is_finite()) && dp_dv.iter().all(|v| v.is_finite()) {
        Some((dp_du, dp_dv))
    } else {
        None
    }
}

#[inline]
fn sym2_eigenvalues_f64(g: [f32; 3]) -> (f64, f64) {
    let g0 = f64::from(g[0]);
    let g1 = f64::from(g[1]);
    let g2 = f64::from(g[2]);
    if !(g0.is_finite() && g1.is_finite() && g2.is_finite()) {
        return (0.0, 0.0);
    }
    let trace = g0 + g2;
    let disc = (g0 - g2).hypot(2.0 * g1);
    let lam_max = (0.5 * (trace + disc)).max(0.0);
    let lam_min = if lam_max > 0.0 {
        let det = (g0 * g2 - g1 * g1).max(0.0);
        if det.is_finite() {
            (det / lam_max).min(lam_max)
        } else {
            (0.5 * (trace - disc)).max(0.0)
        }
    } else {
        0.0
    };
    (lam_max, lam_min)
}

/// Eigenvalues `(lambda_max, lambda_min)` of a symmetric positive semi-definite 2×2 tensor
/// `[g_uu, g_uv, g_vv]` computed in `f64` without overflow or catastrophic cancellation.
#[inline]
pub fn sym2_eigenvalues(g: [f32; 3]) -> (f32, f32) {
    let (lam_max, lam_min) = sym2_eigenvalues_f64(g);
    let cap = f64::from(f32::MAX);
    (lam_max.min(cap) as f32, lam_min.min(cap) as f32)
}

/// Map continuous projection diagnostics to an 8-bit epistemic trust byte.
///
/// Invariants:
/// - Strictly `0` if and only if the texel is unobserved (`obs_count == 0` or `precision <= 0`).
/// - Strictly monotonic in `precision` (holding residual and sampling density fixed).
/// - Strictly decreasing in multi-view `residual_rms` calibrated to `sensor_sigma`.
/// - Downweights severely foreshortened texels via the smaller singular value of the
///   effective-weight pullback metric $G = \sum_t V_t w_{\mathrm{eff},t} J_t^\top J_t$.
#[inline]
pub(crate) fn compute_trust_u8(
    precision: f32,
    residual_rms: f32,
    metric: [f32; 3],
    obs_count: u16,
    sensor_sigma: f64,
) -> u8 {
    if obs_count == 0 || !(precision.is_finite() && precision > 0.0) {
        return 0;
    }
    let p = f64::from(precision);
    let r = if residual_rms.is_finite() && residual_rms > 0.0 {
        f64::from(residual_rms)
    } else {
        0.0
    };
    let t_prec = p / (p + 0.25);
    let r_scale = (sensor_sigma.max(0.0) * 3.0).max(0.06);
    let ratio = r / r_scale;
    let t_cons = 1.0 / (1.0 + ratio * ratio);

    let (lam_max, lam_min) = sym2_eigenvalues_f64(metric);
    let t_samp = if lam_max > 0.0 && lam_max.is_finite() {
        let min_sv = (lam_min / p.max(1e-15)).max(0.0).sqrt();
        min_sv / (min_sv + 0.25)
    } else {
        // Degenerate zero-area world or UV triangle: penalize conservatively instead of full trust.
        0.0
    };

    let trust = (t_prec * t_cons * t_samp).clamp(0.0, 1.0);
    ((trust * 255.0).round() as u8).max(1)
}

/// The smallest pivot the projection's linear solves accept ([`gauge_geom::linalg::solve_gepp`]).
pub(crate) const PIVOT_FLOOR: f64 = 1e-12;
