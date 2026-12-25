//! Heckbert Elliptical Weighted Average (EWA) sampling over the Riemannian pullback metric
//! `G = J^T J` of a 2D UV pullback: the per-pixel footprint ellipse, its mip level and
//! anisotropy ([`PullbackMetric`]), and the elliptical tap loop ([`sample_ewa_taps`]).
//!
//! This is the form with a Jacobian at every pixel (a projection onto a surface), whose taps a
//! caller may reject (a depth test). A whole picture placed through one affine map is sampled
//! by [`crate::FrameBuffer::placement_ewa`] and [`crate::Placement::sample_ewa`] instead, which
//! take the GPU composite's taps exactly: they do not prescale `J`, take at most 2 taps along
//! the minor axis where this takes 4, and keep the taps outside the unit ellipse this drops.

/// Maximum anisotropy ratio (`rho = sqrt(lambda_max / lambda_min)`) sampled by Heckbert EWA.
pub const EWA_MAX_ANISOTROPY: f32 = 8.0;

/// Riemannian pullback metric tensor `G = J^T J` of a 2D UV pullback `φ(x, y) = (u, v)`.
///
/// Given Jacobian `J = ∂(u, v) / ∂(x, y) = [[ux, uy], [vx, vy]]`, `G = [[a, b], [b, c]]` is
/// symmetric positive semi-definite with eigenvalues `lambda_max >= lambda_min >= 0`, mipmap level
/// `l = 0.5 * log2(max(lambda_min, 1))`, and anisotropy ratio `rho = min(sqrt(lambda_max /
/// lambda_min), 8)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PullbackMetric {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub lambda_max: f32,
    pub lambda_min: f32,
    pub mip_level: f32,
    pub anisotropy: f32,
    /// Unit screen-space eigenvector corresponding to `lambda_max`.
    pub v_max: [f32; 2],
    /// Pushforward major axis `J * v_max` in source UV pixels (length `sqrt(lambda_max)`).
    pub major_uv: [f32; 2],
    /// Pushforward minor axis `J * v_min` in source UV pixels (length `sqrt(lambda_min)`).
    pub minor_uv: [f32; 2],
}

impl PullbackMetric {
    /// Compute the exact pullback metric `G = J^T J` and its eigendecomposition from the `2×2`
    /// Jacobian `j = [[du/dx, du/dy], [dv/dx, dv/dy]]`.
    pub fn from_jacobian(j: [[f32; 2]; 2]) -> Self {
        let [ux, uy] = j[0];
        let [vx, vy] = j[1];
        if !(ux.is_finite() && uy.is_finite() && vx.is_finite() && vy.is_finite()) {
            return Self {
                a: 1.0,
                b: 0.0,
                c: 1.0,
                lambda_max: 1.0,
                lambda_min: 1.0,
                mip_level: 0.0,
                anisotropy: 1.0,
                v_max: [1.0, 0.0],
                major_uv: [1.0, 0.0],
                minor_uv: [0.0, 1.0],
            };
        }
        let scale = ux.abs().max(uy.abs()).max(vx.abs()).max(vy.abs());
        if scale == 0.0 {
            return Self {
                a: 0.0,
                b: 0.0,
                c: 0.0,
                lambda_max: 0.0,
                lambda_min: 0.0,
                mip_level: 0.0,
                anisotropy: 1.0,
                v_max: [1.0, 0.0],
                major_uv: [0.0, 0.0],
                minor_uv: [0.0, 0.0],
            };
        }
        // Prescale to unit peak magnitude so `a, b, c` lie in `[-2, 2]` and `diff^2 + b^2` /
        // eigenvector norms never overflow or lose scale invariance across the full `f32` range.
        let inv_s = 1.0 / scale;
        let (sux, suy, svx, svy) = (ux * inv_s, uy * inv_s, vx * inv_s, vy * inv_s);
        let sa = sux * sux + svx * svx;
        let sb = sux * suy + svx * svy;
        let sc = suy * suy + svy * svy;
        let half_tr = 0.5 * (sa + sc);
        let diff = 0.5 * (sa - sc);
        let disc = (diff * diff + sb * sb).sqrt();
        let sl_max = (half_tr + disc).max(0.0);
        let sl_min = (half_tr - disc).max(0.0);
        let sigma_max = scale * sl_max.sqrt();
        let sigma_min = scale * sl_min.sqrt();
        let s2 = scale * scale;
        let a = sa * s2;
        let b = sb * s2;
        let c = sc * s2;
        let lambda_max = sigma_max * sigma_max;
        let lambda_min = sigma_min * sigma_min;
        let mip_level = sigma_min.max(1.0).log2();
        let anisotropy = if sl_min <= 1e-8 * sl_max {
            EWA_MAX_ANISOTROPY
        } else {
            (sl_max / sl_min).sqrt().clamp(1.0, EWA_MAX_ANISOTROPY)
        };
        let v_max = if sb.abs() > 1e-10 * (sa + sc) {
            let e1 = [sl_max - sc, sb];
            let e2 = [sb, sl_max - sa];
            let n1 = e1[0] * e1[0] + e1[1] * e1[1];
            let n2 = e2[0] * e2[0] + e2[1] * e2[1];
            let chosen = if n1 >= n2 { e1 } else { e2 };
            let inv = 1.0
                / (chosen[0] * chosen[0] + chosen[1] * chosen[1])
                    .max(1e-20)
                    .sqrt();
            [chosen[0] * inv, chosen[1] * inv]
        } else if sa >= sc {
            [1.0, 0.0]
        } else {
            [0.0, 1.0]
        };
        let v_min = [-v_max[1], v_max[0]];
        let major_uv = [ux * v_max[0] + uy * v_max[1], vx * v_max[0] + vy * v_max[1]];
        let minor_uv = [ux * v_min[0] + uy * v_min[1], vx * v_min[0] + vy * v_min[1]];
        Self {
            a,
            b,
            c,
            lambda_max,
            lambda_min,
            mip_level,
            anisotropy,
            v_max,
            major_uv,
            minor_uv,
        }
    }

    /// True when the pullback does not minify along any direction (`lambda_max <= 1 + 1e-4`), so
    /// EWA reduces identically to standard single-tap bilinear sampling.
    #[inline]
    pub fn is_unit_or_magnifying(&self) -> bool {
        self.lambda_max <= 1.0 + 1e-4
    }
}

/// Evaluate Heckbert Elliptical Weighted Average (EWA) around source pixel coordinate `(uu, vv)`
/// (where pixel `(0, 0)` center is `(0.5, 0.5)`) using the Riemannian pullback metric `G = J^T J`,
/// passing each tap's source pixel `(px, py)` and normalized principal-axis coordinates `(ti, tj)`
/// (`ti^2 + tj^2 <= 0.25`) so callers can evaluate exact tangent-plane quantities such as
/// predicted depth `z_pred`.
///
/// - Reduces **identically** to `tap(uu, vv, 0.0, 0.0)` when `metric.is_unit_or_magnifying()`.
/// - Returning `None` from `tap` cleanly omits masked or depth-occluded samples without bleeding
///   across silhouette edges; if every off-center elliptical tap is rejected, falls back to
///   `tap(uu, vv, 0.0, 0.0)`.
pub fn sample_ewa_taps<const N: usize>(
    uu: f32,
    vv: f32,
    metric: &PullbackMetric,
    mut tap: impl FnMut(f32, f32, f32, f32) -> Option<[f64; N]>,
) -> Option<[f64; N]> {
    if !(uu.is_finite() && vv.is_finite()) {
        return None;
    }
    if !(metric.major_uv[0].is_finite()
        && metric.major_uv[1].is_finite()
        && metric.minor_uv[0].is_finite()
        && metric.minor_uv[1].is_finite())
        || metric.lambda_max.is_nan()
        || metric.lambda_min.is_nan()
        || metric.is_unit_or_magnifying()
    {
        return tap(uu, vv, 0.0, 0.0);
    }
    let sigma_maj = metric.major_uv[0].hypot(metric.major_uv[1]);
    let sigma_min = metric.minor_uv[0].hypot(metric.minor_uv[1]);
    if !(sigma_maj.is_finite() && sigma_min.is_finite()) {
        return tap(uu, vv, 0.0, 0.0);
    }
    let n_maj = sigma_maj.max(0.0).ceil().clamp(1.0, 8.0) as i32;
    let n_min = sigma_min.max(0.0).ceil().clamp(1.0, 4.0) as i32;
    let mut acc = [0.0f64; N];
    let mut wsum = 0.0f64;
    for j in 0..n_min {
        let tj = if n_min > 1 {
            (j as f32 + 0.5) / n_min as f32 - 0.5
        } else {
            0.0
        };
        for i in 0..n_maj {
            let ti = if n_maj > 1 {
                (i as f32 + 0.5) / n_maj as f32 - 0.5
            } else {
                0.0
            };
            let r2 = ti * ti + tj * tj;
            if r2 > 0.25 {
                continue;
            }
            let px = uu + metric.major_uv[0] * ti + metric.minor_uv[0] * tj;
            let py = vv + metric.major_uv[1] * ti + metric.minor_uv[1] * tj;
            if !(px.is_finite() && py.is_finite()) {
                continue;
            }
            if let Some(sample) = tap(px, py, ti, tj) {
                let wt = f64::from((-2.0 * r2).exp());
                for k in 0..N {
                    acc[k] += sample[k] * wt;
                }
                wsum += wt;
            }
        }
    }
    if wsum > 1e-12 {
        let inv = 1.0 / wsum;
        Some(acc.map(|v| v * inv))
    } else {
        tap(uu, vv, 0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_geom::dual::Dual as GenericDual;

    type Dual = GenericDual<f32>;

    #[test]
    fn pullback_metric_is_the_eigensystem_of_jt_j_and_stays_finite_when_prescaled() {
        // 1. The metric of a projective map's `Dual` forward-mode Jacobian is `G = J^T J`, and
        //    `v_max` is its eigenvector for `lambda_max`.
        let m = [[3.2f32, 0.7, 4.0], [-0.4, 1.4, 2.5], [0.004, -0.002, 1.0]];
        let map = |[dx, dy]: [Dual; 2]| {
            let c = Dual::constant;
            let w = c(m[2][0]) * dx + c(m[2][1]) * dy + c(m[2][2]);
            let u = (c(m[0][0]) * dx + c(m[0][1]) * dy + c(m[0][2])) / w;
            let v = (c(m[1][0]) * dx + c(m[1][1]) * dy + c(m[1][2])) / w;
            [u, v]
        };
        for (x, y) in [(5.5f32, 7.5f32), (24.5, 19.5), (41.5, 33.5)] {
            let dx = map([Dual::variable(x), Dual::constant(y)]);
            let dy = map([Dual::constant(x), Dual::variable(y)]);
            let j = [[dx[0].deriv, dy[0].deriv], [dx[1].deriv, dy[1].deriv]];
            let metric = PullbackMetric::from_jacobian(j);
            let [[ux, uy], [vx, vy]] = j;
            assert!((metric.a - (ux * ux + vx * vx)).abs() < 1e-4);
            assert!((metric.b - (ux * uy + vx * vy)).abs() < 1e-4);
            assert!((metric.c - (uy * uy + vy * vy)).abs() < 1e-4);
            let gx = metric.a * metric.v_max[0] + metric.b * metric.v_max[1];
            let gy = metric.b * metric.v_max[0] + metric.c * metric.v_max[1];
            assert!((gx - metric.lambda_max * metric.v_max[0]).abs() < 1e-3);
            assert!((gy - metric.lambda_max * metric.v_max[1]).abs() < 1e-3);
        }

        // 2. Prescaling keeps PullbackMetric finite, unit-length v_max, and scale-invariant across
        //    extreme Jacobians (`1e-5` up to `1e20`) where naive `j^4` overflows `f32::MAX`.
        for j in [
            [[4e9f32, 4e9], [0.0, 0.0]],
            [[1e10, 1e10], [0.0, 0.0]],
            [[1e20, 0.0], [0.0, 1e20]],
            [[1e-5, 1e-5], [0.0, 0.0]],
        ] {
            let m = PullbackMetric::from_jacobian(j);
            let vn = m.v_max[0].hypot(m.v_max[1]);
            assert!((vn - 1.0).abs() < 1e-5, "j={j:?} v_max={:?}", m.v_max);
            assert!(m.major_uv[0].is_finite() && m.major_uv[1].is_finite());
            assert!(m.minor_uv[0].is_finite() && m.minor_uv[1].is_finite());
            assert!(m.anisotropy.is_finite());
        }
        let tiny = PullbackMetric::from_jacobian([[1e-5, 1e-5], [0.0, 0.0]]);
        assert!(
            (tiny.v_max[0].abs() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-4,
            "expected diagonal eigenvector at 1e-5, got {:?}",
            tiny.v_max
        );
        let huge = PullbackMetric::from_jacobian([[1e20, 0.0], [0.0, 1e20]]);
        assert!(!huge.is_unit_or_magnifying());
    }
}
