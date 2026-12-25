//! Ehresmann horizontal/vertical principal-bundle connection on parameter spaces equipped with a
//! diagonal non-negative Riemannian metric $W = \operatorname{diag}(w_0, \dots, w_{n-1})$.
//!
//! Several inverse solvers in Gauge share the exact same quotient-bundle structure:
//! - Projective $\mathrm{Sim}(3)$ camera-ray depth–scale drift in rigid 4D adjoint fitting;
//! - Rigid $\mathrm{SE}(3)$ handle modes factored out of non-rigid cage deformation;
//! - Unobservable Fisher-information nullspace directions in multi-frame scene matching;
//! - The $\mathrm{Sim}(3)$ datum of bundle adjustment (turning, moving and scaling every camera and
//!   point together), taken out of the reduced right-hand side once the points are eliminated.
//!
//! Given vertical fiber generator columns $V = [v_1, \dots, v_k] \in \mathbb{R}^{n \times k}$,
//! two-pass reorthogonalized modified Gram–Schmidt under the $W$-inner product
//! $\langle x, y \rangle_W = x^\top W y$ extracts a $W$-orthonormal vertical basis
//! $G \in \mathbb{R}^{n \times r}$ satisfying $G^\top W G = I_r$. The resulting dual horizontal
//! projectors are:
//! - Tangent (step) projector: $P \Delta = \Delta - G (G^\top W \Delta)$, satisfying
//!   $G^\top W (P \Delta) = 0$ and $P^2 = P$.
//! - Cotangent (gradient / covector) projector: $P^* g = g - W G (G^\top g)$, satisfying
//!   $G^\top (P^* g) = 0$, $(P^*)^2 = P^*$, and exact duality
//!   $g^\top (P \Delta) = (P^* g)^\top \Delta$.
//!
//! Damped variants $P_\gamma = I - \gamma G G^\top W$ and $P_\gamma^* = I - \gamma W G G^\top$
//! with $\gamma \in [0, 1]$ preserve exact adjointness $g^\top (P_\gamma \Delta) =
//! (P_\gamma^* g)^\top \Delta$ when a solver pairs horizontal projection with a gentle
//! gauge-fixing restoring potential.

/// Relative residual $W$-norm squared threshold below which a column is treated as linearly
/// dependent on previously accepted vertical basis vectors.
const REL_DEP_TOL_SQ: f64 = 1e-12;

/// Principal-bundle horizontal connection defined by a $W$-orthonormal vertical basis $G$ under a
/// diagonal non-negative metric $W = \operatorname{diag}(w_0, \dots, w_{n-1})$.
#[derive(Clone, Debug, PartialEq)]
pub struct GaugeConnection {
    /// Diagonal metric entries (`>= 0.0`, all finite).
    weight: Vec<f64>,
    /// Element-wise `weight[i].sqrt()` used to evaluate `(x * sw) * (y * sw)` without spurious
    /// overflow/underflow or `inf * 0.0 = NaN` poisoning on zero-weight coordinates.
    sqrt_weight: Vec<f64>,
    /// Columns of $G \in \mathbb{R}^{n \times r}$ with $G^\top W G = I_r$.
    basis: Vec<Vec<f64>>,
}

#[inline]
fn weighted_dot(a: &[f64], b: &[f64], sqrt_weight: &[f64]) -> f64 {
    let mut sum = 0.0f64;
    for ((&x, &y), &sw) in a.iter().zip(b).zip(sqrt_weight) {
        if sw == 0.0 {
            continue;
        }
        sum += (x * sw) * (y * sw);
    }
    sum
}

#[inline]
fn clamp_damping(gamma: f64) -> f64 {
    if gamma.is_finite() {
        gamma.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

impl GaugeConnection {
    /// Build a connection with diagonal metric `weight` and vertical fiber `generators`.
    ///
    /// Negative or non-finite metric entries are clamped to `0.0`. Generator columns whose length
    /// does not equal `weight.len()`, that contain non-finite numbers on positive-weight
    /// coordinates (or any coordinate), or that are zero / linearly dependent under $W$ are
    /// skipped cleanly without panicking. Incoming columns are prescaled by their peak
    /// `|col[i]| * sqrt(weight[i])` so arbitrarily large/small finite directions and subnormal
    /// weights orthonormalize without spurious overflow or underflow.
    pub fn from_weighted(weight: Vec<f64>, generators: impl IntoIterator<Item = Vec<f64>>) -> Self {
        let weight: Vec<f64> = weight
            .into_iter()
            .map(|w| if w.is_finite() && w > 0.0 { w } else { 0.0 })
            .collect();
        let sqrt_weight: Vec<f64> = weight.iter().map(|&w| w.sqrt()).collect();
        let dim = weight.len();
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for mut column in generators {
            if column.len() != dim || !column.iter().all(|v| v.is_finite()) {
                continue;
            }
            let mut peak = 0.0f64;
            for (&c, &sw) in column.iter().zip(&sqrt_weight) {
                if sw == 0.0 {
                    continue;
                }
                let scaled = c.abs() * sw;
                if scaled > peak {
                    peak = scaled;
                }
            }
            if !peak.is_finite() || peak == 0.0 {
                continue;
            }
            // Prescale into unit peak W-magnitude so `weighted_dot` stays in `[1, dim]`.
            let inv_peak = 1.0 / peak;
            if inv_peak.is_finite() && inv_peak > 0.0 {
                for (value, &sw) in column.iter_mut().zip(&sqrt_weight) {
                    if sw == 0.0 {
                        // Zero-weight coordinate contributes nothing to the W-norm; scale when
                        // finite so unprojected gauge entries remain bounded.
                        let scaled = *value * inv_peak;
                        if scaled.is_finite() {
                            *value = scaled;
                        } else {
                            *value = 0.0;
                        }
                    } else {
                        *value *= inv_peak;
                    }
                }
            }
            if !column.iter().all(|v| v.is_finite()) {
                continue;
            }
            let whole = weighted_dot(&column, &column, &sqrt_weight);
            if !whole.is_finite() || whole <= 0.0 {
                continue;
            }
            // Two-pass reorthogonalized modified Gram–Schmidt under the W-inner product.
            for _ in 0..2 {
                for held in &basis {
                    let along = weighted_dot(held, &column, &sqrt_weight);
                    if !along.is_finite() {
                        break;
                    }
                    for (value, &b) in column.iter_mut().zip(held) {
                        *value -= along * b;
                    }
                }
            }
            if !column.iter().all(|v| v.is_finite()) {
                continue;
            }
            let left = weighted_dot(&column, &column, &sqrt_weight);
            if !left.is_finite() || left <= REL_DEP_TOL_SQ * whole {
                continue;
            }
            let inv_norm = 1.0 / left.sqrt();
            if !inv_norm.is_finite() {
                continue;
            }
            for value in &mut column {
                *value *= inv_norm;
            }
            if column.iter().all(|v| v.is_finite()) {
                basis.push(column);
            }
        }
        Self {
            weight,
            sqrt_weight,
            basis,
        }
    }

    /// Build a connection under the standard Euclidean metric $W = I_{\text{dim}}$.
    pub fn euclidean(dim: usize, generators: impl IntoIterator<Item = Vec<f64>>) -> Self {
        Self::from_weighted(vec![1.0; dim], generators)
    }

    /// Trivial connection with empty vertical fiber ($P = P^* = I_{\text{dim}}$).
    pub fn trivial(dim: usize) -> Self {
        Self {
            weight: vec![1.0; dim],
            sqrt_weight: vec![1.0; dim],
            basis: Vec::new(),
        }
    }

    /// Ambient parameter space dimension $n$.
    #[inline]
    pub fn dim(&self) -> usize {
        self.weight.len()
    }

    /// Dimension $r$ of the orthonormal vertical gauge subspace ($0 \le r \le n$).
    #[inline]
    pub fn rank(&self) -> usize {
        self.basis.len()
    }

    /// True when no vertical directions were retained ($P = P^* = I$).
    #[inline]
    pub fn is_trivial(&self) -> bool {
        self.basis.is_empty()
    }

    /// Diagonal Riemannian metric weights $W$.
    #[inline]
    pub fn weight(&self) -> &[f64] {
        &self.weight
    }

    /// $W$-orthonormal vertical basis columns $G$ ($G^\top W G = I_r$).
    #[inline]
    pub fn basis(&self) -> &[Vec<f64>] {
        &self.basis
    }

    /// Tangent-space horizontal projection: `step <- step - G (G^T W step)`.
    ///
    /// Operates on `step[..self.dim()]`; no-op if `step.len() < self.dim()` or `self.is_trivial()`.
    pub fn project_step(&self, step: &mut [f64]) {
        self.project_step_damped(step, 1.0);
    }

    /// Damped tangent-space horizontal projection: `step <- step - gamma * G (G^T W step)` with
    /// `gamma` clamped to `[0.0, 1.0]` (`0.0` if non-finite).
    ///
    /// Coefficients `G^T W step` are evaluated simultaneously against the incoming `step` so exact
    /// adjointness `g^T (P_gamma v) == (P_gamma^* g)^T v` holds independently of basis ordering
    /// for every `gamma` in `[0, 1]`.
    pub fn project_step_damped(&self, step: &mut [f64], gamma: f64) {
        let dim = self.weight.len();
        let gamma = clamp_damping(gamma);
        if self.basis.is_empty() || gamma == 0.0 || step.len() < dim {
            return;
        }
        let target = &mut step[..dim];
        let coeffs: Vec<f64> = self
            .basis
            .iter()
            .map(|held| gamma * weighted_dot(held, target, &self.sqrt_weight))
            .collect();
        for (held, coeff) in self.basis.iter().zip(coeffs) {
            for (s, &b) in target.iter_mut().zip(held) {
                if b != 0.0 {
                    *s -= coeff * b;
                }
            }
        }
    }

    /// Return the horizontal tangent copy $P \Delta$ of `step`.
    pub fn horizontal_step(&self, step: &[f64]) -> Vec<f64> {
        let mut out = step.to_vec();
        self.project_step(&mut out);
        out
    }

    /// Cotangent-space dual horizontal projection: `grad <- grad - W G (G^T grad)`.
    ///
    /// Operates on `grad[..self.dim()]`; no-op if `grad.len() < self.dim()` or `self.is_trivial()`.
    pub fn project_gradient(&self, grad: &mut [f64]) {
        self.project_gradient_damped(grad, 1.0);
    }

    /// Damped cotangent-space dual horizontal projection:
    /// `grad <- grad - gamma * W G (G^T grad)` with `gamma` clamped to `[0.0, 1.0]`.
    pub fn project_gradient_damped(&self, grad: &mut [f64], gamma: f64) {
        let dim = self.weight.len();
        let gamma = clamp_damping(gamma);
        if self.basis.is_empty() || gamma == 0.0 || grad.len() < dim {
            return;
        }
        let target = &mut grad[..dim];
        let coeffs: Vec<f64> = self
            .basis
            .iter()
            .map(|held| {
                let mut acc = 0.0f64;
                for (&b, &g) in held.iter().zip(target.iter()) {
                    if b != 0.0 {
                        acc += b * g;
                    }
                }
                gamma * acc
            })
            .collect();
        for (held, coeff) in self.basis.iter().zip(coeffs) {
            for ((g, &b), &sw) in target.iter_mut().zip(held).zip(&self.sqrt_weight) {
                if sw == 0.0 || b == 0.0 {
                    continue;
                }
                // Group via `sw` to prevent `(coeff * w)` overflow/underflow under extreme weights.
                *g -= (coeff * sw) * (b * sw);
            }
        }
    }

    /// Squared $W$-norm of the vertical (pure-gauge) component of `step`:
    /// $\|(I - P)\Delta\|_W^2 = \|G^\top W \Delta\|_2^2$. Returns `0.0` if `step.len() < dim`.
    pub fn vertical_step_norm_sq(&self, step: &[f64]) -> f64 {
        let dim = self.weight.len();
        if self.basis.is_empty() || step.len() < dim {
            return 0.0;
        }
        let slice = &step[..dim];
        self.basis
            .iter()
            .map(|held| {
                let c = weighted_dot(held, slice, &self.sqrt_weight);
                c * c
            })
            .sum()
    }

    /// Horizontal least-change bidirectional lens putback under the $W$-metric:
    ///
    /// $$\delta\theta = \arg\min_{\delta\theta \in \mathcal{H}}
    ///   \left(\tfrac{1}{2}\|\delta\theta\|_W^2 + \tfrac{1}{2\lambda}\|J\,\delta\theta - \delta y\|_2^2\right)$$
    ///
    /// where $\mathcal{H} = \{\delta\theta : G^\top W\,\delta\theta = 0\}$ is the horizontal
    /// subspace of this connection, $J \in \mathbb{R}^{m \times n}$ is the linearized forward
    /// compiler map (`jacobian_rows`), $\delta y \in \mathbb{R}^m$ is the requested output edit,
    /// and $\lambda \ge 0$ (`damping`) is Tikhonov regularization ($\lambda = 0$ computes the
    /// exact minimum-$W$-norm horizontal Moore–Penrose pseudoinverse, even when $J$ is
    /// rank-deficient or overconstrained).
    ///
    /// Coordinates with zero metric weight ($w_k = 0$) are held fixed ($\delta\theta_k = 0$).
    /// Returns `None` on dimension mismatch, negative/non-finite `damping`, or non-finite inputs.
    pub fn least_change_putback<R: AsRef<[f64]>>(
        &self,
        jacobian_rows: &[R],
        delta_y: &[f64],
        damping: f64,
    ) -> Option<Vec<f64>> {
        let dim = self.weight.len();
        let m = delta_y.len();
        if jacobian_rows.len() != m || !damping.is_finite() || damping < 0.0 {
            return None;
        }
        if !delta_y.iter().all(|v| v.is_finite()) {
            return None;
        }
        if m == 0 || dim == 0 {
            return Some(vec![0.0; dim]);
        }

        // Project each Jacobian row (a covector) into the horizontal cotangent space: h_a = P^* j_a.
        let mut horiz_rows: Vec<Vec<f64>> = Vec::with_capacity(m);
        for row in jacobian_rows {
            let slice = row.as_ref();
            if slice.len() != dim || !slice.iter().all(|v| v.is_finite()) {
                return None;
            }
            let mut h = slice.to_vec();
            self.project_gradient(&mut h);
            horiz_rows.push(h);
        }

        // Form the symmetric positive semidefinite dual Gram matrix A = J_H W^+ J_H^T.
        let mut gram = vec![0.0f64; m * m];
        for a in 0..m {
            for b in a..m {
                let mut acc = 0.0f64;
                for ((&ha, &hb), &w) in horiz_rows[a].iter().zip(&horiz_rows[b]).zip(&self.weight) {
                    if w > 0.0 {
                        acc += (ha * hb) / w;
                    }
                }
                if !acc.is_finite() {
                    return None;
                }
                gram[a * m + b] = acc;
                gram[b * m + a] = acc;
            }
        }

        // Spectral regularized pseudoinverse u = (A + lambda I)^+ delta_y on the active range.
        let (eigvals, eigvecs) = crate::linalg::symmetric_eigen(&gram, m);
        let max_ev = eigvals.iter().copied().fold(0.0f64, f64::max);
        let cutoff = 1e-12 * max_ev.max(1.0);
        let mut dual = vec![0.0f64; m];
        for (idx, &ev) in eigvals.iter().enumerate() {
            if !ev.is_finite() || ev <= cutoff {
                continue;
            }
            let mut proj = 0.0f64;
            for r in 0..m {
                proj += eigvecs[r * m + idx] * delta_y[r];
            }
            let coeff = proj / (ev + damping);
            if !coeff.is_finite() {
                return None;
            }
            for r in 0..m {
                dual[r] += coeff * eigvecs[r * m + idx];
            }
        }

        // Lift dual multipliers back to horizontal primal step: delta_theta = P (W^+ J_H^T u).
        let mut step = vec![0.0f64; dim];
        for (a, &u_a) in dual.iter().enumerate() {
            if u_a == 0.0 {
                continue;
            }
            for ((s, &h_ak), &w) in step.iter_mut().zip(&horiz_rows[a]).zip(&self.weight) {
                if w > 0.0 {
                    *s += (h_ak / w) * u_a;
                }
            }
        }
        self.project_step(&mut step);
        step.iter().all(|v| v.is_finite()).then_some(step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    proptest! {
        /// Orthonormality `G^T W G = I`, idempotence `P^2 = P` and `(P^*)^2 = P^*`, dual
        /// adjointness `g^T (P_gamma v) = (P_gamma^* g)^T v`, orthogonality `G^T W (P v) = 0`,
        /// covector annihilation `G^T (P^* g) = 0`, and Pythagoras
        /// `||v||_W^2 = ||P v||_W^2 + ||(I - P) v||_W^2`.
        #[test]
        fn gauge_connection_bundle_axioms(
            weights in proptest::collection::vec(0.05f64..20.0, 2..=8),
            raw_cols in proptest::collection::vec(
                proptest::collection::vec(-10.0f64..10.0, 8),
                0..=5,
            ),
            v_raw in proptest::collection::vec(-10.0f64..10.0, 8),
            g_raw in proptest::collection::vec(-10.0f64..10.0, 8),
            gamma in 0.0f64..=1.0,
        ) {
            let dim = weights.len();
            let cols: Vec<Vec<f64>> = raw_cols.into_iter().map(|c| c[..dim].to_vec()).collect();
            let v = v_raw[..dim].to_vec();
            let g = g_raw[..dim].to_vec();
            let conn = GaugeConnection::from_weighted(weights, cols);
            prop_assert!(conn.rank() <= dim);

            // 1. G^T W G = I_r.
            for (i, bi) in conn.basis().iter().enumerate() {
                for (j, bj) in conn.basis().iter().enumerate() {
                    let expected = if i == j { 1.0 } else { 0.0 };
                    let got = weighted_dot(bi, bj, &conn.sqrt_weight);
                    prop_assert!((got - expected).abs() < 1e-10, "i={i} j={j} got={got}");
                }
            }

            // 2. Idempotence P^2 = P and (P^*)^2 = P^*.
            let mut pv = v.clone();
            conn.project_step(&mut pv);
            let mut ppv = pv.clone();
            conn.project_step(&mut ppv);
            for (a, b) in pv.iter().zip(&ppv) {
                prop_assert!((a - b).abs() < 1e-10 * (1.0 + a.abs()));
            }

            let mut pg = g.clone();
            conn.project_gradient(&mut pg);
            let mut ppg = pg.clone();
            conn.project_gradient(&mut ppg);
            for (a, b) in pg.iter().zip(&ppg) {
                prop_assert!((a - b).abs() < 1e-10 * (1.0 + a.abs()));
            }

            // 3. Orthogonality G^T W (P v) = 0 and covector annihilation G^T (P^* g) = 0.
            let v_scale = weighted_dot(&v, &v, &conn.sqrt_weight).sqrt() + 1.0;
            let g_scale = dot(&g, &g).sqrt() + 1.0;
            for b in conn.basis() {
                prop_assert!(weighted_dot(b, &pv, &conn.sqrt_weight).abs() < 1e-10 * v_scale);
                prop_assert!(dot(b, &pg).abs() < 1e-10 * g_scale);
            }

            // 4. Exact dual adjointness for arbitrary damping gamma in [0, 1].
            let mut pv_d = v.clone();
            conn.project_step_damped(&mut pv_d, gamma);
            let mut pg_d = g.clone();
            conn.project_gradient_damped(&mut pg_d, gamma);
            let lhs = dot(&g, &pv_d);
            let rhs = dot(&pg_d, &v);
            let scale = lhs.abs().max(rhs.abs()).max(1.0);
            prop_assert!((lhs - rhs).abs() < 1e-10 * scale, "lhs={lhs} rhs={rhs} gamma={gamma}");

            // 5. Pythagorean decomposition under W.
            let norm_v = weighted_dot(&v, &v, &conn.sqrt_weight);
            let norm_h = weighted_dot(&pv, &pv, &conn.sqrt_weight);
            let norm_vert = conn.vertical_step_norm_sq(&v);
            prop_assert!(
                (norm_v - (norm_h + norm_vert)).abs() < 1e-9 * (1.0 + norm_v),
                "norm_v={norm_v} norm_h={norm_h} norm_vert={norm_vert}"
            );
        }
    }

    #[test]
    fn handles_degenerate_weights_rank_deficiency_extreme_scales_and_short_slices() {
        let conn = GaugeConnection::from_weighted(
            vec![1.0, 0.0, -5.0, f64::NAN, 4.0],
            vec![
                vec![1.0, 99.0, 99.0, 99.0, 0.0],
                vec![2.0, 0.0, 0.0, 0.0, 0.0], // collinear under W -> dropped
                vec![0.0, 1.0, 1.0, 1.0, 0.0], // zero W-norm -> dropped
                vec![1.0, 2.0],                // wrong len -> dropped
                vec![f64::INFINITY, 0.0, 0.0, 0.0, 1.0], // non-finite -> dropped
            ],
        );
        assert_eq!(conn.dim(), 5);
        assert_eq!(conn.rank(), 1);
        assert_eq!(conn.weight(), &[1.0, 0.0, 0.0, 0.0, 4.0]);

        // Zero-weight coordinate with huge / NaN value must not poison positive-weight coords.
        let zero_w = GaugeConnection::from_weighted(vec![1.0, 0.0], vec![vec![1.0, 1e200]]);
        assert_eq!(zero_w.rank(), 1);
        let mut poison = [3.0, f64::NAN];
        zero_w.project_step(&mut poison);
        assert!(poison[0].abs() < 1e-12);
        assert!((zero_w.vertical_step_norm_sq(&[3.0, f64::NAN]) - 9.0).abs() < 1e-12);

        // Extreme generator scales and extreme/subnormal weights must not overflow or underflow.
        assert_eq!(GaugeConnection::euclidean(1, vec![vec![1e160]]).rank(), 1);
        assert_eq!(GaugeConnection::euclidean(1, vec![vec![1e-160]]).rank(), 1);

        let sub = GaugeConnection::from_weighted(
            vec![1e-320, 1e-320],
            vec![vec![1e11, 0.0], vec![1e150, 1e150]],
        );
        assert_eq!(sub.rank(), 2);
        let mut s_sub = [1e150, 1e150];
        sub.project_step(&mut s_sub);
        assert!(s_sub[0].is_finite() && s_sub[0].abs() <= 1e136);
        assert!(s_sub[1].is_finite() && s_sub[1].abs() <= 1e136);

        let hi_w = GaugeConnection::from_weighted(vec![1e200], vec![vec![1.0]]);
        let mut g_hi = [1e250];
        hi_w.project_gradient(&mut g_hi);
        assert!(g_hi[0].is_finite() && g_hi[0].abs() <= 1e236);

        let lo_w = GaugeConnection::from_weighted(vec![1e-200], vec![vec![1.0]]);
        let mut g_lo = [1e-230];
        lo_w.project_gradient(&mut g_lo);
        assert!(g_lo[0].abs() <= 1e-244);

        let mut short = [1.0, 2.0, 3.0];
        conn.project_step(&mut short);
        conn.project_gradient(&mut short);
        assert_eq!(short, [1.0, 2.0, 3.0]);
        assert_eq!(conn.vertical_step_norm_sq(&short), 0.0);

        let mut v = [3.0, 0.0, 0.0, 0.0, 1.0, 42.0];
        conn.project_step_damped(&mut v, f64::NAN);
        assert_eq!(v, [3.0, 0.0, 0.0, 0.0, 1.0, 42.0]);
        conn.project_step(&mut v);
        assert!(v[0].abs() < 1e-12);
        assert!((v[4] - 1.0).abs() < 1e-12);
        assert_eq!(v[5], 42.0); // trailing elements beyond dim untouched
    }

    proptest! {
        /// Horizontal bidirectional lens laws:
        /// 1. GetPut: delta_y = 0 => delta_theta = 0.
        /// 2. Horizontality: G^T W delta_theta = 0 (zero gauge drift).
        /// 3. PutGet (exact for realizable horizontal edits when damping = 0): J delta_theta = delta_y.
        /// 4. Least-change optimality: ||delta_theta||_W^2 <= ||v_horiz||_W^2 for any feasible
        ///    horizontal edit v_horiz producing the same delta_y.
        #[test]
        fn least_change_putback_satisfies_horizontal_lens_axioms(
            weights in proptest::collection::vec(0.2f64..10.0, 3..=7),
            raw_cols in proptest::collection::vec(
                proptest::collection::vec(-5.0f64..5.0, 7),
                0..=2,
            ),
            raw_jac in proptest::collection::vec(
                proptest::collection::vec(-5.0f64..5.0, 7),
                1..=4,
            ),
            v_raw in proptest::collection::vec(-5.0f64..5.0, 7),
        ) {
            let dim = weights.len();
            let cols: Vec<Vec<f64>> = raw_cols.into_iter().map(|c| c[..dim].to_vec()).collect();
            let jac: Vec<Vec<f64>> = raw_jac.into_iter().map(|r| r[..dim].to_vec()).collect();
            let conn = GaugeConnection::from_weighted(weights, cols);

            // 1. GetPut: zero output edit yields zero parameter edit.
            let zeros = vec![0.0; jac.len()];
            let zero_step = conn.least_change_putback(&jac, &zeros, 0.0).expect("valid");
            for &s in &zero_step {
                prop_assert!(s.abs() < 1e-12);
            }

            // Construct a realizable horizontal edit delta_y = J (P v).
            let mut v_horiz = v_raw[..dim].to_vec();
            conn.project_step(&mut v_horiz);
            let delta_y: Vec<f64> = jac.iter().map(|row| dot(row, &v_horiz)).collect();

            let step = conn.least_change_putback(&jac, &delta_y, 0.0).expect("solvable");

            // 2. Horizontality: G^T W step = 0.
            let step_scale = weighted_dot(&step, &step, &conn.sqrt_weight).sqrt() + 1.0;
            for b in conn.basis() {
                prop_assert!(
                    weighted_dot(b, &step, &conn.sqrt_weight).abs() < 1e-9 * step_scale,
                    "vertical leak"
                );
            }

            // 3. PutGet: J step = delta_y (since delta_y is in range(J P)).
            let y_scale = delta_y.iter().map(|x| x * x).sum::<f64>().sqrt() + 1.0;
            for (row, &dy) in jac.iter().zip(&delta_y) {
                let got = dot(row, &step);
                prop_assert!(
                    (got - dy).abs() < 1e-7 * y_scale,
                    "PutGet mismatch: got={got} dy={dy}"
                );
            }

            // 4. Least-change optimality under W: ||step||_W^2 <= ||v_horiz||_W^2.
            let step_norm_sq = weighted_dot(&step, &step, &conn.sqrt_weight);
            let v_norm_sq = weighted_dot(&v_horiz, &v_horiz, &conn.sqrt_weight);
            prop_assert!(
                step_norm_sq <= v_norm_sq + 1e-7 * (1.0 + v_norm_sq),
                "step_norm_sq={step_norm_sq} > v_norm_sq={v_norm_sq}"
            );
        }
    }
}
