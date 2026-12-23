//! Decoupled Compressed Sparse Row (CSR) Discrete Exterior Calculus (DEC) cotangent-Laplacian
//! operator and lumped Meyer mixed Voronoi dual-area mass matrix on embedded 3D triangle meshes.
//!
//! Stores **both** dual-purpose discrete operators over one shared undirected CSR sparsity pattern
//! with bit-exact symmetry (`w_ij == w_ji`):
//!
//! 1. **Exact signed cotangent Laplacian** `L_signed` (`w_ij = 0.5 * sum_{T ∋ (i,j)} cot θ_T`,
//!    reducing to `0.5 * (cot α_ij + cot β_ij)` on interior manifold edges; non-manifold edges and
//!    duplicate or oppositely-wound triangles accumulate all incident contributions):
//!    preserves linear-function reproduction and yields the exact discrete mean-curvature normal
//!    $$\mathbf{K}_i = \frac{1}{2 M_i} (L_{\mathrm{signed}} X)_i = H_i \mathbf{n}_{\mathrm{out}, i}$$
//!    (Desbrun et al. 1999; Meyer et al. 2003; Crane 2013).
//! 2. **Clamped-positive SPD-regularized Laplacian** `L_+` (`w_ij^+ = max(w_ij, 0) + ε_reg`):
//!    forms a symmetric positive semi-definite M-matrix (strictly diagonally dominant when paired
//!    with mass `M + Δt L_+`) that guarantees the discrete maximum principle for implicit heat
//!    diffusion and strict positive semi-definiteness for the bi-Laplacian bending operator
//!    $Q = L_+ M^{-1} L_+$.
//!
//! Sign convention: PSD stiffness sign $(L f)_i = \sum_{j \in N(i)} w_{ij} (f_i - f_j)$,
//! evaluated directly in difference form so constant fields lie in $\ker(L)$ identically with
//! zero floating-point cancellation. Isolated vertices (`M_i == 0`) have empty rows and evaluate
//! to `0.0` under `apply_*`.

mod complex;
mod hodge;
pub use complex::{CellComplex, CochainField, CochainGrade, CsrMatrix, HodgeStar};

use std::fmt;
use std::ops::Range;

use crate::bvh::try_unit3;

/// Default non-negative SPD edge regularization added to [`CotangentOperator::positive_weights`].
pub const DEFAULT_POSITIVE_EPS_REG: f64 = 1e-4;

/// Configuration for building a [`CotangentOperator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CotangentConfig {
    /// Non-negative regularization added to every off-diagonal clamped-positive edge weight
    /// `w_ij^+ = max(w_ij, 0) + positive_eps_reg` (default `1e-4`). Set to `0.0` for pure
    /// intrinsic clamped cotangent weights.
    pub positive_eps_reg: f64,
    /// Optional symmetric clamp `[-c, +c]` applied to each triangle corner's raw half-cotangent
    /// contribution before edge summation (default `None` for exact discrete geometry).
    pub signed_half_cot_clamp: Option<f64>,
}

impl Default for CotangentConfig {
    fn default() -> Self {
        Self {
            positive_eps_reg: DEFAULT_POSITIVE_EPS_REG,
            signed_half_cot_clamp: None,
        }
    }
}

/// Errors returned when constructing or applying a [`CotangentOperator`].
#[derive(Clone, Debug, PartialEq)]
pub enum DecError {
    /// A vertex position contained `NaN` or `±inf`.
    NonFiniteVertex { index: usize },
    /// A triangle referenced a vertex index `>= positions.len()`.
    TriangleIndexOutOfBounds {
        triangle: usize,
        vertex: u32,
        vertex_count: usize,
    },
    /// `positive_eps_reg` was non-finite or negative.
    InvalidRegularization { value: f64 },
    /// `signed_half_cot_clamp` was non-finite or `<= 0`.
    InvalidCotClamp { value: f64 },
    /// Input or output slice length did not match the mesh vertex count.
    DimensionMismatch {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Mesh area, inverse mass, assembled edge/diagonal weight, or CSR index count overflowed.
    AreaOverflow,
    /// Solver parameter (`dt`, `tol`, or input field) was invalid or non-finite.
    InvalidSolverInput { reason: &'static str },
}

impl fmt::Display for DecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteVertex { index } => {
                write!(f, "vertex {index} contains non-finite coordinates")
            }
            Self::TriangleIndexOutOfBounds {
                triangle,
                vertex,
                vertex_count,
            } => write!(
                f,
                "triangle {triangle} index {vertex} out of bounds for {vertex_count} vertices"
            ),
            Self::InvalidRegularization { value } => {
                write!(
                    f,
                    "positive_eps_reg ({value}) must be finite and non-negative"
                )
            }
            Self::InvalidCotClamp { value } => {
                write!(
                    f,
                    "signed_half_cot_clamp ({value}) must be finite and positive"
                )
            }
            Self::DimensionMismatch {
                what,
                expected,
                actual,
            } => write!(f, "{what} length {actual} != vertex count {expected}"),
            Self::AreaOverflow => {
                write!(
                    f,
                    "mesh area, inverse mass, edge weight, or CSR index count overflowed"
                )
            }
            Self::InvalidSolverInput { reason } => write!(f, "invalid DEC solver input: {reason}"),
        }
    }
}

impl std::error::Error for DecError {}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Symmetric minimum-corner `sin θ` threshold for accepting a triangle into the CSR operator.
const MIN_SIN_THETA: f64 = 1e-12;

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    if a[0].is_nan() || a[1].is_nan() || a[2].is_nan() {
        return f64::NAN;
    }
    let s = a[0].abs().max(a[1].abs()).max(a[2].abs());
    if s == 0.0 || !s.is_finite() {
        return s;
    }
    let (x, y, z) = (a[0] / s, a[1] / s, a[2] / s);
    s * (x * x + y * y + z * z).sqrt()
}

/// Overflow-safe triangle edge vectors `(p1 - p0, p2 - p0, p2 - p1)` with common scale factor
/// `extra` (`1.0` normally, `4.0` when coordinates lie near `±f64::MAX`).
#[inline]
fn triangle_edges_safe(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
) -> ([f64; 3], [f64; 3], [f64; 3], f64) {
    let e01 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e02 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let e12 = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    if e01.iter().all(|v| v.is_finite())
        && e02.iter().all(|v| v.is_finite())
        && e12.iter().all(|v| v.is_finite())
    {
        return (e01, e02, e12, 1.0);
    }
    let q = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|k| a[k] * 0.25 - b[k] * 0.25);
    (q(p1, p0), q(p2, p0), q(p2, p1), 4.0)
}

/// Scale-invariant half-cotangent `0.5 * dot / cross_len` reusing the triangle's shortest-edge
/// cross-product magnitude.
#[inline]
fn half_cot_from_dot_cross(dot: f64, cross_len: f64, clamp: Option<f64>) -> f64 {
    let raw = 0.5 * (dot / cross_len);
    if !raw.is_finite() {
        return clamp.map_or(0.0, |c| c.copysign(dot));
    }
    match clamp {
        Some(c) => raw.clamp(-c, c),
        None => raw,
    }
}

/// Decoupled CSR discrete cotangent Laplacian (`L_signed` and `L_+`) and lumped mixed Voronoi
/// area mass matrix `M` on an embedded 3D triangle mesh.
///
/// The CSR arrays store **strictly off-diagonal** undirected edges with `col_idx` sorted strictly
/// ascending within each row `row_ptr[i]..row_ptr[i + 1]`. Both `signed_weights` and
/// `positive_weights` hold positive-sense edge weights `w_ij` (`(L f)_i = sum w_ij (f_i - f_j)`).
#[derive(Clone, Debug, PartialEq)]
pub struct CotangentOperator {
    vertex_count: usize,
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    signed_weights: Vec<f64>,
    positive_weights: Vec<f64>,
    diag_signed: Vec<f64>,
    diag_positive: Vec<f64>,
    mass: Vec<f64>,
    inv_mass: Vec<f64>,
    scaled_inv_mass: Vec<f64>,
    total_area: f64,
    mean_mass: f64,
    degenerate_triangles: usize,
}

impl CotangentOperator {
    /// Build a [`CotangentOperator`] using [`CotangentConfig::default`].
    pub fn build(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Self, DecError> {
        Self::try_build(positions, triangles, CotangentConfig::default())
    }

    /// Build a [`CotangentOperator`] with explicit [`CotangentConfig`].
    ///
    /// Rejects non-finite vertices, out-of-bounds triangle indices, invalid config scalars, and
    /// meshes whose area or inverse mass overflows finite `f64`. Degenerate (repeated-index or
    /// collinear zero-area) triangles are counted in [`Self::degenerate_triangles`] and skipped.
    pub fn try_build(
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
        config: CotangentConfig,
    ) -> Result<Self, DecError> {
        if !(config.positive_eps_reg.is_finite() && config.positive_eps_reg >= 0.0) {
            return Err(DecError::InvalidRegularization {
                value: config.positive_eps_reg,
            });
        }
        if let Some(c) = config.signed_half_cot_clamp
            && !(c.is_finite() && c > 0.0)
        {
            return Err(DecError::InvalidCotClamp { value: c });
        }

        let n = positions.len();
        for (vi, p) in positions.iter().enumerate() {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(DecError::NonFiniteVertex { index: vi });
            }
        }
        for (ti, &[i0, i1, i2]) in triangles.iter().enumerate() {
            for v in [i0, i1, i2] {
                if (v as usize) >= n {
                    return Err(DecError::TriangleIndexOutOfBounds {
                        triangle: ti,
                        vertex: v,
                        vertex_count: n,
                    });
                }
            }
        }

        let mut mass = vec![0.0f64; n];
        let mut raw_edges: Vec<(usize, usize, f64)> =
            Vec::with_capacity(triangles.len().saturating_mul(3));
        let mut degenerate_triangles = 0usize;

        for &[i0, i1, i2] in triangles {
            let (v0, v1, v2) = (i0 as usize, i1 as usize, i2 as usize);
            if v0 == v1 || v1 == v2 || v2 == v0 {
                degenerate_triangles += 1;
                continue;
            }
            let (e01, e02, e12, extra) =
                triangle_edges_safe(positions[v0], positions[v1], positions[v2]);
            let se = e01
                .iter()
                .chain(e02.iter())
                .chain(e12.iter())
                .fold(0.0f64, |acc, v| acc.max(v.abs()));
            if !(se > 0.0 && se.is_finite()) {
                degenerate_triangles += 1;
                continue;
            }
            let e01s = [e01[0] / se, e01[1] / se, e01[2] / se];
            let e02s = [e02[0] / se, e02[1] / se, e02[2] / se];
            let e12s = [e12[0] / se, e12[1] / se, e12[2] / se];

            let n01 = norm3(e01s);
            let n02 = norm3(e02s);
            let n12 = norm3(e12s);
            let p01_02 = n01 * n02;
            let p01_12 = n01 * n12;
            let p02_12 = n02 * n12;
            // Compute `||e_a x e_b||` from the two shortest edges (minimum norm product)
            // to avoid catastrophic cancellation on sharp needles.
            let c_len = if p01_02 <= p01_12 && p01_02 <= p02_12 {
                norm3(cross3(e01s, e02s))
            } else if p01_12 <= p02_12 {
                norm3(cross3(e01s, e12s))
            } else {
                norm3(cross3(e02s, e12s))
            };
            let max_pair = p01_02.max(p01_12).max(p02_12);
            if !(c_len.is_finite() && max_pair.is_finite() && c_len > MIN_SIN_THETA * max_pair) {
                degenerate_triangles += 1;
                continue;
            }

            let half_c = 0.5 * c_len;
            let tri_area = (((half_c * se) * se) * extra) * extra;
            if !tri_area.is_finite() {
                return Err(DecError::AreaOverflow);
            }
            if tri_area <= 0.0 {
                degenerate_triangles += 1;
                continue;
            }

            // Meyer et al. (2003) mixed Voronoi dual-cell area:
            // - Obtuse corner gets 1/2 of the triangle area, the other two get 1/4 each.
            // - Non-obtuse triangles partition via the exact circumcentric Voronoi ratio
            //   `f_0 = |e01|^2 d_2 + |e02|^2 d_1` (cancelling `1 / (8 |e01 x e02|)` so there is
            //   no cotangent overflow and `a_0 + a_1 + a_2 == tri_area` with every share in [1/4, 1/2]).
            let neg = |a: [f64; 3]| [-a[0], -a[1], -a[2]];
            let d0 = dot3(e01s, e02s);
            let d1 = dot3(e12s, neg(e01s));
            let d2 = dot3(neg(e02s), neg(e12s));
            let [frac0, frac1, frac2] = if d0 < 0.0 {
                [0.5, 0.25, 0.25]
            } else if d1 < 0.0 {
                [0.25, 0.5, 0.25]
            } else if d2 < 0.0 {
                [0.25, 0.25, 0.5]
            } else {
                let l01_sq = dot3(e01s, e01s);
                let l02_sq = dot3(e02s, e02s);
                let l12_sq = dot3(e12s, e12s);
                let f0 = l01_sq * d2 + l02_sq * d1;
                let f1 = l01_sq * d2 + l12_sq * d0;
                let f2 = l02_sq * d1 + l12_sq * d0;
                let sum_f = f0 + f1 + f2;
                if sum_f > 0.0 && sum_f.is_finite() {
                    let inv_sum = 1.0 / sum_f;
                    [f0 * inv_sum, f1 * inv_sum, f2 * inv_sum]
                } else {
                    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
                }
            };
            let [a0, a1, a2] = [tri_area * frac0, tri_area * frac1, tri_area * frac2];
            if !(a0 > 0.0 && a1 > 0.0 && a2 > 0.0) {
                degenerate_triangles += 1;
                continue;
            }
            mass[v0] += a0;
            mass[v1] += a1;
            mass[v2] += a2;

            // Reuse shortest-edge `c_len` across all three corners so sharp needles keep full precision.
            let w01 = half_cot_from_dot_cross(d2, c_len, config.signed_half_cot_clamp);
            let w12 = half_cot_from_dot_cross(d0, c_len, config.signed_half_cot_clamp);
            let w20 = half_cot_from_dot_cross(d1, c_len, config.signed_half_cot_clamp);

            let push_edge = |buf: &mut Vec<(usize, usize, f64)>, a: usize, b: usize, w: f64| {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                buf.push((lo, hi, w));
            };
            push_edge(&mut raw_edges, v0, v1, w01);
            push_edge(&mut raw_edges, v1, v2, w12);
            push_edge(&mut raw_edges, v2, v0, w20);
        }

        // Stable sort by canonical undirected edge `(lo, hi)` so duplicate summation order is
        // deterministic and scattering to `(lo, hi)` and `(hi, lo)` yields bit-exact symmetry AND
        // strictly ascending `col_idx` within every row without a second sort pass.
        raw_edges.sort_by_key(|&(lo, hi, _)| (lo, hi));

        let mut merged: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(raw_edges.len());
        for (lo, hi, w) in raw_edges {
            if let Some(last) = merged.last_mut()
                && last.0 == lo
                && last.1 == hi
            {
                last.2 += w;
            } else {
                merged.push((lo, hi, w, 0.0));
            }
        }
        let mut degree = vec![0usize; n];
        for item in &mut merged {
            if !item.2.is_finite() {
                return Err(DecError::AreaOverflow);
            }
            let w_pos = item.2.max(0.0) + config.positive_eps_reg;
            if !w_pos.is_finite() {
                return Err(DecError::AreaOverflow);
            }
            item.3 = w_pos;
            degree[item.0] += 1;
            degree[item.1] += 1;
        }

        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut acc = 0usize;
        row_ptr.push(0);
        for &d in &degree {
            acc = acc.checked_add(d).ok_or(DecError::AreaOverflow)?;
            row_ptr.push(acc);
        }

        let mut col_idx = vec![0usize; acc];
        let mut signed_weights = vec![0.0f64; acc];
        let mut positive_weights = vec![0.0f64; acc];
        let mut diag_signed = vec![0.0f64; n];
        let mut diag_positive = vec![0.0f64; n];
        let mut cursor = row_ptr[..n].to_vec();

        // Because `merged` is strictly sorted by `(lo, hi)` with `lo < hi`, iterating in order
        // visits every `(lo < k, k)` strictly before every `(k, hi > k)` in ascending partner
        // order, producing sorted duplicate-free rows and bit-exact `w_ij == w_ji` in one pass.
        for &(lo, hi, ws, wp) in &merged {
            let p_lo = cursor[lo];
            col_idx[p_lo] = hi;
            signed_weights[p_lo] = ws;
            positive_weights[p_lo] = wp;
            cursor[lo] = p_lo + 1;
            diag_signed[lo] += ws;
            diag_positive[lo] += wp;

            let p_hi = cursor[hi];
            col_idx[p_hi] = lo;
            signed_weights[p_hi] = ws;
            positive_weights[p_hi] = wp;
            cursor[hi] = p_hi + 1;
            diag_signed[hi] += ws;
            diag_positive[hi] += wp;
        }

        if !diag_signed.iter().all(|v| v.is_finite())
            || !diag_positive.iter().all(|v| v.is_finite())
        {
            return Err(DecError::AreaOverflow);
        }

        // Neumaier compensated summation preserves small triangles on mixed-scale meshes.
        let mut total_area = 0.0f64;
        let mut area_comp = 0.0f64;
        let mut pos_cnt = 0usize;
        for &m in &mass {
            if !m.is_finite() {
                return Err(DecError::AreaOverflow);
            }
            if m > 0.0 {
                let t = total_area + m;
                if total_area.abs() >= m.abs() {
                    area_comp += (total_area - t) + m;
                } else {
                    area_comp += (m - t) + total_area;
                }
                total_area = t;
                pos_cnt += 1;
            }
        }
        total_area += area_comp;
        if !total_area.is_finite() {
            return Err(DecError::AreaOverflow);
        }
        let mean_mass = if pos_cnt > 0 {
            total_area / pos_cnt as f64
        } else {
            0.0
        };
        let scale_cut = mean_mass * 1e-12;

        let mut inv_mass = vec![0.0f64; n];
        let mut scaled_inv_mass = vec![0.0f64; n];
        for i in 0..n {
            let m = mass[i];
            if m > 0.0 {
                let im = 1.0 / m;
                if !im.is_finite() {
                    return Err(DecError::AreaOverflow);
                }
                inv_mass[i] = im;
                let sim = if m <= scale_cut {
                    1e12
                } else {
                    (mean_mass / m).min(1e12)
                };
                if !sim.is_finite() {
                    return Err(DecError::AreaOverflow);
                }
                scaled_inv_mass[i] = sim;
            }
        }

        Ok(Self {
            vertex_count: n,
            row_ptr,
            col_idx,
            signed_weights,
            positive_weights,
            diag_signed,
            diag_positive,
            mass,
            inv_mass,
            scaled_inv_mass,
            total_area,
            mean_mass,
            degenerate_triangles,
        })
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    /// Number of stored strictly off-diagonal CSR entries (`2 * |E|` for non-degenerate edges).
    #[inline]
    pub fn nnz_offdiag(&self) -> usize {
        self.col_idx.len()
    }

    #[inline]
    pub fn row_ptr(&self) -> &[usize] {
        &self.row_ptr
    }

    #[inline]
    pub fn col_idx(&self) -> &[usize] {
        &self.col_idx
    }

    /// Positive-sense exact signed off-diagonal cotangent weights `w_ij = 0.5 * (cot α + cot β)`.
    #[inline]
    pub fn signed_weights(&self) -> &[f64] {
        &self.signed_weights
    }

    /// Positive-sense clamped regularized off-diagonal weights `w_ij^+ = max(w_ij, 0) + ε_reg`.
    #[inline]
    pub fn positive_weights(&self) -> &[f64] {
        &self.positive_weights
    }

    #[inline]
    pub fn diag_signed(&self) -> &[f64] {
        &self.diag_signed
    }

    #[inline]
    pub fn diag_positive(&self) -> &[f64] {
        &self.diag_positive
    }

    /// Lumped Meyer et al. (2003) mixed Voronoi dual-cell area mass `M_i` (`sum_i M_i == total_area`,
    /// `0.0` on isolated vertices).
    #[inline]
    pub fn mass(&self) -> &[f64] {
        &self.mass
    }

    /// Inverse area mass `1 / M_i` (`0.0` on isolated vertices).
    #[inline]
    pub fn inv_mass(&self) -> &[f64] {
        &self.inv_mass
    }

    /// Scale-invariant normalized inverse mass `mean_mass / max(M_i, 1e-12 * mean_mass)`
    /// (`0.0` on isolated vertices).
    #[inline]
    pub fn scaled_inv_mass(&self) -> &[f64] {
        &self.scaled_inv_mass
    }

    #[inline]
    pub fn total_area(&self) -> f64 {
        self.total_area
    }

    #[inline]
    pub fn mean_mass(&self) -> f64 {
        self.mean_mass
    }

    #[inline]
    pub fn degenerate_triangles(&self) -> usize {
        self.degenerate_triangles
    }

    /// Index range into `col_idx` / `signed_weights` / `positive_weights` for vertex `v`
    /// (empty if `v >= vertex_count`).
    #[inline]
    pub fn row_range(&self, v: usize) -> Range<usize> {
        if v < self.vertex_count {
            self.row_ptr[v]..self.row_ptr[v + 1]
        } else {
            0..0
        }
    }

    #[inline]
    fn check_len(&self, what: &'static str, len: usize) -> Result<(), DecError> {
        if len != self.vertex_count {
            Err(DecError::DimensionMismatch {
                what,
                expected: self.vertex_count,
                actual: len,
            })
        } else {
            Ok(())
        }
    }

    #[inline]
    fn apply_weights(&self, weights: &[f64], f: &[f64], out: &mut [f64]) -> Result<(), DecError> {
        self.check_len("input field", f.len())?;
        self.check_len("output field", out.len())?;
        for i in 0..self.vertex_count {
            let fi = f[i];
            let mut sum = 0.0f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                sum += weights[k] * (fi - f[self.col_idx[k]]);
            }
            out[i] = sum;
        }
        Ok(())
    }

    /// Compute `out = L_signed * f` with `(L_signed f)_i = sum_{j ∈ N(i)} w_ij (f_i - f_j)`.
    pub fn apply_signed(&self, f: &[f64], out: &mut [f64]) -> Result<(), DecError> {
        self.apply_weights(&self.signed_weights, f, out)
    }

    /// Compute `out = L_+ * f` with `(L_+ f)_i = sum_{j ∈ N(i)} w_ij^+ (f_i - f_j)`.
    pub fn apply_positive(&self, f: &[f64], out: &mut [f64]) -> Result<(), DecError> {
        self.apply_weights(&self.positive_weights, f, out)
    }

    #[inline]
    fn dirichlet_energy(&self, weights: &[f64], f: &[f64]) -> Result<f64, DecError> {
        self.check_len("input field", f.len())?;
        let mut sum = 0.0f64;
        for i in 0..self.vertex_count {
            let fi = f[i];
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col_idx[k];
                if j > i {
                    let d = fi - f[j];
                    sum += weights[k] * d * d;
                }
            }
        }
        Ok(0.5 * sum)
    }

    /// Exact discrete Dirichlet energy `0.5 * f^T L_signed f = 0.5 * sum_{i < j} w_ij (f_i - f_j)^2`.
    pub fn dirichlet_energy_signed(&self, f: &[f64]) -> Result<f64, DecError> {
        self.dirichlet_energy(&self.signed_weights, f)
    }

    /// Clamped-positive SPD Dirichlet energy `0.5 * f^T L_+ f = 0.5 * sum_{i < j} w_ij^+ (f_i - f_j)^2 >= 0`.
    pub fn dirichlet_energy_positive(&self, f: &[f64]) -> Result<f64, DecError> {
        self.dirichlet_energy(&self.positive_weights, f)
    }

    /// Apply exact signed cotangent Laplacian to a 3D vector field `x`.
    pub fn apply_signed_vec3(&self, x: &[[f64; 3]], out: &mut [[f64; 3]]) -> Result<(), DecError> {
        self.check_len("input vec3 field", x.len())?;
        self.check_len("output vec3 field", out.len())?;
        for i in 0..self.vertex_count {
            let xi = x[i];
            let mut sum = [0.0f64; 3];
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                let xj = x[self.col_idx[k]];
                let w = self.signed_weights[k];
                sum[0] += w * (xi[0] - xj[0]);
                sum[1] += w * (xi[1] - xj[1]);
                sum[2] += w * (xi[2] - xj[2]);
            }
            out[i] = sum;
        }
        Ok(())
    }

    /// Discrete mean-curvature normal vectors $\mathbf{K}_i = \frac{1}{2 M_i} (L_{\mathrm{signed}} X)_i$.
    ///
    /// Points along the **outward** normal on convex closed surfaces (e.g., on a sphere of radius
    /// $R$, `||K_i|| ≈ 1 / R` and `K_i · n_out ≈ +1 / R`). Isolated vertices return `[0, 0, 0]`.
    pub fn mean_curvature_normals(
        &self,
        positions: &[[f64; 3]],
    ) -> Result<Vec<[f64; 3]>, DecError> {
        let mut out = vec![[0.0f64; 3]; self.vertex_count];
        self.apply_signed_vec3(positions, &mut out)?;
        for (i, v) in out.iter_mut().enumerate() {
            let s = 0.5 * self.inv_mass[i];
            v[0] *= s;
            v[1] *= s;
            v[2] *= s;
        }
        Ok(out)
    }

    /// Unsigned mean-curvature magnitudes `|H_i| = ||K_i||` (`0.0` on flat planes and isolated vertices).
    pub fn mean_curvature_magnitudes(&self, positions: &[[f64; 3]]) -> Result<Vec<f64>, DecError> {
        let kn = self.mean_curvature_normals(positions)?;
        Ok(kn.into_iter().map(norm3).collect())
    }

    /// Signed scalar mean curvature `H_i = K_i · n_hat_i` against caller-provided outward vertex
    /// normals (`+1 / R` on convex spheres, `-1 / R` in concave cavities, `0.0` on degenerate
    /// normals or isolated vertices).
    pub fn signed_mean_curvature(
        &self,
        positions: &[[f64; 3]],
        outward_normals: &[[f64; 3]],
    ) -> Result<Vec<f64>, DecError> {
        self.check_len("outward_normals", outward_normals.len())?;
        let kn = self.mean_curvature_normals(positions)?;
        Ok(kn
            .into_iter()
            .zip(outward_normals)
            .map(|(k, &n)| try_unit3(n).map_or(0.0, |nh| dot3(k, nh)))
            .collect())
    }

    /// Unscaled bi-Laplacian bending energy `0.5 * f^T (L_+ M^{-1} L_+) f` (scales as `α^{-2}`
    /// under uniform spatial scaling `X -> α X`).
    pub fn energy_bilaplacian_raw(&self, f: &[f64]) -> Result<f64, DecError> {
        self.check_len("input field", f.len())?;
        let mut e = 0.0f64;
        for i in 0..self.vertex_count {
            let fi = f[i];
            let mut lf = 0.0f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                lf += self.positive_weights[k] * (fi - f[self.col_idx[k]]);
            }
            e += 0.5 * lf * (lf * self.inv_mass[i]);
        }
        Ok(e)
    }

    /// Scale-invariant bi-Laplacian bending energy `0.5 * f^T (L_+ M_scaled^{-1} L_+) f`
    /// (strictly invariant under uniform spatial scaling `X -> α X`).
    pub fn energy_bilaplacian_scaled(&self, f: &[f64]) -> Result<f64, DecError> {
        self.check_len("input field", f.len())?;
        let mut e = 0.0f64;
        for i in 0..self.vertex_count {
            let fi = f[i];
            let mut lf = 0.0f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                lf += self.positive_weights[k] * (fi - f[self.col_idx[k]]);
            }
            e += 0.5 * lf * (lf * self.scaled_inv_mass[i]);
        }
        Ok(e)
    }

    /// Exact gradient `out = (L_+ M_scaled^{-1} L_+) f` of [`Self::energy_bilaplacian_scaled`],
    /// reusing caller-owned `scratch` (`len == vertex_count`).
    pub fn apply_bilaplacian_scaled(
        &self,
        f: &[f64],
        scratch: &mut [f64],
        out: &mut [f64],
    ) -> Result<(), DecError> {
        self.check_len("input field", f.len())?;
        self.check_len("scratch buffer", scratch.len())?;
        self.check_len("output field", out.len())?;
        for i in 0..self.vertex_count {
            let fi = f[i];
            let mut lf = 0.0f64;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                lf += self.positive_weights[k] * (fi - f[self.col_idx[k]]);
            }
            scratch[i] = lf * self.scaled_inv_mass[i];
        }
        self.apply_weights(&self.positive_weights, scratch, out)
    }

    /// Exact diagonal `Q_ii = (L_+ M_scaled^{-1} L_+)_ii` for Jacobi preconditioning.
    pub fn diag_bilaplacian_scaled(&self) -> Vec<f64> {
        (0..self.vertex_count)
            .map(|i| {
                let di = self.diag_positive[i];
                let mut q = di * (di * self.scaled_inv_mass[i]);
                for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                    let w = self.positive_weights[k];
                    q += w * (w * self.scaled_inv_mass[self.col_idx[k]]);
                }
                q
            })
            .collect()
    }

    /// Solve one unconditionally stable backward-Euler heat diffusion step
    /// $(M + \Delta t L_+) u = M f$ using homogeneously rescaled displacement
    /// Jacobi-preconditioned Conjugate Gradient.
    ///
    /// Because `L_+` has non-negative off-diagonal weights and `1 ∈ ker(L_+)`, the exact solution:
    /// - preserves total mass integral $\sum_i M_i u_i = \sum_i M_i f_i$,
    /// - satisfies the discrete maximum principle $\min f \le u_i \le \max f$, and
    /// - monotonically reduces `dirichlet_energy_positive(u) <= dirichlet_energy_positive(f)`.
    ///
    /// Isolated vertices (`M_i == 0`) are held fixed at `u[i] = rhs_field[i]`. Returns
    /// `Err(DecError::InvalidSolverInput)` if the system becomes non-finite or `dt * max_diag`
    /// underflows the mass term to zero.
    pub fn solve_heat_step(
        &self,
        rhs_field: &[f64],
        dt: f64,
        max_iters: usize,
        tol: f64,
    ) -> Result<Vec<f64>, DecError> {
        self.check_len("rhs_field", rhs_field.len())?;
        if !(dt.is_finite() && dt >= 0.0) {
            return Err(DecError::InvalidSolverInput {
                reason: "dt must be finite and non-negative",
            });
        }
        if !(tol.is_finite() && tol >= 0.0) {
            return Err(DecError::InvalidSolverInput {
                reason: "tol must be finite and non-negative",
            });
        }
        if !rhs_field.iter().all(|v| v.is_finite()) {
            return Err(DecError::InvalidSolverInput {
                reason: "rhs_field contains non-finite values",
            });
        }
        let n = self.vertex_count;
        let mut u = rhs_field.to_vec();
        if n == 0 || dt == 0.0 || max_iters == 0 {
            return Ok(u);
        }

        // Shift `rhs_field` by active midpoint and scale into `[-1, 1]` so intermediate CG
        // iterates never overflow near `±f64::MAX` or underflow on tiny signals.
        let mut max_m = 0.0f64;
        let mut max_d = 0.0f64;
        let mut f_min = f64::INFINITY;
        let mut f_max = f64::NEG_INFINITY;
        for i in 0..n {
            let m = self.mass[i];
            if m > 0.0 {
                max_m = max_m.max(m);
                max_d = max_d.max(self.diag_positive[i]);
                f_min = f_min.min(rhs_field[i]);
                f_max = f_max.max(rhs_field[i]);
            }
        }
        if !(max_m > 0.0 && max_d > 0.0) || f_min == f_max {
            return Ok(u);
        }
        let f_mid = 0.5 * f_min + 0.5 * f_max;
        let mut s_f = 0.0f64;
        for i in 0..n {
            if self.mass[i] > 0.0 {
                s_f = s_f.max((rhs_field[i] - f_mid).abs());
            }
        }
        if s_f == 0.0 {
            return Ok(u);
        }
        let mut f_hat = vec![0.0f64; n];
        for i in 0..n {
            if self.mass[i] > 0.0 {
                f_hat[i] = (rhs_field[i] - f_mid) / s_f;
            }
        }

        // Dimensionless operator scaling `A_hat = m_coeff * (M / max_m) + l_coeff * (L_+ / max_d)`
        // avoiding overflow in `dt * max_d`.
        let mass_dominant = if dt <= 1.0 {
            max_m >= dt * max_d
        } else {
            max_m / dt >= max_d
        };
        let prod = dt * max_d;
        let (m_coeff, l_coeff) = if mass_dominant {
            let gamma = if prod > 0.0 && prod.is_finite() {
                (prod / max_m).min(1.0)
            } else if dt >= max_d {
                ((dt / max_m) * max_d).min(1.0)
            } else {
                ((max_d / max_m) * dt).min(1.0)
            };
            (1.0, gamma)
        } else {
            let inv_gamma = if prod > 0.0 && prod.is_finite() {
                (max_m / prod).min(1.0)
            } else if dt >= max_d {
                ((max_m / dt) / max_d).min(1.0)
            } else {
                ((max_m / max_d) / dt).min(1.0)
            };
            if !(inv_gamma > 0.0 && inv_gamma.is_finite()) {
                return Err(DecError::InvalidSolverInput {
                    reason: "dt * stiffness exceeds mass floating-point range",
                });
            }
            (inv_gamma, 1.0)
        };
        if l_coeff == 0.0 {
            return Ok(u);
        }

        let mut m_hat = vec![0.0f64; n];
        let mut inv_diag = vec![0.0f64; n];
        let mut b_max = 0.0f64;
        for i in 0..n {
            let m = self.mass[i];
            if m > 0.0 {
                let mh = m_coeff * (m / max_m);
                let dh = l_coeff * (self.diag_positive[i] / max_d);
                if dh == 0.0 {
                    // Active vertex with zero positive-edge coupling stays at `rhs_field[i]`.
                    continue;
                }
                let da = mh + dh;
                if !(da > 0.0 && da.is_finite()) {
                    return Err(DecError::InvalidSolverInput {
                        reason: "scaled system diagonal invalid",
                    });
                }
                m_hat[i] = mh;
                inv_diag[i] = 1.0 / da;
                b_max = b_max.max((mh * f_hat[i]).abs());
            }
        }

        // Solve `A_hat du_hat = r_0 = -l_coeff * (L_+ / max_d) f_hat`, further scaled by `s_r`.
        let mut r = vec![0.0f64; n];
        let mut s_r = 0.0f64;
        for i in 0..n {
            if inv_diag[i] > 0.0 {
                let fi = f_hat[i];
                let mut lf = 0.0f64;
                for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                    let w_hat = self.positive_weights[k] / max_d;
                    lf += w_hat * (fi - f_hat[self.col_idx[k]]);
                }
                let ri = -l_coeff * lf;
                if !ri.is_finite() {
                    return Err(DecError::InvalidSolverInput {
                        reason: "initial residual overflowed",
                    });
                }
                r[i] = ri;
                s_r = s_r.max(ri.abs());
            }
        }
        if s_r == 0.0 {
            return Ok(u);
        }

        let mut r_sq = 0.0f64;
        for ri in &mut r {
            let v = *ri / s_r;
            *ri = v;
            r_sq += v * v;
        }
        let r0_norm = r_sq.sqrt();
        let b_norm = if b_max > 0.0 {
            let mut sum = 0.0f64;
            for i in 0..n {
                if inv_diag[i] > 0.0 {
                    let bi = (m_hat[i] * f_hat[i]) / b_max;
                    sum += bi * bi;
                }
            }
            b_max * sum.sqrt()
        } else {
            0.0
        };
        let target_norm = if b_norm > 0.0 {
            let rel_b = tol * (b_norm / s_r);
            if rel_b.is_finite() {
                rel_b.min(tol * r0_norm)
            } else {
                tol * r0_norm
            }
        } else {
            tol * r0_norm
        };
        if r0_norm <= target_norm {
            return Ok(u);
        }

        let mut y = vec![0.0f64; n];
        let mut z = vec![0.0f64; n];
        let mut p = vec![0.0f64; n];
        let mut ap = vec![0.0f64; n];
        let mut rz = 0.0f64;
        for i in 0..n {
            if inv_diag[i] > 0.0 {
                let zi = inv_diag[i] * r[i];
                z[i] = zi;
                p[i] = zi;
                rz += r[i] * zi;
            }
        }
        if !rz.is_finite() {
            return Err(DecError::InvalidSolverInput {
                reason: "initial preconditioned residual overflowed",
            });
        }

        for _ in 0..max_iters {
            if rz == 0.0 {
                break;
            }
            if !(rz > 0.0 && rz.is_finite()) {
                return Err(DecError::InvalidSolverInput {
                    reason: "CG preconditioned residual became invalid",
                });
            }
            let mut pap = 0.0f64;
            for i in 0..n {
                if inv_diag[i] > 0.0 {
                    let pi = p[i];
                    let mut lp = 0.0f64;
                    for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                        let w_hat = self.positive_weights[k] / max_d;
                        lp += w_hat * (pi - p[self.col_idx[k]]);
                    }
                    let api = m_hat[i] * pi + l_coeff * lp;
                    ap[i] = api;
                    pap += pi * api;
                } else {
                    ap[i] = 0.0;
                }
            }
            if pap == 0.0 {
                break;
            }
            if !(pap > 0.0 && pap.is_finite()) {
                return Err(DecError::InvalidSolverInput {
                    reason: "CG curvature term became invalid",
                });
            }
            let alpha = rz / pap;
            if !alpha.is_finite() {
                return Err(DecError::InvalidSolverInput {
                    reason: "CG step length overflowed",
                });
            }
            let mut r_sq_new = 0.0f64;
            let mut rz_new = 0.0f64;
            for i in 0..n {
                if inv_diag[i] > 0.0 {
                    y[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                    let ri = r[i];
                    r_sq_new += ri * ri;
                    let zi = inv_diag[i] * ri;
                    z[i] = zi;
                    rz_new += ri * zi;
                }
            }
            if !r_sq_new.is_finite() || !rz_new.is_finite() {
                return Err(DecError::InvalidSolverInput {
                    reason: "CG residual overflowed",
                });
            }
            if r_sq_new == 0.0 || r_sq_new.sqrt() <= target_norm {
                break;
            }
            let beta = rz_new / rz;
            if !beta.is_finite() {
                return Err(DecError::InvalidSolverInput {
                    reason: "CG beta overflowed",
                });
            }
            for i in 0..n {
                if inv_diag[i] > 0.0 {
                    p[i] = z[i] + beta * p[i];
                }
            }
            rz = rz_new;
        }

        // In ultra-stiff steps (`m_coeff < 1e-10`), `m_hat * p` loses mantissa precision against
        // `L_hat * p`, allowing Jacobi-CG's nullspace component along `1_C ∈ ker(L_+)` to drift
        // from the mass-weighted mean. Because every exact solution satisfies `1_C^T M (u - f) = 0`
        // per positive-edge connected component `C`, removing the component-wise `M`-mean of `y`
        // preserves `L_+ y` identically while restoring exact mass conservation.
        if !mass_dominant && m_coeff < 1e-10 {
            let mut visited = vec![false; n];
            let mut stack = Vec::new();
            let mut comp = Vec::new();
            for start in 0..n {
                if visited[start] || inv_diag[start] == 0.0 {
                    continue;
                }
                visited[start] = true;
                stack.push(start);
                comp.clear();
                let mut sum_m = 0.0f64;
                let mut sum_my = 0.0f64;
                while let Some(v) = stack.pop() {
                    comp.push(v);
                    let mv = self.mass[v] / max_m;
                    sum_m += mv;
                    sum_my += mv * y[v];
                    for k in self.row_ptr[v]..self.row_ptr[v + 1] {
                        if self.positive_weights[k] > 0.0 {
                            let nb = self.col_idx[k];
                            if !visited[nb] && inv_diag[nb] > 0.0 {
                                visited[nb] = true;
                                stack.push(nb);
                            }
                        }
                    }
                }
                if sum_m > 0.0 && sum_my.is_finite() {
                    let mean_y = sum_my / sum_m;
                    for &v in &comp {
                        y[v] -= mean_y;
                    }
                }
            }
        }

        let sr_sf = s_f * s_r;
        let combined_ok = sr_sf.is_finite() && sr_sf != 0.0;
        for i in 0..n {
            if inv_diag[i] > 0.0 {
                let delta = if combined_ok {
                    sr_sf * y[i]
                } else {
                    (y[i] * s_r) * s_f
                };
                let ui = rhs_field[i] + delta;
                if !ui.is_finite() {
                    return Err(DecError::InvalidSolverInput {
                        reason: "solution overflowed finite f64",
                    });
                }
                u[i] = ui;
            }
        }
        Ok(u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Build a subdivided icosphere of exact radius `radius` centered at `center` (all acute
    /// nearly-equilateral triangles with outward CCW winding).
    fn make_icosphere(
        radius: f64,
        center: [f64; 3],
        subdivs: usize,
    ) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let phi = 0.5 * (1.0 + 5.0f64.sqrt());
        let raw_verts = [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ];
        let unit = |p: [f64; 3]| {
            let l = norm3(p);
            [p[0] / l, p[1] / l, p[2] / l]
        };
        let mut verts: Vec<[f64; 3]> = raw_verts.into_iter().map(unit).collect();
        let mut tris: Vec<[u32; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for _ in 0..subdivs {
            let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
            let mut next = Vec::with_capacity(tris.len() * 4);
            let mut midpoint = |a: u32, b: u32, vs: &mut Vec<[f64; 3]>| -> u32 {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&idx) = mid_cache.get(&key) {
                    return idx;
                }
                let pa = vs[a as usize];
                let pb = vs[b as usize];
                let m = unit([pa[0] + pb[0], pa[1] + pb[1], pa[2] + pb[2]]);
                let idx = vs.len() as u32;
                vs.push(m);
                mid_cache.insert(key, idx);
                idx
            };
            for [a, b, c] in tris {
                let ab = midpoint(a, b, &mut verts);
                let bc = midpoint(b, c, &mut verts);
                let ca = midpoint(c, a, &mut verts);
                next.push([a, ab, ca]);
                next.push([b, bc, ab]);
                next.push([c, ca, bc]);
                next.push([ab, bc, ca]);
            }
            tris = next;
        }
        for v in &mut verts {
            v[0] = center[0] + v[0] * radius;
            v[1] = center[1] + v[1] * radius;
            v[2] = center[2] + v[2] * radius;
        }
        (verts, tris)
    }

    #[test]
    fn icosphere_mean_curvature_matches_inverse_radius_and_sign() {
        for &r in &[0.25, 1.0, 3.7] {
            let center = [1.2, -0.5, 2.0];
            let (pos, tris) = make_icosphere(r, center, 3);
            let op = CotangentOperator::build(&pos, &tris).unwrap();
            assert_eq!(op.degenerate_triangles(), 0);
            // Total area converges close to `4 π r²`.
            let analytic_area = 4.0 * std::f64::consts::PI * r * r;
            assert!(
                (op.total_area() - analytic_area).abs() / analytic_area < 0.01,
                "r={r}: area={} analytic={analytic_area}",
                op.total_area()
            );

            let outward: Vec<[f64; 3]> = pos
                .iter()
                .map(|p| {
                    let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                    let l = norm3(d);
                    [d[0] / l, d[1] / l, d[2] / l]
                })
                .collect();
            let h_signed = op.signed_mean_curvature(&pos, &outward).unwrap();
            let h_mag = op.mean_curvature_magnitudes(&pos).unwrap();
            let expect = 1.0 / r;
            let mean_h = h_signed.iter().sum::<f64>() / h_signed.len() as f64;
            assert!(
                (mean_h - expect).abs() / expect < 0.015,
                "r={r}: mean signed H={mean_h} expected={expect}"
            );
            for (i, (&hs, &hm)) in h_signed.iter().zip(&h_mag).enumerate() {
                assert!(
                    (hs - expect).abs() / expect < 0.05,
                    "r={r} v={i}: signed H={hs} expected={expect}"
                );
                assert!(
                    (hm - hs).abs() < 1e-3 * expect,
                    "r={r} v={i}: curvature normal deviated from outward radial direction"
                );
            }
            // Flipping normals inverts curvature sign (`-1 / r`).
            let inward: Vec<[f64; 3]> = outward.iter().map(|n| [-n[0], -n[1], -n[2]]).collect();
            let h_in = op.signed_mean_curvature(&pos, &inward).unwrap();
            for (&a, &b) in h_signed.iter().zip(&h_in) {
                assert!((a + b).abs() < 1e-12 * expect);
            }
        }
    }

    #[test]
    fn flat_plane_interior_has_zero_mean_curvature_and_preserves_obtuse_negative_cot() {
        // 3×3 sheared planar grid so diagonals face genuinely obtuse angles (`> 120°`, `cot < 0`);
        // interior vertex 4 must still satisfy exact linear reproduction and zero mean curvature!
        let mut pos = Vec::with_capacity(9);
        for y in 0..3 {
            for x in 0..3 {
                let xf = x as f64 + 1.5 * y as f64;
                let yf = 0.25 * y as f64;
                pos.push([xf, yf, 0.0]);
            }
        }
        // Diagonals along the long direction create obtuse opposite angles (`cot < 0`).
        let mut tris = Vec::new();
        for y in 0..2u32 {
            for x in 0..2u32 {
                let i = y * 3 + x;
                tris.push([i, i + 1, i + 4]);
                tris.push([i, i + 4, i + 3]);
            }
        }
        let op = CotangentOperator::build(&pos, &tris).unwrap();
        assert!(
            op.signed_weights().iter().any(|&w| w < 0.0),
            "expected at least one negative exact signed cotangent weight on stretched triangles"
        );
        assert!(
            op.positive_weights()
                .iter()
                .all(|&w| w >= DEFAULT_POSITIVE_EPS_REG),
            "all positive_weights must stay >= eps_reg"
        );
        // Linear reproduction at interior vertex 4: `(L_signed f)_4 == 0` for `f(x,y) = 3x - 7y + 2`.
        let linear_f: Vec<f64> = pos.iter().map(|p| 3.0 * p[0] - 7.0 * p[1] + 2.0).collect();
        let mut lf = vec![0.0; pos.len()];
        op.apply_signed(&linear_f, &mut lf).unwrap();
        assert!(
            lf[4].abs() < 1e-12,
            "interior linear reproduction failed: {}",
            lf[4]
        );
        let kn = op.mean_curvature_normals(&pos).unwrap();
        assert!(
            norm3(kn[4]) < 1e-12,
            "interior flat mean curvature != 0: {:?}",
            kn[4]
        );
    }

    #[test]
    fn heat_step_conserves_mass_obeys_maximum_principle_and_dissipates_energy() {
        let (pos, tris) = make_icosphere(1.5, [0.0; 3], 2);
        let op = CotangentOperator::build(&pos, &tris).unwrap();
        let f: Vec<f64> = pos
            .iter()
            .enumerate()
            .map(|(i, p)| (3.0 * p[0]).sin() + if i % 11 == 0 { 5.0 } else { -1.0 })
            .collect();
        let f_min = f.iter().copied().fold(f64::INFINITY, f64::min);
        let f_max = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass_before: f64 = f.iter().zip(op.mass()).map(|(v, m)| v * m).sum();
        let e_before = op.dirichlet_energy_positive(&f).unwrap();

        let u = op.solve_heat_step(&f, 0.25, 500, 1e-12).unwrap();
        let mass_after: f64 = u.iter().zip(op.mass()).map(|(v, m)| v * m).sum();
        let e_after = op.dirichlet_energy_positive(&u).unwrap();

        assert!(
            (mass_after - mass_before).abs() < 1e-10 * mass_before.abs().max(1.0),
            "mass not conserved: before={mass_before} after={mass_after}"
        );
        for (i, &ui) in u.iter().enumerate() {
            assert!(
                ui >= f_min - 1e-10 && ui <= f_max + 1e-10,
                "maximum principle violated at {i}: {ui} not in [{f_min}, {f_max}]"
            );
        }
        assert!(
            e_after < e_before * 0.5,
            "heat step did not dissipate energy: {e_before} -> {e_after}"
        );

        // Verify residual `(M + dt L_+) u - M f` directly.
        let mut lu = vec![0.0; pos.len()];
        op.apply_positive(&u, &mut lu).unwrap();
        let max_res = (0..pos.len())
            .map(|i| (op.mass()[i] * u[i] + 0.25 * lu[i] - op.mass()[i] * f[i]).abs())
            .fold(0.0f64, f64::max);
        assert!(max_res < 1e-9, "heat residual too large: {max_res}");
    }

    #[test]
    fn rejects_invalid_inputs_and_handles_empty_isolated_and_degenerate_meshes() {
        // Empty mesh is valid.
        let empty = CotangentOperator::build(&[], &[]).unwrap();
        assert_eq!(empty.vertex_count(), 0);
        assert_eq!(empty.nnz_offdiag(), 0);
        assert_eq!(
            empty.solve_heat_step(&[], 0.1, 10, 1e-6).unwrap(),
            Vec::<f64>::new()
        );

        // Non-finite vertex rejected.
        assert_eq!(
            CotangentOperator::build(&[[0.0, f64::NAN, 0.0]], &[]),
            Err(DecError::NonFiniteVertex { index: 0 })
        );
        // Out-of-bounds triangle index rejected.
        assert_eq!(
            CotangentOperator::build(&[[0.0; 3], [1.0, 0.0, 0.0]], &[[0, 1, 2]]),
            Err(DecError::TriangleIndexOutOfBounds {
                triangle: 0,
                vertex: 2,
                vertex_count: 2
            })
        );
        // Invalid config rejected.
        assert!(matches!(
            CotangentOperator::try_build(
                &[],
                &[],
                CotangentConfig {
                    positive_eps_reg: -1e-4,
                    ..Default::default()
                }
            ),
            Err(DecError::InvalidRegularization { .. })
        ));
        assert!(matches!(
            CotangentOperator::try_build(
                &[],
                &[],
                CotangentConfig {
                    signed_half_cot_clamp: Some(0.0),
                    ..Default::default()
                }
            ),
            Err(DecError::InvalidCotClamp { .. })
        ));

        // Collinear + repeated-index triangles skipped cleanly; isolated vertex stays fixed.
        let pos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0], // collinear with 0, 1
            [9.0, 9.0, 9.0], // isolated
        ];
        let tris = vec![[0, 1, 2], [0, 1, 3], [0, 0, 1]];
        let op = CotangentOperator::build(&pos, &tris).unwrap();
        assert_eq!(op.degenerate_triangles(), 2);
        assert_eq!(op.mass()[4], 0.0);
        assert_eq!(op.inv_mass()[4], 0.0);
        assert_eq!(op.mean_curvature_normals(&pos).unwrap()[4], [0.0; 3]);
        let diffused = op
            .solve_heat_step(&[1.0, 2.0, 3.0, 4.0, 7.5], 0.5, 50, 1e-10)
            .unwrap();
        assert_eq!(diffused[4], 7.5);
    }

    proptest::proptest! {
        #[test]
        fn csr_symmetry_constant_kernel_psd_gradient_diag_and_scale_invariance(
            scale_exp in -6.0f64..4.0,
            const_shift in -1e6f64..1e6,
            seed in 0u64..10_000,
        ) {
            let scale = 10f64.powf(scale_exp);
            // Deterministic perturbed random triangulated mesh with 12 vertices and non-uniform edges,
            // including a 3-triangle non-manifold edge `(2, 5)`.
            let mut s = seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut next_f = || -> f64 {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u = (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
                u * 2.0 - 1.0
            };
            let n = 12usize;
            let base_pos: Vec<[f64; 3]> = (0..n).map(|_| [next_f(), next_f(), next_f()]).collect();
            let scaled_pos: Vec<[f64; 3]> = base_pos.iter().map(|p| [p[0] * scale, p[1] * scale, p[2] * scale]).collect();
            let tris: Vec<[u32; 3]> = vec![
                [0, 1, 2], [0, 2, 3], [1, 2, 4], [2, 3, 5], [3, 5, 6],
                [4, 5, 7], [5, 6, 8], [6, 8, 9], [7, 8, 10], [8, 9, 11],
                [0, 4, 7], [1, 4, 9], [2, 5, 7], [2, 5, 8],
            ];
            let f: Vec<f64> = (0..n).map(|_| next_f()).collect();
            let g_vec: Vec<f64> = (0..n).map(|_| next_f()).collect();

            let op = CotangentOperator::build(&base_pos, &tris).unwrap();
            let op_s = CotangentOperator::build(&scaled_pos, &tris).unwrap();

            // 1) Strictly sorted rows, bit-exact symmetry `w_ij == w_ji`, and active-vertex positive mass.
            for i in 0..n {
                let cols = &op.col_idx()[op.row_range(i)];
                if !cols.is_empty() {
                    proptest::prop_assert!(op.mass()[i] > 0.0);
                }
                for win in cols.windows(2) {
                    proptest::prop_assert!(win[0] < win[1]);
                }
                for k in op.row_range(i) {
                    let j = op.col_idx()[k];
                    proptest::prop_assert_ne!(i, j);
                    let rev = op.col_idx()[op.row_range(j)].binary_search(&i).unwrap();
                    let rk = op.row_ptr()[j] + rev;
                    proptest::prop_assert_eq!(op.signed_weights()[k].to_bits(), op.signed_weights()[rk].to_bits());
                    proptest::prop_assert_eq!(op.positive_weights()[k].to_bits(), op.positive_weights()[rk].to_bits());
                }
            }

            // 2) Exact constant kernel `L * c == 0` (even for huge `const_shift`).
            let c_field = vec![const_shift; n];
            let mut lc = vec![1.0; n];
            op.apply_signed(&c_field, &mut lc).unwrap();
            proptest::prop_assert!(lc.iter().all(|&v| v == 0.0));
            op.apply_positive(&c_field, &mut lc).unwrap();
            proptest::prop_assert!(lc.iter().all(|&v| v == 0.0));

            // 3) Self-adjointness `<L f, g> == <f, L g>`, exact `E(f) == 0.5 <f, L f>`, and PSD `E_+(f) >= 0`.
            let (mut lf, mut lg, mut lpf) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            op.apply_signed(&f, &mut lf).unwrap();
            op.apply_signed(&g_vec, &mut lg).unwrap();
            op.apply_positive(&f, &mut lpf).unwrap();
            let lhs: f64 = lf.iter().zip(&g_vec).map(|(a, b)| a * b).sum();
            let rhs: f64 = f.iter().zip(&lg).map(|(a, b)| a * b).sum();
            proptest::prop_assert!((lhs - rhs).abs() <= 1e-10 * (lhs.abs() + rhs.abs() + 1.0));
            let es = op.dirichlet_energy_signed(&f).unwrap();
            let es_ref: f64 = 0.5 * f.iter().zip(&lf).map(|(a, b)| a * b).sum::<f64>();
            proptest::prop_assert!((es - es_ref).abs() <= 1e-10 * (es_ref.abs() + 1.0));
            let ep = op.dirichlet_energy_positive(&f).unwrap();
            let ep_ref: f64 = 0.5 * f.iter().zip(&lpf).map(|(a, b)| a * b).sum::<f64>();
            proptest::prop_assert!(ep >= 0.0);
            proptest::prop_assert!((ep - ep_ref).abs() <= 1e-10 * (ep_ref.abs() + 1.0));

            // 4) Bi-Laplacian diagonal `diag_q[i] == e_i^T Q e_i` and exact directional gradient.
            let diag_q = op.diag_bilaplacian_scaled();
            let (mut scratch, mut qv) = (vec![0.0; n], vec![0.0; n]);
            for i in 0..n {
                let mut ei = vec![0.0; n];
                ei[i] = 1.0;
                op.apply_bilaplacian_scaled(&ei, &mut scratch, &mut qv).unwrap();
                proptest::prop_assert!((qv[i] - diag_q[i]).abs() <= 1e-10 * (diag_q[i].abs() + 1.0));
            }
            op.apply_bilaplacian_scaled(&f, &mut scratch, &mut qv).unwrap();
            let grad_dir: f64 = qv.iter().zip(&g_vec).map(|(a, b)| a * b).sum();
            let eps = 1e-6;
            let fp: Vec<f64> = (0..n).map(|i| f[i] + eps * g_vec[i]).collect();
            let fm: Vec<f64> = (0..n).map(|i| f[i] - eps * g_vec[i]).collect();
            let fd = (op.energy_bilaplacian_scaled(&fp).unwrap() - op.energy_bilaplacian_scaled(&fm).unwrap()) / (2.0 * eps);
            proptest::prop_assert!((grad_dir - fd).abs() <= 1e-5 * (grad_dir.abs() + fd.abs() + 1.0));

            // 5) Exact scale invariance of `energy_bilaplacian_scaled` and `α^-2` scaling of raw energy.
            let e_base = op.energy_bilaplacian_scaled(&f).unwrap();
            let e_scaled = op_s.energy_bilaplacian_scaled(&f).unwrap();
            proptest::prop_assert!((e_base - e_scaled).abs() <= 1e-9 * (e_base.abs() + 1.0));
            let raw_base = op.energy_bilaplacian_raw(&f).unwrap();
            let raw_scaled = op_s.energy_bilaplacian_raw(&f).unwrap();
            let raw_expect = raw_base / (scale * scale);
            proptest::prop_assert!((raw_scaled - raw_expect).abs() <= 1e-9 * (raw_expect.abs() + 1.0));
        }
    }

    #[test]
    fn ieee754_edge_cases_needles_subnormals_voronoi_clamp_and_rescaled_heat_solver() {
        // 1. Dyadic needle `2^-60`: rejected symmetrically regardless of vertex permutation
        //    so no active CSR vertex ever has `mass == 0.0`.
        let p_a = [0.0, 0.0, 0.0];
        let p_b = [2f64.powi(-60), 2f64.powi(-60), 0.0];
        let p_c = [-1.0, 1.0, 0.0];
        for tri in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
            let op = CotangentOperator::build(&[p_a, p_b, p_c], &[tri]).unwrap();
            assert_eq!(op.degenerate_triangles(), 1);
            assert_eq!(op.nnz_offdiag(), 0);
            assert_eq!(op.mass(), &[0.0, 0.0, 0.0]);
        }

        // 2. Subnormal triangle whose vertex share underflows to 0 is rejected as degenerate.
        let tiny_s = 3.1434555694052576e-162;
        let op_tiny = CotangentOperator::build(
            &[[0.0, 0.0, 0.0], [tiny_s, 0.0, 0.0], [0.0, tiny_s, 0.0]],
            &[[0, 1, 2]],
        )
        .unwrap();
        assert_eq!(op_tiny.degenerate_triangles(), 1);
        assert_eq!(op_tiny.nnz_offdiag(), 0);

        // 3. Obtuse cap triangle near `4e-13`: rejected atomically (no partial corner zeroing).
        let op_cap = CotangentOperator::build(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 4e-13, 0.0]],
            &[[0, 1, 2]],
        )
        .unwrap();
        assert_eq!(op_cap.degenerate_triangles(), 1);
        assert_eq!(op_cap.nnz_offdiag(), 0);

        // 4. `norm3` / `mean_curvature_magnitudes` propagates `NaN` rather than returning `0.0`.
        let unit_tri = CotangentOperator::build(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[[0, 1, 2]],
        )
        .unwrap();
        let mags = unit_tri
            .mean_curvature_magnitudes(&[[f64::NAN, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
            .unwrap();
        assert!(mags[0].is_nan());

        // 5. Sharp needle (`1e-11`): Kahan shortest-edge cross keeps `tri_area` and cotangent
        //    accurate across vertex permutations.
        let needle_pos = [[-1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1e-11, 1e-11, 0.0]];
        let op_n0 = CotangentOperator::build(&needle_pos, &[[0, 1, 2]]).unwrap();
        let op_n1 = CotangentOperator::build(&needle_pos, &[[1, 2, 0]]).unwrap();
        assert!((op_n0.total_area() - 1e-11).abs() / 1e-11 < 1e-12);
        assert!((op_n1.total_area() - 1e-11).abs() / 1e-11 < 1e-12);

        // 6. Analytic Meyer mixed Voronoi shares: right triangle (0.5/0.25/0.25), obtuse
        //    (0.5/0.25/0.25), equilateral (1/3 each).
        assert!((unit_tri.mass()[0] - 0.25).abs() < 1e-15);
        assert!((unit_tri.mass()[1] - 0.125).abs() < 1e-15);
        assert!((unit_tri.mass()[2] - 0.125).abs() < 1e-15);
        let obtuse = CotangentOperator::build(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-0.5, 1.0, 0.0]],
            &[[0, 1, 2]],
        )
        .unwrap();
        assert!((obtuse.mass()[0] - 0.25).abs() < 1e-15);
        assert!((obtuse.mass()[1] - 0.125).abs() < 1e-15);
        assert!((obtuse.mass()[2] - 0.125).abs() < 1e-15);

        // 7. Subnormal uniform triangle retains `scaled_inv_mass == 1.0` (no `MIN_POSITIVE` distortion).
        let eq_s = (6.0e-309 * 3.0 * 4.0 / 3f64.sqrt()).sqrt();
        let op_sub = CotangentOperator::build(
            &[
                [0.0, 0.0, 0.0],
                [eq_s, 0.0, 0.0],
                [0.5 * eq_s, 0.5 * 3f64.sqrt() * eq_s, 0.0],
            ],
            &[[0, 1, 2]],
        )
        .unwrap();
        for &sim in op_sub.scaled_inv_mass() {
            assert!((sim - 1.0).abs() < 1e-12, "got scaled_inv_mass={sim}");
        }

        // 8. `signed_half_cot_clamp: Some(c)` and `positive_eps_reg: 0.0`.
        let op_clamped = CotangentOperator::try_build(
            &[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [-5.0, 1.0, 0.0]],
            &[[0, 1, 2]],
            CotangentConfig {
                positive_eps_reg: 0.0,
                signed_half_cot_clamp: Some(0.75),
            },
        )
        .unwrap();
        assert!(op_clamped.signed_weights().iter().all(|&w| w.abs() <= 0.75));
        assert!(op_clamped.positive_weights().contains(&0.0));

        // 9. Neumaier `total_area` retains small triangles alongside one huge triangle.
        let big_s = (2.0e12f64).sqrt();
        let small_s = (2.0e-5f64).sqrt();
        let mut mix_pos = vec![[0.0, 0.0, 0.0], [big_s, 0.0, 0.0], [0.0, big_s, 0.0]];
        let mut mix_tris = vec![[0u32, 1, 2]];
        for k in 0..10_000u32 {
            let b = 3 + k * 3;
            mix_pos.push([0.0, 0.0, 0.0]);
            mix_pos.push([small_s, 0.0, 0.0]);
            mix_pos.push([0.0, small_s, 0.0]);
            mix_tris.push([b, b + 1, b + 2]);
        }
        let op_mix = CotangentOperator::build(&mix_pos, &mix_tris).unwrap();
        let expect_area = 1.0e12 + 10_000.0 * 1.0e-5;
        assert!(
            (op_mix.total_area() - expect_area).abs() < 1e-3,
            "total_area={} expected={expect_area}",
            op_mix.total_area()
        );

        // 10. Rescaled `solve_heat_step`:
        // (a) Near `f64::MAX` overshoot case returns strictly finite solution.
        let s = 1e-153;
        let h = 3f64.sqrt() * 0.5 * s;
        let strip_pos: Vec<[f64; 3]> = (0..6)
            .map(|i| [i as f64 * s, if i % 2 == 0 { 0.0 } else { h }, 0.0])
            .collect();
        let strip_tris = [[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]];
        let op_strip = CotangentOperator::build(&strip_pos, &strip_tris).unwrap();
        let f_huge = [
            f64::MAX,
            f64::MAX - 1e303,
            f64::MAX,
            f64::MAX - 5e304,
            f64::MAX - 1e305,
            f64::MAX - 1.5e305,
        ];
        let u_huge = op_strip
            .solve_heat_step(&f_huge, 1e-305, 50, 1e-12)
            .unwrap();
        assert!(u_huge.iter().all(|v| v.is_finite()), "got {u_huge:?}");
        assert!((u_huge[1] - f_huge[1]).abs() > 1e301);

        // (b) Tiny mesh `s = 1e-85` with canonical `dt = s^2 = 1e-170` diffuses (no underflow exit).
        let s_u = 1e-85;
        let op_u = CotangentOperator::build(
            &[[0.0, 0.0, 0.0], [s_u, 0.0, 0.0], [0.0, s_u, 0.0]],
            &[[0, 1, 2]],
        )
        .unwrap();
        let u_small_mesh = op_u
            .solve_heat_step(&[0.0, 1.0, 2.0], 1e-170, 50, 1e-12)
            .unwrap();
        assert!(u_small_mesh[0] > 0.2 && u_small_mesh[2] < 1.8);

        // (c) Tiny signal `1e-170` on unit mesh diffuses accurately.
        let u_tiny_sig = unit_tri
            .solve_heat_step(&[0.0, 1e-170, 2e-170], 1.0, 50, 1e-12)
            .unwrap();
        assert!(u_tiny_sig[0] > 0.2e-170 && u_tiny_sig[2] < 1.8e-170);

        // (d) Large `f = 1e150, dt = 1e160` on unit right triangle diffuses without overflow.
        let u_stiff = unit_tri
            .solve_heat_step(&[1e150, 0.0, 0.0], 1e160, 50, 1e-12)
            .unwrap();
        assert!(u_stiff.iter().all(|v| v.is_finite()));
        assert!((u_stiff[0] - 0.5e150).abs() / 1e150 < 1e-6);

        // (e) DimensionMismatch & InvalidSolverInput paths.
        assert!(matches!(
            unit_tri.solve_heat_step(&[0.0], 1.0, 10, 1e-6),
            Err(DecError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            unit_tri.solve_heat_step(&[0.0, f64::NAN, 0.0], 1.0, 10, 1e-6),
            Err(DecError::InvalidSolverInput { .. })
        ));
        assert!(matches!(
            unit_tri.solve_heat_step(&[1.0, 0.0, 0.0], -1.0, 10, 1e-6),
            Err(DecError::InvalidSolverInput { .. })
        ));
        assert!(matches!(
            unit_tri.solve_heat_step(&[1.0, 0.0, 0.0], 1.0, 10, f64::NAN),
            Err(DecError::InvalidSolverInput { .. })
        ));
    }
}
