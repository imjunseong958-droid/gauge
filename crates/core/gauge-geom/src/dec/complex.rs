//! General 1D/2D/3D Discrete Exterior Calculus (DEC) cellular & simplicial cochain complex
//! (`C^0 --d0--> C^1 --d1--> C^2 --d2--> C^3`) with verified De Rham exactness
//! (`d1 * d0 == 0`, `d2 * d1 == 0`) and constitutive Hodge star metrics.
//!
//! Provides one Layer-0 topological backbone shared by `gauge-sim` (Exterior-GENERIC 5-Atom
//! multi-physics: Poisson `P`, Diffusion `D`, Elasticity `E`, Curl-Curl Maxwell `M`, chip
//! Joule-thermal-warpage `P+D+E`, fluids/optics) and `gauge-audio` (3D volumetric DEC cavity
//! modes).

use std::collections::BTreeMap;

use super::DecError;

#[inline]
fn inv_err(reason: &'static str) -> DecError {
    DecError::InvalidSolverInput { reason }
}

#[inline]
fn dim_err(what: &'static str, expected: usize, actual: usize) -> DecError {
    DecError::DimensionMismatch {
        what,
        expected,
        actual,
    }
}

fn csr_from_rows(n_cols: usize, rows: Vec<BTreeMap<usize, f64>>, tol: f64) -> CsrMatrix {
    let n_rows = rows.len();
    let mut row_ptr = Vec::with_capacity(n_rows + 1);
    let mut col_idx = Vec::new();
    let mut vals = Vec::new();
    row_ptr.push(0);
    for row in rows {
        for (c, v) in row {
            if v.abs() > tol {
                col_idx.push(c);
                vals.push(v);
            }
        }
        row_ptr.push(col_idx.len());
    }
    CsrMatrix {
        n_rows,
        n_cols,
        row_ptr,
        col_idx,
        vals,
    }
}

/// Sparse Compressed Sparse Row (CSR) matrix in `f64` with strictly ascending column indices
/// per row and deterministic matvec / transpose / Gram assembly.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub vals: Vec<f64>,
}

impl CsrMatrix {
    /// Construct an empty `n_rows x n_cols` sparse matrix with zero nonzeros.
    pub fn empty(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            row_ptr: vec![0; n_rows + 1],
            col_idx: Vec::new(),
            vals: Vec::new(),
        }
    }

    /// Assemble a canonical CSR matrix from `(row, col, value)` triplets, summing duplicate
    /// entries and dropping entries with `|v| <= 1e-15`.
    pub fn from_triplets(
        n_rows: usize,
        n_cols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self, DecError> {
        let mut rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n_rows];
        for &(r, c, v) in triplets {
            if r >= n_rows || c >= n_cols {
                return Err(inv_err("CSR triplet index out of bounds"));
            }
            if !v.is_finite() {
                return Err(inv_err("CSR triplet value is non-finite"));
            }
            *rows[r].entry(c).or_insert(0.0) += v;
        }
        Ok(csr_from_rows(n_cols, rows, 1e-15))
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// Compute `y = self * x` deterministically.
    pub fn apply(&self, x: &[f64], y: &mut [f64]) -> Result<(), DecError> {
        if x.len() != self.n_cols {
            return Err(dim_err("CSR apply input", self.n_cols, x.len()));
        }
        if y.len() != self.n_rows {
            return Err(dim_err("CSR apply output", self.n_rows, y.len()));
        }
        for (r, out) in y.iter_mut().enumerate() {
            let mut acc = 0.0;
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                acc += self.vals[idx] * x[self.col_idx[idx]];
            }
            *out = acc;
        }
        Ok(())
    }

    /// Compute `x = self^T * y` deterministically.
    pub fn apply_transpose(&self, y: &[f64], x: &mut [f64]) -> Result<(), DecError> {
        if y.len() != self.n_rows {
            return Err(dim_err("CSR transpose input", self.n_rows, y.len()));
        }
        if x.len() != self.n_cols {
            return Err(dim_err("CSR transpose output", self.n_cols, x.len()));
        }
        x.fill(0.0);
        for (r, &yr) in y.iter().enumerate() {
            if yr == 0.0 {
                continue;
            }
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                x[self.col_idx[idx]] += self.vals[idx] * yr;
            }
        }
        Ok(())
    }

    /// Compute the maximum absolute entry `max_{i,j} |(self * rhs)_{ij}|` sparsely.
    pub fn max_abs_product(&self, rhs: &Self) -> Result<f64, DecError> {
        if self.n_cols != rhs.n_rows {
            return Err(dim_err(
                "CSR product inner dimension",
                self.n_cols,
                rhs.n_rows,
            ));
        }
        let mut max_abs = 0.0f64;
        let mut row_acc: BTreeMap<usize, f64> = BTreeMap::new();
        for r in 0..self.n_rows {
            row_acc.clear();
            for idx in self.row_ptr[r]..self.row_ptr[r + 1] {
                let (k, a_rk) = (self.col_idx[idx], self.vals[idx]);
                for j_idx in rhs.row_ptr[k]..rhs.row_ptr[k + 1] {
                    *row_acc.entry(rhs.col_idx[j_idx]).or_insert(0.0) += a_rk * rhs.vals[j_idx];
                }
            }
            for &v in row_acc.values() {
                max_abs = max_abs.max(v.abs());
            }
        }
        Ok(max_abs)
    }

    /// Assemble the symmetric sparse weighted Gram matrix `self^T * diag(weights) * self` plus
    /// optional diagonal `diag_shift`.
    pub fn weighted_gram(
        &self,
        weights: &[f64],
        diag_shift: Option<&[f64]>,
    ) -> Result<Self, DecError> {
        if weights.len() != self.n_rows {
            return Err(dim_err("weighted_gram weights", self.n_rows, weights.len()));
        }
        if let Some(ds) = diag_shift
            && ds.len() != self.n_cols
        {
            return Err(dim_err("weighted_gram diag_shift", self.n_cols, ds.len()));
        }
        let mut rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); self.n_cols];
        for (r, &w) in weights.iter().enumerate() {
            if !w.is_finite() {
                return Err(inv_err("weighted_gram weight is non-finite"));
            }
            if w == 0.0 {
                continue;
            }
            let range = self.row_ptr[r]..self.row_ptr[r + 1];
            for ia in range.clone() {
                let (ca, va) = (self.col_idx[ia], self.vals[ia] * w);
                for ib in range.clone() {
                    *rows[ca].entry(self.col_idx[ib]).or_insert(0.0) += va * self.vals[ib];
                }
            }
        }
        if let Some(ds) = diag_shift {
            for (i, &d) in ds.iter().enumerate() {
                if !d.is_finite() {
                    return Err(inv_err("weighted_gram diag_shift is non-finite"));
                }
                if d != 0.0 {
                    *rows[i].entry(i).or_insert(0.0) += d;
                }
            }
        }
        Ok(csr_from_rows(self.n_cols, rows, 1e-18))
    }

    /// Extract the main diagonal of a square CSR matrix.
    pub fn diagonal(&self) -> Vec<f64> {
        let n = self.n_rows.min(self.n_cols);
        let mut diag = vec![0.0; n];
        for (r, slot) in diag.iter_mut().enumerate() {
            let slice = &self.col_idx[self.row_ptr[r]..self.row_ptr[r + 1]];
            if let Ok(offset) = slice.binary_search(&r) {
                *slot = self.vals[self.row_ptr[r] + offset];
            }
        }
        diag
    }
}

/// Exterior calculus cochain grade `k in {0, 1, 2, 3}`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CochainGrade {
    /// 0-cochains on vertices (potentials, temperature, pressure, scalar displacement).
    Zero = 0,
    /// 1-cochains on oriented edges (electric field, circulation, strain, voltage drop).
    One = 1,
    /// 2-cochains on oriented faces (magnetic flux, current density, heat/mass flux).
    Two = 2,
    /// 3-cochains on 3-cells/volumes (charge density, energy density, divergence sources).
    Three = 3,
}

/// Typed discrete `k`-cochain living on a [`CellComplex`].
#[derive(Clone, Debug, PartialEq)]
pub struct CochainField {
    pub grade: CochainGrade,
    pub values: Vec<f64>,
}

impl CochainField {
    pub fn zeros(grade: CochainGrade, len: usize) -> Self {
        Self {
            grade,
            values: vec![0.0; len],
        }
    }

    /// Discrete Hodge inner product `<self, other>_star = sum_i star_i * self_i * other_i`.
    pub fn inner_product(&self, other: &Self, hodge_diag: &[f64]) -> Result<f64, DecError> {
        if self.grade != other.grade
            || self.values.len() != other.values.len()
            || self.values.len() != hodge_diag.len()
        {
            return Err(DecError::InvalidSolverInput {
                reason: "cochain grade or length mismatch in Hodge inner product",
            });
        }
        Ok(self
            .values
            .iter()
            .zip(&other.values)
            .zip(hodge_diag)
            .map(|((&a, &b), &w)| w * a * b)
            .sum())
    }
}

/// Diagonal constitutive Hodge star metrics `(star0, star1, star2, star3)` mapping primal
/// `k`-cochains to dual `(n - k)`-cochains (encoding geometry + material permittivity,
/// conductivity, permeability, thermal capacity, etc.).
#[derive(Clone, Debug, PartialEq)]
pub struct HodgeStar {
    pub star0: Vec<f64>,
    pub star1: Vec<f64>,
    pub star2: Vec<f64>,
    pub star3: Vec<f64>,
}

impl HodgeStar {
    /// Unit topological Hodge star (`1.0` on every simplex/cell).
    pub fn unit(complex: &CellComplex) -> Self {
        Self {
            star0: vec![1.0; complex.n0],
            star1: vec![1.0; complex.n1],
            star2: vec![1.0; complex.n2],
            star3: vec![1.0; complex.n3],
        }
    }

    /// Metric Hodge star for a uniform Cartesian 2D (`hz = 1.0`) or 3D cell complex with cell
    /// spacings `(hx, hy, hz)`.
    pub fn from_uniform_grid(complex: &CellComplex, hx: f64, hy: f64, hz: f64) -> Self {
        let vol = (hx * hy * hz).max(1e-18);
        let pos = &complex.node_pos;
        let delta = |u: u32, v: u32| -> [f64; 3] {
            let (pu, pv) = (pos[u as usize], pos[v as usize]);
            [
                (pv[0] - pu[0]).abs(),
                (pv[1] - pu[1]).abs(),
                (pv[2] - pu[2]).abs(),
            ]
        };
        let mut star1 = Vec::with_capacity(complex.n1);
        for &[u, v] in &complex.edge_nodes {
            let d = delta(u, v);
            star1.push(vol / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-24));
        }
        let (hx_s, hy_s, hz_s) = (hx.max(1e-12), hy.max(1e-12), hz.max(1e-12));
        let s2 = [
            hx_s / (hy_s * hz_s),
            hy_s / (hx_s * hz_s),
            hz_s / (hx_s * hy_s),
        ];
        let mut star2 = Vec::with_capacity(complex.n2);
        for f in 0..complex.n2 {
            let mut m = [0.0f64; 3];
            for idx in complex.d1.row_ptr[f]..complex.d1.row_ptr[f + 1] {
                let [u, v] = complex.edge_nodes[complex.d1.col_idx[idx]];
                let d = delta(u, v);
                m = [m[0].max(d[0]), m[1].max(d[1]), m[2].max(d[2])];
            }
            let w = if m[0] < 1e-12 && m[1] > 1e-12 && m[2] > 1e-12 {
                s2[0]
            } else if m[1] < 1e-12 && m[0] > 1e-12 && m[2] > 1e-12 {
                s2[1]
            } else {
                s2[2]
            };
            star2.push(w);
        }
        Self {
            star0: vec![vol; complex.n0],
            star1,
            star2,
            star3: vec![1.0 / vol; complex.n3],
        }
    }

    /// Return a copy whose `star1` is scaled elementwise by a non-negative material field
    /// (e.g., conductivity `sigma`, thermal conductivity `k`, or permittivity `epsilon`).
    pub fn with_scaled_star1(&self, scale: &[f64]) -> Result<Self, DecError> {
        if scale.len() != self.star1.len() {
            return Err(DecError::DimensionMismatch {
                what: "HodgeStar star1 scale",
                expected: self.star1.len(),
                actual: scale.len(),
            });
        }
        let mut out = self.clone();
        for (dst, &s) in out.star1.iter_mut().zip(scale) {
            if !(s.is_finite() && s >= 0.0) {
                return Err(DecError::InvalidSolverInput {
                    reason: "HodgeStar scale must be finite and non-negative",
                });
            }
            *dst *= s;
        }
        Ok(out)
    }

    /// Return a copy whose `star2` is scaled elementwise by a non-negative material field
    /// (e.g., inverse magnetic permeability `1 / mu`).
    pub fn with_scaled_star2(&self, scale: &[f64]) -> Result<Self, DecError> {
        if scale.len() != self.star2.len() {
            return Err(DecError::DimensionMismatch {
                what: "HodgeStar star2 scale",
                expected: self.star2.len(),
                actual: scale.len(),
            });
        }
        let mut out = self.clone();
        for (dst, &s) in out.star2.iter_mut().zip(scale) {
            if !(s.is_finite() && s >= 0.0) {
                return Err(DecError::InvalidSolverInput {
                    reason: "HodgeStar scale must be finite and non-negative",
                });
            }
            *dst *= s;
        }
        Ok(out)
    }
}

/// Oriented cellular or simplicial cochain complex `C^0 --d0--> C^1 --d1--> C^2 --d2--> C^3`
/// guaranteeing exact De Rham cohomology (`d1 * d0 == 0`, `d2 * d1 == 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct CellComplex {
    pub n0: usize,
    pub n1: usize,
    pub n2: usize,
    pub n3: usize,
    /// Discrete gradient `C^0 -> C^1` (`n1 x n0`).
    pub d0: CsrMatrix,
    /// Discrete curl `C^1 -> C^2` (`n2 x n1`).
    pub d1: CsrMatrix,
    /// Discrete divergence `C^2 -> C^3` (`n3 x n2`).
    pub d2: CsrMatrix,
    /// World-space 0-cell coordinates.
    pub node_pos: Vec<[f64; 3]>,
    /// Oriented 1-cell endpoints `[src, dst]` matching `d0(e, dst) = +1, d0(e, src) = -1`.
    pub edge_nodes: Vec<[u32; 2]>,
}

impl CellComplex {
    /// Build a 2D structured `nx x ny` quadrilateral cell complex (`n0 = nx*ny` vertices,
    /// horizontal + vertical 1-cells, `(nx-1)*(ny-1)` 2-cells, `n3 = 0`).
    pub fn from_grid_2d(nx: usize, ny: usize, hx: f64, hy: f64) -> Result<Self, DecError> {
        if nx < 2 || ny < 2 || !(hx.is_finite() && hx > 0.0 && hy.is_finite() && hy > 0.0) {
            return Err(DecError::InvalidSolverInput {
                reason: "2D grid requires nx, ny >= 2 and positive spacings",
            });
        }
        let (n0, nh, nv, n2) = (nx * ny, (nx - 1) * ny, nx * (ny - 1), (nx - 1) * (ny - 1));
        let n1 = nh + nv;
        let node_pos: Vec<[f64; 3]> = (0..ny)
            .flat_map(|j| (0..nx).map(move |i| [i as f64 * hx, j as f64 * hy, 0.0]))
            .collect();
        let vid = |i: usize, j: usize| j * nx + i;
        let eh = |i: usize, j: usize| j * (nx - 1) + i;
        let ev = |i: usize, j: usize| nh + j * nx + i;

        let mut edge_nodes = Vec::with_capacity(n1);
        let mut d0_trip = Vec::with_capacity(2 * n1);
        let mut add_e = |e: usize, u: usize, v: usize| {
            edge_nodes.push([u as u32, v as u32]);
            d0_trip.extend([(e, u, -1.0), (e, v, 1.0)]);
        };
        for j in 0..ny {
            for i in 0..(nx - 1) {
                add_e(eh(i, j), vid(i, j), vid(i + 1, j));
            }
        }
        for j in 0..(ny - 1) {
            for i in 0..nx {
                add_e(ev(i, j), vid(i, j), vid(i, j + 1));
            }
        }
        let mut d1_trip = Vec::with_capacity(4 * n2);
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let f = j * (nx - 1) + i;
                d1_trip.extend([
                    (f, eh(i, j), 1.0),
                    (f, ev(i + 1, j), 1.0),
                    (f, eh(i, j + 1), -1.0),
                    (f, ev(i, j), -1.0),
                ]);
            }
        }
        Ok(Self {
            n0,
            n1,
            n2,
            n3: 0,
            d0: CsrMatrix::from_triplets(n1, n0, &d0_trip)?,
            d1: CsrMatrix::from_triplets(n2, n1, &d1_trip)?,
            d2: CsrMatrix::empty(0, n2),
            node_pos,
            edge_nodes,
        })
    }

    /// Build a 3D structured `nx x ny x nz` hexahedral cell complex with exact right-handed
    /// orientations satisfying `d1 * d0 == 0` and `d2 * d1 == 0`.
    pub fn from_grid_3d(
        nx: usize,
        ny: usize,
        nz: usize,
        hx: f64,
        hy: f64,
        hz: f64,
    ) -> Result<Self, DecError> {
        if nx < 2
            || ny < 2
            || nz < 2
            || !(hx > 0.0
                && hy > 0.0
                && hz > 0.0
                && hx.is_finite()
                && hy.is_finite()
                && hz.is_finite())
        {
            return Err(DecError::InvalidSolverInput {
                reason: "3D grid requires nx, ny, nz >= 2 and positive spacings",
            });
        }
        let (nx1, ny1, nz1) = (nx - 1, ny - 1, nz - 1);
        let (n0, nex, ney, nez) = (nx * ny * nz, nx1 * ny * nz, nx * ny1 * nz, nx * ny * nz1);
        let (n1, nfx, nfy, nfz, n3) = (
            nex + ney + nez,
            nx * ny1 * nz1,
            nx1 * ny * nz1,
            nx1 * ny1 * nz,
            nx1 * ny1 * nz1,
        );
        let n2 = nfx + nfy + nfz;
        let node_pos: Vec<[f64; 3]> = (0..nz)
            .flat_map(|k| {
                (0..ny).flat_map(move |j| {
                    (0..nx).map(move |i| [i as f64 * hx, j as f64 * hy, k as f64 * hz])
                })
            })
            .collect();
        let vid = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
        let ex = |i: usize, j: usize, k: usize| (k * ny + j) * nx1 + i;
        let ey = |i: usize, j: usize, k: usize| nex + (k * ny1 + j) * nx + i;
        let ez = |i: usize, j: usize, k: usize| nex + ney + (k * ny + j) * nx + i;
        let fx = |i: usize, j: usize, k: usize| (k * ny1 + j) * nx + i;
        let fy = |i: usize, j: usize, k: usize| nfx + (k * ny + j) * nx1 + i;
        let fz = |i: usize, j: usize, k: usize| nfx + nfy + (k * ny1 + j) * nx1 + i;

        let mut edge_nodes = Vec::with_capacity(n1);
        let mut d0_trip = Vec::with_capacity(2 * n1);
        let mut add_e = |e: usize, u: usize, v: usize| {
            edge_nodes.push([u as u32, v as u32]);
            d0_trip.extend([(e, u, -1.0), (e, v, 1.0)]);
        };
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx1 {
                    add_e(ex(i, j, k), vid(i, j, k), vid(i + 1, j, k));
                }
            }
        }
        for k in 0..nz {
            for j in 0..ny1 {
                for i in 0..nx {
                    add_e(ey(i, j, k), vid(i, j, k), vid(i, j + 1, k));
                }
            }
        }
        for k in 0..nz1 {
            for j in 0..ny {
                for i in 0..nx {
                    add_e(ez(i, j, k), vid(i, j, k), vid(i, j, k + 1));
                }
            }
        }

        let mut d1_trip = Vec::with_capacity(4 * n2);
        for k in 0..nz1 {
            for j in 0..ny1 {
                for i in 0..nx {
                    d1_trip.extend([
                        (fx(i, j, k), ey(i, j, k), 1.0),
                        (fx(i, j, k), ez(i, j + 1, k), 1.0),
                        (fx(i, j, k), ey(i, j, k + 1), -1.0),
                        (fx(i, j, k), ez(i, j, k), -1.0),
                    ]);
                }
            }
        }
        for k in 0..nz1 {
            for j in 0..ny {
                for i in 0..nx1 {
                    d1_trip.extend([
                        (fy(i, j, k), ez(i, j, k), 1.0),
                        (fy(i, j, k), ex(i, j, k + 1), 1.0),
                        (fy(i, j, k), ez(i + 1, j, k), -1.0),
                        (fy(i, j, k), ex(i, j, k), -1.0),
                    ]);
                }
            }
        }
        for k in 0..nz {
            for j in 0..ny1 {
                for i in 0..nx1 {
                    d1_trip.extend([
                        (fz(i, j, k), ex(i, j, k), 1.0),
                        (fz(i, j, k), ey(i + 1, j, k), 1.0),
                        (fz(i, j, k), ex(i, j + 1, k), -1.0),
                        (fz(i, j, k), ey(i, j, k), -1.0),
                    ]);
                }
            }
        }

        let mut d2_trip = Vec::with_capacity(6 * n3);
        for k in 0..nz1 {
            for j in 0..ny1 {
                for i in 0..nx1 {
                    let c = (k * ny1 + j) * nx1 + i;
                    d2_trip.extend([
                        (c, fx(i + 1, j, k), 1.0),
                        (c, fx(i, j, k), -1.0),
                        (c, fy(i, j + 1, k), 1.0),
                        (c, fy(i, j, k), -1.0),
                        (c, fz(i, j, k + 1), 1.0),
                        (c, fz(i, j, k), -1.0),
                    ]);
                }
            }
        }

        Ok(Self {
            n0,
            n1,
            n2,
            n3,
            d0: CsrMatrix::from_triplets(n1, n0, &d0_trip)?,
            d1: CsrMatrix::from_triplets(n2, n1, &d1_trip)?,
            d2: CsrMatrix::from_triplets(n3, n2, &d2_trip)?,
            node_pos,
            edge_nodes,
        })
    }

    /// Build a dual-graph 1-complex on active cells of a 3D voxel mask (`air_mask.len() == nx*ny*nz`),
    /// connecting adjacent active voxels with oriented 1-cells for exact Neumann DEC Laplacians
    /// `d0^T * star1 * d0`. Returns `(complex, voxel_to_node)` (`usize::MAX` for solid voxels).
    pub fn from_voxel_mask_3d(
        nx: usize,
        ny: usize,
        nz: usize,
        h: f64,
        air_mask: &[bool],
    ) -> Result<(Self, Vec<usize>), DecError> {
        let total = nx.saturating_mul(ny).saturating_mul(nz);
        if total == 0 || air_mask.len() != total || !(h.is_finite() && h > 0.0) {
            return Err(DecError::InvalidSolverInput {
                reason: "invalid 3D voxel mask dimensions or spacing",
            });
        }
        let mut voxel_to_node = vec![usize::MAX; total];
        let mut node_pos = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (z * ny + y) * nx + x;
                    if air_mask[idx] {
                        voxel_to_node[idx] = node_pos.len();
                        node_pos.push([
                            (x as f64 + 0.5) * h,
                            (y as f64 + 0.5) * h,
                            (z as f64 + 0.5) * h,
                        ]);
                    }
                }
            }
        }
        let n0 = node_pos.len();
        let mut edge_nodes = Vec::new();
        let mut d0_trip = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = voxel_to_node[(z * ny + y) * nx + x];
                    if u == usize::MAX {
                        continue;
                    }
                    let nbrs = [
                        (x + 1 < nx).then(|| (z * ny + y) * nx + (x + 1)),
                        (y + 1 < ny).then(|| (z * ny + (y + 1)) * nx + x),
                        (z + 1 < nz).then(|| ((z + 1) * ny + y) * nx + x),
                    ];
                    for n_idx in nbrs.into_iter().flatten() {
                        let v = voxel_to_node[n_idx];
                        if v != usize::MAX {
                            let e = edge_nodes.len();
                            edge_nodes.push([u as u32, v as u32]);
                            d0_trip.push((e, u, -1.0));
                            d0_trip.push((e, v, 1.0));
                        }
                    }
                }
            }
        }
        let n1 = edge_nodes.len();
        let d0 = CsrMatrix::from_triplets(n1, n0, &d0_trip)?;
        let d1 = CsrMatrix::empty(0, n1);
        let d2 = CsrMatrix::empty(0, 0);
        Ok((
            Self {
                n0,
                n1,
                n2: 0,
                n3: 0,
                d0,
                d1,
                d2,
                node_pos,
                edge_nodes,
            },
            voxel_to_node,
        ))
    }

    /// Build a simplicial 2-complex from a 3D triangle mesh with canonical `(u < v)` edge
    /// orientations and exact signed triangle boundaries (`d1 * d0 == 0`).
    pub fn from_triangle_mesh(
        positions: &[[f64; 3]],
        triangles: &[[u32; 3]],
    ) -> Result<Self, DecError> {
        let n0 = positions.len();
        for (i, p) in positions.iter().enumerate() {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(DecError::NonFiniteVertex { index: i });
            }
        }
        let mut edge_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let mut edge_nodes = Vec::new();
        let mut d0_trip = Vec::new();
        let mut d1_trip = Vec::new();

        let mut get_edge = |a: u32, b: u32| -> (usize, f64) {
            let (lo, hi, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
            let eid = *edge_map.entry((lo, hi)).or_insert_with(|| {
                let id = edge_nodes.len();
                edge_nodes.push([lo, hi]);
                d0_trip.push((id, lo as usize, -1.0));
                d0_trip.push((id, hi as usize, 1.0));
                id
            });
            (eid, sign)
        };

        for (ti, &[a, b, c]) in triangles.iter().enumerate() {
            for v in [a, b, c] {
                if (v as usize) >= n0 {
                    return Err(DecError::TriangleIndexOutOfBounds {
                        triangle: ti,
                        vertex: v,
                        vertex_count: n0,
                    });
                }
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let (eid, sign) = get_edge(u, v);
                d1_trip.push((ti, eid, sign));
            }
        }
        let n1 = edge_nodes.len();
        let n2 = triangles.len();
        let d0 = CsrMatrix::from_triplets(n1, n0, &d0_trip)?;
        let d1 = CsrMatrix::from_triplets(n2, n1, &d1_trip)?;
        let d2 = CsrMatrix::empty(0, n2);
        Ok(Self {
            n0,
            n1,
            n2,
            n3: 0,
            d0,
            d1,
            d2,
            node_pos: positions.to_vec(),
            edge_nodes,
        })
    }

    /// Build a simplicial 3-complex from a 3D tetrahedral mesh with canonical sorted vertex
    /// orientations guaranteeing `d1 * d0 == 0` and `d2 * d1 == 0`.
    pub fn from_tet_mesh(positions: &[[f64; 3]], tets: &[[u32; 4]]) -> Result<Self, DecError> {
        let n0 = positions.len();
        for (i, p) in positions.iter().enumerate() {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return Err(DecError::NonFiniteVertex { index: i });
            }
        }
        let mut edge_map: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let mut edge_nodes = Vec::new();
        let mut d0_trip = Vec::new();
        let mut face_map: BTreeMap<[u32; 3], usize> = BTreeMap::new();
        let mut d1_trip = Vec::new();
        let mut d2_trip = Vec::new();

        let mut get_edge = |a: u32, b: u32| -> (usize, f64) {
            let (lo, hi, sign) = if a < b { (a, b, 1.0) } else { (b, a, -1.0) };
            let eid = *edge_map.entry((lo, hi)).or_insert_with(|| {
                let id = edge_nodes.len();
                edge_nodes.push([lo, hi]);
                d0_trip.push((id, lo as usize, -1.0));
                d0_trip.push((id, hi as usize, 1.0));
                id
            });
            (eid, sign)
        };

        let sort3_parity = |mut f: [u32; 3]| -> ([u32; 3], f64) {
            let mut parity = 1.0;
            if f[0] > f[1] {
                f.swap(0, 1);
                parity = -parity;
            }
            if f[1] > f[2] {
                f.swap(1, 2);
                parity = -parity;
            }
            if f[0] > f[1] {
                f.swap(0, 1);
                parity = -parity;
            }
            (f, parity)
        };

        for (ti, &tet) in tets.iter().enumerate() {
            for v in tet {
                if (v as usize) >= n0 {
                    return Err(DecError::TriangleIndexOutOfBounds {
                        triangle: ti,
                        vertex: v,
                        vertex_count: n0,
                    });
                }
            }
            // Boundary of oriented 3-simplex [v0, v1, v2, v3]:
            // +[v1, v2, v3] - [v0, v2, v3] + [v0, v1, v3] - [v0, v1, v2]
            let oriented_faces = [
                ([tet[1], tet[2], tet[3]], 1.0),
                ([tet[0], tet[2], tet[3]], -1.0),
                ([tet[0], tet[1], tet[3]], 1.0),
                ([tet[0], tet[1], tet[2]], -1.0),
            ];
            for (raw_face, bnd_sign) in oriented_faces {
                let (key, perm_sign) = sort3_parity(raw_face);
                let fid = match face_map.get(&key) {
                    Some(&id) => id,
                    None => {
                        let id = face_map.len();
                        face_map.insert(key, id);
                        // Canonical oriented 2-simplex [k0, k1, k2] boundary:
                        // +[k1,k2] - [k0,k2] + [k0,k1]
                        let (e12, s12) = get_edge(key[1], key[2]);
                        let (e02, s02) = get_edge(key[0], key[2]);
                        let (e01, s01) = get_edge(key[0], key[1]);
                        d1_trip.push((id, e12, s12));
                        d1_trip.push((id, e02, -s02));
                        d1_trip.push((id, e01, s01));
                        id
                    }
                };
                d2_trip.push((ti, fid, bnd_sign * perm_sign));
            }
        }

        let n1 = edge_nodes.len();
        let n2 = face_map.len();
        let n3 = tets.len();
        let d0 = CsrMatrix::from_triplets(n1, n0, &d0_trip)?;
        let d1 = CsrMatrix::from_triplets(n2, n1, &d1_trip)?;
        let d2 = CsrMatrix::from_triplets(n3, n2, &d2_trip)?;
        Ok(Self {
            n0,
            n1,
            n2,
            n3,
            d0,
            d1,
            d2,
            node_pos: positions.to_vec(),
            edge_nodes,
        })
    }

    /// Verify exact De Rham cohomology `||d1 * d0||_inf == 0` and `||d2 * d1||_inf == 0`.
    pub fn verify_de_rham_exactness(&self) -> Result<(f64, f64), DecError> {
        let e10 = if self.n2 > 0 && self.n1 > 0 && self.n0 > 0 {
            self.d1.max_abs_product(&self.d0)?
        } else {
            0.0
        };
        let e21 = if self.n3 > 0 && self.n2 > 0 && self.n1 > 0 {
            self.d2.max_abs_product(&self.d1)?
        } else {
            0.0
        };
        if e10 > 1e-14 || e21 > 1e-14 {
            return Err(DecError::InvalidSolverInput {
                reason: "De Rham exactness violated: d_{k+1} * d_k != 0",
            });
        }
        Ok((e10, e21))
    }

    /// Assemble the 0-form weighted Hodge Laplacian `L_0 = d0^T * star1 * d0 + diag_shift`.
    pub fn assemble_laplacian_0(
        &self,
        star1: &[f64],
        diag_shift: Option<&[f64]>,
    ) -> Result<CsrMatrix, DecError> {
        self.d0.weighted_gram(star1, diag_shift)
    }

    /// Assemble the 1-form curl-curl operator `K_M = d1^T * star2 * d1 + diag(star1_mass)` for
    /// Maxwell (`M`) electromagnetic systems.
    pub fn assemble_curl_curl_1(
        &self,
        star2: &[f64],
        star1_mass: &[f64],
    ) -> Result<CsrMatrix, DecError> {
        self.d1.weighted_gram(star2, Some(star1_mass))
    }

    /// Apply discrete gradient `e_out = d0 * phi`.
    pub fn grad_0(&self, phi: &[f64], e_out: &mut [f64]) -> Result<(), DecError> {
        self.d0.apply(phi, e_out)
    }

    /// Apply discrete curl `b_out = d1 * e`.
    pub fn curl_1(&self, e: &[f64], b_out: &mut [f64]) -> Result<(), DecError> {
        self.d1.apply(e, b_out)
    }

    /// Apply discrete divergence `q_out = d2 * flux`.
    pub fn div_2(&self, flux: &[f64], q_out: &mut [f64]) -> Result<(), DecError> {
        self.d2.apply(flux, q_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_2d_and_3d_satisfy_exact_de_rham_cohomology() {
        let c2 = CellComplex::from_grid_2d(8, 6, 0.25, 0.5).expect("2d grid");
        let (e10, e21) = c2.verify_de_rham_exactness().expect("exact 2d");
        assert_eq!(e10, 0.0);
        assert_eq!(e21, 0.0);
        assert_eq!(c2.n0, 48);
        assert_eq!(c2.n2, 35);

        let c3 = CellComplex::from_grid_3d(4, 5, 3, 0.2, 0.3, 0.4).expect("3d grid");
        let (e10_3, e21_3) = c3.verify_de_rham_exactness().expect("exact 3d");
        assert_eq!(e10_3, 0.0);
        assert_eq!(e21_3, 0.0);
        assert_eq!(c3.n0, 60);
        assert_eq!(c3.n3, 24);

        // Constant 0-cochain lies in ker(d0), hence ker(L_0) to machine precision.
        let hs = HodgeStar::from_uniform_grid(&c3, 0.2, 0.3, 0.4);
        let l0 = c3.assemble_laplacian_0(&hs.star1, None).expect("L0");
        let ones = vec![1.0; c3.n0];
        let mut out = vec![0.0; c3.n0];
        l0.apply(&ones, &mut out).expect("apply L0");
        let max_err = out.iter().map(|v| v.abs()).fold(0.0, f64::max);
        assert!(max_err < 1e-13, "L0 * 1 = {max_err}");
    }

    #[test]
    fn simplicial_triangle_and_tet_meshes_satisfy_exact_de_rham() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ];
        let tris = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
        let c_tri = CellComplex::from_triangle_mesh(&pos[..4], &tris).expect("tri complex");
        let (e10, _) = c_tri.verify_de_rham_exactness().expect("tri exact");
        assert_eq!(e10, 0.0);

        let tets = [[0, 1, 2, 3], [1, 2, 3, 4]];
        let c_tet = CellComplex::from_tet_mesh(&pos, &tets).expect("tet complex");
        let (e10_t, e21_t) = c_tet.verify_de_rham_exactness().expect("tet exact");
        assert_eq!(e10_t, 0.0);
        assert_eq!(e21_t, 0.0);

        // Curl of gradient vanishes numerically for arbitrary smooth 0-cochain.
        let phi = [0.3, -1.2, 2.7, 0.5, -0.8];
        let mut grad = vec![0.0; c_tet.n1];
        let mut curl_grad = vec![0.0; c_tet.n2];
        c_tet.grad_0(&phi, &mut grad).expect("grad");
        c_tet.curl_1(&grad, &mut curl_grad).expect("curl");
        let max_cg = curl_grad.iter().map(|v| v.abs()).fold(0.0, f64::max);
        assert!(max_cg < 1e-15, "curl(grad(phi)) = {max_cg}");
    }

    #[test]
    fn hodge_star_from_uniform_grid_handles_anisotropic_3d_faces_and_edges() {
        let (nx, ny, nz) = (3usize, 4usize, 5usize);
        let (hx, hy, hz) = (0.2, 0.5, 1.25);
        let c = CellComplex::from_grid_3d(nx, ny, nz, hx, hy, hz).expect("3d grid");
        let hs = HodgeStar::from_uniform_grid(&c, hx, hy, hz);

        let vol = hx * hy * hz;
        assert!(hs.star0.iter().all(|&s| (s - vol).abs() < 1e-12));
        assert!(hs.star3.iter().all(|&s| (s - 1.0 / vol).abs() < 1e-12));

        let (nx1, ny1, nz1) = (nx - 1, ny - 1, nz - 1);
        let (nex, ney, nez) = (nx1 * ny * nz, nx * ny1 * nz, nx * ny * nz1);
        let (nfx, nfy, nfz) = (nx * ny1 * nz1, nx1 * ny * nz1, nx1 * ny1 * nz);

        // Edges: star1 = dual_area / primal_len
        for &w in &hs.star1[..nex] {
            assert!((w - (hy * hz) / hx).abs() < 1e-12, "ex star1 mismatch: {w}");
        }
        for &w in &hs.star1[nex..nex + ney] {
            assert!((w - (hx * hz) / hy).abs() < 1e-12, "ey star1 mismatch: {w}");
        }
        for &w in &hs.star1[nex + ney..nex + ney + nez] {
            assert!((w - (hx * hy) / hz).abs() < 1e-12, "ez star1 mismatch: {w}");
        }

        // Faces: star2 = dual_len / primal_area
        for &w in &hs.star2[..nfx] {
            assert!((w - hx / (hy * hz)).abs() < 1e-12, "fx star2 mismatch: {w}");
        }
        for &w in &hs.star2[nfx..nfx + nfy] {
            assert!((w - hy / (hx * hz)).abs() < 1e-12, "fy star2 mismatch: {w}");
        }
        for &w in &hs.star2[nfx + nfy..nfx + nfy + nfz] {
            assert!((w - hz / (hx * hy)).abs() < 1e-12, "fz star2 mismatch: {w}");
        }
    }
}
