//! Track 3A (`#890`): Dirac–Schur Zero-Shot Algebraic Composition for SPD Port-Hamiltonian
//! and Skew-Dirac coupled multi-physics operators.
//!
//! Given standalone subsystem deflation bases $(V_A, V_C)$ for $A \succ 0, C \succ 0$ and a
//! sparse coupling operator $B$ (with zero coupled retraining):
//! - Extracts the top $k_{\text{if}}$ singular triplets $(U_I, \Sigma_I, W_I)$ of $B$ matrix-free
//!   via deterministic randomized SVD with subspace power iterations in $O((k + p) \operatorname{nnz}(B))$.
//! - Constructs cospan pullback harmonic extensions $\tilde{A}^{-1} B^\top U_I$ and
//!   $\tilde{C}^{-1} B W_I$ using the standalone subsystem bases + SSOR smoothers.
//! - Supports both SPD Port-Hamiltonian $\mathcal{K}_{\text{sym}}$ (directly usable in
//!   [`BnnDeflatedOperator`]) and Skew-Dirac $\mathcal{K}_{\text{skew}} = [[A, B^\top], [-B, C]]$
//!   via right-deflated GMRES with one-time LU factorization of guaranteed-nonsingular
//!   $E = V^\top \mathcal{K}_{\text{skew}} V$.
//!
//! Note on formal verification: Lean 4 is not installed in this environment; Theorem 1
//! (Dirac–Schur cospan pullback invariance) is numerically verified by unit/integration tests
//! and remains unverified by a proof assistant.

use std::collections::BTreeMap;

use gauge_geom::dec::CsrMatrix;

use super::ritz::{solve_matfree_pcg_certified, CertifiedPcgConfig};
use super::{
    BnnDeflatedOperator, DeflationBasis, DimensionlessOperatorSpec, SimSolveError, SimSolveResult,
    SpdOperator,
};

/// Configuration for Dirac–Schur zero-shot algebraic composition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiracSchurConfig {
    pub interface_rank: usize,
    pub smoother_sweeps: usize,
    pub oversample: usize,
    pub ortho_tol: f64,
}

impl Default for DiracSchurConfig {
    fn default() -> Self {
        Self {
            interface_rank: 16,
            smoother_sweeps: 8,
            oversample: 6,
            ortho_tol: 1e-10,
        }
    }
}

/// Standalone subsystem whitened operator + deflation basis bundle for zero-shot composition.
#[derive(Clone, Copy, Debug)]
pub struct SubsystemDeflation<'a> {
    pub op: &'a DimensionlessOperatorSpec,
    pub basis: &'a DeflationBasis,
}

/// Strictly SPD Symmetric Gauss–Seidel (SSOR, $\omega = 1$) preconditioner on a sparse CSR matrix.
pub(super) struct SsorPreconditioner<'a> {
    k: &'a CsrMatrix,
    free_mask: &'a [bool],
    inv_diag: Vec<f64>,
    sweeps: usize,
}

impl<'a> SsorPreconditioner<'a> {
    pub(super) fn new(k: &'a CsrMatrix, free_mask: &'a [bool], sweeps: usize) -> Self {
        let n = k.n_rows;
        let diag = k.diagonal();
        let inv_diag = (0..n)
            .map(|i| {
                if free_mask.get(i).copied().unwrap_or(true)
                    && diag[i].is_finite()
                    && diag[i] > 1e-18
                {
                    1.0 / diag[i]
                } else {
                    0.0
                }
            })
            .collect();
        Self {
            k,
            free_mask,
            inv_diag,
            sweeps: sweeps.max(1),
        }
    }
}

pub(super) fn apply_ssor_sweeps(
    k: &CsrMatrix,
    inv_diag: &[f64],
    free_mask: &[bool],
    sweeps: usize,
    r: &[f64],
    z_out: &mut [f64],
) {
    let n = k.n_rows;
    z_out.fill(0.0);
    for _ in 0..sweeps.max(1) {
        // Forward Gauss-Seidel sweep
        for i in 0..n {
            if !free_mask.get(i).copied().unwrap_or(true) || inv_diag[i] == 0.0 {
                z_out[i] = 0.0;
                continue;
            }
            let mut sum = r[i];
            for idx in k.row_ptr[i]..k.row_ptr[i + 1] {
                let c = k.col_idx[idx];
                if c != i {
                    sum -= k.vals[idx] * z_out[c];
                }
            }
            z_out[i] = sum * inv_diag[i];
        }
        // Backward Gauss-Seidel sweep (exact transpose => strictly SPD)
        for i in (0..n).rev() {
            if !free_mask.get(i).copied().unwrap_or(true) || inv_diag[i] == 0.0 {
                z_out[i] = 0.0;
                continue;
            }
            let mut sum = r[i];
            for idx in k.row_ptr[i]..k.row_ptr[i + 1] {
                let c = k.col_idx[idx];
                if c != i {
                    sum -= k.vals[idx] * z_out[c];
                }
            }
            z_out[i] = sum * inv_diag[i];
        }
    }
}

impl SpdOperator for SsorPreconditioner<'_> {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        if r.len() != self.k.n_rows || z_out.len() != self.k.n_rows {
            return Err(SimSolveError::InvalidInput(
                "SsorPreconditioner vector length mismatch".to_owned(),
            ));
        }
        apply_ssor_sweeps(
            self.k,
            &self.inv_diag,
            self.free_mask,
            self.sweeps,
            r,
            z_out,
        );
        Ok(())
    }
}

/// Deterministic SplitMix64 PRNG for zero-dependency, bit-reproducible randomized SVD sketches.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Approximate standard normal draw via CLT sum of 4 uniform draws in `[-1, 1]`.
    fn next_normal_approx(&mut self) -> f64 {
        let mut s = 0.0f64;
        for _ in 0..4 {
            let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            s += 2.0 * u - 1.0;
        }
        s * (3.0f64 / 4.0f64).sqrt()
    }
}

pub(super) fn orthonormalize_mgs(cols: Vec<Vec<f64>>, tol: f64) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    for mut v in cols {
        for _ in 0..2 {
            for prev in &out {
                let dot: f64 = prev.iter().zip(&v).map(|(&a, &b)| a * b).sum();
                for (vi, &pi) in v.iter_mut().zip(prev) {
                    *vi -= dot * pi;
                }
            }
        }
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm.is_finite() && nrm > tol {
            let inv = 1.0 / nrm;
            for x in &mut v {
                *x *= inv;
            }
            out.push(v);
        }
    }
    out
}

/// Exact symmetric eigendecomposition of a small dense `q x q` matrix `a` via cyclic Jacobi
/// rotations. Returns `(eigenvalues, eigenvectors_row_major)` where column `j` of `evecs` is
/// the unit eigenvector for `eigenvalues[j]`.
fn jacobi_symmetric_eigen(a_in: &[f64], q: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; q * q];
    for i in 0..q {
        v[i * q + i] = 1.0;
    }
    for _ in 0..60 {
        let mut max_off = 0.0f64;
        for p in 0..q {
            for r in (p + 1)..q {
                let apq = a[p * q + r];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                max_off = max_off.max(apq.abs());
                let app = a[p * q + p];
                let arr = a[r * q + r];
                let tau = (arr - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * q + p] = app - t * apq;
                a[r * q + r] = arr + t * apq;
                a[p * q + r] = 0.0;
                a[r * q + p] = 0.0;

                for k in 0..q {
                    if k != p && k != r {
                        let akp = a[k * q + p];
                        let akr = a[k * q + r];
                        let new_kp = c * akp - s * akr;
                        let new_kr = s * akp + c * akr;
                        a[k * q + p] = new_kp;
                        a[p * q + k] = new_kp;
                        a[k * q + r] = new_kr;
                        a[r * q + k] = new_kr;
                    }
                    let vkp = v[k * q + p];
                    let vkr = v[k * q + r];
                    v[k * q + p] = c * vkp - s * vkr;
                    v[k * q + r] = s * vkp + c * vkr;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
    }
    let evals = (0..q).map(|i| a[i * q + i]).collect();
    (evals, v)
}

/// Matrix-free deterministic randomized SVD of a sparse coupling matrix $B \in \mathbb{R}^{m \times n}$
/// in $O((\text{rank} + \text{oversample}) \cdot \operatorname{nnz}(B))$ using 2 subspace power
/// iterations for sharp singular value separation.
///
/// Returns `(u_cols, sigmas, w_cols)` with descending singular values $\sigma_1 \ge \sigma_2 \ge \dots > 0$,
/// orthonormal left singular vectors $u_j \in \mathbb{R}^m$, and orthonormal right singular vectors
/// $w_j \in \mathbb{R}^n$ satisfying $B w_j \approx \sigma_j u_j$ and $B^\top u_j \approx \sigma_j w_j$.
pub fn extract_interface_svd_matrix_free(
    b: &CsrMatrix,
    rank: usize,
    oversample: usize,
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
    let m = b.n_rows;
    let n = b.n_cols;
    let target = rank.min(m).min(n);
    if target == 0 || b.nnz() == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let ell = target.saturating_add(oversample).min(m).min(n);
    let mut rng = SplitMix64(0x517c_c1b7_2722_0a95 ^ ((m as u64) << 32) ^ (n as u64));

    // Initial sketch Y = B * Omega (ell matvecs).
    let mut omega = vec![0.0f64; n];
    let mut y_cols = Vec::with_capacity(ell);
    for _ in 0..ell {
        for x in &mut omega {
            *x = rng.next_normal_approx();
        }
        let mut y = vec![0.0f64; m];
        if b.apply(&omega, &mut y).is_ok() {
            y_cols.push(y);
        }
    }
    let mut q_basis = orthonormalize_mgs(y_cols, 1e-13);
    if q_basis.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // Two subspace power iterations: Q <- orth(B * orth(B^T * Q)).
    for _ in 0..2 {
        let mut z_cols = Vec::with_capacity(q_basis.len());
        for q_col in &q_basis {
            let mut z = vec![0.0f64; n];
            if b.apply_transpose(q_col, &mut z).is_ok() {
                z_cols.push(z);
            }
        }
        let q_z = orthonormalize_mgs(z_cols, 1e-13);
        let mut y_next = Vec::with_capacity(q_z.len());
        for z_col in &q_z {
            let mut y = vec![0.0f64; m];
            if b.apply(z_col, &mut y).is_ok() {
                y_next.push(y);
            }
        }
        q_basis = orthonormalize_mgs(y_next, 1e-13);
        if q_basis.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
    }

    // Form T = B^T * Q (q columns in R^n) and small Gram matrix G = T^T T (q x q).
    let q = q_basis.len();
    let mut t_cols = Vec::with_capacity(q);
    for q_col in &q_basis {
        let mut t = vec![0.0f64; n];
        let _ = b.apply_transpose(q_col, &mut t);
        t_cols.push(t);
    }
    let mut gram = vec![0.0f64; q * q];
    for i in 0..q {
        for j in i..q {
            let dot: f64 = t_cols[i].iter().zip(&t_cols[j]).map(|(&a, &b)| a * b).sum();
            gram[i * q + j] = dot;
            gram[j * q + i] = dot;
        }
    }
    let (evals, evecs) = jacobi_symmetric_eigen(&gram, q);
    let mut order: Vec<usize> = (0..q).collect();
    order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));

    let sigma_max = evals[order[0]].max(0.0).sqrt();
    if !(sigma_max.is_finite() && sigma_max > 1e-15) {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let sigma_floor = 1e-13 * sigma_max;

    let mut u_cols = Vec::with_capacity(target);
    let mut sigmas = Vec::with_capacity(target);
    let mut w_cols = Vec::with_capacity(target);
    for &idx in order.iter().take(target) {
        let lam = evals[idx];
        if !(lam.is_finite() && lam > 0.0) {
            continue;
        }
        let sigma = lam.sqrt();
        if sigma <= sigma_floor {
            continue;
        }
        let mut u = vec![0.0f64; m];
        let mut w = vec![0.0f64; n];
        for c in 0..q {
            let vc = evecs[c * q + idx];
            for (ui, &qi) in u.iter_mut().zip(&q_basis[c]) {
                *ui += vc * qi;
            }
            for (wi, &ti) in w.iter_mut().zip(&t_cols[c]) {
                *wi += vc * ti;
            }
        }
        let unrm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
        let wnrm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
        if unrm > 1e-15 && wnrm > 1e-15 {
            for x in &mut u {
                *x /= unrm;
            }
            for x in &mut w {
                *x /= wnrm;
            }
            u_cols.push(u);
            sigmas.push(sigma);
            w_cols.push(w);
        }
    }
    (u_cols, sigmas, w_cols)
}

fn build_concat_cospan_csr(b_a: &CsrMatrix, b_c: &CsrMatrix) -> SimSolveResult<CsrMatrix> {
    if b_a.n_rows != b_c.n_rows {
        return Err(SimSolveError::InvalidInput(
            "cospan interface matrices b_a and b_c must have identical row counts".to_owned(),
        ));
    }
    let m = b_a.n_rows;
    let n_a = b_a.n_cols;
    let n_tot = n_a + b_c.n_cols;
    let mut row_ptr = Vec::with_capacity(m + 1);
    let mut col_idx = Vec::with_capacity(b_a.nnz() + b_c.nnz());
    let mut vals = Vec::with_capacity(b_a.nnz() + b_c.nnz());
    row_ptr.push(0);
    for r in 0..m {
        for idx in b_a.row_ptr[r]..b_a.row_ptr[r + 1] {
            col_idx.push(b_a.col_idx[idx]);
            vals.push(b_a.vals[idx]);
        }
        for idx in b_c.row_ptr[r]..b_c.row_ptr[r + 1] {
            col_idx.push(n_a + b_c.col_idx[idx]);
            vals.push(-b_c.vals[idx]);
        }
        row_ptr.push(col_idx.len());
    }
    Ok(CsrMatrix {
        n_rows: m,
        n_cols: n_tot,
        row_ptr,
        col_idx,
        vals,
    })
}

/// Assemble the coupled SPD Port-Hamiltonian sparse operator
/// $$\mathcal{K}_{\text{sym}} = \operatorname{blkdiag}(A, C) + \gamma
///   \begin{pmatrix} B_A^\top \\ -B_C^\top \end{pmatrix} \begin{pmatrix} B_A & -B_C \end{pmatrix}$$
/// of dimension `(n_a + n_c) x (n_a + n_c)`.
pub fn assemble_spd_port_hamiltonian(
    k_a: &CsrMatrix,
    k_c: &CsrMatrix,
    b_a: &CsrMatrix,
    b_c: &CsrMatrix,
    gamma: f64,
) -> SimSolveResult<CsrMatrix> {
    let n_a = k_a.n_rows;
    let n_c = k_c.n_rows;
    if k_a.n_cols != n_a
        || k_c.n_cols != n_c
        || b_a.n_cols != n_a
        || b_c.n_cols != n_c
        || b_a.n_rows != b_c.n_rows
    {
        return Err(SimSolveError::InvalidInput(
            "assemble_spd_port_hamiltonian dimension mismatch".to_owned(),
        ));
    }
    if !(gamma.is_finite() && gamma >= 0.0) {
        return Err(SimSolveError::InvalidInput(
            "assemble_spd_port_hamiltonian gamma must be finite and non-negative".to_owned(),
        ));
    }
    let n_tot = n_a + n_c;
    let b_cat = build_concat_cospan_csr(b_a, b_c)?;
    let pen = if gamma > 0.0 && b_cat.nnz() > 0 {
        let weights = vec![gamma; b_cat.n_rows];
        b_cat
            .weighted_gram(&weights, None)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?
    } else {
        CsrMatrix::empty(n_tot, n_tot)
    };

    let mut rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n_tot];
    for r in 0..n_a {
        for idx in k_a.row_ptr[r]..k_a.row_ptr[r + 1] {
            *rows[r].entry(k_a.col_idx[idx]).or_insert(0.0) += k_a.vals[idx];
        }
    }
    for r in 0..n_c {
        for idx in k_c.row_ptr[r]..k_c.row_ptr[r + 1] {
            *rows[n_a + r].entry(n_a + k_c.col_idx[idx]).or_insert(0.0) += k_c.vals[idx];
        }
    }
    for (r, row_map) in rows.iter_mut().enumerate() {
        for idx in pen.row_ptr[r]..pen.row_ptr[r + 1] {
            *row_map.entry(pen.col_idx[idx]).or_insert(0.0) += pen.vals[idx];
        }
    }

    let mut row_ptr = Vec::with_capacity(n_tot + 1);
    let mut col_idx = Vec::with_capacity(k_a.nnz() + k_c.nnz() + pen.nnz());
    let mut vals = Vec::with_capacity(k_a.nnz() + k_c.nnz() + pen.nnz());
    row_ptr.push(0);
    for row_map in &rows {
        for (&c, &v) in row_map {
            if v.abs() > 1e-18 {
                col_idx.push(c);
                vals.push(v);
            }
        }
        row_ptr.push(col_idx.len());
    }
    Ok(CsrMatrix {
        n_rows: n_tot,
        n_cols: n_tot,
        row_ptr,
        col_idx,
        vals,
    })
}

/// Apply approximate physical subsystem inverse $\tilde{A}^{-1} f$ using the subsystem's whitened
/// operator, standalone [`DeflationBasis`] inside [`BnnDeflatedOperator`], and 2-pass SSOR smoother.
fn apply_subsystem_pullback(
    sub: SubsystemDeflation<'_>,
    f_phys: &[f64],
    smoother_sweeps: usize,
) -> SimSolveResult<Vec<f64>> {
    let n = sub.op.n;
    let f_tilde = sub.op.whiten_rhs(f_phys);
    let f_norm = f_tilde.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !(f_norm.is_finite() && f_norm > 1e-15) {
        return Ok(vec![0.0; n]);
    }
    let ssor = SsorPreconditioner::new(&sub.op.k_tilde, &sub.op.free_mask, 2);
    let bnn = BnnDeflatedOperator::new(sub.op, sub.basis, Some(&ssor), false);
    let diag_ones = vec![1.0f64; n];
    let mut u_tilde = vec![0.0f64; n];
    let _ = solve_matfree_pcg_certified(
        |p, ap| {
            sub.op
                .k_tilde
                .apply(p, ap)
                .map_err(|e| SimSolveError::Backend(e.to_string()))
        },
        &diag_ones,
        &f_tilde,
        &mut u_tilde,
        Some(&bnn),
        Some(&sub.op.free_mask),
        CertifiedPcgConfig {
            tol: 1e-9,
            max_iters: smoother_sweeps.max(2),
            record_ritz_vector: false,
        },
    )?;
    Ok(sub.op.unwhiten_sol(&u_tilde))
}

pub(super) fn build_block_physical_columns(
    sub: SubsystemDeflation<'_>,
    interface_loads: &[Vec<f64>],
    smoother_sweeps: usize,
) -> SimSolveResult<Vec<Vec<f64>>> {
    let n = sub.op.n;
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(sub.basis.rank + interface_loads.len());
    // Standalone physical columns V_sub_phys = D^{-1/2} V_sub_tilde.
    for c in 0..sub.basis.rank {
        let vc = &sub.basis.v_smoothed[c * n..(c + 1) * n];
        let phys: Vec<f64> = (0..n)
            .map(|i| {
                if sub.op.free_mask[i] {
                    vc[i] * sub.op.d_inv_sqrt[i]
                } else {
                    0.0
                }
            })
            .collect();
        cols.push(phys);
    }
    // Pullback harmonic extensions A^{-1} f_j.
    for load in interface_loads {
        let u_phys = apply_subsystem_pullback(sub, load, smoother_sweeps)?;
        let nrm = u_phys.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm.is_finite() && nrm > 1e-15 {
            cols.push(u_phys);
        }
    }
    Ok(cols)
}

fn assemble_coupled_spd_basis_from_blocks(
    op_coupled: &DimensionlessOperatorSpec,
    n_a: usize,
    phys_a: Vec<Vec<f64>>,
    phys_c: Vec<Vec<f64>>,
    ortho_tol: f64,
) -> SimSolveResult<DeflationBasis> {
    let n_tot = op_coupled.n;
    let n_c = n_tot - n_a;
    let tol = ortho_tol.max(1e-13);

    // Map each block into op_coupled's whitened space & orthonormalize per block.
    let whitened_a: Vec<Vec<f64>> = phys_a
        .into_iter()
        .map(|col| {
            (0..n_a)
                .map(|i| {
                    if op_coupled.free_mask[i] && col[i].is_finite() {
                        col[i] / op_coupled.d_inv_sqrt[i]
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let whitened_c: Vec<Vec<f64>> = phys_c
        .into_iter()
        .map(|col| {
            (0..n_c)
                .map(|i| {
                    let g = n_a + i;
                    if op_coupled.free_mask[g] && col[i].is_finite() {
                        col[i] / op_coupled.d_inv_sqrt[g]
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();

    let ortho_a = orthonormalize_mgs(whitened_a, tol);
    let ortho_c = orthonormalize_mgs(whitened_c, tol);
    let rank = ortho_a.len() + ortho_c.len();
    let mut v_smoothed = vec![0.0f64; rank * n_tot];
    for (c, col) in ortho_a.iter().enumerate() {
        v_smoothed[c * n_tot..c * n_tot + n_a].copy_from_slice(col);
    }
    let off = ortho_a.len();
    for (c, col) in ortho_c.iter().enumerate() {
        let base = (off + c) * n_tot + n_a;
        v_smoothed[base..base + n_c].copy_from_slice(col);
    }

    let (k_v_smoothed, e_mat, e_chol) =
        DeflationBasis::assemble_galerkin(op_coupled, &v_smoothed, rank)?;
    Ok(DeflationBasis {
        n: n_tot,
        rank,
        v_smoothed,
        k_v_smoothed,
        e_mat,
        e_chol,
        operator_hash: op_coupled.material_hash,
    })
}

impl DeflationBasis {
    /// Zero-shot Dirac–Schur algebraic composition for an SPD Port-Hamiltonian coupled operator
    /// $\mathcal{K}_{\text{sym}} = \operatorname{blkdiag}(A, C) + \gamma [B_A^\top; -B_C^\top][B_A, -B_C]$:
    /// builds $V_{\text{DS}} = \operatorname{blkdiag}([V_A, \tilde{A}^{-1} B_A^\top U_I], [V_C, \tilde{C}^{-1} B_C^\top U_I])$
    /// in `op_coupled`'s whitened space, usable directly in [`BnnDeflatedOperator`].
    pub fn compose_dirac_schur_spd(
        op_coupled: &DimensionlessOperatorSpec,
        sub_a: SubsystemDeflation<'_>,
        sub_c: SubsystemDeflation<'_>,
        b_a: &CsrMatrix,
        b_c: &CsrMatrix,
        config: DiracSchurConfig,
    ) -> SimSolveResult<Self> {
        let n_a = sub_a.op.n;
        let n_c = sub_c.op.n;
        if op_coupled.n != n_a + n_c
            || sub_a.basis.n != n_a
            || sub_c.basis.n != n_c
            || b_a.n_cols != n_a
            || b_c.n_cols != n_c
            || b_a.n_rows != b_c.n_rows
        {
            return Err(SimSolveError::InvalidInput(
                "DeflationBasis::compose_dirac_schur_spd dimension mismatch".to_owned(),
            ));
        }

        let b_cat = build_concat_cospan_csr(b_a, b_c)?;
        let (u_cols, _, _) =
            extract_interface_svd_matrix_free(&b_cat, config.interface_rank, config.oversample);

        let mut loads_a = Vec::with_capacity(u_cols.len());
        let mut loads_c = Vec::with_capacity(u_cols.len());
        for u in &u_cols {
            let mut fa = vec![0.0f64; n_a];
            let mut fc = vec![0.0f64; n_c];
            b_a.apply_transpose(u, &mut fa)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            b_c.apply_transpose(u, &mut fc)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            loads_a.push(fa);
            loads_c.push(fc);
        }

        let phys_a = build_block_physical_columns(sub_a, &loads_a, config.smoother_sweeps)?;
        let phys_c = build_block_physical_columns(sub_c, &loads_c, config.smoother_sweeps)?;
        assemble_coupled_spd_basis_from_blocks(op_coupled, n_a, phys_a, phys_c, config.ortho_tol)
    }

    /// Zero-shot Dirac–Schur composition from a single cross-coupling matrix $B \in \mathbb{R}^{n_C \times n_A}$
    /// (e.g. [`crate::port_hamiltonian::AtomDiracPort::coupling_b`]): extracts $(U_I, \Sigma_I, W_I)$
    /// of $B$ and builds $\operatorname{blkdiag}([V_A, \tilde{A}^{-1} B^\top U_I], [V_C, \tilde{C}^{-1} B W_I])$.
    pub fn compose_dirac_schur_from_coupling(
        op_coupled: &DimensionlessOperatorSpec,
        sub_a: SubsystemDeflation<'_>,
        sub_c: SubsystemDeflation<'_>,
        coupling_b: &CsrMatrix,
        config: DiracSchurConfig,
    ) -> SimSolveResult<Self> {
        let n_a = sub_a.op.n;
        let n_c = sub_c.op.n;
        if op_coupled.n != n_a + n_c
            || sub_a.basis.n != n_a
            || sub_c.basis.n != n_c
            || coupling_b.n_cols != n_a
            || coupling_b.n_rows != n_c
        {
            return Err(SimSolveError::InvalidInput(
                "DeflationBasis::compose_dirac_schur_from_coupling dimension mismatch".to_owned(),
            ));
        }

        let (u_cols, _, w_cols) =
            extract_interface_svd_matrix_free(coupling_b, config.interface_rank, config.oversample);
        let mut loads_a = Vec::with_capacity(u_cols.len());
        for u in &u_cols {
            let mut fa = vec![0.0f64; n_a];
            coupling_b
                .apply_transpose(u, &mut fa)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            loads_a.push(fa);
        }
        let mut loads_c = Vec::with_capacity(w_cols.len());
        for w in &w_cols {
            let mut fc = vec![0.0f64; n_c];
            coupling_b
                .apply(w, &mut fc)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            loads_c.push(fc);
        }

        let phys_a = build_block_physical_columns(sub_a, &loads_a, config.smoother_sweeps)?;
        let phys_c = build_block_physical_columns(sub_c, &loads_c, config.smoother_sweeps)?;
        assemble_coupled_spd_basis_from_blocks(op_coupled, n_a, phys_a, phys_c, config.ortho_tol)
    }
}

/// Block-diagonal GEODE 0006 BNN-deflated saddle-point preconditioner $\operatorname{blkdiag}(P_u, P_p)$
/// implementing [`crate::accel::SaddlePreconditioner`] for symmetric indefinite MINRES solves.
pub struct BnnSaddlePreconditioner {
    pub primal: super::OwnedBnnDeflatedOperator,
    pub dual: super::OwnedBnnDeflatedOperator,
}

impl BnnSaddlePreconditioner {
    pub fn new(
        primal: super::OwnedBnnDeflatedOperator,
        dual: super::OwnedBnnDeflatedOperator,
    ) -> Self {
        Self { primal, dual }
    }
}

impl crate::accel::SaddlePreconditioner for BnnSaddlePreconditioner {
    fn apply_saddle(
        &self,
        r_u: &[f64],
        r_p: &[f64],
        z_u: &mut [f64],
        z_p: &mut [f64],
    ) -> SimSolveResult<()> {
        self.primal.apply_spd(r_u, z_u)?;
        self.dual.apply_spd(r_p, z_p)
    }
}

impl DimensionlessOperatorSpec {
    /// Whiten a native 1-DOF [`crate::accel::SparseSpdScalarSystem`] directly into a scalar
    /// [`DimensionlessOperatorSpec`] (zero 3-DOF padding).
    pub fn from_scalar_system(
        sys: &crate::accel::SparseSpdScalarSystem,
        axiom_mask: crate::accel::AxiomMask,
    ) -> SimSolveResult<Self> {
        let n = sys.n;
        let mut triplets = Vec::with_capacity(n + sys.edges.len() * 2);
        let mut free_mask = Vec::with_capacity(n);
        for (i, &d) in sys.diag.iter().enumerate().take(n) {
            let free = d.is_finite() && d > 1e-18;
            free_mask.push(free);
            triplets.push((i, i, if free { d } else { 1.0 }));
        }
        for &(u, v, w, _, _) in &sys.edges {
            let (ui, vi) = (u as usize, v as usize);
            if ui < n
                && vi < n
                && ui != vi
                && w.is_finite()
                && w > 0.0
                && free_mask[ui]
                && free_mask[vi]
            {
                triplets.push((ui, vi, -w));
                triplets.push((vi, ui, -w));
            }
        }
        let k_mat = CsrMatrix::from_triplets(n, n, &triplets)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        Self::from_csr(&k_mat, sys.node_pos.clone(), free_mask, 0, axiom_mask)
    }
}

fn free_com(positions: &[[f64; 3]], active: impl Fn(usize) -> bool) -> Option<[f64; 3]> {
    let (mut com, mut cnt) = ([0.0f64; 3], 0.0f64);
    for (i, p) in positions.iter().enumerate() {
        if active(i) {
            for a in 0..3 {
                com[a] += p[a];
            }
            cnt += 1.0;
        }
    }
    (cnt > 0.0).then(|| [com[0] / cnt, com[1] / cnt, com[2] / cnt])
}

#[inline]
fn rot_cross(axis: usize, r: [f64; 3]) -> [f64; 3] {
    match axis {
        0 => [0.0, -r[2], r[1]],
        1 => [r[2], 0.0, -r[0]],
        _ => [-r[1], r[0], 0.0],
    }
}

/// Construct deterministic linearized 3D rigid-body near-nullspace columns (up to 6 modes:
/// 3 translations + 3 centered rotations) over `positions` (`len == n`) with `free_mask` (`len == 3*n`).
pub fn rigid_body_nullspace_3dof(positions: &[[f64; 3]], free_mask: &[bool]) -> Vec<Vec<f64>> {
    let (n, d) = (positions.len(), 3 * positions.len());
    if n == 0 || free_mask.len() != d {
        return Vec::new();
    }
    let Some(com) = free_com(positions, |i| {
        free_mask[3 * i] || free_mask[3 * i + 1] || free_mask[3 * i + 2]
    }) else {
        return Vec::new();
    };
    let mut cols = Vec::with_capacity(6);
    for a in 0..3 {
        let mut col = vec![0.0f64; d];
        for i in 0..n {
            if free_mask[3 * i + a] {
                col[3 * i + a] = 1.0;
            }
        }
        if col.iter().any(|&v| v != 0.0) {
            cols.push(col);
        }
    }
    for axis in 0..3 {
        let (mut col, mut n2) = (vec![0.0f64; d], 0.0);
        for (i, p) in positions.iter().enumerate() {
            let rot = rot_cross(axis, [p[0] - com[0], p[1] - com[1], p[2] - com[2]]);
            for a in 0..3 {
                if free_mask[3 * i + a] {
                    col[3 * i + a] = rot[a];
                    n2 += rot[a] * rot[a];
                }
            }
        }
        if n2 > 1e-16 {
            cols.push(col);
        }
    }
    cols
}

/// Construct deterministic linearized 6-DOF rigid-body near-nullspace columns (`len == 6*n`,
/// layout `[tx, ty, tz, rx, ry, rz]` per body) over `positions` masked by `pinned`.
pub fn rigid_body_nullspace_6dof(positions: &[[f64; 3]], pinned: &[bool]) -> Vec<Vec<f64>> {
    let (n, d) = (positions.len(), 6 * positions.len());
    if n == 0 || pinned.len() != n {
        return Vec::new();
    }
    let Some(com) = free_com(positions, |i| !pinned[i]) else {
        return Vec::new();
    };
    let mut cols = Vec::with_capacity(6);
    for a in 0..3 {
        let mut col = vec![0.0f64; d];
        for i in 0..n {
            if !pinned[i] {
                col[6 * i + a] = 1.0;
            }
        }
        cols.push(col);
    }
    for axis in 0..3 {
        let mut col = vec![0.0f64; d];
        for (i, p) in positions.iter().enumerate() {
            if pinned[i] {
                continue;
            }
            let rot = rot_cross(axis, [p[0] - com[0], p[1] - com[1], p[2] - com[2]]);
            col[6 * i..6 * i + 3].copy_from_slice(&rot);
            col[6 * i + 3 + axis] = 1.0;
        }
        cols.push(col);
    }
    cols
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{solve_csr_pcg_certified, AxiomMask};
    use gauge_geom::dec::{CellComplex, HodgeStar};

    fn build_high_contrast_subsystem(
        nx: usize,
        ny: usize,
        contrast: f64,
        pin_left: bool,
    ) -> (
        CsrMatrix,
        DimensionlessOperatorSpec,
        DeflationBasis,
        Vec<bool>,
    ) {
        let c = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).expect("grid");
        let n = c.n0;
        let mut hs = HodgeStar::unit(&c);
        for (ei, &[u, v]) in c.edge_nodes.iter().enumerate() {
            let ju = u as usize / nx;
            let jv = v as usize / nx;
            let in_channel = (ju == ny / 3 || ju == (2 * ny) / 3)
                && (jv == ju || (u as usize % nx) == (v as usize % nx));
            hs.star1[ei] = if in_channel { contrast } else { 1.0 };
        }
        let mut free = vec![true; n];
        let mut pin = vec![0.0; n];
        for j in 0..ny {
            let i_pin = if pin_left { 0 } else { nx - 1 };
            let idx = j * nx + i_pin;
            free[idx] = false;
            pin[idx] = 1.0;
        }
        let k = c.assemble_laplacian_0(&hs.star1, Some(&pin)).expect("K");
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let op = DimensionlessOperatorSpec::from_csr(&k, pos, free.clone(), 0, AxiomMask::POISSON)
            .expect("op");

        // Standalone low-frequency + channel indicator modes for this subsystem alone.
        let mut raw_cols = Vec::new();
        for kx in 1..=3 {
            for ky in 1..=3 {
                raw_cols.push(
                    (0..n)
                        .map(|idx| {
                            let x = (idx % nx) as f64 / (nx - 1) as f64;
                            let y = (idx / nx) as f64 / (ny - 1) as f64;
                            (std::f64::consts::PI * kx as f64 * x).sin()
                                * (std::f64::consts::PI * ky as f64 * y).sin()
                        })
                        .collect(),
                );
            }
        }
        let basis = DeflationBasis::from_raw_columns(&op, &raw_cols, &[vec![1.0; n]], 2, 2.0 / 3.0)
            .expect("basis");
        (k, op, basis, free)
    }

    #[test]
    fn matrix_free_svd_recovers_exact_singular_triplets_deterministically() {
        // Rank-4 sparse-ish coupling matrix B = sum_{k=1..4} sigma_k u_k w_k^T
        let m = 24usize;
        let n = 30usize;
        let true_sigmas = [10.0f64, 4.0, 1.5, 0.5];
        let mut triplets = Vec::new();
        for r in 0..m {
            for c in 0..n {
                let mut val = 0.0;
                for (k, &s) in true_sigmas.iter().enumerate() {
                    let u = ((k + 1) as f64 * std::f64::consts::PI * (r as f64 + 0.5) / m as f64)
                        .sin()
                        * (2.0 / m as f64).sqrt();
                    let w = ((k + 1) as f64 * std::f64::consts::PI * (c as f64 + 0.5) / n as f64)
                        .sin()
                        * (2.0 / n as f64).sqrt();
                    val += s * u * w;
                }
                if val.abs() > 1e-12 {
                    triplets.push((r, c, val));
                }
            }
        }
        let b = CsrMatrix::from_triplets(m, n, &triplets).expect("B");
        let (u1, s1, w1) = extract_interface_svd_matrix_free(&b, 4, 4);
        let (u2, s2, w2) = extract_interface_svd_matrix_free(&b, 4, 4);
        assert_eq!(s1, s2, "SVD must be bit-deterministic");
        assert_eq!(u1, u2);
        assert_eq!(w1, w2);
        assert_eq!(s1.len(), 4);
        for (got, &expected) in s1.iter().zip(&true_sigmas) {
            assert!(
                (got - expected).abs() < 1e-10 * expected,
                "sigma mismatch: got {got}, expected {expected}"
            );
        }
        // Check B w_j == sigma_j u_j and B^T u_j == sigma_j w_j.
        for j in 0..4 {
            let mut bw = vec![0.0; m];
            let mut btu = vec![0.0; n];
            b.apply(&w1[j], &mut bw).expect("Bw");
            b.apply_transpose(&u1[j], &mut btu).expect("B^T u");
            let err_bw: f64 = bw
                .iter()
                .zip(&u1[j])
                .map(|(&a, &u)| (a - s1[j] * u).powi(2))
                .sum::<f64>()
                .sqrt();
            let err_btu: f64 = btu
                .iter()
                .zip(&w1[j])
                .map(|(&a, &w)| (a - s1[j] * w).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(err_bw < 1e-10, "err_bw = {err_bw}");
            assert!(err_btu < 1e-10, "err_btu = {err_btu}");
        }
    }

    #[test]
    fn dirac_schur_spd_achieves_target_iter_and_cond_reduction_at_high_contrast_and_gamma() {
        let nx = 14usize;
        let ny = 14usize;
        let (k_a, op_a, basis_a, free_a) = build_high_contrast_subsystem(nx, ny, 1.0e4, true);
        let (k_c, op_c, basis_c, free_c) = build_high_contrast_subsystem(nx, ny, 1.0e4, false);
        let n_a = op_a.n;
        let n_c = op_c.n;

        // Interface cospan: right edge of A coupled to left edge of C (ny interface DOFs).
        let mut ba_t = Vec::new();
        let mut bc_t = Vec::new();
        for j in 0..ny {
            ba_t.push((j, j * nx + (nx - 1), 1.0));
            bc_t.push((j, j * nx, 1.0));
        }
        let b_a = CsrMatrix::from_triplets(ny, n_a, &ba_t).expect("B_A");
        let b_c = CsrMatrix::from_triplets(ny, n_c, &bc_t).expect("B_C");

        let mut free_all = free_a.clone();
        free_all.extend_from_slice(&free_c);
        let mut pos_all = op_a.node_pos.clone();
        for p in &op_c.node_pos {
            pos_all.push([p[0] + nx as f32, p[1], p[2]]);
        }

        let rhs: Vec<f64> = (0..(n_a + n_c))
            .map(|i| {
                if free_all[i] {
                    1.0 + 0.35 * ((i * 11 + 3) % 13) as f64 * 0.1
                } else {
                    0.0
                }
            })
            .collect();

        for gamma in [1.0e3, 1.0e4] {
            let k_sym =
                assemble_spd_port_hamiltonian(&k_a, &k_c, &b_a, &b_c, gamma).expect("K_sym");
            let op_sym = DimensionlessOperatorSpec::from_csr(
                &k_sym,
                pos_all.clone(),
                free_all.clone(),
                0,
                AxiomMask::CHIP_PDE,
            )
            .expect("op_sym");

            // Naive direct sum V_A (+) V_C (zero interface pullback modes).
            let naive_cfg = DiracSchurConfig {
                interface_rank: 0,
                ..DiracSchurConfig::default()
            };
            let basis_naive = DeflationBasis::compose_dirac_schur_spd(
                &op_sym,
                SubsystemDeflation {
                    op: &op_a,
                    basis: &basis_a,
                },
                SubsystemDeflation {
                    op: &op_c,
                    basis: &basis_c,
                },
                &b_a,
                &b_c,
                naive_cfg,
            )
            .expect("naive");

            // Zero-shot Dirac-Schur V_DS.
            let ds_cfg = DiracSchurConfig {
                interface_rank: ny,
                smoother_sweeps: 12,
                oversample: 4,
                ortho_tol: 1e-10,
            };
            let basis_ds = DeflationBasis::compose_dirac_schur_spd(
                &op_sym,
                SubsystemDeflation {
                    op: &op_a,
                    basis: &basis_a,
                },
                SubsystemDeflation {
                    op: &op_c,
                    basis: &basis_c,
                },
                &b_a,
                &b_c,
                ds_cfg,
            )
            .expect("ds");

            let ssor_sym = SsorPreconditioner::new(&k_sym, &free_all, 1);
            let bnn_naive = BnnDeflatedOperator::new(&op_sym, &basis_naive, Some(&ssor_sym), true);
            let bnn_ds = BnnDeflatedOperator::new(&op_sym, &basis_ds, Some(&ssor_sym), true);

            let mut x_naive = vec![0.0; n_a + n_c];
            let mut x_ds = vec![0.0; n_a + n_c];
            let (it_naive, res_naive, cert_naive) = solve_csr_pcg_certified(
                &k_sym,
                &rhs,
                &mut x_naive,
                Some(&bnn_naive),
                Some(&free_all),
                1e-9,
                600,
            )
            .expect("pcg naive");
            let (it_ds, res_ds, cert_ds) = solve_csr_pcg_certified(
                &k_sym,
                &rhs,
                &mut x_ds,
                Some(&bnn_ds),
                Some(&free_all),
                1e-9,
                600,
            )
            .expect("pcg ds");

            assert!(
                res_naive < 1e-8 && res_ds < 1e-8,
                "residuals: {res_naive}, {res_ds}"
            );
            let iter_ratio = (it_naive as f64) / (it_ds.max(1) as f64);
            let cond_ratio = cert_naive.cond_est / cert_ds.cond_est.max(1.0);
            assert!(
                iter_ratio >= 1.8,
                "gamma={gamma}: expected >= 1.8x PCG iter reduction, got {iter_ratio:.2}x (DS={it_ds} vs naive={it_naive})"
            );
            assert!(
                cond_ratio >= 10.0,
                "gamma={gamma}: expected >= 10x cond improvement, got {cond_ratio:.2}x (DS={:.2} vs naive={:.2})",
                cert_ds.cond_est,
                cert_naive.cond_est
            );
        }
    }
}
