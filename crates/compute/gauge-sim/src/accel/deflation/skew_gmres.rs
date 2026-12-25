//! Track 3A (`#890`): Skew-Dirac right-deflated restarted GMRES solver with one-time LU
//! factorization of the guaranteed-nonsingular positive-real Galerkin matrix
//! $E = V^\top \mathcal{K}_{\text{skew}} V$.
//!
//! Note on formal verification: Lean 4 is not installed in this environment; Theorem 1
//! (Dirac–Schur cospan pullback invariance) is numerically verified by unit/integration tests
//! and remains unverified by a proof assistant.

use gauge_geom::dec::CsrMatrix;

use super::dirac_schur::{
    apply_ssor_sweeps, build_block_physical_columns, extract_interface_svd_matrix_free,
    orthonormalize_mgs, DiracSchurConfig, SubsystemDeflation,
};
use super::{SimSolveError, SimSolveResult};

/// Dense LU factorization with partial pivoting for nonsymmetric positive-real Galerkin $E = V^\top \mathcal{K} V$.
#[derive(Clone, Debug)]
struct DenseLu {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
    min_pivot: f64,
}

impl DenseLu {
    fn factor(mat: &[f64], n: usize) -> Option<Self> {
        if n == 0 || mat.len() != n * n {
            return Some(Self {
                n: 0,
                lu: Vec::new(),
                piv: Vec::new(),
                min_pivot: 1.0,
            });
        }
        let mut lu = mat.to_vec();
        let mut piv: Vec<usize> = (0..n).collect();
        let mut min_pivot = f64::INFINITY;
        for k in 0..n {
            let mut p_row = k;
            let mut max_abs = lu[k * n + k].abs();
            for i in (k + 1)..n {
                let v = lu[i * n + k].abs();
                if v > max_abs {
                    max_abs = v;
                    p_row = i;
                }
            }
            if !(max_abs.is_finite() && max_abs > 1e-18) {
                return None;
            }
            min_pivot = min_pivot.min(max_abs);
            if p_row != k {
                for j in 0..n {
                    lu.swap(k * n + j, p_row * n + j);
                }
                piv.swap(k, p_row);
            }
            let pivot = lu[k * n + k];
            for i in (k + 1)..n {
                let mult = lu[i * n + k] / pivot;
                lu[i * n + k] = mult;
                for j in (k + 1)..n {
                    lu[i * n + j] -= mult * lu[k * n + j];
                }
            }
        }
        Some(Self {
            n,
            lu,
            piv,
            min_pivot,
        })
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.n;
        if n == 0 {
            return Vec::new();
        }
        let mut x: Vec<f64> = self.piv.iter().map(|&p| rhs[p]).collect();
        for i in 0..n {
            let mut sum = x[i];
            for k in 0..i {
                sum -= self.lu[i * n + k] * x[k];
            }
            x[i] = sum;
        }
        for i in (0..n).rev() {
            let mut sum = x[i];
            for k in (i + 1)..n {
                sum -= self.lu[i * n + k] * x[k];
            }
            x[i] = sum / self.lu[i * n + i];
        }
        x
    }
}

/// Convergence report returned by [`SkewDiracDeflatedGmres::solve`] and
/// [`solve_skew_dirac_deflated_gmres`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkewDiracGmresResult {
    pub iters: usize,
    pub rel_res: f64,
    pub converged: bool,
    pub basis_rank: usize,
    pub galerkin_min_pivot: f64,
}

/// Configuration for [`solve_skew_dirac_deflated_gmres`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkewDiracSolveConfig {
    pub dirac: DiracSchurConfig,
    pub tol: f64,
    pub max_iters: usize,
    pub restart: usize,
}

impl Default for SkewDiracSolveConfig {
    fn default() -> Self {
        Self {
            dirac: DiracSchurConfig::default(),
            tol: 1e-9,
            max_iters: 300,
            restart: 60,
        }
    }
}

/// Borrowed descriptor of a skew-Dirac coupled system $\mathcal{K}_{\text{skew}} = [[A, B^\top], [-B, C]]$.
pub struct SkewDiracSystem<'a> {
    pub k_a: &'a CsrMatrix,
    pub sub_a: SubsystemDeflation<'a>,
    pub k_c: &'a CsrMatrix,
    pub sub_c: SubsystemDeflation<'a>,
    pub coupling_b: &'a CsrMatrix,
}

/// Precomputed right-deflated GMRES solver for skew-Dirac coupled systems
/// $$\mathcal{K}_{\text{skew}} = \begin{pmatrix} A & B^\top \\ -B & C \end{pmatrix}$$
/// with one-time LU factorization of guaranteed-nonsingular Galerkin $E = V^\top \mathcal{K}_{\text{skew}} V$.
#[derive(Clone, Debug)]
pub struct SkewDiracDeflatedGmres {
    n_a: usize,
    n_c: usize,
    k_a: CsrMatrix,
    k_c: CsrMatrix,
    coupling_b: CsrMatrix,
    free_a: Vec<bool>,
    free_c: Vec<bool>,
    inv_diag_a: Vec<f64>,
    inv_diag_c: Vec<f64>,
    rank: usize,
    /// Orthonormal block-diagonal basis columns $V \in \mathbb{R}^{N \times r}$ (`rank * N`).
    v_basis: Vec<f64>,
    /// Precomputed $W = \mathcal{K}_{\text{skew}} V$ (`rank * N`).
    kv_basis: Vec<f64>,
    /// Precomputed $W_T = \mathcal{K}_{\text{skew}}^\top V$ (`rank * N`).
    ktv_basis: Vec<f64>,
    e_lu: DenseLu,
}

impl SkewDiracDeflatedGmres {
    /// Construct a right-deflated GMRES solver via zero-shot Dirac–Schur composition and one-time
    /// LU factorization of $E = V^\top \mathcal{K}_{\text{skew}} V$.
    pub fn new(
        k_a: CsrMatrix,
        sub_a: SubsystemDeflation<'_>,
        k_c: CsrMatrix,
        sub_c: SubsystemDeflation<'_>,
        coupling_b: CsrMatrix,
        config: DiracSchurConfig,
    ) -> SimSolveResult<Self> {
        let n_a = k_a.n_rows;
        let n_c = k_c.n_rows;
        if k_a.n_cols != n_a
            || k_c.n_cols != n_c
            || sub_a.op.n != n_a
            || sub_a.basis.n != n_a
            || sub_c.op.n != n_c
            || sub_c.basis.n != n_c
            || coupling_b.n_rows != n_c
            || coupling_b.n_cols != n_a
        {
            return Err(SimSolveError::InvalidInput(
                "SkewDiracDeflatedGmres::new dimension mismatch".to_owned(),
            ));
        }

        let (u_cols, _, w_cols) = extract_interface_svd_matrix_free(
            &coupling_b,
            config.interface_rank,
            config.oversample,
        );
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
        let tol = config.ortho_tol.max(1e-13);
        let ortho_a = orthonormalize_mgs(phys_a, tol);
        let ortho_c = orthonormalize_mgs(phys_c, tol);

        let n_tot = n_a + n_c;
        let rank = ortho_a.len() + ortho_c.len();
        let mut v_basis = vec![0.0f64; rank * n_tot];
        for (c, col) in ortho_a.iter().enumerate() {
            v_basis[c * n_tot..c * n_tot + n_a].copy_from_slice(col);
        }
        let off = ortho_a.len();
        for (c, col) in ortho_c.iter().enumerate() {
            let base = (off + c) * n_tot + n_a;
            v_basis[base..base + n_c].copy_from_slice(col);
        }

        let free_a = sub_a.op.free_mask.clone();
        let free_c = sub_c.op.free_mask.clone();
        let diag_a = k_a.diagonal();
        let diag_c = k_c.diagonal();
        let inv_diag_a: Vec<f64> = (0..n_a)
            .map(|i| {
                if free_a[i] && diag_a[i].is_finite() && diag_a[i] > 1e-18 {
                    1.0 / diag_a[i]
                } else {
                    0.0
                }
            })
            .collect();
        let inv_diag_c: Vec<f64> = (0..n_c)
            .map(|i| {
                if free_c[i] && diag_c[i].is_finite() && diag_c[i] > 1e-18 {
                    1.0 / diag_c[i]
                } else {
                    0.0
                }
            })
            .collect();

        // Precompute W = K_skew V and W_T = K_skew^T V.
        let mut kv_basis = vec![0.0f64; rank * n_tot];
        let mut ktv_basis = vec![0.0f64; rank * n_tot];
        for c in 0..rank {
            let vc = &v_basis[c * n_tot..(c + 1) * n_tot];
            apply_skew_op(
                (&k_a, &k_c, &coupling_b),
                (&free_a, &free_c),
                false,
                vc,
                &mut kv_basis[c * n_tot..(c + 1) * n_tot],
            )?;
            apply_skew_op(
                (&k_a, &k_c, &coupling_b),
                (&free_a, &free_c),
                true,
                vc,
                &mut ktv_basis[c * n_tot..(c + 1) * n_tot],
            )?;
        }

        // Assemble Galerkin E = V^T K_skew V and LU-factorize once.
        let mut e_mat = vec![0.0f64; rank * rank];
        for i in 0..rank {
            let vi = &v_basis[i * n_tot..(i + 1) * n_tot];
            for j in 0..rank {
                let kvj = &kv_basis[j * n_tot..(j + 1) * n_tot];
                e_mat[i * rank + j] = vi.iter().zip(kvj).map(|(&a, &b)| a * b).sum();
            }
        }
        let e_lu = DenseLu::factor(&e_mat, rank).ok_or_else(|| {
            SimSolveError::Backend("SkewDiracDeflatedGmres Galerkin E LU breakdown".to_owned())
        })?;

        Ok(Self {
            n_a,
            n_c,
            k_a,
            k_c,
            coupling_b,
            free_a,
            free_c,
            inv_diag_a,
            inv_diag_c,
            rank,
            v_basis,
            kv_basis,
            ktv_basis,
            e_lu,
        })
    }

    #[inline]
    pub fn basis_rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn galerkin_min_pivot(&self) -> f64 {
        self.e_lu.min_pivot
    }

    #[inline]
    pub fn is_nonsingular(&self) -> bool {
        self.e_lu.min_pivot.is_finite() && self.e_lu.min_pivot > 1e-18
    }

    fn apply_k(&self, x: &[f64], y: &mut [f64]) -> SimSolveResult<()> {
        apply_skew_op(
            (&self.k_a, &self.k_c, &self.coupling_b),
            (&self.free_a, &self.free_c),
            false,
            x,
            y,
        )
    }

    /// Apply right-deflated preconditioner
    /// $M_{\text{def}}^{-1} r = V E^{-1} V^\top r + (I - V E^{-1} (\mathcal{K}^\top V)^\top) M_{\text{blk}}^{-1} (r - (\mathcal{K} V) E^{-1} V^\top r)$
    /// using zero extra $\mathcal{K}$ matvecs.
    fn apply_right_precond(&self, r: &[f64], u_out: &mut [f64]) {
        let n_tot = self.n_a + self.n_c;
        if self.rank == 0 {
            apply_ssor_sweeps(
                &self.k_a,
                &self.inv_diag_a,
                &self.free_a,
                2,
                &r[..self.n_a],
                &mut u_out[..self.n_a],
            );
            apply_ssor_sweeps(
                &self.k_c,
                &self.inv_diag_c,
                &self.free_c,
                2,
                &r[self.n_a..],
                &mut u_out[self.n_a..],
            );
            return;
        }
        let rank = self.rank;
        let mut vtr = vec![0.0f64; rank];
        for c in 0..rank {
            let vc = &self.v_basis[c * n_tot..(c + 1) * n_tot];
            vtr[c] = vc.iter().zip(r).map(|(&a, &b)| a * b).sum();
        }
        let alpha = self.e_lu.solve(&vtr);

        let mut p_r = r.to_vec();
        for (c, &ac) in alpha.iter().enumerate() {
            let kvc = &self.kv_basis[c * n_tot..(c + 1) * n_tot];
            for (pri, &kvi) in p_r.iter_mut().zip(kvc) {
                *pri -= ac * kvi;
            }
        }

        let mut z = vec![0.0f64; n_tot];
        apply_ssor_sweeps(
            &self.k_a,
            &self.inv_diag_a,
            &self.free_a,
            2,
            &p_r[..self.n_a],
            &mut z[..self.n_a],
        );
        apply_ssor_sweeps(
            &self.k_c,
            &self.inv_diag_c,
            &self.free_c,
            2,
            &p_r[self.n_a..],
            &mut z[self.n_a..],
        );

        let mut ktv_z = vec![0.0f64; rank];
        for c in 0..rank {
            let ktvc = &self.ktv_basis[c * n_tot..(c + 1) * n_tot];
            ktv_z[c] = ktvc.iter().zip(&z).map(|(&a, &b)| a * b).sum();
        }
        let beta = self.e_lu.solve(&ktv_z);

        u_out.copy_from_slice(&z);
        for c in 0..rank {
            let coeff = alpha[c] - beta[c];
            let vc = &self.v_basis[c * n_tot..(c + 1) * n_tot];
            for (ui, &vi) in u_out.iter_mut().zip(vc) {
                *ui += coeff * vi;
            }
        }
    }

    /// Solve $\mathcal{K}_{\text{skew}} (x_A, x_C) = (f_A, f_C)$ with right-deflated restarted GMRES.
    pub fn solve(
        &self,
        rhs_a: &[f64],
        rhs_c: &[f64],
        x_a: &mut [f64],
        x_c: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> SimSolveResult<SkewDiracGmresResult> {
        let restart = max_iters.clamp(1, 60);
        self.solve_with_restart(rhs_a, rhs_c, x_a, x_c, (tol, max_iters, restart))
    }

    pub fn solve_with_restart(
        &self,
        rhs_a: &[f64],
        rhs_c: &[f64],
        x_a: &mut [f64],
        x_c: &mut [f64],
        ctrl: (f64, usize, usize),
    ) -> SimSolveResult<SkewDiracGmresResult> {
        let (tol, max_iters, restart) = ctrl;
        if rhs_a.len() != self.n_a
            || rhs_c.len() != self.n_c
            || x_a.len() != self.n_a
            || x_c.len() != self.n_c
        {
            return Err(SimSolveError::InvalidInput(
                "SkewDiracDeflatedGmres::solve dimension mismatch".to_owned(),
            ));
        }
        let n_tot = self.n_a + self.n_c;
        let mut rhs = vec![0.0f64; n_tot];
        let mut x = vec![0.0f64; n_tot];
        for i in 0..self.n_a {
            if self.free_a[i] {
                rhs[i] = rhs_a[i];
                x[i] = x_a[i];
            }
        }
        for i in 0..self.n_c {
            if self.free_c[i] {
                rhs[self.n_a + i] = rhs_c[i];
                x[self.n_a + i] = x_c[i];
            }
        }

        let (iters, rel_res) = run_right_preconditioned_gmres(
            n_tot,
            |v, out| self.apply_k(v, out),
            |r, z| self.apply_right_precond(r, z),
            &rhs,
            &mut x,
            (tol, max_iters, restart.max(1)),
        )?;

        x_a.copy_from_slice(&x[..self.n_a]);
        x_c.copy_from_slice(&x[self.n_a..]);
        Ok(SkewDiracGmresResult {
            iters,
            rel_res,
            converged: rel_res <= tol,
            basis_rank: self.rank,
            galerkin_min_pivot: self.e_lu.min_pivot,
        })
    }
}

/// One-shot convenience wrapper building [`SkewDiracDeflatedGmres`] and solving
/// $\mathcal{K}_{\text{skew}} (x_A, x_C) = (\text{rhs}_A, \text{rhs}_C)$.
pub fn solve_skew_dirac_deflated_gmres(
    sys: &SkewDiracSystem<'_>,
    rhs_a: &[f64],
    rhs_c: &[f64],
    x_a: &mut [f64],
    x_c: &mut [f64],
    cfg: SkewDiracSolveConfig,
) -> SimSolveResult<SkewDiracGmresResult> {
    let solver = SkewDiracDeflatedGmres::new(
        sys.k_a.clone(),
        sys.sub_a,
        sys.k_c.clone(),
        sys.sub_c,
        sys.coupling_b.clone(),
        cfg.dirac,
    )?;
    solver.solve_with_restart(
        rhs_a,
        rhs_c,
        x_a,
        x_c,
        (cfg.tol, cfg.max_iters, cfg.restart),
    )
}

fn apply_skew_op(
    ops: (&CsrMatrix, &CsrMatrix, &CsrMatrix),
    masks: (&[bool], &[bool]),
    transpose: bool,
    x: &[f64],
    y: &mut [f64],
) -> SimSolveResult<()> {
    let (k_a, k_c, b) = ops;
    let (free_a, free_c) = masks;
    let n_a = k_a.n_rows;
    let n_c = k_c.n_rows;
    let xa = &x[..n_a];
    let xc = &x[n_a..];
    let (ya, yc) = y.split_at_mut(n_a);

    k_a.apply(xa, ya)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    k_c.apply(xc, yc)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;

    let mut b_t_xc = vec![0.0f64; n_a];
    let mut b_xa = vec![0.0f64; n_c];
    b.apply_transpose(xc, &mut b_t_xc)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    b.apply(xa, &mut b_xa)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;

    let sign = if transpose { -1.0 } else { 1.0 };
    for i in 0..n_a {
        if free_a[i] {
            ya[i] += sign * b_t_xc[i];
        } else {
            ya[i] = 0.0;
        }
    }
    for i in 0..n_c {
        if free_c[i] {
            yc[i] -= sign * b_xa[i];
        } else {
            yc[i] = 0.0;
        }
    }
    Ok(())
}

fn run_right_preconditioned_gmres<F, P>(
    n: usize,
    mut matvec: F,
    mut precond: P,
    rhs: &[f64],
    x: &mut [f64],
    ctrl: (f64, usize, usize),
) -> SimSolveResult<(usize, f64)>
where
    F: FnMut(&[f64], &mut [f64]) -> SimSolveResult<()>,
    P: FnMut(&[f64], &mut [f64]),
{
    let (tol, max_iters, restart) = ctrl;
    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    if b_norm <= 1e-18 {
        return Ok((0, 0.0));
    }

    let mut kx = vec![0.0f64; n];
    let mut r = vec![0.0f64; n];
    matvec(x, &mut kx)?;
    for i in 0..n {
        r[i] = rhs[i] - kx[i];
    }
    let mut r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut rel_res = r_norm / b_norm;
    if rel_res <= tol {
        return Ok((0, rel_res));
    }

    let mut total_iters = 0usize;
    let mut w = vec![0.0f64; n];

    while total_iters < max_iters && rel_res > tol {
        let m = restart.min(max_iters - total_iters).max(1);
        let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        let mut z_basis: Vec<Vec<f64>> = Vec::with_capacity(m);
        let inv_beta = 1.0 / r_norm;
        q_basis.push(r.iter().map(|&v| v * inv_beta).collect());

        let mut h = vec![0.0f64; (m + 1) * m];
        let mut cs = vec![0.0f64; m];
        let mut sn = vec![0.0f64; m];
        let mut g = vec![0.0f64; m + 1];
        g[0] = r_norm;

        let mut k_done = 0usize;
        for j in 0..m {
            total_iters += 1;
            k_done = j + 1;
            let mut zj = vec![0.0f64; n];
            precond(&q_basis[j], &mut zj);
            matvec(&zj, &mut w)?;
            z_basis.push(zj);

            // Two-pass Modified Gram-Schmidt Arnoldi orthogonalization.
            for _ in 0..2 {
                for (i, qi) in q_basis.iter().enumerate() {
                    let dot: f64 = qi.iter().zip(&w).map(|(&a, &b)| a * b).sum();
                    h[i * m + j] += dot;
                    for (wi, &qii) in w.iter_mut().zip(qi) {
                        *wi -= dot * qii;
                    }
                }
            }
            let h_next = w.iter().map(|v| v * v).sum::<f64>().sqrt();
            h[(j + 1) * m + j] = h_next;

            // Apply previous Givens rotations to column j of H.
            for i in 0..j {
                let temp = cs[i] * h[i * m + j] + sn[i] * h[(i + 1) * m + j];
                h[(i + 1) * m + j] = -sn[i] * h[i * m + j] + cs[i] * h[(i + 1) * m + j];
                h[i * m + j] = temp;
            }
            let h_jj = h[j * m + j];
            let h_jp1j = h[(j + 1) * m + j];
            let denom = h_jj.hypot(h_jp1j);
            if denom > 1e-30 {
                cs[j] = h_jj / denom;
                sn[j] = h_jp1j / denom;
                h[j * m + j] = denom;
                h[(j + 1) * m + j] = 0.0;
                let g_j = g[j];
                g[j] = cs[j] * g_j;
                g[j + 1] = -sn[j] * g_j;
            }
            rel_res = g[j + 1].abs() / b_norm;
            if rel_res <= tol || h_next <= 1e-15 {
                break;
            }
            let inv_h = 1.0 / h_next;
            q_basis.push(w.iter().map(|&v| v * inv_h).collect());
        }

        // Back-substitution on upper-triangular H[0..k_done, 0..k_done].
        let mut y = vec![0.0f64; k_done];
        for i in (0..k_done).rev() {
            let mut sum = g[i];
            for j in (i + 1)..k_done {
                sum -= h[i * m + j] * y[j];
            }
            let diag = h[i * m + i];
            y[i] = if diag.abs() > 1e-30 { sum / diag } else { 0.0 };
        }
        for (j, &yj) in y.iter().enumerate() {
            for (xi, &zji) in x.iter_mut().zip(&z_basis[j]) {
                *xi += yj * zji;
            }
        }

        // Exact residual refresh after restart cycle.
        matvec(x, &mut kx)?;
        for i in 0..n {
            r[i] = rhs[i] - kx[i];
        }
        r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        rel_res = r_norm / b_norm;
    }

    Ok((total_iters, rel_res))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{AxiomMask, DeflationBasis, DimensionlessOperatorSpec};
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
    fn skew_dirac_deflated_gmres_guarantees_nonsingular_galerkin_and_3x_speedup() {
        let nx = 18usize;
        let ny = 18usize;
        let (k_a, op_a, basis_a, free_a) = build_high_contrast_subsystem(nx, ny, 1.0e4, true);
        let (k_c, op_c, basis_c, free_c) = build_high_contrast_subsystem(nx, ny, 1.0e4, false);
        let n_a = op_a.n;
        let n_c = op_c.n;

        // Strong skew-Dirac interface coupling gamma = 1e3 across shared boundary (ny modes).
        let gamma = 1.0e3;
        let mut b_triplets = Vec::new();
        for j in 0..ny {
            let row_c = j * nx;
            let col_a = j * nx + (nx - 1);
            b_triplets.push((row_c, col_a, gamma));
        }
        let b = CsrMatrix::from_triplets(n_c, n_a, &b_triplets).expect("B");

        let rhs_a: Vec<f64> = (0..n_a)
            .map(|i| {
                if free_a[i] {
                    1.0 + 0.1 * ((i % 7) as f64)
                } else {
                    0.0
                }
            })
            .collect();
        let rhs_c: Vec<f64> = (0..n_c)
            .map(|i| {
                if free_c[i] {
                    -0.8 + 0.15 * ((i % 5) as f64)
                } else {
                    0.0
                }
            })
            .collect();

        let n_tot = n_a + n_c;
        let mut rhs_all = rhs_a.clone();
        rhs_all.extend_from_slice(&rhs_c);
        let diag_a = k_a.diagonal();
        let diag_c = k_c.diagonal();
        let inv_da: Vec<f64> = (0..n_a)
            .map(|i| {
                if free_a[i] {
                    1.0 / diag_a[i].max(1e-18)
                } else {
                    0.0
                }
            })
            .collect();
        let inv_dc: Vec<f64> = (0..n_c)
            .map(|i| {
                if free_c[i] {
                    1.0 / diag_c[i].max(1e-18)
                } else {
                    0.0
                }
            })
            .collect();

        // Baseline 1: Jacobi right-preconditioned GMRES without Dirac-Schur deflation.
        let mut x_jac = vec![0.0; n_tot];
        let (it_jac, _) = run_right_preconditioned_gmres(
            n_tot,
            |v, out| apply_skew_op((&k_a, &k_c, &b), (&free_a, &free_c), false, v, out),
            |r, z| {
                for i in 0..n_a {
                    z[i] = r[i] * inv_da[i];
                }
                for i in 0..n_c {
                    z[n_a + i] = r[n_a + i] * inv_dc[i];
                }
            },
            &rhs_all,
            &mut x_jac,
            (1e-9, 600, 60),
        )
        .expect("jacobi gmres");

        // Baseline 2: strong block-SSOR right-preconditioned GMRES without Dirac-Schur deflation.
        let mut x_ssor = vec![0.0; n_tot];
        let (it_ssor, _) = run_right_preconditioned_gmres(
            n_tot,
            |v, out| apply_skew_op((&k_a, &k_c, &b), (&free_a, &free_c), false, v, out),
            |r, z| {
                apply_ssor_sweeps(&k_a, &inv_da, &free_a, 2, &r[..n_a], &mut z[..n_a]);
                apply_ssor_sweeps(&k_c, &inv_dc, &free_c, 2, &r[n_a..], &mut z[n_a..]);
            },
            &rhs_all,
            &mut x_ssor,
            (1e-9, 600, 60),
        )
        .expect("ssor gmres");

        // Zero-shot Dirac-Schur right-deflated GMRES.
        let sys = SkewDiracSystem {
            k_a: &k_a,
            sub_a: SubsystemDeflation {
                op: &op_a,
                basis: &basis_a,
            },
            k_c: &k_c,
            sub_c: SubsystemDeflation {
                op: &op_c,
                basis: &basis_c,
            },
            coupling_b: &b,
        };
        let mut xa = vec![0.0; n_a];
        let mut xc = vec![0.0; n_c];
        let res = solve_skew_dirac_deflated_gmres(
            &sys,
            &rhs_a,
            &rhs_c,
            &mut xa,
            &mut xc,
            SkewDiracSolveConfig {
                dirac: DiracSchurConfig {
                    interface_rank: ny,
                    smoother_sweeps: 14,
                    oversample: 4,
                    ortho_tol: 1e-10,
                },
                tol: 1e-9,
                max_iters: 300,
                restart: 60,
            },
        )
        .expect("deflated gmres");

        assert!(res.converged && res.rel_res < 1e-8, "res = {res:?}");
        assert!(
            res.galerkin_min_pivot > 1e-12,
            "Galerkin E must be guaranteed nonsingular: min_pivot = {}",
            res.galerkin_min_pivot
        );
        let speedup_jac = (it_jac as f64) / (res.iters.max(1) as f64);
        let speedup_ssor = (it_ssor as f64) / (res.iters.max(1) as f64);
        assert!(
            speedup_jac >= 3.0,
            "expected >= 3x GMRES iteration reduction over Jacobi baseline, got {speedup_jac:.2}x (deflated={} vs jacobi={it_jac})",
            res.iters
        );
        assert!(
            speedup_ssor >= 3.0,
            "expected >= 3x GMRES iteration reduction over SSOR baseline, got {speedup_ssor:.2}x (deflated={} vs ssor={it_ssor})",
            res.iters
        );
    }
}
