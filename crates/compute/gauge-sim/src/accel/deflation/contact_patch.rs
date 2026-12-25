//! Track 3B (`#889`): Contact-patch boundary augmentation $V_{\partial\mathcal{A}}$ and
//! $O(r^2)$ rank-1 Cholesky/Schur dynamic Ritz injection for [`DeflationBasis`].
//!
//! Note on formal verification: Lean 4 is not installed in this environment; Theorems 2A/2B
//! underlying the contact-boundary augmentation are numerically verified by unit/integration
//! tests and remain unverified by a proof assistant.

use std::collections::{BTreeMap, VecDeque};

use gauge_geom::dec::CsrMatrix;

use super::dirac_schur::{extract_interface_svd_matrix_free, SsorPreconditioner};
use super::ritz::{solve_matfree_pcg_certified, CertifiedPcgConfig};
use super::{
    apply_spd_guarded, factor_spd_cholesky, DeflationBasis, DimensionlessOperatorSpec,
    SimSolveError, SimSolveResult, SpdOperator,
};

/// Parameters for [`DeflationBasis::augment_contact_patch`].
pub struct ContactPatchAugmentSpec<'a> {
    pub op_base: &'a DimensionlessOperatorSpec,
    pub op_active: &'a DimensionlessOperatorSpec,
    pub k_active: &'a CsrMatrix,
    pub c_mat: &'a CsrMatrix,
    pub active: &'a [bool],
    pub rho: f64,
    pub local_precond: Option<&'a dyn SpdOperator>,
    pub max_patch_modes: usize,
    pub smoother_sweeps: usize,
}

/// Assemble the sparse active-contact Hessian $K(\mathcal{A}) = K_0 + \rho C_{\mathcal{A}}^\top C_{\mathcal{A}}$.
pub fn assemble_active_contact_csr(
    k_base: &CsrMatrix,
    c_mat: &CsrMatrix,
    active: &[bool],
    rho: f64,
) -> SimSolveResult<CsrMatrix> {
    let n = k_base.n_rows;
    if k_base.n_cols != n || c_mat.n_cols != n || active.len() != c_mat.n_rows {
        return Err(SimSolveError::InvalidInput(
            "assemble_active_contact_csr dimension mismatch".to_owned(),
        ));
    }
    if !(rho.is_finite() && rho >= 0.0) {
        return Err(SimSolveError::InvalidInput(
            "assemble_active_contact_csr rho must be finite and non-negative".to_owned(),
        ));
    }
    let any_active = rho > 0.0 && active.iter().any(|&a| a);
    if !any_active {
        return Ok(k_base.clone());
    }
    let weights: Vec<f64> = active
        .iter()
        .map(|&is_act| if is_act { rho } else { 0.0 })
        .collect();
    let c_gram = c_mat
        .weighted_gram(&weights, None)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;

    let mut rows: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
    for (r, row_map) in rows.iter_mut().enumerate() {
        for idx in k_base.row_ptr[r]..k_base.row_ptr[r + 1] {
            *row_map.entry(k_base.col_idx[idx]).or_insert(0.0) += k_base.vals[idx];
        }
        for idx in c_gram.row_ptr[r]..c_gram.row_ptr[r + 1] {
            *row_map.entry(c_gram.col_idx[idx]).or_insert(0.0) += c_gram.vals[idx];
        }
    }
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::with_capacity(k_base.nnz() + c_gram.nnz());
    let mut vals = Vec::with_capacity(k_base.nnz() + c_gram.nnz());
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
        n_rows: n,
        n_cols: n,
        row_ptr,
        col_idx,
        vals,
    })
}

fn extract_active_c_rows(c_mat: &CsrMatrix, active: &[bool]) -> (CsrMatrix, Vec<usize>) {
    let active_rows: Vec<usize> = active
        .iter()
        .enumerate()
        .filter_map(|(r, &is_act)| is_act.then_some(r))
        .collect();
    let m_act = active_rows.len();
    let mut row_ptr = Vec::with_capacity(m_act + 1);
    let mut col_idx = Vec::new();
    let mut vals = Vec::new();
    row_ptr.push(0);
    for &r in &active_rows {
        for idx in c_mat.row_ptr[r]..c_mat.row_ptr[r + 1] {
            col_idx.push(c_mat.col_idx[idx]);
            vals.push(c_mat.vals[idx]);
        }
        row_ptr.push(col_idx.len());
    }
    (
        CsrMatrix {
            n_rows: m_act,
            n_cols: c_mat.n_cols,
            row_ptr,
            col_idx,
            vals,
        },
        active_rows,
    )
}

/// Partition active rows of `c_active` into connected contact patches via the sparsity graph
/// of `k_active` restricted to DOFs touched by `c_active`, then generate low-order geometric
/// patch modes (constant + linear coordinates) plus optional SVD fallback modes.
fn build_contact_patch_modes(
    c_active: &CsrMatrix,
    k_active: &CsrMatrix,
    node_pos: &[[f32; 3]],
    max_patch_modes: usize,
) -> Vec<Vec<f64>> {
    let m_act = c_active.n_rows;
    let n = c_active.n_cols;
    if m_act == 0 || max_patch_modes == 0 {
        return Vec::new();
    }

    let mut dof_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut row_centroids = vec![[0.0f64; 3]; m_act];
    for r in 0..m_act {
        let mut w_sum = 0.0f64;
        for idx in c_active.row_ptr[r]..c_active.row_ptr[r + 1] {
            let col = c_active.col_idx[idx];
            let w = c_active.vals[idx].abs();
            dof_rows[col].push(r);
            if let Some(p) = node_pos.get(col) {
                for a in 0..3 {
                    row_centroids[r][a] += w * f64::from(p[a]);
                }
                w_sum += w;
            }
        }
        if w_sum > 1e-18 {
            for coord in &mut row_centroids[r] {
                *coord /= w_sum;
            }
        }
    }

    // Build adjacency among active rows: two active rows are adjacent if they share a DOF
    // or their DOFs are connected by an edge in `k_active`.
    let mut visited = vec![false; m_act];
    let mut patches: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();
    for start in 0..m_act {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut patch = Vec::new();
        while let Some(r) = queue.pop_front() {
            patch.push(r);
            for &d in &c_active.col_idx[c_active.row_ptr[r]..c_active.row_ptr[r + 1]] {
                for &nbr_row in &dof_rows[d] {
                    if !visited[nbr_row] {
                        visited[nbr_row] = true;
                        queue.push_back(nbr_row);
                    }
                }
                for &nb_d in &k_active.col_idx[k_active.row_ptr[d]..k_active.row_ptr[d + 1]] {
                    for &nbr_row in &dof_rows[nb_d] {
                        if !visited[nbr_row] {
                            visited[nbr_row] = true;
                            queue.push_back(nbr_row);
                        }
                    }
                }
            }
        }
        patches.push(patch);
    }

    let mut raw_modes: Vec<Vec<f64>> = Vec::new();
    // 1. Patch-wise constant modes first (highest priority for eliminating patch locking).
    for patch in &patches {
        let mut mode = vec![0.0f64; m_act];
        for &r in patch {
            mode[r] = 1.0;
        }
        raw_modes.push(mode);
    }
    // 2. Patch-wise linear and quadratic coordinate modes on multi-row patches.
    for patch in &patches {
        if patch.len() < 2 {
            continue;
        }
        let inv_len = 1.0 / (patch.len() as f64);
        let mut mean = [0.0f64; 3];
        for &r in patch {
            for a in 0..3 {
                mean[a] += row_centroids[r][a] * inv_len;
            }
        }
        for a in 0..3 {
            let mut mode = vec![0.0f64; m_act];
            let mut var = 0.0f64;
            for &r in patch {
                let d = row_centroids[r][a] - mean[a];
                mode[r] = d;
                var += d * d;
            }
            if var > 1e-18 {
                raw_modes.push(mode);
            }
        }
        if patch.len() >= 3 {
            for a in 0..3 {
                let mut mode = vec![0.0f64; m_act];
                let mut var = 0.0f64;
                for &r in patch {
                    let d = row_centroids[r][a] - mean[a];
                    mode[r] = d * d;
                    var += mode[r] * mode[r];
                }
                if var > 1e-18 {
                    raw_modes.push(mode);
                }
            }
        }
    }

    // 3. If budget remains, supplement with dominant left singular vectors of C_active.
    if raw_modes.len() < max_patch_modes && m_act > raw_modes.len() {
        let extra = max_patch_modes - raw_modes.len();
        let (u_svd, _, _) = extract_interface_svd_matrix_free(c_active, extra, 4);
        raw_modes.extend(u_svd);
    }

    // Two-pass MGS orthonormalize in R^{m_act} up to max_patch_modes.
    let mut ortho: Vec<Vec<f64>> = Vec::with_capacity(max_patch_modes.min(raw_modes.len()));
    for mut v in raw_modes {
        if ortho.len() >= max_patch_modes {
            break;
        }
        for _ in 0..2 {
            for prev in &ortho {
                let dot: f64 = prev.iter().zip(&v).map(|(&a, &b)| a * b).sum();
                for (vi, &pi) in v.iter_mut().zip(prev) {
                    *vi -= dot * pi;
                }
            }
        }
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm > 1e-10 && nrm.is_finite() {
            let inv = 1.0 / nrm;
            for x in &mut v {
                *x *= inv;
            }
            ortho.push(v);
        }
    }
    ortho
}

fn apply_contact_local_solve(
    spec: &ContactPatchAugmentSpec<'_>,
    bnn_precond: &dyn SpdOperator,
    diag_active: &[f64],
    rhs: &[f64],
) -> SimSolveResult<Vec<f64>> {
    let n = spec.op_active.n;
    let mut u = vec![0.0f64; n];
    if let Some(loc) = spec.local_precond
        && spec.smoother_sweeps <= 1
    {
        if apply_spd_guarded(loc, rhs, &mut u, Some(&spec.op_active.free_mask)) {
            return Ok(u);
        }
        bnn_precond.apply_spd(rhs, &mut u)?;
        return Ok(u);
    }
    let sweeps = spec.smoother_sweeps.max(8);
    let _ = solve_matfree_pcg_certified(
        |p, ap| {
            spec.k_active
                .apply(p, ap)
                .map_err(|e| SimSolveError::Backend(e.to_string()))
        },
        diag_active,
        rhs,
        &mut u,
        Some(bnn_precond),
        Some(&spec.op_active.free_mask),
        CertifiedPcgConfig {
            tol: 1e-7,
            max_iters: sweeps,
            record_ritz_vector: false,
        },
    )?;
    Ok(u)
}

impl DeflationBasis {
    /// Build a contact-boundary augmented [`DeflationBasis`] on active-set Newton operator
    /// $K(\mathcal{A}) = K_0 + \rho C_{\mathcal{A}}^\top C_{\mathcal{A}}$:
    /// $$V_{\partial\mathcal{A}} = \operatorname{orth}\!\Big(\big[\,
    ///     M_{\text{loc}}(\mathcal{A})^{-1} (K(\mathcal{A}) - K_0) V_\theta,\;\;
    ///     M_{\text{loc}}(\mathcal{A})^{-1} C_{\mathcal{A}}^\top \Phi_{\mathcal{A}}
    /// \,\big]\Big).$$
    ///
    /// Re-expresses `self` ($V_\theta$ in `spec.op_base`'s whitened space) into
    /// `spec.op_active`'s whitened space, appends the boundary-layer columns
    /// $V_{\partial\mathcal{A}}$, orthonormalizes, and assembles Galerkin factors on
    /// `spec.op_active`.
    pub fn augment_contact_patch(
        &self,
        spec: &ContactPatchAugmentSpec<'_>,
    ) -> SimSolveResult<Self> {
        let n = spec.op_active.n;
        if self.n != n
            || spec.op_base.n != n
            || spec.k_active.n_rows != n
            || spec.k_active.n_cols != n
            || spec.c_mat.n_cols != n
            || spec.active.len() != spec.c_mat.n_rows
        {
            return Err(SimSolveError::InvalidInput(
                "DeflationBasis::augment_contact_patch dimension mismatch".to_owned(),
            ));
        }

        // 1. Convert base columns V_theta from op_base whitened space into physical space.
        let mut phys_base_cols: Vec<Vec<f64>> = Vec::with_capacity(self.rank);
        for c in 0..self.rank {
            let vc = &self.v_smoothed[c * n..(c + 1) * n];
            let phys: Vec<f64> = (0..n)
                .map(|i| {
                    if spec.op_base.free_mask[i] && spec.op_active.free_mask[i] {
                        vc[i] * spec.op_base.d_inv_sqrt[i]
                    } else {
                        0.0
                    }
                })
                .collect();
            phys_base_cols.push(phys);
        }

        // Pre-orthonormalize V_theta in op_active whitened space so local harmonic solves can
        // leverage BNN deflation on high-contrast interior channels.
        let mut base_cols_act: Vec<Vec<f64>> = Vec::with_capacity(phys_base_cols.len());
        for col in &phys_base_cols {
            let mut v: Vec<f64> = (0..n)
                .map(|i| {
                    if spec.op_active.free_mask[i] && col[i].is_finite() {
                        col[i] / spec.op_active.d_inv_sqrt[i]
                    } else {
                        0.0
                    }
                })
                .collect();
            for _ in 0..2 {
                for prev in &base_cols_act {
                    let dot: f64 = prev.iter().zip(&v).map(|(&a, &b)| a * b).sum();
                    for (vi, &pi) in v.iter_mut().zip(prev) {
                        *vi -= dot * pi;
                    }
                }
            }
            let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm > 1e-10 && nrm.is_finite() {
                let inv = 1.0 / nrm;
                for x in &mut v {
                    *x *= inv;
                }
                base_cols_act.push(v);
            }
        }
        let base_rank_act = base_cols_act.len();
        let mut base_v_act = Vec::with_capacity(base_rank_act * n);
        for col in &base_cols_act {
            base_v_act.extend_from_slice(col);
        }
        let (base_kv_act, base_e_act, base_chol_act) =
            Self::assemble_galerkin(spec.op_active, &base_v_act, base_rank_act)?;
        let reproj_base = Self {
            n,
            rank: base_rank_act,
            v_smoothed: base_v_act,
            k_v_smoothed: base_kv_act,
            e_mat: base_e_act,
            e_chol: base_chol_act,
            operator_hash: spec.op_active.material_hash,
        };

        let mut phys_aug_cols: Vec<Vec<f64>> = Vec::new();
        let (c_active, _) = extract_active_c_rows(spec.c_mat, spec.active);
        if c_active.n_rows > 0 && spec.rho > 0.0 {
            let diag_active = spec.k_active.diagonal();
            let ssor = SsorPreconditioner::new(spec.k_active, &spec.op_active.free_mask, 2);
            let local_op: &dyn SpdOperator = spec.local_precond.unwrap_or(&ssor);
            let bnn_local =
                super::BnnDeflatedOperator::new(spec.op_active, &reproj_base, Some(local_op), true);

            // 2a. M_loc(A)^{-1} (K(A) - K_0) V_theta = M_loc(A)^{-1} (rho C_A^T C_A V_theta)
            let mut cv = vec![0.0f64; c_active.n_rows];
            let mut f_buf = vec![0.0f64; n];
            for v_phys in &phys_base_cols {
                c_active
                    .apply(v_phys, &mut cv)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                for x in &mut cv {
                    *x *= spec.rho;
                }
                c_active
                    .apply_transpose(&cv, &mut f_buf)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                for (fi, &free) in f_buf.iter_mut().zip(&spec.op_active.free_mask) {
                    if !free {
                        *fi = 0.0;
                    }
                }
                let f_norm = f_buf.iter().map(|x| x * x).sum::<f64>().sqrt();
                if f_norm > 1e-14 && f_norm.is_finite() {
                    let u_ext = apply_contact_local_solve(spec, &bnn_local, &diag_active, &f_buf)?;
                    phys_aug_cols.push(u_ext);
                }
            }

            // 2b. M_loc(A)^{-1} C_A^T Phi_A
            let phi_modes = build_contact_patch_modes(
                &c_active,
                spec.k_active,
                &spec.op_active.node_pos,
                spec.max_patch_modes,
            );
            for phi in &phi_modes {
                c_active
                    .apply_transpose(phi, &mut f_buf)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                for (fi, &free) in f_buf.iter_mut().zip(&spec.op_active.free_mask) {
                    if !free {
                        *fi = 0.0;
                    }
                }
                let f_norm = f_buf.iter().map(|x| x * x).sum::<f64>().sqrt();
                if f_norm > 1e-14 && f_norm.is_finite() {
                    let u_ext = apply_contact_local_solve(spec, &bnn_local, &diag_active, &f_buf)?;
                    phys_aug_cols.push(u_ext);
                }
            }
        }

        // 3. Map augmented physical modes V_{dA} into op_active whitened space & orthonormalize.
        let mut basis_cols = base_cols_act;
        basis_cols.reserve(phys_aug_cols.len());
        for col in &phys_aug_cols {
            let mut v: Vec<f64> = (0..n)
                .map(|i| {
                    if spec.op_active.free_mask[i] && col[i].is_finite() {
                        col[i] / spec.op_active.d_inv_sqrt[i]
                    } else {
                        0.0
                    }
                })
                .collect();
            for _ in 0..2 {
                for prev in &basis_cols {
                    let dot: f64 = prev.iter().zip(&v).map(|(&a, &b)| a * b).sum();
                    for (vi, &pi) in v.iter_mut().zip(prev) {
                        *vi -= dot * pi;
                    }
                }
            }
            let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm > 1e-10 && nrm.is_finite() {
                let inv = 1.0 / nrm;
                for x in &mut v {
                    *x *= inv;
                }
                basis_cols.push(v);
            }
        }

        let rank = basis_cols.len();
        let mut v_smoothed = Vec::with_capacity(rank * n);
        for col in &basis_cols {
            v_smoothed.extend_from_slice(col);
        }
        let (k_v_smoothed, e_mat, e_chol) =
            Self::assemble_galerkin(spec.op_active, &v_smoothed, rank)?;

        Ok(Self {
            n,
            rank,
            v_smoothed,
            k_v_smoothed,
            e_mat,
            e_chol,
            operator_hash: spec.op_active.material_hash,
        })
    }

    /// Dynamically append a Ritz vector `u_ritz` to `self` on operator `op` using an exact
    /// $O(r^2)$ rank-1 Cholesky / Schur-complement update of $E = L L^\top$.
    ///
    /// Pass `physical_space = true` when `u_ritz` is in physical coordinates (e.g.
    /// `PcgCertifiedResult::min_ritz_vector`), or `false` when already in `op`'s whitened space.
    /// Returns `Ok(true)` if the vector contributed a linearly independent direction and was
    /// appended, or `Ok(false)` if already spanned within `ortho_tol`.
    pub fn append_ritz_vector(
        &mut self,
        op: &DimensionlessOperatorSpec,
        u_ritz: &[f64],
        physical_space: bool,
        ortho_tol: f64,
    ) -> SimSolveResult<bool> {
        let n = self.n;
        if op.n != n || u_ritz.len() != n {
            return Err(SimSolveError::InvalidInput(
                "DeflationBasis::append_ritz_vector dimension mismatch".to_owned(),
            ));
        }
        let mut v_new: Vec<f64> = (0..n)
            .map(|i| {
                if !op.free_mask[i] || !u_ritz[i].is_finite() {
                    0.0
                } else if physical_space {
                    u_ritz[i] / op.d_inv_sqrt[i]
                } else {
                    u_ritz[i]
                }
            })
            .collect();

        // Two-pass Modified Gram-Schmidt against existing orthonormal columns.
        let r = self.rank;
        for _ in 0..2 {
            for c in 0..r {
                let vc = &self.v_smoothed[c * n..(c + 1) * n];
                let dot: f64 = vc.iter().zip(&v_new).map(|(&a, &b)| a * b).sum();
                for (vi, &vci) in v_new.iter_mut().zip(vc) {
                    *vi -= dot * vci;
                }
            }
        }
        let tol = ortho_tol.max(1e-13);
        let nrm = v_new.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(nrm.is_finite() && nrm > tol) {
            return Ok(false);
        }
        let inv = 1.0 / nrm;
        for x in &mut v_new {
            *x *= inv;
        }

        // Single matvec w = K_tilde * v_new.
        let mut w = vec![0.0f64; n];
        op.k_tilde
            .apply(&v_new, &mut w)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        for (wi, &f) in w.iter_mut().zip(&op.free_mask) {
            if !f {
                *wi = 0.0;
            }
        }
        let mut border = Vec::with_capacity(r);
        for c in 0..r {
            let vc = &self.v_smoothed[c * n..(c + 1) * n];
            border.push(vc.iter().zip(&w).map(|(&a, &b)| a * b).sum::<f64>());
        }
        let gamma: f64 = v_new.iter().zip(&w).map(|(&a, &b)| a * b).sum();
        if !(gamma.is_finite() && gamma > 1e-18) {
            return Ok(false);
        }

        let r_new = r + 1;
        let mut new_e = vec![0.0f64; r_new * r_new];
        for i in 0..r {
            for j in 0..r {
                new_e[i * r_new + j] = self.e_mat[i * r + j];
            }
            new_e[i * r_new + r] = border[i];
            new_e[r * r_new + i] = border[i];
        }
        new_e[r * r_new + r] = gamma;

        // Rank-1 Cholesky / Schur complement update: L * ell = border, schur = gamma - ||ell||^2.
        let new_chol = if r == 0 {
            vec![gamma.sqrt()]
        } else if self.e_chol.len() == r * r {
            let mut ell = vec![0.0f64; r];
            let mut ok = true;
            for i in 0..r {
                let mut sum = border[i];
                for k in 0..i {
                    sum -= self.e_chol[i * r + k] * ell[k];
                }
                let diag = self.e_chol[i * r + i];
                if !(diag.is_finite() && diag > 1e-18) {
                    ok = false;
                    break;
                }
                ell[i] = sum / diag;
            }
            let ell_sq: f64 = ell.iter().map(|x| x * x).sum();
            let schur = gamma - ell_sq;
            if ok && schur.is_finite() && schur > 1e-14 * gamma.max(1.0) {
                let mut l_new = vec![0.0f64; r_new * r_new];
                for i in 0..r {
                    for j in 0..=i {
                        l_new[i * r_new + j] = self.e_chol[i * r + j];
                    }
                }
                for j in 0..r {
                    l_new[r * r_new + j] = ell[j];
                }
                l_new[r * r_new + r] = schur.sqrt();
                l_new
            } else if let Some(l_full) = factor_spd_cholesky(&new_e, r_new) {
                l_full
            } else {
                return Ok(false);
            }
        } else if let Some(l_full) = factor_spd_cholesky(&new_e, r_new) {
            l_full
        } else {
            return Ok(false);
        };

        self.v_smoothed.extend_from_slice(&v_new);
        self.k_v_smoothed.extend_from_slice(&w);
        self.e_mat = new_e;
        self.e_chol = new_chol;
        self.rank = r_new;
        self.operator_hash = op.material_hash;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{solve_csr_pcg_certified, AxiomMask, BnnDeflatedOperator};
    use gauge_geom::dec::{CellComplex, HodgeStar};

    #[test]
    fn contact_patch_augmentation_and_rank1_ritz_append_accelerate_high_contrast_contact() {
        let nx = 14usize;
        let ny = 14usize;
        let c = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).expect("grid");
        let n = c.n0;
        let mut hs = HodgeStar::unit(&c);
        // High-contrast 1e4 stiff channels intersecting contact patches.
        for (ei, &[u, v]) in c.edge_nodes.iter().enumerate() {
            let (iu, ju) = (u as usize % nx, u as usize / nx);
            let (iv, jv) = (v as usize % nx, v as usize / nx);
            let stiff =
                (iu == 3 || iu == 7 || iu == 11) && (iv == 3 || iv == 7 || iv == 11 || ju == jv);
            hs.star1[ei] = if stiff { 1.0e4 } else { 1.0 };
        }
        let mut free = vec![true; n];
        let mut pin = vec![0.0; n];
        for i in 0..nx {
            free[i] = false;
            pin[i] = 1.0;
        }
        let k0 = c.assemble_laplacian_0(&hs.star1, Some(&pin)).expect("K0");
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let op0 = DimensionlessOperatorSpec::from_csr(
            &k0,
            pos.clone(),
            free.clone(),
            0,
            AxiomMask::POISSON,
        )
        .expect("op0");

        // Static basis V_theta on K_0 (smooth low-frequency modes).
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
        let basis0 =
            DeflationBasis::from_raw_columns(&op0, &raw_cols, &[vec![1.0; n]], 2, 2.0 / 3.0)
                .expect("basis0");

        // 3 disjoint contact patches along top edge and interior rows with strong rho = 1e4.
        let mut c_triplets = Vec::new();
        let mut row = 0usize;
        for j in [ny - 1, ny - 2] {
            for i in [2, 3, 4, 6, 7, 8, 10, 11, 12] {
                c_triplets.push((row, j * nx + i, 1.0));
                row += 1;
            }
        }
        let c_mat = CsrMatrix::from_triplets(row, n, &c_triplets).expect("C");
        let active = vec![true; row];
        let rho = 1.0e4;
        let k_act = assemble_active_contact_csr(&k0, &c_mat, &active, rho).expect("K_act");
        let op_act =
            DimensionlessOperatorSpec::from_csr(&k_act, pos, free.clone(), 0, AxiomMask::POISSON)
                .expect("op_act");

        // Compare static V_theta (reprojected) vs contact-augmented V_theta + V_{dA}.
        let mut static_basis = basis0.clone();
        static_basis.reproject(&op_act).expect("reproject");
        let aug_basis = basis0
            .augment_contact_patch(&ContactPatchAugmentSpec {
                op_base: &op0,
                op_active: &op_act,
                k_active: &k_act,
                c_mat: &c_mat,
                active: &active,
                rho,
                local_precond: None,
                max_patch_modes: 12,
                smoother_sweeps: 8,
            })
            .expect("augment");
        assert!(aug_basis.rank > static_basis.rank);

        let ssor_act = SsorPreconditioner::new(&k_act, &free, 1);
        let bnn_static = BnnDeflatedOperator::new(&op_act, &static_basis, Some(&ssor_act), true);
        let bnn_aug = BnnDeflatedOperator::new(&op_act, &aug_basis, Some(&ssor_act), true);

        let rhs: Vec<f64> = (0..n)
            .map(|i| {
                if free[i] {
                    1.0 + 0.3 * ((i * 5 + 1) % 7) as f64
                } else {
                    0.0
                }
            })
            .collect();
        let mut x_static = vec![0.0; n];
        let mut x_aug = vec![0.0; n];
        let (it_static, res_static, cert_static) = solve_csr_pcg_certified(
            &k_act,
            &rhs,
            &mut x_static,
            Some(&bnn_static),
            Some(&free),
            1e-9,
            400,
        )
        .expect("static");
        let (it_aug, res_aug, cert_aug) = solve_csr_pcg_certified(
            &k_act,
            &rhs,
            &mut x_aug,
            Some(&bnn_aug),
            Some(&free),
            1e-9,
            400,
        )
        .expect("aug");

        assert!(res_static <= 1e-9 && res_aug <= 1e-9);
        assert!(
            it_aug < it_static && cert_aug.cond_est < cert_static.cond_est,
            "augmented contact basis should beat static: iters {it_aug} vs {it_static}, cond {:.2} vs {:.2}",
            cert_aug.cond_est,
            cert_static.cond_est
        );

        // Verify rank-1 Cholesky append matches exact full Cholesky and keeps Galerkin accurate.
        let mut dyn_basis = aug_basis.clone();
        let diag_act = k_act.diagonal();
        let mut x_probe = vec![0.0; n];
        let probe = solve_matfree_pcg_certified(
            |p, ap| {
                k_act
                    .apply(p, ap)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))
            },
            &diag_act,
            &rhs,
            &mut x_probe,
            Some(&bnn_aug),
            Some(&free),
            CertifiedPcgConfig {
                tol: 1e-9,
                max_iters: 400,
                record_ritz_vector: true,
            },
        )
        .expect("probe");
        let ritz_v = probe.min_ritz_vector.expect("ritz vector");
        let prev_rank = dyn_basis.rank;
        let added = dyn_basis
            .append_ritz_vector(&op_act, &ritz_v, true, 1e-10)
            .expect("append");
        assert!(added);
        assert_eq!(dyn_basis.rank, prev_rank + 1);
        // Check L L^T == E to machine precision after rank-1 update!
        let r = dyn_basis.rank;
        for i in 0..r {
            for j in 0..r {
                let mut prod = 0.0;
                for k_idx in 0..=i.min(j) {
                    prod += dyn_basis.e_chol[i * r + k_idx] * dyn_basis.e_chol[j * r + k_idx];
                }
                assert!(
                    (prod - dyn_basis.e_mat[i * r + j]).abs()
                        < 1e-10 * dyn_basis.e_mat[i * r + j].abs().max(1.0),
                    "rank-1 Cholesky mismatch at ({i},{j}): {prod} vs {}",
                    dyn_basis.e_mat[i * r + j]
                );
            }
        }
    }
}
