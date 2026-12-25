//! Matrix-Free Semismooth Newton / Augmented Lagrangian Contact Solver (`MatrixFreeContactAlSsn`)
//! with Prager–Synge complementary-energy dual certification, algebraic contact-boundary deflation
//! augmentation ($V_{\partial\mathcal{A}}$), and zero-cost Lanczos–Sturm Ritz certification.

use gauge_geom::dec::CsrMatrix;

use super::super::atoms::{AtomPortLaw, AtomPortLawKind};
use crate::accel::{
    apply_spd_guarded, assemble_active_contact_csr, solve_matfree_pcg_certified,
    BnnDeflatedOperator, CertifiedPcgConfig, ContactPatchAugmentSpec, DeflationBasis,
    DimensionlessOperatorSpec, LanczosRitzCertificate, SimSolveError, SimSolveResult, SpdOperator,
};

fn gershgorin_spd_floor(k_mat: &CsrMatrix, diag_k: &[f64]) -> (Vec<f64>, bool) {
    let n = k_mat.n_rows;
    let mut floor = vec![0.0f64; n];
    let mut min_margin = f64::INFINITY;
    for r in 0..n {
        let mut off_abs = 0.0f64;
        for idx in k_mat.row_ptr[r]..k_mat.row_ptr[r + 1] {
            if k_mat.col_idx[idx] != r {
                off_abs += k_mat.vals[idx].abs();
            }
        }
        let margin = diag_k[r] - off_abs;
        floor[r] = margin;
        min_margin = min_margin.min(margin);
    }
    if min_margin.is_finite() && min_margin > 1e-15 {
        return (floor, true);
    }
    let min_diag = diag_k
        .iter()
        .copied()
        .filter(|d| d.is_finite() && *d > 1e-15)
        .fold(f64::INFINITY, f64::min);
    let fallback = if min_diag.is_finite() {
        (0.1 * min_diag).max(1e-12)
    } else {
        1e-12
    };
    (vec![fallback; n], false)
}

fn project_feasible_contact(
    c_mat: &CsrMatrix,
    gap: &[f64],
    diag_k: &[f64],
    u: &[f64],
) -> SimSolveResult<Vec<f64>> {
    let m = c_mat.n_rows;
    let mut v = u.to_vec();
    let mut cu = vec![0.0f64; m];
    c_mat
        .apply(&v, &mut cu)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    if cu.iter().zip(gap).all(|(&cui, &gi)| cui >= gi) {
        return Ok(v);
    }
    for _ in 0..32 {
        let mut max_viol = 0.0f64;
        for r in 0..m {
            let (start, end) = (c_mat.row_ptr[r], c_mat.row_ptr[r + 1]);
            let (mut dot, mut denom) = (0.0f64, 0.0f64);
            for idx in start..end {
                let (c, val) = (c_mat.col_idx[idx], c_mat.vals[idx]);
                dot += val * v[c];
                denom += (val * val) / diag_k[c].max(1e-18);
            }
            let viol = gap[r] - dot;
            if viol > 0.0 && denom > 1e-30 {
                max_viol = max_viol.max(viol);
                let step = viol / denom;
                for idx in start..end {
                    let c = c_mat.col_idx[idx];
                    v[c] += step * (c_mat.vals[idx] / diag_k[c].max(1e-18));
                }
            }
        }
        if max_viol <= 1e-13 {
            break;
        }
    }
    c_mat
        .apply(&v, &mut cu)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let proj_pen = cu
        .iter()
        .zip(gap)
        .map(|(&cui, &gi)| (gi - cui).max(0.0))
        .fold(0.0, f64::max);
    if proj_pen > 1e-10 && gap.iter().all(|&g| g < -1e-12) {
        c_mat
            .apply(u, &mut cu)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let mut scale = 1.0f64;
        for i in 0..m {
            if cu[i] < gap[i] && cu[i] < -1e-18 {
                scale = scale.min((gap[i] / cu[i]).clamp(0.0, 1.0));
            }
        }
        return Ok(u.iter().map(|&x| x * scale).collect());
    }
    Ok(v)
}

/// Configuration for [`MatrixFreeContactAlSsn`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactAlSsnConfig {
    pub max_outer_iters: usize,
    pub pcg_tol: f64,
    pub pcg_max_iters: usize,
    pub dual_gap_tol: f64,
    pub initial_rho: f64,
    pub rho_growth: f64,
    pub max_rho: f64,
    /// Automatically augment the deflation basis with contact-boundary modes $V_{\partial\mathcal{A}}$
    /// whenever the outer active contact set $\mathcal{A}$ changes in
    /// [`MatrixFreeContactAlSsn::solve_with_deflation`].
    pub enable_contact_patch_augmentation: bool,
    /// Lanczos–Sturm Ritz condition-number threshold $\tau_{\text{cert}}$ triggering dynamic
    /// rank-1 Ritz vector injection into the active deflation basis (e.g. `30.0`).
    pub ritz_cond_threshold: f64,
    /// Maximum contact-patch modes appended to $V_{\partial\mathcal{A}}$ per active-set change.
    pub max_patch_modes: usize,
    /// Local smoother sweeps applied when forming $V_{\partial\mathcal{A}}$.
    pub patch_smoother_sweeps: usize,
    /// Maximum dynamic Ritz vectors appended to a cached active-set basis.
    pub max_ritz_injections: usize,
}

impl Default for ContactAlSsnConfig {
    fn default() -> Self {
        Self {
            max_outer_iters: 30,
            pcg_tol: 1e-9,
            pcg_max_iters: 300,
            dual_gap_tol: 1e-2,
            initial_rho: 10.0,
            rho_growth: 4.0,
            max_rho: 1e8,
            enable_contact_patch_augmentation: true,
            ritz_cond_threshold: 30.0,
            max_patch_modes: 8,
            patch_smoother_sweeps: 3,
            max_ritz_injections: 6,
        }
    }
}

/// Certified output of [`MatrixFreeContactAlSsn::solve`] and
/// [`MatrixFreeContactAlSsn::solve_with_deflation`].
#[derive(Clone, Debug, PartialEq)]
pub struct ContactAlSsnSolution {
    pub u_safe: Vec<f64>,
    pub lambda: Vec<f64>,
    pub max_penetration: f64,
    pub dual_gap_rel: f64,
    pub outer_iters: usize,
    pub total_pcg_iters: usize,
    pub certified: bool,
    /// Zero-cost Lanczos–Sturm Ritz spectral certificate from the inner active-set PCG solve.
    pub ritz_cert: Option<LanczosRitzCertificate>,
    /// Count of dynamic rank-1 Ritz vectors injected when $\hat{\kappa}_m > \tau_{\text{cert}}$.
    pub ritz_injections: usize,
    /// Count of $V_{\partial\mathcal{A}}$ contact-patch augmentations on active-set transitions.
    pub patch_augmentations: usize,
}

/// Deflation context for [`MatrixFreeContactAlSsn::solve_with_deflation`], bundling the
/// standalone base operator spec/basis ($V_\theta$), optional local SPD smoother $M_{\text{loc}}^{-1}$,
/// and optional rigorous SPD spectral floor $\operatorname{diag}(\text{floor}) \preceq K_0$.
pub struct ContactDeflationCtx<'a> {
    pub base_spec: &'a DimensionlessOperatorSpec,
    pub base_basis: &'a DeflationBasis,
    pub local_precond: Option<&'a dyn SpdOperator>,
    pub spd_floor_diag: Option<&'a [f64]>,
}

/// Strictly SPD Symmetric Gauss–Seidel local smoother on a sparse SPD [`CsrMatrix`]:
/// $M_{\text{SGS}} = (D + L) D^{-1} (D + L^\top) = A + L D^{-1} L^\top \succeq A \succ 0$,
/// ensuring $0 \prec M_{\text{SGS}}^{-1} A \preceq I$ and strict SPD symmetry for any $k \ge 1$
/// polynomial sweeps $M_k^{-1} = (I - (I - M_{\text{SGS}}^{-1} A)^k) A^{-1}$.
struct CsrSgsPrecond<'a> {
    mat: &'a CsrMatrix,
    diag: Vec<f64>,
    sweeps: usize,
}

impl<'a> CsrSgsPrecond<'a> {
    fn new(mat: &'a CsrMatrix, sweeps: usize) -> Self {
        let diag: Vec<f64> = mat
            .diagonal()
            .into_iter()
            .map(|d| if d.is_finite() && d > 1e-18 { d } else { 1.0 })
            .collect();
        Self {
            mat,
            diag,
            sweeps: sweeps.max(1),
        }
    }

    fn apply_single_sgs(&self, rhs: &[f64], z_out: &mut [f64]) {
        let n = self.diag.len();
        let mut y = vec![0.0f64; n];
        // Forward sweep: (D + L) y = rhs
        for r in 0..n {
            let mut sum = rhs[r];
            for idx in self.mat.row_ptr[r]..self.mat.row_ptr[r + 1] {
                let c = self.mat.col_idx[idx];
                if c < r {
                    sum -= self.mat.vals[idx] * y[c];
                }
            }
            y[r] = sum / self.diag[r];
        }
        // Backward sweep: (D + L^T) z = D y
        for r in (0..n).rev() {
            let mut sum = self.diag[r] * y[r];
            for idx in self.mat.row_ptr[r]..self.mat.row_ptr[r + 1] {
                let c = self.mat.col_idx[idx];
                if c > r {
                    sum -= self.mat.vals[idx] * z_out[c];
                }
            }
            z_out[r] = sum / self.diag[r];
        }
    }
}

impl SpdOperator for CsrSgsPrecond<'_> {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        let n = self.diag.len();
        if r.len() != n || z_out.len() != n {
            return Err(SimSolveError::InvalidInput(
                "CsrSgsPrecond dimension mismatch".to_owned(),
            ));
        }
        self.apply_single_sgs(r, z_out);
        if self.sweeps > 1 {
            let mut az = vec![0.0f64; n];
            let mut rem = vec![0.0f64; n];
            let mut dz = vec![0.0f64; n];
            for _ in 1..self.sweeps {
                self.mat
                    .apply(z_out, &mut az)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                for i in 0..n {
                    rem[i] = r[i] - az[i];
                }
                self.apply_single_sgs(&rem, &mut dz);
                for i in 0..n {
                    z_out[i] += dz[i];
                }
            }
        }
        Ok(())
    }
}

/// Strictly SPD congruence-scaled active-contact preconditioner:
/// $M_{\mathcal{A}}^{-1} = S M_{K_0}^{-1} S + D_C (D_K + D_C)^{-2}$ with
/// $S = \operatorname{diag}(\sqrt{D_K / (D_K + D_C)})$.
struct ContactCongruencePrecond<'a> {
    base: &'a dyn SpdOperator,
    s_cong: Vec<f64>,
    d_active_corr: Vec<f64>,
    inv_diag: Vec<f64>,
}

impl<'a> ContactCongruencePrecond<'a> {
    fn new(
        base: &'a dyn SpdOperator,
        diag_k: &[f64],
        c_mat: &CsrMatrix,
        active: &[bool],
        rho: f64,
    ) -> Self {
        let n = diag_k.len();
        let mut diag_c_row_sq = vec![0.0f64; n];
        for (r, &is_act) in active.iter().enumerate() {
            if !is_act {
                continue;
            }
            for idx in c_mat.row_ptr[r]..c_mat.row_ptr[r + 1] {
                let c = c_mat.col_idx[idx];
                let v = c_mat.vals[idx];
                diag_c_row_sq[c] += rho * v * v;
            }
        }
        let inv_diag: Vec<f64> = (0..n)
            .map(|i| 1.0 / (diag_k[i] + diag_c_row_sq[i]).max(1e-18))
            .collect();
        let s_cong: Vec<f64> = (0..n)
            .map(|i| {
                let dk = diag_k[i].max(1e-18);
                (dk / (dk + diag_c_row_sq[i])).sqrt()
            })
            .collect();
        let d_active_corr: Vec<f64> = (0..n)
            .map(|i| {
                let tot = (diag_k[i].max(1e-18) + diag_c_row_sq[i]).max(1e-18);
                diag_c_row_sq[i] / (tot * tot)
            })
            .collect();
        Self {
            base,
            s_cong,
            d_active_corr,
            inv_diag,
        }
    }
}

impl SpdOperator for ContactCongruencePrecond<'_> {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        let n = self.inv_diag.len();
        if r.len() != n || z_out.len() != n {
            return Err(SimSolveError::InvalidInput(
                "ContactCongruencePrecond dimension mismatch".to_owned(),
            ));
        }
        let mut scaled_r = vec![0.0f64; n];
        let mut pre_z = vec![0.0f64; n];
        for i in 0..n {
            scaled_r[i] = self.s_cong[i] * r[i];
        }
        if apply_spd_guarded(self.base, &scaled_r, &mut pre_z, None) {
            let mut rz = 0.0;
            let mut r2 = 0.0;
            for i in 0..n {
                let zi = self.s_cong[i] * pre_z[i] + self.d_active_corr[i] * r[i];
                z_out[i] = zi;
                rz += r[i] * zi;
                r2 += r[i] * r[i];
            }
            if rz.is_finite() && (r2 <= 1e-30 || rz > 1e-30) {
                return Ok(());
            }
        }
        for i in 0..n {
            z_out[i] = r[i] * self.inv_diag[i];
        }
        Ok(())
    }
}

fn validate_contact_inputs(
    k_mat: &CsrMatrix,
    f_rhs: &[f64],
    c_mat: &CsrMatrix,
    gap: &[f64],
    spd_floor_diag: Option<&[f64]>,
) -> SimSolveResult<(Vec<f64>, Vec<f64>, bool)> {
    let n = k_mat.n_rows;
    let m = c_mat.n_rows;
    if k_mat.n_cols != n || f_rhs.len() != n || c_mat.n_cols != n || gap.len() != m {
        return Err(SimSolveError::InvalidInput(
            "MatrixFreeContactAlSsn dimension mismatch".to_owned(),
        ));
    }
    if !f_rhs.iter().all(|v| v.is_finite()) || !gap.iter().all(|v| v.is_finite()) {
        return Err(SimSolveError::InvalidInput(
            "MatrixFreeContactAlSsn f_rhs and gap must be finite".to_owned(),
        ));
    }
    let diag_k = k_mat.diagonal();
    let (floor_diag, floor_rigorous) = match spd_floor_diag {
        Some(fl) => {
            if fl.len() != n || !fl.iter().all(|&v| v.is_finite() && v > 0.0) {
                return Err(SimSolveError::InvalidInput(
                    "MatrixFreeContactAlSsn spd_floor_diag must have length n with positive finite entries"
                        .to_owned(),
                ));
            }
            (fl.to_vec(), true)
        }
        None => gershgorin_spd_floor(k_mat, &diag_k),
    };
    Ok((diag_k, floor_diag, floor_rigorous))
}

/// Evaluate active set $\mathcal{A} = \{i : \lambda_i + \rho (g_i - (Cu)_i) > 0\}$ and Newton
/// residual $r = f - K u + C^\top \lambda_{\text{trial}}$.
fn build_outer_active_residual(
    k_mat: &CsrMatrix,
    f_rhs: &[f64],
    c_mat: &CsrMatrix,
    gap: &[f64],
    u: &[f64],
    lam: &[f64],
    rho: f64,
) -> SimSolveResult<(Vec<bool>, bool, Vec<f64>, f64)> {
    let n = k_mat.n_rows;
    let m = c_mat.n_rows;
    let mut cu = vec![0.0f64; m];
    c_mat
        .apply(u, &mut cu)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let mut active = vec![false; m];
    let mut trial_lam = vec![0.0f64; m];
    let mut any_active = false;
    for i in 0..m {
        let val = lam[i] + rho * (gap[i] - cu[i]);
        if val > 0.0 {
            active[i] = true;
            trial_lam[i] = val;
            any_active = true;
        }
    }
    let mut ku = vec![0.0f64; n];
    let mut ct_v = vec![0.0f64; n];
    k_mat
        .apply(u, &mut ku)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    c_mat
        .apply_transpose(&trial_lam, &mut ct_v)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let mut res = vec![0.0f64; n];
    let mut res_sq = 0.0;
    for i in 0..n {
        res[i] = f_rhs[i] - ku[i] + ct_v[i];
        res_sq += res[i] * res[i];
    }
    Ok((active, any_active, res, res_sq.sqrt()))
}

/// Perform dual multiplier update $\lambda \leftarrow \max(0, \lambda + \rho(g - C u))$ and
/// return `(max_violation, u_safe, gap_rel, rd_norm)`.
fn update_dual_and_certify(
    k_mat: &CsrMatrix,
    f_rhs: &[f64],
    c_mat: &CsrMatrix,
    gap: &[f64],
    diags: (&[f64], &[f64]),
    u_and_lam: (&[f64], &mut [f64]),
    rho_and_scale: (f64, f64),
) -> SimSolveResult<(f64, Vec<f64>, f64, f64)> {
    let n = k_mat.n_rows;
    let m = c_mat.n_rows;
    let (diag_k, floor_diag) = diags;
    let (u, lam) = u_and_lam;
    let (rho, free_energy_scale) = rho_and_scale;

    let mut cu = vec![0.0f64; m];
    c_mat
        .apply(u, &mut cu)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let mut max_viol = 0.0f64;
    for i in 0..m {
        let viol = (gap[i] - cu[i]).max(0.0);
        max_viol = max_viol.max(viol);
        lam[i] = (lam[i] + rho * (gap[i] - cu[i])).max(0.0);
    }

    let u_safe = project_feasible_contact(c_mat, gap, diag_k, u)?;
    let mut ku_s = vec![0.0; n];
    k_mat
        .apply(&u_safe, &mut ku_s)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let j_primal: f64 = 0.5 * u_safe.iter().zip(&ku_s).map(|(a, b)| a * b).sum::<f64>()
        - f_rhs.iter().zip(&u_safe).map(|(a, b)| a * b).sum::<f64>();

    let mut ku = vec![0.0; n];
    let mut ct_v = vec![0.0; n];
    k_mat
        .apply(u, &mut ku)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    c_mat
        .apply_transpose(lam, &mut ct_v)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let mut u_ku = 0.0f64;
    let mut b_u = 0.0f64;
    let mut dual_res_e = 0.0f64;
    let mut rd_norm_sq = 0.0f64;
    for i in 0..n {
        let b_i = f_rhs[i] + ct_v[i];
        let r_d = ku[i] - b_i;
        u_ku += u[i] * ku[i];
        b_u += b_i * u[i];
        rd_norm_sq += r_d * r_d;
        dual_res_e += (r_d * r_d) / floor_diag[i].max(1e-18);
    }
    let g_lam: f64 = gap.iter().zip(lam.iter()).map(|(a, b)| a * b).sum();
    let j_dual = -(b_u - 0.5 * u_ku) + g_lam - 0.5 * dual_res_e;
    let gap_rel = (2.0 * (j_primal - j_dual).max(0.0) / free_energy_scale).sqrt();
    Ok((max_viol, u_safe, gap_rel, rd_norm_sq.sqrt()))
}

fn eval_max_penetration(c_mat: &CsrMatrix, gap: &[f64], u_safe: &[f64]) -> SimSolveResult<f64> {
    let mut cu = vec![0.0; c_mat.n_rows];
    c_mat
        .apply(u_safe, &mut cu)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    Ok(cu
        .iter()
        .zip(gap)
        .map(|(&cui, &gi)| (gi - cui).max(0.0))
        .fold(0.0, f64::max))
}

/// Map a static standalone basis $V_\theta$ from `base_spec` whitened coordinates into
/// `op_active` whitened coordinates while preserving the exact physical subspace $D_0^{-1/2} V_\theta$.
fn project_static_basis_to_active(
    base_spec: &DimensionlessOperatorSpec,
    base_basis: &DeflationBasis,
    op_active: &DimensionlessOperatorSpec,
) -> SimSolveResult<DeflationBasis> {
    let n = op_active.n;
    let mut cols = Vec::with_capacity(base_basis.rank);
    for c in 0..base_basis.rank {
        let vc = &base_basis.v_smoothed[c * n..(c + 1) * n];
        let mut mapped = vec![0.0f64; n];
        for i in 0..n {
            let u_phys = vc[i] * base_spec.d_inv_sqrt[i];
            let d_a_sqrt = op_active.d_diag[i].max(1e-18).sqrt();
            mapped[i] = u_phys * d_a_sqrt;
        }
        cols.push(mapped);
    }
    DeflationBasis::from_raw_columns(op_active, &cols, &[], 0, 0.0)
}

/// Matrix-Free Semismooth Newton / Augmented Lagrangian solver for unilateral contact
/// $\min_u \frac{1}{2} u^\top K u - f^\top u$ subject to $C u \ge g$.
///
/// Never assembles dense $C K^{-1} C^\top$ (Delassus matrix); solves sparse active-set Newton
/// steps $(K + \rho C_{\mathcal{A}}^\top C_{\mathcal{A}}) \Delta u = r$ via preconditioned CG,
/// projects $u_{\text{safe}}$ onto $C u_{\text{safe}} \ge g$ without collapsing on `gap[i] == 0`,
/// and certifies accuracy with the rigorous Prager–Synge complementary-energy dual bound
/// $D(\lambda) \le J(u^*) \le J(u_{\text{safe}})$ and zero-cost Lanczos–Sturm Ritz certificates.
pub struct MatrixFreeContactAlSsn;

impl MatrixFreeContactAlSsn {
    /// Solve unilateral contact defined by an [`AtomPortLaw`] of kind
    /// [`AtomPortLawKind::UnilateralCone`].
    pub fn solve_port_law(
        k_mat: &CsrMatrix,
        f_rhs: &[f64],
        port_law: &AtomPortLaw,
        precond: Option<&dyn SpdOperator>,
        cfg: ContactAlSsnConfig,
    ) -> SimSolveResult<ContactAlSsnSolution> {
        match &port_law.kind {
            AtomPortLawKind::UnilateralCone { c_mat, gap } => {
                Self::solve(k_mat, f_rhs, c_mat, gap, precond, cfg)
            }
            _ => Err(SimSolveError::InvalidInput(
                "MatrixFreeContactAlSsn::solve_port_law requires AtomPortLawKind::UnilateralCone"
                    .to_owned(),
            )),
        }
    }

    pub fn solve(
        k_mat: &CsrMatrix,
        f_rhs: &[f64],
        c_mat: &CsrMatrix,
        gap: &[f64],
        precond: Option<&dyn SpdOperator>,
        cfg: ContactAlSsnConfig,
    ) -> SimSolveResult<ContactAlSsnSolution> {
        Self::solve_with_floor(k_mat, f_rhs, c_mat, gap, precond, None, cfg)
    }

    /// Solve unilateral contact with an optional explicit SPD lower-bound diagonal `spd_floor_diag`
    /// satisfying $\operatorname{diag}(\text{floor}) \preceq K$ (e.g. mass diagonal $M/\Delta t^2$).
    /// When `None`, automatically derives the exact Gershgorin diagonal floor $K_{ii} - \sum_{j \ne i}|K_{ij}|$.
    pub fn solve_with_floor(
        k_mat: &CsrMatrix,
        f_rhs: &[f64],
        c_mat: &CsrMatrix,
        gap: &[f64],
        precond: Option<&dyn SpdOperator>,
        spd_floor_diag: Option<&[f64]>,
        cfg: ContactAlSsnConfig,
    ) -> SimSolveResult<ContactAlSsnSolution> {
        let (diag_k, floor_diag, floor_rigorous) =
            validate_contact_inputs(k_mat, f_rhs, c_mat, gap, spd_floor_diag)?;
        let n = k_mat.n_rows;
        let m = c_mat.n_rows;
        let mean_k = (diag_k.iter().sum::<f64>() / n.max(1) as f64).max(1.0);
        let mut rho = cfg.initial_rho.max(1e-3) * mean_k;

        let mut u = vec![0.0; n];
        let (free_iters, _, free_cert) = crate::accel::solve_csr_pcg_certified_adelic_guarded(
            k_mat,
            f_rhs,
            &mut u,
            precond,
            None,
            None,
            (cfg.pcg_tol, cfg.pcg_max_iters),
        )?;
        let free_energy_scale = f_rhs
            .iter()
            .zip(&u)
            .map(|(&fi, &ui)| fi * ui)
            .sum::<f64>()
            .abs()
            .max(1e-12);
        let mut total_pcg_iters = free_iters;
        let mut last_ritz_cert = Some(free_cert);

        let mut lam = vec![0.0f64; m];
        let mut outer_iters = 0usize;
        let mut last_gap_rel = 1.0f64;
        let f_norm = f_rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);

        for outer in 1..=cfg.max_outer_iters {
            outer_iters = outer;
            let (active, any_active, res, res_norm) =
                build_outer_active_residual(k_mat, f_rhs, c_mat, gap, &u, &lam, rho)?;

            if res_norm > 1e-12 * f_norm {
                let mut diag_active = diag_k.clone();
                if any_active {
                    for (r, &is_act) in active.iter().enumerate() {
                        if !is_act {
                            continue;
                        }
                        for idx in c_mat.row_ptr[r]..c_mat.row_ptr[r + 1] {
                            let c = c_mat.col_idx[idx];
                            let v = c_mat.vals[idx];
                            diag_active[c] += rho * v * v;
                        }
                    }
                }
                let cong_op = precond
                    .map(|op| ContactCongruencePrecond::new(op, &diag_k, c_mat, &active, rho));
                let inner_precond = cong_op.as_ref().map(|p| p as &dyn SpdOperator);
                let mut du = vec![0.0; n];
                let mut cp = vec![0.0; m];
                let mut ctcp = vec![0.0; n];
                let mut apply_active = |p_in: &[f64], ap_out: &mut [f64]| -> SimSolveResult<()> {
                    k_mat
                        .apply(p_in, ap_out)
                        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                    if any_active {
                        c_mat
                            .apply(p_in, &mut cp)
                            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                        for (cpi, &is_act) in cp.iter_mut().zip(&active) {
                            *cpi = if is_act { rho * *cpi } else { 0.0 };
                        }
                        c_mat
                            .apply_transpose(&cp, &mut ctcp)
                            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                        for (api, &v) in ap_out.iter_mut().zip(&ctcp) {
                            *api += v;
                        }
                    }
                    Ok(())
                };
                let pcg_cfg = CertifiedPcgConfig {
                    tol: cfg.pcg_tol,
                    max_iters: cfg.pcg_max_iters,
                    record_ritz_vector: false,
                };
                let primary = solve_matfree_pcg_certified(
                    &mut apply_active,
                    &diag_active,
                    &res,
                    &mut du,
                    inner_precond,
                    None,
                    pcg_cfg,
                );
                let tripped = match &primary {
                    Ok(out) if inner_precond.is_some() => {
                        let all_fin = du.iter().all(|v| v.is_finite());
                        let mut a_du = vec![0.0; n];
                        let true_rel = if all_fin && apply_active(&du, &mut a_du).is_ok() {
                            let r_sq: f64 = res
                                .iter()
                                .zip(&a_du)
                                .map(|(&ri, &ai)| (ri - ai) * (ri - ai))
                                .sum();
                            if res_norm <= 1e-18 {
                                r_sq.sqrt()
                            } else {
                                r_sq.sqrt() / (res_norm + 1e-30)
                            }
                        } else {
                            f64::INFINITY
                        };
                        crate::accel::check_adelic_pcg_guard(
                            true_rel,
                            out.rel_res,
                            &out.certificate,
                            cfg.pcg_tol,
                            all_fin,
                        )
                        .is_err()
                    }
                    Ok(_) => false,
                    Err(_) => inner_precond.is_some(),
                };
                let pcg_res = if tripped {
                    du.fill(0.0);
                    solve_matfree_pcg_certified(
                        &mut apply_active,
                        &diag_active,
                        &res,
                        &mut du,
                        None,
                        None,
                        pcg_cfg,
                    )?
                } else {
                    primary?
                };
                total_pcg_iters += pcg_res.iters;
                if pcg_res.certificate.iters > 0 {
                    last_ritz_cert = Some(pcg_res.certificate);
                }
                for i in 0..n {
                    u[i] += du[i];
                }
            }

            let (max_viol, u_safe, gap_rel, rd_norm) = update_dual_and_certify(
                k_mat,
                f_rhs,
                c_mat,
                gap,
                (&diag_k, &floor_diag),
                (&u, &mut lam),
                (rho, free_energy_scale),
            )?;
            last_gap_rel = gap_rel;
            let dual_cert_ok = floor_rigorous || rd_norm <= 1e-9 * free_energy_scale.sqrt();
            if max_viol <= 1e-7 && gap_rel <= cfg.dual_gap_tol && dual_cert_ok {
                let safe_pen = eval_max_penetration(c_mat, gap, &u_safe)?;
                return Ok(ContactAlSsnSolution {
                    u_safe,
                    lambda: lam,
                    max_penetration: safe_pen,
                    dual_gap_rel: gap_rel,
                    outer_iters,
                    total_pcg_iters,
                    certified: true,
                    ritz_cert: last_ritz_cert,
                    ritz_injections: 0,
                    patch_augmentations: 0,
                });
            }
            if max_viol > 1e-6 {
                rho = (rho * cfg.rho_growth).min(cfg.max_rho * mean_k);
            }
        }

        let u_safe = project_feasible_contact(c_mat, gap, &diag_k, &u)?;
        let safe_pen = eval_max_penetration(c_mat, gap, &u_safe)?;
        Ok(ContactAlSsnSolution {
            u_safe,
            lambda: lam,
            max_penetration: safe_pen,
            dual_gap_rel: last_gap_rel,
            outer_iters,
            total_pcg_iters,
            certified: false,
            ritz_cert: last_ritz_cert,
            ritz_injections: 0,
            patch_augmentations: 0,
        })
    }

    /// Solve unilateral contact with two-level BNN deflation:
    /// - Pairs a strictly SPD local smoother $M_{\text{loc}}(\mathcal{A})^{-1}$ (user-supplied or
    ///   automatic Symmetric Gauss–Seidel directly on $K(\mathcal{A})$) with the standalone basis
    ///   $V_\theta$ augmented by algebraic contact-boundary modes $V_{\partial\mathcal{A}}$ via
    ///   [`DeflationBasis::augment_contact_patch`] whenever the outer active set $\mathcal{A}$
    ///   changes (`cfg.enable_contact_patch_augmentation`).
    /// - Certifies every inner active-set Newton PCG solve with zero-cost Lanczos–Sturm Ritz
    ///   spectral bounds (`ritz_cert`) and dynamically injects the minimal Ritz vector via
    ///   [`DeflationBasis::append_ritz_vector`] (rank-1 Schur/Woodbury update) whenever
    ///   $\hat{\kappa}_m > \tau_{\text{cert}}$ to accelerate subsequent AL-SSN outer iterations.
    pub fn solve_with_deflation(
        k_mat: &CsrMatrix,
        f_rhs: &[f64],
        c_mat: &CsrMatrix,
        gap: &[f64],
        deflation: &ContactDeflationCtx<'_>,
        cfg: ContactAlSsnConfig,
    ) -> SimSolveResult<ContactAlSsnSolution> {
        let (diag_k, floor_diag, floor_rigorous) =
            validate_contact_inputs(k_mat, f_rhs, c_mat, gap, deflation.spd_floor_diag)?;
        let n = k_mat.n_rows;
        let m = c_mat.n_rows;
        if deflation.base_spec.n != n || deflation.base_basis.n != n {
            return Err(SimSolveError::InvalidInput(
                "MatrixFreeContactAlSsn::solve_with_deflation basis dimension mismatch".to_owned(),
            ));
        }

        let mean_k = (diag_k.iter().sum::<f64>() / n.max(1) as f64).max(1.0);
        let mut rho = cfg.initial_rho.max(1e-3) * mean_k;

        // Two-level base BNN operator (uses caller local smoother or automatic SGS on K_0).
        let base_sgs = deflation
            .local_precond
            .is_none()
            .then(|| CsrSgsPrecond::new(k_mat, 2));
        let base_local: Option<&dyn SpdOperator> = deflation
            .local_precond
            .or_else(|| base_sgs.as_ref().map(|s| s as &dyn SpdOperator));
        let bnn_base =
            BnnDeflatedOperator::new(deflation.base_spec, deflation.base_basis, base_local, true);
        let mut u = vec![0.0; n];
        let (free_iters, _, free_cert) = crate::accel::solve_csr_pcg_certified_adelic_guarded(
            k_mat,
            f_rhs,
            &mut u,
            Some(&bnn_base),
            base_local,
            None,
            (cfg.pcg_tol, cfg.pcg_max_iters),
        )?;
        let free_energy_scale = f_rhs
            .iter()
            .zip(&u)
            .map(|(&fi, &ui)| fi * ui)
            .sum::<f64>()
            .abs()
            .max(1e-12);
        let mut total_pcg_iters = free_iters;
        let mut last_ritz_cert = Some(free_cert);

        let mut lam = vec![0.0f64; m];
        let mut outer_iters = 0usize;
        let mut last_gap_rel = 1.0f64;
        let mut ritz_injections = 0usize;
        let mut patch_augmentations = 0usize;
        let f_norm = f_rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);

        let mut prev_active: Vec<bool> = Vec::new();
        let mut prev_rho = -1.0f64;
        let mut active_cache: Option<(
            CsrMatrix,
            Vec<f64>,
            DimensionlessOperatorSpec,
            DeflationBasis,
        )> = None;
        let mut active_ritz_count = 0usize;

        for outer in 1..=cfg.max_outer_iters {
            outer_iters = outer;
            let (active, any_active, res, res_norm) =
                build_outer_active_residual(k_mat, f_rhs, c_mat, gap, &u, &lam, rho)?;

            if res_norm > 1e-12 * f_norm {
                let mut du = vec![0.0; n];
                if !any_active {
                    let (iters, _, cert) = crate::accel::solve_csr_pcg_certified_adelic_guarded(
                        k_mat,
                        &res,
                        &mut du,
                        Some(&bnn_base),
                        base_local,
                        None,
                        (cfg.pcg_tol, cfg.pcg_max_iters),
                    )?;
                    total_pcg_iters += iters;
                    if cert.iters > 0 {
                        last_ritz_cert = Some(cert);
                    }
                } else {
                    let cong_local = deflation
                        .local_precond
                        .map(|op| ContactCongruencePrecond::new(op, &diag_k, c_mat, &active, rho));
                    let active_changed = active_cache.is_none()
                        || prev_active != active
                        || (rho - prev_rho).abs() > 1e-12 * prev_rho.max(1.0);
                    if active_changed {
                        let k_active = assemble_active_contact_csr(k_mat, c_mat, &active, rho)?;
                        let diag_active = k_active.diagonal();
                        let op_active = DimensionlessOperatorSpec::from_csr(
                            &k_active,
                            deflation.base_spec.node_pos.clone(),
                            vec![true; n],
                            deflation.base_spec.cochain_grade,
                            deflation.base_spec.axiom_mask,
                        )?;
                        let active_sgs = cong_local
                            .is_none()
                            .then(|| CsrSgsPrecond::new(&k_active, 2));
                        let aug_local: Option<&dyn SpdOperator> = cong_local
                            .as_ref()
                            .map(|p| p as &dyn SpdOperator)
                            .or_else(|| active_sgs.as_ref().map(|s| s as &dyn SpdOperator));
                        let active_basis = if cfg.enable_contact_patch_augmentation {
                            let aug_spec = ContactPatchAugmentSpec {
                                op_base: deflation.base_spec,
                                op_active: &op_active,
                                k_active: &k_active,
                                c_mat,
                                active: &active,
                                rho,
                                local_precond: aug_local,
                                max_patch_modes: cfg.max_patch_modes,
                                smoother_sweeps: cfg.patch_smoother_sweeps,
                            };
                            patch_augmentations += 1;
                            deflation.base_basis.augment_contact_patch(&aug_spec)?
                        } else {
                            project_static_basis_to_active(
                                deflation.base_spec,
                                deflation.base_basis,
                                &op_active,
                            )?
                        };
                        active_cache = Some((k_active, diag_active, op_active, active_basis));
                        prev_active = active;
                        prev_rho = rho;
                        active_ritz_count = 0;
                    }

                    if let Some((k_active, diag_active, op_active, active_basis)) =
                        active_cache.as_mut()
                    {
                        let active_sgs = cong_local
                            .is_none()
                            .then(|| CsrSgsPrecond::new(k_active, 2));
                        let local_ref: Option<&dyn SpdOperator> = cong_local
                            .as_ref()
                            .map(|p| p as &dyn SpdOperator)
                            .or_else(|| active_sgs.as_ref().map(|s| s as &dyn SpdOperator));
                        let record_ritz = cfg.ritz_cond_threshold.is_finite()
                            && cfg.ritz_cond_threshold > 0.0
                            && active_ritz_count < cfg.max_ritz_injections;
                        let (iters, cert, min_ritz_vec) = {
                            let bnn_active =
                                BnnDeflatedOperator::new(op_active, active_basis, local_ref, true);
                            if record_ritz {
                                let primary = solve_matfree_pcg_certified(
                                    |p_in, ap_out| {
                                        k_active
                                            .apply(p_in, ap_out)
                                            .map_err(|e| SimSolveError::Backend(e.to_string()))
                                    },
                                    diag_active,
                                    &res,
                                    &mut du,
                                    Some(&bnn_active),
                                    None,
                                    CertifiedPcgConfig {
                                        tol: cfg.pcg_tol,
                                        max_iters: cfg.pcg_max_iters,
                                        record_ritz_vector: true,
                                    },
                                );
                                let tripped = match &primary {
                                    Ok(out) => {
                                        let all_fin = du.iter().all(|v| v.is_finite());
                                        let mut a_du = vec![0.0; n];
                                        let true_rel =
                                            if all_fin && k_active.apply(&du, &mut a_du).is_ok() {
                                                let r_sq: f64 = res
                                                    .iter()
                                                    .zip(&a_du)
                                                    .map(|(&ri, &ai)| (ri - ai) * (ri - ai))
                                                    .sum();
                                                if res_norm <= 1e-18 {
                                                    r_sq.sqrt()
                                                } else {
                                                    r_sq.sqrt() / (res_norm + 1e-30)
                                                }
                                            } else {
                                                f64::INFINITY
                                            };
                                        crate::accel::check_adelic_pcg_guard(
                                            true_rel,
                                            out.rel_res,
                                            &out.certificate,
                                            cfg.pcg_tol,
                                            all_fin,
                                        )
                                        .is_err()
                                    }
                                    Err(_) => true,
                                };
                                if tripped {
                                    du.fill(0.0);
                                    let (it, _, c) =
                                        crate::accel::solve_csr_pcg_certified_adelic_guarded(
                                            k_active,
                                            &res,
                                            &mut du,
                                            local_ref,
                                            None,
                                            None,
                                            (cfg.pcg_tol, cfg.pcg_max_iters),
                                        )?;
                                    (it, c, None)
                                } else {
                                    let out = primary?;
                                    (out.iters, out.certificate, out.min_ritz_vector)
                                }
                            } else {
                                let (it, _, c) =
                                    crate::accel::solve_csr_pcg_certified_adelic_guarded(
                                        k_active,
                                        &res,
                                        &mut du,
                                        Some(&bnn_active),
                                        local_ref,
                                        None,
                                        (cfg.pcg_tol, cfg.pcg_max_iters),
                                    )?;
                                (it, c, None)
                            }
                        };
                        total_pcg_iters += iters;
                        if cert.iters > 0 {
                            last_ritz_cert = Some(cert);
                        }
                        if cert.cond_est.is_finite()
                            && cert.cond_est > cfg.ritz_cond_threshold
                            && active_ritz_count < cfg.max_ritz_injections
                            && let Some(ref u_ritz) = min_ritz_vec
                            && active_basis.append_ritz_vector(op_active, u_ritz, true, 1e-8)?
                        {
                            ritz_injections += 1;
                            active_ritz_count += 1;
                        }
                    }
                }
                for i in 0..n {
                    u[i] += du[i];
                }
            }

            let (max_viol, u_safe, gap_rel, rd_norm) = update_dual_and_certify(
                k_mat,
                f_rhs,
                c_mat,
                gap,
                (&diag_k, &floor_diag),
                (&u, &mut lam),
                (rho, free_energy_scale),
            )?;
            last_gap_rel = gap_rel;
            let dual_cert_ok = floor_rigorous || rd_norm <= 1e-9 * free_energy_scale.sqrt();
            if max_viol <= 1e-7 && gap_rel <= cfg.dual_gap_tol && dual_cert_ok {
                let safe_pen = eval_max_penetration(c_mat, gap, &u_safe)?;
                return Ok(ContactAlSsnSolution {
                    u_safe,
                    lambda: lam,
                    max_penetration: safe_pen,
                    dual_gap_rel: gap_rel,
                    outer_iters,
                    total_pcg_iters,
                    certified: true,
                    ritz_cert: last_ritz_cert,
                    ritz_injections,
                    patch_augmentations,
                });
            }
            if max_viol > 1e-6 {
                rho = (rho * cfg.rho_growth).min(cfg.max_rho * mean_k);
            }
        }

        let u_safe = project_feasible_contact(c_mat, gap, &diag_k, &u)?;
        let safe_pen = eval_max_penetration(c_mat, gap, &u_safe)?;
        Ok(ContactAlSsnSolution {
            u_safe,
            lambda: lam,
            max_penetration: safe_pen,
            dual_gap_rel: last_gap_rel,
            outer_iters,
            total_pcg_iters,
            certified: false,
            ritz_cert: last_ritz_cert,
            ritz_injections,
            patch_augmentations,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::solve_csr_pcg_certified;
    use crate::accel::AxiomMask;
    use gauge_geom::dec::{CellComplex, HodgeStar};

    /// Build a high-contrast ($\Lambda = 10^4$) 2D elliptic/elastic SPD stiffness matrix with
    /// stiff channels plus a positive mass floor (guaranteeing rigorous Gershgorin SPD floor),
    /// and a standalone smooth low-frequency basis $V_\theta$ built on $K_0$.
    fn build_high_contrast_contact_fixture(
        nx: usize,
        ny: usize,
        contrast: f64,
    ) -> (
        CsrMatrix,
        DimensionlessOperatorSpec,
        DeflationBasis,
        Vec<f64>,
        Vec<[f32; 3]>,
    ) {
        let complex = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).expect("grid");
        let n = complex.n0;
        // Three disjoint high-contrast stiff channels (horizontal bars) that will be partially
        // pinned by multi-patch contact — the exact regime where static V_theta suffers contact
        // locking and condition-number spike while V_theta + V_{dA} preserves O(1) conditioning.
        let is_stiff = |idx: usize| -> bool {
            let (i, j) = (idx % nx, idx / nx);
            let ch1 = (j == ny / 5 || j == ny / 5 + 1) && (2..nx - 2).contains(&i);
            let ch2 = (j == ny / 2 || j == ny / 2 + 1) && (2..nx - 2).contains(&i);
            let ch3 = (j == (4 * ny) / 5 || j == (4 * ny) / 5 - 1) && (2..nx - 2).contains(&i);
            ch1 || ch2 || ch3
        };
        let mut weights = vec![1.0; complex.n1];
        for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
            if is_stiff(u as usize) && is_stiff(v as usize) {
                weights[e] = contrast;
            }
        }
        let hs = HodgeStar::unit(&complex)
            .with_scaled_star1(&weights)
            .expect("scaled star1");
        let mass = vec![1.0e-2; n];
        let k0 = complex
            .assemble_laplacian_0(&hs.star1, Some(&mass))
            .expect("K0");
        let pos: Vec<[f32; 3]> = complex
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let spec0 = DimensionlessOperatorSpec::from_csr(
            &k0,
            pos.clone(),
            vec![true; n],
            0,
            AxiomMask::ELASTICITY,
        )
        .expect("spec0");

        // Standalone smooth/channel basis V_theta on K_0 (zero knowledge of contact set A).
        let mut raw_cols = Vec::new();
        let ch1_col: Vec<f64> = (0..n)
            .map(|idx| {
                let (i, j) = (idx % nx, idx / nx);
                if (j == ny / 5 || j == ny / 5 + 1) && (2..nx - 2).contains(&i) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let ch2_col: Vec<f64> = (0..n)
            .map(|idx| {
                let (i, j) = (idx % nx, idx / nx);
                if (j == ny / 2 || j == ny / 2 + 1) && (2..nx - 2).contains(&i) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let ch3_col: Vec<f64> = (0..n)
            .map(|idx| {
                let (i, j) = (idx % nx, idx / nx);
                if (j == (4 * ny) / 5 || j == (4 * ny) / 5 - 1) && (2..nx - 2).contains(&i) {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        raw_cols.push(ch1_col);
        raw_cols.push(ch2_col);
        raw_cols.push(ch3_col);
        for ky in 0..3 {
            for kx in 0..3 {
                if kx == 0 && ky == 0 {
                    continue;
                }
                let col: Vec<f64> = (0..n)
                    .map(|idx| {
                        let x = (idx % nx) as f64 / (nx - 1).max(1) as f64;
                        let y = (idx / nx) as f64 / (ny - 1).max(1) as f64;
                        (std::f64::consts::PI * kx as f64 * x).cos()
                            * (std::f64::consts::PI * ky as f64 * y).cos()
                    })
                    .collect();
                raw_cols.push(col);
            }
        }
        let v_null = vec![vec![1.0; n]];
        let basis0 =
            DeflationBasis::from_raw_columns(&spec0, &raw_cols, &v_null, 4, 2.0 / 3.0).expect("V0");
        (k0, spec0, basis0, mass, pos)
    }

    /// Strictly-SPD 2-level Geometric Multigrid V-cycle on an `nx x ny` 2D grid (`K_c = P^T K P`,
    /// forward GS pre-smooth -> exact/tight coarse solve -> backward GS post-smooth), matching
    /// Theorem 2A & Section 2.2 (`MG-V + V_theta + V_{dA}` vs `MG-V + static V_theta`).
    struct MgVcycle2d {
        k_fine: CsrMatrix,
        diag_fine: Vec<f64>,
        p_mat: CsrMatrix,
        k_coarse: CsrMatrix,
        sgs_coarse_diag: Vec<f64>,
    }

    impl MgVcycle2d {
        fn build(k_fine: &CsrMatrix, nx: usize, ny: usize) -> Self {
            let n_fine = nx * ny;
            let cx = nx.div_ceil(2);
            let cy = ny.div_ceil(2);
            let n_coarse = cx * cy;
            // Bilinear prolongation P (n_fine x n_coarse)
            let mut p_trip = Vec::with_capacity(n_fine * 4);
            for j in 0..ny {
                let cj0 = (j / 2).min(cy - 1);
                let cj1 = (cj0 + 1).min(cy - 1);
                let wy = if j % 2 == 0 || cj0 == cj1 { 0.0 } else { 0.5 };
                for i in 0..nx {
                    let ci0 = (i / 2).min(cx - 1);
                    let ci1 = (ci0 + 1).min(cx - 1);
                    let wx = if i % 2 == 0 || ci0 == ci1 { 0.0 } else { 0.5 };
                    let r = j * nx + i;
                    let w00 = (1.0 - wx) * (1.0 - wy);
                    let w10 = wx * (1.0 - wy);
                    let w01 = (1.0 - wx) * wy;
                    let w11 = wx * wy;
                    if w00 > 0.0 {
                        p_trip.push((r, cj0 * cx + ci0, w00));
                    }
                    if w10 > 0.0 {
                        p_trip.push((r, cj0 * cx + ci1, w10));
                    }
                    if w01 > 0.0 {
                        p_trip.push((r, cj1 * cx + ci0, w01));
                    }
                    if w11 > 0.0 {
                        p_trip.push((r, cj1 * cx + ci1, w11));
                    }
                }
            }
            let p_mat = CsrMatrix::from_triplets(n_fine, n_coarse, &p_trip).expect("P");
            // Galerkin coarse operator K_c = P^T K P
            let mut kc_trip = Vec::new();
            let mut e_col = vec![0.0; n_coarse];
            let mut pe = vec![0.0; n_fine];
            let mut kpe = vec![0.0; n_fine];
            let mut pt_kpe = vec![0.0; n_coarse];
            for col in 0..n_coarse {
                e_col[col] = 1.0;
                p_mat.apply(&e_col, &mut pe).unwrap();
                k_fine.apply(&pe, &mut kpe).unwrap();
                p_mat.apply_transpose(&kpe, &mut pt_kpe).unwrap();
                for (row, &val) in pt_kpe.iter().enumerate() {
                    if val.abs() > 1e-14 {
                        kc_trip.push((row, col, val));
                    }
                }
                e_col[col] = 0.0;
            }
            let k_coarse = CsrMatrix::from_triplets(n_coarse, n_coarse, &kc_trip).expect("K_c");
            let diag_fine: Vec<f64> = k_fine
                .diagonal()
                .into_iter()
                .map(|d| d.max(1e-18))
                .collect();
            let sgs_coarse_diag: Vec<f64> = k_coarse
                .diagonal()
                .into_iter()
                .map(|d| d.max(1e-18))
                .collect();
            Self {
                k_fine: k_fine.clone(),
                diag_fine,
                p_mat,
                k_coarse,
                sgs_coarse_diag,
            }
        }

        fn gs_forward(&self, rhs: &[f64], u: &mut [f64]) {
            for r in 0..self.diag_fine.len() {
                let mut sum = rhs[r];
                for idx in self.k_fine.row_ptr[r]..self.k_fine.row_ptr[r + 1] {
                    let c = self.k_fine.col_idx[idx];
                    if c != r {
                        sum -= self.k_fine.vals[idx] * u[c];
                    }
                }
                u[r] = sum / self.diag_fine[r];
            }
        }

        fn gs_backward(&self, rhs: &[f64], u: &mut [f64]) {
            for r in (0..self.diag_fine.len()).rev() {
                let mut sum = rhs[r];
                for idx in self.k_fine.row_ptr[r]..self.k_fine.row_ptr[r + 1] {
                    let c = self.k_fine.col_idx[idx];
                    if c != r {
                        sum -= self.k_fine.vals[idx] * u[c];
                    }
                }
                u[r] = sum / self.diag_fine[r];
            }
        }
    }

    impl SpdOperator for MgVcycle2d {
        fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
            let n = self.diag_fine.len();
            let nc = self.sgs_coarse_diag.len();
            z_out.fill(0.0);
            // 1. Forward GS pre-smooth
            self.gs_forward(r, z_out);
            // 2. Coarse residual r_c = P^T (r - K u)
            let mut ku = vec![0.0; n];
            self.k_fine
                .apply(z_out, &mut ku)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            let res: Vec<f64> = r.iter().zip(&ku).map(|(&ri, &kui)| ri - kui).collect();
            let mut r_c = vec![0.0; nc];
            self.p_mat
                .apply_transpose(&res, &mut r_c)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            // 3. Tight coarse solve K_c e_c = r_c (symmetric, SPD)
            let coarse_sgs = CsrSgsPrecond::new(&self.k_coarse, 2);
            let mut e_c = vec![0.0; nc];
            let _ = solve_csr_pcg_certified(
                &self.k_coarse,
                &r_c,
                &mut e_c,
                Some(&coarse_sgs),
                None,
                1e-11,
                200,
            )?;
            // 4. Prolongate u <- u + P e_c
            let mut pe = vec![0.0; n];
            self.p_mat
                .apply(&e_c, &mut pe)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            for i in 0..n {
                z_out[i] += pe[i];
            }
            // 5. Backward GS post-smooth (exact adjoint of step 1 -> strictly symmetric SPD V-cycle)
            self.gs_backward(r, z_out);
            Ok(())
        }
    }

    #[test]
    fn high_contrast_multi_patch_contact_toggle_patch_augmentation_reduces_pcg_iters_and_certifies()
    {
        let (nx, ny) = (25, 25);
        let n = nx * ny;
        let (k0, spec0, basis0, mass, _) = build_high_contrast_contact_fixture(nx, ny, 1.0e4);
        let mg_v = MgVcycle2d::build(&k0, nx, ny);

        // Multi-patch contact partially pinning each of the 3 stiff channels + soft boundary
        // pads with staggered gap thresholds so the active set toggles across outer iterations.
        let mut c_trip = Vec::new();
        let mut gap = Vec::new();
        let mut patch_nodes = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let idx = j * nx + i;
                let patch_a = j == ny / 5 && (3..8).contains(&i);
                let patch_b = j == ny / 2 && (10..15).contains(&i);
                let patch_c = j == (4 * ny) / 5 && (16..21).contains(&i);
                if patch_a || patch_b || patch_c {
                    let row = gap.len();
                    c_trip.push((row, idx, 1.0));
                    gap.push(if patch_a {
                        -0.02
                    } else if patch_b {
                        -0.25
                    } else {
                        -0.08
                    });
                    patch_nodes.push(idx);
                }
            }
        }
        let m = gap.len();
        let c_mat = CsrMatrix::from_triplets(m, n, &c_trip).expect("C");

        let mut f_rhs = vec![0.05; n];
        for &idx in &patch_nodes {
            f_rhs[idx] = -25.0;
        }
        for i in (nx - 6)..(nx - 2) {
            f_rhs[(ny / 5) * nx + i] = -18.0;
        }
        for i in 2..6 {
            f_rhs[((4 * ny) / 5) * nx + i] = -18.0;
        }

        let ctx = ContactDeflationCtx {
            base_spec: &spec0,
            base_basis: &basis0,
            local_precond: Some(&mg_v),
            spd_floor_diag: Some(&mass),
        };

        let cfg_static = ContactAlSsnConfig {
            max_outer_iters: 25,
            pcg_tol: 1e-9,
            pcg_max_iters: 1000,
            dual_gap_tol: 1e-2,
            initial_rho: 2.0,
            rho_growth: 3.0,
            max_rho: 1e7,
            enable_contact_patch_augmentation: false,
            ritz_cond_threshold: f64::INFINITY,
            max_patch_modes: 12,
            patch_smoother_sweeps: 4,
            max_ritz_injections: 0,
        };
        let sol_static = MatrixFreeContactAlSsn::solve_with_deflation(
            &k0, &f_rhs, &c_mat, &gap, &ctx, cfg_static,
        )
        .expect("static V_theta");

        let cfg_aug = ContactAlSsnConfig {
            enable_contact_patch_augmentation: true,
            ritz_cond_threshold: 30.0,
            max_patch_modes: 12,
            patch_smoother_sweeps: 4,
            max_ritz_injections: 6,
            ..cfg_static
        };
        let sol_aug =
            MatrixFreeContactAlSsn::solve_with_deflation(&k0, &f_rhs, &c_mat, &gap, &ctx, cfg_aug)
                .expect("augmented V_theta + V_{dA}");

        assert!(
            sol_aug.certified,
            "augmented AL-SSN must certify: dual_gap={}",
            sol_aug.dual_gap_rel
        );
        assert!(
            sol_aug.dual_gap_rel < 0.01,
            "Prager-Synge dual gap must be < 1%, got {}",
            sol_aug.dual_gap_rel
        );
        assert!(
            sol_aug.max_penetration <= 1e-12,
            "zero penetration violated: {}",
            sol_aug.max_penetration
        );
        assert!(
            sol_aug.patch_augmentations >= 1,
            "expected V_{{dA}} patch augmentations on active-set change"
        );
        let cert = sol_aug
            .ritz_cert
            .expect("ritz_cert must be populated on ContactAlSsnSolution");
        assert!(
            cert.cond_est.is_finite() && cert.cond_est >= 1.0 && cert.iters > 0,
            "invalid Ritz certificate: {cert:?}"
        );

        let speedup = sol_static.total_pcg_iters as f64 / sol_aug.total_pcg_iters.max(1) as f64;
        assert!(
            speedup >= 1.8,
            "Track 3B DoD requires >= 1.8x inner PCG iter reduction: static={} vs aug={} (ratio={speedup:.2}x, ritz={cert:?}, inj={}, augs={})",
            sol_static.total_pcg_iters,
            sol_aug.total_pcg_iters,
            sol_aug.ritz_injections,
            sol_aug.patch_augmentations,
        );
    }

    #[test]
    fn dynamic_ritz_injection_triggers_when_cond_exceeds_threshold_and_certifies() {
        let (nx, ny) = (12, 12);
        let n = nx * ny;
        let (k0, spec0, _, mass, _) = build_high_contrast_contact_fixture(nx, ny, 1.0e3);
        let v_null = vec![vec![1.0; n]];
        let thin_basis =
            DeflationBasis::from_raw_columns(&spec0, &[], &v_null, 1, 2.0 / 3.0).expect("thin");

        let mut c_trip = Vec::new();
        let mut gap = Vec::new();
        for i in 2..(nx - 2) {
            let idx = (ny / 2) * nx + i;
            c_trip.push((gap.len(), idx, 1.0));
            gap.push(-0.02);
        }
        let c_mat = CsrMatrix::from_triplets(gap.len(), n, &c_trip).expect("C");
        let f_rhs: Vec<f64> = (0..n)
            .map(|idx| if idx / nx == ny / 2 { -20.0 } else { 0.2 })
            .collect();

        let ctx = ContactDeflationCtx {
            base_spec: &spec0,
            base_basis: &thin_basis,
            local_precond: None,
            spd_floor_diag: Some(&mass),
        };
        let cfg = ContactAlSsnConfig {
            max_outer_iters: 25,
            pcg_tol: 1e-9,
            pcg_max_iters: 500,
            dual_gap_tol: 1e-2,
            initial_rho: 20.0,
            rho_growth: 1.0,
            max_rho: 1e6,
            enable_contact_patch_augmentation: true,
            ritz_cond_threshold: 5.0,
            max_patch_modes: 4,
            patch_smoother_sweeps: 2,
            max_ritz_injections: 4,
        };
        let sol =
            MatrixFreeContactAlSsn::solve_with_deflation(&k0, &f_rhs, &c_mat, &gap, &ctx, cfg)
                .expect("dynamic Ritz AL-SSN");
        assert!(sol.certified, "dual_gap={}", sol.dual_gap_rel);
        assert!(sol.max_penetration <= 1e-12);
        assert!(sol.ritz_cert.is_some());
        assert!(
            sol.ritz_injections >= 1,
            "expected dynamic Ritz vector injection when cond_est > threshold, cert={:?}",
            sol.ritz_cert
        );
    }
}
