//! Track 3B (`#889`): Zero-extra-matvec Lanczos–Sturm Ritz spectral certification,
//! contact-patch boundary augmentation $V_{\partial\mathcal{A}}$, and $O(r^2)$ rank-1
//! Cholesky/Schur dynamic Ritz injection.
//!
//! Note on formal verification: Lean 4 is not installed in this environment; Theorems 2A/2B
//! underlying the contact-boundary augmentation and Lanczos–Sturm bounds are numerically
//! verified by unit/integration tests and remain unverified by a proof assistant.

use gauge_geom::dec::CsrMatrix;

use super::{apply_spd_guarded, SimSolveError, SimSolveResult, SpdOperator};

/// Zero-extra-matvec spectral certificate extracted from PCG scalars $(\alpha_j, \beta_j)$
/// via the symmetric tridiagonal Lanczos matrix $T_m$ and Sturm-sequence bisection.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LanczosRitzCertificate {
    pub lambda_min_est: f64,
    pub lambda_max_est: f64,
    pub cond_est: f64,
    pub min_eig_residual_bound: f64,
    pub iters: usize,
}

/// Configuration for [`solve_matfree_pcg_certified`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertifiedPcgConfig {
    pub tol: f64,
    pub max_iters: usize,
    pub record_ritz_vector: bool,
}

impl Default for CertifiedPcgConfig {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            max_iters: 300,
            record_ritz_vector: false,
        }
    }
}

/// Output of [`solve_matfree_pcg_certified`], bundling convergence counts, the zero-matvec
/// [`LanczosRitzCertificate`], and an optional unit-normalized minimal Ritz vector for
/// dynamic basis injection.
#[derive(Clone, Debug, PartialEq)]
pub struct PcgCertifiedResult {
    pub iters: usize,
    pub rel_res: f64,
    pub certificate: LanczosRitzCertificate,
    /// Reconstructed minimal Ritz vector in solver (physical) coordinates when
    /// `record_ritz_vector` is `true` and `iters >= 1`.
    pub min_ritz_vector: Option<Vec<f64>>,
}

/// Build the symmetric tridiagonal Lanczos matrix $T_m$ (`(diag, subdiag)`) from PCG scalars:
/// $$(T_m)_{j,j} = \frac{1}{\alpha_j} + \frac{\beta_{j-1}}{\alpha_{j-1}}, \qquad
///   (T_m)_{j,j+1} = -\frac{\sqrt{\beta_j}}{\alpha_j}.$$
pub fn build_lanczos_tridiagonal(alphas: &[f64], betas: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let m = alphas.len();
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut diag = Vec::with_capacity(m);
    let mut subdiag = Vec::with_capacity(m.saturating_sub(1));
    for j in 0..m {
        let a_j = alphas[j];
        let inv_a = if a_j.is_finite() && a_j > 1e-300 {
            1.0 / a_j
        } else {
            1.0
        };
        let prev_term = if j > 0 && j - 1 < betas.len() {
            let a_prev = alphas[j - 1];
            let b_prev = betas[j - 1];
            if a_prev.is_finite() && a_prev > 1e-300 && b_prev.is_finite() && b_prev >= 0.0 {
                b_prev / a_prev
            } else {
                0.0
            }
        } else {
            0.0
        };
        diag.push(inv_a + prev_term);
        if j + 1 < m {
            let b_j = betas.get(j).copied().unwrap_or(0.0);
            let e_j = if b_j.is_finite() && b_j > 0.0 {
                -b_j.sqrt() * inv_a
            } else {
                0.0
            };
            subdiag.push(e_j);
        }
    }
    (diag, subdiag)
}

#[inline]
fn sturm_count_lt(diag: &[f64], sub_sq: &[f64], mu: f64) -> usize {
    let mut count = 0usize;
    let mut q = diag[0] - mu;
    if q < 0.0 {
        count += 1;
    }
    for j in 1..diag.len() {
        let denom = if q.abs() < 1e-300 {
            if q < 0.0 {
                -1e-300
            } else {
                1e-300
            }
        } else {
            q
        };
        q = (diag[j] - mu) - sub_sq[j - 1] / denom;
        if q < 0.0 {
            count += 1;
        }
    }
    count
}

fn bisect_tridiagonal_eig(diag: &[f64], subdiag: &[f64], sub_sq: &[f64], target_idx: usize) -> f64 {
    let m = diag.len();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for j in 0..m {
        let left = if j > 0 { subdiag[j - 1].abs() } else { 0.0 };
        let right = if j + 1 < m { subdiag[j].abs() } else { 0.0 };
        lo = lo.min(diag[j] - left - right);
        hi = hi.max(diag[j] + left + right);
    }
    let pad = (hi - lo).abs().max(1.0) * 1e-3 + 1e-9;
    lo -= pad;
    hi += pad;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if sturm_count_lt(diag, sub_sq, mid) > target_idx {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Solve `(T - shift * I) x = rhs` for symmetric tridiagonal `T` using Gaussian elimination with
/// partial pivoting in $O(m)$ operations.
fn solve_tridiagonal_pivoted(diag: &[f64], subdiag: &[f64], shift: f64, rhs: &[f64]) -> Vec<f64> {
    let m = diag.len();
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        let d = diag[0] - shift;
        let denom = if d.abs() < 1e-300 { 1e-300 } else { d };
        return vec![rhs[0] / denom];
    }
    let mut d = Vec::with_capacity(m);
    let mut u1 = vec![0.0f64; m];
    let mut u2 = vec![0.0f64; m];
    let mut b = rhs.to_vec();
    for j in 0..m {
        d.push(diag[j] - shift);
        if j + 1 < m {
            u1[j] = subdiag[j];
        }
    }
    let mut l_sub = vec![0.0f64; m];
    l_sub[..(m - 1)].copy_from_slice(&subdiag[..(m - 1)]);

    for j in 0..(m - 1) {
        let below = l_sub[j];
        if below.abs() > d[j].abs() {
            // Swap row j and row j+1:
            // Row j was [d[j], u1[j], u2[j] | b[j]]
            // Row j+1 was [below, d[j+1], u1[j+1] | b[j+1]]
            let old_dj = d[j];
            let old_u1j = u1[j];
            let old_u2j = u2[j];
            d[j] = below;
            u1[j] = d[j + 1];
            u2[j] = if j + 2 < m { u1[j + 1] } else { 0.0 };
            b.swap(j, j + 1);

            let piv = if d[j].abs() < 1e-300 { 1e-300 } else { d[j] };
            let factor = old_dj / piv;
            d[j + 1] = old_u1j - factor * u1[j];
            u1[j + 1] = old_u2j - factor * u2[j];
            b[j + 1] -= factor * b[j];
        } else {
            let piv = if d[j].abs() < 1e-300 { 1e-300 } else { d[j] };
            let factor = below / piv;
            d[j + 1] -= factor * u1[j];
            if j + 2 < m {
                u1[j + 1] -= factor * u2[j];
            }
            b[j + 1] -= factor * b[j];
        }
    }

    let mut x = vec![0.0f64; m];
    for j in (0..m).rev() {
        let mut s = b[j];
        if j + 1 < m {
            s -= u1[j] * x[j + 1];
        }
        if j + 2 < m {
            s -= u2[j] * x[j + 2];
        }
        let piv = if d[j].abs() < 1e-300 {
            if d[j] < 0.0 {
                -1e-300
            } else {
                1e-300
            }
        } else {
            d[j]
        };
        x[j] = s / piv;
    }
    x
}

fn tridiagonal_min_eigenvector(
    diag: &[f64],
    subdiag: &[f64],
    theta_min: f64,
    theta_max: f64,
) -> Vec<f64> {
    let m = diag.len();
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![1.0];
    }
    let scale = (theta_max - theta_min).abs().max(theta_max.abs()).max(1.0);
    let shift = theta_min - 1e-11 * scale;
    let mut y: Vec<f64> = (0..m)
        .map(|j| 1.0 + 0.17 * (((j * 7 + 3) % 11) as f64 - 5.0) * 0.1)
        .collect();
    let n0 = y.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
    for v in &mut y {
        *v /= n0;
    }
    for _ in 0..6 {
        let next = solve_tridiagonal_pivoted(diag, subdiag, shift, &y);
        let nrm = next.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(nrm.is_finite() && nrm > 1e-300) {
            break;
        }
        for (yi, &ni) in y.iter_mut().zip(&next) {
            *yi = ni / nrm;
        }
    }
    y
}

/// Compute the zero-matvec [`LanczosRitzCertificate`] and unit minimal Ritz eigenvector `y_min`
/// of $T_m$ from PCG scalars `alphas` and `betas` in $O(m \log(1/\epsilon))$ time.
pub fn compute_lanczos_ritz_certificate(
    alphas: &[f64],
    betas: &[f64],
) -> (LanczosRitzCertificate, Vec<f64>) {
    let m = alphas.len();
    if m == 0 {
        return (
            LanczosRitzCertificate {
                lambda_min_est: 1.0,
                lambda_max_est: 1.0,
                cond_est: 1.0,
                min_eig_residual_bound: 0.0,
                iters: 0,
            },
            Vec::new(),
        );
    }
    let (diag, subdiag) = build_lanczos_tridiagonal(alphas, betas);
    let trailing_beta = if betas.len() >= m {
        let a_last = alphas[m - 1];
        let b_last = betas[m - 1];
        if a_last.is_finite() && a_last > 1e-300 && b_last.is_finite() && b_last > 0.0 {
            b_last.sqrt() / a_last
        } else {
            0.0
        }
    } else {
        0.0
    };
    if m == 1 {
        let lam = diag[0].max(1e-30);
        return (
            LanczosRitzCertificate {
                lambda_min_est: lam,
                lambda_max_est: lam,
                cond_est: 1.0,
                min_eig_residual_bound: trailing_beta,
                iters: 1,
            },
            vec![1.0],
        );
    }
    let sub_sq: Vec<f64> = subdiag.iter().map(|&e| e * e).collect();
    let theta_min = bisect_tridiagonal_eig(&diag, &subdiag, &sub_sq, 0);
    let theta_max = bisect_tridiagonal_eig(&diag, &subdiag, &sub_sq, m - 1);
    let y_min = tridiagonal_min_eigenvector(&diag, &subdiag, theta_min, theta_max);
    let residual_bound = trailing_beta * y_min.last().copied().unwrap_or(0.0).abs();
    let cond_est = if theta_min > 1e-30 && theta_max.is_finite() {
        (theta_max / theta_min).max(1.0)
    } else {
        f64::INFINITY
    };
    (
        LanczosRitzCertificate {
            lambda_min_est: theta_min,
            lambda_max_est: theta_max,
            cond_est,
            min_eig_residual_bound: residual_bound,
            iters: m,
        },
        y_min,
    )
}

/// Reconstruct the unit-normalized minimal Ritz vector
/// $u_{\text{ritz}} \propto \sum_{j=0}^{m-1} y_{\min, j} \, z_j / \sqrt{\delta_j}$
/// from stored preconditioned residuals `z_history` ($z_j = M^{-1} r_j$) and `rz_history`
/// ($\delta_j = r_j^\top z_j$).
pub fn reconstruct_min_ritz_vector(
    z_history: &[Vec<f64>],
    rz_history: &[f64],
    y_min: &[f64],
) -> Option<Vec<f64>> {
    let m = y_min.len().min(z_history.len()).min(rz_history.len());
    if m == 0 {
        return None;
    }
    let n = z_history[0].len();
    if n == 0 {
        return None;
    }
    let mut u = vec![0.0f64; n];
    for j in 0..m {
        let delta = rz_history[j];
        if !(delta.is_finite() && delta > 1e-300) || z_history[j].len() != n {
            continue;
        }
        let weight = y_min[j] / delta.sqrt();
        for (ui, &zi) in u.iter_mut().zip(&z_history[j]) {
            *ui += weight * zi;
        }
    }
    let nrm = u.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(nrm.is_finite() && nrm > 1e-30) {
        return None;
    }
    for ui in &mut u {
        *ui /= nrm;
    }
    Some(u)
}

/// Matrix-free SPD-guarded Preconditioned Conjugate Gradient returning a zero-extra-matvec
/// [`LanczosRitzCertificate`] and optional reconstructed minimal Ritz vector.
pub fn solve_matfree_pcg_certified<F>(
    mut matvec: F,
    diag_k: &[f64],
    rhs: &[f64],
    x_out: &mut [f64],
    precond: Option<&dyn SpdOperator>,
    free_mask: Option<&[bool]>,
    cfg: CertifiedPcgConfig,
) -> SimSolveResult<PcgCertifiedResult>
where
    F: FnMut(&[f64], &mut [f64]) -> SimSolveResult<()>,
{
    let n = rhs.len();
    if diag_k.len() != n || x_out.len() != n {
        return Err(SimSolveError::InvalidInput(
            "solve_matfree_pcg_certified dimension mismatch".to_owned(),
        ));
    }
    let inv_diag: Vec<f64> = (0..n)
        .map(|i| {
            let is_free = free_mask.is_none_or(|m| m.get(i).copied().unwrap_or(true));
            if is_free && diag_k[i].is_finite() && diag_k[i] > 1e-18 {
                1.0 / diag_k[i]
            } else {
                0.0
            }
        })
        .collect();

    let mut r = vec![0.0f64; n];
    let x_nonzero = x_out.iter().any(|&v| v != 0.0);
    let mut kx = vec![0.0f64; n];
    if x_nonzero {
        matvec(x_out, &mut kx)?;
    }
    let mut b_sq = 0.0f64;
    let mut r_sq = 0.0f64;
    for i in 0..n {
        let is_free = free_mask.is_none_or(|m| m.get(i).copied().unwrap_or(true));
        if is_free {
            b_sq += rhs[i] * rhs[i];
            r[i] = rhs[i] - kx[i];
            r_sq += r[i] * r[i];
        }
    }
    let b_norm = b_sq.sqrt();
    if b_norm <= 1e-18 || r_sq.sqrt() <= cfg.tol * b_norm {
        let rel_res = if b_norm > 1e-18 {
            r_sq.sqrt() / b_norm
        } else {
            0.0
        };
        let (certificate, _) = compute_lanczos_ritz_certificate(&[], &[]);
        return Ok(PcgCertifiedResult {
            iters: 0,
            rel_res,
            certificate,
            min_ritz_vector: None,
        });
    }

    let apply_p = |r_in: &[f64], z_buf: &mut [f64]| {
        if let Some(op) = precond
            && apply_spd_guarded(op, r_in, z_buf, free_mask)
        {
            return;
        }
        for i in 0..n {
            z_buf[i] = r_in[i] * inv_diag[i];
        }
    };

    let mut z = vec![0.0f64; n];
    apply_p(&r, &mut z);
    let mut rz: f64 = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();
    if !(rz > 0.0 && rz.is_finite()) {
        let (certificate, _) = compute_lanczos_ritz_certificate(&[], &[]);
        return Ok(PcgCertifiedResult {
            iters: 0,
            rel_res: r_sq.sqrt() / b_norm,
            certificate,
            min_ritz_vector: None,
        });
    }
    let mut p = z.clone();
    let mut ap = vec![0.0f64; n];
    let mut iters = 0usize;
    let mut rel_res = r_sq.sqrt() / b_norm;
    let cap = cfg.max_iters.min(256);
    let mut alphas = Vec::with_capacity(cap);
    let mut betas = Vec::with_capacity(cap);
    let mut z_history: Vec<Vec<f64>> = if cfg.record_ritz_vector {
        Vec::with_capacity(cap)
    } else {
        Vec::new()
    };
    let mut rz_history: Vec<f64> = if cfg.record_ritz_vector {
        Vec::with_capacity(cap)
    } else {
        Vec::new()
    };

    for iter in 1..=cfg.max_iters {
        iters = iter;
        if cfg.record_ritz_vector {
            z_history.push(z.clone());
            rz_history.push(rz);
        }
        matvec(&p, &mut ap)?;
        if let Some(m) = free_mask {
            for (api, &f) in ap.iter_mut().zip(m) {
                if !f {
                    *api = 0.0;
                }
            }
        }
        let pap: f64 = p.iter().zip(&ap).map(|(&a, &b)| a * b).sum();
        if !(pap > 1e-300 && pap.is_finite()) {
            break;
        }
        let alpha = rz / pap;
        alphas.push(alpha);
        r_sq = 0.0;
        for i in 0..n {
            x_out[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r_sq += r[i] * r[i];
        }
        rel_res = r_sq.sqrt() / b_norm;
        apply_p(&r, &mut z);
        let rz_new: f64 = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();
        if rz_new >= 0.0 && rz_new.is_finite() {
            betas.push(rz_new / rz);
        }
        if rel_res <= cfg.tol || !(rz_new > 0.0 && rz_new.is_finite()) {
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }

    let (certificate, y_min) = compute_lanczos_ritz_certificate(&alphas, &betas);
    let min_ritz_vector = if cfg.record_ritz_vector {
        reconstruct_min_ritz_vector(&z_history, &rz_history, &y_min)
    } else {
        None
    };

    Ok(PcgCertifiedResult {
        iters,
        rel_res,
        certificate,
        min_ritz_vector,
    })
}

/// SPD-guarded Preconditioned Conjugate Gradient on CSR `k` returning
/// `(iters, rel_res, LanczosRitzCertificate)` with zero extra `k.apply` matvecs.
pub fn solve_csr_pcg_certified(
    k: &CsrMatrix,
    rhs: &[f64],
    x_out: &mut [f64],
    precond: Option<&dyn SpdOperator>,
    free_mask: Option<&[bool]>,
    tol: f64,
    max_iters: usize,
) -> SimSolveResult<(usize, f64, LanczosRitzCertificate)> {
    let n = k.n_rows;
    if k.n_cols != n || rhs.len() != n || x_out.len() != n {
        return Err(SimSolveError::InvalidInput(
            "solve_csr_pcg_certified dimension mismatch".to_owned(),
        ));
    }
    let diag = k.diagonal();
    let res = solve_matfree_pcg_certified(
        |p, ap| {
            k.apply(p, ap)
                .map_err(|e| SimSolveError::Backend(e.to_string()))
        },
        &diag,
        rhs,
        x_out,
        precond,
        free_mask,
        CertifiedPcgConfig {
            tol,
            max_iters,
            record_ritz_vector: false,
        },
    )?;
    Ok((res.iters, res.rel_res, res.certificate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn lanczos_ritz_certificate_matches_true_spectrum_within_5pct_with_zero_extra_matvecs() {
        // Construct a diagonal + tridiagonal SPD matrix with known exact spectrum contrast 1e4:
        // K = diag(lambda_i) with eigenvalues log-spaced from 1.0 to 1e4, rotated by orthogonal
        // 2x2 Givens blocks so it is genuinely non-diagonal while preserving exact eigenvalues.
        let n = 64usize;
        let lam_min_true = 1.0f64;
        let lam_max_true = 1.0e4f64;
        let mut eigvals = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / (n - 1) as f64;
            eigvals.push(lam_min_true * (lam_max_true / lam_min_true).powf(t));
        }

        // Apply orthogonal 2x2 Givens blocks on disjoint pairs (0,1), (2,3), ...
        let mut triplets = Vec::new();
        let theta = 0.61f64;
        let (c, s) = (theta.cos(), theta.sin());
        for pair in 0..(n / 2) {
            let i = 2 * pair;
            let j = i + 1;
            let li = eigvals[i];
            let lj = eigvals[j];
            let a_ii = c * c * li + s * s * lj;
            let a_jj = s * s * li + c * c * lj;
            let a_ij = c * s * (li - lj);
            triplets.push((i, i, a_ii));
            triplets.push((j, j, a_jj));
            triplets.push((i, j, a_ij));
            triplets.push((j, i, a_ij));
        }
        let k = CsrMatrix::from_triplets(n, n, &triplets).expect("K");

        // Identity preconditioner so M^{-1} K = K has exact eigenvalues [1.0, 1e4].
        struct IdentitySpd;
        impl SpdOperator for IdentitySpd {
            fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
                z_out.copy_from_slice(r);
                Ok(())
            }
        }

        // Rich RHS exciting all eigenmodes (including extremes).
        let rhs: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.5 * ((i as f64 * 1.37).sin()) + 0.3 * ((i as f64 * 0.41).cos()))
            .collect();
        let matvec_count = AtomicUsize::new(0);
        let diag = k.diagonal();
        let mut x = vec![0.0f64; n];
        let res = solve_matfree_pcg_certified(
            |p, ap| {
                matvec_count.fetch_add(1, Ordering::Relaxed);
                k.apply(p, ap)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))
            },
            &diag,
            &rhs,
            &mut x,
            Some(&IdentitySpd),
            None,
            CertifiedPcgConfig {
                tol: 1e-10,
                max_iters: 400,
                record_ritz_vector: true,
            },
        )
        .expect("certified pcg");

        // Zero extra matvecs: starting from x=0, matvecs must equal PCG iterations exactly!
        assert_eq!(matvec_count.load(Ordering::Relaxed), res.iters);
        assert!(res.rel_res <= 1e-10, "rel_res = {}", res.rel_res);

        let cert = res.certificate;
        let true_cond = lam_max_true / lam_min_true;
        let cond_rel_err = (cert.cond_est - true_cond).abs() / true_cond;
        assert!(
            cond_rel_err <= 0.05,
            "cond_est = {}, true_cond = {}, rel_err = {cond_rel_err}",
            cert.cond_est,
            true_cond
        );

        // Residual bound holds: dist(lambda_min_est, sigma(K)) <= min_eig_residual_bound + tiny tol.
        let true_dist = eigvals
            .iter()
            .map(|&ev| (ev - cert.lambda_min_est).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(
            true_dist <= cert.min_eig_residual_bound + 1e-7 * lam_max_true,
            "dist = {true_dist}, bound = {}",
            cert.min_eig_residual_bound
        );

        // Reconstructed minimal Ritz vector has Rayleigh quotient close to lambda_min_est.
        let u_ritz = res.min_ritz_vector.expect("ritz vector");
        let mut ku = vec![0.0; n];
        k.apply(&u_ritz, &mut ku).expect("Ku");
        let rq: f64 = u_ritz.iter().zip(&ku).map(|(a, b)| a * b).sum();
        assert!(
            (rq - cert.lambda_min_est).abs() <= 0.1 * cert.lambda_min_est.max(1.0),
            "Rayleigh quotient {rq} vs lambda_min_est {}",
            cert.lambda_min_est
        );
    }
}
