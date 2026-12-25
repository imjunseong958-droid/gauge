//! Track 9 Paige–Saunders Preconditioned MINRES for symmetric indefinite 2-block saddle-point
//! systems (such as monolithic Added-Mass FSI).
//!
//! Solves
//! $$\begin{bmatrix} A & B^\top \\ B & -C \end{bmatrix} \begin{bmatrix} x_u \\ x_p \end{bmatrix}
//!   = \begin{bmatrix} b_u \\ b_p \end{bmatrix}$$
//! with an exact SPD block-diagonal preconditioner $M = \operatorname{blkdiag}(P_u, P_p)$ via
//! [`SaddlePreconditioner`] (automatically falling back to identity preconditioning if a
//! preconditioner is omitted or violates $r^\top z > 0$).

use super::{apply_spd_guarded, SaddlePreconditioner, SimSolveError, SimSolveResult, SpdOperator};
use gauge_geom::dec::CsrMatrix;
use serde::{Deserialize, Serialize};

/// Stopping controls for [`solve_preconditioned_minres`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MinresConfig {
    pub max_iters: usize,
    pub rel_tol: f64,
}

impl Default for MinresConfig {
    fn default() -> Self {
        Self {
            max_iters: 200,
            rel_tol: 1e-6,
        }
    }
}

/// Solution and convergence diagnostics returned by [`solve_preconditioned_minres`].
#[derive(Clone, Debug, PartialEq)]
pub struct MinresSolution {
    pub x_u: Vec<f64>,
    pub x_p: Vec<f64>,
    pub iters: usize,
    pub residual_norm: f64,
    pub converged: bool,
    pub fallback_used: bool,
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Paige–Saunders Preconditioned MINRES for symmetric indefinite 2-block saddle-point systems.
///
/// `matvec(u, p, out_u, out_p)` MUST be symmetric: $\langle x, K y \rangle = \langle y, K x \rangle$.
/// `precond` MUST be symmetric positive-definite ($M^{-1} = M^{-\top} \succ 0$); if a step
/// produces a non-positive or non-finite inner product, the solver automatically retries with
/// identity preconditioning so it never silently diverges.
pub fn solve_preconditioned_minres<F>(
    rhs_u: &[f64],
    rhs_p: &[f64],
    mut matvec: F,
    precond: Option<&dyn SaddlePreconditioner>,
    cfg: &MinresConfig,
) -> SimSolveResult<MinresSolution>
where
    F: FnMut(&[f64], &[f64], &mut [f64], &mut [f64]),
{
    if !(cfg.rel_tol.is_finite() && cfg.rel_tol >= 0.0) {
        return Err(SimSolveError::InvalidInput(
            "MINRES rel_tol must be finite and non-negative".to_owned(),
        ));
    }
    if !rhs_u.iter().all(|v| v.is_finite()) || !rhs_p.iter().all(|v| v.is_finite()) {
        return Err(SimSolveError::InvalidInput(
            "MINRES rhs vectors must be finite".to_owned(),
        ));
    }

    if let Some(p) = precond
        && let Some(sol) = run_minres_core(rhs_u, rhs_p, &mut matvec, Some(p), cfg)
    {
        return Ok(sol);
    }

    let mut fallback = run_minres_core(rhs_u, rhs_p, &mut matvec, None, cfg).ok_or_else(|| {
        SimSolveError::ConvergenceFailed("unpreconditioned MINRES breakdown".to_owned())
    })?;
    fallback.fallback_used = precond.is_some();
    Ok(fallback)
}

fn run_minres_core<F>(
    rhs_u: &[f64],
    rhs_p: &[f64],
    matvec: &mut F,
    precond: Option<&dyn SaddlePreconditioner>,
    cfg: &MinresConfig,
) -> Option<MinresSolution>
where
    F: FnMut(&[f64], &[f64], &mut [f64], &mut [f64]),
{
    let nu = rhs_u.len();
    let np = rhs_p.len();
    let mut x_u = vec![0.0; nu];
    let mut x_p = vec![0.0; np];

    let b_norm = (dot(rhs_u, rhs_u) + dot(rhs_p, rhs_p)).sqrt();
    if b_norm <= 1e-15 {
        return Some(MinresSolution {
            x_u,
            x_p,
            iters: 0,
            residual_norm: 0.0,
            converged: true,
            fallback_used: false,
        });
    }

    let apply_p = |ru: &[f64], rp: &[f64], zu: &mut [f64], zp: &mut [f64]| -> Option<f64> {
        if let Some(op) = precond {
            op.apply_saddle(ru, rp, zu, zp).ok()?;
            if !zu.iter().all(|v| v.is_finite()) || !zp.iter().all(|v| v.is_finite()) {
                return None;
            }
        } else {
            zu.copy_from_slice(ru);
            zp.copy_from_slice(rp);
        }
        let vz = dot(ru, zu) + dot(rp, zp);
        vz.is_finite().then_some(vz)
    };

    let mut v_prev_u = vec![0.0; nu];
    let mut v_prev_p = vec![0.0; np];
    let mut v_raw_u = rhs_u.to_vec();
    let mut v_raw_p = rhs_p.to_vec();
    let mut z_raw_u = vec![0.0; nu];
    let mut z_raw_p = vec![0.0; np];

    let vz0 = apply_p(&v_raw_u, &v_raw_p, &mut z_raw_u, &mut z_raw_p)?;
    if vz0 <= 1e-30 {
        return None;
    }
    let beta1 = vz0.sqrt();
    let inv_beta1 = 1.0 / beta1;

    let mut v_u: Vec<f64> = v_raw_u.iter().map(|&v| v * inv_beta1).collect();
    let mut v_p: Vec<f64> = v_raw_p.iter().map(|&v| v * inv_beta1).collect();
    let mut z_u: Vec<f64> = z_raw_u.iter().map(|&v| v * inv_beta1).collect();
    let mut z_p: Vec<f64> = z_raw_p.iter().map(|&v| v * inv_beta1).collect();

    let mut w_old_u = vec![0.0; nu];
    let mut w_old_p = vec![0.0; np];
    let mut w_u = vec![0.0; nu];
    let mut w_p = vec![0.0; np];
    let mut w_new_u = vec![0.0; nu];
    let mut w_new_p = vec![0.0; np];
    let mut q_u = vec![0.0; nu];
    let mut q_p = vec![0.0; np];

    let (mut c_old, mut s_old) = (1.0f64, 0.0f64);
    let (mut c, mut s) = (1.0f64, 0.0f64);
    let mut eta = beta1;
    let mut beta_prev = 0.0f64;
    let mut iters = 0usize;

    for it in 1..=cfg.max_iters.max(1) {
        q_u.fill(0.0);
        q_p.fill(0.0);
        matvec(&z_u, &z_p, &mut q_u, &mut q_p);
        let alpha = dot(&z_u, &q_u) + dot(&z_p, &q_p);
        if !alpha.is_finite() {
            return None;
        }

        for i in 0..nu {
            v_raw_u[i] = q_u[i] - alpha * v_u[i] - beta_prev * v_prev_u[i];
        }
        for i in 0..np {
            v_raw_p[i] = q_p[i] - alpha * v_p[i] - beta_prev * v_prev_p[i];
        }
        let vz_next = apply_p(&v_raw_u, &v_raw_p, &mut z_raw_u, &mut z_raw_p)?;
        if vz_next < -1e-12 * beta1 * beta1 {
            return None;
        }
        let beta_next = vz_next.max(0.0).sqrt();

        let delta1 = s_old * beta_prev;
        let eps1 = c_old * beta_prev;
        let delta2 = c * eps1 + s * alpha;
        let gamma_bar = -s * eps1 + c * alpha;

        let rho = gamma_bar.hypot(beta_next);
        if !(rho > 1e-24 && rho.is_finite()) {
            break;
        }
        let c_new = gamma_bar / rho;
        let s_new = beta_next / rho;
        let inv_rho = 1.0 / rho;

        for i in 0..nu {
            w_new_u[i] = (z_u[i] - delta2 * w_u[i] - delta1 * w_old_u[i]) * inv_rho;
        }
        for i in 0..np {
            w_new_p[i] = (z_p[i] - delta2 * w_p[i] - delta1 * w_old_p[i]) * inv_rho;
        }

        let step_scale = c_new * eta;
        for i in 0..nu {
            x_u[i] += step_scale * w_new_u[i];
        }
        for i in 0..np {
            x_p[i] += step_scale * w_new_p[i];
        }
        eta *= -s_new;
        iters = it;

        if eta.abs() <= cfg.rel_tol * beta1 || beta_next <= 1e-15 {
            q_u.fill(0.0);
            q_p.fill(0.0);
            matvec(&x_u, &x_p, &mut q_u, &mut q_p);
            let mut res_sq = 0.0;
            for i in 0..nu {
                let r = rhs_u[i] - q_u[i];
                res_sq += r * r;
            }
            for i in 0..np {
                let r = rhs_p[i] - q_p[i];
                res_sq += r * r;
            }
            let true_res = res_sq.sqrt();
            if true_res <= cfg.rel_tol * b_norm || beta_next <= 1e-15 {
                return Some(MinresSolution {
                    x_u,
                    x_p,
                    iters,
                    residual_norm: true_res,
                    converged: true_res <= cfg.rel_tol * b_norm,
                    fallback_used: false,
                });
            }
        }

        w_old_u.copy_from_slice(&w_u);
        w_old_p.copy_from_slice(&w_p);
        w_u.copy_from_slice(&w_new_u);
        w_p.copy_from_slice(&w_new_p);
        c_old = c;
        s_old = s;
        c = c_new;
        s = s_new;
        v_prev_u.copy_from_slice(&v_u);
        v_prev_p.copy_from_slice(&v_p);
        let inv_bn = 1.0 / beta_next;
        for i in 0..nu {
            v_u[i] = v_raw_u[i] * inv_bn;
            z_u[i] = z_raw_u[i] * inv_bn;
        }
        for i in 0..np {
            v_p[i] = v_raw_p[i] * inv_bn;
            z_p[i] = z_raw_p[i] * inv_bn;
        }
        beta_prev = beta_next;
    }

    q_u.fill(0.0);
    q_p.fill(0.0);
    matvec(&x_u, &x_p, &mut q_u, &mut q_p);
    let mut res_sq = 0.0;
    for i in 0..nu {
        let r = rhs_u[i] - q_u[i];
        res_sq += r * r;
    }
    for i in 0..np {
        let r = rhs_p[i] - q_p[i];
        res_sq += r * r;
    }
    let true_res = res_sq.sqrt();
    Some(MinresSolution {
        x_u,
        x_p,
        iters,
        residual_norm: true_res,
        converged: true_res <= cfg.rel_tol * b_norm,
        fallback_used: false,
    })
}

/// SPD-guarded Preconditioned Conjugate Gradient on any symmetric positive-definite [`CsrMatrix`]
/// with automatic Jacobi fallback if a supplied [`SpdOperator`] violates $r^\top z > 0$.
pub fn solve_csr_pcg(
    k: &CsrMatrix,
    rhs: &[f64],
    x_out: &mut [f64],
    precond: Option<&dyn SpdOperator>,
    free_mask: Option<&[bool]>,
    tol: f64,
    max_iters: usize,
) -> SimSolveResult<(usize, f64)> {
    let n = k.n_rows;
    if k.n_cols != n || rhs.len() != n || x_out.len() != n {
        return Err(SimSolveError::InvalidInput(
            "solve_csr_pcg dimension mismatch".to_owned(),
        ));
    }
    let diag = k.diagonal();
    let inv_diag: Vec<f64> = (0..n)
        .map(|i| {
            let is_free = free_mask.is_none_or(|m| m.get(i).copied().unwrap_or(true));
            if is_free && diag[i].is_finite() && diag[i] > 1e-18 {
                1.0 / diag[i]
            } else {
                0.0
            }
        })
        .collect();

    let mut r = vec![0.0f64; n];
    let mut kx = vec![0.0f64; n];
    k.apply(x_out, &mut kx)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let mut b_sq = 0.0f64;
    let mut r_sq = 0.0f64;
    for i in 0..n {
        let is_free = free_mask.is_none_or(|m| m.get(i).copied().unwrap_or(true));
        if is_free {
            b_sq += rhs[i] * rhs[i];
            r[i] = rhs[i] - kx[i];
            r_sq += r[i] * r[i];
        } else {
            r[i] = 0.0;
        }
    }
    let b_norm = b_sq.sqrt();
    if b_norm <= 1e-18 || r_sq.sqrt() <= tol * b_norm {
        return Ok((
            0,
            if b_norm > 1e-18 {
                r_sq.sqrt() / b_norm
            } else {
                0.0
            },
        ));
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
        return Ok((0, r_sq.sqrt() / b_norm));
    }
    let mut p = z.clone();
    let mut ap = vec![0.0f64; n];
    let mut iters = 0usize;
    let mut rel_res = r_sq.sqrt() / b_norm;

    for iter in 1..=max_iters {
        iters = iter;
        k.apply(&p, &mut ap)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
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
        r_sq = 0.0;
        for i in 0..n {
            x_out[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r_sq += r[i] * r[i];
        }
        rel_res = r_sq.sqrt() / b_norm;
        if rel_res <= tol {
            break;
        }
        apply_p(&r, &mut z);
        let rz_new: f64 = r.iter().zip(&z).map(|(&a, &b)| a * b).sum();
        if !(rz_new > 0.0 && rz_new.is_finite()) {
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    Ok((iters, rel_res))
}

/// Conservation and energy-passivity metrics for deterministic subgrid closures (e.g. Wave-Packet SGS).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClosureMetrics {
    pub momentum_residual: [f64; 3],
    pub kinetic_energy_before: f64,
    pub kinetic_energy_after: f64,
    pub energy_clamped: bool,
}

/// Telemetry returned by a Mode-2 subgrid turbulence closure step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubgridClosureReport {
    pub ke_before: f32,
    pub ke_after: f32,
    pub sgs_energy_before: f32,
    pub sgs_energy_after: f32,
    pub momentum_drift: f32,
    pub rev_flux_norm: f32,
    pub backscatter_ke: f32,
    pub max_shear_dt: f32,
    pub bkm_triggered: bool,
}

/// Exact discrete-time Metriplectic / GENERIC passivity check.
#[inline]
pub fn verify_metriplectic_closure_passivity(
    rep: &SubgridClosureReport,
    energy_tol: f32,
    mom_tol: f32,
) -> bool {
    let e_before = f64::from(rep.ke_before) + f64::from(rep.sgs_energy_before);
    let e_after = f64::from(rep.ke_after) + f64::from(rep.sgs_energy_after);
    e_before.is_finite()
        && e_after.is_finite()
        && rep.sgs_energy_after.is_finite()
        && rep.sgs_energy_after >= -1e-6
        && rep.momentum_drift.is_finite()
        && rep.momentum_drift <= mom_tol
        && e_after <= e_before + f64::from(energy_tol)
}

/// Telemetry returned by a GEODE 0006 Mori–Zwanzig internal-state (`z_c`) + 2-hop GENERIC
/// closure step on reduced nonlinear solid or fluid dynamics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MoriZwanzigClosureReport {
    pub energy_before: f64,
    pub energy_after: f64,
    pub internal_energy_before: f64,
    pub internal_energy_after: f64,
    pub dissipated_energy: f64,
    pub passive: bool,
}

impl MoriZwanzigClosureReport {
    #[inline]
    pub fn verify_passivity(&self, tol: f64) -> bool {
        self.energy_before.is_finite()
            && self.energy_after.is_finite()
            && self.internal_energy_after >= -tol
            && self.energy_after <= self.energy_before + tol
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DiagSaddlePrecond {
        inv_a: Vec<f64>,
        inv_s: Vec<f64>,
    }

    impl SaddlePreconditioner for DiagSaddlePrecond {
        fn apply_saddle(
            &self,
            r_u: &[f64],
            r_p: &[f64],
            z_u: &mut [f64],
            z_p: &mut [f64],
        ) -> SimSolveResult<()> {
            for (z, (&r, &d)) in z_u.iter_mut().zip(r_u.iter().zip(&self.inv_a)) {
                *z = r * d;
            }
            for (z, (&r, &d)) in z_p.iter_mut().zip(r_p.iter().zip(&self.inv_s)) {
                *z = r * d;
            }
            Ok(())
        }
    }

    #[test]
    fn minres_solves_indefinite_2block_saddle_system() {
        // Symmetric indefinite 2-block saddle system:
        // [A   B^T] [u] = [f]
        // [B  -C  ] [p]   [g]
        let a_diag = [4.0, 20.0, 100.0, 10.0];
        let c_diag = [0.5, 2.0];
        // B is 2x4
        let b = [[1.0, -1.0, 0.5, 0.0], [0.0, 0.5, 1.0, -1.0]];
        let matvec = |u: &[f64], p: &[f64], out_u: &mut [f64], out_p: &mut [f64]| {
            for i in 0..4 {
                out_u[i] = a_diag[i] * u[i] + b[0][i] * p[0] + b[1][i] * p[1];
            }
            for j in 0..2 {
                let mut acc = -c_diag[j] * p[j];
                for i in 0..4 {
                    acc += b[j][i] * u[i];
                }
                out_p[j] = acc;
            }
        };
        let u_true = [1.0, -0.5, 0.25, 2.0];
        let p_true = [-1.5, 0.75];
        let mut rhs_u = vec![0.0; 4];
        let mut rhs_p = vec![0.0; 2];
        matvec(&u_true, &p_true, &mut rhs_u, &mut rhs_p);

        let pre = DiagSaddlePrecond {
            inv_a: a_diag.iter().map(|&d| 1.0 / d).collect(),
            inv_s: c_diag.iter().map(|&d| 1.0 / (d + 1.0)).collect(),
        };
        let sol = solve_preconditioned_minres(
            &rhs_u,
            &rhs_p,
            matvec,
            Some(&pre),
            &MinresConfig {
                max_iters: 50,
                rel_tol: 1e-10,
            },
        )
        .expect("minres solve");
        assert!(sol.converged, "MINRES must converge: {sol:?}");
        assert!(!sol.fallback_used);
        for (a, b) in sol.x_u.iter().zip(&u_true) {
            assert!((a - b).abs() < 1e-8);
        }
        for (a, b) in sol.x_p.iter().zip(&p_true) {
            assert!((a - b).abs() < 1e-8);
        }
    }
}
