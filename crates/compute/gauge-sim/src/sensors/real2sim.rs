//! ZeroModel Real2Sim Bayesian Inverse Engine: Physics-Metric Dual Woodbury MAP,
//! SPDE-Matérn & IRLS-Sparse Priors, Box-Constrained KKT Active-Set Passivity,
//! Direct Cholesky & Matrix-Free FP64 Schur PCG, and Calibrated Posterior State Variance.

use gauge_geom::dec::{CellComplex, CsrMatrix};
use gauge_geom::linalg::solve_spd;
use serde::{Deserialize, Serialize};

use super::operators::ObservationOperator;
use super::real2sim_mf::{
    active_set_matrix_free, direct_posterior_uncertainty, perturb_and_map_uncertainty,
    MatrixFreeSchur,
};
use crate::accel::{SimSolveError, SimSolveResult};
use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};

/// Deterministic SplitMix64 Rademacher ($\pm 1$) generator for reproducible probing.
pub(super) struct RademacherRng(u64);

impl RademacherRng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    pub(super) fn next_sign(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        if ((z ^ (z >> 31)) & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    pub(super) fn fill_signs(&mut self, out: &mut [f64]) {
        for v in out {
            *v = self.next_sign();
        }
    }
}

/// Source prior covariance family $W_q$ for [`solve_physics_woodbury`].
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Real2SimPrior {
    #[default]
    Isotropic,
    Diagonal(Vec<f64>),
    /// SPDE-Matérn spatial prior precision $W_q^{-1} = \sigma_q^{-2} (I + \ell^2 d_0^\top d_0)^p$.
    SpdeMatern {
        d0: CsrMatrix,
        laplacian: CsrMatrix,
        corr_length: f64,
        power: usize,
    },
    /// Iteratively Reweighted Least Squares (IRLS) sparse defect prior.
    IrlsSparse {
        iters: usize,
        eps: f64,
    },
}

impl Real2SimPrior {
    /// Construct an SPDE-Matérn prior directly from any 1D/2D/3D Layer-0 [`CellComplex`].
    pub fn spde_matern(
        complex: &CellComplex,
        corr_length: f64,
        power: usize,
    ) -> SimSolveResult<Self> {
        let laplacian = complex
            .assemble_laplacian_0(&vec![1.0; complex.n1], None)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        Ok(Self::SpdeMatern {
            d0: complex.d0.clone(),
            laplacian,
            corr_length: corr_length.max(1e-6),
            power: power.max(1),
        })
    }
}

/// Which Schur linear solver path [`solve_physics_woodbury`] executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Real2SimSolverMode {
    DirectCholesky,
    MatrixFreePcg,
}

/// Configuration for [`solve_physics_woodbury`] (ZeroModel Real2Sim inverse posterior).
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsWoodburyConfig {
    pub sigma_obs: f64,
    pub sigma_q: f64,
    pub prior: Real2SimPrior,
    pub passivity_lower: Option<f64>,
    pub passivity_upper: Option<f64>,
    pub max_active_set_iters: usize,
    pub direct_schur_max_dim: usize,
    pub schur_cg_iters: usize,
    pub schur_cg_tol: f64,
    pub uncertainty_probes: usize,
    pub pde_tol: f64,
    pub pde_max_iters: usize,
}

impl Default for PhysicsWoodburyConfig {
    fn default() -> Self {
        Self {
            sigma_obs: 0.08,
            sigma_q: 2.0,
            prior: Real2SimPrior::Isotropic,
            passivity_lower: Some(0.0),
            passivity_upper: None,
            max_active_set_iters: 8,
            direct_schur_max_dim: 1024,
            schur_cg_iters: 64,
            schur_cg_tol: 1e-10,
            uncertainty_probes: 64,
            pde_tol: 1e-13,
            pde_max_iters: 1200,
        }
    }
}

/// Certified output of [`solve_physics_woodbury`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhysicsWoodburyResult {
    pub u_posterior: Vec<f64>,
    pub q_posterior: Vec<f64>,
    pub u_uncertainty: Vec<f64>,
    pub confidence: Vec<f64>,
    pub obs_residual_rms: f64,
    pub pde_rel_residual: f64,
    pub schur_dim: usize,
    pub active_set_iters: usize,
    pub solver_mode: Real2SimSolverMode,
}

/// Internal prior operator abstraction supporting diagonal and SPDE-Matérn priors uniformly.
pub(super) enum PriorOp<'a> {
    Diag(Vec<f64>),
    Spde {
        d0: &'a CsrMatrix,
        lap: &'a CsrMatrix,
        l2: f64,
        corr_length: f64,
        power: usize,
        scale_var: f64,
        diag_m1: Vec<f64>,
    },
}

impl<'a> PriorOp<'a> {
    pub(super) fn from_spde(prior: &'a Real2SimPrior, sigma_q2: f64) -> SimSolveResult<Self> {
        let Real2SimPrior::SpdeMatern {
            ref d0,
            ref laplacian,
            corr_length,
            power,
        } = *prior
        else {
            return Err(SimSolveError::InvalidInput(
                "expected SPDE prior".to_owned(),
            ));
        };
        let l2 = corr_length * corr_length;
        let diag_m1: Vec<f64> = laplacian
            .diagonal()
            .into_iter()
            .map(|d| 1.0 + l2 * d)
            .collect();
        Ok(Self::Spde {
            d0,
            lap: laplacian,
            l2,
            corr_length,
            power: power.max(1),
            scale_var: sigma_q2,
            diag_m1,
        })
    }

    pub(super) fn is_nondiagonal(&self) -> bool {
        matches!(self, Self::Spde { .. })
    }

    fn apply_m1(lap: &CsrMatrix, l2: f64, x: &[f64], out: &mut [f64]) -> SimSolveResult<()> {
        lap.apply(x, out)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        for (dst, &xi) in out.iter_mut().zip(x) {
            *dst = xi + l2 * *dst;
        }
        Ok(())
    }

    pub(super) fn apply_prec(&self, v: &[f64], out: &mut [f64]) -> SimSolveResult<()> {
        match self {
            Self::Diag(w) => {
                for ((dst, &vi), &wi) in out.iter_mut().zip(v).zip(w) {
                    *dst = vi / wi.max(1e-18);
                }
                Ok(())
            }
            Self::Spde {
                lap,
                l2,
                power,
                scale_var,
                ..
            } => {
                let (mut cur, mut tmp) = (v.to_vec(), vec![0.0; v.len()]);
                for _ in 0..*power {
                    Self::apply_m1(lap, *l2, &cur, &mut tmp)?;
                    std::mem::swap(&mut cur, &mut tmp);
                }
                let inv_s = 1.0 / scale_var.max(1e-18);
                for (dst, &c) in out.iter_mut().zip(&cur) {
                    *dst = c * inv_s;
                }
                Ok(())
            }
        }
    }

    pub(super) fn apply_free_cov(
        &self,
        free: &[bool],
        v: &[f64],
        out: &mut [f64],
    ) -> SimSolveResult<()> {
        match self {
            Self::Diag(w) => {
                for (((dst, &vi), &wi), &f) in out.iter_mut().zip(v).zip(w).zip(free) {
                    *dst = if f { vi * wi } else { 0.0 };
                }
                Ok(())
            }
            Self::Spde {
                power,
                scale_var,
                diag_m1,
                ..
            } => {
                let n = v.len();
                out.fill(0.0);
                let mut r = vec![0.0; n];
                let mut b_sq = 0.0;
                for i in 0..n {
                    if free[i] {
                        r[i] = v[i];
                        b_sq += v[i] * v[i];
                    }
                }
                if b_sq <= 1e-36 {
                    return Ok(());
                }
                let inv_diag: Vec<f64> = (0..n)
                    .map(|i| {
                        if free[i] {
                            scale_var.max(1e-18) / diag_m1[i].max(1e-12).powi(*power as i32)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let mut z: Vec<f64> = (0..n).map(|i| r[i] * inv_diag[i]).collect();
                let mut p = z.clone();
                let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
                let mut ap = vec![0.0; n];
                let tol2 = 1e-24 * b_sq;
                for _ in 0..(4 * n).clamp(128, 2000) {
                    if r.iter().map(|x| x * x).sum::<f64>() <= tol2 || rz <= 1e-36 {
                        break;
                    }
                    self.apply_prec(&p, &mut ap)?;
                    for i in 0..n {
                        if !free[i] {
                            ap[i] = 0.0;
                        }
                    }
                    let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
                    if pap <= 1e-36 {
                        break;
                    }
                    let alpha = rz / pap;
                    for i in 0..n {
                        out[i] += alpha * p[i];
                        r[i] -= alpha * ap[i];
                        z[i] = r[i] * inv_diag[i];
                    }
                    let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
                    let beta = rz_new / rz.max(1e-36);
                    for i in 0..n {
                        p[i] = if free[i] { z[i] + beta * p[i] } else { 0.0 };
                    }
                    rz = rz_new;
                }
                Ok(())
            }
        }
    }

    pub(super) fn sample_free_sqrt(
        &self,
        free: &[bool],
        rng: &mut RademacherRng,
        out: &mut [f64],
    ) -> SimSolveResult<()> {
        let n = free.len();
        match self {
            Self::Diag(w) => {
                for i in 0..n {
                    out[i] = if free[i] && w[i] > 0.0 {
                        rng.next_sign() * w[i].sqrt()
                    } else {
                        0.0
                    };
                }
                Ok(())
            }
            Self::Spde {
                d0,
                lap,
                l2,
                corr_length,
                power,
                scale_var,
                ..
            } => {
                let mut rhs = vec![0.0; n];
                rng.fill_signs(&mut rhs);
                if power % 2 == 1 {
                    let mut z1 = vec![0.0; d0.n_rows];
                    rng.fill_signs(&mut z1);
                    let mut d0t_z1 = vec![0.0; n];
                    d0.apply_transpose(&z1, &mut d0t_z1)
                        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                    for (r, &dz) in rhs.iter_mut().zip(&d0t_z1) {
                        *r += *corr_length * dz;
                    }
                }
                let mut tmp = vec![0.0; n];
                for _ in 0..(power / 2) {
                    Self::apply_m1(lap, *l2, &rhs, &mut tmp)?;
                    std::mem::swap(&mut rhs, &mut tmp);
                }
                let inv_sig = 1.0 / scale_var.max(1e-18).sqrt();
                for r in &mut rhs {
                    *r *= inv_sig;
                }
                self.apply_free_cov(free, &rhs, out)
            }
        }
    }
}

pub(super) fn solve_spd_jittered(s: &[f64], m: usize, rhs: &[f64]) -> SimSolveResult<Vec<f64>> {
    let mut jitter = 0.0;
    for attempt in 0..6 {
        let mut s_copy = s.to_vec();
        if jitter > 0.0 {
            for i in 0..m {
                s_copy[i * m + i] += jitter;
            }
        }
        let mut x = rhs.to_vec();
        if solve_spd(&mut s_copy, m, &mut x) {
            return Ok(x);
        }
        jitter = if attempt == 0 { 1e-12 } else { jitter * 100.0 };
    }
    Err(SimSolveError::ConvergenceFailed(
        "Physics-Metric Dual Woodbury Schur matrix is singular".to_owned(),
    ))
}

pub(super) fn confidence_from_variances(var_prior: &[f64], var_post: &[f64]) -> Vec<f64> {
    var_prior
        .iter()
        .zip(var_post)
        .map(|(&vp, &vu)| {
            let gain = if vp > 1e-18 {
                ((vp - vu) / vp).clamp(0.0, 1.0)
            } else {
                1.0
            };
            (0.1 + 0.9 * gain).clamp(0.0, 1.0)
        })
        .collect()
}

fn update_irls_weights(q: &[f64], base_w: &[f64], eps: f64, w_cur: &mut [f64]) {
    let n = q.len();
    let q_scale = q.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-6);
    let eps_q = eps.max(1e-6) * q_scale;
    let raw: Vec<f64> = q.iter().map(|&qi| qi.hypot(eps_q)).collect();
    let mean_raw = (raw.iter().sum::<f64>() / (n as f64)).max(1e-12);
    for i in 0..n {
        w_cur[i] = (base_w[i] * (raw[i] / mean_raw)).max(1e-18);
    }
}

struct ActiveSetDirectOut {
    q: Vec<f64>,
    s_mat: Vec<f64>,
    free: Vec<bool>,
    iters: usize,
}

/// Box-constrained 2-way KKT Active-Set solver (Direct Cholesky path).
fn active_set_direct(
    g_rows: &[Vec<f64>],
    r_obs: &[f64],
    r_diag: &[f64],
    prior: &PriorOp<'_>,
    bounds: (Option<f64>, Option<f64>),
    max_iters: usize,
) -> SimSolveResult<ActiveSetDirectOut> {
    let m = g_rows.len();
    let n = g_rows.first().map_or(0, Vec::len);
    let (lower, upper) = bounds;
    let (lo_val, hi_val) = (
        lower.unwrap_or(f64::NEG_INFINITY),
        upper.unwrap_or(f64::INFINITY),
    );

    let solve_on_free = |free: &[bool], q_fixed: &[f64]| -> SimSolveResult<(Vec<f64>, Vec<f64>)> {
        let mut q0 = q_fixed.to_vec();
        if prior.is_nondiagonal() && q_fixed.iter().any(|&v| v != 0.0) {
            let (mut prec_qf, mut q_prior_f) = (vec![0.0; n], vec![0.0; n]);
            prior.apply_prec(q_fixed, &mut prec_qf)?;
            prior.apply_free_cov(free, &prec_qf, &mut q_prior_f)?;
            for i in 0..n {
                if free[i] {
                    q0[i] = -q_prior_f[i];
                }
            }
        }
        let r_eff: Vec<f64> = (0..m)
            .map(|j| r_obs[j] - g_rows[j].iter().zip(&q0).map(|(a, b)| a * b).sum::<f64>())
            .collect();
        let mut wg_rows: Vec<Vec<f64>> = vec![vec![0.0; n]; m];
        for j in 0..m {
            prior.apply_free_cov(free, &g_rows[j], &mut wg_rows[j])?;
        }
        let mut s_mat = vec![0.0; m * m];
        for r in 0..m {
            for c in r..m {
                let mut acc = if r == c { r_diag[r] } else { 0.0 };
                for i in 0..n {
                    acc += g_rows[r][i] * wg_rows[c][i];
                }
                (s_mat[r * m + c], s_mat[c * m + r]) = (acc, acc);
            }
        }
        let alpha = solve_spd_jittered(&s_mat, m, &r_eff)?;
        let mut gt_alpha = vec![0.0; n];
        for (j, &aj) in alpha.iter().enumerate() {
            for i in 0..n {
                gt_alpha[i] += g_rows[j][i] * aj;
            }
        }
        let mut delta_f = vec![0.0; n];
        prior.apply_free_cov(free, &gt_alpha, &mut delta_f)?;
        let mut q_full = q_fixed.to_vec();
        for i in 0..n {
            if free[i] {
                q_full[i] = q0[i] + delta_f[i];
            }
        }
        Ok((q_full, s_mat))
    };

    let (mut free, mut q_fixed) = (vec![true; n], vec![0.0; n]);
    let (mut q_cur, mut s_mat) = solve_on_free(&free, &q_fixed)?;
    if lower.is_none() && upper.is_none() {
        return Ok(ActiveSetDirectOut {
            q: q_cur,
            s_mat,
            free,
            iters: 0,
        });
    }

    let mut seen_masks: Vec<Vec<bool>> = Vec::with_capacity(max_iters.max(1));
    let mut grad_prec = vec![0.0; n];
    let mut iters = 0usize;
    for it in 1..=max_iters.max(1) {
        iters = it;
        let mut clamped_any = false;
        for i in 0..n {
            if free[i] && q_cur[i] < lo_val - 1e-12 {
                (free[i], q_fixed[i], clamped_any) = (false, lo_val, true);
            } else if free[i] && q_cur[i] > hi_val + 1e-12 {
                (free[i], q_fixed[i], clamped_any) = (false, hi_val, true);
            }
        }
        if clamped_any {
            if !free.iter().any(|&f| f) {
                q_cur.clone_from(&q_fixed);
                s_mat.fill(0.0);
                for j in 0..m {
                    s_mat[j * m + j] = r_diag[j];
                }
                break;
            }
            (q_cur, s_mat) = solve_on_free(&free, &q_fixed)?;
            continue;
        }

        prior.apply_prec(&q_cur, &mut grad_prec)?;
        let scaled_res: Vec<f64> = (0..m)
            .map(|j| {
                (g_rows[j]
                    .iter()
                    .zip(&q_cur)
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    - r_obs[j])
                    / r_diag[j]
            })
            .collect();
        let mut release_all = Vec::new();
        let mut best_release: Option<(usize, f64)> = None;
        for i in 0..n {
            if free[i] {
                continue;
            }
            let mut g_i = grad_prec[i];
            for j in 0..m {
                g_i += g_rows[j][i] * scaled_res[j];
            }
            let at_lo = lower.is_some() && q_fixed[i] <= lo_val + 1e-12;
            let at_hi = upper.is_some() && q_fixed[i] >= hi_val - 1e-12;
            if (at_lo && g_i < -1e-9) || (at_hi && g_i > 1e-9) {
                release_all.push(i);
                if best_release.is_none_or(|(_, bg)| g_i.abs() > bg) {
                    best_release = Some((i, g_i.abs()));
                }
            }
        }
        if release_all.is_empty() {
            break;
        }
        let mut cand = free.clone();
        for &i in &release_all {
            cand[i] = true;
        }
        if seen_masks.contains(&cand) {
            cand = free.clone();
            if let Some((bi, _)) = best_release {
                cand[bi] = true;
            }
            if seen_masks.contains(&cand) {
                break;
            }
        }
        seen_masks.push(free);
        free = cand;
        for i in 0..n {
            if free[i] {
                q_fixed[i] = 0.0;
            }
        }
        (q_cur, s_mat) = solve_on_free(&free, &q_fixed)?;
    }

    for q in &mut q_cur {
        *q = q.clamp(lo_val, hi_val);
    }
    Ok(ActiveSetDirectOut {
        q: q_cur,
        s_mat,
        free,
        iters,
    })
}

/// Solve the ZeroModel **Physics-Metric Dual Woodbury** Real2Sim inverse problem:
/// $$\min_{l \le q \le u} \frac{1}{2} \|L_{\text{obs}} K^{-1} q - (y_{\text{obs}} - L_{\text{obs}} u_0)\|_{R^{-1}}^2 + \frac{1}{2} q^\top W_q^{-1} q$$
/// with Isotropic/Diagonal/SPDE-Matérn/IRLS-Sparse priors, box KKT active-set passivity,
/// Direct Cholesky vs Matrix-Free FP64 Schur PCG, calibrated posterior state variance, and final
/// exact forward PDE certification $K \hat{u} = f_0 + \hat{q}$ reusing `ctx.cache` (`GEODE 0006`).
pub fn solve_physics_woodbury(
    pde: &GenericLinearProblem,
    nominal: (&[f64], &[f64]),
    obs_op: &dyn ObservationOperator,
    y_obs: &[f64],
    prior_diag_w: Option<&[f64]>,
    ctx: &mut AmortizedSolveCtx<'_>,
    cfg: PhysicsWoodburyConfig,
) -> SimSolveResult<PhysicsWoodburyResult> {
    struct CtxLimitsGuard<'a, 'b>(&'a mut AmortizedSolveCtx<'b>, f64, usize);
    impl Drop for CtxLimitsGuard<'_, '_> {
        fn drop(&mut self) {
            (self.0.tol, self.0.max_iters) = (self.1, self.2);
        }
    }

    let (f_nominal, u_nominal) = nominal;
    let (n, m) = (pde.k_mat.n_rows, obs_op.obs_dim());
    if obs_op.state_dim() != n
        || f_nominal.len() != n
        || u_nominal.len() != n
        || y_obs.len() != m
        || m == 0
    {
        return Err(SimSolveError::InvalidInput(
            "solve_physics_woodbury dimension mismatch".to_owned(),
        ));
    }

    let mut y_nom = vec![0.0; m];
    obs_op.apply(u_nominal, &mut y_nom)?;
    let innov: Vec<f64> = y_obs.iter().zip(&y_nom).map(|(&y, &yn)| y - yn).collect();

    let r_diag: Vec<f64> = match obs_op.obs_variance() {
        Some(v) if v.len() == m => v.into_iter().map(|x| x.max(1e-18)).collect(),
        _ => vec![cfg.sigma_obs.max(1e-12).powi(2); m],
    };

    let sigma_q2 = cfg.sigma_q.max(1e-12).powi(2);
    let base_w_diag: Vec<f64> = match prior_diag_w {
        Some(w) if w.len() == n => w.iter().map(|&v| v.max(1e-18)).collect(),
        _ => match &cfg.prior {
            Real2SimPrior::Diagonal(w) if w.len() == n => w.iter().map(|&v| v.max(1e-18)).collect(),
            _ => vec![sigma_q2; n],
        },
    };

    let (saved_tol, saved_max) = (ctx.tol, ctx.max_iters);
    (ctx.tol, ctx.max_iters) = (cfg.pde_tol, cfg.pde_max_iters);
    let guard = CtxLimitsGuard(ctx, saved_tol, saved_max);

    let use_spde = prior_diag_w.is_none() && matches!(&cfg.prior, Real2SimPrior::SpdeMatern { .. });
    let bounds = (cfg.passivity_lower, cfg.passivity_upper);

    let (q_hat, u_uncertainty, confidence, active_set_iters, solver_mode) = if m
        <= cfg.direct_schur_max_dim
    {
        let mut g_rows: Vec<Vec<f64>> = Vec::with_capacity(m);
        let (mut e_j, mut lt_ej) = (vec![0.0; m], vec![0.0; n]);
        for j in 0..m {
            e_j[j] = 1.0;
            obs_op.apply_transpose(&e_j, &mut lt_ej)?;
            e_j[j] = 0.0;
            let (row, _, _) = pde.solve_ift_adjoint(&lt_ej, guard.0)?;
            g_rows.push(row);
        }
        let (q_hat, s_mat, free_mask, as_iters, final_prior) = if use_spde {
            let prior = PriorOp::from_spde(&cfg.prior, sigma_q2)?;
            let out = active_set_direct(
                &g_rows,
                &innov,
                &r_diag,
                &prior,
                bounds,
                cfg.max_active_set_iters,
            )?;
            (out.q, out.s_mat, out.free, out.iters, prior)
        } else if let Real2SimPrior::IrlsSparse { iters, eps } = cfg.prior {
            let n_irls = iters.max(1);
            let mut w_cur = base_w_diag.clone();
            let (mut q_best, mut s_best, mut f_best, mut total_as) =
                (vec![0.0; n], vec![0.0; m * m], vec![true; n], 0usize);
            for k in 0..n_irls {
                let prior = PriorOp::Diag(w_cur.clone());
                let out = active_set_direct(
                    &g_rows,
                    &innov,
                    &r_diag,
                    &prior,
                    bounds,
                    cfg.max_active_set_iters,
                )?;
                (q_best, s_best, f_best) = (out.q, out.s_mat, out.free);
                total_as += out.iters;
                if k + 1 < n_irls {
                    update_irls_weights(&q_best, &base_w_diag, eps, &mut w_cur);
                }
            }
            (q_best, s_best, f_best, total_as, PriorOp::Diag(w_cur))
        } else {
            let prior = PriorOp::Diag(base_w_diag.clone());
            let out = active_set_direct(
                &g_rows,
                &innov,
                &r_diag,
                &prior,
                bounds,
                cfg.max_active_set_iters,
            )?;
            (out.q, out.s_mat, out.free, out.iters, prior)
        };
        let (u_unc, conf) = direct_posterior_uncertainty(
            pde,
            &g_rows,
            &s_mat,
            &final_prior,
            &free_mask,
            guard.0,
            cfg.uncertainty_probes,
        )?;
        (
            q_hat,
            u_unc,
            conf,
            as_iters,
            Real2SimSolverMode::DirectCholesky,
        )
    } else {
        let (q_hat, free_mask, as_iters, final_prior) = if use_spde {
            let prior = PriorOp::from_spde(&cfg.prior, sigma_q2)?;
            let (q, f, it) =
                active_set_matrix_free(pde, obs_op, &innov, &r_diag, &prior, guard.0, &cfg)?;
            (q, f, it, prior)
        } else if let Real2SimPrior::IrlsSparse { iters, eps } = cfg.prior {
            let n_irls = iters.max(1);
            let mut w_cur = base_w_diag.clone();
            let (mut q_best, mut f_best, mut total_as) = (vec![0.0; n], vec![true; n], 0usize);
            for k in 0..n_irls {
                let prior = PriorOp::Diag(w_cur.clone());
                let (q, f, it) =
                    active_set_matrix_free(pde, obs_op, &innov, &r_diag, &prior, guard.0, &cfg)?;
                (q_best, f_best) = (q, f);
                total_as += it;
                if k + 1 < n_irls {
                    update_irls_weights(&q_best, &base_w_diag, eps, &mut w_cur);
                }
            }
            (q_best, f_best, total_as, PriorOp::Diag(w_cur))
        } else {
            let prior = PriorOp::Diag(base_w_diag.clone());
            let (q, f, it) =
                active_set_matrix_free(pde, obs_op, &innov, &r_diag, &prior, guard.0, &cfg)?;
            (q, f, it, prior)
        };
        let schur = MatrixFreeSchur {
            pde,
            obs_op,
            prior: &final_prior,
            free: &free_mask,
            r_diag: &r_diag,
            cfg: &cfg,
        };
        let (u_unc, conf) = perturb_and_map_uncertainty(&schur, guard.0)?;
        (
            q_hat,
            u_unc,
            conf,
            as_iters,
            Real2SimSolverMode::MatrixFreePcg,
        )
    };

    let f_total: Vec<f64> = f_nominal.iter().zip(&q_hat).map(|(&f, &q)| f + q).collect();
    let mut u_posterior: Vec<f64> = (0..n)
        .map(|i| if pde.free_mask[i] { 0.0 } else { u_nominal[i] })
        .collect();
    let (_, _) = pde.solve_amortized(&f_total, &mut u_posterior, guard.0)?;
    drop(guard);

    let mut ku = vec![0.0; n];
    pde.k_mat
        .apply(&u_posterior, &mut ku)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let (mut res_sq, mut rhs_sq) = (0.0, 0.0);
    for i in 0..n {
        if pde.free_mask[i] {
            let d = ku[i] - f_total[i];
            res_sq += d * d;
            rhs_sq += f_total[i] * f_total[i];
        }
    }
    let pde_rel_residual = res_sq.sqrt() / rhs_sq.sqrt().max(1e-15);

    let mut y_post = vec![0.0; m];
    obs_op.apply(&u_posterior, &mut y_post)?;
    let obs_residual_rms = (y_post
        .iter()
        .zip(y_obs)
        .map(|(&yp, &yo)| (yp - yo).powi(2))
        .sum::<f64>()
        / (m as f64))
        .sqrt();

    Ok(PhysicsWoodburyResult {
        u_posterior,
        q_posterior: q_hat,
        u_uncertainty,
        confidence,
        obs_residual_rms,
        pde_rel_residual,
        schur_dim: m,
        active_set_iters,
        solver_mode,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{AmortizedDeflationCache, AxiomMask, ZeroModelAccelerator};
    use crate::sensors::operators::{
        verify_operator_adjoint, CompositeSensorOperator, ForceTorqueOperator,
        GridDownsampleOperator, LidarRayOperator, LinearMatrixOperator, ObservationModality,
        PointProbeOperator, TactileShearOperator,
    };
    use crate::sensors::real2sim_mf::{invert_edge_conductivity, MaterialInversionConfig};
    use gauge_geom::dec::HodgeStar;

    fn make_2d_diffusion_pde(
        nx: usize,
        ny: usize,
        robin: f64,
    ) -> (CellComplex, HodgeStar, GenericLinearProblem) {
        let complex = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).unwrap();
        let hs = HodgeStar::unit(&complex);
        let n = complex.n0;
        let k_mat = complex
            .assemble_laplacian_0(&hs.star1, Some(&vec![robin; n]))
            .unwrap();
        let pde = GenericLinearProblem {
            k_mat,
            free_mask: vec![true; n],
            node_pos: complex
                .node_pos
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };
        (complex, hs, pde)
    }

    #[test]
    fn all_observation_operators_satisfy_fp64_adjoint_dot_identity() {
        let ir_psf = GridDownsampleOperator::new(16, 16, 4, ObservationModality::IrThermography)
            .with_psf(0.8, 1);
        assert!(verify_operator_adjoint(&ir_psf, 1).unwrap() < 1e-12);

        let probe_bilin = PointProbeOperator::from_grid_coords(
            16,
            16,
            &[[2.3, 4.7], [8.1, 11.4], [13.5, 3.2]],
            ObservationModality::TactileArray,
        )
        .unwrap();
        assert!(verify_operator_adjoint(&probe_bilin, 2).unwrap() < 1e-12);

        let probe_idx = PointProbeOperator::from_indices(
            64,
            vec![0, 7, 19, 31, 63],
            ObservationModality::AcousticMic,
        );
        assert!(verify_operator_adjoint(&probe_idx, 3).unwrap() < 1e-12);

        let shear = TactileShearOperator::from_grid_blocks(16, 16, 4, 4, 1.0).unwrap();
        assert!(verify_operator_adjoint(&shear, 4).unwrap() < 1e-12);

        let ft = ForceTorqueOperator::new(
            12,
            vec![1, 3, 5, 9],
            &[
                [0.1, -0.2, 0.3],
                [-0.4, 0.5, 0.1],
                [0.2, 0.1, -0.6],
                [0.3, 0.4, 0.2],
            ],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(verify_operator_adjoint(&ft, 5).unwrap() < 1e-12);

        let lidar = LidarRayOperator::new(
            12,
            3,
            vec![vec![(0, 0.4), (1, 0.6)], vec![(2, 0.5), (3, 0.5)]],
            vec![vec![0.0, 0.0, 1.0], vec![0.6, 0.8, 0.0]],
        )
        .unwrap();
        assert!(verify_operator_adjoint(&lidar, 6).unwrap() < 1e-12);

        let lin = LinearMatrixOperator::new(
            4,
            16,
            (0..64).map(|i| ((i * 11 + 5) % 17) as f64 - 8.0).collect(),
            ObservationModality::Linear,
        )
        .unwrap();
        assert!(verify_operator_adjoint(&lin, 7).unwrap() < 1e-12);

        let comp = CompositeSensorOperator::new(vec![
            Box::new(ir_psf),
            Box::new(probe_bilin),
            Box::new(shear),
        ])
        .unwrap();
        assert!(verify_operator_adjoint(&comp, 8).unwrap() < 1e-12);
    }

    #[test]
    fn spde_matern_irls_box_kkt_and_matrix_free_pcg_match_direct_cholesky() {
        let (nx, ny) = (12, 12);
        let (complex, _, pde) = make_2d_diffusion_pde(nx, ny, 0.08);
        let n = complex.n0;
        let f_nom = vec![0.5; n];
        let mut f_true = f_nom.clone();
        f_true[5 * nx + 6] += 14.0;

        let mut cache = AmortizedDeflationCache::default();
        let v_null = vec![vec![1.0; n]];
        let mut ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache,
            v_null: &v_null,
            local_precond: None,
            tol: 1e-13,
            max_iters: 800,
        };
        let (mut u_nom, mut u_true) = (vec![0.0; n], vec![0.0; n]);
        pde.solve_amortized(&f_nom, &mut u_nom, &mut ctx).unwrap();
        pde.solve_amortized(&f_true, &mut u_true, &mut ctx).unwrap();

        let obs = GridDownsampleOperator::new(nx, ny, 4, ObservationModality::IrThermography)
            .with_sigma_obs(0.05);
        let mut y_obs = vec![0.0; obs.obs_dim()];
        obs.apply(&u_true, &mut y_obs).unwrap();

        let spde_prior = Real2SimPrior::spde_matern(&complex, 1.5, 1).unwrap();
        let cfg_spde_dir = PhysicsWoodburyConfig {
            sigma_obs: 0.05,
            sigma_q: 4.0,
            prior: spde_prior,
            passivity_lower: Some(0.0),
            passivity_upper: Some(20.0),
            max_active_set_iters: 16,
            direct_schur_max_dim: 1024,
            ..Default::default()
        };
        let cfg_spde_mf = PhysicsWoodburyConfig {
            direct_schur_max_dim: 0,
            schur_cg_iters: 80,
            schur_cg_tol: 1e-12,
            ..cfg_spde_dir.clone()
        };
        let res_dir = solve_physics_woodbury(
            &pde,
            (&f_nom, &u_nom),
            &obs,
            &y_obs,
            None,
            &mut ctx,
            cfg_spde_dir,
        )
        .unwrap();
        let res_mf = solve_physics_woodbury(
            &pde,
            (&f_nom, &u_nom),
            &obs,
            &y_obs,
            None,
            &mut ctx,
            cfg_spde_mf,
        )
        .unwrap();
        assert_eq!(res_dir.solver_mode, Real2SimSolverMode::DirectCholesky);
        assert_eq!(res_mf.solver_mode, Real2SimSolverMode::MatrixFreePcg);
        assert!(res_dir.pde_rel_residual < 1e-10);
        assert!(res_mf.pde_rel_residual < 1e-10);
        assert!(res_dir
            .q_posterior
            .iter()
            .all(|&q| (0.0..=20.0).contains(&q)));
        for (a, b) in res_dir.q_posterior.iter().zip(&res_mf.q_posterior) {
            assert!(
                (a - b).abs() < 1e-5,
                "SPDE direct vs MF q mismatch: {a} vs {b}"
            );
        }

        let res_iso = solve_physics_woodbury(
            &pde,
            (&f_nom, &u_nom),
            &obs,
            &y_obs,
            None,
            &mut ctx,
            PhysicsWoodburyConfig::default(),
        )
        .unwrap();
        let dirichlet_ratio = |q: &[f64]| -> f64 {
            let mut dq = vec![0.0; complex.n1];
            complex.grad_0(q, &mut dq).unwrap();
            let e: f64 = dq.iter().map(|v| v * v).sum();
            let q2: f64 = q.iter().map(|v| v * v).sum();
            e / q2.max(1e-12)
        };
        assert!(dirichlet_ratio(&res_dir.q_posterior) < dirichlet_ratio(&res_iso.q_posterior));

        let cfg_irls_dir = PhysicsWoodburyConfig {
            sigma_obs: 0.05,
            sigma_q: 4.0,
            prior: Real2SimPrior::IrlsSparse {
                iters: 3,
                eps: 0.02,
            },
            passivity_lower: Some(0.0),
            max_active_set_iters: 12,
            direct_schur_max_dim: 1024,
            ..Default::default()
        };
        let cfg_irls_mf = PhysicsWoodburyConfig {
            direct_schur_max_dim: 0,
            schur_cg_iters: 80,
            schur_cg_tol: 1e-12,
            ..cfg_irls_dir.clone()
        };
        let r_irls_dir = solve_physics_woodbury(
            &pde,
            (&f_nom, &u_nom),
            &obs,
            &y_obs,
            None,
            &mut ctx,
            cfg_irls_dir,
        )
        .unwrap();
        let r_irls_mf = solve_physics_woodbury(
            &pde,
            (&f_nom, &u_nom),
            &obs,
            &y_obs,
            None,
            &mut ctx,
            cfg_irls_mf,
        )
        .unwrap();
        for (a, b) in r_irls_dir.q_posterior.iter().zip(&r_irls_mf.q_posterior) {
            assert!(
                (a - b).abs() < 1e-5,
                "IRLS direct vs MF q mismatch: {a} vs {b}"
            );
        }
        assert!(r_irls_dir.pde_rel_residual < 1e-10);
        assert!(r_irls_dir.q_posterior.iter().all(|&q| q >= 0.0));
        assert_eq!(ctx.cache.builds, 1);
    }

    #[test]
    fn posterior_state_uncertainty_calibration_and_multimodal_monotonicity() {
        let (nx, ny) = (8, 8);
        let (_, _, pde) = make_2d_diffusion_pde(nx, ny, 0.1);
        let n = nx * ny;
        let f_nom = vec![2.0; n];
        let mut cache = AmortizedDeflationCache::default();
        let v_null = vec![vec![1.0; n]];
        let mut ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache,
            v_null: &v_null,
            local_precond: None,
            tol: 1e-13,
            max_iters: 800,
        };
        let mut u_nom = vec![0.0; n];
        pde.solve_amortized(&f_nom, &mut u_nom, &mut ctx).unwrap();

        let ir_op = GridDownsampleOperator::new(nx, ny, 2, ObservationModality::IrThermography)
            .with_sigma_obs(0.1);
        let mut y_ir = vec![0.0; ir_op.obs_dim()];
        ir_op.apply(&u_nom, &mut y_ir).unwrap();
        for v in &mut y_ir {
            *v += 0.1;
        }

        let cfg_dir = PhysicsWoodburyConfig {
            sigma_obs: 0.1,
            sigma_q: 2.5,
            prior: Real2SimPrior::Isotropic,
            passivity_lower: None,
            direct_schur_max_dim: 1024,
            ..Default::default()
        };
        let res_dir = solve_physics_woodbury(
            &pde,
            (&f_nom, &u_nom),
            &ir_op,
            &y_ir,
            None,
            &mut ctx,
            cfg_dir.clone(),
        )
        .unwrap();

        let cfg_mf = PhysicsWoodburyConfig {
            direct_schur_max_dim: 0,
            uncertainty_probes: 64,
            ..cfg_dir.clone()
        };
        let res_mf = solve_physics_woodbury(
            &pde,
            (&f_nom, &u_nom),
            &ir_op,
            &y_ir,
            None,
            &mut ctx,
            cfg_mf,
        )
        .unwrap();

        let mean_dir: f64 = res_dir.u_uncertainty.iter().sum::<f64>() / (n as f64);
        let mean_mf: f64 = res_mf.u_uncertainty.iter().sum::<f64>() / (n as f64);
        assert!(mean_dir > 0.0);
        assert!(
            (mean_mf - mean_dir).abs() <= 0.30 * mean_dir,
            "MF Perturb-and-MAP mean variance {mean_mf} vs direct exact {mean_dir}"
        );

        let probe = PointProbeOperator::from_indices(
            n,
            vec![9, 18, 27, 36, 45, 54],
            ObservationModality::TactileArray,
        )
        .with_sigma_obs(0.05);
        let mut y_probe = vec![0.0; probe.obs_dim()];
        probe.apply(&u_nom, &mut y_probe).unwrap();
        let comp = CompositeSensorOperator::new(vec![Box::new(ir_op), Box::new(probe)]).unwrap();
        let mut y_joint = y_ir;
        y_joint.extend(y_probe);
        let res_joint = solve_physics_woodbury(
            &pde,
            (&f_nom, &u_nom),
            &comp,
            &y_joint,
            None,
            &mut ctx,
            cfg_dir,
        )
        .unwrap();
        for (uj, us) in res_joint.u_uncertainty.iter().zip(&res_dir.u_uncertainty) {
            assert!(*uj <= *us + 1e-9);
        }
        assert!(
            res_joint.u_uncertainty.iter().sum::<f64>() < res_dir.u_uncertainty.iter().sum::<f64>()
        );
    }

    #[test]
    fn invert_edge_conductivity_recovers_2d_and_3d_material_anomalies() {
        let (nx, ny) = (10, 10);
        let complex = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).unwrap();
        let hs = HodgeStar::unit(&complex);
        let n = complex.n0;
        let robin = vec![0.05; n];
        let k_init = vec![1.0; complex.n1];
        let mut k_true = k_init.clone();
        for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
            let (ux, uy) = ((u as usize) % nx, (u as usize) / nx);
            let (vx, vy) = ((v as usize) % nx, (v as usize) / nx);
            if (3..7).contains(&ux)
                && (3..7).contains(&uy)
                && (3..7).contains(&vx)
                && (3..7).contains(&vy)
            {
                k_true[e] = 3.0;
            }
        }
        let f_nom: Vec<f64> = (0..n)
            .map(|i| {
                let (x, y) = ((i % nx) as f64, (i / nx) as f64);
                2.0 * (-((x - 2.0).powi(2) + (y - 2.0).powi(2)) / 6.0).exp() + 1.0
            })
            .collect();
        let mut cache = AmortizedDeflationCache::default();
        let v_null = vec![vec![1.0; n]];
        let mut ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache,
            v_null: &v_null,
            local_precond: None,
            tol: 1e-13,
            max_iters: 800,
        };
        let build = |k_e: &[f64]| {
            let sc = hs.with_scaled_star1(k_e).unwrap();
            GenericLinearProblem {
                k_mat: complex
                    .assemble_laplacian_0(&sc.star1, Some(&robin))
                    .unwrap(),
                free_mask: vec![true; n],
                node_pos: complex
                    .node_pos
                    .iter()
                    .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                    .collect(),
                cochain_grade: 0,
                axiom_mask: AxiomMask::DIFFUSION,
            }
        };
        let (mut u_true, mut u_init) = (vec![0.0; n], vec![0.0; n]);
        build(&k_true)
            .solve_amortized(&f_nom, &mut u_true, &mut ctx)
            .unwrap();
        build(&k_init)
            .solve_amortized(&f_nom, &mut u_init, &mut ctx)
            .unwrap();

        let obs = GridDownsampleOperator::new(nx, ny, 2, ObservationModality::IrThermography)
            .with_sigma_obs(0.01);
        let (mut y_obs, mut y_init) = (vec![0.0; obs.obs_dim()], vec![0.0; obs.obs_dim()]);
        obs.apply(&u_true, &mut y_obs).unwrap();
        obs.apply(&u_init, &mut y_init).unwrap();
        let init_obs_err = (y_init
            .iter()
            .zip(&y_obs)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / obs.obs_dim() as f64)
            .sqrt();

        let cfg = MaterialInversionConfig {
            bounds: (0.1, 20.0),
            sigma_log_prior: 1.0,
            sigma_obs: 0.01,
            gn_steps: 5,
            damping: 0.8,
            pde_tol: 1e-13,
            pde_max_iters: 800,
        };
        let res = invert_edge_conductivity(
            &complex,
            &hs,
            &robin,
            &obs,
            (&f_nom, &y_obs, &k_init),
            &mut ctx,
            cfg,
        )
        .unwrap();
        assert!(res.pde_rel_residual < 1e-10);
        assert!(res
            .theta_posterior
            .iter()
            .all(|&k| (0.1..=20.0).contains(&k)));
        assert!(res.obs_residual_rms < 0.25 * init_obs_err);

        // 3D CellComplex material conductivity inversion.
        let c3 = CellComplex::from_grid_3d(4, 4, 4, 1.0, 1.0, 1.0).unwrap();
        let hs3 = HodgeStar::unit(&c3);
        let n3 = c3.n0;
        let robin3 = vec![0.1; n3];
        let k3_init = vec![1.0; c3.n1];
        let mut k3_true = k3_init.clone();
        k3_true[..(c3.n1 / 3)].fill(2.5);
        let f3: Vec<f64> = (0..n3).map(|i| 1.0 + 0.1 * (i as f64)).collect();
        let sc3_true = hs3.with_scaled_star1(&k3_true).unwrap();
        let pde3_true = GenericLinearProblem {
            k_mat: c3
                .assemble_laplacian_0(&sc3_true.star1, Some(&robin3))
                .unwrap(),
            free_mask: vec![true; n3],
            node_pos: c3
                .node_pos
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };
        let mut cache3 = AmortizedDeflationCache::default();
        let v_null3 = vec![vec![1.0; n3]];
        let mut ctx3 = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache3,
            v_null: &v_null3,
            local_precond: None,
            tol: 1e-13,
            max_iters: 800,
        };
        let mut u3_true = vec![0.0; n3];
        pde3_true
            .solve_amortized(&f3, &mut u3_true, &mut ctx3)
            .unwrap();
        let probe3 = PointProbeOperator::from_indices(
            n3,
            (0..n3).step_by(2).collect(),
            ObservationModality::IrThermography,
        )
        .with_sigma_obs(0.01);
        let mut y3 = vec![0.0; probe3.obs_dim()];
        probe3.apply(&u3_true, &mut y3).unwrap();
        let res3 = invert_edge_conductivity(
            &c3,
            &hs3,
            &robin3,
            &probe3,
            (&f3, &y3, &k3_init),
            &mut ctx3,
            cfg,
        )
        .unwrap();
        assert!(res3.pde_rel_residual < 1e-10);
        assert!(res3.obs_residual_rms < 0.05);
    }
}
