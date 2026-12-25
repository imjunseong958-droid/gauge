//! Matrix-free FP64 Schur PCG, Papandreou-Yuille Perturb-and-MAP uncertainty probing,
//! and nonlinear IFT Gauss–Newton material conductivity inversion ([`invert_edge_conductivity`]).

use gauge_geom::dec::{CellComplex, HodgeStar};
use serde::{Deserialize, Serialize};

use super::operators::ObservationOperator;
use super::real2sim::{
    confidence_from_variances, solve_spd_jittered, PhysicsWoodburyConfig, PriorOp, RademacherRng,
};
use crate::accel::{AxiomMask, SimSolveError, SimSolveResult};
use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};

fn cholesky_factor_jittered(s: &[f64], m: usize) -> SimSolveResult<Vec<f64>> {
    let mut jitter = 0.0;
    for attempt in 0..6 {
        let mut a = s.to_vec();
        if jitter > 0.0 {
            for i in 0..m {
                a[i * m + i] += jitter;
            }
        }
        let mut ok = true;
        for j in 0..m {
            let start = j * m;
            let mut pivot = a[start + j];
            for k in 0..j {
                pivot -= a[start + k] * a[start + k];
            }
            if !(pivot > 0.0 && pivot.is_finite()) {
                ok = false;
                break;
            }
            let root = pivot.sqrt();
            a[start + j] = root;
            for i in (j + 1)..m {
                let row = i * m;
                let mut dot = 0.0;
                for k in 0..j {
                    dot += a[row + k] * a[start + k];
                }
                a[row + j] = (a[row + j] - dot) / root;
            }
        }
        if ok {
            return Ok(a);
        }
        jitter = if attempt == 0 { 1e-12 } else { jitter * 100.0 };
    }
    Err(SimSolveError::ConvergenceFailed(
        "Dual Woodbury Schur matrix is not SPD".to_owned(),
    ))
}

fn cholesky_quad_form(chol: &[f64], m: usize, b: &[f64], y: &mut [f64]) -> f64 {
    let mut sum_sq = 0.0;
    for i in 0..m {
        let row = i * m;
        let mut acc = b[i];
        for k in 0..i {
            acc -= chol[row + k] * y[k];
        }
        let yi = acc / chol[row + i];
        y[i] = yi;
        sum_sq += yi * yi;
    }
    sum_sq
}

/// Direct Cholesky posterior state variance: $\operatorname{diag}(K^{-1} W_F K^{-\top}) - \operatorname{diag}(V S^{-1} V^\top)$.
pub(super) fn direct_posterior_uncertainty(
    pde: &GenericLinearProblem,
    g_rows: &[Vec<f64>],
    s_mat: &[f64],
    final_prior: &PriorOp<'_>,
    free_mask: &[bool],
    ctx: &mut AmortizedSolveCtx<'_>,
    probes: usize,
) -> SimSolveResult<(Vec<f64>, Vec<f64>)> {
    let (n, m) = (pde.k_mat.n_rows, g_rows.len());
    if !free_mask.iter().any(|&f| f) {
        return Ok((vec![0.0; n], vec![1.0; n]));
    }
    let chol = cholesky_factor_jittered(s_mat, m)?;
    let mut v_rows: Vec<Vec<f64>> = vec![vec![0.0; n]; m];
    let mut wg = vec![0.0; n];
    for j in 0..m {
        final_prior.apply_free_cov(free_mask, &g_rows[j], &mut wg)?;
        let (_, _) = pde.solve_amortized(&wg, &mut v_rows[j], ctx)?;
    }
    let (mut var_red, mut col, mut y_buf) = (vec![0.0; n], vec![0.0; m], vec![0.0; m]);
    for i in 0..n {
        for j in 0..m {
            col[j] = v_rows[j][i];
        }
        var_red[i] = cholesky_quad_form(&chol, m, &col, &mut y_buf).max(0.0);
    }

    let mut var_prior = vec![0.0; n];
    if n <= 256 {
        let (mut e_i, mut wf_row) = (vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            e_i[i] = 1.0;
            let (k_inv_row, _, _) = pde.solve_ift_adjoint(&e_i, ctx)?;
            e_i[i] = 0.0;
            final_prior.apply_free_cov(free_mask, &k_inv_row, &mut wf_row)?;
            var_prior[i] = k_inv_row
                .iter()
                .zip(&wf_row)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .max(0.0);
        }
    } else {
        let k_probes = probes.max(8);
        let mut rng = RademacherRng::new(0);
        let (mut eta, mut u_s) = (vec![0.0; n], vec![0.0; n]);
        for _ in 0..k_probes {
            final_prior.sample_free_sqrt(free_mask, &mut rng, &mut eta)?;
            u_s.fill(0.0);
            let (_, _) = pde.solve_amortized(&eta, &mut u_s, ctx)?;
            for i in 0..n {
                var_prior[i] += u_s[i] * u_s[i];
            }
        }
        let inv_k = 1.0 / (k_probes as f64);
        for i in 0..n {
            var_prior[i] = (var_prior[i] * inv_k).max(var_red[i]);
        }
    }
    let u_unc: Vec<f64> = var_prior
        .iter()
        .zip(&var_red)
        .map(|(&vp, &vr)| (vp - vr).max(0.0))
        .collect();
    let conf = confidence_from_variances(&var_prior, &u_unc);
    Ok((u_unc, conf))
}

/// Configuration for nonlinear constitutive material inversion ([`invert_edge_conductivity`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialInversionConfig {
    pub bounds: (f64, f64),
    pub sigma_log_prior: f64,
    pub sigma_obs: f64,
    pub gn_steps: usize,
    pub damping: f64,
    pub pde_tol: f64,
    pub pde_max_iters: usize,
}

impl Default for MaterialInversionConfig {
    fn default() -> Self {
        Self {
            bounds: (1e-3, 1e6),
            sigma_log_prior: 0.75,
            sigma_obs: 0.08,
            gn_steps: 3,
            damping: 0.8,
            pde_tol: 1e-13,
            pde_max_iters: 1200,
        }
    }
}

/// Certified output of [`invert_edge_conductivity`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialInversionResult {
    pub theta_posterior: Vec<f64>,
    pub u_posterior: Vec<f64>,
    pub pde_rel_residual: f64,
    pub obs_residual_rms: f64,
    pub gn_steps_run: usize,
}

/// Borrowed problem bundle for matrix-free Schur PCG solves (keeps signatures compact).
pub(super) struct MatrixFreeSchur<'a> {
    pub pde: &'a GenericLinearProblem,
    pub obs_op: &'a dyn ObservationOperator,
    pub prior: &'a PriorOp<'a>,
    pub free: &'a [bool],
    pub r_diag: &'a [f64],
    pub cfg: &'a PhysicsWoodburyConfig,
}

impl MatrixFreeSchur<'_> {
    /// Solve $(R + A W_F A^\top) z = \text{rhs}$ via matrix-free FP64 PCG sharing `ctx.cache`.
    pub(super) fn solve_pcg(
        &self,
        rhs: &[f64],
        ctx: &mut AmortizedSolveCtx<'_>,
    ) -> SimSolveResult<Vec<f64>> {
        let (n, m) = (self.pde.k_mat.n_rows, self.obs_op.obs_dim());
        let mut x = vec![0.0; m];
        let b_sq: f64 = rhs.iter().map(|v| v * v).sum();
        if b_sq <= 1e-36 {
            return Ok(x);
        }
        let tol2 = self.cfg.schur_cg_tol.max(1e-14).powi(2) * b_sq;
        let inv_r: Vec<f64> = self.r_diag.iter().map(|&r| 1.0 / r.max(1e-18)).collect();

        let mut r = rhs.to_vec();
        let mut z: Vec<f64> = r.iter().zip(&inv_r).map(|(a, b)| a * b).collect();
        let mut p = z.clone();
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();

        let (mut lt_p, mut wf_at_p, mut u_tmp) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut a_wf, mut ap) = (vec![0.0; m], vec![0.0; m]);

        for _ in 0..self.cfg.schur_cg_iters.max(1) {
            let r_sq: f64 = r.iter().map(|v| v * v).sum();
            if r_sq <= tol2 || rz <= 1e-36 {
                break;
            }
            self.obs_op.apply_transpose(&p, &mut lt_p)?;
            let (at_p, _, _) = self.pde.solve_ift_adjoint(&lt_p, ctx)?;
            self.prior.apply_free_cov(self.free, &at_p, &mut wf_at_p)?;
            u_tmp.fill(0.0);
            let (_, _) = self.pde.solve_amortized(&wf_at_p, &mut u_tmp, ctx)?;
            self.obs_op.apply(&u_tmp, &mut a_wf)?;
            for j in 0..m {
                ap[j] = self.r_diag[j] * p[j] + a_wf[j];
            }
            let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
            if pap <= 1e-36 {
                break;
            }
            let alpha = rz / pap;
            for j in 0..m {
                x[j] += alpha * p[j];
                r[j] -= alpha * ap[j];
                z[j] = r[j] * inv_r[j];
            }
            let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            let beta = rz_new / rz.max(1e-36);
            for j in 0..m {
                p[j] = z[j] + beta * p[j];
            }
            rz = rz_new;
        }
        Ok(x)
    }

    /// Map dual vector $z \in \mathbb{R}^M$ to state increment $K^{-1} W_F A^\top z \in \mathbb{R}^N$.
    fn map_dual_to_state(
        &self,
        z: &[f64],
        ctx: &mut AmortizedSolveCtx<'_>,
        out: &mut [f64],
    ) -> SimSolveResult<()> {
        let n = self.pde.k_mat.n_rows;
        let mut lt_z = vec![0.0; n];
        self.obs_op.apply_transpose(z, &mut lt_z)?;
        let (at_z, _, _) = self.pde.solve_ift_adjoint(&lt_z, ctx)?;
        let mut wf_at = vec![0.0; n];
        self.prior.apply_free_cov(self.free, &at_z, &mut wf_at)?;
        out.fill(0.0);
        let (_, _) = self.pde.solve_amortized(&wf_at, out, ctx)?;
        Ok(())
    }
}

/// Box-constrained 2-way KKT Active-Set solver (Matrix-Free FP64 Schur PCG path).
pub(super) fn active_set_matrix_free(
    pde: &GenericLinearProblem,
    obs_op: &dyn ObservationOperator,
    r_obs: &[f64],
    r_diag: &[f64],
    prior: &PriorOp<'_>,
    ctx: &mut AmortizedSolveCtx<'_>,
    cfg: &PhysicsWoodburyConfig,
) -> SimSolveResult<(Vec<f64>, Vec<bool>, usize)> {
    let (n, m) = (pde.k_mat.n_rows, obs_op.obs_dim());
    let (lower, upper) = (cfg.passivity_lower, cfg.passivity_upper);
    let (lo_val, hi_val) = (
        lower.unwrap_or(f64::NEG_INFINITY),
        upper.unwrap_or(f64::INFINITY),
    );

    let solve_on_free = |free: &[bool],
                         q_fixed: &[f64],
                         ctx: &mut AmortizedSolveCtx<'_>|
     -> SimSolveResult<Vec<f64>> {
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
        let r_eff = if q0.iter().any(|&v| v != 0.0) {
            let mut u0 = vec![0.0; n];
            let (_, _) = pde.solve_amortized(&q0, &mut u0, ctx)?;
            let mut aq0 = vec![0.0; m];
            obs_op.apply(&u0, &mut aq0)?;
            r_obs.iter().zip(&aq0).map(|(a, b)| a - b).collect()
        } else {
            r_obs.to_vec()
        };
        let schur = MatrixFreeSchur {
            pde,
            obs_op,
            prior,
            free,
            r_diag,
            cfg,
        };
        let z = schur.solve_pcg(&r_eff, ctx)?;
        let mut lt_z = vec![0.0; n];
        obs_op.apply_transpose(&z, &mut lt_z)?;
        let (at_z, _, _) = pde.solve_ift_adjoint(&lt_z, ctx)?;
        let mut delta_f = vec![0.0; n];
        prior.apply_free_cov(free, &at_z, &mut delta_f)?;
        let mut q_full = q_fixed.to_vec();
        for i in 0..n {
            if free[i] {
                q_full[i] = q0[i] + delta_f[i];
            }
        }
        Ok(q_full)
    };

    let (mut free, mut q_fixed) = (vec![true; n], vec![0.0; n]);
    let mut q_cur = solve_on_free(&free, &q_fixed, ctx)?;
    if lower.is_none() && upper.is_none() {
        return Ok((q_cur, free, 0));
    }

    let max_as = cfg.max_active_set_iters.max(1);
    let mut seen_masks: Vec<Vec<bool>> = Vec::with_capacity(max_as);
    let mut grad_prec = vec![0.0; n];
    let mut iters = 0usize;
    for it in 1..=max_as {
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
                break;
            }
            q_cur = solve_on_free(&free, &q_fixed, ctx)?;
            continue;
        }

        let mut u_q = vec![0.0; n];
        let (_, _) = pde.solve_amortized(&q_cur, &mut u_q, ctx)?;
        let mut aq = vec![0.0; m];
        obs_op.apply(&u_q, &mut aq)?;
        let scaled_res: Vec<f64> = (0..m).map(|j| (aq[j] - r_obs[j]) / r_diag[j]).collect();
        let mut lt_r = vec![0.0; n];
        obs_op.apply_transpose(&scaled_res, &mut lt_r)?;
        let (at_r, _, _) = pde.solve_ift_adjoint(&lt_r, ctx)?;
        prior.apply_prec(&q_cur, &mut grad_prec)?;

        let mut release_all = Vec::new();
        let mut best_release: Option<(usize, f64)> = None;
        for i in 0..n {
            if free[i] {
                continue;
            }
            let g_i = at_r[i] + grad_prec[i];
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
        q_cur = solve_on_free(&free, &q_fixed, ctx)?;
    }

    for q in &mut q_cur {
        *q = q.clamp(lo_val, hi_val);
    }
    Ok((q_cur, free, iters))
}

/// Antithetic Papandreou–Yuille Perturb-and-MAP posterior state variance estimator.
pub(super) fn perturb_and_map_uncertainty(
    schur: &MatrixFreeSchur<'_>,
    ctx: &mut AmortizedSolveCtx<'_>,
) -> SimSolveResult<(Vec<f64>, Vec<f64>)> {
    let (n, m) = (schur.pde.k_mat.n_rows, schur.obs_op.obs_dim());
    if !schur.free.iter().any(|&f| f) {
        return Ok((vec![0.0; n], vec![1.0; n]));
    }
    let k_probes = if n <= 512 && m <= 256 {
        schur.cfg.uncertainty_probes.max(8)
    } else {
        schur.cfg.uncertainty_probes.clamp(8, 32)
    };
    let mut rng = RademacherRng::new(0);
    let (mut var_prior, mut var_post_raw) = (vec![0.0; n], vec![0.0; n]);
    let sqrt_r: Vec<f64> = schur.r_diag.iter().map(|&r| r.sqrt()).collect();
    let (mut eta1, mut u_prior, mut d1, mut d2) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut a_eta1, mut eta2) = (vec![0.0; m], vec![0.0; m]);
    for _ in 0..k_probes {
        schur
            .prior
            .sample_free_sqrt(schur.free, &mut rng, &mut eta1)?;
        for j in 0..m {
            eta2[j] = rng.next_sign() * sqrt_r[j];
        }
        u_prior.fill(0.0);
        let (_, _) = schur.pde.solve_amortized(&eta1, &mut u_prior, ctx)?;
        schur.obs_op.apply(&u_prior, &mut a_eta1)?;

        let z1 = schur.solve_pcg(&a_eta1, ctx)?;
        schur.map_dual_to_state(&z1, ctx, &mut d1)?;

        let z2 = schur.solve_pcg(&eta2, ctx)?;
        schur.map_dual_to_state(&z2, ctx, &mut d2)?;

        for i in 0..n {
            var_prior[i] += u_prior[i] * u_prior[i];
            let diff = u_prior[i] - d1[i];
            var_post_raw[i] += diff * diff + d2[i] * d2[i];
        }
    }
    let inv_k = 1.0 / (k_probes as f64);
    let mut u_unc = vec![0.0; n];
    for i in 0..n {
        var_prior[i] *= inv_k;
        u_unc[i] = (var_post_raw[i] * inv_k).min(var_prior[i]).max(0.0);
    }
    let conf = confidence_from_variances(&var_prior, &u_unc);
    Ok((u_unc, conf))
}

/// Nonlinear Real2Sim constitutive material inversion recovering strictly positive per-edge
/// conductivities $k_e > 0$ on **any** 1D/2D/3D Layer-0 [`CellComplex`] + [`HodgeStar`].
///
/// Parameterizes $k_e = \exp(\log k_e) \in [k_{\min}, k_{\max}]$ and runs damped IFT Gauss–Newton
/// Dual Woodbury steps using exact DEC edge sensitivity
/// $(A_{\log k})_{j, e} = -(d_0 G_{u,j})_e \cdot (\star_{1,e} k_e) \cdot (d_0 u)_e$
/// with 5-step halving backtracking line search and exact forward PDE certification.
pub fn invert_edge_conductivity(
    complex: &CellComplex,
    base_hodge: &HodgeStar,
    robin_h: &[f64],
    obs_op: &dyn ObservationOperator,
    data: (&[f64], &[f64], &[f64]),
    ctx: &mut AmortizedSolveCtx<'_>,
    cfg: MaterialInversionConfig,
) -> SimSolveResult<MaterialInversionResult> {
    let (f_nom, y_obs, k_edge_init) = data;
    let (n, n_edges, m) = (complex.n0, complex.n1, obs_op.obs_dim());
    if f_nom.len() != n
        || robin_h.len() != n
        || y_obs.len() != m
        || k_edge_init.len() != n_edges
        || obs_op.state_dim() != n
        || m == 0
    {
        return Err(SimSolveError::InvalidInput(
            "invert_edge_conductivity dimension mismatch".to_owned(),
        ));
    }
    let lo_k = cfg.bounds.0.max(1e-12);
    let hi_k = cfg.bounds.1.max(lo_k * 1.01);
    let (lo_log, hi_log) = (lo_k.ln(), hi_k.ln());
    let log_k0: Vec<f64> = k_edge_init
        .iter()
        .map(|&k| k.clamp(lo_k, hi_k).ln())
        .collect();
    let mut log_k = log_k0.clone();
    let w_prior = cfg.sigma_log_prior.max(1e-6).powi(2);

    let r_diag: Vec<f64> = match obs_op.obs_variance() {
        Some(v) if v.len() == m => v.into_iter().map(|x| x.max(1e-18)).collect(),
        _ => vec![cfg.sigma_obs.max(1e-12).powi(2); m],
    };

    let node_pos: Vec<[f32; 3]> = complex
        .node_pos
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();

    let build_pde = |lk: &[f64]| -> SimSolveResult<GenericLinearProblem> {
        let k_edge: Vec<f64> = lk.iter().map(|&v| v.exp()).collect();
        let scaled = base_hodge
            .with_scaled_star1(&k_edge)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let k_mat = complex
            .assemble_laplacian_0(&scaled.star1, Some(robin_h))
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        Ok(GenericLinearProblem {
            k_mat,
            free_mask: vec![true; n],
            node_pos: node_pos.clone(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        })
    };

    let (saved_tol, saved_max) = (ctx.tol, ctx.max_iters);
    (ctx.tol, ctx.max_iters) = (cfg.pde_tol, cfg.pde_max_iters);

    let mut cur_pde = build_pde(&log_k)?;
    let mut u_cur = vec![0.0; n];
    let (_, _) = cur_pde.solve_amortized(f_nom, &mut u_cur, ctx)?;

    let map_loss = |y_pred: &[f64], lk: &[f64]| -> f64 {
        let obs_term: f64 = y_pred
            .iter()
            .zip(y_obs)
            .zip(&r_diag)
            .map(|((&yp, &yo), &rv)| 0.5 * (yp - yo).powi(2) / rv)
            .sum();
        let reg_term: f64 = lk
            .iter()
            .zip(&log_k0)
            .map(|(&l, &l0)| 0.5 * (l - l0).powi(2) / w_prior)
            .sum();
        obs_term + reg_term
    };

    let (mut y_cur, mut du_e, mut dg_e) = (vec![0.0; m], vec![0.0; n_edges], vec![0.0; n_edges]);
    let (mut e_j, mut lt_ej) = (vec![0.0; m], vec![0.0; n]);
    let mut steps_run = 0usize;

    for _ in 0..cfg.gn_steps.max(1) {
        steps_run += 1;
        obs_op.apply(&u_cur, &mut y_cur)?;
        let cur_loss = map_loss(&y_cur, &log_k);
        let r_obs: Vec<f64> = y_obs.iter().zip(&y_cur).map(|(a, b)| a - b).collect();
        complex
            .grad_0(&u_cur, &mut du_e)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;

        let mut a_rows: Vec<Vec<f64>> = vec![vec![0.0; n_edges]; m];
        for j in 0..m {
            e_j[j] = 1.0;
            obs_op.apply_transpose(&e_j, &mut lt_ej)?;
            e_j[j] = 0.0;
            let (g_j, _, _) = cur_pde.solve_ift_adjoint(&lt_ej, ctx)?;
            complex
                .grad_0(&g_j, &mut dg_e)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            for e in 0..n_edges {
                a_rows[j][e] = -dg_e[e] * base_hodge.star1[e] * log_k[e].exp() * du_e[e];
            }
        }

        let delta_prior: Vec<f64> = log_k0.iter().zip(&log_k).map(|(a, b)| a - b).collect();
        let mut rhs_gn = vec![0.0; m];
        for j in 0..m {
            let adp: f64 = a_rows[j].iter().zip(&delta_prior).map(|(a, b)| a * b).sum();
            rhs_gn[j] = r_obs[j] - adp;
        }
        let mut s_mat = vec![0.0; m * m];
        for r in 0..m {
            for c in r..m {
                let mut acc = if r == c { r_diag[r] } else { 0.0 };
                for e in 0..n_edges {
                    acc += a_rows[r][e] * w_prior * a_rows[c][e];
                }
                (s_mat[r * m + c], s_mat[c * m + r]) = (acc, acc);
            }
        }
        let alpha = solve_spd_jittered(&s_mat, m, &rhs_gn)?;
        let mut d_logk = delta_prior;
        for (j, &aj) in alpha.iter().enumerate() {
            for e in 0..n_edges {
                d_logk[e] += w_prior * a_rows[j][e] * aj;
            }
        }

        let mut step_size = cfg.damping.clamp(0.05, 1.0);
        let mut accepted = false;
        let mut cand_y = vec![0.0; m];
        for _ in 0..5 {
            let cand_lk: Vec<f64> = log_k
                .iter()
                .zip(&d_logk)
                .map(|(&lk, &dl)| (lk + step_size * dl).clamp(lo_log, hi_log))
                .collect();
            let cand_pde = build_pde(&cand_lk)?;
            let mut cand_u = vec![0.0; n];
            let (_, _) = cand_pde.solve_amortized(f_nom, &mut cand_u, ctx)?;
            obs_op.apply(&cand_u, &mut cand_y)?;
            if map_loss(&cand_y, &cand_lk) <= cur_loss + 1e-12 {
                (log_k, cur_pde, u_cur, accepted) = (cand_lk, cand_pde, cand_u, true);
                break;
            }
            step_size *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    (ctx.tol, ctx.max_iters) = (saved_tol, saved_max);

    let mut ku = vec![0.0; n];
    cur_pde
        .k_mat
        .apply(&u_cur, &mut ku)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let res_sq: f64 = ku.iter().zip(f_nom).map(|(a, b)| (a - b).powi(2)).sum();
    let rhs_sq: f64 = f_nom.iter().map(|v| v * v).sum();
    let pde_rel_residual = res_sq.sqrt() / rhs_sq.sqrt().max(1e-15);

    obs_op.apply(&u_cur, &mut y_cur)?;
    let obs_residual_rms = (y_cur
        .iter()
        .zip(y_obs)
        .map(|(&yp, &yo)| (yp - yo).powi(2))
        .sum::<f64>()
        / (m as f64))
        .sqrt();

    Ok(MaterialInversionResult {
        theta_posterior: log_k.into_iter().map(f64::exp).collect(),
        u_posterior: u_cur,
        pde_rel_residual,
        obs_residual_rms,
        gn_steps_run: steps_run,
    })
}
