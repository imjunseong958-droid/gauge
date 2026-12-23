//! Track 3C (`#892`, Long-Horizon Chaotic Control $T \gg \tau_\lambda$):
//! - Automatic Lyapunov regime branching ([`LyapunovAdjointRegime`],
//!   [`select_lyapunov_adjoint_regime`]) between finite-horizon checkpoint IFT ($T \lesssim \tau_\lambda$)
//!   and Non-Intrusive Least-Squares Adjoint Shadowing (NILSAS, $T \gg \tau_\lambda$).
//! - Single-cache block-$V_\theta$ amortized deflation ([`solve_block_spd_amortized`],
//!   [`nilsas_block_deflated_adjoint`]) solving all $p = M_u + 1$ shadowing directions
//!   simultaneously through one shared [`AmortizedDeflationCache`] + [`BnnDeflatedOperator`]
//!   and an exact $O(K M_u^3)$ block-tridiagonal SPD Schur-complement KKT solver.
//!
//! Note on formal verification: Lean 4 is not installed in this environment; NILSAS shadowing
//! accuracy, Lyapunov branching, and block-$V_\theta$ deflation parity are numerically verified
//! by unit/integration tests and remain unverified by a proof assistant.

use crate::accel::{
    solve_csr_pcg_certified, BnnDeflatedOperator, DeflationBasis, DimensionlessOperatorSpec,
    SimSolveError, SimSolveResult,
};
use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};

/// Adjoint sensitivity regime selected from the trajectory horizon $T$ vs Lyapunov time
/// $\tau_\lambda = 1 / \lambda_1$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LyapunovAdjointRegime {
    /// Automatically choose finite-horizon IFT when $\lambda_1 T \le \tau_{\text{switch}}$ and
    /// NILSAS shadowing when $\lambda_1 T > \tau_{\text{switch}}$.
    Auto,
    /// Standard finite-horizon checkpoint IFT adjoint ($T \lesssim \tau_\lambda$).
    FiniteHorizonIft,
    /// Long-horizon Non-Intrusive Least-Squares Adjoint Shadowing ($T \gg \tau_\lambda$).
    LongHorizonNilsas,
}

/// Select between [`LyapunovAdjointRegime::FiniteHorizonIft`] and
/// [`LyapunovAdjointRegime::LongHorizonNilsas`] from horizon duration `horizon_time` ($T$)
/// and leading Lyapunov exponent `max_lyapunov_exp` ($\lambda_1$).
pub fn select_lyapunov_adjoint_regime(
    horizon_time: f64,
    max_lyapunov_exp: f64,
    switching_threshold: f64,
) -> LyapunovAdjointRegime {
    let thresh = switching_threshold.max(0.1);
    if max_lyapunov_exp.is_finite()
        && horizon_time.is_finite()
        && max_lyapunov_exp > 0.0
        && horizon_time * max_lyapunov_exp > thresh
    {
        LyapunovAdjointRegime::LongHorizonNilsas
    } else {
        LyapunovAdjointRegime::FiniteHorizonIft
    }
}

/// Configuration for [`nilsas_block_deflated_adjoint`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NilsasConfig {
    /// Number of homogeneous adjoint modes $M \ge M_u$ (propagates $p = M + 1$ columns total).
    pub num_unstable_modes: usize,
    /// Timesteps per QR-orthogonalization segment ($\Delta T \sim O(\tau_\lambda)$).
    pub segment_steps: usize,
    /// Timestep size $\Delta t > 0$ used to scale estimated Lyapunov exponents.
    pub dt: f64,
    /// Regime selector (`Auto`, `FiniteHorizonIft`, or `LongHorizonNilsas`).
    pub regime: LyapunovAdjointRegime,
    /// Optional known leading Lyapunov exponent $\lambda_1$ for `Auto` branching; when `None`,
    /// estimated automatically via a 1-segment backward probe.
    pub estimated_max_lyapunov: Option<f64>,
    /// Dimensionless switch threshold on $\lambda_1 T$ for `Auto` mode (default `2.5`).
    pub lyapunov_switch_threshold: f64,
    /// Enable single-cache block-$V_\theta$ BNN deflation across all $p = M + 1$ columns.
    pub enable_deflation: bool,
}

impl Default for NilsasConfig {
    fn default() -> Self {
        Self {
            num_unstable_modes: 2,
            segment_steps: 40,
            dt: 0.01,
            regime: LyapunovAdjointRegime::Auto,
            estimated_max_lyapunov: None,
            lyapunov_switch_threshold: 2.5,
            enable_deflation: true,
        }
    }
}

/// Result of [`nilsas_block_deflated_adjoint`].
#[derive(Clone, Debug, PartialEq)]
pub struct NilsasAdjointResult {
    /// Selected concrete regime (`FiniteHorizonIft` or `LongHorizonNilsas`).
    pub regime_used: LyapunovAdjointRegime,
    /// Time-averaged ergonomic/ergodic sensitivity $\frac{d\bar{J}}{ds} \in \mathbb{R}^{n_p}$.
    pub param_grad: Vec<f64>,
    /// Estimated leading $M$ Lyapunov exponents from QR diagonal factors (empty for pure IFT).
    pub lyapunov_exponents: Vec<f64>,
    /// Maximum adjoint norm observed across backward steps (bounded $O(1)$ for NILSAS vs
    /// exponentially growing for standard IFT on chaotic systems).
    pub max_adjoint_norm: f64,
    /// Maximum segment interface continuity residual $\|a_k - R_{k+1} a_{k+1} - b_{k+1}\|_2$.
    pub kkt_continuity_residual: f64,
    /// Total PCG iterations summed across all $T \cdot p$ linear solves.
    pub total_pcg_iters: usize,
    /// Number of deflation basis builds performed during this call (`<= 1` on static operator).
    pub cache_builds: usize,
    /// Number of deflation cache hits during this call.
    pub cache_hits: usize,
    pub num_segments: usize,
    pub block_width: usize,
}

/// Linearized per-step adjoint operator for an implicit dynamical trajectory
/// $K_t u_{t+1} = F_t(u_t, s)$ with ergodic objective $\bar{J}(s) = \frac{1}{T}\sum_{t=0}^{T-1} J_t(u_t, s)$.
pub trait NilsasStepOperator {
    fn state_dim(&self) -> usize;
    fn num_steps(&self) -> usize;
    fn param_dim(&self) -> usize;
    /// SPD implicit step operator $K_t$ shared across all $p = M + 1$ columns at step `step`.
    fn implicit_operator(&self, step: usize) -> &GenericLinearProblem;
    /// Apply explicit-side Jacobian transpose $y = (\partial F_t / \partial u_t)^\top z$.
    fn apply_explicit_jacobian_t(&self, step: usize, z: &[f64], y_out: &mut [f64]);
    /// Evaluate per-step objective gradient $\nabla_{u_t} J_t(u_t, s)$.
    fn objective_state_grad(&self, step: usize, g_out: &mut [f64]);
    /// Accumulate $\langle z, \partial F_t / \partial s \rangle$ (plus $\partial J_t / \partial s$
    /// when `include_direct_obj` is `true`) into `out_grad`.
    fn param_sensitivity_dot(
        &self,
        step: usize,
        z: &[f64],
        include_direct_obj: bool,
        out_grad: &mut [f64],
    );
}

/// Cached whitened spec & basis reused across consecutive steps sharing the same `GenericLinearProblem`.
struct StepBlockCache {
    last_ptr: usize,
    spec: Option<DimensionlessOperatorSpec>,
    basis: Option<DeflationBasis>,
}

impl StepBlockCache {
    fn new() -> Self {
        Self {
            last_ptr: 0,
            spec: None,
            basis: None,
        }
    }

    fn solve_block(
        &mut self,
        pde: &GenericLinearProblem,
        rhs_cols: &[Vec<f64>],
        ctx: &mut AmortizedSolveCtx<'_>,
        enable_deflation: bool,
    ) -> SimSolveResult<(Vec<Vec<f64>>, usize)> {
        let n = pde.k_mat.n_rows;
        let p = rhs_cols.len();
        if p == 0 {
            return Ok((Vec::new(), 0));
        }

        if enable_deflation {
            let ptr = pde as *const GenericLinearProblem as usize;
            if self.last_ptr != ptr || self.spec.is_none() {
                let spec = pde.to_dimensionless_spec()?;
                let basis = ctx
                    .cache
                    .get_or_build(&spec, ctx.accel, ctx.v_null)
                    .cloned();
                self.last_ptr = ptr;
                self.spec = Some(spec);
                self.basis = basis;
            } else {
                // Amortized hit for the remaining steps/columns on the same operator.
                ctx.cache.hits += p;
            }
        }

        let mut sols = Vec::with_capacity(p);
        let mut total_iters = 0usize;
        if enable_deflation
            && let (Some(spec), Some(basis)) = (self.spec.as_ref(), self.basis.as_ref())
        {
            let bnn = BnnDeflatedOperator::new(spec, basis, ctx.local_precond, true);
            for rhs in rhs_cols {
                let mut x = vec![0.0f64; n];
                let (iters, _, _) = solve_csr_pcg_certified(
                    &pde.k_mat,
                    rhs,
                    &mut x,
                    Some(&bnn),
                    Some(&pde.free_mask),
                    ctx.tol,
                    ctx.max_iters,
                )?;
                total_iters += iters;
                sols.push(x);
            }
        } else {
            for rhs in rhs_cols {
                let mut x = vec![0.0f64; n];
                let (iters, _, _) = solve_csr_pcg_certified(
                    &pde.k_mat,
                    rhs,
                    &mut x,
                    ctx.local_precond,
                    Some(&pde.free_mask),
                    ctx.tol,
                    ctx.max_iters,
                )?;
                total_iters += iters;
                sols.push(x);
            }
        }
        Ok((sols, total_iters))
    }
}

/// Solve a block of $p$ linear SPD systems $K^\top Z = B$ simultaneously using ONE shared
/// [`AmortizedDeflationCache`] lookup and [`BnnDeflatedOperator`].
pub fn solve_block_spd_amortized(
    pde: &GenericLinearProblem,
    rhs_cols: &[Vec<f64>],
    ctx: &mut AmortizedSolveCtx<'_>,
    enable_deflation: bool,
) -> SimSolveResult<(Vec<Vec<f64>>, usize)> {
    let mut cache = StepBlockCache::new();
    cache.solve_block(pde, rhs_cols, ctx, enable_deflation)
}

/// Deterministic orthonormal seed basis $Q \in \mathbb{R}^{n \times m}$ for NILSAS homogeneous modes.
fn deterministic_orthonormal_seed(n: usize, m: usize) -> Vec<Vec<f64>> {
    let mut cols = Vec::with_capacity(m);
    let mut state: u64 = 0x243f_6a88_85a3_08d3 ^ ((n as u64) << 16) ^ (m as u64);
    for col_idx in 0..m {
        let mut v = vec![0.0f64; n];
        for (i, slot) in v.iter_mut().enumerate() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407 ^ (i as u64) ^ ((col_idx as u64) << 32));
            let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            *slot = 2.0 * u - 1.0;
        }
        cols.push(v);
    }
    let _ = mgs_qr_columns(&mut cols);
    cols
}

/// Two-pass Modified Gram–Schmidt QR factorization of `cols` ($m$ vectors in $\mathbb{R}^n$).
/// Overwrites `cols` with orthonormal $Q$ and returns upper-triangular $R \in \mathbb{R}^{m \times m}$.
fn mgs_qr_columns(cols: &mut [Vec<f64>]) -> Vec<f64> {
    let m = cols.len();
    if m == 0 {
        return Vec::new();
    }
    let n = cols[0].len();
    let mut r_mat = vec![0.0f64; m * m];
    for j in 0..m {
        for _ in 0..2 {
            for i in 0..j {
                let dot: f64 = cols[i].iter().zip(&cols[j]).map(|(&a, &b)| a * b).sum();
                r_mat[i * m + j] += dot;
                for k in 0..n {
                    let qik = cols[i][k];
                    cols[j][k] -= dot * qik;
                }
            }
        }
        let nrm = cols[j].iter().map(|v| v * v).sum::<f64>().sqrt();
        if nrm.is_finite() && nrm > 1e-15 {
            r_mat[j * m + j] = nrm;
            let inv = 1.0 / nrm;
            for x in &mut cols[j] {
                *x *= inv;
            }
        } else {
            r_mat[j * m + j] = 0.0;
            // Construct an arbitrary orthonormal fallback direction orthogonal to 0..j.
            let mut fb = vec![0.0f64; n];
            fb[j % n] = 1.0;
            for col in cols.iter().take(j) {
                let dot: f64 = col.iter().zip(&fb).map(|(&a, &b)| a * b).sum();
                for (fbi, &qi) in fb.iter_mut().zip(col) {
                    *fbi -= dot * qi;
                }
            }
            let fnrm = fb.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);
            for k in 0..n {
                cols[j][k] = fb[k] / fnrm;
            }
        }
    }
    r_mat
}

fn mat_mul_sq(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * m];
    for i in 0..m {
        for k in 0..m {
            let aik = a[i * m + k];
            for j in 0..m {
                c[i * m + j] += aik * b[k * m + j];
            }
        }
    }
    c
}

fn mat_transpose_sq(a: &[f64], m: usize) -> Vec<f64> {
    let mut t = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..m {
            t[j * m + i] = a[i * m + j];
        }
    }
    t
}

fn mat_vec_sq(a: &[f64], x: &[f64], m: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; m];
    for i in 0..m {
        let mut s = 0.0;
        for j in 0..m {
            s += a[i * m + j] * x[j];
        }
        y[i] = s;
    }
    y
}

fn cholesky_small(a: &[f64], m: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = a[i * m + j];
            for k in 0..j {
                sum -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                if !(sum.is_finite() && sum > 1e-18) {
                    return None;
                }
                l[i * m + j] = sum.sqrt();
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    Some(l)
}

fn invert_small_spd(a: &[f64], m: usize) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    let trace_scale = (0..m).map(|i| a[i * m + i].abs()).sum::<f64>().max(1e-12) / (m as f64);
    let l = cholesky_small(a, m).unwrap_or_else(|| {
        let mut reg = a.to_vec();
        for shift in [1e-12, 1e-9, 1e-6, 1e-3, 1e-1] {
            for i in 0..m {
                reg[i * m + i] = a[i * m + i] + shift * trace_scale;
            }
            if let Some(fac) = cholesky_small(&reg, m) {
                return fac;
            }
        }
        let mut id = vec![0.0f64; m * m];
        for i in 0..m {
            id[i * m + i] = 1.0;
        }
        id
    });

    let mut inv = vec![0.0f64; m * m];
    for col in 0..m {
        let mut x = vec![0.0f64; m];
        x[col] = 1.0;
        for i in 0..m {
            let mut sum = x[i];
            for k in 0..i {
                sum -= l[i * m + k] * x[k];
            }
            x[i] = sum / l[i * m + i];
        }
        for i in (0..m).rev() {
            let mut sum = x[i];
            for k in (i + 1)..m {
                sum -= l[k * m + i] * x[k];
            }
            x[i] = sum / l[i * m + i];
        }
        for i in 0..m {
            inv[i * m + col] = x[i];
        }
    }
    inv
}

/// Solve the global NILSAS shadowing KKT system:
/// $\min_{a} \sum_{i=0}^{K-1} (\frac{1}{2} a_i^\top C_i a_i + d_i^\top a_i)$
/// subject to $a_{k} - R_{k+1} a_{k+1} = b_{k+1}$ ($k = 0 \dots K-2$),
/// using an exact $O(K M^3)$ block-tridiagonal SPD Schur-complement solver.
fn solve_nilsas_kkt_block_tridiag(
    c_mats: &[Vec<f64>],
    d_vecs: &[Vec<f64>],
    r_mats: &[Vec<f64>],
    b_vecs: &[Vec<f64>],
    m: usize,
) -> (Vec<Vec<f64>>, f64) {
    let k_seg = c_mats.len();
    if k_seg == 0 || m == 0 {
        return (vec![vec![0.0; m]; k_seg], 0.0);
    }
    let c_inv: Vec<Vec<f64>> = c_mats.iter().map(|c| invert_small_spd(c, m)).collect();
    if k_seg == 1 {
        let a0: Vec<f64> = mat_vec_sq(&c_inv[0], &d_vecs[0], m)
            .into_iter()
            .map(|v| -v)
            .collect();
        return (vec![a0], 0.0);
    }

    let n_if = k_seg - 1;
    let mut a_blks = Vec::with_capacity(n_if);
    let mut b_blks = Vec::with_capacity(n_if.saturating_sub(1));
    let mut f_vecs = Vec::with_capacity(n_if);

    for k in 0..n_if {
        let r_next = &r_mats[k + 1];
        let r_next_t = mat_transpose_sq(r_next, m);
        let r_cinv = mat_mul_sq(r_next, &c_inv[k + 1], m);
        let r_cinv_rt = mat_mul_sq(&r_cinv, &r_next_t, m);

        let mut a_k = vec![0.0f64; m * m];
        for idx in 0..(m * m) {
            a_k[idx] = c_inv[k][idx] + r_cinv_rt[idx];
        }
        a_blks.push(a_k);

        if k + 1 < n_if {
            let b_k: Vec<f64> = r_cinv.iter().map(|&v| -v).collect();
            b_blks.push(b_k);
        }

        let cinv_dk = mat_vec_sq(&c_inv[k], &d_vecs[k], m);
        let r_cinv_dnext = mat_vec_sq(&r_cinv, &d_vecs[k + 1], m);
        let mut f_k = vec![0.0f64; m];
        for j in 0..m {
            f_k[j] = -b_vecs[k + 1][j] - cinv_dk[j] + r_cinv_dnext[j];
        }
        f_vecs.push(f_k);
    }

    // Forward block Thomas sweep: D_k = A_k - B_{k-1}^T D_{k-1}^{-1} B_{k-1}.
    let mut d_inv_blks: Vec<Vec<f64>> = Vec::with_capacity(n_if);
    let mut g_vecs: Vec<Vec<f64>> = Vec::with_capacity(n_if);
    d_inv_blks.push(invert_small_spd(&a_blks[0], m));
    g_vecs.push(f_vecs[0].clone());

    for k in 1..n_if {
        let bt = mat_transpose_sq(&b_blks[k - 1], m);
        let bt_dinv = mat_mul_sq(&bt, &d_inv_blks[k - 1], m);
        let prod = mat_mul_sq(&bt_dinv, &b_blks[k - 1], m);
        let mut d_k = vec![0.0f64; m * m];
        for idx in 0..(m * m) {
            d_k[idx] = a_blks[k][idx] - prod[idx];
        }
        d_inv_blks.push(invert_small_spd(&d_k, m));

        let g_corr = mat_vec_sq(&bt_dinv, &g_vecs[k - 1], m);
        let mut g_k = vec![0.0f64; m];
        for j in 0..m {
            g_k[j] = f_vecs[k][j] - g_corr[j];
        }
        g_vecs.push(g_k);
    }

    // Backward block substitution for Lagrange multipliers mu_0 .. mu_{n_if - 1}.
    let mut mu = vec![vec![0.0f64; m]; n_if];
    mu[n_if - 1] = mat_vec_sq(&d_inv_blks[n_if - 1], &g_vecs[n_if - 1], m);
    for k in (0..(n_if - 1)).rev() {
        let b_mu = mat_vec_sq(&b_blks[k], &mu[k + 1], m);
        let mut rhs = vec![0.0f64; m];
        for j in 0..m {
            rhs[j] = g_vecs[k][j] - b_mu[j];
        }
        mu[k] = mat_vec_sq(&d_inv_blks[k], &rhs, m);
    }

    // Recover segment coefficients a_i = C_i^{-1} (R_i^T mu_{i-1} - mu_i - d_i).
    let mut a_vecs = Vec::with_capacity(k_seg);
    for i in 0..k_seg {
        let mut rhs = vec![0.0f64; m];
        if i > 0 {
            let rt = mat_transpose_sq(&r_mats[i], m);
            let rt_mu = mat_vec_sq(&rt, &mu[i - 1], m);
            for j in 0..m {
                rhs[j] += rt_mu[j];
            }
        }
        if i < n_if {
            for j in 0..m {
                rhs[j] -= mu[i][j];
            }
        }
        for j in 0..m {
            rhs[j] -= d_vecs[i][j];
        }
        a_vecs.push(mat_vec_sq(&c_inv[i], &rhs, m));
    }

    let mut max_cont_res = 0.0f64;
    for k in 0..n_if {
        let ra = mat_vec_sq(&r_mats[k + 1], &a_vecs[k + 1], m);
        let res = (0..m)
            .map(|j| (a_vecs[k][j] - ra[j] - b_vecs[k + 1][j]).powi(2))
            .sum::<f64>()
            .sqrt();
        max_cont_res = max_cont_res.max(res);
    }

    (a_vecs, max_cont_res)
}

fn estimate_leading_lyapunov_probe(
    model: &dyn NilsasStepOperator,
    cfg: NilsasConfig,
    ctx: &mut AmortizedSolveCtx<'_>,
    block_cache: &mut StepBlockCache,
) -> SimSolveResult<(f64, usize)> {
    let n = model.state_dim();
    let t_len = model.num_steps();
    let seg_len = cfg.segment_steps.clamp(1, t_len);
    let mut w = deterministic_orthonormal_seed(n, 1)
        .pop()
        .unwrap_or_else(|| vec![1.0; n]);
    let mut total_iters = 0usize;
    let mut next_w = vec![0.0f64; n];

    // Benettin warmup + measurement segments from the right end of the trajectory:
    // the first segment filters out strongly contracting dissipative PDE transients before
    // measuring asymptotic growth on up to 2 subsequent segments.
    let num_probe_segs = (t_len / seg_len).clamp(1, 3);
    let mut log_growth_sum = 0.0f64;
    let mut measured_steps = 0usize;

    for seg_idx in 0..num_probe_segs {
        let end = t_len - seg_idx * seg_len;
        let start = end.saturating_sub(seg_len);
        for step in (start..end).rev() {
            let pde = model.implicit_operator(step);
            let (zs, iters) = block_cache.solve_block(pde, &[w], ctx, cfg.enable_deflation)?;
            total_iters += iters;
            model.apply_explicit_jacobian_t(step, &zs[0], &mut next_w);
            w = next_w.clone();
        }
        let norm = w.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        if num_probe_segs == 1 || seg_idx >= 1 {
            log_growth_sum += norm.ln();
            measured_steps += end - start;
        }
        let inv = 1.0 / norm;
        for x in &mut w {
            *x *= inv;
        }
    }
    let lam_est = log_growth_sum / (measured_steps.max(1) as f64 * cfg.dt.max(1e-12));
    Ok((lam_est, total_iters))
}

/// Lyapunov-branched 4D control adjoint solver combining:
/// - **Finite-horizon IFT** ($T \lesssim \tau_\lambda$) when selected, and
/// - **Long-horizon NILSAS with single-cache block-$V_\theta$ amortized deflation** ($T \gg \tau_\lambda$),
///   propagating all $p = M_u + 1$ shadowing directions simultaneously through one shared
///   [`AmortizedDeflationCache`] and solving the global shadowing KKT system in $O(K M_u^3)$.
pub fn nilsas_block_deflated_adjoint(
    model: &dyn NilsasStepOperator,
    cfg: NilsasConfig,
    ctx: &mut AmortizedSolveCtx<'_>,
) -> SimSolveResult<NilsasAdjointResult> {
    let n = model.state_dim();
    let t_len = model.num_steps();
    let n_p = model.param_dim();
    if n == 0 || t_len == 0 || !(cfg.dt.is_finite() && cfg.dt > 0.0) {
        return Err(SimSolveError::InvalidInput(
            "nilsas_block_deflated_adjoint requires positive state_dim, num_steps, and dt"
                .to_owned(),
        ));
    }

    let builds_before = ctx.cache.builds;
    let hits_before = ctx.cache.hits;
    let mut block_cache = StepBlockCache::new();
    let mut total_pcg_iters = 0usize;

    let horizon = t_len as f64 * cfg.dt;
    let regime_used = match cfg.regime {
        LyapunovAdjointRegime::Auto => {
            let lam1 = match cfg.estimated_max_lyapunov {
                Some(v) => v,
                None => {
                    let (est, probe_iters) =
                        estimate_leading_lyapunov_probe(model, cfg, ctx, &mut block_cache)?;
                    total_pcg_iters += probe_iters;
                    est
                }
            };
            select_lyapunov_adjoint_regime(horizon, lam1, cfg.lyapunov_switch_threshold)
        }
        concrete => concrete,
    };

    if regime_used == LyapunovAdjointRegime::FiniteHorizonIft {
        let mut lam = vec![0.0f64; n];
        let mut next_lam = vec![0.0f64; n];
        let mut g_buf = vec![0.0f64; n];
        let mut param_grad = vec![0.0f64; n_p];
        let mut max_adjoint_norm = 0.0f64;
        for step in (0..t_len).rev() {
            let pde = model.implicit_operator(step);
            let (zs, iters) = block_cache.solve_block(pde, &[lam], ctx, cfg.enable_deflation)?;
            total_pcg_iters += iters;
            model.param_sensitivity_dot(step, &zs[0], true, &mut param_grad);
            model.apply_explicit_jacobian_t(step, &zs[0], &mut next_lam);
            model.objective_state_grad(step, &mut g_buf);
            for i in 0..n {
                next_lam[i] += g_buf[i];
            }
            let nrm = next_lam.iter().map(|v| v * v).sum::<f64>().sqrt();
            max_adjoint_norm = max_adjoint_norm.max(nrm);
            lam = next_lam.clone();
        }
        let inv_t = 1.0 / (t_len as f64);
        for g in &mut param_grad {
            *g *= inv_t;
        }
        return Ok(NilsasAdjointResult {
            regime_used,
            param_grad,
            lyapunov_exponents: Vec::new(),
            max_adjoint_norm,
            kkt_continuity_residual: 0.0,
            total_pcg_iters,
            cache_builds: ctx.cache.builds - builds_before,
            cache_hits: ctx.cache.hits - hits_before,
            num_segments: 1,
            block_width: 1,
        });
    }

    // Long-horizon NILSAS shadowing with block-V_theta amortized deflation across p = M + 1 columns.
    let m = cfg.num_unstable_modes.clamp(1, n);
    let seg_len = cfg.segment_steps.max(1);
    let k_seg = t_len.div_ceil(seg_len);

    let mut c_mats = vec![vec![0.0f64; m * m]; k_seg];
    let mut d_vecs = vec![vec![0.0f64; m]; k_seg];
    let mut r_mats = vec![vec![0.0f64; m * m]; k_seg];
    let mut b_vecs = vec![vec![0.0f64; m]; k_seg];
    let mut phi_stars = vec![vec![0.0f64; n_p]; k_seg];
    let mut psi_mats = vec![vec![0.0f64; m * n_p]; k_seg];
    let mut lyap_log_sum = vec![0.0f64; m];

    let mut v_star = vec![0.0f64; n];
    let mut w_cols = deterministic_orthonormal_seed(n, m);
    let mut g_buf = vec![0.0f64; n];
    let mut next_vec = vec![0.0f64; n];
    let mut max_adjoint_norm = 0.0f64;

    for seg in (0..k_seg).rev() {
        let start = seg * seg_len;
        let end = ((seg + 1) * seg_len).min(t_len);
        let mut c_seg = vec![0.0f64; m * m];
        let mut d_seg = vec![0.0f64; m];
        let mut phi_seg = vec![0.0f64; n_p];
        let mut psi_seg = vec![0.0f64; m * n_p];

        for step in (start..end).rev() {
            // Stack block RHS = [v_star, w_0, ..., w_{m-1}] (p = m + 1 columns).
            let mut rhs_block = Vec::with_capacity(m + 1);
            rhs_block.push(v_star);
            rhs_block.extend(w_cols);

            let pde = model.implicit_operator(step);
            let (z_block, iters) =
                block_cache.solve_block(pde, &rhs_block, ctx, cfg.enable_deflation)?;
            total_pcg_iters += iters;

            // Accumulate parameter sensitivities for inhomogeneous + M homogeneous columns.
            model.param_sensitivity_dot(step, &z_block[0], true, &mut phi_seg);
            for j in 0..m {
                model.param_sensitivity_dot(
                    step,
                    &z_block[1 + j],
                    false,
                    &mut psi_seg[j * n_p..(j + 1) * n_p],
                );
            }

            // Propagate adjoints backward across explicit Jacobian transpose F_{u,t}^T.
            model.apply_explicit_jacobian_t(step, &z_block[0], &mut next_vec);
            model.objective_state_grad(step, &mut g_buf);
            v_star = (0..n).map(|i| next_vec[i] + g_buf[i]).collect();

            w_cols = Vec::with_capacity(m);
            for j in 0..m {
                model.apply_explicit_jacobian_t(step, &z_block[1 + j], &mut next_vec);
                w_cols.push(next_vec.clone());
            }

            let vnrm = v_star.iter().map(|v| v * v).sum::<f64>().sqrt();
            max_adjoint_norm = max_adjoint_norm.max(vnrm);

            // Accumulate segment Gram C_i and projection d_i.
            for a in 0..m {
                d_seg[a] += w_cols[a]
                    .iter()
                    .zip(&v_star)
                    .map(|(&wa, &vs)| wa * vs)
                    .sum::<f64>();
                for b in a..m {
                    let dot: f64 = w_cols[a]
                        .iter()
                        .zip(&w_cols[b])
                        .map(|(&wa, &wb)| wa * wb)
                        .sum();
                    c_seg[a * m + b] += dot;
                    if a != b {
                        c_seg[b * m + a] += dot;
                    }
                }
            }
        }

        // Segment-boundary QR orthogonalization of W_i -> Q_i R_i and deflation of v_star.
        let r_seg = mgs_qr_columns(&mut w_cols);
        for j in 0..m {
            let rjj = r_seg[j * m + j].abs();
            if rjj > 1e-300 {
                lyap_log_sum[j] += rjj.ln();
            }
        }
        let mut b_seg = vec![0.0f64; m];
        for j in 0..m {
            let dot: f64 = w_cols[j].iter().zip(&v_star).map(|(&q, &v)| q * v).sum();
            b_seg[j] = dot;
            for (vi, &qi) in v_star.iter_mut().zip(&w_cols[j]) {
                *vi -= dot * qi;
            }
        }

        c_mats[seg] = c_seg;
        d_vecs[seg] = d_seg;
        r_mats[seg] = r_seg;
        b_vecs[seg] = b_seg;
        phi_stars[seg] = phi_seg;
        psi_mats[seg] = psi_seg;
    }

    // Solve global shadowing KKT system for optimal segment weights a_0 .. a_{K-1}.
    let (a_vecs, kkt_continuity_residual) =
        solve_nilsas_kkt_block_tridiag(&c_mats, &d_vecs, &r_mats, &b_vecs, m);

    let inv_t = 1.0 / (t_len as f64);
    let mut param_grad = vec![0.0f64; n_p];
    for seg in 0..k_seg {
        for k in 0..n_p {
            let mut acc = phi_stars[seg][k];
            for j in 0..m {
                acc += psi_mats[seg][j * n_p + k] * a_vecs[seg][j];
            }
            param_grad[k] += acc * inv_t;
        }
    }
    let lyapunov_exponents: Vec<f64> = lyap_log_sum
        .into_iter()
        .map(|s| s / horizon.max(1e-12))
        .collect();

    Ok(NilsasAdjointResult {
        regime_used,
        param_grad,
        lyapunov_exponents,
        max_adjoint_norm,
        kkt_continuity_residual,
        total_pcg_iters,
        cache_builds: ctx.cache.builds - builds_before,
        cache_hits: ctx.cache.hits - hits_before,
        num_segments: k_seg,
        block_width: m + 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{AmortizedDeflationCache, AxiomMask, ZeroModelAccelerator};
    use kerf_geom::dec::{CellComplex, CsrMatrix, HodgeStar};

    /// Coupled Lorenz-63 chaotic core (3 DOFs) + 2D high-contrast (Lambda=1e4) implicit thermal
    /// PDE field (n_pde DOFs), integrated with RK2 on Lorenz and implicit backward Euler on PDE.
    struct CoupledLorenzPdeModel {
        n_pde: usize,
        dt: f64,
        sigma: f64,
        rho: f64,
        beta: f64,
        mass_over_dt: Vec<f64>,
        drive_weights: Vec<f64>,
        pde: GenericLinearProblem,
        /// Recorded trajectory states `u_t = [x, y, z, field_0..field_{n_pde-1}]` (`len == T + 1`).
        states: Vec<Vec<f64>>,
    }

    impl CoupledLorenzPdeModel {
        fn lorenz_rhs(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
            [
                self.sigma * (y - x),
                x * (self.rho - z) - y,
                x * y - self.beta * z,
            ]
        }

        fn lorenz_jac(&self, x: f64, y: f64, z: f64) -> [[f64; 3]; 3] {
            [
                [-self.sigma, self.sigma, 0.0],
                [self.rho - z, -1.0, -x],
                [y, x, -self.beta],
            ]
        }

        fn build(nx: usize, ny: usize, steps: usize, dt: f64, rho: f64) -> Self {
            let c = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).expect("grid");
            let n_pde = c.n0;
            let mut hs = HodgeStar::unit(&c);
            for (ei, &[u, v]) in c.edge_nodes.iter().enumerate() {
                let ju = u as usize / nx;
                let jv = v as usize / nx;
                let stiff = (ju == ny / 3 || ju == (2 * ny) / 3)
                    && (jv == ju || (u as usize % nx) == (v as usize % nx));
                hs.star1[ei] = if stiff { 1.0e4 } else { 1.0 };
            }
            let mass_over_dt = vec![0.5; n_pde];
            let k_pde = c
                .assemble_laplacian_0(&hs.star1, Some(&mass_over_dt))
                .expect("K_pde");

            // Embed block-diag(I_3, K_pde) into one (3 + n_pde) square CSR operator.
            let n_tot = 3 + n_pde;
            let mut triplets = Vec::with_capacity(3 + k_pde.nnz());
            triplets.push((0, 0, 1.0));
            triplets.push((1, 1, 1.0));
            triplets.push((2, 2, 1.0));
            for r in 0..n_pde {
                for idx in k_pde.row_ptr[r]..k_pde.row_ptr[r + 1] {
                    triplets.push((3 + r, 3 + k_pde.col_idx[idx], k_pde.vals[idx]));
                }
            }
            let k_mat = CsrMatrix::from_triplets(n_tot, n_tot, &triplets).expect("K_tot");
            let mut node_pos = vec![[0.0f32, 0.0, 0.0]; 3];
            for p in &c.node_pos {
                node_pos.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            }
            let pde = GenericLinearProblem {
                k_mat,
                free_mask: vec![true; n_tot],
                node_pos,
                cochain_grade: 0,
                axiom_mask: AxiomMask::DIFFUSION,
            };

            let drive_weights: Vec<f64> = (0..n_pde)
                .map(|i| {
                    let gx = (i % nx) as f64 / (nx - 1) as f64;
                    let gy = (i / nx) as f64 / (ny - 1) as f64;
                    0.02 * (std::f64::consts::PI * gx).sin() * (std::f64::consts::PI * gy).sin()
                })
                .collect();

            let mut model = Self {
                n_pde,
                dt,
                sigma: 10.0,
                rho,
                beta: 8.0 / 3.0,
                mass_over_dt,
                drive_weights,
                pde,
                states: Vec::with_capacity(steps + 1),
            };

            // Warmup Lorenz onto the chaotic attractor (200 steps) so trajectory is statistically stationary.
            let mut lx = 1.0f64;
            let mut ly = 1.0f64;
            let mut lz = 20.0f64;
            for _ in 0..200 {
                let k1 = model.lorenz_rhs(lx, ly, lz);
                let mx = lx + 0.5 * dt * k1[0];
                let my = ly + 0.5 * dt * k1[1];
                let mz = lz + 0.5 * dt * k1[2];
                let k2 = model.lorenz_rhs(mx, my, mz);
                lx += dt * k2[0];
                ly += dt * k2[1];
                lz += dt * k2[2];
            }

            let mut cur = vec![0.0f64; n_tot];
            cur[0] = lx;
            cur[1] = ly;
            cur[2] = lz;
            model.states.push(cur);

            // Roll out `steps` coupled RK2-Lorenz + implicit high-contrast PDE steps.
            for _ in 0..steps {
                let prev = model.states.last().expect("prev");
                let (x, y, z) = (prev[0], prev[1], prev[2]);
                let k1 = model.lorenz_rhs(x, y, z);
                let mx = x + 0.5 * dt * k1[0];
                let my = y + 0.5 * dt * k1[1];
                let mz = z + 0.5 * dt * k1[2];
                let k2 = model.lorenz_rhs(mx, my, mz);
                let mut next = vec![0.0f64; n_tot];
                next[0] = x + dt * k2[0];
                next[1] = y + dt * k2[1];
                next[2] = z + dt * k2[2];
                // Explicit coupling RHS for PDE: M/dt * u_prev + drive_weights * z
                let mut rhs_pde = vec![0.0f64; n_pde];
                for i in 0..n_pde {
                    rhs_pde[i] = model.mass_over_dt[i] * prev[3 + i] + model.drive_weights[i] * z;
                }
                let mut u_next = vec![0.0f64; n_pde];
                let _ =
                    solve_csr_pcg_certified(&k_pde, &rhs_pde, &mut u_next, None, None, 1e-10, 400)
                        .expect("fwd pde");
                next[3..].copy_from_slice(&u_next);
                model.states.push(next);
            }

            model
        }

        fn build_pde_deflation_basis(
            &self,
            nx: usize,
            ny: usize,
        ) -> (DimensionlessOperatorSpec, DeflationBasis) {
            let spec = self.pde.to_dimensionless_spec().expect("spec");
            let n_tot = 3 + self.n_pde;
            let mut raw_cols = Vec::new();
            // Identity modes for the 3 Lorenz DOFs.
            for k in 0..3 {
                let mut e = vec![0.0; n_tot];
                e[k] = 1.0;
                raw_cols.push(e);
            }
            // Low-frequency smooth modes + high-contrast channel eigenmodes (mapped via D^{1/2}
            // from physical space into whitened coordinates of K_tilde).
            for ch_row in [ny / 3, (2 * ny) / 3] {
                let mut ch = vec![0.0; n_tot];
                for i in 0..nx {
                    let g = 3 + ch_row * nx + i;
                    ch[g] = spec.d_diag[g].sqrt();
                }
                raw_cols.push(ch);
            }
            for kx in 0..=3 {
                for ky in 0..=3 {
                    if kx == 0 && ky == 0 {
                        continue;
                    }
                    let mut col = vec![0.0; n_tot];
                    for idx in 0..self.n_pde {
                        let gx = (idx % nx) as f64 / (nx - 1) as f64;
                        let gy = (idx / nx) as f64 / (ny - 1) as f64;
                        let g = 3 + idx;
                        col[g] = spec.d_diag[g].sqrt()
                            * (std::f64::consts::PI * kx as f64 * gx).cos()
                            * (std::f64::consts::PI * ky as f64 * gy).cos();
                    }
                    raw_cols.push(col);
                }
            }
            let mut c_pde = vec![0.0; n_tot];
            for idx in 0..self.n_pde {
                let g = 3 + idx;
                c_pde[g] = spec.d_diag[g].sqrt();
            }
            let basis = DeflationBasis::from_raw_columns(&spec, &raw_cols, &[c_pde], 4, 2.0 / 3.0)
                .expect("basis");
            (spec, basis)
        }
    }

    impl NilsasStepOperator for CoupledLorenzPdeModel {
        fn state_dim(&self) -> usize {
            3 + self.n_pde
        }

        fn num_steps(&self) -> usize {
            self.states.len().saturating_sub(1)
        }

        fn param_dim(&self) -> usize {
            1
        }

        fn implicit_operator(&self, _step: usize) -> &GenericLinearProblem {
            &self.pde
        }

        fn apply_explicit_jacobian_t(&self, step: usize, z: &[f64], y_out: &mut [f64]) {
            let st = &self.states[step];
            let (x, y, z0) = (st[0], st[1], st[2]);
            let dt = self.dt;
            let k1 = self.lorenz_rhs(x, y, z0);
            let mx = x + 0.5 * dt * k1[0];
            let my = y + 0.5 * dt * k1[1];
            let mz = z0 + 0.5 * dt * k1[2];
            let j1 = self.lorenz_jac(x, y, z0);
            let j2 = self.lorenz_jac(mx, my, mz);

            // Exact RK2 Jacobian: DPhi_lor = I + dt * J2 * (I + 0.5 * dt * J1).
            let mut m_rk = [[0.0f64; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    let mut j2_j1 = 0.0;
                    for k in 0..3 {
                        j2_j1 += j2[r][k] * j1[k][c];
                    }
                    m_rk[r][c] =
                        (if r == c { 1.0 } else { 0.0 }) + dt * (j2[r][c] + 0.5 * dt * j2_j1);
                }
            }

            // Transpose apply on Lorenz block: y_lor = M_rk^T * z_lor + [0, 0, drive_weights^T z_pde].
            let mut drive_dot = 0.0;
            for i in 0..self.n_pde {
                drive_dot += self.drive_weights[i] * z[3 + i];
                y_out[3 + i] = self.mass_over_dt[i] * z[3 + i];
            }
            for c in 0..3 {
                y_out[c] = m_rk[0][c] * z[0] + m_rk[1][c] * z[1] + m_rk[2][c] * z[2];
            }
            y_out[2] += drive_dot;
        }

        fn objective_state_grad(&self, _step: usize, g_out: &mut [f64]) {
            // Ergodic objective J(u) = z + (1/n_pde) sum_i field_i (mean chaotic z + thermal field).
            g_out.fill(0.0);
            g_out[2] = 1.0;
            let inv_n = 1.0 / (self.n_pde as f64);
            for slot in &mut g_out[3..] {
                *slot = inv_n;
            }
        }

        fn param_sensitivity_dot(
            &self,
            step: usize,
            z: &[f64],
            _include_direct_obj: bool,
            out_grad: &mut [f64],
        ) {
            // Exact derivative of RK2 Lorenz step w.r.t. Rayleigh parameter rho:
            // df/drho = [0, x, 0]
            // d(Phi_lor)/drho = dt * (df/drho(m) + 0.5 * dt * J2 * df/drho(u))
            let st = &self.states[step];
            let (x, y, z0) = (st[0], st[1], st[2]);
            let dt = self.dt;
            let k1 = self.lorenz_rhs(x, y, z0);
            let mx = x + 0.5 * dt * k1[0];
            let my = y + 0.5 * dt * k1[1];
            let mz = z0 + 0.5 * dt * k1[2];
            let j2 = self.lorenz_jac(mx, my, mz);
            let dphi = [
                0.5 * dt * dt * j2[0][1] * x,
                dt * (mx + 0.5 * dt * j2[1][1] * x),
                0.5 * dt * dt * j2[2][1] * x,
            ];
            out_grad[0] += z[0] * dphi[0] + z[1] * dphi[1] + z[2] * dphi[2];
        }
    }

    #[test]
    fn nilsas_block_deflated_adjoint_cures_chaotic_explosion_matches_baseline_and_cuts_iters() {
        // Horizon T = 15.0 (dt = 0.015, 1000 steps) >> tau_lambda ~= 1.1 (e^{lambda_1 T} > 5e5!).
        let nx = 10usize;
        let ny = 10usize;
        let steps = 1000usize;
        let dt = 0.015f64;
        let model = CoupledLorenzPdeModel::build(nx, ny, steps, dt, 28.0);
        let (spec, basis) = model.build_pde_deflation_basis(nx, ny);

        // 1. Standard backward IFT explodes by orders of magnitude on this chaotic trajectory!
        let mut ift_cache = AmortizedDeflationCache::default();
        ift_cache.store(&spec, basis.clone());
        let mut ift_ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut ift_cache,
            v_null: &[],
            local_precond: None,
            tol: 1e-9,
            max_iters: 400,
        };
        let ift_res = nilsas_block_deflated_adjoint(
            &model,
            NilsasConfig {
                dt,
                regime: LyapunovAdjointRegime::FiniteHorizonIft,
                enable_deflation: true,
                ..NilsasConfig::default()
            },
            &mut ift_ctx,
        )
        .expect("ift");
        assert_eq!(ift_res.regime_used, LyapunovAdjointRegime::FiniteHorizonIft);
        assert!(
            ift_res.max_adjoint_norm > 1.0e4 || ift_res.param_grad[0].abs() > 1.0e3,
            "standard backward IFT must explode on T >> tau_lambda: norm={:.2e}, grad={:.2e}",
            ift_res.max_adjoint_norm,
            ift_res.param_grad[0]
        );

        // 2. Baseline NILSAS (un-deflated Jacobi PCG across all p = M + 1 = 3 columns).
        let mut base_cache = AmortizedDeflationCache::default();
        let mut base_ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut base_cache,
            v_null: &[],
            local_precond: None,
            tol: 1e-9,
            max_iters: 600,
        };
        let base_res = nilsas_block_deflated_adjoint(
            &model,
            NilsasConfig {
                num_unstable_modes: 2,
                segment_steps: 40,
                dt,
                regime: LyapunovAdjointRegime::LongHorizonNilsas,
                estimated_max_lyapunov: None,
                lyapunov_switch_threshold: 2.5,
                enable_deflation: false,
            },
            &mut base_ctx,
        )
        .expect("baseline nilsas");

        // 3. Block-V_theta amortized NILSAS with Auto Lyapunov regime selection!
        let mut def_cache = AmortizedDeflationCache::default();
        def_cache.store(&spec, basis);
        let mut def_ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut def_cache,
            v_null: &[],
            local_precond: None,
            tol: 1e-9,
            max_iters: 600,
        };
        let def_res = nilsas_block_deflated_adjoint(
            &model,
            NilsasConfig {
                num_unstable_modes: 2,
                segment_steps: 40,
                dt,
                regime: LyapunovAdjointRegime::Auto,
                estimated_max_lyapunov: None,
                lyapunov_switch_threshold: 2.5,
                enable_deflation: true,
            },
            &mut def_ctx,
        )
        .expect("block-deflated nilsas");

        // Auto regime must detect positive Lorenz Lyapunov exponent and pick LongHorizonNilsas.
        assert_eq!(
            def_res.regime_used,
            LyapunovAdjointRegime::LongHorizonNilsas
        );
        assert_eq!(def_res.block_width, 3);
        assert!(
            def_res.lyapunov_exponents[0] > 0.4,
            "expected positive leading Lyapunov exponent, got {:?}",
            def_res.lyapunov_exponents
        );
        assert!(
            def_res.kkt_continuity_residual < 1e-9,
            "KKT continuity residual too large: {}",
            def_res.kkt_continuity_residual
        );
        // Shadowing sensitivity stays bounded O(1) while standard backward IFT explodes.
        assert!(
            def_res.param_grad[0].is_finite()
                && def_res.param_grad[0].abs() < 25.0
                && def_res.param_grad[0].abs() > 0.05,
            "shadowing sensitivity out of physical O(1) range: {}",
            def_res.param_grad[0]
        );
        assert!(
            def_res.max_adjoint_norm * 100.0 < ift_res.max_adjoint_norm,
            "NILSAS adjoint norm ({:.2e}) must stay orders of magnitude below exploded IFT ({:.2e})",
            def_res.max_adjoint_norm,
            ift_res.max_adjoint_norm
        );
        // Block-deflated NILSAS matches baseline un-deflated NILSAS to tight tolerance!
        let rel_diff = (def_res.param_grad[0] - base_res.param_grad[0]).abs()
            / base_res.param_grad[0].abs().max(1.0);
        assert!(
            rel_diff < 1e-5,
            "block-deflated NILSAS sensitivity mismatch vs baseline: def={} base={} rel={rel_diff}",
            def_res.param_grad[0],
            base_res.param_grad[0]
        );
        // Single-cache amortization across all T * (M + 1) solves + >= 2x PCG iteration reduction!
        assert_eq!(def_res.cache_builds, 0);
        assert!(def_res.cache_hits >= steps * 3);
        let iter_speedup =
            (base_res.total_pcg_iters as f64) / (def_res.total_pcg_iters.max(1) as f64);
        assert!(
            iter_speedup >= 2.0,
            "expected >= 2x PCG iteration reduction via block-V_theta deflation, got {iter_speedup:.2}x (def={} vs base={})",
            def_res.total_pcg_iters,
            base_res.total_pcg_iters
        );

        // Also exercise standalone solve_block_spd_amortized on p = 3 RHS columns.
        let rhs_block = vec![
            vec![1.0; model.state_dim()],
            (0..model.state_dim()).map(|i| (i % 5) as f64).collect(),
            (0..model.state_dim())
                .map(|i| -0.5 + 0.1 * (i % 7) as f64)
                .collect(),
        ];
        let (sols_def, it_blk_def) =
            solve_block_spd_amortized(&model.pde, &rhs_block, &mut def_ctx, true).expect("blk def");
        let (sols_base, it_blk_base) =
            solve_block_spd_amortized(&model.pde, &rhs_block, &mut base_ctx, false)
                .expect("blk base");
        assert_eq!(sols_def.len(), 3);
        assert!(it_blk_def < it_blk_base);
        for (a, b) in sols_def.iter().zip(&sols_base) {
            let diff = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt();
            let norm = b.iter().map(|y| y * y).sum::<f64>().sqrt().max(1.0);
            assert!(diff / norm < 1e-7, "block solve mismatch: {}", diff / norm);
        }
    }

    #[test]
    fn lyapunov_regime_selector_branches_cleanly_across_horizon_scales() {
        assert_eq!(
            select_lyapunov_adjoint_regime(0.5, 0.9, 2.5),
            LyapunovAdjointRegime::FiniteHorizonIft
        );
        assert_eq!(
            select_lyapunov_adjoint_regime(10.0, 0.0, 2.5),
            LyapunovAdjointRegime::FiniteHorizonIft
        );
        assert_eq!(
            select_lyapunov_adjoint_regime(10.0, -0.5, 2.5),
            LyapunovAdjointRegime::FiniteHorizonIft
        );
        assert_eq!(
            select_lyapunov_adjoint_regime(12.0, 0.9, 2.5),
            LyapunovAdjointRegime::LongHorizonNilsas
        );
    }
}
