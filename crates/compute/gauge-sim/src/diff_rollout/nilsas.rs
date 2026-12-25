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
    BnnDeflatedOperator, DeflationBasis, DimensionlessOperatorSpec, SimSolveError, SimSolveResult,
};
use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};

/// Adjoint sensitivity regime selected from the trajectory horizon $T$ vs Lyapunov time
/// $\tau_\lambda = 1 / \lambda_1$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub enum LyapunovAdjointRegime {
    /// Automatically choose finite-horizon IFT when $\lambda_1 T \le \tau_{\text{switch}}$ and
    /// NILSAS shadowing when $\lambda_1 T > \tau_{\text{switch}}$.
    #[default]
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

/// Deterministic content key `(topology_hash, material_hash, n_dof, free_mask_hash)` preventing
/// stale basis aliasing under in-place operator mutation or stack-address reuse.
fn operator_content_key(pde: &GenericLinearProblem) -> (u64, u64, usize, u64) {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mix = |h: &mut u64, v: u64| {
        *h = (*h ^ v).wrapping_mul(PRIME);
    };
    let (mut topo, mut mat, mut mask) = (OFFSET, OFFSET, OFFSET);
    mix(&mut topo, pde.k_mat.n_rows as u64);
    mix(&mut topo, pde.k_mat.n_cols as u64);
    for &rp in &pde.k_mat.row_ptr {
        mix(&mut topo, rp as u64);
    }
    for &ci in &pde.k_mat.col_idx {
        mix(&mut topo, ci as u64);
    }
    mix(&mut mat, u64::from(pde.cochain_grade));
    mix(&mut mat, u64::from(pde.axiom_mask.0));
    for &v in &pde.k_mat.vals {
        mix(&mut mat, v.to_bits());
    }
    for &f in &pde.free_mask {
        mix(&mut mask, u64::from(f));
    }
    (topo, mat, pde.k_mat.n_rows, mask)
}

/// Scale-invariant 2-pass MGS QR orthonormalization with graceful rank-deflation on collinear/zero
/// columns (normalizes each column first so columns are dropped purely by angle `sin(theta) <= rel_drop`).
fn block_qr_deflate(mut cols: Vec<Vec<f64>>, rel_drop: f64) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    for v in &mut cols {
        let init_nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(init_nrm.is_finite() && init_nrm > 1e-30) {
            continue;
        }
        let inv0 = 1.0 / init_nrm;
        for x in v.iter_mut() {
            *x *= inv0;
        }
        for _ in 0..2 {
            for q in &out {
                let dot: f64 = q.iter().zip(v.iter()).map(|(&a, &b)| a * b).sum();
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= dot * qi;
                }
            }
        }
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm.is_finite() && nrm > rel_drop {
            let inv = 1.0 / nrm;
            for x in v.iter_mut() {
                *x *= inv;
            }
            out.push(std::mem::take(v));
        }
    }
    out
}

/// Shared single-pass CSR SpMM $Q = K P$ across all `r = p_cols.len()` block columns masked by `free`.
fn csr_spmm_masked(
    k: &gauge_geom::dec::CsrMatrix,
    free: &[bool],
    p_cols: &[Vec<f64>],
    q_cols: &mut Vec<Vec<f64>>,
) {
    let (n, r) = (k.n_rows, p_cols.len());
    q_cols.resize_with(r, || vec![0.0f64; n]);
    q_cols.truncate(r);
    for col in q_cols.iter_mut() {
        col.fill(0.0);
    }
    for row in 0..n {
        if !free[row] {
            continue;
        }
        for idx in k.row_ptr[row]..k.row_ptr[row + 1] {
            let c = k.col_idx[idx];
            if free[c] {
                let val = k.vals[idx];
                for b in 0..r {
                    q_cols[b][row] += val * p_cols[b][c];
                }
            }
        }
    }
}

/// True Block-PCG solver (O'Leary 1980 / BPCG-rQ) with single-pass shared SpMM `K * P`,
/// Cholesky Ritz-Galerkin block step, and graceful rank-deflation on converged/collinear columns.
fn solve_csr_block_pcg(
    k: &gauge_geom::dec::CsrMatrix,
    free: &[bool],
    rhs_cols: &[Vec<f64>],
    precond: Option<&dyn crate::accel::SpdOperator>,
    tol: f64,
    max_iters: usize,
) -> SimSolveResult<(Vec<Vec<f64>>, usize)> {
    let (n, p) = (k.n_rows, rhs_cols.len());
    let mut sols = vec![vec![0.0f64; n]; p];
    let mut rem: Vec<Vec<f64>> = rhs_cols
        .iter()
        .map(|b| (0..n).map(|i| if free[i] { b[i] } else { 0.0 }).collect())
        .collect();
    let b_norms: Vec<f64> = rem
        .iter()
        .map(|r| r.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    let tols: Vec<f64> = b_norms.iter().map(|&bn| tol * bn).collect();
    let mut active: Vec<usize> = (0..p).filter(|&j| b_norms[j] > 1e-18).collect();
    if active.is_empty() {
        return Ok((sols, 0));
    }
    let diag = k.diagonal();
    let inv_diag: Vec<f64> = (0..n)
        .map(|i| {
            if free[i] && diag[i] > 1e-18 {
                1.0 / diag[i]
            } else {
                0.0
            }
        })
        .collect();
    let apply_m = |r_vec: &[f64]| -> Vec<f64> {
        let mut z = vec![0.0f64; n];
        if let Some(op) = precond
            && op.apply_spd(r_vec, &mut z).is_ok()
            && z.iter().all(|v| v.is_finite())
        {
            for i in 0..n {
                if !free[i] {
                    z[i] = 0.0;
                }
            }
            if r_vec.iter().zip(&z).map(|(&a, &b)| a * b).sum::<f64>() > 0.0 {
                return z;
            }
        }
        for i in 0..n {
            z[i] = r_vec[i] * inv_diag[i];
        }
        z
    };

    let mut p_cols = block_qr_deflate(active.iter().map(|&j| apply_m(&rem[j])).collect(), 1e-12);
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(p);
    let mut sweeps = 0usize;
    while sweeps < max_iters && !active.is_empty() && !p_cols.is_empty() {
        let r = p_cols.len();
        csr_spmm_masked(k, free, &p_cols, &mut q_cols);
        sweeps += 1;
        let mut gram = vec![0.0f64; r * r];
        for a in 0..r {
            for b in a..r {
                let d: f64 = p_cols[a].iter().zip(&q_cols[b]).map(|(&u, &v)| u * v).sum();
                (gram[a * r + b], gram[b * r + a]) = (d, d);
            }
        }
        let Some(g_inv) = cholesky_small(&gram, r).map(|_| invert_small_spd(&gram, r)) else {
            p_cols = block_qr_deflate(active.iter().map(|&j| apply_m(&rem[j])).collect(), 1e-12);
            continue;
        };
        for &j in &active {
            let ptr: Vec<f64> = (0..r)
                .map(|a| p_cols[a].iter().zip(&rem[j]).map(|(&u, &v)| u * v).sum())
                .collect();
            for (c, &ac) in mat_vec_sq(&g_inv, &ptr, r).iter().enumerate() {
                for i in 0..n {
                    sols[j][i] += ac * p_cols[c][i];
                    rem[j][i] -= ac * q_cols[c][i];
                }
            }
        }
        active.retain(|&j| rem[j].iter().map(|v| v * v).sum::<f64>().sqrt() > tols[j]);
        if active.is_empty() {
            break;
        }
        let mut p_next = Vec::with_capacity(active.len());
        for &j in &active {
            let mut pn = apply_m(&rem[j]);
            let qtz: Vec<f64> = (0..r)
                .map(|a| q_cols[a].iter().zip(&pn).map(|(&u, &v)| u * v).sum())
                .collect();
            for (c, &bc) in mat_vec_sq(&g_inv, &qtz, r).iter().enumerate() {
                for i in 0..n {
                    pn[i] -= bc * p_cols[c][i];
                }
            }
            p_next.push(pn);
        }
        p_cols = block_qr_deflate(p_next, 1e-12);
    }
    if precond.is_some() {
        let mut kx_cols: Vec<Vec<f64>> = Vec::with_capacity(p);
        csr_spmm_masked(k, free, &sols, &mut kx_cols);
        let mut failed_idx: Vec<usize> = Vec::new();
        for j in 0..p {
            if b_norms[j] <= 1e-18 {
                continue;
            }
            let all_fin = sols[j].iter().all(|v| v.is_finite());
            let true_r = if all_fin {
                (0..n)
                    .filter(|&i| free[i])
                    .map(|i| {
                        let d = rhs_cols[j][i] - kx_cols[j][i];
                        d * d
                    })
                    .sum::<f64>()
                    .sqrt()
            } else {
                f64::INFINITY
            };
            let drift_tol = (10.0 * tol).max(1e-7) * b_norms[j];
            if !true_r.is_finite() || true_r > tols[j].max(drift_tol) {
                failed_idx.push(j);
            }
        }
        if !failed_idx.is_empty() {
            let sub_rhs: Vec<Vec<f64>> = failed_idx.iter().map(|&j| rhs_cols[j].clone()).collect();
            let (fb_sols, fb_sweeps) =
                solve_csr_block_pcg(k, free, &sub_rhs, None, tol, max_iters)?;
            for (k_i, &orig_j) in failed_idx.iter().enumerate() {
                sols[orig_j] = fb_sols[k_i].clone();
            }
            sweeps += fb_sweeps;
        }
    }
    Ok((sols, sweeps))
}

/// Cached whitened spec & basis reused across consecutive steps sharing the exact same operator content.
struct StepBlockCache {
    last_key: Option<(u64, u64, usize, u64)>,
    spec: Option<DimensionlessOperatorSpec>,
    basis: Option<DeflationBasis>,
}

impl StepBlockCache {
    fn new() -> Self {
        Self {
            last_key: None,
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
        let (n, p) = (pde.k_mat.n_rows, rhs_cols.len());
        if p == 0 {
            return Ok((Vec::new(), 0));
        }
        if enable_deflation {
            let key = operator_content_key(pde);
            if self.last_key != Some(key) || self.spec.is_none() {
                let spec = pde.to_dimensionless_spec()?;
                let basis = ctx
                    .cache
                    .get_or_build(&spec, ctx.accel, ctx.v_null)
                    .cloned();
                (self.last_key, self.spec, self.basis) = (Some(key), Some(spec), basis);
            } else {
                ctx.cache.hits += p;
            }
        }
        let bnn_opt = if enable_deflation
            && let (Some(spec), Some(basis)) = (self.spec.as_ref(), self.basis.as_ref())
        {
            Some(BnnDeflatedOperator::new(
                spec,
                basis,
                ctx.local_precond,
                true,
            ))
        } else {
            None
        };
        let precond = bnn_opt.as_ref().map_or(ctx.local_precond, |b| {
            Some(b as &dyn crate::accel::SpdOperator)
        });
        if p == 1 {
            let mut x = vec![0.0f64; n];
            let (iters, _, _) = crate::accel::solve_csr_pcg_certified_adelic_guarded(
                &pde.k_mat,
                &rhs_cols[0],
                &mut x,
                precond,
                ctx.local_precond,
                Some(&pde.free_mask),
                (ctx.tol, ctx.max_iters),
            )?;
            return Ok((vec![x], iters));
        }
        solve_csr_block_pcg(
            &pde.k_mat,
            &pde.free_mask,
            rhs_cols,
            precond,
            ctx.tol,
            ctx.max_iters,
        )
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
    let mut state: u64 = 0x243f_6a88_85a3_08d3 ^ ((n as u64) << 16) ^ (m as u64);
    let mut cols: Vec<Vec<f64>> = (0..m)
        .map(|col_idx| {
            (0..n)
                .map(|i| {
                    state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(
                        1_442_695_040_888_963_407 ^ (i as u64) ^ ((col_idx as u64) << 32),
                    );
                    2.0 * (((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))) - 1.0
                })
                .collect()
        })
        .collect();
    let _ = mgs_qr_columns(&mut cols);
    cols
}

fn mgs_qr_columns(cols: &mut [Vec<f64>]) -> Vec<f64> {
    let m = cols.len();
    if m == 0 {
        return Vec::new();
    }
    let (n, mut r_mat) = (cols[0].len(), vec![0.0f64; m * m]);
    for j in 0..m {
        for _ in 0..2 {
            for i in 0..j {
                let dot: f64 = cols[i].iter().zip(&cols[j]).map(|(&a, &b)| a * b).sum();
                r_mat[i * m + j] += dot;
                for k in 0..n {
                    cols[j][k] -= dot * cols[i][k];
                }
            }
        }
        let nrm = cols[j].iter().map(|v| v * v).sum::<f64>().sqrt();
        if nrm.is_finite() && nrm > 1e-15 {
            r_mat[j * m + j] = nrm;
            for x in &mut cols[j] {
                *x /= nrm;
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
    (0..m * m)
        .map(|idx| {
            let (i, j) = (idx / m, idx % m);
            (0..m).map(|k| a[i * m + k] * b[k * m + j]).sum()
        })
        .collect()
}

fn mat_transpose_sq(a: &[f64], m: usize) -> Vec<f64> {
    (0..m * m).map(|idx| a[(idx % m) * m + (idx / m)]).collect()
}

fn mat_vec_sq(a: &[f64], x: &[f64], m: usize) -> Vec<f64> {
    (0..m)
        .map(|i| (0..m).map(|j| a[i * m + j] * x[j]).sum())
        .collect()
}

fn cholesky_small(a: &[f64], m: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let sum = a[i * m + j] - (0..j).map(|k| l[i * m + k] * l[j * m + k]).sum::<f64>();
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
        (0..m * m)
            .map(|idx| if idx / m == idx % m { 1.0 } else { 0.0 })
            .collect()
    });
    let mut inv = vec![0.0f64; m * m];
    for col in 0..m {
        let mut x = vec![0.0f64; m];
        x[col] = 1.0;
        for i in 0..m {
            x[i] = (x[i] - (0..i).map(|k| l[i * m + k] * x[k]).sum::<f64>()) / l[i * m + i];
        }
        for i in (0..m).rev() {
            x[i] = (x[i] - ((i + 1)..m).map(|k| l[k * m + i] * x[k]).sum::<f64>()) / l[i * m + i];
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
    let mut a_blks: Vec<Vec<f64>> = Vec::with_capacity(n_if);
    let mut b_blks: Vec<Vec<f64>> = Vec::with_capacity(n_if.saturating_sub(1));
    let mut f_vecs: Vec<Vec<f64>> = Vec::with_capacity(n_if);
    for k in 0..n_if {
        let r_next = &r_mats[k + 1];
        let r_cinv = mat_mul_sq(r_next, &c_inv[k + 1], m);
        let r_cinv_rt = mat_mul_sq(&r_cinv, &mat_transpose_sq(r_next, m), m);
        a_blks.push(
            c_inv[k]
                .iter()
                .zip(&r_cinv_rt)
                .map(|(&a, &b)| a + b)
                .collect(),
        );
        if k + 1 < n_if {
            b_blks.push(r_cinv.iter().map(|&v| -v).collect());
        }
        let cinv_dk = mat_vec_sq(&c_inv[k], &d_vecs[k], m);
        let r_cinv_dnext = mat_vec_sq(&r_cinv, &d_vecs[k + 1], m);
        f_vecs.push(
            (0..m)
                .map(|j| -b_vecs[k + 1][j] - cinv_dk[j] + r_cinv_dnext[j])
                .collect(),
        );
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
        let d_k: Vec<f64> = a_blks[k].iter().zip(&prod).map(|(&a, &b)| a - b).collect();
        d_inv_blks.push(invert_small_spd(&d_k, m));
        let g_corr = mat_vec_sq(&bt_dinv, &g_vecs[k - 1], m);
        g_vecs.push(
            f_vecs[k]
                .iter()
                .zip(&g_corr)
                .map(|(&a, &b)| a - b)
                .collect(),
        );
    }

    // Backward block substitution for Lagrange multipliers mu_0 .. mu_{n_if - 1}.
    let mut mu = vec![vec![0.0f64; m]; n_if];
    mu[n_if - 1] = mat_vec_sq(&d_inv_blks[n_if - 1], &g_vecs[n_if - 1], m);
    for k in (0..(n_if - 1)).rev() {
        let b_mu = mat_vec_sq(&b_blks[k], &mu[k + 1], m);
        let rhs: Vec<f64> = g_vecs[k].iter().zip(&b_mu).map(|(&a, &b)| a - b).collect();
        mu[k] = mat_vec_sq(&d_inv_blks[k], &rhs, m);
    }

    // Recover segment coefficients a_i = C_i^{-1} (R_i^T mu_{i-1} - mu_i - d_i).
    let mut a_vecs = Vec::with_capacity(k_seg);
    for i in 0..k_seg {
        let mut rhs: Vec<f64> = d_vecs[i].iter().map(|&v| -v).collect();
        if i > 0 {
            let rt_mu = mat_vec_sq(&mat_transpose_sq(&r_mats[i], m), &mu[i - 1], m);
            for (r, &v) in rhs.iter_mut().zip(&rt_mu) {
                *r += v;
            }
        }
        if i < n_if {
            for (r, &v) in rhs.iter_mut().zip(&mu[i]) {
                *r -= v;
            }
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
    let (n, t_len) = (model.state_dim(), model.num_steps());
    let seg_len = cfg.segment_steps.clamp(1, t_len);
    let mut w = deterministic_orthonormal_seed(n, 1)
        .pop()
        .unwrap_or_else(|| vec![1.0; n]);
    let (mut total_iters, mut next_w) = (0usize, vec![0.0f64; n]);
    let num_probe_segs = (t_len / seg_len).clamp(1, 3);
    let (mut log_growth_sum, mut measured_steps) = (0.0f64, 0usize);

    for seg_idx in 0..num_probe_segs {
        let end = t_len - seg_idx * seg_len;
        let start = end.saturating_sub(seg_len);
        for step in (start..end).rev() {
            let (zs, iters) = block_cache.solve_block(
                model.implicit_operator(step),
                &[w],
                ctx,
                cfg.enable_deflation,
            )?;
            total_iters += iters;
            model.apply_explicit_jacobian_t(step, &zs[0], &mut next_w);
            w = next_w.clone();
        }
        let norm = w.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        if num_probe_segs == 1 || seg_idx >= 1 {
            log_growth_sum += norm.ln();
            measured_steps += end - start;
        }
        for x in &mut w {
            *x /= norm;
        }
    }
    Ok((
        log_growth_sum / (measured_steps.max(1) as f64 * cfg.dt.max(1e-12)),
        total_iters,
    ))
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
    let (n, t_len, n_p) = (model.state_dim(), model.num_steps(), model.param_dim());
    if n == 0 || t_len == 0 || !(cfg.dt.is_finite() && cfg.dt > 0.0) {
        return Err(SimSolveError::InvalidInput(
            "nilsas_block_deflated_adjoint requires positive state_dim, num_steps, and dt"
                .to_owned(),
        ));
    }
    let (builds_before, hits_before) = (ctx.cache.builds, ctx.cache.hits);
    let (mut block_cache, mut total_pcg_iters) = (StepBlockCache::new(), 0usize);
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
        let (mut lam, mut next_lam, mut g_buf) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut param_grad, mut max_adjoint_norm) = (vec![0.0; n_p], 0.0f64);
        for step in (0..t_len).rev() {
            let pde = model.implicit_operator(step);
            let (zs, iters) = block_cache.solve_block(pde, &[lam], ctx, cfg.enable_deflation)?;
            total_pcg_iters += iters;
            model.param_sensitivity_dot(step, &zs[0], true, &mut param_grad);
            model.apply_explicit_jacobian_t(step, &zs[0], &mut next_lam);
            model.objective_state_grad(step, &mut g_buf);
            for (nl, &gb) in next_lam.iter_mut().zip(&g_buf) {
                *nl += gb;
            }
            max_adjoint_norm =
                max_adjoint_norm.max(next_lam.iter().map(|v| v * v).sum::<f64>().sqrt());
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
    let (m, seg_len) = (cfg.num_unstable_modes.clamp(1, n), cfg.segment_steps.max(1));
    let k_seg = t_len.div_ceil(seg_len);
    let (mut c_mats, mut d_vecs, mut r_mats, mut b_vecs) = (
        vec![vec![0.0; m * m]; k_seg],
        vec![vec![0.0; m]; k_seg],
        vec![vec![0.0; m * m]; k_seg],
        vec![vec![0.0; m]; k_seg],
    );
    let (mut phi_stars, mut psi_mats, mut lyap_log_sum) = (
        vec![vec![0.0; n_p]; k_seg],
        vec![vec![0.0; m * n_p]; k_seg],
        vec![0.0; m],
    );
    let (mut v_star, mut w_cols) = (vec![0.0; n], deterministic_orthonormal_seed(n, m));
    let (mut g_buf, mut next_vec, mut max_adjoint_norm) = (vec![0.0; n], vec![0.0; n], 0.0f64);

    for seg in (0..k_seg).rev() {
        let (start, end) = (seg * seg_len, ((seg + 1) * seg_len).min(t_len));
        let (mut c_seg, mut d_seg, mut phi_seg, mut psi_seg) = (
            vec![0.0; m * m],
            vec![0.0; m],
            vec![0.0; n_p],
            vec![0.0; m * n_p],
        );

        for step in (start..end).rev() {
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
    use crate::accel::{
        solve_csr_pcg_certified, AmortizedDeflationCache, AxiomMask, ZeroModelAccelerator,
    };
    use gauge_geom::dec::{CellComplex, CsrMatrix, HodgeStar};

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

    #[test]
    fn step_block_cache_content_key_prevents_stale_aliasing_on_inplace_mutation() {
        let c = CellComplex::from_grid_2d(6, 6, 1.0, 1.0).expect("grid");
        let n = c.n0;
        let hs = HodgeStar::unit(&c);
        let k1 = c
            .assemble_laplacian_0(&hs.star1, Some(&vec![1.0; n]))
            .expect("K1");
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let mut pde = GenericLinearProblem {
            k_mat: k1,
            free_mask: vec![true; n],
            node_pos: pos,
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };
        let mut def_cache = AmortizedDeflationCache::default();
        let v_null = vec![vec![1.0; n]];
        let mut ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut def_cache,
            v_null: &v_null,
            local_precond: None,
            tol: 1e-11,
            max_iters: 400,
        };
        let mut step_cache = StepBlockCache::new();
        let rhs = vec![
            (0..n).map(|i| 1.0 + 0.1 * (i as f64)).collect::<Vec<_>>(),
            (0..n).map(|i| ((i % 4) as f64) - 1.5).collect::<Vec<_>>(),
        ];
        let key_before = operator_content_key(&pde);
        let (sol1, _) = step_cache
            .solve_block(&pde, &rhs, &mut ctx, true)
            .expect("s1");
        assert_eq!(step_cache.last_key, Some(key_before));

        // Mutate k_mat and free_mask IN-PLACE at the exact same address!
        for v in &mut pde.k_mat.vals {
            *v *= 3.5;
        }
        pde.free_mask[0] = false;
        let key_after = operator_content_key(&pde);
        assert_ne!(
            key_before, key_after,
            "in-place mutation must change content key"
        );

        let (sol2, _) = step_cache
            .solve_block(&pde, &rhs, &mut ctx, true)
            .expect("s2");
        assert_eq!(step_cache.last_key, Some(key_after));
        assert_eq!(sol2[0][0], 0.0, "pinned DOF 0 must stay 0");
        assert!(
            (sol2[0][5] - sol1[0][5]).abs() > 1e-3,
            "mutated operator must not reuse stale solution"
        );
        // Verify K_mutated * sol2 == rhs on free DOFs.
        for (x, b) in sol2.iter().zip(&rhs) {
            let mut kx = vec![0.0; n];
            pde.k_mat.apply(x, &mut kx).expect("apply");
            let mut err2 = 0.0;
            for i in 0..n {
                if pde.free_mask[i] {
                    err2 += (kx[i] - b[i]).powi(2);
                }
            }
            assert!(
                err2.sqrt() < 1e-9,
                "mutated block residual too high: {}",
                err2.sqrt()
            );
        }
    }

    #[test]
    fn block_pcg_matches_scalar_pcg_beats_spmm_sweeps_and_handles_collinear_rank_deflation() {
        let model = CoupledLorenzPdeModel::build(8, 8, 10, 0.015, 28.0);
        let n = model.state_dim();
        let (spec, basis) = model.build_pde_deflation_basis(8, 8);
        let bnn = BnnDeflatedOperator::new(&spec, &basis, None, true);

        // 4 RHS columns: 2 independent, 1 exact linear combination (collinear), 1 zero column!
        let b0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
        let b1: Vec<f64> = (0..n).map(|i| (i as f64 * 0.19).cos()).collect();
        let b2: Vec<f64> = b0
            .iter()
            .zip(&b1)
            .map(|(x, y)| 2.5 * x - 1.25 * y)
            .collect();
        let b3 = vec![0.0; n];
        let rhs_block = vec![b0, b1, b2, b3];

        let (sols_blk, blk_sweeps) = solve_csr_block_pcg(
            &model.pde.k_mat,
            &model.pde.free_mask,
            &rhs_block,
            Some(&bnn),
            1e-11,
            400,
        )
        .expect("block pcg");

        // Compare against sequential scalar PCG on all 4 columns.
        let mut scalar_sweeps = 0usize;
        for (j, b) in rhs_block.iter().enumerate() {
            let mut x_scalar = vec![0.0; n];
            let (it, _, _) = solve_csr_pcg_certified(
                &model.pde.k_mat,
                b,
                &mut x_scalar,
                Some(&bnn),
                Some(&model.pde.free_mask),
                1e-11,
                400,
            )
            .expect("scalar pcg");
            scalar_sweeps += it;
            let diff = sols_blk[j]
                .iter()
                .zip(&x_scalar)
                .map(|(a, c)| (a - c).powi(2))
                .sum::<f64>()
                .sqrt();
            let norm = x_scalar.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
            assert!(
                diff / norm < 1e-9,
                "Block-PCG col {j} mismatch vs scalar PCG: rel={:.3e}",
                diff / norm
            );
        }
        assert!(
            blk_sweeps < scalar_sweeps,
            "Block-PCG ({blk_sweeps} sweeps) must use fewer SpMM sweeps than scalar PCG ({scalar_sweeps})"
        );
    }
}
