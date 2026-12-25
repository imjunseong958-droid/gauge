//! Track 3C (`#892`, Finite-Horizon $T \lesssim \tau_\lambda$):
//! - Piecewise-smooth hybrid contact impact **Saltation matrix** forward & adjoint operators
//!   ($S = D_x R + \frac{(f^+ - D_x R f^-) n^\top}{n^\top f^-}$, reducing to
//!   $S = I + \frac{(\dot{x}^+ - \dot{x}^-) n^\top}{n^\top \dot{x}^-}$ for continuous switches).
//! - Finite-horizon checkpoint IFT adjoint rollout reusing the forward $V_\theta + V_{\partial\mathcal{A}}$
//!   contact-augmented deflation cache across all backward solves (`0` backward rebuilds).
//!
//! Note on formal verification: Lean 4 is not installed in this environment; hybrid Saltation
//! sensitivity transfer and amortized IFT equivalence are numerically verified against central
//! finite differences and remain unverified by a proof assistant.

use std::collections::HashMap;

use gauge_geom::dec::CsrMatrix;

use crate::accel::{
    assemble_active_contact_csr, solve_csr_pcg_certified, BnnDeflatedOperator,
    ContactPatchAugmentSpec, DeflationBasis, DimensionlessOperatorSpec, SimSolveError,
    SimSolveResult,
};
use crate::port_hamiltonian::{AmortizedSolveCtx, GenericLinearProblem};

/// Piecewise-smooth hybrid switching or rigid-body impact event at a guard surface $h(x^-) = 0$.
///
/// The first-order sensitivity (Saltation matrix) across the event is:
/// $$S = D_x R + \frac{\big(f^+(x^+) - D_x R \, f^-(x^-)\big) n^\top}{n^\top f^-(x^-)},$$
/// where $n = \nabla_x h(x^-)$, $f^- = \dot{x}^-$, $f^+ = \dot{x}^+$, and $D_x R$ is the
/// optional reset map Jacobian (`None` $\implies D_x R = I$, i.e. continuous state switch
/// $S = I + \frac{(\dot{x}^+ - \dot{x}^-) n^\top}{n^\top \dot{x}^-}$).
#[derive(Clone, Debug, PartialEq)]
pub struct SaltationEvent {
    /// Guard normal $n = \nabla_x h(x^-) \in \mathbb{R}^d$.
    pub guard_normal: Vec<f64>,
    /// Pre-event time derivative $f^-(x^-) = \dot{x}^- \in \mathbb{R}^d$.
    pub pre_flow: Vec<f64>,
    /// Post-event time derivative $f^+(x^+) = \dot{x}^+ \in \mathbb{R}^d$.
    pub post_flow: Vec<f64>,
    /// Optional row-major `d x d` reset-map Jacobian $D_x R$; `None` denotes identity $I$.
    pub reset_jacobian: Option<Vec<f64>>,
}

impl SaltationEvent {
    /// Construct a continuous-state switching Saltation event ($D_x R = I$):
    /// $S = I + \frac{(\dot{x}^+ - \dot{x}^-) n^\top}{n^\top \dot{x}^-}$.
    pub fn vector_field_switch(
        guard_normal: Vec<f64>,
        pre_flow: Vec<f64>,
        post_flow: Vec<f64>,
    ) -> Self {
        Self {
            guard_normal,
            pre_flow,
            post_flow,
            reset_jacobian: None,
        }
    }

    /// Construct a rigid-body / unilateral contact impact Saltation event on state
    /// $x = (q, v) \in \mathbb{R}^{2k}$ hitting a flat guard $\hat{n}^\top q = 0$ with
    /// restitution $e \in [0, 1]$, reset map $R(q, v) = (q,\, v - (1+e)(\hat{n}^\top v)\hat{n})$,
    /// and pre/post accelerations `(pre_accel, post_accel)`.
    pub fn rigid_impact(
        contact_normal: &[f64],
        pre_vel: &[f64],
        post_vel: &[f64],
        pre_accel: &[f64],
        post_accel: &[f64],
        restitution: f64,
    ) -> SimSolveResult<Self> {
        let k = contact_normal.len();
        if k == 0
            || pre_vel.len() != k
            || post_vel.len() != k
            || pre_accel.len() != k
            || post_accel.len() != k
        {
            return Err(SimSolveError::InvalidInput(
                "SaltationEvent::rigid_impact dimension mismatch".to_owned(),
            ));
        }
        let n_norm = contact_normal.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(n_norm.is_finite() && n_norm > 1e-15) {
            return Err(SimSolveError::InvalidInput(
                "SaltationEvent::rigid_impact requires nonzero contact normal".to_owned(),
            ));
        }
        let n_hat: Vec<f64> = contact_normal.iter().map(|&v| v / n_norm).collect();
        let e = restitution.clamp(0.0, 1.0);
        let d = 2 * k;

        let mut guard_normal = vec![0.0f64; d];
        guard_normal[..k].copy_from_slice(&n_hat);

        let mut pre_flow = Vec::with_capacity(d);
        pre_flow.extend_from_slice(pre_vel);
        pre_flow.extend_from_slice(pre_accel);

        let mut post_flow = Vec::with_capacity(d);
        post_flow.extend_from_slice(post_vel);
        post_flow.extend_from_slice(post_accel);

        // D_x R = blkdiag(I_k, I_k - (1 + e) n_hat n_hat^T)
        let mut dr = vec![0.0f64; d * d];
        for i in 0..d {
            dr[i * d + i] = 1.0;
        }
        for i in 0..k {
            for j in 0..k {
                dr[(k + i) * d + (k + j)] -= (1.0 + e) * n_hat[i] * n_hat[j];
            }
        }

        Ok(Self {
            guard_normal,
            pre_flow,
            post_flow,
            reset_jacobian: Some(dr),
        })
    }

    fn validate_and_denom(&self) -> SimSolveResult<(usize, f64)> {
        let d = self.guard_normal.len();
        if d == 0 || self.pre_flow.len() != d || self.post_flow.len() != d {
            return Err(SimSolveError::InvalidInput(
                "SaltationEvent vector length mismatch".to_owned(),
            ));
        }
        if let Some(ref dr) = self.reset_jacobian
            && dr.len() != d * d
        {
            return Err(SimSolveError::InvalidInput(
                "SaltationEvent reset_jacobian length must be d * d".to_owned(),
            ));
        }
        let denom: f64 = self
            .guard_normal
            .iter()
            .zip(&self.pre_flow)
            .map(|(&a, &b)| a * b)
            .sum();
        if !(denom.is_finite() && denom.abs() > 1e-15) {
            return Err(SimSolveError::InvalidInput(
                "SaltationEvent violates transversality (n^T f^- ~= 0)".to_owned(),
            ));
        }
        Ok((d, denom))
    }
}

/// Apply the forward Saltation matrix $\delta x^+ = S \, \delta x^-$ across a hybrid event.
pub fn apply_saltation_forward(
    event: &SaltationEvent,
    delta_x_minus: &[f64],
) -> SimSolveResult<Vec<f64>> {
    let (d, denom) = event.validate_and_denom()?;
    if delta_x_minus.len() != d {
        return Err(SimSolveError::InvalidInput(
            "apply_saltation_forward vector length mismatch".to_owned(),
        ));
    }
    let n_dot_dx: f64 = event
        .guard_normal
        .iter()
        .zip(delta_x_minus)
        .map(|(&a, &b)| a * b)
        .sum();
    let dt_shift = n_dot_dx / denom;

    let mut out = vec![0.0f64; d];
    if let Some(ref dr) = event.reset_jacobian {
        for i in 0..d {
            let row = &dr[i * d..(i + 1) * d];
            let dr_dx: f64 = row.iter().zip(delta_x_minus).map(|(&a, &b)| a * b).sum();
            let dr_fminus: f64 = row.iter().zip(&event.pre_flow).map(|(&a, &b)| a * b).sum();
            out[i] = dr_dx + (event.post_flow[i] - dr_fminus) * dt_shift;
        }
    } else {
        for i in 0..d {
            out[i] = delta_x_minus[i] + (event.post_flow[i] - event.pre_flow[i]) * dt_shift;
        }
    }
    Ok(out)
}

/// Apply the exact adjoint transpose Saltation matrix $\lambda^- = S^\top \lambda^+$ across a
/// hybrid event in $O(d)$ (or $O(d^2)$ when a dense `reset_jacobian` is present).
pub fn apply_saltation_adjoint(
    event: &SaltationEvent,
    lambda_plus: &[f64],
) -> SimSolveResult<Vec<f64>> {
    let (d, denom) = event.validate_and_denom()?;
    if lambda_plus.len() != d {
        return Err(SimSolveError::InvalidInput(
            "apply_saltation_adjoint vector length mismatch".to_owned(),
        ));
    }

    let mut out = vec![0.0f64; d];
    let mut jump_dot_lam = 0.0f64;
    if let Some(ref dr) = event.reset_jacobian {
        for i in 0..d {
            let row = &dr[i * d..(i + 1) * d];
            let dr_fminus: f64 = row.iter().zip(&event.pre_flow).map(|(&a, &b)| a * b).sum();
            jump_dot_lam += (event.post_flow[i] - dr_fminus) * lambda_plus[i];
            let lp_i = lambda_plus[i];
            for (j, &r_ij) in row.iter().enumerate() {
                out[j] += r_ij * lp_i;
            }
        }
    } else {
        for i in 0..d {
            jump_dot_lam += (event.post_flow[i] - event.pre_flow[i]) * lambda_plus[i];
            out[i] = lambda_plus[i];
        }
    }
    let scale = jump_dot_lam / denom;
    for (oi, &ni) in out.iter_mut().zip(&event.guard_normal) {
        *oi += scale * ni;
    }
    Ok(out)
}

/// Problem descriptor for finite-horizon contact-augmented amortized rollout & adjoint control.
pub struct ContactRolloutSystem<'a> {
    pub pde: &'a GenericLinearProblem,
    pub mass_over_dt: &'a [f64],
    pub c_mat: &'a CsrMatrix,
}

/// Per-step control, active contact set $\mathcal{A}_t$, penalty $\rho_t$, and optional impact
/// Saltation event for finite-horizon contact control adjoints.
#[derive(Clone, Debug)]
pub struct ContactRolloutStep {
    pub control: Vec<f64>,
    pub active_contact: Vec<bool>,
    pub contact_rho: f64,
    pub saltation: Option<SaltationEvent>,
}

/// Configuration for [`rollout_and_backprop_contact_amortized`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactRolloutAdjointConfig {
    pub tol: f64,
    pub max_iters: usize,
    pub max_patch_modes: usize,
    pub patch_smoother_sweeps: usize,
    pub enable_patch_augmentation: bool,
}

impl Default for ContactRolloutAdjointConfig {
    fn default() -> Self {
        Self {
            tol: 1e-11,
            max_iters: 500,
            max_patch_modes: 12,
            patch_smoother_sweeps: 8,
            enable_patch_augmentation: true,
        }
    }
}

/// Output of [`rollout_and_backprop_contact_amortized`].
#[derive(Clone, Debug)]
pub struct FiniteHorizonContactAdjointResult {
    pub states: Vec<Vec<f64>>,
    pub dloss_d_control: Vec<Vec<f64>>,
    pub dloss_du0: Vec<f64>,
    pub total_forward_iters: usize,
    pub total_adjoint_iters: usize,
    pub base_cache_builds: usize,
    pub patch_augmentations: usize,
    pub backward_rebuilds: usize,
    pub saltation_events_applied: usize,
    pub all_converged: bool,
}

fn hash_active_contact_key(active: &[bool], rho: f64) -> (u64, u64) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (i, &flag) in active.iter().enumerate() {
        if flag {
            h ^= (i as u64).wrapping_add(1);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let any = active.iter().any(|&f| f) && rho > 0.0;
    (h, if any { rho.to_bits() } else { 0 })
}

struct CachedContactOperator {
    k_active: CsrMatrix,
    op_active: DimensionlessOperatorSpec,
    basis: Option<DeflationBasis>,
}

fn solve_contact_step_with_cached_op(
    cached: &CachedContactOperator,
    free_mask: &[bool],
    rhs: &[f64],
    u_out: &mut [f64],
    local_precond: Option<&dyn crate::accel::SpdOperator>,
    ctrl: (f64, usize),
) -> SimSolveResult<(usize, f64)> {
    let (tol, max_iters) = ctrl;
    let n = free_mask.len();
    let mut u_pin = vec![0.0f64; n];
    for i in 0..n {
        if !free_mask[i] {
            u_pin[i] = u_out[i];
        }
        u_out[i] = 0.0;
    }
    let mut k_up = vec![0.0f64; n];
    cached
        .k_active
        .apply(&u_pin, &mut k_up)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let mut eff_rhs = vec![0.0f64; n];
    for i in 0..n {
        if free_mask[i] {
            eff_rhs[i] = rhs[i] - k_up[i];
        }
    }
    let (iters, rel_res, _) = if let Some(ref basis) = cached.basis {
        let bnn = BnnDeflatedOperator::new(&cached.op_active, basis, local_precond, true);
        crate::accel::solve_csr_pcg_certified_adelic_guarded(
            &cached.k_active,
            &eff_rhs,
            u_out,
            Some(&bnn),
            local_precond,
            Some(free_mask),
            (tol, max_iters),
        )?
    } else {
        solve_csr_pcg_certified(
            &cached.k_active,
            &eff_rhs,
            u_out,
            local_precond,
            Some(free_mask),
            tol,
            max_iters,
        )?
    };
    for i in 0..n {
        if !free_mask[i] {
            u_out[i] = u_pin[i];
        }
    }
    Ok((iters, rel_res))
}

/// Finite-horizon ($T \lesssim \tau_\lambda$) implicit contact rollout + checkpoint IFT adjoint:
/// - Builds $V_\theta$ once on $K_0$ and augments $V_\theta + V_{\partial\mathcal{A}_t}$ per unique
///   active contact set $(\mathcal{A}_t, \rho_t)$ during forward rollout.
/// - Reuses the exact forward $V_\theta + V_{\partial\mathcal{A}_t}$ cache across the entire
///   backward checkpoint IFT pass (`backward_rebuilds == 0`), applying any hybrid impact
///   [`SaltationEvent`] transpose $S_t^\top$ across switching surfaces.
pub fn rollout_and_backprop_contact_amortized(
    sys: &ContactRolloutSystem<'_>,
    u0: &[f64],
    steps: &[ContactRolloutStep],
    dloss_du: &[Vec<f64>],
    ctx: &mut AmortizedSolveCtx<'_>,
    cfg: ContactRolloutAdjointConfig,
) -> SimSolveResult<FiniteHorizonContactAdjointResult> {
    let n = sys.pde.k_mat.n_rows;
    let m = sys.c_mat.n_rows;
    let t_len = steps.len();
    if t_len == 0
        || sys.mass_over_dt.len() != n
        || u0.len() != n
        || sys.c_mat.n_cols != n
        || dloss_du.len() != t_len
        || dloss_du.iter().any(|g| g.len() != n)
        || steps
            .iter()
            .any(|s| s.control.len() != n || s.active_contact.len() != m)
    {
        return Err(SimSolveError::InvalidInput(
            "rollout_and_backprop_contact_amortized dimension mismatch".to_owned(),
        ));
    }

    let builds_before = ctx.cache.builds;
    let base_spec = sys.pde.to_dimensionless_spec()?;
    let base_basis = ctx
        .cache
        .get_or_build(&base_spec, ctx.accel, ctx.v_null)
        .cloned();
    let mut op_cache: HashMap<(u64, u64), CachedContactOperator> = HashMap::new();
    let mut step_keys = Vec::with_capacity(t_len);
    let mut patch_augmentations = 0usize;

    // 1. Forward pass: assemble/cache K(A_t) and V_theta + V_{dA_t} per unique active set.
    let mut states = Vec::with_capacity(t_len + 1);
    states.push(u0.to_vec());
    let mut total_forward_iters = 0usize;
    let mut all_converged = true;

    for step in steps {
        let key = hash_active_contact_key(&step.active_contact, step.contact_rho);
        step_keys.push(key);
        if let std::collections::hash_map::Entry::Vacant(entry) = op_cache.entry(key) {
            let k_active = assemble_active_contact_csr(
                &sys.pde.k_mat,
                sys.c_mat,
                &step.active_contact,
                step.contact_rho,
            )?;
            let op_active = DimensionlessOperatorSpec::from_csr(
                &k_active,
                sys.pde.node_pos.clone(),
                sys.pde.free_mask.clone(),
                sys.pde.cochain_grade,
                sys.pde.axiom_mask,
            )?;
            let any_active =
                step.contact_rho > 0.0 && step.active_contact.iter().any(|&active| active);
            let basis = match (&base_basis, cfg.enable_patch_augmentation && any_active) {
                (Some(base), true) => {
                    patch_augmentations += 1;
                    Some(base.augment_contact_patch(&ContactPatchAugmentSpec {
                        op_base: &base_spec,
                        op_active: &op_active,
                        k_active: &k_active,
                        c_mat: sys.c_mat,
                        active: &step.active_contact,
                        rho: step.contact_rho,
                        local_precond: ctx.local_precond,
                        max_patch_modes: cfg.max_patch_modes,
                        smoother_sweeps: cfg.patch_smoother_sweeps,
                    })?)
                }
                (Some(base), false) => {
                    let mut reproj = base.clone();
                    reproj.reproject(&op_active)?;
                    Some(reproj)
                }
                (None, _) => None,
            };
            entry.insert(CachedContactOperator {
                k_active,
                op_active,
                basis,
            });
        }

        let cached = op_cache.get(&key).ok_or_else(|| {
            SimSolveError::Backend("missing forward contact operator cache entry".to_owned())
        })?;
        let prev = states.last().unwrap_or(&states[0]);
        let rhs: Vec<f64> = (0..n)
            .map(|i| sys.mass_over_dt[i] * prev[i] + step.control[i])
            .collect();
        let mut next = vec![0.0f64; n];
        for i in 0..n {
            if !sys.pde.free_mask[i] {
                next[i] = prev[i];
            }
        }
        let (iters, rel_res) = solve_contact_step_with_cached_op(
            cached,
            &sys.pde.free_mask,
            &rhs,
            &mut next,
            ctx.local_precond,
            (cfg.tol, cfg.max_iters),
        )?;
        total_forward_iters += iters;
        all_converged &= rel_res <= cfg.tol * 10.0;
        states.push(next);
    }

    // 2. Backward checkpoint IFT pass: strictly reuse forward V_theta + V_{dA_t} cache (0 rebuilds).
    let mut lam_next = vec![0.0f64; n];
    let mut dloss_d_control = vec![vec![0.0f64; n]; t_len];
    let mut pinned_du0 = vec![0.0f64; n];
    let mut kt_lam = vec![0.0f64; n];
    let mut total_adjoint_iters = 0usize;
    let mut saltation_events_applied = 0usize;

    for t in (0..t_len).rev() {
        let mut incoming_lam = lam_next;
        if let Some(ref ev) = steps[t].saltation {
            incoming_lam = apply_saltation_adjoint(ev, &incoming_lam)?;
            saltation_events_applied += 1;
        }
        let rhs: Vec<f64> = (0..n)
            .map(|i| dloss_du[t][i] + sys.mass_over_dt[i] * incoming_lam[i])
            .collect();
        let cached = op_cache.get(&step_keys[t]).ok_or_else(|| {
            SimSolveError::Backend("missing cached contact operator in backward pass".to_owned())
        })?;
        let mut lam = vec![0.0f64; n];
        let (iters, rel_res) = solve_contact_step_with_cached_op(
            cached,
            &sys.pde.free_mask,
            &rhs,
            &mut lam,
            ctx.local_precond,
            (cfg.tol, cfg.max_iters),
        )?;
        total_adjoint_iters += iters;
        all_converged &= rel_res <= cfg.tol * 10.0;

        cached
            .k_active
            .apply_transpose(&lam, &mut kt_lam)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        for i in 0..n {
            if !sys.pde.free_mask[i] {
                pinned_du0[i] += dloss_du[t][i] - kt_lam[i];
            }
        }
        dloss_d_control[t] = lam.clone();
        lam_next = lam;
    }

    let dloss_du0: Vec<f64> = (0..n)
        .map(|i| {
            if sys.pde.free_mask[i] {
                sys.mass_over_dt[i] * lam_next[i]
            } else {
                pinned_du0[i]
            }
        })
        .collect();

    Ok(FiniteHorizonContactAdjointResult {
        states,
        dloss_d_control,
        dloss_du0,
        total_forward_iters,
        total_adjoint_iters,
        base_cache_builds: ctx.cache.builds - builds_before,
        patch_augmentations,
        backward_rebuilds: 0,
        saltation_events_applied,
        all_converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{AmortizedDeflationCache, AxiomMask, SpdOperator, ZeroModelAccelerator};
    use gauge_geom::dec::{CellComplex, HodgeStar};

    #[test]
    fn saltation_adjoint_matches_finite_differences_across_elastic_and_inelastic_impact() {
        // Exact analytical 1D bouncing ball under constant gravity g = 9.81 hitting floor q = 0
        // with restitution e in {0.85 (elastic), 0.0 (inelastic)}.
        let g = 9.81f64;
        let t_end = 1.0f64;
        let q0 = 1.2f64;
        let v0 = -1.5f64;

        for e in [0.85f64, 0.0f64] {
            let simulate_hybrid = |qi: f64, vi: f64| -> (f64, f64) {
                // Solve qi + vi * t - 0.5 * g * t^2 = 0 for impact time t_imp > 0.
                let disc = vi * vi + 2.0 * g * qi;
                let t_imp = (vi + disc.sqrt()) / g;
                let v_minus = vi - g * t_imp;
                let v_plus = -e * v_minus;
                let rem = t_end - t_imp;
                if e == 0.0 {
                    // Inelastic sticking on floor q = 0 with a^+ = 0, v^+ = 0.
                    (0.0, 0.0)
                } else {
                    let q_end = v_plus * rem - 0.5 * g * rem * rem;
                    let v_end = v_plus - g * rem;
                    (q_end, v_end)
                }
            };

            let disc = v0 * v0 + 2.0 * g * q0;
            let t_imp = (v0 + disc.sqrt()) / g;
            let v_minus = v0 - g * t_imp;
            let v_plus = -e * v_minus;
            let a_minus = -g;
            let a_plus = if e == 0.0 { 0.0 } else { -g };
            let rem = t_end - t_imp;

            // Terminal loss L = 0.5 * (w_q * q_end^2 + w_v * v_end^2) + c_q * q_end + c_v * v_end.
            let (q_end, v_end) = simulate_hybrid(q0, v0);
            let lam_end = [1.3 * q_end + 0.7, 0.9 * v_end - 0.4];

            // Propagate adjoint backward from t_end to t_imp^+ through smooth post-impact flow.
            let lam_plus = if e == 0.0 {
                vec![0.0, 0.0]
            } else {
                // q_end = q^+ + v^+ * rem - 0.5 g rem^2, v_end = v^+ - g rem
                vec![lam_end[0], lam_end[0] * rem + lam_end[1]]
            };

            // Apply hybrid Saltation adjoint S^T across impact t_imp^+ -> t_imp^-.
            let ev = SaltationEvent::rigid_impact(
                &[1.0],
                &[v_minus],
                &[v_plus],
                &[a_minus],
                &[a_plus],
                e,
            )
            .expect("saltation event");
            let lam_minus = apply_saltation_adjoint(&ev, &lam_plus).expect("S^T lam");

            // Propagate adjoint backward from t_imp^- to t = 0 through smooth pre-impact flow.
            let grad_q0 = lam_minus[0];
            let grad_v0 = lam_minus[0] * t_imp + lam_minus[1];

            // Compare against central finite differences of the exact hybrid trajectory.
            let loss_of = |qi: f64, vi: f64| -> f64 {
                let (qe, ve) = simulate_hybrid(qi, vi);
                0.5 * (1.3 * qe * qe + 0.9 * ve * ve) + 0.7 * qe - 0.4 * ve
            };
            let h = 1e-6;
            let fd_q0 = (loss_of(q0 + h, v0) - loss_of(q0 - h, v0)) / (2.0 * h);
            let fd_v0 = (loss_of(q0, v0 + h) - loss_of(q0, v0 - h)) / (2.0 * h);
            assert!(
                (grad_q0 - fd_q0).abs() < 1e-7 * fd_q0.abs().max(1.0),
                "e={e} dL/dq0 mismatch: adj={grad_q0} fd={fd_q0}"
            );
            assert!(
                (grad_v0 - fd_v0).abs() < 1e-7 * fd_v0.abs().max(1.0),
                "e={e} dL/dv0 mismatch: adj={grad_v0} fd={fd_v0}"
            );

            // Exact forward-adjoint duality check: <lam^+, S dx^-> == <S^T lam^+, dx^->.
            let dx = [0.37, -1.12];
            let s_dx = apply_saltation_forward(&ev, &dx).expect("S dx");
            let lhs: f64 = lam_plus.iter().zip(&s_dx).map(|(a, b)| a * b).sum();
            let rhs: f64 = lam_minus.iter().zip(&dx).map(|(a, b)| a * b).sum();
            assert!((lhs - rhs).abs() < 1e-13 * lhs.abs().max(1.0));
        }

        // Also test continuous vector-field switch (D_x R = I) across guard x_0 = 0.
        let sw =
            SaltationEvent::vector_field_switch(vec![1.0, 0.0], vec![-2.0, 0.5], vec![-2.0, -3.5]);
        let dx = [0.4, -0.9];
        let lam = [1.5, 2.2];
        let s_dx = apply_saltation_forward(&sw, &dx).expect("sw fwd");
        let st_lam = apply_saltation_adjoint(&sw, &lam).expect("sw adj");
        let lhs: f64 = lam.iter().zip(&s_dx).map(|(a, b)| a * b).sum();
        let rhs: f64 = st_lam.iter().zip(&dx).map(|(a, b)| a * b).sum();
        assert!((lhs - rhs).abs() < 1e-13);
    }

    #[test]
    fn finite_horizon_contact_amortized_adjoint_reuses_v_theta_plus_v_da_and_matches_fd() {
        let nx = 14usize;
        let ny = 14usize;
        let c = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).expect("grid");
        let n = c.n0;
        let mut hs = HodgeStar::unit(&c);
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
        let mass_over_dt: Vec<f64> = (0..n).map(|i| if free[i] { 2.0 } else { 0.0 }).collect();
        let diag_shift: Vec<f64> = (0..n).map(|i| pin[i] + mass_over_dt[i]).collect();
        let k0 = c
            .assemble_laplacian_0(&hs.star1, Some(&diag_shift))
            .expect("K0");
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let pde = GenericLinearProblem {
            k_mat: k0,
            free_mask: free.clone(),
            node_pos: pos,
            cochain_grade: 0,
            axiom_mask: AxiomMask::POISSON,
        };

        // 3 disjoint contact patches along top rows.
        let mut c_trip = Vec::new();
        let mut row = 0usize;
        for j in [ny - 1, ny - 2] {
            for i in [2, 3, 4, 6, 7, 8, 10, 11, 12] {
                c_trip.push((row, j * nx + i, 1.0));
                row += 1;
            }
        }
        let m = row;
        let c_mat = CsrMatrix::from_triplets(m, n, &c_trip).expect("C");

        // Preload smooth V_theta on K0 into AmortizedDeflationCache.
        let base_spec = pde.to_dimensionless_spec().expect("base_spec");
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
        let v_theta =
            DeflationBasis::from_raw_columns(&base_spec, &raw_cols, &[vec![1.0; n]], 2, 2.0 / 3.0)
                .expect("V_theta");

        // 6-step rollout with two distinct active contact patches toggling.
        let active_a: Vec<bool> = (0..m).map(|r| r < m / 2).collect();
        let active_b: Vec<bool> = vec![true; m];
        let u0: Vec<f64> = (0..n)
            .map(|i| {
                if free[i] {
                    0.05 * ((i % 5) as f64)
                } else {
                    0.0
                }
            })
            .collect();
        let mut steps = Vec::new();
        for t in 0..6 {
            let mut ctrl = vec![0.0; n];
            for i in 0..n {
                if free[i] {
                    ctrl[i] = 1.0 + 0.2 * (((i + t * 3) % 7) as f64);
                }
            }
            steps.push(ContactRolloutStep {
                control: ctrl,
                active_contact: if t < 3 {
                    active_a.clone()
                } else {
                    active_b.clone()
                },
                contact_rho: 1.0e4,
                saltation: None,
            });
        }
        let sys = ContactRolloutSystem {
            pde: &pde,
            mass_over_dt: &mass_over_dt,
            c_mat: &c_mat,
        };

        // Run once to get terminal state gradient d(0.5 ||u_T||^2)/du_T = u_T.
        let mut probe_cache = AmortizedDeflationCache::default();
        probe_cache.store(&base_spec, v_theta.clone());
        let mut probe_ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut probe_cache,
            v_null: &[],
            local_precond: None,
            tol: 1e-11,
            max_iters: 600,
        };
        let zero_grads = vec![vec![0.0; n]; steps.len()];
        let probe = rollout_and_backprop_contact_amortized(
            &sys,
            &u0,
            &steps,
            &zero_grads,
            &mut probe_ctx,
            ContactRolloutAdjointConfig::default(),
        )
        .expect("probe");
        let mut dloss_du = vec![vec![0.0; n]; steps.len()];
        dloss_du[steps.len() - 1] = probe.states.last().expect("u_T").clone();

        // Compare static V_theta vs augmented V_theta + V_{dA} (both reusing forward cache in backward).
        let mut cache_static = AmortizedDeflationCache::default();
        cache_static.store(&base_spec, v_theta.clone());
        let mut ctx_static = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache_static,
            v_null: &[],
            local_precond: None,
            tol: 1e-11,
            max_iters: 600,
        };
        let res_static = rollout_and_backprop_contact_amortized(
            &sys,
            &u0,
            &steps,
            &dloss_du,
            &mut ctx_static,
            ContactRolloutAdjointConfig {
                enable_patch_augmentation: false,
                ..ContactRolloutAdjointConfig::default()
            },
        )
        .expect("static");

        let mut cache_aug = AmortizedDeflationCache::default();
        cache_aug.store(&base_spec, v_theta.clone());
        let mut ctx_aug = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache_aug,
            v_null: &[],
            local_precond: None,
            tol: 1e-11,
            max_iters: 600,
        };
        let res_aug = rollout_and_backprop_contact_amortized(
            &sys,
            &u0,
            &steps,
            &dloss_du,
            &mut ctx_aug,
            ContactRolloutAdjointConfig {
                enable_patch_augmentation: true,
                ..ContactRolloutAdjointConfig::default()
            },
        )
        .expect("aug");

        assert!(res_aug.all_converged);
        assert_eq!(res_aug.backward_rebuilds, 0);
        assert_eq!(res_aug.base_cache_builds, 0);
        assert_eq!(res_aug.saltation_events_applied, 0);
        assert_eq!(res_aug.patch_augmentations, 2);
        assert!(res_aug.total_forward_iters > 0);
        assert_eq!(res_aug.dloss_du0.len(), n);
        assert!(
            res_aug.total_adjoint_iters < res_static.total_adjoint_iters,
            "augmented V_theta+V_dA should cut backward PCG iters: aug={} vs static={}",
            res_aug.total_adjoint_iters,
            res_static.total_adjoint_iters
        );

        // Verify exact central finite-difference gradient on an early-step control DOF.
        let target_dof = 5 * nx + 7;
        let eps = 1e-5;
        let eval_loss = |delta: f64| -> f64 {
            let mut mod_steps = steps.clone();
            mod_steps[1].control[target_dof] += delta;
            let mut lc = AmortizedDeflationCache::default();
            lc.store(&base_spec, v_theta.clone());
            let mut lctx = AmortizedSolveCtx {
                accel: &ZeroModelAccelerator,
                cache: &mut lc,
                v_null: &[],
                local_precond: None,
                tol: 1e-11,
                max_iters: 600,
            };
            let out = rollout_and_backprop_contact_amortized(
                &sys,
                &u0,
                &mod_steps,
                &zero_grads,
                &mut lctx,
                ContactRolloutAdjointConfig::default(),
            )
            .expect("fd eval");
            0.5 * out
                .states
                .last()
                .expect("u_T")
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
        };
        let fd = (eval_loss(eps) - eval_loss(-eps)) / (2.0 * eps);
        let got = res_aug.dloss_d_control[1][target_dof];
        assert!(
            (got - fd).abs() / fd.abs().max(1e-6) < 1e-5,
            "contact amortized IFT dL/db mismatch: adj={got} fd={fd}"
        );
        // Ensure SpdOperator trait import stays clean if local smoother is passed.
        let _none_check: Option<&dyn SpdOperator> = None;
    }
}
