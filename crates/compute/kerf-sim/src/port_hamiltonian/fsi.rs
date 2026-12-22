//! Track 9 Monolithic Added-Mass FSI saddle-point solver on [`CoupledPhsWorld`].
//!
//! Solves the symmetric indefinite fluid-structure saddle-point system
//! $$\begin{pmatrix} A & B^\top \\ B & -C \end{pmatrix}\begin{pmatrix}\bar{v}\\ p\end{pmatrix}
//!   = \begin{pmatrix} f_v \\ g_p \end{pmatrix}$$
//! via Paige–Saunders Preconditioned MINRES with block-diagonal SPD preconditioning
//! $\operatorname{blkdiag}(P_u, P_p)$ supplied by [`PhysicsAccelerator`] (falling back
//! automatically to the exact diagonal Schur complement $D_S = \operatorname{diag}(C) + \operatorname{diag}(B D_A^{-1} B^\top)$).

use super::{dot3, CoupledPhsWorld, EnergyBalanceReport};
use crate::accel::{
    solve_preconditioned_minres, MinresConfig, PhysicsAccelerator, PhysicsGraph,
    SaddlePreconditioner, SaddleProblem, SimSolveError, SimSolveResult,
};

/// Convergence telemetry for Track 9 monolithic Added-Mass FSI saddle-point MINRES solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonolithicFsiReport {
    pub minres_iters: usize,
    pub residual_norm: f64,
    pub converged: bool,
    pub fallback_used: bool,
    pub pressure_norm: f64,
}

/// Sparse fluid-structure coupling descriptor for Track 9 [`CoupledPhsWorld::step_monolithic_fsi`].
#[derive(Clone, Debug)]
pub struct MonolithicFsiCoupling {
    pub dual_graph: PhysicsGraph,
    pub b_entries: Vec<(usize, usize, [f64; 3])>,
    pub dual_rhs: Vec<f64>,
    pub dual_diag_c: Vec<f64>,
}

impl CoupledPhsWorld {
    /// Track 9 Monolithic Added-Mass FSI step solving the symmetric indefinite saddle-point
    /// system $\begin{pmatrix} A & B^\top \\ B & -C \end{pmatrix}\begin{pmatrix}\bar{v}\\ p\end{pmatrix} = \begin{pmatrix} f_v \\ g_p \end{pmatrix}$
    /// via Paige–Saunders Preconditioned MINRES with block-diagonal SPD preconditioning
    /// $\operatorname{blkdiag}(P_u, P_p)$ from `accel` (with exact diagonal Schur fallback).
    pub fn step_monolithic_fsi(
        &mut self,
        dt: f64,
        fsi: &MonolithicFsiCoupling,
        accel: &dyn PhysicsAccelerator,
        cfg: MinresConfig,
    ) -> SimSolveResult<(EnergyBalanceReport, MonolithicFsiReport, Vec<f64>)> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SimSolveError::InvalidInput(
                "monolithic FSI dt must be finite and > 0".to_owned(),
            ));
        }
        let (h_before, _, _, _) = self.hamiltonian()?;
        let sys = self.assemble_midpoint_system(dt)?;
        let n_nodes = sys.free.len();
        let n_u = n_nodes * 3;
        let n_p = fsi.dual_graph.num_nodes;
        if fsi.dual_rhs.len() != n_p || fsi.dual_diag_c.len() != n_p {
            return Err(SimSolveError::InvalidInput(
                "MonolithicFsiCoupling dual vector lengths must match dual_graph.num_nodes"
                    .to_owned(),
            ));
        }
        // Exact diagonal Schur complement D_S = diag(C) + diag(L_p) + diag(B D_A^{-1} B^T),
        // decomposed into non-edge Schur grounding `schur_nodal` (passed via `d_ext`) and
        // interior dual edge conductance so `P_S` sees the true added-mass grounding spectrum.
        let mut schur_nodal: Vec<f64> = fsi.dual_diag_c.iter().map(|&c| c.max(0.0)).collect();
        for &(pi, ni, flux) in &fsi.b_entries {
            if pi < n_p && ni < n_nodes && sys.free[ni] {
                schur_nodal[pi] += dot3(flux, flux) * sys.inv_diag[ni];
            }
        }
        let mut diag_s = schur_nodal.clone();
        for e in &fsi.dual_graph.edges {
            let (u, v) = (e.src as usize, e.dst as usize);
            if u < n_p && v < n_p && e.stiffness > 0.0 {
                diag_s[u] += f64::from(e.stiffness);
                diag_s[v] += f64::from(e.stiffness);
            }
        }
        let inv_diag_s: Vec<f64> = diag_s
            .iter()
            .map(|&d| if d > 1e-12 { 1.0 / d } else { 1.0 })
            .collect();

        let mut dual_graph_schur = fsi.dual_graph.clone();
        let mut d_ext_p = dual_graph_schur
            .d_ext
            .take()
            .filter(|v| v.len() == n_p)
            .unwrap_or_else(|| vec![[0.0f32; 9]; n_p]);
        let mut has_ext = false;
        for pi in 0..n_p {
            let is_free = dual_graph_schur.free_mask.get(pi).copied().unwrap_or(true);
            if !is_free {
                continue;
            }
            let sn = schur_nodal[pi].max(0.0) as f32;
            let ds = diag_s[pi].max(1e-8) as f32;
            d_ext_p[pi][0] = d_ext_p[pi][0].max(sn);
            has_ext |= d_ext_p[pi][0] > 0.0;
            if let Some(dp) = dual_graph_schur.d_phys.get_mut(pi) {
                dp[0] = dp[0].max(ds);
                let total_d = dp[0].max(1e-8);
                if let Some(sr) = dual_graph_schur.stiff_ratio.get_mut(pi) {
                    *sr = ((total_d - d_ext_p[pi][0]).max(0.0) / total_d).clamp(0.0, 1.0);
                }
            }
        }
        dual_graph_schur.d_ext = has_ext.then_some(d_ext_p);

        let primal_graph = self.build_physics_graph(dt);
        let zeros_u = vec![[0.0f32; 3]; n_nodes];
        let zeros_p = vec![[0.0f32; 3]; n_p];
        let saddle_op = accel
            .build_saddle_preconditioner(&SaddleProblem {
                primal_graph: &primal_graph,
                dual_graph: &dual_graph_schur,
                primal_residual: &zeros_u,
                primal_ang_residual: None,
                dual_residual: &zeros_p,
                dual_ang_residual: None,
            })
            .and_then(Result::ok);

        let mut rhs_u = vec![0.0f64; n_u];
        for i in 0..n_nodes {
            if sys.free[i] {
                rhs_u[i * 3..i * 3 + 3].copy_from_slice(&sys.rhs[i]);
            }
        }

        struct MaskedSaddleOp<'a> {
            inner: Option<&'a dyn SaddlePreconditioner>,
            free: &'a [bool],
            inv_diag_u: &'a [f64],
            inv_diag_s: &'a [f64],
        }
        impl SaddlePreconditioner for MaskedSaddleOp<'_> {
            fn apply_saddle(
                &self,
                r_u: &[f64],
                r_p: &[f64],
                z_u: &mut [f64],
                z_p: &mut [f64],
            ) -> SimSolveResult<()> {
                if let Some(op) = self.inner
                    && op.apply_saddle(r_u, r_p, z_u, z_p).is_ok()
                {
                    let mut ok = true;
                    for (i, &is_free) in self.free.iter().enumerate() {
                        if !is_free {
                            z_u[i * 3..i * 3 + 3].copy_from_slice(&r_u[i * 3..i * 3 + 3]);
                        }
                        for c in 0..3 {
                            ok &= z_u[i * 3 + c].is_finite();
                        }
                    }
                    ok &= z_p.iter().all(|v| v.is_finite());
                    if ok {
                        return Ok(());
                    }
                }
                for (i, &is_free) in self.free.iter().enumerate() {
                    let s = if is_free { self.inv_diag_u[i] } else { 1.0 };
                    for c in 0..3 {
                        z_u[i * 3 + c] = r_u[i * 3 + c] * s;
                    }
                }
                for (z, (&r, &s)) in z_p.iter_mut().zip(r_p.iter().zip(self.inv_diag_s)) {
                    *z = r * s;
                }
                Ok(())
            }
        }

        let mut used_fallback = saddle_op.is_none();
        let precond_wrap = |inner| MaskedSaddleOp {
            inner,
            free: &sys.free,
            inv_diag_u: &sys.inv_diag,
            inv_diag_s: &inv_diag_s,
        };
        let mut matvec = |x_u: &[f64], x_p: &[f64], out_u: &mut [f64], out_p: &mut [f64]| {
            out_u.fill(0.0);
            out_p.fill(0.0);
            let mut v_in = vec![[0.0; 3]; n_nodes];
            for i in 0..n_nodes {
                if sys.free[i] {
                    v_in[i] = [x_u[i * 3], x_u[i * 3 + 1], x_u[i * 3 + 2]];
                }
            }
            if let Ok(av) = self.apply_midpoint_a(dt, &sys, &v_in) {
                for i in 0..n_nodes {
                    if sys.free[i] {
                        out_u[i * 3..i * 3 + 3].copy_from_slice(&av[i]);
                    } else {
                        out_u[i * 3..i * 3 + 3].copy_from_slice(&x_u[i * 3..i * 3 + 3]);
                    }
                }
            }
            for i in 0..n_p {
                out_p[i] = -fsi.dual_diag_c[i].max(0.0) * x_p[i];
            }
            for e in &fsi.dual_graph.edges {
                let (u, v) = (e.src as usize, e.dst as usize);
                if u < n_p && v < n_p && e.stiffness > 0.0 {
                    let df = f64::from(e.stiffness) * (x_p[u] - x_p[v]);
                    out_p[u] -= df;
                    out_p[v] += df;
                }
            }
            for &(pi, ni, flux) in &fsi.b_entries {
                if pi < n_p && ni < n_nodes && sys.free[ni] {
                    for c in 0..3 {
                        out_u[ni * 3 + c] += flux[c] * x_p[pi];
                        out_p[pi] += flux[c] * v_in[ni][c];
                    }
                }
            }
        };
        let mut solve = |inner| {
            let precond = precond_wrap(inner);
            solve_preconditioned_minres(&rhs_u, &fsi.dual_rhs, &mut matvec, Some(&precond), &cfg)
        };
        let mut sol = solve(saddle_op.as_deref());
        if saddle_op.is_some() && !sol.as_ref().is_ok_and(|sol| sol.converged) {
            // What a model does not finish is solved again without it.
            let alone = solve(None)?;
            if !sol
                .as_ref()
                .is_ok_and(|sol| sol.residual_norm <= alone.residual_norm)
            {
                used_fallback = true;
                sol = Ok(alone);
            }
        }
        let sol = sol?;

        let mut v_bar = vec![[0.0; 3]; n_nodes];
        for i in 0..n_nodes {
            if sys.free[i] {
                v_bar[i] = [sol.x_u[i * 3], sol.x_u[i * 3 + 1], sol.x_u[i * 3 + 2]];
            }
        }
        let p_sol = sol.x_p;
        // Interface fluid pressure power contribution: -2 * v_bar^T B^T p (midpoint factor).
        let mut fsi_work = 0.0;
        for &(pi, ni, flux) in &fsi.b_entries {
            if pi < n_p && ni < n_nodes && sys.free[ni] {
                fsi_work -= 2.0 * p_sol[pi] * dot3(flux, v_bar[ni]);
            }
        }
        let energy = self.commit_midpoint_velocity(
            dt,
            h_before,
            &sys,
            &v_bar,
            fsi_work,
            (sol.iters, sol.converged),
        )?;
        let fsi_rep = MonolithicFsiReport {
            minres_iters: sol.iters,
            residual_norm: sol.residual_norm,
            converged: sol.converged,
            fallback_used: used_fallback || sol.fallback_used,
            pressure_norm: p_sol.iter().map(|v| v * v).sum::<f64>().sqrt(),
        };
        Ok((energy, fsi_rep, p_sol))
    }
}
