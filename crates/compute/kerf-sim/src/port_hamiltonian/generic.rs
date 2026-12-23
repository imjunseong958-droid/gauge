//! Unified Exterior-GENERIC Integrator, Matrix-Free Semismooth Newton / Augmented Lagrangian
//! Contact Solver (`MatrixFreeContactAlSsn`), Amortized IFT Adjoint Hook, and Coupled Multi-Physics
//! Chip (`P + D + E`) Pipeline built on Layer-0 [`kerf_geom::dec::CellComplex`].

use kerf_geom::dec::{CellComplex, CsrMatrix, HodgeStar};

use crate::accel::{
    solve_csr_pcg, AmortizedDeflationCache, AxiomMask, BnnDeflatedOperator,
    DimensionlessOperatorSpec, PhysicsAccelerator, SimSolveError, SimSolveResult, SpdOperator,
};

/// Exact discrete energy & thermodynamic entropy conservation audit returned by Exterior-GENERIC
/// steps ($\dot{x} = J \nabla E + M \nabla S$).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnergyEntropyAudit {
    pub energy_before: f64,
    pub energy_after: f64,
    pub dissipated: f64,
    pub external_work: f64,
    /// Discrete conservation residual $|(E_{n+1} - E_n) + \mathcal{D} - W_{\text{ext}}|$.
    pub balance_residual: f64,
    /// Minimum local thermodynamic entropy production $\min \dot{S} \ge 0$.
    pub min_entropy_production: f64,
    pub pcg_iters: usize,
    pub converged: bool,
}

impl EnergyEntropyAudit {
    #[inline]
    pub fn is_exact(&self, tol: f64) -> bool {
        let scale = self
            .energy_before
            .abs()
            .max(self.energy_after.abs())
            .max(1.0);
        self.converged
            && self.balance_residual.is_finite()
            && self.balance_residual <= tol * scale
            && self.min_entropy_production >= -tol
    }
}

/// Unified linear SPD Exterior-GENERIC operator problem (`P`, `D`, `E`, `M`) supporting
/// dimensionless whitening, `GEODE 0006` BNN deflation caching, and IFT adjoint reuse.
#[derive(Clone, Debug)]
pub struct GenericLinearProblem {
    pub k_mat: CsrMatrix,
    pub free_mask: Vec<bool>,
    pub node_pos: Vec<[f32; 3]>,
    pub cochain_grade: u8,
    pub axiom_mask: AxiomMask,
}

/// Shared solver context bundling the process/custom [`PhysicsAccelerator`],
/// [`AmortizedDeflationCache`], near-nullspace columns, optional local preconditioner, and PCG
/// controls across forward solves, IFT adjoints, and Physics-Metric Dual Woodbury inversion.
pub struct AmortizedSolveCtx<'a> {
    pub accel: &'a dyn PhysicsAccelerator,
    pub cache: &'a mut AmortizedDeflationCache,
    pub v_null: &'a [Vec<f64>],
    pub local_precond: Option<&'a dyn SpdOperator>,
    pub tol: f64,
    pub max_iters: usize,
}

impl GenericLinearProblem {
    /// Lower into a dimensionless whitened [`DimensionlessOperatorSpec`] ($\tilde{K} = D^{-1/2} K D^{-1/2}$).
    pub fn to_dimensionless_spec(&self) -> SimSolveResult<DimensionlessOperatorSpec> {
        DimensionlessOperatorSpec::from_csr(
            &self.k_mat,
            self.node_pos.clone(),
            self.free_mask.clone(),
            self.cochain_grade,
            self.axiom_mask,
        )
    }

    /// Solve $K u = b$ on free DOFs (with pinned values kept in `u_out`), reusing `ctx.cache` for
    /// amortized `GEODE 0006` BNN SPD deflation + optional `ctx.local_precond`.
    pub fn solve_amortized(
        &self,
        rhs: &[f64],
        u_out: &mut [f64],
        ctx: &mut AmortizedSolveCtx<'_>,
    ) -> SimSolveResult<(usize, f64)> {
        let n = self.k_mat.n_rows;
        if rhs.len() != n || u_out.len() != n {
            return Err(SimSolveError::InvalidInput(
                "GenericLinearProblem solve_amortized dimension mismatch".to_owned(),
            ));
        }
        // Fold Dirichlet boundary values into effective RHS on free DOFs: K_ff u_f = b_f - K_fp u_p.
        let mut u_pin = vec![0.0; n];
        for i in 0..n {
            if !self.free_mask[i] {
                u_pin[i] = u_out[i];
            } else {
                u_out[i] = 0.0;
            }
        }
        let mut k_up = vec![0.0; n];
        self.k_mat
            .apply(&u_pin, &mut k_up)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let mut eff_rhs = vec![0.0; n];
        for i in 0..n {
            if self.free_mask[i] {
                eff_rhs[i] = rhs[i] - k_up[i];
            }
        }

        let spec = self.to_dimensionless_spec()?;
        let basis_opt = ctx
            .cache
            .get_or_build(&spec, ctx.accel, ctx.v_null)
            .cloned();
        let (iters, rel_res) = if let Some(ref basis) = basis_opt {
            let bnn = BnnDeflatedOperator::new(&spec, basis, ctx.local_precond, true);
            solve_csr_pcg(
                &self.k_mat,
                &eff_rhs,
                u_out,
                Some(&bnn),
                Some(&self.free_mask),
                ctx.tol,
                ctx.max_iters,
            )?
        } else {
            solve_csr_pcg(
                &self.k_mat,
                &eff_rhs,
                u_out,
                ctx.local_precond,
                Some(&self.free_mask),
                ctx.tol,
                ctx.max_iters,
            )?
        };
        for i in 0..n {
            if !self.free_mask[i] {
                u_out[i] = u_pin[i];
            }
        }
        Ok((iters, rel_res))
    }

    /// Solve the reverse-mode IFT adjoint equation $K^\top \lambda = \partial\mathcal{L}/\partial u$
    /// (symmetric $K^\top = K$), amortizing the **exact same** `ctx.cache` built during forward solve.
    pub fn solve_ift_adjoint(
        &self,
        dloss_du: &[f64],
        ctx: &mut AmortizedSolveCtx<'_>,
    ) -> SimSolveResult<(Vec<f64>, usize, f64)> {
        let mut lam = vec![0.0; self.k_mat.n_rows];
        let (iters, rel_res) = self.solve_amortized(dloss_du, &mut lam, ctx)?;
        Ok((lam, iters, rel_res))
    }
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
        }
    }
}

/// Certified output of [`MatrixFreeContactAlSsn::solve`].
#[derive(Clone, Debug, PartialEq)]
pub struct ContactAlSsnSolution {
    pub u_safe: Vec<f64>,
    pub lambda: Vec<f64>,
    pub max_penetration: f64,
    pub dual_gap_rel: f64,
    pub outer_iters: usize,
    pub total_pcg_iters: usize,
    pub certified: bool,
}

/// Matrix-Free Semismooth Newton / Augmented Lagrangian solver for unilateral contact
/// $\min_u \frac{1}{2} u^\top K u - f^\top u$ subject to $C u \ge g$ ($g \le 0$).
///
/// Never assembles dense $C K^{-1} C^\top$ (Delassus matrix); solves sparse active-set Newton
/// steps $(K + \rho C_{\mathcal{A}}^\top C_{\mathcal{A}}) \Delta u = r$ matrix-free via PCG,
/// enforces exact non-penetration ($C u_{\text{safe}} \ge g$), and certifies accuracy with the
/// truth-free Prager–Synge complementary-energy dual gap (`< 1%`).
pub struct MatrixFreeContactAlSsn;

impl MatrixFreeContactAlSsn {
    pub fn solve(
        k_mat: &CsrMatrix,
        f_rhs: &[f64],
        c_mat: &CsrMatrix,
        gap: &[f64],
        precond: Option<&dyn SpdOperator>,
        cfg: ContactAlSsnConfig,
    ) -> SimSolveResult<ContactAlSsnSolution> {
        let n = k_mat.n_rows;
        let m = c_mat.n_rows;
        if k_mat.n_cols != n || f_rhs.len() != n || c_mat.n_cols != n || gap.len() != m {
            return Err(SimSolveError::InvalidInput(
                "MatrixFreeContactAlSsn dimension mismatch".to_owned(),
            ));
        }
        let diag_k = k_mat.diagonal();
        let mean_k = (diag_k.iter().sum::<f64>() / n.max(1) as f64).max(1.0);
        let mut rho = cfg.initial_rho.max(1e-3) * mean_k;

        // Free unconstrained solve for warm-start and reference energy scale f^T u_free.
        let mut u = vec![0.0; n];
        let (free_iters, _) = solve_csr_pcg(
            k_mat,
            f_rhs,
            &mut u,
            precond,
            None,
            cfg.pcg_tol,
            cfg.pcg_max_iters,
        )?;
        let free_energy_scale = f_rhs
            .iter()
            .zip(&u)
            .map(|(&fi, &ui)| fi * ui)
            .sum::<f64>()
            .abs()
            .max(1e-12);
        let mut total_pcg_iters = free_iters;

        let mut lam = vec![0.0f64; m];
        let mut cu = vec![0.0f64; m];
        let mut ku = vec![0.0f64; n];
        let mut ct_v = vec![0.0f64; n];
        let mut diag_c_row_sq = vec![0.0f64; n];
        let mut outer_iters = 0usize;

        for outer in 1..=cfg.max_outer_iters {
            outer_iters = outer;
            c_mat
                .apply(&u, &mut cu)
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

            // Compute residual r = f - K u + C^T trial_lam
            k_mat
                .apply(&u, &mut ku)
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

            // Matrix-free PCG on (K + rho C_A^T C_A) du = res
            if res_sq.sqrt() > 1e-12 * f_rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0) {
                diag_c_row_sq.fill(0.0);
                if any_active {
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
                }
                let inv_diag: Vec<f64> = (0..n)
                    .map(|i| 1.0 / (diag_k[i] + diag_c_row_sq[i]).max(1e-18))
                    .collect();

                let mut du = vec![0.0; n];
                let mut r_cg = res;
                let mut z_cg: Vec<f64> = (0..n).map(|i| r_cg[i] * inv_diag[i]).collect();
                let mut p_cg = z_cg.clone();
                let mut rz: f64 = r_cg.iter().zip(&z_cg).map(|(a, b)| a * b).sum();
                let b_norm = r_cg.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-18);
                let mut ap = vec![0.0; n];
                let mut cp = vec![0.0; m];
                let mut ctcp = vec![0.0; n];

                for _ in 0..cfg.pcg_max_iters {
                    total_pcg_iters += 1;
                    k_mat
                        .apply(&p_cg, &mut ap)
                        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                    if any_active {
                        c_mat
                            .apply(&p_cg, &mut cp)
                            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                        for (cpi, &is_act) in cp.iter_mut().zip(&active) {
                            *cpi = if is_act { rho * *cpi } else { 0.0 };
                        }
                        c_mat
                            .apply_transpose(&cp, &mut ctcp)
                            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                        for (api, &v) in ap.iter_mut().zip(&ctcp) {
                            *api += v;
                        }
                    }
                    let pap: f64 = p_cg.iter().zip(&ap).map(|(a, b)| a * b).sum();
                    if !(pap > 1e-30 && pap.is_finite()) {
                        break;
                    }
                    let alpha = rz / pap;
                    let mut r2 = 0.0;
                    for i in 0..n {
                        du[i] += alpha * p_cg[i];
                        r_cg[i] -= alpha * ap[i];
                        r2 += r_cg[i] * r_cg[i];
                    }
                    if r2.sqrt() <= cfg.pcg_tol * b_norm {
                        break;
                    }
                    for i in 0..n {
                        z_cg[i] = r_cg[i] * inv_diag[i];
                    }
                    let rz_new: f64 = r_cg.iter().zip(&z_cg).map(|(a, b)| a * b).sum();
                    if !(rz_new > 0.0 && rz_new.is_finite()) {
                        break;
                    }
                    let beta = rz_new / rz;
                    for i in 0..n {
                        p_cg[i] = z_cg[i] + beta * p_cg[i];
                    }
                    rz = rz_new;
                }
                for i in 0..n {
                    u[i] += du[i];
                }
            }

            // Dual update & feasibility check
            c_mat
                .apply(&u, &mut cu)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            let mut max_viol = 0.0f64;
            for i in 0..m {
                let viol = (gap[i] - cu[i]).max(0.0);
                max_viol = max_viol.max(viol);
                lam[i] = (lam[i] + rho * (gap[i] - cu[i])).max(0.0);
            }

            // Exact radial safety scaling toward feasible origin u = 0 (since g <= 0):
            let mut scale = 1.0f64;
            for i in 0..m {
                if cu[i] < gap[i] && cu[i] < -1e-18 {
                    let s = (gap[i] / cu[i]).clamp(0.0, 1.0);
                    scale = scale.min(s);
                }
            }
            let u_safe: Vec<f64> = u.iter().map(|&v| v * scale).collect();

            // Truth-free Prager-Synge dual gap:
            // Primal J(u_safe) = 0.5 u_s^T K u_s - f^T u_s
            // Dual   D(u, lam) = -0.5 u^T K u + g^T lam - 0.5 ||r_dual||_{D_K^{-1}}^2
            let mut ku_s = vec![0.0; n];
            k_mat
                .apply(&u_safe, &mut ku_s)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            let j_primal: f64 = 0.5 * u_safe.iter().zip(&ku_s).map(|(a, b)| a * b).sum::<f64>()
                - f_rhs.iter().zip(&u_safe).map(|(a, b)| a * b).sum::<f64>();

            k_mat
                .apply(&u, &mut ku)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            c_mat
                .apply_transpose(&lam, &mut ct_v)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            let mut dual_res_e = 0.0f64;
            for i in 0..n {
                let r_d = ku[i] - f_rhs[i] - ct_v[i];
                dual_res_e += (r_d * r_d) / diag_k[i].max(1e-18);
            }
            let j_dual = -0.5 * u.iter().zip(&ku).map(|(a, b)| a * b).sum::<f64>()
                + gap.iter().zip(&lam).map(|(a, b)| a * b).sum::<f64>()
                - 0.5 * dual_res_e;
            let gap_rel = (2.0 * (j_primal - j_dual).max(0.0) / free_energy_scale).sqrt();

            if max_viol <= 1e-7 && gap_rel <= cfg.dual_gap_tol {
                c_mat
                    .apply(&u_safe, &mut cu)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                let safe_pen = cu
                    .iter()
                    .zip(gap)
                    .map(|(&cui, &gi)| (gi - cui).max(0.0))
                    .fold(0.0, f64::max);
                return Ok(ContactAlSsnSolution {
                    u_safe,
                    lambda: lam,
                    max_penetration: safe_pen,
                    dual_gap_rel: gap_rel,
                    outer_iters,
                    total_pcg_iters,
                    certified: true,
                });
            }
            if max_viol > 1e-6 {
                rho = (rho * cfg.rho_growth).min(cfg.max_rho * mean_k);
            }
        }

        // Final safe return even if outer_iters hit limit
        c_mat
            .apply(&u, &mut cu)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let mut scale = 1.0f64;
        for i in 0..m {
            if cu[i] < gap[i] && cu[i] < -1e-18 {
                scale = scale.min((gap[i] / cu[i]).clamp(0.0, 1.0));
            }
        }
        let u_safe: Vec<f64> = u.iter().map(|&v| v * scale).collect();
        c_mat
            .apply(&u_safe, &mut cu)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let safe_pen = cu
            .iter()
            .zip(gap)
            .map(|(&cui, &gi)| (gi - cui).max(0.0))
            .fold(0.0, f64::max);
        Ok(ContactAlSsnSolution {
            u_safe,
            lambda: lam,
            max_penetration: safe_pen,
            dual_gap_rel: 1.0,
            outer_iters,
            total_pcg_iters,
            certified: false,
        })
    }
}

/// Coupled 3-way Semiconductor Chip Exterior-GENERIC (`P + D + E`) simulation result:
/// Electrostatics (`P`) -> Contact-Thermodynamic Joule Heating -> Transient Thermal Diffusion (`D`)
/// -> Thermo-Mechanical Warpage (`E`), all over ONE Layer-0 [`CellComplex`].
#[derive(Clone, Debug)]
pub struct ChipMultiphysicsReport {
    pub voltage_drop_v: f64,
    pub kirchhoff_residual: f64,
    pub electrical_power_w: f64,
    pub joule_heat_w: f64,
    pub power_conservation_err: f64,
    pub peak_temp_k: f64,
    pub thermal_audit: EnergyEntropyAudit,
    pub max_warpage_m: f64,
    pub elasticity_residual: f64,
    pub temperature_k: Vec<f64>,
    pub joule_nodal_w: Vec<f64>,
    pub warpage_u: Vec<f64>,
}

/// Run a complete 3-way coupled `P + D + E` silicon-die + copper-trace chip simulation over one
/// [`CellComplex`], verifying Kirchhoff conservation, exact Joule power balance, transient thermal
/// energy/entropy balance, and thermo-mechanical bending warpage.
pub fn run_coupled_chip_pde(
    nx: usize,
    ny: usize,
    thermal_steps: usize,
    dt: f64,
    accel: &dyn PhysicsAccelerator,
    cache: &mut AmortizedDeflationCache,
) -> SimSolveResult<ChipMultiphysicsReport> {
    let hx = 1.0e-3;
    let hy = 1.0e-3;
    let complex = CellComplex::from_grid_2d(nx, ny, hx, hy)
        .map_err(|e| SimSolveError::InvalidInput(e.to_string()))?;
    complex
        .verify_de_rham_exactness()
        .map_err(|e| SimSolveError::InvalidInput(e.to_string()))?;
    let n0 = complex.n0;
    let n1 = complex.n1;

    // Serpentine copper trace mask on silicon substrate (58,000x electrical contrast).
    let is_copper = |idx: usize| -> bool {
        let i = idx % nx;
        let j = idx / nx;
        let band = j == ny / 3 || j == (2 * ny) / 3;
        let bridge = (i == nx - 2 && j >= ny / 3 && j <= (2 * ny) / 3)
            || (i == 1 && j >= ny / 3 && j <= (2 * ny) / 3);
        band || bridge
    };

    let mut sigma_edge = vec![0.0; n1];
    let mut k_th_edge = vec![0.0; n1];
    for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
        let cu = is_copper(u as usize) && is_copper(v as usize);
        // Copper vs doped silicon electrical & thermal conductivities.
        sigma_edge[e] = if cu { 5.8e4 } else { 1.0 };
        k_th_edge[e] = if cu { 400.0 } else { 148.0 };
    }
    let hs_base = HodgeStar::unit(&complex);
    let hs_elec = hs_base
        .with_scaled_star1(&sigma_edge)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let hs_therm = hs_base
        .with_scaled_star1(&k_th_edge)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;

    // 1. Electrostatics (P): d0^T star1^sigma d0 phi = I_ext
    let src_node = (ny / 3) * nx;
    let gnd_node = ((2 * ny) / 3) * nx + (nx - 1);
    let mut elec_free = vec![true; n0];
    elec_free[gnd_node] = false;
    let mut pin_gnd = vec![0.0; n0];
    pin_gnd[gnd_node] = 1.0;
    let k_elec = complex
        .assemble_laplacian_0(&hs_elec.star1, Some(&pin_gnd))
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let mut i_ext = vec![0.0; n0];
    let current_in = 10.0;
    i_ext[src_node] = current_in;

    let pos_f32: Vec<[f32; 3]> = complex
        .node_pos
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();
    let elec_prob = GenericLinearProblem {
        k_mat: k_elec.clone(),
        free_mask: elec_free.clone(),
        node_pos: pos_f32.clone(),
        cochain_grade: 0,
        axiom_mask: AxiomMask::POISSON,
    };
    let mut phi = vec![0.0; n0];
    let mut elec_cache = AmortizedDeflationCache::default();
    let mut elec_ctx = AmortizedSolveCtx {
        accel,
        cache: &mut elec_cache,
        v_null: &[],
        local_precond: None,
        tol: 1e-13,
        max_iters: 1500,
    };
    let (_, _) = elec_prob.solve_amortized(&i_ext, &mut phi, &mut elec_ctx)?;

    // Check Kirchhoff conservation on free nodes & exact Joule heating Q = <E, J>.
    let mut e_field = vec![0.0; n1];
    complex
        .grad_0(&phi, &mut e_field)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let mut j_flux = vec![0.0; n1];
    let mut joule_nodal_w = vec![0.0; n0];
    let mut joule_heat_w = 0.0;
    for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
        let je = hs_elec.star1[e] * e_field[e];
        j_flux[e] = je;
        let qe = e_field[e] * je; // >= 0 exact Contact-Thermodynamic dissipation
        joule_heat_w += qe;
        joule_nodal_w[u as usize] += 0.5 * qe;
        joule_nodal_w[v as usize] += 0.5 * qe;
    }
    let mut div_j = vec![0.0; n0];
    complex
        .d0
        .apply_transpose(&j_flux, &mut div_j)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let kirchhoff_residual = (0..n0)
        .filter(|&i| elec_free[i])
        .map(|i| (div_j[i] - i_ext[i]).abs())
        .fold(0.0, f64::max)
        / current_in;
    let voltage_drop_v = phi[src_node] - phi[gnd_node];
    let electrical_power_w = current_in * voltage_drop_v;
    let power_conservation_err =
        (electrical_power_w - joule_heat_w).abs() / electrical_power_w.abs().max(1e-12);

    // 2. Transient Heat Diffusion (D): (C_th/dt + d0^T star1^k d0 + h_conv) T^{n+1} = C_th/dt T^n + Q + h T_amb
    let t_amb = 298.15;
    let c_th = 1.6e-2;
    let h_conv = 2.0;
    let diag_th: Vec<f64> = vec![c_th / dt + h_conv; n0];
    let k_therm = complex
        .assemble_laplacian_0(&hs_therm.star1, Some(&diag_th))
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let therm_prob = GenericLinearProblem {
        k_mat: k_therm.clone(),
        free_mask: vec![true; n0],
        node_pos: pos_f32.clone(),
        cochain_grade: 0,
        axiom_mask: AxiomMask::DIFFUSION,
    };
    let mut delta_t = vec![0.0; n0];
    let mut last_audit = EnergyEntropyAudit::default();
    let mut min_s_prod = f64::INFINITY;
    let v_null_const = vec![vec![1.0; n0]];
    let mut therm_ctx = AmortizedSolveCtx {
        accel,
        cache,
        v_null: &v_null_const,
        local_precond: None,
        tol: 1e-14,
        max_iters: 1000,
    };

    for _ in 0..thermal_steps.max(1) {
        let e_before: f64 = delta_t.iter().map(|&d| c_th * d).sum();
        let rhs: Vec<f64> = (0..n0)
            .map(|i| (c_th / dt) * delta_t[i] + joule_nodal_w[i])
            .collect();
        let mut dt_next = vec![0.0; n0];
        let (iters, rel_res) = therm_prob.solve_amortized(&rhs, &mut dt_next, &mut therm_ctx)?;
        let e_after: f64 = dt_next.iter().map(|&d| c_th * d).sum();
        let convective_loss: f64 = dt_next.iter().map(|&d| dt * h_conv * d).sum();
        let external_heat: f64 = joule_nodal_w.iter().map(|&q| dt * q).sum();
        // Exact discrete conduction entropy production: sum_e k_e (dT_v - dT_u)^2 / (T_u T_v) + Q / T >= 0
        let mut grad_t = vec![0.0; n1];
        complex
            .grad_0(&dt_next, &mut grad_t)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let mut s_prod = 0.0;
        for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
            let tu = (t_amb + dt_next[u as usize]).max(1.0);
            let tv = (t_amb + dt_next[v as usize]).max(1.0);
            s_prod += hs_therm.star1[e] * grad_t[e] * grad_t[e] / (tu * tv);
        }
        for i in 0..n0 {
            s_prod += joule_nodal_w[i].max(0.0) / (t_amb + dt_next[i]).max(1.0);
        }
        min_s_prod = min_s_prod.min(s_prod);
        last_audit = EnergyEntropyAudit {
            energy_before: e_before,
            energy_after: e_after,
            dissipated: convective_loss,
            external_work: external_heat,
            balance_residual: ((e_after - e_before) + convective_loss - external_heat).abs(),
            min_entropy_production: min_s_prod,
            pcg_iters: iters,
            converged: rel_res <= 1e-12,
        };
        delta_t = dt_next;
    }
    let temp: Vec<f64> = delta_t.iter().map(|&d| t_amb + d).collect();

    // 3. Thermo-mechanical warpage (E): clamped-edge plate stiffness K_E u = f_th(alpha * dT)
    let mut mech_free = vec![true; n0];
    let mut mech_pin = vec![0.0; n0];
    for j in 0..ny {
        for i in 0..nx {
            if i == 0 || j == 0 {
                let id = j * nx + i;
                mech_free[id] = false;
                mech_pin[id] = 1.0;
            }
        }
    }
    let stiff_edge: Vec<f64> = complex
        .edge_nodes
        .iter()
        .map(|&[u, v]| {
            if is_copper(u as usize) && is_copper(v as usize) {
                1.2e5
            } else {
                1.6e5
            }
        })
        .collect();
    let k_mech = complex
        .assemble_laplacian_0(&stiff_edge, Some(&mech_pin))
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let f_th: Vec<f64> = (0..n0)
        .map(|i| {
            let cte = if is_copper(i) { 16.5e-6 } else { 2.6e-6 };
            if mech_free[i] {
                1.0e3 * cte * (temp[i] - t_amb)
            } else {
                0.0
            }
        })
        .collect();
    let mech_prob = GenericLinearProblem {
        k_mat: k_mech,
        free_mask: mech_free,
        node_pos: pos_f32,
        cochain_grade: 0,
        axiom_mask: AxiomMask::CHIP_PDE,
    };
    let mut warpage_u = vec![0.0; n0];
    let mut mech_cache = AmortizedDeflationCache::default();
    let mut mech_ctx = AmortizedSolveCtx {
        accel,
        cache: &mut mech_cache,
        v_null: &[],
        local_precond: None,
        tol: 1e-13,
        max_iters: 1500,
    };
    let (_, elasticity_residual) =
        mech_prob.solve_amortized(&f_th, &mut warpage_u, &mut mech_ctx)?;

    let peak_temp_k = temp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let max_warpage_m = warpage_u.iter().map(|v| v.abs()).fold(0.0, f64::max);

    Ok(ChipMultiphysicsReport {
        voltage_drop_v,
        kirchhoff_residual,
        electrical_power_w,
        joule_heat_w,
        power_conservation_err,
        peak_temp_k,
        thermal_audit: last_audit,
        max_warpage_m,
        elasticity_residual,
        temperature_k: temp,
        joule_nodal_w,
        warpage_u,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::ZeroModelAccelerator;

    #[test]
    fn coupled_chip_pde_conserves_kirchhoff_power_heat_and_entropy_to_1e_12() {
        let mut cache = AmortizedDeflationCache::default();
        let rep = run_coupled_chip_pde(12, 12, 8, 0.05, &ZeroModelAccelerator, &mut cache)
            .expect("chip P+D+E");
        assert!(rep.voltage_drop_v > 0.0);
        assert!(
            rep.kirchhoff_residual < 1e-11,
            "Kirchhoff residual: {}",
            rep.kirchhoff_residual
        );
        assert!(
            rep.power_conservation_err < 1e-11,
            "Power conservation err: {}",
            rep.power_conservation_err
        );
        assert!(
            rep.thermal_audit.is_exact(1e-11),
            "Thermal audit failed: {:?}",
            rep.thermal_audit
        );
        assert!(rep.thermal_audit.min_entropy_production >= 0.0);
        assert!(rep.peak_temp_k > 298.15);
        assert!(rep.max_warpage_m > 0.0);
        assert!(rep.elasticity_residual < 1e-12);
        // Amortized deflation cache was built ONCE and reused across all 7 subsequent thermal steps!
        assert_eq!(cache.builds, 1);
        assert_eq!(cache.hits, 7);
    }

    #[test]
    fn matrix_free_contact_al_ssn_certifies_zero_penetration_and_sub_1_percent_dual_gap() {
        let n = 16;
        let c = CellComplex::from_grid_2d(4, 4, 1.0, 1.0).expect("grid");
        let hs = HodgeStar::unit(&c);
        let mass = vec![2.0; n];
        let k = c.assemble_laplacian_0(&hs.star1, Some(&mass)).expect("K");
        // Push all DOFs downward past floor g = -0.15
        let f = vec![-1.2; n];
        let mut c_trip = Vec::new();
        let mut gap = Vec::new();
        for i in 0..n {
            c_trip.push((i, i, 1.0));
            gap.push(-0.15);
        }
        let c_mat = CsrMatrix::from_triplets(n, n, &c_trip).expect("C");
        let sol = MatrixFreeContactAlSsn::solve(
            &k,
            &f,
            &c_mat,
            &gap,
            None,
            ContactAlSsnConfig::default(),
        )
        .expect("AL-SSN");
        assert!(sol.certified, "dual_gap={}", sol.dual_gap_rel);
        assert!(sol.max_penetration <= 1e-12, "pen={}", sol.max_penetration);
        assert!(sol.dual_gap_rel < 0.01, "dual_gap={}", sol.dual_gap_rel);
        assert!(sol.u_safe.iter().all(|&u| u >= -0.15 - 1e-12));
    }

    #[test]
    fn generic_ift_adjoint_reuses_forward_amortized_deflation_cache_and_matches_fd() {
        let c = CellComplex::from_grid_2d(6, 6, 1.0, 1.0).expect("grid");
        let hs = HodgeStar::unit(&c);
        let n = c.n0;
        let k = c
            .assemble_laplacian_0(&hs.star1, Some(&vec![0.5; n]))
            .expect("K");
        let prob = GenericLinearProblem {
            k_mat: k,
            free_mask: vec![true; n],
            node_pos: c
                .node_pos
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::POISSON,
        };
        let mut rhs: Vec<f64> = (0..n).map(|i| if i == 14 { 5.0 } else { 0.2 }).collect();
        let mut u = vec![0.0; n];
        let mut cache = AmortizedDeflationCache::default();
        let v_null = vec![vec![1.0; n]];
        let mut ctx = AmortizedSolveCtx {
            accel: &ZeroModelAccelerator,
            cache: &mut cache,
            v_null: &v_null,
            local_precond: None,
            tol: 1e-12,
            max_iters: 400,
        };
        prob.solve_amortized(&rhs, &mut u, &mut ctx).expect("fwd");
        assert_eq!(ctx.cache.builds, 1);

        // Loss L = 0.5 * ||u||^2 => dL/du = u, dL/drhs = lambda
        let (lam, _, res) = prob.solve_ift_adjoint(&u, &mut ctx).expect("adj");
        assert!(res < 1e-11);
        assert_eq!(
            ctx.cache.builds, 1,
            "adjoint must reuse cached deflation basis"
        );
        assert_eq!(ctx.cache.hits, 1);

        // Finite-difference check on entry 14
        let eps = 1e-6;
        rhs[14] += eps;
        let mut u_p = vec![0.0; n];
        ctx.tol = 1e-13;
        prob.solve_amortized(&rhs, &mut u_p, &mut ctx).expect("p");
        rhs[14] -= 2.0 * eps;
        let mut u_m = vec![0.0; n];
        prob.solve_amortized(&rhs, &mut u_m, &mut ctx).expect("m");
        let loss = |v: &[f64]| 0.5 * v.iter().map(|x| x * x).sum::<f64>();
        let fd = (loss(&u_p) - loss(&u_m)) / (2.0 * eps);
        assert!(
            (lam[14] - fd).abs() / fd.abs().max(1.0) < 1e-7,
            "IFT adjoint mismatch: adj={} fd={}",
            lam[14],
            fd
        );
    }
}
