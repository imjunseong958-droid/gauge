//! Unified Exterior-GENERIC Integrator, Matrix-Free Semismooth Newton / Augmented Lagrangian
//! Contact Solver (`MatrixFreeContactAlSsn`), Amortized IFT Adjoint Hook, and Coupled Multi-Physics
//! Chip (`P + D + E`) Pipeline built on Layer-0 [`kerf_geom::dec::CellComplex`].

mod contact_ssn;

pub use contact_ssn::{
    ContactAlSsnConfig, ContactAlSsnSolution, ContactDeflationCtx, MatrixFreeContactAlSsn,
};

use std::sync::Arc;

use kerf_geom::dec::{CellComplex, CochainGrade, CsrMatrix, HodgeStar};

use super::atoms::{AtomCochainField, AtomDiracPort, AtomPortLaw, AtomPortLawKind, AtomStorage};
use super::hodge::HodgeAuxPreconditioner;
use crate::accel::{
    assemble_spd_port_hamiltonian, AmortizedDeflationCache, AxiomMask, BnnDeflatedOperator,
    DeflationBasis, DimensionlessOperatorSpec, DiracSchurConfig, LanczosRitzCertificate,
    OwnedBnnDeflatedOperator, PhysicsAccelerator, SimSolveError, SimSolveResult,
    SkewDiracGmresResult, SkewDiracSolveConfig, SpdOperator, SubsystemDeflation,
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
            }
            u_out[i] = 0.0;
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
        let (iters, rel_res) = crate::accel::solve_csr_pcg_adelic_guarded(
            &self.k_mat,
            &eff_rhs,
            u_out,
            &spec,
            ctx.accel,
            ctx.cache,
            (ctx.v_null, ctx.local_precond, ctx.tol, ctx.max_iters),
        )?;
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

/// Convergence and spectral certification telemetry for zero-shot Dirac-Schur coupled SPD solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledDiracSchurReport {
    pub pcg_iters: usize,
    pub rel_res: f64,
    pub basis_rank: usize,
    pub ritz_cert: LanczosRitzCertificate,
}

/// Interface specification for a zero-shot SPD Port-Hamiltonian coupled solve:
/// $\mathcal{K}_{\text{sym}} = \operatorname{blkdiag}(A, C) + \gamma [B_A^\top; -B_C^\top][B_A, -B_C]$.
pub struct CoupledSpdInterface<'a> {
    pub b_a: &'a CsrMatrix,
    pub b_c: &'a CsrMatrix,
    pub gamma: f64,
    pub dirac_cfg: DiracSchurConfig,
    pub tol: f64,
    pub max_iters: usize,
}

/// Solve an SPD Port-Hamiltonian coupled system across two standalone [`GenericLinearProblem`]
/// subsystems using zero-shot Dirac-Schur deflation composition
/// ([`DeflationBasis::compose_dirac_schur_spd`]) from standalone subsystem bases (`basis_a`,
/// `basis_c`) with zero coupled retraining.
pub fn solve_coupled_dirac_schur_spd(
    prob_a: &GenericLinearProblem,
    basis_a: &DeflationBasis,
    prob_c: &GenericLinearProblem,
    basis_c: &DeflationBasis,
    rhs: (&[f64], &[f64]),
    iface: &CoupledSpdInterface<'_>,
) -> SimSolveResult<(Vec<f64>, Vec<f64>, CoupledDiracSchurReport)> {
    let (rhs_a, rhs_c) = rhs;
    let na = prob_a.k_mat.n_rows;
    let nc = prob_c.k_mat.n_rows;
    if rhs_a.len() != na || rhs_c.len() != nc {
        return Err(SimSolveError::InvalidInput(
            "solve_coupled_dirac_schur_spd RHS length mismatch".to_owned(),
        ));
    }
    let spec_a = prob_a.to_dimensionless_spec()?;
    let spec_c = prob_c.to_dimensionless_spec()?;
    let k_coupled = assemble_spd_port_hamiltonian(
        &prob_a.k_mat,
        &prob_c.k_mat,
        iface.b_a,
        iface.b_c,
        iface.gamma,
    )?;
    let mut node_pos = Vec::with_capacity(na + nc);
    node_pos.extend_from_slice(&spec_a.node_pos);
    node_pos.extend_from_slice(&spec_c.node_pos);
    let mut free_mask = Vec::with_capacity(na + nc);
    free_mask.extend_from_slice(&spec_a.free_mask);
    free_mask.extend_from_slice(&spec_c.free_mask);

    let op_coupled = DimensionlessOperatorSpec::from_csr(
        &k_coupled,
        node_pos,
        free_mask.clone(),
        prob_a.cochain_grade,
        prob_a.axiom_mask | prob_c.axiom_mask,
    )?;
    let v_ds = DeflationBasis::compose_dirac_schur_spd(
        &op_coupled,
        SubsystemDeflation {
            op: &spec_a,
            basis: basis_a,
        },
        SubsystemDeflation {
            op: &spec_c,
            basis: basis_c,
        },
        iface.b_a,
        iface.b_c,
        iface.dirac_cfg,
    )?;
    let mut rhs_coupled = Vec::with_capacity(na + nc);
    rhs_coupled.extend_from_slice(rhs_a);
    rhs_coupled.extend_from_slice(rhs_c);
    let mut x_coupled = vec![0.0f64; na + nc];
    let bnn = BnnDeflatedOperator::new(&op_coupled, &v_ds, None, true);
    let (pcg_iters, rel_res, ritz_cert) = crate::accel::solve_csr_pcg_certified_adelic_guarded(
        &k_coupled,
        &rhs_coupled,
        &mut x_coupled,
        Some(&bnn),
        None,
        Some(&free_mask),
        (iface.tol, iface.max_iters),
    )?;
    let x_c = x_coupled.split_off(na);
    Ok((
        x_coupled,
        x_c,
        CoupledDiracSchurReport {
            pcg_iters,
            rel_res,
            basis_rank: v_ds.rank,
            ritz_cert,
        },
    ))
}

/// Solve a 2-way skew-Dirac Port-Hamiltonian coupled system
/// $\begin{pmatrix} A & B^\top \\ -B & C \end{pmatrix}\begin{pmatrix} x_A \\ x_C \end{pmatrix}
///   = \begin{pmatrix} f_A \\ f_C \end{pmatrix}$
/// wired through an [`AtomDiracPort`] using zero-shot Dirac-Schur right-deflated GMRES from
/// standalone subsystem bases (`basis_a`, `basis_c`) without coupled retraining.
pub fn solve_coupled_dirac_port_skew(
    prob_a: &GenericLinearProblem,
    basis_a: &DeflationBasis,
    prob_c: &GenericLinearProblem,
    basis_c: &DeflationBasis,
    dirac_port: &AtomDiracPort,
    rhs: (&[f64], &[f64]),
    cfg: SkewDiracSolveConfig,
) -> SimSolveResult<(Vec<f64>, Vec<f64>, SkewDiracGmresResult)> {
    let (rhs_a, rhs_c) = rhs;
    let na = prob_a.k_mat.n_rows;
    let nc = prob_c.k_mat.n_rows;
    if rhs_a.len() != na || rhs_c.len() != nc {
        return Err(SimSolveError::InvalidInput(
            "solve_coupled_dirac_port_skew RHS length mismatch".to_owned(),
        ));
    }
    let spec_a = prob_a.to_dimensionless_spec()?;
    let spec_c = prob_c.to_dimensionless_spec()?;
    let solver = dirac_port.build_skew_dirac_solver(
        &prob_a.k_mat,
        SubsystemDeflation {
            op: &spec_a,
            basis: basis_a,
        },
        &prob_c.k_mat,
        SubsystemDeflation {
            op: &spec_c,
            basis: basis_c,
        },
        cfg.dirac,
    )?;
    let mut x_a = vec![0.0f64; na];
    let mut x_c = vec![0.0f64; nc];
    let res = solver.solve(rhs_a, rhs_c, &mut x_a, &mut x_c, cfg.tol, cfg.max_iters)?;
    Ok((x_a, x_c, res))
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

/// Zero-shot Dirac-Schur coupled chip report bundling:
/// 1. Dual-die SPD Port-Hamiltonian thermal interface coupling (`spd_report`), and
/// 2. Monolithic 2-way Skew-Dirac thermo-mechanical (`E <-> D`) coupling (`skew_report`).
#[derive(Clone, Debug)]
pub struct ChipDiracCoupledReport {
    pub spd_report: CoupledDiracSchurReport,
    pub skew_report: SkewDiracGmresResult,
    pub die_a_temp_delta: Vec<f64>,
    pub die_c_temp_delta: Vec<f64>,
    pub thermo_mech_u: Vec<f64>,
    pub thermo_mech_dt: Vec<f64>,
}

/// Assemble the exact $SO(2)$-rotation-invariant 2D Constant-Strain Triangle (CST) volumetric
/// divergence coupling matrix $B_{\text{div}} \in \mathbb{R}^{n_0 \times 2 n_0}$ integrating
/// $\int_T c_T\, N_b\, \operatorname{tr}(\varepsilon(u))\, dA = \frac{c_T |T|}{3} \sum_{a=0}^{2}
/// (\partial_x N_a\, u_{x,a} + \partial_y N_a\, u_{y,a})$ across all triangles.
pub fn assemble_cst_volumetric_divergence_2d(
    node_pos: &[[f64; 2]],
    triangles: &[[usize; 3]],
    tri_coupling: &[f64],
    mech_free: &[bool],
) -> SimSolveResult<CsrMatrix> {
    let n0 = node_pos.len();
    if triangles.len() != tri_coupling.len() || mech_free.len() != 2 * n0 {
        return Err(SimSolveError::InvalidInput(
            "assemble_cst_volumetric_divergence_2d dimension mismatch".to_owned(),
        ));
    }
    let mut triplets = Vec::with_capacity(triangles.len() * 18);
    for (nodes, &coeff) in triangles.iter().zip(tri_coupling) {
        if nodes.iter().any(|&v| v >= n0) || !coeff.is_finite() {
            return Err(SimSolveError::InvalidInput(
                "assemble_cst_volumetric_divergence_2d invalid triangle or coupling".to_owned(),
            ));
        }
        let (p0, p1, p2) = (node_pos[nodes[0]], node_pos[nodes[1]], node_pos[nodes[2]]);
        let twice_area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        if twice_area.abs() <= 1e-24 {
            continue;
        }
        let inv_2a = 1.0 / twice_area;
        let gx = [
            (p1[1] - p2[1]) * inv_2a,
            (p2[1] - p0[1]) * inv_2a,
            (p0[1] - p1[1]) * inv_2a,
        ];
        let gy = [
            (p2[0] - p1[0]) * inv_2a,
            (p0[0] - p2[0]) * inv_2a,
            (p1[0] - p0[0]) * inv_2a,
        ];
        let w = coeff * (0.5 * twice_area.abs()) / 3.0;
        for &row in nodes {
            for a in 0..3 {
                let (cx, cy) = (2 * nodes[a], 2 * nodes[a] + 1);
                if mech_free[cx] && gx[a] != 0.0 {
                    triplets.push((row, cx, w * gx[a]));
                }
                if mech_free[cy] && gy[a] != 0.0 {
                    triplets.push((row, cy, w * gy[a]));
                }
            }
        }
    }
    CsrMatrix::from_triplets(n0, 2 * n0, &triplets)
        .map_err(|e| SimSolveError::Backend(e.to_string()))
}

/// Run zero-shot Dirac-Schur coupled chip multiphysics solves using standalone subsystem bases
/// (`D` upper die / `D` lower interposer for SPD interface coupling, and standalone `E` / `D`
/// bases for 2-way Skew-Dirac thermo-mechanical coupling) with zero coupled retraining.
pub fn run_coupled_chip_dirac_schur(
    nx: usize,
    ny: usize,
    interface_gamma: f64,
    accel: &dyn PhysicsAccelerator,
    dirac_cfg: DiracSchurConfig,
) -> SimSolveResult<ChipDiracCoupledReport> {
    let (hx, hy, hz) = (1.0e-3, 1.0e-3, 5.0e-4);
    let complex = CellComplex::from_grid_2d(nx, ny, hx, hy)
        .map_err(|e| SimSolveError::InvalidInput(e.to_string()))?;
    let (n0, n1) = (complex.n0, complex.n1);
    let is_copper = |idx: usize| -> bool {
        let (i, j) = (idx % nx, idx / nx);
        let band = j == ny / 3 || j == (2 * ny) / 3;
        let bridge = (i == nx - 2 || i == 1) && j >= ny / 3 && j <= (2 * ny) / 3;
        band || bridge
    };
    let pos_f32: Vec<[f32; 3]> = complex
        .node_pos
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();

    // Subsystem A (high-contrast copper-trace upper die) & Subsystem C (silicon interposer).
    let mut k_a_edge = vec![1.0; n1];
    let mut k_c_edge = vec![1.0; n1];
    for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
        let cu = is_copper(u as usize) && is_copper(v as usize);
        k_a_edge[e] = if cu { 1.0e3 } else { 1.0 };
        k_c_edge[e] = if (u as usize % nx) >= nx / 2 {
            1.0e2
        } else {
            1.0
        };
    }
    let hs_unit = HodgeStar::unit(&complex);
    let hs_a = hs_unit
        .with_scaled_star1(&k_a_edge)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let hs_c = hs_unit
        .with_scaled_star1(&k_c_edge)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let k_a = complex
        .assemble_laplacian_0(&hs_a.star1, Some(&vec![0.1; n0]))
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let k_c = complex
        .assemble_laplacian_0(&hs_c.star1, Some(&vec![0.1; n0]))
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;

    let prob_a = GenericLinearProblem {
        k_mat: k_a,
        free_mask: vec![true; n0],
        node_pos: pos_f32.clone(),
        cochain_grade: 0,
        axiom_mask: AxiomMask::DIFFUSION,
    };
    let prob_c = GenericLinearProblem {
        k_mat: k_c,
        free_mask: vec![true; n0],
        node_pos: pos_f32.clone(),
        cochain_grade: 0,
        axiom_mask: AxiomMask::DIFFUSION,
    };

    // Standalone subsystem bases V_A, V_C built independently (zero coupled retraining).
    let spec_a = prob_a.to_dimensionless_spec()?;
    let spec_c = prob_c.to_dimensionless_spec()?;
    let mut cache_a = AmortizedDeflationCache::default();
    let mut cache_c = AmortizedDeflationCache::default();
    let v_null_scalar = vec![vec![1.0; n0]];
    let basis_a = cache_a
        .get_or_build(&spec_a, accel, &v_null_scalar)
        .cloned()
        .ok_or_else(|| SimSolveError::Backend("failed to build standalone basis_a".to_owned()))?;
    let basis_c = cache_c
        .get_or_build(&spec_c, accel, &v_null_scalar)
        .cloned()
        .ok_or_else(|| SimSolveError::Backend("failed to build standalone basis_c".to_owned()))?;

    // Bonding interface along central copper-trace bridge nodes.
    let mut b_trip = Vec::new();
    let mut n_if = 0usize;
    for j in (ny / 4)..=((3 * ny) / 4) {
        let idx = j * nx + (nx / 2);
        b_trip.push((n_if, idx, 1.0));
        n_if += 1;
    }
    let b_if = CsrMatrix::from_triplets(n_if, n0, &b_trip)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let rhs_a: Vec<f64> = (0..n0)
        .map(|i| if is_copper(i) { 2.0 } else { 0.1 })
        .collect();
    let rhs_c = vec![-0.2; n0];
    let (die_a_temp_delta, die_c_temp_delta, spd_report) = solve_coupled_dirac_schur_spd(
        &prob_a,
        &basis_a,
        &prob_c,
        &basis_c,
        (&rhs_a, &rhs_c),
        &CoupledSpdInterface {
            b_a: &b_if,
            b_c: &b_if,
            gamma: interface_gamma,
            dirac_cfg,
            tol: 1e-10,
            max_iters: 500,
        },
    )?;

    // 2-way Skew-Dirac thermo-mechanical coupling between elasticity (E) and thermal (D).
    let mut mech_free = vec![true; 2 * n0];
    for j in 0..ny {
        for i in 0..nx {
            if i == 0 || j == 0 {
                let id = j * nx + i;
                mech_free[2 * id] = false;
                mech_free[2 * id + 1] = false;
            }
        }
    }
    let unit_dt = vec![1.0; n0];
    let (k_mech_raw, f_th_raw) = super::hodge::assemble_plane_stress_cst_2d(
        (nx, ny),
        (hx, hy, hz),
        &is_copper,
        &unit_dt,
        &mech_free,
    )?;
    // Normalize elasticity stiffness scale to O(1) for coupled dimensionless thermo-elastic port.
    let mech_scale = (k_mech_raw.diagonal().iter().sum::<f64>() / (2 * n0).max(1) as f64).max(1.0);
    let mut k_mech = k_mech_raw;
    for v in &mut k_mech.vals {
        *v /= mech_scale;
    }
    let f_mech: Vec<f64> = f_th_raw.iter().map(|&f| f / mech_scale).collect();
    let pos_2d: Vec<[f32; 3]> = pos_f32.iter().flat_map(|&p| [p, p]).collect();
    let mech_prob = GenericLinearProblem {
        k_mat: k_mech,
        free_mask: mech_free.clone(),
        node_pos: pos_2d,
        cochain_grade: 0,
        axiom_mask: AxiomMask::ELASTICITY,
    };
    let spec_e = mech_prob.to_dimensionless_spec()?;
    let mut cache_e = AmortizedDeflationCache::default();
    let v_null_e = vec![
        (0..2 * n0)
            .map(|d| if d % 2 == 0 { 1.0 } else { 0.0 })
            .collect(),
        (0..2 * n0)
            .map(|d| if d % 2 == 1 { 1.0 } else { 0.0 })
            .collect(),
    ];
    let basis_e = cache_e
        .get_or_build(&spec_e, accel, &v_null_e)
        .cloned()
        .ok_or_else(|| SimSolveError::Backend("failed to build standalone basis_e".to_owned()))?;

    // Exact rotation-invariant 2D CST volumetric divergence coupling B_div (n0 x 2*n0)
    // integrating hz * (E * alpha / (1 - nu)) * N_b * (d_x u_x + d_y u_y) over each triangle.
    let node_pos_2d: Vec<[f64; 2]> = complex.node_pos.iter().map(|p| [p[0], p[1]]).collect();
    let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
    let mut tri_coupling = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
    for j in 0..(ny - 1) {
        for i in 0..(nx - 1) {
            let q = [
                j * nx + i,
                j * nx + i + 1,
                (j + 1) * nx + i,
                (j + 1) * nx + i + 1,
            ];
            for nodes in [[q[0], q[1], q[3]], [q[0], q[3], q[2]]] {
                let cu_frac = nodes.iter().filter(|&&v| is_copper(v)).count() as f64 / 3.0;
                let e_mod = 1.6e11 * (1.0 - cu_frac) + 1.2e11 * cu_frac;
                let nu = 0.22 * (1.0 - cu_frac) + 0.34 * cu_frac;
                let alpha = 2.6e-6 * (1.0 - cu_frac) + 16.5e-6 * cu_frac;
                tris.push(nodes);
                tri_coupling.push(hz * e_mod * alpha / (1.0 - nu));
            }
        }
    }
    let te_port = AtomDiracPort {
        name: "chip_thermo_elastic_dirac".to_owned(),
        subsystem_a: 0,
        subsystem_b: 1,
        coupling_b: assemble_cst_volumetric_divergence_2d(
            &node_pos_2d,
            &tris,
            &tri_coupling,
            &mech_free,
        )?,
    };
    let (thermo_mech_u, thermo_mech_dt, skew_report) = solve_coupled_dirac_port_skew(
        &mech_prob,
        &basis_e,
        &prob_a,
        &basis_a,
        &te_port,
        (&f_mech, &rhs_a),
        SkewDiracSolveConfig {
            dirac: dirac_cfg,
            tol: 1e-9,
            max_iters: 250,
            restart: 60,
        },
    )?;

    Ok(ChipDiracCoupledReport {
        spd_report,
        skew_report,
        die_a_temp_delta,
        die_c_temp_delta,
        thermo_mech_u,
        thermo_mech_dt,
    })
}

/// Run a complete 3-way coupled `P + D + E` silicon-die + copper-trace chip simulation over one
/// [`CellComplex`] wired through [`AtomStorage`], [`AtomCochainField`], [`AtomPortLaw`], and
/// [`AtomDiracPort`], verifying Kirchhoff conservation, exact Joule power balance, transient
/// thermal energy/entropy balance, and genuine 2D plane-stress CST thermo-elastic warpage (`2*n0` DOFs).
pub fn run_coupled_chip_pde(
    nx: usize,
    ny: usize,
    thermal_steps: usize,
    dt: f64,
    accel: &dyn PhysicsAccelerator,
    cache: &mut AmortizedDeflationCache,
) -> SimSolveResult<ChipMultiphysicsReport> {
    let (hx, hy, hz) = (1.0e-3, 1.0e-3, 5.0e-4);
    let complex = CellComplex::from_grid_2d(nx, ny, hx, hy)
        .map_err(|e| SimSolveError::InvalidInput(e.to_string()))?;
    complex
        .verify_de_rham_exactness()
        .map_err(|e| SimSolveError::InvalidInput(e.to_string()))?;
    let (n0, n1) = (complex.n0, complex.n1);

    // Serpentine copper trace mask on silicon substrate (58,000x electrical contrast).
    let is_copper = |idx: usize| -> bool {
        let (i, j) = (idx % nx, idx / nx);
        let band = j == ny / 3 || j == (2 * ny) / 3;
        let bridge = (i == nx - 2 || i == 1) && j >= ny / 3 && j <= (2 * ny) / 3;
        band || bridge
    };

    let mut sigma_edge = vec![0.0; n1];
    let mut k_th_edge = vec![0.0; n1];
    for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
        let cu = is_copper(u as usize) && is_copper(v as usize);
        sigma_edge[e] = if cu { 5.8e7 } else { 1.0e3 };
        k_th_edge[e] = if cu { 400.0 } else { 148.0 };
    }
    let hs_base = HodgeStar::from_uniform_grid(&complex, hx, hy, hz);
    let hs_elec = hs_base
        .with_scaled_star1(&sigma_edge)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let hs_therm = hs_base
        .with_scaled_star1(&k_th_edge)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;

    // 1. Electrostatics (P): d0^T star1^sigma d0 phi = I_ext via AtomCochainField + AtomDiracPort + AtomPortLaw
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
        k_mat: k_elec,
        free_mask: elec_free.clone(),
        node_pos: pos_f32.clone(),
        cochain_grade: 0,
        axiom_mask: AxiomMask::POISSON,
    };
    let mut phi_atom =
        AtomCochainField::zeros("phi_elec", CochainGrade::Zero, hs_base.star0.clone());
    let mut elec_ctx = AmortizedSolveCtx {
        accel,
        cache,
        v_null: &[],
        local_precond: None,
        tol: 1e-13,
        max_iters: 1500,
    };
    let (_, _) = elec_prob.solve_amortized(&i_ext, &mut phi_atom.field.values, &mut elec_ctx)?;

    let mut e_atom = AtomCochainField::zeros("e_field", CochainGrade::One, hs_elec.star1.clone());
    complex
        .grad_0(&phi_atom.field.values, &mut e_atom.field.values)
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let ohmic_port = AtomPortLaw {
        kind: AtomPortLawKind::LinearConductance {
            conductance: hs_elec.star1.clone(),
        },
        thermal_target: Some(0),
    };
    let (j_flux, joule_heat_w) = ohmic_port.eval_dissipation(&e_atom.field.values);
    let mut joule_nodal_w = vec![0.0; n0];
    for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
        let qe = e_atom.field.values[e] * j_flux[e];
        joule_nodal_w[u as usize] += 0.5 * qe;
        joule_nodal_w[v as usize] += 0.5 * qe;
    }
    let coboundary_port = AtomDiracPort {
        name: "dec_d0_kirchhoff".to_owned(),
        subsystem_a: 0,
        subsystem_b: 1,
        coupling_b: complex.d0.clone(),
    };
    let mut div_j = vec![0.0; n0];
    let mut neg_e_check = vec![0.0; n1];
    let dirac_balance = coboundary_port
        .apply_power_conserving(
            &phi_atom.field.values,
            &j_flux,
            &mut div_j,
            &mut neg_e_check,
        )
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let kirchhoff_residual = (0..n0)
        .filter(|&i| elec_free[i])
        .map(|i| (div_j[i] - i_ext[i]).abs())
        .fold(0.0, f64::max)
        / current_in;
    let voltage_drop_v = phi_atom.field.values[src_node] - phi_atom.field.values[gnd_node];
    let electrical_power_w = current_in * voltage_drop_v;
    let power_conservation_err = ((electrical_power_w - joule_heat_w).abs() + dirac_balance)
        / electrical_power_w.abs().max(1e-12);

    // 2. Transient Heat Diffusion (D) backed by AtomStorage::ThermalReservoir
    let t_amb = 298.15;
    let c_th_node: Vec<f64> = hs_base.star0.iter().map(|&vol| 1.63e6 * vol).collect();
    let h_conv = 500.0 * hx * hy;
    let diag_th: Vec<f64> = c_th_node.iter().map(|&c| c / dt + h_conv).collect();
    let k_therm = complex
        .assemble_laplacian_0(&hs_therm.star1, Some(&diag_th))
        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
    let therm_prob = GenericLinearProblem {
        k_mat: k_therm,
        free_mask: vec![true; n0],
        node_pos: pos_f32.clone(),
        cochain_grade: 0,
        axiom_mask: AxiomMask::DIFFUSION,
    };
    let mut reservoir = AtomStorage::ThermalReservoir {
        heat_capacity: c_th_node.clone(),
        temperature_k: vec![t_amb; n0],
        ambient_k: t_amb,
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
        let e_before = reservoir.energy();
        let rhs: Vec<f64> = (0..n0)
            .map(|i| (c_th_node[i] / dt) * delta_t[i] + joule_nodal_w[i])
            .collect();
        let mut dt_next = vec![0.0; n0];
        let (iters, rel_res) = therm_prob.solve_amortized(&rhs, &mut dt_next, &mut therm_ctx)?;
        let temps_next: Vec<f64> = dt_next.iter().map(|&d| t_amb + d).collect();
        if let AtomStorage::ThermalReservoir { temperature_k, .. } = &mut reservoir {
            temperature_k.copy_from_slice(&temps_next);
        }
        let e_after = reservoir.energy();
        let convective_loss: f64 = dt_next.iter().map(|&d| dt * h_conv * d).sum();
        let external_heat: f64 = joule_nodal_w.iter().map(|&q| dt * q).sum();
        let mut grad_t = vec![0.0; n1];
        complex
            .grad_0(&dt_next, &mut grad_t)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let mut s_prod = AtomPortLaw::entropy_production(&joule_nodal_w, &temps_next);
        for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
            let (tu, tv) = (
                temps_next[u as usize].max(1.0),
                temps_next[v as usize].max(1.0),
            );
            s_prod += hs_therm.star1[e] * grad_t[e] * grad_t[e] / (tu * tv);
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

    // 3. Genuine 2D Plane-Stress CST Thermo-Mechanical Elasticity (E): 2 DOFs/node [u_x, u_y]
    let mut mech_free = vec![true; 2 * n0];
    for j in 0..ny {
        for i in 0..nx {
            if i == 0 || j == 0 {
                let id = j * nx + i;
                mech_free[2 * id] = false;
                mech_free[2 * id + 1] = false;
            }
        }
    }
    let (k_mech, f_th) = super::hodge::assemble_plane_stress_cst_2d(
        (nx, ny),
        (hx, hy, hz),
        &is_copper,
        &delta_t,
        &mech_free,
    )?;
    let pos_2d: Vec<[f32; 3]> = pos_f32.iter().flat_map(|&p| [p, p]).collect();
    let mech_prob = GenericLinearProblem {
        k_mat: k_mech,
        free_mask: mech_free,
        node_pos: pos_2d,
        cochain_grade: 0,
        axiom_mask: AxiomMask::CHIP_PDE,
    };
    let mut warpage_u = vec![0.0; 2 * n0];
    let mut mech_ctx = AmortizedSolveCtx {
        accel,
        cache,
        v_null: &[],
        local_precond: None,
        tol: 1e-12,
        max_iters: 2000,
    };
    let (_, elasticity_residual) =
        mech_prob.solve_amortized(&f_th, &mut warpage_u, &mut mech_ctx)?;

    let peak_temp_k = temp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let max_warpage_m = warpage_u
        .as_chunks::<2>()
        .0
        .iter()
        .map(|u| u[0].hypot(u[1]))
        .fold(0.0, f64::max);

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

/// Configuration for a persistent DEC [`CochainFieldSolver`] domain (`ChipCochainField`).
#[derive(Clone, Debug, PartialEq)]
pub struct CochainFieldConfig {
    pub dims: [usize; 3],
    pub voxel_size: f64,
    pub origin: [f64; 3],
    pub axiom_mask: AxiomMask,
    pub conductivity_s_m: f64,
    pub permeability_h_m: f64,
    pub permittivity_f_m: f64,
    pub thermal_conductivity_w_mk: f64,
    pub volumetric_heat_capacity_j_m3k: f64,
    pub convective_coeff_w_m2k: f64,
    pub ambient_temp_k: f64,
    pub youngs_modulus_pa: f64,
    pub poisson_ratio: f64,
    pub thermal_expansion_per_k: f64,
}

impl Default for CochainFieldConfig {
    fn default() -> Self {
        Self {
            dims: [6, 6, 1],
            voxel_size: 1.0e-3,
            origin: [0.0; 3],
            axiom_mask: AxiomMask::CHIP_PDE,
            conductivity_s_m: 1.0e3,
            permeability_h_m: 1.256_637_061_4e-6,
            permittivity_f_m: 8.854_187_817e-12,
            thermal_conductivity_w_mk: 148.0,
            volumetric_heat_capacity_j_m3k: 1.63e6,
            convective_coeff_w_m2k: 500.0,
            ambient_temp_k: 298.15,
            youngs_modulus_pa: 1.3e11,
            poisson_ratio: 0.28,
            thermal_expansion_per_k: 2.6e-6,
        }
    }
}

/// Per-step physical telemetry emitted by [`CochainFieldSolver::step_with_accelerator`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChipStepMetrics {
    pub peak_temp_k: f64,
    pub joule_heat_w: f64,
    pub maxwell_residual: f64,
    pub max_div_b: f64,
    pub max_warpage_m: f64,
    pub thermal_audit: EnergyEntropyAudit,
}

/// Stateful Exterior-GENERIC DEC solver backing `PhysicsDomainSpec::ChipCochainField` inside
/// [`crate::coupling::CoupledMultiphysicsWorld`].
///
/// Supports arbitrary combinations of [`AxiomMask::POISSON`], [`AxiomMask::MAXWELL`],
/// [`AxiomMask::DIFFUSION`], and [`AxiomMask::ELASTICITY`] on 2D (`dims[2] <= 1`) or 3D
/// (`dims[2] >= 2`) de Rham exact cell complexes ($d_1 d_0 \equiv 0$, $d_2 d_1 \equiv 0$).
#[derive(Clone, Debug)]
pub struct CochainFieldSolver {
    pub config: CochainFieldConfig,
    pub complex: CellComplex,
    pub hodge: HodgeStar,
    pub phi_0: AtomCochainField,
    pub e_1: AtomCochainField,
    pub b_2: AtomCochainField,
    pub thermal_reservoir: AtomStorage,
    pub warpage_u: Vec<f64>,
    pub cache: AmortizedDeflationCache,
    pub hodge_precond: Option<HodgeAuxPreconditioner>,
    pub last_metrics: ChipStepMetrics,
    is_3d: bool,
    node_pos: Vec<[f32; 3]>,
    hs_elec_star1: Vec<f64>,
    hs_therm_star1: Vec<f64>,
    hs_inv_mu_star2: Vec<f64>,
    elec_free: Vec<bool>,
    k_elec: CsrMatrix,
    h_conv_nodal: Vec<f64>,
    external_heat_flux_w: Vec<f64>,
    default_ext_current: Vec<f64>,
    default_ext_j_edge: Vec<f64>,
    mech_2d: Option<(CsrMatrix, Vec<bool>, CsrMatrix)>,
    mech_3d: Option<(CsrMatrix, Vec<bool>)>,
}

impl CochainFieldSolver {
    /// Construct a new persistent [`CochainFieldSolver`] on a 2D (`dims[2] <= 1`) or 3D
    /// (`dims[2] >= 2`) uniform grid, verifying exact de Rham cohomology ($d_1 d_0 = 0, d_2 d_1 = 0$).
    pub fn new(mut config: CochainFieldConfig) -> SimSolveResult<Self> {
        let nx = config.dims[0].max(2);
        let ny = config.dims[1].max(2);
        let nz = config.dims[2];
        let is_3d = nz >= 2;
        config.dims = [nx, ny, if is_3d { nz } else { 1 }];
        if config.axiom_mask.0 == 0 {
            config.axiom_mask = AxiomMask::CHIP_PDE;
        }
        let h = if config.voxel_size.is_finite() && config.voxel_size > 1e-9 {
            config.voxel_size
        } else {
            1.0e-3
        };
        config.voxel_size = h;
        let hz = if is_3d { h } else { 0.5 * h };

        let complex = if is_3d {
            CellComplex::from_grid_3d(nx, ny, nz, h, h, h)
        } else {
            CellComplex::from_grid_2d(nx, ny, h, h)
        }
        .map_err(|e| SimSolveError::InvalidInput(e.to_string()))?;
        complex
            .verify_de_rham_exactness()
            .map_err(|e| SimSolveError::InvalidInput(e.to_string()))?;

        let hodge = HodgeStar::from_uniform_grid(&complex, h, h, hz);
        let (n0, n1, n2) = (complex.n0, complex.n1, complex.n2);
        let sigma = config.conductivity_s_m.max(1e-6);
        let mu = config.permeability_h_m.max(1e-12);
        let k_th = config.thermal_conductivity_w_mk.max(1e-6);
        let rho_cp = config.volumetric_heat_capacity_j_m3k.max(1.0);
        let t_amb = config.ambient_temp_k.max(1.0);

        let hs_elec_star1: Vec<f64> = hodge.star1.iter().map(|&s| s * sigma).collect();
        let hs_therm_star1: Vec<f64> = hodge.star1.iter().map(|&s| s * k_th).collect();
        let hs_inv_mu_star2: Vec<f64> = hodge.star2.iter().map(|&s| s / mu).collect();

        // Ground last vertex for well-posed Poisson 0-form solve.
        let gnd_node = n0 - 1;
        let mut elec_free = vec![true; n0];
        elec_free[gnd_node] = false;
        let mut pin_gnd = vec![0.0; n0];
        pin_gnd[gnd_node] = 1.0;
        let k_elec = complex
            .assemble_laplacian_0(&hs_elec_star1, Some(&pin_gnd))
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;

        let node_pos: Vec<[f32; 3]> = complex
            .node_pos
            .iter()
            .map(|p| {
                [
                    (config.origin[0] + p[0]) as f32,
                    (config.origin[1] + p[1]) as f32,
                    (config.origin[2] + p[2]) as f32,
                ]
            })
            .collect();

        let heat_capacity: Vec<f64> = hodge.star0.iter().map(|&v| rho_cp * v).collect();
        let h_conv_nodal: Vec<f64> = vec![config.convective_coeff_w_m2k.max(0.0) * h * h; n0];
        let thermal_reservoir = AtomStorage::ThermalReservoir {
            heat_capacity,
            temperature_k: vec![t_amb; n0],
            ambient_k: t_amb,
        };

        let phi_0 = AtomCochainField::zeros("phi_0", CochainGrade::Zero, hodge.star0.clone());
        let e_1 = AtomCochainField::zeros(
            "e_1",
            CochainGrade::One,
            hodge
                .star1
                .iter()
                .map(|&s| s * config.permittivity_f_m.max(1e-18))
                .collect(),
        );
        let b_2 = AtomCochainField::zeros("b_2", CochainGrade::Two, hs_inv_mu_star2.clone());

        // Pre-assemble thermo-elastic stiffness operator (2D CST plane stress or 3D Lamé Laplacian).
        let mut mech_2d = None;
        let mut mech_3d = None;
        if !is_3d {
            let e_mod = config.youngs_modulus_pa.max(1.0);
            let nu = config.poisson_ratio.clamp(0.0, 0.48);
            let alpha = config.thermal_expansion_per_k;
            let node_pos_2d: Vec<[f64; 2]> =
                complex.node_pos.iter().map(|p| [p[0], p[1]]).collect();
            let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
            for j in 0..(ny - 1) {
                for i in 0..(nx - 1) {
                    let a = j * nx + i;
                    let b = a + 1;
                    let c = (j + 1) * nx + i;
                    let d = c + 1;
                    tris.push([a, b, d]);
                    tris.push([a, d, c]);
                }
            }
            let tri_te = vec![hz * e_mod * alpha / (1.0 - nu); tris.len()];
            let mut mech_free = vec![true; 2 * n0];
            for j in 0..ny {
                let left = j * nx;
                mech_free[2 * left] = false;
                mech_free[2 * left + 1] = false;
            }
            let zero_dt = vec![0.0; n0];
            let (k_mech, _) = super::hodge::assemble_plane_stress_cst_2d(
                (nx, ny),
                (h, h, hz),
                &|_| false,
                &zero_dt,
                &mech_free,
            )?;
            let b_te =
                assemble_cst_volumetric_divergence_2d(&node_pos_2d, &tris, &tri_te, &mech_free)?;
            mech_2d = Some((k_mech, mech_free, b_te));
        } else {
            let e_mod = config.youngs_modulus_pa.max(1.0);
            let nu = config.poisson_ratio.clamp(0.0, 0.48);
            let lame_mu = e_mod / (2.0 * (1.0 + nu));
            let star1_mech: Vec<f64> = hodge.star1.iter().map(|&s| s * lame_mu).collect();
            let mut free_3d = vec![true; n0];
            let mut pin_3d = vec![0.0; n0];
            for i in 0..(nx * ny) {
                free_3d[i] = false;
                pin_3d[i] = 1.0;
            }
            let k_lame = complex
                .assemble_laplacian_0(&star1_mech, Some(&pin_3d))
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            mech_3d = Some((k_lame, free_3d));
        }

        let warpage_u = vec![0.0; if is_3d { 3 * n0 } else { 2 * n0 }];
        let _ = (n1, n2);
        Ok(Self {
            config,
            complex,
            hodge,
            phi_0,
            e_1,
            b_2,
            thermal_reservoir,
            warpage_u,
            cache: AmortizedDeflationCache::default(),
            hodge_precond: None,
            last_metrics: ChipStepMetrics {
                peak_temp_k: t_amb,
                ..ChipStepMetrics::default()
            },
            is_3d,
            node_pos,
            hs_elec_star1,
            hs_therm_star1,
            hs_inv_mu_star2,
            elec_free,
            k_elec,
            h_conv_nodal,
            external_heat_flux_w: vec![0.0; n0],
            default_ext_current: vec![0.0; n0],
            default_ext_j_edge: vec![0.0; n1],
            mech_2d,
            mech_3d,
        })
    }

    /// Set a persistent nodal current injection (Amperes) used when `ext_current` is `None`.
    pub fn set_drive_current(&mut self, node_idx: usize, amps: f64) {
        if node_idx < self.default_ext_current.len() && amps.is_finite() {
            self.default_ext_current[node_idx] = amps;
        }
    }

    /// Set a persistent edge current drive (Amperes) used when `ext_j_edge` is `None`.
    pub fn set_drive_edge_current(&mut self, edge_idx: usize, amps: f64) {
        if edge_idx < self.default_ext_j_edge.len() && amps.is_finite() {
            self.default_ext_j_edge[edge_idx] = amps;
        }
    }

    /// Nodal temperature field $T_i$ (Kelvin) from the internal [`AtomStorage::ThermalReservoir`].
    pub fn temperature_field(&self) -> &[f64] {
        match &self.thermal_reservoir {
            AtomStorage::ThermalReservoir { temperature_k, .. } => temperature_k,
            _ => &[],
        }
    }

    /// Total lumped heat capacity $\sum_i C_i$ (J/K) of the thermal reservoir.
    pub fn total_heat_capacity(&self) -> f64 {
        match &self.thermal_reservoir {
            AtomStorage::ThermalReservoir { heat_capacity, .. } => {
                heat_capacity.iter().sum::<f64>().max(1e-12)
            }
            _ => 1e-12,
        }
    }

    /// Inject external thermal port heat flux (Watts per 0-cell) consumed on the next diffusion step.
    pub fn apply_external_heat_flux(&mut self, nodal_watts: &[f64]) {
        for (dst, &q) in self.external_heat_flux_w.iter_mut().zip(nodal_watts) {
            if q.is_finite() {
                *dst += q;
            }
        }
    }

    /// Total stored physical energy (Thermal + Electromagnetic $E_1$/$B_2$ cochain fields) in Joules.
    pub fn energy(&self) -> f64 {
        self.thermal_reservoir.energy() + self.e_1.hodge_energy() + self.b_2.hodge_energy()
    }

    /// Total thermodynamic entropy $S = \sum_i C_i \ln(T_i / T_{\text{amb}})$ (J/K).
    pub fn entropy(&self) -> f64 {
        self.thermal_reservoir.entropy()
    }

    pub fn node_count(&self) -> usize {
        self.complex.n0
    }

    pub fn edge_count(&self) -> usize {
        self.complex.n1
    }

    pub fn face_count(&self) -> usize {
        self.complex.n2
    }

    /// Advance the multiphysics cochain solver by `dt > 0` seconds under optional nodal current
    /// `ext_current` (Amperes on 0-cells) and edge current density `ext_j_edge` (on 1-cells),
    /// dispatching strictly by `self.config.axiom_mask` and accelerating via `accel`.
    pub fn step_with_accelerator(
        &mut self,
        dt: f64,
        ext_current: Option<&[f64]>,
        ext_j_edge: Option<&[f64]>,
        accel: &dyn PhysicsAccelerator,
    ) -> SimSolveResult<ChipStepMetrics> {
        let dt = dt.max(1e-12);
        let mask = self.config.axiom_mask;
        let (n0, n1, n2) = (self.complex.n0, self.complex.n1, self.complex.n2);
        let mut joule_nodal_w = vec![0.0; n0];
        let mut total_joule_w = 0.0;
        let mut maxwell_residual = 0.0;
        let mut max_div_b = 0.0;

        // 1. POISSON (0-form electrostatics: d0^T star1^sigma d0 phi = I_ext -> E_elec = d0 phi -> Joule)
        //    When MAXWELL is also enabled, keep the electrostatic gradient in a separate buffer so
        //    it does not overwrite the rotational Maxwell 1-cochain `self.e_1` (Helmholtz split).
        if mask.contains(AxiomMask::POISSON) {
            let mut i_ext = vec![0.0; n0];
            let src = ext_current.unwrap_or(&self.default_ext_current);
            for (dst, &v) in i_ext.iter_mut().zip(src) {
                if v.is_finite() {
                    *dst = v;
                }
            }
            let elec_prob = GenericLinearProblem {
                k_mat: self.k_elec.clone(),
                free_mask: self.elec_free.clone(),
                node_pos: self.node_pos.clone(),
                cochain_grade: 0,
                axiom_mask: AxiomMask::POISSON,
            };
            let mut ctx = AmortizedSolveCtx {
                accel,
                cache: &mut self.cache,
                v_null: &[],
                local_precond: None,
                tol: 1e-12,
                max_iters: 1200,
            };
            self.phi_0.field.values.fill(0.0);
            let _ = elec_prob.solve_amortized(&i_ext, &mut self.phi_0.field.values, &mut ctx)?;
            let mut e_elec = vec![0.0; n1];
            self.complex
                .grad_0(&self.phi_0.field.values, &mut e_elec)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            if !mask.contains(AxiomMask::MAXWELL) {
                self.e_1.field.values.copy_from_slice(&e_elec);
            }
            let ohmic = AtomPortLaw {
                kind: AtomPortLawKind::LinearConductance {
                    conductance: self.hs_elec_star1.clone(),
                },
                thermal_target: Some(0),
            };
            let (j_flux, q_w) = ohmic.eval_dissipation(&e_elec);
            total_joule_w += q_w;
            for (e, &[u, v]) in self.complex.edge_nodes.iter().enumerate() {
                let qe = (e_elec[e] * j_flux[e]).max(0.0);
                joule_nodal_w[u as usize] += 0.5 * qe;
                joule_nodal_w[v as usize] += 0.5 * qe;
            }
        }

        // 2. MAXWELL (1-form curl-curl: (d1^T star2^{mu^-1} d1 + star1^beta) E = rhs, B = B - dt d1 E)
        if mask.contains(AxiomMask::MAXWELL) && n2 > 0 {
            let star1_beta: Vec<f64> = self
                .hs_elec_star1
                .iter()
                .map(|&s_sig| (s_sig / dt).max(1e-6))
                .collect();
            let k_m = self
                .complex
                .assemble_curl_curl_1(&self.hs_inv_mu_star2, &star1_beta)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            let mut hx =
                HodgeAuxPreconditioner::build(&self.complex, &k_m, &star1_beta, None, None)?;
            if accel.is_active()
                && let Ok(aux_spec) = DimensionlessOperatorSpec::from_csr(
                    hx.aux_laplacian(),
                    self.node_pos.clone(),
                    hx.free_nodes().to_vec(),
                    0,
                    AxiomMask::POISSON,
                )
                && let Some(basis) = self.cache.get_or_build(&aux_spec, accel, &[]).cloned()
            {
                let bnn = OwnedBnnDeflatedOperator::new(aux_spec, basis, None, true);
                hx = hx.with_aux_preconditioner(Arc::new(bnn));
            }
            // RHS = star1^beta * E^n + (1/dt) d1^T star2^{mu^-1} B^n + J_ext_edge
            let mut curl_t_b = vec![0.0; n1];
            let weighted_b: Vec<f64> = self
                .b_2
                .field
                .values
                .iter()
                .zip(&self.hs_inv_mu_star2)
                .map(|(&b, &w)| b * w)
                .collect();
            self.complex
                .d1
                .apply_transpose(&weighted_b, &mut curl_t_b)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            let mut rhs_e = vec![0.0; n1];
            let edge_src = ext_j_edge.unwrap_or(&self.default_ext_j_edge);
            for e in 0..n1 {
                let j_ext = edge_src
                    .get(e)
                    .copied()
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0);
                rhs_e[e] = star1_beta[e] * self.e_1.field.values[e] + curl_t_b[e] / dt + j_ext;
            }
            let mut e_next = vec![0.0; n1];
            let (_, rel_res, _) = crate::accel::solve_csr_pcg_certified_adelic_guarded(
                &k_m,
                &rhs_e,
                &mut e_next,
                Some(&hx),
                None,
                None,
                (1e-11, 600),
            )?;
            maxwell_residual = rel_res;
            self.hodge_precond = Some(hx);

            // Exact Faraday induction update B^{n+1} = B^n - dt * d1 E^{n+1} -> d2 B == 0!
            let mut curl_e = vec![0.0; n2];
            self.complex
                .curl_1(&e_next, &mut curl_e)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            for f in 0..n2 {
                self.b_2.field.values[f] -= dt * curl_e[f];
            }
            if self.complex.n3 > 0 {
                let mut div_b = vec![0.0; self.complex.n3];
                self.complex
                    .div_2(&self.b_2.field.values, &mut div_b)
                    .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                max_div_b = div_b.iter().map(|v| v.abs()).fold(0.0, f64::max);
            }
            self.e_1.field.values = e_next;

            // Eddy-current Ohmic Joule dissipation -> thermal reservoir.
            let ohmic = AtomPortLaw {
                kind: AtomPortLawKind::LinearConductance {
                    conductance: self.hs_elec_star1.clone(),
                },
                thermal_target: Some(0),
            };
            let (j_eddy, q_eddy_w) = ohmic.eval_dissipation(&self.e_1.field.values);
            total_joule_w += q_eddy_w;
            for (e, &[u, v]) in self.complex.edge_nodes.iter().enumerate() {
                let qe = (self.e_1.field.values[e] * j_eddy[e]).max(0.0);
                joule_nodal_w[u as usize] += 0.5 * qe;
                joule_nodal_w[v as usize] += 0.5 * qe;
            }
        }

        // 3. DIFFUSION (Transient heat diffusion with exact EnergyEntropyAudit: Delta S >= 0)
        let mut thermal_audit = EnergyEntropyAudit::default();
        if mask.contains(AxiomMask::DIFFUSION) {
            let t_amb = self.config.ambient_temp_k;
            let (e_before, c_th_node, delta_t_prev) = match &self.thermal_reservoir {
                AtomStorage::ThermalReservoir {
                    heat_capacity,
                    temperature_k,
                    ambient_k,
                } => (
                    self.thermal_reservoir.energy(),
                    heat_capacity.clone(),
                    temperature_k
                        .iter()
                        .map(|&t| t - *ambient_k)
                        .collect::<Vec<_>>(),
                ),
                _ => (0.0, vec![1.0; n0], vec![0.0; n0]),
            };
            let mut q_total = vec![0.0; n0];
            for i in 0..n0 {
                q_total[i] = joule_nodal_w[i] + self.external_heat_flux_w[i];
                self.external_heat_flux_w[i] = 0.0;
            }
            let diag_th: Vec<f64> = (0..n0)
                .map(|i| c_th_node[i] / dt + self.h_conv_nodal[i])
                .collect();
            let k_therm = self
                .complex
                .assemble_laplacian_0(&self.hs_therm_star1, Some(&diag_th))
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            let therm_prob = GenericLinearProblem {
                k_mat: k_therm,
                free_mask: vec![true; n0],
                node_pos: self.node_pos.clone(),
                cochain_grade: 0,
                axiom_mask: AxiomMask::DIFFUSION,
            };
            let rhs: Vec<f64> = (0..n0)
                .map(|i| (c_th_node[i] / dt) * delta_t_prev[i] + q_total[i])
                .collect();
            let mut dt_next = vec![0.0; n0];
            let v_null_const = vec![vec![1.0; n0]];
            let mut ctx = AmortizedSolveCtx {
                accel,
                cache: &mut self.cache,
                v_null: &v_null_const,
                local_precond: None,
                tol: 1e-13,
                max_iters: 1000,
            };
            let (iters, rel_res) = therm_prob.solve_amortized(&rhs, &mut dt_next, &mut ctx)?;
            let temps_next: Vec<f64> = dt_next.iter().map(|&d| (t_amb + d).max(1.0)).collect();
            if let AtomStorage::ThermalReservoir { temperature_k, .. } = &mut self.thermal_reservoir
            {
                temperature_k.copy_from_slice(&temps_next);
            }
            let e_after = self.thermal_reservoir.energy();
            let convective_loss: f64 = dt_next
                .iter()
                .zip(&self.h_conv_nodal)
                .map(|(&d, &hc)| dt * hc * d)
                .sum();
            let external_heat: f64 = q_total.iter().map(|&q| dt * q).sum();
            let mut grad_t = vec![0.0; n1];
            self.complex
                .grad_0(&dt_next, &mut grad_t)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?;
            let q_pos: Vec<f64> = q_total.iter().map(|&q| q.max(0.0)).collect();
            let mut s_prod = AtomPortLaw::entropy_production(&q_pos, &temps_next);
            for (e, &[u, v]) in self.complex.edge_nodes.iter().enumerate() {
                let (tu, tv) = (
                    temps_next[u as usize].max(1.0),
                    temps_next[v as usize].max(1.0),
                );
                s_prod += self.hs_therm_star1[e] * grad_t[e] * grad_t[e] / (tu * tv);
            }
            thermal_audit = EnergyEntropyAudit {
                energy_before: e_before,
                energy_after: e_after,
                dissipated: convective_loss,
                external_work: external_heat,
                balance_residual: ((e_after - e_before) + convective_loss - external_heat).abs(),
                min_entropy_production: s_prod,
                pcg_iters: iters,
                converged: rel_res <= 1e-11,
            };
        }

        // 4. ELASTICITY (Thermo-elastic warpage driven by nodal temperature rise Delta T)
        let mut max_warpage_m = 0.0;
        if mask.contains(AxiomMask::ELASTICITY) {
            let t_amb = self.config.ambient_temp_k;
            let delta_t: Vec<f64> = self
                .temperature_field()
                .iter()
                .map(|&t| t - t_amb)
                .collect();
            if !self.is_3d {
                if let Some((ref k_mech, ref mech_free, ref b_te)) = self.mech_2d {
                    let mut f_th = vec![0.0; 2 * n0];
                    b_te.apply_transpose(&delta_t, &mut f_th)
                        .map_err(|e| SimSolveError::Backend(e.to_string()))?;
                    for i in 0..(2 * n0) {
                        if !mech_free[i] {
                            f_th[i] = 0.0;
                        }
                    }
                    let mut mech_pos = Vec::with_capacity(2 * n0);
                    for &p in &self.node_pos {
                        mech_pos.push(p);
                        mech_pos.push(p);
                    }
                    let mech_prob = GenericLinearProblem {
                        k_mat: k_mech.clone(),
                        free_mask: mech_free.clone(),
                        node_pos: mech_pos,
                        cochain_grade: 0,
                        axiom_mask: AxiomMask::ELASTICITY,
                    };
                    let mut ctx = AmortizedSolveCtx {
                        accel,
                        cache: &mut self.cache,
                        v_null: &[],
                        local_precond: None,
                        tol: 1e-11,
                        max_iters: 1500,
                    };
                    self.warpage_u.fill(0.0);
                    let _ = mech_prob.solve_amortized(&f_th, &mut self.warpage_u, &mut ctx)?;
                    max_warpage_m = self
                        .warpage_u
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|u| u[0].hypot(u[1]))
                        .fold(0.0, f64::max);
                }
            } else if let Some((ref k_lame, ref free_3d)) = self.mech_3d {
                // 3D thermo-elastic volumetric expansion force f_axis = (E*alpha/(1-2*nu)) * d_axis(Delta T).
                let e_mod = self.config.youngs_modulus_pa.max(1.0);
                let nu = self.config.poisson_ratio.clamp(0.0, 0.48);
                let alpha = self.config.thermal_expansion_per_k;
                let coeff = e_mod * alpha / (1.0 - 2.0 * nu);
                let mut f_axes = [vec![0.0; n0], vec![0.0; n0], vec![0.0; n0]];
                for &[u, v] in &self.complex.edge_nodes {
                    let (ui, vi) = (u as usize, v as usize);
                    let pu = self.complex.node_pos[ui];
                    let pv = self.complex.node_pos[vi];
                    let d_pos = [pv[0] - pu[0], pv[1] - pu[1], pv[2] - pu[2]];
                    let dt_avg = 0.5 * (delta_t[ui] + delta_t[vi]);
                    let h = self.config.voxel_size;
                    for ax in 0..3 {
                        if d_pos[ax].abs() > 0.5 * h {
                            let sgn = d_pos[ax].signum();
                            let f = coeff * dt_avg * h * h * sgn;
                            f_axes[ax][ui] -= f;
                            f_axes[ax][vi] += f;
                        }
                    }
                }
                let prob_3d = GenericLinearProblem {
                    k_mat: k_lame.clone(),
                    free_mask: free_3d.clone(),
                    node_pos: self.node_pos.clone(),
                    cochain_grade: 0,
                    axiom_mask: AxiomMask::ELASTICITY,
                };
                let mut ctx = AmortizedSolveCtx {
                    accel,
                    cache: &mut self.cache,
                    v_null: &[],
                    local_precond: None,
                    tol: 1e-11,
                    max_iters: 1200,
                };
                let mut comp = [vec![0.0; n0], vec![0.0; n0], vec![0.0; n0]];
                for ax in 0..3 {
                    let _ = prob_3d.solve_amortized(&f_axes[ax], &mut comp[ax], &mut ctx)?;
                }
                for i in 0..n0 {
                    let (ux, uy, uz) = (comp[0][i], comp[1][i], comp[2][i]);
                    self.warpage_u[3 * i] = ux;
                    self.warpage_u[3 * i + 1] = uy;
                    self.warpage_u[3 * i + 2] = uz;
                    max_warpage_m = max_warpage_m.max((ux * ux + uy * uy + uz * uz).sqrt());
                }
            }
        }

        let peak_temp_k = self
            .temperature_field()
            .iter()
            .copied()
            .fold(self.config.ambient_temp_k, f64::max);
        let metrics = ChipStepMetrics {
            peak_temp_k,
            joule_heat_w: total_joule_w,
            maxwell_residual,
            max_div_b,
            max_warpage_m,
            thermal_audit,
        };
        self.last_metrics = metrics;
        Ok(metrics)
    }

    /// Extract the closed outer surface triangle mesh of this 2D/3D die displaced by `warpage_u`
    /// and shaded by nodal thermal radiance $T - T_{\text{amb}}$.
    pub fn surface_mesh_with_thermal_colors(&self) -> ChipThermalSurfaceMesh {
        let [nx, ny, nz] = self.config.dims;
        if nx < 2 || ny < 2 {
            return ChipThermalSurfaceMesh::default();
        }
        let orig = self.config.origin;
        let h = self.config.voxel_size.max(1e-5);
        let temps = self.temperature_field();
        let t_amb = self.config.ambient_temp_k;
        let is_3d = nz >= 2;
        let n0 = self.complex.node_pos.len();
        let (mut pos, mut rest, mut tris, mut cols) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let node_w = |idx: usize, z_off: f64| -> ([f64; 3], [f64; 3]) {
            let p = self.complex.node_pos.get(idx).copied().unwrap_or([0.0; 3]);
            let r = [orig[0] + p[0], orig[1] + p[1], orig[2] + p[2] + z_off];
            let d = if is_3d && 3 * idx + 2 < self.warpage_u.len() {
                [
                    self.warpage_u[3 * idx],
                    self.warpage_u[3 * idx + 1],
                    self.warpage_u[3 * idx + 2],
                ]
            } else if !is_3d && 2 * idx + 1 < self.warpage_u.len() {
                [self.warpage_u[2 * idx], self.warpage_u[2 * idx + 1], 0.0]
            } else {
                [0.0; 3]
            };
            ([r[0] + d[0], r[1] + d[1], r[2] + d[2]], r)
        };
        let mut quad = |ids: [usize; 4], zs: [f64; 4]| {
            let base = pos.len() as u32;
            let mut t_sum = 0.0;
            for (idx, z) in ids.into_iter().zip(zs) {
                let (w, r) = node_w(idx, z);
                pos.push(w);
                rest.push(r);
                t_sum += temps.get(idx).copied().unwrap_or(t_amb);
            }
            let u = ((0.25 * t_sum - t_amb).max(0.0) / 80.0).clamp(0.0, 1.0) as f32;
            let rgb = [
                (0.18 + 0.80 * u).clamp(0.0, 1.0),
                (0.22 + 0.56 * u * (1.2 - 0.4 * u)).clamp(0.0, 1.0),
                (0.28 * (1.0 - u) + 0.30 * u * u).clamp(0.0, 1.0),
            ];
            tris.push([base, base + 1, base + 2]);
            tris.push([base, base + 2, base + 3]);
            cols.push(rgb);
            cols.push(rgb);
        };
        if !is_3d {
            let hz = 0.5 * h;
            let id = |i: usize, j: usize| (j * nx + i).min(n0.saturating_sub(1));
            for j in 0..(ny - 1) {
                for i in 0..(nx - 1) {
                    let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1));
                    quad([a, b, c, d], [hz; 4]);
                    quad([a, d, c, b], [0.0; 4]);
                }
            }
            for i in 0..(nx - 1) {
                quad(
                    [id(i, 0), id(i + 1, 0), id(i + 1, 0), id(i, 0)],
                    [0.0, 0.0, hz, hz],
                );
                quad(
                    [
                        id(i + 1, ny - 1),
                        id(i, ny - 1),
                        id(i, ny - 1),
                        id(i + 1, ny - 1),
                    ],
                    [0.0, 0.0, hz, hz],
                );
            }
            for j in 0..(ny - 1) {
                quad(
                    [id(0, j + 1), id(0, j), id(0, j), id(0, j + 1)],
                    [0.0, 0.0, hz, hz],
                );
                quad(
                    [
                        id(nx - 1, j),
                        id(nx - 1, j + 1),
                        id(nx - 1, j + 1),
                        id(nx - 1, j),
                    ],
                    [0.0, 0.0, hz, hz],
                );
            }
        } else {
            let id =
                |i: usize, j: usize, k: usize| ((k * ny + j) * nx + i).min(n0.saturating_sub(1));
            for j in 0..(ny - 1) {
                for i in 0..(nx - 1) {
                    quad(
                        [
                            id(i, j, 0),
                            id(i, j + 1, 0),
                            id(i + 1, j + 1, 0),
                            id(i + 1, j, 0),
                        ],
                        [0.0; 4],
                    );
                    quad(
                        [
                            id(i, j, nz - 1),
                            id(i + 1, j, nz - 1),
                            id(i + 1, j + 1, nz - 1),
                            id(i, j + 1, nz - 1),
                        ],
                        [0.0; 4],
                    );
                }
            }
            for k in 0..(nz - 1) {
                for i in 0..(nx - 1) {
                    quad(
                        [
                            id(i, 0, k),
                            id(i + 1, 0, k),
                            id(i + 1, 0, k + 1),
                            id(i, 0, k + 1),
                        ],
                        [0.0; 4],
                    );
                    quad(
                        [
                            id(i, ny - 1, k),
                            id(i, ny - 1, k + 1),
                            id(i + 1, ny - 1, k + 1),
                            id(i + 1, ny - 1, k),
                        ],
                        [0.0; 4],
                    );
                }
            }
            for k in 0..(nz - 1) {
                for j in 0..(ny - 1) {
                    quad(
                        [
                            id(0, j, k),
                            id(0, j, k + 1),
                            id(0, j + 1, k + 1),
                            id(0, j + 1, k),
                        ],
                        [0.0; 4],
                    );
                    quad(
                        [
                            id(nx - 1, j, k),
                            id(nx - 1, j + 1, k),
                            id(nx - 1, j + 1, k + 1),
                            id(nx - 1, j, k + 1),
                        ],
                        [0.0; 4],
                    );
                }
            }
        }
        ChipThermalSurfaceMesh {
            positions: pos,
            rest_positions: rest,
            triangles: tris,
            tri_colors: cols,
        }
    }
}

/// Closed outer surface mesh of a [`CochainFieldSolver`] die displaced by `warpage_u` and shaded
/// by per-triangle thermal radiance $T - T_{\text{amb}}$.
#[derive(Clone, Debug, Default)]
pub struct ChipThermalSurfaceMesh {
    pub positions: Vec<[f64; 3]>,
    pub rest_positions: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub tri_colors: Vec<[f32; 3]>,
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
        assert_eq!(rep.warpage_u.len(), 2 * 12 * 12);
        assert!(rep.max_warpage_m > 0.0);
        assert!(rep.elasticity_residual < 1e-11);
        // Amortized deflation cache was built ONCE and reused across all 7 subsequent thermal steps!
        assert_eq!(cache.builds, 1);
        assert_eq!(cache.hits, 7);
    }

    #[test]
    fn coupled_chip_dirac_schur_zero_shot_solves_spd_and_skew_thermo_mechanical_paths() {
        let rep = run_coupled_chip_dirac_schur(
            10,
            10,
            1.0e3,
            &ZeroModelAccelerator,
            DiracSchurConfig::default(),
        )
        .expect("coupled chip dirac-schur");
        assert!(
            rep.spd_report.rel_res < 1e-8,
            "SPD coupled rel_res={}",
            rep.spd_report.rel_res
        );
        assert!(
            rep.spd_report.ritz_cert.cond_est.is_finite()
                && rep.spd_report.ritz_cert.cond_est >= 1.0,
            "invalid SPD ritz_cert={:?}",
            rep.spd_report.ritz_cert
        );
        assert!(
            rep.skew_report.converged && rep.skew_report.rel_res < 1e-8,
            "Skew-Dirac thermo-mechanical failed: {:?}",
            rep.skew_report
        );
        assert!(
            rep.skew_report.galerkin_min_pivot > 0.0,
            "Galerkin E must be nonsingular: {:?}",
            rep.skew_report
        );
        assert_eq!(rep.die_a_temp_delta.len(), 100);
        assert_eq!(rep.die_c_temp_delta.len(), 100);
        assert_eq!(rep.thermo_mech_u.len(), 200);
        assert_eq!(rep.thermo_mech_dt.len(), 100);
    }

    #[test]
    fn solve_coupled_dirac_schur_spd_beats_naive_direct_sum_without_retraining() {
        let (nx, ny) = (10, 10);
        let complex = CellComplex::from_grid_2d(nx, ny, 1.0, 1.0).expect("grid");
        let n = complex.n0;
        let pos: Vec<[f32; 3]> = complex
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let mut w_a = vec![1.0; complex.n1];
        let mut w_c = vec![1.0; complex.n1];
        for (e, &[u, v]) in complex.edge_nodes.iter().enumerate() {
            if (u as usize / nx) == ny / 2 && (v as usize / nx) == ny / 2 {
                w_a[e] = 1.0e4;
            }
            if (u as usize % nx) == nx / 2 && (v as usize % nx) == nx / 2 {
                w_c[e] = 1.0e4;
            }
        }
        let hs_a = HodgeStar::unit(&complex).with_scaled_star1(&w_a).unwrap();
        let hs_c = HodgeStar::unit(&complex).with_scaled_star1(&w_c).unwrap();
        let k_a = complex
            .assemble_laplacian_0(&hs_a.star1, Some(&vec![0.1; n]))
            .unwrap();
        let k_c = complex
            .assemble_laplacian_0(&hs_c.star1, Some(&vec![0.1; n]))
            .unwrap();

        let prob_a = GenericLinearProblem {
            k_mat: k_a.clone(),
            free_mask: vec![true; n],
            node_pos: pos.clone(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };
        let prob_c = GenericLinearProblem {
            k_mat: k_c.clone(),
            free_mask: vec![true; n],
            node_pos: pos,
            cochain_grade: 0,
            axiom_mask: AxiomMask::DIFFUSION,
        };

        // Standalone smooth bases built purely on A and C (zero coupled training).
        let spec_a = prob_a.to_dimensionless_spec().unwrap();
        let spec_c = prob_c.to_dimensionless_spec().unwrap();
        let mut raw_a = Vec::new();
        let mut raw_c = Vec::new();
        for k in 1..=3 {
            raw_a.push(
                (0..n)
                    .map(|i| (std::f64::consts::PI * k as f64 * (i % nx) as f64 / nx as f64).cos())
                    .collect(),
            );
            raw_c.push(
                (0..n)
                    .map(|i| (std::f64::consts::PI * k as f64 * (i / nx) as f64 / ny as f64).cos())
                    .collect(),
            );
        }
        let v_null = vec![vec![1.0; n]];
        let basis_a =
            DeflationBasis::from_raw_columns(&spec_a, &raw_a, &v_null, 3, 2.0 / 3.0).unwrap();
        let basis_c =
            DeflationBasis::from_raw_columns(&spec_c, &raw_c, &v_null, 3, 2.0 / 3.0).unwrap();

        // Strong interface coupling across 6 interface nodes.
        let b_trip: Vec<(usize, usize, f64)> =
            (0..6).map(|r| (r, (r + 2) * nx + nx / 2, 1.0)).collect();
        let b_if = CsrMatrix::from_triplets(6, n, &b_trip).unwrap();
        let gamma = 1.0e4;
        let rhs_a: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
        let rhs_c: Vec<f64> = (0..n).map(|i| ((i * 5 + 1) % 9) as f64 - 4.0).collect();

        let (x_a, x_c, rep_ds) = solve_coupled_dirac_schur_spd(
            &prob_a,
            &basis_a,
            &prob_c,
            &basis_c,
            (&rhs_a, &rhs_c),
            &CoupledSpdInterface {
                b_a: &b_if,
                b_c: &b_if,
                gamma,
                dirac_cfg: DiracSchurConfig {
                    interface_rank: 6,
                    smoother_sweeps: 4,
                    oversample: 2,
                    ortho_tol: 1e-10,
                },
                tol: 1e-10,
                max_iters: 600,
            },
        )
        .expect("dirac-schur coupled SPD");
        assert!(rep_ds.rel_res < 1e-9, "rel_res={}", rep_ds.rel_res);

        // Compare against naive direct sum (interface_rank = 0 => V_A (+) V_C).
        let (_, _, rep_naive) = solve_coupled_dirac_schur_spd(
            &prob_a,
            &basis_a,
            &prob_c,
            &basis_c,
            (&rhs_a, &rhs_c),
            &CoupledSpdInterface {
                b_a: &b_if,
                b_c: &b_if,
                gamma,
                dirac_cfg: DiracSchurConfig {
                    interface_rank: 0,
                    smoother_sweeps: 0,
                    oversample: 0,
                    ortho_tol: 1e-10,
                },
                tol: 1e-10,
                max_iters: 600,
            },
        )
        .expect("naive direct sum");

        assert!(
            rep_ds.pcg_iters < rep_naive.pcg_iters,
            "Dirac-Schur should reduce PCG iters over naive direct sum: ds={} vs naive={}",
            rep_ds.pcg_iters,
            rep_naive.pcg_iters
        );
        assert!(
            rep_ds.ritz_cert.cond_est < rep_naive.ritz_cert.cond_est,
            "Dirac-Schur should reduce Ritz cond_est: ds={} vs naive={}",
            rep_ds.ritz_cert.cond_est,
            rep_naive.ritz_cert.cond_est
        );
        assert_eq!(x_a.len(), n);
        assert_eq!(x_c.len(), n);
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
        assert!(sol.ritz_cert.is_some());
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

    #[test]
    fn contact_al_ssn_handles_zero_gap_without_collapsing_and_wires_inner_precond() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingJacobi {
            inv_diag: Vec<f64>,
            calls: AtomicUsize,
        }
        impl SpdOperator for CountingJacobi {
            fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                for i in 0..r.len() {
                    z_out[i] = r[i] * self.inv_diag[i];
                }
                Ok(())
            }
        }

        let n = 16;
        let c = CellComplex::from_grid_2d(4, 4, 1.0, 1.0).expect("grid");
        let hs = HodgeStar::unit(&c);
        let mass = vec![1.5; n];
        let k = c.assemble_laplacian_0(&hs.star1, Some(&mass)).expect("K");
        // Half pushed below zero (contact active), half pulled positive (inactive, must NOT collapse!).
        let f: Vec<f64> = (0..n).map(|i| if i < 8 { -2.0 } else { 2.5 }).collect();
        let c_trip: Vec<(usize, usize, f64)> = (0..n).map(|i| (i, i, 1.0)).collect();
        let c_mat = CsrMatrix::from_triplets(n, n, &c_trip).expect("C");
        let gap = vec![0.0; n];
        let port_law = AtomPortLaw {
            kind: AtomPortLawKind::UnilateralCone { c_mat, gap },
            thermal_target: None,
        };
        let inv_diag: Vec<f64> = k.diagonal().into_iter().map(|d| 1.0 / d).collect();
        let spy = CountingJacobi {
            inv_diag,
            calls: AtomicUsize::new(0),
        };
        let sol = MatrixFreeContactAlSsn::solve_port_law(
            &k,
            &f,
            &port_law,
            Some(&spy),
            ContactAlSsnConfig::default(),
        )
        .expect("AL-SSN gap==0");
        assert!(sol.certified, "dual_gap={}", sol.dual_gap_rel);
        assert!(sol.max_penetration <= 1e-12);
        // Active lower half clamped to >= 0, inactive upper half strictly positive (NOT collapsed to 0!).
        assert!(sol.u_safe.iter().all(|&u| u >= -1e-12));
        let max_upper = sol.u_safe[8..].iter().copied().fold(0.0, f64::max);
        assert!(
            max_upper > 0.5,
            "u_safe collapsed on gap==0! max_upper={max_upper}"
        );
        // Verify inner active-set Newton PCG invoked `precond` beyond just the initial free solve.
        assert!(
            spy.calls.load(Ordering::Relaxed) > 4,
            "inner active-set PCG did not use supplied precond: calls={}",
            spy.calls.load(Ordering::Relaxed)
        );
    }

    #[test]
    fn cst_volumetric_divergence_is_so2_invariant_and_entropy_nonnegative() {
        let (nx, ny) = (6usize, 6usize);
        let (hx, hy, hz) = (1.0e-3, 1.2e-3, 5.0e-4);
        let complex = CellComplex::from_grid_2d(nx, ny, hx, hy).expect("grid");
        let n0 = complex.n0;
        let base_pos: Vec<[f64; 2]> = complex.node_pos.iter().map(|p| [p[0], p[1]]).collect();
        let mut tris = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
        let mut couplings = Vec::with_capacity(2 * (nx - 1) * (ny - 1));
        for j in 0..(ny - 1) {
            for i in 0..(nx - 1) {
                let q = [
                    j * nx + i,
                    j * nx + i + 1,
                    (j + 1) * nx + i,
                    (j + 1) * nx + i + 1,
                ];
                for nodes in [[q[0], q[1], q[3]], [q[0], q[3], q[2]]] {
                    let cu = ((i + j) % 2) as f64;
                    let e_mod = 1.6e11 * (1.0 - cu) + 1.2e11 * cu;
                    let nu = 0.22 * (1.0 - cu) + 0.34 * cu;
                    let alpha = 2.6e-6 * (1.0 - cu) + 16.5e-6 * cu;
                    tris.push(nodes);
                    couplings.push(hz * e_mod * alpha / (1.0 - nu));
                }
            }
        }
        let all_free = vec![true; 2 * n0];
        let b_base = assemble_cst_volumetric_divergence_2d(&base_pos, &tris, &couplings, &all_free)
            .expect("B_div base");

        // Non-trivial smooth displacement field u (mix of dilation, shear, and bending).
        let mut u_base = vec![0.0f64; 2 * n0];
        for (i, &[x, y]) in base_pos.iter().enumerate() {
            u_base[2 * i] = 0.3 * x - 0.17 * y + 12.0 * x * y;
            u_base[2 * i + 1] = 0.21 * x + 0.45 * y - 8.0 * x * x;
        }
        let mut div_base = vec![0.0f64; n0];
        b_base.apply(&u_base, &mut div_base).expect("B u");
        assert!(
            div_base.iter().map(|v| v * v).sum::<f64>().sqrt() > 1e-6,
            "expected nontrivial volumetric divergence"
        );

        // Exact SO(2) rotation invariance across arbitrary angles theta: B_div(R X) (R u) == B_div(X) u.
        for theta in [0.73f64, 1.91, -2.47, std::f64::consts::FRAC_PI_3] {
            let (c, s) = (theta.cos(), theta.sin());
            let rot_pos: Vec<[f64; 2]> = base_pos
                .iter()
                .map(|&[x, y]| [c * x - s * y, s * x + c * y])
                .collect();
            let mut u_rot = vec![0.0f64; 2 * n0];
            for i in 0..n0 {
                let (ux, uy) = (u_base[2 * i], u_base[2 * i + 1]);
                u_rot[2 * i] = c * ux - s * uy;
                u_rot[2 * i + 1] = s * ux + c * uy;
            }
            let b_rot =
                assemble_cst_volumetric_divergence_2d(&rot_pos, &tris, &couplings, &all_free)
                    .expect("B_div rot");
            let mut div_rot = vec![0.0f64; n0];
            b_rot.apply(&u_rot, &mut div_rot).expect("B_rot u_rot");
            let max_err = div_base
                .iter()
                .zip(&div_rot)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_err < 1e-12,
                "SO(2) rotation invariance violated at theta={theta}: max_err={max_err:.3e}"
            );
        }

        // Rigid-body translation + infinitesimal rotation must have identically zero divergence.
        let mut u_rigid = vec![0.0f64; 2 * n0];
        for (i, &[x, y]) in base_pos.iter().enumerate() {
            u_rigid[2 * i] = 0.25 - 0.7 * y;
            u_rigid[2 * i + 1] = -0.4 + 0.7 * x;
        }
        let mut div_rigid = vec![0.0f64; n0];
        b_base.apply(&u_rigid, &mut div_rigid).expect("B u_rigid");
        let rigid_err = div_rigid.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(
            rigid_err < 1e-12,
            "rigid motion produced nonzero divergence: {rigid_err:.3e}"
        );

        // Verify Skew-Dirac power conservation and non-negative entropy production S_dot >= 0.
        let rep = run_coupled_chip_dirac_schur(
            nx,
            ny,
            1.0e3,
            &ZeroModelAccelerator,
            DiracSchurConfig::default(),
        )
        .expect("dirac_schur");
        assert!(rep.skew_report.converged && rep.skew_report.rel_res < 1e-8);
        let t_ref = 300.0f64;
        let t_min = rep
            .thermo_mech_dt
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let t_shift = if t_ref + t_min > 1.0 {
            t_ref
        } else {
            1.0 - t_min + t_ref
        };
        let mut s_dot_cond = 0.0f64;
        let mut edge_diss = Vec::with_capacity(complex.n1);
        let mut edge_temp = Vec::with_capacity(complex.n1);
        for &[u, v] in &complex.edge_nodes {
            let tu = t_shift + rep.thermo_mech_dt[u as usize];
            let tv = t_shift + rep.thermo_mech_dt[v as usize];
            let dt_edge = tu - tv;
            let diss = dt_edge * dt_edge;
            s_dot_cond += diss / (tu * tv);
            edge_diss.push(diss);
            edge_temp.push(0.5 * (tu + tv));
        }
        let s_dot_port = AtomPortLaw::entropy_production(&edge_diss, &edge_temp);
        assert!(
            s_dot_cond >= 0.0 && s_dot_port >= 0.0,
            "entropy production must be non-negative: cond={s_dot_cond}, port={s_dot_port}"
        );
    }

    #[test]
    fn cochain_field_solver_2d_poisson_joule_diffusion_and_cst_elasticity() {
        // Default axiom_mask == 0 resolves to CHIP_PDE (POISSON | DIFFUSION | ELASTICITY).
        let cfg = CochainFieldConfig {
            dims: [6, 6, 1],
            voxel_size: 1.0e-3,
            axiom_mask: AxiomMask(0),
            ..CochainFieldConfig::default()
        };
        let mut solver = CochainFieldSolver::new(cfg).expect("2D CochainFieldSolver");
        assert_eq!(solver.config.axiom_mask, AxiomMask::CHIP_PDE);
        assert_eq!(solver.node_count(), 36);

        let mut i_ext = vec![0.0; solver.node_count()];
        i_ext[0] = 5.0; // Inject 5 A at corner 0 (ground is last vertex)
        let m1 = solver
            .step_with_accelerator(0.05, Some(&i_ext), None, &ZeroModelAccelerator)
            .expect("step 1");
        assert!(m1.joule_heat_w > 0.0, "Ohmic Joule heat must be positive");
        assert!(
            m1.peak_temp_k > solver.config.ambient_temp_k,
            "Joule heating must raise die temperature: {}",
            m1.peak_temp_k
        );
        assert!(
            m1.thermal_audit.is_exact(1e-10),
            "thermal energy/entropy audit must be exact: {:?}",
            m1.thermal_audit
        );
        assert!(
            m1.thermal_audit.min_entropy_production >= 0.0,
            "entropy production must be >= 0"
        );
        assert!(
            m1.max_warpage_m > 0.0,
            "thermo-elastic warpage must respond to temperature rise"
        );
        assert!(solver.entropy() > 0.0 && solver.energy() > 0.0);
    }

    #[test]
    fn cochain_field_solver_3d_maxwell_hodge_aux_preserves_div_b_zero_and_heats_die() {
        let cfg = CochainFieldConfig {
            dims: [4, 4, 3],
            voxel_size: 2.0e-3,
            axiom_mask: AxiomMask::MAXWELL
                .union(AxiomMask::DIFFUSION)
                .union(AxiomMask::ELASTICITY),
            ..CochainFieldConfig::default()
        };
        let mut solver = CochainFieldSolver::new(cfg).expect("3D Maxwell CochainFieldSolver");
        assert_eq!(solver.node_count(), 48);
        assert!(solver.edge_count() > 0 && solver.face_count() > 0);

        // Drive an edge current loop on several interior edges.
        let mut j_edge = vec![0.0; solver.edge_count()];
        for (idx, val) in j_edge.iter_mut().enumerate().take(6) {
            *val = if idx % 2 == 0 { 12.0 } else { -8.0 };
        }
        let m = solver
            .step_with_accelerator(1.0e-4, None, Some(&j_edge), &ZeroModelAccelerator)
            .expect("3D Maxwell step");
        assert!(
            solver.hodge_precond.is_some(),
            "Maxwell branch must build and retain HodgeAuxPreconditioner"
        );
        assert!(
            m.maxwell_residual < 1e-9,
            "Hiptmair-Xu preconditioned Maxwell solve must converge: res={}",
            m.maxwell_residual
        );
        assert!(
            m.max_div_b < 1e-12,
            "Faraday update B -= dt d1 E must satisfy d2 B == 0 exactly: max_div_b={}",
            m.max_div_b
        );
        assert!(
            m.joule_heat_w > 0.0,
            "eddy currents must produce Joule heat"
        );
        assert!(m.thermal_audit.is_exact(1e-10));
        assert!(
            m.max_warpage_m > 0.0,
            "3D thermo-elastic warpage must be nonzero"
        );

        // External thermal port flux injection must further heat the thermal reservoir.
        let t_before = m.peak_temp_k;
        let ext_q = vec![0.25; solver.node_count()];
        solver.apply_external_heat_flux(&ext_q);
        let m2 = solver
            .step_with_accelerator(0.05, None, None, &ZeroModelAccelerator)
            .expect("external heat step");
        assert!(
            m2.peak_temp_k > t_before,
            "apply_external_heat_flux must raise die temperature: {t_before} -> {}",
            m2.peak_temp_k
        );
    }
}
