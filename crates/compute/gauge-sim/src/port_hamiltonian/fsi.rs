//! Track 9 Monolithic Added-Mass FSI saddle-point solver on [`CoupledPhsWorld`].
//!
//! Solves the symmetric indefinite fluid-structure saddle-point system
//! $$\begin{pmatrix} A & B^\top \\ B & -C \end{pmatrix}\begin{pmatrix}\bar{v}\\ p\end{pmatrix}
//!   = \begin{pmatrix} f_v \\ g_p \end{pmatrix}$$
//! via Paige–Saunders Preconditioned MINRES with block-diagonal SPD preconditioning
//! $\operatorname{blkdiag}(P_u, P_p)$ supplied by [`PhysicsAccelerator`] (falling back
//! automatically to the exact diagonal Schur complement $D_S = \operatorname{diag}(C) + \operatorname{diag}(B D_A^{-1} B^\top)$).

use super::{
    dot3, solve_coupled_dirac_schur_spd, AtomDiracPort, CoupledDiracSchurReport, CoupledPhsWorld,
    CoupledSpdInterface, EnergyBalanceReport, GenericLinearProblem, PortEndpoint,
};
use crate::accel::{
    solve_preconditioned_minres, AmortizedDeflationCache, AxiomMask, BnnDeflatedOperator,
    DeflationBasis, DimensionlessOperatorSpec, DiracSchurConfig, MinresConfig, PhysicsAccelerator,
    PhysicsGraph, SaddlePreconditioner, SimSolveError, SimSolveResult, SubsystemDeflation,
};

/// Convergence telemetry for Track 9 monolithic Added-Mass FSI saddle-point / Skew-Dirac solves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonolithicFsiReport {
    pub minres_iters: usize,
    pub residual_norm: f64,
    pub converged: bool,
    pub fallback_used: bool,
    pub pressure_norm: f64,
    pub dirac_schur_used: bool,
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
    /// Assemble the exact `3*(nb + nv)` SPD midpoint CSR matrix $A$, node positions, and free mask.
    fn assemble_midpoint_csr(
        &self,
        dt: f64,
    ) -> SimSolveResult<(gauge_geom::dec::CsrMatrix, Vec<[f32; 3]>, Vec<bool>)> {
        let dt = if dt.is_finite() {
            dt.max(1e-6)
        } else {
            1.0 / 60.0
        };
        let nb = self.bodies.len();
        let nv = self.surface_spec.rest_positions().len();
        let (n_nodes, d) = (nb + nv, 3 * (nb + nv));
        let op = self.surface_spec.operator();
        let area_mass = op.mass();

        let (mut free_node, mut diag, mut node_pos) = (
            Vec::with_capacity(n_nodes),
            vec![0.0f64; n_nodes],
            Vec::with_capacity(d),
        );
        for (i, b) in self.bodies.iter().enumerate() {
            let f = b.mass > 0.0;
            free_node.push(f);
            diag[i] = if f {
                (b.mass + 0.5 * dt * b.damping.max(0.0)).max(1e-12)
            } else {
                1.0
            };
            let p32 = [
                b.position[0] as f32,
                b.position[1] as f32,
                b.position[2] as f32,
            ];
            node_pos.extend_from_slice(&[p32, p32, p32]);
        }
        let ks = self.surface_spec.stretch_stiffness.max(0.0);
        let kb = self.surface_spec.bending_stiffness.max(0.0);
        for i in 0..nv {
            let m = self.surface_spec.area_density * area_mass[i];
            let f = !self.surface_spec.pinned.get(i).copied().unwrap_or(false) && m > 0.0;
            free_node.push(f);
            let mut dm = if f {
                (m * (1.0 + 0.5 * dt * self.surface_rayleigh_damping.max(0.0))).max(1e-12)
            } else {
                1.0
            };
            if f && kb > 0.0 {
                dm += 0.25 * dt * dt * kb * op.diag_bilaplacian_scaled()[i];
            }
            diag[nb + i] = dm;
            let p = self.surface_state.positions[i];
            let p32 = [p[0] as f32, p[1] as f32, p[2] as f32];
            node_pos.extend_from_slice(&[p32, p32, p32]);
        }
        let free_mask: Vec<bool> = free_node.iter().flat_map(|&f| [f, f, f]).collect();

        let mut triplets = Vec::with_capacity(d + op.col_idx().len() * 3 + self.ports.len() * 12);
        if ks > 0.0 {
            let scale = 0.25 * dt * dt * ks;
            let (rp, ci, pw) = (op.row_ptr(), op.col_idx(), op.positive_weights());
            for u in 0..nv {
                for idx in rp[u]..rp[u + 1] {
                    let v = ci[idx];
                    if v <= u || v >= nv {
                        continue;
                    }
                    let k = scale * pw[idx];
                    let (nu, nv_idx) = (nb + u, nb + v);
                    if k.is_finite() && k > 0.0 {
                        if free_node[nu] {
                            diag[nu] += k;
                        }
                        if free_node[nv_idx] {
                            diag[nv_idx] += k;
                        }
                        if free_node[nu] && free_node[nv_idx] {
                            for a in 0..3 {
                                triplets.push((3 * nu + a, 3 * nv_idx + a, -k));
                                triplets.push((3 * nv_idx + a, 3 * nu + a, -k));
                            }
                        }
                    }
                }
            }
        }
        for p in &self.ports {
            let (ia, ib) = (self.endpoint_dof(p.a), self.endpoint_dof(p.b));
            let k = 0.5 * dt * p.damping.max(0.0) + 0.25 * dt * dt * p.stiffness.max(0.0);
            if ia != ib && k.is_finite() && k > 0.0 {
                if free_node[ia] {
                    diag[ia] += k;
                }
                if free_node[ib] {
                    diag[ib] += k;
                }
                if free_node[ia] && free_node[ib] {
                    for a in 0..3 {
                        triplets.push((3 * ia + a, 3 * ib + a, -k));
                        triplets.push((3 * ib + a, 3 * ia + a, -k));
                    }
                }
            }
        }
        for (i, &di) in diag.iter().enumerate() {
            let val = if free_node[i] { di.max(1e-12) } else { 1.0 };
            for a in 0..3 {
                triplets.push((3 * i + a, 3 * i + a, val));
            }
        }
        let k_mat = gauge_geom::dec::CsrMatrix::from_triplets(d, d, &triplets)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        Ok((k_mat, node_pos, free_mask))
    }

    /// Assemble the exact `3*(nb + nv)` SPD midpoint operator
    /// $A = M + \tfrac{h}{2} R + \tfrac{h^2}{4} K_{\text{coupled}}$ into a GEODE 0006
    /// [`DimensionlessOperatorSpec`].
    pub fn build_operator_spec(&self, dt: f64) -> SimSolveResult<DimensionlessOperatorSpec> {
        let (k_mat, node_pos, free_mask) = self.assemble_midpoint_csr(dt)?;
        DimensionlessOperatorSpec::from_csr(&k_mat, node_pos, free_mask, 0, AxiomMask::ELASTICITY)
    }

    /// Convert cross-domain rigid↔surface [`super::CouplingPort`]s into an [`AtomDiracPort`] and
    /// exact cospan restriction operators `(b_rigid, b_surface)` for zero-shot Dirac–Schur composition.
    pub fn build_dirac_port(
        &self,
        dt: f64,
    ) -> SimSolveResult<(
        AtomDiracPort,
        gauge_geom::dec::CsrMatrix,
        gauge_geom::dec::CsrMatrix,
    )> {
        let (na, nc) = (
            self.bodies.len() * 3,
            self.surface_spec.rest_positions().len() * 3,
        );
        let (mut ba_trip, mut bc_trip, mut b_dirac_trip) = (Vec::new(), Vec::new(), Vec::new());
        let mut n_if = 0usize;
        for p in &self.ports {
            let k = 0.5 * dt * p.damping.max(0.0) + 0.25 * dt * dt * p.stiffness.max(0.0);
            if !(k.is_finite() && k > 0.0) {
                continue;
            }
            let pair = match (p.a, p.b) {
                (PortEndpoint::RigidBody(rb), PortEndpoint::SurfaceVertex(sv))
                | (PortEndpoint::SurfaceVertex(sv), PortEndpoint::RigidBody(rb)) => Some((rb, sv)),
                _ => None,
            };
            if let Some((rb, sv)) = pair {
                let s = k.sqrt();
                for a in 0..3 {
                    ba_trip.push((n_if, rb * 3 + a, s));
                    bc_trip.push((n_if, sv * 3 + a, s));
                    b_dirac_trip.push((sv * 3 + a, rb * 3 + a, k));
                    n_if += 1;
                }
            }
        }
        let b_a = gauge_geom::dec::CsrMatrix::from_triplets(n_if, na, &ba_trip)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let b_c = gauge_geom::dec::CsrMatrix::from_triplets(n_if, nc, &bc_trip)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        let port = AtomDiracPort {
            name: "coupled_phs_rigid_surface_dirac".to_owned(),
            subsystem_a: 0,
            subsystem_b: 1,
            coupling_b: gauge_geom::dec::CsrMatrix::from_triplets(nc, na, &b_dirac_trip)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?,
        };
        Ok((port, b_a, b_c))
    }

    /// Advance the coupled Port-Hamiltonian world by one symplectic Implicit Midpoint tick via
    /// zero-shot Dirac–Schur algebraic composition ([`solve_coupled_dirac_schur_spd`]) from
    /// standalone rigid-body and DEC soft-surface GEODE 0006 subsystem bases (`V_rigid`, `V_surface`)
    /// with zero coupled retraining.
    pub fn step_dirac_schur(
        &mut self,
        dt: f64,
        accel: &dyn PhysicsAccelerator,
        dirac_cfg: DiracSchurConfig,
        max_iters: usize,
        tol: f64,
    ) -> SimSolveResult<(EnergyBalanceReport, CoupledDiracSchurReport)> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(SimSolveError::InvalidInput(
                "Dirac-Schur PHS step dt must be finite and > 0".to_owned(),
            ));
        }
        let (nb, nv) = (self.bodies.len(), self.surface_spec.rest_positions().len());
        if nb == 0 || nv == 0 {
            let energy = self.step(dt, max_iters, tol)?;
            return Ok((
                energy,
                CoupledDiracSchurReport {
                    pcg_iters: energy.cg_iters,
                    rel_res: energy.balance_residual,
                    basis_rank: 0,
                    ritz_cert: crate::accel::LanczosRitzCertificate::default(),
                },
            ));
        }
        let (h_before, _, _, _) = self.hamiltonian()?;
        let sys = self.assemble_midpoint_system(dt)?;
        let kb = self.surface_spec.bending_stiffness.max(0.0);
        // Extract standalone Subsystem A (rigid) and Subsystem C (surface) CSR blocks directly from
        // the exact midpoint matrix minus cross-domain port couplings (which live in b_a, b_c).
        let (k_full, full_pos, full_free) = self.assemble_midpoint_csr(dt)?;
        let (na, nc) = (nb * 3, nv * 3);
        let (mut ta, mut tc) = (Vec::with_capacity(na * 2), Vec::with_capacity(k_full.nnz()));
        let mut cross_diag = vec![0.0f64; nb + nv];
        for p in &self.ports {
            let k = 0.5 * dt * p.damping.max(0.0) + 0.25 * dt * dt * p.stiffness.max(0.0);
            if k.is_finite() && k > 0.0 {
                match (p.a, p.b) {
                    (PortEndpoint::RigidBody(rb), PortEndpoint::SurfaceVertex(sv))
                    | (PortEndpoint::SurfaceVertex(sv), PortEndpoint::RigidBody(rb)) => {
                        if sys.free[rb] {
                            cross_diag[rb] += k;
                        }
                        if sys.free[nb + sv] {
                            cross_diag[nb + sv] += k;
                        }
                    }
                    _ => {}
                }
            }
        }
        for r in 0..(na + nc) {
            for idx in k_full.row_ptr[r]..k_full.row_ptr[r + 1] {
                let (c, mut v) = (k_full.col_idx[idx], k_full.vals[idx]);
                if r == c {
                    v = (v - cross_diag[r / 3]).max(1e-12);
                }
                if r < na && c < na {
                    ta.push((r, c, v));
                } else if r >= na && c >= na {
                    tc.push((r - na, c - na, v));
                }
            }
        }
        let free_a = full_free[..na].to_vec();
        let free_c = full_free[na..].to_vec();
        let prob_a = GenericLinearProblem {
            k_mat: gauge_geom::dec::CsrMatrix::from_triplets(na, na, &ta)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?,
            free_mask: free_a.clone(),
            node_pos: full_pos[..na].to_vec(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::ELASTICITY,
        };
        let prob_c = GenericLinearProblem {
            k_mat: gauge_geom::dec::CsrMatrix::from_triplets(nc, nc, &tc)
                .map_err(|e| SimSolveError::Backend(e.to_string()))?,
            free_mask: free_c.clone(),
            node_pos: full_pos[na..].to_vec(),
            cochain_grade: 0,
            axiom_mask: AxiomMask::ELASTICITY,
        };

        let (spec_a, spec_c) = (
            prob_a.to_dimensionless_spec()?,
            prob_c.to_dimensionless_spec()?,
        );
        let null_a = crate::accel::rigid_body_nullspace_3dof(
            &self.bodies.iter().map(|b| b.position).collect::<Vec<_>>(),
            &free_a,
        );
        let null_c =
            crate::accel::rigid_body_nullspace_3dof(&self.surface_state.positions, &free_c);
        let build_sub_basis = |spec: &DimensionlessOperatorSpec, v_null: &[Vec<f64>]| {
            AmortizedDeflationCache::default()
                .get_or_build(spec, accel, v_null)
                .cloned()
                .unwrap_or_else(|| {
                    DeflationBasis::from_raw_columns(spec, &[], v_null, 1, 2.0 / 3.0)
                        .unwrap_or_else(|_| DeflationBasis {
                            n: spec.n,
                            rank: 0,
                            v_smoothed: Vec::new(),
                            k_v_smoothed: Vec::new(),
                            e_mat: Vec::new(),
                            e_chol: Vec::new(),
                            operator_hash: spec.material_hash,
                        })
                })
        };
        let (basis_a, basis_c) = (
            build_sub_basis(&spec_a, &null_a),
            build_sub_basis(&spec_c, &null_c),
        );

        let (_port, b_a, b_c) = self.build_dirac_port(dt)?;
        if kb > 0.0 {
            let op_coupled = self.build_operator_spec(dt)?;
            let v_ds = DeflationBasis::compose_dirac_schur_spd(
                &op_coupled,
                SubsystemDeflation {
                    op: &spec_a,
                    basis: &basis_a,
                },
                SubsystemDeflation {
                    op: &spec_c,
                    basis: &basis_c,
                },
                &b_a,
                &b_c,
                dirac_cfg,
            )?;
            let bnn = BnnDeflatedOperator::new(&op_coupled, &v_ds, None, true);
            let energy = self.step_with_preconditioner(dt, max_iters, tol, Some(&bnn))?;
            return Ok((
                energy,
                CoupledDiracSchurReport {
                    pcg_iters: energy.cg_iters,
                    rel_res: energy.balance_residual,
                    basis_rank: v_ds.rank,
                    ritz_cert: crate::accel::LanczosRitzCertificate::default(),
                },
            ));
        }

        let rhs_a: Vec<f64> = (0..nb)
            .flat_map(|i| if sys.free[i] { sys.rhs[i] } else { [0.0; 3] })
            .collect();
        let rhs_c: Vec<f64> = (0..nv)
            .flat_map(|i| {
                if sys.free[nb + i] {
                    sys.rhs[nb + i]
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let (x_a, x_c, ds_rep) = solve_coupled_dirac_schur_spd(
            &prob_a,
            &basis_a,
            &prob_c,
            &basis_c,
            (&rhs_a, &rhs_c),
            &CoupledSpdInterface {
                b_a: &b_a,
                b_c: &b_c,
                gamma: 1.0,
                dirac_cfg,
                tol,
                max_iters,
            },
        )?;
        let mut v_bar = vec![[0.0; 3]; nb + nv];
        for i in 0..nb {
            if sys.free[i] {
                v_bar[i] = [x_a[i * 3], x_a[i * 3 + 1], x_a[i * 3 + 2]];
            }
        }
        for i in 0..nv {
            if sys.free[nb + i] {
                v_bar[nb + i] = [x_c[i * 3], x_c[i * 3 + 1], x_c[i * 3 + 2]];
            }
        }
        let energy = self.commit_midpoint_velocity(
            dt,
            h_before,
            &sys,
            &v_bar,
            0.0,
            (ds_rep.pcg_iters, ds_rep.rel_res <= tol * 10.0),
        )?;
        Ok((energy, ds_rep))
    }

    /// Deterministic linearized 3-DOF rigid-body near-nullspace modes over unpinned PHS nodes.
    pub fn rigid_body_nullspace(&self) -> Vec<Vec<f64>> {
        let nb = self.bodies.len();
        let nv = self.surface_spec.rest_positions().len();
        let mut positions = Vec::with_capacity(nb + nv);
        let mut free_mask = Vec::with_capacity(3 * (nb + nv));
        for b in &self.bodies {
            positions.push(b.position);
            let f = b.mass > 0.0;
            free_mask.extend_from_slice(&[f, f, f]);
        }
        let area_mass = self.surface_spec.operator().mass();
        for i in 0..nv {
            positions.push(self.surface_state.positions[i]);
            let m = self.surface_spec.area_density * area_mass[i];
            let f = !self.surface_spec.pinned.get(i).copied().unwrap_or(false) && m > 0.0;
            free_mask.extend_from_slice(&[f, f, f]);
        }
        crate::accel::rigid_body_nullspace_3dof(&positions, &free_mask)
    }

    /// Track 9 Monolithic Added-Mass FSI step solving the coupled fluid-structure system
    /// $\begin{pmatrix} A & B^\top \\ B & -C \end{pmatrix}\begin{pmatrix}\bar{v}\\ p\end{pmatrix} = \begin{pmatrix} f_v \\ g_p \end{pmatrix}$
    /// via zero-shot Skew-Dirac deflated GMRES ([`AtomDiracPort::build_skew_dirac_solver`]) from
    /// standalone GEODE 0006 subsystem bases (`V_solid`, `V_fluid`) with guarded Preconditioned
    /// MINRES + Jacobi Schur fallback.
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
        // Exact diagonal Schur complement D_S = diag(C) + diag(L_p) + diag(B D_A^{-1} B^T).
        let mut schur_nodal: Vec<f64> = fsi.dual_diag_c.iter().map(|&c| c.max(0.0)).collect();
        for &(pi, ni, flux) in &fsi.b_entries {
            if pi < n_p && ni < n_nodes && sys.free[ni] {
                schur_nodal[pi] += dot3(flux, flux) * sys.inv_diag[ni];
            }
        }
        let mut diag_s = schur_nodal.clone();
        let mut diag_c_exact: Vec<f64> = fsi.dual_diag_c.iter().map(|&c| c.max(0.0)).collect();
        for e in &fsi.dual_graph.edges {
            let (u, v) = (e.src as usize, e.dst as usize);
            if u < n_p && v < n_p && e.stiffness > 0.0 {
                let k = f64::from(e.stiffness);
                diag_s[u] += k;
                diag_s[v] += k;
                diag_c_exact[u] += k;
                diag_c_exact[v] += k;
            }
        }
        let inv_diag_s: Vec<f64> = diag_s
            .iter()
            .map(|&d| if d > 1e-12 { 1.0 / d } else { 1.0 })
            .collect();

        let (k_solid, solid_pos, solid_free) = self.assemble_midpoint_csr(dt)?;
        let primal_spec = DimensionlessOperatorSpec::from_csr(
            &k_solid,
            solid_pos,
            solid_free,
            0,
            AxiomMask::ELASTICITY,
        )
        .ok();
        let primal_null = self.rigid_body_nullspace();
        let dual_node_pos = fsi
            .dual_graph
            .node_pos
            .clone()
            .unwrap_or_else(|| (0..n_p).map(|i| [i as f32, 0.0, 0.0]).collect());
        let build_dual_csr = |diag_vals: &[f64]| {
            let mut triplets = Vec::with_capacity(n_p + fsi.dual_graph.edges.len() * 2);
            let mut free_p = Vec::with_capacity(n_p);
            for (pi, &ds) in diag_vals.iter().enumerate().take(n_p) {
                let is_free = fsi.dual_graph.free_mask.get(pi).copied().unwrap_or(true);
                let ok = is_free && ds.is_finite() && ds > 1e-18;
                free_p.push(ok);
                triplets.push((pi, pi, if ok { ds } else { 1.0 }));
            }
            for e in &fsi.dual_graph.edges {
                let (u, v, k) = (e.src as usize, e.dst as usize, f64::from(e.stiffness));
                if u < n_p
                    && v < n_p
                    && u != v
                    && k.is_finite()
                    && k > 0.0
                    && free_p[u]
                    && free_p[v]
                {
                    triplets.push((u, v, -k));
                    triplets.push((v, u, -k));
                }
            }
            gauge_geom::dec::CsrMatrix::from_triplets(n_p, n_p, &triplets)
                .ok()
                .map(|m| (m, free_p))
        };
        let dual_exact = build_dual_csr(&diag_c_exact);
        let dual_spec = build_dual_csr(&diag_s).and_then(|(k_p, free_p)| {
            DimensionlessOperatorSpec::from_csr(
                &k_p,
                dual_node_pos.clone(),
                free_p,
                0,
                AxiomMask::POISSON | AxiomMask::STOKES,
            )
            .ok()
        });
        let dual_null: Vec<Vec<f64>> = if schur_nodal.iter().all(|&s| s <= 1e-12) && n_p > 0 {
            vec![vec![1.0; n_p]]
        } else {
            Vec::new()
        };

        let mut rhs_u = vec![0.0f64; n_u];
        for i in 0..n_nodes {
            if sys.free[i] {
                rhs_u[i * 3..i * 3 + 3].copy_from_slice(&sys.rhs[i]);
            }
        }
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

        // Zero-shot Skew-Dirac GMRES path from standalone GEODE 0006 bases (V_solid, V_fluid)
        // wired via AtomDiracPort on [[A, B^T], [-B, C]] [v_bar; p] = [rhs_u; -dual_rhs].
        let mut p_basis_opt = None;
        let mut d_basis_opt = None;
        if accel.is_active()
            && let (Some(p_spec), Some(d_spec)) = (primal_spec.as_ref(), dual_spec.as_ref())
        {
            let mut p_cache = AmortizedDeflationCache::default();
            let mut d_cache = AmortizedDeflationCache::default();
            p_basis_opt = p_cache.get_or_build(p_spec, accel, &primal_null).cloned();
            d_basis_opt = d_cache.get_or_build(d_spec, accel, &dual_null).cloned();
        }
        let dual_strictly_spd = n_p > 0
            && fsi.dual_diag_c.iter().all(|&c| c.is_finite() && c > 1e-12)
            && self.surface_spec.bending_stiffness <= 0.0;
        if dual_strictly_spd
            && let (Some(p_spec), Some(p_basis), Some((k_fluid, free_p))) = (
                primal_spec.as_ref(),
                p_basis_opt.as_ref(),
                dual_exact.as_ref(),
            )
            && let Ok(fluid_spec) = DimensionlessOperatorSpec::from_csr(
                k_fluid,
                dual_node_pos,
                free_p.clone(),
                0,
                AxiomMask::POISSON | AxiomMask::STOKES,
            )
            && let Some(fluid_basis) = AmortizedDeflationCache::default()
                .get_or_build(&fluid_spec, accel, &dual_null)
                .cloned()
        {
            let mut b_trip = Vec::with_capacity(fsi.b_entries.len() * 3);
            for &(pi, ni, flux) in &fsi.b_entries {
                if pi < n_p && ni < n_nodes && sys.free[ni] {
                    for (c, &fc) in flux.iter().enumerate() {
                        if fc != 0.0 {
                            b_trip.push((pi, ni * 3 + c, fc));
                        }
                    }
                }
            }
            if let Ok(b_csr) = gauge_geom::dec::CsrMatrix::from_triplets(n_p, n_u, &b_trip) {
                let fsi_port = AtomDiracPort {
                    name: "monolithic_fsi_dirac".to_owned(),
                    subsystem_a: 0,
                    subsystem_b: 1,
                    coupling_b: b_csr,
                };
                if let Ok(skew) = fsi_port.build_skew_dirac_solver(
                    &k_solid,
                    SubsystemDeflation {
                        op: p_spec,
                        basis: p_basis,
                    },
                    k_fluid,
                    SubsystemDeflation {
                        op: &fluid_spec,
                        basis: &fluid_basis,
                    },
                    DiracSchurConfig::default(),
                ) {
                    let neg_dual_rhs: Vec<f64> = fsi.dual_rhs.iter().map(|&r| -r).collect();
                    let (mut x_u, mut x_p) = (vec![0.0; n_u], vec![0.0; n_p]);
                    if let Ok(sres) = skew.solve(
                        &rhs_u,
                        &neg_dual_rhs,
                        &mut x_u,
                        &mut x_p,
                        cfg.rel_tol,
                        cfg.max_iters,
                    ) && sres.converged
                        && x_u.iter().all(|v| v.is_finite())
                        && x_p.iter().all(|v| v.is_finite())
                    {
                        let (mut ru, mut rp) = (vec![0.0; n_u], vec![0.0; n_p]);
                        matvec(&x_u, &x_p, &mut ru, &mut rp);
                        let res2: f64 = ru
                            .iter()
                            .zip(&rhs_u)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f64>()
                            + rp.iter()
                                .zip(&fsi.dual_rhs)
                                .map(|(a, b)| (a - b).powi(2))
                                .sum::<f64>();
                        let rhs2: f64 = rhs_u.iter().map(|v| v * v).sum::<f64>()
                            + fsi.dual_rhs.iter().map(|v| v * v).sum::<f64>();
                        let true_rel = res2.sqrt() / rhs2.sqrt().max(1.0);
                        if true_rel <= cfg.rel_tol * 10.0 {
                            let mut v_bar = vec![[0.0; 3]; n_nodes];
                            for i in 0..n_nodes {
                                if sys.free[i] {
                                    v_bar[i] = [x_u[i * 3], x_u[i * 3 + 1], x_u[i * 3 + 2]];
                                }
                            }
                            let mut fsi_work = 0.0;
                            for &(pi, ni, flux) in &fsi.b_entries {
                                if pi < n_p && ni < n_nodes && sys.free[ni] {
                                    fsi_work -= 2.0 * x_p[pi] * dot3(flux, v_bar[ni]);
                                }
                            }
                            let energy = self.commit_midpoint_velocity(
                                dt,
                                h_before,
                                &sys,
                                &v_bar,
                                fsi_work,
                                (sres.iters, true),
                            )?;
                            let fsi_rep = MonolithicFsiReport {
                                minres_iters: sres.iters,
                                residual_norm: true_rel,
                                converged: true,
                                fallback_used: false,
                                pressure_norm: x_p.iter().map(|v| v * v).sum::<f64>().sqrt(),
                                dirac_schur_used: true,
                            };
                            return Ok((energy, fsi_rep, x_p));
                        }
                    }
                }
            }
        }

        let saddle_op: Option<Box<dyn SaddlePreconditioner>> =
            if let (Some(p_spec), Some(d_spec), Some(p_basis), Some(d_basis)) =
                (primal_spec, dual_spec, p_basis_opt, d_basis_opt)
            {
                Some(Box::new(crate::accel::BnnSaddlePreconditioner::new(
                    crate::accel::OwnedBnnDeflatedOperator::new(p_spec, p_basis, None, true),
                    crate::accel::OwnedBnnDeflatedOperator::new(d_spec, d_basis, None, true),
                )))
            } else {
                None
            };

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
        let mut solve = |inner| {
            let precond = precond_wrap(inner);
            solve_preconditioned_minres(&rhs_u, &fsi.dual_rhs, &mut matvec, Some(&precond), &cfg)
        };
        let mut sol = solve(saddle_op.as_deref());
        if saddle_op.is_some() && !sol.as_ref().is_ok_and(|sol| sol.converged) {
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
            dirac_schur_used: false,
        };
        Ok((energy, fsi_rep, p_sol))
    }
}
