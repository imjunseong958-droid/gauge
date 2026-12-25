//! Hiptmair–Xu (2007) Discrete Exterior Hodge Auxiliary-Space Preconditioner for $C^1$
//! curl-curl Maxwell (`M`) operators $K_M = d_1^\top \star_2^{\mu^{-1}} d_1 + \star_1^\beta$.
//!
//! Because [`CellComplex`] satisfies $d_1 d_0 \equiv 0$, every discrete gradient $e = d_0 \phi$
//! lies identically in $\ker(d_1)$, causing standard Jacobi/AMG smoothers to stall when
//! $\beta \ll \mu^{-1}$. Combining a diagonal $C^1$ smoother with an exact $C^0$ nodal Poisson
//! auxiliary solve on $L_0 = d_0^\top \star_1^\beta d_0$:
//! $$B_{\text{HX}} r = D_{K_M}^{-1} r + d_0 L_0^{-1} d_0^\top r$$
//! yields a strictly symmetric positive-definite [`SpdOperator`] with mesh- and $\beta$-robust
//! preconditioning that composes directly with `GEODE 0006` [`crate::accel::BnnDeflatedOperator`].

use std::fmt;
use std::sync::Arc;

use kerf_geom::dec::{CellComplex, CsrMatrix};

use crate::accel::{solve_csr_pcg, SimSolveError, SimSolveResult, SpdOperator};

/// Strictly SPD Hiptmair–Xu auxiliary-space preconditioner for $C^1$ curl-curl systems.
#[derive(Clone)]
pub struct HodgeAuxPreconditioner {
    d0: CsrMatrix,
    aux_laplacian: CsrMatrix,
    inv_diag_edge: Vec<f64>,
    free_nodes: Vec<bool>,
    free_edges: Vec<bool>,
    aux_precond: Option<Arc<dyn SpdOperator>>,
    aux_tol: f64,
    aux_max_iters: usize,
}

impl fmt::Debug for HodgeAuxPreconditioner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HodgeAuxPreconditioner")
            .field("n0", &self.d0.n_cols)
            .field("n1", &self.d0.n_rows)
            .field("has_aux_precond", &self.aux_precond.is_some())
            .field("aux_tol", &self.aux_tol)
            .field("aux_max_iters", &self.aux_max_iters)
            .finish()
    }
}

fn ground_ungrounded_components(
    n0: usize,
    edge_nodes: &[[u32; 2]],
    f_edges: &[bool],
    f_nodes: &mut [bool],
) {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n0];
    for (ei, &[u, v]) in edge_nodes.iter().enumerate() {
        if !f_edges[ei] {
            continue;
        }
        let (a, b) = (u as usize, v as usize);
        if a < n0 && b < n0 && a != b {
            adj[a].push(b);
            adj[b].push(a);
        }
    }
    let mut visited = vec![false; n0];
    let mut stack = Vec::new();
    for start in 0..n0 {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut has_pin = !f_nodes[start];
        while let Some(u) = stack.pop() {
            for &nbr in &adj[u] {
                if !visited[nbr] {
                    visited[nbr] = true;
                    has_pin |= !f_nodes[nbr];
                    stack.push(nbr);
                }
            }
        }
        if !has_pin {
            f_nodes[start] = false;
        }
    }
}

impl HodgeAuxPreconditioner {
    /// Build a Hiptmair–Xu preconditioner from `complex` (`d1 * d0 == 0`), the assembled curl-curl
    /// edge matrix `k_curl_curl`, per-edge mass/conductivity weights `star1_beta`, and optional
    /// free-node / free-edge Dirichlet masks. Automatically grounds one vertex in every ungrounded
    /// connected component so $L_0$ is strictly SPD even on multi-component meshes.
    pub fn build(
        complex: &CellComplex,
        k_curl_curl: &CsrMatrix,
        star1_beta: &[f64],
        free_nodes: Option<Vec<bool>>,
        free_edges: Option<Vec<bool>>,
    ) -> SimSolveResult<Self> {
        complex
            .verify_de_rham_exactness()
            .map_err(|e| SimSolveError::InvalidInput(e.to_string()))?;
        let n0 = complex.n0;
        let n1 = complex.n1;
        if k_curl_curl.n_rows != n1 || k_curl_curl.n_cols != n1 || star1_beta.len() != n1 {
            return Err(SimSolveError::InvalidInput(
                "HodgeAuxPreconditioner matrix/weight dimension mismatch with CellComplex::n1"
                    .to_owned(),
            ));
        }
        let f_edges = free_edges
            .filter(|m| m.len() == n1)
            .unwrap_or_else(|| vec![true; n1]);
        let mut f_nodes = free_nodes
            .filter(|m| m.len() == n0)
            .unwrap_or_else(|| vec![true; n0]);
        ground_ungrounded_components(n0, &complex.edge_nodes, &f_edges, &mut f_nodes);

        let mut masked_beta = vec![0.0; n1];
        for i in 0..n1 {
            if f_edges[i] {
                masked_beta[i] = star1_beta[i].max(1e-12);
            }
        }
        let mut pin_shift = vec![0.0; n0];
        for i in 0..n0 {
            if !f_nodes[i] {
                pin_shift[i] = 1.0;
            }
        }
        let aux_laplacian = complex
            .assemble_laplacian_0(&masked_beta, Some(&pin_shift))
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;

        let diag = k_curl_curl.diagonal();
        let inv_diag_edge: Vec<f64> = (0..n1)
            .map(|i| {
                if f_edges[i] && diag[i].is_finite() && diag[i] > 1e-18 {
                    1.0 / diag[i]
                } else {
                    0.0
                }
            })
            .collect();

        Ok(Self {
            d0: complex.d0.clone(),
            aux_laplacian,
            inv_diag_edge,
            free_nodes: f_nodes,
            free_edges: f_edges,
            aux_precond: None,
            aux_tol: 1e-10,
            aux_max_iters: (n0 * 2).clamp(64, 512),
        })
    }

    /// Attach an SPD auxiliary preconditioner (e.g. multigrid or `GEODE 0006` BNN deflation on
    /// [`Self::aux_laplacian`]) so inner $L_0$ solves scale linearly with mesh size.
    pub fn with_aux_preconditioner(mut self, precond: Arc<dyn SpdOperator>) -> Self {
        self.aux_precond = Some(precond);
        self
    }

    /// Access the grounded SPD auxiliary 0-form Laplacian $L_0 = d_0^\top \star_1^\beta d_0$.
    pub fn aux_laplacian(&self) -> &CsrMatrix {
        &self.aux_laplacian
    }

    /// Access the grounded free-node mask used by $L_0$.
    pub fn free_nodes(&self) -> &[bool] {
        &self.free_nodes
    }
}

impl SpdOperator for HodgeAuxPreconditioner {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        let n1 = self.d0.n_rows;
        let n0 = self.d0.n_cols;
        if r.len() != n1 || z_out.len() != n1 {
            return Err(SimSolveError::InvalidInput(
                "HodgeAuxPreconditioner vector length mismatch".to_owned(),
            ));
        }

        // 1. Edge diagonal smoother: z = D^{-1} r
        let mut r_masked = vec![0.0; n1];
        for i in 0..n1 {
            if self.free_edges[i] {
                r_masked[i] = r[i];
                z_out[i] = r[i] * self.inv_diag_edge[i];
            } else {
                z_out[i] = 0.0;
            }
        }

        // 2. Auxiliary nodal projection: rhs_0 = d0^T r_masked
        let mut rhs_0 = vec![0.0; n0];
        self.d0
            .apply_transpose(&r_masked, &mut rhs_0)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        for (v, &f) in rhs_0.iter_mut().zip(&self.free_nodes) {
            if !f {
                *v = 0.0;
            }
        }

        // 3. Solve L_0 phi = rhs_0 (accelerated by optional SPD aux_precond)
        let mut phi = vec![0.0; n0];
        let _ = solve_csr_pcg(
            &self.aux_laplacian,
            &rhs_0,
            &mut phi,
            self.aux_precond.as_deref(),
            Some(&self.free_nodes),
            self.aux_tol,
            self.aux_max_iters,
        )?;

        // 4. Lift back to C^1: z += d0 phi
        let mut grad_phi = vec![0.0; n1];
        self.d0
            .apply(&phi, &mut grad_phi)
            .map_err(|e| SimSolveError::Backend(e.to_string()))?;
        for i in 0..n1 {
            if self.free_edges[i] {
                z_out[i] += grad_phi[i];
            }
        }
        Ok(())
    }
}

/// Assemble 2D plane-stress CST linear thermo-elasticity (`2 * nx * ny` DOFs `[u_x, u_y]`)
/// with heterogeneous Copper/Silicon `(E, nu, cte)` and thermal eigenstrain load `f_th`.
pub(super) fn assemble_plane_stress_cst_2d(
    dims: (usize, usize),
    spacing: (f64, f64, f64),
    is_copper: &dyn Fn(usize) -> bool,
    delta_t: &[f64],
    mech_free: &[bool],
) -> crate::accel::SimSolveResult<(CsrMatrix, Vec<f64>)> {
    let ((nx, ny), (hx, hy, hz)) = (dims, spacing);
    let n_dof = 2 * nx * ny;
    let area = 0.5 * hx * hy;
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity((nx - 1) * (ny - 1) * 72);
    let mut f_th = vec![0.0f64; n_dof];
    let tris_spec = [
        (
            [0usize, 1, 3],
            [-1.0 / hx, 1.0 / hx, 0.0],
            [0.0, -1.0 / hy, 1.0 / hy],
        ),
        (
            [0usize, 3, 2],
            [0.0, 1.0 / hx, -1.0 / hx],
            [-1.0 / hy, 0.0, 1.0 / hy],
        ),
    ];
    for j in 0..(ny - 1) {
        for i in 0..(nx - 1) {
            let q = [
                j * nx + i,
                j * nx + i + 1,
                (j + 1) * nx + i,
                (j + 1) * nx + i + 1,
            ];
            for &(loc, gx, gy) in &tris_spec {
                let nodes = [q[loc[0]], q[loc[1]], q[loc[2]]];
                let cu_frac = nodes.iter().filter(|&&v| is_copper(v)).count() as f64 / 3.0;
                let e_mod = 1.6e11 * (1.0 - cu_frac) + 1.2e11 * cu_frac;
                let nu = 0.22 * (1.0 - cu_frac) + 0.34 * cu_frac;
                let cte = 2.6e-6 * (1.0 - cu_frac) + 16.5e-6 * cu_frac;
                let dt_avg = (delta_t[nodes[0]] + delta_t[nodes[1]] + delta_t[nodes[2]]) / 3.0;
                let c = e_mod / (1.0 - nu * nu);
                let g_shear = 0.5 * c * (1.0 - nu);
                let th_stress = hz * area * (e_mod * cte * dt_avg / (1.0 - nu));
                let mut dofs = [0usize; 6];
                let mut b = [[0.0f64; 3]; 6];
                for a in 0..3 {
                    dofs[2 * a] = 2 * nodes[a];
                    dofs[2 * a + 1] = 2 * nodes[a] + 1;
                    b[2 * a] = [gx[a], 0.0, gy[a]];
                    b[2 * a + 1] = [0.0, gy[a], gx[a]];
                    if mech_free[dofs[2 * a]] {
                        f_th[dofs[2 * a]] += th_stress * gx[a];
                    }
                    if mech_free[dofs[2 * a + 1]] {
                        f_th[dofs[2 * a + 1]] += th_stress * gy[a];
                    }
                }
                for p in 0..6 {
                    let db = [
                        c * (b[p][0] + nu * b[p][1]),
                        c * (nu * b[p][0] + b[p][1]),
                        g_shear * b[p][2],
                    ];
                    for qq in 0..6 {
                        let kpq =
                            hz * area * (b[qq][0] * db[0] + b[qq][1] * db[1] + b[qq][2] * db[2]);
                        if kpq != 0.0 {
                            triplets.push((dofs[p], dofs[qq], kpq));
                        }
                    }
                }
            }
        }
    }
    for (d, &free) in mech_free.iter().enumerate() {
        if !free {
            triplets.push((d, d, 1.0));
        }
    }
    let k_mech = CsrMatrix::from_triplets(n_dof, n_dof, &triplets)
        .map_err(|e| crate::accel::SimSolveError::Backend(e.to_string()))?;
    Ok((k_mech, f_th))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{
        AxiomMask, DeflationBasis, DimensionlessOperatorSpec, OwnedBnnDeflatedOperator,
    };
    use kerf_geom::dec::HodgeStar;

    #[test]
    fn hodge_aux_preconditioner_accelerates_low_frequency_curl_curl_maxwell() {
        let c = CellComplex::from_grid_2d(8, 8, 1.0, 1.0).expect("2d grid");
        let hs = HodgeStar::unit(&c);
        // Low-frequency Maxwell: beta = 1e-4 << 1/mu = 1.0 creates a huge near-kernel im(d0).
        let beta = vec![1e-4; c.n1];
        let k_m = c.assemble_curl_curl_1(&hs.star2, &beta).expect("K_M");
        let hx = HodgeAuxPreconditioner::build(&c, &k_m, &beta, None, None).expect("HX");

        // Construct RHS with both gradient (in im(d0)) and solenoidal components.
        let phi_src: Vec<f64> = (0..c.n0)
            .map(|i| ((i % 8) as f64 * 0.4).sin() * ((i / 8) as f64 * 0.3).cos())
            .collect();
        let mut rhs = vec![0.0; c.n1];
        c.grad_0(&phi_src, &mut rhs).expect("grad");
        for (i, r) in rhs.iter_mut().enumerate() {
            *r += 0.25 * ((i as f64) * 0.7).cos();
        }

        let mut x_jac = vec![0.0; c.n1];
        let mut x_hx = vec![0.0; c.n1];
        let (it_jac, res_jac) =
            solve_csr_pcg(&k_m, &rhs, &mut x_jac, None, None, 1e-8, 800).expect("jac");
        let (it_hx, res_hx) =
            solve_csr_pcg(&k_m, &rhs, &mut x_hx, Some(&hx), None, 1e-8, 800).expect("hx");

        assert!(res_hx <= 1e-8, "HX residual failed: {res_hx}");
        assert!(
            it_hx * 3 <= it_jac || (res_jac > 1e-6 && res_hx <= 1e-8),
            "Hiptmair-Xu must achieve >= 3x speedup on low-freq Maxwell: HX={it_hx} ({res_hx:.2e}) vs Jac={it_jac} ({res_jac:.2e})"
        );

        // Attach BNN deflation as L_0 aux preconditioner and verify identical convergence.
        let pos: Vec<[f32; 3]> = c
            .node_pos
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let l0_spec = DimensionlessOperatorSpec::from_csr(
            hx.aux_laplacian(),
            pos,
            hx.free_nodes().to_vec(),
            0,
            AxiomMask::POISSON,
        )
        .expect("l0 spec");
        let v_null = vec![vec![1.0; c.n0]];
        let basis =
            DeflationBasis::from_raw_columns(&l0_spec, &[], &v_null, 1, 2.0 / 3.0).expect("basis");
        let aux_op = Arc::new(OwnedBnnDeflatedOperator::new(l0_spec, basis, None, true));
        let hx_pre = hx.with_aux_preconditioner(aux_op);
        let mut x_pre = vec![0.0; c.n1];
        let (_, res_pre) =
            solve_csr_pcg(&k_m, &rhs, &mut x_pre, Some(&hx_pre), None, 1e-8, 800).expect("hx_pre");
        assert!(res_pre <= 1e-8, "HX+aux_precond residual failed: {res_pre}");
    }

    #[test]
    fn hodge_aux_grounds_every_disconnected_component() {
        // Two disconnected triangles (6 vertices, 6 edges, 2 faces).
        let pos = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
        ];
        let tris = [[0, 1, 2], [3, 4, 5]];
        let c = CellComplex::from_triangle_mesh(&pos, &tris).expect("disconnected mesh");
        let hs = HodgeStar::unit(&c);
        let beta = vec![1e-4; c.n1];
        let k_m = c.assemble_curl_curl_1(&hs.star2, &beta).expect("K_M");
        let hx = HodgeAuxPreconditioner::build(&c, &k_m, &beta, None, None).expect("HX");
        // Both component roots (vertex 0 and vertex 3) must be grounded so L_0 is SPD.
        assert!(!hx.free_nodes()[0]);
        assert!(!hx.free_nodes()[3]);
        assert_eq!(hx.free_nodes().iter().filter(|&&f| !f).count(), 2);

        let rhs = vec![0.3, -0.5, 0.2, 0.4, -0.1, 0.6];
        let mut x = vec![0.0; c.n1];
        let (_, res) = solve_csr_pcg(&k_m, &rhs, &mut x, Some(&hx), None, 1e-10, 200).expect("pcg");
        assert!(res <= 1e-10, "disconnected HX solve failed: {res}");
    }
}
