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

use kerf_geom::dec::{CellComplex, CsrMatrix};

use crate::accel::{solve_csr_pcg, SimSolveError, SimSolveResult, SpdOperator};

/// Strictly SPD Hiptmair–Xu auxiliary-space preconditioner for $C^1$ curl-curl systems.
#[derive(Clone, Debug)]
pub struct HodgeAuxPreconditioner {
    d0: CsrMatrix,
    aux_laplacian: CsrMatrix,
    inv_diag_edge: Vec<f64>,
    free_nodes: Vec<bool>,
    free_edges: Vec<bool>,
    aux_tol: f64,
    aux_max_iters: usize,
}

impl HodgeAuxPreconditioner {
    /// Build a Hiptmair–Xu preconditioner from `complex` (`d1 * d0 == 0`), the assembled curl-curl
    /// edge matrix `k_curl_curl`, per-edge mass/conductivity weights `star1_beta`, and optional
    /// free-node / free-edge Dirichlet masks.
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
        let f_nodes = free_nodes
            .filter(|m| m.len() == n0)
            .unwrap_or_else(|| {
                // Ground vertex 0 when no explicit Dirichlet nodes are provided so L_0 is SPD.
                let mut m = vec![true; n0];
                if !m.is_empty() {
                    m[0] = false;
                }
                m
            });
        let f_edges = free_edges
            .filter(|m| m.len() == n1)
            .unwrap_or_else(|| vec![true; n1]);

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
            aux_tol: 1e-10,
            aux_max_iters: (n0 * 2).clamp(64, 512),
        })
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

        // 3. Solve L_0 phi = rhs_0
        let mut phi = vec![0.0; n0];
        let _ = solve_csr_pcg(
            &self.aux_laplacian,
            &rhs_0,
            &mut phi,
            None,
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

#[cfg(test)]
mod tests {
    use super::*;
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
    }
}
