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

use gauge_geom::dec::{CellComplex, CsrMatrix};

use crate::accel::{SimSolveError, SimSolveResult, SpdOperator};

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

        // 3. Solve L_0 phi = rhs_0 (accelerated by optional SPD aux_precond with Adelic guard)
        let mut phi = vec![0.0; n0];
        let _ = crate::accel::solve_csr_pcg_certified_adelic_guarded(
            &self.aux_laplacian,
            &rhs_0,
            &mut phi,
            self.aux_precond.as_deref(),
            None,
            Some(&self.free_nodes),
            (self.aux_tol, self.aux_max_iters),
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
    assemble_plane_stress_cst_2d_with_material(
        dims,
        spacing,
        &|nodes| {
            let cu_frac = nodes.iter().filter(|&&v| is_copper(v)).count() as f64 / 3.0;
            (
                1.6e11 * (1.0 - cu_frac) + 1.2e11 * cu_frac,
                0.22 * (1.0 - cu_frac) + 0.34 * cu_frac,
                2.6e-6 * (1.0 - cu_frac) + 16.5e-6 * cu_frac,
            )
        },
        delta_t,
        mech_free,
    )
}

/// Assemble 2D plane-stress CST linear thermo-elasticity with arbitrary per-triangle material
/// `(E, nu, cte)` returned by `tri_material`.
pub(super) fn assemble_plane_stress_cst_2d_with_material(
    dims: (usize, usize),
    spacing: (f64, f64, f64),
    tri_material: &dyn Fn([usize; 3]) -> (f64, f64, f64),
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
                let (e_raw, nu_raw, cte) = tri_material(nodes);
                let e_mod = e_raw.max(1.0);
                let nu = nu_raw.clamp(0.0, 0.48);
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

/// Assemble full coupled 3D P1 5-tetrahedra-per-voxel Navier–Cauchy linear thermo-elasticity
/// (`3 * nx * ny * nz` DOFs `[u_x, u_y, u_z]`) including exact volumetric $(\lambda + \mu)\nabla(\nabla\cdot u)$
/// cross-axis coupling and consistent volumetric thermal eigenstrain coupling matrix `B_th` ($3 n_0 \times n_0$).
pub(super) fn assemble_navier_cauchy_3d(
    dims: [usize; 3],
    h: f64,
    (e_raw, nu_raw, cte): (f64, f64, f64),
    mech_free: &[bool],
) -> crate::accel::SimSolveResult<(CsrMatrix, CsrMatrix)> {
    let [nx, ny, nz] = dims;
    let n0 = nx * ny * nz;
    let n_dof = 3 * n0;
    let e_mod = e_raw.max(1.0);
    let nu = nu_raw.clamp(0.0, 0.48);
    let mu = e_mod / (2.0 * (1.0 + nu));
    let lam = e_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let c11 = lam + 2.0 * mu;
    let th_coeff = e_mod * cte / (1.0 - 2.0 * nu);
    let n_vox = nx.saturating_sub(1) * ny.saturating_sub(1) * nz.saturating_sub(1);
    let mut k_trips: Vec<(usize, usize, f64)> = Vec::with_capacity(n_vox * 5 * 144);
    let mut b_trips: Vec<(usize, usize, f64)> = Vec::with_capacity(n_vox * 5 * 48);

    // Alternating 5-tet parity decomposition guarantees matching diagonals across shared cube faces.
    const TETS_EVEN: [[usize; 4]; 5] = [
        [0, 1, 2, 4],
        [1, 3, 2, 7],
        [1, 4, 5, 7],
        [2, 4, 6, 7],
        [1, 2, 4, 7],
    ];
    const TETS_ODD: [[usize; 4]; 5] = [
        [0, 1, 3, 5],
        [0, 2, 3, 6],
        [0, 4, 5, 6],
        [3, 5, 6, 7],
        [0, 3, 5, 6],
    ];
    const CUBE_OFF: [[f64; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
    ];

    let idx3 = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

    for iz in 0..nz.saturating_sub(1) {
        for iy in 0..ny.saturating_sub(1) {
            for ix in 0..nx.saturating_sub(1) {
                let c_nodes = [
                    idx3(ix, iy, iz),
                    idx3(ix + 1, iy, iz),
                    idx3(ix, iy + 1, iz),
                    idx3(ix + 1, iy + 1, iz),
                    idx3(ix, iy, iz + 1),
                    idx3(ix + 1, iy, iz + 1),
                    idx3(ix, iy + 1, iz + 1),
                    idx3(ix + 1, iy + 1, iz + 1),
                ];
                let tets = if (ix + iy + iz).is_multiple_of(2) {
                    &TETS_EVEN
                } else {
                    &TETS_ODD
                };
                for tet in tets {
                    let p: [[f64; 3]; 4] = std::array::from_fn(|a| CUBE_OFF[tet[a]].map(|c| c * h));
                    let e1 = sub(p[1], p[0]);
                    let e2 = sub(p[2], p[0]);
                    let e3 = sub(p[3], p[0]);
                    let det = dot(e1, cross(e2, e3));
                    let vol = det.abs() / 6.0;
                    if vol <= 1e-30 {
                        continue;
                    }
                    let inv_6v = 1.0 / det;
                    // Exact P1 shape gradients grad(N_a) satisfying sum_a grad(N_a) == 0.
                    let g1 = cross(e2, e3).map(|v| v * inv_6v);
                    let g2 = cross(e3, e1).map(|v| v * inv_6v);
                    let g3 = cross(e1, e2).map(|v| v * inv_6v);
                    let g0 = [
                        -(g1[0] + g2[0] + g3[0]),
                        -(g1[1] + g2[1] + g3[1]),
                        -(g1[2] + g2[2] + g3[2]),
                    ];
                    let grads = [g0, g1, g2, g3];
                    let nodes: [usize; 4] = std::array::from_fn(|a| c_nodes[tet[a]]);
                    let mut dofs = [0usize; 12];
                    let mut b = [[0.0f64; 6]; 12];
                    for a in 0..4 {
                        let (gx, gy, gz) = (grads[a][0], grads[a][1], grads[a][2]);
                        dofs[3 * a] = 3 * nodes[a];
                        dofs[3 * a + 1] = 3 * nodes[a] + 1;
                        dofs[3 * a + 2] = 3 * nodes[a] + 2;
                        b[3 * a] = [gx, 0.0, 0.0, gy, 0.0, gz];
                        b[3 * a + 1] = [0.0, gy, 0.0, gx, gz, 0.0];
                        b[3 * a + 2] = [0.0, 0.0, gz, 0.0, gy, gx];
                        let w_th = 0.25 * vol * th_coeff;
                        for (ax, &g_ax) in grads[a].iter().enumerate() {
                            let row = 3 * nodes[a] + ax;
                            if mech_free[row] && g_ax != 0.0 {
                                for &tn in &nodes {
                                    b_trips.push((row, tn, w_th * g_ax));
                                }
                            }
                        }
                    }
                    for p_i in 0..12 {
                        let bp = b[p_i];
                        let db = [
                            c11 * bp[0] + lam * (bp[1] + bp[2]),
                            c11 * bp[1] + lam * (bp[0] + bp[2]),
                            c11 * bp[2] + lam * (bp[0] + bp[1]),
                            mu * bp[3],
                            mu * bp[4],
                            mu * bp[5],
                        ];
                        for q_i in 0..12 {
                            let bq = b[q_i];
                            let kpq = vol
                                * (bq[0] * db[0]
                                    + bq[1] * db[1]
                                    + bq[2] * db[2]
                                    + bq[3] * db[3]
                                    + bq[4] * db[4]
                                    + bq[5] * db[5]);
                            if kpq != 0.0 && mech_free[dofs[p_i]] && mech_free[dofs[q_i]] {
                                k_trips.push((dofs[p_i], dofs[q_i], kpq));
                            }
                        }
                    }
                }
            }
        }
    }
    for (d, &free) in mech_free.iter().enumerate() {
        if !free {
            k_trips.push((d, d, 1.0));
        }
    }
    let k_mech = CsrMatrix::from_triplets(n_dof, n_dof, &k_trips)
        .map_err(|e| crate::accel::SimSolveError::Backend(e.to_string()))?;
    let b_th = CsrMatrix::from_triplets(n_dof, n0, &b_trips)
        .map_err(|e| crate::accel::SimSolveError::Backend(e.to_string()))?;
    Ok((k_mech, b_th))
}

pub(super) fn assemble_cst_volumetric_divergence_2d_impl(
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

pub(super) fn build_chip_thermal_surface_mesh(
    dims: [usize; 3],
    origin: [f64; 3],
    voxel_size: f64,
    ambient_temp_k: f64,
    node_pos: &[[f64; 3]],
    warpage_u: &[f64],
    temps: &[f64],
) -> super::generic::ChipThermalSurfaceMesh {
    let [nx, ny, nz] = dims;
    if nx < 2 || ny < 2 {
        return super::generic::ChipThermalSurfaceMesh::default();
    }
    let (h, is_3d, n0) = (voxel_size.max(1e-5), nz >= 2, node_pos.len());
    let (mut pos, mut rest, mut tris, mut cols) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let node_w = |idx: usize, z_off: f64| -> ([f64; 3], [f64; 3]) {
        let p = node_pos.get(idx).copied().unwrap_or([0.0; 3]);
        let r = [origin[0] + p[0], origin[1] + p[1], origin[2] + p[2] + z_off];
        let d = if is_3d && 3 * idx + 2 < warpage_u.len() {
            [
                warpage_u[3 * idx],
                warpage_u[3 * idx + 1],
                warpage_u[3 * idx + 2],
            ]
        } else if !is_3d && 2 * idx + 1 < warpage_u.len() {
            [warpage_u[2 * idx], warpage_u[2 * idx + 1], 0.0]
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
            t_sum += temps.get(idx).copied().unwrap_or(ambient_temp_k);
        }
        let u = ((0.25 * t_sum - ambient_temp_k).max(0.0) / 80.0).clamp(0.0, 1.0) as f32;
        let rgb = [
            (0.18 + 0.80 * u).clamp(0.0, 1.0),
            (0.22 + 0.56 * u * (1.2 - 0.4 * u)).clamp(0.0, 1.0),
            (0.28 * (1.0 - u) + 0.30 * u * u).clamp(0.0, 1.0),
        ];
        tris.extend_from_slice(&[[base, base + 1, base + 2], [base, base + 2, base + 3]]);
        cols.extend_from_slice(&[rgb, rgb]);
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
        let id = |i: usize, j: usize, k: usize| ((k * ny + j) * nx + i).min(n0.saturating_sub(1));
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
    super::generic::ChipThermalSurfaceMesh {
        positions: pos,
        rest_positions: rest,
        triangles: tris,
        tri_colors: cols,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{
        solve_csr_pcg, AxiomMask, DeflationBasis, DimensionlessOperatorSpec,
        OwnedBnnDeflatedOperator,
    };
    use gauge_geom::dec::HodgeStar;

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
