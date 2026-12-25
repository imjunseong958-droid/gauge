//! Unified Radiative Transfer, Diffusion Synthetic Acceleration (DSA), 3D Volumetric Radiance
//! Cascades, 3D Mesh/Tet Subsurface Scattering (SSS), and IFT Radiative Adjoint solvers.
//!
//! Pure `ZeroModel` mathematics with zero neural-runtime dependencies: every SPD linear solve
//! automatically dispatches through the process-wide [`PhysicsAccelerator`] (such as `GEODE 0006`
//! installed by `gauge_engine::init_unified_backends()`) with exact $r^\top z > 0$ SPD guarding and
//! deterministic Jacobi fallback.

mod acoustics;
mod pcg;
mod sss;
mod volumetric;

pub use acoustics::{
    solve_multiroom_acoustic_diffusion, solve_multiroom_acoustic_laplace_decay,
    solve_scene_transfer, AcousticDiffusionConfig, AcousticDiffusionResult,
    AcousticLaplaceDecayConfig, AcousticLaplaceDecayResult, AcousticRoomGrid, CoupledRoomModel,
    SceneTransferSolver,
};
pub use pcg::{solve_spd_scalar_pcg, ScalarPcgResult};
pub use sss::{
    solve_mesh_sss, solve_radiative_adjoint_ift, solve_tet_sss, MeshSssConfig, MeshSssResult,
    RadiativeAdjointResult,
};
pub use volumetric::{
    solve_volumetric_rc_dsa, solve_volumetric_rc_dsa_adjoint_ift, solve_volumetric_rc_dsa_clumped,
    solve_volumetric_rc_dsa_grid, solve_volumetric_rc_dsa_grid_clumped,
    solve_volumetric_rc_dsa_grid_on, solve_volumetric_rc_redheffer_single_shot, DsaPrecondMode,
    VolumetricGridInput, VolumetricLightProblem, VolumetricLightSolution, VolumetricLightSolver,
    VolumetricRcAdjointResult, VolumetricRcDsaConfig, VolumetricRcDsaResult, VolumetricSeep,
    VolumetricStencil, VolumetricSurroundings, VolumetricWalls,
};

use super::{
    apply_scalar_op_guarded, physics_accelerator, PhysicsAccelerator, PhysicsCouplingKind,
    SpdOperator,
};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Direct operator-space BNN deflation threshold for structured 3D grids before switching to
/// 2-level coarse-brick V-cycle. Unstructured meshes (`grid_dims == None`) dispatch directly into
/// GEODE 0006 BNN deflation up to `UNSTRUCTURED_MAX_NODES`.
const DIRECT_GRAPH_MAX_NODES: usize = 4_096;
const UNSTRUCTURED_MAX_NODES: usize = 131_072;

/// Symmetric positive-definite sparse scalar system in undirected edge + diagonal form:
/// $(A x)_i = d_i x_i - \sum_{(i,j)} w_{ij} x_j$ with $d_i = m_i + e_i + \sum_{j \sim i} w_{ij}$.
#[derive(Clone, Debug)]
pub struct SparseSpdScalarSystem {
    pub n: usize,
    pub diag: Vec<f64>,
    pub mass: Vec<f64>,
    pub ext: Vec<f64>,
    /// Undirected edges `(u, v, conductance_w, rest_len, unit_dir)` with `u < v` and `w > 0`.
    pub edges: Vec<(u32, u32, f64, f32, [f32; 3])>,
    pub node_pos: Vec<[f32; 3]>,
    /// Canonical GEODE 0006 edge coupling kind (`ScalarFlux`, `RadiativeAniso`, or `AcousticFlux`).
    pub coupling_kind: PhysicsCouplingKind,
    /// Optional per-edge isotropy ratio $\rho_{\perp/\parallel} \in [0, 1]$ for anisotropic VEF edges.
    pub edge_iso_ratio: Option<Vec<f32>>,
}

impl SparseSpdScalarSystem {
    /// Compute `out = A * x`.
    pub fn apply(&self, x: &[f64], out: &mut [f64]) {
        for i in 0..self.n {
            out[i] = self.diag[i] * x[i];
        }
        for &(u, v, w, _, _) in &self.edges {
            let (ui, vi) = (u as usize, v as usize);
            out[ui] -= w * x[vi];
            out[vi] -= w * x[ui];
        }
    }

    /// Build 3D finite-volume reaction-diffusion SPD operator with harmonic face conductances and
    /// exact 3D Marshak vacuum boundary conductance ($\alpha_3 = 1/2$).
    pub fn build_grid_reaction_diffusion_3d(
        dims: [usize; 3],
        h: f64,
        sigma_a: &[f64],
        diff: &[f64],
    ) -> Self {
        let diff_axes: Vec<[f64; 3]> = diff.iter().map(|&d| [d, d, d]).collect();
        Self::build_grid_anisotropic_reaction_diffusion_3d(
            dims,
            h,
            sigma_a,
            &diff_axes,
            0.5,
            PhysicsCouplingKind::ScalarFlux,
        )
    }

    /// Build 3D anisotropic finite-volume reaction-diffusion SPD operator with directional face
    /// diffusivities `diff_axes[cell] = [D_x, D_y, D_z]` (e.g. Track 16 Variable Eddington Factor
    /// radiative DSA or Track 23 multi-room acoustic energy diffusion across walls & apertures).
    pub fn build_grid_anisotropic_reaction_diffusion_3d(
        dims: [usize; 3],
        h: f64,
        sigma_a: &[f64],
        diff_axes: &[[f64; 3]],
        boundary_alpha: f64,
        coupling_kind: PhysicsCouplingKind,
    ) -> Self {
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let cell_vol = h * h * h;
        let alpha_3d = boundary_alpha.max(0.0);
        let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
        let node_pos = grid_node_positions(dims, h);
        let mass: Vec<f64> = (0..n).map(|id| sigma_a[id].max(0.0) * cell_vol).collect();
        let mut diag = mass.clone();
        let mut ext = vec![0.0; n];
        let mut edges = Vec::with_capacity(n * 3);
        let mut edge_iso = Vec::with_capacity(n * 3);
        let mut has_aniso = false;

        let bnd_cond = |d_val: f64| -> f64 {
            if d_val <= 1e-18 || alpha_3d <= 1e-18 {
                0.0
            } else {
                alpha_3d * h * h / (1.0 + alpha_3d * h / (2.0 * d_val))
            }
        };

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (u, du, coords) = (idx(i, j, k), diff_axes[idx(i, j, k)], [i, j, k]);
                    for (axis, &(step, dir)) in GRID_AXES_3D.iter().enumerate() {
                        let d0 = du[axis].max(0.0);
                        if coords[axis] == 0 {
                            let g = bnd_cond(d0);
                            ext[u] += g;
                            diag[u] += g;
                        }
                        if coords[axis] + 1 < dims[axis] {
                            let v = idx(i + step[0], j + step[1], k + step[2]);
                            let dv = diff_axes[v];
                            let d1 = dv[axis].max(0.0);
                            if d0 + d1 > 1e-18 {
                                let w = (2.0 * d0 * d1 / (d0 + d1)) * h;
                                edges.push((u as u32, v as u32, w, h as f32, dir));
                                let d_mean = 0.5 * (d0 + d1);
                                let d_min_ax = (0.5 * (du[0] + dv[0]))
                                    .min(0.5 * (du[1] + dv[1]))
                                    .min(0.5 * (du[2] + dv[2]))
                                    .max(0.0);
                                let iso = if d_mean > 1e-18 {
                                    (d_min_ax / d_mean).clamp(0.05, 1.0) as f32
                                } else {
                                    1.0
                                };
                                has_aniso |= iso < 0.99;
                                edge_iso.push(iso);
                                diag[u] += w;
                                diag[v] += w;
                            }
                        } else {
                            let g = bnd_cond(d0);
                            ext[u] += g;
                            diag[u] += g;
                        }
                    }
                }
            }
        }
        Self {
            n,
            diag,
            mass,
            ext,
            edges,
            node_pos,
            coupling_kind,
            edge_iso_ratio: has_aniso.then_some(edge_iso),
        }
    }

    /// Build a 3D heterogeneous Knudsen-regime SPD scalar transport graph via the exact
    /// Redheffer Star-Product $\to$ Cayley-Dirac admittance isomorphism $Y = (I - S)(I + S)^{-1}$.
    ///
    /// Unifies High-Knudsen free-streaming voids (zero spurious absorption), Low-Knudsen harmonic
    /// 3D diffusion ($w = \frac{2 D_u D_v}{D_u + D_v} h$), thick Chandrasekhar slabs, sub-voxel
    /// GGL2 clumping (`clumping_beta`), Marshak outer boundaries, and thin-wall / portal barriers
    /// `face_barriers` as `(u, v, r_b, t_b)` (exact zero light leak when `t_b == 0`).
    pub fn build_grid_cayley_dirac_3d(
        dims: [usize; 3],
        h: f64,
        sigma_t: &[f64],
        albedo: &[f64],
        clumping_beta: Option<&[f32]>,
        face_barriers: &[(usize, usize, f64, f64)],
        coupling_kind: PhysicsCouplingKind,
    ) -> Self {
        const KNUDSEN_TAU_FLOOR: f64 = 1e-2;
        const Y_VAC_MARSHAK: f64 = 1.5;
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
        let port_area = (h * h) / 3.0;
        let node_pos = grid_node_positions(dims, h);
        let half_rt: Vec<(f64, f64)> = (0..n)
            .map(|u| {
                let tau_raw = sigma_t[u].max(0.0) * h;
                let tau_eff = tau_raw.max(KNUDSEN_TAU_FLOOR);
                let w_eff =
                    (1.0 - tau_raw * (1.0 - albedo[u].clamp(0.0, 1.0)) / tau_eff).clamp(0.0, 1.0);
                let b = clumping_beta
                    .and_then(|v| v.get(u).copied())
                    .map_or(0.0, |v| f64::from(v).clamp(0.0, 2.0));
                if b > 1e-6 {
                    let lam_p = 1.0 + b + (b * (1.0 + b)).sqrt();
                    let (lam_m, r_w) = ((1.0 + b) / lam_p, (b / (1.0 + b)).sqrt());
                    let (wm, wp) = (0.5 + 0.5 * r_w, 0.5 - 0.5 * r_w);
                    let (rm, tm) = redheffer_slab_2port(0.5 * lam_m * tau_eff, w_eff);
                    let (rp, tp) = redheffer_slab_2port(0.5 * lam_p * tau_eff, w_eff);
                    (wm * rm + wp * rp, wm * tm + wp * tp)
                } else {
                    redheffer_slab_2port(0.5 * tau_eff, w_eff)
                }
            })
            .collect();
        let barriers: BTreeMap<(usize, usize), (f64, f64)> = face_barriers
            .iter()
            .map(|&(a, b, rb, tb)| {
                let r = rb.clamp(0.0, 1.0);
                ((a.min(b), a.max(b)), (r, tb.clamp(0.0, 1.0 - r)))
            })
            .collect();
        let (mut diag, mut mass, mut ext) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut edges = Vec::with_capacity(n * 3);
        let add_bnd = |u: usize, mass: &mut [f64], ext: &mut [f64], diag: &mut [f64]| {
            let p = redheffer_to_cayley_admittance(half_rt[u].0, half_rt[u].0, half_rt[u].1);
            let inv = 1.0 / (p.g_e + p.y_r + Y_VAC_MARSHAK).max(1e-18);
            let m = port_area * (p.y_l + p.g_e * p.y_r * inv).max(0.0);
            let e = port_area * (p.g_e * Y_VAC_MARSHAK * inv).max(0.0);
            mass[u] += m;
            ext[u] += e;
            diag[u] += m + e;
        };
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (u, coords) = (idx(i, j, k), [i, j, k]);
                    let su = (half_rt[u].0, half_rt[u].0, half_rt[u].1);
                    for (axis, &(step, dir)) in GRID_AXES_3D.iter().enumerate() {
                        if coords[axis] == 0 {
                            add_bnd(u, &mut mass, &mut ext, &mut diag);
                        }
                        if coords[axis] + 1 < dims[axis] {
                            let v = idx(i + step[0], j + step[1], k + step[2]);
                            let sv = (half_rt[v].0, half_rt[v].0, half_rt[v].1);
                            let suv = match barriers.get(&(u, v)) {
                                Some(&(rb, tb)) => redheffer_star_merge_2port(
                                    redheffer_star_merge_2port(su, (rb, rb, tb)),
                                    sv,
                                ),
                                None => redheffer_star_merge_2port(su, sv),
                            };
                            let p = redheffer_to_cayley_admittance(suv.0, suv.1, suv.2);
                            let w = port_area * p.g_e.max(0.0);
                            if w > 1e-18 {
                                // Preserve exact 2x2 SPD block [[y_L + g_e, -g_e], [-g_e, y_R + g_e]]
                                // without blind clamping on asymmetric absorption (y_L < 0 is valid!).
                                let (ml, mr) = (port_area * p.y_l, port_area * p.y_r);
                                mass[u] += ml;
                                mass[v] += mr;
                                edges.push((u as u32, v as u32, w, h as f32, dir));
                                diag[u] += ml + w;
                                diag[v] += mr + w;
                            } else {
                                let (ml, mr) =
                                    (port_area * p.y_l.max(0.0), port_area * p.y_r.max(0.0));
                                mass[u] += ml;
                                mass[v] += mr;
                                diag[u] += ml;
                                diag[v] += mr;
                            }
                        } else {
                            add_bnd(u, &mut mass, &mut ext, &mut diag);
                        }
                    }
                }
            }
        }
        Self {
            n,
            diag,
            mass,
            ext,
            edges,
            node_pos,
            coupling_kind,
            edge_iso_ratio: None,
        }
    }
}

const GRID_AXES_3D: [([usize; 3], [f32; 3]); 3] = [
    ([1, 0, 0], [1.0, 0.0, 0.0]),
    ([0, 1, 0], [0.0, 1.0, 0.0]),
    ([0, 0, 1], [0.0, 0.0, 1.0]),
];

fn grid_node_positions(dims: [usize; 3], h: f64) -> Vec<[f32; 3]> {
    let [nx, ny, nz] = dims;
    let hf = h as f32;
    let mut pos = Vec::with_capacity(nx * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                pos.push([
                    (i as f32 + 0.5) * hf,
                    (j as f32 + 0.5) * hf,
                    (k as f32 + 0.5) * hf,
                ]);
            }
        }
    }
    pos
}

/// Exact 2-port reciprocal Cayley-Dirac admittance network $Y = (I - S)(I + S)^{-1}$ bridging
/// Radiance Cascades' Redheffer Star-Product $S_A \star S_B$ and GEODE's Schur-complement graphs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CayleyDiracPort {
    pub y_l: f64,
    pub y_r: f64,
    pub g_e: f64,
}

impl CayleyDiracPort {
    /// Assemble the exact $2 \times 2$ admittance matrix
    /// $\tilde{Y} = \begin{pmatrix} y_L + g_e & -g_e \\ -g_e & y_R + g_e \end{pmatrix}$.
    ///
    /// Remains strictly SPD whenever $\|S\|_2 < 1$, even under strongly asymmetric absorption
    /// ($a_L \neq a_R$) where `y_l < 0` or `y_r < 0`.
    #[inline]
    pub fn to_spd_block(self) -> [[f64; 2]; 2] {
        [
            [self.y_l + self.g_e, -self.g_e],
            [-self.g_e, self.y_r + self.g_e],
        ]
    }

    /// Recover `(y_l, y_r, g_e)` from a symmetric $2 \times 2$ admittance matrix.
    #[inline]
    pub fn from_spd_block(y: [[f64; 2]; 2]) -> Self {
        let g_e = -0.5 * (y[0][1] + y[1][0]);
        Self {
            y_l: y[0][0] - g_e,
            y_r: y[1][1] - g_e,
            g_e,
        }
    }

    /// True iff the full $2 \times 2$ symmetric admittance block is positive semidefinite
    /// ($\tilde{Y}_{11} \ge -\text{tol}$, $\tilde{Y}_{22} \ge -\text{tol}$,
    /// $\det(\tilde{Y}) \ge -\text{tol}$).
    #[inline]
    pub fn is_passive(self, tol: f64) -> bool {
        let b = self.to_spd_block();
        let det = b[0][0] * b[1][1] - b[0][1] * b[1][0];
        b[0][0] >= -tol && b[1][1] >= -tol && det >= -tol
    }
}

/// Exact symmetric 2-stream radiative slab scattering `(r, t)` across optical depth `dtau`.
#[inline]
pub fn redheffer_slab_2port(dtau: f64, albedo: f64) -> (f64, f64) {
    let t = dtau.max(0.0);
    if t <= 1e-12 {
        return (0.0, 1.0);
    }
    let one_m_w = 1.0 - albedo.clamp(0.0, 1.0);
    if one_m_w <= 1e-10 {
        let r = t / (2.0 + t);
        return (r, 1.0 - r);
    }
    let k = one_m_w.sqrt();
    let (r_inf, e) = ((1.0 - k) / (1.0 + k), (-k * t).exp());
    let (e2, r2) = (e * e, r_inf * r_inf);
    let denom = (1.0 - r2 * e2).max(1e-15);
    (
        (r_inf * (1.0 - e2) / denom).clamp(0.0, 1.0),
        ((1.0 - r2) * e / denom).clamp(0.0, 1.0),
    )
}

/// Exact reciprocal 2-port Redheffer Star-Product $S_A \star S_B$ for `(r_L, r_R, t)` ports.
#[inline]
pub fn redheffer_star_merge_2port(a: (f64, f64, f64), b: (f64, f64, f64)) -> (f64, f64, f64) {
    let inv = 1.0 / (1.0 - a.1 * b.0).max(1e-15);
    (
        (a.0 + a.2 * a.2 * b.0 * inv).clamp(0.0, 1.0),
        (b.1 + b.2 * b.2 * a.1 * inv).clamp(0.0, 1.0),
        (a.2 * b.2 * inv).clamp(0.0, 1.0),
    )
}

/// Exact Cayley transform $Y = (I - S)(I + S)^{-1}$ lowering a reciprocal 2-port `(r_L, r_R, t)`
/// to its admittance `(y_L, y_R, g_e)` without clamping asymmetric shunts.
#[inline]
pub fn redheffer_to_cayley_admittance(r_l: f64, r_r: f64, t: f64) -> CayleyDiracPort {
    let delta = ((1.0 + r_l) * (1.0 + r_r) - t * t).max(1e-15);
    let g_e = 2.0 * t / delta;
    let y11 = ((1.0 - r_l) * (1.0 + r_r) + t * t) / delta;
    let y22 = ((1.0 - r_r) * (1.0 + r_l) + t * t) / delta;
    CayleyDiracPort {
        y_l: y11 - g_e,
        y_r: y22 - g_e,
        g_e,
    }
}

/// Exact full $2 \times 2$ SPD admittance block $\tilde{Y} = (I - S)(I + S)^{-1}$ for a
/// reciprocal 2-port `(r_L, r_R, t)` (safe even when `y_l < 0` on asymmetric absorption).
#[inline]
pub fn cayley_admittance_block_2port(r_l: f64, r_r: f64, t: f64) -> [[f64; 2]; 2] {
    redheffer_to_cayley_admittance(r_l, r_r, t).to_spd_block()
}

/// Exact inverse Cayley transform $S = (I - Y)(I + Y)^{-1}$ lifting a [`CayleyDiracPort`] back to
/// its reciprocal 2-port scattering `(r_L, r_R, t)`.
#[inline]
pub fn cayley_admittance_to_redheffer(port: CayleyDiracPort) -> (f64, f64, f64) {
    let (y11, y22, ge) = (port.y_l + port.g_e, port.y_r + port.g_e, port.g_e);
    let delta = ((1.0 + y11) * (1.0 + y22) - ge * ge).max(1e-15);
    (
        ((1.0 - y11) * (1.0 + y22) + ge * ge) / delta,
        ((1.0 - y22) * (1.0 + y11) + ge * ge) / delta,
        2.0 * ge / delta,
    )
}

/// Dense $m \times m$ power-normalized scattering or admittance matrix bridging Redheffer
/// star-product composition $S_A \star S_B$ with Cayley–Dirac admittance / Schur complements.
#[derive(Clone, Debug, PartialEq)]
pub struct PortScatteringMatrix {
    pub n: usize,
    pub data: Vec<f64>,
}

impl PortScatteringMatrix {
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![0.0; n * n],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    pub fn from_row_major(n: usize, data: Vec<f64>) -> super::SimSolveResult<Self> {
        if n == 0 || data.len() != n * n {
            return Err(super::SimSolveError::InvalidInput(
                "PortScatteringMatrix requires n >= 1 and data.len() == n * n".to_owned(),
            ));
        }
        Ok(Self { n, data })
    }

    pub fn from_reciprocal_2port(r_l: f64, r_r: f64, t: f64) -> Self {
        Self {
            n: 2,
            data: vec![r_l, t, t, r_r],
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.n + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.n + c] = val;
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.n);
        for r in 0..self.n {
            for c in 0..self.n {
                out.set(c, r, self.get(r, c));
            }
        }
        out
    }

    pub fn mul(&self, other: &Self) -> super::SimSolveResult<Self> {
        if self.n != other.n {
            return Err(super::SimSolveError::InvalidInput(
                "PortScatteringMatrix::mul dimension mismatch".to_owned(),
            ));
        }
        let n = self.n;
        let mut out = Self::zeros(n);
        for i in 0..n {
            for k in 0..n {
                let aik = self.get(i, k);
                for j in 0..n {
                    out.data[i * n + j] += aik * other.get(k, j);
                }
            }
        }
        Ok(out)
    }

    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for (i, out) in y.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, &xj) in x.iter().enumerate().take(self.n) {
                sum += self.get(i, j) * xj;
            }
            *out = sum;
        }
        y
    }

    /// True iff $\|S\|_2 \le 1 + \text{tol}$ (equivalently $I - S^\top S \succeq -\text{tol} I$).
    pub fn is_passive(&self, tol: f64) -> bool {
        let n = self.n;
        let mut gram = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0;
                for k in 0..n {
                    dot += self.get(k, i) * self.get(k, j);
                }
                gram[i * n + j] = if i == j { 1.0 - dot } else { -dot };
            }
        }
        let (evals, _) = gauge_geom::linalg::symmetric_eigen(&gram, n);
        evals.into_iter().all(|lam| lam >= -tol)
    }

    /// True iff the symmetric part $\frac{1}{2}(Y + Y^\top) \succeq -\text{tol} I$.
    pub fn is_admittance_passive(&self, tol: f64) -> bool {
        let n = self.n;
        let mut sym = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                sym[i * n + j] = 0.5 * (self.get(i, j) + self.get(j, i));
            }
        }
        let (evals, _) = gauge_geom::linalg::symmetric_eigen(&sym, n);
        evals.into_iter().all(|lam| lam >= -tol)
    }

    /// True iff $\|S^\top S - I\|_F \le \text{tol}$ (lossless orthogonal Dirac scattering).
    pub fn is_orthogonal(&self, tol: f64) -> bool {
        let n = self.n;
        let mut err2 = 0.0;
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0;
                for k in 0..n {
                    dot += self.get(k, i) * self.get(k, j);
                }
                let target = if i == j { 1.0 } else { 0.0 };
                let d = dot - target;
                err2 += d * d;
            }
        }
        err2.sqrt() <= tol
    }
}

fn invert_dense_matrix(a: &[f64], n: usize) -> super::SimSolveResult<Vec<f64>> {
    let mut aug = vec![0.0; n * 2 * n];
    for i in 0..n {
        for j in 0..n {
            aug[i * 2 * n + j] = a[i * n + j];
        }
        aug[i * 2 * n + n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = aug[col * 2 * n + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * 2 * n + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < 1e-13 {
            return Err(super::SimSolveError::ConvergenceFailed(
                "singular matrix in Cayley/Redheffer inversion".to_owned(),
            ));
        }
        if pivot_row != col {
            for k in 0..(2 * n) {
                aug.swap(col * 2 * n + k, pivot_row * 2 * n + k);
            }
        }
        let inv_p = 1.0 / aug[col * 2 * n + col];
        for k in 0..(2 * n) {
            aug[col * 2 * n + k] *= inv_p;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = aug[r * 2 * n + col];
            if f != 0.0 {
                for k in 0..(2 * n) {
                    aug[r * 2 * n + k] -= f * aug[col * 2 * n + k];
                }
            }
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            inv[i * n + j] = aug[i * 2 * n + n + j];
        }
    }
    Ok(inv)
}

/// Power-normalized effort/flow `(e, f)` -> incident/reflected scattering waves `(a, b)` using
/// diagonal port impedance `z0` ($\tilde{e} = Z_0^{-1/2} e$, $\tilde{f} = Z_0^{1/2} f$,
/// $a = (\tilde{e} + \tilde{f})/\sqrt{2}$, $b = (\tilde{e} - \tilde{f})/\sqrt{2}$).
///
/// Conserves exact instantaneous power: $e^\top f = \frac{1}{2}(\|a\|_2^2 - \|b\|_2^2)$.
pub fn power_wave_exchange(e: &[f64], f: &[f64], z0: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = e.len().min(f.len()).min(z0.len());
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for i in 0..n {
        let sqrt_z = z0[i].max(1e-18).sqrt();
        let e_tilde = e[i] / sqrt_z;
        let f_tilde = f[i] * sqrt_z;
        a.push((e_tilde + f_tilde) * inv_sqrt2);
        b.push((e_tilde - f_tilde) * inv_sqrt2);
    }
    (a, b)
}

/// Exact inverse of [`power_wave_exchange`]: power waves `(a, b)` -> physical `(e, f)`.
pub fn power_waves_to_effort_flow(a: &[f64], b: &[f64], z0: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = a.len().min(b.len()).min(z0.len());
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut e = Vec::with_capacity(n);
    let mut f = Vec::with_capacity(n);
    for i in 0..n {
        let sqrt_z = z0[i].max(1e-18).sqrt();
        let e_tilde = (a[i] + b[i]) * inv_sqrt2;
        let f_tilde = (a[i] - b[i]) * inv_sqrt2;
        e.push(e_tilde * sqrt_z);
        f.push(f_tilde / sqrt_z);
    }
    (e, f)
}

/// Exact $m \times m$ matrix Cayley involution $\tilde{Y} = (I - S)(I + S)^{-1}$ (`-1 \notin \sigma(S)`).
pub fn scattering_to_admittance(
    s: &PortScatteringMatrix,
) -> super::SimSolveResult<PortScatteringMatrix> {
    let n = s.n;
    let mut i_minus_s = PortScatteringMatrix::zeros(n);
    let mut i_plus_s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let sij = s.get(i, j);
            let eye = if i == j { 1.0 } else { 0.0 };
            i_minus_s.set(i, j, eye - sij);
            i_plus_s[i * n + j] = eye + sij;
        }
    }
    let inv = PortScatteringMatrix::from_row_major(n, invert_dense_matrix(&i_plus_s, n)?)?;
    i_minus_s.mul(&inv)
}

/// Exact $m \times m$ matrix inverse Cayley involution $S = (I - \tilde{Y})(I + \tilde{Y})^{-1}$.
pub fn admittance_to_scattering(
    y_tilde: &PortScatteringMatrix,
) -> super::SimSolveResult<PortScatteringMatrix> {
    // Cayley is an exact involution: (I - Y)(I + Y)^{-1} has the identical formula as (I - S)(I + S)^{-1}.
    scattering_to_admittance(y_tilde)
}

fn mat_mul_rect(a: &[f64], ar: usize, ac: usize, b: &[f64], bc: usize) -> Vec<f64> {
    let mut out = vec![0.0; ar * bc];
    for i in 0..ar {
        for k in 0..ac {
            let aik = a[i * ac + k];
            for j in 0..bc {
                out[i * bc + j] += aik * b[k * bc + j];
            }
        }
    }
    out
}

fn extract_block(
    m: &PortScatteringMatrix,
    r0: usize,
    rows: usize,
    c0: usize,
    cols: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[i * cols + j] = m.get(r0 + i, c0 + j);
        }
    }
    out
}

/// Exact general matrix Redheffer Star-Product $S_A \star S_B$ across an internal interface of
/// dimension `k` where $S_A \in \mathbb{R}^{(n_1+k)\times(n_1+k)}$ and
/// $S_B \in \mathbb{R}^{(k+n_2)\times(k+n_2)}$, yielding $S_{A\star B} \in \mathbb{R}^{(n_1+n_2)\times(n_1+n_2)}$.
///
/// Exact isomorphism with Schur complement:
/// $\mathcal{C}(S_A \star S_B) = \operatorname{Schur}(\tilde{Y}_A \oplus_{\text{iface}} \tilde{Y}_B)$.
pub fn redheffer_star_product(
    sa: &PortScatteringMatrix,
    sb: &PortScatteringMatrix,
    k: usize,
) -> super::SimSolveResult<PortScatteringMatrix> {
    if k == 0 || k >= sa.n || k >= sb.n {
        return Err(super::SimSolveError::InvalidInput(
            "redheffer_star_product requires 0 < k < min(sa.n, sb.n)".to_owned(),
        ));
    }
    let n1 = sa.n - k;
    let n2 = sb.n - k;
    let a11 = extract_block(sa, 0, n1, 0, n1);
    let a12 = extract_block(sa, 0, n1, n1, k);
    let a21 = extract_block(sa, n1, k, 0, n1);
    let a22 = extract_block(sa, n1, k, n1, k);

    let b11 = extract_block(sb, 0, k, 0, k);
    let b12 = extract_block(sb, 0, k, k, n2);
    let b21 = extract_block(sb, k, n2, 0, k);
    let b22 = extract_block(sb, k, n2, k, n2);

    // D1 = (I_k - A22 * B11)^{-1}, D2 = (I_k - B11 * A22)^{-1}
    let a22_b11 = mat_mul_rect(&a22, k, k, &b11, k);
    let b11_a22 = mat_mul_rect(&b11, k, k, &a22, k);
    let mut m1 = vec![0.0; k * k];
    let mut m2 = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            let eye = if i == j { 1.0 } else { 0.0 };
            m1[i * k + j] = eye - a22_b11[i * k + j];
            m2[i * k + j] = eye - b11_a22[i * k + j];
        }
    }
    let d1 = invert_dense_matrix(&m1, k)?;
    let d2 = invert_dense_matrix(&m2, k)?;

    // S11 = A11 + A12 * B11 * D1 * A21
    let a12_b11 = mat_mul_rect(&a12, n1, k, &b11, k);
    let d1_a21 = mat_mul_rect(&d1, k, k, &a21, n1);
    let s11_add = mat_mul_rect(&a12_b11, n1, k, &d1_a21, n1);

    // S12 = A12 * D2 * B12
    let a12_d2 = mat_mul_rect(&a12, n1, k, &d2, k);
    let s12 = mat_mul_rect(&a12_d2, n1, k, &b12, n2);

    // S21 = B21 * D1 * A21
    let s21 = mat_mul_rect(&b21, n2, k, &d1_a21, n1);

    // S22 = B22 + B21 * A22 * D2 * B12
    let b21_a22 = mat_mul_rect(&b21, n2, k, &a22, k);
    let d2_b12 = mat_mul_rect(&d2, k, k, &b12, n2);
    let s22_add = mat_mul_rect(&b21_a22, n2, k, &d2_b12, n2);

    let mut out = PortScatteringMatrix::zeros(n1 + n2);
    for i in 0..n1 {
        for j in 0..n1 {
            out.set(i, j, a11[i * n1 + j] + s11_add[i * n1 + j]);
        }
        for j in 0..n2 {
            out.set(i, n1 + j, s12[i * n2 + j]);
        }
    }
    for i in 0..n2 {
        for j in 0..n1 {
            out.set(n1 + i, j, s21[i * n1 + j]);
        }
        for j in 0..n2 {
            out.set(n1 + i, n1 + j, b22[i * n2 + j] + s22_add[i * n2 + j]);
        }
    }
    Ok(out)
}

enum ScalarPrecondBackend {
    Jacobi,
    DirectOp(Box<dyn SpdOperator>),
    BrickOp {
        cidx_of: Vec<u32>,
        omega: f64,
        coarse_op: Box<dyn SpdOperator>,
        n_coarse: usize,
    },
}

#[derive(Default)]
struct BrickScratch {
    z0: Vec<f64>,
    az0: Vec<f64>,
    r_c: Vec<f64>,
    z_c: Vec<f64>,
    p_f: Vec<f64>,
    a_pf: Vec<f64>,
}

thread_local! {
    static BRICK_SCRATCH: std::cell::RefCell<BrickScratch> =
        std::cell::RefCell::new(BrickScratch::default());
}

/// Guarded SPD scalar preconditioner bridging `ZeroModel` Jacobi and [`PhysicsAccelerator`]
/// (`GEODE 0006` operator-space BNN deflation directly up to `DIRECT_GRAPH_MAX_NODES` /
/// `UNSTRUCTURED_MAX_NODES`, and 2-level coarse-brick V-cycle for large structured 3D grids).
pub struct ScalarSpdPreconditioner {
    inv_diag: Vec<f64>,
    backend: ScalarPrecondBackend,
}

fn scalar_system_axiom(system: &SparseSpdScalarSystem) -> super::AxiomMask {
    let ungrounded = system.mass.iter().all(|&m| m <= 0.0) && system.ext.iter().all(|&e| e <= 0.0);
    match system.coupling_kind {
        PhysicsCouplingKind::AcousticFlux => super::AxiomMask::DIFFUSION | super::AxiomMask::WAVE,
        PhysicsCouplingKind::RadiativeAniso => {
            super::AxiomMask::DIFFUSION | super::AxiomMask::REACTION
        }
        _ if ungrounded => super::AxiomMask::POISSON,
        _ => super::AxiomMask::DIFFUSION | super::AxiomMask::REACTION,
    }
}

fn build_scalar_bnn_op(
    system: &SparseSpdScalarSystem,
    accel: &dyn PhysicsAccelerator,
    cache: &mut super::AmortizedDeflationCache,
) -> Option<Box<dyn SpdOperator>> {
    let axiom = scalar_system_axiom(system);
    let spec = super::DimensionlessOperatorSpec::from_scalar_system(system, axiom).ok()?;
    let v_null: Vec<Vec<f64>> = if system.n > 0 {
        vec![vec![1.0; system.n]]
    } else {
        Vec::new()
    };
    let basis = cache.get_or_build(&spec, accel, &v_null)?.clone();
    Some(Box::new(super::OwnedBnnDeflatedOperator::new(
        spec, basis, None, true,
    )))
}

impl ScalarSpdPreconditioner {
    /// Build the best available GEODE 0006 BNN-deflated SPD preconditioner for `system` using
    /// `accel` (or the global [`physics_accelerator`] when `None`), amortizing across repeated
    /// multi-band / multi-channel / frame solves via a 4-slot thread-local cache.
    pub fn build(
        system: &SparseSpdScalarSystem,
        grid_dims: Option<[usize; 3]>,
        accel: Option<&Arc<dyn PhysicsAccelerator>>,
    ) -> Self {
        struct ScalarTlsCache {
            dig: Option<[u8; 32]>,
            id: String,
            slots: Vec<(u64, u64, super::AmortizedDeflationCache)>,
        }
        thread_local! {
            static SCALAR_CACHE: std::cell::RefCell<ScalarTlsCache> =
                const { std::cell::RefCell::new(ScalarTlsCache { dig: None, id: String::new(), slots: Vec::new() }) };
        }
        let candidate = accel.cloned().unwrap_or_else(physics_accelerator);
        let (dig, id) = (candidate.digest(), candidate.descriptor().id);
        let key_mat = {
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (system.n as u64);
            for &d in system.diag.iter().take(64) {
                h = (h ^ d.to_bits()).wrapping_mul(0x100_0000_01b3);
            }
            for &(u, v, w, _, _) in system.edges.iter().take(64) {
                h = (h ^ ((u as u64) << 32 | v as u64) ^ w.to_bits()).wrapping_mul(0x100_0000_01b3);
            }
            h
        };
        let key_topo = (system.n as u64) ^ ((system.edges.len() as u64) << 32);
        SCALAR_CACHE.with(|cell| {
            let mut g = cell.borrow_mut();
            if g.dig != dig || g.id != id {
                *g = ScalarTlsCache {
                    dig,
                    id,
                    slots: Vec::with_capacity(4),
                };
            }
            if let Some(pos) = g
                .slots
                .iter()
                .position(|&(t, m, _)| t == key_topo && m == key_mat)
            {
                let entry = g.slots.remove(pos);
                g.slots.push(entry);
            } else {
                if g.slots.len() >= 4 {
                    g.slots.remove(0);
                }
                g.slots
                    .push((key_topo, key_mat, super::AmortizedDeflationCache::default()));
            }
            let slot = &mut g.slots.last_mut().unwrap().2;
            Self::build_with_cache(system, grid_dims, Some(&candidate), slot)
        })
    }

    /// Build a GEODE 0006 BNN-deflated SPD preconditioner reusing `cache` across multi-RHS,
    /// wavelength, or timestep solves.
    pub fn build_with_cache(
        system: &SparseSpdScalarSystem,
        grid_dims: Option<[usize; 3]>,
        accel: Option<&Arc<dyn PhysicsAccelerator>>,
        cache: &mut super::AmortizedDeflationCache,
    ) -> Self {
        let inv_diag: Vec<f64> = system
            .diag
            .iter()
            .map(|&d| if d > 1e-18 { 1.0 / d } else { 0.0 })
            .collect();
        let candidate = accel.cloned().unwrap_or_else(physics_accelerator);
        if !candidate.is_active() || system.n == 0 {
            return Self {
                inv_diag,
                backend: ScalarPrecondBackend::Jacobi,
            };
        }
        let direct_limit = if grid_dims.is_some() {
            DIRECT_GRAPH_MAX_NODES
        } else {
            UNSTRUCTURED_MAX_NODES
        };
        if system.n <= direct_limit {
            if let Some(op) = build_scalar_bnn_op(system, candidate.as_ref(), cache) {
                return Self {
                    inv_diag,
                    backend: ScalarPrecondBackend::DirectOp(op),
                };
            }
        } else if let Some(dims) = grid_dims {
            let [nx, ny, nz] = dims;
            if nx * ny * nz == system.n {
                let mut b = 4usize;
                while nx.div_ceil(b) * ny.div_ceil(b) * nz.div_ceil(b) > DIRECT_GRAPH_MAX_NODES {
                    b *= 2;
                }
                let (coarse_sys, bdims) = coarsen_brick_3d(system, dims, b);
                if let Some(coarse_op) = build_scalar_bnn_op(&coarse_sys, candidate.as_ref(), cache)
                {
                    let [bx, by, _] = bdims;
                    let mut cidx_of = Vec::with_capacity(system.n);
                    for k in 0..nz {
                        let bk = (k / b) * by;
                        for j in 0..ny {
                            let bkj = (bk + j / b) * bx;
                            for i in 0..nx {
                                cidx_of.push((bkj + i / b) as u32);
                            }
                        }
                    }
                    return Self {
                        inv_diag,
                        backend: ScalarPrecondBackend::BrickOp {
                            cidx_of,
                            omega: 0.8,
                            coarse_op,
                            n_coarse: coarse_sys.n,
                        },
                    };
                }
            }
        }
        Self {
            inv_diag,
            backend: ScalarPrecondBackend::Jacobi,
        }
    }

    #[inline]
    pub fn is_accelerated(&self) -> bool {
        !matches!(self.backend, ScalarPrecondBackend::Jacobi)
    }

    /// Apply $z = M r$ with exact SPD guarding ($r^\top z > 0$, finite outputs). Returns `true`
    /// if the accelerated operator was used and passed the SPD guard.
    pub fn apply(&self, system: &SparseSpdScalarSystem, r: &[f64], z: &mut [f64]) -> bool {
        let n = system.n;
        match &self.backend {
            ScalarPrecondBackend::Jacobi => {
                self.apply_jacobi(r, z);
                false
            }
            ScalarPrecondBackend::DirectOp(op) => {
                if apply_scalar_op_guarded(op.as_ref(), r, z) {
                    return true;
                }
                self.apply_jacobi(r, z);
                false
            }
            ScalarPrecondBackend::BrickOp {
                cidx_of,
                omega,
                coarse_op,
                n_coarse,
            } => {
                let ok = BRICK_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    sc.z0.resize(n, 0.0);
                    sc.az0.resize(n, 0.0);
                    sc.r_c.resize(*n_coarse, 0.0);
                    sc.z_c.resize(*n_coarse, 0.0);
                    sc.p_f.resize(n, 0.0);
                    sc.a_pf.resize(n, 0.0);
                    let BrickScratch {
                        z0,
                        az0,
                        r_c,
                        z_c,
                        p_f,
                        a_pf,
                    } = &mut *sc;
                    for i in 0..n {
                        z0[i] = omega * self.inv_diag[i] * r[i];
                    }
                    system.apply(z0, az0);
                    r_c.fill(0.0);
                    for u in 0..n {
                        r_c[cidx_of[u] as usize] += r[u] - az0[u];
                    }
                    if !apply_scalar_op_guarded(coarse_op.as_ref(), r_c, z_c) {
                        return false;
                    }
                    for u in 0..n {
                        p_f[u] = z_c[cidx_of[u] as usize];
                    }
                    system.apply(p_f, a_pf);
                    let (mut rz, mut r2) = (0.0, 0.0);
                    for i in 0..n {
                        let w_inv = omega * self.inv_diag[i];
                        let zi = (2.0 * z0[i] - w_inv * az0[i]) + (p_f[i] - w_inv * a_pf[i]);
                        if !zi.is_finite() {
                            return false;
                        }
                        z[i] = zi;
                        rz += r[i] * zi;
                        r2 += r[i] * r[i];
                    }
                    rz.is_finite() && (r2 <= 1e-30 || rz > 1e-30)
                });
                if ok {
                    true
                } else {
                    self.apply_jacobi(r, z);
                    false
                }
            }
        }
    }

    fn apply_jacobi(&self, r: &[f64], z: &mut [f64]) {
        for i in 0..r.len().min(self.inv_diag.len()) {
            z[i] = self.inv_diag[i] * r[i];
        }
    }
}

fn coarsen_brick_3d(
    fine: &SparseSpdScalarSystem,
    dims: [usize; 3],
    b: usize,
) -> (SparseSpdScalarSystem, [usize; 3]) {
    let [nx, ny, nz] = dims;
    let (bx, by, bz) = (nx.div_ceil(b), ny.div_ceil(b), nz.div_ceil(b));
    let nb = bx * by * bz;
    let cidx = |u: usize| ((u / (nx * ny)) / b * by + ((u / nx) % ny) / b) * bx + (u % nx) / b;
    let (mut c_mass, mut c_ext, mut c_diag) = (vec![0.0; nb], vec![0.0; nb], vec![0.0; nb]);
    let (mut c_pos, mut c_cnt) = (vec![[0.0f32; 3]; nb], vec![0u32; nb]);
    for u in 0..fine.n {
        let cu = cidx(u);
        c_mass[cu] += fine.mass[u];
        c_ext[cu] += fine.ext[u];
        c_diag[cu] += fine.mass[u] + fine.ext[u];
        for a in 0..3 {
            c_pos[cu][a] += fine.node_pos[u][a];
        }
        c_cnt[cu] += 1;
    }
    for cu in 0..nb {
        if c_cnt[cu] > 0 {
            let inv = 1.0 / c_cnt[cu] as f32;
            c_pos[cu].iter_mut().for_each(|c| *c *= inv);
        }
    }
    let mut map = BTreeMap::<(u32, u32), (f64, [f32; 3])>::new();
    for &(u, v, w, _, dir) in &fine.edges {
        let (cu, cv) = (cidx(u as usize) as u32, cidx(v as usize) as u32);
        if cu != cv {
            map.entry((cu.min(cv), cu.max(cv))).or_insert((0.0, dir)).0 += w;
        }
    }
    let h_coarse = fine.node_pos.get(1).map_or(b as f32, |p1| {
        ((p1[0] - fine.node_pos[0][0]).abs() * b as f32).max(1e-4)
    });
    let mut c_edges = Vec::with_capacity(map.len());
    for ((cu, cv), (w, dir)) in map {
        let w_eff = w / (b as f64);
        c_edges.push((cu, cv, w_eff, h_coarse, dir));
        c_diag[cu as usize] += w_eff;
        c_diag[cv as usize] += w_eff;
    }
    (
        SparseSpdScalarSystem {
            n: nb,
            diag: c_diag,
            mass: c_mass,
            ext: c_ext,
            edges: c_edges,
            node_pos: c_pos,
            coupling_kind: fine.coupling_kind,
            edge_iso_ratio: None,
        },
        [bx, by, bz],
    )
}

/// Convergence telemetry and solution from [`solve_fgmres_dsa`].
#[derive(Clone, Debug)]
pub struct FgmresDsaResult {
    pub x: Vec<f64>,
    pub sweeps: usize,
    pub rel_res: f64,
}

/// Restarted Right-Preconditioned Flexible GMRES (Saad 1993) for $(I - T) x = b$ with variable
/// DSA preconditioner $M_k(r)$. The Arnoldi residual equals the exact unpreconditioned residual.
pub fn solve_fgmres_dsa<F, M>(
    n: usize,
    rhs: &[f64],
    mut apply_i_minus_t: F,
    mut apply_dsa_precond: M,
    restart: usize,
    max_total_sweeps: usize,
    tol: f64,
) -> FgmresDsaResult
where
    F: FnMut(&[f64]) -> Vec<f64>,
    M: FnMut(&[f64]) -> Vec<f64>,
{
    let mut x = vec![0.0; n];
    let rhs_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    if n == 0 || rhs_norm <= 1e-18 {
        return FgmresDsaResult {
            x,
            sweeps: 1,
            rel_res: 0.0,
        };
    }
    let (mut total_sweeps, mut rel_res, mut r) = (1usize, 1.0, rhs.to_vec());
    while total_sweeps < max_total_sweeps {
        let beta = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        rel_res = beta / rhs_norm;
        if rel_res <= tol {
            break;
        }
        let m = restart.max(1).min(max_total_sweeps - total_sweeps);
        let (mut v, mut z_basis) = (
            Vec::<Vec<f64>>::with_capacity(m + 1),
            Vec::<Vec<f64>>::with_capacity(m),
        );
        v.push(r.iter().map(|&val| val / beta).collect());
        let (mut h_mat, mut cs, mut sn, mut g) = (
            vec![vec![0.0; m]; m + 1],
            vec![0.0; m],
            vec![0.0; m],
            vec![0.0; m + 1],
        );
        g[0] = beta;
        let mut steps_done = 0usize;
        for j in 0..m {
            let zj = apply_dsa_precond(&v[j]);
            let mut w = apply_i_minus_t(&zj);
            total_sweeps += 1;
            z_basis.push(zj);
            for _pass in 0..2 {
                for i in 0..=j {
                    let hij: f64 = w.iter().zip(&v[i]).map(|(a, b)| a * b).sum();
                    h_mat[i][j] += hij;
                    for k in 0..n {
                        w[k] -= hij * v[i][k];
                    }
                }
            }
            let h_next = w.iter().map(|val| val * val).sum::<f64>().sqrt();
            h_mat[j + 1][j] = h_next;
            v.push(if h_next > 1e-16 {
                w.iter().map(|&val| val / h_next).collect()
            } else {
                vec![0.0; n]
            });
            for i in 0..j {
                let tmp = cs[i] * h_mat[i][j] + sn[i] * h_mat[i + 1][j];
                h_mat[i + 1][j] = -sn[i] * h_mat[i][j] + cs[i] * h_mat[i + 1][j];
                h_mat[i][j] = tmp;
            }
            let denom = h_mat[j][j].hypot(h_mat[j + 1][j]).max(1e-30);
            (cs[j], sn[j]) = (h_mat[j][j] / denom, h_mat[j + 1][j] / denom);
            h_mat[j][j] = cs[j] * h_mat[j][j] + sn[j] * h_mat[j + 1][j];
            h_mat[j + 1][j] = 0.0;
            (g[j + 1], g[j], steps_done) = (-sn[j] * g[j], cs[j] * g[j], j + 1);
            rel_res = g[j + 1].abs() / rhs_norm;
            if rel_res <= tol || h_next <= 1e-15 {
                break;
            }
        }
        let mut y = vec![0.0; steps_done];
        for i in (0..steps_done).rev() {
            let mut sum = g[i];
            for col in (i + 1)..steps_done {
                sum -= h_mat[i][col] * y[col];
            }
            y[i] = if h_mat[i][i].abs() > 1e-18 {
                sum / h_mat[i][i]
            } else {
                0.0
            };
        }
        for i in 0..steps_done {
            for k in 0..n {
                x[k] += y[i] * z_basis[i][k];
            }
        }
        if rel_res <= tol || total_sweeps >= max_total_sweeps {
            break;
        }
        let ax = apply_i_minus_t(&x);
        total_sweeps += 1;
        let mut r_sq = 0.0;
        for k in 0..n {
            r[k] = rhs[k] - ax[k];
            r_sq += r[k] * r[k];
        }
        rel_res = r_sq.sqrt() / rhs_norm;
    }
    FgmresDsaResult {
        x,
        sweeps: total_sweeps,
        rel_res,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::ZeroModelAccelerator;

    fn schur_series_ports(a: CayleyDiracPort, b: CayleyDiracPort) -> CayleyDiracPort {
        let mid = a.y_r + a.g_e + b.y_l + b.g_e;
        let y11 = a.y_l + a.g_e - a.g_e * a.g_e / mid;
        let y22 = b.y_r + b.g_e - b.g_e * b.g_e / mid;
        let g_e = a.g_e * b.g_e / mid;
        CayleyDiracPort {
            y_l: y11 - g_e,
            y_r: y22 - g_e,
            g_e,
        }
    }

    #[test]
    fn redheffer_star_is_exact_cayley_schur_isomorphism() {
        let pairs = [
            ((0.5, 1.0), (2.0, 1.0)),
            ((0.8, 0.9), (1.7, 0.6)),
            ((3.0, 0.0), (0.4, 0.95)),
            ((18.0, 0.99), (0.05, 0.98)),
        ];
        for &((ta, wa), (tb, wb)) in &pairs {
            let (ra, t_a) = redheffer_slab_2port(ta, wa);
            let (rb, t_b) = redheffer_slab_2port(tb, wb);
            let s_ab = redheffer_star_merge_2port((ra, ra, t_a), (rb, rb, t_b));
            let y_from_star = redheffer_to_cayley_admittance(s_ab.0, s_ab.1, s_ab.2);
            let y_from_schur = schur_series_ports(
                redheffer_to_cayley_admittance(ra, ra, t_a),
                redheffer_to_cayley_admittance(rb, rb, t_b),
            );
            assert!((y_from_star.y_l - y_from_schur.y_l).abs() < 1e-13);
            assert!((y_from_star.y_r - y_from_schur.y_r).abs() < 1e-13);
            assert!((y_from_star.g_e - y_from_schur.g_e).abs() < 1e-13);
            assert!(
                y_from_star.y_l >= -1e-14 && y_from_star.y_r >= -1e-14 && y_from_star.g_e >= 0.0
            );
            let s_rt = cayley_admittance_to_redheffer(y_from_star);
            assert!((s_rt.0 - s_ab.0).abs() < 1e-13);
            assert!((s_rt.1 - s_ab.1).abs() < 1e-13);
            assert!((s_rt.2 - s_ab.2).abs() < 1e-13);
        }
        // Thick absorbing cloud matches Chandrasekhar half-space admittance sqrt(1 - w)
        let (rt, tt) = redheffer_slab_2port(100.0, 0.91);
        let yt = redheffer_to_cayley_admittance(rt, rt, tt);
        assert!((yt.y_l - 0.3).abs() < 1e-12);
        assert!(yt.g_e < 1e-12);
    }

    #[test]
    fn cayley_dirac_grid_matches_harmonic_diffusion_and_blocks_thin_wall_leaks() {
        let dims = [4, 3, 3];
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let h = 0.25;
        let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;

        // 1. Pure scattering matches build_grid_reaction_diffusion_3d to machine precision
        let sigma_t: Vec<f64> = (0..n).map(|u| 4.0 + 3.0 * (u % 5) as f64).collect();
        let albedo = vec![1.0; n];
        let diff: Vec<f64> = sigma_t.iter().map(|&st| 1.0 / (3.0 * st)).collect();
        let sigma_a = vec![0.0; n];
        let sys_cd = SparseSpdScalarSystem::build_grid_cayley_dirac_3d(
            dims,
            h,
            &sigma_t,
            &albedo,
            None,
            &[],
            PhysicsCouplingKind::RadiativeAniso,
        );
        let sys_fv =
            SparseSpdScalarSystem::build_grid_reaction_diffusion_3d(dims, h, &sigma_a, &diff);
        assert_eq!(sys_cd.edges.len(), sys_fv.edges.len());
        for (a, b) in sys_cd.diag.iter().zip(&sys_fv.diag) {
            assert!((a - b).abs() < 1e-13, "diag mismatch: {a} vs {b}");
        }
        for (ea, eb) in sys_cd.edges.iter().zip(&sys_fv.edges) {
            assert!(
                (ea.2 - eb.2).abs() < 1e-13,
                "edge mismatch: {} vs {}",
                ea.2,
                eb.2
            );
        }

        // 2. Opaque thin partition wall at x = 1..2 gives exact zero light leak to x >= 2
        let mut barriers = Vec::new();
        for k in 0..nz {
            for j in 0..ny {
                barriers.push((idx(1, j, k), idx(2, j, k), 0.2, 0.0));
            }
        }
        let mut st_mix = vec![0.0; n]; // High-Knudsen vacuum on left, thick clumped cloud on right
        let mut w_mix = vec![0.99; n];
        let mut beta = vec![0.0f32; n];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let u = idx(i, j, k);
                    if i >= 2 {
                        st_mix[u] = 40.0;
                        w_mix[u] = 0.92;
                        beta[u] = 1.0;
                    }
                }
            }
        }
        let sys_wall = SparseSpdScalarSystem::build_grid_cayley_dirac_3d(
            dims,
            h,
            &st_mix,
            &w_mix,
            Some(&beta),
            &barriers,
            PhysicsCouplingKind::RadiativeAniso,
        );
        let mut rhs = vec![0.0; n];
        rhs[idx(0, 1, 1)] = 10.0;
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let pre = ScalarSpdPreconditioner::build(&sys_wall, Some(dims), Some(&zero));
        let mut x = vec![0.0; n];
        let res = solve_spd_scalar_pcg(&sys_wall, &pre, &rhs, &mut x, 1e-10, 400);
        assert!(res.rel_res < 1e-9);
        assert!(x[idx(0, 1, 1)] > 0.0);
        for k in 0..nz {
            for j in 0..ny {
                for i in 2..nx {
                    assert_eq!(
                        x[idx(i, j, k)],
                        0.0,
                        "opaque wall must have exact zero leak"
                    );
                }
            }
        }

        // 3. Opening one semi-transparent portal transmits positive fluence across the wall
        barriers[4].3 = 0.75;
        let sys_portal = SparseSpdScalarSystem::build_grid_cayley_dirac_3d(
            dims,
            h,
            &st_mix,
            &w_mix,
            Some(&beta),
            &barriers,
            PhysicsCouplingKind::RadiativeAniso,
        );
        let pre_p = ScalarSpdPreconditioner::build(&sys_portal, Some(dims), Some(&zero));
        let mut xp = vec![0.0; n];
        let res_p = solve_spd_scalar_pcg(&sys_portal, &pre_p, &rhs, &mut xp, 1e-10, 400);
        assert!(res_p.rel_res < 1e-9);
        assert!(
            xp[idx(2, 1, 1)] > 1e-6,
            "portal must transmit positive flux"
        );
    }

    #[test]
    fn a_wrong_model_changes_no_answer() {
        let n = 1000;
        let absorbs: Vec<f64> = (0..n).map(|i| if i % 7 < 3 { 20.0 } else { 0.2 }).collect();
        let spreads: Vec<f64> = (0..n).map(|i| if i % 5 < 2 { 0.02 } else { 2.0 }).collect();
        let system = SparseSpdScalarSystem::build_grid_reaction_diffusion_3d(
            [10; 3], 0.1, &absorbs, &spreads,
        );
        let rhs: Vec<f64> = (0..n).map(|i| (0.37 * i as f64).sin().max(0.0)).collect();
        let solve = |model: Arc<dyn PhysicsAccelerator>| {
            let pre = ScalarSpdPreconditioner::build(&system, Some([10; 3]), Some(&model));
            let mut x = vec![0.0; n];
            let report = solve_spd_scalar_pcg(&system, &pre, &rhs, &mut x, 1e-8, 300);
            (x, report)
        };
        let (right, alone) = solve(Arc::new(ZeroModelAccelerator));
        assert!(alone.rel_res <= 1e-8);
        let most = right.iter().fold(0.0f64, |most, v| most.max(v.abs()));
        for wrong in crate::accel::wrong::EACH {
            let (x, report) = solve(Arc::new(wrong));
            assert!(report.rel_res <= 1e-8, "{wrong:?}: {report:?}");
            for (x, right) in x.iter().zip(&right) {
                assert!(
                    (x - right).abs() < 1e-6 * most,
                    "{wrong:?}: {x} for {right}"
                );
            }
        }
    }

    #[test]
    fn cayley_redheffer_passivity_orthogonality_asymmetric_spd_and_schur_identity() {
        // 1. Power-wave exchange conserves e^T f = 0.5 * (||a||^2 - ||b||^2) and round-trips exactly.
        let e = [1.5, -0.8, 2.3];
        let f = [0.4, 1.2, -0.5];
        let z0 = [2.0, 0.5, 4.0];
        let (a, b) = power_wave_exchange(&e, &f, &z0);
        let p_ef: f64 = e.iter().zip(&f).map(|(&ei, &fi)| ei * fi).sum();
        let p_ab =
            0.5 * (a.iter().map(|v| v * v).sum::<f64>() - b.iter().map(|v| v * v).sum::<f64>());
        assert!(
            (p_ef - p_ab).abs() < 1e-13,
            "power wave exchange must conserve power: {p_ef} vs {p_ab}"
        );
        let (e_back, f_back) = power_waves_to_effort_flow(&a, &b, &z0);
        for i in 0..3 {
            assert!((e[i] - e_back[i]).abs() < 1e-13);
            assert!((f[i] - f_back[i]).abs() < 1e-13);
        }

        // 2. Strongly asymmetric absorption (a_L = 0, a_R = 0.6): y_l < 0 is VALID and full 2x2 Y is SPD!
        let (r_l, r_r, t) = (0.4, 0.0, 0.6); // a_L = 0.0, a_R = 0.4 -> y_l < 0!
        let port = redheffer_to_cayley_admittance(r_l, r_r, t);
        assert!(
            port.y_l < 0.0,
            "asymmetric absorption test case must produce negative shunt y_l={}",
            port.y_l
        );
        assert!(
            port.is_passive(1e-12),
            "full 2x2 admittance block must remain strictly SPD without clamping!"
        );
        let s2 = PortScatteringMatrix::from_reciprocal_2port(r_l, r_r, t);
        assert!(s2.is_passive(1e-12));
        let y2 = scattering_to_admittance(&s2).unwrap();
        assert!(y2.is_admittance_passive(1e-12));
        let block = cayley_admittance_block_2port(r_l, r_r, t);
        for (r, row) in block.iter().enumerate() {
            for (c, &val) in row.iter().enumerate() {
                assert!((y2.get(r, c) - val).abs() < 1e-12);
            }
        }
        let s2_back = admittance_to_scattering(&y2).unwrap();
        for i in 0..4 {
            assert!((s2.data[i] - s2_back.data[i]).abs() < 1e-12);
        }

        // 3. Lossless skew-symmetric Dirac admittance (Y^T = -Y) -> orthogonal scattering S^T S = I!
        let y_skew = PortScatteringMatrix::from_row_major(
            3,
            vec![0.0, 1.2, -0.7, -1.2, 0.0, 0.5, 0.7, -0.5, 0.0],
        )
        .unwrap();
        assert!(y_skew.is_admittance_passive(1e-12));
        let s_orth = admittance_to_scattering(&y_skew).unwrap();
        assert!(
            s_orth.is_orthogonal(1e-12),
            "skew-Dirac admittance must map to orthogonal scattering S^T S = I"
        );
        let prod_id = s_orth.transpose().mul(&s_orth).unwrap();
        let eye3 = PortScatteringMatrix::identity(3);
        for i in 0..9 {
            assert!((prod_id.data[i] - eye3.data[i]).abs() < 1e-12);
        }
        let v_out = s_orth.apply(&[1.0, -2.0, 0.5]);
        let n_in = 1.0 + 4.0 + 0.25;
        let n_out: f64 = v_out.iter().map(|v| v * v).sum();
        assert!((n_in - n_out).abs() < 1e-12);
        assert!(s_orth.is_passive(1e-12));

        // 4. Exact multi-port Redheffer Star-Product <-> Schur Complement identity:
        //    C(S_A ★ S_B) == Schur(Y_A ⊕_iface Y_B) for general 4x4 matrices across k=2 interface!
        let make_passive_y = |diag: [f64; 4], off: f64| {
            let mut m = PortScatteringMatrix::zeros(4);
            for (i, &d) in diag.iter().enumerate() {
                m.set(i, i, d);
            }
            for i in 0..3 {
                m.set(i, i + 1, off);
                m.set(i + 1, i, off);
            }
            m.set(0, 3, -0.15 * off);
            m.set(3, 0, -0.15 * off);
            m
        };
        let ya = make_passive_y([1.4, 1.1, 1.6, 1.3], -0.25);
        let yb = make_passive_y([1.2, 1.5, 1.0, 1.7], -0.20);
        let sa = admittance_to_scattering(&ya).unwrap();
        let sb = admittance_to_scattering(&yb).unwrap();
        assert!(sa.is_passive(1e-12) && sb.is_passive(1e-12));

        // Left-hand side: C(S_A ★ S_B)
        let s_star = redheffer_star_product(&sa, &sb, 2).unwrap();
        assert!(s_star.is_passive(1e-12));
        let y_from_star = scattering_to_admittance(&s_star).unwrap();

        // Right-hand side: Schur complement of interface block (Y_A22 + Y_B11) in Y_A ⊕_iface Y_B
        // Outer ports are [A_1 (2), B_2 (2)], internal interface is I (2):
        // Y_eff = [[Y_A11, 0], [0, Y_B22]] - [[Y_A12], [Y_B21]] (Y_A22 + Y_B11)^{-1} [Y_A21, Y_B12]
        let mut y_ii = vec![0.0; 4];
        for i in 0..2 {
            for j in 0..2 {
                y_ii[i * 2 + j] = ya.get(2 + i, 2 + j) + yb.get(i, j);
            }
        }
        let y_ii_inv = invert_dense_matrix(&y_ii, 2).unwrap();
        let mut y_oi = vec![0.0; 4 * 2];
        let mut y_io = vec![0.0; 2 * 4];
        for i in 0..2 {
            for j in 0..2 {
                y_oi[i * 2 + j] = ya.get(i, 2 + j);
                y_oi[(2 + i) * 2 + j] = yb.get(2 + i, j);
                y_io[j * 4 + i] = ya.get(2 + j, i);
                y_io[j * 4 + (2 + i)] = yb.get(j, 2 + i);
            }
        }
        let tmp = mat_mul_rect(&y_oi, 4, 2, &y_ii_inv, 2);
        let schur_sub = mat_mul_rect(&tmp, 4, 2, &y_io, 4);
        let mut y_schur = PortScatteringMatrix::zeros(4);
        for i in 0..2 {
            for j in 0..2 {
                y_schur.set(i, j, ya.get(i, j));
                y_schur.set(2 + i, 2 + j, yb.get(2 + i, 2 + j));
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                let v = y_schur.get(i, j) - schur_sub[i * 4 + j];
                y_schur.set(i, j, v);
                assert!(
                    (y_from_star.get(i, j) - v).abs() < 1e-11,
                    "Redheffer <-> Schur mismatch at ({i},{j}): star={} schur={v}",
                    y_from_star.get(i, j)
                );
            }
        }
    }
}
