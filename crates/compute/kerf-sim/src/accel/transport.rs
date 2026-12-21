//! Unified Radiative Transfer, Diffusion Synthetic Acceleration (DSA), 3D Volumetric Radiance
//! Cascades, 3D Mesh/Tet Subsurface Scattering (SSS), and IFT Radiative Adjoint solvers.
//!
//! Pure `ZeroModel` mathematics with zero neural-runtime dependencies: every SPD linear solve
//! automatically dispatches through the process-wide [`PhysicsAccelerator`] (such as `GEODE 0002`
//! installed by `kerf_engine::init_unified_backends()`) with exact $r^\top z > 0$ SPD guarding and
//! deterministic Jacobi fallback.

mod acoustics;
mod sss;
mod volumetric;

pub use acoustics::{
    solve_multiroom_acoustic_diffusion, solve_multiroom_acoustic_laplace_decay,
    AcousticDiffusionConfig, AcousticDiffusionResult, AcousticLaplaceDecayConfig,
    AcousticLaplaceDecayResult, AcousticRoomGrid,
};
pub use sss::{
    solve_mesh_sss, solve_radiative_adjoint_ift, solve_tet_sss, MeshSssConfig, MeshSssResult,
    RadiativeAdjointResult,
};
pub use volumetric::{
    solve_volumetric_rc_dsa, solve_volumetric_rc_dsa_adjoint_ift, solve_volumetric_rc_dsa_clumped,
    solve_volumetric_rc_dsa_grid, solve_volumetric_rc_dsa_grid_clumped,
    solve_volumetric_rc_redheffer_single_shot, DsaPrecondMode, VolumetricGridInput,
    VolumetricRcAdjointResult, VolumetricRcDsaConfig, VolumetricRcDsaResult,
};

use super::{
    apply_spd_guarded, physics_accelerator, PhysicsAccelerator, PhysicsCouplingKind, PhysicsEdge,
    PhysicsGraph, PhysicsNodeKind, SpdOperator,
};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Direct Grade-0 preconditioner node threshold for structured 3D grids before switching to
/// 2-level coarse-brick V-cycle. Unstructured meshes (e.g. Mesh/Tet SSS with `grid_dims == None`)
/// dispatch directly into GEODE's $O(N)$ Track 8 Adaptive RG hierarchy up to `UNSTRUCTURED_MAX_NODES`.
const DIRECT_GRAPH_MAX_NODES: usize = 16_384;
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
    /// Canonical GEODE 0003 edge coupling kind (`ScalarFlux`, `RadiativeAniso`, or `AcousticFlux`).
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

    /// Lower to a Grade-0 scalar [`PhysicsGraph`] accepted by [`PhysicsAccelerator`].
    pub fn to_physics_graph(&self) -> PhysicsGraph {
        let mut edges: Vec<PhysicsEdge> = self
            .edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.2 > 0.0 && e.2.is_finite())
            .map(|(ei, &(u, v, w, len, dir))| {
                let iso = self
                    .edge_iso_ratio
                    .as_ref()
                    .and_then(|v| v.get(ei).copied())
                    .unwrap_or(1.0)
                    .clamp(0.05, 1.0);
                PhysicsEdge::new([u, v], w as f32, len, dir, 0.0, self.coupling_kind, iso)
            })
            .collect();
        edges.sort_by_key(|e| (e.src, e.dst));

        let mut d_phys = Vec::with_capacity(self.n);
        let mut d_mass = Vec::with_capacity(self.n);
        let mut d_ext = Vec::with_capacity(self.n);
        let mut stiff_ratio = Vec::with_capacity(self.n);
        let mut free_mask = Vec::with_capacity(self.n);
        for i in 0..self.n {
            let d = (self.diag[i] as f32).max(1e-12);
            let m = (self.mass[i] as f32).max(0.0);
            let ex = (self.ext[i] as f32).max(0.0);
            let k_edge = (d - m - ex).max(0.0);
            let mut mp = [0.0f32; 9];
            mp[0] = d;
            let mut mm = [0.0f32; 9];
            mm[0] = m;
            let mut me = [0.0f32; 9];
            me[0] = ex;
            d_phys.push(mp);
            d_mass.push(mm);
            d_ext.push(me);
            stiff_ratio.push((k_edge / d).clamp(0.0, 1.0));
            free_mask.push(self.diag[i] > 0.0);
        }
        let has_mass = self.mass.iter().any(|&v| v > 0.0);
        let has_ext = self.ext.iter().any(|&v| v > 0.0);
        PhysicsGraph {
            num_nodes: self.n,
            node_kind: vec![PhysicsNodeKind::ScalarField; self.n],
            free_mask,
            d_phys,
            d_phys6: None,
            d_mass: has_mass.then_some(d_mass),
            d_ext: has_ext.then_some(d_ext),
            stiff_ratio,
            edges,
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: Some(self.node_pos.clone()),
            nullspace_zero_mean: None,
            dof_layout_6dof: false,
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

        let mut diag = vec![0.0; n];
        let mut mass = vec![0.0; n];
        let mut ext = vec![0.0; n];
        let mut edges = Vec::with_capacity(n * 3);
        let mut edge_iso = Vec::with_capacity(n * 3);
        let mut has_aniso = false;
        let mut node_pos = Vec::with_capacity(n);

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let id = idx(i, j, k);
                    node_pos.push([
                        (i as f32 + 0.5) * h as f32,
                        (j as f32 + 0.5) * h as f32,
                        (k as f32 + 0.5) * h as f32,
                    ]);
                    let m = sigma_a[id].max(0.0) * cell_vol;
                    mass[id] = m;
                    diag[id] = m;
                }
            }
        }

        let bnd_cond = |d_val: f64| -> f64 {
            if d_val <= 1e-18 || alpha_3d <= 1e-18 {
                0.0
            } else {
                alpha_3d * h * h / (1.0 + alpha_3d * h / (2.0 * d_val))
            }
        };

        let axes: [([usize; 3], [f32; 3]); 3] = [
            ([1, 0, 0], [1.0, 0.0, 0.0]),
            ([0, 1, 0], [0.0, 1.0, 0.0]),
            ([0, 0, 1], [0.0, 0.0, 1.0]),
        ];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let u = idx(i, j, k);
                    let du = diff_axes[u];
                    let coords = [i, j, k];
                    for (axis, &(step, dir)) in axes.iter().enumerate() {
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
                                if iso < 0.99 {
                                    has_aniso = true;
                                }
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
}

enum ScalarPrecondBackend {
    Jacobi,
    DirectOp(Box<dyn SpdOperator>),
    BrickOp {
        dims: [usize; 3],
        b: usize,
        bdims: [usize; 3],
        omega: f64,
        coarse_op: Box<dyn SpdOperator>,
        n_coarse: usize,
    },
}

/// Guarded SPD scalar preconditioner bridging `ZeroModel` Jacobi and [`PhysicsAccelerator`]
/// (Track 21 native 1-DOF Grade-0 Adaptive-RG operator for all unstructured meshes and 3D grids
/// up to `DIRECT_GRAPH_MAX_NODES`, and 2-level coarse-brick V-cycle for ultra-large 3D grids).
pub struct ScalarSpdPreconditioner {
    inv_diag: Vec<f64>,
    backend: ScalarPrecondBackend,
}

impl ScalarSpdPreconditioner {
    /// Build the best available SPD preconditioner for `system` using `accel` (or the global
    /// [`physics_accelerator`] when `None`).
    pub fn build(
        system: &SparseSpdScalarSystem,
        grid_dims: Option<[usize; 3]>,
        accel: Option<&Arc<dyn PhysicsAccelerator>>,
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
            let pg = system.to_physics_graph();
            if let Some(Ok(op)) = candidate.build_graph_preconditioner(&pg, &[], None) {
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
                let pg = coarse_sys.to_physics_graph();
                if let Some(Ok(coarse_op)) = candidate.build_graph_preconditioner(&pg, &[], None) {
                    return Self {
                        inv_diag,
                        backend: ScalarPrecondBackend::BrickOp {
                            dims,
                            b,
                            bdims,
                            omega: 0.65,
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
                // Track 21: native 1-DOF Grade-0 fast path (zero 3x padding allocation).
                if apply_spd_guarded(op.as_ref(), r, z, None) {
                    return true;
                }
                // Compatibility fallback for external 3-DOF lane-0 SpdOperators.
                let mut r3 = vec![0.0f64; n * 3];
                let mut z3 = vec![0.0f64; n * 3];
                for i in 0..n {
                    r3[3 * i] = r[i];
                }
                if apply_spd_guarded(op.as_ref(), &r3, &mut z3, None) {
                    let mut rz = 0.0;
                    for i in 0..n {
                        z[i] = z3[3 * i];
                        rz += r[i] * z[i];
                    }
                    let r2: f64 = r.iter().map(|v| v * v).sum();
                    if rz.is_finite() && (r2 <= 1e-30 || rz > 1e-30) {
                        return true;
                    }
                }
                self.apply_jacobi(r, z);
                false
            }
            ScalarPrecondBackend::BrickOp {
                dims,
                b,
                bdims,
                omega,
                coarse_op,
                n_coarse,
            } => {
                let [nx, ny, nz] = *dims;
                let [bx, by, _] = *bdims;
                let mut z0 = vec![0.0; n];
                for i in 0..n {
                    z0[i] = omega * self.inv_diag[i] * r[i];
                }
                let mut az0 = vec![0.0; n];
                system.apply(&z0, &mut az0);
                let mut r_c = vec![0.0; *n_coarse];
                for k in 0..nz {
                    let ck = k / b;
                    for j in 0..ny {
                        let cj = j / b;
                        for i in 0..nx {
                            let u = (k * ny + j) * nx + i;
                            let cu = (ck * by + cj) * bx + (i / b);
                            r_c[cu] += r[u] - az0[u];
                        }
                    }
                }
                let mut z_c = vec![0.0; *n_coarse];
                if !apply_spd_guarded(coarse_op.as_ref(), &r_c, &mut z_c, None) {
                    let mut r_c3 = vec![0.0; n_coarse * 3];
                    let mut z_c3 = vec![0.0; n_coarse * 3];
                    for i in 0..*n_coarse {
                        r_c3[3 * i] = r_c[i];
                    }
                    if !apply_spd_guarded(coarse_op.as_ref(), &r_c3, &mut z_c3, None) {
                        self.apply_jacobi(r, z);
                        return false;
                    }
                    for i in 0..*n_coarse {
                        z_c[i] = z_c3[3 * i];
                    }
                }
                let mut p_f = vec![0.0; n];
                for k in 0..nz {
                    let ck = k / b;
                    for j in 0..ny {
                        let cj = j / b;
                        for i in 0..nx {
                            let u = (k * ny + j) * nx + i;
                            let cu = (ck * by + cj) * bx + (i / b);
                            p_f[u] = z_c[cu];
                        }
                    }
                }
                let mut a_pf = vec![0.0; n];
                system.apply(&p_f, &mut a_pf);
                let mut rz = 0.0;
                for i in 0..n {
                    let zi = z0[i] + p_f[i] - omega * self.inv_diag[i] * a_pf[i];
                    if !zi.is_finite() {
                        self.apply_jacobi(r, z);
                        return false;
                    }
                    z[i] = zi;
                    rz += r[i] * zi;
                }
                let r2: f64 = r.iter().map(|v| v * v).sum();
                if rz.is_finite() && (r2 <= 1e-30 || rz > 1e-30) {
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
    let bx = nx.div_ceil(b);
    let by = ny.div_ceil(b);
    let bz = nz.div_ceil(b);
    let nb = bx * by * bz;
    let cidx = |ci: usize, cj: usize, ck: usize| (ck * by + cj) * bx + ci;

    let mut c_mass = vec![0.0; nb];
    let mut c_ext = vec![0.0; nb];
    let mut c_diag = vec![0.0; nb];
    let mut c_pos = vec![[0.0f32; 3]; nb];
    let mut c_cnt = vec![0u32; nb];

    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let u = (k * ny + j) * nx + i;
                let cu = cidx(i / b, j / b, k / b);
                c_mass[cu] += fine.mass[u];
                c_ext[cu] += fine.ext[u];
                c_diag[cu] += fine.mass[u] + fine.ext[u];
                for a in 0..3 {
                    c_pos[cu][a] += fine.node_pos[u][a];
                }
                c_cnt[cu] += 1;
            }
        }
    }
    for cu in 0..nb {
        if c_cnt[cu] > 0 {
            let inv = 1.0 / c_cnt[cu] as f32;
            for coord in &mut c_pos[cu] {
                *coord *= inv;
            }
        }
    }

    let mut map = BTreeMap::<(u32, u32), (f64, [f32; 3])>::new();
    for &(u, v, w, _, dir) in &fine.edges {
        let (ui, vi) = (u as usize, v as usize);
        let cu = cidx((ui % nx) / b, ((ui / nx) % ny) / b, (ui / (nx * ny)) / b) as u32;
        let cv = cidx((vi % nx) / b, ((vi / nx) % ny) / b, (vi / (nx * ny)) / b) as u32;
        if cu == cv {
            continue;
        }
        let key = if cu < cv { (cu, cv) } else { (cv, cu) };
        map.entry(key).or_insert((0.0, dir)).0 += w;
    }
    let h_coarse = if fine.node_pos.len() >= 2 {
        ((fine.node_pos[1][0] - fine.node_pos[0][0]).abs() * b as f32).max(1e-4)
    } else {
        b as f32
    };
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

/// Convergence telemetry from [`solve_spd_scalar_pcg`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarPcgResult {
    pub iters: usize,
    pub rel_res: f64,
    pub accelerator_used: bool,
}

/// Solve an SPD scalar system $A x = b$ via Preconditioned Conjugate Gradient with guarded
/// [`ScalarSpdPreconditioner`].
pub fn solve_spd_scalar_pcg(
    system: &SparseSpdScalarSystem,
    precond: &ScalarSpdPreconditioner,
    rhs: &[f64],
    x_out: &mut [f64],
    tol: f64,
    max_iters: usize,
) -> ScalarPcgResult {
    let n = system.n;
    x_out.fill(0.0);
    let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    if n == 0 || b_norm <= 1e-18 {
        return ScalarPcgResult {
            iters: 0,
            rel_res: 0.0,
            accelerator_used: precond.is_accelerated(),
        };
    }

    let mut r = rhs.to_vec();
    let mut z = vec![0.0; n];
    let mut used_accel = precond.apply(system, &r, &mut z);
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    if !(rz > 0.0 && rz.is_finite()) {
        return ScalarPcgResult {
            iters: 0,
            rel_res: 1.0,
            accelerator_used: false,
        };
    }

    let mut p = z.clone();
    let mut ap = vec![0.0; n];
    let mut iters = 0;
    let mut rel_res = 1.0;

    for k in 1..=max_iters {
        iters = k;
        system.apply(&p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if !(pap > 1e-30 && pap.is_finite()) {
            break;
        }
        let alpha = rz / pap;
        let mut r_sq = 0.0;
        for i in 0..n {
            x_out[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r_sq += r[i] * r[i];
        }
        rel_res = r_sq.sqrt() / b_norm;
        if rel_res <= tol {
            break;
        }
        used_accel |= precond.apply(system, &r, &mut z);
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        if !(rz_new > 0.0 && rz_new.is_finite()) {
            break;
        }
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }

    ScalarPcgResult {
        iters,
        rel_res,
        accelerator_used: used_accel,
    }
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
    let mut total_sweeps = 1usize;
    let mut rel_res = 1.0;
    let mut r = rhs.to_vec();

    while total_sweeps < max_total_sweeps {
        let beta = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        rel_res = beta / rhs_norm;
        if rel_res <= tol {
            break;
        }
        let m = restart.max(1).min(max_total_sweeps - total_sweeps);
        let mut v: Vec<Vec<f64>> = Vec::with_capacity(m + 1);
        let mut z_basis: Vec<Vec<f64>> = Vec::with_capacity(m);
        v.push(r.iter().map(|&val| val / beta).collect());

        let mut h_mat = vec![vec![0.0; m]; m + 1];
        let mut cs = vec![0.0; m];
        let mut sn = vec![0.0; m];
        let mut g = vec![0.0; m + 1];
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
            if h_next > 1e-16 {
                v.push(w.iter().map(|&val| val / h_next).collect());
            } else {
                v.push(vec![0.0; n]);
            }

            for i in 0..j {
                let tmp = cs[i] * h_mat[i][j] + sn[i] * h_mat[i + 1][j];
                h_mat[i + 1][j] = -sn[i] * h_mat[i][j] + cs[i] * h_mat[i + 1][j];
                h_mat[i][j] = tmp;
            }
            let denom = h_mat[j][j].hypot(h_mat[j + 1][j]).max(1e-30);
            cs[j] = h_mat[j][j] / denom;
            sn[j] = h_mat[j + 1][j] / denom;
            h_mat[j][j] = cs[j] * h_mat[j][j] + sn[j] * h_mat[j + 1][j];
            h_mat[j + 1][j] = 0.0;

            let g_next = -sn[j] * g[j];
            g[j] *= cs[j];
            g[j + 1] = g_next;
            steps_done = j + 1;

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
