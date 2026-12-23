//! Unified Radiative Transfer, Diffusion Synthetic Acceleration (DSA), 3D Volumetric Radiance
//! Cascades, 3D Mesh/Tet Subsurface Scattering (SSS), and IFT Radiative Adjoint solvers.
//!
//! Pure `ZeroModel` mathematics with zero neural-runtime dependencies: every SPD linear solve
//! automatically dispatches through the process-wide [`PhysicsAccelerator`] (such as `GEODE 0006`
//! installed by `kerf_engine::init_unified_backends()`) with exact $r^\top z > 0$ SPD guarding and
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
                            let (ml, mr, w) = (
                                port_area * p.y_l.max(0.0),
                                port_area * p.y_r.max(0.0),
                                port_area * p.g_e.max(0.0),
                            );
                            mass[u] += ml;
                            mass[v] += mr;
                            diag[u] += ml;
                            diag[v] += mr;
                            if w > 1e-18 {
                                edges.push((u as u32, v as u32, w, h as f32, dir));
                                diag[u] += w;
                                diag[v] += w;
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
/// to its SPD $\Pi$-network admittance `(y_L, y_R, g_e)`.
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
}
