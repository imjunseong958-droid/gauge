//! Track 3C (`#891`): Stochastic GENERIC Symplectic Reservoir SGS mode wired into [`FluidGrid`].
//!
//! Couples coarse 3D MAC velocity bricks with a persistent 3D vector symplectic vorticity
//! reservoir $r_\omega$ and non-negative thermal/turbulent energy bath $e_{\text{sgs}} \ge 0$:
//! - Self-adjoint 3D brick-graph curl ($C = C^\top$) with momentum-conserving projection $P_0 K$.
//! - 3-stage Strang–Cayley reversible helical coupling (exact $SO(3)$ Rodrigues precession +
//!   implicit symplectic midpoint Schur-CG) conserving Hamiltonian energy to machine precision.
//! - Implicit-midpoint Laplacian cascade ($u \to e_{\text{sgs}}$) + deterministic-seed
//!   Stratonovich / Parseval FDT noise ($\Sigma \Sigma^\top = 2 T_{\text{sgs}} M_{\text{res}}$)
//!   with exact quadratic energy-budget clamp guaranteeing $e_{\text{sgs}, i} \ge 0$ and
//!   $E_{\text{tot}}^{n+1} \le E_{\text{tot}}^n$ (zero passivity violations).

use super::super::advect::{cidx, uidx, vidx, widx};
use super::super::brick_precond::adaptive_brick_dim;
use super::super::FluidGrid;
use crate::accel::SubgridClosureState;
use std::any::Any;

/// Resolved field representation coupled to the vector symplectic vorticity reservoir $r_\omega$.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SymplecticFieldMode {
    /// Resolved 3D velocity $\mathbf{u}$ ($\bar{\omega} = C \mathbf{u}$), matching brick velocity closure.
    #[default]
    Velocity,
    /// Resolved 3D vorticity $\boldsymbol{\omega}$ ($\bar{\omega} = \boldsymbol{\omega}$), conserving
    /// vorticity Casimirs $\sum_i \omega_i$ and $\nabla_h \cdot \omega = 0$.
    Vorticity,
}

/// Configuration for the Stochastic GENERIC Symplectic Reservoir SGS closure on [`FluidGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SymplecticReservoirSgsConfig {
    pub gamma_helical: f64,
    pub gamma_curl: f64,
    pub gamma_precession: f64,
    pub reservoir_stiffness: f64,
    pub reservoir_damping: f64,
    pub eddy_viscosity: f64,
    pub cascade_fraction: f64,
    pub bath_decay: f64,
    pub t_sgs_scale: f64,
    pub t_omega_gain: f64,
    pub t_sgs_floor: f64,
    pub cg_max_iters: usize,
    pub cg_tol: f64,
    pub use_parseval_zero_mean: bool,
    pub field_mode: SymplecticFieldMode,
    pub seed: u64,
}

impl Default for SymplecticReservoirSgsConfig {
    fn default() -> Self {
        Self {
            gamma_helical: 0.25,
            gamma_curl: 0.15,
            gamma_precession: 0.10,
            reservoir_stiffness: 1.0,
            reservoir_damping: 0.20,
            eddy_viscosity: 0.02,
            cascade_fraction: 1.0,
            bath_decay: 0.0,
            t_sgs_scale: 0.25,
            t_omega_gain: 0.50,
            t_sgs_floor: 0.0,
            cg_max_iters: 80,
            cg_tol: 1.0e-13,
            use_parseval_zero_mean: true,
            field_mode: SymplecticFieldMode::Velocity,
            seed: 0,
        }
    }
}

/// Per-step energy, momentum, passivity, and backscatter telemetry for [`SymplecticReservoirSgsState`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SymplecticFluidStepReport {
    pub ke_before: f64,
    pub ke_after: f64,
    pub reservoir_e_before: f64,
    pub reservoir_e_after: f64,
    pub bath_e_before: f64,
    pub bath_e_after: f64,
    pub rev_energy_drift: f64,
    pub backscatter_transfer: f64,
    pub momentum_drift: f64,
    pub passive: bool,
    pub bath_nonneg: bool,
    pub clamp_fraction: f64,
}

/// Persistent per-grid vector symplectic vorticity reservoir $r_\omega$ and non-negative subgrid
/// energy bath $e_{\text{sgs}} \ge 0$ for [`FluidGrid`].
#[derive(Clone, Debug)]
pub struct SymplecticReservoirSgsState {
    b: usize,
    b_dims: [usize; 3],
    r_vorticity: Vec<[f64; 3]>,
    e_sgs: Vec<f64>,
    last_c_r: f64,
    step_idx: u64,
    last_report: Option<SymplecticFluidStepReport>,
}

impl SymplecticReservoirSgsState {
    pub fn new(dims: [usize; 3]) -> Self {
        let b = adaptive_brick_dim(dims).max(1);
        let b_dims = [
            dims[0].div_ceil(b),
            dims[1].div_ceil(b),
            dims[2].div_ceil(b),
        ];
        let nb = b_dims[0] * b_dims[1] * b_dims[2];
        Self {
            b,
            b_dims,
            r_vorticity: vec![[0.0; 3]; nb],
            e_sgs: vec![0.0; nb],
            last_c_r: 1.0,
            step_idx: 0,
            last_report: None,
        }
    }

    #[inline]
    pub fn brick_dims(&self) -> [usize; 3] {
        self.b_dims
    }

    #[inline]
    pub fn r_vorticity(&self) -> &[[f64; 3]] {
        &self.r_vorticity
    }

    #[inline]
    pub fn e_sgs(&self) -> &[f64] {
        &self.e_sgs
    }

    #[inline]
    pub fn step_idx(&self) -> u64 {
        self.step_idx
    }

    #[inline]
    pub fn last_report(&self) -> Option<SymplecticFluidStepReport> {
        self.last_report
    }

    #[inline]
    pub fn reservoir_energy(&self, c_r: f64) -> f64 {
        0.5 * c_r.max(1e-6) * sum_norm2(&self.r_vorticity)
    }

    /// Apply one Track 3C (`#891`) Stochastic GENERIC Symplectic Reservoir SGS step onto staggered
    /// MAC velocity buffers `(u, v, w)`.
    pub fn apply(
        &mut self,
        cfg: SymplecticReservoirSgsConfig,
        dims: [usize; 3],
        voxel_size: f32,
        dt: f32,
        vel: (&mut [f32], &mut [f32], &mut [f32]),
    ) -> SymplecticFluidStepReport {
        let [nx, ny, nz] = dims;
        if nx < 2 || ny < 2 || nz < 2 || !(dt.is_finite() && dt > 0.0) {
            return SymplecticFluidStepReport {
                passive: true,
                bath_nonneg: true,
                ..SymplecticFluidStepReport::default()
            };
        }
        let b = adaptive_brick_dim(dims).max(1);
        let b_dims = [nx.div_ceil(b), ny.div_ceil(b), nz.div_ceil(b)];
        let [bx, by, bz] = b_dims;
        let nb = bx * by * bz;
        if self.b != b || self.b_dims != b_dims || self.r_vorticity.len() != nb {
            self.b = b;
            self.b_dims = b_dims;
            self.r_vorticity.resize(nb, [0.0; 3]);
            self.e_sgs.resize(nb, 0.0);
        }

        let (u, v, w) = vel;
        let (mut u_bricks, mut counts) = (vec![[0.0f64; 3]; nb], vec![0.0f64; nb]);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let cid = cidx(i / b, j / b, k / b, bx, by);
                    u_bricks[cid][0] +=
                        0.5 * f64::from(u[uidx(i, j, k, nx, ny)] + u[uidx(i + 1, j, k, nx, ny)]);
                    u_bricks[cid][1] +=
                        0.5 * f64::from(v[vidx(i, j, k, nx, ny)] + v[vidx(i, j + 1, k, nx, ny)]);
                    u_bricks[cid][2] +=
                        0.5 * f64::from(w[widx(i, j, k, nx, ny)] + w[widx(i, j, k + 1, nx, ny)]);
                    counts[cid] += 1.0;
                }
            }
        }
        for (ub, &c) in u_bricks.iter_mut().zip(&counts) {
            let inv = 1.0 / c.max(1.0);
            for val in ub.iter_mut() {
                *val *= inv;
            }
        }
        let brick_h = f64::from(b as f32 * voxel_size.max(1e-5));
        let edges = build_brick_edges(b_dims, brick_h);
        let u_orig = u_bricks.clone();

        let report = step_brick_symplectic_generic(
            &mut u_bricks,
            &mut self.r_vorticity,
            &mut self.e_sgs,
            &edges,
            &mut self.step_idx,
            f64::from(dt),
            &cfg,
        );
        self.last_c_r = cfg.reservoir_stiffness.max(1e-6);
        self.last_report = Some(report);

        if report.passive
            && report.bath_nonneg
            && u_bricks.iter().flatten().all(|val| val.is_finite())
        {
            let du_brick: Vec<[f32; 3]> = u_bricks
                .iter()
                .zip(&u_orig)
                .map(|(n_v, o_v)| {
                    [
                        (n_v[0] - o_v[0]) as f32,
                        (n_v[1] - o_v[1]) as f32,
                        (n_v[2] - o_v[2]) as f32,
                    ]
                })
                .collect();
            // Exact fine-grid MAC kinetic energy passivity guard (non-double-counted 1x bound):
            // ΔKE_fine(s) = s * <u_fine, P du> + 0.5 * s^2 * ||P du||^2 <= ΔE_backscatter_allowed.
            // Since coarse passivity gives ΔK_coarse <= -ΔE_subgrid, taking min(ΔK_coarse^+, (-ΔE_subgrid)^+)
            // caps fine-grid KE gain at 1x actual reservoir backscatter (0 when coarse flow dissipates).
            let cells_per_brick = ((nx * ny * nz) as f64) / (nb.max(1) as f64);
            let coarse_ke_gain = (report.ke_after - report.ke_before).max(0.0);
            let subgrid_release = ((report.reservoir_e_before + report.bath_e_before)
                - (report.reservoir_e_after + report.bath_e_after))
                .max(0.0);
            let allowed_fine_dke = coarse_ke_gain.min(subgrid_release) * cells_per_brick;
            let (mut lin_term, mut quad_term) = (0.0f64, 0.0f64);
            for k in 0..nz {
                for j in 0..ny {
                    for i in 1..nx {
                        let c0 = cidx((i - 1) / b, j / b, k / b, bx, by);
                        let c1 = cidx(i / b, j / b, k / b, bx, by);
                        let du = 0.5 * f64::from(du_brick[c0][0] + du_brick[c1][0]);
                        let uf = f64::from(u[uidx(i, j, k, nx, ny)]);
                        lin_term += uf * du;
                        quad_term += du * du;
                    }
                }
            }
            for k in 0..nz {
                for j in 1..ny {
                    for i in 0..nx {
                        let c0 = cidx(i / b, (j - 1) / b, k / b, bx, by);
                        let c1 = cidx(i / b, j / b, k / b, bx, by);
                        let dv = 0.5 * f64::from(du_brick[c0][1] + du_brick[c1][1]);
                        let vf = f64::from(v[vidx(i, j, k, nx, ny)]);
                        lin_term += vf * dv;
                        quad_term += dv * dv;
                    }
                }
            }
            for k in 1..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let c0 = cidx(i / b, j / b, (k - 1) / b, bx, by);
                        let c1 = cidx(i / b, j / b, k / b, bx, by);
                        let dw = 0.5 * f64::from(du_brick[c0][2] + du_brick[c1][2]);
                        let wf = f64::from(w[widx(i, j, k, nx, ny)]);
                        lin_term += wf * dw;
                        quad_term += dw * dw;
                    }
                }
            }
            let dke_full = lin_term + 0.5 * quad_term;
            let s_fine = if dke_full > allowed_fine_dke + 1e-12 && quad_term > 1e-24 {
                let a = 0.5 * quad_term;
                let disc = (lin_term * lin_term + 4.0 * a * allowed_fine_dke).max(0.0);
                ((-lin_term + disc.sqrt()) / (2.0 * a)).clamp(0.0, 1.0) as f32
            } else {
                1.0f32
            };
            if s_fine > 0.0 {
                for k in 0..nz {
                    for j in 0..ny {
                        for i in 1..nx {
                            let c0 = cidx((i - 1) / b, j / b, k / b, bx, by);
                            let c1 = cidx(i / b, j / b, k / b, bx, by);
                            u[uidx(i, j, k, nx, ny)] +=
                                0.5 * s_fine * (du_brick[c0][0] + du_brick[c1][0]);
                        }
                    }
                }
                for k in 0..nz {
                    for j in 1..ny {
                        for i in 0..nx {
                            let c0 = cidx(i / b, (j - 1) / b, k / b, bx, by);
                            let c1 = cidx(i / b, j / b, k / b, bx, by);
                            v[vidx(i, j, k, nx, ny)] +=
                                0.5 * s_fine * (du_brick[c0][1] + du_brick[c1][1]);
                        }
                    }
                }
                for k in 1..nz {
                    for j in 0..ny {
                        for i in 0..nx {
                            let c0 = cidx(i / b, j / b, (k - 1) / b, bx, by);
                            let c1 = cidx(i / b, j / b, k / b, bx, by);
                            w[widx(i, j, k, nx, ny)] +=
                                0.5 * s_fine * (du_brick[c0][2] + du_brick[c1][2]);
                        }
                    }
                }
            }
        }
        report
    }
}

impl SubgridClosureState for SymplecticReservoirSgsState {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn reset(&mut self) {
        self.r_vorticity.fill([0.0; 3]);
        self.e_sgs.fill(0.0);
        self.step_idx = 0;
        self.last_report = None;
    }

    fn total_subgrid_energy(&self) -> f32 {
        let bath: f64 = self.e_sgs.iter().sum();
        (bath + self.reservoir_energy(self.last_c_r)) as f32
    }

    fn clone_box(&self) -> Box<dyn SubgridClosureState> {
        Box::new(self.clone())
    }
}

impl FluidGrid {
    /// Install or replace the existential non-Markovian [`SubgridClosureState`] on this grid
    /// (e.g., a `gauge_geode::GeodeMetriplecticState` with vector symplectic reservoir enabled).
    pub fn set_closure_state(&mut self, state: Option<Box<dyn SubgridClosureState>>) {
        self.closure_state = state;
    }

    /// Borrow the active existential [`SubgridClosureState`], if initialized.
    #[inline]
    pub fn closure_state(&self) -> Option<&dyn SubgridClosureState> {
        self.closure_state.as_deref()
    }

    /// Borrow the built-in Track 3C (`#891`) [`SymplecticReservoirSgsState`], if active.
    #[inline]
    pub fn symplectic_sgs_state(&self) -> Option<&SymplecticReservoirSgsState> {
        self.symp_sgs.as_ref()
    }

    /// Apply one built-in Track 3C (`#891`) Stochastic GENERIC Symplectic Reservoir SGS step
    /// onto this grid's MAC velocities, persisting `(r_vorticity, e_sgs, step_idx)` in `self.symp_sgs`.
    pub fn apply_symplectic_reservoir_sgs(
        &mut self,
        cfg: SymplecticReservoirSgsConfig,
        dt: f32,
    ) -> SymplecticFluidStepReport {
        let dims = [self.nx, self.ny, self.nz];
        let state = self
            .symp_sgs
            .get_or_insert_with(|| SymplecticReservoirSgsState::new(dims));
        state.apply(
            cfg,
            dims,
            self.cfg.voxel_size,
            dt,
            (&mut self.u, &mut self.v, &mut self.w),
        )
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn sum_norm2(xs: &[[f64; 3]]) -> f64 {
    xs.iter().map(|v| dot3(*v, *v)).sum()
}

#[inline]
fn rodrigues_rotate(theta: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    let t2 = dot3(theta, theta);
    let (c1, c2) = if t2 < 1e-10 {
        (
            1.0 - t2 / 6.0 + (t2 * t2) / 120.0,
            0.5 - t2 / 24.0 + (t2 * t2) / 720.0,
        )
    } else {
        let t = t2.sqrt();
        (t.sin() / t, (1.0 - t.cos()) / t2)
    };
    let txv = cross3(theta, v);
    let txtxv = cross3(theta, txv);
    [
        v[0] + c1 * txv[0] + c2 * txtxv[0],
        v[1] + c1 * txv[1] + c2 * txtxv[1],
        v[2] + c1 * txv[2] + c2 * txtxv[2],
    ]
}

#[inline]
fn project_zero_mean(v: &mut [[f64; 3]]) {
    if v.is_empty() {
        return;
    }
    let inv_n = 1.0 / (v.len() as f64);
    let mut mean = [0.0f64; 3];
    for x in v.iter() {
        for a in 0..3 {
            mean[a] += x[a] * inv_n;
        }
    }
    for x in v.iter_mut() {
        for a in 0..3 {
            x[a] -= mean[a];
        }
    }
}

fn build_brick_edges(b_dims: [usize; 3], brick_h: f64) -> Vec<(usize, usize, [f64; 3], f64)> {
    let [bx, by, bz] = b_dims;
    let mut edges = Vec::with_capacity(bx * by * bz * 3);
    for ck in 0..bz {
        for cj in 0..by {
            for ci in 0..bx {
                let id = cidx(ci, cj, ck, bx, by);
                if ci + 1 < bx {
                    edges.push((id, cidx(ci + 1, cj, ck, bx, by), [1.0, 0.0, 0.0], brick_h));
                }
                if cj + 1 < by {
                    edges.push((id, cidx(ci, cj + 1, ck, bx, by), [0.0, 1.0, 0.0], brick_h));
                }
                if ck + 1 < bz {
                    edges.push((id, cidx(ci, cj, ck + 1, bx, by), [0.0, 0.0, 1.0], brick_h));
                }
            }
        }
    }
    edges
}

fn curl_graph(field: &[[f64; 3]], edges: &[(usize, usize, [f64; 3], f64)]) -> Vec<[f64; 3]> {
    let mut out = vec![[0.0f64; 3]; field.len()];
    for &(p, q, d_hat, h_e) in edges {
        let inv_2h = 0.5 / h_e.max(1e-12);
        let fp = cross3(d_hat, field[q]);
        let fq = cross3(d_hat, field[p]);
        for a in 0..3 {
            out[p][a] += inv_2h * fp[a];
            out[q][a] -= inv_2h * fq[a];
        }
    }
    out
}

fn laplacian_graph(field: &[[f64; 3]], edges: &[(usize, usize, [f64; 3], f64)]) -> Vec<[f64; 3]> {
    let mut out = vec![[0.0f64; 3]; field.len()];
    for &(p, q, _, h_e) in edges {
        let w = 1.0 / (h_e.max(1e-12) * h_e.max(1e-12));
        for a in 0..3 {
            let diff = (field[p][a] - field[q][a]) * w;
            out[p][a] += diff;
            out[q][a] -= diff;
        }
    }
    out
}

fn cg_solve<F>(matvec: F, rhs: &[[f64; 3]], max_iters: usize, tol: f64) -> Vec<[f64; 3]>
where
    F: Fn(&[[f64; 3]]) -> Vec<[f64; 3]>,
{
    let n = rhs.len();
    let rhs_norm2 = sum_norm2(rhs);
    if n == 0 || rhs_norm2 <= 1e-300 {
        return vec![[0.0; 3]; n];
    }
    let (mut x, mut r) = (vec![[0.0f64; 3]; n], rhs.to_vec());
    let (mut p, mut rr, target) = (r.clone(), rhs_norm2, tol * tol * rhs_norm2);
    for _ in 0..max_iters.max(1) {
        if rr <= target {
            break;
        }
        let ap = matvec(&p);
        let pap: f64 = p.iter().zip(&ap).map(|(pi, api)| dot3(*pi, *api)).sum();
        if pap <= 1e-300 {
            break;
        }
        let alpha = rr / pap;
        let mut rr_new = 0.0f64;
        for i in 0..n {
            for a in 0..3 {
                x[i][a] += alpha * p[i][a];
                r[i][a] -= alpha * ap[i][a];
            }
            rr_new += dot3(r[i], r[i]);
        }
        if rr_new <= target {
            break;
        }
        let beta = rr_new / rr.max(1e-300);
        for i in 0..n {
            for a in 0..3 {
                p[i][a] = r[i][a] + beta * p[i][a];
            }
        }
        rr = rr_new;
    }
    x
}

fn parseval_noise(n: usize, seed: u64, step_idx: u64, zero_mean: bool) -> Vec<[f64; 3]> {
    let mut rng = seed
        .wrapping_mul(1_000_003)
        .wrapping_add(step_idx.wrapping_mul(2_654_435_761))
        ^ 0xA076_1D64_78BD_642F;
    let mut next_u01 = || -> f64 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    };
    let mut flat = Vec::with_capacity(n * 3 + 1);
    while flat.len() < n * 3 {
        let r = (-2.0 * next_u01().ln()).sqrt();
        let (s, c) = (std::f64::consts::TAU * next_u01()).sin_cos();
        flat.push(r * c);
        flat.push(r * s);
    }
    let mut xi: Vec<[f64; 3]> = (0..n)
        .map(|i| [flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2]])
        .collect();
    if zero_mean && n > 1 {
        project_zero_mean(&mut xi);
        let scale = ((n as f64) / ((n - 1) as f64)).sqrt();
        for x in &mut xi {
            for val in x.iter_mut() {
                *val *= scale;
            }
        }
    }
    xi
}

fn step_brick_symplectic_generic(
    u: &mut [[f64; 3]],
    r_vort: &mut [[f64; 3]],
    e_sgs: &mut [f64],
    edges: &[(usize, usize, [f64; 3], f64)],
    step_idx: &mut u64,
    dt: f64,
    cfg: &SymplecticReservoirSgsConfig,
) -> SymplecticFluidStepReport {
    let n = u.len();
    let c_r = cfg.reservoir_stiffness.max(1e-6);
    for e in e_sgs.iter_mut() {
        if *e < 0.0 || !e.is_finite() {
            *e = 0.0;
        }
    }
    let u_orig = u.to_vec();
    let (ke0, er0) = (0.5 * sum_norm2(u), 0.5 * c_r * sum_norm2(r_vort));
    let eb0: f64 = e_sgs.iter().sum();
    let e_tot0 = ke0 + er0 + eb0;

    // 1. Reversible 3-stage Strang-Cayley helical coupling with momentum-conserving P_0 K
    //    and 2-pass midpoint omega evaluation for time-reversibility.
    let eval_omega = |field: &[[f64; 3]]| -> Vec<[f64; 3]> {
        match cfg.field_mode {
            SymplecticFieldMode::Velocity => curl_graph(field, edges),
            SymplecticFieldMode::Vorticity => field.to_vec(),
        }
    };
    let u0_snap = u.to_vec();
    let r0_snap = r_vort.to_vec();
    let mut omega_bar = eval_omega(&u0_snap);
    let mut u_rev = u0_snap.clone();
    let mut r_rev_out = r0_snap.clone();
    for _pass in 0..2 {
        let half_scale = 0.5 * dt * c_r * cfg.gamma_precession;
        let half_theta: Vec<[f64; 3]> = omega_bar
            .iter()
            .map(|w| [half_scale * w[0], half_scale * w[1], half_scale * w[2]])
            .collect();
        let r_half: Vec<[f64; 3]> = half_theta
            .iter()
            .zip(r0_snap.iter())
            .map(|(&th, &ri)| rodrigues_rotate(th, ri))
            .collect();

        let apply_k = |v: &[[f64; 3]]| -> Vec<[f64; 3]> {
            let mut out: Vec<[f64; 3]> = match cfg.field_mode {
                SymplecticFieldMode::Vorticity => {
                    let cross: Vec<[f64; 3]> = omega_bar
                        .iter()
                        .zip(v)
                        .map(|(&wb, &vi)| {
                            let x = cross3(wb, vi);
                            [
                                cfg.gamma_helical * x[0],
                                cfg.gamma_helical * x[1],
                                cfg.gamma_helical * x[2],
                            ]
                        })
                        .collect();
                    curl_graph(&cross, edges)
                }
                SymplecticFieldMode::Velocity => curl_graph(v, edges)
                    .into_iter()
                    .zip(omega_bar.iter().zip(v))
                    .map(|(c, (&wb, &vi))| {
                        let x = cross3(wb, vi);
                        [
                            cfg.gamma_curl * c[0] + cfg.gamma_helical * x[0],
                            cfg.gamma_curl * c[1] + cfg.gamma_helical * x[1],
                            cfg.gamma_curl * c[2] + cfg.gamma_helical * x[2],
                        ]
                    })
                    .collect(),
            };
            project_zero_mean(&mut out);
            out
        };
        let apply_kt = |w_in: &[[f64; 3]]| -> Vec<[f64; 3]> {
            let mut w = w_in.to_vec();
            project_zero_mean(&mut w);
            let cw = curl_graph(&w, edges);
            match cfg.field_mode {
                SymplecticFieldMode::Vorticity => omega_bar
                    .iter()
                    .zip(cw)
                    .map(|(&wb, cwi)| {
                        let x = cross3(wb, cwi);
                        [
                            -cfg.gamma_helical * x[0],
                            -cfg.gamma_helical * x[1],
                            -cfg.gamma_helical * x[2],
                        ]
                    })
                    .collect(),
                SymplecticFieldMode::Velocity => cw
                    .into_iter()
                    .zip(omega_bar.iter().zip(&w))
                    .map(|(c, (&wb, &wi))| {
                        let x = cross3(wb, wi);
                        [
                            cfg.gamma_curl * c[0] - cfg.gamma_helical * x[0],
                            cfg.gamma_curl * c[1] - cfg.gamma_helical * x[1],
                            cfg.gamma_curl * c[2] - cfg.gamma_helical * x[2],
                        ]
                    })
                    .collect(),
            }
        };

        let k_rhalf = apply_k(&r_half);
        let rhs: Vec<[f64; 3]> = u0_snap
            .iter()
            .zip(&k_rhalf)
            .map(|(u0, kr)| {
                [
                    u0[0] + 0.5 * dt * c_r * kr[0],
                    u0[1] + 0.5 * dt * c_r * kr[1],
                    u0[2] + 0.5 * dt * c_r * kr[2],
                ]
            })
            .collect();
        let coeff = 0.25 * dt * dt * c_r;
        let u_mid = cg_solve(
            |v| {
                let kk = apply_k(&apply_kt(v));
                v.iter()
                    .zip(kk)
                    .map(|(vi, ki)| {
                        [
                            vi[0] + coeff * ki[0],
                            vi[1] + coeff * ki[1],
                            vi[2] + coeff * ki[2],
                        ]
                    })
                    .collect()
            },
            &rhs,
            cfg.cg_max_iters,
            cfg.cg_tol,
        );
        let kt_umid = apply_kt(&u_mid);
        for i in 0..n {
            for a in 0..3 {
                u_rev[i][a] = 2.0 * u_mid[i][a] - u0_snap[i][a];
            }
            let r_mid2 = [
                r_half[i][0] - dt * kt_umid[i][0],
                r_half[i][1] - dt * kt_umid[i][1],
                r_half[i][2] - dt * kt_umid[i][2],
            ];
            r_rev_out[i] = rodrigues_rotate(half_theta[i], r_mid2);
        }
        let u_mid_est: Vec<[f64; 3]> = u0_snap
            .iter()
            .zip(&u_rev)
            .map(|(a, b)| {
                [
                    0.5 * (a[0] + b[0]),
                    0.5 * (a[1] + b[1]),
                    0.5 * (a[2] + b[2]),
                ]
            })
            .collect();
        omega_bar = eval_omega(&u_mid_est);
    }
    u.copy_from_slice(&u_rev);
    r_vort.copy_from_slice(&r_rev_out);
    let (ke_rev, er_rev) = (0.5 * sum_norm2(u), 0.5 * c_r * sum_norm2(r_vort));
    let rev_energy_drift = ((ke_rev + er_rev) - (ke0 + er0)).abs();
    let backscatter_transfer = ke_rev - ke0;

    // 2. Irreversible implicit-midpoint Laplacian cascade (u -> e_sgs)
    let nu_dt = cfg.eddy_viscosity.max(0.0) * dt;
    let mut dk_node = vec![0.0f64; n];
    if nu_dt > 0.0 {
        let half_nu_dt = 0.5 * nu_dt;
        let u_diss_mid = cg_solve(
            |v| {
                laplacian_graph(v, edges)
                    .into_iter()
                    .zip(v)
                    .map(|(lv, vi)| {
                        [
                            vi[0] + half_nu_dt * lv[0],
                            vi[1] + half_nu_dt * lv[1],
                            vi[2] + half_nu_dt * lv[2],
                        ]
                    })
                    .collect()
            },
            u,
            cfg.cg_max_iters,
            cfg.cg_tol,
        );
        for (ui, &um) in u.iter_mut().zip(&u_diss_mid) {
            for a in 0..3 {
                ui[a] = 2.0 * um[a] - ui[a];
            }
        }
        for &(p, q, _, h_e) in edges {
            let d = [
                u_diss_mid[p][0] - u_diss_mid[q][0],
                u_diss_mid[p][1] - u_diss_mid[q][1],
                u_diss_mid[p][2] - u_diss_mid[q][2],
            ];
            let edge_diss = 0.5 * nu_dt * dot3(d, d) / (h_e.max(1e-12) * h_e.max(1e-12));
            dk_node[p] += edge_diss;
            dk_node[q] += edge_diss;
        }
    }
    let casc_frac = cfg.cascade_fraction.clamp(0.0, 1.0);
    let bath_decay = (-cfg.bath_decay.max(0.0) * dt).exp();
    let e_mid: Vec<f64> = e_sgs
        .iter()
        .zip(&dk_node)
        .map(|(&e0, &dk)| (e0 * bath_decay + casc_frac * dk).max(0.0))
        .collect();

    // 3. OU friction + Deterministic-Seed Parseval FDT noise with exact quadratic energy clamp
    let a_ou = (-cfg.reservoir_damping.max(0.0) * c_r * dt).exp();
    let one_minus_a2 = (1.0 - a_ou * a_ou).max(0.0);
    let omega_sq: Vec<f64> = omega_bar.iter().map(|w| dot3(*w, *w)).collect();
    let omega_ref = (omega_sq.iter().sum::<f64>() / (n.max(1) as f64)).max(1e-6);
    let (t_scale, t_omega, t_floor) = (
        cfg.t_sgs_scale.max(0.0),
        cfg.t_omega_gain.max(0.0),
        cfg.t_sgs_floor.max(0.0),
    );
    let xi = parseval_noise(n, cfg.seed, *step_idx, cfg.use_parseval_zero_mean);
    let (mut clamped_count, mut er1) = (0usize, 0.0f64);
    for i in 0..n {
        let noneq_mod = 1.0 + t_omega * (omega_sq[i] / (omega_sq[i] + omega_ref));
        let t_sgs_i = (t_scale * (2.0 / 3.0) * e_mid[i] * noneq_mod + t_floor).max(0.0);
        let sigma_i = ((t_sgs_i / c_r) * one_minus_a2).max(0.0).sqrt();
        let eta = [sigma_i * xi[i][0], sigma_i * xi[i][1], sigma_i * xi[i][2]];
        let r_rev = r_vort[i];
        let r_trial = [
            a_ou * r_rev[0] + eta[0],
            a_ou * r_rev[1] + eta[1],
            a_ou * r_rev[2] + eta[2],
        ];
        let r_rev_sq = dot3(r_rev, r_rev);
        let e_r_before = 0.5 * c_r * r_rev_sq;
        let de_r_trial = 0.5 * c_r * dot3(r_trial, r_trial) - e_r_before;

        let s_eff = if de_r_trial > e_mid[i] {
            clamped_count += 1;
            let a_q = 0.5 * c_r * dot3(eta, eta);
            if a_q > 1e-30 {
                let b_q = c_r * a_ou * dot3(r_rev, eta);
                let c_q = (e_mid[i] + 0.5 * c_r * one_minus_a2 * r_rev_sq).max(0.0);
                ((-b_q + (b_q * b_q + 4.0 * a_q * c_q).max(0.0).sqrt()) / (2.0 * a_q))
                    .clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            1.0
        };
        let r_new = [
            a_ou * r_rev[0] + s_eff * eta[0],
            a_ou * r_rev[1] + s_eff * eta[1],
            a_ou * r_rev[2] + s_eff * eta[2],
        ];
        let e_r_after = 0.5 * c_r * dot3(r_new, r_new);
        r_vort[i] = r_new;
        e_sgs[i] = (e_mid[i] - (e_r_after - e_r_before)).max(0.0);
        er1 += e_r_after;
    }

    *step_idx = step_idx.wrapping_add(1);
    let ke1 = 0.5 * sum_norm2(u);
    let eb1: f64 = e_sgs.iter().sum();
    let e_tot1 = ke1 + er1 + eb1;
    let mut mom = [0.0f64; 3];
    for (un, u0) in u.iter().zip(&u_orig) {
        for a in 0..3 {
            mom[a] += un[a] - u0[a];
        }
    }
    SymplecticFluidStepReport {
        ke_before: ke0,
        ke_after: ke1,
        reservoir_e_before: er0,
        reservoir_e_after: er1,
        bath_e_before: eb0,
        bath_e_after: eb1,
        rev_energy_drift,
        backscatter_transfer,
        momentum_drift: dot3(mom, mom).sqrt(),
        passive: e_tot1.is_finite() && (e_tot1 - e_tot0) <= 1e-11 * e_tot0.abs().max(1.0),
        bath_nonneg: e_sgs.iter().all(|&v| v.is_finite() && v >= -1e-15),
        clamp_fraction: (clamped_count as f64) / (n.max(1) as f64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fluid::{FluidConfig, FluidEmitter, FluidGrid, TurbulenceModel};

    #[test]
    fn fluid_grid_symplectic_reservoir_sgs_wiring_is_passive_and_deterministic() {
        let sgs_cfg = SymplecticReservoirSgsConfig {
            gamma_helical: 0.30,
            gamma_curl: 0.20,
            gamma_precession: 0.15,
            reservoir_damping: 0.40,
            eddy_viscosity: 0.02,
            t_sgs_scale: 0.60,
            t_omega_gain: 0.50,
            seed: 42,
            ..SymplecticReservoirSgsConfig::default()
        };
        let cfg = FluidConfig {
            dims: [8, 8, 8],
            voxel_size: 0.125,
            origin: [0.0; 3],
            turbulence_model: Some(TurbulenceModel::SymplecticReservoirSgs(sgs_cfg)),
            pressure_iters: 12,
            use_mgpcg: true,
            ..FluidConfig::default()
        };
        let emitter = FluidEmitter {
            center: [0.5, 0.25, 0.5],
            radius: 0.22,
            density_rate: 3.0,
            temperature: 900.0,
            fuel_rate: 0.5,
            velocity: [0.8, 1.5, -0.6],
        };

        let mut grid_a = FluidGrid::new(cfg.clone()).expect("fluid grid A");
        let mut grid_b = FluidGrid::new(cfg).expect("fluid grid B");
        let mut excited_reservoir = false;
        for step in 0..24 {
            let stats_a = grid_a.step(std::slice::from_ref(&emitter), 0.02);
            let stats_b = grid_b.step(std::slice::from_ref(&emitter), 0.02);
            assert!(stats_a.max_speed.is_finite());
            assert_eq!(stats_a.max_speed, stats_b.max_speed);
            let st = grid_a
                .symplectic_sgs_state()
                .expect("symplectic reservoir state initialized");
            let rep = st.last_report().expect("symplectic step report recorded");
            assert!(
                rep.passive,
                "step {step} violated GENERIC passivity: {rep:?}"
            );
            assert!(rep.bath_nonneg, "step {step} negative bath energy: {rep:?}");
            assert!(
                rep.momentum_drift < 1e-11,
                "step {step} momentum drift too large: {}",
                rep.momentum_drift
            );
            assert!(
                rep.rev_energy_drift < 1e-11 * (rep.ke_before + rep.reservoir_e_before).max(1.0),
                "step {step} reversible drift too large: {}",
                rep.rev_energy_drift
            );
            if rep.reservoir_e_after > 1e-9 {
                excited_reservoir = true;
            }
        }
        assert!(
            excited_reservoir,
            "expected buoyant plume shear to excite vector reservoir r_vorticity"
        );
        let st_a = grid_a.symplectic_sgs_state().expect("state A");
        let st_b = grid_b.symplectic_sgs_state().expect("state B");
        assert_eq!(st_a.step_idx(), 24);
        assert_eq!(st_a.r_vorticity(), st_b.r_vorticity());
        assert_eq!(st_a.e_sgs(), st_b.e_sgs());
    }

    #[test]
    fn fluid_grid_closure_state_accessors_and_adaptive_stepping_work() {
        let cfg = FluidConfig {
            dims: [8, 8, 8],
            voxel_size: 0.125,
            origin: [0.0; 3],
            turbulence_model: Some(TurbulenceModel::SymplecticReservoirSgs(
                SymplecticReservoirSgsConfig {
                    seed: 7,
                    ..SymplecticReservoirSgsConfig::default()
                },
            )),
            pressure_iters: 10,
            ..FluidConfig::default()
        };
        let mut grid = FluidGrid::new(cfg).expect("valid fluid grid");
        assert!(grid.closure_state().is_none());

        let custom = SymplecticReservoirSgsState::new([8, 8, 8]);
        grid.set_closure_state(Some(Box::new(custom)));
        assert!(grid.closure_state().is_some());
        assert_eq!(grid.closure_state().unwrap().total_subgrid_energy(), 0.0);

        let emitter = FluidEmitter {
            center: [0.5, 0.25, 0.5],
            radius: 0.2,
            density_rate: 2.0,
            temperature: 800.0,
            fuel_rate: 0.4,
            velocity: [0.6, 1.2, -0.5],
        };
        let (stats, substeps) = grid.step_adaptive(&[emitter], 0.03, 0.8, 1.0, 4);
        assert!(substeps >= 1);
        assert!(stats.max_speed.is_finite());
        let st = grid
            .symplectic_sgs_state()
            .expect("symplectic state active");
        let rep = st.last_report().expect("last report present");
        assert!(rep.passive && rep.bath_nonneg);
        assert!(st.total_subgrid_energy() >= 0.0);
    }

    #[test]
    fn symplectic_reservoir_vorticity_mode_is_passive_momentum_and_dissipation_conserving() {
        let dims = [8, 8, 8];
        let [nx, ny, nz] = dims;
        let mut u = vec![0.0f32; (nx + 1) * ny * nz];
        let mut v = vec![0.0f32; nx * (ny + 1) * nz];
        let mut w = vec![0.0f32; nx * ny * (nz + 1)];
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let (y, z) = (j as f32 * 0.6, k as f32 * 0.5);
                    u[uidx(i, j, k, nx, ny)] = (y + z).sin() * 1.4;
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let (x, z) = (i as f32 * 0.5, k as f32 * 0.7);
                    v[vidx(i, j, k, nx, ny)] = (x - z).cos() * 1.2;
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (x, y) = (i as f32 * 0.3, j as f32 * 0.8);
                    w[widx(i, j, k, nx, ny)] = (x + y).sin() * 0.9;
                }
            }
        }
        let mac_ke = |u: &[f32], v: &[f32], w: &[f32]| -> f64 {
            let su: f64 = u.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let sv: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let sw: f64 = w.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            0.5 * (su + sv + sw)
        };
        let cfg = SymplecticReservoirSgsConfig {
            gamma_helical: 0.30,
            gamma_curl: 0.20,
            gamma_precession: 0.12,
            reservoir_damping: 0.35,
            eddy_viscosity: 0.03,
            cascade_fraction: 1.0,
            bath_decay: 0.0,
            t_sgs_scale: 0.50,
            field_mode: SymplecticFieldMode::Vorticity,
            seed: 99,
            ..SymplecticReservoirSgsConfig::default()
        };
        let mut st = SymplecticReservoirSgsState::new(dims);
        let nb = st.e_sgs().len().max(1);
        let cells_per_brick = ((nx * ny * nz) as f64) / (nb as f64);

        for step in 0..20 {
            let ke_fine_before = mac_ke(&u, &v, &w);
            let subgrid_before = f64::from(st.total_subgrid_energy()) * cells_per_brick;
            let rep = st.apply(cfg, dims, 0.125, 0.02, (&mut u, &mut v, &mut w));
            let ke_fine_after = mac_ke(&u, &v, &w);
            let subgrid_after = f64::from(st.total_subgrid_energy()) * cells_per_brick;

            assert!(
                rep.passive,
                "vorticity step {step} violated passivity: {rep:?}"
            );
            assert!(
                rep.bath_nonneg,
                "vorticity step {step} negative bath: {rep:?}"
            );
            assert!(
                rep.momentum_drift < 1e-11,
                "vorticity step {step} momentum drift {}",
                rep.momentum_drift
            );
            assert!(
                rep.rev_energy_drift < 1e-11 * (rep.ke_before + rep.reservoir_e_before).max(1.0),
                "vorticity step {step} reversible drift {}",
                rep.rev_energy_drift
            );
            // Total fine-grid KE + scaled subgrid energy must be strictly non-increasing (1x bound).
            let tot_before = ke_fine_before + subgrid_before;
            let tot_after = ke_fine_after + subgrid_after;
            assert!(
                tot_after <= tot_before + 1e-4 * tot_before.max(1.0),
                "vorticity step {step} exceeded 1x fine-grid passivity: before={tot_before} after={tot_after}"
            );
            // Coarse dissipation conservation: reservoir + bath captures dissipated kinetic energy.
            let coarse_tot0 = rep.ke_before + rep.reservoir_e_before + rep.bath_e_before;
            let coarse_tot1 = rep.ke_after + rep.reservoir_e_after + rep.bath_e_after;
            assert!(
                (coarse_tot1 - coarse_tot0) <= 1e-10 * coarse_tot0.max(1.0),
                "vorticity step {step} coarse energy grew: {coarse_tot0} -> {coarse_tot1}"
            );
        }
        assert!(
            st.total_subgrid_energy() > 0.0,
            "dissipated vorticity energy must populate subgrid bath/reservoir"
        );
    }
}
