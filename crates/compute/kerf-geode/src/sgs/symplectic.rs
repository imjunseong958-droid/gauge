//! Track 3C (`#891`): Stochastic GENERIC Symplectic Reservoir Subgrid-Scale (SGS) Closure.
//!
//! Exact Rust mirror of `geode/closure/symplectic_sgs.py` (`geode` PR `#34`):
//! - **Self-Adjoint 3D Curl** $C = C^\top$ on periodic grids and arbitrary undirected 3D brick graphs.
//! - **Reversible 3D Helical Symplectic Coupling** $\nabla \times (\gamma (\bar{\omega} \times r))$
//!   integrated via 3-stage Strang–Cayley splitting (exact $SO(3)$ Rodrigues half-steps + implicit
//!   symplectic midpoint Schur-CG) conserving Hamiltonian energy and Casimir invariants to machine
//!   precision (`< 1e-12` in `f64`).
//! - **Irreversible Cascade + Deterministic-Seed Stratonovich / Parseval FDT Noise**
//!   ($\Sigma \Sigma^\top = 2 T_{\text{sgs}} M_{\text{res}}$) with exact per-node closed-form
//!   quadratic energy-budget clamp guaranteeing $e_{\text{sgs}, i} \ge 0$ and
//!   $E_{\text{tot}}^{n+1} \le E_{\text{tot}}^n$ identically (zero passivity violations).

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

/// Configuration for Track 3C (`#891`) Stochastic GENERIC Symplectic Reservoir SGS closure.
///
/// Field names and defaults match `geode.spec.SymplecticReservoirSgsConfig` verbatim.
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

/// State `(u, r_vorticity, e_sgs, step_idx)` for the Stochastic GENERIC Symplectic Reservoir SGS,
/// mirroring `geode.closure.SymplecticReservoirState`.
#[derive(Clone, Debug)]
pub struct SymplecticReservoirState {
    pub u: Vec<[f64; 3]>,
    pub r_vorticity: Vec<[f64; 3]>,
    pub e_sgs: Vec<f64>,
    pub step_idx: u64,
}

impl SymplecticReservoirState {
    pub fn new(u: Vec<[f64; 3]>, r_vorticity: Vec<[f64; 3]>, e_sgs: Vec<f64>) -> Self {
        Self {
            u,
            r_vorticity,
            e_sgs,
            step_idx: 0,
        }
    }

    /// Exact total GENERIC Hamiltonian $\frac{1}{2}\|u\|^2 + \frac{1}{2} c_r \|r_\omega\|^2 + \sum e_{\text{sgs}}$.
    pub fn total_energy(&self, cfg: &SymplecticReservoirSgsConfig) -> f64 {
        let c_r = cfg.reservoir_stiffness.max(1e-6);
        let ke = 0.5 * sum_norm2(&self.u);
        let er = 0.5 * c_r * sum_norm2(&self.r_vorticity);
        let eb: f64 = self.e_sgs.iter().sum();
        ke + er + eb
    }
}

/// Per-step energy, Casimir, passivity, and backscatter telemetry for Track 3C (`#891`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SymplecticStepDiagnostics {
    pub e_tot_before: f64,
    pub e_tot_after: f64,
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

/// Spatial domain for discrete 3D curl and Laplacian operators.
#[derive(Clone, Copy, Debug)]
pub enum SymplecticDomain<'a> {
    PeriodicGrid {
        dims: [usize; 3],
        h: f64,
    },
    Graph {
        edges: &'a [(u32, u32, [f32; 3], f32)],
    },
}

#[inline]
fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn scale3(s: f64, v: [f64; 3]) -> [f64; 3] {
    [s * v[0], s * v[1], s * v[2]]
}

#[inline]
fn axpy3(a: [f64; 3], s: f64, b: [f64; 3]) -> [f64; 3] {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}

#[inline]
fn sum_norm2(xs: &[[f64; 3]]) -> f64 {
    xs.iter().map(|v| dot3_f64(*v, *v)).sum()
}

#[inline]
fn grid_idx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    (k * ny + j) * nx + i
}

#[inline]
fn periodic_nbrs(i: usize, j: usize, k: usize, dims: [usize; 3]) -> [usize; 6] {
    let [nx, ny, nz] = dims;
    [
        grid_idx((i + 1) % nx, j, k, nx, ny),
        grid_idx((i + nx - 1) % nx, j, k, nx, ny),
        grid_idx(i, (j + 1) % ny, k, nx, ny),
        grid_idx(i, (j + ny - 1) % ny, k, nx, ny),
        grid_idx(i, j, (k + 1) % nz, nx, ny),
        grid_idx(i, j, (k + nz - 1) % nz, nx, ny),
    ]
}

#[inline]
fn rodrigues_rotate_f64(theta: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    let t2 = dot3_f64(theta, theta);
    let (c1, c2) = if t2 < 1e-10 {
        (
            1.0 - t2 / 6.0 + (t2 * t2) / 120.0,
            0.5 - t2 / 24.0 + (t2 * t2) / 720.0,
        )
    } else {
        let t = t2.sqrt();
        (t.sin() / t, (1.0 - t.cos()) / t2)
    };
    let txv = cross3_f64(theta, v);
    let txtxv = cross3_f64(theta, txv);
    [
        v[0] + c1 * txv[0] + c2 * txtxv[0],
        v[1] + c1 * txv[1] + c2 * txtxv[1],
        v[2] + c1 * txv[2] + c2 * txtxv[2],
    ]
}

#[inline]
fn project_zero_mean_in_place(v: &mut [[f64; 3]]) {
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

/// Build undirected periodic 3D grid edges `(src, dst, dir_unit, rest_len)` matching `kerf-geode`
/// brick-graph format with canonical `(k * ny + j) * nx + i` indexing.
pub fn build_periodic_grid_edges(dims: [usize; 3], h: f32) -> Vec<(u32, u32, [f32; 3], f32)> {
    let [nx, ny, nz] = dims;
    let mut edges = Vec::with_capacity(nx * ny * nz * 3);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = grid_idx(i, j, k, nx, ny) as u32;
                edges.push((
                    p,
                    grid_idx((i + 1) % nx, j, k, nx, ny) as u32,
                    [1.0, 0.0, 0.0],
                    h,
                ));
                edges.push((
                    p,
                    grid_idx(i, (j + 1) % ny, k, nx, ny) as u32,
                    [0.0, 1.0, 0.0],
                    h,
                ));
                edges.push((
                    p,
                    grid_idx(i, j, (k + 1) % nz, nx, ny) as u32,
                    [0.0, 0.0, 1.0],
                    h,
                ));
            }
        }
    }
    edges
}

/// Strictly self-adjoint (`C^T == C`) centered 2nd-order 3D curl on a periodic grid.
pub fn discrete_curl_3d_grid(field: &[[f64; 3]], dims: [usize; 3], h: f64) -> Vec<[f64; 3]> {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut out = vec![[0.0f64; 3]; n];
    if n == 0 || field.len() < n || !(h.is_finite() && h > 0.0) {
        return out;
    }
    let inv_2h = 0.5 / h;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let [xp, xm, yp, ym, zp, zm] = periodic_nbrs(i, j, k, dims);
                out[grid_idx(i, j, k, nx, ny)] = [
                    ((field[yp][2] - field[ym][2]) - (field[zp][1] - field[zm][1])) * inv_2h,
                    ((field[zp][0] - field[zm][0]) - (field[xp][2] - field[xm][2])) * inv_2h,
                    ((field[xp][1] - field[xm][1]) - (field[yp][0] - field[ym][0])) * inv_2h,
                ];
            }
        }
    }
    out
}

/// Strictly self-adjoint (`C^T == C`) discrete 3D curl on an arbitrary undirected 3D brick graph:
/// `(C a)_p += (1 / (2 h_e)) (d_e x a_q)`, `(C a)_q -= (1 / (2 h_e)) (d_e x a_p)`.
pub fn discrete_curl_3d_graph(
    field: &[[f64; 3]],
    edges: &[(u32, u32, [f32; 3], f32)],
) -> Vec<[f64; 3]> {
    let n = field.len();
    let mut out = vec![[0.0f64; 3]; n];
    for &(src, dst, dir, rest_len) in edges {
        let (p, q) = (src as usize, dst as usize);
        if p >= n || q >= n || p == q {
            continue;
        }
        let inv_2h = 0.5 / f64::from(rest_len).max(1e-12);
        let d_hat = [f64::from(dir[0]), f64::from(dir[1]), f64::from(dir[2])];
        let fp = cross3_f64(d_hat, field[q]);
        let fq = cross3_f64(d_hat, field[p]);
        for a in 0..3 {
            out[p][a] += inv_2h * fp[a];
            out[q][a] -= inv_2h * fq[a];
        }
    }
    out
}

/// Centered 2nd-order 3D divergence on a periodic grid (exact `div(curl(a)) == 0`).
pub fn discrete_divergence_3d_grid(field: &[[f64; 3]], dims: [usize; 3], h: f64) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut out = vec![0.0f64; n];
    if n == 0 || field.len() < n || !(h.is_finite() && h > 0.0) {
        return out;
    }
    let inv_2h = 0.5 / h;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let [xp, xm, yp, ym, zp, zm] = periodic_nbrs(i, j, k, dims);
                out[grid_idx(i, j, k, nx, ny)] = ((field[xp][0] - field[xm][0])
                    + (field[yp][1] - field[ym][1])
                    + (field[zp][2] - field[zm][2]))
                    * inv_2h;
            }
        }
    }
    out
}

fn apply_curl(field: &[[f64; 3]], domain: SymplecticDomain<'_>) -> Vec<[f64; 3]> {
    match domain {
        SymplecticDomain::PeriodicGrid { dims, h } => discrete_curl_3d_grid(field, dims, h),
        SymplecticDomain::Graph { edges } => discrete_curl_3d_graph(field, edges),
    }
}

fn apply_laplacian(field: &[[f64; 3]], domain: SymplecticDomain<'_>) -> Vec<[f64; 3]> {
    let n = field.len();
    let mut out = vec![[0.0f64; 3]; n];
    match domain {
        SymplecticDomain::PeriodicGrid { dims, h } => {
            let [nx, ny, nz] = dims;
            if nx * ny * nz != n || !(h.is_finite() && h > 0.0) {
                return out;
            }
            let inv_h2 = 1.0 / (h * h);
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let id = grid_idx(i, j, k, nx, ny);
                        let nbrs = periodic_nbrs(i, j, k, dims);
                        for a in 0..3 {
                            let s: f64 = nbrs.iter().map(|&nb| field[nb][a]).sum();
                            out[id][a] = (6.0 * field[id][a] - s) * inv_h2;
                        }
                    }
                }
            }
        }
        SymplecticDomain::Graph { edges } => {
            for &(src, dst, _, rest_len) in edges {
                let (p, q) = (src as usize, dst as usize);
                if p >= n || q >= n || p == q {
                    continue;
                }
                let h_e = f64::from(rest_len).max(1e-12);
                let w = 1.0 / (h_e * h_e);
                for a in 0..3 {
                    let diff = (field[p][a] - field[q][a]) * w;
                    out[p][a] += diff;
                    out[q][a] -= diff;
                }
            }
        }
    }
    out
}

fn per_node_laplacian_dissipation(
    u_mid: &[[f64; 3]],
    nu_dt: f64,
    domain: SymplecticDomain<'_>,
) -> Vec<f64> {
    let n = u_mid.len();
    let mut out = vec![0.0f64; n];
    if nu_dt <= 0.0 || n == 0 {
        return out;
    }
    match domain {
        SymplecticDomain::PeriodicGrid { dims, h } => {
            let [nx, ny, nz] = dims;
            if nx * ny * nz != n || !(h.is_finite() && h > 0.0) {
                return out;
            }
            let scale = 0.5 * nu_dt / (h * h);
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let id = grid_idx(i, j, k, nx, ny);
                        let c = u_mid[id];
                        let acc: f64 = periodic_nbrs(i, j, k, dims)
                            .iter()
                            .map(|&nb| {
                                let d = [
                                    c[0] - u_mid[nb][0],
                                    c[1] - u_mid[nb][1],
                                    c[2] - u_mid[nb][2],
                                ];
                                dot3_f64(d, d)
                            })
                            .sum();
                        out[id] = (scale * acc).max(0.0);
                    }
                }
            }
        }
        SymplecticDomain::Graph { edges } => {
            for &(src, dst, _, rest_len) in edges {
                let (p, q) = (src as usize, dst as usize);
                if p >= n || q >= n || p == q {
                    continue;
                }
                let h_e = f64::from(rest_len).max(1e-12);
                let d = [
                    u_mid[p][0] - u_mid[q][0],
                    u_mid[p][1] - u_mid[q][1],
                    u_mid[p][2] - u_mid[q][2],
                ];
                let edge_diss = 0.5 * nu_dt * dot3_f64(d, d) / (h_e * h_e);
                out[p] += edge_diss;
                out[q] += edge_diss;
            }
        }
    }
    out
}

fn cg_solve_vec3<F>(matvec: F, rhs: &[[f64; 3]], max_iters: usize, tol: f64) -> Vec<[f64; 3]>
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
        let pap: f64 = p.iter().zip(&ap).map(|(pi, api)| dot3_f64(*pi, *api)).sum();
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
            rr_new += dot3_f64(r[i], r[i]);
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

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn uniform_open01(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
}

/// Deterministic `(n_nodes, 3)` Gaussian FDT noise with optional zero-mean Parseval rescaling.
pub fn deterministic_parseval_noise(
    n_nodes: usize,
    seed: u64,
    step_idx: u64,
    zero_mean_parseval: bool,
) -> Vec<[f64; 3]> {
    let mut rng = seed
        .wrapping_mul(1_000_003)
        .wrapping_add(step_idx.wrapping_mul(2_654_435_761))
        ^ 0xA076_1D64_78BD_642F;
    let total = n_nodes * 3;
    let mut flat = Vec::with_capacity(total + 1);
    while flat.len() < total {
        let r = (-2.0 * uniform_open01(&mut rng).ln()).sqrt();
        let (s, c) = (std::f64::consts::TAU * uniform_open01(&mut rng)).sin_cos();
        flat.push(r * c);
        flat.push(r * s);
    }
    let mut xi: Vec<[f64; 3]> = (0..n_nodes)
        .map(|i| [flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2]])
        .collect();
    if zero_mean_parseval && n_nodes > 1 {
        project_zero_mean_in_place(&mut xi);
        let scale = ((n_nodes as f64) / ((n_nodes - 1) as f64)).sqrt();
        for x in &mut xi {
            for val in x.iter_mut() {
                *val *= scale;
            }
        }
    }
    xi
}

fn apply_helical_k(
    v: &[[f64; 3]],
    omega_bar: &[[f64; 3]],
    cfg: &SymplecticReservoirSgsConfig,
    domain: SymplecticDomain<'_>,
    conserve_momentum: bool,
) -> Vec<[f64; 3]> {
    let mut out = match cfg.field_mode {
        SymplecticFieldMode::Vorticity => {
            let cross: Vec<[f64; 3]> = omega_bar
                .iter()
                .zip(v)
                .map(|(&w, &vi)| scale3(cfg.gamma_helical, cross3_f64(w, vi)))
                .collect();
            apply_curl(&cross, domain)
        }
        SymplecticFieldMode::Velocity => apply_curl(v, domain)
            .into_iter()
            .zip(omega_bar.iter().zip(v))
            .map(|(c, (&w, &vi))| {
                axpy3(
                    scale3(cfg.gamma_curl, c),
                    cfg.gamma_helical,
                    cross3_f64(w, vi),
                )
            })
            .collect(),
    };
    if conserve_momentum {
        project_zero_mean_in_place(&mut out);
    }
    out
}

fn apply_helical_kt(
    w_in: &[[f64; 3]],
    omega_bar: &[[f64; 3]],
    cfg: &SymplecticReservoirSgsConfig,
    domain: SymplecticDomain<'_>,
    conserve_momentum: bool,
) -> Vec<[f64; 3]> {
    let mut projected;
    let w = if conserve_momentum {
        projected = w_in.to_vec();
        project_zero_mean_in_place(&mut projected);
        projected.as_slice()
    } else {
        w_in
    };
    let cw = apply_curl(w, domain);
    match cfg.field_mode {
        SymplecticFieldMode::Vorticity => omega_bar
            .iter()
            .zip(cw)
            .map(|(&wb, cwi)| scale3(-cfg.gamma_helical, cross3_f64(wb, cwi)))
            .collect(),
        SymplecticFieldMode::Velocity => cw
            .into_iter()
            .zip(omega_bar.iter().zip(w))
            .map(|(c, (&wb, &wi))| {
                axpy3(
                    scale3(cfg.gamma_curl, c),
                    -cfg.gamma_helical,
                    cross3_f64(wb, wi),
                )
            })
            .collect(),
    }
}

fn step_reversible_core(
    u: &mut [[f64; 3]],
    r_vorticity: &mut [[f64; 3]],
    omega_bar: &[[f64; 3]],
    dt: f64,
    cfg: &SymplecticReservoirSgsConfig,
    domain: SymplecticDomain<'_>,
    conserve_momentum: bool,
) {
    let n = u.len();
    if n == 0 || r_vorticity.len() != n || !(dt.is_finite() && dt > 0.0) {
        return;
    }
    let c_r = cfg.reservoir_stiffness.max(1e-6);
    let half_scale = 0.5 * dt * c_r * cfg.gamma_precession;
    let half_theta: Vec<[f64; 3]> = omega_bar.iter().map(|&w| scale3(half_scale, w)).collect();
    let r_half: Vec<[f64; 3]> = half_theta
        .iter()
        .zip(r_vorticity.iter())
        .map(|(&th, &ri)| rodrigues_rotate_f64(th, ri))
        .collect();

    let k_rhalf = apply_helical_k(&r_half, omega_bar, cfg, domain, conserve_momentum);
    let rhs: Vec<[f64; 3]> = u
        .iter()
        .zip(&k_rhalf)
        .map(|(&u0, &kr)| axpy3(u0, 0.5 * dt * c_r, kr))
        .collect();
    let coeff = 0.25 * dt * dt * c_r;
    let u_mid = cg_solve_vec3(
        |v| {
            let kt_v = apply_helical_kt(v, omega_bar, cfg, domain, conserve_momentum);
            let kk_v = apply_helical_k(&kt_v, omega_bar, cfg, domain, conserve_momentum);
            v.iter()
                .zip(kk_v)
                .map(|(&vi, kk)| axpy3(vi, coeff, kk))
                .collect()
        },
        &rhs,
        cfg.cg_max_iters,
        cfg.cg_tol,
    );
    let kt_umid = apply_helical_kt(&u_mid, omega_bar, cfg, domain, conserve_momentum);
    for i in 0..n {
        u[i] = axpy3(scale3(2.0, u_mid[i]), -1.0, u[i]);
        let r_mid2 = axpy3(r_half[i], -dt, kt_umid[i]);
        r_vorticity[i] = rodrigues_rotate_f64(half_theta[i], r_mid2);
    }
}

/// Pure reversible 3D helical symplectic Strang–Cayley step on a periodic 3D grid or brick graph.
///
/// Conserves $E_{\text{tot}} = \frac{1}{2}\|u\|^2 + \frac{1}{2} c_r \|r_\omega\|^2 + \sum e_{\text{sgs}}$
/// (and vorticity Casimirs $\sum_i \omega_i$, $\nabla_h \cdot \omega = 0$ in `Vorticity` mode)
/// to machine precision (`< 1e-12`).
pub fn step_symplectic_reversible(
    u: &mut [[f64; 3]],
    r_vorticity: &mut [[f64; 3]],
    dt: f64,
    cfg: &SymplecticReservoirSgsConfig,
    domain: SymplecticDomain<'_>,
) {
    let omega_bar = match cfg.field_mode {
        SymplecticFieldMode::Vorticity => u.to_vec(),
        SymplecticFieldMode::Velocity => apply_curl(u, domain),
    };
    step_reversible_core(u, r_vorticity, &omega_bar, dt, cfg, domain, false);
}

fn apply_viscous_cascade(
    u: &mut [[f64; 3]],
    dt: f64,
    cfg: &SymplecticReservoirSgsConfig,
    domain: SymplecticDomain<'_>,
) -> Vec<f64> {
    let nu_dt = cfg.eddy_viscosity.max(0.0) * dt;
    if nu_dt <= 0.0 {
        return vec![0.0; u.len()];
    }
    let half_nu_dt = 0.5 * nu_dt;
    let u_mid = cg_solve_vec3(
        |v| {
            apply_laplacian(v, domain)
                .into_iter()
                .zip(v)
                .map(|(lvi, &vi)| axpy3(vi, half_nu_dt, lvi))
                .collect()
        },
        u,
        cfg.cg_max_iters,
        cfg.cg_tol,
    );
    for (ui, &um) in u.iter_mut().zip(&u_mid) {
        *ui = axpy3(scale3(2.0, um), -1.0, *ui);
    }
    per_node_laplacian_dissipation(&u_mid, nu_dt, domain)
}

/// Full Stochastic GENERIC step (`#891`): reversible helical Strang–Cayley + viscous cascade +
/// deterministic-seed Stratonovich / Parseval FDT noise with exact quadratic energy-budget clamp.
///
/// Guarantees $e_{\text{sgs}, i}^{n+1} \ge 0$ and $E_{\text{tot}}^{n+1} \le E_{\text{tot}}^n$ at
/// every step (zero passivity violations).
pub fn step_symplectic_generic(
    state: &mut SymplecticReservoirState,
    dt: f64,
    cfg: &SymplecticReservoirSgsConfig,
    domain: SymplecticDomain<'_>,
    conserve_momentum: bool,
) -> SymplecticStepDiagnostics {
    let n = state.u.len();
    if n == 0
        || state.r_vorticity.len() != n
        || state.e_sgs.len() != n
        || !(dt.is_finite() && dt > 0.0)
    {
        return SymplecticStepDiagnostics {
            passive: true,
            bath_nonneg: true,
            ..SymplecticStepDiagnostics::default()
        };
    }
    let c_r = cfg.reservoir_stiffness.max(1e-6);
    for e in &mut state.e_sgs {
        if *e < 0.0 || !e.is_finite() {
            *e = 0.0;
        }
    }
    let u_orig = state.u.clone();
    let (ke0, er0) = (
        0.5 * sum_norm2(&state.u),
        0.5 * c_r * sum_norm2(&state.r_vorticity),
    );
    let eb0: f64 = state.e_sgs.iter().sum();
    let e_tot0 = ke0 + er0 + eb0;

    let omega_bar = match cfg.field_mode {
        SymplecticFieldMode::Vorticity => state.u.clone(),
        SymplecticFieldMode::Velocity => apply_curl(&state.u, domain),
    };
    step_reversible_core(
        &mut state.u,
        &mut state.r_vorticity,
        &omega_bar,
        dt,
        cfg,
        domain,
        conserve_momentum,
    );
    let (ke_rev, er_rev) = (
        0.5 * sum_norm2(&state.u),
        0.5 * c_r * sum_norm2(&state.r_vorticity),
    );
    let rev_energy_drift = ((ke_rev + er_rev) - (ke0 + er0)).abs();
    let backscatter_transfer = ke_rev - ke0;

    let dk_node = apply_viscous_cascade(&mut state.u, dt, cfg, domain);
    let casc_frac = cfg.cascade_fraction.clamp(0.0, 1.0);
    let bath_decay = (-cfg.bath_decay.max(0.0) * dt).exp();
    let e_mid: Vec<f64> = state
        .e_sgs
        .iter()
        .zip(&dk_node)
        .map(|(&e0, &dk)| (e0 * bath_decay + casc_frac * dk).max(0.0))
        .collect();

    let a_ou = (-cfg.reservoir_damping.max(0.0) * c_r * dt).exp();
    let one_minus_a2 = (1.0 - a_ou * a_ou).max(0.0);
    let omega_sq: Vec<f64> = omega_bar.iter().map(|w| dot3_f64(*w, *w)).collect();
    let omega_ref = (omega_sq.iter().sum::<f64>() / (n as f64)).max(1e-6);
    let (t_scale, t_omega, t_floor) = (
        cfg.t_sgs_scale.max(0.0),
        cfg.t_omega_gain.max(0.0),
        cfg.t_sgs_floor.max(0.0),
    );
    let xi = deterministic_parseval_noise(n, cfg.seed, state.step_idx, cfg.use_parseval_zero_mean);
    let (mut clamped_count, mut er1) = (0usize, 0.0f64);
    for i in 0..n {
        let noneq_mod = 1.0 + t_omega * (omega_sq[i] / (omega_sq[i] + omega_ref));
        let t_sgs_i = (t_scale * (2.0 / 3.0) * e_mid[i] * noneq_mod + t_floor).max(0.0);
        let sigma_i = ((t_sgs_i / c_r) * one_minus_a2).max(0.0).sqrt();
        let eta = scale3(sigma_i, xi[i]);
        let r_rev = state.r_vorticity[i];
        let r_trial = axpy3(scale3(a_ou, r_rev), 1.0, eta);
        let r_rev_sq = dot3_f64(r_rev, r_rev);
        let e_r_before = 0.5 * c_r * r_rev_sq;
        let de_r_trial = 0.5 * c_r * dot3_f64(r_trial, r_trial) - e_r_before;

        let s_eff = if de_r_trial > e_mid[i] {
            clamped_count += 1;
            let a_q = 0.5 * c_r * dot3_f64(eta, eta);
            if a_q > 1e-30 {
                let b_q = c_r * a_ou * dot3_f64(r_rev, eta);
                let c_q = (e_mid[i] + 0.5 * c_r * one_minus_a2 * r_rev_sq).max(0.0);
                ((-b_q + (b_q * b_q + 4.0 * a_q * c_q).max(0.0).sqrt()) / (2.0 * a_q))
                    .clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            1.0
        };

        let r_new = axpy3(scale3(a_ou, r_rev), s_eff, eta);
        let e_r_after = 0.5 * c_r * dot3_f64(r_new, r_new);
        state.r_vorticity[i] = r_new;
        state.e_sgs[i] = (e_mid[i] - (e_r_after - e_r_before)).max(0.0);
        er1 += e_r_after;
    }

    state.step_idx = state.step_idx.wrapping_add(1);
    let ke1 = 0.5 * sum_norm2(&state.u);
    let eb1: f64 = state.e_sgs.iter().sum();
    let e_tot1 = ke1 + er1 + eb1;
    let mut mom = [0.0f64; 3];
    for (u_now, u0) in state.u.iter().zip(&u_orig) {
        for a in 0..3 {
            mom[a] += u_now[a] - u0[a];
        }
    }
    SymplecticStepDiagnostics {
        e_tot_before: e_tot0,
        e_tot_after: e_tot1,
        ke_before: ke0,
        ke_after: ke1,
        reservoir_e_before: er0,
        reservoir_e_after: er1,
        bath_e_before: eb0,
        bath_e_after: eb1,
        rev_energy_drift,
        backscatter_transfer,
        momentum_drift: dot3_f64(mom, mom).sqrt(),
        passive: e_tot1.is_finite() && (e_tot1 - e_tot0) <= 1e-11 * e_tot0.abs().max(1.0),
        bath_nonneg: state.e_sgs.iter().all(|&v| v.is_finite() && v >= -1e-15),
        clamp_fraction: (clamped_count as f64) / (n as f64),
    }
}

/// Bridge applying one Stochastic GENERIC Symplectic Reservoir step onto `f32` brick arrays using
/// internal `f64` accumulation and momentum-conserving projection $P_0 K$.
pub(crate) fn step_symplectic_generic_graph_f32(
    u_bricks: &mut [[f32; 3]],
    r_vorticity: &mut [[f32; 3]],
    e_sgs: &mut [f64],
    edges: &[(u32, u32, [f32; 3], f32)],
    step_idx: &mut u64,
    dt: f64,
    cfg: &SymplecticReservoirSgsConfig,
) -> SymplecticStepDiagnostics {
    let mut state = SymplecticReservoirState {
        u: u_bricks
            .iter()
            .map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])])
            .collect(),
        r_vorticity: r_vorticity
            .iter()
            .map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])])
            .collect(),
        e_sgs: e_sgs.to_vec(),
        step_idx: *step_idx,
    };
    let diag =
        step_symplectic_generic(&mut state, dt, cfg, SymplecticDomain::Graph { edges }, true);
    for (dst, src) in u_bricks.iter_mut().zip(&state.u) {
        *dst = [src[0] as f32, src[1] as f32, src[2] as f32];
    }
    for (dst, src) in r_vorticity.iter_mut().zip(&state.r_vorticity) {
        *dst = [src[0] as f32, src[1] as f32, src[2] as f32];
    }
    e_sgs.copy_from_slice(&state.e_sgs);
    *step_idx = state.step_idx;
    diag
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sgs::{
        apply_metriplectic_from_raw, extract_sgs_edge_features, GeodeMetriplecticState,
        MetriplecticParams,
    };
    use kerf_sim::accel::{verify_metriplectic_closure_passivity, SubgridClosureState};

    fn step_scalar_sgs_baseline(
        u: &mut [[f64; 3]],
        e_sgs: &mut [f64],
        dt: f64,
        cfg: &SymplecticReservoirSgsConfig,
        domain: SymplecticDomain<'_>,
        backscatter_rate: f64,
    ) -> SymplecticStepDiagnostics {
        let ke0 = 0.5 * sum_norm2(u);
        let eb0: f64 = e_sgs.iter().map(|&v| v.max(0.0)).sum();
        let e_tot0 = ke0 + eb0;
        let dk_node = apply_viscous_cascade(u, dt, cfg, domain);
        let casc_frac = cfg.cascade_fraction.clamp(0.0, 1.0);
        let bath_decay = (-cfg.bath_decay.max(0.0) * dt).exp();
        let mut bs_sum = 0.0f64;
        for (ui, (ei, &dk)) in u.iter_mut().zip(e_sgs.iter_mut().zip(&dk_node)) {
            let e_mid = (ei.max(0.0) * bath_decay + casc_frac * dk).max(0.0);
            let u_norm2 = dot3_f64(*ui, *ui);
            let bs_e = (backscatter_rate.max(0.0) * dt * e_mid).min(0.5 * e_mid);
            if u_norm2 > 1e-18 && bs_e > 0.0 {
                let scale = (1.0 + 2.0 * bs_e / u_norm2).sqrt();
                for val in ui.iter_mut() {
                    *val *= scale;
                }
                let dk_bs = (0.5 * dot3_f64(*ui, *ui) - 0.5 * u_norm2).max(0.0);
                *ei = (e_mid - dk_bs).max(0.0);
                bs_sum += dk_bs;
            } else {
                *ei = e_mid;
            }
        }
        let ke1 = 0.5 * sum_norm2(u);
        let eb1: f64 = e_sgs.iter().sum();
        let e_tot1 = ke1 + eb1;
        SymplecticStepDiagnostics {
            e_tot_before: e_tot0,
            e_tot_after: e_tot1,
            ke_before: ke0,
            ke_after: ke1,
            bath_e_before: eb0,
            bath_e_after: eb1,
            backscatter_transfer: bs_sum,
            passive: e_tot1.is_finite() && (e_tot1 - e_tot0) <= 1e-11 * e_tot0.abs().max(1.0),
            bath_nonneg: e_sgs.iter().all(|&v| v.is_finite() && v >= -1e-15),
            ..SymplecticStepDiagnostics::default()
        }
    }

    fn dft_1d_ortho(inp: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let n = inp.len();
        let inv_sqrt_n = 1.0 / (n as f64).sqrt();
        (0..n)
            .map(|k| {
                let (mut re, mut im) = (0.0, 0.0);
                for (j, &(xr, xi)) in inp.iter().enumerate() {
                    let (s, c) = (-std::f64::consts::TAU * (k * j) as f64 / (n as f64)).sin_cos();
                    re += xr * c - xi * s;
                    im += xr * s + xi * c;
                }
                (re * inv_sqrt_n, im * inv_sqrt_n)
            })
            .collect()
    }

    fn isotropic_energy_spectrum_3d(field: &[[f64; 3]], dims: [usize; 3]) -> Vec<f64> {
        let [nx, ny, nz] = dims;
        let freq = |idx: usize, len: usize| -> f64 {
            if idx <= len / 2 {
                idx as f64
            } else {
                (idx as f64) - (len as f64)
            }
        };
        let mut shell_max = 0usize;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (kx, ky, kz) = (freq(i, nx), freq(j, ny), freq(k, nz));
                    shell_max =
                        shell_max.max((kx * kx + ky * ky + kz * kz).sqrt().round() as usize);
                }
            }
        }
        let mut spec = vec![0.0f64; shell_max + 1];
        for comp in 0..3 {
            let mut buf: Vec<(f64, f64)> = field.iter().map(|v| (v[comp], 0.0)).collect();
            for k in 0..nz {
                for j in 0..ny {
                    let tr = dft_1d_ortho(
                        &(0..nx)
                            .map(|i| buf[grid_idx(i, j, k, nx, ny)])
                            .collect::<Vec<_>>(),
                    );
                    for i in 0..nx {
                        buf[grid_idx(i, j, k, nx, ny)] = tr[i];
                    }
                }
            }
            for k in 0..nz {
                for i in 0..nx {
                    let tr = dft_1d_ortho(
                        &(0..ny)
                            .map(|j| buf[grid_idx(i, j, k, nx, ny)])
                            .collect::<Vec<_>>(),
                    );
                    for j in 0..ny {
                        buf[grid_idx(i, j, k, nx, ny)] = tr[j];
                    }
                }
            }
            for j in 0..ny {
                for i in 0..nx {
                    let tr = dft_1d_ortho(
                        &(0..nz)
                            .map(|k| buf[grid_idx(i, j, k, nx, ny)])
                            .collect::<Vec<_>>(),
                    );
                    for k in 0..nz {
                        buf[grid_idx(i, j, k, nx, ny)] = tr[k];
                    }
                }
            }
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let (kx, ky, kz) = (freq(i, nx), freq(j, ny), freq(k, nz));
                        let s = (kx * kx + ky * ky + kz * kz).sqrt().round() as usize;
                        let (re, im) = buf[grid_idx(i, j, k, nx, ny)];
                        spec[s] += 0.5 * (re * re + im * im);
                    }
                }
            }
        }
        spec
    }

    #[test]
    fn self_adjoint_curl_and_reversible_helical_conserves_energy_and_casimirs() {
        let dims = [6, 6, 6];
        let n = dims[0] * dims[1] * dims[2];
        let h = 1.0 / 6.0;
        let edges_grid = build_periodic_grid_edges(dims, h as f32);

        let a = deterministic_parseval_noise(n, 10, 0, false);
        let b = deterministic_parseval_noise(n, 11, 0, false);
        let ca_grid = discrete_curl_3d_grid(&a, dims, h);
        let ca_graph = discrete_curl_3d_graph(&a, &edges_grid);
        let cb_grid = discrete_curl_3d_grid(&b, dims, h);

        let max_parity_err = ca_grid
            .iter()
            .zip(&ca_graph)
            .flat_map(|(x, y)| (0..3).map(move |c| (x[c] - y[c]).abs()))
            .fold(0.0f64, f64::max);
        assert!(
            max_parity_err < 1e-6,
            "grid vs f32-edge curl err {max_parity_err}"
        );
        let adj_err = (ca_grid
            .iter()
            .zip(&b)
            .map(|(x, y)| dot3_f64(*x, *y))
            .sum::<f64>()
            - a.iter()
                .zip(&cb_grid)
                .map(|(x, y)| dot3_f64(*x, *y))
                .sum::<f64>())
        .abs();
        assert!(adj_err < 1e-12, "grid curl self-adjoint err {adj_err}");
        let max_div = discrete_divergence_3d_grid(&ca_grid, dims, h)
            .into_iter()
            .map(f64::abs)
            .fold(0.0f64, f64::max);
        assert!(max_div < 1e-12, "div(curl(a)) = {max_div}");

        // Irregular non-grid 3D brick graph self-adjointness
        let raw_pairs: [(u32, u32); 17] = [
            (0, 1),
            (0, 3),
            (1, 2),
            (2, 4),
            (3, 5),
            (4, 6),
            (5, 7),
            (6, 8),
            (7, 9),
            (8, 10),
            (9, 11),
            (10, 12),
            (11, 13),
            (12, 14),
            (2, 7),
            (5, 11),
            (8, 14),
        ];
        let dir_noise = deterministic_parseval_noise(raw_pairs.len(), 77, 0, false);
        let edges_irr: Vec<(u32, u32, [f32; 3], f32)> = raw_pairs
            .iter()
            .enumerate()
            .map(|(i, &(p, q))| {
                let d = dir_noise[i];
                let norm = dot3_f64(d, d).sqrt().max(1e-12);
                (
                    p,
                    q,
                    [
                        (d[0] / norm) as f32,
                        (d[1] / norm) as f32,
                        (d[2] / norm) as f32,
                    ],
                    0.25 + 0.05 * (i % 7) as f32,
                )
            })
            .collect();
        let ai = deterministic_parseval_noise(15, 21, 0, false);
        let bi = deterministic_parseval_noise(15, 22, 0, false);
        let (cai, cbi) = (
            discrete_curl_3d_graph(&ai, &edges_irr),
            discrete_curl_3d_graph(&bi, &edges_irr),
        );
        let irr_adj_err = (cai
            .iter()
            .zip(&bi)
            .map(|(x, y)| dot3_f64(*x, *y))
            .sum::<f64>()
            - ai.iter()
                .zip(&cbi)
                .map(|(x, y)| dot3_f64(*x, *y))
                .sum::<f64>())
        .abs();
        assert!(
            irr_adj_err < 1e-12,
            "irregular curl adjoint err {irr_adj_err}"
        );

        // 1. Vorticity mode: 50 reversible steps conserve Hamiltonian & vorticity Casimirs < 1e-12
        let cfg_vort = SymplecticReservoirSgsConfig {
            gamma_helical: 0.4,
            gamma_precession: 0.25,
            reservoir_stiffness: 1.3,
            reservoir_damping: 0.0,
            eddy_viscosity: 0.0,
            t_sgs_scale: 0.0,
            field_mode: SymplecticFieldMode::Vorticity,
            ..SymplecticReservoirSgsConfig::default()
        };
        let mut omega = ca_grid;
        let omega0_sum = omega.iter().fold([0.0; 3], |acc, v| {
            [acc[0] + v[0], acc[1] + v[1], acc[2] + v[2]]
        });
        let mut r: Vec<[f64; 3]> = deterministic_parseval_noise(n, 12, 0, false)
            .into_iter()
            .map(|v| [0.5 * v[0], 0.5 * v[1], 0.5 * v[2]])
            .collect();
        let e0 = 0.5 * sum_norm2(&omega) + 0.5 * cfg_vort.reservoir_stiffness * sum_norm2(&r);
        let dom_grid = SymplecticDomain::PeriodicGrid { dims, h };
        for _ in 0..50 {
            step_symplectic_reversible(&mut omega, &mut r, 0.05, &cfg_vort, dom_grid);
        }
        let e1 = 0.5 * sum_norm2(&omega) + 0.5 * cfg_vort.reservoir_stiffness * sum_norm2(&r);
        let rel_e_drift = (e1 - e0).abs() / e0.max(1.0);
        let omega1_sum = omega.iter().fold([0.0; 3], |acc, v| {
            [acc[0] + v[0], acc[1] + v[1], acc[2] + v[2]]
        });
        let casimir_drift = (0..3)
            .map(|c| (omega1_sum[c] - omega0_sum[c]).abs())
            .fold(0.0f64, f64::max);
        let div_drift = discrete_divergence_3d_grid(&omega, dims, h)
            .into_iter()
            .map(f64::abs)
            .fold(0.0f64, f64::max);
        assert!(
            rel_e_drift < 1e-12,
            "vorticity rel energy drift {rel_e_drift:e}"
        );
        assert!(
            casimir_drift < 1e-12,
            "vorticity sum Casimir drift {casimir_drift:e}"
        );
        assert!(
            div_drift < 1e-12,
            "vorticity div Casimir drift {div_drift:e}"
        );

        // 2. Velocity mode on irregular brick graph: 50 reversible steps conserve Hamiltonian < 1e-12
        let cfg_vel = SymplecticReservoirSgsConfig {
            gamma_helical: 0.35,
            gamma_curl: 0.25,
            gamma_precession: 0.20,
            reservoir_stiffness: 1.2,
            reservoir_damping: 0.0,
            eddy_viscosity: 0.0,
            t_sgs_scale: 0.0,
            field_mode: SymplecticFieldMode::Velocity,
            ..SymplecticReservoirSgsConfig::default()
        };
        let (mut u_irr, mut r_irr) = (
            ai,
            bi.into_iter()
                .map(|v| [0.5 * v[0], 0.5 * v[1], 0.5 * v[2]])
                .collect::<Vec<_>>(),
        );
        let ei0 = 0.5 * sum_norm2(&u_irr) + 0.5 * cfg_vel.reservoir_stiffness * sum_norm2(&r_irr);
        for _ in 0..50 {
            step_symplectic_reversible(
                &mut u_irr,
                &mut r_irr,
                0.05,
                &cfg_vel,
                SymplecticDomain::Graph { edges: &edges_irr },
            );
        }
        let ei1 = 0.5 * sum_norm2(&u_irr) + 0.5 * cfg_vel.reservoir_stiffness * sum_norm2(&r_irr);
        assert!((ei1 - ei0).abs() / ei0.max(1.0) < 1e-12);
    }

    #[test]
    fn parseval_fdt_16000_step_zero_passivity_violations_determinism_and_equipartition() {
        let xi1 = deterministic_parseval_noise(128, 17, 5, true);
        let xi2 = deterministic_parseval_noise(128, 17, 5, true);
        assert_eq!(xi1, xi2);
        let mean_max = (0..3)
            .map(|c| (xi1.iter().map(|v| v[c]).sum::<f64>() / 128.0).abs())
            .fold(0.0f64, f64::max);
        assert!(mean_max < 1e-14, "Parseval zero-mean drift {mean_max}");

        let (dims, n, h) = ([4, 4, 4], 64usize, 0.25);
        let dom = SymplecticDomain::PeriodicGrid { dims, h };
        let cfg = SymplecticReservoirSgsConfig {
            gamma_helical: 0.30,
            gamma_curl: 0.20,
            gamma_precession: 0.15,
            reservoir_stiffness: 1.0,
            reservoir_damping: 0.5,
            eddy_viscosity: 0.015,
            t_sgs_scale: 0.8,
            t_omega_gain: 0.6,
            field_mode: SymplecticFieldMode::Velocity,
            seed: 42,
            ..SymplecticReservoirSgsConfig::default()
        };
        let init = SymplecticReservoirState::new(
            deterministic_parseval_noise(n, 3, 0, false)
                .into_iter()
                .map(|v| [1.2 * v[0], 1.2 * v[1], 1.2 * v[2]])
                .collect(),
            deterministic_parseval_noise(n, 4, 0, false)
                .into_iter()
                .map(|v| [0.4 * v[0], 0.4 * v[1], 0.4 * v[2]])
                .collect(),
            vec![0.25f64; n],
        );
        let mut st_a = init.clone();
        let mut st_a20 = None;
        let (mut violations, mut max_de) = (0usize, f64::NEG_INFINITY);
        for s in 0..16_000usize {
            let d = step_symplectic_generic(&mut st_a, 0.02, &cfg, dom, false);
            max_de = max_de.max(d.e_tot_after - d.e_tot_before);
            if !d.passive || !d.bath_nonneg {
                violations += 1;
            }
            if s == 19 {
                st_a20 = Some(st_a.clone());
            }
        }
        assert_eq!(
            violations, 0,
            "expected 0 / 16000 passivity violations (max_dE={max_de:e})"
        );
        assert!(st_a.u.iter().flatten().all(|v| v.is_finite()));
        assert!(st_a.r_vorticity.iter().flatten().all(|v| v.is_finite()));
        assert!(st_a.e_sgs.iter().all(|&v| v.is_finite() && v >= 0.0));

        let mut st_b = init;
        for _ in 0..20 {
            let _ = step_symplectic_generic(&mut st_b, 0.02, &cfg, dom, false);
        }
        let st_a20 = st_a20.expect("captured step 20");
        assert_eq!(st_a20.u, st_b.u);
        assert_eq!(st_a20.r_vorticity, st_b.r_vorticity);

        // FDT equipartition check: Sigma Sigma^T = 2 T_sgs M_res => E[1/2 c_r ||r_i||^2] ~= 3/2 T_sgs
        let cfg_eq = SymplecticReservoirSgsConfig {
            gamma_helical: 0.0,
            gamma_curl: 0.0,
            gamma_precession: 0.0,
            reservoir_stiffness: 1.5,
            reservoir_damping: 1.0,
            eddy_viscosity: 0.0,
            t_sgs_scale: 0.0,
            t_sgs_floor: 0.20,
            seed: 9,
            ..SymplecticReservoirSgsConfig::default()
        };
        let mut st_eq =
            SymplecticReservoirState::new(vec![[0.0; 3]; n], vec![[0.0; 3]; n], vec![50.0; n]);
        let mut sum_er = 0.0f64;
        for s in 0..400usize {
            let d = step_symplectic_generic(&mut st_eq, 0.1, &cfg_eq, dom, false);
            assert!(d.passive && d.bath_nonneg);
            if s >= 100 {
                sum_er += d.reservoir_e_after / (n as f64);
            }
        }
        let target = 1.5 * 0.20;
        let rel_err = (sum_er / 300.0 - target).abs() / target;
        assert!(rel_err < 0.15, "FDT equipartition rel_err={rel_err:.3}");
    }

    #[test]
    fn symplectic_reservoir_recovers_dynamic_backscatter_and_high_k_spectrum_vs_scalar_sgs() {
        let (dims, n, h) = ([4, 4, 4], 64usize, 0.25);
        let dom = SymplecticDomain::PeriodicGrid { dims, h };
        let cfg = SymplecticReservoirSgsConfig {
            gamma_helical: 0.30,
            gamma_curl: 0.20,
            gamma_precession: 0.15,
            reservoir_stiffness: 1.0,
            reservoir_damping: 0.5,
            eddy_viscosity: 0.015,
            t_sgs_scale: 0.8,
            t_omega_gain: 0.6,
            field_mode: SymplecticFieldMode::Velocity,
            seed: 42,
            ..SymplecticReservoirSgsConfig::default()
        };
        let u0: Vec<[f64; 3]> = deterministic_parseval_noise(n, 5, 0, false)
            .into_iter()
            .map(|v| [1.2 * v[0], 1.2 * v[1], 1.2 * v[2]])
            .collect();
        let r0: Vec<[f64; 3]> = deterministic_parseval_noise(n, 6, 0, false)
            .into_iter()
            .map(|v| [0.4 * v[0], 0.4 * v[1], 0.4 * v[2]])
            .collect();
        let mut st_symp = SymplecticReservoirState::new(u0.clone(), r0, vec![0.25; n]);
        let (mut u_scal, mut e_scal) = (u0, vec![0.25; n]);
        let (mut bs_symp, mut bs_scal) = (Vec::with_capacity(300), Vec::with_capacity(300));

        for _ in 0..300 {
            let ds = step_symplectic_generic(&mut st_symp, 0.02, &cfg, dom, false);
            assert!(ds.passive && ds.bath_nonneg);
            bs_symp.push(ds.backscatter_transfer);

            let db = step_scalar_sgs_baseline(&mut u_scal, &mut e_scal, 0.02, &cfg, dom, 0.05);
            assert!(db.passive && db.bath_nonneg);
            bs_scal.push(db.backscatter_transfer);
        }

        let pos = bs_symp.iter().filter(|&&v| v > 0.0).count();
        let neg = bs_symp.iter().filter(|&&v| v < 0.0).count();
        assert!(
            pos > 10 && neg > 10,
            "expected bidirectional backscatter: pos={pos}, neg={neg}"
        );
        let std_of = |xs: &[f64]| -> f64 {
            let m = xs.iter().sum::<f64>() / (xs.len() as f64);
            (xs.iter().map(|&v| (v - m) * (v - m)).sum::<f64>() / (xs.len() as f64)).sqrt()
        };
        assert!(std_of(&bs_symp) >= 5.0 * std_of(&bs_scal));
        let hi_symp: f64 = isotropic_energy_spectrum_3d(&st_symp.u, dims)
            .into_iter()
            .skip(2)
            .sum();
        let hi_scal: f64 = isotropic_energy_spectrum_3d(&u_scal, dims)
            .into_iter()
            .skip(2)
            .sum();
        assert!(
            hi_symp >= 10.0 * hi_scal,
            "hi_symp={hi_symp:e}, hi_scal={hi_scal:e}"
        );
    }

    #[test]
    fn geode_metriplectic_state_and_apply_metriplectic_symplectic_mode_are_passive() {
        let default_st = GeodeMetriplecticState::new(8);
        assert!(default_st.r_vorticity.is_empty());
        assert!(!default_st.has_symplectic_reservoir());
        assert_eq!(default_st.total_subgrid_energy(), 0.0);

        let edges = build_periodic_grid_edges([2, 2, 2], 0.5);
        let cfg = SymplecticReservoirSgsConfig {
            seed: 123,
            ..SymplecticReservoirSgsConfig::default()
        };
        let mut st = GeodeMetriplecticState::with_symplectic_reservoir(8, cfg);
        st.e_sgs.fill(0.2);
        let mut u: Vec<[f32; 3]> = (0..8)
            .map(|i| {
                let t = i as f32 * 0.7;
                [t.sin(), (t * 1.3).cos(), (t * 0.5).sin()]
            })
            .collect();
        let prep = extract_sgs_edge_features(&u, &edges, &st.e_sgs, None, 0.02, 0.5);
        let raw = vec![0.1f32; edges.len() * crate::generated::GEODE_SGS_OUT_CHANNELS];
        let params = MetriplecticParams {
            dt: 0.02,
            use_metriplectic: true,
            rev_max_angle: 0.25,
        };
        let rep = apply_metriplectic_from_raw(&mut u, &edges, &prep, &raw, params, Some(&mut st));
        assert!(
            verify_metriplectic_closure_passivity(&rep, 1e-4, 1e-3),
            "Track 10 + Track 3C composite passivity failed: {rep:?}"
        );
        assert!(st.reservoir_energy() > 0.0);
        assert_eq!(st.symplectic_step, 1);

        st.reset();
        assert!(st.r_vorticity.iter().all(|v| *v == [0.0; 3]));
        assert_eq!(st.symplectic_step, 0);
    }
}
