//! Multiphase variable-density liquid/gas Eulerian level-set solver with Balanced-Force
//! Continuum Surface Force (CSF, Brackbill et al. 1992; Francois et al. 2006) surface tension,
//! $\rho^{-1}$-weighted SPD PCG pressure projection, and Sussman signed-distance reinitialization.
//!
//! Sign convention: $\phi < 0$ denotes the heavy liquid phase ($\rho_{\text{heavy}}$) and
//! $\phi > 0$ denotes the light gas phase ($\rho_{\text{light}}$).

use super::advect::{cidx, uidx, vidx, widx};
use super::brick_precond::MultiphaseBrickPreconditioner;

/// Configuration for two-phase variable-density liquid/gas simulation on [`super::FluidGrid`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiphaseConfig {
    /// Heavy phase density $\rho_{\text{heavy}}$ in $\text{kg/m}^3$ (default `1000.0`, water).
    pub rho_heavy: f32,
    /// Light phase density $\rho_{\text{light}}$ in $\text{kg/m}^3$ (default `1.2`, air).
    pub rho_light: f32,
    /// Surface tension coefficient $\sigma \ge 0$ in $\text{N/m}$ (default `0.072`, water/air).
    pub surface_tension_sigma: f32,
    /// Vertical gravitational acceleration $g_y$ in $\text{m/s}^2$ (default `-9.81`).
    pub gravity_y: f32,
    /// Half-width of the smoothed Heaviside interface in grid cells (default `1.5`).
    pub interface_width_cells: f32,
    /// Sussman reinitialization sub-iterations per step (default `4`).
    pub reinit_iters: usize,
    /// Max PCG iterations for variable-density pressure projection (default `120`).
    pub max_pcg_iters: usize,
}

impl Default for MultiphaseConfig {
    fn default() -> Self {
        Self {
            rho_heavy: 1000.0,
            rho_light: 1.2,
            surface_tension_sigma: 0.072,
            gravity_y: -9.81,
            interface_width_cells: 1.5,
            reinit_iters: 4,
            max_pcg_iters: 120,
        }
    }
}

/// Level-set, density, curvature, and scratch buffers for multiphase fluid stepping.
#[derive(Clone, Debug)]
pub struct MultiphaseState {
    pub cfg: MultiphaseConfig,
    /// Cell-centered signed distance ($\phi < 0$: heavy liquid, $\phi > 0$: light gas).
    pub phi: Vec<f32>,
    /// Cell-centered smoothed density $\rho(\phi)$.
    pub rho: Vec<f32>,
    /// Cell-centered outward mean curvature $\kappa = \nabla \cdot (\nabla\phi / \|\nabla\phi\|)$.
    pub kappa: Vec<f32>,
    phi_tmp: Vec<f32>,
}

impl MultiphaseState {
    pub fn new(
        dims: [usize; 3],
        voxel_size: f32,
        cfg: MultiphaseConfig,
        phi_init: Vec<f32>,
    ) -> Result<Self, String> {
        let cells = dims[0] * dims[1] * dims[2];
        if phi_init.len() != cells {
            return Err(format!(
                "multiphase phi len {} != grid cells {cells}",
                phi_init.len()
            ));
        }
        if !(cfg.rho_heavy.is_finite()
            && cfg.rho_heavy > 0.0
            && cfg.rho_light.is_finite()
            && cfg.rho_light > 0.0)
        {
            return Err("multiphase densities must be finite and > 0".to_owned());
        }
        let mut st = Self {
            cfg,
            phi: phi_init,
            rho: vec![cfg.rho_light; cells],
            kappa: vec![0.0; cells],
            phi_tmp: vec![0.0; cells],
        };
        st.update_density_and_curvature(dims, voxel_size);
        Ok(st)
    }

    /// Smoothed Heaviside $H_\varepsilon(\phi) \in [0, 1]$ (`0` in heavy phase, `1` in light phase).
    #[inline]
    pub fn heaviside(phi: f32, eps: f32) -> f32 {
        if phi <= -eps {
            0.0
        } else if phi >= eps {
            1.0
        } else {
            let x = phi / eps;
            0.5 * (1.0 + x + (std::f32::consts::PI * x).sin() / std::f32::consts::PI)
        }
    }

    /// Integrated volume of the heavy liquid phase ($\int (1 - H_\varepsilon(\phi))\, dV$).
    pub fn liquid_volume(&self, voxel_size: f32) -> f64 {
        let eps = (self.cfg.interface_width_cells.max(0.5) * voxel_size).max(1e-6);
        let h3 = f64::from(voxel_size).powi(3);
        let frac: f64 = self
            .phi
            .iter()
            .map(|&p| f64::from(1.0 - Self::heaviside(p, eps)))
            .sum();
        frac * h3
    }

    /// Recompute smoothed cell densities $\rho(\phi)$ and outward curvature $\kappa = \nabla\cdot\mathbf{n}$.
    pub fn update_density_and_curvature(&mut self, dims: [usize; 3], h: f32) {
        let [nx, ny, nz] = dims;
        let eps = (self.cfg.interface_width_cells.max(0.5) * h).max(1e-6);
        let rho_h = self.cfg.rho_heavy.max(1e-4);
        let rho_l = self.cfg.rho_light.max(1e-4);
        for (r, &p) in self.rho.iter_mut().zip(&self.phi) {
            let hv = Self::heaviside(p, eps);
            *r = rho_h * (1.0 - hv) + rho_l * hv;
        }

        let inv_2h = 0.5 / h.max(1e-6);
        let cells = nx * ny * nz;
        let mut nx_f = vec![0.0f32; cells];
        let mut ny_f = vec![0.0f32; cells];
        let mut nz_f = vec![0.0f32; cells];
        for k in 0..nz {
            let km = k.saturating_sub(1);
            let kp = (k + 1).min(nz - 1);
            for j in 0..ny {
                let jm = j.saturating_sub(1);
                let jp = (j + 1).min(ny - 1);
                for i in 0..nx {
                    let im = i.saturating_sub(1);
                    let ip = (i + 1).min(nx - 1);
                    let c = cidx(i, j, k, nx, ny);
                    let gx = (self.phi[cidx(ip, j, k, nx, ny)] - self.phi[cidx(im, j, k, nx, ny)])
                        * inv_2h;
                    let gy = (self.phi[cidx(i, jp, k, nx, ny)] - self.phi[cidx(i, jm, k, nx, ny)])
                        * inv_2h;
                    let gz = (self.phi[cidx(i, j, kp, nx, ny)] - self.phi[cidx(i, j, km, nx, ny)])
                        * inv_2h;
                    let norm = (gx * gx + gy * gy + gz * gz).sqrt();
                    if norm > 1e-6 {
                        nx_f[c] = gx / norm;
                        ny_f[c] = gy / norm;
                        nz_f[c] = gz / norm;
                    }
                }
            }
        }
        let k_cap = 2.0 / h.max(1e-6);
        for k in 0..nz {
            let km = k.saturating_sub(1);
            let kp = (k + 1).min(nz - 1);
            for j in 0..ny {
                let jm = j.saturating_sub(1);
                let jp = (j + 1).min(ny - 1);
                for i in 0..nx {
                    let im = i.saturating_sub(1);
                    let ip = (i + 1).min(nx - 1);
                    let c = cidx(i, j, k, nx, ny);
                    let dnx =
                        (nx_f[cidx(ip, j, k, nx, ny)] - nx_f[cidx(im, j, k, nx, ny)]) * inv_2h;
                    let dny =
                        (ny_f[cidx(i, jp, k, nx, ny)] - ny_f[cidx(i, jm, k, nx, ny)]) * inv_2h;
                    let dnz =
                        (nz_f[cidx(i, j, kp, nx, ny)] - nz_f[cidx(i, j, km, nx, ny)]) * inv_2h;
                    self.kappa[c] = (dnx + dny + dnz).clamp(-k_cap, k_cap);
                }
            }
        }
    }

    /// Apply gravity and balanced-force CSF surface tension $-\sigma\kappa\nabla H_\varepsilon(\phi) / \rho_f$
    /// directly onto interior MAC velocity faces.
    pub fn apply_forces(
        &mut self,
        dims: [usize; 3],
        h: f32,
        dt: f32,
        u: &mut [f32],
        v: &mut [f32],
        w: &mut [f32],
    ) {
        self.update_density_and_curvature(dims, h);
        let [nx, ny, nz] = dims;
        let eps = (self.cfg.interface_width_cells.max(0.5) * h).max(1e-6);
        let sigma = self.cfg.surface_tension_sigma.max(0.0);
        let gy_dt = self.cfg.gravity_y * dt;
        let inv_h = 1.0 / h.max(1e-6);

        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    if sigma > 0.0 {
                        let c0 = cidx(i - 1, j, k, nx, ny);
                        let c1 = cidx(i, j, k, nx, ny);
                        let dh = (Self::heaviside(self.phi[c1], eps)
                            - Self::heaviside(self.phi[c0], eps))
                            * inv_h;
                        if dh.abs() > 1e-9 {
                            let rho_f = 0.5 * (self.rho[c0] + self.rho[c1]);
                            let k_f = 0.5 * (self.kappa[c0] + self.kappa[c1]);
                            u[uidx(i, j, k, nx, ny)] += (-sigma * k_f * dh / rho_f) * dt;
                        }
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let mut dv = gy_dt;
                    if sigma > 0.0 {
                        let c0 = cidx(i, j - 1, k, nx, ny);
                        let c1 = cidx(i, j, k, nx, ny);
                        let dh = (Self::heaviside(self.phi[c1], eps)
                            - Self::heaviside(self.phi[c0], eps))
                            * inv_h;
                        if dh.abs() > 1e-9 {
                            let rho_f = 0.5 * (self.rho[c0] + self.rho[c1]);
                            let k_f = 0.5 * (self.kappa[c0] + self.kappa[c1]);
                            dv += (-sigma * k_f * dh / rho_f) * dt;
                        }
                    }
                    v[vidx(i, j, k, nx, ny)] += dv;
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    if sigma > 0.0 {
                        let c0 = cidx(i, j, k - 1, nx, ny);
                        let c1 = cidx(i, j, k, nx, ny);
                        let dh = (Self::heaviside(self.phi[c1], eps)
                            - Self::heaviside(self.phi[c0], eps))
                            * inv_h;
                        if dh.abs() > 1e-9 {
                            let rho_f = 0.5 * (self.rho[c0] + self.rho[c1]);
                            let k_f = 0.5 * (self.kappa[c0] + self.kappa[c1]);
                            w[widx(i, j, k, nx, ny)] += (-sigma * k_f * dh / rho_f) * dt;
                        }
                    }
                }
            }
        }
    }

    /// Solve the variable-density SPD Poisson system $\nabla\cdot(\rho^{-1}\nabla p) = \frac{1}{\Delta t}\nabla\cdot\mathbf{u}$
    /// using Jacobi-preconditioned Conjugate Gradient and project `(u, v, w)` divergence-free.
    pub fn project_variable_density_pressure(
        &self,
        dims: [usize; 3],
        h: f32,
        dt: f32,
        open_top: bool,
        vel: (&mut [f32], &mut [f32], &mut [f32]),
        pressure: &mut [f32],
    ) -> f32 {
        self.project_variable_density_pressure_with_accelerator(
            crate::accel::LinearGridSpec { dims, open_top },
            h,
            dt,
            vel,
            pressure,
            None,
        )
        .0
    }

    /// Solve the variable-density 1000:1 SPD Poisson system
    /// $\nabla\cdot(\rho^{-1}\nabla p) = \frac{1}{\Delta t}\nabla\cdot\mathbf{u}$
    /// with an optional [`crate::accel::PhysicsAccelerator`] Grade-0 $\rho^{-1}$-weighted
    /// coarse-brick SPD preconditioner (falling back automatically to diagonal Jacobi when
    /// `accel` is `None`, `ZeroModel`, or fails the Krylov SPD check). Returns `(max_div, used_accel)`.
    pub fn project_variable_density_pressure_with_accelerator(
        &self,
        spec: crate::accel::LinearGridSpec,
        h: f32,
        dt: f32,
        vel: (&mut [f32], &mut [f32], &mut [f32]),
        pressure: &mut [f32],
        accel: Option<&dyn crate::accel::PhysicsAccelerator>,
    ) -> (f32, bool) {
        let (dims, open_top) = (spec.dims, spec.open_top);
        let (u, v, w) = vel;
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let inv_h = 1.0 / h.max(1e-6);
        let mut rhs = vec![0.0f64; n];
        let mut diag = vec![0.0f64; n];
        let mut max_div = 0.0f32;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = cidx(i, j, k, nx, ny);
                    let div = (u[uidx(i + 1, j, k, nx, ny)] - u[uidx(i, j, k, nx, ny)])
                        + (v[vidx(i, j + 1, k, nx, ny)] - v[vidx(i, j, k, nx, ny)])
                        + (w[widx(i, j, k + 1, nx, ny)] - w[widx(i, j, k, nx, ny)]);
                    max_div = max_div.max(div.abs() * inv_h);
                    rhs[c] = -f64::from(div) * f64::from(h) / f64::from(dt.max(1e-6));
                    let mut d = 0.0f64;
                    let rc = f64::from(self.rho[c]);
                    if i > 0 {
                        d += 2.0 / (rc + f64::from(self.rho[cidx(i - 1, j, k, nx, ny)]));
                    }
                    if i + 1 < nx {
                        d += 2.0 / (rc + f64::from(self.rho[cidx(i + 1, j, k, nx, ny)]));
                    }
                    if j > 0 {
                        d += 2.0 / (rc + f64::from(self.rho[cidx(i, j - 1, k, nx, ny)]));
                    }
                    if j + 1 < ny {
                        d += 2.0 / (rc + f64::from(self.rho[cidx(i, j + 1, k, nx, ny)]));
                    } else if open_top {
                        d += 1.0 / rc;
                    }
                    if k > 0 {
                        d += 2.0 / (rc + f64::from(self.rho[cidx(i, j, k - 1, nx, ny)]));
                    }
                    if k + 1 < nz {
                        d += 2.0 / (rc + f64::from(self.rho[cidx(i, j, k + 1, nx, ny)]));
                    }
                    diag[c] = d.max(1e-12);
                }
            }
        }
        // Closed Neumann box has a 1D constant-pressure nullspace; gauge-pin cell 0 weakly.
        let pin_gauge = !open_top;
        if pin_gauge {
            diag[0] += 1e-6 / f64::from(self.rho[0].max(1e-4));
        }

        let apply_a = |x: &[f64], y: &mut [f64]| {
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let c = cidx(i, j, k, nx, ny);
                        let xc = x[c];
                        let rc = f64::from(self.rho[c]);
                        let mut acc = 0.0f64;
                        if i > 0 {
                            let nb = cidx(i - 1, j, k, nx, ny);
                            acc += (2.0 / (rc + f64::from(self.rho[nb]))) * (xc - x[nb]);
                        }
                        if i + 1 < nx {
                            let nb = cidx(i + 1, j, k, nx, ny);
                            acc += (2.0 / (rc + f64::from(self.rho[nb]))) * (xc - x[nb]);
                        }
                        if j > 0 {
                            let nb = cidx(i, j - 1, k, nx, ny);
                            acc += (2.0 / (rc + f64::from(self.rho[nb]))) * (xc - x[nb]);
                        }
                        if j + 1 < ny {
                            let nb = cidx(i, j + 1, k, nx, ny);
                            acc += (2.0 / (rc + f64::from(self.rho[nb]))) * (xc - x[nb]);
                        } else if open_top {
                            acc += (1.0 / rc) * xc;
                        }
                        if k > 0 {
                            let nb = cidx(i, j, k - 1, nx, ny);
                            acc += (2.0 / (rc + f64::from(self.rho[nb]))) * (xc - x[nb]);
                        }
                        if k + 1 < nz {
                            let nb = cidx(i, j, k + 1, nx, ny);
                            acc += (2.0 / (rc + f64::from(self.rho[nb]))) * (xc - x[nb]);
                        }
                        if pin_gauge && c == 0 {
                            acc += (1e-6 / rc) * xc;
                        }
                        y[c] = acc;
                    }
                }
            }
        };

        let mut brick_precond =
            MultiphaseBrickPreconditioner::new(dims, open_top, &self.rho, accel);
        let r0_sq: f64 = rhs.iter().map(|v| v * v).sum();
        let tol_sq = (1e-7 * r0_sq.sqrt()).powi(2).max(1e-24);
        let solve = |brick_precond: &mut MultiphaseBrickPreconditioner| {
            let mut x = vec![0.0f64; n];
            if r0_sq <= 1e-24 {
                return (x, r0_sq, false);
            }
            brick_precond.used_accel = false;
            let mut r = rhs.clone();
            let mut left = r0_sq;
            let mut z = vec![0.0f64; n];
            let mut rz = brick_precond.apply(&diag, &r, &mut z, &apply_a);
            let mut p_dir = z.clone();
            let mut ap = vec![0.0f64; n];
            for _ in 0..self.cfg.max_pcg_iters.max(1) {
                apply_a(&p_dir, &mut ap);
                let p_ap: f64 = p_dir.iter().zip(&ap).map(|(a, b)| a * b).sum();
                if p_ap <= 1e-24 || !p_ap.is_finite() {
                    break;
                }
                let alpha = rz / p_ap;
                let mut r_sq = 0.0f64;
                for c in 0..n {
                    x[c] += alpha * p_dir[c];
                    r[c] -= alpha * ap[c];
                    r_sq += r[c] * r[c];
                }
                left = r_sq;
                if r_sq <= tol_sq {
                    break;
                }
                let rz_new = brick_precond.apply(&diag, &r, &mut z, &apply_a);
                let beta = if rz.abs() > 1e-24 { rz_new / rz } else { 0.0 };
                for c in 0..n {
                    p_dir[c] = z[c] + beta * p_dir[c];
                }
                rz = rz_new;
            }
            if brick_precond.used_accel {
                if !x.iter().all(|v| v.is_finite()) {
                    return (x, f64::NAN, true);
                }
                apply_a(&x, &mut ap);
                let true_sq: f64 = rhs
                    .iter()
                    .zip(&ap)
                    .map(|(&b, &ax)| (b - ax) * (b - ax))
                    .sum();
                left = if true_sq.is_finite() {
                    left.max(true_sq)
                } else {
                    f64::NAN
                };
            }
            (x, left, brick_precond.used_accel)
        };
        let (mut x, left, mut used_accel) = solve(&mut brick_precond);
        if used_accel && (left > tol_sq || left.is_nan()) {
            // What a model does not finish is solved again without it.
            brick_precond.leave_out_the_model();
            let (alone, unhelped_left, _) = solve(&mut brick_precond);
            if unhelped_left < left || left.is_nan() {
                (x, used_accel) = (alone, false);
            }
        }
        for (dst, &val) in pressure.iter_mut().zip(&x) {
            *dst = val as f32;
        }

        let scale = f64::from(dt) / f64::from(h.max(1e-6));
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let c0 = cidx(i - 1, j, k, nx, ny);
                    let c1 = cidx(i, j, k, nx, ny);
                    let rho_f = 0.5 * (f64::from(self.rho[c0]) + f64::from(self.rho[c1]));
                    u[uidx(i, j, k, nx, ny)] -= ((scale / rho_f) * (x[c1] - x[c0])) as f32;
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let c0 = cidx(i, j - 1, k, nx, ny);
                    let c1 = cidx(i, j, k, nx, ny);
                    let rho_f = 0.5 * (f64::from(self.rho[c0]) + f64::from(self.rho[c1]));
                    v[vidx(i, j, k, nx, ny)] -= ((scale / rho_f) * (x[c1] - x[c0])) as f32;
                }
            }
        }
        if open_top {
            for k in 0..nz {
                for i in 0..nx {
                    let c0 = cidx(i, ny - 1, k, nx, ny);
                    let rho_f = f64::from(self.rho[c0]).max(1e-4);
                    v[vidx(i, ny, k, nx, ny)] -= ((scale / rho_f) * (0.0 - x[c0])) as f32;
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c0 = cidx(i, j, k - 1, nx, ny);
                    let c1 = cidx(i, j, k, nx, ny);
                    let rho_f = 0.5 * (f64::from(self.rho[c0]) + f64::from(self.rho[c1]));
                    w[widx(i, j, k, nx, ny)] -= ((scale / rho_f) * (x[c1] - x[c0])) as f32;
                }
            }
        }
        (max_div, used_accel)
    }

    /// Semi-Lagrangian trilinear advection of $\phi$ followed by Sussman signed-distance reinitialization.
    pub fn advect_and_reinit(
        &mut self,
        dims: [usize; 3],
        h: f32,
        dt: f32,
        u: &[f32],
        v: &[f32],
        w: &[f32],
    ) {
        let [nx, ny, nz] = dims;
        let dt_h = dt / h.max(1e-6);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let ux = 0.5 * (u[uidx(i, j, k, nx, ny)] + u[uidx(i + 1, j, k, nx, ny)]);
                    let vy = 0.5 * (v[vidx(i, j, k, nx, ny)] + v[vidx(i, j + 1, k, nx, ny)]);
                    let wz = 0.5 * (w[widx(i, j, k, nx, ny)] + w[widx(i, j, k + 1, nx, ny)]);
                    let px = (i as f32 - dt_h * ux).clamp(0.0, (nx - 1) as f32);
                    let py = (j as f32 - dt_h * vy).clamp(0.0, (ny - 1) as f32);
                    let pz = (k as f32 - dt_h * wz).clamp(0.0, (nz - 1) as f32);
                    self.phi_tmp[cidx(i, j, k, nx, ny)] =
                        sample_trilinear(&self.phi, dims, px, py, pz);
                }
            }
        }
        self.phi.copy_from_slice(&self.phi_tmp);

        // Sussman signed-distance reinitialization: dphi/dtau = S(phi0) * (1 - |grad phi|_Godunov).
        let phi0 = self.phi.clone();
        let dtau = 0.35 * h;
        let inv_h = 1.0 / h.max(1e-6);
        for _ in 0..self.cfg.reinit_iters {
            for k in 0..nz {
                let km = k.saturating_sub(1);
                let kp = (k + 1).min(nz - 1);
                for j in 0..ny {
                    let jm = j.saturating_sub(1);
                    let jp = (j + 1).min(ny - 1);
                    for i in 0..nx {
                        let im = i.saturating_sub(1);
                        let ip = (i + 1).min(nx - 1);
                        let c = cidx(i, j, k, nx, ny);
                        let p0 = phi0[c];
                        let s = p0 / (p0 * p0 + h * h).sqrt();
                        let pc = self.phi[c];
                        let dxm = (pc - self.phi[cidx(im, j, k, nx, ny)]) * inv_h;
                        let dxp = (self.phi[cidx(ip, j, k, nx, ny)] - pc) * inv_h;
                        let dym = (pc - self.phi[cidx(i, jm, k, nx, ny)]) * inv_h;
                        let dyp = (self.phi[cidx(i, jp, k, nx, ny)] - pc) * inv_h;
                        let dzm = (pc - self.phi[cidx(i, j, km, nx, ny)]) * inv_h;
                        let dzp = (self.phi[cidx(i, j, kp, nx, ny)] - pc) * inv_h;
                        let g2 = if p0 >= 0.0 {
                            dxm.max(0.0).powi(2).max(dxp.min(0.0).powi(2))
                                + dym.max(0.0).powi(2).max(dyp.min(0.0).powi(2))
                                + dzm.max(0.0).powi(2).max(dzp.min(0.0).powi(2))
                        } else {
                            dxm.min(0.0).powi(2).max(dxp.max(0.0).powi(2))
                                + dym.min(0.0).powi(2).max(dyp.max(0.0).powi(2))
                                + dzm.min(0.0).powi(2).max(dzp.max(0.0).powi(2))
                        };
                        self.phi_tmp[c] = pc + dtau * s * (1.0 - g2.sqrt());
                    }
                }
            }
            self.phi.copy_from_slice(&self.phi_tmp);
        }
        self.update_density_and_curvature(dims, h);
    }
}

#[inline]
fn sample_trilinear(field: &[f32], dims: [usize; 3], x: f32, y: f32, z: f32) -> f32 {
    let [nx, ny, nz] = dims;
    let i0 = (x.floor() as usize).min(nx - 1);
    let j0 = (y.floor() as usize).min(ny - 1);
    let k0 = (z.floor() as usize).min(nz - 1);
    let i1 = (i0 + 1).min(nx - 1);
    let j1 = (j0 + 1).min(ny - 1);
    let k1 = (k0 + 1).min(nz - 1);
    let fx = (x - i0 as f32).clamp(0.0, 1.0);
    let fy = (y - j0 as f32).clamp(0.0, 1.0);
    let fz = (z - k0 as f32).clamp(0.0, 1.0);
    let c000 = field[cidx(i0, j0, k0, nx, ny)];
    let c100 = field[cidx(i1, j0, k0, nx, ny)];
    let c010 = field[cidx(i0, j1, k0, nx, ny)];
    let c110 = field[cidx(i1, j1, k0, nx, ny)];
    let c001 = field[cidx(i0, j0, k1, nx, ny)];
    let c101 = field[cidx(i1, j0, k1, nx, ny)];
    let c011 = field[cidx(i0, j1, k1, nx, ny)];
    let c111 = field[cidx(i1, j1, k1, nx, ny)];
    let c00 = c000 + (c100 - c000) * fx;
    let c10 = c010 + (c110 - c010) * fx;
    let c01 = c001 + (c101 - c001) * fx;
    let c11 = c011 + (c111 - c011) * fx;
    let c0 = c00 + (c10 - c00) * fy;
    let c1 = c01 + (c11 - c01) * fy;
    c0 + (c1 - c0) * fz
}

/// Callbacks for offloading fluid compute stages onto GPU (`gauge-gpu`) from `gauge-compose`.
pub struct FluidGpuHooks<P, A, C, S> {
    pub project: P,
    pub advect_scalar: A,
    pub covector: C,
    pub wave_packet_sgs: S,
}

impl super::FluidGrid {
    /// Full GPU-accelerated fluid step supporting GPU pressure projection, sparse/MacCormack scalar
    /// advection, GPU Covector Flow-Map 1-form advection, and GPU Wave-Packet SGS (mutually
    /// exclusive with embedded subgrid closure).
    pub fn step_with_gpu_full<P, A, C, S>(
        &mut self,
        emitters: &[super::FluidEmitter],
        dt: f32,
        accel: Option<&dyn crate::accel::PhysicsAccelerator>,
        mut hooks: FluidGpuHooks<P, A, C, S>,
    ) -> (super::FluidStepStats, bool)
    where
        P: FnMut(
            [usize; 3],
            f32,
            usize,
            f32,
            bool,
            &[f32],
            &[f32],
            &[f32],
        ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        A: FnMut([usize; 3], f32, f32, f32, &[f32], &[f32], &[f32], &[f32]) -> Option<Vec<f32>>,
        C: FnMut(
            [usize; 3],
            f32,
            f32,
            (&[f32], &[f32], &[f32]),
            (&[f32], &[f32], &[f32]),
            &mut [f32],
        ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
        S: FnMut(
            [usize; 3],
            f32,
            f32,
            super::WavePacketSgsConfig,
            (&mut Vec<f32>, &mut Vec<f32>, &mut Vec<f32>),
            &mut [f32],
            &[f32],
        ) -> bool,
    {
        let (dt, dims) = (dt.max(1e-5), [self.nx, self.ny, self.nz]);
        self.apply_emitters(emitters, dt);
        self.apply_combustion_and_cooling(dt);
        self.apply_buoyancy(dt);
        if let Some(mp) = self.multiphase.as_mut() {
            mp.apply_forces(
                dims,
                self.cfg.voxel_size,
                dt,
                &mut self.u,
                &mut self.v,
                &mut self.w,
            );
        }
        let mut used_gpu = false;
        let auto_mz = self.cfg.turbulence_model.is_none() && self.cfg.vorticity_confinement <= 0.0;
        if auto_mz
            && accel.is_some_and(|a| a.is_active() && self.apply_subgrid_closure(dt, a).is_some())
        {
        } else if let Some(super::TurbulenceModel::WavePacketSgs(wp_cfg)) =
            self.cfg.turbulence_model
        {
            let st = self
                .wp_sgs
                .get_or_insert_with(|| super::WavePacketSgsState::new(dims));
            let mut packed = st.pack_gpu_state();
            if (hooks.wave_packet_sgs)(
                dims,
                self.cfg.voxel_size,
                dt,
                wp_cfg,
                (&mut self.u, &mut self.v, &mut self.w),
                &mut packed,
                &self.density,
            ) {
                st.unpack_gpu_state(&packed);
                used_gpu = true;
            } else {
                let _ = st.apply(
                    wp_cfg,
                    self.cfg.voxel_size,
                    dt,
                    &mut self.u,
                    &mut self.v,
                    &mut self.w,
                );
            }
        } else {
            self.apply_turbulence(dt);
        }
        self.enforce_boundary_velocities();
        let max_div_before = self.compute_max_divergence();
        let mut project_pass = |this: &mut Self| -> bool {
            if this.multiphase.is_none()
                && let Some((nu, nv, nw)) = (hooks.project)(
                    dims,
                    this.cfg.voxel_size,
                    this.cfg.pressure_iters,
                    this.cfg.sor_omega,
                    this.cfg.open_top,
                    &this.u,
                    &this.v,
                    &this.w,
                )
                && nu.len() == this.u.len()
                && nv.len() == this.v.len()
                && nw.len() == this.w.len()
            {
                (this.u, this.v, this.w) = (nu, nv, nw);
                true
            } else {
                let _ = this.project_pressure(dt, None, accel);
                false
            }
        };
        used_gpu |= project_pass(self);
        let p_force = self.multiphase.is_some().then(|| self.pressure.clone());
        let max_div_after = self.compute_max_divergence();
        if let super::AdvectionScheme::CovectorFlowMap { reinit_interval } =
            self.cfg.advection_scheme
        {
            let cov = self.covector.get_or_insert_with(|| {
                super::advect::CovectorFlowMapState::new(self.nx, self.ny, self.nz)
            });
            let mut phi = cov.prepare_gpu_phi(&self.u, &self.v, &self.w, reinit_interval);
            let rvel = cov.ref_velocity_slices();
            if let Some((nu, nv, nw)) = (hooks.covector)(
                dims,
                self.cfg.voxel_size,
                dt,
                (&self.u, &self.v, &self.w),
                rvel,
                &mut phi,
            ) && nu.len() == self.u.len()
                && nv.len() == self.v.len()
                && nw.len() == self.w.len()
            {
                cov.commit_gpu_phi(&phi);
                (self.u, self.v, self.w, used_gpu) = (nu, nv, nw, true);
            } else {
                self.advect_velocities(dt);
            }
        } else {
            self.advect_velocities(dt);
        }
        self.enforce_boundary_velocities();
        used_gpu |= project_pass(self);
        if let Some(p1) = p_force {
            for (dst, src) in self.pressure.iter_mut().zip(p1) {
                *dst += src;
            }
        }
        let final_div = self.compute_max_divergence().min(max_div_after);
        let dens_gpu = (hooks.advect_scalar)(
            dims,
            self.cfg.voxel_size,
            dt,
            0.0,
            &self.u,
            &self.v,
            &self.w,
            &self.density,
        );
        let temp_gpu = (hooks.advect_scalar)(
            dims,
            self.cfg.voxel_size,
            dt,
            self.cfg.ambient_temp,
            &self.u,
            &self.v,
            &self.w,
            &self.temperature,
        );
        let fuel_gpu = (hooks.advect_scalar)(
            dims,
            self.cfg.voxel_size,
            dt,
            0.0,
            &self.u,
            &self.v,
            &self.w,
            &self.fuel,
        );
        if let (Some(nd), Some(nt), Some(nf)) = (dens_gpu, temp_gpu, fuel_gpu)
            && nd.len() == self.density.len()
            && nt.len() == self.temperature.len()
            && nf.len() == self.fuel.len()
        {
            (self.density, self.temperature, self.fuel, used_gpu) = (nd, nt, nf, true);
        } else {
            self.advect_scalars_maccormack(dt);
        }
        if let Some(mp) = self.multiphase.as_mut() {
            mp.advect_and_reinit(dims, self.cfg.voxel_size, dt, &self.u, &self.v, &self.w);
        }
        (self.collect_stats(max_div_before, final_div), used_gpu)
    }

    pub(super) fn subtract_pressure_gradient(&mut self, dt: f32) {
        use rayon::prelude::*;
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let slab = nx * ny;
        let grad_scale = dt / self.cfg.voxel_size;
        let open_top = self.cfg.open_top;
        let pressure = &self.pressure;

        let u_slab = (nx + 1) * ny;
        self.u
            .par_chunks_mut(u_slab)
            .enumerate()
            .for_each(|(k, slab_u)| {
                for j in 0..ny {
                    for i in 1..nx {
                        let p1 = pressure[cidx(i, j, k, nx, ny)];
                        let p0 = pressure[cidx(i - 1, j, k, nx, ny)];
                        slab_u[i + (nx + 1) * j] -= grad_scale * (p1 - p0);
                    }
                }
            });

        let v_slab = nx * (ny + 1);
        self.v
            .par_chunks_mut(v_slab)
            .enumerate()
            .for_each(|(k, slab_v)| {
                for j in 1..ny {
                    for i in 0..nx {
                        let p1 = pressure[cidx(i, j, k, nx, ny)];
                        let p0 = pressure[cidx(i, j - 1, k, nx, ny)];
                        slab_v[i + nx * j] -= grad_scale * (p1 - p0);
                    }
                }
                if open_top {
                    for i in 0..nx {
                        let p0 = pressure[cidx(i, ny - 1, k, nx, ny)];
                        slab_v[i + nx * ny] -= grad_scale * (0.0 - p0);
                    }
                }
            });

        self.w
            .par_chunks_mut(slab)
            .enumerate()
            .take(nz)
            .skip(1)
            .for_each(|(k, slab_w)| {
                for (local, w) in slab_w.iter_mut().enumerate() {
                    let id = k * slab + local;
                    *w -= grad_scale * (pressure[id] - pressure[id - slab]);
                }
            });
    }

    /// Extract sparse $8^3$ smoke density and temperature (Kelvin) volumes for volumetric rendering
    /// and `.gvdb`/USD export using [`gauge_geom::vdb::SparseVolume`].
    pub fn extract_sparse_volumes(
        &self,
        density_threshold: f32,
    ) -> (super::SparseVolumeGrid, super::SparseVolumeGrid) {
        let density = super::SparseVolumeGrid::from_dense(
            [self.nx, self.ny, self.nz],
            self.cfg.voxel_size,
            self.cfg.origin,
            &self.density,
            0.0,
            density_threshold.max(1e-5),
        );
        let temperature = super::SparseVolumeGrid::from_dense(
            [self.nx, self.ny, self.nz],
            self.cfg.voxel_size,
            self.cfg.origin,
            &self.temperature,
            self.cfg.ambient_temp,
            1.0,
        );
        (density, temperature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{PhysicsAccelerator, SimSolveResult, SolverBackendKind, SolverDescriptor};
    use crate::fluid::{FluidConfig, FluidGrid};

    #[test]
    fn multiphase_droplet_csf_produces_positive_laplace_pressure_and_conserves_volume() {
        let dims = [16, 16, 16];
        let h = 0.05f32;
        let mut grid = FluidGrid::new(FluidConfig {
            dims,
            voxel_size: h,
            origin: [-0.4, -0.4, -0.4],
            open_top: false,
            vorticity_confinement: 0.0,
            buoyancy_alpha: 0.0,
            buoyancy_beta: 0.0,
            ..FluidConfig::default()
        })
        .unwrap();
        let radius = 0.20f32;
        let mut phi = vec![0.0f32; dims[0] * dims[1] * dims[2]];
        for k in 0..dims[2] {
            let z = -0.4 + (k as f32 + 0.5) * h;
            for j in 0..dims[1] {
                let y = -0.4 + (j as f32 + 0.5) * h;
                for i in 0..dims[0] {
                    let x = -0.4 + (i as f32 + 0.5) * h;
                    phi[cidx(i, j, k, dims[0], dims[1])] = (x * x + y * y + z * z).sqrt() - radius;
                }
            }
        }
        let sigma = 0.5f32;
        grid.enable_multiphase(
            MultiphaseConfig {
                rho_heavy: 1000.0,
                rho_light: 1.2,
                surface_tension_sigma: sigma,
                gravity_y: 0.0,
                interface_width_cells: 1.5,
                reinit_iters: 3,
                max_pcg_iters: 120,
            },
            phi,
        )
        .unwrap();
        let vol0 = grid.multiphase().unwrap().liquid_volume(h);
        let stats = grid.step(&[], 0.005);
        assert!(
            stats.max_divergence_after < 1e-2,
            "div={}",
            stats.max_divergence_after
        );
        let p_center = grid.pressure_slice()[cidx(8, 8, 8, dims[0], dims[1])];
        let p_outer = grid.pressure_slice()[cidx(1, 1, 1, dims[0], dims[1])];
        let dp = p_center - p_outer;
        let expected_dp = 2.0 * sigma / radius;
        assert!(
            dp > 0.3 * expected_dp && dp < 2.5 * expected_dp,
            "Young-Laplace pressure jump dp={dp}, expected ~{expected_dp}"
        );
        let vol1 = grid.multiphase().unwrap().liquid_volume(h);
        assert!(
            (vol1 - vol0).abs() / vol0 < 0.08,
            "droplet volume drifted: {vol0} -> {vol1}"
        );
    }

    #[test]
    fn multiphase_1000_to_1_uses_rho_weighted_brick_preconditioner() {
        struct MockMpAccel;
        impl PhysicsAccelerator for MockMpAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.mp.brick".into(),
                    name: "MockMpBrick".into(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".into(),
                }
            }
            fn build_deflation_basis(
                &self,
                op: &crate::accel::DimensionlessOperatorSpec,
                v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<crate::accel::DeflationBasis>> {
                let col: Vec<f64> = op
                    .node_pos
                    .iter()
                    .map(|p| f64::from(p[0]) + f64::from(p[1]))
                    .collect();
                Some(crate::accel::DeflationBasis::from_raw_columns(
                    op,
                    &[col],
                    v_null,
                    1,
                    2.0 / 3.0,
                ))
            }
        }

        let dims = [12, 12, 12];
        let h = 0.05f32;
        let mut grid = FluidGrid::new(FluidConfig {
            dims,
            voxel_size: h,
            origin: [-0.3, -0.3, -0.3],
            open_top: false,
            vorticity_confinement: 0.0,
            ..FluidConfig::default()
        })
        .unwrap();
        let mut phi = vec![0.0f32; 12 * 12 * 12];
        for k in 0..12 {
            for j in 0..12 {
                for i in 0..12 {
                    phi[cidx(i, j, k, 12, 12)] = (j as f32 - 5.5) * h;
                }
            }
        }
        grid.enable_multiphase(MultiphaseConfig::default(), phi)
            .unwrap();
        assert_eq!(
            grid.pressure_solver_domain(false),
            crate::arena::ArenaSolverDomain::Geode
        );
        let st = grid.step_with_accelerator(&[], 0.005, &MockMpAccel);
        assert!(
            st.max_divergence_after.is_finite() && st.max_divergence_after < 5e-2,
            "1000:1 multiphase brick-preconditioned step diverged: {st:?}"
        );
    }

    #[test]
    fn a_wrong_model_changes_no_flow() {
        let dims = [12, 12, 12];
        let h = 0.05;
        let mut grid = FluidGrid::new(FluidConfig {
            dims,
            voxel_size: h,
            open_top: true,
            ..FluidConfig::default()
        })
        .unwrap();
        let mut phi = vec![0.0f32; 12 * 12 * 12];
        for k in 0..12 {
            for j in 0..12 {
                for i in 0..12 {
                    phi[cidx(i, j, k, 12, 12)] = (j as f32 - 5.5) * h;
                }
            }
        }
        grid.enable_multiphase(MultiphaseConfig::default(), phi)
            .unwrap();
        let water = grid.multiphase.as_ref().unwrap();
        let run = |model: Option<&dyn crate::accel::PhysicsAccelerator>| {
            let wave = |len: usize, step: f32| -> Vec<f32> {
                (0..len).map(|i| (i as f32 * step).sin()).collect()
            };
            let (mut u, mut v, mut w) = (
                wave(13 * 144, 0.37),
                wave(13 * 144, 0.53),
                wave(13 * 144, 0.71),
            );
            let mut pressure = vec![0.0; 1728];
            water.project_variable_density_pressure_with_accelerator(
                crate::accel::LinearGridSpec {
                    dims,
                    open_top: true,
                },
                h,
                0.005,
                (&mut u, &mut v, &mut w),
                &mut pressure,
                model,
            );
            [u, v, w].concat()
        };
        let right = run(None);
        for wrong in crate::accel::wrong::EACH {
            for (got, right) in run(Some(&wrong)).iter().zip(&right) {
                assert!((got - right).abs() < 1e-3, "{wrong:?}: {got} for {right}");
            }
        }
    }

    #[test]
    fn a_closure_that_speeds_the_flow_up_is_refused_whatever_it_says() {
        let was = vec![0.5f32; 9 * 64];
        let (mut u, mut v, mut w) = (was.clone(), was.clone(), was.clone());
        let report = crate::fluid::apply_subgrid_closure_mac_velocities(
            [8; 3],
            0.1,
            0.01,
            (&mut u, &mut v, &mut w),
            &crate::accel::wrong::Wrong::Huge,
            &mut None,
        );
        assert!(report.is_none());
        assert!([&u, &v, &w].iter().all(|now| **now == was));
    }
}
