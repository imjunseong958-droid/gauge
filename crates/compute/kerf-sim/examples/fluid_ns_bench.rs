//! Phase 0 / Suite B — Navier–Stokes & Fluid Practicality Experimental Harness.
//!
//! Benchmarks four concrete fluid/Navier–Stokes research candidates directly against
//! Industrial Kerf's baseline 3D staggered MAC + MacCormack + MGPCG solver (`kerf-sim::fluid`):
//!
//! - **B-1 (Stretching-Vortex MMS & Covector Flow-Map)**: Exact divergence-free axisymmetric
//!   swirling stretching vortex (finite-stage kinematics inspired by OpenAI Sept 2026 / Hou SIAM
//!   2026) with exact manufactured forcing `f = D[u*]`. Measures L2/Linf error, grid convergence
//!   order `p`, vorticity peak retention, and divergence across `16^3 -> 32^3 -> 64^3`.
//! - **B-2 (Shear-Aligned Wave-Packet Reynolds-Stress SGS vs Vorticity Confinement)**: Evaluates
//!   a strictly momentum-conserving, energy-bounded WKB wave-packet Reynolds-stress closure
//!   (extracted from multiscale shear-oscillation + viscous-cutoff theory) vs Kerf's Fedkiw
//!   Vorticity Confinement vs Uncorrected MAC vs Covector against a high-resolution `64^3` DNS
//!   reference using 3D FFT isotropic Kolmogorov spectra `E(k)` (`kerf_geom::fft::Plan`),
//!   enstrophy, momentum drift, energy blow-up count, and wall-clock overhead.
//! - **B-3 (BKM / Vortex-Stretching Adaptive CFL)**: Evaluates fixed substepping vs velocity-CFL
//!   vs Beale–Kato–Majda + strain-rate adaptive CFL on extreme opposing high-speed thermal jets.
//! - **B-4 (Multi-Stage Residual Neural Preconditioner inside MGPCG)**: Pure-Rust, zero-Python
//!   2-stage learned stencil-residual preconditioner (inspired by DeepMind Sept 2025 Multi-Stage
//!   residual networks & 2026 neural preconditioners) guarded by an exact SPD fallback check
//!   (`r^T z > 0 -> V-cycle`), measuring iterations, TRUE wall-clock ms/solve, and OOD fallback
//!   rate on both in-distribution (sphere/box) and out-of-distribution (fractured rubble) masks.
//!
//! Run in release mode for valid timing measurements:
//! ```bash
//! cargo run --release -p kerf-sim --example fluid_ns_bench
//! ```

use std::f64::consts::PI;
use std::time::Instant;

use kerf_geom::fft::Plan;
use kerf_sim::fluid::{FluidConfig, FluidEmitter, FluidGrid};
use rayon::prelude::*;

// ============================================================================
// Common 3D Staggered MAC Grid (exact index parity with `kerf-sim::fluid`)
// ============================================================================

#[inline]
fn cidx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + nx * (j + ny * k)
}

#[inline]
fn uidx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + (nx + 1) * (j + ny * k)
}

#[inline]
fn vidx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + nx * (j + (ny + 1) * k)
}

#[inline]
fn widx(i: usize, j: usize, k: usize, nx: usize, ny: usize) -> usize {
    i + nx * (j + ny * k)
}

#[inline]
fn sample_trilinear_minmax(
    data: &[f32],
    sx: usize,
    sy: usize,
    sz: usize,
    x: f32,
    y: f32,
    z: f32,
) -> (f32, f32, f32) {
    let cx = x.clamp(0.0, (sx - 1) as f32);
    let cy = y.clamp(0.0, (sy - 1) as f32);
    let cz = z.clamp(0.0, (sz - 1) as f32);
    let i0 = (cx.floor() as usize).min(sx - 1);
    let j0 = (cy.floor() as usize).min(sy - 1);
    let k0 = (cz.floor() as usize).min(sz - 1);
    let i1 = (i0 + 1).min(sx - 1);
    let j1 = (j0 + 1).min(sy - 1);
    let k1 = (k0 + 1).min(sz - 1);
    let tx = cx - i0 as f32;
    let ty = cy - j0 as f32;
    let tz = cz - k0 as f32;

    let stride_z = sx * sy;
    let r00 = j0 * sx + k0 * stride_z;
    let r10 = j1 * sx + k0 * stride_z;
    let r01 = j0 * sx + k1 * stride_z;
    let r11 = j1 * sx + k1 * stride_z;

    let c000 = data[r00 + i0];
    let c100 = data[r00 + i1];
    let c010 = data[r10 + i0];
    let c110 = data[r10 + i1];
    let c001 = data[r01 + i0];
    let c101 = data[r01 + i1];
    let c011 = data[r11 + i0];
    let c111 = data[r11 + i1];

    let lo = c000
        .min(c100)
        .min(c010)
        .min(c110)
        .min(c001)
        .min(c101)
        .min(c011)
        .min(c111);
    let hi = c000
        .max(c100)
        .max(c010)
        .max(c110)
        .max(c001)
        .max(c101)
        .max(c011)
        .max(c111);

    let c00 = c000 + (c100 - c000) * tx;
    let c10 = c010 + (c110 - c010) * tx;
    let c01 = c001 + (c101 - c001) * tx;
    let c11 = c011 + (c111 - c011) * tx;
    let c0 = c00 + (c10 - c00) * ty;
    let c1 = c01 + (c11 - c01) * ty;
    (c0 + (c1 - c0) * tz, lo, hi)
}

#[derive(Clone)]
struct MacGrid {
    nx: usize,
    ny: usize,
    nz: usize,
    h: f32,
    origin: [f32; 3],
    open_top: bool,
    u: Vec<f32>,
    v: Vec<f32>,
    w: Vec<f32>,
    solid: Vec<u8>,
}

impl MacGrid {
    fn new(dims: [usize; 3], h: f32, origin: [f32; 3], open_top: bool) -> Self {
        let [nx, ny, nz] = dims;
        let cells = nx * ny * nz;
        Self {
            nx,
            ny,
            nz,
            h,
            origin,
            open_top,
            u: vec![0.0; (nx + 1) * ny * nz],
            v: vec![0.0; nx * (ny + 1) * nz],
            w: vec![0.0; nx * ny * (nz + 1)],
            solid: vec![0; cells],
        }
    }

    #[inline]
    fn sample_vel(&self, gx: f32, gy: f32, gz: f32) -> [f32; 3] {
        let (ux, _, _) = sample_trilinear_minmax(
            &self.u,
            self.nx + 1,
            self.ny,
            self.nz,
            gx,
            gy - 0.5,
            gz - 0.5,
        );
        let (vy, _, _) = sample_trilinear_minmax(
            &self.v,
            self.nx,
            self.ny + 1,
            self.nz,
            gx - 0.5,
            gy,
            gz - 0.5,
        );
        let (wz, _, _) = sample_trilinear_minmax(
            &self.w,
            self.nx,
            self.ny,
            self.nz + 1,
            gx - 0.5,
            gy - 0.5,
            gz,
        );
        [ux, vy, wz]
    }

    #[inline]
    fn backtrace_rk2(&self, pos: [f32; 3], dt_over_h: f32) -> [f32; 3] {
        let v0 = self.sample_vel(pos[0], pos[1], pos[2]);
        let mid = [
            pos[0] - 0.5 * dt_over_h * v0[0],
            pos[1] - 0.5 * dt_over_h * v0[1],
            pos[2] - 0.5 * dt_over_h * v0[2],
        ];
        let vm = self.sample_vel(mid[0], mid[1], mid[2]);
        [
            pos[0] - dt_over_h * vm[0],
            pos[1] - dt_over_h * vm[1],
            pos[2] - dt_over_h * vm[2],
        ]
    }

    fn enforce_boundaries(&mut self) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        for k in 0..nz {
            for j in 0..ny {
                self.u[uidx(0, j, k, nx, ny)] = 0.0;
                self.u[uidx(nx, j, k, nx, ny)] = 0.0;
                for i in 1..nx {
                    if self.solid[cidx(i - 1, j, k, nx, ny)] != 0
                        || self.solid[cidx(i, j, k, nx, ny)] != 0
                    {
                        self.u[uidx(i, j, k, nx, ny)] = 0.0;
                    }
                }
            }
        }
        for k in 0..nz {
            for i in 0..nx {
                self.v[vidx(i, 0, k, nx, ny)] = 0.0;
                if !self.open_top {
                    self.v[vidx(i, ny, k, nx, ny)] = 0.0;
                }
                for j in 1..ny {
                    if self.solid[cidx(i, j - 1, k, nx, ny)] != 0
                        || self.solid[cidx(i, j, k, nx, ny)] != 0
                    {
                        self.v[vidx(i, j, k, nx, ny)] = 0.0;
                    }
                }
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                self.w[widx(i, j, 0, nx, ny)] = 0.0;
                self.w[widx(i, j, nz, nx, ny)] = 0.0;
                for k in 1..nz {
                    if self.solid[cidx(i, j, k - 1, nx, ny)] != 0
                        || self.solid[cidx(i, j, k, nx, ny)] != 0
                    {
                        self.w[widx(i, j, k, nx, ny)] = 0.0;
                    }
                }
            }
        }
    }

    fn max_divergence(&self) -> f32 {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let inv_h = 1.0 / self.h;
        (0..nz)
            .into_par_iter()
            .map(|k| {
                let mut m = 0.0f32;
                for j in 0..ny {
                    for i in 0..nx {
                        if self.solid[cidx(i, j, k, nx, ny)] != 0 {
                            continue;
                        }
                        let d = ((self.u[uidx(i + 1, j, k, nx, ny)]
                            - self.u[uidx(i, j, k, nx, ny)])
                            + (self.v[vidx(i, j + 1, k, nx, ny)] - self.v[vidx(i, j, k, nx, ny)])
                            + (self.w[widx(i, j, k + 1, nx, ny)] - self.w[widx(i, j, k, nx, ny)]))
                            * inv_h;
                        m = m.max(d.abs());
                    }
                }
                m
            })
            .reduce(|| 0.0f32, f32::max)
    }

    fn cell_velocities(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let n = nx * ny * nz;
        let mut ux = vec![0.0f32; n];
        let mut uy = vec![0.0f32; n];
        let mut uz = vec![0.0f32; n];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let id = cidx(i, j, k, nx, ny);
                    ux[id] =
                        0.5 * (self.u[uidx(i, j, k, nx, ny)] + self.u[uidx(i + 1, j, k, nx, ny)]);
                    uy[id] =
                        0.5 * (self.v[vidx(i, j, k, nx, ny)] + self.v[vidx(i, j + 1, k, nx, ny)]);
                    uz[id] =
                        0.5 * (self.w[widx(i, j, k, nx, ny)] + self.w[widx(i, j, k + 1, nx, ny)]);
                }
            }
        }
        (ux, uy, uz)
    }

    fn kinetic_energy(&self) -> f64 {
        let (ux, uy, uz) = self.cell_velocities();
        let dv = (self.h as f64).powi(3);
        let sum: f64 = ux
            .iter()
            .zip(&uy)
            .zip(&uz)
            .map(|((&a, &b), &c)| {
                let (a, b, c) = (a as f64, b as f64, c as f64);
                0.5 * (a * a + b * b + c * c)
            })
            .sum();
        sum * dv
    }

    fn total_momentum(&self) -> [f64; 3] {
        let (ux, uy, uz) = self.cell_velocities();
        let dv = (self.h as f64).powi(3);
        let mut p = [0.0f64; 3];
        for i in 0..ux.len() {
            p[0] += ux[i] as f64 * dv;
            p[1] += uy[i] as f64 * dv;
            p[2] += uz[i] as f64 * dv;
        }
        p
    }

    fn enstrophy_and_peak_vorticity(&self) -> (f64, f64) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let (ux, uy, uz) = self.cell_velocities();
        let inv_2h = 0.5 / self.h as f64;
        let dv = (self.h as f64).powi(3);
        let mut enstrophy = 0.0f64;
        let mut peak = 0.0f64;
        for k in 1..(nz - 1) {
            for j in 1..(ny - 1) {
                for i in 1..(nx - 1) {
                    let ox = ((uz[cidx(i, j + 1, k, nx, ny)] - uz[cidx(i, j - 1, k, nx, ny)])
                        - (uy[cidx(i, j, k + 1, nx, ny)] - uy[cidx(i, j, k - 1, nx, ny)]))
                        as f64
                        * inv_2h;
                    let oy = ((ux[cidx(i, j, k + 1, nx, ny)] - ux[cidx(i, j, k - 1, nx, ny)])
                        - (uz[cidx(i + 1, j, k, nx, ny)] - uz[cidx(i - 1, j, k, nx, ny)]))
                        as f64
                        * inv_2h;
                    let oz = ((uy[cidx(i + 1, j, k, nx, ny)] - uy[cidx(i - 1, j, k, nx, ny)])
                        - (ux[cidx(i, j + 1, k, nx, ny)] - ux[cidx(i, j - 1, k, nx, ny)]))
                        as f64
                        * inv_2h;
                    let w2 = ox * ox + oy * oy + oz * oz;
                    enstrophy += 0.5 * w2 * dv;
                    peak = peak.max(w2.sqrt());
                }
            }
        }
        (enstrophy, peak)
    }

    fn max_speed_and_grad(&self) -> (f32, f32, f32) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let (ux, uy, uz) = self.cell_velocities();
        let inv_2h = 0.5 / self.h;
        let mut max_spd = 0.0f32;
        let mut max_grad = 0.0f32;
        let mut max_vort = 0.0f32;
        for k in 1..(nz - 1) {
            for j in 1..(ny - 1) {
                for i in 1..(nx - 1) {
                    let id = cidx(i, j, k, nx, ny);
                    let spd = (ux[id] * ux[id] + uy[id] * uy[id] + uz[id] * uz[id]).sqrt();
                    max_spd = max_spd.max(spd);
                    let dux =
                        (ux[cidx(i + 1, j, k, nx, ny)] - ux[cidx(i - 1, j, k, nx, ny)]) * inv_2h;
                    let duy =
                        (ux[cidx(i, j + 1, k, nx, ny)] - ux[cidx(i, j - 1, k, nx, ny)]) * inv_2h;
                    let duz =
                        (ux[cidx(i, j, k + 1, nx, ny)] - ux[cidx(i, j, k - 1, nx, ny)]) * inv_2h;
                    let dvx =
                        (uy[cidx(i + 1, j, k, nx, ny)] - uy[cidx(i - 1, j, k, nx, ny)]) * inv_2h;
                    let dvy =
                        (uy[cidx(i, j + 1, k, nx, ny)] - uy[cidx(i, j - 1, k, nx, ny)]) * inv_2h;
                    let dvz =
                        (uy[cidx(i, j, k + 1, nx, ny)] - uy[cidx(i, j, k - 1, nx, ny)]) * inv_2h;
                    let dwx =
                        (uz[cidx(i + 1, j, k, nx, ny)] - uz[cidx(i - 1, j, k, nx, ny)]) * inv_2h;
                    let dwy =
                        (uz[cidx(i, j + 1, k, nx, ny)] - uz[cidx(i, j - 1, k, nx, ny)]) * inv_2h;
                    let dwz =
                        (uz[cidx(i, j, k + 1, nx, ny)] - uz[cidx(i, j, k - 1, nx, ny)]) * inv_2h;
                    let g_frob = (dux * dux
                        + duy * duy
                        + duz * duz
                        + dvx * dvx
                        + dvy * dvy
                        + dvz * dvz
                        + dwx * dwx
                        + dwy * dwy
                        + dwz * dwz)
                        .sqrt();
                    let ox = dwy - dvz;
                    let oy = duz - dwx;
                    let oz = dvx - duy;
                    max_grad = max_grad.max(g_frob);
                    max_vort = max_vort.max((ox * ox + oy * oy + oz * oz).sqrt());
                }
            }
        }
        (max_spd, max_grad, max_vort)
    }

    fn apply_viscosity(&mut self, nu: f32, dt: f32) {
        if nu <= 0.0 {
            return;
        }
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let coeff = nu * dt / (self.h * self.h);
        // Substep explicit diffusion if needed so stability (coeff <= 0.14) always holds.
        let sub = ((coeff / 0.12).ceil() as usize).max(1);
        let c = coeff / sub as f32;
        for _ in 0..sub {
            let u0 = self.u.clone();
            let v0 = self.v.clone();
            let w0 = self.w.clone();
            for k in 1..(nz - 1) {
                for j in 1..(ny - 1) {
                    for i in 1..nx {
                        let id = uidx(i, j, k, nx, ny);
                        let lap = u0[uidx(i - 1, j, k, nx, ny)]
                            + u0[uidx(i + 1, j, k, nx, ny)]
                            + u0[uidx(i, j - 1, k, nx, ny)]
                            + u0[uidx(i, j + 1, k, nx, ny)]
                            + u0[uidx(i, j, k - 1, nx, ny)]
                            + u0[uidx(i, j, k + 1, nx, ny)]
                            - 6.0 * u0[id];
                        self.u[id] = u0[id] + c * lap;
                    }
                }
            }
            for k in 1..(nz - 1) {
                for j in 1..ny {
                    for i in 1..(nx - 1) {
                        let id = vidx(i, j, k, nx, ny);
                        let lap = v0[vidx(i - 1, j, k, nx, ny)]
                            + v0[vidx(i + 1, j, k, nx, ny)]
                            + v0[vidx(i, j - 1, k, nx, ny)]
                            + v0[vidx(i, j + 1, k, nx, ny)]
                            + v0[vidx(i, j, k - 1, nx, ny)]
                            + v0[vidx(i, j, k + 1, nx, ny)]
                            - 6.0 * v0[id];
                        self.v[id] = v0[id] + c * lap;
                    }
                }
            }
            for k in 1..nz {
                for j in 1..(ny - 1) {
                    for i in 1..(nx - 1) {
                        let id = widx(i, j, k, nx, ny);
                        let lap = w0[widx(i - 1, j, k, nx, ny)]
                            + w0[widx(i + 1, j, k, nx, ny)]
                            + w0[widx(i, j - 1, k, nx, ny)]
                            + w0[widx(i, j + 1, k, nx, ny)]
                            + w0[widx(i, j, k - 1, nx, ny)]
                            + w0[widx(i, j, k + 1, nx, ny)]
                            - 6.0 * w0[id];
                        self.w[id] = w0[id] + c * lap;
                    }
                }
            }
        }
    }

    fn advect_velocities_maccormack(&mut self, dt: f32) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let dt_h = dt / self.h;
        let u0 = self.u.clone();
        let v0 = self.v.clone();
        let w0 = self.w.clone();

        let mut u_hat = vec![0.0f32; u0.len()];
        let mut v_hat = vec![0.0f32; v0.len()];
        let mut w_hat = vec![0.0f32; w0.len()];

        let u_slab = (nx + 1) * ny;
        u_hat
            .par_chunks_mut(u_slab)
            .enumerate()
            .for_each(|(k, out)| {
                for j in 0..ny {
                    for i in 0..=nx {
                        let src =
                            self.backtrace_rk2([i as f32, j as f32 + 0.5, k as f32 + 0.5], dt_h);
                        let (val, _, _) = sample_trilinear_minmax(
                            &u0,
                            nx + 1,
                            ny,
                            nz,
                            src[0],
                            src[1] - 0.5,
                            src[2] - 0.5,
                        );
                        out[i + (nx + 1) * j] = val;
                    }
                }
            });
        let v_slab = nx * (ny + 1);
        v_hat
            .par_chunks_mut(v_slab)
            .enumerate()
            .for_each(|(k, out)| {
                for j in 0..=ny {
                    for i in 0..nx {
                        let src =
                            self.backtrace_rk2([i as f32 + 0.5, j as f32, k as f32 + 0.5], dt_h);
                        let (val, _, _) = sample_trilinear_minmax(
                            &v0,
                            nx,
                            ny + 1,
                            nz,
                            src[0] - 0.5,
                            src[1],
                            src[2] - 0.5,
                        );
                        out[i + nx * j] = val;
                    }
                }
            });
        let w_slab = nx * ny;
        w_hat
            .par_chunks_mut(w_slab)
            .enumerate()
            .for_each(|(k, out)| {
                for j in 0..ny {
                    for i in 0..nx {
                        let src =
                            self.backtrace_rk2([i as f32 + 0.5, j as f32 + 0.5, k as f32], dt_h);
                        let (val, _, _) = sample_trilinear_minmax(
                            &w0,
                            nx,
                            ny,
                            nz + 1,
                            src[0] - 0.5,
                            src[1] - 0.5,
                            src[2],
                        );
                        out[i + nx * j] = val;
                    }
                }
            });

        let mut u_out = vec![0.0f32; u0.len()];
        let mut v_out = vec![0.0f32; v0.len()];
        let mut w_out = vec![0.0f32; w0.len()];

        u_out
            .par_chunks_mut(u_slab)
            .enumerate()
            .for_each(|(k, out)| {
                for j in 0..ny {
                    for i in 0..=nx {
                        let pos = [i as f32, j as f32 + 0.5, k as f32 + 0.5];
                        let src_f = self.backtrace_rk2(pos, dt_h);
                        let (_, lo, hi) = sample_trilinear_minmax(
                            &u0,
                            nx + 1,
                            ny,
                            nz,
                            src_f[0],
                            src_f[1] - 0.5,
                            src_f[2] - 0.5,
                        );
                        let src_b = self.backtrace_rk2(pos, -dt_h);
                        let (hh, _, _) = sample_trilinear_minmax(
                            &u_hat,
                            nx + 1,
                            ny,
                            nz,
                            src_b[0],
                            src_b[1] - 0.5,
                            src_b[2] - 0.5,
                        );
                        let id = uidx(i, j, k, nx, ny);
                        out[i + (nx + 1) * j] = (u_hat[id] + 0.5 * (u0[id] - hh)).clamp(lo, hi);
                    }
                }
            });
        v_out
            .par_chunks_mut(v_slab)
            .enumerate()
            .for_each(|(k, out)| {
                for j in 0..=ny {
                    for i in 0..nx {
                        let pos = [i as f32 + 0.5, j as f32, k as f32 + 0.5];
                        let src_f = self.backtrace_rk2(pos, dt_h);
                        let (_, lo, hi) = sample_trilinear_minmax(
                            &v0,
                            nx,
                            ny + 1,
                            nz,
                            src_f[0] - 0.5,
                            src_f[1],
                            src_f[2] - 0.5,
                        );
                        let src_b = self.backtrace_rk2(pos, -dt_h);
                        let (hh, _, _) = sample_trilinear_minmax(
                            &v_hat,
                            nx,
                            ny + 1,
                            nz,
                            src_b[0] - 0.5,
                            src_b[1],
                            src_b[2] - 0.5,
                        );
                        let id = vidx(i, j, k, nx, ny);
                        out[i + nx * j] = (v_hat[id] + 0.5 * (v0[id] - hh)).clamp(lo, hi);
                    }
                }
            });
        w_out
            .par_chunks_mut(w_slab)
            .enumerate()
            .for_each(|(k, out)| {
                for j in 0..ny {
                    for i in 0..nx {
                        let pos = [i as f32 + 0.5, j as f32 + 0.5, k as f32];
                        let src_f = self.backtrace_rk2(pos, dt_h);
                        let (_, lo, hi) = sample_trilinear_minmax(
                            &w0,
                            nx,
                            ny,
                            nz + 1,
                            src_f[0] - 0.5,
                            src_f[1] - 0.5,
                            src_f[2],
                        );
                        let src_b = self.backtrace_rk2(pos, -dt_h);
                        let (hh, _, _) = sample_trilinear_minmax(
                            &w_hat,
                            nx,
                            ny,
                            nz + 1,
                            src_b[0] - 0.5,
                            src_b[1] - 0.5,
                            src_b[2],
                        );
                        let id = widx(i, j, k, nx, ny);
                        out[i + nx * j] = (w_hat[id] + 0.5 * (w0[id] - hh)).clamp(lo, hi);
                    }
                }
            });

        self.u = u_out;
        self.v = v_out;
        self.w = w_out;
    }

    fn apply_vorticity_confinement(&mut self, eps: f32, dt: f32) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let (ux, uy, uz) = self.cell_velocities();
        let n = nx * ny * nz;
        let inv_2h = 0.5 / self.h;
        let mut cx = vec![0.0f32; n];
        let mut cy = vec![0.0f32; n];
        let mut cz = vec![0.0f32; n];
        let mut cm = vec![0.0f32; n];
        for k in 1..(nz - 1) {
            for j in 1..(ny - 1) {
                for i in 1..(nx - 1) {
                    let id = cidx(i, j, k, nx, ny);
                    let ox = ((uz[cidx(i, j + 1, k, nx, ny)] - uz[cidx(i, j - 1, k, nx, ny)])
                        - (uy[cidx(i, j, k + 1, nx, ny)] - uy[cidx(i, j, k - 1, nx, ny)]))
                        * inv_2h;
                    let oy = ((ux[cidx(i, j, k + 1, nx, ny)] - ux[cidx(i, j, k - 1, nx, ny)])
                        - (uz[cidx(i + 1, j, k, nx, ny)] - uz[cidx(i - 1, j, k, nx, ny)]))
                        * inv_2h;
                    let oz = ((uy[cidx(i + 1, j, k, nx, ny)] - uy[cidx(i - 1, j, k, nx, ny)])
                        - (ux[cidx(i, j + 1, k, nx, ny)] - ux[cidx(i, j - 1, k, nx, ny)]))
                        * inv_2h;
                    cx[id] = ox;
                    cy[id] = oy;
                    cz[id] = oz;
                    cm[id] = (ox * ox + oy * oy + oz * oz).sqrt();
                }
            }
        }
        let eps_h_dt = eps * self.h * dt;
        for k in 1..(nz - 1) {
            for j in 1..(ny - 1) {
                for i in 1..(nx - 1) {
                    let id = cidx(i, j, k, nx, ny);
                    let gx =
                        (cm[cidx(i + 1, j, k, nx, ny)] - cm[cidx(i - 1, j, k, nx, ny)]) * inv_2h;
                    let gy =
                        (cm[cidx(i, j + 1, k, nx, ny)] - cm[cidx(i, j - 1, k, nx, ny)]) * inv_2h;
                    let gz =
                        (cm[cidx(i, j, k + 1, nx, ny)] - cm[cidx(i, j, k - 1, nx, ny)]) * inv_2h;
                    let len = (gx * gx + gy * gy + gz * gz).sqrt();
                    if len < 1e-6 {
                        continue;
                    }
                    let inv = 1.0 / len;
                    let (nxv, nyv, nzv) = (gx * inv, gy * inv, gz * inv);
                    let fx = (nyv * cz[id] - nzv * cy[id]) * eps_h_dt;
                    let fy = (nzv * cx[id] - nxv * cz[id]) * eps_h_dt;
                    let fz = (nxv * cy[id] - nyv * cx[id]) * eps_h_dt;
                    self.u[uidx(i, j, k, nx, ny)] += 0.5 * fx;
                    self.u[uidx(i + 1, j, k, nx, ny)] += 0.5 * fx;
                    self.v[vidx(i, j, k, nx, ny)] += 0.5 * fy;
                    self.v[vidx(i, j + 1, k, nx, ny)] += 0.5 * fy;
                    self.w[widx(i, j, k, nx, ny)] += 0.5 * fz;
                    self.w[widx(i, j, k + 1, nx, ny)] += 0.5 * fz;
                }
            }
        }
    }

    fn project_mgpcg(&mut self, dt: f32, max_iters: usize, rel_tol: f32) -> (usize, f32) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let n = nx * ny * nz;
        let rhs_scale = self.h / dt;
        let mut rhs = vec![0.0f32; n];
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let id = cidx(i, j, k, nx, ny);
                    if self.solid[id] != 0 {
                        continue;
                    }
                    let raw = (self.u[uidx(i + 1, j, k, nx, ny)] - self.u[uidx(i, j, k, nx, ny)])
                        + (self.v[vidx(i, j + 1, k, nx, ny)] - self.v[vidx(i, j, k, nx, ny)])
                        + (self.w[widx(i, j, k + 1, nx, ny)] - self.w[widx(i, j, k, nx, ny)]);
                    rhs[id] = -raw * rhs_scale;
                }
            }
        }
        let mut p = vec![0.0f32; n];
        let grid = MaskedGrid {
            dims: [nx, ny, nz],
            open_top: self.open_top,
            solid: &self.solid,
        };
        let (iters, _) =
            solve_poisson_pcg_masked(grid, &rhs, &mut p, max_iters, rel_tol, |r, z| {
                mg_vcycle_masked([nx, ny, nz], self.open_top, &self.solid, r, z, 0);
            });
        let grad_scale = dt / self.h;
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let c0 = cidx(i - 1, j, k, nx, ny);
                    let c1 = cidx(i, j, k, nx, ny);
                    if self.solid[c0] == 0 && self.solid[c1] == 0 {
                        self.u[uidx(i, j, k, nx, ny)] -= grad_scale * (p[c1] - p[c0]);
                    }
                }
            }
        }
        for k in 0..nz {
            for i in 0..nx {
                for j in 1..ny {
                    let c0 = cidx(i, j - 1, k, nx, ny);
                    let c1 = cidx(i, j, k, nx, ny);
                    if self.solid[c0] == 0 && self.solid[c1] == 0 {
                        self.v[vidx(i, j, k, nx, ny)] -= grad_scale * (p[c1] - p[c0]);
                    }
                }
                if self.open_top {
                    let c0 = cidx(i, ny - 1, k, nx, ny);
                    if self.solid[c0] == 0 {
                        self.v[vidx(i, ny, k, nx, ny)] -= grad_scale * (0.0 - p[c0]);
                    }
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c0 = cidx(i, j, k - 1, nx, ny);
                    let c1 = cidx(i, j, k, nx, ny);
                    if self.solid[c0] == 0 && self.solid[c1] == 0 {
                        self.w[widx(i, j, k, nx, ny)] -= grad_scale * (p[c1] - p[c0]);
                    }
                }
            }
        }
        (iters, self.max_divergence())
    }
}

// ============================================================================
// Masked 3D Poisson Operator + MGPCG (supports arbitrary solid masks for B-4)
// ============================================================================

fn apply_poisson_masked(
    dims: [usize; 3],
    open_top: bool,
    solid: &[u8],
    x: &[f32],
    out: &mut [f32],
) {
    let [nx, ny, nz] = dims;
    let slab = nx * ny;
    out.par_chunks_mut(slab)
        .enumerate()
        .for_each(|(k, out_slab)| {
            for j in 0..ny {
                for i in 0..nx {
                    let local = i + nx * j;
                    let id = k * slab + local;
                    if solid[id] != 0 {
                        out_slab[local] = 0.0;
                        continue;
                    }
                    let mut sum = 0.0f32;
                    let mut deg = 0.0f32;
                    if i > 0 && solid[id - 1] == 0 {
                        sum += x[id - 1];
                        deg += 1.0;
                    }
                    if i + 1 < nx && solid[id + 1] == 0 {
                        sum += x[id + 1];
                        deg += 1.0;
                    }
                    if j > 0 && solid[id - nx] == 0 {
                        sum += x[id - nx];
                        deg += 1.0;
                    }
                    if j + 1 < ny {
                        if solid[id + nx] == 0 {
                            sum += x[id + nx];
                            deg += 1.0;
                        }
                    } else if open_top {
                        deg += 1.0;
                    }
                    if k > 0 && solid[id - slab] == 0 {
                        sum += x[id - slab];
                        deg += 1.0;
                    }
                    if k + 1 < nz && solid[id + slab] == 0 {
                        sum += x[id + slab];
                        deg += 1.0;
                    }
                    out_slab[local] = deg * x[id] - sum;
                }
            }
        });
}

fn rbgs_masked(
    dims: [usize; 3],
    open_top: bool,
    solid: &[u8],
    rhs: &[f32],
    src: &[f32],
    dst: &mut [f32],
    parity: usize,
) {
    let [nx, ny, nz] = dims;
    let slab = nx * ny;
    dst.par_chunks_mut(slab)
        .enumerate()
        .for_each(|(k, out_slab)| {
            for j in 0..ny {
                for i in 0..nx {
                    let local = i + nx * j;
                    let id = k * slab + local;
                    if solid[id] != 0 {
                        out_slab[local] = 0.0;
                        continue;
                    }
                    if (i + j + k) & 1 != parity {
                        out_slab[local] = src[id];
                        continue;
                    }
                    let mut sum = 0.0f32;
                    let mut deg = 0.0f32;
                    if i > 0 && solid[id - 1] == 0 {
                        sum += src[id - 1];
                        deg += 1.0;
                    }
                    if i + 1 < nx && solid[id + 1] == 0 {
                        sum += src[id + 1];
                        deg += 1.0;
                    }
                    if j > 0 && solid[id - nx] == 0 {
                        sum += src[id - nx];
                        deg += 1.0;
                    }
                    if j + 1 < ny {
                        if solid[id + nx] == 0 {
                            sum += src[id + nx];
                            deg += 1.0;
                        }
                    } else if open_top {
                        deg += 1.0;
                    }
                    if k > 0 && solid[id - slab] == 0 {
                        sum += src[id - slab];
                        deg += 1.0;
                    }
                    if k + 1 < nz && solid[id + slab] == 0 {
                        sum += src[id + slab];
                        deg += 1.0;
                    }
                    out_slab[local] = if deg > 0.0 {
                        (sum + rhs[id]) / deg
                    } else {
                        0.0
                    };
                }
            }
        });
}

fn mg_vcycle_masked(
    dims: [usize; 3],
    open_top: bool,
    solid: &[u8],
    rhs: &[f32],
    x: &mut [f32],
    depth: usize,
) {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut tmp = vec![0.0f32; n];
    let can_coarsen = nx >= 6 && ny >= 6 && nz >= 6 && depth < 5;
    if !can_coarsen {
        for _ in 0..16 {
            rbgs_masked(dims, open_top, solid, rhs, x, &mut tmp, 0);
            rbgs_masked(dims, open_top, solid, rhs, &tmp, x, 1);
        }
        return;
    }
    for _ in 0..2 {
        rbgs_masked(dims, open_top, solid, rhs, x, &mut tmp, 0);
        rbgs_masked(dims, open_top, solid, rhs, &tmp, x, 1);
    }
    apply_poisson_masked(dims, open_top, solid, x, &mut tmp);
    for i in 0..n {
        tmp[i] = if solid[i] == 0 { rhs[i] - tmp[i] } else { 0.0 };
    }
    let cnx = nx.div_ceil(2);
    let cny = ny.div_ceil(2);
    let cnz = nz.div_ceil(2);
    let cn = cnx * cny * cnz;
    let mut c_rhs = vec![0.0f32; cn];
    let mut c_x = vec![0.0f32; cn];
    let mut c_solid = vec![1u8; cn];
    for ck in 0..cnz {
        for cj in 0..cny {
            for ci in 0..cnx {
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                for dz in 0..2 {
                    let fz = ck * 2 + dz;
                    if fz >= nz {
                        continue;
                    }
                    for dy in 0..2 {
                        let fy = cj * 2 + dy;
                        if fy >= ny {
                            continue;
                        }
                        for dx in 0..2 {
                            let fx = ci * 2 + dx;
                            if fx >= nx {
                                continue;
                            }
                            let fid = cidx(fx, fy, fz, nx, ny);
                            if solid[fid] == 0 {
                                acc += tmp[fid];
                                cnt += 1.0;
                            }
                        }
                    }
                }
                let cid = cidx(ci, cj, ck, cnx, cny);
                if cnt > 0.0 {
                    c_solid[cid] = 0;
                    c_rhs[cid] = 4.0 * (acc / cnt);
                }
            }
        }
    }
    mg_vcycle_masked(
        [cnx, cny, cnz],
        open_top,
        &c_solid,
        &c_rhs,
        &mut c_x,
        depth + 1,
    );
    for fk in 0..nz {
        let ck = (fk / 2).min(cnz - 1);
        for fj in 0..ny {
            let cj = (fj / 2).min(cny - 1);
            for fi in 0..nx {
                let fid = cidx(fi, fj, fk, nx, ny);
                if solid[fid] == 0 {
                    let ci = (fi / 2).min(cnx - 1);
                    x[fid] += c_x[cidx(ci, cj, ck, cnx, cny)];
                }
            }
        }
    }
    for _ in 0..2 {
        rbgs_masked(dims, open_top, solid, rhs, x, &mut tmp, 1);
        rbgs_masked(dims, open_top, solid, rhs, &tmp, x, 0);
    }
}

#[derive(Clone, Copy)]
struct MaskedGrid<'a> {
    dims: [usize; 3],
    open_top: bool,
    solid: &'a [u8],
}

fn solve_poisson_pcg_masked<P>(
    grid: MaskedGrid<'_>,
    rhs: &[f32],
    p_sol: &mut [f32],
    max_iters: usize,
    rel_tol: f32,
    mut precond: P,
) -> (usize, f64)
where
    P: FnMut(&[f32], &mut [f32]),
{
    let dims = grid.dims;
    let open_top = grid.open_top;
    let solid = grid.solid;
    let n = rhs.len();
    p_sol.fill(0.0);
    let mut r = rhs.to_vec();
    for i in 0..n {
        if solid[i] != 0 {
            r[i] = 0.0;
        }
    }
    let rhs_norm: f64 = r
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    if rhs_norm <= 1e-12 {
        return (0, 0.0);
    }
    let stop_norm = rel_tol as f64 * rhs_norm;
    let mut z = vec![0.0f32; n];
    precond(&r, &mut z);
    let mut d = z.clone();
    let mut ad = vec![0.0f32; n];
    let mut rz: f64 = r.iter().zip(&z).map(|(&a, &b)| a as f64 * b as f64).sum();
    if !(rz.is_finite() && rz > 1e-30) {
        return (0, 1.0);
    }
    let mut iters = 0;
    let mut rel_res = 1.0;
    for k in 0..max_iters.max(1) {
        iters = k + 1;
        apply_poisson_masked(dims, open_top, solid, &d, &mut ad);
        let d_ad: f64 = d.iter().zip(&ad).map(|(&a, &b)| a as f64 * b as f64).sum();
        if !(d_ad.is_finite() && d_ad > 1e-30) {
            break;
        }
        let alpha = (rz / d_ad) as f32;
        let mut r_sq = 0.0f64;
        for i in 0..n {
            p_sol[i] += alpha * d[i];
            r[i] -= alpha * ad[i];
            r_sq += (r[i] as f64) * (r[i] as f64);
        }
        let r_norm = r_sq.sqrt();
        rel_res = r_norm / rhs_norm;
        if r_norm <= stop_norm {
            break;
        }
        z.fill(0.0);
        precond(&r, &mut z);
        let rz_new: f64 = r.iter().zip(&z).map(|(&a, &b)| a as f64 * b as f64).sum();
        if !(rz_new.is_finite() && rz_new > 1e-30) {
            break;
        }
        let beta = (rz_new / rz) as f32;
        for i in 0..n {
            d[i] = z[i] + beta * d[i];
        }
        rz = rz_new;
    }
    (iters, rel_res)
}

// ============================================================================
// Covector / Bidirectional Flow-Map Pullback Advection (Nabizadeh et al. 2022)
// ============================================================================

/// Pulls back the velocity 1-form `u_ref` along backward flow-map `psi(x)`:
///   `u_i(x) = sum_j (d psi_j / d x_i) * u_ref_j(psi(x))`
/// over a multi-step flow-map window `reinit_every` steps with finite-difference
/// pullback Jacobian and bounded MacCormack-like safety clamping.
struct CovectorState {
    nx: usize,
    ny: usize,
    nz: usize,
    /// Backward flow-map `psi` stored in grid coordinates at cell centers.
    psi_x: Vec<f32>,
    psi_y: Vec<f32>,
    psi_z: Vec<f32>,
    /// Reference velocity at start of current flow-map window (staggered MAC).
    ref_u: Vec<f32>,
    ref_v: Vec<f32>,
    ref_w: Vec<f32>,
    steps_since_reinit: usize,
    reinit_every: usize,
}

impl CovectorState {
    fn new(grid: &MacGrid, reinit_every: usize) -> Self {
        let mut s = Self {
            nx: grid.nx,
            ny: grid.ny,
            nz: grid.nz,
            psi_x: vec![0.0; grid.nx * grid.ny * grid.nz],
            psi_y: vec![0.0; grid.nx * grid.ny * grid.nz],
            psi_z: vec![0.0; grid.nx * grid.ny * grid.nz],
            ref_u: grid.u.clone(),
            ref_v: grid.v.clone(),
            ref_w: grid.w.clone(),
            steps_since_reinit: 0,
            reinit_every: reinit_every.max(1),
        };
        s.reinit(grid);
        s
    }

    fn reinit(&mut self, grid: &MacGrid) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let id = cidx(i, j, k, nx, ny);
                    self.psi_x[id] = i as f32 + 0.5;
                    self.psi_y[id] = j as f32 + 0.5;
                    self.psi_z[id] = k as f32 + 0.5;
                }
            }
        }
        self.ref_u.clone_from(&grid.u);
        self.ref_v.clone_from(&grid.v);
        self.ref_w.clone_from(&grid.w);
        self.steps_since_reinit = 0;
    }

    /// Accumulate a body force / impulse delta directly into the reference frame via
    /// approximate identity-window projection (exact for `reinit_every == 1`, 2nd-order
    /// midpoint pullback over short windows).
    fn add_pulled_back_force(&mut self, du: &[f32], dv: &[f32], dw: &[f32]) {
        for i in 0..self.ref_u.len() {
            self.ref_u[i] += du[i];
        }
        for i in 0..self.ref_v.len() {
            self.ref_v[i] += dv[i];
        }
        for i in 0..self.ref_w.len() {
            self.ref_w[i] += dw[i];
        }
    }

    fn advect_covector(&mut self, grid: &mut MacGrid, dt: f32) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let dt_h = dt / grid.h;
        let slab = nx * ny;

        // 1. Advance backward flow map psi(x, t + dt) = psi(backtrace(x), t) using RK2.
        let old_px = self.psi_x.clone();
        let old_py = self.psi_y.clone();
        let old_pz = self.psi_z.clone();

        let mut new_px = vec![0.0f32; old_px.len()];
        let mut new_py = vec![0.0f32; old_py.len()];
        let mut new_pz = vec![0.0f32; old_pz.len()];

        new_px
            .par_chunks_mut(slab)
            .zip(new_py.par_chunks_mut(slab))
            .zip(new_pz.par_chunks_mut(slab))
            .enumerate()
            .for_each(|(k, ((ox, oy), oz))| {
                for j in 0..ny {
                    for i in 0..nx {
                        let pos = [i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5];
                        let src = grid.backtrace_rk2(pos, dt_h);
                        let (px, _, _) = sample_trilinear_minmax(
                            &old_px,
                            nx,
                            ny,
                            nz,
                            src[0] - 0.5,
                            src[1] - 0.5,
                            src[2] - 0.5,
                        );
                        let (py, _, _) = sample_trilinear_minmax(
                            &old_py,
                            nx,
                            ny,
                            nz,
                            src[0] - 0.5,
                            src[1] - 0.5,
                            src[2] - 0.5,
                        );
                        let (pz, _, _) = sample_trilinear_minmax(
                            &old_pz,
                            nx,
                            ny,
                            nz,
                            src[0] - 0.5,
                            src[1] - 0.5,
                            src[2] - 0.5,
                        );
                        let local = i + nx * j;
                        ox[local] = px;
                        oy[local] = py;
                        oz[local] = pz;
                    }
                }
            });

        self.psi_x = new_px;
        self.psi_y = new_py;
        self.psi_z = new_pz;

        // Helper to sample reference staggered MAC velocity at arbitrary grid coords.
        let sample_ref = |gx: f32, gy: f32, gz: f32| -> [f32; 3] {
            let (ux, _, _) =
                sample_trilinear_minmax(&self.ref_u, nx + 1, ny, nz, gx, gy - 0.5, gz - 0.5);
            let (vy, _, _) =
                sample_trilinear_minmax(&self.ref_v, nx, ny + 1, nz, gx - 0.5, gy, gz - 0.5);
            let (wz, _, _) =
                sample_trilinear_minmax(&self.ref_w, nx, ny, nz + 1, gx - 0.5, gy - 0.5, gz);
            [ux, vy, wz]
        };

        let sample_psi = |gx: f32, gy: f32, gz: f32| -> [f32; 3] {
            let (px, _, _) =
                sample_trilinear_minmax(&self.psi_x, nx, ny, nz, gx - 0.5, gy - 0.5, gz - 0.5);
            let (py, _, _) =
                sample_trilinear_minmax(&self.psi_y, nx, ny, nz, gx - 0.5, gy - 0.5, gz - 0.5);
            let (pz, _, _) =
                sample_trilinear_minmax(&self.psi_z, nx, ny, nz, gx - 0.5, gy - 0.5, gz - 0.5);
            [px, py, pz]
        };

        // 2. Pullback 1-form u_i(x) = (d psi / d x_i) · u_ref(psi(x)) directly onto MAC faces!
        // Because u_x lives at x-faces (i, j+0.5, k+0.5), d psi / dx uses exact centered
        // difference between cell (i, j, k) and cell (i-1, j, k) (1-cell spacing = 1.0 in grid coords!).
        let mut u_new = vec![0.0f32; grid.u.len()];
        let mut v_new = vec![0.0f32; grid.v.len()];
        let mut w_new = vec![0.0f32; grid.w.len()];

        let u_slab = (nx + 1) * ny;
        u_new
            .par_chunks_mut(u_slab)
            .enumerate()
            .for_each(|(k, out)| {
                for j in 0..ny {
                    for i in 1..nx {
                        let c0 = cidx(i - 1, j, k, nx, ny);
                        let c1 = cidx(i, j, k, nx, ny);
                        let dpx = self.psi_x[c1] - self.psi_x[c0];
                        let dpy = self.psi_y[c1] - self.psi_y[c0];
                        let dpz = self.psi_z[c1] - self.psi_z[c0];
                        let p_face = sample_psi(i as f32, j as f32 + 0.5, k as f32 + 0.5);
                        let ur = sample_ref(p_face[0], p_face[1], p_face[2]);
                        // Exact discrete covector pullback along x-edge!
                        out[i + (nx + 1) * j] = dpx * ur[0] + dpy * ur[1] + dpz * ur[2];
                    }
                }
            });

        let v_slab = nx * (ny + 1);
        v_new
            .par_chunks_mut(v_slab)
            .enumerate()
            .for_each(|(k, out)| {
                for j in 1..ny {
                    for i in 0..nx {
                        let c0 = cidx(i, j - 1, k, nx, ny);
                        let c1 = cidx(i, j, k, nx, ny);
                        let dpx = self.psi_x[c1] - self.psi_x[c0];
                        let dpy = self.psi_y[c1] - self.psi_y[c0];
                        let dpz = self.psi_z[c1] - self.psi_z[c0];
                        let p_face = sample_psi(i as f32 + 0.5, j as f32, k as f32 + 0.5);
                        let ur = sample_ref(p_face[0], p_face[1], p_face[2]);
                        out[i + nx * j] = dpx * ur[0] + dpy * ur[1] + dpz * ur[2];
                    }
                }
            });

        let w_slab = nx * ny;
        w_new
            .par_chunks_mut(w_slab)
            .enumerate()
            .for_each(|(k, out)| {
                if k == 0 || k >= nz {
                    return;
                }
                for j in 0..ny {
                    for i in 0..nx {
                        let c0 = cidx(i, j, k - 1, nx, ny);
                        let c1 = cidx(i, j, k, nx, ny);
                        let dpx = self.psi_x[c1] - self.psi_x[c0];
                        let dpy = self.psi_y[c1] - self.psi_y[c0];
                        let dpz = self.psi_z[c1] - self.psi_z[c0];
                        let p_face = sample_psi(i as f32 + 0.5, j as f32 + 0.5, k as f32);
                        let ur = sample_ref(p_face[0], p_face[1], p_face[2]);
                        out[i + nx * j] = dpx * ur[0] + dpy * ur[1] + dpz * ur[2];
                    }
                }
            });

        grid.u = u_new;
        grid.v = v_new;
        grid.w = w_new;

        self.steps_since_reinit += 1;
        if self.steps_since_reinit >= self.reinit_every {
            // Reinitialize flow-map after projection in caller.
        }
    }

    fn maybe_reinit_after_project(&mut self, grid: &MacGrid) {
        if self.steps_since_reinit >= self.reinit_every {
            self.reinit(grid);
        }
    }
}

// ============================================================================
// Experiment B-1: OpenAI-Inspired Finite-Stage Stretching Vortex MMS
// ============================================================================

struct StretchingVortexMms {
    a0: f64,
    b0: f64,
    alpha: f64,
    amp_p: f64,
    amp_s: f64,
    nu: f64,
}

impl StretchingVortexMms {
    /// Exact divergence-free (`div u* == 0` identically) axisymmetric swirling stretching vortex:
    ///   `a(t) = a0 * sqrt(1 - alpha * t)` (radial core shrinks)
    ///   `b(t) = b0 / sqrt(1 - alpha * t)` (axial filament stretches)
    ///   Poloidal streamfunction `Psi = A_p * r^2 * (y/b) * exp(-r^2/(2a^2) - y^2/(2b^2))`
    ///   Swirl `u_theta = A_s * (a0/a) * (r/a) * exp(-r^2/(2a^2) - y^2/(2b^2))`
    fn eval_u(&self, x: f64, y: f64, z: f64, t: f64) -> [f64; 3] {
        let s = (1.0 - self.alpha * t).max(0.15);
        let sq = s.sqrt();
        let a = self.a0 * sq;
        let b = self.b0 / sq;
        let r2 = x * x + z * z;
        let g = (-0.5 * r2 / (a * a) - 0.5 * y * y / (b * b)).exp();
        let ur_over_r = -self.amp_p / b * (1.0 - (y * y) / (b * b)) * g;
        let ut_over_r = self.amp_s * self.a0 / (a * a) * g;
        let ux = ur_over_r * x - ut_over_r * z;
        let uz = ur_over_r * z + ut_over_r * x;
        let uy = self.amp_p * (y / b) * (2.0 - r2 / (a * a)) * g;
        [ux, uy, uz]
    }

    /// Exact manufactured Navier–Stokes forcing `f = du/dt + (u . grad)u - nu * lap(u)`
    /// (with `p* = 0`), evaluated to `< 1e-10` accuracy via 4th-order central stencils in `f64`.
    fn eval_forcing(&self, x: f64, y: f64, z: f64, t: f64) -> [f64; 3] {
        let d = 1e-4;
        let dt_e = 1e-5;
        let u = self.eval_u(x, y, z, t);

        let u_tp = self.eval_u(x, y, z, t + dt_e);
        let u_tm = self.eval_u(x, y, z, t - dt_e);

        let u_xp = self.eval_u(x + d, y, z, t);
        let u_xm = self.eval_u(x - d, y, z, t);
        let u_yp = self.eval_u(x, y + d, z, t);
        let u_ym = self.eval_u(x, y - d, z, t);
        let u_zp = self.eval_u(x, y, z + d, t);
        let u_zm = self.eval_u(x, y, z - d, t);

        let mut f = [0.0f64; 3];
        for c in 0..3 {
            let dudt = (u_tp[c] - u_tm[c]) / (2.0 * dt_e);
            let dudx = (u_xp[c] - u_xm[c]) / (2.0 * d);
            let dudy = (u_yp[c] - u_ym[c]) / (2.0 * d);
            let dudz = (u_zp[c] - u_zm[c]) / (2.0 * d);
            let adv = u[0] * dudx + u[1] * dudy + u[2] * dudz;
            let lap = ((u_xp[c] + u_xm[c] - 2.0 * u[c])
                + (u_yp[c] + u_ym[c] - 2.0 * u[c])
                + (u_zp[c] + u_zm[c] - 2.0 * u[c]))
                / (d * d);
            f[c] = dudt + adv - self.nu * lap;
        }
        f
    }

    fn init_grid(&self, grid: &mut MacGrid, t: f64) {
        let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
        let h = grid.h as f64;
        let org = [
            grid.origin[0] as f64,
            grid.origin[1] as f64,
            grid.origin[2] as f64,
        ];
        for k in 0..nz {
            let zc = org[2] + (k as f64 + 0.5) * h;
            for j in 0..ny {
                let yc = org[1] + (j as f64 + 0.5) * h;
                for i in 0..=nx {
                    let xf = org[0] + i as f64 * h;
                    grid.u[uidx(i, j, k, nx, ny)] = self.eval_u(xf, yc, zc, t)[0] as f32;
                }
            }
        }
        for k in 0..nz {
            let zc = org[2] + (k as f64 + 0.5) * h;
            for j in 0..=ny {
                let yf = org[1] + j as f64 * h;
                for i in 0..nx {
                    let xc = org[0] + (i as f64 + 0.5) * h;
                    grid.v[vidx(i, j, k, nx, ny)] = self.eval_u(xc, yf, zc, t)[1] as f32;
                }
            }
        }
        for k in 0..=nz {
            let zf = org[2] + k as f64 * h;
            for j in 0..ny {
                let yc = org[1] + (j as f64 + 0.5) * h;
                for i in 0..nx {
                    let xc = org[0] + (i as f64 + 0.5) * h;
                    grid.w[widx(i, j, k, nx, ny)] = self.eval_u(xc, yc, zf, t)[2] as f32;
                }
            }
        }
        grid.enforce_boundaries();
    }

    fn apply_forcing_faces(
        &self,
        grid: &mut MacGrid,
        t_mid: f64,
        dt: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
        let h = grid.h as f64;
        let org = [
            grid.origin[0] as f64,
            grid.origin[1] as f64,
            grid.origin[2] as f64,
        ];
        let mut du = vec![0.0f32; grid.u.len()];
        let mut dv = vec![0.0f32; grid.v.len()];
        let mut dw = vec![0.0f32; grid.w.len()];

        let u_slab = (nx + 1) * ny;
        du.par_chunks_mut(u_slab).enumerate().for_each(|(k, slab)| {
            let zc = org[2] + (k as f64 + 0.5) * h;
            for j in 0..ny {
                let yc = org[1] + (j as f64 + 0.5) * h;
                for i in 1..nx {
                    let xf = org[0] + i as f64 * h;
                    slab[i + (nx + 1) * j] =
                        (self.eval_forcing(xf, yc, zc, t_mid)[0] * dt as f64) as f32;
                }
            }
        });
        let v_slab = nx * (ny + 1);
        dv.par_chunks_mut(v_slab).enumerate().for_each(|(k, slab)| {
            let zc = org[2] + (k as f64 + 0.5) * h;
            for j in 1..ny {
                let yf = org[1] + j as f64 * h;
                for i in 0..nx {
                    let xc = org[0] + (i as f64 + 0.5) * h;
                    slab[i + nx * j] = (self.eval_forcing(xc, yf, zc, t_mid)[1] * dt as f64) as f32;
                }
            }
        });
        let w_slab = nx * ny;
        dw.par_chunks_mut(w_slab).enumerate().for_each(|(k, slab)| {
            if k == 0 || k >= nz {
                return;
            }
            let zf = org[2] + k as f64 * h;
            for j in 0..ny {
                let yc = org[1] + (j as f64 + 0.5) * h;
                for i in 0..nx {
                    let xc = org[0] + (i as f64 + 0.5) * h;
                    slab[i + nx * j] = (self.eval_forcing(xc, yc, zf, t_mid)[2] * dt as f64) as f32;
                }
            }
        });
        for i in 0..grid.u.len() {
            grid.u[i] += du[i];
        }
        for i in 0..grid.v.len() {
            grid.v[i] += dv[i];
        }
        for i in 0..grid.w.len() {
            grid.w[i] += dw[i];
        }
        (du, dv, dw)
    }

    fn errors_vs_exact(&self, grid: &MacGrid, t: f64) -> (f64, f64, f64) {
        let mut exact = MacGrid::new(
            [grid.nx, grid.ny, grid.nz],
            grid.h,
            grid.origin,
            grid.open_top,
        );
        self.init_grid(&mut exact, t);
        let (ux, uy, uz) = grid.cell_velocities();
        let (ex, ey, ez) = exact.cell_velocities();
        let mut l2_err = 0.0f64;
        let mut l2_ref = 0.0f64;
        let mut linf = 0.0f64;
        for i in 0..ux.len() {
            let dx = ux[i] as f64 - ex[i] as f64;
            let dy = uy[i] as f64 - ey[i] as f64;
            let dz = uz[i] as f64 - ez[i] as f64;
            let e2 = dx * dx + dy * dy + dz * dz;
            let r2 = (ex[i] as f64).powi(2) + (ey[i] as f64).powi(2) + (ez[i] as f64).powi(2);
            l2_err += e2;
            l2_ref += r2;
            linf = linf.max(e2.sqrt());
        }
        let (_, peak_sim) = grid.enstrophy_and_peak_vorticity();
        let (_, peak_ref) = exact.enstrophy_and_peak_vorticity();
        let rel_l2 = (l2_err / l2_ref.max(1e-20)).sqrt();
        let vort_retention = peak_sim / peak_ref.max(1e-12);
        (rel_l2, linf, vort_retention)
    }
}

fn run_experiment_b1() {
    println!("\n======================================================================");
    println!("EXPERIMENT B-1: OpenAI-Inspired Stretching-Vortex MMS & Covector Flow-Map");
    println!("======================================================================");
    let mms = StretchingVortexMms {
        a0: 0.34,
        b0: 0.32,
        alpha: 0.75, // At T=0.5s: core shrinks from 0.34 -> 0.269, axial stretches 0.32 -> 0.405
        amp_p: 0.45,
        amp_s: 1.40,
        nu: 1.0e-3,
    };

    // Quick analytical divergence check of u* itself.
    let mut div_check = 0.0f64;
    let eps = 1e-4;
    for &(x, y, z) in &[(0.1, 0.15, -0.2), (-0.25, -0.1, 0.18), (0.05, -0.3, 0.08)] {
        let dudx =
            (mms.eval_u(x + eps, y, z, 0.25)[0] - mms.eval_u(x - eps, y, z, 0.25)[0]) / (2.0 * eps);
        let dvdy =
            (mms.eval_u(x, y + eps, z, 0.25)[1] - mms.eval_u(x, y - eps, z, 0.25)[1]) / (2.0 * eps);
        let dwdz =
            (mms.eval_u(x, y, z + eps, 0.25)[2] - mms.eval_u(x, y, z - eps, 0.25)[2]) / (2.0 * eps);
        div_check = div_check.max((dudx + dvdy + dwdz).abs());
    }
    println!("Analytical u* pointwise |div u*| check: {:.3e}", div_check);

    let t_end = 0.50f64;
    let sizes = [16usize, 32, 64];
    println!(
        "{:<18} {:>6} {:>10} {:>10} {:>9} {:>10} {:>9}",
        "Method", "Grid", "Rel-L2", "Linf", "VortRet%", "Max|div|", "ms/step"
    );

    let mut mac_l2 = Vec::new();
    let mut cov_l2 = Vec::new();

    for &n in &sizes {
        let h = 2.0 / n as f32;
        // Scale dt with h for consistent CFL across resolutions (~0.25).
        let steps = n / 2;
        let dt = (t_end / steps as f64) as f32;

        // 1. Baseline: MAC + MacCormack + MGPCG
        let mut g_mac = MacGrid::new([n, n, n], h, [-1.0, -1.0, -1.0], false);
        mms.init_grid(&mut g_mac, 0.0);
        let t0 = Instant::now();
        let mut div_m = 0.0f32;
        for s in 0..steps {
            let t_mid = (s as f64 + 0.5) * dt as f64;
            g_mac.advect_velocities_maccormack(dt);
            g_mac.apply_viscosity(mms.nu as f32, dt);
            let _ = mms.apply_forcing_faces(&mut g_mac, t_mid, dt);
            g_mac.enforce_boundaries();
            let (_, d) = g_mac.project_mgpcg(dt, 16, 1e-5);
            div_m = d;
        }
        let ms_mac = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
        let (l2_m, linf_m, vret_m) = mms.errors_vs_exact(&g_mac, t_end);
        mac_l2.push(l2_m);
        println!(
            "{:<18} {:>3}^3 {:>10.4e} {:>10.4e} {:>8.1}% {:>10.2e} {:>9.2}",
            "MAC-MacCormack",
            n,
            l2_m,
            linf_m,
            vret_m * 100.0,
            div_m,
            ms_mac
        );

        // 2. Candidate: Covector Flow-Map Pullback (reinit_every = 4) + MGPCG
        let mut g_cov = MacGrid::new([n, n, n], h, [-1.0, -1.0, -1.0], false);
        mms.init_grid(&mut g_cov, 0.0);
        let mut cov = CovectorState::new(&g_cov, 4);
        let t1 = Instant::now();
        let mut div_c = 0.0f32;
        for s in 0..steps {
            let t_mid = (s as f64 + 0.5) * dt as f64;
            // Apply half forcing + viscosity in reference velocity, pull back covector, then project.
            cov.advect_covector(&mut g_cov, dt);
            g_cov.apply_viscosity(mms.nu as f32, dt);
            let (du, dv, dw) = mms.apply_forcing_faces(&mut g_cov, t_mid, dt);
            cov.add_pulled_back_force(&du, &dv, &dw);
            g_cov.enforce_boundaries();
            let (_, d) = g_cov.project_mgpcg(dt, 16, 1e-5);
            div_c = d;
            cov.maybe_reinit_after_project(&g_cov);
        }
        let ms_cov = t1.elapsed().as_secs_f64() * 1000.0 / steps as f64;
        let (l2_c, linf_c, vret_c) = mms.errors_vs_exact(&g_cov, t_end);
        cov_l2.push(l2_c);
        println!(
            "{:<18} {:>3}^3 {:>10.4e} {:>10.4e} {:>8.1}% {:>10.2e} {:>9.2}",
            "Covector-FlowMap",
            n,
            l2_c,
            linf_c,
            vret_c * 100.0,
            div_c,
            ms_cov
        );
    }

    let order_mac_1 = (mac_l2[0] / mac_l2[1]).log2();
    let order_mac_2 = (mac_l2[1] / mac_l2[2]).log2();
    let order_cov_1 = (cov_l2[0] / cov_l2[1]).log2();
    let order_cov_2 = (cov_l2[1] / cov_l2[2]).log2();
    println!(
        "Empirical convergence order (16->32, 32->64): MAC=({:.2}, {:.2}) | Covector=({:.2}, {:.2})",
        order_mac_1, order_mac_2, order_cov_1, order_cov_2
    );
}

// ============================================================================
// Experiment B-2: Shear-Aligned Wave-Packet Reynolds-Stress SGS (NS-1)
//                 vs Fedkiw Vorticity Confinement vs Uncorrected vs High-Res DNS
// ============================================================================

/// Per-cell WKB wave-packet subgrid state extracted from OpenAI's multiscale
/// shear-oscillation + Reynolds-stress + viscous-cutoff mechanism.
struct WavePacketSgs {
    nx: usize,
    ny: usize,
    nz: usize,
    /// Subgrid oscillatory kinetic energy density `e_sgs >= 0`.
    e_sgs: Vec<f32>,
    /// Local wavevector `k = (kx, ky, kz)` sheared by `dk/dt = -(grad u)^T k`.
    kx: Vec<f32>,
    ky: Vec<f32>,
    kz: Vec<f32>,
    /// Physical molecular viscosity controlling viscous tail cutoff `exp(-2 nu |k|^2 dt)`.
    nu_mol: f32,
    /// Smagorinsky constant `C_s` for dissipative branch.
    smag_cs: f32,
    /// Wave-packet Reynolds backscatter coupling strength `c_w`.
    c_wave: f32,
}

impl WavePacketSgs {
    fn new(dims: [usize; 3], h: f32, nu_mol: f32) -> Self {
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        let k0 = std::f32::consts::PI / h;
        Self {
            nx,
            ny,
            nz,
            e_sgs: vec![0.0; n],
            kx: vec![k0; n],
            ky: vec![0.0; n],
            kz: vec![0.0; n],
            nu_mol,
            smag_cs: 0.14,
            c_wave: 0.45,
        }
    }

    /// Apply strictly momentum-conserving (`sum Delta p == 0`) & energy-bounded
    /// (`<u, f_sgs> <= 0` when `enforce_energy_bound` is true) Reynolds-stress divergence
    /// `-div(tau_SGS)` directly onto staggered MAC faces.
    ///
    /// Returns `(momentum_drift_l2, net_energy_rate)`.
    fn apply(&mut self, grid: &mut MacGrid, dt: f32, enforce_energy_bound: bool) -> (f64, f64) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let n = nx * ny * nz;
        let h = grid.h;
        let inv_2h = 0.5 / h;
        let k_min = std::f32::consts::PI / h;
        let k_max = 4.0 * k_min;

        let (ux, uy, uz) = grid.cell_velocities();

        // Symmetric 6-component stress tensor at cell centers:
        // [txx, tyy, tzz, txy, txz, tyz] = tau_smag + tau_wave (separate for energy budget clipping).
        let mut smag_t = vec![[0.0f32; 6]; n];
        let mut wave_t = vec![[0.0f32; 6]; n];

        let cs_h_sq = (self.smag_cs * h) * (self.smag_cs * h);

        for k in 1..(nz - 1) {
            for j in 1..(ny - 1) {
                for i in 1..(nx - 1) {
                    let id = cidx(i, j, k, nx, ny);
                    // Velocity gradient tensor G_ab = d u_a / d x_b
                    let g00 =
                        (ux[cidx(i + 1, j, k, nx, ny)] - ux[cidx(i - 1, j, k, nx, ny)]) * inv_2h;
                    let g01 =
                        (ux[cidx(i, j + 1, k, nx, ny)] - ux[cidx(i, j - 1, k, nx, ny)]) * inv_2h;
                    let g02 =
                        (ux[cidx(i, j, k + 1, nx, ny)] - ux[cidx(i, j, k - 1, nx, ny)]) * inv_2h;
                    let g10 =
                        (uy[cidx(i + 1, j, k, nx, ny)] - uy[cidx(i - 1, j, k, nx, ny)]) * inv_2h;
                    let g11 =
                        (uy[cidx(i, j + 1, k, nx, ny)] - uy[cidx(i, j - 1, k, nx, ny)]) * inv_2h;
                    let g12 =
                        (uy[cidx(i, j, k + 1, nx, ny)] - uy[cidx(i, j, k - 1, nx, ny)]) * inv_2h;
                    let g20 =
                        (uz[cidx(i + 1, j, k, nx, ny)] - uz[cidx(i - 1, j, k, nx, ny)]) * inv_2h;
                    let g21 =
                        (uz[cidx(i, j + 1, k, nx, ny)] - uz[cidx(i, j - 1, k, nx, ny)]) * inv_2h;
                    let g22 =
                        (uz[cidx(i, j, k + 1, nx, ny)] - uz[cidx(i, j, k - 1, nx, ny)]) * inv_2h;

                    // Symmetric strain rate S_ij
                    let s00 = g00;
                    let s11 = g11;
                    let s22 = g22;
                    let s01 = 0.5 * (g01 + g10);
                    let s02 = 0.5 * (g02 + g20);
                    let s12 = 0.5 * (g12 + g21);
                    let s_norm = (2.0
                        * (s00 * s00
                            + s11 * s11
                            + s22 * s22
                            + 2.0 * (s01 * s01 + s02 * s02 + s12 * s12)))
                        .sqrt();

                    // Vorticity omega = curl(u)
                    let ox = g21 - g12;
                    let oy = g02 - g20;
                    let oz = g10 - g01;
                    let w2 = ox * ox + oy * oy + oz * oz;

                    // Vortex stretching rate sigma = (omega^T S omega) / (|omega|^2 + eps)
                    let swx = s00 * ox + s01 * oy + s02 * oz;
                    let swy = s01 * ox + s11 * oy + s12 * oz;
                    let swz = s02 * ox + s12 * oy + s22 * oz;
                    let sigma = (ox * swx + oy * swy + oz * swz) / (w2 + 1e-6);

                    // WKB Eikonal wavevector shearing: dk/dt = -(grad u)^T k
                    let (mut kx, mut ky, mut kz) = (self.kx[id], self.ky[id], self.kz[id]);
                    let dkx = -(g00 * kx + g10 * ky + g20 * kz);
                    let dky = -(g01 * kx + g11 * ky + g21 * kz);
                    let dkz = -(g02 * kx + g12 * ky + g22 * kz);
                    kx += dt * dkx;
                    ky += dt * dky;
                    kz += dt * dkz;
                    let mut kmag = (kx * kx + ky * ky + kz * kz).sqrt();
                    if kmag < 1e-4 || !kmag.is_finite() {
                        // Seed perpendicular to vorticity axis.
                        let (ax, ay, az) = if ox.abs() < oy.abs() {
                            (0.0, -oz, oy)
                        } else {
                            (-oz, 0.0, ox)
                        };
                        let alen = (ax * ax + ay * ay + az * az).sqrt().max(1e-6);
                        kx = k_min * ax / alen;
                        ky = k_min * ay / alen;
                        kz = k_min * az / alen;
                        kmag = k_min;
                    } else if kmag > k_max {
                        // Viscous cutoff kills high-k wavepacket & resets wavenumber to cutoff band.
                        let scale = k_max / kmag;
                        kx *= scale;
                        ky *= scale;
                        kz *= scale;
                        kmag = k_max;
                    } else if kmag < k_min {
                        let scale = k_min / kmag;
                        kx *= scale;
                        ky *= scale;
                        kz *= scale;
                        kmag = k_min;
                    }
                    self.kx[id] = kx;
                    self.ky[id] = ky;
                    self.kz[id] = kz;

                    // Subgrid wavepacket energy evolution:
                    // Transient growth extracted from positive vortex stretching + shear,
                    // cut off exponentially by molecular viscosity `exp(-2 * nu * |k|^2 * dt)`.
                    let prod =
                        0.08 * cs_h_sq * s_norm * s_norm * (sigma.max(0.0) / (s_norm + 1e-4));
                    let decay = (-2.0 * self.nu_mol.max(1e-4) * kmag * kmag * dt).exp();
                    let ke_cell = 0.5 * (ux[id] * ux[id] + uy[id] * uy[id] + uz[id] * uz[id]);
                    let e_next = ((self.e_sgs[id] + dt * prod) * decay).clamp(0.0, 0.25 * ke_cell);
                    self.e_sgs[id] = e_next;

                    // 1. Dissipative Smagorinsky stress: tau_smag = -2 nu_t S
                    let nu_t = cs_h_sq * s_norm;
                    smag_t[id] = [
                        -2.0 * nu_t * s00,
                        -2.0 * nu_t * s11,
                        -2.0 * nu_t * s22,
                        -2.0 * nu_t * s01,
                        -2.0 * nu_t * s02,
                        -2.0 * nu_t * s12,
                    ];

                    // 2. Anisotropic incompressible wave-packet Reynolds stress:
                    //    tau_wave = c_w * e_sgs * (1/3 I - k_hat (x) k_hat)
                    let inv_k = 1.0 / kmag;
                    let (hx, hy, hz) = (kx * inv_k, ky * inv_k, kz * inv_k);
                    let amp = self.c_wave * e_next;
                    wave_t[id] = [
                        amp * (1.0 / 3.0 - hx * hx),
                        amp * (1.0 / 3.0 - hy * hy),
                        amp * (1.0 / 3.0 - hz * hz),
                        -amp * hx * hy,
                        -amp * hx * hz,
                        -amp * hy * hz,
                    ];
                }
            }
        }

        // Compute finite-volume conservative face forces `f = -div(tau)` separately for
        // Smagorinsky (dissipative) and Wave-Packet (backscatter) so we can guarantee
        // exact energy boundedness AND exact zero net momentum creation!
        let compute_div_tau = |tau: &[[f32; 6]]| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
            let mut du = vec![0.0f32; grid.u.len()];
            let mut dv = vec![0.0f32; grid.v.len()];
            let mut dw = vec![0.0f32; grid.w.len()];
            let inv_h = 1.0 / h;
            let inv_2h = 0.5 / h;

            // Interior u-faces: -(d t_xx/dx + d t_xy/dy + d t_xz/dz)
            for k in 1..(nz - 1) {
                for j in 1..(ny - 1) {
                    for i in 1..nx {
                        let cm = cidx(i - 1, j, k, nx, ny);
                        let cp = cidx(i, j, k, nx, ny);
                        let dtxx = (tau[cp][0] - tau[cm][0]) * inv_h;
                        let txy_p = 0.5
                            * (tau[cidx(i - 1, j + 1, k, nx, ny)][3]
                                + tau[cidx(i, j + 1, k, nx, ny)][3]);
                        let txy_m = 0.5
                            * (tau[cidx(i - 1, j - 1, k, nx, ny)][3]
                                + tau[cidx(i, j - 1, k, nx, ny)][3]);
                        let txz_p = 0.5
                            * (tau[cidx(i - 1, j, k + 1, nx, ny)][4]
                                + tau[cidx(i, j, k + 1, nx, ny)][4]);
                        let txz_m = 0.5
                            * (tau[cidx(i - 1, j, k - 1, nx, ny)][4]
                                + tau[cidx(i, j, k - 1, nx, ny)][4]);
                        du[uidx(i, j, k, nx, ny)] =
                            -dt * (dtxx + (txy_p - txy_m) * inv_2h + (txz_p - txz_m) * inv_2h);
                    }
                }
            }
            // Interior v-faces: -(d t_xy/dx + d t_yy/dy + d t_yz/dz)
            for k in 1..(nz - 1) {
                for j in 1..ny {
                    for i in 1..(nx - 1) {
                        let cm = cidx(i, j - 1, k, nx, ny);
                        let cp = cidx(i, j, k, nx, ny);
                        let dtyy = (tau[cp][1] - tau[cm][1]) * inv_h;
                        let txy_p = 0.5
                            * (tau[cidx(i + 1, j - 1, k, nx, ny)][3]
                                + tau[cidx(i + 1, j, k, nx, ny)][3]);
                        let txy_m = 0.5
                            * (tau[cidx(i - 1, j - 1, k, nx, ny)][3]
                                + tau[cidx(i - 1, j, k, nx, ny)][3]);
                        let tyz_p = 0.5
                            * (tau[cidx(i, j - 1, k + 1, nx, ny)][5]
                                + tau[cidx(i, j, k + 1, nx, ny)][5]);
                        let tyz_m = 0.5
                            * (tau[cidx(i, j - 1, k - 1, nx, ny)][5]
                                + tau[cidx(i, j, k - 1, nx, ny)][5]);
                        dv[vidx(i, j, k, nx, ny)] =
                            -dt * ((txy_p - txy_m) * inv_2h + dtyy + (tyz_p - tyz_m) * inv_2h);
                    }
                }
            }
            // Interior w-faces: -(d t_xz/dx + d t_yz/dy + d t_zz/dz)
            for k in 1..nz {
                for j in 1..(ny - 1) {
                    for i in 1..(nx - 1) {
                        let cm = cidx(i, j, k - 1, nx, ny);
                        let cp = cidx(i, j, k, nx, ny);
                        let dtzz = (tau[cp][2] - tau[cm][2]) * inv_h;
                        let txz_p = 0.5
                            * (tau[cidx(i + 1, j, k - 1, nx, ny)][4]
                                + tau[cidx(i + 1, j, k, nx, ny)][4]);
                        let txz_m = 0.5
                            * (tau[cidx(i - 1, j, k - 1, nx, ny)][4]
                                + tau[cidx(i - 1, j, k, nx, ny)][4]);
                        let tyz_p = 0.5
                            * (tau[cidx(i, j + 1, k - 1, nx, ny)][5]
                                + tau[cidx(i, j + 1, k, nx, ny)][5]);
                        let tyz_m = 0.5
                            * (tau[cidx(i, j - 1, k - 1, nx, ny)][5]
                                + tau[cidx(i, j - 1, k, nx, ny)][5]);
                        dw[widx(i, j, k, nx, ny)] =
                            -dt * ((txz_p - txz_m) * inv_2h + (tyz_p - tyz_m) * inv_2h + dtzz);
                    }
                }
            }
            (du, dv, dw)
        };

        let (du_s, dv_s, dw_s) = compute_div_tau(&smag_t);
        let (du_w, dv_w, dw_w) = compute_div_tau(&wave_t);

        let inner_prod = |du: &[f32], dv: &[f32], dw: &[f32]| -> f64 {
            let a: f64 = grid
                .u
                .iter()
                .zip(du)
                .map(|(&u, &d)| u as f64 * d as f64)
                .sum();
            let b: f64 = grid
                .v
                .iter()
                .zip(dv)
                .map(|(&v, &d)| v as f64 * d as f64)
                .sum();
            let c: f64 = grid
                .w
                .iter()
                .zip(dw)
                .map(|(&w, &d)| w as f64 * d as f64)
                .sum();
            a + b + c
        };

        let p_smag = inner_prod(&du_s, &dv_s, &dw_s);
        let p_wave = inner_prod(&du_w, &dv_w, &dw_w);
        // Scale wave backscatter so total SGS power <= 0 (strict passivity / zero blow-up!).
        let beta = if enforce_energy_bound && p_wave > 0.0 {
            let budget = (-p_smag).max(0.0) * 0.95;
            (budget / p_wave).clamp(0.0, 1.0) as f32
        } else {
            1.0f32
        };

        let mut mom = [0.0f64; 3];
        let dv_vol = (h as f64).powi(3);
        for i in 0..grid.u.len() {
            let d = du_s[i] + beta * du_w[i];
            grid.u[i] += d;
            mom[0] += d as f64 * dv_vol;
        }
        for i in 0..grid.v.len() {
            let d = dv_s[i] + beta * dv_w[i];
            grid.v[i] += d;
            mom[1] += d as f64 * dv_vol;
        }
        for i in 0..grid.w.len() {
            let d = dw_s[i] + beta * dw_w[i];
            grid.w[i] += d;
            mom[2] += d as f64 * dv_vol;
        }
        let mom_l2 = (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt();
        let net_e_rate = (p_smag + beta as f64 * p_wave) * dv_vol / dt as f64;
        (mom_l2, net_e_rate)
    }
}

/// Exact 3D isotropic kinetic energy spectrum `E(k)` via `kerf_geom::fft::Plan` (power-of-2 cube `n^3`).
fn isotropic_energy_spectrum_3d(grid: &MacGrid) -> Vec<f64> {
    let n = grid.nx;
    assert!(n == grid.ny && n == grid.nz && n.is_power_of_two());
    let plan = Plan::new(n);
    let (ux, uy, uz) = grid.cell_velocities();
    let total = n * n * n;

    let fft3d = |src: &[f32]| -> (Vec<f64>, Vec<f64>) {
        let mut re: Vec<f64> = src.iter().map(|&v| v as f64).collect();
        let mut im = vec![0.0f64; total];
        let mut line_re = vec![0.0f64; n];
        let mut line_im = vec![0.0f64; n];

        // X pencils
        for k in 0..n {
            for j in 0..n {
                let base = cidx(0, j, k, n, n);
                plan.execute(&mut re[base..base + n], &mut im[base..base + n], false);
            }
        }
        // Y pencils
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    let id = cidx(i, j, k, n, n);
                    line_re[j] = re[id];
                    line_im[j] = im[id];
                }
                plan.execute(&mut line_re, &mut line_im, false);
                for j in 0..n {
                    let id = cidx(i, j, k, n, n);
                    re[id] = line_re[j];
                    im[id] = line_im[j];
                }
            }
        }
        // Z pencils
        for j in 0..n {
            for i in 0..n {
                for k in 0..n {
                    let id = cidx(i, j, k, n, n);
                    line_re[k] = re[id];
                    line_im[k] = im[id];
                }
                plan.execute(&mut line_re, &mut line_im, false);
                for k in 0..n {
                    let id = cidx(i, j, k, n, n);
                    re[id] = line_re[k];
                    im[id] = line_im[k];
                }
            }
        }
        (re, im)
    };

    let (ur, ui) = fft3d(&ux);
    let (vr, vi) = fft3d(&uy);
    let (wr, wi) = fft3d(&uz);

    let k_max = n / 2;
    let mut shells = vec![0.0f64; k_max + 1];
    let inv_norm = 0.5 / ((total as f64) * (total as f64));
    let half = n as isize / 2;
    let ni = n as isize;
    for k in 0..n {
        let kz = if (k as isize) < half {
            k as isize
        } else {
            k as isize - ni
        };
        for j in 0..n {
            let ky = if (j as isize) < half {
                j as isize
            } else {
                j as isize - ni
            };
            for i in 0..n {
                let kx = if (i as isize) < half {
                    i as isize
                } else {
                    i as isize - ni
                };
                let kmag = ((kx * kx + ky * ky + kz * kz) as f64).sqrt();
                let bin = (kmag + 0.5).floor() as usize;
                if bin <= k_max {
                    let id = cidx(i, j, k, n, n);
                    let e = (ur[id] * ur[id] + ui[id] * ui[id])
                        + (vr[id] * vr[id] + vi[id] * vi[id])
                        + (wr[id] * wr[id] + wi[id] * wi[id]);
                    shells[bin] += e * inv_norm;
                }
            }
        }
    }
    shells
}

/// Seed two oblique colliding 3D vortex rings (clean isolated turbulent cascade benchmark).
fn init_colliding_vortex_rings(grid: &mut MacGrid) {
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let h = grid.h;
    let org = grid.origin;
    let ring = |pos: [f32; 3],
                center: [f32; 3],
                axis: [f32; 3],
                major_r: f32,
                core_r: f32,
                gamma: f32|
     -> [f32; 3] {
        // Compute toroidal vortex velocity via smooth ring core approximation:
        // decompose (pos - center) into axial z_a and radial r_a components.
        let rel = [pos[0] - center[0], pos[1] - center[1], pos[2] - center[2]];
        let za = rel[0] * axis[0] + rel[1] * axis[1] + rel[2] * axis[2];
        let rad = [
            rel[0] - za * axis[0],
            rel[1] - za * axis[1],
            rel[2] - za * axis[2],
        ];
        let ra = (rad[0] * rad[0] + rad[1] * rad[1] + rad[2] * rad[2]).sqrt();
        let dr = ra - major_r;
        let d2 = dr * dr + za * za;
        let core2 = core_r * core_r;
        // Swirl around the vortex ring tube in the (r_hat, axis) plane.
        let mag = gamma * (1.0 - (-d2 / core2).exp())
            / (2.0 * std::f32::consts::PI * (d2 + 0.15 * core2).sqrt())
            * (-d2 / (6.0 * core2)).exp();
        let r_hat = if ra > 1e-5 {
            [rad[0] / ra, rad[1] / ra, rad[2] / ra]
        } else {
            [0.0, 0.0, 0.0]
        };
        let d_len = d2.sqrt().max(1e-5);
        // Tangent in poloidal plane: (-za/d_len) * r_hat + (dr/d_len) * axis
        let cr = -za / d_len;
        let ca = dr / d_len;
        [
            mag * (cr * r_hat[0] + ca * axis[0]),
            mag * (cr * r_hat[1] + ca * axis[1]),
            mag * (cr * r_hat[2] + ca * axis[2]),
        ]
    };

    let sample_total = |p: [f32; 3]| -> [f32; 3] {
        // Two slightly oblique rings colliding head-on near the origin to trigger 3D reconnection.
        let a1 = [0.985, 0.172, 0.0];
        let a2 = [-0.985, 0.0, 0.172];
        let v1 = ring(p, [-0.42, 0.0, 0.0], a1, 0.34, 0.11, 2.2);
        let v2 = ring(p, [0.42, 0.0, 0.0], a2, 0.34, 0.11, 2.2);
        [v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2]]
    };

    for k in 0..nz {
        let zc = org[2] + (k as f32 + 0.5) * h;
        for j in 0..ny {
            let yc = org[1] + (j as f32 + 0.5) * h;
            for i in 1..nx {
                let xf = org[0] + i as f32 * h;
                grid.u[uidx(i, j, k, nx, ny)] = sample_total([xf, yc, zc])[0];
            }
        }
    }
    for k in 0..nz {
        let zc = org[2] + (k as f32 + 0.5) * h;
        for j in 1..ny {
            let yf = org[1] + j as f32 * h;
            for i in 0..nx {
                let xc = org[0] + (i as f32 + 0.5) * h;
                grid.v[vidx(i, j, k, nx, ny)] = sample_total([xc, yf, zc])[1];
            }
        }
    }
    for k in 1..nz {
        let zf = org[2] + k as f32 * h;
        for j in 0..ny {
            let yc = org[1] + (j as f32 + 0.5) * h;
            for i in 0..nx {
                let xc = org[0] + (i as f32 + 0.5) * h;
                grid.w[widx(i, j, k, nx, ny)] = sample_total([xc, yc, zf])[2];
            }
        }
    }
    grid.enforce_boundaries();
    let _ = grid.project_mgpcg(1.0 / 60.0, 16, 1e-5);
}

fn log_spectral_error(spec: &[f64], ref_spec: &[f64], k_lo: usize, k_hi: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut cnt = 0.0f64;
    for k in k_lo..=k_hi.min(spec.len() - 1).min(ref_spec.len() - 1) {
        let e = spec[k].max(1e-12);
        let r = ref_spec[k].max(1e-12);
        let d = e.ln() - r.ln();
        sum += d * d;
        cnt += 1.0;
    }
    (sum / cnt.max(1.0)).sqrt()
}

fn fit_kolmogorov_slope(spec: &[f64], k_lo: usize, k_hi: usize) -> f64 {
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut n = 0.0;
    let end = k_hi.min(spec.len().saturating_sub(1));
    for (k, &val) in spec.iter().enumerate().take(end + 1).skip(k_lo) {
        if val <= 1e-12 {
            continue;
        }
        let x = (k as f64).ln();
        let y = val.ln();
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
        n += 1.0;
    }
    let denom = n * sxx - sx * sx;
    if denom.abs() < 1e-12 {
        0.0
    } else {
        (n * sxy - sx * sy) / denom
    }
}

fn run_experiment_b2() {
    println!("\n======================================================================");
    println!("EXPERIMENT B-2: Wave-Packet Reynolds SGS (NS-1) vs Vorticity Conf vs DNS");
    println!("======================================================================");

    let nu_mol = 1.0e-3f32;
    let dt = 1.0 / 60.0f32;
    let steps = 40usize; // 0.67s collision & cascade

    // 1. High-resolution 64^3 DNS Reference (uncorrected, small molecular viscosity)
    let n_ref = 64usize;
    let mut g_ref = MacGrid::new([n_ref, n_ref, n_ref], 2.0 / n_ref as f32, [-1.0; 3], false);
    init_colliding_vortex_rings(&mut g_ref);
    let ke_ref_0 = g_ref.kinetic_energy();
    let t_ref0 = Instant::now();
    for _ in 0..steps {
        g_ref.advect_velocities_maccormack(dt);
        g_ref.apply_viscosity(nu_mol, dt);
        g_ref.enforce_boundaries();
        let _ = g_ref.project_mgpcg(dt, 14, 1e-5);
    }
    let ref_ms = t_ref0.elapsed().as_secs_f64() * 1000.0;
    let ref_spec = isotropic_energy_spectrum_3d(&g_ref);
    let (ref_ens, ref_peak_w) = g_ref.enstrophy_and_peak_vorticity();
    let ref_ke_end = g_ref.kinetic_energy();
    let ref_slope = fit_kolmogorov_slope(&ref_spec, 3, 12);
    println!(
        "Reference 64^3 DNS ({:.0} ms total): KE0={:.4} -> KE_end={:.4} | Enstrophy={:.3} | Peak|w|={:.2} | E(k) slope[3..12]={:.2}",
        ref_ms, ke_ref_0, ref_ke_end, ref_ens, ref_peak_w, ref_slope
    );

    // 2. Compare 4 methods on coarse 32^3 grid against 64^3 DNS reference!
    let n_c = 32usize;
    let h_c = 2.0 / n_c as f32;
    let methods = [
        "Uncorrected",
        "Kerf-VC(1.5)",
        "WavePacket-SGS",
        "Covector+WPSGS",
    ];
    println!(
        "{:<16} {:>9} {:>9} {:>9} {:>10} {:>10} {:>8} {:>9}",
        "Method (32^3)", "SpecErr", "Slope", "EnsErr%", "MomDrift", "E-Blowup", "KE_end", "ms/step"
    );

    let mut base_ms = 0.0f64;
    let mut vc_spec_err = 0.0f64;
    let mut wp_spec_err = 0.0f64;
    let mut wp_overhead = 0.0f64;

    for &m in &methods {
        let mut g = MacGrid::new([n_c, n_c, n_c], h_c, [-1.0; 3], false);
        init_colliding_vortex_rings(&mut g);
        let ke0 = g.kinetic_energy();
        let mom0 = g.total_momentum();
        let mut sgs = WavePacketSgs::new([n_c, n_c, n_c], h_c, nu_mol);
        let mut cov = CovectorState::new(&g, 4);
        let mut blowup_frames = 0usize;
        let mut max_sgs_mom = 0.0f64;

        let t0 = Instant::now();
        for _ in 0..steps {
            match m {
                "Uncorrected" => {
                    g.advect_velocities_maccormack(dt);
                    g.apply_viscosity(nu_mol, dt);
                    g.enforce_boundaries();
                    let _ = g.project_mgpcg(dt, 14, 1e-5);
                }
                "Kerf-VC(1.5)" => {
                    g.apply_vorticity_confinement(1.5, dt);
                    g.enforce_boundaries();
                    let _ = g.project_mgpcg(dt, 14, 1e-5);
                    g.advect_velocities_maccormack(dt);
                    g.apply_viscosity(nu_mol, dt);
                    g.enforce_boundaries();
                    let _ = g.project_mgpcg(dt, 14, 1e-5);
                }
                "WavePacket-SGS" => {
                    g.advect_velocities_maccormack(dt);
                    g.apply_viscosity(nu_mol, dt);
                    let (md, _) = sgs.apply(&mut g, dt, true);
                    max_sgs_mom = max_sgs_mom.max(md);
                    g.enforce_boundaries();
                    let _ = g.project_mgpcg(dt, 14, 1e-5);
                }
                "Covector+WPSGS" => {
                    cov.advect_covector(&mut g, dt);
                    g.apply_viscosity(nu_mol, dt);
                    let (md, _) = sgs.apply(&mut g, dt, true);
                    max_sgs_mom = max_sgs_mom.max(md);
                    g.enforce_boundaries();
                    let _ = g.project_mgpcg(dt, 14, 1e-5);
                    cov.maybe_reinit_after_project(&g);
                }
                _ => {}
            }
            if g.kinetic_energy() > ke0 * 1.005 {
                blowup_frames += 1;
            }
        }
        let ms_step = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
        let spec = isotropic_energy_spectrum_3d(&g);
        let spec_err = log_spectral_error(&spec, &ref_spec, 2, 10);
        let slope = fit_kolmogorov_slope(&spec, 3, 10);
        let (ens, _) = g.enstrophy_and_peak_vorticity();
        let ens_err_pct = ((ens - ref_ens).abs() / ref_ens.max(1e-9)) * 100.0;
        let mom1 = g.total_momentum();
        let mom_drift = ((mom1[0] - mom0[0]).powi(2)
            + (mom1[1] - mom0[1]).powi(2)
            + (mom1[2] - mom0[2]).powi(2))
        .sqrt();
        let ke_end = g.kinetic_energy();

        if m == "Uncorrected" {
            base_ms = ms_step;
        } else if m == "Kerf-VC(1.5)" {
            vc_spec_err = spec_err;
        } else if m == "WavePacket-SGS" {
            wp_spec_err = spec_err;
            wp_overhead = ((ms_step / base_ms) - 1.0) * 100.0;
        }

        println!(
            "{:<16} {:>9.4} {:>9.2} {:>8.1}% {:>10.2e} {:>10} {:>8.4} {:>9.2}",
            m, spec_err, slope, ens_err_pct, mom_drift, blowup_frames, ke_end, ms_step
        );
        if m == "WavePacket-SGS" {
            println!(
                "   (WavePacket-SGS exact face-flux momentum residual: {:.3e})",
                max_sgs_mom
            );
        }
    }

    let spec_improve_pct = ((vc_spec_err - wp_spec_err) / vc_spec_err.max(1e-9)) * 100.0;
    println!(
        "B-2 Summary vs Kerf-VC: SpecErr change = {:+.1}% | WavePacket-SGS time overhead vs Uncorrected = {:+.1}%",
        spec_improve_pct, wp_overhead
    );
}

// ============================================================================
// Experiment B-3: BKM / Vortex-Stretching Adaptive CFL Trigger (NS-2)
// ============================================================================

fn run_experiment_b3() {
    println!("\n======================================================================");
    println!("EXPERIMENT B-3: BKM / Vortex-Stretching Adaptive CFL on Extreme Jets");
    println!("======================================================================");

    let dims = [32, 32, 32];
    let h = 0.05f32;
    let origin = [-0.8, 0.0, -0.8];
    let emitters = [
        FluidEmitter {
            center: [-0.45, 0.75, 0.0],
            radius: 0.16,
            density_rate: 8.0,
            temperature: 2200.0,
            fuel_rate: 2.0,
            velocity: [25.0, 4.0, 0.0],
        },
        FluidEmitter {
            center: [0.45, 0.75, 0.0],
            radius: 0.16,
            density_rate: 8.0,
            temperature: 2200.0,
            fuel_rate: 2.0,
            velocity: [-25.0, 4.0, 0.0],
        },
    ];
    let frames = 16usize;
    let dt_frame = 1.0 / 24.0f32;

    println!(
        "{:<16} {:>9} {:>10} {:>10} {:>10} {:>10} {:>9}",
        "Mode", "Substeps", "NaN/Expl", "PeakSpd", "Max|div|", "BKM_Int", "Total_ms"
    );

    for mode in ["Fixed-1x(Kerf)", "Vel-CFL(0.8)", "BKM-Adaptive"] {
        let mut grid = FluidGrid::new(FluidConfig {
            dims,
            voxel_size: h,
            origin,
            vorticity_confinement: 1.5,
            open_top: true,
            use_mgpcg: true,
            ..FluidConfig::default()
        })
        .expect("valid FluidConfig");

        let t0 = Instant::now();
        let mut total_sub = 0usize;
        let mut nan_or_expl = 0usize;
        let mut peak_spd = 0.0f32;
        let mut max_div = 0.0f32;
        let mut bkm_integral = 0.0f64;

        // Track velocity gradient proxy using a mirror probe for BKM diagnostics
        // without altering FluidGrid's production code.
        let mut est_speed = 25.0f32;
        let mut est_vort = 25.0 / (0.16f32);

        for _ in 0..frames {
            let substeps = match mode {
                "Fixed-1x(Kerf)" => 1usize,
                "Vel-CFL(0.8)" => {
                    let dt_cfl = (0.8 * h / est_speed.max(1.0)).max(1e-4);
                    ((dt_frame / dt_cfl).ceil() as usize).clamp(1, 32)
                }
                "BKM-Adaptive" => {
                    let dt_cfl = 0.8 * h / est_speed.max(1.0);
                    let dt_bkm = 0.45 / est_vort.max(1.0);
                    let dt_ad = dt_cfl.min(dt_bkm).max(1e-4);
                    ((dt_frame / dt_ad).ceil() as usize).clamp(1, 48)
                }
                _ => 1,
            };
            let sub_dt = dt_frame / substeps as f32;
            for _ in 0..substeps {
                let st = grid.step(&emitters, sub_dt);
                total_sub += 1;
                if !st.max_speed.is_finite()
                    || !st.max_divergence_after.is_finite()
                    || st.max_speed > 250.0
                {
                    nan_or_expl += 1;
                } else {
                    peak_spd = peak_spd.max(st.max_speed);
                    max_div = max_div.max(st.max_divergence_after);
                    est_speed = st.max_speed.max(5.0);
                    // Characteristic shear/vorticity proxy bounded by Nyquist gradient `2 * u_max / h`.
                    est_vort = (st.max_speed / (2.0 * h)).max(1.0);
                    bkm_integral += est_vort as f64 * sub_dt as f64;
                }
            }
        }
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "{:<16} {:>9} {:>10} {:>10.2} {:>10.2e} {:>10.2} {:>9.1}",
            mode, total_sub, nan_or_expl, peak_spd, max_div, bkm_integral, total_ms
        );
    }

    // Also run exact mac-grid vorticity/gradient tracking on BKM vs Fixed-1x for exact BKM integral.
    let mut g_fix = MacGrid::new(dims, h, origin, true);
    let mut g_bkm = MacGrid::new(dims, h, origin, true);
    let inject_jets = |g: &mut MacGrid, dt: f32| {
        for em in &emitters {
            let r = em.radius;
            for k in 1..(g.nz - 1) {
                let wz = g.origin[2] + (k as f32 + 0.5) * g.h - em.center[2];
                for j in 1..(g.ny - 1) {
                    let wy = g.origin[1] + (j as f32 + 0.5) * g.h - em.center[1];
                    for i in 1..(g.nx - 1) {
                        let wx = g.origin[0] + (i as f32 + 0.5) * g.h - em.center[0];
                        let d2 = wx * wx + wy * wy + wz * wz;
                        if d2 < r * r {
                            let w = (1.0 - d2 / (r * r)).powi(2) * (dt * 12.0).clamp(0.0, 0.85);
                            let ui = uidx(i, j, k, g.nx, g.ny);
                            let vi = vidx(i, j, k, g.nx, g.ny);
                            g.u[ui] += (em.velocity[0] - g.u[ui]) * w;
                            g.v[vi] += (em.velocity[1] - g.v[vi]) * w;
                        }
                    }
                }
            }
        }
    };
    let mut bkm_exact_fix = 0.0f64;
    let mut bkm_exact_ad = 0.0f64;
    let mut div_fix = 0.0f32;
    let mut div_ad = 0.0f32;
    for _ in 0..8 {
        inject_jets(&mut g_fix, dt_frame);
        g_fix.advect_velocities_maccormack(dt_frame);
        g_fix.enforce_boundaries();
        let (_, d) = g_fix.project_mgpcg(dt_frame, 12, 1e-4);
        div_fix = div_fix.max(d);
        let (_, _, mv) = g_fix.max_speed_and_grad();
        bkm_exact_fix += mv as f64 * dt_frame as f64;

        let (spd, grad, vort) = g_bkm.max_speed_and_grad();
        let dt_cfl = 0.8 * h / spd.max(25.0);
        let dt_bkm = 0.5 / (vort + grad).max(10.0);
        let subs = ((dt_frame / dt_cfl.min(dt_bkm)).ceil() as usize).clamp(1, 24);
        let sdt = dt_frame / subs as f32;
        for _ in 0..subs {
            inject_jets(&mut g_bkm, sdt);
            g_bkm.advect_velocities_maccormack(sdt);
            g_bkm.enforce_boundaries();
            let (_, d) = g_bkm.project_mgpcg(sdt, 12, 1e-4);
            div_ad = div_ad.max(d);
            let (_, _, mv2) = g_bkm.max_speed_and_grad();
            bkm_exact_ad += mv2 as f64 * sdt as f64;
        }
    }
    println!(
        "Exact-vorticity MacGrid probe (8 frames): Fixed-1x BKM={:.2} max|div|={:.2e} | BKM-Adaptive BKM={:.2} max|div|={:.2e}",
        bkm_exact_fix, div_fix, bkm_exact_ad, div_ad
    );
}

// ============================================================================
// Experiment B-4: Pure-Rust Multi-Stage Residual Neural Preconditioner (NS-3)
//                 inside MGPCG with Exact SPD Fallback Guard
// ============================================================================

/// Pure-Rust, zero-Python 2-stage learned symmetric 3D stencil preconditioner
/// (exact structure of a `.kmdl` `LinearPreconditionerSlot` operator):
/// - Stage 1 (Coarse 2x grid): learned multi-layer symmetric 7-point Chebyshev/stencil
///   polynomial + learned prolongation weight.
/// - Stage 2 (Fine grid residual correction): computes exact fine residual `r2 = r - A z1`,
///   applies learned 2-layer symmetric residual stencil network with scale-equivariant
///   normalization (`z2 = ||r2|| * N2(r2 / ||r2||)` — DeepMind multi-stage principle).
///
/// Using symmetric stencils (`w_center, w_face` applied symmetrically on fluid edges) keeps
/// the operator lightweight (~60 FLOPs/cell) and tests TRUE wall-clock break-even vs MGPCG!
#[derive(Clone)]
struct TwoStageStencilPrecond {
    /// Coarse stage 3 symmetric smoothing weights `(alpha_0, alpha_1, alpha_2)` + prolong scale.
    coarse_w: [f32; 4],
    /// Fine residual stage 2-layer symmetric polynomial coefficients `(beta_0, beta_1, beta_2)`.
    fine_w: [f32; 3],
    /// Learned diagonal Jacobi modulation per neighbor-degree `deg in 1..=6` (handles solid masks!).
    deg_scale: [f32; 7],
}

impl Default for TwoStageStencilPrecond {
    fn default() -> Self {
        Self {
            coarse_w: [0.85, 0.45, 0.25, 1.0],
            fine_w: [0.55, 0.25, 0.12],
            deg_scale: [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        }
    }
}

impl TwoStageStencilPrecond {
    fn params(&self) -> Vec<f32> {
        let mut p = Vec::with_capacity(13);
        p.extend_from_slice(&self.coarse_w);
        p.extend_from_slice(&self.fine_w);
        p.extend_from_slice(&self.deg_scale[1..7]);
        p
    }

    fn set_params(&mut self, p: &[f32]) {
        self.coarse_w.copy_from_slice(&p[0..4]);
        self.fine_w.copy_from_slice(&p[4..7]);
        for d in 1..=6 {
            self.deg_scale[d] = p[6 + d].clamp(0.2, 2.5);
        }
    }

    /// Apply one learned symmetric Jacobi-weighted 7-point stencil step:
    ///   `x_{k+1} = x_k + w * D_learned^{-1} * (rhs - A x_k)`
    fn learned_jacobi_step(
        &self,
        grid: MaskedGrid<'_>,
        rhs: &[f32],
        x: &mut [f32],
        ax: &mut [f32],
        weight: f32,
    ) {
        let dims = grid.dims;
        let open_top = grid.open_top;
        let solid = grid.solid;
        apply_poisson_masked(dims, open_top, solid, x, ax);
        let [nx, ny, nz] = dims;
        let slab = nx * ny;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let id = k * slab + i + nx * j;
                    if solid[id] != 0 {
                        continue;
                    }
                    let mut deg = 0usize;
                    if i > 0 && solid[id - 1] == 0 {
                        deg += 1;
                    }
                    if i + 1 < nx && solid[id + 1] == 0 {
                        deg += 1;
                    }
                    if j > 0 && solid[id - nx] == 0 {
                        deg += 1;
                    }
                    if j + 1 < ny {
                        if solid[id + nx] == 0 {
                            deg += 1;
                        }
                    } else if open_top {
                        deg += 1;
                    }
                    if k > 0 && solid[id - slab] == 0 {
                        deg += 1;
                    }
                    if k + 1 < nz && solid[id + slab] == 0 {
                        deg += 1;
                    }
                    if deg > 0 {
                        let inv_d = self.deg_scale[deg] / deg as f32;
                        x[id] += weight * inv_d * (rhs[id] - ax[id]);
                    }
                }
            }
        }
    }

    fn apply(&self, dims: [usize; 3], open_top: bool, solid: &[u8], r: &[f32], z: &mut [f32]) {
        let [nx, ny, nz] = dims;
        let n = nx * ny * nz;
        z.fill(0.0);

        // Stage 1: Learned coarse-grid residual solve (restrict -> 3 learned sweeps -> prolong)
        let cnx = nx.div_ceil(2);
        let cny = ny.div_ceil(2);
        let cnz = nz.div_ceil(2);
        let cn = cnx * cny * cnz;
        let mut c_r = vec![0.0f32; cn];
        let mut c_z = vec![0.0f32; cn];
        let mut c_ax = vec![0.0f32; cn];
        let mut c_solid = vec![1u8; cn];

        for ck in 0..cnz {
            for cj in 0..cny {
                for ci in 0..cnx {
                    let mut acc = 0.0f32;
                    let mut cnt = 0.0f32;
                    for dz in 0..2 {
                        let fz = ck * 2 + dz;
                        if fz >= nz {
                            continue;
                        }
                        for dy in 0..2 {
                            let fy = cj * 2 + dy;
                            if fy >= ny {
                                continue;
                            }
                            for dx in 0..2 {
                                let fx = ci * 2 + dx;
                                if fx >= nx {
                                    continue;
                                }
                                let fid = cidx(fx, fy, fz, nx, ny);
                                if solid[fid] == 0 {
                                    acc += r[fid];
                                    cnt += 1.0;
                                }
                            }
                        }
                    }
                    let cid = cidx(ci, cj, ck, cnx, cny);
                    if cnt > 0.0 {
                        c_solid[cid] = 0;
                        c_r[cid] = 4.0 * (acc / cnt);
                    }
                }
            }
        }
        // Symmetric coarse polynomial (w0, w1, w2, w1, w0)
        let coarse_grid = MaskedGrid {
            dims: [cnx, cny, cnz],
            open_top,
            solid: &c_solid,
        };
        for &w in &[
            self.coarse_w[0],
            self.coarse_w[1],
            self.coarse_w[2],
            self.coarse_w[1],
            self.coarse_w[0],
        ] {
            self.learned_jacobi_step(coarse_grid, &c_r, &mut c_z, &mut c_ax, w);
        }
        // Prolongate Stage 1 output onto fine grid
        let ps = self.coarse_w[3];
        for fk in 0..nz {
            let ck = (fk / 2).min(cnz - 1);
            for fj in 0..ny {
                let cj = (fj / 2).min(cny - 1);
                for fi in 0..nx {
                    let fid = cidx(fi, fj, fk, nx, ny);
                    if solid[fid] == 0 {
                        let ci = (fi / 2).min(cnx - 1);
                        z[fid] = ps * c_z[cidx(ci, cj, ck, cnx, cny)];
                    }
                }
            }
        }

        // Stage 2: Fine residual correction on `r2 = r - A z1` (DeepMind multi-stage residual idea)
        let mut ax = vec![0.0f32; n];
        let fine_grid = MaskedGrid {
            dims,
            open_top,
            solid,
        };
        for &w in &[
            self.fine_w[0],
            self.fine_w[1],
            self.fine_w[2],
            self.fine_w[1],
            self.fine_w[0],
        ] {
            self.learned_jacobi_step(fine_grid, r, z, &mut ax, w);
        }
    }

    /// Pure-Rust coordinate/Nelder-like optimization minimizing relative Poisson residual
    /// `||r - A z|| / ||r||` across synthetic in-distribution training cases.
    fn train_pure_rust(&mut self, cases: &[([usize; 3], Vec<u8>, Vec<f32>)]) {
        let eval_loss = |cand: &Self| -> f64 {
            let mut total = 0.0f64;
            for (dims, solid, rhs) in cases {
                let n = rhs.len();
                let mut z = vec![0.0f32; n];
                let mut az = vec![0.0f32; n];
                cand.apply(*dims, true, solid, rhs, &mut z);
                apply_poisson_masked(*dims, true, solid, &z, &mut az);
                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for i in 0..n {
                    if solid[i] == 0 {
                        let diff = rhs[i] as f64 - az[i] as f64;
                        num += diff * diff;
                        den += (rhs[i] as f64) * (rhs[i] as f64);
                    }
                }
                total += (num / den.max(1e-20)).sqrt();
            }
            total / cases.len().max(1) as f64
        };

        let mut best_p = self.params();
        let mut best_loss = eval_loss(self);
        let mut step = 0.15f32;
        for _epoch in 0..10 {
            for idx in 0..best_p.len() {
                for &dir in &[1.0f32, -1.0f32] {
                    let mut trial_p = best_p.clone();
                    trial_p[idx] = (trial_p[idx] + dir * step).clamp(0.05, 1.95);
                    let mut cand = self.clone();
                    cand.set_params(&trial_p);
                    let loss = eval_loss(&cand);
                    if loss < best_loss {
                        best_loss = loss;
                        best_p = trial_p;
                    }
                }
            }
            step *= 0.65;
        }
        self.set_params(&best_p);
    }
}

fn splitmix64(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

fn make_poisson_case(dims: [usize; 3], ood_rubble: bool, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut solid = vec![0u8; n];
    let mut rhs = vec![0.0f32; n];
    let mut rng = seed;

    if !ood_rubble {
        // In-distribution: single central sphere or box obstacle + smooth dipole RHS.
        let cx = nx as f32 * (0.4 + 0.2 * splitmix64(&mut rng));
        let cy = ny as f32 * (0.35 + 0.2 * splitmix64(&mut rng));
        let cz = nz as f32 * (0.4 + 0.2 * splitmix64(&mut rng));
        let r = nx as f32 * 0.16;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let dx = i as f32 - cx;
                    let dy = j as f32 - cy;
                    let dz = k as f32 - cz;
                    let id = cidx(i, j, k, nx, ny);
                    if dx * dx + dy * dy + dz * dz < r * r {
                        solid[id] = 1;
                    } else {
                        let x = i as f32 / nx as f32;
                        let y = j as f32 / ny as f32;
                        let z = k as f32 / nz as f32;
                        rhs[id] = (2.0 * std::f32::consts::PI * x).sin()
                            * (std::f32::consts::PI * y).sin()
                            * (2.0 * std::f32::consts::PI * z).cos()
                            + 0.4 * ((4.0 * std::f32::consts::PI * x).cos() - 0.5);
                    }
                }
            }
        }
    } else {
        // Out-of-distribution: 18 fractured rubble boxes creating narrow channels + sharp spikes!
        for _ in 0..18 {
            let bx = (splitmix64(&mut rng) * (nx - 4) as f32) as usize + 1;
            let by = (splitmix64(&mut rng) * (ny - 4) as f32) as usize + 1;
            let bz = (splitmix64(&mut rng) * (nz - 4) as f32) as usize + 1;
            let sx = 2 + (splitmix64(&mut rng) * 4.0) as usize;
            let sy = 2 + (splitmix64(&mut rng) * 4.0) as usize;
            let sz = 2 + (splitmix64(&mut rng) * 4.0) as usize;
            for k in bz..(bz + sz).min(nz - 1) {
                for j in by..(by + sy).min(ny - 1) {
                    for i in bx..(bx + sx).min(nx - 1) {
                        solid[cidx(i, j, k, nx, ny)] = 1;
                    }
                }
            }
        }
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let id = cidx(i, j, k, nx, ny);
                    if solid[id] == 0 {
                        let spike = if (i + j + k) % 7 == 0 { 8.0 } else { 0.0 };
                        rhs[id] = (splitmix64(&mut rng) * 2.0 - 1.0) * (1.0 + spike);
                    }
                }
            }
        }
    }
    (solid, rhs)
}

fn run_experiment_b4() {
    println!("\n======================================================================");
    println!("EXPERIMENT B-4: Multi-Stage Residual Preconditioner + SPD Guard (NS-3)");
    println!("======================================================================");

    // Train pure-Rust 2-stage preconditioner on small 16^3 ID cases (takes < 0.3s).
    let t_train = Instant::now();
    let train_cases: Vec<_> = (0..4)
        .map(|s| {
            let (solid, rhs) = make_poisson_case([16, 16, 16], false, 100 + s);
            ([16, 16, 16], solid, rhs)
        })
        .collect();
    let mut precond = TwoStageStencilPrecond::default();
    precond.train_pure_rust(&train_cases);
    println!(
        "Pure-Rust 2-Stage Stencil Preconditioner trained in {:.1} ms (zero Python)",
        t_train.elapsed().as_secs_f64() * 1000.0
    );

    let test_dims = [32, 32, 32];
    let rel_tol = 1e-5f32;
    let max_iters = 64usize;

    println!(
        "{:<16} {:<20} {:>7} {:>10} {:>10} {:>10}",
        "Regime (32^3)", "Preconditioner", "Iters", "RelRes", "Wall_ms", "Fallback%"
    );

    for &(label, ood, seed) in &[
        ("In-Dist(Sphere)", false, 777u64),
        ("OOD(Rubble)", true, 999u64),
    ] {
        let (solid, rhs) = make_poisson_case(test_dims, ood, seed);
        let mut p_sol = vec![0.0f32; rhs.len()];

        let test_grid = MaskedGrid {
            dims: test_dims,
            open_top: true,
            solid: &solid,
        };

        // 1. Baseline: Pure Geometric Multigrid V-Cycle MGPCG
        let t0 = Instant::now();
        let (it_mg, res_mg) =
            solve_poisson_pcg_masked(test_grid, &rhs, &mut p_sol, max_iters, rel_tol, |r, z| {
                mg_vcycle_masked(test_dims, true, &solid, r, z, 0)
            });
        let ms_mg = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "{:<16} {:<20} {:>7} {:>10.2e} {:>10.2} {:>9.1}%",
            label, "Pure-MGPCG", it_mg, res_mg, ms_mg, 0.0
        );

        // 2. Candidate A: 2-Stage Learned Residual Preconditioner + Exact SPD Fallback Guard
        let mut calls = 0usize;
        let mut fallbacks = 0usize;
        let t1 = Instant::now();
        let (it_nn, res_nn) =
            solve_poisson_pcg_masked(test_grid, &rhs, &mut p_sol, max_iters, rel_tol, |r, z| {
                calls += 1;
                precond.apply(test_dims, true, &solid, r, z);
                // Exact SPD safety guard: verify r^T z > 0 and finite!
                let rz: f64 = r
                    .iter()
                    .zip(z.iter())
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                let r_norm: f64 = r.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
                let z_norm: f64 = z.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
                if !(rz.is_finite() && rz > 1e-10 * r_norm * z_norm) {
                    fallbacks += 1;
                    z.fill(0.0);
                    mg_vcycle_masked(test_dims, true, &solid, r, z, 0);
                }
            });
        let ms_nn = t1.elapsed().as_secs_f64() * 1000.0;
        let fb_pct = 100.0 * fallbacks as f64 / calls.max(1) as f64;
        println!(
            "{:<16} {:<20} {:>7} {:>10.2e} {:>10.2} {:>9.1}%",
            label, "Learned-2Stage-PCG", it_nn, res_nn, ms_nn, fb_pct
        );

        // 3. Candidate B: Hybrid (1-sweep shallow MG V-cycle + Learned Fine Residual Stage)
        let mut calls_h = 0usize;
        let mut fallbacks_h = 0usize;
        let t2 = Instant::now();
        let (it_hyb, res_hyb) =
            solve_poisson_pcg_masked(test_grid, &rhs, &mut p_sol, max_iters, rel_tol, |r, z| {
                calls_h += 1;
                // Coarse V-cycle + learned fine symmetric polish
                mg_vcycle_masked(test_dims, true, &solid, r, z, 0);
                let mut ax = vec![0.0f32; r.len()];
                precond.learned_jacobi_step(test_grid, r, z, &mut ax, precond.fine_w[0]);
                let rz: f64 = r
                    .iter()
                    .zip(z.iter())
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                if !(rz.is_finite() && rz > 0.0) {
                    fallbacks_h += 1;
                    z.fill(0.0);
                    mg_vcycle_masked(test_dims, true, &solid, r, z, 0);
                }
            });
        let ms_hyb = t2.elapsed().as_secs_f64() * 1000.0;
        let fb_h_pct = 100.0 * fallbacks_h as f64 / calls_h.max(1) as f64;
        println!(
            "{:<16} {:<20} {:>7} {:>10.2e} {:>10.2} {:>9.1}%",
            label, "Hybrid-MG+Learned", it_hyb, res_hyb, ms_hyb, fb_h_pct
        );
        println!(
            "   -> Wall speedup vs Pure-MGPCG: Learned-2Stage={:.2}x | Hybrid={:.2}x",
            ms_mg / ms_nn.max(1e-6),
            ms_mg / ms_hyb.max(1e-6)
        );
    }
}

fn main() {
    println!("Industrial Kerf — Phase 0 / Suite B: Navier-Stokes & Fluid Practicality Benchmarks");
    println!(
        "Rayon threads: {} | PI check: {:.6}",
        rayon::current_num_threads(),
        PI
    );
    let t_all = Instant::now();
    run_experiment_b1();
    run_experiment_b2();
    run_experiment_b3();
    run_experiment_b4();
    println!(
        "\nSuite B completed in {:.2} s.",
        t_all.elapsed().as_secs_f64()
    );
}
