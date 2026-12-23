//! Atom 3: 1D/2D/3D elastic or acoustic continuum ([`ModalField`]) with contiguous 4-way
//! SIMD-pipelined Rank-`R` Airy/QAV Woodbury inversion, exact factored `Y_port` Schur update,
//! compile-time Rayleigh–Kirchhoff stereo radiation, and optional Weyl/GOE diffuse shimmer tail.

use std::f64::consts::TAU;

use crate::atomic::atoms::Port;
use crate::atomic::radiation::{ModalRadiationProjection, RmtDiffuseTail};

/// Deterministic 4-accumulator dot product breaking serial FMA loop dependencies so LLVM emits
/// packed SIMD instructions in pure safe Rust.
#[inline]
fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let chunks = n / 4;
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    for c in 0..chunks {
        let i = c * 4;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Rank-`p` symmetric factor of one Airy stress channel `B^(r) = sum_m lambda_m u_m u_m^T`.
#[derive(Clone, Debug)]
pub struct AiryChannel {
    pub sqrt_c: f64,
    pub lambdas: Vec<f64>,
    pub vecs: Vec<Vec<f64>>,
}

/// Atom 3: 1D/2D/3D elastic or acoustic continuum with contiguous SIMD-friendly Rank-`R`
/// Airy/QAV quartic coupling, Rayleigh stereo radiation projection, and optional RMT shimmer tail.
#[derive(Clone, Debug)]
pub struct ModalField {
    pub omega: Vec<f64>,
    pub sigma: Vec<f64>,
    pub q: Vec<f64>,
    pub v: Vec<f64>,
    pub z: Vec<f64>,
    pub ports: Vec<(Port, Vec<f64>)>,
    pub readout: Vec<f64>,
    pub radiation: ModalRadiationProjection,
    pub rmt_tail: Option<RmtDiffuseTail>,
    rmt_hf_start: usize,
    pub omega_scale: f64,

    // Flattened contiguous buffers (zero pointer chasing inside per-sample hot loops).
    r_count: usize,
    airy_sqrt_c: Vec<f64>,
    airy_term_ranges: Vec<(usize, usize)>,
    airy_lambdas: Vec<f64>,
    airy_vecs_flat: Vec<f64>,
    port_phis_flat: Vec<f64>,

    // Per-step Woodbury cache.
    pub(crate) inv_d: Vec<f64>,
    /// Cached linear driving-point mobility `Y_diag = Phi^T D^{-1} Phi` (`m x m`, constant when `dt`/`omega_scale` hold).
    y_diag: Vec<f64>,
    g_mat: Vec<f64>,
    d_inv_g: Vec<f64>,
    w_chol: Vec<f64>,
    /// `u_mat = L_W^{-1} (D^{-1} G)^T Phi` (`m * R` row-major per port) for O(m R K + m^2 R) exact `Y_port`!
    u_port_mat: Vec<f64>,
    airy_active: bool,
    v_free_full: Vec<f64>,
    pub(crate) v_free_port: Vec<f64>,
    pub(crate) y_port: Vec<f64>,
    r_hist_buf: Vec<f64>,
    v_bar_buf: Vec<f64>,
    cached_linear_dt: f64,
    cached_linear_scale: f64,
}

impl ModalField {
    pub fn new(
        omega: Vec<f64>,
        sigma: Vec<f64>,
        airy: Vec<AiryChannel>,
        ports: Vec<(Port, Vec<f64>)>,
        readout: Vec<f64>,
    ) -> Self {
        let k = omega.len();
        let r = airy.len();
        let m = ports.len();

        let mut airy_sqrt_c = Vec::with_capacity(r);
        let mut airy_term_ranges = Vec::with_capacity(r);
        let mut airy_lambdas = Vec::new();
        let mut airy_vecs_flat = Vec::new();
        for ch in &airy {
            let start = airy_lambdas.len();
            airy_sqrt_c.push(ch.sqrt_c);
            for (&lam, u) in ch.lambdas.iter().zip(ch.vecs.iter()) {
                airy_lambdas.push(lam);
                airy_vecs_flat.extend_from_slice(&u[..k.min(u.len())]);
                if u.len() < k {
                    airy_vecs_flat.resize(airy_vecs_flat.len() + (k - u.len()), 0.0);
                }
            }
            airy_term_ranges.push((start, airy_lambdas.len()));
        }

        let mut port_phis_flat = vec![0.0; m * k];
        for (j, (_, phi)) in ports.iter().enumerate() {
            let n = k.min(phi.len());
            port_phis_flat[j * k..j * k + n].copy_from_slice(&phi[..n]);
        }

        let radiation = ModalRadiationProjection::from_mono_weights(&readout);
        let rmt_hf_start = omega
            .iter()
            .position(|&w| w >= TAU * 2_200.0)
            .unwrap_or(k / 2);

        Self {
            omega,
            sigma,
            q: vec![0.0; k],
            v: vec![0.0; k],
            z: vec![0.0; r],
            ports,
            readout,
            radiation,
            rmt_tail: None,
            rmt_hf_start,
            omega_scale: 1.0,
            r_count: r,
            airy_sqrt_c,
            airy_term_ranges,
            airy_lambdas,
            airy_vecs_flat,
            port_phis_flat,
            inv_d: vec![0.0; k],
            y_diag: vec![0.0; m * m],
            g_mat: vec![0.0; k * r],
            d_inv_g: vec![0.0; k * r],
            w_chol: vec![0.0; r * r],
            u_port_mat: vec![0.0; m * r],
            airy_active: false,
            v_free_full: vec![0.0; k],
            v_free_port: vec![0.0; m],
            y_port: vec![0.0; m * m],
            r_hist_buf: vec![0.0; k],
            v_bar_buf: vec![0.0; k],
            cached_linear_dt: 0.0,
            cached_linear_scale: 0.0,
        }
    }

    pub fn with_radiation(mut self, projection: ModalRadiationProjection) -> Self {
        let k = self.sigma.len().min(projection.rad_sigma.len());
        for i in 0..k {
            self.sigma[i] += projection.rad_sigma[i];
        }
        self.radiation = projection;
        self.cached_linear_dt = 0.0;
        self
    }

    pub fn with_rmt_tail(mut self, tail: RmtDiffuseTail) -> Self {
        self.rmt_tail = Some(tail);
        self
    }

    #[inline]
    pub fn has_airy(&self) -> bool {
        self.r_count > 0
    }

    #[inline]
    pub fn is_airy_active(&self) -> bool {
        self.airy_active
    }

    pub fn sync_qav_from_q(&mut self) {
        let k = self.omega.len();
        for ri in 0..self.r_count {
            let (start, end) = self.airy_term_ranges[ri];
            let mut s = 0.0;
            for t in start..end {
                let u = &self.airy_vecs_flat[t * k..(t + 1) * k];
                let d = dot4(u, &self.q);
                s += self.airy_lambdas[t] * d * d;
            }
            self.z[ri] = self.airy_sqrt_c[ri] * s;
        }
    }

    /// Apply `A^{-1} x = D^{-1} x - (dt/2) D^{-1} G W^{-1} (G^T D^{-1} x)` using 4-way SIMD dots.
    #[inline]
    fn apply_a_inv(&self, x: &[f64], dt: f64, out: &mut [f64]) {
        let k = self.omega.len();
        let inv_d = &self.inv_d[..k];
        let x_s = &x[..k];
        let out_s = &mut out[..k];
        for i in 0..k {
            out_s[i] = inv_d[i] * x_s[i];
        }
        if !self.airy_active {
            return;
        }
        let r = self.r_count;
        let mut rhs = [0.0f64; 32];
        debug_assert!(r <= 32);
        for ri in 0..r {
            let g_row = &self.g_mat[ri * k..(ri + 1) * k];
            rhs[ri] = dot4(g_row, out_s);
        }
        for i in 0..r {
            let mut s = rhs[i];
            for j in 0..i {
                s -= self.w_chol[i * r + j] * rhs[j];
            }
            rhs[i] = s / self.w_chol[i * r + i];
        }
        for i in (0..r).rev() {
            let mut s = rhs[i];
            for j in (i + 1)..r {
                s -= self.w_chol[j * r + i] * rhs[j];
            }
            rhs[i] = s / self.w_chol[i * r + i];
        }
        let half_dt = 0.5 * dt;
        for ri in 0..r {
            let scale = half_dt * rhs[ri];
            let dg_row = &self.d_inv_g[ri * k..(ri + 1) * k];
            for i in 0..k {
                out_s[i] -= scale * dg_row[i];
            }
        }
    }

    /// Precompute diagonal `D`, extrapolated Airy Jacobian `G(q*)`, Woodbury Cholesky `W = L_W L_W^T`,
    /// free port velocities `v_free_port`, and exact factored `m x m` SPD mobility
    /// `Y_port = Y_diag - (dt/2) U^T U` where `U = L_W^{-1} (D^{-1} G)^T Phi`!
    pub fn prepare(&mut self, dt: f64) {
        let k = self.omega.len();
        let r = self.r_count;
        let m = self.ports.len();
        let two_over_dt = 2.0 / dt;
        let half_dt = 0.5 * dt;
        let ws2 = self.omega_scale * self.omega_scale;

        let linear_static = (self.cached_linear_dt - dt).abs() == 0.0
            && (self.cached_linear_scale - self.omega_scale).abs() == 0.0;

        if !linear_static {
            for i in 0..k {
                let w2 = self.omega[i] * self.omega[i] * ws2;
                self.inv_d[i] = 1.0 / (two_over_dt + self.sigma[i] + half_dt * w2);
            }
            // Recompute cached linear `Y_diag = Phi^T D^{-1} Phi` ONLY when `dt` or `omega_scale` changes!
            for a in 0..m {
                let phi_a = &self.port_phis_flat[a * k..(a + 1) * k];
                for b in 0..=a {
                    let phi_b = &self.port_phis_flat[b * k..(b + 1) * k];
                    let mut y = 0.0;
                    for i in 0..k {
                        y += phi_a[i] * self.inv_d[i] * phi_b[i];
                    }
                    self.y_diag[a * m + b] = y;
                    self.y_diag[b * m + a] = y;
                }
            }
            self.cached_linear_dt = dt;
            self.cached_linear_scale = self.omega_scale;
        }

        // Exact rest shortcut: if `q* == 0` identically (norm^2 < 1e-24), `G(q*) == 0` -> `A^{-1} = D^{-1}`.
        self.airy_active = false;
        if r > 0 {
            let mut q_star_sq = 0.0;
            for i in 0..k {
                let qs = self.q[i] + half_dt * self.v[i];
                self.v_bar_buf[i] = qs;
                q_star_sq += qs * qs;
            }
            if q_star_sq > 1e-24 {
                self.airy_active = true;
                self.g_mat.fill(0.0);
                let q_star = &self.v_bar_buf[..k];
                let inv_d = &self.inv_d[..k];
                for ri in 0..r {
                    let scale = 2.0 * self.airy_sqrt_c[ri];
                    let (start, end) = self.airy_term_ranges[ri];
                    let g_row = &mut self.g_mat[ri * k..(ri + 1) * k];
                    for t in start..end {
                        let u = &self.airy_vecs_flat[t * k..(t + 1) * k];
                        let coeff = scale * self.airy_lambdas[t] * dot4(u, q_star);
                        for i in 0..k {
                            g_row[i] += coeff * u[i];
                        }
                    }
                    let dg_row = &mut self.d_inv_g[ri * k..(ri + 1) * k];
                    for i in 0..k {
                        dg_row[i] = inv_d[i] * g_row[i];
                    }
                }
                for a in 0..r {
                    let ga = &self.g_mat[a * k..(a + 1) * k];
                    for b in 0..=a {
                        let dgb = &self.d_inv_g[b * k..(b + 1) * k];
                        let val = (if a == b { 1.0 } else { 0.0 }) + half_dt * dot4(ga, dgb);
                        self.w_chol[a * r + b] = val;
                        self.w_chol[b * r + a] = val;
                    }
                }
                for j in 0..r {
                    let mut pivot = self.w_chol[j * r + j];
                    for c in 0..j {
                        pivot -= self.w_chol[j * r + c] * self.w_chol[j * r + c];
                    }
                    let root = pivot.max(1e-18).sqrt();
                    self.w_chol[j * r + j] = root;
                    for i in (j + 1)..r {
                        let mut s = self.w_chol[i * r + j];
                        for c in 0..j {
                            s -= self.w_chol[i * r + c] * self.w_chol[j * r + c];
                        }
                        self.w_chol[i * r + j] = s / root;
                    }
                }
            }
        }

        // History RHS `r_hist = (2/dt) v^n - Omega^2 q^n - G z^n`.
        for i in 0..k {
            let w2 = self.omega[i] * self.omega[i] * ws2;
            self.r_hist_buf[i] = two_over_dt * self.v[i] - w2 * self.q[i];
        }
        if self.airy_active {
            for ri in 0..r {
                let zr = self.z[ri];
                if zr != 0.0 {
                    let g_row = &self.g_mat[ri * k..(ri + 1) * k];
                    let rh = &mut self.r_hist_buf[..k];
                    for i in 0..k {
                        rh[i] -= g_row[i] * zr;
                    }
                }
            }
        }
        let r_hist = std::mem::take(&mut self.r_hist_buf);
        let mut out_tmp = std::mem::take(&mut self.v_bar_buf);
        self.apply_a_inv(&r_hist, dt, &mut out_tmp);
        self.v_free_full.copy_from_slice(&out_tmp);
        self.r_hist_buf = r_hist;
        self.v_bar_buf = out_tmp;

        for j in 0..m {
            let phi_j = &self.port_phis_flat[j * k..(j + 1) * k];
            self.v_free_port[j] = dot4(phi_j, &self.v_free_full);
        }

        // Exact factored Woodbury mobility: `Y_port = Y_diag - (dt/2) U^T U`!
        if !self.airy_active {
            self.y_port.copy_from_slice(&self.y_diag);
        } else {
            // Compute `u_port_mat[j * r + ri] = (L_W^{-1} (D^{-1} G)^T phi_j)[ri]`.
            for j in 0..m {
                let phi_j = &self.port_phis_flat[j * k..(j + 1) * k];
                let u_row = &mut self.u_port_mat[j * r..(j + 1) * r];
                for ri in 0..r {
                    let dg_row = &self.d_inv_g[ri * k..(ri + 1) * k];
                    let mut s = dot4(dg_row, phi_j);
                    for c in 0..ri {
                        s -= self.w_chol[ri * r + c] * u_row[c];
                    }
                    u_row[ri] = s / self.w_chol[ri * r + ri];
                }
            }
            for a in 0..m {
                let ua = &self.u_port_mat[a * r..(a + 1) * r];
                for b in 0..=a {
                    let ub = &self.u_port_mat[b * r..(b + 1) * r];
                    let mut uu = 0.0;
                    for ri in 0..r {
                        uu += ua[ri] * ub[ri];
                    }
                    let val = self.y_diag[a * m + b] - half_dt * uu;
                    self.y_port[a * m + b] = val;
                    self.y_port[b * m + a] = val;
                }
            }
        }
    }

    /// Back-substitute exact solved port forces `f_ext[0..m]` using ONE single `apply_a_inv`
    /// call on the combined force vector `sum_j f_ext[j] * phi_j`!
    pub fn commit(&mut self, f_ext: &[f64], dt: f64) -> (f64, (f64, f64)) {
        let k = self.omega.len();
        let r = self.r_count;
        let m = self.ports.len();

        let mut any_force = false;
        self.r_hist_buf.fill(0.0);
        for (j, &fj) in f_ext.iter().enumerate().take(m) {
            if fj != 0.0 {
                any_force = true;
                let phi_j = &self.port_phis_flat[j * k..(j + 1) * k];
                let acc = &mut self.r_hist_buf[..k];
                for i in 0..k {
                    acc[i] += fj * phi_j[i];
                }
            }
        }

        if any_force {
            let f_vec = std::mem::take(&mut self.r_hist_buf);
            let mut dv = std::mem::take(&mut self.v_bar_buf);
            self.apply_a_inv(&f_vec, dt, &mut dv);
            for i in 0..k {
                dv[i] += self.v_free_full[i];
            }
            self.r_hist_buf = f_vec;
            self.v_bar_buf = dv;
        } else {
            self.v_bar_buf.copy_from_slice(&self.v_free_full);
        }

        let mut qav_flux = 0.0;
        if self.airy_active {
            let vb = &self.v_bar_buf[..k];
            for ri in 0..r {
                let g_row = &self.g_mat[ri * k..(ri + 1) * k];
                let gv = dot4(g_row, vb);
                let z_mid = self.z[ri] + 0.5 * dt * gv;
                qav_flux += (z_mid * gv).abs();
                self.z[ri] += dt * gv;
            }
        }

        let mut mono = 0.0;
        let mut hf_vel = 0.0;
        for i in 0..k {
            let vb = self.v_bar_buf[i];
            self.q[i] += dt * vb;
            self.v[i] = 2.0 * vb - self.v[i];
            mono += self.readout[i] * vb;
            if i >= self.rmt_hf_start {
                hf_vel += self.readout[i] * vb;
            }
        }

        let (mut rad_l, mut rad_r) =
            self.radiation
                .evaluate_stereo(&self.v_bar_buf, &self.q, &self.omega, self.omega_scale);

        if let Some(tail) = &mut self.rmt_tail {
            let (tl, tr) = tail.step(qav_flux, hf_vel);
            rad_l += tl;
            rad_r += tr;
        }

        (mono, (rad_l, rad_r))
    }

    pub fn energy(&self) -> f64 {
        let ws2 = self.omega_scale * self.omega_scale;
        let mut h = 0.0;
        for i in 0..self.omega.len() {
            let w2 = self.omega[i] * self.omega[i] * ws2;
            h += 0.5 * self.v[i] * self.v[i] + 0.5 * w2 * self.q[i] * self.q[i];
        }
        for &zr in &self.z {
            h += 0.5 * zr * zr;
        }
        h
    }

    pub fn high_band_energy(&self, freq_hz: f64) -> f64 {
        let w_cut = TAU * freq_hz;
        let ws = self.omega_scale;
        let mut h = 0.0;
        for i in 0..self.omega.len() {
            let w = self.omega[i] * ws;
            if w >= w_cut {
                h += 0.5 * self.v[i] * self.v[i] + 0.5 * w * w * self.q[i] * self.q[i];
            }
        }
        h
    }
}
