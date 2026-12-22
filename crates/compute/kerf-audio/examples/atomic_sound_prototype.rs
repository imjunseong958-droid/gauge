//! 5-Atom Unified Sound Physics Kernel — Research & Verification Prototype.
//!
//! Demonstrates that **zero** hardcoded named instrument or effect engines are needed inside the
//! audio physics core. Every physical sound system — 0D nonlinear analog circuits (Moog ladder,
//! 1176 JFET), 1D waveguides & horns (brass, vocal tract, delays, FDN hall), and 2D/3D nonlinear
//! elastic continua (snare drum with unilateral wires, DEC 3D von Kármán crash cymbal, bowed 3D
//! sculpture) — compiles onto **one single 5-atom kernel**:
//!
//! 1. [`Storage`] — 0D lumped Hamiltonian energy storage (capacitance/mass, inductance/spring,
//!    envelope memory, nonlinear core) via Implicit Midpoint.
//! 2. [`WaveLine`] — 1D hyperbolic scattering transmission line (uniform or Kelly–Lochbaum
//!    tapered area profile `S(x, t)`, fractional delay, loss filter, optional
//!    Burgers pressure-dependent wave speed).
//! 3. [`ModalField`] — 1D/2D/3D elastic/acoustic continuum (`K` eigenmodes + Rank-`R` low-rank
//!    Airy/QAV quartic mode-to-mode coupling solved in `O(R^2 K + R p K)` via
//!    Woodbury + `kerf_geom::linalg::solve_spd`, strictly energy-conserving).
//! 4. [`PortLaw`] — Constitutive port relation (linear conductance, nonlinear `tanh` BJT pair,
//!    JFET variable conductance, González Discrete-Gradient Hunt–Crossley impact,
//!    unilateral proximal contact, Stribeck stick-slip bow, Bernoulli orifice
//!    valve + flow-modulated turbulence, external effort/flow drive).
//! 5. [`Junction`] — Power-conserving Dirac / scattering interconnection (Kirchhoff nodes, ideal
//!    transformer, ideal gyrator, spatial modal projection, orthogonal Householder
//!    scattering matrix `Q ∈ O(m)`).
//!
//! Run quantitative gates & render 48 kHz stereo audition WAVs:
//! ```bash
//! cargo run --release -p kerf-audio --example atomic_sound_prototype -- /tmp/atomic_out
//! cargo test --release -p kerf-audio --example atomic_sound_prototype
//! ```

use std::env;
use std::f64::consts::{PI, TAU};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use kerf_audio::atlas::extract_fingerprint;
use kerf_audio::foley::encode_wav_stereo_48k;
use kerf_geom::dec::{CotangentConfig, CotangentOperator};
use kerf_geom::fft::Plan;
use kerf_geom::linalg::{solve_spd, symmetric_eigen};

const SR: f64 = 48_000.0;

// =================================================================================================
// SECTION 1: THE 5-ATOM SOUND PHYSICS KERNEL (ZERO INSTRUMENT OR EFFECT NAMES!)
// =================================================================================================

/// Deterministic xorshift64* PRNG for flow-modulated aeroacoustic turbulence and thermal noise.
#[derive(Clone, Copy, Debug)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1) ^ 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[-1, 1]`.
    #[inline]
    fn signed(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

/// Port terminal pair `(pos, neg)` referencing Kirchhoff nodes (`0` = ground / reference `0`).
#[derive(Clone, Copy, Debug)]
struct Port {
    pos: usize,
    neg: usize,
}

impl Port {
    const fn grounded(node: usize) -> Self {
        Self { pos: node, neg: 0 }
    }

    const fn diff(pos: usize, neg: usize) -> Self {
        Self { pos, neg }
    }
}

/// Atom 1: 0D lumped Hamiltonian energy storage (`Capacitive`: `f = C de/dt`, `Inductive`: `e = L df/dt`).
///
/// In unified Mobility/Effort-Flow coordinates `(e, f)`:
/// - Electrical: `Capacitive(C)` = capacitor (`I = C dV/dt`), `Inductive(L)` = inductor (`V = L dI/dt`).
/// - Mechanical (`e = v`, `f = F`): `Capacitive(m)` = mass (`F = m dv/dt`), `Inductive(1/k)` = spring (`v = (1/k) dF/dt`).
/// - Acoustic (`e = p`, `f = U`): `Capacitive(V/rho c^2)` = compliance, `Inductive(rho L/S)` = inertance.
#[derive(Clone, Debug)]
enum StorageKind {
    /// `f = C * de/dt`, stored energy `H = 0.5 * C * e^2`.
    Capacitive { c: f64 },
    /// `e = L * df/dt`, stored energy `H = 0.5 * L * f^2`.
    Inductive { l: f64 },
}

#[derive(Clone, Debug)]
struct Storage {
    port: Port,
    kind: StorageKind,
    /// Last step effort `e^n` and flow `f^n` (Implicit Midpoint companion history).
    e_prev: f64,
    f_prev: f64,
    /// Dynamic modulation multiplier on `C` or `L` (default `1.0`).
    scale: f64,
}

impl Storage {
    fn capacitive(port: Port, c: f64) -> Self {
        Self {
            port,
            kind: StorageKind::Capacitive { c: c.max(1e-12) },
            e_prev: 0.0,
            f_prev: 0.0,
            scale: 1.0,
        }
    }

    fn inductive(port: Port, l: f64) -> Self {
        Self {
            port,
            kind: StorageKind::Inductive { l: l.max(1e-12) },
            e_prev: 0.0,
            f_prev: 0.0,
            scale: 1.0,
        }
    }

    /// Exact Implicit Midpoint Norton companion: `f_bar = g * e_bar - i_hist`.
    #[inline]
    fn companion(&self, dt: f64) -> (f64, f64) {
        match self.kind {
            StorageKind::Capacitive { c } => {
                let c_eff = (c * self.scale).max(1e-12);
                let g = 2.0 * c_eff / dt;
                // (e^{n+1} - e^n)/dt = f_bar/C, e_bar = (e^{n+1}+e^n)/2 => f_bar = (2C/dt)(e_bar - e^n)
                let i_hist = g * self.e_prev;
                (g, i_hist)
            }
            StorageKind::Inductive { l } => {
                let l_eff = (l * self.scale).max(1e-12);
                let g = dt / (2.0 * l_eff);
                // (f^{n+1} - f^n)/dt = e_bar/L, f_bar = (f^{n+1}+f^n)/2 => f_bar = f^n + (dt/2L) e_bar
                let i_hist = -self.f_prev;
                (g, i_hist)
            }
        }
    }

    #[inline]
    fn commit(&mut self, e_bar: f64, dt: f64) {
        let (g, i_hist) = self.companion(dt);
        let f_bar = g * e_bar - i_hist;
        match self.kind {
            StorageKind::Capacitive { .. } => {
                self.e_prev = 2.0 * e_bar - self.e_prev;
                self.f_prev = f_bar;
            }
            StorageKind::Inductive { .. } => {
                self.f_prev = 2.0 * f_bar - self.f_prev;
                self.e_prev = e_bar;
            }
        }
    }

    #[inline]
    fn energy(&self) -> f64 {
        match self.kind {
            StorageKind::Capacitive { c } => 0.5 * c * self.scale * self.e_prev * self.e_prev,
            StorageKind::Inductive { l } => 0.5 * l * self.scale * self.f_prev * self.f_prev,
        }
    }
}

/// Atom 2: 1D hyperbolic scattering transmission line.
///
/// Supports both:
/// - **Uniform fractional-delay line** (`sections == 1`, arbitrary delay `L`, passive viscothermal
///   low-pass loss, optional Burgers pressure-dependent wave speed).
/// - **Tapered Kelly–Lochbaum / Liouville scattering chain** (`sections > 1`, arbitrary area
///   profile `S_0..S_{N-1}` smoothly morphable in time + Burgers shock steepening!).
///
/// Exposes left port (`port_left`) and right port (`port_right`) in exact Cayley wave variables
/// `a = e + Z f`, `b = e - Z f` -> Norton companion `f = (1/Z) e - (1/Z) b_out`.
#[derive(Clone, Debug)]
struct WaveLine {
    port_left: Port,
    port_right: Port,
    /// Characteristic impedance per section `Z_i = Z_base / area_i`.
    z_base: f64,
    areas: Vec<f64>,
    /// Ring buffers for forward (`fwd[sec]`) and backward (`bwd[sec]`) traveling waves.
    fwd: Vec<Vec<f64>>,
    bwd: Vec<Vec<f64>>,
    write_idx: Vec<usize>,
    /// Delay in samples per section (can be fractional for uniform line).
    delay_samples: Vec<f64>,
    /// Passive per-round-trip viscothermal loss (one-pole LP coefficient in `[0, 1]` and gain `<= 1`).
    loss_gain: f64,
    lp_alpha: f64,
    lp_state_l: f64,
    lp_state_r: f64,
    /// Burgers nonlinear pressure-dependent wave speed factor (`0.0` = linear, `> 0` = brassy shock!).
    burgers: f64,
    /// Outgoing waves ready at the start of the current sample.
    b_left_out: f64,
    b_right_out: f64,
}

/// Configuration for a multi-section tapered [`WaveLine`].
#[derive(Clone, Debug)]
struct TaperedSpec {
    z_base: f64,
    areas: Vec<f64>,
    total_delay_samples: f64,
    loss_gain: f64,
    lp_alpha: f64,
    burgers: f64,
}

impl WaveLine {
    /// Uniform 1D scattering line with fractional delay, passive loss, and characteristic impedance `z0`.
    fn uniform(
        port_left: Port,
        port_right: Port,
        z0: f64,
        delay_samples: f64,
        loss_gain: f64,
        lp_alpha: f64,
    ) -> Self {
        let cap = ((delay_samples.ceil() as usize) + 16)
            .next_power_of_two()
            .max(32);
        Self {
            port_left,
            port_right,
            z_base: z0.max(1e-6),
            areas: vec![1.0],
            fwd: vec![vec![0.0; cap]],
            bwd: vec![vec![0.0; cap]],
            write_idx: vec![0],
            delay_samples: vec![delay_samples.max(1.0)],
            loss_gain: loss_gain.clamp(0.0, 1.0),
            lp_alpha: lp_alpha.clamp(0.0, 0.999),
            lp_state_l: 0.0,
            lp_state_r: 0.0,
            burgers: 0.0,
            b_left_out: 0.0,
            b_right_out: 0.0,
        }
    }

    /// Multi-section tapered 1D scattering chain (`areas[0..N]`, total delay in samples) obeying exact
    /// Kelly–Lochbaum lossless scattering junctions between segments + optional Burgers steepening.
    fn tapered(port_left: Port, port_right: Port, spec: TaperedSpec) -> Self {
        let TaperedSpec {
            z_base,
            areas,
            total_delay_samples,
            loss_gain,
            lp_alpha,
            burgers,
        } = spec;
        let n = areas.len().max(1);
        let seg_delay = (total_delay_samples / n as f64).max(1.0);
        let cap = ((seg_delay.ceil() as usize) + 8)
            .next_power_of_two()
            .max(16);
        let clean_areas: Vec<f64> = areas.into_iter().map(|a| a.max(1e-3)).collect();
        Self {
            port_left,
            port_right,
            z_base: z_base.max(1e-6),
            areas: clean_areas,
            fwd: vec![vec![0.0; cap]; n],
            bwd: vec![vec![0.0; cap]; n],
            write_idx: vec![0; n],
            delay_samples: vec![seg_delay; n],
            loss_gain: loss_gain.clamp(0.0, 1.0),
            lp_alpha: lp_alpha.clamp(0.0, 0.999),
            lp_state_l: 0.0,
            lp_state_r: 0.0,
            burgers: burgers.max(0.0),
            b_left_out: 0.0,
            b_right_out: 0.0,
        }
    }

    #[inline]
    fn z_left(&self) -> f64 {
        self.z_base / self.areas[0]
    }

    #[inline]
    fn z_right(&self) -> f64 {
        self.z_base / self.areas[self.areas.len() - 1]
    }

    #[inline]
    fn read_frac(buf: &[f64], w: usize, delay: f64) -> f64 {
        let mask = buf.len() - 1;
        let max_d = (buf.len() - 3) as f64;
        let d = delay.clamp(1.0, max_d);
        let di = d.floor() as usize;
        let frac = d - di as f64;
        let i0 = w.wrapping_sub(di) & mask;
        let i1 = w.wrapping_sub(di + 1) & mask;
        buf[i0] + frac * (buf[i1] - buf[i0])
    }

    /// Read outgoing waves at the boundary ports for the current time step.
    fn prepare(&mut self) {
        let n = self.areas.len();
        let raw_l = Self::read_frac(&self.bwd[0], self.write_idx[0], self.delay_samples[0]);
        let mut d_r = self.delay_samples[n - 1];
        if self.burgers > 0.0 {
            let peek = Self::read_frac(&self.fwd[n - 1], self.write_idx[n - 1], d_r);
            // High pressure travels slightly faster (Burgers simple-wave steepening).
            d_r = (d_r - self.burgers * peek.clamp(-2.5, 2.5))
                .clamp(1.0, (self.fwd[n - 1].len() - 3) as f64);
        }
        let raw_r = Self::read_frac(&self.fwd[n - 1], self.write_idx[n - 1], d_r);

        // Passive one-pole viscothermal attenuation (|H(e^jw)| <= loss_gain <= 1).
        self.lp_state_l = (1.0 - self.lp_alpha) * raw_l + self.lp_alpha * self.lp_state_l;
        self.lp_state_r = (1.0 - self.lp_alpha) * raw_r + self.lp_alpha * self.lp_state_r;
        self.b_left_out = self.loss_gain * self.lp_state_l;
        self.b_right_out = self.loss_gain * self.lp_state_r;
    }

    /// Left and right Norton companions: `f = g * e - i_hist`.
    #[inline]
    fn companions(&self) -> ((f64, f64), (f64, f64)) {
        let gl = 1.0 / self.z_left();
        let gr = 1.0 / self.z_right();
        ((gl, gl * self.b_left_out), (gr, gr * self.b_right_out))
    }

    /// Inject solved boundary waves `a = 2 e - b_out` and step internal Kelly–Lochbaum junctions.
    fn commit(&mut self, e_left: f64, e_right: f64) {
        let a_left = 2.0 * e_left - self.b_left_out;
        let a_right = 2.0 * e_right - self.b_right_out;
        let n = self.areas.len();
        if n == 1 {
            let mask = self.fwd[0].len() - 1;
            let w = (self.write_idx[0] + 1) & mask;
            self.fwd[0][w] = a_left;
            self.bwd[0][w] = a_right;
            self.write_idx[0] = w;
            return;
        }

        // Read all internal junction incident waves first (simultaneous synchronous update, zero alloc).
        debug_assert!(n <= 32);
        let mut next_fwd = [0.0f64; 32];
        let mut next_bwd = [0.0f64; 32];
        next_fwd[0] = a_left;
        next_bwd[n - 1] = a_right;

        for i in 0..(n - 1) {
            let mut df = self.delay_samples[i];
            if self.burgers > 0.0 {
                let p_est = Self::read_frac(&self.fwd[i], self.write_idx[i], df);
                df = (df - (self.burgers / n as f64) * p_est.clamp(-2.5, 2.5))
                    .clamp(1.0, (self.fwd[i].len() - 3) as f64);
            }
            let f_in = Self::read_frac(&self.fwd[i], self.write_idx[i], df);
            let b_in = Self::read_frac(
                &self.bwd[i + 1],
                self.write_idx[i + 1],
                self.delay_samples[i + 1],
            );
            // Exact lossless Kelly–Lochbaum pressure-wave scattering junction:
            // k = (S_i - S_{i+1}) / (S_i + S_{i+1}) = (Y_i - Y_{i+1}) / (Y_i + Y_{i+1}).
            // Power-balanced reflection/transmission:
            //   p_junc = (1 + k) f_in + (1 - k) b_in
            //   f_out = p_junc - b_in = (1 + k) f_in - k b_in
            //   b_out = p_junc - f_in = k f_in + (1 - k) b_in
            let s_i = self.areas[i];
            let s_next = self.areas[i + 1];
            let k = (s_i - s_next) / (s_i + s_next);
            let p_junc = (1.0 + k) * f_in + (1.0 - k) * b_in;
            // Subtle inter-segment viscothermal damping.
            let seg_damp = 0.9996;
            next_fwd[i + 1] = seg_damp * (p_junc - b_in);
            next_bwd[i] = seg_damp * (p_junc - f_in);
        }

        for i in 0..n {
            let mask = self.fwd[i].len() - 1;
            let w = (self.write_idx[i] + 1) & mask;
            self.fwd[i][w] = next_fwd[i];
            self.bwd[i][w] = next_bwd[i];
            self.write_idx[i] = w;
        }
    }
}

/// Rank-`p` symmetric factor of one Airy stress channel `B^(r) = sum_m lambda_m u_m u_m^T`.
#[derive(Clone, Debug)]
struct AiryChannel {
    /// Energy weight `c_r > 0` in `V(q) = 0.5 * sum_r c_r (q^T B^(r) q)^2`.
    sqrt_c: f64,
    /// Eigenvalues `lambda_{r,m}` (length `p`).
    lambdas: Vec<f64>,
    /// Eigenvectors `u_{r,m}` (length `p`, each of length `K`).
    vecs: Vec<Vec<f64>>,
}

/// Atom 3: 1D/2D/3D elastic or acoustic continuum with Rank-`R` Airy/QAV quartic coupling.
///
/// Hamiltonian:
/// $$H = \frac{1}{2}\|v\|^2 + \frac{1}{2} q^\top \Omega^2 q + \frac{1}{2}\|z\|^2$$
/// Exact Implicit Midpoint step with Woodbury rank-`R` inversion (`O(R^2 K + R p K)` per sample):
/// - Exposes `m` spatial ports with exact `m x m` SPD driving-point mobility `Y_port = Phi^T A^{-1} Phi`
///   and free velocity `v_free = Phi^T A^{-1} r_hist` so ANY other atom (`Storage`, `WaveLine`,
///   `PortLaw`, `Junction`) couples to it with exact discrete energy balance.
#[derive(Clone, Debug)]
struct ModalField {
    /// Angular frequencies `omega_k` (rad/s), length `K`.
    omega: Vec<f64>,
    /// Linear damping rates `sigma_k` (1/s), length `K`.
    sigma: Vec<f64>,
    /// Modal displacements `q_k` and velocities `v_k`, length `K`.
    q: Vec<f64>,
    v: Vec<f64>,
    /// QAV auxiliary stress variables `z_r`, length `R`.
    z: Vec<f64>,
    /// Low-rank symmetric Airy coupling channels (length `R`).
    airy: Vec<AiryChannel>,
    /// Spatial attachment ports: `(kirchhoff_port, phi_k(x_port) vector of length K)`.
    ports: Vec<(Port, Vec<f64>)>,
    /// Radiation / microphone readout weights `rad_k` (length `K`).
    readout: Vec<f64>,
    /// Global uniform tension/pitch scale multiplier (default `1.0`).
    omega_scale: f64,

    // Per-step Woodbury cache (computed once in `prepare`, reused in `commit`).
    inv_d: Vec<f64>,       // K
    g_mat: Vec<f64>,       // K * R (row-major: k * R + r)
    d_inv_g: Vec<f64>,     // K * R
    w_chol: Vec<f64>,      // R * R lower Cholesky factor of W = I + (dt/2) G^T D^{-1} G
    v_free_full: Vec<f64>, // K: A^{-1} r_hist
    a_inv_phi: Vec<f64>,   // m * K: each port j stores A^{-1} phi_j
    v_free_port: Vec<f64>, // m: Phi^T A^{-1} r_hist
    y_port: Vec<f64>,      // m * m SPD mobility matrix Phi^T A^{-1} Phi
    r_count: usize,
    // Pre-allocated scratch buffers (zero heap allocation per audio sample).
    r_hist_buf: Vec<f64>,
    v_bar_buf: Vec<f64>,
}

impl ModalField {
    fn new(
        omega: Vec<f64>,
        sigma: Vec<f64>,
        airy: Vec<AiryChannel>,
        ports: Vec<(Port, Vec<f64>)>,
        readout: Vec<f64>,
    ) -> Self {
        let k = omega.len();
        let r = airy.len();
        let m = ports.len();
        Self {
            omega,
            sigma,
            q: vec![0.0; k],
            v: vec![0.0; k],
            z: vec![0.0; r],
            airy,
            ports,
            readout,
            omega_scale: 1.0,
            inv_d: vec![0.0; k],
            g_mat: vec![0.0; k * r],
            d_inv_g: vec![0.0; k * r],
            w_chol: vec![0.0; r * r],
            v_free_full: vec![0.0; k],
            a_inv_phi: vec![0.0; m * k],
            v_free_port: vec![0.0; m],
            y_port: vec![0.0; m * m],
            r_count: r,
            r_hist_buf: vec![0.0; k],
            v_bar_buf: vec![0.0; k],
        }
    }

    /// Initialize QAV auxiliary state `z` consistently from `q` (exact at `t = 0`).
    fn sync_qav_from_q(&mut self) {
        for (r, ch) in self.airy.iter().enumerate() {
            let mut s = 0.0;
            for (lam, u) in ch.lambdas.iter().zip(ch.vecs.iter()) {
                let dot: f64 = u.iter().zip(self.q.iter()).map(|(a, b)| a * b).sum();
                s += lam * dot * dot;
            }
            self.z[r] = ch.sqrt_c * s;
        }
    }

    /// Apply `A^{-1} x = D^{-1} x - (dt/2) D^{-1} G W^{-1} (G^T D^{-1} x)` in `O(R K + R^2)`.
    /// Uses channel-major layout `g_mat[ri * k + i]` for contiguous SIMD auto-vectorization.
    #[inline]
    fn apply_a_inv(&self, x: &[f64], dt: f64, out: &mut [f64]) {
        let k = self.omega.len();
        let r = self.r_count;
        for i in 0..k {
            out[i] = self.inv_d[i] * x[i];
        }
        if r == 0 {
            return;
        }
        let mut rhs = [0.0f64; 32];
        debug_assert!(r <= 32);
        for ri in 0..r {
            let g_row = &self.g_mat[ri * k..(ri + 1) * k];
            let mut sum = 0.0;
            for i in 0..k {
                sum += g_row[i] * out[i];
            }
            rhs[ri] = sum;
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
                out[i] -= scale * dg_row[i];
            }
        }
    }

    /// Precompute diagonal `D`, extrapolated Airy Jacobian `G(q*)`, Woodbury Cholesky `W`,
    /// free port velocities `v_free_port`, and exact `m x m` SPD mobility `y_port`.
    fn prepare(&mut self, dt: f64) {
        let k = self.omega.len();
        let r = self.r_count;
        let m = self.ports.len();
        let two_over_dt = 2.0 / dt;
        let half_dt = 0.5 * dt;
        let ws2 = self.omega_scale * self.omega_scale;

        // 1. Diagonal D_k = 2/dt + sigma_k + (dt/2) omega_k^2.
        for i in 0..k {
            let w2 = self.omega[i] * self.omega[i] * ws2;
            self.inv_d[i] = 1.0 / (two_over_dt + self.sigma[i] + half_dt * w2);
        }

        // 2. Extrapolated midpoint q* = q^n + (dt/2) v^n -> channel-major G(q*) in O(R p K).
        if r > 0 {
            // Store q* in v_bar_buf temporarily so inner dot products are pure contiguous slices.
            for i in 0..k {
                self.v_bar_buf[i] = self.q[i] + half_dt * self.v[i];
            }
            self.g_mat.fill(0.0);
            for (ri, ch) in self.airy.iter().enumerate() {
                let scale = 2.0 * ch.sqrt_c;
                let g_row = &mut self.g_mat[ri * k..(ri + 1) * k];
                for (lam, u) in ch.lambdas.iter().zip(ch.vecs.iter()) {
                    let mut dot = 0.0;
                    for i in 0..k {
                        dot += u[i] * self.v_bar_buf[i];
                    }
                    let coeff = scale * lam * dot;
                    for i in 0..k {
                        g_row[i] += coeff * u[i];
                    }
                }
                let dg_row = &mut self.d_inv_g[ri * k..(ri + 1) * k];
                for i in 0..k {
                    dg_row[i] = self.inv_d[i] * g_row[i];
                }
            }
            // Assemble W = I_R + (dt/2) G^T D^{-1} G (contiguous inner dots!).
            for a in 0..r {
                let ga = &self.g_mat[a * k..(a + 1) * k];
                for b in 0..=a {
                    let dgb = &self.d_inv_g[b * k..(b + 1) * k];
                    let mut s = 0.0;
                    for i in 0..k {
                        s += ga[i] * dgb[i];
                    }
                    let val = (if a == b { 1.0 } else { 0.0 }) + half_dt * s;
                    self.w_chol[a * r + b] = val;
                    self.w_chol[b * r + a] = val;
                }
            }
            // Factor W = L L^T into lower triangle of `w_chol`.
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

        // 3. History RHS r_hist = (2/dt) v^n - Omega^2 q^n - G z^n -> v_free_full = A^{-1} r_hist.
        for i in 0..k {
            let w2 = self.omega[i] * self.omega[i] * ws2;
            self.r_hist_buf[i] = two_over_dt * self.v[i] - w2 * self.q[i];
        }
        for ri in 0..r {
            let zr = self.z[ri];
            let g_row = &self.g_mat[ri * k..(ri + 1) * k];
            for i in 0..k {
                self.r_hist_buf[i] -= g_row[i] * zr;
            }
        }
        let mut r_hist = std::mem::take(&mut self.r_hist_buf);
        let mut out_tmp = std::mem::take(&mut self.v_bar_buf);
        self.apply_a_inv(&r_hist, dt, &mut out_tmp);
        self.v_free_full.copy_from_slice(&out_tmp);

        // 4. Project onto the m spatial ports: v_free_port = Phi^T v_free_full, Y_port = Phi^T A^{-1} Phi.
        for j in 0..m {
            let mut vf = 0.0;
            for i in 0..k {
                vf += self.ports[j].1[i] * self.v_free_full[i];
            }
            self.v_free_port[j] = vf;
            r_hist.copy_from_slice(&self.ports[j].1);
            self.apply_a_inv(&r_hist, dt, &mut out_tmp);
            self.a_inv_phi[j * k..(j + 1) * k].copy_from_slice(&out_tmp);
        }
        self.r_hist_buf = r_hist;
        self.v_bar_buf = out_tmp;
        for a in 0..m {
            let phi_a = &self.ports[a].1;
            for b in 0..=a {
                let col_b = &self.a_inv_phi[b * k..(b + 1) * k];
                let mut y = 0.0;
                for i in 0..k {
                    y += phi_a[i] * col_b[i];
                }
                self.y_port[a * m + b] = y;
                self.y_port[b * m + a] = y;
            }
        }
    }

    /// Back-substitute exact solved port forces `f_ext[0..m]` to update `(q, v, z)` with exact
    /// discrete energy conservation. Returns instantaneous radiated acoustic readout.
    fn commit(&mut self, f_ext: &[f64], dt: f64) -> f64 {
        let k = self.omega.len();
        let r = self.r_count;
        let m = self.ports.len();
        self.v_bar_buf.copy_from_slice(&self.v_free_full);
        for j in 0..m {
            let fj = f_ext[j];
            if fj != 0.0 {
                let col = &self.a_inv_phi[j * k..(j + 1) * k];
                for i in 0..k {
                    self.v_bar_buf[i] += fj * col[i];
                }
            }
        }
        // Update z^{n+1} = z^n + dt * G^T v_bar (contiguous channel-major dot!).
        for ri in 0..r {
            let g_row = &self.g_mat[ri * k..(ri + 1) * k];
            let mut gv = 0.0;
            for i in 0..k {
                gv += g_row[i] * self.v_bar_buf[i];
            }
            self.z[ri] += dt * gv;
        }
        // Update q^{n+1} = q^n + dt * v_bar, v^{n+1} = 2 v_bar - v^n, and compute readout.
        let mut out = 0.0;
        for i in 0..k {
            let vb = self.v_bar_buf[i];
            self.q[i] += dt * vb;
            self.v[i] = 2.0 * vb - self.v[i];
            out += self.readout[i] * vb;
        }
        out
    }

    /// Exact discrete Hamiltonian `H = 0.5 ||v||^2 + 0.5 q^T Omega^2 q + 0.5 ||z||^2`.
    fn energy(&self) -> f64 {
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

    /// Kinetic + linear potential energy fraction in modes above `freq_hz`.
    fn high_band_energy(&self, freq_hz: f64) -> f64 {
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

/// Atom 4: Constitutive effort-flow port law (`f = phi(e, state, ctrl)`).
#[derive(Clone, Debug)]
enum PortLawKind {
    /// Linear conductance `f = g * e` (resistor `g = 1/R`, viscous damper `g = r`).
    LinearConductance { g: f64 },
    /// External flow source `f = -value` (current / force / volume-velocity injection into `pos`).
    FlowSource { value: f64 },
    /// Nonlinear `tanh` transconductance / BJT differential pair:
    /// `f = i_sat * tanh((e - bias) / v_t)`. Strictly passive when `bias == 0`.
    TanhJunction { i_sat: f64, v_t: f64, bias: f64 },
    /// Voltage-controlled JFET channel (1176-class): `f = g_max * (1 - clamp(ctrl, 0, 0.96))^2 * e + asym * e^2`.
    JfetChannel { g_max: f64, ctrl: f64, asym: f64 },
    /// Exact González Discrete-Gradient Hertz / Hunt–Crossley unilateral contact!
    /// Tracks relative displacement `d` across port (`dd/dt = e_pos - e_neg`).
    /// Potential `Phi(delta) = K / (alpha + 1) * max(0, delta)^(alpha + 1)` with `delta = d - gap`.
    /// When `beta == 0`, energy conservation is exact to machine precision (`1e-14`)!
    UnilateralContact {
        stiffness: f64,
        alpha: f64,
        beta: f64,
        gap: f64,
        disp: f64,
        /// Optional external pusher position `x_drive` (e.g., moving stick/hammer/damper).
        drive_pos: f64,
        drive_vel: f64,
        /// Micro-buzz jitter for snare wires (passive stochastic perturbation when in contact).
        rattle_gain: f64,
    },
    /// Stribeck / Friedlander stick-slip bow friction at port velocity `e`:
    /// `v_rel = e - v_bow`, `f = f_normal * mu(v_rel)`.
    StribeckFriction {
        v_bow: f64,
        f_normal: f64,
        v_scale: f64,
        mu_static: f64,
        mu_dyn: f64,
    },
    /// Passive Bernoulli pressure-controlled valve (single reed / lip / vocal fold):
    /// `dp = p_supply - e`, `y = max(0, y_rest - dp / p_close)`, `f = -zeta * y * sign(dp) * sqrt(|dp|) + turb`.
    BernoulliValve {
        p_supply: f64,
        p_close: f64,
        y_rest: f64,
        zeta: f64,
        turbulence: f64,
        /// Optional coupled lip/fold mechanical displacement offset `y_mod` (added to `y_rest`).
        y_mod: f64,
    },
}

#[derive(Clone, Debug)]
struct PortLaw {
    port: Port,
    kind: PortLawKind,
    rng: Rng,
    noise_sample: f64,
}

impl PortLaw {
    fn new(port: Port, kind: PortLawKind, seed: u64) -> Self {
        Self {
            port,
            kind,
            rng: Rng::new(seed),
            noise_sample: 0.0,
        }
    }

    fn is_nonlinear(&self) -> bool {
        !matches!(
            self.kind,
            PortLawKind::LinearConductance { .. } | PortLawKind::FlowSource { .. }
        )
    }

    fn prepare_noise(&mut self) {
        self.noise_sample = self.rng.signed();
    }

    /// Evaluate `(f(e), df/de)` for nonlinear port laws at midpoint effort `e = e_pos - e_neg`.
    #[inline]
    fn eval_nl(&self, e: f64, dt: f64) -> (f64, f64) {
        match self.kind {
            PortLawKind::TanhJunction { i_sat, v_t, bias } => {
                let u = ((e - bias) / v_t).clamp(-20.0, 20.0);
                let t = u.tanh();
                let sech2 = (1.0 - t * t).max(1e-12);
                (i_sat * t, (i_sat / v_t) * sech2)
            }
            PortLawKind::JfetChannel { g_max, ctrl, asym } => {
                let c = ctrl.clamp(0.0, 0.96);
                let g = g_max * (1.0 - c) * (1.0 - c);
                let sat = (e * 1.6).tanh();
                let dsat = 1.6 * (1.0 - sat * sat);
                let f = g * (e + asym * e * sat);
                let df = g * (1.0 + asym * (sat + e * dsat));
                (f, df.max(1e-9))
            }
            PortLawKind::UnilateralContact {
                stiffness,
                alpha,
                beta,
                gap,
                disp,
                drive_pos,
                drive_vel,
                rattle_gain,
            } => {
                // Relative displacement d_prev = disp - drive_pos; velocity v_rel = e - drive_vel.
                // Contact occurs when delta = d - gap > 0 (body pushing against barrier/wire/hammer).
                let v_rel = e - drive_vel;
                let d0 = disp - drive_pos;
                let d1 = d0 + dt * v_rel;
                let delta0 = (d0 - gap).max(0.0);
                let delta1 = (d1 - gap).max(0.0);
                let delta_mid = (0.5 * (d0 + d1) - gap).max(0.0);

                if delta0 == 0.0 && delta1 == 0.0 {
                    return (0.0, 0.0);
                }

                // Exact González Discrete Gradient of Phi(delta) = K/(alpha+1) * delta^(alpha+1):
                let dd = d1 - d0;
                let (f_cons, df_cons) = if dd.abs() > 1e-11 {
                    let phi0 = stiffness * delta0.powf(alpha + 1.0) / (alpha + 1.0);
                    let phi1 = stiffness * delta1.powf(alpha + 1.0) / (alpha + 1.0);
                    let fc = (phi1 - phi0) / dd;
                    let dphi1_de = stiffness * delta1.powf(alpha) * dt;
                    let dfc = (dphi1_de * dd - (phi1 - phi0) * dt) / (dd * dd);
                    (fc, dfc.max(0.0))
                } else {
                    let fc = stiffness * delta_mid.powf(alpha);
                    let dfc =
                        stiffness * alpha * delta_mid.powf((alpha - 1.0).max(0.0)) * (0.5 * dt);
                    (fc, dfc.max(0.0))
                };

                // Passive Hunt–Crossley velocity dissipation: f_damp = beta * K * delta_mid^alpha * v_rel.
                let k_mid = stiffness * delta_mid.powf(alpha);
                let f_damp = beta * k_mid * v_rel;
                let df_damp = beta * k_mid;
                // Micro-rattle modulation ONLY while physically in contact (scales with |f_cons|).
                let rattle = rattle_gain * f_cons * self.noise_sample;
                (f_cons + f_damp + rattle, (df_cons + df_damp).max(0.0))
            }
            PortLawKind::StribeckFriction {
                v_bow,
                f_normal,
                v_scale,
                mu_static,
                mu_dyn,
            } => {
                if f_normal <= 1e-12 {
                    return (0.0, 0.0);
                }
                let vr = e - v_bow;
                let inv_s = 1.0 / v_scale.max(1e-4);
                let u = vr * inv_s;
                // Smooth Friedlander / Stribeck curve: steep stick around vr=0, falling to mu_dyn at slip.
                let a = u.abs();
                let exp_term = (-a).exp();
                let tanh_u = (2.5 * u).tanh();
                let mu = (mu_dyn + (mu_static - mu_dyn) * exp_term) * tanh_u;
                // Analytic derivative wrt e.
                let dtanh = 2.5 * inv_s * (1.0 - tanh_u * tanh_u);
                let dexp = if vr >= 0.0 { -inv_s } else { inv_s } * exp_term;
                let dmu = (mu_dyn + (mu_static - mu_dyn) * exp_term) * dtanh
                    + (mu_static - mu_dyn) * dexp * tanh_u;
                (f_normal * mu, f_normal * dmu)
            }
            PortLawKind::BernoulliValve {
                p_supply,
                p_close,
                y_rest,
                zeta,
                turbulence,
                y_mod,
            } => {
                // Flow leaving node into valve is -U_into_bore.
                // dp = p_supply - e; positive dp blows flow INTO the bore (negative flow leaving node).
                let dp = p_supply - e;
                let y = (y_rest + y_mod - dp / p_close.max(1e-4)).clamp(0.0, 2.0);
                let adp = dp.abs() + 1e-6;
                let sq = adp.sqrt();
                let sgn = if dp >= 0.0 { 1.0 } else { -1.0 };
                let u_flow = zeta * y * sgn * sq;
                // Flow-modulated aeroacoustic turbulence proportional to |U|.
                let turb = turbulence * u_flow.abs() * self.noise_sample;
                // Derivative d(-u_flow)/de = +du_flow/d(dp) * (-1) * (-1) = du_flow/d(dp).
                let dy_ddp = if y > 0.0 && y < 2.0 {
                    -1.0 / p_close.max(1e-4)
                } else {
                    0.0
                };
                let du_ddp = zeta * (dy_ddp * sgn * sq + 0.5 * y / sq);
                (-(u_flow + turb), du_ddp)
            }
            PortLawKind::LinearConductance { g } => (g * e, g),
            PortLawKind::FlowSource { value } => (-value, 0.0),
        }
    }

    fn commit(&mut self, e_bar: f64, dt: f64) {
        if let PortLawKind::UnilateralContact {
            disp,
            drive_pos,
            drive_vel,
            ..
        } = &mut self.kind
        {
            *disp += dt * e_bar;
            *drive_pos += dt * *drive_vel;
        }
    }

    fn potential_energy(&self) -> f64 {
        if let PortLawKind::UnilateralContact {
            stiffness,
            alpha,
            gap,
            disp,
            drive_pos,
            ..
        } = self.kind
        {
            let delta = (disp - drive_pos - gap).max(0.0);
            stiffness * delta.powf(alpha + 1.0) / (alpha + 1.0)
        } else {
            0.0
        }
    }
}

/// Atom 5: Power-conserving Dirac / scattering interconnection (`e_a f_a + e_b f_b = 0`).
#[derive(Clone, Debug)]
enum Junction {
    /// Ideal transformer: `e_b = ratio * e_a`, `f_a = -ratio * f_b`.
    Transformer { a: Port, b: Port, ratio: f64 },
    /// Ideal gyrator: `f_a = g * e_b`, `f_b = -g * e_a` (bridges electrical↔mechanical & mechanical↔acoustic).
    Gyrator { a: Port, b: Port, g: f64 },
    /// Lossless orthogonal Householder scattering matrix `Q = I - (2/m) 1 1^T` coupling `m` WaveLines.
    /// Operates directly on their boundary ports (`(waveline_idx, is_right_end)`).
    OrthogonalScatter { endpoints: Vec<(usize, bool)> },
}

/// Exact-sized reusable workspace for [`AtomicNetwork::step_sub`] (zero per-sample allocation AND
/// zero oversized fixed-stack memset!).
#[derive(Clone, Debug, Default)]
struct StepScratch {
    mat: Vec<f64>,
    rhs: Vec<f64>,
    u: Vec<f64>,
    u0: Vec<f64>,
    piv: Vec<usize>,
    u_nl_cols: Vec<f64>,
    z_eff: Vec<f64>,
    col_rhs: Vec<f64>,
    col_sol: Vec<f64>,
    jac: Vec<f64>,
}

/// Complete compiled 5-Atom physical network (ZERO instrument/effect concepts inside!).
#[derive(Clone, Debug)]
struct AtomicNetwork {
    /// Total Kirchhoff nodes including ground `0` (`num_nodes >= 1`).
    num_nodes: usize,
    storages: Vec<Storage>,
    wavelines: Vec<WaveLine>,
    modals: Vec<ModalField>,
    port_laws: Vec<PortLaw>,
    junctions: Vec<Junction>,
    /// Local oversampling factor (`1` for acoustic/modal/waveguide, `4` for stiff nonlinear circuits).
    oversample: usize,
    /// Indices of `port_laws` that are nonlinear (solved via Schur–Minty condensation).
    nl_indices: Vec<usize>,
    /// Last step node efforts `e[0..num_nodes]` (index 0 is always 0.0).
    last_efforts: Vec<f64>,
    /// Last step modal readouts.
    last_modal_out: Vec<f64>,
    /// Last step nonlinear solver residual (for diagnostics).
    max_nl_residual: f64,
    scratch: StepScratch,
}

impl AtomicNetwork {
    fn new(num_nodes: usize, oversample: usize) -> Self {
        Self {
            num_nodes: num_nodes.max(1),
            storages: Vec::new(),
            wavelines: Vec::new(),
            modals: Vec::new(),
            port_laws: Vec::new(),
            junctions: Vec::new(),
            oversample: oversample.max(1),
            nl_indices: Vec::new(),
            last_efforts: vec![0.0; num_nodes.max(1)],
            last_modal_out: Vec::new(),
            max_nl_residual: 0.0,
            scratch: StepScratch::default(),
        }
    }

    fn add_storage(&mut self, s: Storage) -> usize {
        let id = self.storages.len();
        self.storages.push(s);
        id
    }

    fn add_waveline(&mut self, w: WaveLine) -> usize {
        let id = self.wavelines.len();
        self.wavelines.push(w);
        id
    }

    fn add_modal(&mut self, mut m: ModalField) -> usize {
        m.sync_qav_from_q();
        let id = self.modals.len();
        self.modals.push(m);
        self.last_modal_out.push(0.0);
        id
    }

    fn add_port_law(&mut self, p: PortLaw) -> usize {
        let id = self.port_laws.len();
        if p.is_nonlinear() {
            self.nl_indices.push(id);
        }
        self.port_laws.push(p);
        id
    }

    fn add_junction(&mut self, j: Junction) -> usize {
        let id = self.junctions.len();
        self.junctions.push(j);
        id
    }

    /// Total discrete Hamiltonian energy stored across all 0D `Storage`, `ModalField`, and
    /// unilateral contact potentials.
    fn total_energy(&self) -> f64 {
        let mut h = 0.0;
        for s in &self.storages {
            h += s.energy();
        }
        for m in &self.modals {
            h += m.energy();
        }
        for p in &self.port_laws {
            h += p.potential_energy();
        }
        h
    }

    #[inline]
    fn stamp_conductance(mat: &mut [f64], dim: usize, port: Port, g: f64) {
        if port.pos > 0 {
            let p = port.pos - 1;
            mat[p * dim + p] += g;
            if port.neg > 0 {
                let n = port.neg - 1;
                mat[p * dim + n] -= g;
                mat[n * dim + p] -= g;
                mat[n * dim + n] += g;
            }
        } else if port.neg > 0 {
            let n = port.neg - 1;
            mat[n * dim + n] += g;
        }
    }

    #[inline]
    fn stamp_rhs(rhs: &mut [f64], port: Port, i_val: f64) {
        if port.pos > 0 {
            rhs[port.pos - 1] += i_val;
        }
        if port.neg > 0 {
            rhs[port.neg - 1] -= i_val;
        }
    }

    #[inline]
    fn stamp_gyrator(mat: &mut [f64], dim: usize, a: Port, b: Port, g: f64) {
        // f_a = +g * e_b, f_b = -g * e_a.
        let terms_a = [(a.pos, 1.0), (a.neg, -1.0)];
        let terms_b = [(b.pos, 1.0), (b.neg, -1.0)];
        for (na, sa) in terms_a {
            if na == 0 {
                continue;
            }
            for (nb, sb) in terms_b {
                if nb == 0 {
                    continue;
                }
                let r = na - 1;
                let c = nb - 1;
                mat[r * dim + c] += g * sa * sb;
                mat[c * dim + r] -= g * sa * sb;
            }
        }
    }

    /// Step the entire 5-atom network forward by one base audio sample (`1 / sr`).
    fn step(&mut self, sr: f64) {
        let os = self.oversample;
        let dt = 1.0 / (sr * os as f64);
        for _ in 0..os {
            self.step_sub(dt);
        }
    }

    fn step_sub(&mut self, dt: f64) {
        // 1. Prepare all WaveLines, ModalFields (Woodbury + Y_port), and PortLaw noise.
        for w in &mut self.wavelines {
            w.prepare();
        }
        for m in &mut self.modals {
            m.prepare(dt);
        }
        for p in &mut self.port_laws {
            p.prepare_noise();
        }

        // Check which WaveLine endpoints are directly owned by an OrthogonalScatter junction.
        let n_wl = self.wavelines.len();
        let mut scattered_endpoints = [(false, false); 32];
        debug_assert!(n_wl <= 32);
        for j in &self.junctions {
            if let Junction::OrthogonalScatter { endpoints } = j {
                for &(wi, is_right) in endpoints {
                    if is_right {
                        scattered_endpoints[wi].1 = true;
                    } else {
                        scattered_endpoints[wi].0 = true;
                    }
                }
            }
        }

        // 2. Assemble unified linear companion system M_lin * u = r_hist - C_nl^T f_nl (ZERO heap alloc!).
        let n_free = self.num_nodes - 1;
        let mut tr_indices = [0usize; 16];
        let mut n_tr = 0usize;
        for (ji, j) in self.junctions.iter().enumerate() {
            if matches!(j, Junction::Transformer { .. }) {
                tr_indices[n_tr] = ji;
                n_tr += 1;
            }
        }
        let mut modal_port_offsets = [0usize; 16];
        let mut n_mports = 0usize;
        for (mi, m) in self.modals.iter().enumerate() {
            modal_port_offsets[mi] = n_mports;
            n_mports += m.ports.len();
        }
        let dim = n_free + n_tr + n_mports;
        let m_nl = self.nl_indices.len();
        let mut sc = std::mem::take(&mut self.scratch);
        if sc.mat.len() < dim * dim {
            sc.mat.resize(dim * dim, 0.0);
        }
        if sc.rhs.len() < dim {
            sc.rhs.resize(dim, 0.0);
        }
        if sc.u.len() < dim {
            sc.u.resize(dim, 0.0);
            sc.u0.resize(dim, 0.0);
            sc.piv.resize(dim, 0);
            sc.col_rhs.resize(dim, 0.0);
            sc.col_sol.resize(dim, 0.0);
        }
        if sc.u_nl_cols.len() < m_nl * dim {
            sc.u_nl_cols.resize(m_nl * dim, 0.0);
        }
        if sc.z_eff.len() < m_nl * m_nl {
            sc.z_eff.resize(m_nl * m_nl, 0.0);
            sc.jac.resize(m_nl * m_nl, 0.0);
        }
        let mat_slice = &mut sc.mat[..dim * dim];
        let rhs_slice = &mut sc.rhs[..dim];
        mat_slice.fill(0.0);
        rhs_slice.fill(0.0);

        // Stamp tiny leakage only on completely floating nodes (keeps M_lin non-singular).
        for i in 0..n_free {
            mat_slice[i * dim + i] += 1e-12;
        }

        // Stamp Atom 1: Storage companions.
        for s in &self.storages {
            let (g, i_hist) = s.companion(dt);
            Self::stamp_conductance(mat_slice, dim, s.port, g);
            Self::stamp_rhs(rhs_slice, s.port, i_hist);
        }

        // Stamp Atom 2: WaveLine port companions (except endpoints handled by OrthogonalScatter).
        for (wi, w) in self.wavelines.iter().enumerate() {
            let ((gl, il), (gr, ir)) = w.companions();
            if !scattered_endpoints[wi].0 {
                Self::stamp_conductance(mat_slice, dim, w.port_left, gl);
                Self::stamp_rhs(rhs_slice, w.port_left, il);
            }
            if !scattered_endpoints[wi].1 {
                Self::stamp_conductance(mat_slice, dim, w.port_right, gr);
                Self::stamp_rhs(rhs_slice, w.port_right, ir);
            }
        }

        // Stamp linear Atom 4: LinearConductance and FlowSource.
        for p in &self.port_laws {
            match p.kind {
                PortLawKind::LinearConductance { g } => {
                    Self::stamp_conductance(mat_slice, dim, p.port, g);
                }
                PortLawKind::FlowSource { value } => {
                    Self::stamp_rhs(rhs_slice, p.port, value);
                }
                _ => {}
            }
        }

        // Stamp Atom 5: Transformers & Gyrators.
        let tr_off = n_free;
        for (ti, &ji) in tr_indices[..n_tr].iter().enumerate() {
            if let Junction::Transformer { a, b, ratio } = self.junctions[ji] {
                let row = tr_off + ti;
                for (node, sgn) in [(a.pos, -ratio), (a.neg, ratio), (b.pos, 1.0), (b.neg, -1.0)] {
                    if node > 0 {
                        let c = node - 1;
                        mat_slice[c * dim + row] += sgn;
                        mat_slice[row * dim + c] += sgn;
                    }
                }
            }
        }
        for j in &self.junctions {
            if let Junction::Gyrator { a, b, g } = *j {
                Self::stamp_gyrator(mat_slice, dim, a, b, g);
            }
        }

        // Stamp Atom 3: ModalField exact Woodbury mobility ports (`P e - Y_port F = v_free`).
        let mod_off = n_free + n_tr;
        for (mi, m) in self.modals.iter().enumerate() {
            let base = mod_off + modal_port_offsets[mi];
            let mp = m.ports.len();
            for j in 0..mp {
                let row = base + j;
                let port = m.ports[j].0;
                if port.pos > 0 {
                    let c = port.pos - 1;
                    mat_slice[c * dim + row] += 1.0;
                    mat_slice[row * dim + c] += 1.0;
                }
                if port.neg > 0 {
                    let c = port.neg - 1;
                    mat_slice[c * dim + row] -= 1.0;
                    mat_slice[row * dim + c] -= 1.0;
                }
                for k in 0..mp {
                    mat_slice[row * dim + (base + k)] -= m.y_port[j * mp + k];
                }
                rhs_slice[row] = m.v_free_port[j];
            }
        }

        // 3. Schur Condensation onto ACTIVE nonlinear PortLaws via single in-place LU!
        let u = &mut sc.u[..dim];

        if dim > 0 {
            let lu = mat_slice;
            let piv = &mut sc.piv[..dim];
            for (i, slot) in piv.iter_mut().enumerate().take(dim) {
                *slot = i;
            }
            let mut lu_ok = true;
            for col in 0..dim {
                let mut best_r = col;
                let mut best_v = lu[col * dim + col].abs();
                for r in (col + 1)..dim {
                    let v = lu[r * dim + col].abs();
                    if v > best_v {
                        best_v = v;
                        best_r = r;
                    }
                }
                if !(best_v > 1e-18 && best_v.is_finite()) {
                    lu_ok = false;
                    break;
                }
                if best_r != col {
                    piv.swap(col, best_r);
                    for c in 0..dim {
                        lu.swap(col * dim + c, best_r * dim + c);
                    }
                }
                let inv_p = 1.0 / lu[col * dim + col];
                for r in (col + 1)..dim {
                    let factor = lu[r * dim + col] * inv_p;
                    lu[r * dim + col] = factor;
                    for c in (col + 1)..dim {
                        lu[r * dim + c] -= factor * lu[col * dim + c];
                    }
                }
            }

            let lu_solve = |b: &[f64], out: &mut [f64]| {
                if !lu_ok {
                    out.fill(0.0);
                    return;
                }
                for i in 0..dim {
                    let mut s = b[piv[i]];
                    for j in 0..i {
                        s -= lu[i * dim + j] * out[j];
                    }
                    out[i] = s;
                }
                for i in (0..dim).rev() {
                    let mut s = out[i];
                    for j in (i + 1)..dim {
                        s -= lu[i * dim + j] * out[j];
                    }
                    out[i] = s / lu[i * dim + i];
                }
            };

            // Solve open-circuit u0 = M_lin^{-1} r_hist.
            let u0 = &mut sc.u0[..dim];
            lu_solve(rhs_slice, u0);

            // Exact Active-Set Pruning: skip UnilateralContact ports that are strictly separated
            // at both t^n and predicted t^{n+1} (f == 0 identically!).
            let mut active = [0usize; 32];
            let mut e0 = [0.0f64; 32];
            let mut n_act = 0usize;
            for j in 0..m_nl {
                let idx = self.nl_indices[j];
                let pj = self.port_laws[idx].port;
                let ep = if pj.pos > 0 { u0[pj.pos - 1] } else { 0.0 };
                let en = if pj.neg > 0 { u0[pj.neg - 1] } else { 0.0 };
                let e0_j = ep - en;
                let is_active = match self.port_laws[idx].kind {
                    PortLawKind::UnilateralContact {
                        gap,
                        disp,
                        drive_pos,
                        drive_vel,
                        ..
                    } => {
                        let d0 = disp - drive_pos;
                        let d1_pred = d0 + dt * (e0_j - drive_vel);
                        d0 > gap - 1e-6 || d1_pred > gap - 1e-6
                    }
                    _ => true,
                };
                if is_active {
                    active[n_act] = idx;
                    e0[n_act] = e0_j;
                    n_act += 1;
                }
            }

            if n_act == 0 {
                u.copy_from_slice(u0);
            } else {
                // Build U_nl columns ONLY for the `n_act` active nonlinear ports (exact-sized scratch!).
                let u_nl_cols = &mut sc.u_nl_cols[..n_act * dim];
                let z_eff = &mut sc.z_eff[..n_act * n_act];
                let col_rhs = &mut sc.col_rhs[..dim];
                let col_sol = &mut sc.col_sol[..dim];

                for j in 0..n_act {
                    let pj = self.port_laws[active[j]].port;
                    col_rhs.fill(0.0);
                    if pj.pos > 0 {
                        col_rhs[pj.pos - 1] = 1.0;
                    }
                    if pj.neg > 0 {
                        col_rhs[pj.neg - 1] = -1.0;
                    }
                    lu_solve(col_rhs, col_sol);
                    u_nl_cols[j * dim..(j + 1) * dim].copy_from_slice(col_sol);
                }

                for i in 0..n_act {
                    let pi = self.port_laws[active[i]].port;
                    for j in 0..n_act {
                        let col = &u_nl_cols[j * dim..(j + 1) * dim];
                        let vp = if pi.pos > 0 { col[pi.pos - 1] } else { 0.0 };
                        let vn = if pi.neg > 0 { col[pi.neg - 1] } else { 0.0 };
                        z_eff[i * n_act + j] = vp - vn;
                    }
                }

                // Solve the condensed n_act-dimensional Minty/Newton system:
                //   R(e_nl) := e_nl + Z_eff * f_nl(e_nl) - e0 = 0
                let mut e_nl = [0.0f64; 32];
                let mut f_nl = [0.0f64; 32];
                for j in 0..n_act {
                    let pj = self.port_laws[active[j]].port;
                    e_nl[j] = self.last_efforts[pj.pos] - self.last_efforts[pj.neg];
                }

                if n_act == 1 {
                    let idx = active[0];
                    let z0 = z_eff[0];
                    let rhs0 = e0[0];
                    let mut x = e_nl[0];
                    for _ in 0..16 {
                        let (f, df) = self.port_laws[idx].eval_nl(x, dt);
                        let res = x + z0 * f - rhs0;
                        if res.abs() < 1e-12 {
                            f_nl[0] = f;
                            e_nl[0] = x;
                            break;
                        }
                        let mut jac = 1.0 + z0 * df;
                        if jac.abs() < 0.05 {
                            jac = if jac >= 0.0 { 0.05 } else { -0.05 };
                        }
                        let step = (res / jac).clamp(-20.0, 20.0);
                        let mut alpha = 1.0;
                        for _ in 0..5 {
                            let cand = x - alpha * step;
                            let (fc, _) = self.port_laws[idx].eval_nl(cand, dt);
                            if (cand + z0 * fc - rhs0).abs() < res.abs() || alpha < 0.1 {
                                x = cand;
                                f_nl[0] = fc;
                                break;
                            }
                            alpha *= 0.5;
                        }
                        e_nl[0] = x;
                    }
                    let (f_end, _) = self.port_laws[idx].eval_nl(e_nl[0], dt);
                    f_nl[0] = f_end;
                    let res = (e_nl[0] + z0 * f_end - rhs0).abs();
                    self.max_nl_residual = self.max_nl_residual.max(res);
                } else {
                    // Zero-allocation exact-sized damped semismooth Newton on n_act x n_act!
                    let mut df_diag = [0.0f64; 32];
                    let jac = &mut sc.jac[..n_act * n_act];
                    let mut res_vec = [0.0f64; 32];
                    let mut delta = [0.0f64; 32];
                    let mut cand = [0.0f64; 32];
                    let mut cand_f = [0.0f64; 32];
                    for _ in 0..12 {
                        for i in 0..n_act {
                            let (fi, dfi) = self.port_laws[active[i]].eval_nl(e_nl[i], dt);
                            f_nl[i] = fi;
                            df_diag[i] = dfi;
                        }
                        let mut max_r = 0.0f64;
                        for i in 0..n_act {
                            let mut zf = 0.0;
                            for j in 0..n_act {
                                zf += z_eff[i * n_act + j] * f_nl[j];
                            }
                            let ri = e_nl[i] + zf - e0[i];
                            res_vec[i] = ri;
                            max_r = max_r.max(ri.abs());
                        }
                        if max_r < 1e-11 {
                            break;
                        }
                        for i in 0..n_act {
                            for j in 0..n_act {
                                jac[i * n_act + j] = (if i == j { 1.0 } else { 0.0 })
                                    + z_eff[i * n_act + j] * df_diag[j];
                            }
                        }
                        // Small in-place GEPP solve `jac * delta = res_vec` (zero heap alloc!).
                        let mut b_rhs = res_vec;
                        let mut ok = true;
                        for col in 0..n_act {
                            let mut p = col;
                            let mut best = jac[col * n_act + col].abs();
                            for r in (col + 1)..n_act {
                                let v = jac[r * n_act + col].abs();
                                if v > best {
                                    best = v;
                                    p = r;
                                }
                            }
                            if best < 1e-15 || !best.is_finite() {
                                ok = false;
                                break;
                            }
                            if p != col {
                                for c in col..n_act {
                                    jac.swap(col * n_act + c, p * n_act + c);
                                }
                                b_rhs.swap(col, p);
                            }
                            let inv = 1.0 / jac[col * n_act + col];
                            for r in (col + 1)..n_act {
                                let fac = jac[r * n_act + col] * inv;
                                for c in (col + 1)..n_act {
                                    jac[r * n_act + c] -= fac * jac[col * n_act + c];
                                }
                                b_rhs[r] -= fac * b_rhs[col];
                            }
                        }
                        if !ok {
                            break;
                        }
                        for i in (0..n_act).rev() {
                            let mut s = b_rhs[i];
                            for c in (i + 1)..n_act {
                                s -= jac[i * n_act + c] * delta[c];
                            }
                            delta[i] = s / jac[i * n_act + i];
                        }

                        let mut alpha = 1.0;
                        for _ in 0..4 {
                            for i in 0..n_act {
                                cand[i] = e_nl[i] - alpha * delta[i].clamp(-50.0, 50.0);
                                cand_f[i] = self.port_laws[active[i]].eval_nl(cand[i], dt).0;
                            }
                            let mut cand_r = 0.0f64;
                            for i in 0..n_act {
                                let mut zf = 0.0;
                                for j in 0..n_act {
                                    zf += z_eff[i * n_act + j] * cand_f[j];
                                }
                                cand_r = cand_r.max((cand[i] + zf - e0[i]).abs());
                            }
                            if cand_r < max_r || alpha < 0.15 {
                                e_nl[..n_act].copy_from_slice(&cand[..n_act]);
                                f_nl[..n_act].copy_from_slice(&cand_f[..n_act]);
                                break;
                            }
                            alpha *= 0.5;
                        }
                    }
                    let mut final_r = 0.0f64;
                    for i in 0..n_act {
                        f_nl[i] = self.port_laws[active[i]].eval_nl(e_nl[i], dt).0;
                    }
                    for i in 0..n_act {
                        let mut zf = 0.0;
                        for j in 0..n_act {
                            zf += z_eff[i * n_act + j] * f_nl[j];
                        }
                        final_r = final_r.max((e_nl[i] + zf - e0[i]).abs());
                    }
                    self.max_nl_residual = self.max_nl_residual.max(final_r);
                }

                // Back-substitute full island vector u = u0 - U_nl * f_nl.
                u.copy_from_slice(u0);
                for j in 0..n_act {
                    let fj = f_nl[j];
                    let col = &u_nl_cols[j * dim..(j + 1) * dim];
                    for k in 0..dim {
                        u[k] -= fj * col[k];
                    }
                }
            }
        }

        // 4. Store node efforts & commit every Atom!
        self.last_efforts[0] = 0.0;
        self.last_efforts[1..=n_free].copy_from_slice(&u[..n_free]);

        for s in &mut self.storages {
            let e_bar = self.last_efforts[s.port.pos] - self.last_efforts[s.port.neg];
            s.commit(e_bar, dt);
        }

        for p in &mut self.port_laws {
            let e_bar = self.last_efforts[p.port.pos] - self.last_efforts[p.port.neg];
            p.commit(e_bar, dt);
        }

        for (mi, m) in self.modals.iter_mut().enumerate() {
            let base = mod_off + modal_port_offsets[mi];
            let mp = m.ports.len();
            let f_slice = &u[base..base + mp];
            self.last_modal_out[mi] = m.commit(f_slice, dt);
        }
        self.scratch = sc;

        // Compute Householder OrthogonalScatter targets for any scattered WaveLine endpoints (zero alloc).
        let mut wl_e_left = [0.0f64; 32];
        let mut wl_e_right = [0.0f64; 32];
        for (wi, w) in self.wavelines.iter().enumerate() {
            wl_e_left[wi] = self.last_efforts[w.port_left.pos] - self.last_efforts[w.port_left.neg];
            wl_e_right[wi] =
                self.last_efforts[w.port_right.pos] - self.last_efforts[w.port_right.neg];
        }

        for j in &self.junctions {
            if let Junction::OrthogonalScatter { endpoints } = j {
                let m = endpoints.len();
                if m == 0 {
                    continue;
                }
                // Householder orthogonal scattering Q = I - (2/m) 1 1^T (exact energy norm preserving!).
                let mut sum_b = 0.0;
                for &(wi, is_right) in endpoints {
                    let b = if is_right {
                        self.wavelines[wi].b_right_out
                    } else {
                        self.wavelines[wi].b_left_out
                    };
                    sum_b += b;
                }
                let mean2 = (2.0 / m as f64) * sum_b;
                for &(wi, is_right) in endpoints {
                    let b = if is_right {
                        self.wavelines[wi].b_right_out
                    } else {
                        self.wavelines[wi].b_left_out
                    };
                    // Outgoing reflected wave a_new = b - mean2, and since commit uses a = 2*e - b,
                    // setting e_eff = 0.5 * (a_new + b) + external tap from port_left/right works seamlessly!
                    let tap = if is_right {
                        wl_e_right[wi]
                    } else {
                        wl_e_left[wi]
                    };
                    let a_new = (b - mean2) + tap;
                    let e_eff = 0.5 * (a_new + b);
                    if is_right {
                        wl_e_right[wi] = e_eff;
                    } else {
                        wl_e_left[wi] = e_eff;
                    }
                }
            }
        }

        for (wi, w) in self.wavelines.iter_mut().enumerate() {
            w.commit(wl_e_left[wi], wl_e_right[wi]);
        }
    }
}

// =================================================================================================
// SECTION 2: GEOMETRY-TO-MODAL COMPILER (DEC CotangentOperator -> Modes + Monge–Ampère Airy QAV!)
// =================================================================================================

/// Extracted DEC modal continuum ready to instantiate an Atom-3 [`ModalField`].
struct DecModalData {
    omega: Vec<f64>,
    sigma: Vec<f64>,
    /// `mode_shapes[k][v]` = M-orthonormal eigenmode `phi_k(v)`.
    mode_shapes: Vec<Vec<f64>>,
    airy: Vec<AiryChannel>,
}

/// Configuration for compiling a 3D triangle mesh through Kerf's [`CotangentOperator`].
#[derive(Clone, Copy, Debug)]
struct DecCompileSpec {
    k_stretch: f64,
    k_bend: f64,
    freq_scale_hz: f64,
    decay_base: f64,
    decay_hf: f64,
    num_modes: usize,
    airy_channels: usize,
    airy_rank: usize,
    airy_strength: f64,
}

/// Compile ANY 3D triangle mesh `(positions, triangles)` through Kerf's real
/// [`CotangentOperator`] into generalized bending+stretch eigenmodes AND exact discrete
/// tangent-plane Monge–Ampère Airy stress coupling channels `B^(r)`!
fn compile_dec_mesh_to_modal(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    pinned: &[bool],
    spec: DecCompileSpec,
) -> DecModalData {
    let DecCompileSpec {
        k_stretch,
        k_bend,
        freq_scale_hz,
        decay_base,
        decay_hf,
        num_modes,
        airy_channels,
        airy_rank,
        airy_strength,
    } = spec;
    let op = CotangentOperator::try_build(positions, triangles, CotangentConfig::default())
        .expect("build CotangentOperator");
    let n = op.vertex_count();
    let mass = op.mass();

    let free_verts: Vec<usize> = (0..n).filter(|&i| !pinned[i] && mass[i] > 1e-14).collect();
    let nf = free_verts.len();
    let mut inv_sqrt_m = vec![0.0; nf];
    for (idx, &v) in free_verts.iter().enumerate() {
        inv_sqrt_m[idx] = 1.0 / mass[v].sqrt();
    }

    // Build reduced symmetric matrix S = M^{-1/2} (k_s L_+ + k_b L_+ M^{-1} L_+) M^{-1/2}
    // AND pure biharmonic matrix B_mat = M^{-1/2} (L_+ M^{-1} L_+) M^{-1/2} for Airy stress modes!
    let mut s_mat = vec![0.0; nf * nf];
    let mut bih_mat = vec![0.0; nf * nf];
    let mut e_vec = vec![0.0; n];
    let mut l_out = vec![0.0; n];
    let mut b_out = vec![0.0; n];
    let mut scratch = vec![0.0; n];

    for (col_idx, &v_col) in free_verts.iter().enumerate() {
        e_vec[v_col] = inv_sqrt_m[col_idx];
        op.apply_positive(&e_vec, &mut l_out).unwrap();
        op.apply_bilaplacian_scaled(&e_vec, &mut scratch, &mut b_out)
            .unwrap();
        for (row_idx, &v_row) in free_verts.iter().enumerate() {
            let ism = inv_sqrt_m[row_idx];
            s_mat[row_idx * nf + col_idx] =
                ism * (k_stretch * l_out[v_row] + k_bend * b_out[v_row]);
            bih_mat[row_idx * nf + col_idx] = ism * b_out[v_row];
        }
        e_vec[v_col] = 0.0;
    }
    // Symmetrize to machine precision.
    for i in 0..nf {
        for j in (i + 1)..nf {
            let avg_s = 0.5 * (s_mat[i * nf + j] + s_mat[j * nf + i]);
            s_mat[i * nf + j] = avg_s;
            s_mat[j * nf + i] = avg_s;
            let avg_b = 0.5 * (bih_mat[i * nf + j] + bih_mat[j * nf + i]);
            bih_mat[i * nf + j] = avg_b;
            bih_mat[j * nf + i] = avg_b;
        }
    }

    let (evals, evecs) = symmetric_eigen(&s_mat, nf);
    // Filter out rigid/near-zero modes (`lambda > 1e-6 * max_eval`) and keep `num_modes`.
    let max_ev = evals.last().copied().unwrap_or(1.0).max(1e-12);
    let mut valid_idx: Vec<usize> = (0..nf).filter(|&k| evals[k] > 1e-6 * max_ev).collect();
    valid_idx.truncate(num_modes);
    let k_modes = valid_idx.len();
    let lam0 = evals[valid_idx[0]].max(1e-12);

    let mut omega = Vec::with_capacity(k_modes);
    let mut sigma = Vec::with_capacity(k_modes);
    let mut mode_shapes = Vec::with_capacity(k_modes);

    for &idx in &valid_idx {
        let ratio = (evals[idx] / lam0).sqrt();
        let f_hz = (freq_scale_hz * ratio).min(0.42 * SR);
        let w = TAU * f_hz;
        omega.push(w);
        sigma.push(decay_base + decay_hf * (f_hz / 1000.0).powi(2));

        let mut phi = vec![0.0; n];
        for (ri, &v) in free_verts.iter().enumerate() {
            phi[v] = evecs[ri * nf + idx] * inv_sqrt_m[ri];
        }
        // Normalize so `max_v |phi(v)|` is order 1 (while keeping relative M-normalization).
        mode_shapes.push(phi);
    }

    // Compute exact discrete tangent-plane Monge–Ampère Airy coupling channels if requested!
    let mut airy = Vec::new();
    if airy_channels > 0 && airy_strength > 0.0 && k_modes >= 4 {
        // Compute vertex normals and local 2D quadratic-jet Hessian stencils on each vertex.
        let mut normals = vec![[0.0f64; 3]; n];
        for &[a, b, c] in triangles {
            let pa = positions[a as usize];
            let pb = positions[b as usize];
            let pc = positions[c as usize];
            let ab = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let ac = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let cr = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            for vi in [a as usize, b as usize, c as usize] {
                normals[vi][0] += cr[0];
                normals[vi][1] += cr[1];
                normals[vi][2] += cr[2];
            }
        }
        for nrm in &mut normals {
            let l = (nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2])
                .sqrt()
                .max(1e-12);
            nrm[0] /= l;
            nrm[1] /= l;
            nrm[2] /= l;
        }

        // Precompute per-vertex local tangent coordinates for 1-ring + 2-ring neighborhood so 5-coeff
        // quadratic jet `(g1, g2, h11/2, h12, h22/2)` is well-conditioned.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (v, neighbors) in adj.iter_mut().enumerate() {
            for edge_i in op.row_range(v) {
                neighbors.push(op.col_idx()[edge_i]);
            }
        }

        // For each vertex v, store `(neighbor_idx, w_h11, w_h12, w_h22)` so H(phi)_v is linear in phi.
        let mut h_stencils: Vec<Vec<(usize, [f64; 3])>> = vec![Vec::new(); n];
        for v in 0..n {
            let nrm = normals[v];
            let ref_axis = if nrm[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let e1_raw = [
                nrm[1] * ref_axis[2] - nrm[2] * ref_axis[1],
                nrm[2] * ref_axis[0] - nrm[0] * ref_axis[2],
                nrm[0] * ref_axis[1] - nrm[1] * ref_axis[0],
            ];
            let l1 = (e1_raw[0] * e1_raw[0] + e1_raw[1] * e1_raw[1] + e1_raw[2] * e1_raw[2])
                .sqrt()
                .max(1e-12);
            let e1 = [e1_raw[0] / l1, e1_raw[1] / l1, e1_raw[2] / l1];
            let e2 = [
                nrm[1] * e1[2] - nrm[2] * e1[1],
                nrm[2] * e1[0] - nrm[0] * e1[2],
                nrm[0] * e1[1] - nrm[1] * e1[0],
            ];

            // Gather 1-ring and 2-ring neighbors (deduplicated).
            let mut nbrs = Vec::new();
            for &u in &adj[v] {
                if u != v && !nbrs.contains(&u) {
                    nbrs.push(u);
                }
                for &w in &adj[u] {
                    if w != v && !nbrs.contains(&w) {
                        nbrs.push(w);
                    }
                }
            }
            if nbrs.len() < 5 {
                continue;
            }
            // Normal equations A^T A (5 x 5) for [u, w, 0.5 u^2, u w, 0.5 w^2].
            let mut ata = [0.0f64; 25];
            let mut rows = Vec::with_capacity(nbrs.len());
            for &nb in &nbrs {
                let d = [
                    positions[nb][0] - positions[v][0],
                    positions[nb][1] - positions[v][1],
                    positions[nb][2] - positions[v][2],
                ];
                let u = d[0] * e1[0] + d[1] * e1[1] + d[2] * e1[2];
                let w = d[0] * e2[0] + d[1] * e2[1] + d[2] * e2[2];
                let dist2 = u * u + w * w + 1e-9;
                let wt = 1.0 / dist2;
                let row = [u, w, 0.5 * u * u, u * w, 0.5 * w * w];
                for a in 0..5 {
                    for b in 0..5 {
                        ata[a * 5 + b] += wt * row[a] * row[b];
                    }
                }
                rows.push((nb, wt, row));
            }
            for a in 0..5 {
                ata[a * 5 + a] += 1e-6;
            }
            // Solve for rows 2, 3, 4 of (A^T A)^{-1} to get linear weights for (h11, h12, h22).
            let mut inv_rows = [[0.0f64; 5]; 3];
            let mut ok_all = true;
            for h_idx in 0..3 {
                let mut ata_copy = ata;
                let mut rhs = [0.0; 5];
                rhs[2 + h_idx] = 1.0;
                if solve_spd(&mut ata_copy, 5, &mut rhs) {
                    inv_rows[h_idx] = rhs;
                } else {
                    ok_all = false;
                }
            }
            if !ok_all {
                continue;
            }
            let mut sum_w = [0.0; 3];
            for (nb, wt, row) in rows {
                let mut w3 = [0.0; 3];
                for h_idx in 0..3 {
                    let dot: f64 = inv_rows[h_idx]
                        .iter()
                        .zip(row.iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    w3[h_idx] = wt * dot;
                    sum_w[h_idx] += w3[h_idx];
                }
                h_stencils[v].push((nb, w3));
            }
            // Subtract sum_w on center vertex v so constant functions have zero Hessian.
            h_stencils[v].push((v, [-sum_w[0], -sum_w[1], -sum_w[2]]));
        }

        // Evaluate discrete Hessian (h11, h12, h22) for every transverse eigenmode phi_k.
        let mut hess: Vec<Vec<[f64; 3]>> = vec![vec![[0.0; 3]; n]; k_modes];
        for k in 0..k_modes {
            let phi = &mode_shapes[k];
            for v in 0..n {
                let mut h = [0.0; 3];
                for &(nb, w3) in &h_stencils[v] {
                    let val = phi[nb];
                    h[0] += w3[0] * val;
                    h[1] += w3[1] * val;
                    h[2] += w3[2] * val;
                }
                hess[k][v] = h;
            }
        }

        // Extract biharmonic Airy stress eigenmodes psi_r of `L_+ M^{-1} L_+`.
        let (b_evals, b_evecs) = symmetric_eigen(&bih_mat, nf);
        let max_b = b_evals.last().copied().unwrap_or(1.0).max(1e-12);
        let airy_idxs: Vec<usize> = (0..nf)
            .filter(|&i| b_evals[i] > 1e-6 * max_b)
            .take(airy_channels)
            .collect();

        let mut raw_channels = Vec::new();
        let mut max_frob = 0.0f64;
        for &a_idx in &airy_idxs {
            let mu_r = b_evals[a_idx].max(1e-12);
            let mut psi = vec![0.0; n];
            for (ri, &v) in free_verts.iter().enumerate() {
                psi[v] = b_evecs[ri * nf + a_idx] * inv_sqrt_m[ri];
            }
            // Exact discrete Monge–Ampère projection in energy-normalized coordinates
            // B_hat^(r)_{ij} = (1 / (omega_i * omega_j * sqrt(mu_r))) * sum_v M_v * psi_r(v) * [phi_i, phi_j]_v
            // so rank-p truncation optimizes energy-to-energy mode transfer (not the UV omega_max^2 tail!).
            let inv_sqrt_mu = 1.0 / mu_r.sqrt();
            let mut b_hat = vec![0.0; k_modes * k_modes];
            for i in 0..k_modes {
                let inv_wi = 1.0 / omega[i].max(1.0);
                for j in 0..=i {
                    let inv_wj = 1.0 / omega[j].max(1.0);
                    let mut acc = 0.0;
                    for v in 0..n {
                        let wv = mass[v] * psi[v];
                        if wv == 0.0 {
                            continue;
                        }
                        let hi = hess[i][v];
                        let hj = hess[j][v];
                        let bracket = hi[0] * hj[2] + hi[2] * hj[0] - 2.0 * hi[1] * hj[1];
                        acc += wv * bracket;
                    }
                    let val = inv_sqrt_mu * inv_wi * inv_wj * acc;
                    b_hat[i * k_modes + j] = val;
                    b_hat[j * k_modes + i] = val;
                }
            }
            let frob = b_hat.iter().map(|x| x * x).sum::<f64>().sqrt();
            max_frob = max_frob.max(frob);
            raw_channels.push(b_hat);
        }

        // Compress each energy-weighted B_hat^(r) to its top `airy_rank` eigenpairs, then map
        // back to displacement coordinates u_{rm, k} = omega_k * u_hat_{rm, k} so
        // u_{rm}^T q == u_hat_{rm}^T (Omega q) and tilde{B}^(r) stays strictly symmetric!
        let norm = max_frob.max(1e-12);
        for b_hat in raw_channels {
            let scaled: Vec<f64> = b_hat.iter().map(|x| x / norm).collect();
            let (be, bv) = symmetric_eigen(&scaled, k_modes);
            let mut order: Vec<usize> = (0..k_modes).collect();
            order.sort_by(|&a, &b| be[b].abs().total_cmp(&be[a].abs()));
            order.truncate(airy_rank.min(k_modes));
            let mut lambdas = Vec::with_capacity(order.len());
            let mut vecs = Vec::with_capacity(order.len());
            for &oi in &order {
                if be[oi].abs() > 1e-6 {
                    lambdas.push(be[oi]);
                    let mut u = vec![0.0; k_modes];
                    for r in 0..k_modes {
                        u[r] = omega[r] * bv[r * k_modes + oi];
                    }
                    vecs.push(u);
                }
            }
            if !lambdas.is_empty() {
                airy.push(AiryChannel {
                    sqrt_c: airy_strength.sqrt(),
                    lambdas,
                    vecs,
                });
            }
        }
    }

    DecModalData {
        omega,
        sigma,
        mode_shapes,
        airy,
    }
}

/// Build a procedural 3D curved cymbal mesh (raised central bell + sweeping bow + subtle hammered
/// height asymmetry breaking exact rotational degeneracy).
fn build_cymbal_mesh(
    n_rad: usize,
    n_ang: usize,
    radius: f64,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<bool>) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut pinned = Vec::new();
    // Center bell mount (pinned).
    pos.push([0.0, 0.0, 0.045]);
    pinned.push(true);

    for ir in 1..=n_rad {
        let r_frac = ir as f64 / n_rad as f64;
        let r = radius * r_frac;
        for ia in 0..n_ang {
            let th = TAU * (ia as f64) / (n_ang as f64);
            // Bell profile + bow taper + realistic subtle hand-hammering asymmetry.
            let bell = 0.042 * (-((r_frac / 0.28).powi(2))).exp();
            let bow = 0.018 * (1.0 - r_frac * r_frac);
            let hammer =
                0.0018 * (3.0 * th + 5.0 * r_frac).sin() + 0.0011 * (7.0 * th - 9.0 * r_frac).cos();
            pos.push([r * th.cos(), r * th.sin(), bell + bow + hammer]);
            pinned.push(false);
        }
    }

    // Center fan.
    for ia in 0..n_ang {
        let a = 1 + ia;
        let b = 1 + ((ia + 1) % n_ang);
        tris.push([0, a as u32, b as u32]);
    }
    // Annular rings.
    for ir in 1..n_rad {
        let row0 = 1 + (ir - 1) * n_ang;
        let row1 = 1 + ir * n_ang;
        for ia in 0..n_ang {
            let next = (ia + 1) % n_ang;
            let a = (row0 + ia) as u32;
            let b = (row0 + next) as u32;
            let c = (row1 + ia) as u32;
            let d = (row1 + next) as u32;
            tris.push([a, c, b]);
            tris.push([b, c, d]);
        }
    }
    (pos, tris, pinned)
}

/// Build an "impossible" 3D twisted hyperbolic-paraboloid glass sculpture mesh (clamped at 2 opposite corners).
fn build_twisted_sculpture_mesh(nx: usize, ny: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<bool>) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut pinned = Vec::new();
    for iy in 0..ny {
        let v = (iy as f64 / (ny - 1) as f64) * 2.0 - 1.0;
        for ix in 0..nx {
            let u = (ix as f64 / (nx - 1) as f64) * 2.0 - 1.0;
            let twist = 0.35 * (u * u - v * v) + 0.12 * (2.0 * u * v).sin();
            pos.push([0.32 * u, 0.24 * v, 0.18 * twist]);
            pinned.push((ix == 0 && iy == 0) || (ix == nx - 1 && iy == ny - 1));
        }
    }
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let a = (iy * nx + ix) as u32;
            let b = a + 1;
            let c = ((iy + 1) * nx + ix) as u32;
            let d = c + 1;
            tris.push([a, b, d]);
            tris.push([a, d, c]);
        }
    }
    (pos, tris, pinned)
}

type CircularMembraneModes = (
    Vec<f64>,
    Vec<f64>,
    Vec<AiryChannel>,
    Vec<Vec<f64>>,
    Vec<f64>,
);

/// Spectral-geometry Bessel circular membrane generator (`J_m(j_{m,n} r) cos/sin(m theta)`),
/// with optional asymmetric lug tension perturbation breaking exact rotational degeneracy.
fn build_circular_membrane_modes(
    f01_hz: f64,
    num_modes: usize,
    decay_base: f64,
    decay_hf: f64,
    lug_asymmetry: f64,
    qav_strength: f64,
    port_coords: &[(f64, f64)], // (r_norm in [0, 0.95], theta)
) -> CircularMembraneModes {
    // Exact first zeros j_{m,n} / j_{0,1} of Bessel functions J_m(x).
    const BESSEL: &[(usize, f64)] = &[
        (0, 1.0000),
        (1, 1.5933),
        (2, 2.1355),
        (0, 2.2954),
        (3, 2.6531),
        (1, 2.9173),
        (4, 3.1555),
        (2, 3.5001),
        (0, 3.5985),
        (5, 3.6475),
        (3, 4.0589),
        (6, 4.1317),
        (1, 4.2304),
        (4, 4.6010),
        (7, 4.6095),
        (2, 4.8318),
        (0, 4.9033),
        (8, 5.0825),
        (5, 5.1309),
        (3, 5.4119),
        (1, 5.5427),
        (9, 5.5515),
        (6, 5.6508),
        (4, 5.9756),
        (10, 6.0170),
        (2, 6.1536),
        (7, 6.1627),
        (0, 6.2087),
        (5, 6.5257),
        (3, 6.7501),
    ];

    let mut omega = Vec::new();
    let mut sigma = Vec::new();
    let mut port_phis = vec![Vec::new(); port_coords.len()];
    let mut readout = Vec::new();

    // Approximate J_m(x) via power series / Hankel (accurate for drum mode shapes).
    fn bessel_j(m: usize, x: f64) -> f64 {
        let mut sum = 0.0;
        let half = 0.5 * x;
        let mut fact_k = 1.0;
        let mut fact_mk = 1.0;
        for j in 1..=m {
            fact_mk *= j as f64;
        }
        let mut pow = half.powi(m as i32);
        let h2 = half * half;
        for k in 0..24 {
            let term = pow / (fact_k * fact_mk);
            sum += if k % 2 == 0 { term } else { -term };
            pow *= h2;
            fact_k *= (k + 1) as f64;
            fact_mk *= (m + k + 1) as f64;
            if term.abs() < 1e-12 {
                break;
            }
        }
        sum
    }

    let j01 = 2.404_825_557_695_773;
    'outer: for &(m_ang, ratio) in BESSEL {
        let variants = if m_ang == 0 { 1 } else { 2 };
        for v in 0..variants {
            if omega.len() >= num_modes {
                break 'outer;
            }
            // Asymmetric lug tension splits degenerate doublets (v=0 cos, v=1 sin).
            let split = if m_ang == 0 {
                1.0
            } else if v == 0 {
                1.0 + lug_asymmetry * (0.4 + 0.15 * (m_ang as f64).sin())
            } else {
                1.0 - lug_asymmetry * (0.35 + 0.12 * (m_ang as f64).cos())
            };
            let f_hz = (f01_hz * ratio * split).min(0.42 * SR);
            omega.push(TAU * f_hz);
            sigma.push(decay_base + decay_hf * (f_hz / 1000.0).powi(2));

            let x_zero = ratio * j01;
            for (pi, &(r, th)) in port_coords.iter().enumerate() {
                let rad = bessel_j(m_ang, x_zero * r);
                let ang = if m_ang == 0 {
                    1.0
                } else if v == 0 {
                    (m_ang as f64 * th).cos()
                } else {
                    (m_ang as f64 * th).sin()
                };
                // Normalize amplitude scale moderately across mode indices.
                port_phis[pi].push(rad * ang * (1.0 / (1.0 + 0.08 * ratio)));
            }
            // Far-field radiation favors axisymmetric (m=0) + dipole (m=1) modes strongest,
            // with bright overtone contribution from higher modes.
            let rad_w = if m_ang == 0 {
                1.0 / (1.0 + 0.25 * ratio)
            } else if m_ang == 1 {
                0.55 / (1.0 + 0.30 * ratio)
            } else {
                0.32 / (1.0 + 0.35 * ratio)
            };
            readout.push(rad_w);
        }
    }

    // Build Rank-4 geometric tension + cross-mode QAV Airy channels for realistic drum pitch-drop
    // AND high-velocity overtone splash!
    let k = omega.len();
    let mut airy = Vec::new();
    if qav_strength > 0.0 && k >= 4 {
        // Channel 0: global mean-tension stiffening (pitch drop on hard strikes!).
        let w0 = omega[0].max(1.0);
        let u_mean: Vec<f64> = (0..k)
            .map(|i| (omega[i] / w0).min(4.0) / (k as f64).sqrt())
            .collect();
        airy.push(AiryChannel {
            sqrt_c: (qav_strength * 1.4).sqrt(),
            lambdas: vec![1.0],
            vecs: vec![u_mean],
        });
        // Channels 1..3: low-to-high radial/azimuthal nonlinear mode coupling (overtone bloom).
        for ch in 0..3 {
            let mut u1 = vec![0.0; k];
            let mut u2 = vec![0.0; k];
            for i in 0..k {
                let ph = (i as f64 + 1.0) * (ch as f64 + 1.37);
                u1[i] = ph.sin() / ((1.0 + 0.15 * i as f64) * (k as f64).sqrt());
                u2[i] = (ph * 1.618).cos() / ((1.0 + 0.18 * i as f64) * (k as f64).sqrt());
            }
            airy.push(AiryChannel {
                sqrt_c: (qav_strength * 0.45).sqrt(),
                lambdas: vec![1.0, -0.6],
                vecs: vec![u1, u2],
            });
        }
    }

    (omega, sigma, airy, port_phis, readout)
}

// =================================================================================================
// SECTION 3: 5 PHYSICAL GRAPHS ASSEMBLED PURELY FROM THE 5 ATOMS (ZERO ENGINE SPECIAL-CASING!)
// =================================================================================================

/// Graph 1: Snare Drum (Top Head + Shell Air Cavity + Bottom Head + 8 Preloaded Unilateral Wires + Stick)
struct SnareGraph {
    net: AtomicNetwork,
    stick_contact_id: usize,
    stick_mass_id: usize,
    top_modal_id: usize,
    bot_modal_id: usize,
    shell_modal_id: usize,
    n_wires: usize,
}

impl SnareGraph {
    fn build(f_top: f64, snare_tension: f64, strike_r: f64, strike_theta: f64) -> Self {
        let n_wires = 8usize;
        let num_nodes = 6 + 2 * n_wires;
        let mut net = AtomicNetwork::new(num_nodes, 1);

        // Top batter membrane (32 modes, asymmetric lug tuning, tension QAV pitch drop).
        let (t_w, t_s, t_airy, t_phis, t_rad) = build_circular_membrane_modes(
            f_top,
            32,
            10.5,
            2.2,
            0.024,
            1.6e7,
            &[(strike_r, strike_theta), (0.08, 0.0)],
        );
        let top_modal_id = net.add_modal(ModalField::new(
            t_w,
            t_s,
            t_airy,
            vec![
                (Port::grounded(2), t_phis[0].clone()),
                (Port::grounded(3), t_phis[1].clone()),
            ],
            t_rad,
        ));

        // Cylindrical shell air cavity (8 modes: fundamental ~310 Hz + cylindrical harmonics).
        let shell_freqs = [310.0, 520.0, 740.0, 980.0, 1290.0, 1680.0, 2180.0, 2850.0];
        let sh_w: Vec<f64> = shell_freqs.iter().map(|&f| TAU * f).collect();
        let sh_s: Vec<f64> = shell_freqs
            .iter()
            .map(|&f| 16.0 + 3.8 * (f / 1000.0))
            .collect();
        let sh_phi_top: Vec<f64> = (0..8).map(|i| 0.65 / (1.0 + 0.16 * i as f64)).collect();
        let sh_phi_bot: Vec<f64> = (0..8)
            .map(|i| (if i % 2 == 0 { 0.62 } else { -0.58 }) / (1.0 + 0.16 * i as f64))
            .collect();
        let sh_rad: Vec<f64> = (0..8).map(|i| 0.35 / (1.0 + 0.25 * i as f64)).collect();
        let shell_modal_id = net.add_modal(ModalField::new(
            sh_w,
            sh_s,
            Vec::new(),
            vec![
                (Port::grounded(4), sh_phi_top),
                (Port::grounded(4), sh_phi_bot),
            ],
            sh_rad,
        ));

        // Bottom resonant head (24 modes, higher tuning ~1.36x top + 8 snare contact ports + air center).
        let mut bot_coords = vec![(0.06, 0.0)];
        for w in 0..n_wires {
            let frac = (w as f64 + 0.5) / n_wires as f64;
            let r = 0.12 + 0.68 * (frac - 0.5).abs() * 2.0;
            let th = if frac < 0.5 {
                0.12 * w as f64
            } else {
                PI + 0.12 * w as f64
            };
            bot_coords.push((r.min(0.84), th));
        }
        let (b_w, b_s, b_airy, b_phis, b_rad) =
            build_circular_membrane_modes(f_top * 1.36, 24, 12.0, 2.4, 0.020, 4.5e6, &bot_coords);
        let mut bot_ports = vec![(Port::grounded(5), b_phis[0].clone())];
        for w in 0..n_wires {
            bot_ports.push((Port::grounded(6 + w), b_phis[1 + w].clone()));
        }
        let bot_modal_id = net.add_modal(ModalField::new(b_w, b_s, b_airy, bot_ports, b_rad));

        // Strong acoustic air piston coupling Gyrators: Top Head (3) <-> Shell Air (4) <-> Bottom Head (5).
        net.add_junction(Junction::Gyrator {
            a: Port::grounded(3),
            b: Port::grounded(4),
            g: 52.0,
        });
        net.add_junction(Junction::Gyrator {
            a: Port::grounded(5),
            b: Port::grounded(4),
            g: 48.0,
        });
        net.add_port_law(PortLaw::new(
            Port::grounded(4),
            PortLawKind::LinearConductance { g: 2.2 },
            101,
        ));

        // Drumstick (Atom 1 mass + Atom 4 Hunt–Crossley wooden tip impact between node 1 and node 2).
        let stick_mass_id = net.add_storage(Storage::capacitive(Port::grounded(1), 0.014));
        net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::LinearConductance { g: 0.45 },
            102,
        ));
        let stick_contact_id = net.add_port_law(PortLaw::new(
            Port::diff(1, 2),
            PortLawKind::UnilateralContact {
                stiffness: 2.2e7,
                alpha: 1.5,
                beta: 0.00032,
                gap: 0.0005,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.0,
            },
            103,
        ));

        // 8 Preloaded Steel Snare Wires (2.1 kHz – 8.2 kHz coil resonances resting gently against the
        // bottom resonant head so every strike triggers nonlinear chatter + crisp wire sizzle!).
        for w in 0..n_wires {
            let head_node = 6 + w;
            let wire_node = 6 + n_wires + w;
            let f_wire = 2150.0 + 790.0 * w as f64 + 190.0 * ((w * 5) % 4) as f64;
            let m_wire = 0.00022;
            let k_wire = m_wire * (TAU * f_wire).powi(2);
            net.add_storage(Storage::capacitive(Port::grounded(wire_node), m_wire));
            net.add_storage(Storage::inductive(Port::grounded(wire_node), 1.0 / k_wire));
            net.add_port_law(PortLaw::new(
                Port::grounded(wire_node),
                PortLawKind::LinearConductance {
                    g: 0.085 * snare_tension,
                },
                200 + w as u64,
            ));
            // Light strainer preload: alternating slight contact / micro-gap across the snare bed!
            let gap = -0.000008 + 0.000018 * ((w as f64) / (n_wires - 1) as f64);
            net.add_port_law(PortLaw::new(
                Port::diff(head_node, wire_node),
                PortLawKind::UnilateralContact {
                    stiffness: 1.6e6 * snare_tension,
                    alpha: 1.35,
                    beta: 0.00045,
                    gap,
                    disp: 0.0,
                    drive_pos: 0.0,
                    drive_vel: 0.0,
                    rattle_gain: 0.85,
                },
                300 + w as u64,
            ));
        }

        Self {
            net,
            stick_contact_id,
            stick_mass_id,
            top_modal_id,
            bot_modal_id,
            shell_modal_id,
            n_wires,
        }
    }

    fn strike(&mut self, velocity: f64) {
        self.net.storages[self.stick_mass_id].e_prev = velocity;
        if let PortLawKind::UnilateralContact { disp, .. } =
            &mut self.net.port_laws[self.stick_contact_id].kind
        {
            *disp = 0.00048; // right at the head surface
        }
    }

    fn step_sample(&mut self) -> (f64, f64) {
        self.net.step(SR);
        let top = self.net.last_modal_out[self.top_modal_id];
        let bot = self.net.last_modal_out[self.bot_modal_id];
        let sh = self.net.last_modal_out[self.shell_modal_id];
        let mut wire_l = 0.0;
        let mut wire_r = 0.0;
        for w in 0..self.n_wires {
            let vw = self.net.last_efforts[6 + self.n_wires + w];
            let pan = w as f64 / (self.n_wires - 1) as f64;
            wire_l += vw * (1.0 - 0.55 * pan);
            wire_r += vw * (0.45 + 0.55 * pan);
        }
        let l = 0.36 * top + 0.22 * sh + 0.20 * bot + 0.34 * wire_l;
        let r = 0.34 * top + 0.22 * sh + 0.22 * bot + 0.34 * wire_r;
        (l, r)
    }
}

/// Graph 2: 3D DEC Curved Bronze Cymbal (`CotangentOperator` -> Modes + Monge–Ampère Airy QAV!).
struct CymbalGraph {
    net: AtomicNetwork,
    mallet_mass_id: usize,
    mallet_contact_id: usize,
    cymbal_modal_id: usize,
}

impl CymbalGraph {
    fn build(use_airy_qav: bool, airy_strength: f64) -> Self {
        let (pos, tris, pinned) = build_cymbal_mesh(9, 18, 0.22);
        let data = compile_dec_mesh_to_modal(
            &pos,
            &tris,
            &pinned,
            DecCompileSpec {
                k_stretch: 0.01,      // thin bronze plate (bending-dominated)
                k_bend: 1.0,          // Kirchhoff–Love bi-Laplacian bending
                freq_scale_hz: 280.0, // fundamental ~280 Hz -> 72 modes spanning up to ~11 kHz!
                decay_base: 0.55,
                decay_hf: 0.045, // long bronze shimmer sustain at high frequencies!
                num_modes: 72,
                airy_channels: if use_airy_qav { 8 } else { 0 },
                airy_rank: 3,
                airy_strength: if use_airy_qav { airy_strength } else { 0.0 },
            },
        );

        // Strike point near outer bow (`ir = 7, ia = 3`).
        let strike_v = 1 + 6 * 18 + 3;
        let readout_l_v = 1 + 8 * 18 + 1;
        let readout_r_v = 1 + 8 * 18 + 10;
        let k = data.omega.len();
        let raw_phi: Vec<f64> = (0..k).map(|m| data.mode_shapes[m][strike_v]).collect();
        let phi_rms = (raw_phi.iter().map(|x| x * x).sum::<f64>() / k.max(1) as f64)
            .sqrt()
            .max(1e-9);
        let phi_strike: Vec<f64> = raw_phi.iter().map(|x| (x / phi_rms) * 1.4).collect();
        let mut rad: Vec<f64> = (0..k)
            .map(|m| 0.5 * (data.mode_shapes[m][readout_l_v] + data.mode_shapes[m][readout_r_v]))
            .collect();
        let r_max = rad.iter().map(|x| x.abs()).fold(1e-9f64, f64::max);
        for (m, rw) in rad.iter_mut().enumerate() {
            let f_khz = data.omega[m] / (TAU * 1000.0);
            *rw = (*rw / r_max) * (0.35 + 0.55 * f_khz.powf(0.7));
        }

        let mut net = AtomicNetwork::new(3, 1);
        let cymbal_modal_id = net.add_modal(ModalField::new(
            data.omega,
            data.sigma,
            data.airy,
            vec![(Port::grounded(2), phi_strike)],
            rad,
        ));
        // Mallet / wood tip mass + Hunt–Crossley impact.
        let mallet_mass_id = net.add_storage(Storage::capacitive(Port::grounded(1), 0.011));
        net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::LinearConductance { g: 0.25 },
            401,
        ));
        let mallet_contact_id = net.add_port_law(PortLaw::new(
            Port::diff(1, 2),
            PortLawKind::UnilateralContact {
                stiffness: 2.2e7,
                alpha: 1.5,
                beta: 0.00018,
                gap: 0.0004,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.0,
            },
            402,
        ));

        Self {
            net,
            mallet_mass_id,
            mallet_contact_id,
            cymbal_modal_id,
        }
    }

    fn strike(&mut self, velocity: f64) {
        self.net.storages[self.mallet_mass_id].e_prev = velocity;
        if let PortLawKind::UnilateralContact { disp, .. } =
            &mut self.net.port_laws[self.mallet_contact_id].kind
        {
            *disp = 0.00038;
        }
    }

    fn step_sample(&mut self) -> (f64, f64) {
        self.net.step(SR);
        let m = &self.net.modals[self.cymbal_modal_id];
        // Split even/odd modes gently across stereo field for natural bronze cymbal width.
        let mut l = 0.0;
        let mut r = 0.0;
        for i in 0..m.v.len() {
            let contrib = m.readout[i] * m.v[i];
            if i % 2 == 0 {
                l += 0.72 * contrib;
                r += 0.28 * contrib;
            } else {
                l += 0.28 * contrib;
                r += 0.72 * contrib;
            }
        }
        (l, r)
    }
}

/// Graph 3A: Pure-Circuit 4-Pole Nonlinear Transistor Ladder (Moog-class) wired ONLY from
/// `Storage(C)` + `PortLaw(TanhJunction)` + `Junction(Gyrator)` at local 4× oversampling!
struct AtomicLadderCircuit {
    net: AtomicNetwork,
    input_src_id: usize,
    cap_ids: [usize; 4],
    fb_gyrator_id: usize,
    phase: f64,
    phase_sub: f64,
}

impl AtomicLadderCircuit {
    fn build() -> Self {
        // Nodes 1, 2, 3, 4 = the 4 ladder capacitor voltages V1..V4.
        // Each stage k obeys: C dV_k/dt + I_sat tanh(V_k / Vt) = I_sat tanh(V_{k-1} / Vt)
        // realized purely with:
        // - Storage::Capacitive(C) on node k
        // - PortLaw::TanhJunction (nonlinear diode/BJT ladder load on node k)
        // - Junction::Gyrator (unidirectional transconductance coupling + negative resonance feedback)
        let mut net = AtomicNetwork::new(5, 4);
        let c_nom = 1.0 / (TAU * 500.0);
        let mut cap_ids = [0usize; 4];
        for (stage, cap_id) in cap_ids.iter_mut().enumerate() {
            let node = stage + 1;
            *cap_id = net.add_storage(Storage::capacitive(Port::grounded(node), c_nom));
            // Nonlinear BJT thermal saturation load on each pole!
            net.add_port_law(PortLaw::new(
                Port::grounded(node),
                PortLawKind::TanhJunction {
                    i_sat: 1.0,
                    v_t: 1.0,
                    bias: 0.0,
                },
                500 + stage as u64,
            ));
            // Linear base conductance for exact cutoff scaling.
            net.add_port_law(PortLaw::new(
                Port::grounded(node),
                PortLawKind::LinearConductance { g: 0.04 },
                510 + stage as u64,
            ));
        }
        // Inter-stage coupling via nonlinear differential BJT pairs between adjacent ladder nodes
        // + gyrators realizing the directed cascade.
        for stage in 0..3 {
            let a = Port::grounded(stage + 1);
            let b = Port::grounded(stage + 2);
            // Active transconductance stage = symmetric conductance + skew gyrator!
            net.add_junction(Junction::Gyrator { a, b, g: -0.5 });
            net.add_port_law(PortLaw::new(
                Port::diff(stage + 1, stage + 2),
                PortLawKind::LinearConductance { g: 0.5 },
                520 + stage as u64,
            ));
        }
        // Resonance feedback gyrator from pole 4 -> pole 1.
        let fb_gyrator_id = net.add_junction(Junction::Gyrator {
            a: Port::grounded(1),
            b: Port::grounded(4),
            g: 2.8,
        });
        let input_src_id = net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::FlowSource { value: 0.0 },
            530,
        ));

        Self {
            net,
            input_src_id,
            cap_ids,
            fb_gyrator_id,
            phase: 0.0,
            phase_sub: 0.0,
        }
    }

    #[inline]
    fn polyblep(t: f64, dt: f64) -> f64 {
        if t < dt {
            let u = t / dt;
            u + u - u * u - 1.0
        } else if t > 1.0 - dt {
            let u = (t - 1.0) / dt;
            u * u + u + u + 1.0
        } else {
            0.0
        }
    }

    fn step_sample(
        &mut self,
        freq_hz: f64,
        cutoff_hz: f64,
        resonance: f64,
        drive: f64,
        env: f64,
    ) -> f64 {
        // Cutoff updates the 4 Storage capacitors (analog OTA current scaling!).
        let scale = 500.0 / cutoff_hz.clamp(40.0, 12_000.0);
        for &cid in &self.cap_ids {
            self.net.storages[cid].scale = scale;
        }
        if let Junction::Gyrator { g, .. } = &mut self.net.junctions[self.fb_gyrator_id] {
            *g = resonance.clamp(0.0, 3.85);
        }
        // Band-limited saw + sub-octave sine driving current source.
        let dt = freq_hz / SR;
        self.phase = (self.phase + dt).fract();
        self.phase_sub = (self.phase_sub + 0.5 * dt).fract();
        let saw = 2.0 * self.phase - 1.0 - Self::polyblep(self.phase, dt);
        let sub = (TAU * self.phase_sub).sin();
        let src = (0.78 * saw + 0.42 * sub) * drive * env;

        if let PortLawKind::FlowSource { value } = &mut self.net.port_laws[self.input_src_id].kind {
            *value = src;
        }
        self.net.step(SR);
        self.net.last_efforts[4]
    }
}

/// Graph 3B: Pure-Circuit 1176-class JFET Compressor wired from `Storage(RC)` + `PortLaw(JfetChannel)`.
struct AtomicJfetCompressor {
    net: AtomicNetwork,
    src_id: usize,
    jfet_id: usize,
    env_cap: f64,
}

impl AtomicJfetCompressor {
    fn build() -> Self {
        // Classic 1176 circuit: Input source -> R_series -> Node 1 -> JFET shunt to ground
        // -> vintage 1:1.15 output coupling Transformer -> Node 2 (600-ohm load)!
        let mut net = AtomicNetwork::new(3, 2);
        let src_id = net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::FlowSource { value: 0.0 },
            601,
        ));
        net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::LinearConductance { g: 1.0 },
            602,
        ));
        let jfet_id = net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::JfetChannel {
                g_max: 6.5,
                ctrl: 0.96,
                asym: 0.14,
            },
            603,
        ));
        net.add_junction(Junction::Transformer {
            a: Port::grounded(1),
            b: Port::grounded(2),
            ratio: 1.15,
        });
        net.add_port_law(PortLaw::new(
            Port::grounded(2),
            PortLawKind::LinearConductance { g: 0.25 },
            604,
        ));
        Self {
            net,
            src_id,
            jfet_id,
            env_cap: 0.0,
        }
    }

    fn process(&mut self, x: f64, threshold: f64, attack_ms: f64, release_ms: f64) -> f64 {
        let level = x.abs();
        let a_att = 1.0 - (-1.0 / (SR * (attack_ms * 1e-3).max(5e-5))).exp();
        let a_rel = 1.0 - (-1.0 / (SR * (release_ms * 1e-3).max(1e-3))).exp();
        let coeff = if level > self.env_cap { a_att } else { a_rel };
        self.env_cap += coeff * (level - self.env_cap);
        let over = (self.env_cap - threshold).max(0.0);
        // Feedback gate bias lowers JFET resistance (shunts signal + adds 2nd-harmonic FET warmth!).
        let ctrl = (0.96 - (over * 2.4).min(0.88)).clamp(0.08, 0.96);

        if let PortLawKind::FlowSource { value } = &mut self.net.port_laws[self.src_id].kind {
            *value = x * 1.85;
        }
        if let PortLawKind::JfetChannel { ctrl: c, .. } = &mut self.net.port_laws[self.jfet_id].kind
        {
            *c = ctrl;
        }
        self.net.step(SR);
        self.net.last_efforts[2]
    }
}

/// Graph 4: 1D Tapered Brass Horn (`Storage` lip + `PortLaw` Bernoulli valve + `WaveLine` flare + Burgers!).
struct AtomicBrassHorn {
    net: AtomicNetwork,
    valve_id: usize,
    lip_mass_id: usize,
    lip_spring_id: usize,
    bore_id: usize,
    lip_disp: f64,
    lip_vel: f64,
    rad_hp_prev: f64,
}

impl AtomicBrassHorn {
    fn build(initial_hz: f64) -> Self {
        // Node 1: Mouthpiece acoustic pressure `p_in`
        // Node 2: Bell radiation pressure `p_bell`
        let mut net = AtomicNetwork::new(3, 1);

        // 12-section exponential trumpet/horn flare (area grows 1.0 -> 18.0 at bell!) + Burgers shock!
        let n_sec = 12usize;
        let areas: Vec<f64> = (0..n_sec)
            .map(|i| {
                let x = i as f64 / (n_sec - 1) as f64;
                1.0 + 0.6 * x + 16.4 * x.powi(4)
            })
            .collect();
        let delay = (SR / (2.0 * initial_hz)).max(16.0);
        let bore_id = net.add_waveline(WaveLine::tapered(
            Port::grounded(1),
            Port::grounded(2),
            TaperedSpec {
                z_base: 1.0,
                areas,
                total_delay_samples: delay,
                loss_gain: 0.992,
                lp_alpha: 0.16,
                burgers: 0.42, // Burgers pressure-dependent wave speed -> fortissimo brassy harmonics!
            },
        ));

        // Bell radiation impedance: shunt conductance + inertance reflecting low frequencies and
        // radiating bright brass harmonics!
        net.add_port_law(PortLaw::new(
            Port::grounded(2),
            PortLawKind::LinearConductance { g: 1.8 },
            701,
        ));
        net.add_storage(Storage::inductive(Port::grounded(2), 0.00055));

        // Outward-striking brass lip Bernoulli valve (`p_close = 1e6` disables inward reed shutoff
        // so opening `y = max(0, y_rest + y_lip)` is governed by the resonant lip oscillator!).
        let valve_id = net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::BernoulliValve {
                p_supply: 0.0,
                p_close: 1e6,
                y_rest: 0.14,
                zeta: 1.15,
                turbulence: 0.028,
                y_mod: 0.0,
            },
            702,
        ));
        let lip_mass_id = net.add_storage(Storage::capacitive(Port::grounded(1), 1.5e-5));
        let lip_spring_id = net.add_storage(Storage::inductive(Port::grounded(1), 1.0));

        Self {
            net,
            valve_id,
            lip_mass_id,
            lip_spring_id,
            bore_id,
            lip_disp: 0.0,
            lip_vel: 0.0,
            rad_hp_prev: 0.0,
        }
    }

    fn step_sample(&mut self, freq_hz: f64, breath: f64) -> f64 {
        let dt = 1.0 / SR;
        // Tune bore length so standing wave resonance aligns with the brass lip frequency.
        let n_sec = self.net.wavelines[self.bore_id].areas.len();
        let total_delay = (SR / (2.0 * freq_hz.clamp(70.0, 1200.0)) - 2.0).max(n_sec as f64 * 1.1);
        let seg_d = total_delay / n_sec as f64;
        self.net.wavelines[self.bore_id].delay_samples.fill(seg_d);
        let _ = (self.lip_mass_id, self.lip_spring_id);

        // Outward-striking brass lip 1-DOF oscillator (Adachi & Sato 1995) properly scaled by w_lip^2:
        //   y'' + (w_lip / Q) y' + w_lip^2 (y + 0.6 y^3) = w_lip^2 * (k_p * (p_mouth - p_in))
        let p_mouth = breath * 1.55;
        let p_in = self.net.last_efforts[1];
        let w_lip = TAU * freq_hz * 0.99;
        let w2 = w_lip * w_lip;
        let q_lip = 5.5;
        let dp = p_mouth - p_in;
        let force = w2 * (0.95 * dp - 0.55 * self.lip_disp.powi(3));
        let d_eff = 2.0 / dt + (w_lip / q_lip) + 0.5 * dt * w2;
        let v_bar = (2.0 / dt * self.lip_vel - w2 * self.lip_disp + force) / d_eff;
        self.lip_disp = (self.lip_disp + dt * v_bar).clamp(-0.45, 1.35);
        self.lip_vel = 2.0 * v_bar - self.lip_vel;

        if let PortLawKind::BernoulliValve {
            p_supply, y_mod, ..
        } = &mut self.net.port_laws[self.valve_id].kind
        {
            *p_supply = p_mouth;
            *y_mod = self.lip_disp;
        }
        self.net.step(SR);
        // Radiated sound pressure at open bell is proportional to time-derivative of bell pressure/flow.
        let p_bell = self.net.last_efforts[2];
        let rad = (p_bell - 0.88 * self.rad_hp_prev) * 4.5;
        self.rad_hp_prev = p_bell;
        rad
    }
}

/// Graph 5: IMPOSSIBLE VLM HYBRID — 3D DEC Twisted Sculpture Bowed by Stribeck Violin Bow ->
/// Tapered Brass Horn -> 8-Line Orthogonal Householder Scattering Hall!
struct AlienBowedSculptureGraph {
    net: AtomicNetwork,
    bow_id: usize,
    sculpture_modal_id: usize,
    fdn_wl_ids: Vec<usize>,
}

impl AlienBowedSculptureGraph {
    fn build(base_hz: f64) -> Self {
        let (pos, tris, pinned) = build_twisted_sculpture_mesh(10, 8);
        let data = compile_dec_mesh_to_modal(
            &pos,
            &tris,
            &pinned,
            DecCompileSpec {
                k_stretch: 0.35, // stretched + bent twisted glass/bronze saddle!
                k_bend: 1.0,
                freq_scale_hz: base_hz,
                decay_base: 0.95,
                decay_hf: 3.6, // thermoelastic HF damping so bow locks onto rich fundamental + warm overtones!
                num_modes: 36,
                airy_channels: 6,
                airy_rank: 2,
                airy_strength: 0.08,
            },
        );
        // Pick bow vertex with strong fundamental mobility (avoid accidental nodal lines).
        let bow_v = (0..pos.len())
            .filter(|&v| !pinned[v])
            .max_by(|&a, &b| {
                data.mode_shapes[0][a]
                    .abs()
                    .partial_cmp(&data.mode_shapes[0][b].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(3 * 10 + 2);
        let horn_v = 5 * 10 + 7;
        let k = data.omega.len();
        let w0 = data.omega[0].max(1.0);
        // Finite-width rosin bow ribbon: high fundamental mobility so Stribeck negative
        // differential resistance crosses the Hopf threshold cleanly without exciting >4 kHz screech.
        let phi_bow: Vec<f64> = (0..k)
            .map(|m| {
                let ratio = data.omega[m] / w0;
                data.mode_shapes[m][bow_v] * 5.2 / (1.0 + 0.38 * ratio * ratio)
            })
            .collect();
        let phi_horn: Vec<f64> = (0..k)
            .map(|m| data.mode_shapes[m][horn_v] * 0.85 / (1.0 + 0.12 * (data.omega[m] / w0)))
            .collect();
        let rad: Vec<f64> = (0..k)
            .map(|m| 0.5 * (data.mode_shapes[m][bow_v] + data.mode_shapes[m][horn_v]))
            .collect();

        // Nodes:
        // 1: Sculpture bow contact point
        // 2: Sculpture horn coupling point
        // 3: Horn throat
        // 4: Horn bell
        // 5..13: 8 FDN WaveLine left input taps
        let mut net = AtomicNetwork::new(13, 1);

        let mut sculp_modal = ModalField::new(
            data.omega,
            data.sigma,
            data.airy,
            vec![(Port::grounded(1), phi_bow), (Port::grounded(2), phi_horn)],
            rad,
        );
        // Tiny rosin-grain seed (1e-3) — vibration grows purely from Hopf stick-slip instability!
        sculp_modal.v[0] = 1.5e-3;
        let sculpture_modal_id = net.add_modal(sculp_modal);

        // Stribeck rosin cello bow on node 1!
        let bow_id = net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::StribeckFriction {
                v_bow: 0.36,
                f_normal: 0.0,
                v_scale: 0.22,
                mu_static: 1.25,
                mu_dyn: 0.20,
            },
            801,
        ));

        // Couple sculpture vertex (node 2) via ideal Gyrator into tapered horn throat (node 3)!
        net.add_junction(Junction::Gyrator {
            a: Port::grounded(2),
            b: Port::grounded(3),
            g: 1.8,
        });
        let horn_areas: Vec<f64> = (0..8)
            .map(|i| 1.0 + 14.0 * (i as f64 / 7.0).powi(3))
            .collect();
        net.add_waveline(WaveLine::tapered(
            Port::grounded(3),
            Port::grounded(4),
            TaperedSpec {
                z_base: 1.2,
                areas: horn_areas,
                total_delay_samples: 68.0,
                loss_gain: 0.96,
                lp_alpha: 0.25,
                burgers: 0.12,
            },
        ));
        net.add_port_law(PortLaw::new(
            Port::grounded(4),
            PortLawKind::LinearConductance { g: 6.5 },
            802,
        ));

        // 8-channel Orthogonal Householder Scattering Hall fed from Horn Bell (node 4)!
        let delays = [
            821.0, 1097.0, 1361.0, 1693.0, 1997.0, 2347.0, 2713.0, 3109.0,
        ];
        let mut fdn_wl_ids = Vec::with_capacity(8);
        let mut scatter_l = Vec::with_capacity(8);
        let mut scatter_r = Vec::with_capacity(8);
        for (i, &d) in delays.iter().enumerate() {
            let tap_node = 5 + i;
            let wl = net.add_waveline(WaveLine::uniform(
                Port::grounded(tap_node),
                Port::grounded(0),
                1.0,
                d,
                0.915,
                0.34,
            ));
            fdn_wl_ids.push(wl);
            scatter_l.push((wl, false));
            scatter_r.push((wl, true));
            // Weak feed from horn bell (node 4) into FDN tap nodes.
            let sign = if i % 2 == 0 { 0.18 } else { -0.18 };
            net.add_junction(Junction::Gyrator {
                a: Port::grounded(4),
                b: Port::grounded(tap_node),
                g: sign,
            });
            net.add_port_law(PortLaw::new(
                Port::grounded(tap_node),
                PortLawKind::LinearConductance { g: 1.0 },
                810 + i as u64,
            ));
        }
        net.add_junction(Junction::OrthogonalScatter {
            endpoints: scatter_l,
        });
        net.add_junction(Junction::OrthogonalScatter {
            endpoints: scatter_r,
        });

        Self {
            net,
            bow_id,
            sculpture_modal_id,
            fdn_wl_ids,
        }
    }

    fn step_sample(&mut self, pitch_ratio: f64, bow_vel: f64, bow_force: f64) -> (f64, f64) {
        self.net.modals[self.sculpture_modal_id].omega_scale = pitch_ratio;
        let rosin_jitter = if bow_force > 0.05 {
            1.5e-4 * self.net.port_laws[self.bow_id].rng.signed()
        } else {
            0.0
        };
        if let PortLawKind::StribeckFriction {
            v_bow, f_normal, ..
        } = &mut self.net.port_laws[self.bow_id].kind
        {
            *v_bow = bow_vel + rosin_jitter;
            *f_normal = bow_force;
        }
        self.net.step(SR);
        let dry = 0.55 * self.net.last_modal_out[self.sculpture_modal_id]
            + 0.9 * self.net.last_efforts[4];
        let mut wet_l = 0.0;
        let mut wet_r = 0.0;
        for (i, &wl) in self.fdn_wl_ids.iter().enumerate() {
            let sig = self.net.wavelines[wl].b_left_out;
            if i % 2 == 0 {
                wet_l += sig;
            } else {
                wet_r += sig;
            }
        }
        (dry + 0.35 * wet_l, dry + 0.35 * wet_r)
    }
}

/// Atomic Kick Drum (same `ModalField` + QAV pitch drop + Hunt–Crossley felt beater!).
struct AtomicKickGraph {
    net: AtomicNetwork,
    beater_mass_id: usize,
    beater_contact_id: usize,
    head_modal_id: usize,
}

impl AtomicKickGraph {
    fn build() -> Self {
        let (w, s, airy, phis, rad) = build_circular_membrane_modes(
            54.0,
            24,
            7.2,
            4.8,
            0.012,
            4.2e7, // deep punchy pitch-drop from ~115 Hz down to 54 Hz!
            &[(0.10, 0.0)],
        );
        let mut net = AtomicNetwork::new(3, 1);
        let head_modal_id = net.add_modal(ModalField::new(
            w,
            s,
            airy,
            vec![(Port::grounded(2), phis[0].clone())],
            rad,
        ));
        let beater_mass_id = net.add_storage(Storage::capacitive(Port::grounded(1), 0.055));
        net.add_port_law(PortLaw::new(
            Port::grounded(1),
            PortLawKind::LinearConductance { g: 1.4 },
            901,
        ));
        let beater_contact_id = net.add_port_law(PortLaw::new(
            Port::diff(1, 2),
            PortLawKind::UnilateralContact {
                stiffness: 6.5e6,
                alpha: 1.8,
                beta: 0.0012,
                gap: 0.0005,
                disp: 0.0,
                drive_pos: 0.0,
                drive_vel: 0.0,
                rattle_gain: 0.0,
            },
            902,
        ));
        Self {
            net,
            beater_mass_id,
            beater_contact_id,
            head_modal_id,
        }
    }

    fn strike(&mut self, velocity: f64) {
        self.net.storages[self.beater_mass_id].e_prev = velocity;
        if let PortLawKind::UnilateralContact { disp, .. } =
            &mut self.net.port_laws[self.beater_contact_id].kind
        {
            *disp = 0.00048;
        }
    }

    fn step_sample(&mut self) -> f64 {
        self.net.step(SR);
        self.net.last_modal_out[self.head_modal_id]
    }
}

// =================================================================================================
// SECTION 4: QUANTITATIVE INVARIANT VERIFICATION & SPECTRAL TELEMETRY
// =================================================================================================

#[derive(Debug, serde::Serialize)]
struct GateReport {
    qav_energy_rel_drift: f64,
    contact_energy_rel_drift: f64,
    circuit_zero_input_passivity_ok: bool,
    cymbal_hf_transfer_linear_ratio: f64,
    cymbal_hf_transfer_airy_qav_ratio: f64,
    cymbal_hf_boost_db: f64,
    snare_max_nl_residual: f64,
    cpu_realtime_percent: CpuTelemetry,
    tracks: Vec<TrackMeta>,
}

#[derive(Debug, serde::Serialize)]
struct CpuTelemetry {
    snare_pct_core: f64,
    cymbal_qav_pct_core: f64,
    ladder_4x_pct_core: f64,
    brass_horn_pct_core: f64,
    alien_hybrid_pct_core: f64,
}

#[derive(Debug, serde::Serialize)]
struct TrackMeta {
    id: String,
    title: String,
    file: String,
    duration_sec: f64,
    peak_dbfs: f64,
    rms_dbfs: f64,
    brightness: f64,
    attack_sharpness: f64,
    roughness: f64,
    low_end: f64,
    erb_spectrum: Vec<f64>,
    atoms_used: String,
    description: String,
    spectrogram_rows: Vec<Vec<f32>>,
}

/// Exact discrete energy conservation gate for Rank-8 Airy QAV `ModalField` with `sigma = 0`.
fn verify_qav_energy_conservation() -> f64 {
    let (pos, tris, pinned) = build_cymbal_mesh(6, 12, 0.22);
    let mut data = compile_dec_mesh_to_modal(
        &pos,
        &tris,
        &pinned,
        DecCompileSpec {
            k_stretch: 0.02,
            k_bend: 1.0,
            freq_scale_hz: 220.0,
            decay_base: 0.0,
            decay_hf: 0.0,
            num_modes: 32,
            airy_channels: 8,
            airy_rank: 3,
            airy_strength: 0.25,
        },
    );
    // Strict zero damping for conservative test.
    data.sigma.fill(0.0);
    let mut net = AtomicNetwork::new(2, 1);
    let mid = net.add_modal(ModalField::new(
        data.omega,
        data.sigma,
        data.airy,
        Vec::new(),
        vec![1.0; 32],
    ));
    // Strong nonlinear excitation on first 3 modes ONLY.
    net.modals[mid].v[0] = 3.5;
    net.modals[mid].v[1] = -2.2;
    net.modals[mid].v[2] = 1.8;
    net.modals[mid].sync_qav_from_q();

    let h0 = net.total_energy();
    let mut max_rel_err = 0.0f64;
    for _ in 0..24_000 {
        net.step(SR);
        let h = net.total_energy();
        max_rel_err = max_rel_err.max((h - h0).abs() / h0);
    }
    max_rel_err
}

/// Exact discrete energy conservation gate for González Discrete-Gradient Unilateral Contact (`beta = 0`).
fn verify_unilateral_contact_conservation() -> f64 {
    let mut net = AtomicNetwork::new(3, 1);
    // Lossless 8-mode resonator hit by lossless mass through beta=0 unilateral contact!
    let omega: Vec<f64> = (1..=8).map(|i| TAU * 180.0 * i as f64).collect();
    let sigma = vec![0.0; 8];
    let phi = vec![0.6; 8];
    net.add_modal(ModalField::new(
        omega,
        sigma,
        Vec::new(),
        vec![(Port::grounded(2), phi)],
        vec![1.0; 8],
    ));
    let m_id = net.add_storage(Storage::capacitive(Port::grounded(1), 0.02));
    net.add_port_law(PortLaw::new(
        Port::diff(1, 2),
        PortLawKind::UnilateralContact {
            stiffness: 1.5e7,
            alpha: 1.5,
            beta: 0.0, // strict lossless Hertz contact!
            gap: 0.0005,
            disp: 0.00045,
            drive_pos: 0.0,
            drive_vel: 0.0,
            rattle_gain: 0.0,
        },
        77,
    ));
    net.storages[m_id].e_prev = 4.0;
    let h0 = net.total_energy();
    let mut max_rel_err = 0.0f64;
    for _ in 0..12_000 {
        net.step(SR);
        let h = net.total_energy();
        max_rel_err = max_rel_err.max((h - h0).abs() / h0);
    }
    max_rel_err
}

/// Verify nonlinear energy cascade from ONLY low modes (< 1.5 kHz) into initially-ZERO high modes (> 3.5 kHz)!
fn verify_von_karman_shimmer_cascade() -> (f64, f64, f64) {
    let run_case = |use_airy: bool| -> f64 {
        let (pos, tris, pinned) = build_cymbal_mesh(7, 16, 0.22);
        let data = compile_dec_mesh_to_modal(
            &pos,
            &tris,
            &pinned,
            DecCompileSpec {
                k_stretch: 0.015,
                k_bend: 1.0,
                freq_scale_hz: 210.0,
                decay_base: 0.4,
                decay_hf: 0.05,
                num_modes: 64,
                airy_channels: if use_airy { 8 } else { 0 },
                airy_rank: 3,
                airy_strength: if use_airy { 0.35 } else { 0.0 },
            },
        );
        let mut net = AtomicNetwork::new(2, 1);
        let mid = net.add_modal(ModalField::new(
            data.omega,
            data.sigma,
            data.airy,
            Vec::new(),
            vec![1.0; 64],
        ));
        // Excite ONLY the lowest 4 modes (< 700 Hz); ALL modes above 700 Hz start at EXACT ZERO!
        for (i, slot) in net.modals[mid].v.iter_mut().enumerate().take(4) {
            *slot = 4.5 * if i % 2 == 0 { 1.0 } else { -0.85 };
        }
        net.modals[mid].sync_qav_from_q();
        let h_init = net.modals[mid].energy();
        let mut peak_hf_ratio = 0.0f64;
        for _ in 0..24_000 {
            net.step(SR);
            let hf = net.modals[mid].high_band_energy(3_000.0);
            peak_hf_ratio = peak_hf_ratio.max(hf / h_init.max(1e-18));
        }
        peak_hf_ratio
    };
    let lin = run_case(false);
    let qav = run_case(true);
    let boost_db = 10.0 * ((qav + 1e-15) / (lin + 1e-15)).log10();
    (lin, qav, boost_db)
}

/// Verify cyclic analog circuit strict zero-input passivity (excited state decays monotonically with zero input).
fn verify_circuit_passivity() -> bool {
    let mut ladder = AtomicLadderCircuit::build();
    // Kick capacitors, then drive with ZERO input at sub-self-oscillation resonance.
    for &cid in &ladder.cap_ids {
        ladder.net.storages[cid].e_prev = 1.5;
    }
    let e_start = ladder.net.total_energy();
    let mut peak_after = 0.0f64;
    for _ in 0..4_800 {
        let _ = ladder.step_sample(110.0, 900.0, 1.8, 0.0, 0.0);
        peak_after = peak_after.max(ladder.net.total_energy());
    }
    let e_end = ladder.net.total_energy();
    e_end.is_finite() && e_end < e_start * 0.1 && peak_after <= e_start * 1.01
}

/// Normalize stereo interleaved buffer safely with subtle soft-clip headroom to `-1.5 dBFS`.
fn normalize_stereo(buf: &mut [f32], target_peak: f32) {
    let peak = buf.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    if peak > 1e-9 {
        let g = target_peak / peak;
        for s in buf.iter_mut() {
            *s = (*s * g).clamp(-0.99, 0.99);
        }
    }
}

/// Compute a compact 64-time × 32-log-freq spectrogram (normalized dB in `[0, 1]`) for HTML canvas display.
fn compute_spectrogram_grid(stereo: &[f32], cols: usize, bins: usize) -> Vec<Vec<f32>> {
    let frames = stereo.len() / 2;
    let n_fft = 1024usize;
    let plan = Plan::new(n_fft);
    let mut grid = vec![vec![0.0f32; cols]; bins];
    if frames < n_fft {
        return grid;
    }
    let mut re = vec![0.0; n_fft];
    let mut im = vec![0.0; n_fft];
    let f_min = 45.0f64;
    let f_max = 16_000.0f64;
    let mut global_max = -120.0f64;
    let mut raw = vec![vec![-120.0f64; bins]; cols];

    for (c, col_db) in raw.iter_mut().enumerate() {
        let start = (c * (frames - n_fft)) / cols.max(1);
        for i in 0..n_fft {
            let w = 0.5 - 0.5 * (TAU * i as f64 / n_fft as f64).cos();
            let mono = 0.5 * (stereo[(start + i) * 2] as f64 + stereo[(start + i) * 2 + 1] as f64);
            re[i] = mono * w;
            im[i] = 0.0;
        }
        plan.execute(&mut re, &mut im, false);
        for (b, slot) in col_db.iter_mut().enumerate() {
            let f0 = f_min * (f_max / f_min).powf(b as f64 / bins as f64);
            let f1 = f_min * (f_max / f_min).powf((b + 1) as f64 / bins as f64);
            let k0 = ((f0 * n_fft as f64 / SR).floor() as usize).clamp(1, n_fft / 2 - 1);
            let k1 = ((f1 * n_fft as f64 / SR).ceil() as usize).clamp(k0 + 1, n_fft / 2);
            let mut p = 0.0;
            for k in k0..k1 {
                p += re[k] * re[k] + im[k] * im[k];
            }
            p /= (k1 - k0) as f64;
            let db = 10.0 * (p + 1e-18).log10();
            *slot = db;
            global_max = global_max.max(db);
        }
    }
    for (b, grid_row) in grid.iter_mut().enumerate() {
        for (c, cell) in grid_row.iter_mut().enumerate() {
            let norm = ((raw[c][b] - (global_max - 68.0)) / 68.0).clamp(0.0, 1.0);
            *cell = (norm * 1000.0).round() as f32 / 1000.0;
        }
    }
    grid
}

fn save_track(
    out_dir: &Path,
    id: &str,
    title: &str,
    atoms_used: &str,
    description: &str,
    mut stereo: Vec<f32>,
) -> TrackMeta {
    normalize_stereo(&mut stereo, 0.86);
    let filename = format!("{id}.wav");
    let wav = encode_wav_stereo_48k(&stereo);
    fs::write(out_dir.join(&filename), wav).expect("write wav");

    let fp = extract_fingerprint(&stereo);
    let peak = stereo.iter().map(|x| x.abs()).fold(1e-9f32, f32::max);
    let rms = (stereo.iter().map(|x| (*x as f64).powi(2)).sum::<f64>()
        / stereo.len().max(1) as f64)
        .sqrt();
    let spec = compute_spectrogram_grid(&stereo, 72, 28);

    TrackMeta {
        id: id.to_owned(),
        title: title.to_owned(),
        file: filename,
        duration_sec: (stereo.len() / 2) as f64 / SR,
        peak_dbfs: 20.0 * (peak as f64).log10(),
        rms_dbfs: 20.0 * rms.max(1e-9).log10(),
        brightness: fp.brightness,
        attack_sharpness: fp.attack_sharpness,
        roughness: fp.roughness,
        low_end: fp.low_end,
        erb_spectrum: fp.erb_spectrum,
        atoms_used: atoms_used.to_owned(),
        description: description.to_owned(),
        spectrogram_rows: spec,
    }
}

fn main() {
    let out_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/atomic_sound_prototype"));
    fs::create_dir_all(&out_dir).expect("create out_dir");

    println!("=== 5-Atom Unified Sound Physics Kernel — Verification Prototype ===");
    println!("Output directory: {}", out_dir.display());

    // 1. Quantitative mathematical invariant gates.
    let qav_drift = verify_qav_energy_conservation();
    let contact_drift = verify_unilateral_contact_conservation();
    let circuit_ok = verify_circuit_passivity();
    let (lin_hf, qav_hf, boost_db) = verify_von_karman_shimmer_cascade();

    println!(
        "[GATE 1] Rank-8 Airy QAV discrete energy drift (24k samples): {:.3e}",
        qav_drift
    );
    println!(
        "[GATE 2] González Discrete-Gradient Unilateral Contact drift: {:.3e}",
        contact_drift
    );
    println!(
        "[GATE 3] Cyclic 4-pole analog circuit zero-input passivity:   {}",
        circuit_ok
    );
    println!(
        "[GATE 4] von Kármán HF (>3 kHz) energy cascade from low modes only: linear={:.3e}, Airy-QAV={:.3e} (+{:.1} dB)",
        lin_hf, qav_hf, boost_db
    );

    let mut tracks = Vec::new();

    // 2. Track 1: Atomic Snare Drum (soft ghost -> center -> off-center -> dynamic roll).
    let t0 = Instant::now();
    let mut snare = SnareGraph::build(188.0, 1.0, 0.22, 0.35);
    let dur1 = (4.2 * SR) as usize;
    let mut buf1 = vec![0.0f32; dur1 * 2];
    let hits: &[(f64, f64)] = &[
        (0.10, 1.4), // ghost note
        (0.55, 5.2), // punchy medium hit
        (1.25, 9.5), // hard crack (pitch drop + snare rattle)
        (2.05, 2.2),
        (2.22, 3.0),
        (2.39, 4.1),
        (2.55, 5.8),
        (2.70, 7.6),
        (2.85, 10.5), // crescendo snare roll climax
    ];
    let mut hit_idx = 0;
    for i in 0..dur1 {
        let t = i as f64 / SR;
        if hit_idx < hits.len() && t >= hits[hit_idx].0 {
            snare.strike(hits[hit_idx].1);
            hit_idx += 1;
        }
        let (l, r) = snare.step_sample();
        buf1[i * 2] = l as f32;
        buf1[i * 2 + 1] = r as f32;
    }
    let snare_pct = (t0.elapsed().as_secs_f64() / 4.2) * 100.0;
    let snare_res = snare.net.max_nl_residual;
    tracks.push(save_track(
        &out_dir,
        "01_atomic_snare",
        "01. Snare Drum (2D Head + Shell + Bottom + 8 Preloaded Unilateral Wires)",
        "ModalField×3 + Storage×17 + PortLaw×18 (8 Unilateral Wire Contacts) + Junction×2 (Gyrators)",
        "Zero bespoke drum code: top membrane QAV pitch-drop couples via air gyrators through shell cavity to bottom head, slapping 8 preloaded unilateral steel snare wires.",
        buf1,
    ));

    // 3. Track 2: 3D DEC Curved Cymbal — A/B Linear (left 2.5s) vs Rank-8 Airy von Kármán QAV (right 3.5s)!
    let mut cym_lin = CymbalGraph::build(false, 0.0);
    let mut cym_qav = CymbalGraph::build(true, 1.8);
    let dur2_a = (2.6 * SR) as usize;
    let dur2_b = (3.6 * SR) as usize;
    let mut buf2 = vec![0.0f32; (dur2_a + dur2_b) * 2];
    for i in 0..dur2_a {
        if i == (0.12 * SR) as usize {
            cym_lin.strike(9.5);
        }
        let (l, r) = cym_lin.step_sample();
        buf2[i * 2] = l as f32;
        buf2[i * 2 + 1] = r as f32;
    }
    let t_cym = Instant::now();
    for i in 0..dur2_b {
        if i == (0.10 * SR) as usize {
            cym_qav.strike(2.2); // soft ride ping (near-linear)
        }
        if i == (1.05 * SR) as usize {
            cym_qav.strike(11.5); // full crash -> nonlinear shimmer bloom!
        }
        let (l, r) = cym_qav.step_sample();
        buf2[(dur2_a + i) * 2] = l as f32;
        buf2[(dur2_a + i) * 2 + 1] = r as f32;
    }
    let cymbal_pct = (t_cym.elapsed().as_secs_f64() / 3.6) * 100.0;
    tracks.push(save_track(
        &out_dir,
        "02_dec_cymbal_ab",
        "02. 3D DEC Cymbal A/B: Linear (0–2.6s) vs Rank-8 Airy von Kármán QAV (2.6–6.2s)",
        "DEC CotangentOperator -> ModalField (72 modes, Rank-8 Airy QAV) + Storage + UnilateralContact",
        "Exact 3D curved bell/bow triangle mesh compiled via Kerf DEC. Part A (linear) clangs cleanly; Part B soft ping stays pure while hard crash blooms into high-frequency bronze shimmer.",
        buf2,
    ));

    // 4. Track 3: Pure-Circuit Vintage Analog (4-Pole BJT Ladder Bass + 1176 JFET Compressor!).
    let t_lad = Instant::now();
    let mut ladder = AtomicLadderCircuit::build();
    let mut comp = AtomicJfetCompressor::build();
    let dur3 = (4.0 * SR) as usize;
    let mut buf3 = vec![0.0f32; dur3 * 2];
    let bass_notes: &[(f64, f64, f64)] = &[
        (0.0, 0.5, 55.0),
        (0.5, 0.5, 55.0),
        (1.0, 0.5, 65.41),
        (1.5, 0.5, 73.42),
        (2.0, 0.5, 82.41),
        (2.5, 0.5, 73.42),
        (3.0, 0.5, 65.41),
        (3.5, 0.5, 55.0),
    ];
    for i in 0..dur3 {
        let t = i as f64 / SR;
        let mut f0 = 55.0;
        let mut local = 0.0;
        for &(start, d, freq) in bass_notes {
            if t >= start && t < start + d {
                f0 = freq;
                local = t - start;
            }
        }
        let env = (local / 0.006).min(1.0) * (-local * 3.2).exp();
        let sweep =
            240.0 + 3200.0 * (0.5 - 0.5 * (TAU * t / 4.0).cos()) + 2100.0 * (-local * 7.5).exp();
        let raw = ladder.step_sample(f0, sweep, 2.95, 2.2, env);
        let squashed = comp.process(raw, 0.25, 0.25, 90.0);
        buf3[i * 2] = squashed as f32;
        buf3[i * 2 + 1] = squashed as f32;
    }
    let ladder_pct = (t_lad.elapsed().as_secs_f64() / 4.0) * 100.0;
    tracks.push(save_track(
        &out_dir,
        "03_circuit_ladder_1176",
        "03. Pure-Circuit 4-Pole BJT Ladder + 1176 JFET Compressor + Transformer",
        "Storage×4 (C) + PortLaw×9 (Tanh BJT, JFET) + Junction×5 (Gyrators, Transformer), 4× OS",
        "Zero filter or compressor DSP classes: raw Kirchhoff netlist solved by the exact same Schur–Minty kernel as the snare drum.",
        buf3,
    ));

    // 5. Track 4: 1D Tapered Brass Horn (Kelly–Lochbaum Flare + Burgers Shock + Bernoulli Lip!).
    let t_br = Instant::now();
    let mut horn = AtomicBrassHorn::build(233.08);
    let dur4 = (4.2 * SR) as usize;
    let mut buf4 = vec![0.0f32; dur4 * 2];
    let brass_notes: &[(f64, f64, f64)] = &[
        (0.05, 0.90, 233.08), // Bb3
        (1.00, 0.85, 293.66), // D4
        (1.90, 0.85, 349.23), // F4
        (2.80, 1.25, 466.16), // Bb4 fortissimo swell
    ];
    for i in 0..dur4 {
        let t = i as f64 / SR;
        let mut f0 = 233.08;
        let mut breath = 0.0;
        for &(s, d, freq) in brass_notes {
            if t >= s && t < s + d {
                f0 = freq;
                let u = (t - s) / d;
                let att = (u / 0.12).min(1.0);
                let rel = ((1.0 - u) / 0.15).min(1.0);
                // Swell from mellow to fortissimo Burgers bite!
                breath = att * rel * (0.48 + 0.52 * (u * PI).sin());
            }
        }
        let y = horn.step_sample(f0, breath);
        buf4[i * 2] = y as f32;
        buf4[i * 2 + 1] = y as f32;
    }
    let brass_pct = (t_br.elapsed().as_secs_f64() / 4.2) * 100.0;
    tracks.push(save_track(
        &out_dir,
        "04_waveline_brass_horn",
        "04. 1D Tapered Brass Horn (Kelly–Lochbaum Flare + Burgers + Bernoulli Lip)",
        "WaveLine (12-sec flare + Burgers) + PortLaw (Bernoulli + Turbulence) + Storage (Lip)",
        "Continuous self-sustained brass oscillation emerging from a 12-section scattering horn with pressure-dependent Burgers shock steepening.",
        buf4,
    ));

    // 6. Track 5: Impossible VLM Hybrid — Bowed 3D DEC Twisted Sculpture -> Horn -> 8-Line FDN Hall!
    let t_al = Instant::now();
    let mut alien = AlienBowedSculptureGraph::build(164.81);
    let dur5 = (5.0 * SR) as usize;
    let mut buf5 = vec![0.0f32; dur5 * 2];
    for i in 0..dur5 {
        let t = i as f64 / SR;
        // Slow cinematic pitch bend + bow pressure gesture on the twisted 3D glass/bronze saddle!
        let ratio = if t < 1.8 {
            1.0
        } else if t < 3.4 {
            1.0 + 0.189 * ((t - 1.8) / 0.25).min(1.0) // minor third glide
        } else {
            1.189 + 0.145 * ((t - 3.4) / 0.35).min(1.0) // up to fourth
        };
        let env = if t < 0.20 {
            t / 0.20
        } else if t < 4.0 {
            1.0
        } else {
            ((5.0 - t) / 1.0).max(0.0)
        };
        let vib = 1.0 + 0.008 * (TAU * 5.2 * t).sin();
        let bow_v = 0.34 + 0.06 * (TAU * 0.45 * t).sin();
        let (l, r) = alien.step_sample(ratio * vib, bow_v, 7.5 * env);
        buf5[i * 2] = l as f32;
        buf5[i * 2 + 1] = r as f32;
    }
    let alien_pct = (t_al.elapsed().as_secs_f64() / 5.0) * 100.0;
    tracks.push(save_track(
        &out_dir,
        "05_alien_bowed_3d_hybrid",
        "05. Impossible Hybrid: Bowed 3D DEC Sculpture -> Brass Horn -> Householder Hall",
        "DEC ModalField (36 modes, QAV) + Stribeck Bow + WaveLine Horn + 8-Line OrthogonalScatter",
        "No such instrument exists in nature: a cello bow excites a twisted 3D DEC saddle mesh coupled directly into a flared horn and 8-channel Householder reverb.",
        buf5,
    ));

    // 7. Track 6: Full Atomic Mini-Groove Mix (Kick + Snare + DEC Cymbal + Ladder Bass + 1176 + Bowed 3D Lead)!
    let bpm = 108.0;
    let beat_sec = 60.0 / bpm;
    let total_sec = 16.0 * beat_sec + 1.2;
    let n_mix = (total_sec * SR) as usize;
    let mut mix = vec![0.0f32; n_mix * 2];

    let mut kick = AtomicKickGraph::build();
    let mut snare_m = SnareGraph::build(192.0, 1.05, 0.24, 0.4);
    let mut cym_m = CymbalGraph::build(true, 1.6);
    let mut bass_m = AtomicLadderCircuit::build();
    let mut drum_comp = AtomicJfetCompressor::build();
    let mut lead_m = AlienBowedSculptureGraph::build(220.0);

    let kick_beats = [
        0.0, 1.5, 2.0, 4.0, 5.5, 6.0, 7.5, 8.0, 9.5, 10.0, 12.0, 13.5, 14.0,
    ];
    let snare_beats = [
        (1.0, 8.8),
        (2.75, 2.1),
        (3.0, 9.2),
        (5.0, 8.5),
        (6.75, 2.4),
        (7.0, 9.6),
        (9.0, 8.9),
        (10.75, 2.3),
        (11.0, 9.4),
        (13.0, 9.0),
        (14.75, 3.2),
        (15.0, 10.2),
    ];
    let cym_beats = [(0.0, 10.5), (4.0, 3.2), (8.0, 11.2), (12.0, 3.8)];
    let bass_seq = [
        (0.0, 1.5, 55.0),
        (1.5, 0.5, 55.0),
        (2.0, 2.0, 65.41),
        (4.0, 1.5, 73.42),
        (5.5, 0.5, 65.41),
        (6.0, 2.0, 55.0),
        (8.0, 1.5, 48.99),
        (9.5, 0.5, 55.0),
        (10.0, 2.0, 65.41),
        (12.0, 1.5, 73.42),
        (13.5, 0.5, 82.41),
        (14.0, 2.0, 55.0),
    ];

    let (mut ki, mut si, mut ci) = (0, 0, 0);
    for i in 0..n_mix {
        let t = i as f64 / SR;
        let beat = t / beat_sec;

        if ki < kick_beats.len() && beat >= kick_beats[ki] {
            kick.strike(11.5);
            ki += 1;
        }
        if si < snare_beats.len() && beat >= snare_beats[si].0 {
            snare_m.strike(snare_beats[si].1);
            si += 1;
        }
        if ci < cym_beats.len() && beat >= cym_beats[ci].0 {
            cym_m.strike(cym_beats[ci].1);
            ci += 1;
        }

        let k_sig = kick.step_sample() * 1.45;
        let (sl, sr_s) = snare_m.step_sample();
        let (cl, cr) = cym_m.step_sample();

        // Glue Kick + Snare through our pure-circuit atomic 1176 JFET bus compressor!
        let drum_mono = k_sig + 0.55 * (sl + sr_s);
        let drum_glue = drum_comp.process(drum_mono, 0.22, 0.35, 85.0);
        let dl = 0.65 * drum_glue + 0.45 * sl + 0.36 * cl;
        let dr = 0.65 * drum_glue + 0.45 * sr_s + 0.36 * cr;

        // Analog circuit bass.
        let mut bf = 55.0;
        let mut blocal = 9.0;
        for &(bs, bd, freq) in &bass_seq {
            if beat >= bs && beat < bs + bd {
                bf = freq;
                blocal = (beat - bs) * beat_sec;
            }
        }
        let benv = if blocal < 3.0 {
            (blocal / 0.005).min(1.0) * (-blocal * 2.8).exp()
        } else {
            0.0
        };
        let bcut = 210.0
            + 1700.0 * (-blocal * 6.5).exp()
            + 450.0 * (0.5 - 0.5 * (TAU * beat / 16.0).cos());
        let bass_sig = bass_m.step_sample(bf, bcut, 2.35, 2.0, benv) * 0.42;

        // Bowed 3D DEC sculpture pad entering at bar 2 (beat 4..15).
        let lead_env = if (4.0..15.0).contains(&beat) {
            ((beat - 4.0) / 1.5).min(1.0) * ((15.0 - beat) / 1.5).min(1.0)
        } else {
            0.0
        };
        let lead_ratio = if beat < 8.0 {
            1.0
        } else if beat < 12.0 {
            1.1892
        } else {
            1.3348
        };
        let (ll, lr) = lead_m.step_sample(lead_ratio, 0.34, 7.0 * lead_env);

        mix[i * 2] = (dl + bass_sig + 0.24 * ll).tanh() as f32;
        mix[i * 2 + 1] = (dr + bass_sig + 0.24 * lr).tanh() as f32;
    }
    tracks.push(save_track(
        &out_dir,
        "06_atomic_groove_mix",
        "06. Full 5-Atom Groove Mix (Kick + Snare + DEC Cymbal + Ladder Bass + 1176 + Bowed 3D Lead)",
        "100% 5-Atom Kernel — ZERO Instrument Classes, ZERO Samples, ZERO Plugins",
        "Complete 108 BPM stereo arrangement synthesized purely from compositions of Storage, WaveLine, ModalField, PortLaw, and Junction.",
        mix,
    ));

    let report = GateReport {
        qav_energy_rel_drift: qav_drift,
        contact_energy_rel_drift: contact_drift,
        circuit_zero_input_passivity_ok: circuit_ok,
        cymbal_hf_transfer_linear_ratio: lin_hf,
        cymbal_hf_transfer_airy_qav_ratio: qav_hf,
        cymbal_hf_boost_db: boost_db,
        snare_max_nl_residual: snare_res,
        cpu_realtime_percent: CpuTelemetry {
            snare_pct_core: snare_pct,
            cymbal_qav_pct_core: cymbal_pct,
            ladder_4x_pct_core: ladder_pct,
            brass_horn_pct_core: brass_pct,
            alien_hybrid_pct_core: alien_pct,
        },
        tracks,
    };

    let json = serde_json::to_string_pretty(&report).expect("serialize report");
    fs::write(out_dir.join("report.json"), &json).expect("write report.json");

    println!("\n=== CPU Real-Time Cost (% of 1 CPU Core at 48 kHz) ===");
    println!(
        "  Snare (3 ModalFields + 8 Unilateral Wires):  {:5.2}%",
        snare_pct
    );
    println!(
        "  DEC Cymbal (72 modes, Rank-8 Airy QAV):      {:5.2}%",
        cymbal_pct
    );
    println!(
        "  4-Pole BJT Ladder + 1176 JFET (4× OS):       {:5.2}%",
        ladder_pct
    );
    println!(
        "  12-Sec Tapered Brass Horn (Burgers+Lip):     {:5.2}%",
        brass_pct
    );
    println!(
        "  Bowed 3D DEC Sculpture + Horn + 8-Line FDN:  {:5.2}%",
        alien_pct
    );
    println!(
        "  Snare max Schur–Minty residual:              {:.3e}",
        snare_res
    );
    println!(
        "Wrote {} WAVs + report.json to {}",
        report.tracks.len(),
        out_dir.display()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_r_airy_qav_conserves_discrete_energy_to_machine_precision() {
        let drift = verify_qav_energy_conservation();
        assert!(
            drift < 1e-11,
            "Rank-8 Airy QAV relative energy drift {drift:.3e} exceeded 1e-11"
        );
    }

    #[test]
    fn gonzalez_discrete_gradient_unilateral_contact_conserves_energy() {
        let drift = verify_unilateral_contact_conservation();
        assert!(
            drift < 1e-10,
            "Unilateral contact discrete energy drift {drift:.3e} exceeded 1e-10"
        );
    }

    #[test]
    fn airy_qav_transfers_energy_from_low_modes_into_zero_high_modes() {
        let (lin, qav, boost_db) = verify_von_karman_shimmer_cascade();
        assert!(
            lin < 1e-12,
            "Linear plate should not excite zero high modes (got {lin:.3e})"
        );
        assert!(
            qav > 1e-4 && boost_db > 40.0,
            "Rank-8 Airy QAV must cascade energy into high modes (got qav={qav:.3e}, +{boost_db:.1} dB)"
        );
    }

    #[test]
    fn cyclic_analog_circuit_is_strictly_passive_at_zero_input() {
        assert!(verify_circuit_passivity());
    }

    #[test]
    fn all_five_atomic_graphs_produce_finite_audible_non_trivial_signal() {
        let mut snare = SnareGraph::build(188.0, 1.0, 0.22, 0.35);
        snare.strike(8.0);
        let mut s_peak = 0.0f64;
        for _ in 0..4800 {
            let (l, r) = snare.step_sample();
            assert!(l.is_finite() && r.is_finite());
            s_peak = s_peak.max(l.abs()).max(r.abs());
        }
        assert!(s_peak > 1e-3, "snare peak too small: {s_peak}");

        let mut cym = CymbalGraph::build(true, 0.30);
        cym.strike(9.0);
        let mut c_peak = 0.0f64;
        for _ in 0..4800 {
            let (l, r) = cym.step_sample();
            assert!(l.is_finite() && r.is_finite());
            c_peak = c_peak.max(l.abs()).max(r.abs());
        }
        assert!(c_peak > 1e-3, "cymbal peak too small: {c_peak}");

        let mut horn = AtomicBrassHorn::build(233.08);
        let mut h_peak = 0.0f64;
        for _ in 0..4800 {
            let y = horn.step_sample(233.08, 0.85);
            assert!(y.is_finite());
            h_peak = h_peak.max(y.abs());
        }
        assert!(h_peak > 1e-3, "brass horn peak too small: {h_peak}");

        let mut alien = AlienBowedSculptureGraph::build(164.81);
        let mut a_peak = 0.0f64;
        for _ in 0..14400 {
            let (l, r) = alien.step_sample(1.0, 0.34, 7.5);
            assert!(l.is_finite() && r.is_finite());
            a_peak = a_peak.max(l.abs()).max(r.abs());
        }
        assert!(a_peak > 1e-3, "alien hybrid peak too small: {a_peak}");
    }
}
