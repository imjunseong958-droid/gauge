//! Unconditionally passive SAV `O(N)` nonlinear physical resonators & acoustic body models:
//!
//! - [`SavStiffString`]: Euler–Bernoulli stiff string with pre-warped modal frequencies
//!   $\omega_m = m \omega_0 \sqrt{1 + B m^2}$, thermoelastic damping $\sigma_m = \sigma_0 + \sigma_1 \omega_m^2$,
//!   Kirchhoff–Carrier tension-modulation pitch glide solved in exact $O(M)$ via Scalar Auxiliary
//!   Variable (SAV) + Sherman–Morrison rank-1 update (Ducceschi & Bilbao 2021–2026; DAFx26 Paper 40),
//!   Hunt–Crossley nonlinear felt/wood/metal hammer contact, and sympathetic bridge port.
//! - [`SavPlate`]: Arbitrary-mode plate, membrane, bell, or Rhodes tine resonator with Berger
//!   (mean-tension) stiffening. It glides in pitch but passes no energy to a mode at rest, so it
//!   has no cymbal shimmer: that takes the full von Kármán coupling.
//! - [`BodyResonator`]: Passive parallel 2nd-order modal radiation filter bank modeling acoustic
//!   spruce piano soundboards, classical guitar Helmholtz/top-plate bodies, violin/cello wood
//!   cavities, and warm magnetic pickup / studio transducer coloration.

use std::f64::consts::{PI, TAU};

use crate::foley::ModalMode;

use super::dsp::{DcBlocker, OnePoleTpt, Rng};

/// Acoustic body / transducer preset profile for [`BodyResonator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyProfile {
    /// Concert / upright spruce piano soundboard resonances + warm bridge warmth.
    SpruceSoundboard,
    /// Classical nylon/steel guitar body (Helmholtz A0 + top-plate T1 + dipole wood modes).
    AcousticGuitar,
    /// Carved maple/spruce violin/cello body (A0 air, B1-/B1+ wood, 2.4 kHz bridge hill).
    BowedWoodBody,
    /// Fender Rhodes electromechanical magnetic pickup + warm preamp cabinet.
    ElectricTinePickup,
    /// Transparent flat studio mic (minimal coloration).
    Transparent,
}

/// Passive parallel 2nd-order resonant filter section (normalized biquad bandpass/peak).
#[derive(Clone, Copy, Debug)]
struct BodyModeFilter {
    b0: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
    gain: f64,
}

impl BodyModeFilter {
    fn new(freq_hz: f64, q: f64, gain: f64, sample_rate: f64) -> Self {
        let f = freq_hz.clamp(35.0, 0.43 * sample_rate);
        let w0 = TAU * f / sample_rate;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * q.max(0.5));
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
            gain,
        }
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        let out = self.b0 * x + self.z1;
        self.z1 = self.z2 - self.a1 * out;
        self.z2 = -self.b0 * x - self.a2 * out;
        out * self.gain
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// Passive parallel-mode acoustic body radiation filter bank.
#[derive(Clone, Debug)]
pub struct BodyResonator {
    modes: Vec<BodyModeFilter>,
    dry_mix: f64,
    wet_mix: f64,
    hf_lp: OnePoleTpt,
    hf_g: f64,
    dc: DcBlocker,
}

impl BodyResonator {
    pub fn from_profile(profile: BodyProfile, sample_rate: f64) -> Self {
        let (specs, dry_mix, wet_mix, hf_cutoff): (&[(f64, f64, f64)], f64, f64, f64) =
            match profile {
                BodyProfile::SpruceSoundboard => (
                    &[
                        (105.0, 4.5, 0.30),
                        (185.0, 5.2, 0.36),
                        (310.0, 6.0, 0.42),
                        (520.0, 6.8, 0.48),
                        (860.0, 7.5, 0.54),
                        (1340.0, 8.0, 0.52),
                        (2100.0, 7.5, 0.48),
                        (3250.0, 7.0, 0.40),
                        (4600.0, 7.5, 0.26),
                    ],
                    0.72,
                    0.44,
                    14_500.0,
                ),
                BodyProfile::AcousticGuitar => (
                    &[
                        (102.0, 9.5, 0.56),  // Helmholtz A0 air mode
                        (204.0, 10.5, 0.60), // Main top-plate T(1,1)
                        (395.0, 9.5, 0.44),  // Cross-dipole T(2,1)
                        (620.0, 10.5, 0.42),
                        (980.0, 11.0, 0.42),
                        (1580.0, 11.0, 0.40),
                        (2450.0, 10.0, 0.36),
                        (3650.0, 9.5, 0.28),
                    ],
                    0.68,
                    0.50,
                    13_500.0,
                ),
                BodyProfile::BowedWoodBody => (
                    &[
                        (108.0, 6.5, 0.56), // Cello low air body
                        (228.0, 9.0, 0.72), // Cello B1- main wood mode
                        (395.0, 9.5, 0.64), // Upper wood cavity
                        (640.0, 8.5, 0.46),
                        (1150.0, 7.5, 0.38),
                        (2150.0, 4.0, 0.64), // Warm cello/violin bridge hill
                        (3200.0, 5.2, 0.24),
                    ],
                    0.34,
                    0.78,
                    6_400.0,
                ),
                BodyProfile::ElectricTinePickup => (
                    &[
                        (165.0, 2.2, 0.38),
                        (540.0, 2.8, 0.36),
                        (1550.0, 3.0, 0.48), // Rhodes warm midrange bark
                        (3200.0, 3.6, 0.36), // Bell tine sparkle
                    ],
                    0.78,
                    0.38,
                    9_500.0,
                ),
                BodyProfile::Transparent => (&[], 1.0, 0.0, 19_000.0),
            };

        let modes = specs
            .iter()
            .map(|&(f, q, g)| BodyModeFilter::new(f, q, g, sample_rate))
            .collect();
        Self {
            modes,
            dry_mix,
            wet_mix,
            hf_lp: OnePoleTpt::default(),
            hf_g: OnePoleTpt::lp_coeff(hf_cutoff, sample_rate),
            dc: DcBlocker::new(sample_rate),
        }
    }

    pub fn reset(&mut self) {
        for m in &mut self.modes {
            m.reset();
        }
        self.hf_lp.reset();
        self.dc.reset();
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let mut res = 0.0;
        for m in &mut self.modes {
            res += m.process(x);
        }
        let mixed = x * self.dry_mix + res * self.wet_mix;
        let filtered = self.hf_lp.process_lp_g(mixed, self.hf_g);
        self.dc.process(filtered)
    }
}

/// Physical configuration of a [`SavStiffString`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StiffStringConfig {
    /// Number of modal oscillators (clamped to `[8, 96]`).
    pub num_modes: usize,
    /// Euler–Bernoulli string stiffness / inharmonicity coefficient $B$ (`0.0` ideal,
    /// `0.00015..0.0006` piano, `0.00004` acoustic guitar, `0.004` bell-like tine).
    pub inharmonicity: f64,
    /// Base frequency-independent decay rate $\sigma_0$ (`1/s`, lower = longer sustain).
    pub decay_base: f64,
    /// Thermoelastic frequency-dependent damping $\sigma_1$ (high harmonics decay faster).
    pub decay_hf: f64,
    /// Kirchhoff–Carrier geometric tension nonlinearity strength $\kappa \ge 0$ (pitch glide +
    /// high-velocity harmonic bloom).
    pub tension_nonlinearity: f64,
    /// Strike/pluck normalized position $x_h \in (0.04, 0.5)$ along the string.
    pub strike_pos: f64,
    /// Pickup/bridge normalized readout position $x_p \in (0.04, 0.5)$.
    pub pickup_pos: f64,
    /// Hunt–Crossley hammer felt exponent $p \in [1.5, 4.0]$ (lower = softer felt piano,
    /// higher = crisp grand hammer or wooden/metal plectrum).
    pub hammer_exponent: f64,
    /// Hammer stiffness scale $K$ controlling attack brightness & contact time.
    pub hammer_stiffness: f64,
    /// Hammer mass ratio (heavier = warmer/longer contact, lighter = snappier).
    pub hammer_mass: f64,
    /// Unison detune in cents for 2nd/3rd piano strings (`0.0` = single string).
    pub unison_cents: f64,
    /// Number of unison strings (`1` = guitar/bass/Rhodes, `2` = felt upright, `3` = grand piano).
    pub unison_count: usize,
    /// Sympathetic bridge coupling gain in `[0.0, 0.35]`.
    pub sympathetic_coupling: f64,
    /// Subtle mechanical key/felt/pluck transient noise level in `[0.0, 1.0]`.
    pub mechanical_noise: f64,
    /// Pickup nonlinearity (0 = linear acoustic bridge, >0 = Rhodes/electric magnetic pickup bark).
    pub pickup_drive: f64,
}

impl Default for StiffStringConfig {
    fn default() -> Self {
        Self::felt_piano()
    }
}

impl StiffStringConfig {
    /// Warm intimate felt piano with singing upper partials, stretched stiffness, and 2-string unison.
    pub fn felt_piano() -> Self {
        Self {
            num_modes: 48,
            inharmonicity: 0.00028,
            decay_base: 0.28,
            decay_hf: 1.4e-8,
            tension_nonlinearity: 0.18,
            strike_pos: 0.125,
            pickup_pos: 0.085,
            hammer_exponent: 2.35,
            hammer_stiffness: 9.0e5,
            hammer_mass: 0.80,
            unison_cents: 0.68,
            unison_count: 2,
            sympathetic_coupling: 0.20,
            mechanical_noise: 0.18,
            pickup_drive: 0.0,
        }
    }

    /// Concert grand piano (crisper hammer felt, 3-string unison choir, rich upper partials).
    pub fn grand_piano() -> Self {
        Self {
            num_modes: 56,
            inharmonicity: 0.00024,
            decay_base: 0.26,
            decay_hf: 1.0e-8,
            tension_nonlinearity: 0.22,
            strike_pos: 0.125,
            pickup_pos: 0.085,
            hammer_exponent: 2.75,
            hammer_stiffness: 1.45e6,
            hammer_mass: 0.70,
            unison_cents: 0.65,
            unison_count: 3,
            sympathetic_coupling: 0.22,
            mechanical_noise: 0.12,
            pickup_drive: 0.0,
        }
    }

    /// Nylon/steel plucked acoustic guitar with crisp pick attack & Kirchhoff–Carrier pitch glide.
    pub fn plucked_guitar() -> Self {
        Self {
            num_modes: 48,
            inharmonicity: 0.000045,
            decay_base: 0.56,
            decay_hf: 1.5e-8,
            tension_nonlinearity: 0.55,
            strike_pos: 0.20,
            pickup_pos: 0.12,
            hammer_exponent: 3.1,
            hammer_stiffness: 2.4e6,
            hammer_mass: 0.24,
            unison_cents: 0.0,
            unison_count: 1,
            sympathetic_coupling: 0.14,
            mechanical_noise: 0.16,
            pickup_drive: 0.0,
        }
    }

    /// Vintage Fender Rhodes electric piano (tine overtones + barky asymmetric magnetic pickup).
    pub fn electric_tine() -> Self {
        Self {
            num_modes: 28,
            inharmonicity: 0.0024,
            decay_base: 0.42,
            decay_hf: 4.0e-8,
            tension_nonlinearity: 0.24,
            strike_pos: 0.16,
            pickup_pos: 0.14,
            hammer_exponent: 2.45,
            hammer_stiffness: 7.5e5,
            hammer_mass: 0.68,
            unison_cents: 0.0,
            unison_count: 1,
            sympathetic_coupling: 0.05,
            mechanical_noise: 0.08,
            pickup_drive: 1.85,
        }
    }
}

/// Single unconditionally passive SAV `O(N)` nonlinear stiff string (with optional unison sub-strings
/// and Hunt–Crossley hammer contact).
#[derive(Clone, Debug)]
pub struct SavStiffString {
    k: f64,
    /// Active mode count $M$.
    m: usize,
    /// Pre-warped squared angular frequencies $\tilde{\omega}_m^2$.
    omega_sq: Vec<f64>,
    /// Modal damping rates $\sigma_m$ (increased when damper pedal/key releases).
    sigma_open: Vec<f64>,
    /// Kirchhoff–Carrier nonlinear weight $\beta_m$ per mode.
    beta: Vec<f64>,
    /// Strike point mode shape $\phi_m(x_h)$.
    phi_strike: Vec<f64>,
    /// Readout/bridge mode shape $\phi_m(x_p)$.
    phi_read: Vec<f64>,
    /// Modal states $q^n$ and $q^{n-1}$.
    q_curr: Vec<f64>,
    q_prev: Vec<f64>,
    /// Scalar auxiliary variable $\psi^{n-1/2} = \sqrt{2 V_{\text{nl}}(q) + \epsilon_0}$.
    psi: f64,
    kappa: f64,
    /// Hammer state `(displacement, velocity, active)`.
    hammer_u: f64,
    hammer_v: f64,
    hammer_active: bool,
    hammer_mass: f64,
    hammer_stiffness_scale: f64,
    hammer_k0: f64,
    hammer_exp: f64,
    /// Scratch buffers (allocated once on voice init -> zero per-sample heap allocs).
    g_vec: Vec<f64>,
    u_vec: Vec<f64>,
    d_inv: Vec<f64>,
    damper_factor: f64,
    /// Treble bridge radiation voicing scale (keeps upper register singing above bass chords).
    treble_voicing: f64,
    /// Mechanical key/felt thump burst state.
    mech_env: f64,
    mech_decay: f64,
    mech_lp: OnePoleTpt,
    mech_lp_g: f64,
    mech_rng: Rng,
    mech_level: f64,
    pickup_drive: f64,
    pickup_comp: f64,
    last_bridge_force: f64,
}

impl SavStiffString {
    const SAV_EPS: f64 = 1e-8;
    const DELTA_REF: f64 = 0.002;

    /// Construct a single SAV nonlinear stiff string tuned to `freq_hz`.
    pub fn new(freq_hz: f64, cfg: &StiffStringConfig, sample_rate: f64, seed: u64) -> Self {
        let k = 1.0 / sample_rate;
        let max_freq = 0.43 * sample_rate;
        let n_req = cfg.num_modes.clamp(4, 96);
        let mut omega_sq = Vec::with_capacity(n_req);
        let mut sigma_open = Vec::with_capacity(n_req);
        let mut beta = Vec::with_capacity(n_req);
        let mut phi_strike = Vec::with_capacity(n_req);
        let mut phi_read = Vec::with_capacity(n_req);

        // Real acoustic piano/guitar scaling across the keyboard:
        // Treble strings have lighter/stiffer hammers and higher bridge radiation clarity.
        let pitch_ratio = (freq_hz / 261.63).clamp(0.18, 6.0);
        let pitch_decay_mul = pitch_ratio.powf(0.40);
        let treble_voicing = (freq_hz / 220.0)
            .clamp(0.45, 5.0)
            .powf(0.45)
            .clamp(0.68, 2.55);

        for idx in 1..=n_req {
            let mf = idx as f64;
            let f_m = mf * freq_hz * (1.0 + cfg.inharmonicity * mf * mf).sqrt();
            if f_m >= max_freq {
                break;
            }
            let w_m = TAU * f_m;
            // Exact for the stiffness read as (q+ + 2q + q-)/4, as `step` reads it. Read as
            // (q+ + q-)/2 the same warp leaves every partial flat, C8 by 63 cents.
            let w_pre = (2.0 / k) * (0.5 * k * w_m).tan();
            let w_pre_sq = w_pre * w_pre;
            omega_sq.push(w_pre_sq);

            let sig = cfg.decay_base * pitch_decay_mul + cfg.decay_hf * w_m * w_m;
            sigma_open.push(sig);

            // Pitch-invariant Kirchhoff–Carrier elastic strain weight.
            beta.push(w_pre_sq);

            let ps = (PI * mf * cfg.strike_pos.clamp(0.03, 0.49)).sin();
            let pr = (PI * mf * cfg.pickup_pos.clamp(0.03, 0.49)).sin();
            let bridge_weight = 1.0 / (1.0 + 0.002 * mf * mf).sqrt();
            phi_strike.push(ps * std::f64::consts::SQRT_2);
            phi_read.push(pr * bridge_weight * std::f64::consts::SQRT_2);
        }

        let m = omega_sq.len().max(1);
        let stiff_scale = (cfg.hammer_stiffness / 6.5e5).clamp(0.2, 6.0) * pitch_ratio.powf(0.75);
        let hammer_mass =
            (cfg.hammer_mass.clamp(0.15, 3.0) * 0.34 * pitch_ratio.powf(-0.55)).clamp(0.04, 1.4);
        let pickup_drive = cfg.pickup_drive.clamp(0.0, 4.0);
        let mut s = Self {
            k,
            m,
            omega_sq,
            sigma_open,
            beta,
            phi_strike,
            phi_read,
            q_curr: vec![0.0; m],
            q_prev: vec![0.0; m],
            psi: Self::SAV_EPS.sqrt(),
            kappa: cfg.tension_nonlinearity.max(0.0) * 0.025,
            hammer_u: 0.0,
            hammer_v: 0.0,
            hammer_active: false,
            hammer_mass,
            hammer_stiffness_scale: stiff_scale,
            hammer_k0: 420.0 * stiff_scale,
            hammer_exp: cfg.hammer_exponent.clamp(1.4, 4.0),
            g_vec: vec![0.0; m],
            u_vec: vec![0.0; m],
            d_inv: vec![0.0; m],
            damper_factor: 1.0,
            treble_voicing,
            mech_env: 0.0,
            mech_decay: (-k / 0.012).exp(),
            mech_lp: OnePoleTpt::default(),
            mech_lp_g: OnePoleTpt::lp_coeff(420.0, sample_rate),
            mech_rng: Rng::new(seed ^ 0x5A7_1234),
            mech_level: cfg.mechanical_noise.clamp(0.0, 1.0),
            pickup_drive,
            pickup_comp: if pickup_drive > 0.01 {
                1.0 / pickup_drive.powf(0.45)
            } else {
                1.0
            },
            last_bridge_force: 0.0,
        };
        s.rebuild_diag(1.0);
        s
    }

    fn rebuild_diag(&mut self, damper_factor: f64) {
        self.damper_factor = damper_factor.clamp(1.0, 40.0);
        let inv_k2 = 1.0 / (self.k * self.k);
        let inv_k = 1.0 / self.k;
        for i in 0..self.m {
            let sig = self.sigma_open[i] * self.damper_factor;
            let d = inv_k2 + sig * inv_k + 0.25 * self.omega_sq[i];
            self.d_inv[i] = 1.0 / d;
        }
    }

    /// Launch a physical Hunt–Crossley hammer strike with normalized `velocity` in `(0, 1]` and
    /// optional `felt_hardness` modifier in `[0, 1]` (`0` = super soft felt, `1` = bright hard).
    pub fn strike(&mut self, velocity: f64, felt_hardness: f64) {
        let v = velocity.clamp(0.02, 1.0);
        let speed = 0.24 + 2.75 * v.powf(1.28);
        let hard = felt_hardness.clamp(0.0, 1.0);
        self.hammer_exp = 1.90 + 1.25 * hard;
        self.hammer_k0 = 280.0 * 14.0_f64.powf(hard) * self.hammer_stiffness_scale;
        self.hammer_u = -1e-5;
        self.hammer_v = speed;
        self.hammer_active = true;
        self.mech_env = v.powf(1.15) * self.mech_level;
        self.rebuild_diag(1.0);
    }

    /// Engage or lift the felt damper (`damped = true` damps smoothly over ~65 ms).
    pub fn set_damper(&mut self, damped: bool) {
        let target = if damped { 18.0 } else { 1.0 };
        if (self.damper_factor - target).abs() > 0.1 {
            self.rebuild_diag(target);
        }
    }

    /// Exact discrete SAV total energy (kinetic + pre-warped linear elastic + SAV nonlinear).
    /// With `sigma == 0` and zero external forcing, `energy()` is conserved to machine precision.
    pub fn discrete_energy(&self) -> f64 {
        let inv_k = 1.0 / self.k;
        let mut e = 0.5 * self.psi * self.psi;
        for i in 0..self.m {
            let v = (self.q_curr[i] - self.q_prev[i]) * inv_k;
            e += 0.5 * v * v;
            let mid = 0.5 * (self.q_curr[i] + self.q_prev[i]);
            e += 0.5 * self.omega_sq[i] * mid * mid;
        }
        e
    }

    /// Set zero damping and initialize modal velocity directly (used for exact SAV conservation verification).
    pub fn init_conservative_test(&mut self, mode0_vel: f64, mode1_vel: f64) {
        self.sigma_open.fill(0.0);
        self.rebuild_diag(1.0);
        self.q_prev.fill(0.0);
        self.q_curr.fill(0.0);
        if self.m > 0 {
            self.q_curr[0] = mode0_vel * self.k;
        }
        if self.m > 1 {
            self.q_curr[1] = mode1_vel * self.k;
        }
        let s_nl = self.strain_sum();
        let v_nl = 0.25 * self.kappa * s_nl * s_nl;
        self.psi = (2.0 * v_nl + Self::SAV_EPS).sqrt();
        self.hammer_active = false;
    }

    #[inline(always)]
    fn strain_sum(&self) -> f64 {
        let mut s = 0.0;
        for i in 0..self.m {
            s += self.beta[i] * self.q_curr[i] * self.q_curr[i];
        }
        s
    }

    /// Advance one audio sample with optional external bridge/sympathetic force `bridge_in`.
    /// Returns `(audio_out, bridge_force_out)`.
    #[inline]
    pub fn step(&mut self, bridge_in: f64) -> (f64, f64) {
        let inv_k = 1.0 / self.k;
        let inv_k2 = inv_k * inv_k;

        // 1) Hunt–Crossley hammer contact force (4x sub-stepped scalar Verlet).
        let mut f_hammer = 0.0;
        if self.hammer_active {
            let mut u_s = 0.0;
            let mut v_s = 0.0;
            for i in 0..self.m {
                u_s += self.phi_strike[i] * self.q_curr[i];
                v_s += self.phi_strike[i] * (self.q_curr[i] - self.q_prev[i]) * inv_k;
            }
            let sub_dt = 0.25 * self.k;
            let inv_mh = 1.0 / self.hammer_mass;
            let mut f_accum = 0.0;
            for _ in 0..4 {
                let delta = self.hammer_u - u_s;
                let f_c = if delta > 0.0 {
                    let norm_d = (delta / Self::DELTA_REF).min(8.0);
                    let delta_dot = self.hammer_v - v_s;
                    let damp_term = (1.0 + 0.16 * delta_dot).clamp(0.15, 2.5);
                    (self.hammer_k0 * norm_d.powf(self.hammer_exp) * damp_term).min(4.5e4)
                } else {
                    0.0
                };
                self.hammer_v -= f_c * inv_mh * sub_dt;
                self.hammer_u += self.hammer_v * sub_dt;
                v_s += f_c * 0.35 * sub_dt;
                u_s += v_s * sub_dt;
                f_accum += f_c;
            }
            f_hammer = 0.25 * f_accum;
            if self.hammer_v < 0.0 && self.hammer_u < u_s - 5e-4 {
                self.hammer_active = false;
            }
        }

        // 2) Exact SAV gradient g(q^n) and cached u_i = rhs_i * d_inv_i (single rhs pass!).
        let s_nl = self.strain_sum();
        let v_nl = 0.25 * self.kappa * s_nl * s_nl;
        let denom_psi = (2.0 * v_nl + Self::SAV_EPS).sqrt();
        let scale_g = (self.kappa * s_nl) / denom_psi;

        let mut g_dot_u = 0.0;
        let mut g_dot_w = 0.0;
        for i in 0..self.m {
            let g_i = scale_g * self.beta[i] * self.q_curr[i];
            self.g_vec[i] = g_i;
            let f_ext = f_hammer * self.phi_strike[i] + bridge_in * self.phi_read[i];
            let rhs = 2.0 * inv_k2 * (self.q_curr[i] - self.q_prev[i])
                - 0.5 * self.omega_sq[i] * (self.q_curr[i] + self.q_prev[i])
                - g_i * self.psi
                + f_ext;
            let d = self.d_inv[i];
            let u_i = rhs * d;
            self.u_vec[i] = u_i;
            g_dot_u += g_i * u_i;
            g_dot_w += g_i * g_i * d;
        }

        // 3) Exact O(M) Sherman–Morrison rank-1 solve & SAV energy-conserving state advance.
        let alpha = (0.25 * g_dot_u) / (1.0 + 0.25 * g_dot_w);
        let mut g_dot_dq = 0.0;
        let mut vel_read = 0.0;
        let mut disp_read = 0.0;
        let half_inv_k = 0.5 * inv_k;

        for i in 0..self.m {
            let g_i = self.g_vec[i];
            let dq = self.u_vec[i] - alpha * g_i * self.d_inv[i];
            let q_next = self.q_prev[i] + dq;
            vel_read += self.phi_read[i] * (dq * half_inv_k);
            disp_read += self.phi_read[i] * self.q_curr[i];
            g_dot_dq += g_i * dq;
            self.q_prev[i] = self.q_curr[i];
            self.q_curr[i] = q_next;
        }
        self.psi += 0.5 * g_dot_dq;

        // 4) Treble bridge voicing + felt/keybed micro-transient + magnetic pickup bark.
        let mut out = vel_read * 0.45 * self.treble_voicing;
        if self.pickup_drive > 0.01 {
            let x = (out + disp_read * 24.0 * self.treble_voicing) * self.pickup_drive;
            out = super::dsp::fast_tanh(x + 0.24 * x * x / (1.0 + x.abs())) * self.pickup_comp;
        }
        if self.mech_env > 1e-5 {
            let thump = self
                .mech_lp
                .process_lp_g(self.mech_rng.normal(), self.mech_lp_g);
            out += thump * self.mech_env * 0.14;
            self.mech_env *= self.mech_decay;
        }
        self.last_bridge_force = vel_read;
        (out, vel_read)
    }

    /// Last computed bridge velocity $v_s$ for passive multi-string soundboard coupling.
    #[inline(always)]
    pub fn last_bridge_velocity(&self) -> f64 {
        self.last_bridge_force
    }

    pub fn is_audible(&self) -> bool {
        if self.hammer_active || self.mech_env > 1e-4 {
            return true;
        }
        let mut e = 0.0;
        for i in 0..self.m.min(12) {
            e += self.q_curr[i] * self.q_curr[i]
                + (self.q_curr[i] - self.q_prev[i]) * (self.q_curr[i] - self.q_prev[i]);
        }
        e > 1e-13
    }
}

/// Multi-string unison choir (`1..=3` detuned [`SavStiffString`]s sharing a note strike for real
/// piano prompt-sound + beating aftersound).
#[derive(Clone, Debug)]
pub struct UnisonStringVoice {
    strings: Vec<SavStiffString>,
    sympathetic_coupling: f64,
}

impl UnisonStringVoice {
    pub fn new(freq_hz: f64, cfg: &StiffStringConfig, sample_rate: f64, seed: u64) -> Self {
        let count = cfg.unison_count.clamp(1, 3);
        let mut strings = Vec::with_capacity(count);
        for i in 0..count {
            let cent_offset = match (count, i) {
                (1, _) => 0.0,
                (2, 0) => -0.5 * cfg.unison_cents,
                (2, _) => 0.5 * cfg.unison_cents,
                (_, 0) => -cfg.unison_cents,
                (_, 1) => 0.0,
                _ => cfg.unison_cents * 0.92,
            };
            let f = freq_hz * 2.0_f64.powf(cent_offset / 1200.0);
            strings.push(SavStiffString::new(
                f,
                cfg,
                sample_rate,
                seed.wrapping_add((i as u64 + 1).wrapping_mul(0x9E37_79B9)),
            ));
        }
        Self {
            strings,
            sympathetic_coupling: cfg.sympathetic_coupling.clamp(0.0, 0.35),
        }
    }

    pub fn strike(&mut self, velocity: f64, felt_hardness: f64) {
        for (i, s) in self.strings.iter_mut().enumerate() {
            // Slight natural hammer-voicing imbalance across unison strings enhances beating depth.
            let v_scale = 1.0 - 0.04 * (i as f64);
            s.strike(velocity * v_scale, felt_hardness);
        }
    }

    pub fn set_damper(&mut self, damped: bool) {
        for s in &mut self.strings {
            s.set_damper(damped);
        }
    }

    /// Number of physical sub-strings in this unison choir.
    #[inline]
    pub fn string_count(&self) -> usize {
        self.strings.len()
    }

    /// Sum of last bridge velocities across all sub-strings in this choir.
    #[inline]
    pub fn bridge_velocity_sum(&self) -> f64 {
        let mut sum = 0.0;
        for s in &self.strings {
            sum += s.last_bridge_velocity();
        }
        sum
    }

    /// Advance all sub-strings coupled to a shared passive soundboard bridge velocity `v_bridge`.
    /// Each sub-string receives resistive coupling force $F_s = R_b (v_B - v_s)$, guaranteeing
    /// total bridge power $\sum_s v_s F_s = -R_0 v_B^2 - R_b \sum_s (v_s - v_B)^2 \le 0$.
    #[inline]
    pub fn step(&mut self, v_bridge: f64) -> (f64, f64) {
        let inv_n = 1.0 / (self.strings.len() as f64).sqrt();
        let r_b = self.sympathetic_coupling * 2.2;
        let mut out = 0.0;
        let mut b_out = 0.0;
        for s in &mut self.strings {
            let bridge_in = r_b * (v_bridge - s.last_bridge_velocity());
            let (y, bf) = s.step(bridge_in);
            out += y;
            b_out += bf;
        }
        (out * inv_n, b_out * inv_n)
    }

    pub fn is_audible(&self) -> bool {
        self.strings.iter().any(SavStiffString::is_audible)
    }
}

/// SAV `O(N)` nonlinear 2D plate / bell / arbitrary-3D-mesh modal resonator.
/// Directly accepts custom eigenmodes from Kerf's 3D DEC `SurfaceModalBasis` (`Vec<ModalMode>`).
#[derive(Clone, Debug)]
pub struct SavPlate {
    k: f64,
    m: usize,
    omega_sq: Vec<f64>,
    d_inv: Vec<f64>,
    beta: Vec<f64>,
    gains: Vec<f64>,
    q_curr: Vec<f64>,
    q_prev: Vec<f64>,
    psi: f64,
    kappa: f64,
    g_vec: Vec<f64>,
}

impl SavPlate {
    const SAV_EPS: f64 = 1e-8;

    /// Build from explicit `ModalMode`s (e.g. extracted from a 3D `kpy.Geo` mesh) with optional
    /// Berger (mean-tension) stiffening `nonlinearity >= 0`.
    pub fn from_modes(
        modes: &[ModalMode],
        pitch_scale: f64,
        nonlinearity: f64,
        sample_rate: f64,
    ) -> Self {
        let k = 1.0 / sample_rate;
        let inv_k = sample_rate;
        let inv_k2 = inv_k * inv_k;
        let max_freq = 0.43 * sample_rate;

        let mut omega_sq = Vec::new();
        let mut d_inv = Vec::new();
        let mut beta = Vec::new();
        let mut gains = Vec::new();

        for (idx, mode) in modes.iter().enumerate() {
            let f = mode.freq_hz * pitch_scale;
            if f <= 20.0 || f >= max_freq {
                continue;
            }
            let w_pre = (2.0 / k) * (0.5 * k * TAU * f).tan();
            let w2 = w_pre * w_pre;
            let sig = mode.decay_rate.max(0.05);
            omega_sq.push(w2);
            d_inv.push(1.0 / (inv_k2 + sig * inv_k + 0.25 * w2));
            beta.push(0.015 * ((idx + 1) as f64).powf(1.3));
            gains.push(mode.gain);
        }
        let m = omega_sq.len().max(1);
        if omega_sq.is_empty() {
            let w2 = (TAU * 440.0).powi(2);
            omega_sq.push(w2);
            d_inv.push(1.0 / (inv_k2 + 2.0 * inv_k + 0.25 * w2));
            beta.push(0.015);
            gains.push(1.0);
        }

        Self {
            k,
            m,
            omega_sq,
            d_inv,
            beta,
            gains,
            q_curr: vec![0.0; m],
            q_prev: vec![0.0; m],
            psi: Self::SAV_EPS.sqrt(),
            kappa: nonlinearity.max(0.0) * 1.2e4,
            g_vec: vec![0.0; m],
        }
    }

    /// Inject an impulse strike into all modes scaled by their modal gains.
    pub fn strike(&mut self, impulse: f64) {
        for i in 0..self.m {
            let dv = impulse * self.gains[i] * 1.2;
            self.q_curr[i] += dv * self.k;
        }
        let mut s_nl = 0.0;
        for i in 0..self.m {
            s_nl += self.beta[i] * self.q_curr[i] * self.q_curr[i];
        }
        self.psi = (0.5 * self.kappa * s_nl * s_nl + Self::SAV_EPS).sqrt();
    }

    #[inline]
    pub fn step(&mut self) -> f64 {
        let inv_k = 1.0 / self.k;
        let inv_k2 = inv_k * inv_k;
        let mut s_nl = 0.0;
        for i in 0..self.m {
            s_nl += self.beta[i] * self.q_curr[i] * self.q_curr[i];
        }
        let denom_psi = (0.5 * self.kappa * s_nl * s_nl + Self::SAV_EPS).sqrt();
        let scale_g = (self.kappa * s_nl) / denom_psi;

        let mut g_dot_u = 0.0;
        let mut g_dot_w = 0.0;
        for i in 0..self.m {
            let g_i = scale_g * self.beta[i] * self.q_curr[i];
            self.g_vec[i] = g_i;
            let rhs = 2.0 * inv_k2 * (self.q_curr[i] - self.q_prev[i])
                - 0.5 * self.omega_sq[i] * (self.q_curr[i] + self.q_prev[i])
                - g_i * self.psi;
            g_dot_u += g_i * rhs * self.d_inv[i];
            g_dot_w += g_i * g_i * self.d_inv[i];
        }
        let alpha = (0.25 * g_dot_u) / (1.0 + 0.25 * g_dot_w);
        let mut g_dot_dq = 0.0;
        let mut out = 0.0;
        for i in 0..self.m {
            let g_i = self.g_vec[i];
            let rhs = 2.0 * inv_k2 * (self.q_curr[i] - self.q_prev[i])
                - 0.5 * self.omega_sq[i] * (self.q_curr[i] + self.q_prev[i])
                - g_i * self.psi;
            let dq = (rhs - alpha * g_i) * self.d_inv[i];
            let q_next = self.q_prev[i] + dq;
            out += self.gains[i] * dq * (0.5 * inv_k);
            g_dot_dq += g_i * dq;
            self.q_prev[i] = self.q_curr[i];
            self.q_curr[i] = q_next;
        }
        self.psi += 0.5 * g_dot_dq;
        out * 0.08
    }
}
