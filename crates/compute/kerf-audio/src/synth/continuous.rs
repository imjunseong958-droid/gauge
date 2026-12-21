//! Continuous-excitation physical acoustic instruments driven by smooth gesture trajectories
//! (`breath(t)`, `bow_vel(t)`, `bow_force(t)`, `vibrato(t)`, `embouchure(t)`):
//!
//! - [`ReedBoreVoice`]: Single-reed / warm brass acoustic bore combining a fractional-delay
//!   waveguide air column, frequency-dependent bell reflection filter, nonlinear Bernoulli
//!   reed-pressure valve (McIntyre–Schumacher–Woodhouse / Darabundit & Scavone 2025 PHS),
//!   breath turbulence noise, and warm bell radiation formant filtering.
//! - [`BowedStringVoice`]: Dual-waveguide stiff string driven by an elasto-plastic Friedlander
//!   rosin stick-slip bow friction junction + carved wooden violin/cello body resonance bank
//!   (`BodyProfile::BowedWoodBody`).

use super::circuit::read_cubic;
use super::dsp::{DcBlocker, OnePoleTpt, OuDrift, PinkNoise, Rng};
use super::modal::{BodyProfile, BodyResonator};

/// Configuration for [`ReedBoreVoice`] (woodwind / mellow horn).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReedBoreConfig {
    /// `0.0` = cylindrical clarinet-like odd-harmonic bore, `1.0` = conical sax/brass all-harmonic bore.
    pub conicity: f64,
    /// Reed stiffness / embouchure tightness in `[0.2, 1.0]`.
    pub reed_stiffness: f64,
    /// Breath air-turbulence noise blend in `[0.0, 0.35]`.
    pub breath_noise: f64,
    /// Bell reflection low-pass cutoff (Hz, controls warmth vs brassy bite).
    pub bell_brightness_hz: f64,
    /// Natural breath micro-jitter amplitude (OU SDE).
    pub breath_drift: f64,
}

impl Default for ReedBoreConfig {
    fn default() -> Self {
        Self::warm_sax_horn()
    }
}

impl ReedBoreConfig {
    /// Expressive warm conical woodwind / mellow flugelhorn-like reed bore.
    pub fn warm_sax_horn() -> Self {
        Self {
            conicity: 0.72,
            reed_stiffness: 0.56,
            breath_noise: 0.055,
            bell_brightness_hz: 2_600.0,
            breath_drift: 0.035,
        }
    }

    /// Woody hollow cylindrical clarinet bore (dominant odd harmonics).
    pub fn clarinet() -> Self {
        Self {
            conicity: 0.12,
            reed_stiffness: 0.62,
            breath_noise: 0.045,
            bell_brightness_hz: 2_100.0,
            breath_drift: 0.03,
        }
    }
}

/// Exact phase delay (in samples) of a 1-pole TPT low-pass filter of cutoff `fc` at frequency `f0`.
#[inline]
fn tpt_lp_phase_delay(f0: f64, fc: f64, sr: f64) -> f64 {
    let g = (std::f64::consts::PI * fc.clamp(20.0, 0.45 * sr) / sr).tan();
    let wd = std::f64::consts::TAU * f0 / sr;
    let (s, c) = wd.sin_cos();
    // H(e^jw) = g/(1+g) * (1 + e^-jw) / (1 - a * e^-jw), where a = (1-g)/(1+g).
    let a = (1.0 - g) / (1.0 + g);
    let num_re = 1.0 + c;
    let num_im = -s;
    let den_re = 1.0 - a * c;
    let den_im = a * s;
    let re = num_re * den_re + num_im * den_im;
    let im = num_im * den_re - num_re * den_im;
    (-im.atan2(re) / wd.max(1e-9)).clamp(0.0, 40.0)
}

/// Exact phase advance (in samples) of a 1-pole DC blocker `H(z) = (1 - z^-1)/(1 - r z^-1)` at `f0`.
#[inline]
fn dc_block_phase_lead(f0: f64, r: f64, sr: f64) -> f64 {
    let wd = std::f64::consts::TAU * f0 / sr;
    let (s, c) = wd.sin_cos();
    let num_re = 1.0 - c;
    let num_im = s;
    let den_re = 1.0 - r * c;
    let den_im = r * s;
    let re = num_re * den_re + num_im * den_im;
    let im = num_im * den_re - num_re * den_im;
    (im.atan2(re) / wd.max(1e-9)).clamp(0.0, 40.0)
}

/// Exact passive ZDF root solve of the Bernoulli single-reed volume-velocity law:
/// $x + \zeta \max(0, 1 - x) \operatorname{sign}(x)\sqrt{|x|} = q$,
/// where $x = p_m - p_b$ is the pressure drop across the reed (`x >= 1` beats the reed shut).
/// Because $x \cdot U(x) \ge 0$ everywhere, the reed-mouthpiece junction is strictly passive.
#[inline]
fn solve_bernoulli_reed(q: f64, zeta: f64) -> f64 {
    if q >= 1.0 {
        return q;
    }
    let mut x = (q / (1.0 + zeta)).clamp(-2.0, 0.99);
    for _ in 0..6 {
        let ax = x.abs() + 1e-9;
        let sq = ax.sqrt();
        let op = (1.0 - x).max(0.0);
        let sgn = if x >= 0.0 { 1.0 } else { -1.0 };
        let u = zeta * op * sgn * sq;
        let f = x + u - q;
        let du = if x < 1.0 {
            zeta * (-sgn * sq + 0.5 * op / sq)
        } else {
            0.0
        };
        let mut df = 1.0 + du;
        if df.abs() < 0.15 {
            df = if df >= 0.0 { 0.15 } else { -0.15 };
        }
        x = (x - 0.8 * f / df).clamp(-2.5, 1.0);
    }
    x
}

/// Continuous-breath single-reed / conical-bore physical woodwind voice.
#[derive(Clone, Debug)]
pub struct ReedBoreVoice {
    sample_rate: f64,
    cfg: ReedBoreConfig,
    bore: Vec<f64>,
    mask: usize,
    write_idx: usize,
    refl_lp: OnePoleTpt,
    bore_dc_x1: f64,
    bore_dc_y1: f64,
    rad_hp: OnePoleTpt,
    rad_hp_g: f64,
    bell_lp1: OnePoleTpt,
    bell_lp2: OnePoleTpt,
    body_formant: OnePoleTpt,
    body_g: f64,
    dc: DcBlocker,
    rng: Rng,
    pink: PinkNoise,
    drift: OuDrift,
    breath_smooth: f64,
    freq_smooth: f64,
}

impl ReedBoreVoice {
    pub fn new(initial_freq_hz: f64, cfg: ReedBoreConfig, sample_rate: f64, seed: u64) -> Self {
        let cap = 4096usize;
        Self {
            sample_rate,
            cfg,
            bore: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            refl_lp: OnePoleTpt::default(),
            bore_dc_x1: 0.0,
            bore_dc_y1: 0.0,
            rad_hp: OnePoleTpt::default(),
            rad_hp_g: OnePoleTpt::lp_coeff(180.0, sample_rate),
            bell_lp1: OnePoleTpt::default(),
            bell_lp2: OnePoleTpt::default(),
            body_formant: OnePoleTpt::default(),
            body_g: OnePoleTpt::lp_coeff(640.0, sample_rate),
            dc: DcBlocker::new(sample_rate),
            rng: Rng::new(seed ^ 0xBEEF_4111),
            pink: PinkNoise::default(),
            drift: OuDrift::new(
                3.2,
                cfg.breath_drift.max(0.002),
                1.0 / sample_rate,
                seed ^ 0xBEEF_4222,
            ),
            breath_smooth: 0.0,
            freq_smooth: initial_freq_hz.clamp(45.0, 2000.0),
        }
    }

    /// Step one sample driven by continuous `freq_hz`, `breath_pressure` in `[0, 1]`, and
    /// `brightness` in `[0, 1]`.
    #[inline]
    pub fn step(&mut self, freq_hz: f64, breath_pressure: f64, brightness: f64) -> f64 {
        let sr = self.sample_rate;
        let inv_sr = 1.0 / sr;
        let a_p = 1.0 - (-inv_sr / 0.004).exp();
        let a_b = 1.0 - (-inv_sr / 0.022).exp();
        self.freq_smooth += (freq_hz.clamp(55.0, 1600.0) - self.freq_smooth) * a_p;
        self.breath_smooth += (breath_pressure.clamp(0.0, 1.0) - self.breath_smooth) * a_b;

        let f0 = self.freq_smooth;
        let br = brightness.clamp(0.0, 1.0);
        let drift = self.drift.step();
        let active = (self.breath_smooth / 0.12).clamp(0.0, 1.0);
        let conical = self.cfg.conicity >= 0.45;

        // Warm bell reflection LP scaled to pitch so harmonic balance stays velvety across registers.
        let refl_fc =
            ((4.8 + 2.8 * br) * f0).clamp(1_100.0, self.cfg.bell_brightness_hz.min(4_600.0));
        let lp_delay = tpt_lp_phase_delay(f0, refl_fc, sr);

        let p_minus = if conical {
            let dc_r = (-std::f64::consts::TAU * (0.10 * f0) / sr).exp();
            let dc_lead = dc_block_phase_lead(f0, dc_r, sr);
            let d = (sr / f0 - lp_delay + dc_lead - 1.35).clamp(4.0, (self.mask - 8) as f64);
            let raw = read_cubic(&self.bore, self.mask, self.write_idx, d);
            let lp_y = self.refl_lp.process_lp(raw, refl_fc, sr);
            let hp = lp_y - self.bore_dc_x1 + dc_r * self.bore_dc_y1;
            self.bore_dc_x1 = lp_y;
            self.bore_dc_y1 = hp;
            hp * (0.87 + 0.05 * active)
        } else {
            let d = (0.5 * sr / f0 - lp_delay - 0.65).clamp(4.0, (self.mask - 8) as f64);
            let raw = read_cubic(&self.bore, self.mask, self.write_idx, d);
            let lp_y = self.refl_lp.process_lp(raw, refl_fc, sr);
            -lp_y * (0.90 + 0.05 * active)
        };

        // Smooth Bernoulli reed operating point (velvety brass/woodwind limit cycle, zero buzz).
        let pm = if conical {
            active * (0.64 + 0.20 * self.breath_smooth) * (1.0 + drift)
        } else {
            active * (0.38 + 0.34 * self.breath_smooth) * (1.0 + drift)
        };
        let zeta = (0.42 + 0.20 * (1.0 - self.cfg.reed_stiffness.clamp(0.1, 0.95)) + 0.08 * br)
            .clamp(0.34, 0.72);
        let noise = self.pink.next(&mut self.rng) * (self.cfg.breath_noise * 0.35) * pm;

        let q = pm - 2.0 * p_minus + noise;
        let x = solve_bernoulli_reed(q, zeta);
        let p_plus = (pm - p_minus - x).clamp(-1.35, 1.35);

        self.bore[self.write_idx] = p_plus;
        self.write_idx = (self.write_idx + 1) & self.mask;

        // 2-pole dynamic bell radiation LP: opens smoothly with breath swell (pp dark -> mf golden).
        let radiated = self.rad_hp.process_hp_g(p_plus + p_minus, self.rad_hp_g);
        let bell_fc = (480.0 + (750.0 + 1_150.0 * br) * self.breath_smooth).clamp(450.0, 2_400.0);
        let bell_g = OnePoleTpt::lp_coeff(bell_fc, sr);
        let lp1 = self.bell_lp1.process_lp_g(radiated, bell_g);
        let lp2 = self.bell_lp2.process_lp_g(lp1, bell_g);
        let body = self.body_formant.process_lp_g(lp2, self.body_g) * 0.45 + lp2 * 0.78;
        self.dc.process(body) * (0.24 + 0.46 * self.breath_smooth) * active
    }
}

/// Configuration for [`BowedStringVoice`] (cello / violin / expressive bowed chamber string).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BowedStringConfig {
    /// Normalized bow contact point $x_b \in [0.06, 0.28]$ (`0.08` sul ponticello bright,
    /// `0.14` normal, `0.24` sul tasto warm).
    pub bow_pos: f64,
    /// Bridge reflection low-pass cutoff (Hz).
    pub string_damping_hz: f64,
    /// Rosin stick-slip grip stiffness in `[0.3, 1.0]`.
    pub rosin_grip: f64,
    /// Rosin micro-grain noise level in `[0.0, 0.25]`.
    pub rosin_noise: f64,
}

impl Default for BowedStringConfig {
    fn default() -> Self {
        Self::cello_violin()
    }
}

impl BowedStringConfig {
    pub fn cello_violin() -> Self {
        Self {
            bow_pos: 0.14,
            string_damping_hz: 4_400.0,
            rosin_grip: 0.72,
            rosin_noise: 0.025,
        }
    }
}

/// Dual-waveguide bowed string with 4th-power hyperbolic stick-slip rosin bow friction
/// (Smith / Friedlander) and carved wooden [`BodyResonator`] (`BodyProfile::BowedWoodBody`).
#[derive(Clone, Debug)]
pub struct BowedStringVoice {
    sample_rate: f64,
    cfg: BowedStringConfig,
    nut_line: Vec<f64>,
    bridge_line: Vec<f64>,
    mask: usize,
    write_idx: usize,
    bridge_lp: OnePoleTpt,
    nut_lp: OnePoleTpt,
    body: BodyResonator,
    dc: DcBlocker,
    rng: Rng,
    pink: PinkNoise,
    bow_drift: OuDrift,
    freq_smooth: f64,
    vel_smooth: f64,
    force_smooth: f64,
}

impl BowedStringVoice {
    pub fn new(initial_freq_hz: f64, cfg: BowedStringConfig, sample_rate: f64, seed: u64) -> Self {
        let cap = 4096usize;
        Self {
            sample_rate,
            cfg,
            nut_line: vec![0.0; cap],
            bridge_line: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            bridge_lp: OnePoleTpt::default(),
            nut_lp: OnePoleTpt::default(),
            body: BodyResonator::from_profile(BodyProfile::BowedWoodBody, sample_rate),
            dc: DcBlocker::new(sample_rate),
            rng: Rng::new(seed ^ 0xB04_7711),
            pink: PinkNoise::default(),
            bow_drift: OuDrift::new(2.8, 0.022, 1.0 / sample_rate, seed ^ 0xB04_7722),
            freq_smooth: initial_freq_hz.clamp(55.0, 2400.0),
            vel_smooth: 0.0,
            force_smooth: 0.0,
        }
    }

    /// Step one sample driven by continuous `freq_hz`, `bow_velocity` in `[0, 1]`, and
    /// `bow_force` in `[0, 1]`.
    #[inline]
    pub fn step(&mut self, freq_hz: f64, bow_velocity: f64, bow_force: f64) -> f64 {
        let sr = self.sample_rate;
        let inv_sr = 1.0 / sr;
        let a_p = 1.0 - (-inv_sr / 0.008).exp();
        let a_g = 1.0 - (-inv_sr / 0.032).exp();
        self.freq_smooth += (freq_hz.clamp(55.0, 1800.0) - self.freq_smooth) * a_p;
        self.vel_smooth += (bow_velocity.clamp(0.0, 1.0) - self.vel_smooth) * a_g;
        self.force_smooth += (bow_force.clamp(0.0, 1.0) - self.force_smooth) * a_g;

        let f0 = self.freq_smooth;
        let fc_bridge =
            (20.0 * f0).clamp(2_800.0, self.cfg.string_damping_hz.clamp(4_200.0, 8_500.0));
        let fc_nut = (fc_bridge * 1.4).min(11_000.0);
        let lp_delay = tpt_lp_phase_delay(f0, fc_bridge, sr) + tpt_lp_phase_delay(f0, fc_nut, sr);

        let total_delay = (sr / f0 - lp_delay - 2.0).clamp(8.0, (self.mask - 12) as f64);
        let beta = self.cfg.bow_pos.clamp(0.06, 0.28);
        let d_bridge = (total_delay * beta).max(2.0);
        let d_nut = (total_delay * (1.0 - beta)).max(2.0);

        let v_from_nut = -self.nut_lp.process_lp(
            read_cubic(&self.nut_line, self.mask, self.write_idx, d_nut),
            fc_nut,
            sr,
        ) * 0.996;
        let bridge_raw = read_cubic(&self.bridge_line, self.mask, self.write_idx, d_bridge);
        let v_from_bridge = -self.bridge_lp.process_lp(bridge_raw, fc_bridge, sr) * 0.994;

        let v_free = v_from_nut + v_from_bridge;
        let drift = 1.0 + self.bow_drift.step();
        let v_bow = (0.30 * self.vel_smooth * drift).clamp(0.0, 0.55);
        let f_norm = (self.force_smooth * (0.55 + 0.55 * self.cfg.rosin_grip)).clamp(0.0, 1.0);
        let rosin = self.pink.next(&mut self.rng) * self.cfg.rosin_noise * self.vel_smooth;

        let slope = 5.0 - 3.6 * f_norm;
        let v_rel = v_bow - v_free + rosin;
        let x = (v_rel * slope).abs() + 0.75;
        let refl = (1.0 / (x * x * x * x)).clamp(0.01, 0.98);
        let dv = if self.vel_smooth > 1e-3 && self.force_smooth > 1e-3 {
            v_rel * refl
        } else {
            0.0
        };

        let to_bridge = (v_from_nut + dv).clamp(-1.8, 1.8);
        let to_nut = (v_from_bridge + dv).clamp(-1.8, 1.8);

        self.bridge_line[self.write_idx] = to_bridge;
        self.nut_line[self.write_idx] = to_nut;
        self.write_idx = (self.write_idx + 1) & self.mask;

        let bridge_sig = self.dc.process(bridge_raw);
        self.body.process(bridge_sig) * 0.85
    }
}
