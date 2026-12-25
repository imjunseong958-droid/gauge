//! Single canonical Port-Hamiltonian Passive Orthogonal Feedback Delay Network
//! ([`PassiveOrthogonalFdn`]) & Weyl/GOE Random Matrix Theory diffuse shimmer tail
//! ([`RmtDiffuseTail`]), consolidating all previously duplicated FDN implementations
//! (`PassiveHadamardFdn`, `HallFdnReverb`, and `RmtDiffuseTail`) onto one strictly orthogonal
//! Householder scattering core $H = I - \frac{2}{N} \mathbf{1}\mathbf{1}^\top$ ($H^\top H = I$,
//! $\|H \operatorname{diag}(g)\|_2 = \max_k |g_k| < 1$).

use std::f64::consts::{PI, TAU};

use gauge_geom::acoustics::LateReverbEstimate;
use serde::{Deserialize, Serialize};

use super::dsp::{read_cubic, OnePoleTpt, Rng};
use super::AUDIO_RATE;

/// Canonical 8-channel Householder orthogonal scattering core:
/// $y = (I - \frac{1}{4}\mathbf{1}\mathbf{1}^\top) x$ ($H^\top H = I$, zero energy creation).
#[inline]
pub fn householder8(x: [f64; 8]) -> [f64; 8] {
    let mean2 = 0.25 * (x[0] + x[1] + x[2] + x[3] + x[4] + x[5] + x[6] + x[7]);
    [
        x[0] - mean2,
        x[1] - mean2,
        x[2] - mean2,
        x[3] - mean2,
        x[4] - mean2,
        x[5] - mean2,
        x[6] - mean2,
        x[7] - mean2,
    ]
}

/// Unified strictly passive 8-channel Householder orthogonal Feedback Delay Network serving:
/// 1. 3-Band Hybrid Room Acoustics late reverberation (`for_room_reverb` / `configure_late_reverb`),
/// 2. Modulated stereo concert-hall reverb (`for_hall_reverb` / `process_stereo`), and
/// 3. Underlying orthogonal delay core for [`RmtDiffuseTail`].
#[derive(Clone, Debug)]
pub struct PassiveOrthogonalFdn {
    delays: [Vec<f64>; 8],
    masks: [usize; 8],
    write_idx: [usize; 8],
    base_len: [f64; 8],
    damp_state: [f64; 8],
    damp_coeff: f64,
    gains: [f64; 8],
    active: bool,
    // Optional stereo modulation & pre-delay (for concert-hall DAW mode):
    lfo_s: [f64; 8],
    lfo_c: [f64; 8],
    lfo_ds: [f64; 8],
    lfo_dc: [f64; 8],
    mod_depth: f64,
    pre_buf: [Vec<f64>; 2],
    pre_mask: usize,
    pre_idx: usize,
    pre_delay_smp: f64,
    hp_l: OnePoleTpt,
    hp_r: OnePoleTpt,
    hp_g: f64,
    mix: f64,
    dry: f64,
}

impl PassiveOrthogonalFdn {
    /// Primary mutually-prime 48 kHz delay lengths for room reverb.
    pub const ROOM_PRIMES_48K: [usize; 8] = [1427, 1699, 1993, 2297, 2659, 3023, 3413, 3821];
    /// Secondary coprime 48 kHz delay lengths for a coupled-room second decay slope.
    pub const COUPLED_TAIL_PRIMES_48K: [usize; 8] =
        [1543, 1811, 2111, 2417, 2749, 3163, 3541, 3947];

    /// Construct a room-acoustics passive 8-channel Householder FDN configured later by
    /// [`Self::configure_late_reverb`].
    pub fn for_room_reverb(sample_rate: u32, primes: [usize; 8]) -> Self {
        let sr = f64::from(sample_rate.max(8_000));
        let scale = sr / f64::from(AUDIO_RATE);
        let mut delays: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        let mut masks = [0usize; 8];
        let mut base_len = [0.0f64; 8];
        for i in 0..8 {
            let len = ((primes[i] as f64 * scale).round()).max(64.0);
            let cap = ((len as usize) + 8).next_power_of_two();
            delays[i] = vec![0.0; cap];
            masks[i] = cap - 1;
            base_len[i] = len;
        }
        Self {
            delays,
            masks,
            write_idx: [0; 8],
            base_len,
            damp_state: [0.0; 8],
            damp_coeff: 0.25,
            gains: [0.0; 8],
            active: false,
            lfo_s: [0.0; 8],
            lfo_c: [1.0; 8],
            lfo_ds: [0.0; 8],
            lfo_dc: [1.0; 8],
            mod_depth: 0.0,
            pre_buf: [vec![0.0; 16], vec![0.0; 16]],
            pre_mask: 15,
            pre_idx: 0,
            pre_delay_smp: 1.0,
            hp_l: OnePoleTpt::default(),
            hp_r: OnePoleTpt::default(),
            hp_g: OnePoleTpt::lp_coeff(80.0, sr),
            mix: 1.0,
            dry: 0.0,
        }
    }

    /// Construct a modulated stereo concert-hall passive 8-channel Householder FDN.
    pub fn for_hall_reverb(
        sample_rate: f64,
        rt60_sec: f64,
        damping: f64,
        pre_delay_ms: f64,
        mod_depth: f64,
        mix: f64,
    ) -> Self {
        const PHASES: [f64; 8] = [0.0, 0.13, 0.27, 0.41, 0.56, 0.69, 0.81, 0.93];
        const RATES: [f64; 8] = [0.21, 0.27, 0.31, 0.37, 0.43, 0.29, 0.34, 0.41];
        let sr = sample_rate.max(8_000.0);
        let scale = sr / f64::from(AUDIO_RATE);
        let rt60 = rt60_sec.clamp(0.25, 12.0);

        let mut delays: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        let mut masks = [0usize; 8];
        let mut base_len = [0.0f64; 8];
        let mut gains = [0.0f64; 8];
        let mut lfo_s = [0.0f64; 8];
        let mut lfo_c = [0.0f64; 8];
        let mut lfo_ds = [0.0f64; 8];
        let mut lfo_dc = [0.0f64; 8];
        for i in 0..8 {
            let len = (Self::ROOM_PRIMES_48K[i] as f64 * scale).max(64.0);
            let cap = ((len as usize) + 64).next_power_of_two();
            delays[i] = vec![0.0; cap];
            masks[i] = cap - 1;
            base_len[i] = len;
            gains[i] = 10.0_f64.powf(-3.0 * (len / sr) / rt60).min(0.995);
            let (s0, c0) = (TAU * PHASES[i]).sin_cos();
            let (ds, dc) = (TAU * RATES[i] / sr).sin_cos();
            lfo_s[i] = s0;
            lfo_c[i] = c0;
            lfo_ds[i] = ds;
            lfo_dc[i] = dc;
        }
        let damp_hz = 12_000.0 * (1.0 - 0.82 * damping.clamp(0.0, 1.0)).max(0.12);
        let damp_coeff = (-TAU * damp_hz / sr).exp();
        let pre_cap = ((pre_delay_ms * 0.001 * sr) as usize + 128)
            .next_power_of_two()
            .max(256);
        let m = mix.clamp(0.0, 1.0);
        Self {
            delays,
            masks,
            write_idx: [0; 8],
            base_len,
            damp_state: [0.0; 8],
            damp_coeff,
            gains,
            active: true,
            lfo_s,
            lfo_c,
            lfo_ds,
            lfo_dc,
            mod_depth: mod_depth.clamp(0.0, 1.0) * 6.5 * scale,
            pre_buf: [vec![0.0; pre_cap], vec![0.0; pre_cap]],
            pre_mask: pre_cap - 1,
            pre_idx: 0,
            pre_delay_smp: (pre_delay_ms * 0.001 * sr).clamp(1.0, (pre_cap - 8) as f64),
            hp_l: OnePoleTpt::default(),
            hp_r: OnePoleTpt::default(),
            hp_g: OnePoleTpt::lp_coeff(110.0, sr),
            mix: m,
            dry: (1.0 - 0.25 * m).max(0.0),
        }
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    pub fn deactivate(&mut self) {
        self.active = false;
    }

    /// Update Sabine/Eyring loop gains and high-frequency damping pole from [`LateReverbEstimate`].
    pub fn configure_late_reverb(&mut self, reverb: &LateReverbEstimate, sample_rate: f64) {
        let rt_mid = reverb.rt60_bands[1].max(reverb.rt60_sec);
        if !(rt_mid.is_finite() && rt_mid > 0.03 && reverb.wet_gain > 1e-4) {
            self.active = false;
            self.gains = [0.0; 8];
            return;
        }
        self.active = true;
        let sr = sample_rate.max(8_000.0);
        for k in 0..8 {
            self.gains[k] = 10f64
                .powf(-3.0 * self.base_len[k] / (sr * rt_mid))
                .clamp(0.0, 0.9985);
        }
        let rt_lo = reverb.rt60_bands[0].max(rt_mid).max(0.05);
        let rt_hi = reverb.rt60_bands[2].clamp(0.02, rt_lo);
        let ratio = (rt_hi / rt_lo).clamp(0.05, 1.0);
        self.damp_coeff = (0.75 * (1.0 - ratio)).clamp(0.05, 0.80);
    }

    /// Step one mono room-reverb excitation sample -> decorrelated stereo `[left, right]`.
    #[inline]
    pub fn tick_mono(&mut self, input: f64) -> [f64; 2] {
        if !self.active {
            return [0.0, 0.0];
        }
        let a = self.damp_coeff;
        let b = 1.0 - a;
        let mut d = [0.0f64; 8];
        for k in 0..8 {
            let idx = self.write_idx[k].wrapping_sub(self.base_len[k] as usize) & self.masks[k];
            let raw = self.delays[k][idx];
            let lp = b * raw + a * self.damp_state[k];
            self.damp_state[k] = if lp.abs() < 1e-24 { 0.0 } else { lp };
            d[k] = self.damp_state[k] * self.gains[k];
        }
        let fb = householder8(d);
        let inj_scale = 0.353_553_390_593_273_8 * input; // 1 / sqrt(8) unitary injection
        for k in 0..8 {
            let sign = if (k & 1) == 0 { 1.0 } else { -1.0 };
            let w = fb[k] + sign * inj_scale;
            self.delays[k][self.write_idx[k]] = if w.abs() < 1e-24 { 0.0 } else { w };
            self.write_idx[k] = (self.write_idx[k] + 1) & self.masks[k];
        }
        let out_l =
            0.353_553_390_593_273_8 * (d[0] + d[1] + d[2] - d[3] + d[4] - d[5] + d[6] - d[7]);
        let out_r =
            0.353_553_390_593_273_8 * (d[0] - d[1] + d[2] + d[3] - d[4] + d[5] + d[6] - d[7]);
        [out_l, out_r]
    }

    /// Step one stereo concert-hall reverb frame `(left, right)`.
    #[inline]
    pub fn process_stereo(&mut self, l: f64, r: f64) -> (f64, f64) {
        self.pre_buf[0][self.pre_idx] = l;
        self.pre_buf[1][self.pre_idx] = r;
        let in_l = read_cubic(
            &self.pre_buf[0],
            self.pre_mask,
            self.pre_idx,
            self.pre_delay_smp,
        );
        let in_r = read_cubic(
            &self.pre_buf[1],
            self.pre_mask,
            self.pre_idx,
            self.pre_delay_smp,
        );
        self.pre_idx = (self.pre_idx + 1) & self.pre_mask;

        let mut t = [0.0f64; 8];
        let a = self.damp_coeff;
        let b = 1.0 - a;
        for i in 0..8 {
            let ns = self.lfo_s[i] * self.lfo_dc[i] + self.lfo_c[i] * self.lfo_ds[i];
            let nc = self.lfo_c[i] * self.lfo_dc[i] - self.lfo_s[i] * self.lfo_ds[i];
            self.lfo_s[i] = ns;
            self.lfo_c[i] = nc;
            let d = self.base_len[i] + self.mod_depth * ns;
            let raw = read_cubic(&self.delays[i], self.masks[i], self.write_idx[i], d);
            self.damp_state[i] = b * raw + a * self.damp_state[i];
            t[i] = self.damp_state[i] * self.gains[i];
        }
        let fb = householder8(t);
        let (inj_l, inj_r) = (in_l * 0.35, in_r * 0.35);
        for i in 0..8 {
            let inj = if (i & 1) == 0 { inj_l } else { inj_r };
            let sign = if (i & 2) == 0 { 1.0 } else { -1.0 };
            self.delays[i][self.write_idx[i]] = fb[i] + inj * sign;
            self.write_idx[i] = (self.write_idx[i] + 1) & self.masks[i];
        }
        let raw_l = 0.32 * (t[0] - t[2] + t[4] - t[6]) + 0.16 * (t[1] + t[5]);
        let raw_r = 0.32 * (t[1] - t[3] + t[5] - t[7]) + 0.16 * (t[2] + t[6]);
        let wet_l = self.hp_l.process_hp_g(raw_l, self.hp_g);
        let wet_r = self.hp_r.process_hp_g(raw_r, self.hp_g);
        (
            l * self.dry + wet_l * self.mix,
            r * self.dry + wet_r * self.mix,
        )
    }

    /// Stored discrete energy $\frac{1}{2}\sum_{k,n} d_k[n]^2$ (for strict passivity audits).
    pub fn energy(&self) -> f64 {
        self.delays
            .iter()
            .flat_map(|v| v.iter())
            .map(|&x| 0.5 * x * x)
            .sum()
    }

    pub fn reset(&mut self) {
        for line in &mut self.delays {
            line.fill(0.0);
        }
        self.write_idx = [0; 8];
        self.damp_state = [0.0; 8];
        self.pre_buf[0].fill(0.0);
        self.pre_buf[1].fill(0.0);
        self.pre_idx = 0;
        self.hp_l.reset();
        self.hp_r.reset();
    }
}

/// Configuration for the Weyl/GOE Random Matrix Theory high-frequency diffuse shimmer tail.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RmtDiffuseSpec {
    /// Crossover frequency (Hz) where explicit DEC modes hand off to the RMT tail (default 3200 Hz).
    pub crossover_hz: f64,
    /// Upper bright air rolloff (Hz, default 16500 Hz).
    pub upper_hz: f64,
    /// Mean decay rate (1/s) of the diffuse shimmer reservoir (default 3.8).
    pub decay_rate: f64,
    /// Coupling gain from nonlinear Airy-QAV stress flux `||z_dot||` into the wave-chaos reservoir.
    pub qav_coupling: f64,
    /// Direct high-band modal velocity coupling into the diffuse reservoir.
    pub direct_coupling: f64,
    /// Stereo output wet gain.
    pub wet_gain: f64,
    /// Deterministic PRNG seed for GOE level-repulsion delay spacing.
    pub seed: u64,
}

impl Default for RmtDiffuseSpec {
    fn default() -> Self {
        Self {
            crossover_hz: 3_200.0,
            upper_hz: 16_500.0,
            decay_rate: 3.8,
            qav_coupling: 0.45,
            direct_coupling: 0.14,
            wet_gain: 0.55,
            seed: 0x524D_5431,
        }
    }
}

/// Passive 8-channel Weyl/GOE orthogonal scattering high-frequency shimmer reservoir sharing
/// the exact [`householder8`] orthogonal scattering core.
#[derive(Clone, Debug)]
pub struct RmtDiffuseTail {
    spec: RmtDiffuseSpec,
    lines: Vec<Vec<f64>>,
    delays: [usize; 8],
    writes: [usize; 8],
    gains: [f64; 8],
    hp_g: f64,
    lp_g: f64,
    hp_flt: [OnePoleTpt; 8],
    lp_flt: [OnePoleTpt; 8],
    ap_state: [f64; 8],
    ap_coeff: [f64; 8],
    qav_flux_env: f64,
    carrier_re: [f64; 8],
    carrier_im: [f64; 8],
    rot_cos: [f64; 8],
    rot_sin: [f64; 8],
    phasor_step: u32,
    rng: Rng,
}

impl RmtDiffuseTail {
    fn sample_goe_spacing(rng: &mut Rng) -> f64 {
        let u = rng.uniform().clamp(1e-6, 1.0 - 1e-6);
        (-(4.0 / PI) * (1.0 - u).ln()).sqrt()
    }

    pub fn new(spec: RmtDiffuseSpec, sample_rate: f64) -> Self {
        let mut rng = Rng::new(spec.seed);
        let mut delays = [0usize; 8];
        let mut cursor = 131.0;
        for slot in &mut delays {
            let s = Self::sample_goe_spacing(&mut rng);
            cursor += 28.0 + 34.0 * s;
            let mut d = (cursor.round() as usize).max(67);
            if d.is_multiple_of(2) {
                d += 1;
            }
            *slot = d;
        }
        let mut lines = Vec::with_capacity(8);
        let mut gains = [0.0; 8];
        let mut ap_coeff = [0.0; 8];
        let mut rot_cos = [1.0; 8];
        let mut rot_sin = [0.0; 8];

        let f_lo = spec.crossover_hz.clamp(1_500.0, 12_000.0);
        let f_hi = spec.upper_hz.clamp(f_lo + 1_500.0, 0.45 * sample_rate);
        let hp_g = OnePoleTpt::lp_coeff(f_lo, sample_rate);
        let lp_g = OnePoleTpt::lp_coeff(f_hi, sample_rate);

        let mut f_cursor = f_lo;
        let mean_df = (f_hi - f_lo) / 9.0;
        for i in 0..8 {
            let d = delays[i];
            let cap = (d + 8).next_power_of_two().max(128);
            lines.push(vec![0.0; cap]);
            let tau_sec = d as f64 / sample_rate;
            gains[i] = (-spec.decay_rate.max(0.05) * tau_sec).exp().min(0.996);
            ap_coeff[i] = 0.48 + 0.04 * (i as f64);
            let s = Self::sample_goe_spacing(&mut rng);
            f_cursor = (f_cursor + mean_df * (0.45 + 0.55 * s)).min(f_hi);
            let (si, co) = (TAU * f_cursor / sample_rate).sin_cos();
            rot_cos[i] = co;
            rot_sin[i] = si;
        }
        Self {
            spec,
            lines,
            delays,
            writes: [0; 8],
            gains,
            hp_g,
            lp_g,
            hp_flt: [OnePoleTpt::default(); 8],
            lp_flt: [OnePoleTpt::default(); 8],
            ap_state: [0.0; 8],
            ap_coeff,
            qav_flux_env: 0.0,
            carrier_re: [1.0; 8],
            carrier_im: [0.0; 8],
            rot_cos,
            rot_sin,
            phasor_step: 0,
            rng,
        }
    }

    #[inline]
    pub fn step(&mut self, qav_flux: f64, hf_vel: f64) -> (f64, f64) {
        let flux_in = qav_flux.abs().min(50.0);
        let coeff = if flux_in > self.qav_flux_env {
            0.035
        } else {
            0.0012
        };
        self.qav_flux_env += coeff * (flux_in - self.qav_flux_env);

        let mut x = [0.0f64; 8];
        for i in 0..8 {
            let mask = self.lines[i].len() - 1;
            let idx = self.writes[i].wrapping_sub(self.delays[i]) & mask;
            let raw = self.lines[i][idx] * self.gains[i];
            let lp = self.lp_flt[i].process_lp_g(raw, self.lp_g);
            let hp = self.hp_flt[i].process_hp_g(lp, self.hp_g);
            let g_ap = self.ap_coeff[i];
            let ap_out = -g_ap * hp + self.ap_state[i];
            self.ap_state[i] = hp + g_ap * ap_out;
            x[i] = ap_out;
        }

        let scattered = householder8(x);
        let mut out_l = 0.0;
        let mut out_r = 0.0;
        let qav_amp = self.spec.qav_coupling * self.qav_flux_env;
        let dir_amp = self.spec.direct_coupling * hf_vel;

        self.phasor_step = self.phasor_step.wrapping_add(1);
        let renorm = (self.phasor_step & 1023) == 0;

        for i in 0..8 {
            let re = self.carrier_re[i];
            let im = self.carrier_im[i];
            let mut n_re = re * self.rot_cos[i] - im * self.rot_sin[i];
            let mut n_im = re * self.rot_sin[i] + im * self.rot_cos[i];
            if renorm {
                let inv = 1.0 / (n_re * n_re + n_im * n_im).sqrt().max(1e-12);
                n_re *= inv;
                n_im *= inv;
            }
            self.carrier_re[i] = n_re;
            self.carrier_im[i] = n_im;

            let grain = 0.65 * n_im + 0.35 * self.rng.bipolar();
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let inject = qav_amp * grain + sign * dir_amp * (0.5 + 0.5 * grain.abs());

            let next = scattered[i] + inject;
            let mask = self.lines[i].len() - 1;
            let w = (self.writes[i] + 1) & mask;
            self.lines[i][w] = next;
            self.writes[i] = w;

            if i % 2 == 0 {
                out_l += x[i];
                out_r += 0.22 * x[i];
            } else {
                out_l += 0.22 * x[i];
                out_r += x[i];
            }
        }
        let g = self.spec.wet_gain * 0.28;
        (out_l * g, out_r * g)
    }

    pub fn energy(&self) -> f64 {
        self.lines
            .iter()
            .flat_map(|v| v.iter())
            .map(|x| 0.5 * x * x)
            .sum()
    }
}
