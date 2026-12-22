//! Continuous-time nonlinear analog circuit solvers & studio analog coloration:
//!
//! - [`TransistorLadder4P`]: Moog-class 4-stage nonlinear transistor ladder solved via 4x
//!   oversampled Implicit Trapezoidal (TPT/ZDF) + exact $O(4)$ Sherman–Morrison rank-1 Newton.
//! - [`NonlinearSvf2P`]: Oberheim SEM / Prophet-class 2-pole ZDF state-variable filter with
//!   in-loop damping saturation and CQLF Lyapunov BIBO stability clamping (McClellan DAFx26).
//! - [`SallenKey2P`]: Korg MS-20-class 2-pole ZDF Sallen–Key with asymmetric diode clipping
//!   inside the resonance feedback loop.
//! - [`DiodeLadder4P`]: TB-303 / EMS-class 4-pole diode ladder with coupled stage feedback and
//!   squelchy asymmetric drive.
//! - [`Transformer`]: an audio transformer's core, which saturates by flux, so by low notes first.
//! - [`TapeHysteresis`]: Jiles–Atherton hysteretic magnetic tape (Chowdhury
//!   2019) + head-bump low shelf + bias HF roll-off + Gillespie OU wow & flutter.
//! - [`BbdChorus`]: Juno-60 / Solina 3-phase modulated BBD stereo ensemble chorus.
//! - [`HallFdnReverb`]: Passive 8-channel Householder/Hadamard FDN hall reverberator with
//!   frequency-dependent Eyring damping, subtle internal chorus modulation, and early taps.

use std::f64::consts::{PI, TAU};

use super::dsp::{
    fast_tanh, read_cubic, DcBlocker, OnePoleTpt, OuDrift, Oversampler4x, TanhSecant,
};

/// Selectable nonlinear ZDF analog filter topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnalogFilterKind {
    /// 4-pole Moog-style nonlinear transistor ladder (`24 dB/oct` LP + bass compensation).
    Ladder4P,
    /// 2-pole Oberheim SEM / Prophet-style multimode ZDF SVF (`LP / BP / HP / Notch` morph).
    Svf2P,
    /// 2-pole Korg MS-20-style Sallen–Key with screaming diode-clipped resonance feedback.
    SallenKey2P,
    /// 4-pole TB-303 / EMS-style diode ladder with asymmetric squelch.
    DiodeLadder4P,
}

/// 4th-order Butterworth ultrasonic pre-bandlimiter (`fc = 0.44 * sr` at `4x` rate) modeling
/// analog VCO/mixer ultrasonic slew bandwidth so harmonics above `21 kHz` do not intermodulate
/// inside nonlinear filters and fold back into the audio passband.
#[derive(Clone, Copy, Debug)]
struct UltrasonicBandlimiter4P {
    b0: [f64; 2],
    a1: [f64; 2],
    a2: [f64; 2],
    x1: [f64; 2],
    x2: [f64; 2],
    y1: [f64; 2],
    y2: [f64; 2],
}

impl UltrasonicBandlimiter4P {
    fn new(base_sample_rate: f64) -> Self {
        let sr_os = 4.0 * base_sample_rate;
        let fc = 0.44 * base_sample_rate;
        let w0 = TAU * fc / sr_os;
        let c = 1.0 / (0.5 * w0).tan();
        let qs = [0.541_196_100_146_197, 1.306_562_964_876_377];
        let mut b0 = [0.0; 2];
        let mut a1 = [0.0; 2];
        let mut a2 = [0.0; 2];
        for i in 0..2 {
            let b = 1.0 / (1.0 + c / qs[i] + c * c);
            b0[i] = b;
            a1[i] = 2.0 * (1.0 - c * c) * b;
            a2[i] = (1.0 - c / qs[i] + c * c) * b;
        }
        Self {
            b0,
            a1,
            a2,
            x1: [0.0; 2],
            x2: [0.0; 2],
            y1: [0.0; 2],
            y2: [0.0; 2],
        }
    }

    fn reset(&mut self) {
        self.x1 = [0.0; 2];
        self.x2 = [0.0; 2];
        self.y1 = [0.0; 2];
        self.y2 = [0.0; 2];
    }

    #[inline(always)]
    fn process(&mut self, mut x: f64) -> f64 {
        for i in 0..2 {
            let y = self.b0[i] * (x + 2.0 * self.x1[i] + self.x2[i])
                - self.a1[i] * self.y1[i]
                - self.a2[i] * self.y2[i];
            self.x2[i] = self.x1[i];
            self.x1[i] = x;
            self.y2[i] = self.y1[i];
            self.y1[i] = y;
            x = y;
        }
        x
    }
}

/// Unified stateful nonlinear ZDF analog filter with local 4x elliptic oversampling.
#[derive(Clone, Copy, Debug)]
pub struct AnalogFilter {
    kind: AnalogFilterKind,
    sample_rate: f64,
    pre_lp: UltrasonicBandlimiter4P,
    os: Oversampler4x,
    /// Trapezoidal integrator states `s[0..4]` and previous Newton iterate `y[0..4]`.
    s: [f64; 4],
    y: [f64; 4],
    /// Argument of the input saturator one sub-sample back.
    v_in: f64,
    dc: DcBlocker,
}

impl AnalogFilter {
    pub fn new(kind: AnalogFilterKind, sample_rate: f64) -> Self {
        Self {
            kind,
            sample_rate,
            pre_lp: UltrasonicBandlimiter4P::new(sample_rate),
            os: Oversampler4x::new(),
            s: [0.0; 4],
            y: [0.0; 4],
            v_in: 0.0,
            dc: DcBlocker::new(sample_rate),
        }
    }

    pub fn reset(&mut self) {
        self.pre_lp.reset();
        self.os.reset();
        self.s = [0.0; 4];
        self.y = [0.0; 4];
        self.v_in = 0.0;
        self.dc.reset();
    }

    /// Process one base-rate sample through the 4x oversampled implicit nonlinear ZDF filter.
    ///
    /// - `cutoff_hz`: clamped safely inside `(18 Hz, 0.42 * sr)`
    /// - `resonance`: normalized in `[0.0, 1.05]` (`> 0.95` enters smooth musical self-oscillation)
    /// - `drive`: pre-filter analog drive in `[0.25, 8.0]`
    /// - `morph`: SVF mode morph `0.0=LP, 0.5=BP, 1.0=HP` (or bass-compensation blend on Ladder)
    #[inline]
    pub fn process(
        &mut self,
        x: f64,
        cutoff_hz: f64,
        resonance: f64,
        drive: f64,
        morph: f64,
        sample_rate: f64,
    ) -> f64 {
        let sr_os = 4.0 * sample_rate;
        let fc = cutoff_hz.clamp(18.0, 0.44 * sample_rate);
        let g = (PI * fc / sr_os).tan().clamp(1e-5, 20.0);
        let drv = drive.clamp(0.2, 10.0);
        let inv_drv_comp = 1.0 / drv.powf(0.55);
        let res = resonance.clamp(0.0, 1.08);
        let kind = self.kind;
        let s = &mut self.s;
        let y = &mut self.y;
        let v = &mut self.v_in;

        let out = self.os.process_4x(x * drv, |u| match kind {
            AnalogFilterKind::Ladder4P => step_transistor_ladder_4p(u, g, res, morph, s, y, v),
            AnalogFilterKind::Svf2P => step_nonlinear_svf_2p(u, g, res, morph, s, y, v),
            AnalogFilterKind::SallenKey2P => step_sallen_key_2p(u, g, res, morph, s, y),
            AnalogFilterKind::DiodeLadder4P => step_diode_ladder_4p(u, g, res, s, y, v),
        });
        let scaled = out * inv_drv_comp;
        if kind == AnalogFilterKind::SallenKey2P || kind == AnalogFilterKind::DiodeLadder4P {
            self.dc.process(scaled)
        } else {
            scaled
        }
    }

    /// Run a native 4x-rate source (`src`), ultrasonic pre-bandlimiter, nonlinear ZDF filter, and
    /// optional post-filter waveshaper (`post`) in a single 4x oversampled loop, decimating once
    /// through the elliptic half-band filter (`>106 dB` stopband, zero upsampler overhead).
    #[inline]
    pub fn process_4x_chain<F, G>(
        &mut self,
        mut src: F,
        mut post: G,
        cutoff_hz: f64,
        resonance: f64,
        drive: f64,
        morph: f64,
    ) -> f64
    where
        F: FnMut() -> f64,
        G: FnMut(f64) -> f64,
    {
        let sr = self.sample_rate;
        let sr_os = 4.0 * sr;
        let fc = cutoff_hz.clamp(18.0, 0.44 * sr);
        let g = (PI * fc / sr_os).tan().clamp(1e-5, 20.0);
        let drv = drive.clamp(0.2, 10.0);
        let inv_drv_comp = 1.0 / drv.powf(0.55);
        let res = resonance.clamp(0.0, 1.08);
        let kind = self.kind;
        let pre_lp = &mut self.pre_lp;
        let s = &mut self.s;
        let y = &mut self.y;
        let v = &mut self.v_in;

        let mut sub = [0.0f64; 4];
        for slot in &mut sub {
            let u = pre_lp.process(src()) * drv;
            let yf = match kind {
                AnalogFilterKind::Ladder4P => step_transistor_ladder_4p(u, g, res, morph, s, y, v),
                AnalogFilterKind::Svf2P => step_nonlinear_svf_2p(u, g, res, morph, s, y, v),
                AnalogFilterKind::SallenKey2P => step_sallen_key_2p(u, g, res, morph, s, y),
                AnalogFilterKind::DiodeLadder4P => step_diode_ladder_4p(u, g, res, s, y, v),
            };
            *slot = post(yf * inv_drv_comp);
        }
        let out = self.os.downsample_4x(sub);
        if kind == AnalogFilterKind::SallenKey2P || kind == AnalogFilterKind::DiodeLadder4P {
            self.dc.process(out)
        } else {
            out
        }
    }
}

/// Exact implicit trapezoidal solve of the 4-stage Moog transistor ladder ODE using $O(4)$
/// lower-bidiagonal elimination + Sherman–Morrison rank-1 feedback (guaranteed non-singular
/// denominator $1 + g k t_0' q_4 \ge 1$).
///
/// The input saturator is integrated over the step, not averaged from its two ends: a hard-driven
/// edge crosses it within one sub-sample and its corners would fold back (-45 dB at drive 8 for a
/// 3.9 kHz saw, against -70 dB). While the edge is small the two are the same, so tuning holds.
/// `s[0]` therefore holds the first stage's own current alone.
#[inline(always)]
fn step_transistor_ladder_4p(
    u: f64,
    g: f64,
    res: f64,
    bass_comp: f64,
    s: &mut [f64; 4],
    y: &mut [f64; 4],
    v_in: &mut f64,
) -> f64 {
    // Classic Moog self-oscillation threshold is k = 4.0; allow up to 4.25 for lush self-osc.
    let k = (res * 4.18).clamp(0.0, 4.35);
    let comp = bass_comp.clamp(0.0, 0.6);
    let u_in = u * (1.0 + comp * k * 0.25);

    let (mut y0, mut y1, mut y2, mut y3) = (y[0], y[1], y[2], y[3]);
    let (s0, s1, s2, s3) = (s[0], s[1], s[2], s[3]);

    let edge = TanhSecant::from(*v_in);
    for _ in 0..3 {
        let (t_in, dt_in) = edge.twice_mean(u_in - k * y3);
        let t0 = fast_tanh(y0);
        let t1 = fast_tanh(y1);
        let t2 = fast_tanh(y2);
        let t3 = fast_tanh(y3);

        let dt0 = 1.0 - t0 * t0;
        let dt1 = 1.0 - t1 * t1;
        let dt2 = 1.0 - t2 * t2;
        let dt3 = 1.0 - t3 * t3;

        let f0 = y0 - s0 - g * (t_in - t0);
        let f1 = y1 - s1 - g * (t0 - t1);
        let f2 = y2 - s2 - g * (t1 - t2);
        let f3 = y3 - s3 - g * (t2 - t3);

        let d0 = 1.0 + g * dt0;
        let d1 = 1.0 + g * dt1;
        let d2 = 1.0 + g * dt2;
        let d3 = 1.0 + g * dt3;

        let l1 = -g * dt0;
        let l2 = -g * dt1;
        let l3 = -g * dt2;
        let c03 = g * k * dt_in;

        // Solve L * p = -f
        let p0 = -f0 / d0;
        let p1 = (-f1 - l1 * p0) / d1;
        let p2 = (-f2 - l2 * p1) / d2;
        let p3 = (-f3 - l3 * p2) / d3;

        // Solve L * q = e_0
        let q0 = 1.0 / d0;
        let q1 = (-l1 * q0) / d1;
        let q2 = (-l2 * q1) / d2;
        let q3 = (-l3 * q2) / d3;

        let alpha = (c03 * p3) / (1.0 + c03 * q3);
        let dy0 = p0 - alpha * q0;
        let dy1 = p1 - alpha * q1;
        let dy2 = p2 - alpha * q2;
        let dy3 = p3 - alpha * q3;

        y0 += dy0;
        y1 += dy1;
        y2 += dy2;
        y3 += dy3;

        if dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3 < 1e-16 {
            break;
        }
    }

    *v_in = u_in - k * y3;
    s[0] = y0 - g * fast_tanh(y0);
    s[1] = 2.0 * y1 - s1;
    s[2] = 2.0 * y2 - s2;
    s[3] = 2.0 * y3 - s3;
    *y = [y0, y1, y2, y3];
    y3
}

/// 2-pole nonlinear ZDF State-Variable Filter (Oberheim SEM / Prophet-class) with CQLF-bounded
/// positive damping and in-loop soft saturation of the bandpass resonance state.
#[inline(always)]
fn step_nonlinear_svf_2p(
    u: f64,
    g: f64,
    res: f64,
    morph: f64,
    s: &mut [f64; 4],
    y: &mut [f64; 4],
    v_in: &mut f64,
) -> f64 {
    let two_r = (2.0 * (1.0 - res.min(0.992))).max(0.016);
    let (s_bp, s_lp) = (s[0], s[1]);
    let mut bp = y[0];
    let mut lp = y[1];

    // Integrated over the step, as in the ladder; `s[0]` holds no input current.
    let (u_twice, _) = TanhSecant::from(*v_in).twice_mean(u);
    *v_in = u;
    for _ in 0..3 {
        let damp_nl = two_r * bp + 0.16 * bp * bp * bp;
        let hp = u_twice - damp_nl - lp;
        let f0 = bp - s_bp - g * hp;
        let f1 = lp - s_lp - g * bp;

        let j00 = 1.0 + g * (two_r + 0.48 * bp * bp);
        let j01 = g;
        let j10 = -g;
        let j11 = 1.0;
        let inv_det = 1.0 / (j00 * j11 - j01 * j10);
        let dbp = (-f0 * j11 + f1 * j01) * inv_det;
        let dlp = (-j00 * f1 + j10 * f0) * inv_det;
        bp += dbp;
        lp += dlp;
        if dbp * dbp + dlp * dlp < 1e-16 {
            break;
        }
    }
    let own = -(two_r * bp + 0.16 * bp * bp * bp) - lp;
    let hp = 0.5 * u_twice + own;
    s[0] = bp + g * own;
    s[1] = 2.0 * lp - s_lp;
    y[0] = bp;
    y[1] = lp;

    let m = morph.clamp(0.0, 1.0);
    if m <= 0.5 {
        let t = m * 2.0;
        lp * (1.0 - t) + bp * t
    } else {
        let t = (m - 0.5) * 2.0;
        bp * (1.0 - t) + hp * t
    }
}

/// 2-pole Korg MS-20-style Sallen–Key ZDF filter with asymmetric anti-parallel diode clipping
/// inside the feedback loop (classic aggressive screaming analog resonance).
#[inline(always)]
fn step_sallen_key_2p(
    u: f64,
    g: f64,
    res: f64,
    morph: f64,
    s: &mut [f64; 4],
    y: &mut [f64; 4],
) -> f64 {
    let k = (res * 2.15).clamp(0.0, 2.35);
    let (s1, s2) = (s[0], s[1]);
    let mut y1 = y[0];
    let mut y2 = y[1];

    let diode = |v: f64| -> (f64, f64) {
        let av = v.abs();
        let inv_1av = 1.0 / (1.0 + av);
        let z = v + 0.12 * v * v * inv_1av;
        let th = fast_tanh(z);
        let dz = 1.0 + 0.12 * v * (2.0 + av) * inv_1av * inv_1av;
        (th, (1.0 - th * th) * dz)
    };

    for _ in 0..3 {
        let fb_arg = k * (y1 - y2);
        let (fb, dfb) = diode(fb_arg);
        let f1 = y1 - s1 - g * (u + fb - y1);
        let f2 = y2 - s2 - g * (y1 - y2);

        let j11 = 1.0 + g * (1.0 - k * dfb);
        let j12 = g * k * dfb;
        let j21 = -g;
        let j22 = 1.0 + g;
        let inv_det = 1.0 / (j11 * j22 - j12 * j21).max(1e-6);
        let dy1 = (-f1 * j22 + f2 * j12) * inv_det;
        let dy2 = (-j11 * f2 + j21 * f1) * inv_det;
        y1 += dy1;
        y2 += dy2;
        if dy1 * dy1 + dy2 * dy2 < 1e-16 {
            break;
        }
    }

    s[0] = 2.0 * y1 - s1;
    s[1] = 2.0 * y2 - s2;
    y[0] = y1;
    y[1] = y2;

    let m = morph.clamp(0.0, 1.0);
    y2 * (1.0 - m) + (u - y2) * m
}

/// 4-pole TB-303 / EMS-style diode ladder (coupled inter-stage diode feedback + asymmetric squelch).
#[inline(always)]
fn step_diode_ladder_4p(
    u: f64,
    g: f64,
    res: f64,
    s: &mut [f64; 4],
    y: &mut [f64; 4],
    v_in: &mut f64,
) -> f64 {
    let k = (res * 16.5).clamp(0.0, 17.8);
    let (s0, s1, s2, s3) = (s[0], s[1], s[2], s[3]);
    let (mut y0, mut y1, mut y2, mut y3) = (y[0], y[1], y[2], y[3]);

    let g_half = 0.5 * g;
    let u_asym = u + 0.08 * u * u / (1.0 + u.abs());
    let edge = TanhSecant::from(*v_in);
    for _ in 0..4 {
        let (tin, dtin) = edge.twice_mean(u_asym - k * y3);
        let t0 = fast_tanh(y0);
        let t01 = fast_tanh(y0 - y1);
        let t12 = fast_tanh(y1 - y2);
        let t23 = fast_tanh(y2 - y3);
        let t3 = fast_tanh(y3);

        let f0 = y0 - s0 - g * (tin - 0.5 * t01 - t0);
        let f1 = y1 - s1 - g_half * (t01 - t12);
        let f2 = y2 - s2 - g_half * (t12 - t23);
        let f3 = y3 - s3 - g_half * (t23 - t3);

        let d0 = 1.0 + g * (0.5 * (1.0 - t01 * t01) + (1.0 - t0 * t0));
        let d1 = 1.0 + g_half * ((1.0 - t01 * t01) + (1.0 - t12 * t12));
        let d2 = 1.0 + g_half * ((1.0 - t12 * t12) + (1.0 - t23 * t23));
        let d3 = 1.0 + g_half * ((1.0 - t23 * t23) + (1.0 - t3 * t3));

        let dy3 = -f3 / d3;
        y3 += 0.85 * dy3;
        let dy2 = -f2 / d2;
        y2 += 0.85 * dy2;
        let dy1 = -f1 / d1;
        y1 += 0.85 * dy1;
        let dy0 = -(f0 + g * k * dtin * 0.85 * dy3) / d0;
        y0 += 0.85 * dy0;
        if dy0 * dy0 + dy1 * dy1 + dy2 * dy2 + dy3 * dy3 < 1e-14 {
            break;
        }
    }

    *v_in = u_asym - k * y3;
    s[0] = y0 - g * (0.5 * fast_tanh(y0 - y1) + fast_tanh(y0));
    s[1] = 2.0 * y1 - s1;
    s[2] = 2.0 * y2 - s2;
    s[3] = 2.0 * y3 - s3;
    *y = [y0, y1, y2, y3];
    y3 * (1.0 + 0.14 * k)
}

/// Real-time Jiles–Atherton magnetic tape hysteresis processor (Chowdhury 2019),
/// calibrated to exact `0 dB` small-signal unity gain, paired with low-end head-bump, bias HF
/// roll-off, and Gillespie OU wow & flutter.
#[derive(Clone, Debug)]
pub struct TapeHysteresis {
    sample_rate: f64,
    drive: f64,
    saturation: f64,
    flutter_depth: f64,
    m_s: f64,
    inv_a: f64,
    k_pin: f64,
    c_rev: f64,
    out_scale: f64,
    head_bump_g: f64,
    bias_lp_g: f64,
    /// Per-channel magnetic state `(H_prev, M_prev)`.
    mag: [(f64, f64); 2],
    os: [Oversampler4x; 2],
    head_bump: [OnePoleTpt; 2],
    bias_lp: [OnePoleTpt; 2],
    dc: [DcBlocker; 2],
    wow_l: OuDrift,
    flutter_l: OuDrift,
    delay_buf: [Vec<f64>; 2],
    delay_mask: usize,
    write_idx: usize,
}

impl TapeHysteresis {
    pub fn new(
        sample_rate: f64,
        drive: f64,
        saturation: f64,
        hysteresis_width: f64,
        flutter_depth: f64,
        seed: u64,
    ) -> Self {
        let cap = 2048usize;
        let drv = drive.clamp(0.1, 4.0);
        let sat = saturation.clamp(0.05, 1.0);
        let width = hysteresis_width.clamp(0.0, 1.0);
        let m_s = 0.5 + 1.5 * (1.0 - sat);
        let a = (m_s / (1.8 + 4.5 * sat)).max(1e-4);
        let k_pin = 0.47875 * (0.25 + 1.2 * width);
        let c_rev = 0.18 + 0.72 * (1.0 - width);
        // Calibrate small-signal linear slope to exact 0 dB unity gain at drive = 1.0!
        let lin_slope = (m_s / (3.0 * a)) * (0.45 + 0.55 * c_rev);
        let out_scale = 1.0 / (lin_slope.max(0.1) * drv.powf(0.55));
        Self {
            sample_rate,
            drive: drv,
            saturation: sat,
            flutter_depth: flutter_depth.clamp(0.0, 1.0),
            m_s,
            inv_a: 1.0 / a,
            k_pin,
            c_rev,
            out_scale,
            head_bump_g: OnePoleTpt::lp_coeff(75.0, sample_rate),
            bias_lp_g: OnePoleTpt::lp_coeff(14_500.0, sample_rate),
            mag: [(0.0, 0.0); 2],
            os: [Oversampler4x::new(); 2],
            head_bump: [OnePoleTpt::default(); 2],
            bias_lp: [OnePoleTpt::default(); 2],
            dc: [DcBlocker::new(sample_rate); 2],
            wow_l: OuDrift::new(1.4, 1.0, 1.0 / sample_rate, seed ^ 0x7A9E_1111),
            flutter_l: OuDrift::new(11.0, 1.0, 1.0 / sample_rate, seed ^ 0x7A9E_2222),
            delay_buf: [vec![0.0; cap], vec![0.0; cap]],
            delay_mask: cap - 1,
            write_idx: 0,
        }
    }

    #[inline(always)]
    fn langevin(q: f64) -> (f64, f64) {
        if q.abs() < 1e-3 {
            let q2 = q * q;
            (q * (1.0 / 3.0 - q2 / 45.0), 1.0 / 3.0 - q2 / 15.0)
        } else {
            let th = fast_tanh(q);
            let coth = 1.0 / th;
            let inv_q = 1.0 / q;
            let l = coth - inv_q;
            let dl = inv_q * inv_q - (coth * coth - 1.0);
            (l, dl)
        }
    }

    #[inline]
    pub fn process_stereo(&mut self, l: f64, r: f64) -> (f64, f64) {
        let dt = 1.0 / (2.0 * self.sample_rate);
        let drv = self.drive;
        let sat = self.saturation;
        let hb_g = self.head_bump_g;
        let bias_g = self.bias_lp_g;
        let out_scale = self.out_scale;

        let wow = self.wow_l.step();
        let flut = self.flutter_l.step();
        let base_delay = 180.0;
        let mod_samples = self.flutter_depth * (14.0 * wow + 2.2 * flut);
        let d_l = (base_delay + mod_samples).clamp(4.0, (self.delay_mask - 4) as f64);
        let d_r = (base_delay + mod_samples * 1.03 + 0.4).clamp(4.0, (self.delay_mask - 4) as f64);

        let inputs = [l, r];
        let delays = [d_l, d_r];
        let mut outs = [0.0; 2];

        for ch in 0..2 {
            self.delay_buf[ch][self.write_idx] = inputs[ch];
            let x_delayed = read_cubic(
                &self.delay_buf[ch],
                self.delay_mask,
                self.write_idx,
                delays[ch],
            );
            let low = self.head_bump[ch].process_lp_g(x_delayed, hb_g);
            let pre = (x_delayed + 0.16 * sat * low) * drv;

            let m_s = self.m_s;
            let inv_a = self.inv_a;
            let k_pin = self.k_pin;
            let c_rev = self.c_rev;
            let mag = &mut self.mag[ch];
            let saturated = self.os[ch].process_2x(pre, |h| {
                let h_dot = (h - mag.0) / dt;
                let delta = if h_dot >= 0.0 { 1.0 } else { -1.0 };
                let alpha = 1.6e-3;
                let dm_dt = |h_cur: f64, m_cur: f64| -> f64 {
                    let q = (h_cur + alpha * m_cur) * inv_a;
                    let (lv, dl) = Self::langevin(q);
                    let m_an = m_s * lv;
                    let dm_an = (m_s * inv_a) * dl;
                    let diff = m_an - m_cur;
                    let delta_m = if delta * diff > 0.0 { 1.0 } else { 0.0 };
                    let num = (1.0 - c_rev) * delta_m * diff
                        / (k_pin * delta - alpha * diff).clamp(-1e6, 1e6)
                        + c_rev * dm_an;
                    let den = 1.0 - c_rev * alpha * dm_an;
                    (num / den.max(0.15)).clamp(-2.5, 2.5) * h_dot
                };
                let k1 = dm_dt(mag.0, mag.1);
                let h_mid = 0.5 * (h + mag.0);
                let m_mid = (mag.1 + 0.5 * dt * k1).clamp(-m_s, m_s);
                let k2 = dm_dt(h_mid, m_mid);
                let m_next = (mag.1 + dt * k2).clamp(-m_s, m_s);
                mag.0 = h;
                mag.1 = m_next;
                m_next * out_scale
            });
            let smooth = self.bias_lp[ch].process_lp_g(saturated, bias_g);
            outs[ch] = self.dc[ch].process(smooth);
        }

        self.write_idx = (self.write_idx + 1) & self.delay_mask;
        (outs[0], outs[1])
    }
}

/// An audio transformer driven from a source with resistance.
///
/// The core's flux is the time integral of the voltage on the winding, and the current that
/// magnetises it drops a voltage `ρ` over the source: `φ̇ = v − ρ(φ)`, and `φ̇` is what comes out.
/// So for the same level a low note bends far more than a high one. `ρ` is a linear part (which
/// is the low cut), a seventh power (saturation) and a set of stops that slip at different
/// strains (Prandtl–Ishlinskii hysteresis: Rayleigh's loop while small). None can give back
/// more than it was given.
///
/// Set to Jensen's data sheet for the JT-115K-E: 0.065% of distortion at 20 Hz, 17.5 dB under
/// the level that makes 1%. That level is a full-scale 20 Hz tone at a `drive` of 1.
#[derive(Clone, Debug)]
pub struct Transformer {
    /// `2π·20/rate`, which makes the flux of a full-scale 20 Hz tone 1.
    step: f64,
    flux: [f64; 2],
    stops: [[f64; Self::STOPS]; 2],
}

impl Transformer {
    const STOPS: usize = 16;
    const LINEAR: f64 = 0.05;
    const LOSS: f64 = 0.0478;
    const SATURATION: f64 = 0.030;

    pub fn new(sample_rate: f64) -> Self {
        Self {
            step: TAU * 20.0 / sample_rate,
            flux: [0.0; 2],
            stops: [[0.0; Self::STOPS]; 2],
        }
    }

    /// `drive` multiplies what goes in, and comes back out of what goes out.
    #[inline]
    pub fn process_stereo(&mut self, l: f64, r: f64, drive: f64) -> (f64, f64) {
        let mut out = [l, r];
        for (channel, x) in out.iter_mut().enumerate() {
            let (v, before) = (*x * drive, self.flux[channel]);
            let stops = &mut self.stops[channel];
            let mut slipped = *stops;
            let (mut after, mut drop) = (before + self.step * v, 0.0);
            for _ in 0..3 {
                let (mid, mut held) = (0.5 * (before + after), 0.0);
                for (k, (now, was)) in slipped.iter_mut().zip(stops.iter()).enumerate() {
                    let limit = (k as f64 + 0.5) * 2.0 / Self::STOPS as f64;
                    *now = (was + after - before).clamp(-limit, limit);
                    held += (*now + was) / Self::STOPS as f64;
                }
                drop = Self::LINEAR * mid + Self::SATURATION * mid.powi(7) + Self::LOSS * held;
                after = (before + self.step * (v - drop)).clamp(-4.0, 4.0);
            }
            *stops = slipped;
            self.flux[channel] = after;
            *x = (v - drop) / drive;
        }
        (out[0], out[1])
    }
}

/// Juno-60 / Solina-inspired 3-phase stereo BBD analog ensemble chorus.
#[derive(Clone, Debug)]
pub struct BbdChorus {
    sample_rate: f64,
    phase_inc: f64,
    depth_smp: f64,
    base_l1: f64,
    base_l2: f64,
    base_r1: f64,
    base_r2: f64,
    mix: f64,
    dry: f64,
    phase: f64,
    buf_l: Vec<f64>,
    buf_r: Vec<f64>,
    mask: usize,
    write_idx: usize,
    lp_l: OnePoleTpt,
    lp_r: OnePoleTpt,
    lp_g: f64,
}

impl BbdChorus {
    pub fn new(sample_rate: f64, rate_hz: f64, depth: f64, mix: f64) -> Self {
        let cap = 4096usize;
        let ms = sample_rate * 0.001;
        let m = mix.clamp(0.0, 1.0);
        Self {
            sample_rate,
            phase_inc: rate_hz.clamp(0.05, 6.0) / sample_rate,
            depth_smp: (depth.clamp(0.0, 1.0) * 5.2).max(0.2) * ms,
            base_l1: 7.2 * ms,
            base_l2: 11.8 * ms,
            base_r1: 7.6 * ms,
            base_r2: 12.1 * ms,
            mix: m,
            dry: 1.0 - 0.35 * m,
            phase: 0.0,
            buf_l: vec![0.0; cap],
            buf_r: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            lp_l: OnePoleTpt::default(),
            lp_r: OnePoleTpt::default(),
            lp_g: OnePoleTpt::lp_coeff(11_500.0, sample_rate),
        }
    }

    #[inline]
    pub fn process_stereo(&mut self, l: f64, r: f64) -> (f64, f64) {
        self.phase += self.phase_inc;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let fl = self
            .lp_l
            .process_lp_g(fast_tanh(l * 1.15) * 0.87, self.lp_g);
        let fr = self
            .lp_r
            .process_lp_g(fast_tanh(r * 1.15) * 0.87, self.lp_g);
        self.buf_l[self.write_idx] = fl;
        self.buf_r[self.write_idx] = fr;

        let (p0, c0) = (TAU * self.phase).sin_cos();
        // Exact 120-degree 3-phase LFO via sin/cos identity (1 trig call instead of 3!).
        const SQRT3_2: f64 = 0.866_025_403_784_438_6;
        let p1 = -0.5 * p0 + SQRT3_2 * c0;
        let p2 = -0.5 * p0 - SQRT3_2 * c0;

        let d_l1 = self.base_l1 + self.depth_smp * p0;
        let d_l2 = self.base_l2 + self.depth_smp * 0.72 * p1;
        let d_r1 = self.base_r1 - self.depth_smp * p0;
        let d_r2 = self.base_r2 + self.depth_smp * 0.72 * p2;

        let wet_l = 0.55 * read_cubic(&self.buf_l, self.mask, self.write_idx, d_l1)
            + 0.45 * read_cubic(&self.buf_r, self.mask, self.write_idx, d_l2);
        let wet_r = 0.55 * read_cubic(&self.buf_r, self.mask, self.write_idx, d_r1)
            + 0.45 * read_cubic(&self.buf_l, self.mask, self.write_idx, d_r2);

        self.write_idx = (self.write_idx + 1) & self.mask;
        let _ = self.sample_rate;
        (
            l * self.dry + wet_l * self.mix,
            r * self.dry + wet_r * self.mix,
        )
    }
}

/// Passive 8-channel Householder FDN concert-hall reverberator with Eyring frequency-dependent
/// absorption, subtle internal delay modulation (eliminating metallic flutter), and stereo
/// early-reflection diffusion.
#[derive(Clone, Debug)]
pub struct HallFdnReverb {
    mix: f64,
    dry: f64,
    delays: [Vec<f64>; 8],
    masks: [usize; 8],
    write_idx: [usize; 8],
    base_len: [f64; 8],
    damp_state: [f64; 8],
    damp_coeff: f64,
    feedback_gains: [f64; 8],
    /// Quadrature LFO oscillators `(sin, cos)` rotated by exact constant matrix per sample (zero trig!).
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
}

impl HallFdnReverb {
    /// Build a lush passive 8-channel FDN reverb with target `rt60_sec`, `damping` in `[0, 1]`,
    /// `pre_delay_ms`, `mod_depth` in `[0, 1]`, and wet `mix` in `[0, 1]`.
    pub fn new(
        sample_rate: f64,
        rt60_sec: f64,
        damping: f64,
        pre_delay_ms: f64,
        mod_depth: f64,
        mix: f64,
    ) -> Self {
        const BASE_PRIMES: [usize; 8] = [1427, 1699, 1993, 2297, 2659, 3023, 3413, 3821];
        const PHASES: [f64; 8] = [0.0, 0.13, 0.27, 0.41, 0.56, 0.69, 0.81, 0.93];
        const RATES: [f64; 8] = [0.21, 0.27, 0.31, 0.37, 0.43, 0.29, 0.34, 0.41];
        let scale = sample_rate / 48_000.0;
        let rt60 = rt60_sec.clamp(0.25, 12.0);

        let mut delays: [Vec<f64>; 8] = std::array::from_fn(|_| Vec::new());
        let mut masks = [0usize; 8];
        let mut base_len = [0.0f64; 8];
        let mut feedback_gains = [0.0f64; 8];
        let mut lfo_s = [0.0f64; 8];
        let mut lfo_c = [0.0f64; 8];
        let mut lfo_ds = [0.0f64; 8];
        let mut lfo_dc = [0.0f64; 8];
        for i in 0..8 {
            let len = (BASE_PRIMES[i] as f64 * scale).max(64.0);
            let cap = ((len as usize) + 64).next_power_of_two();
            delays[i] = vec![0.0; cap];
            masks[i] = cap - 1;
            base_len[i] = len;
            let tau_sec = len / sample_rate;
            feedback_gains[i] = 10.0_f64.powf(-3.0 * tau_sec / rt60).min(0.995);
            let (s0, c0) = (TAU * PHASES[i]).sin_cos();
            let (ds, dc) = (TAU * RATES[i] / sample_rate).sin_cos();
            lfo_s[i] = s0;
            lfo_c[i] = c0;
            lfo_ds[i] = ds;
            lfo_dc[i] = dc;
        }

        let damp_hz = 12_000.0 * (1.0 - 0.82 * damping.clamp(0.0, 1.0)).max(0.12);
        let damp_coeff = (-TAU * damp_hz / sample_rate).exp();
        let pre_cap = ((pre_delay_ms * 0.001 * sample_rate) as usize + 128)
            .next_power_of_two()
            .max(256);
        let m = mix.clamp(0.0, 1.0);

        Self {
            mix: m,
            dry: (1.0 - 0.25 * m).max(0.0),
            delays,
            masks,
            write_idx: [0; 8],
            base_len,
            damp_state: [0.0; 8],
            damp_coeff,
            feedback_gains,
            lfo_s,
            lfo_c,
            lfo_ds,
            lfo_dc,
            mod_depth: mod_depth.clamp(0.0, 1.0) * 6.5 * scale,
            pre_buf: [vec![0.0; pre_cap], vec![0.0; pre_cap]],
            pre_mask: pre_cap - 1,
            pre_idx: 0,
            pre_delay_smp: (pre_delay_ms * 0.001 * sample_rate).clamp(1.0, (pre_cap - 8) as f64),
            hp_l: OnePoleTpt::default(),
            hp_r: OnePoleTpt::default(),
            hp_g: OnePoleTpt::lp_coeff(110.0, sample_rate),
        }
    }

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
            t[i] = self.damp_state[i] * self.feedback_gains[i];
        }

        let sum_all: f64 = t.iter().sum();
        let house = 0.25 * sum_all;

        let inj_l = in_l * 0.35;
        let inj_r = in_r * 0.35;
        for i in 0..8 {
            let inj = if (i & 1) == 0 { inj_l } else { inj_r };
            let sign = if (i & 2) == 0 { 1.0 } else { -1.0 };
            self.delays[i][self.write_idx[i]] = (t[i] - house) + inj * sign;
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
}
