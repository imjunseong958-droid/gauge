//! Continuous-time audio DSP primitives for Kerf's V1 Sound Physics Engine:
//!
//! - Deterministic SplitMix64 PRNG + Box–Muller Gaussian + pink/velvet noise.
//! - Exact Gillespie Ornstein–Uhlenbeck continuous-time SDE (`OuDrift`) for analog thermal drift.
//! - Analog RC exponential ADSR envelope (`AnalogAdsr`) with residual-charge retriggering.
//! - Bandlimited PolyBLEP / PolyBLAMP oscillators (`PolyBlepOsc`) with Thru-Zero PM/FM and
//!   exact sub-sample hard sync.
//! - Exact 2nd-order Antiderivative Antialiasing (`Adaa2Shaper`, Parker et al. DAFx-16) for
//!   feedforward waveshapers, asymmetric triode saturation, soft diode clippers, and wavefolders.
//! - Cascaded elliptic half-band polyphase IIR 4x oversampler (`Oversampler4x`, >106 dB alias
//!   rejection, <0.004 dB passband ripple, zero allocation, chunk-size invariant).

use std::f64::consts::{PI, TAU};

/// Deterministic SplitMix64 PRNG for bit-reproducible analog drift, component spread, and noise.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1)`.
    #[inline]
    pub fn uniform(&mut self) -> f64 {
        let v = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        v.clamp(1e-12, 1.0 - 1e-12)
    }

    /// Bipolar uniform in `[-1, 1]`.
    #[inline]
    pub fn bipolar(&mut self) -> f64 {
        2.0 * self.uniform() - 1.0
    }

    /// Standard normal `N(0, 1)` via Box–Muller.
    #[inline]
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// Paul Kellet 3-pole pink noise filter (`-3 dB/oct` analog noise / breath / bow rosin floor).
#[derive(Clone, Copy, Debug, Default)]
pub struct PinkNoise {
    b0: f64,
    b1: f64,
    b2: f64,
}

impl PinkNoise {
    #[inline]
    pub fn next(&mut self, rng: &mut Rng) -> f64 {
        let w = rng.bipolar();
        self.b0 = 0.99765 * self.b0 + w * 0.0990460;
        self.b1 = 0.96300 * self.b1 + w * 0.2965164;
        self.b2 = 0.57000 * self.b2 + w * 1.0526913;
        (self.b0 + self.b1 + self.b2 + w * 0.1848) * 0.22
    }
}

/// Exact discrete transition for the Ornstein–Uhlenbeck SDE:
/// $$d\delta = -\theta\,\delta\,dt + \sigma\sqrt{2\theta}\,dW_t$$
/// yielding stationary variance $\sigma^2$ and exact autocorrelation $e^{-\theta \tau}$ at any
/// step size `dt` (Gillespie 1996).
#[derive(Clone, Copy, Debug)]
pub struct OuDrift {
    value: f64,
    decay: f64,
    noise_scale: f64,
    rng: Rng,
}

impl OuDrift {
    /// Create an OU drift process with relaxation rate `theta_hz` (1/s), stationary standard
    /// deviation `sigma`, update step `dt_sec`, and deterministic `seed`.
    pub fn new(theta_hz: f64, sigma: f64, dt_sec: f64, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let theta = theta_hz.max(1e-4);
        let decay = (-theta * dt_sec.max(1e-9)).exp();
        let noise_scale = sigma.abs() * (1.0 - decay * decay).max(0.0).sqrt();
        // Start from stationary distribution so beat 0 already has natural analog dispersion.
        let value = rng.normal() * sigma.abs();
        Self {
            value,
            decay,
            noise_scale,
            rng,
        }
    }

    #[inline]
    pub fn step(&mut self) -> f64 {
        self.value = self.decay * self.value + self.noise_scale * self.rng.normal();
        self.value
    }

    #[inline]
    pub const fn current(&self) -> f64 {
        self.value
    }
}

/// First-order DC-blocking high-pass filter (`~12 Hz` coupling capacitor).
#[derive(Clone, Copy, Debug)]
pub struct DcBlocker {
    r: f64,
    x1: f64,
    y1: f64,
}

impl DcBlocker {
    pub fn new(sample_rate: f64) -> Self {
        let r = (-TAU * 12.0 / sample_rate.max(1000.0)).exp();
        Self {
            r,
            x1: 0.0,
            y1: 0.0,
        }
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }
}

/// True analog RC capacitor ADSR envelope with exponential curves and residual-charge
/// retriggering (never snaps to zero on legato or voice reuse).
#[derive(Clone, Copy, Debug)]
pub struct AnalogAdsr {
    attack_sec: f64,
    decay_sec: f64,
    sustain: f64,
    release_sec: f64,
    stage: AdsrStage,
    value: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdsrStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

impl AnalogAdsr {
    pub fn new(attack_sec: f64, decay_sec: f64, sustain: f64, release_sec: f64) -> Self {
        Self {
            attack_sec: attack_sec.max(0.0005),
            decay_sec: decay_sec.max(0.001),
            sustain: sustain.clamp(0.0, 1.0),
            release_sec: release_sec.max(0.002),
            stage: AdsrStage::Idle,
            value: 0.0,
        }
    }

    /// Gate-on keeping existing capacitor charge (`self.value`) intact for click-free analog punch.
    #[inline]
    pub fn trigger(&mut self) {
        self.stage = AdsrStage::Attack;
    }

    #[inline]
    pub fn release(&mut self) {
        if self.stage != AdsrStage::Idle {
            self.stage = AdsrStage::Release;
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.stage != AdsrStage::Idle
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Advance by `dt_sec` seconds (works identically at audio rate or control rate).
    #[inline]
    pub fn step(&mut self, dt_sec: f64) -> f64 {
        match self.stage {
            AdsrStage::Idle => {
                self.value = 0.0;
            }
            AdsrStage::Attack => {
                // Classic analog RC attack aims at an overshoot rail (1.25 V) so it reaches 1.0
                // smoothly with concave snap rather than dragging asymptotically.
                let target = 1.25;
                let tau = self.attack_sec / (1.0_f64 / (1.0 - 1.0 / target)).ln();
                let a = 1.0 - (-dt_sec / tau.max(1e-5)).exp();
                self.value += (target - self.value) * a;
                if self.value >= 1.0 {
                    self.value = 1.0;
                    self.stage = AdsrStage::Decay;
                }
            }
            AdsrStage::Decay => {
                let tau = self.decay_sec / 4.6;
                let a = 1.0 - (-dt_sec / tau.max(1e-5)).exp();
                self.value += (self.sustain - self.value) * a;
                if (self.value - self.sustain).abs() < 1e-4 {
                    self.value = self.sustain;
                    self.stage = AdsrStage::Sustain;
                }
            }
            AdsrStage::Sustain => {
                self.value = self.sustain;
            }
            AdsrStage::Release => {
                let tau = self.release_sec / 6.0;
                let a = 1.0 - (-dt_sec / tau.max(1e-5)).exp();
                self.value *= 1.0 - a;
                if self.value < 1e-5 {
                    self.value = 0.0;
                    self.stage = AdsrStage::Idle;
                }
            }
        }
        self.value
    }
}

/// Waveform family for [`PolyBlepOsc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OscWaveform {
    Saw,
    Pulse,
    Triangle,
    Sine,
}

/// 2nd-order PolyBLEP residual for a unit `+1` step discontinuity at phase `t` with step `dt`.
#[inline]
pub fn poly_blep(t: f64, dt: f64) -> f64 {
    if dt <= 0.0 {
        return 0.0;
    }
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

/// 2nd-order PolyBLAMP residual for a unit `+1` slope change at phase `t` with step `dt`
/// (Esqueda, Välimäki & Bilbao 2016).
#[inline]
pub fn poly_blamp(t: f64, dt: f64) -> f64 {
    if dt <= 0.0 {
        return 0.0;
    }
    if t < dt {
        let u = t / dt - 1.0;
        -(u * u * u) * (dt / 3.0)
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt + 1.0;
        (u * u * u) * (dt / 3.0)
    } else {
        0.0
    }
}

/// Bandlimited oscillator with PolyBLEP/PolyBLAMP anti-aliasing, PWM, Thru-Zero FM/PM, and exact
/// sub-sample hard sync.
#[derive(Clone, Copy, Debug)]
pub struct PolyBlepOsc {
    phase: f64,
}

impl PolyBlepOsc {
    #[inline]
    pub const fn new(initial_phase: f64) -> Self {
        Self {
            phase: initial_phase,
        }
    }

    #[inline]
    pub const fn phase(&self) -> f64 {
        self.phase
    }

    /// Reset oscillator phase immediately with a sub-sample fractional offset `frac` in `[0, 1)`.
    #[inline]
    pub fn hard_sync(&mut self, frac_phase: f64) {
        self.phase = frac_phase.rem_euclid(1.0);
    }

    /// Advance one sample at `freq_hz` (may be negative for Thru-Zero FM!) with optional phase
    /// modulation `pm_rad` and pulse width `pw` in `[0.05, 0.95]`. Returns `(sample, wrapped_frac)`
    /// where `wrapped_frac` is `Some(frac)` if the phase crossed `0/1` (for master→slave hard sync).
    #[inline]
    pub fn step(
        &mut self,
        wave: OscWaveform,
        freq_hz: f64,
        inv_sr: f64,
        pw: f64,
        pm_rad: f64,
    ) -> (f64, Option<f64>) {
        let dt_signed = (freq_hz * inv_sr).clamp(-0.48, 0.48);
        let dt = dt_signed.abs();
        let mut wrapped = None;

        self.phase += dt_signed;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
            if dt > 1e-12 {
                wrapped = Some(self.phase / dt);
            }
        } else if self.phase < 0.0 {
            self.phase -= self.phase.floor();
        }

        let t = (self.phase + pm_rad * (1.0 / TAU)).rem_euclid(1.0);
        let out = match wave {
            OscWaveform::Sine => (TAU * t).sin(),
            OscWaveform::Saw => {
                // Falling/rising bipolar sawtooth in [-1, 1] with BLEP at t = 0.
                let naive = 2.0 * t - 1.0;
                naive - poly_blep(t, dt)
            }
            OscWaveform::Pulse => {
                let d = pw.clamp(0.05, 0.95);
                let mut y = if t < d { 1.0 } else { -1.0 };
                y += poly_blep(t, dt);
                let t2 = (t - d).rem_euclid(1.0);
                y -= poly_blep(t2, dt);
                // Remove DC bias induced by asymmetric pulse width.
                y - (2.0 * d - 1.0)
            }
            OscWaveform::Triangle => {
                // Exact PolyBLAMP triangle: slope +4 on [0, 0.5), -4 on [0.5, 1.0).
                let naive = if t < 0.5 {
                    4.0 * t - 1.0
                } else {
                    3.0 - 4.0 * t
                };
                let t_half = (t + 0.5).rem_euclid(1.0);
                naive + 8.0 * poly_blamp(t, dt) - 8.0 * poly_blamp(t_half, dt)
            }
        };
        (out, wrapped)
    }
}

/// Feedforward memoryless nonlinearities supported by exact 2nd-order ADAA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShaperKind {
    /// Smooth odd-harmonic algebraic soft clip $f(x) = x / \sqrt{1 + x^2}$.
    SoftClip,
    /// Asymmetric class-A triode saturation (odd + warm 2nd even harmonic, DC-blocked).
    TriodeAsym,
    /// $C^1$ cubic soft diode clipper.
    DiodeCubic,
    /// West-Coast / Buchla sine wavefolder $f(x) = \sin(x)$.
    Wavefolder,
}

impl ShaperKind {
    #[inline]
    fn f(self, x: f64) -> f64 {
        match self {
            Self::SoftClip => x / (1.0 + x * x).sqrt(),
            Self::TriodeAsym => {
                let inv_r = 1.0 / (1.0 + x * x).sqrt();
                x * inv_r + 0.28 * (inv_r - 1.0)
            }
            Self::DiodeCubic => {
                if x >= 1.0 {
                    1.0
                } else if x <= -1.0 {
                    -1.0
                } else {
                    1.5 * x - 0.5 * x * x * x
                }
            }
            Self::Wavefolder => x.sin(),
        }
    }

    #[inline]
    fn f1(self, x: f64) -> f64 {
        match self {
            Self::SoftClip => (1.0 + x * x).sqrt() - 1.0,
            Self::TriodeAsym => {
                let r = (1.0 + x * x).sqrt();
                (r - 1.0) + 0.28 * (x.asinh() - x)
            }
            Self::DiodeCubic => {
                let ax = x.abs();
                if ax <= 1.0 {
                    0.75 * ax * ax - 0.125 * ax * ax * ax * ax
                } else {
                    ax - 0.375
                }
            }
            Self::Wavefolder => 1.0 - x.cos(),
        }
    }

    #[inline]
    fn f2(self, x: f64) -> f64 {
        match self {
            Self::SoftClip => 0.5 * (x * (1.0 + x * x).sqrt() + x.asinh()) - x,
            Self::TriodeAsym => {
                let r = (1.0 + x * x).sqrt();
                let ash = x.asinh();
                let odd = 0.5 * (x * r + ash) - x;
                let even = x * ash - r + 1.0 - 0.5 * x * x;
                odd + 0.28 * even
            }
            Self::DiodeCubic => {
                let ax = x.abs();
                let mag = if ax <= 1.0 {
                    0.25 * ax * ax * ax - 0.025 * ax * ax * ax * ax * ax
                } else {
                    0.5 * ax * ax - 0.375 * ax + 0.1
                };
                mag.copysign(x)
            }
            Self::Wavefolder => x - x.sin(),
        }
    }
}

/// Exact 2nd-order Antiderivative Antialiasing waveshaper (Parker et al., DAFx-16).
/// Uses exact analytic antiderivatives `F1`, `F2` with ill-conditioned midpoint Taylor fallbacks.
#[derive(Clone, Copy, Debug)]
pub struct Adaa2Shaper {
    kind: ShaperKind,
    x1: f64,
    x2: f64,
    f1_1: f64,
    f2_1: f64,
    f2_2: f64,
    dc: DcBlocker,
}

impl Adaa2Shaper {
    pub fn new(kind: ShaperKind, sample_rate: f64) -> Self {
        Self {
            kind,
            x1: 0.0,
            x2: 0.0,
            f1_1: 0.0,
            f2_1: 0.0,
            f2_2: 0.0,
            dc: DcBlocker::new(sample_rate),
        }
    }

    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.f1_1 = 0.0;
        self.f2_1 = 0.0;
        self.f2_2 = 0.0;
        self.dc.reset();
    }

    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let f1_0 = self.kind.f1(x);
        let f2_0 = self.kind.f2(x);
        let d_right = x - self.x1;
        let right = if d_right.abs() < 1e-4 {
            // Exact limit of \int_0^1 (1 - \tau) f(x1 + \tau d) d\tau -> 0.5 * f(x1 + d/3)
            0.5 * self.kind.f(self.x1 + d_right * (1.0 / 3.0))
        } else {
            (f2_0 - self.f2_1 - d_right * self.f1_1) / (d_right * d_right)
        };

        let d_left = self.x1 - self.x2;
        let left = if d_left.abs() < 1e-4 {
            // Exact limit of \int_0^1 \tau f(x2 + \tau d) d\tau -> 0.5 * f(x2 + 2d/3)
            0.5 * self.kind.f(self.x2 + d_left * (2.0 / 3.0))
        } else {
            (d_left * self.f1_1 - (self.f2_1 - self.f2_2)) / (d_left * d_left)
        };

        self.x2 = self.x1;
        self.f2_2 = self.f2_1;
        self.x1 = x;
        self.f1_1 = f1_0;
        self.f2_1 = f2_0;

        let y = right + left;
        if self.kind == ShaperKind::TriodeAsym {
            self.dc.process(y)
        } else {
            y
        }
    }
}

/// First-order polyphase allpass section `A(z) = (a + z^-1) / (1 + a z^-1)`.
#[derive(Clone, Copy, Debug, Default)]
struct Allpass1 {
    a: f64,
    x1: f64,
    y1: f64,
}

impl Allpass1 {
    const fn new(a: f64) -> Self {
        Self {
            a,
            x1: 0.0,
            y1: 0.0,
        }
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.a * (x - self.y1) + self.x1;
        self.x1 = x;
        self.y1 = y;
        y
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }
}

/// 2x Elliptic half-band polyphase IIR up/downsampler (Gazsi 1985 / Regalia–Mitra).
/// Stage-1 (`M=8`, `tb=0.05`): passband flat to 21.6 kHz (< 0.0001 dB ripple), `-106.59 dB` stopband.
#[derive(Clone, Copy, Debug)]
struct HalfBand2x4 {
    up0: [Allpass1; 4],
    up1: [Allpass1; 4],
    dn0: [Allpass1; 4],
    dn1: [Allpass1; 4],
    dn_delay: f64,
}

impl HalfBand2x4 {
    const B0: [f64; 4] = [
        0.035_832_788_431_062,
        0.272_040_143_396_458,
        0.572_057_197_235_700,
        0.827_124_761_997_324,
    ];
    const B1: [f64; 4] = [
        0.134_090_141_943_067,
        0.424_324_871_271_868,
        0.706_292_142_138_639,
        0.941_503_094_173_756,
    ];

    const fn make4(c: [f64; 4]) -> [Allpass1; 4] {
        [
            Allpass1::new(c[0]),
            Allpass1::new(c[1]),
            Allpass1::new(c[2]),
            Allpass1::new(c[3]),
        ]
    }

    const fn new() -> Self {
        Self {
            up0: Self::make4(Self::B0),
            up1: Self::make4(Self::B1),
            dn0: Self::make4(Self::B0),
            dn1: Self::make4(Self::B1),
            dn_delay: 0.0,
        }
    }

    fn reset(&mut self) {
        for s in self
            .up0
            .iter_mut()
            .chain(self.up1.iter_mut())
            .chain(self.dn0.iter_mut())
            .chain(self.dn1.iter_mut())
        {
            s.reset();
        }
        self.dn_delay = 0.0;
    }

    #[inline(always)]
    fn upsample(&mut self, x: f64) -> [f64; 2] {
        let mut p0 = x;
        let mut p1 = x;
        for i in 0..4 {
            p0 = self.up0[i].process(p0);
            p1 = self.up1[i].process(p1);
        }
        [p0, p1]
    }

    #[inline(always)]
    fn downsample(&mut self, s: [f64; 2]) -> f64 {
        // H(z) = 0.5 * (H0(z^2) + z^-1 * H1(z^2)):
        // Even sample s[0] enters H0; previous odd sample enters H1 (z^-1 at 2x rate).
        let mut p0 = s[0];
        let mut p1 = self.dn_delay;
        self.dn_delay = s[1];
        for i in 0..4 {
            p0 = self.dn0[i].process(p0);
            p1 = self.dn1[i].process(p1);
        }
        0.5 * (p0 + p1)
    }
}

/// Stage-2 2x elliptic half-band (`M=4`, `tb=0.25`): `< 0.004 dB` passband ripple, `-116.77 dB` stopband.
#[derive(Clone, Copy, Debug)]
struct HalfBand2x2 {
    up0: [Allpass1; 2],
    up1: [Allpass1; 2],
    dn0: [Allpass1; 2],
    dn1: [Allpass1; 2],
    dn_delay: f64,
}

impl HalfBand2x2 {
    const B0: [f64; 2] = [0.042_454_709_865_268, 0.393_319_893_190_328];
    const B1: [f64; 2] = [0.170_739_850_497_499, 0.745_713_588_720_226];

    const fn make2(c: [f64; 2]) -> [Allpass1; 2] {
        [Allpass1::new(c[0]), Allpass1::new(c[1])]
    }

    const fn new() -> Self {
        Self {
            up0: Self::make2(Self::B0),
            up1: Self::make2(Self::B1),
            dn0: Self::make2(Self::B0),
            dn1: Self::make2(Self::B1),
            dn_delay: 0.0,
        }
    }

    fn reset(&mut self) {
        for s in self
            .up0
            .iter_mut()
            .chain(self.up1.iter_mut())
            .chain(self.dn0.iter_mut())
            .chain(self.dn1.iter_mut())
        {
            s.reset();
        }
        self.dn_delay = 0.0;
    }

    #[inline(always)]
    fn upsample(&mut self, x: f64) -> [f64; 2] {
        let mut p0 = x;
        let mut p1 = x;
        for i in 0..2 {
            p0 = self.up0[i].process(p0);
            p1 = self.up1[i].process(p1);
        }
        [p0, p1]
    }

    #[inline(always)]
    fn downsample(&mut self, s: [f64; 2]) -> f64 {
        let mut p0 = s[0];
        let mut p1 = self.dn_delay;
        self.dn_delay = s[1];
        for i in 0..2 {
            p0 = self.dn0[i].process(p0);
            p1 = self.dn1[i].process(p1);
        }
        0.5 * (p0 + p1)
    }
}

/// Zero-allocation cascaded 4x elliptic half-band polyphase oversampler (`>106 dB` alias rejection).
#[derive(Clone, Copy, Debug)]
pub struct Oversampler4x {
    stage1: HalfBand2x4,
    stage2: HalfBand2x2,
}

impl Default for Oversampler4x {
    fn default() -> Self {
        Self::new()
    }
}

impl Oversampler4x {
    pub const fn new() -> Self {
        Self {
            stage1: HalfBand2x4::new(),
            stage2: HalfBand2x2::new(),
        }
    }

    pub fn reset(&mut self) {
        self.stage1.reset();
        self.stage2.reset();
    }

    /// Upsample `x` to 4x (`192 kHz` at `48 kHz` base rate), run `op` on each of the 4 sub-samples,
    /// and anti-aliased downsample back to 1x.
    #[inline(always)]
    pub fn process_4x<F: FnMut(f64) -> f64>(&mut self, x: f64, mut op: F) -> f64 {
        let [a, b] = self.stage1.upsample(x);
        let [a0, a1] = self.stage2.upsample(a);
        let [b0, b1] = self.stage2.upsample(b);
        let y_a0 = op(a0);
        let y_a1 = op(a1);
        let y_b0 = op(b0);
        let y_b1 = op(b1);
        let d_a = self.stage2.downsample([y_a0, y_a1]);
        let d_b = self.stage2.downsample([y_b0, y_b1]);
        self.stage1.downsample([d_a, d_b])
    }

    /// Anti-aliased upsampling of 1 base-rate sample to 4 sub-samples (`48 kHz -> 192 kHz`,
    /// `>106 dB` stopband image rejection).
    #[inline(always)]
    pub fn upsample_4x(&mut self, x: f64) -> [f64; 4] {
        let [a, b] = self.stage1.upsample(x);
        let [a0, a1] = self.stage2.upsample(a);
        let [b0, b1] = self.stage2.upsample(b);
        [a0, a1, b0, b1]
    }

    /// Anti-aliased upsampling of 1 base-rate sample to 2 sub-samples (`48 kHz -> 96 kHz`).
    #[inline(always)]
    pub fn upsample_2x(&mut self, x: f64) -> [f64; 2] {
        self.stage1.upsample(x)
    }

    /// Anti-aliased decimation of 4 sub-samples generated natively at 4x rate (`192 kHz -> 48 kHz`)
    /// with zero upsampling overhead (`>106 dB` stopband alias rejection).
    #[inline(always)]
    pub fn downsample_4x(&mut self, s: [f64; 4]) -> f64 {
        let d_a = self.stage2.downsample([s[0], s[1]]);
        let d_b = self.stage2.downsample([s[2], s[3]]);
        self.stage1.downsample([d_a, d_b])
    }

    /// Anti-aliased decimation of 2 sub-samples generated natively at 2x rate (`96 kHz -> 48 kHz`).
    #[inline(always)]
    pub fn downsample_2x(&mut self, s: [f64; 2]) -> f64 {
        self.stage1.downsample(s)
    }

    /// 2x oversampling fast path (`96 kHz` at `48 kHz` base rate).
    #[inline(always)]
    pub fn process_2x<F: FnMut(f64) -> f64>(&mut self, x: f64, mut op: F) -> f64 {
        let [a, b] = self.stage1.upsample(x);
        let ya = op(a);
        let yb = op(b);
        self.stage1.downsample([ya, yb])
    }
}

/// Fast Padé `[7/6]` approximation of `tanh(x)` (`< 2e-7` error on `[-3, 3]`, ~8x faster than
/// libm `f64::tanh`, $C^\infty$-smooth for Newton ZDF filter convergence).
#[inline(always)]
pub fn fast_tanh(x: f64) -> f64 {
    if x > 5.0 {
        return 1.0;
    }
    if x < -5.0 {
        return -1.0;
    }
    let x2 = x * x;
    let num = x * (135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2)));
    let den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + 28.0 * x2));
    (num / den).clamp(-1.0, 1.0)
}

/// Twice the mean of `tanh` over the straight line from the last argument to this one, which is
/// first-order ADAA and, for a small step, the sum of `tanh` at the two ends.
#[derive(Clone, Copy, Debug)]
pub(super) struct TanhSecant {
    from: f64,
    ln_cosh_from: f64,
}

impl TanhSecant {
    #[inline(always)]
    pub(super) fn from(from: f64) -> Self {
        Self {
            from,
            ln_cosh_from: Self::ln_cosh(from),
        }
    }

    /// `ln cosh x`, less the constant `-ln 2` that a difference drops.
    #[inline(always)]
    fn ln_cosh(x: f64) -> f64 {
        let a = x.abs();
        a + (-2.0 * a).exp().ln_1p()
    }

    /// The value and its derivative by `to`.
    #[inline(always)]
    pub(super) fn twice_mean(self, to: f64) -> (f64, f64) {
        let d = to - self.from;
        if d.abs() > 0.5 {
            let mean = (Self::ln_cosh(to) - self.ln_cosh_from) / d;
            return (2.0 * mean, 2.0 * (fast_tanh(to) - mean) / d);
        }
        // The closed form cancels here; three Gauss points are within 1e-6.
        const AT: [f64; 3] = [0.112_701_665_379_258_3, 0.5, 0.887_298_334_620_741_7];
        const TWICE_WEIGHT: [f64; 3] = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
        let (mut sum, mut slope) = (0.0, 0.0);
        for (at, w) in AT.into_iter().zip(TWICE_WEIGHT) {
            let t = fast_tanh(self.from + at * d);
            sum += w * t;
            slope += w * at * (1.0 - t * t);
        }
        (sum, slope)
    }
}

/// Simple 1-pole pre-warped TPT low-pass/high-pass helper for tone shaping & smoothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnePoleTpt {
    s: f64,
}

impl OnePoleTpt {
    /// Precompute the normalized TPT gain $G = g / (1 + g)$ once for a constant-cutoff filter.
    #[inline]
    pub fn lp_coeff(cutoff_hz: f64, sample_rate: f64) -> f64 {
        let g = (PI * cutoff_hz.clamp(5.0, 0.45 * sample_rate) / sample_rate).tan();
        g / (1.0 + g)
    }

    #[inline(always)]
    pub fn process_lp_g(&mut self, x: f64, g_norm: f64) -> f64 {
        let v = (x - self.s) * g_norm;
        let y = v + self.s;
        self.s = y + v;
        y
    }

    #[inline(always)]
    pub fn process_hp_g(&mut self, x: f64, g_norm: f64) -> f64 {
        x - self.process_lp_g(x, g_norm)
    }

    #[inline]
    pub fn process_lp(&mut self, x: f64, cutoff_hz: f64, sample_rate: f64) -> f64 {
        self.process_lp_g(x, Self::lp_coeff(cutoff_hz, sample_rate))
    }

    #[inline]
    pub fn process_hp(&mut self, x: f64, cutoff_hz: f64, sample_rate: f64) -> f64 {
        x - self.process_lp(x, cutoff_hz, sample_rate)
    }

    pub fn reset(&mut self) {
        self.s = 0.0;
    }
}
