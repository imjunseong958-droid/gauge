//! Minimal continuous-time DSP primitives for Gauge's unified 5-Atom Exterior-GENERIC
//! acoustics kernel (`gauge-sim::acoustics`):
//! - Deterministic SplitMix64 PRNG (`Rng`), 3-pole `PinkNoise`, exact Gillespie `OuDrift`.
//! - 1-pole pre-warped TPT filter (`OnePoleTpt`) and 2nd-order Butterworth SVF (`TptButterworth2`)
//!   for in-phase LR4 3-band acoustic crossovers.
//! - Cascaded elliptic half-band polyphase IIR 4x oversampler (`Oversampler4x`).
//! - Power-of-two cubic fractional delay line (`FractionalDelayLine` / `read_cubic`).

use std::f64::consts::{PI, SQRT_2, TAU};

/// Deterministic SplitMix64 PRNG for bit-reproducible acoustic turbulence and noise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// Paul Kellet 3-pole pink noise filter (`-3 dB/oct` analog/aeroacoustic floor).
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

/// Exact discrete transition for the Ornstein–Uhlenbeck SDE (Gillespie 1996).
#[derive(Clone, Copy, Debug)]
pub struct OuDrift {
    value: f64,
    decay: f64,
    noise_scale: f64,
    rng: Rng,
}

impl OuDrift {
    pub fn new(theta_hz: f64, sigma: f64, dt_sec: f64, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let theta = theta_hz.max(1e-4);
        let decay = (-theta * dt_sec.max(1e-9)).exp();
        let noise_scale = sigma.abs() * (1.0 - decay * decay).max(0.0).sqrt();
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

#[derive(Clone, Copy, Debug)]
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

    #[inline(always)]
    pub fn process_4x<F: FnMut(f64) -> f64>(&mut self, x: f64, mut op: F) -> f64 {
        let [a, b] = self.stage1.upsample(x);
        let [a0, a1] = self.stage2.upsample(a);
        let [b0, b1] = self.stage2.upsample(b);
        let d_a = self.stage2.downsample([op(a0), op(a1)]);
        let d_b = self.stage2.downsample([op(b0), op(b1)]);
        self.stage1.downsample([d_a, d_b])
    }

    #[inline(always)]
    pub fn upsample_4x(&mut self, x: f64) -> [f64; 4] {
        let [a, b] = self.stage1.upsample(x);
        let [a0, a1] = self.stage2.upsample(a);
        let [b0, b1] = self.stage2.upsample(b);
        [a0, a1, b0, b1]
    }

    #[inline(always)]
    pub fn upsample_2x(&mut self, x: f64) -> [f64; 2] {
        self.stage1.upsample(x)
    }

    #[inline(always)]
    pub fn downsample_4x(&mut self, s: [f64; 4]) -> f64 {
        let d_a = self.stage2.downsample([s[0], s[1]]);
        let d_b = self.stage2.downsample([s[2], s[3]]);
        self.stage1.downsample([d_a, d_b])
    }

    #[inline(always)]
    pub fn downsample_2x(&mut self, s: [f64; 2]) -> f64 {
        self.stage1.downsample(s)
    }

    #[inline(always)]
    pub fn process_2x<F: FnMut(f64) -> f64>(&mut self, x: f64, mut op: F) -> f64 {
        let [a, b] = self.stage1.upsample(x);
        self.stage1.downsample([op(a), op(b)])
    }
}

/// 1-pole pre-warped TPT low-pass/high-pass filter (`|H(e^jw)| <= 1` strictly passive).
#[derive(Clone, Copy, Debug, Default)]
pub struct OnePoleTpt {
    s: f64,
}

impl OnePoleTpt {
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

/// 2nd-order TPT Butterworth SVF (`Q = 1/sqrt(2)`); cascading two yields exact in-phase LR4.
#[derive(Clone, Copy, Debug, Default)]
pub struct TptButterworth2 {
    ic1: f64,
    ic2: f64,
}

impl TptButterworth2 {
    #[inline]
    pub fn step(&mut self, x: f64, g: f64) -> (f64, f64) {
        let a1 = 1.0 / (1.0 + g * (g + SQRT_2));
        let a2 = g * a1;
        let a3 = g * a2;
        let v3 = x - self.ic2;
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        let hp = x - SQRT_2 * v1 - v2;
        (v2, hp)
    }

    pub fn reset(&mut self) {
        self.ic1 = 0.0;
        self.ic2 = 0.0;
    }
}

/// 4-point Catmull–Rom cubic fractional delay readout from a power-of-two ring buffer.
#[inline(always)]
pub fn read_cubic(buf: &[f64], mask: usize, write_idx: usize, delay_samples: f64) -> f64 {
    let d = delay_samples.clamp(1.0, (mask - 3) as f64);
    let d_int = d.floor() as usize;
    let frac = d - d_int as f64;
    let i0 = write_idx.wrapping_sub(1 + d_int) & mask;
    let im1 = (i0 + 1) & mask;
    let i1 = i0.wrapping_sub(1) & mask;
    let i2 = i0.wrapping_sub(2) & mask;
    let y0 = buf[im1];
    let y1 = buf[i0];
    let y2 = buf[i1];
    let y3 = buf[i2];
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * frac + c2) * frac + c1) * frac + c0
}

/// Power-of-two ring buffer with causal 4-point Catmull–Rom cubic fractional delay readout.
#[derive(Clone, Debug)]
pub struct FractionalDelayLine {
    buf: Vec<f64>,
    mask: usize,
    write_idx: usize,
    pub max_delay: f64,
}

impl FractionalDelayLine {
    pub fn new(min_samples: usize) -> Self {
        let cap = (min_samples + 8).next_power_of_two().max(16);
        Self {
            buf: vec![0.0; cap],
            mask: cap - 1,
            write_idx: 0,
            max_delay: (cap - 4) as f64,
        }
    }

    #[inline]
    pub fn push(&mut self, x: f64) {
        self.buf[self.write_idx] = x;
        self.write_idx = (self.write_idx + 1) & self.mask;
    }

    #[inline]
    pub fn read(&self, delay_samples: f64) -> f64 {
        let d = delay_samples.clamp(0.0, self.max_delay);
        let d_int = d.floor() as usize;
        let frac = d - (d_int as f64);
        let i0 = self.write_idx.wrapping_sub(1 + d_int) & self.mask;
        if frac < 1e-9 {
            return self.buf[i0];
        }
        let i1 = i0.wrapping_sub(1) & self.mask;
        if d_int == 0 {
            let y0 = self.buf[i0];
            let y1 = self.buf[i1];
            return y0 + frac * (y1 - y0);
        }
        let im1 = (i0 + 1) & self.mask;
        let i2 = i0.wrapping_sub(2) & self.mask;
        let (ym1, y0, y1, y2) = (self.buf[im1], self.buf[i0], self.buf[i1], self.buf[i2]);
        let c0 = y0;
        let c1 = 0.5 * (y1 - ym1);
        let c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        let c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        ((c3 * frac + c2) * frac + c1) * frac + c0
    }

    #[inline]
    pub fn read_int(&self, delay_samples: usize) -> f64 {
        let d = delay_samples.min(self.max_delay as usize);
        let i0 = self.write_idx.wrapping_sub(1 + d) & self.mask;
        self.buf[i0]
    }

    pub fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write_idx = 0;
    }
}
