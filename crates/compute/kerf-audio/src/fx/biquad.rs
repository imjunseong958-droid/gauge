//! Second-order filters: the equalizers, as FFmpeg's `bass`, `treble`, `equalizer`, and
//! `highpass` make them (Robert Bristow-Johnson's cookbook), run in direct form I, and the
//! K-weighting filter loudness is measured through ([`KWeighting`]).

use super::Processor;
use crate::RATE;
use std::f64::consts::PI;

/// What a biquad shapes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Shape {
    /// `bass`: a low shelf, `gain` dB below `freq`.
    LowShelf,
    /// `treble`: a high shelf.
    HighShelf,
    /// `equalizer`: a bell around `freq`.
    Peaking,
    /// `highpass` with two poles.
    Highpass,
}

/// How a biquad's width is given.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Width {
    Q(f64),
    Octaves(f64),
}

/// A biquad's coefficients, normalized by `a0`, and its state for each channel.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    /// Last two inputs and outputs of each channel.
    state: [[f64; 4]; 2],
}

impl Biquad {
    /// Take the coefficients of `shape` at `freq` Hz, `gain` dB, and `width`, keeping state.
    pub(crate) fn design(&mut self, shape: Shape, freq: f64, gain: f64, width: Width) {
        let w0 = 2.0 * std::f64::consts::PI * freq / f64::from(RATE);
        let (sin, cos) = w0.sin_cos();
        let a = 10f64.powf(gain / 40.0);
        let alpha = match width {
            Width::Q(q) => sin / (2.0 * q),
            Width::Octaves(bw) => sin * ((2f64.ln() / 2.0) * bw * w0 / sin).sinh(),
        };
        let root = a.sqrt();
        let (b0, b1, b2, a0, a1, a2) = match shape {
            Shape::LowShelf => (
                a * ((a + 1.0) - (a - 1.0) * cos + 2.0 * root * alpha),
                2.0 * a * ((a - 1.0) - (a + 1.0) * cos),
                a * ((a + 1.0) - (a - 1.0) * cos - 2.0 * root * alpha),
                (a + 1.0) + (a - 1.0) * cos + 2.0 * root * alpha,
                -2.0 * ((a - 1.0) + (a + 1.0) * cos),
                (a + 1.0) + (a - 1.0) * cos - 2.0 * root * alpha,
            ),
            Shape::HighShelf => (
                a * ((a + 1.0) + (a - 1.0) * cos + 2.0 * root * alpha),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * cos),
                a * ((a + 1.0) + (a - 1.0) * cos - 2.0 * root * alpha),
                (a + 1.0) - (a - 1.0) * cos + 2.0 * root * alpha,
                2.0 * ((a - 1.0) - (a + 1.0) * cos),
                (a + 1.0) - (a - 1.0) * cos - 2.0 * root * alpha,
            ),
            Shape::Peaking => (
                1.0 + alpha * a,
                -2.0 * cos,
                1.0 - alpha * a,
                1.0 + alpha / a,
                -2.0 * cos,
                1.0 - alpha / a,
            ),
            Shape::Highpass => (
                (1.0 + cos) / 2.0,
                -(1.0 + cos),
                (1.0 + cos) / 2.0,
                1.0 + alpha,
                -2.0 * cos,
                1.0 - alpha,
            ),
        };
        self.b0 = b0 / a0;
        self.b1 = b1 / a0;
        self.b2 = b2 / a0;
        self.a1 = a1 / a0;
        self.a2 = a2 / a0;
    }

    /// One sample of channel `channel` through the filter. What it holds back is flushed to
    /// nought once it decays past hearing ([`super::flushed`]), so silence stays cheap.
    pub(crate) fn tick(&mut self, channel: usize, x: f64) -> f64 {
        let [x1, x2, y1, y2] = self.state[channel];
        let y =
            super::flushed(self.b0 * x + self.b1 * x1 + self.b2 * x2 - self.a1 * y1 - self.a2 * y2);
        self.state[channel] = [x, x1, y, y1];
        y
    }

    /// Forget what it has heard.
    fn reset(&mut self) {
        self.state = [[0.0; 4]; 2];
    }

    pub(crate) fn run(&mut self, frames: &mut [f32]) {
        for frame in frames.as_chunks_mut::<2>().0 {
            for (channel, sample) in frame.iter_mut().enumerate() {
                *sample = self.tick(channel, f64::from(*sample)) as f32;
            }
        }
    }
}

/// `audio.eq3`: a low shelf at 250 Hz, a bell an octave wide at 1 kHz, a high shelf at 4 kHz.
/// A band whose gain is 0 all through is left out.
pub(crate) struct Eq3 {
    bands: [Option<Biquad>; 3],
}

impl Eq3 {
    pub(crate) fn new(active: [bool; 3]) -> Self {
        Self {
            bands: active.map(|on| on.then(Biquad::default)),
        }
    }
}

impl Processor for Eq3 {
    fn set(&mut self, values: &[f64]) {
        // FFmpeg's `bass` and `treble` at their width of 0.5 "Q": FFmpeg 9 designs a shelf with
        // √2 times the Q it is given (measured: its impulse responses at widths 0.3 to 2 are
        // RBJ shelves at Q = √2·w to the last bit).
        let shelf = Width::Q(0.5 * std::f64::consts::SQRT_2);
        let designs = [
            (Shape::LowShelf, 250.0, shelf),
            (Shape::Peaking, 1000.0, Width::Octaves(1.0)),
            (Shape::HighShelf, 4000.0, shelf),
        ];
        for ((band, (shape, freq, width)), gain) in self.bands.iter_mut().zip(designs).zip(values) {
            if let Some(band) = band {
                band.design(shape, freq, *gain, width);
            }
        }
    }

    fn run(&mut self, frames: &mut [f32]) {
        for band in self.bands.iter_mut().flatten() {
            band.run(frames);
        }
    }
}

/// `audio.eq`: a low cut (`highpass`, Q 0.707) and a presence bell at 3 kHz, Q 1. The low cut is
/// off at 0 Hz.
pub(crate) struct ChannelEq {
    lowcut: Option<Biquad>,
    presence: Option<Biquad>,
    /// Whether the low cut is on now.
    cutting: bool,
}

impl ChannelEq {
    pub(crate) fn new([lowcut, presence]: [bool; 2]) -> Self {
        Self {
            lowcut: lowcut.then(Biquad::default),
            presence: presence.then(Biquad::default),
            cutting: false,
        }
    }
}

impl Processor for ChannelEq {
    fn set(&mut self, values: &[f64]) {
        let (lowcut, presence) = (values[0], values[1]);
        let cutting = lowcut > 0.0;
        if let Some(filter) = &mut self.lowcut {
            // A low cut turned back on starts afresh, as one put in the chain then would,
            // not from what it held when it was turned off.
            if cutting && !self.cutting {
                filter.reset();
            }
            if cutting {
                filter.design(Shape::Highpass, lowcut, 0.0, Width::Q(0.707));
            }
        }
        self.cutting = cutting;
        if let Some(filter) = &mut self.presence {
            filter.design(Shape::Peaking, 3000.0, presence, Width::Q(1.0));
        }
    }

    fn run(&mut self, frames: &mut [f32]) {
        if let Some(filter) = &mut self.lowcut
            && self.cutting
        {
            filter.run(frames);
        }
        if let Some(filter) = &mut self.presence {
            filter.run(frames);
        }
    }
}

/// `audio.passive_eq`: a programme equalizer of the Pultec's kind, solved as its circuit.
///
/// Coils, capacitors and resistors that can only take away, and gain that makes up what they lose
/// when flat. From the input a potentiometer leads to the low cut (a resistor bridged by a
/// capacitor) and to the output, which the low boost loads (a resistor, then another bridged by
/// a capacitor) and the high cut (a resistor and a capacitor). The high boost is a coil and a
/// capacitor from the potentiometer's tap to the output. All are one network, so they lean on
/// each other: boosting and cutting the lows together lifts the bottom and dips above it.
///
/// The arrangement is the classic one; the values are chosen here for the asked decibels, not
/// read from a Pultec, and its valve amplifier is left out.
pub(crate) struct PassiveEq {
    /// What the state (the capacitors' voltages and the coil's current) becomes, and what the
    /// sum of the last two inputs adds.
    keeps: [[f64; 5]; 5],
    takes: [f64; 5],
    reads: ([f64; 5], f64),
    state: [([f64; 5], f64); 2],
}

/// Ohms: the potentiometer, the output's load, and what stands for none at all.
const POT: f64 = 10_000.0;
const LOAD: f64 = 1_000.0;
const WIRE: f64 = 2.0;
/// Ohms of the high boost's coil and capacitor where they cancel.
const COIL: f64 = 3_000.0;

impl PassiveEq {
    pub(crate) fn new() -> Self {
        Self {
            keeps: [[0.0; 5]; 5],
            takes: [0.0; 5],
            reads: ([0.0; 5], 0.0),
            state: [([0.0; 5], 0.0); 2],
        }
    }

    /// Gain where the high boost's coil and capacitor cancel, with the tap `share` of the way up
    /// and `width` ohms in series, against flat.
    fn lifted(share: f64, width: f64) -> f64 {
        let leg = POT * share * (1.0 - share) + width;
        // `i·leg = share·(1 − y)` and `(1 − y)/POT + share·i = y/LOAD`.
        let feed = 1.0 / POT + share * share / leg;
        feed / (feed + 1.0 / LOAD) * (POT + LOAD) / LOAD
    }
}

impl Processor for PassiveEq {
    fn set(&mut self, values: &[f64]) {
        let step = 1.0 / f64::from(RATE);
        let times = |db: f64, most: f64| 10f64.powf(db.clamp(0.0, most) / 20.0);
        // The frequency that the bilinear step will put at `hz`.
        let warped = |hz: f64| 2.0 / step * (std::f64::consts::PI * hz * step).tan();
        let low = std::f64::consts::TAU * values[0].clamp(20.0, 200.0);
        let boost = times(values[1], 14.0);
        let cut = times(values[2], 18.0);
        let high = warped(values[3].clamp(3_000.0, 16_000.0));
        let peak = times(values[4], 18.0);
        let width = 300.0 + 2_200.0 * values[5].clamp(0.0, 1.0);
        let shelf = times(values[6], 16.0);
        let shelf_at = warped(values[7].clamp(5_000.0, 20_000.0));

        let low_cut = ((POT + LOAD) * (cut - 1.0)).max(WIRE);
        let under = boost * LOAD / (POT + LOAD);
        let low_boost = (POT * under / (1.0 - under) - LOAD).max(WIRE);
        // The tap that lifts as asked, or as far as this width goes.
        let (mut share, mut top) = (0.0, 1.0);
        for _ in 0..40 {
            let middle = 0.5 * (share + top);
            if Self::lifted(middle, width) < peak {
                share = middle;
            } else {
                top = middle;
            }
        }
        let flat = POT * LOAD / (POT + LOAD);
        let shelf_leg = (shelf - 1.0) / flat;
        // Set in well over the frequency they are named by, so that it gets most of what is asked;
        // the cut an octave over the boost, which is what makes the two overlap.
        let c_boost = 1.0 / (3.5 * low * LOAD);
        let c_cut = 1.0 / (7.0 * low * (POT + LOAD));
        let (coil, c_high) = (COIL / high, 1.0 / (COIL * high));
        let c_shelf = 1.0 / (flat * shelf_at);

        // The state is the cut's voltage, the boost's, the coil's current, its capacitor's
        // voltage and the shelf's. The output is where the currents into it cancel.
        let meets = 1.0 / POT + 1.0 / LOAD + shelf_leg;
        let reads = [-1.0 / POT, 1.0 / LOAD, share, 0.0, shelf_leg].map(|part| part / meets);
        let fed = 1.0 / POT / meets;
        // Each row is `a·y + b·input + own·state`, over what stores it.
        let leg = POT * share * (1.0 - share) + width;
        let rows = [
            (
                -1.0 / POT,
                1.0 / POT,
                [-1.0 / POT - 1.0 / low_cut, 0.0, share - 1.0, 0.0, 0.0],
                c_cut,
            ),
            (
                1.0 / LOAD,
                0.0,
                [0.0, -1.0 / LOAD - 1.0 / low_boost, 0.0, 0.0, 0.0],
                c_boost,
            ),
            (-share, share, [1.0 - share, 0.0, -leg, -1.0, 0.0], coil),
            (0.0, 0.0, [0.0, 0.0, 1.0, 0.0, 0.0], c_high),
            (shelf_leg, 0.0, [0.0, 0.0, 0.0, 0.0, -shelf_leg], c_shelf),
        ];
        // `(1 − hA/2) next = (1 + hA/2) state + hB/2 (input + last)`, by elimination.
        let mut system = [[0.0; 11]; 5];
        for (i, (with_out, with_in, own, stores)) in rows.into_iter().enumerate() {
            let half = 0.5 * step / stores;
            for j in 0..5 {
                let a = half * (with_out * reads[j] + own[j]);
                let same = f64::from(u8::from(i == j));
                system[i][j] = same - a;
                system[i][5 + j] = same + a;
            }
            system[i][10] = half * (with_out * fed + with_in);
        }
        for i in 0..5 {
            // The network only loses energy, so no pivot comes near nought.
            let pivot = system[i];
            for (j, row) in system.iter_mut().enumerate() {
                let by = if i == j {
                    1.0 - 1.0 / pivot[i]
                } else {
                    row[i] / pivot[i]
                };
                for (value, with) in row.iter_mut().zip(pivot) {
                    *value -= by * with;
                }
            }
        }
        for (i, row) in system.iter().enumerate() {
            self.keeps[i].copy_from_slice(&row[5..10]);
            self.takes[i] = row[10];
        }
        let makeup = (POT + LOAD) / LOAD;
        self.reads = (reads.map(|part| part * makeup), fed * makeup);
    }

    fn run(&mut self, frames: &mut [f32]) {
        for frame in frames.as_chunks_mut::<2>().0 {
            for (sample, (state, last)) in frame.iter_mut().zip(&mut self.state) {
                let x = f64::from(*sample);
                let mut next = self.takes.map(|part| part * (x + *last));
                for (value, row) in next.iter_mut().zip(&self.keeps) {
                    *value += row.iter().zip(&*state).map(|(a, b)| a * b).sum::<f64>();
                    *value = super::flushed(*value);
                }
                (*state, *last) = (next, x);
                let (reads, fed) = &self.reads;
                *sample =
                    (fed * x + reads.iter().zip(next).map(|(a, b)| a * b).sum::<f64>()) as f32;
            }
        }
    }
}

/// One second-order section of [`KWeighting`], for one channel, in transposed direct form II.
///
/// Not a [`Biquad`], which is direct form I and flushes what it holds: the two forms round
/// differently, so one type for both would change the last bits of what the equalizers or
/// this filter put out.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Section {
    /// b0, b1, b2.
    b: [f64; 3],
    /// a1, a2, with a0 normalised to 1.
    a: [f64; 2],
    state: [f64; 2],
}

impl Section {
    fn new(b: [f64; 3], a: [f64; 2]) -> Self {
        Self {
            b,
            a,
            state: [0.0; 2],
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.state[0];
        self.state[0] = self.b[1] * x - self.a[0] * y + self.state[1];
        self.state[1] = self.b[2] * x - self.a[1] * y;
        y
    }

    /// The magnitude of the section's response at `frequency` Hz.
    #[cfg(test)]
    fn magnitude(&self, frequency: f64, rate: f64) -> f64 {
        let w = 2.0 * PI * frequency / rate;
        // H(z) at z = e^{jw}, with z^-1 = cos w - j sin w.
        let (c1, s1) = (w.cos(), -w.sin());
        let (c2, s2) = ((2.0 * w).cos(), -(2.0 * w).sin());
        let num = (
            self.b[0] + self.b[1] * c1 + self.b[2] * c2,
            self.b[1] * s1 + self.b[2] * s2,
        );
        let den = (
            1.0 + self.a[0] * c1 + self.a[1] * c2,
            self.a[0] * s1 + self.a[1] * s2,
        );
        (num.0.hypot(num.1)) / (den.0.hypot(den.1))
    }

    #[cfg(test)]
    fn coefficients(&self) -> ([f64; 3], [f64; 2]) {
        (self.b, self.a)
    }
}

/// The BS.1770-4 K-weighting filter for one channel. Loudness in LUFS is `-0.691 + 10 log10`
/// of the mean square of what it puts out, summed over the channels.
///
/// BS.1770 tabulates the coefficients at 48 kHz only. These come from the
/// analogue prototypes those coefficients were designed from (as libebur128
/// derives them), so other rates get the same curve; at 48 kHz they match
/// the tables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KWeighting {
    shelf: Section,
    highpass: Section,
}

impl KWeighting {
    /// The filter for a channel sampled `rate` times a second, holding nothing yet.
    pub fn new(rate: u32) -> Self {
        let rate = f64::from(rate.max(1));
        // Stage 1: the high shelf that models the head.
        let f0 = 1_681.974_450_955_533;
        let gain = 3.999_843_853_973_347;
        let q = 0.707_175_236_955_419_6;
        let k = (PI * f0 / rate).tan();
        let vh = 10f64.powf(gain / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0 = 1.0 + k / q + k * k;
        let shelf = Section::new(
            [
                (vh + vb * k / q + k * k) / a0,
                2.0 * (k * k - vh) / a0,
                (vh - vb * k / q + k * k) / a0,
            ],
            [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        );
        // Stage 2: the revised low-frequency B-curve high-pass.
        let f0 = 38.135_470_876_024_44;
        let q = 0.500_327_037_323_877_3;
        let k = (PI * f0 / rate).tan();
        let a0 = 1.0 + k / q + k * k;
        let highpass = Section::new(
            [1.0, -2.0, 1.0],
            [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        );
        Self { shelf, highpass }
    }

    /// The channel's next sample, weighted.
    pub fn process(&mut self, x: f64) -> f64 {
        self.highpass.process(self.shelf.process(x))
    }

    /// The filter's gain at `frequency` Hz, in dB.
    #[cfg(test)]
    fn gain_db(&self, frequency: f64, rate: u32) -> f64 {
        let rate = f64::from(rate);
        20.0 * (self.shelf.magnitude(frequency, rate) * self.highpass.magnitude(frequency, rate))
            .log10()
    }
}

#[cfg(test)]
mod tests {
    use super::KWeighting;

    fn close(actual: f64, expected: f64, tolerance: f64) -> bool {
        (actual - expected).abs() <= tolerance
    }

    #[test]
    fn k_weighting_matches_the_bs1770_tables_at_48_khz() {
        let filter = KWeighting::new(48_000);
        let (b, a) = filter.shelf.coefficients();
        let expected_b = [
            1.535_124_859_586_97,
            -2.691_696_189_406_38,
            1.198_392_810_852_85,
        ];
        let expected_a = [-1.690_659_293_182_41, 0.732_480_774_215_85];
        for (actual, expected) in b.iter().zip(expected_b).chain(a.iter().zip(expected_a)) {
            assert!(
                close(*actual, expected, 1e-8),
                "{actual} against {expected}"
            );
        }
        let (b, a) = filter.highpass.coefficients();
        assert_eq!(b, [1.0, -2.0, 1.0]);
        let expected_a = [-1.990_047_454_833_98, 0.990_072_250_366_21];
        for (actual, expected) in a.iter().zip(expected_a) {
            assert!(
                close(*actual, expected, 1e-8),
                "{actual} against {expected}"
            );
        }
    }

    #[test]
    fn k_weighting_has_the_bs1770_response() {
        for rate in [44_100, 48_000, 96_000] {
            let filter = KWeighting::new(rate);
            // The −0.691 in the loudness formula takes out the filter's gain
            // at 997 Hz, so a 997 Hz tone reads its own level.
            let at_1k = filter.gain_db(997.0, rate);
            assert!(
                close(at_1k - 0.691, 0.0, 0.1),
                "{rate} Hz: {at_1k} dB at 1 kHz"
            );
            // The head's high shelf: about +4 dB well above 2 kHz. At 2 kHz
            // the curve is still on its way up: the BS.1770 48 kHz filters
            // give +3.07 dB there, not the shelf's +4.
            let shelf = filter.gain_db(10_000.0, rate);
            assert!(close(shelf, 4.0, 0.3), "{rate} Hz: {shelf} dB at 10 kHz");
            let at_2k = filter.gain_db(2_000.0, rate);
            assert!(close(at_2k, 3.07, 0.1), "{rate} Hz: {at_2k} dB at 2 kHz");
            assert!(
                at_1k < at_2k && at_2k < shelf,
                "{rate} Hz: {at_2k} dB at 2 kHz"
            );
            // The RLB high-pass cuts the lows.
            let low = filter.gain_db(20.0, rate);
            assert!(low < -10.0, "{rate} Hz: {low} dB at 20 Hz");
        }
    }
}
