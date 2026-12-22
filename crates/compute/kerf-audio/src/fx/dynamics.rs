//! Effects whose gain follows the sound: the compressor, the gate, the limiter and the de-esser,
//! FFmpeg's `acompressor`, `agate`, `alimiter` and `deesser`, and the compressor's two models of
//! studio hardware.

use super::Processor;
use crate::synth::{DcBlocker, Oversampler4x};
use crate::{CHANNELS, RATE};

/// FFmpeg's attack and release coefficients for a time in milliseconds.
fn coefficient(ms: f64) -> f64 {
    (1.0 / (ms * f64::from(RATE) / 4000.0)).min(1.0)
}

/// The cubic Hermite through `(x0, p0)` and `(x1, p1)` with slopes `m0` and `m1`, at `x`.
fn hermite(x: f64, x0: f64, x1: f64, p0: f64, p1: f64, m0: f64, m1: f64) -> f64 {
    let width = x1 - x0;
    let t = (x - x0) / width;
    let (m0, m1) = (m0 * width, m1 * width);
    let (t2, t3) = (t * t, t * t * t);
    let ct0 = p0;
    let ct1 = m0;
    let ct2 = -3.0 * p0 - 2.0 * m0 + 3.0 * p1 - m1;
    let ct3 = 2.0 * p0 + m0 - 2.0 * p1 + m1;
    ct3 * t3 + ct2 * t2 + ct1 * t + ct0
}

/// The mean square of a stereo frame, as the detectors of FFmpeg's dynamics hear it with their
/// channels linked by their average and detection by RMS.
fn detected(left: f64, right: f64) -> f64 {
    let level = (left.abs() + right.abs()) / 2.0;
    level * level
}

/// The knee FFmpeg's compressor and gate soften their threshold over: 9 dB.
const KNEE: f64 = 2.828_43;

/// `audio.compressor`, as FFmpeg's `acompressor` with RMS detection, linked channels, and a
/// 9 dB soft knee: what rises over the threshold is brought down by the ratio.
#[derive(Default)]
pub(crate) struct Compressor {
    threshold: f64,
    ratio: f64,
    makeup: f64,
    attack: f64,
    release: f64,
    /// The detector's level, a mean square.
    slope: f64,
}

impl Processor for Compressor {
    fn set(&mut self, values: &[f64]) {
        let level = |db: f64| 10f64.powf(db / 20.0);
        self.threshold = level(values[0].clamp(-60.0, 0.0));
        self.ratio = values[1].clamp(1.0, 20.0);
        self.attack = coefficient(values[2].clamp(0.5, 500.0));
        self.release = coefficient(values[3].clamp(10.0, 2000.0));
        self.makeup = level(values[4].clamp(0.0, 24.0));
    }

    fn run(&mut self, frames: &mut [f32]) {
        let thres = self.threshold.ln();
        let knee_start = (self.threshold / KNEE.sqrt()).ln();
        let knee_stop = (self.threshold * KNEE.sqrt()).ln();
        let lin_knee_start = self.threshold / KNEE.sqrt();
        let detect_at = lin_knee_start * lin_knee_start;
        let compressed_knee_stop = (knee_stop - thres) / self.ratio + thres;
        for frame in frames.as_chunks_mut::<2>().0 {
            let (left, right) = (f64::from(frame[0]), f64::from(frame[1]));
            let level = detected(left, right);
            let coefficient = if level > self.slope {
                self.attack
            } else {
                self.release
            };
            self.slope = super::flushed(self.slope + (level - self.slope) * coefficient);
            let mut gain = 1.0;
            if self.slope > 0.0 && self.slope > detect_at {
                let slope = self.slope.ln() * 0.5;
                let mut out = (slope - thres) / self.ratio + thres;
                if KNEE > 1.0 && slope < knee_stop {
                    out = hermite(
                        slope,
                        knee_start,
                        knee_stop,
                        knee_start,
                        compressed_knee_stop,
                        1.0,
                        1.0 / self.ratio,
                    );
                }
                gain = (out - slope).exp();
            }
            let factor = gain * self.makeup;
            frame[0] = (left * factor) as f32;
            frame[1] = (right * factor) as f32;
        }
    }
}

/// What a side chain asks of a gain cell `1 / (1 + c)` from the `level` that came out of it: the
/// `c` at which what comes out rises one decibel for `ratio` going in, once over the threshold.
fn asked(level: f64, threshold: f64, ratio: f64) -> f64 {
    if level > threshold {
        ((level / threshold).powf(ratio - 1.0) - 1.0).min(1e6)
    } else {
        0.0
    }
}

/// `audio.compressor` with `model=opto`: a leveller of the LA-2A's kind.
///
/// Its output lights a panel, and a photocell under the light shunts its input. The cell's
/// conductance is its free charge, which recombines quickly but also falls into traps that let
/// go slowly. So half of the reduction is gone in about 60 ms, and the rest takes longer the
/// longer it was held, up to some 3 s; attack and release are the cell's, not settings. The
/// rates were chosen to meet the published 10 ms, 60 ms and 0.5 to 5 s.
#[derive(Default)]
pub(crate) struct Opto {
    threshold: f64,
    ratio: f64,
    makeup: f64,
    /// The panel's brightness, a mean square of what came out.
    light: f64,
    conductance: f64,
    /// The charge in each kind of trap.
    trapped: [f64; 2],
}

impl Opto {
    /// Seconds the panel takes to follow, and the free charge to recombine.
    const PANEL: f64 = 0.007;
    const RECOMBINES: f64 = 0.05;
    /// How much each kind of trap holds, and its rates of capture and release, per second.
    const TRAPS: [(f64, f64, f64); 2] = [(6.0, 1.0, 2.0), (16.0, 0.1, 0.4)];
    /// As bright as the panel gets: 40 dB of reduction.
    const BRIGHTEST: f64 = 100.0;
}

impl Processor for Opto {
    fn set(&mut self, values: &[f64]) {
        self.threshold = 10f64.powf(values[0].clamp(-60.0, 0.0) / 20.0);
        self.ratio = values[1].clamp(1.0, 20.0);
        self.makeup = 10f64.powf(values[4].clamp(0.0, 24.0) / 20.0);
    }

    fn run(&mut self, frames: &mut [f32]) {
        let step = 1.0 / f64::from(RATE);
        let follow = 1.0 - (-step / Self::PANEL).exp();
        for frame in frames.as_chunks_mut::<2>().0 {
            let gain = 1.0 / (1.0 + self.conductance);
            let (left, right) = (f64::from(frame[0]) * gain, f64::from(frame[1]) * gain);
            self.light = super::flushed(self.light + (detected(left, right) - self.light) * follow);
            let lit = asked(self.light.sqrt(), self.threshold, self.ratio).min(Self::BRIGHTEST);
            // Each charge implicit in its own loss, so none can fall below nothing.
            let mut gained = lit / Self::RECOMBINES;
            let mut lost = 1.0 / Self::RECOMBINES;
            for (held, (room, capture, release)) in self.trapped.iter().zip(Self::TRAPS) {
                gained += release * held;
                lost += capture * (room - held);
            }
            self.conductance =
                super::flushed((self.conductance + step * gained) / (1.0 + step * lost));
            for (held, (room, capture, release)) in self.trapped.iter_mut().zip(Self::TRAPS) {
                let caught = capture * self.conductance;
                *held = super::flushed(
                    (*held + step * caught * room) / (1.0 + step * (caught + release)),
                );
            }
            frame[0] = (left * self.makeup) as f32;
            frame[1] = (right * self.makeup) as f32;
        }
    }
}

/// `audio.compressor` with `model=fet`: a peak limiter of the 1176's kind.
///
/// A field-effect transistor shunts the input, and a rectifier on the output drives it, charging
/// in `attack_ms` (from 0.02) and letting go in `release_ms`. Because it listens to its own
/// output, and catches peaks in less than a sample, each step is solved with the gain it leads
/// to, at four times the rate. The transistor's resistance bends a little with the voltage
/// across it: a second harmonic that comes with the reduction.
pub(crate) struct Fet {
    threshold: f64,
    ratio: f64,
    makeup: f64,
    /// Share of the way charged, and let go, in a step.
    attack: f64,
    release: f64,
    /// One more than the transistor's conductance: what the input is divided by.
    divides: f64,
    up: [Oversampler4x; 2],
    down: [Oversampler4x; 2],
    dc: [DcBlocker; 2],
}

impl Default for Fet {
    fn default() -> Self {
        Self {
            threshold: 1.0,
            ratio: 1.0,
            makeup: 1.0,
            attack: 0.0,
            release: 0.0,
            divides: 1.0,
            up: [Oversampler4x::new(); 2],
            down: [Oversampler4x::new(); 2],
            dc: [DcBlocker::new(f64::from(RATE)); 2],
        }
    }
}

impl Fet {
    /// How much the transistor's conductance changes with the voltage across it, per full scale.
    const BEND: f64 = 0.035;

    /// The next divider for a frame whose louder side is `peak`.
    fn next(&self, peak: f64) -> f64 {
        let released = (self.divides + self.release) / (1.0 + self.release);
        if peak <= self.threshold * released {
            return released;
        }
        // Charging, `total·z − kept − pull·z⁻ⁿ = 0`, which rises and is concave in `z`: from
        // under its root, Newton's steps climb to it and never pass it.
        let n = self.ratio - 1.0;
        let total = 1.0 + self.attack + self.release;
        let kept = self.divides + self.release;
        let over = (peak / self.threshold).ln();
        let bound = ((self.attack / total).ln() + n * over) / self.ratio;
        let mut z = released.max(bound.exp());
        for _ in 0..12 {
            let pull = self.attack * (n * (over - z.ln())).exp();
            let step = (kept + pull - total * z) / (total + n * pull / z);
            z += step;
            if step.abs() < 1e-9 * z {
                break;
            }
        }
        z.max(released)
    }
}

impl Processor for Fet {
    fn set(&mut self, values: &[f64]) {
        let step = 1.0 / (4.0 * f64::from(RATE));
        // A tone's peak is 3 dB over the mean square the other models go by.
        self.threshold = 10f64.powf(values[0].clamp(-60.0, 0.0) / 20.0) * std::f64::consts::SQRT_2;
        self.ratio = values[1].clamp(1.0, 20.0);
        self.attack = step / (values[2].clamp(0.02, 500.0) / 1000.0);
        self.release = step / (values[3].clamp(10.0, 2000.0) / 1000.0);
        self.makeup = 10f64.powf(values[4].clamp(0.0, 24.0) / 20.0);
    }

    fn run(&mut self, frames: &mut [f32]) {
        for frame in frames.as_chunks_mut::<2>().0 {
            let mut fine = [[0.0f64; 4]; 2];
            for (c, fine) in fine.iter_mut().enumerate() {
                let mut at = 0;
                self.up[c].process_4x(f64::from(frame[c]), |x| {
                    fine[at] = x;
                    at += 1;
                    0.0
                });
            }
            for i in 0..4 {
                let peak = fine[0][i].abs().max(fine[1][i].abs());
                self.divides = self.next(peak);
                let across = 1.0 / self.divides;
                for side in &mut fine {
                    let out = side[i] * across;
                    side[i] = out * (1.0 + Self::BEND * (1.0 - across) * out);
                }
            }
            for (c, fine) in fine.into_iter().enumerate() {
                let out = self.dc[c].process(self.down[c].downsample_4x(fine));
                frame[c] = (super::flushed(out) * self.makeup) as f32;
            }
        }
    }
}

/// `audio.gate`, as FFmpeg's `agate` with RMS detection, linked channels, a 9 dB soft knee, and
/// its range: what falls under the threshold is brought down by the ratio, by at most 24 dB.
#[derive(Default)]
pub(crate) struct Gate {
    threshold: f64,
    ratio: f64,
    attack: f64,
    release: f64,
    slope: f64,
}

/// How far FFmpeg's gate brings a sound down at most.
const RANGE: f64 = 0.061_25;

impl Processor for Gate {
    fn set(&mut self, values: &[f64]) {
        self.threshold = 10f64.powf(values[0].clamp(-80.0, 0.0) / 20.0);
        self.ratio = values[1].clamp(1.0, 20.0);
        self.attack = coefficient(values[2].clamp(0.5, 500.0));
        self.release = coefficient(values[3].clamp(10.0, 2000.0));
    }

    fn run(&mut self, frames: &mut [f32]) {
        let threshold = self.threshold * self.threshold;
        let lin_knee_stop = threshold * KNEE.sqrt();
        let lin_knee_start = threshold / KNEE.sqrt();
        let thres = threshold.ln();
        let (knee_start, knee_stop) = (lin_knee_start.ln(), lin_knee_stop.ln());
        for frame in frames.as_chunks_mut::<2>().0 {
            let (left, right) = (f64::from(frame[0]), f64::from(frame[1]));
            let level = detected(left, right);
            let coefficient = if level > self.slope {
                self.attack
            } else {
                self.release
            };
            self.slope = super::flushed(self.slope + (level - self.slope) * coefficient);
            let mut gain = 1.0;
            if self.slope > 0.0 && self.slope < lin_knee_stop {
                let slope = self.slope.ln();
                let mut out = (slope - thres) * self.ratio + thres;
                if KNEE > 1.0 && slope > knee_start {
                    out = hermite(
                        slope,
                        knee_start,
                        knee_stop,
                        (knee_start - thres) * self.ratio + thres,
                        knee_stop,
                        self.ratio,
                        1.0,
                    );
                }
                gain = (out - slope).exp().max(RANGE);
            }
            frame[0] = (left * gain) as f32;
            frame[1] = (right * gain) as f32;
        }
    }
}

/// Frames `alimiter` holds a sample before it goes out (its 5 ms attack is a buffer of 240), which
/// it makes up for with `latency=true` by dropping that many from its start.
const HELD: usize = (RATE as usize) / 200 - 1;

/// `audio.limiter`: FFmpeg's `alimiter` as kerf lowers it (a 5 ms attack, no auto-release, no
/// auto-level, its look-ahead made up for), sample for sample.
///
/// Each frame goes into a ring of 240 and comes out of it 239 frames later times a gain `att`
/// that moves by `delta` every frame. A frame over the limit going in sets `delta` to reach
/// `limit / peak` by the time it comes out, or queues where the gain must turn next; a frame
/// coming out that a turn was queued for sets the gain to what it needs and `delta` to the
/// release, `(1 - att) / (rate · release)` from the gain when it went in. What comes out is
/// clipped to the limit.
pub(crate) struct Limiter {
    limit: f64,
    /// In seconds.
    release: f64,
    /// Interleaved frames: `size` values, `CHANNELS` to a frame.
    buffer: Vec<f64>,
    size: usize,
    pos: usize,
    nextpos: Vec<i64>,
    nextdelta: Vec<f64>,
    nextiter: usize,
    /// A C `int` in FFmpeg, which a stale turn can take below nought.
    nextlen: i64,
    att: f64,
    delta: f64,
}

impl Limiter {
    pub(crate) fn new() -> Self {
        let size = (HELD + 1) * CHANNELS;
        // FFmpeg allocates its queues 100 ms long, and indexes them modulo `size`.
        let queued = RATE as usize * CHANNELS / 10 + CHANNELS;
        Self {
            limit: 1.0,
            release: 0.05,
            buffer: vec![0.0; queued],
            size,
            pos: 0,
            nextpos: vec![-1; queued],
            nextdelta: vec![0.0; queued],
            nextiter: 0,
            nextlen: 0,
            att: 1.0,
            delta: 0.0,
        }
    }

    fn peak_at(&self, at: usize) -> f64 {
        (0..CHANNELS).fold(0.0, |peak: f64, c| peak.max(self.buffer[at + c].abs()))
    }
}

impl Processor for Limiter {
    fn set(&mut self, values: &[f64]) {
        self.limit = 10f64.powf(values[0].clamp(-24.0, 0.0) / 20.0);
        self.release = values[1].clamp(1.0, 8000.0) / 1000.0;
    }

    fn latency(&self) -> usize {
        HELD
    }

    fn run(&mut self, frames: &mut [f32]) {
        let (size, channels, rate) = (self.size, CHANNELS, f64::from(RATE));
        let limit = self.limit;
        for frame in frames.as_chunks_mut::<2>().0 {
            let mut peak: f64 = 0.0;
            for c in 0..channels {
                let sample = f64::from(frame[c]);
                self.buffer[self.pos + c] = sample;
                peak = peak.max(sample.abs());
            }
            if peak > limit {
                let patt = (limit / peak).min(1.0);
                let rdelta = (1.0 - patt) / (rate * self.release);
                let delta = (limit / peak - self.att) / size as f64 * channels as f64;
                if delta < self.delta {
                    self.delta = delta;
                    self.nextpos[0] = self.pos as i64;
                    self.nextpos[1] = -1;
                    self.nextdelta[0] = rdelta;
                    self.nextlen = 1;
                    self.nextiter = 0;
                } else {
                    let mut found = false;
                    let mut i = self.nextiter as i64;
                    while i < self.nextiter as i64 + self.nextlen {
                        let j = i as usize % size;
                        let ppeak = match usize::try_from(self.nextpos[j]) {
                            Ok(at) => self.peak_at(at),
                            Err(_) => 0.0,
                        };
                        let span = ((size as i64 - self.nextpos[j] + self.pos as i64)
                            % size as i64)
                            / channels as i64;
                        let pdelta = (limit / peak - limit / ppeak) / span as f64;
                        if pdelta < self.nextdelta[j] {
                            self.nextdelta[j] = pdelta;
                            found = true;
                            break;
                        }
                        i += 1;
                    }
                    if found {
                        self.nextlen = i - self.nextiter as i64 + 1;
                        let next = (self.nextiter as i64 + self.nextlen) as usize;
                        self.nextpos[next % size] = self.pos as i64;
                        self.nextdelta[next % size] = rdelta;
                        self.nextpos[(next + 1) % size] = -1;
                        self.nextlen += 1;
                    }
                }
            }
            let out = (self.pos + channels) % size;
            let peak = self.peak_at(out);
            self.att += self.delta;
            let mut output = [0.0f64; 2];
            for (c, value) in output.iter_mut().enumerate() {
                *value = self.buffer[out + c] * self.att;
            }
            if out as i64 == self.nextpos[self.nextiter] {
                self.delta = self.nextdelta[self.nextiter];
                self.att = limit / peak;
                self.nextlen -= 1;
                self.nextpos[self.nextiter] = -1;
                self.nextiter = (self.nextiter + 1) % size;
            }
            if self.att > 1.0 {
                self.att = 1.0;
                self.delta = 0.0;
                self.nextiter = 0;
                self.nextlen = 0;
                self.nextpos[0] = -1;
            }
            if self.att <= 0.0 {
                self.att = 0.000_000_000_000_1;
                self.delta = (1.0 - self.att) / (rate * self.release);
            }
            if self.att != 1.0 && (1.0 - self.att) < 0.000_000_000_000_1 {
                self.att = 1.0;
            }
            if self.delta != 0.0 && self.delta.abs() < 0.000_000_000_000_01 {
                self.delta = 0.0;
            }
            for (value, made) in frame.iter_mut().zip(output) {
                *value = made.clamp(-limit, limit) as f32;
            }
            self.pos = (self.pos + channels) % size;
        }
    }
}

/// `audio.deesser`: FFmpeg's `deesser` (Chris Johnson's DeEss) at its default `max` and
/// `frequency`, with `amount` as its intensity.
///
/// Each channel's sound is split by a one-pole low-pass whose rate falls as the sample is loud,
/// and what is over it is divided by a ratio that rises fast with the third difference of the
/// sound (which an `s` has much of) and falls back slowly. Every other sample goes through a
/// second, independent filter and ratio, as FFmpeg's does. At `amount` 0 nothing changes.
pub(crate) struct Deesser {
    on: bool,
    amount: f64,
    channels: [DeessChannel; 2],
}

#[derive(Clone, Copy)]
struct DeessChannel {
    s1: f64,
    s2: f64,
    s3: f64,
    ratio: [f64; 2],
    low: [f64; 2],
    flip: bool,
}

impl Deesser {
    pub(crate) fn new(on: bool) -> Self {
        Self {
            on,
            amount: 0.0,
            channels: [DeessChannel {
                s1: 0.0,
                s2: 0.0,
                s3: 0.0,
                ratio: [1.0; 2],
                low: [0.0; 2],
                flip: false,
            }; 2],
        }
    }
}

impl Processor for Deesser {
    fn set(&mut self, values: &[f64]) {
        self.amount = values[0].clamp(0.0, 1.0);
    }

    fn run(&mut self, frames: &mut [f32]) {
        if !self.on {
            return;
        }
        // FFmpeg's defaults: `m` (max) 0.5, `f` (frequency) 0.5.
        let scale = f64::from(RATE) / 44_100.0;
        let intensity = self.amount.powi(5) * (8192.0 / scale);
        let most = 1.0 / 10f64.powf((0.5 - 1.0) * 48.0 / 20.0);
        let rate = 0.5f64.powi(2) / scale;
        for frame in frames.as_chunks_mut::<2>().0 {
            for (value, channel) in frame.iter_mut().zip(&mut self.channels) {
                let mut sample = f64::from(*value);
                channel.s3 = channel.s2;
                channel.s2 = channel.s1;
                channel.s1 = sample;
                let m1 = (channel.s1 - channel.s2) * ((channel.s1 - channel.s2) / 1.3);
                let m2 = (channel.s2 - channel.s3) * ((channel.s1 - channel.s2) / 1.3);
                let sense = (m1 - m2) * ((m1 - m2) / 1.3);
                let attack = 7.0 + sense * 1024.0;
                let sense = (1.0 + intensity * intensity * sense).min(intensity);
                let recovery = 1.0 + 0.01 / sense;
                let offset = 1.0 - sample.abs();
                let side = usize::from(!channel.flip);
                let low = &mut channel.low[side];
                *low = super::flushed(*low * (1.0 - offset * rate) + sample * (offset * rate));
                let ratio = &mut channel.ratio[side];
                *ratio = if *ratio < sense {
                    (*ratio * attack + sense) / (attack + 1.0)
                } else {
                    1.0 + (*ratio - 1.0) / recovery
                };
                *ratio = ratio.min(most);
                sample = *low + (sample - *low) / *ratio;
                channel.flip = !channel.flip;
                *value = sample as f32;
            }
        }
    }
}
