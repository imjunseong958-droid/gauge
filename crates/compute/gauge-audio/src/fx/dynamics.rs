//! Effects whose gain follows the sound: the compressor, the gate, the limiter and the de-esser,
//! FFmpeg's `acompressor`, `agate`, `alimiter` and `deesser`.

use super::Processor;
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

/// `audio.limiter`: FFmpeg's `alimiter` as gauge lowers it (a 5 ms attack, no auto-release, no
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
