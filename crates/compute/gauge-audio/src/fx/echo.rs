//! Echoes, as FFmpeg's `aecho` makes them: the sound plus each of a few delayed copies of it at a
//! level of its own, `y[n] = x[n] + Σ decayᵢ · x[n − delayᵢ]`, a delay of `ms` being
//! `⌊ms · 48⌋` samples.

use super::Processor;
use crate::RATE;

/// Which effect the echoes are.
#[derive(Clone, Copy)]
enum Echoes {
    /// `audio.delay`: up to six repeats, each as far again and softer by the feedback.
    Delay,
    /// `audio.reverb`: six close reflections at times that share no factor.
    Reverb,
}

pub(crate) struct Echo {
    echoes: Echoes,
    /// Each echo's delay in samples and its level.
    taps: Vec<(usize, f64)>,
    /// The input heard so far, as a ring of whole frames, `at` where the next goes.
    history: Vec<[f32; 2]>,
    at: usize,
}

impl Echo {
    pub(crate) fn delay() -> Self {
        Self::new(Echoes::Delay)
    }

    pub(crate) fn reverb() -> Self {
        Self::new(Echoes::Reverb)
    }

    fn new(echoes: Echoes) -> Self {
        Self {
            echoes,
            taps: Vec::with_capacity(6),
            history: Vec::new(),
            at: 0,
        }
    }

    /// Make the ring hold `frames`, keeping what it holds in order. It grows at least twofold,
    /// so that a delay drawn out a little at a time seldom grows it.
    fn hold(&mut self, frames: usize) {
        if frames <= self.history.len() {
            return;
        }
        let old = self.history.len();
        let frames = frames.max(2 * old);
        let mut grown = vec![[0.0; 2]; frames];
        for back in 1..=old {
            grown[(frames - back) % frames] = self.history[(self.at + old - back) % old];
        }
        self.history = grown;
        self.at = 0;
    }
}

/// Samples in a delay of `ms` milliseconds: whole ones, the part of one left off.
fn samples(ms: f64) -> usize {
    (ms * f64::from(RATE) / 1000.0) as usize
}

impl Processor for Echo {
    fn set(&mut self, values: &[f64]) {
        // Into the taps it has, which hold six at most, so that a change allocates nothing.
        self.taps.clear();
        match self.echoes {
            Echoes::Delay => {
                let time = values[0].clamp(1.0, 5000.0);
                let feedback = values[1].clamp(0.0, 0.9);
                let mix = values[2].clamp(0.0, 1.0);
                self.taps.extend(
                    (1..=6)
                        .map(|index| (time * f64::from(index), feedback.powi(index) * mix))
                        .filter(|(at, level)| *at <= 90_000.0 && *level >= 0.01)
                        .map(|(at, level)| (samples(at), level)),
                );
            }
            Echoes::Reverb => {
                let size = values[0].clamp(0.0, 1.0);
                let mix = values[1].clamp(0.0, 1.0);
                if mix > 0.0 {
                    let base = 12.0 + size * 60.0;
                    self.taps
                        .extend([1.0, 1.7, 2.3, 3.1, 4.3, 5.9].iter().map(|step: &f64| {
                            (
                                samples(base * step),
                                mix * (0.8 + size * 0.15).powf(step * 2.0),
                            )
                        }));
                }
            }
        }
        let longest = self.taps.iter().map(|(delay, _)| *delay).max().unwrap_or(0);
        self.hold(longest + 1);
    }

    fn run(&mut self, frames: &mut [f32]) {
        let size = self.history.len();
        if size == 0 {
            return;
        }
        if self.taps.is_empty() {
            for frame in frames.as_chunks::<2>().0 {
                self.history[self.at] = *frame;
                self.at = (self.at + 1) % size;
            }
            return;
        }
        for frame in frames.as_chunks_mut::<2>().0 {
            let input = *frame;
            for channel in 0..2 {
                let mut out = input[channel];
                for (delay, level) in &self.taps {
                    out += self.history[(self.at + size - delay) % size][channel] * *level as f32;
                }
                frame[channel] = out;
            }
            self.history[self.at] = input;
            self.at = (self.at + 1) % size;
        }
    }
}
