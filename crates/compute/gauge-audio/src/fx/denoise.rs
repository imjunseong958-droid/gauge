//! `audio.denoise`: a steady noise taken down by spectral gating.
//!
//! The sound is cut into windows of [`SIZE`] samples every [`HOP`] (a Hann window, applied again
//! as it is put back, which at this overlap sums to 3/2 everywhere and is divided out). In each,
//! every bin keeps the share of its power that is over the noise, a Wiener gain
//! `max(floor, 1 − OVER·N/|X|²)`, where `N` is what white noise at `noise_db` puts in a bin and
//! the floor is `reduction_db` down. The noise's power in a bin is not `N` but scattered around
//! it (exponentially, for one channel), so taking off only `N` leaves most of it: [`OVER`] times
//! `N` is taken off (Berouti's over-subtraction), which leaves bins where there is only noise at
//! the floor all but a few percent of the time. The gain of each bin is smoothed over time so that it does not
//! flutter. Where the sound is far over the noise every gain is 1 and the sound comes back as it
//! went in, [`SIZE`] samples later: a window is put back [`SIZE`] − [`HOP`] samples after its
//! first went in, and windows are [`HOP`] apart.

use super::Processor;
use gauge_geom::fft::Plan;
use std::f64::consts::PI;

const SIZE: usize = 2048;
const HOP: usize = SIZE / 4;
const BINS: usize = SIZE / 2 + 1;
/// How many times the noise's mean power is taken off a bin. The two channels' powers are
/// averaged, so a bin of noise alone is over three times its mean only e^-6·(1+6) ≈ 2% of the time
/// (e^-3 ≈ 5% where both channels carry the same noise).
const OVER: f64 = 3.0;

pub(crate) struct Denoise {
    floor: f64,
    /// White noise's power in one bin of one window.
    noise: f64,
    window: Vec<f64>,
    /// The last SIZE input frames, per channel, a ring whose oldest is at `head`.
    input: [Vec<f64>; 2],
    head: usize,
    /// What the windows put back, per channel: the oldest HOP are done.
    output: [Vec<f64>; 2],
    /// How many frames came in since the last window.
    filled: usize,
    /// Frames finished and not yet given out, interleaved: [`HOP`] of silence to begin with, so
    /// that one is there for every frame that comes in before the window it is in is done.
    ready: std::collections::VecDeque<f32>,
    gains: Vec<f64>,
    /// Each channel's spectrum of the window, and their power together: held from window to
    /// window, so that a window allocates nothing.
    spectra: [(Vec<f64>, Vec<f64>); 2],
    power: Vec<f64>,
    fft: Plan,
}

impl Denoise {
    pub(crate) fn new() -> Self {
        let window: Vec<f64> = (0..SIZE)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / SIZE as f64).cos())
            .collect();
        Self {
            floor: 1.0,
            noise: 0.0,
            window,
            input: [vec![0.0; SIZE], vec![0.0; SIZE]],
            head: 0,
            output: [vec![0.0; SIZE], vec![0.0; SIZE]],
            filled: 0,
            ready: std::iter::repeat_n(0.0, HOP * 2).collect(),
            gains: vec![1.0; BINS],
            spectra: std::array::from_fn(|_| (vec![0.0; SIZE], vec![0.0; SIZE])),
            power: vec![0.0; BINS],
            fft: Plan::new(SIZE),
        }
    }

    /// Run one window over the input held, and move the finished frames to `ready`.
    fn window(&mut self) {
        let energy: f64 = self.window.iter().map(|w| w * w).sum();
        let power = &mut self.power;
        power.fill(0.0);
        for (input, (re, im)) in self.input.iter().zip(&mut self.spectra) {
            let (newer, older) = input.split_at(self.head);
            for ((into, x), w) in re
                .iter_mut()
                .zip(older.iter().chain(newer))
                .zip(&self.window)
            {
                *into = x * w;
            }
            im.fill(0.0);
            self.fft.execute(re, im, false);
            for (bin, power) in power.iter_mut().enumerate() {
                *power += (re[bin] * re[bin] + im[bin] * im[bin]) / 2.0;
            }
        }
        let noise = self.noise * energy;
        for (bin, gain) in self.gains.iter_mut().enumerate() {
            let wanted = if power[bin] > 0.0 {
                (1.0 - OVER * noise / power[bin]).max(self.floor)
            } else {
                self.floor
            };
            // Up at once, down over a few windows.
            *gain = if wanted > *gain {
                wanted
            } else {
                *gain + (wanted - *gain) * 0.5
            };
        }
        for (channel, (re, im)) in self.spectra.iter_mut().enumerate() {
            for bin in 0..BINS {
                re[bin] *= self.gains[bin];
                im[bin] *= self.gains[bin];
                if bin > 0 && bin < SIZE / 2 {
                    re[SIZE - bin] = re[bin];
                    im[SIZE - bin] = -im[bin];
                }
            }
            // The inverse transform, by conjugating around the forward one.
            for value in im.iter_mut() {
                *value = -*value;
            }
            self.fft.execute(re, im, false);
            let output = &mut self.output[channel];
            for (at, value) in re.iter().enumerate() {
                output[at] += value / SIZE as f64 * self.window[at] / 1.5;
            }
        }
        for at in 0..HOP {
            self.ready.push_back(self.output[0][at] as f32);
            self.ready.push_back(self.output[1][at] as f32);
        }
        for output in &mut self.output {
            output.copy_within(HOP.., 0);
            output[SIZE - HOP..].fill(0.0);
        }
    }
}

impl Processor for Denoise {
    fn set(&mut self, values: &[f64]) {
        self.floor = 10f64.powf(-values[0].clamp(0.01, 60.0) / 20.0);
        let level = 10f64.powf(values[1].clamp(-80.0, -20.0) / 20.0);
        self.noise = level * level;
    }

    fn latency(&self) -> usize {
        SIZE
    }

    fn run(&mut self, frames: &mut [f32]) {
        for frame in frames.as_chunks_mut::<2>().0 {
            for channel in 0..2 {
                self.input[channel][self.head] = f64::from(frame[channel]);
            }
            self.head = (self.head + 1) % SIZE;
            self.filled += 1;
            if self.filled == HOP {
                self.filled = 0;
                self.window();
            }
            frame[0] = self.ready.pop_front().unwrap_or(0.0);
            frame[1] = self.ready.pop_front().unwrap_or(0.0);
        }
    }
}
