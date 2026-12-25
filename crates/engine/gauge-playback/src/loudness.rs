//! The program's level as it plays: sample peak and RMS per channel, and
//! loudness as ITU-R BS.1770-4 measures it.
//!
//! Loudness runs each channel through the K-weighting filter ([`KWeighting`]:
//! a high shelf for the head, then the RLB high-pass), sums the channels'
//! mean squares, and reads `-0.691 + 10 log10` of the sum in LUFS. EBU Tech
//! 3341 names the two live readings: momentary over the last 400 ms and
//! short-term over the last 3 s, both updated every 100 ms. Neither is gated.

use gauge_audio::KWeighting;
use std::collections::VecDeque;

/// The lowest level reported, in dBFS or LUFS: digital silence and anything
/// quieter read as this floor rather than minus infinity.
pub const LEVEL_FLOOR_DB: f32 = -120.0;

/// How often the loudness readings update, in hops per second.
const HOPS_PER_SECOND: u32 = 10;
/// Hops in the momentary window (400 ms).
const MOMENTARY_HOPS: usize = 4;
/// Hops in the short-term window (3 s).
const SHORT_TERM_HOPS: usize = 30;

/// Momentary and short-term loudness of a stream of interleaved samples.
///
/// The channels are summed with a weight of 1, as BS.1770 weighs left,
/// right and centre; the program mix is stereo.
#[derive(Clone, Debug)]
pub(crate) struct LoudnessMeter {
    channels: usize,
    filters: Vec<KWeighting>,
    /// Frames in one 100 ms hop.
    hop: usize,
    /// Frames in the hop being filled, and each channel's sum of squares.
    filled: usize,
    squares: Vec<f64>,
    /// For each finished hop, newest last: the sum over channels of its
    /// K-weighted mean square.
    hops: VecDeque<f64>,
    momentary: Option<f32>,
    short_term: Option<f32>,
}

impl LoudnessMeter {
    pub(crate) fn new(rate: u32, channels: usize) -> Self {
        let channels = channels.max(1);
        Self {
            channels,
            filters: vec![KWeighting::new(rate); channels],
            hop: (rate.max(HOPS_PER_SECOND) / HOPS_PER_SECOND) as usize,
            filled: 0,
            squares: vec![0.0; channels],
            hops: VecDeque::with_capacity(SHORT_TERM_HOPS + 1),
            momentary: None,
            short_term: None,
        }
    }

    /// Measure the next samples, interleaved.
    pub(crate) fn push(&mut self, samples: &[f32]) {
        for frame in samples.chunks_exact(self.channels) {
            for ((filter, square), sample) in self
                .filters
                .iter_mut()
                .zip(self.squares.iter_mut())
                .zip(frame)
            {
                let weighted = filter.process(f64::from(*sample));
                *square += weighted * weighted;
            }
            self.filled += 1;
            if self.filled == self.hop {
                self.finish_hop();
            }
        }
    }

    fn finish_hop(&mut self) {
        let hop = self.hop as f64;
        let power = self.squares.iter().map(|square| square / hop).sum();
        self.squares.iter_mut().for_each(|square| *square = 0.0);
        self.filled = 0;
        self.hops.push_back(power);
        if self.hops.len() > SHORT_TERM_HOPS {
            self.hops.pop_front();
        }
        self.momentary = self.window(MOMENTARY_HOPS);
        self.short_term = self.window(SHORT_TERM_HOPS);
    }

    /// The loudness of the last `hops` hops; `None` until that much has
    /// been measured.
    fn window(&self, hops: usize) -> Option<f32> {
        if self.hops.len() < hops {
            return None;
        }
        let power = self.hops.iter().rev().take(hops).sum::<f64>() / hops as f64;
        Some(lufs(power))
    }

    /// Loudness over the last 400 ms, in LUFS.
    pub(crate) fn momentary(&self) -> Option<f32> {
        self.momentary
    }

    /// Loudness over the last 3 s, in LUFS.
    pub(crate) fn short_term(&self) -> Option<f32> {
        self.short_term
    }
}

/// The loudness of a K-weighted channel sum of mean squares.
fn lufs(power: f64) -> f32 {
    if power > 0.0 {
        ((-0.691 + 10.0 * power.log10()) as f32).max(LEVEL_FLOOR_DB)
    } else {
        LEVEL_FLOOR_DB
    }
}

/// A linear amplitude (1.0 is a full-scale sample) in dBFS, never under
/// the floor.
fn dbfs(amplitude: f64) -> f32 {
    if amplitude > 0.0 {
        ((20.0 * amplitude.log10()) as f32).max(LEVEL_FLOOR_DB)
    } else {
        LEVEL_FLOOR_DB
    }
}

/// The sample peak and the RMS of each of the first two channels of
/// `samples`, interleaved, in dBFS. A mono stream reads the same on both.
/// RMS is unweighted: a full-scale sine reads −3.01 dBFS.
pub(crate) fn peak_and_rms(samples: &[f32], channels: usize) -> ([f32; 2], [f32; 2]) {
    let channels = channels.max(1);
    let mut peak = [0.0_f64; 2];
    let mut squares = [0.0_f64; 2];
    let mut frames = 0_usize;
    for frame in samples.chunks_exact(channels) {
        for side in 0..2 {
            let sample = f64::from(frame[side.min(channels - 1)]);
            peak[side] = peak[side].max(sample.abs());
            squares[side] += sample * sample;
        }
        frames += 1;
    }
    let frames = frames.max(1) as f64;
    (
        [dbfs(peak[0]), dbfs(peak[1])],
        [
            dbfs((squares[0] / frames).sqrt()),
            dbfs((squares[1] / frames).sqrt()),
        ],
    )
}
