//! What a clip reads of its source, in the order it plays it, and the sound of a clip played at
//! another speed.
//!
//! A speed other than one keeps its pitch, as FFmpeg's `atempo` and Gauge's speed ramps always
//! have: the sound is laid down in grains by waveform-similarity overlap-add (WSOLA). Grains of
//! [`WINDOW`] samples under a Hann window start every [`HOP`] samples of output, counted from
//! where the clip starts to be heard, and each is read from where the clip's speed says its
//! source is at the grain's middle, moved by up to [`SEARCH`] to where it lines up best with the
//! grain before. Each grain finds its place afresh, so the sound never drifts from the picture by
//! more than [`SEARCH`]; the Hann windows at half overlap sum to one, so at speed one it is the
//! source itself.
//!
//! As a resampler it is a time-domain one: no frequency is moved, so there is no aliasing and no
//! pitch change, but each grain joins its neighbours with the phase the search found, which
//! smears transients by up to a window and colours steady tones slightly where no alignment is
//! perfect. Speeds of exactly one forward or backward read the source sample for sample.

use crate::source::Reader;

/// Samples in a grain: about 43 ms.
pub(crate) const WINDOW: usize = 2048;
/// Grains start this far apart, overlapping by half.
pub(crate) const HOP: usize = WINDOW / 2;
/// How far a grain may move from its place to line up: 10 ms.
const SEARCH: i64 = 480;
/// Frames kept behind the earliest asked for, for grains that reach back.
const KEEP: i64 = 4 * WINDOW as i64;

/// A clip's source in the order the clip plays it: frame `k` is the source's frame
/// `origin + k`, or played backward, `origin − 1 − k`.
pub(crate) struct Input {
    reader: Box<dyn Reader>,
    origin: i64,
    reverse: bool,
    /// Frames kept behind the earliest asked for.
    keep: i64,
    /// What is held: frames `[base, base + cache.len() / 2)`.
    base: i64,
    cache: Vec<f32>,
}

impl Input {
    /// The source from `origin`, forward or backward; keeping what grains reach back to when
    /// `grains`.
    pub(crate) fn new(reader: Box<dyn Reader>, origin: i64, reverse: bool, grains: bool) -> Self {
        Self {
            reader,
            origin,
            reverse,
            keep: if grains { KEEP } else { 0 },
            base: 0,
            cache: Vec::new(),
        }
    }

    fn end(&self) -> i64 {
        self.base + (self.cache.len() / 2) as i64
    }

    /// Frames `[lo, hi)`, interleaved. Read into what it holds, which once as long as it gets
    /// is not allocated again.
    pub(crate) fn frames(&mut self, lo: i64, hi: i64) -> &[f32] {
        let hi = hi.max(lo);
        if lo < self.base || lo > self.end() {
            self.base = lo;
            self.cache.clear();
        } else if lo - self.keep - self.base >= self.keep.max(1) {
            // Let go of at least as much as is kept, so that what is kept moves seldom.
            let drop = lo - self.keep - self.base;
            self.cache.drain(..(drop * 2) as usize);
            self.base += drop;
        }
        let end = self.end();
        if hi > end {
            let held = self.cache.len();
            self.cache.resize(held + (hi - end) as usize * 2, 0.0);
            let read = &mut self.cache[held..];
            if self.reverse {
                self.reader.read(self.origin - hi, read);
                read.reverse();
                for frame in read.as_chunks_mut::<2>().0 {
                    frame.swap(0, 1);
                }
            } else {
                self.reader.read(self.origin + end, read);
            }
        }
        let from = ((lo - self.base) * 2) as usize;
        &self.cache[from..from + ((hi - lo) * 2) as usize]
    }
}

/// The sound of a clip at a speed other than one, from its input by grains.
pub(crate) struct Stretch {
    /// Frames of output the clip lasts, from where its grains are counted.
    total: i64,
    window: Vec<f32>,
    /// The output frame the next grain starts at.
    next: i64,
    /// Where in the input the last grain was read from.
    previous: Option<i64>,
    /// What the grains have put down from output frame `base` on, interleaved.
    sum: Vec<f32>,
    base: i64,
}

impl Stretch {
    /// The grains of a clip `total` frames long, giving output from frame `first` on.
    pub(crate) fn new(total: i64, first: i64) -> Self {
        let (window, hop) = (WINDOW as i64, HOP as i64);
        // The first grain is half a window early, so the first frames are covered twice too;
        // from `first`, the earliest grain still covering it.
        let next = ((first - window).div_euclid(hop) + 1).max(-1) * hop;
        Self {
            total,
            window: (0..WINDOW)
                .map(|at| {
                    let turn = at as f64 / WINDOW as f64 * std::f64::consts::TAU;
                    (0.5 - 0.5 * turn.cos()) as f32
                })
                .collect(),
            next,
            previous: None,
            sum: Vec::new(),
            base: first,
        }
    }

    /// The next `out.len() / 2` frames of output, where `position` says which frame of the input
    /// plays at each frame of output.
    pub(crate) fn fill(
        &mut self,
        out: &mut [f32],
        input: &mut Input,
        position: impl Fn(i64) -> f64,
    ) {
        let frames = (out.len() / 2) as i64;
        let end = self.base + frames;
        while self.next < end {
            self.grain(input, &position);
        }
        let have = (self.sum.len() / 2) as i64;
        let take = frames.min(have) as usize * 2;
        out[..take].copy_from_slice(&self.sum[..take]);
        out[take..].fill(0.0);
        self.sum.drain(..take);
        self.base = end;
    }

    fn grain(&mut self, input: &mut Input, position: &impl Fn(i64) -> f64) {
        let at = self.next;
        let half = (WINDOW / 2) as i64;
        let centre = (at + half).clamp(0, (self.total - 1).max(0));
        let wanted = position(centre).round() as i64 - half;
        let start = match self.previous {
            Some(previous) => line_up(input, previous + HOP as i64, wanted),
            None => wanted,
        };
        let read = input.frames(start, start + WINDOW as i64);
        let needed = ((at + WINDOW as i64 - self.base) * 2).max(0) as usize;
        if self.sum.len() < needed {
            self.sum.resize(needed, 0.0);
        }
        for (offset, weight) in self.window.iter().enumerate() {
            let into = at + offset as i64;
            if into < self.base || into >= self.total {
                continue;
            }
            let into = ((into - self.base) * 2) as usize;
            self.sum[into] += read[offset * 2] * weight;
            self.sum[into + 1] += read[offset * 2 + 1] * weight;
        }
        self.previous = Some(start);
        self.next += HOP as i64;
    }
}

/// The start within [`SEARCH`] of `wanted` that lines up best with what follows the last grain,
/// `natural`: searched coarsely over every eighth start and then finely around the best.
fn line_up(input: &mut Input, natural: i64, wanted: i64) -> i64 {
    // Playing on is as good as it gets, and at a speed of one it is the source itself.
    if (natural - wanted).abs() <= 1 {
        return natural;
    }
    let lo = natural.min(wanted - SEARCH - 8);
    let hi = natural.max(wanted + SEARCH + 8) + HOP as i64;
    let frames = input.frames(lo, hi);
    let mono = |at: i64| {
        let at = ((at - lo) * 2) as usize;
        f64::from((frames[at] + frames[at + 1]) / 2.0)
    };
    let score = |start: i64, stride: usize| -> f64 {
        let (mut product, mut energy) = (0.0f64, 0.0f64);
        for offset in (0..HOP).step_by(stride) {
            let (a, b) = (mono(natural + offset as i64), mono(start + offset as i64));
            product += a * b;
            energy += b * b;
        }
        if energy > 1e-9 {
            product / energy.sqrt()
        } else {
            f64::NEG_INFINITY
        }
    };
    let mut best = (wanted, f64::NEG_INFINITY);
    let mut offset = -SEARCH;
    while offset <= SEARCH {
        let found = score(wanted + offset, 4);
        if found > best.1 {
            best = (wanted + offset, found);
        }
        offset += 8;
    }
    if best.1 == f64::NEG_INFINITY {
        return wanted;
    }
    let around = best.0;
    let mut finest = (around, f64::NEG_INFINITY);
    for start in around - 7..=around + 7 {
        let found = score(start, 2);
        if found > finest.1 {
            finest = (start, found);
        }
    }
    finest.0.clamp(wanted - SEARCH, wanted + SEARCH)
}
