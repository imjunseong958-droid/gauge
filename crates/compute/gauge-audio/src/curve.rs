//! The laws a clip's level follows: decibels, the pan law, and the shape of a crossfade.

use gauge_model::{Param, Time, Value};

/// A number a parameter holds at `at`; `fallback` where it holds none.
pub(crate) fn number(param: &Param, at: Time, fallback: f64) -> f64 {
    match param {
        Param::Static(Value::Number(value)) => *value,
        Param::Static(_) => fallback,
        _ => param.value_at(at).as_number().unwrap_or(fallback),
    }
}

/// The amplitude of a level in decibels.
pub(crate) fn amplitude(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// The gains of the left and right channel at pan `p`: a cosine law normalized to unity at the
/// centre, so a pan through the middle neither dips nor jumps,
/// `L = min(1, √2·cos((p+1)π/4))`, `R = min(1, √2·sin((p+1)π/4))`, `p` clamped to `[-1, 1]`;
/// the centre for a `p` that is not a number.
pub(crate) fn pan(p: f64) -> (f64, f64) {
    let p = if p.is_nan() { 0.0 } else { p };
    let angle = (p.clamp(-1.0, 1.0) + 1.0) * std::f64::consts::FRAC_PI_4;
    let l = (std::f64::consts::SQRT_2 * angle.cos()).min(1.0);
    let r = (std::f64::consts::SQRT_2 * angle.sin()).min(1.0);
    (l, r)
}

/// How a clip's sound fades across a crossfade, over samples `[start, end)` of its sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fade {
    pub start: i64,
    pub end: i64,
    /// A quarter sine (equal power) rather than a straight line.
    pub equal_power: bool,
}

impl Fade {
    /// The gain at sample `n`, coming in or going out: `curve(u)` with `u` the share of the
    /// fade that has played (in) or is left (out), clamped to `[0, 1]`.
    pub(crate) fn gain(&self, n: i64, incoming: bool) -> f64 {
        let range = (self.end - self.start).max(1) as f64;
        let index = if incoming {
            n - self.start
        } else {
            self.end - n
        };
        let u = (index as f64 / range).clamp(0.0, 1.0);
        if self.equal_power {
            (u * std::f64::consts::FRAC_PI_2).sin()
        } else {
            u
        }
    }
}
