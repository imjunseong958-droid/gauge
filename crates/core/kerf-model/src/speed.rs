//! How fast a clip plays its source: one ratio, or a ramp of them over the clip.
//!
//! Everything a clip needs from its speed comes down to one curve: how much source it has played
//! by a moment of its own time ([`Speed::played`]) and the way back ([`Speed::time_for`]). At one
//! ratio that is a multiplication. A ramp adds up the area under its speed, which is exact for what
//! a document can write: linear and hold in closed form, the named easings because Simpson's rule
//! is exact for cubics, and a curve near enough at 32 panels.

use crate::time::{Ratio, Time};
use crate::value::Interp;

/// A speed at a time relative to the start of its clip, and how it moves toward the next.
#[derive(Clone, Debug, PartialEq)]
pub struct RampKey {
    pub at: Time,
    pub speed: Ratio,
    pub interp: Interp,
}

/// Speeds over a clip. Their times strictly increase, they all run the same way, and the speed
/// between two stays between them, so the source only ever moves on. Before the first key and after
/// the last the nearest one holds.
#[derive(Clone, Debug)]
pub struct Ramp {
    keys: Vec<RampKey>,
    /// Cumulative area from `keys[0].at` to `keys[i].at`, in flicks (`prefix.len() == keys.len()`).
    prefix: Vec<f64>,
    /// Cached `area(0.0)` so per-sample audio evaluation never recomputes it.
    area_at_zero: f64,
}

impl PartialEq for Ramp {
    fn eq(&self, other: &Self) -> bool {
        self.keys == other.keys
    }
}

impl Ramp {
    fn from_keys(keys: Vec<RampKey>) -> Self {
        let mut prefix = Vec::with_capacity(keys.len());
        let mut sum = 0.0;
        prefix.push(0.0);
        for pair in keys.windows(2) {
            let length = flicks(pair[1].at - pair[0].at);
            sum += piece(&pair[0], &pair[1], length);
            prefix.push(sum);
        }
        let mut ramp = Self {
            keys,
            prefix,
            area_at_zero: 0.0,
        };
        ramp.area_at_zero = ramp.area(0.0);
        ramp
    }

    pub fn keys(&self) -> &[RampKey] {
        &self.keys
    }

    /// The source played from the first key to `at`, in flicks; negative before it.
    fn area(&self, at: f64) -> f64 {
        let first = &self.keys[0];
        let first_t = flicks(first.at);
        if at <= first_t {
            return magnitude(first) * (at - first_t);
        }
        let last_idx = self.keys.len() - 1;
        let last = &self.keys[last_idx];
        let last_t = flicks(last.at);
        if at >= last_t {
            return self.prefix[last_idx] + magnitude(last) * (at - last_t);
        }
        // Binary search for the unique segment `[keys[seg], keys[seg + 1]]` containing `at`.
        let next = self.keys.partition_point(|key| flicks(key.at) <= at);
        let seg = next.saturating_sub(1).min(last_idx.saturating_sub(1));
        let from = flicks(self.keys[seg].at);
        self.prefix[seg] + piece(&self.keys[seg], &self.keys[seg + 1], at - from)
    }

    /// Invert `area(t) == target` in O(log K) segment lookup + bracketed Newton-Raphson.
    fn invert_area(&self, target: f64) -> f64 {
        let first = &self.keys[0];
        if target <= 0.0 {
            return flicks(first.at) + target / magnitude(first);
        }
        let last_idx = self.keys.len() - 1;
        let total = self.prefix[last_idx];
        let last = &self.keys[last_idx];
        if target >= total {
            return flicks(last.at) + (target - total) / magnitude(last);
        }
        // Segment `seg` satisfies `prefix[seg] <= target < prefix[seg + 1]`.
        let next = self.prefix.partition_point(|&a| a <= target);
        let seg = next.saturating_sub(1).min(last_idx.saturating_sub(1));
        let left = &self.keys[seg];
        let right = &self.keys[seg + 1];
        let from_t = flicks(left.at);
        let length = flicks(right.at - left.at);
        let seg_target = target - self.prefix[seg];
        let (from_s, to_s) = (magnitude(left), magnitude(right));
        // Exact closed-form inversions for Hold and Linear.
        match left.interp {
            Interp::Hold => return from_t + seg_target / from_s,
            Interp::Linear => {
                let change = to_s - from_s;
                if change.abs() <= 1e-12 {
                    return from_t + seg_target / from_s;
                }
                // Solve `from_s * by + (change / (2 * length)) * by^2 = seg_target`.
                let disc = (from_s * from_s + 2.0 * change * seg_target / length).max(0.0);
                let by = (disc.sqrt() - from_s) * length / change;
                return from_t + by.clamp(0.0, length);
            }
            _ => {}
        }
        let mut low = 0.0f64;
        let mut high = length;
        let seg_area = (self.prefix[seg + 1] - self.prefix[seg]).max(1e-12);
        let mut by = (seg_target / seg_area).clamp(0.0, 1.0) * length;
        for _ in 0..48 {
            let f = piece(left, right, by) - seg_target;
            if f.abs() <= 1e-3 {
                return from_t + by;
            }
            if f < 0.0 {
                low = by;
            } else {
                high = by;
            }
            if high - low <= 1e-4 {
                return from_t + 0.5 * (low + high);
            }
            let along = by / length;
            let df = from_s + (to_s - from_s) * left.interp.curve(along);
            if df > 1e-9 {
                let cand = by - f / df;
                if cand > low && cand < high {
                    by = cand;
                    continue;
                }
            }
            by = 0.5 * (low + high);
        }
        from_t + 0.5 * (low + high)
    }

    /// The speed at `at`, without its sign.
    fn at(&self, at: Time) -> f64 {
        let next = self.keys.partition_point(|key| key.at <= at);
        match (
            next.checked_sub(1).map(|i| &self.keys[i]),
            self.keys.get(next),
        ) {
            (None, Some(first)) => magnitude(first),
            (Some(last), None) => magnitude(last),
            (Some(left), Some(right)) => {
                let along = flicks(at - left.at) / flicks(right.at - left.at);
                magnitude(left) + (magnitude(right) - magnitude(left)) * left.interp.curve(along)
            }
            (None, None) => 1.0,
        }
    }
}

fn flicks(time: Time) -> f64 {
    time.flicks() as f64
}

fn magnitude(key: &RampKey) -> f64 {
    key.speed.value().abs()
}

/// The source played `by` into the stretch from `left` to `right` (exact closed form for every
/// interpolation mode, including degree-5 Bernstein integration for cubic Bezier curves).
fn piece(left: &RampKey, right: &RampKey, by: f64) -> f64 {
    let (from, to) = (magnitude(left), magnitude(right));
    let length = flicks(right.at - left.at);
    let change = to - from;
    match left.interp {
        Interp::Hold => from * by,
        Interp::Linear => from * by + change * by * by / (2.0 * length),
        interp => {
            let end = by / length;
            from * by + change * length * interp.integral(end)
        }
    }
}

/// How fast a media or nested clip plays its source.
#[derive(Clone, Debug, PartialEq)]
pub enum Speed {
    Constant(Ratio),
    Ramp(Ramp),
}

static NORMAL: Speed = Speed::Constant(Ratio::ONE);

impl Speed {
    pub const ONE: Self = Self::Constant(Ratio::ONE);

    /// Normal speed, for what has no source to play.
    pub fn normal() -> &'static Self {
        &NORMAL
    }

    /// The speed these keys give: a ramp, or one ratio when they all say the same. The source must
    /// keep moving one way, so they may not change direction, and a curve between them may not
    /// overshoot.
    pub fn ramp(keys: Vec<RampKey>) -> Result<Self, String> {
        let Some(first) = keys.first() else {
            return Err("a speed ramp needs a keyframe".to_owned());
        };
        let reverse = first.speed.is_reverse();
        if keys.iter().any(|key| key.speed.is_reverse() != reverse) {
            return Err(
                "a speed ramp keeps one direction: its speeds are all forward or all reversed"
                    .to_owned(),
            );
        }
        if keys.windows(2).any(|pair| pair[0].at >= pair[1].at) {
            return Err("a speed ramp's keyframes need increasing times".to_owned());
        }
        if keys.iter().any(|key| match key.interp {
            Interp::Bezier(curve) => curve.overshoots(),
            _ => false,
        }) {
            return Err(
                "a speed ramp's curves stay within 0 to 1 up: past that the speed would run past its keyframes"
                    .to_owned(),
            );
        }
        if keys.iter().all(|key| key.speed == first.speed) {
            return Ok(Self::Constant(first.speed));
        }
        Ok(Self::Ramp(Ramp::from_keys(keys)))
    }

    pub fn is_reverse(&self) -> bool {
        match self {
            Self::Constant(ratio) => ratio.is_reverse(),
            Self::Ramp(ramp) => ramp.keys[0].speed.is_reverse(),
        }
    }

    pub fn is_one(&self) -> bool {
        *self == Self::ONE
    }

    /// The one ratio it plays at, unless it ramps.
    pub fn constant(&self) -> Option<Ratio> {
        match self {
            Self::Constant(ratio) => Some(*ratio),
            Self::Ramp(_) => None,
        }
    }

    /// How much source has played by `time` of the clip, which is negative before its start. It
    /// counts up however the clip runs: a reversed clip counts back from its source out.
    pub fn played(&self, time: Time) -> Time {
        match self {
            Self::Constant(ratio) => ratio.source_span(time),
            Self::Ramp(ramp) => {
                Time::from_flicks((ramp.area(flicks(time)) - ramp.area_at_zero).round() as i64)
            }
        }
    }

    /// [`Speed::played`] in seconds, for sound that asks at every sample.
    pub fn played_seconds(&self, seconds: f64) -> f64 {
        let per = crate::time::FLICKS_PER_SECOND as f64;
        match self {
            Self::Constant(ratio) => seconds * ratio.value().abs(),
            Self::Ramp(ramp) => (ramp.area(seconds * per) - ramp.area_at_zero) / per,
        }
    }

    /// The time of the clip by which `span` of source has played: the way back from
    /// [`Speed::played`].
    pub fn time_for(&self, span: Time) -> Time {
        match self {
            Self::Constant(ratio) => ratio.timeline_span(span),
            Self::Ramp(ramp) => {
                let target = ramp.area_at_zero + flicks(span);
                Time::from_flicks(ramp.invert_area(target).round() as i64)
            }
        }
    }

    /// The source played over `[from, to)`, rounded up, for handles that must not fall short.
    pub fn played_covering(&self, from: Time, to: Time) -> Time {
        match self {
            Self::Constant(ratio) => ratio.source_span_covering(to - from),
            Self::Ramp(_) => self.played(to) - self.played(from) + Time::from_flicks(1),
        }
    }

    /// The speed at `time`, without its sign.
    pub fn at(&self, time: Time) -> f64 {
        match self {
            Self::Constant(ratio) => ratio.value().abs(),
            Self::Ramp(ramp) => ramp.at(time),
        }
    }

    /// The speed over `duration` from the clip's start taken as one number, without its sign.
    pub fn average(&self, duration: Time) -> f64 {
        match self {
            Self::Constant(ratio) => ratio.value().abs(),
            Self::Ramp(_) if duration.is_positive() => {
                flicks(self.played(duration)) / flicks(duration)
            }
            Self::Ramp(ramp) => ramp.at(Time::ZERO),
        }
    }

    /// Move its keyframes by `delta`, as when a clip's head is trimmed.
    pub fn shift(&mut self, delta: Time) {
        if let Self::Ramp(ramp) = self {
            for key in &mut ramp.keys {
                key.at += delta;
            }
            // Shifting all keys leaves segment lengths and prefix areas unchanged;
            // only `area_at_zero` depends on absolute key positions.
            ramp.area_at_zero = ramp.area(0.0);
        }
    }
}

impl std::fmt::Display for Speed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Constant(ratio) => ratio.fmt(f),
            Self::Ramp(_) => f.write_str("ramp"),
        }
    }
}

impl From<Ratio> for Speed {
    fn from(ratio: Ratio) -> Self {
        Self::Constant(ratio)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::Rate;

    fn frames(n: i64) -> Time {
        Rate::FPS_24.time_of(n)
    }

    fn key(at: i64, speed: &str, interp: Interp) -> RampKey {
        RampKey {
            at: frames(at),
            speed: Ratio::parse(speed).expect("a speed"),
            interp,
        }
    }

    fn slowing(interp: Interp) -> Speed {
        Speed::ramp(vec![key(0, "1", interp), key(24, "0.5", Interp::Linear)]).expect("a ramp")
    }

    #[test]
    fn played_and_time_for_undo_each_other() {
        let ramps = [
            slowing(Interp::Linear),
            slowing(Interp::Ease),
            slowing(Interp::Hold),
            slowing(Interp::parse("0.4,0,0.2,1").expect("a curve")),
            Speed::ramp(vec![
                key(-12, "-2", Interp::Linear),
                key(36, "-1/4", Interp::Linear),
            ])
            .expect("a ramp"),
        ];
        for speed in &ramps {
            for at in [-30, -4, 0, 1, 7, 24, 25, 60] {
                let back = speed.time_for(speed.played(frames(at)));
                assert!(
                    (back - frames(at)).abs().flicks() < 2_000,
                    "{speed:?} at {at}: {back:?}"
                );
            }
        }
    }

    #[test]
    fn speed_is_continuous_and_stays_between_its_keys() {
        let speed = slowing(Interp::Linear);
        assert_eq!(speed.at(frames(12)), 0.75);
        assert_eq!(speed.at(frames(-2)), 1.0);
        assert_eq!(speed.at(frames(40)), 0.5);
        assert_eq!(speed.average(frames(24)), 0.75);
    }

    #[test]
    fn closed_form_integral_matches_high_precision_quadrature() {
        let curves = [
            Interp::Hold,
            Interp::Linear,
            Interp::EaseIn,
            Interp::EaseOut,
            Interp::Ease,
            Interp::parse("0.4,0,0.2,1").expect("curve"),
            Interp::parse("0.1,0.9,0.9,0.1").expect("curve"),
            Interp::parse("0.0,0.0,1.0,1.0").expect("curve"),
        ];
        for interp in curves {
            for step in 0..=20 {
                let end = f64::from(step) / 20.0;
                let exact = interp.integral(end);
                // 512-panel composite Simpson reference.
                let panels = 512u32;
                let h = end / f64::from(panels);
                let mut simpson = 0.0;
                for p in 0..panels {
                    let a = h * f64::from(p);
                    simpson += h / 6.0
                        * (interp.curve(a) + 4.0 * interp.curve(a + 0.5 * h) + interp.curve(a + h));
                }
                assert!(
                    (exact - simpson).abs() < 1e-9,
                    "{interp:?} at {end}: closed-form {exact} vs simpson {simpson}"
                );
            }
        }
        // Shift updates cached area_at_zero consistently.
        let mut ramp = slowing(Interp::parse("0.4,0,0.2,1").expect("curve"));
        ramp.shift(frames(10));
        for at in [-10, 0, 10, 20, 34, 50] {
            let back = ramp.time_for(ramp.played(frames(at)));
            assert!((back - frames(at)).abs().flicks() < 100);
        }
    }
}
