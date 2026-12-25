//! Parameter values and keyframed animation.

use crate::time::Time;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    pub const BLACK: Self = Self::rgb(0, 0, 0);
    pub const WHITE: Self = Self::rgb(255, 255, 255);

    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    /// Parse `#rrggbb` or `#rrggbbaa`.
    pub fn parse(text: &str) -> Option<Self> {
        let hex = text.strip_prefix('#')?;
        if !matches!(hex.len(), 6 | 8) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let channel = |index: usize| u8::from_str_radix(&hex[index..index + 2], 16).ok();
        Some(Self {
            r: channel(0)?,
            g: channel(2)?,
            b: channel(4)?,
            a: if hex.len() == 8 { channel(6)? } else { 255 },
        })
    }

    fn lerp(self, other: Self, t: f64) -> Self {
        let mix = |a: u8, b: u8| (f64::from(a) + (f64::from(b) - f64::from(a)) * t).round() as u8;
        Self {
            r: mix(self.r, other.r),
            g: mix(self.g, other.g),
            b: mix(self.b, other.b),
            a: mix(self.a, other.a),
        }
    }
}

impl fmt::Display for Rgba {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{:02x}{:02x}{:02x}", self.r, self.g, self.b)?;
        if self.a != 255 {
            write!(f, "{:02x}", self.a)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Number(f64),
    Bool(bool),
    Text(String),
    Color(Rgba),
    Enum(String),
}

impl Value {
    pub fn as_number(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            _ => None,
        }
    }

    /// It `t` of the way to `other`, `t` already eased: numbers and colors move, and so do two
    /// keys of cage handles, each handle on its own ([`crate::handles::blend_keys`]). Anything
    /// else holds at this one.
    pub fn interpolate(&self, other: &Self, t: f64) -> Self {
        match (self, other) {
            (Self::Number(a), Self::Number(b)) => Self::Number(a + (b - a) * t),
            (Self::Color(a), Self::Color(b)) => Self::Color(a.lerp(*b, t)),
            (Self::Text(a), Self::Text(b)) => match crate::handles::blend_keys(a, b, t) {
                Some(blended) => Self::Text(blended),
                None => self.clone(),
            },
            _ => self.clone(),
        }
    }
}

/// A cubic curve from (0, 0) to (1, 1) through two control points, as a graph editor draws one:
/// across is time, up is the value's way from this keyframe to the next. Time only goes forward, so
/// the control points stay within 0 to 1 across. Up they may overshoot, for a bounce.
///
/// The numbers are ten-thousandths, which is all a document writes, so that a curve compares and
/// hashes exactly and prints as it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bezier {
    x1: i32,
    y1: i32,
    x2: i32,
    y2: i32,
}

/// How far a curve may overshoot, up or down.
const BEZIER_REACH: f64 = 5.0;

impl Bezier {
    /// The curve through (`x1`, `y1`) and (`x2`, `y2`), if those can be one.
    pub fn new(x1: f64, y1: f64, x2: f64, y2: f64) -> Option<Self> {
        let across = 0.0..=1.0;
        let up = -BEZIER_REACH..=BEZIER_REACH;
        (across.contains(&x1) && across.contains(&x2) && up.contains(&y1) && up.contains(&y2)).then(
            || {
                let units = |value: f64| (value * 10_000.0).round() as i32;
                Self {
                    x1: units(x1),
                    y1: units(y1),
                    x2: units(x2),
                    y2: units(y2),
                }
            },
        )
    }

    /// Whether its control points go past 0 or 1 up, which is what lets it overshoot.
    pub fn overshoots(self) -> bool {
        let up = 0..=10_000;
        !up.contains(&self.y1) || !up.contains(&self.y2)
    }

    fn points(self) -> [f64; 4] {
        [self.x1, self.y1, self.x2, self.y2].map(|units| f64::from(units) / 10_000.0)
    }

    /// The cubic through 0, `a`, `b`, 1 at `s`.
    fn cubic(a: f64, b: f64, s: f64) -> f64 {
        let a1 = 3.0 * a;
        let a2 = 3.0 * (b - 2.0 * a);
        let a3 = 1.0 - 3.0 * b + 3.0 * a;
        s * (a1 + s * (a2 + s * a3))
    }

    /// Where along the curve it is `t` across. Bracketed Newton-Raphson converges in 4-5
    /// iterations to ~1e-14 (with bisection fallback where the slope vanishes).
    fn along(self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        if t >= 1.0 {
            return 1.0;
        }
        let [x1, _, x2, _] = self.points();
        let a1 = 3.0 * x1;
        let a2 = 3.0 * (x2 - 2.0 * x1);
        let a3 = 1.0 - 3.0 * x2 + 3.0 * x1;
        let (mut low, mut high) = (0.0f64, 1.0f64);
        let mut s = t;
        for _ in 0..48 {
            let f = s * (a1 + s * (a2 + s * a3)) - t;
            if f.abs() <= 1e-13 {
                return s;
            }
            if f < 0.0 {
                low = s;
            } else {
                high = s;
            }
            if high - low <= 1e-13 {
                return 0.5 * (low + high);
            }
            let df = a1 + s * (2.0 * a2 + s * 3.0 * a3);
            if df > 1e-9 {
                let next = s - f / df;
                if next > low && next < high {
                    s = next;
                    continue;
                }
            }
            s = 0.5 * (low + high);
        }
        0.5 * (low + high)
    }

    /// Exact closed-form area `integral_0^t y(x^-1(tau)) dtau = integral_0^{s(t)} y(s) x'(s) ds`.
    /// Because `y(s)` is cubic and `x'(s)` is quadratic in `s`, their product is an exact
    /// degree-5 polynomial integrated term-by-term with zero numerical quadrature error.
    pub(crate) fn integral(self, t: f64) -> f64 {
        if t <= 0.0 {
            return 0.0;
        }
        let s = if t >= 1.0 { 1.0 } else { self.along(t) };
        let [x1, y1, x2, y2] = self.points();
        let a1 = 3.0 * x1;
        let a2 = 3.0 * (x2 - 2.0 * x1);
        let a3 = 1.0 - 3.0 * x2 + 3.0 * x1;
        let c1 = 3.0 * y1;
        let c2 = 3.0 * (y2 - 2.0 * y1);
        let c3 = 1.0 - 3.0 * y2 + 3.0 * y1;
        // y(s) * x'(s) = p1*s + p2*s^2 + p3*s^3 + p4*s^4 + p5*s^5
        let p1 = c1 * a1;
        let p2 = 2.0 * c1 * a2 + c2 * a1;
        let p3 = 3.0 * c1 * a3 + 2.0 * c2 * a2 + c3 * a1;
        let p4 = 3.0 * c2 * a3 + 2.0 * c3 * a2;
        let p5 = 3.0 * c3 * a3;
        s * s * (p1 / 2.0 + s * (p2 / 3.0 + s * (p3 / 4.0 + s * (p4 / 5.0 + s * (p5 / 6.0)))))
    }

    /// How far up the curve is when it is `t` across.
    pub fn at(self, t: f64) -> f64 {
        let [_, y1, _, y2] = self.points();
        Self::cubic(y1, y2, self.along(t))
    }

    /// The curve split where it is `t` across, as two curves that together draw it. Each half
    /// resolves independently: a flat half (where the value neither rises nor falls) returns
    /// `None` without discarding the other half. Horizontal control points are clamped to `[0, 1]`
    /// (guarding both floating-point rounding and steep S-curve sub-arcs), and vertical control
    /// points that exceed [`BEZIER_REACH`] on a near-flat half are projected onto
    /// `[-BEZIER_REACH, BEZIER_REACH]²` in the cubic Bernstein $L^2[0,1]$ metric.
    pub(crate) fn split(self, t: f64) -> (Option<Self>, Option<Self>) {
        let [x1, y1, x2, y2] = self.points();
        let s = self.along(t);
        // De Casteljau on (0,0), (x1,y1), (x2,y2), (1,1).
        let lerp = |a: f64, b: f64| a + (b - a) * s;
        let (ax, ay) = (lerp(0.0, x1), lerp(0.0, y1));
        let (bx, by) = (lerp(x1, x2), lerp(y1, y2));
        let (cx, cy) = (lerp(x2, 1.0), lerp(y2, 1.0));
        let (dx, dy) = (lerp(ax, bx), lerp(ay, by));
        let (ex, ey) = (lerp(bx, cx), lerp(by, cy));
        let (mx, my) = (lerp(dx, ex), lerp(dy, ey));
        const FLAT: f64 = 1e-6;
        // Exact L²[0,1] projection onto [-BEZIER_REACH, BEZIER_REACH]² for Bernstein basis
        // B₁(s) = 3(1-s)²s, B₂(s) = 3(1-s)s², whose Gram matrix is proportional to [[4, 3], [3, 4]].
        let project_y = |y1: f64, y2: f64| {
            let reach = -BEZIER_REACH..=BEZIER_REACH;
            if reach.contains(&y1) && reach.contains(&y2) {
                return (y1, y2);
            }
            let clamp_y = |v: f64| v.clamp(-BEZIER_REACH, BEZIER_REACH);
            let a1 = clamp_y(y1);
            let a2 = clamp_y(y2 + 0.75 * (y1 - a1));
            let b2 = clamp_y(y2);
            let b1 = clamp_y(y1 + 0.75 * (y2 - b2));
            let cost = |u1: f64, u2: f64| {
                let d1 = u1 - y1;
                let d2 = u2 - y2;
                4.0 * d1 * d1 + 6.0 * d1 * d2 + 4.0 * d2 * d2
            };
            if cost(a1, a2) <= cost(b1, b2) {
                (a1, a2)
            } else {
                (b1, b2)
            }
        };
        let half = |x1: f64, y1: f64, x2: f64, y2: f64| {
            let (y1, y2) = project_y(y1, y2);
            Self::new(x1.clamp(0.0, 1.0), y1, x2.clamp(0.0, 1.0), y2)
        };
        let head = (mx >= FLAT && my.abs() >= FLAT)
            .then(|| half(ax / mx, ay / my, dx / mx, dy / my))
            .flatten();
        let tail = (1.0 - mx >= FLAT && (1.0 - my).abs() >= FLAT)
            .then(|| {
                half(
                    (ex - mx) / (1.0 - mx),
                    (ey - my) / (1.0 - my),
                    (cx - mx) / (1.0 - mx),
                    (cy - my) / (1.0 - my),
                )
            })
            .flatten();
        (head, tail)
    }
}

impl std::fmt::Display for Bezier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let [x1, y1, x2, y2] = self.points();
        write!(f, "{x1},{y1},{x2},{y2}")
    }
}

/// How a keyframe's value moves toward the next keyframe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Interp {
    #[default]
    Linear,
    Hold,
    EaseIn,
    EaseOut,
    Ease,
    Bezier(Bezier),
}

impl Interp {
    /// The ones with names.
    pub const ALL: [Self; 5] = [
        Self::Linear,
        Self::Hold,
        Self::EaseIn,
        Self::EaseOut,
        Self::Ease,
    ];

    /// It as a document writes it: its name, or a curve's four numbers.
    pub fn name(self) -> std::borrow::Cow<'static, str> {
        match self {
            Self::Linear => "linear".into(),
            Self::Hold => "hold".into(),
            Self::EaseIn => "ease-in".into(),
            Self::EaseOut => "ease-out".into(),
            Self::Ease => "ease".into(),
            Self::Bezier(curve) => curve.to_string().into(),
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        if let Some(named) = Self::ALL.into_iter().find(|interp| interp.name() == text) {
            return Some(named);
        }
        let numbers: Vec<f64> = text
            .split(',')
            .map(|number| number.parse().ok().filter(|n: &f64| n.is_finite()))
            .collect::<Option<_>>()?;
        match numbers[..] {
            [x1, y1, x2, y2] => Bezier::new(x1, y1, x2, y2).map(Self::Bezier),
            _ => None,
        }
    }

    /// It as a curve, for those that are one. The named easings are cubics in `t`, which a curve
    /// with its control points a third of the way across each draws exactly.
    pub(crate) fn as_curve(self) -> Option<Bezier> {
        let (y1, y2) = match self {
            Self::Linear | Self::Hold => return None,
            Self::Bezier(curve) => return Some(curve),
            Self::EaseIn => (0.0, 1.0 / 3.0),
            Self::EaseOut => (2.0 / 3.0, 1.0),
            Self::Ease => (0.0, 1.0),
        };
        Bezier::new(1.0 / 3.0, y1, 2.0 / 3.0, y2)
    }

    /// How far from this keyframe to the next it is, `t` of the way across.
    pub fn curve(self, t: f64) -> f64 {
        match self {
            Self::Linear => t,
            Self::Hold => 0.0,
            Self::EaseIn => t * t,
            Self::EaseOut => 1.0 - (1.0 - t) * (1.0 - t),
            Self::Ease => t * t * (3.0 - 2.0 * t),
            Self::Bezier(curve) => curve.at(t),
        }
    }

    /// Exact closed-form integral `integral_0^t curve(u) du` for `t in [0, 1]`.
    pub(crate) fn integral(self, t: f64) -> f64 {
        match self {
            Self::Hold => 0.0,
            Self::Linear => 0.5 * t * t,
            Self::EaseIn => (t * t * t) / 3.0,
            Self::EaseOut => t * t - (t * t * t) / 3.0,
            Self::Ease => t * t * t * (1.0 - 0.5 * t),
            Self::Bezier(curve) => curve.integral(t),
        }
    }

    /// Split this interpolation at `t` across `(0, 1)` into `(head, tail)`.
    /// Curves and named easings split via De Casteljau on each half independently
    /// (a flat half falls back to [`Self::Linear`]); `Linear` and `Hold` stay as
    /// they are on both sides.
    pub(crate) fn split(self, t: f64) -> (Self, Self) {
        let Some(curve) = self.as_curve() else {
            return (self, self);
        };
        let (head, tail) = curve.split(t);
        (
            head.map_or(Self::Linear, Self::Bezier),
            tail.map_or(Self::Linear, Self::Bezier),
        )
    }
}

/// A keyframe at a time relative to the start of its clip.
#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    pub at: Time,
    pub value: Value,
    pub interp: Interp,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Param {
    Static(Value),
    /// Keyframes in strictly increasing time order.
    Animated(Vec<Keyframe>),
    /// A number worked out from the clip's time (`rotation=(t*90)`).
    Expr(crate::expr::Expression),
}

impl Param {
    /// Whether it may give different values at different times.
    pub fn varies(&self) -> bool {
        match self {
            Self::Static(_) => false,
            Self::Animated(_) => true,
            Self::Expr(expression) => !expression.is_constant(),
        }
    }

    /// Whether this parameter is an expression that reads an audio-reactive signal.
    pub fn reads_audio(&self) -> bool {
        matches!(self, Self::Expr(expression) if expression.reads_audio())
    }

    /// Append every sound track id referenced by audio-reactive expressions in this parameter.
    pub fn audio_tracks(&self, out: &mut Vec<String>) {
        if let Self::Expr(expression) = self {
            expression.audio_tracks(out);
        }
    }

    /// Rewrite sound track ids inside audio-reactive expressions in place.
    pub fn rename_audio_tracks(&mut self, rename: &impl Fn(&str) -> Option<String>) {
        if let Self::Expr(expression) = self {
            expression.rename_audio_tracks(rename);
        }
    }

    /// Bind a precomputed sequence audio table onto this parameter if it is an audio-reactive
    /// expression.
    pub fn bind_audio(
        &mut self,
        table: &std::sync::Arc<crate::expr::AudioTable>,
        clip_start: Time,
    ) {
        if let Self::Expr(expression) = self {
            expression.bind_audio(table.clone(), clip_start);
        }
    }

    /// The value at `at`, clip-relative. Before the first keyframe and after
    /// the last, the nearest keyframe's value holds.
    pub fn value_at(&self, at: Time) -> Value {
        let keys = match self {
            Self::Static(value) => return value.clone(),
            Self::Expr(expression) => return Value::Number(expression.value_at(at)),
            Self::Animated(keys) => keys,
        };
        let next = keys.partition_point(|key| key.at <= at);
        match (next.checked_sub(1).map(|i| &keys[i]), keys.get(next)) {
            (None, Some(first)) => first.value.clone(),
            (Some(last), None) => last.value.clone(),
            // A key of cage handles is its own text at its own time. A curve finds its way by
            // halving, which at the key is a little past 0, and handles blended that little are
            // the same turn written with other angles.
            (Some(left), Some(_)) if at == left.at && matches!(left.value, Value::Text(_)) => {
                left.value.clone()
            }
            (Some(left), Some(right)) => {
                let span = (right.at - left.at).flicks() as f64;
                let t = (at - left.at).flicks() as f64 / span;
                left.value.interpolate(&right.value, left.interp.curve(t))
            }
            (None, None) => unreachable!("animated parameters have keyframes"),
        }
    }

    /// Move every keyframe by `delta`, as when a clip's head is trimmed.
    pub fn shifted(&self, delta: Time) -> Self {
        match self {
            Self::Static(_) => self.clone(),
            // Keys moved by `delta` show at `at` what they showed at `at - delta`.
            Self::Expr(expression) => Self::Expr(expression.starting(Time::ZERO - delta)),
            Self::Animated(keys) => Self::Animated(
                keys.iter()
                    .map(|key| Keyframe {
                        at: key.at + delta,
                        ..key.clone()
                    })
                    .collect(),
            ),
        }
    }

    /// Split at clip-relative `at`. Each half gets a keyframe at the cut that
    /// carries the evaluated value, so both halves animate exactly as before.
    pub fn split(&self, at: Time) -> (Self, Self) {
        let keys = match self {
            Self::Static(_) => return (self.clone(), self.clone()),
            Self::Expr(expression) => {
                return (self.clone(), Self::Expr(expression.starting(at)));
            }
            Self::Animated(keys) => keys,
        };
        let value = self.value_at(at);
        let before = keys.iter().rev().find(|key| key.at <= at);
        let after = keys.iter().find(|key| key.at > at);
        let interp = before.map_or(Interp::Linear, |key| key.interp);
        // A curve cut in two is two curves, which together draw it. So is a named easing, which is
        // a curve with a name.
        let cut = match (before, after) {
            (Some(left), Some(right)) if left.at < at => {
                let span = (right.at - left.at).flicks() as f64;
                Some(interp.split((at - left.at).flicks() as f64 / span))
            }
            _ => None,
        };
        let boundary = |at, interp| Keyframe {
            at,
            value: value.clone(),
            interp,
        };
        let mut left: Vec<_> = keys.iter().filter(|key| key.at < at).cloned().collect();
        if let (Some((head, _)), Some(last)) = (cut, left.last_mut()) {
            last.interp = head;
        }
        left.push(boundary(at, interp));
        let tail_interp = cut.map_or(interp, |(_, tail)| tail);
        let mut right = vec![boundary(Time::ZERO, tail_interp)];
        right.extend(keys.iter().filter(|key| key.at > at).map(|key| Keyframe {
            at: key.at - at,
            ..key.clone()
        }));
        (Self::Animated(left), Self::Animated(right))
    }

    /// The same motion with a keyframe at each of `times` too, for a program that keys several
    /// parameters on the same frames: a curve a new keyframe falls on is cut there as
    /// [`Self::split`] cuts one. One value throughout, or an expression, is as it was.
    pub fn keyed_at(&self, times: &[Time]) -> Self {
        let mut out = self.clone();
        for &at in times {
            let Self::Animated(keys) = &out else {
                return out;
            };
            if keys.iter().any(|key| key.at == at) {
                continue;
            }
            let (Self::Animated(mut keys), Self::Animated(after)) = out.split(at) else {
                return out;
            };
            // Each half ends on the cut: the later half's key is the one that goes on from it.
            keys.pop();
            keys.extend(after.into_iter().map(|key| Keyframe {
                at: key.at + at,
                ..key
            }));
            out = Self::Animated(keys);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handles::{self, Handle};
    use crate::time::Rate;
    use gauge_geom::lie::Quat;
    use proptest::prelude::*;

    fn frames(n: i64) -> Time {
        Rate::FPS_24.time_of(n)
    }

    fn curve(text: &str) -> Interp {
        Interp::parse(text).unwrap_or_else(|| panic!("{text}"))
    }

    /// One key's cage handles as a document writes them: one to three of four joints.
    fn handles_key() -> impl Strategy<Value = String> {
        let number = || (-200i32..200).prop_map(|hundredths| f64::from(hundredths) / 100.0);
        let angle = || (-170i32..170).prop_map(f64::from);
        let handle = (
            prop_oneof![Just("0"), Just("1"), Just("top"), Just("arm_l")],
            [number(), number(), number()],
            proptest::option::of([angle(), angle(), angle()]),
        )
            .prop_map(|(target, by, turn)| Handle {
                target: target.to_owned(),
                by,
                turn,
            });
        proptest::collection::vec(handle, 1..4).prop_map(|mut key| {
            let mut seen = std::collections::HashSet::new();
            key.retain(|handle| seen.insert(handle.target.clone()));
            handles::print(&key)
        })
    }

    /// Every way a key leaves for the next, a curve that overshoots among them.
    fn any_interp() -> impl Strategy<Value = Interp> {
        let named = proptest::sample::select(Interp::ALL.to_vec());
        let curved = (0.0..=1.0f64, -1.0..2.0f64, 0.0..=1.0f64, -1.0..2.0f64).prop_map(
            |(x1, y1, x2, y2)| Interp::Bezier(Bezier::new(x1, y1, x2, y2).expect("a curve")),
        );
        prop_oneof![named, curved]
    }

    /// Keyframed cage handles: two to five keys, some frames apart, all of them linear where
    /// `linear`.
    fn keyed_handles(linear: bool) -> impl Strategy<Value = Param> {
        let interp = move || {
            if linear {
                Just(Interp::Linear).boxed()
            } else {
                any_interp().boxed()
            }
        };
        proptest::collection::vec((1i64..40, handles_key(), interp()), 2..6).prop_map(|keys| {
            let mut at = -1;
            let keys = keys.into_iter().map(|(gap, value, interp)| {
                at += gap;
                Keyframe {
                    at: frames(at),
                    value: Value::Text(value),
                    interp,
                }
            });
            Param::Animated(keys.collect())
        })
    }

    fn text(value: Value) -> String {
        match value {
            Value::Text(text) => text,
            other => panic!("{other:?} is not a text"),
        }
    }

    /// Whether two keys' handles put every joint in the same place: what one does not name,
    /// the other leaves where it is.
    fn same_pose(a: &str, b: &str) -> bool {
        let (a, b) = (
            handles::parse_key(a).expect("a key"),
            handles::parse_key(b).expect("a key"),
        );
        let turn = |handle: Option<&Handle>| {
            handle
                .and_then(|handle| handle.turn)
                .map_or(Quat::IDENTITY, |[rx, ry, rz]| {
                    Quat::from_euler_yxz_deg(rx, ry, rz)
                })
        };
        a.iter().chain(&b).all(|handle| {
            let named = |key: &[Handle]| key.iter().find(|h| h.target == handle.target).cloned();
            let (one, other) = (named(&a), named(&b));
            let moved = |h: &Option<Handle>, axis: usize| h.as_ref().map_or(0.0, |h| h.by[axis]);
            let (p, q) = (turn(one.as_ref()), turn(other.as_ref()));
            let dot = p.w * q.w + p.x * q.x + p.y * q.y + p.z * q.z;
            (0..3).all(|axis| (moved(&one, axis) - moved(&other, axis)).abs() < 1e-9)
                && 2.0 * dot.abs().min(1.0).acos() < 1e-6
        })
    }

    proptest! {
        /// At a key's time keyed handles are that key as it is written, whatever curve leaves
        /// it, and between two keys they are the two blended as far as the curve has gone.
        #[test]
        fn keyed_handles_are_each_key_at_its_time_and_blend_between(param in keyed_handles(false)) {
            let Param::Animated(keys) = &param else { unreachable!() };
            for pair in keys.windows(2) {
                let (left, right) = (&pair[0], &pair[1]);
                prop_assert_eq!(&param.value_at(left.at), &left.value);
                prop_assert_eq!(&param.value_at(right.at), &right.value);
                let (from, to) = (text(left.value.clone()), text(right.value.clone()));
                let span = (right.at - left.at).flicks() as f64;
                let mut at = left.at + frames(1);
                while at < right.at {
                    let t = (at - left.at).flicks() as f64 / span;
                    let blended = handles::blend_keys(&from, &to, left.interp.curve(t));
                    prop_assert_eq!(Some(text(param.value_at(at))), blended);
                    at += frames(1);
                }
            }
            let (first, last) = (&keys[0], &keys[keys.len() - 1]);
            prop_assert_eq!(&param.value_at(first.at - frames(5)), &first.value);
            prop_assert_eq!(&param.value_at(last.at + frames(5)), &last.value);
        }

        /// Cut anywhere, keyed handles are the same text on both sides of the cut as they were
        /// there before it, and each side is still keys the catalog takes.
        #[test]
        fn keyed_handles_cut_anywhere_are_the_same_at_the_cut(
            param in keyed_handles(false),
            cut in -3i64..200,
        ) {
            let def = crate::ParamDef::handles("handles");
            prop_assert_eq!(def.check(&param), Ok(()));
            let cut = frames(cut);
            let there = param.value_at(cut);
            let (head, tail) = param.split(cut);
            prop_assert_eq!(&head.value_at(cut), &there);
            prop_assert_eq!(&tail.value_at(Time::ZERO), &there);
            prop_assert_eq!(def.check(&head), Ok(()));
            prop_assert_eq!(def.check(&tail), Ok(()));
        }

        /// Between linear keys a cut changes nothing anywhere: each side puts every joint
        /// where the uncut handles had it.
        #[test]
        fn linear_keyed_handles_cut_anywhere_pose_the_same_throughout(
            param in keyed_handles(true),
            cut in 0i64..120,
        ) {
            let (head, tail) = param.split(frames(cut));
            for at in 0..=cut {
                let (was, is) = (text(param.value_at(frames(at))), text(head.value_at(frames(at))));
                prop_assert!(same_pose(&was, &is), "head at {}: {} became {}", at, was, is);
            }
            for at in 0..160 {
                let was = text(param.value_at(frames(cut + at)));
                let is = text(tail.value_at(frames(at)));
                prop_assert!(same_pose(&was, &is), "tail at {}: {} became {}", at, was, is);
            }
        }
    }

    proptest! {
        /// Keyed on more frames, a number has a key on each of them and moves as it did: where
        /// it was before on every frame, to what cutting a curve keeps of it.
        #[test]
        fn a_number_keyed_on_more_frames_moves_as_before(
            keys in proptest::collection::btree_map(
                0i64..12,
                (-100i32..100, 0usize..9),
                1..5,
            ),
            more in proptest::collection::btree_set(-2i64..14, 0..6),
        ) {
            let eases = [
                "linear", "hold", "ease", "ease-in", "ease-out",
                "0.2,0.8,0.4,1", "0.7,0,0.3,1", "0.42,0,0.58,1", "0.3,1.3,0.7,0.9",
            ];
            let param = Param::Animated(
                keys.iter()
                    .map(|(at, (tenths, ease))| Keyframe {
                        at: frames(at * 8),
                        value: Value::Number(f64::from(*tenths) / 10.0),
                        interp: curve(eases[*ease]),
                    })
                    .collect(),
            );
            let times: Vec<Time> = more.iter().map(|at| frames(at * 8 + 3)).collect();
            let keyed = param.keyed_at(&times);
            let Param::Animated(all) = &keyed else { unreachable!() };
            prop_assert_eq!(all.len(), keys.len() + times.len());
            prop_assert!(all.windows(2).all(|pair| pair[0].at < pair[1].at));
            for at in &times {
                prop_assert!(all.iter().any(|key| key.at == *at));
            }
            for at in -20..120 {
                let was = param.value_at(frames(at)).as_number().unwrap();
                let is = keyed.value_at(frames(at)).as_number().unwrap();
                prop_assert!((was - is).abs() < 4e-2, "at {}: {} became {}", at, was, is);
            }
        }
    }

    #[test]
    fn a_curve_reads_and_prints_as_it_is_written() {
        for text in [
            "0.25,0.1,0.25,1",
            "0,0,1,1",
            "0.5,-0.4,0.5,1.4",
            "0.1234,1,0.8765,0",
        ] {
            assert_eq!(curve(text).name(), text);
        }
        assert_eq!(curve(".5,0,.5,1").name(), "0.5,0,0.5,1");
        assert_eq!(curve("ease"), Interp::Ease);
        assert_eq!(Interp::Ease.name(), "ease");
        for refused in [
            "bounce",
            "1,2,3",
            "0.1,0.2,0.3,0.4,0.5",
            "-0.1,0,0.5,1",
            "0.5,0,1.1,1",
            "0.5,9,0.5,1",
            "0.5,NaN,0.5,1",
            "",
        ] {
            assert_eq!(Interp::parse(refused), None, "{refused}");
        }
    }

    #[test]
    fn a_curve_cut_anywhere_draws_the_same_on_both_sides() {
        for text in [
            "0.2,0.8,0.4,1",
            "0.7,0,0.3,1",
            "0.42,0,0.58,1",
            "0.3,1.3,0.7,0.9",
        ] {
            let param = Param::Animated(vec![
                Keyframe {
                    at: frames(0),
                    value: Value::Number(10.0),
                    interp: curve(text),
                },
                Keyframe {
                    at: frames(48),
                    value: Value::Number(20.0),
                    interp: Interp::Linear,
                },
            ]);
            for cut in [1, 12, 24, 37, 47] {
                let (left, right) = param.split(frames(cut));
                let number = |p: &Param, at: i64| p.value_at(frames(at)).as_number().unwrap();
                for at in 0..=cut {
                    let (a, b) = (number(&left, at), number(&param, at));
                    assert!((a - b).abs() < 2e-2, "{text} cut {cut} at {at}: {a} {b}");
                }
                for at in 0..=48 - cut {
                    let (a, b) = (number(&right, at), number(&param, at + cut));
                    assert!((a - b).abs() < 2e-2, "{text} cut {cut} at {at}: {a} {b}");
                }
            }
        }
    }

    #[test]
    fn repeated_cuts_on_overshoot_ripple_keep_tail_exact() {
        // Reproduces proptest seed where the second cut lands across the near-flat ripple of
        // `0.3,1.3,0.7,0.9`: the head half's vertical handle overflows `BEZIER_REACH`, which must
        // not discard the exact tail curve or revert either half to the unsplit curve.
        let param = Param::Animated(vec![
            Keyframe {
                at: frames(0),
                value: Value::Number(-4.4),
                interp: curve("0.3,1.3,0.7,0.9"),
            },
            Keyframe {
                at: frames(56),
                value: Value::Number(0.0),
                interp: Interp::Linear,
            },
        ]);
        let keyed = param.keyed_at(&[frames(35), frames(51)]);
        let Param::Animated(keys) = &keyed else {
            unreachable!()
        };
        assert!(matches!(keys[2].interp, Interp::Bezier(_)));
        for at in -4..=60 {
            let was = param.value_at(frames(at)).as_number().unwrap();
            let is = keyed.value_at(frames(at)).as_number().unwrap();
            let limit = if (51..=56).contains(&at) { 1e-4 } else { 1e-2 };
            assert!((was - is).abs() < limit, "at {at}: {was} became {is}");
        }

        // Splitting a curve at a flat-value crossing (`y(t) == 1.0`, `|1 - my| < FLAT`) falls
        // back to `Linear` on the flat tail only, keeping the head curve exact and leaving the
        // head's trailing boundary key with the original `interp`.
        let crossing = Bezier::new(0.25, 1.5, 0.75, 1.0).unwrap();
        let (mut lo, mut hi) = (0.1f64, 0.9f64);
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if crossing.at(mid) < 1.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (head_curve, tail_curve) = crossing.split(0.5 * (lo + hi));
        assert!(head_curve.is_some());
        assert!(tail_curve.is_none());

        let (left, right) = Param::Animated(vec![
            Keyframe {
                at: frames(0),
                value: Value::Number(0.0),
                interp: Interp::Ease,
            },
            Keyframe {
                at: frames(24),
                value: Value::Number(10.0),
                interp: Interp::Linear,
            },
        ])
        .split(frames(12));
        let Param::Animated(left_keys) = left else {
            unreachable!()
        };
        let Param::Animated(right_keys) = right else {
            unreachable!()
        };
        assert_eq!(left_keys.last().unwrap().interp, Interp::Ease);
        assert!(matches!(right_keys[0].interp, Interp::Bezier(_)));
    }
}
