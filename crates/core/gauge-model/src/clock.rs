//! One clock's time on another's: the map a time takes from a sequence down to what plays there,
//! from a clip's own time to a part of a model, from a world's time to an object's.
//!
//! A [`ClockMorphism`] is a run of pieces, each a monotone map of time. Those whose speed is a
//! ratio ([`Affine`]: an offset, a constant speed, a cut) are exact on flicks: they compose and
//! invert over the rationals, and the frame a run of them lands on is worked out before any
//! rounding. A clip that ramps carries its [`Speed`](crate::Speed), a clip of a nested sequence
//! holds each of that sequence's frames for as long as it shows, and a clock a world or a model
//! keeps in seconds runs as an `f64` runs. Composing two morphisms joins their runs, and exact
//! pieces that meet become one wherever that one keeps exactly.
//!
//! A source that ends is asked for past its end and before its start: what it plays there is
//! [`PastEnd`]. And from one frame asked for to the next, [`continuity`] says what kind of step it
//! was: the next frame of a shot, a cut, a seek, an edit, or a drag.

use crate::model::{Clip, Content, Project, Sequence, TrackKind};
use crate::time::{Rate, Time, FLICKS_PER_SECOND, MAX_TIME};
use crate::time_map::TimeMap;
use crate::Id;

/// The largest slope and denominator an [`Affine`] keeps, and the largest offset: within them
/// every step of applying one fits an `i128`.
const MOST_SLOPE: u128 = 1 << 62;
const MOST_OFFSET: u128 = 1 << 125;

/// An exact map of time: `t ↦ (a·t + b) / d` on flicks, over the rationals, with `a` not zero.
/// Kept reduced with `d` positive, so two maps are the same map exactly when they are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Affine {
    a: i128,
    b: i128,
    d: i128,
}

impl Affine {
    pub const IDENTITY: Self = Self { a: 1, b: 0, d: 1 };

    /// Time moved on by `by`.
    pub fn offset(by: Time) -> Self {
        Self {
            a: 1,
            b: i128::from(by.flicks()),
            d: 1,
        }
    }

    /// The map that takes `from` to `to` and runs `num / den` as fast from there, backwards where
    /// that is negative. `None` for a speed of zero or a denominator of zero, and for one too fine
    /// to keep exactly.
    pub fn new(from: Time, to: Time, num: i64, den: i64) -> Option<Self> {
        // to + (t − from)·num/den = (num·t + to·den − from·num) / den
        let (num, den) = (i128::from(num), i128::from(den));
        let b = i128::from(to.flicks())
            .checked_mul(den)?
            .checked_sub(i128::from(from.flicks()).checked_mul(num)?)?;
        Self::reduced(num, b, den)
    }

    fn reduced(a: i128, b: i128, d: i128) -> Option<Self> {
        if a == 0 || d == 0 {
            return None;
        }
        let sign = d.signum();
        let divisor = gcd(gcd(a.unsigned_abs(), b.unsigned_abs()), d.unsigned_abs());
        let (a, b, d) = (
            sign * a / divisor as i128,
            sign * b / divisor as i128,
            sign * d / divisor as i128,
        );
        (a.unsigned_abs() <= MOST_SLOPE
            && d.unsigned_abs() <= MOST_SLOPE
            && b.unsigned_abs() <= MOST_OFFSET)
            .then_some(Self { a, b, d })
    }

    /// This map, then `next`: exact, or `None` where the result is too fine to keep exactly.
    pub fn then(self, next: Self) -> Option<Self> {
        // (a₂·(a₁·t + b₁)/d₁ + b₂)/d₂ = (a₂a₁·t + a₂b₁ + b₂d₁) / (d₁d₂)
        let a = next.a.checked_mul(self.a)?;
        let b = next
            .a
            .checked_mul(self.b)?
            .checked_add(next.b.checked_mul(self.d)?)?;
        let d = next.d.checked_mul(self.d)?;
        Self::reduced(a, b, d)
    }

    /// The map back: `t ↦ (d·t − b) / a`.
    pub fn inverse(self) -> Self {
        // The bounds are the same both ways round, so the inverse always keeps.
        Self::reduced(self.d, -self.b, self.a).expect("an affine map's inverse keeps its bounds")
    }

    /// Whether it runs time backwards.
    pub const fn is_reverse(self) -> bool {
        self.a < 0
    }

    /// How fast it runs: its slope, negative backwards.
    pub fn rate(self) -> f64 {
        self.a as f64 / self.d as f64
    }

    /// Where it takes `t`, exactly: a numerator over a positive denominator, in flicks.
    pub fn exact(self, t: Time) -> (i128, i128) {
        (self.a * i128::from(t.flicks()) + self.b, self.d)
    }

    /// Where it takes `t`, to the nearest flick, halves away from zero.
    pub fn apply(self, t: Time) -> Time {
        let (num, den) = self.exact(t);
        let half = den / 2;
        let rounded = if num >= 0 {
            (num + half) / den
        } else {
            (num - half) / den
        };
        Time::from_flicks(rounded.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64)
    }

    /// The frame, at `rate`, of what it takes `t` to: the one whose display starts at or before
    /// the exact position, or, running backwards, the one showing just before it, so the frame
    /// shown over `[t, t + dt)` is the frame its image falls in. Worked out before any rounding.
    pub fn frame(self, t: Time, rate: Rate) -> i64 {
        // A rate's frame is a whole number of flicks, so `position / (d · frame)` is the frame
        // count exactly.
        let (position, den) = self.exact(t);
        let per = den * i128::from(rate.frame_duration().flicks());
        let frame = if self.is_reverse() {
            -(-position).div_euclid(per) - 1
        } else {
            position.div_euclid(per)
        };
        frame.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }
}

const fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let rest = a % b;
        a = b;
        b = rest;
    }
    if a == 0 {
        1
    } else {
        a
    }
}

/// A source's time past its end, or before its start: what it plays there.
///
/// A motion is taken as two parts: its cycle, what its limbs do ([`PastEnd::within`]), and its
/// drift, how far its whole has travelled ([`PastEnd::travel`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PastEnd {
    /// The end it is past, for as long as it is asked.
    Held,
    /// Itself again, from its start, as often as it is asked.
    Again,
    /// Its cycle again, as [`PastEnd::Again`], while its whole runs on from its end the way it
    /// was going.
    Extrapolate,
    /// Its cycle held at its end, as [`PastEnd::Held`], while its whole runs on from its end and
    /// slows to a stop.
    Rest,
}

impl PastEnd {
    /// Where in a source `length` seconds long the second `seconds` of its cycle is: where it
    /// is, within the source, and past either end at that end, or as far into another round. A
    /// source of no length has its start alone.
    pub fn within(self, seconds: f64, length: f64) -> f64 {
        match self {
            Self::Again | Self::Extrapolate
                if length > 0.0 && !(0.0..=length).contains(&seconds) =>
            {
                seconds.rem_euclid(length)
            }
            Self::Held | Self::Again | Self::Extrapolate | Self::Rest => seconds.clamp(0.0, length),
        }
    }

    /// Where a source `length` seconds long has travelled to by `seconds`, and how far past its
    /// end it has run on: before its start at its start, within it where it is, and past its end
    /// at its end, or into another round for one that goes round. Only one that runs on from its
    /// end ([`PastEnd::Extrapolate`], [`PastEnd::Rest`]) has run on, by the time past its end.
    pub fn travel(self, seconds: f64, length: f64) -> (f64, f64) {
        if length > 0.0 && seconds > length {
            match self {
                Self::Again => (seconds.rem_euclid(length), 0.0),
                Self::Held => (length, 0.0),
                Self::Extrapolate | Self::Rest => (length, seconds - length),
            }
        } else {
            (seconds.max(0.0), 0.0)
        }
    }

    /// Which of a source's `count` frames frame `index` of it is: within it where it is, and
    /// past either end the frame at that end, or as far into another round.
    pub fn frame(self, index: i64, count: i64) -> i64 {
        match self {
            Self::Again | Self::Extrapolate if count > 0 => index.rem_euclid(count),
            Self::Held | Self::Again | Self::Extrapolate | Self::Rest => {
                index.clamp(0, count.max(1) - 1)
            }
        }
    }
}

/// One monotone piece of a [`ClockMorphism`].
#[derive(Clone, Debug, PartialEq)]
enum Piece<'a> {
    /// Exact on flicks.
    Exact(Affine),
    /// A clip's map from the time of its sequence onto its source ([`TimeMap::source`]).
    Clip(TimeMap<'a>),
    /// The way back from a clip's source onto the time of its sequence
    /// ([`TimeMap::played_at`]).
    Back(TimeMap<'a>),
    /// A clip of a nested sequence, onto the start of the frame of that sequence it shows
    /// ([`TimeMap::nested`]).
    Nested(TimeMap<'a>, Rate),
    /// A clock kept in seconds that runs this many times as fast, or, `slower`, that many times
    /// as slow.
    Scaled { by: f64, slower: bool },
    /// A clock kept in seconds that is this many seconds on.
    Shifted(f64),
}

impl Piece<'_> {
    fn apply(&self, t: Time) -> Time {
        match self {
            Self::Exact(map) => map.apply(t),
            Self::Clip(map) => map.source(t),
            Self::Back(map) => map.played_at(t),
            Self::Nested(map, rate) => map.nested(t, *rate),
            Self::Scaled { .. } | Self::Shifted(_) => {
                seconds_to_time(self.apply_seconds(t.seconds()))
            }
        }
    }

    /// Where its inverse takes `t`: [`Piece::inverse`] applied, without making it.
    fn back(&self, t: Time) -> Time {
        match self {
            Self::Exact(map) => map.inverse().apply(t),
            Self::Clip(map) | Self::Nested(map, _) => map.played_at(t),
            Self::Back(map) => map.source(t),
            Self::Scaled { by, slower } => Self::Scaled {
                by: *by,
                slower: !slower,
            }
            .apply(t),
            Self::Shifted(by) => Self::Shifted(-by).apply(t),
        }
    }

    fn apply_seconds(&self, seconds: f64) -> f64 {
        match self {
            Self::Exact(map) => {
                let per = FLICKS_PER_SECOND as f64;
                (map.a as f64 * (seconds * per) + map.b as f64) / map.d as f64 / per
            }
            Self::Clip(map) => map.source_seconds(seconds - map.start().seconds()),
            Self::Back(_) | Self::Nested(..) => self.apply(seconds_to_time(seconds)).seconds(),
            Self::Scaled { by, slower: false } => seconds * by,
            Self::Scaled { by, slower: true } => seconds / by,
            Self::Shifted(by) => seconds + by,
        }
    }

    /// The exact map it is, where it is one.
    fn exact(&self) -> Option<Affine> {
        match self {
            Self::Exact(map) => Some(*map),
            Self::Clip(map) => map.exact(),
            Self::Back(map) => map.exact().map(Affine::inverse),
            Self::Nested(..) | Self::Scaled { .. } | Self::Shifted(_) => None,
        }
    }

    fn inverse(&self) -> Self {
        match self {
            Self::Exact(map) => Self::Exact(map.inverse()),
            Self::Clip(map) | Self::Nested(map, _) => Self::Back(map.clone()),
            Self::Back(map) => Self::Clip(map.clone()),
            Self::Scaled { by, slower } => Self::Scaled {
                by: *by,
                slower: !slower,
            },
            Self::Shifted(by) => Self::Shifted(-by),
        }
    }

    /// How fast it runs at `t`, negative backwards. A nested sequence's frames are held each for
    /// as long as it shows, and it runs as the clip holding it plays.
    fn rate_at(&self, t: Time) -> f64 {
        match self {
            Self::Exact(map) => map.rate(),
            Self::Clip(map) | Self::Nested(map, _) => playing_rate(map, t),
            Self::Back(map) => 1.0 / playing_rate(map, map.played_at(t)),
            Self::Scaled { by, slower: false } => *by,
            Self::Scaled { by, slower: true } => 1.0 / by,
            Self::Shifted(_) => 1.0,
        }
    }
}

fn playing_rate(map: &TimeMap<'_>, at: Time) -> f64 {
    let speed = map.speed().at(map.time(at));
    if map.is_reverse() {
        -speed
    } else {
        speed
    }
}

/// The nearest flick to `seconds`, held at the edge of the times a document can say.
fn seconds_to_time(seconds: f64) -> Time {
    Time::from_seconds(seconds).unwrap_or(if seconds.is_nan() {
        Time::ZERO
    } else if seconds > 0.0 {
        MAX_TIME
    } else {
        -MAX_TIME
    })
}

/// A monotone map from one clock's time to another's, piece after piece: exact where its pieces
/// are ([`Affine`], clips at one speed), a clip's [`Speed`](crate::Speed) ramp where they are
/// not, and a held frame where a nested sequence shows one.
///
/// [`ClockMorphism::then`] composes two, with [`ClockMorphism::identity`] its unit.
/// [`ClockMorphism::inverse`] is the way back over where it runs, which skips the frames a
/// nested sequence holds and takes it as running smoothly.
///
/// Composing is associative as a map over the rationals: however three morphisms are bracketed,
/// the result has the same pieces that are not exact, in the same order, and each run of exact
/// pieces between them makes the same map. Exact pieces that meet are joined, but only where the
/// map they make keeps within the bounds of an [`Affine`]; where it would not, they stay apart,
/// and [`ClockMorphism::apply`] rounds to the flick once per piece. So two bracketings give the
/// same morphism, and the same times to the flick, wherever each run of exact pieces they make
/// joins into one; where a run stays in pieces, they may split it at different places, and their
/// times may then differ by that rounding.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClockMorphism<'a> {
    /// Applied first to last. None is the identity, and two exact pieces are side by side only
    /// where the one map they make would be too fine to keep exactly.
    pieces: Vec<Piece<'a>>,
}

/// A clip's map from the time of a sequence above its own: down the clips that hold, one in the
/// next, the sequence the clip is in, then by the clip itself.
pub type TimeChain<'a> = ClockMorphism<'a>;

impl<'a> ClockMorphism<'a> {
    /// The map that leaves time as it is.
    pub fn identity() -> Self {
        Self { pieces: Vec::new() }
    }

    /// An exact map.
    pub fn exact(map: Affine) -> Self {
        Self::identity().push(Piece::Exact(map))
    }

    /// Time moved on by `by`.
    pub fn offset(by: Time) -> Self {
        Self::exact(Affine::offset(by))
    }

    /// A clip's map from the time of its sequence onto its media or nested sequence.
    pub fn clip(map: TimeMap<'a>) -> Self {
        Self::identity().push(Piece::Clip(map))
    }

    /// A clip of a nested sequence at `rate`: from the time of the sequence it is in to the
    /// start of the frame of the nested one it shows.
    pub fn nested(map: TimeMap<'a>, rate: Rate) -> Self {
        Self::identity().push(Piece::Nested(map, rate))
    }

    /// A clock kept in seconds that runs `by` times as fast: a part of a model, or the object of
    /// a world, played at its own speed.
    pub fn scaled(by: f64) -> Self {
        Self::identity().push(Piece::Scaled { by, slower: false })
    }

    /// A clock kept in seconds that is `by` seconds on.
    pub fn shifted(by: f64) -> Self {
        Self::identity().push(Piece::Shifted(by))
    }

    /// The map of `clip` from the time of the sequence the first of `holders` is in. `holders`
    /// run from the outermost in, each with the rate of the sequence it holds; with none it is
    /// the clip's own map.
    pub fn new(holders: Vec<(TimeMap<'a>, Rate)>, clip: TimeMap<'a>) -> Self {
        holders
            .into_iter()
            .map(|(holder, rate)| Piece::Nested(holder, rate))
            .chain([Piece::Clip(clip)])
            .fold(Self::identity(), Self::push)
    }

    /// This map, then `next`: associative over the rationals, and to the flick wherever the exact
    /// pieces that meet join into one (see [`ClockMorphism`]).
    pub fn then(self, next: Self) -> Self {
        next.pieces.into_iter().fold(self, Self::push)
    }

    /// `piece` after these: an exact one joined with the exact ones before it, one after
    /// another, for as long as what they make keeps exactly, so that two exact maps left apart
    /// may join once a third has made them one that keeps.
    fn push(mut self, piece: Piece<'a>) -> Self {
        let Piece::Exact(mut map) = piece else {
            self.pieces.push(piece);
            return self;
        };
        while let Some(Piece::Exact(last)) = self.pieces.last() {
            let Some(joined) = last.then(map) else {
                break;
            };
            map = joined;
            self.pieces.pop();
        }
        if map != Affine::IDENTITY {
            self.pieces.push(Piece::Exact(map));
        }
        self
    }

    /// The way back, over where it runs.
    pub fn inverse(&self) -> Self {
        self.pieces
            .iter()
            .rev()
            .map(Piece::inverse)
            .fold(Self::identity(), Self::push)
    }

    /// Where it takes `at`, to the flick.
    pub fn apply(&self, at: Time) -> Time {
        self.pieces.iter().fold(at, |at, piece| piece.apply(at))
    }

    /// Where it takes second `seconds`, as near as an `f64` comes: for what asks between frames
    /// or at every sample, and for a clock kept in seconds.
    pub fn apply_seconds(&self, seconds: f64) -> f64 {
        self.pieces
            .iter()
            .fold(seconds, |seconds, piece| piece.apply_seconds(seconds))
    }

    /// How fast it runs at `at`, negative backwards: the speed a shot plays at there.
    pub fn rate_at(&self, at: Time) -> f64 {
        let mut rate = 1.0;
        let mut at = at;
        for piece in &self.pieces {
            rate *= piece.rate_at(at);
            at = piece.apply(at);
        }
        rate
    }

    /// The frame of a source at `rate` it shows at `at`: the one whose display starts at or
    /// before the source position, or, played backwards, the one showing just before it. Its
    /// exact pieces at the end are taken as one, and the frame worked out before any rounding.
    pub fn frame(&self, at: Time, rate: Rate) -> i64 {
        let mut exact = Affine::IDENTITY;
        let mut first = self.pieces.len();
        while let Some(joined) = first
            .checked_sub(1)
            .and_then(|last| self.pieces[last].exact())
            .and_then(|map| map.then(exact))
        {
            exact = joined;
            first -= 1;
        }
        if first == self.pieces.len() {
            // A clip that ramps counts its own frames.
            if let Some(Piece::Clip(map)) = self.pieces.last() {
                return map.frame(self.own(at), rate);
            }
        }
        let before = self.pieces[..first]
            .iter()
            .fold(at, |at, piece| piece.apply(at));
        exact.frame(before, rate)
    }

    /// The clip it ends on, whose source it maps onto.
    pub fn last_clip(&self) -> Option<&TimeMap<'a>> {
        match self.pieces.last() {
            Some(Piece::Clip(map)) => Some(map),
            _ => None,
        }
    }

    /// The time it takes `at` to before the clip it ends on: for a clip down a chain of nested
    /// sequences, the time of the sequence it is in.
    pub fn own(&self, at: Time) -> Time {
        let before = match self.pieces.last() {
            Some(Piece::Clip(_)) => &self.pieces[..self.pieces.len() - 1],
            _ => &self.pieces[..],
        };
        before.iter().fold(at, |at, piece| piece.apply(at))
    }

    /// Where it would take a time to `source`, were each nested sequence played at any moment
    /// and not frame by frame: the way back from [`Self::apply`], to within a frame of each
    /// sequence on the way.
    pub fn played_at(&self, source: Time) -> Time {
        self.pieces
            .iter()
            .rev()
            .fold(source, |at, piece| piece.back(at))
    }
}

impl<'a> From<TimeMap<'a>> for ClockMorphism<'a> {
    fn from(map: TimeMap<'a>) -> Self {
        Self::clip(map)
    }
}

/// What kind of step a frame asked for is from the one asked for before it, which says what a
/// model that makes frames one after another keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Continuity {
    /// The next frame of the same shot.
    Continuous,
    /// The next frame, of another shot: past an editorial cut.
    Cut,
    /// Elsewhere in time, or in another sequence.
    Seek,
    /// The same frame again, of a document that may have changed.
    EditDelta,
    /// A frame of a live drag, which nothing after it keeps.
    DragPreview,
}

/// A frame asked for, as [`continuity`] compares it with the one asked for before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameAsk {
    /// The sequence it is of.
    pub sequence: Id,
    /// Its time on that sequence.
    pub time: Time,
    /// The document's revision it was asked of: any number that changes when the document does.
    pub revision: u64,
    /// Whether it was asked for during a live drag.
    pub drag: bool,
}

/// What a frame's clock says: the kind of step it is, how long a frame of its sequence lasts,
/// the shot it is of, and how fast that shot plays.
#[derive(Clone, Debug, PartialEq)]
pub struct ClockReading {
    pub continuity: Continuity,
    /// The time to the next frame as the sequence plays: one frame at its rate.
    pub dt: Time,
    /// The clip the frame's shot is, or none where no clip decides one.
    pub shot: Option<Id>,
    /// How fast the shot's own time runs against the sequence's, negative backwards.
    pub speed_ratio: f64,
}

/// The clock of frame `current` of `project`, asked for after `previous`.
///
/// A drag's frame is [`Continuity::DragPreview`], and the frame after a drag's is
/// [`Continuity::Seek`] whatever its time, since nothing was kept of the drag's. Otherwise, of the
/// same sequence: the same time again is [`Continuity::EditDelta`], whether the document's
/// revision changed or not, since a frame asked for again of the same revision is taken as a redo
/// of it. The next frame at the sequence's rate, of the same revision, is
/// [`Continuity::Continuous`] within one shot ([`Sequence::shot_at`]) and [`Continuity::Cut`]
/// across shots; of another revision it is [`Continuity::Seek`], since what was kept from the
/// frame before the edit may no longer hold. Anything else is [`Continuity::Seek`]: another
/// sequence, another time, or the first frame asked for.
///
/// The shot is named by the first clip of its run, and its speed read on the clip that plays at
/// the frame's time.
pub fn continuity(
    previous: Option<&FrameAsk>,
    current: &FrameAsk,
    project: &Project,
) -> ClockReading {
    let sequence = project.sequence(current.sequence.as_str());
    let (playing, shot) = sequence
        .and_then(|sequence| sequence.shot_and_clip_at(current.time))
        .unzip();
    let speed_ratio = playing
        .and_then(Clip::time_map)
        .map_or(1.0, |map| ClockMorphism::clip(map).rate_at(current.time));
    let kind = match previous {
        _ if current.drag => Continuity::DragPreview,
        Some(previous) if previous.sequence == current.sequence => {
            if previous.drag {
                Continuity::Seek
            } else if previous.time == current.time {
                Continuity::EditDelta
            } else if previous.revision != current.revision {
                Continuity::Seek
            } else {
                match sequence {
                    Some(sequence)
                        if sequence.rate.frames_floor(current.time)
                            == sequence.rate.frames_floor(previous.time) + 1 =>
                    {
                        let before = sequence.shot_at(previous.time).map(|clip| &clip.id);
                        if before == shot.map(|clip| &clip.id) {
                            Continuity::Continuous
                        } else {
                            Continuity::Cut
                        }
                    }
                    _ => Continuity::Seek,
                }
            }
        }
        _ => Continuity::Seek,
    };
    ClockReading {
        continuity: kind,
        dt: sequence.map_or(Time::ZERO, |sequence| sequence.rate.frame_duration()),
        shot: shot.map(|clip| clip.id.clone()),
        speed_ratio,
    }
}

impl Sequence {
    /// The clip whose shot shows at `at`, which a cut ends. On the lowest track of picture that
    /// holds footage or a nested sequence, the clip there, taken back to the first of the clips
    /// that play on from one another without a cut ([`Clip::plays_on_into`]); where that track
    /// has none there, the topmost camera there. None where neither has a clip at `at`.
    pub fn shot_at(&self, at: Time) -> Option<&Clip> {
        self.shot_and_clip_at(at).map(|(_, shot)| shot)
    }

    /// The clip that plays at `at`, and the clip its shot is ([`Sequence::shot_at`]).
    fn shot_and_clip_at(&self, at: Time) -> Option<(&Clip, &Clip)> {
        let covers = |clip: &&Clip| clip.enabled && clip.start <= at && at < clip.end();
        let footage = self.tracks.iter().find(|track| {
            track.kind == TrackKind::Video
                && track.enabled
                && track.clips.iter().any(|clip| {
                    clip.enabled
                        && matches!(
                            clip.content,
                            Content::Media { .. } | Content::Sequence { .. }
                        )
                })
        });
        let filmed = footage.and_then(|track| {
            let clips: Vec<&Clip> = track.clips.iter().filter(|clip| clip.enabled).collect();
            let playing = clips.iter().position(covers)?;
            let mut first = playing;
            while first > 0 && clips[first - 1].plays_on_into(clips[first]) {
                first -= 1;
            }
            Some((clips[playing], clips[first]))
        });
        filmed.or_else(|| {
            self.tracks
                .iter()
                .rev()
                .filter(|track| track.enabled)
                .flat_map(|track| track.clips.iter().rev())
                .find(|clip| {
                    covers(clip)
                        && matches!(&clip.content, Content::Generator { fx, .. } if fx == "camera")
                })
                .map(|clip| (clip, clip))
        })
    }
}

impl Clip {
    /// Whether `next` plays on from this clip with no cut between them: it starts where this
    /// ends, at the same speed, on from where this leaves its media or nested sequence.
    pub fn plays_on_into(&self, next: &Clip) -> bool {
        if self.end() != next.start || self.speed() != next.speed() {
            return false;
        }
        let same = match (&self.content, &next.content) {
            (Content::Media { media: a, .. }, Content::Media { media: b, .. }) => a == b,
            (Content::Sequence { sequence: a, .. }, Content::Sequence { sequence: b, .. }) => {
                a == b
            }
            _ => false,
        };
        same && matches!(
            (self.source_range(), next.source_range()),
            (Some((_, out)), Some((next_in, _))) if out == next_in
        )
    }
}

#[cfg(test)]
mod tests;
