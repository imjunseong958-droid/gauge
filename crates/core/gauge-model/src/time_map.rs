//! What a clip plays of its source at a time of its sequence: the one map every reader of a
//! clip's source goes by.
//!
//! A clip is cut to a span of its sequence, from its start for its duration, and its speed warps
//! that span onto its source from its source in. [`TimeMap::time`] is the span: the clip's own
//! time, which its keyframes, masks and effects are read at. [`TimeMap::source`] is the warp. A
//! clip of a nested sequence maps onto that sequence's own time ([`TimeMap::nested`]), where the
//! clips of that sequence map on in turn, so a time is taken down a chain of clips as a place is
//! taken down a chain of parents.
//!
//! A source position is exact to the flick. The frame of a source showing there
//! ([`TimeMap::frame`]) is worked out before that rounding, so a speed that is a ratio never moves
//! the edge of a frame.
//!
//! A source that ends is asked for past its end where a clip runs longer than it, and before its
//! start. What it plays there is one more step of the map ([`PastEnd`]): the animation of a mesh's
//! file goes round again, or holds at its end, and a nested sequence holds its last frame.
//!
//! A chain of these maps, and the other maps of one clock onto another, is a
//! [`ClockMorphism`](crate::clock::ClockMorphism).

use crate::clock::{Affine, PastEnd};
use crate::speed::Speed;
use crate::time::{Rate, Time};
use std::borrow::Cow;

/// How a clip of media or of a nested sequence maps the time of its sequence onto its source.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeMap<'a> {
    start: Time,
    duration: Time,
    source_in: Time,
    speed: Cow<'a, Speed>,
}

impl<'a> TimeMap<'a> {
    /// The map of a clip that starts at `start` of its sequence, lasts `duration`, and plays its
    /// source from `source_in` at `speed`.
    pub fn new(start: Time, duration: Time, source_in: Time, speed: &'a Speed) -> Self {
        Self {
            start,
            duration,
            source_in,
            speed: Cow::Borrowed(speed),
        }
    }

    /// The same map, kept apart from the clip it was made of.
    pub fn into_owned(self) -> TimeMap<'static> {
        TimeMap {
            start: self.start,
            duration: self.duration,
            source_in: self.source_in,
            speed: Cow::Owned(self.speed.into_owned()),
        }
    }

    /// The same map with the clip starting at `start`: at zero it maps the clip's own time, and
    /// at where the clip starts in a sequence holding its own, that sequence's.
    pub fn starting(self, start: Time) -> Self {
        Self { start, ..self }
    }

    pub fn start(&self) -> Time {
        self.start
    }

    pub fn duration(&self) -> Time {
        self.duration
    }

    pub fn speed(&self) -> &Speed {
        &self.speed
    }

    pub fn is_reverse(&self) -> bool {
        self.speed.is_reverse()
    }

    /// The clip's own time at `at` of its sequence: how long after its first frame, and negative
    /// before it.
    pub fn time(&self, at: Time) -> Time {
        at - self.start
    }

    /// The source interval `[in, out)` the clip plays.
    pub fn range(&self) -> (Time, Time) {
        (self.source_in, self.out())
    }

    fn out(&self) -> Time {
        self.source_in + self.speed.played(self.duration)
    }

    /// What the clip plays at `at` of its sequence, a time on its media or nested sequence: past
    /// either edge, what it would play. A reversed clip runs back from its source out.
    pub fn source(&self, at: Time) -> Time {
        let span = self.speed.played(self.time(at));
        if self.is_reverse() {
            self.out() - span
        } else {
            self.source_in + span
        }
    }

    /// Where on its sequence the clip plays `source`: past either edge, where it would play it.
    /// The inverse of [`Self::source`].
    pub fn played_at(&self, source: Time) -> Time {
        let offset = if self.is_reverse() {
            self.out() - source
        } else {
            source - self.source_in
        };
        self.start + self.speed.time_for(offset)
    }

    /// The source interval the clip plays over `[from, to)` of its sequence, in source order.
    pub fn window(&self, from: Time, to: Time) -> (Time, Time) {
        let (first, last) = (self.source(from), self.source(to));
        if self.is_reverse() {
            (last, first)
        } else {
            (first, last)
        }
    }

    /// The frame of a source at `rate` the clip shows at `at` of its sequence, counted from the
    /// source's start: the one whose display starts at or before the source position, or, played
    /// backwards, the one showing just before it. Before the source's start it is negative, and
    /// it runs on past its end.
    ///
    /// The position is counted on from the source in: by what has played, or, backwards, by
    /// what is left to play, so a reversed clip is a forward one run from its other end. At one
    /// speed that is exact. Counted back from the source out it would not be: the out is a whole
    /// flick, a fraction of one off where the speed's ratio does not divide the clip's length,
    /// and a position that is exactly a frame's start would come out just past it.
    pub fn frame(&self, at: Time, rate: Rate) -> i64 {
        if let Some(exact) = self.exact() {
            return exact.frame(at, rate);
        }
        let units = |time: Time| i128::from(time.flicks());
        let time = self.time(at);
        // A ramp is exact to the flick: source flicks past the source in.
        let playing = if self.is_reverse() {
            units(self.speed.played(self.duration) - self.speed.played(time))
        } else {
            units(self.speed.played(time))
        };
        let position = units(self.source_in) + playing;
        let per = i128::from(rate.frame_duration().flicks());
        let frame = if self.is_reverse() {
            -(-position).div_euclid(per) - 1
        } else {
            position.div_euclid(per)
        };
        frame.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
    }

    /// The map as one exact map of time, where its speed is one ratio: from the time of its
    /// sequence to the source position, counted on from the source in by what has played, or,
    /// backwards, by what is left to play. Not rounded to the flick, as [`Self::source`] is.
    pub fn exact(&self) -> Option<Affine> {
        let ratio = self.speed.constant()?;
        let (num, den) = (
            i64::from(ratio.num().unsigned_abs()),
            i64::from(ratio.den()),
        );
        if self.is_reverse() {
            Affine::new(self.start + self.duration, self.source_in, -num, den)
        } else {
            Affine::new(self.start, self.source_in, num, den)
        }
    }

    /// The time of the nested sequence the clip shows at `at` of its own: the start of the frame
    /// of it, at its `rate`, showing at the source position ([`Self::source`]), which is the time
    /// that sequence's own clips map on from. Before its first frame the clip shows what it
    /// starts on, and nothing before the nested sequence's own start.
    pub fn nested(&self, at: Time, rate: Rate) -> Time {
        rate.time_of(self.nested_frame(at, rate).max(0))
    }

    /// The frame of the nested sequence [`Self::nested`] starts, before its start held at its
    /// first.
    fn nested_frame(&self, at: Time, rate: Rate) -> i64 {
        let source = self.source(at.max(self.start)).flicks();
        let frame = rate.frame_duration().flicks().max(1);
        if self.is_reverse() {
            -(-source).div_euclid(frame) - 1
        } else {
            source.div_euclid(frame)
        }
    }

    /// Like [`Self::nested`], with the nested sequence `duration` long held at its last frame
    /// past its end ([`PastEnd::Held`]), so auto-expanded transition handles hold boundary frames
    /// cleanly without black flashes.
    pub fn nested_clamped(&self, at: Time, rate: Rate, duration: Time) -> Time {
        let frames = rate.frames_floor(duration);
        rate.time_of(PastEnd::Held.frame(self.nested_frame(at, rate), frames))
    }

    /// [`Self::source`] in seconds, from seconds of the clip's own time, for what asks at every
    /// sample or between two frames: as near as an `f64` comes.
    pub fn source_seconds(&self, time: f64) -> f64 {
        let played = self.speed.played_seconds(time);
        if self.is_reverse() {
            // Back from the source out: on from the source in by what is left to play.
            let whole = self.speed.played_seconds(self.duration.seconds());
            self.source_in.seconds() + (whole - played)
        } else {
            self.source_in.seconds() + played
        }
    }
}
