use super::*;
use crate::model::Track;
use crate::speed::{RampKey, Speed};
use crate::time::Ratio;
use crate::value::Interp;
use proptest::prelude::*;

/// [`TimeMap::frame`] as it was before it went by [`Affine`], to check it still says the same.
fn frame_before(map: &TimeMap<'_>, at: Time, rate: Rate) -> i64 {
    let units = |time: Time| i128::from(time.flicks());
    let time = map.time(at);
    let speed = map.speed();
    let (playing, den) = match (speed.constant(), map.is_reverse()) {
        (Some(ratio), reverse) => {
            let span = if reverse { map.duration() - time } else { time };
            (
                units(span) * i128::from(ratio.num().unsigned_abs()),
                i128::from(ratio.den()),
            )
        }
        (None, true) => (units(speed.played(map.duration()) - speed.played(time)), 1),
        (None, false) => (units(speed.played(time)), 1),
    };
    let position = (units(map.range().0) * den + playing) * i128::from(rate.num());
    let per = i128::from(FLICKS_PER_SECOND) * i128::from(rate.den()) * den;
    let frame = if map.is_reverse() {
        -(-position).div_euclid(per) - 1
    } else {
        position.div_euclid(per)
    };
    frame.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// [`TimeMap::nested`] and [`TimeMap::nested_clamped`] as they were.
fn nested_before(map: &TimeMap<'_>, at: Time, rate: Rate) -> Time {
    let source = map.source(at.max(map.start())).flicks();
    let frame = rate.frame_duration().flicks().max(1);
    let index = if map.is_reverse() {
        -(-source).div_euclid(frame) - 1
    } else {
        source.div_euclid(frame)
    };
    rate.time_of(index.max(0))
}

fn nested_clamped_before(map: &TimeMap<'_>, at: Time, rate: Rate, duration: Time) -> Time {
    let raw = nested_before(map, at, rate);
    let last = (rate.frames_floor(duration) - 1).max(0);
    let limit = rate.time_of(last);
    if raw > limit {
        limit
    } else {
        raw
    }
}

/// The old `TimeChain`: each holder takes the time to a frame of what it holds, and the clip maps
/// on from there.
struct ChainBefore<'a> {
    holders: Vec<(TimeMap<'a>, Rate)>,
    clip: TimeMap<'a>,
}

impl ChainBefore<'_> {
    fn own(&self, at: Time) -> Time {
        self.holders
            .iter()
            .fold(at, |at, (holder, rate)| nested_before(holder, at, *rate))
    }

    fn source(&self, at: Time) -> Time {
        self.clip.source(self.own(at))
    }

    fn frame(&self, at: Time, rate: Rate) -> i64 {
        frame_before(&self.clip, self.own(at), rate)
    }

    fn played_at(&self, source: Time) -> Time {
        self.holders
            .iter()
            .rev()
            .fold(self.clip.played_at(source), |at, (holder, _)| {
                holder.played_at(at)
            })
    }
}

const RATES: [(u32, u32); 9] = [
    (24, 1),
    (24000, 1001),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (48, 1),
    (50, 1),
    (60000, 1001),
    (60, 1),
];

fn rate() -> impl Strategy<Value = Rate> {
    prop::sample::select(RATES.to_vec()).prop_map(|(num, den)| Rate::new(num, den).unwrap())
}

fn ratio() -> impl Strategy<Value = Ratio> {
    (-400i32..=400, 1u32..=400).prop_filter_map("a speed from 1% to 10,000%", |(num, den)| {
        Ratio::new(num, den).ok()
    })
}

/// One ratio, or a ramp of two or three keys that run one way.
fn speed() -> impl Strategy<Value = Speed> {
    let interp = prop::sample::select(vec![Interp::Linear, Interp::Hold, Interp::Ease]);
    prop_oneof![
        ratio().prop_map(Speed::Constant),
        (
            prop::collection::vec((1i64..200, 1i32..=300, interp), 2..=3),
            any::<bool>()
        )
            .prop_filter_map("a ramp", |(keys, reverse)| {
                let mut at = -40;
                let keys = keys
                    .into_iter()
                    .map(|(step, percent, interp)| {
                        at += step;
                        RampKey {
                            at: Rate::FPS_24.time_of(at),
                            speed: Ratio::new(if reverse { -percent } else { percent }, 100)
                                .unwrap(),
                            interp,
                        }
                    })
                    .collect();
                Speed::ramp(keys).ok()
            }),
    ]
}

/// A clip's map: its start, length and source in, in flicks, and its speed.
fn time_map() -> impl Strategy<Value = TimeMap<'static>> {
    (
        -1_000_000_000_000i64..1_000_000_000_000,
        1i64..2_000_000_000_000,
        -1_000_000_000_000i64..1_000_000_000_000,
        speed(),
    )
        .prop_map(|(start, duration, source_in, speed)| {
            TimeMap::new(
                Time::from_flicks(start),
                Time::from_flicks(duration),
                Time::from_flicks(source_in),
                &speed,
            )
            .into_owned()
        })
}

fn affine() -> impl Strategy<Value = Affine> {
    (
        -2_000_000_000_000i64..2_000_000_000_000,
        -2_000_000_000_000i64..2_000_000_000_000,
        -500i64..=500,
        1i64..=500,
    )
        .prop_filter_map("a slope", |(from, to, num, den)| {
            Affine::new(Time::from_flicks(from), Time::from_flicks(to), num, den)
        })
}

/// An exact map whose speed is a small ratio times a power of two up to `2^±40`, so that two of
/// them may make one too fine to keep, and a third make it one that keeps again.
fn fine_affine() -> impl Strategy<Value = Affine> {
    let power = prop::sample::select(vec![-40i32, -30, -20, 0, 20, 30, 40]);
    let fine = (any::<bool>(), 1i64..=3, 1i64..=3, power).prop_map(|(back, num, den, power)| {
        let num = num << power.max(0);
        (if back { -num } else { num }, den << (-power).max(0))
    });
    let place = || {
        prop_oneof![
            3 => Just(0i64),
            1 => -2_000_000_000_000i64..2_000_000_000_000,
        ]
    };
    (place(), place(), fine).prop_filter_map("a slope", |(from, to, (num, den))| {
        Affine::new(Time::from_flicks(from), Time::from_flicks(to), num, den)
    })
}

/// A morphism of up to four pieces: exact ones, clips and nested sequences.
fn morphism() -> impl Strategy<Value = ClockMorphism<'static>> {
    let piece = prop_oneof![
        1 => affine().prop_map(ClockMorphism::exact),
        4 => fine_affine().prop_map(ClockMorphism::exact),
        1 => time_map().prop_map(ClockMorphism::clip),
        1 => (time_map(), rate()).prop_map(|(map, rate)| ClockMorphism::nested(map, rate)),
    ];
    prop::collection::vec(piece, 0..4).prop_map(|pieces| {
        pieces
            .into_iter()
            .fold(ClockMorphism::identity(), ClockMorphism::then)
    })
}

fn time() -> impl Strategy<Value = Time> {
    (-3_000_000_000_000i64..3_000_000_000_000).prop_map(Time::from_flicks)
}

/// A morphism's pieces as runs of exact ones, each with the piece that is not exact after it.
fn runs<'a>(morphism: &ClockMorphism<'a>) -> Vec<(Vec<Affine>, Option<Piece<'a>>)> {
    let mut runs = vec![(Vec::new(), None)];
    for piece in &morphism.pieces {
        match piece {
            Piece::Exact(map) => runs.last_mut().unwrap().0.push(*map),
            other => {
                runs.last_mut().unwrap().1 = Some(other.clone());
                runs.push((Vec::new(), None));
            }
        }
    }
    runs
}

/// The one map a run of exact maps makes, reduced, with no bound on its size: `None` where it
/// does not fit an `i128`.
fn over_rationals(run: &[Affine]) -> Option<(i128, i128, i128)> {
    run.iter()
        .try_fold((1i128, 0i128, 1i128), |(a, b, d), next| {
            let joined_a = next.a.checked_mul(a)?;
            let joined_b = next.a.checked_mul(b)?.checked_add(next.b.checked_mul(d)?)?;
            let joined_d = next.d.checked_mul(d)?;
            let divisor = gcd(
                gcd(joined_a.unsigned_abs(), joined_b.unsigned_abs()),
                joined_d.unsigned_abs(),
            ) as i128;
            Some((joined_a / divisor, joined_b / divisor, joined_d / divisor))
        })
}

proptest! {
    #[test]
    fn a_clips_frame_is_the_one_it_was(map in time_map(), at in time(), rate in rate()) {
        prop_assert_eq!(map.frame(at, rate), frame_before(&map, at, rate));
        prop_assert_eq!(map.nested(at, rate), nested_before(&map, at, rate));
        let duration = map.duration();
        prop_assert_eq!(
            map.nested_clamped(at, rate, duration),
            nested_clamped_before(&map, at, rate, duration)
        );
    }

    #[test]
    fn a_chain_maps_as_the_old_chain_did(
        holders in prop::collection::vec((time_map(), rate()), 0..3),
        clip in time_map(),
        at in time(),
        source in time(),
        rate in rate(),
    ) {
        let before = ChainBefore { holders: holders.clone(), clip: clip.clone() };
        let chain = TimeChain::new(holders, clip.clone());
        prop_assert_eq!(chain.own(at), before.own(at));
        prop_assert_eq!(chain.apply(at), before.source(at));
        prop_assert_eq!(chain.frame(at, rate), before.frame(at, rate));
        prop_assert_eq!(chain.played_at(source), before.played_at(source));
        prop_assert_eq!(chain.inverse().apply(source), before.played_at(source));
        prop_assert_eq!(chain.last_clip(), Some(&clip));
    }

    #[test]
    fn the_identity_is_a_unit(f in morphism()) {
        prop_assert_eq!(f.clone().then(ClockMorphism::identity()), f.clone());
        prop_assert_eq!(ClockMorphism::identity().then(f.clone()), f);
    }

    #[test]
    fn exact_maps_compose_over_the_rationals(f in affine(), g in affine(), at in time()) {
        prop_assert_eq!(f.then(f.inverse()), Some(Affine::IDENTITY));
        prop_assert_eq!(
            ClockMorphism::exact(f).then(ClockMorphism::exact(f).inverse()),
            ClockMorphism::identity()
        );
        let Some(both) = f.then(g) else {
            return Ok(());
        };
        // g(f(t)) as one fraction, worked out apart from `then`.
        let (num, den) = f.exact(at);
        let (num, den) = (g.a * num + g.b * den, g.d * den);
        let (joined, over) = both.exact(at);
        prop_assert_eq!(joined * den, num * over);
    }

    #[test]
    fn an_exact_map_comes_back_to_where_it_started(f in affine(), at in time()) {
        // Exact on flicks where it takes whole flicks to whole flicks, or spreads them apart.
        prop_assume!(f.d == 1 || f.a.abs() > f.d);
        let f = ClockMorphism::exact(f);
        prop_assert_eq!(f.inverse().apply(f.apply(at)), at);
    }

    #[test]
    fn exact_pieces_count_frames_before_rounding(
        offset in time(),
        map in time_map(),
        at in time(),
        rate in rate(),
    ) {
        // A shift ahead of a clip at one speed is that clip moved: the same frame, with no flick
        // of rounding between them.
        prop_assume!(map.speed().constant().is_some());
        let moved = ClockMorphism::offset(offset).then(ClockMorphism::clip(map.clone()));
        let speed = map.speed().clone();
        let (source_in, _) = map.range();
        let along = TimeMap::new(map.start() - offset, map.duration(), source_in, &speed);
        prop_assert_eq!(moved.frame(at, rate), along.frame(at, rate));
    }

    #[test]
    fn a_clip_at_one_speed_runs_at_its_ratio(map in time_map(), at in time()) {
        if let Some(ratio) = map.speed().constant() {
            prop_assert_eq!(ClockMorphism::clip(map).rate_at(at), ratio.value());
        }
    }

    #[test]
    fn past_end_does_what_each_reader_did(
        seconds in -100.0f64..100.0,
        length in prop_oneof![Just(0.0), 0.001f64..20.0],
        index in -500i64..500,
        count in -2i64..300,
        speed in -4.0f64..4.0,
        offset in -10.0f64..10.0,
    ) {
        // The limbs of a glTF animation, by the four modes `past_end` names.
        let wrap_before = |mode: PastEnd| {
            if length <= 0.0 {
                return 0.0;
            }
            match mode {
                PastEnd::Again | PastEnd::Extrapolate => {
                    if !(0.0..=length).contains(&seconds) {
                        seconds.rem_euclid(length)
                    } else {
                        seconds.clamp(0.0, length)
                    }
                }
                PastEnd::Held | PastEnd::Rest => seconds.clamp(0.0, length),
            }
        };
        // Its root's walk, and its turn.
        let walk_before = |mode: PastEnd| {
            if length > 0.0 && seconds > length {
                match mode {
                    PastEnd::Again => (seconds.rem_euclid(length), 0.0),
                    PastEnd::Held => (length, 0.0),
                    PastEnd::Extrapolate | PastEnd::Rest => (length, seconds - length),
                }
            } else {
                (seconds.max(0.0), 0.0)
            }
        };
        let turn_before = |mode: PastEnd| {
            if length > 0.0 && seconds > length {
                match mode {
                    PastEnd::Again => seconds.rem_euclid(length),
                    PastEnd::Held | PastEnd::Extrapolate | PastEnd::Rest => length,
                }
            } else {
                seconds.max(0.0)
            }
        };
        for mode in [PastEnd::Held, PastEnd::Again, PastEnd::Extrapolate, PastEnd::Rest] {
            let wrapped = if length <= 0.0 { 0.0 } else { mode.within(seconds, length) };
            prop_assert_eq!(wrapped.to_bits(), wrap_before(mode).to_bits());
            let (walked, on) = mode.travel(seconds, length);
            let (walked_before, on_before) = walk_before(mode);
            prop_assert_eq!(walked.to_bits(), walked_before.to_bits());
            prop_assert_eq!(on.to_bits(), on_before.to_bits());
            prop_assert_eq!(walked.to_bits(), turn_before(mode).to_bits());
        }
        // The frames of a media file, held at either end.
        prop_assert_eq!(PastEnd::Held.frame(index, count), index.clamp(0, count.max(1) - 1));
        // A part's clock, and a world object's.
        prop_assert_eq!(
            ClockMorphism::scaled(speed).apply_seconds(seconds).to_bits(),
            (seconds * speed).to_bits()
        );
        prop_assert_eq!(
            ClockMorphism::scaled(speed)
                .then(ClockMorphism::shifted(offset))
                .apply_seconds(seconds)
                .to_bits(),
            (seconds * speed + offset).to_bits()
        );
    }
}

proptest! {
    // Enough cases to reach runs of exact maps that two of them leave apart and a third joins.
    #![proptest_config(ProptestConfig::with_cases(2048))]

    #[test]
    fn composing_is_associative(f in morphism(), g in morphism(), h in morphism()) {
        let left = f.clone().then(g.clone()).then(h.clone());
        let right = f.then(g.then(h));
        // Over the rationals: the same pieces that are not exact, and between them runs of exact
        // ones that make the same map.
        let (left_runs, right_runs) = (runs(&left), runs(&right));
        prop_assert_eq!(left_runs.len(), right_runs.len());
        for ((left_run, left_after), (right_run, right_after)) in left_runs.iter().zip(&right_runs) {
            prop_assert_eq!(left_after, right_after);
            if let (Some(left_map), Some(right_map)) =
                (over_rationals(left_run), over_rationals(right_run))
            {
                prop_assert_eq!(left_map, right_map);
            }
        }
        // Exact pieces stay apart only where joining them would not keep.
        for kept in [&left, &right] {
            for pair in kept.pieces.windows(2) {
                if let [Piece::Exact(first), Piece::Exact(then)] = pair {
                    prop_assert_eq!(first.then(*then), None);
                }
            }
        }
        // Where every run joins into one, both are the same morphism, so the same to the flick.
        let joined = |runs: &[(Vec<Affine>, Option<Piece<'_>>)]| {
            runs.iter().all(|(run, _)| run.len() <= 1)
        };
        if joined(&left_runs) && joined(&right_runs) {
            prop_assert_eq!(left, right);
        }
    }
}

#[test]
fn an_ntsc_conform_chain_lands_on_the_frames_it_did() {
    // A 29.97 sequence holds a 23.976 one, which holds 59.94 footage played at 24 for 23.976,
    // the same reversed, and footage at 25 slowed to 23.976.
    let (ntsc, film, sixty) = (
        Rate::FPS_29_97,
        Rate::FPS_23_976,
        Rate::new(60000, 1001).unwrap(),
    );
    let conform = Speed::Constant(Ratio::new(1001, 1000).unwrap());
    let back = Speed::Constant(Ratio::new(-1001, 1000).unwrap());
    let slowed = Speed::Constant(Ratio::new(24000, 25025).unwrap());
    let one = Speed::ONE;
    let long = ntsc.time_of(200_000);
    let holder = TimeMap::new(ntsc.time_of(17), long, film.time_of(3), &one);
    for (speed, media) in [(&conform, sixty), (&back, sixty), (&slowed, Rate::FPS_25)] {
        let clip = TimeMap::new(film.time_of(5), long, sixty.time_of(1234), speed);
        let before = ChainBefore {
            holders: vec![(holder.clone(), film)],
            clip: clip.clone(),
        };
        let chain = TimeChain::new(vec![(holder.clone(), film)], clip);
        for frame in (0..200_000).step_by(7) {
            let at = ntsc.time_of(frame);
            assert_eq!(
                chain.frame(at, media),
                before.frame(at, media),
                "{speed} at frame {frame}"
            );
        }
    }
}

#[test]
fn exact_maps_too_fine_to_join_join_once_a_third_makes_them_one_that_keeps() {
    let slope = |num, den| Affine::new(Time::ZERO, Time::ZERO, num, den).unwrap();
    let (a, b, c) = (slope(1, 1 << 40), slope(1, 1 << 30), slope(1 << 29, 1));
    // t/2^70 is too fine to keep, but t/2^41 is not.
    assert_eq!(a.then(b), None);
    let [a, b, c] = [a, b, c].map(ClockMorphism::exact);
    let left = a.clone().then(b.clone()).then(c.clone());
    let right = a.then(b.then(c));
    let one = ClockMorphism::exact(slope(1, 1 << 41));
    assert_eq!(left, one);
    assert_eq!(right, one);
    // Rounded once: 1.25 flicks is 1, where rounding after t/2^40 made 2.5 into 3 and then 2.
    let at = Time::from_flicks(5 << 39);
    assert_eq!(left.apply(at), Time::from_flicks(1));
    assert_eq!(right.apply(at), Time::from_flicks(1));
}

fn id(text: &str) -> Id {
    Id::new(text).unwrap()
}

fn footage(name: &str, media: &str, start: i64, length: i64, source_in: i64) -> Clip {
    let frames = Rate::FPS_24;
    Clip::new(
        id(name),
        Content::Media {
            media: id(media),
            source_in: frames.time_of(source_in),
            speed: Speed::ONE,
        },
        frames.time_of(start),
        frames.time_of(length),
    )
}

/// A cut at 24, a clip cut in two at 48 that plays on across it, a clip reversed at twice its
/// speed at 72, and a camera over it all from 90 to 120.
fn edited() -> Project {
    let mut track = Track::new(id("V1"), TrackKind::Video);
    track.clips = vec![
        footage("a", "m1", 0, 24, 0),
        footage("b", "m2", 24, 24, 100),
        footage("c", "m2", 48, 24, 124),
        footage("d", "m3", 72, 24, 0),
    ];
    if let Content::Media { speed, .. } = &mut track.clips[3].content {
        *speed = Speed::Constant(Ratio::new(-2, 1).unwrap());
    }
    let mut cameras = Track::new(id("V2"), TrackKind::Video);
    cameras.clips = vec![Clip::new(
        id("cam"),
        Content::Generator {
            fx: id("camera"),
            version: 1,
            params: Default::default(),
        },
        Rate::FPS_24.time_of(90),
        Rate::FPS_24.time_of(30),
    )];
    let mut project = Project::new("cuts");
    project.sequences.push(Sequence {
        id: id("s1"),
        name: "Main".into(),
        rate: Rate::FPS_24,
        drop_frame: false,
        width: 1920,
        height: 1080,
        sample_rate: 48_000,
        color: Default::default(),
        start: Time::ZERO,
        metres: None,
        buses: Vec::new(),
        tracks: vec![track, cameras],
        markers: Vec::new(),
        world: None,
        warp: None,
        tempo: None,
    });
    project
}

fn ask(frame: i64, revision: u64, drag: bool) -> FrameAsk {
    FrameAsk {
        sequence: id("s1"),
        time: Rate::FPS_24.time_of(frame),
        revision,
        drag,
    }
}

#[test]
fn each_step_between_frames_is_named() {
    let project = edited();
    let step =
        |from: Option<FrameAsk>, to: FrameAsk| continuity(from.as_ref(), &to, &project).continuity;
    let play = |from, to| step(Some(ask(from, 1, false)), ask(to, 1, false));
    assert_eq!(step(None, ask(3, 1, false)), Continuity::Seek);
    assert_eq!(play(3, 4), Continuity::Continuous);
    assert_eq!(play(23, 24), Continuity::Cut);
    // A clip cut in two that plays on across the cut is one shot.
    assert_eq!(play(47, 48), Continuity::Continuous);
    assert_eq!(play(71, 72), Continuity::Cut);
    assert_eq!(play(4, 3), Continuity::Seek);
    assert_eq!(play(3, 30), Continuity::Seek);
    assert_eq!(
        step(Some(ask(3, 1, false)), ask(3, 2, false)),
        Continuity::EditDelta
    );
    // The same frame of the same revision again is a redo.
    assert_eq!(play(3, 3), Continuity::EditDelta);
    // What was kept from before an edit may not hold after it.
    assert_eq!(
        step(Some(ask(3, 1, false)), ask(4, 2, false)),
        Continuity::Seek
    );
    assert_eq!(
        step(Some(ask(3, 1, false)), ask(9, 2, true)),
        Continuity::DragPreview
    );
    // Nothing of a drag's frame is kept: the frame after it is a seek, at its time too.
    assert_eq!(
        step(Some(ask(9, 2, true)), ask(10, 2, false)),
        Continuity::Seek
    );
    assert_eq!(
        step(Some(ask(9, 2, true)), ask(9, 2, false)),
        Continuity::Seek
    );
    let elsewhere = FrameAsk {
        sequence: id("s2"),
        ..ask(4, 1, false)
    };
    assert_eq!(step(Some(ask(3, 1, false)), elsewhere), Continuity::Seek);
}

#[test]
fn a_frames_clock_names_its_shot_and_how_fast_it_plays() {
    let project = edited();
    let reading = continuity(Some(&ask(49, 1, false)), &ask(50, 1, false), &project);
    assert_eq!(reading.shot, Some(id("b")));
    assert_eq!(reading.dt, Rate::FPS_24.frame_duration());
    assert_eq!(reading.speed_ratio, 1.0);
    let reading = continuity(None, &ask(80, 1, false), &project);
    assert_eq!(reading.shot, Some(id("d")));
    assert_eq!(reading.speed_ratio, -2.0);
    // Footage decides the shot where it is, and a camera where it is not.
    assert_eq!(
        continuity(None, &ask(91, 1, false), &project).shot,
        Some(id("d"))
    );
    let reading = continuity(Some(&ask(95, 1, false)), &ask(96, 1, false), &project);
    assert_eq!(reading.shot, Some(id("cam")));
    assert_eq!(reading.continuity, Continuity::Cut);
    assert_eq!(reading.speed_ratio, 1.0);
    assert_eq!(continuity(None, &ask(200, 1, false), &project).shot, None);
}

#[test]
fn a_shot_cut_in_two_plays_at_the_speed_of_the_clip_playing() {
    // One ramp from half speed to twice it, on both halves of a clip cut in two.
    let frames = Rate::FPS_24;
    let ramp = Speed::ramp(vec![
        RampKey {
            at: Time::ZERO,
            speed: Ratio::new(1, 2).unwrap(),
            interp: Interp::Linear,
        },
        RampKey {
            at: frames.time_of(48),
            speed: Ratio::new(2, 1).unwrap(),
            interp: Interp::Linear,
        },
    ])
    .unwrap();
    let mut first = footage("x", "m1", 0, 24, 0);
    let mut second = footage("y", "m1", 24, 24, 0);
    for clip in [&mut first, &mut second] {
        if let Content::Media { speed, .. } = &mut clip.content {
            *speed = ramp.clone();
        }
    }
    let (_, out) = first.source_range().unwrap();
    if let Content::Media { source_in, .. } = &mut second.content {
        *source_in = out;
    }
    assert!(first.plays_on_into(&second));
    let mut project = edited();
    project.sequences[0].tracks = vec![{
        let mut track = Track::new(id("V1"), TrackKind::Video);
        track.clips = vec![first, second];
        track
    }];
    let reading = continuity(Some(&ask(29, 1, false)), &ask(30, 1, false), &project);
    assert_eq!(reading.continuity, Continuity::Continuous);
    assert_eq!(reading.shot, Some(id("x")));
    // Six frames into the second clip's ramp, not thirty into the first's.
    assert_eq!(reading.speed_ratio, ramp.at(frames.time_of(6)));
    assert_ne!(reading.speed_ratio, ramp.at(frames.time_of(30)));
}
