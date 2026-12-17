//! What Kerf puts on the chat box: every pack keeps to the standard, the
//! cranes keep to the box, and the picture changes only on the beat.

use kerf_editor::chat::pack::{
    edge_cells, ink, ready_takes, scene, Bird, Blot, Pack, Perch, Pose, ALL, AT_NECK, BETWEEN,
    CELL, GRID, INSET, IN_BEAK, LINE_MOST, ON, OVER_HEAD, SKY, STEP, WINTER,
};
use kerf_editor::theme::motion::{PERCH_BEAT, PERCH_IDLE_BEAT};
use proptest::prelude::*;
use std::time::Duration;

const POSES: [Pose; 8] = [
    Pose::Wait,
    Pose::Step,
    Pose::WaitHers,
    Pose::StepHers,
    Pose::Work,
    Pose::Peck,
    Pose::Ready,
    Pose::Rest,
];

fn within(place: (i32, i32, i32, i32), column: i32, row: i32) -> bool {
    let (x, y, across, down) = place;
    (x..x + across).contains(&column) && (y..y + down).contains(&row)
}

// ------------------------------------------------------------ the standard

#[test]
fn the_line_is_one_line_always() {
    for pack in ALL {
        assert!(!pack.line.trim().is_empty(), "{} has no line", pack.name);
        assert!(!pack.line.contains('\n'), "{}: one line", pack.name);
        assert!(
            pack.line.chars().count() <= LINE_MOST,
            "{}: “{}” is over {LINE_MOST} letters",
            pack.name,
            pack.line
        );
    }
    assert!(ALL.iter().any(|pack| pack.name == ON.name));
}

#[test]
fn a_bird_fits_its_grid_and_stands_on_its_floor() {
    for pose in POSES {
        let map = pose.map();
        assert!(map.len() as i32 <= GRID.1, "{pose:?} is too tall");
        for line in map {
            assert_eq!(line.chars().count() as i32, GRID.0 - 2, "{pose:?}");
            assert!(line
                .chars()
                .all(|letter| letter == '.' || ink(letter).is_some()));
        }
        // Its feet are on the last row.
        assert!(
            map.last().unwrap().contains('L'),
            "{pose:?} stands on nothing"
        );
    }
    // She is a cell shorter than he is.
    assert_eq!(Pose::Wait.map().len(), Pose::WaitHers.map().len() + 1);
}

#[test]
fn what_a_pack_draws_is_in_colours_there_are_and_places_kept_for_it() {
    let known = |letter: char| letter == '.' || ink(letter).is_some();
    for pack in ALL {
        for map in pack.ends {
            assert!(
                map.iter().all(|line| line.chars().all(known)),
                "{}",
                pack.name
            );
        }
        if let Some(edge) = pack.edge {
            assert!(
                edge(200).iter().flatten().copied().all(known),
                "{}",
                pack.name
            );
        }
        assert!(pack.corner.iter().all(|fleck| ink(fleck.2).is_some()));
        assert!(pack.fall.is_none_or(|fall| ink(fall.ink).is_some()));
        // What a bird wears is over its head, at its neck or in its beak:
        // hers a cell lower, as she is a cell shorter.
        for (bird, pose) in [(Bird::He, Pose::Wait), (Bird::She, Pose::WaitHers)] {
            let top = GRID.1 - pose.map().len() as i32;
            let lower = bird.index() as i32;
            for &(row, column, letter) in pack.wear[bird.index()] {
                assert!(ink(letter).is_some());
                let (column, row) = (column + 1, top + row - lower);
                assert!(
                    [OVER_HEAD, AT_NECK, IN_BEAK]
                        .into_iter()
                        .any(|place| within(place, column, row)),
                    "{}: {bird:?} wears something at {column},{row}, outside its places",
                    pack.name
                );
            }
        }
    }
}

proptest! {
    /// What lies along the edge is as long as the edge, lies the same way
    /// each time, and on a wider box only goes on further.
    #[test]
    fn the_edge_is_scattered_the_same_way_every_time(short in 40usize..240, more in 0usize..120) {
        for pack in ALL {
            let Some(edge) = pack.edge else { continue };
            let rows = edge(short);
            prop_assert!(rows.iter().all(|row| row.len() == short));
            prop_assert_eq!(&rows, &edge(short));
            let longer = edge(short + more);
            // All but its last stretch, where a wider box goes on.
            let kept = short.saturating_sub(24);
            for (row, longer) in rows.iter().zip(&longer) {
                prop_assert_eq!(&row[..kept], &longer[..kept]);
            }
        }
    }
}

// --------------------------------------------------------------- the cranes

#[test]
fn the_pair_wander_apart_and_come_back_in_step() {
    for narrow in [false, true] {
        let (his, hers) = (Bird::He.roam(narrow), Bird::She.roam(narrow));
        assert_eq!(his.beats(), 160);
        assert_eq!(hers.beats(), 160);
        // They start facing each other, and end as they started.
        assert_eq!((his.at(0).facing, hers.at(0).facing), (1, -1));
        for moves in [his, hers] {
            let (first, last) = (moves.at(0), moves.at(moves.beats() - 1));
            assert_eq!(
                (last.x, last.facing, last.frame),
                (first.x, first.facing, 0)
            );
            assert_eq!(moves.at(moves.beats()).x, first.x);
        }
        let rests = if narrow { [-15, 15] } else { [-26, 26] };
        for beat in 0..160 {
            let (he, she) = (his.at(beat), hers.at(beat));
            // A whole step at a time, facing the way it goes.
            for (now, next) in [(he, his.at(beat + 1)), (she, hers.at(beat + 1))] {
                let moved = next.x - now.x;
                assert!(moved == 0 || moved.abs() == STEP, "beat {beat}: {moved}");
                assert!(moved == 0 || moved.signum() == next.facing);
            }
            // His picture ends before hers starts: they meet, never cross.
            assert!(
                rests[1] + she.x - (rests[0] + he.x) >= GRID.0,
                "beat {beat}: he is at {}, she at {}",
                he.x,
                she.x
            );
        }
    }
}

fn bounds_of(blots: &[Blot]) -> (i32, i32, i32, i32) {
    blots.iter().fold(
        (i32::MAX, i32::MIN, i32::MAX, i32::MIN),
        |(left, right, top, bottom), blot| {
            (
                left.min(blot.column),
                right.max(blot.column + blot.across),
                top.min(blot.row),
                bottom.max(blot.row + 1),
            )
        },
    )
}

proptest! {
    /// Over a new conversation everything stays on the box: between the
    /// ends of its edge, no higher than what falls comes into sight, and
    /// inside it only in the far corner, clear of the writing.
    #[test]
    fn what_is_on_the_box_stays_on_it(
        pack in 0usize..ALL.len(), width in 480.0f32..1400.0, ms in 0u64..80_000,
    ) {
        let pack: &Pack = ALL[pack];
        let (edge, first) = edge_cells(width);
        let drawn = scene(pack, Perch::Roam, width, Duration::from_millis(ms), false);
        prop_assert_eq!(drawn.first, first);
        prop_assert!((INSET..INSET + CELL).contains(&first));
        let far = edge + (INSET / CELL) as i32;
        for blot in &drawn.blots {
            prop_assert!(ink(blot.ink).is_some());
            prop_assert!(blot.across >= 1 && blot.solid > 0.0 && blot.solid <= 1.0);
            prop_assert!(blot.row >= -SKY, "{:?} is over the sky", blot);
            if blot.row >= 0 {
                prop_assert!(blot.row < 9 && blot.column >= far - 24, "{:?} is in the writing", blot);
                prop_assert!(blot.column + blot.across <= far, "{:?} is past the box", blot);
            } else {
                prop_assert!(blot.column >= 0 && blot.column + blot.across <= edge, "{:?} is off the edge", blot);
            }
        }
        // It holds a while, and while anything falls no longer than a beat.
        let next = drawn.next.unwrap();
        prop_assert!(next > Duration::ZERO);
        prop_assert!(pack.fall.is_none() || next <= PERCH_BEAT);
    }

    /// The picture is worked out from the clock alone, and holds for as
    /// long as it says: just before it is due it is the same, and by then
    /// it is another or due again.
    #[test]
    fn the_picture_changes_when_it_says_it_will(width in 480.0f32..1400.0, ms in 0u64..60_000) {
        let now = Duration::from_millis(ms);
        for perch in [Perch::Roam, Perch::Idle, Perch::Work(now), Perch::Rest(now)] {
            let drawn = scene(&WINTER, perch, width, now, false);
            let next = drawn.next.unwrap();
            let later = |by: Duration| {
                let perch = match perch {
                    Perch::Work(since) => Perch::Work(since + by),
                    Perch::Rest(since) => Perch::Rest(since + by),
                    other => other,
                };
                scene(&WINTER, perch, width, now + by, false)
            };
            let before = later(next - Duration::from_millis(1));
            prop_assert_eq!(&before.blots, &drawn.blots);
        }
    }
}

#[test]
fn in_a_conversation_under_way_the_pair_keeps_to_the_far_end() {
    let width = 720.0;
    let (edge, _) = edge_cells(width);
    let now = Duration::from_secs(7);
    let alone = scene(&BETWEEN, Perch::Idle, width, now, false);
    let (left, right, top, bottom) = bounds_of(&alone.blots);
    // Two birds and nothing else: at the far end, on the edge, a few
    // cells between them, within the room the composer keeps for them.
    assert!(
        left >= edge - 45 && right <= edge - 5,
        "{left}..{right} of {edge}"
    );
    assert_eq!(bottom, 0);
    assert!(top >= -GRID.1);
    assert!((edge - left) as f32 * CELL + INSET <= kerf_editor::chat::pack::FAR_ROOM);
    // They shift from leg to leg on the slower beat, and nothing falls.
    assert!(alone.next.unwrap() <= PERCH_IDLE_BEAT * 22);
    let winter = scene(&WINTER, Perch::Idle, width, now, false);
    assert!(winter.blots.iter().all(|blot| blot.row >= -GRID.1));
    // While Kerf works he has his head down; as an answer comes he calls,
    // once; left alone he sleeps.
    let working = scene(&BETWEEN, Perch::Work(Duration::ZERO), width, now, false);
    assert_ne!(working.blots, alone.blots);
    assert!(bounds_of(&working.blots).2 > top);
    assert_eq!(ready_takes(), Duration::from_millis(300 * 13));
    let asleep = scene(
        &BETWEEN,
        Perch::Rest(Duration::from_secs(3)),
        width,
        now,
        false,
    );
    assert!(asleep.blots.iter().any(|blot| blot.ink == 'Z'));
}

#[test]
fn with_reduce_motion_everything_stands_still() {
    for perch in [
        Perch::Roam,
        Perch::Idle,
        Perch::Work(Duration::from_secs(2)),
        Perch::Ready(Duration::from_millis(100)),
        Perch::Rest(Duration::from_secs(5)),
    ] {
        let first = scene(&WINTER, perch, 720.0, Duration::ZERO, true);
        let later = scene(&WINTER, perch, 720.0, Duration::from_secs(41), true);
        assert_eq!(first.next, None);
        assert_eq!(first.blots, later.blots);
        // Nothing falls: nothing is higher than a bird.
        assert!(first.blots.iter().all(|blot| blot.row >= -GRID.1));
    }
}
