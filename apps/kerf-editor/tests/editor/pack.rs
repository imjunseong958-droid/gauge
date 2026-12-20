//! What Kerf puts on a new conversation's chat box: every pack keeps to
//! the standard, the cranes keep to the box, and what moves goes along a
//! little each frame, never a cell at a time.

use kerf_editor::chat::pack::{
    edge_cells, ink, scene, Bird, Pack, Pose, Scene, ALL, AT_NECK, BETWEEN, CELL, GRID, INSET,
    IN_BEAK, LINE_MOST, ON, OVER_HEAD, SKY, STEP, WINTER,
};
use kerf_editor::theme::motion::{PERCH_BEAT, PERCH_FRAME};
use proptest::prelude::*;
use std::time::Duration;

const POSES: [Pose; 4] = [Pose::Wait, Pose::Step, Pose::WaitHers, Pose::StepHers];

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
        // Plain words about the work, in the interface's own language.
        assert!(pack.line.is_ascii(), "{}: “{}”", pack.name, pack.line);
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
            // A whole step a beat, facing the way it goes, and come over
            // the beat from where the last one left it.
            for (now, next) in [(he, his.at(beat + 1)), (she, hers.at(beat + 1))] {
                let moved = next.x - now.x;
                assert!(moved == 0 || moved.abs() == STEP, "beat {beat}: {moved}");
                assert!(moved == 0 || moved.signum() == next.facing);
                assert_eq!(next.comes, moved, "beat {beat}");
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

/// Where his crown is drawn, in cells along the edge: the one run of
/// three red cells, which no step of his moves on his picture.
fn his_crown(drawn: &Scene) -> f32 {
    let crown = drawn
        .blots
        .iter()
        .find(|blot| blot.ink == 'R' && blot.across == 3);
    crown.expect("he has a crown").column
}

/// The window is seen to hang where the box ticks: a crane comes its step
/// over the whole beat, each frame a little further the way it faces, and
/// one step goes into the next with no jump between them.
#[test]
fn a_crane_walks_its_step_a_little_each_frame() {
    let his = Bird::He.roam(false);
    let most = STEP as f32 * PERCH_FRAME.as_secs_f32() / PERCH_BEAT.as_secs_f32() + 0.001;
    let mut walked = 0;
    for beat in 0..his.beats() {
        let (now, next) = (his.at(beat), his.at(beat + 1));
        if now.comes == 0 || next.comes != now.comes {
            continue;
        }
        walked += 1;
        // This beat and the one after it, frame by frame.
        let from = PERCH_BEAT * beat;
        let mut last: Option<f32> = None;
        let mut into = Duration::ZERO;
        while into < PERCH_BEAT * 2 {
            let crown = his_crown(&scene(&BETWEEN, 1200.0, from + into, false));
            if let Some(last) = last {
                let moved = crown - last;
                assert!(moved.abs() <= most, "beat {beat} at {into:?}: {moved}");
                assert!(moved == 0.0 || moved.signum() == now.facing as f32);
            }
            last = Some(crown);
            into += PERCH_FRAME;
        }
    }
    assert!(walked > 20, "he walked {walked} beats");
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
        let drawn = scene(pack, width, Duration::from_millis(ms), false);
        prop_assert_eq!(drawn.first, first);
        prop_assert!((INSET..INSET + CELL).contains(&first));
        let (edge, far) = (edge as f32, (edge + (INSET / CELL) as i32) as f32);
        for blot in &drawn.blots {
            let end = blot.column + blot.across as f32;
            prop_assert!(ink(blot.ink).is_some());
            prop_assert!(blot.across >= 1 && blot.solid > 0.0 && blot.solid <= 1.0);
            prop_assert!(blot.row >= -SKY as f32, "{:?} is over the sky", blot);
            if blot.row >= 0.0 {
                prop_assert!(blot.row < 9.0 && blot.column >= far - 24.0, "{:?} is in the writing", blot);
                prop_assert!(end <= far, "{:?} is past the box", blot);
            } else {
                prop_assert!(blot.column >= 0.0 && end <= edge, "{:?} is off the edge", blot);
            }
        }
        // It holds a while, and while anything falls no longer than a frame.
        let next = drawn.next.unwrap();
        prop_assert!(next > Duration::ZERO);
        prop_assert!(pack.fall.is_none() || next <= PERCH_FRAME);
    }

    /// The picture is worked out from the clock alone, and holds for as
    /// long as it says: just before it is due it is the same, and by then
    /// it is another or due again.
    #[test]
    fn the_picture_changes_when_it_says_it_will(width in 480.0f32..1400.0, ms in 0u64..60_000) {
        let now = Duration::from_millis(ms);
        for pack in [&WINTER, &BETWEEN] {
            let drawn = scene(pack, width, now, false);
            let next = drawn.next.unwrap();
            let before = scene(pack, width, now + next - Duration::from_millis(1), false);
            prop_assert_eq!(&before.blots, &drawn.blots);
        }
    }
}

#[test]
fn with_reduce_motion_everything_stands_still() {
    for pack in ALL {
        let first = scene(pack, 720.0, Duration::ZERO, true);
        let later = scene(pack, 720.0, Duration::from_secs(41), true);
        assert_eq!(first.next, None);
        assert_eq!(first.blots, later.blots);
        // Nothing falls: nothing is higher than a bird.
        assert!(first.blots.iter().all(|blot| blot.row >= -GRID.1 as f32));
    }
}
