//! What stands on a new conversation's chat box at one moment ([`scene`]):
//! the pack's trim, what falls, and the two cranes, as cells of one size,
//! with how long the picture holds before it is another. It is worked out from the clock
//! alone, so the view draws it whenever it draws and asks to be drawn again
//! only when a cell will have changed.
//!
//! What stands still is on one grid. What walks or falls is placed anew
//! every [`PERCH_FRAME`], part of the way between two cells: moved a whole
//! cell at a time on the beat, the whole box was seen to tick, and read as
//! a window that had hung.

use super::crane::{Bird, RESTS, RESTS_NARROW};
use super::trim::{corner_cells, edge_cells, edge_rows, falling, Fall};
use super::{Dab, Pack, GRID, SKY};
use editor_ui::theme::motion::{PERCH_BLINK, PERCH_BLINK_APART, PERCH_BLINK_SHUT, PERCH_FRAME};
use std::collections::BTreeMap;
use std::time::Duration;

/// A run of cells of one colour along a row. Columns count from the first
/// cell of the edge towards the far end; row -1 stands on the edge, rows
/// from 0 down are inside the box. What stands still is on whole columns
/// and rows; a crane walking and what falls are part of the way to the
/// next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blot {
    pub column: f32,
    pub row: f32,
    pub across: i32,
    pub ink: char,
    pub solid: f32,
}

/// What stands on the box now.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    /// From the back to the front: what falls, what lies on the box, the
    /// pair.
    pub blots: Vec<Blot>,
    /// How far in from the box's near end column 0 starts, in points.
    pub first: f32,
    /// How long until a cell changes; None while the picture stays.
    pub next: Option<Duration>,
}

/// The cells of a picture as it is being put together: a later one
/// painted over an earlier.
#[derive(Default)]
struct Cells(BTreeMap<(i32, i32), (char, f32)>);

impl Cells {
    fn put(&mut self, column: i32, row: i32, ink: char, solid: f32) {
        if ink != '.' {
            self.0.insert((row, column), (ink, solid));
        }
    }

    /// `map` with its last row at `foot` and its first column at `column`.
    fn stand(&mut self, map: &[&str], column: i32, foot: i32) {
        let top = foot + 1 - map.len() as i32;
        for (row, line) in map.iter().enumerate() {
            for (along, ink) in line.chars().enumerate() {
                self.put(column + along as i32, top + row as i32, ink, 1.0);
            }
        }
    }

    /// The cells as runs along their rows, onto `blots`: each `slid`
    /// cells along from where it is on the grid.
    fn runs(self, slid: f32, blots: &mut Vec<Blot>) {
        let mut last: Option<(i32, i32)> = None;
        for ((row, column), (ink, solid)) in self.0 {
            match blots.last_mut().filter(|_| last == Some((row, column - 1))) {
                Some(run) if run.ink == ink && run.solid == solid => run.across += 1,
                _ => blots.push(Blot {
                    column: column as f32 + slid,
                    row: row as f32,
                    across: 1,
                    ink,
                    solid,
                }),
            }
            last = Some((row, column));
        }
    }
}

/// What `pack` puts on a box `width` points wide, `now` after the view
/// began: the pair roam its edge, and the pack's fall comes down. `still`
/// (Reduce Motion) keeps everything where it starts, and nothing falls.
pub fn scene(pack: &Pack, width: f32, now: Duration, still: bool) -> Scene {
    let (edge, first) = edge_cells(width);
    let mut blots: Vec<Blot> = Vec::new();
    let mut next: Option<Duration> = None;
    let mut sooner = |after: Duration| {
        next = Some(next.map_or(after, |next| next.min(after)));
    };

    // Behind everything: what falls, a little further down each frame.
    if let (false, Some(fall)) = (still, pack.fall.as_ref()) {
        fall_blots(
            fall,
            edge,
            PERCH_FRAME * whole(now, PERCH_FRAME),
            &mut blots,
        );
        sooner(until_next(now, PERCH_FRAME));
    }

    // On the edge: what lies along it, then what stands at each end.
    let mut cells = Cells::default();
    let rows = edge_rows(pack, width);
    let depth = rows.len() as i32;
    for (row, line) in rows.iter().enumerate() {
        for (column, ink) in line.iter().enumerate() {
            cells.put(column as i32, row as i32 - depth, *ink, 1.0);
        }
    }
    let [near, far] = pack.ends;
    cells.stand(near, 0, -1);
    let wide = far
        .iter()
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0) as i32;
    cells.stand(far, edge - wide, -1);
    for (column, row, ink, solid) in corner_cells(pack, edge) {
        cells.put(column, row, ink, solid);
    }
    cells.runs(0.0, &mut blots);

    // In front: the pair.
    let narrow = edge < 2 * (RESTS[1] + 60 + GRID.0 / 2 + 1);
    let rests = if narrow { RESTS_NARROW } else { RESTS };
    for bird in Bird::BOTH {
        let own = bird.index();
        let moves = bird.roam(narrow);
        let column = edge / 2 + rests[own] - GRID.0 / 2;
        let (stance, slid) = if still {
            (moves.still(), 0.0)
        } else {
            let stance = moves.at(whole(now, moves.beat));
            sooner(until_next(now, moves.beat) + moves.beat * (stance.holds - 1));
            // A step is walked, not jumped: the bird comes its way over
            // the whole beat, a little of it each frame, and stands where
            // the step lands as the beat ends.
            let slid = if stance.comes == 0 {
                0.0
            } else {
                let into = remainder(now, moves.beat);
                sooner(until_next(into, PERCH_FRAME));
                let come = (PERCH_FRAME * whole(into, PERCH_FRAME)).as_secs_f32()
                    / moves.beat.as_secs_f32();
                stance.comes as f32 * (come.min(1.0) - 1.0)
            };
            (stance, slid)
        };
        let map = moves.frames[stance.frame.min(moves.frames.len() - 1)].map();
        let top = GRID.1 - map.len() as i32;
        let mut picture: Vec<Dab> = Vec::new();
        for (row, line) in map.iter().enumerate() {
            for (along, ink) in line.chars().enumerate() {
                picture.push((row as i32, along as i32, ink));
            }
        }
        picture.extend_from_slice(pack.wear[own]);
        if !still {
            // Her eye shuts a while after his, so the two never blink as one.
            let apart = PERCH_BLINK_APART * own as u32;
            let phase = remainder(now + apart, PERCH_BLINK);
            let opens = PERCH_BLINK - PERCH_BLINK_SHUT;
            if phase >= opens {
                picture.push((1, 10, 'W'));
                sooner(PERCH_BLINK - phase);
            } else {
                sooner(opens - phase);
            }
        }
        let mut cells = Cells::default();
        for (row, along, ink) in picture {
            // A map is set a cell in from the grid's left; facing the near
            // end, the whole picture is turned over.
            let across = along + 1;
            let across = if stance.facing < 0 {
                GRID.0 - 1 - across
            } else {
                across
            };
            cells.put(column + stance.x + across, top + row - GRID.1, ink, 1.0);
        }
        cells.runs(slid, &mut blots);
    }

    Scene { blots, first, next }
}

fn whole(clock: Duration, beat: Duration) -> u32 {
    (clock.as_millis() / beat.as_millis().max(1)) as u32
}

fn remainder(clock: Duration, period: Duration) -> Duration {
    Duration::from_millis((clock.as_millis() % period.as_millis().max(1)) as u64)
}

fn until_next(clock: Duration, beat: Duration) -> Duration {
    beat - remainder(clock, beat)
}

/// What is in the air at `clock`, over an edge `edge` cells long, onto
/// `blots`: each thing comes into sight [`SKY`] cells above the edge,
/// clear, is whole by the time it is halfway down, and is gone as it comes
/// to stand on the edge.
fn fall_blots(fall: &Fall, edge: i32, clock: Duration, blots: &mut Vec<Blot>) {
    /// Cells a thing comes down from first to last, the first two of them
    /// over the sky, out of sight.
    const WAY: f64 = 24.0;
    /// Cells a thing that drifts sways to each side on its way.
    const SWAY: f64 = 3.0;
    for thing in falling(fall) {
        let through =
            (clock.as_secs_f64() / thing.takes.as_secs_f64().max(0.001) + thing.begun).fract();
        // Out to one side, back, out to the other, back.
        let sway = if fall.drifts {
            SWAY * (through * std::f64::consts::TAU).sin()
        } else {
            0.0
        };
        let column = ((thing.along * f64::from(edge)).round() + sway) as f32;
        let top = (WAY * through - 2.0) as f32;
        for part in 0..fall.tall {
            let under = top + part as f32;
            if (0.0..=(SKY - 1) as f32).contains(&under)
                && (0.0..=(edge - 1) as f32).contains(&column)
            {
                let seen = ((under + 0.5) / SKY as f32 / 0.55).min(1.0);
                blots.push(Blot {
                    column,
                    row: under - SKY as f32,
                    across: 1,
                    ink: fall.ink,
                    solid: thing.solid * seen,
                });
            }
        }
    }
}
