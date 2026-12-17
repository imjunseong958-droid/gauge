//! What stands on the chat box at one moment ([`scene`]): the pack's trim,
//! what falls, and the two cranes, as cells on one grid, with how long the
//! picture holds before it is another. It is worked out from the clock
//! alone, so the view draws it whenever it draws and asks to be drawn again
//! only when a cell will have changed.

use super::crane::{Bird, Move, RESTS, RESTS_NARROW};
use super::trim::{corner_cells, edge_cells, edge_rows, falling, Fall};
use super::{Dab, Pack, GRID, SKY};
use editor_ui::theme::motion::{PERCH_BEAT, PERCH_BLINK, PERCH_BLINK_APART, PERCH_BLINK_SHUT};
use std::collections::BTreeMap;
use std::time::Duration;

/// How the pair stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Perch {
    /// Over a new conversation: the two roam the edge, and the pack's fall
    /// comes down.
    Roam,
    /// In a conversation under way: at the far end, out of the way.
    Idle,
    /// Kerf has worked this long: he pecks.
    Work(Duration),
    /// An answer came this long ago: he calls, once.
    Ready(Duration),
    /// Left alone, he has slept this long.
    Rest(Duration),
}

/// A run of cells of one colour along a row. Columns count from the first
/// cell of the edge towards the far end; row -1 stands on the edge, rows
/// from 0 down are inside the box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blot {
    pub column: i32,
    pub row: i32,
    pub across: i32,
    pub ink: char,
    pub solid: f32,
}

/// What stands on the box now.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub blots: Vec<Blot>,
    /// How far in from the box's near end column 0 starts, in points.
    pub first: f32,
    /// How long until a cell changes; None while the picture stays.
    pub next: Option<Duration>,
}

/// In a conversation under way, how many cells before the edge's far end
/// each bird's picture starts: he first, she nearer the end, a few cells
/// between them.
const FAR: [i32; 2] = [45, 23];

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

    fn runs(self) -> Vec<Blot> {
        let mut blots: Vec<Blot> = Vec::new();
        for ((row, column), (ink, solid)) in self.0 {
            match blots.last_mut() {
                Some(last)
                    if last.row == row
                        && last.column + last.across == column
                        && last.ink == ink
                        && last.solid == solid =>
                {
                    last.across += 1;
                }
                _ => blots.push(Blot {
                    column,
                    row,
                    across: 1,
                    ink,
                    solid,
                }),
            }
        }
        blots
    }
}

/// What `pack` puts on a box `width` points wide, `now` after the view
/// began, the pair standing as `perch` says. `still` (Reduce Motion) keeps
/// everything where it starts, and nothing falls.
pub fn scene(pack: &Pack, perch: Perch, width: f32, now: Duration, still: bool) -> Scene {
    let (edge, first) = edge_cells(width);
    let mut cells = Cells::default();
    let mut next: Option<Duration> = None;
    let mut sooner = |after: Duration| {
        next = Some(next.map_or(after, |next| next.min(after)));
    };

    // Behind everything: what falls, a cell a beat.
    if let (Perch::Roam, false, Some(fall)) = (perch, still, pack.fall.as_ref()) {
        let beat = whole(now, PERCH_BEAT);
        fall_cells(fall, edge, PERCH_BEAT * beat, &mut cells);
        sooner(until_next(now, PERCH_BEAT));
    }

    // On the edge: what lies along it, then what stands at each end.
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

    // In front: the pair.
    let narrow = edge < 2 * (RESTS[1] + 60 + GRID.0 / 2 + 1);
    for bird in Bird::BOTH {
        let own = bird.index();
        let (moves, clock, column) = match perch {
            Perch::Roam => {
                let rests = if narrow { RESTS_NARROW } else { RESTS };
                (bird.roam(narrow), now, edge / 2 + rests[own] - GRID.0 / 2)
            }
            Perch::Idle => (bird.idle(), now, edge - FAR[own]),
            Perch::Work(since) => (bird.work(), his(bird, since, now), edge - FAR[own]),
            Perch::Ready(since) => (bird.ready(), his(bird, since, now), edge - FAR[own]),
            Perch::Rest(since) => (bird.rest(), his(bird, since, now), edge - FAR[own]),
        };
        let stance = if still {
            moves.still()
        } else {
            let stance = moves.at(whole(clock, moves.beat));
            sooner(until_next(clock, moves.beat) + moves.beat * (stance.holds - 1));
            stance
        };
        let frame = moves.frames[stance.frame.min(moves.frames.len() - 1)];
        let map = frame.pose.map();
        let top = GRID.1 - map.len() as i32;
        let mut picture: Vec<Dab> = Vec::new();
        for (row, line) in map.iter().enumerate() {
            for (along, ink) in line.chars().enumerate() {
                picture.push((row as i32, along as i32, ink));
            }
        }
        if frame.pose.wears() {
            picture.extend_from_slice(pack.wear[own]);
        }
        picture.extend_from_slice(frame.with);
        if !still && frame.pose.blinks() {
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
    }

    Scene {
        blots: cells.runs(),
        first,
        next,
    }
}

/// How long the round of a move of `bird`'s that plays once takes: his
/// call as an answer comes.
pub fn ready_takes() -> Duration {
    let call: Move = Bird::He.ready();
    call.beat * call.beats()
}

/// The clock a move of his runs on (`since` what began it); she keeps the
/// view's.
fn his(bird: Bird, since: Duration, now: Duration) -> Duration {
    match bird {
        Bird::He => since,
        Bird::She => now,
    }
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

/// What is in the air at `clock`, over an edge `edge` cells long: each
/// thing comes into sight [`SKY`] cells above the edge, clear, and is
/// whole by the time it is halfway down.
fn fall_cells(fall: &Fall, edge: i32, clock: Duration, cells: &mut Cells) {
    const STEPS: f64 = 24.0;
    for thing in falling(fall) {
        let through =
            (clock.as_secs_f64() / thing.takes.as_secs_f64().max(0.001) + thing.begun).fract();
        let (sway, down) = if fall.drifts {
            // Four reaches, six steps each: out to one side, back, out to
            // the other, back.
            const SWAY: [f64; 5] = [0.0, 3.0, 0.0, -3.0, 0.0];
            let reach = ((through * 4.0) as usize).min(3);
            let step = ((through * 4.0).fract() * 6.0).floor() / 6.0;
            let from = (reach as f64) / 4.0;
            (
                SWAY[reach] + (SWAY[reach + 1] - SWAY[reach]) * step,
                -2.0 + STEPS * (from + step / 4.0),
            )
        } else {
            (0.0, -2.0 + (through * STEPS).floor())
        };
        let column = (thing.along * f64::from(edge)).round() as i32 + sway.round() as i32;
        let top = down.round() as i32;
        for part in 0..fall.tall {
            let under = top + part;
            if (0..SKY).contains(&under) && (0..edge).contains(&column) {
                let seen = ((under as f32 + 0.5) / SKY as f32 / 0.55).min(1.0);
                cells.put(column, under - SKY, fall.ink, thing.solid * seen);
            }
        }
    }
}
