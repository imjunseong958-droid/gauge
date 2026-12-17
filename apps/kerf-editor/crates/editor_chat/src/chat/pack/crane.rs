//! The two cranes that live on the chat box: how each is drawn standing,
//! stepping, working and resting ([`Pose`]), and how they move along the
//! box's top edge, which is their ground ([`Move`]).
//!
//! He fills 16 by 13 cells; she is a cell shorter in the leg and narrower
//! in the body, with the smaller crown. The neck is two cells and the head
//! sits over the body, so a bird is about as wide as it is tall and stands
//! steady.

use super::{Dab, Map, STEP};
use std::time::Duration;

/// Where on a bird's picture a pack may draw, as (column, row, cells
/// across, cells down) of the grid: over the head, at the neck, in the beak.
pub const OVER_HEAD: (i32, i32, i32, i32) = (7, 0, 10, 3);
pub const AT_NECK: (i32, i32, i32, i32) = (9, 6, 4, 3);
pub const IN_BEAK: (i32, i32, i32, i32) = (13, 3, 5, 6);

/// Which of the pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bird {
    He,
    She,
}

/// A way a bird is drawn. A map is 16 cells wide, stands on its last row,
/// and is set one cell in from the left of the grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    /// Standing on the back leg, the front one tucked up.
    Wait,
    /// The other half of a step: the front leg down, the back one lifted.
    Step,
    /// Hers.
    WaitHers,
    StepHers,
    /// Head down, at work.
    Work,
    /// Between two pecks: the head a little up.
    Peck,
    /// Done: head back, beak open.
    Ready,
    /// Asleep, head under the wing.
    Rest,
}

impl Pose {
    pub fn map(self) -> Map {
        match self {
            Pose::Wait => &[
                "........RRR.....",
                "........WWEW....",
                "........WWWWBBB.",
                ".........KK.....",
                "........KKK.....",
                "...WWWWWKKW.....",
                "..WWWWWWWWWW....",
                ".KWWWWWWWWWW....",
                "KKKKWWWWWWW.....",
                "KK....L..L......",
                "......L.LL......",
                "......L.........",
                ".....LLL........",
            ],
            Pose::Step => &[
                "........RRR.....",
                "........WWEW....",
                "........WWWWBBB.",
                ".........KK.....",
                "........KKK.....",
                "...WWWWWKKW.....",
                "..WWWWWWWWWW....",
                ".KWWWWWWWWWW....",
                "KKKKWWWWWWW.....",
                "KK....L..L......",
                ".....LL..L......",
                ".........L......",
                "........LLL.....",
            ],
            Pose::WaitHers => &[
                ".........RR.....",
                "........WWEW....",
                "........WWWWBB..",
                ".........KK.....",
                "........KKK.....",
                "....WWWWKKW.....",
                "...WWWWWWWWW....",
                "..KWWWWWWWWW....",
                ".KKKWWWWWWW.....",
                ".K....L..L......",
                "......L.LL......",
                ".....LLL........",
            ],
            Pose::StepHers => &[
                ".........RR.....",
                "........WWEW....",
                "........WWWWBB..",
                ".........KK.....",
                "........KKK.....",
                "....WWWWKKW.....",
                "...WWWWWWWWW....",
                "..KWWWWWWWWW....",
                ".KKKWWWWWWW.....",
                ".K....L..L......",
                ".....LL..L......",
                "........LLL.....",
            ],
            Pose::Work => &[
                "...WWWWWWKK.....",
                "..WWWWWWWWKKK...",
                ".KWWWWWWWWW.KK..",
                "KKKKWWWWWW.RWWW.",
                "KK....L..L.RWEW.",
                "......L..L..WWW.",
                "......L..L...B..",
                ".....LL.LL...B..",
            ],
            Pose::Peck => &[
                "...WWWWWWKK.....",
                "..WWWWWWWWKKKK..",
                ".KWWWWWWWWW.RWWW",
                "KKKKWWWWWW..RWEW",
                "KK....L..L...WWB",
                "......L..L.....B",
                "......L..L......",
                ".....LL.LL......",
            ],
            Pose::Ready => &[
                "..........B.B...",
                "..........BB....",
                "........RWWW....",
                "..K.....RWEW....",
                ".KWW.....KK.....",
                ".WWWWWWWKKW.....",
                "..WWWWWWWWWW....",
                ".KWWWWWWWWWW....",
                "KKKKWWWWWWW.....",
                "KK....L..L......",
                "......L.LL......",
                "......L.........",
                ".....LLL........",
            ],
            Pose::Rest => &[
                "....RRR.........",
                "...WWWWW........",
                ".BBWEEWWWWW.....",
                "..WWWWWWWWWW....",
                ".KWWWWWWWWWW....",
                "KKKKWWWWWWW.....",
                "KK....L..L......",
                "......L.LL......",
                "......L.........",
                ".....LLL........",
            ],
        }
    }

    /// Whether what a pack gives the bird to wear fits: the head is where
    /// it is when standing.
    pub fn wears(self) -> bool {
        matches!(
            self,
            Pose::Wait | Pose::Step | Pose::WaitHers | Pose::StepHers
        )
    }

    /// Whether the eye is where a blink closes it.
    pub fn blinks(self) -> bool {
        self.wears()
    }
}

/// One picture of a move: a pose, and what is drawn with it (the Zs of
/// sleep), placed as a pack's wear is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub pose: Pose,
    pub with: &'static [Dab],
}

const fn frame(pose: Pose) -> Frame {
    Frame { pose, with: &[] }
}

/// A stretch of a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leg {
    /// Shows picture `.0` for `.1` beats, where the bird is.
    Hold(usize, u32),
    /// Turns to face the other way, or this one (1 towards the far end, -1
    /// towards the near): two beats standing.
    Turn(i32),
    /// Walks to so many cells from where the bird rests, a step a beat,
    /// facing the way it goes.
    Walk(i32),
}

/// How a bird stands at one beat of a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stance {
    /// Which of the move's pictures.
    pub frame: usize,
    /// Cells from where the bird rests, towards the far end.
    pub x: i32,
    /// 1 facing the far end, -1 the near.
    pub facing: i32,
    /// Beats until it stands another way.
    pub holds: u32,
}

/// A way of moving: its pictures, and its legs, gone round for good.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Move {
    pub beat: Duration,
    pub frames: &'static [Frame],
    /// The way the bird faces as the move starts.
    pub facing: i32,
    pub legs: &'static [Leg],
}

impl Move {
    /// How many beats one round takes.
    pub fn beats(&self) -> u32 {
        let mut x = 0;
        self.legs
            .iter()
            .map(|leg| match *leg {
                Leg::Hold(_, beats) => beats,
                Leg::Turn(_) => 2,
                Leg::Walk(to) => {
                    let steps = steps(x, to);
                    x = to;
                    steps
                }
            })
            .sum()
    }

    /// How the bird stands `beat` beats in (round and round).
    pub fn at(&self, beat: u32) -> Stance {
        let total = self.beats().max(1);
        let mut left = beat % total;
        let (mut x, mut facing) = (0, self.facing);
        for leg in self.legs {
            match *leg {
                Leg::Hold(frame, beats) => {
                    if left < beats {
                        return Stance {
                            frame,
                            x,
                            facing,
                            holds: beats - left,
                        };
                    }
                    left -= beats;
                }
                Leg::Turn(to) => {
                    facing = to;
                    if left < 2 {
                        return Stance {
                            frame: 0,
                            x,
                            facing,
                            holds: 2 - left,
                        };
                    }
                    left -= 2;
                }
                Leg::Walk(to) => {
                    let count = steps(x, to);
                    facing = if to < x { -1 } else { 1 };
                    if left < count {
                        // The first step lifts the leg, the next sets it down.
                        let step = left as i32 + 1;
                        return Stance {
                            frame: (step % 2) as usize,
                            x: x + facing * STEP * step,
                            facing,
                            holds: 1,
                        };
                    }
                    left -= count;
                    x = to;
                }
            }
        }
        Stance {
            frame: 0,
            x,
            facing,
            holds: 1,
        }
    }

    /// How the bird stands with nothing moving (Reduce Motion): as the
    /// move starts.
    pub fn still(&self) -> Stance {
        Stance {
            holds: u32::MAX,
            ..self.at(0)
        }
    }
}

fn steps(from: i32, to: i32) -> u32 {
    (to - from).unsigned_abs() / STEP as u32
}

const STANDS: &[Frame] = &[frame(Pose::Wait), frame(Pose::Step)];
const STANDS_HERS: &[Frame] = &[frame(Pose::WaitHers), frame(Pose::StepHers)];
const PECKS: &[Frame] = &[frame(Pose::Work), frame(Pose::Peck)];
const CALLS: &[Frame] = &[frame(Pose::Ready), frame(Pose::Wait)];
const SLEEPS: &[Frame] = &[
    frame(Pose::Rest),
    Frame {
        pose: Pose::Rest,
        with: SLEEP,
    },
    Frame {
        pose: Pose::Rest,
        with: DEEP_SLEEP,
    },
];

/// Where each rests on a box with room, in cells from the middle of its
/// top edge, and on a narrow one.
pub const RESTS: [i32; 2] = [-26, 26];
pub const RESTS_NARROW: [i32; 2] = [-15, 15];

impl Bird {
    pub const BOTH: [Bird; 2] = [Bird::He, Bird::She];

    /// 0 for him, 1 for her: which of a pair of things is this bird's.
    pub fn index(self) -> usize {
        match self {
            Bird::He => 0,
            Bird::She => 1,
        }
    }

    /// Over a new conversation the two wander apart along the box and come
    /// back to meet in the middle: he rests left of it facing her, she
    /// right of it facing him. A narrow box keeps them close. All four
    /// rounds are as long, so the pair stays in step with itself.
    pub fn roam(self, narrow: bool) -> Move {
        use Leg::{Hold, Turn, Walk};
        let (frames, facing, legs): (_, _, &'static [Leg]) = match (self, narrow) {
            (Bird::He, false) => (
                STANDS,
                1,
                &[
                    Hold(0, 14),
                    Turn(-1),
                    Walk(-60),
                    Hold(1, 8),
                    Hold(0, 8),
                    Turn(1),
                    Walk(12),
                    Hold(0, 22),
                    Turn(-1),
                    Walk(0),
                    Turn(1),
                    Hold(1, 14),
                    Hold(0, 14),
                ],
            ),
            (Bird::She, false) => (
                STANDS_HERS,
                -1,
                &[
                    Hold(0, 6),
                    Turn(1),
                    Walk(60),
                    Hold(1, 10),
                    Hold(0, 8),
                    Turn(-1),
                    Walk(-12),
                    Hold(0, 30),
                    Turn(1),
                    Walk(0),
                    Turn(-1),
                    Hold(1, 12),
                    Hold(0, 14),
                ],
            ),
            (Bird::He, true) => (
                STANDS,
                1,
                &[
                    Hold(0, 14),
                    Turn(-1),
                    Walk(-22),
                    Hold(1, 8),
                    Hold(0, 27),
                    Turn(1),
                    Walk(4),
                    Hold(0, 45),
                    Turn(-1),
                    Walk(0),
                    Turn(1),
                    Hold(1, 14),
                    Hold(0, 18),
                ],
            ),
            (Bird::She, true) => (
                STANDS_HERS,
                -1,
                &[
                    Hold(0, 6),
                    Turn(1),
                    Walk(22),
                    Hold(1, 10),
                    Hold(0, 27),
                    Turn(-1),
                    Walk(-4),
                    Hold(0, 53),
                    Turn(1),
                    Walk(0),
                    Turn(-1),
                    Hold(1, 12),
                    Hold(0, 18),
                ],
            ),
        };
        Move {
            beat: BEAT,
            frames,
            facing,
            legs,
        }
    }

    /// In a conversation under way they keep to the far end, facing each
    /// other, shifting from one leg to the other now and then.
    pub fn idle(self) -> Move {
        use Leg::Hold;
        match self {
            Bird::He => Move {
                beat: IDLE_BEAT,
                frames: STANDS,
                facing: 1,
                legs: &[Hold(0, 22), Hold(1, 14), Hold(0, 6)],
            },
            Bird::She => Move {
                beat: IDLE_BEAT,
                frames: STANDS_HERS,
                facing: -1,
                legs: &[Hold(0, 9), Hold(1, 17), Hold(0, 20)],
            },
        }
    }

    /// While Kerf works he pecks at the box; she keeps her watch.
    pub fn work(self) -> Move {
        use Leg::Hold;
        match self {
            Bird::He => Move {
                beat: WORK_BEAT,
                frames: PECKS,
                facing: 1,
                legs: &[
                    Hold(0, 1),
                    Hold(1, 1),
                    Hold(0, 1),
                    Hold(1, 1),
                    Hold(0, 1),
                    Hold(1, 5),
                ],
            },
            Bird::She => self.idle(),
        }
    }

    /// As an answer comes he throws his head back and calls, once
    /// ([`Move::beats`] of it), and stands again.
    pub fn ready(self) -> Move {
        use Leg::Hold;
        match self {
            Bird::He => Move {
                beat: READY_BEAT,
                frames: CALLS,
                facing: 1,
                legs: &[Hold(0, 3), Hold(1, 1), Hold(0, 3), Hold(1, 6)],
            },
            Bird::She => self.idle(),
        }
    }

    /// Left alone long enough he sleeps, head under his wing.
    pub fn rest(self) -> Move {
        use Leg::Hold;
        match self {
            Bird::He => Move {
                beat: REST_BEAT,
                frames: SLEEPS,
                facing: 1,
                legs: &[Hold(0, 2), Hold(1, 2), Hold(2, 3)],
            },
            Bird::She => self.idle(),
        }
    }
}

/// A small z over a sleeping bird, and a larger one over that.
const SLEEP: &[Dab] = &[
    (0, 9, 'Z'),
    (0, 10, 'Z'),
    (1, 10, 'Z'),
    (2, 10, 'Z'),
    (2, 11, 'Z'),
];
const DEEP_SLEEP: &[Dab] = &[
    (0, 9, 'Z'),
    (0, 10, 'Z'),
    (1, 10, 'Z'),
    (2, 10, 'Z'),
    (2, 11, 'Z'),
    (-3, 12, 'Z'),
    (-3, 13, 'Z'),
    (-3, 14, 'Z'),
    (-2, 13, 'Z'),
    (-1, 12, 'Z'),
    (-1, 13, 'Z'),
    (-1, 14, 'Z'),
];

/// A beat of a walk; of the shifting in a conversation under way; of a
/// peck; of the call; of sleep.
pub const BEAT: Duration = editor_ui::theme::motion::PERCH_BEAT;
pub const IDLE_BEAT: Duration = editor_ui::theme::motion::PERCH_IDLE_BEAT;
pub const WORK_BEAT: Duration = editor_ui::theme::motion::PERCH_WORK_BEAT;
pub const READY_BEAT: Duration = editor_ui::theme::motion::PERCH_READY_BEAT;
pub const REST_BEAT: Duration = editor_ui::theme::motion::PERCH_REST_BEAT;
