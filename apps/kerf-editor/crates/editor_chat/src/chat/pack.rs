//! What Kerf puts on the chat box: a [`Pack`]. The room behind the window
//! is the person's own; the box is Kerf's, and is dressed again whenever
//! Kerf publishes another pack: a season, or anything else it thinks of.
//!
//! A pack fills six places and may leave any of them empty: the line over
//! the box, what the two cranes wear, what lies along the top edge, what
//! stands at each end of it, what hangs in the far corner inside, and what
//! falls onto it. To publish one, add its entry to [`packs`] and name it in
//! [`ON`]; nothing else knows which pack is on.
//!
//! Everything a pack draws keeps to one standard, so that a scarf made
//! next year sits on this year's bird. A picture is cells on a grid, a
//! letter to a colour ([`ink`]); a cell is [`CELL`] points wherever it is
//! drawn, never scaled, and nothing is drawn or moved between cells. A
//! crane's picture is [`GRID`] cells and the bird stands on its last row.
//! What moves does so in whole beats and whole cells: pictures swap,
//! nothing slides.

mod crane;
mod draw;
mod packs;
mod scene;
mod trim;

pub use crane::{Bird, Frame, Leg, Move, Pose, Stance, AT_NECK, IN_BEAK, OVER_HEAD};
pub(super) use draw::line;
pub use packs::{ALL, AUTUMN, BETWEEN, PARTY, SPRING, SUMMER, WINTER};
pub use scene::{ready_takes, scene, Blot, Perch, Scene};
pub use trim::{edge_cells, Edge, Fall, Fleck};

use gpui::Rgba;

/// The pack that is on.
pub const ON: &Pack = &WINTER;

/// A crane's picture, in cells across and down.
pub const GRID: (i32, i32) = (18, 16);
/// A cell's side, in points.
pub const CELL: f32 = 3.0;
/// A step of a walk, in cells.
pub const STEP: i32 = 2;
/// How far in from each end of the box's top edge what lies on it starts.
pub const INSET: f32 = 24.0;
/// How far above the edge what falls onto it comes into sight, in cells.
pub const SKY: i32 = 22;
/// How far over the box the line stands: clear of the air things fall
/// through.
pub const LINE_OVER: f32 = SKY as f32 * CELL + 6.0;
/// The room a crane takes over the box, and, in a conversation under way,
/// how much of the far end of the edge the pair keeps to itself.
pub const PERCH_ROOM: f32 = GRID.1 as f32 * CELL;
pub const FAR_ROOM: f32 = 160.0;
/// The most letters the line has: more would not stay on one line at
/// its least size in the narrowest window, and the line is one line always.
pub const LINE_MOST: usize = 26;

/// A cell added to a picture: its row and column from the picture's top
/// left (a row above it is less than nothing), and its colour's letter.
pub type Dab = (i32, i32, char);

/// A picture: its rows from the top, a letter to a cell, `.` for none.
pub type Map = &'static [&'static str];

/// What Kerf puts on the chat box at one time.
#[derive(Clone, Copy, Debug)]
pub struct Pack {
    pub name: &'static str,
    /// Over the box, while the conversation is new: one line, at most
    /// [`LINE_MOST`] letters.
    pub line: &'static str,
    /// On the cranes: what he wears, and what she does. It goes in one of
    /// the three places a bird keeps for it ([`OVER_HEAD`], [`AT_NECK`],
    /// [`IN_BEAK`]) and shows while the bird stands or walks.
    pub wear: [&'static [Dab]; 2],
    /// Along the top edge.
    pub edge: Option<Edge>,
    /// At the near end of the edge and at the far one, each standing on it.
    pub ends: [Map; 2],
    /// In the far corner, inside the box.
    pub corner: &'static [Fleck],
    /// Falling onto the box, while the conversation is new.
    pub fall: Option<Fall>,
}

/// The colour a letter stands for; None for a letter that is none.
pub fn ink(letter: char) -> Option<Rgba> {
    let hex = match letter {
        // The cranes: white, crown, black (lifted, to show on a dark room),
        // beak, leg, eye.
        'W' => 0xf4f1ea,
        'R' => 0xe5483b,
        'K' => 0x565b66,
        'B' => 0xcdbe93,
        'L' => 0x9a958c,
        'E' => 0x161616,
        // What they wear and what lies on the box.
        'S' => 0xddb877,
        'P' => 0xf0b6be,
        'p' => 0xde8fa1,
        'G' => 0x7fa57a,
        'g' => 0x5f8a5c,
        'O' => 0xe58b3a,
        'n' => 0xe3e9f1,
        'T' => 0x7a5a47,
        'D' => 0xa9d3de,
        'd' => 0x5b8792,
        'Y' => 0xddb04a,
        'N' => 0xb9552f,
        'Z' => 0x918d86,
        'C' => 0x8fb7e8,
        _ => return None,
    };
    Some(gpui::rgb(hex))
}

/// The numbers what a pack scatters is drawn from: the same seed scatters
/// the same way on every machine and at every launch.
#[derive(Clone, Copy, Debug)]
pub struct Scatter(u32);

impl Scatter {
    pub fn new(seed: u32) -> Self {
        Self(seed)
    }

    /// The next number, from 0 up to but not 1.
    pub fn toss(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(self.0) / 4_294_967_296.0
    }

    /// The next whole number under `n`.
    pub fn under(&mut self, n: u32) -> u32 {
        ((self.toss() * f64::from(n)) as u32).min(n.saturating_sub(1))
    }
}
