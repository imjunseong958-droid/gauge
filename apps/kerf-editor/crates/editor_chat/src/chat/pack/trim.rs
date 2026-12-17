//! What a pack lays on the chat box itself: something along its top edge
//! ([`Edge`]), a little in its far corner ([`Fleck`]), and something
//! falling onto it ([`Fall`]). What is scattered is scattered from a seed,
//! so it lies the same way at every launch, and a wider box only shows
//! more of it.

use super::{Pack, Scatter, CELL, INSET};
use std::time::Duration;

/// What lies along an edge `n` cells long: its rows from the top, the last
/// one on the edge, each `n` letters.
pub type Edge = fn(usize) -> Vec<Vec<char>>;

/// A cell in the far corner inside the box: how many cells in from the
/// box's far end its far side is, its row from the top edge down, its
/// colour's letter, and how solid it is (1 wholly).
pub type Fleck = (i32, i32, char, f32);

/// What falls onto the box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fall {
    pub ink: char,
    /// How many are in the air at once.
    pub count: u32,
    /// About how long one takes to come down.
    pub takes: Duration,
    /// Whether it sways from side to side on its way.
    pub drifts: bool,
    /// Cells tall: a flake is 1, a streak of rain 2.
    pub tall: i32,
}

/// How many cells long the edge of a box `width` points wide is, and how
/// far in from the box's near end its first cell starts.
pub fn edge_cells(width: f32) -> (i32, f32) {
    let room = (width - 2.0 * INSET).max(0.0);
    let cells = (room / CELL).floor();
    (cells as i32, INSET + (room - cells * CELL) / 2.0)
}

/// `pack`'s edge for a box `width` points wide; no rows where it lays none.
pub fn edge_rows(pack: &Pack, width: f32) -> Vec<Vec<char>> {
    let (cells, _) = edge_cells(width);
    match pack.edge {
        Some(edge) if cells > 0 => edge(cells as usize),
        _ => Vec::new(),
    }
}

/// `pack`'s corner as (column on the edge's grid, row, letter, solidity),
/// for an edge `cells` long.
pub fn corner_cells(pack: &Pack, cells: i32) -> Vec<(i32, i32, char, f32)> {
    // The box ends `INSET` past the edge's last cell.
    let far = cells + (INSET / CELL) as i32;
    pack.corner
        .iter()
        .map(|&(from_far, row, ink, solid)| (far - from_far, row, ink, solid))
        .collect()
}

fn blank(rows: usize, n: usize) -> Vec<Vec<char>> {
    vec![vec!['.'; n]; rows]
}

fn put(rows: &mut [Vec<char>], row: usize, column: usize, ink: char) {
    if let Some(cell) = rows.get_mut(row).and_then(|row| row.get_mut(column)) {
        *cell = ink;
    }
}

/// Snow lying the whole way, deeper in places.
pub fn snow(n: usize) -> Vec<Vec<char>> {
    let mut scatter = Scatter::new(41);
    let mut deep = vec![1u8; n];
    let mut column = 2 + scatter.under(5) as usize;
    while column + 5 < n {
        let wide = 4 + scatter.under(9) as usize;
        for cell in deep.iter_mut().skip(column).take(wide) {
            *cell = 2;
        }
        if wide >= 8 && scatter.toss() < 0.5 {
            for cell in deep.iter_mut().skip(column + 2).take(wide - 5) {
                *cell = 3;
            }
        }
        column += wide + 5 + scatter.under(13) as usize;
    }
    [2u8, 1, 0]
        .into_iter()
        .map(|above| {
            deep.iter()
                .map(|&depth| if depth > above { 'n' } else { '.' })
                .collect()
        })
        .collect()
}

/// Plum petals where they fell, and a shoot or two.
pub fn petals(n: usize) -> Vec<Vec<char>> {
    let mut scatter = Scatter::new(52);
    let mut rows = blank(3, n);
    let mut column = 3 + scatter.under(4) as usize;
    while column + 3 < n {
        let kind = scatter.toss();
        if kind < 0.16 {
            put(&mut rows, 2, column, 'g');
            put(&mut rows, 1, column, 'g');
            put(&mut rows, 0, column + 1, 'G');
            put(&mut rows, 1, column - 1, 'G');
        } else {
            put(&mut rows, 2, column, if kind < 0.6 { 'P' } else { 'p' });
            if kind > 0.72 {
                put(&mut rows, 2, column + 1, 'P');
            }
            if kind > 0.9 {
                put(&mut rows, 1, column, 'P');
            }
        }
        column += 4 + scatter.under(9) as usize;
    }
    rows
}

/// Rain standing in beads and streaks.
pub fn rain(n: usize) -> Vec<Vec<char>> {
    let mut scatter = Scatter::new(63);
    let mut rows = blank(2, n);
    let mut column = 2 + scatter.under(4) as usize;
    while column + 5 < n {
        let kind = scatter.toss();
        if kind < 0.45 {
            let wide = 3 + scatter.under(4) as usize;
            for along in 0..wide {
                put(&mut rows, 1, column + along, 'd');
            }
            put(&mut rows, 1, column + 1, 'D');
        } else {
            put(&mut rows, 1, column, 'D');
            if kind > 0.8 {
                put(&mut rows, 0, column, 'D');
            }
        }
        column += 5 + scatter.under(9) as usize;
    }
    rows
}

/// Leaves blown along it.
pub fn leaves(n: usize) -> Vec<Vec<char>> {
    const TONES: [char; 5] = ['O', 'Y', 'N', 'Y', 'O'];
    let mut scatter = Scatter::new(74);
    let mut rows = blank(2, n);
    let mut column = 2 + scatter.under(4) as usize;
    while column + 4 < n {
        let wide = 1 + scatter.under(3) as usize;
        for along in 0..wide {
            put(
                &mut rows,
                1,
                column + along,
                TONES[scatter.under(5) as usize],
            );
        }
        if wide > 1 && scatter.toss() < 0.45 {
            put(&mut rows, 0, column + 1, TONES[scatter.under(5) as usize]);
        }
        column += 3 + scatter.under(8) as usize;
    }
    rows
}

/// Confetti, for no season at all.
pub fn confetti(n: usize) -> Vec<Vec<char>> {
    const TONES: [char; 5] = ['Y', 'P', 'C', 'G', 'O'];
    let mut scatter = Scatter::new(85);
    let mut rows = blank(2, n);
    let mut column = 2 + scatter.under(3) as usize;
    while column + 2 < n {
        put(&mut rows, 1, column, TONES[scatter.under(5) as usize]);
        if scatter.toss() < 0.3 {
            put(&mut rows, 1, column + 1, TONES[scatter.under(5) as usize]);
        }
        if scatter.toss() < 0.22 {
            put(&mut rows, 0, column, TONES[scatter.under(5) as usize]);
        }
        column += 2 + scatter.under(6) as usize;
    }
    rows
}

/// One thing in the air: where along the edge it comes down (a share of
/// the edge's length), how long it takes, how solid it is, and how far
/// through its fall it was as the view began (a share of the way).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Falling {
    pub along: f64,
    pub takes: Duration,
    pub solid: f32,
    pub begun: f64,
}

/// What `fall` keeps in the air.
pub fn falling(fall: &Fall) -> Vec<Falling> {
    let mut scatter = Scatter::new(83);
    (0..fall.count)
        .map(|index| {
            let along = (f64::from(index) + 0.15 + scatter.toss() * 0.7) / f64::from(fall.count);
            let takes = fall.takes.mul_f64(0.8 + scatter.toss() * 0.5);
            let solid = (0.45 + scatter.toss() * 0.45) as f32;
            let begun = scatter.toss();
            Falling {
                along,
                takes,
                solid,
                begun,
            }
        })
        .collect()
}
