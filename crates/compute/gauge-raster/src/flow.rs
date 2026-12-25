//! Motion between two frames, estimated on the CPU: a coarse field of one vector per tile for
//! the trackers ([`block_flow`]), and the per-pixel flow that synthesises an in-between frame
//! for retimed footage ([`interpolate`]).
//!
//! [`block_flow`] is hierarchical block matching, the standard motion search of video coders and
//! frame-rate converters. Both frames are reduced to luma pyramids. On the smallest level every
//! tile searches a square neighbourhood for the whole-pixel offset with the least sum of absolute
//! differences (SAD). Going one level finer, each tile only re-searches one pixel around the
//! doubled vectors of itself and its four neighbours on the coarser level. At full resolution the
//! SAD of the two neighbours along each axis gives a parabola whose vertex is the sub-pixel
//! offset, and a component-wise median over 3 × 3 tiles discards stray vectors.

use rayon::prelude::*;

use crate::Image;

mod dense;

pub use dense::{interpolate, WIN, WORK_W};

/// Tile motion from frame A to frame B: one vector (pixels) per `block × block` tile of A.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Flow {
    pub width: u32,
    pub height: u32,
    pub block: u32,
    /// Number of tiles in a row and in a column.
    pub cols: usize,
    pub rows: usize,
    pub v: Vec<[f32; 2]>,
}

#[inline]
fn lerp(from: f32, to: f32, t: f32) -> f32 {
    from + (to - from) * t
}

impl Flow {
    /// Motion at the pixel position `(x, y)`, blended bilinearly from the four nearest tile
    /// centres (the outermost tiles' vectors hold beyond their centres).
    pub fn at(&self, x: f64, y: f64) -> [f32; 2] {
        if self.v.is_empty() {
            return [0.0; 2];
        }
        let size = self.block as f64;
        let (last_col, last_row) = (self.cols - 1, self.rows - 1);
        let gx = (x / size - 0.5).clamp(0.0, last_col as f64);
        let gy = (y / size - 0.5).clamp(0.0, last_row as f64);
        let (c0, r0) = (gx.floor() as usize, gy.floor() as usize);
        let (c1, r1) = ((c0 + 1).min(last_col), (r0 + 1).min(last_row));
        let (fx, fy) = ((gx - c0 as f64) as f32, (gy - r0 as f64) as f32);
        let tile = |c: usize, r: usize| self.v[c + r * self.cols];
        let (nw, ne, sw, se) = (tile(c0, r0), tile(c1, r0), tile(c0, r1), tile(c1, r1));
        [0, 1].map(|k| lerp(lerp(nw[k], ne[k], fx), lerp(sw[k], se[k], fx), fy))
    }
}

/// One level of a luma pyramid.
struct Luma {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl Luma {
    /// Rec. 709 luma of the premultiplied pixels, with a quarter of alpha added so coverage
    /// edges match even where colours do not.
    fn of(img: &Image) -> Luma {
        let v = img
            .pixels()
            .par_iter()
            .map(|&[r, g, b, a]| 0.2126 * r + 0.7152 * g + 0.0722 * b + 0.25 * a)
            .collect();
        Luma {
            w: img.w,
            h: img.h,
            v,
        }
    }

    /// Half size (rounded down, at least 1): the mean of each 2 × 2 cell, clamped at the edges.
    fn halved(&self) -> Luma {
        let w = (self.w / 2).max(1);
        let h = (self.h / 2).max(1);
        let v = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (2 * (i % w), 2 * (i / w));
                let (x0, x1) = (x.min(self.w - 1), (x + 1).min(self.w - 1));
                let row0 = y.min(self.h - 1) * self.w;
                let row1 = (y + 1).min(self.h - 1) * self.w;
                (self.v[row0 + x0] + self.v[row0 + x1] + self.v[row1 + x0] + self.v[row1 + x1])
                    * 0.25
            })
            .collect();
        Luma { w, h, v }
    }

    #[inline]
    fn clamped(&self, x: i64, y: i64) -> f32 {
        let col = x.clamp(0, self.w as i64 - 1) as usize;
        let row = y.clamp(0, self.h as i64 - 1) as usize;
        self.v[row * self.w + col]
    }
}

/// Sum of absolute differences between the `size`-square block of `a` whose top-left is
/// `corner` and the same block of `b` moved by `offset`.
fn block_sad(a: &Luma, b: &Luma, corner: [i64; 2], size: i64, offset: [i64; 2]) -> f32 {
    let mut total = 0.0f32;
    for y in corner[1]..corner[1] + size {
        for x in corner[0]..corner[0] + size {
            total += (a.clamped(x, y) - b.clamped(x + offset[0], y + offset[1])).abs();
        }
    }
    total
}

/// Tile `(col, row)` moved by each of `offsets`, as flat indices, skipping those off the grid.
fn neighbours(
    col: i64,
    row: i64,
    cols: usize,
    rows: usize,
    offsets: impl IntoIterator<Item = (i64, i64)>,
) -> impl Iterator<Item = usize> {
    offsets.into_iter().filter_map(move |(dc, dr)| {
        let c = usize::try_from(col + dc).ok()?;
        let r = usize::try_from(row + dr).ok()?;
        (c < cols && r < rows).then_some(r * cols + c)
    })
}

/// Luma pyramids of `a` and `b` (full resolution first), halved while a level still spans at
/// least four `extent`-sized blocks each way, and at most four levels deep.
fn pyramids(a: &Image, b: &Image, extent: usize) -> (Vec<Luma>, Vec<Luma>) {
    let mut pa = vec![Luma::of(a)];
    let mut pb = vec![Luma::of(b)];
    while pa.len() < 4 {
        let Some(last) = pa.last() else { break };
        if last.w / 2 < extent * 2 || last.h / 2 < extent * 2 {
            break;
        }
        let next_a = last.halved();
        let next_b = pb.last().map(Luma::halved);
        pa.push(next_a);
        pb.extend(next_b);
    }
    (pa, pb)
}

/// Block matching from `a` to `b` (same size). `block` is both the tile size and the matched
/// block at full resolution; `radius` the search reach on the coarsest level, which covers
/// motion of roughly `radius · 2^levels` pixels.
pub fn block_flow(a: &Image, b: &Image, block: u32, radius: i32) -> Flow {
    block_flow_window(a, b, block, block, radius)
}

/// [`block_flow`] with the vector spacing and the matched block chosen apart: a vector for every
/// `tile × tile` tile, matched with the `window × window` block centred on that tile (as
/// Timewarp's Vector Detail and Block Size set them).
pub fn block_flow_window(a: &Image, b: &Image, tile: u32, window: u32, radius: i32) -> Flow {
    let tile = tile.max(2) as usize;
    let window = window.max(4) as i64;
    let (cols, rows) = (a.w.div_ceil(tile).max(1), a.h.div_ceil(tile).max(1));
    let mut flow = Flow {
        width: a.width(),
        height: a.height(),
        block: tile as u32,
        cols,
        rows,
        v: vec![[0.0; 2]; cols * rows],
    };
    let too_small = a.w < tile || a.h < tile || (a.w as i64) < window || (a.h as i64) < window;
    if (a.w, a.h) != (b.w, b.h) || too_small {
        return flow;
    }
    let tiles = cols * rows;
    let grid = |i: usize| ((i % cols) as i64, (i / cols) as i64);
    // Top-left of tile `i`'s matched block on the full-resolution frame.
    let shift = tile as i64 / 2 - window / 2;
    let corner = |i: usize| {
        let (col, row) = grid(i);
        [col * tile as i64 + shift, row * tile as i64 + shift]
    };
    let (pa, pb) = pyramids(a, b, (tile as i64).max(window) as usize);

    // Whole-pixel search, coarsest level first.
    let coarsest = pa.len() - 1;
    let mut found: Vec<[i64; 2]> = vec![[0, 0]; tiles];
    for level in (0..=coarsest).rev() {
        let (la, lb) = (&pa[level], &pb[level]);
        let factor = 1i64 << level;
        let size = (window / factor).max(4);
        let reach = if level == coarsest { radius as i64 } else { 1 };
        let coarser = std::mem::take(&mut found);
        found = (0..tiles)
            .into_par_iter()
            .map(|i| {
                let full = corner(i);
                let at = [full[0] / factor, full[1] / factor];
                let mut starts = vec![[0i64, 0]];
                if level != coarsest {
                    let (col, row) = grid(i);
                    let cross = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];
                    starts.extend(
                        neighbours(col, row, cols, rows, cross).map(|j| coarser[j].map(|d| 2 * d)),
                    );
                }
                starts.sort_unstable();
                starts.dedup();
                let mut best = [0i64, 0];
                let mut best_cost = f32::INFINITY;
                for start in starts {
                    for dy in -reach..=reach {
                        for dx in -reach..=reach {
                            let d = [start[0] + dx, start[1] + dy];
                            // Prefer shorter vectors by a hair, so flat areas do not wander.
                            let length = (d[0].abs() + d[1].abs()) as f32;
                            let cost = block_sad(la, lb, at, size, d) + 1e-4 * length;
                            if cost < best_cost {
                                (best, best_cost) = (d, cost);
                            }
                        }
                    }
                }
                best
            })
            .collect();
    }

    // Sub-pixel vertex of the SAD parabola along each axis, on the full-resolution frames.
    let (la, lb) = (&pa[0], &pb[0]);
    let refined: Vec<[f32; 2]> = (0..tiles)
        .into_par_iter()
        .map(|i| {
            let at = corner(i);
            let d = found[i];
            let cost = |ox: i64, oy: i64| block_sad(la, lb, at, window, [d[0] + ox, d[1] + oy]);
            let centre = cost(0, 0);
            let vertex = |before: f32, after: f32| {
                let curvature = before - 2.0 * centre + after;
                // A perfect match stays put: the parabola would only drift to the worse side.
                if curvature > 1e-6 && centre > 1e-6 {
                    (0.5 * (before - after) / curvature).clamp(-0.5, 0.5)
                } else {
                    0.0
                }
            };
            [
                d[0] as f32 + vertex(cost(-1, 0), cost(1, 0)),
                d[1] as f32 + vertex(cost(0, -1), cost(0, 1)),
            ]
        })
        .collect();

    // Component-wise median of each tile's 3 × 3 neighbourhood.
    let square: Vec<(i64, i64)> = (-1..=1)
        .flat_map(|dr| (-1..=1).map(move |dc| (dc, dr)))
        .collect();
    flow.v = (0..tiles)
        .into_par_iter()
        .map(|i| {
            let (col, row) = grid(i);
            let (mut xs, mut ys): (Vec<f32>, Vec<f32>) =
                neighbours(col, row, cols, rows, square.iter().copied())
                    .map(|j| (refined[j][0], refined[j][1]))
                    .unzip();
            xs.sort_by(f32::total_cmp);
            ys.sort_by(f32::total_cmp);
            [xs[xs.len() / 2], ys[ys.len() / 2]]
        })
        .collect();
    flow
}

/// The cross-fade `a·(1 − w) + b·w` of two flat RGBA `f32` buffers; buffers of different
/// lengths give the nearer one unchanged.
pub fn mix_rgba_slices(a: &[f32], b: &[f32], w: f32) -> Vec<f32> {
    if a.len() == b.len() {
        a.par_iter()
            .zip(b)
            .map(|(&x, &y)| x + (y - x) * w)
            .collect()
    } else if w < 0.5 {
        a.to_vec()
    } else {
        b.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash_noise;

    fn textured(w: u32, h: u32, dx: i64, dy: i64) -> Image {
        let mut image = Image::new(w as usize, h as usize);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (i64::from(x) - dx, i64::from(y) - dy);
                let n = hash_noise(
                    (fx.rem_euclid(64) / 3) as u32,
                    (fy.rem_euclid(64) / 3) as u32,
                    7,
                );
                image.set(x, y, [n, n, n, 1.0]);
            }
        }
        image
    }

    #[test]
    fn it_finds_a_whole_picture_moving() {
        let (a, b) = (textured(96, 64, 0, 0), textured(96, 64, 5, -3));
        let flow = block_flow(&a, &b, 8, 6);
        let v = flow.at(48.0, 32.0);
        assert!(
            (v[0] - 5.0).abs() < 0.75 && (v[1] + 3.0).abs() < 0.75,
            "{v:?}"
        );
    }
}
