//! Float images with any number of interleaved channels, as the feature tracker works on them:
//! clamped reads, bilinear reads, halving and central-difference derivatives.
//!
//! Positions are continuous with the same convention as the rest of this crate: the sample stored
//! at column `i` stands for the span `[i, i + 1)`, so its centre sits at `i + 0.5`. Halving keeps
//! that, which makes a position on the half-size plane simply the full-size position over two.

/// A `w` × `h` grid of `ch` floats per cell, stored row after row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plane {
    pub w: usize,
    pub h: usize,
    pub ch: usize,
    pub data: Vec<f32>,
}

/// `i` pulled into `0..n` (the last valid cell for anything past the far edge).
#[inline]
fn edge_clamp(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

#[inline]
fn lerp(from: f32, to: f32, t: f32) -> f32 {
    from + (to - from) * t
}

/// The cell to the left of (or above) a continuous coordinate and the fraction of the way to the
/// next one, measured between cell centres.
#[inline]
fn straddle(coord: f64) -> (isize, f32) {
    let from_centre = coord - 0.5;
    let base = from_centre.floor();
    (base as isize, (from_centre - base) as f32)
}

impl Plane {
    /// An all-zero plane.
    pub fn new(w: usize, h: usize, ch: usize) -> Plane {
        let data = vec![0.0; w * h * ch];
        Plane { w, h, ch, data }
    }

    /// Offset into `data` of the first channel of cell `(col, row)`.
    #[inline]
    fn offset(&self, col: usize, row: usize) -> usize {
        self.ch * (col + row * self.w)
    }

    /// Channel `c` of the cell at `(x, y)`; positions off the plane read the nearest border cell.
    #[inline]
    pub fn at(&self, x: isize, y: isize, c: usize) -> f32 {
        let col = edge_clamp(x, self.w);
        let row = edge_clamp(y, self.h);
        self.data[self.offset(col, row) + c]
    }

    /// All channels bilinearly interpolated at the continuous position `(x, y)`, written to
    /// `out[..ch]`; the border cells extend outward without end.
    #[inline]
    pub fn sample(&self, x: f64, y: f64, out: &mut [f32]) {
        let (left, tx) = straddle(x);
        let (up, ty) = straddle(y);
        let cols = [edge_clamp(left, self.w), edge_clamp(left + 1, self.w)];
        let rows = [edge_clamp(up, self.h), edge_clamp(up + 1, self.h)];
        let upper = [self.offset(cols[0], rows[0]), self.offset(cols[1], rows[0])];
        let lower = [self.offset(cols[0], rows[1]), self.offset(cols[1], rows[1])];
        for (c, slot) in out[..self.ch].iter_mut().enumerate() {
            let above = lerp(self.data[upper[0] + c], self.data[upper[1] + c], tx);
            let below = lerp(self.data[lower[0] + c], self.data[lower[1] + c], tx);
            *slot = lerp(above, below, ty);
        }
    }

    /// The plane at half size, each cell the mean of the 2 × 2 cells it replaces; an odd last
    /// column or row averages with a copy of itself.
    pub fn downsample(&self) -> Plane {
        let mut half = Plane::new(
            self.w.div_ceil(2).max(1),
            self.h.div_ceil(2).max(1),
            self.ch,
        );
        for row in 0..half.h {
            let (r0, r1) = (2 * row as isize, 2 * row as isize + 1);
            for col in 0..half.w {
                let (c0, c1) = (2 * col as isize, 2 * col as isize + 1);
                let base = half.offset(col, row);
                for c in 0..self.ch {
                    let quad = [
                        self.at(c0, r0, c),
                        self.at(c1, r0, c),
                        self.at(c0, r1, c),
                        self.at(c1, r1, c),
                    ];
                    half.data[base + c] = (quad[0] + quad[1] + quad[2] + quad[3]) * 0.25;
                }
            }
        }
        half
    }

    /// Horizontal and vertical derivatives, each half the difference of the two neighbours
    /// (border cells repeated).
    pub fn gradients(&self) -> (Plane, Plane) {
        let mut along_x = Plane::new(self.w, self.h, self.ch);
        let mut along_y = along_x.clone();
        let mut slot = 0;
        for row in 0..self.h as isize {
            for col in 0..self.w as isize {
                for c in 0..self.ch {
                    let dx = self.at(col + 1, row, c) - self.at(col - 1, row, c);
                    let dy = self.at(col, row + 1, c) - self.at(col, row - 1, c);
                    along_x.data[slot] = 0.5 * dx;
                    along_y.data[slot] = 0.5 * dy;
                    slot += 1;
                }
            }
        }
        (along_x, along_y)
    }
}
