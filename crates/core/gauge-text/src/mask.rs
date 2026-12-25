//! What text and shapes look like past their fill: strokes placed outside, across or inside the
//! edge, measured with an exact Euclidean distance transform of the coverage.

use crate::raster::Mask;

/// Which side of the edge a stroke is drawn on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StrokeKind {
    /// Around the shape, leaving its fill as it is.
    #[default]
    Outer,
    /// Straddling the edge, half in and half out.
    Center,
    /// Within the shape only.
    Inner,
}

/// Stands for "no seed in reach": far beyond any squared distance a mask can hold.
const FAR: f32 = 1e20;

/// Scratch space for the squared distance transform of one row or column, reused between lines.
///
/// Along a line, the squared distance to the nearest seed at `q` is `min_p (q - p)^2 + cost[p]`:
/// the lower envelope of one upward parabola per sample. `hull` holds the parabolas that make up
/// that envelope, left to right, each with the abscissa where it starts to be the lowest.
#[derive(Default)]
struct Envelope {
    hull: Vec<(usize, f32)>,
}

impl Envelope {
    /// The squared distance transform of `cost` (0 at seeds, [`FAR`] elsewhere, or the squared
    /// distances of an earlier pass) into `out`.
    fn transform(&mut self, cost: &[f32], out: &mut [f32]) {
        if cost.is_empty() {
            return;
        }
        let height = |p: usize| cost[p] + (p * p) as f32;
        self.hull.clear();
        self.hull.push((0, -FAR));
        for (q, &cq) in cost.iter().enumerate().skip(1) {
            let hq = cq + (q * q) as f32;
            // Drop the parabolas that q's parabola hides entirely, from the right.
            while let Some(&(p, starts)) = self.hull.last() {
                let meet = (hq - height(p)) / (2.0 * (q as f32 - p as f32));
                if meet <= starts {
                    if self.hull.len() > 1 {
                        self.hull.pop();
                        continue;
                    }
                    // Lower than everything so far: it is the whole envelope.
                    self.hull[0] = (q, -FAR);
                } else {
                    self.hull.push((q, meet));
                }
                break;
            }
        }
        let mut seg = 0;
        for (q, slot) in out.iter_mut().enumerate().take(cost.len()) {
            let at = q as f32;
            while self
                .hull
                .get(seg + 1)
                .is_some_and(|&(_, starts)| starts < at)
            {
                seg += 1;
            }
            let p = self.hull[seg].0;
            let off = at - p as f32;
            *slot = (off * off + cost[p]).min(FAR);
        }
    }
}

/// Distance in pixels (centre to centre) from each pixel of a `w` × `h` grid to the nearest pixel
/// for which `is_seed` holds; [`FAR`]-sized where there is none.
fn distance_field(w: usize, h: usize, is_seed: impl Fn(usize) -> bool) -> Vec<f32> {
    let mut grid: Vec<f32> = (0..w * h)
        .map(|i| if is_seed(i) { 0.0 } else { FAR })
        .collect();
    let mut env = Envelope::default();
    let mut line = vec![0.0f32; w.max(h)];
    let mut done = vec![0.0f32; w.max(h)];
    // Columns first, then rows over the column results.
    for x in 0..w {
        for (y, v) in line[..h].iter_mut().enumerate() {
            *v = grid[x + y * w];
        }
        env.transform(&line[..h], &mut done[..h]);
        for (y, v) in done[..h].iter().enumerate() {
            grid[x + y * w] = *v;
        }
    }
    for row in grid.chunks_exact_mut(w.max(1)).take(h) {
        line[..w].copy_from_slice(row);
        env.transform(&line[..w], &mut done[..w]);
        for (cell, sq) in row.iter_mut().zip(&done[..w]) {
            *cell = sq.sqrt();
        }
    }
    grid
}

/// Signed distance from each pixel to the edge of the shape in `m`, approximately: below zero
/// inside, above zero outside. Partly covered pixels take their distance from their coverage.
pub fn signed_distance(m: &Mask) -> Vec<f32> {
    let n = m.w * m.h;
    let ink = |i: usize| m.a[i] >= 0.5;
    let to_ink = distance_field(m.w, m.h, ink);
    // Not `!ink`: a NaN coverage is neither ink nor paper.
    let to_paper = distance_field(m.w, m.h, |i| m.a[i] < 0.5);
    m.a[..n]
        .iter()
        .enumerate()
        .map(|(i, &cover)| {
            let partial = cover > 0.0 && cover < 1.0;
            match (partial, cover >= 0.5) {
                (true, _) => 0.5 - cover,
                (false, true) => -(to_paper[i] - 0.5).max(0.0),
                (false, false) => (to_ink[i] - 0.5).max(0.0),
            }
        })
        .collect()
}

/// The coverage of a stroke `width` pixels wide on the shape in `m`, on the side `kind` says.
pub fn stroke(m: &Mask, width: f32, kind: StrokeKind) -> Mask {
    let ramp = |edge: f32| edge.clamp(0.0, 1.0);
    let a = signed_distance(m)
        .into_iter()
        .zip(m.a.iter().copied())
        .map(|(d, cover)| match kind {
            StrokeKind::Outer => ramp(width + 0.5 - d).max(cover),
            StrokeKind::Center => ramp(width / 2.0 + 0.5 - d.abs()).min(1.0),
            StrokeKind::Inner => ramp(width + 0.5 + d).min(cover).min(1.0),
        })
        .collect();
    Mask { w: m.w, h: m.h, a }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_transform_is_euclidean() {
        let centre = 4 * 9 + 4;
        let field = distance_field(9, 9, |i| i == centre);
        assert_eq!(field[centre], 0.0);
        let three_right = centre + 3;
        assert!((field[three_right] - 3.0).abs() < 1e-5);
        let corner = field[0];
        assert!((corner - 32.0f32.sqrt()).abs() < 1e-4);
        let unseeded = distance_field(3, 3, |_| false);
        assert!(unseeded.into_iter().all(|v| v > 1e5));
    }
}
