//! Gauge's coverage rasteriser for glyph outlines and vector shapes.
//!
//! A [`Path`] is kept as closed polygons: curves are cut into line segments as they are added,
//! finely enough for the pixel size they are drawn at. [`fill`] then scans each pixel row at
//! [`SUB`] evenly spaced heights. At each height the edges crossing it are sorted by where they
//! cross, the non-zero winding rule picks the covered intervals, and every interval adds its exact
//! horizontal overlap with each pixel, weighted by `1 / SUB`. The result is fractional area
//! (linear coverage), the quantity that blends correctly in linear light.

/// How many heights each pixel row is sampled at.
pub const SUB: usize = 5;

/// An affine map stored as `[a, b, c, d, e, f]`, sending (x, y) to
/// (a x + c y + e, b x + d y + f): the columns of its matrix, then its translation.
pub type Xform = [f32; 6];

/// The map that moves nothing.
pub const IDENTITY: Xform = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// The matrix part of `m` applied to (x, y), without the translation.
#[inline]
fn linear(m: &Xform, x: f32, y: f32) -> (f32, f32) {
    (m[0] * x + m[2] * y, m[1] * x + m[3] * y)
}

/// `m` applied to the point (x, y).
#[inline]
pub fn apply(m: &Xform, x: f32, y: f32) -> (f32, f32) {
    let (lx, ly) = linear(m, x, y);
    (lx + m[4], ly + m[5])
}

/// The map that does `b`, then `a`.
pub fn compose(a: &Xform, b: &Xform) -> Xform {
    let (xx, xy) = linear(a, b[0], b[1]);
    let (yx, yy) = linear(a, b[2], b[3]);
    let (tx, ty) = apply(a, b[4], b[5]);
    [xx, xy, yx, yy, tx, ty]
}

/// The factor by which `m` scales lengths on average: the square root of how it scales areas.
/// Flattening tolerances and stroke widths go by it.
pub fn xform_scale(m: &Xform) -> f32 {
    let area_scale = m[0] * m[3] - m[1] * m[2];
    area_scale.abs().sqrt()
}

/// Weighted sum of control coordinates, the terms added from first to last.
fn blend(weights: &[f32], coords: &[f32]) -> f32 {
    weights
        .iter()
        .zip(coords)
        .map(|(w, c)| w * c)
        .reduce(|sum, term| sum + term)
        .unwrap_or(0.0)
}

/// `a - 2b + c`: how far a curve's middle control bends away from its neighbours.
fn bend(a: f32, b: f32, c: f32) -> f32 {
    a - 2.0 * b + c
}

/// Line segments to cut a curve into for a bend measure `bend_sum` (already scaled by the path's
/// detail), a curve-order factor and an upper limit.
fn pieces(bend_sum: f32, order: f32, most: usize) -> usize {
    ((bend_sum * order).sqrt().ceil() as usize).clamp(1, most)
}

/// A shape as closed polygons ("contours") of points in pixels, y down.
#[derive(Clone, Debug, Default)]
pub struct Path {
    pub contours: Vec<Vec<(f32, f32)>>,
    /// Where the next segment starts.
    cur: (f32, f32),
    /// Whether the last contour still takes segments.
    open: bool,
    /// How finely curves are cut, as a multiple of the usual (more pieces when larger).
    pub detail: f32,
}

impl Path {
    pub fn new() -> Self {
        Path {
            contours: Vec::new(),
            cur: (0.0, 0.0),
            open: false,
            detail: 1.0,
        }
    }

    /// The detail curves are cut at: [`Path::detail`], or 1 where that is not positive.
    fn fineness(&self) -> f32 {
        match self.detail {
            d if d > 0.0 => d,
            _ => 1.0,
        }
    }

    pub fn move_to(&mut self, x: f32, y: f32) {
        self.close();
        self.contours.push(vec![(x, y)]);
        self.cur = (x, y);
        self.open = true;
    }

    pub fn line_to(&mut self, x: f32, y: f32) {
        if !self.open {
            let (px, py) = self.cur;
            self.move_to(px, py);
        }
        let to = (x, y);
        if to != self.cur
            && let Some(contour) = self.contours.last_mut()
        {
            contour.push(to);
        }
        self.cur = to;
    }

    /// Run `n` evenly spaced steps of a curve through `point(t)` (t from 1/n to 1) as lines.
    fn trace(&mut self, n: usize, point: impl Fn(f32) -> (f32, f32)) {
        for step in 1..=n {
            let (x, y) = point(step as f32 / n as f32);
            self.line_to(x, y);
        }
    }

    pub fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        let (x0, y0) = self.cur;
        let curvature = (bend(x0, cx, x).abs() + bend(y0, cy, y).abs()).max(0.01) * self.fineness();
        let (xs, ys) = ([x0, cx, x], [y0, cy, y]);
        self.trace(pieces(curvature, 2.0, 64), |t| {
            let s = 1.0 - t;
            let w = [s * s, 2.0 * s * t, t * t];
            (blend(&w, &xs), blend(&w, &ys))
        });
    }

    pub fn cubic_to(&mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32) {
        let (x0, y0) = self.cur;
        let curvature = (bend(x0, c1x, c2x).abs()
            + bend(y0, c1y, c2y).abs()
            + bend(c1x, c2x, x).abs()
            + bend(c1y, c2y, y).abs())
        .max(0.01)
            * self.fineness();
        let (xs, ys) = ([x0, c1x, c2x, x], [y0, c1y, c2y, y]);
        self.trace(pieces(curvature, 3.0, 96), |t| {
            let s = 1.0 - t;
            let w = [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t];
            (blend(&w, &xs), blend(&w, &ys))
        });
    }

    /// End the current contour. Every contour is filled as a closed polygon whatever its ends;
    /// one with fewer than two points is dropped.
    pub fn close(&mut self) {
        if !self.open {
            return;
        }
        self.open = false;
        let Some(last) = self.contours.last() else {
            return;
        };
        if let Some(&start) = last.first() {
            self.cur = start;
        }
        if last.len() < 2 {
            self.contours.pop();
        }
    }

    /// Add the contours of `other` after this one's.
    pub fn extend(&mut self, other: &Path) {
        self.close();
        self.contours.extend_from_slice(&other.contours);
    }

    pub fn is_empty(&self) -> bool {
        self.contours.is_empty()
    }

    pub fn transform(&mut self, m: &Xform) {
        for p in self.contours.iter_mut().flatten() {
            *p = apply(m, p.0, p.1);
        }
    }

    pub fn transformed(&self, m: &Xform) -> Path {
        let mut out = self.clone();
        out.transform(m);
        out
    }

    /// The box `(x0, y0, x1, y1)` around every point; None for a path with none.
    pub fn bounds(&self) -> Option<(f32, f32, f32, f32)> {
        self.contours
            .iter()
            .flatten()
            .fold(None, |acc, &(x, y)| match acc {
                None => Some((x, y, x, y)),
                Some((l, t, r, b)) => Some((l.min(x), t.min(y), r.max(x), b.max(y))),
            })
    }

    /// The sum of the contours' signed areas; with y down, clockwise on screen counts positive.
    pub fn signed_area(&self) -> f32 {
        self.contours.iter().map(|c| shoelace(c)).sum()
    }

    /// Move every point `d` pixels outward (shrink for negative `d`), along the bisector of the
    /// normals of the two edges that meet there: a synthetic bold. Holes, which wind the other
    /// way, close up as the outline grows.
    pub fn embolden(&mut self, d: f32) {
        if d == 0.0 {
            return;
        }
        let orientation = if self.signed_area() >= 0.0 { 1.0 } else { -1.0 };
        for contour in self.contours.iter_mut().filter(|c| c.len() >= 3) {
            let n = contour.len();
            // edge_normals[i] belongs to the edge from point i to point i + 1.
            let edge_normals: Vec<(f32, f32)> = (0..n)
                .map(|i| outward(contour[i], contour[(i + 1) % n], orientation))
                .collect();
            for (i, point) in contour.iter_mut().enumerate() {
                let before = edge_normals[(i + n - 1) % n];
                let after = edge_normals[i];
                *point = offset_corner(*point, before, after, d);
            }
        }
    }

    /// An axis-aligned rectangle between two corners.
    pub fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Path {
        let mut p = Path::new();
        p.move_to(x0, y0);
        for (x, y) in [(x1, y0), (x1, y1), (x0, y1)] {
            p.line_to(x, y);
        }
        p.close();
        p
    }
}

/// Where corner `p` goes when the edges meeting at it, with unit normals `before` and `after`,
/// move `d` along them. The bisector is lengthened so both edges move by `d`, up to a limit at
/// sharp corners; where the normals cancel the first one is taken.
fn offset_corner(p: (f32, f32), before: (f32, f32), after: (f32, f32), d: f32) -> (f32, f32) {
    let sum = (before.0 + after.0, before.1 + after.1);
    let len = (sum.0 * sum.0 + sum.1 * sum.1).sqrt();
    if len < 1e-6 {
        return (p.0 + before.0 * d, p.1 + before.1 * d);
    }
    let dir = (sum.0 / len, sum.1 / len);
    let cos = (dir.0 * before.0 + dir.1 * before.1).max(0.35);
    (p.0 + dir.0 * d / cos, p.1 + dir.1 * d / cos)
}

/// Signed area of one closed polygon (shoelace formula).
fn shoelace(c: &[(f32, f32)]) -> f32 {
    let twice = (0..c.len()).fold(0.0, |acc, i| {
        let (ax, ay) = c[i];
        let (bx, by) = c[(i + 1) % c.len()];
        acc + (ax * by - bx * ay)
    });
    twice / 2.0
}

/// Unit normal pointing out of an outline of the given orientation, for its edge `a` → `b`;
/// zero for an edge of no length.
fn outward(a: (f32, f32), b: (f32, f32), orientation: f32) -> (f32, f32) {
    let (ex, ey) = (b.0 - a.0, b.1 - a.1);
    let len = (ex * ex + ey * ey).sqrt();
    if len < 1e-9 {
        (0.0, 0.0)
    } else {
        (orientation * ey / len, -orientation * ex / len)
    }
}

/// Coverage from 0 to 1 per pixel, row after row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub a: Vec<f32>,
}

impl Mask {
    pub fn new(w: usize, h: usize) -> Self {
        Mask {
            w,
            h,
            a: vec![0.0; w * h],
        }
    }

    #[cfg(test)]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.a[x + y * self.w]
    }

    /// Add `src` with its top-left pixel at (`ox`, `oy`), keeping each sum at most 1. What falls
    /// outside this mask is dropped.
    pub fn add(&mut self, src: &Mask, ox: i32, oy: i32) {
        // The columns and rows of `src` that land inside this mask.
        let cols = overlap(ox, src.w, self.w);
        let rows = overlap(oy, src.h, self.h);
        if cols.is_empty() {
            return;
        }
        for sy in rows {
            let from = sy * src.w;
            let to = (oy as i64 + sy as i64) as usize * self.w
                + (ox as i64 + cols.start as i64) as usize;
            let dst = &mut self.a[to..to + cols.len()];
            for (d, s) in dst
                .iter_mut()
                .zip(&src.a[from + cols.start..from + cols.end])
            {
                *d = (*d + s).min(1.0);
            }
        }
    }
}

/// The indices `0..len` of a source placed at `offset` that fall within `0..room`.
pub(crate) fn overlap(offset: i32, len: usize, room: usize) -> std::ops::Range<usize> {
    let lo = (-(offset as i64)).max(0) as usize;
    let hi = (room as i64 - offset as i64).clamp(0, len as i64) as usize;
    lo..hi.max(lo)
}

/// The coverage of `path` (non-zero winding) in a new `w` × `h` mask, the path moved by
/// `(dx, dy)` first.
pub fn fill(path: &Path, w: usize, h: usize, dx: f32, dy: f32) -> Mask {
    let mut m = Mask::new(w, h);
    fill_into(path, &mut m, dx, dy);
    m
}

/// A polygon edge that is not horizontal, stored from its upper end down.
struct Edge {
    top: f32,
    bottom: f32,
    /// x where it starts, at `top`.
    x_top: f32,
    /// Change of x per unit of y.
    dxdy: f32,
    /// +1 where the contour runs down along it, -1 where it runs up.
    winding: i32,
}

impl Edge {
    fn x_at(&self, y: f32) -> f32 {
        self.x_top + (y - self.top) * self.dxdy
    }
}

/// The edges of `path`, moved by `(dx, dy)`, that can touch rows `0..h`, by their top.
fn edge_list(path: &Path, dx: f32, dy: f32, h: usize) -> Vec<Edge> {
    let mut edges = Vec::new();
    for contour in path.contours.iter().filter(|c| c.len() >= 2) {
        let next = contour.iter().cycle().skip(1);
        for (&(ax, ay), &(bx, by)) in contour.iter().zip(next) {
            let (ax, ay, bx, by) = (ax + dx, ay + dy, bx + dx, by + dy);
            let finite = [ax, ay, bx, by].iter().all(|v| v.is_finite());
            if ay == by || !finite {
                continue;
            }
            let (winding, (x_top, top), (x_bottom, bottom)) = if ay < by {
                (1, (ax, ay), (bx, by))
            } else {
                (-1, (bx, by), (ax, ay))
            };
            if bottom <= 0.0 || top >= h as f32 {
                continue;
            }
            let dxdy = (x_bottom - x_top) / (bottom - top);
            edges.push(Edge {
                top,
                bottom,
                x_top,
                dxdy,
                winding,
            });
        }
    }
    edges.sort_by(|a, b| a.top.total_cmp(&b.top));
    edges
}

/// One pixel row's coverage while its sub-scanlines are added up.
struct RowAccumulator {
    cells: Vec<f32>,
    /// The pixels touched since the last flush, if any.
    dirty: Option<(usize, usize)>,
}

impl RowAccumulator {
    /// Add `weight` over `[x0, x1)`, the end pixels by the fraction of them covered.
    fn interval(&mut self, x0: f32, x1: f32, weight: f32) {
        let w = self.cells.len();
        let (x0, x1) = (x0.clamp(0.0, w as f32), x1.clamp(0.0, w as f32));
        if x1 <= x0 {
            return;
        }
        let (first, last) = (x0.floor() as usize, x1.floor() as usize);
        if first == last {
            self.cells[first] += (x1 - x0) * weight;
        } else {
            self.cells[first] += (first as f32 + 1.0 - x0) * weight;
            for c in &mut self.cells[first + 1..last] {
                *c += weight;
            }
            if let Some(c) = self.cells.get_mut(last) {
                *c += (x1 - last as f32) * weight;
            }
        }
        let last = last.min(w - 1);
        self.dirty = Some(match self.dirty {
            None => (first, last),
            Some((lo, hi)) => (lo.min(first), hi.max(last)),
        });
    }

    /// Add the row into `out` (each pixel kept at most 1) and clear it for the next.
    fn flush(&mut self, out: &mut [f32]) {
        let Some((lo, hi)) = self.dirty.take() else {
            return;
        };
        for (o, c) in out[lo..=hi].iter_mut().zip(&mut self.cells[lo..=hi]) {
            *o = (*o + *c).min(1.0);
            *c = 0.0;
        }
    }
}

/// Add the coverage of `path` (non-zero winding), moved by `(dx, dy)`, into `m`, keeping each
/// pixel at most 1: where the path and what `m` holds do not overlap, their union.
pub fn fill_into(path: &Path, m: &mut Mask, dx: f32, dy: f32) {
    let (w, h) = (m.w, m.h);
    if w == 0 || h == 0 {
        return;
    }
    let edges = edge_list(path, dx, dy, h);
    let Some(first) = edges.first() else {
        return;
    };
    let lowest = edges.iter().fold(f32::MIN, |b, e| b.max(e.bottom));
    let rows = first.top.floor().max(0.0) as usize..(lowest.ceil().max(0.0) as usize).min(h);
    let weight = 1.0 / SUB as f32;
    let mut row = RowAccumulator {
        cells: vec![0.0; w],
        dirty: None,
    };
    // Edges are taken in as the scan reaches their tops and let go below their bottoms.
    let mut waiting = edges.iter().peekable();
    let mut live: Vec<&Edge> = Vec::new();
    let mut hits: Vec<(f32, i32)> = Vec::new();
    for y in rows {
        for k in 0..SUB {
            let sy = y as f32 + (k as f32 + 0.5) / SUB as f32;
            while let Some(e) = waiting.next_if(|e| e.top <= sy) {
                live.push(e);
            }
            live.retain(|e| e.bottom > sy);
            hits.clear();
            hits.extend(
                live.iter()
                    .filter(|e| e.top <= sy)
                    .map(|e| (e.x_at(sy), e.winding)),
            );
            if hits.len() < 2 {
                continue;
            }
            hits.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut winding = 0;
            let mut entered = 0.0f32;
            for &(x, dir) in &hits {
                let was_inside = winding != 0;
                winding += dir;
                match (was_inside, winding != 0) {
                    (false, true) => entered = x,
                    (true, false) => row.interval(entered, x, weight),
                    _ => {}
                }
            }
        }
        row.flush(&mut m.a[y * w..(y + 1) * w]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hole_with_opposite_winding() {
        // A 10 px square with a 4 px square hole wound the other way.
        let mut shape = Path::rect(0.0, 0.0, 10.0, 10.0);
        shape.move_to(3.0, 3.0);
        for (x, y) in [(3.0, 7.0), (7.0, 7.0), (7.0, 3.0)] {
            shape.line_to(x, y);
        }
        shape.close();
        let filled = fill(&shape, 10, 10, 0.0, 0.0);
        assert_eq!(filled.get(5, 5), 0.0, "the hole stays empty");
        assert!((filled.get(1, 5) - 1.0).abs() < 1e-5, "the ring is solid");
    }
}
