//! Motion-compensated in-between frames for retimed clips: the frame at time `t` between two
//! source frames is drawn from the motion that carries one into the other, so a moving object
//! shows once at its interpolated place rather than twice, faded, as Frame Blending shows it.
//!
//! Three stages, each a standard technique:
//!
//! 1. **Dense optical flow, both ways.** Lucas–Kanade (1981) applied at every pixel: the
//!    structure tensor and the residual-weighted gradients are box-summed over the
//!    (2·[`WIN`]+1)² window around the pixel and a Gauss–Newton step solves the 2 × 2 system,
//!    re-warping the second image bilinearly each step. A Tikhonov term (a noise floor added to
//!    the tensor's diagonal) keeps weakly textured pixels near their coarser estimate. It runs
//!    coarse to fine on a 5-tap binomial pyramid of luma, at most [`WORK_W`] pixels wide.
//!    After every level, pixels whose window is matched at least as well by no motion at all are
//!    reset to zero (a change of brightness on still content is not motion), and a 3 × 3 median
//!    removes isolated outliers.
//! 2. **The flow at time `t`.** Forward warping as in Baker et al., "A Database and Evaluation
//!    Methodology for Optical Flow" (IJCV 2011): each pixel of the first frame is pushed to
//!    `p + t·u` and each of the second to `p + (1−t)·u'`; a cell reached more than once keeps the
//!    vector that is most photo-consistent and agrees best with the opposite flow, and cells
//!    nothing reaches take the mean of their reached neighbours.
//! 3. **Fetch and mix.** Each output pixel reads the first frame at `x − t·u` and the second at
//!    `x + (1−t)·u`, weighted `1−t` and `t` and further by how well the flow found there agrees
//!    with `u` (a point that goes somewhere else is not visible at `t`). Revealed background thus
//!    comes from the frame where it shows. The result is eased back to the plain cross-fade where
//!    neither fetch is trusted, or where the pixel barely changes between the frames.
//!
//! The output depends only on the inputs: all parallel work is independent per pixel.

use rayon::prelude::*;

use crate::Image;

/// Frames wider than this are averaged down to it (by a whole factor) before flow is estimated.
pub const WORK_W: usize = 640;
/// Radius of the square window the per-pixel Lucas–Kanade sums run over.
pub const WIN: usize = 4;

/// The pyramid stops before a level would have a side under this.
const SMALLEST_LEVEL: usize = 12;
const MOST_LEVELS: usize = 7;
/// Gauss–Newton steps on each pyramid level.
const STEPS: usize = 6;
/// Cells in the Lucas–Kanade window.
const WINDOW_CELLS: f32 = ((2 * WIN + 1) * (2 * WIN + 1)) as f32;
/// Gradient noise (square-root luma per pixel): texture under this is not believed to show
/// motion. Over the whole window it becomes the regularising term [`TIKHONOV`].
const NOISE: f32 = 0.01;
const TIKHONOV: f32 = WINDOW_CELLS * NOISE * NOISE;
/// Largest change of a vector in one step (pixels of the level).
const STEP_LIMIT: f32 = 2.0;
/// How much a pixel of forward–backward disagreement costs against luma mismatch when two
/// pushed pixels compete for one cell.
const CONSISTENCY_COST: f32 = 0.05;
/// Disagreement (working pixels) between two vectors that halves a fetch's weight.
const HALF_TRUST_PX: f32 = 1.0;
/// A pixel whose luma changes by less than this between the frames (square-root luma) is taken
/// as unchanged; motion compensation then fades in over the next step of the same size.
const UNCHANGED: f32 = 0.004;
/// Neighbour-averaging rounds for cells no pixel was pushed to (any left over keep no motion).
const FILL_ROUNDS: usize = 64;

/// Binomial weights (1 4 6 4 1) / 16.
const BINOMIAL: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];

/// The binomial-weighted sum of `read` at offsets −2..=2.
#[inline]
fn smooth(read: impl Fn(i64) -> f32) -> f32 {
    BINOMIAL
        .iter()
        .zip(-2i64..=2)
        .map(|(weight, d)| weight * read(d))
        .sum()
}

/// Bilinear interpolation of a grid with samples at integer positions, read through `cell`
/// (which clamps); a non-finite coordinate is read as 0.
#[inline]
fn bilinear<const N: usize>(x: f32, y: f32, cell: impl Fn(i64, i64) -> [f32; N]) -> [f32; N] {
    let x = if x.is_finite() { x } else { 0.0 };
    let y = if y.is_finite() { y } else { 0.0 };
    let (left, top) = (x.floor(), y.floor());
    let (tx, ty) = (x - left, y - top);
    let (i, j) = (left as i64, top as i64);
    let (p00, p10, p01, p11) = (
        cell(i, j),
        cell(i + 1, j),
        cell(i, j + 1),
        cell(i + 1, j + 1),
    );
    std::array::from_fn(|k| {
        let upper = p00[k] + (p10[k] - p00[k]) * tx;
        let lower = p01[k] + (p11[k] - p01[k]) * tx;
        upper + (lower - upper) * ty
    })
}

/// Index of `(x, y)` clamped into a `w` × `h` grid; `None` for an empty grid.
#[inline]
fn clamped_index(x: i64, y: i64, w: usize, h: usize) -> Option<usize> {
    if w == 0 || h == 0 {
        return None;
    }
    let col = x.clamp(0, w as i64 - 1) as usize;
    let row = y.clamp(0, h as i64 - 1) as usize;
    Some(row * w + col)
}

/// One channel of luma on a grid whose samples sit at integer positions.
#[derive(Clone)]
struct LumaGrid {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl LumaGrid {
    /// The sample at `(x, y)`, the nearest edge sample outside; 0 for an empty grid.
    #[inline]
    fn cell(&self, x: i64, y: i64) -> f32 {
        clamped_index(x, y, self.w, self.h)
            .and_then(|i| self.v.get(i).copied())
            .unwrap_or(0.0)
    }

    #[inline]
    fn sample(&self, x: f32, y: f32) -> f32 {
        bilinear(x, y, |i, j| [self.cell(i, j)])[0]
    }

    /// The next pyramid level: binomial smoothing along both axes, keeping every other sample.
    /// Only the even columns are smoothed across, as they are all the decimation reads.
    fn reduce(&self) -> LumaGrid {
        let (w, h) = (self.w, self.h);
        let (half_w, half_h) = (w.div_ceil(2).max(1), h.div_ceil(2).max(1));
        let mut across = vec![0.0f32; half_w * h];
        across
            .par_chunks_mut(half_w)
            .enumerate()
            .for_each(|(y, line)| {
                for (x, slot) in line.iter_mut().enumerate() {
                    let (cx, cy) = (2 * x as i64, y as i64);
                    *slot = smooth(|d| self.cell(cx + d, cy));
                }
            });
        let mut v = vec![0.0f32; half_w * half_h];
        v.par_chunks_mut(half_w).enumerate().for_each(|(y, line)| {
            for (x, slot) in line.iter_mut().enumerate() {
                let cy = 2 * y as i64;
                *slot = smooth(|d| {
                    let row = (cy + d).clamp(0, h as i64 - 1) as usize;
                    across[row * half_w + x]
                });
            }
        });
        LumaGrid {
            w: half_w,
            h: half_h,
            v,
        }
    }
}

/// Luma of linear light, square-rooted so dark areas still have usable gradients, with highlights
/// capped at 16.
#[inline]
fn tone(r: f32, g: f32, b: f32) -> f32 {
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if y.is_finite() {
        y.clamp(0.0, 16.0).sqrt()
    } else {
        0.0
    }
}

/// [`tone`] of `img`, each sample the mean over a `factor` × `factor` block of pixels (blocks at
/// the right and bottom may be cut short).
fn reduced_luma(img: &Image, factor: usize) -> LumaGrid {
    let factor = factor.max(1);
    let w = img.w.div_ceil(factor).max(1);
    let h = img.h.div_ceil(factor).max(1);
    let mut v = vec![0.0f32; w * h];
    v.par_chunks_mut(w).enumerate().for_each(|(by, line)| {
        let rows = by * factor..((by + 1) * factor).min(img.h);
        for (bx, slot) in line.iter_mut().enumerate() {
            let cols = bx * factor..((bx + 1) * factor).min(img.w);
            let mut total = 0.0f32;
            let mut count = 0u32;
            for y in rows.clone() {
                for x in cols.clone() {
                    let at = (y * img.w + x) * 4;
                    if let Some(&[r, g, b, _]) = img.px.get(at..at + 4) {
                        total += tone(r, g, b);
                        count += 1;
                    }
                }
            }
            *slot = if count == 0 {
                0.0
            } else {
                total / count as f32
            };
        }
    });
    LumaGrid { w, h, v }
}

/// `base` and its reductions, finest first.
fn luma_pyramid(base: LumaGrid) -> Vec<LumaGrid> {
    let mut levels = vec![base];
    while levels.len() < MOST_LEVELS {
        let Some(top) = levels.last() else { break };
        if top.w.min(top.h) < 2 * SMALLEST_LEVEL {
            break;
        }
        let next = top.reduce();
        levels.push(next);
    }
    levels
}

/// For every cell of a `w` × `h` grid, the sum of `cells` over the `(2r + 1)²` window around it,
/// cut off at the grid's edges. Rows are summed first, each window the difference of two `f64`
/// prefix sums (which keeps large sums exact enough to subtract), then columns the same way.
fn window_sums<const N: usize>(w: usize, h: usize, cells: &[[f32; N]], r: usize) -> Vec<[f32; N]> {
    if w == 0 || h == 0 || cells.len() != w * h {
        return vec![[0.0; N]; cells.len()];
    }
    let span = |i: usize, n: usize| (i.saturating_sub(r), (i + r + 1).min(n));
    let mut across = vec![[0.0f64; N]; w * h];
    across
        .par_chunks_mut(w)
        .zip(cells.par_chunks(w))
        .for_each(|(out, line)| {
            let mut prefix = Vec::with_capacity(w + 1);
            prefix.push([0.0f64; N]);
            for (i, c) in line.iter().enumerate() {
                let before = prefix[i];
                prefix.push(std::array::from_fn(|k| before[k] + c[k] as f64));
            }
            for (x, slot) in out.iter_mut().enumerate() {
                let (lo, hi) = span(x, w);
                *slot = std::array::from_fn(|k| prefix[hi][k] - prefix[lo][k]);
            }
        });
    // Running column totals, one table row per grid row (row 0 is all zeros).
    let mut table = vec![[0.0f64; N]; w * (h + 1)];
    for (y, sums) in across.chunks(w).enumerate() {
        let (done, rest) = table.split_at_mut((y + 1) * w);
        for ((next, prev), s) in rest.iter_mut().zip(&done[y * w..]).zip(sums) {
            *next = std::array::from_fn(|k| prev[k] + s[k]);
        }
    }
    let mut out = vec![[0.0f32; N]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, line)| {
        let (lo, hi) = span(y, h);
        let (upper, lower) = (&table[lo * w..], &table[hi * w..]);
        for (x, slot) in line.iter_mut().enumerate() {
            *slot = std::array::from_fn(|k| (lower[x][k] - upper[x][k]) as f32);
        }
    });
    out
}

/// A dense motion field on the working grid, sampled at integer positions.
#[derive(Clone, Debug, PartialEq)]
struct Motion {
    w: usize,
    h: usize,
    uv: Vec<[f32; 2]>,
}

impl Motion {
    fn still(w: usize, h: usize) -> Self {
        Motion {
            w,
            h,
            uv: vec![[0.0; 2]; w.saturating_mul(h)],
        }
    }

    /// The vector at `(x, y)`, the nearest edge vector outside; zero for an empty field.
    #[inline]
    fn cell(&self, x: i64, y: i64) -> [f32; 2] {
        clamped_index(x, y, self.w, self.h)
            .and_then(|i| self.uv.get(i).copied())
            .unwrap_or([0.0; 2])
    }

    #[inline]
    fn sample(&self, x: f32, y: f32) -> [f32; 2] {
        bilinear(x, y, |i, j| self.cell(i, j))
    }
}

/// The regularised Gauss–Newton update for one pixel from its window's structure tensor
/// `[xx, xy, yy]` and residual-weighted gradient sums; `None` where the system is singular or
/// the step not finite.
#[inline]
fn lk_step(tensor: [f32; 3], residual: [f32; 2]) -> Option<[f32; 2]> {
    let [xx, xy, yy] = tensor;
    let (xx, yy) = (xx + TIKHONOV, yy + TIKHONOV);
    let det = xx * yy - xy * xy;
    if det <= 1e-12 || det.is_nan() {
        return None;
    }
    let sx = -(yy * residual[0] - xy * residual[1]) / det;
    let sy = -(xx * residual[1] - xy * residual[0]) / det;
    (sx.is_finite() && sy.is_finite()).then(|| {
        [
            sx.clamp(-STEP_LIMIT, STEP_LIMIT),
            sy.clamp(-STEP_LIMIT, STEP_LIMIT),
        ]
    })
}

/// Improve `motion` on one level, so that `a(p) ≈ b(p + motion(p))`.
fn lucas_kanade(a: &LumaGrid, b: &LumaGrid, motion: &mut Motion) {
    let (w, h) = (a.w, a.h);
    let n = w * h;
    if n == 0 || a.v.len() != n || motion.uv.len() != n || (motion.w, motion.h) != (w, h) {
        return;
    }
    let gradient: Vec<[f32; 2]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let dx = a.cell(x + 1, y) - a.cell(x - 1, y);
            let dy = a.cell(x, y + 1) - a.cell(x, y - 1);
            [dx * 0.5, dy * 0.5]
        })
        .collect();
    let outer: Vec<[f32; 3]> = gradient
        .iter()
        .map(|&[gx, gy]| [gx * gx, gx * gy, gy * gy])
        .collect();
    let tensor = window_sums(w, h, &outer, WIN);
    for _ in 0..STEPS {
        let weighted: Vec<[f32; 2]> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                let [u, v] = motion.uv[i];
                let residual = b.sample(x + u, y + v) - a.v[i];
                [gradient[i][0] * residual, gradient[i][1] * residual]
            })
            .collect();
        let residual = window_sums(w, h, &weighted, WIN);
        motion
            .uv
            .par_iter_mut()
            .zip(tensor.par_iter().zip(residual.par_iter()))
            .for_each(|(vector, (&t, &r))| {
                if let Some([sx, sy]) = lk_step(t, r) {
                    vector[0] += sx;
                    vector[1] += sy;
                }
            });
    }
}

/// Zero the vectors whose window `b` matches as well (within the noise allowance) without any
/// motion: flicker, lighting changes or noise on still content would otherwise read as motion
/// and pull still detail around.
fn keep_still_still(a: &LumaGrid, b: &LumaGrid, motion: &mut Motion) {
    let (w, h) = (a.w, a.h);
    let n = w * h;
    if n == 0 || a.v.len() != n || b.v.len() != n || motion.uv.len() != n {
        return;
    }
    let squared: Vec<[f32; 2]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let [u, v] = motion.uv[i];
            let moving = b.sample(x + u, y + v) - a.v[i];
            let staying = b.v[i] - a.v[i];
            [moving * moving, staying * staying]
        })
        .collect();
    let totals = window_sums(w, h, &squared, WIN);
    let allowance = TIKHONOV * 0.25;
    motion
        .uv
        .par_iter_mut()
        .zip(totals.par_iter())
        .for_each(|(vector, &[moving, staying])| {
            if staying <= moving + allowance {
                *vector = [0.0; 2];
            }
        });
}

/// Each component replaced by its median over the 3 × 3 cells around (edges repeated).
fn median_filtered(motion: &Motion) -> Motion {
    let w = motion.w;
    let uv = (0..w * motion.h)
        .into_par_iter()
        .map(|i| {
            let (cx, cy) = ((i % w) as i64, (i / w) as i64);
            let mut us = [0.0f32; 9];
            let mut vs = [0.0f32; 9];
            for (k, (dx, dy)) in (-1..=1)
                .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
                .enumerate()
            {
                [us[k], vs[k]] = motion.cell(cx + dx, cy + dy);
            }
            us.sort_by(f32::total_cmp);
            vs.sort_by(f32::total_cmp);
            [us[4], vs[4]]
        })
        .collect();
    Motion { w, h: motion.h, uv }
}

/// `motion` resampled onto the next finer `w` × `h` level, its vectors scaled to match.
fn refined_grid(motion: &Motion, w: usize, h: usize) -> Motion {
    let uv = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let [u, v] = motion.sample((i % w) as f32 * 0.5, (i / w) as f32 * 0.5);
            [u * 2.0, v * 2.0]
        })
        .collect();
    Motion { w, h, uv }
}

/// Flow from the finest level of `pa` to that of `pb`, estimated coarse to fine.
fn optical_flow(pa: &[LumaGrid], pb: &[LumaGrid]) -> Option<Motion> {
    let mut estimate: Option<Motion> = None;
    for level in (0..pa.len().min(pb.len())).rev() {
        let (a, b) = (pa.get(level)?, pb.get(level)?);
        if (a.w, a.h) != (b.w, b.h) {
            return None;
        }
        let mut motion = match &estimate {
            Some(coarser) => refined_grid(coarser, a.w, a.h),
            None => Motion::still(a.w, a.h),
        };
        lucas_kanade(a, b, &mut motion);
        keep_still_still(a, b, &mut motion);
        estimate = Some(median_filtered(&motion));
    }
    estimate
}

/// One frame pushed along its flow towards the in-between time.
struct Push<'a> {
    from: &'a LumaGrid,
    onto: &'a LumaGrid,
    ahead: &'a Motion,
    back: &'a Motion,
    /// How far along its own flow the frame is pushed.
    time: f32,
    /// Turns the pushed vector into the first-to-second direction.
    sign: f32,
}

/// For each working cell, the first-to-second motion of whatever is visible there at time `t`,
/// found by forward warping both flows (see the module docs).
fn motion_at(a: &LumaGrid, b: &LumaGrid, f01: &Motion, f10: &Motion, t: f32) -> Motion {
    let (w, h) = (a.w, a.h);
    let n = w * h;
    let lengths = [a.v.len(), b.v.len(), f01.uv.len(), f10.uv.len()];
    if n == 0 || lengths.iter().any(|&len| len != n) {
        return Motion::still(w, h);
    }
    let pushes = [
        Push {
            from: a,
            onto: b,
            ahead: f01,
            back: f10,
            time: t,
            sign: 1.0,
        },
        Push {
            from: b,
            onto: a,
            ahead: f10,
            back: f01,
            time: 1.0 - t,
            sign: -1.0,
        },
    ];
    let mut cost = vec![f32::INFINITY; n];
    let mut uv = vec![[0.0f32; 2]; n];
    for push in &pushes {
        for i in 0..n {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let [u, v] = push.ahead.uv[i];
            let (lx, ly) = (x + u, y + v);
            let photometric = (push.from.v[i] - push.onto.sample(lx, ly)).abs();
            let returned = push.back.sample(lx, ly);
            let round_trip = ((u + returned[0]).powi(2) + (v + returned[1]).powi(2))
                .sqrt()
                .min(100.0);
            let mine = photometric + CONSISTENCY_COST * round_trip;
            if !mine.is_finite() {
                continue;
            }
            let (px, py) = (x + push.time * u, y + push.time * v);
            let lands = px > -1.0 && py > -1.0 && px < w as f32 && py < h as f32;
            if !lands {
                continue;
            }
            let (x0, y0) = (px.floor() as i64, py.floor() as i64);
            for (cx, cy) in [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)] {
                let (Ok(cx), Ok(cy)) = (usize::try_from(cx), usize::try_from(cy)) else {
                    continue;
                };
                if cx >= w || cy >= h {
                    continue;
                }
                let j = cy * w + cx;
                if mine < cost[j] {
                    cost[j] = mine;
                    uv[j] = [push.sign * u, push.sign * v];
                }
            }
        }
    }
    let reached = cost.iter().map(|c| c.is_finite()).collect();
    fill_gaps(w, h, &mut uv, reached);
    Motion { w, h, uv }
}

/// Give cells not `reached` the mean of their reached 8-neighbours, round after round (each
/// round reading the previous one), until nothing changes or [`FILL_ROUNDS`] is spent.
fn fill_gaps(w: usize, h: usize, uv: &mut [[f32; 2]], mut reached: Vec<bool>) {
    let ring: Vec<(i64, i64)> = (-1..=1)
        .flat_map(|dy| (-1..=1).map(move |dx| (dx, dy)))
        .filter(|&d| d != (0, 0))
        .collect();
    for _ in 0..FILL_ROUNDS {
        let before = uv.to_vec();
        let reached_before = reached.clone();
        let mut grew = false;
        for (i, gap) in reached_before.iter().enumerate() {
            if *gap {
                continue;
            }
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let mut sum = [0.0f32; 2];
            let mut count = 0u32;
            for &(dx, dy) in &ring {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if reached_before[j] {
                    sum = [sum[0] + before[j][0], sum[1] + before[j][1]];
                    count += 1;
                }
            }
            if count > 0 {
                uv[i] = [sum[0] / count as f32, sum[1] / count as f32];
                reached[i] = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
}

/// Weight of a fetch whose own vector differs from the wanted one by `miss` working pixels.
#[inline]
fn trust(miss: f32) -> f32 {
    let q = miss / HALF_TRUST_PX;
    1.0 / (1.0 + q * q)
}

/// The frame between `a` (time 0) and `b` (time 1) at `t` (0..1), motion compensated. Frames of
/// different sizes (or empty ones) fall back to the plain cross-fade.
pub fn interpolate(a: &Image, b: &Image, t: f32) -> Image {
    let t = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let floats = a.w.saturating_mul(a.h).saturating_mul(4);
    let usable = (a.w, a.h) == (b.w, b.h)
        && a.w > 0
        && a.h > 0
        && a.px.len() == floats
        && b.px.len() == floats;
    if !usable {
        return a.clone().lerp(b, t);
    }
    if t <= 0.0 {
        return a.clone();
    }
    if t >= 1.0 {
        return b.clone();
    }
    let factor = a.w.div_ceil(WORK_W).max(1);
    let pa = luma_pyramid(reduced_luma(a, factor));
    let pb = luma_pyramid(reduced_luma(b, factor));
    let forward = optical_flow(&pa, &pb);
    let backward = optical_flow(&pb, &pa);
    let (Some(la), Some(lb), Some(f01), Some(f10)) = (pa.first(), pb.first(), forward, backward)
    else {
        return a.clone().lerp(b, t);
    };
    let at_t = motion_at(la, lb, &f01, &f10, t);
    let scale = factor as f32;
    let work = |v: f32| v / scale - 0.5;
    let mut out = Image::with_encoding(a.w, a.h, a.encoding);
    out.rows_mut().for_each(|(y, row)| {
        let py = y as f32 + 0.5;
        for (x, slot) in row.iter_mut().enumerate() {
            let px = x as f32 + 0.5;
            let u = at_t.sample(work(px), work(py));
            let (ux, uy) = (u[0] * scale, u[1] * scale);
            // Where the point seen here at time t sits in each source frame.
            let (ax, ay) = (px - t * ux, py - t * uy);
            let (bx, by) = (px + (1.0 - t) * ux, py + (1.0 - t) * uy);
            // Is that source pixel itself on this trajectory?
            let own_a = f01.sample(work(ax), work(ay));
            let own_b = f10.sample(work(bx), work(by));
            let trust_a = trust(((own_a[0] - u[0]).powi(2) + (own_a[1] - u[1]).powi(2)).sqrt());
            let trust_b = trust(((own_b[0] + u[0]).powi(2) + (own_b[1] + u[1]).powi(2)).sqrt());
            let (wa, wb) = ((1.0 - t) * trust_a, t * trust_b);
            let fetched_a = a.sample_bilinear_clamped(ax, ay);
            let fetched_b = b.sample_bilinear_clamped(bx, by);
            let (here_a, here_b) = (a.get(x, y), b.get(x, y));
            let total = wa + wb;
            // Pixels that hardly change (still content, flat areas) are best served by the
            // cross-fade, which flow errors cannot disturb.
            let change = (tone(here_a[0], here_a[1], here_a[2])
                - tone(here_b[0], here_b[1], here_b[2]))
            .abs()
            .max((here_a[3] - here_b[3]).abs());
            let change = if change.is_finite() {
                ((change - UNCHANGED) / UNCHANGED).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let confidence = trust_a.max(trust_b) * change;
            for k in 0..4 {
                let warped = if total > 1e-6 {
                    (fetched_a[k] * wa + fetched_b[k] * wb) / total
                } else {
                    fetched_a[k] * (1.0 - t) + fetched_b[k] * t
                };
                let faded = here_a[k] + (here_b[k] - here_a[k]) * t;
                slot[k] = faded + (warped - faded) * confidence;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fills an opaque-or-not picture of `w` × `h` from what `paint` gives at each pixel's column
    /// and row.
    fn painted(w: usize, h: usize, paint: impl Fn(f32, f32) -> [f32; 4]) -> Image {
        let mut out = Image::new(w, h);
        for (at, cell) in out.px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (col, row) = ((at % w) as f32, (at / w) as f32);
            *cell = paint(col, row);
        }
        out
    }

    /// Soft interfering waves, shifted right by `shift_x` and down by `shift_y`.
    fn waves(w: usize, h: usize, shift_x: f32, shift_y: f32) -> Image {
        painted(w, h, |col, row| {
            let (s, t) = (col + 0.5 - shift_x, row + 0.5 - shift_y);
            let grey = 0.35
                + 0.15 * (s * 0.21).sin() * (t * 0.17).cos()
                + 0.1 * ((s + t) * 0.11).sin()
                + 0.05 * (s * 0.53 - t * 0.31).cos();
            [grey, grey * 0.9, grey * 0.8, 1.0]
        })
    }

    /// The mean per-channel colour difference, leaving out a border `inset` pixels wide.
    fn mean_gap_inside(one: &Image, other: &Image, inset: usize) -> f32 {
        let mut gaps = Vec::new();
        for row in inset..one.h - inset {
            for col in inset..one.w - inset {
                let (p, q) = (one.get(col, row), other.get(col, row));
                gaps.extend((0..3).map(|c| (p[c] - q[c]).abs()));
            }
        }
        gaps.iter().sum::<f32>() / gaps.len() as f32
    }

    #[test]
    fn uniform_motion_lands_half_way() {
        let start = waves(160, 96, 0.0, 0.0);
        let end = waves(160, 96, 6.0, -3.0);
        let midway = waves(160, 96, 3.0, -1.5);
        let by_flow = mean_gap_inside(&interpolate(&start, &end, 0.5), &midway, 12);
        let by_mix = mean_gap_inside(&start.clone().lerp(&end, 0.5), &midway, 12);
        assert!(by_flow < 0.006, "the flow frame is {by_flow} off half way");
        assert!(
            by_flow * 5.0 < by_mix,
            "flow ({by_flow}) should beat a cross-fade ({by_mix})"
        );
    }

    #[test]
    fn hostile_inputs_do_not_panic() {
        let base = waves(32, 24, 0.0, 0.0);
        let narrow = waves(16, 24, 0.0, 0.0);
        // Frames of different sizes, or none at all, cross-fade instead.
        assert_eq!(
            interpolate(&base, &narrow, 0.5),
            base.clone().lerp(&narrow, 0.5)
        );
        assert!(interpolate(&Image::new(0, 0), &Image::new(0, 0), 0.5)
            .px
            .is_empty());
        // A buffer shorter than its size says.
        let short = Image {
            w: 32,
            h: 24,
            px: vec![0.0; 7],
            encoding: crate::ColorEncoding::Linear,
        };
        assert_eq!(interpolate(&short, &base, 0.5).w, 32);
        // The ends, past them, and a weight that is not a number.
        assert_eq!(interpolate(&base, &narrow.clone(), f32::NAN).w, 32);
        let moved = waves(32, 24, 2.0, 1.0);
        for (weight, expect) in [(0.0, &base), (7.0, &moved), (f32::NAN, &base)] {
            assert_eq!(
                &interpolate(&base, &moved, weight),
                expect,
                "weight {weight}"
            );
        }
        // Pixels that are not finite, and frames of a pixel or a few.
        let mut spoiled = moved.clone();
        for (at, value) in [(40, f32::NAN), (41, f32::INFINITY), (45, f32::NEG_INFINITY)] {
            spoiled.px[at] = value;
        }
        assert_eq!(interpolate(&base, &spoiled, 0.5).px.len(), base.px.len());
        for (w, h) in [(1, 1), (2, 1), (1, 3), (3, 2)] {
            let tiny = interpolate(&waves(w, h, 0.0, 0.0), &waves(w, h, 1.0, 0.0), 0.5);
            assert_eq!(tiny.px.len(), w * h * 4);
        }
    }

    /// Hashed rectangles of colour, five pixels wide and four high, shifted by `(shift_x, shift_y)`;
    /// `seed` picks their colour and coverage.
    fn blobs(w: usize, h: usize, shift_x: f32, shift_y: f32, seed: u32) -> Image {
        painted(w, h, |col, row| {
            let tile_x = ((col - shift_x).floor() as i64).div_euclid(5) as u32;
            let tile_y = ((row - shift_y).floor() as i64).div_euclid(4) as u32;
            let pick = |k: u32| crate::hash_noise(tile_x, tile_y, seed * 4 + k);
            let cover = 0.3 + 0.7 * pick(3);
            [
                2.0 * pick(0) * cover,
                pick(1) * cover,
                pick(2) * cover,
                cover,
            ]
        })
    }

    /// FNV-1a over the bits of every channel.
    fn fingerprint(img: &Image) -> u64 {
        let bytes = img.px.iter().flat_map(|v| v.to_bits().to_le_bytes());
        bytes.fold(0xcbf2_9ce4_8422_2325, |acc, byte| {
            (acc ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// The in-between frames are, bit for bit, the ones drawn before this moved here from
    /// gauge-draw (retime=flow footage, and the frames the GPU flow is checked against, stay as
    /// they were). The frames are wider than [`WORK_W`], so the flow runs on a reduced picture.
    #[test]
    fn in_between_frames_are_the_ones_drawn_before() {
        let (first, second) = (blobs(700, 260, 0.0, 0.0, 6), blobs(700, 260, 4.5, -2.0, 6));
        assert_eq!(
            fingerprint(&interpolate(&first, &second, 0.25)),
            0x5a6b_1667_31e1_eab1
        );
        assert_eq!(
            fingerprint(&interpolate(&first, &second, 0.5)),
            0x7bb0_852f_5512_8dd8
        );
    }
}
