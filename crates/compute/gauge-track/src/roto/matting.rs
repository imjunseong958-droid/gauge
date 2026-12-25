//! Measuring and smoothing mattes: exact Euclidean distance transforms, done one axis at a time
//! with the lower envelope of parabolas (P. F. Felzenszwalb and D. P. Huttenlocher, "Distance
//! Transforms of Sampled Functions", Theory of Computing 8, 2012), and a Gaussian approximated by
//! repeated box means.

use rayon::prelude::*;

/// What a pixel with no seed starts as: far beyond any distance a frame holds, yet finite.
const UNSEEDED: f32 = 1e12;

/// 1-D squared distance transform of `f` (lower envelope of parabolas): `put` is given each `q`
/// with the least `(q - p)² + f[p]` over every `p`. `v` holds as many as `f`, and `z` one more.
///
/// The one kernel of the transforms here and of gauge-engine's proxy scoring. The envelope is
/// found in f64 whatever `f` is held in; what becomes of each squared distance (kept as it is,
/// or rounded to f32 between the two passes) is its caller's, and so is what stands for "no
/// seed": a large finite number, or infinity, which no parabola of the envelope may be.
pub fn squared_distance_1d<T: Copy + Into<f64>>(
    f: &[T],
    v: &mut [usize],
    z: &mut [f64],
    mut put: impl FnMut(usize, f64),
) {
    if f.is_empty() {
        return;
    }
    let height = |p: usize| -> f64 { f[p].into() };
    // The parabola rooted at `p`, as `f[p] + p²`, so that two of them cross where this differs
    // linearly.
    let lifted = |p: usize| height(p) + (p * p) as f64;
    let crossing = |p: usize, q: usize| (lifted(q) - lifted(p)) / (2.0 * (q as f64 - p as f64));
    // `v[..=last]` are the roots of the envelope's parabolas, left to right, and parabola `i`
    // is lowest from `z[i]` to `z[i + 1]`.
    let mut last = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..f.len() {
        if !height(q).is_finite() {
            continue;
        }
        // Drop the parabolas the new one is lower than over all of their range.
        let from = loop {
            let s = crossing(v[last], q);
            if s <= z[last] {
                if last == 0 {
                    break None;
                }
                last -= 1;
            } else {
                break Some(s);
            }
        };
        match from {
            None => v[0] = q,
            Some(s) => {
                last += 1;
                v[last] = q;
                z[last] = s;
                z[last + 1] = f64::INFINITY;
            }
        }
    }
    let mut piece = 0usize;
    for q in 0..f.len() {
        while z[piece + 1] < q as f64 {
            piece += 1;
        }
        let root = v[piece];
        let off = q as f64 - root as f64;
        put(q, off * off + height(root));
    }
}

/// [`squared_distance_1d`] over one line of f32s, with scratch of its own.
fn line_transform(line: &[f32], put: impl FnMut(usize, f64)) {
    let mut roots = vec![0usize; line.len()];
    let mut bounds = vec![0.0f64; line.len() + 1];
    squared_distance_1d(line, &mut roots, &mut bounds, put);
}

/// Euclidean distance from every pixel to the nearest pixel where `seed` is true (UNSEEDED.sqrt()
/// when there is none).
pub fn distance(seed: &[bool], w: usize, h: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return vec![];
    }
    // Down each column first, held column by column, then across each row.
    let mut down = vec![0.0f32; w * h];
    down.par_chunks_mut(h).enumerate().for_each(|(x, column)| {
        let start: Vec<f32> = (0..h)
            .map(|y| if seed[y * w + x] { 0.0 } else { UNSEEDED })
            .collect();
        line_transform(&start, |y, squared| column[y] = squared as f32);
    });
    let mut out: Vec<f32> = (0..w * h).map(|i| down[(i % w) * h + i / w]).collect();
    out.par_chunks_mut(w).for_each(|row| {
        let partial = row.to_vec();
        line_transform(&partial, |x, squared| row[x] = (squared as f32).sqrt());
    });
    out
}

/// Signed distance to a binary matte's edge: positive inside (distance to the nearest
/// background pixel centre, minus ½), negative outside.
pub fn signed_distance(m: &[u8], w: usize, h: usize) -> Vec<f32> {
    let set: Vec<bool> = m.iter().map(|v| *v != 0).collect();
    let unset: Vec<bool> = set.iter().map(|v| !v).collect();
    let to_unset = distance(&unset, w, h);
    let to_set = distance(&set, w, h);
    set.iter()
        .zip(to_unset.iter().zip(&to_set))
        .map(|(inside, (out, back))| if *inside { out - 0.5 } else { 0.5 - back })
        .collect()
}

/// What [`signed_distance_near`] says of a pixel it does not measure: outside, and far.
pub const FAR_OUTSIDE: f32 = -1.0e6;

/// The box around what is set in a matte, as `(left, top, right, bottom)` with the far sides past
/// the last pixel, or `None` for an empty matte.
pub fn box_of(m: &[u8], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let rows: Vec<Option<(usize, usize)>> = m
        .par_chunks(w.max(1))
        .map(|row| {
            Some((
                row.iter().position(|v| *v != 0)?,
                row.iter().rposition(|v| *v != 0)?,
            ))
        })
        .collect();
    let top = rows.iter().position(Option::is_some)?;
    let bottom = rows.iter().rposition(Option::is_some)?;
    let (left, right) = rows[top..=bottom]
        .iter()
        .flatten()
        .fold((w, 0), |(left, right), (first, last)| {
            (left.min(*first), right.max(*last))
        });
    Some((left, top, right + 1, (bottom + 1).min(h)))
}

/// [`signed_distance`] for every pixel within `reach` of the box around the matte, and
/// [`FAR_OUTSIDE`] for the rest, which are outside it and further than `reach` from it. The same
/// numbers as measuring the whole frame gives, for the cost of the box: a pixel of the matte is
/// nearest to one outside it that is in the box or just past it, and a pixel outside to one in it.
pub fn signed_distance_near(m: &[u8], w: usize, h: usize, reach: f64) -> Vec<f32> {
    let mut out = vec![FAR_OUTSIDE; w * h];
    let Some((left, top, right, bottom)) = box_of(m, w, h) else {
        return out;
    };
    let margin = reach.max(0.0).ceil() as usize + 2;
    let (x0, y0) = (left.saturating_sub(margin), top.saturating_sub(margin));
    let (x1, y1) = ((right + margin).min(w), (bottom + margin).min(h));
    let crop_width = x1 - x0;
    let cropped: Vec<u8> = (y0..y1)
        .flat_map(|y| &m[y * w + x0..y * w + x1])
        .copied()
        .collect();
    let signed = signed_distance(&cropped, crop_width, y1 - y0);
    for (row, y) in signed.chunks_exact(crop_width).zip(y0..y1) {
        out[y * w + x0..y * w + x1].copy_from_slice(row);
    }
    out
}

/// Mean over the (2r+1)² window (clamped at the edges: averages only the pixels inside).
pub fn box_mean(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return vec![];
    }
    // How many of `0..len` the window around `c` covers.
    let span = |c: usize, len: usize| ((c + r + 1).min(len) - c.saturating_sub(r)) as f64;
    // Sums along each row over the window, by a running total.
    let mut across = vec![0.0f64; w * h];
    across
        .par_chunks_mut(w)
        .zip(src.par_chunks(w))
        .for_each(|(sums, row)| {
            let mut running = row[..r.min(w)]
                .iter()
                .fold(0.0f64, |total, v| total + f64::from(*v));
            for (x, sum) in sums.iter_mut().enumerate() {
                if let Some(entering) = row.get(x + r) {
                    running += f64::from(*entering);
                }
                if let Some(leaving) = x.checked_sub(r + 1) {
                    running -= f64::from(row[leaving]);
                }
                *sum = running;
            }
        });
    // Running totals of those down the columns, a row of zeros first: any window's sum is the
    // difference of two of these rows.
    let mut totals = Vec::with_capacity(w * (h + 1));
    let mut running = vec![0.0f64; w];
    totals.extend_from_slice(&running);
    for sums in across.chunks_exact(w) {
        for (total, sum) in running.iter_mut().zip(sums) {
            *total += sum;
        }
        totals.extend_from_slice(&running);
    }
    let mut out = vec![0.0f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let (above, below) = (y.saturating_sub(r) * w, (y + r + 1).min(h) * w);
        let tall = span(y, h);
        for (x, value) in row.iter_mut().enumerate() {
            let sum = totals[below + x] - totals[above + x];
            *value = (sum / (span(x, w) * tall)) as f32;
        }
    });
    out
}

/// Approximate Gaussian blur (three box passes) with standard deviation `sigma` pixels.
pub fn gauss(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    if sigma < 0.3 {
        return src.to_vec();
    }
    // Three passes of a box of side 2r + 1 have variance 3·((2r + 1)² − 1)/12 = r² + r; solve for σ².
    let radius = (((4.0 * sigma * sigma + 1.0).sqrt() - 1.0) / 2.0)
        .round()
        .max(1.0) as usize;
    let once = box_mean(src, w, h, radius);
    let twice = box_mean(&once, w, h, radius);
    box_mean(&twice, w, h, radius)
}

/// `a` moved `t` of the way to `b`.
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// The two pixels on either side of continuous coordinate `c` along an axis of `len`, and how far
/// past the first it is.
fn bracket(c: f64, len: usize) -> (usize, usize, f32) {
    let at = (c - 0.5).clamp(0.0, (len - 1) as f64);
    let first = at.floor() as usize;
    (first, (first + 1).min(len - 1), (at - first as f64) as f32)
}

/// Sample a float plane bilinearly at continuous coordinates (pixel centres at +0.5), clamped.
pub fn sample(p: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    if w == 0 || h == 0 {
        return 0.0;
    }
    let (left, right, tx) = bracket(x, w);
    let (top, bottom, ty) = bracket(y, h);
    let row = |at: usize| lerp(p[at * w + left], p[at * w + right], tx);
    lerp(row(top), row(bottom), ty)
}
