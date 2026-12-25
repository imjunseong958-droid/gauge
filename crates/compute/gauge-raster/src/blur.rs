//! Blurs built from box filters, plus blurs that average along a line or an arc.
//!
//! A box filter run several times converges on a Gaussian (central limit theorem); the box
//! widths that best match a given standard deviation follow Kovesi, "Fast Almost-Gaussian
//! Filtering" (2010). Each box pass is a sliding window sum, so its cost does not depend on the
//! radius. Passes along x walk each row; passes along y keep one running total per column and
//! walk down bands of rows, so the pixels are never transposed. Two images are swapped between
//! passes however many passes there are.

use rayon::prelude::*;

use crate::{Image, Px};

/// Which way a box pass slides.
#[derive(Clone, Copy)]
enum Axis {
    Across,
    Down,
}

/// Every pixel of `src` (rows `w` wide) replaced in `dst` by the mean of the `2r + 1` pixels
/// centred on it along its row. Past the row's ends the end pixel repeats when `repeat`, and
/// transparent black is read otherwise.
fn slide_across(src: &[Px], dst: &mut [Px], w: usize, r: usize, repeat: bool) {
    if r == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let scale = 1.0 / (2 * r + 1) as f32;
    let reach = r as isize;
    src.par_chunks(w)
        .zip(dst.par_chunks_mut(w))
        .for_each(|(line, out)| {
            let (before, after) = if repeat {
                (line[0], line[w - 1])
            } else {
                ([0.0; 4], [0.0; 4])
            };
            let tap = |i: isize| match usize::try_from(i) {
                Err(_) => before,
                Ok(i) => line.get(i).copied().unwrap_or(after),
            };
            let mut total = [0.0f32; 4];
            for i in -reach..=reach {
                for (t, v) in total.iter_mut().zip(tap(i)) {
                    *t += v;
                }
            }
            for (x, slot) in (0..).zip(out.iter_mut()) {
                *slot = total.map(|t| t * scale);
                let (enter, leave) = (tap(x + reach + 1), tap(x - reach));
                for ((t, e), l) in total.iter_mut().zip(enter).zip(leave) {
                    *t += e - l;
                }
            }
        });
}

/// [`slide_across`] down the columns of a `w` × `h` picture: rows past the top and bottom
/// repeat the edge row when `repeat`, and count for nothing otherwise.
fn slide_down(src: &[Px], dst: &mut [Px], w: usize, h: usize, r: usize, repeat: bool) {
    if r == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let scale = 1.0 / (2 * r + 1) as f32;
    let reach = r as isize;
    // Each band of rows restarts its running totals, which keeps the error from long runs of
    // additions and subtractions bounded and lets bands go to different threads.
    let band = (4 * r).clamp(32, 256);
    let line = |y: isize| -> Option<&[Px]> {
        let y = match usize::try_from(y) {
            Ok(y) if y < h => y,
            Ok(_) if repeat => h - 1,
            Err(_) if repeat => 0,
            _ => return None,
        };
        Some(&src[y * w..(y + 1) * w])
    };
    dst.par_chunks_mut(w * band)
        .enumerate()
        .for_each(|(index, rows)| {
            let first = (index * band) as isize;
            let mut totals = vec![[0.0f32; 4]; w];
            for y in first - reach..=first + reach {
                let Some(source) = line(y) else { continue };
                for (t, p) in totals.iter_mut().zip(source) {
                    for (t, v) in t.iter_mut().zip(p) {
                        *t += v;
                    }
                }
            }
            for (y, out) in (first..).zip(rows.chunks_mut(w)) {
                for (slot, t) in out.iter_mut().zip(&totals) {
                    *slot = t.map(|v| v * scale);
                }
                // Slide the window down a row: add the row entering it, drop the one leaving.
                match (line(y + reach + 1), line(y - reach)) {
                    (Some(enter), Some(leave)) => {
                        for ((t, e), l) in totals.iter_mut().zip(enter).zip(leave) {
                            *t = std::array::from_fn(|c| t[c] + (e[c] - l[c]));
                        }
                    }
                    (Some(enter), None) => {
                        for (t, e) in totals.iter_mut().zip(enter) {
                            *t = std::array::from_fn(|c| t[c] + e[c]);
                        }
                    }
                    (None, Some(leave)) => {
                        for (t, l) in totals.iter_mut().zip(leave) {
                            *t = std::array::from_fn(|c| t[c] - l[c]);
                        }
                    }
                    (None, None) => {}
                }
            }
        });
}

/// Box passes of the radii `rx` along rows, then of the radii `ry` along columns.
fn box_passes(img: &Image, rx: &[usize], ry: &[usize], repeat: bool) -> Image {
    let schedule: Vec<(Axis, usize)> = rx
        .iter()
        .map(|&r| (Axis::Across, r))
        .chain(ry.iter().map(|&r| (Axis::Down, r)))
        .filter(|&(_, r)| r > 0)
        .collect();
    let (w, h) = (img.w, img.h);
    if schedule.is_empty() || w == 0 || h == 0 {
        return img.clone();
    }
    let blank = || Image::with_encoding(w, h, img.encoding);
    let mut latest: Option<Image> = None;
    let mut spare = blank();
    for (axis, r) in schedule {
        let from = latest.as_ref().unwrap_or(img).pixels();
        match axis {
            Axis::Across => slide_across(from, spare.pixels_mut(), w, r, repeat),
            Axis::Down => slide_down(from, spare.pixels_mut(), w, h, r, repeat),
        }
        let recycled = latest.take().unwrap_or_else(blank);
        latest = Some(std::mem::replace(&mut spare, recycled));
    }
    latest.unwrap_or_else(|| img.clone())
}

/// Radii of `n` successive boxes whose combined variance is closest to `sigma²` (Kovesi 2010:
/// the first `m` boxes take the largest odd width not above the ideal one, the rest the next
/// odd width up).
fn box_radii(sigma: f64, n: usize) -> Vec<usize> {
    if sigma <= 0.0 {
        return vec![0; n];
    }
    let passes = n as f64;
    let twelve_var = 12.0 * sigma * sigma;
    let ideal = (twelve_var / passes + 1.0).sqrt().floor() as i64;
    let narrow = if ideal % 2 == 0 { ideal - 1 } else { ideal };
    let wide = narrow + 2;
    let narrow_f = narrow as f64;
    let narrow_count = ((twelve_var
        - (n as i64 * narrow * narrow) as f64
        - 4.0 * passes * narrow_f
        - 3.0 * passes)
        / (-4.0 * narrow_f - 4.0))
        .round() as i64;
    (0..n as i64)
        .map(|i| {
            let width = if i < narrow_count { narrow } else { wide };
            ((width - 1) / 2).max(0) as usize
        })
        .collect()
}

/// A box blur of radius `rx` across and `ry` down, repeated `iterations` times (at least once);
/// `repeat` extends the edge pixels, otherwise the outside is transparent.
pub fn box_blur(img: &Image, rx: usize, ry: usize, iterations: usize, repeat: bool) -> Image {
    let times = iterations.max(1);
    box_passes(img, &vec![rx; times], &vec![ry; times], repeat)
}

/// Gaussian blur with standard deviations `sigma_x`, `sigma_y` in pixels, as three box passes
/// along each axis; an axis whose sigma is negligible is left alone.
pub fn gaussian_blur(img: &Image, sigma_x: f64, sigma_y: f64, repeat: bool) -> Image {
    let radii = |sigma: f64| {
        if sigma > 0.05 {
            box_radii(sigma, 3)
        } else {
            Vec::new()
        }
    };
    box_passes(img, &radii(sigma_x), &radii(sigma_y), repeat)
}

/// Each pixel the mean of `taps` bilinear samples of `img`; `place(cx, cy, i)` gives the `i`-th
/// sample position for the pixel whose centre is `(cx, cy)`. Outside the picture is transparent.
fn average_along(
    img: &Image,
    taps: usize,
    place: impl Fn(f64, f64, usize) -> (f64, f64) + Sync,
) -> Image {
    let mut out = Image::with_encoding(img.w, img.h, img.encoding);
    out.rows_mut().for_each(|(y, row)| {
        let cy = y as f64 + 0.5;
        for (x, px) in row.iter_mut().enumerate() {
            let cx = x as f64 + 0.5;
            let mut sum = [0.0f32; 4];
            for i in 0..taps {
                let (sx, sy) = place(cx, cy, i);
                for (s, v) in sum.iter_mut().zip(img.sample_bilinear_f64(sx, sy)) {
                    *s += v;
                }
            }
            *px = sum.map(|s| s / taps as f32);
        }
    });
    out
}

/// A straight motion blur `length` pixels long, centred on each pixel, in the direction
/// `angle_deg` degrees clockwise from straight up (0 smears vertically, as in After Effects'
/// Directional Blur).
pub fn directional_blur(img: &Image, angle_deg: f64, length: f64) -> Image {
    if length < 0.5 {
        return img.clone();
    }
    let heading = angle_deg.to_radians();
    let (ux, uy) = (heading.sin(), -heading.cos());
    let taps = (length.ceil() as usize * 2 + 1).clamp(3, 257);
    let last = (taps - 1) as f64;
    average_along(img, taps, |cx, cy, i| {
        let along = (i as f64 / last - 0.5) * length;
        (cx + ux * along, cy + uy * along)
    })
}

/// A blur around `center`: with `zoom`, along the line to the centre over `amount` times the
/// distance to it; otherwise along the circle about it over `amount` degrees.
pub fn radial_blur(img: &Image, center: (f64, f64), amount: f64, zoom: bool) -> Image {
    if amount.abs() < 1e-6 {
        return img.clone();
    }
    const TAPS: usize = 32;
    let (ox, oy) = center;
    average_along(img, TAPS, |cx, cy, i| {
        let (rx, ry) = (cx - ox, cy - oy);
        let phase = i as f64 / (TAPS - 1) as f64 - 0.5;
        if zoom {
            let stretch = 1.0 + phase * amount;
            (ox + rx * stretch, oy + ry * stretch)
        } else {
            let (sin, cos) = (phase * amount).to_radians().sin_cos();
            (ox + rx * cos - ry * sin, oy + rx * sin + ry * cos)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_preserves_mass() {
        let mut dot = Image::new(64, 64);
        dot.set(32, 32, [1.0; 4]);
        let spread = gaussian_blur(&dot, 4.0, 4.0, false);
        let total = spread.pixels().iter().fold(0.0f32, |acc, p| acc + p[3]);
        assert!((total - 1.0).abs() < 1e-3, "{total}");
        assert!(
            spread.get(32, 32)[3] < 0.05,
            "the dot should have spread out"
        );
    }

    /// One box filter of radius `radius`, summed out in full at every pixel in f64 along rows (or
    /// along columns when `down`): what the fast passes must agree with.
    fn summed_box(src: &Image, radius: usize, down: bool, repeat: bool) -> Image {
        let reach = radius as isize;
        let taps = (2 * radius + 1) as f64;
        let mut out = Image::with_encoding(src.w, src.h, src.encoding);
        for row in 0..src.h as isize {
            for col in 0..src.w as isize {
                let mut total = [0.0f64; 4];
                for step in -reach..=reach {
                    let (at_x, at_y) = match down {
                        true => (col, row + step),
                        false => (col + step, row),
                    };
                    let tap = match repeat {
                        true => src.get_clamped(at_x, at_y),
                        false => src.get_or_clear(at_x, at_y),
                    };
                    total
                        .iter_mut()
                        .zip(tap)
                        .for_each(|(sum, v)| *sum += f64::from(v));
                }
                out.set(col as u32, row as u32, total.map(|sum| (sum / taps) as f32));
            }
        }
        out
    }

    #[test]
    fn passes_match_direct_box_filter() {
        let mut noise = Image::new(53, 301);
        for row in 0..301 {
            for col in 0..53 {
                let n = crate::hash_noise(col, row, 3);
                noise.set(col, row, [n * 0.5, n * 0.25, n, n]);
            }
        }
        let cases = [(0, 3), (2, 0), (5, 9), (40, 70), (1, 200)];
        for (repeat, (across, down)) in [false, true]
            .into_iter()
            .flat_map(|r| cases.map(|c| (r, c)))
        {
            let (across_radii, down_radii) = ([across, across + 1], [down, down / 2]);
            let fast = box_passes(&noise, &across_radii, &down_radii, repeat);
            let reference = across_radii
                .iter()
                .map(|&r| (r, false))
                .chain(down_radii.iter().map(|&r| (r, true)));
            let slow = reference.fold(noise.clone(), |img, (r, vertical)| {
                summed_box(&img, r, vertical, repeat)
            });
            for (at, (got, want)) in fast.pixels().iter().zip(slow.pixels()).enumerate() {
                let worst = (0..4)
                    .map(|c| (got[c] - want[c]).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst < 1e-4,
                    "radii {across},{down} repeat {repeat} pixel {at}: {got:?} vs {want:?}"
                );
            }
        }
    }
}
