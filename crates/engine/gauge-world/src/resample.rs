//! Pictures resized as Pillow resizes them, and float pictures read between their pixels:
//! what `gauge picture` resizes, crops and reads masks at another size with.

/// How many pixels each side a Lanczos window reads.
const REACH: f64 = 3.0;

/// What a pixel counts for by how far it is from the place being made: a windowed sinc over
/// the three pixels each side, which keeps edges sharp (Pillow's `LANCZOS`).
fn lanczos(away: f64) -> f64 {
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI)
        }
    };
    if (-REACH..REACH).contains(&away) {
        sinc(away) * sinc(away / REACH)
    } else {
        0.0
    }
}

/// For each place of the smaller or larger line, the first source pixel it reads and what
/// each one it reads counts for: the Lanczos window over the pixels around the place, as wide
/// again as the pixels the place covers when the line shrinks.
fn weights_between(from: usize, to: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = from as f64 / to as f64;
    let narrow = 1.0 / scale.max(1.0);
    let spread = REACH * scale.max(1.0);
    (0..to)
        .map(|at| {
            let centre = (at as f64 + 0.5) * scale;
            let first = ((centre - spread + 0.5) as i64).max(0) as usize;
            let past = ((centre + spread + 0.5) as i64).clamp(0, from as i64) as usize;
            let mut weights: Vec<f64> = (first..past)
                .map(|x| lanczos((x as f64 - centre + 0.5) * narrow))
                .collect();
            let all: f64 = weights.iter().sum();
            if all != 0.0 {
                for weight in &mut weights {
                    *weight /= all;
                }
            }
            (first, weights)
        })
        .collect()
}

/// Whether a picture is resized down before across, as Pillow does one more than a hundred
/// times taller than wide that is getting shorter: the thin way last is the less work.
fn down_first((w, h): (usize, usize), oh: usize) -> bool {
    h > w.saturating_mul(100) && oh < h
}

/// A picture of bytes, `channels` to a pixel, resized by Lanczos one way and then the other,
/// in the whole numbers Pillow counts in.
pub(crate) fn resized_lanczos(
    src: &[u8],
    (w, h): (usize, usize),
    (ow, oh): (usize, usize),
    channels: usize,
) -> Vec<u8> {
    const BITS: u32 = 22;
    let whole = |from: usize, to: usize| -> Vec<(usize, Vec<i32>)> {
        weights_between(from, to)
            .into_iter()
            .map(|(first, each)| {
                let each = each
                    .iter()
                    .map(|k| {
                        let scaled = k * f64::from(1u32 << BITS);
                        (if *k < 0.0 { scaled - 0.5 } else { scaled + 0.5 }) as i32
                    })
                    .collect();
                (first, each)
            })
            .collect()
    };
    let settle = |sum: i32| (sum >> BITS).clamp(0, 255) as u8;
    // `now` is `nw` wide and `nh` high.
    let across = |now: Vec<u8>, nw: usize, nh: usize| -> Vec<u8> {
        if ow == nw {
            return now;
        }
        let weights = whole(nw, ow);
        let mut next = vec![0u8; ow * nh * channels];
        for y in 0..nh {
            for (x, (first, each)) in weights.iter().enumerate() {
                for c in 0..channels {
                    let mut sum = 1i32 << (BITS - 1);
                    for (k, weight) in each.iter().enumerate() {
                        sum += i32::from(now[(y * nw + first + k) * channels + c]) * weight;
                    }
                    next[(y * ow + x) * channels + c] = settle(sum);
                }
            }
        }
        next
    };
    let down = |now: Vec<u8>, nw: usize, nh: usize| -> Vec<u8> {
        if oh == nh {
            return now;
        }
        let weights = whole(nh, oh);
        let mut next = vec![0u8; nw * oh * channels];
        for (y, (first, each)) in weights.iter().enumerate() {
            for x in 0..nw {
                for c in 0..channels {
                    let mut sum = 1i32 << (BITS - 1);
                    for (k, weight) in each.iter().enumerate() {
                        sum += i32::from(now[((first + k) * nw + x) * channels + c]) * weight;
                    }
                    next[(y * nw + x) * channels + c] = settle(sum);
                }
            }
        }
        next
    };
    if down_first((w, h), oh) {
        across(down(src.to_vec(), w, h), w, oh)
    } else {
        down(across(src.to_vec(), w, h), ow, h)
    }
}

/// A picture of one byte a pixel, resized by taking the pixel each place falls in.
pub(crate) fn resized_nearest(
    src: &[u8],
    (w, h): (usize, usize),
    (ow, oh): (usize, usize),
) -> Vec<u8> {
    if (w, h) == (ow, oh) {
        return src.to_vec();
    }
    // Stepped as Pillow steps it, a pixel's width at a time from half a pixel in.
    let taken = |from: usize, to: usize| -> Vec<usize> {
        let step = from as f64 / to as f64;
        let mut at = step * 0.5;
        (0..to)
            .map(|_| {
                let pixel = (at as usize).min(from - 1);
                at += step;
                pixel
            })
            .collect()
    };
    let (xs, ys) = (taken(w, ow), taken(h, oh));
    ys.iter()
        .flat_map(|y| xs.iter().map(move |x| src[y * w + x]))
        .collect()
}

/// `n` values from `start` to `stop`, both ends among them.
pub(crate) fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![start];
    }
    let step = (stop - start) / (n - 1) as f64;
    (0..n)
        .map(|i| {
            if i == n - 1 {
                stop
            } else {
                start + i as f64 * step
            }
        })
        .collect()
}

/// `a`, `iw` by `ih`, read at `ow` by `oh` places from corner to corner, between its pixels
/// in proportion.
pub(crate) fn resampled(a: &[f32], iw: usize, ih: usize, ow: usize, oh: usize) -> Vec<f32> {
    if iw == ow && ih == oh {
        return a.to_vec();
    }
    let along = |from: usize, to: usize| -> Vec<(usize, usize, f64)> {
        linspace(0.0, from.saturating_sub(1) as f64, to)
            .into_iter()
            .map(|c| {
                let c = c as f32;
                let lo = c.floor() as usize;
                (lo, (lo + 1).min(from - 1), f64::from(c) - lo as f64)
            })
            .collect()
    };
    let (xs, ys) = (along(iw, ow), along(ih, oh));
    let mut out = Vec::with_capacity(ow * oh);
    for &(y0, y1, wy) in &ys {
        for &(x0, x1, wx) in &xs {
            let at = |y: usize, x: usize| f64::from(a[y * iw + x]);
            let top = at(y0, x0) * (1.0 - wx) + at(y0, x1) * wx;
            let bot = at(y1, x0) * (1.0 - wx) + at(y1, x1) * wx;
            out.push((top * (1.0 - wy) + bot * wy) as f32);
        }
    }
    out
}
