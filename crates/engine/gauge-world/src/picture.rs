//! What one picture says with nothing beside it to go by: what in it is not its border's
//! colour, the picture, a depth or a mask at another size, and what a mask covers of it cut
//! into a square — what `gauge picture` does.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::resample::{resampled, resized_lanczos, resized_nearest};
use gauge_media::error::{EngineError, Result};

/// The longer side of the picture the largest piece of a mask is found on, in pixels.
const PIECES_SIDE: f64 = 160.0;

/// A grey picture of one byte or one float a pixel, with its size.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Plane {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
}

/// What `gauge picture <spec.json>` reads: one of these, by its `op`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PictureSpec {
    /// What is not the colour of the picture's border.
    Mask {
        /// Raw `u8` RGB bytes, `width * height * 3`.
        rgb_path: PathBuf,
        width: u32,
        height: u32,
        /// How much of each side counts as border.
        border_frac: f64,
        /// How far from the border's colour, in levels over the three colours, is not it.
        threshold: f64,
        /// Whether only the largest piece is kept.
        #[serde(default)]
        keep_largest: bool,
        /// Where the mask is written: `width * height` bytes of 0 or 255.
        out: PathBuf,
    },
    /// A picture, depth or mask at another size.
    Resize {
        what: Resized,
        src: Plane,
        width: u32,
        height: u32,
        /// For a mask, how much of a place the mask covers for the place to be on.
        #[serde(default = "half")]
        covered: f32,
        /// Where it is written, as `src` is: for a mask, bytes of 0 or 255.
        out: PathBuf,
    },
    /// What a mask covers of a picture, with a margin, as large as fits a square of `size`
    /// and in its middle, the rest of the square the colour of the cut's own border.
    Crop {
        rgb_path: PathBuf,
        width: u32,
        height: u32,
        /// Of the picture's size: bytes, 0 where it is off. With none, or none of it on, the
        /// whole picture.
        #[serde(default)]
        mask: Option<Plane>,
        /// The square's side, in pixels.
        size: u32,
        /// The margin, of what the mask covers each way.
        pad_frac: f64,
        /// Where the square is written: `size * size * 3` bytes.
        out: PathBuf,
    },
}

impl PictureSpec {
    /// Every filesystem output path this request writes to, resolved against `base_dir`.
    pub fn output_paths(&self, base_dir: &Path) -> Vec<PathBuf> {
        let raw = match self {
            Self::Mask { out, .. } | Self::Resize { out, .. } | Self::Crop { out, .. } => out,
        };
        vec![if raw.is_absolute() {
            raw.clone()
        } else {
            base_dir.join(raw)
        }]
    }
}

/// What a plane holds and how it is read at another size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resized {
    /// Three bytes a pixel, kept sharp.
    Rgb,
    /// A little-endian `f32` a pixel, read from corner to corner between its pixels.
    Depth,
    /// A byte a pixel, 0 where the mask is off; on where `covered` of a place or more is.
    Mask,
}

/// What `gauge picture` answers: each op writes its picture where the spec says, and answers
/// nothing more.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PictureReport {}

fn half() -> f32 {
    0.5
}

/// The most pixels a picture, mask or depth `gauge picture` reads or makes has.
const MOST_PIXELS: usize = 1 << 27;

/// The largest square `gauge picture` cuts, a side.
const MOST_SQUARE: usize = 8192;

/// What `mask` covers of a picture, `pad_frac` of it wider each way, resized to fit a square
/// of `size` and set in its middle on the colour in the middle of the cut's border.
fn cropped(
    rgb: &[u8],
    (w, h): (usize, usize),
    mask: Option<&[bool]>,
    size: usize,
    pad_frac: f64,
) -> Vec<u8> {
    let (mut x0, mut x1, mut y0, mut y1) = (0, w, 0, h);
    if let Some(mask) = mask.filter(|m| m.iter().any(|on| *on)) {
        let on = |x: usize, y: usize| mask[y * w + x];
        let cols: Vec<usize> = (0..w).filter(|x| (0..h).any(|y| on(*x, y))).collect();
        let rows: Vec<usize> = (0..h).filter(|y| (0..w).any(|x| on(x, *y))).collect();
        let (left, right) = (cols[0], cols[cols.len() - 1] + 1);
        let (top, bottom) = (rows[0], rows[rows.len() - 1] + 1);
        // No margin reaches past the picture, whatever is asked.
        let most = (w + h) as f64;
        let margin = |span: usize| {
            (span as f64 * pad_frac)
                .round_ties_even()
                .clamp(-most, most) as i64
        };
        let (px, py) = (margin(right - left), margin(bottom - top));
        x0 = (left as i64 - px).max(0) as usize;
        x1 = (right as i64 + px).clamp(0, w as i64) as usize;
        y0 = (top as i64 - py).max(0) as usize;
        y1 = (bottom as i64 + py).clamp(0, h as i64) as usize;
    }
    // A margin below nothing may leave nothing: then there is only the border's colour, black.
    let (cw, ch) = (x1.saturating_sub(x0), y1.saturating_sub(y0));
    let mut square = vec![0u8; size * size * 3];
    if cw == 0 || ch == 0 {
        return square;
    }
    let mut cut = Vec::with_capacity(cw * ch * 3);
    for y in y0..y1 {
        cut.extend_from_slice(&rgb[(y * w + x0) * 3..(y * w + x1) * 3]);
    }
    let scale = size as f64 / cw.max(ch) as f64;
    let fit = |n: usize| ((n as f64 * scale).round_ties_even() as usize).clamp(1, size);
    let (nw, nh) = (fit(cw), fit(ch));
    let cut = resized_lanczos(&cut, (cw, ch), (nw, nh), 3);
    let mut ground = [0u8; 3];
    for (c, colour) in ground.iter_mut().enumerate() {
        let at = |x: usize, y: usize| f64::from(cut[(y * nw + x) * 3 + c]);
        let mut border: Vec<f64> = (0..nw)
            .map(|x| at(x, 0))
            .chain((0..nw).map(|x| at(x, nh - 1)))
            .chain((0..nh).map(|y| at(0, y)))
            .chain((0..nh).map(|y| at(nw - 1, y)))
            .collect();
        border.sort_by(f64::total_cmp);
        let n = border.len();
        let middle = f64::midpoint(border[(n - 1) / 2], border[n / 2]);
        *colour = middle.round_ties_even() as u8;
    }
    for pixel in square.as_chunks_mut::<3>().0 {
        *pixel = ground;
    }
    let (left, top) = ((size - nw) / 2, (size - nh) / 2);
    for y in 0..nh {
        let to = ((top + y) * size + left) * 3;
        square[to..to + nw * 3].copy_from_slice(&cut[y * nw * 3..(y + 1) * nw * 3]);
    }
    square
}

/// The middle of some values; the mean of the two middle ones of an even number.
fn middle(values: &mut [f32]) -> f32 {
    values.sort_by(f32::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

/// A mask with only its largest piece, pieces being joined side to side. Found on a picture
/// no longer than [`PIECES_SIDE`], so a piece thinner than a pixel of that may be lost.
fn largest_piece(mask: &[bool], (w, h): (usize, usize)) -> Vec<bool> {
    if !mask.iter().any(|m| *m) {
        return mask.to_vec();
    }
    let scale = (PIECES_SIDE / w.max(h) as f64).min(1.0);
    let side = |n: usize| ((n as f64 * scale).round_ties_even() as usize).max(2);
    let (sw, sh) = (side(w), side(h));
    let bytes: Vec<u8> = mask.iter().map(|m| u8::from(*m) * 255).collect();
    let small: Vec<bool> = resized_nearest(&bytes, (w, h), (sw, sh))
        .iter()
        .map(|b| *b > 127)
        .collect();
    let mut seen = vec![false; sw * sh];
    let mut best: Vec<usize> = Vec::new();
    for start in 0..sw * sh {
        if !small[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        let (mut stack, mut piece) = (vec![start], Vec::new());
        while let Some(at) = stack.pop() {
            piece.push(at);
            let (x, y) = (at % sw, at / sw);
            let beside = [
                (y > 0).then(|| at - sw),
                (y + 1 < sh).then(|| at + sw),
                (x > 0).then(|| at - 1),
                (x + 1 < sw).then(|| at + 1),
            ];
            for next in beside.into_iter().flatten() {
                if small[next] && !seen[next] {
                    seen[next] = true;
                    stack.push(next);
                }
            }
        }
        if piece.len() > best.len() {
            best = piece;
        }
    }
    if best.is_empty() {
        return mask.to_vec();
    }
    let mut kept = vec![0u8; sw * sh];
    for at in best {
        kept[at] = 255;
    }
    resized_nearest(&kept, (sw, sh), (w, h))
        .iter()
        .zip(mask)
        .map(|(keep, m)| *m && *keep > 127)
        .collect()
}

/// What of a picture is further than `threshold` from the middle colour of its border, with
/// lone specks smoothed away: a thing in front of a plain backdrop.
pub(crate) fn not_the_border(
    rgb: &[u8],
    (w, h): (usize, usize),
    border_frac: f64,
    threshold: f64,
    keep_largest: bool,
) -> Vec<bool> {
    let margin = |n: usize| ((n as f64 * border_frac) as usize).max(2);
    let (m_y, m_x) = (margin(h), margin(w));
    let tail = |n: usize, m: usize| {
        if n >= m {
            n - m
        } else {
            (2 * n).saturating_sub(m)
        }
    };
    let rows = (0..m_y.min(h)).chain(tail(h, m_y)..h);
    let cols = (0..m_x.min(w)).chain(tail(w, m_x)..w);
    let mut border: [Vec<f32>; 3] = Default::default();
    let mut take = |y: usize, x: usize| {
        for (c, into) in border.iter_mut().enumerate() {
            into.push(f32::from(rgb[(y * w + x) * 3 + c]));
        }
    };
    for y in rows {
        for x in 0..w {
            take(y, x);
        }
    }
    for x in cols {
        for y in 0..h {
            take(y, x);
        }
    }
    let usual: [f32; 3] = std::array::from_fn(|c| middle(&mut border[c]));
    let threshold = threshold as f32;
    let far: Vec<u8> = (0..w * h)
        .map(|p| {
            let sq = |c: usize| {
                let d = f32::from(rgb[p * 3 + c]) - usual[c];
                d * d
            };
            u8::from((sq(0) + sq(1) + sq(2)).sqrt() > threshold)
        })
        .collect();
    // A pixel is what most of the nine around it are.
    let smoothed: Vec<bool> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| {
            let around: u8 = [y.saturating_sub(1), y, (y + 1).min(h - 1)]
                .iter()
                .flat_map(|ny| {
                    [x.saturating_sub(1), x, (x + 1).min(w - 1)].map(|nx| far[ny * w + nx])
                })
                .sum();
            around >= 5
        })
        .collect();
    if keep_largest {
        largest_piece(&smoothed, (w, h))
    } else {
        smoothed
    }
}

/// Do what `spec` asks of its picture. Paths in it are from `base_dir`.
pub fn run_picture_spec(spec: &PictureSpec, base_dir: &Path) -> Result<PictureReport> {
    let base_dir = &std::path::absolute(base_dir).unwrap_or_else(|_| base_dir.to_path_buf());
    let from = |p: &Path| {
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            base_dir.join(p)
        }
    };
    let sized = |width: u32, height: u32| -> Result<(usize, usize)> {
        let (w, h) = (width as usize, height as usize);
        w.checked_mul(h)
            .filter(|n| *n > 0 && *n <= MOST_PIXELS)
            .map(|_| (w, h))
            .ok_or_else(|| EngineError::msg("a picture, mask or depth has no pixels, or too many"))
    };
    let read = |path: &Path, bytes: usize, what: &str| -> Result<Vec<u8>> {
        let path = from(path);
        let wrong = |has: u64| {
            EngineError::msg(format!(
                "{what} {} is {has} bytes, not the {bytes} its size has",
                path.display()
            ))
        };
        // Asked of the file before it is read: one that is no picture may have no end.
        let has = std::fs::metadata(&path)
            .map_err(|e| EngineError::msg(format!("reading {what} {}: {e}", path.display())))?
            .len();
        if has != bytes as u64 {
            return Err(wrong(has));
        }
        let raw = std::fs::read(&path)
            .map_err(|e| EngineError::msg(format!("reading {what} {}: {e}", path.display())))?;
        if raw.len() != bytes {
            return Err(wrong(raw.len() as u64));
        }
        Ok(raw)
    };
    let write = |path: &Path, bytes: Vec<u8>| -> Result<()> {
        let path = from(path);
        std::fs::write(&path, bytes)
            .map_err(|e| EngineError::msg(format!("writing {}: {e}", path.display())))
    };
    match spec {
        PictureSpec::Mask {
            rgb_path,
            width,
            height,
            border_frac,
            threshold,
            keep_largest,
            out,
        } => {
            let (w, h) = sized(*width, *height)?;
            let rgb = read(rgb_path, w * h * 3, "picture")?;
            let mask = not_the_border(
                &rgb,
                (w, h),
                border_frac.max(0.0),
                *threshold,
                *keep_largest,
            );
            write(out, mask.iter().map(|m| u8::from(*m) * 255).collect())?;
            Ok(PictureReport::default())
        }
        PictureSpec::Resize {
            what,
            src,
            width,
            height,
            covered,
            out,
        } => {
            let (sw, sh) = sized(src.width, src.height)?;
            let (w, h) = sized(*width, *height)?;
            let floats = |raw: &[u8]| -> Vec<f32> {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            };
            let made: Vec<u8> = match what {
                Resized::Rgb => resized_lanczos(
                    &read(&src.path, sw * sh * 3, "picture")?,
                    (sw, sh),
                    (w, h),
                    3,
                ),
                Resized::Depth => {
                    let depth = floats(&read(&src.path, sw * sh * 4, "depth")?);
                    resampled(&depth, sw, sh, w, h)
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect()
                }
                Resized::Mask => {
                    let cover: Vec<f32> = read(&src.path, sw * sh, "mask")?
                        .iter()
                        .map(|b| f32::from(u8::from(*b != 0)))
                        .collect();
                    resampled(&cover, sw, sh, w, h)
                        .iter()
                        .map(|c| u8::from(*c >= *covered) * 255)
                        .collect()
                }
            };
            write(out, made)?;
            Ok(PictureReport::default())
        }
        PictureSpec::Crop {
            rgb_path,
            width,
            height,
            mask,
            size,
            pad_frac,
            out,
        } => {
            let (w, h) = sized(*width, *height)?;
            let size = *size as usize;
            if size == 0 || size > MOST_SQUARE {
                return Err(EngineError::msg(format!(
                    "`size` is from 1 to {MOST_SQUARE} pixels"
                )));
            }
            let rgb = read(rgb_path, w * h * 3, "picture")?;
            let mask: Option<Vec<bool>> = mask
                .as_ref()
                .map(|m| -> Result<Vec<bool>> {
                    if (m.width, m.height) != (*width, *height) {
                        return Err(EngineError::msg("the mask is not of the picture's size"));
                    }
                    Ok(read(&m.path, w * h, "mask")?
                        .iter()
                        .map(|b| *b != 0)
                        .collect())
                })
                .transpose()?;
            write(out, cropped(&rgb, (w, h), mask.as_deref(), size, *pad_frac))?;
            Ok(PictureReport::default())
        }
    }
}
