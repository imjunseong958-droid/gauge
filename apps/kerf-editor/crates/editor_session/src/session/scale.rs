//! Linear-light separable area downsampling for video frames drawn by GPUI.
//!
//! GPUI 0.2.2 samples atlas images with a single-tap bilinear filter and no
//! mipmaps. Drawing a 1080p frame into a smaller stage rectangle skips rows
//! and columns of fine strokes, making text inside the video crawl and break
//! up. Resampling frames down to the stage's exact device pixels in linear
//! light before uploading to the atlas eliminates minification aliasing while
//! also shrinking atlas uploads during playback.

use kerf_model::Recent;
use std::sync::{Arc, Mutex, OnceLock};

/// Fixed-point shift for 1D area weights (`sum == 1 << WEIGHT_SHIFT`).
const WEIGHT_SHIFT: u32 = 16;
const WEIGHT_SUM: u32 = 1 << WEIGHT_SHIFT;
const WEIGHT_HALF: u32 = 1 << (WEIGHT_SHIFT - 1);

/// Entries in the linear-to-sRGB encode table (14-bit index: `u16 >> 2`),
/// large enough that every 8-bit sRGB value round-trips identically.
const ENCODE_LEN: usize = 1 << 14;

/// Maximum cached 1D `(src_len, dst_len)` kernels shared across playback frames.
const KERNEL_CACHE_LIMIT: usize = 32;

/// sRGB byte (`0..=255`) to 16-bit linear light (`0..=65535`).
fn decode_table() -> &'static [u16; 256] {
    static TABLE: OnceLock<[u16; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u16; 256];
        for (value, slot) in table.iter_mut().enumerate() {
            let s = value as f64 / 255.0;
            let linear = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
            *slot = (linear * 65535.0).round().clamp(0.0, 65535.0) as u16;
        }
        table
    })
}

/// 14-bit linear light (`0..16384`) to sRGB byte (`0..=255`).
fn encode_table() -> &'static [u8; ENCODE_LEN] {
    static TABLE: OnceLock<[u8; ENCODE_LEN]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u8; ENCODE_LEN];
        let max = (ENCODE_LEN - 1) as f64;
        for (index, slot) in table.iter_mut().enumerate() {
            let linear = index as f64 / max;
            let s = if linear <= 0.0031308 {
                linear * 12.92
            } else {
                1.055 * linear.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        table
    })
}

/// The largest pixel size at `src`'s aspect ratio that fits inside `max`
/// without ever upscaling past `src`.
pub fn fitted_size(src: (u32, u32), max: (u32, u32)) -> (u32, u32) {
    let (sw, sh) = src;
    let (mw, mh) = max;
    if sw == 0 || sh == 0 {
        return (0, 0);
    }
    if mw == 0 || mh == 0 || (sw <= mw && sh <= mh) {
        return (sw, sh);
    }
    let scale = (f64::from(mw) / f64::from(sw)).min(f64::from(mh) / f64::from(sh));
    let w = ((f64::from(sw) * scale).round() as u32).clamp(1, sw.min(mw));
    let h = ((f64::from(sh) * scale).round() as u32).clamp(1, sh.min(mh));
    (w, h)
}

/// Exact 1D box/area weights mapping `src_len` source samples to `dst_len`
/// destination samples (`1 <= dst_len <= src_len`), normalized so each
/// destination pixel's weights sum to exactly [`WEIGHT_SUM`].
struct AxisWeights {
    spans: Vec<(usize, usize, usize)>,
    weights: Vec<u32>,
}

impl AxisWeights {
    fn new(src_len: usize, dst_len: usize) -> Self {
        let mut spans = Vec::with_capacity(dst_len);
        let mut weights = Vec::with_capacity(src_len + dst_len);
        let ratio = src_len as f64 / dst_len as f64;
        let mut remainders: Vec<(usize, f64)> = Vec::new();
        for d in 0..dst_len {
            let start = d as f64 * ratio;
            let end = ((d + 1) as f64 * ratio).min(src_len as f64);
            let first = (start.floor() as usize).min(src_len - 1);
            let last = (end.ceil() as usize).clamp(first + 1, src_len);
            let span = (end - start).max(1e-9);
            let weight_start = weights.len();
            let mut sum = 0u32;
            remainders.clear();
            for s in first..last {
                let lo = (s as f64).max(start);
                let hi = ((s + 1) as f64).min(end);
                let exact = ((hi - lo).max(0.0) / span) * f64::from(WEIGHT_SUM);
                let base = exact.floor() as u32;
                sum += base;
                remainders.push((weights.len(), exact - f64::from(base)));
                weights.push(base);
            }
            let mut left = WEIGHT_SUM.saturating_sub(sum);
            if left > 0 {
                remainders.sort_by(|a, b| b.1.total_cmp(&a.1));
                for &(at, _) in &remainders {
                    if left == 0 {
                        break;
                    }
                    weights[at] += 1;
                    left -= 1;
                }
            }
            spans.push((first, weight_start, last - first));
        }
        Self { spans, weights }
    }

    fn cached(src_len: usize, dst_len: usize) -> Arc<Self> {
        static CACHE: Mutex<Recent<(usize, usize), Arc<AxisWeights>>> =
            Mutex::new(Recent::holding(KERNEL_CACHE_LIMIT));
        let key = (src_len, dst_len);
        if let Ok(mut entries) = CACHE.lock()
            && let Some(kept) = entries.get(&key)
        {
            return Arc::clone(kept);
        }
        let built = Arc::new(Self::new(src_len, dst_len));
        if let Ok(mut entries) = CACHE.lock() {
            if let Some(kept) = entries.get(&key) {
                return Arc::clone(kept);
            }
            entries.insert(key, Arc::clone(&built));
        }
        built
    }
}

/// Horizontally area-averages one RGBA source row into `dst` (16-bit linear
/// R, G, B and 16-bit linear A).
fn resample_row(src_row: &[u8], dst: &mut [[u16; 4]], x_kernel: &AxisWeights, decode: &[u16; 256]) {
    for (out, &(first, weight_start, count)) in dst.iter_mut().zip(&x_kernel.spans) {
        let mut r = WEIGHT_HALF;
        let mut g = WEIGHT_HALF;
        let mut b = WEIGHT_HALF;
        let mut a = WEIGHT_HALF;
        let taps = &x_kernel.weights[weight_start..weight_start + count];
        let pixels = &src_row[first * 4..(first + count) * 4];
        for (pixel, &weight) in pixels.as_chunks::<4>().0.iter().zip(taps) {
            r += u32::from(decode[usize::from(pixel[0])]) * weight;
            g += u32::from(decode[usize::from(pixel[1])]) * weight;
            b += u32::from(decode[usize::from(pixel[2])]) * weight;
            a += u32::from(u16::from(pixel[3]) * 257) * weight;
        }
        *out = [
            (r >> WEIGHT_SHIFT) as u16,
            (g >> WEIGHT_SHIFT) as u16,
            (b >> WEIGHT_SHIFT) as u16,
            (a >> WEIGHT_SHIFT) as u16,
        ];
    }
}

/// Resamples RGBA `pixels` (`src_w` × `src_h`) to BGRA (`dst_w` × `dst_h`,
/// where `1 <= dst <= src`) using a streaming linear-light area filter.
/// Returns `None` when dimensions are invalid or `pixels` does not match.
pub fn resample_bgra(
    pixels: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Option<Vec<u8>> {
    let (sw, sh, dw, dh) = (
        src_w as usize,
        src_h as usize,
        dst_w as usize,
        dst_h as usize,
    );
    let expected = sw.checked_mul(sh)?.checked_mul(4)?;
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || dw > sw || dh > sh || pixels.len() != expected {
        return None;
    }
    if dw == sw && dh == sh {
        let mut bgra = pixels.to_vec();
        for pixel in bgra.as_chunks_mut::<4>().0 {
            pixel.swap(0, 2);
        }
        return Some(bgra);
    }
    let decode = decode_table();
    let encode = encode_table();
    let x_kernel = AxisWeights::cached(sw, dw);
    let y_kernel = AxisWeights::cached(sh, dh);
    let src_stride = sw * 4;
    let dst_stride = dw * 4;
    let mut out = vec![0u8; dw.checked_mul(dh)?.checked_mul(4)?];
    // Because `dh <= sh`, consecutive destination rows share at most their
    // boundary source row (`last(dy) - 1 == first(dy + 1)`), so caching the
    // single most recently resampled source row computes every row once while
    // keeping working buffers inside L1 cache.
    let mut cached_y: Option<usize> = None;
    let mut cached_row = vec![[0u16; 4]; dw];
    let mut acc = vec![[0u32; 4]; dw];
    for (dy, &(first_y, weight_start, count_y)) in y_kernel.spans.iter().enumerate() {
        acc.fill([WEIGHT_HALF; 4]);
        let y_taps = &y_kernel.weights[weight_start..weight_start + count_y];
        for (offset, &wy) in y_taps.iter().enumerate() {
            let sy = first_y + offset;
            if cached_y != Some(sy) {
                let row_bytes = &pixels[sy * src_stride..(sy + 1) * src_stride];
                resample_row(row_bytes, &mut cached_row, &x_kernel, decode);
                cached_y = Some(sy);
            }
            for (sum, px) in acc.iter_mut().zip(&cached_row) {
                sum[0] += u32::from(px[0]) * wy;
                sum[1] += u32::from(px[1]) * wy;
                sum[2] += u32::from(px[2]) * wy;
                sum[3] += u32::from(px[3]) * wy;
            }
        }
        let dst_row = &mut out[dy * dst_stride..(dy + 1) * dst_stride];
        for (pixel, sum) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(&acc) {
            let r = (sum[0] >> WEIGHT_SHIFT) as usize;
            let g = (sum[1] >> WEIGHT_SHIFT) as usize;
            let b = (sum[2] >> WEIGHT_SHIFT) as usize;
            let a = sum[3] >> WEIGHT_SHIFT;
            pixel[0] = encode[b >> 2];
            pixel[1] = encode[g >> 2];
            pixel[2] = encode[r >> 2];
            pixel[3] = ((a + 128) / 257).min(255) as u8;
        }
    }
    Some(out)
}
