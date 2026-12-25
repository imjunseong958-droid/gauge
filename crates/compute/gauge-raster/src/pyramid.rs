//! Multi-resolution Dual Kawase blur and glow pyramids (`O(N)` bandwidth whatever the blur
//! radius) and SVD low-rank 2D PSF decomposition (`K ≈ Σ_{i=1}^k σ_i u_i v_i^T`, `k ∈ {1, 2, 3}`,
//! reducing a non-separable 2D optical bokeh convolution from `O(r^2)` to `O(k r)`), on the CPU.
//!
//! The schedules and PSFs here are the ones `gauge_gpu`'s `pyramid.wgsl` passes run with, and the
//! CPU passes take the same taps in the same order, so a picture drawn without a GPU matches one
//! drawn with it. All passes preserve DC energy (`Σ w_i = 1.0`) and premultiplied RGBA.

use rayon::prelude::*;

use crate::Image;

/// Parameters for physically-based multiscale anamorphic HDR optical bloom (`stylize.bloom@1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BloomSpec {
    /// Linear Rec.709 luminance threshold above which highlights emit bloom.
    pub threshold: f32,
    /// Soft-knee transition half-width around `threshold`.
    pub knee: f32,
    /// Additive bloom gain.
    pub intensity: f32,
    /// Base optical spread in working pixels.
    pub radius: f32,
    /// Multi-octave fractional-diffusion veiling-glare decay (`0..0.95`).
    pub scatter: f32,
    /// Horizontal anamorphic cinema lens streak factor (`0..1`).
    pub anamorphic: f32,
    /// Linear RGB chromatic bloom tint.
    pub tint: [f32; 3],
}

/// Shared octave count and anisotropic `(dx, dy)` Dual-Kawase offsets for [`BloomSpec`] on `w × h`.
/// Keeps per-level tap spacing near the Nyquist overlap limit (`delta <= 1.1`) so isolated HDR
/// specular glints bloom into smooth continuous halos without separated diamond-lattice artifacts.
pub fn bloom_schedule(radius: f32, anamorphic: f32, w: u32, h: u32) -> (usize, f32, f32) {
    if !radius.is_finite() || radius <= 0.25 || w < 2 || h < 2 {
        return (0, 0.0, 0.0);
    }
    let min_dim = w.min(h);
    let max_levels = (31 - min_dim.leading_zeros()).clamp(1, 7) as usize;
    let ideal = (radius.max(1.0).log2() + 0.5).round().max(1.0) as usize;
    let levels = ideal.clamp(2.min(max_levels), max_levels);
    let base_span = (1u32 << levels) as f32;
    let delta = (radius / base_span * 1.1).clamp(0.5, 1.1);
    let anam = anamorphic.clamp(0.0, 1.0);
    let dx = delta * (1.0 + 1.4 * anam);
    let dy = (delta * (1.0 - 0.55 * anam)).max(0.35);
    (levels, dx, dy)
}

/// Variance-matched Dual Kawase pyramid schedule `(levels, offset_delta)` targeting Gaussian
/// standard deviation `sigma` (in full-resolution pixels) on a `w × h` picture.
///
/// Matches `\sigma_{\text{eff}}^2 = \sum_{i=0}^{L-1} 4^i \cdot \frac{35}{6}\,\delta^2 = \sigma^2`,
/// yielding continuous offset `delta` without level-popping across animated blur radii.
pub fn kawase_schedule(sigma: f32, w: u32, h: u32) -> (usize, f32) {
    if !sigma.is_finite() || sigma <= 0.25 || w < 2 || h < 2 {
        return (0, 0.0);
    }
    let min_dim = w.min(h);
    let max_levels = (31 - min_dim.leading_zeros()).clamp(1, 7) as usize;
    let ideal = (0.5 * (1.0 + (18.0 / 35.0) * sigma * sigma).log2())
        .round()
        .clamp(1.0, max_levels as f32) as usize;
    let s2 = f64::from(sigma) * f64::from(sigma);
    let delta = if ideal == 1 {
        (s2 * 6.0 / 35.0).sqrt()
    } else {
        // Level 0 uses exact 1-tap bilinear down + up (`var = 0.5`), and inner levels `1..ideal`
        // run 5-tap down + 8-tap tent up (`var = (35/6) * delta^2 * (4^L - 4) / 3`).
        let pow4 = (1u64 << (2 * ideal)) as f64;
        ((s2 - 0.5).max(0.25) * 18.0 / (35.0 * (pow4 - 4.0))).sqrt()
    };
    (ideal, (delta as f32).clamp(0.35, 3.0))
}

/// Low-rank separable SVD approximation of a 2D optical PSF kernel:
/// `K ≈ Σ_{i=1}^k σ_i u_i v_i^T` (`k ∈ {1, 2, 3}`), normalized so the reconstructed 2D PSF sums
/// strictly to `1.0` (exact DC energy preservation and premultiplied alpha invariance).
#[derive(Clone, Debug)]
pub struct LowRankPsf {
    pub width: usize,
    pub height: usize,
    /// `(sigma_i, u_i (len height), v_i (len width))`
    pub components: Vec<(f32, Vec<f32>, Vec<f32>)>,
    /// Fraction of squared Frobenius norm captured by the rank-`k` truncation (`∈ [0, 1]`).
    pub energy_captured: f32,
}

impl LowRankPsf {
    /// Decompose a row-major `width × height` 2D PSF kernel into its optimal rank-`k` (`1..=3`)
    /// separable SVD representation using exact symmetric Jacobi eigendecomposition of `K^T K`
    /// (or `K K^T` when `height < width`), followed by exact DC energy normalization.
    pub fn decompose(kernel: &[f32], width: usize, height: usize, rank: usize) -> Option<Self> {
        if width == 0 || height == 0 || kernel.len() != width * height {
            return None;
        }
        let k = rank.clamp(1, 3).min(width).min(height);
        let total_energy: f64 = kernel.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        if total_energy <= 1e-18 {
            return None;
        }

        // Compute eigendecomposition of the smaller Gram matrix (`W×W` or `H×H`).
        let mut raw_components: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(k);
        let mut captured = 0.0f64;

        if width <= height {
            let mut gram = vec![0.0f64; width * width];
            for r in 0..height {
                let row = &kernel[r * width..(r + 1) * width];
                for i in 0..width {
                    let ri = f64::from(row[i]);
                    if ri == 0.0 {
                        continue;
                    }
                    for j in i..width {
                        gram[i * width + j] += ri * f64::from(row[j]);
                    }
                }
            }
            for i in 0..width {
                for j in 0..i {
                    gram[i * width + j] = gram[j * width + i];
                }
            }
            let (evals, evecs) = jacobi_symmetric_eigen(&mut gram, width);
            let mut order: Vec<usize> = (0..width).collect();
            order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
            for &idx in order.iter().take(k) {
                let lam = evals[idx];
                if lam <= 1e-16 * total_energy {
                    break;
                }
                let sigma = lam.sqrt();
                let v: Vec<f64> = (0..width).map(|r| evecs[r * width + idx]).collect();
                let mut u = vec![0.0f64; height];
                for y in 0..height {
                    let mut sum = 0.0f64;
                    let row = &kernel[y * width..(y + 1) * width];
                    for x in 0..width {
                        sum += f64::from(row[x]) * v[x];
                    }
                    u[y] = sum / sigma;
                }
                captured += lam;
                raw_components.push((sigma, u, v));
            }
        } else {
            let mut gram = vec![0.0f64; height * height];
            for i in 0..height {
                let row_i = &kernel[i * width..(i + 1) * width];
                for j in i..height {
                    let row_j = &kernel[j * width..(j + 1) * width];
                    let mut dot = 0.0f64;
                    for x in 0..width {
                        dot += f64::from(row_i[x]) * f64::from(row_j[x]);
                    }
                    gram[i * height + j] = dot;
                    gram[j * height + i] = dot;
                }
            }
            let (evals, evecs) = jacobi_symmetric_eigen(&mut gram, height);
            let mut order: Vec<usize> = (0..height).collect();
            order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
            for &idx in order.iter().take(k) {
                let lam = evals[idx];
                if lam <= 1e-16 * total_energy {
                    break;
                }
                let sigma = lam.sqrt();
                let u: Vec<f64> = (0..height).map(|r| evecs[r * height + idx]).collect();
                let mut v = vec![0.0f64; width];
                for x in 0..width {
                    let mut sum = 0.0f64;
                    for y in 0..height {
                        sum += f64::from(kernel[y * width + x]) * u[y];
                    }
                    v[x] = sum / sigma;
                }
                captured += lam;
                raw_components.push((sigma, u, v));
            }
        }

        if raw_components.is_empty() {
            return None;
        }

        // Normalize exact DC gain `Σ_i σ_i (Σ u_i)(Σ v_i) = 1.0` so constant images & premultiplied
        // alpha are invariant under low-rank convolution.
        let dc_gain: f64 = raw_components
            .iter()
            .map(|(s, u, v)| {
                let su: f64 = u.iter().sum();
                let sv: f64 = v.iter().sum();
                s * su * sv
            })
            .sum();
        let norm = if dc_gain.abs() > 1e-9 {
            1.0 / dc_gain
        } else {
            1.0
        };

        let components = raw_components
            .into_iter()
            .map(|(s, u, v)| {
                (
                    (s * norm) as f32,
                    u.into_iter().map(|x| x as f32).collect(),
                    v.into_iter().map(|x| x as f32).collect(),
                )
            })
            .collect();

        Some(Self {
            width,
            height,
            components,
            energy_captured: (captured / total_energy).clamp(0.0, 1.0) as f32,
        })
    }

    /// Reconstruct the dense `width × height` 2D kernel represented by this rank-`k` SVD.
    pub fn reconstruct(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.width * self.height];
        for (sigma, u, v) in &self.components {
            for y in 0..self.height {
                let su = sigma * u[y];
                for x in 0..self.width {
                    out[y * self.width + x] += su * v[x];
                }
            }
        }
        out
    }

    /// Exact DC sum of the reconstructed 2D PSF (`Σ_{x,y} K_hat(x, y)`).
    pub fn dc_sum(&self) -> f32 {
        self.components
            .iter()
            .map(|(s, u, v)| s * u.iter().sum::<f32>() * v.iter().sum::<f32>())
            .sum()
    }
}

/// Classical cyclic Jacobi eigendecomposition for a symmetric `n × n` matrix `a` (row-major).
/// Returns `(eigenvalues, eigenvectors)` where column `j` of `eigenvectors` is eigenvector `j`.
fn jacobi_symmetric_eigen(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let nrp = c * arp - s * arq;
                    let nrq = s * arp + c * arq;
                    a[r * n + p] = nrp;
                    a[p * n + r] = nrp;
                    a[r * n + q] = nrq;
                    a[q * n + r] = nrq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }
    }
    let evals = (0..n).map(|i| a[i * n + i]).collect();
    (evals, v)
}

/// Generate a normalized 2D regular polygonal aperture bokeh PSF (e.g. `blades = 6` hexagonal or
/// `blades = 8` octagonal cinema iris).
pub fn polygonal_bokeh_psf(radius: f32, blades: usize, angle_rad: f32) -> (Vec<f32>, usize, usize) {
    let r = radius.max(1.0);
    let n = blades.max(3) as f32;
    let bound = r.ceil() as usize + 1;
    let size = 2 * bound + 1;
    let mut k = vec![0.0f32; size * size];
    let mut sum = 0.0f64;
    let sector = std::f32::consts::TAU / n;
    let apothem = r * (sector * 0.5).cos();
    for y in 0..size {
        let dy = y as f32 - bound as f32;
        for x in 0..size {
            let dx = x as f32 - bound as f32;
            let mut max_proj = f32::NEG_INFINITY;
            for b in 0..blades.max(3) {
                let theta = angle_rad + b as f32 * sector;
                let proj = dx * theta.cos() + dy * theta.sin();
                max_proj = max_proj.max(proj);
            }
            let cov = (apothem - max_proj + 0.5).clamp(0.0, 1.0);
            if cov > 0.0 {
                k[y * size + x] = cov;
                sum += f64::from(cov);
            }
        }
    }
    if sum > 0.0 {
        let inv = (1.0 / sum) as f32;
        for v in &mut k {
            *v *= inv;
        }
    }
    (k, size, size)
}

// ------------------------------------------------------------------------- CPU passes

#[inline(always)]
fn load(img: &Image, x: i32, y: i32, repeat_edge: bool) -> [f32; 4] {
    let (w, h) = (img.w as i32, img.h as i32);
    let (ix, iy) = if repeat_edge {
        (x.clamp(0, w - 1), y.clamp(0, h - 1))
    } else if x < 0 || y < 0 || x >= w || y >= h {
        return [0.0; 4];
    } else {
        (x, y)
    };
    let at = (iy as usize * img.w + ix as usize) * 4;
    [img.px[at], img.px[at + 1], img.px[at + 2], img.px[at + 3]]
}

#[inline(always)]
fn sample(img: &Image, x: f32, y: f32, repeat_edge: bool) -> [f32; 4] {
    let mut fx = x - 0.5;
    let mut fy = y - 0.5;
    if repeat_edge {
        fx = fx.clamp(0.0, (img.w - 1) as f32);
        fy = fy.clamp(0.0, (img.h - 1) as f32);
    }
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let (ix, iy) = (x0 as i32, y0 as i32);
    let (w, h) = (img.w as i32, img.h as i32);
    if ix >= 0 && iy >= 0 && ix + 1 < w && iy + 1 < h {
        let px = &img.px;
        let stride = img.w * 4;
        let i00 = iy as usize * stride + ix as usize * 4;
        let i01 = i00 + 4;
        let i10 = i00 + stride;
        let i11 = i10 + 4;
        return std::array::from_fn(|k| {
            let a = px[i00 + k];
            let b = px[i01 + k];
            let c = px[i10 + k];
            let d = px[i11 + k];
            let top = a + (b - a) * tx;
            let bot = c + (d - c) * tx;
            top + (bot - top) * ty
        });
    }
    let a = load(img, ix, iy, repeat_edge);
    let b = load(img, ix + 1, iy, repeat_edge);
    let c = load(img, ix, iy + 1, repeat_edge);
    let d = load(img, ix + 1, iy + 1, repeat_edge);
    std::array::from_fn(|k| {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bot = c[k] + (d[k] - c[k]) * tx;
        top + (bot - top) * ty
    })
}

/// Minimum pixel count before fanning a pyramid pass out across Rayon threads, avoiding
/// cross-core synchronization overhead on small mip levels.
const PYRAMID_PAR_MIN_PIXELS: usize = 32_768;

/// Process `px` (`dw × dh` RGBA f32) row-by-row, parallelizing coarse row bands only when the
/// buffer is large enough to amortize Rayon synchronization.
fn for_each_row_band<F>(px: &mut [f32], dw: usize, dh: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync + Send,
{
    let row_stride = dw * 4;
    if dw * dh < PYRAMID_PAR_MIN_PIXELS {
        for (y, row) in px.chunks_exact_mut(row_stride).enumerate() {
            f(y, row);
        }
    } else {
        let rows_per_band = (dh / 64).clamp(4, 32);
        let band_stride = row_stride * rows_per_band;
        px.par_chunks_mut(band_stride)
            .enumerate()
            .for_each(|(band_idx, band)| {
                let y0 = band_idx * rows_per_band;
                for (dy, row) in band.chunks_exact_mut(row_stride).enumerate() {
                    f(y0 + dy, row);
                }
            });
    }
}

/// `img` blurred by a Dual Kawase pyramid towards a Gaussian of standard deviation `sigma`
/// ([`kawase_schedule`]), edge pixels repeated outside or transparent; `gauge_gpu`'s
/// `Frame::dual_kawase_blur` takes the same taps.
pub fn dual_kawase_blur(img: &Image, sigma: f32, repeat_edge: bool) -> Image {
    let (levels, delta) = kawase_schedule(sigma, img.w as u32, img.h as u32);
    if levels == 0 {
        return img.clone();
    }
    let mut sizes = Vec::with_capacity(levels + 1);
    sizes.push((img.w, img.h));
    let mut cur = img.clone();
    for level in 0..levels {
        let (sw, sh) = (cur.w, cur.h);
        let (dw, dh) = ((sw / 2).max(1), (sh / 2).max(1));
        sizes.push((dw, dh));
        let (sx, sy) = (sw as f32 / dw as f32, sh as f32 / dh as f32);
        let mut next = Image::new(dw, dh);
        let fast_bilinear = levels >= 2 && level == 0;
        for_each_row_band(&mut next.px, dw, dh, |y, row| {
            let v = (y as f32 + 0.5) * sy;
            for x in 0..dw {
                let u = (x as f32 + 0.5) * sx;
                let at = x * 4;
                if fast_bilinear {
                    let s = sample(&cur, u, v, repeat_edge);
                    row[at..at + 4].copy_from_slice(&s);
                } else {
                    let c = sample(&cur, u, v, repeat_edge);
                    let d0 = sample(&cur, u - delta, v - delta, repeat_edge);
                    let d1 = sample(&cur, u + delta, v - delta, repeat_edge);
                    let d2 = sample(&cur, u - delta, v + delta, repeat_edge);
                    let d3 = sample(&cur, u + delta, v + delta, repeat_edge);
                    for k in 0..4 {
                        row[at + k] = c[k] * 0.5 + (d0[k] + d1[k] + d2[k] + d3[k]) * 0.125;
                    }
                }
            }
        });
        cur = next;
    }
    for level in (0..levels).rev() {
        let (sw, sh) = (cur.w, cur.h);
        let (dw, dh) = sizes[level];
        let (sx, sy) = (sw as f32 / dw as f32, sh as f32 / dh as f32);
        let mut next = Image::new(dw, dh);
        let fast_bilinear = levels >= 2 && level == 0;
        for_each_row_band(&mut next.px, dw, dh, |y, row| {
            let v = (y as f32 + 0.5) * sy;
            for x in 0..dw {
                let u = (x as f32 + 0.5) * sx;
                let at = x * 4;
                if fast_bilinear {
                    let s = sample(&cur, u, v, repeat_edge);
                    row[at..at + 4].copy_from_slice(&s);
                } else {
                    let a0 = sample(&cur, u - 2.0 * delta, v, repeat_edge);
                    let a1 = sample(&cur, u + 2.0 * delta, v, repeat_edge);
                    let a2 = sample(&cur, u, v - 2.0 * delta, repeat_edge);
                    let a3 = sample(&cur, u, v + 2.0 * delta, repeat_edge);
                    let d0 = sample(&cur, u - delta, v - delta, repeat_edge);
                    let d1 = sample(&cur, u + delta, v - delta, repeat_edge);
                    let d2 = sample(&cur, u - delta, v + delta, repeat_edge);
                    let d3 = sample(&cur, u + delta, v + delta, repeat_edge);
                    for k in 0..4 {
                        row[at + k] = (a0[k] + a1[k] + a2[k] + a3[k]) * (1.0 / 12.0)
                            + (d0[k] + d1[k] + d2[k] + d3[k]) * (1.0 / 6.0);
                    }
                }
            }
        });
        cur = next;
    }
    cur
}

/// `img` convolved with the separable components of `psf`, edge pixels repeated outside or
/// transparent; `gauge_gpu`'s `Frame::convolve_low_rank_psf` takes the same taps.
pub fn convolve_low_rank_psf(img: &Image, psf: &LowRankPsf, repeat_edge: bool) -> Image {
    let (w, h) = (img.w, img.h);
    let mut out = Image::new(w, h);
    let rx = (psf.width / 2) as i32;
    let ry = (psf.height / 2) as i32;
    let mut horiz = Image::new(w, h);
    for (sigma, u_vec, v_vec) in &psf.components {
        for_each_row_band(&mut horiz.px, w, h, |y, row| {
            for x in 0..w {
                let mut acc = [0.0f32; 4];
                for (k, &wt) in v_vec.iter().enumerate() {
                    if wt != 0.0 {
                        let p = load(img, x as i32 + k as i32 - rx, y as i32, repeat_edge);
                        for c in 0..4 {
                            acc[c] += p[c] * wt;
                        }
                    }
                }
                let at = x * 4;
                row[at..at + 4].copy_from_slice(&acc);
            }
        });
        for_each_row_band(&mut out.px, w, h, |y, row| {
            for x in 0..w {
                let mut acc = [0.0f32; 4];
                for (k, &wt) in u_vec.iter().enumerate() {
                    if wt != 0.0 {
                        let p = load(&horiz, x as i32, y as i32 + k as i32 - ry, repeat_edge);
                        for c in 0..4 {
                            acc[c] += p[c] * wt;
                        }
                    }
                }
                let at = x * 4;
                for c in 0..4 {
                    row[at + c] += acc[c] * sigma;
                }
            }
        });
    }
    out
}

/// `img` with the glow of its highlights added ([`BloomSpec`]); `gauge_gpu`'s
/// `Frame::anamorphic_bloom` takes the same taps.
pub fn anamorphic_bloom(img: &Image, spec: BloomSpec) -> Image {
    let (levels, dx, dy) = bloom_schedule(spec.radius, spec.anamorphic, img.w as u32, img.h as u32);
    if spec.intensity <= 0.0 || levels == 0 {
        return img.clone();
    }
    let (w, h) = (img.w, img.h);
    let threshold = spec.threshold.max(0.0);
    let knee = spec.knee.max(1e-4);

    // Stage 1: soft-knee linear HDR luminance extraction.
    let mut extracted = Image::new(w, h);
    let full_row = w * 4;
    for_each_row_band(&mut extracted.px, w, h, |y, dst_row| {
        let src_row = &img.px[y * full_row..(y + 1) * full_row];
        for (src_px, dst_px) in src_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst_row.as_chunks_mut::<4>().0.iter_mut())
        {
            if src_px[3] <= 1e-6 {
                continue;
            }
            let inv_a = 1.0 / src_px[3];
            let luma = (0.2126 * src_px[0] * inv_a
                + 0.7152 * src_px[1] * inv_a
                + 0.0722 * src_px[2] * inv_a)
                .max(0.0);
            let soft = (luma - threshold + knee).clamp(0.0, 2.0 * knee);
            let contrib = (luma - threshold).max(0.0) + (soft * soft) / (4.0 * knee);
            let scale = if luma > 1e-6 { contrib / luma } else { 0.0 };
            dst_px[0] = src_px[0] * scale;
            dst_px[1] = src_px[1] * scale;
            dst_px[2] = src_px[2] * scale;
            dst_px[3] = src_px[3] * scale.min(1.0);
        }
    });

    let karis_w = |c: [f32; 4]| -> f32 {
        let luma = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0);
        1.0 / (1.0 + luma)
    };

    // Stage 2 & 3: anisotropic Dual-Kawase downsample chain with Karis weighting on mip 0.
    let mut mips: Vec<Image> = Vec::with_capacity(levels);
    for level in 0..levels {
        let src = if level == 0 {
            &extracted
        } else {
            &mips[level - 1]
        };
        let (sw, sh) = (src.w, src.h);
        let (dw, dh) = ((sw / 2).max(1), (sh / 2).max(1));
        let (sx, sy) = (sw as f32 / dw as f32, sh as f32 / dh as f32);
        let mut next = Image::new(dw, dh);
        let use_karis = level == 0;
        for_each_row_band(&mut next.px, dw, dh, |y, row| {
            let v = (y as f32 + 0.5) * sy;
            for x in 0..dw {
                let u = (x as f32 + 0.5) * sx;
                let s0 = sample(src, u, v, false);
                let s1 = sample(src, u - dx, v - dy, false);
                let s2 = sample(src, u + dx, v - dy, false);
                let s3 = sample(src, u - dx, v + dy, false);
                let s4 = sample(src, u + dx, v + dy, false);
                let at = x * 4;
                if use_karis {
                    let w0 = 0.5 * karis_w(s0);
                    let w1 = 0.125 * karis_w(s1);
                    let w2 = 0.125 * karis_w(s2);
                    let w3 = 0.125 * karis_w(s3);
                    let w4 = 0.125 * karis_w(s4);
                    let inv = 1.0 / (w0 + w1 + w2 + w3 + w4).max(1e-6);
                    for k in 0..4 {
                        row[at + k] =
                            (s0[k] * w0 + s1[k] * w1 + s2[k] * w2 + s3[k] * w3 + s4[k] * w4) * inv;
                    }
                } else {
                    for k in 0..4 {
                        row[at + k] = s0[k] * 0.5 + (s1[k] + s2[k] + s3[k] + s4[k]) * 0.125;
                    }
                }
            }
        });
        mips.push(next);
    }

    let kawase_up_aniso =
        |src: &Image, dw: usize, dh: usize, prev: &Image, scatter: f32| -> Image {
            let (sx, sy) = (src.w as f32 / dw as f32, src.h as f32 / dh as f32);
            let mut next = Image::new(dw, dh);
            let row_stride = dw * 4;
            let inv_scale = 1.0 / (1.0 + scatter);
            for_each_row_band(&mut next.px, dw, dh, |y, row| {
                let v = (y as f32 + 0.5) * sy;
                let prev_row = &prev.px[y * row_stride..(y + 1) * row_stride];
                for x in 0..dw {
                    let u = (x as f32 + 0.5) * sx;
                    let a0 = sample(src, u - 2.0 * dx, v, false);
                    let a1 = sample(src, u + 2.0 * dx, v, false);
                    let a2 = sample(src, u, v - 2.0 * dy, false);
                    let a3 = sample(src, u, v + 2.0 * dy, false);
                    let d0 = sample(src, u - dx, v - dy, false);
                    let d1 = sample(src, u + dx, v - dy, false);
                    let d2 = sample(src, u - dx, v + dy, false);
                    let d3 = sample(src, u + dx, v + dy, false);
                    let at = x * 4;
                    for k in 0..4 {
                        let acc = (a0[k] + a1[k] + a2[k] + a3[k]) * (1.0 / 12.0)
                            + (d0[k] + d1[k] + d2[k] + d3[k]) * (1.0 / 6.0);
                        row[at + k] = (prev_row[at + k] + acc * scatter) * inv_scale;
                    }
                }
            });
            next
        };

    // Stage 4: progressive scatter-blended fractional-diffusion upsample chain.
    let scatter = spec.scatter.clamp(0.0, 0.95);
    let Some(mut cur) = mips.pop() else {
        return img.clone();
    };
    while let Some(down_lvl) = mips.pop() {
        cur = kawase_up_aniso(&cur, down_lvl.w, down_lvl.h, &down_lvl, scatter);
    }

    // Stage 5 (fused with final upsample to full resolution): avoids allocating a full-res
    // intermediate `glow_full` buffer and eliminates an extra full-frame memory pass.
    // Reuse `extracted`'s already-faulted full-resolution allocation for `out`!
    let mut out = extracted;
    let (sx, sy) = (cur.w as f32 / w as f32, cur.h as f32 / h as f32);
    let intensity = spec.intensity;
    let tint = spec.tint;
    let peak_tint = tint[0].max(tint[1]).max(tint[2]);
    let gain = [
        intensity * tint[0],
        intensity * tint[1],
        intensity * tint[2],
        intensity * peak_tint,
    ];
    for_each_row_band(&mut out.px, w, h, |y, dst_row| {
        let v = (y as f32 + 0.5) * sy;
        let base_row = &img.px[y * full_row..(y + 1) * full_row];
        for x in 0..w {
            let u = (x as f32 + 0.5) * sx;
            let a0 = sample(&cur, u - 2.0 * dx, v, false);
            let a1 = sample(&cur, u + 2.0 * dx, v, false);
            let a2 = sample(&cur, u, v - 2.0 * dy, false);
            let a3 = sample(&cur, u, v + 2.0 * dy, false);
            let d0 = sample(&cur, u - dx, v - dy, false);
            let d1 = sample(&cur, u + dx, v - dy, false);
            let d2 = sample(&cur, u - dx, v + dy, false);
            let d3 = sample(&cur, u + dx, v + dy, false);
            let at = x * 4;
            let g0 = (a0[0] + a1[0] + a2[0] + a3[0]) * (1.0 / 12.0)
                + (d0[0] + d1[0] + d2[0] + d3[0]) * (1.0 / 6.0);
            let g1 = (a0[1] + a1[1] + a2[1] + a3[1]) * (1.0 / 12.0)
                + (d0[1] + d1[1] + d2[1] + d3[1]) * (1.0 / 6.0);
            let g2 = (a0[2] + a1[2] + a2[2] + a3[2]) * (1.0 / 12.0)
                + (d0[2] + d1[2] + d2[2] + d3[2]) * (1.0 / 6.0);
            let g3 = (a0[3] + a1[3] + a2[3] + a3[3]) * (1.0 / 12.0)
                + (d0[3] + d1[3] + d2[3] + d3[3]) * (1.0 / 6.0);
            dst_row[at] = base_row[at] + g0 * gain[0];
            dst_row[at + 1] = base_row[at + 1] + g1 * gain[1];
            dst_row[at + 2] = base_row[at + 2] + g2 * gain[2];
            dst_row[at + 3] =
                (base_row[at + 3] + g3 * gain[3] * (1.0 - base_row[at + 3])).clamp(0.0, 1.0);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash_noise;

    fn picture(w: usize, h: usize, seed: u32) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let n = |k: u32| hash_noise(x as u32, y as u32, seed * 8 + k);
                let a = 0.2 + 0.8 * n(3);
                let i = (y * w + x) * 4;
                img.px[i..i + 4].copy_from_slice(&[3.0 * n(0) * a, n(1) * a, 0.5 * n(2) * a, a]);
            }
        }
        img
    }

    /// FNV-1a over the bits of `values`.
    fn digest(values: impl IntoIterator<Item = f32>) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in values {
            for b in v.to_bits().to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    /// The passes give, bit for bit, what gauge-compose's CPU copies gave before they were
    /// replaced by these (a picture drawn without a GPU stays the picture it was, and the GPU
    /// passes are checked against these). The inputs use no `sin`/`cos`, whose last bit differs
    /// between platforms' maths libraries.
    #[test]
    fn the_passes_give_what_the_compositor_drew_before() {
        let img = picture(160, 120, 77);
        for (sigma, repeat_edge, want) in [
            (3.0f32, true, 0x1a16_160c_12ac_31b3u64),
            (12.0, false, 0xfdfc_1515_8f78_9386),
            (40.0, true, 0x718d_a15d_f1c4_b1d7),
        ] {
            let out = dual_kawase_blur(&img, sigma, repeat_edge);
            assert_eq!(digest(out.px), want, "kawase sigma={sigma} {repeat_edge}");
        }
        // Square, as every kernel the compositor decomposes is: its copy always diagonalised
        // the width's Gram matrix, where this one takes the smaller of the two.
        let kernel: Vec<f32> = (0..9u32 * 9)
            .map(|i| hash_noise(i % 9, i / 9, 3) + 0.05)
            .collect();
        let Some(psf) = LowRankPsf::decompose(&kernel, 9, 9, 3) else {
            panic!("a 9 × 9 kernel decomposes");
        };
        let components = psf.components.iter().flat_map(|(s, u, v)| {
            std::iter::once(*s)
                .chain(u.iter().copied())
                .chain(v.iter().copied())
        });
        assert_eq!(digest(components), 0x271b_ed7a_3d1e_fd42);
        for (repeat_edge, want) in [
            (true, 0x0a65_0dfc_3f37_9a61u64),
            (false, 0x3b4a_618e_b957_3c4c),
        ] {
            let out = convolve_low_rank_psf(&img, &psf, repeat_edge);
            assert_eq!(digest(out.px), want, "psf {repeat_edge}");
        }
        let spec = BloomSpec {
            threshold: 0.6,
            knee: 0.3,
            intensity: 0.9,
            radius: 20.0,
            scatter: 0.5,
            anamorphic: 0.4,
            tint: [1.0, 0.9, 0.7],
        };
        assert_eq!(
            digest(anamorphic_bloom(&img, spec).px),
            0x19f5_731c_83d4_a37f
        );
    }
}
