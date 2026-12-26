//! Camera sensor fingerprint measurement and closed-form L5 CG-to-footage matcher.
//!
//! Inspired by `unrender`'s L5 camera-development matching (`fit/sensor.py`), restructured
//! for zero-manual-annotation video editing using three first-principles formulations:
//!
//! 1. **Automatic flat-patch multiscale noise & exact $2\times 2$ Gaussian-ACF inversion**:
//!    Tiles the frame into $16\times 16$ blocks, excludes clipped highlights/blacks, selects the
//!    flattest blocks via smoothed structure-tensor trace, removes smooth illumination gradients
//!    with an exact per-block bilinear plane fit $a + bx + cy + dxy$, and computes high-frequency
//!    Immerkaer (1996) noise ($\frac{1}{6}\|M * I\|$), midband ($1\text{--}4\text{ px}$) noise,
//!    and the $2\times 2$-decimated variance ratio $r_{2/1} = \sigma_{2\times 2}/\sigma_{1\times 1}$.
//!    For an isotropic Gaussian-correlated grain field of correlation length $\ell$, the exact
//!    identity $r_{2/1} = \frac{1 + e^{-1/(2\ell^2)}}{2}$ inverts analytically to
//!    $\ell = (-2\ln(2 r_{2/1} - 1))^{-1/2}$.
//! 2. **Quantum-optics heteroscedastic Poisson–Gaussian Noise Level Function (NLF)**:
//!    Fits $\sigma^2(u) = \sigma_{\text{read}}^2 + \alpha_{\text{shot}} u$ ($u \in [0,1]$) via
//!    IRLS Huber regression with exact 2-variable KKT projection onto $\mathbb{R}_{\ge 0}^2$,
//!    characterizing tonal noise across shadows, midtones, and highlights for `grade.film_grain`.
//! 3. **Exact chroma-to-luma variance-ratio bijection & Fourier-optics Gaussian PSF semigroup**:
//!    Inverts the grain chroma-saturation mixing law analytically from
//!    $\rho = \sigma_{R-B}/\sigma_Y$, and extracts automatic ISO 12233 slanted-edge 10–90% PSF
//!    width ($\sigma_{\text{PSF}} = w_{10\text{--}90} / (2\sqrt{2}\,\text{erf}^{-1}(0.8))$) and
//!    bright/dark halo overshoot to drive `kernel.fx@1` `op=blur` ($\sigma_{\text{add}} =
//!    \sqrt{\max(0, \sigma_{\text{dst}}^2 - \sigma_{\text{src}}^2)}$) or `op=unsharp`.

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

/// Exact Gaussian CDF 10%–90% rise width ratio: `2 * sqrt(2) * erfinv(0.8) = 2 * Phi^{-1}(0.9)`.
const GAUSS_W10_90_PER_SIGMA: f64 = 2.563_103_131_089_201;
/// Sum of squared Rec.709 luma weights minus 1/3: `0.2126² + 0.7152² + 0.0722² - 1/3`.
const REC709_W2_MINUS_THIRD: f64 = 0.2126 * 0.2126 + 0.7152 * 0.7152 + 0.0722 * 0.0722 - 1.0 / 3.0;
/// `1 / sqrt(12)`: exact standard deviation of `Uniform(-0.5, 0.5)`.
const UNIFORM_UNIT_SIGMA: f64 = 0.288_675_134_594_812_9;
/// Cubic Hermite fade (`3t^2 - 2t^3`) 2D value-noise std: `26 / (35 * sqrt(12))`
/// matching `grade.film_grain` for smooth fractional grain sizes `s > 1`.
const VALUE_NOISE_SMOOTH_SIGMA: f64 = 26.0 / 35.0 * UNIFORM_UNIT_SIGMA;
/// Minimum Gaussian blur sigma (`boxes_for_gauss` rounds to `[0, 0, 0]` below `sqrt(1/3)`).
const MIN_EFFECTIVE_GAUSS_SIGMA: f64 = 0.58;
/// Immerkaer (1996) 3×3 Laplacian-difference kernel L2 norm: `sqrt(1+4+1 + 4+16+4 + 1+4+1) = 6`.
const IMMERKAER_L2_NORM: f64 = 6.0;
/// Analysis block size (pixels) for automatic flat-patch selection.
const BLOCK_SIZE: usize = 16;

/// Heteroscedastic Poisson–Gaussian Noise Level Function: `var(u) = read² + shot² * u`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NoiseLevelFunction {
    /// Signal-independent readout noise floor std (8-bit sRGB codes).
    pub read_sigma_u8: f64,
    /// Signal-dependent photon shot-noise equivalent std at full scale `u = 1` (8-bit sRGB codes).
    pub shot_gain_u8: f64,
    /// Measured/predicted noise std in `[shadows, midtones, highlights]` (8-bit sRGB codes).
    pub zone_sigma_u8: [f64; 3],
    /// Coefficient of determination of the non-negative linear variance fit (`0..=1`).
    pub fit_r2: f64,
}

/// Automatically detected ISO 12233-style slanted-edge optical PSF & sharpening profile.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EdgeProfile {
    /// Median 10%–90% normal edge transition width in pixels.
    pub width_10_90_px: f64,
    /// Equivalent optical Gaussian PSF standard deviation (`width_10_90_px / 2.5631`).
    pub psf_sigma_px: f64,
    /// Halo overshoot ratio (fraction of step contrast; `0` for pure optical blur, `> 0` for ISP sharpening).
    pub overshoot_ratio: f64,
    /// Number of coherent isolated edges aggregated.
    pub edge_count: usize,
}

/// Complete camera/sensor fingerprint extracted automatically from one frame (zero manual boxes).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SensorFingerprint {
    pub width: usize,
    pub height: usize,
    pub flat_blocks: usize,
    /// High-frequency luma noise std (8-bit sRGB codes, Immerkaer/detrended).
    pub luma_highpass_u8: f64,
    /// Mid-band (1–4 px) luma noise std (8-bit sRGB codes).
    pub luma_midband_u8: f64,
    /// High-frequency R−B chroma noise std (8-bit sRGB codes).
    pub chroma_rb_highpass_u8: f64,
    /// Dimensionless chroma-to-luma noise ratio `rho = sigma(R-B) / sigma(Y)`.
    pub chroma_luma_ratio: f64,
    /// $2\times 2$ box-decimated to full-res noise ratio `r_{2/1} = sigma_{2x2} / sigma_{1x1}`.
    pub decimation_ratio: f64,
    /// Analytically inverted Gaussian-ACF grain correlation length $\ell$ (pixels).
    pub correlation_length_px: f64,
    pub nlf: NoiseLevelFunction,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge: Option<EdgeProfile>,
}

/// Closed-form L5 sensor & optical match solution (`source` clip matched to `target` footage).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SensorMatchSolution {
    pub source: SensorFingerprint,
    pub target: SensorFingerprint,
    /// Additional optical Gaussian PSF $\sigma$ (px) via semigroup law $\sqrt{\max(0, \sigma_{\text{dst}}^2 - \sigma_{\text{src}}^2)}$.
    pub add_blur_sigma_px: f64,
    /// Recommended unsharp mask amount in percent (`0` when no sharpening needed; emitted as `p0 = amount / 100`).
    pub add_unsharp_amount: f64,
    /// Recommended unsharp mask radius/sigma in pixels (`p1` on `kernel.fx@1 op=unsharp`).
    pub add_unsharp_radius: f64,
    /// Calibrated film grain intensity (`0` when target is cleaner than source; emitted as `p0 = clamp(grain_intensity * 0.25, 0, 1)` on `grade.film_grain`).
    pub grain_intensity: f64,
    /// Calibrated film grain cell size in pixels (`p1` on `grade.film_grain`).
    pub grain_size: f64,
    /// Analytically inverted grain chroma saturation (mapped to `p2 = 1 - sat` monochrome on `grade.film_grain`).
    pub grain_saturation: f64,
    /// Relative tonal weights `[shadows, midtones, highlights]` from target Poisson–Gaussian NLF.
    pub grain_tones: [f64; 3],
    /// Ready-to-stage Gauge edit script applying the matched optical & grain stack to `clip`.
    pub script: String,
}

fn round4(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    ((v * 10_000.0).round() / 10_000.0) + 0.0
}

fn round3(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    ((v * 1_000.0).round() / 1_000.0) + 0.0
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let m = s.len() / 2;
    if s.len() % 2 == 1 {
        s[m]
    } else {
        0.5 * (s[m - 1] + s[m])
    }
}

/// Invert the grain chroma-to-luma variance-ratio bijection:
/// $\rho^2(s) = \frac{2 s^2}{1/3 + s^2 (\sum w_k^2 - 1/3)}$.
pub fn invert_grain_saturation(chroma_luma_ratio: f64) -> f64 {
    if !chroma_luma_ratio.is_finite() || chroma_luma_ratio <= 0.02 {
        return 0.0;
    }
    let rho2 = chroma_luma_ratio * chroma_luma_ratio;
    let denom = 2.0 - rho2 * REC709_W2_MINUS_THIRD;
    if denom <= 0.05 {
        return 2.5;
    }
    ((rho2 / 3.0) / denom).sqrt().clamp(0.0, 2.5)
}

/// Analytical Gaussian-ACF correlation length $\ell$ from $2\times 2$-decimated std ratio
/// $r_{2/1} = \frac{1 + e^{-1/(2\ell^2)}}{2}$.
pub fn invert_correlation_length(decimation_ratio: f64) -> f64 {
    if !decimation_ratio.is_finite() {
        return 0.0;
    }
    let q = (2.0 * decimation_ratio - 1.0).clamp(0.0, 0.995);
    if q <= 0.02 {
        return 0.0;
    }
    (-1.0 / (2.0 * q.ln())).sqrt().clamp(0.0, 8.0)
}

/// Separable box/Gaussian 3-pass smoothing on a 2D `f64` plane (clamped borders).
fn blur_plane(src: &[f64], w: usize, h: usize, sigma: f64) -> Vec<f64> {
    if sigma < 0.25 || w < 3 || h < 3 {
        return src.to_vec();
    }
    let radius = (sigma * 2.5).ceil() as isize;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut ksum = 0.0;
    for d in -radius..=radius {
        let v = (-(d * d) as f64 * inv_2s2).exp();
        kernel.push(v);
        ksum += v;
    }
    for v in &mut kernel {
        *v /= ksum;
    }

    let mut tmp = vec![0.0_f64; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0;
            for (ki, d) in (-radius..=radius).enumerate() {
                let sx = (x as isize + d).clamp(0, w as isize - 1) as usize;
                acc += src[row + sx] * kernel[ki];
            }
            tmp[row + x] = acc;
        }
    }
    let mut out = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0;
            for (ki, d) in (-radius..=radius).enumerate() {
                let sy = (y as isize + d).clamp(0, h as isize - 1) as usize;
                acc += tmp[sy * w + x] * kernel[ki];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

/// Remove the exact least-squares bilinear plane `a + b*x + c*y + d*x*y` on a block of size `n x n`.
/// Centered coordinates `u, v in [-(n-1)/2, +(n-1)/2]` make `{1, u, v, u*v}` mutually orthogonal!
fn bilinear_detrend_block(block: &[f64], n: usize) -> Vec<f64> {
    if n == 0 || block.len() < n * n {
        return Vec::new();
    }
    let nf = n as f64;
    let half = 0.5 * (nf - 1.0);
    let mut s1 = 0.0;
    let mut su = 0.0;
    let mut sv = 0.0;
    let mut suv = 0.0;
    let mut d_u = 0.0;
    let mut d_uv = 0.0;
    for y in 0..n {
        let v = y as f64 - half;
        for x in 0..n {
            let u = x as f64 - half;
            let val = block[y * n + x];
            s1 += val;
            su += val * u;
            sv += val * v;
            suv += val * u * v;
            d_u += u * u;
            d_uv += (u * u) * (v * v);
        }
    }
    let a = s1 / (nf * nf);
    let b = if d_u > 0.0 { su / d_u } else { 0.0 };
    let c = if d_u > 0.0 { sv / d_u } else { 0.0 };
    let d = if d_uv > 0.0 { suv / d_uv } else { 0.0 };

    let mut res = Vec::with_capacity(n * n);
    for y in 0..n {
        let v = y as f64 - half;
        for x in 0..n {
            let u = x as f64 - half;
            res.push(block[y * n + x] - (a + b * u + c * v + d * u * v));
        }
    }
    res
}

fn immerkaer_sigma(block: &[f64], n: usize) -> f64 {
    if n < 3 {
        return 0.0;
    }
    let mut sum2 = 0.0;
    let mut count = 0usize;
    for y in 1..(n - 1) {
        for x in 1..(n - 1) {
            let m = 4.0 * block[y * n + x]
                - 2.0
                    * (block[(y - 1) * n + x]
                        + block[(y + 1) * n + x]
                        + block[y * n + (x - 1)]
                        + block[y * n + (x + 1)])
                + (block[(y - 1) * n + (x - 1)]
                    + block[(y - 1) * n + (x + 1)]
                    + block[(y + 1) * n + (x - 1)]
                    + block[(y + 1) * n + (x + 1)]);
            sum2 += m * m;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    (sum2 / count as f64).sqrt() / IMMERKAER_L2_NORM
}

/// Non-negative 2-variable Huber IRLS regression for Poisson–Gaussian NLF:
/// `min_{c0 >= 0, c1 >= 0} sum_i rho_H(v_i - (c0 + c1 * u_i))` with exact KKT projection.
fn fit_poisson_gaussian_nlf(samples: &[(f64, f64)]) -> NoiseLevelFunction {
    if samples.is_empty() {
        return NoiseLevelFunction {
            read_sigma_u8: 0.0,
            shot_gain_u8: 0.0,
            zone_sigma_u8: [0.0; 3],
            fit_r2: 0.0,
        };
    }

    let mut weights = vec![1.0_f64; samples.len()];
    let mut c0 = 0.0_f64;
    let mut c1 = 0.0_f64;

    let solve_nnls_2 = |w: &[f64]| -> (f64, f64) {
        let mut s_w = 0.0;
        let mut s_wu = 0.0;
        let mut s_wuu = 0.0;
        let mut s_wv = 0.0;
        let mut s_wuv = 0.0;
        for (&(u, v), &wi) in samples.iter().zip(w) {
            s_w += wi;
            s_wu += wi * u;
            s_wuu += wi * u * u;
            s_wv += wi * v;
            s_wuv += wi * u * v;
        }
        let loss = |a: f64, b: f64| -> f64 {
            samples
                .iter()
                .zip(w)
                .map(|(&(u, v), &wi)| {
                    let r = v - (a + b * u);
                    wi * r * r
                })
                .sum()
        };
        let mut candidates = vec![(0.0, 0.0)];
        if s_w > 1e-12 {
            candidates.push(((s_wv / s_w).max(0.0), 0.0));
        }
        if s_wuu > 1e-12 {
            candidates.push((0.0, (s_wuv / s_wuu).max(0.0)));
        }
        let det = s_w * s_wuu - s_wu * s_wu;
        if det > 1e-12 {
            let a = (s_wuu * s_wv - s_wu * s_wuv) / det;
            let b = (s_w * s_wuv - s_wu * s_wv) / det;
            if a >= 0.0 && b >= 0.0 {
                candidates.push((a, b));
            }
        }
        candidates
            .into_iter()
            .min_by(|&(a1, b1), &(a2, b2)| loss(a1, b1).total_cmp(&loss(a2, b2)))
            .unwrap_or((0.0, 0.0))
    };

    for _ in 0..6 {
        let (a, b) = solve_nnls_2(&weights);
        c0 = a;
        c1 = b;
        let res: Vec<f64> = samples
            .iter()
            .map(|&(u, v)| (v - (c0 + c1 * u)).abs())
            .collect();
        let scale = (median_f64(&res) * 1.4826).max(0.25);
        let delta = 1.345 * scale;
        for (wi, &ri) in weights.iter_mut().zip(&res) {
            *wi = if ri <= delta { 1.0 } else { delta / ri };
        }
    }

    let mean_v = samples.iter().map(|&(_, v)| v).sum::<f64>() / samples.len() as f64;
    let ss_tot: f64 = samples.iter().map(|&(_, v)| (v - mean_v).powi(2)).sum();
    let ss_res: f64 = samples
        .iter()
        .map(|&(u, v)| (v - (c0 + c1 * u)).powi(2))
        .sum();
    let r2 = if ss_tot > 1e-9 {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let mut zone_vals: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for &(u, v) in samples {
        let z = if u < 0.33 {
            0
        } else if u < 0.67 {
            1
        } else {
            2
        };
        zone_vals[z].push(v.max(0.0).sqrt());
    }
    let zone_centers = [0.20, 0.50, 0.80];
    let zone_sigma = [0, 1, 2].map(|z| {
        if !zone_vals[z].is_empty() {
            round4(median_f64(&zone_vals[z]))
        } else {
            round4((c0 + c1 * zone_centers[z]).max(0.0).sqrt())
        }
    });

    NoiseLevelFunction {
        read_sigma_u8: round4(c0.max(0.0).sqrt()),
        shot_gain_u8: round4(c1.max(0.0).sqrt()),
        zone_sigma_u8: zone_sigma,
        fit_r2: round4(r2),
    }
}

#[inline]
fn sample_f64_bilinear(plane: &[f64], w: usize, h: usize, x: f64, y: f64) -> Option<f64> {
    if w == 0 || h == 0 || !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
        return None;
    }
    let max_x = (w.saturating_sub(1)) as f64;
    let max_y = (h.saturating_sub(1)) as f64;
    if x > max_x || y > max_y {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let top = plane[y0 * w + x0] + (plane[y0 * w + x1] - plane[y0 * w + x0]) * fx;
    let bot = plane[y1 * w + x0] + (plane[y1 * w + x1] - plane[y1 * w + x0]) * fx;
    Some(top + (bot - top) * fy)
}

fn crossing_pos(profile: &[f64], offsets: &[f64], frac: f64) -> Option<f64> {
    let mut best: Option<(f64, f64)> = None;
    for i in 0..(profile.len().saturating_sub(1)) {
        if profile[i] < frac && profile[i + 1] >= frac {
            let denom = profile[i + 1] - profile[i];
            if denom > 1e-6 {
                let pos = offsets[i] + (frac - profile[i]) * (offsets[i + 1] - offsets[i]) / denom;
                let dist = pos.abs();
                if best.is_none_or(|(d, _)| dist < d) {
                    best = Some((dist, pos));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Automatically find coherent isolated step edges and aggregate their normal ESF profiles.
fn measure_auto_edges(luma: &[f64], w: usize, h: usize) -> Option<EdgeProfile> {
    if w < 24 || h < 24 {
        return None;
    }
    // Smooth slightly (sigma=0.8) only for edge orientation/coherence detection; sample ESF on RAW luma!
    let smooth = blur_plane(luma, w, h, 0.8);
    let mut gx = vec![0.0_f64; w * h];
    let mut gy = vec![0.0_f64; w * h];
    let mut mag = vec![0.0_f64; w * h];
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let dx = 0.5 * (smooth[y * w + (x + 1)] - smooth[y * w + (x - 1)]);
            let dy = 0.5 * (smooth[(y + 1) * w + x] - smooth[(y - 1) * w + x]);
            gx[y * w + x] = dx;
            gy[y * w + x] = dy;
            mag[y * w + x] = dx.hypot(dy);
        }
    }

    let margin = 10usize;
    let mut candidates: Vec<(f64, usize, usize, f64, f64)> = Vec::new();
    for y in (margin..(h - margin)).step_by(2) {
        for x in (margin..(w - margin)).step_by(2) {
            let m = mag[y * w + x];
            if m < 10.0 {
                continue;
            }
            let nx = gx[y * w + x] / m;
            let ny = gy[y * w + x] / m;
            // Local maximum along gradient normal
            let m_plus =
                sample_f64_bilinear(&mag, w, h, x as f64 + nx, y as f64 + ny).unwrap_or(0.0);
            let m_minus =
                sample_f64_bilinear(&mag, w, h, x as f64 - nx, y as f64 - ny).unwrap_or(0.0);
            if m < m_plus || m < m_minus {
                continue;
            }
            // 5x5 structure tensor coherence check (straight isolated edge, not corner/texture)
            let (mut jxx, mut jxy, mut jyy) = (0.0, 0.0, 0.0);
            for dy in -2isize..=2 {
                let yy = (y as isize + dy) as usize;
                for dx in -2isize..=2 {
                    let xx = (x as isize + dx) as usize;
                    let ux = gx[yy * w + xx];
                    let uy = gy[yy * w + xx];
                    jxx += ux * ux;
                    jxy += ux * uy;
                    jyy += uy * uy;
                }
            }
            let trace = jxx + jyy;
            let disc = ((jxx - jyy).powi(2) + 4.0 * jxy * jxy).sqrt();
            let coherence = if trace > 1e-6 { disc / trace } else { 0.0 };
            if coherence < 0.85 {
                continue;
            }
            candidates.push((m * coherence, x, y, nx, ny));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Use a wider `[-10, +10]` px probe when frame size permits (avoids plateau contamination on
    // soft optics up to sigma ~ 3.5 px); fall back to `[-7, +7]` px on tiny frames.
    let (half_steps, lo_range, hi_range, dark_halo, bright_halo) = if w >= 32 && h >= 32 {
        // 81 samples: index 40 = 0.0 px, step 0.25 px. Plateaus: [-9.5, -5.5] & [+5.5, +9.5].
        (
            40isize,
            2usize..=18usize,
            62usize..=78usize,
            22usize..=38usize,
            42usize..=58usize,
        )
    } else {
        // 57 samples: index 28 = 0.0 px, step 0.25 px. Plateaus: [-6.5, -3.5] & [+3.5, +6.5].
        (
            28isize,
            2usize..=14usize,
            42usize..=54usize,
            10usize..=26usize,
            30usize..=46usize,
        )
    };
    let offsets: Vec<f64> = (-half_steps..=half_steps)
        .map(|k| k as f64 * 0.25)
        .collect();
    let mut profiles: Vec<Vec<f64>> = Vec::new();
    let mut used_points: Vec<(usize, usize)> = Vec::new();

    for &(_, x, y, nx, ny) in &candidates {
        if profiles.len() >= 64 {
            break;
        }
        // Keep edge probes spatially well-spaced (>= 5 px apart) for independent samples.
        if used_points.iter().any(|&(ux, uy)| {
            ((ux as isize - x as isize).pow(2) + (uy as isize - y as isize).pow(2)) < 25
        }) {
            continue;
        }
        let mut raw = Vec::with_capacity(offsets.len());
        let mut ok = true;
        for &s in &offsets {
            if let Some(v) = sample_f64_bilinear(luma, w, h, x as f64 + nx * s, y as f64 + ny * s) {
                raw.push(v);
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let lo_slice = &raw[lo_range.clone()];
        let hi_slice = &raw[hi_range.clone()];
        let lo = median_f64(lo_slice);
        let hi = median_f64(hi_slice);
        let step = hi - lo;
        if step < 25.0 || lo < 3.0 || hi > 252.0 {
            continue;
        }
        let lo_std = (lo_slice.iter().map(|&v| (v - lo).powi(2)).sum::<f64>()
            / lo_slice.len() as f64)
            .sqrt();
        let hi_std = (hi_slice.iter().map(|&v| (v - hi).powi(2)).sum::<f64>()
            / hi_slice.len() as f64)
            .sqrt();
        if lo_std > 0.18 * step || hi_std > 0.18 * step {
            continue;
        }
        let norm: Vec<f64> = raw.iter().map(|&v| (v - lo) / step).collect();
        // Re-center sub-pixel 50% crossing so profiles align coherently before median aggregation.
        let Some(c50) = crossing_pos(&norm, &offsets, 0.5) else {
            continue;
        };
        if c50.abs() > 1.5 {
            continue;
        }
        let mut raw_centered = Vec::with_capacity(offsets.len());
        let mut centered_ok = true;
        for &s in &offsets {
            let sx = x as f64 + nx * (s + c50);
            let sy = y as f64 + ny * (s + c50);
            if let Some(v) = sample_f64_bilinear(luma, w, h, sx, sy) {
                raw_centered.push(v);
            } else {
                centered_ok = false;
                break;
            }
        }
        if centered_ok {
            // Recompute plateaus on the re-centered profile so normalization is shift-consistent.
            let c_lo = median_f64(&raw_centered[lo_range.clone()]);
            let c_hi = median_f64(&raw_centered[hi_range.clone()]);
            let c_step = c_hi - c_lo;
            if c_step >= 25.0 {
                profiles.push(
                    raw_centered
                        .into_iter()
                        .map(|v| (v - c_lo) / c_step)
                        .collect(),
                );
                used_points.push((x, y));
            }
        }
    }

    if profiles.is_empty() {
        return None;
    }

    let mut median_profile = Vec::with_capacity(offsets.len());
    for i in 0..offsets.len() {
        let col: Vec<f64> = profiles.iter().map(|p| p[i]).collect();
        median_profile.push(median_f64(&col));
    }

    let p10 = crossing_pos(&median_profile, &offsets, 0.1)?;
    let p90 = crossing_pos(&median_profile, &offsets, 0.9)?;
    let width = (p90 - p10).max(0.25);
    let psf_sigma = width / GAUSS_W10_90_PER_SIGMA;

    let bright_over = median_profile[bright_halo]
        .iter()
        .copied()
        .fold(1.0_f64, f64::max)
        - 1.0;
    let dark_under = -median_profile[dark_halo]
        .iter()
        .copied()
        .fold(0.0_f64, f64::min);
    let overshoot = 0.5 * (bright_over.max(0.0) + dark_under.max(0.0));

    Some(EdgeProfile {
        width_10_90_px: round4(width),
        psf_sigma_px: round4(psf_sigma),
        overshoot_ratio: round4(overshoot),
        edge_count: profiles.len(),
    })
}

/// Extract a complete camera sensor & optical PSF fingerprint from one RGBA8 frame.
pub fn measure_fingerprint(rgba: &[u8], width: usize, height: usize) -> SensorFingerprint {
    let checked_bytes = width.checked_mul(height).and_then(|p| p.checked_mul(4));
    let pixels = width.saturating_mul(height);
    if pixels == 0
        || width < BLOCK_SIZE + 4
        || height < BLOCK_SIZE + 4
        || checked_bytes.is_none_or(|bytes| rgba.len() < bytes)
    {
        return SensorFingerprint {
            width,
            height,
            flat_blocks: 0,
            luma_highpass_u8: 0.0,
            luma_midband_u8: 0.0,
            chroma_rb_highpass_u8: 0.0,
            chroma_luma_ratio: 0.0,
            decimation_ratio: 0.5,
            correlation_length_px: 0.0,
            nlf: NoiseLevelFunction {
                read_sigma_u8: 0.0,
                shot_gain_u8: 0.0,
                zone_sigma_u8: [0.0; 3],
                fit_r2: 0.0,
            },
            edge: None,
        };
    }

    let mut luma = Vec::with_capacity(pixels);
    let mut rb = Vec::with_capacity(pixels);
    let mut clipped = Vec::with_capacity(pixels);
    for px in rgba.as_chunks::<4>().0.iter().take(pixels) {
        let r = f64::from(px[0]);
        let g = f64::from(px[1]);
        let b = f64::from(px[2]);
        luma.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
        rb.push(r - b);
        clipped.push(
            px[0] <= 2 || px[0] >= 253 || px[1] <= 2 || px[1] >= 253 || px[2] <= 2 || px[2] >= 253,
        );
    }

    // Precompute smoothed luma for flatness selection and DoG mid-band (1.2 px vs 4.0 px).
    let smooth_flat = blur_plane(&luma, width, height, 1.5);
    let blur_1_2 = blur_plane(&luma, width, height, 1.2);
    let blur_4_0 = blur_plane(&luma, width, height, 4.0);
    let midband_plane: Vec<f64> = blur_1_2.iter().zip(&blur_4_0).map(|(a, b)| a - b).collect();

    struct BlockStat {
        grad_energy: f64,
        mean_u: f64,
        sigma_y_detrended: f64,
        sigma_y_immerkaer: f64,
        sigma_y_2x2: f64,
        sigma_mid: f64,
        sigma_rb_detrended: f64,
        sigma_rb_immerkaer: f64,
    }

    let step = if width >= 256 && height >= 256 {
        BLOCK_SIZE
    } else {
        BLOCK_SIZE / 2
    };
    let mut blocks = Vec::new();
    let mut y_block = vec![0.0_f64; BLOCK_SIZE * BLOCK_SIZE];
    let mut rb_block = vec![0.0_f64; BLOCK_SIZE * BLOCK_SIZE];

    let mut by = 2usize;
    while by + BLOCK_SIZE + 2 <= height {
        let mut bx = 2usize;
        while bx + BLOCK_SIZE + 2 <= width {
            let mut clip_cnt = 0usize;
            let mut sum_y = 0.0;
            let mut grad_e = 0.0;
            let mut sum_mid = 0.0;
            let mut sum_mid2 = 0.0;

            for dy in 0..BLOCK_SIZE {
                let yy = by + dy;
                for dx in 0..BLOCK_SIZE {
                    let xx = bx + dx;
                    let idx = yy * width + xx;
                    if clipped[idx] {
                        clip_cnt += 1;
                    }
                    let ly = luma[idx];
                    sum_y += ly;
                    y_block[dy * BLOCK_SIZE + dx] = ly;
                    rb_block[dy * BLOCK_SIZE + dx] = rb[idx];

                    let gx = 0.5 * (smooth_flat[idx + 1] - smooth_flat[idx - 1]);
                    let gy = 0.5 * (smooth_flat[idx + width] - smooth_flat[idx - width]);
                    grad_e += gx * gx + gy * gy;

                    let mv = midband_plane[idx];
                    sum_mid += mv;
                    sum_mid2 += mv * mv;
                }
            }

            let n_px = (BLOCK_SIZE * BLOCK_SIZE) as f64;
            let mean_y = sum_y / n_px;
            if clip_cnt * 20 <= BLOCK_SIZE * BLOCK_SIZE && (8.0..=247.0).contains(&mean_y) {
                let res_y = bilinear_detrend_block(&y_block, BLOCK_SIZE);
                let res_rb = bilinear_detrend_block(&rb_block, BLOCK_SIZE);
                // Degrees-of-freedom correction: 4 bilinear parameters removed from 256 pixels.
                let dof = n_px - 4.0;
                let sigma_y_det = (res_y.iter().map(|v| v * v).sum::<f64>() / dof).sqrt();
                let sigma_rb_det = (res_rb.iter().map(|v| v * v).sum::<f64>() / dof).sqrt();

                // 2x2 non-overlapping box averages on the detrended residual block (8x8 = 64 cells).
                let mut sum_2x2_sq = 0.0;
                let cells = (BLOCK_SIZE / 2) * (BLOCK_SIZE / 2);
                for cy in 0..(BLOCK_SIZE / 2) {
                    for cx in 0..(BLOCK_SIZE / 2) {
                        let a = res_y[(2 * cy) * BLOCK_SIZE + (2 * cx)]
                            + res_y[(2 * cy) * BLOCK_SIZE + (2 * cx + 1)]
                            + res_y[(2 * cy + 1) * BLOCK_SIZE + (2 * cx)]
                            + res_y[(2 * cy + 1) * BLOCK_SIZE + (2 * cx + 1)];
                        let avg = 0.25 * a;
                        sum_2x2_sq += avg * avg;
                    }
                }
                let sigma_y_2x2 = (sum_2x2_sq / (cells as f64 - 4.0).max(1.0)).sqrt();

                let mid_mean = sum_mid / n_px;
                let sigma_mid = (sum_mid2 / n_px - mid_mean * mid_mean).max(0.0).sqrt();

                blocks.push(BlockStat {
                    grad_energy: grad_e / n_px,
                    mean_u: mean_y / 255.0,
                    sigma_y_detrended: sigma_y_det,
                    sigma_y_immerkaer: immerkaer_sigma(&y_block, BLOCK_SIZE),
                    sigma_y_2x2,
                    sigma_mid,
                    sigma_rb_detrended: sigma_rb_det,
                    sigma_rb_immerkaer: immerkaer_sigma(&rb_block, BLOCK_SIZE),
                });
            }
            bx += step;
        }
        by += step;
    }

    blocks.sort_by(|a, b| a.grad_energy.total_cmp(&b.grad_energy));
    let keep = blocks.len().div_ceil(4).clamp(4, 128).min(blocks.len());
    let flat = &blocks[..keep];

    let (luma_hi, luma_mid, chroma_rb, dec_ratio, corr_len, nlf) = if flat.is_empty() {
        (
            0.0,
            0.0,
            0.0,
            0.5,
            0.0,
            NoiseLevelFunction {
                read_sigma_u8: 0.0,
                shot_gain_u8: 0.0,
                zone_sigma_u8: [0.0; 3],
                fit_r2: 0.0,
            },
        )
    } else {
        // Use the detrended residual std on genuinely flat blocks (preserving correlated grain energy
        // that high-pass Immerkaer attenuates) while capping by Immerkaer if subtle residual texture exists.
        let det_ys: Vec<f64> = flat.iter().map(|b| b.sigma_y_detrended).collect();
        let imm_ys: Vec<f64> = flat.iter().map(|b| b.sigma_y_immerkaer).collect();
        let det_rbs: Vec<f64> = flat.iter().map(|b| b.sigma_rb_detrended).collect();
        let imm_rbs: Vec<f64> = flat.iter().map(|b| b.sigma_rb_immerkaer).collect();
        let mids: Vec<f64> = flat.iter().map(|b| b.sigma_mid).collect();

        let med_det_y = median_f64(&det_ys);
        let med_imm_y = median_f64(&imm_ys);
        let med_det_rb = median_f64(&det_rbs);
        let med_imm_rb = median_f64(&imm_rbs);
        let med_mid = median_f64(&mids);

        let ratios: Vec<f64> = flat
            .iter()
            .filter(|b| b.sigma_y_detrended > 0.15)
            .map(|b| (b.sigma_y_2x2 / b.sigma_y_detrended).clamp(0.45, 0.99))
            .collect();
        let dec_ratio = if ratios.is_empty() {
            0.5
        } else {
            median_f64(&ratios)
        };
        let corr_len = invert_correlation_length(dec_ratio);

        // Analytically compensate Immerkaer's separable 3×3 Laplacian high-pass attenuation
        // `G_imm(ell) = 1 - (4/3) exp(-1/(2 ell^2)) + (1/3) exp(-2/ell^2)` when noise is
        // spatially correlated (G_imm = 1 for white noise), then blend smoothly into the
        // bilinear-detrended estimator for coarser grain.
        let g_imm = if corr_len > 0.20 {
            let inv_ell2 = 1.0 / (corr_len * corr_len);
            let r1 = (-0.5 * inv_ell2).exp();
            let r2 = (-2.0 * inv_ell2).exp();
            (1.0 - (4.0 / 3.0) * r1 + (1.0 / 3.0) * r2).clamp(0.25, 1.0)
        } else {
            1.0
        };
        let imm_y_corr = med_imm_y / g_imm;
        let imm_rb_corr = med_imm_rb / g_imm;
        let blend = ((corr_len - 0.35) / 0.5).clamp(0.0, 1.0);
        let luma_hi = (1.0 - blend) * imm_y_corr + blend * med_det_y;
        let chroma_rb = (1.0 - blend) * imm_rb_corr + blend * med_det_rb;

        // Stratify NLF samples across tonal zones (shadows / midtones / highlights), taking the
        // quietest 25% of blocks within each populated zone so shot-noisy bright flats are not
        // crowded out by quieter shadow flats.
        let mut zones: [Vec<&BlockStat>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for b in &blocks {
            let z = if b.mean_u < 0.33 {
                0
            } else if b.mean_u < 0.67 {
                1
            } else {
                2
            };
            zones[z].push(b);
        }
        let mut nlf_samples: Vec<(f64, f64)> = Vec::new();
        for zone in &mut zones {
            if zone.is_empty() {
                continue;
            }
            // `blocks` is already sorted ascending by `grad_energy`, so `zone` preserves that order.
            let take = zone.len().div_ceil(4).clamp(2, 48).min(zone.len());
            for b in &zone[..take] {
                let s = (1.0 - blend) * (b.sigma_y_immerkaer / g_imm) + blend * b.sigma_y_detrended;
                nlf_samples.push((b.mean_u, s * s));
            }
        }
        let nlf = fit_poisson_gaussian_nlf(&nlf_samples);

        (luma_hi, med_mid, chroma_rb, dec_ratio, corr_len, nlf)
    };

    let chroma_luma_ratio = if luma_hi > 0.08 {
        chroma_rb / luma_hi
    } else {
        0.0
    };
    let edge = measure_auto_edges(&luma, width, height);

    SensorFingerprint {
        width,
        height,
        flat_blocks: flat.len(),
        luma_highpass_u8: round4(luma_hi),
        luma_midband_u8: round4(luma_mid),
        chroma_rb_highpass_u8: round4(chroma_rb),
        chroma_luma_ratio: round4(chroma_luma_ratio),
        decimation_ratio: round4(dec_ratio),
        correlation_length_px: round4(corr_len),
        nlf,
        edge,
    }
}

/// Solve closed-form optical (Gaussian PSF / Unsharp Mask) and grain (`grade.film_grain`)
/// parameters to match `source` clip to `target` camera footage, emitting a Gauge edit script.
pub fn solve_sensor_match(
    clip_id: &str,
    source: &SensorFingerprint,
    target: &SensorFingerprint,
) -> SensorMatchSolution {
    // 1. Optical PSF / sharpening via Gaussian convolution semigroup law.
    let mut add_blur_sigma = 0.0_f64;
    let mut add_unsharp_amount = 0.0_f64;
    let mut add_unsharp_radius = 1.0_f64;

    if let (Some(src_e), Some(dst_e)) = (&source.edge, &target.edge) {
        if dst_e.psf_sigma_px > src_e.psf_sigma_px + 0.12 {
            let raw_sigma = (dst_e.psf_sigma_px * dst_e.psf_sigma_px
                - src_e.psf_sigma_px * src_e.psf_sigma_px)
                .max(0.0)
                .sqrt();
            if raw_sigma >= MIN_EFFECTIVE_GAUSS_SIGMA {
                add_blur_sigma = raw_sigma;
            }
        }
        let over_excess = (dst_e.overshoot_ratio - src_e.overshoot_ratio).max(0.0);
        let sharp_excess = (src_e.psf_sigma_px - dst_e.psf_sigma_px).max(0.0);
        if over_excess > 0.02 || (add_blur_sigma == 0.0 && sharp_excess > 0.20) {
            // Unsharp mask applies `p + g * (p - blur_r(p))`; on an optically
            // blurred step edge, g = 1.0 (amount = 100) yields ~5.5% overshoot.
            add_unsharp_amount = (over_excess * 1800.0 + sharp_excess * 35.0).clamp(10.0, 220.0);
            // Respect `boxes_for_gauss` minimum effective radius (`>= 0.60` px).
            add_unsharp_radius = (dst_e.psf_sigma_px * 1.4).clamp(0.60, 3.0);
        }
    }

    // 2. Additive independent grain in quadrature: sigma_add² = max(0, sigma_dst² - sigma_src²).
    let sigma_y_add = (target.luma_highpass_u8 * target.luma_highpass_u8
        - source.luma_highpass_u8 * source.luma_highpass_u8)
        .max(0.0)
        .sqrt();
    let sigma_rb_add = (target.chroma_rb_highpass_u8 * target.chroma_rb_highpass_u8
        - source.chroma_rb_highpass_u8 * source.chroma_rb_highpass_u8)
        .max(0.0)
        .sqrt();

    let (grain_intensity, grain_size, grain_saturation, grain_tones) = if sigma_y_add >= 0.35 {
        let rho = sigma_rb_add / sigma_y_add;
        let sat = invert_grain_saturation(rho);
        // Map Gaussian-ACF correlation length ell smoothly from `0.35` px (above finite-sample
        // white-noise jitter) to grain cell size in pixels.
        let size = (1.0 + 1.35 * (target.correlation_length_px - 0.35).max(0.0)).clamp(1.0, 8.0);
        // Exact analytical variance inversion (`amp = intensity * 0.25`):
        // sigma_plane interpolates from `1/sqrt(12)` at size=1.0 to `26/(35*sqrt(12))` for size>=1.5.
        let t_frac = ((size - 1.0) / 0.5).clamp(0.0, 1.0);
        let sigma_plane = (1.0 - t_frac) * UNIFORM_UNIT_SIGMA + t_frac * VALUE_NOISE_SMOOTH_SIGMA;
        // `grade.film_grain` clamps `sat = 1 - clamp(p2, 0, 1)` to `[0, 1]`, so calibrate luma gain
        // using the actually emitted saturation rather than unclamped `sat > 1`.
        let sat_emitted = sat.clamp(0.0, 1.0);
        let luma_mix_gain = (1.0 / 3.0 + sat_emitted * sat_emitted * REC709_W2_MINUS_THIRD).sqrt();
        let intensity =
            ((sigma_y_add / 255.0) / (0.25 * sigma_plane * luma_mix_gain)).clamp(0.0, 20.0);

        // Relative tonal envelope `[shadows, midtones, highlights]` from target Poisson–Gaussian NLF,
        // normalized directly against `target.luma_highpass_u8` so `intensity * tones[z]` hits
        // each zone's true excess noise without double-attenuating shadows or highlights.
        let z = target.nlf.zone_sigma_u8;
        let ref_base = target.luma_highpass_u8.max(0.25);
        let tones = [
            (z[0] / ref_base).clamp(0.25, 2.5),
            (z[1] / ref_base).clamp(0.25, 2.5),
            (z[2] / ref_base).clamp(0.25, 2.5),
        ];
        (intensity, size, sat, tones)
    } else {
        (0.0, 1.0, 0.0, [1.0, 1.0, 1.0])
    };

    // 3. Emit ready-to-apply Gauge edit script targeting unified `kernel.fx@1`.
    let mut script = String::new();
    if add_blur_sigma >= MIN_EFFECTIVE_GAUSS_SIGMA {
        let _ = writeln!(
            script,
            "fx {clip_id} add kernel.fx@1 op=blur p0={}",
            round3(add_blur_sigma)
        );
    }
    if add_unsharp_amount >= 10.0 {
        let _ = writeln!(
            script,
            "fx {clip_id} add kernel.fx@1 op=unsharp p0={} p1={}",
            round3(add_unsharp_amount / 100.0),
            round3(add_unsharp_radius)
        );
    }
    if grain_intensity >= 0.01 {
        let strength = (grain_intensity * 0.25).clamp(0.0, 1.0);
        let monochrome = (1.0 - grain_saturation).clamp(0.0, 1.0);
        let _ = writeln!(
            script,
            "fx {clip_id} add kernel.fx@1 stdlib=\"grade.film_grain\" p0={} p1={} p2={} p3={} p4={} p5={}",
            round4(strength),
            round3(grain_size),
            round3(monochrome),
            round3(grain_tones[0]),
            round3(grain_tones[1]),
            round3(grain_tones[2]),
        );
    }

    SensorMatchSolution {
        source: source.clone(),
        target: target.clone(),
        add_blur_sigma_px: round4(add_blur_sigma),
        add_unsharp_amount: round3(add_unsharp_amount),
        add_unsharp_radius: round3(add_unsharp_radius),
        grain_intensity: round4(grain_intensity),
        grain_size: round3(grain_size),
        grain_saturation: round3(grain_saturation),
        grain_tones: grain_tones.map(round3),
        script: script.trim_end().to_owned(),
    }
}

impl SensorMatchSolution {
    /// Materialize the matched optical & grain stack as Layer-E [`gauge_model::world::OutputKernelOp`]s
    /// (zero feedback into Layer-P physics).
    pub fn optical_ops(&self, prefix: &str) -> Vec<gauge_model::world::OutputKernelOp> {
        use gauge_model::world::OutputKernelOp;
        let mut ops = Vec::new();
        if self.add_blur_sigma_px >= MIN_EFFECTIVE_GAUSS_SIGMA {
            let mut op = OutputKernelOp {
                id: format!("{prefix}_blur"),
                kind: "blur".to_owned(),
                ..OutputKernelOp::default()
            };
            op.params
                .insert("p0".to_owned(), round3(self.add_blur_sigma_px));
            ops.push(op);
        }
        if self.add_unsharp_amount >= 10.0 {
            let mut op = OutputKernelOp {
                id: format!("{prefix}_unsharp"),
                kind: "unsharp".to_owned(),
                ..OutputKernelOp::default()
            };
            op.params
                .insert("p0".to_owned(), round3(self.add_unsharp_amount / 100.0));
            op.params
                .insert("p1".to_owned(), round3(self.add_unsharp_radius));
            ops.push(op);
        }
        if self.grain_intensity >= 0.01 {
            let strength = (self.grain_intensity * 0.25).clamp(0.0, 1.0);
            let monochrome = (1.0 - self.grain_saturation).clamp(0.0, 1.0);
            let mut op = OutputKernelOp {
                id: format!("{prefix}_grain"),
                kind: "grade.film_grain".to_owned(),
                ..OutputKernelOp::default()
            };
            op.params.insert("p0".to_owned(), round4(strength));
            op.params.insert("p1".to_owned(), round3(self.grain_size));
            op.params.insert("p2".to_owned(), round3(monochrome));
            op.params
                .insert("p3".to_owned(), round3(self.grain_tones[0]));
            op.params
                .insert("p4".to_owned(), round3(self.grain_tones[1]));
            op.params
                .insert("p5".to_owned(), round3(self.grain_tones[2]));
            ops.push(op);
        }
        ops
    }

    /// Emit a Layer-E `output optical_op ...` edit script applying the matched optical & grain stack.
    pub fn output_script(&self, prefix: &str) -> String {
        let mut out = String::new();
        for op in self.optical_ops(prefix) {
            let _ = write!(out, "output optical_op {} kind={}", op.id, op.kind);
            if let Some(sub) = &op.op {
                let _ = write!(out, " op={sub}");
            }
            if !op.params.is_empty() {
                let pj = serde_json::to_string(&op.params).unwrap_or_else(|_| "{}".to_owned());
                let quoted = serde_json::to_string(&pj).unwrap_or_else(|_| "\"{}\"".to_owned());
                let _ = write!(out, " params={quoted}");
            }
            out.push('\n');
        }
        out.trim_end().to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64* PRNG + Box-Muller Gaussian for reproducible sensor tests.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn uniform01(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        }
        fn normal(&mut self) -> f64 {
            let u1 = self.uniform01().max(1e-12);
            let u2 = self.uniform01();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    /// Synthesize a frame with a clean slanted step edge (left=60, right=200), blurred by `psf_sigma`,
    /// plus additive Gaussian luma & chroma noise, and optional unsharp halo.
    fn synth_camera_frame(
        w: usize,
        h: usize,
        psf_sigma: f64,
        luma_noise_u8: f64,
        chroma_noise_u8: f64,
        unsharp_gain: f64,
    ) -> Vec<u8> {
        // Slanted step edge at ~12 degrees so sub-pixel sampling is rich.
        let mut base = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let edge_x = w as f64 * 0.5 + (y as f64 - h as f64 * 0.5) * 0.21;
                base[y * w + x] = if (x as f64) < edge_x { 60.0 } else { 200.0 };
            }
        }
        let blurred = if psf_sigma > 0.25 {
            blur_plane(&base, w, h, psf_sigma)
        } else {
            base
        };
        let shaped = if unsharp_gain > 0.0 {
            let soft = blur_plane(&blurred, w, h, 1.5);
            blurred
                .iter()
                .zip(&soft)
                .map(|(&v, &s)| v + unsharp_gain * (v - s))
                .collect()
        } else {
            blurred
        };

        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut rgba = vec![0u8; w * h * 4];
        for i in 0..(w * h) {
            let y = shaped[i] + luma_noise_u8 * rng.normal();
            // Add zero-luma chroma noise along R - B so sigma(R-B) = chroma_noise_u8 without altering Y.
            // Let dR = +c, dB = -c, dG = -(0.2126 - 0.0722)/0.7152 * c => dY = 0, d(R-B) = 2*c.
            let c = 0.5 * chroma_noise_u8 * rng.normal();
            let dg = -(0.2126 - 0.0722) / 0.7152 * c;
            rgba[i * 4] = (y + c).round().clamp(0.0, 255.0) as u8;
            rgba[i * 4 + 1] = (y + dg).round().clamp(0.0, 255.0) as u8;
            rgba[i * 4 + 2] = (y - c).round().clamp(0.0, 255.0) as u8;
            rgba[i * 4 + 3] = 255;
        }
        rgba
    }

    #[test]
    fn analytical_saturation_inversion_is_exact_bijection() {
        for &s_true in &[0.0, 0.25, 0.5, 1.0, 1.5, 2.0] {
            let rho = ((2.0 * s_true * s_true)
                / (1.0 / 3.0 + s_true * s_true * REC709_W2_MINUS_THIRD))
                .sqrt();
            let s_inv = invert_grain_saturation(rho);
            assert!(
                (s_inv - s_true).abs() < 1e-6,
                "saturation bijection mismatch: s_true={s_true}, rho={rho}, s_inv={s_inv}"
            );
        }
    }

    #[test]
    fn measures_psf_sigma_noise_and_solves_sensor_match_accurately() {
        let cg = synth_camera_frame(160, 128, 0.0, 0.0, 0.0, 0.0);
        let footage = synth_camera_frame(160, 128, 1.6, 4.5, 6.0, 0.0);

        let src_fp = measure_fingerprint(&cg, 160, 128);
        let dst_fp = measure_fingerprint(&footage, 160, 128);

        assert!(
            src_fp.luma_highpass_u8 < 0.2,
            "CG should be noise-free: {src_fp:?}"
        );
        assert!(
            (dst_fp.luma_highpass_u8 - 4.5).abs() < 0.7,
            "measured luma noise should match 4.5: {}",
            dst_fp.luma_highpass_u8
        );
        assert!(
            (dst_fp.chroma_rb_highpass_u8 - 6.0).abs() < 1.0,
            "measured R-B chroma noise should match 6.0: {}",
            dst_fp.chroma_rb_highpass_u8
        );
        let dst_edge = dst_fp
            .edge
            .as_ref()
            .expect("slanted edge should be detected");
        assert!(
            (dst_edge.psf_sigma_px - 1.6).abs() < 0.35,
            "measured PSF sigma should match ~1.6 px: {dst_edge:?}"
        );
        assert!(
            dst_edge.overshoot_ratio < 0.03,
            "pure Gaussian blur must have near-zero halo overshoot: {dst_edge:?}"
        );

        let sol = solve_sensor_match("cg1", &src_fp, &dst_fp);
        assert!(sol.add_blur_sigma_px > 1.1 && sol.add_blur_sigma_px < 1.9);
        assert!(sol.grain_intensity > 0.15 && sol.grain_intensity < 0.65);
        assert!(sol.grain_saturation > 0.45 && sol.grain_saturation < 0.95);
        assert!(sol.script.contains("fx cg1 add kernel.fx@1 op=blur p0="));
        assert!(sol
            .script
            .contains("fx cg1 add kernel.fx@1 stdlib=\"grade.film_grain\" p0="));
    }

    #[test]
    fn poisson_gaussian_nlf_recovers_heteroscedastic_shot_noise_slope() {
        let (w, h) = (192, 128);
        let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);
        let mut rgba = vec![0u8; w * h * 4];
        // Three horizontal bands: shadows (u=0.20), midtones (u=0.50), highlights (u=0.80)
        // with true variance var(u) = 2.0² + 8.0² * u => std = [4.099, 6.0, 7.430].
        for y in 0..h {
            let u: f64 = if y < h / 3 {
                0.20
            } else if y < (2 * h) / 3 {
                0.50
            } else {
                0.80
            };
            let sigma = (4.0 + 64.0 * u).sqrt();
            let mean = u * 255.0;
            for x in 0..w {
                let v = (mean + sigma * rng.normal()).round().clamp(0.0, 255.0) as u8;
                let off = (y * w + x) * 4;
                rgba[off] = v;
                rgba[off + 1] = v;
                rgba[off + 2] = v;
                rgba[off + 3] = 255;
            }
        }
        let fp = measure_fingerprint(&rgba, w, h);
        assert!(
            fp.nlf.zone_sigma_u8[2] > fp.nlf.zone_sigma_u8[1]
                && fp.nlf.zone_sigma_u8[1] > fp.nlf.zone_sigma_u8[0],
            "shot noise must increase strictly from shadows to highlights: {:?}",
            fp.nlf
        );
        assert!(
            fp.nlf.shot_gain_u8 > 5.5 && fp.nlf.shot_gain_u8 < 10.5,
            "shot gain should recover ~8.0 u8: {:?}",
            fp.nlf
        );
    }

    #[test]
    fn detects_isp_unsharp_halo_overshoot() {
        let plain = synth_camera_frame(160, 128, 1.2, 0.0, 0.0, 0.0);
        let sharpened = synth_camera_frame(160, 128, 1.2, 0.0, 0.0, 1.0);
        let plain_edge = measure_fingerprint(&plain, 160, 128)
            .edge
            .expect("plain edge detected");
        let sharp_edge = measure_fingerprint(&sharpened, 160, 128)
            .edge
            .expect("sharpened edge detected");
        assert!(
            plain_edge.overshoot_ratio < 0.01,
            "pure Gaussian blur should have negligible overshoot: {plain_edge:?}"
        );
        assert!(
            sharp_edge.overshoot_ratio > 0.035,
            "unsharp-masked edge must exhibit measurable halo overshoot (~5% at g=1.0): {sharp_edge:?}"
        );
        assert!(
            sharp_edge.psf_sigma_px < plain_edge.psf_sigma_px,
            "unsharp mask must steepen transition width: sharp={sharp_edge:?} vs plain={plain_edge:?}"
        );
    }
}
