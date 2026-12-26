//! Physics-grounded temporal stability (flicker & shimmer) analysis.
//!
//! Unlike naive 8-bit sRGB second-difference RMS (which explodes at editorial cuts, attenuates
//! physical flicker differently at 24 fps vs 60 fps, misses zero-mean spatial boiling, and
//! confuses rigid camera pans with flicker), this module combines four complementary structures:
//!
//! 1. **Perceptual lightness (CIE $L^*$)**: Rec.709 sRGB → linear luminance → CIE 1976 $L^* \in [0, 100]$,
//!    respecting Weber–Fechner perceptual uniformity.
//! 2. **Continuum-mechanics centered Lagrangian curvature ($D_t^2 L^*$)**: optional $\mathrm{PGL}(3)$
//!    homography motion compensation (`gauge_track::planar`), strictly gated by residual drop so
//!    stationary shots incur zero interpolation blur, normalized by $1/\sqrt{6}$ so i.i.d.
//!    per-frame jitter of standard deviation $\sigma$ maps to $\sigma$.
//! 3. **Hilbert-space $L^2(\Omega)$ orthogonal decomposition**: separates coherent global
//!    exposure/light flicker $\bar{a}_t$ from orthogonal local texture shimmer/boiling
//!    $\|a_t - \bar{a}_t\|_{L^2(\Omega)}$, preserving $\|a_t\|^2 = \bar{a}_t^2 + \|a_t - \bar{a}_t\|^2$
//!    identically at every frame.
//! 4. **Continuous-time Watson (1986) Temporal CSF via Parseval's theorem** on cut-segmented,
//!    linearly detrended shots, giving sampling-rate-invariant perceptual flicker energy across
//!    24, 30, and 60 fps, paired with 50%-breakdown MAD robust scale and isolated-glitch detection.

use std::collections::BTreeSet;
use std::f64::consts::PI;

use gauge_compose::{ComposeOptions, Compositor};
use gauge_media::error::{EngineError, Result};
use gauge_model::{Catalog, Project, Time, TrackKind};
use gauge_raster::klt::{track as klt_track, GrayPyramid, LkOpts};
use gauge_raster::plane::Plane;
use gauge_track::planar::{corners_inside, fit_robustly, is_plausible_homography, Homography};
use serde::{Deserialize, Serialize};

/// Analysis width cap for fast sequence-wide temporal stability scans.
const ANALYSIS_MAX_WIDTH: f64 = 320.0;
/// Maximum frames sampled by default when analyzing a sequence range.
pub const DEFAULT_MAX_FRAMES: usize = 120;
/// Hard cap on analyzed frames per call.
pub const MAX_ANALYSIS_FRAMES: usize = 480;
/// 1 / sqrt(6): exact variance normalization for discrete 2nd difference `[1, -2, 1]`.
const INV_SQRT_6: f64 = 0.408_248_290_463_863_1;
/// Normal distribution consistency factor for MAD: `1 / Phi^{-1}(0.75)`.
const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;
/// Watson (1986) biphasic photopic TCSF time constants and cascade orders.
const WATSON_TAU1: f64 = 0.00494;
const WATSON_N1: i32 = 9;
const WATSON_TAU2: f64 = 0.00658;
const WATSON_N2: i32 = 10;

/// Options controlling temporal flicker & shimmer analysis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlickerOptions {
    /// Maximum frames to evaluate over the requested range (`3..=480`).
    pub max_frames: usize,
    /// Enable $\mathrm{PGL}(3)$ homography compensation on moving-camera shots (strictly residual-gated).
    pub compensate_camera: bool,
    /// Include horizontal-thirds (`top`, `middle`, `bottom`) regional flicker breakdown.
    pub regions: bool,
}

impl Default for FlickerOptions {
    fn default() -> Self {
        Self {
            max_frames: DEFAULT_MAX_FRAMES,
            compensate_camera: true,
            regions: true,
        }
    }
}

/// An isolated temporal excursion (single-frame pop/glitch) inside a continuous shot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlickerExcursion {
    pub frame: usize,
    pub at: f64,
    pub delta_lstar: f64,
    pub sigma_ratio: f64,
}

/// Regional (horizontal third) global flicker summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionFlicker {
    pub name: String,
    pub robust_lstar: f64,
    pub rms_lstar: f64,
    pub unrender_rms_u8: f64,
}

/// Temporal stability metrics for one continuous shot segment between editorial cuts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlickerSegment {
    pub start_frame: usize,
    pub end_frame: usize,
    pub start_sec: f64,
    pub end_sec: f64,
    pub tcsf_rms_lstar: f64,
    pub robust_global_lstar: f64,
    pub global_rms_lstar: f64,
    pub local_shimmer_lstar: f64,
    pub total_rms_lstar: f64,
}

/// Complete temporal stability report across a clip or sequence range.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlickerReport {
    pub frames: usize,
    pub fps: f64,
    pub camera_compensated_frames: usize,
    pub cuts: Vec<usize>,
    /// Continuous-time Watson TCSF-weighted perceptual flicker RMS ($\Delta L^*$), rate-invariant.
    pub tcsf_rms_lstar: f64,
    /// 50%-breakdown MAD scale of global lightness curvature ($\Delta L^*$).
    pub robust_global_lstar: f64,
    /// L2 RMS of global coherent lightness curvature ($\Delta L^*$) inside continuous shots.
    pub global_rms_lstar: f64,
    /// L2 RMS of orthogonal local texture shimmer/boiling ($\Delta L^*$) inside continuous shots.
    pub local_shimmer_lstar: f64,
    /// Total material curvature RMS ($\Delta L^*$): satisfies `total² ≈ global² + local²`.
    pub total_rms_lstar: f64,
    /// Baseline `unrender`-style raw 8-bit sRGB second-difference RMS for comparison.
    pub unrender_rms_u8: f64,
    pub regions: Vec<RegionFlicker>,
    pub segments: Vec<FlickerSegment>,
    pub excursions: Vec<FlickerExcursion>,
    /// High-level diagnosis: `"stable"`, `"global_flicker"`, `"local_shimmer"`,
    /// `"mixed_instability"`, or `"isolated_glitches"`.
    pub verdict: String,
}

/// Raw (unnormalized) magnitude of the Watson (1986) biphasic continuous-time TCSF at `freq_hz`.
fn watson_raw_mag(freq_hz: f64) -> f64 {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return 0.0;
    }
    let w = 2.0 * PI * freq_hz;
    let inv_pow = |tau: f64, n: i32| -> (f64, f64) {
        let wt = w * tau;
        let r = (1.0 + wt * wt).sqrt().powi(-n);
        let theta = -(n as f64) * wt.atan();
        (r * theta.cos(), r * theta.sin())
    };
    let (re1, im1) = inv_pow(WATSON_TAU1, WATSON_N1);
    let (re2, im2) = inv_pow(WATSON_TAU2, WATSON_N2);
    (re1 - re2).hypot(im1 - im2)
}

/// Peak magnitude of [`watson_raw_mag`] over `[0, 60]` Hz (peak sits at ~8.55 Hz).
fn watson_peak() -> f64 {
    static PEAK: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *PEAK.get_or_init(|| {
        (0..=1200)
            .map(|i| watson_raw_mag(i as f64 * 0.05))
            .fold(1e-12_f64, f64::max)
    })
}

/// Continuous-time Watson (1986) Temporal Contrast Sensitivity Function magnitude at `freq_hz`,
/// normalized to peak `1.0` (~8.55 Hz) with exact `0.0` DC response.
pub fn watson_tcsf_gain(freq_hz: f64) -> f64 {
    (watson_raw_mag(freq_hz) / watson_peak()).clamp(0.0, 1.0)
}

#[inline]
fn srgb_u8_to_linear(v: u8) -> f64 {
    let u = f64::from(v) / 255.0;
    if u <= 0.04045 {
        u / 12.92
    } else {
        ((u + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_y_to_lstar(y: f64) -> f64 {
    let y = y.max(0.0);
    const EPS: f64 = 216.0 / 24389.0; // (6/29)^3
    const KAPPA: f64 = 24389.0 / 27.0; // (29/3)^3
    let f = if y > EPS {
        y.cbrt()
    } else {
        (KAPPA * y + 16.0) / 116.0
    };
    116.0 * f - 16.0
}

#[inline]
fn rgba_pixel_lstar_and_u8(r: u8, g: u8, b: u8) -> (f32, f64) {
    let y_lin = 0.2126 * srgb_u8_to_linear(r)
        + 0.7152 * srgb_u8_to_linear(g)
        + 0.0722 * srgb_u8_to_linear(b);
    let lstar = linear_y_to_lstar(y_lin) as f32;
    let gray_u8 = (0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b))
        .round()
        .clamp(0.0, 255.0);
    (lstar, gray_u8)
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn round4(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    ((v * 10_000.0).round() / 10_000.0) + 0.0
}

fn sample_lstar_bilinear(plane: &[f32], w: usize, h: usize, x: f64, y: f64) -> Option<f64> {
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
    let v00 = f64::from(plane[y0 * w + x0]);
    let v10 = f64::from(plane[y0 * w + x1]);
    let v01 = f64::from(plane[y1 * w + x0]);
    let v11 = f64::from(plane[y1 * w + x1]);
    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    Some(top + (bot - top) * fy)
}

fn build_pyramid(lstar: &[f32], w: usize, h: usize) -> GrayPyramid {
    let data: Vec<f32> = lstar.iter().map(|v| (v * 0.01).clamp(0.0, 1.0)).collect();
    GrayPyramid::from_plane(Plane { w, h, ch: 1, data }, 3)
}

fn fit_triplet_homography(
    pyr_cur: &GrayPyramid,
    pyr_other: &GrayPyramid,
    corners: &[[f64; 2]],
    w: usize,
    h: usize,
) -> Option<Homography> {
    if corners.len() < 8 {
        return None;
    }
    let opts = LkOpts {
        radius: 5,
        iterations: 15,
        epsilon: 1e-3,
        fb_max: 1.25,
        ..LkOpts::default()
    };
    let tracked = klt_track(pyr_cur, pyr_other, corners, None, &opts);
    let mut from = Vec::new();
    let mut to = Vec::new();
    for (p, q) in corners.iter().zip(tracked) {
        if let Some(q) = q {
            from.push(*p);
            to.push(q);
        }
    }
    if from.len() < 8 {
        return None;
    }
    let (h_mat, inliers) = fit_robustly(&from, &to, 1.5)?;
    let inlier_count = inliers.iter().filter(|&&ok| ok).count();
    if inlier_count < 8 {
        return None;
    }
    let max_shift = (w.max(h) as f64) * 0.35;
    if !is_plausible_homography(&h_mat, w as f64, h as f64, max_shift) {
        return None;
    }
    Some(h_mat)
}

/// Evaluate global $\bar{a}_t$ and orthogonal local variance $\|a_t - \bar{a}_t\|_{L^2}^2$ on
/// a triplet `(prev, cur, next)`, using exact two-pass centering to preserve `total² == global² + local²`.
fn triplet_eulerian(prev: &[f32], cur: &[f32], next: &[f32]) -> (f64, f64, f64) {
    let n = cur.len().max(1) as f64;
    let mut sum_a = 0.0_f64;
    for i in 0..cur.len() {
        let a = INV_SQRT_6 * (f64::from(next[i]) - 2.0 * f64::from(cur[i]) + f64::from(prev[i]));
        sum_a += a;
    }
    let mean_a = sum_a / n;
    let mut sum_local2 = 0.0_f64;
    for i in 0..cur.len() {
        let a = INV_SQRT_6 * (f64::from(next[i]) - 2.0 * f64::from(cur[i]) + f64::from(prev[i]));
        let d = a - mean_a;
        sum_local2 += d * d;
    }
    let local_var = sum_local2 / n;
    let total_var = mean_a * mean_a + local_var;
    (mean_a, local_var, total_var)
}

fn triplet_lagrangian(
    prev: &[f32],
    cur: &[f32],
    next: &[f32],
    w: usize,
    h: usize,
    h_to_prev: &Homography,
    h_to_next: &Homography,
) -> Option<(f64, f64, f64)> {
    let margin = 2usize;
    if w <= 2 * margin || h <= 2 * margin {
        return None;
    }
    let mut samples = Vec::with_capacity((w - 2 * margin) * (h - 2 * margin));
    let mut sum_a = 0.0_f64;
    for y in margin..(h - margin) {
        let yf = y as f64 + 0.5;
        let row = y * w;
        for x in margin..(w - margin) {
            // `corners_inside` and KLT track pixel centers `(x + 0.5, y + 0.5)`.
            let p = [x as f64 + 0.5, yf];
            let p_prev = h_to_prev.apply(p);
            let p_next = h_to_next.apply(p);
            let Some(v_prev) = sample_lstar_bilinear(prev, w, h, p_prev[0] - 0.5, p_prev[1] - 0.5)
            else {
                continue;
            };
            let Some(v_next) = sample_lstar_bilinear(next, w, h, p_next[0] - 0.5, p_next[1] - 0.5)
            else {
                continue;
            };
            let a = INV_SQRT_6 * (v_next - 2.0 * f64::from(cur[row + x]) + v_prev);
            sum_a += a;
            samples.push(a);
        }
    }
    let inner_total = (w - 2 * margin) * (h - 2 * margin);
    if samples.len() * 2 < inner_total {
        return None;
    }
    let n = samples.len() as f64;
    let mean_a = sum_a / n;
    let local_var = samples
        .iter()
        .map(|&a| {
            let d = a - mean_a;
            d * d
        })
        .sum::<f64>()
        / n;
    let total_var = mean_a * mean_a + local_var;
    Some((mean_a, local_var, total_var))
}

/// Compute continuous-time Watson TCSF-weighted flicker energy via Hann-windowed DFT & Parseval.
fn segment_tcsf_energy(means: &[f64], fps: f64) -> f64 {
    let n = means.len();
    if n < 3 || !fps.is_finite() || fps <= 0.0 {
        return 0.0;
    }
    // Linear detrend so constant offset and smooth linear exposure fades lie in the kernel.
    let nf = n as f64;
    let mx = 0.5 * (nf - 1.0);
    let my = means.iter().sum::<f64>() / nf;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (i, &m) in means.iter().enumerate() {
        let dx = i as f64 - mx;
        sxx += dx * dx;
        sxy += dx * (m - my);
    }
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    let intercept = my - slope * mx;

    // Use a DFT-periodic Hann window (`denom = N`) for `N >= 6`, and rectangular (`w = 1`) for
    // very short segments (`N < 6`) where Hann would zero endpoints and leak energy to DC.
    let mut xw = Vec::with_capacity(n);
    let mut win_energy = 0.0;
    for (i, &m) in means.iter().enumerate() {
        let detrended = m - (slope * i as f64 + intercept);
        let w = if n >= 6 {
            0.5 - 0.5 * (2.0 * PI * i as f64 / nf).cos()
        } else {
            1.0
        };
        win_energy += w * w;
        xw.push(detrended * w);
    }
    let u = (win_energy / nf).max(1e-12);

    let mut energy = 0.0;
    let half = n / 2;
    for k in 1..=half {
        let freq = k as f64 * fps / nf;
        let gain = watson_tcsf_gain(freq);
        if gain <= 0.0 {
            continue;
        }
        let step = 2.0 * PI * k as f64 / nf;
        let mut re = 0.0;
        let mut im = 0.0;
        for (idx, &val) in xw.iter().enumerate() {
            let angle = step * idx as f64;
            re += val * angle.cos();
            im -= val * angle.sin();
        }
        let mag2 = re * re + im * im;
        let one_sided = if n.is_multiple_of(2) && k == half {
            1.0
        } else {
            2.0
        };
        energy += one_sided * (gain * gain) * mag2 / (u * nf * nf);
    }
    energy.max(0.0)
}

fn frame_mad(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from((*x - *y).abs()))
        .sum::<f64>()
        / a.len().max(1) as f64
}

/// Detect photometric hard cuts (large isolated mean or pixel-MAD jumps) and merge with `known_cuts`.
fn detect_cuts(lstar_frames: &[Vec<f32>], means: &[f64], known_cuts: &[usize]) -> Vec<usize> {
    let t = lstar_frames.len();
    let known_set: BTreeSet<usize> = known_cuts
        .iter()
        .copied()
        .filter(|&c| c > 0 && c < t)
        .collect();
    let mut cuts = known_set.clone();
    if t < 3 {
        return cuts.into_iter().collect();
    }
    let mut d_mean = Vec::with_capacity(t - 1);
    let mut d_mad = Vec::with_capacity(t - 1);
    for i in 0..(t - 1) {
        d_mean.push((means[i + 1] - means[i]).abs());
        d_mad.push(frame_mad(&lstar_frames[i], &lstar_frames[i + 1]));
    }
    let sigma_mean = if t == 3 {
        d_mean.iter().copied().fold(f64::INFINITY, f64::min) * MAD_TO_SIGMA
    } else {
        median_f64(&d_mean) * MAD_TO_SIGMA
    };
    let sigma_mad = if t == 3 {
        d_mad.iter().copied().fold(f64::INFINITY, f64::min) * MAD_TO_SIGMA
    } else {
        median_f64(&d_mad) * MAD_TO_SIGMA
    };
    let mean_thresh = (6.0 * sigma_mean).max(10.0);
    let mad_thresh = (6.0 * sigma_mad).max(18.0);
    let mut photo_cuts = BTreeSet::new();
    for i in 0..(t - 1) {
        if d_mean[i] > mean_thresh || d_mad[i] > mad_thresh {
            photo_cuts.insert(i + 1);
        }
    }
    // Reject adjacent photometric cut pairs `(k, k+1)` (not in `known_cuts`) when frames `k-1`
    // and `k+1` are continuous: that pattern is a single-frame flash/glitch, not two editorial cuts!
    let mut skip = BTreeSet::new();
    for &k in &photo_cuts {
        if k + 1 < t
            && photo_cuts.contains(&(k + 1))
            && !known_set.contains(&k)
            && !known_set.contains(&(k + 1))
            && (means[k + 1] - means[k - 1]).abs() <= mean_thresh
            && frame_mad(&lstar_frames[k - 1], &lstar_frames[k + 1]) <= mad_thresh
        {
            skip.insert(k);
            skip.insert(k + 1);
        }
    }
    for k in photo_cuts {
        if !skip.contains(&k) {
            cuts.insert(k);
        }
    }
    cuts.into_iter().collect()
}

/// Baseline `unrender`-style raw 8-bit sRGB second-difference RMS on a scalar trace.
fn raw_second_diff_rms(trace: &[f64]) -> f64 {
    if trace.len() < 3 {
        return 0.0;
    }
    let n = (trace.len() - 2) as f64;
    let sum2: f64 = (1..trace.len() - 1)
        .map(|t| {
            let d2 = trace[t + 1] - 2.0 * trace[t] + trace[t - 1];
            d2 * d2
        })
        .sum();
    (sum2 / n).sqrt()
}

/// Analyze temporal stability directly on a sequence of RGBA8 frames (`width * height * 4` bytes each).
pub fn analyze_rgba_frames(
    frames: &[&[u8]],
    width: usize,
    height: usize,
    fps: f64,
    known_cuts: &[usize],
    opts: &FlickerOptions,
) -> FlickerReport {
    let n_frames = frames.len();
    let fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        24.0
    };
    let checked_bytes = width.checked_mul(height).and_then(|p| p.checked_mul(4));
    let pixels = width.saturating_mul(height);
    if n_frames < 3
        || pixels == 0
        || checked_bytes.is_none_or(|bytes| frames.iter().any(|f| f.len() < bytes))
    {
        return FlickerReport {
            frames: n_frames,
            fps: round4(fps),
            camera_compensated_frames: 0,
            cuts: Vec::new(),
            tcsf_rms_lstar: 0.0,
            robust_global_lstar: 0.0,
            global_rms_lstar: 0.0,
            local_shimmer_lstar: 0.0,
            total_rms_lstar: 0.0,
            unrender_rms_u8: 0.0,
            regions: Vec::new(),
            segments: Vec::new(),
            excursions: Vec::new(),
            verdict: "stable".to_owned(),
        };
    }

    // 1. Convert frames once to perceptual CIE L* planes + 8-bit sRGB gray regional means.
    let mut lstar_frames: Vec<Vec<f32>> = Vec::with_capacity(n_frames);
    let mut whole_means_lstar = Vec::with_capacity(n_frames);
    let mut whole_means_u8 = Vec::with_capacity(n_frames);
    let third_h1 = height / 3;
    let third_h2 = (2 * height) / 3;
    let mut region_lstar = [
        Vec::with_capacity(n_frames),
        Vec::with_capacity(n_frames),
        Vec::with_capacity(n_frames),
    ];
    let mut region_u8 = [
        Vec::with_capacity(n_frames),
        Vec::with_capacity(n_frames),
        Vec::with_capacity(n_frames),
    ];

    for rgba in frames {
        let mut lstar = Vec::with_capacity(pixels);
        let mut sum_l = 0.0_f64;
        let mut sum_u8 = 0.0_f64;
        let mut reg_l = [0.0_f64; 3];
        let mut reg_u = [0.0_f64; 3];
        let mut reg_c = [0usize; 3];
        for y in 0..height {
            let r_idx = if y < third_h1 {
                0
            } else if y < third_h2 {
                1
            } else {
                2
            };
            let row_off = y * width * 4;
            for x in 0..width {
                let off = row_off + x * 4;
                let (ls, g8) = rgba_pixel_lstar_and_u8(rgba[off], rgba[off + 1], rgba[off + 2]);
                lstar.push(ls);
                let lsd = f64::from(ls);
                sum_l += lsd;
                sum_u8 += g8;
                reg_l[r_idx] += lsd;
                reg_u[r_idx] += g8;
                reg_c[r_idx] += 1;
            }
        }
        lstar_frames.push(lstar);
        whole_means_lstar.push(sum_l / pixels as f64);
        whole_means_u8.push(sum_u8 / pixels as f64);
        for k in 0..3 {
            let denom = reg_c[k].max(1) as f64;
            region_lstar[k].push(reg_l[k] / denom);
            region_u8[k].push(reg_u[k] / denom);
        }
    }

    let unrender_rms_u8 = raw_second_diff_rms(&whole_means_u8);
    let cuts = detect_cuts(&lstar_frames, &whole_means_lstar, known_cuts);

    // 2. Partition into continuous shot segments.
    let mut bounds = Vec::with_capacity(cuts.len() + 2);
    bounds.push(0);
    bounds.extend_from_slice(&cuts);
    bounds.push(n_frames);

    let can_compensate = opts.compensate_camera && width >= 24 && height >= 24;
    let pyramids: Vec<Option<GrayPyramid>> = if can_compensate {
        lstar_frames
            .iter()
            .map(|ls| Some(build_pyramid(ls, width, height)))
            .collect()
    } else {
        vec![None; n_frames]
    };

    let full_quad = [
        [0.0, 0.0],
        [width as f64, 0.0],
        [width as f64, height as f64],
        [0.0, height as f64],
    ];

    let mut all_global_a: Vec<(usize, f64)> = Vec::new();
    let mut all_local_var: Vec<f64> = Vec::new();
    let mut all_total_var: Vec<f64> = Vec::new();
    let mut compensated_count = 0usize;
    let mut segments = Vec::new();
    let mut weighted_tcsf_energy = 0.0_f64;
    let mut weighted_tcsf_frames = 0usize;

    let mut region_a: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];

    for win in bounds.windows(2) {
        let (start, end) = (win[0], win[1]);
        let seg_len = end.saturating_sub(start);
        if seg_len < 3 {
            continue;
        }
        let mut seg_global_a = Vec::with_capacity(seg_len - 2);
        let mut seg_local_var = Vec::with_capacity(seg_len - 2);
        let mut seg_total_var = Vec::with_capacity(seg_len - 2);

        for t in (start + 1)..(end - 1) {
            let (mut g, mut lv, mut tv) =
                triplet_eulerian(&lstar_frames[t - 1], &lstar_frames[t], &lstar_frames[t + 1]);
            let euler_rms = tv.sqrt();

            if can_compensate
                && euler_rms >= 0.05
                && let (Some(p_prev), Some(p_cur), Some(p_next)) =
                    (&pyramids[t - 1], &pyramids[t], &pyramids[t + 1])
            {
                let corners = corners_inside(&p_cur.levels[0], &full_quad, 64);
                if let (Some(h_prev), Some(h_next)) = (
                    fit_triplet_homography(p_cur, p_prev, &corners, width, height),
                    fit_triplet_homography(p_cur, p_next, &corners, width, height),
                ) && let Some((lg, llv, ltv)) = triplet_lagrangian(
                    &lstar_frames[t - 1],
                    &lstar_frames[t],
                    &lstar_frames[t + 1],
                    width,
                    height,
                    &h_prev,
                    &h_next,
                ) && ltv.sqrt() < 0.85 * euler_rms
                {
                    g = lg;
                    lv = llv;
                    tv = ltv;
                    compensated_count += 1;
                }
            }

            seg_global_a.push(g);
            seg_local_var.push(lv);
            seg_total_var.push(tv);
            all_global_a.push((t, g));
            all_local_var.push(lv);
            all_total_var.push(tv);

            for k in 0..3 {
                let ra = INV_SQRT_6
                    * (region_lstar[k][t + 1] - 2.0 * region_lstar[k][t] + region_lstar[k][t - 1]);
                region_a[k].push(ra);
            }
        }

        let tcsf_e = segment_tcsf_energy(&whole_means_lstar[start..end], fps);
        weighted_tcsf_energy += tcsf_e * seg_len as f64;
        weighted_tcsf_frames += seg_len;

        let seg_abs: Vec<f64> = seg_global_a.iter().map(|v| v.abs()).collect();
        let seg_robust = median_f64(&seg_abs) * MAD_TO_SIGMA;
        let seg_global_rms =
            (seg_global_a.iter().map(|v| v * v).sum::<f64>() / seg_global_a.len() as f64).sqrt();
        let seg_local_rms = (seg_local_var.iter().sum::<f64>() / seg_local_var.len() as f64).sqrt();
        let seg_total_rms = (seg_total_var.iter().sum::<f64>() / seg_total_var.len() as f64).sqrt();

        segments.push(FlickerSegment {
            start_frame: start,
            end_frame: end,
            start_sec: round4(start as f64 / fps),
            end_sec: round4(end as f64 / fps),
            tcsf_rms_lstar: round4(tcsf_e.sqrt()),
            robust_global_lstar: round4(seg_robust),
            global_rms_lstar: round4(seg_global_rms),
            local_shimmer_lstar: round4(seg_local_rms),
            total_rms_lstar: round4(seg_total_rms),
        });
    }

    let tcsf_rms = if weighted_tcsf_frames > 0 {
        (weighted_tcsf_energy / weighted_tcsf_frames as f64).sqrt()
    } else {
        0.0
    };
    let abs_global: Vec<f64> = all_global_a.iter().map(|(_, v)| v.abs()).collect();
    let robust_global = median_f64(&abs_global) * MAD_TO_SIGMA;
    let global_rms = if !all_global_a.is_empty() {
        (all_global_a.iter().map(|(_, v)| v * v).sum::<f64>() / all_global_a.len() as f64).sqrt()
    } else {
        0.0
    };
    let local_shimmer = if !all_local_var.is_empty() {
        (all_local_var.iter().sum::<f64>() / all_local_var.len() as f64).sqrt()
    } else {
        0.0
    };
    let total_rms = if !all_total_var.is_empty() {
        (all_total_var.iter().sum::<f64>() / all_total_var.len() as f64).sqrt()
    } else {
        0.0
    };

    // 3. Isolated temporal excursions (single-frame pops / flashes inside continuous shots).
    let excursion_floor = (3.5 * robust_global).max(0.5);
    let mut excursions: Vec<FlickerExcursion> = all_global_a
        .iter()
        .filter(|&&(_, delta)| delta.abs() > excursion_floor)
        .map(|&(frame, delta)| FlickerExcursion {
            frame,
            at: round4(frame as f64 / fps),
            delta_lstar: round4(delta),
            sigma_ratio: round4(delta.abs() / robust_global.max(0.05)),
        })
        .collect();
    excursions.sort_by(|a, b| b.delta_lstar.abs().total_cmp(&a.delta_lstar.abs()));
    excursions.truncate(8);

    // 4. Optional regional thirds breakdown (inspired by unrender S5 image-thirds trace).
    let regions = if opts.regions && height >= 3 {
        let names = ["top", "middle", "bottom"];
        (0..3)
            .map(|k| {
                let abs_r: Vec<f64> = region_a[k].iter().map(|v| v.abs()).collect();
                let rob = median_f64(&abs_r) * MAD_TO_SIGMA;
                let rms = if !region_a[k].is_empty() {
                    (region_a[k].iter().map(|v| v * v).sum::<f64>() / region_a[k].len() as f64)
                        .sqrt()
                } else {
                    0.0
                };
                RegionFlicker {
                    name: names[k].to_owned(),
                    robust_lstar: round4(rob),
                    rms_lstar: round4(rms),
                    unrender_rms_u8: round4(raw_second_diff_rms(&region_u8[k])),
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let global_high = tcsf_rms >= 0.45 || robust_global >= 0.65;
    let local_high = local_shimmer >= 1.25;
    let verdict = match (global_high, local_high, !excursions.is_empty()) {
        (true, true, _) => "mixed_instability",
        (true, false, _) => "global_flicker",
        (false, true, _) => "local_shimmer",
        (false, false, true) => "isolated_glitches",
        (false, false, false) => "stable",
    }
    .to_owned();

    FlickerReport {
        frames: n_frames,
        fps: round4(fps),
        camera_compensated_frames: compensated_count,
        cuts,
        tcsf_rms_lstar: round4(tcsf_rms),
        robust_global_lstar: round4(robust_global),
        global_rms_lstar: round4(global_rms),
        local_shimmer_lstar: round4(local_shimmer),
        total_rms_lstar: round4(total_rms),
        unrender_rms_u8: round4(unrender_rms_u8),
        regions,
        segments,
        excursions,
        verdict,
    }
}

/// Analyze temporal stability over `[from, to)` of a sequence in `project`.
pub fn analyze_sequence(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    from: Time,
    to: Time,
    opts: &FlickerOptions,
) -> Result<FlickerReport> {
    let target = gauge_model::program::program_sequence(project, sequence)?;
    let duration = target.duration();
    if !duration.is_positive() {
        return Err(EngineError::msg(format!(
            "sequence `{}` is empty",
            target.id
        )));
    }
    let start_f = from.flicks().clamp(0, duration.flicks());
    let end_f = to.flicks().clamp(start_f, duration.flicks());
    let frame_flicks = target.rate.frame_duration().flicks().max(1);
    let total_frames = ((end_f - start_f) / frame_flicks).max(0) as usize;
    let limit = opts.max_frames.clamp(3, MAX_ANALYSIS_FRAMES);
    let count = total_frames.min(limit);
    if count < 3 {
        return Err(EngineError::msg(
            "temporal flicker analysis requires at least 3 frames in range",
        ));
    }

    let compositor = Compositor::new(
        project,
        catalog,
        &ComposeOptions {
            sequence: Some(target.id.to_string()),
            ..ComposeOptions::default()
        },
    )?;
    let (cw, _) = compositor.size();
    let scale = (ANALYSIS_MAX_WIDTH / f64::from(cw.max(1))).clamp(0.05, 1.0);
    let fps = f64::from(target.rate.num()) / f64::from(target.rate.den().max(1));

    // Extract known editorial cut indices from Layer-E cuts, Layer-P media sources, and legacy video tracks.
    let mut known_cuts = BTreeSet::new();
    let mut add_boundary = |boundary: i64| {
        if boundary > start_f && boundary < end_f {
            let idx = ((boundary - start_f) as u64).div_ceil(frame_flicks as u64) as usize;
            if idx > 0 && idx < count {
                known_cuts.insert(idx);
            }
        }
    };
    if let Some(world) = &target.world {
        if let Some(out) = &world.output {
            for cut in &out.cuts {
                add_boundary(cut.out_start_flicks);
                add_boundary(cut.out_end_flicks());
            }
        }
        if let Some(phys) = &world.physics {
            for src in phys.media_sources.iter().filter(|m| m.enabled) {
                add_boundary(src.start_flicks);
                if let Some(dur) = src.duration_flicks {
                    add_boundary(src.start_flicks.saturating_add(dur));
                }
            }
        }
    }
    for track in &target.tracks {
        if track.kind != TrackKind::Video || !track.enabled {
            continue;
        }
        for clip in &track.clips {
            add_boundary(clip.start.flicks());
            add_boundary(clip.end().flicks());
        }
    }

    let mut rendered = Vec::with_capacity(count);
    let mut dims = (0usize, 0usize);
    for i in 0..count {
        let t = Time::from_flicks(start_f + i as i64 * frame_flicks);
        let frame = compositor.frame(t, scale);
        dims = (frame.width as usize, frame.height as usize);
        rendered.push(frame.rgba);
    }
    let slices: Vec<&[u8]> = rendered.iter().map(Vec::as_slice).collect();
    let cuts_vec: Vec<usize> = known_cuts.into_iter().collect();
    Ok(analyze_rgba_frames(
        &slices, dims.0, dims.1, fps, &cuts_vec, opts,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lstar_to_srgb_u8(lstar: f64) -> u8 {
        let l = lstar.clamp(0.0, 100.0);
        let f = (l + 16.0) / 116.0;
        let delta = 6.0 / 29.0;
        let y = if f > delta {
            f * f * f
        } else {
            3.0 * delta * delta * (f - 4.0 / 29.0)
        };
        let s = if y <= 0.0031308 {
            y * 12.92
        } else {
            1.055 * y.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    }

    fn const_rgba(lstar: f64, w: usize, h: usize) -> Vec<u8> {
        let g = lstar_to_srgb_u8(lstar);
        let mut out = vec![0u8; w * h * 4];
        for px in out.as_chunks_mut::<4>().0 {
            px[0] = g;
            px[1] = g;
            px[2] = g;
            px[3] = 255;
        }
        out
    }

    #[test]
    fn tcsf_is_sampling_rate_invariant_for_10hz_flicker() {
        let opts = FlickerOptions {
            compensate_camera: false,
            ..Default::default()
        };
        let mut tcsf_vals = Vec::new();
        let mut unrender_vals = Vec::new();
        for &fps in &[24.0_f64, 30.0, 60.0] {
            let n = (2.0 * fps).round() as usize;
            let frames: Vec<Vec<u8>> = (0..n)
                .map(|t| {
                    let l = 50.0 + 3.0 * (2.0 * PI * 10.0 * t as f64 / fps).sin();
                    const_rgba(l, 24, 24)
                })
                .collect();
            let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let rep = analyze_rgba_frames(&slices, 24, 24, fps, &[], &opts);
            tcsf_vals.push(rep.tcsf_rms_lstar);
            unrender_vals.push(rep.unrender_rms_u8);
            assert_eq!(rep.verdict, "global_flicker");
        }
        // Baseline unrender varies by >3x between 24fps and 60fps; Gauge TCSF stays within 5%.
        assert!(unrender_vals[0] > 3.0 * unrender_vals[2]);
        let min_t = tcsf_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let max_t = tcsf_vals.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            (max_t - min_t) / max_t < 0.05,
            "TCSF should be sampling-rate invariant across 24/30/60 fps: {tcsf_vals:?}"
        );
    }

    #[test]
    fn hard_cut_does_not_contaminate_flicker_while_unrender_explodes() {
        let mut frames = Vec::new();
        for _ in 0..24 {
            frames.push(const_rgba(35.0, 24, 24));
        }
        for _ in 0..24 {
            frames.push(const_rgba(75.0, 24, 24));
        }
        let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        let rep = analyze_rgba_frames(&slices, 24, 24, 24.0, &[], &FlickerOptions::default());
        assert_eq!(rep.cuts, vec![24]);
        assert!(rep.unrender_rms_u8 > 15.0, "baseline should spike on cut");
        assert!(rep.tcsf_rms_lstar < 0.01);
        assert!(rep.global_rms_lstar < 0.01);
        assert_eq!(rep.verdict, "stable");
    }

    #[test]
    fn single_frame_flash_is_reported_as_isolated_glitch_not_adjacent_cuts() {
        let mut frames: Vec<Vec<u8>> = (0..24).map(|_| const_rgba(45.0, 24, 24)).collect();
        // Single +35 L* flash at frame 12.
        frames[12] = const_rgba(80.0, 24, 24);
        let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        let rep = analyze_rgba_frames(&slices, 24, 24, 24.0, &[], &FlickerOptions::default());
        assert!(
            rep.cuts.is_empty(),
            "single-frame flash must not be dropped as two adjacent cuts: {rep:?}"
        );
        assert!(
            rep.excursions.iter().any(|e| e.frame == 12),
            "flash frame 12 must appear in excursions: {rep:?}"
        );
        assert_ne!(rep.verdict, "stable");
    }

    #[test]
    fn orthogonal_decomposition_detects_zero_mean_spatial_boiling_and_obeys_pythagoras() {
        let (w, h) = (32, 32);
        let frames: Vec<Vec<u8>> = (0..36)
            .map(|t| {
                let mut buf = vec![0u8; w * h * 4];
                for y in 0..h {
                    for x in 0..w {
                        let sign = if (x + y + t) % 2 == 0 { 1.0 } else { -1.0 };
                        let g = lstar_to_srgb_u8(50.0 + 3.0 * sign);
                        let off = (y * w + x) * 4;
                        buf[off] = g;
                        buf[off + 1] = g;
                        buf[off + 2] = g;
                        buf[off + 3] = 255;
                    }
                }
                buf
            })
            .collect();
        let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        let opts = FlickerOptions {
            compensate_camera: false,
            ..Default::default()
        };
        let rep = analyze_rgba_frames(&slices, w, h, 24.0, &[], &opts);
        // unrender is completely blind to zero-mean spatial boiling.
        assert!(rep.unrender_rms_u8 < 0.05);
        assert!(rep.global_rms_lstar < 0.05);
        assert!(rep.local_shimmer_lstar > 4.0);
        assert_eq!(rep.verdict, "local_shimmer");
        // Pythagorean identity: total² == global² + local².
        let lhs = rep.total_rms_lstar * rep.total_rms_lstar;
        let rhs = rep.global_rms_lstar * rep.global_rms_lstar
            + rep.local_shimmer_lstar * rep.local_shimmer_lstar;
        assert!(
            (lhs - rhs).abs() < 0.01,
            "Pythagorean L2 identity broken: total²={lhs} vs global²+local²={rhs}"
        );
    }

    #[test]
    fn homography_compensation_suppresses_false_shimmer_on_panning_camera() {
        let (w, h) = (80, 64);
        let canvas_w = w + 120;
        // Rich textured canvas with corners at multiple scales so KLT + RANSAC locks cleanly.
        let mut canvas = vec![0u8; canvas_w * h];
        for y in 0..h {
            for x in 0..canvas_w {
                let v = 50.0
                    + 18.0 * (x as f64 * 0.27).sin() * (y as f64 * 0.31).cos()
                    + 12.0 * ((x as f64 * 0.13 + y as f64 * 0.19).cos());
                canvas[y * canvas_w + x] = lstar_to_srgb_u8(v);
            }
        }
        let frames: Vec<Vec<u8>> = (0..18)
            .map(|t| {
                let dx = t * 2;
                let mut buf = vec![0u8; w * h * 4];
                for y in 0..h {
                    for x in 0..w {
                        let g = canvas[y * canvas_w + x + dx];
                        let off = (y * w + x) * 4;
                        buf[off] = g;
                        buf[off + 1] = g;
                        buf[off + 2] = g;
                        buf[off + 3] = 255;
                    }
                }
                buf
            })
            .collect();
        let slices: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        let uncomp = analyze_rgba_frames(
            &slices,
            w,
            h,
            24.0,
            &[],
            &FlickerOptions {
                compensate_camera: false,
                ..Default::default()
            },
        );
        let comp = analyze_rgba_frames(
            &slices,
            w,
            h,
            24.0,
            &[],
            &FlickerOptions {
                compensate_camera: true,
                ..Default::default()
            },
        );
        assert!(
            comp.camera_compensated_frames > 0,
            "expected homography compensation to engage on panning footage"
        );
        assert!(
            comp.local_shimmer_lstar < 0.35 * uncomp.local_shimmer_lstar,
            "Lagrangian compensation should suppress pan false shimmer: comp={} vs uncomp={}",
            comp.local_shimmer_lstar,
            uncomp.local_shimmer_lstar
        );
    }
}
