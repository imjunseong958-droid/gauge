//! Photometric + projective-geometry shot cut segmentation for camera tracking.
//!
//! Combines:
//! 1. Downsampled luma mean absolute difference (MAD) + 16-bin RGB Bhattacharyya histogram
//!    distance (translation/pan-invariant color divergence that catches dark-to-dark scene cuts).
//! 2. Local-window flash detection (white/black 1–2 frame flashes) with cross-flash geometric
//!    continuity bridging so intra-shot strobe flashes stay intact while flash-cut transitions
//!    split cleanly without contaminating adjacent solves.
//! 3. Projective-geometry second-stage verification (Shi-Tomasi corners + pyramidal KLT
//!    forward-backward tracking + RANSAC planar homography inlier survival) so fast continuous
//!    camera pans and zooms are not falsely split as cuts.

use super::gric::is_plausible_homography;
use crate::planar::{corners_inside, fit_robustly, Homography};
use crate::pyramid;
use gauge_raster::klt::{track, LkOpts};

const HIST_BINS: usize = 16;
const MAX_CORNERS: usize = 120;
const MIN_CORNERS_FOR_GEO: usize = 16;
const FLASH_WINDOW_RADIUS: usize = 3;

/// One coherent shot segment inside a frame sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShotSegment {
    /// Inclusive first non-flash frame index belonging to this shot.
    pub start: usize,
    /// Exclusive end frame index (one past the last non-flash frame belonging to this shot).
    pub end: usize,
    /// Ordered indices of non-flash frames inside `[start, end)`.
    pub frames: Vec<usize>,
}

/// Output of geometric + photometric shot segmentation over a frame sequence.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShotSegmentation {
    /// Coherent shots in chronological order (non-overlapping, monotonically ordered).
    pub segments: Vec<ShotSegment>,
    /// Start frame indices of each new shot after shot 0 (`len == segments.len().saturating_sub(1)`).
    pub cut_indices: Vec<usize>,
    /// Frame indices classified as transient white or black flash frames.
    pub flash_indices: Vec<usize>,
}

/// Pairwise visual + geometric continuity measurements between two frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairMetrics {
    /// Downsampled luma mean absolute difference in `[0, 1]`.
    pub luma_mad: f64,
    /// Mean RGB 16-bin histogram Bhattacharyya distance in `[0, 1]`.
    pub hist_bhattacharyya: f64,
    /// Share of seeded corners surviving forward-backward KLT tracking, when enough corners exist.
    pub klt_survival: Option<f64>,
    /// Share of seeded corners agreeing with a plausible RANSAC homography, when enough corners exist.
    pub homography_inlier_ratio: Option<f64>,
    /// Final hard-cut decision between the pair.
    pub is_cut: bool,
}

struct FrameSummary {
    luma: Vec<f32>,
    mean_luma: f64,
    luma_std: f64,
    hist: [[f64; HIST_BINS]; 3],
    valid: bool,
}

fn summarize_frame(w: usize, h: usize, rgba: &[u8]) -> FrameSummary {
    let dw = w.clamp(1, 96);
    let dh = h.clamp(1, 54);
    let mut luma = vec![0.0f32; dw * dh];
    let mut hist_counts = [[0u32; HIST_BINS]; 3];
    let mut luma_sum = 0.0f64;
    let mut luma_sq_sum = 0.0f64;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return FrameSummary {
            luma,
            mean_luma: 0.0,
            luma_std: 0.0,
            hist: [[0.0; HIST_BINS]; 3],
            valid: false,
        };
    }
    for y in 0..dh {
        let sy = (y * h / dh).min(h - 1);
        for x in 0..dw {
            let sx = (x * w / dw).min(w - 1);
            let o = (sy * w + sx) * 4;
            let r = rgba[o];
            let g = rgba[o + 1];
            let b = rgba[o + 2];
            let y_val =
                (0.299 * f32::from(r) + 0.587 * f32::from(g) + 0.114 * f32::from(b)) / 255.0;
            luma[y * dw + x] = y_val;
            let yf = f64::from(y_val);
            luma_sum += yf;
            luma_sq_sum += yf * yf;
            hist_counts[0][(usize::from(r) * HIST_BINS) >> 8] += 1;
            hist_counts[1][(usize::from(g) * HIST_BINS) >> 8] += 1;
            hist_counts[2][(usize::from(b) * HIST_BINS) >> 8] += 1;
        }
    }
    let inv = 1.0 / (dw * dh) as f64;
    let mean_luma = luma_sum * inv;
    let luma_std = (luma_sq_sum * inv - mean_luma * mean_luma).max(0.0).sqrt();
    let mut hist = [[0.0f64; HIST_BINS]; 3];
    for c in 0..3 {
        for b in 0..HIST_BINS {
            hist[c][b] = f64::from(hist_counts[c][b]) * inv;
        }
    }
    FrameSummary {
        luma,
        mean_luma,
        luma_std,
        hist,
        valid: true,
    }
}

fn luma_mad(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| f64::from((x - y).abs()))
        .sum();
    sum / n as f64
}

fn hist_bhattacharyya(a: &[[f64; HIST_BINS]; 3], b: &[[f64; HIST_BINS]; 3]) -> f64 {
    let mut bc_sum = 0.0;
    for c in 0..3 {
        let mut bc = 0.0;
        for bin in 0..HIST_BINS {
            bc += (a[c][bin] * b[c][bin]).sqrt();
        }
        bc_sum += bc.clamp(0.0, 1.0);
    }
    let mean_bc = (bc_sum / 3.0).clamp(0.0, 1.0);
    (1.0 - mean_bc).max(0.0).sqrt()
}

/// Whether `mean_luma` is an extreme white or black flash relative to surrounding `ref_luma`.
pub fn is_flash_luma(mean_luma: f64, ref_luma: f64) -> bool {
    (mean_luma > 0.87 && mean_luma - ref_luma > 0.22)
        || (mean_luma < 0.03 && ref_luma - mean_luma > 0.18)
}

struct GeoContinuity {
    klt_survival: f64,
    homography_inliers: usize,
    homography_inlier_ratio: f64,
    /// Mean RGB L1 difference in `[0, 1]` over overlapping pixels after warping frame `a` by the
    /// fitted homography onto frame `b` (`None` if no plausible homography was fitted).
    warped_rgb_mad: Option<f64>,
}

/// Evaluate RGB brightness/color constancy `mean |I_b(H(x)) - I_a(x)|` over a coarse interior grid.
/// On true camera motion, warping by `H` collapses pixel error; on coincidental grayscale corner
/// matches across a match-cut (different color palette / lighting), warped RGB error stays high.
fn warped_rgb_mad(
    w: usize,
    h: usize,
    rgba_a: &[u8],
    rgba_b: &[u8],
    hm: &Homography,
) -> Option<f64> {
    let gx = w.clamp(4, 32);
    let gy = h.clamp(4, 18);
    let wf = w as f64;
    let hf = h as f64;
    let mut err_sum = 0.0f64;
    let mut count = 0usize;
    for iy in 1..gy - 1 {
        let ay = ((iy as f64 + 0.5) * hf / gy as f64).clamp(0.0, hf - 1.0);
        let a_yi = ay.round() as usize;
        for ix in 1..gx - 1 {
            let ax = ((ix as f64 + 0.5) * wf / gx as f64).clamp(0.0, wf - 1.0);
            let q = hm.apply([ax, ay]);
            if !q[0].is_finite() || !q[1].is_finite() {
                continue;
            }
            if q[0] < 0.0 || q[0] >= wf - 1.0 || q[1] < 0.0 || q[1] >= hf - 1.0 {
                continue;
            }
            let a_xi = ax.round() as usize;
            let b_xi = q[0].round() as usize;
            let b_yi = q[1].round() as usize;
            let oa = (a_yi * w + a_xi) * 4;
            let ob = (b_yi * w + b_xi) * 4;
            let dr = (f64::from(rgba_a[oa]) - f64::from(rgba_b[ob])).abs();
            let dg = (f64::from(rgba_a[oa + 1]) - f64::from(rgba_b[ob + 1])).abs();
            let db = (f64::from(rgba_a[oa + 2]) - f64::from(rgba_b[ob + 2])).abs();
            err_sum += (dr + dg + db) / (3.0 * 255.0);
            count += 1;
        }
    }
    (count >= 16).then_some(err_sum / count as f64)
}

fn geometric_continuity(
    a: &(usize, usize, Vec<u8>),
    b: &(usize, usize, Vec<u8>),
) -> Option<GeoContinuity> {
    let (w, h, rgba_a) = a;
    let (wb, hb, rgba_b) = b;
    if *w != *wb
        || *h != *hb
        || *w < 24
        || *h < 24
        || rgba_a.len() < w * h * 4
        || rgba_b.len() < w * h * 4
    {
        return None;
    }
    let pyr_a = pyramid(*w, *h, rgba_a);
    let plane_a = pyr_a.levels.first()?;
    let margin = (*w.min(h) as f64 * 0.04).clamp(4.0, 8.0);
    let wf = *w as f64;
    let hf = *h as f64;
    let region = [
        [margin, margin],
        [wf - margin, margin],
        [wf - margin, hf - margin],
        [margin, hf - margin],
    ];
    let seeded = corners_inside(plane_a, &region, MAX_CORNERS);
    if seeded.len() < MIN_CORNERS_FOR_GEO {
        return None;
    }
    let pyr_b = pyramid(*w, *h, rgba_b);
    let opts = LkOpts {
        radius: 5,
        iterations: 20,
        epsilon: 0.005,
        min_eigen: 1e-4,
        fb_max: 1.5,
    };
    let tracked = track(&pyr_a, &pyr_b, &seeded, None, &opts);
    let mut from_pts = Vec::with_capacity(seeded.len());
    let mut to_pts = Vec::with_capacity(seeded.len());
    for (&p0, found) in seeded.iter().zip(tracked) {
        if let Some(p1) = found {
            from_pts.push(p0);
            to_pts.push(p1);
        }
    }
    let klt_survival = from_pts.len() as f64 / seeded.len() as f64;
    let tol = (wf.max(hf) * 0.01).clamp(2.0, 4.0);
    let max_shift = wf.hypot(hf) * 0.65;
    let (homography_inliers, warped_rgb_mad) = if from_pts.len() >= 8 {
        match fit_robustly(&from_pts, &to_pts, tol) {
            Some((hm, inliers)) if is_plausible_homography(&hm, wf, hf, max_shift) => {
                let n_in = inliers.into_iter().filter(|&ok| ok).count();
                let w_mad = warped_rgb_mad(*w, *h, rgba_a, rgba_b, &hm);
                (n_in, w_mad)
            }
            _ => (0, None),
        }
    } else {
        (0, None)
    };
    let homography_inlier_ratio = homography_inliers as f64 / seeded.len() as f64;
    Some(GeoContinuity {
        klt_survival,
        homography_inliers,
        homography_inlier_ratio,
        warped_rgb_mad,
    })
}

fn compare_with_summaries(
    a: &(usize, usize, Vec<u8>),
    b: &(usize, usize, Vec<u8>),
    sa: &FrameSummary,
    sb: &FrameSummary,
) -> PairMetrics {
    if !sa.valid || !sb.valid {
        return PairMetrics {
            luma_mad: 0.0,
            hist_bhattacharyya: 0.0,
            klt_survival: None,
            homography_inlier_ratio: None,
            is_cut: false,
        };
    }
    let d_mad = luma_mad(&sa.luma, &sb.luma);
    let d_bhat = hist_bhattacharyya(&sa.hist, &sb.hist);
    if d_mad <= 0.13 && d_bhat <= 0.26 {
        return PairMetrics {
            luma_mad: d_mad,
            hist_bhattacharyya: d_bhat,
            klt_survival: None,
            homography_inlier_ratio: None,
            is_cut: false,
        };
    }
    if let Some(geo) = geometric_continuity(a, b) {
        // Color constancy check: even if grayscale corners align across a match-cut (similar
        // layout on a different color/lighting scene), a huge RGB histogram shift or high
        // homography-warped RGB residual proves the pair is NOT the same continuous shot.
        let warped_ok = geo.warped_rgb_mad.is_some_and(|wmad| wmad <= 0.12);
        let homography_continuous = geo.homography_inlier_ratio >= 0.26
            && geo.homography_inliers >= 8
            && warped_ok
            && d_bhat < 0.45;
        let parallax_continuous = geo.klt_survival >= 0.45 && d_bhat < 0.36;
        let continuous = homography_continuous || parallax_continuous;
        return PairMetrics {
            luma_mad: d_mad,
            hist_bhattacharyya: d_bhat,
            klt_survival: Some(geo.klt_survival),
            homography_inlier_ratio: Some(geo.homography_inlier_ratio),
            is_cut: !continuous,
        };
    }
    let is_cut = d_mad > 0.18 || d_bhat > 0.35;
    PairMetrics {
        luma_mad: d_mad,
        hist_bhattacharyya: d_bhat,
        klt_survival: None,
        homography_inlier_ratio: None,
        is_cut,
    }
}

/// Measure photometric and geometric continuity between two RGBA8 frames.
pub fn compare_frames(a: &(usize, usize, Vec<u8>), b: &(usize, usize, Vec<u8>)) -> PairMetrics {
    let sa = summarize_frame(a.0, a.1, &a.2);
    let sb = summarize_frame(b.0, b.1, &b.2);
    compare_with_summaries(a, b, &sa, &sb)
}

/// Segment `frames` into coherent shots while excluding transient flash frames.
///
/// - Uses a local-window luma median for flash detection so long dark or bright shots are never
///   misclassified as flashes.
/// - Bridges 1–2 frame flashes geometrically: an intra-shot strobe flash stays one shot (with the
///   flash frame omitted from `ShotSegment::frames`), whereas a flash transition between two
///   different scenes splits cleanly into two shots.
/// - Verifies photometric cut candidates with KLT + RANSAC homography survival so fast camera pans
///   and zooms are not falsely split.
pub fn segment_frames(frames: &[(usize, usize, Vec<u8>)]) -> ShotSegmentation {
    let n = frames.len();
    if n == 0 {
        return ShotSegmentation::default();
    }
    if n < 3 {
        return ShotSegmentation {
            segments: vec![ShotSegment {
                start: 0,
                end: n,
                frames: (0..n).collect(),
            }],
            cut_indices: Vec::new(),
            flash_indices: Vec::new(),
        };
    }

    let summaries: Vec<FrameSummary> = frames
        .iter()
        .map(|(w, h, rgba)| summarize_frame(*w, *h, rgba))
        .collect();

    // Detect transient white/black flashes against the surrounding neighborhood median (excluding
    // frame `i` itself and averaging the two middle values on even window sizes so boundary
    // 2-frame flashes and bright-adjacent 1-frame white flashes are classified cleanly).
    let mut is_flash = vec![false; n];
    let mut flash_indices = Vec::new();
    let mut window = Vec::with_capacity(FLASH_WINDOW_RADIUS * 2);
    for i in 0..n {
        let lo = i.saturating_sub(FLASH_WINDOW_RADIUS);
        let hi = (i + FLASH_WINDOW_RADIUS + 1).min(n);
        window.clear();
        for (j, s) in summaries[lo..hi].iter().enumerate() {
            if lo + j != i {
                window.push(s.mean_luma);
            }
        }
        if window.is_empty() {
            continue;
        }
        window.sort_by(f64::total_cmp);
        let mid = window.len() / 2;
        let ref_luma = if window.len() % 2 == 0 {
            0.5 * (window[mid - 1] + window[mid])
        } else {
            window[mid]
        };
        let s = &summaries[i];
        let uniform_flash =
            (s.mean_luma > 0.95 && s.luma_std < 0.05 && s.mean_luma - ref_luma > 0.08)
                || (s.mean_luma < 0.025 && s.luma_std < 0.03 && ref_luma - s.mean_luma > 0.08);
        if is_flash_luma(s.mean_luma, ref_luma) || uniform_flash {
            is_flash[i] = true;
            flash_indices.push(i);
        }
    }

    // Walk non-flash frames, comparing each against the previous non-flash frame.
    // A long blackout/whiteout (> 2 consecutive flash frames) always forces a shot break;
    // a 1–2 frame flash bridges geometrically if the scenes on either side match.
    let mut segments: Vec<ShotSegment> = Vec::new();
    let mut cut_indices: Vec<usize> = Vec::new();
    let mut cur_frames: Vec<usize> = Vec::new();
    let mut prev_non_flash: Option<usize> = None;

    for i in 0..n {
        if is_flash[i] {
            continue;
        }
        if let Some(prev) = prev_non_flash {
            let flash_gap = i - prev - 1;
            let split = if flash_gap > 2 {
                true
            } else {
                compare_with_summaries(&frames[prev], &frames[i], &summaries[prev], &summaries[i])
                    .is_cut
            };
            if split && !cur_frames.is_empty() {
                let start = cur_frames[0];
                let end = *cur_frames.last().unwrap_or(&start) + 1;
                segments.push(ShotSegment {
                    start,
                    end,
                    frames: std::mem::take(&mut cur_frames),
                });
                cut_indices.push(i);
            }
        }
        cur_frames.push(i);
        prev_non_flash = Some(i);
    }
    if !cur_frames.is_empty() {
        let start = cur_frames[0];
        let end = *cur_frames.last().unwrap_or(&start) + 1;
        segments.push(ShotSegment {
            start,
            end,
            frames: cur_frames,
        });
    }

    // If every single frame was flagged as a flash (degenerate extreme exposure clip), fall back
    // to a single shot covering all frames so callers always receive a valid partition.
    if segments.is_empty() {
        segments.push(ShotSegment {
            start: 0,
            end: n,
            frames: (0..n).collect(),
        });
        flash_indices.clear();
    }

    ShotSegmentation {
        segments,
        cut_indices,
        flash_indices,
    }
}
