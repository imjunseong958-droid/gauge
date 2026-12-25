//! Projective-group ($\mathrm{PGL}(3)$) homography-stabilized zero-model motion background
//! separation for both stationary and moving (panning / tilting / handheld) cameras.
//!
//! When a shot's camera is stationary (`raw_border_mad < 5.5`), this reduces with zero overhead to
//! a parallel per-pixel temporal median. When the camera moves (`raw_border_mad >= 5.5`), we track
//! background Shi-Tomasi corners outside the subject `bbox` across consecutive frames via a
//! 3-level pyramidal inverse-compositional Lucas-Kanade tracker with forward-backward filtering,
//! fit pairwise homographies $\Delta H_{i \to i+1} \in \mathrm{PGL}(3)$ via deterministic RANSAC
//! (`gauge_track::planar::fit_robustly`), compose them to the central reference frame to halve chain
//! drift, build a parallel temporal-median background mosaic, and gate activation on a strict
//! post-compensation border-MAD drop so high-parallax shots are never falsely carved.

use crate::planar::{corners_inside, fit_robustly, is_plausible_homography, Homography};
use gauge_raster::klt::{track as klt_track, GrayPyramid, LkOpts};
use gauge_raster::plane::Plane;
use rayon::prelude::*;

/// Rec.601 analysis luma weights shared with the motion/homography trackers.
const ANALYSIS_LUMA_REC601: [f32; 3] = [0.299, 0.587, 0.114];

#[inline]
pub fn luma_01(r: u8, g: u8, b: u8) -> f32 {
    let [wr, wg, wb] = ANALYSIS_LUMA_REC601;
    (wr * f32::from(r) + wg * f32::from(g) + wb * f32::from(b)) / 255.0
}

pub fn rgba_to_luma_01(rgba: &[u8]) -> Vec<f32> {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|px| luma_01(px[0], px[1], px[2]))
        .collect()
}

pub fn fg_bbox_norm(fg: &[bool], width: usize, height: usize) -> Option<[f64; 4]> {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    let mut any = false;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            if fg[row + x] {
                any = true;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if !any || width == 0 || height == 0 {
        return None;
    }
    Some([
        x0 as f64 / width as f64,
        y0 as f64 / height as f64,
        (x1 + 1) as f64 / width as f64,
        (y1 + 1) as f64 / height as f64,
    ])
}

/// Whether motion-background separation ran directly on a stationary camera or after
/// $\mathrm{PGL}(3)$ homography compensation on a moving camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionBackgroundMode {
    Static,
    HomographyCompensated,
}

/// Result of zero-model background motion separation across sampled video frames.
#[derive(Clone, Debug)]
pub struct MotionEnvelope {
    pub mode: MotionBackgroundMode,
    pub raw_border_mad: f64,
    pub comp_border_mad: f64,
    /// Motion envelope in frame-0 coordinates (`Static`: clip-max; `HomographyCompensated`:
    /// temporally smoothed frame-0 compensated motion map for hint seeding).
    pub env: Vec<f64>,
    /// Per-frame motion map in each frame's own pixel coordinates (for moving-camera pocket
    /// carving, smoothed over a 3-frame homography-warped temporal window so briefly paused limbs
    /// remain intact while moving backgrounds stay near zero).
    pub per_frame: Vec<Vec<f64>>,
    /// Homographies mapping each decoded frame into the central reference frame (`Identity` for
    /// `Static`).
    pub homographies_to_ref: Vec<Homography>,
}

fn luma_pyramid(luma: Vec<f32>, w: usize, h: usize) -> GrayPyramid {
    GrayPyramid::from_plane(
        Plane {
            w,
            h,
            ch: 1,
            data: luma,
        },
        2,
    )
}

#[inline]
fn sample_rgba_bilinear(rgba: &[u8], w: usize, h: usize, x: f64, y: f64) -> Option<[f64; 3]> {
    if x < 0.0 || y < 0.0 || x >= (w - 1) as f64 || y >= (h - 1) as f64 {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let i00 = (y0 * w + x0) * 4;
    let i10 = i00 + 4;
    let i01 = i00 + w * 4;
    let i11 = i01 + 4;
    let mut rgb = [0.0f64; 3];
    for c in 0..3 {
        let v00 = f64::from(rgba[i00 + c]);
        let v10 = f64::from(rgba[i10 + c]);
        let v01 = f64::from(rgba[i01 + c]);
        let v11 = f64::from(rgba[i11 + c]);
        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        rgb[c] = top + (bot - top) * fy;
    }
    Some(rgb)
}

/// Extract well-distributed Shi-Tomasi background corners strictly outside the dilated `bbox`
/// via `gauge_track::planar::corners_inside`.
fn detect_background_corners(plane: &Plane, bbox: [f64; 4]) -> Vec<[f64; 2]> {
    let (w, h) = (plane.w, plane.h);
    if w < 16 || h < 16 {
        return Vec::new();
    }
    let pad = 0.04;
    let bx0 = (bbox[0] - pad).clamp(0.0, 1.0) * w as f64;
    let by0 = (bbox[1] - pad).clamp(0.0, 1.0) * h as f64;
    let bx1 = (bbox[2] + pad).clamp(0.0, 1.0) * w as f64;
    let by1 = (bbox[3] + pad).clamp(0.0, 1.0) * h as f64;
    let m = 4.0;
    let whole = [
        [m, m],
        [w as f64 - m, m],
        [w as f64 - m, h as f64 - m],
        [m, h as f64 - m],
    ];
    corners_inside(plane, &whole, 200)
        .into_iter()
        .filter(|p| !(p[0] >= bx0 && p[0] <= bx1 && p[1] >= by0 && p[1] <= by1))
        .take(120)
        .collect()
}

/// Estimate consecutive background homography $\Delta H_{a \to b} \in \mathrm{PGL}(3)$ using
/// shared `gauge_raster::klt` pyramidal forward-backward LK + deterministic RANSAC (`fit_robustly`).
fn estimate_pair_homography(
    pyr_a: &GrayPyramid,
    pyr_b: &GrayPyramid,
    w: usize,
    h: usize,
    bbox: [f64; 4],
) -> Option<Homography> {
    let plane_a = pyr_a.levels.first()?;
    let corners = detect_background_corners(plane_a, bbox);
    if corners.len() < 10 {
        return None;
    }
    let opts = LkOpts {
        radius: 4,
        iterations: 12,
        epsilon: 0.01,
        min_eigen: 1e-4,
        fb_max: 1.5,
    };
    let tracked = klt_track(pyr_a, pyr_b, &corners, None, &opts);
    let mut from = Vec::with_capacity(corners.len());
    let mut to = Vec::with_capacity(corners.len());
    for (&p, found) in corners.iter().zip(tracked) {
        if let Some(q) = found {
            from.push(p);
            to.push(q);
        }
    }
    if from.len() < 10 {
        return None;
    }
    let (hom, inliers) = fit_robustly(&from, &to, 2.0)?;
    let inlier_count = inliers.iter().filter(|&&b| b).count();
    if inlier_count < 10 || inlier_count * 100 < from.len() * 45 {
        return None;
    }
    let max_shift = 0.40 * (w.max(h) as f64);
    if !is_plausible_homography(&hom, w as f64, h as f64, max_shift) {
        return None;
    }
    Some(hom)
}

/// Measure border MAD on background border pixels strictly outside `bbox`.
fn measure_raw_border_mad(
    decoded: &[(usize, usize, Vec<u8>)],
    sample_ids: &[usize],
    med: &[u8],
    w: usize,
    h: usize,
    bbox: [f64; 4],
) -> Option<f64> {
    let bx0 = (bbox[0] * w as f64).floor() as usize;
    let by0 = (bbox[1] * h as f64).floor() as usize;
    let bx1 = (bbox[2] * w as f64).ceil() as usize;
    let by1 = (bbox[3] * h as f64).ceil() as usize;
    let margin_x = (w / 12).max(4);
    let margin_y = (h / 12).max(4);
    let mut border_sum = 0.0f64;
    let mut border_cnt = 0usize;
    for y in (0..h).step_by(2) {
        for x in (0..w).step_by(2) {
            let on_border = x < margin_x || x + margin_x >= w || y < margin_y || y + margin_y >= h;
            let in_box = x >= bx0 && x <= bx1 && y >= by0 && y <= by1;
            if !on_border || in_box {
                continue;
            }
            let p = y * w + x;
            let mr = f64::from(med[p * 3]);
            let mg = f64::from(med[p * 3 + 1]);
            let mb = f64::from(med[p * 3 + 2]);
            for &si in sample_ids {
                let rgba = &decoded[si].2;
                let off = p * 4;
                let d = ((f64::from(rgba[off]) - mr).abs()
                    + (f64::from(rgba[off + 1]) - mg).abs()
                    + (f64::from(rgba[off + 2]) - mb).abs())
                    / 3.0;
                border_sum += d;
                border_cnt += 1;
            }
        }
    }
    (border_cnt >= 32).then_some(border_sum / border_cnt as f64)
}

/// Detect camera motion and compute either a stationary temporal-median motion envelope or a
/// $\mathrm{PGL}(3)$ homography-stabilized moving-camera motion envelope (100% zero ML).
pub fn compute_motion_envelope(
    decoded: &[(usize, usize, Vec<u8>)],
    bbox: [f64; 4],
) -> Option<MotionEnvelope> {
    if decoded.len() < 4 {
        return None;
    }
    let (w, h, _) = &decoded[0];
    let (w, h) = (*w, *h);
    if w < 16 || h < 16 {
        return None;
    }
    let n = decoded.len();
    let sample_step = (n / 12).max(1);
    let sample_ids: Vec<usize> = (0..n).step_by(sample_step).collect();
    let sn = sample_ids.len();
    if sn < 3 {
        return None;
    }

    // 1. Fast stationary-camera temporal median (zero extra work for tripod/static shots).
    let mut med = vec![0u8; w * h * 3];
    med.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        let mut vals_r = Vec::with_capacity(sn);
        let mut vals_g = Vec::with_capacity(sn);
        let mut vals_b = Vec::with_capacity(sn);
        let m = sn / 2;
        for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            vals_r.clear();
            vals_g.clear();
            vals_b.clear();
            let off = (y * w + x) * 4;
            for &si in &sample_ids {
                let rgba = &decoded[si].2;
                vals_r.push(rgba[off]);
                vals_g.push(rgba[off + 1]);
                vals_b.push(rgba[off + 2]);
            }
            vals_r.sort_unstable();
            vals_g.sort_unstable();
            vals_b.sort_unstable();
            px[0] = vals_r[m];
            px[1] = vals_g[m];
            px[2] = vals_b[m];
        }
    });

    let raw_border_mad = measure_raw_border_mad(decoded, &sample_ids, &med, w, h, bbox)?;
    let bx0 = (bbox[0] * w as f64).floor() as usize;
    let by0 = (bbox[1] * h as f64).floor() as usize;
    let bx1 = (bbox[2] * w as f64).ceil() as usize;
    let by1 = (bbox[3] * h as f64).ceil() as usize;

    if raw_border_mad < 5.5 {
        let mut env = vec![0.0f64; w * h];
        let mut per_frame = Vec::with_capacity(n);
        for (_, _, rgba) in decoded {
            let mut dm = vec![0.0f64; w * h];
            for i in 0..(w * h) {
                let off = i * 4;
                let d = ((f64::from(rgba[off]) - f64::from(med[i * 3])).abs()
                    + (f64::from(rgba[off + 1]) - f64::from(med[i * 3 + 1])).abs()
                    + (f64::from(rgba[off + 2]) - f64::from(med[i * 3 + 2])).abs())
                    / 3.0;
                dm[i] = d;
                if d > env[i] {
                    env[i] = d;
                }
            }
            per_frame.push(dm);
        }
        let p95 = roi_p95(&env, w, h, bx0, by0, bx1, by1)?;
        if p95 < 14.0 {
            return None;
        }
        return Some(MotionEnvelope {
            mode: MotionBackgroundMode::Static,
            raw_border_mad,
            comp_border_mad: raw_border_mad,
            env,
            per_frame,
            homographies_to_ref: vec![Homography::IDENTITY; n],
        });
    }

    // 2. Moving / panning / handheld camera: PGL(3) homography-stabilized background mosaic.
    let pyramids: Vec<GrayPyramid> = decoded
        .par_iter()
        .map(|(_, _, rgba)| luma_pyramid(rgba_to_luma_01(rgba), w, h))
        .collect();

    // Estimate consecutive pairwise homographies ΔH_{i -> i+1} in parallel across CPU cores.
    let pair_homs: Vec<Option<Homography>> = (0..(n - 1))
        .into_par_iter()
        .map(|i| estimate_pair_homography(&pyramids[i], &pyramids[i + 1], w, h, bbox))
        .collect();
    if pair_homs.iter().any(Option::is_none) {
        return None;
    }

    // Compose homographies into central reference frame `ref_idx = n / 2` to halve chain drift.
    let ref_idx = n / 2;
    let mut h_to_ref = vec![Homography::IDENTITY; n];
    for i in (0..ref_idx).rev() {
        let step = pair_homs[i]?;
        h_to_ref[i] = h_to_ref[i + 1].after(&step);
    }
    for i in (ref_idx + 1)..n {
        let step_inv = pair_homs[i - 1]?.inverse()?;
        h_to_ref[i] = h_to_ref[i - 1].after(&step_inv);
    }
    let mut h_from_ref = Vec::with_capacity(n);
    for hom in &h_to_ref {
        h_from_ref.push(hom.inverse()?);
    }

    // Build homography-stabilized temporal median background mosaic `B_ref` in reference coords.
    let mut bg_ref = vec![0.0f32; w * h * 3];
    let mut valid_ref = vec![false; w * h];
    bg_ref
        .par_chunks_mut(w * 3)
        .zip(valid_ref.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, (row, vrow))| {
            let mut vr = Vec::with_capacity(sn);
            let mut vg = Vec::with_capacity(sn);
            let mut vb = Vec::with_capacity(sn);
            let yf = y as f64;
            for x in 0..w {
                vr.clear();
                vg.clear();
                vb.clear();
                let p_ref = [x as f64, yf];
                for &si in &sample_ids {
                    let q = h_from_ref[si].apply(p_ref);
                    if let Some(rgb) = sample_rgba_bilinear(&decoded[si].2, w, h, q[0], q[1]) {
                        vr.push(rgb[0] as f32);
                        vg.push(rgb[1] as f32);
                        vb.push(rgb[2] as f32);
                    }
                }
                if vr.len() >= 3 {
                    let mid = vr.len() / 2;
                    vr.sort_by(|a, b| a.total_cmp(b));
                    vg.sort_by(|a, b| a.total_cmp(b));
                    vb.sort_by(|a, b| a.total_cmp(b));
                    row[x * 3] = vr[mid];
                    row[x * 3 + 1] = vg[mid];
                    row[x * 3 + 2] = vb[mid];
                    vrow[x] = true;
                }
            }
        });

    // Verify stabilization gain on background border pixels strictly outside `bbox`.
    let margin_x = (w / 12).max(4);
    let margin_y = (h / 12).max(4);
    let mut comp_sum = 0.0f64;
    let mut comp_cnt = 0usize;
    for &si in &sample_ids {
        let rgba = &decoded[si].2;
        let hom = &h_to_ref[si];
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                let on_border =
                    x < margin_x || x + margin_x >= w || y < margin_y || y + margin_y >= h;
                let in_box = x >= bx0 && x <= bx1 && y >= by0 && y <= by1;
                if !on_border || in_box {
                    continue;
                }
                let pr = hom.apply([x as f64, y as f64]);
                let Some(bg_rgb) = sample_bg_ref_bilinear(&bg_ref, &valid_ref, w, h, pr[0], pr[1])
                else {
                    continue;
                };
                let off = (y * w + x) * 4;
                let d = ((f64::from(rgba[off]) - bg_rgb[0]).abs()
                    + (f64::from(rgba[off + 1]) - bg_rgb[1]).abs()
                    + (f64::from(rgba[off + 2]) - bg_rgb[2]).abs())
                    / 3.0;
                comp_sum += d;
                comp_cnt += 1;
            }
        }
    }
    if comp_cnt < 32 {
        return None;
    }
    let comp_border_mad = comp_sum / comp_cnt as f64;
    // Strict acceptance gate: homography must meaningfully quiet the moving background.
    if comp_border_mad >= 7.5
        || (comp_border_mad >= 5.5 && comp_border_mad >= 0.78 * raw_border_mad)
    {
        return None;
    }

    // Compute per-frame homography-compensated motion residual in each frame's native coordinates.
    let raw_per_frame: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let rgba = &decoded[i].2;
            let hom = &h_to_ref[i];
            let mut dm = vec![0.0f64; w * h];
            for y in 0..h {
                let yf = y as f64;
                let row = y * w;
                for x in 0..w {
                    let pr = hom.apply([x as f64, yf]);
                    let Some(bg_rgb) =
                        sample_bg_ref_bilinear(&bg_ref, &valid_ref, w, h, pr[0], pr[1])
                    else {
                        continue;
                    };
                    let off = (row + x) * 4;
                    dm[row + x] = ((f64::from(rgba[off]) - bg_rgb[0]).abs()
                        + (f64::from(rgba[off + 1]) - bg_rgb[1]).abs()
                        + (f64::from(rgba[off + 2]) - bg_rgb[2]).abs())
                        / 3.0;
                }
            }
            dm
        })
        .collect();

    // 3-frame local max warped into frame `i`'s coordinates so momentarily still limbs retain
    // foreground motion support while background remains quiet.
    let per_frame: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut smoothed = raw_per_frame[i].clone();
            let neighbors = [i.saturating_sub(1), (i + 1).min(n - 1)];
            for &j in &neighbors {
                if j == i {
                    continue;
                }
                let h_i_to_j = h_from_ref[j].after(&h_to_ref[i]);
                for y in 0..h {
                    let yf = y as f64;
                    let row = y * w;
                    for x in 0..w {
                        let q = h_i_to_j.apply([x as f64, yf]);
                        let qx = q[0].round() as isize;
                        let qy = q[1].round() as isize;
                        if qx >= 0 && qy >= 0 && (qx as usize) < w && (qy as usize) < h {
                            let v = raw_per_frame[j][qy as usize * w + qx as usize];
                            if v > smoothed[row + x] {
                                smoothed[row + x] = v;
                            }
                        }
                    }
                }
            }
            smoothed
        })
        .collect();

    let env = per_frame[0].clone();
    let p95 = roi_p95(&env, w, h, bx0, by0, bx1, by1)?;
    if p95 < 14.0 {
        return None;
    }

    Some(MotionEnvelope {
        mode: MotionBackgroundMode::HomographyCompensated,
        raw_border_mad,
        comp_border_mad,
        env,
        per_frame,
        homographies_to_ref: h_to_ref,
    })
}

#[inline]
fn sample_bg_ref_bilinear(
    bg_ref: &[f32],
    valid_ref: &[bool],
    w: usize,
    h: usize,
    x: f64,
    y: f64,
) -> Option<[f64; 3]> {
    if x < 0.0 || y < 0.0 || x >= (w - 1) as f64 || y >= (h - 1) as f64 {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let p00 = y0 * w + x0;
    let p10 = p00 + 1;
    let p01 = p00 + w;
    let p11 = p01 + 1;
    if !(valid_ref[p00] && valid_ref[p10] && valid_ref[p01] && valid_ref[p11]) {
        return None;
    }
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let mut out = [0.0f64; 3];
    for c in 0..3 {
        let v00 = f64::from(bg_ref[p00 * 3 + c]);
        let v10 = f64::from(bg_ref[p10 * 3 + c]);
        let v01 = f64::from(bg_ref[p01 * 3 + c]);
        let v11 = f64::from(bg_ref[p11 * 3 + c]);
        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        out[c] = top + (bot - top) * fy;
    }
    Some(out)
}

fn roi_p95(
    env: &[f64],
    w: usize,
    h: usize,
    bx0: usize,
    by0: usize,
    bx1: usize,
    by1: usize,
) -> Option<f64> {
    let mut roi_vals: Vec<f64> = Vec::new();
    for y in by0.min(h)..by1.min(h) {
        for x in bx0.min(w)..bx1.min(w) {
            roi_vals.push(env[y * w + x]);
        }
    }
    if roi_vals.len() < 16 {
        return None;
    }
    roi_vals.sort_by(|a, b| a.total_cmp(b));
    Some(roi_vals[(roi_vals.len() * 95) / 100])
}

/// Output of zero-model $\mathrm{PGL}(3)$ clean-plate background reconstruction.
#[derive(Clone, Debug)]
pub struct CleanPlateSequence {
    pub mode: MotionBackgroundMode,
    /// Per-frame reconstructed clean-plate RGB8 buffers (`width * height * 3` bytes each).
    /// Untouched exterior pixels strictly outside the feathered subject mask are preserved
    /// bit-exact from the input frames.
    pub clean_frames: Vec<Vec<u8>>,
    /// Per-frame binary original-subject masks (`width * height` bytes each, `0` or `255`),
    /// capturing both the dilated 3D proxy occupancy and any stray moving foreground appendages
    /// (tails, paws, contact shadows) excluded during Pass 2.
    pub orig_masks: Vec<Vec<u8>>,
    /// Fraction of reference-mosaic pixels that remained occluded in 100% of frames and were
    /// filled by the anisotropic harmonic PDE ($\alpha_x \partial_{xx} u + \alpha_y \partial_{yy} u = 0$).
    pub inpainted_fraction: f64,
    /// Relative reduction in foreground ghost energy inside the detected subject footprint
    /// (`0.0` = no change, `1.0` = complete erasure).
    pub ghost_reduction_ratio: f64,
}

fn rgb_to_luma_f32(rgb: &[u8]) -> Vec<f32> {
    rgb.as_chunks::<3>()
        .0
        .iter()
        .map(|px| luma_01(px[0], px[1], px[2]))
        .collect()
}

#[inline]
fn sample_rgb8_bilinear(rgb: &[u8], w: usize, h: usize, x: f64, y: f64) -> Option<[f64; 3]> {
    if x < 0.0 || y < 0.0 || x >= (w - 1) as f64 || y >= (h - 1) as f64 {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let fx = x - x0 as f64;
    let fy = y - y0 as f64;
    let i00 = (y0 * w + x0) * 3;
    let i10 = i00 + 3;
    let i01 = i00 + w * 3;
    let i11 = i01 + 3;
    let mut out = [0.0f64; 3];
    for c in 0..3 {
        let v00 = f64::from(rgb[i00 + c]);
        let v10 = f64::from(rgb[i10 + c]);
        let v01 = f64::from(rgb[i01 + c]);
        let v11 = f64::from(rgb[i11 + c]);
        let top = v00 + (v10 - v00) * fx;
        let bot = v01 + (v11 - v01) * fx;
        out[c] = top + (bot - top) * fy;
    }
    Some(out)
}

/// Separable O(W·H) square (Chebyshev) binary dilation of radius `radius`.
fn dilate_mask(mask: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    if radius == 0 || w == 0 || h == 0 {
        return mask.to_vec();
    }
    let mut horiz = vec![false; w * h];
    for y in 0..h {
        let row = y * w;
        let mut count = 0usize;
        let init_end = radius.min(w - 1);
        for x in 0..=init_end {
            if mask[row + x] {
                count += 1;
            }
        }
        for x in 0..w {
            horiz[row + x] = count > 0;
            if x >= radius && mask[row + x - radius] {
                count -= 1;
            }
            if x + radius + 1 < w && mask[row + x + radius + 1] {
                count += 1;
            }
        }
    }
    let mut out = vec![false; w * h];
    for x in 0..w {
        let mut count = 0usize;
        let init_end = radius.min(h - 1);
        for y in 0..=init_end {
            if horiz[y * w + x] {
                count += 1;
            }
        }
        for y in 0..h {
            out[y * w + x] = count > 0;
            if y >= radius && horiz[(y - radius) * w + x] {
                count -= 1;
            }
            if y + radius + 1 < h && horiz[(y + radius + 1) * w + x] {
                count += 1;
            }
        }
    }
    out
}

/// Smooth `[0.0, 1.0]` feathered alpha over a `radius`-pixel Chebyshev distance ramp outside `mask`.
fn feather_mask_alpha(mask: &[bool], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 {
        return mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    }
    let mut alpha = vec![0.0f32; w * h];
    // Multi-ring Chebyshev dilation: ring 0 is exact mask (alpha = 1), rings 1..=radius taper
    // smoothly to 0 so pixels beyond `radius` stay strictly 0.0 (bit-exact background).
    let mut cur = mask.to_vec();
    for (a, &m) in alpha.iter_mut().zip(&cur) {
        if m {
            *a = 1.0;
        }
    }
    for step in 1..=radius {
        let next = dilate_mask(&cur, w, h, 1);
        let weight = 1.0 - (step as f32 / (radius as f32 + 1.0));
        for i in 0..(w * h) {
            if next[i] && !cur[i] {
                alpha[i] = weight;
            }
        }
        cur = next;
    }
    alpha
}

/// Fill persistent `known == false` holes in `mosaic` (`mw * mh * 3` float RGB) via:
/// 1. Directional inverse-distance boundary initialization (horizontal + vertical scanlines),
/// 2. Anisotropic Gauss-Seidel SOR harmonic PDE ($\alpha_x \partial_{xx} u + \alpha_y \partial_{yy} u = 0$,
///    with $\alpha_x = 1.35, \alpha_y = 0.65, \omega = 1.74$) respecting horizontal horizon/ground strata
///    and the discrete maximum principle (`[0, 255]`, zero overshoot).
fn fill_harmonic_holes_anisotropic(
    mosaic: &mut [f32],
    known: &[bool],
    mw: usize,
    mh: usize,
    iters: usize,
) -> usize {
    const AX: f32 = 1.35;
    const AY: f32 = 0.65;
    const OMEGA: f32 = 1.74;

    let total = mw * mh;
    let mut holes: Vec<(usize, usize)> = Vec::new();
    let mut fallback_sum = [0.0f64; 3];
    let mut known_cnt = 0usize;
    for y in 0..mh {
        let row = y * mw;
        for x in 0..mw {
            let p = row + x;
            if known[p] {
                fallback_sum[0] += f64::from(mosaic[p * 3]);
                fallback_sum[1] += f64::from(mosaic[p * 3 + 1]);
                fallback_sum[2] += f64::from(mosaic[p * 3 + 2]);
                known_cnt += 1;
            } else {
                holes.push((x, y));
            }
        }
    }
    if holes.is_empty() || known_cnt == 0 {
        return 0;
    }
    let fallback = [
        (fallback_sum[0] / known_cnt as f64) as f32,
        (fallback_sum[1] / known_cnt as f64) as f32,
        (fallback_sum[2] / known_cnt as f64) as f32,
    ];

    // Precompute nearest known pixel to left, right, top, bottom in O(mw * mh) for instant
    // directional linear initialization even on wide persistent holes.
    let mut left_k = vec![usize::MAX; total];
    let mut right_k = vec![usize::MAX; total];
    let mut top_k = vec![usize::MAX; total];
    let mut bot_k = vec![usize::MAX; total];

    for y in 0..mh {
        let row = y * mw;
        let mut last = usize::MAX;
        for x in 0..mw {
            if known[row + x] {
                last = x;
            }
            left_k[row + x] = last;
        }
        last = usize::MAX;
        for x in (0..mw).rev() {
            if known[row + x] {
                last = x;
            }
            right_k[row + x] = last;
        }
    }
    for x in 0..mw {
        let mut last = usize::MAX;
        for y in 0..mh {
            let p = y * mw + x;
            if known[p] {
                last = y;
            }
            top_k[p] = last;
        }
        last = usize::MAX;
        for y in (0..mh).rev() {
            let p = y * mw + x;
            if known[p] {
                last = y;
            }
            bot_k[p] = last;
        }
    }

    for &(x, y) in &holes {
        let p = y * mw + x;
        let mut acc = [0.0f32; 3];
        let mut w_sum = 0.0f32;

        // Horizontal boundary interpolation (weighted by AX).
        match (left_k[p], right_k[p]) {
            (lx, rx) if lx != usize::MAX && rx != usize::MAX && rx > lx => {
                let t = (x - lx) as f32 / (rx - lx) as f32;
                let pl = (y * mw + lx) * 3;
                let pr = (y * mw + rx) * 3;
                let d_min = (x - lx).min(rx - x).max(1) as f32;
                let wh = AX / d_min;
                for c in 0..3 {
                    acc[c] += wh * (mosaic[pl + c] * (1.0 - t) + mosaic[pr + c] * t);
                }
                w_sum += wh;
            }
            (lx, _) if lx != usize::MAX => {
                let pl = (y * mw + lx) * 3;
                let wh = AX / (x - lx).max(1) as f32;
                for c in 0..3 {
                    acc[c] += wh * mosaic[pl + c];
                }
                w_sum += wh;
            }
            (_, rx) if rx != usize::MAX => {
                let pr = (y * mw + rx) * 3;
                let wh = AX / (rx - x).max(1) as f32;
                for c in 0..3 {
                    acc[c] += wh * mosaic[pr + c];
                }
                w_sum += wh;
            }
            _ => {}
        }

        // Vertical boundary interpolation (weighted by AY).
        match (top_k[p], bot_k[p]) {
            (ty, by) if ty != usize::MAX && by != usize::MAX && by > ty => {
                let t = (y - ty) as f32 / (by - ty) as f32;
                let pt = (ty * mw + x) * 3;
                let pb = (by * mw + x) * 3;
                let d_min = (y - ty).min(by - y).max(1) as f32;
                let wv = AY / d_min;
                for c in 0..3 {
                    acc[c] += wv * (mosaic[pt + c] * (1.0 - t) + mosaic[pb + c] * t);
                }
                w_sum += wv;
            }
            (ty, _) if ty != usize::MAX => {
                let pt = (ty * mw + x) * 3;
                let wv = AY / (y - ty).max(1) as f32;
                for c in 0..3 {
                    acc[c] += wv * mosaic[pt + c];
                }
                w_sum += wv;
            }
            (_, by) if by != usize::MAX => {
                let pb = (by * mw + x) * 3;
                let wv = AY / (by - y).max(1) as f32;
                for c in 0..3 {
                    acc[c] += wv * mosaic[pb + c];
                }
                w_sum += wv;
            }
            _ => {}
        }

        let dst = p * 3;
        if w_sum > 1e-6 {
            for c in 0..3 {
                mosaic[dst + c] = (acc[c] / w_sum).clamp(0.0, 255.0);
            }
        } else {
            mosaic[dst..dst + 3].copy_from_slice(&fallback);
        }
    }

    // Anisotropic Gauss-Seidel SOR iterations strictly over hole pixels (Neumann reflection at
    // mosaic borders so edge holes remain smooth and bounded).
    for _ in 0..iters {
        for &(x, y) in &holes {
            let p = y * mw + x;
            let mut sum = [0.0f32; 3];
            let mut w_tot = 0.0f32;
            if x > 0 {
                let nb = (p - 1) * 3;
                for c in 0..3 {
                    sum[c] += AX * mosaic[nb + c];
                }
                w_tot += AX;
            }
            if x + 1 < mw {
                let nb = (p + 1) * 3;
                for c in 0..3 {
                    sum[c] += AX * mosaic[nb + c];
                }
                w_tot += AX;
            }
            if y > 0 {
                let nb = (p - mw) * 3;
                for c in 0..3 {
                    sum[c] += AY * mosaic[nb + c];
                }
                w_tot += AY;
            }
            if y + 1 < mh {
                let nb = (p + mw) * 3;
                for c in 0..3 {
                    sum[c] += AY * mosaic[nb + c];
                }
                w_tot += AY;
            }
            if w_tot > 0.0 {
                let inv_w = 1.0 / w_tot;
                let dst = p * 3;
                for c in 0..3 {
                    let target = sum[c] * inv_w;
                    let updated = mosaic[dst + c] + OMEGA * (target - mosaic[dst + c]);
                    mosaic[dst + c] = updated.clamp(0.0, 255.0);
                }
            }
        }
    }

    holes.len()
}

struct MosaicCanvas {
    w: usize,
    h: usize,
    ox: i32,
    oy: i32,
    mw: usize,
    mh: usize,
}

/// Build an excluded-foreground mosaic median in padded reference coordinates
/// `[(ox..ox+mw), (oy..oy+mh)]`, skipping any observation where `exclude[t]` is `true`.
/// Returns `(mosaic_rgb_f32, known_mask, observation_counts)`.
fn build_excluded_mosaic(
    frames_rgb: &[Vec<u8>],
    exclude: &[Vec<bool>],
    sample_ids: &[usize],
    h_from_ref: &[Homography],
    canvas: &MosaicCanvas,
) -> (Vec<f32>, Vec<bool>, Vec<u16>) {
    let MosaicCanvas {
        w,
        h,
        ox,
        oy,
        mw,
        mh,
    } = *canvas;
    let mut mosaic = vec![0.0f32; mw * mh * 3];
    let mut known = vec![false; mw * mh];
    let mut counts = vec![0u16; mw * mh];
    let sn = sample_ids.len();

    mosaic
        .par_chunks_mut(mw * 3)
        .zip(known.par_chunks_mut(mw))
        .zip(counts.par_chunks_mut(mw))
        .enumerate()
        .for_each(|(my, ((row, krow), crow))| {
            let mut vr = Vec::with_capacity(sn);
            let mut vg = Vec::with_capacity(sn);
            let mut vb = Vec::with_capacity(sn);
            let ry = (my as i32 + oy) as f64;
            for mx in 0..mw {
                vr.clear();
                vg.clear();
                vb.clear();
                let rx = (mx as i32 + ox) as f64;
                for &si in sample_ids {
                    let q = h_from_ref[si].apply([rx, ry]);
                    let qx = q[0].round() as isize;
                    let qy = q[1].round() as isize;
                    if qx < 0 || qy < 0 || (qx as usize) >= w || (qy as usize) >= h {
                        continue;
                    }
                    if exclude[si][qy as usize * w + qx as usize] {
                        continue;
                    }
                    if let Some(rgb) = sample_rgb8_bilinear(&frames_rgb[si], w, h, q[0], q[1]) {
                        vr.push(rgb[0] as f32);
                        vg.push(rgb[1] as f32);
                        vb.push(rgb[2] as f32);
                    }
                }
                let n_obs = vr.len();
                crow[mx] = n_obs.min(u16::MAX as usize) as u16;
                if n_obs >= 1 {
                    let (r, g, b) = if n_obs == 1 {
                        (vr[0], vg[0], vb[0])
                    } else if n_obs == 2 {
                        (
                            0.5 * (vr[0] + vr[1]),
                            0.5 * (vg[0] + vg[1]),
                            0.5 * (vb[0] + vb[1]),
                        )
                    } else {
                        let mid = n_obs / 2;
                        vr.sort_by(|a, b| a.total_cmp(b));
                        vg.sort_by(|a, b| a.total_cmp(b));
                        vb.sort_by(|a, b| a.total_cmp(b));
                        (vr[mid], vg[mid], vb[mid])
                    };
                    row[mx * 3] = r;
                    row[mx * 3 + 1] = g;
                    row[mx * 3 + 2] = b;
                    krow[mx] = true;
                }
            }
        });
    (mosaic, known, counts)
}

/// Reconstruct ghost-free per-frame clean plates and binary original-subject masks from raw RGB8
/// video frames using 100% zero-model $\mathrm{PGL}(3)$ registration, 2-pass excluded-foreground
/// order-statistic aggregation (breaking past the 50% temporal-median breakdown point), and
/// anisotropic Gauss-Seidel SOR harmonic PDE filling on persistent 100%-occluded cores.
pub fn reconstruct_clean_plate_rgb(
    frames_rgb: &[Vec<u8>],
    width: usize,
    height: usize,
    occ_hints: Option<&[Vec<bool>]>,
) -> Option<CleanPlateSequence> {
    let n = frames_rgb.len();
    if n < 3 || width < 16 || height < 16 {
        return None;
    }
    let px_count = width * height;
    if frames_rgb.iter().any(|f| f.len() != px_count * 3) {
        return None;
    }
    if let Some(hints) = occ_hints
        && (hints.len() != n || hints.iter().any(|m| m.len() != px_count))
    {
        return None;
    }

    // Sample up to 24 evenly spaced frames for mosaic statistics (keeps memory & latency O(1)
    // even on 65+ frame sequences while preserving full coverage of background disocclusions).
    let sample_step = (n / 24).max(1);
    let mut sample_ids: Vec<usize> = (0..n).step_by(sample_step).collect();
    if *sample_ids.last().unwrap_or(&0) != n - 1 {
        sample_ids.push(n - 1);
    }

    // Build initial dilated occupancy exclusion masks from 3D `occ_hints` (if supplied and sane).
    let valid_occ_hints = occ_hints.filter(|hints| {
        let total_marked: usize = hints.iter().map(|m| m.iter().filter(|&&b| b).count()).sum();
        let mean_frac = total_marked as f64 / (n * px_count) as f64;
        mean_frac > 0.0 && mean_frac < 0.85
    });
    let r_hint = (width.min(height) / 42).clamp(4, 10);
    let seed_exclude: Vec<Vec<bool>> = match valid_occ_hints {
        Some(hints) => hints
            .par_iter()
            .map(|m| dilate_mask(m, width, height, r_hint))
            .collect(),
        None => vec![vec![false; px_count]; n],
    };

    // Quick border MAD check on static coordinates to detect whether the camera moves.
    let mut static_union_hint = vec![false; px_count];
    for mask in &seed_exclude {
        for (u, &m) in static_union_hint.iter_mut().zip(mask) {
            *u |= m;
        }
    }
    let static_bbox = fg_bbox_norm(&static_union_hint, width, height).unwrap_or([0.0; 4]);
    let mut border_sum = 0.0f64;
    let mut border_cnt = 0usize;
    let margin_x = (width / 10).max(4);
    let margin_y = (height / 10).max(4);
    let sn = sample_ids.len();
    let mut vals_r = Vec::with_capacity(sn);
    let mut vals_g = Vec::with_capacity(sn);
    let mut vals_b = Vec::with_capacity(sn);
    for y in (0..height).step_by(3) {
        for x in (0..width).step_by(3) {
            let on_border =
                x < margin_x || x + margin_x >= width || y < margin_y || y + margin_y >= height;
            let p = y * width + x;
            if !on_border || static_union_hint[p] {
                continue;
            }
            vals_r.clear();
            vals_g.clear();
            vals_b.clear();
            for &si in &sample_ids {
                let off = p * 3;
                vals_r.push(frames_rgb[si][off]);
                vals_g.push(frames_rgb[si][off + 1]);
                vals_b.push(frames_rgb[si][off + 2]);
            }
            vals_r.sort_unstable();
            vals_g.sort_unstable();
            vals_b.sort_unstable();
            let mr = f64::from(vals_r[sn / 2]);
            let mg = f64::from(vals_g[sn / 2]);
            let mb = f64::from(vals_b[sn / 2]);
            for &si in &sample_ids {
                let off = p * 3;
                border_sum += ((f64::from(frames_rgb[si][off]) - mr).abs()
                    + (f64::from(frames_rgb[si][off + 1]) - mg).abs()
                    + (f64::from(frames_rgb[si][off + 2]) - mb).abs())
                    / 3.0;
                border_cnt += 1;
            }
        }
    }
    let raw_border_mad = if border_cnt >= 24 {
        border_sum / border_cnt as f64
    } else {
        0.0
    };

    // Estimate PGL(3) homographies when the camera is moving; otherwise keep exact identity.
    let mut mode = MotionBackgroundMode::Static;
    let mut h_to_ref = vec![Homography::IDENTITY; n];
    let mut h_from_ref = vec![Homography::IDENTITY; n];

    if raw_border_mad >= 5.5 {
        let pyramids: Vec<GrayPyramid> = frames_rgb
            .par_iter()
            .map(|rgb| luma_pyramid(rgb_to_luma_f32(rgb), width, height))
            .collect();
        let pair_homs: Vec<Option<Homography>> = (0..(n - 1))
            .into_par_iter()
            .map(|i| {
                let bbox = if valid_occ_hints.is_some() {
                    fg_bbox_norm(&seed_exclude[i], width, height).unwrap_or([0.0; 4])
                } else {
                    static_bbox
                };
                estimate_pair_homography(&pyramids[i], &pyramids[i + 1], width, height, bbox)
            })
            .collect();

        if pair_homs.iter().all(Option::is_some) {
            let ref_idx = n / 2;
            let mut cand_to_ref = vec![Homography::IDENTITY; n];
            let mut ok = true;
            for i in (0..ref_idx).rev() {
                if let Some(step) = pair_homs[i] {
                    cand_to_ref[i] = cand_to_ref[i + 1].after(&step);
                } else {
                    ok = false;
                    break;
                }
            }
            for i in (ref_idx + 1)..n {
                if let Some(step_inv) = pair_homs[i - 1].and_then(|h| h.inverse()) {
                    cand_to_ref[i] = cand_to_ref[i - 1].after(&step_inv);
                } else {
                    ok = false;
                    break;
                }
            }
            let mut cand_from_ref = Vec::with_capacity(n);
            if ok {
                for hom in &cand_to_ref {
                    if let Some(inv) = hom.inverse() {
                        cand_from_ref.push(inv);
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                // Verify compensated border MAD drops below acceptance gate before adopting PGL(3).
                let test_canvas = MosaicCanvas {
                    w: width,
                    h: height,
                    ox: 0,
                    oy: 0,
                    mw: width,
                    mh: height,
                };
                let (test_mos, test_known, _) = build_excluded_mosaic(
                    frames_rgb,
                    &seed_exclude,
                    &sample_ids,
                    &cand_from_ref,
                    &test_canvas,
                );
                let mut comp_sum = 0.0f64;
                let mut comp_cnt = 0usize;
                for &si in &sample_ids {
                    let hom = &cand_to_ref[si];
                    for y in (0..height).step_by(3) {
                        for x in (0..width).step_by(3) {
                            let on_border = x < margin_x
                                || x + margin_x >= width
                                || y < margin_y
                                || y + margin_y >= height;
                            let p = y * width + x;
                            if !on_border || seed_exclude[si][p] {
                                continue;
                            }
                            let pr = hom.apply([x as f64, y as f64]);
                            let Some(bg_rgb) = sample_bg_ref_bilinear(
                                &test_mos,
                                &test_known,
                                width,
                                height,
                                pr[0],
                                pr[1],
                            ) else {
                                continue;
                            };
                            let off = p * 3;
                            comp_sum += ((f64::from(frames_rgb[si][off]) - bg_rgb[0]).abs()
                                + (f64::from(frames_rgb[si][off + 1]) - bg_rgb[1]).abs()
                                + (f64::from(frames_rgb[si][off + 2]) - bg_rgb[2]).abs())
                                / 3.0;
                            comp_cnt += 1;
                        }
                    }
                }
                if comp_cnt >= 24 {
                    let comp_mad = comp_sum / comp_cnt as f64;
                    if comp_mad < 7.5 && (comp_mad < 5.5 || comp_mad < 0.78 * raw_border_mad) {
                        mode = MotionBackgroundMode::HomographyCompensated;
                        h_to_ref = cand_to_ref;
                        h_from_ref = cand_from_ref;
                    }
                }
            }
        }
    }

    // Compute padded reference-mosaic bounds so moving-camera frames are never clipped.
    let (ox, oy, mw, mh) = if mode == MotionBackgroundMode::Static {
        (0i32, 0i32, width, height)
    } else {
        let wf = width as f64;
        let hf = height as f64;
        let mut min_x = 0.0f64;
        let mut min_y = 0.0f64;
        let mut max_x = wf;
        let mut max_y = hf;
        let corners = [[0.0, 0.0], [wf, 0.0], [wf, hf], [0.0, hf]];
        for hom in &h_to_ref {
            for &c in &corners {
                let q = hom.apply(c);
                if q[0].is_finite() && q[1].is_finite() {
                    min_x = min_x.min(q[0]);
                    min_y = min_y.min(q[1]);
                    max_x = max_x.max(q[0]);
                    max_y = max_y.max(q[1]);
                }
            }
        }
        let max_pad_x = (width as i32) / 2;
        let max_pad_y = (height as i32) / 2;
        let ox = (min_x.floor() as i32).clamp(-max_pad_x, 0);
        let oy = (min_y.floor() as i32).clamp(-max_pad_y, 0);
        let rx1 = (max_x.ceil() as i32).clamp(width as i32, width as i32 + max_pad_x);
        let ry1 = (max_y.ceil() as i32).clamp(height as i32, height as i32 + max_pad_y);
        (ox, oy, (rx1 - ox) as usize, (ry1 - oy) as usize)
    };

    // Pass 1: Initial excluded-foreground mosaic (already excludes dilated 3D `occ_hints`,
    // pushing breakdown point from 50% to ~85-90% before motion-residual refinement).
    let mosaic_canvas = MosaicCanvas {
        w: width,
        h: height,
        ox,
        oy,
        mw,
        mh,
    };
    let (mut pass1_mosaic, pass1_known, pass1_counts) = build_excluded_mosaic(
        frames_rgb,
        &seed_exclude,
        &sample_ids,
        &h_from_ref,
        &mosaic_canvas,
    );
    fill_harmonic_holes_anisotropic(&mut pass1_mosaic, &pass1_known, mw, mh, 16);
    let all_known = vec![true; mw * mh];

    // Build per-frame motion-residual foreground mask to capture stray appendages (tails, paws,
    // shadows) outside the 3D proxy OR moving objects when `occ_hints` is `None`.
    let r_search = (width.min(height) / 7).clamp(24, 56);
    let search_rois: Option<Vec<Vec<bool>>> = valid_occ_hints.map(|hints| {
        hints
            .par_iter()
            .map(|m| dilate_mask(m, width, height, r_search))
            .collect()
    });
    let low_obs_thresh = ((sn as f64) * 0.60).ceil() as u16;

    let refined_fg: Vec<Vec<bool>> = (0..n)
        .into_par_iter()
        .map(|t| {
            let rgb = &frames_rgb[t];
            let hom = &h_to_ref[t];
            let mut residual = vec![0.0f32; px_count];
            let mut bg_res_vals = Vec::with_capacity(px_count / 16);

            // When 3D `occ_hints` are present, estimate local subject RGB mean vs surrounding clean
            // background-ring RGB mean so trailing appendages (e.g. tail/paws entering pixels
            // previously covered by the torso) cannot pollute low-observation mosaic cells.
            let fg_bg_means: Option<([f64; 3], [f64; 3])> = valid_occ_hints.and_then(|hints| {
                let mut fg_s = [0.0f64; 3];
                let mut fg_c = 0usize;
                let mut bg_s = [0.0f64; 3];
                let mut bg_c = 0usize;
                let roi = search_rois.as_ref().map(|r| &r[t]);
                for p in 0..px_count {
                    let off = p * 3;
                    if hints[t][p] {
                        fg_s[0] += f64::from(rgb[off]);
                        fg_s[1] += f64::from(rgb[off + 1]);
                        fg_s[2] += f64::from(rgb[off + 2]);
                        fg_c += 1;
                    } else if roi.is_some_and(|r| r[p]) && !seed_exclude[t][p] {
                        // Prefer high-observation unoccluded ring pixels for clean background mean.
                        let x = p % width;
                        let y = p / width;
                        let pr = hom.apply([x as f64, y as f64]);
                        let mx = (pr[0] - ox as f64).round() as isize;
                        let my = (pr[1] - oy as f64).round() as isize;
                        let high_obs = mx >= 0
                            && my >= 0
                            && (mx as usize) < mw
                            && (my as usize) < mh
                            && pass1_counts[my as usize * mw + mx as usize] >= low_obs_thresh;
                        if high_obs {
                            bg_s[0] += f64::from(rgb[off]);
                            bg_s[1] += f64::from(rgb[off + 1]);
                            bg_s[2] += f64::from(rgb[off + 2]);
                            bg_c += 1;
                        }
                    }
                }
                (fg_c >= 16 && bg_c >= 32).then(|| {
                    (
                        [
                            fg_s[0] / fg_c as f64,
                            fg_s[1] / fg_c as f64,
                            fg_s[2] / fg_c as f64,
                        ],
                        [
                            bg_s[0] / bg_c as f64,
                            bg_s[1] / bg_c as f64,
                            bg_s[2] / bg_c as f64,
                        ],
                    )
                })
            });

            for y in 0..height {
                let yf = y as f64;
                let row = y * width;
                for x in 0..width {
                    let pr = hom.apply([x as f64, yf]);
                    let mx = pr[0] - ox as f64;
                    let my = pr[1] - oy as f64;
                    let p = row + x;
                    let Some(bg_rgb) =
                        sample_bg_ref_bilinear(&pass1_mosaic, &all_known, mw, mh, mx, my)
                    else {
                        continue;
                    };
                    let off = p * 3;
                    let d = ((f64::from(rgb[off]) - bg_rgb[0]).abs()
                        + (f64::from(rgb[off + 1]) - bg_rgb[1]).abs()
                        + (f64::from(rgb[off + 2]) - bg_rgb[2]).abs())
                        / 3.0;
                    residual[p] = d as f32;
                    if (x & 3) == 0 && (y & 3) == 0 {
                        let in_search = search_rois.as_ref().is_some_and(|rois| rois[t][p]);
                        if !in_search {
                            bg_res_vals.push(d as f32);
                        }
                    }
                }
            }

            let bg_med = if !bg_res_vals.is_empty() {
                bg_res_vals.sort_by(|a, b| a.total_cmp(b));
                f64::from(bg_res_vals[bg_res_vals.len() / 2])
            } else {
                3.0
            };
            let tau = (3.4 * bg_med).clamp(15.0, 42.0) as f32;

            let mut raw_extra = vec![false; px_count];
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    let p = row + x;
                    if let Some(ref rois) = search_rois
                        && !rois[t][p]
                    {
                        continue;
                    }
                    if residual[p] > tau {
                        raw_extra[p] = true;
                        continue;
                    }
                    // Catch trailing appendages (tail/paws) occupying cells previously occluded by
                    // the 3D proxy in >40% of frames (`obs_count < low_obs_thresh`).
                    if let Some((fg_m, bg_m)) = fg_bg_means {
                        let pr = hom.apply([x as f64, y as f64]);
                        let mx = (pr[0] - ox as f64).round() as isize;
                        let my = (pr[1] - oy as f64).round() as isize;
                        if mx >= 0
                            && my >= 0
                            && (mx as usize) < mw
                            && (my as usize) < mh
                            && pass1_counts[my as usize * mw + mx as usize] < low_obs_thresh
                        {
                            let off = p * 3;
                            let px = [
                                f64::from(rgb[off]),
                                f64::from(rgb[off + 1]),
                                f64::from(rgb[off + 2]),
                            ];
                            let d_fg = ((px[0] - fg_m[0]).abs()
                                + (px[1] - fg_m[1]).abs()
                                + (px[2] - fg_m[2]).abs())
                                / 3.0;
                            let d_bg = ((px[0] - bg_m[0]).abs()
                                + (px[1] - bg_m[1]).abs()
                                + (px[2] - bg_m[2]).abs())
                                / 3.0;
                            if d_bg > 22.0 && d_fg < 0.65 * d_bg {
                                raw_extra[p] = true;
                            }
                        }
                    }
                }
            }

            // 3x3 speckle filter (keep extra motion pixels with >= 4/9 active neighbors).
            let mut clean_extra = vec![false; px_count];
            for y in 1..(height - 1) {
                let row = y * width;
                for x in 1..(width - 1) {
                    let p = row + x;
                    if !raw_extra[p] {
                        continue;
                    }
                    let mut cnt = 0u8;
                    for dy in -1isize..=1 {
                        let rr = (y as isize + dy) as usize * width;
                        for dx in -1isize..=1 {
                            if raw_extra[rr + (x as isize + dx) as usize] {
                                cnt += 1;
                            }
                        }
                    }
                    if cnt >= 3 {
                        clean_extra[p] = true;
                    }
                }
            }

            let dilated_extra = dilate_mask(&clean_extra, width, height, 3);
            let extra_frac = dilated_extra.iter().filter(|&&b| b).count() as f64 / px_count as f64;
            let mut fg = seed_exclude[t].clone();
            // Safety guard: never allow raw residual outliers alone to erase >65% of the frame.
            if extra_frac <= 0.65 {
                for (f, &e) in fg.iter_mut().zip(&dilated_extra) {
                    *f |= e;
                }
            }
            fg
        })
        .collect();

    // Pass 2: Final excluded-foreground mosaic median strictly over `!refined_fg[t]`.
    let (mut pass2_mosaic, pass2_known, _) = build_excluded_mosaic(
        frames_rgb,
        &refined_fg,
        &sample_ids,
        &h_from_ref,
        &mosaic_canvas,
    );

    // Pass 3: Anisotropic Gauss-Seidel SOR harmonic PDE fill on persistent 0-observation cores.
    let hole_pixels = fill_harmonic_holes_anisotropic(&mut pass2_mosaic, &pass2_known, mw, mh, 64);
    let inpainted_fraction = hole_pixels as f64 / (mw * mh).max(1) as f64;

    // Pass 4: Back-warp clean plate to each frame with boundary-ring exposure matching and
    // 3 px smooth feathering so untouched exterior pixels remain 100% bit-exact verbatim.
    let feather_r = 3usize;
    let per_frame_out: Vec<(Vec<u8>, Vec<u8>)> = (0..n)
        .into_par_iter()
        .map(|t| {
            let src = &frames_rgb[t];
            let fg = &refined_fg[t];
            let hom = &h_to_ref[t];
            let alpha = feather_mask_alpha(fg, width, height, feather_r);
            let outer_ring = dilate_mask(fg, width, height, feather_r + 4);

            // Estimate per-channel additive exposure offset on the clean outer boundary ring so
            // mild auto-exposure shifts leave zero seam at the mask boundary.
            let mut dr_vals: Vec<f32> = Vec::new();
            let mut dg_vals: Vec<f32> = Vec::new();
            let mut db_vals: Vec<f32> = Vec::new();
            for y in (0..height).step_by(2) {
                let row = y * width;
                for x in (0..width).step_by(2) {
                    let p = row + x;
                    if outer_ring[p] && alpha[p] == 0.0 {
                        let pr = hom.apply([x as f64, y as f64]);
                        let mx = pr[0] - ox as f64;
                        let my = pr[1] - oy as f64;
                        if let Some(bg_rgb) =
                            sample_bg_ref_bilinear(&pass2_mosaic, &all_known, mw, mh, mx, my)
                        {
                            let off = p * 3;
                            dr_vals.push(f32::from(src[off]) - bg_rgb[0] as f32);
                            dg_vals.push(f32::from(src[off + 1]) - bg_rgb[1] as f32);
                            db_vals.push(f32::from(src[off + 2]) - bg_rgb[2] as f32);
                        }
                    }
                }
            }
            let gain_bias = if dr_vals.len() >= 12 {
                dr_vals.sort_by(|a, b| a.total_cmp(b));
                dg_vals.sort_by(|a, b| a.total_cmp(b));
                db_vals.sort_by(|a, b| a.total_cmp(b));
                let mid = dr_vals.len() / 2;
                [
                    f64::from(dr_vals[mid]).clamp(-18.0, 18.0),
                    f64::from(dg_vals[mid]).clamp(-18.0, 18.0),
                    f64::from(db_vals[mid]).clamp(-18.0, 18.0),
                ]
            } else {
                [0.0; 3]
            };

            let mut clean = src.clone();
            let mut mask_u8 = vec![0u8; px_count];
            for y in 0..height {
                let yf = y as f64;
                let row = y * width;
                for x in 0..width {
                    let p = row + x;
                    if fg[p] {
                        mask_u8[p] = 255;
                    }
                    let a = f64::from(alpha[p]);
                    if a <= 0.0 {
                        // Exterior untouched background: strictly bit-exact verbatim!
                        continue;
                    }
                    let pr = hom.apply([x as f64, yf]);
                    let mx = pr[0] - ox as f64;
                    let my = pr[1] - oy as f64;
                    if let Some(bg_rgb) =
                        sample_bg_ref_bilinear(&pass2_mosaic, &all_known, mw, mh, mx, my)
                    {
                        let off = p * 3;
                        for c in 0..3 {
                            let target = (bg_rgb[c] + gain_bias[c]).clamp(0.0, 255.0);
                            let blended = f64::from(src[off + c]) * (1.0 - a) + target * a;
                            clean[off + c] = blended.round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
            }
            (clean, mask_u8)
        })
        .collect();

    let mut clean_frames = Vec::with_capacity(n);
    let mut orig_masks = Vec::with_capacity(n);
    for (c, m) in per_frame_out {
        clean_frames.push(c);
        orig_masks.push(m);
    }

    // Measure ghost reduction inside the swept subject footprint via consecutive homography-aligned
    // temporal consistency (with boundary-jump fallback for stationary masked objects).
    let mut raw_temp_sum = 0.0f64;
    let mut clean_temp_sum = 0.0f64;
    let mut temp_cnt = 0usize;
    for t in 0..(n - 1) {
        let h_t_to_next = h_from_ref[t + 1].after(&h_to_ref[t]);
        for y in (0..height).step_by(2) {
            let row = y * width;
            for x in (0..width).step_by(2) {
                let p = row + x;
                let q = h_t_to_next.apply([x as f64, y as f64]);
                let qx = q[0].round() as isize;
                let qy = q[1].round() as isize;
                if qx < 0 || qy < 0 || (qx as usize) >= width || (qy as usize) >= height {
                    continue;
                }
                let q_idx = qy as usize * width + qx as usize;
                if !refined_fg[t][p] && !refined_fg[t + 1][q_idx] {
                    continue;
                }
                let q_off = q_idx * 3;
                let p_off = p * 3;
                let dr = ((f64::from(frames_rgb[t][p_off]) - f64::from(frames_rgb[t + 1][q_off]))
                    .abs()
                    + (f64::from(frames_rgb[t][p_off + 1])
                        - f64::from(frames_rgb[t + 1][q_off + 1]))
                    .abs()
                    + (f64::from(frames_rgb[t][p_off + 2])
                        - f64::from(frames_rgb[t + 1][q_off + 2]))
                    .abs())
                    / 3.0;
                let dc = ((f64::from(clean_frames[t][p_off])
                    - f64::from(clean_frames[t + 1][q_off]))
                .abs()
                    + (f64::from(clean_frames[t][p_off + 1])
                        - f64::from(clean_frames[t + 1][q_off + 1]))
                    .abs()
                    + (f64::from(clean_frames[t][p_off + 2])
                        - f64::from(clean_frames[t + 1][q_off + 2]))
                    .abs())
                    / 3.0;
                raw_temp_sum += dr;
                clean_temp_sum += dc;
                temp_cnt += 1;
            }
        }
    }

    let ghost_reduction_ratio = if temp_cnt > 0 && raw_temp_sum / temp_cnt as f64 >= 2.0 {
        1.0 - (clean_temp_sum / raw_temp_sum).clamp(0.0, 1.0)
    } else {
        // Stationary masked subject fallback: compare interior deviation from the clean outer
        // boundary ring before vs after harmonic PDE fill.
        let mut raw_dev = 0.0f64;
        let mut clean_dev = 0.0f64;
        let mut dev_cnt = 0usize;
        for t in 0..n {
            let ring = dilate_mask(&refined_fg[t], width, height, 6);
            let mut ring_sum = [0.0f64; 3];
            let mut ring_cnt = 0usize;
            for p in 0..px_count {
                if ring[p] && !refined_fg[t][p] {
                    let o = p * 3;
                    ring_sum[0] += f64::from(frames_rgb[t][o]);
                    ring_sum[1] += f64::from(frames_rgb[t][o + 1]);
                    ring_sum[2] += f64::from(frames_rgb[t][o + 2]);
                    ring_cnt += 1;
                }
            }
            if ring_cnt == 0 {
                continue;
            }
            let rm = [
                ring_sum[0] / ring_cnt as f64,
                ring_sum[1] / ring_cnt as f64,
                ring_sum[2] / ring_cnt as f64,
            ];
            for (p, &is_fg) in refined_fg[t].iter().enumerate().take(px_count) {
                if !is_fg {
                    continue;
                }
                let o = p * 3;
                raw_dev += ((f64::from(frames_rgb[t][o]) - rm[0]).abs()
                    + (f64::from(frames_rgb[t][o + 1]) - rm[1]).abs()
                    + (f64::from(frames_rgb[t][o + 2]) - rm[2]).abs())
                    / 3.0;
                clean_dev += ((f64::from(clean_frames[t][o]) - rm[0]).abs()
                    + (f64::from(clean_frames[t][o + 1]) - rm[1]).abs()
                    + (f64::from(clean_frames[t][o + 2]) - rm[2]).abs())
                    / 3.0;
                dev_cnt += 1;
            }
        }
        if dev_cnt > 0 && raw_dev > 1e-6 {
            1.0 - (clean_dev / raw_dev).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };

    Some(CleanPlateSequence {
        mode,
        clean_frames,
        orig_masks,
        inpainted_fraction,
        ghost_reduction_ratio,
    })
}
