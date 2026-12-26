//! Zero-model monocular visual odometry & epipolar $\mathrm{SO}(3)/\mathrm{SE}(3)$ camera tracker.
//!
//! Engine-layer driver over [`gauge_track::camera::solve_with`] and
//! [`gauge_track::camera::cuts::segment_frames`]. Automatically partitions multi-shot edits into
//! coherent camera segments using:
//! 1. Sequence editorial clip boundaries (ignoring continuous splits of the same media) and cached
//!    [`gauge_media::media::index::MediaIndex::cuts`],
//! 2. Coarse low-resolution visual cut discovery with binary-search frame localization and
//!    projective-geometry (KLT + RANSAC homography) verification to reject fast-pan false cuts,
//! 3. Independent per-shot `SO(3)` / `SE(3)` GRIC solves (with dense 2D zoom/pan fallback) run in
//!    parallel via Rayon after a single chronological decode pass, emitted as non-overlapping
//!    `gen=camera@1` clips on the target camera track.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use gauge_compose::{ComposeOptions, Compositor, Pass};
use gauge_model::{
    Catalog, Clip, ColorSpace, Content, Id, Media, Project, Rate, Sequence, Time, Track, TrackKind,
};
use gauge_track::camera::{
    self,
    cuts::{compare_frames, segment_frames, ShotSegment},
    CameraRegime, Frame, ShotAlignment, SolveOptions, SolvedCamera, SolvedShot,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::interior_flow::luma_01;
use gauge_media::error::{EngineError, Result};
use gauge_media::media::derivatives::DerivativeCache;
use gauge_media::media::index::cached_media_index;

/// Gauge's canonical resting vertical field of view in degrees (matches `gauge_geom::place::Camera::RESTING_FOV`).
pub const GAUGE_RESTING_FOV_DEG: f64 = gauge_geom::place::Camera::RESTING_FOV;

/// Maximum working-resolution frames decoded across all shots in one multi-shot track.
const MAX_TOTAL_WORK_FRAMES: usize = 720;
/// Width used for coarse low-resolution visual cut discovery and bisection.
const CUT_SCAN_WIDTH: f64 = 160.0;
/// Maximum coarse probe frames per editorial interval before bisection.
const MAX_COARSE_SCAN_FRAMES: usize = 120;
/// Maximum distinct shot-group representatives retained for cross-shot $\mathrm{Sim}(3)$
/// visual relocalization to keep multi-location edits bounded in runtime.
const MAX_RELOCALIZE_GROUPS: usize = 4;

/// Physical camera motion regime selected automatically via Torr's GRIC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraTrackRegime {
    Static,
    PureRotation,
    ParallaxSe3,
}

impl From<CameraRegime> for CameraTrackRegime {
    fn from(regime: CameraRegime) -> Self {
        match regime {
            CameraRegime::Static => Self::Static,
            CameraRegime::PureRotation => Self::PureRotation,
            CameraRegime::ParallaxSe3 => Self::ParallaxSe3,
        }
    }
}

/// Configuration for zero-model camera tracking.
#[derive(Clone, Debug)]
pub struct CameraTrackSpec {
    /// Optional start time within the sequence (defaults to `Time::ZERO`).
    pub from: Option<Time>,
    /// Optional end time within the sequence (defaults to sequence duration).
    pub to: Option<Time>,
    /// Maximum number of sampled frames to track per shot (`3..=240`, default `24`).
    pub max_frames: usize,
    /// Optional known vertical field of view in degrees; when `None`, uses Gauge's resting 40°
    /// (with IAC self-calibration enabled for wide pure-rotation shots).
    pub fov: Option<f64>,
    /// Optional normalized `[x0, y0, x1, y1]` subject box excluded from background corner seeding.
    pub exclude_bbox: Option<[f64; 4]>,
    /// Target track id for the emitted `.gauge` edit script (default `"V_cam"`).
    pub track_id: String,
    /// Base clip id for the emitted `.gauge` edit script (default `"cam1"`). Additional shots in a
    /// multi-shot track receive fresh non-colliding ids (`cam2`, `cam3`, …).
    pub clip_id: String,
    /// Working resolution width in pixels (`160..=640`, default `384`).
    pub work_width: u32,
    /// When `true` (default), automatically split multi-shot spans at editorial, cached media-index,
    /// and visually verified cuts and solve each shot independently.
    pub split_cuts: bool,
    /// Optional project directory for reading cached `MediaIndex::cuts` without spawning FFmpeg.
    pub project_dir: Option<PathBuf>,
    /// Clip ids already in use or retired in the full project (useful when tracking a stripped
    /// background-only clone so multi-shot ids never collide on re-track).
    pub reserved_ids: Vec<String>,
    /// Optional project-scoped catalog for expanding project-local looks during compositing.
    pub catalog: Option<Arc<Catalog>>,
}

impl Default for CameraTrackSpec {
    fn default() -> Self {
        Self {
            from: None,
            to: None,
            max_frames: 24,
            fov: None,
            exclude_bbox: None,
            track_id: "V_cam".to_owned(),
            clip_id: "cam1".to_owned(),
            work_width: 384,
            split_cuts: true,
            project_dir: None,
            reserved_ids: Vec::new(),
            catalog: None,
        }
    }
}

/// One solved camera pose keyframe in Gauge `gen=camera@1` parameter coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraKeyframe {
    pub at_secs: f64,
    /// Horizontal camera offset in canvas widths.
    pub x: f64,
    /// Vertical camera offset in canvas heights (+Y down).
    pub y: f64,
    /// Depth camera offset in canvas heights (+Z forward).
    pub z: f64,
    /// Yaw in degrees (+pan turns camera right).
    pub pan: f64,
    /// Pitch in degrees (+tilt tilts camera up).
    pub tilt: f64,
    /// Roll in degrees (clockwise about forward axis).
    pub roll: f64,
    /// Vertical field of view in degrees.
    pub fov: f64,
}

/// One independently solved coherent shot within a camera track.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraShotResult {
    pub index: usize,
    pub clip_id: String,
    pub start_secs: f64,
    pub end_secs: f64,
    pub regime: CameraTrackRegime,
    pub fov_deg: f64,
    pub keyframes: Vec<CameraKeyframe>,
    pub tracked_points: usize,
    pub inlier_points: usize,
    pub mean_reproj_px: f64,
    pub gric_homography: f64,
    pub gric_essential: f64,
    /// Number of triangulated 3D sparse points recovered for this shot.
    #[serde(default)]
    pub points_count: usize,
    /// Visual-location group id (`0, 1, ...`); shots sharing a `shot_group` live in the same
    /// unified $\mathrm{Sim}(3)$ world gauge.
    #[serde(default)]
    pub shot_group: usize,
    /// Representative shot index this shot was aligned into via cross-shot $\mathrm{Sim}(3)$
    /// relocalization, if any.
    #[serde(default)]
    pub aligned_to_shot: Option<usize>,
    /// Number of verified 3D $\mathrm{Sim}(3)$ inliers supporting cross-shot alignment (`0`
    /// for group representatives or unaligned shots).
    #[serde(default)]
    pub alignment_inliers: usize,
}

/// Complete output of zero-model camera tracking (single-shot or multi-shot).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CameraTrackResult {
    pub regime: CameraTrackRegime,
    pub fov_deg: f64,
    pub keyframes: Vec<CameraKeyframe>,
    pub tracked_points: usize,
    pub inlier_points: usize,
    /// Mean reprojection error in working-resolution pixels, verified directly against Gauge's
    /// pinhole projection (`gauge_geom::place::Camera::of` model).
    pub mean_reproj_px: f64,
    pub gric_homography: f64,
    pub gric_essential: f64,
    /// Number of scene cuts detected across the tracked span.
    #[serde(default)]
    pub cuts_detected: usize,
    /// Detected cut timestamps in seconds (in ascending order).
    #[serde(default)]
    pub cut_times_secs: Vec<f64>,
    /// Per-shot independent camera solves in chronological order (always non-empty on `Ok`).
    #[serde(default)]
    pub shots: Vec<CameraShotResult>,
    pub elapsed_ms: u64,
    /// Ready-to-apply Gauge edit script adding/updating `gen=camera@1` clip(s).
    pub script: String,
}

fn frame_luma_downsampled(rgba: &[u8], w: usize, h: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let sy = (y * h / dh).min(h.saturating_sub(1));
        for x in 0..dw {
            let sx = (x * w / dw).min(w.saturating_sub(1));
            let o = (sy * w + sx) * 4;
            out[y * dw + x] = luma_01(rgba[o], rgba[o + 1], rgba[o + 2]);
        }
    }
    out
}

struct DenseFallbackSolve {
    keyframes: Vec<CameraKeyframe>,
    tracked_points: usize,
    inlier_points: usize,
    mean_reproj_px: f64,
}

/// Robust Huber-IRLS 2D similarity `(tx, ty, zoom_alpha)` fallback over dense optical flow when
/// epipolar feature tracking collapses to `Static` on pure-zoom or stepped-frame anime footage.
fn fallback_dense_2d_zoom_pan(
    frames: &[(usize, usize, Vec<u8>)],
    timestamps_secs: &[f64],
    base_fov: f64,
    exclude_bbox: Option<[f64; 4]>,
) -> Option<DenseFallbackSolve> {
    let n = frames.len();
    if n < 3 {
        return None;
    }
    let (w, h, _) = frames[0];
    let dw = w.min(160);
    let dh = ((h * dw) / w.max(1)).clamp(32, 120);
    let lumas: Vec<Vec<f32>> = frames
        .iter()
        .map(|(_, _, rgba)| frame_luma_downsampled(rgba, w, h, dw, dh))
        .collect();
    let cx = 0.5 * dw as f64;
    let cy = 0.5 * dh as f64;
    let half_tan0 = (0.5 * base_fov.to_radians()).tan().max(1e-4);
    let f_px = 0.5 * dh as f64 / half_tan0;
    // Anchor frame-0 eye at `z_world = -f_norm` so the `z = 0` plane fills the frame for any
    // `base_fov != 40°` (matching `gric.rs` and `static_fallback_shot`).
    let rest_dist = gauge_geom::place::Camera::resting_distance_norm();
    let f_norm = 0.5 / half_tan0;
    let z_origin = rest_dist - f_norm;
    let scale_to_work = h as f64 / dh.max(1) as f64;

    let mut cum_log_scale = 0.0f64;
    let mut cum_pan_deg = 0.0f64;
    let mut cum_tilt_deg = 0.0f64;
    let mut kfs = Vec::with_capacity(n);
    kfs.push(CameraKeyframe {
        at_secs: timestamps_secs[0],
        x: 0.0,
        y: 0.0,
        z: z_origin,
        pan: 0.0,
        tilt: 0.0,
        roll: 0.0,
        fov: base_fov,
    });

    // Compute per-pair pyramidal dense optical flow + Huber-IRLS 2D similarity in parallel.
    let deltas: Vec<(f64, f64, f64, usize, usize, f64)> = (1..n)
        .into_par_iter()
        .map(|k| {
            // What is read of this flow is three numbers fitted to the whole frame, and a pan
            // moves all of it many pixels: the wide pyramid, which reaches them.
            let flow = crate::interior_flow::compute_dense_flow_with(
                &lumas[k - 1],
                &lumas[k],
                dw,
                dh,
                crate::interior_flow::FlowPyramid::WIDE,
            );
            let mut samples: Vec<(f64, f64, f64, f64)> = Vec::new();
            for y in (4..dh.saturating_sub(4)).step_by(3) {
                let yn = y as f64 / dh as f64;
                for x in (4..dw.saturating_sub(4)).step_by(3) {
                    let xn = x as f64 / dw as f64;
                    if let Some([bx0, by0, bx1, by1]) = exclude_bbox
                        && xn >= bx0
                        && xn <= bx1
                        && yn >= by0
                        && yn <= by1
                    {
                        continue;
                    }
                    let idx = y * dw + x;
                    if flow.conf[idx] < 0.12 {
                        continue;
                    }
                    let ux = f64::from(flow.u[idx]);
                    let vy = f64::from(flow.v[idx]);
                    if ux.is_finite() && vy.is_finite() && ux.hypot(vy) < (dw as f64) * 0.25 {
                        samples.push((x as f64 - cx, y as f64 - cy, ux, vy));
                    }
                }
            }
            if samples.len() < 24 {
                return (0.0, 0.0, 0.0, 0, 0, 0.0);
            }
            // 4-step Huber IRLS solving `u ≈ tx + alpha * rx`, `v ≈ ty + alpha * ry`.
            let (mut tx, mut ty, mut alpha) = (0.0f64, 0.0f64, 0.0f64);
            for _ in 0..4 {
                let mut a00 = 0.0;
                let mut a02 = 0.0;
                let mut a12 = 0.0;
                let mut a22 = 0.0;
                let mut b0 = 0.0;
                let mut b1 = 0.0;
                let mut b2 = 0.0;
                for &(rx, ry, ux, vy) in &samples {
                    let ru = ux - (tx + alpha * rx);
                    let rv = vy - (ty + alpha * ry);
                    let r = ru.hypot(rv);
                    let wt = if r <= 1.2 { 1.0 } else { 1.2 / r };
                    a00 += wt;
                    a02 += wt * rx;
                    a12 += wt * ry;
                    a22 += wt * (rx * rx + ry * ry);
                    b0 += wt * ux;
                    b1 += wt * vy;
                    b2 += wt * (rx * ux + ry * vy);
                }
                if a00 > 1e-6 {
                    let denom = a22 - (a02 * a02 + a12 * a12) / a00;
                    if denom > 1e-6 {
                        alpha = ((b2 - (a02 * b0 + a12 * b1) / a00) / denom).clamp(-0.18, 0.18);
                    }
                    tx = (b0 - a02 * alpha) / a00;
                    ty = (b1 - a12 * alpha) / a00;
                }
            }
            let mut inliers = 0usize;
            let mut inlier_err_sum = 0.0f64;
            let mut all_err_sum = 0.0f64;
            for &(rx, ry, ux, vy) in &samples {
                let r_down = (ux - (tx + alpha * rx)).hypot(vy - (ty + alpha * ry));
                let r_work = r_down * scale_to_work;
                all_err_sum += r_work;
                if r_down <= 1.5 {
                    inliers += 1;
                    inlier_err_sum += r_work;
                }
            }
            let err_sum = if inliers > 0 {
                inlier_err_sum
            } else {
                all_err_sum
            };
            (tx, ty, alpha, samples.len(), inliers, err_sum)
        })
        .collect();

    let mut total_samples = 0usize;
    let mut total_inliers = 0usize;
    let mut total_err_sum = 0.0f64;
    let mut total_err_cnt = 0usize;
    let mut valid_pairs = 0usize;

    for (idx, &(tx, ty, alpha, pair_samples, pair_inliers, pair_err_sum)) in
        deltas.iter().enumerate()
    {
        let k = idx + 1;
        if pair_samples > 0 {
            valid_pairs += 1;
            total_samples += pair_samples;
            total_inliers += pair_inliers;
            total_err_sum += pair_err_sum;
            total_err_cnt += if pair_inliers > 0 {
                pair_inliers
            } else {
                pair_samples
            };
        }
        // Background image shifting right (+tx) means camera panned left (-pan);
        // background expanding outward (+alpha) means camera zoomed in (smaller fov).
        // Use current instantaneous focal length `f_px * scale` so zoom does not bias pan/tilt.
        let f_cur = (f_px * cum_log_scale.exp()).max(1e-3);
        cum_pan_deg = (cum_pan_deg - (tx / f_cur).atan().to_degrees()).clamp(-75.0, 75.0);
        cum_tilt_deg = (cum_tilt_deg + (ty / f_cur).atan().to_degrees()).clamp(-45.0, 45.0);
        cum_log_scale = (cum_log_scale + (1.0 + alpha).clamp(0.75, 1.35).ln()).clamp(-1.2, 1.2);
        let scale = cum_log_scale.exp();
        let fov = (2.0 * (half_tan0 / scale).atan().to_degrees()).clamp(12.0, 95.0);
        kfs.push(CameraKeyframe {
            at_secs: timestamps_secs[k],
            x: 0.0,
            y: 0.0,
            z: z_origin,
            pan: cum_pan_deg,
            tilt: cum_tilt_deg,
            roll: 0.0,
            fov,
        });
    }

    let max_zoom = kfs
        .iter()
        .map(|k| (k.fov - base_fov).abs())
        .fold(0.0f64, f64::max);
    let max_rot = kfs
        .iter()
        .map(|k| k.pan.abs().max(k.tilt.abs()))
        .fold(0.0f64, f64::max);
    if max_zoom >= 2.2 || max_rot >= 1.8 {
        let tracked_points = total_samples / valid_pairs.max(1);
        let inlier_points = total_inliers / valid_pairs.max(1);
        let mean_reproj_px = if total_err_cnt > 0 {
            total_err_sum / total_err_cnt as f64
        } else {
            0.0
        };
        Some(DenseFallbackSolve {
            keyframes: kfs,
            tracked_points,
            inlier_points,
            mean_reproj_px,
        })
    } else {
        None
    }
}

fn keyframe_from_solved(at_secs: f64, c: &SolvedCamera) -> CameraKeyframe {
    CameraKeyframe {
        at_secs,
        x: c.x,
        y: c.y,
        z: c.z,
        pan: c.pan,
        tilt: c.tilt,
        roll: c.roll,
        fov: c.fov,
    }
}

fn format_camera_clip_lines(
    keyframes: &[CameraKeyframe],
    fps: f64,
    at_f: i64,
    dur_f: i64,
    start_secs: f64,
    track_id: &str,
    clip_id: &str,
) -> [String; 2] {
    let r4 = |v: f64| (v * 10_000.0).round() / 10_000.0 + 0.0;
    let r2 = |v: f64| (v * 100.0).round() / 100.0 + 0.0;
    let max_rel = (dur_f - 1).max(0);

    let mut kept: Vec<(i64, &CameraKeyframe)> = Vec::with_capacity(keyframes.len());
    for kf in keyframes {
        let rf = ((kf.at_secs - start_secs) * fps)
            .round()
            .clamp(0.0, max_rel as f64) as i64;
        if let Some((last_f, last_kf)) = kept.last_mut()
            && rf <= *last_f
        {
            if *last_f < max_rel {
                let next_f = *last_f + 1;
                kept.push((next_f, kf));
            } else {
                *last_kf = kf;
            }
            continue;
        }
        kept.push((rf, kf));
    }

    let fmt_curve = |vals: Vec<f64>| -> String {
        if vals.len() <= 1 || vals.iter().all(|&v| (v - vals[0]).abs() < 1e-6) {
            return format!("{}", vals.first().copied().unwrap_or(0.0));
        }
        let parts: Vec<String> = kept
            .iter()
            .zip(vals)
            .map(|(&(f, _), v)| format!("{f}f:{v}"))
            .collect();
        format!("{{{}}}", parts.join(" "))
    };

    let cx = fmt_curve(kept.iter().map(|(_, k)| r4(k.x)).collect());
    let cy = fmt_curve(kept.iter().map(|(_, k)| r4(k.y)).collect());
    let cz = fmt_curve(kept.iter().map(|(_, k)| r4(k.z)).collect());
    let cpan = fmt_curve(kept.iter().map(|(_, k)| r2(k.pan)).collect());
    let ctilt = fmt_curve(kept.iter().map(|(_, k)| r2(k.tilt)).collect());
    let croll = fmt_curve(kept.iter().map(|(_, k)| r2(k.roll)).collect());
    let fov = fmt_curve(kept.iter().map(|(_, k)| r2(k.fov)).collect());

    [
        format!("overwrite gen=camera@1 at={at_f}f dur={dur_f}f on={track_id} as={clip_id}"),
        format!(
            "set {clip_id} geodesic=true fov={fov} x={cx} y={cy} z={cz} pan={cpan} tilt={ctilt} roll={croll}"
        ),
    ]
}

/// Format solved `gen=camera@1` keyframes into a ready-to-apply `.gauge` edit script with
/// `geodesic=true` $SE(3)$ interpolation.
pub fn build_camera_script(
    keyframes: &[CameraKeyframe],
    fps: f64,
    start_secs: f64,
    dur_secs: f64,
    track_id: &str,
    clip_id: &str,
    add_track: bool,
) -> String {
    let at_f = (start_secs * fps).round().max(0.0) as i64;
    let dur_f = (dur_secs * fps).round().max(1.0) as i64;
    let mut lines = Vec::new();
    if add_track {
        lines.push(format!("track add {track_id} video"));
    }
    lines.extend(format_camera_clip_lines(
        keyframes, fps, at_f, dur_f, start_secs, track_id, clip_id,
    ));
    lines.join("\n")
}

/// Format one or more independently solved camera shots into a single atomic `.gauge` edit script
/// with strictly non-overlapping `gen=camera@1` clips on `track_id`.
pub fn build_multishot_camera_script(
    shots: &[CameraShotResult],
    fps: f64,
    track_id: &str,
    add_track: bool,
) -> String {
    let mut lines = Vec::new();
    if add_track {
        lines.push(format!("track add {track_id} video"));
    }
    let starts_f: Vec<i64> = shots
        .iter()
        .map(|s| (s.start_secs * fps).round().max(0.0) as i64)
        .collect();
    let mut cursor_f = 0i64;
    for (idx, shot) in shots.iter().enumerate() {
        let at_f = if idx == 0 {
            starts_f[0]
        } else {
            starts_f[idx].max(cursor_f)
        };
        let end_f = if idx + 1 < shots.len() {
            starts_f[idx + 1].max(at_f + 1)
        } else {
            ((shot.end_secs * fps).round() as i64).max(at_f + 1)
        };
        let dur_f = (end_f - at_f).max(1);
        cursor_f = at_f + dur_f;
        let clip_start_secs = at_f as f64 / fps.max(1.0);
        lines.extend(format_camera_clip_lines(
            &shot.keyframes,
            fps,
            at_f,
            dur_f,
            clip_start_secs,
            track_id,
            &shot.clip_id,
        ));
    }
    lines.join("\n")
}

/// Allocate `count` unique, non-colliding clip ids starting from `base_id` while skipping `reserved`.
fn allocate_shot_clip_ids(base_id: &str, count: usize, reserved: &HashSet<String>) -> Vec<String> {
    if count == 0 {
        return Vec::new();
    }
    let mut used = reserved.clone();
    let mut ids = Vec::with_capacity(count);

    // Parse an optional trailing decimal counter (`cam1` -> stem "cam", next 2; `hero` -> "hero_", 2).
    let digits_start = base_id
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |idx| idx + 1);
    let (stem, mut next_num) = if digits_start < base_id.len() {
        let stem = &base_id[..digits_start];
        let num = base_id[digits_start..].parse::<usize>().unwrap_or(1);
        (stem.to_owned(), num)
    } else {
        (format!("{base_id}_"), 2)
    };

    if !used.contains(base_id) {
        used.insert(base_id.to_owned());
        ids.push(base_id.to_owned());
        if digits_start < base_id.len() {
            next_num += 1;
        }
    }

    while ids.len() < count {
        let cand = format!("{stem}{next_num}");
        next_num += 1;
        if used.insert(cand.clone()) {
            ids.push(cand);
        }
    }
    ids
}

struct SolvedShotUnit {
    regime: CameraTrackRegime,
    fov_deg: f64,
    keyframes: Vec<CameraKeyframe>,
    tracked_points: usize,
    inlier_points: usize,
    mean_reproj_px: f64,
    gric_homography: f64,
    gric_essential: f64,
    solved_shot: Option<SolvedShot>,
    points_count: usize,
    shot_group: usize,
    aligned_to_shot: Option<usize>,
    alignment_inliers: usize,
}

fn static_fallback_shot(timestamps_secs: &[f64], fov: Option<f64>) -> SolvedShotUnit {
    let fov_deg = fov.unwrap_or(GAUGE_RESTING_FOV_DEG).clamp(15.0, 120.0);
    let f_px = 0.5 / (fov_deg.to_radians() * 0.5).tan();
    let rest = gauge_geom::place::Camera::resting_distance_norm();
    let z_origin = rest - f_px;
    let keyframes = timestamps_secs
        .iter()
        .map(|&at_secs| CameraKeyframe {
            at_secs,
            x: 0.0,
            y: 0.0,
            z: z_origin,
            pan: 0.0,
            tilt: 0.0,
            roll: 0.0,
            fov: fov_deg,
        })
        .collect();
    SolvedShotUnit {
        regime: CameraTrackRegime::Static,
        fov_deg,
        keyframes,
        tracked_points: 0,
        inlier_points: 0,
        mean_reproj_px: 0.0,
        gric_homography: 0.0,
        gric_essential: 0.0,
        solved_shot: None,
        points_count: 0,
        shot_group: 0,
        aligned_to_shot: None,
        alignment_inliers: 0,
    }
}

fn solve_coherent_shot(
    frames: &[(usize, usize, Vec<u8>)],
    timestamps_secs: &[f64],
    spec: &CameraTrackSpec,
) -> Result<SolvedShotUnit> {
    let n = frames.len();
    if n < 3 {
        return Err(EngineError::msg(
            "camera tracking requires at least 3 frames per shot",
        ));
    }
    let solved = camera::solve_with(
        n,
        SolveOptions {
            fov: spec.fov,
            exclude_bbox: spec.exclude_bbox,
            allow_degenerate: true,
        },
        |idx| {
            let (fw, fh, rgba) = frames.get(idx)?;
            Some((*fw, *fh, rgba.clone()))
        },
    )
    .map_err(|unsolved| EngineError::msg(unsolved.to_string()))?;

    let mut regime: CameraTrackRegime = solved.regime.into();
    let mut keyframes: Vec<CameraKeyframe> = solved
        .shot
        .cameras
        .iter()
        .filter_map(|cam| {
            let &ts = timestamps_secs.get(cam.frame)?;
            Some(keyframe_from_solved(ts, cam))
        })
        .collect();
    if keyframes.is_empty() {
        return Err(EngineError::msg(
            "camera tracker produced no valid keyframes",
        ));
    }
    let fov_deg = solved.shot.fov;
    let mut tracked_points = solved.tracked_points;
    let mut inlier_points = solved.inlier_points;
    let mut mean_reproj_px = solved.shot.error;
    let mut points_count = solved.shot.points.len();
    let mut solved_shot = Some(solved.shot);

    if regime == CameraTrackRegime::Static
        && let Some(fallback) =
            fallback_dense_2d_zoom_pan(frames, timestamps_secs, fov_deg, spec.exclude_bbox)
    {
        regime = CameraTrackRegime::PureRotation;
        keyframes = fallback.keyframes;
        tracked_points = fallback.tracked_points;
        inlier_points = fallback.inlier_points;
        mean_reproj_px = fallback.mean_reproj_px;
        points_count = 0;
        solved_shot = None;
    }

    Ok(SolvedShotUnit {
        regime,
        fov_deg,
        keyframes,
        tracked_points,
        inlier_points,
        mean_reproj_px,
        gric_homography: solved.gric_homography,
        gric_essential: solved.gric_essential,
        solved_shot,
        points_count,
        shot_group: 0,
        aligned_to_shot: None,
        alignment_inliers: 0,
    })
}

/// Choose the representative solved frame index inside `shot` maximizing the number of active
/// triangulated 3D points (breaking ties toward the middle of `shot.cameras`).
fn pick_representative_frame_idx(shot: &SolvedShot, frame_count: usize) -> Option<usize> {
    if shot.cameras.is_empty() || frame_count == 0 {
        return None;
    }
    let mid = shot.cameras.len() / 2;
    shot.cameras
        .iter()
        .enumerate()
        .filter(|(_, cam)| cam.frame < frame_count)
        .max_by(|(ia, ca), (ib, cb)| {
            let vis = |f: usize| {
                shot.points
                    .iter()
                    .filter(|p| p.frame <= f && f <= p.last_frame)
                    .count()
            };
            vis(ca.frame)
                .cmp(&vis(cb.frame))
                .then_with(|| ib.abs_diff(mid).cmp(&ia.abs_diff(mid)))
        })
        .map(|(_, cam)| cam.frame)
}

/// Cross-shot $\mathrm{Sim}(3)$ visual relocalization across independently solved shots:
/// maintains up to [`MAX_RELOCALIZE_GROUPS`] distinct location group representatives (the first
/// shot of each group) and aligns returning shots into their group's unified 3D world gauge via
/// [`camera::align_shots_by_frames`] and [`camera::apply_sim3_to_shot`].
fn relocalize_shots_sim3(
    units: &mut [SolvedShotUnit],
    shot_frames: &[&[Frame]],
    shot_times: &[&[f64]],
) {
    if units.len() < 2 {
        return;
    }

    struct ShotGroupRep<'a> {
        group_id: usize,
        rep_shot_idx: usize,
        shot: SolvedShot,
        rep_frame: &'a Frame,
        rep_frame_idx: usize,
    }

    let mut groups: Vec<ShotGroupRep<'_>> = Vec::with_capacity(MAX_RELOCALIZE_GROUPS);
    let mut next_group_id = 0usize;

    for j in 0..units.len() {
        if j == 0 {
            units[0].shot_group = 0;
            units[0].aligned_to_shot = None;
            units[0].alignment_inliers = 0;
            next_group_id = 1;
            if let Some(ref shot) = units[0].solved_shot
                && !shot.points.is_empty()
                && let Some(rep_idx) = pick_representative_frame_idx(shot, shot_frames[0].len())
            {
                groups.push(ShotGroupRep {
                    group_id: 0,
                    rep_shot_idx: 0,
                    shot: shot.clone(),
                    rep_frame: &shot_frames[0][rep_idx],
                    rep_frame_idx: rep_idx,
                });
            }
            continue;
        }

        let mut matched: Option<(usize, usize, ShotAlignment)> = None;
        let query_rep_idx = units[j]
            .solved_shot
            .as_ref()
            .filter(|s| !s.points.is_empty())
            .and_then(|s| pick_representative_frame_idx(s, shot_frames[j].len()));

        if let (Some(q_shot), Some(qf_idx)) = (units[j].solved_shot.as_ref(), query_rep_idx) {
            let q_frame = &shot_frames[j][qf_idx];
            for rep in &groups {
                if let Some(align) = camera::align_shots_by_frames(
                    rep.rep_frame,
                    &rep.shot,
                    rep.rep_frame_idx,
                    q_frame,
                    q_shot,
                    qf_idx,
                ) {
                    let better = matched.as_ref().is_none_or(|(_, _, best)| {
                        align.inliers > best.inliers
                            || (align.inliers == best.inliers && align.rmse < best.rmse)
                    });
                    if better {
                        matched = Some((rep.group_id, rep.rep_shot_idx, align));
                    }
                }
            }

            if let Some((group_id, rep_shot_idx, align)) = matched {
                let aspect = (q_shot.width / q_shot.height.max(1e-9)).max(1e-6);
                let aligned = camera::apply_sim3_to_shot(q_shot, &align.sim3, aspect);
                let new_kfs: Vec<CameraKeyframe> = aligned
                    .cameras
                    .iter()
                    .filter_map(|cam| {
                        let &ts = shot_times[j].get(cam.frame)?;
                        Some(keyframe_from_solved(ts, cam))
                    })
                    .collect();
                if !new_kfs.is_empty() {
                    units[j].keyframes = new_kfs;
                    units[j].points_count = aligned.points.len();
                    units[j].solved_shot = Some(aligned);
                    units[j].shot_group = group_id;
                    units[j].aligned_to_shot = Some(rep_shot_idx);
                    units[j].alignment_inliers = align.inliers;
                    continue;
                }
            }

            let gid = next_group_id;
            next_group_id += 1;
            units[j].shot_group = gid;
            units[j].aligned_to_shot = None;
            units[j].alignment_inliers = 0;
            if groups.len() < MAX_RELOCALIZE_GROUPS {
                groups.push(ShotGroupRep {
                    group_id: gid,
                    rep_shot_idx: j,
                    shot: q_shot.clone(),
                    rep_frame: q_frame,
                    rep_frame_idx: qf_idx,
                });
            }
        } else {
            let gid = next_group_id;
            next_group_id += 1;
            units[j].shot_group = gid;
            units[j].aligned_to_shot = None;
            units[j].alignment_inliers = 0;
        }
    }
}

/// Assemble the aggregate [`CameraTrackResult`] from one or more solved shots.
fn assemble_result(
    shots: Vec<CameraShotResult>,
    cut_times_secs: Vec<f64>,
    cuts_detected: usize,
    fps: f64,
    spec: &CameraTrackSpec,
    add_track: bool,
    started: Instant,
) -> CameraTrackResult {
    let script = if shots.len() == 1 {
        let s = &shots[0];
        build_camera_script(
            &s.keyframes,
            fps,
            s.start_secs,
            (s.end_secs - s.start_secs).max(1.0 / fps.max(1.0)),
            &spec.track_id,
            &s.clip_id,
            add_track,
        )
    } else {
        build_multishot_camera_script(&shots, fps, &spec.track_id, add_track)
    };

    // Primary shot summary: for single-shot this is identical to `shots[0]`; for multi-shot,
    // use the longest shot's regime/fov/GRIC and aggregate keyframes/points/weighted error.
    let primary = shots
        .iter()
        .max_by(|a, b| {
            (a.end_secs - a.start_secs)
                .total_cmp(&(b.end_secs - b.start_secs))
                .then_with(|| a.keyframes.len().cmp(&b.keyframes.len()))
        })
        .expect("assemble_result called with non-empty shots");

    let (keyframes, tracked_points, inlier_points, mean_reproj_px) = if shots.len() == 1 {
        (
            primary.keyframes.clone(),
            primary.tracked_points,
            primary.inlier_points,
            primary.mean_reproj_px,
        )
    } else {
        let all_kfs: Vec<CameraKeyframe> = shots
            .iter()
            .flat_map(|s| s.keyframes.iter().copied())
            .collect();
        let tp: usize = shots.iter().map(|s| s.tracked_points).sum();
        let ip: usize = shots.iter().map(|s| s.inlier_points).sum();
        let mut err_num = 0.0;
        let mut err_den = 0.0;
        for s in &shots {
            if s.tracked_points > 0 {
                let w = s.keyframes.len().max(1) as f64;
                err_num += s.mean_reproj_px * w;
                err_den += w;
            }
        }
        let mean_err = if err_den > 0.0 {
            err_num / err_den
        } else {
            primary.mean_reproj_px
        };
        (all_kfs, tp, ip, mean_err)
    };

    CameraTrackResult {
        regime: primary.regime,
        fov_deg: primary.fov_deg,
        keyframes,
        tracked_points,
        inlier_points,
        mean_reproj_px,
        gric_homography: primary.gric_homography,
        gric_essential: primary.gric_essential,
        cuts_detected,
        cut_times_secs,
        shots,
        elapsed_ms: started.elapsed().as_millis() as u64,
        script,
    }
}

/// Track camera motion directly from a sequence of decoded RGBA8 frames `(width, height, rgba)`
/// sampled at timestamps `timestamps_secs` (100% zero ML, delegating to [`gauge_track::camera::solve_with`]).
///
/// When `spec.split_cuts` is `true` (default), hard cuts and flash-cut transitions automatically
/// partition `frames` into independent per-shot camera solves emitted sequentially on `spec.track_id`.
pub fn track_camera_frames(
    frames: &[(usize, usize, Vec<u8>)],
    timestamps_secs: &[f64],
    fps: f64,
    spec: &CameraTrackSpec,
    add_track: bool,
) -> Result<CameraTrackResult> {
    let started = Instant::now();
    let n = frames.len();
    if n < 3 || timestamps_secs.len() != n {
        return Err(EngineError::msg(
            "camera tracking requires at least 3 frames with matching timestamps",
        ));
    }
    let (w, h, _) = frames[0];
    if w < 32 || h < 32 {
        return Err(EngineError::msg(
            "camera tracking requires at least 32x32 frames",
        ));
    }
    for (fw, fh, buf) in frames {
        if *fw != w || *fh != h || buf.len() != w * h * 4 {
            return Err(EngineError::msg(
                "camera tracking frames must share identical RGBA8 dimensions",
            ));
        }
    }

    let segmentation = segment_frames(frames);
    let cuts_detected = segmentation.cut_indices.len();
    let cut_times_secs: Vec<f64> = segmentation
        .cut_indices
        .iter()
        .filter_map(|&idx| timestamps_secs.get(idx).copied())
        .collect();

    let chosen_segments: Vec<ShotSegment> = if spec.split_cuts {
        let mut usable: Vec<ShotSegment> = segmentation
            .segments
            .into_iter()
            .filter(|s| !s.frames.is_empty())
            .collect();
        if usable.is_empty() {
            usable.push(ShotSegment {
                start: 0,
                end: n,
                frames: (0..n).collect(),
            });
        }
        usable
    } else {
        let best = segmentation
            .segments
            .into_iter()
            .max_by_key(|s| s.frames.len())
            .filter(|s| s.frames.len() >= 3)
            .unwrap_or(ShotSegment {
                start: 0,
                end: n,
                frames: (0..n).collect(),
            });
        vec![best]
    };

    let reserved: HashSet<String> = spec.reserved_ids.iter().cloned().collect();
    let clip_ids = allocate_shot_clip_ids(&spec.clip_id, chosen_segments.len(), &reserved);
    let multi = chosen_segments.len() > 1;
    let frame_dt = 1.0 / fps.max(1.0);

    // Extract per-segment decoded frames + timestamps and solve all coherent segments in parallel.
    let seg_inputs: Vec<(Vec<Frame>, Vec<f64>)> = chosen_segments
        .iter()
        .map(|seg| {
            let sub_frames: Vec<Frame> =
                seg.frames.iter().map(|&idx| frames[idx].clone()).collect();
            let sub_times: Vec<f64> = seg.frames.iter().map(|&idx| timestamps_secs[idx]).collect();
            (sub_frames, sub_times)
        })
        .collect();

    let solved_units: Vec<Result<SolvedShotUnit>> = seg_inputs
        .par_iter()
        .map(|(sub_frames, sub_times)| solve_coherent_shot(sub_frames, sub_times, spec))
        .collect();

    let any_ok = solved_units.iter().any(Result::is_ok);
    if !any_ok {
        return Err(solved_units
            .into_iter()
            .find_map(Result::err)
            .unwrap_or_else(|| EngineError::msg("camera tracking failed for all shots")));
    }

    let mut units: Vec<SolvedShotUnit> = Vec::with_capacity(chosen_segments.len());
    for ((_, sub_times), unit_res) in seg_inputs.iter().zip(solved_units) {
        let unit = match unit_res {
            Ok(u) => u,
            Err(_) if multi => static_fallback_shot(sub_times, spec.fov),
            Err(err) => return Err(err),
        };
        units.push(unit);
    }

    // Cross-shot Sim(3) visual relocalization into unified per-location world gauges.
    if units.len() >= 2 {
        let frame_slices: Vec<&[Frame]> = seg_inputs.iter().map(|(f, _)| f.as_slice()).collect();
        let time_slices: Vec<&[f64]> = seg_inputs.iter().map(|(_, t)| t.as_slice()).collect();
        relocalize_shots_sim3(&mut units, &frame_slices, &time_slices);
    }

    let mut shots = Vec::with_capacity(chosen_segments.len());
    let shot_starts: Vec<f64> = chosen_segments
        .iter()
        .enumerate()
        .map(|(idx, seg)| {
            if idx == 0 && multi {
                timestamps_secs[0]
            } else {
                timestamps_secs[seg.frames[0]]
            }
        })
        .collect();

    for (idx, ((_, sub_times), unit)) in seg_inputs.iter().zip(units).enumerate() {
        let start_secs = shot_starts[idx];
        let end_secs = if let Some(&next_start) = shot_starts.get(idx + 1) {
            next_start.max(start_secs + frame_dt)
        } else {
            let last_ts = *sub_times.last().unwrap_or(&start_secs);
            if multi {
                (timestamps_secs[n - 1] + frame_dt).max(start_secs + frame_dt)
            } else {
                (last_ts - start_secs).max(frame_dt) + start_secs
            }
        };
        shots.push(CameraShotResult {
            index: idx,
            clip_id: clip_ids[idx].clone(),
            start_secs,
            end_secs,
            regime: unit.regime,
            fov_deg: unit.fov_deg,
            keyframes: unit.keyframes,
            tracked_points: unit.tracked_points,
            inlier_points: unit.inlier_points,
            mean_reproj_px: unit.mean_reproj_px,
            gric_homography: unit.gric_homography,
            gric_essential: unit.gric_essential,
            points_count: unit.points_count,
            shot_group: unit.shot_group,
            aligned_to_shot: unit.aligned_to_shot,
            alignment_inliers: unit.alignment_inliers,
        });
    }

    Ok(assemble_result(
        shots,
        cut_times_secs,
        cuts_detected,
        fps,
        spec,
        add_track,
        started,
    ))
}

fn is_control_or_overlay_clip(clip: &Clip) -> bool {
    match &clip.content {
        Content::Caption { .. } => true,
        Content::Generator { fx, .. } => matches!(
            fx.as_str(),
            "camera" | "light" | "null" | "title" | gauge_model::SIGNAL
        ),
        Content::Media { .. } | Content::Sequence { .. } => false,
    }
}

fn pick_base_visual_track(seq: &Sequence) -> Option<&Track> {
    let video_tracks: Vec<&Track> = seq
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::Video && t.enabled)
        .collect();
    // Prefer the lowest track holding actual footage / nested sequences.
    if let Some(track) = video_tracks.iter().find(|t| {
        t.clips.iter().any(|c| {
            c.enabled && matches!(c.content, Content::Media { .. } | Content::Sequence { .. })
        })
    }) {
        return Some(*track);
    }
    // Otherwise fall back to the lowest video track with any non-control visual clips.
    video_tracks.into_iter().find(|t| {
        t.clips
            .iter()
            .any(|c| c.enabled && !is_control_or_overlay_clip(c))
    })
}

/// Collect exact editorial clip cuts + cached [`MediaIndex::cuts`] strictly inside `(from_f, to_f)`,
/// plus unverified candidate boundaries from higher video tracks (e.g. opaque B-roll overlays).
fn collect_editorial_and_cached_cuts(
    project: &Project,
    seq: &Sequence,
    from_f: i64,
    to_f: i64,
    fps: f64,
    project_dir: Option<&Path>,
) -> (BTreeSet<i64>, BTreeSet<i64>) {
    let mut confirmed = BTreeSet::new();
    let mut overlay_candidates = BTreeSet::new();
    let cache = project_dir.map(DerivativeCache::new);

    let time_to_frame = |t: Time| -> i64 { (t.seconds() * fps).round() as i64 };
    let base_track = pick_base_visual_track(seq);
    let base_id = base_track.map(|t| t.id.as_str());

    let resolve_media_path = |raw: &str| -> PathBuf {
        let p = Path::new(raw);
        if p.is_relative()
            && let Some(dir) = project_dir
        {
            dir.join(p)
        } else {
            p.to_path_buf()
        }
    };

    let push_clip_cuts = |clip: &Clip, dest: &mut BTreeSet<i64>| {
        if let Some(ref cache) = cache
            && let Content::Media { media, .. } = &clip.content
            && let Some(m) = project.media(media.as_str())
            && let Some(index) = cached_media_index(&resolve_media_path(&m.path), cache)
        {
            for cut_src_s in index.cuts {
                if let Some(src_t) = Time::from_seconds(cut_src_s)
                    && let Some(seq_t) = clip.played_at(src_t)
                    && seq_t > clip.start
                    && seq_t < clip.end()
                {
                    let cf = time_to_frame(seq_t);
                    if cf > from_f && cf < to_f {
                        dest.insert(cf);
                    }
                }
            }
        }
    };

    if let Some(track) = base_track {
        let mut clips: Vec<&Clip> = track.clips.iter().filter(|c| c.enabled).collect();
        clips.sort_by_key(|c| c.start);
        for (i, clip) in clips.iter().enumerate() {
            let (start_f, end_f) = (time_to_frame(clip.start), time_to_frame(clip.end()));
            if start_f > from_f
                && start_f < to_f
                && !i
                    .checked_sub(1)
                    .is_some_and(|pi| clips[pi].plays_on_into(clip))
            {
                confirmed.insert(start_f);
            }
            if end_f > from_f
                && end_f < to_f
                && !clips
                    .get(i + 1)
                    .is_some_and(|next| clip.plays_on_into(next))
            {
                confirmed.insert(end_f);
            }
            push_clip_cuts(clip, &mut confirmed);
        }
    }

    // Higher enabled video tracks carrying media/sequences may introduce opaque B-roll cuts.
    for track in seq
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::Video && t.enabled && Some(t.id.as_str()) != base_id)
    {
        for clip in track.clips.iter().filter(|c| {
            c.enabled && matches!(c.content, Content::Media { .. } | Content::Sequence { .. })
        }) {
            for f in [time_to_frame(clip.start), time_to_frame(clip.end())] {
                if f > from_f && f < to_f {
                    overlay_candidates.insert(f);
                }
            }
            push_clip_cuts(clip, &mut overlay_candidates);
        }
    }
    overlay_candidates.retain(|f| !confirmed.contains(f));

    if let Some(world) = &seq.world {
        let mut push_f = |flicks: i64| {
            let f = time_to_frame(Time::from_flicks(flicks));
            if f > from_f && f < to_f {
                confirmed.insert(f);
            }
        };
        if let Some(out) = world.output.as_deref() {
            for cut in out.cuts.iter().filter(|c| c.duration_flicks > 0) {
                push_f(cut.out_start_flicks);
                push_f(cut.out_end_flicks());
            }
        }
        if let Some(phys) = world.physics.as_deref() {
            use gauge_model::world::MediaSourceKind as MK;
            for ms in phys
                .media_sources
                .iter()
                .filter(|m| m.enabled && matches!(m.kind, MK::BackdropPlate | MK::VideoScreen))
            {
                push_f(ms.start_flicks);
                if let Some(df) = ms.duration_flicks {
                    push_f(ms.start_flicks.saturating_add(df));
                }
                if let Some(ref cache) = cache
                    && let Some(m) = project
                        .media(&ms.media_path)
                        .or_else(|| project.media.iter().find(|m| m.path == ms.media_path))
                    && let Some(index) = cached_media_index(&resolve_media_path(&m.path), cache)
                {
                    let rs = if ms.rate_scale > 0.0 {
                        ms.rate_scale
                    } else {
                        1.0
                    };
                    for src_s in index.cuts {
                        if let Some(src_t) = Time::from_seconds(src_s) {
                            let rel = src_t.flicks() - ms.source_in_flicks;
                            let sf = ms
                                .start_flicks
                                .saturating_add((rel as f64 / rs).round() as i64);
                            if rel > 0
                                && ms
                                    .duration_flicks
                                    .is_none_or(|d| sf < ms.start_flicks.saturating_add(d))
                            {
                                push_f(sf);
                            }
                        }
                    }
                }
            }
        }
    }

    (confirmed, overlay_candidates)
}

fn draw_frame_at(
    comp: &Compositor,
    frame_idx: i64,
    fps: f64,
    max_at: f64,
    scale: f64,
) -> (usize, usize, Vec<u8>) {
    let ts = (frame_idx as f64 / fps).min(max_at).max(0.0);
    let at = Time::from_seconds(ts).unwrap_or(Time::ZERO);
    let fr = comp.frame(at, scale);
    (fr.width as usize, fr.height as usize, fr.rgba)
}

/// Binary-search a visual cut bracket `(orig_lo, orig_hi)` down to exact single-frame precision,
/// rejecting false alarms from coarse-stride fast camera pans whose 1-frame steps track cleanly.
#[expect(
    clippy::too_many_arguments,
    reason = "localized helper pairing compositor, bracket endpoints, and cached boundary frames"
)]
fn bisect_visual_cut(
    comp: &Compositor,
    orig_lo: i64,
    orig_hi: i64,
    orig_frame_lo: &(usize, usize, Vec<u8>),
    orig_frame_hi: &(usize, usize, Vec<u8>),
    fps: f64,
    max_at: f64,
    scan_scale: f64,
) -> Option<i64> {
    if orig_hi <= orig_lo {
        return None;
    }
    if orig_hi - orig_lo == 1 {
        return compare_frames(orig_frame_lo, orig_frame_hi)
            .is_cut
            .then_some(orig_hi);
    }

    let mut lo = orig_lo;
    let mut hi = orig_hi;
    let mut frame_lo = orig_frame_lo.clone();
    let mut frame_hi = orig_frame_hi.clone();

    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        let frame_mid = draw_frame_at(comp, mid, fps, max_at, scan_scale);
        let left = compare_frames(&frame_lo, &frame_mid);
        let right = compare_frames(&frame_mid, &frame_hi);
        let left_score =
            left.luma_mad + left.hist_bhattacharyya + if left.is_cut { 2.0 } else { 0.0 };
        let right_score =
            right.luma_mad + right.hist_bhattacharyya + if right.is_cut { 2.0 } else { 0.0 };
        if left_score >= right_score {
            hi = mid;
            frame_hi = frame_mid;
        } else {
            lo = mid;
            frame_lo = frame_mid;
        }
    }

    let exact = compare_frames(&frame_lo, &frame_hi);
    if exact.is_cut {
        // Guard against a 1-frame intra-shot strobe flash landing on `lo` or `hi`: if stepping
        // across the suspected flash frame matches geometrically, it was a strobe, not a cut.
        if hi < orig_hi {
            let after_hi = draw_frame_at(comp, hi + 1, fps, max_at, scan_scale);
            if !compare_frames(&frame_lo, &after_hi).is_cut {
                return None;
            }
        }
        if lo > orig_lo {
            let before_lo = draw_frame_at(comp, lo - 1, fps, max_at, scan_scale);
            if !compare_frames(&before_lo, &frame_hi).is_cut {
                return None;
            }
        }
        return Some(hi);
    }
    // Check for genuine short cross-dissolve across the original bracket (distinct color palettes
    // and broken geometry across `orig_lo -> orig_hi`, unlike a fast pan over one scene).
    let span_metrics = compare_frames(orig_frame_lo, orig_frame_hi);
    if span_metrics.is_cut && span_metrics.hist_bhattacharyya > 0.42 && span_metrics.luma_mad > 0.20
    {
        return Some(hi);
    }
    None
}

/// Discover internal visual cuts inside a long editorial interval `[seg_from, seg_to)` via a fast
/// low-resolution scan followed by single-frame binary-search localization.
fn discover_visual_cuts_in_interval(
    comp: &Compositor,
    seg_from: i64,
    seg_to: i64,
    fps: f64,
    max_at: f64,
    scan_scale: f64,
) -> Vec<i64> {
    let seg_len = (seg_to - seg_from).max(0) as usize;
    if seg_len < 6 {
        return Vec::new();
    }
    let probe_count = seg_len.clamp(4, MAX_COARSE_SCAN_FRAMES);
    let mut probe_frames = Vec::with_capacity(probe_count);
    for i in 0..probe_count {
        let f = seg_from + ((seg_len - 1) as i64 * i as i64) / (probe_count - 1) as i64;
        if probe_frames.last().copied() != Some(f) {
            probe_frames.push(f);
        }
    }
    let tiny: Vec<(usize, usize, Vec<u8>)> = probe_frames
        .iter()
        .map(|&f| draw_frame_at(comp, f, fps, max_at, scan_scale))
        .collect();
    let seg = segment_frames(&tiny);
    if seg.cut_indices.is_empty() {
        return Vec::new();
    }

    let mut confirmed: Vec<i64> = Vec::new();
    for pair in seg.segments.windows(2) {
        let Some(&prev_idx) = pair[0].frames.last() else {
            continue;
        };
        let Some(&next_idx) = pair[1].frames.first() else {
            continue;
        };
        let f_lo = probe_frames[prev_idx];
        let f_hi = probe_frames[next_idx];
        // When flagged flash frames sit directly between adjacent probe shots (1–2f flash cut),
        // align the next shot cleanly at `f_hi` (first non-flash frame of the incoming shot).
        let cut_opt = if next_idx > prev_idx + 1 && f_hi - f_lo <= 3 {
            Some(f_hi)
        } else {
            bisect_visual_cut(
                comp,
                f_lo,
                f_hi,
                &tiny[prev_idx],
                &tiny[next_idx],
                fps,
                max_at,
                scan_scale,
            )
        };
        if let Some(cut_f) = cut_opt
            && cut_f >= seg_from + 3
            && cut_f <= seg_to - 3
        {
            if confirmed.last().is_some_and(|&prev_c| cut_f - prev_c < 3) {
                // Absorb stray 1–2 frame visual micro-slivers into the neighboring cut.
                *confirmed.last_mut().unwrap() = cut_f;
            } else {
                confirmed.push(cut_f);
            }
        }
    }
    confirmed
}

/// Distribute working-resolution frame budgets across shot intervals `[from_f, to_f)`.
fn allocate_frame_budgets(intervals: &[(i64, i64)], per_shot_max: usize) -> Vec<usize> {
    let raw: Vec<usize> = intervals
        .iter()
        .map(|&(s, e)| ((e - s).max(1) as usize).min(per_shot_max))
        .collect();
    let total: usize = raw.iter().sum();
    let cap = (per_shot_max * 8).clamp(240, MAX_TOTAL_WORK_FRAMES);
    if total <= cap {
        return raw;
    }
    let scale = cap as f64 / total as f64;
    intervals
        .iter()
        .zip(raw)
        .map(|(&(s, e), want)| {
            let len = (e - s).max(1) as usize;
            let floor = len.min(4);
            ((want as f64 * scale).round() as usize).clamp(floor, want)
        })
        .collect()
}

/// Build strictly increasing integer frame indices covering `[seg_from, seg_to)` with up to `count`
/// samples, hitting both `seg_from` and `seg_to - 1`.
fn sample_frame_indices(seg_from: i64, seg_to: i64, count: usize) -> Vec<i64> {
    let len = (seg_to - seg_from).max(1);
    if len == 1 || count <= 1 {
        return vec![seg_from];
    }
    let n = count.min(len as usize);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let f = seg_from + ((len - 1) * i as i64) / (n - 1) as i64;
        if out.last().copied() != Some(f) {
            out.push(f);
        }
    }
    out
}

/// Track camera motion across a Gauge sequence (rendering the sequence's background picture at
/// working resolution and emitting a ready-to-apply `gen=camera@1` edit script).
///
/// Automatically splits multi-shot sequences along editorial clip boundaries, cached
/// [`MediaIndex::cuts`](gauge_media::media::index::MediaIndex::cuts), and geometrically verified visual
/// cuts when `spec.split_cuts` is `true`, allocating fresh frame budgets per shot and solving each
/// shot independently in parallel.
pub fn track_sequence_camera(
    project: &Project,
    sequence: Option<&str>,
    spec: &CameraTrackSpec,
) -> Result<CameraTrackResult> {
    let started = Instant::now();
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let seq_id = seq.id.as_str();
    let fps = seq.rate.fps().max(1.0);
    let seq_dur = seq.duration().seconds().max(0.0);
    let from_s = spec
        .from
        .map(|t| t.seconds())
        .unwrap_or(0.0)
        .clamp(0.0, seq_dur);
    let to_s = spec
        .to
        .map(|t| t.seconds())
        .unwrap_or(seq_dur)
        .clamp(from_s, seq_dur);
    let span = to_s - from_s;
    if span <= 1e-4 {
        return Err(EngineError::msg(
            "camera tracking requires a non-empty time span",
        ));
    }

    let per_shot_max = spec.max_frames.clamp(3, 240);
    let work_w = spec.work_width.clamp(160, 640);
    let work_scale = (f64::from(work_w) / f64::from(seq.width.max(1))).min(1.0);
    let scan_scale = (CUT_SCAN_WIDTH / f64::from(seq.width.max(1))).min(work_scale);

    let catalog = spec.catalog.clone().unwrap_or_else(Catalog::builtin_arc);
    let comp = Compositor::new(
        project,
        &catalog,
        &ComposeOptions {
            sequence: Some(seq_id.to_owned()),
            pass: Pass::Picture,
            captions: false,
            ..ComposeOptions::default()
        },
    )?;

    let max_at = (seq_dur - 1.0 / fps).max(0.0);
    let seq_total_frames = (seq_dur * fps).round().max(1.0) as i64;
    let from_f = (from_s * fps)
        .round()
        .clamp(0.0, (seq_total_frames - 1) as f64) as i64;
    let to_f = (to_s * fps)
        .round()
        .clamp((from_f + 1) as f64, seq_total_frames as f64) as i64;

    // 1. Cut-first boundary discovery: editorial boundaries + cached MediaIndex cuts + low-res visual
    //    scan with binary-search localization on long intervals.
    let mut cut_frames = BTreeSet::new();
    if spec.split_cuts {
        let (editorial_cuts, overlay_candidates) = collect_editorial_and_cached_cuts(
            project,
            seq,
            from_f,
            to_f,
            fps,
            spec.project_dir.as_deref(),
        );
        cut_frames.extend(editorial_cuts);

        // Verify higher-track media clip boundaries visually (2 tiny frames each) so opaque B-roll
        // splits cleanly while transparent titles / PiP overlays never cause false cuts.
        for cand_f in overlay_candidates {
            if cand_f <= from_f || cand_f >= to_f {
                continue;
            }
            let before = draw_frame_at(&comp, cand_f - 1, fps, max_at, scan_scale);
            let after = draw_frame_at(&comp, cand_f, fps, max_at, scan_scale);
            if compare_frames(&before, &after).is_cut {
                cut_frames.insert(cand_f);
            }
        }

        // For any editorial interval longer than `per_shot_max`, discover internal visual cuts
        // before working-resolution sampling so short internal shots get dedicated frame budgets.
        let mut initial_bounds = Vec::with_capacity(cut_frames.len() + 2);
        initial_bounds.push(from_f);
        initial_bounds.extend(cut_frames.iter().copied());
        initial_bounds.push(to_f);

        let mut extra_cuts = Vec::new();
        for pair in initial_bounds.windows(2) {
            let (s, e) = (pair[0], pair[1]);
            if (e - s) as usize > per_shot_max {
                extra_cuts.extend(discover_visual_cuts_in_interval(
                    &comp, s, e, fps, max_at, scan_scale,
                ));
            }
        }
        cut_frames.extend(extra_cuts);
    }

    let mut bounds = Vec::with_capacity(cut_frames.len() + 2);
    bounds.push(from_f);
    bounds.extend(cut_frames.iter().copied());
    bounds.push(to_f);
    let intervals: Vec<(i64, i64)> = bounds
        .windows(2)
        .filter(|w| w[1] > w[0])
        .map(|w| (w[0], w[1]))
        .collect();

    // 2. Allocate per-shot working-res frame budgets and decode chronologically in one pass.
    let budgets = allocate_frame_budgets(&intervals, per_shot_max);

    struct DecodedShot {
        clip_start_f: i64,
        clip_end_f: i64,
        frames: Vec<(usize, usize, Vec<u8>)>,
        timestamps: Vec<f64>,
    }

    let mut decoded_shots: Vec<DecodedShot> = Vec::with_capacity(intervals.len());
    for (&(seg_from, seg_to), &budget) in intervals.iter().zip(&budgets) {
        let sample_f = sample_frame_indices(seg_from, seg_to, budget);
        let mut frames = Vec::with_capacity(sample_f.len());
        let mut timestamps = Vec::with_capacity(sample_f.len());
        for &fi in &sample_f {
            let ts = (fi as f64 / fps).min(max_at).max(0.0);
            let at = Time::from_seconds(ts).unwrap_or(Time::ZERO);
            let fr = comp.frame(at, work_scale);
            frames.push((fr.width as usize, fr.height as usize, fr.rgba));
            timestamps.push(ts);
        }

        // Refine within this interval: strip transient flashes and catch any internal visual cuts
        // on stride-1 short intervals that skipped coarse discovery. When `sample_f` has stride > 1
        // (coarse working-res sampling over a longer shot), never blindly split on stride-N frame
        // jumps (which can break KLT on fast continuous pans) without 1-frame bisection verification.
        let stride_one = sample_f.len() == (seg_to - seg_from) as usize;
        let refined = segment_frames(&frames);
        if spec.split_cuts && refined.segments.len() > 1 {
            if stride_one {
                // Keep coherent sub-shots; absorb < 3-frame visual micro-slivers if larger shots exist.
                let has_normal = refined.segments.iter().any(|s| s.frames.len() >= 3);
                let kept_subs: Vec<&ShotSegment> = refined
                    .segments
                    .iter()
                    .filter(|s| !s.frames.is_empty() && (!has_normal || s.frames.len() >= 3))
                    .collect();
                for (sub_idx, sub) in kept_subs.iter().enumerate() {
                    let sub_start_f = if sub_idx == 0 {
                        seg_from
                    } else {
                        sample_f[sub.frames[0]]
                    };
                    let sub_end_f = if let Some(next_sub) = kept_subs.get(sub_idx + 1) {
                        sample_f[next_sub.frames[0]].max(sub_start_f + 1)
                    } else {
                        seg_to
                    };
                    if sub_idx > 0 {
                        cut_frames.insert(sub_start_f);
                    }
                    let sub_frames = sub.frames.iter().map(|&i| frames[i].clone()).collect();
                    let sub_times = sub.frames.iter().map(|&i| timestamps[i]).collect();
                    decoded_shots.push(DecodedShot {
                        clip_start_f: sub_start_f,
                        clip_end_f: sub_end_f,
                        frames: sub_frames,
                        timestamps: sub_times,
                    });
                }
            } else {
                // Stride > 1 interval already passed coarse 1-frame-bisected cut discovery.
                // Only strip transient flashes from `frames` while keeping the coherent shot intact.
                let flash_set: HashSet<usize> = refined.flash_indices.iter().copied().collect();
                let non_flash: Vec<usize> = (0..frames.len())
                    .filter(|i| !flash_set.contains(i))
                    .collect();
                let (sub_frames, sub_times) = if non_flash.len() >= 3 {
                    (
                        non_flash.iter().map(|&i| frames[i].clone()).collect(),
                        non_flash.iter().map(|&i| timestamps[i]).collect(),
                    )
                } else {
                    (frames, timestamps)
                };
                decoded_shots.push(DecodedShot {
                    clip_start_f: seg_from,
                    clip_end_f: seg_to,
                    frames: sub_frames,
                    timestamps: sub_times,
                });
            }
        } else {
            if !spec.split_cuts || stride_one {
                for &ci in &refined.cut_indices {
                    if let Some(&cf) = sample_f.get(ci) {
                        cut_frames.insert(cf);
                    }
                }
            }
            if let Some(best) = refined
                .segments
                .into_iter()
                .max_by_key(|s| s.frames.len())
                .filter(|s| s.frames.len() >= 3)
            {
                let sub_frames = best.frames.iter().map(|&i| frames[i].clone()).collect();
                let sub_times = best.frames.iter().map(|&i| timestamps[i]).collect();
                decoded_shots.push(DecodedShot {
                    clip_start_f: seg_from,
                    clip_end_f: seg_to,
                    frames: sub_frames,
                    timestamps: sub_times,
                });
            } else {
                decoded_shots.push(DecodedShot {
                    clip_start_f: seg_from,
                    clip_end_f: seg_to,
                    frames,
                    timestamps,
                });
            }
        }
    }

    if decoded_shots.is_empty() {
        return Err(EngineError::msg(
            "camera tracking requires at least 3 frames",
        ));
    }

    // 3. Solve all shots independently in parallel.
    let solved_units: Vec<Result<SolvedShotUnit>> = decoded_shots
        .par_iter()
        .map(|shot| solve_coherent_shot(&shot.frames, &shot.timestamps, spec))
        .collect();

    let multi = decoded_shots.len() > 1;
    let any_ok = solved_units.iter().any(Result::is_ok);
    if !any_ok {
        return Err(solved_units
            .into_iter()
            .find_map(Result::err)
            .unwrap_or_else(|| EngineError::msg("camera tracking failed for all shots")));
    }

    let mut units: Vec<SolvedShotUnit> = Vec::with_capacity(decoded_shots.len());
    for (dec, unit_res) in decoded_shots.iter().zip(solved_units) {
        let unit = match unit_res {
            Ok(u) => u,
            Err(_) if multi => static_fallback_shot(&dec.timestamps, spec.fov),
            Err(err) => return Err(err),
        };
        units.push(unit);
    }

    // 4. Cross-shot Sim(3) visual relocalization into unified per-location world gauges.
    if units.len() >= 2 {
        let frame_slices: Vec<&[Frame]> =
            decoded_shots.iter().map(|d| d.frames.as_slice()).collect();
        let time_slices: Vec<&[f64]> = decoded_shots
            .iter()
            .map(|d| d.timestamps.as_slice())
            .collect();
        relocalize_shots_sim3(&mut units, &frame_slices, &time_slices);
    }

    let mut reserved: HashSet<String> = spec.reserved_ids.iter().cloned().collect();
    reserved.extend(project.ids().map(|id| id.as_str().to_owned()));
    reserved.extend(project.retired.iter().map(|id| id.as_str().to_owned()));
    let clip_ids = allocate_shot_clip_ids(&spec.clip_id, decoded_shots.len(), &reserved);

    let mut shots = Vec::with_capacity(decoded_shots.len());
    for (idx, (dec, unit)) in decoded_shots.into_iter().zip(units).enumerate() {
        shots.push(CameraShotResult {
            index: idx,
            clip_id: clip_ids[idx].clone(),
            start_secs: dec.clip_start_f as f64 / fps,
            end_secs: dec.clip_end_f as f64 / fps,
            regime: unit.regime,
            fov_deg: unit.fov_deg,
            keyframes: unit.keyframes,
            tracked_points: unit.tracked_points,
            inlier_points: unit.inlier_points,
            mean_reproj_px: unit.mean_reproj_px,
            gric_homography: unit.gric_homography,
            gric_essential: unit.gric_essential,
            points_count: unit.points_count,
            shot_group: unit.shot_group,
            aligned_to_shot: unit.aligned_to_shot,
            alignment_inliers: unit.alignment_inliers,
        });
    }

    let cut_times_secs: Vec<f64> = cut_frames.iter().map(|&cf| cf as f64 / fps).collect();
    let cuts_detected = cut_times_secs.len();
    let add_track = !seq.tracks.iter().any(|t| t.id.as_str() == spec.track_id);
    let mut res = assemble_result(
        shots,
        cut_times_secs,
        cuts_detected,
        fps,
        spec,
        add_track,
        started,
    );
    if project
        .sequences
        .first()
        .is_some_and(|first| first.id.as_str() != seq_id)
    {
        res.script = format!("use {seq_id}\n{}", res.script);
    }
    Ok(res)
}

/// Standalone camera tracker for a single video file on disk: probes `video_path` via
/// [`gauge_media::media::probe::info`], constructs an in-memory 1-clip [`Project`], and runs the full
/// multi-shot GRIC + cross-shot $\mathrm{Sim}(3)$ relocalization tracker
/// ([`track_sequence_camera`]).
pub fn track_video_file_cameras(
    video_path: &Path,
    split_cuts: bool,
    max_frames: Option<usize>,
    fov_deg: Option<f64>,
) -> Result<CameraTrackResult> {
    let project = single_video_project(video_path)?;
    let mut spec = CameraTrackSpec {
        fov: fov_deg,
        split_cuts,
        ..CameraTrackSpec::default()
    };
    if let Some(mf) = max_frames {
        spec.max_frames = mf;
    }
    track_sequence_camera(&project, Some("s1"), &spec)
}

/// A project that is one video file and nothing else: sequence `s1`, the file's size and rate,
/// with the whole of it as its one clip. What reads a video on its own, with no project around
/// it, draws its frames from this.
pub(crate) fn single_video_project(video_path: &Path) -> Result<Project> {
    if !video_path.is_file() {
        return Err(EngineError::msg(format!(
            "video file not found: {}",
            video_path.display()
        )));
    }
    let abs_path = std::path::absolute(video_path).unwrap_or_else(|_| video_path.to_path_buf());
    let path_str = abs_path.to_string_lossy().into_owned();
    let probed = gauge_media::media::probe::info(&path_str)?;

    let width = probed
        .width
        .filter(|&w| w > 0)
        .ok_or_else(|| EngineError::msg(format!("video stream has no width: {path_str}")))?;
    let height = probed
        .height
        .filter(|&h| h > 0)
        .ok_or_else(|| EngineError::msg(format!("video stream has no height: {path_str}")))?;
    let fps = probed
        .fps
        .filter(|&f| f.is_finite() && f > 0.0)
        .unwrap_or(24.0);
    let rate = Rate::from_fps(fps).unwrap_or_else(|_| {
        let rounded = fps.round().clamp(1.0, 240.0) as u32;
        Rate::new(rounded, 1).unwrap_or(Rate::FPS_24)
    });
    let dur_secs = probed
        .duration
        .filter(|&d| d.is_finite() && d > 0.0)
        .ok_or_else(|| EngineError::msg(format!("video file has no duration: {path_str}")))?;
    let duration = Time::from_seconds(dur_secs).unwrap_or_else(|| rate.time_of(1));

    let media_id = Id::new("m1").expect("valid media id");
    let seq_id = Id::new("s1").expect("valid sequence id");

    let media = Media {
        id: media_id.clone(),
        path: path_str,
        rate,
        drop_frame: false,
        start: Time::ZERO,
        duration,
        video: Some(probed.video_info(width, height)),
        audio: None,
        reel: None,
        recipe: None,
        steps: Vec::new(),
        sync: None,
    };

    let dur_flicks = duration.flicks().max(rate.frame_duration().flicks());
    let mut phys = gauge_model::world::PhysicsSystem::default();
    phys.sensors.push(gauge_model::world::SensorDecl {
        id: "cam".to_owned(),
        kind: gauge_model::world::SensorKind::Camera,
        pose: gauge_geom::lie::Se3::IDENTITY,
        mount_domain: None,
        width: Some(width),
        height: Some(height),
        fov_y_deg: Some(GAUGE_RESTING_FOV_DEG),
        toric: None,
    });
    phys.media_sources
        .push(gauge_model::world::MediaSourceDecl {
            id: "c1".to_owned(),
            kind: gauge_model::world::MediaSourceKind::BackdropPlate,
            media_path: media_id.to_string(),
            duration_flicks: Some(dur_flicks),
            ..Default::default()
        });
    let output = gauge_model::world::OutputGraph {
        cuts: vec![gauge_model::world::ObserverCut {
            id: "c0".to_owned(),
            observer_id: "cam".to_owned(),
            out_start_flicks: 0,
            duration_flicks: dur_flicks,
            world_start_flicks: 0,
            ..Default::default()
        }],
        ..Default::default()
    };

    let sequence = Sequence {
        id: seq_id,
        name: "track".to_owned(),
        rate,
        drop_frame: false,
        width,
        height,
        sample_rate: 48_000,
        color: ColorSpace::Rec709,
        start: Time::ZERO,
        metres: None,
        tracks: Vec::new(),
        markers: Vec::new(),
        world: Some(gauge_model::World {
            frame: gauge_model::world::SpatialFrame::MetricYUp,
            fps: Some(rate.fps()),
            seconds: Some(duration.seconds()),
            physics: Some(Box::new(phys)),
            output: Some(Box::new(output)),
            ..Default::default()
        }),
        warp: None,
    };

    Ok(Project {
        name: "track_video".to_owned(),
        media: vec![media],
        sequences: vec![sequence],
        retired: BTreeSet::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_geom::lie::Se3;
    use gauge_geom::place::Lens;
    use gauge_track::camera::scene::{self, Shot};

    fn render_textured_zoom_frames(w: usize, h: usize, n: usize) -> Vec<Frame> {
        let cx = 0.5 * w as f64;
        let cy = 0.5 * h as f64;
        (0..n)
            .map(|k| {
                // Smooth optical zoom-in (~3% per step) + slight rightward shift.
                let scale = 1.0 + 0.032 * k as f64;
                let shift_x = 1.2 * k as f64;
                let mut rgba = vec![0u8; w * h * 4];
                for y in 0..h {
                    for x in 0..w {
                        let u = (x as f64 - cx - shift_x) / scale + cx;
                        let v = (y as f64 - cy) / scale + cy;
                        // Rich multi-frequency procedural texture for reliable dense optical flow.
                        let s1 = (u * 0.19).sin() * (v * 0.17).cos();
                        let s2 = ((u + v) * 0.11).sin();
                        let s3 = ((u - 0.7 * v) * 0.23).cos();
                        let lum = (128.0 + 55.0 * s1 + 35.0 * s2 + 25.0 * s3).clamp(8.0, 247.0);
                        let r = (lum * 0.95).clamp(0.0, 255.0) as u8;
                        let g = (lum * 1.02).clamp(0.0, 255.0) as u8;
                        let b = (lum * 0.88 + 14.0).clamp(0.0, 255.0) as u8;
                        let o = (y * w + x) * 4;
                        rgba[o] = r;
                        rgba[o + 1] = g;
                        rgba[o + 2] = b;
                        rgba[o + 3] = 255;
                    }
                }
                (w, h, rgba)
            })
            .collect()
    }

    /// A picture with no period, of blobs from `cell` pixels across up to eight times that,
    /// `shift` pixels to the right of where it is at none.
    fn render_panned_frame(w: usize, h: usize, cell: f64, shift: (f64, f64)) -> Frame {
        fn corner(x: i64, y: i64, octave: u64) -> f64 {
            let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                ^ octave;
            h ^= h >> 29;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 32;
            (h & 0xFF_FFFF) as f64 / 16_777_215.0
        }
        let noise = |x: f64, y: f64, cell: f64, octave: u64| {
            let (gx, gy) = (x / cell, y / cell);
            let (x0, y0) = (gx.floor(), gy.floor());
            let (fx, fy) = (gx - x0, gy - y0);
            let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
            let (i, j) = (x0 as i64, y0 as i64);
            let top = corner(i, j, octave) * (1.0 - sx) + corner(i + 1, j, octave) * sx;
            let bot = corner(i, j + 1, octave) * (1.0 - sx) + corner(i + 1, j + 1, octave) * sx;
            top * (1.0 - sy) + bot * sy
        };
        let mut rgba = vec![255u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let (u, v) = (x as f64 - shift.0, y as f64 - shift.1);
                let lum = 0.5 * noise(u, v, cell * 8.0, 1)
                    + 0.3 * noise(u, v, cell * 2.0, 2)
                    + 0.2 * noise(u, v, cell, 3);
                let level = (lum * 255.0).clamp(0.0, 255.0) as u8;
                let o = (y * w + x) * 4;
                rgba[o..o + 3].fill(level);
            }
        }
        (w, h, rgba)
    }

    /// A pan that moves the picture 4% or 9% of its width between one sampled frame and the
    /// next is read off the dense flow as that many pixels, pair by pair, whatever the size of
    /// what is in the picture: none is left at no motion, and none is a fraction of it.
    #[test]
    #[ignore = "slow: dense 2D optical-flow zoom/pan solve"]
    fn fallback_dense_2d_zoom_pan_follows_a_pan_of_a_tenth_of_the_frame_between_frames() {
        let (w, h, n) = (320usize, 180usize, 5usize);
        let times: Vec<f64> = (0..n).map(|i| i as f64 / 24.0).collect();
        let fov = GAUGE_RESTING_FOV_DEG;
        // The flow is taken at half this size, 160x90: its pixels, and its focal length.
        let f_px = 0.5 * 90.0 / (0.5 * fov.to_radians()).tan();
        for cell in [2.0f64, 6.0, 12.0] {
            for share in [0.04f64, 0.09] {
                let step = (share * w as f64, 0.5 * share * w as f64);
                let frames: Vec<Frame> = (0..n)
                    .map(|k| {
                        render_panned_frame(w, h, cell, (step.0 * k as f64, step.1 * k as f64))
                    })
                    .collect();
                let fb = fallback_dense_2d_zoom_pan(&frames, &times, fov, None)
                    .unwrap_or_else(|| panic!("cell {cell}, pan {share}: no motion was found"));
                for pair in fb.keyframes.windows(2) {
                    let tx = -(pair[1].pan - pair[0].pan).to_radians().tan() * f_px;
                    let ty = (pair[1].tilt - pair[0].tilt).to_radians().tan() * f_px;
                    assert!(
                        (tx - 0.5 * step.0).hypot(ty - 0.5 * step.1) < 0.3,
                        "cell {cell}, pan {share}: a pair moved ({tx:.2}, {ty:.2}) px, not ({:.2}, {:.2})",
                        0.5 * step.0,
                        0.5 * step.1
                    );
                }
                assert!(
                    fb.inlier_points * 2 > fb.tracked_points,
                    "cell {cell}, pan {share}: {} of {} samples agree",
                    fb.inlier_points,
                    fb.tracked_points
                );
            }
        }
    }

    #[test]
    fn fallback_dense_2d_zoom_pan_sets_exact_z_origin_for_non_40_fov_and_updates_metrics() {
        let frames = render_textured_zoom_frames(192, 108, 8);
        let times: Vec<f64> = (0..8).map(|i| i as f64 / 24.0).collect();
        let rest_dist = 0.5 / (GAUGE_RESTING_FOV_DEG.to_radians() * 0.5).tan();

        for base_fov in [60.0f64, 25.0f64] {
            let f_norm = 0.5 / (base_fov.to_radians() * 0.5).tan();
            let expected_z = rest_dist - f_norm;
            assert!(
                expected_z.abs() > 0.4,
                "test FOV {base_fov} must produce non-zero z_origin={expected_z}"
            );

            let fb = fallback_dense_2d_zoom_pan(&frames, &times, base_fov, None)
                .expect("dense 2D zoom/pan fallback must trigger on zooming textured frames");
            assert_eq!(fb.keyframes.len(), frames.len());
            for (i, kf) in fb.keyframes.iter().enumerate() {
                assert!(
                    (kf.z - expected_z).abs() < 1e-12,
                    "fov={base_fov} keyframe {i} z={} must equal rest_dist - f_norm = {expected_z}",
                    kf.z
                );
            }
            assert!(
                fb.keyframes.last().unwrap().fov < base_fov - 2.0,
                "zoom-in frames must shrink fov from {base_fov}: got {}",
                fb.keyframes.last().unwrap().fov
            );
            assert!(
                fb.tracked_points >= 24
                    && fb.inlier_points > 0
                    && fb.inlier_points <= fb.tracked_points,
                "fallback must populate clean tracked/inlier metrics: tracked={}, inliers={}",
                fb.tracked_points,
                fb.inlier_points
            );
            assert!(
                fb.mean_reproj_px.is_finite() && fb.mean_reproj_px < 4.0,
                "fallback mean_reproj_px must be clean and finite: {}",
                fb.mean_reproj_px
            );
        }
    }

    #[test]
    #[ignore = "slow: cross-shot Sim(3) camera relocalization solve"]
    fn cross_shot_sim3_relocalization_unifies_revisited_scene_and_separates_distinct_scene() {
        let (width, height) = (320usize, 180usize);
        let aspect = width as f64 / height as f64;
        let focal = 250.0;

        // Shot 0: Scene A (textured 3D room, frames 0..18)
        // Shot 1: Scene B (distinct textured wall, 12 frames)
        // Shot 2: Scene A revisited (overlapping room trajectory, frames 4..22)
        let room = scene::room();
        let all_room = scene::across_the_room(26, focal);
        let room_frames: Vec<Frame> = all_room
            .iter()
            .map(|s| (width, height, scene::picture(&room, s, width, height)))
            .collect();

        let wall = scene::wall();
        let wall_frames: Vec<Frame> = (0..12)
            .map(|i| {
                let t = i as f64 / 11.0;
                let s = Shot::looking([35.0 + 3.0 * t, -0.5, 0.0], [36.5, 0.0, 10.0], 0.0, 220.0);
                (width, height, scene::picture(&wall, &s, width, height))
            })
            .collect();

        let mut combined: Vec<Frame> = Vec::new();
        combined.extend(room_frames[0..18].iter().cloned());
        combined.extend(wall_frames.iter().cloned());
        combined.extend(room_frames[4..22].iter().cloned());
        let times: Vec<f64> = (0..combined.len()).map(|i| i as f64 / 24.0).collect();

        let spec = CameraTrackSpec {
            split_cuts: true,
            ..CameraTrackSpec::default()
        };
        let result = track_camera_frames(&combined, &times, 24.0, &spec, true)
            .expect("multi-shot track_camera_frames succeeds");

        assert_eq!(
            result.shots.len(),
            3,
            "expected 3 shots (Room A -> Wall B -> Room A'), got {}",
            result.shots.len()
        );
        let s0 = &result.shots[0];
        let s1 = &result.shots[1];
        let s2 = &result.shots[2];

        assert_eq!(s0.shot_group, 0);
        assert_eq!(s0.aligned_to_shot, None);
        assert!(
            s0.points_count > 0,
            "Shot 0 must retain triangulated 3D point count"
        );

        // Distinct Scene B (wall) must NOT falsely merge into Group 0.
        assert_eq!(s1.shot_group, 1, "Wall shot must get its own shot_group");
        assert_eq!(s1.aligned_to_shot, None);
        assert_eq!(s1.alignment_inliers, 0);

        // Returning Scene A' (Shot 2) must visually relocalize into Group 0 (Shot 0).
        assert_eq!(
            s2.shot_group, 0,
            "Revisited room Shot 2 must relocalize into Shot 0's group (got group {}, inliers {})",
            s2.shot_group, s2.alignment_inliers
        );
        assert_eq!(s2.aligned_to_shot, Some(0));
        assert!(
            s2.alignment_inliers >= 5,
            "Expected >= 5 verified Sim(3) inliers, got {}",
            s2.alignment_inliers
        );

        // Verify unified world gauge quantitatively on overlapping frames: Shot 0 index `4 + k`
        // and Shot 2 index `k` correspond to the exact same room camera viewpoints!
        let to_se3 = |kf: &CameraKeyframe| {
            Se3::from_lens(
                &Lens {
                    at: [kf.x, kf.y, kf.z],
                    tilt: kf.tilt,
                    pan: kf.pan,
                    roll: kf.roll,
                    fov: kf.fov,
                },
                (aspect, 1.0),
            )
        };
        let overlap = s0.keyframes.len().saturating_sub(4).min(s2.keyframes.len());
        assert!(
            overlap >= 6,
            "expected >= 6 overlapping room frames, got {overlap}"
        );
        let mut max_ang_deg = 0.0f64;
        let mut max_pos_fh = 0.0f64;
        for k in 0..overlap {
            let p0 = to_se3(&s0.keyframes[4 + k]);
            let p2 = to_se3(&s2.keyframes[k]);
            let w = (p0.rot.inverse() * p2.rot).log();
            let ang_deg = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
                .sqrt()
                .to_degrees();
            let dx = p0.trans[0] - p2.trans[0];
            let dy = p0.trans[1] - p2.trans[1];
            let dz = p0.trans[2] - p2.trans[2];
            let pos = (dx * dx + dy * dy + dz * dz).sqrt();
            max_ang_deg = max_ang_deg.max(ang_deg);
            max_pos_fh = max_pos_fh.max(pos);
        }
        assert!(
            max_ang_deg < 3.0 && max_pos_fh < 0.15,
            "Sim(3)-aligned Shot 2 must agree with Shot 0 in unified world gauge: max_ang={max_ang_deg:.3} deg, max_pos={max_pos_fh:.4} fh"
        );

        // Backward compatibility: legacy JSON omitting new `#[serde(default)]` fields deserializes cleanly.
        let legacy_json = r#"{
            "index": 0,
            "clip_id": "cam1",
            "start_secs": 0.0,
            "end_secs": 1.0,
            "regime": "static",
            "fov_deg": 40.0,
            "keyframes": [],
            "tracked_points": 0,
            "inlier_points": 0,
            "mean_reproj_px": 0.0,
            "gric_homography": 0.0,
            "gric_essential": 0.0
        }"#;
        let parsed: CameraShotResult = serde_json::from_str(legacy_json)
            .expect("legacy CameraShotResult JSON must deserialize");
        assert_eq!(parsed.points_count, 0);
        assert_eq!(parsed.shot_group, 0);
        assert_eq!(parsed.aligned_to_shot, None);
        assert_eq!(parsed.alignment_inliers, 0);
    }

    #[test]
    #[ignore = "slow e2e: FFmpeg MP4 encode/decode + camera track solve"]
    fn track_video_file_cameras_probes_and_tracks_standalone_mp4() {
        use std::io::Write;
        use std::process::Stdio;

        let dir = tempfile::tempdir().expect("tempdir");
        let mp4 = dir.path().join("room_shot.mp4");
        let (width, height, n) = (320usize, 180usize, 14usize);
        let room = scene::room();
        let shots = scene::across_the_room(n, 250.0);

        let mut cmd = gauge_media::process::ffmpeg::hidden_command(
            gauge_media::process::ffmpeg::resolve_ffmpeg_bin(),
        );
        cmd.args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&mp4)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
        let mut child =
            gauge_sidecar::Sidecar::start_uncancellable(&mut cmd).expect("spawn ffmpeg sidecar");
        {
            let mut stdin = child.stdin.take().expect("ffmpeg stdin");
            for s in &shots {
                let rgba = scene::picture(&room, s, width, height);
                stdin.write_all(&rgba).expect("write raw frame");
            }
        }
        let status = child.wait().expect("ffmpeg wait");
        assert!(status.success(), "ffmpeg synthetic room mp4 encode failed");

        let res = track_video_file_cameras(&mp4, true, Some(14), None)
            .expect("track_video_file_cameras succeeds on real MP4");
        assert_eq!(res.shots.len(), 1);
        assert_eq!(res.shots[0].regime, CameraTrackRegime::ParallaxSe3);
        assert!(
            res.shots[0].points_count > 0 && res.keyframes.len() >= 6,
            "expected triangulated 3D points and keyframes: points={}, kfs={}",
            res.shots[0].points_count,
            res.keyframes.len()
        );
        assert!(res.script.contains("gen=camera@1"));
        assert!(
            track_video_file_cameras(&dir.path().join("missing.mp4"), true, None, None).is_err(),
            "missing video file must return an error"
        );
    }
}
