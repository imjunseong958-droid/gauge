//! 4D proxy-scene verification, Bilevel continuous pose/scale fitting, submodular multi-view
//! reference selection, and epistemic conditioning trust estimation.
//!
//! Together these close the "original video -> verified 4D proxy scene -> multi-reference render"
//! loop:
//! - [`silhouette_iou`]: compares rendered proxy clip silhouettes (`Pass::Ids`) against a source
//!   footage matte across frames (IoU, precision, recall, symmetric Chamfer edge distance, centroid
//!   drift).
//! - [`novel_coverage`]: measures how much of the frame remains covered by 3D set geometry under
//!   perturbed novel camera viewpoints (orbit ±45°, +90°, crane up).
//! - [`fit_proxy`]: Bilevel inner numerical solver that refines a coarse VLM-placed 3D clip's
//!   `(x, y, z, scale, rotate_y)` against target silhouette masks via Chamfer EDT + IoU in
//!   milliseconds instead of burning LLM turns.
//! - [`select_refs`]: greedy submodular maximization over world-space surface-normal visibility
//!   bins (anchored at Frame 0) to pick the $K$ source frames covering the maximum 3D surface area.
//! - [`epistemic_trust`]: computes a per-pixel conditioning precision weight map (`0..=255`) from
//!   proxy/source silhouette agreement for spatial precision-weighted diffusion conditioning.

use std::path::Path;
use std::time::Instant;

use gauge_compose::{ComposeOptions, Compositor, Frame, Pass};
use gauge_geom::gauge::GaugeConnection;
use gauge_media::error::{EngineError, Result};
use gauge_model::{
    Catalog, Clip, Content, Id, Interp, Keyframe, Param, Project, Rate, Sequence, Time, Track,
    TrackKind, Value,
};
use gauge_track::roto::matting::squared_distance_1d;

mod world;
pub(crate) use world::{
    active_world_camera_fov, collect_world_descendants, collect_world_shot_cuts, has_world_mesh,
    hide_world_entity, is_world_camera, load_world_mesh_spec, read_world_mesh_pose7,
    scene_camera_in_frame_heights, shift_world_param, world_entity_exists, world_param_movable,
    world_stance_height_scale,
};

/// Small-frame height used for fast silhouette & coverage analysis.
const ANALYSIS_HEIGHT: f64 = 180.0;
/// Smaller height for rapid Bilevel optimization inner evaluations.
const FIT_HEIGHT: f64 = 120.0;
/// Tolerance for matching an ID-pass pixel to a clip color.
const ID_NEAR: u8 = 6;
/// Maximum frames sampled across a sequence during proxy analysis.
pub const MOST_FRAMES: usize = 64;

/// A binary silhouette mask on a `(width, height)` grid (`true` = foreground).
#[derive(Clone, Debug)]
pub struct BinaryMask {
    pub width: usize,
    pub height: usize,
    pub fg: Vec<bool>,
}

impl BinaryMask {
    /// Threshold an 8-bit greyscale frame (`value >= threshold`).
    pub fn from_grey(width: usize, height: usize, grey: &[u8], threshold: u8) -> Self {
        Self {
            width,
            height,
            fg: grey.iter().map(|&v| v >= threshold).collect(),
        }
    }

    /// Extract foreground pixels matching any of `colors` from an RGBA IDs pass frame.
    /// When `colors` is empty, every non-black pixel counts as foreground.
    pub fn from_ids(frame: &Frame, colors: &[[u8; 3]]) -> Self {
        let fg = frame
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| {
                if colors.is_empty() {
                    px[0] > ID_NEAR || px[1] > ID_NEAR || px[2] > ID_NEAR
                } else {
                    colors.iter().any(|c| {
                        c[0].abs_diff(px[0]) <= ID_NEAR
                            && c[1].abs_diff(px[1]) <= ID_NEAR
                            && c[2].abs_diff(px[2]) <= ID_NEAR
                    })
                }
            })
            .collect();
        Self {
            width: frame.width as usize,
            height: frame.height as usize,
            fg,
        }
    }

    /// Fraction of pixels in foreground.
    pub fn coverage(&self) -> f64 {
        let total = (self.width * self.height).max(1);
        self.fg.iter().filter(|&&b| b).count() as f64 / total as f64
    }

    /// Foreground centroid normalized by frame height (`(cx / h, cy / h)`), or `None` if empty.
    pub fn centroid(&self) -> Option<[f64; 2]> {
        let (mut sx, mut sy, mut n) = (0.0, 0.0, 0usize);
        for y in 0..self.height {
            let row = y * self.width;
            for x in 0..self.width {
                if self.fg[row + x] {
                    sx += x as f64 + 0.5;
                    sy += y as f64 + 0.5;
                    n += 1;
                }
            }
        }
        let h = self.height.max(1) as f64;
        (n > 0).then(|| [sx / (n as f64 * h), sy / (n as f64 * h)])
    }

    /// 4-connected boundary edge pixels of the foreground mask.
    pub fn boundary(&self) -> Vec<bool> {
        let (w, h) = (self.width, self.height);
        let mut edges = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if !self.fg[idx] {
                    continue;
                }
                let on_border = x == 0
                    || y == 0
                    || x + 1 == w
                    || y + 1 == h
                    || !self.fg[idx - 1]
                    || !self.fg[idx + 1]
                    || !self.fg[idx - w]
                    || !self.fg[idx + w];
                edges[idx] = on_border;
            }
        }
        edges
    }
}

/// Exact 2D Euclidean Distance Transform of a binary feature grid (`true` = distance 0) in $O(W H)$
/// (Felzenszwalb-Huttenlocher: the lower envelope of parabolas down every column, then along
/// every row).
pub fn euclidean_dt(width: usize, height: usize, features: &[bool]) -> Vec<f64> {
    let inf = 1e18;
    let mut tmp = vec![inf; width * height];
    let max_dim = width.max(height).max(1);
    let mut col_in = vec![0.0; height];
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0; max_dim + 1];

    // Pass 1: columns.
    for x in 0..width {
        let mut any = false;
        for y in 0..height {
            if features[y * width + x] {
                col_in[y] = 0.0;
                any = true;
            } else {
                col_in[y] = inf;
            }
        }
        if any {
            squared_distance_1d(&col_in, &mut v, &mut z, |y, squared| {
                tmp[y * width + x] = squared;
            });
        }
    }

    // Pass 2: rows.
    let mut dist = vec![inf; width * height];
    for y in 0..height {
        let row = &tmp[y * width..(y + 1) * width];
        if row.iter().any(|&val| val < inf * 0.5) {
            squared_distance_1d(row, &mut v, &mut z, |x, squared| {
                dist[y * width + x] = squared.max(0.0).sqrt();
            });
        }
    }
    dist
}

/// Metrics comparing one proxy silhouette mask against one target source mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaskScore {
    pub iou: f64,
    pub precision: f64,
    pub recall: f64,
    /// Normalized symmetric Chamfer boundary distance (in shares of frame diagonal, 0 = exact).
    pub chamfer: f64,
    /// Centroid Euclidean offset in frame heights (`0` = exact; `1.0` if one mask is empty).
    pub centroid_off: f64,
}

/// Score two same-sized binary masks using IoU, precision/recall, exact EDT symmetric Chamfer
/// boundary distance, and centroid offset.
pub fn score_masks(proxy: &BinaryMask, target: &BinaryMask) -> MaskScore {
    let (w, h) = (proxy.width, proxy.height);
    if w != target.width || h != target.height || w == 0 || h == 0 {
        return MaskScore {
            iou: 0.0,
            precision: 0.0,
            recall: 0.0,
            chamfer: 1.0,
            centroid_off: 1.0,
        };
    }
    let (mut inter, mut p_cnt, mut t_cnt) = (0usize, 0usize, 0usize);
    for (&p, &t) in proxy.fg.iter().zip(&target.fg) {
        if p {
            p_cnt += 1;
        }
        if t {
            t_cnt += 1;
        }
        if p && t {
            inter += 1;
        }
    }
    let union = p_cnt + t_cnt - inter;
    let iou = if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    };
    let precision = if p_cnt == 0 {
        if t_cnt == 0 {
            1.0
        } else {
            0.0
        }
    } else {
        inter as f64 / p_cnt as f64
    };
    let recall = if t_cnt == 0 {
        if p_cnt == 0 {
            1.0
        } else {
            0.0
        }
    } else {
        inter as f64 / t_cnt as f64
    };

    let centroid_off = match (proxy.centroid(), target.centroid()) {
        (Some(a), Some(b)) => (a[0] - b[0]).hypot(a[1] - b[1]),
        (None, None) => 0.0,
        _ => 1.0,
    };

    let diag = (w as f64).hypot(h as f64).max(1.0);
    let chamfer = if p_cnt == 0 && t_cnt == 0 {
        0.0
    } else if p_cnt == 0 || t_cnt == 0 {
        1.0
    } else {
        let pe = proxy.boundary();
        let te = target.boundary();
        let dt_t = euclidean_dt(w, h, &te);
        let dt_p = euclidean_dt(w, h, &pe);
        let dir = |edges: &[bool], dt: &[f64]| -> f64 {
            let (mut s, mut n) = (0.0, 0usize);
            for (&is_e, &d) in edges.iter().zip(dt) {
                if is_e {
                    s += d.min(diag);
                    n += 1;
                }
            }
            if n == 0 {
                0.0
            } else {
                s / (n as f64 * diag)
            }
        };
        0.5 * (dir(&pe, &dt_t) + dir(&te, &dt_p))
    };

    MaskScore {
        iou,
        precision,
        recall,
        chamfer,
        centroid_off,
    }
}

/// Multi-frame proxy-vs-source silhouette evaluation summary.
#[derive(Clone, Debug, PartialEq)]
pub struct SilhouetteReport {
    pub frames: usize,
    pub mean_iou: f64,
    pub min_iou: f64,
    pub worst_frame: usize,
    pub mean_precision: f64,
    pub mean_recall: f64,
    pub mean_chamfer: f64,
    pub mean_centroid_off: f64,
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0 + 0.0
}

fn clip_colors(compositor: &Compositor, clips: &[String]) -> Vec<[u8; 3]> {
    if clips.is_empty() {
        return Vec::new();
    }
    let ids = compositor.ids();
    clips
        .iter()
        .filter_map(|name| ids.iter().find(|(id, _)| id == name).map(|(_, c)| *c))
        .collect()
}

/// Evaluate rendered proxy silhouettes of `clips` (or all clips when empty) in `sequence` against
/// a source matte video file (`matte_path`, white foreground on black).
pub fn silhouette_iou(
    project: &Project,
    sequence: Option<&str>,
    clips: &[String],
    matte_path: &Path,
    rate: u32,
) -> Result<SilhouetteReport> {
    let target_seq = gauge_model::program::program_sequence(project, sequence)?;
    let compositor = Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            sequence: Some(target_seq.id.to_string()),
            pass: Pass::Ids,
            hard_edges: true,
            ..ComposeOptions::default()
        },
    )?;
    let colors = clip_colors(&compositor, clips);
    if !clips.is_empty() && colors.is_empty() {
        return Err(EngineError::msg(format!(
            "none of the named clips ({}) draw in sequence `{}`",
            clips.join(", "),
            target_seq.id
        )));
    }
    let scale = (ANALYSIS_HEIGHT / f64::from(target_seq.height.max(1))).min(1.0);
    let first = compositor.frame(Time::ZERO, scale);
    let size = (first.width, first.height);
    let ends = target_seq.duration();

    let mut target_masks: Vec<(Time, BinaryMask)> = Vec::new();
    gauge_media::media::index::small_grey_frames(
        matte_path,
        rate.max(1),
        size,
        |seconds, grey| {
            if target_masks.len() < MOST_FRAMES
                && let Some(at) = Time::from_seconds(seconds).filter(|at| *at < ends)
            {
                target_masks.push((
                    at,
                    BinaryMask::from_grey(size.0 as usize, size.1 as usize, grey, 128),
                ));
            }
        },
    )?;
    if target_masks.is_empty() {
        return Err(EngineError::msg(format!(
            "`{}` has no frames within sequence `{}`",
            matte_path.display(),
            target_seq.id
        )));
    }
    Ok(score_silhouette_masks(
        &compositor,
        &colors,
        scale,
        &target_masks,
    ))
}

/// Evaluate proxy silhouettes against pre-extracted `(time, BinaryMask)` target frames.
pub fn score_silhouette_masks(
    compositor: &Compositor,
    colors: &[[u8; 3]],
    scale: f64,
    targets: &[(Time, BinaryMask)],
) -> SilhouetteReport {
    let mut sum_iou = 0.0;
    let mut sum_prec = 0.0;
    let mut sum_rec = 0.0;
    let mut sum_chamfer = 0.0;
    let mut sum_cent = 0.0;
    let mut min_iou = f64::INFINITY;
    let mut worst_frame = 0usize;

    for (idx, (at, target)) in targets.iter().enumerate() {
        let ids = compositor.frame(*at, scale);
        let proxy = BinaryMask::from_ids(&ids, colors);
        let sc = score_masks(&proxy, target);
        sum_iou += sc.iou;
        sum_prec += sc.precision;
        sum_rec += sc.recall;
        sum_chamfer += sc.chamfer;
        sum_cent += sc.centroid_off;
        if sc.iou < min_iou {
            min_iou = sc.iou;
            worst_frame = idx;
        }
    }
    let n = targets.len().max(1) as f64;
    SilhouetteReport {
        frames: targets.len(),
        mean_iou: round4(sum_iou / n),
        min_iou: round4(if min_iou.is_finite() { min_iou } else { 0.0 }),
        worst_frame,
        mean_precision: round4(sum_prec / n),
        mean_recall: round4(sum_rec / n),
        mean_chamfer: round4(sum_chamfer / n),
        mean_centroid_off: round4(sum_cent / n),
    }
}

// ------------------------------------------------------------------ Novel-Viewpoint Set Coverage

/// Coverage measurement from one perturbed novel camera viewpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewCoverage {
    pub name: String,
    pub covered: f64,
    pub empty: f64,
}

/// Summary of how well an authored 3D set covers the frame from nearby novel viewpoints.
#[derive(Clone, Debug, PartialEq)]
pub struct CoverageReport {
    pub at_frame: i64,
    pub focus_depth: f64,
    pub views: Vec<ViewCoverage>,
    pub min_covered: f64,
    pub worst_view: String,
}

fn static_num(clip: &Clip, key: &str, at: Time, default: f64) -> f64 {
    if let Some(p) = clip.props.get(key)
        && let Some(v) = p.value_at(at).as_number()
    {
        return v;
    }
    if let Content::Generator { params, .. } = &clip.content
        && let Some(p) = params.get(key)
        && let Some(v) = p.value_at(at).as_number()
    {
        return v;
    }
    default
}

fn static_bool(clip: &Clip, key: &str, at: Time) -> bool {
    if let Some(p) = clip.props.get(key)
        && let Value::Bool(b) = p.value_at(at)
    {
        return b;
    }
    if let Content::Generator { params, .. } = &clip.content
        && let Some(p) = params.get(key)
        && let Value::Bool(b) = p.value_at(at)
    {
        return b;
    }
    false
}

/// Find the topmost enabled `gen=camera@1` clip whose `[c.start, c.end())` contains `at`, falling
/// back cleanly to the nearest enabled camera clip only when `at` lands at exact sequence end.
pub(crate) fn active_camera_clip(seq: &Sequence, at: Time) -> Option<&Clip> {
    let is_camera =
        |c: &Clip| matches!(&c.content, Content::Generator { fx, .. } if fx == "camera");

    // Tracks are ordered bottom-to-top in `seq.tracks`, so reverse iteration selects the topmost
    // enabled camera clip covering `at`, matching `gauge-compose`'s scene builder.
    for track in seq.tracks.iter().rev().filter(|t| t.enabled) {
        for clip in track
            .clips
            .iter()
            .rev()
            .filter(|c| c.enabled && is_camera(c))
        {
            if at >= clip.start && at < clip.end() {
                return Some(clip);
            }
        }
    }

    let seq_end = seq.duration();
    if seq_end > Time::ZERO && at == seq_end {
        let mut best: Option<(i64, &Clip)> = None;
        for track in seq.tracks.iter().rev().filter(|t| t.enabled) {
            for clip in track
                .clips
                .iter()
                .rev()
                .filter(|c| c.enabled && is_camera(c))
            {
                let dist = if at < clip.start {
                    clip.start.flicks() - at.flicks()
                } else if at >= clip.end() {
                    at.flicks() - clip.end().flicks()
                } else {
                    0
                };
                if best.is_none_or(|(best_d, _)| dist < best_d) {
                    best = Some((dist, clip));
                }
            }
        }
        return best.map(|(_, c)| c);
    }

    None
}

/// Evaluate a `gen=camera@1` clip into isotropic frame-height $SE(3)$ world pose + vertical FOV,
/// honoring `geodesic=true` shortest-arc $SE(3)$ geodesics and `cubic=true` cumulative cubic
/// Hermite splines ([`gauge_geom::lie::Se3::eval_cubic_spline`]) identically to `gauge-compose`.
fn eval_camera_clip_se3(clip: &Clip, at: Time, aspect: f64) -> (gauge_geom::lie::Se3, f64) {
    let ct = clip.time_at(at);
    let lens_at = |t_clip: Time| -> gauge_geom::place::Lens {
        gauge_geom::place::Lens {
            at: [
                static_num(clip, "x", t_clip, 0.0),
                static_num(clip, "y", t_clip, 0.0),
                static_num(clip, "z", t_clip, 0.0),
            ],
            tilt: static_num(clip, "tilt", t_clip, 0.0),
            pan: static_num(clip, "pan", t_clip, 0.0),
            roll: static_num(clip, "roll", t_clip, 0.0),
            fov: static_num(clip, "fov", t_clip, gauge_geom::place::Camera::RESTING_FOV)
                .clamp(1.0, 170.0),
        }
    };
    let cur_lens = lens_at(ct);
    let fov = cur_lens.fov;

    if static_bool(clip, "geodesic", ct) {
        let mut key_times: Vec<Time> = Vec::new();
        let mut collect_keys = |p: &Param| {
            if let Param::Animated(keys) = p {
                for k in keys {
                    key_times.push(k.at);
                }
            }
        };
        for name in ["x", "y", "z"] {
            if let Some(p) = clip.props.get(name) {
                collect_keys(p);
            }
        }
        if let Content::Generator { params, .. } = &clip.content {
            for name in ["x", "y", "z", "pan", "tilt", "roll"] {
                if let Some(p) = params.get(name) {
                    collect_keys(p);
                }
            }
        }
        key_times.sort_unstable();
        key_times.dedup();
        if key_times.len() >= 2 {
            let next_idx = key_times.partition_point(|&t| t <= ct);
            if let (Some(left_idx), Some(&t1)) = (next_idx.checked_sub(1), key_times.get(next_idx))
            {
                let t0 = key_times[left_idx];
                let span = (t1 - t0).flicks() as f64;
                if span > 0.0 {
                    let raw_t = ((ct - t0).flicks() as f64 / span).clamp(0.0, 1.0);
                    let mut interp = Interp::Linear;
                    'find_interp: {
                        if let Content::Generator { params, .. } = &clip.content {
                            for name in ["pan", "tilt", "roll"] {
                                if let Some(Param::Animated(keys)) = params.get(name)
                                    && let Some(k) = keys.iter().find(|k| k.at == t0)
                                {
                                    interp = k.interp;
                                    break 'find_interp;
                                }
                            }
                        }
                        for name in ["x", "y", "z"] {
                            if let Some(Param::Animated(keys)) = clip.props.get(name)
                                && let Some(k) = keys.iter().find(|k| k.at == t0)
                            {
                                interp = k.interp;
                                break 'find_interp;
                            }
                        }
                    }
                    let alpha = interp.curve(raw_t);
                    let cubic = static_bool(clip, "cubic", ct);
                    let pose = if cubic && key_times.len() >= 3 {
                        let keys: Vec<(f64, gauge_geom::lie::Se3)> = key_times
                            .iter()
                            .map(|&kt| {
                                (
                                    kt.seconds(),
                                    gauge_geom::lie::Se3::from_lens(&lens_at(kt), (aspect, 1.0)),
                                )
                            })
                            .collect();
                        let eval_t = if interp == Interp::Linear {
                            ct.seconds()
                        } else {
                            t0.seconds() + alpha * (t1 - t0).seconds()
                        };
                        gauge_geom::lie::Se3::eval_cubic_spline(&keys, eval_t)
                    } else {
                        let p0 = gauge_geom::lie::Se3::from_lens(&lens_at(t0), (aspect, 1.0));
                        let p1 = gauge_geom::lie::Se3::from_lens(&lens_at(t1), (aspect, 1.0));
                        p0.interpolate(&p1, alpha)
                    };
                    return (pose, fov);
                }
            }
        }
    }

    (
        gauge_geom::lie::Se3::from_lens(&cur_lens, (aspect, 1.0)),
        fov,
    )
}

fn eval_active_camera_se3(seq: &Sequence, at: Time, aspect: f64) -> (gauge_geom::lie::Se3, f64) {
    if let Some(cam) = active_camera_clip(seq, at) {
        return eval_camera_clip_se3(cam, at, aspect);
    }
    if let Some(world_cam) = world::eval_world_camera_se3(seq, at) {
        return world_cam;
    }
    let resting = gauge_geom::place::Lens {
        at: [0.0, 0.0, 0.0],
        tilt: 0.0,
        pan: 0.0,
        roll: 0.0,
        fov: gauge_geom::place::Camera::RESTING_FOV,
    };
    (
        gauge_geom::lie::Se3::from_lens(&resting, (aspect, 1.0)),
        gauge_geom::place::Camera::RESTING_FOV,
    )
}

/// Build a cloned project whose active camera at `at` is replaced by a perturbed novel camera
/// orbiting `(yaw_deg, rise_y)` around the focus point `focus_z` ahead of the original camera.
fn project_with_perturbed_camera(
    project: &Project,
    seq_id: &str,
    at: Time,
    focus_z: f64,
    yaw_deg: f64,
    rise_y: f64,
) -> Option<Project> {
    let mut cloned = project.clone();
    let seq = cloned.sequences.iter_mut().find(|s| s.id == seq_id)?;
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));

    // Read active camera pose at `at` (respecting time span, topmost enabled track, geodesic,
    // and cubic spline interpolation), or default resting camera at origin.
    let (base_pose, bfov) = eval_active_camera_se3(seq, at, aspect);
    let base_lens = base_pose.to_lens((aspect, 1.0), bfov);
    let broll = base_lens.roll;

    // In Gauge world coordinates (frame heights), a camera at `z = 0` ALWAYS rests at
    // `z_world = -z_rest` anchored to `RESTING_FOV = 40°` (~1.3737), independent of `bfov`.
    let z_rest = gauge_geom::place::Camera::resting_distance_norm();
    let [_, _, fwd] = base_pose.rot.to_basis();
    let eye_h = base_pose.trans;
    let radius = (focus_z - eye_h[2]).max(0.3);
    let target = [
        eye_h[0] + fwd[0] * radius,
        eye_h[1] + fwd[1] * radius,
        eye_h[2] + fwd[2] * radius,
    ];
    let rel = [
        eye_h[0] - target[0],
        eye_h[1] - target[1],
        eye_h[2] - target[2],
    ];
    let (s, c) = yaw_deg.to_radians().sin_cos();
    let new_eye_h = [
        target[0] + rel[0] * c + rel[2] * s,
        target[1] + rel[1] - rise_y,
        target[2] - rel[0] * s + rel[2] * c,
    ];
    let look = [
        target[0] - new_eye_h[0],
        target[1] - new_eye_h[1],
        target[2] - new_eye_h[2],
    ];
    let horiz = look[0].hypot(look[2]).max(1e-9);
    let new_pan = look[0].atan2(look[2]).to_degrees();
    let new_tilt = (-look[1]).atan2(horiz).to_degrees();

    let world_perturbed =
        world::perturb_world_camera(seq, new_eye_h, new_pan, new_tilt, broll, bfov);
    // Remove existing camera clips and drop non-3D flat sky backdrops (which otherwise trivially
    // cover 100% of every angle and mask missing 3D set geometry!).
    for track in &mut seq.tracks {
        track.clips.retain(|c| {
            let is_cam = matches!(&c.content, Content::Generator { fx, .. } if fx == "camera");
            !is_cam && c.in_depth()
        });
    }
    let has_legacy_3d = seq.tracks.iter().any(|t| !t.clips.is_empty());
    if !world_perturbed || has_legacy_3d {
        let dur = seq.duration().max(seq.rate.time_of(1));
        let mut cam = Clip::new(
            Id::new("__probe_cam").expect("valid id"),
            Content::Generator {
                fx: Id::new("camera").expect("valid id"),
                version: 1,
                params: Default::default(),
            },
            Time::ZERO,
            dur,
        );
        for (k, v) in [
            ("x", new_eye_h[0] / aspect),
            ("y", new_eye_h[1]),
            ("z", new_eye_h[2] + z_rest),
        ] {
            cam.props
                .insert(k.to_owned(), Param::Static(Value::Number(v)));
        }
        if let Content::Generator { params, .. } = &mut cam.content {
            for (k, v) in [
                ("pan", new_pan),
                ("tilt", new_tilt),
                ("roll", broll),
                ("fov", bfov),
            ] {
                params.insert(k.to_owned(), Param::Static(Value::Number(v)));
            }
        }
        let track_id = Id::new("__V_probe").expect("valid id");
        let mut track = Track::new(track_id, TrackKind::Video);
        track.clips.push(cam);
        seq.tracks.push(track);
    }
    Some(cloned)
}

/// Measure 3D set coverage from 5 viewpoints (original, orbit ±45°, orbit +90°, crane up) at
/// `at` (defaults to Frame 0). Flat out-of-depth backdrops are excluded so only real 3D geometry
/// counts as coverage.
pub fn novel_coverage(
    project: &Project,
    sequence: Option<&str>,
    at: Time,
    focus_depth: f64,
) -> Result<CoverageReport> {
    let target_seq = gauge_model::program::program_sequence(project, sequence)?;
    let seq_id = target_seq.id.as_str();
    let focus_z = focus_depth.clamp(0.3, 50.0);
    let scale = (144.0 / f64::from(target_seq.height.max(1))).min(1.0);
    let probes = [
        ("original", 0.0, 0.0),
        ("orbit_r45", 45.0, 0.0),
        ("orbit_l45", -45.0, 0.0),
        ("orbit_r90", 90.0, 0.0),
        ("crane_up", 0.0, 0.6),
    ];
    let mut views = Vec::with_capacity(probes.len());
    let mut min_covered = f64::INFINITY;
    let mut worst_view = String::new();
    for (name, yaw, rise) in probes {
        let Some(perturbed) =
            project_with_perturbed_camera(project, seq_id, at, focus_z, yaw, rise)
        else {
            continue;
        };
        let comp = Compositor::new(
            &perturbed,
            Catalog::builtin(),
            &ComposeOptions {
                sequence: Some(seq_id.to_owned()),
                pass: Pass::Ids,
                hard_edges: true,
                ..ComposeOptions::default()
            },
        )?;
        let frame = comp.frame(at, scale);
        let mask = BinaryMask::from_ids(&frame, &[]);
        let covered = mask.coverage();
        let empty = (1.0 - covered).max(0.0);
        if covered < min_covered {
            min_covered = covered;
            worst_view = name.to_owned();
        }
        views.push(ViewCoverage {
            name: name.to_owned(),
            covered: round4(covered),
            empty: round4(empty),
        });
    }
    Ok(CoverageReport {
        at_frame: target_seq.rate.frames_round(at),
        focus_depth: focus_z,
        views,
        min_covered: round4(if min_covered.is_finite() {
            min_covered
        } else {
            0.0
        }),
        worst_view,
    })
}

// ------------------------------------------------------------------ Bilevel Continuous Proxy Fit

/// Result of Bilevel continuous 3D pose & scale optimization (`fit_proxy`).
#[derive(Clone, Debug, PartialEq)]
pub struct FitProxyResult {
    pub clip: String,
    pub before: SilhouetteReport,
    pub after: SilhouetteReport,
    /// Fitted clip properties `(x, y, z, scale, rotate_y)`.
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub scale: f64,
    pub rotate_y: f64,
    /// Ready-to-run Gauge edit line applying the fitted pose.
    pub script: String,
    pub evaluations: usize,
    pub elapsed_ms: u64,
}

fn set_clip_pose(project: &mut Project, seq_id: &str, clip_id: &str, p: [f64; 5]) -> bool {
    let Some(seq) = project.sequences.iter_mut().find(|s| s.id == seq_id) else {
        return false;
    };
    for track in &mut seq.tracks {
        for clip in &mut track.clips {
            if clip.id.as_str() == clip_id {
                clip.props
                    .insert("x".to_owned(), Param::Static(Value::Number(p[0])));
                clip.props
                    .insert("y".to_owned(), Param::Static(Value::Number(p[1])));
                clip.props
                    .insert("z".to_owned(), Param::Static(Value::Number(p[2])));
                clip.props
                    .insert("scale".to_owned(), Param::Static(Value::Number(p[3])));
                clip.props
                    .insert("rotate_y".to_owned(), Param::Static(Value::Number(p[4])));
                return true;
            }
        }
    }
    world::set_world_mesh_pose5(seq, clip_id, p)
}

/// Bilevel inner numerical solver: refines a coarsely placed 3D proxy clip `(x, y, z, scale,
/// rotate_y)` against target silhouette masks `(time, BinaryMask)` by minimizing exact EDT
/// symmetric Chamfer boundary distance + `(1 - IoU)` + centroid offset via multi-scale adaptive
/// coordinate pattern search + conjugate steps.
pub fn fit_proxy_masks(
    project: &Project,
    sequence: Option<&str>,
    clip_id: &str,
    targets: &[(Time, BinaryMask)],
    fit_scale: f64,
    max_evals: usize,
) -> Result<FitProxyResult> {
    if targets.is_empty() {
        return Err(EngineError::msg(
            "fit_proxy requires at least one target mask",
        ));
    }
    let started = Instant::now();
    let target_seq = gauge_model::program::program_sequence(project, sequence)?;
    let seq_id = target_seq.id.as_str();
    let init = if let Some(clip) = target_seq
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .find(|c| c.id.as_str() == clip_id)
    {
        let t0 = clip.time_at(targets[0].0);
        [
            static_num(clip, "x", t0, 0.0),
            static_num(clip, "y", t0, 0.0),
            static_num(clip, "z", t0, 2.0),
            static_num(clip, "scale", t0, 1.0).max(0.05),
            static_num(clip, "rotate_y", t0, 0.0),
        ]
    } else if let Some(pose5) = world::read_world_mesh_pose5(target_seq, clip_id, targets[0].0) {
        pose5
    } else {
        return Err(EngineError::msg(format!(
            "clip `{clip_id}` not found in sequence `{seq_id}`"
        )));
    };

    // Precompute target boundary EDT once for every target frame (eliminates half the EDT cost!).
    struct TargetEdt {
        boundary: Vec<bool>,
        dt: Vec<f64>,
        centroid: Option<[f64; 2]>,
        fg_count: usize,
    }
    let target_edts: Vec<TargetEdt> = targets
        .iter()
        .map(|(_, mask)| {
            let fg_count = mask.fg.iter().filter(|&&b| b).count();
            let boundary = mask.boundary();
            let dt = if fg_count > 0 {
                euclidean_dt(mask.width, mask.height, &boundary)
            } else {
                Vec::new()
            };
            TargetEdt {
                boundary,
                dt,
                centroid: mask.centroid(),
                fg_count,
            }
        })
        .collect();

    let clip_vec = vec![clip_id.to_owned()];
    let evaluations = std::cell::Cell::new(0usize);

    let eval_loss = |cand: [f64; 5]| -> (f64, SilhouetteReport) {
        evaluations.set(evaluations.get() + 1);
        let mut proj = project.clone();
        set_clip_pose(&mut proj, seq_id, clip_id, cand);
        let Ok(comp) = Compositor::new(
            &proj,
            Catalog::builtin(),
            &ComposeOptions {
                sequence: Some(seq_id.to_owned()),
                pass: Pass::Ids,
                hard_edges: true,
                accel: gauge_compose::Accel::Never,
                ..ComposeOptions::default()
            },
        ) else {
            return (
                1e6,
                SilhouetteReport {
                    frames: targets.len(),
                    mean_iou: 0.0,
                    min_iou: 0.0,
                    worst_frame: 0,
                    mean_precision: 0.0,
                    mean_recall: 0.0,
                    mean_chamfer: 1.0,
                    mean_centroid_off: 1.0,
                },
            );
        };
        let colors = clip_colors(&comp, &clip_vec);
        let mut total_loss = 0.0;
        let (mut s_iou, mut s_p, mut s_r, mut s_ch, mut s_c) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut min_iou = f64::INFINITY;
        let mut worst = 0usize;
        for (idx, ((at, target), tedt)) in targets.iter().zip(&target_edts).enumerate() {
            let (t_edge, t_dt, t_cent, t_cnt) =
                (&tedt.boundary, &tedt.dt, &tedt.centroid, &tedt.fg_count);
            let ids = comp.frame(*at, fit_scale);
            let proxy = BinaryMask::from_ids(&ids, &colors);
            let (w, h) = (proxy.width, proxy.height);
            let diag = (w as f64).hypot(h as f64).max(1.0);

            let (mut inter, mut p_cnt) = (0usize, 0usize);
            for (&p, &t) in proxy.fg.iter().zip(&target.fg) {
                if p {
                    p_cnt += 1;
                    if t {
                        inter += 1;
                    }
                }
            }
            let union = p_cnt + *t_cnt - inter;
            let iou = if union == 0 {
                1.0
            } else {
                inter as f64 / union as f64
            };
            let prec = if p_cnt == 0 {
                if *t_cnt == 0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                inter as f64 / p_cnt as f64
            };
            let rec = if *t_cnt == 0 {
                if p_cnt == 0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                inter as f64 / *t_cnt as f64
            };
            let cent_off = match (proxy.centroid(), *t_cent) {
                (Some(a), Some(b)) => (a[0] - b[0]).hypot(a[1] - b[1]),
                (None, None) => 0.0,
                _ => 1.0,
            };
            let chamfer = if p_cnt == 0 && *t_cnt == 0 {
                0.0
            } else if p_cnt == 0 || *t_cnt == 0 {
                1.0
            } else {
                let p_edge = proxy.boundary();
                let p_dt = euclidean_dt(w, h, &p_edge);
                let dir = |edges: &[bool], dt: &[f64]| -> f64 {
                    let (mut s, mut n) = (0.0, 0usize);
                    for (&e, &d) in edges.iter().zip(dt) {
                        if e {
                            s += d.min(diag);
                            n += 1;
                        }
                    }
                    if n == 0 {
                        0.0
                    } else {
                        s / (n as f64 * diag)
                    }
                };
                0.5 * (dir(&p_edge, t_dt) + dir(t_edge, &p_dt))
            };
            let loss = (1.0 - iou) + 3.0 * chamfer + 0.6 * cent_off;
            total_loss += loss;
            s_iou += iou;
            s_p += prec;
            s_r += rec;
            s_ch += chamfer;
            s_c += cent_off;
            if iou < min_iou {
                min_iou = iou;
                worst = idx;
            }
        }
        let n = targets.len().max(1) as f64;
        (
            total_loss / n,
            SilhouetteReport {
                frames: targets.len(),
                mean_iou: round4(s_iou / n),
                min_iou: round4(if min_iou.is_finite() { min_iou } else { 0.0 }),
                worst_frame: worst,
                mean_precision: round4(s_p / n),
                mean_recall: round4(s_r / n),
                mean_chamfer: round4(s_ch / n),
                mean_centroid_off: round4(s_c / n),
            },
        )
    };

    let (mut best_loss, before) = eval_loss(init);
    let mut best_p = init;
    let mut best_report = before.clone();

    // Multi-scale adaptive Hooke-Jeeves / pattern search over (x, y, z, scale, rotate_y):
    // handles discrete rasterized objective smoothly with quadratic-like momentum steps.
    // Its depth is free, unlike the track fit's ([`DepthGauge`]): a clip that holds still is
    // drawn on whole pixels of the frame before it is put in depth, which growing it about the
    // eye does not keep, and farther away those pixels look smaller, so a farther pose can fit
    // closer.
    let mut steps = [0.22, 0.22, 0.50, 0.30, 18.0];
    let min_steps = [0.002, 0.002, 0.01, 0.005, 0.5];
    let clamp_param = |mut p: [f64; 5]| -> [f64; 5] {
        p[0] = p[0].clamp(-4.0, 4.0);
        p[1] = p[1].clamp(-4.0, 4.0);
        p[2] = p[2].clamp(0.15, 40.0);
        p[3] = p[3].clamp(0.05, 20.0);
        p[4] = p[4].clamp(-180.0, 180.0);
        p
    };

    let budget = max_evals.max(20);
    while evaluations.get() < budget {
        let prev_p = best_p;
        let mut improved = false;
        for axis in 0..5 {
            if evaluations.get() >= budget || steps[axis] < min_steps[axis] {
                continue;
            }
            for dir in [1.0f64, -1.0f64] {
                if evaluations.get() >= budget {
                    break;
                }
                let mut cand = best_p;
                if axis == 3 {
                    // Multiplicative step for scale so shrinking and growing are symmetric.
                    cand[3] *= (1.0 + dir * steps[3]).max(0.1);
                } else {
                    cand[axis] += dir * steps[axis];
                }
                cand = clamp_param(cand);
                let (loss, rep) = eval_loss(cand);
                if loss + 1e-6 < best_loss {
                    best_loss = loss;
                    best_p = cand;
                    best_report = rep;
                    improved = true;
                    break;
                }
            }
        }
        // Hooke-Jeeves momentum step along the net improvement direction.
        if improved && evaluations.get() < budget {
            let mut extrapolated = best_p;
            for axis in 0..5 {
                extrapolated[axis] += 0.8 * (best_p[axis] - prev_p[axis]);
            }
            extrapolated = clamp_param(extrapolated);
            let (loss, rep) = eval_loss(extrapolated);
            if loss + 1e-6 < best_loss {
                best_loss = loss;
                best_p = extrapolated;
                best_report = rep;
            }
        } else {
            let mut any_active = false;
            for axis in 0..5 {
                steps[axis] *= 0.5;
                if steps[axis] >= min_steps[axis] {
                    any_active = true;
                }
            }
            if !any_active || best_loss < 0.015 {
                break;
            }
        }
    }

    let r4 = |v: f64| round4(v);
    let script = format!(
        "set {clip_id} x={} y={} z={} scale={} rotate_y={}",
        r4(best_p[0]),
        r4(best_p[1]),
        r4(best_p[2]),
        r4(best_p[3]),
        r4(best_p[4]),
    );
    Ok(FitProxyResult {
        clip: clip_id.to_owned(),
        before,
        after: best_report,
        x: r4(best_p[0]),
        y: r4(best_p[1]),
        z: r4(best_p[2]),
        scale: r4(best_p[3]),
        rotate_y: r4(best_p[4]),
        script,
        evaluations: evaluations.get(),
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

/// Bilevel proxy fitting reading target matte frames directly from `matte_path`.
pub fn fit_proxy_video(
    project: &Project,
    sequence: Option<&str>,
    clip_id: &str,
    matte_path: &Path,
    rate: u32,
    sample_frames: usize,
) -> Result<FitProxyResult> {
    let target_seq = gauge_model::program::program_sequence(project, sequence)?;
    let scale = (FIT_HEIGHT / f64::from(target_seq.height.max(1))).min(1.0);
    let comp = Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            sequence: Some(target_seq.id.to_string()),
            pass: Pass::Ids,
            hard_edges: true,
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        },
    )?;
    let probe = comp.frame(Time::ZERO, scale);
    let size = (probe.width, probe.height);
    let ends = target_seq.duration();
    let mut all: Vec<(Time, BinaryMask)> = Vec::new();
    gauge_media::media::index::small_grey_frames(
        matte_path,
        rate.max(1),
        size,
        |seconds, grey| {
            if let Some(at) = Time::from_seconds(seconds).filter(|at| *at < ends) {
                all.push((
                    at,
                    BinaryMask::from_grey(size.0 as usize, size.1 as usize, grey, 128),
                ));
            }
        },
    )?;
    if all.is_empty() {
        return Err(EngineError::msg(format!(
            "`{}` has no frames within sequence `{}`",
            matte_path.display(),
            target_seq.id
        )));
    }
    // Evenly subsample up to `sample_frames` keyframes for fast fitting.
    let take_k = sample_frames.clamp(1, all.len());
    let chosen: Vec<(Time, BinaryMask)> = if take_k >= all.len() {
        all
    } else {
        (0..take_k)
            .map(|i| {
                let idx = i * (all.len() - 1) / (take_k - 1).max(1);
                all[idx].clone()
            })
            .collect()
    };
    fit_proxy_masks(project, sequence, clip_id, &chosen, scale, 120)
}

// ------------------------------------------------------------------ Submodular View Selection

/// Result of submodular max-coverage multi-view reference frame selection.
#[derive(Clone, Debug, PartialEq)]
pub struct RefSelection {
    /// Selected frame indices (always begins with `0`).
    pub frames: Vec<i64>,
    /// Total world-normal visibility coverage achieved by Frame 0 alone (`0..=1`).
    pub frame0_coverage: f64,
    /// Coverage achieved by the `k` submodularly selected frames (`0..=1`).
    pub selected_coverage: f64,
    /// Coverage baseline achieved by `k` uniformly spaced frames (`0..=1`).
    pub uniform_coverage: f64,
    /// Ready-to-use `first=... ref=...` recipe arguments (when a media path is supplied).
    pub recipe_args: Option<String>,
}

/// Camera world basis `(right, down, forward)` for `sequence` at time `at`.
fn camera_basis_at(seq: &Sequence, at: Time) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let (pose, _) = eval_active_camera_se3(seq, at, aspect);
    let [right, down, fwd] = pose.rot.to_basis();
    (right, down, fwd)
}

/// Discretize a world-space unit normal into `AZ_BINS * EL_BINS` spherical bins.
const AZ_BINS: usize = 16;
const EL_BINS: usize = 8;
const TOTAL_NORMAL_BINS: usize = AZ_BINS * EL_BINS;

fn normal_bin(nw: [f64; 3]) -> usize {
    let az = nw[0].atan2(nw[2]) + std::f64::consts::PI; // [0, 2pi]
    let el = nw[1].clamp(-1.0, 1.0).acos(); // [0, pi]
    let ia = ((az / std::f64::consts::TAU) * AZ_BINS as f64).floor() as usize % AZ_BINS;
    let ie = ((el / std::f64::consts::PI) * EL_BINS as f64)
        .floor()
        .clamp(0.0, (EL_BINS - 1) as f64) as usize;
    ie * AZ_BINS + ia
}

/// Select `k` source frames (anchored at Frame 0) maximizing submodular world-space surface
/// orientation visibility coverage across the 3D scene or specified `clips`.
pub fn select_refs(
    project: &Project,
    sequence: Option<&str>,
    clips: &[String],
    k: usize,
    media_path: Option<&str>,
) -> Result<RefSelection> {
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let total_frames = seq.rate.frames_round(seq.duration()).max(1);
    let k = k.clamp(1, total_frames as usize);
    let sample_count = (total_frames as usize).min(24).max(k);
    let candidates: Vec<i64> = if sample_count == 1 {
        vec![0]
    } else {
        let mut out: Vec<i64> = (0..sample_count)
            .map(|i| {
                ((i as f64) * ((total_frames - 1) as f64) / ((sample_count - 1) as f64)).round()
                    as i64
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    };

    let scale = (144.0 / f64::from(seq.height.max(1))).min(1.0);
    let comps = Compositor::passes(
        project,
        Catalog::builtin(),
        &[
            ComposeOptions {
                sequence: Some(seq.id.to_string()),
                pass: Pass::Normals,
                ..ComposeOptions::default()
            },
            ComposeOptions {
                sequence: Some(seq.id.to_string()),
                pass: Pass::Ids,
                hard_edges: true,
                ..ComposeOptions::default()
            },
        ],
    )?;
    let (norm_comp, ids_comp) = (&comps[0], &comps[1]);
    let colors = clip_colors(ids_comp, clips);

    // Build per-candidate world-normal visibility histograms weighted by frontal cosine `n_c.z`.
    let mut histograms: Vec<[f64; TOTAL_NORMAL_BINS]> = Vec::with_capacity(candidates.len());
    let mut bin_max = [0.0f64; TOTAL_NORMAL_BINS];

    for &frame_idx in &candidates {
        let at = seq.rate.time_of(frame_idx);
        let mut drawn = Compositor::draw_passes(&[norm_comp, ids_comp], at, scale);
        let ids_frame = drawn.pop().expect("ids");
        let norm_frame = drawn.pop().expect("normals");
        let mask = BinaryMask::from_ids(&ids_frame, &colors);
        let (cam_r, cam_d, cam_f) = camera_basis_at(seq, at);
        let mut hist = [0.0f64; TOTAL_NORMAL_BINS];
        for (px, &is_fg) in norm_frame.rgba.as_chunks::<4>().0.iter().zip(&mask.fg) {
            if !is_fg || (px[0] == 0 && px[1] == 0 && px[2] == 0) {
                continue;
            }
            // Decode camera-space normal: nx right, ny up (-down), nz toward camera (-forward).
            let nx = (f64::from(px[0]) / 255.0) * 2.0 - 1.0;
            let ny = (f64::from(px[1]) / 255.0) * 2.0 - 1.0;
            let nz = (f64::from(px[2]) / 255.0) * 2.0 - 1.0;
            let frontal = nz.max(0.0);
            if frontal <= 0.05 {
                continue;
            }
            let nw = [
                cam_r[0] * nx - cam_d[0] * ny - cam_f[0] * nz,
                cam_r[1] * nx - cam_d[1] * ny - cam_f[1] * nz,
                cam_r[2] * nx - cam_d[2] * ny - cam_f[2] * nz,
            ];
            let len = (nw[0] * nw[0] + nw[1] * nw[1] + nw[2] * nw[2])
                .sqrt()
                .max(1e-9);
            let bin = normal_bin([nw[0] / len, nw[1] / len, nw[2] / len]);
            hist[bin] += frontal;
        }
        for b in 0..TOTAL_NORMAL_BINS {
            if hist[b] > bin_max[b] {
                bin_max[b] = hist[b];
            }
        }
        histograms.push(hist);
    }

    let active_bins: Vec<usize> = (0..TOTAL_NORMAL_BINS)
        .filter(|&b| bin_max[b] > 1e-6)
        .collect();
    let score_subset = |indices: &[usize]| -> f64 {
        if active_bins.is_empty() {
            return 1.0;
        }
        let mut sum = 0.0;
        for &b in &active_bins {
            let best = indices
                .iter()
                .map(|&i| histograms[i][b])
                .fold(0.0f64, f64::max);
            sum += best / bin_max[b];
        }
        sum / active_bins.len() as f64
    };

    // Frame 0 is mandatory anchor; greedily add k-1 frames maximizing marginal submodular gain.
    let mut selected_idx = vec![0usize];
    let mut current_best = [0.0f64; TOTAL_NORMAL_BINS];
    for &b in &active_bins {
        current_best[b] = histograms[0][b];
    }
    let frame0_coverage = score_subset(&selected_idx);

    while selected_idx.len() < k && selected_idx.len() < candidates.len() {
        let mut best_cand = None;
        let mut best_gain = -1.0f64;
        for (ci, hist) in histograms.iter().enumerate().take(candidates.len()) {
            if selected_idx.contains(&ci) {
                continue;
            }
            let mut gain = 0.0;
            for &b in &active_bins {
                let inc = (hist[b] - current_best[b]).max(0.0);
                gain += inc / bin_max[b];
            }
            if gain > best_gain {
                best_gain = gain;
                best_cand = Some(ci);
            }
        }
        let Some(chosen) = best_cand else { break };
        selected_idx.push(chosen);
        for &b in &active_bins {
            current_best[b] = current_best[b].max(histograms[chosen][b]);
        }
    }

    let selected_coverage = score_subset(&selected_idx);

    // Uniform baseline for empirical comparison.
    let uniform_idx: Vec<usize> = if k <= 1 || candidates.len() <= 1 {
        vec![0]
    } else {
        let mut u: Vec<usize> = (0..k)
            .map(|i| (i * (candidates.len() - 1)) / (k - 1))
            .collect();
        u.sort_unstable();
        u.dedup();
        u
    };
    let uniform_coverage = score_subset(&uniform_idx);

    selected_idx.sort_unstable();
    let frames: Vec<i64> = selected_idx.iter().map(|&i| candidates[i]).collect();

    let recipe_args = media_path.map(|path| {
        let mut parts = vec![format!("first={path}@{}f", frames[0])];
        for &f in frames.iter().skip(1) {
            parts.push(format!("ref={path}@{f}f"));
        }
        parts.join(" ")
    });

    Ok(RefSelection {
        frames,
        frame0_coverage: round4(frame0_coverage),
        selected_coverage: round4(selected_coverage),
        uniform_coverage: round4(uniform_coverage),
        recipe_args,
    })
}

// ------------------------------------------------------------------ Epistemic Precision Trust Map

/// How far each pixel is to be kept (`0..=255`), as the trust of a packet's footage says it
/// (`gpb2.trust`):
/// - `255`: interior of confirmed subject geometry (both proxy & source agree, or intentional VFX
///   subject core).
/// - `150`: mismatch boundary band (proxy XOR source) — relaxed conditioning so the renderer fixes
///   rough proxy silhouettes using the first frame instead of copying proxy errors.
/// - `96`: background set — softer guidance so foliage/fur/sky stay photorealistic rather than CG.
pub fn epistemic_trust(proxy_subject: &BinaryMask, source_subject: &BinaryMask) -> Vec<u8> {
    let n = proxy_subject.width * proxy_subject.height;
    let mut out = vec![96u8; n];
    for (i, slot) in out.iter_mut().enumerate().take(n) {
        let p = proxy_subject.fg.get(i).copied().unwrap_or(false);
        let s = source_subject.fg.get(i).copied().unwrap_or(false);
        *slot = match (p, s) {
            (true, true) => 255,
            (true, false) | (false, true) => 150,
            (false, false) => 96,
        };
    }
    out
}

/// Summary of a written epistemic conditioning trust video.
#[derive(Clone, Debug, PartialEq)]
pub struct TrustReport {
    pub frames: usize,
    pub confirmed_share: f64,
    pub boundary_share: f64,
    pub bg_share: f64,
}

/// Write a greyscale epistemic precision trust video comparing proxy silhouettes
/// (`Pass::Ids`) of `clips` against in-memory target silhouette masks (`source_frames`) at `size`
/// and the sequence's own frame rate.
pub fn write_epistemic_trust_from_masks(
    project: &Project,
    sequence: Option<&str>,
    clips: &[String],
    source_frames: &[(Time, BinaryMask)],
    size: (u32, u32),
    out_path: &Path,
) -> Result<TrustReport> {
    use std::io::Write as _;
    use std::process::Stdio;

    if source_frames.is_empty() {
        return Err(EngineError::msg(
            "write_epistemic_trust_from_masks requires at least one frame",
        ));
    }
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let fps = sequence_fps(seq.rate);
    let comp = Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            sequence: Some(seq.id.to_string()),
            pass: Pass::Ids,
            hard_edges: true,
            ..ComposeOptions::default()
        },
    )?;
    let colors = clip_colors(&comp, clips);
    if !clips.is_empty() && colors.is_empty() {
        return Err(EngineError::msg(format!(
            "none of the named clips ({}) draw in sequence `{}`",
            clips.join(", "),
            seq.id
        )));
    }
    let size = (size.0.max(2) & !1, size.1.max(2) & !1);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let video_args = gauge_render::encoder::software_encode_args(
        gauge_render::resolved_software_encoder(gauge_render::encoder::VideoCodec::H264),
        18,
        "veryfast",
    );
    let mut cmd = gauge_media::process::ffmpeg::hidden_command(
        gauge_media::process::ffmpeg::resolve_ffmpeg_bin(),
    );
    cmd.args([
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        &format!("{}x{}", size.0, size.1),
        "-r",
        &fps.to_string(),
        "-i",
        "-",
    ])
    .args(&video_args)
    .args(["-pix_fmt", "yuv420p"])
    .arg(out_path)
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());
    let mut child = gauge_sidecar::Sidecar::start_uncancellable(&mut cmd)?;
    let stderr_handle = gauge_media::process::sidecar::drain_stderr(child.stderr.take());

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| EngineError::msg("ffmpeg stdin unavailable for epistemic trust video"))?;

    let mut confirmed = 0u64;
    let mut boundary = 0u64;
    let mut bg = 0u64;
    let scale = f64::from(size.1) / f64::from(seq.height.max(1));

    for (at, raw_src) in source_frames {
        let resized_src;
        let src_mask = if raw_src.width != size.0 as usize || raw_src.height != size.1 as usize {
            resized_src = resize_binary_mask(raw_src, size.0 as usize, size.1 as usize);
            &resized_src
        } else {
            raw_src
        };
        let ids = comp.frame(*at, scale);
        let mut proxy_mask = BinaryMask::from_ids(&ids, &colors);
        if proxy_mask.width != src_mask.width || proxy_mask.height != src_mask.height {
            proxy_mask = resize_binary_mask(&proxy_mask, src_mask.width, src_mask.height);
        }
        let trust = epistemic_trust(&proxy_mask, src_mask);
        for &v in &trust {
            match v {
                255 => confirmed += 1,
                150 => boundary += 1,
                _ => bg += 1,
            }
        }
        stdin.write_all(&trust)?;
    }
    drop(stdin);
    let status = child.wait()?;
    let msg = stderr_handle.join().unwrap_or_default();
    if !status.success() {
        return Err(EngineError::msg(format!(
            "ffmpeg failed writing epistemic trust video `{}`: {}",
            out_path.display(),
            msg.trim()
        )));
    }
    let total = (confirmed + boundary + bg).max(1) as f64;
    Ok(TrustReport {
        frames: source_frames.len(),
        confirmed_share: round4(confirmed as f64 / total),
        boundary_share: round4(boundary as f64 / total),
        bg_share: round4(bg as f64 / total),
    })
}

fn resize_binary_mask(mask: &BinaryMask, width: usize, height: usize) -> BinaryMask {
    let mut resized = vec![false; width * height];
    for y in 0..height {
        let sy = (y * mask.height / height.max(1)).min(mask.height.saturating_sub(1));
        for x in 0..width {
            let sx = (x * mask.width / width.max(1)).min(mask.width.saturating_sub(1));
            resized[y * width + x] = mask.fg[sy * mask.width + sx];
        }
    }
    BinaryMask {
        width,
        height,
        fg: resized,
    }
}

/// Write a greyscale epistemic precision trust video comparing proxy silhouettes
/// (`Pass::Ids`) of `clips` against a source matte video (`matte_path`) at the sequence's own size
/// and rate.
pub fn write_epistemic_trust_video(
    project: &Project,
    sequence: Option<&str>,
    clips: &[String],
    matte_path: &Path,
    out_path: &Path,
) -> Result<TrustReport> {
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let fps = sequence_fps(seq.rate);
    let size = (seq.width.max(2) & !1, seq.height.max(2) & !1);
    let ends = seq.duration();

    let mut source_frames: Vec<(Time, BinaryMask)> = Vec::new();
    gauge_media::media::index::small_grey_frames(matte_path, fps, size, |seconds, grey| {
        if let Some(at) = Time::from_seconds(seconds).filter(|at| *at < ends) {
            source_frames.push((
                at,
                BinaryMask::from_grey(size.0 as usize, size.1 as usize, grey, 128),
            ));
        }
    })?;
    if source_frames.is_empty() {
        return Err(EngineError::msg(format!(
            "`{}` has no frames within sequence `{}`",
            matte_path.display(),
            seq.id
        )));
    }
    write_epistemic_trust_from_masks(project, sequence, clips, &source_frames, size, out_path)
}

/// Helper: resolve sequence frame rate as rounded integer fps.
pub fn sequence_fps(rate: Rate) -> u32 {
    rate.fps().round().max(1.0) as u32
}

// ------------------------------------------------------------------ Projective 2D->3D Ground Lifting

/// One tracked 2D screen observation of a ground-contacting subject.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackObservation {
    pub frame: i64,
    /// Normalized screen X (`0..=1`, left to right) of the ground contact (feet/wheels).
    pub u: f64,
    /// Normalized screen Y (`0..=1`, top to bottom) of the ground contact (feet/wheels).
    pub v: f64,
    /// Optional subject pixel height as a fraction of frame height (`0..=1`), used to estimate 3D height.
    pub height_share: Option<f64>,
}

/// One smoothed 3D ground trajectory sample in Gauge clip coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftedPoint {
    pub frame: i64,
    /// Gauge clip `x` (in frame widths).
    pub x: f64,
    /// Gauge clip `y` center (in frame heights, `ground_y - 0.5 * height`).
    pub y: f64,
    /// Gauge clip `z` (in frame heights).
    pub z: f64,
    /// Travel heading `rotate_y` in degrees (aligned with `+Z` forward).
    pub rotate_y: f64,
    /// Projective Fisher weight applied to this frame (`(d_med / d)^4`).
    pub fisher_weight: f64,
}

/// Result of zero-model projective ray-ground lifting with Fisher-information inverse-depth smoothing.
#[derive(Clone, Debug, PartialEq)]
pub struct LiftResult {
    pub clip: String,
    pub ground_y: f64,
    pub estimated_height: f64,
    pub points: Vec<LiftedPoint>,
    /// Root-mean-square 3D acceleration before vs after Fisher-weighted smoothing (frame heights / s²).
    pub rms_accel_raw: f64,
    pub rms_accel_smoothed: f64,
    /// Mean 2D screen reprojection residual of the smoothed trajectory, in normalized frame heights.
    pub mean_reproj_err: f64,
    /// Ready-to-run Gauge edit line applying the lifted 3D trajectory.
    pub script: String,
}

/// Exact $O(n b^2)$ banded symmetric positive-definite Cholesky solver ($A x = \text{rhs}$,
/// half-bandwidth `bw`, storing lower triangle `lower[i * (bw + 1) + (i - j)]` for $0 \le i - j \le \text{bw}$).
fn solve_banded_spd(n: usize, bw: usize, lower: &[f64], rhs: &[f64]) -> Vec<f64> {
    let stride = bw + 1;
    let mut l = vec![0.0; n * stride];
    for i in 0..n {
        let j_min = i.saturating_sub(bw);
        for j in j_min..=i {
            let mut sum = lower[i * stride + (i - j)];
            let k_min = i.saturating_sub(bw);
            for k in k_min..j {
                sum -= l[i * stride + (i - k)] * l[j * stride + (j - k)];
            }
            if i == j {
                l[i * stride] = sum.max(1e-12).sqrt();
            } else {
                l[i * stride + (i - j)] = sum / l[j * stride];
            }
        }
    }
    // Forward solve L z = rhs.
    let mut z = vec![0.0; n];
    for i in 0..n {
        let mut sum = rhs[i];
        let j_min = i.saturating_sub(bw);
        for j in j_min..i {
            sum -= l[i * stride + (i - j)] * z[j];
        }
        z[i] = sum / l[i * stride];
    }
    // Backward solve L^T x = z.
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = z[i];
        let k_max = (i + bw).min(n - 1);
        for k in (i + 1)..=k_max {
            sum -= l[k * stride + (k - i)] * x[k];
        }
        x[i] = sum / l[i * stride];
    }
    x
}

/// Exact $O(n)$ pentadiagonal $LDL^\top$ Whittaker-Henderson / MAP smoother minimizing:
/// $$\sum_{i=0}^{n-1} w_i (x_i - y_i)^2 + \lambda \sum_{i=0}^{n-3} (x_{i+2} - 2 x_{i+1} + x_i)^2.$$
pub fn smooth_whittaker(y: &[f64], w: &[f64], lambda: f64) -> Vec<f64> {
    let n = y.len();
    if n <= 2 || lambda <= 0.0 {
        return y.to_vec();
    }
    let bw = 2;
    let stride = bw + 1;
    let mut lower = vec![0.0; n * stride];
    let mut rhs = vec![0.0; n];
    for i in 0..n {
        let wi = w.get(i).copied().unwrap_or(1.0).max(1e-6);
        lower[i * stride] = wi;
        rhs[i] = wi * y[i];
    }
    for r in 0..n - 2 {
        lower[r * stride] += lambda;
        lower[(r + 1) * stride] += 4.0 * lambda;
        lower[(r + 2) * stride] += lambda;
        lower[(r + 1) * stride + 1] -= 2.0 * lambda;
        lower[(r + 2) * stride + 1] -= 2.0 * lambda;
        lower[(r + 2) * stride + 2] += lambda;
    }
    solve_banded_spd(n, bw, &lower, &rhs)
}

fn camera_pose_at(seq: &Sequence, at: Time) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3], f64) {
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let (pose, bfov) = eval_active_camera_se3(seq, at, aspect);
    let focal_norm = 0.5 / (bfov.clamp(5.0, 170.0).to_radians() / 2.0).tan();
    let [right, down, fwd] = pose.rot.to_basis();
    (pose.trans, right, down, fwd, focal_norm)
}

fn rms_accel_2d(pts: &[[f64; 2]], dt: f64) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let dt2 = (dt * dt).max(1e-9);
    let mut sum = 0.0;
    let count = pts.len() - 2;
    for i in 1..pts.len() - 1 {
        let ax = (pts[i + 1][0] - 2.0 * pts[i][0] + pts[i - 1][0]) / dt2;
        let az = (pts[i + 1][1] - 2.0 * pts[i][1] + pts[i - 1][1]) / dt2;
        sum += ax * ax + az * az;
    }
    (sum / count as f64).sqrt()
}

fn format_key_pairs(pairs: &[(i64, f64)]) -> String {
    let body: Vec<String> = pairs
        .iter()
        .map(|(f, v)| format!("{f}f:{}", round4(*v)))
        .collect();
    format!("{{{}}}", body.join(" "))
}

/// Zero-model 2D-to-3D projective ray-ground trajectory lifting with exact $d^{-4}$ projective
/// Fisher-information MAP smoothing (eliminating $O(d^2)$ monocular far-field depth jitter in
/// $O(T)$ closed form).
pub fn lift_ground_track(
    project: &Project,
    sequence: Option<&str>,
    clip_id: &str,
    observations: &[TrackObservation],
    ground_y: f64,
    smooth_lambda: f64,
    default_height: f64,
) -> Result<LiftResult> {
    if observations.is_empty() {
        return Err(EngineError::msg(
            "lift_ground_track requires at least one observation",
        ));
    }
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));

    // Sort observations by frame strictly ascending and deduplicate by frame.
    let mut obs: Vec<TrackObservation> = observations.to_vec();
    obs.sort_by_key(|o| o.frame);
    obs.dedup_by_key(|o| o.frame);

    let mut raw_xz: Vec<[f64; 2]> = Vec::with_capacity(obs.len());
    let mut raw_depths: Vec<f64> = Vec::with_capacity(obs.len());
    let mut height_samples: Vec<f64> = Vec::new();
    let mut cam_poses = Vec::with_capacity(obs.len());

    for o in &obs {
        let at = seq.rate.time_of(o.frame);
        let (eye, right, down, fwd, z_rest) = camera_pose_at(seq, at);
        cam_poses.push((eye, right, down, fwd, z_rest));
        let sx = (o.u - 0.5) * aspect;
        let sy = o.v - 0.5;
        let dir = [
            right[0] * sx + down[0] * sy + fwd[0] * z_rest,
            right[1] * sx + down[1] * sy + fwd[1] * z_rest,
            right[2] * sx + down[2] * sy + fwd[2] * z_rest,
        ];
        // Ray-plane intersection: eye_y + t * dir_y = ground_y.
        let dy_plane = ground_y - eye[1];
        let t = if dir[1].abs() > 1e-4 && (dy_plane / dir[1]) > 0.05 {
            (dy_plane / dir[1]).clamp(0.1, 60.0)
        } else {
            // Near-horizon fallback: project at a safe distant horizon depth.
            25.0 / z_rest.max(0.2)
        };
        let p = [eye[0] + t * dir[0], ground_y, eye[2] + t * dir[2]];
        let d_fwd =
            ((p[0] - eye[0]) * fwd[0] + (p[1] - eye[1]) * fwd[1] + (p[2] - eye[2]) * fwd[2])
                .max(0.15);
        raw_xz.push([p[0], p[2]]);
        raw_depths.push(d_fwd);
        if let Some(hs) = o.height_share
            && hs > 0.01
            && hs < 2.0
        {
            height_samples.push((hs * d_fwd / z_rest).clamp(0.05, 8.0));
        }
    }

    // Median reference depth for normalized projective Fisher weights w_t = (d_med / d_t)^4.
    let mut sorted_d = raw_depths.clone();
    sorted_d.sort_by(f64::total_cmp);
    let d_med = sorted_d[sorted_d.len() / 2].max(0.2);
    let weights: Vec<f64> = raw_depths
        .iter()
        .map(|&d| (d_med / d.max(0.15)).powi(4).clamp(0.02, 25.0))
        .collect();

    let raw_x: Vec<f64> = raw_xz.iter().map(|p| p[0]).collect();
    let raw_z: Vec<f64> = raw_xz.iter().map(|p| p[1]).collect();
    let lam = smooth_lambda.max(0.0);
    // Warm-start with $d^{-4}$ Fisher-weighted Whittaker smoother, then refine with 4 iterations of
    // exact anisotropic projective Bundle-Adjustment Gauss-Newton directly in pixel reprojection
    // space (eliminating Jensen's-inequality far-field depth bias and coupling exact radial $d^{-4}$
    // vs tangential $d^{-2}$ Fisher information).
    let mut sm_x = smooth_whittaker(&raw_x, &weights, lam);
    let mut sm_z = smooth_whittaker(&raw_z, &weights, lam);
    let n = obs.len();
    if n >= 3 && lam > 0.0 {
        // Scale smoothness weight into pixel-reprojection squared units (frame-height²).
        let proj_lam = lam * 0.0025;
        let dim = 2 * n;
        let bw = 4; // Coupled (x_i, z_i) pairs across second differences span at most 4 indices.
        let stride = bw + 1;
        for _iter in 0..4 {
            let mut lower = vec![0.0; dim * stride];
            let mut rhs = vec![0.0; dim];
            // Data term: exact 2x2 projective Jacobian J_i = d(u_h, v_h) / d(x_i, z_i).
            for i in 0..n {
                let (eye, right, down, fwd, z_rest) = cam_poses[i];
                let rel = [sm_x[i] - eye[0], ground_y - eye[1], sm_z[i] - eye[2]];
                let cx = rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2];
                let cy = rel[0] * down[0] + rel[1] * down[1] + rel[2] * down[2];
                let cz = (rel[0] * fwd[0] + rel[1] * fwd[1] + rel[2] * fwd[2]).max(0.15);
                let inv_cz = 1.0 / cz;
                let inv_cz2 = inv_cz * inv_cz;

                let obs_uh = (obs[i].u - 0.5) * aspect;
                let obs_vh = obs[i].v - 0.5;
                let pred_uh = cx * z_rest * inv_cz;
                let pred_vh = cy * z_rest * inv_cz;
                let ru = obs_uh - pred_uh;
                let rv = obs_vh - pred_vh;

                let j_ux = z_rest * (right[0] * cz - cx * fwd[0]) * inv_cz2;
                let j_uz = z_rest * (right[2] * cz - cx * fwd[2]) * inv_cz2;
                let j_vx = z_rest * (down[0] * cz - cy * fwd[0]) * inv_cz2;
                let j_vz = z_rest * (down[2] * cz - cy * fwd[2]) * inv_cz2;

                let ix = 2 * i;
                let iz = 2 * i + 1;
                // Levenberg-Marquardt damping 1e-6 keeps step strictly SPD even near horizon.
                lower[ix * stride] += j_ux * j_ux + j_vx * j_vx + 1e-6;
                lower[iz * stride] += j_uz * j_uz + j_vz * j_vz + 1e-6;
                lower[iz * stride + 1] += j_ux * j_uz + j_vx * j_vz;
                rhs[ix] += j_ux * ru + j_vx * rv;
                rhs[iz] += j_uz * ru + j_vz * rv;
            }
            // Smoothness term: proj_lam * ||D2 p||^2 applied to both x and z tracks.
            for r in 0..n - 2 {
                for off in 0..2 {
                    let i0 = 2 * r + off;
                    let i1 = 2 * (r + 1) + off;
                    let i2 = 2 * (r + 2) + off;
                    let p0 = if off == 0 { sm_x[r] } else { sm_z[r] };
                    let p1 = if off == 0 { sm_x[r + 1] } else { sm_z[r + 1] };
                    let p2 = if off == 0 { sm_x[r + 2] } else { sm_z[r + 2] };
                    let d2 = p2 - 2.0 * p1 + p0;
                    lower[i0 * stride] += proj_lam;
                    lower[i1 * stride] += 4.0 * proj_lam;
                    lower[i2 * stride] += proj_lam;
                    lower[i1 * stride + 2] -= 2.0 * proj_lam;
                    lower[i2 * stride + 2] -= 2.0 * proj_lam;
                    lower[i2 * stride + 4] += proj_lam;
                    rhs[i0] -= proj_lam * d2;
                    rhs[i1] += 2.0 * proj_lam * d2;
                    rhs[i2] -= proj_lam * d2;
                }
            }
            let step = solve_banded_spd(dim, bw, &lower, &rhs);
            let mut max_step = 0.0f64;
            for i in 0..n {
                let dx = step[2 * i].clamp(-1.5, 1.5);
                let dz = step[2 * i + 1].clamp(-1.5, 1.5);
                sm_x[i] += dx;
                sm_z[i] = (sm_z[i] + dz).clamp(0.15, 60.0);
                max_step = max_step.max(dx.hypot(dz));
            }
            if max_step < 1e-5 {
                break;
            }
        }
    }
    let sm_xz: Vec<[f64; 2]> = sm_x.iter().zip(&sm_z).map(|(&x, &z)| [x, z]).collect();

    let est_h = if height_samples.is_empty() {
        default_height.clamp(0.05, 8.0)
    } else {
        height_samples.sort_by(f64::total_cmp);
        height_samples[height_samples.len() / 2]
    };
    let y_center = ground_y - 0.5 * est_h;

    // Estimate average dt between consecutive observations for RMS acceleration metrics.
    let avg_df = if obs.len() >= 2 {
        ((obs.last().unwrap().frame - obs[0].frame) as f64 / (obs.len() - 1) as f64).max(1.0)
    } else {
        1.0
    };
    let dt = avg_df / seq.rate.fps().max(1.0);
    let rms_raw = rms_accel_2d(&raw_xz, dt);
    let rms_sm = rms_accel_2d(&sm_xz, dt);

    // Compute smooth unwrapped heading `rotate_y` along travel velocity + 2D reprojection residual.
    let mut points = Vec::with_capacity(obs.len());
    let mut reproj_sum = 0.0;
    let mut prev_yaw: Option<f64> = None;

    for i in 0..obs.len() {
        let (vx, vz) = if obs.len() == 1 {
            (0.0, 1.0)
        } else if i == 0 {
            (sm_x[1] - sm_x[0], sm_z[1] - sm_z[0])
        } else if i + 1 == obs.len() {
            (sm_x[i] - sm_x[i - 1], sm_z[i] - sm_z[i - 1])
        } else {
            (sm_x[i + 1] - sm_x[i - 1], sm_z[i + 1] - sm_z[i - 1])
        };
        let speed = vx.hypot(vz);
        let raw_yaw = if speed > 1e-4 {
            vx.atan2(vz).to_degrees()
        } else {
            prev_yaw.unwrap_or(0.0)
        };
        let yaw = match prev_yaw {
            Some(prev) => {
                let mut d = (raw_yaw - prev) % 360.0;
                if d > 180.0 {
                    d -= 360.0;
                } else if d < -180.0 {
                    d += 360.0;
                }
                prev + d
            }
            None => raw_yaw,
        };
        prev_yaw = Some(yaw);

        // Reproject smoothed contact point back to normalized screen coordinates.
        let (eye, right, down, fwd, z_rest) = cam_poses[i];
        let rel = [sm_x[i] - eye[0], ground_y - eye[1], sm_z[i] - eye[2]];
        let cz = (rel[0] * fwd[0] + rel[1] * fwd[1] + rel[2] * fwd[2]).max(1e-4);
        let cx = rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2];
        let cy = rel[0] * down[0] + rel[1] * down[1] + rel[2] * down[2];
        let proj_u = 0.5 + (cx * z_rest / cz) / aspect;
        let proj_v = 0.5 + (cy * z_rest / cz);
        reproj_sum += ((proj_u - obs[i].u) * aspect).hypot(proj_v - obs[i].v);

        points.push(LiftedPoint {
            frame: obs[i].frame,
            x: round4(sm_x[i] / aspect),
            y: round4(y_center),
            z: round4(sm_z[i]),
            rotate_y: round4(yaw),
            fisher_weight: round4(weights[i]),
        });
    }

    let x_keys: Vec<(i64, f64)> = points.iter().map(|p| (p.frame, p.x)).collect();
    let z_keys: Vec<(i64, f64)> = points.iter().map(|p| (p.frame, p.z)).collect();
    let r_keys: Vec<(i64, f64)> = points.iter().map(|p| (p.frame, p.rotate_y)).collect();
    let script = if points.len() == 1 {
        format!(
            "set {clip_id} x={} y={} z={} height={} rotate_y={}",
            points[0].x,
            round4(y_center),
            points[0].z,
            round4(est_h),
            points[0].rotate_y
        )
    } else {
        format!(
            "set {clip_id} x={} y={} z={} height={} rotate_y={}",
            format_key_pairs(&x_keys),
            round4(y_center),
            format_key_pairs(&z_keys),
            round4(est_h),
            format_key_pairs(&r_keys),
        )
    };

    Ok(LiftResult {
        clip: clip_id.to_owned(),
        ground_y: round4(ground_y),
        estimated_height: round4(est_h),
        points,
        rms_accel_raw: round4(rms_raw),
        rms_accel_smoothed: round4(rms_sm),
        mean_reproj_err: round4(reproj_sum / obs.len() as f64),
        script,
    })
}

// ------------------------------------------------------------------ Dynamic Bilevel Spline Fitting

/// Result of multi-knot dynamic Bilevel trajectory fitting (`fit_proxy_track`).
#[derive(Clone, Debug, PartialEq)]
pub struct FitTrackResult {
    pub clip: String,
    pub knots: usize,
    pub before: SilhouetteReport,
    pub after: SilhouetteReport,
    pub y: f64,
    pub scale: f64,
    /// Fitted `(frame, x, z, rotate_y)` control knots.
    pub knot_poses: Vec<(i64, f64, f64, f64)>,
    pub script: String,
    pub evaluations: usize,
    pub elapsed_ms: u64,
}

struct TrackKnots<'a> {
    times: &'a [Time],
    y: f64,
    scale: f64,
    xs: &'a [f64],
    zs: &'a [f64],
    rots: &'a [f64],
}

impl<'a> TrackKnots<'a> {
    /// The knots at `times` of the track fit's `numbers`: `[y, scale, x.., z.., rotate_y..]`.
    fn of(times: &'a [Time], numbers: &'a [f64]) -> Self {
        let m = times.len();
        Self {
            times,
            y: numbers[0],
            scale: numbers[1],
            xs: &numbers[2..2 + m],
            zs: &numbers[2 + m..2 + 2 * m],
            rots: &numbers[2 + 2 * m..2 + 3 * m],
        }
    }
}

fn set_clip_track(
    project: &mut Project,
    seq_id: &str,
    clip_id: &str,
    knots: &TrackKnots<'_>,
) -> bool {
    let Some(seq) = project.sequences.iter_mut().find(|s| s.id == seq_id) else {
        return false;
    };
    let make_keys = |clip: &Clip, vals: &[f64]| -> Param {
        Param::Animated(
            knots
                .times
                .iter()
                .zip(vals)
                .map(|(&t, &v)| Keyframe {
                    at: clip.time_at(t),
                    value: Value::Number(v),
                    interp: Interp::Linear,
                })
                .collect(),
        )
    };
    for track in &mut seq.tracks {
        for clip in &mut track.clips {
            if clip.id.as_str() == clip_id {
                let x_param = make_keys(clip, knots.xs);
                let z_param = make_keys(clip, knots.zs);
                let r_param = make_keys(clip, knots.rots);
                clip.props.insert("x".to_owned(), x_param);
                clip.props
                    .insert("y".to_owned(), Param::Static(Value::Number(knots.y)));
                clip.props.insert("z".to_owned(), z_param);
                clip.props.insert(
                    "scale".to_owned(),
                    Param::Static(Value::Number(knots.scale)),
                );
                clip.props.insert("rotate_y".to_owned(), r_param);
                return true;
            }
        }
    }
    world::set_world_mesh_track(
        seq,
        clip_id,
        &world::WorldTrackKnots {
            times: knots.times,
            xs: knots.xs,
            y: knots.y,
            zs: knots.zs,
            scale: knots.scale,
            rots: knots.rots,
        },
    )
}

/// The one move of a tracked clip that no silhouette sees: growing it about the camera's eye,
/// `(p - eye, scale) -> (λ (p - eye), λ scale)` for its place `p = (x · aspect, y, z)` in frame
/// heights at every knot, which draws every corner of it on the same pixel at every moment. A
/// clip whose place animates is drawn where its numbers say, to the bit (a still one is drawn on
/// whole pixels, which this move does not keep), and knots between which it goes in straight
/// lines carry the move to every moment between them.
///
/// Silhouettes tell where the clip is seen and how large it looks, never how far it is, so where
/// the fit's steps happen to leave it along this move says nothing about the footage. The fit
/// reports the pose on the same line through the eye whose knots' depths are nearest those it
/// started from: its move from the start with the part along the growing taken out in the
/// metric of the knots' `z` (the inner constraint of a free network, Meissl 1969, its datum the
/// depths the clip was placed at), which draws what the found pose draws.
struct DepthGauge {
    eye: [f64; 3],
    /// Frame heights in a frame width, as `x` is in widths.
    aspect: f64,
    knots: usize,
}

impl DepthGauge {
    /// The move of the track fit of `clip_id` whose knots at `knot_times` start at `from` (laid
    /// out as the fit's numbers are), where it is certainly a symmetry of where the clip is in the
    /// world at every target: the eye is the same at each, and growing the numbers about it grows
    /// every corner of the clip about it then. None where not: a camera that moves sees depth by
    /// parallax, and a parent may hold the clip so that its numbers move it otherwise. None also
    /// where a knot is not farther along `z` than the eye.
    ///
    /// The clips around the fitted one do not move with it, so where one hides it its depth is
    /// seen after all: the fit checks that the pose it reports draws as the one it found.
    fn certified(
        project: &Project,
        (seq_id, clip_id): (&str, &str),
        targets: &[(Time, BinaryMask)],
        knot_times: &[Time],
        from: &[f64],
    ) -> Option<Self> {
        const GROWN: f64 = 1.25;
        let options = ComposeOptions {
            sequence: Some(seq_id.to_owned()),
            pass: Pass::Ids,
            hard_edges: true,
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        };
        let compositor = |numbers: &[f64]| {
            let mut posed = project.clone();
            set_clip_track(
                &mut posed,
                seq_id,
                clip_id,
                &TrackKnots::of(knot_times, numbers),
            );
            Compositor::new(&posed, Catalog::builtin(), &options).ok()
        };
        let seq = project.sequences.iter().find(|s| s.id.as_str() == seq_id)?;
        let here = compositor(from)?;
        let (width, height) = here.size();
        let gauge = Self {
            eye: scene_camera_in_frame_heights(seq, here.camera_at(targets.first()?.0)?).eye,
            aspect: f64::from(width.max(1)) / f64::from(height.max(1)),
            knots: knot_times.len(),
        };
        gauge.depth(from)?;
        let way = gauge.generator(from);
        let grown: Vec<f64> = from
            .iter()
            .zip(&way)
            .map(|(n, w)| n + (GROWN - 1.0) * w)
            .collect();
        let grown = compositor(&grown)?;
        let corners = |compositor: &Compositor, at: Time| {
            compositor
                .in_depth(at)
                .clips
                .into_iter()
                .find(|clip| clip.clip == clip_id)
                .map(|clip| clip.corners)
        };
        let reach = 1.0 + gauge.eye.iter().fold(0.0f64, |most, e| most.max(e.abs()));
        for (at, _) in targets {
            // A camera the clip carries moves with it.
            for compositor in [&here, &grown] {
                let eye = scene_camera_in_frame_heights(seq, compositor.camera_at(*at)?).eye;
                if (0..3).any(|k| (eye[k] - gauge.eye[k]).abs() > 1e-9 * reach) {
                    return None;
                }
            }
            let (now, then) = (corners(&here, *at)?, corners(&grown, *at)?);
            if now.is_empty() || now.len() != then.len() {
                return None;
            }
            let size = now.iter().fold(reach, |most, corner| {
                (0..3).fold(most, |most, k| most.max((corner[k] - gauge.eye[k]).abs()))
            });
            let off = now.iter().zip(&then).any(|(a, b)| {
                (0..3).any(|k| {
                    ((b[k] - gauge.eye[k]) - GROWN * (a[k] - gauge.eye[k])).abs() > 1e-9 * size
                })
            });
            if off {
                return None;
            }
        }
        Some(gauge)
    }

    /// The way the fit's `numbers` move as the clip grows about the eye.
    fn generator(&self, numbers: &[f64]) -> Vec<f64> {
        let m = self.knots;
        let [ex, ey, ez] = self.eye;
        let mut way = vec![0.0; numbers.len()];
        way[0] = numbers[0] - ey;
        way[1] = numbers[1];
        for k in 0..m {
            way[2 + k] = numbers[2 + k] - ex / self.aspect;
            way[2 + m + k] = numbers[2 + m + k] - ez;
        }
        way
    }

    /// How far the knots are beyond the eye along `z`, on average: what the growing scales. None
    /// where a knot is not beyond it.
    fn depth(&self, numbers: &[f64]) -> Option<f64> {
        let m = self.knots;
        let beyond = numbers[2 + m..2 + 2 * m].iter().map(|z| z - self.eye[2]);
        let (mut sum, mut all) = (0.0, true);
        for b in beyond {
            all &= b > 0.0;
            sum += b;
        }
        all.then_some(sum / m as f64)
    }

    /// The numbers that draw as `to` does, on its line through the eye, with the knots' depths
    /// nearest those of `from`: `from + P (to - from)`, `P` taking out the part along the growing
    /// at `to` in the metric of the knots' `z`. That line is straight, so the whole move, not only
    /// a small one, lands on it. None where a knot of `to` is not beyond the eye.
    fn held(&self, from: &[f64], to: &[f64]) -> Option<Vec<f64>> {
        self.depth(to)?;
        let m = self.knots;
        let mut metric = vec![0.0; to.len()];
        metric[2 + m..2 + 2 * m].fill(1.0);
        let connection = GaugeConnection::from_weighted(metric, [self.generator(to)]);
        let mut moved: Vec<f64> = to.iter().zip(from).map(|(t, f)| t - f).collect();
        connection.project_step(&mut moved);
        Some(from.iter().zip(&moved).map(|(f, d)| f + d).collect())
    }
}

/// Bilevel dynamic trajectory solver: fits a moving 3D proxy clip's `(x(t), z(t), rotate_y(t))`
/// control knots plus shared `(y, scale)` against multi-frame target silhouette masks via exact
/// EDT Chamfer + IoU + centroid + knot acceleration regularization. Where the camera's eye stays
/// put, which leaves depth unseen, the knots reported are those at the depths the clip was
/// placed at that draw what the fit found ([`DepthGauge`]), one more drawing checking that.
pub fn fit_proxy_track_masks(
    project: &Project,
    sequence: Option<&str>,
    clip_id: &str,
    targets: &[(Time, BinaryMask)],
    num_knots: usize,
    fit_scale: f64,
    max_evals: usize,
) -> Result<FitTrackResult> {
    if targets.len() < 2 {
        return Err(EngineError::msg(
            "fit_proxy_track requires at least 2 target frames",
        ));
    }
    let started = Instant::now();
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let seq_id = seq.id.as_str();
    let legacy_clip = seq
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .find(|c| c.id.as_str() == clip_id);
    if legacy_clip.is_none() && !world::has_world_mesh(seq, clip_id) {
        return Err(EngineError::msg(format!(
            "clip `{clip_id}` not found in sequence `{seq_id}`"
        )));
    }

    let m = num_knots.clamp(2, 6).min(targets.len());
    let knot_times: Vec<Time> = (0..m)
        .map(|k| {
            let idx = k * (targets.len() - 1) / (m - 1);
            targets[idx].0
        })
        .collect();
    let knot_frames: Vec<i64> = knot_times
        .iter()
        .map(|&t| seq.rate.frames_round(t))
        .collect();

    // Parameter vector layout: [y, scale, x_0..x_{m-1}, z_0..z_{m-1}, rot_0..rot_{m-1}].
    let poses: Vec<[f64; 5]> = knot_times
        .iter()
        .map(|&kt| match legacy_clip {
            Some(clip) => {
                let t = clip.time_at(kt);
                [
                    static_num(clip, "x", t, 0.0),
                    static_num(clip, "y", t, 0.0),
                    static_num(clip, "z", t, 2.0),
                    static_num(clip, "scale", t, 1.0).max(0.05),
                    static_num(clip, "rotate_y", t, 0.0),
                ]
            }
            None => {
                world::read_world_mesh_pose5(seq, clip_id, kt).unwrap_or([0.0, 0.0, 2.0, 1.0, 0.0])
            }
        })
        .collect();
    let mut init = Vec::with_capacity(2 + 3 * m);
    init.push(poses[0][1]);
    init.push(poses[0][3].max(0.05));
    init.extend(poses.iter().map(|p| p[0]));
    init.extend(poses.iter().map(|p| p[2]));
    init.extend(poses.iter().map(|p| p[4]));
    let gauge = DepthGauge::certified(project, (seq_id, clip_id), targets, &knot_times, &init)
        .and_then(|gauge| Some((gauge.depth(&init)?, gauge)));

    struct TargetEdt {
        boundary: Vec<bool>,
        dt: Vec<f64>,
        centroid: Option<[f64; 2]>,
        fg_count: usize,
    }
    let target_edts: Vec<TargetEdt> = targets
        .iter()
        .map(|(_, mask)| {
            let fg_count = mask.fg.iter().filter(|&&b| b).count();
            let boundary = mask.boundary();
            let dt = if fg_count > 0 {
                euclidean_dt(mask.width, mask.height, &boundary)
            } else {
                Vec::new()
            };
            TargetEdt {
                boundary,
                dt,
                centroid: mask.centroid(),
                fg_count,
            }
        })
        .collect();

    let clip_vec = vec![clip_id.to_owned()];
    let evaluations = std::cell::Cell::new(0usize);

    let eval_loss = |params: &[f64]| -> (f64, SilhouetteReport) {
        evaluations.set(evaluations.get() + 1);
        let y = params[0];
        let sc_val = params[1];
        let xs = &params[2..2 + m];
        let zs = &params[2 + m..2 + 2 * m];
        let rots = &params[2 + 2 * m..2 + 3 * m];

        let mut proj = project.clone();
        set_clip_track(
            &mut proj,
            seq_id,
            clip_id,
            &TrackKnots {
                times: &knot_times,
                y,
                scale: sc_val,
                xs,
                zs,
                rots,
            },
        );
        let Ok(comp) = Compositor::new(
            &proj,
            Catalog::builtin(),
            &ComposeOptions {
                sequence: Some(seq_id.to_owned()),
                pass: Pass::Ids,
                hard_edges: true,
                accel: gauge_compose::Accel::Never,
                ..ComposeOptions::default()
            },
        ) else {
            return (
                1e6,
                SilhouetteReport {
                    frames: targets.len(),
                    mean_iou: 0.0,
                    min_iou: 0.0,
                    worst_frame: 0,
                    mean_precision: 0.0,
                    mean_recall: 0.0,
                    mean_chamfer: 1.0,
                    mean_centroid_off: 1.0,
                },
            );
        };
        let colors = clip_colors(&comp, &clip_vec);
        let mut total_loss = 0.0;
        let (mut s_iou, mut s_p, mut s_r, mut s_ch, mut s_c) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut min_iou = f64::INFINITY;
        let mut worst = 0usize;

        for (idx, ((at, target), tedt)) in targets.iter().zip(&target_edts).enumerate() {
            let ids = comp.frame(*at, fit_scale);
            let proxy = BinaryMask::from_ids(&ids, &colors);
            let (w, h) = (proxy.width, proxy.height);
            let diag = (w as f64).hypot(h as f64).max(1.0);
            let (mut inter, mut p_cnt) = (0usize, 0usize);
            for (&p, &t) in proxy.fg.iter().zip(&target.fg) {
                if p {
                    p_cnt += 1;
                    if t {
                        inter += 1;
                    }
                }
            }
            let union = p_cnt + tedt.fg_count - inter;
            let iou = if union == 0 {
                1.0
            } else {
                inter as f64 / union as f64
            };
            let prec = if p_cnt == 0 {
                if tedt.fg_count == 0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                inter as f64 / p_cnt as f64
            };
            let rec = if tedt.fg_count == 0 {
                if p_cnt == 0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                inter as f64 / tedt.fg_count as f64
            };
            let cent_off = match (proxy.centroid(), tedt.centroid) {
                (Some(a), Some(b)) => (a[0] - b[0]).hypot(a[1] - b[1]),
                (None, None) => 0.0,
                _ => 1.0,
            };
            let chamfer = if p_cnt == 0 && tedt.fg_count == 0 {
                0.0
            } else if p_cnt == 0 || tedt.fg_count == 0 {
                1.0
            } else {
                let p_edge = proxy.boundary();
                let p_dt = euclidean_dt(w, h, &p_edge);
                let dir = |edges: &[bool], dt: &[f64]| -> f64 {
                    let (mut s, mut n) = (0.0, 0usize);
                    for (&e, &d) in edges.iter().zip(dt) {
                        if e {
                            s += d.min(diag);
                            n += 1;
                        }
                    }
                    if n == 0 {
                        0.0
                    } else {
                        s / (n as f64 * diag)
                    }
                };
                0.5 * (dir(&p_edge, &tedt.dt) + dir(&tedt.boundary, &p_dt))
            };
            total_loss += (1.0 - iou) + 3.0 * chamfer + 0.6 * cent_off;
            s_iou += iou;
            s_p += prec;
            s_r += rec;
            s_ch += chamfer;
            s_c += cent_off;
            if iou < min_iou {
                min_iou = iou;
                worst = idx;
            }
        }
        // Mild spline smoothness penalty on knot second differences.
        let mut reg = 0.0;
        if m >= 3 {
            for k in 1..m - 1 {
                let ddx = xs[k + 1] - 2.0 * xs[k] + xs[k - 1];
                let ddz = zs[k + 1] - 2.0 * zs[k] + zs[k - 1];
                reg += ddx * ddx + 0.25 * ddz * ddz;
            }
            reg *= 0.03 / (m - 2) as f64;
            // Of the knots as seen, not as far as they are: growing the clip about the eye draws
            // the same, and would otherwise smooth it by drawing it nearer.
            if let Some((start, gauge)) = &gauge
                && let Some(depth) = gauge.depth(params)
            {
                reg *= (start / depth) * (start / depth);
            }
        }
        let n = targets.len().max(1) as f64;
        (
            total_loss / n + reg,
            SilhouetteReport {
                frames: targets.len(),
                mean_iou: round4(s_iou / n),
                min_iou: round4(if min_iou.is_finite() { min_iou } else { 0.0 }),
                worst_frame: worst,
                mean_precision: round4(s_p / n),
                mean_recall: round4(s_r / n),
                mean_chamfer: round4(s_ch / n),
                mean_centroid_off: round4(s_c / n),
            },
        )
    };

    let (mut best_loss, before) = eval_loss(&init);
    let start_loss = best_loss;
    let mut best_p = init.clone();
    let mut best_report = before.clone();

    let dim = best_p.len();
    let mut steps = vec![0.0; dim];
    let mut min_steps = vec![0.0; dim];
    steps[0] = 0.16;
    min_steps[0] = 0.004;
    steps[1] = 0.24;
    min_steps[1] = 0.008;
    for k in 0..m {
        steps[2 + k] = 0.22;
        min_steps[2 + k] = 0.004;
        steps[2 + m + k] = 0.45;
        min_steps[2 + m + k] = 0.015;
        steps[2 + 2 * m + k] = 16.0;
        min_steps[2 + 2 * m + k] = 1.0;
    }

    let clamp_vec = |p: &mut [f64]| {
        p[0] = p[0].clamp(-4.0, 4.0);
        p[1] = p[1].clamp(0.05, 20.0);
        for k in 0..m {
            p[2 + k] = p[2 + k].clamp(-5.0, 5.0);
            p[2 + m + k] = p[2 + m + k].clamp(0.2, 45.0);
            p[2 + 2 * m + k] = p[2 + 2 * m + k].clamp(-360.0, 360.0);
        }
    };

    // A certified gauge keeps one drawing of the budget for the pose it holds.
    let budget = max_evals.max(40) - usize::from(gauge.is_some());
    while evaluations.get() < budget {
        let prev = best_p.clone();
        let mut improved = false;
        for axis in 0..dim {
            if evaluations.get() >= budget || steps[axis] < min_steps[axis] {
                continue;
            }
            for dir in [1.0f64, -1.0f64] {
                if evaluations.get() >= budget {
                    break;
                }
                let mut cand = best_p.clone();
                if axis == 1 {
                    cand[1] *= (1.0 + dir * steps[1]).max(0.1);
                } else {
                    cand[axis] += dir * steps[axis];
                }
                clamp_vec(&mut cand);
                let (loss, rep) = eval_loss(&cand);
                if loss + 1e-6 < best_loss {
                    best_loss = loss;
                    best_p = cand;
                    best_report = rep;
                    improved = true;
                    break;
                }
            }
        }
        if improved && evaluations.get() < budget {
            let mut ext = best_p.clone();
            for axis in 0..dim {
                ext[axis] += 0.75 * (best_p[axis] - prev[axis]);
            }
            clamp_vec(&mut ext);
            let (loss, rep) = eval_loss(&ext);
            if loss + 1e-6 < best_loss {
                best_loss = loss;
                best_p = ext;
                best_report = rep;
            }
        } else {
            let mut any_active = false;
            for axis in 0..dim {
                steps[axis] *= 0.5;
                if steps[axis] >= min_steps[axis] {
                    any_active = true;
                }
            }
            if !any_active || best_loss < 0.025 {
                break;
            }
        }
    }
    // The pose found, at the depths the clip was placed at: drawn once more to be sure it draws
    // the same, as it does unless a clip it passes behind sees its depth. The same is up to the
    // rounding of the raster, which moves a pixel of thousands here and there: within a
    // hundredth of the fit's own loss, and never worse than where the fit started.
    if let Some((_, gauge)) = &gauge
        && let Some(held) = gauge.held(&init, &best_p)
        && held != best_p
    {
        let mut kept = held.clone();
        clamp_vec(&mut kept);
        if kept == held {
            let (loss, rep) = eval_loss(&held);
            if loss <= (best_loss * 1.01 + 1e-9).min(start_loss) {
                best_p = held;
                best_report = rep;
            }
        }
    }

    let y = round4(best_p[0]);
    let sc_val = round4(best_p[1]);
    let mut knot_poses = Vec::with_capacity(m);
    let mut x_keys = Vec::with_capacity(m);
    let mut z_keys = Vec::with_capacity(m);
    let mut r_keys = Vec::with_capacity(m);
    for k in 0..m {
        let f = knot_frames[k];
        let kx = round4(best_p[2 + k]);
        let kz = round4(best_p[2 + m + k]);
        let kr = round4(best_p[2 + 2 * m + k]);
        knot_poses.push((f, kx, kz, kr));
        x_keys.push((f, kx));
        z_keys.push((f, kz));
        r_keys.push((f, kr));
    }
    let script = format!(
        "set {clip_id} x={} y={y} z={} scale={sc_val} rotate_y={}",
        format_key_pairs(&x_keys),
        format_key_pairs(&z_keys),
        format_key_pairs(&r_keys),
    );
    Ok(FitTrackResult {
        clip: clip_id.to_owned(),
        knots: m,
        before,
        after: best_report,
        y,
        scale: sc_val,
        knot_poses,
        script,
        evaluations: evaluations.get(),
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

/// Dynamic Bilevel spline trajectory fitting reading target matte frames from `matte_path`.
pub fn fit_proxy_track_video(
    project: &Project,
    sequence: Option<&str>,
    clip_id: &str,
    matte_path: &Path,
    rate: u32,
    num_knots: usize,
    sample_frames: usize,
) -> Result<FitTrackResult> {
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let scale = (FIT_HEIGHT / f64::from(seq.height.max(1))).min(1.0);
    let comp = Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            sequence: Some(seq.id.to_string()),
            pass: Pass::Ids,
            hard_edges: true,
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        },
    )?;
    let probe = comp.frame(Time::ZERO, scale);
    let size = (probe.width, probe.height);
    let ends = seq.duration();
    let mut all: Vec<(Time, BinaryMask)> = Vec::new();
    gauge_media::media::index::small_grey_frames(
        matte_path,
        rate.max(1),
        size,
        |seconds, grey| {
            if let Some(at) = Time::from_seconds(seconds).filter(|at| *at < ends) {
                all.push((
                    at,
                    BinaryMask::from_grey(size.0 as usize, size.1 as usize, grey, 128),
                ));
            }
        },
    )?;
    if all.len() < 2 {
        return Err(EngineError::msg(format!(
            "`{}` has fewer than 2 frames within sequence `{}`",
            matte_path.display(),
            seq.id
        )));
    }
    let take_k = sample_frames.clamp(2, all.len());
    let chosen: Vec<(Time, BinaryMask)> = if take_k >= all.len() {
        all
    } else {
        (0..take_k)
            .map(|i| {
                let idx = i * (all.len() - 1) / (take_k - 1);
                all[idx].clone()
            })
            .collect()
    };
    fit_proxy_track_masks(project, sequence, clip_id, &chosen, num_knots, scale, 220)
}

// ------------------------------------------------------------------ Zero-Model Horizon, Matte & AutoBlock

/// Projective horizon & implied camera tilt estimated directly from an RGB(A) frame via
/// structure-tensor receding-line duality in $\mathbb{P}^{2*}$ with zero external ML models.
#[derive(Clone, Debug, PartialEq)]
pub struct HorizonEstimate {
    /// Normalized vertical image coordinate of the horizon (`0.0` top .. `1.0` bottom).
    pub v: f64,
    /// Implied Gauge camera tilt in degrees (`+` pitches up, moving horizon below `0.5`).
    pub tilt_deg: f64,
    /// Confidence in `0.0..=1.0` based on vanishing-pair agreement around the Huber mode.
    pub confidence: f64,
    /// Number of oblique receding-line pairs contributing votes.
    pub pairs: usize,
    /// Suggested ground plane height (`groundY`) for [`lift_ground_track`].
    pub suggested_ground_y: f64,
}

/// Estimate the projective horizon line and implied Gauge camera tilt from an RGBA frame using
/// Scharr 2D structure-tensor edgelets and robust $\mathbb{P}^{2*}$ vanishing-line voting.
pub fn estimate_horizon_from_rgba(
    width: usize,
    height: usize,
    rgba: &[u8],
    fov_deg: f64,
) -> HorizonEstimate {
    let fallback = HorizonEstimate {
        v: 0.5,
        tilt_deg: 0.0,
        confidence: 0.0,
        pairs: 0,
        suggested_ground_y: 0.55,
    };
    if width < 12 || height < 12 || rgba.len() < width * height * 4 {
        return fallback;
    }

    // 1. Convert RGBA to luma [0, 1].
    let mut luma = vec![0.0f64; width * height];
    for (dst, px) in luma.iter_mut().zip(rgba.as_chunks::<4>().0.iter()) {
        *dst = (0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]))
            / 255.0;
    }

    // 2. Rotation-isotropic 3x3 Scharr gradients.
    let mut gx = vec![0.0f64; width * height];
    let mut gy = vec![0.0f64; width * height];
    for y in 1..height - 1 {
        let rm = (y - 1) * width;
        let r0 = y * width;
        let rp = (y + 1) * width;
        for x in 1..width - 1 {
            let xm = x - 1;
            let xp = x + 1;
            gx[r0 + x] = (-3.0 * luma[rm + xm] + 3.0 * luma[rm + xp] - 10.0 * luma[r0 + xm]
                + 10.0 * luma[r0 + xp]
                - 3.0 * luma[rp + xm]
                + 3.0 * luma[rp + xp])
                / 32.0;
            gy[r0 + x] = (-3.0 * luma[rm + xm] - 10.0 * luma[rm + x] - 3.0 * luma[rm + xp]
                + 3.0 * luma[rp + xm]
                + 10.0 * luma[rp + x]
                + 3.0 * luma[rp + xp])
                / 32.0;
        }
    }

    // 3. 5x5 structure-tensor edgelets, spatially cell-deduplicated into left/right receding bundles.
    #[derive(Clone, Copy)]
    struct Edgelet {
        nx: f64,
        ny: f64,
        c: f64, // nx * x + ny * y + c = 0 in pixel space
        score: f64,
        cell: usize,
    }

    let step = (width.min(height) / 64).clamp(2, 5);
    let cell_sz = (width.min(height) / 20).max(4);
    let cells_x = width / cell_sz + 1;

    let mut left_raw = Vec::new();
    let mut right_raw = Vec::new();
    for y in (3..height - 3).step_by(step) {
        for x in (3..width - 3).step_by(step) {
            let (mut jxx, mut jxy, mut jyy) = (0.0, 0.0, 0.0);
            for dy in -2isize..=2 {
                let row = ((y as isize + dy) as usize) * width;
                for dx in -2isize..=2 {
                    let idx = row + (x as isize + dx) as usize;
                    let ix = gx[idx];
                    let iy = gy[idx];
                    jxx += ix * ix;
                    jxy += ix * iy;
                    jyy += iy * iy;
                }
            }
            let tr = jxx + jyy;
            let diff = jxx - jyy;
            let disc = (diff * diff + 4.0 * jxy * jxy).sqrt();
            let lam1 = 0.5 * (tr + disc);
            let lam2 = 0.5 * (tr - disc).max(0.0);
            if lam1 < 0.0025 {
                continue;
            }
            let coh = (lam1 - lam2) / (lam1 + lam2 + 1e-12);
            if coh < 0.65 {
                continue;
            }
            let theta = 0.5 * (2.0 * jxy).atan2(diff);
            let (mut nx, mut ny) = (theta.cos(), theta.sin());
            if ny < 0.0 {
                nx = -nx;
                ny = -ny;
            }
            // Keep oblique perspective lines (exclude near-vertical & near-horizontal).
            if nx.abs() < 0.14 || ny < 0.14 || nx.abs() > 0.97 {
                continue;
            }
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            let e = Edgelet {
                nx,
                ny,
                c: -(nx * px + ny * py),
                score: lam1.sqrt() * coh,
                cell: (y / cell_sz) * cells_x + (x / cell_sz),
            };
            if nx > 0.0 {
                left_raw.push(e);
            } else {
                right_raw.push(e);
            }
        }
    }

    let select_bundle = |mut raw: Vec<Edgelet>| -> Vec<Edgelet> {
        raw.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut seen = std::collections::HashSet::new();
        let mut kept = Vec::with_capacity(72);
        for e in raw {
            if seen.insert(e.cell) {
                kept.push(e);
                if kept.len() >= 72 {
                    break;
                }
            }
        }
        kept
    };
    let left = select_bundle(left_raw);
    let right = select_bundle(right_raw);
    if left.is_empty() || right.is_empty() {
        return fallback;
    }

    // 4. Pairwise projective intersections v = l_i x l_j in P^2.
    let w_f = width as f64;
    let h_f = height as f64;
    let mut votes: Vec<(f64, f64)> = Vec::with_capacity(left.len() * right.len());
    let mut total_w = 0.0;
    for a in &left {
        for b in &right {
            let vz = a.nx * b.ny - a.ny * b.nx;
            if vz.abs() < 0.18 {
                continue;
            }
            let vx = a.ny * b.c - a.c * b.ny;
            let vy = a.c * b.nx - a.nx * b.c;
            let x_n = (vx / vz) / w_f;
            let y_n = (vy / vz) / h_f;
            if !(0.05..=0.95).contains(&y_n) || !(-0.5..=1.5).contains(&x_n) {
                continue;
            }
            let wt = a.score * b.score * vz.abs();
            votes.push((y_n, wt));
            total_w += wt;
        }
    }
    if votes.len() < 6 || total_w <= 1e-12 {
        return fallback;
    }

    // 5. Smooth Gaussian Parzen KDE mode over y in [0.05, 0.95], refined with 4-iter Huber M-estimator.
    let mut best_y = 0.5;
    let mut best_density = -1.0;
    let inv_2sig2 = 1.0 / (2.0 * 0.025 * 0.025);
    for bin in 5..=95 {
        let y_cand = bin as f64 / 100.0;
        let mut dens = 0.0;
        for &(yv, wt) in &votes {
            let d = yv - y_cand;
            dens += wt * (-d * d * inv_2sig2).exp();
        }
        if dens > best_density {
            best_density = dens;
            best_y = y_cand;
        }
    }
    let delta = 0.04;
    let mut v_h = best_y;
    for _ in 0..4 {
        let (mut num, mut den) = (0.0, 0.0);
        for &(yv, wt) in &votes {
            let r = (yv - v_h).abs();
            if r > 0.16 {
                continue;
            }
            let huber = if r <= delta { 1.0 } else { delta / r };
            let eff = wt * huber;
            num += eff * yv;
            den += eff;
        }
        if den > 1e-12 {
            v_h = (num / den).clamp(0.05, 0.95);
        }
    }

    let inlier_w: f64 = votes
        .iter()
        .filter(|&&(yv, _)| (yv - v_h).abs() <= 0.06)
        .map(|&(_, wt)| wt)
        .sum();
    let count_factor = (votes.len() as f64 / 24.0).min(1.0);
    let confidence = ((inlier_w / total_w) * count_factor).clamp(0.0, 1.0);
    if confidence < 0.12 {
        return HorizonEstimate {
            v: 0.5,
            tilt_deg: 0.0,
            confidence: round4(confidence),
            pairs: votes.len(),
            suggested_ground_y: 0.55,
        };
    }

    let fov = fov_deg.clamp(5.0, 170.0).to_radians();
    let tilt_deg = (2.0 * (v_h - 0.5) * (0.5 * fov).tan()).atan().to_degrees();
    HorizonEstimate {
        v: round4(v_h),
        tilt_deg: round4(tilt_deg),
        confidence: round4(confidence),
        pairs: votes.len(),
        suggested_ground_y: 0.55,
    }
}

/// Estimate the projective horizon line of a sequence's frame at `at` with zero external ML models.
pub fn estimate_sequence_horizon(
    project: &Project,
    sequence: Option<&str>,
    at: Time,
) -> Result<HorizonEstimate> {
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let scale = (320.0 / f64::from(seq.width.max(1))).min(1.0);
    let comp = Compositor::new(
        project,
        Catalog::builtin(),
        &ComposeOptions {
            sequence: Some(seq.id.to_string()),
            ..ComposeOptions::default()
        },
    )?;
    let frame = comp.frame(at, scale);
    let fov = active_camera_clip(seq, at).map_or(gauge_geom::place::Camera::RESTING_FOV, |c| {
        static_num(
            c,
            "fov",
            c.time_at(at),
            gauge_geom::place::Camera::RESTING_FOV,
        )
    });
    Ok(estimate_horizon_from_rgba(
        frame.width as usize,
        frame.height as usize,
        &frame.rgba,
        fov,
    ))
}

/// Exact scanline even-odd rasterization of a normalized closed polygon (`[x, y] in 0..=1`) into a
/// [`BinaryMask`] of dimensions `(width, height)`.
pub fn rasterize_outline_mask(width: usize, height: usize, outline: &[[f64; 2]]) -> BinaryMask {
    let mut fg = vec![false; width * height];
    let n = outline.len();
    if n < 3 || width == 0 || height == 0 {
        return BinaryMask { width, height, fg };
    }
    let wf = width as f64;
    let hf = height as f64;
    let mut xs = Vec::with_capacity(n);
    for row in 0..height {
        let py = (row as f64 + 0.5) / hf;
        xs.clear();
        for i in 0..n {
            let a = outline[i];
            let b = outline[(i + 1) % n];
            let (y0, y1) = (a[1], b[1]);
            if (y0 <= py && y1 > py) || (y1 <= py && y0 > py) {
                let t = (py - y0) / (y1 - y0);
                xs.push(a[0] + t * (b[0] - a[0]));
            }
        }
        if xs.len() < 2 {
            continue;
        }
        xs.sort_by(f64::total_cmp);
        let base = row * width;
        for pair in xs.as_chunks::<2>().0 {
            let x_lo = (pair[0] * wf - 0.5).ceil().max(0.0) as usize;
            let x_hi = ((pair[1] * wf - 0.5).floor() + 1.0).clamp(0.0, wf) as usize;
            for col in x_lo..x_hi.min(width) {
                fg[base + col] = true;
            }
        }
    }
    BinaryMask { width, height, fg }
}

/// Extract per-frame foot-contact [`TrackObservation`]s (`u`, `v`, `height_share`) from zero-model
/// tracked object outlines (`gauge_track::follow_object`).
pub fn observations_from_outlines(
    first_frame: i64,
    outlines: &[Vec<[f64; 2]>],
) -> Vec<TrackObservation> {
    let mut out = Vec::with_capacity(outlines.len());
    for (idx, poly) in outlines.iter().enumerate() {
        if poly.len() < 3 {
            continue;
        }
        let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut y_min, mut y_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for &[x, y] in poly {
            x_min = x_min.min(x);
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
        let span_y = (y_max - y_min).clamp(0.03, 0.95);
        // Bottom 15% vertex band approximates the actual foot/wheel contact X.
        let band = y_max - 0.15 * span_y;
        let (mut sum_x, mut cnt) = (0.0, 0usize);
        for &[x, y] in poly {
            if y >= band {
                sum_x += x;
                cnt += 1;
            }
        }
        let u = if cnt > 0 {
            (sum_x / cnt as f64).clamp(0.0, 1.0)
        } else {
            (0.5 * (x_min + x_max)).clamp(0.0, 1.0)
        };
        out.push(TrackObservation {
            frame: first_frame + idx as i64,
            u,
            v: y_max.clamp(0.0, 1.0),
            height_share: Some(span_y),
        });
    }
    out
}

/// Write a sequence of binary silhouette masks as a crisp greyscale H.264 matte video (`0` / `255`).
pub fn write_grey_masks_video(masks: &[BinaryMask], fps: u32, out_path: &Path) -> Result<()> {
    use std::io::Write as _;
    use std::process::Stdio;

    let Some(first) = masks.first() else {
        return Err(EngineError::msg(
            "write_grey_masks_video requires at least one mask",
        ));
    };
    let size = (
        (first.width as u32).max(2) & !1,
        (first.height as u32).max(2) & !1,
    );
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let video_args = gauge_render::encoder::software_encode_args(
        gauge_render::resolved_software_encoder(gauge_render::encoder::VideoCodec::H264),
        18,
        "veryfast",
    );
    let mut cmd = gauge_media::process::ffmpeg::hidden_command(
        gauge_media::process::ffmpeg::resolve_ffmpeg_bin(),
    );
    cmd.args([
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        &format!("{}x{}", size.0, size.1),
        "-r",
        &fps.max(1).to_string(),
        "-i",
        "-",
    ])
    .args(&video_args)
    .args(["-pix_fmt", "yuv420p"])
    .arg(out_path)
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());
    let mut child = gauge_sidecar::Sidecar::start_uncancellable(&mut cmd)?;
    let stderr_handle = gauge_media::process::sidecar::drain_stderr(child.stderr.take());
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| EngineError::msg("ffmpeg stdin unavailable for matte video"))?;
    let mut buf = vec![0u8; size.0 as usize * size.1 as usize];
    for mask in masks {
        let m_resized;
        let src = if mask.width != size.0 as usize || mask.height != size.1 as usize {
            m_resized = resize_binary_mask(mask, size.0 as usize, size.1 as usize);
            &m_resized
        } else {
            mask
        };
        for (dst, &fg) in buf.iter_mut().zip(&src.fg) {
            *dst = if fg { 255 } else { 0 };
        }
        stdin.write_all(&buf)?;
    }
    drop(stdin);
    let status = child.wait()?;
    let msg = stderr_handle.join().unwrap_or_default();
    if !status.success() {
        return Err(EngineError::msg(format!(
            "ffmpeg failed writing matte video `{}`: {}",
            out_path.display(),
            msg.trim()
        )));
    }
    Ok(())
}

/// Parameters for one-shot zero-model fitting of an authored proxy to a reference ([`auto_block_proxy`]).
pub struct AutoBlockSpec<'a> {
    /// Target coarse 3D atomic seed kind (`"box"`, `"sphere"`, `"tube"`, `"grid"`, or `"line"`).
    pub kind: &'a str,
    /// Clip ID to assign to the emitted proxy clip.
    pub clip_id: &'a str,
    /// Zero-model object segmentation hints (`box`, `inside`, `outside`) on the first frame.
    pub hints: gauge_track::Hints,
    /// Start and end range in sequence time.
    pub from: Time,
    pub to: Time,
    /// Optional explicit ground plane height (`None` uses horizon-suggested `groundY`).
    pub ground_y: Option<f64>,
    /// Anisotropic bundle-adjustment smoothness weight for 2D->3D lifting.
    pub smooth: f64,
    /// Control knot count for multi-knot Bilevel silhouette refinement (`2..=6`).
    pub knots: usize,
    /// Whether to run dynamic Bilevel silhouette refinement after lifting.
    pub refine: bool,
    /// Whether to prepend a 1-line `kind=box` background enclosure to the generated script.
    pub add_room: bool,
    /// Optional output path to write the zero-model tracked `matte.mp4`.
    pub matte_out: Option<&'a Path>,
    /// Optional output path to write the epistemic `trust.mp4`.
    pub trust_out: Option<&'a Path>,
}

/// Result of one-shot zero-model fitting of an authored proxy to a reference ([`auto_block_proxy`]).
#[derive(Clone, Debug, PartialEq)]
pub struct AutoBlockReport {
    pub clip: String,
    pub kind: String,
    pub tracked_frames: usize,
    pub recoveries: usize,
    pub lost_at: Option<i64>,
    pub horizon: HorizonEstimate,
    pub lift: LiftResult,
    pub fit: Option<FitTrackResult>,
    pub trust: Option<TrustReport>,
    pub elapsed_ms: u64,
    /// Ready-to-execute Gauge edit script creating the track, proxy clip, and 3D trajectory.
    pub script: String,
}

const REACQ_HIST_BINS: usize = 8;
const REACQ_HIST_LEN: usize = REACQ_HIST_BINS * REACQ_HIST_BINS * REACQ_HIST_BINS;
const MAX_TRACK_RECOVERIES: usize = 3;

fn outline_bbox(poly: &[[f64; 2]]) -> Option<[f64; 4]> {
    if poly.is_empty() {
        return None;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (1.0f64, 1.0f64, 0.0f64, 0.0f64);
    for &[x, y] in poly {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let x0 = x0.clamp(0.0, 1.0);
    let y0 = y0.clamp(0.0, 1.0);
    let x1 = x1.clamp(0.0, 1.0);
    let y1 = y1.clamp(0.0, 1.0);
    (x1 > x0 + 1e-4 && y1 > y0 + 1e-4).then_some([x0, y0, x1, y1])
}

fn point_in_poly(poly: &[[f64; 2]], px: f64, py: f64) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (poly[i][0], poly[i][1]);
        let (xj, yj) = (poly[j][0], poly[j][1]);
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn rgb_histogram_in_poly(
    w: usize,
    h: usize,
    rgba: &[u8],
    poly: &[[f64; 2]],
    bbox: [f64; 4],
) -> [f64; REACQ_HIST_LEN] {
    let mut hist = [0.0f64; REACQ_HIST_LEN];
    let x0 = ((bbox[0] * w as f64).floor().max(0.0) as usize).min(w);
    let y0 = ((bbox[1] * h as f64).floor().max(0.0) as usize).min(h);
    let x1 = ((bbox[2] * w as f64).ceil().max(0.0) as usize).min(w);
    let y1 = ((bbox[3] * h as f64).ceil().max(0.0) as usize).min(h);
    let mut total = 0.0f64;
    let step = ((x1.saturating_sub(x0)).max(y1.saturating_sub(y0)) / 48).max(1);
    for y in (y0..y1).step_by(step) {
        let ny = (y as f64 + 0.5) / h.max(1) as f64;
        for x in (x0..x1).step_by(step) {
            let nx = (x as f64 + 0.5) / w.max(1) as f64;
            if !point_in_poly(poly, nx, ny) {
                continue;
            }
            let at = (y * w + x) * 4;
            if at + 3 >= rgba.len() {
                continue;
            }
            let r = (rgba[at] as usize * REACQ_HIST_BINS) >> 8;
            let g = (rgba[at + 1] as usize * REACQ_HIST_BINS) >> 8;
            let b = (rgba[at + 2] as usize * REACQ_HIST_BINS) >> 8;
            hist[(r * REACQ_HIST_BINS + g) * REACQ_HIST_BINS + b] += 1.0;
            total += 1.0;
        }
    }
    if total > 0.0 {
        let inv = 1.0 / total;
        for v in &mut hist {
            *v *= inv;
        }
        hist
    } else {
        rgb_histogram_in_box(w, h, rgba, bbox)
    }
}

fn rgb_histogram_in_box(w: usize, h: usize, rgba: &[u8], bbox: [f64; 4]) -> [f64; REACQ_HIST_LEN] {
    let mut hist = [0.0f64; REACQ_HIST_LEN];
    let x0 = ((bbox[0] * w as f64).floor().max(0.0) as usize).min(w);
    let y0 = ((bbox[1] * h as f64).floor().max(0.0) as usize).min(h);
    let x1 = ((bbox[2] * w as f64).ceil().max(0.0) as usize).min(w);
    let y1 = ((bbox[3] * h as f64).ceil().max(0.0) as usize).min(h);
    let mut total = 0.0f64;
    let step = ((x1.saturating_sub(x0)).max(y1.saturating_sub(y0)) / 48).max(1);
    for y in (y0..y1).step_by(step) {
        for x in (x0..x1).step_by(step) {
            let at = (y * w + x) * 4;
            if at + 3 >= rgba.len() {
                continue;
            }
            let r = (rgba[at] as usize * REACQ_HIST_BINS) >> 8;
            let g = (rgba[at + 1] as usize * REACQ_HIST_BINS) >> 8;
            let b = (rgba[at + 2] as usize * REACQ_HIST_BINS) >> 8;
            hist[(r * REACQ_HIST_BINS + g) * REACQ_HIST_BINS + b] += 1.0;
            total += 1.0;
        }
    }
    if total > 0.0 {
        let inv = 1.0 / total;
        for v in &mut hist {
            *v *= inv;
        }
    }
    hist
}

fn bhattacharyya(p: &[f64; REACQ_HIST_LEN], q: &[f64; REACQ_HIST_LEN]) -> f64 {
    p.iter().zip(q).map(|(&a, &b)| (a * b).sqrt()).sum()
}

fn interpolate_outline(a: &[[f64; 2]], b: &[[f64; 2]], t: f64) -> Vec<[f64; 2]> {
    if a.len() == b.len() {
        a.iter()
            .zip(b)
            .map(|(p, q)| [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t])
            .collect()
    } else if t < 0.5 {
        a.to_vec()
    } else {
        b.to_vec()
    }
}

/// Track an object across `decoded` frames via zero-model GrabCut + SnapCut, automatically
/// re-acquiring across temporary shadow/occlusion dropouts using constant-velocity prediction
/// and Bhattacharyya color-histogram matching on the probability simplex.
pub(crate) fn follow_with_recovery(
    decoded: &[(usize, usize, Vec<u8>)],
    hints: &gauge_track::Hints,
) -> (gauge_track::FollowedObject, usize) {
    let frame_count = decoded.len();
    let mut followed =
        gauge_track::follow_object(frame_count, hints, |idx| decoded.get(idx).cloned());
    if followed.outlines.is_empty() || followed.outlines.len() >= frame_count {
        return (followed, 0);
    }

    let Some(first_box) = outline_bbox(&followed.outlines[0]) else {
        return (followed, 0);
    };
    let (aw, ah, anchor_rgba) = &decoded[0];
    let mut anchor_hist =
        rgb_histogram_in_poly(*aw, *ah, anchor_rgba, &followed.outlines[0], first_box);

    let mut recoveries = 0usize;
    while followed.outlines.len() < frame_count && recoveries < MAX_TRACK_RECOVERIES {
        // Optical-flow trackers often emit 1-2 corrupted silhouettes on the first occluded frame(s)
        // right before losing track. Rewind up to 2 tail frames whose appearance collapsed away
        // from the verified subject anchor so we re-acquire using clean appearance + geometry.
        let mut rewound = 0usize;
        while followed.outlines.len() > 1 && rewound < 2 {
            let idx = followed.outlines.len() - 1;
            let Some(b) = outline_bbox(&followed.outlines[idx]) else {
                followed.outlines.pop();
                followed.soft.pop();
                followed.areas.pop();
                rewound += 1;
                continue;
            };
            let (tw, th, trgba) = &decoded[idx];
            let thist = rgb_histogram_in_poly(*tw, *th, trgba, &followed.outlines[idx], b);
            if bhattacharyya(&anchor_hist, &thist) < 0.58 {
                followed.outlines.pop();
                followed.soft.pop();
                followed.areas.pop();
                rewound += 1;
            } else {
                break;
            }
        }
        if rewound > 0 {
            followed.lost_at = Some(followed.outlines.len());
        }

        let t_last = followed.outlines.len() - 1;
        let Some(last_box) = outline_bbox(&followed.outlines[t_last]) else {
            break;
        };
        let bw = (last_box[2] - last_box[0]).max(0.04);
        let bh = (last_box[3] - last_box[1]).max(0.04);
        let cx = 0.5 * (last_box[0] + last_box[2]);
        let cy = 0.5 * (last_box[1] + last_box[3]);

        // Linear velocity estimate from up to the last 4 valid frames.
        let (vx, vy) = if t_last >= 1 {
            let back = t_last.min(3);
            if let Some(prev_box) = outline_bbox(&followed.outlines[t_last - back]) {
                let pcx = 0.5 * (prev_box[0] + prev_box[2]);
                let pcy = 0.5 * (prev_box[1] + prev_box[3]);
                ((cx - pcx) / back as f64, (cy - pcy) / back as f64)
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };

        let (rw, rh, ref_rgba) = &decoded[t_last];
        let ref_hist =
            rgb_histogram_in_poly(*rw, *rh, ref_rgba, &followed.outlines[t_last], last_box);
        // Estimate surrounding background ring histogram on `t_last` so empty occluded road
        // patches cannot false-match via discriminative foreground-vs-background margin.
        let ring_box = [
            (last_box[0] - 0.35 * bw).clamp(0.0, 1.0),
            (last_box[1] - 0.35 * bh).clamp(0.0, 1.0),
            (last_box[2] + 0.35 * bw).clamp(0.0, 1.0),
            (last_box[3] + 0.35 * bh).clamp(0.0, 1.0),
        ];
        let bg_hist = {
            let mut h_bg = [0.0f64; REACQ_HIST_LEN];
            let rx0 = ((ring_box[0] * *rw as f64).floor().max(0.0) as usize).min(*rw);
            let ry0 = ((ring_box[1] * *rh as f64).floor().max(0.0) as usize).min(*rh);
            let rx1 = ((ring_box[2] * *rw as f64).ceil().max(0.0) as usize).min(*rw);
            let ry1 = ((ring_box[3] * *rh as f64).ceil().max(0.0) as usize).min(*rh);
            let mut tot = 0.0f64;
            let step = ((rx1.saturating_sub(rx0)).max(ry1.saturating_sub(ry0)) / 48).max(1);
            for y in (ry0..ry1).step_by(step) {
                let ny = (y as f64 + 0.5) / (*rh).max(1) as f64;
                for x in (rx0..rx1).step_by(step) {
                    let nx = (x as f64 + 0.5) / (*rw).max(1) as f64;
                    if nx >= last_box[0]
                        && nx <= last_box[2]
                        && ny >= last_box[1]
                        && ny <= last_box[3]
                    {
                        continue;
                    }
                    let at = (y * *rw + x) * 4;
                    if at + 3 >= ref_rgba.len() {
                        continue;
                    }
                    let r = (ref_rgba[at] as usize * REACQ_HIST_BINS) >> 8;
                    let g = (ref_rgba[at + 1] as usize * REACQ_HIST_BINS) >> 8;
                    let b = (ref_rgba[at + 2] as usize * REACQ_HIST_BINS) >> 8;
                    h_bg[(r * REACQ_HIST_BINS + g) * REACQ_HIST_BINS + b] += 1.0;
                    tot += 1.0;
                }
            }
            if tot > 0.0 {
                let inv = 1.0 / tot;
                for v in &mut h_bg {
                    *v *= inv;
                }
            }
            h_bg
        };

        // Evaluate all candidate gaps (1..=3 frames) and pick the highest-margin re-acquisition
        // so a fully occluded intermediate frame is cleanly stepped over.
        let mut best_candidate: Option<(f64, usize, [f64; 4])> = None;
        for gap in 1..=3usize {
            let t_resume = t_last + gap;
            if t_resume >= frame_count {
                break;
            }
            let (fw, fh, cand_rgba) = &decoded[t_resume];
            let pred_cx = (cx + vx * gap as f64).clamp(0.5 * bw, 1.0 - 0.5 * bw);
            let pred_cy = (cy + vy * gap as f64).clamp(0.5 * bh, 1.0 - 0.5 * bh);
            let step_x = (0.28 * bw).max(0.03);
            let step_y = (0.28 * bh).max(0.03);

            for gy in -2..=2isize {
                for gx in -2..=2isize {
                    let scx = (pred_cx + gx as f64 * step_x).clamp(0.5 * bw, 1.0 - 0.5 * bw);
                    let scy = (pred_cy + gy as f64 * step_y).clamp(0.5 * bh, 1.0 - 0.5 * bh);
                    let cand = [
                        (scx - 0.5 * bw).clamp(0.0, 1.0),
                        (scy - 0.5 * bh).clamp(0.0, 1.0),
                        (scx + 0.5 * bw).clamp(0.0, 1.0),
                        (scy + 0.5 * bh).clamp(0.0, 1.0),
                    ];
                    let chist = rgb_histogram_in_box(*fw, *fh, cand_rgba, cand);
                    let rho_fg = bhattacharyya(&ref_hist, &chist);
                    let rho_bg = bhattacharyya(&bg_hist, &chist);
                    let score = rho_fg - 0.5 * rho_bg;
                    if rho_fg >= 0.52
                        && score >= 0.18
                        && best_candidate
                            .as_ref()
                            .is_none_or(|&(best_s, _, _)| score > best_s)
                    {
                        best_candidate = Some((score, t_resume, cand));
                    }
                }
            }
        }

        let Some((_, t_resume, best_box)) = best_candidate else {
            break;
        };
        let pad_x = 0.14 * bw;
        let pad_y = 0.14 * bh;
        let reseed = gauge_track::Hints {
            bbox: Some([
                (best_box[0] - pad_x).clamp(0.0, 1.0),
                (best_box[1] - pad_y).clamp(0.0, 1.0),
                (best_box[2] + pad_x).clamp(0.0, 1.0),
                (best_box[3] + pad_y).clamp(0.0, 1.0),
            ]),
            ..gauge_track::Hints::default()
        };
        let rem = frame_count - t_resume;
        let seg = gauge_track::follow_object(rem, &reseed, |k| decoded.get(t_resume + k).cloned());
        if seg.outlines.is_empty() {
            break;
        }
        let recovered_seg = Some((t_resume, seg));

        let Some((t_resume, seg)) = recovered_seg else {
            break;
        };
        let bridge_gap = t_resume - t_last;
        if bridge_gap > 1 {
            let prev_outline = followed.outlines[t_last].clone();
            let next_outline = &seg.outlines[0];
            let prev_area = followed.areas.get(t_last).copied().unwrap_or(0.0);
            let next_area = seg.areas.first().copied().unwrap_or(prev_area);
            for k in 1..bridge_gap {
                let alpha = k as f64 / bridge_gap as f64;
                followed
                    .outlines
                    .push(interpolate_outline(&prev_outline, next_outline, alpha));
                followed
                    .areas
                    .push(prev_area + (next_area - prev_area) * alpha);
                if let Some(s) = followed.soft.last().cloned() {
                    followed.soft.push(s);
                }
            }
        }
        followed.outlines.extend(seg.outlines);
        followed.soft.extend(seg.soft);
        followed.areas.extend(seg.areas);
        followed.lost_at = seg.lost_at.map(|i| t_resume + i);
        if let Some(new_box) = outline_bbox(&followed.outlines[t_resume]) {
            let (nw, nh, nrgba) = &decoded[t_resume];
            anchor_hist =
                rgb_histogram_in_poly(*nw, *nh, nrgba, &followed.outlines[t_resume], new_box);
        }
        recoveries += 1;
    }

    (followed, recoveries)
}

fn proxy_kind_defaults(kind: &str) -> (&'static str, [f64; 3], &'static str, Option<&'static str>) {
    match kind.trim().to_ascii_lowercase().as_str() {
        "sphere" => ("sphere", [0.60, 0.60, 0.60], "#888888", None),
        "tube" => ("tube", [0.38, 0.95, 0.38], "#2668b8", None),
        "grid" => ("grid", [1.00, 1.00, 0.05], "#888888", None),
        "line" => ("line", [0.60, 0.05, 0.05], "#888888", None),
        _ => ("box", [0.60, 0.60, 0.60], "#888888", None),
    }
}

fn infer_box_dimensions_from_outlines(
    outlines: &[Vec<[f64; 2]>],
    frame_aspect: f64,
    lift_points: &[LiftedPoint],
    def_h: f64,
) -> Option<[f64; 3]> {
    let mut aspects: Vec<f64> = outlines
        .iter()
        .filter_map(|poly| {
            if poly.len() < 3 {
                return None;
            }
            let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
            for &[x, y] in poly {
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
            let dx = x1 - x0;
            let dy = y1 - y0;
            if dx > 1e-4 && dy > 1e-4 {
                Some((dx * frame_aspect) / dy)
            } else {
                None
            }
        })
        .collect();
    if aspects.is_empty() {
        return None;
    }
    aspects.sort_by(f64::total_cmp);
    let alpha = aspects[aspects.len() / 2].clamp(0.2, 6.0);

    let mut headings: Vec<f64> = lift_points.iter().map(|p| p.rotate_y).collect();
    let theta_rad = if headings.is_empty() {
        0.0
    } else {
        headings.sort_by(f64::total_cmp);
        headings[headings.len() / 2].to_radians()
    };
    let c = theta_rad.cos().abs();
    let s = theta_rad.sin().abs();

    // Closed-form projective silhouette aspect inversion:
    //   projected horizontal span ≈ W |cos θ| + L |sin θ| ≈ α · H.
    // Elongated horizontal objects (α > 1.25) solve with lateral-to-longitudinal ratio γ = 0.55;
    // compact/vertical objects solve isotropically (W = L) without semantic preset tables.
    let (w, l) = if alpha > 1.25 {
        let gamma = 0.55;
        let denom = (gamma * c + s).max(0.35);
        let l = (alpha * def_h / denom).clamp(def_h, def_h * 5.0);
        let w = (gamma * l).clamp(def_h * 0.4, l);
        (w, l)
    } else {
        let denom = (c + s).max(0.7);
        let side = (alpha * def_h / denom).clamp(def_h * 0.25, def_h * 1.5);
        (side, side)
    };
    Some([round4(w), round4(def_h), round4(l)])
}

/// One-shot zero-model pipeline fitting an authored proxy to a reference:
/// 1. Estimates horizon & camera tilt on Frame 0 via structure-tensor $\mathbb{P}^{2*}$ duality.
/// 2. Tracks subject silhouettes across `from..=to` via `gauge_track::follow_object` (zero ML).
/// 3. Optionally rasterizes `matte.mp4` directly from the tracked polygons.
/// 4. Extracts foot contacts and lifts a smooth 3D trajectory via Anisotropic Projective Bundle
///    Adjustment (`lift_ground_track`).
/// 5. Optionally refines the placed `kind=` coarse 3D proxy against the tracked silhouettes via
///    dynamic multi-knot Bilevel optimization (`fit_proxy_track_masks`) and writes `trust.mp4`.
/// 6. Emits a complete ready-to-run Gauge edit script.
pub fn auto_block_proxy(
    project: &Project,
    sequence: Option<&str>,
    spec: &AutoBlockSpec<'_>,
) -> Result<AutoBlockReport> {
    let started = Instant::now();
    let seq = gauge_model::program::program_sequence(project, sequence)?;
    let seq_id = seq.id.as_str();
    let rate = seq.rate;
    let duration = seq.duration();
    let frame_ticks = rate.frame_duration().flicks().max(1);
    let first_f = spec.from.flicks().div_euclid(frame_ticks).max(0);
    let span_f = ((spec.to.flicks() - spec.from.flicks()).div_euclid(frame_ticks))
        .clamp(1, MOST_FRAMES as i64 * 4);
    let frame_count = (span_f + 1) as usize;

    // 1. Decode sequence frames once at analysis resolution (`<= 640px` wide).
    let scale = (640.0 / f64::from(seq.width.max(1))).min(1.0);
    let drawer = gauge_render::still::drawer(project, Some(seq_id))?;
    let mut decoded: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(frame_count);
    for idx in 0..frame_count {
        let at = rate.time_of(first_f + idx as i64);
        let clamped = if at >= duration { spec.to } else { at };
        let fr = drawer.frame(clamped, scale);
        decoded.push((fr.width as usize, fr.height as usize, fr.rgba));
    }
    let Some((fw, fh, first_rgba)) = decoded.first() else {
        return Err(EngineError::msg("auto_block_proxy decoded zero frames"));
    };

    // 2. Estimate projective horizon on Frame 0.
    let fov =
        active_camera_clip(seq, spec.from).map_or(gauge_geom::place::Camera::RESTING_FOV, |c| {
            static_num(
                c,
                "fov",
                c.time_at(spec.from),
                gauge_geom::place::Camera::RESTING_FOV,
            )
        });
    let horizon = estimate_horizon_from_rgba(*fw, *fh, first_rgba, fov);
    let ground_y = spec.ground_y.unwrap_or(horizon.suggested_ground_y);

    // 3. Zero-model GraphCut + GrabCut + Video SnapCut object tracking with Bhattacharyya
    //    appearance + constant-velocity re-acquisition across temporary shadow/occlusion dropouts.
    let (followed, recoveries) = follow_with_recovery(&decoded, &spec.hints);
    if followed.outlines.is_empty() {
        return Err(EngineError::msg(
            "auto_block_proxy could not segment the subject on the first frame; adjust `box` or `inside`/`outside`",
        ));
    }

    // 4. Optional full-size matte video written straight from tracked outlines (zero ML models).
    let fps = sequence_fps(rate);
    let out_size = (seq.width.max(2) & !1, seq.height.max(2) & !1);
    if let Some(matte_path) = spec.matte_out {
        let matte_masks: Vec<BinaryMask> = followed
            .outlines
            .iter()
            .map(|poly| rasterize_outline_mask(out_size.0 as usize, out_size.1 as usize, poly))
            .collect();
        write_grey_masks_video(&matte_masks, fps, matte_path)?;
    }

    // 5. Extract foot contacts and lift 2D -> 3D trajectory via Anisotropic Projective BA.
    let (canonical_kind, [mut def_w, mut def_h, mut def_l], color, anim) =
        proxy_kind_defaults(spec.kind);
    let observations = observations_from_outlines(first_f, &followed.outlines);
    if observations.is_empty() {
        return Err(EngineError::msg(
            "auto_block_proxy found no valid object outlines to lift",
        ));
    }
    let lift = lift_ground_track(
        project,
        Some(seq_id),
        spec.clip_id,
        &observations,
        ground_y,
        spec.smooth,
        def_h,
    )?;
    if canonical_kind == "box"
        && let Some([iw, ih, il]) = infer_box_dimensions_from_outlines(
            &followed.outlines,
            *fw as f64 / (*fh).max(1) as f64,
            &lift.points,
            def_h,
        )
    {
        def_w = iw;
        def_h = ih;
        def_l = il;
    }

    // 6. Build lightweight proxy-only scratch project (camera + new 3D proxy clip) for fast Bilevel
    // refinement and epistemic trust video writing without decoding source video frames.
    let mut scratch = project.clone();
    let clip_id_valid = Id::new(spec.clip_id)
        .map_err(|e| EngineError::msg(format!("invalid clip id `{}`: {e}", spec.clip_id)))?;
    let clip_start = rate.time_of(first_f);
    let clip_dur = rate.time_of(followed.outlines.len().max(1) as i64);
    let init_scale = (lift.estimated_height / def_h.max(0.05)).clamp(0.15, 6.0);

    let mut proxy_clip = Clip::new(
        clip_id_valid,
        Content::Generator {
            fx: Id::new("mesh").expect("valid id"),
            version: 1,
            params: {
                let mut p = std::collections::BTreeMap::new();
                p.insert(
                    "kind".to_owned(),
                    Param::Static(Value::Text(canonical_kind.to_owned())),
                );
                p.insert("width".to_owned(), Param::Static(Value::Number(def_w)));
                p.insert("height".to_owned(), Param::Static(Value::Number(def_h)));
                p.insert("length".to_owned(), Param::Static(Value::Number(def_l)));
                p.insert(
                    "color".to_owned(),
                    Param::Static(Value::Text(color.to_owned())),
                );
                if let Some(a) = anim {
                    p.insert(
                        "animation".to_owned(),
                        Param::Static(Value::Text(a.to_owned())),
                    );
                }
                p
            },
        },
        clip_start,
        clip_dur,
    );
    let lift_times: Vec<Time> = lift.points.iter().map(|p| rate.time_of(p.frame)).collect();
    let lift_xs: Vec<f64> = lift.points.iter().map(|p| p.x).collect();
    let lift_zs: Vec<f64> = lift.points.iter().map(|p| p.z).collect();
    let lift_rots: Vec<f64> = lift.points.iter().map(|p| p.rotate_y).collect();
    let lift_y = lift.points.first().map_or(ground_y - 0.5 * def_h, |p| p.y);
    let x_param = Param::Animated(
        lift_times
            .iter()
            .zip(&lift_xs)
            .map(|(&t, &v)| Keyframe {
                at: proxy_clip.time_at(t),
                value: Value::Number(v),
                interp: Interp::Linear,
            })
            .collect(),
    );
    let z_param = Param::Animated(
        lift_times
            .iter()
            .zip(&lift_zs)
            .map(|(&t, &v)| Keyframe {
                at: proxy_clip.time_at(t),
                value: Value::Number(v),
                interp: Interp::Linear,
            })
            .collect(),
    );
    let r_param = Param::Animated(
        lift_times
            .iter()
            .zip(&lift_rots)
            .map(|(&t, &v)| Keyframe {
                at: proxy_clip.time_at(t),
                value: Value::Number(v),
                interp: Interp::Linear,
            })
            .collect(),
    );
    proxy_clip.props.insert("x".to_owned(), x_param);
    proxy_clip
        .props
        .insert("y".to_owned(), Param::Static(Value::Number(lift_y)));
    proxy_clip.props.insert("z".to_owned(), z_param);
    proxy_clip
        .props
        .insert("scale".to_owned(), Param::Static(Value::Number(init_scale)));
    proxy_clip.props.insert("rotate_y".to_owned(), r_param);

    if let Some(sseq) = scratch.sequences.iter_mut().find(|s| s.id == seq_id) {
        // Keep only camera clips so Bilevel ID rendering never decodes 2D source footage.
        for track in &mut sseq.tracks {
            track
                .clips
                .retain(|c| matches!(&c.content, Content::Generator { fx, .. } if fx == "camera"));
        }
        sseq.tracks.retain(|t| !t.clips.is_empty());
        let mut ptrack = Track::new(
            Id::new("__V_autoblock").expect("valid id"),
            TrackKind::Video,
        );
        ptrack.clips.push(proxy_clip);
        sseq.tracks.push(ptrack);
    }

    // 7. Optional multi-knot Bilevel silhouette refinement directly against tracked outlines.
    let fit_scale = (FIT_HEIGHT / f64::from(seq.height.max(1))).min(1.0);
    let fit_w = ((f64::from(seq.width.max(1)) * fit_scale).round() as usize).max(2);
    let fit_h = ((f64::from(seq.height.max(1)) * fit_scale).round() as usize).max(2);
    let all_fit_masks: Vec<(Time, BinaryMask)> = followed
        .outlines
        .iter()
        .enumerate()
        .map(|(idx, poly)| {
            (
                rate.time_of(first_f + idx as i64),
                rasterize_outline_mask(fit_w, fit_h, poly),
            )
        })
        .collect();

    let fit = if spec.refine && canonical_kind != "room" && all_fit_masks.len() >= 2 {
        let take_k = 6usize.min(all_fit_masks.len());
        let sampled: Vec<(Time, BinaryMask)> = (0..take_k)
            .map(|i| {
                let idx = i * (all_fit_masks.len() - 1) / (take_k - 1).max(1);
                all_fit_masks[idx].clone()
            })
            .collect();
        let res = fit_proxy_track_masks(
            &scratch,
            Some(seq_id),
            spec.clip_id,
            &sampled,
            spec.knots.clamp(2, 6),
            fit_scale,
            180,
        )?;
        // Apply refined pose onto scratch so trustOut reflects the refined 3D proxy.
        let k_times: Vec<Time> = res
            .knot_poses
            .iter()
            .map(|&(f, _, _, _)| rate.time_of(f))
            .collect();
        let k_xs: Vec<f64> = res.knot_poses.iter().map(|&(_, x, _, _)| x).collect();
        let k_zs: Vec<f64> = res.knot_poses.iter().map(|&(_, _, z, _)| z).collect();
        let k_rs: Vec<f64> = res.knot_poses.iter().map(|&(_, _, _, r)| r).collect();
        set_clip_track(
            &mut scratch,
            seq_id,
            spec.clip_id,
            &TrackKnots {
                times: &k_times,
                y: res.y,
                scale: res.scale,
                xs: &k_xs,
                zs: &k_zs,
                rots: &k_rs,
            },
        );
        Some(res)
    } else {
        None
    };

    // 8. Optional epistemic trust video comparing refined proxy silhouette vs tracked matte.
    let trust = if let Some(trust_path) = spec.trust_out {
        let full_masks: Vec<(Time, BinaryMask)> = followed
            .outlines
            .iter()
            .enumerate()
            .map(|(idx, poly)| {
                (
                    rate.time_of(first_f + idx as i64),
                    rasterize_outline_mask(out_size.0 as usize, out_size.1 as usize, poly),
                )
            })
            .collect();
        Some(write_epistemic_trust_from_masks(
            &scratch,
            Some(seq_id),
            &[spec.clip_id.to_owned()],
            &full_masks,
            out_size,
            trust_path,
        )?)
    } else {
        None
    };

    // 9. Build ready-to-execute Gauge edit script adding free track(s) + proxy clip + pose keys.
    let free_track = |taken: &mut Vec<String>| -> String {
        for i in 1.. {
            let name = format!("V{i}");
            if seq.track(&name).is_none() && !taken.contains(&name) {
                taken.push(name.clone());
                return name;
            }
        }
        unreachable!()
    };
    let mut taken_tracks = Vec::new();
    let mut lines = Vec::new();
    let dur_f = followed.outlines.len().max(1);
    if spec.add_room {
        let rt = free_track(&mut taken_tracks);
        lines.push(format!("track add {rt} video"));
        lines.push(format!(
            "overwrite gen=mesh@1 at={first_f}f dur={dur_f}f on={rt} as=proxy_room"
        ));
        lines.push(
            "set proxy_room kind=box width=8.0 height=3.2 length=12.0 color=#3b424c x=0 y=0 z=2.5"
                .to_owned(),
        );
    }
    let pt = free_track(&mut taken_tracks);
    lines.push(format!("track add {pt} video"));
    lines.push(format!(
        "overwrite gen=mesh@1 at={first_f}f dur={dur_f}f on={pt} as={}",
        spec.clip_id
    ));
    let mut base_props = format!(
        "set {} kind={canonical_kind} width={def_w} height={def_h} length={def_l} color={color}",
        spec.clip_id
    );
    if let Some(a) = anim {
        base_props.push_str(&format!(" animation=\"{a}\""));
    }
    lines.push(base_props);
    if let Some(ref f) = fit {
        lines.push(f.script.clone());
    } else {
        lines.push(format!("{} scale={}", lift.script, round4(init_scale)));
    }

    Ok(AutoBlockReport {
        clip: spec.clip_id.to_owned(),
        kind: canonical_kind.to_owned(),
        tracked_frames: followed.outlines.len(),
        recoveries,
        lost_at: followed.lost_at.map(|i| first_f + i as i64),
        horizon,
        lift,
        fit,
        trust,
        elapsed_ms: started.elapsed().as_millis() as u64,
        script: lines.join("\n"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_lang::parse_document;

    fn make_box_scene(x: f64, y: f64, z: f64, scale: f64, rot_y: f64) -> Project {
        let doc = format!(
            "gauge 1\n\
             project name=\"fit\"\n\
             sequence s1 rate=16 size=320x180 audio=48000\n  \
               track V1 video\n    \
                 clip car gen=mesh@1 at=0f dur=16f\n      \
                   set kind=box width=0.7 height=0.35 length=0.4 color=#cc3030 x={x} y={y} z={z} scale={scale} rotate_y={rot_y}\n"
        );
        parse_document(&doc, Catalog::builtin()).unwrap().project
    }

    #[test]
    fn bilevel_fit_recovers_perturbed_3d_pose_from_silhouette() {
        // Ground-truth pose vs coarsely misplaced initial VLM guess.
        let truth = make_box_scene(0.18, -0.06, 2.2, 1.15, 22.0);
        let coarse = make_box_scene(-0.08, 0.14, 3.1, 0.78, 0.0);

        let scale = (FIT_HEIGHT / 180.0_f64).min(1.0);
        let truth_comp = Compositor::new(
            &truth,
            Catalog::builtin(),
            &ComposeOptions {
                sequence: Some("s1".to_owned()),
                pass: Pass::Ids,
                hard_edges: true,
                accel: gauge_compose::Accel::Never,
                ..ComposeOptions::default()
            },
        )
        .unwrap();
        let target_frame = truth_comp.frame(Time::ZERO, scale);
        let target_mask = BinaryMask::from_ids(&target_frame, &[]);

        let res = fit_proxy_masks(
            &coarse,
            Some("s1"),
            "car",
            &[(Time::ZERO, target_mask)],
            scale,
            140,
        )
        .unwrap();

        assert!(
            res.before.mean_iou < 0.35,
            "initial coarse guess should have low IoU: {}",
            res.before.mean_iou
        );
        assert!(
            res.after.mean_iou > 0.85,
            "bilevel fit should recover high IoU (>0.85): before={} after={} script={}",
            res.before.mean_iou,
            res.after.mean_iou,
            res.script
        );
        assert!(res.after.mean_chamfer < res.before.mean_chamfer * 0.25);
    }

    #[test]
    fn submodular_ref_selection_increases_3d_surface_coverage_on_orbit() {
        let doc = "gauge 1\n\
            project name=\"orbit\"\n\
            sequence s1 rate=16 size=320x180 audio=48000\n  \
              track V1 video\n    \
                clip subject gen=mesh@1 at=0f dur=32f\n      \
                  set kind=box width=0.6 height=0.5 length=0.8 z=2.5 color=#ffffff\n  \
              track V2 video\n    \
                clip cam gen=camera@1 at=0f dur=32f\n      \
                  set x={0f:0 8f:1.4 16f:0 24f:-1.4 31f:0} z={0f:0 8f:2.5 16f:5.0 24f:2.5 31f:0} pan={0f:0 8f:-90 16f:-180 24f:-270 31f:-360}\n";
        let proj = parse_document(doc, Catalog::builtin()).unwrap().project;
        let sel = select_refs(
            &proj,
            Some("s1"),
            &["subject".to_owned()],
            4,
            Some("footage/car.mp4"),
        )
        .unwrap();
        assert_eq!(sel.frames.len(), 4);
        assert_eq!(sel.frames[0], 0);
        assert!(
            sel.selected_coverage > sel.frame0_coverage + 0.30,
            "4 submodular views must cover substantially more 3D surface than frame 0 alone: f0={} sel={}",
            sel.frame0_coverage,
            sel.selected_coverage
        );
        assert!(
            sel.selected_coverage >= sel.uniform_coverage - 1e-4,
            "submodular selection should match or beat uniform sampling: sel={} unif={}",
            sel.selected_coverage,
            sel.uniform_coverage
        );
        assert!(sel
            .recipe_args
            .as_deref()
            .unwrap()
            .starts_with("first=footage/car.mp4@0f "));
    }

    #[test]
    fn novel_coverage_flags_missing_side_geometry() {
        // A single flat card in front of camera covers the original view, but drops sharply at 90° orbit!
        let doc = "gauge 1\n\
            project name=\"cov\"\n\
            sequence s1 rate=16 size=320x180 audio=48000\n  \
              track V1 video\n    \
                clip card gen=solid@1 at=0f dur=16f\n      \
                  set color=#405060 three_d=true z=2.0 scale=2.0\n";
        let proj = parse_document(doc, Catalog::builtin()).unwrap().project;
        let cov = novel_coverage(&proj, Some("s1"), Time::ZERO, 2.0).unwrap();
        let orig = cov.views.iter().find(|v| v.name == "original").unwrap();
        let r90 = cov.views.iter().find(|v| v.name == "orbit_r90").unwrap();
        assert!(orig.covered > 0.5, "original view covered: {orig:?}");
        assert!(
            r90.covered < 0.05,
            "flat card seen edge-on at 90° orbit must expose empty void: {r90:?}"
        );
        assert_eq!(cov.worst_view, "orbit_r90");
    }

    #[test]
    fn fisher_inverse_depth_lift_recovers_moving_3d_track_and_suppresses_far_jitter() {
        let doc = "gauge 1\n\
            project name=\"lift\"\n\
            sequence s1 rate=24 size=320x180 audio=48000\n  \
              track V1 video\n    \
                clip car gen=mesh@1 at=0f dur=25f\n      \
                  set kind=box width=0.8 height=0.45 length=1.4 z=2.0\n";
        let proj = parse_document(doc, Catalog::builtin()).unwrap().project;
        let seq = proj.sequence("s1").unwrap();
        let aspect = 320.0 / 180.0;
        let (eye, right, down, fwd, z_rest) = camera_pose_at(seq, Time::ZERO);
        let ground_y = 0.55;
        let true_h = 0.45;

        // Constant-velocity car driving diagonally away from z=2.0 to z=7.5 with deterministic pixel jitter!
        let mut obs = Vec::new();
        let mut truth_xz = Vec::new();
        for f in 0..=24 {
            let u_frac = f as f64 / 24.0;
            let px = -0.5 + 1.4 * u_frac;
            let pz = 2.0 + 5.5 * u_frac;
            truth_xz.push([px, pz]);
            let rel = [px - eye[0], ground_y - eye[1], pz - eye[2]];
            let cz = rel[0] * fwd[0] + rel[1] * fwd[1] + rel[2] * fwd[2];
            let cx = rel[0] * right[0] + rel[1] * right[1] + rel[2] * right[2];
            let cy = rel[0] * down[0] + rel[1] * down[1] + rel[2] * down[2];
            // Add alternating +/- 1.5px vertical & horizontal tracking jitter.
            let jitter_sign = if f % 2 == 0 { 1.0 } else { -1.0 };
            let jitter_v = jitter_sign * (1.5 / 180.0);
            let jitter_u = -jitter_sign * (1.5 / 320.0);
            obs.push(TrackObservation {
                frame: f,
                u: 0.5 + (cx * z_rest / cz) / aspect + jitter_u,
                v: 0.5 + (cy * z_rest / cz) + jitter_v,
                height_share: Some(true_h * z_rest / cz),
            });
        }

        let lifted = lift_ground_track(&proj, Some("s1"), "car", &obs, ground_y, 6.0, 0.5).unwrap();
        assert_eq!(lifted.points.len(), 25);
        assert!(
            (lifted.estimated_height - true_h).abs() < 0.04,
            "height estimate drifted: {}",
            lifted.estimated_height
        );
        // Far frames must receive much lower Fisher weights than near frames (d^-4).
        assert!(
            lifted.points.last().unwrap().fisher_weight < lifted.points[0].fisher_weight * 0.15,
            "far-field Fisher weight should drop sharply as d^-4: first={} last={}",
            lifted.points[0].fisher_weight,
            lifted.points.last().unwrap().fisher_weight
        );
        // Smoothing must dramatically suppress O(d^2) depth acceleration jitter.
        assert!(
            lifted.rms_accel_smoothed < lifted.rms_accel_raw * 0.20,
            "Fisher smoother should cut jitter >5x: raw={} sm={}",
            lifted.rms_accel_raw,
            lifted.rms_accel_smoothed
        );
        // Check 3D accuracy against ground truth.
        let mut max_err = 0.0f64;
        for (p, &[tx, tz]) in lifted.points.iter().zip(&truth_xz) {
            let err = (p.x * aspect - tx).hypot(p.z - tz);
            max_err = max_err.max(err);
        }
        assert!(
            max_err < 0.35,
            "lifted smoothed 3D trajectory drifted from ground truth: max_err={max_err:.4}"
        );
        assert!(
            lifted.script.starts_with("set car x={"),
            "{}",
            lifted.script
        );
    }

    #[test]
    fn dynamic_bilevel_fit_recovers_moving_car_trajectory() {
        let truth_doc = "gauge 1\n\
            project name=\"dyn_truth\"\n\
            sequence s1 rate=16 size=320x180 audio=48000\n  \
              track V1 video\n    \
                clip car gen=mesh@1 at=0f dur=16f\n      \
                  set kind=box width=0.75 height=0.40 length=1.2 color=#cc3030 x={0f:-0.35 15f:0.35} y=0.08 z={0f:2.6 15f:2.0} scale=1.0 rotate_y={0f:55 15f:75}\n";
        let coarse_doc = "gauge 1\n\
            project name=\"dyn_coarse\"\n\
            sequence s1 rate=16 size=320x180 audio=48000\n  \
              track V1 video\n    \
                clip car gen=mesh@1 at=0f dur=16f\n      \
                  set kind=box width=0.75 height=0.40 length=1.2 color=#cc3030 x=0.0 y=0.22 z=3.5 scale=0.75 rotate_y=35\n";
        let truth = parse_document(truth_doc, Catalog::builtin())
            .unwrap()
            .project;
        let coarse = parse_document(coarse_doc, Catalog::builtin())
            .unwrap()
            .project;

        let scale = (FIT_HEIGHT / 180.0_f64).min(1.0);
        let comp = Compositor::new(
            &truth,
            Catalog::builtin(),
            &ComposeOptions {
                sequence: Some("s1".to_owned()),
                pass: Pass::Ids,
                hard_edges: true,
                accel: gauge_compose::Accel::Never,
                ..ComposeOptions::default()
            },
        )
        .unwrap();
        let rate = Rate::new(16, 1).unwrap();
        let targets: Vec<(Time, BinaryMask)> = [0, 5, 10, 15]
            .into_iter()
            .map(|f| {
                let t = rate.time_of(f);
                (t, BinaryMask::from_ids(&comp.frame(t, scale), &[]))
            })
            .collect();

        let fit =
            fit_proxy_track_masks(&coarse, Some("s1"), "car", &targets, 2, scale, 180).unwrap();
        assert!(
            fit.before.mean_iou < 0.25,
            "initial static coarse car should have poor dynamic IoU: {}",
            fit.before.mean_iou
        );
        assert!(
            fit.after.mean_iou > 0.78,
            "dynamic bilevel spline fit should recover high multi-frame IoU (>0.78): before={} after={} script={}",
            fit.before.mean_iou,
            fit.after.mean_iou,
            fit.script
        );
        assert!(
            fit.script.contains("0f:") && fit.script.contains("15f:"),
            "{}",
            fit.script
        );
    }

    /// The moving car of [`dynamic_bilevel_fit_recovers_moving_car_trajectory`], placed as its
    /// coarse guess, with a camera at `camera` (one `set` line, or none for the resting one).
    fn coarse_moving_car(camera: &str) -> Project {
        let doc = format!(
            "gauge 1\n\
             project name=\"dyn_coarse\"\n\
             sequence s1 rate=16 size=320x180 audio=48000\n  \
               track V1 video\n    \
                 clip car gen=mesh@1 at=0f dur=16f\n      \
                   set kind=box width=0.75 height=0.40 length=1.2 color=#cc3030 x=0.0 y=0.22 z=3.5 scale=0.75 rotate_y=35\n{camera}"
        );
        parse_document(&doc, Catalog::builtin()).unwrap().project
    }

    fn moving_car_targets(scale: f64) -> Vec<(Time, BinaryMask)> {
        let truth = parse_document(
            "gauge 1\n\
             project name=\"dyn_truth\"\n\
             sequence s1 rate=16 size=320x180 audio=48000\n  \
               track V1 video\n    \
                 clip car gen=mesh@1 at=0f dur=16f\n      \
                   set kind=box width=0.75 height=0.40 length=1.2 color=#cc3030 x={0f:-0.35 15f:0.35} y=0.08 z={0f:2.6 15f:2.0} scale=1.0 rotate_y={0f:55 15f:75}\n",
            Catalog::builtin(),
        )
        .unwrap()
        .project;
        let comp = Compositor::new(&truth, Catalog::builtin(), &ids_options()).unwrap();
        let rate = Rate::new(16, 1).unwrap();
        [0, 5, 10, 15]
            .into_iter()
            .map(|f| {
                let t = rate.time_of(f);
                (t, BinaryMask::from_ids(&comp.frame(t, scale), &[]))
            })
            .collect()
    }

    fn ids_options() -> ComposeOptions {
        ComposeOptions {
            sequence: Some("s1".to_owned()),
            pass: Pass::Ids,
            hard_edges: true,
            accel: gauge_compose::Accel::Never,
            ..ComposeOptions::default()
        }
    }

    /// The track fit's numbers `[y, scale, x.., z.., rotate_y..]` of a shared `y` and `scale` and
    /// each knot's `(x, z, rotate_y)`.
    fn track_numbers(y: f64, scale: f64, knots: &[(f64, f64, f64)]) -> Vec<f64> {
        let mut numbers = vec![y, scale];
        numbers.extend(knots.iter().map(|k| k.0));
        numbers.extend(knots.iter().map(|k| k.1));
        numbers.extend(knots.iter().map(|k| k.2));
        numbers
    }

    #[test]
    fn growing_a_tracked_clip_about_a_still_eye_is_the_one_way_its_picture_does_not_see() {
        // The Gauss-Newton matrix of where the clip's corners are seen at the targets, over the
        // track fit's numbers: growing about the eye is in its null space, and nothing else is.
        // A camera that moves sees depth by parallax, and the growing is then seen as well.
        let scale = (FIT_HEIGHT / 180.0_f64).min(1.0);
        let targets = moving_car_targets(scale);
        let rate = Rate::new(16, 1).unwrap();
        let times = [rate.time_of(0), rate.time_of(15)];
        let numbers = track_numbers(0.08, 1.0, &[(-0.3, 2.6, 55.0), (0.3, 2.1, 75.0)]);
        let quotients = |camera: &str| {
            let coarse = coarse_moving_car(camera);
            let seen = |numbers: &[f64]| -> Vec<f64> {
                let mut posed = coarse.clone();
                set_clip_track(&mut posed, "s1", "car", &TrackKnots::of(&times, numbers));
                let comp = Compositor::new(&posed, Catalog::builtin(), &ids_options()).unwrap();
                let mut seen = Vec::new();
                for (at, _) in &targets {
                    let camera = comp.camera_at(*at).unwrap();
                    let world = comp.in_depth(*at);
                    let car = world.clips.iter().find(|c| c.clip == "car").unwrap();
                    for corner in &car.corners {
                        let from: [f64; 3] = std::array::from_fn(|k| corner[k] - camera.eye[k]);
                        let dot3 =
                            |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                        let ahead = dot3(from, camera.forward);
                        seen.push(dot3(from, camera.right) / ahead);
                        seen.push(dot3(from, camera.down) / ahead);
                    }
                }
                seen
            };
            let n = numbers.len();
            let columns: Vec<Vec<f64>> = (0..n)
                .map(|k| {
                    let h = 1e-5 * (1.0 + numbers[k].abs());
                    let (mut up, mut down) = (numbers.clone(), numbers.clone());
                    up[k] += h;
                    down[k] -= h;
                    let (a, b) = (seen(&up), seen(&down));
                    a.iter().zip(&b).map(|(a, b)| (a - b) / (2.0 * h)).collect()
                })
                .collect();
            let mut normal = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    normal[i * n + j] =
                        columns[i].iter().zip(&columns[j]).map(|(a, b)| a * b).sum();
                }
            }
            let comp = Compositor::new(&coarse, Catalog::builtin(), &ids_options()).unwrap();
            let eye = comp.camera_at(Time::ZERO).unwrap().eye;
            let gauge = DepthGauge {
                eye,
                aspect: 320.0 / 180.0,
                knots: times.len(),
            };
            let way = gauge.generator(&numbers);
            let length: f64 = way.iter().map(|w| w * w).sum();
            let quotient = (0..n)
                .map(|i| way[i] * (0..n).map(|j| normal[i * n + j] * way[j]).sum::<f64>())
                .sum::<f64>()
                / length;
            let (values, _) = gauge_geom::linalg::symmetric_eigen(&normal, n);
            let largest = values[n - 1];
            (quotient / largest, values[0] / largest, values[1] / largest)
        };

        let (along, least, next) = quotients("");
        assert!(along < 1e-10, "growing about the eye is seen: {along:e}");
        assert!(least < 1e-10, "{least:e}");
        assert!(next > 1e-6, "a second way is unseen: {next:e}");

        let (along, _, _) = quotients(
            "  track V2 video\n    clip cam gen=camera@1 at=0f dur=16f\n      set x={0f:-0.4 15f:0.4}\n",
        );
        assert!(along > 1e-6, "a moving camera sees depth: {along:e}");
    }

    #[test]
    #[ignore = "slow: 3D proxy depth knot trajectory fit"]
    fn track_fit_reports_the_knots_at_the_depths_the_clip_was_placed_at() {
        let scale = (FIT_HEIGHT / 180.0_f64).min(1.0);
        let targets = moving_car_targets(scale);
        let coarse = coarse_moving_car("");
        let eye = Compositor::new(&coarse, Catalog::builtin(), &ids_options())
            .unwrap()
            .camera_at(Time::ZERO)
            .unwrap()
            .eye;
        for knots in [2, 3] {
            let fit =
                fit_proxy_track_masks(&coarse, Some("s1"), "car", &targets, knots, scale, 180)
                    .unwrap();
            // Drawing the held pose comes out of the budget, not on top of it.
            assert!(fit.evaluations <= 180, "{knots} knots: {fit:?}");
            // Its move from where it was placed has no part along the growing in the metric of
            // the knots' depths, up to the 4 decimals it is reported to.
            let beyond: Vec<f64> = fit.knot_poses.iter().map(|k| k.2 - eye[2]).collect();
            let along: f64 = beyond.iter().map(|b| b * (b - (3.5 - eye[2]))).sum();
            let whole: f64 = beyond.iter().map(|b| b * b).sum();
            assert!(along.abs() < 1e-3 * whole, "{knots} knots: {}", fit.script);

            // Any pose on its line through the eye draws what it draws: which one is reported
            // does not change what is fitted.
            let rate = Rate::new(16, 1).unwrap();
            let times: Vec<Time> = fit.knot_poses.iter().map(|k| rate.time_of(k.0)).collect();
            let knot_numbers: Vec<(f64, f64, f64)> =
                fit.knot_poses.iter().map(|k| (k.1, k.2, k.3)).collect();
            let numbers = track_numbers(fit.y, fit.scale, &knot_numbers);
            let gauge = DepthGauge {
                eye,
                aspect: 320.0 / 180.0,
                knots: times.len(),
            };
            let way = gauge.generator(&numbers);
            let reports: Vec<SilhouetteReport> = [1.0, 0.8, 1.25]
                .into_iter()
                .map(|by| {
                    let grown: Vec<f64> = numbers
                        .iter()
                        .zip(&way)
                        .map(|(n, w)| n + (by - 1.0) * w)
                        .collect();
                    let mut posed = coarse.clone();
                    set_clip_track(&mut posed, "s1", "car", &TrackKnots::of(&times, &grown));
                    let comp = Compositor::new(&posed, Catalog::builtin(), &ids_options()).unwrap();
                    score_silhouette_masks(&comp, &[], scale, &targets)
                })
                .collect();
            for report in &reports[1..] {
                assert!(
                    (report.mean_iou - reports[0].mean_iou).abs() < 2e-3,
                    "{knots} knots: {reports:?}"
                );
            }
            assert!(
                (reports[0].mean_iou - fit.after.mean_iou).abs() < 5e-3,
                "{fit:?}"
            );
        }
    }

    #[test]
    fn projective_horizon_recovers_level_and_tilted_3d_corridor() {
        let render_corridor = |tilt_deg: f64| -> HorizonEstimate {
            // Corridor with distinct floor/wall contrast so receding floor/wall edges are sharp.
            let doc = format!(
                "gauge 1\n\
                 project name=\"horizon\"\n\
                 sequence s1 rate=16 size=320x180 audio=48000\n  \
                   track V1 video\n    \
                     clip room gen=mesh@1 at=0f dur=4f\n      \
                       set kind=box width=4.0 height=2.2 length=12.0 color=#d0d4dc x=0 y=0 z=2.0\n  \
                   track V2 video\n    \
                     clip left_curb gen=mesh@1 at=0f dur=4f\n      \
                       set kind=box width=0.18 height=0.12 length=7.5 color=#202834 x=-0.9 y=0.52 z=4.0\n  \
                   track V3 video\n    \
                     clip right_curb gen=mesh@1 at=0f dur=4f\n      \
                       set kind=box width=0.18 height=0.12 length=7.5 color=#202834 x=0.9 y=0.52 z=4.0\n  \
                   track V4 video\n    \
                     clip cam gen=camera@1 at=0f dur=4f\n      \
                       set tilt={tilt_deg} fov=39.6\n"
            );
            let proj = parse_document(&doc, Catalog::builtin()).unwrap().project;
            estimate_sequence_horizon(&proj, Some("s1"), Time::ZERO).unwrap()
        };

        let h_level = render_corridor(0.0);
        let h_up = render_corridor(8.0);
        let h_down = render_corridor(-8.0);

        assert!(
            h_level.confidence > 0.25 && h_level.pairs >= 10,
            "level corridor must detect coherent receding lines: {h_level:?}"
        );
        assert!(
            (h_level.v - 0.50).abs() < 0.06,
            "level corridor horizon should lie near 0.50: {h_level:?}"
        );
        assert!(
            h_up.v > 0.60 && (h_up.tilt_deg - 8.0).abs() < 4.5,
            "camera pitched +8° up should push horizon down (~0.695): {h_up:?}"
        );
        assert!(
            h_down.v < 0.40 && (h_down.tilt_deg + 8.0).abs() < 4.5,
            "camera pitched -8° down should lift horizon up (~0.305): {h_down:?}"
        );
        assert!(
            h_down.v < h_level.v && h_level.v < h_up.v,
            "horizon must move monotonically with camera tilt: down={h_down:?} level={h_level:?} up={h_up:?}"
        );
    }

    #[test]
    #[ignore = "slow: zero-model outline rasterizer + 3D auto-block fit"]
    fn outline_rasterizer_and_auto_block_sketch_moving_car_zero_models() {
        // Check exact polygon rasterization area invariant on a known rectangle [0.25..0.75] x [0.25..0.75].
        let rect = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
        let mask = rasterize_outline_mask(100, 100, &rect);
        assert!(
            (mask.coverage() - 0.25).abs() < 0.015,
            "half-width x half-height square should cover 25%: got {}",
            mask.coverage()
        );

        // End-to-end zero-model auto_block_proxy on a moving red car against a bright room backdrop.
        let doc = "gauge 1\n\
            project name=\"autoblock_src\"\n\
            sequence s1 rate=16 size=320x180 audio=48000\n  \
              track V1 video\n    \
                clip bg gen=solid@1 at=0f dur=10f\n      \
                  set color=#d8dee8\n  \
              track V2 video\n    \
                clip truth_car gen=mesh@1 at=0f dur=10f\n      \
                  set kind=box width=0.85 height=0.45 length=1.55 color=#d42420 x={0f:-0.32 9f:0.26} y=0.22 z={0f:2.5 9f:2.1} rotate_y={0f:65 9f:80}\n";
        let proj = parse_document(doc, Catalog::builtin()).unwrap().project;
        let tmp = tempfile::tempdir().unwrap();
        let matte_out = tmp.path().join("auto_matte.mp4");
        let trust_out = tmp.path().join("auto_trust.mp4");

        // Compute Frame-0 bounding box of the red car directly (simulating a coarse VLM box click).
        let comp = Compositor::new(
            &proj,
            Catalog::builtin(),
            &ComposeOptions {
                sequence: Some("s1".to_owned()),
                pass: Pass::Ids,
                hard_edges: true,
                accel: gauge_compose::Accel::Never,
                ..ComposeOptions::default()
            },
        )
        .unwrap();
        let ids0 = comp.frame(Time::ZERO, 1.0);
        let car_colors = clip_colors(&comp, &["truth_car".to_owned()]);
        let car_mask0 = BinaryMask::from_ids(&ids0, &car_colors);
        let (mut x0, mut y0, mut x1, mut y1) = (1.0f64, 1.0f64, 0.0f64, 0.0f64);
        for y in 0..car_mask0.height {
            for x in 0..car_mask0.width {
                if car_mask0.fg[y * car_mask0.width + x] {
                    x0 = x0.min(x as f64 / car_mask0.width as f64);
                    y0 = y0.min(y as f64 / car_mask0.height as f64);
                    x1 = x1.max((x + 1) as f64 / car_mask0.width as f64);
                    y1 = y1.max((y + 1) as f64 / car_mask0.height as f64);
                }
            }
        }
        let bbox = [
            (x0 - 0.05).max(0.0),
            (y0 - 0.05).max(0.0),
            (x1 + 0.05).min(1.0),
            (y1 + 0.05).min(1.0),
        ];

        let spec = AutoBlockSpec {
            kind: "car",
            clip_id: "hero_car",
            hints: gauge_track::Hints {
                inside: vec![],
                outside: vec![],
                bbox: Some(bbox),
            },
            from: Time::ZERO,
            to: Rate::new(16, 1).unwrap().time_of(9),
            ground_y: Some(0.45),
            smooth: 6.0,
            knots: 2,
            refine: true,
            add_room: true,
            matte_out: Some(&matte_out),
            trust_out: Some(&trust_out),
        };
        let report = auto_block_proxy(&proj, Some("s1"), &spec).unwrap();
        assert_eq!(
            report.tracked_frames, 10,
            "should track all 10 frames: {report:?}"
        );
        assert!(matte_out.is_file() && std::fs::metadata(&matte_out).unwrap().len() > 200);
        assert!(trust_out.is_file() && std::fs::metadata(&trust_out).unwrap().len() > 200);
        let fit = report
            .fit
            .as_ref()
            .expect("refine=true must produce fit report");
        assert!(
            fit.after.mean_iou > 0.72,
            "zero-model autoBlock should recover high moving-car silhouette IoU (>0.72): before={} after={} elapsed={}ms",
            fit.before.mean_iou,
            fit.after.mean_iou,
            report.elapsed_ms
        );
        assert!(report.script.contains("proxy_room kind=box"));
        assert!(report.script.contains("kind=box"));
        assert!(report.script.contains("set hero_car x={"));
    }

    #[test]
    fn follow_with_recovery_bridges_brief_full_occlusion() {
        let (w, h, n) = (200usize, 120usize, 10usize);
        let mut frames = Vec::with_capacity(n);
        for f in 0..n {
            let mut rgba = vec![0u8; w * h * 4];
            let cx = 42isize + (f as isize) * 12;
            let cy = 66isize;
            for y in 0..h {
                for x in 0..w {
                    let mut rgb = if y < 40 {
                        [135u8, 175, 220]
                    } else {
                        [74, 78, 84]
                    };
                    // Frame 4: moving car is completely hidden behind a dark foreground pillar!
                    if f != 4 && (x as isize - cx).abs() <= 20 && (y as isize - cy).abs() <= 14 {
                        rgb = if (x as isize - cx).abs() <= 4 && (y as isize - cy).abs() <= 3 {
                            [245, 220, 45] // Contrasting badge at center
                        } else {
                            [195, 36, 36]
                        };
                    }
                    let at = (y * w + x) * 4;
                    rgba[at..at + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
            }
            frames.push((w, h, rgba));
        }
        let hints = gauge_track::Hints {
            bbox: Some([
                16.0 / w as f64,
                46.0 / h as f64,
                68.0 / w as f64,
                86.0 / h as f64,
            ]),
            ..gauge_track::Hints::default()
        };
        let (followed, recoveries) = follow_with_recovery(&frames, &hints);
        assert!(
            recoveries >= 1,
            "expected at least 1 Bhattacharyya recovery across frame-4 occlusion, got {recoveries}"
        );
        assert_eq!(
            followed.outlines.len(),
            n,
            "should recover and track all {n} frames across brief occlusion (lost_at={:?})",
            followed.lost_at
        );
        // Verify final tracked center lands on frame 9's actual vehicle position (~150/200 = 0.75).
        let final_box = outline_bbox(followed.outlines.last().unwrap()).unwrap();
        let final_cx = 0.5 * (final_box[0] + final_box[2]);
        assert!(
            (final_cx - 0.75).abs() < 0.08,
            "final recovered center {final_cx:.3} should match true position 0.75"
        );
    }

    #[test]
    fn multishot_active_camera_selection_and_geodesic_cubic_evaluation() {
        // Two-shot sequence: Shot 1 (`cam1` [0f, 16f), pan=0 looking +Z), Shot 2 (`cam2` [16f, 32f),
        // pan=90 looking +X). Place a 3D card facing -X directly ahead of Shot 2's camera!
        let doc = concat!(
            "gauge 1\n",
            "project name=\"multishot_cam\"\n",
            "sequence s1 rate=16 size=320x180 audio=48000\n",
            "  track V1 video\n",
            "    clip card_x gen=solid@1 at=0f dur=32f\n",
            "      set color=#4080a0 three_d=true x=1.5 y=0 z=-1.3737 rotate_y=90 scale=2.5\n",
            "  track V_cam video\n",
            "    clip cam1 gen=camera@1 at=0f dur=16f\n",
            "      set pan=0 tilt=0 roll=0\n",
            "    clip cam2 gen=camera@1 at=16f dur=16f\n",
            "      set pan=90 tilt=0 roll=0\n",
        );
        let proj = parse_document(doc, Catalog::builtin()).unwrap().project;
        let seq = proj.sequence("s1").unwrap();

        let t_shot1 = seq.rate.time_of(4);
        let t_shot2 = seq.rate.time_of(20);
        let t_end = seq.duration();

        assert_eq!(
            active_camera_clip(seq, t_shot1).unwrap().id.as_str(),
            "cam1"
        );
        assert_eq!(
            active_camera_clip(seq, t_shot2).unwrap().id.as_str(),
            "cam2"
        );
        assert_eq!(active_camera_clip(seq, t_end).unwrap().id.as_str(), "cam2");

        let (_, _, fwd1) = camera_basis_at(seq, t_shot1);
        let (_, _, fwd2) = camera_basis_at(seq, t_shot2);
        assert!(
            (fwd1[2] - 1.0).abs() < 1e-6 && fwd1[0].abs() < 1e-6,
            "Shot 1 camera must face +Z: {fwd1:?}"
        );
        assert!(
            (fwd2[0] - 1.0).abs() < 1e-6 && fwd2[2].abs() < 1e-6,
            "Shot 2 camera must face +X (pan=90): {fwd2:?}"
        );

        // `novel_coverage` at Shot 2 must evaluate Shot 2's camera (`pan=90`, seeing `card_x`),
        // whereas Shot 1 (`pan=0`) sees empty void along +Z.
        let cov1 = novel_coverage(&proj, Some("s1"), t_shot1, 2.0).unwrap();
        let cov2 = novel_coverage(&proj, Some("s1"), t_shot2, 2.0).unwrap();
        let orig1 = cov1.views.iter().find(|v| v.name == "original").unwrap();
        let orig2 = cov2.views.iter().find(|v| v.name == "original").unwrap();
        assert!(
            orig1.covered < 0.05,
            "Shot 1 (pan=0) should not see card along +X: {orig1:?}"
        );
        assert!(
            orig2.covered > 0.50,
            "Shot 2 (pan=90) must see card along +X via active_camera_clip: {orig2:?}"
        );

        // Topmost enabled camera track overrides lower track, while disabled override is ignored.
        let mut stacked = proj.clone();
        let mut cam_top = Clip::new(
            Id::new("cam_top").unwrap(),
            Content::Generator {
                fx: Id::new("camera").unwrap(),
                version: 1,
                params: [("pan".to_owned(), Param::Static(Value::Number(-90.0)))]
                    .into_iter()
                    .collect(),
            },
            seq.rate.time_of(16),
            seq.rate.time_of(16),
        );
        let mut top_track = Track::new(Id::new("V_cam_top").unwrap(), TrackKind::Video);
        top_track.clips.push(cam_top.clone());
        stacked.sequences[0].tracks.push(top_track);
        assert_eq!(
            active_camera_clip(&stacked.sequences[0], t_shot2)
                .unwrap()
                .id
                .as_str(),
            "cam_top"
        );
        cam_top.enabled = false;
        stacked.sequences[0].tracks.last_mut().unwrap().clips[0] = cam_top;
        assert_eq!(
            active_camera_clip(&stacked.sequences[0], t_shot2)
                .unwrap()
                .id
                .as_str(),
            "cam2"
        );

        // Verify `geodesic=true` and `cubic=true` match `Se3::eval_cubic_spline` exactly and
        // differ from linear Euler / piecewise geodesic on a 3-keyframe corner turn.
        let make_spline_seq = |geodesic: bool, cubic: bool| {
            let doc = format!(
                "gauge 1\nproject name=\"cam_spline\"\nsequence s1 rate=24 size=320x180 audio=48000\n  track V_cam video\n    clip cam1 gen=camera@1 at=0f dur=24f\n      set pan={{0f:-45 12f:0 24f:45}} tilt={{0f:0 12f:35 24f:0}} x={{0f:-0.4 12f:0 24f:0.4}} geodesic={geodesic} cubic={cubic}\n"
            );
            parse_document(&doc, Catalog::builtin()).unwrap().project
        };
        let p_euler = make_spline_seq(false, false);
        let p_geo = make_spline_seq(true, false);
        let p_cub = make_spline_seq(true, true);
        let s_euler = p_euler.sequence("s1").unwrap();
        let s_geo = p_geo.sequence("s1").unwrap();
        let s_cub = p_cub.sequence("s1").unwrap();
        let t_probe = s_cub.rate.time_of(6);
        let aspect = 320.0 / 180.0;

        let (_, _, f_euler) = camera_basis_at(s_euler, t_probe);
        let (pose_geo, _) = eval_active_camera_se3(s_geo, t_probe, aspect);
        let (pose_cub, _) = eval_active_camera_se3(s_cub, t_probe, aspect);
        let [_, _, f_geo] = pose_geo.rot.to_basis();
        let [_, _, f_cub] = pose_cub.rot.to_basis();

        // Compare against direct `Se3::eval_cubic_spline` reference on the 3 keyframe poses.
        let keys = [
            (
                0.0,
                gauge_geom::lie::Se3::from_lens(
                    &gauge_geom::place::Lens {
                        at: [-0.4, 0.0, 0.0],
                        tilt: 0.0,
                        pan: -45.0,
                        roll: 0.0,
                        fov: gauge_geom::place::Camera::RESTING_FOV,
                    },
                    (aspect, 1.0),
                ),
            ),
            (
                0.5,
                gauge_geom::lie::Se3::from_lens(
                    &gauge_geom::place::Lens {
                        at: [0.0, 0.0, 0.0],
                        tilt: 35.0,
                        pan: 0.0,
                        roll: 0.0,
                        fov: gauge_geom::place::Camera::RESTING_FOV,
                    },
                    (aspect, 1.0),
                ),
            ),
            (
                1.0,
                gauge_geom::lie::Se3::from_lens(
                    &gauge_geom::place::Lens {
                        at: [0.4, 0.0, 0.0],
                        tilt: 0.0,
                        pan: 45.0,
                        roll: 0.0,
                        fov: gauge_geom::place::Camera::RESTING_FOV,
                    },
                    (aspect, 1.0),
                ),
            ),
        ];
        let expected_cub = gauge_geom::lie::Se3::eval_cubic_spline(&keys, t_probe.seconds());
        let [_, _, expected_fwd] = expected_cub.rot.to_basis();
        let diff_cub = (f_cub[0] - expected_fwd[0])
            .hypot(f_cub[1] - expected_fwd[1])
            .hypot(f_cub[2] - expected_fwd[2]);
        let diff_geo_vs_cub = (f_geo[0] - f_cub[0])
            .hypot(f_geo[1] - f_cub[1])
            .hypot(f_geo[2] - f_cub[2]);
        let diff_euler_vs_geo = (f_euler[0] - f_geo[0])
            .hypot(f_euler[1] - f_geo[1])
            .hypot(f_euler[2] - f_geo[2]);
        assert!(
            diff_cub < 1e-12,
            "cubic=true camera must match Se3::eval_cubic_spline exactly: diff={diff_cub:.3e}"
        );
        assert!(
            diff_geo_vs_cub > 1e-3,
            "cubic=true must differ from piecewise geodesic at non-collinear corner: diff={diff_geo_vs_cub:.3e}"
        );
        assert!(
            diff_euler_vs_geo > 1e-3,
            "geodesic=true must differ from Euler interpolation: diff={diff_euler_vs_geo:.3e}"
        );
    }
}
