//! Kinetic Spatiotemporal Interaction Compiler Report.
//!
//! Sweeps a 3D/4D scene across time and extracts the qualitative topological and physical
//! interaction signature of all entities, separating **apparent 2D screen overlap** from **true
//! 3D proximity/contact**, detecting **sub-frame Aspect Graph depth crossings (Z-swaps)**,
//! measuring **heavy/full occlusion intervals**, and tracking **camera frustum crossings**.
//!
//! Designed as a compact, deterministic compiler feedback artifact for LLM agents and users
//! reviewing a shot before rendering or generation.

use gauge_compose::{ComposeOptions, Compositor, InDepth, SceneCamera};
use gauge_media::error::Result;
use gauge_model::{Catalog, Project, Time, TimeWarp};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Default upper bound on uniformly sampled frames per shot.
pub const DEFAULT_MAX_SAMPLES: usize = 256;

/// Default 3D AABB clearance threshold (in frame heights) below which two entities are in contact.
pub const DEFAULT_CONTACT_MARGIN: f64 = 0.02;

/// Default fraction of an entity's screen bounding box covered by strictly closer entities above
/// which it is reported as occluded.
pub const DEFAULT_OCCLUSION_THRESHOLD: f64 = 0.85;

/// Options controlling [`report_project`] and [`report_snapshots`].
#[derive(Clone, Debug, PartialEq)]
pub struct ReportOptions {
    pub max_samples: usize,
    pub contact_margin: f64,
    pub occlusion_threshold: f64,
    /// Optional non-monotone observer-to-world time warp under which the sequence is evaluated.
    pub warp: Option<TimeWarp>,
}

impl Default for ReportOptions {
    fn default() -> Self {
        Self {
            max_samples: DEFAULT_MAX_SAMPLES,
            contact_margin: DEFAULT_CONTACT_MARGIN,
            occlusion_threshold: DEFAULT_OCCLUSION_THRESHOLD,
            warp: None,
        }
    }
}

/// One entity's 3D bounds and camera-projected screen geometry on a single frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntitySnapshot {
    pub id: String,
    pub aabb_min: [f64; 3],
    pub aabb_max: [f64; 3],
    /// Normalized screen-space bounding box `[left, top, right, bottom]` in `[0, 1]`, or `None`
    /// when the entity lies wholly behind the camera plane.
    pub screen_box: Option<[f64; 4]>,
    /// Minimum camera-forward depth among corners in front of the camera.
    pub depth_min: f64,
    /// Mean camera-forward depth among corners in front of the camera.
    pub depth_mean: f64,
    /// True when `screen_box` intersects the visible `[0, 1] x [0, 1]` frame.
    pub in_frame: bool,
}

/// All projected 3D entities at a single observer timestamp.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameSnapshot {
    pub time_sec: f64,
    pub entities: Vec<EntitySnapshot>,
}

/// Maximal interval during which two entities overlap in 2D screen space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverlapInterval {
    pub a: String,
    pub b: String,
    pub start_sec: f64,
    pub end_sec: f64,
    /// Entity closer to the camera at peak overlap.
    pub front: String,
    pub peak_iou: f64,
    pub peak_at_sec: f64,
    /// True iff the pair also comes within `contact_margin` in 3D during this overlap interval.
    pub is_3d_contact: bool,
    /// Normalized `[u, v]` screen-space center of peak overlap in `[0, 1]^2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_xy: Option<[f64; 2]>,
}

/// Codimension-1 Aspect Graph depth-crossing event: two screen-overlapping entities swap which one
/// is closer to the camera.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZSwapEvent {
    pub a: String,
    pub b: String,
    /// Sub-frame linearly interpolated crossing timestamp (seconds).
    pub at_sec: f64,
    pub was_front: String,
    pub now_front: String,
    /// Minimum 3D AABB gap across the two bracketing samples.
    pub min_3d_gap: f64,
    /// Normalized `[u, v]` screen-space center of the depth crossing in `[0, 1]^2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_xy: Option<[f64; 2]>,
}

/// Maximal interval during which two entities are within 3D proximity/contact (or penetrating).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContactInterval {
    pub a: String,
    pub b: String,
    pub start_sec: f64,
    pub end_sec: f64,
    /// Minimum 3D AABB clearance during the interval (negative indicates AABB penetration).
    pub min_gap_3d: f64,
    pub peak_at_sec: f64,
    pub penetrates: bool,
    /// Normalized `[u, v]` screen-space center of peak 3D proximity/contact in `[0, 1]^2`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screen_xy: Option<[f64; 2]>,
}

/// Maximal interval during which an entity is heavily or fully occluded by closer entities.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OcclusionInterval {
    pub clip: String,
    pub hidden_by: Vec<String>,
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
    pub max_hidden_share: f64,
}

/// Camera frustum visibility transition for an entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameCrossingKind {
    Entered,
    Exited,
}

/// Timestamp at which an entity enters or exits the visible camera frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameCrossingEvent {
    pub clip: String,
    pub at_sec: f64,
    pub kind: FrameCrossingKind,
}

/// Full spatiotemporal interaction report for a sequence.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InteractionReport {
    pub sample_count: usize,
    pub duration_sec: f64,
    pub entities: Vec<String>,
    pub overlaps: Vec<OverlapInterval>,
    pub z_swaps: Vec<ZSwapEvent>,
    pub contacts: Vec<ContactInterval>,
    pub occlusions: Vec<OcclusionInterval>,
    pub frame_events: Vec<FrameCrossingEvent>,
    /// Compact 1-line-per-event textual summary for LLM agent consumption.
    pub summary_lines: Vec<String>,
}

/// Project a single 3D [`InDepth`] entity through `camera` (with frame aspect `width / height`).
pub fn project_entity(entity: &InDepth, camera: &SceneCamera, aspect: f64) -> EntitySnapshot {
    let mut aabb_min = [f64::INFINITY; 3];
    let mut aabb_max = [f64::NEG_INFINITY; 3];
    let mut u_min = f64::INFINITY;
    let mut v_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut depth_min = f64::INFINITY;
    let mut depth_sum = 0.0f64;
    let mut front_count = 0usize;
    let inv_aspect = 1.0 / aspect.max(1e-6);

    for &p in &entity.corners {
        for axis in 0..3 {
            aabb_min[axis] = aabb_min[axis].min(p[axis]);
            aabb_max[axis] = aabb_max[axis].max(p[axis]);
        }
        let r = sub3(p, camera.eye);
        let z = dot3(r, camera.forward);
        if z > 1e-6 {
            let u = 0.5 + camera.focal_norm * inv_aspect * (dot3(r, camera.right) / z);
            let v = 0.5 + camera.focal_norm * (dot3(r, camera.down) / z);
            if u.is_finite() && v.is_finite() {
                u_min = u_min.min(u);
                u_max = u_max.max(u);
                v_min = v_min.min(v);
                v_max = v_max.max(v);
                depth_min = depth_min.min(z);
                depth_sum += z;
                front_count += 1;
            }
        }
    }

    if entity.corners.is_empty() {
        aabb_min = [0.0; 3];
        aabb_max = [0.0; 3];
    }

    let (screen_box, depth_mean, in_frame) = if front_count > 0 {
        let bx = [u_min, v_min, u_max, v_max];
        let visible = bx[2] > 0.0 && bx[0] < 1.0 && bx[3] > 0.0 && bx[1] < 1.0;
        (Some(bx), depth_sum / front_count as f64, visible)
    } else {
        (None, f64::INFINITY, false)
    };

    EntitySnapshot {
        id: entity.clip.clone(),
        aabb_min,
        aabb_max,
        screen_box,
        depth_min,
        depth_mean,
        in_frame,
    }
}

/// Build an [`EntitySnapshot`] directly from a 3D AABB and [`SceneCamera`] (useful for physics
/// timelines and synthetic verification without full scene rasterization).
pub fn snapshot_aabb(
    id: impl Into<String>,
    aabb_min: [f64; 3],
    aabb_max: [f64; 3],
    camera: &SceneCamera,
    aspect: f64,
) -> EntitySnapshot {
    let corners = [
        [aabb_min[0], aabb_min[1], aabb_min[2]],
        [aabb_max[0], aabb_min[1], aabb_min[2]],
        [aabb_min[0], aabb_max[1], aabb_min[2]],
        [aabb_max[0], aabb_max[1], aabb_min[2]],
        [aabb_min[0], aabb_min[1], aabb_max[2]],
        [aabb_max[0], aabb_min[1], aabb_max[2]],
        [aabb_min[0], aabb_max[1], aabb_max[2]],
        [aabb_max[0], aabb_max[1], aabb_max[2]],
    ];
    let mut u_min = f64::INFINITY;
    let mut v_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    let mut depth_min = f64::INFINITY;
    let mut depth_sum = 0.0f64;
    let mut front_count = 0usize;
    let inv_aspect = 1.0 / aspect.max(1e-6);

    for p in corners {
        let r = sub3(p, camera.eye);
        let z = dot3(r, camera.forward);
        if z > 1e-6 {
            let u = 0.5 + camera.focal_norm * inv_aspect * (dot3(r, camera.right) / z);
            let v = 0.5 + camera.focal_norm * (dot3(r, camera.down) / z);
            if u.is_finite() && v.is_finite() {
                u_min = u_min.min(u);
                u_max = u_max.max(u);
                v_min = v_min.min(v);
                v_max = v_max.max(v);
                depth_min = depth_min.min(z);
                depth_sum += z;
                front_count += 1;
            }
        }
    }

    let (screen_box, depth_mean, in_frame) = if front_count > 0 {
        let bx = [u_min, v_min, u_max, v_max];
        let visible = bx[2] > 0.0 && bx[0] < 1.0 && bx[3] > 0.0 && bx[1] < 1.0;
        (Some(bx), depth_sum / front_count as f64, visible)
    } else {
        (None, f64::INFINITY, false)
    };

    EntitySnapshot {
        id: id.into(),
        aabb_min,
        aabb_max,
        screen_box,
        depth_min,
        depth_mean,
        in_frame,
    }
}

/// Default resting Gauge camera (40° vertical FOV at `z = -1.3737...` looking along `+Z`).
pub fn resting_scene_camera() -> SceneCamera {
    let dist = gauge_geom::place::Camera::resting_distance_norm();
    SceneCamera {
        eye: [0.0, 0.0, -dist],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
        focal_norm: dist,
    }
}

/// Analyze a Gauge [`Project`] sequence using the bundled catalog.
pub fn report_project(
    project: &Project,
    sequence: Option<&str>,
    options: &ReportOptions,
) -> Result<InteractionReport> {
    report_project_with_catalog(project, Catalog::bundled(), sequence, options)
}

/// Analyze a Gauge [`Project`] sequence with an explicit `catalog`, projecting every 3D entity
/// across the sequence (respecting `options.warp` if set).
pub fn report_project_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    options: &ReportOptions,
) -> Result<InteractionReport> {
    let target = gauge_model::program::program_sequence(project, sequence)?;
    let compositor = Compositor::new(
        project,
        catalog,
        &ComposeOptions {
            sequence: Some(target.id.to_string()),
            ..ComposeOptions::default()
        },
    )?;
    let rate = target.rate;
    let total_frames = rate.frames_round(target.duration()).max(0) as usize;
    let max_samples = options.max_samples.max(2);
    let every = total_frames.div_ceil(max_samples).max(1);
    let frames: Vec<i64> = (0..total_frames as i64).step_by(every).collect();
    let aspect = target.width.max(1) as f64 / target.height.max(1) as f64;
    let fallback_cam = resting_scene_camera();

    let is_metric_yup = target
        .world
        .as_ref()
        .is_some_and(|w| w.frame == gauge_model::world::SpatialFrame::MetricYUp);
    let inv_mpfh = 1.0 / target.metres_per_frame_height().max(1e-6);
    let to_frame_heights = |mut cam: SceneCamera| -> SceneCamera {
        if is_metric_yup {
            let flip = |[x, y, z]: [f64; 3]| [x, -y, -z];
            let e = flip(cam.eye);
            cam.eye = [e[0] * inv_mpfh, e[1] * inv_mpfh, e[2] * inv_mpfh];
            cam.right = flip(cam.right);
            cam.down = flip(cam.down);
            cam.forward = flip(cam.forward);
        }
        cam
    };

    let effective_warp = options.warp.as_ref().or(target.warp.as_ref());
    let snapshots: Vec<FrameSnapshot> = frames
        .par_iter()
        .map(|&frame| {
            let obs_t = rate.time_of(frame);
            let eval_t = match effective_warp {
                Some(warp) => warp.eval(obs_t).max(Time::ZERO),
                None => obs_t,
            };
            let cam = compositor
                .camera_at(obs_t)
                .map(&to_frame_heights)
                .unwrap_or(fallback_cam);
            let world = compositor.in_depth(eval_t);
            let entities = world
                .clips
                .iter()
                .map(|clip| project_entity(clip, &cam, aspect))
                .collect();
            FrameSnapshot {
                time_sec: obs_t.seconds(),
                entities,
            }
        })
        .collect();

    Ok(report_snapshots(&snapshots, options))
}

/// Extract all spatiotemporal interaction events (overlaps, sub-frame Z-swaps, 3D contacts,
/// occlusions, and frame crossings) from an ordered sequence of [`FrameSnapshot`]s.
pub fn report_snapshots(snapshots: &[FrameSnapshot], options: &ReportOptions) -> InteractionReport {
    if snapshots.is_empty() {
        return InteractionReport::default();
    }

    let mut entity_set: BTreeSet<String> = BTreeSet::new();
    for snap in snapshots {
        for e in &snap.entities {
            entity_set.insert(e.id.clone());
        }
    }
    let entities: Vec<String> = entity_set.into_iter().collect();
    let id_to_idx: BTreeMap<&str, usize> = entities
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();

    // Index entities per frame for O(1) lookup.
    let per_frame: Vec<Vec<Option<&EntitySnapshot>>> = snapshots
        .iter()
        .map(|snap| {
            let mut row = vec![None; entities.len()];
            for e in &snap.entities {
                if let Some(&idx) = id_to_idx.get(e.id.as_str()) {
                    row[idx] = Some(e);
                }
            }
            row
        })
        .collect();

    let mut overlaps = Vec::new();
    let mut z_swaps = Vec::new();
    let mut contacts = Vec::new();

    // Pairwise sweep across all entity pairs (i < j).
    for i in 0..entities.len() {
        for j in (i + 1)..entities.len() {
            analyze_pair(
                &entities[i],
                &entities[j],
                snapshots,
                &per_frame,
                i,
                j,
                options.contact_margin,
                &mut overlaps,
                &mut z_swaps,
                &mut contacts,
            );
        }
    }

    // Per-entity occlusion intervals and camera frustum crossings.
    let mut occlusions = Vec::new();
    let mut frame_events = Vec::new();
    for i in 0..entities.len() {
        analyze_entity_visibility(
            &entities[i],
            i,
            &entities,
            snapshots,
            &per_frame,
            options.occlusion_threshold,
            &mut occlusions,
            &mut frame_events,
        );
    }

    // Deterministic chronological ordering.
    overlaps.sort_by(|x, y| {
        x.start_sec
            .total_cmp(&y.start_sec)
            .then_with(|| x.a.cmp(&y.a))
            .then_with(|| x.b.cmp(&y.b))
    });
    z_swaps.sort_by(|x, y| {
        x.at_sec
            .total_cmp(&y.at_sec)
            .then_with(|| x.a.cmp(&y.a))
            .then_with(|| x.b.cmp(&y.b))
    });
    contacts.sort_by(|x, y| {
        x.start_sec
            .total_cmp(&y.start_sec)
            .then_with(|| x.a.cmp(&y.a))
            .then_with(|| x.b.cmp(&y.b))
    });
    occlusions.sort_by(|x, y| {
        x.start_sec
            .total_cmp(&y.start_sec)
            .then_with(|| x.clip.cmp(&y.clip))
    });
    frame_events.sort_by(|x, y| {
        x.at_sec
            .total_cmp(&y.at_sec)
            .then_with(|| x.clip.cmp(&y.clip))
    });

    let summary_lines = build_summary(&overlaps, &z_swaps, &contacts, &occlusions, &frame_events);
    let duration_sec = snapshots
        .last()
        .zip(snapshots.first())
        .map_or(0.0, |(l, f)| (l.time_sec - f.time_sec).max(0.0));

    InteractionReport {
        sample_count: snapshots.len(),
        duration_sec,
        entities,
        overlaps,
        z_swaps,
        contacts,
        occlusions,
        frame_events,
        summary_lines,
    }
}

fn pair_screen_xy(a: Option<[f64; 4]>, b: Option<[f64; 4]>) -> Option<[f64; 2]> {
    let (ba, bb) = (a?, b?);
    let ix0 = ba[0].max(bb[0]);
    let iy0 = ba[1].max(bb[1]);
    let ix1 = ba[2].min(bb[2]);
    let iy1 = ba[3].min(bb[3]);
    let (u, v) = if ix1 > ix0 && iy1 > iy0 {
        (0.5 * (ix0 + ix1), 0.5 * (iy0 + iy1))
    } else {
        (
            0.25 * (ba[0] + ba[2] + bb[0] + bb[2]),
            0.25 * (ba[1] + ba[3] + bb[1] + bb[3]),
        )
    };
    (u.is_finite() && v.is_finite()).then_some([u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)])
}

#[expect(
    clippy::too_many_arguments,
    reason = "keeps pairwise sweep zero-allocation and flat"
)]
fn analyze_pair(
    name_a: &str,
    name_b: &str,
    snapshots: &[FrameSnapshot],
    per_frame: &[Vec<Option<&EntitySnapshot>>],
    idx_a: usize,
    idx_b: usize,
    contact_margin: f64,
    overlaps: &mut Vec<OverlapInterval>,
    z_swaps: &mut Vec<ZSwapEvent>,
    contacts: &mut Vec<ContactInterval>,
) {
    let mut cur_overlap: Option<OverlapInterval> = None;
    let mut cur_contact: Option<ContactInterval> = None;
    // Last sample with non-zero depth difference: (t, depth_b - depth_a, overlap_seen_since, min_gap_since).
    let mut last_nonzero_depth: Option<(f64, f64, bool, f64)> = None;

    for (frame_idx, snap) in snapshots.iter().enumerate() {
        let t = snap.time_sec;
        let (Some(ea), Some(eb)) = (per_frame[frame_idx][idx_a], per_frame[frame_idx][idx_b])
        else {
            if let Some(ov) = cur_overlap.take() {
                overlaps.push(ov);
            }
            if let Some(ct) = cur_contact.take() {
                contacts.push(ct);
            }
            last_nonzero_depth = None;
            continue;
        };

        let pin_xy = pair_screen_xy(ea.screen_box, eb.screen_box);
        let gap_3d = aabb_signed_gap(ea.aabb_min, ea.aabb_max, eb.aabb_min, eb.aabb_max);
        let in_contact = gap_3d <= contact_margin;
        match &mut cur_contact {
            Some(ct) if in_contact => {
                ct.end_sec = t;
                if gap_3d < ct.min_gap_3d {
                    ct.min_gap_3d = gap_3d;
                    ct.peak_at_sec = t;
                    ct.screen_xy = pin_xy;
                }
                ct.penetrates |= gap_3d < 0.0;
            }
            Some(_) => {
                if let Some(ct) = cur_contact.take() {
                    contacts.push(ct);
                }
            }
            None if in_contact => {
                cur_contact = Some(ContactInterval {
                    a: name_a.to_owned(),
                    b: name_b.to_owned(),
                    start_sec: t,
                    end_sec: t,
                    min_gap_3d: gap_3d,
                    peak_at_sec: t,
                    penetrates: gap_3d < 0.0,
                    screen_xy: pin_xy,
                });
            }
            None => {}
        }

        let iou = match (ea.screen_box, eb.screen_box) {
            (Some(ba), Some(bb)) if ea.in_frame && eb.in_frame => box_iou(ba, bb),
            _ => 0.0,
        };
        let is_overlapping = iou > 0.0;
        let depth_diff = eb.depth_mean - ea.depth_mean; // > 0 => A is in front of B
        let front_now = if depth_diff >= 0.0 { name_a } else { name_b };

        match &mut cur_overlap {
            Some(ov) if is_overlapping => {
                ov.end_sec = t;
                ov.is_3d_contact |= in_contact;
                if iou > ov.peak_iou {
                    ov.peak_iou = iou;
                    ov.peak_at_sec = t;
                    ov.front = front_now.to_owned();
                    ov.screen_xy = pin_xy;
                }
            }
            Some(_) => {
                if let Some(ov) = cur_overlap.take() {
                    overlaps.push(ov);
                }
            }
            None if is_overlapping => {
                cur_overlap = Some(OverlapInterval {
                    a: name_a.to_owned(),
                    b: name_b.to_owned(),
                    start_sec: t,
                    end_sec: t,
                    front: front_now.to_owned(),
                    peak_iou: iou,
                    peak_at_sec: t,
                    is_3d_contact: in_contact,
                    screen_xy: pin_xy,
                });
            }
            None => {}
        }

        // Aspect Graph codimension-1 Z-swap detection (handles both sub-frame and exact-sample zeros).
        if depth_diff.is_finite() && depth_diff.abs() > 1e-9 {
            if let Some((prev_t, prev_diff, ov_seen, min_gap)) = last_nonzero_depth
                && (ov_seen || is_overlapping)
                && prev_diff.signum() != depth_diff.signum()
            {
                let frac = prev_diff.abs() / (prev_diff.abs() + depth_diff.abs());
                let cross_t = prev_t + frac * (t - prev_t);
                let (was_front, now_front) = if prev_diff > 0.0 {
                    (name_a.to_owned(), name_b.to_owned())
                } else {
                    (name_b.to_owned(), name_a.to_owned())
                };
                z_swaps.push(ZSwapEvent {
                    a: name_a.to_owned(),
                    b: name_b.to_owned(),
                    at_sec: cross_t,
                    was_front,
                    now_front,
                    min_3d_gap: min_gap.min(gap_3d),
                    screen_xy: pin_xy,
                });
            }
            last_nonzero_depth = Some((t, depth_diff, is_overlapping, gap_3d));
        } else if let Some((_, _, ov_seen, min_gap)) = last_nonzero_depth.as_mut() {
            *ov_seen |= is_overlapping;
            *min_gap = (*min_gap).min(gap_3d);
        }
    }

    if let Some(ov) = cur_overlap {
        overlaps.push(ov);
    }
    if let Some(ct) = cur_contact {
        contacts.push(ct);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "keeps per-entity visibility scan flat"
)]
fn analyze_entity_visibility(
    clip_name: &str,
    idx: usize,
    all_names: &[String],
    snapshots: &[FrameSnapshot],
    per_frame: &[Vec<Option<&EntitySnapshot>>],
    occlusion_threshold: f64,
    occlusions: &mut Vec<OcclusionInterval>,
    frame_events: &mut Vec<FrameCrossingEvent>,
) {
    let mut prev_in_frame: Option<bool> = None;
    let mut cur_occ: Option<(f64, f64, f64, BTreeSet<String>)> = None;

    for (frame_idx, snap) in snapshots.iter().enumerate() {
        let t = snap.time_sec;
        let Some(me) = per_frame[frame_idx][idx] else {
            if let Some((s, e, peak, by)) = cur_occ.take() {
                occlusions.push(OcclusionInterval {
                    clip: clip_name.to_owned(),
                    hidden_by: by.into_iter().collect(),
                    start_sec: s,
                    end_sec: e,
                    duration_sec: (e - s).max(0.0),
                    max_hidden_share: peak,
                });
            }
            continue;
        };

        if let Some(was_in) = prev_in_frame
            && was_in != me.in_frame
        {
            frame_events.push(FrameCrossingEvent {
                clip: clip_name.to_owned(),
                at_sec: t,
                kind: if me.in_frame {
                    FrameCrossingKind::Entered
                } else {
                    FrameCrossingKind::Exited
                },
            });
        }
        prev_in_frame = Some(me.in_frame);

        let mut max_cover = 0.0f64;
        let mut hiders = Vec::new();
        if me.in_frame
            && let Some(my_box) = me.screen_box
        {
            let my_clipped = clip_to_frame(my_box);
            let my_area = box_area(my_clipped);
            if my_area > 1e-12 {
                // Collect closer overlapping boxes and estimate covered fraction (exact union over
                // single/multiple closer boxes via clamped sum bounded at 1.0, exact for 1 occluder).
                let mut total_cover = 0.0f64;
                for (other_idx, other_opt) in per_frame[frame_idx].iter().enumerate() {
                    if other_idx == idx {
                        continue;
                    }
                    let Some(other) = other_opt else {
                        continue;
                    };
                    if !other.in_frame || other.depth_mean >= me.depth_mean - 1e-9 {
                        continue;
                    }
                    let Some(ob) = other.screen_box else {
                        continue;
                    };
                    let inter = box_intersection_area(my_clipped, clip_to_frame(ob));
                    if inter > 0.0 {
                        let share = (inter / my_area).clamp(0.0, 1.0);
                        total_cover = (total_cover + share).min(1.0);
                        hiders.push(all_names[other_idx].clone());
                    }
                }
                max_cover = total_cover;
            }
        }

        let occluded = max_cover >= occlusion_threshold && !hiders.is_empty();
        match &mut cur_occ {
            Some((_, end_sec, peak, by)) if occluded => {
                *end_sec = t;
                *peak = peak.max(max_cover);
                by.extend(hiders);
            }
            Some(_) => {
                if let Some((s, e, peak, by)) = cur_occ.take() {
                    occlusions.push(OcclusionInterval {
                        clip: clip_name.to_owned(),
                        hidden_by: by.into_iter().collect(),
                        start_sec: s,
                        end_sec: e,
                        duration_sec: (e - s).max(0.0),
                        max_hidden_share: peak,
                    });
                }
            }
            None if occluded => {
                cur_occ = Some((t, t, max_cover, hiders.into_iter().collect()));
            }
            None => {}
        }
    }

    if let Some((s, e, peak, by)) = cur_occ {
        occlusions.push(OcclusionInterval {
            clip: clip_name.to_owned(),
            hidden_by: by.into_iter().collect(),
            start_sec: s,
            end_sec: e,
            duration_sec: (e - s).max(0.0),
            max_hidden_share: peak,
        });
    }
}

fn build_summary(
    overlaps: &[OverlapInterval],
    z_swaps: &[ZSwapEvent],
    contacts: &[ContactInterval],
    occlusions: &[OcclusionInterval],
    frame_events: &[FrameCrossingEvent],
) -> Vec<String> {
    let mut lines = Vec::new();
    for ov in overlaps {
        lines.push(format!(
            "{:.2}s..{:.2}s overlap({}, {}): front={}, 3d_contact={}, peak_iou={:.2}",
            ov.start_sec, ov.end_sec, ov.a, ov.b, ov.front, ov.is_3d_contact, ov.peak_iou
        ));
    }
    for zs in z_swaps {
        lines.push(format!(
            "{:.2}s z_swap({}, {}): {} -> {} in front (3d_gap={:.3})",
            zs.at_sec, zs.a, zs.b, zs.was_front, zs.now_front, zs.min_3d_gap
        ));
    }
    for ct in contacts {
        let tag = if ct.penetrates { "penetrates" } else { "near" };
        lines.push(format!(
            "{:.2}s..{:.2}s contact({}, {}): min_gap={:.3} ({tag})",
            ct.start_sec, ct.end_sec, ct.a, ct.b, ct.min_gap_3d
        ));
    }
    for oc in occlusions {
        lines.push(format!(
            "{:.2}s..{:.2}s occluded({}): by=[{}], max={:.0}%",
            oc.start_sec,
            oc.end_sec,
            oc.clip,
            oc.hidden_by.join(","),
            oc.max_hidden_share * 100.0
        ));
    }
    for fe in frame_events {
        let verb = match fe.kind {
            FrameCrossingKind::Entered => "entered",
            FrameCrossingKind::Exited => "exited",
        };
        lines.push(format!("{:.2}s frame_{verb}({})", fe.at_sec, fe.clip));
    }
    lines
}

/// Signed separation between two 3D AABBs: positive Euclidean gap when disjoint, negative
/// minimum overlap depth when penetrating.
fn aabb_signed_gap(a_min: [f64; 3], a_max: [f64; 3], b_min: [f64; 3], b_max: [f64; 3]) -> f64 {
    let mut sep_sq = 0.0f64;
    let mut max_neg = f64::NEG_INFINITY;
    let mut disjoint = false;
    for k in 0..3 {
        let d1 = b_min[k] - a_max[k];
        let d2 = a_min[k] - b_max[k];
        let d = d1.max(d2);
        if d > 0.0 {
            disjoint = true;
            sep_sq += d * d;
        } else {
            max_neg = max_neg.max(d);
        }
    }
    if disjoint {
        sep_sq.sqrt()
    } else {
        max_neg
    }
}

fn clip_to_frame(b: [f64; 4]) -> [f64; 4] {
    [
        b[0].clamp(0.0, 1.0),
        b[1].clamp(0.0, 1.0),
        b[2].clamp(0.0, 1.0),
        b[3].clamp(0.0, 1.0),
    ]
}

fn box_area(b: [f64; 4]) -> f64 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

fn box_intersection_area(a: [f64; 4], b: [f64; 4]) -> f64 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    w * h
}

fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let inter = box_intersection_area(a, b);
    if inter <= 0.0 {
        return 0.0;
    }
    let union = box_area(a) + box_area(b) - inter;
    if union > 1e-12 {
        inter / union
    } else {
        0.0
    }
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_screen_overlap_from_3d_contact_and_locates_subframe_z_swap() {
        let cam = resting_scene_camera();
        let aspect = 16.0 / 9.0;

        // Three entities over t in [0.0, 1.0] (11 samples, dt = 0.1s):
        // - `crate`: static large box at (0, 0, 1.5), half-size 0.25.
        // - `red_ball`: moves from (-0.5, 0, 0.2) to (+0.5, 0, 0.2) — passes IN FRONT of crate
        //   with screen overlap but NO 3D contact (z gap > 0.9).
        // - `blue_ball`: moves from (-0.1, 0, 0.45) to (+0.1, 0, -0.05) — crosses `red_ball`
        //   depth z = 0.2 at exact sub-frame time t = 0.5s AND collides in 3D with `red_ball`!
        let mut snapshots = Vec::new();
        for step in 0..=10 {
            let t = step as f64 * 0.1;
            let red_x = -0.5 + 1.0 * t;
            let blue_x = -0.1 + 0.2 * t;
            let blue_z = 0.45 - 0.5 * t; // crosses 0.2 at exact t = 0.50s
            snapshots.push(FrameSnapshot {
                time_sec: t,
                entities: vec![
                    snapshot_aabb(
                        "crate",
                        [-0.25, -0.25, 1.25],
                        [0.25, 0.25, 1.75],
                        &cam,
                        aspect,
                    ),
                    snapshot_aabb(
                        "red_ball",
                        [red_x - 0.1, -0.1, 0.1],
                        [red_x + 0.1, 0.1, 0.3],
                        &cam,
                        aspect,
                    ),
                    snapshot_aabb(
                        "blue_ball",
                        [blue_x - 0.1, -0.1, blue_z - 0.1],
                        [blue_x + 0.1, 0.1, blue_z + 0.1],
                        &cam,
                        aspect,
                    ),
                ],
            });
        }

        let report = report_snapshots(&snapshots, &ReportOptions::default());

        // 1. red_ball vs crate: screen overlap present, front == red_ball, is_3d_contact == false.
        let red_crate = report
            .overlaps
            .iter()
            .find(|o| {
                (o.a == "crate" && o.b == "red_ball") || (o.a == "red_ball" && o.b == "crate")
            })
            .expect("red_ball overlaps crate on screen");
        assert_eq!(red_crate.front, "red_ball");
        assert!(!red_crate.is_3d_contact);

        // 2. red_ball vs blue_ball: both screen overlap AND true 3D contact/penetration.
        let red_blue_ov = report
            .overlaps
            .iter()
            .find(|o| {
                (o.a == "blue_ball" && o.b == "red_ball")
                    || (o.a == "red_ball" && o.b == "blue_ball")
            })
            .expect("red_ball overlaps blue_ball");
        assert!(red_blue_ov.is_3d_contact);
        let red_blue_ct = report
            .contacts
            .iter()
            .find(|c| {
                (c.a == "blue_ball" && c.b == "red_ball")
                    || (c.a == "red_ball" && c.b == "blue_ball")
            })
            .expect("red_ball contacts blue_ball in 3D");
        assert!(red_blue_ct.penetrates);

        // 3. Exact on-sample Z-swap between red_ball and blue_ball at t = 0.50s.
        let swap = report
            .z_swaps
            .iter()
            .find(|z| {
                (z.a == "blue_ball" && z.b == "red_ball")
                    || (z.a == "red_ball" && z.b == "blue_ball")
            })
            .expect("red_ball and blue_ball swap depth order");
        assert!((swap.at_sec - 0.5).abs() < 1e-9, "swap={swap:?}");
        assert_eq!(swap.was_front, "red_ball");
        assert_eq!(swap.now_front, "blue_ball");
        assert!(!report.summary_lines.is_empty());
    }

    #[test]
    fn detects_exact_subframe_z_swap_occlusion_and_frame_exit() {
        let cam = resting_scene_camera();
        let aspect = 16.0 / 9.0;

        // Sample at dt = 0.2s (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        // - `shield`: large static box at z = 0.0, covering center screen.
        // - `probe`: small box moving in depth from z = -0.35 (in front) to z = +0.65 (behind)
        //   at constant rate 1.0/s -> exact Z-swap at t = 0.35s (strictly between 0.2s and 0.4s!),
        //   then fully occluded behind `shield`, then moves far right out of frame at t = 1.0s.
        let mut snapshots = Vec::new();
        for step in 0..=5 {
            let t = step as f64 * 0.2;
            let probe_z = -0.35 + 1.0 * t;
            let probe_x = if step == 5 { 4.0 } else { 0.0 };
            snapshots.push(FrameSnapshot {
                time_sec: t,
                entities: vec![
                    snapshot_aabb(
                        "shield",
                        [-0.3, -0.3, -0.05],
                        [0.3, 0.3, 0.05],
                        &cam,
                        aspect,
                    ),
                    snapshot_aabb(
                        "probe",
                        [probe_x - 0.05, -0.05, probe_z - 0.05],
                        [probe_x + 0.05, 0.05, probe_z + 0.05],
                        &cam,
                        aspect,
                    ),
                ],
            });
        }

        let report = report_snapshots(&snapshots, &ReportOptions::default());

        // Exact sub-frame Z-swap at t = 0.35s.
        assert_eq!(report.z_swaps.len(), 1, "z_swaps={:?}", report.z_swaps);
        assert!((report.z_swaps[0].at_sec - 0.35).abs() < 1e-9);
        assert_eq!(report.z_swaps[0].was_front, "probe");
        assert_eq!(report.z_swaps[0].now_front, "shield");

        // Heavy occlusion of `probe` behind `shield` on [0.4, 0.8].
        let occ = report
            .occlusions
            .iter()
            .find(|o| o.clip == "probe")
            .expect("probe occluded by shield");
        assert_eq!(occ.hidden_by, vec!["shield".to_owned()]);
        assert!(occ.max_hidden_share >= 0.99);
        assert!((occ.duration_sec - 0.4).abs() < 1e-9);

        // Frame exit at t = 1.0s.
        assert!(report.frame_events.iter().any(|e| e.clip == "probe"
            && e.kind == FrameCrossingKind::Exited
            && (e.at_sec - 1.0).abs() < 1e-9));
    }

    #[test]
    fn report_project_analyzes_gauge_document_3d_meshes() {
        let doc = r#"gauge 1
project name="interaction"
sequence main rate=24 size=1280x720
  track V1 video
    clip back gen=mesh@1 at=0f dur=24f
      set kind=box width=0.4 height=0.4 length=0.2 x=0 y=0 z=1.5
  track V2 video
    clip front gen=mesh@1 at=0f dur=24f
      set kind=sphere width=0.2 height=0.2 length=0.2 x={0f:-0.4 23f:0.4} y=0 z=0.2
"#;
        let project = gauge_lang::parse_document(doc, Catalog::bundled())
            .expect("valid gauge doc")
            .project;
        let report = report_project(&project, Some("main"), &ReportOptions::default())
            .expect("interaction report");
        assert!(report.sample_count >= 20);
        assert_eq!(report.entities, vec!["back".to_owned(), "front".to_owned()]);
        let ov = report
            .overlaps
            .iter()
            .find(|o| o.a == "back" && o.b == "front")
            .expect("front ball crosses in front of back box");
        assert_eq!(ov.front, "front");
        assert!(!ov.is_3d_contact);
    }

    #[test]
    fn report_project_analyzes_trackless_layer_p_visual_meshes() {
        use gauge_geom::graph::{GeoGraphSpec, GeoNode, GeoOp};
        use gauge_model::time::FLICKS_PER_SECOND;
        use gauge_model::world::{
            AnnotationInterpolation, AnnotationOrigin, AnnotationValue, ControlAnnotation,
            ObserverCut, OutputGraph, PhysicsDomainSpec, PhysicsSystem, SensorDecl, SensorKind,
            World,
        };
        use gauge_model::{ColorSpace, Id, Rate, Sequence};

        let unit_box = |size: [f64; 3]| {
            Some(GeoGraphSpec {
                nodes: vec![GeoNode {
                    id: "seed".to_owned(),
                    op: GeoOp::SeedBox {
                        size,
                        divs: [1, 1, 1],
                    },
                }],
                output: "seed".to_owned(),
            })
        };

        let mut phys = PhysicsSystem::default();
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "back".into(),
            asset_path: None,
            geo_graph: unit_box([0.8, 0.8, 0.4]),
            pose: gauge_geom::lie::Se3::from_translation([0.0, 0.0, -3.5]),
            scale: [1.0, 1.0, 1.0],
            is_environment_shell: false,
            material_override: None,
            props: None,
        });
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "front".into(),
            asset_path: None,
            geo_graph: unit_box([0.5, 0.5, 0.5]),
            pose: gauge_geom::lie::Se3::from_translation([-1.2, 0.0, -1.5]),
            scale: [1.0, 1.0, 1.0],
            is_environment_shell: false,
            material_override: None,
            props: None,
        });
        phys.sensors.push(SensorDecl {
            id: "cam0".into(),
            kind: SensorKind::Camera,
            pose: gauge_geom::lie::Se3::from_translation([0.0, 0.0, 2.0]),
            mount_domain: None,
            width: Some(1280),
            height: Some(720),
            fov_y_deg: Some(45.0),
            toric: None,
        });
        phys.annotations.push(ControlAnnotation {
            id: "front_slide".into(),
            domain: "front".into(),
            port: "pose".into(),
            t_flicks: 0,
            duration_flicks: Some(FLICKS_PER_SECOND),
            value: AnnotationValue::Se3Spline(vec![
                (0, gauge_geom::lie::Se3::from_translation([-1.2, 0.0, -1.5])),
                (
                    FLICKS_PER_SECOND,
                    gauge_geom::lie::Se3::from_translation([1.2, 0.0, -1.5]),
                ),
            ]),
            interpolation: AnnotationInterpolation::Linear,
            origin: AnnotationOrigin::UserControl,
            tags: Default::default(),
        });
        let mut out = OutputGraph::default();
        out.cuts.push(ObserverCut {
            id: "c0".into(),
            observer_id: "cam0".into(),
            out_start_flicks: 0,
            world_start_flicks: 0,
            duration_flicks: FLICKS_PER_SECOND,
            ..ObserverCut::default()
        });
        let mut world = World::metric_y_up();
        world.physics = Some(Box::new(phys));
        world.output = Some(Box::new(out));
        let seq = Sequence {
            id: Id::new("main").unwrap(),
            name: "main".into(),
            rate: Rate::new(24, 1).unwrap(),
            drop_frame: false,
            width: 1280,
            height: 720,
            sample_rate: 48_000,
            color: ColorSpace::Rec709,
            start: Time::ZERO,
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            warp: None,
            world: Some(world),
        };
        let mut project = Project::default();
        project.sequences.push(seq);

        let report = report_project(&project, Some("main"), &ReportOptions::default())
            .expect("trackless layer-p interaction report");
        assert!(report.sample_count >= 20);
        assert_eq!(report.entities, vec!["back".to_owned(), "front".to_owned()]);
        let ov = report
            .overlaps
            .iter()
            .find(|o| o.a == "back" && o.b == "front")
            .expect("front box overlaps back box on screen");
        assert_eq!(ov.front, "front");
        assert!(!ov.is_3d_contact);
    }
}
