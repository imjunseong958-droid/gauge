//! 3D viewport & visual-odometry planning helpers of the agent MCP harness:
//! - O(1) hard-edged `Pass::Ids` pixel picking (`pick_clip_at_sequence_with_catalog`).
//! - Zero-model GRIC SO(3)/SE(3) moving-camera tracking with automatic existing camera track
//!   reuse and fresh non-retired clip ID allocation (`plan_track_camera_resolved`).

use gauge_compose::{Accel, ComposeOptions, Compositor, Pass};
use gauge_engine::analysis::camera_track::{
    track_sequence_camera, CameraShotResult, CameraTrackResult, CameraTrackSpec,
};
use gauge_model::{Catalog, Content, Project, Time, TrackKind};
use std::borrow::Cow;
use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;

/// Maximum pick buffer width in pixels; fast enough for interactive clicks (<15 ms) while
/// preserving crisp hard-edge silhouettes for 3D meshes.
const PICK_MAX_WIDTH: f64 = 320.0;

/// Maximum per-channel sum RGB distance when matching a sampled `Pass::Ids` pixel to a clip ID
/// color (`ID_COLORS` are widely separated in RGB space, so `<= 6` prevents false hits).
const ID_MATCH_TOLERANCE: i32 = 6;

/// O(1) pixel picking in `sequence` (or the first sequence when `None`) at `at` seconds using
/// Gauge's hard-edged `Pass::Ids` pass. `x_norm` and `y_norm` are normalized `[0.0, 1.0]` canvas
/// coordinates (top-left origin).
pub fn pick_clip_at_sequence_with_catalog(
    project: &Project,
    catalog: &Catalog,
    sequence: Option<&str>,
    at: f64,
    x_norm: f64,
    y_norm: f64,
) -> Result<Option<String>, String> {
    if !at.is_finite() || at < 0.0 || !x_norm.is_finite() || !y_norm.is_finite() {
        return Err("pick coordinates and time must be finite (at >= 0)".to_owned());
    }
    let Some(seq) = sequence
        .and_then(|id| project.sequence(id))
        .or_else(|| project.sequences.first())
    else {
        return Ok(None);
    };
    let options = ComposeOptions {
        sequence: Some(seq.id.as_str().to_owned()),
        pass: Pass::Ids,
        hard_edges: true,
        accel: Accel::Never,
        ..ComposeOptions::default()
    };
    let compositor = Compositor::new(project, catalog, &options).map_err(|err| err.to_string())?;
    let id_colors = compositor.ids();
    if id_colors.is_empty() {
        return Ok(None);
    }
    let (cw, _) = compositor.size();
    let scale = (PICK_MAX_WIDTH / f64::from(cw.max(1))).min(1.0);
    let frame = compositor.frame(Time::from_seconds(at.max(0.0)).unwrap_or(Time::ZERO), scale);
    if frame.width == 0 || frame.height == 0 || frame.rgba.len() < 4 {
        return Ok(None);
    }

    let cx = ((x_norm.clamp(0.0, 1.0) * f64::from(frame.width - 1)).round() as i32)
        .clamp(0, frame.width as i32 - 1);
    let cy = ((y_norm.clamp(0.0, 1.0) * f64::from(frame.height - 1)).round() as i32)
        .clamp(0, frame.height as i32 - 1);

    // Sample center pixel first, then 8-connected neighbors in case the click landed on a 1px
    // quantization boundary between two meshes or at the silhouette edge.
    const OFFSETS: [(i32, i32); 9] = [
        (0, 0),
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    for (dx, dy) in OFFSETS {
        let px = cx + dx;
        let py = cy + dy;
        if px < 0 || py < 0 || px >= frame.width as i32 || py >= frame.height as i32 {
            continue;
        }
        let idx = ((py as u32 * frame.width + px as u32) as usize) * 4;
        if idx + 3 >= frame.rgba.len() {
            continue;
        }
        let rgb = [frame.rgba[idx], frame.rgba[idx + 1], frame.rgba[idx + 2]];
        if rgb[0] < 8 && rgb[1] < 8 && rgb[2] < 8 {
            continue;
        }
        let matched = id_colors
            .iter()
            .filter_map(|(id, color)| {
                let dist = (i32::from(rgb[0]) - i32::from(color[0])).abs()
                    + (i32::from(rgb[1]) - i32::from(color[1])).abs()
                    + (i32::from(rgb[2]) - i32::from(color[2])).abs();
                (dist <= ID_MATCH_TOLERANCE).then_some((dist, id))
            })
            .min_by_key(|(dist, _)| *dist);
        if let Some((_, id)) = matched {
            return Ok(Some(id.clone()));
        }
    }
    Ok(None)
}

/// How existing 3D overlay clips (`gen=mesh`, `gen=camera`) are treated before visual odometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraStripPolicy {
    /// Strip `gen=mesh` and `gen=camera` when the sequence holds real video `Content::Media`
    /// (agent default: preserves pure-3D synthetic test scenes with animated cameras).
    AutoVideoMedia,
    /// Explicitly strip (`true`) or preserve (`false`) `gen=mesh` and `gen=camera`.
    Explicit(bool),
}

/// Parameters for [`plan_track_camera_resolved`].
#[derive(Clone, Debug)]
pub struct TrackCameraParams {
    pub from: Option<Time>,
    pub to: Option<Time>,
    pub max_frames: Option<usize>,
    pub fov: Option<f64>,
    pub exclude_bbox: Option<[f64; 4]>,
    pub track: Option<String>,
    pub clip: Option<String>,
    pub work_width: Option<u32>,
    pub split_cuts: bool,
    pub strip_policy: CameraStripPolicy,
}

impl Default for TrackCameraParams {
    fn default() -> Self {
        Self {
            from: None,
            to: None,
            max_frames: None,
            fov: None,
            exclude_bbox: None,
            track: None,
            clip: None,
            work_width: None,
            split_cuts: true,
            strip_policy: CameraStripPolicy::AutoVideoMedia,
        }
    }
}

/// Outcome of [`plan_track_camera_resolved`].
#[derive(Debug)]
pub struct TrackCameraOutcome {
    pub result: CameraTrackResult,
    pub background_only: bool,
    pub camera_clips: Vec<String>,
    pub shot_groups: usize,
}

/// Chronological clip IDs and distinct visual-location group count across tracked shots.
pub fn summarize_shots(shots: &[CameraShotResult]) -> (Vec<String>, usize) {
    let mut ordered: Vec<&CameraShotResult> = shots.iter().collect();
    ordered.sort_by(|a, b| {
        a.start_secs
            .total_cmp(&b.start_secs)
            .then_with(|| a.index.cmp(&b.index))
    });
    let camera_clips = ordered.iter().map(|s| s.clip_id.clone()).collect();
    let shot_groups = ordered
        .iter()
        .map(|s| s.shot_group)
        .collect::<BTreeSet<_>>()
        .len();
    (camera_clips, shot_groups)
}

/// Allocate the next free `cam{N}` clip ID that is neither currently in `project` nor retired.
pub fn next_camera_clip_id(project: &Project) -> String {
    let taken: HashSet<&str> = project
        .ids()
        .map(|id| id.as_str())
        .chain(project.retired.iter().map(|id| id.as_str()))
        .collect();
    let mut n = 1usize;
    loop {
        let cand = format!("cam{n}");
        if !taken.contains(cand.as_str()) {
            return cand;
        }
        n += 1;
    }
}

/// Plan a zero-model GRIC SO(3)/SE(3) camera track on a media-resolved `project`.
///
/// Reuses an existing `gen=camera` track when `params.track` is omitted (falling back to
/// `"V_cam"`), and allocates a fresh non-retired `cam{N}` clip ID when `params.clip` is omitted
/// so re-running camera tracking never collides on `id.taken` / `id.retired`.
pub fn plan_track_camera_resolved(
    resolved: &Project,
    catalog: Arc<Catalog>,
    dir: &Path,
    sequence: Option<&str>,
    params: &TrackCameraParams,
) -> Result<TrackCameraOutcome, gauge_engine::EngineError> {
    let seq = match sequence {
        Some(sid) => resolved
            .sequences
            .iter()
            .find(|s| s.id.as_str() == sid)
            .ok_or_else(|| gauge_engine::EngineError::msg(format!("unknown sequence `{sid}`")))?,
        None => resolved
            .sequences
            .first()
            .ok_or_else(|| gauge_engine::EngineError::msg("project has no sequence"))?,
    };
    let seq_id = seq.id.as_str();

    let existing_cam_track = seq
        .tracks
        .iter()
        .find(|t| {
            t.clips.iter().any(
                |c| matches!(&c.content, Content::Generator { fx, .. } if fx.as_str() == "camera"),
            )
        })
        .map(|t| t.id.as_str().to_owned());

    let track_id = params
        .track
        .clone()
        .or(existing_cam_track)
        .unwrap_or_else(|| "V_cam".to_owned());
    let clip_id = params
        .clip
        .clone()
        .unwrap_or_else(|| next_camera_clip_id(resolved));
    let reserved_ids: Vec<String> = resolved
        .ids()
        .map(|id| id.as_str().to_owned())
        .chain(resolved.retired.iter().map(|id| id.as_str().to_owned()))
        .collect();

    let mut spec = CameraTrackSpec {
        from: params.from,
        to: params.to,
        fov: params.fov.filter(|v| v.is_finite()),
        exclude_bbox: params.exclude_bbox,
        track_id,
        clip_id,
        split_cuts: params.split_cuts,
        project_dir: Some(dir.to_path_buf()),
        catalog: Some(catalog),
        reserved_ids,
        ..CameraTrackSpec::default()
    };
    if let Some(m) = params.max_frames {
        spec.max_frames = m.clamp(3, 240);
    }
    if let Some(ww) = params.work_width {
        spec.work_width = ww;
    }

    let (strip_camera, strip_meshes, background_only) = match params.strip_policy {
        CameraStripPolicy::AutoVideoMedia => {
            let has_video_media = seq.tracks.iter().any(|track| {
                track.kind == TrackKind::Video
                    && track.clips.iter().any(|clip| {
                        matches!(&clip.content, Content::Media { media, .. }
                            if resolved.media(media.as_str()).is_some_and(|m| m.video.is_some()))
                    })
            }) || seq.world.as_ref().is_some_and(|w| {
                w.physics.as_deref().is_some_and(|p| {
                    p.media_sources.iter().any(|ms| {
                        ms.enabled
                            && matches!(
                                ms.kind,
                                gauge_model::world::MediaSourceKind::BackdropPlate
                                    | gauge_model::world::MediaSourceKind::VideoScreen
                            )
                    })
                })
            });
            (has_video_media, has_video_media, has_video_media)
        }
        CameraStripPolicy::Explicit(bg) => (bg, bg, bg),
    };

    let track_project: Cow<'_, Project> = if strip_camera || strip_meshes {
        let mut stripped = resolved.clone();
        if let Some(s) = stripped
            .sequences
            .iter_mut()
            .find(|s| s.id.as_str() == seq_id)
        {
            for track in &mut s.tracks {
                track.clips.retain(|c| {
                    !matches!(&c.content, Content::Generator { fx, .. }
                        if (strip_camera && fx == "camera") || (strip_meshes && fx == "mesh"))
                });
            }
            if let Some(phys) = s.world.as_mut().and_then(|w| w.physics.as_deref_mut()) {
                if strip_meshes {
                    phys.domains.retain(|d| {
                        !matches!(
                            d,
                            gauge_model::world::PhysicsDomainSpec::VisualMesh { .. }
                                | gauge_model::world::PhysicsDomainSpec::VisualText { .. }
                        )
                    });
                }
                if strip_camera {
                    let cam_ids: std::collections::HashSet<String> = phys
                        .sensors
                        .iter()
                        .filter(|sn| sn.kind == gauge_model::world::SensorKind::Camera)
                        .map(|sn| sn.id.clone())
                        .collect();
                    for sn in &mut phys.sensors {
                        if sn.kind == gauge_model::world::SensorKind::Camera {
                            sn.pose = gauge_geom::lie::Se3::IDENTITY;
                            sn.toric = None;
                        }
                    }
                    phys.annotations.retain(|a| !cam_ids.contains(&a.domain));
                }
            }
        }
        Cow::Owned(stripped)
    } else {
        Cow::Borrowed(resolved)
    };

    let result = track_sequence_camera(&track_project, Some(seq_id), &spec)?;
    let (camera_clips, shot_groups) = summarize_shots(&result.shots);
    Ok(TrackCameraOutcome {
        result,
        background_only,
        camera_clips,
        shot_groups,
    })
}
