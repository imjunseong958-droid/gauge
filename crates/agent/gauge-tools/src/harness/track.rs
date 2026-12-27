//! `look` with `track`: where a point, a surface, or an object of the program's picture goes,
//! or where the camera went, as keyframes and the line that sets a clip to follow it.

use super::tools::{LookInput, TrackCameraInput};
use super::{program, program_position, SCOPE_WIDTH};
use crate::{engine_error, GaugeMcpRouter, McpCode, McpError};
use gauge_model::{Project, Sequence};
use serde_json::{json, Value};

/// The most frames one `track` follows.
const MAX_TRACK_FRAMES: i64 = gauge_shots::tracks::MOST_FRAMES;

/// The most places in the world a solved camera offers to pin to.
const MOST_PINS: usize = 24;

/// How far a followed point may stray from the keyframes it is written with, in pixels of the frame
/// it was followed on: finer than that is the tracker's own jitter.
const TRACK_TOLERANCE_PIXELS: f64 = gauge_shots::tracks::POINT_TOLERANCE;

impl GaugeMcpRouter {
    /// Where a point of the program's picture goes over `from`–`to`.
    pub(super) fn program_track(
        &self,
        project: &Project,
        revision: u64,
        input: &LookInput,
    ) -> Result<Value, McpError> {
        let Some(track) = &input.track else {
            return Err(McpError::new(McpCode::InvalidArguments, "nothing to track"));
        };
        let sequence = program(project, input.sequence.as_deref())?;
        let duration = sequence.duration();
        let whole = track
            .clip
            .as_deref()
            .filter(|id| super::tx::world::world_entity_exists(sequence, id))
            .map(|_| (gauge_model::Time::ZERO, duration));
        let (from, to) = match (&input.from, &input.to, whole) {
            (Some(from), Some(to), _) => (
                program_position(project, sequence, from)?,
                program_position(project, sequence, to)?,
            ),
            (None, None, Some(whole)) => whole,
            _ => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "track needs `from` and `to`, or a world entity `clip` of the sequence",
                ))
            }
        };
        if from.is_negative() || to > duration || to <= from {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`from`–`to` is not a range of sequence `{}`", sequence.id),
            ));
        }
        let object = !track.inside.is_empty() || track.bbox.is_some();
        let point = match (track.x, track.y, track.corners, object, track.camera) {
            (Some(x), Some(y), None, false, false) => Some([x, y]),
            (None, None, Some(_), false, false)
            | (None, None, None, true, false)
            | (None, None, None, false, true) => None,
            _ => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "give `x` and `y` to follow a point, `corners` to follow a surface, `inside` or `box` to follow an object, or `camera` to solve the camera",
                ))
            }
        };
        if let Some(fov) = track.fov
            && (!track.camera || !(1.0..=170.0).contains(&fov))
        {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`fov` goes with `camera`, from 1 to 170 degrees",
            ));
        }
        if !object && !track.outside.is_empty() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`outside` goes with `inside` or `box`",
            ));
        }
        let within = |value: &f64| (0.0..=1.0).contains(value);
        let all_within = point
            .iter()
            .chain(track.corners.iter().flatten())
            .chain(&track.inside)
            .chain(&track.outside)
            .flatten()
            .chain(track.bbox.iter().flatten())
            .all(within);
        if !all_within {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`x` and `y` run 0 to 1 across the frame",
            ));
        }
        let rate = sequence.rate;
        let frame = rate.frame_duration().flicks();
        let first = from.flicks().div_euclid(frame);
        let count = (to.flicks() - from.flicks()).div_euclid(frame).max(1);
        if count > MAX_TRACK_FRAMES {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("track follows at most {MAX_TRACK_FRAMES} frames at a time"),
            ));
        }
        if let Some(id) = track.clip.as_deref()
            && !super::tx::world::world_entity_exists(sequence, id)
        {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("no world entity `{id}` in sequence `{}`", sequence.id),
            ));
        }
        let catalog = self.catalog();
        let mut resolved = project.clone();
        gauge_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        if point.is_some()
            && let Some(target_id) = track.clip.as_deref()
            && let Some(s) = resolved.sequences.iter_mut().find(|s| s.id == sequence.id)
            && let Some(phys) = s.world.as_mut().and_then(|w| w.physics.as_deref_mut())
        {
            phys.domains.retain(|d| d.id() != target_id);
            phys.media_sources.retain(|m| m.id != target_id);
        }
        let scale = (SCOPE_WIDTH / f64::from(sequence.width.max(1))).min(1.0);
        let id = sequence.id.as_str();
        let drawer =
            gauge_engine::render::still::drawer_with_catalog(&resolved, &catalog, Some(id))
                .map_err(|error| McpError::new(McpCode::RenderFailed, error.to_string()))?;
        let read = |index: usize| {
            let at = rate.time_of(first + index as i64);
            let at = if at >= duration { to } else { at };
            let frame = drawer.frame(at, scale);
            Some((frame.width as usize, frame.height as usize, frame.rgba))
        };
        let drawn_width = f64::from(sequence.width.max(1)) * scale;
        let origin = first;
        if track.camera {
            let frames = if to >= duration { count } else { count + 1 } as usize;
            let solved = gauge_track::camera::solve(frames, track.fov, read);
            let mut result = json!({
                "sequence": sequence.id.to_string(),
                "revision": revision,
                "frames": frames,
            });
            match solved {
                Ok(shot) => solved_camera(
                    &shot,
                    (project, sequence),
                    track.clip.as_deref(),
                    first,
                    scale,
                    &mut result,
                ),
                Err(why) => {
                    result["solved"] = json!(false);
                    result["reason"] = json!(why.to_string());
                }
            }
            return Ok(result);
        }
        if object {
            let hints = gauge_track::Hints {
                inside: track.inside.clone(),
                outside: track.outside.clone(),
                bbox: track.bbox,
            };
            let followed = gauge_track::follow_object(count as usize + 1, &hints, read);
            let pixels = f64::from(sequence.width);
            let cut = gauge_shots::tracks::outline(&followed, first - origin, drawn_width, pixels);
            let (followed, kept, outline) = (cut.followed, cut.kept, cut.points);
            let rounded = |value: f64| (value * 10_000.0).round() / 10_000.0;
            let result = json!({
                "sequence": sequence.id.to_string(),
                "revision": revision,
                "frames": followed.outlines.len(),
                "lostAt": followed.lost_at.map(|index| format!("{}f", first + index as i64)),
                "keyframes": kept.len(),
                "corners": followed.outlines.first().map_or(0, Vec::len),
                "area": followed.areas.last().map(|area| rounded(*area)),
                "outline": outline,
            });
            return Ok(result);
        }
        if let Some(corners) = track.corners {
            let followed = gauge_track::follow_plane(count as usize + 1, corners, read);
            let kept = gauge_track::simplified_quads(
                &followed.quads,
                TRACK_TOLERANCE_PIXELS / drawn_width,
            );
            let rounded = |value: f64| (value * 100_000.0).round() / 100_000.0;
            let words: Vec<String> = kept
                .iter()
                .map(|index| {
                    let corners: Vec<String> = followed.quads[*index]
                        .iter()
                        .map(|corner| format!("{},{}", rounded(corner[0]), rounded(corner[1])))
                        .collect();
                    format!("{}f:{}", first + *index as i64 - origin, corners.join(";"))
                })
                .collect();
            let result = json!({
                "sequence": sequence.id.to_string(),
                "revision": revision,
                "frames": followed.quads.len(),
                "lostAt": followed.lost_at.map(|index| format!("{}f", first + index as i64)),
                "quads": kept.iter().map(|index| json!({
                    "frame": first + *index as i64,
                    "corners": followed.quads[*index].map(|corner| corner.map(rounded)),
                    "agreeing": followed.agreeing[*index],
                })).collect::<Vec<_>>(),
                "outline": format!("{{{}}}", words.join(" ")),
            });
            return Ok(result);
        }
        let point =
            point.ok_or_else(|| McpError::new(McpCode::InvalidArguments, "nothing to follow"))?;
        let followed = gauge_track::follow(count as usize + 1, point, read);
        let (kept, x, y) = gauge_shots::tracks::point_keys(&followed, first - origin, drawn_width);
        let result = json!({
            "sequence": sequence.id.to_string(),
            "revision": revision,
            "frames": followed.points.len(),
            "lostAt": followed.lost_at.map(|index| format!("{}f", first + index as i64)),
            "points": kept.iter().map(|index| {
                let point = &followed.points[*index];
                json!({
                    "frame": first + *index as i64,
                    "x": (point.x * 10_000.0).round() / 10_000.0,
                    "y": (point.y * 10_000.0).round() / 10_000.0,
                    "confidence": (point.confidence * 100.0).round() / 100.0,
                })
            }).collect::<Vec<_>>(),
            "x": x,
            "y": y,
        });
        Ok(result)
    }

    /// Handle `look(trackCamera=...)`: zero-model GRIC SO(3)/SE(3) moving-camera tracking.
    pub(super) fn look_track_camera(
        &self,
        project: &Project,
        sequence: Option<&str>,
        revision: u64,
        proposal: Option<&str>,
        tc: &TrackCameraInput,
    ) -> Result<Value, McpError> {
        let catalog = self.catalog();
        let mut resolved = project.clone();
        gauge_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        let seq = program(&resolved, sequence)?;
        let seq_id = seq.id.as_str();

        let from = tc
            .from
            .as_deref()
            .map(|raw| program_position(&resolved, seq, raw))
            .transpose()?;
        let to = tc
            .to
            .as_deref()
            .map(|raw| program_position(&resolved, seq, raw))
            .transpose()?;
        let params = crate::three_d::TrackCameraParams {
            from,
            to,
            max_frames: tc.max_frames,
            fov: tc.fov,
            exclude_bbox: tc.exclude_box,
            track: tc.track.clone(),
            clip: tc.clip.clone(),
            work_width: tc.work_width,
            split_cuts: tc.split_cuts.unwrap_or(true),
            strip_policy: match tc.background_only {
                Some(bg) => crate::three_d::CameraStripPolicy::Explicit(bg),
                None => crate::three_d::CameraStripPolicy::AutoVideoMedia,
            },
        };
        let outcome = crate::three_d::plan_track_camera_resolved(
            &resolved,
            std::sync::Arc::clone(&catalog),
            &self.dir,
            Some(seq_id),
            &params,
        )
        .map_err(engine_error)?;
        let bg_only = outcome.background_only;
        let res = outcome.result;
        let r4 = |v: f64| (v * 10_000.0).round() / 10_000.0 + 0.0;
        let r2 = |v: f64| (v * 100.0).round() / 100.0 + 0.0;
        let fmt_kfs = |kfs: &[gauge_engine::analysis::camera_track::CameraKeyframe]| -> Vec<Value> {
            kfs.iter()
                .map(|k| {
                    json!({
                        "atSecs": r4(k.at_secs),
                        "x": r4(k.x),
                        "y": r4(k.y),
                        "z": r4(k.z),
                        "pan": r2(k.pan),
                        "tilt": r2(k.tilt),
                        "roll": r2(k.roll),
                        "fov": r2(k.fov),
                    })
                })
                .collect()
        };
        let kfs = fmt_kfs(&res.keyframes);
        let shots_json: Vec<Value> = res
            .shots
            .iter()
            .map(|s| {
                json!({
                    "index": s.index,
                    "clipId": s.clip_id,
                    "startSecs": r4(s.start_secs),
                    "endSecs": r4(s.end_secs),
                    "regime": s.regime,
                    "fovDeg": r2(s.fov_deg),
                    "keyframes": fmt_kfs(&s.keyframes),
                    "trackedPoints": s.tracked_points,
                    "inlierPoints": s.inlier_points,
                    "meanReprojPx": r4(s.mean_reproj_px),
                    "gricHomography": r2(s.gric_homography),
                    "gricEssential": r2(s.gric_essential),
                    "pointsCount": s.points_count,
                    "shotGroup": s.shot_group,
                    "alignedToShot": s.aligned_to_shot,
                    "alignmentInliers": s.alignment_inliers,
                })
            })
            .collect();
        let cut_times: Vec<f64> = res.cut_times_secs.iter().map(|&t| r4(t)).collect();
        let mut out = json!({
            "sequence": seq_id,
            "revision": revision,
            "trackCamera": {
                "regime": res.regime,
                "fovDeg": r2(res.fov_deg),
                "backgroundOnly": bg_only,
                "keyframes": kfs,
                "trackedPoints": res.tracked_points,
                "inlierPoints": res.inlier_points,
                "meanReprojPx": r4(res.mean_reproj_px),
                "gricHomography": r2(res.gric_homography),
                "gricEssential": r2(res.gric_essential),
                "cutsDetected": res.cuts_detected,
                "cutTimesSecs": cut_times,
                "shots": shots_json,
                "elapsedMs": res.elapsed_ms,
                "script": res.script,
            },
        });
        if let Some(id) = proposal {
            out["proposal"] = json!(id);
        }
        Ok(out)
    }
}

/// What `look` says of a solved shot: its camera as a Layer-P/E trajectory, how well it fits,
/// and where to pin things. `first` is the frame the range starts on; `scale` is how much smaller
/// than the sequence's frames it was read.
fn solved_camera(
    shot: &gauge_track::camera::SolvedShot,
    (project, sequence): (&Project, &Sequence),
    target_id: Option<&str>,
    first: i64,
    scale: f64,
    result: &mut Value,
) {
    let aspect = f64::from(sequence.width.max(1)) / f64::from(sequence.height.max(1));
    let kept = shot.simplified_geodesic_within(TRACK_TOLERANCE_PIXELS, aspect);
    let rounded = |value: f64, places: i32| {
        let by = 10f64.powi(places);
        (value * by).round() / by
    };
    let fov = rounded(shot.fov, 3);
    let cam_id = target_id.unwrap_or("cam");
    let cam_keys: Vec<super::tx::world::WorldCameraKey> = kept
        .iter()
        .map(|&index| {
            let c = &shot.cameras[index];
            super::tx::world::WorldCameraKey {
                frame: first + c.frame as i64,
                at: [c.x, c.y, c.z],
                pan: c.pan,
                tilt: c.tilt,
                roll: c.roll,
                fov: shot.zooms.then_some(c.fov),
            }
        })
        .collect();
    let script = super::tx::world::write_world_camera_script(
        project, sequence, cam_id, &cam_keys, fov, false,
    );
    result["solved"] = json!(true);
    result["solvedFrames"] = json!(shot.cameras.len());
    result["lostAt"] = json!(shot
        .ended_at
        .map(|index| format!("{}f", first + index as i64)));
    result["fov"] = json!(fov);
    result["lensKnown"] = json!(shot.lens_known);
    result["zooms"] = json!(shot.zooms);
    if shot.zoom_or_push {
        result["zoomOrPush"] = json!(
            "This shot cannot tell a zoom from a push in: what is in the picture grows alike, which \
             either would do. It is written as the camera moving along its line with one lens, and \
             if the lens zoomed that way is not true."
        );
    }
    result["fit"] = json!({
        "error": rounded(shot.error / scale, 3),
        "worst": rounded(shot.worst / scale, 3),
        "agreeing": rounded(shot.agreeing, 3),
    });
    result["keyframes"] = json!(kept.len());
    result["points"] = json!(shot
        .spread_points(MOST_PINS)
        .iter()
        .map(|point| json!({
            "x": rounded(point.x, 5),
            "y": rounded(point.y, 5),
            "z": rounded(point.z, 5),
            "frame": first + point.frame as i64,
            "at": [rounded(point.seen_at[0], 4), rounded(point.seen_at[1], 4)],
            "lastFrame": first + point.last_frame as i64,
        }))
        .collect::<Vec<_>>());
    result["script"] = json!(script);
}
