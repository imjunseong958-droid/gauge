//! `look` with `track`: where a point, a surface, or an object of the program's picture goes,
//! or where the camera went, as keyframes and the line that sets a clip to follow it.

use super::tools::{LookInput, TrackCameraInput};
use super::{program, program_position, SCOPE_WIDTH};
use crate::{engine_error, GaugeMcpRouter, McpCode, McpError};
use gauge_model::{Clip, Project, Sequence};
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
        // Without a range, for as long as the clip that will follow runs.
        let whole = track.clip.as_deref().and_then(|id| {
            sequence
                .tracks
                .iter()
                .flat_map(|track| &track.clips)
                .find(|clip| clip.id.as_str() == id)
                .map(|clip| (clip.start, clip.end().min(duration)))
        });
        let (from, to) = match (&input.from, &input.to, whole) {
            (Some(from), Some(to), _) => (
                program_position(project, sequence, from)?,
                program_position(project, sequence, to)?,
            ),
            (None, None, Some(whole)) => whole,
            _ => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "track needs `from` and `to`, or a `clip` of the sequence to follow for as long as it runs",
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
        let target = match &track.clip {
            Some(id) => {
                let legacy = sequence
                    .tracks
                    .iter()
                    .flat_map(|track| &track.clips)
                    .find(|clip| clip.id.as_str() == id);
                if legacy.is_none() && !super::tx::world::world_entity_exists(sequence, id) {
                    return Err(McpError::new(
                        McpCode::InvalidArguments,
                        format!("no clip or world entity `{id}` in the sequence"),
                    ));
                }
                legacy
            }
            None => None,
        };
        let catalog = self.catalog();
        let mut resolved = project.clone();
        gauge_runtime::resolve_media_paths_with_catalog(&mut resolved, &catalog, &self.dir);
        // The clip that will follow a point is not drawn while the point is followed, or what
        // was followed would be the clip.
        if point.is_some() {
            if let Some(at) = target.and_then(|clip| project.locate(clip.id.as_str())) {
                resolved.clip_at_mut(at).enabled = false;
            } else if let Some(target_id) = track.clip.as_deref()
                && let Some(s) = resolved.sequences.iter_mut().find(|s| s.id == sequence.id)
                && let Some(phys) = s.world.as_mut().and_then(|w| w.physics.as_deref_mut())
            {
                phys.domains.retain(|d| d.id() != target_id);
                phys.media_sources.retain(|m| m.id != target_id);
            }
        }
        let scale = (SCOPE_WIDTH / f64::from(sequence.width.max(1))).min(1.0);
        let id = sequence.id.as_str();
        // One drawer for the run: its frames are decoded once through. One made for each
        // frame decoded each from its media's last keyframe again, and following a point for
        // five seconds of a clip with one keyframe took 70 s.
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
        // Times on the clip that will follow, or from `from` without one.
        let origin = target.map_or(first, |clip| clip.start.flicks().div_euclid(frame));
        if track.camera {
            // Up to `to`, and up to the last frame there is when that is the end of the sequence.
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
                    target,
                    track.clip.as_deref(),
                    (first, origin),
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
            let pixels = picture_width(project, target).unwrap_or(f64::from(sequence.width));
            let cut = gauge_shots::tracks::outline(&followed, first - origin, drawn_width, pixels);
            let (followed, kept, outline) = (cut.followed, cut.kept, cut.points);
            let rounded = |value: f64| (value * 10_000.0).round() / 10_000.0;
            let mut result = json!({
                "sequence": sequence.id.to_string(),
                "revision": revision,
                "frames": followed.outlines.len(),
                "lostAt": followed.lost_at.map(|index| format!("{}f", first + index as i64)),
                "keyframes": kept.len(),
                "corners": followed.outlines.first().map_or(0, Vec::len),
                "area": followed.areas.last().map(|area| rounded(*area)),
            });
            // The outline once: in the line that masks the clip, or by itself without one.
            match target {
                Some(clip) => {
                    result["script"] =
                        json!(format!("mask {} add object points={outline}", clip.id));
                }
                None => result["outline"] = json!(outline),
            }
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
            let mut result = json!({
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
            if let Some(clip) = target {
                // The clip put in depth where the surface goes, before the camera a sequence
                // has without one of its own: one it has, or a parent that moves the clip, puts
                // it elsewhere.
                let camera = sequence
                    .tracks
                    .iter()
                    .flat_map(|track| &track.clips)
                    .any(|clip| matches!(&clip.content, gauge_model::Content::Generator { fx, .. } if fx.as_str() == "camera"));
                let frame = (f64::from(sequence.width), f64::from(sequence.height));
                let script = (!camera && clip.parent.is_none())
                    .then(|| {
                        gauge_shots::tracks::depth_script(
                            clip.id.as_str(),
                            &followed.quads,
                            &kept,
                            first - origin,
                            fitted_picture(project, sequence, clip),
                            frame,
                        )
                    })
                    .flatten();
                match script {
                    Some(script) => result["script"] = json!(script),
                    None => {
                        result["unplaced"] = json!(if camera || clip.parent.is_some() {
                            "the sequence's camera, or the clip's parent, moves what is in depth: the surface's corners are in `quads` and `outline`"
                        } else {
                            "no plane seen by the camera has these corners: they are in `quads` and `outline`"
                        });
                    }
                }
            }
            return Ok(result);
        }
        let point =
            point.ok_or_else(|| McpError::new(McpCode::InvalidArguments, "nothing to follow"))?;
        let followed = gauge_track::follow(count as usize + 1, point, read);
        let (kept, x, y) = gauge_shots::tracks::point_keys(&followed, first - origin, drawn_width);
        let mut result = json!({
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
        if let Some(clip) = target {
            result["script"] = json!(format!("set {} x={x} y={y}", clip.id));
        }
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

/// What `look` says of a solved shot: its camera as keyframes, how well it fits, and where to pin
/// things. `first` is the frame the range starts on and `origin` the one keyframes count from.
/// `scale` is how much smaller than the sequence's frames it was read.
fn solved_camera(
    shot: &gauge_track::camera::SolvedShot,
    (project, sequence): (&Project, &Sequence),
    target: Option<&Clip>,
    target_id: Option<&str>,
    (first, origin): (i64, i64),
    scale: f64,
    result: &mut Value,
) {
    // The camera is written with `geodesic=true`, so between two keyframes it is drawn on the
    // shortest way in SE(3) from one to the other, and that is the way that must not stray.
    let aspect = f64::from(sequence.width.max(1)) / f64::from(sequence.height.max(1));
    let kept = shot.simplified_geodesic_within(TRACK_TOLERANCE_PIXELS, aspect);
    let rounded = |value: f64, places: i32| {
        let by = 10f64.powi(places);
        (value * by).round() / by
    };
    let keys = |value: &dyn Fn(&gauge_track::camera::SolvedCamera) -> f64, places: i32| {
        let words: Vec<String> = kept
            .iter()
            .map(|index| {
                let camera = &shot.cameras[*index];
                format!(
                    "{}f:{}",
                    first + camera.frame as i64 - origin,
                    rounded(value(camera), places)
                )
            })
            .collect();
        format!("{{{}}}", words.join(" "))
    };
    let fov = rounded(shot.fov, 3);
    let lens = if shot.zooms {
        keys(&|camera| camera.fov, 3)
    } else {
        fov.to_string()
    };
    let params = format!(
        "x={} y={} z={} pan={} tilt={} roll={} fov={lens} geodesic=true",
        keys(&|camera| camera.x, 5),
        keys(&|camera| camera.y, 5),
        keys(&|camera| camera.z, 5),
        keys(&|camera| camera.pan, 4),
        keys(&|camera| camera.tilt, 4),
        keys(&|camera| camera.roll, 4),
    );
    let script = if target.is_none()
        && (super::tx::world::is_trackless_world(sequence)
            || target_id.is_some_and(|id| super::tx::world::world_entity_exists(sequence, id)))
    {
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
        super::tx::world::write_world_camera_script(
            project, sequence, cam_id, &cam_keys, fov, false,
        )
    } else {
        match target {
            Some(clip) => format!("set {} {params}", clip.id),
            None => {
                // A new camera on a new track, which is on top and so is the one that sees.
                let free = |taken: &dyn Fn(&str) -> bool, stem: &str| {
                    (1..)
                        .map(|index| format!("{stem}{index}"))
                        .find(|name| !taken(name))
                        .unwrap_or_default()
                };
                let on = free(&|name| sequence.track(name).is_some(), "V");
                let id = free(
                    &|name| {
                        sequence
                            .tracks
                            .iter()
                            .any(|track| track.clip(name).is_some())
                    },
                    "camera",
                );
                let dur = shot.cameras.last().map_or(1, |camera| camera.frame + 1);
                format!(
                    "track add {on} video\noverwrite gen=camera@1 at={first}f dur={dur}f on={on} as={id}\nset {id} {params}"
                )
            }
        }
    };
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

/// How many pixels wide the picture of `clip` is, if it has one of its own.
/// How large a clip's picture is on the frame of `sequence` before it is scaled, in its pixels:
/// fitted inside it, as the compositor fits media and a sequence, and the frame for a generator.
fn fitted_picture(project: &Project, sequence: &Sequence, clip: &Clip) -> (f64, f64) {
    let frame = (f64::from(sequence.width), f64::from(sequence.height));
    let picture = match &clip.content {
        gauge_model::Content::Media { media, .. } => project
            .media
            .iter()
            .find(|found| found.id == *media)
            .and_then(|media| media.video.as_ref())
            .map(|video| (f64::from(video.width), f64::from(video.height))),
        gauge_model::Content::Sequence { sequence, .. } => project
            .sequence(sequence.as_str())
            .map(|nested| (f64::from(nested.width), f64::from(nested.height))),
        _ => None,
    };
    let Some((width, height)) = picture.filter(|(width, height)| *width > 0.0 && *height > 0.0)
    else {
        return frame;
    };
    (
        (frame.1 * width / height).round().min(frame.0).max(1.0),
        (frame.0 * height / width).round().min(frame.1).max(1.0),
    )
}

fn picture_width(project: &gauge_model::Project, clip: Option<&gauge_model::Clip>) -> Option<f64> {
    let gauge_model::Content::Media { media, .. } = &clip?.content else {
        return None;
    };
    let media = project.media.iter().find(|found| found.id == *media)?;
    Some(f64::from(media.video.as_ref()?.width))
}
