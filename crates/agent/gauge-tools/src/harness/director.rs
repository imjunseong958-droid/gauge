//! Inverse Director Solver, Frame-0-anchored $SE(3)$ camera-path planner, and CBF multi-actor
//! collision avoidance for `look` with `direct`, and its reading of a simulated cloth.
//!
//! Uses the exact [`gauge_compose::sequence_world_spec`] executed by the compositor so solved
//! launch velocities and camera tracking trajectories match rendered frames identically.

use super::tools::{DirectInput, StlDirectInput};
use super::{program, program_position};
use crate::{GaugeMcpRouter, McpCode, McpError};
use gauge_compose::sequence_world_spec;
use gauge_geom::gauge::GaugeConnection;
use gauge_geom::lie::Se3;
use gauge_model::{Clip, Content, Physics, Project, Sequence, Time, TimeWarp, TrackKind};
use gauge_sim::{
    plan_tracking_camera, solve_cbf_avoidance, solve_launch_velocity, solve_stl_velocity,
    ActorTrack, CbfConfig, StlFormula, StlPredicate, StlSolveConfig, TrajectoryGoal,
};
use serde_json::{json, Value};

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0 + 0.0
}

fn clip_num_at(clip: &Clip, key: &str, at: Time, default: f64) -> f64 {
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

/// Quintic $C^2$ smoothstep easing: $s(0)=0$, $s(1)=1$, $s'(0)=s'(1)=s''(0)=s''(1)=0$.
fn quintic_ease(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
}

fn unwrap_deg(prev: f64, next: f64) -> f64 {
    let mut d = (next - prev) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    prev + d
}

fn format_keys(entries: &[(i64, f64)]) -> String {
    let inner: Vec<String> = entries
        .iter()
        .map(|(frame, val)| format!("{frame}f:{}", round4(*val)))
        .collect();
    format!("{{{}}}", inner.join(" "))
}

fn fresh_video_track(seq: &Sequence) -> String {
    let mut n = seq
        .tracks
        .iter()
        .filter(|t| t.kind == TrackKind::Video)
        .count()
        + 1;
    loop {
        let candidate = format!("V{n}");
        if !seq.tracks.iter().any(|t| t.id.as_str() == candidate) {
            return candidate;
        }
        n += 1;
    }
}

impl GaugeMcpRouter {
    /// Handle `look` with `direct`: Frame-0-anchored `cameraPath` (`orbit`/`crane`/`whip`),
    /// CBF multi-actor collision avoidance (`separate`), Signal Temporal Logic synthesis (`stl`),
    /// inverse trajectory velocity solving (`clip` + `target` + `at`), or smooth $SE(3)$ physics
    /// tracking camera planning (`follow`).
    pub(crate) fn direct_scene(
        &self,
        project: &Project,
        sequence_id: Option<&str>,
        revision: u64,
        req: &DirectInput,
    ) -> Result<Value, McpError> {
        let seq = program(project, sequence_id)?;

        if let Some(kind) = &req.camera_path {
            if req.clip.is_some()
                || req.target.is_some()
                || req.follow.is_some()
                || !req.separate.is_empty()
                || req.stl.is_some()
            {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "use `cameraPath` alone (with optional `degrees`, `rise`, `focusDepth`, `camera`, `fov`, `every`)",
                ));
            }
            return plan_camera_path(project, seq, revision, kind, req);
        }

        if !req.separate.is_empty() {
            if req.clip.is_some()
                || req.target.is_some()
                || req.follow.is_some()
                || req.stl.is_some()
            {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "use `separate` alone (with optional `radius`, `margin`, `gamma`, `every`)",
                ));
            }
            return separate_actors(project, seq, revision, req);
        }

        // A cloth has no launch to solve: its `clip` alone reads it as it is simulated.
        let cloth_span = req.clip.as_deref().and_then(|id| {
            seq.tracks
                .iter()
                .flat_map(|track| &track.clips)
                .find(|clip| clip.id.as_str() == id && clip.physics() == Physics::Cloth)
                .map(|clip| (clip.id.as_str().to_owned(), clip.start, clip.end()))
                .or_else(|| {
                    seq.world
                        .as_ref()
                        .and_then(|w| w.physics.as_deref())
                        .and_then(|p| {
                            p.domains.iter().find(|d| {
                                matches!(
                                    d,
                                    gauge_model::world::PhysicsDomainSpec::Cloth { id: did, .. }
                                        if did == id
                                )
                            })
                        })
                        .map(|_| (id.to_owned(), Time::ZERO, seq.duration()))
                })
        });
        if let Some((cloth_id, cloth_start, cloth_end)) = cloth_span {
            if req.target.is_some() || req.follow.is_some() || req.stl.is_some() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!(
                        "clip `{cloth_id}` is `physics=cloth`: give `clip` alone (with optional `at`, `every`) to read its drape"
                    ),
                ));
            }
            return self.drape_cloth(
                project,
                seq,
                revision,
                (&cloth_id, cloth_start, cloth_end),
                req,
            );
        }

        let catalog = self.catalog();
        let Some(world) = sequence_world_spec(project, &catalog, Some(seq.id.as_str()))
            .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?
        else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "sequence has no 3D clips with `physics=dynamic` or `physics=static`",
            ));
        };

        if let Some(stl_req) = &req.stl {
            if req.clip.is_some() || req.target.is_some() || req.follow.is_some() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "use `stl` alone (with optional `stage`)",
                ));
            }
            return solve_stl_direct(project, seq, &world, revision, stl_req);
        }

        if let Some(follow_id) = &req.follow {
            if req.clip.is_some() || req.target.is_some() {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    "pass either `clip`+`target`+`at` (launch solve) or `follow` (tracking camera), not both",
                ));
            }
            return plan_camera(project, seq, &world, revision, follow_id, req);
        }

        let Some(clip_id) = &req.clip else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`direct` requires one of `clip`+`target`+`at`, `stl`, a `physics=cloth` `clip`, `follow`, `cameraPath`, or `separate`",
            ));
        };
        let Some(target) = req.target else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`direct` with `clip` requires `target` as `[x, y, z]` (only a `physics=cloth` clip is read without one)",
            ));
        };
        let Some(at_str) = &req.at else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`direct` with `clip` requires `at` (arrival time, e.g. `1.2s` or `36f`)",
            ));
        };
        let arrive_at = program_position(project, seq, at_str)?;
        if arrive_at.flicks() <= 0 {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "arrival time `at` must be strictly after 0",
            ));
        }

        let Some(body_idx) = world.body_index(clip_id) else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "clip `{clip_id}` is not a 3D physics body in sequence `{}`",
                    seq.id
                ),
            ));
        };
        if !world.spec.bodies[body_idx].is_dynamic() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("clip `{clip_id}` must have `physics=dynamic` to solve launch velocity"),
            ));
        }

        // Convert Gauge clip target [x (frame widths), y (heights), z (heights)] to frame heights.
        let goal = TrajectoryGoal {
            body: body_idx,
            target_pos: [target[0] * world.aspect, target[1], target[2]],
            arrive_at,
        };
        let sol = solve_launch_velocity(&world.spec, &goal, 30, 1e-4).ok_or_else(|| {
            McpError::new(
                McpCode::HandlerFailed,
                format!("failed to solve launch velocity for `{clip_id}`"),
            )
        })?;

        let vx = round4(sol.initial_velocity[0]);
        let vy = round4(sol.initial_velocity[1]);
        let vz = round4(sol.initial_velocity[2]);
        let script = rigid_vel_script(project, seq, clip_id, [vx, vy, vz]);
        Ok(json!({
            "sequence": seq.id.to_string(),
            "revision": revision,
            "clip": clip_id,
            "arriveAt": at_str,
            "initialVelocity": [vx, vy, vz],
            "finalPos": [
                round4(sol.final_pos[0] / world.aspect),
                round4(sol.final_pos[1]),
                round4(sol.final_pos[2]),
            ],
            "error": round4(sol.error),
            "iterations": sol.iterations,
            "script": script,
        }))
    }
}

fn rigid_vel_script(project: &Project, seq: &Sequence, clip_id: &str, vel: [f64; 3]) -> String {
    let in_tracks = seq
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .any(|c| c.id.as_str() == clip_id);
    if !in_tracks
        && let Some(mut world) = seq.world.clone()
        && let Some(phys) = world.physics.as_deref_mut()
    {
        let m = seq.metres_per_frame_height();
        let metric = world.frame == gauge_model::world::SpatialFrame::MetricYUp;
        let wvel = if metric {
            [vel[0] * m, -vel[1] * m, -vel[2] * m]
        } else {
            vel
        };
        for d in &mut phys.domains {
            if let gauge_model::world::PhysicsDomainSpec::RigidBody {
                id,
                linear_vel,
                is_static,
                ..
            } = d
                && id == clip_id
            {
                *linear_vel = wvel;
                *is_static = false;
                let op = gauge_model::Op::SetWorld {
                    sequence: seq.id.clone(),
                    world: Some(world),
                };
                return gauge_lang::print_op(project, gauge_model::Catalog::builtin(), &op);
            }
        }
    }
    format!(
        "set {clip_id} physics=dynamic vel_x={} vel_y={} vel_z={}",
        vel[0], vel[1], vel[2]
    )
}

/// Samples of a cloth one answer holds at most.
const MAX_DRAPE_SAMPLES: i64 = 16;

/// Root mean square vertex speed, in frame heights a second, under which a cloth is at rest.
const DRAPE_REST_SPEED: f64 = 0.01;

impl GaugeMcpRouter {
    /// `direct` with a `physics=cloth` `clip`: the compositor's own simulation of it, with the
    /// sequence's rigid bodies in its way, read at up to [`MAX_DRAPE_SAMPLES`] frames from the
    /// clip's start to `at` (its end when unsaid). It measures and writes no script.
    fn drape_cloth(
        &self,
        project: &Project,
        seq: &Sequence,
        revision: u64,
        (cloth, cloth_start, cloth_end): (&str, Time, Time),
        req: &DirectInput,
    ) -> Result<Value, McpError> {
        let frame_of = |time: Time| (time.seconds() * seq.rate.fps()).round() as i64;
        let first = frame_of(cloth_start).max(0);
        let until = match &req.at {
            Some(at) => program_position(project, seq, at)?,
            None => cloth_end,
        };
        let last = frame_of(until).min(frame_of(cloth_end));
        if last <= first {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`at` must be after clip `{cloth}` starts ({first}f)"),
            ));
        }
        // No more samples than the answer holds, whatever `every` asks.
        let span = last - first;
        let every = i64::from(req.every.unwrap_or(1).max(1))
            .max((span + MAX_DRAPE_SAMPLES - 2) / (MAX_DRAPE_SAMPLES - 1));
        let mut frames: Vec<i64> = (first..=last).step_by(every as usize).collect();
        if frames.last().copied() != Some(last) {
            frames.push(last);
        }
        let times: Vec<Time> = frames.iter().map(|&f| seq.rate.time_of(f)).collect();
        let catalog = self.catalog();
        let Some(readings) = gauge_compose::sequence_cloth_readings(
            project,
            &catalog,
            Some(seq.id.as_str()),
            cloth,
            &times,
        )
        .map_err(|e| McpError::new(McpCode::HandlerFailed, e.to_string()))?
        else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "cloth `{cloth}` is not simulated in sequence `{}`: `physics=cloth` needs a shown `gen=mesh@1` clip of at most 16384 vertices",
                    seq.id
                ),
            ));
        };
        let Some(end) = readings.last() else {
            return Err(McpError::new(
                McpCode::HandlerFailed,
                format!("cloth `{cloth}` gave no reading"),
            ));
        };
        // As `target` is given: `x` in frame widths, `y` and `z` in frame heights.
        let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
        let point = |p: [f64; 3]| json!([round4(p[0] / aspect), round4(p[1]), round4(p[2])]);
        let samples: Vec<Value> = frames
            .iter()
            .zip(&readings)
            .map(|(frame, reading)| {
                json!({
                    "at": format!("{frame}f"),
                    "box": [point(reading.min), point(reading.max)],
                    "center": point(reading.center),
                    "drop": round4(reading.drop),
                    "speed": round4(reading.speed),
                    "stretch": round4(reading.stretch),
                    "touching": reading.touching,
                })
            })
            .collect();
        // At rest from the first sample after which no later one moves.
        let moving = readings
            .iter()
            .rposition(|reading| reading.speed >= DRAPE_REST_SPEED);
        let settled_at = match moving {
            None => frames.first(),
            Some(at) => frames.get(at + 1),
        };
        Ok(json!({
            "sequence": seq.id.to_string(),
            "revision": revision,
            "clip": cloth,
            "vertices": end.vertices,
            "pinned": end.pinned,
            "obstacles": end.obstacles,
            "settled": settled_at.is_some(),
            "settledAt": settled_at.map(|frame| format!("{frame}f")),
            "samples": samples,
        }))
    }
}

fn plan_camera(
    project: &Project,
    seq: &Sequence,
    world: &gauge_compose::SequenceWorldSpec,
    revision: u64,
    follow_id: &str,
    req: &DirectInput,
) -> Result<Value, McpError> {
    let Some(body_idx) = world.body_index(follow_id) else {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!(
                "clip `{follow_id}` is not a 3D physics body in sequence `{}`",
                seq.id
            ),
        ));
    };
    let offset = req.offset.unwrap_or([0.0, -0.25, -2.2]);
    let smoothing = req.smoothing.unwrap_or(0.25).clamp(0.01, 1.0);
    let fov = req.fov.unwrap_or(40.0).clamp(5.0, 150.0);
    let every = i64::from(req.every.unwrap_or(2).max(1));

    let total_frames = ((seq.duration().seconds() * seq.rate.fps()).round() as i64).max(1);
    let mut frames: Vec<i64> = (0..=total_frames).step_by(every as usize).collect();
    if frames.last().copied() != Some(total_frames) {
        frames.push(total_frames);
    }
    let times: Vec<Time> = frames.iter().map(|&f| seq.rate.time_of(f)).collect();

    let poses = {
        let shared = world.timeline();
        let mut timeline = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        plan_tracking_camera(
            |at| timeline.rigid_state_warped(at, None),
            body_idx,
            offset,
            &times,
            smoothing,
        )
    };

    let (w_f, h_f) = (
        f64::from(world.size.0.max(1)),
        f64::from(world.size.1.max(1)),
    );
    let mut xs = Vec::with_capacity(poses.len());
    let mut ys = Vec::with_capacity(poses.len());
    let mut zs = Vec::with_capacity(poses.len());
    let mut pans = Vec::with_capacity(poses.len());
    let mut tilts = Vec::with_capacity(poses.len());
    let mut rolls = Vec::with_capacity(poses.len());

    let mut prev_angles: Option<(f64, f64, f64)> = None;
    for (&frame, pose) in frames.iter().zip(&poses) {
        let pose_px = gauge_geom::lie::Se3::new(
            pose.rot,
            [
                pose.trans[0] * h_f,
                pose.trans[1] * h_f,
                pose.trans[2] * h_f,
            ],
        );
        let lens = pose_px.to_lens((w_f, h_f), fov);
        let (pan, tilt, roll) = match prev_angles {
            Some((pp, pt, pr)) => (
                unwrap_deg(pp, lens.pan),
                unwrap_deg(pt, lens.tilt),
                unwrap_deg(pr, lens.roll),
            ),
            None => (lens.pan, lens.tilt, lens.roll),
        };
        prev_angles = Some((pan, tilt, roll));
        xs.push((frame, lens.at[0]));
        ys.push((frame, lens.at[1]));
        zs.push((frame, lens.at[2]));
        pans.push((frame, pan));
        tilts.push((frame, tilt));
        rolls.push((frame, roll));
    }

    let cam_id = req.camera.as_deref().unwrap_or("cam");
    let has_cam = seq
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .any(|c| c.id.as_str() == cam_id);
    let script = if !has_cam && super::tx::world::is_trackless_world(seq) {
        let keys: Vec<super::tx::world::WorldCameraKey> = (0..xs.len())
            .map(|i| super::tx::world::WorldCameraKey {
                frame: xs[i].0,
                at: [xs[i].1, ys[i].1, zs[i].1],
                pan: pans[i].1,
                tilt: tilts[i].1,
                roll: rolls[i].1,
                fov: None,
            })
            .collect();
        super::tx::world::write_world_camera_script(
            project,
            seq,
            cam_id,
            &keys,
            fov,
            frames.len() >= 3,
        )
    } else {
        let spline_flags = if frames.len() >= 3 {
            "geodesic=true cubic=true"
        } else {
            "geodesic=true"
        };
        let set_line = format!(
            "set {cam_id} {spline_flags} x={} y={} z={} pan={} tilt={} roll={} fov={}",
            format_keys(&xs),
            format_keys(&ys),
            format_keys(&zs),
            format_keys(&pans),
            format_keys(&tilts),
            format_keys(&rolls),
            round4(fov),
        );
        if has_cam {
            set_line
        } else {
            let on = fresh_video_track(seq);
            format!(
                "track add {on} video\noverwrite gen=camera@1 at=0f dur={total_frames}f on={on} as={cam_id}\n{set_line}"
            )
        }
    };

    Ok(json!({
        "sequence": seq.id.to_string(),
        "revision": revision,
        "follow": follow_id,
        "camera": cam_id,
        "frames": frames.len(),
        "smoothing": smoothing,
        "script": script,
    }))
}

/// Find the topmost enabled `gen=camera@1` clip on an enabled video track whose
/// `[start, end)` covers `at`, matching `gauge-compose`'s `Scene::at` selection rule.
fn active_camera_at(seq: &Sequence, at: Time) -> Option<&Clip> {
    let is_camera = |c: &Clip| {
        c.enabled && matches!(&c.content, Content::Generator { fx, .. } if fx == "camera")
    };
    for track in seq
        .tracks
        .iter()
        .rev()
        .filter(|t| t.enabled && t.kind == TrackKind::Video)
    {
        for clip in track.clips.iter().rev().filter(|c| is_camera(c)) {
            if clip.start <= at && at < clip.end() {
                return Some(clip);
            }
        }
    }
    None
}

fn fresh_camera_id(seq: &Sequence) -> String {
    let taken = |name: &str| {
        seq.tracks
            .iter()
            .flat_map(|t| &t.clips)
            .any(|c| c.id.as_str() == name)
    };
    if !taken("cam") {
        return "cam".to_owned();
    }
    let mut n = 2usize;
    loop {
        let candidate = format!("cam{n}");
        if !taken(&candidate) {
            return candidate;
        }
        n += 1;
    }
}

/// Generate a smooth Frame-0-anchored $SE(3)$ camera trajectory (`orbit`, `crane`, or `whip`)
/// whose Frame 0 pose matches the sequence's Frame-0 camera identically so appearance conditioning
/// from `first=footage.mp4@0f` holds with zero first-frame jump.
fn plan_camera_path(
    project: &Project,
    seq: &Sequence,
    revision: u64,
    kind: &str,
    req: &DirectInput,
) -> Result<Value, McpError> {
    if !matches!(kind, "orbit" | "crane" | "whip") {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!("unknown `cameraPath` `{kind}`: expected `orbit`, `crane`, or `whip`"),
        ));
    }

    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let named_cam = req.camera.as_deref().and_then(|id| {
        seq.tracks
            .iter()
            .rev()
            .filter(|t| t.enabled && t.kind == TrackKind::Video)
            .flat_map(|t| t.clips.iter().rev())
            .find(|c| {
                c.enabled
                    && c.id.as_str() == id
                    && matches!(&c.content, Content::Generator { fx, .. } if fx == "camera")
            })
    });
    let target_start = named_cam.map_or(Time::ZERO, |c| c.start);
    let existing_cam = named_cam.or_else(|| active_camera_at(seq, target_start));
    let world_cam = existing_cam
        .is_none()
        .then(|| super::tx::world::world_camera_lens_at(seq, Time::ZERO))
        .flatten();

    let (bx, by, bz, bpan, btilt, broll, base_fov) = match (existing_cam, &world_cam) {
        (Some(cam), _) => {
            let ct = cam.time_at(target_start);
            (
                clip_num_at(cam, "x", ct, 0.0),
                clip_num_at(cam, "y", ct, 0.0),
                clip_num_at(cam, "z", ct, 0.0),
                clip_num_at(cam, "pan", ct, 0.0),
                clip_num_at(cam, "tilt", ct, 0.0),
                clip_num_at(cam, "roll", ct, 0.0),
                clip_num_at(cam, "fov", ct, gauge_geom::place::Camera::RESTING_FOV),
            )
        }
        (None, Some((_, at, pan, tilt, roll, fov))) => {
            (at[0], at[1], at[2], *pan, *tilt, *roll, *fov)
        }
        (None, None) => (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            gauge_geom::place::Camera::RESTING_FOV,
        ),
    };
    let cam_id: String = req
        .camera
        .clone()
        .or_else(|| existing_cam.map(|c| c.id.as_str().to_owned()))
        .or_else(|| world_cam.as_ref().map(|(id, ..)| id.clone()))
        .unwrap_or_else(|| fresh_camera_id(seq));
    let target_clip_dur = seq
        .tracks
        .iter()
        .flat_map(|t| &t.clips)
        .find(|c| c.id.as_str() == cam_id)
        .map(|c| c.duration);
    let has_cam = target_clip_dur.is_some();
    let fov = req.fov.unwrap_or(base_fov).clamp(5.0, 150.0);
    let focus_depth = req.focus_depth.unwrap_or(2.0).clamp(0.3, 50.0);
    let every = i64::from(req.every.unwrap_or(2).max(1));
    let span_dur = target_clip_dur.unwrap_or_else(|| seq.duration());
    let total_frames = ((span_dur.seconds() * seq.rate.fps()).round() as i64).max(1);

    let mut frames: Vec<i64> = (0..=total_frames).step_by(every as usize).collect();
    if frames.last().copied() != Some(total_frames) {
        frames.push(total_frames);
    }

    // Match `gauge_geom::place::Camera::of`: the eye always rests at `-distance(RESTING_FOV)`
    // regardless of the lens `fov`, keeping the `z = 0` plane invariant for non-40° cameras.
    let z_rest = gauge_geom::place::Camera::resting_distance_norm();
    let rad_pan = bpan.to_radians();
    let rad_tilt = btilt.to_radians();
    let fwd0 = [
        rad_pan.sin() * rad_tilt.cos(),
        -rad_tilt.sin(),
        rad_pan.cos() * rad_tilt.cos(),
    ];
    let eye0 = [bx * aspect, by, bz - z_rest];
    let radius = (focus_depth - eye0[2]).max(0.3);
    let target = [
        eye0[0] + fwd0[0] * radius,
        eye0[1] + fwd0[1] * radius,
        eye0[2] + fwd0[2] * radius,
    ];
    let rel0 = [
        eye0[0] - target[0],
        eye0[1] - target[1],
        eye0[2] - target[2],
    ];

    let degrees = match kind {
        "orbit" => req.degrees.unwrap_or(90.0),
        "crane" => req.degrees.unwrap_or(0.0),
        "whip" => req.degrees.unwrap_or(60.0),
        _ => 0.0,
    };
    let rise = match kind {
        "crane" => req.rise.unwrap_or(0.65),
        _ => req.rise.unwrap_or(0.0),
    };

    let mut xs = Vec::with_capacity(frames.len());
    let mut ys = Vec::with_capacity(frames.len());
    let mut zs = Vec::with_capacity(frames.len());
    let mut pans = Vec::with_capacity(frames.len());
    let mut tilts = Vec::with_capacity(frames.len());
    let mut rolls = Vec::with_capacity(frames.len());
    let mut prev_angles: Option<(f64, f64, f64)> = None;

    for (idx, &frame) in frames.iter().enumerate() {
        let (x, y, z, pan, tilt, roll) = if idx == 0 {
            // Exact Frame-0 anchor invariant: zero displacement from original Frame 0 pose.
            (bx, by, bz, bpan, btilt, broll)
        } else {
            let u = (frame as f64 / total_frames as f64).clamp(0.0, 1.0);
            let e = quintic_ease(u);
            match kind {
                "whip" => {
                    // Whip-pan smoothly around the Frame-0 camera eye (pure rotation + optional subtle rise).
                    let yaw = bpan + degrees * e;
                    let dy = -rise * e;
                    (bx, by + dy, bz, yaw, btilt, broll)
                }
                _ => {
                    // Orbit / crane around the focus point at `focus_depth` along the Frame-0 gaze ray.
                    let (s, c) = (degrees * e).to_radians().sin_cos();
                    let eye = [
                        target[0] + rel0[0] * c + rel0[2] * s,
                        target[1] + rel0[1] - rise * e,
                        target[2] - rel0[0] * s + rel0[2] * c,
                    ];
                    let look = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
                    let horiz = look[0].hypot(look[2]).max(1e-9);
                    let raw_pan = look[0].atan2(look[2]).to_degrees();
                    let raw_tilt = (-look[1]).atan2(horiz).to_degrees();
                    (
                        eye[0] / aspect,
                        eye[1],
                        eye[2] + z_rest,
                        raw_pan,
                        raw_tilt,
                        broll,
                    )
                }
            }
        };
        let (pan, tilt, roll) = match prev_angles {
            Some((pp, pt, pr)) => (
                unwrap_deg(pp, pan),
                unwrap_deg(pt, tilt),
                unwrap_deg(pr, roll),
            ),
            None => (pan, tilt, roll),
        };
        prev_angles = Some((pan, tilt, roll));
        xs.push((frame, x));
        ys.push((frame, y));
        zs.push((frame, z));
        pans.push((frame, pan));
        tilts.push((frame, tilt));
        rolls.push((frame, roll));
    }

    let script = if !has_cam && super::tx::world::is_trackless_world(seq) {
        let keys: Vec<super::tx::world::WorldCameraKey> = (0..xs.len())
            .map(|i| super::tx::world::WorldCameraKey {
                frame: xs[i].0,
                at: [xs[i].1, ys[i].1, zs[i].1],
                pan: pans[i].1,
                tilt: tilts[i].1,
                roll: rolls[i].1,
                fov: None,
            })
            .collect();
        super::tx::world::write_world_camera_script(project, seq, &cam_id, &keys, fov, false)
    } else {
        let set_line = format!(
            "set {cam_id} geodesic=true x={} y={} z={} pan={} tilt={} roll={} fov={}",
            format_keys(&xs),
            format_keys(&ys),
            format_keys(&zs),
            format_keys(&pans),
            format_keys(&tilts),
            format_keys(&rolls),
            round4(fov),
        );
        if has_cam {
            set_line
        } else {
            let on = fresh_video_track(seq);
            format!(
                "track add {on} video\noverwrite gen=camera@1 at=0f dur={total_frames}f on={on} as={cam_id}\n{set_line}"
            )
        }
    };

    Ok(json!({
        "sequence": seq.id.to_string(),
        "revision": revision,
        "cameraPath": kind,
        "camera": cam_id,
        "frames": frames.len(),
        "fov": round4(fov),
        "focusDepth": round4(focus_depth),
        "anchoredAtFrame0": true,
        "frame0Pose": {
            "x": round4(bx),
            "y": round4(by),
            "z": round4(bz),
            "pan": round4(bpan),
            "tilt": round4(btilt),
            "roll": round4(broll),
        },
        "script": script,
    }))
}

/// Solve Control Barrier Function (CBF) multi-actor collision avoidance on the ground plane
/// `(x, z)` across all frames of `seq`, preserving Frame 0 and emitting `set <clip> x={...} z={...}`
/// (or `Op::SetWorld` on trackless Layer-P worlds).
fn separate_actors(
    project: &Project,
    seq: &Sequence,
    revision: u64,
    req: &DirectInput,
) -> Result<Value, McpError> {
    if req.separate.len() < 2 {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "`direct.separate` requires at least 2 actor clip ids",
        ));
    }
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let total_frames = ((seq.duration().seconds() * seq.rate.fps()).round() as i64).max(1);
    let frame_count = (total_frames + 1) as usize;

    let mut tracks = Vec::with_capacity(req.separate.len());
    let mut clip_ranges = Vec::with_capacity(req.separate.len());
    let mut world_actors = Vec::with_capacity(req.separate.len());
    for id in &req.separate {
        if let Some(clip) = seq
            .tracks
            .iter()
            .flat_map(|t| &t.clips)
            .find(|c| c.id.as_str() == id.as_str())
        {
            let start_frame = seq.rate.frames_round(clip.start).max(0);
            let end_frame = seq.rate.frames_round(clip.end()).max(start_frame);
            clip_ranges.push((start_frame, end_frame));
            world_actors.push(false);
            let mut positions = Vec::with_capacity(frame_count);
            for f in 0..=total_frames {
                let ct = clip.time_at(seq.rate.time_of(f));
                let x = clip_num_at(clip, "x", ct, 0.0) * aspect;
                let z = clip_num_at(clip, "z", ct, 2.0);
                positions.push([x, z]);
            }
            let est_radius = req.radius.unwrap_or_else(|| {
                let ct = clip.time_at(clip.start);
                let scale = clip_num_at(clip, "scale", ct, 1.0).abs().max(0.1);
                let w = clip_num_at(clip, "width", ct, 0.45);
                let h = clip_num_at(clip, "height", ct, 0.5);
                (0.5 * w.min(h) * scale).clamp(0.12, 0.8)
            });
            tracks.push(ActorTrack {
                id: id.clone(),
                positions,
                radius: est_radius.max(0.02),
                yield_weight: 1.0,
            });
        } else if super::tx::world::world_domain_pos_scale_at(seq, id, Time::ZERO).is_some() {
            clip_ranges.push((0, total_frames));
            world_actors.push(true);
            let mut positions = Vec::with_capacity(frame_count);
            let mut base_scale = 1.0f64;
            for f in 0..=total_frames {
                let (pos, sc) =
                    super::tx::world::world_domain_pos_scale_at(seq, id, seq.rate.time_of(f))
                        .unwrap_or(([0.0, 0.0, 2.0], 1.0));
                if f == 0 {
                    base_scale = sc.abs().max(0.1);
                }
                positions.push([pos[0] * aspect, pos[2]]);
            }
            let est_radius = req
                .radius
                .unwrap_or_else(|| (0.225 * base_scale).clamp(0.12, 0.8));
            tracks.push(ActorTrack {
                id: id.clone(),
                positions,
                radius: est_radius.max(0.02),
                yield_weight: 1.0,
            });
        } else {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!(
                    "clip or world entity `{id}` not found in sequence `{}`",
                    seq.id
                ),
            ));
        }
    }

    let cfg = CbfConfig {
        dt: 1.0 / seq.rate.fps().max(1.0),
        gamma: req.gamma.unwrap_or(3.5).clamp(0.2, 30.0),
        margin: req.margin.unwrap_or(0.04).max(0.0),
        ..CbfConfig::default()
    };
    let solved = solve_cbf_avoidance(&tracks, cfg);

    let default_every = if total_frames <= 120 { 1 } else { 2 };
    let every = i64::from(req.every.unwrap_or(default_every).max(1)) as usize;
    let mut lines = Vec::new();
    let mut updated_world = world_actors
        .iter()
        .any(|&w| w)
        .then(|| seq.world.clone())
        .flatten();
    for (((actor, traj), &(start_f, end_f)), &is_world) in tracks
        .iter()
        .zip(&solved.trajectories)
        .zip(&clip_ranges)
        .zip(&world_actors)
    {
        let lo = (start_f as usize).min(traj.len().saturating_sub(1));
        let hi = (end_f as usize).min(traj.len().saturating_sub(1));
        let last_local = hi - lo;
        if is_world {
            if let Some(world) = updated_world.as_mut() {
                let mut pts = Vec::new();
                for (local, &pos) in traj[lo..=hi].iter().enumerate() {
                    if local == 0 || local == last_local || local % every == 0 {
                        let f = start_f + local as i64;
                        let at = seq.rate.time_of(f);
                        let base_y =
                            super::tx::world::world_domain_pos_scale_at(seq, &actor.id, at)
                                .map_or(0.0, |(p, _)| p[1]);
                        let se3 = super::tx::world::gauge_pos_rot_to_world_se3(
                            seq,
                            [pos[0] / aspect, base_y, pos[1]],
                            [0.0; 3],
                        );
                        pts.push((at.flicks(), se3));
                    }
                }
                if let Some((t0, _)) = pts.first().copied() {
                    let t1 = pts.last().map_or(t0, |(t, _)| *t);
                    let phys = world.physics_mut();
                    phys.annotations.retain(|a| {
                        !(a.domain == actor.id && matches!(a.port.as_str(), "se3_pose" | "pose"))
                    });
                    phys.annotations
                        .push(gauge_model::world::ControlAnnotation {
                            id: format!("{}_cbf", actor.id),
                            domain: actor.id.clone(),
                            port: "se3_pose".to_owned(),
                            t_flicks: t0,
                            duration_flicks: Some((t1 - t0).max(1)),
                            value: gauge_model::world::AnnotationValue::Se3Spline(pts),
                            interpolation: gauge_model::world::AnnotationInterpolation::Linear,
                            origin: gauge_model::world::AnnotationOrigin::UserControl,
                            tags: std::collections::BTreeMap::new(),
                        });
                }
            }
        } else {
            let mut xs = Vec::new();
            let mut zs = Vec::new();
            for (local, &pos) in traj[lo..=hi].iter().enumerate() {
                if local == 0 || local == last_local || local % every == 0 {
                    xs.push((local as i64, pos[0] / aspect));
                    zs.push((local as i64, pos[1]));
                }
            }
            lines.push(format!(
                "set {} x={} z={}",
                actor.id,
                format_keys(&xs),
                format_keys(&zs)
            ));
        }
    }
    if let Some(world) = updated_world {
        let op = gauge_model::Op::SetWorld {
            sequence: seq.id.clone(),
            world: Some(world),
        };
        lines.push(gauge_lang::print_op(
            project,
            gauge_model::Catalog::builtin(),
            &op,
        ));
    }

    Ok(json!({
        "sequence": seq.id.to_string(),
        "revision": revision,
        "actors": req.separate,
        "frames": frame_count,
        "minClearanceBefore": round4(solved.min_clearance_before),
        "minClearanceAfter": round4(solved.min_clearance_after),
        "maxDisplacement": round4(solved.max_displacement),
        "rmsAccelBefore": round4(solved.rms_accel_before),
        "rmsAccelAfter": round4(solved.rms_accel_after),
        "activeFrames": solved.active_frames,
        "script": lines.join("\n"),
    }))
}

fn solve_stl_direct(
    project: &Project,
    seq: &Sequence,
    world: &gauge_compose::SequenceWorldSpec,
    revision: u64,
    req: &StlDirectInput,
) -> Result<Value, McpError> {
    if req.constraints.is_empty() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            "`stl.constraints` must contain at least one spatiotemporal constraint",
        ));
    }
    let Some(body_idx) = world.body_index(&req.clip) else {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!(
                "clip `{}` is not a 3D physics body in sequence `{}`",
                req.clip, seq.id
            ),
        ));
    };
    if !world.spec.bodies[body_idx].is_dynamic() {
        return Err(McpError::new(
            McpCode::InvalidArguments,
            format!(
                "clip `{}` must have `physics=dynamic` for STL velocity synthesis",
                req.clip
            ),
        ));
    }

    let lookup_body = |id: &str, field: &str| -> Result<usize, McpError> {
        world.body_index(id).ok_or_else(|| {
            McpError::new(
                McpCode::InvalidArguments,
                format!("`stl.constraints[].{field}` clip `{id}` is not a 3D physics body"),
            )
        })
    };

    let mut terms = Vec::with_capacity(req.constraints.len());
    for c in &req.constraints {
        if !c.value.is_finite() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`stl.constraints[].value` must be finite",
            ));
        }
        let from = match c.from.as_deref() {
            Some(s) => program_position(project, seq, s)?,
            None => Time::ZERO,
        };
        let to = program_position(project, seq, &c.to)?;
        if to < from {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                format!("`stl.constraints[].to` (`{}`) must be >= `from`", c.to),
            ));
        }
        let a_id = c.a.as_deref().unwrap_or(req.clip.as_str());
        let a_idx = lookup_body(a_id, "a")?;
        let pred = match c.kind.as_str() {
            "minClearance" => {
                let b_id = c.b.as_deref().ok_or_else(|| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        "`minClearance` constraint requires `b` clip id",
                    )
                })?;
                StlPredicate::MinClearance {
                    a: a_idx,
                    b: lookup_body(b_id, "b")?,
                    min_dist: c.value,
                }
            }
            "maxDistance" => {
                let b_id = c.b.as_deref().ok_or_else(|| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        "`maxDistance` constraint requires `b` clip id",
                    )
                })?;
                StlPredicate::MaxDistance {
                    a: a_idx,
                    b: lookup_body(b_id, "b")?,
                    max_dist: c.value,
                }
            }
            "reachPoint" => {
                let target = c.target.ok_or_else(|| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        "`reachPoint` constraint requires `target` as `[x, y, z]`",
                    )
                })?;
                StlPredicate::ReachPoint {
                    body: a_idx,
                    target: [target[0] * world.aspect, target[1], target[2]],
                    radius: c.value,
                }
            }
            "inFrontOf" => {
                let b_id = c.b.as_deref().ok_or_else(|| {
                    McpError::new(
                        McpCode::InvalidArguments,
                        "`inFrontOf` constraint requires `b` clip id",
                    )
                })?;
                StlPredicate::InFrontOf {
                    front: a_idx,
                    back: lookup_body(b_id, "b")?,
                    camera: Se3::IDENTITY,
                    min_margin: c.value,
                }
            }
            "abovePlane" => StlPredicate::AbovePlane {
                body: a_idx,
                normal: c.normal.unwrap_or([0.0, -1.0, 0.0]),
                offset: c.value,
            },
            "speedBelow" => StlPredicate::SpeedBelow {
                body: a_idx,
                max_speed: c.value,
            },
            "speedAbove" => StlPredicate::SpeedAbove {
                body: a_idx,
                min_speed: c.value,
            },
            other => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!(
                        "unknown STL predicate `{other}`: expected minClearance, maxDistance, \
                         reachPoint, inFrontOf, abovePlane, speedBelow, or speedAbove"
                    ),
                ));
            }
        };
        let atom = if c.negate {
            StlFormula::negate(StlFormula::atom(pred))
        } else {
            StlFormula::atom(pred)
        };
        let temporal = match c.temporal.as_deref().unwrap_or("always") {
            "always" => StlFormula::always(from, to, atom),
            "eventually" => StlFormula::eventually(from, to, atom),
            other => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("unknown STL temporal operator `{other}`: expected `always` or `eventually`"),
                ));
            }
        };
        terms.push(temporal);
    }

    let formula = if terms.len() == 1 {
        terms.remove(0)
    } else {
        StlFormula::and(terms)
    };

    let mut generators: Vec<Vec<f64>> = Vec::new();
    for axis in &req.lock_axes {
        match axis.trim().to_ascii_lowercase().as_str() {
            "x" => generators.push(vec![1.0, 0.0, 0.0]),
            "y" => generators.push(vec![0.0, 1.0, 0.0]),
            "z" => generators.push(vec![0.0, 0.0, 1.0]),
            other => {
                return Err(McpError::new(
                    McpCode::InvalidArguments,
                    format!("unknown `stl.lockAxes` entry `{other}`: expected `x`, `y`, or `z`"),
                ));
            }
        }
    }
    let gauge = (!generators.is_empty())
        .then(|| GaugeConnection::from_weighted(vec![1.0, 1.0, 1.0], generators));

    let warp = match &req.freeze_window {
        Some([start_s, dur_s]) => {
            let freeze_at = program_position(project, seq, start_s)?;
            let freeze_dur = program_position(project, seq, dur_s)?;
            let w = TimeWarp::bullet_time(freeze_at, freeze_dur, Time::ZERO).ok_or_else(|| {
                McpError::new(
                    McpCode::InvalidArguments,
                    "`stl.freezeWindow` duration must be non-negative",
                )
            })?;
            Some(w)
        }
        None => None,
    };

    let mut cfg = StlSolveConfig::default();
    if let Some(margin) = req.target_margin {
        if !margin.is_finite() {
            return Err(McpError::new(
                McpCode::InvalidArguments,
                "`stl.targetMargin` must be finite",
            ));
        }
        cfg.target_margin = margin;
    }
    cfg.sample_dt = seq.rate.frame_duration().max(Time::from_flicks(1));
    cfg.warp = warp;

    let initial_guess = req
        .initial_velocity
        .unwrap_or(world.spec.bodies[body_idx].twist.v);

    let sol = solve_stl_velocity(
        &world.spec,
        body_idx,
        &formula,
        initial_guess,
        &cfg,
        gauge.as_ref(),
    )
    .ok_or_else(|| {
        McpError::new(
            McpCode::HandlerFailed,
            format!("STL director failed to solve velocity for `{}`", req.clip),
        )
    })?;

    let vx = round4(sol.initial_velocity[0]);
    let vy = round4(sol.initial_velocity[1]);
    let vz = round4(sol.initial_velocity[2]);
    let script = rigid_vel_script(project, seq, &req.clip, [vx, vy, vz]);

    Ok(json!({
        "sequence": seq.id.to_string(),
        "revision": revision,
        "clip": req.clip,
        "initialVelocity": [vx, vy, vz],
        "exactRobustness": round4(sol.evaluation.exact_robustness),
        "smoothRobustness": round4(sol.evaluation.smooth_robustness),
        "satisfied": sol.evaluation.satisfied,
        "criticalTime": sol.evaluation.critical_time.map(|t| round4(t.seconds())),
        "iterations": sol.iterations,
        "script": script,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_lang::parse_document;

    #[test]
    fn separate_actors_emits_clip_local_keyframes_for_nonzero_start_clips() {
        let doc = r#"gauge 1
project name="t"
sequence s1 rate=24 size=1280x720 audio=48000
  track V1 video
    clip a gen=mesh@1 at=24f dur=24f
      set kind=box three_d=true x={0f:-0.4 24f:0.4} z=2.0
  track V2 video
    clip b gen=mesh@1 at=24f dur=24f
      set kind=box three_d=true x={0f:0.4 24f:-0.4} z=2.0
"#;
        let project = parse_document(doc, gauge_model::Catalog::builtin())
            .expect("parses")
            .project;
        let seq = &project.sequences[0];
        let req: DirectInput = serde_json::from_value(json!({
            "separate": ["a", "b"],
            "every": 12,
        }))
        .expect("DirectInput deserializes");
        let out = separate_actors(&project, seq, 1, &req).expect("separates actors");
        let script = out["script"].as_str().expect("script string");
        assert!(
            script.contains("set a x={0f:") && script.contains("24f:"),
            "expected clip-local 0f..=24f keys, got: {script}"
        );
        assert!(
            !script.contains("48f:"),
            "must not leak sequence-global 48f keyframe into 24f-long clip: {script}"
        );
    }

    #[test]
    fn stl_direct_synthesizes_velocity_satisfying_reach_and_clearance() {
        let doc = r#"gauge 1
project name="stl"
sequence s1 rate=24 size=1280x720 audio=48000
  track V1 video
    clip hero gen=mesh@1 at=0f dur=48f
      set kind=sphere three_d=true physics=dynamic x=-0.3 y=0.0 z=1.5 width=0.2 height=0.2 length=0.2 world_gravity=0.0
  track V2 video
    clip post gen=mesh@1 at=0f dur=48f
      set kind=box three_d=true physics=static x=0.0 y=0.0 z=1.45 width=0.15 height=0.5 length=0.15
"#;
        let catalog = gauge_model::Catalog::builtin();
        let project = parse_document(doc, catalog).expect("parses").project;
        let seq = &project.sequences[0];
        let world = sequence_world_spec(&project, catalog, Some("s1"))
            .expect("world spec")
            .expect("has physics");
        let req: DirectInput = serde_json::from_value(json!({
            "stl": {
                "clip": "hero",
                "initialVelocity": [0.8, 0.0, -0.05],
                "targetMargin": 0.03,
                "lockAxes": ["y"],
                "constraints": [
                    {
                        "kind": "minClearance",
                        "temporal": "always",
                        "from": "0s",
                        "to": "1s",
                        "b": "post",
                        "value": 0.20
                    },
                    {
                        "kind": "reachPoint",
                        "temporal": "eventually",
                        "from": "0.5s",
                        "to": "1s",
                        "target": [0.3, 0.0, 1.95],
                        "value": 0.20
                    }
                ]
            }
        }))
        .expect("stl DirectInput deserializes");
        let stl = req.stl.as_ref().expect("stl present");
        let out = solve_stl_direct(&project, seq, &world, 1, stl).expect("solves stl");
        assert_eq!(out["satisfied"], true, "expected satisfied STL: {out}");
        let vel = out["initialVelocity"].as_array().expect("vel array");
        assert!(
            vel[1].as_f64().unwrap().abs() < 1e-6,
            "lockAxes=[\"y\"] must hold vy fixed at 0: {vel:?}"
        );
        let script = out["script"].as_str().expect("script");
        assert!(
            script.starts_with("set hero physics=dynamic vel_x="),
            "unexpected script: {script}"
        );
    }
}
