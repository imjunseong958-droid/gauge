//! Shared Layer-P / Layer-E world adapters for `proxy`, `adjoint_fit`, and `scene_match`.
//!
//! Keeps pose, camera, light, and parameter solving consistent across both trackless Layer-P
//! worlds (`MetricYUp` SI meters or `LegacyFrameHeightsYDown`) and legacy track-based scenes
//! using the exact $C = \operatorname{diag}(1, -1, -1)$ frame isomorphism in `gauge_geom::space`.

use std::collections::{BTreeMap, BTreeSet};

use gauge_geom::lie::{Quat, Se3};
use gauge_geom::place::{Camera, Lens};
use gauge_geom::space::{legacy_world_to_metric_se3, metric_to_legacy_world_se3};
use gauge_media::error::{EngineError, Result};
use gauge_model::world::{
    evaluate_annotation_at_flicks, AnnotationInterpolation, AnnotationOrigin, AnnotationValue,
    ControlAnnotation, EvaluatedAnnotation, MediaSourceKind, ObserverCut, OutputGraph,
    PhysicsDomainSpec, SensorDecl, SensorKind, SpatialFrame, VisualMeshProps,
};
use gauge_model::{Sequence, Time};

#[inline]
fn is_metric_yup(seq: &Sequence) -> bool {
    seq.world
        .as_ref()
        .is_some_and(|w| w.frame == SpatialFrame::MetricYUp)
}

#[inline]
fn world_pose_to_gauge(seq: &Sequence, pose: Se3) -> Se3 {
    if is_metric_yup(seq) {
        metric_to_legacy_world_se3(pose, seq.metres_per_frame_height())
    } else {
        pose
    }
}

#[inline]
fn gauge_pose_to_world(seq: &Sequence, pose: Se3) -> Se3 {
    if is_metric_yup(seq) {
        legacy_world_to_metric_se3(pose, seq.metres_per_frame_height())
    } else {
        pose
    }
}

#[inline]
fn world_len_to_gauge(seq: &Sequence, len: f64) -> f64 {
    if is_metric_yup(seq) {
        len / seq.metres_per_frame_height().max(1e-6)
    } else {
        len
    }
}

#[inline]
fn gauge_len_to_world(seq: &Sequence, len: f64) -> f64 {
    if is_metric_yup(seq) {
        len * seq.metres_per_frame_height().max(1e-6)
    } else {
        len
    }
}

/// Convert a [`gauge_compose::SceneCamera`] (returned by `Compositor::camera_at` in `seq.frame`)
/// into Gauge's Y-down frame-height space matching `Compositor::in_depth`.
pub(crate) fn scene_camera_in_frame_heights(
    seq: &Sequence,
    mut cam: gauge_compose::SceneCamera,
) -> gauge_compose::SceneCamera {
    if is_metric_yup(seq) {
        let inv_m = 1.0 / seq.metres_per_frame_height().max(1e-6);
        let flip = |[x, y, z]: [f64; 3]| [x, -y, -z];
        let e = flip(cam.eye);
        cam.eye = [e[0] * inv_m, e[1] * inv_m, e[2] * inv_m];
        cam.right = flip(cam.right);
        cam.down = flip(cam.down);
        cam.forward = flip(cam.forward);
    }
    cam
}

fn resolve_world_time_and_observer(seq: &Sequence, at: Time) -> (Time, Option<&str>) {
    if let Some(graph) = seq.world.as_ref().and_then(|w| w.output.as_deref())
        && let Some(cut) = graph
            .cuts
            .iter()
            .filter(|c| c.contains_out_flicks(at.flicks()))
            .max_by_key(|c| c.layer)
    {
        return (
            Time::from_flicks(cut.out_to_world_flicks(at.flicks())),
            Some(cut.observer_id.as_str()),
        );
    }
    let world_at = seq.warp.as_ref().map_or(at, |w| w.eval(at));
    (world_at, None)
}

/// Evaluate the active Layer-P `SensorKind::Camera` into Gauge Y-down frame-height $SE(3)$ + FOV.
pub(crate) fn eval_world_camera_se3(seq: &Sequence, at: Time) -> Option<(Se3, f64)> {
    let phys = seq.world.as_ref()?.physics.as_deref()?;
    let (world_at, obs_id) = resolve_world_time_and_observer(seq, at);
    let cam = obs_id
        .and_then(|oid| {
            phys.sensors
                .iter()
                .find(|s| s.kind == SensorKind::Camera && s.id == oid)
        })
        .or_else(|| {
            phys.sensors
                .iter()
                .find(|s| s.kind == SensorKind::Camera && s.id == "cam")
        })
        .or_else(|| phys.sensors.iter().find(|s| s.kind == SensorKind::Camera))?;

    let mut pose = cam.pose;
    let mut fov = cam.fov_y_deg.unwrap_or(if is_metric_yup(seq) {
        50.0
    } else {
        Camera::RESTING_FOV
    });
    let flicks = world_at.flicks();
    let span = seq.rate.frame_duration().flicks().max(1);
    for ann in phys.annotations.iter().filter(|a| a.domain == cam.id) {
        let Some(ev) = evaluate_annotation_at_flicks(ann, flicks, span) else {
            continue;
        };
        match ann.port.as_str() {
            "se3_pose" | "pose" => {
                if let EvaluatedAnnotation::Se3 { pose: p, .. } = ev {
                    pose = p;
                }
            }
            "fov" | "fov_y" | "fov_y_deg" => {
                let v = ev.as_scalar();
                if v.is_finite() && v > 1.0 && v < 175.0 {
                    fov = v;
                }
            }
            _ => {}
        }
    }
    Some((world_pose_to_gauge(seq, pose), fov.clamp(1.0, 170.0)))
}

/// Active Layer-P camera vertical FOV in degrees at `at`, if any camera sensor exists.
pub(crate) fn active_world_camera_fov(seq: &Sequence, at: Time) -> Option<f64> {
    eval_world_camera_se3(seq, at).map(|(_, fov)| fov)
}

/// Collect Layer-E `ObserverCut` shot-cut boundaries strictly inside `(from, to]` (excluding `seq_end`).
pub(crate) fn collect_world_shot_cuts(seq: &Sequence, from: Time, to: Time) -> Vec<Time> {
    let Some(graph) = seq.world.as_ref().and_then(|w| w.output.as_deref()) else {
        return Vec::new();
    };
    let seq_end = seq.duration();
    let mut cuts = Vec::new();
    for cut in &graph.cuts {
        if cut.duration_flicks <= 0 {
            continue;
        }
        for flicks in [cut.out_start_flicks, cut.out_end_flicks()] {
            let boundary = Time::from_flicks(flicks);
            if boundary > from && boundary <= to && boundary < seq_end {
                cuts.push(boundary);
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// Replace Layer-P cameras & strip flat backdrops/overlays with a single perturbed probe camera
/// for `novel_coverage` when `seq.world.physics` is populated. Returns `true` if a Layer-P world
/// was updated.
pub(crate) fn perturb_world_camera(
    seq: &mut Sequence,
    new_eye_h: [f64; 3],
    new_pan: f64,
    new_tilt: f64,
    roll: f64,
    fov: f64,
) -> bool {
    if seq
        .world
        .as_ref()
        .and_then(|w| w.physics.as_deref())
        .is_none()
    {
        return false;
    }
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let z_rest = Camera::resting_distance_norm();
    let lens = Lens {
        at: [new_eye_h[0] / aspect, new_eye_h[1], new_eye_h[2] + z_rest],
        tilt: new_tilt,
        pan: new_pan,
        roll,
        fov,
    };
    let cam_gauge = Se3::from_lens(&lens, (aspect, 1.0));
    let cam_world = gauge_pose_to_world(seq, cam_gauge);
    let dur_flicks = seq.duration().max(seq.rate.time_of(1)).flicks();
    let (w, h) = (seq.width, seq.height);

    let Some(world) = seq.world.as_mut() else {
        return false;
    };
    if let Some(phys) = world.physics.as_deref_mut() {
        let cam_ids: BTreeSet<String> = phys
            .sensors
            .iter()
            .filter(|s| s.kind == SensorKind::Camera)
            .map(|s| s.id.clone())
            .collect();
        phys.sensors.retain(|s| s.kind != SensorKind::Camera);
        phys.annotations.retain(|a| !cam_ids.contains(&a.domain));
        phys.media_sources
            .retain(|m| m.kind != MediaSourceKind::BackdropPlate);
        phys.sensors.push(SensorDecl {
            id: "__probe_cam".to_owned(),
            kind: SensorKind::Camera,
            pose: cam_world,
            mount_domain: None,
            width: Some(w),
            height: Some(h),
            fov_y_deg: Some(fov),
            toric: None,
        });
    }
    let out = world
        .output
        .get_or_insert_with(|| Box::new(OutputGraph::default()));
    out.overlays.clear();
    out.cuts = vec![ObserverCut {
        id: "__probe_cut".to_owned(),
        observer_id: "__probe_cam".to_owned(),
        out_start_flicks: 0,
        duration_flicks: dur_flicks,
        world_start_flicks: 0,
        ..ObserverCut::default()
    }];
    true
}

/// Evaluate a Layer-P `VisualMesh`'s local pose and uniform scale at observer time `at`.
fn eval_visual_mesh_gauge(seq: &Sequence, id: &str, at: Time) -> Option<(Se3, f64)> {
    let phys = seq.world.as_ref()?.physics.as_deref()?;
    let (base_pose, base_scale) = phys.domains.iter().find_map(|d| match d {
        PhysicsDomainSpec::VisualMesh {
            id: did,
            pose,
            scale,
            ..
        } if did == id => Some((*pose, *scale)),
        _ => None,
    })?;
    let (world_at, _) = resolve_world_time_and_observer(seq, at);
    let flicks = world_at.flicks();
    let span = seq.rate.frame_duration().flicks().max(1);
    let mut pose = base_pose;
    let mut scale = base_scale;
    for ann in phys.annotations.iter().filter(|a| a.domain == id) {
        let Some(ev) = evaluate_annotation_at_flicks(ann, flicks, span) else {
            continue;
        };
        match ann.port.as_str() {
            "se3_pose" | "pose" => {
                if let EvaluatedAnnotation::Se3 { pose: p, .. } = ev {
                    pose = p;
                }
            }
            "scale" => match ev {
                EvaluatedAnnotation::Vec(v) if v.len() >= 3 => scale = [v[0], v[1], v[2]],
                other => {
                    let s = other.as_scalar();
                    if s.is_finite() && s > 0.0 {
                        scale = [s, s, s];
                    }
                }
            },
            _ => {}
        }
    }
    let uniform = ((scale[0] + scale[1] + scale[2]) / 3.0).max(0.05);
    Some((world_pose_to_gauge(seq, pose), uniform))
}

/// True if `id` names a Layer-P `VisualMesh` domain in `seq`.
pub(crate) fn has_world_mesh(seq: &Sequence, id: &str) -> bool {
    seq.world
        .as_ref()
        .and_then(|w| w.physics.as_deref())
        .is_some_and(|p| {
            p.domains
                .iter()
                .any(|d| matches!(d, PhysicsDomainSpec::VisualMesh { id: did, .. } if did == id))
        })
}

/// Read `[x_w, y_h, z_h, scale, rotate_y_deg]` of a Layer-P `VisualMesh` in Gauge's solver space.
pub(crate) fn read_world_mesh_pose5(seq: &Sequence, id: &str, at: Time) -> Option<[f64; 5]> {
    let (pose, scale) = eval_visual_mesh_gauge(seq, id, at)?;
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let (_, ry, _) = pose.rot.to_euler_yxz_deg();
    Some([
        pose.trans[0] / aspect,
        pose.trans[1],
        pose.trans[2],
        scale,
        ry,
    ])
}

/// Read `[x_w, y_h, z_h, scale, rotate_x_deg, rotate_y_deg, rotation_deg]` of a Layer-P `VisualMesh`.
pub(crate) fn read_world_mesh_pose7(seq: &Sequence, id: &str, at: Time) -> Option<[f64; 7]> {
    let (pose, scale) = eval_visual_mesh_gauge(seq, id, at)?;
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let (rx, ry, rz) = pose.rot.to_euler_yxz_deg();
    Some([
        pose.trans[0] / aspect,
        pose.trans[1],
        pose.trans[2],
        scale,
        rx,
        ry,
        rz,
    ])
}

/// Write `[x_w, y_h, z_h, scale, rotate_y_deg]` into a Layer-P `VisualMesh` domain.
pub(crate) fn set_world_mesh_pose5(seq: &mut Sequence, id: &str, p: [f64; 5]) -> bool {
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let gauge_pose = Se3::new(
        Quat::from_euler_yxz_deg(0.0, p[4], 0.0),
        [p[0] * aspect, p[1], p[2]],
    );
    let world_pose = gauge_pose_to_world(seq, gauge_pose);
    let Some(phys) = seq.world.as_mut().and_then(|w| w.physics.as_deref_mut()) else {
        return false;
    };
    let mut updated = false;
    for dom in &mut phys.domains {
        if let PhysicsDomainSpec::VisualMesh {
            id: did,
            pose,
            scale,
            ..
        } = dom
            && did == id
        {
            *pose = world_pose;
            *scale = [p[3], p[3], p[3]];
            updated = true;
            break;
        }
    }
    if updated {
        phys.annotations.retain(|a| {
            !(a.domain == id && matches!(a.port.as_str(), "se3_pose" | "pose" | "scale"))
        });
    }
    updated
}

/// Multi-knot trajectory parameters for [`set_world_mesh_track`].
pub(crate) struct WorldTrackKnots<'a> {
    pub times: &'a [Time],
    pub xs: &'a [f64],
    pub y: f64,
    pub zs: &'a [f64],
    pub scale: f64,
    pub rots: &'a [f64],
}

/// Write a multi-knot `(x_w(t), y_h, z_h(t), scale, rotate_y_deg(t))` trajectory into a Layer-P
/// `VisualMesh` via an `Se3Spline` control annotation.
pub(crate) fn set_world_mesh_track(
    seq: &mut Sequence,
    id: &str,
    knots_in: &WorldTrackKnots<'_>,
) -> bool {
    if knots_in.times.is_empty() {
        return false;
    }
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let knots: Vec<(i64, Se3)> = knots_in
        .times
        .iter()
        .zip(knots_in.xs)
        .zip(knots_in.zs)
        .zip(knots_in.rots)
        .map(|(((&t, &x), &z), &ry)| {
            let gauge_pose = Se3::new(
                Quat::from_euler_yxz_deg(0.0, ry, 0.0),
                [x * aspect, knots_in.y, z],
            );
            (t.flicks(), gauge_pose_to_world(seq, gauge_pose))
        })
        .collect();
    let first_pose = knots[0].1;
    let scale_val = knots_in.scale;
    let Some(phys) = seq.world.as_mut().and_then(|w| w.physics.as_deref_mut()) else {
        return false;
    };
    let mut updated = false;
    for dom in &mut phys.domains {
        if let PhysicsDomainSpec::VisualMesh {
            id: did,
            pose,
            scale,
            ..
        } = dom
            && did == id
        {
            *pose = first_pose;
            *scale = [scale_val, scale_val, scale_val];
            updated = true;
            break;
        }
    }
    if !updated {
        return false;
    }
    phys.annotations
        .retain(|a| !(a.domain == id && matches!(a.port.as_str(), "se3_pose" | "pose" | "scale")));
    let t0 = knots.first().map_or(0, |(t, _)| *t);
    let dur = knots.last().map_or(0, |(t, _)| t.saturating_sub(t0));
    phys.annotations.push(ControlAnnotation {
        id: format!("{id}_track_se3"),
        domain: id.to_owned(),
        port: "se3_pose".to_owned(),
        t_flicks: t0,
        duration_flicks: (dur > 0).then_some(dur),
        value: AnnotationValue::Se3Spline(knots),
        interpolation: AnnotationInterpolation::Linear,
        origin: AnnotationOrigin::UserControl,
        tags: BTreeMap::new(),
    });
    true
}

/// Update `fit_height` (in Gauge frame-height units) on a Layer-P `VisualMesh` domain.
pub(crate) fn set_world_mesh_fit_height(seq: &mut Sequence, id: &str, height_h: f64) -> bool {
    let world_h = gauge_len_to_world(seq, height_h);
    let Some(phys) = seq.world.as_mut().and_then(|w| w.physics.as_deref_mut()) else {
        return false;
    };
    for dom in &mut phys.domains {
        if let PhysicsDomainSpec::VisualMesh { id: did, props, .. } = dom
            && did == id
        {
            props
                .get_or_insert_with(|| Box::new(VisualMeshProps::default()))
                .fit_height = Some(world_h);
            return true;
        }
    }
    false
}

/// Write 1 or more `[x_w, y_h, z_h, scale, rx_deg, ry_deg, rz_deg]` keyframes (and optional
/// `handles` spec) into a Layer-P `VisualMesh` domain and its `se3_pose`/`scale` annotations.
pub(crate) fn set_world_mesh_poses7(
    seq: &mut Sequence,
    id: &str,
    times: &[Time],
    poses: &[[f64; 7]],
    handles: Option<&str>,
) -> bool {
    if poses.is_empty() || times.len() != poses.len() {
        return false;
    }
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let knots: Vec<(i64, Se3)> = times
        .iter()
        .zip(poses)
        .map(|(&t, p)| {
            let gauge_pose = Se3::new(
                Quat::from_euler_yxz_deg(p[4], p[5], p[6]),
                [p[0] * aspect, p[1], p[2]],
            );
            (t.flicks(), gauge_pose_to_world(seq, gauge_pose))
        })
        .collect();
    let first_pose = knots[0].1;
    let first_scale = poses[0][3].max(1e-4);
    let Some(phys) = seq.world.as_mut().and_then(|w| w.physics.as_deref_mut()) else {
        return false;
    };
    let mut updated = false;
    for dom in &mut phys.domains {
        if let PhysicsDomainSpec::VisualMesh {
            id: did,
            pose,
            scale,
            props,
            ..
        } = dom
            && did == id
        {
            *pose = first_pose;
            *scale = [first_scale, first_scale, first_scale];
            if let Some(h) = handles {
                props
                    .get_or_insert_with(|| Box::new(VisualMeshProps::default()))
                    .handles = Some(h.to_owned());
            }
            updated = true;
            break;
        }
    }
    if !updated {
        return false;
    }
    phys.annotations
        .retain(|a| !(a.domain == id && matches!(a.port.as_str(), "se3_pose" | "pose" | "scale")));
    if poses.len() > 1 {
        let t0 = knots.first().map_or(0, |(t, _)| *t);
        let dur = knots.last().map_or(0, |(t, _)| t.saturating_sub(t0));
        phys.annotations.push(ControlAnnotation {
            id: format!("{id}_fit_se3"),
            domain: id.to_owned(),
            port: "se3_pose".to_owned(),
            t_flicks: t0,
            duration_flicks: (dur > 0).then_some(dur),
            value: AnnotationValue::Se3Spline(knots),
            interpolation: AnnotationInterpolation::Linear,
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        });
        let (min_s, max_s) = poses
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
                (lo.min(p[3]), hi.max(p[3]))
            });
        if max_s - min_s > 1e-6 {
            let scale_knots: Vec<(i64, Vec<f64>)> = times
                .iter()
                .zip(poses)
                .map(|(&t, p)| {
                    let s = p[3].max(1e-4);
                    (t.flicks(), vec![s, s, s])
                })
                .collect();
            phys.annotations.push(ControlAnnotation {
                id: format!("{id}_fit_scale"),
                domain: id.to_owned(),
                port: "scale".to_owned(),
                t_flicks: t0,
                duration_flicks: (dur > 0).then_some(dur),
                value: AnnotationValue::Curve(scale_knots),
                interpolation: AnnotationInterpolation::Linear,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            });
        }
    }
    true
}

/// Format a Layer-P `world set` script for `seq.world`.
pub(crate) fn print_world_set(project: &gauge_model::Project, seq: &Sequence) -> String {
    gauge_lang::print_op(
        project,
        gauge_model::Catalog::builtin(),
        &gauge_model::Op::SetWorld {
            sequence: seq.id.clone(),
            world: seq.world.clone(),
        },
    )
}

/// Clone `seq`, apply 7-DoF pose keyframes + optional `handles` to `id`, and emit `world set`.
pub(crate) fn world_mesh_poses_script(
    project: &gauge_model::Project,
    seq: &Sequence,
    id: &str,
    times: &[Time],
    poses: &[[f64; 7]],
    handles: Option<&str>,
) -> String {
    let mut updated = seq.clone();
    set_world_mesh_poses7(&mut updated, id, times, poses, handles);
    print_world_set(project, &updated)
}

/// Disable a Layer-P/E entity so background observation excludes it (`adjoint_fit::without_clip`).
pub(crate) fn hide_world_entity(seq: &mut Sequence, id: &str) {
    let Some(world) = seq.world.as_mut() else {
        return;
    };
    if let Some(phys) = world.physics.as_deref_mut() {
        for dom in &mut phys.domains {
            match dom {
                PhysicsDomainSpec::VisualMesh { id: did, props, .. } if did == id => {
                    props
                        .get_or_insert_with(|| Box::new(VisualMeshProps::default()))
                        .enabled = Some(false);
                }
                PhysicsDomainSpec::VisualText {
                    id: did, enabled, ..
                } if did == id => {
                    *enabled = false;
                }
                _ => {}
            }
        }
        for src in &mut phys.media_sources {
            if src.id == id {
                src.enabled = false;
            }
        }
    }
    if let Some(out) = world.output.as_deref_mut() {
        for ov in &mut out.overlays {
            if ov.id == id {
                ov.enabled = false;
            }
        }
    }
}

/// Declarative mesh geometry specification extracted from a Layer-P `VisualMesh` for `adjoint_fit`.
pub(crate) struct WorldMeshSpec {
    pub height_h: f64,
    pub asset_path: Option<String>,
    pub kind: String,
    pub width_h: f64,
    pub length_h: f64,
}

/// Extract mesh geometry parameters for a Layer-P `VisualMesh` in Gauge frame-height units.
pub(crate) fn load_world_mesh_spec(seq: &Sequence, id: &str) -> Option<WorldMeshSpec> {
    let phys = seq.world.as_ref()?.physics.as_deref()?;
    phys.domains.iter().find_map(|d| {
        let PhysicsDomainSpec::VisualMesh {
            id: did,
            asset_path,
            scale,
            props,
            ..
        } = d
        else {
            return None;
        };
        if did != id {
            return None;
        }
        let p = props.as_deref();
        let height_h = p
            .and_then(|pr| pr.fit_height)
            .map(|h| world_len_to_gauge(seq, h))
            .unwrap_or_else(|| world_len_to_gauge(seq, scale[1]))
            .max(0.05);
        let width_h = world_len_to_gauge(seq, scale[0]).max(0.05);
        let length_h = world_len_to_gauge(seq, scale[2]).max(0.05);
        Some(WorldMeshSpec {
            height_h,
            asset_path: asset_path.clone().filter(|s| !s.trim().is_empty()),
            kind: "box".to_owned(),
            width_h,
            length_h,
        })
    })
}

/// True if `id` names a Layer-P camera sensor, visual domain, or light.
pub(crate) fn world_entity_exists(seq: &Sequence, id: &str) -> bool {
    let Some(phys) = seq.world.as_ref().and_then(|w| w.physics.as_deref()) else {
        return false;
    };
    phys.sensors.iter().any(|s| s.id == id)
        || phys.lights.iter().any(|l| l.id == id)
        || phys.domains.iter().any(|d| d.id() == id)
}

/// True if `id` names a Layer-P `SensorKind::Camera`.
pub(crate) fn is_world_camera(seq: &Sequence, id: &str) -> bool {
    seq.world
        .as_ref()
        .and_then(|w| w.physics.as_deref())
        .is_some_and(|p| {
            p.sensors
                .iter()
                .any(|s| s.kind == SensorKind::Camera && s.id == id)
        })
}

/// Whether `(id, param)` is a movable Layer-P parameter (`None` if `id` is not a Layer-P entity).
pub(crate) fn world_param_movable(seq: &Sequence, id: &str, param: &str) -> Option<bool> {
    let phys = seq.world.as_ref()?.physics.as_deref()?;
    if phys
        .sensors
        .iter()
        .any(|s| s.kind == SensorKind::Camera && s.id == id)
    {
        return Some(matches!(
            param,
            "x" | "y" | "z" | "pan" | "tilt" | "roll" | "fov"
        ));
    }
    if phys.lights.iter().any(|l| l.id == id) {
        return Some(matches!(param, "x" | "y" | "z" | "intensity"));
    }
    if let Some(dom) = phys.domains.iter().find(|d| d.id() == id) {
        return Some(match dom {
            PhysicsDomainSpec::VisualMesh { props, .. } => match param {
                "x" | "y" | "z" | "rotate_x" | "rotate_y" | "rotation" | "scale" | "width"
                | "length" => true,
                "height" => props.as_deref().and_then(|p| p.fit_height).is_some(),
                _ => false,
            },
            PhysicsDomainSpec::VisualText { .. } => matches!(
                param,
                "x" | "y" | "z" | "rotate_x" | "rotate_y" | "rotation" | "scale"
            ),
            _ => false,
        });
    }
    None
}

fn shift_se3_param(
    seq: &Sequence,
    pose: &mut Se3,
    key: &str,
    delta: f64,
    clamp: Option<(f64, f64)>,
) {
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let mut g = world_pose_to_gauge(seq, *pose);
    let apply = |val: &mut f64| {
        *val += delta;
        if let Some((lo, hi)) = clamp {
            *val = val.clamp(lo, hi);
        }
    };
    match key {
        "x" => {
            let mut xw = g.trans[0] / aspect;
            apply(&mut xw);
            g.trans[0] = xw * aspect;
        }
        "y" => apply(&mut g.trans[1]),
        "z" => apply(&mut g.trans[2]),
        "rotate_x" | "tilt" => {
            let (mut rx, ry, rz) = g.rot.to_euler_yxz_deg();
            apply(&mut rx);
            g.rot = Quat::from_euler_yxz_deg(rx, ry, rz);
        }
        "rotate_y" | "pan" => {
            let (rx, mut ry, rz) = g.rot.to_euler_yxz_deg();
            apply(&mut ry);
            g.rot = Quat::from_euler_yxz_deg(rx, ry, rz);
        }
        "rotation" | "roll" => {
            let (rx, ry, mut rz) = g.rot.to_euler_yxz_deg();
            apply(&mut rz);
            g.rot = Quat::from_euler_yxz_deg(rx, ry, rz);
        }
        _ => {}
    }
    *pose = gauge_pose_to_world(seq, g);
}

/// Shift a Layer-P entity parameter by `delta` (`None` if `id` is not a Layer-P entity).
pub(crate) fn shift_world_param(
    seq: &mut Sequence,
    id: &str,
    key: &str,
    delta: f64,
    clamp: Option<(f64, f64)>,
) -> Option<Result<()>> {
    if !world_entity_exists(seq, id) {
        return None;
    }
    let snapshot = seq.clone();
    let apply_scalar = |v: &mut f64| {
        *v += delta;
        if let Some((lo, hi)) = clamp {
            *v = v.clamp(lo, hi);
        }
    };
    let phys = seq.world.as_mut()?.physics.as_deref_mut()?;

    if let Some(cam) = phys
        .sensors
        .iter_mut()
        .find(|s| s.kind == SensorKind::Camera && s.id == id)
    {
        if key == "fov" {
            let mut v = cam.fov_y_deg.unwrap_or(Camera::RESTING_FOV);
            apply_scalar(&mut v);
            cam.fov_y_deg = Some(v);
            for ann in phys.annotations.iter_mut().filter(|a| {
                a.domain == id && matches!(a.port.as_str(), "fov" | "fov_y" | "fov_y_deg")
            }) {
                shift_scalar_annotation(ann, delta, clamp);
            }
            return Some(Ok(()));
        }
        shift_se3_param(&snapshot, &mut cam.pose, key, delta, clamp);
        for ann in phys
            .annotations
            .iter_mut()
            .filter(|a| a.domain == id && matches!(a.port.as_str(), "se3_pose" | "pose"))
        {
            shift_se3_annotation(&snapshot, ann, key, delta, clamp);
        }
        return Some(Ok(()));
    }

    if let Some(light) = phys.lights.iter_mut().find(|l| l.id == id) {
        if key == "intensity" {
            apply_scalar(&mut light.intensity);
            return Some(Ok(()));
        }
        shift_se3_param(&snapshot, &mut light.pose, key, delta, clamp);
        return Some(Ok(()));
    }

    for dom in &mut phys.domains {
        match dom {
            PhysicsDomainSpec::VisualMesh {
                id: did,
                geo_graph,
                pose,
                scale,
                props,
                ..
            } if did == id => {
                match key {
                    "x" | "y" | "z" | "rotate_x" | "rotate_y" | "rotation" => {
                        shift_se3_param(&snapshot, pose, key, delta, clamp);
                        for ann in phys.annotations.iter_mut().filter(|a| {
                            a.domain == id && matches!(a.port.as_str(), "se3_pose" | "pose")
                        }) {
                            shift_se3_annotation(&snapshot, ann, key, delta, clamp);
                        }
                    }
                    "scale" => {
                        for s in scale.iter_mut() {
                            apply_scalar(s);
                        }
                    }
                    "height" => {
                        let shifted_box =
                            shift_seed_box_axis(geo_graph, 1, &snapshot, delta, clamp);
                        if !shifted_box || props.as_ref().and_then(|p| p.fit_height).is_some() {
                            let p =
                                props.get_or_insert_with(|| Box::new(VisualMeshProps::default()));
                            let mut h = p
                                .fit_height
                                .map(|v| world_len_to_gauge(&snapshot, v))
                                .unwrap_or(0.5);
                            apply_scalar(&mut h);
                            p.fit_height = Some(gauge_len_to_world(&snapshot, h));
                        }
                    }
                    "width" => {
                        if !shift_seed_box_axis(geo_graph, 0, &snapshot, delta, clamp) {
                            let mut w = world_len_to_gauge(&snapshot, scale[0]);
                            apply_scalar(&mut w);
                            scale[0] = gauge_len_to_world(&snapshot, w);
                        }
                    }
                    "length" => {
                        if !shift_seed_box_axis(geo_graph, 2, &snapshot, delta, clamp) {
                            let mut l = world_len_to_gauge(&snapshot, scale[2]);
                            apply_scalar(&mut l);
                            scale[2] = gauge_len_to_world(&snapshot, l);
                        }
                    }
                    _ => {
                        return Some(Err(EngineError::msg(format!(
                            "`{key}` cannot be moved on Layer-P mesh `{id}`"
                        ))));
                    }
                }
                return Some(Ok(()));
            }
            PhysicsDomainSpec::VisualText {
                id: did,
                pose,
                scale,
                ..
            } if did == id => {
                match key {
                    "x" | "y" | "z" | "rotate_x" | "rotate_y" | "rotation" => {
                        shift_se3_param(&snapshot, pose, key, delta, clamp);
                    }
                    "scale" => {
                        for s in scale.iter_mut() {
                            apply_scalar(s);
                        }
                    }
                    _ => {
                        return Some(Err(EngineError::msg(format!(
                            "`{key}` cannot be moved on Layer-P text `{id}`"
                        ))));
                    }
                }
                return Some(Ok(()));
            }
            _ => {}
        }
    }
    None
}

fn shift_seed_box_axis(
    geo_graph: &mut Option<gauge_geom::graph::GeoGraphSpec>,
    axis: usize,
    seq: &Sequence,
    delta: f64,
    clamp: Option<(f64, f64)>,
) -> bool {
    let Some(spec) = geo_graph.as_mut() else {
        return false;
    };
    for node in &mut spec.nodes {
        if let gauge_geom::graph::GeoOp::SeedBox { size, .. } = &mut node.op {
            let mut cur = world_len_to_gauge(seq, size[axis]) + delta;
            if let Some((lo, hi)) = clamp {
                cur = cur.clamp(lo, hi);
            }
            size[axis] = gauge_len_to_world(seq, cur);
            return true;
        }
    }
    false
}

fn shift_scalar_annotation(ann: &mut ControlAnnotation, delta: f64, clamp: Option<(f64, f64)>) {
    let apply = |v: &mut f64| {
        *v += delta;
        if let Some((lo, hi)) = clamp {
            *v = v.clamp(lo, hi);
        }
    };
    match &mut ann.value {
        AnnotationValue::Scalar(v) => apply(v),
        AnnotationValue::Curve(pts) => {
            for (_, vals) in pts {
                if let Some(v) = vals.first_mut() {
                    apply(v);
                }
            }
        }
        AnnotationValue::BezierCurve(keys) => {
            for k in keys {
                if let Some(v) = k.values.first_mut() {
                    apply(v);
                }
            }
        }
        _ => {}
    }
}

fn shift_se3_annotation(
    seq: &Sequence,
    ann: &mut ControlAnnotation,
    key: &str,
    delta: f64,
    clamp: Option<(f64, f64)>,
) {
    if let AnnotationValue::Se3Spline(pts) = &mut ann.value {
        for (_, p) in pts {
            shift_se3_param(seq, p, key, delta, clamp);
        }
    }
}

/// Standing `(height_h, scale)` for a Layer-P `VisualMesh` so bottom stays planted during scaling.
pub(crate) fn world_stance_height_scale(seq: &Sequence, id: &str) -> Option<(f64, f64)> {
    let phys = seq.world.as_ref()?.physics.as_deref()?;
    phys.domains.iter().find_map(|d| {
        let PhysicsDomainSpec::VisualMesh {
            id: did,
            scale,
            props,
            ..
        } = d
        else {
            return None;
        };
        if did != id {
            return None;
        }
        let height_h = world_len_to_gauge(seq, props.as_deref()?.fit_height?);
        let uniform = ((scale[0] + scale[1] + scale[2]) / 3.0).max(0.05);
        Some((height_h, uniform))
    })
}

/// Transitively close `affected` downward over Layer-P `VisualMesh` / `VisualText` parent links.
pub(crate) fn collect_world_descendants<'a>(seq: &'a Sequence, affected: &mut BTreeSet<&'a str>) {
    let Some(phys) = seq.world.as_ref().and_then(|w| w.physics.as_deref()) else {
        return;
    };
    loop {
        let mut added = false;
        for dom in &phys.domains {
            let (id, parent) = match dom {
                PhysicsDomainSpec::VisualMesh { id, props, .. } => (
                    id.as_str(),
                    props.as_deref().and_then(|p| p.parent.as_deref()),
                ),
                PhysicsDomainSpec::VisualText { id, parent, .. } => {
                    (id.as_str(), parent.as_deref())
                }
                _ => continue,
            };
            if let Some(p) = parent
                && affected.contains(p)
                && affected.insert(id)
            {
                added = true;
            }
        }
        if !added {
            break;
        }
    }
}
