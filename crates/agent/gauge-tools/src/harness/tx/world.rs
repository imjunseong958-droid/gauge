//! Layer-P (`World::physics`) and Layer-E (`OutputGraph`) lowering for `tx` `OWN_OPS`,
//! envelope target diffing, and shared camera/entity trajectory authoring helpers.

use std::collections::{BTreeMap, BTreeSet};

use gauge_geom::lie::{Quat, Se3};
use gauge_geom::place::{Camera, Lens};
use gauge_geom::space::{legacy_world_to_metric_se3, metric_to_legacy_world_se3};
use gauge_lang::Clock;
use gauge_model::world::{
    evaluate_annotation_at_flicks, AnnotationInterpolation, AnnotationOrigin, AnnotationValue,
    ControlAnnotation, EvaluatedAnnotation, LightDecl, LightKind, MediaSourceKind, ObserverCut,
    OutputEdit, OutputKernelOp, PhysicsDomainSpec, SensorDecl, SensorKind, SpatialFrame,
    ToricFramingDecl, World,
};
use gauge_model::{Catalog, EntityRole, Interp, Op, Param, Project, Sequence, Time, Value as MVal};
use serde_json::Value;

use super::{
    BindField, RoleName, SetCamera, SetHandles, SetPose, SetRole, SetSoftSurface, UpsertKernel,
    UpsertLight,
};
use crate::harness::program_position;
use crate::{McpCode, McpError};

fn invalid(msg: String) -> McpError {
    McpError::new(McpCode::InvalidArguments, msg)
}

#[inline]
fn is_metric_yup(seq: &Sequence) -> bool {
    seq.world
        .as_ref()
        .is_some_and(|w| w.frame == SpatialFrame::MetricYUp)
}

#[inline]
pub(crate) fn gauge_pose_to_world(seq: &Sequence, pose: Se3) -> Se3 {
    if is_metric_yup(seq) {
        legacy_world_to_metric_se3(pose, seq.metres_per_frame_height())
    } else {
        pose
    }
}

#[inline]
pub(crate) fn world_pose_to_gauge(seq: &Sequence, pose: Se3) -> Se3 {
    if is_metric_yup(seq) {
        metric_to_legacy_world_se3(pose, seq.metres_per_frame_height())
    } else {
        pose
    }
}

/// Convert Gauge `[x_widths, y_heights, z_heights]` + `[rx, ry, rz]` deg into a world-space `Se3`.
pub(crate) fn gauge_pos_rot_to_world_se3(
    seq: &Sequence,
    pos_wh: [f64; 3],
    rot_deg: [f64; 3],
) -> Se3 {
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let gauge_se3 = Se3 {
        rot: Quat::from_euler_yxz_deg(rot_deg[0], rot_deg[1], rot_deg[2]),
        trans: [pos_wh[0] * aspect, pos_wh[1], pos_wh[2]],
    };
    gauge_pose_to_world(seq, gauge_se3)
}

/// Convert Gauge camera `Lens` coordinates `[x_widths, y_heights, z_heights]` + `(pan, tilt, roll)` deg
/// into a world-space `Se3`.
pub(crate) fn gauge_camera_to_world_se3(
    seq: &Sequence,
    pos_wh: [f64; 3],
    pan: f64,
    tilt: f64,
    roll: f64,
    fov: f64,
) -> Se3 {
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let lens = Lens {
        at: pos_wh,
        pan,
        tilt,
        roll,
        fov,
    };
    gauge_pose_to_world(seq, Se3::from_lens(&lens, (aspect, 1.0)))
}

/// True if `seq` has no legacy tracks and carries a Layer-P/E `World`.
#[inline]
pub(crate) fn is_trackless_world(seq: &Sequence) -> bool {
    seq.tracks.is_empty() && seq.world.is_some()
}

/// True if `id` names any Layer-P domain, sensor, light, or media source in `seq`.
pub(crate) fn world_entity_exists(seq: &Sequence, id: &str) -> bool {
    seq.world
        .as_ref()
        .and_then(|w| w.physics.as_deref())
        .is_some_and(|p| {
            p.domains.iter().any(|d| d.id() == id)
                || p.sensors.iter().any(|s| s.id == id)
                || p.lights.iter().any(|l| l.id == id)
                || p.media_sources.iter().any(|m| m.id == id)
        })
}

/// Read the active Layer-P camera sensor in Gauge `Lens` coordinates at `at`.
/// Returns `(cam_id, [x_w, y_h, z_h], pan, tilt, roll, fov)`.
pub(crate) fn world_camera_lens_at(
    seq: &Sequence,
    at: Time,
) -> Option<(String, [f64; 3], f64, f64, f64, f64)> {
    let world = seq.world.as_ref()?;
    let phys = world.physics.as_deref()?;
    let (world_at, obs_id) = if let Some(out) = world.output.as_deref()
        && let Some(cut) = out
            .cuts
            .iter()
            .filter(|c| c.contains_out_flicks(at.flicks()))
            .max_by_key(|c| c.layer)
    {
        (
            Time::from_flicks(cut.out_to_world_flicks(at.flicks())),
            Some(cut.observer_id.as_str()),
        )
    } else {
        (at, None)
    };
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
    let span = seq.rate.frame_duration().flicks().max(1);
    for ann in phys.annotations.iter().filter(|a| a.domain == cam.id) {
        let Some(ev) = evaluate_annotation_at_flicks(ann, world_at.flicks(), span) else {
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
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let lens = world_pose_to_gauge(seq, pose).to_lens((aspect, 1.0), fov);
    Some((cam.id.clone(), lens.at, lens.pan, lens.tilt, lens.roll, fov))
}

/// Evaluate a Layer-P domain's `(pos_wh, scale)` in Gauge frame-width/height units at `at`.
pub(crate) fn world_domain_pos_scale_at(
    seq: &Sequence,
    id: &str,
    at: Time,
) -> Option<([f64; 3], f64)> {
    let phys = seq.world.as_ref()?.physics.as_deref()?;
    let (mut pose, mut scale) = phys.domains.iter().find_map(|d| match d {
        PhysicsDomainSpec::VisualMesh {
            id: did,
            pose,
            scale,
            ..
        } if did == id => Some((*pose, (scale[0] + scale[1] + scale[2]) / 3.0)),
        PhysicsDomainSpec::RigidBody { id: did, pose, .. }
        | PhysicsDomainSpec::VisualText { id: did, pose, .. }
            if did == id =>
        {
            Some((*pose, 1.0))
        }
        _ => None,
    })?;
    let span = seq.rate.frame_duration().flicks().max(1);
    for ann in phys.annotations.iter().filter(|a| a.domain == id) {
        let Some(ev) = evaluate_annotation_at_flicks(ann, at.flicks(), span) else {
            continue;
        };
        match ann.port.as_str() {
            "se3_pose" | "pose" => {
                if let EvaluatedAnnotation::Se3 { pose: p, .. } = ev {
                    pose = p;
                }
            }
            "scale" => match ev {
                EvaluatedAnnotation::Vec(v) if v.len() >= 3 => {
                    scale = (v[0] + v[1] + v[2]) / 3.0;
                }
                other => {
                    let s = other.as_scalar();
                    if s.is_finite() && s > 0.0 {
                        scale = s;
                    }
                }
            },
            _ => {}
        }
    }
    let g = world_pose_to_gauge(seq, pose);
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    Some(([g.trans[0] / aspect, g.trans[1], g.trans[2]], scale))
}

/// One frame-indexed camera keyframe in Gauge lens coordinates.
pub(crate) struct WorldCameraKey {
    pub(crate) frame: i64,
    pub(crate) at: [f64; 3],
    pub(crate) pan: f64,
    pub(crate) tilt: f64,
    pub(crate) roll: f64,
    pub(crate) fov: Option<f64>,
}

/// Build an `Op::SetWorld` script upserting a Layer-P camera trajectory (`SensorKind::Camera` +
/// `se3_pose` / `fov` annotations + default `ObserverCut` when output has no cuts).
pub(crate) fn write_world_camera_script(
    project: &Project,
    seq: &Sequence,
    cam_id: &str,
    keys: &[WorldCameraKey],
    default_fov: f64,
    cubic: bool,
) -> String {
    let mut world = seq.world.clone().unwrap_or_else(World::metric_y_up);
    let mut tmp_seq = seq.clone();
    tmp_seq.world = Some(world.clone());
    let first_pose = keys
        .first()
        .map(|k| {
            gauge_camera_to_world_se3(
                &tmp_seq,
                k.at,
                k.pan,
                k.tilt,
                k.roll,
                k.fov.unwrap_or(default_fov),
            )
        })
        .unwrap_or(Se3::IDENTITY);
    let first_fov = keys.first().and_then(|k| k.fov).unwrap_or(default_fov);
    let phys = world.physics_mut();
    if let Some(cam) = phys
        .sensors
        .iter_mut()
        .find(|s| s.id == cam_id && s.kind == SensorKind::Camera)
    {
        cam.pose = first_pose;
        cam.fov_y_deg = Some(first_fov);
    } else {
        phys.sensors.push(SensorDecl {
            id: cam_id.to_owned(),
            kind: SensorKind::Camera,
            pose: first_pose,
            width: Some(seq.width),
            height: Some(seq.height),
            fov_y_deg: Some(first_fov),
            ..SensorDecl::default()
        });
    }
    phys.annotations.retain(|a| {
        !(a.domain == cam_id
            && matches!(
                a.port.as_str(),
                "se3_pose" | "pose" | "fov" | "fov_y" | "fov_y_deg"
            ))
    });
    if keys.len() >= 2 {
        let pts: Vec<(i64, Se3)> = keys
            .iter()
            .map(|k| {
                (
                    seq.rate.time_of(k.frame).flicks(),
                    gauge_camera_to_world_se3(
                        &tmp_seq,
                        k.at,
                        k.pan,
                        k.tilt,
                        k.roll,
                        k.fov.unwrap_or(default_fov),
                    ),
                )
            })
            .collect();
        let t0 = pts[0].0;
        let t1 = pts.last().map_or(t0, |p| p.0);
        phys.annotations.push(ControlAnnotation {
            id: format!("{cam_id}_pose"),
            domain: cam_id.to_owned(),
            port: "se3_pose".to_owned(),
            t_flicks: t0,
            duration_flicks: Some((t1 - t0).max(1)),
            value: AnnotationValue::Se3Spline(pts),
            interpolation: if cubic {
                AnnotationInterpolation::Se3LieSpline
            } else {
                AnnotationInterpolation::Linear
            },
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        });
        let fov_pts: Vec<(i64, Vec<f64>)> = keys
            .iter()
            .filter_map(|k| k.fov.map(|v| (seq.rate.time_of(k.frame).flicks(), vec![v])))
            .collect();
        if fov_pts.len() >= 2
            && fov_pts
                .windows(2)
                .any(|w| (w[0].1[0] - w[1].1[0]).abs() > 1e-4)
        {
            let ft0 = fov_pts[0].0;
            let ft1 = fov_pts.last().map_or(ft0, |p| p.0);
            phys.annotations.push(ControlAnnotation {
                id: format!("{cam_id}_fov"),
                domain: cam_id.to_owned(),
                port: "fov_y_deg".to_owned(),
                t_flicks: ft0,
                duration_flicks: Some((ft1 - ft0).max(1)),
                value: AnnotationValue::Curve(fov_pts),
                interpolation: AnnotationInterpolation::Linear,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            });
        }
    }
    let out = world.output_mut();
    if out.cuts.is_empty() {
        let dur_flicks = seq.duration().max(seq.rate.time_of(1)).flicks();
        out.cuts.push(ObserverCut {
            id: "c0".to_owned(),
            observer_id: cam_id.to_owned(),
            duration_flicks: dur_flicks,
            ..ObserverCut::default()
        });
    }
    let op = Op::SetWorld {
        sequence: seq.id.clone(),
        world: Some(world),
    };
    let line = gauge_lang::print_op(project, Catalog::builtin(), &op);
    if project.sequences.len() > 1 {
        format!("use {}\n{line}", seq.id)
    } else {
        line
    }
}

fn find_seq_with_entity<'a>(state: &'a Project, id: &str) -> Option<&'a Sequence> {
    state.sequences.iter().find(|s| world_entity_exists(s, id))
}

fn entity_pose_mut<'a>(
    phys: &'a mut gauge_model::world::PhysicsSystem,
    id: &str,
) -> Option<(&'a mut Se3, Option<&'a mut [f64; 3]>)> {
    for d in &mut phys.domains {
        match d {
            PhysicsDomainSpec::VisualMesh {
                id: did,
                pose,
                scale,
                ..
            } if did == id => return Some((pose, Some(scale))),
            PhysicsDomainSpec::RigidBody { id: did, pose, .. }
            | PhysicsDomainSpec::VisualText { id: did, pose, .. }
                if did == id =>
            {
                return Some((pose, None));
            }
            PhysicsDomainSpec::Articulation {
                id: did, base_pose, ..
            } if did == id => return Some((base_pose, None)),
            _ => {}
        }
    }
    if let Some(s) = phys.sensors.iter_mut().find(|s| s.id == id) {
        return Some((&mut s.pose, None));
    }
    if let Some(l) = phys.lights.iter_mut().find(|l| l.id == id) {
        return Some((&mut l.pose, None));
    }
    if let Some(m) = phys.media_sources.iter_mut().find(|m| m.id == id) {
        return Some((&mut m.pose, None));
    }
    None
}

/// Lower `set-pose` directly onto Layer-P `World::physics` when `pose.clip` names a world entity.
pub(super) fn try_set_pose(state: &Project, pose: &SetPose) -> Option<Result<Vec<Op>, McpError>> {
    if state.clip(&pose.clip).is_some() {
        return None;
    }
    let seq = find_seq_with_entity(state, &pose.clip)?;
    if pose.position.is_none()
        && pose.rotation.is_none()
        && pose.scale.is_none()
        && pose.keys.is_empty()
    {
        return Some(Err(invalid(
            "`set-pose` gives `position`, `rotation`, `scale`, or `keys`".into(),
        )));
    }
    let mut world = seq.world.clone()?;
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let phys = world.physics_mut();
    let is_cam = phys
        .sensors
        .iter()
        .any(|s| s.id == pose.clip && s.kind == SensorKind::Camera);
    let (base_pos_wh, base_rot_deg, base_scale) = {
        let (p, sc) = entity_pose_mut(phys, &pose.clip)?;
        let g = world_pose_to_gauge(seq, *p);
        let (rx, ry, rz) = g.rot.to_euler_yxz_deg();
        let pos = [g.trans[0] / aspect, g.trans[1], g.trans[2]];
        let s = sc.as_ref().map_or(1.0, |v| (v[0] + v[1] + v[2]) / 3.0);
        (pos, [rx, ry, rz], s)
    };
    let new_pos = pose.position.unwrap_or(base_pos_wh);
    let new_rot = pose.rotation.unwrap_or(base_rot_deg);
    let new_se3 = if is_cam {
        gauge_camera_to_world_se3(seq, new_pos, new_rot[1], new_rot[0], new_rot[2], 50.0)
    } else {
        gauge_pos_rot_to_world_se3(seq, new_pos, new_rot)
    };
    if let Some((p, sc)) = entity_pose_mut(phys, &pose.clip) {
        if pose.position.is_some() || pose.rotation.is_some() {
            *p = new_se3;
        }
        if let (Some(s), Some(sc)) = (pose.scale, sc) {
            *sc = [s, s, s];
        }
    }
    if !pose.keys.is_empty() {
        let mut pose_pts = Vec::new();
        let mut scale_pts = Vec::new();
        let mut interp_kind = if pose.cubic.unwrap_or(false) || pose.geodesic.unwrap_or(false) {
            AnnotationInterpolation::Se3LieSpline
        } else {
            AnnotationInterpolation::Linear
        };
        for key in &pose.keys {
            let when = match program_position(state, seq, &key.at) {
                Ok(t) => t,
                Err(e) => return Some(Err(e)),
            };
            if let Some(raw) = key.interp.as_deref() {
                let parsed = match Interp::parse(raw) {
                    Some(i) => i,
                    None => return Some(Err(invalid(format!("no interpolation `{raw}`")))),
                };
                if matches!(parsed, Interp::Hold) {
                    interp_kind = AnnotationInterpolation::StepZoh;
                }
            }
            if key.position.is_some() || key.rotation.is_some() {
                let kp = key.position.unwrap_or(new_pos);
                let kr = key.rotation.unwrap_or(new_rot);
                let se3 = if is_cam {
                    gauge_camera_to_world_se3(seq, kp, kr[1], kr[0], kr[2], 50.0)
                } else {
                    gauge_pos_rot_to_world_se3(seq, kp, kr)
                };
                pose_pts.push((when.flicks(), se3));
            }
            if let Some(s) = key.scale {
                scale_pts.push((when.flicks(), vec![s, s, s]));
            }
        }
        if !pose_pts.is_empty() {
            pose_pts.sort_by_key(|(t, _)| *t);
            let t0 = pose_pts[0].0;
            let t1 = pose_pts.last().map_or(t0, |(t, _)| *t);
            phys.annotations.retain(|a| {
                !(a.domain == pose.clip && matches!(a.port.as_str(), "se3_pose" | "pose"))
            });
            phys.annotations.push(ControlAnnotation {
                id: format!("{}_pose", pose.clip),
                domain: pose.clip.clone(),
                port: "se3_pose".to_owned(),
                t_flicks: t0,
                duration_flicks: Some((t1 - t0).max(1)),
                value: AnnotationValue::Se3Spline(pose_pts),
                interpolation: interp_kind,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            });
        }
        if !scale_pts.is_empty() {
            scale_pts.sort_by_key(|(t, _)| *t);
            let t0 = scale_pts[0].0;
            let t1 = scale_pts.last().map_or(t0, |(t, _)| *t);
            phys.annotations
                .retain(|a| !(a.domain == pose.clip && a.port == "scale"));
            phys.annotations.push(ControlAnnotation {
                id: format!("{}_scale", pose.clip),
                domain: pose.clip.clone(),
                port: "scale".to_owned(),
                t_flicks: t0,
                duration_flicks: Some((t1 - t0).max(1)),
                value: AnnotationValue::Curve(scale_pts),
                interpolation: AnnotationInterpolation::Linear,
                origin: AnnotationOrigin::UserControl,
                tags: BTreeMap::new(),
            });
        }
        let _ = base_scale;
    }
    Some(Ok(vec![Op::SetWorld {
        sequence: seq.id.clone(),
        world: Some(world),
    }]))
}

/// Lower `set-camera` onto Layer-P `SensorDecl` (`SensorKind::Camera`) when `camera.clip` is not a legacy clip.
pub(super) fn try_set_camera(
    state: &Project,
    camera: &SetCamera,
) -> Option<Result<Vec<Op>, McpError>> {
    if state.clip(&camera.clip).is_some() {
        return None;
    }
    let seq = find_seq_with_entity(state, &camera.clip)
        .or_else(|| state.sequences.iter().find(|s| s.world.is_some()))?;
    let mut world = seq.world.clone()?;
    let aspect = f64::from(seq.width.max(1)) / f64::from(seq.height.max(1));
    let default_fov = if is_metric_yup(seq) {
        50.0
    } else {
        Camera::RESTING_FOV
    };
    let phys = world.physics_mut();
    let idx = phys
        .sensors
        .iter()
        .position(|s| s.id == camera.clip && s.kind == SensorKind::Camera);
    let cam = match idx {
        Some(i) => &mut phys.sensors[i],
        None => {
            phys.sensors.push(SensorDecl {
                id: camera.clip.clone(),
                kind: SensorKind::Camera,
                width: Some(seq.width),
                height: Some(seq.height),
                fov_y_deg: Some(default_fov),
                ..SensorDecl::default()
            });
            phys.sensors.last_mut().expect("just pushed")
        }
    };
    let fov = camera.fov.or(cam.fov_y_deg).unwrap_or(default_fov);
    cam.fov_y_deg = Some(fov);
    if camera.position.is_some()
        || camera.pan.is_some()
        || camera.tilt.is_some()
        || camera.roll.is_some()
    {
        let cur = world_pose_to_gauge(seq, cam.pose).to_lens((aspect, 1.0), fov);
        let at = camera.position.unwrap_or(cur.at);
        let pan = camera.pan.unwrap_or(cur.pan);
        let tilt = camera.tilt.unwrap_or(cur.tilt);
        let roll = camera.roll.unwrap_or(cur.roll);
        cam.pose = gauge_camera_to_world_se3(seq, at, pan, tilt, roll, fov);
    }
    if camera.look_at.is_some()
        || camera.framing.is_some()
        || camera.headroom.is_some()
        || camera.frame_x.is_some()
        || camera.avoid.is_some()
    {
        let mut toric = cam.toric.clone().unwrap_or_default();
        if let Some(target) = &camera.look_at {
            toric.look_at = target.clone();
        }
        if let Some(framing) = &camera.framing {
            toric.framing = Some(framing.clone());
        }
        if let Some(hr) = camera.headroom {
            toric.headroom = Some(hr);
        }
        if let Some(fx) = camera.frame_x {
            toric.frame_x = Some(fx);
        }
        if let Some(av) = &camera.avoid {
            toric.avoid = Some(av.clone());
        }
        if toric.look_at.is_empty() && toric == ToricFramingDecl::default() {
            cam.toric = None;
        } else {
            cam.toric = Some(toric);
        }
    }
    let _ = (camera.focus, camera.aperture, camera.geodesic, camera.cubic);
    Some(Ok(vec![Op::SetWorld {
        sequence: seq.id.clone(),
        world: Some(world),
    }]))
}

/// Lower `set-handles` onto `VisualMeshProps.handles`.
pub(super) fn try_set_handles(
    state: &Project,
    handles: &SetHandles,
) -> Option<Result<Vec<Op>, McpError>> {
    if state.clip(&handles.clip).is_some() {
        return None;
    }
    let seq = find_seq_with_entity(state, &handles.clip)?;
    let mut world = seq.world.clone()?;
    let phys = world.physics_mut();
    let domain = phys.domains.iter_mut().find(|d| d.id() == handles.clip)?;
    if let PhysicsDomainSpec::VisualMesh { props, .. } = domain {
        props.get_or_insert_with(Default::default).handles = Some(handles.handles.clone());
        return Some(Ok(vec![Op::SetWorld {
            sequence: seq.id.clone(),
            world: Some(world),
        }]));
    }
    None
}

/// Lower `set-soft-surface` onto `PhysicsDomainSpec::Cloth`.
pub(super) fn try_set_soft_surface(
    state: &Project,
    surface: &SetSoftSurface,
) -> Option<Result<Vec<Op>, McpError>> {
    if state.clip(&surface.clip).is_some() {
        return None;
    }
    let seq = find_seq_with_entity(state, &surface.clip)?;
    let mut world = seq.world.clone()?;
    let phys = world.physics_mut();
    if let Some(g) = surface.world_gravity {
        phys.gravity[1] = -g.abs();
    }
    let domain = phys.domains.iter_mut().find(|d| d.id() == surface.clip)?;
    if let PhysicsDomainSpec::Cloth {
        stretch_stiffness,
        bending_stiffness,
        damping,
        area_density,
        ..
    } = domain
    {
        if let Some(v) = surface.stretch {
            *stretch_stiffness = v;
        }
        if let Some(v) = surface.bending {
            *bending_stiffness = v;
        }
        if let Some(v) = surface.linear_drag {
            *damping = v;
        }
        if let Some(v) = surface.mass {
            *area_density = Some(v);
        }
        let _ = (
            &surface.pin,
            surface.wind_x,
            surface.wind_z,
            surface.friction,
        );
        return Some(Ok(vec![Op::SetWorld {
            sequence: seq.id.clone(),
            world: Some(world),
        }]));
    }
    None
}

fn parse_hex_color(s: &str) -> Option<[f64; 3]> {
    let hex = s.trim().strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([
        f64::from(r) / 255.0,
        f64::from(g) / 255.0,
        f64::from(b) / 255.0,
    ])
}

/// Lower `upsert-light` onto Layer-P `World::physics.lights` when targeting a world light or trackless sequence.
pub(super) fn try_upsert_light(
    state: &Project,
    light: &UpsertLight,
) -> Option<Result<Vec<Op>, McpError>> {
    if state.clip(&light.clip).is_some() {
        return None;
    }
    if let Some(track) = light.track.as_deref()
        && state
            .sequences
            .iter()
            .any(|s| s.tracks.iter().any(|t| t.id == track))
    {
        return None;
    }
    let seq = find_seq_with_entity(state, &light.clip)
        .or_else(|| state.sequences.iter().find(|s| is_trackless_world(s)))
        .or_else(|| {
            (light.track.is_none())
                .then(|| state.sequences.iter().find(|s| s.world.is_some()))
                .flatten()
        })?;
    let mut world = seq.world.clone()?;
    let phys = world.physics_mut();
    let idx = phys.lights.iter().position(|l| l.id == light.clip);
    let decl = match idx {
        Some(i) => &mut phys.lights[i],
        None => {
            phys.lights.push(LightDecl {
                id: light.clip.clone(),
                ..LightDecl::default()
            });
            phys.lights.last_mut().expect("just pushed")
        }
    };
    if let Some(kind) = light.kind.as_deref() {
        match LightKind::from_id(kind) {
            Some(k) => decl.kind = k,
            None => return Some(Err(invalid(format!("unknown light kind `{kind}`")))),
        }
    }
    if let Some(pos) = light.position {
        decl.pose = gauge_pos_rot_to_world_se3(seq, pos, [0.0; 3]);
    }
    if let Some(color) = light.color.as_deref()
        && let Some(rgb) = parse_hex_color(color)
    {
        decl.color_rgb = rgb;
    }
    if let Some(v) = light.intensity {
        decl.intensity = v;
    }
    if let Some(v) = light.shadow {
        decl.shadow_strength = Some(v.clamp(0.0, 1.0));
        decl.shadow = v > 0.0;
    }
    if let Some(v) = light.size {
        decl.radius_m = Some(v);
    }
    if let Some(img) = &light.image {
        decl.environment_path = Some(img.clone());
    }
    if let Some(sh) = light.sh_coeffs.as_deref() {
        let nums: Vec<f64> = sh
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .filter_map(|t| t.parse::<f64>().ok())
            .collect();
        if let Ok(arr) = <[f64; 27]>::try_from(nums.as_slice()) {
            decl.sh_coeffs = Some(arr);
        }
    }
    let _ = (&light.at, &light.dur);
    Some(Ok(vec![Op::SetWorld {
        sequence: seq.id.clone(),
        world: Some(world),
    }]))
}

/// Lower `upsert-kernel` onto Layer-E `Op::Output` when targeting a trackless sequence / cut.
pub(super) fn try_upsert_kernel(
    state: &Project,
    kernel: &UpsertKernel,
) -> Option<Result<Vec<Op>, McpError>> {
    if let Some(clip) = kernel.clip.as_deref() {
        if state.clip(clip).is_some() {
            return None;
        }
        let seq = state.sequences.iter().find(|s| {
            s.id.as_str() == clip
                || clip == "world"
                || s.world
                    .as_ref()
                    .and_then(|w| w.output.as_deref())
                    .is_some_and(|o| o.cuts.iter().any(|c| c.id == clip))
        })?;
        let kind = kernel
            .params
            .get("stdlib")
            .or_else(|| kernel.params.get("op"))
            .and_then(Value::as_str)
            .unwrap_or("kernel.fx")
            .to_owned();
        let op_id = match kernel.index {
            Some(i) => format!("{clip}_k{i}"),
            None => format!(
                "{clip}_k{}",
                seq.world
                    .as_ref()
                    .and_then(|w| w.output.as_deref())
                    .map_or(0, |o| o.optical_ops.len())
            ),
        };
        let mut op = OutputKernelOp {
            id: op_id,
            kind,
            op: kernel
                .params
                .get("op")
                .and_then(Value::as_str)
                .map(str::to_owned),
            code: kernel
                .params
                .get("code")
                .and_then(Value::as_str)
                .map(str::to_owned),
            aux: kernel
                .params
                .get("aux")
                .and_then(Value::as_str)
                .map(str::to_owned),
            ..OutputKernelOp::default()
        };
        for (k, v) in &kernel.params {
            if matches!(k.as_str(), "stdlib" | "op" | "code" | "aux") {
                continue;
            }
            if let Some(n) = v.as_f64() {
                op.params.insert(k.clone(), n);
            } else if let Some(b) = v.as_bool() {
                op.typed_params
                    .insert(k.clone(), Param::Static(MVal::Bool(b)));
            } else if let Some(s) = v.as_str() {
                op.typed_params
                    .insert(k.clone(), Param::Static(MVal::Text(s.to_owned())));
            }
        }
        return Some(Ok(vec![Op::Output {
            sequence: seq.id.clone(),
            edit: OutputEdit::UpsertOpticalOp(op),
        }]));
    }
    if let Some(tr_id) = kernel.transition.as_deref() {
        let seq = state.sequences.iter().find(|s| {
            s.world
                .as_ref()
                .and_then(|w| w.output.as_deref())
                .is_some_and(|o| o.cuts.iter().any(|c| c.id == tr_id))
        })?;
        let mut cut = seq
            .world
            .as_ref()?
            .output
            .as_deref()?
            .cuts
            .iter()
            .find(|c| c.id == tr_id)?
            .clone();
        if let Some(s) = kernel.params.get("stdlib").and_then(Value::as_str) {
            cut.transition = Some(s.to_owned());
        }
        if let Some(c) = kernel.params.get("code").and_then(Value::as_str) {
            cut.transition_code = Some(c.to_owned());
        }
        if let Some(a) = kernel.params.get("aux").and_then(Value::as_str) {
            cut.transition_aux = Some(a.to_owned());
        }
        for (k, v) in &kernel.params {
            if matches!(k.as_str(), "stdlib" | "code" | "aux") {
                continue;
            }
            if let Some(n) = v.as_f64() {
                cut.transition_params
                    .insert(k.clone(), Param::Static(MVal::Number(n)));
            }
        }
        return Some(Ok(vec![Op::Output {
            sequence: seq.id.clone(),
            edit: OutputEdit::UpsertCut(cut),
        }]));
    }
    None
}

/// Lower `bind-field` onto Layer-P domain/light/media_source or Layer-E overlay asset path.
pub(super) fn try_bind_field(
    state: &Project,
    bind: &BindField,
) -> Option<Result<Vec<Op>, McpError>> {
    if state.clip(&bind.clip).is_some() {
        return None;
    }
    let seq = find_seq_with_entity(state, &bind.clip).or_else(|| {
        state.sequences.iter().find(|s| {
            s.world
                .as_ref()
                .and_then(|w| w.output.as_deref())
                .is_some_and(|o| o.overlays.iter().any(|ov| ov.id == bind.clip))
        })
    })?;
    let mut world = seq.world.clone()?;
    let mut updated = false;
    if let Some(phys) = world.physics.as_deref_mut() {
        for d in &mut phys.domains {
            if let PhysicsDomainSpec::VisualMesh { id, asset_path, .. } = d
                && *id == bind.clip
            {
                *asset_path = Some(bind.path.clone());
                updated = true;
            }
        }
        for l in &mut phys.lights {
            if l.id == bind.clip {
                l.environment_path = Some(bind.path.clone());
                updated = true;
            }
        }
        for m in &mut phys.media_sources {
            if m.id == bind.clip {
                m.media_path = bind.path.clone();
                updated = true;
            }
        }
    }
    if !updated
        && let Some(out) = world.output.as_deref_mut()
        && let Some(ov) = out.overlays.iter_mut().find(|o| o.id == bind.clip)
    {
        ov.asset_path = Some(bind.path.clone());
        updated = true;
    }
    let _ = &bind.param;
    updated.then(|| {
        Ok(vec![Op::SetWorld {
            sequence: seq.id.clone(),
            world: Some(world),
        }])
    })
}

/// Lower `set-role` onto Layer-P `VisualMeshProps.role` or `MediaSourceDecl.kind`.
pub(super) fn try_set_role(state: &Project, role: &SetRole) -> Option<Result<Vec<Op>, McpError>> {
    if state.clip(&role.clip).is_some() {
        return None;
    }
    let seq = find_seq_with_entity(state, &role.clip)?;
    let mut world = seq.world.clone()?;
    let word = match role.role {
        RoleName::Foreground => EntityRole::Foreground,
        RoleName::Shell => EntityRole::EnvironmentShell,
        RoleName::Plate => EntityRole::BackdropPlate,
    }
    .id();
    let phys = world.physics_mut();
    let mut updated = false;
    for d in &mut phys.domains {
        if let PhysicsDomainSpec::VisualMesh { id, props, .. } = d
            && *id == role.clip
        {
            props.get_or_insert_with(Default::default).role = Some(word.to_owned());
            updated = true;
        }
    }
    for m in &mut phys.media_sources {
        if m.id == role.clip {
            m.kind = match role.role {
                RoleName::Plate => MediaSourceKind::BackdropPlate,
                RoleName::Foreground | RoleName::Shell => MediaSourceKind::VideoScreen,
            };
            updated = true;
        }
    }
    updated.then(|| {
        Ok(vec![Op::SetWorld {
            sequence: seq.id.clone(),
            world: Some(world),
        }])
    })
}

/// The clips and Layer-P/E entities a change makes, changes or removes, the buckets they are in,
/// and where on the program each starts.
pub(super) fn targets(before: &Project, after: &Project, max_targets: usize) -> Value {
    let mut clips = Vec::new();
    let mut tracks = BTreeSet::new();
    let mut times = Vec::new();
    for sequence in &after.sequences {
        let clock = Clock::of_sequence(sequence);
        for track in &sequence.tracks {
            for clip in &track.clips {
                if before.clip(clip.id.as_str()) != Some(clip) && clips.len() < max_targets {
                    clips.push(clip.id.to_string());
                    tracks.insert(track.id.to_string());
                    let time = clock.print_position(clip.start);
                    if !times.contains(&time) && times.len() < max_targets {
                        times.push(time);
                    }
                }
            }
        }
    }
    for sequence in &before.sequences {
        for track in &sequence.tracks {
            for clip in &track.clips {
                if after.clip(clip.id.as_str()).is_none() && clips.len() < max_targets {
                    clips.push(clip.id.to_string());
                    tracks.insert(track.id.to_string());
                }
            }
        }
    }
    collect_world_targets(
        before,
        after,
        &mut clips,
        &mut tracks,
        &mut times,
        max_targets,
    );
    if clips.is_empty()
        && let Some((sequence, from, _)) = super::changed_range(before, after)
    {
        times.push(Clock::of_sequence(&sequence).print_position(from));
    }
    serde_json::json!({
        "clips": clips,
        "tracks": tracks.into_iter().take(max_targets).collect::<Vec<_>>(),
        "times": times,
    })
}

/// Collect Layer-P / Layer-E entity IDs and timestamps changed between `before` and `after`.
fn collect_world_targets(
    before: &Project,
    after: &Project,
    clips: &mut Vec<String>,
    tracks: &mut BTreeSet<String>,
    times: &mut Vec<String>,
    max_targets: usize,
) {
    let mut push_id = |id: &str, bucket: &str, time: Option<String>| {
        if clips.len() < max_targets && !clips.iter().any(|c| c == id) {
            clips.push(id.to_owned());
            tracks.insert(bucket.to_owned());
            if let Some(t) = time
                && !times.contains(&t)
                && times.len() < max_targets
            {
                times.push(t);
            }
        }
    };
    for seq in &after.sequences {
        let clock = Clock::of_sequence(seq);
        let prev = before
            .sequence(seq.id.as_str())
            .and_then(|s| s.world.as_ref());
        let Some(cur) = seq.world.as_ref() else {
            continue;
        };
        if let Some(phys) = cur.physics.as_deref() {
            let prev_phys = prev.and_then(|w| w.physics.as_deref());
            for d in &phys.domains {
                let same = prev_phys.and_then(|p| p.domains.iter().find(|pd| pd.id() == d.id()))
                    == Some(d);
                if !same {
                    push_id(d.id(), "world", Some(clock.print_position(Time::ZERO)));
                }
            }
            for s in &phys.sensors {
                let same =
                    prev_phys.and_then(|p| p.sensors.iter().find(|ps| ps.id == s.id)) == Some(s);
                if !same {
                    push_id(&s.id, "world", Some(clock.print_position(Time::ZERO)));
                }
            }
            for l in &phys.lights {
                let same =
                    prev_phys.and_then(|p| p.lights.iter().find(|pl| pl.id == l.id)) == Some(l);
                if !same {
                    push_id(&l.id, "world", Some(clock.print_position(Time::ZERO)));
                }
            }
            for m in &phys.media_sources {
                let same = prev_phys.and_then(|p| p.media_sources.iter().find(|pm| pm.id == m.id))
                    == Some(m);
                if !same {
                    push_id(
                        &m.id,
                        "world",
                        Some(clock.print_position(Time::from_flicks(m.start_flicks))),
                    );
                }
            }
        }
        if let Some(out) = cur.output.as_deref() {
            let prev_out = prev.and_then(|w| w.output.as_deref());
            for c in &out.cuts {
                let same = prev_out.and_then(|o| o.cuts.iter().find(|pc| pc.id == c.id)) == Some(c);
                if !same {
                    push_id(
                        &c.id,
                        "output",
                        Some(clock.print_position(Time::from_flicks(c.out_start_flicks))),
                    );
                }
            }
            for ov in &out.overlays {
                let same =
                    prev_out.and_then(|o| o.overlays.iter().find(|po| po.id == ov.id)) == Some(ov);
                if !same {
                    push_id(
                        &ov.id,
                        "output",
                        Some(clock.print_position(Time::from_flicks(ov.start_flicks))),
                    );
                }
            }
            for op in &out.optical_ops {
                let same = prev_out.and_then(|o| o.optical_ops.iter().find(|po| po.id == op.id))
                    == Some(op);
                if !same {
                    push_id(&op.id, "output", None);
                }
            }
            for op in &out.audio_ops {
                let same =
                    prev_out.and_then(|o| o.audio_ops.iter().find(|po| po.id == op.id)) == Some(op);
                if !same {
                    push_id(&op.id, "output", None);
                }
            }
        }
    }
    for seq in &before.sequences {
        let Some(prev) = seq.world.as_ref() else {
            continue;
        };
        let cur = after
            .sequence(seq.id.as_str())
            .and_then(|s| s.world.as_ref());
        if let Some(prev_phys) = prev.physics.as_deref() {
            let cur_phys = cur.and_then(|w| w.physics.as_deref());
            for d in &prev_phys.domains {
                if !cur_phys.is_some_and(|p| p.domains.iter().any(|cd| cd.id() == d.id())) {
                    push_id(d.id(), "world", None);
                }
            }
            for s in &prev_phys.sensors {
                if !cur_phys.is_some_and(|p| p.sensors.iter().any(|cs| cs.id == s.id)) {
                    push_id(&s.id, "world", None);
                }
            }
            for l in &prev_phys.lights {
                if !cur_phys.is_some_and(|p| p.lights.iter().any(|cl| cl.id == l.id)) {
                    push_id(&l.id, "world", None);
                }
            }
        }
        if let Some(prev_out) = prev.output.as_deref() {
            let cur_out = cur.and_then(|w| w.output.as_deref());
            for c in &prev_out.cuts {
                if !cur_out.is_some_and(|o| o.cuts.iter().any(|cc| cc.id == c.id)) {
                    push_id(&c.id, "output", None);
                }
            }
            for ov in &prev_out.overlays {
                if !cur_out.is_some_and(|o| o.overlays.iter().any(|co| co.id == ov.id)) {
                    push_id(&ov.id, "output", None);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_lang::{apply_script, print_ops};
    use gauge_model::world::VisualMeshProps;
    use gauge_model::{Catalog, Id, Rate, Sequence};

    fn trackless_project() -> Project {
        let mut world = World::metric_y_up();
        world.seconds = Some(2.0);
        let phys = world.physics_mut();
        phys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "hero".to_owned(),
            pose: Se3::from_translation([0.0, 0.0, -3.0]),
            scale: [1.0, 1.0, 1.0],
            asset_path: None,
            geo_graph: None,
            material_override: None,
            is_environment_shell: false,
            props: Some(Box::new(VisualMeshProps::default())),
        });
        phys.sensors.push(SensorDecl {
            id: "cam".to_owned(),
            kind: SensorKind::Camera,
            pose: Se3::IDENTITY,
            width: Some(1280),
            height: Some(720),
            fov_y_deg: Some(50.0),
            ..SensorDecl::default()
        });
        let out = world.output_mut();
        out.cuts.push(ObserverCut {
            id: "c0".to_owned(),
            observer_id: "cam".to_owned(),
            duration_flicks: Time::from_seconds(2.0).unwrap().flicks(),
            ..ObserverCut::default()
        });
        let seq = Sequence {
            id: Id::new("main").unwrap(),
            name: "Main".to_owned(),
            rate: Rate::new(24, 1).unwrap(),
            drop_frame: false,
            width: 1280,
            height: 720,
            sample_rate: 48_000,
            color: Default::default(),
            metres: None,
            tracks: Vec::new(),
            markers: Vec::new(),
            world: Some(world),
            warp: None,
            start: Time::ZERO,
        };
        Project {
            name: "Trackless".to_owned(),
            media: Vec::new(),
            sequences: vec![seq],
            retired: Default::default(),
        }
    }

    #[test]
    fn trackless_world_tx_own_ops_roundtrip_and_diff_targets() {
        let catalog = Catalog::builtin();
        let before = trackless_project();

        let pose_op = SetPose {
            clip: "hero".to_owned(),
            position: Some([0.2, -0.1, 2.5]),
            rotation: Some([0.0, 30.0, 0.0]),
            scale: Some(1.5),
            keys: vec![],
            geodesic: None,
            cubic: None,
        };
        let ops = try_set_pose(&before, &pose_op)
            .expect("handled by world")
            .expect("ok");
        let script = print_ops(&before, catalog, &ops);
        let after = apply_script(&before, catalog, &script)
            .expect("round-trips through apply_script")
            .project;
        assert!(after.sequences[0].tracks.is_empty());
        assert!(super::super::changed_range(&before, &after).is_some());
        let t = targets(&before, &after, 16);
        assert!(
            t["clips"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v.as_str() == Some("hero")),
            "expected `hero` in targets: {t}"
        );

        // Camera + Toric framing
        let cam_op = SetCamera {
            clip: "cam".to_owned(),
            position: Some([0.0, 0.0, 0.5]),
            pan: Some(10.0),
            tilt: None,
            roll: None,
            fov: Some(35.0),
            focus: None,
            aperture: None,
            look_at: Some("hero".to_owned()),
            geodesic: None,
            cubic: None,
            framing: Some("medium".to_owned()),
            headroom: Some(0.15),
            frame_x: None,
            avoid: None,
        };
        let cam_ops = try_set_camera(&after, &cam_op)
            .expect("handled by world")
            .expect("ok");
        let after_cam = apply_script(&after, catalog, &print_ops(&after, catalog, &cam_ops))
            .expect("camera applies")
            .project;
        let cam = &after_cam.sequences[0]
            .world
            .as_ref()
            .unwrap()
            .physics
            .as_deref()
            .unwrap()
            .sensors[0];
        assert_eq!(cam.fov_y_deg, Some(35.0));
        assert_eq!(cam.toric.as_ref().map(|t| t.look_at.as_str()), Some("hero"));

        // Light upsert + kernel op + role + handles
        let light_op = UpsertLight {
            clip: "key".to_owned(),
            track: None,
            at: None,
            dur: None,
            kind: Some("point".to_owned()),
            position: Some([1.0, -1.0, 1.0]),
            color: Some("#ffeedd".to_owned()),
            intensity: Some(2.5),
            shadow: Some(0.8),
            size: Some(0.5),
            sh_coeffs: None,
            image: None,
        };
        let l_ops = try_upsert_light(&after_cam, &light_op)
            .expect("light handled")
            .expect("ok");
        let after_light =
            apply_script(&after_cam, catalog, &print_ops(&after_cam, catalog, &l_ops))
                .expect("light applies")
                .project;
        assert_eq!(
            after_light.sequences[0]
                .world
                .as_ref()
                .unwrap()
                .physics
                .as_deref()
                .unwrap()
                .lights
                .len(),
            1
        );

        let role_op = SetRole {
            clip: "hero".to_owned(),
            role: RoleName::Shell,
        };
        let r_ops = try_set_role(&after_light, &role_op)
            .expect("role handled")
            .expect("ok");
        let after_role = apply_script(
            &after_light,
            catalog,
            &print_ops(&after_light, catalog, &r_ops),
        )
        .expect("role applies")
        .project;
        let handles_op = SetHandles {
            clip: "hero".to_owned(),
            handles: "0:0.1,0,0".to_owned(),
        };
        let h_ops = try_set_handles(&after_role, &handles_op)
            .expect("handles handled")
            .expect("ok");
        let after_handles = apply_script(
            &after_role,
            catalog,
            &print_ops(&after_role, catalog, &h_ops),
        )
        .expect("handles apply")
        .project;

        let mut kparams = BTreeMap::new();
        kparams.insert("stdlib".to_owned(), serde_json::json!("grade.cdl"));
        kparams.insert("p0".to_owned(), serde_json::json!(1.1));
        let k_op = UpsertKernel {
            clip: Some("c0".to_owned()),
            index: None,
            transition: None,
            params: kparams,
        };
        let k_ops = try_upsert_kernel(&after_handles, &k_op)
            .expect("kernel handled")
            .expect("ok");
        let after_k = apply_script(
            &after_handles,
            catalog,
            &print_ops(&after_handles, catalog, &k_ops),
        )
        .expect("kernel applies")
        .project;
        assert_eq!(
            after_k.sequences[0]
                .world
                .as_ref()
                .unwrap()
                .output
                .as_deref()
                .unwrap()
                .optical_ops
                .len(),
            1
        );

        // Camera trajectory script round-trip
        let traj_script = write_world_camera_script(
            &after_k,
            &after_k.sequences[0],
            "cam",
            &[
                WorldCameraKey {
                    frame: 0,
                    at: [0.0, 0.0, 0.0],
                    pan: 0.0,
                    tilt: 0.0,
                    roll: 0.0,
                    fov: Some(50.0),
                },
                WorldCameraKey {
                    frame: 24,
                    at: [0.2, 0.0, 0.1],
                    pan: 15.0,
                    tilt: -5.0,
                    roll: 0.0,
                    fov: Some(45.0),
                },
            ],
            50.0,
            true,
        );
        let after_traj = apply_script(&after_k, catalog, &traj_script)
            .expect("camera trajectory applies")
            .project;
        let (_, at0, _, _, _, fov0) =
            world_camera_lens_at(&after_traj.sequences[0], Time::ZERO).expect("camera at 0");
        assert!(at0[0].abs() < 1e-3 && (fov0 - 50.0).abs() < 1e-3);
    }
}
