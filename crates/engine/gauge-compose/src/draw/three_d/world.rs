//! Clips in depth as they are in the world at a moment, for one who measures a scene and
//! draws none of it.
//!
//! What stands on what is not in a frame: a foot a hundredth of the frame over a floor is a
//! pixel or two, and behind the floor it is no pixel at all. It is in the numbers a frame is
//! drawn from, which are the ones here: a clip's plane ([`Plane::of`]), the plane behind it
//! where it has a `depth`, and a mesh's triangles where its file's animation has them then
//! ([`mesh::in_the_world`]). Nothing is drawn to say them, and no picture is read, so they
//! are the same whatever size the sequence is.
//!
//! The world here is the one of this module's top, by the frame's height and not its pixels:
//! x to the right, y down, z away from the viewer, from the middle of the frame at `z=0`.

use super::*;

/// What a clip in depth is, in the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// A flat picture: one rectangle.
    Flat,
    /// A picture with a `depth`: the box between its front and its back.
    Solid,
    /// A mesh: its triangles.
    Mesh,
}

/// A clip in depth as it is in the world at a moment.
pub struct InDepth {
    pub clip: String,
    pub form: Form,
    /// Its corners: a flat clip's four, going round; a solid's eight, its front's four and
    /// then its back's, each behind the one it is of; every corner of a mesh's triangles.
    pub corners: Vec<[f64; 3]>,
    /// Whether it fills what its corners go round. A shape that is no plain rectangle, a
    /// solid with a bevel, and a mesh do not: they are within it.
    pub filled: bool,
    /// Whether its surface closes round it, so that a line that goes into it comes out of it
    /// again: a solid, a box, a ball, a cylinder, and a file's mesh with no open edge. Of
    /// such a thing a surface has a side that is inside it, and its underside is told from
    /// its top. A flat clip has none, nor has a file's mesh that is open, a set rebuilt from
    /// a shot.
    pub closed: bool,
    /// Whether it bulges nowhere inward, so that what is between any of its corners is in
    /// it or on it: a flat clip, a solid, a box, a ball, a cylinder. Of a file's mesh, a
    /// table on four legs, that is not known, and it is taken not to be.
    pub convex: bool,
    /// How far down the world one more of its own `y` puts it. Other than 1 where a parent
    /// has scaled it, and none where a parent has turned it on the frame or tipped it in
    /// depth, so that its own `y` moves it across or back as well. A parent turned about its
    /// upright leaves down where it was.
    pub fall: Option<f64>,
    /// Its sides, a flat clip's four and a solid's twelve, each by its two corners. A mesh's
    /// are its triangles'.
    sides: Vec<[u32; 2]>,
    triangles: Vec<[u32; 3]>,
    surface: mesh::Standing,
}

impl InDepth {
    /// Where a ray from `from` along `way`, a unit long, first meets its surface, no further
    /// than `reach`: how far along, and the way the surface faces there, a unit long, toward
    /// either side of it. A surface the ray runs along is not met.
    pub fn meets(&self, from: [f64; 3], way: [f64; 3], reach: f64) -> Option<(f64, [f64; 3])> {
        self.surface.first(from, way, reach)
    }

    /// Its triangles as index triples into [`Self::corners`]. Back-face triangles on
    /// [`Form::Solid`] are not guaranteed to be outward-wound; callers needing orientation should
    /// compare facing signs or flip normals toward the ray.
    #[inline]
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }

    /// Its edges, each by its two ends: where it goes through another clip, one of these
    /// goes through that clip's surface.
    pub fn edges(&self) -> Vec<[[f64; 3]; 2]> {
        let ends = |[from, to]: [u32; 2]| [self.corners[from as usize], self.corners[to as usize]];
        if self.form != Form::Mesh {
            return self.sides.iter().copied().map(ends).collect();
        }
        // Two triangles share an edge, which is one edge.
        let mut sides: Vec<[u32; 2]> = self
            .triangles
            .iter()
            .flat_map(|[a, b, c]| [[*a, *b], [*b, *c], [*c, *a]])
            .map(|[from, to]| [from.min(to), from.max(to)])
            .collect();
        sides.sort_unstable();
        sides.dedup();
        sides.into_iter().map(ends).collect()
    }
}

/// What a sequence has in depth at a moment ([`crate::Compositor::in_depth`]).
#[derive(Default)]
pub struct World {
    /// Its clips in depth that draw, from the lowest track up. A camera, a light, a null, a
    /// signal, and an adjustment layer are none of them.
    pub clips: Vec<InDepth>,
    /// Clips in depth whose outline is their picture's own and not their numbers': a title, a
    /// nested sequence, media with alpha, particles, and a clip its masks cut. They are
    /// somewhere within their frame, and where is not read.
    pub unread: Vec<String>,
    /// The clips that draw out of depth, which are nowhere in the world.
    pub flat: Vec<String>,
}

pub(super) fn turns_of(right: Vector, forward: Vector) -> (f64, f64, f64) {
    let square = minus(right, times(forward, dot(right, forward)));
    let level = [forward[2], 0.0, -forward[0]];
    let right = if dot(square, square) > 1e-24 {
        unit(square)
    } else if dot(level, level) > 1e-24 {
        unit(level)
    } else {
        [1.0, 0.0, 0.0]
    };
    let down = cross(forward, right);
    gauge_geom::lie::Quat::from_basis(right, down, forward).to_euler_yxz_deg()
}

fn visual_mesh_by_id<'a>(plan: &'a SequencePlan, id: &str) -> Option<&'a VisualMeshPlan> {
    plan.visual_meshes
        .iter()
        .find(|vm| vm.raw_id == id || vm.id.as_str() == id)
}

fn visual_mesh_state_and_space(
    plan: &SequencePlan,
    vm: &VisualMeshPlan,
    at: Time,
) -> (Time, DomainState, Affine3, Option<f64>) {
    let world_at = resolve_world_time(plan, at);
    let span_flicks = plan.rate.frame_duration().flicks().max(1);
    let prop_poses = plan.env_cache.as_ref().and_then(|arc| {
        let mut cache = arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.sample_frame(world_at).map(|s| s.prop_poses)
    });
    let states = resolve_domain_states(plan, prop_poses.as_ref(), world_at, span_flicks, false);
    let state = states.get(&vm.raw_id).cloned().unwrap_or(DomainState {
        pose_metric: vm.pose_metric,
        scale: vm.scale,
        opacity: 1.0,
        enabled: true,
        handles: vm.props.as_ref().and_then(|p| p.handles.clone()),
    });
    let mpfh = world_scene::safe_mpfh(plan.metres_per_frame_height);
    let h = plan.height.max(1) as usize;
    let space = world_scene::visual_mesh_world_transform(state.pose_metric, state.scale, mpfh, h);
    let fit_height = vm.props.as_ref().and_then(|p| p.fit_height);
    (world_at, state, space, fit_height)
}

/// What the glTF/USD file of Layer-P `VisualMesh` `id` holds besides its triangles.
pub(in crate::draw) fn visual_mesh_file(
    plan: &SequencePlan,
    id: &str,
) -> std::result::Result<crate::MeshFile, String> {
    let vm = visual_mesh_by_id(plan, id).ok_or("it is no mesh of this sequence")?;
    let path = vm
        .asset_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("it is of no file")?;
    let read = mesh::loaded(path).map_err(|why| format!("`{path}` cannot be read: {why}"))?;
    let (_, size, tall) = mesh::fit(&read);
    let playing = (!read.animations.is_empty()).then_some(0);
    Ok(crate::MeshFile {
        triangles: read.triangles.len(),
        size: size.map(|side| side / tall),
        animations: read
            .animations
            .iter()
            .map(|animation| (animation.name.clone(), animation.length))
            .collect(),
        playing,
        cameras: read
            .cameras
            .iter()
            .map(|camera| crate::MeshCamera {
                name: camera.name.clone(),
                fov: camera.fov,
                aspect: camera.aspect,
            })
            .collect(),
        bones: read.bones(),
        morph_targets: read.morph_targets(),
        motion_health: read.motion_health(playing),
    })
}

/// The joints of the skin of Layer-P `VisualMesh` `id` at `at`.
pub(in crate::draw) fn visual_mesh_handles(
    plan: &SequencePlan,
    id: &str,
    at: Time,
) -> Vec<crate::MeshHandle> {
    let Some(vm) = visual_mesh_by_id(plan, id) else {
        return Vec::new();
    };
    let Some(path) = vm
        .asset_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Vec::new();
    };
    let Ok(read) = mesh::loaded(path) else {
        return Vec::new();
    };
    let (world_at, state, space, fit_height) = visual_mesh_state_and_space(plan, vm, at);
    let (middle, _, tall) = mesh::fit(&read);
    let time_s = world_at.seconds();
    let mpfh = world_scene::safe_mpfh(plan.metres_per_frame_height);
    let handles = state
        .handles
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            let eval_s = eval_handles_text(s, time_s, vm.fps);
            let inv = fit_height
                .filter(|&h| h > 1e-12)
                .map_or(mpfh, |h| (tall / h) * mpfh);
            mesh::parse_handles(&eval_s, inv)
        })
        .unwrap_or_default();
    let animation = (!read.animations.is_empty()).then_some((0usize, time_s));
    let ctrl = (animation.is_some() || !handles.is_empty()).then(|| super::gltf::PoseControl {
        animation,
        past_end: PastEnd::Again,
        parts: Vec::new(),
        morphs: Vec::new(),
        handles,
    });
    let by = 1.0 / f64::from(plan.height.max(1));
    let (scale_to_mesh, origin_shift, reach) =
        match fit_height.filter(|h| h.is_finite() && *h > 1e-12) {
            Some(fh) => (fh / tall, middle, 1.0),
            None => (1.0, [0.0; 3], 1.0),
        };
    read.joints_controlled(ctrl.as_ref())
        .into_iter()
        .map(|(index, name, origin, ways)| crate::MeshHandle {
            index,
            name,
            world: times(
                space.apply(times(minus(origin, origin_shift), scale_to_mesh)),
                by,
            ),
            axes: ways.map(|way| times(space.apply_vec(way), by * reach)),
        })
        .collect()
}

fn placed_visual_camera(
    plan: &SequencePlan,
    vm: &VisualMeshPlan,
    at: Time,
    read: &super::gltf::Read,
    seen: &super::gltf::Seen,
    fov: Option<f64>,
) -> crate::CameraPlace {
    let (_, _, space, fit_height) = visual_mesh_state_and_space(plan, vm, at);
    let (middle, _, tall) = mesh::fit(read);
    let (scale_to_mesh, origin_shift) = match fit_height.filter(|h| h.is_finite() && *h > 1e-12) {
        Some(fh) => (fh / tall, middle),
        None => (1.0, [0.0; 3]),
    };
    let eye = space.apply(times(minus(seen.eye, origin_shift), scale_to_mesh));
    let (right, forward) = (
        unit(space.apply_vec(seen.right)),
        unit(space.apply_vec(seen.forward)),
    );
    let (tilt, pan, roll) = turns_of(right, forward);
    let (wide, tall_px) = (f64::from(plan.width.max(1)), f64::from(plan.height.max(1)));
    let back = tall_px / 2.0 / (DEFAULT_FOV.to_radians() / 2.0).tan();
    crate::CameraPlace {
        x: eye[0] / wide,
        y: eye[1] / tall_px,
        z: (eye[2] + back) / tall_px,
        pan,
        tilt,
        roll,
        fov,
    }
}

/// Where camera `which` of the file of Layer-P `VisualMesh` `id` is at `at`.
pub(in crate::draw) fn visual_mesh_camera(
    plan: &SequencePlan,
    id: &str,
    which: usize,
    at: Time,
) -> Option<crate::CameraPlace> {
    let vm = visual_mesh_by_id(plan, id)?;
    let path = vm
        .asset_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let read = mesh::loaded(path).ok()?;
    let world_at = resolve_world_time(plan, at);
    let pose = (!read.animations.is_empty()).then_some((0usize, world_at.seconds()));
    let seen = read.seen_from(which, pose)?;
    let fov = read.cameras.get(which)?.fov;
    Some(placed_visual_camera(plan, vm, at, &read, &seen, fov))
}

/// Where a camera at `view` in the space of the file of Layer-P `VisualMesh` `id` is at `at`.
pub(in crate::draw) fn visual_mesh_view(
    plan: &SequencePlan,
    id: &str,
    view: &crate::FileView,
    at: Time,
) -> Option<crate::CameraPlace> {
    let vm = visual_mesh_by_id(plan, id)?;
    let path = vm
        .asset_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let read = mesh::loaded(path).ok()?;
    let turned = |of: Vector| [of[0], -of[1], -of[2]];
    let seen = super::gltf::Seen {
        eye: turned(view.eye),
        right: turned(view.right),
        forward: turned(view.forward),
    };
    Some(placed_visual_camera(plan, vm, at, &read, &seen, None))
}

fn surface(clip: &Id, corners: &[Vector], triangles: &[[u32; 3]]) -> mesh::Standing {
    let corners = triangles
        .iter()
        .map(|triangle| triangle.map(|corner| corners[corner as usize]))
        .collect();
    mesh::Standing::over(clip.clone(), 1.0, corners)
}

/// Resolved world-space transform, visibility, opacity, and rig handles for a Layer-P visual domain.
#[derive(Clone, Debug)]
pub(super) struct DomainState {
    pub pose_metric: gauge_geom::lie::Se3,
    pub scale: [f64; 3],
    pub opacity: f32,
    pub enabled: bool,
    pub handles: Option<String>,
}

struct LocalDomain {
    pose: gauge_geom::lie::Se3,
    scale: [f64; 3],
    opacity: f32,
    enabled: bool,
    parent: Option<String>,
    handles: Option<String>,
}

/// Resolve world-space poses, scales, opacity, visibility, and rig handles for every Layer-P
/// `VisualMesh` and `VisualText` at `world_at`, combining:
/// 1. Static declarations,
/// 2. Live dynamic `SimEnv` rigid-body prop coupling (`prop_poses`),
/// 3. Flicks `ControlAnnotation` streams (`se3_pose`/`pose`, `scale`, `opacity`, `visible`/`enabled`, `handles`),
/// 4. Cycle-safe parent-child rigid $SE(3)$ composition (`parent_world * child_local`).
pub(super) fn resolve_domain_states(
    plan: &SequencePlan,
    prop_poses: Option<&HashMap<String, (gauge_geom::lie::Se3, gauge_geom::lie::Se3)>>,
    world_at: Time,
    span_flicks: i64,
    use_prev_prop: bool,
) -> HashMap<String, DomainState> {
    use gauge_model::world::{evaluate_annotation_at_flicks, EvaluatedAnnotation};

    let mut locals: HashMap<String, LocalDomain> =
        HashMap::with_capacity(plan.visual_meshes.len() + plan.visual_texts.len());
    for vm in &plan.visual_meshes {
        let p = vm.props.as_ref();
        let dyn_pose = prop_poses
            .and_then(|m| m.get(&vm.raw_id))
            .map(|(cur, prev)| if use_prev_prop { *prev } else { *cur });
        locals.insert(
            vm.raw_id.clone(),
            LocalDomain {
                pose: dyn_pose.unwrap_or(vm.pose_metric),
                scale: vm.scale,
                opacity: p.and_then(|x| x.opacity).unwrap_or(1.0).clamp(0.0, 1.0) as f32,
                enabled: p.and_then(|x| x.enabled).unwrap_or(true),
                parent: p.and_then(|x| x.parent.clone()),
                handles: p.and_then(|x| x.handles.clone()),
            },
        );
    }
    for vt in &plan.visual_texts {
        locals.insert(
            vt.raw_id.clone(),
            LocalDomain {
                pose: vt.pose_metric,
                scale: vt.scale,
                opacity: vt.opacity.clamp(0.0, 1.0) as f32,
                enabled: vt.enabled,
                parent: vt.parent.clone(),
                handles: None,
            },
        );
    }

    let flicks = world_at.flicks();
    for ann in &plan.world_annotations {
        let Some(entry) = locals.get_mut(&ann.domain) else {
            continue;
        };
        let Some(ev) = evaluate_annotation_at_flicks(ann, flicks, span_flicks) else {
            continue;
        };
        match ann.port.as_str() {
            "se3_pose" | "pose" => {
                if let EvaluatedAnnotation::Se3 { pose, .. } = ev {
                    entry.pose = pose;
                }
            }
            "scale" => match ev {
                EvaluatedAnnotation::Scalar(s) if s.is_finite() && s > 0.0 => {
                    entry.scale = [s, s, s];
                }
                EvaluatedAnnotation::Vec(v)
                    if v.len() >= 3 && v[..3].iter().all(|x| x.is_finite() && *x > 0.0) =>
                {
                    entry.scale = [v[0], v[1], v[2]];
                }
                _ => {}
            },
            "opacity" => {
                let a = ev.as_scalar();
                if a.is_finite() {
                    entry.opacity = a.clamp(0.0, 1.0) as f32;
                }
            }
            "visible" | "enabled" => match ev {
                EvaluatedAnnotation::Bool(b) => entry.enabled = b,
                other => {
                    let v = other.as_scalar();
                    if v.is_finite() {
                        entry.enabled = v > 0.5;
                    }
                }
            },
            "handles" => {
                if let EvaluatedAnnotation::Symbol(s) = ev {
                    entry.handles = Some(s);
                }
            }
            _ => {}
        }
    }

    let mut out = HashMap::with_capacity(locals.len());
    for (id, entry) in &locals {
        let mut world_pose = entry.pose;
        let mut cur_parent = entry.parent.as_deref();
        let mut seen = std::collections::HashSet::new();
        seen.insert(id.as_str());
        for _ in 0..16 {
            let Some(pid) = cur_parent else { break };
            if !seen.insert(pid) {
                break;
            }
            if let Some(p_entry) = locals.get(pid) {
                world_pose = p_entry.pose.compose(&world_pose);
                cur_parent = p_entry.parent.as_deref();
            } else if let Some((cur, prev)) = prop_poses.and_then(|m| m.get(pid)) {
                let p_pose = if use_prev_prop { *prev } else { *cur };
                world_pose = p_pose.compose(&world_pose);
                break;
            } else {
                break;
            }
        }
        out.insert(
            id.clone(),
            DomainState {
                pose_metric: world_pose,
                scale: entry.scale,
                opacity: entry.opacity,
                enabled: entry.enabled,
                handles: entry.handles.clone(),
            },
        );
    }
    out
}

/// Apply exact Flicks-indexed camera annotations (`se3_pose`/`pose`, `fov`) at `world_at` (and
/// `world_at - span_flicks` for `prev_pose`) followed by declarative projective Toric camera
/// framing (`SensorDecl.toric`), returning the adjusted [`MetricCam`].
pub(super) fn apply_toric_camera(
    plan: &SequencePlan,
    mut cam: physics::env_cache::MetricCam,
    (world_at, span_flicks): (Time, i64),
    size: (usize, usize),
    domain_states: &HashMap<String, DomainState>,
    prop_poses: Option<&HashMap<String, (gauge_geom::lie::Se3, gauge_geom::lie::Se3)>>,
    evaluated: &[world_scene::EvaluatedVisualMesh],
) -> physics::env_cache::MetricCam {
    use gauge_model::world::{evaluate_annotation_at_flicks, EvaluatedAnnotation};

    let sensor = plan
        .world_sensors
        .iter()
        .filter(|s| s.kind == gauge_model::world::SensorKind::Camera)
        .nth(cam.camera_index);
    if let Some(s) = sensor {
        let flicks = world_at.flicks();
        let prev_flicks = (flicks - span_flicks.max(1)).max(0);
        for ann in plan.world_annotations.iter().filter(|a| a.domain == s.id) {
            if let Some(ev) = evaluate_annotation_at_flicks(ann, flicks, span_flicks) {
                match ann.port.as_str() {
                    "se3_pose" | "pose" => {
                        if let EvaluatedAnnotation::Se3 { pose, .. } = ev {
                            cam.pose = gauge_world::env::gl_pose_to_opencv_cam(pose);
                        }
                    }
                    "fov" | "fov_y" | "fov_y_deg" => {
                        let v = ev.as_scalar();
                        if v.is_finite() && v > 1.0 && v < 175.0 {
                            cam.fov_y_deg = v;
                        }
                    }
                    _ => {}
                }
            }
            if matches!(ann.port.as_str(), "se3_pose" | "pose")
                && let Some(EvaluatedAnnotation::Se3 { pose, .. }) =
                    evaluate_annotation_at_flicks(ann, prev_flicks, span_flicks)
            {
                cam.prev_pose = gauge_world::env::gl_pose_to_opencv_cam(pose);
            }
        }
    }
    let Some(toric) = sensor.and_then(|s| s.toric.as_ref()) else {
        return cam;
    };
    let target_id = toric.look_at.trim();
    if target_id.is_empty() {
        return cam;
    }
    let mpfh = world_scene::safe_mpfh(plan.metres_per_frame_height);
    let (w, h) = size;
    if w == 0 || h == 0 {
        return cam;
    }
    let s = world_scene::px_per_metre(h, mpfh);
    let (target_pose, target_scale_y) = if let Some(st) = domain_states.get(target_id) {
        (st.pose_metric, st.scale[1].abs())
    } else if let Some((cur, _)) = prop_poses.and_then(|m| m.get(target_id)) {
        (*cur, 1.0)
    } else {
        return cam;
    };
    let target_world = times(world_scene::flip_yz(target_pose.trans), s);
    let mut seen_by = world_scene::metric_camera_to_scene(cam, mpfh, size);

    if let Some((sub_frac, desired_fill)) = toric.framing.as_deref().and_then(|f| match f {
        "ecu" => Some((0.22_f64, 0.72_f64)),
        "closeup" => Some((0.34_f64, 0.68_f64)),
        "mcu" => Some((0.50_f64, 0.76_f64)),
        "medium" => Some((0.65_f64, 0.80_f64)),
        "full" => Some((1.00_f64, 0.80_f64)),
        "wide" => Some((1.00_f64, 0.55_f64)),
        _ => None,
    }) {
        let vm_fit_h = plan
            .visual_meshes
            .iter()
            .find(|vm| vm.raw_id == target_id)
            .and_then(|vm| vm.props.as_ref().and_then(|p| p.fit_height))
            .map(|fh| fh * target_scale_y * s);
        let eval_h = evaluated
            .iter()
            .find(|ev| ev.raw_id == target_id && !ev.points.is_empty())
            .map(|ev| {
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for p in &ev.points {
                    lo = lo.min(p[1]);
                    hi = hi.max(p[1]);
                }
                (hi - lo).abs()
            });
        let vt_h = plan
            .visual_texts
            .iter()
            .find(|vt| vt.raw_id == target_id)
            .map(|vt| vt.size_m * target_scale_y * s);
        let world_h = vm_fit_h
            .or(eval_h)
            .or(vt_h)
            .unwrap_or(1.0 * target_scale_y * s)
            .max(1.0);

        let mut headroom = toric.headroom.unwrap_or(0.10).clamp(0.0, 0.45);
        let mut frame_x = toric.frame_x.unwrap_or(0.0).clamp(-0.45, 0.45);
        let mut bottom_safe = 0.04_f64;
        if let Some(avoid_raw) = toric.avoid.as_deref() {
            for tok in avoid_raw
                .split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
            {
                match tok.to_ascii_lowercase().as_str() {
                    "bottom" => bottom_safe = bottom_safe.max(0.24),
                    "top" => headroom = headroom.max(0.22),
                    "left" if frame_x.abs() < 1e-4 => frame_x = 0.16,
                    "right" if frame_x.abs() < 1e-4 => frame_x = -0.16,
                    ov_id => {
                        if let Some(ov) = plan
                            .output
                            .as_ref()
                            .and_then(|g| g.overlays.iter().find(|o| o.id == ov_id))
                        {
                            let [ox, oy, ow, oh] = ov.rect_norm;
                            let cy = (oy + 0.5 * oh).clamp(0.0, 1.0);
                            let cx = (ox + 0.5 * ow - 0.5).clamp(-0.5, 0.5);
                            let ov_top = oy.clamp(0.0, 1.0);
                            let ov_bot = (oy + oh).clamp(0.0, 1.0);
                            if cy >= 0.55 {
                                bottom_safe =
                                    bottom_safe.max((1.0 - ov_top + 0.03).clamp(0.04, 0.45));
                            } else if cy <= 0.45 {
                                headroom = headroom.max((ov_bot + 0.03).clamp(0.04, 0.45));
                            } else if frame_x.abs() < 1e-4 {
                                frame_x = if cx <= 0.0 { 0.20 } else { -0.20 };
                            }
                        }
                    }
                }
            }
        }
        let hf = h as f64;
        let wf = w as f64;
        let avail_h = (1.0 - headroom - bottom_safe).max(0.22);
        let f_fill = if sub_frac >= 0.99 || bottom_safe > 0.05 {
            desired_fill.min(avail_h)
        } else {
            desired_fill
        };
        let h_sub = sub_frac * world_h;
        let dist = (seen_by.focal * h_sub / (hf * f_fill)).max(hf * 0.08);
        let y_top = target_world[1] - 0.5 * world_h;
        let world_frame_h = h_sub / f_fill;
        let y_aim = y_top + (0.5 - headroom) * world_frame_h;
        let aim_center = [target_world[0], y_aim, target_world[2]];
        let dx = seen_by.eye[0] - target_world[0];
        let dz = seen_by.eye[2] - target_world[2];
        let horiz_len = (dx * dx + dz * dz).sqrt();
        let to_eye = if horiz_len > 1e-6 {
            [dx / horiz_len, 0.0, dz / horiz_len]
        } else {
            [0.0, 0.0, -1.0]
        };
        let base_forward = times(to_eye, -1.0);
        let right_raw = cross([0.0, 1.0, 0.0], base_forward);
        let right_len = dot(right_raw, right_raw).sqrt().max(1e-9);
        let cam_right = times(right_raw, 1.0 / right_len);
        let world_frame_w = world_frame_h * (wf / hf);
        let shifted_aim = minus(aim_center, times(cam_right, frame_x * world_frame_w));
        seen_by.eye = add(shifted_aim, times(to_eye, dist));
        seen_by = seen_by.aimed(shifted_aim, 0.0, 0.0, 0.0);
    } else {
        seen_by = seen_by.aimed(target_world, 0.0, 0.0, 0.0);
    }

    let inv_s = mpfh / (h as f64);
    let eye_m = times(world_scene::flip_yz(seen_by.eye), inv_s);
    let rot_cv = gauge_geom::lie::Quat::from_basis(
        world_scene::flip_yz(seen_by.right),
        world_scene::flip_yz(seen_by.down),
        world_scene::flip_yz(seen_by.forward),
    );
    let new_pose = gauge_geom::lie::Se3::new(rot_cv, eye_m);
    physics::env_cache::MetricCam {
        pose: new_pose,
        prev_pose: new_pose,
        ..cam
    }
}

/// Rasterize a Layer-P `VisualText` card into a tight linear premultiplied [`Image`] and its
/// physical Metric Y-Up `[width_m, height_m]` size for 3D Z-buffered rendering.
pub(super) fn rasterize_visual_text(
    vt: &VisualTextPlan,
    scale: [f64; 3],
    mpfh: f64,
    h: usize,
) -> Option<(Image, [f64; 2])> {
    let body = vt.text.trim();
    if body.is_empty() || vt.size_m <= 1e-6 {
        return None;
    }
    let px_size = ((vt.size_m * world_scene::px_per_metre(h, mpfh)).clamp(16.0, 256.0)) as f32;
    let to_u8 = |c: f64| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
    let color = Rgba::rgb(
        to_u8(vt.color_rgb[0]),
        to_u8(vt.color_rgb[1]),
        to_u8(vt.color_rgb[2]),
    );
    let label = text::Text {
        text: body,
        font: vt.font.as_deref().unwrap_or("sans-serif"),
        style: "",
        size: px_size,
        color,
        justify: text::Justify::Center,
        outline: None,
        axes: &[],
        features: &[],
        spans: &[],
    };
    let [left, top, right, bottom] = text::extent(&label, [0.0, 0.0], 0.5)?;
    let pad = (px_size * 0.12).ceil().max(2.0);
    let tw = ((right - left) + 2.0 * pad).ceil().max(4.0) as usize;
    let th = ((bottom - top) + 2.0 * pad).ceil().max(4.0) as usize;
    let mut img = Image::new(tw, th);
    let cx = pad - left;
    let cy = pad - top;
    text::draw(&mut img, &label, [cx, cy], 0.5);
    let ppm = f64::from(px_size) / vt.size_m;
    let size_m = [
        (tw as f64 / ppm) * scale[0].abs(),
        (th as f64 / ppm) * scale[1].abs(),
    ];
    Some((img, size_m))
}

/// Evaluate a static or keyframed `{0f:... 12f:...:ease}` handles string at `time_s`.
fn eval_handles_text(text: &str, time_s: f64, fps: f64) -> String {
    let trimmed = text.trim();
    if !(trimmed.starts_with('{') && trimmed.ends_with('}')) {
        return trimmed.to_owned();
    }
    let inner = trimmed[1..trimmed.len() - 1].trim();
    if inner.is_empty() {
        return String::new();
    }
    let parse_time = |tok: &str| -> Option<f64> {
        if let Some(f) = tok.strip_suffix('f') {
            f.parse::<f64>().ok().map(|v| v / fps.max(1e-6))
        } else if let Some(s) = tok.strip_suffix('s') {
            s.parse::<f64>().ok()
        } else {
            tok.parse::<f64>().ok()
        }
    };
    let mut keys: Vec<(f64, String, &str)> = Vec::new();
    for entry in inner.split_whitespace() {
        let Some((t_tok, rest)) = entry.split_once(':') else {
            continue;
        };
        let Some(t) = parse_time(t_tok) else {
            continue;
        };
        let (body, ease) = match rest.rsplit_once(':') {
            Some((lhs, rhs))
                if matches!(rhs, "linear" | "hold" | "ease" | "ease-in" | "ease-out")
                    || (rhs.split(',').count() == 4
                        && rhs.split(',').all(|n| n.parse::<f64>().is_ok())) =>
            {
                (lhs, rhs)
            }
            _ => (rest, "linear"),
        };
        keys.push((t, body.to_owned(), ease));
    }
    if keys.is_empty() {
        return String::new();
    }
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    if keys.len() == 1 || time_s <= keys[0].0 {
        return keys[0].1.clone();
    }
    if time_s >= keys[keys.len() - 1].0 {
        return keys[keys.len() - 1].1.clone();
    }
    let k = keys
        .partition_point(|(kt, _, _)| *kt <= time_s)
        .saturating_sub(1)
        .min(keys.len() - 2);
    let (t0, ref a, _) = keys[k];
    let (t1, ref b, ease) = keys[k + 1];
    if ease == "hold" || t1 <= t0 {
        return a.clone();
    }
    let u = ((time_s - t0) / (t1 - t0)).clamp(0.0, 1.0);
    let w = match ease {
        "linear" => u,
        "ease" => gauge_model::world::solve_cubic_bezier_easing(0.25, 0.1, 0.25, 1.0, u),
        "ease-in" => gauge_model::world::solve_cubic_bezier_easing(0.42, 0.0, 1.0, 1.0, u),
        "ease-out" => gauge_model::world::solve_cubic_bezier_easing(0.0, 0.0, 0.58, 1.0, u),
        cubic => {
            let nums: Vec<f64> = cubic.split(',').filter_map(|s| s.parse().ok()).collect();
            if nums.len() == 4 {
                gauge_model::world::solve_cubic_bezier_easing(nums[0], nums[1], nums[2], nums[3], u)
            } else {
                u
            }
        }
    };
    gauge_model::handles::blend_keys(a, b, w).unwrap_or_else(|| a.clone())
}

/// Parameters for building a metric glTF [`mesh::Mesh`] with optional animation, `handles`, and `fit_height`.
pub(super) struct GltfMeshBuild<'a> {
    pub time_s: Option<f64>,
    pub fps: f64,
    pub color: [f32; 3],
    pub unlit_override: Option<bool>,
    pub fit_height: Option<f64>,
    pub mpfh: f64,
    pub handles_text: Option<&'a str>,
}

/// Build a metric glTF [`mesh::Mesh`] with optional animation evaluation, `handles` rig overrides,
/// and `fit_height` centering/normalization.
pub(super) fn gltf_metric_mesh(
    read: &Arc<super::gltf::Read>,
    opts: &GltfMeshBuild<'_>,
) -> mesh::Mesh {
    let handles = opts
        .handles_text
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            let eval_s = eval_handles_text(s, opts.time_s.unwrap_or(0.0), opts.fps);
            let (_, _, tall) = mesh::fit(read);
            let inv = opts
                .fit_height
                .filter(|&h| h > 1e-12)
                .map_or(opts.mpfh, |h| (tall / h) * opts.mpfh);
            mesh::parse_handles(&eval_s, inv)
        })
        .unwrap_or_default();
    let animation = opts
        .time_s
        .filter(|_| !read.animations.is_empty())
        .map(|t| (0usize, t));
    let ctrl = (animation.is_some() || !handles.is_empty()).then(|| super::gltf::PoseControl {
        animation,
        past_end: PastEnd::Again,
        parts: Vec::new(),
        morphs: Vec::new(),
        handles,
    });
    if let Some(h) = opts.fit_height.filter(|h| h.is_finite() && *h > 1e-9) {
        return mesh::Mesh::fitted(read, h, opts.color, ctrl.as_ref(), opts.unlit_override);
    }
    let (points, normals) = ctrl.map_or_else(
        || (read.points.clone(), read.normals.clone()),
        |c| read.posed_controlled(&c),
    );
    mesh::Mesh::from_gltf_parts(read, points, normals, opts.color, opts.unlit_override)
}

/// Load and cache a panorama [`Irradiance`] map from an image path on disk for `EnvironmentIbl`.
fn load_ibl_irradiance(path: &str) -> Option<Arc<Irradiance>> {
    type Kept = (u64, Option<std::time::SystemTime>, Arc<Irradiance>);
    static IBLS: std::sync::Mutex<Vec<(String, Kept)>> = std::sync::Mutex::new(Vec::new());
    let meta = std::fs::metadata(path).ok()?;
    let now = (meta.len(), meta.modified().ok());
    if let Ok(guard) = IBLS.lock()
        && let Some((_, (len, mtime, irr))) = guard.iter().find(|(p, _)| p == path)
        && (*len, *mtime) == now
    {
        return Some(Arc::clone(irr));
    }
    let bytes = std::fs::read(path).ok()?;
    let (w, h, rgba) = gauge_decode::decode_image_rgba(&bytes).ok()?;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return None;
    }
    let table = gauge_draw::color::decode_table();
    let mut img = Image::new(w, h);
    for i in 0..(w * h) {
        let a = f32::from(rgba[4 * i + 3]) * (1.0 / 255.0);
        img.px[4 * i] = table[rgba[4 * i] as usize] * a;
        img.px[4 * i + 1] = table[rgba[4 * i + 1] as usize] * a;
        img.px[4 * i + 2] = table[rgba[4 * i + 2] as usize] * a;
        img.px[4 * i + 3] = a;
    }
    let irr = Arc::new(Irradiance::of(&img));
    if let Ok(mut guard) = IBLS.lock() {
        guard.retain(|(p, _)| p != path);
        guard.push((path.to_owned(), (now.0, now.1, Arc::clone(&irr))));
    }
    Some(irr)
}

/// Convert Metric Y-Up "toward-light" direction `to_light_m` into `Light::Directional`'s photon
/// travel direction in compositor pixel axes (`way_px = -C * unit(to_light_m)`).
pub(super) fn directional_way_from_metric_to_light(to_light_m: Vector) -> Vector {
    let dir = unit(to_light_m);
    if dot(dir, dir) < 1e-12 {
        [0.0, 0.0, 1.0]
    } else {
        times(world_scene::flip_yz(dir), -1.0)
    }
}

/// Lower Layer-P [`gauge_model::world::LightDecl`]s (with optional `ControlAnnotation` overrides
/// at `world_at`) into `three_d::Light`s and indirect bounce settings in compositor pixel space.
pub(super) fn lower_world_lights(
    world_lights: &[gauge_model::world::LightDecl],
    annotations: &[gauge_model::world::ControlAnnotation],
    (world_at, span_flicks): (Time, i64),
    sample: Option<&physics::env_cache::SimEnvFrameSample>,
    mpfh: f64,
    h: usize,
) -> (Vec<Light>, Indirect) {
    use gauge_model::world::{evaluate_annotation_at_flicks, EvaluatedAnnotation, LightKind};

    let s = world_scene::px_per_metre(h, mpfh);
    let flicks = world_at.flicks();
    let mut lights = Vec::with_capacity(world_lights.len().max(2));
    let mut indirect = Indirect::default();
    for decl in world_lights {
        let mut intensity = if decl.intensity.is_finite() {
            decl.intensity.max(0.0)
        } else {
            1.0
        };
        let mut rgb = decl.color_rgb;
        let mut pose = decl.pose;
        let mut shadow = decl.effective_shadow();
        let mut radius_m = decl.radius_m;
        let mut spot_cone_deg = decl.spot_cone_deg;
        for ann in annotations.iter().filter(|a| a.domain == decl.id) {
            let Some(ev) = evaluate_annotation_at_flicks(ann, flicks, span_flicks) else {
                continue;
            };
            match ann.port.as_str() {
                "intensity" => {
                    let v = ev.as_scalar();
                    if v.is_finite() {
                        intensity = v.max(0.0);
                    }
                }
                "color" => match ev {
                    EvaluatedAnnotation::Color(c) => rgb = [c[0], c[1], c[2]],
                    EvaluatedAnnotation::Vec(v) if v.len() >= 3 => rgb = [v[0], v[1], v[2]],
                    _ => {}
                },
                "se3_pose" | "pose" => {
                    if let EvaluatedAnnotation::Se3 { pose: p, .. } = ev {
                        pose = p;
                    }
                }
                "shadow" => match ev {
                    EvaluatedAnnotation::Bool(b) => shadow = if b { 1.0 } else { 0.0 },
                    other => {
                        let v = other.as_scalar();
                        if v.is_finite() {
                            shadow = v.clamp(0.0, 1.0) as f32;
                        }
                    }
                },
                "radius" | "size" => {
                    let v = ev.as_scalar();
                    if v.is_finite() && v >= 0.0 {
                        radius_m = Some(v);
                    }
                }
                "cone" => {
                    let v = ev.as_scalar();
                    if v.is_finite() && v > 0.0 {
                        spot_cone_deg = Some(v);
                    }
                }
                _ => {}
            }
        }
        if decl.kind == LightKind::Bounce {
            indirect.amount = (intensity as f32).clamp(0.0, 1.0);
            indirect.finest = radius_m.unwrap_or(0.0);
            continue;
        }
        let color = [
            (rgb[0].max(0.0) * intensity) as f32,
            (rgb[1].max(0.0) * intensity) as f32,
            (rgb[2].max(0.0) * intensity) as f32,
        ];
        match decl.kind {
            LightKind::Directional => {
                let pos = pose.trans;
                let fwd = pose.rot.rotate_vec([0.0, 0.0, 1.0]);
                let to_light = if dot(pos, pos) > 1e-12 {
                    pos
                } else if dot(fwd, fwd) > 1e-12 {
                    fwd
                } else {
                    [0.45, 0.82, 0.35]
                };
                let spread = radius_m.unwrap_or(0.0).clamp(0.0, 1.0);
                lights.push(Light::Directional(
                    directional_way_from_metric_to_light(to_light),
                    color,
                    shadow,
                    spread,
                ));
            }
            LightKind::Point => {
                let place = times(world_scene::flip_yz(pose.trans), s);
                let radius = radius_m.unwrap_or(0.0).max(0.0) * s;
                lights.push(Light::Point(place, color, shadow, radius));
            }
            LightKind::Area => {
                let place = times(world_scene::flip_yz(pose.trans), s);
                let radius = radius_m.unwrap_or(0.25).max(0.0) * s;
                lights.push(Light::Point(place, color, shadow, radius));
            }
            LightKind::Spot => {
                let place = times(world_scene::flip_yz(pose.trans), s);
                let aim_m = unit(pose.rot.rotate_vec([0.0, 0.0, 1.0]));
                let aim = world_scene::flip_yz(if dot(aim_m, aim_m) > 1e-12 {
                    aim_m
                } else {
                    [0.0, 0.0, 1.0]
                });
                let radius = radius_m.unwrap_or(0.0).max(0.0) * s;
                let half_outer =
                    (spot_cone_deg.unwrap_or(45.0).clamp(1.0, 179.0) * 0.5).to_radians();
                let cos_outer = half_outer.cos() as f32;
                let cos_inner = (half_outer * 0.8).cos() as f32;
                lights.push(Light::Spot {
                    place,
                    aim,
                    color,
                    shadow,
                    radius,
                    cos_inner,
                    cos_outer,
                });
            }
            LightKind::EnvironmentIbl => {
                if let Some(path) = decl
                    .environment_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    && let Some(irr) = load_ibl_irradiance(path)
                {
                    lights.push(Light::Environment(color, path.to_owned(), Some(irr)));
                } else {
                    lights.push(Light::Ambient(color));
                }
            }
            LightKind::Ambient => lights.push(Light::Ambient(color)),
            LightKind::Sh => {
                if let Some(sh) = decl.sh_coeffs {
                    let mut coeffs = [[0.0f32; 9]; 3];
                    for c in 0..3 {
                        for k in 0..9 {
                            coeffs[c][k] = sh[c * 9 + k] as f32;
                        }
                    }
                    lights.push(Light::Sh {
                        tint: color,
                        coeffs,
                    });
                } else {
                    lights.push(Light::Ambient(color));
                }
            }
            LightKind::Bounce => {}
        }
    }
    if lights.is_empty()
        && let Some(sample) = sample
    {
        lights.push(Light::Directional(
            directional_way_from_metric_to_light(sample.light_dir),
            sample.light_color,
            0.0,
            0.0,
        ));
        lights.push(Light::Ambient(sample.ambient));
    }
    (lights, indirect)
}

/// Resolve the active Layer-P world timestamp at observer time `at` using Layer-E `OutputGraph`
/// cuts (or sequence-level `TimeWarp`, or identity).
pub(in crate::draw) fn resolve_world_time(plan: &SequencePlan, at: Time) -> Time {
    world_scene::resolve_world_time_and_cut(plan, at).1
}

/// Populate `world` (`clips`, `unread`, `flat`) from Layer-P `VisualMesh`, `VisualText`,
/// `MediaSourceDecl` (`VideoScreen`/`BackdropPlate`), and Layer-E `OutputOverlay`s at `at`.
pub(in crate::draw) fn world_in_depth(plan: &SequencePlan, at: Time, world: &mut World) {
    let world_at = resolve_world_time(plan, at);
    let span_flicks = plan.rate.frame_duration().flicks().max(1);
    let prop_poses = plan.env_cache.as_ref().and_then(|arc| {
        let mut cache = arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.sample_frame(world_at).map(|s| s.prop_poses)
    });
    let states = resolve_domain_states(plan, prop_poses.as_ref(), world_at, span_flicks, false);
    let mpfh = plan.metres_per_frame_height.max(1e-6);
    let h = plan.height.max(1) as usize;
    let by = 1.0 / (h as f64);

    for vm in &plan.visual_meshes {
        let Some(state) = states.get(&vm.raw_id) else {
            continue;
        };
        if !state.enabled || state.opacity <= 0.0 {
            continue;
        }
        let Some(ev) =
            world_scene::eval_visual_mesh(vm, Some(state), Some(world_at.seconds()), mpfh, h)
        else {
            continue;
        };
        if ev.points.is_empty() || ev.mesh.tris().is_empty() {
            continue;
        }
        let corners: Vec<Vector> = ev.points.iter().map(|p| times(*p, by)).collect();
        let triangles = ev.mesh.tris().to_vec();
        let closed = ev.mesh.closed();
        let convex = ev.mesh.is_convex_primitive();
        world.clips.push(InDepth {
            surface: surface(&ev.id, &corners, &triangles),
            clip: ev.raw_id,
            form: Form::Mesh,
            corners,
            filled: false,
            closed,
            convex,
            fall: Some(1.0),
            sides: Vec::new(),
            triangles,
        });
    }

    for vt in &plan.visual_texts {
        if let Some(state) = states.get(&vt.raw_id)
            && state.enabled
            && state.opacity > 0.0
        {
            world.unread.push(vt.raw_id.clone());
        }
    }

    for wm in &plan.world_media {
        if wm.source_time_at(world_at).is_none() {
            continue;
        }
        match wm.kind {
            gauge_model::world::MediaSourceKind::BackdropPlate => {
                world.flat.push(wm.id.to_string());
            }
            gauge_model::world::MediaSourceKind::VideoScreen => {
                let hw = 0.5 * wm.size_m[0].max(1e-4);
                let hh = 0.5 * wm.size_m[1].max(1e-4);
                let local = [
                    [-hw, hh, 0.0],
                    [hw, hh, 0.0],
                    [hw, -hh, 0.0],
                    [-hw, -hh, 0.0],
                ];
                let corners: Vec<Vector> = local
                    .iter()
                    .map(|p| {
                        let r = wm.pose_metric.rot.rotate_vec(*p);
                        let w = [
                            r[0] + wm.pose_metric.trans[0],
                            r[1] + wm.pose_metric.trans[1],
                            r[2] + wm.pose_metric.trans[2],
                        ];
                        [w[0] / mpfh, -w[1] / mpfh, -w[2] / mpfh]
                    })
                    .collect();
                let sides = vec![[0, 1], [1, 2], [2, 3], [3, 0]];
                let triangles = vec![[0, 1, 2], [0, 2, 3]];
                world.clips.push(InDepth {
                    surface: surface(&wm.id, &corners, &triangles),
                    clip: wm.id.to_string(),
                    form: Form::Flat,
                    corners,
                    filled: true,
                    closed: false,
                    convex: true,
                    fall: Some(1.0),
                    sides,
                    triangles,
                });
            }
            gauge_model::world::MediaSourceKind::AudioBed
            | gauge_model::world::MediaSourceKind::AcousticTransducer => {}
        }
    }

    if let Some(graph) = plan.output.as_ref() {
        for ov in &graph.overlays {
            if ov.enabled && ov.opacity > 0.0 && ov.is_active_at(at.flicks()) {
                world.flat.push(ov.id.clone());
            }
        }
    }
}

/// Active Layer-P visual domain IDs and Layer-E `OutputOverlay` IDs visible at observer time `at`.
pub(in crate::draw) fn world_showing(plan: &SequencePlan, at: Time, out: &mut Vec<String>) {
    let world_at = resolve_world_time(plan, at);
    let span_flicks = plan.rate.frame_duration().flicks().max(1);
    let states = resolve_domain_states(plan, None, world_at, span_flicks, false);
    for vm in &plan.visual_meshes {
        if states
            .get(&vm.raw_id)
            .is_some_and(|s| s.enabled && s.opacity > 0.0)
        {
            out.push(vm.raw_id.clone());
        }
    }
    for vt in &plan.visual_texts {
        if states
            .get(&vt.raw_id)
            .is_some_and(|s| s.enabled && s.opacity > 0.0)
        {
            out.push(vt.raw_id.clone());
        }
    }
    for wm in &plan.world_media {
        if matches!(
            wm.kind,
            gauge_model::world::MediaSourceKind::BackdropPlate
                | gauge_model::world::MediaSourceKind::VideoScreen
        ) && wm.source_time_at(world_at).is_some()
        {
            out.push(wm.id.to_string());
        }
    }
    if let Some(graph) = plan.output.as_ref() {
        for ov in &graph.overlays {
            if ov.enabled && ov.opacity > 0.0 && ov.is_active_at(at.flicks()) {
                out.push(ov.id.clone());
            }
        }
    }
}
