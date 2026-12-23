//! Deterministic 3D rigid-body and DEC variational cloth/soft-surface simulation built directly
//! from a sequence's `physics=dynamic|static|cloth` clips and evaluated through `kerf-sim`'s
//! unified [`kerf_sim::MultiphysicsTimeline`] and Merkle cache.

use super::*;
use kerf_geom::lie::{Quat, Se3, Twist};
use kerf_model::Physics;
use kerf_sim::{
    Constraint, CoupledSurfaceChannel, IpcConfig, MultiphysicsTimeline, RigidBody,
    SurfaceContactMode, SurfaceElasticModel, SurfaceFrameTransform, SurfaceMeshSpec,
    SurfaceObstacle, SurfaceState, SurfaceStepDrive, SurfaceTimeline, WorldSpec,
    DEFAULT_STEP_FLICKS,
};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

/// How far outside a rigid body's shape a cloth vertex is kept, in frame heights. The cloth
/// meets a body at its vertices, and at its faces only the centre of a ball and the corners
/// of a box; the gap keeps the faces off the rest of the shape.
const CLOTH_CONTACT_MARGIN: f64 = 0.005;

/// The name of the rule a cloth meets rigid bodies by, in the key of every frame of a sequence
/// that has both: frames kept from an earlier rule are not taken for these. A new name whenever
/// `kerf_sim`'s contact of a surface with its obstacles gives other positions.
const CLOTH_CONTACT_RULE: &str = "swept+faces";

/// Maximum welded vertex count simulated per `physics=cloth` clip (guards against accidentally
/// tagging giant external `.glb` meshes as cloth).
const MAX_CLOTH_VERTICES: usize = 16_384;

/// Ticks a cloth with moving parameters reads them for, about nine minutes. Later ticks hold the
/// last values read.
const MAX_CLOTH_DRIVE_TICKS: i64 = 1 << 16;

/// The cloth parameters a tick reads at its own time.
const CLOTH_FORCE_NAMES: [&str; 6] = [
    "world_gravity",
    "wind_x",
    "wind_z",
    "stretch",
    "bending",
    "linear_drag",
];

/// The parameters that place a clip in depth, which carry a cloth's pinned vertices.
const CLOTH_POSE_NAMES: [&str; 3] = ["z", "rotate_x", "rotate_y"];

/// Rest-pose boundary pinning mode declared on a `physics=cloth` clip via `cloth_pin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClothPinMode {
    Top,
    Corners,
    Left,
    Right,
    None,
}

fn cloth_pin_mode(clip: &Clip) -> ClothPinMode {
    match param(clip, "cloth_pin") {
        Param::Static(Value::Enum(kind)) if kind == "corners" => ClothPinMode::Corners,
        Param::Static(Value::Enum(kind)) if kind == "left" => ClothPinMode::Left,
        Param::Static(Value::Enum(kind)) if kind == "right" => ClothPinMode::Right,
        Param::Static(Value::Enum(kind)) if kind == "none" => ClothPinMode::None,
        _ => ClothPinMode::Top,
    }
}

/// Simulated deformed mesh vertices and smooth area-weighted vertex normals in unscaled
/// mesh-local frame-height coordinates for one `physics=cloth` clip at a given sequence moment.
#[derive(Clone, Debug)]
pub(in crate::draw) struct DeformedSurface {
    pub points: Vec<Vector>,
    pub normals: Vec<Vector>,
}

/// Combined deterministic physics snapshot for a sequence at one moment.
#[derive(Default)]
pub(in crate::draw) struct PhysicsSample {
    pub rigid: HashMap<Id, (Se3, Twist)>,
    pub surfaces: HashMap<Id, Arc<DeformedSurface>>,
}

/// Declarative simulation world extracted from a sequence's 3D rigid-body physics clips.
///
/// Shared between the compositor and the MCP director harness so inverse trajectory solving and
/// live rendering always execute the exact same [`WorldSpec`].
#[derive(Clone, Debug)]
pub struct SequenceWorldSpec {
    pub spec: WorldSpec,
    /// Maps each participating clip id to its index in `spec.bodies`.
    pub body_by_clip: HashMap<Id, usize>,
    /// Clip ids whose poses are driven by the simulation (`physics=dynamic`).
    pub dynamic_clips: Vec<(Id, usize)>,
    /// Sequence width / height aspect ratio (`x` in frame widths = `x * aspect` in frame heights).
    pub aspect: f64,
    /// Sequence canvas size in pixels.
    pub size: (u32, u32),
    /// Sequence frame rate.
    pub rate: Rate,
    /// Content digest covering every rigid physics body & constraint in this sequence.
    pub digest: u64,
}

impl SequenceWorldSpec {
    /// Look up a participating clip's index in `spec.bodies` by clip id.
    pub fn body_index(&self, clip_id: &str) -> Option<usize> {
        self.body_by_clip
            .iter()
            .find(|(id, _)| id.as_str() == clip_id)
            .map(|(_, &idx)| idx)
    }

    /// The one simulation of this world that its readers share: its sound, the room it sounds in,
    /// and the director that plans a camera after one of its bodies.
    pub fn timeline(&self) -> Arc<std::sync::Mutex<MultiphysicsTimeline>> {
        MultiphysicsTimeline::shared_or_insert(self.digest, || {
            MultiphysicsTimeline::new(self.digest).with_rigid(self.spec.clone(), 12, 64)
        })
    }
}

/// A cloth whose clip moves: the cloth is simulated in the space the clip had when it spawned,
/// and the clip carries the pinned vertices through that space.
struct MovingClothFrame {
    clip: Clip,
    size: (u32, u32),
    fit: bool,
    canvas: (f64, f64),
    /// The clip's placement when the cloth spawned.
    spawn_pose: Se3,
    spawn_flicks: i64,
}

impl MovingClothFrame {
    /// Where the clip's own space is at the clip's time `local`, seen from the space it had
    /// when the cloth spawned: `(rotation rows, translation)`.
    fn frame_at(&self, local: Time) -> ([[f64; 3]; 3], [f64; 3]) {
        let (pose, _) = pose_and_extents_at(&self.clip, self.size, self.fit, self.canvas, local);
        let from = self.spawn_pose.rot.to_basis();
        let to = pose.rot.to_basis();
        let moved = minus(pose.trans, self.spawn_pose.trans);
        (
            [0, 1, 2].map(|row| [0, 1, 2].map(|col| dot(from[row], to[col]))),
            [0, 1, 2].map(|row| dot(from[row], moved)),
        )
    }
}

/// Clip-space coordinate mapping for one `physics=cloth` clip whose simulation state lives in
/// the shared [`MultiphysicsTimeline`].
struct SurfaceClipBinding {
    orig_to_welded: Vec<usize>,
    welded_tris: Vec<[u32; 3]>,
    welded_rest_normals: Vec<Vector>,
    inv_scale: [f64; 3],
    normal_sign: f64,
    /// Set when the clip's placement moves and carries the pinned vertices.
    moving: Option<MovingClothFrame>,
    /// The clip's placement when the cloth spawned: the space the cloth is simulated in.
    spawn_pose: Se3,
}

/// What takes the sequence's space to the space a cloth is simulated in: `(rotation rows,
/// translation)`.
type ToCloth = SurfaceFrameTransform;

/// The rigid bodies as a cloth meets them at `flicks`, in the cloth's own space: the shapes the
/// rigid solver collides, each where its body is. One entry a body, whatever the time.
fn cloth_obstacles(bodies: &[RigidBody], flicks: i64, to_cloth: &ToCloth) -> Vec<SurfaceObstacle> {
    let (rows, shift) = to_cloth;
    bodies
        .iter()
        .map(|body| {
            // A half-space and a mesh of the sequence's own points are given in its space;
            // the other shapes are about their body's placement.
            let (rot, trans) = if matches!(body.collider, kerf_sim::Collider::Plane { .. }) {
                (*rows, *shift)
            } else {
                let basis = body.pose.rot.to_basis();
                (
                    [0, 1, 2].map(|row| [0, 1, 2].map(|col| dot(rows[row], basis[col]))),
                    [0, 1, 2].map(|row| dot(rows[row], body.pose.trans) + shift[row]),
                )
            };
            SurfaceObstacle {
                collider: body.collider.clone(),
                rot,
                trans,
                friction: body.friction.max(0.0),
                margin: CLOTH_CONTACT_MARGIN,
                active: body.is_active_at(flicks),
            }
        })
        .collect()
}

/// What a `physics=cloth` clip's simulation says of it at one moment, in the sequence's space:
/// frame heights, `x` right, `y` down, `z` away from the camera, about the frame's middle.
#[derive(Clone, Debug, PartialEq)]
pub struct ClothReading {
    /// Simulated (welded) vertices, and how many of them are pinned.
    pub vertices: usize,
    pub pinned: usize,
    /// The box that holds every vertex.
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// The mean of the vertices.
    pub center: [f64; 3],
    /// The furthest any vertex is below (`+y`) where it was at rest.
    pub drop: f64,
    /// Root mean square and greatest speed of the free vertices, in frame heights a second.
    pub speed: f64,
    pub fastest: f64,
    /// The greatest relative change of any edge's length from its rest length.
    pub stretch: f64,
    /// Rigid bodies in the sequence the cloth cannot enter at this moment.
    pub obstacles: usize,
    /// Free vertices resting on a sphere, box or plane body (within twice the contact gap),
    /// and those of a face that rests on a sphere or on a corner of a box.
    pub touching: usize,
}

impl SurfaceClipBinding {
    fn reading_from_state(
        &self,
        state: &SurfaceState,
        spec: &SurfaceMeshSpec,
        obstacles: &[SurfaceObstacle],
    ) -> ClothReading {
        let rest = spec.rest_positions();
        let mass = spec.operator().mass();
        let free = |i: usize| !spec.pinned[i] && mass[i] > 0.0;
        let count = state.positions.len();
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut sum = [0.0; 3];
        let (mut drop, mut squares, mut fastest) = (0.0f64, 0.0f64, 0.0f64);
        let mut moving = 0usize;
        let mut rests = vec![false; count];
        for (i, p) in state.positions.iter().enumerate() {
            let placed = self.spawn_pose.apply_point(*p);
            for axis in 0..3 {
                min[axis] = min[axis].min(placed[axis]);
                max[axis] = max[axis].max(placed[axis]);
            }
            sum = add(sum, placed);
            drop = drop.max(placed[1] - self.spawn_pose.apply_point(rest[i])[1]);
            if free(i) {
                let speed = dot(state.velocities[i], state.velocities[i]);
                squares += speed;
                fastest = fastest.max(speed.sqrt());
                moving += 1;
                let near = |obstacle: &SurfaceObstacle| {
                    obstacle
                        .clearance(*p)
                        .is_some_and(|gap| gap <= 2.0 * obstacle.margin)
                };
                rests[i] = obstacles.iter().any(near);
            }
        }
        let mut stretch = 0.0f64;
        for &[a, b, c] in spec.triangles() {
            // A face that lies on a sphere or a corner holds its own vertices off it.
            let ids = [a, b, c].map(|v| v as usize);
            let face = ids.map(|v| state.positions[v]);
            let near = |obstacle: &SurfaceObstacle| {
                obstacle
                    .face_clearance(face)
                    .is_some_and(|gap| gap <= 2.0 * obstacle.margin)
            };
            if obstacles.iter().any(near) {
                for v in ids {
                    rests[v] |= free(v);
                }
            }
            for (i, j) in [(a, b), (b, c), (c, a)] {
                let (i, j) = (i as usize, j as usize);
                let was = dot(minus(rest[i], rest[j]), minus(rest[i], rest[j])).sqrt();
                let edge = minus(state.positions[i], state.positions[j]);
                if was > 1e-12 {
                    stretch = stretch.max((dot(edge, edge).sqrt() / was - 1.0).abs());
                }
            }
        }
        ClothReading {
            vertices: count,
            pinned: spec.pinned.iter().filter(|pinned| **pinned).count(),
            min,
            max,
            center: times(sum, 1.0 / count.max(1) as f64),
            drop,
            speed: (squares / moving.max(1) as f64).sqrt(),
            fastest,
            stretch,
            obstacles: obstacles.len(),
            touching: rests.iter().filter(|rests| **rests).count(),
        }
    }

    fn deform_from_state(
        &self,
        mut state: SurfaceState,
        spec: &SurfaceMeshSpec,
        at: Time,
    ) -> Arc<DeformedSurface> {
        if let Some(moving) = self
            .moving
            .as_ref()
            .filter(|m| at.flicks() > m.spawn_flicks)
        {
            // Bring the cloth back into the clip's own space as it is now, where the picture
            // places it. A pinned vertex is at rest there, whatever the tick it is between.
            let (rot, trans) = moving.frame_at(moving.clip.time_at(at));
            let rest = spec.rest_positions();
            for (i, p) in state.positions.iter_mut().enumerate() {
                if spec.pinned[i] {
                    *p = rest[i];
                } else {
                    let d = minus(*p, trans);
                    *p = [0, 1, 2]
                        .map(|col| rot[0][col] * d[0] + rot[1][col] * d[1] + rot[2][col] * d[2]);
                }
            }
        }
        let nw = state.positions.len();
        let [isx, isy, isz] = self.inv_scale;
        let mut local_welded = Vec::with_capacity(nw);
        for p in &state.positions {
            local_welded.push([p[0] * isx, p[1] * isy, p[2] * isz]);
        }
        let mut acc = vec![[0.0f64; 3]; nw];
        for &[a, b, c] in &self.welded_tris {
            let (ia, ib, ic) = (a as usize, b as usize, c as usize);
            let e1 = minus(local_welded[ib], local_welded[ia]);
            let e2 = minus(local_welded[ic], local_welded[ia]);
            let fn_area = times(cross(e1, e2), self.normal_sign);
            if fn_area.iter().all(|v| v.is_finite()) {
                acc[ia] = add(acc[ia], fn_area);
                acc[ib] = add(acc[ib], fn_area);
                acc[ic] = add(acc[ic], fn_area);
            }
        }
        let mut welded_normals = Vec::with_capacity(nw);
        for i in 0..nw {
            let n2 = dot(acc[i], acc[i]);
            if n2.is_finite() && n2 > 1e-24 {
                welded_normals.push(times(acc[i], 1.0 / n2.sqrt()));
            } else {
                welded_normals.push(self.welded_rest_normals[i]);
            }
        }
        let orig_n = self.orig_to_welded.len();
        let mut points = Vec::with_capacity(orig_n);
        let mut normals = Vec::with_capacity(orig_n);
        for &w in &self.orig_to_welded {
            points.push(local_welded[w]);
            normals.push(welded_normals[w]);
        }
        Arc::new(DeformedSurface { points, normals })
    }
}

/// Unified per-sequence physics binding backed by `kerf-sim`'s shared Merkle-cached
/// [`MultiphysicsTimeline`].
///
/// Timeline scrubbing, real-time preview, Posterior (`.kpb2`) `Pass::Cue`, Modal Foley, and 4D
/// acoustics (`SequenceAcousticScene`) all read this single deterministic timeline.
pub(in crate::draw) struct PhysicsWorld {
    timeline: Arc<std::sync::Mutex<MultiphysicsTimeline>>,
    dynamic_clips: Vec<(Id, usize)>,
    surfaces: HashMap<Id, SurfaceClipBinding>,
}

impl PhysicsWorld {
    /// Clone the underlying shared [`MultiphysicsTimeline`] handle so 4D acoustics and Foley
    /// share the exact same cached simulation state as the compositor.
    pub(in crate::draw) fn shared_timeline(&self) -> Arc<std::sync::Mutex<MultiphysicsTimeline>> {
        Arc::clone(&self.timeline)
    }

    /// Deterministically sample rigid-body poses, $T(SE(3))$ observer-pulled-back twists, and
    /// deformed cloth surfaces at observer time `obs_at` through an optional non-monotone
    /// [`kerf_model::TimeWarp`].
    pub(in crate::draw) fn sample_warped(
        &mut self,
        obs_at: Time,
        warp: Option<&kerf_model::TimeWarp>,
    ) -> PhysicsSample {
        let world_at = warp.map_or(obs_at, |w| w.eval(obs_at).max(Time::ZERO));
        let mut tl = self
            .timeline
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut rigid = HashMap::new();
        if !self.dynamic_clips.is_empty()
            && let Some(state) = tl.rigid_state_warped(obs_at, warp)
        {
            rigid.reserve(self.dynamic_clips.len());
            for (id, idx) in &self.dynamic_clips {
                if let Some(body) = state.bodies.get(*idx) {
                    rigid.insert(id.clone(), (body.pose, body.twist));
                }
            }
        }
        let mut surfaces = HashMap::with_capacity(self.surfaces.len());
        for (id, binding) in &self.surfaces {
            if let Some(state) = tl.sample_surface(id.as_str(), world_at)
                && let Some(spec) = tl.surface_spec(id.as_str())
            {
                surfaces.insert(id.clone(), binding.deform_from_state(state, spec, world_at));
            }
        }
        PhysicsSample { rigid, surfaces }
    }

    /// What the simulation says of the `physics=cloth` clip `clip` at sequence time `at`, or
    /// `None` when no cloth of that id is simulated.
    pub(in crate::draw) fn cloth_reading(&mut self, clip: &str, at: Time) -> Option<ClothReading> {
        let binding = self
            .surfaces
            .iter()
            .find_map(|(id, b)| (id.as_str() == clip).then_some(b))?;
        let mut tl = self
            .timeline
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (state, obstacles) = tl.sample_surface_with_obstacles(clip, at)?;
        let spec = tl.surface_spec(clip)?;
        Some(binding.reading_from_state(&state, spec, &obstacles))
    }
}

/// Initial world-space placement of a clip at its start time (`Time::ZERO` in clip-local time,
/// which maps to `clip.start` on the sequence) in frame heights (`x` right, `y` down, `z` away
/// from camera, centered at the frame middle).
fn initial_pose_and_extents(
    clip: &Clip,
    size: (u32, u32),
    fit: bool,
    canvas: (f64, f64),
) -> (Se3, [f64; 2]) {
    pose_and_extents_at(clip, size, fit, canvas, Time::ZERO)
}

/// [`initial_pose_and_extents`] at the clip's own time `local`.
fn pose_and_extents_at(
    clip: &Clip,
    size: (u32, u32),
    fit: bool,
    canvas: (f64, f64),
    local: Time,
) -> (Se3, [f64; 2]) {
    let height = canvas.1.max(1.0);
    let center = (canvas.0 / 2.0, canvas.1 / 2.0);
    let numbers = geometry_numbers(clip, None, local);
    let (to_output, _) = numbers.placed(pixels(size), fit, false, canvas);
    let read = |name: &str| number(&param(clip, name).value_at(local));
    let depth_nums = [read("z") * height, read("rotate_x"), read("rotate_y")];
    let (place, middle) = lifted(&to_output, pixels(size), center, depth_nums, None);
    let across_len = dot(place.x, place.x).sqrt().max(1e-9);
    let down_len = dot(place.y, place.y).sqrt().max(1e-9);
    let rx = times(place.x, 1.0 / across_len);
    let ry = times(place.y, 1.0 / down_len);
    let rz = unit(cross(rx, ry));
    let rot = Quat::from_basis(rx, ry, rz);
    let trans = [middle[0] / height, middle[1] / height, middle[2] / height];
    let ext_x = across_len * f64::from(size.0) / height;
    let ext_y = down_len * f64::from(size.1) / height;
    (Se3::new(rot, trans), [ext_x, ext_y])
}

fn rig_anchor_in_frame_heights(rig: &Rig, canvas: (f64, f64)) -> [f64; 3] {
    let (pose, _) = initial_pose_and_extents(&rig.clip, rig.size, rig.fit, canvas);
    pose.trans
}

/// Extract a [`SequenceWorldSpec`] from planned sequence tracks, or `None` when no clip enables
/// `physics=dynamic|static`.
pub(in crate::draw) fn build_sequence_world(
    tracks: &[TrackPlan],
    rigs: &HashMap<Id, Rig>,
    canvas: (u32, u32),
    rate: Rate,
) -> Option<SequenceWorldSpec> {
    let canvas_f = (f64::from(canvas.0.max(1)), f64::from(canvas.1.max(1)));
    let aspect = canvas_f.0 / canvas_f.1;
    let mesh_def = Catalog::builtin().fx("mesh");

    let mut bodies = Vec::new();
    let mut constraints = Vec::new();
    let mut body_by_clip = HashMap::new();
    let mut dynamic_clips = Vec::new();
    let mut world_gravity: Option<f64> = None;
    let mut hasher = DefaultHasher::new();

    for track in tracks.iter().filter(|t| t.shows) {
        for shown in &track.shown {
            let plan = &shown.plan;
            let clip = &plan.clip;
            let mode = clip.physics();
            if matches!(mode, Physics::None | Physics::Cloth) || !plan.three_d {
                continue;
            }
            if body_by_clip.contains_key(&clip.id) {
                continue;
            }
            let read = |name: &str| number(&param(clip, name).value_at(Time::ZERO));
            let (pose, [ext_x, ext_y]) =
                initial_pose_and_extents(clip, plan.size, plan.fit, canvas_f);
            let mass = read("mass").max(0.01);
            let restitution = read("restitution").clamp(0.0, 1.0);
            let friction = read("friction").max(0.0);
            let linear_drag = read("linear_drag").max(0.0);
            let vel = [read("vel_x"), read("vel_y"), read("vel_z")];

            if mode == Physics::Dynamic && world_gravity.is_none() {
                world_gravity = Some(read("world_gravity"));
            }

            let is_mesh = matches!(plan.source, Source::Mesh);
            let mut body = if is_mesh {
                let scale = read("scale").abs().max(1e-3);
                let sx = scale * read("scale_x").abs().max(1e-3);
                let sy = scale * read("scale_y").abs().max(1e-3);
                let sz = (sx * sy).sqrt();
                let static_mesh_body = if mode == Physics::Static {
                    super::mesh::static_collider_triangles(clip).and_then(|local_tris| {
                        const MAX_STATIC_MESH_TRIS: usize = 16_384;
                        let n = local_tris.len();
                        let take = n.min(MAX_STATIC_MESH_TRIS);
                        let mut world_tris = Vec::with_capacity(take);
                        for i in 0..take {
                            let idx_tri = if n > MAX_STATIC_MESH_TRIS {
                                (i * n) / MAX_STATIC_MESH_TRIS
                            } else {
                                i
                            };
                            let tri = local_tris[idx_tri]
                                .map(|v| pose.apply_point([v[0] * sx, v[1] * sy, v[2] * sz]));
                            let finite = tri.iter().flatten().all(|c| c.is_finite());
                            if !finite {
                                continue;
                            }
                            let e1 = minus(tri[1], tri[0]);
                            let e2 = minus(tri[2], tri[0]);
                            let cr = cross(e1, e2);
                            if dot(cr, cr) > 1e-24 {
                                world_tris.push(tri);
                            }
                        }
                        (!world_tris.is_empty())
                            .then(|| RigidBody::static_mesh(world_tris, restitution, friction))
                    })
                } else {
                    None
                };
                if let Some(mesh_body) = static_mesh_body {
                    mesh_body
                } else {
                    let mread = |name: &str| {
                        generated(mesh_def, clip, name, Time::ZERO)
                            .and_then(|v| v.as_number())
                            .unwrap_or(0.25)
                            .max(1e-3)
                    };
                    let w = mread("width") * sx;
                    let h = mread("height") * sy;
                    let l = mread("length") * scale;
                    let is_sphere = matches!(
                        generated(mesh_def, clip, "kind", Time::ZERO),
                        Some(Value::Enum(kind)) if kind == "sphere"
                    );
                    let mut b = if is_sphere {
                        let r = w.max(h).max(l) * 0.5;
                        RigidBody::dynamic_sphere(pose.trans, vel, r, mass)
                    } else {
                        RigidBody::dynamic_box(pose.trans, vel, [w * 0.5, h * 0.5, l * 0.5], mass)
                    };
                    if mode == Physics::Static {
                        b.inv_mass = 0.0;
                        b.inv_inertia = [0.0; 3];
                        b.twist = Twist::ZERO;
                    }
                    b
                }
            } else {
                let depth = read("depth").max(0.0);
                if mode == Physics::Static && depth <= 1e-6 {
                    // Flat static 3D plane (floor / ramp / wall): orient normal upward (-y) when
                    // non-vertical, or toward camera (-z) when vertical.
                    let [_, _, mut n] = pose.rot.to_basis();
                    if n[1].abs() > 1e-4 {
                        if n[1] > 0.0 {
                            n = times(n, -1.0);
                        }
                    } else if n[2] > 0.0 {
                        n = times(n, -1.0);
                    }
                    let offset = dot(pose.trans, n);
                    RigidBody::static_plane(n, offset)
                } else {
                    let half = [
                        (ext_x * 0.5).max(1e-3),
                        (ext_y * 0.5).max(1e-3),
                        (depth * 0.5).max(0.02),
                    ];
                    // Extruded 3D solids extend from `front.middle` along `+normal` by `depth`,
                    // so the box collider's center sits `depth / 2` behind the front face.
                    let [_, _, normal] = pose.rot.to_basis();
                    let center = [
                        pose.trans[0] + normal[0] * (depth * 0.5),
                        pose.trans[1] + normal[1] * (depth * 0.5),
                        pose.trans[2] + normal[2] * (depth * 0.5),
                    ];
                    let mut b = RigidBody::dynamic_box(center, vel, half, mass);
                    if mode == Physics::Static {
                        b.inv_mass = 0.0;
                        b.inv_inertia = [0.0; 3];
                        b.twist = Twist::ZERO;
                    }
                    b
                }
            };

            if !matches!(
                body.collider,
                kerf_sim::Collider::Plane { .. } | kerf_sim::Collider::TriangleMesh(_)
            ) {
                if is_mesh {
                    body.pose = pose;
                } else {
                    body.pose.rot = pose.rot;
                }
            }
            body.restitution = restitution;
            body.friction = friction;
            body.linear_damping = linear_drag;
            // Respect the clip's timeline start so late-starting dynamic clips spawn at their
            // authored pose when they enter the sequence instead of falling from t=0.
            body.spawn_flicks = clip.start.flicks().max(0);

            let idx = bodies.len();
            bodies.push(body);
            let body = &bodies[idx];
            body_by_clip.insert(clip.id.clone(), idx);
            let mut pin_hash: Option<([f64; 3], f64)> = None;
            if mode == Physics::Dynamic {
                dynamic_clips.push((clip.id.clone(), idx));
                let pin_dist = read("pin_distance");
                if pin_dist > 0.0 {
                    let anchor = clip
                        .parent
                        .as_ref()
                        .and_then(|pid| rigs.get(pid))
                        .map(|rig| rig_anchor_in_frame_heights(rig, canvas_f))
                        .unwrap_or([pose.trans[0], pose.trans[1] - pin_dist, pose.trans[2]]);
                    pin_hash = Some((anchor, pin_dist));
                    constraints.push(Constraint::Pin {
                        body: idx,
                        anchor,
                        distance: pin_dist,
                        bilateral: true,
                        compliance: 1e-5,
                    });
                }
            }

            // Hash every deterministic body property (including spawn time, collider geometry, and
            // pin anchor/distance) into the sequence physics digest.
            clip.id.hash(&mut hasher);
            (mode as u8).hash(&mut hasher);
            body.spawn_flicks.hash(&mut hasher);
            match &body.collider {
                kerf_sim::Collider::Sphere { radius } => {
                    1u8.hash(&mut hasher);
                    radius.to_bits().hash(&mut hasher);
                }
                kerf_sim::Collider::Box { half_extents } => {
                    2u8.hash(&mut hasher);
                    for e in half_extents {
                        e.to_bits().hash(&mut hasher);
                    }
                }
                kerf_sim::Collider::Plane { normal, offset } => {
                    3u8.hash(&mut hasher);
                    for n in normal {
                        n.to_bits().hash(&mut hasher);
                    }
                    offset.to_bits().hash(&mut hasher);
                }
                kerf_sim::Collider::TriangleMesh(mesh_col) => {
                    4u8.hash(&mut hasher);
                    mesh_col.len().hash(&mut hasher);
                    let (a_min, a_max) = mesh_col.aabb();
                    for v in a_min.into_iter().chain(a_max) {
                        v.to_bits().hash(&mut hasher);
                    }
                    let tris = mesh_col.triangles();
                    let step = (tris.len() / 64).max(1);
                    for tri in tris.iter().step_by(step) {
                        for v in tri {
                            for c in v {
                                c.to_bits().hash(&mut hasher);
                            }
                        }
                    }
                }
                kerf_sim::Collider::ConvexHull {
                    vertices,
                    bounding_radius,
                } => {
                    5u8.hash(&mut hasher);
                    vertices.len().hash(&mut hasher);
                    bounding_radius.to_bits().hash(&mut hasher);
                }
                kerf_sim::Collider::Compound(parts) => {
                    6u8.hash(&mut hasher);
                    parts.len().hash(&mut hasher);
                }
                kerf_sim::Collider::SignedDistanceField(sdf) => {
                    7u8.hash(&mut hasher);
                    sdf.voxel_size().to_bits().hash(&mut hasher);
                    sdf.dense_leaf_count().hash(&mut hasher);
                }
            }
            if let Some((anchor, dist)) = pin_hash {
                1u8.hash(&mut hasher);
                for a in anchor {
                    a.to_bits().hash(&mut hasher);
                }
                dist.to_bits().hash(&mut hasher);
            } else {
                0u8.hash(&mut hasher);
            }
            for v in [
                body.pose.trans[0],
                body.pose.trans[1],
                body.pose.trans[2],
                body.pose.rot.w,
                body.pose.rot.x,
                body.pose.rot.y,
                body.pose.rot.z,
                body.twist.v[0],
                body.twist.v[1],
                body.twist.v[2],
                body.inv_mass,
                body.restitution,
                body.friction,
                body.linear_damping,
            ] {
                v.to_bits().hash(&mut hasher);
            }
        }
    }

    if bodies.is_empty() {
        return None;
    }

    let gravity_y = world_gravity.unwrap_or(1.8);
    gravity_y.to_bits().hash(&mut hasher);
    constraints.len().hash(&mut hasher);

    Some(SequenceWorldSpec {
        spec: WorldSpec {
            gravity: [0.0, gravity_y, 0.0],
            substeps: 4,
            step_flicks: DEFAULT_STEP_FLICKS,
            bodies,
            constraints,
            particles: None,
        },
        body_by_clip,
        dynamic_clips,
        aspect,
        size: canvas,
        rate,
        digest: hasher.finish(),
    })
}

struct WeldedClothMesh {
    points: Vec<[f64; 3]>,
    rest_normals: Vec<Vector>,
    triangles: Vec<[u32; 3]>,
    orig_to_welded: Vec<usize>,
    normal_sign: f64,
}

/// Weld coincident vertices (quantized to `1e-6` frame heights) so glTF UV seams and box edges
/// simulate as one watertight DEC manifold without tearing, while preserving exact original-to-welded
/// mapping so all UVs, textures, and PBR parts stay intact.
fn weld_cloth_mesh(
    points: &[Vector],
    normals: &[Vector],
    triangles: &[[u32; 3]],
    scale: [f64; 3],
) -> Option<WeldedClothMesh> {
    const QUANT: f64 = 1_000_000.0;
    let [sx, sy, sz] = scale;
    let mut map: HashMap<[i64; 3], u32> = HashMap::with_capacity(points.len());
    let mut welded_pts: Vec<[f64; 3]> = Vec::new();
    let mut welded_norm_acc: Vec<Vector> = Vec::new();
    let mut orig_to_welded = Vec::with_capacity(points.len());

    for (idx, p) in points.iter().enumerate() {
        let sp = [p[0] * sx, p[1] * sy, p[2] * sz];
        if !sp.iter().all(|c| c.is_finite() && c.abs() <= 1e9) {
            return None;
        }
        let key = [
            (sp[0] * QUANT).round() as i64,
            (sp[1] * QUANT).round() as i64,
            (sp[2] * QUANT).round() as i64,
        ];
        let w_idx = if let Some(&existing) = map.get(&key) {
            existing as usize
        } else {
            let next = welded_pts.len();
            if next >= MAX_CLOTH_VERTICES {
                return None;
            }
            map.insert(key, next as u32);
            welded_pts.push(sp);
            welded_norm_acc.push([0.0; 3]);
            next
        };
        orig_to_welded.push(w_idx);
        let n = normals.get(idx).copied().unwrap_or([0.0, 0.0, -1.0]);
        if n.iter().all(|c| c.is_finite()) {
            welded_norm_acc[w_idx] = add(welded_norm_acc[w_idx], n);
        }
    }

    if welded_pts.len() < 3 {
        return None;
    }

    let welded_rest_normals: Vec<Vector> = welded_norm_acc
        .into_iter()
        .map(|n| {
            let n2 = dot(n, n);
            if n2.is_finite() && n2 > 1e-24 {
                times(n, 1.0 / n2.sqrt())
            } else {
                [0.0, 0.0, -1.0]
            }
        })
        .collect();

    let mut welded_tris = Vec::with_capacity(triangles.len());
    let mut align_sum = 0.0f64;
    for &[a, b, c] in triangles {
        let (Some(&wa), Some(&wb), Some(&wc)) = (
            orig_to_welded.get(a as usize),
            orig_to_welded.get(b as usize),
            orig_to_welded.get(c as usize),
        ) else {
            continue;
        };
        if wa == wb || wb == wc || wc == wa {
            continue;
        }
        let e1 = minus(welded_pts[wb], welded_pts[wa]);
        let e2 = minus(welded_pts[wc], welded_pts[wa]);
        let gn = cross(e1, e2);
        let avg_n = add(
            add(welded_rest_normals[wa], welded_rest_normals[wb]),
            welded_rest_normals[wc],
        );
        align_sum += dot(gn, avg_n);
        welded_tris.push([wa as u32, wb as u32, wc as u32]);
    }
    if welded_tris.is_empty() {
        return None;
    }
    let normal_sign = if align_sum < 0.0 { -1.0 } else { 1.0 };
    Some(WeldedClothMesh {
        points: welded_pts,
        rest_normals: welded_rest_normals,
        triangles: welded_tris,
        orig_to_welded,
        normal_sign,
    })
}

/// Pin rest-pose boundary vertices according to `cloth_pin` (`+Y` down, so `min_y` is top).
fn apply_cloth_pins(points: &[[f64; 3]], mode: ClothPinMode, pinned: &mut [bool]) {
    if mode == ClothPinMode::None || points.is_empty() {
        return;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in points {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let span_x = (max_x - min_x).max(1e-6);
    let span_y = (max_y - min_y).max(1e-6);
    const EDGE_TOL: f64 = 0.015;
    match mode {
        ClothPinMode::Top => {
            let cutoff = min_y + EDGE_TOL * span_y;
            for (i, p) in points.iter().enumerate() {
                if p[1] <= cutoff {
                    pinned[i] = true;
                }
            }
        }
        ClothPinMode::Corners => {
            let cutoff = min_y + EDGE_TOL * span_y;
            let mut top_min_x = f64::INFINITY;
            let mut top_max_x = f64::NEG_INFINITY;
            for p in points {
                if p[1] <= cutoff {
                    top_min_x = top_min_x.min(p[0]);
                    top_max_x = top_max_x.max(p[0]);
                }
            }
            if top_min_x.is_finite() && top_max_x.is_finite() {
                let x_tol = 1e-4 * span_x;
                for (i, p) in points.iter().enumerate() {
                    if p[1] <= cutoff
                        && ((p[0] - top_min_x).abs() <= x_tol || (p[0] - top_max_x).abs() <= x_tol)
                    {
                        pinned[i] = true;
                    }
                }
            }
        }
        ClothPinMode::Left => {
            let cutoff = min_x + EDGE_TOL * span_x;
            for (i, p) in points.iter().enumerate() {
                if p[0] <= cutoff {
                    pinned[i] = true;
                }
            }
        }
        ClothPinMode::Right => {
            let cutoff = max_x - EDGE_TOL * span_x;
            for (i, p) in points.iter().enumerate() {
                if p[0] >= cutoff {
                    pinned[i] = true;
                }
            }
        }
        ClothPinMode::None => {}
    }
}

/// Build the unified per-sequence [`PhysicsWorld`] (rigid bodies + DEC variational cloth surfaces)
/// and combined content digest for cache invalidation.
pub(in crate::draw) fn build_sequence_physics(
    tracks: &[TrackPlan],
    rigs: &HashMap<Id, Rig>,
    canvas: (u32, u32),
    rate: Rate,
) -> Option<(PhysicsWorld, u64)> {
    let rigid_spec = build_sequence_world(tracks, rigs, canvas, rate);
    let canvas_f = (f64::from(canvas.0.max(1)), f64::from(canvas.1.max(1)));

    let mut surfaces: HashMap<Id, SurfaceClipBinding> = HashMap::new();
    let mut surface_channels: Vec<(String, CoupledSurfaceChannel)> = Vec::new();
    let mut hasher = DefaultHasher::new();
    if let Some(ref w) = rigid_spec {
        1u8.hash(&mut hasher);
        w.digest.hash(&mut hasher);
    } else {
        0u8.hash(&mut hasher);
    }

    for track in tracks.iter().filter(|t| t.shows) {
        for shown in &track.shown {
            let plan = &shown.plan;
            let clip = &plan.clip;
            if clip.physics() != Physics::Cloth || !matches!(plan.source, Source::Mesh) {
                continue;
            }
            if surfaces.contains_key(&clip.id) {
                continue;
            }
            let Some(super::mesh::ClothRestMesh {
                points: rest_pts,
                normals: rest_norms,
                triangles: rest_tris,
            }) = super::mesh::cloth_rest_mesh(clip)
            else {
                continue;
            };
            let read = |name: &str| number(&param(clip, name).value_at(Time::ZERO));
            let spawn_flicks = clip.start.flicks().max(0);
            // The clip's own time when the cloth spawns: its first frame, or the sequence's
            // when the clip starts before it.
            let spawn_local = clip.time_at(Time::from_flicks(spawn_flicks));
            let (pose, _) = pose_and_extents_at(clip, plan.size, plan.fit, canvas_f, spawn_local);
            let scale = read("scale").abs().max(1e-3);
            let sx = scale * read("scale_x").abs().max(1e-3);
            let sy = scale * read("scale_y").abs().max(1e-3);
            let sz = (sx * sy).sqrt();

            let Some(WeldedClothMesh {
                points: welded_pts,
                rest_normals: welded_rest_normals,
                triangles: welded_tris,
                orig_to_welded,
                normal_sign,
            }) = weld_cloth_mesh(&rest_pts, &rest_norms, &rest_tris, [sx, sy, sz])
            else {
                continue;
            };
            let pin_mode = cloth_pin_mode(clip);
            let mut pinned = vec![false; welded_pts.len()];
            apply_cloth_pins(&welded_pts, pin_mode, &mut pinned);

            let Ok(mut spec) =
                SurfaceMeshSpec::try_new(welded_pts, welded_tris.clone(), DEFAULT_STEP_FLICKS)
            else {
                continue;
            };
            let total_area = spec.operator().total_area();
            if !(total_area.is_finite() && total_area > 1e-12) {
                continue;
            }

            let mass = read("mass").max(0.01);
            let gravity_y = read("world_gravity");
            let wind_x = read("wind_x");
            let wind_z = read("wind_z");
            let stretch = read("stretch").max(0.0);
            let bending = read("bending").max(0.0);
            let linear_drag = read("linear_drag").max(0.0);
            let vel_world = [read("vel_x"), read("vel_y"), read("vel_z")];

            // Rotate world acceleration & initial velocity into the mesh's local orthonormal frame
            // so tilted or rotated cloths still drape downward in world space.
            let [rx, ry, rz] = pose.rot.to_basis();
            let acc_world = [wind_x, gravity_y, wind_z];
            let acc_local = [dot(acc_world, rx), dot(acc_world, ry), dot(acc_world, rz)];
            let vel_local = [dot(vel_world, rx), dot(vel_world, ry), dot(vel_world, rz)];

            // A parameter that moves is read at each tick's own time, and a placement that moves
            // carries the pinned vertices. The table below is all the simulation reads of them,
            // and all of it goes into the digest, so no frame key outlives a change to either.
            let forces_vary = CLOTH_FORCE_NAMES
                .iter()
                .any(|name| param(clip, name).varies());
            let pose_varies = Geometry::NAMES
                .iter()
                .chain(&CLOTH_POSE_NAMES)
                .any(|name| param(clip, name).varies());
            let moving = pose_varies.then(|| MovingClothFrame {
                clip: clip.clone(),
                size: plan.size,
                fit: plan.fit,
                canvas: canvas_f,
                spawn_pose: pose,
                spawn_flicks,
            });
            let mut drive = Vec::new();
            if forces_vary || pose_varies {
                let ticks = ((clip.end().flicks() - spawn_flicks).max(0) / DEFAULT_STEP_FLICKS + 2)
                    .min(MAX_CLOTH_DRIVE_TICKS);
                for tick in 1..=ticks {
                    let local =
                        clip.time_at(Time::from_flicks(spawn_flicks + tick * DEFAULT_STEP_FLICKS));
                    let read = |name: &str| number(&param(clip, name).value_at(local));
                    let acc_world = [read("wind_x"), read("world_gravity"), read("wind_z")];
                    drive.push(SurfaceStepDrive {
                        gravity: [dot(acc_world, rx), dot(acc_world, ry), dot(acc_world, rz)],
                        stretch_stiffness: read("stretch").max(0.0),
                        bending_stiffness: read("bending").max(0.0),
                        linear_damping: read("linear_drag").max(0.0),
                        pin_frame: moving.as_ref().map(|m| m.frame_at(local)),
                    });
                }
            }
            // A placement that only resizes the clip turns and shifts nothing.
            let still = |entry: &SurfaceStepDrive| {
                entry.pin_frame.is_none_or(|(rot, trans)| {
                    let turned = (0..3).any(|row| {
                        (0..3).any(|col| {
                            (rot[row][col] - f64::from(u8::from(row == col))).abs() > 1e-12
                        })
                    });
                    !turned && trans.iter().all(|t| t.abs() <= 1e-12)
                })
            };
            let moving = if drive.iter().all(still) {
                drive.iter_mut().for_each(|entry| entry.pin_frame = None);
                None
            } else {
                moving
            };
            if !forces_vary && moving.is_none() {
                drive.clear();
            }

            spec.area_density = (mass / total_area).clamp(1e-6, 1e8);
            spec.gravity = acc_local;
            spec.stretch_stiffness = stretch;
            spec.bending_stiffness = bending;
            spec.linear_damping = linear_drag;
            spec.pinned = pinned;
            spec.elastic = SurfaceElasticModel::COROTATIONAL;

            let mut init = spec.initial_state();
            let v_mass = spec.operator().mass();
            for i in 0..init.velocities.len() {
                if !spec.pinned[i] && v_mass[i] > 0.0 {
                    init.velocities[i] = vel_local;
                }
            }
            let drive_digest = {
                let mut hasher = DefaultHasher::new();
                drive.len().hash(&mut hasher);
                for entry in &drive {
                    let (rot, trans) = entry
                        .pin_frame
                        .unwrap_or(([[f64::NAN; 3]; 3], [f64::NAN; 3]));
                    for v in entry
                        .gravity
                        .iter()
                        .chain(&[
                            entry.stretch_stiffness,
                            entry.bending_stiffness,
                            entry.linear_damping,
                        ])
                        .chain(rot.iter().flatten())
                        .chain(&trans)
                    {
                        v.to_bits().hash(&mut hasher);
                    }
                }
                hasher.finish()
            };
            let cloth_contact_kind: u8 = match param(clip, "cloth_contact") {
                Param::Static(Value::Enum(kind)) if kind == "ipc" => 1,
                Param::Static(Value::Enum(kind)) if kind == "vbd" => 2,
                _ => 0,
            };
            let Ok(mut timeline) = SurfaceTimeline::try_new(spec, init, spawn_flicks, 6, 64)
                .and_then(|timeline| timeline.with_drive(drive))
            else {
                continue;
            };
            match cloth_contact_kind {
                1 => {
                    timeline = timeline.with_contact_mode(SurfaceContactMode::Ipc(IpcConfig {
                        d_hat: 0.02,
                        kappa: 400.0,
                        enable_self_collision: false,
                        ccd_eta: 0.8,
                        ..IpcConfig::default()
                    }));
                }
                2 => {
                    let vbd_cfg = kerf_sim::VbdConfig::default();
                    let iters = vbd_cfg.iterations as u32;
                    timeline = timeline
                        .with_contact_mode(SurfaceContactMode::Vbd(vbd_cfg))
                        .with_vbd_hook(Arc::new(move |spec, state, plane| {
                            let Some(backend) = kerf_world::backend::sim_gpu_backend() else {
                                return false;
                            };
                            let req = kerf_world::backend::VbdSurfaceRequest {
                                dt: spec.dt_seconds() as f32,
                                stretch_k: spec.stretch_stiffness as f32,
                                iterations: iters,
                                plane,
                                extra_planes: [([0.0, 1.0, 0.0], 0.0); 3],
                                extra_plane_count: 0,
                            };
                            backend.step_surface_vbd(spec, state, &req).is_some()
                        }));
                }
                _ => {}
            }
            // The sequence's rigid bodies are in the cloth's way, and the cloth is not in
            // theirs: it is simulated after them and moves none of them. Bodies that never
            // move are given once; ones that move or spawn later are given tick by tick.
            let mut meets = None;
            if let Some(world) = &rigid_spec {
                let to_cloth: ToCloth =
                    ([rx, ry, rz], [rx, ry, rz].map(|row| -dot(row, pose.trans)));
                let first = spawn_flicks + DEFAULT_STEP_FLICKS;
                let bodies = &world.spec.bodies;
                let fixed = bodies
                    .iter()
                    .all(|body| !body.is_dynamic() && body.is_active_at(first));
                timeline = if fixed {
                    let table = vec![cloth_obstacles(bodies, first, &to_cloth)];
                    match timeline.with_obstacles(table) {
                        Ok(timeline) => timeline,
                        Err(_) => continue,
                    }
                } else {
                    meets = Some(to_cloth);
                    timeline.with_streamed_obstacles()
                };
            }

            // Hash every deterministic cloth property into the sequence physics digest.
            clip.id.hash(&mut hasher);
            (Physics::Cloth as u8).hash(&mut hasher);
            (pin_mode as u8).hash(&mut hasher);
            // Keep projection (`false`) and ipc (`true`) digest bits identical for existing keys;
            // distinguish `vbd` with an additional tag byte.
            (cloth_contact_kind == 1).hash(&mut hasher);
            if cloth_contact_kind == 2 {
                "vbd".hash(&mut hasher);
                kerf_world::backend::sim_gpu_backend()
                    .is_some()
                    .hash(&mut hasher);
            } else if cloth_contact_kind == 1 {
                kerf_sim::accel::physics_accelerator_digest_u64().hash(&mut hasher);
            }
            spawn_flicks.hash(&mut hasher);
            rest_pts.len().hash(&mut hasher);
            welded_tris.len().hash(&mut hasher);
            let stride = (rest_pts.len() / 64).max(1);
            for p in rest_pts.iter().step_by(stride) {
                for c in p {
                    c.to_bits().hash(&mut hasher);
                }
            }
            for v in [
                sx,
                sy,
                sz,
                mass,
                gravity_y,
                wind_x,
                wind_z,
                stretch,
                bending,
                linear_drag,
                vel_world[0],
                vel_world[1],
                vel_world[2],
                pose.rot.w,
                pose.rot.x,
                pose.rot.y,
                pose.rot.z,
            ] {
                v.to_bits().hash(&mut hasher);
            }
            // The elastic model, so frames kept from the linearized one are not taken for these.
            "corotational".hash(&mut hasher);
            kerf_sim::DEFAULT_COROTATIONAL_ITERATIONS.hash(&mut hasher);
            drive_digest.hash(&mut hasher);
            // What the cloth meets is the rigid world, whose digest is above; this says that it
            // meets it and how, so no frame kept from before it did is taken for these. A
            // sequence with no rigid body hashes nothing here and keeps its keys.
            if rigid_spec.is_some() {
                "obstacles".hash(&mut hasher);
                CLOTH_CONTACT_RULE.hash(&mut hasher);
                CLOTH_CONTACT_MARGIN.to_bits().hash(&mut hasher);
                for v in pose.trans {
                    v.to_bits().hash(&mut hasher);
                }
            }

            surface_channels.push((
                clip.id.as_str().to_owned(),
                CoupledSurfaceChannel {
                    timeline,
                    rigid_to_surface: meets,
                    contact_margin: CLOTH_CONTACT_MARGIN,
                },
            ));
            surfaces.insert(
                clip.id.clone(),
                SurfaceClipBinding {
                    orig_to_welded,
                    welded_tris,
                    welded_rest_normals,
                    inv_scale: [1.0 / sx, 1.0 / sy, 1.0 / sz],
                    normal_sign,
                    moving,
                    spawn_pose: pose,
                },
            );
        }
    }

    if rigid_spec.is_none() && surfaces.is_empty() {
        return None;
    }

    let digest = hasher.finish();
    let dynamic_clips = rigid_spec
        .as_ref()
        .map_or_else(Vec::new, |w| w.dynamic_clips.clone());
    let timeline = MultiphysicsTimeline::shared_or_insert(digest, move || {
        let mut unified = MultiphysicsTimeline::new(digest);
        if let Some(w) = rigid_spec {
            unified = unified.with_rigid(w.spec, 12, 128);
        }
        for (id, channel) in surface_channels {
            unified.add_surface(id, channel);
        }
        unified
    });
    Some((
        PhysicsWorld {
            timeline,
            dynamic_clips,
            surfaces,
        },
        digest,
    ))
}

/// Translate solver-emitted [`kerf_sim::ArenaImpulseEvent`]s into Modal Foley excitations with
/// per-body refractory/stride gating (zero finite-difference guessing and zero duplicate simulation).
fn arena_impulses_to_foley(
    impulses: &[kerf_sim::ArenaImpulseEvent],
    spec: &WorldSpec,
    material: kerf_audio::foley::ModalMaterial,
) -> Vec<kerf_audio::foley::FoleyEvent> {
    let dt = spec.dt_seconds().max(1e-4);
    let n_bodies = spec.bodies.len().max(1);
    let mut last_hit_s = vec![-1.0f64; n_bodies];
    let mut last_fric_s = vec![-1.0f64; n_bodies];
    let mut events = Vec::new();

    for ev in impulses {
        let ba = ev.body_a as usize;
        let bb = ev.body_b as usize;
        let primary = if spec.bodies.get(ba).is_some_and(|b| b.inv_mass > 0.0) {
            ba
        } else if spec.bodies.get(bb).is_some_and(|b| b.inv_mass > 0.0) {
            bb
        } else {
            continue;
        };
        let mass = spec
            .bodies
            .get(primary)
            .filter(|b| b.inv_mass > 0.0)
            .map_or(1.0, |b| 1.0 / b.inv_mass);
        let Some(t) = Time::from_seconds(ev.time_sec.max(0.0)) else {
            continue;
        };
        // Map sequence Y-down into acoustic 3D space (Y-up).
        let acoustic_pos = [ev.pos[0], -ev.pos[1], ev.pos[2]];

        match ev.kind {
            kerf_sim::ArenaEventKind::RigidContact
            | kerf_sim::ArenaEventKind::ArticulationContact
            | kerf_sim::ArenaEventKind::ContinuumImpact
            | kerf_sim::ArenaEventKind::FractureBreak => {
                if ev.time_sec - last_hit_s[primary] < 0.04 {
                    continue;
                }
                let impulse = (ev.impulse_ns * 8.0).clamp(1.0, 200.0);
                let pitch_scale = (1.0 / mass.cbrt().clamp(0.4, 2.5)).clamp(0.4, 2.5);
                events.push(kerf_audio::foley::FoleyEvent::Impact {
                    time: t,
                    impulse,
                    position: acoustic_pos,
                    material,
                    pitch_scale,
                });
                last_hit_s[primary] = ev.time_sec;
            }
            kerf_sim::ArenaEventKind::FrictionSlip => {
                if ev.time_sec - last_fric_s[primary] < 0.06 {
                    continue;
                }
                let slip_speed = (ev.normal[0] * ev.normal[0]
                    + ev.normal[1] * ev.normal[1]
                    + ev.normal[2] * ev.normal[2])
                    .sqrt();
                if slip_speed >= 0.12 && slip_speed.is_finite() {
                    let normal_force = (ev.impulse_ns / dt).clamp(0.5, 500.0);
                    events.push(kerf_audio::foley::FoleyEvent::Friction {
                        time: t,
                        duration_sec: 0.06,
                        normal_force,
                        slip_speed,
                        position: acoustic_pos,
                        material,
                    });
                    last_fric_s[primary] = ev.time_sec;
                }
            }
        }
    }
    events
}

/// Extract rigid-body Modal Foley directly from the shared [`PhysicsWorld`]'s Merkle-cached
/// [`MultiphysicsTimeline`] impulse log (stepping only un-recorded ticks, zero duplicate world).
pub(in crate::draw) fn extract_rigid_foley_events(
    physics: &mut PhysicsWorld,
    duration: Time,
    material: kerf_audio::foley::ModalMaterial,
) -> Vec<kerf_audio::foley::FoleyEvent> {
    let mut tl = physics
        .timeline
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if tl.rigid_spec().is_none() {
        return Vec::new();
    }
    let impulses = tl.impulses_up_to(duration);
    let Some(spec) = tl.rigid_spec() else {
        return Vec::new();
    };
    arena_impulses_to_foley(&impulses, spec, material)
}

/// Extract rigid-body Modal Foley events from a standalone [`SequenceWorldSpec`] via the canonical
/// Merkle-cached [`MultiphysicsTimeline`] impulse stream.
pub fn extract_sequence_foley_events(
    world: &SequenceWorldSpec,
    duration: Time,
    material: kerf_audio::foley::ModalMaterial,
) -> Vec<kerf_audio::foley::FoleyEvent> {
    if duration.flicks() <= 0 || world.dynamic_clips.is_empty() {
        return Vec::new();
    }
    let shared = world.timeline();
    let mut tl = shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let impulses = tl.impulses_up_to(duration);
    let Some(spec) = tl.rigid_spec() else {
        return Vec::new();
    };
    arena_impulses_to_foley(&impulses, spec, material)
}

/// Extract [`kerf_audio::foley::FoleyEvent::ClothRustle`] excitations from all `physics=cloth`
/// surfaces in `physics` over `[0, duration]` on the exact `Flicks` timeline.
pub(in crate::draw) fn extract_cloth_foley_events(
    physics: &mut PhysicsWorld,
    duration: Time,
) -> Vec<kerf_audio::foley::FoleyEvent> {
    if physics.surfaces.is_empty() {
        return Vec::new();
    }
    let dur_sec = duration.seconds().clamp(0.0, 600.0);
    let dt = 1.0 / 24.0;
    let steps = (dur_sec / dt).ceil() as usize;
    let mut events = Vec::new();
    let clip_ids: Vec<Id> = physics.surfaces.keys().cloned().collect();
    for clip_id in clip_ids {
        for s in 1..=steps {
            let t_sec = (s as f64) * dt;
            let Some(t) = Time::from_seconds(t_sec) else {
                continue;
            };
            let Some(reading) = physics.cloth_reading(clip_id.as_str(), t) else {
                continue;
            };
            if reading.speed >= 0.15 && reading.speed.is_finite() {
                events.push(kerf_audio::foley::FoleyEvent::ClothRustle {
                    time: t,
                    duration_sec: dt,
                    speed: reading.speed,
                    area_strain: reading.stretch.clamp(0.0, 1.0),
                    // Map sequence Y-down into acoustic 3D space (Y-up).
                    position: [reading.center[0], -reading.center[1], reading.center[2]],
                    softness: 0.45,
                });
            }
        }
    }
    events
}

/// Shared 3D sequence acoustic BVH (built from the sequence's static 3D physics colliders in Y-up
/// acoustic coordinates) + dynamic body pose sampler for `audio.world_mic`.
///
/// Shares the exact same [`MultiphysicsTimeline`] handle as [`PhysicsWorld`] so visual scrubbing,
/// `.kpb2` `Pass::Cue`, Modal Foley, and 4D acoustics read one deterministic physics cache.
pub(in crate::draw) struct SequenceAcousticScene {
    pub bvh: kerf_geom::bvh::TriangleBvh,
    pub normals: Vec<[f64; 3]>,
    pub materials: Vec<kerf_geom::acoustics::AcousticMaterial>,
    pub entity_ids: Vec<u32>,
    pub diffracting_edges: Vec<kerf_geom::acoustics::DiffractingEdge>,
    pub ground_y: Option<f64>,
    pub body_by_clip: HashMap<String, usize>,
    pub timeline: Option<Arc<std::sync::Mutex<MultiphysicsTimeline>>>,
    pub scene_digest: u64,
    transfers: kerf_sim::SceneTransferSolver,
}

impl SequenceAcousticScene {
    /// Build an acoustic BVH scene from `world`, reusing `shared_timeline` from [`PhysicsWorld`]
    /// when present (or the Merkle-cached [`MultiphysicsTimeline`] otherwise).
    pub(in crate::draw) fn from_world_shared(
        world: &SequenceWorldSpec,
        shared_timeline: Option<Arc<std::sync::Mutex<MultiphysicsTimeline>>>,
    ) -> Self {
        let mut positions: Vec<[f64; 3]> = Vec::new();
        let mut triangles: Vec<[u32; 3]> = Vec::new();
        let mut normals: Vec<[f64; 3]> = Vec::new();
        let mut materials: Vec<kerf_geom::acoustics::AcousticMaterial> = Vec::new();
        let mut entity_ids: Vec<u32> = Vec::new();
        let mut ground_y: Option<f64> = None;

        for (bi, body) in world.spec.bodies.iter().enumerate() {
            // Static colliders act as acoustic occluders / walls / reflectors.
            if body.inv_mass > 0.0 {
                continue;
            }
            let eid = (bi as u32) + 1;
            let mat = kerf_geom::acoustics::AcousticMaterial::CONCRETE;
            match &body.collider {
                kerf_sim::Collider::Plane { normal, offset } => {
                    if normal[1].abs() > 0.85 {
                        // Horizontal floor plane in Y-down -> Y-up acoustic space.
                        let y_down = (*offset) / normal[1];
                        ground_y = Some(-y_down);
                    }
                }
                kerf_sim::Collider::Box { half_extents } => {
                    if let Ok(mesh) = kerf_geom::sop::seed_box(
                        [
                            2.0 * half_extents[0].max(1e-3),
                            2.0 * half_extents[1].max(1e-3),
                            2.0 * half_extents[2].max(1e-3),
                        ],
                        [1, 1, 1],
                    ) {
                        let base = positions.len() as u32;
                        for &p in &mesh.positions {
                            let wp = body.pose.apply_point(p);
                            positions.push([wp[0], -wp[1], wp[2]]);
                        }
                        for tri in mesh.triangulate_point_indices() {
                            let p0 = positions[base as usize + tri[0] as usize];
                            let p1 = positions[base as usize + tri[1] as usize];
                            let p2 = positions[base as usize + tri[2] as usize];
                            let n = unit(cross(minus(p1, p0), minus(p2, p0)));
                            triangles.push([base + tri[0], base + tri[1], base + tri[2]]);
                            normals.push(n);
                            materials.push(mat);
                            entity_ids.push(eid);
                        }
                    }
                }
                kerf_sim::Collider::Sphere { radius } => {
                    let r = (*radius).max(1e-3);
                    if let Ok(mesh) = kerf_geom::sop::seed_box([2.0 * r; 3], [1, 1, 1]) {
                        let base = positions.len() as u32;
                        for &p in &mesh.positions {
                            let wp = body.pose.apply_point(p);
                            positions.push([wp[0], -wp[1], wp[2]]);
                        }
                        for tri in mesh.triangulate_point_indices() {
                            let p0 = positions[base as usize + tri[0] as usize];
                            let p1 = positions[base as usize + tri[1] as usize];
                            let p2 = positions[base as usize + tri[2] as usize];
                            let n = unit(cross(minus(p1, p0), minus(p2, p0)));
                            triangles.push([base + tri[0], base + tri[1], base + tri[2]]);
                            normals.push(n);
                            materials.push(mat);
                            entity_ids.push(eid);
                        }
                    }
                }
                kerf_sim::Collider::TriangleMesh(mesh_col) => {
                    for tri in mesh_col.triangles() {
                        let base = positions.len() as u32;
                        let w0 = body.pose.apply_point(tri[0]);
                        let w1 = body.pose.apply_point(tri[1]);
                        let w2 = body.pose.apply_point(tri[2]);
                        let p0 = [w0[0], -w0[1], w0[2]];
                        let p1 = [w1[0], -w1[1], w1[2]];
                        let p2 = [w2[0], -w2[1], w2[2]];
                        let n = unit(cross(minus(p1, p0), minus(p2, p0)));
                        positions.extend_from_slice(&[p0, p1, p2]);
                        triangles.push([base, base + 1, base + 2]);
                        normals.push(n);
                        materials.push(mat);
                        entity_ids.push(eid);
                    }
                }
                kerf_sim::Collider::ConvexHull { .. }
                | kerf_sim::Collider::Compound(_)
                | kerf_sim::Collider::SignedDistanceField(_) => {}
            }
        }

        let mut hasher = DefaultHasher::new();
        positions.len().hash(&mut hasher);
        for p in &positions {
            for c in p {
                c.to_bits().hash(&mut hasher);
            }
        }
        triangles.hash(&mut hasher);
        for mat in &materials {
            for a in mat.absorption {
                a.to_bits().hash(&mut hasher);
            }
            for t in mat.transmission {
                t.to_bits().hash(&mut hasher);
            }
            mat.scattering.to_bits().hash(&mut hasher);
        }
        entity_ids.hash(&mut hasher);
        ground_y.map(f64::to_bits).hash(&mut hasher);
        world.digest.hash(&mut hasher);
        let scene_digest = hasher.finish();

        let bvh = kerf_geom::bvh::TriangleBvh::build(&positions, &triangles);
        let diffracting_edges =
            kerf_geom::acoustics::extract_diffracting_edges(&positions, &triangles, &normals);
        let body_by_clip = world
            .body_by_clip
            .iter()
            .map(|(k, &v)| (k.as_str().to_owned(), v))
            .collect();
        let timeline = if world.dynamic_clips.is_empty() {
            None
        } else {
            Some(shared_timeline.unwrap_or_else(|| world.timeline()))
        };

        Self {
            bvh,
            normals,
            materials,
            entity_ids,
            diffracting_edges,
            ground_y,
            body_by_clip,
            timeline,
            scene_digest,
            transfers: kerf_sim::SceneTransferSolver::default(),
        }
    }

    /// Solve [`kerf_geom::acoustics::AcousticTransfer`] for `emitter_ref` at observer time `obs_at`
    /// through an optional [`kerf_model::TimeWarp`] (pulling back kinematics by $\dot{\omega}$).
    pub(in crate::draw) fn solve_transfer(
        &self,
        emitter_ref: &str,
        obs_at: Time,
        emitter_hint: &kerf_geom::acoustics::AcousticEmitter,
        listener_hint: &kerf_geom::acoustics::AcousticListener,
        warp: Option<&kerf_model::TimeWarp>,
    ) -> kerf_geom::acoustics::AcousticTransfer {
        let mut emitter = emitter_hint.clone();
        if !emitter_ref.is_empty()
            && let Some(&body_idx) = self.body_by_clip.get(emitter_ref)
            && let Some(tl_mutex) = &self.timeline
        {
            let mut tl = tl_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(state) = tl.rigid_state_warped(obs_at, warp)
                && let Some(body) = state.bodies.get(body_idx)
            {
                emitter.position = [body.pose.trans[0], -body.pose.trans[1], body.pose.trans[2]];
                emitter.velocity = [body.twist.v[0], -body.twist.v[1], body.twist.v[2]];
                emitter.entity_id = Some((body_idx as u32) + 1);
            }
        } else if let Some(w) = warp {
            // Pull back user-authored emitter velocity by instantaneous time-warp rate.
            let rate = w.rate_at(obs_at);
            emitter.velocity = [
                emitter.velocity[0] * rate,
                emitter.velocity[1] * rate,
                emitter.velocity[2] * rate,
            ];
        }

        let mut scene = kerf_geom::acoustics::AcousticScene::new(&self.bvh, &self.normals);
        scene.tri_materials = (!self.materials.is_empty()).then_some(self.materials.as_slice());
        scene.tri_entity_ids = (!self.entity_ids.is_empty()).then_some(self.entity_ids.as_slice());
        scene.diffracting_edges =
            (!self.diffracting_edges.is_empty()).then_some(self.diffracting_edges.as_slice());
        scene.ground_y = self.ground_y;
        self.transfers.solve(&scene, &emitter, listener_hint)
    }
}
