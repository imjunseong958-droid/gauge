//! The triangles of a glTF file, for a mesh read from one (`gen=mesh file=`).
//!
//! What a guide wants of a model is its shape at rest and its own colors: the triangles of every
//! mesh its scene's nodes hold, each where its node puts it, each material's base color, the
//! picture a material lays over its part, and the colors its corners are given. And how it
//! moves: its animations of where its nodes are, and the skins by which a mesh bends with the
//! nodes that are its bones, so that it can be posed at any time of one ([`Read::posed`]). And
//! its cameras, each where its node is at any time of one ([`Read::seen_from`]). Morph targets are read as how far they take each corner, and not as how they turn the
//! way it faces. Lights in the file are not read, and of a material nothing but its base
//! color: how a thing shines is a model's to draw. A `.gltf` with its buffers and
//! pictures beside it or inside it, and a `.glb`, are read.
//!
//! glTF's x runs right, its y up, and its z toward the viewer. Kerf's y runs down and its z away,
//! so a model is turned half round about x, which keeps it the way round it was.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use kerf_draw::Affine3;
use kerf_geom::glb::{self, Component};
use kerf_geom::lie::Motor;
use kerf_model::{ClockMorphism, PastEnd};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::Value as Json;

use super::texture::{Texture, Wrap};

type Vector = [f64; 3];

/// Declarative skin/cage handle override applied to a matching skin joint before Dual-Quaternion
/// Skinning (`Spin(3) ⋉ R³`).
#[derive(Clone, Debug)]
pub(super) struct HandleOverride {
    /// Skin joint index (e.g. `"0"`) or exact/substring node name (e.g. `"handle_0_top"` / `"top"`).
    pub target: String,
    /// Local translation offset in glTF coordinates (`[dx, -dy, -dz] * (tall / height)`).
    pub delta_trans: Vector,
    /// Local rotation offset as a unit glTF quaternion `[x, y, z, w]` (conjugated from Kerf YXZ).
    pub delta_rot: [f64; 4],
}

/// 4D animation & deformation overrides evaluated on a glTF rig at one moment.
#[derive(Clone, Debug)]
pub(super) struct PoseControl {
    /// Active animation index and unclamped elapsed seconds.
    pub animation: Option<(usize, f64)>,
    /// What the animation does once clip time passes its recorded length: its limbs cycle or
    /// hold ([`PastEnd::within`]), and its root goes round, holds, or runs on
    /// ([`PastEnd::travel`]).
    pub past_end: PastEnd,
    /// Per-part / per-bone-group clock multipliers (`arms=0.5`, `legs=1.5`, `turn=0`, or node name).
    pub parts: Vec<(String, f64)>,
    /// Morph target weight overrides (`squash=0.8` or `0=0.5`), already scaled by `morph_weight`.
    pub morphs: Vec<(String, f64)>,
    /// Declarative skin/cage handle overrides applied to matching skin joints before DQS.
    pub handles: Vec<HandleOverride>,
}

/// Semantic skeleton group inferred from a glTF node's name (supports SMPL, CoMotion, Mixamo,
/// and standard humanoid/rig naming conventions).
fn bone_groups(name: &str) -> &'static [&'static str] {
    let lower = name.to_ascii_lowercase();
    let is_left = lower.contains("left")
        || lower.starts_with("l_")
        || lower.ends_with("_l")
        || lower.ends_with(".l")
        || lower.contains("_l_");
    let is_right = lower.contains("right")
        || lower.starts_with("r_")
        || lower.ends_with("_r")
        || lower.ends_with(".r")
        || lower.contains("_r_");
    if lower.contains("arm")
        || lower.contains("shoulder")
        || lower.contains("clavicle")
        || lower.contains("elbow")
        || lower.contains("wrist")
        || lower.contains("hand")
        || lower.contains("finger")
        || lower.contains("collar")
    {
        if is_left {
            return &["arm_l", "arms"];
        }
        if is_right {
            return &["arm_r", "arms"];
        }
        return &["arms"];
    }
    if lower.contains("leg")
        || lower.contains("thigh")
        || lower.contains("knee")
        || lower.contains("calf")
        || lower.contains("shin")
        || lower.contains("ankle")
        || lower.contains("foot")
        || lower.contains("toe")
        || lower.contains("hip")
        || lower.contains("pelvis")
    {
        return &["legs"];
    }
    if lower.contains("head") || lower.contains("neck") || lower.contains("jaw") {
        return &["head"];
    }
    if lower.contains("spine")
        || lower.contains("chest")
        || lower.contains("torso")
        || lower.contains("waist")
    {
        return &["torso"];
    }
    if lower.contains("root") {
        return &["root"];
    }
    &[]
}

/// Decompose a unit quaternion `[x, y, z, w]` (glTF Y-up) into `(yaw_radians, tilt_quat)` where
/// `q = q_yaw(yaw) * tilt_quat` (twist around Y followed by pitch/roll).
fn decompose_yaw_y(q: [f64; 4]) -> (f64, [f64; 4]) {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        .sqrt()
        .max(1e-300);
    let [x, y, z, w] = q.map(|v| v / len);
    // Twist around Y axis: project onto (0, y, 0, w).
    let tw_len = y.hypot(w);
    if tw_len < 1e-12 {
        return (0.0, [x, y, z, w]);
    }
    let (ty, tw) = (y / tw_len, w / tw_len);
    let yaw = 2.0 * ty.atan2(tw);
    // q_yaw^{-1} = [0, -ty, 0, tw]; tilt = q_yaw^{-1} * q.
    let tilt = quat_mul([0.0, -ty, 0.0, tw], [x, y, z, w]);
    (yaw, tilt)
}

fn quat_from_yaw_y(yaw: f64) -> [f64; 4] {
    let q = kerf_geom::lie::Quat::from_axis_angle([0.0, 1.0, 0.0], yaw);
    [q.x, q.y, q.z, q.w]
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let qa = kerf_geom::lie::Quat::new(a[3], a[0], a[1], a[2]);
    let qb = kerf_geom::lie::Quat::new(b[3], b[0], b[1], b[2]);
    let q = qa * qb;
    [q.x, q.y, q.z, q.w]
}

fn quat_rotate(q: [f64; 4], v: Vector) -> Vector {
    kerf_geom::lie::Quat::new(q[3], q[0], q[1], q[2]).rotate_vec(v)
}

fn quat_inv_rotate(q: [f64; 4], v: Vector) -> Vector {
    kerf_geom::lie::Quat::new(q[3], q[0], q[1], q[2])
        .inverse()
        .rotate_vec(v)
}

#[inline]
fn dot3(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// True when `a`'s linear part is a proper rigid rotation (`R ∈ SO(3)`, unit scale, no shear or
/// reflection), so the bone transform embeds cleanly into `Spin(3) ⋉ R³` for dual-quaternion
/// skinning without dropping non-uniform scale.
fn is_rigid_se3(a: &Affine3) -> bool {
    (dot3(a.x, a.x) - 1.0).abs() < 1e-3
        && (dot3(a.y, a.y) - 1.0).abs() < 1e-3
        && (dot3(a.z, a.z) - 1.0).abs() < 1e-3
        && dot3(a.x, a.y).abs() < 1e-3
        && dot3(a.y, a.z).abs() < 1e-3
        && dot3(a.z, a.x).abs() < 1e-3
        && dot3(a.x, cross3(a.y, a.z)) > 0.99
}

fn wrap_time(seconds: f64, length: f64, mode: PastEnd) -> f64 {
    if length <= 0.0 {
        return 0.0;
    }
    mode.within(seconds, length)
}

/// A file's triangles, in Kerf's axes and the file's own units.
pub(super) struct Read {
    pub points: Vec<Vector>,
    pub normals: Vec<Vector>,
    /// Where on its part's picture each corner is, as shares of it from its top left.
    pub uvs: Vec<[f32; 2]>,
    /// The color each corner is given, in linear light: white where it is given none.
    pub colors: Vec<[f32; 3]>,
    /// Per-corner linear alpha (`1.0` when `COLOR_0` is absent or `VEC3`). Empty if all vertices
    /// across the file are opaque (`1.0`).
    pub alphas: Vec<f32>,
    pub triangles: Vec<[u32; 3]>,
    pub parts: Vec<Part>,
    pub textures: Vec<Texture>,
    /// The ways the file says it moves.
    pub animations: Vec<Animation>,
    /// The cameras its nodes hold.
    pub cameras: Vec<Camera>,
    rig: Rig,
    /// Whether its surface closes round what it holds, once that has been asked.
    closed: std::sync::OnceLock<bool>,
    /// Cached rest-pose bounding box `(middle, size, tall)` computed once on demand.
    fit_bounds: std::sync::OnceLock<(Vector, Vector, f64)>,
    /// Packed mipmapped RGBA8 texture atlas for GPU albedo rasterization, built lazily once.
    gpu_textures: std::sync::OnceLock<std::sync::Arc<GpuTextureAtlas>>,
}

/// Immutable packed mipmapped texture atlas for one glTF file (`[meta_words..., texels...]`).
pub(in crate::draw) struct GpuTextureAtlas {
    /// Entry index of mip level 0 for each texture in `Read::textures`.
    pub first_levels: Vec<u32>,
    /// Number of `u32` words occupied by mip-level metadata at the start of `words`.
    pub meta_words: usize,
    /// Combined `[meta_shifted..., packed_rgba8_texels...]` ready for GPU upload.
    pub words: Vec<u32>,
    /// Monotonic non-zero cache key for GPU buffer reuse across frames.
    pub cache_key: u64,
}

static NEXT_ATLAS_KEY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Allocate a globally unique non-zero GPU texture atlas cache key.
pub(super) fn next_atlas_cache_key() -> u64 {
    NEXT_ATLAS_KEY.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl Read {
    /// Cached rest-pose bounding box `(middle, size, tall)` computed once on first use.
    pub(super) fn fit_bounds(&self) -> (Vector, Vector, f64) {
        *self.fit_bounds.get_or_init(|| {
            let (mut least, mut most) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for point in &self.points {
                for axis in 0..3 {
                    least[axis] = least[axis].min(point[axis]);
                    most[axis] = most[axis].max(point[axis]);
                }
            }
            let size = [0, 1, 2].map(|a| most[a] - least[a]);
            let tall = if size[1] > 1e-12 {
                size[1]
            } else {
                size[0].max(size[2]).max(1e-12)
            };
            let middle = [0, 1, 2].map(|a| (least[a] + most[a]) * 0.5);
            (middle, size, tall)
        })
    }

    /// Lazily build and cache this glTF file's packed GPU mipmap atlas.
    pub(super) fn gpu_textures(&self) -> &std::sync::Arc<GpuTextureAtlas> {
        self.gpu_textures.get_or_init(|| {
            let mut meta = Vec::new();
            let mut texels = Vec::new();
            let mut first_levels = Vec::with_capacity(self.textures.len());
            for tex in &self.textures {
                first_levels.push(tex.append_packed(&mut meta, &mut texels));
            }
            let meta_words = meta.len();
            for entry in meta.as_chunks_mut::<4>().0 {
                entry[0] = entry[0].saturating_add(meta_words as u32);
            }
            let mut words = Vec::with_capacity(meta_words + texels.len());
            words.extend_from_slice(&meta);
            words.extend_from_slice(&texels);
            let cache_key = if words.is_empty() {
                0
            } else {
                NEXT_ATLAS_KEY.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            };
            std::sync::Arc::new(GpuTextureAtlas {
                first_levels,
                meta_words,
                words,
                cache_key,
            })
        })
    }
}

/// Whether `triangles` close round what is in them: every edge between two different places
/// is one of two triangles. An edge is told by where its ends are, to a millionth of how
/// large the whole is, since a corner is told again for each way it faces and each part it
/// is a corner of. A triangle with no size has no edge, and nothing closes round nothing.
pub(super) fn closes(points: &[Vector], triangles: &[[u32; 3]]) -> bool {
    let (mut least, mut most) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for point in points {
        for axis in 0..3 {
            least[axis] = least[axis].min(point[axis]);
            most[axis] = most[axis].max(point[axis]);
        }
    }
    let large = (0..3)
        .map(|axis| most[axis] - least[axis])
        .fold(0.0, f64::max);
    if !(large > 0.0 && large.is_finite()) {
        return false;
    }
    let place = |corner: u32| {
        points.get(corner as usize).map(|point| {
            [0, 1, 2].map(|axis| ((point[axis] - least[axis]) / large * 1e6).round() as i64)
        })
    };
    let mut edges = Vec::with_capacity(triangles.len() * 3);
    for triangle in triangles {
        for side in 0..3 {
            let (Some(from), Some(to)) = (place(triangle[side]), place(triangle[(side + 1) % 3]))
            else {
                return false;
            };
            if from != to {
                edges.push((from.min(to), from.max(to)));
            }
        }
    }
    edges.sort_unstable();
    !edges.is_empty()
        && edges
            .chunk_by(|one, other| one == other)
            .all(|same| same.len() == 2)
}

/// A camera of a file: a node that holds one.
pub(super) struct Camera {
    /// What the file calls the camera, or its node: nothing where it calls neither anything.
    pub name: String,
    node: usize,
    /// How much it sees from the top of its picture to the bottom, in degrees: none for a
    /// camera with no perspective.
    pub fov: Option<f64>,
    /// How wide its picture is for its height, where the file says.
    pub aspect: Option<f64>,
}

/// Where a camera is and how it is turned, in Kerf's axes and the file's own units.
pub(super) struct Seen {
    pub eye: Vector,
    pub right: Vector,
    pub forward: Vector,
}

impl Read {
    /// Whether the file's surface closes round what it holds, so that a line that goes into
    /// it comes out of it again ([`closes`], of its corners at rest): a thing modelled whole
    /// does, and a sheet, a set rebuilt from a shot, or a thing left open underneath does
    /// not. How it moves opens and closes nothing, so it is found once.
    pub(super) fn closed(&self) -> bool {
        *self
            .closed
            .get_or_init(|| closes(&self.points, &self.triangles))
    }

    /// Where camera `which` is: at rest, or `seconds` into the animation numbered. A glTF camera
    /// looks along its node's z backward, with its node's y up.
    pub(super) fn seen_from(&self, which: usize, animation: Option<(usize, f64)>) -> Option<Seen> {
        let camera = self.cameras.get(which)?;
        let animation =
            animation.and_then(|(which, seconds)| Some((self.animations.get(which)?, seconds)));
        let place = *self.rig.places(animation).get(camera.node)?;
        // A node's size is not its camera's: only where its axes point.
        let axis = |way: Vector, sign: f64| {
            let length = (way[0] * way[0] + way[1] * way[1] + way[2] * way[2])
                .sqrt()
                .max(1e-300);
            [
                sign * way[0] / length,
                -sign * way[1] / length,
                -sign * way[2] / length,
            ]
        };
        Some(Seen {
            eye: [place.t[0], -place.t[1], -place.t[2]],
            right: axis(place.x, 1.0),
            forward: axis(place.z, -1.0),
        })
    }

    /// Where every corner is and the way it faces, in Kerf's axes and the file's own units:
    /// at rest, or `seconds` into the animation numbered.
    pub(super) fn posed(&self, animation: Option<(usize, f64)>) -> (Vec<Vector>, Vec<Vector>) {
        self.posed_controlled(&PoseControl {
            animation,
            past_end: PastEnd::Held,
            parts: Vec::new(),
            morphs: Vec::new(),
            handles: Vec::new(),
        })
    }

    /// Evaluate the mesh under full 4D [`PoseControl`]: per-part animation clocks with $SE(3)$
    /// mechanical-connection root lifting, kinematic extrapolation / rest deceleration past end,
    /// declarative skin/cage handle overrides, and morph target weight overrides.
    pub(super) fn posed_controlled(&self, ctrl: &PoseControl) -> (Vec<Vector>, Vec<Vector>) {
        let rig = &self.rig;
        let animation = ctrl
            .animation
            .and_then(|(which, seconds)| Some((self.animations.get(which)?, seconds)));
        let places = rig.places_controlled(animation, ctrl.past_end, &ctrl.parts, &ctrl.handles);
        let mut points = Vec::with_capacity(rig.points.len());
        let mut normals = Vec::with_capacity(rig.points.len());
        for run in &rig.runs {
            let whole = Placed::by(places[run.node]);
            // A bone moves a corner from where the bone was when the mesh was bound to it.
            let bones: Option<Vec<(Affine3, Placed)>> = run.skin.map(|skin| {
                let skin = &rig.skins[skin];
                skin.joints
                    .iter()
                    .zip(&skin.inverse)
                    .map(|(joint, inverse)| {
                        let affine = match places.get(*joint) {
                            Some(place) => then(place, inverse),
                            None => Affine3::IDENTITY,
                        };
                        (affine, Placed::by(affine))
                    })
                    .collect()
            });
            // When every joint in this skin is a proper rigid transform in SE(3), lift to unit
            // dual quaternions in `Spin(3) ⋉ R³` (Kavan et al., *Geometric Skinning with
            // Approximate Dual Quaternion Blending*, TOG 2008) so multi-bone vertices blend
            // volume-preservingly with zero per-vertex 3×3 matrix inversion; fall back to exact
            // affine LBS otherwise.
            let bone_motors: Option<Vec<Motor>> = bones.as_ref().and_then(|bones| {
                bones
                    .iter()
                    .all(|(affine, _)| is_rigid_se3(affine))
                    .then(|| {
                        bones
                            .iter()
                            .map(|(a, _)| Motor::from_affine3_unchecked(a))
                            .collect()
                    })
            });
            // How much of each morph target it has: as the animation says, or at rest, then
            // overridden by explicit `morphs=` weights (matched by name or numeric index).
            let mut weights = animation
                .and_then(|(animation, seconds)| {
                    let t = wrap_time(seconds, animation.length, ctrl.past_end);
                    let told = animation.morphs.iter().find(|told| told.node == run.node)?;
                    Some(told.at(t))
                })
                .unwrap_or_else(|| run.weights.clone());
            if weights.len() < run.morphs.len() {
                weights.resize(run.morphs.len(), 0.0);
            }
            for (target_key, weight_val) in &ctrl.morphs {
                if let Ok(idx) = target_key.parse::<usize>() {
                    if idx < weights.len() {
                        weights[idx] = *weight_val;
                    }
                } else {
                    let needle = target_key.to_ascii_lowercase();
                    for (idx, name) in run.target_names.iter().enumerate() {
                        if idx < weights.len() && name.to_ascii_lowercase() == needle {
                            weights[idx] = *weight_val;
                        }
                    }
                }
            }
            let mut active_morphs: Vec<(Option<&[Vector]>, f64)> = Vec::new();
            for (morph, &weight) in run.morphs.iter().zip(&weights) {
                if weight == 0.0 {
                    continue;
                }
                match (morph, active_morphs.last_mut()) {
                    // Targets that move nothing add only zeros (`0 * weight`: +0, -0, or NaN
                    // where the weight is not finite), and zeros in a row add as their sum
                    // does: one stands for them all, so that many cost no more than one.
                    (None, Some((None, last))) => {
                        let zero = 0.0 * *last + 0.0 * weight;
                        *last = if zero.is_nan() {
                            f64::NAN
                        } else {
                            zero.signum()
                        };
                    }
                    _ => active_morphs.push((morph.as_deref(), weight)),
                }
            }
            let eval_corner = |corner: usize| -> (Vector, Vector) {
                let mut at = rig.points[corner];
                let point = corner - run.corners.0;
                let point = run
                    .points_of
                    .as_ref()
                    .map_or(point, |points| points[point] as usize);
                for &(morph, weight) in &active_morphs {
                    // A target that moves nothing adds its zeros all the same, as one read.
                    let by = morph.map_or([0.0; 3], |morph| morph[point]);
                    at = [0, 1, 2].map(|axis| at[axis] + by[axis] * weight);
                }
                let nrm = rig.normals[corner];
                let Some(bones) = &bones else {
                    return (whole.point(at), whole.facing(nrm));
                };
                let (joints, bw) = rig.bones[corner];
                // Fast path: normalized single-bone vertex reuses the precomputed joint cofactor.
                if bw[1] == 0.0
                    && bw[2] == 0.0
                    && bw[3] == 0.0
                    && (bw[0] - 1.0).abs() <= 1e-6
                    && let Some(&(_, bone_placed)) = bones.get(joints[0] as usize)
                {
                    return (bone_placed.point(at), bone_placed.facing(nrm));
                }
                if let Some(motors) = &bone_motors {
                    let mut sum = Motor::ZERO;
                    // The first bone with any weight says which hemisphere the rest are summed
                    // in: one on the far side of it goes in as its antipode, the same motion.
                    let mut pivot: Option<&Motor> = None;
                    let mut all = 0.0;
                    for (joint, weight) in joints.iter().zip(bw) {
                        if weight == 0.0 {
                            continue;
                        }
                        let Some(motor) = motors.get(*joint as usize) else {
                            continue;
                        };
                        let w = f64::from(weight);
                        let sign = match pivot {
                            Some(first) if first.rotor_dot(motor) < 0.0 => -1.0,
                            Some(_) => 1.0,
                            None => {
                                pivot = Some(motor);
                                1.0
                            }
                        };
                        all += w;
                        sum.add_scaled(motor, w * sign);
                    }
                    if all > 1e-9 {
                        // Weights that leave no motion to speak of leave the corner where the
                        // file has it.
                        let (at, nrm) = sum.blend_apply(at, nrm).unwrap_or((at, nrm));
                        // Apply the same glTF (Y-up, Z-toward) -> Kerf (Y-down, Z-away) 180°
                        // X-turn as `Placed`.
                        return ([at[0], -at[1], -at[2]], [nrm[0], -nrm[1], -nrm[2]]);
                    }
                    return (whole.point(at), whole.facing(nrm));
                }
                let mut sum = [[0.0; 3]; 4];
                let mut all = 0.0;
                for (joint, weight) in joints.iter().zip(bw) {
                    if weight == 0.0 {
                        continue;
                    }
                    let Some(&(bone, _)) = bones.get(*joint as usize) else {
                        continue;
                    };
                    let weight = f64::from(weight);
                    all += weight;
                    let bone = [bone.x, bone.y, bone.z, bone.t];
                    for (s, b) in sum.iter_mut().flatten().zip(bone.iter().flatten()) {
                        *s += b * weight;
                    }
                }
                let [x, y, z, t] = sum;
                let placed = if all > 1e-9 {
                    Placed::by(Affine3 { x, y, z, t })
                } else {
                    whole
                };
                (placed.point(at), placed.facing(nrm))
            };
            let count = run.corners.1.saturating_sub(run.corners.0);
            if count >= 2_048 {
                let out: Vec<(Vector, Vector)> = (run.corners.0..run.corners.1)
                    .into_par_iter()
                    .map(eval_corner)
                    .collect();
                for (pt, nrm) in out {
                    points.push(pt);
                    normals.push(nrm);
                }
            } else {
                for corner in run.corners.0..run.corners.1 {
                    let (pt, nrm) = eval_corner(corner);
                    points.push(pt);
                    normals.push(nrm);
                }
            }
            if run.flat {
                for three in &self.triangles[run.triangles.0..run.triangles.1] {
                    let [a, b, c] = three.map(|corner| points[corner as usize]);
                    let (ab, ac) = (
                        [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                        [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
                    );
                    let across = [
                        ab[1] * ac[2] - ab[2] * ac[1],
                        ab[2] * ac[0] - ab[0] * ac[2],
                        ab[0] * ac[1] - ab[1] * ac[0],
                    ];
                    let length =
                        (across[0] * across[0] + across[1] * across[1] + across[2] * across[2])
                            .sqrt()
                            .max(1e-300);
                    for corner in three {
                        normals[*corner as usize] = across.map(|value| value / length);
                    }
                }
            }
        }
        (points, normals)
    }

    /// Each joint of its skins once, as [`Self::posed_controlled`] has its node under `ctrl`
    /// (at rest with none): its number in its skin, which a `handles=` entry may name it by,
    /// what the file calls its node, where its node's origin is, and how far one more of an
    /// entry's `dx`, of its `dy`, and of its `dz` takes it, in the file's own units. Those are
    /// in Kerf's axes and the file's units, as `points` are. A handle moves a node within the
    /// node it is under, so each way is that node's own.
    pub(super) fn joints_controlled(
        &self,
        ctrl: Option<&PoseControl>,
    ) -> Vec<(usize, String, Vector, [Vector; 3])> {
        let rig = &self.rig;
        let places = match ctrl {
            Some(ctrl) => {
                let animation = ctrl
                    .animation
                    .and_then(|(which, seconds)| Some((self.animations.get(which)?, seconds)));
                rig.places_controlled(animation, ctrl.past_end, &ctrl.parts, &ctrl.handles)
            }
            None => rig.places(None),
        };
        // glTF's y is up and its z toward the viewer.
        let turned = |of: Vector| [of[0], -of[1], -of[2]];
        let mut listed = vec![false; rig.nodes.len()];
        let mut joints = Vec::new();
        for skin in &rig.skins {
            for (index, &node) in skin.joints.iter().enumerate() {
                let Some(place) = places.get(node) else {
                    continue;
                };
                if std::mem::replace(&mut listed[node], true) {
                    continue;
                }
                let under = rig.nodes[node]
                    .parent
                    .and_then(|parent| places.get(parent))
                    .copied()
                    .unwrap_or(Affine3::IDENTITY);
                // An entry's `dy` and `dz` are Kerf's, the other way to the file's.
                let ways = [
                    turned(under.x),
                    turned(under.y.map(|along| -along)),
                    turned(under.z.map(|along| -along)),
                ];
                joints.push((index, rig.nodes[node].name.clone(), turned(place.t), ways));
            }
        }
        joints
    }

    /// Named skeleton joints (or animated nodes) exposed for `parts=` retiming and inspection.
    pub(super) fn bones(&self) -> Vec<String> {
        let mut indices: Vec<usize> = self
            .rig
            .skins
            .iter()
            .flat_map(|skin| skin.joints.iter().copied())
            .collect();
        if indices.is_empty() {
            indices = self
                .animations
                .iter()
                .flat_map(|anim| anim.channels.iter().map(|c| c.node))
                .collect();
        }
        indices.sort_unstable();
        indices.dedup();
        indices
            .into_iter()
            .filter_map(|idx| self.rig.nodes.get(idx))
            .filter(|node| !node.name.is_empty())
            .map(|node| node.name.clone())
            .collect()
    }

    /// Morph target names (or numeric indices where unnamed) across all primitives.
    pub(super) fn morph_targets(&self) -> Vec<String> {
        let mut names = Vec::new();
        for run in &self.rig.runs {
            for idx in 0..run.morphs.len() {
                let label = run
                    .target_names
                    .get(idx)
                    .filter(|name| !name.is_empty())
                    .cloned()
                    .unwrap_or_else(|| idx.to_string());
                if !names.contains(&label) {
                    names.push(label);
                }
            }
        }
        names
    }

    /// Check skeletal animation health: bone-length constancy and joint acceleration smoothness
    /// across `animation` (defaults to animation 0 if present).
    pub(super) fn motion_health(&self, which: Option<usize>) -> Option<crate::MotionHealth> {
        let anim_idx = which.or((!self.animations.is_empty()).then_some(0))?;
        let anim = self.animations.get(anim_idx)?;
        if anim.length <= 1e-6 || anim.channels.is_empty() {
            return None;
        }
        // Collect bone edges (parent -> child) among skin joints or animated hierarchy.
        let mut joints: Vec<usize> = self
            .rig
            .skins
            .iter()
            .flat_map(|skin| skin.joints.iter().copied())
            .collect();
        if joints.is_empty() {
            joints = anim.channels.iter().map(|c| c.node).collect();
        }
        joints.sort_unstable();
        joints.dedup();
        let edges: Vec<(usize, usize)> = joints
            .iter()
            .filter_map(|&child| {
                let parent = self.rig.nodes.get(child)?.parent?;
                Some((parent, child))
            })
            .collect();
        let samples = 25usize;
        let dt = anim.length / (samples - 1) as f64;
        let sampled_places: Vec<Vec<Affine3>> = (0..samples)
            .map(|k| {
                let t = anim.length * (k as f64) / (samples - 1) as f64;
                self.rig.places(Some((anim, t)))
            })
            .collect();
        // Bone-length constancy across all frames.
        let mut max_drift_pct = 0.0f64;
        let mut bones_checked = 0usize;
        for &(parent, child) in &edges {
            let mut min_len = f64::INFINITY;
            let mut max_len = 0.0f64;
            for frame in &sampled_places {
                let a = frame[parent].t;
                let b = frame[child].t;
                let len =
                    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt();
                min_len = min_len.min(len);
                max_len = max_len.max(len);
            }
            if max_len > 1e-6 {
                bones_checked += 1;
                let drift = ((max_len - min_len) / max_len) * 100.0;
                max_drift_pct = max_drift_pct.max(drift);
            }
        }
        // Joint acceleration smoothness via second differences.
        let inv_dt2 = 1.0 / (dt * dt).max(1e-12);
        let mut sum_sq = 0.0f64;
        let mut max_accel = 0.0f64;
        let mut accel_count = 0usize;
        for &node in &joints {
            for k in 1..(samples - 1) {
                let p0 = sampled_places[k - 1][node].t;
                let p1 = sampled_places[k][node].t;
                let p2 = sampled_places[k + 1][node].t;
                let ax = (p2[0] - 2.0 * p1[0] + p0[0]) * inv_dt2;
                let ay = (p2[1] - 2.0 * p1[1] + p0[1]) * inv_dt2;
                let az = (p2[2] - 2.0 * p1[2] + p0[2]) * inv_dt2;
                let norm = (ax * ax + ay * ay + az * az).sqrt();
                sum_sq += norm * norm;
                max_accel = max_accel.max(norm);
                accel_count += 1;
            }
        }
        let rms_accel = if accel_count > 0 {
            (sum_sq / accel_count as f64).sqrt()
        } else {
            0.0
        };
        Some(crate::MotionHealth {
            max_bone_length_drift_pct: (max_drift_pct * 1000.0).round() / 1000.0,
            rms_joint_accel: (rms_accel * 1000.0).round() / 1000.0,
            max_joint_accel: (max_accel * 1000.0).round() / 1000.0,
            bones_checked,
        })
    }
}

/// One of a file's animations.
pub(super) struct Animation {
    /// What the file calls it: nothing where it calls it nothing.
    pub name: String,
    /// How long it is, in seconds: when the last of its keys is.
    pub length: f64,
    channels: Vec<Channel>,
    /// What it says of the morph targets of nodes' meshes.
    morphs: Vec<Weighed>,
}

/// What an animation says of how much of each morph target a node's mesh has, over time.
struct Weighed {
    node: usize,
    how: How,
    /// How many targets a value is of.
    across: usize,
    times: Vec<f64>,
    values: Vec<f64>,
}

impl Weighed {
    /// The weights `seconds` in: the first before its first key, and the last after its
    /// last. With curves it goes straight from key to key, which the keys are still on.
    fn at(&self, seconds: f64) -> Vec<f64> {
        let each = self.across * if self.how == How::Cubic { 3 } else { 1 };
        let value = |key: usize| {
            let from = key * each
                + if self.how == How::Cubic {
                    self.across
                } else {
                    0
                };
            &self.values[from..from + self.across]
        };
        let after = self.times.partition_point(|time| *time <= seconds);
        if after == 0 {
            return value(0).to_vec();
        }
        if after == self.times.len() {
            return value(after - 1).to_vec();
        }
        if self.how == How::Step {
            return value(after - 1).to_vec();
        }
        let (from, to) = (self.times[after - 1], self.times[after]);
        let share = (seconds - from) / (to - from).max(1e-12);
        value(after - 1)
            .iter()
            .zip(value(after))
            .map(|(a, b)| a + (b - a) * share)
            .collect()
    }
}

/// What an animation says of one node over time.
struct Channel {
    node: usize,
    what: What,
    how: How,
    /// How many numbers a value is.
    across: usize,
    times: Vec<f64>,
    values: Vec<f64>,
}

#[derive(Clone, Copy, PartialEq)]
enum What {
    Moved,
    Turned,
    Sized,
}

/// How an animation goes from one key to the next, as glTF names it: straight, where it names
/// no other way.
#[derive(Clone, Copy, Default, PartialEq, Deserialize)]
enum How {
    #[serde(rename = "STEP")]
    Step,
    #[default]
    #[serde(rename = "LINEAR")]
    Linear,
    #[serde(rename = "CUBICSPLINE")]
    Cubic,
}

impl Channel {
    /// Its value `seconds` in: the first before its first key, and the last after its last.
    fn at(&self, seconds: f64) -> [f64; 4] {
        let each = self.across * if self.how == How::Cubic { 3 } else { 1 };
        // A key's value: with curves, it is between the way in and the way out.
        let part = |key: usize, which: usize| {
            let from = key * each + which * self.across;
            let mut out = [0.0; 4];
            out[..self.across].copy_from_slice(&self.values[from..from + self.across]);
            out
        };
        let value = |key: usize| part(key, usize::from(self.how == How::Cubic));
        let after = self.times.partition_point(|time| *time <= seconds);
        if after == 0 {
            return value(0);
        }
        if after == self.times.len() {
            return value(after - 1);
        }
        let (from, to) = (self.times[after - 1], self.times[after]);
        let share = (seconds - from) / (to - from).max(1e-12);
        let (a, b) = (value(after - 1), value(after));
        let mut out = match self.how {
            How::Step => a,
            How::Linear if self.what == What::Turned => turned_between(a, b, share),
            How::Linear => [0, 1, 2, 3].map(|k| a[k] + (b[k] - a[k]) * share),
            How::Cubic => {
                let (out_of, into) = (part(after - 1, 2), part(after, 0));
                let (t, long) = (share, to - from);
                let (t2, t3) = (t * t, t * t * t);
                [0, 1, 2, 3].map(|k| {
                    (2.0 * t3 - 3.0 * t2 + 1.0) * a[k]
                        + (t3 - 2.0 * t2 + t) * long * out_of[k]
                        + (-2.0 * t3 + 3.0 * t2) * b[k]
                        + (t3 - t2) * long * into[k]
                })
            }
        };
        if self.what == What::Turned {
            let length = out.iter().map(|value| value * value).sum::<f64>().sqrt();
            out = out.map(|value| value / length.max(1e-300));
        }
        out
    }
}

/// The turn `share` of the way from `a` to `b`, the short way round and at an even speed.
fn turned_between(a: [f64; 4], mut b: [f64; 4], share: f64) -> [f64; 4] {
    let mut alike: f64 = a.iter().zip(&b).map(|(a, b)| a * b).sum();
    if alike < 0.0 {
        (b, alike) = (b.map(|value| -value), -alike);
    }
    // Nearly one turn: the straight way between them is as good, and divides by nothing.
    if alike > 0.9995 {
        return [0, 1, 2, 3].map(|k| a[k] + (b[k] - a[k]) * share);
    }
    let angle = alike.acos();
    let (from, to) = (
        ((1.0 - share) * angle).sin() / angle.sin(),
        (share * angle).sin() / angle.sin(),
    );
    [0, 1, 2, 3].map(|k| a[k] * from + b[k] * to)
}

/// A node's own place as what it is moved, turned, and sized by.
#[derive(Clone, Copy)]
struct Told {
    moved: Vector,
    turned: [f64; 4],
    sized: Vector,
}

impl Told {
    fn of(node: &json::Node) -> Self {
        Self {
            moved: node.translation.unwrap_or([0.0; 3]),
            turned: node.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]),
            sized: node.scale.unwrap_or([1.0; 3]),
        }
    }

    fn place(&self) -> Affine3 {
        let (t, s) = (self.moved, self.sized);
        let length = self
            .turned
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt()
            .max(1e-300);
        let [x, y, z, w] = self.turned.map(|value| value / length);
        let turn = [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ];
        let axis = |column: usize| [0, 1, 2].map(|row| turn[row][column] * s[column]);
        Affine3 {
            x: axis(0),
            y: axis(1),
            z: axis(2),
            t,
        }
    }
}

struct Node {
    name: String,
    /// The node it is under.
    parent: Option<usize>,
    /// Its place where the file gives it whole, which no animation moves.
    matrix: Option<Affine3>,
    told: Told,
}

/// Which bones move a corner, and how much each.
type Bones = ([u16; 4], [f32; 4]);

/// A run of corners that one thing places: a primitive of one node's mesh.
struct Run {
    /// Its corners and its triangles: the first, and the one after the last.
    corners: (usize, usize),
    triangles: (usize, usize),
    node: usize,
    /// The skin whose bones move it, in place of its node.
    skin: Option<usize>,
    /// Whether the file told no way its corners face, so that each triangle is flat.
    flat: bool,
    /// Its morph targets: for each, how far it takes each of its primitive's points from
    /// where it is, at a weight of 1, or none where it takes them nowhere: shared by every
    /// run of one primitive, and by every primitive whose targets read the same numbers.
    morphs: Arc<Targets>,
    /// For a flat run, the point of its primitive at each of its corners, where its targets
    /// say how far they take it; a run that is not flat has its points as its corners.
    points_of: Option<Arc<[u32]>>,
    /// How much of each target it has at rest.
    weights: Vec<f64>,
    /// Optional names for each morph target (from glTF `mesh.extras.targetNames`).
    target_names: Vec<String>,
}

struct Skin {
    /// The nodes that are its bones.
    joints: Vec<usize>,
    /// For each bone, the way back from where the mesh was bound to it.
    inverse: Vec<Affine3>,
}

/// What places a file's corners: its nodes, and the corners as their meshes have them.
struct Rig {
    nodes: Vec<Node>,
    /// Every node, each after the one it is under.
    order: Vec<usize>,
    /// Each corner in its mesh's own space, in the file's axes.
    points: Vec<Vector>,
    normals: Vec<Vector>,
    bones: Vec<Bones>,
    runs: Vec<Run>,
    skins: Vec<Skin>,
}

impl Rig {
    /// Where each node is in the file's world: at rest, or with an animation some seconds in.
    fn places(&self, animation: Option<(&Animation, f64)>) -> Vec<Affine3> {
        self.places_controlled(animation, PastEnd::Held, &[], &[])
    }

    /// Evaluate all node world transforms under per-part time-warping, $SE(3)$ mechanical-
    /// connection root lifting, kinematic extrapolation / deceleration past animation end, and
    /// declarative skin/cage handle overrides (applied directly to matching joint local transforms
    /// before Dual-Quaternion Skinning).
    fn places_controlled(
        &self,
        animation: Option<(&Animation, f64)>,
        past_end: PastEnd,
        parts: &[(String, f64)],
        handles: &[HandleOverride],
    ) -> Vec<Affine3> {
        let mut told: Vec<Told> = self.nodes.iter().map(|node| node.told).collect();
        let mut moved = vec![false; told.len()];
        if let Some((animation, raw_seconds)) = animation {
            let len = animation.length;
            let find_part = |key: &str| -> Option<f64> {
                parts
                    .iter()
                    .rev()
                    .find(|(k, _)| k.eq_ignore_ascii_case(key))
                    .map(|(_, s)| *s)
            };
            let speed_for_node = |node_idx: usize| -> f64 {
                if parts.is_empty() {
                    return 1.0;
                }
                let name = &self.nodes[node_idx].name;
                let lower = name.to_ascii_lowercase();
                // 1. Direct node-name match takes precedence.
                if let Some((_, s)) = parts
                    .iter()
                    .rev()
                    .find(|(k, _)| !k.is_empty() && lower == k.to_ascii_lowercase())
                {
                    return *s;
                }
                // 2. Semantic skeleton group match (`arm_l`, `arm_r`, `arms`, `legs`, `torso`, `head`, `root`).
                for &group in bone_groups(name) {
                    if let Some(s) = find_part(group) {
                        return s;
                    }
                }
                // 3. Substring match for custom rigs (`wheel`, `wing`, `neck`, etc.).
                for (k, s) in parts.iter().rev() {
                    let kl = k.to_ascii_lowercase();
                    if !matches!(
                        kl.as_str(),
                        "legs" | "arms" | "arm_l" | "arm_r" | "torso" | "head" | "turn" | "root"
                    ) && !kl.is_empty()
                        && lower.contains(&kl)
                    {
                        return *s;
                    }
                }
                1.0
            };

            // Identify the primary root-translating node (pelvis/hips/root with a translation channel).
            let root_node = animation
                .channels
                .iter()
                .filter(|c| c.what == What::Moved)
                .min_by_key(|c| {
                    let name = self.nodes[c.node].name.to_ascii_lowercase();
                    let priority =
                        if name.contains("root") || name.contains("pelvis") || name.contains("hip")
                        {
                            0usize
                        } else {
                            1usize
                        };
                    // Prefer topmost node in hierarchy order.
                    let depth = self
                        .order
                        .iter()
                        .position(|&idx| idx == c.node)
                        .unwrap_or(usize::MAX);
                    (priority, depth)
                })
                .map(|c| c.node);

            let leg_speed = find_part("legs")
                .or_else(|| find_part("root"))
                .unwrap_or(1.0);
            let turn_speed = find_part("turn").unwrap_or(leg_speed);

            // Sample every channel using its node's clock.
            for channel in &animation.channels {
                if Some(channel.node) == root_node
                    && matches!(channel.what, What::Moved | What::Turned)
                {
                    // Handled below via SE(3) mechanical connection + extrapolation.
                    continue;
                }
                // The clip's clock on to the part's own.
                let part = ClockMorphism::scaled(speed_for_node(channel.node));
                let t_node = wrap_time(part.apply_seconds(raw_seconds), len, past_end);
                let value = channel.at(t_node);
                let three = [value[0], value[1], value[2]];
                moved[channel.node] = true;
                match channel.what {
                    What::Moved => told[channel.node].moved = three,
                    What::Turned => told[channel.node].turned = value,
                    What::Sized => told[channel.node].sized = three,
                }
            }

            // Principal Fiber Bundle Mechanical Connection on SE(3) for root translation & rotation.
            if let Some(root) = root_node {
                let pos_ch = animation
                    .channels
                    .iter()
                    .find(|c| c.node == root && c.what == What::Moved);
                let rot_ch = animation
                    .channels
                    .iter()
                    .find(|c| c.node == root && c.what == What::Turned);
                let base_rot = self.nodes[root].told.turned;
                let base_pos = self.nodes[root].told.moved;
                let sample_pos = |t: f64| -> Vector {
                    pos_ch.map_or(base_pos, |c| {
                        let v = c.at(t);
                        [v[0], v[1], v[2]]
                    })
                };
                let sample_rot = |t: f64| -> [f64; 4] { rot_ch.map_or(base_rot, |c| c.at(t)) };

                // The root walks on the legs' clock and turns on its own: how far each has
                // travelled, and how far past the end the walk runs on.
                let u_raw = ClockMorphism::scaled(leg_speed).apply_seconds(raw_seconds);
                let w_raw = ClockMorphism::scaled(turn_speed).apply_seconds(raw_seconds);
                let (u_clamped, extra_dt) = past_end.travel(u_raw, len);
                let (w_clamped, _) = past_end.travel(w_raw, len);

                // Compute root pose up to `u_clamped` via mechanical connection integration when
                // `turn_speed != leg_speed` (keeps body-frame foot push aligned with new heading!).
                let (mut p_eff, mut q_eff) =
                    if (turn_speed - leg_speed).abs() <= 1e-9 || rot_ch.is_none() {
                        let p = sample_pos(u_clamped);
                        let q = if let Some(rc) = rot_ch {
                            let (yaw_w, _) = decompose_yaw_y(rc.at(w_clamped));
                            let (_, tilt_u) = decompose_yaw_y(rc.at(u_clamped));
                            quat_mul(quat_from_yaw_y(yaw_w), tilt_u)
                        } else {
                            base_rot
                        };
                        (p, q)
                    } else {
                        let steps = ((u_clamped.abs() * 60.0).ceil() as usize).clamp(16, 256);
                        let mut acc = sample_pos(0.0);
                        let mut p_prev = acc;
                        for step in 1..=steps {
                            let f0 = (step - 1) as f64 / steps as f64;
                            let f1 = step as f64 / steps as f64;
                            let f_mid = 0.5 * (f0 + f1);
                            let p_next = sample_pos(u_clamped * f1);
                            let dp_world = [
                                p_next[0] - p_prev[0],
                                p_next[1] - p_prev[1],
                                p_next[2] - p_prev[2],
                            ];
                            let q_orig = sample_rot(u_clamped * f_mid);
                            let dp_body = quat_inv_rotate(q_orig, dp_world);
                            let (yaw_w, _) = decompose_yaw_y(sample_rot(w_clamped * f_mid));
                            let (_, tilt_u) = decompose_yaw_y(q_orig);
                            let q_mid_eff = quat_mul(quat_from_yaw_y(yaw_w), tilt_u);
                            let dp_eff = quat_rotate(q_mid_eff, dp_body);
                            acc = [acc[0] + dp_eff[0], acc[1] + dp_eff[1], acc[2] + dp_eff[2]];
                            p_prev = p_next;
                        }
                        let (yaw_w, _) = decompose_yaw_y(sample_rot(w_clamped));
                        let (_, tilt_u) = decompose_yaw_y(sample_rot(u_clamped));
                        (acc, quat_mul(quat_from_yaw_y(yaw_w), tilt_u))
                    };

                // Kinematic extrapolation or exponential deceleration past `animation.length`.
                if extra_dt > 0.0 && len > 1e-6 {
                    let delta = (0.15f64).min(len * 0.25).max(1e-4);
                    let p_a = sample_pos((len - delta).max(0.0));
                    let p_b = sample_pos(len);
                    let actual_dt = (len - (len - delta).max(0.0)).max(1e-6);
                    let v_world_end = [
                        (p_b[0] - p_a[0]) / actual_dt,
                        (p_b[1] - p_a[1]) / actual_dt,
                        (p_b[2] - p_a[2]) / actual_dt,
                    ];
                    let q_end_orig = sample_rot(len);
                    let v_body_end = quat_inv_rotate(q_end_orig, v_world_end);
                    let v_eff_start = quat_rotate(q_eff, v_body_end);

                    // Trailing yaw rate (scaled by turn_speed / leg_speed ratio).
                    let (yaw_a, _) = decompose_yaw_y(sample_rot((len - delta).max(0.0)));
                    let (yaw_b, _) = decompose_yaw_y(q_end_orig);
                    let mut dyaw = yaw_b - yaw_a;
                    if dyaw > std::f64::consts::PI {
                        dyaw -= std::f64::consts::TAU;
                    } else if dyaw < -std::f64::consts::PI {
                        dyaw += std::f64::consts::TAU;
                    }
                    let yaw_ratio = if leg_speed.abs() > 1e-9 {
                        turn_speed / leg_speed
                    } else {
                        0.0
                    };
                    let omega_y = (dyaw / actual_dt) * yaw_ratio;

                    match past_end {
                        PastEnd::Extrapolate => {
                            // Exact SE(2) arc integration along constant body-frame velocity & yaw rate.
                            let total_yaw = omega_y * extra_dt;
                            if total_yaw.abs() < 1e-4 {
                                p_eff = [
                                    p_eff[0] + v_eff_start[0] * extra_dt,
                                    p_eff[1] + v_eff_start[1] * extra_dt,
                                    p_eff[2] + v_eff_start[2] * extra_dt,
                                ];
                            } else {
                                // Integrate rotating horizontal velocity [vx, vz] by omega_y around +Y:
                                // R_y(theta) * [vx, 0, vz] = [vx cos + vz sin, 0, -vx sin + vz cos]
                                let s = total_yaw.sin();
                                let c = total_yaw.cos();
                                let vx = v_eff_start[0];
                                let vz = v_eff_start[2];
                                let dx = (vx * s + vz * (1.0 - c)) / omega_y;
                                let dz = (-vx * (1.0 - c) + vz * s) / omega_y;
                                p_eff = [
                                    p_eff[0] + dx,
                                    p_eff[1] + v_eff_start[1] * extra_dt,
                                    p_eff[2] + dz,
                                ];
                                q_eff = quat_mul(quat_from_yaw_y(total_yaw), q_eff);
                            }
                        }
                        PastEnd::Rest => {
                            // Smooth exponential deceleration (tau = 0.25 s) to a full stop.
                            let tau = 0.25f64;
                            let eff_time = tau * (1.0 - (-extra_dt / tau).exp());
                            p_eff = [
                                p_eff[0] + v_eff_start[0] * eff_time,
                                p_eff[1] + v_eff_start[1] * eff_time,
                                p_eff[2] + v_eff_start[2] * eff_time,
                            ];
                            if omega_y.abs() > 1e-5 {
                                q_eff = quat_mul(quat_from_yaw_y(omega_y * eff_time), q_eff);
                            }
                        }
                        PastEnd::Again | PastEnd::Held => {}
                    }
                }

                if pos_ch.is_some() {
                    told[root].moved = p_eff;
                    moved[root] = true;
                }
                if rot_ch.is_some() {
                    told[root].turned = q_eff;
                    moved[root] = true;
                }
            }
        }
        // Apply declarative `handles=` overrides to matching skin joint local transforms before
        // hierarchy composition and Dual-Quaternion Skinning.
        let mut matrix_override: Vec<Option<Affine3>> = Vec::new();
        if !handles.is_empty() {
            let candidates: Vec<(usize, usize)> = if self.skins.is_empty() {
                (0..self.nodes.len()).map(|i| (i, i)).collect()
            } else {
                self.skins
                    .iter()
                    .flat_map(|skin| {
                        skin.joints
                            .iter()
                            .enumerate()
                            .filter(|&(_, &node_idx)| node_idx < self.nodes.len())
                            .map(|(joint_idx, &node_idx)| (joint_idx, node_idx))
                    })
                    .collect()
            };
            let mut matched: Vec<usize> = Vec::new();
            for handle in handles {
                matched.clear();
                if let Ok(idx) = handle.target.parse::<usize>() {
                    for &(joint_idx, node_idx) in &candidates {
                        if joint_idx == idx {
                            matched.push(node_idx);
                        }
                    }
                } else {
                    let needle = handle.target.to_ascii_lowercase();
                    for &(_, node_idx) in &candidates {
                        if self.nodes[node_idx].name.eq_ignore_ascii_case(&needle) {
                            matched.push(node_idx);
                        }
                    }
                    if matched.is_empty() && !needle.is_empty() {
                        for &(_, node_idx) in &candidates {
                            if self.nodes[node_idx]
                                .name
                                .to_ascii_lowercase()
                                .contains(&needle)
                            {
                                matched.push(node_idx);
                            }
                        }
                    }
                }
                matched.sort_unstable();
                matched.dedup();
                for &node_idx in &matched {
                    if self.nodes[node_idx].matrix.is_some() && !moved[node_idx] {
                        if matrix_override.is_empty() {
                            matrix_override.resize(told.len(), None);
                        }
                        let base = matrix_override[node_idx]
                            .unwrap_or_else(|| self.nodes[node_idx].matrix.unwrap());
                        let rot = Told {
                            moved: [0.0; 3],
                            turned: handle.delta_rot,
                            sized: [1.0; 3],
                        }
                        .place();
                        matrix_override[node_idx] = Some(Affine3 {
                            x: rot.apply_vec(base.x),
                            y: rot.apply_vec(base.y),
                            z: rot.apply_vec(base.z),
                            t: [
                                base.t[0] + handle.delta_trans[0],
                                base.t[1] + handle.delta_trans[1],
                                base.t[2] + handle.delta_trans[2],
                            ],
                        });
                    } else {
                        told[node_idx].moved = [
                            told[node_idx].moved[0] + handle.delta_trans[0],
                            told[node_idx].moved[1] + handle.delta_trans[1],
                            told[node_idx].moved[2] + handle.delta_trans[2],
                        ];
                        let q = quat_mul(handle.delta_rot, told[node_idx].turned);
                        let q_len = dot4(q, q).sqrt().max(1e-300);
                        told[node_idx].turned = q.map(|v| v / q_len);
                        moved[node_idx] = true;
                    }
                }
            }
        }
        let mut places = vec![Affine3::IDENTITY; told.len()];
        for index in &self.order {
            let node = &self.nodes[*index];
            let own = if let Some(m) = matrix_override.get(*index).and_then(|o| *o) {
                m
            } else {
                match node.matrix {
                    Some(matrix) if !moved[*index] => matrix,
                    _ => told[*index].place(),
                }
            };
            places[*index] = match node.parent {
                Some(parent) => then(&places[parent], &own),
                None => own,
            };
        }
        places
    }
}

/// What moves a corner into the file's world, and from there into Kerf's axes: y down, z away.
#[derive(Clone, Copy)]
struct Placed {
    place: Affine3,
    /// What turns the way a side faces: the cofactors of what moved it, which is its inverse
    /// turned over, but for its size.
    turn: [[f64; 3]; 3],
}

impl Placed {
    fn by(place: Affine3) -> Self {
        let axes = [place.x, place.y, place.z];
        let det = dot3(cross3(place.x, place.y), place.z);
        let sign = if det < 0.0 { -1.0 } else { 1.0 };
        let cofactor = |row: usize, column: usize| {
            let (r1, r2) = ((row + 1) % 3, (row + 2) % 3);
            let (c1, c2) = ((column + 1) % 3, (column + 2) % 3);
            (axes[c1][r1] * axes[c2][r2] - axes[c2][r1] * axes[c1][r2]) * sign
        };
        Self {
            place,
            turn: [0, 1, 2].map(|row| [0, 1, 2].map(|column| cofactor(row, column))),
        }
    }

    fn point(&self, point: Vector) -> Vector {
        let at = self.place.apply(point);
        [at[0], -at[1], -at[2]]
    }

    fn facing(&self, normal: Vector) -> Vector {
        let at = [0, 1, 2].map(|row| {
            self.turn[row][0] * normal[0]
                + self.turn[row][1] * normal[1]
                + self.turn[row][2] * normal[2]
        });
        let length = (at[0] * at[0] + at[1] * at[1] + at[2] * at[2])
            .sqrt()
            .max(1e-300);
        [at[0] / length, -at[1] / length, -at[2] / length]
    }
}

/// glTF 2.0 material alpha rendering mode (§3.9.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum AlphaMode {
    #[default]
    Opaque,
    Mask,
    Blend,
}

/// A run of triangles of one material.
///
/// Note: optional PBR textures (`normal`, `metallic_roughness`, `emissive_texture`, `occlusion`)
/// share the part's primary UV stream (`Read::uvs`, chosen from `baseColorTexture` when present,
/// or the first attached PBR map otherwise) so triangle buffer strides stay unchanged.
pub(super) struct Part {
    /// The triangle after its last.
    pub end: usize,
    /// Its material's color in linear light, where it has a material.
    pub color: Option<[f32; 3]>,
    /// Linear base-color alpha factor (`baseColorFactor[3]`, default `1.0`).
    pub alpha: f32,
    /// glTF `alphaMode` (`OPAQUE` default, `MASK`, or `BLEND`).
    pub alpha_mode: AlphaMode,
    /// glTF `alphaCutoff` for `AlphaMode::Mask` (default `0.5`).
    pub alpha_cutoff: f32,
    /// The picture laid over it: which of the file's, and what it does past its edges.
    pub texture: Option<(usize, [Wrap; 2])>,
    /// Tangent-space normal map `(tex_idx, wrap, scale)` decoded in linear space (`+Y` up / `-dv`).
    pub normal_texture: Option<(usize, [Wrap; 2], f32)>,
    /// Linear metallic-roughness map `(tex_idx, wrap)` (`G = roughness`, `B = metallic`).
    pub metallic_roughness_texture: Option<(usize, [Wrap; 2])>,
    /// sRGB emissive map `(tex_idx, wrap)` multiplied by `emissive`.
    pub emissive_texture: Option<(usize, [Wrap; 2])>,
    /// Linear ambient occlusion map `(tex_idx, wrap, strength)` (`R = occ`, indirect lighting only).
    pub occlusion_texture: Option<(usize, [Wrap; 2], f32)>,
    /// Whether its corners are given colors of their own.
    pub colored: bool,
    /// Whether any corner in this part carries `COLOR_0` VEC4 alpha `< 1.0`.
    pub has_vertex_alpha: bool,
    /// Explicit glTF `pbrMetallicRoughness.metallicFactor`, if authored.
    pub metallic: Option<f32>,
    /// Explicit glTF `pbrMetallicRoughness.roughnessFactor`, if authored.
    pub roughness: Option<f32>,
    /// Explicit glTF `emissiveFactor` (scaled by `KHR_materials_emissive_strength`) in linear RGB,
    /// when non-zero.
    pub emissive: Option<[f32; 3]>,
    /// Explicit glTF `doubleSided` (`Some(false)` enables back-face culling on closed surfaces).
    pub double_sided: Option<bool>,
    /// `true` when `extensions.KHR_materials_unlit` is present (1:1 unlit albedo).
    pub unlit: bool,
    /// The specular picture its file carries with it, where its material says one and the part
    /// has a picture laid over it, whose places it is read at.
    pub specular: Option<SpecularMap>,
}

/// A baked specular picture and the one lobe it shines in, as its file says them in
/// `materials[].extras.specularImage`:
/// the light a place sends its viewer is `gain * S(uv) * max(n.h, 0)^exponent` more than its
/// color, where `h = unit(v + dir_world)`, `v` is the way from the place to the eye and `n` the
/// way it faces, turned toward the eye. It is light the shot already had in it, so it is added
/// to a part's color after any lighting, and no light or shadow of the scene changes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SpecularMap {
    /// Which of the file's pictures `S` is, and what it does past its edges.
    pub texture: usize,
    pub wrap: [Wrap; 2],
    pub gain: f64,
    pub exponent: f64,
    /// The way to the light, a unit long, in the world's axes (x right, y down, z away) and
    /// not the file's: it is not turned with the file's nodes or with the clip.
    pub dir_world: Vector,
}

impl SpecularMap {
    /// The lobe `told` says, where every number of it can be used: a gain and an exponent
    /// above nothing, and a direction that has a length. Anything else is no specular.
    fn lobe(told: &json::SpecularImage) -> Option<(f64, f64, Vector)> {
        let (gain, exponent, dir) = (told.gain?, told.exponent?, told.direction_world?);
        let length = dot3(dir, dir).sqrt();
        let usable = gain.is_finite()
            && gain > 0.0
            && exponent.is_finite()
            && exponent > 0.0
            && length.is_finite()
            && length > 1e-9;
        usable.then(|| (gain, exponent, dir.map(|along| along / length)))
    }
}

/// `inner`, and then `outer`.
fn then(outer: &Affine3, inner: &Affine3) -> Affine3 {
    let both = outer.then_apply(inner);
    // Where an axis comes to nothing it is 0.0 and never -0.0, as it has been since it was
    // summed here. The sign of such a zero is read where a file's camera is placed, as a pan of
    // 180 degrees one way or the other.
    let plain = |axis: Vector| axis.map(|along| along + 0.0);
    Affine3 {
        x: plain(both.x),
        y: plain(both.y),
        z: plain(both.z),
        t: both.t,
    }
}

/// A place written whole, a column at a time: sixteen numbers, the last of each column left out.
fn whole(m: &[f64; 16]) -> Affine3 {
    let column = |column: usize| [0, 1, 2].map(|row| m[column * 4 + row]);
    Affine3 {
        x: column(0),
        y: column(1),
        z: column(2),
        t: column(3),
    }
}

fn decoded(base64: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(base64.len() * 3 / 4);
    let (mut held, mut bits) = (0u32, 0u32);
    for byte in base64.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\n' | b'\r' => continue,
            _ => return None,
        };
        held = (held << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((held >> bits) as u8);
        }
    }
    Some(out)
}

/// The file's JSON, as much of it as is read, and, in a `.glb`, the bytes that come with it.
fn parts_of(bytes: &[u8]) -> Result<(json::Gltf, Option<&[u8]>), String> {
    // Read as JSON first, and only then as the types: JSON says what is there, and a type
    // reads it a field at a time, as the loader did by key ([`json`]).
    let typed = |json: &[u8]| {
        serde_json::from_slice::<Json>(json)
            .map(json::Gltf::of)
            .map_err(|error| format!("its JSON: {error}"))
    };
    if !bytes.starts_with(&glb::MAGIC) {
        return Ok((typed(bytes)?, None));
    }
    // By the bytes it has: a header that says the wrong length or version has always read.
    let file = glb::Glb::by_file(bytes).map_err(|error| error.to_string())?;
    Ok((typed(file.json)?, file.bin))
}

/// A primitive's morph targets: for each, how far it takes each of its points.
type Targets = Vec<Option<Arc<[Vector]>>>;

struct File<'a> {
    json: &'a json::Gltf,
    buffers: Vec<Vec<u8>>,
    /// Where the file is, for what it names beside it.
    folder: &'a Path,
    /// The pictures read so far: `(image_index, is_srgb)` → index in `Read::textures`.
    pictures: std::cell::RefCell<Vec<((usize, bool), usize)>>,
    /// How many more morph deltas the file's bytes justify ([`MORPHS_PER_BYTE`]).
    morphs_left: std::cell::Cell<usize>,
    /// How many more morph deltas posing may add up, each frame ([`MORPHS_POSED`]).
    morphs_posed: std::cell::Cell<usize>,
    /// Each morph target's points, by what its accessor reads, read once.
    morph_reads: std::cell::RefCell<HashMap<Read3, Arc<[Vector]>>>,
    /// Each primitive's morph targets, and for one with no normals the point at each of its
    /// corners, made once and shared by every node that shows it.
    morphs_made: std::cell::RefCell<HashMap<*const json::Primitive, Made>>,
}

/// What an accessor reads: where its first element starts in the file's buffers, how far
/// apart they are, their kind (component, whether shares, how many numbers), and how many.
/// Accessors that agree read the same numbers.
type Read3 = (usize, usize, u64, bool, usize, usize);

/// A primitive's morph targets, and the point at each of its corners where it has no normals.
type Made = (Arc<Targets>, Option<Arc<[u32]>>);

/// How many morph deltas (24 bytes each) a byte the reader holds (the file and the buffers
/// beside it, each byte once) justifies, past [`MORPHS_FREE`]. A target's deltas are read
/// once for all the accessors that read the same numbers, charged before they are, and kept
/// as read: every primitive and node whose targets name them shares them, and a primitive
/// with no normals finds the point at each corner of its own. Accessors are a few bytes of
/// JSON and can each read the same bytes from another start, so what they ask for is held to
/// the bytes: a file whose targets each have their own bytes asks a twelfth of a delta a byte
/// for float targets, or a quarter for quantized ones.
const MORPHS_PER_BYTE: usize = 4;
/// How many morph deltas posing a file may add up each frame: for each node that shows a
/// primitive, each of its targets that says how far it takes its points, at each corner.
/// Kept to what the reader before could hold (6 GB of deltas, as each node kept them),
/// so that a file of many targets of one accessor, kept once, is not posed for minutes.
const MORPHS_POSED: usize = 1 << 28;
/// The morph deltas any file may ask for: no small file is refused by [`MORPHS_PER_BYTE`].
const MORPHS_FREE: usize = 1 << 16;

/// A material's picture on its part.
struct Laid {
    texture: usize,
    wrap: [Wrap; 2],
    /// Which of a corner's places on a picture it is read at.
    set: u64,
    offset: [f64; 2],
    turn: f64,
    scale: [f64; 2],
}

impl Laid {
    /// Where on the picture a corner told `[u, v]` is: sized, turned, and then moved.
    fn at(&self, [u, v]: [f64; 2]) -> [f32; 2] {
        let (u, v) = (u * self.scale[0], v * self.scale[1]);
        let (sin, cos) = self.turn.sin_cos();
        [
            (cos * u + sin * v + self.offset[0]) as f32,
            (-sin * u + cos * v + self.offset[1]) as f32,
        ]
    }
}

/// A name in a URI as a file's: `%20` a space.
fn unescaped(uri: &str) -> String {
    let mut out = Vec::with_capacity(uri.len());
    let bytes = uri.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        let byte = std::str::from_utf8(bytes.get(at + 1..at + 3).unwrap_or(&[]))
            .ok()
            .filter(|_| bytes[at] == b'%')
            .and_then(|two| u8::from_str_radix(two, 16).ok());
        match byte {
            Some(byte) => {
                out.push(byte);
                at += 3;
            }
            None => {
                out.push(bytes[at]);
                at += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

impl File<'_> {
    /// The elements of accessor `index`, each within its buffer: what its view says of its
    /// length is not held to ([`glb::json::Bound::Buffer`]).
    fn accessor(&self, index: json::Named) -> Result<glb::Elements<'_>, String> {
        self.json
            .doc
            .elements(index, &self.buffers, glb::json::Bound::Buffer)
            .map_err(|error| error.to_string())
    }

    /// `count` more morph deltas of [`MORPHS_PER_BYTE`], or the file is refused.
    fn charge_morphs(&self, count: usize) -> Result<(), String> {
        let left = self
            .morphs_left
            .get()
            .checked_sub(count)
            .ok_or("its morph targets ask for more than its bytes hold")?;
        self.morphs_left.set(left);
        Ok(())
    }

    /// The points of morph target accessor `told`, read and charged once for every accessor
    /// that reads the same numbers.
    fn morph_points(&self, told: json::Named) -> Result<Arc<[Vector]>, String> {
        // What it reads, where it reads within its buffer.
        let read = self.accessor(told).ok().and_then(|_| {
            let doc = &self.json.doc;
            let accessor = doc.accessor(told).ok()?;
            let component = glb::Component::of(accessor.component_type)?;
            let across = accessor.shape?.across();
            let (bytes, stride) = doc
                .bytes(accessor, &self.buffers, glb::json::Bound::Buffer)
                .ok()?;
            Some((
                bytes.as_ptr() as usize,
                stride.max(component.width() * across),
                accessor.component_type,
                accessor.normalized,
                across,
                accessor.count,
            ))
        });
        if let Some(kept) = read.and_then(|read| self.morph_reads.borrow().get(&read).cloned()) {
            return Ok(kept);
        }
        self.charge_morphs(self.json.doc.accessor(told).map_or(0, |told| told.count))?;
        let points: Arc<[Vector]> = self.threes(told)?.into();
        if let Some(read) = read {
            self.morph_reads.borrow_mut().insert(read, points.clone());
        }
        Ok(points)
    }

    /// The morph targets of `primitive`, of `points` points: how far each takes each point,
    /// at a weight of 1. One that does not say, or says it of another number of points, takes
    /// none anywhere: it is none. With no `normals`, each triangle of `corners` has corners of
    /// its own, and with them the point at each, where its targets are read. Made once,
    /// however many nodes show it ([`MORPHS_PER_BYTE`]).
    fn morphs_of(
        &self,
        primitive: &json::Primitive,
        points: usize,
        normals: bool,
        corners: &[[u32; 3]],
    ) -> Result<Made, String> {
        let key = std::ptr::from_ref(primitive);
        if let Some(made) = self.morphs_made.borrow().get(&key) {
            return Ok(made.clone());
        }
        let mut targets = Vec::with_capacity(primitive.targets.len());
        for target in &primitive.targets {
            let Some(told) = target.position else {
                targets.push(None);
                continue;
            };
            let moved = self.morph_points(told)?;
            targets.push((moved.len() == points).then_some(moved));
        }
        let points_of = (!normals && targets.iter().any(Option::is_some))
            .then(|| corners.iter().flatten().copied().collect());
        let made = (Arc::new(targets), points_of);
        self.morphs_made.borrow_mut().insert(key, made.clone());
        Ok(made)
    }

    /// `count` more morph deltas to add up in posing ([`MORPHS_POSED`]), or the file is
    /// refused.
    fn charge_posing(&self, count: usize) -> Result<(), String> {
        let left = self
            .morphs_posed
            .get()
            .checked_sub(count)
            .ok_or("its morph targets ask for more than can be posed")?;
        self.morphs_posed.set(left);
        Ok(())
    }

    fn threes(&self, index: json::Named) -> Result<Vec<Vector>, String> {
        Ok(self.numbers(index, 3)?.as_chunks::<3>().0.to_vec())
    }

    /// The numbers of accessor `index`, `across` to an element: floats as they are, and whole
    /// numbers as shares of the most they can hold where the accessor says they are.
    fn numbers(&self, index: json::Named, across: usize) -> Result<Vec<f64>, String> {
        let elements = self.accessor(index)?;
        let told = elements.across();
        if told != across {
            return Err(format!(
                "an accessor read {across} to an element has {told}"
            ));
        }
        Ok(elements.numbers(elements.normalized()))
    }

    /// The bytes of picture `index`: inside the file, or beside it.
    fn picture(&self, index: usize, is_srgb: bool) -> Result<Texture, String> {
        let image = self.json.images.get(index).ok_or("a picture is missing")?;
        let named = |why: String| format!("its picture {index}: {why}");
        let decode = |bytes: &[u8]| {
            if is_srgb {
                Texture::read(bytes).map_err(named)
            } else {
                Texture::read_linear(bytes).map_err(named)
            }
        };
        if let Some(uri) = &image.uri {
            let bytes = self.beside(uri).map_err(named)?;
            return decode(&bytes);
        }
        let bytes = self
            .json
            .doc
            .view(image.buffer_view, &self.buffers)
            .map_err(|error| match error {
                glb::Error::NoView => "a picture is nowhere",
                _ => "a picture's bytes are missing",
            })?;
        decode(bytes)
    }

    /// What `uri` names: bytes written in it, or a file beside this one.
    fn beside(&self, uri: &str) -> Result<Vec<u8>, String> {
        if uri.starts_with("data:") {
            return uri
                .split_once(',')
                .and_then(|(_, data)| decoded(data))
                .ok_or("what is inside it is not base64".into());
        }
        let name = unescaped(uri);
        std::fs::read(self.folder.join(&name))
            .map_err(|error| format!("`{name}` beside it: {error}"))
    }

    /// Read a `TextureInfo` descriptor into a [`Laid`] texture reference.
    fn laid_texture(
        &self,
        told: &json::TextureInfo,
        is_srgb: bool,
        out: &mut Read,
        read: &mut Vec<((usize, bool), usize)>,
    ) -> Result<Option<Laid>, String> {
        let Some((texture, wrap)) = self.texture(told.index, is_srgb, out, read)? else {
            return Ok(None);
        };
        let moved = &told.extensions.khr_texture_transform;
        Ok(Some(Laid {
            texture,
            wrap,
            set: moved.tex_coord.or(told.tex_coord).unwrap_or(0),
            offset: moved.offset.unwrap_or([0.0; 2]),
            turn: moved.rotation.unwrap_or(0.0),
            scale: moved.scale.unwrap_or([1.0; 2]),
        }))
    }

    /// The file's texture `index` as a place among `out`'s pictures, its picture read the first
    /// time it is asked for under `is_srgb`, and what it does past its edges. None for a texture
    /// the file does not have, or one with no picture.
    fn texture(
        &self,
        index: Option<usize>,
        is_srgb: bool,
        out: &mut Read,
        read: &mut Vec<((usize, bool), usize)>,
    ) -> Result<Option<(usize, [Wrap; 2])>, String> {
        let Some(texture) = index.and_then(|index| self.json.textures.get(index)) else {
            return Ok(None);
        };
        let Some(image) = texture
            .source
            .or(texture.extensions.ext_texture_webp.source)
        else {
            return Ok(None);
        };
        let key = (image, is_srgb);
        let place = match read.iter().find(|(known, _)| *known == key) {
            Some((_, place)) => *place,
            None => {
                out.textures.push(self.picture(image, is_srgb)?);
                read.push((key, out.textures.len() - 1));
                out.textures.len() - 1
            }
        };
        let sampler = texture
            .sampler
            .and_then(|sampler| self.json.samplers.get(sampler));
        let wrap = [
            Wrap::of(sampler.and_then(|sampler| sampler.wrap_s)),
            Wrap::of(sampler.and_then(|sampler| sampler.wrap_t)),
        ];
        Ok(Some((place, wrap)))
    }

    /// The specular picture a file carries with `material` (`extras.specularImage`), as a
    /// place among `out`'s pictures with its lobe. Nothing in Kerf makes one of its own: a
    /// `Scene3D` script says it (`Material(extras=...)` naming a `Scene3D.add_texture`), and
    /// glTF has no name for it, so one said wrong is none and fails nothing: a number missing
    /// or of no use ([`SpecularMap::lobe`]), a texture the file does not have, a picture that
    /// cannot be read.
    fn specular_picture(
        &self,
        material: &json::Material,
        out: &mut Read,
        read: &mut Vec<((usize, bool), usize)>,
    ) -> Option<SpecularMap> {
        let told = &material.extras.specular_image;
        let (gain, exponent, dir_world) = SpecularMap::lobe(told)?;
        let (texture, wrap) = self.texture(Some(told.index?), true, out, read).ok()??;
        Some(SpecularMap {
            texture,
            wrap,
            gain,
            exponent,
            dir_world,
        })
    }

    fn indices(&self, index: json::Named) -> Result<Vec<u32>, String> {
        let elements = self.accessor(index)?;
        let component = elements.component();
        if elements.across() != 1
            || !matches!(component, Component::U8 | Component::U16 | Component::U32)
        {
            return Err("indices are read as whole numbers".into());
        }
        Ok(elements
            .iter()
            .map(|element| component.index(element).unwrap_or_default())
            .collect())
    }

    /// The triangles of a primitive of the mesh of node `node`, as they are in the mesh's own
    /// space, with what places them: the node, or the bones of `skin`.
    fn primitive(
        &self,
        primitive: &json::Primitive,
        node: usize,
        skin: Option<usize>,
        weights: &[f64],
        target_names: &[String],
        out: &mut Read,
    ) -> Result<(), String> {
        let mode = primitive.mode.unwrap_or(4);
        if !matches!(mode, 4..=6) {
            // Points and lines have no sides.
            return Ok(());
        }
        let attributes = &primitive.attributes;
        let Some(position) = attributes.position else {
            return Ok(());
        };
        let points = self.threes(position)?;
        let normals = match attributes.normal {
            None => None,
            Some(normal) => {
                Some(self.threes(normal)?).filter(|normals| normals.len() == points.len())
            }
        };
        let indices = match primitive.indices {
            None => (0..points.len() as u32).collect(),
            Some(indices) => self.indices(indices)?,
        };
        if indices.iter().any(|index| *index as usize >= points.len()) {
            return Err("an index is past its points".into());
        }
        let corners: Vec<[u32; 3]> = match mode {
            4 => indices.as_chunks::<3>().0.to_vec(),
            5 => indices
                .windows(3)
                .enumerate()
                .map(|(i, three)| {
                    if i & 1 == 1 {
                        [three[0], three[2], three[1]]
                    } else {
                        [three[0], three[1], three[2]]
                    }
                })
                .collect(),
            _ => indices
                .windows(2)
                .skip(1)
                .map(|pair| [indices[0], pair[0], pair[1]])
                .collect(),
        };
        // Which bones move each corner, and how much each: the first four it names.
        let bones: Option<Vec<Bones>> = match (skin, attributes.joints, attributes.weights) {
            (Some(_), Some(joints), Some(weights)) => {
                let (joints, weights) = (self.numbers(joints, 4)?, self.numbers(weights, 4)?);
                Some(
                    joints
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(weights.as_chunks::<4>().0)
                        .map(|(joints, weights)| {
                            let all: f64 = weights.iter().sum();
                            (
                                joints.map(|joint| joint as u16),
                                weights.map(|weight| (weight / all.max(1e-12)) as f32),
                            )
                        })
                        .collect::<Vec<_>>(),
                )
                .filter(|bones| bones.len() == points.len())
            }
            _ => None,
        };
        let skin = skin.filter(|_| bones.is_some());
        let bone = |corner: u32| {
            bones
                .as_ref()
                .map_or(([0; 4], [0.0; 4]), |bones| bones[corner as usize])
        };
        let material = primitive
            .material
            .and_then(|material| self.json.materials.get(material));
        let emissive = material.and_then(|m| {
            let [er, eg, eb, ..] = m.emissive_factor.as_deref()? else {
                return None;
            };
            if !er.is_finite() || !eg.is_finite() || !eb.is_finite() {
                return None;
            }
            let strength = m
                .extensions
                .khr_materials_emissive_strength
                .emissive_strength
                .filter(|s| s.is_finite() && *s >= 0.0)
                .unwrap_or(1.0);
            let rgb = [
                (er * strength).max(0.0) as f32,
                (eg * strength).max(0.0) as f32,
                (eb * strength).max(0.0) as f32,
            ];
            (rgb.iter().all(|v| v.is_finite()) && (rgb[0] > 0.0 || rgb[1] > 0.0 || rgb[2] > 0.0))
                .then_some(rgb)
        });
        let occlusion_strength = material
            .and_then(|m| m.occlusion_texture.strength)
            .filter(|v| v.is_finite())
            .map_or(1.0, |v| (v as f32).clamp(0.0, 1.0));
        let (laid, normal_laid, mr_laid, emissive_laid, occ_laid) = match material {
            Some(material) => {
                let mut read = self.pictures.borrow_mut();
                let base = self.laid_texture(
                    &material.pbr_metallic_roughness.base_color_texture,
                    true,
                    out,
                    &mut read,
                )?;
                let normal =
                    self.laid_texture(&material.normal_texture.info, false, out, &mut read)?;
                let mr = self.laid_texture(
                    &material.pbr_metallic_roughness.metallic_roughness_texture,
                    false,
                    out,
                    &mut read,
                )?;
                // glTF 2.0: skip inactive `emissiveTexture` (`emissiveFactor == [0,0,0]`) and
                // `occlusionTexture` (`strength == 0`) so they neither fail loading nor inflate
                // the GPU texture atlas or hijack `primary_uv`.
                let emissive_t = if emissive.is_some() {
                    self.laid_texture(&material.emissive_texture, true, out, &mut read)?
                } else {
                    None
                };
                let occ = if occlusion_strength > 0.0 {
                    self.laid_texture(&material.occlusion_texture.info, false, out, &mut read)?
                } else {
                    None
                };
                (base, normal, mr, emissive_t, occ)
            }
            None => (None, None, None, None, None),
        };
        // Load the single primary UV stream from the first active map whose `TEXCOORD_n` exists on
        // this primitive; drop maps referencing a different UV set so they are never silently read
        // from unrelated coordinates.
        let primary_uv = [
            laid.as_ref(),
            normal_laid.as_ref(),
            mr_laid.as_ref(),
            emissive_laid.as_ref(),
            occ_laid.as_ref(),
        ]
        .into_iter()
        .flatten()
        .find(|cand| attributes.texcoord(cand.set).is_some());
        let (uvs, primary_set): (Option<Vec<[f32; 2]>>, Option<u64>) = match primary_uv {
            Some(first) => match attributes.texcoord(first.set) {
                None => (None, None),
                Some(told) => {
                    let loaded = self
                        .numbers(told, 2)?
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|pair| {
                            let [u, v] = first.at(*pair);
                            [
                                if u.is_finite() { u } else { 0.0 },
                                if v.is_finite() { v } else { 0.0 },
                            ]
                        })
                        .collect::<Vec<_>>();
                    if loaded.len() == points.len() {
                        (Some(loaded), Some(first.set))
                    } else {
                        (None, None)
                    }
                }
            },
            None => (None, None),
        };
        let keep_map = |m: Option<Laid>| m.filter(|l| primary_set == Some(l.set));
        let laid = keep_map(laid);
        let normal_laid = keep_map(normal_laid);
        let mr_laid = keep_map(mr_laid);
        let emissive_laid = keep_map(emissive_laid);
        let occ_laid = keep_map(occ_laid);
        // A baked specular picture is read at the places its part's own picture is, so a part
        // with no picture laid over it has none.
        let specular = match (material, &laid) {
            (Some(material), Some(_)) => {
                let mut read = self.pictures.borrow_mut();
                self.specular_picture(material, out, &mut read)
            }
            _ => None,
        };
        // A corner's color is three numbers or, with linear alpha, four (`VEC4`).
        let mut vert_alphas: Option<Vec<f32>> = None;
        let colors: Option<Vec<[f32; 3]>> = match attributes.color {
            None => None,
            Some(told) => {
                let across = match self.accessor(told)?.across() {
                    4 => 4,
                    _ => 3,
                };
                let nums = self.numbers(told, across)?;
                if nums.len() == points.len() * across {
                    if across == 4 {
                        let a_vec: Vec<f32> = nums
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| {
                                if c[3].is_finite() {
                                    (c[3] as f32).clamp(0.0, 1.0)
                                } else {
                                    1.0
                                }
                            })
                            .collect();
                        if a_vec.iter().any(|&a| a < 1.0) {
                            vert_alphas = Some(a_vec);
                        }
                    }
                    Some(
                        nums.chunks_exact(across)
                            .map(|color| [color[0] as f32, color[1] as f32, color[2] as f32])
                            .collect::<Vec<_>>(),
                    )
                } else {
                    None
                }
            }
        };
        let has_vertex_alpha = vert_alphas.is_some();
        if has_vertex_alpha && out.alphas.is_empty() && !out.colors.is_empty() {
            out.alphas.resize(out.colors.len(), 1.0);
        }
        let uv = |corner: u32| uvs.as_ref().map_or([0.0; 2], |uvs| uvs[corner as usize]);
        let colored = |corner: u32| {
            colors
                .as_ref()
                .map_or([1.0; 3], |colors| colors[corner as usize])
        };
        let corner_alpha = |corner: u32| {
            vert_alphas
                .as_ref()
                .map_or(1.0, |alphas| alphas[corner as usize])
        };
        // Its morph targets, made once however many nodes show it ([`File::morphs_of`]), and
        // what posing them asks: each that says, at each corner.
        let (morphs, points_of) =
            self.morphs_of(primitive, points.len(), normals.is_some(), &corners)?;
        let kept = match normals {
            Some(_) => points.len(),
            None => corners.len().saturating_mul(3),
        };
        self.charge_posing(morphs.iter().flatten().count().saturating_mul(kept))?;
        let rig = &mut out.rig;
        let first = rig.points.len();
        let first_triangle = out.triangles.len();
        let track_alphas = has_vertex_alpha || !out.alphas.is_empty();
        match &normals {
            Some(normals) => {
                rig.points.extend(&points);
                rig.normals.extend(normals);
                rig.bones.extend((0..points.len() as u32).map(bone));
                out.uvs.extend((0..points.len() as u32).map(uv));
                out.colors.extend((0..points.len() as u32).map(colored));
                if track_alphas {
                    out.alphas
                        .extend((0..points.len() as u32).map(corner_alpha));
                }
                out.triangles.extend(
                    corners
                        .iter()
                        .map(|three| three.map(|corner| first as u32 + corner)),
                );
            }
            // With no normals told, each triangle is flat, and has corners of its own.
            None => {
                for three in &corners {
                    let at = rig.points.len() as u32;
                    rig.points
                        .extend(three.map(|corner| points[corner as usize]));
                    rig.normals.extend([[0.0; 3]; 3]);
                    rig.bones.extend(three.map(bone));
                    out.uvs.extend(three.map(uv));
                    out.colors.extend(three.map(colored));
                    if track_alphas {
                        out.alphas.extend(three.map(corner_alpha));
                    }
                    out.triangles.push([at, at + 1, at + 2]);
                }
            }
        }
        rig.runs.push(Run {
            corners: (first, rig.points.len()),
            triangles: (first_triangle, out.triangles.len()),
            node,
            skin,
            flat: normals.is_none(),
            weights: (0..morphs.len())
                .map(|target| weights.get(target).copied().unwrap_or(0.0))
                .collect(),
            target_names: target_names.to_vec(),
            morphs,
            points_of,
        });
        let color = material.map(|material| {
            match material.pbr_metallic_roughness.base_color_factor.as_deref() {
                Some([red, green, blue, ..]) => [*red as f32, *green as f32, *blue as f32],
                _ => [1.0; 3],
            }
        });
        let alpha = material
            .and_then(|m| {
                m.pbr_metallic_roughness
                    .base_color_factor
                    .as_deref()
                    .and_then(|f| f.get(3).copied())
            })
            .filter(|v| v.is_finite())
            .map_or(1.0, |v| (v as f32).clamp(0.0, 1.0));
        let alpha_mode = match material.and_then(|m| m.alpha_mode.as_deref()) {
            Some("MASK") => AlphaMode::Mask,
            Some("BLEND") => AlphaMode::Blend,
            _ => AlphaMode::Opaque,
        };
        let alpha_cutoff = material
            .and_then(|m| m.alpha_cutoff)
            .filter(|v| v.is_finite())
            .map_or(0.5, |v| (v as f32).clamp(0.0, 2.0));
        let metallic = material
            .and_then(|m| m.pbr_metallic_roughness.metallic_factor)
            .filter(|v| v.is_finite())
            .map(|v| (v as f32).clamp(0.0, 1.0));
        let roughness = material
            .and_then(|m| m.pbr_metallic_roughness.roughness_factor)
            .filter(|v| v.is_finite())
            .map(|v| (v as f32).clamp(0.045, 1.0));
        let normal_scale = material
            .and_then(|m| m.normal_texture.scale)
            .map(|v| v as f32)
            .filter(|v| v.is_finite())
            .unwrap_or(1.0);
        let double_sided = material.and_then(|m| m.double_sided);
        let unlit = material.is_some_and(|m| m.extensions.khr_materials_unlit.is_some());
        let emissive_texture = emissive_laid.map(|l| (l.texture, l.wrap));
        let occlusion_texture = occ_laid.map(|l| (l.texture, l.wrap, occlusion_strength));
        out.parts.push(Part {
            end: out.triangles.len(),
            color,
            alpha,
            alpha_mode,
            alpha_cutoff,
            texture: laid.map(|laid| (laid.texture, laid.wrap)),
            normal_texture: normal_laid.map(|l| (l.texture, l.wrap, normal_scale)),
            metallic_roughness_texture: mr_laid.map(|l| (l.texture, l.wrap)),
            emissive_texture,
            occlusion_texture,
            colored: colors.is_some(),
            has_vertex_alpha,
            metallic,
            roughness,
            emissive,
            double_sided,
            unlit,
            specular,
        });
        Ok(())
    }

    /// The file's skins: the nodes that are each one's bones, and where each bone was when the
    /// mesh was bound to it, undone.
    fn skins(&self) -> Result<Vec<Skin>, String> {
        let mut skins = Vec::new();
        for skin in &self.json.doc.skins {
            let joints: Vec<usize> = skin.joints.iter().flatten().copied().collect();
            let inverse = match skin.inverse_bind_matrices {
                None => vec![Affine3::IDENTITY; joints.len()],
                Some(told) => self
                    .numbers(told, 16)?
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(whole)
                    .collect(),
            };
            if inverse.len() != joints.len() {
                return Err("a skin's bones and where they were bound do not match".into());
            }
            skins.push(Skin { joints, inverse });
        }
        Ok(skins)
    }

    /// The file's animations: what each says of a node's place over time, and of how much
    /// of each morph target its mesh has.
    fn animations(&self, nodes: usize) -> Result<Vec<Animation>, String> {
        let mut animations = Vec::new();
        for animation in &self.json.animations {
            let mut channels = Vec::new();
            let mut morphs = Vec::new();
            let sampler_of = |channel: &json::Channel| {
                channel
                    .sampler
                    .and_then(|sampler| animation.samplers.get(sampler))
                    .ok_or("an animation's sampler is missing")
            };
            for channel in &animation.channels {
                if channel.target.path == Some(json::Animated::Weights) {
                    let node = channel.target.node;
                    let sampler = sampler_of(channel)?;
                    let how = sampler.interpolation;
                    let times = self.numbers(sampler.input, 1)?;
                    let values = self.numbers(sampler.output, 1)?;
                    let each = times.len() * if how == How::Cubic { 3 } else { 1 };
                    if let Some(node) = node.filter(|node| *node < nodes) {
                        if times.is_empty() || values.len() % each != 0 || values.is_empty() {
                            return Err("an animation's times and weights do not match".into());
                        }
                        morphs.push(Weighed {
                            node,
                            how,
                            across: values.len() / each,
                            times,
                            values,
                        });
                    }
                    continue;
                }
                let (what, across) = match channel.target.path {
                    Some(json::Animated::Translation) => (What::Moved, 3),
                    Some(json::Animated::Rotation) => (What::Turned, 4),
                    Some(json::Animated::Scale) => (What::Sized, 3),
                    _ => continue,
                };
                let Some(node) = channel.target.node.filter(|node| *node < nodes) else {
                    continue;
                };
                let sampler = sampler_of(channel)?;
                let how = sampler.interpolation;
                let times = self.numbers(sampler.input, 1)?;
                let values = self.numbers(sampler.output, across)?;
                let each = across * if how == How::Cubic { 3 } else { 1 };
                if times.is_empty() || values.len() != times.len() * each {
                    return Err("an animation's times and values do not match".into());
                }
                channels.push(Channel {
                    node,
                    what,
                    how,
                    across,
                    times,
                    values,
                });
            }
            let length = channels
                .iter()
                .filter_map(|channel| channel.times.last())
                .chain(morphs.iter().filter_map(|told| told.times.last()))
                .fold(0.0f64, |length, last| length.max(*last));
            animations.push(Animation {
                name: animation.name.clone(),
                length,
                channels,
                morphs,
            });
        }
        Ok(animations)
    }
}

/// Load an OpenUSD ASCII (`.usda`) stage into [`Read`], preserving both static meshes and
/// animated `UsdGeomXform` `xformOp:transform.timeSamples` via Kerf's native [`Rig`] +
/// [`Animation`] SLERP playback (identical on CPU and GPU).
fn read_usda(path: &Path) -> Result<Read, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let stage = kerf_interchange::usd::read_usda_animated(&text).map_err(|e| e.to_string())?;
    if stage.meshes.is_empty() {
        return Err("usda file contains no Mesh prims".into());
    }
    let inv_fps = 1.0 / stage.fps.max(1e-6);

    let mut points = Vec::new();
    let mut normals = Vec::new();
    let mut rig_points = Vec::new();
    let mut rig_normals = Vec::new();
    let mut uvs = Vec::new();
    let mut colors = Vec::new();
    let mut triangles = Vec::new();
    let mut parts = Vec::new();
    let mut nodes = Vec::new();
    let mut order = Vec::new();
    let mut runs = Vec::new();
    let mut channels = Vec::new();
    let mut max_time = 0.0f64;
    let mut has_animation = false;
    let empty_targets = Arc::new(Vec::new());

    for mesh in stage.meshes {
        let indexed = mesh.geo.to_indexed_triangles().map_err(|e| e.to_string())?;
        if indexed.indices.len() < 3 {
            continue;
        }
        let corner_start = points.len();
        let tri_start = triangles.len();
        let base = u32::try_from(corner_start).map_err(|_| "usda mesh exceeds u32 vertices")?;
        let colored = indexed.colors.is_some();

        let (rest_t, rest_q, rest_s) = mesh
            .time_samples
            .first()
            .map(|(_, m)| kerf_interchange::usd::UsdTransform::decompose_matrix4d(m))
            .unwrap_or(([0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
        let rest_told = Told {
            moved: rest_t,
            turned: rest_q,
            sized: rest_s,
        };
        let rest_placed = Placed::by(rest_told.place());

        for p in &indexed.positions {
            rig_points.push(*p);
            points.push(rest_placed.point(*p));
        }
        for n in &indexed.normals {
            rig_normals.push(*n);
            normals.push(rest_placed.facing(*n));
        }
        for uv in &indexed.uvs {
            uvs.push([uv[0] as f32, uv[1] as f32]);
        }
        if let Some(cols) = &indexed.colors {
            for c in cols {
                colors.push([c[0] as f32, c[1] as f32, c[2] as f32]);
            }
        } else {
            colors.resize(points.len(), [1.0, 1.0, 1.0]);
        }
        for &tri in indexed.indices.as_chunks::<3>().0 {
            triangles.push([base + tri[0], base + tri[1], base + tri[2]]);
        }

        let node_idx = nodes.len();
        nodes.push(Node {
            name: mesh.name,
            parent: None,
            matrix: None,
            told: rest_told,
        });
        order.push(node_idx);

        if mesh.time_samples.len() >= 2 {
            has_animation = true;
            let mut times = Vec::with_capacity(mesh.time_samples.len());
            let mut trans_vals = Vec::with_capacity(mesh.time_samples.len() * 3);
            let mut rot_vals = Vec::with_capacity(mesh.time_samples.len() * 4);
            let mut scale_vals = Vec::with_capacity(mesh.time_samples.len() * 3);
            let mut prev_q: Option<[f64; 4]> = None;
            let mut non_unit_scale = false;
            for (frame, mat) in &mesh.time_samples {
                let sec = frame * inv_fps;
                max_time = max_time.max(sec);
                let (t, mut q, s) = kerf_interchange::usd::UsdTransform::decompose_matrix4d(mat);
                // Keep quaternion hemisphere continuous for shortest-arc SLERP.
                if let Some(pq) = prev_q
                    && pq[0] * q[0] + pq[1] * q[1] + pq[2] * q[2] + pq[3] * q[3] < 0.0
                {
                    q = [-q[0], -q[1], -q[2], -q[3]];
                }
                prev_q = Some(q);
                if (s[0] - 1.0).abs() > 1e-6
                    || (s[1] - 1.0).abs() > 1e-6
                    || (s[2] - 1.0).abs() > 1e-6
                {
                    non_unit_scale = true;
                }
                times.push(sec);
                trans_vals.extend_from_slice(&t);
                rot_vals.extend_from_slice(&q);
                scale_vals.extend_from_slice(&s);
            }
            channels.push(Channel {
                node: node_idx,
                what: What::Moved,
                how: How::Linear,
                across: 3,
                times: times.clone(),
                values: trans_vals,
            });
            channels.push(Channel {
                node: node_idx,
                what: What::Turned,
                how: How::Linear,
                across: 4,
                times: times.clone(),
                values: rot_vals,
            });
            if non_unit_scale {
                channels.push(Channel {
                    node: node_idx,
                    what: What::Sized,
                    how: How::Linear,
                    across: 3,
                    times,
                    values: scale_vals,
                });
            }
        }

        runs.push(Run {
            corners: (corner_start, points.len()),
            triangles: (tri_start, triangles.len()),
            node: node_idx,
            skin: None,
            flat: false,
            morphs: empty_targets.clone(),
            points_of: None,
            weights: Vec::new(),
            target_names: Vec::new(),
        });

        parts.push(Part {
            end: triangles.len(),
            color: None,
            alpha: 1.0,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            texture: None,
            normal_texture: None,
            metallic_roughness_texture: None,
            emissive_texture: None,
            occlusion_texture: None,
            colored,
            has_vertex_alpha: false,
            metallic: None,
            roughness: None,
            emissive: None,
            double_sided: None,
            unlit: false,
            specular: None,
        });
    }

    if triangles.is_empty() {
        return Err("usda file contains no renderable triangles".into());
    }

    let animations = if has_animation {
        vec![Animation {
            name: "usd".to_owned(),
            length: max_time,
            channels,
            morphs: Vec::new(),
        }]
    } else {
        Vec::new()
    };

    Ok(Read {
        points,
        normals,
        uvs,
        colors,
        alphas: Vec::new(),
        triangles,
        parts,
        textures: Vec::new(),
        animations,
        cameras: Vec::new(),
        rig: Rig {
            nodes,
            order,
            points: rig_points,
            normals: rig_normals,
            bones: Vec::new(),
            runs,
            skins: Vec::new(),
        },
        closed: std::sync::OnceLock::new(),
        fit_bounds: std::sync::OnceLock::new(),
        gpu_textures: std::sync::OnceLock::new(),
    })
}

/// The glTF or OpenUSD (`.usda`) file at `path`: its triangles at rest, and what moves them.
pub(super) fn read(path: &Path) -> Result<Read, String> {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("usda"))
    {
        return read_usda(path);
    }
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let (json, binary) = parts_of(&bytes)?;
    let folder = path.parent().unwrap_or(Path::new("."));
    let mut file = File {
        json: &json,
        buffers: Vec::new(),
        folder,
        pictures: std::cell::RefCell::new(Vec::new()),
        morphs_left: std::cell::Cell::new(0),
        morphs_posed: std::cell::Cell::new(MORPHS_POSED),
        morph_reads: std::cell::RefCell::new(HashMap::new()),
        morphs_made: std::cell::RefCell::new(HashMap::new()),
    };
    // The bytes it holds, each once: the file's, and those of the files beside it that it
    // names (a `.glb`'s buffer and one written in a URI are among the file's already).
    let mut held = bytes.len();
    for (index, buffer) in json.doc.buffers.iter().enumerate() {
        let bytes = match &buffer.uri {
            Some(uri) => {
                let bytes = file.beside(uri).map_err(|why| format!("a buffer: {why}"))?;
                if !uri.starts_with("data:") {
                    held = held.saturating_add(bytes.len());
                }
                bytes
            }
            None if index == 0 => binary.ok_or("its first buffer is nowhere")?.to_vec(),
            None => return Err("a buffer is nowhere".into()),
        };
        file.buffers.push(bytes);
    }
    file.morphs_left.set(
        held.saturating_mul(MORPHS_PER_BYTE)
            .saturating_add(MORPHS_FREE),
    );
    let told = &json.doc.nodes;
    let mut nodes: Vec<Node> = told
        .iter()
        .map(|node| Node {
            name: node.name.clone().unwrap_or_default(),
            parent: None,
            matrix: node.matrix.as_ref().map(whole),
            told: Told::of(node),
        })
        .collect();
    let under = |node: &json::Node| -> Vec<usize> {
        node.children
            .iter()
            .flatten()
            .copied()
            .filter(|child| *child < told.len())
            .collect()
    };
    for (index, node) in told.iter().enumerate() {
        for child in under(node) {
            nodes[child].parent = Some(index);
        }
    }
    // Every node after the one it is under, from those under none.
    let mut order: Vec<usize> = (0..nodes.len())
        .filter(|node| nodes[*node].parent.is_none())
        .collect();
    let mut next = 0;
    while next < order.len() && order.len() <= nodes.len() {
        order.extend(under(&told[order[next]]));
        next += 1;
    }
    if order.len() != nodes.len() {
        return Err("its nodes go round in a ring".into());
    }
    // The nodes of the scene it opens on, or, where it names no scene, those under no other.
    let scene = json.doc.scene.unwrap_or(0);
    let mut shown: Vec<usize> = match json
        .doc
        .scenes
        .get(scene)
        .and_then(|scene| scene.nodes.as_ref())
    {
        Some(roots) => roots
            .iter()
            .copied()
            .filter(|root| *root < nodes.len())
            .collect(),
        None => (0..nodes.len())
            .filter(|node| nodes[*node].parent.is_none())
            .collect(),
    };
    let mut next = 0;
    while next < shown.len() && shown.len() <= nodes.len() {
        shown.extend(under(&told[shown[next]]));
        next += 1;
    }
    let mut out = Read {
        points: Vec::new(),
        normals: Vec::new(),
        uvs: Vec::new(),
        colors: Vec::new(),
        alphas: Vec::new(),
        triangles: Vec::new(),
        parts: Vec::new(),
        textures: Vec::new(),
        animations: file.animations(nodes.len())?,
        cameras: told
            .iter()
            .enumerate()
            .filter_map(|(index, node)| {
                let camera = json.cameras.get(node.camera?)?;
                let name = camera.name.as_deref().or(node.name.as_deref());
                Some(Camera {
                    name: name.unwrap_or("").to_owned(),
                    node: index,
                    fov: camera.perspective.yfov.map(f64::to_degrees),
                    aspect: camera.perspective.aspect_ratio,
                })
            })
            .collect(),
        rig: Rig {
            nodes,
            order,
            points: Vec::new(),
            normals: Vec::new(),
            bones: Vec::new(),
            runs: Vec::new(),
            skins: file.skins()?,
        },
        closed: std::sync::OnceLock::new(),
        fit_bounds: std::sync::OnceLock::new(),
        gpu_textures: std::sync::OnceLock::new(),
    };
    for index in shown {
        let node = &told[index];
        let Some(mesh) = node.mesh.and_then(|mesh| json.doc.meshes.get(mesh)) else {
            continue;
        };
        let skin = node.skin.filter(|skin| *skin < out.rig.skins.len());
        // How much of each morph target it has at rest: as its node says, or else its mesh.
        let weights = node
            .weights
            .as_ref()
            .or(mesh.weights.as_ref())
            .cloned()
            .unwrap_or_default();
        let target_names = mesh.extras.target_names.as_deref().unwrap_or(&[]);
        for primitive in &mesh.primitives {
            file.primitive(primitive, index, skin, &weights, target_names, &mut out)?;
        }
    }
    if out.triangles.is_empty() {
        return Err("it has no triangles".into());
    }
    // glTF 2.0 §3.7.4: unskinned nodes with negative-determinant transforms mirror geometry and
    // reverse triangle winding; swap `(1, 2)` once here so outward CCW winding holds for culling.
    let rest_places = out.rig.places(None);
    for run in &out.rig.runs {
        if run.skin.is_none() {
            let p = rest_places[run.node];
            if dot3(cross3(p.x, p.y), p.z) < 0.0 {
                for tri in &mut out.triangles[run.triangles.0..run.triangles.1] {
                    tri.swap(1, 2);
                }
            }
        }
    }
    (out.points, out.normals) = out.posed(None);
    Ok(out)
}

/// What of a glTF file's JSON is read, as glTF names it: nothing else of it is. What other
/// readers read too is [`glb::json`]'s; what only this one reads is here, read by the same
/// rules: a field read on its own, and one said wrong as one left out.
mod json {
    use kerf_geom::glb::json::{as_said, each_said, object_of, object_said, text_said};
    pub(super) use kerf_geom::glb::json::{Document, Named, Node, Primitive};
    use serde::de::IgnoredAny;
    use serde::Deserialize;
    use serde_json::Value as Json;

    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct Gltf {
        /// What other readers read of it too.
        #[serde(skip)]
        pub doc: Document,
        #[serde(deserialize_with = "each_said")]
        pub materials: Vec<Material>,
        #[serde(deserialize_with = "each_said")]
        pub textures: Vec<Texture>,
        #[serde(deserialize_with = "each_said")]
        pub images: Vec<Image>,
        #[serde(deserialize_with = "each_said")]
        pub samplers: Vec<Sampler>,
        #[serde(deserialize_with = "each_said")]
        pub cameras: Vec<Camera>,
        #[serde(deserialize_with = "each_said")]
        pub animations: Vec<Animation>,
    }

    impl Gltf {
        /// A file's JSON as these types: JSON that is no object holds none of them.
        pub(super) fn of(json: Json) -> Self {
            Self {
                doc: Document::of(&json),
                ..object_of(&json)
            }
        }
    }

    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct Material {
        #[serde(deserialize_with = "object_said")]
        pub pbr_metallic_roughness: MetallicRoughness,
        #[serde(deserialize_with = "object_said")]
        pub normal_texture: NormalTextureInfo,
        #[serde(deserialize_with = "object_said")]
        pub occlusion_texture: OcclusionTextureInfo,
        #[serde(deserialize_with = "object_said")]
        pub emissive_texture: TextureInfo,
        #[serde(deserialize_with = "as_said")]
        pub emissive_factor: Option<Vec<f64>>,
        #[serde(deserialize_with = "as_said")]
        pub alpha_mode: Option<String>,
        #[serde(deserialize_with = "as_said")]
        pub alpha_cutoff: Option<f64>,
        #[serde(deserialize_with = "as_said")]
        pub double_sided: Option<bool>,
        #[serde(deserialize_with = "object_said")]
        pub extensions: MaterialExtensions,
        #[serde(deserialize_with = "object_said")]
        pub extras: MaterialExtras,
    }

    /// Tangent-space normal map reference (`normalTexture`) with optional scalar XY `scale`.
    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct NormalTextureInfo {
        #[serde(flatten)]
        pub info: TextureInfo,
        #[serde(deserialize_with = "as_said")]
        pub scale: Option<f64>,
    }

    /// Indirect ambient occlusion map reference (`occlusionTexture`) with scalar `strength`.
    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct OcclusionTextureInfo {
        #[serde(flatten)]
        pub info: TextureInfo,
        #[serde(deserialize_with = "as_said")]
        pub strength: Option<f64>,
    }

    /// What Kerf reads of a material that glTF has no name for.
    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct MaterialExtras {
        #[serde(deserialize_with = "object_said")]
        pub specular_image: SpecularImage,
    }

    /// The specular picture a file carries with a material, and the numbers of its lobe
    /// ([`super::SpecularMap`]).
    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct SpecularImage {
        /// Which of the file's textures it is.
        #[serde(deserialize_with = "as_said")]
        pub index: Option<usize>,
        #[serde(deserialize_with = "as_said")]
        pub gain: Option<f64>,
        #[serde(deserialize_with = "as_said")]
        pub exponent: Option<f64>,
        /// The way to its light, in the world's axes.
        #[serde(deserialize_with = "as_said")]
        pub direction_world: Option<[f64; 3]>,
    }

    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct MaterialExtensions {
        #[serde(rename = "KHR_materials_unlit")]
        pub khr_materials_unlit: Option<IgnoredAny>,
        #[serde(
            rename = "KHR_materials_emissive_strength",
            deserialize_with = "object_said"
        )]
        pub khr_materials_emissive_strength: EmissiveStrength,
    }

    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct EmissiveStrength {
        #[serde(deserialize_with = "as_said")]
        pub emissive_strength: Option<f64>,
    }

    /// What a material says of its surface albedo and metallic/roughness response.
    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct MetallicRoughness {
        /// Red, green, blue, and how clear it is, in linear light.
        #[serde(deserialize_with = "as_said")]
        pub base_color_factor: Option<Vec<f64>>,
        #[serde(deserialize_with = "object_said")]
        pub base_color_texture: TextureInfo,
        #[serde(deserialize_with = "object_said")]
        pub metallic_roughness_texture: TextureInfo,
        #[serde(deserialize_with = "as_said")]
        pub metallic_factor: Option<f64>,
        #[serde(deserialize_with = "as_said")]
        pub roughness_factor: Option<f64>,
    }

    /// The picture a material lays over its part.
    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct TextureInfo {
        /// Which of the file's textures it is.
        #[serde(deserialize_with = "as_said")]
        pub index: Option<usize>,
        /// Which of a corner's places on a picture it is read at.
        #[serde(deserialize_with = "as_said")]
        pub tex_coord: Option<u64>,
        #[serde(deserialize_with = "object_said")]
        pub extensions: TextureInfoExtensions,
    }

    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct TextureInfoExtensions {
        #[serde(rename = "KHR_texture_transform", deserialize_with = "object_said")]
        pub khr_texture_transform: TextureTransform,
    }

    /// How a corner's places on a picture are moved on it: sized, turned, and then moved.
    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct TextureTransform {
        #[serde(deserialize_with = "as_said")]
        pub offset: Option<[f64; 2]>,
        /// How far it is turned, in radians.
        #[serde(deserialize_with = "as_said")]
        pub rotation: Option<f64>,
        #[serde(deserialize_with = "as_said")]
        pub scale: Option<[f64; 2]>,
        /// Which of a corner's places it is read at, in place of the one its picture says.
        #[serde(deserialize_with = "as_said")]
        pub tex_coord: Option<u64>,
    }

    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct Texture {
        /// Which of the file's images it is.
        #[serde(deserialize_with = "as_said")]
        pub source: Option<usize>,
        #[serde(deserialize_with = "as_said")]
        pub sampler: Option<usize>,
        #[serde(deserialize_with = "object_said")]
        pub extensions: TextureExtensions,
    }

    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct TextureExtensions {
        #[serde(rename = "EXT_texture_webp", deserialize_with = "object_said")]
        pub ext_texture_webp: WebpTexture,
    }

    /// The image that is a texture as a WebP, where it has no other.
    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct WebpTexture {
        #[serde(deserialize_with = "as_said")]
        pub source: Option<usize>,
    }

    /// What a picture does past its edges, across and down, as glTF numbers it ([`super::Wrap`]).
    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct Sampler {
        #[serde(deserialize_with = "as_said")]
        pub wrap_s: Option<u64>,
        #[serde(deserialize_with = "as_said")]
        pub wrap_t: Option<u64>,
    }

    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct Image {
        /// Where it is, or its bytes themselves.
        #[serde(deserialize_with = "as_said")]
        pub uri: Option<String>,
        /// Where its bytes are, where it has no `uri`.
        #[serde(deserialize_with = "as_said")]
        pub buffer_view: Option<usize>,
    }

    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct Camera {
        #[serde(deserialize_with = "as_said")]
        pub name: Option<String>,
        #[serde(deserialize_with = "object_said")]
        pub perspective: Perspective,
    }

    #[derive(Default, Deserialize)]
    #[serde(default, rename_all = "camelCase")]
    pub(super) struct Perspective {
        /// How much it sees from the top of its picture to the bottom, in radians.
        #[serde(deserialize_with = "as_said")]
        pub yfov: Option<f64>,
        #[serde(deserialize_with = "as_said")]
        pub aspect_ratio: Option<f64>,
    }

    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct Animation {
        #[serde(deserialize_with = "as_said")]
        pub name: String,
        #[serde(deserialize_with = "each_said")]
        pub channels: Vec<Channel>,
        #[serde(deserialize_with = "each_said")]
        pub samplers: Vec<AnimationSampler>,
    }

    /// What an animation moves, and by which of its samplers.
    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct Channel {
        #[serde(deserialize_with = "as_said")]
        pub sampler: Option<usize>,
        #[serde(deserialize_with = "object_said")]
        pub target: Target,
    }

    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct Target {
        #[serde(deserialize_with = "as_said")]
        pub node: Option<usize>,
        /// What of its node it moves: none for what is not read.
        #[serde(deserialize_with = "text_said")]
        pub path: Option<Animated>,
    }

    #[derive(Clone, Copy, PartialEq, Deserialize)]
    #[serde(rename_all = "lowercase")]
    pub(super) enum Animated {
        Translation,
        Rotation,
        Scale,
        /// How much of each morph target its mesh has.
        Weights,
    }

    /// An animation's keys: when each is, in `input`, and what it is, in `output`.
    #[derive(Default, Deserialize)]
    #[serde(default)]
    pub(super) struct AnimationSampler {
        pub input: Named,
        pub output: Named,
        #[serde(deserialize_with = "text_said")]
        pub interpolation: super::How,
    }
}

#[cfg(test)]
mod dqs_tests {
    use super::*;

    #[test]
    fn dual_quaternion_skinning_preserves_radius_under_twist() {
        // Bone 0: identity; Bone 1: 150° twist about Y + translation (0.3, -0.2, 0.4).
        let a0 = Affine3::IDENTITY;
        let angle = 150.0_f64.to_radians();
        let (s, c) = angle.sin_cos();
        let a1 = Affine3 {
            x: [c, 0.0, -s],
            y: [0.0, 1.0, 0.0],
            z: [s, 0.0, c],
            t: [0.3, -0.2, 0.4],
        };
        assert!(is_rigid_se3(&a0) && is_rigid_se3(&a1));
        let m0 = Motor::from_affine3_unchecked(&a0);
        let m1 = Motor::from_affine3_unchecked(&a1);
        // What the skinning loop does with a sum of motors: blend, then glTF's axes to Kerf's.
        let apply_blended = |sum: &Motor, p: Vector, n: Vector| {
            let (p, n) = sum.blend_apply(p, n).expect("a sum with a rotor");
            ([p[0], -p[1], -p[2]], [n[0], -n[1], -n[2]])
        };
        // Half of each, the second in the first's hemisphere.
        let halves = |a: &Motor, b: &Motor| {
            let sign = if a.rotor_dot(b) < 0.0 { -1.0 } else { 1.0 };
            let mut sum = Motor::ZERO;
            sum.add_scaled(a, 0.5);
            sum.add_scaled(b, 0.5 * sign);
            sum
        };
        // Single-bone round-trip matches exact rigid matrix to < 1e-12.
        let p = [0.25, 0.1, 0.0];
        let n = [1.0, 0.0, 0.0];
        let (p1, n1) = apply_blended(&m1, p, n);
        let placed1 = Placed::by(a1);
        let ref_p = placed1.point(p);
        let ref_n = placed1.facing(n);
        for axis in 0..3 {
            assert!((p1[axis] - ref_p[axis]).abs() < 1e-12);
            assert!((n1[axis] - ref_n[axis]).abs() < 1e-12);
        }
        // 50/50 twist blend preserves exact cylinder radius r = 0.25 (LBS collapses to 0.25*cos(75°)=0.065!).
        let a1_pure = Affine3 { t: [0.0; 3], ..a1 };
        let m1_pure = Motor::from_affine3_unchecked(&a1_pure);
        let (pm, nm) = apply_blended(&halves(&m0, &m1_pure), p, n);
        let radius = pm[0].hypot(pm[2]);
        assert!(
            (radius - 0.25).abs() < 1e-12,
            "DQS must preserve radius under 150° twist (got {radius})"
        );
        assert!((dot3(nm, nm) - 1.0).abs() < 1e-12);
        // Non-uniform scale must reject DQS and fall back to LBS.
        let scaled = Affine3 {
            x: [2.0, 0.0, 0.0],
            ..Affine3::IDENTITY
        };
        assert!(!is_rigid_se3(&scaled));
        let _ = apply_blended(&halves(&m0, &m1), p, n);
    }
}
