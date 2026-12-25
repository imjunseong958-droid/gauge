//! A skinned mesh's cage fitted to a silhouette together with its pose.
//!
//! [`super::adjoint_fit`] fits the seven numbers of a clip's pose ([`RigidPose7`]). A mesh that
//! bends does not fit that way. Here the K handles of its cage ([`CageSkin`]) are fitted with
//! it, six numbers each in the units a clip's `handles` writes ([`HandleDelta`]): `7 + 6K`
//! numbers in all, whose result is a pose and a `handles` text.
//!
//! **The bend** is the renderer's (`gauge-compose`'s `gltf.rs`): a corner goes where the blend
//! of its handles' motions takes it, the motions summed as dual quaternions in the hemisphere
//! of the first that has any weight; the bent mesh is then posed as the rigid fit poses it.
//! The blend does not care which axes or what unit the mesh is written in, so it is taken here
//! in the mesh's own normalized axes ([`LocalMesh::points`]), where a handle's `dx,dy,dz` is
//! that many frame heights over the clip's `height`.
//!
//! **Which of the same shapes.** Moving every handle by one rigid motion `G` and the pose by
//! its inverse draws the same picture: `(M, T_k)` and `(M·G⁻¹, G·T_k)` are one shape, six
//! numbers of the `7 + 6K` that no silhouette can tell apart. The fit keeps to the one whose
//! bend has no rigid motion left in it, the Eckart conditions that part a molecule's vibration
//! from its rotation: with `u_v` how far the bend moves corner `v`, `A_v` its share of the
//! surface and `c` the surface's middle, `Σ A_v u_v = 0` and `Σ A_v (v − c) × u_v = 0`. After
//! every step the rigid motion nearest the bent mesh (a weighted Kabsch fit, which is where
//! those conditions hold) is taken out of the handles and put into the pose ([`regauge`]), and
//! the handles' gradient and step are kept off the directions that would only do the same
//! ([`Gauge`]). A pose whose tilt and roll are not fitted takes up only the turn about the one
//! axis its `rotate_y` turns the mesh about.
//!
//! **What else holds a handle.** A silhouette does not see a handle move in depth, or along
//! an edge. Over keyframes the surface inside it does: each keyframe after the first is held
//! to how the picture moved from the one before, as the rigid fit's poses are
//! ([`super::interior_flow`]). Three weak holds choose among what is still left open: handles
//! that share corners are held to moving them alike ([`CageModel::unalike`], nothing for any
//! rigid motion of the whole and more the further two handles part over the surface they
//! share), each handle to rest, and handles moving out from the middle together, which a
//! larger `scale` nearly draws too, to not doing so. A step moves the three numbers of a
//! handle's move by one length and the three of its turn by another, so a number the picture
//! says little about is moved little.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

use gauge_geom::lie::{Motor, Quat};
use gauge_geom::linalg::symmetric_eigen_sweeps;

use super::adjoint_fit::{
    cross3, dot3, eval_reynolds_vertex_adjoints, fit_rigid_adjoint, gauge_rotate, mask_bbox_norm,
    mat3_mul_vec, mat3_transpose_mul_vec, pose_mesh_7dof, wrap_deg, AdjointCamera,
    AdjointRigidResult, CageSkin, LocalMesh, ReynoldsEval, RigidFitOptions, RigidPose7, TargetSdf,
};
use crate::interior_flow::{
    eval_interior_motion_vertex_adjoints_scaled, InteriorMotionPair, InteriorPrevState,
};
use crate::proxy::MaskScore;

const D2R: f64 = PI / 180.0;

/// How far either way a handle's `rx`, `ry` or `rz` is fitted, in degrees.
const TURN_LIMIT: f64 = 65.0;

/// How strongly handles that share corners are held to moving them alike, a handle to rest,
/// and the handles to not spreading from the middle together: shares of what the silhouette
/// itself costs when a mesh the target's size is off by its own length. They are small beside
/// the silhouette, to choose among the shapes it cannot tell apart and not to straighten one
/// it can: a bend costs all three, and a thin shape's silhouette pays little for one.
const ALIKE: f64 = 0.0003;
const REST: f64 = 0.000_02;
const SPREAD: f64 = 0.005;

/// A step's lengths: the pose's as a share of the rigid fit's, which has already placed it;
/// a handle's move as a share of the clip's height; a handle's turn in degrees.
const POSE_PACE: f64 = 0.35;
const MOVE_PACE: f64 = 0.02;
const TURN_PACE: f64 = 6.0;

/// A corner's slot that no handle moves.
const NO_HANDLE: u16 = u16::MAX;

/// How one handle is moved, in the numbers a clip's `handles` writes: `by` is `dx,dy,dz` in
/// frame heights at `scale=1` (right, down, away), `turn` is `rx,ry,rz` in degrees about the
/// handle's anchor (`Ry(ry)·Rx(rx)·Rz(rz)`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HandleDelta {
    pub by: [f64; 3],
    pub turn: [f64; 3],
}

/// How far a bend is from having no rigid motion in it, each as a share of the mesh's own
/// size: `translation` is `|Σ A_v u_v| / ℓ`, `rotation` is `|Σ A_v (v − c) × u_v| / ℓ²`
/// (about the one free axis where tilt and roll are not fitted) and `dilation` is
/// `Σ A_v (v − c)·u_v / ℓ²`, with `ℓ²` the surface's mean squared distance from its middle.
/// The first two are what [`regauge`] brings to nothing; the third is only held small.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GaugeResidual {
    pub translation: f64,
    pub rotation: f64,
    pub dilation: f64,
}

/// A quaternion, `[w, x, y, z]`.
type Q = [f64; 4];

#[inline]
fn qmul(a: Q, b: Q) -> Q {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
fn pure(v: [f64; 3]) -> Q {
    [0.0, v[0], v[1], v[2]]
}

#[inline]
fn conj(q: Q) -> Q {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
fn dot4(a: Q, b: Q) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// `v` turned by the unit quaternion `q`.
#[inline]
fn turned(q: Q, v: [f64; 3]) -> [f64; 3] {
    let p = qmul(qmul(q, pure(v)), conj(q));
    [p[1], p[2], p[3]]
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scaled(a: [f64; 3], by: f64) -> [f64; 3] {
    [a[0] * by, a[1] * by, a[2] * by]
}

/// The turn of a handle's or a pose's three angles, as the renderer makes it.
fn turn_of(rx: f64, ry: f64, rz: f64) -> Q {
    let q = Quat::from_euler_yxz_deg(rx, ry, rz);
    [q.w, q.x, q.y, q.z]
}

/// The three angles `[rx, ry, rz]` of a turn.
fn angles_of(q: Q) -> [f64; 3] {
    let (rx, ry, rz) = Quat::new(q[0], q[1], q[2], q[3])
        .normalized()
        .to_euler_yxz_deg();
    [rx, ry, rz]
}

/// The axes a turn `Ry(ry)·Rx(rx)·Rz(rz)` turns about as `rx`, `ry` and `rz` grow, in that
/// order.
fn turn_axes(rx: f64, ry: f64) -> [[f64; 3]; 3] {
    let (sx, cx) = rx.to_radians().sin_cos();
    let (sy, cy) = ry.to_radians().sin_cos();
    [[cy, 0.0, -sy], [0.0, 1.0, 0.0], [cx * sy, -sx, cx * cy]]
}

/// One handle's motion as a dual quaternion `(r, d)`, and how both parts change with each of
/// its six numbers (`dx, dy, dz, rx, ry, rz`).
struct HandleMotor {
    r: Q,
    d: Q,
    dr: [Q; 6],
    dd: [Q; 6],
}

impl HandleMotor {
    /// A handle resting at `anchor` (the mesh's normalized axes) and moved by `handle`: it
    /// takes `v` to `R (v − anchor) + anchor + by / clip_height`.
    fn of(anchor: [f64; 3], handle: &HandleDelta, clip_height: f64) -> Self {
        let per_height = 1.0 / clip_height.max(1e-9);
        let [rx, ry, rz] = handle.turn;
        let r = turn_of(rx, ry, rz);
        let anchor_turned = turned(r, anchor);
        let t = [0, 1, 2].map(|i| anchor[i] + handle.by[i] * per_height - anchor_turned[i]);
        let half = |q: Q| q.map(|v| 0.5 * v);
        let d = half(qmul(pure(t), r));
        let mut dr = [[0.0; 4]; 6];
        let mut dd = [[0.0; 4]; 6];
        for axis in 0..3 {
            let mut along = [0.0; 3];
            along[axis] = per_height;
            dd[axis] = half(qmul(pure(along), r));
        }
        for (i, axis) in turn_axes(rx, ry).into_iter().enumerate() {
            let rate = scaled(axis, D2R);
            let turn_rate = half(qmul(pure(rate), r));
            let move_rate = scaled(cross3(rate, anchor_turned), -1.0);
            let a = half(qmul(pure(move_rate), r));
            let b = half(qmul(pure(t), turn_rate));
            dr[3 + i] = turn_rate;
            dd[3 + i] = [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        }
        Self { r, d, dr, dd }
    }

    const REST: Self = Self {
        r: [1.0, 0.0, 0.0, 0.0],
        d: [0.0; 4],
        dr: [[0.0; 4]; 6],
        dd: [[0.0; 4]; 6],
    };
}

/// A mesh bent by its handles, in its own normalized axes.
struct Bent {
    points: Vec<[f64; 3]>,
    /// The handle of each of a corner's four slots, [`NO_HANDLE`] where the slot moves nothing.
    slots: Vec<[u16; 4]>,
    /// How a corner moves with each of the six numbers of each slot's handle (`6 * slot +
    /// number`). Empty where it was not asked for.
    moves: Vec<[[f64; 3]; 24]>,
}

/// `mesh` bent by `handles`, one for each of the skin's joints in order (a joint past the last
/// of them rests), by the renderer's rule: a corner's motions are summed in the hemisphere of
/// the first that has any weight, and weights that come to nothing leave it where it is.
fn bend(
    mesh: &LocalMesh,
    skin: &CageSkin,
    clip_height: f64,
    handles: &[HandleDelta],
    with_moves: bool,
) -> Bent {
    let joints = skin.anchors.len();
    let motors: Vec<HandleMotor> = (0..joints)
        .map(|k| match handles.get(k) {
            Some(handle) => HandleMotor::of(skin.anchors[k], handle, clip_height),
            None => HandleMotor::REST,
        })
        .collect();
    let count = mesh.points.len();
    let mut points = Vec::with_capacity(count);
    let mut slots = Vec::with_capacity(count);
    let mut moves = Vec::with_capacity(if with_moves { count } else { 0 });
    for (corner, &at) in mesh.points.iter().enumerate() {
        let mut sum = Motor::ZERO;
        let mut pivot: Option<Q> = None;
        let mut all = 0.0;
        let mut signed = [0.0f64; 4];
        let mut slot_of = [NO_HANDLE; 4];
        for slot in 0..4 {
            let weight = skin.weights[corner][slot];
            let joint = skin.joints[corner][slot] as usize;
            if weight == 0.0 || joint >= joints {
                continue;
            }
            let motor = &motors[joint];
            let weight = f64::from(weight);
            let sign = match pivot {
                Some(first) if dot4(first, motor.r) < 0.0 => -1.0,
                Some(_) => 1.0,
                None => {
                    pivot = Some(motor.r);
                    1.0
                }
            };
            all += weight;
            // `r w s` with `s = ±1` is `r (w s)` to the bit: a sign flip rounds nothing.
            sum.add_scaled(
                &Motor {
                    r: motor.r,
                    d: motor.d,
                },
                weight * sign,
            );
            signed[slot] = weight * sign;
            if joint < handles.len() {
                slot_of[slot] = joint as u16;
            }
        }
        // The sum taken back to a motion: `x = vec((r v r* + 2 d r*)) / |r|²`.
        let blend = if all <= 1e-9 {
            None
        } else {
            sum.blend_with_jacobian(at)
        };
        let Some(blend) = blend else {
            points.push(at);
            slots.push([NO_HANDLE; 4]);
            if with_moves {
                moves.push([[0.0; 3]; 24]);
            }
            continue;
        };
        points.push(blend.point);
        slots.push(slot_of);
        if !with_moves {
            continue;
        }
        let mut moved = [[0.0; 3]; 24];
        for slot in 0..4 {
            if slot_of[slot] == NO_HANDLE {
                continue;
            }
            let motor = &motors[slot_of[slot] as usize];
            for number in 0..6 {
                let dr = motor.dr[number].map(|v| v * signed[slot]);
                let dd = motor.dd[number].map(|v| v * signed[slot]);
                moved[6 * slot + number] = blend.jvp(dr, dd);
            }
        }
        moves.push(moved);
    }
    Bent {
        points,
        slots,
        moves,
    }
}

/// Pose `bent` corners into world space without building a dense vertex Jacobian, returning
/// `(world_points, rotation_matrix)`.
fn pose_bent_world(
    bent: &Bent,
    clip_height: f64,
    aspect: f64,
    pose: RigidPose7,
) -> (Vec<[f64; 3]>, [[f64; 3]; 3]) {
    let s = (clip_height * pose.scale).max(1e-4);
    let rx = pose.rotate_x.to_radians();
    let ry = pose.rotate_y.to_radians();
    let rz = pose.rotation.to_radians();
    let rot = gauge_geom::place::axes_turned(rx, ry, rz);
    let at = [pose.x * aspect, pose.y, pose.z];
    let mut world = Vec::with_capacity(bent.points.len());
    for &p0 in &bent.points {
        let r0 = mat3_mul_vec(&rot, p0);
        world.push(add(scaled(r0, s), at));
    }
    (world, rot)
}

/// Reverse-mode sparse VJP: contract per-vertex world adjoints `g_vert[v]` directly against
/// the 7 rigid pose derivatives and each vertex's <=4 active skinning handles via
/// `g_local = s * (R^T * g_vert[v])`, avoiding `O(V * (7 + 6K))` Jacobian materialization.
fn contract_bent_adjoints(
    bent: &Bent,
    handles: usize,
    clip_height: f64,
    aspect: f64,
    pose: RigidPose7,
    rot: &[[f64; 3]; 3],
    g_vert: &[[f64; 3]],
) -> Vec<f64> {
    let numbers = 7 + 6 * handles;
    let mut grad = vec![0.0f64; numbers];
    let s = (clip_height * pose.scale).max(1e-4);
    let [axis_rx, axis_ry, axis_rz] = turn_axes(pose.rotate_x, pose.rotate_y);
    let has_moves = !bent.moves.is_empty();

    for (corner, (&p0, &gv)) in bent.points.iter().zip(g_vert).enumerate() {
        if gv == [0.0, 0.0, 0.0] {
            continue;
        }
        let r0 = mat3_mul_vec(rot, p0);
        let reach = scaled(r0, s);
        grad[0] += gv[0] * aspect;
        grad[1] += gv[1];
        grad[2] += gv[2];
        grad[3] += dot3(gv, r0) * clip_height;
        grad[4] += dot3(gv, cross3(axis_rx, reach)) * D2R;
        grad[5] += dot3(gv, cross3(axis_ry, reach)) * D2R;
        grad[6] += dot3(gv, cross3(axis_rz, reach)) * D2R;
        if !has_moves {
            continue;
        }
        // `(s * R * m) . gv == m . (s * R^T * gv)`: one 3x3 transpose multiply per active vertex
        // instead of rotating up to 24 handle-derivative vectors per vertex.
        let g_local = scaled(mat3_transpose_mul_vec(rot, gv), s);
        for slot in 0..4 {
            let handle = bent.slots[corner][slot];
            if handle == NO_HANDLE {
                continue;
            }
            let first = 7 + 6 * handle as usize;
            let row = &bent.moves[corner];
            for number in 0..6 {
                grad[first + number] += dot3(g_local, row[6 * slot + number]);
            }
        }
    }
    grad
}

/// A bent mesh posed, and how each posed corner moves with each of the `7 + 6 * handles`
/// numbers: the pose's seven as [`pose_mesh_7dof`] has them, then each handle's six.
fn pose_bent(
    bent: &Bent,
    handles: usize,
    clip_height: f64,
    aspect: f64,
    pose: RigidPose7,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let numbers = 7 + 6 * handles;
    let count = bent.points.len();
    let s = (clip_height * pose.scale).max(1e-4);
    let rx = pose.rotate_x.to_radians();
    let ry = pose.rotate_y.to_radians();
    let rz = pose.rotation.to_radians();
    let rot = gauge_geom::place::axes_turned(rx, ry, rz);
    let [axis_rx, axis_ry, axis_rz] = turn_axes(pose.rotate_x, pose.rotate_y);
    let at = [pose.x * aspect, pose.y, pose.z];

    let mut world = Vec::with_capacity(count);
    let mut jac = vec![[0.0f64; 3]; count * numbers];
    for (corner, &p0) in bent.points.iter().enumerate() {
        let r0 = mat3_mul_vec(&rot, p0);
        let reach = scaled(r0, s);
        world.push(add(reach, at));
        let row = &mut jac[corner * numbers..(corner + 1) * numbers];
        row[0] = [aspect, 0.0, 0.0];
        row[1] = [0.0, 1.0, 0.0];
        row[2] = [0.0, 0.0, 1.0];
        row[3] = scaled(r0, clip_height);
        row[4] = scaled(cross3(axis_rx, reach), D2R);
        row[5] = scaled(cross3(axis_ry, reach), D2R);
        row[6] = scaled(cross3(axis_rz, reach), D2R);
        if bent.moves.is_empty() {
            continue;
        }
        for slot in 0..4 {
            let handle = bent.slots[corner][slot];
            if handle == NO_HANDLE {
                continue;
            }
            let first = 7 + 6 * handle as usize;
            for number in 0..6 {
                let moved = mat3_mul_vec(&rot, bent.moves[corner][6 * slot + number]);
                let into = &mut row[first + number];
                *into = add(*into, scaled(moved, s));
            }
        }
    }
    (world, jac)
}

/// `mesh` bent by `handles` and posed by `pose`, with how each corner moves with each of the
/// fit's numbers: `jac[corner * n + number]`, `n = 7 + 6 * handles.len()`, the pose's seven
/// first and then `dx, dy, dz, rx, ry, rz` of each handle. `handles` are the skin's joints in
/// order; a joint past the last of them rests.
///
/// A mesh with no cage is [`pose_mesh_7dof`] whatever `handles` holds: seven numbers.
pub fn pose_mesh_cage(
    mesh: &LocalMesh,
    clip_height: f64,
    aspect: f64,
    pose: RigidPose7,
    handles: &[HandleDelta],
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let Some(skin) = &mesh.skin else {
        return pose_mesh_7dof(mesh, clip_height, aspect, pose);
    };
    let bent = bend(mesh, skin, clip_height, handles, true);
    pose_bent(&bent, handles.len(), clip_height, aspect, pose)
}

/// The surface two handles share: how much of it (each corner's share of the surface times
/// both handles' shares of the corner), and its first and second moments.
struct Overlap {
    a: usize,
    b: usize,
    mass: f64,
    first: [f64; 3],
    second: [[f64; 3]; 3],
}

/// A handle as `v -> R v + t`: `R` by columns, `t`, its anchor turned, and its turn's axes.
struct Placed {
    columns: [[f64; 3]; 3],
    t: [f64; 3],
    anchor_turned: [f64; 3],
    axes: [[f64; 3]; 3],
}

/// What a fit holds of a cage that does not change while it runs.
struct CageModel {
    /// Each corner's share of the surface: a third of every triangle it is a corner of.
    mass: Vec<f64>,
    /// The middle of the surface.
    centre: [f64; 3],
    /// The surface's mean squared distance from its middle.
    spread_sq: f64,
    /// How much of the surface each handle moves.
    handle_mass: Vec<f64>,
    overlaps: Vec<Overlap>,
}

impl CageModel {
    fn of(mesh: &LocalMesh, skin: &CageSkin) -> Self {
        let count = mesh.points.len();
        let handles = skin.anchors.len();
        let mut mass = vec![0.0f64; count];
        for &[a, b, c] in &mesh.triangles {
            let (pa, pb, pc) = (
                mesh.points[a as usize],
                mesh.points[b as usize],
                mesh.points[c as usize],
            );
            let normal = cross3(sub(pb, pa), sub(pc, pa));
            let third = dot3(normal, normal).sqrt() / 6.0;
            for corner in [a, b, c] {
                mass[corner as usize] += third;
            }
        }
        let total: f64 = mass.iter().sum();
        if total > 1e-300 {
            for share in &mut mass {
                *share /= total;
            }
        } else {
            mass.fill(1.0 / count.max(1) as f64);
        }
        let mut centre = [0.0; 3];
        for (share, at) in mass.iter().zip(&mesh.points) {
            centre = add(centre, scaled(*at, *share));
        }
        let spread_sq = mass
            .iter()
            .zip(&mesh.points)
            .map(|(share, at)| {
                let from = sub(*at, centre);
                share * dot3(from, from)
            })
            .sum::<f64>()
            .max(1e-12);

        let mut handle_mass = vec![0.0f64; handles];
        let mut overlaps: BTreeMap<(usize, usize), Overlap> = BTreeMap::new();
        for corner in 0..count {
            let mut held = [(0usize, 0.0f64); 4];
            let mut holders = 0;
            let mut all = 0.0;
            for slot in 0..4 {
                let weight = f64::from(skin.weights[corner][slot]);
                let joint = skin.joints[corner][slot] as usize;
                if weight == 0.0 || joint >= handles {
                    continue;
                }
                held[holders] = (joint, weight);
                holders += 1;
                all += weight;
            }
            if all <= 1e-9 {
                continue;
            }
            let at = mesh.points[corner];
            for &(joint, weight) in &held[..holders] {
                handle_mass[joint] += mass[corner] * weight / all;
            }
            for first in 0..holders {
                for second in first + 1..holders {
                    let ((ja, wa), (jb, wb)) = (held[first], held[second]);
                    if ja == jb {
                        continue;
                    }
                    let shared = mass[corner] * (wa / all) * (wb / all);
                    let overlap =
                        overlaps
                            .entry((ja.min(jb), ja.max(jb)))
                            .or_insert_with(|| Overlap {
                                a: ja.min(jb),
                                b: ja.max(jb),
                                mass: 0.0,
                                first: [0.0; 3],
                                second: [[0.0; 3]; 3],
                            });
                    overlap.mass += shared;
                    for i in 0..3 {
                        overlap.first[i] += shared * at[i];
                        for j in 0..3 {
                            overlap.second[i][j] += shared * at[i] * at[j];
                        }
                    }
                }
            }
        }
        Self {
            mass,
            centre,
            spread_sq,
            handle_mass,
            overlaps: overlaps.into_values().collect(),
        }
    }

    /// How unalike handles move the surface they share, `Σ_v A_v Σ_{k<l} w_vk w_vl
    /// |T_k(v) − T_l(v)|²`, and how it changes with each handle's six numbers. Nothing where
    /// every handle is one rigid motion, whichever, so it does not tell the shapes of one
    /// picture apart.
    fn unalike(
        &self,
        skin: &CageSkin,
        clip_height: f64,
        handles: &[HandleDelta],
    ) -> (f64, Vec<f64>) {
        let per_height = 1.0 / clip_height.max(1e-9);
        let mut grad = vec![0.0; 6 * handles.len()];
        let placed: Vec<Placed> = handles
            .iter()
            .zip(&skin.anchors)
            .map(|(handle, &anchor)| {
                let [rx, ry, rz] = handle.turn;
                let q = turn_of(rx, ry, rz);
                let columns = [
                    turned(q, [1.0, 0.0, 0.0]),
                    turned(q, [0.0, 1.0, 0.0]),
                    turned(q, [0.0, 0.0, 1.0]),
                ];
                let anchor_turned = turned(q, anchor);
                let t = [0, 1, 2].map(|i| anchor[i] + handle.by[i] * per_height - anchor_turned[i]);
                Placed {
                    columns,
                    t,
                    anchor_turned,
                    axes: turn_axes(rx, ry),
                }
            })
            .collect();
        let mut energy = 0.0;
        for overlap in &self.overlaps {
            let (Some(a), Some(b)) = (placed.get(overlap.a), placed.get(overlap.b)) else {
                continue;
            };
            // D = R_a − R_b by columns, Δ = t_a − t_b.
            let d = [0, 1, 2].map(|col| sub(a.columns[col], b.columns[col]));
            let delta = sub(a.t, b.t);
            // D·S by columns, D·m, then F = D·S + Δ mᵀ and h = D·m + mass·Δ.
            let ds = [0, 1, 2].map(|col| {
                let mut column = [0.0; 3];
                for (k, d_col) in d.iter().enumerate() {
                    column = add(column, scaled(*d_col, overlap.second[k][col]));
                }
                column
            });
            let mut dm = [0.0; 3];
            for (k, d_col) in d.iter().enumerate() {
                dm = add(dm, scaled(*d_col, overlap.first[k]));
            }
            let f = [0, 1, 2].map(|col| add(ds[col], scaled(delta, overlap.first[col])));
            let h = add(dm, scaled(delta, overlap.mass));
            energy += (0..3).map(|col| dot3(ds[col], d[col])).sum::<f64>()
                + 2.0 * dot3(delta, dm)
                + overlap.mass * dot3(delta, delta);
            for (handle, of, sign) in [(overlap.a, a, 1.0), (overlap.b, b, -1.0)] {
                let mut lever = [0.0; 3];
                for col in 0..3 {
                    lever = add(lever, cross3(of.columns[col], f[col]));
                }
                let lever = sub(lever, cross3(of.anchor_turned, h));
                for axis in 0..3 {
                    grad[6 * handle + axis] += sign * 2.0 * h[axis] * per_height;
                    grad[6 * handle + 3 + axis] += sign * 2.0 * D2R * dot3(of.axes[axis], lever);
                }
            }
        }
        (energy, grad)
    }

    /// How far `bent` is from the slice the fit keeps to. `about` is the one axis a pose that
    /// keeps its tilt and roll can turn the mesh about; none where it can turn it any way.
    fn residual(
        &self,
        rest: &[[f64; 3]],
        bent: &[[f64; 3]],
        about: Option<[f64; 3]>,
    ) -> GaugeResidual {
        let (mut moved, mut turned, mut spread) = ([0.0; 3], [0.0; 3], 0.0);
        for ((share, at), to) in self.mass.iter().zip(rest).zip(bent) {
            let by = sub(*to, *at);
            let from = sub(*at, self.centre);
            moved = add(moved, scaled(by, *share));
            turned = add(turned, scaled(cross3(from, by), *share));
            spread += share * dot3(from, by);
        }
        let rotation = match about {
            Some(axis) => dot3(turned, axis).abs(),
            None => dot3(turned, turned).sqrt(),
        };
        GaugeResidual {
            translation: dot3(moved, moved).sqrt() / self.spread_sq.sqrt(),
            rotation: rotation / self.spread_sq,
            dilation: spread / self.spread_sq,
        }
    }
}

/// Which turns of the whole mesh a pose can take up: any, or only those about one axis of the
/// mesh (the one its `rotate_y` turns it about, where tilt and roll are not fitted).
#[derive(Clone, Copy)]
enum Turns {
    Any,
    About([f64; 3]),
}

impl Turns {
    /// What a pose whose tilt and roll are `rotate_x` and `rotation` can take up: with them
    /// held, `Ry(ry)·Rx·Rz·G = Ry(ry')·Rx·Rz` only for a `G` about `(Rx·Rz)ᵀ e_y`.
    fn of(allow_tilt_roll: bool, rotate_x: f64, rotation: f64) -> Self {
        if allow_tilt_roll {
            return Self::Any;
        }
        let (sx, cx) = rotate_x.to_radians().sin_cos();
        let (sz, cz) = rotation.to_radians().sin_cos();
        Self::About([cx * sz, cx * cz, -sx])
    }

    fn axis(self) -> Option<[f64; 3]> {
        match self {
            Self::Any => None,
            Self::About(axis) => Some(axis),
        }
    }
}

/// A rigid motion of the mesh in its own axes: `v -> turn (v − from) + to`.
struct Motion {
    turn: Q,
    from: [f64; 3],
    to: [f64; 3],
}

/// Every handle with `motion` taken out of it: `T_k` becomes `motion⁻¹ ∘ T_k`.
fn handles_less(skin: &CageSkin, clip_height: f64, motion: &Motion, handles: &mut [HandleDelta]) {
    let height = clip_height.max(1e-9);
    let back = conj(motion.turn);
    for (handle, &anchor) in handles.iter_mut().zip(&skin.anchors) {
        let [rx, ry, rz] = handle.turn;
        handle.turn = angles_of(qmul(back, turn_of(rx, ry, rz)));
        let reached = [0, 1, 2].map(|i| anchor[i] + handle.by[i] / height - motion.to[i]);
        let now = turned(back, reached);
        handle.by = [0, 1, 2].map(|i| (now[i] + motion.from[i] - anchor[i]) * height);
    }
}

/// A pose with `motion` put into it: `M` becomes `M ∘ motion`.
fn pose_with(clip_height: f64, aspect: f64, motion: &Motion, pose: [f64; 7]) -> [f64; 7] {
    let s = (clip_height * pose[3]).max(1e-4);
    let (rx, ry, rz) = (
        pose[4].to_radians(),
        pose[5].to_radians(),
        pose[6].to_radians(),
    );
    let carried = sub(motion.to, turned(motion.turn, motion.from));
    let by = scaled(gauge_rotate(carried, rx, ry, rz), s);
    let [tilt, pan, roll] = angles_of(qmul(turn_of(pose[4], pose[5], pose[6]), motion.turn));
    [
        pose[0] + by[0] / aspect.max(1e-9),
        pose[1] + by[1],
        pose[2] + by[2],
        pose[3],
        tilt,
        pan,
        roll,
    ]
}

/// The unit eigenvector of a symmetric 4×4 matrix's largest eigenvalue (cyclic Jacobi, at most
/// 64 sweeps), with its first component not below zero.
fn top_eigenvector4(a: [[f64; 4]; 4]) -> Q {
    let (_, vectors) = symmetric_eigen_sweeps(a.as_flattened(), 4, 64);
    let q = [vectors[3], vectors[7], vectors[11], vectors[15]];
    let length = dot4(q, q).sqrt().max(1e-300);
    let sign = if q[0] < 0.0 { -1.0 } else { 1.0 };
    q.map(|x| sign * x / length)
}

/// The rigid motion nearest a bent mesh, weighing each corner by its share of the surface:
/// the middle of the rest surface goes to the middle of the bent one, turned the way that
/// leaves the least squared distance between the two (Horn's closed form; about one axis
/// where the pose can take up no other turn). The second value is that turn about the axis,
/// in degrees, where there is one.
fn nearest_motion(
    model: &CageModel,
    rest: &[[f64; 3]],
    bent: &[[f64; 3]],
    turns: Turns,
) -> (Motion, f64) {
    let mut to = [0.0; 3];
    for (share, at) in model.mass.iter().zip(bent) {
        to = add(to, scaled(*at, *share));
    }
    let from = model.centre;
    let (turn, about_deg) = match turns {
        Turns::Any => {
            // S[a][b] = Σ A p_a q_b, p the rest corner and q the bent one about their middles.
            let mut s = [[0.0f64; 3]; 3];
            for ((share, at), now) in model.mass.iter().zip(rest).zip(bent) {
                let (p, q) = (sub(*at, from), sub(*now, to));
                for (a, row) in s.iter_mut().enumerate() {
                    for (b, cell) in row.iter_mut().enumerate() {
                        *cell += share * p[a] * q[b];
                    }
                }
            }
            let n = [
                [
                    s[0][0] + s[1][1] + s[2][2],
                    s[1][2] - s[2][1],
                    s[2][0] - s[0][2],
                    s[0][1] - s[1][0],
                ],
                [
                    s[1][2] - s[2][1],
                    s[0][0] - s[1][1] - s[2][2],
                    s[0][1] + s[1][0],
                    s[2][0] + s[0][2],
                ],
                [
                    s[2][0] - s[0][2],
                    s[0][1] + s[1][0],
                    -s[0][0] + s[1][1] - s[2][2],
                    s[1][2] + s[2][1],
                ],
                [
                    s[0][1] - s[1][0],
                    s[2][0] + s[0][2],
                    s[1][2] + s[2][1],
                    -s[0][0] - s[1][1] + s[2][2],
                ],
            ];
            (top_eigenvector4(n), 0.0)
        }
        Turns::About(axis) => {
            let (mut along, mut across) = (0.0, 0.0);
            for ((share, at), now) in model.mass.iter().zip(rest).zip(bent) {
                let (p, q) = (sub(*at, from), sub(*now, to));
                along += share * (dot3(p, q) - dot3(axis, p) * dot3(axis, q));
                across += share * dot3(axis, cross3(p, q));
            }
            let angle = across.atan2(along);
            let (half_sin, half_cos) = (0.5 * angle).sin_cos();
            (
                [
                    half_cos,
                    axis[0] * half_sin,
                    axis[1] * half_sin,
                    axis[2] * half_sin,
                ],
                angle.to_degrees(),
            )
        }
    };
    (Motion { turn, from, to }, about_deg)
}

/// Takes the rigid motion nearest the bent mesh out of the handles and puts it into the pose,
/// which leaves every posed corner where it was and the bend with no rigid motion in it
/// ([`GaugeResidual`]). A turn that would tilt or roll the pose past what the rigid fit
/// allows it (65°) is left in the handles; the move is taken out all the same.
fn regauge(
    mesh: &LocalMesh,
    skin: &CageSkin,
    model: &CageModel,
    clip_height: f64,
    aspect: f64,
    turns: Turns,
    numbers: &mut [f64],
) {
    let mut handles = handles_of(&numbers[7..]);
    let bent = bend(mesh, skin, clip_height, &handles, false);
    let (mut motion, about_deg) = nearest_motion(model, &mesh.points, &bent.points, turns);
    let mut pose = [0.0; 7];
    pose.copy_from_slice(&numbers[..7]);
    let mut next = pose_with(clip_height, aspect, &motion, pose);
    match turns {
        Turns::About(_) => {
            // The pose's tilt and roll are held: what it takes up is all in `rotate_y`.
            next[4] = pose[4];
            next[5] = wrap_deg(pose[5] + about_deg);
            next[6] = pose[6];
        }
        Turns::Any if next[4].abs() > TURN_LIMIT || next[6].abs() > TURN_LIMIT => {
            motion.turn = [1.0, 0.0, 0.0, 0.0];
            next = pose_with(clip_height, aspect, &motion, pose);
            next[4] = pose[4];
            next[5] = pose[5];
            next[6] = pose[6];
        }
        Turns::Any => {}
    }
    handles_less(skin, clip_height, &motion, &mut handles);
    numbers[..7].copy_from_slice(&next);
    for (slot, handle) in numbers[7..].as_chunks_mut::<6>().0.iter_mut().zip(&handles) {
        slot[..3].copy_from_slice(&handle.by);
        slot[3..].copy_from_slice(&handle.turn);
    }
}

/// The handles a fit's numbers past the pose's seven hold.
fn handles_of(numbers: &[f64]) -> Vec<HandleDelta> {
    numbers
        .as_chunks::<6>()
        .0
        .iter()
        .map(|six| HandleDelta {
            by: [six[0], six[1], six[2]],
            turn: [six[3], six[4], six[5]],
        })
        .collect()
}

/// A pose and handles as a fit's numbers.
fn numbers_of(pose: RigidPose7, handles: &[HandleDelta]) -> Vec<f64> {
    let mut numbers = pose.to_array().to_vec();
    for handle in handles {
        numbers.extend(handle.by);
        numbers.extend(handle.turn);
    }
    numbers
}

/// The directions among the handles' numbers that only move the whole mesh, which the pose
/// does: moving every handle one way, and turning them all about the surface's middle. A
/// gradient or a step is kept off them, measured by how much of the surface each handle
/// moves (`W`: a handle's share of the surface, times the squared length a unit of each of
/// its numbers moves that share by).
struct Gauge(gauge_geom::gauge::GaugeConnection);

impl Gauge {
    /// The directions at `handles`.
    fn at(
        skin: &CageSkin,
        model: &CageModel,
        clip_height: f64,
        handles: &[HandleDelta],
        turns: Turns,
    ) -> Self {
        let height = clip_height.max(1e-9);
        let count = handles.len();
        let mut weight = vec![0.0; 6 * count];
        for k in 0..count {
            let share = model.handle_mass.get(k).copied().unwrap_or(0.0).max(1e-9);
            for axis in 0..3 {
                weight[6 * k + axis] = share / (height * height);
                weight[6 * k + 3 + axis] = share * model.spread_sq * D2R * D2R;
            }
        }
        let mut columns: Vec<Vec<f64>> = Vec::with_capacity(6);
        for axis in 0..3 {
            let mut column = vec![0.0; 6 * count];
            for k in 0..count {
                column[6 * k + axis] = height;
            }
            columns.push(column);
        }
        let about: Vec<[f64; 3]> = match turns {
            Turns::Any => vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            Turns::About(axis) => vec![axis],
        };
        for omega in about {
            let mut column = vec![0.0; 6 * count];
            for (k, handle) in handles.iter().enumerate() {
                let reached = [0, 1, 2].map(|i| skin.anchors[k][i] + handle.by[i] / height);
                let swept = cross3(omega, sub(reached, model.centre));
                // The rates of `rx, ry, rz` whose axes add up to `omega`.
                let (sx, cx) = handle.turn[0].to_radians().sin_cos();
                let (sy, cy) = handle.turn[1].to_radians().sin_cos();
                let rate_x = cy * omega[0] - sy * omega[2];
                let rate_z = if cx.abs() > 1e-3 {
                    (sy * omega[0] + cy * omega[2]) / cx
                } else {
                    0.0
                };
                let rate_y = omega[1] + sx * rate_z;
                for axis in 0..3 {
                    column[6 * k + axis] = height * swept[axis];
                }
                column[6 * k + 3] = rate_x / D2R;
                column[6 * k + 4] = rate_y / D2R;
                column[6 * k + 5] = rate_z / D2R;
            }
            columns.push(column);
        }
        Self(gauge_geom::gauge::GaugeConnection::from_weighted(
            weight, columns,
        ))
    }

    /// A gradient with what it has along the directions taken off: `g − W G (Gᵀ g)`.
    fn off_gradient(&self, grad: &mut [f64]) {
        self.0.project_gradient(grad);
    }

    /// A step with what it has along the directions taken off: `Δ − G (Gᵀ W Δ)`.
    fn off_step(&self, step: &mut [f64]) {
        self.0.project_step(step);
    }
}

/// One fit of a pose and a cage's handles to one silhouette.
struct Stage<'a> {
    mesh: &'a LocalMesh,
    skin: &'a CageSkin,
    model: &'a CageModel,
    cam: &'a AdjointCamera,
    target: &'a TargetSdf,
    clip_height: f64,
    /// The pose the clip had before any fit, which the rigid fit's bounds and its hold on
    /// `scale` are about.
    init: RigidPose7,
    allow_tilt_roll: bool,
    iterations: usize,
    /// The keyframe before as it was fitted, and how the picture moved from it to this one:
    /// what the surface inside the silhouette is held to. None for a keyframe with none before.
    interior: Option<&'a InteriorPrevState<'a>>,
}

/// What a silhouette and everything that holds the handles make of one set of numbers.
struct Judged {
    eval: ReynoldsEval,
    /// What holds the pose and the handles, and how it changes with each number.
    held: f64,
    held_grad: Vec<f64>,
}

/// Where a [`Stage`] ended: the best numbers it reached, their silhouette's score, what they
/// cost with everything that holds them, and how many steps it took.
struct Fitted {
    numbers: Vec<f64>,
    score: MaskScore,
    total: f64,
    iterations: usize,
}

impl Stage<'_> {
    fn turns(&self, numbers: &[f64]) -> Turns {
        Turns::of(self.allow_tilt_roll, numbers[4], numbers[6])
    }

    /// How much a mesh the target's size costs the silhouette when it is off by its own
    /// length: the target's diagonal in pixels cubed, over the picture's pixels.
    fn data_scale(&self) -> f64 {
        let (w, h) = (self.cam.width as f64, self.cam.height as f64);
        mask_bbox_norm(&self.target.mask).map_or(1.0, |[x0, y0, x1, y1]| {
            let diagonal = ((x1 - x0) * w).hypot((y1 - y0) * h);
            (diagonal.powi(3) / (w * h).max(1.0)).max(1e-3)
        })
    }

    fn judge(&self, numbers: &[f64], data_scale: f64) -> Judged {
        let count = self.skin.anchors.len();
        let total = 7 + 6 * count;
        let mut pose = [0.0; 7];
        pose.copy_from_slice(&numbers[..7]);
        let rigid_pose = RigidPose7::from_array(pose);
        let handles = handles_of(&numbers[7..]);
        let bent = bend(self.mesh, self.skin, self.clip_height, &handles, true);
        let (world, rot) = pose_bent_world(&bent, self.clip_height, self.cam.aspect(), rigid_pose);
        let (mut energy, mut g_vert, mask, score, zbuf) = eval_reynolds_vertex_adjoints(
            &world,
            &self.mesh.triangles,
            self.cam,
            self.target,
            false,
        );
        if let Some(interior) = self.interior {
            let (inside_energy, _, _) = eval_interior_motion_vertex_adjoints_scaled(
                interior,
                &world,
                self.cam,
                &zbuf,
                [1.0, 1.0],
                &mut g_vert,
            );
            energy += inside_energy;
        }
        let grad = contract_bent_adjoints(
            &bent,
            count,
            self.clip_height,
            self.cam.aspect(),
            rigid_pose,
            &rot,
            &g_vert,
        );
        let eval = ReynoldsEval {
            energy,
            grad,
            mask,
            score,
            zbuf,
        };

        let mut held = 0.0;
        let mut held_grad = vec![0.0; total];
        // The pose, as the rigid fit holds it.
        let s0 = self.init.scale.max(0.1);
        let log_scale = (numbers[3] / s0).ln();
        held += 0.002 * log_scale * log_scale;
        held_grad[3] += 0.004 * log_scale / numbers[3].max(0.05);
        if self.allow_tilt_roll {
            held += 0.75e-5 * (numbers[4] * numbers[4] + numbers[6] * numbers[6]);
            held_grad[4] += 1.5e-5 * numbers[4];
            held_grad[6] += 1.5e-5 * numbers[6];
        }
        // The handles: alike where they share corners, near rest, and not spreading together.
        let height = self.clip_height.max(1e-9);
        let (unalike, unalike_grad) = self.model.unalike(self.skin, self.clip_height, &handles);
        held += ALIKE * data_scale * unalike;
        for (into, from) in held_grad[7..].iter_mut().zip(&unalike_grad) {
            *into += ALIKE * data_scale * from;
        }
        for (k, handle) in handles.iter().enumerate() {
            let share = self.model.handle_mass[k];
            for axis in 0..3 {
                let moved = handle.by[axis] / height;
                let turned = handle.turn[axis] * D2R;
                held += REST
                    * data_scale
                    * share
                    * (moved * moved + self.model.spread_sq * turned * turned);
                held_grad[7 + 6 * k + axis] += REST * data_scale * share * 2.0 * moved / height;
                held_grad[7 + 6 * k + 3 + axis] +=
                    REST * data_scale * share * self.model.spread_sq * 2.0 * turned * D2R;
            }
        }
        let mut spread = 0.0;
        let mut spread_grad = vec![0.0; 6 * count];
        for (corner, (at, to)) in self.mesh.points.iter().zip(&bent.points).enumerate() {
            let from = sub(*at, self.model.centre);
            let share = self.model.mass[corner] / self.model.spread_sq;
            spread += share * dot3(from, sub(*to, *at));
            for slot in 0..4 {
                let handle = bent.slots[corner][slot];
                if handle == NO_HANDLE {
                    continue;
                }
                for number in 0..6 {
                    spread_grad[6 * handle as usize + number] +=
                        share * dot3(from, bent.moves[corner][6 * slot + number]);
                }
            }
        }
        held += 0.5 * SPREAD * data_scale * spread * spread;
        for (into, from) in held_grad[7..].iter_mut().zip(&spread_grad) {
            *into += SPREAD * data_scale * spread * from;
        }
        Judged {
            eval,
            held,
            held_grad,
        }
    }

    /// Fits from `start`, a pose and handles already on the slice the fit keeps to.
    fn run(&self, start: &[f64]) -> Fitted {
        let count = self.skin.anchors.len();
        let total = 7 + 6 * count;
        let aspect = self.cam.aspect();
        let max_iter = self.iterations.clamp(5, 160);
        let data_scale = self.data_scale();
        let init = self.init;

        // The pose's bounds and paces are the rigid fit's, the paces a share of them.
        let cz0 = self.cam.forward_depth_of(init.x, init.y, init.z).max(0.25);
        let cz_hi = (cz0 * 2.5).clamp(2.5, 36.0);
        let cz_lo = (cz0 * 0.35).clamp(0.20, cz_hi);
        let s0 = init.scale.max(0.1);
        let s_hi = (s0 * 2.2).clamp(1.2, 24.0);
        let s_lo = (s0 * 0.45).clamp(0.08, s_hi);
        let tilt_roll = if self.allow_tilt_roll { 3.0 } else { 0.0 };
        let pose_pace =
            [0.025, 0.025, 0.05, 0.03, tilt_roll, 4.5, tilt_roll].map(|p| p * POSE_PACE);
        let move_pace = MOVE_PACE * self.clip_height;
        let (beta1, beta2, eps) = (0.85f64, 0.99f64, 1e-8f64);

        let mut cur = start.to_vec();
        let mut last = self.judge(&cur, data_scale);
        let mut best_mask = last.eval.mask.clone();
        let mut best = Fitted {
            numbers: cur.clone(),
            score: last.eval.score,
            total: last.eval.energy + last.held,
            iterations: 0,
        };
        let mut m = vec![0.0f64; total];
        // One second moment for each part of the pose (where it is across the picture, how far
        // and how large, how it is turned), and for a handle's move and its turn.
        let mut v_pose = [0.0f64; 3];
        let mut v_part = vec![0.0f64; 2 * count];
        // With the surface inside held too, a silhouette that fits is not yet the fit.
        let outline_only = self.interior.is_none();
        let converged =
            |score: &MaskScore| outline_only && score.iou > 0.965 && score.chamfer < 0.006;
        if converged(&best.score) {
            return best;
        }
        for it in 1..=max_iter {
            best.iterations = it;
            let decay = 1.0 / (1.0 + 0.03 * (it as f64));
            let handles = handles_of(&cur[7..]);
            let gauge = Gauge::at(
                self.skin,
                self.model,
                self.clip_height,
                &handles,
                self.turns(&cur),
            );

            let mut grad = last.eval.grad.clone();
            self.cam
                .project_gauge_orthogonal(cur[0], cur[1], cur[2], cur[3], &mut grad[..7]);
            gauge.off_gradient(&mut grad[7..]);
            for (g, held) in grad.iter_mut().zip(&last.held_grad) {
                *g += held;
            }

            let mut step = vec![0.0f64; total];
            let b1 = 1.0 - beta1.powi(it as i32);
            let b2 = 1.0 - beta2.powi(it as i32);
            for (part, numbers) in [0..2, 2..4, 4..7].into_iter().enumerate() {
                let paced: Vec<usize> = numbers.filter(|&k| pose_pace[k] != 0.0).collect();
                if paced.is_empty() {
                    continue;
                }
                let mean_sq =
                    paced.iter().map(|&k| grad[k] * grad[k]).sum::<f64>() / paced.len() as f64;
                v_pose[part] = beta2 * v_pose[part] + (1.0 - beta2) * mean_sq;
                for k in paced {
                    m[k] = beta1 * m[k] + (1.0 - beta1) * grad[k];
                    step[k] =
                        pose_pace[k] * decay * (m[k] / b1) / ((v_pose[part] / b2).sqrt() + eps);
                }
            }
            for (part, v) in v_part.iter_mut().enumerate() {
                let first = 7 + 3 * part;
                let mean_sq = (0..3)
                    .map(|i| grad[first + i] * grad[first + i])
                    .sum::<f64>()
                    / 3.0;
                *v = beta2 * *v + (1.0 - beta2) * mean_sq;
                let pace = if part % 2 == 1 { TURN_PACE } else { move_pace };
                for i in first..first + 3 {
                    m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
                    step[i] = pace * decay * (m[i] / b1) / ((*v / b2).sqrt() + eps);
                }
            }
            self.cam
                .project_gauge_step_orthogonal(cur[0], cur[1], cur[2], cur[3], &mut step[..7]);
            gauge.off_step(&mut step[7..]);

            let mut cand = cur.clone();
            for (value, by) in cand.iter_mut().zip(&step) {
                *value -= by;
            }
            cand[0] = cand[0].clamp(init.x - 2.5, init.x + 2.5);
            cand[1] = cand[1].clamp(init.y - 2.0, init.y + 2.0);
            self.cam.clamp_forward_depth(&mut cand[..7], cz_lo, cz_hi);
            cand[3] = cand[3].clamp(s_lo, s_hi);
            cand[4] = cand[4].clamp(-TURN_LIMIT, TURN_LIMIT);
            cand[5] = wrap_deg(cand[5]);
            cand[6] = cand[6].clamp(-TURN_LIMIT, TURN_LIMIT);
            for six in cand[7..].as_chunks_mut::<6>().0 {
                for by in &mut six[..3] {
                    *by = by.clamp(-self.clip_height, self.clip_height);
                }
                for turn in &mut six[3..] {
                    *turn = turn.clamp(-TURN_LIMIT, TURN_LIMIT);
                }
            }
            let turns = self.turns(&cand);
            regauge(
                self.mesh,
                self.skin,
                self.model,
                self.clip_height,
                aspect,
                turns,
                &mut cand,
            );

            let judged = self.judge(&cand, data_scale);
            let cost = judged.eval.energy + judged.held;
            if cost < best.total - 1e-6
                || (outline_only
                    && cost <= best.total + 1e-4
                    && judged.eval.score.iou > best.score.iou + 1e-4)
            {
                best.total = cost;
                best.score = judged.eval.score;
                best.numbers.clone_from(&cand);
                best_mask = judged.eval.mask.clone();
            }
            cur = cand;
            last = judged;
            if converged(&best.score) {
                break;
            }
        }
        if best.score.iou <= 0.965 {
            best.score = self.target.score_mask(&best_mask, true);
        }
        best
    }
}

/// One keyframe's silhouette and the camera that saw it.
pub(super) struct CageView<'a> {
    pub cam: &'a AdjointCamera,
    pub target: &'a TargetSdf,
}

/// A cage to fit over keyframes whose poses the rigid fit has already found.
pub(super) struct CageJob<'a> {
    /// The mesh the rigid fit ran on, with its cage.
    pub mesh: &'a LocalMesh,
    pub clip_height: f64,
    pub views: &'a [CageView<'a>],
    /// Whether a cut falls between a keyframe and the one before it.
    pub cut_before: &'a [bool],
    /// The poses the clip had before any fit.
    pub init_poses: &'a [RigidPose7],
    pub rigid_poses: &'a [RigidPose7],
    pub rigid_scores: &'a [MaskScore],
    pub allow_tilt_roll: bool,
    pub iterations: usize,
    /// How the picture moved from the keyframe before to each keyframe, where it was read:
    /// none for the first, after a cut, or where there was no picture to read.
    pub pairs: &'a [Option<InteriorMotionPair>],
}

/// A cage fitted over keyframes: each keyframe's pose, handles, score and how far its bend is
/// from the slice, and the steps taken in all.
pub(super) struct CageSolve {
    pub poses: Vec<RigidPose7>,
    pub handles: Vec<Vec<HandleDelta>>,
    pub scores: Vec<MaskScore>,
    pub gauge: Vec<GaugeResidual>,
    pub iterations: usize,
}

/// Fits the cage of `job`'s mesh at every keyframe, from the rigid fit's poses. None where
/// the mesh has no cage of two handles or more to fit.
///
/// The keyframes are fitted forward in time, each from the better of its rigid pose with the
/// handles at rest and the keyframe before it carried over, and each held to the surface the
/// keyframe before it was fitted with as well as to its own silhouette (`CageJob::pairs`). A
/// keyframe keeps the rigid fit's pose, handles at rest, where bending the mesh did not bring
/// its silhouette closer.
pub(super) fn solve_cage_4d(job: &CageJob<'_>) -> Option<CageSolve> {
    let skin = job
        .mesh
        .skin
        .as_ref()
        .filter(|skin| skin.anchors.len() >= 2)?;
    let model = CageModel::of(job.mesh, skin);
    let count = skin.anchors.len();
    let keys = job.views.len();
    let rest = vec![HandleDelta::default(); count];
    let stage = |k: usize, iterations: usize| Stage {
        mesh: job.mesh,
        skin,
        model: &model,
        cam: job.views[k].cam,
        target: job.views[k].target,
        clip_height: job.clip_height,
        init: job.init_poses[k],
        allow_tilt_roll: job.allow_tilt_roll,
        iterations,
        interior: None,
    };
    let cut = |k: usize| job.cut_before.get(k).copied().unwrap_or(false);
    // The surface of keyframe `k - 1` as `before` has it, for keyframe `k` to be held to.
    let surface = |k: usize, before: &[f64]| {
        let pair = job.pairs.get(k)?.as_ref()?;
        let mut pose = [0.0; 7];
        pose.copy_from_slice(&before[..7]);
        let bent = bend(
            job.mesh,
            skin,
            job.clip_height,
            &handles_of(&before[7..]),
            false,
        );
        let (world, _) = pose_bent_world(
            &bent,
            job.clip_height,
            job.views[k - 1].cam.aspect(),
            RigidPose7::from_array(pose),
        );
        Some(InteriorPrevState::build(
            &world,
            &job.mesh.triangles,
            job.views[k - 1].cam,
            pair,
            0.20,
            0.04,
        ))
    };
    let mut steps = 0;
    let mut fitted: Vec<Fitted> = Vec::with_capacity(keys);
    for k in 0..keys {
        let alone = numbers_of(job.rigid_poses[k], &rest);
        let follows = k > 0 && !cut(k);
        let interior = if follows {
            surface(k, &fitted[k - 1].numbers)
        } else {
            None
        };
        let start = if follows {
            // The keyframe before, moved as far as the rigid fit moved between the two.
            let mut carried = fitted[k - 1].numbers.clone();
            let (before, here) = (
                job.rigid_poses[k - 1].to_array(),
                job.rigid_poses[k].to_array(),
            );
            for number in 0..7 {
                let by = here[number] - before[number];
                carried[number] += if number >= 4 { wrap_deg(by) } else { by };
            }
            let judge = Stage {
                interior: interior.as_ref(),
                ..stage(k, 0)
            };
            let scale = judge.data_scale();
            let cost = |numbers: &[f64]| {
                let judged = judge.judge(numbers, scale);
                judged.eval.energy + judged.held
            };
            if cost(&carried) < cost(&alone) {
                carried
            } else {
                alone
            }
        } else {
            alone
        };
        let result = Stage {
            interior: interior.as_ref(),
            ..stage(k, job.iterations)
        }
        .run(&start);
        steps += result.iterations;
        fitted.push(result);
    }

    let mut solve = CageSolve {
        poses: Vec::with_capacity(keys),
        handles: Vec::with_capacity(keys),
        scores: Vec::with_capacity(keys),
        gauge: Vec::with_capacity(keys),
        iterations: steps,
    };
    for (k, result) in fitted.iter().enumerate() {
        let mut pose = [0.0; 7];
        pose.copy_from_slice(&result.numbers[..7]);
        let handles = handles_of(&result.numbers[7..]);
        if result.score.iou < job.rigid_scores[k].iou {
            solve.poses.push(job.rigid_poses[k]);
            solve.handles.push(rest.clone());
            solve.scores.push(job.rigid_scores[k]);
            solve.gauge.push(GaugeResidual::default());
            continue;
        }
        let bent = bend(job.mesh, skin, job.clip_height, &handles, false);
        let turns = Turns::of(job.allow_tilt_roll, pose[4], pose[6]);
        solve
            .gauge
            .push(model.residual(&job.mesh.points, &bent.points, turns.axis()));
        solve.poses.push(RigidPose7::from_array(pose));
        solve.handles.push(handles);
        solve.scores.push(result.score);
    }
    Some(solve)
}

/// A pose and a cage's handles fitted to one silhouette.
#[derive(Clone, Debug)]
pub struct AdjointCageResult {
    /// The rigid fit the cage's started from, as [`fit_rigid_adjoint`] gives it.
    pub rigid: AdjointRigidResult,
    /// The pose that goes with `handles`: the rigid fit's where no cage was fitted.
    pub pose: RigidPose7,
    /// One for each of the cage's handles in order; none where the mesh has no cage of two
    /// handles or more, or bending it did not bring its silhouette closer.
    pub handles: Vec<HandleDelta>,
    pub after: MaskScore,
    pub gauge: GaugeResidual,
    /// The steps the cage's fit took after the rigid fit's.
    pub iterations: usize,
    pub elapsed_ms: u64,
    /// `set <clip> x=.. .. handles=".."`: the rigid fit's own script where no cage was fitted.
    pub script: String,
}

/// [`fit_rigid_adjoint`], and then the cage of a mesh that has one fitted from where that
/// ended. A mesh with no cage of two handles or more gets the rigid fit and nothing else.
pub fn fit_cage_adjoint(
    mesh: &LocalMesh,
    cam: &AdjointCamera,
    target: &TargetSdf,
    opts: &RigidFitOptions<'_>,
) -> AdjointCageResult {
    let started = Instant::now();
    let rigid = fit_rigid_adjoint(mesh, cam, target, opts);
    let lod = (mesh.triangles.len() > 1_800).then(|| mesh.decimate_for_fit(1_800));
    let fit_mesh = lod.as_ref().unwrap_or(mesh);
    let view = [CageView { cam, target }];
    let solve = solve_cage_4d(&CageJob {
        mesh: fit_mesh,
        clip_height: opts.clip_height,
        views: &view,
        cut_before: &[false],
        init_poses: &[opts.init],
        rigid_poses: &[rigid.pose],
        rigid_scores: &[rigid.after],
        allow_tilt_roll: opts.allow_tilt_roll,
        iterations: opts.iterations,
        pairs: &[None],
    });
    let bent = solve.filter(|solve| {
        solve.handles[0]
            .iter()
            .any(|h| *h != HandleDelta::default())
    });
    let Some(solve) = bent else {
        return AdjointCageResult {
            pose: rigid.pose,
            handles: Vec::new(),
            after: rigid.after,
            gauge: GaugeResidual::default(),
            iterations: 0,
            elapsed_ms: started.elapsed().as_millis() as u64,
            script: rigid.script.clone(),
            rigid,
        };
    };
    let pose = solve.poses[0];
    let script = format!(
        "{} handles=\"{}\"",
        pose_script(opts.clip_id, pose, opts.allow_tilt_roll),
        handles_text(&solve.handles[0]),
    );
    AdjointCageResult {
        rigid,
        pose,
        handles: solve.handles[0].clone(),
        after: solve.scores[0],
        gauge: solve.gauge[0],
        iterations: solve.iterations,
        elapsed_ms: started.elapsed().as_millis() as u64,
        script,
    }
}

/// `set <clip> x=.. y=.. z=.. scale=.. [rotate_x=..] rotate_y=.. [rotation=..]`, as the rigid
/// fit writes a pose.
fn pose_script(clip_id: &str, pose: RigidPose7, allow_tilt_roll: bool) -> String {
    let r4 = |x: f64| (x * 10_000.0).round() / 10_000.0 + 0.0;
    let r2 = |x: f64| (x * 100.0).round() / 100.0 + 0.0;
    if allow_tilt_roll {
        format!(
            "set {clip_id} x={} y={} z={} scale={} rotate_x={} rotate_y={} rotation={}",
            r4(pose.x),
            r4(pose.y),
            r4(pose.z),
            r4(pose.scale),
            r2(pose.rotate_x),
            r2(pose.rotate_y),
            r2(pose.rotation),
        )
    } else {
        format!(
            "set {clip_id} x={} y={} z={} scale={} rotate_y={}",
            r4(pose.x),
            r4(pose.y),
            r4(pose.z),
            r4(pose.scale),
            r2(pose.rotate_y),
        )
    }
}

/// Handles as a clip's `handles` holds them, each named by its joint's number: moves to four
/// places and turns to two, as the rigid fit writes a pose.
pub fn handles_text(handles: &[HandleDelta]) -> String {
    let r4 = |x: f64| (x * 10_000.0).round() / 10_000.0 + 0.0;
    let r2 = |x: f64| (x * 100.0).round() / 100.0 + 0.0;
    let written: Vec<gauge_model::handles::Handle> = handles
        .iter()
        .enumerate()
        .map(|(joint, handle)| gauge_model::handles::Handle {
            target: joint.to_string(),
            by: handle.by.map(r4),
            turn: Some(handle.turn.map(r2)),
        })
        .collect();
    gauge_model::handles::print(&written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proxy::BinaryMask;

    /// A bar one unit tall, `0.2` by `0.14` across, in `rings` rings of four corners, with
    /// `handles` handles spread along its middle. A corner hangs on the handles nearest it,
    /// more on a nearer one, its weights adding to one.
    fn bar(handles: usize, rings: usize) -> LocalMesh {
        let across = [[-0.1, -0.07], [0.1, -0.07], [0.1, 0.07], [-0.1, 0.07]];
        let mut raw = Vec::new();
        for ring in 0..=rings {
            let y = -0.5 + ring as f64 / rings as f64;
            for [x, z] in across {
                raw.push([x, y, z]);
            }
        }
        let mut triangles = Vec::new();
        for ring in 0..rings as u32 {
            for side in 0..4u32 {
                let (a, b) = (4 * ring + side, 4 * ring + (side + 1) % 4);
                triangles.push([a, b, a + 4]);
                triangles.push([b, b + 4, a + 4]);
            }
        }
        let top = 4 * rings as u32;
        triangles.extend([
            [0, 2, 1],
            [0, 3, 2],
            [top, top + 1, top + 2],
            [top, top + 2, top + 3],
        ]);
        let anchors: Vec<[f64; 3]> = (0..handles)
            .map(|k| {
                let y = if handles == 1 {
                    0.0
                } else {
                    -0.4 + 0.8 * k as f64 / (handles - 1) as f64
                };
                [0.0, y, 0.0]
            })
            .collect();
        let reach = 0.45 * 0.8 / handles.max(2) as f64;
        let (mut joints, mut weights) = (Vec::new(), Vec::new());
        for at in &raw {
            let mut near: Vec<(usize, f64)> = anchors
                .iter()
                .enumerate()
                .map(|(k, anchor)| (k, (-((at[1] - anchor[1]) / reach).powi(2)).exp()))
                .collect();
            near.sort_by(|a, b| b.1.total_cmp(&a.1));
            near.truncate(4);
            let all: f64 = near.iter().map(|(_, w)| w).sum();
            let (mut j, mut w) = ([0u16; 4], [0f32; 4]);
            for (slot, (k, share)) in near.iter().enumerate() {
                j[slot] = *k as u16;
                w[slot] = (share / all) as f32;
            }
            joints.push(j);
            weights.push(w);
        }
        let names = (0..handles).map(|k| format!("handle_{k}")).collect();
        LocalMesh::from_gauge_cage(&raw, &triangles, joints, weights, &anchors, names).unwrap()
    }

    /// Numbers in `-1..1`, the same every run.
    struct Dice(u64);

    impl Dice {
        fn roll(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }

        fn handles(&mut self, count: usize, by: f64, turn: f64) -> Vec<HandleDelta> {
            (0..count)
                .map(|_| HandleDelta {
                    by: [0, 1, 2].map(|_| by * self.roll()),
                    turn: [0, 1, 2].map(|_| turn * self.roll()),
                })
                .collect()
        }

        fn pose(&mut self) -> RigidPose7 {
            RigidPose7 {
                x: 0.3 * self.roll(),
                y: 0.3 * self.roll(),
                z: 1.5 + 0.5 * self.roll(),
                scale: 1.0 + 0.3 * self.roll(),
                rotate_x: 40.0 * self.roll(),
                rotate_y: 170.0 * self.roll(),
                rotation: 40.0 * self.roll(),
            }
        }
    }

    fn farthest(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(p, q)| (0..3).map(move |i| (p[i] - q[i]).abs()))
            .fold(0.0, f64::max)
    }

    /// Every one of the `7 + 6K` columns of the posed corners' Jacobian is what central
    /// differences of the posed corners give, to a millionth of the column's own size.
    #[test]
    fn every_column_of_the_bent_corners_jacobian_matches_central_differences() {
        let mesh = bar(3, 12);
        let (height, aspect) = (0.6, 16.0 / 9.0);
        let mut dice = Dice(7);
        for _ in 0..4 {
            let pose = dice.pose();
            let handles = dice.handles(3, 0.08, 50.0);
            let numbers = numbers_of(pose, &handles);
            let (_, jac) = pose_mesh_cage(&mesh, height, aspect, pose, &handles);
            let total = numbers.len();
            assert_eq!(total, 25);
            assert_eq!(jac.len(), mesh.points.len() * total);
            let at = |numbers: &[f64]| {
                let mut seven = [0.0; 7];
                seven.copy_from_slice(&numbers[..7]);
                let handles = handles_of(&numbers[7..]);
                pose_mesh_cage(
                    &mesh,
                    height,
                    aspect,
                    RigidPose7::from_array(seven),
                    &handles,
                )
                .0
            };
            for number in 0..total {
                let step = 1e-5;
                let (mut up, mut down) = (numbers.clone(), numbers.clone());
                up[number] += step;
                down[number] -= step;
                let (up, down) = (at(&up), at(&down));
                let (mut size, mut off) = (0.0f64, 0.0f64);
                for corner in 0..mesh.points.len() {
                    let told = jac[corner * total + number];
                    for i in 0..3 {
                        let measured = (up[corner][i] - down[corner][i]) / (2.0 * step);
                        size = size.max(told[i].abs());
                        off = off.max((told[i] - measured).abs());
                    }
                }
                assert!(size > 1e-6, "column {number} moves nothing");
                assert!(
                    off <= 1e-6 * size,
                    "column {number}: off by {off:e} of {size:e}"
                );
            }
        }
    }

    /// Any rigid motion taken out of every handle and put into the pose leaves every posed
    /// corner where it was: the two are one shape.
    #[test]
    fn handles_and_pose_moved_along_the_orbit_place_every_corner_the_same() {
        let mesh = bar(4, 10);
        let skin = mesh.skin.as_ref().unwrap();
        let (height, aspect) = (0.55, 1.6);
        let mut dice = Dice(11);
        for case in 0..200 {
            let pose = dice.pose();
            let mut handles = dice.handles(4, 0.15, 60.0);
            let (before, _) = pose_mesh_cage(&mesh, height, aspect, pose, &handles);
            // Any turn at all, about any axis, and any move.
            let axis = [dice.roll(), dice.roll(), dice.roll()];
            let length = dot3(axis, axis).sqrt().max(1e-9);
            let (half_sin, half_cos) = (0.5 * PI * dice.roll()).sin_cos();
            let motion = Motion {
                turn: [
                    half_cos,
                    half_sin * axis[0] / length,
                    half_sin * axis[1] / length,
                    half_sin * axis[2] / length,
                ],
                from: [0.3 * dice.roll(), 0.3 * dice.roll(), 0.3 * dice.roll()],
                to: [0.3 * dice.roll(), 0.3 * dice.roll(), 0.3 * dice.roll()],
            };
            handles_less(skin, height, &motion, &mut handles);
            let moved = pose_with(height, aspect, &motion, pose.to_array());
            let (after, _) = pose_mesh_cage(
                &mesh,
                height,
                aspect,
                RigidPose7::from_array(moved),
                &handles,
            );
            let off = farthest(&before, &after);
            assert!(off < 1e-9, "case {case}: corners moved by {off:e}");
        }
    }

    /// After a re-gauge the bend has no rigid motion in it (both Eckart sums under `1e-9`)
    /// and every posed corner is where it was; a pose whose tilt and roll are held keeps
    /// them, and takes up the turn about its one free axis.
    #[test]
    fn a_regauge_reaches_the_slice_and_moves_no_corner() {
        let mesh = bar(3, 12);
        let skin = mesh.skin.as_ref().unwrap();
        let model = CageModel::of(&mesh, skin);
        let (height, aspect) = (0.6, 16.0 / 9.0);
        let mut dice = Dice(23);
        for case in 0..60 {
            let free = case % 2 == 0;
            let mut pose = dice.pose();
            if free {
                pose.rotate_x *= 0.5;
                pose.rotation *= 0.5;
            }
            let handles = dice.handles(3, 0.1, 35.0);
            let turns = Turns::of(free, pose.rotate_x, pose.rotation);
            let bent = bend(&mesh, skin, height, &handles, false);
            let before = model.residual(&mesh.points, &bent.points, turns.axis());
            assert!(
                before.translation > 1e-4 && before.rotation > 1e-5,
                "case {case} starts on the slice: {before:?}"
            );
            let (world_before, _) = pose_mesh_cage(&mesh, height, aspect, pose, &handles);

            let mut numbers = numbers_of(pose, &handles);
            regauge(&mesh, skin, &model, height, aspect, turns, &mut numbers);
            let mut seven = [0.0; 7];
            seven.copy_from_slice(&numbers[..7]);
            let handles = handles_of(&numbers[7..]);
            let bent = bend(&mesh, skin, height, &handles, false);
            let after = model.residual(&mesh.points, &bent.points, turns.axis());
            assert!(
                after.translation < 1e-9 && after.rotation < 1e-9,
                "case {case}: {after:?}"
            );
            let (world_after, _) = pose_mesh_cage(
                &mesh,
                height,
                aspect,
                RigidPose7::from_array(seven),
                &handles,
            );
            let off = farthest(&world_before, &world_after);
            assert!(off < 1e-9, "case {case}: corners moved by {off:e}");
            if !free {
                assert_eq!(seven[4].to_bits(), pose.rotate_x.to_bits());
                assert_eq!(seven[6].to_bits(), pose.rotation.to_bits());
            }
        }
    }

    /// What holds handles alike is nothing for one rigid motion of them all, grows when one
    /// of them turns away from the rest, and changes with each number as differences say.
    #[test]
    fn handles_moving_shared_corners_alike_cost_nothing_and_the_cost_has_its_gradient() {
        let mesh = bar(3, 12);
        let skin = mesh.skin.as_ref().unwrap();
        let model = CageModel::of(&mesh, skin);
        let height = 0.6;
        let mut dice = Dice(5);

        let mut together = vec![HandleDelta::default(); 3];
        let motion = Motion {
            turn: turn_of(20.0, -35.0, 50.0),
            from: [0.1, -0.2, 0.05],
            to: [-0.3, 0.1, 0.2],
        };
        // The inverse of a motion taken out of handles at rest is one motion in them all.
        handles_less(skin, height, &motion, &mut together);
        let (cost, _) = model.unalike(skin, height, &together);
        assert!(cost.abs() < 1e-12, "one rigid motion costs {cost:e}");

        let mut bent = together.clone();
        bent[2].turn[2] += 30.0;
        let (apart, _) = model.unalike(skin, height, &bent);
        assert!(apart > 1e-4, "a handle turned away costs {apart:e}");

        let handles = dice.handles(3, 0.08, 40.0);
        let numbers = numbers_of(RigidPose7::from_array([0.0; 7]), &handles);
        let (_, grad) = model.unalike(skin, height, &handles);
        for number in 0..18 {
            let step = 1e-5;
            let (mut up, mut down) = (numbers.clone(), numbers.clone());
            up[7 + number] += step;
            down[7 + number] -= step;
            let measured = (model.unalike(skin, height, &handles_of(&up[7..])).0
                - model.unalike(skin, height, &handles_of(&down[7..])).0)
                / (2.0 * step);
            assert!(
                (grad[number] - measured).abs() <= 1e-7 * (1.0 + measured.abs()),
                "number {number}: {} against {measured}",
                grad[number]
            );
        }
    }

    fn silhouette(
        mesh: &LocalMesh,
        cam: &AdjointCamera,
        height: f64,
        pose: RigidPose7,
        handles: &[HandleDelta],
    ) -> BinaryMask {
        let (world, jac) = pose_mesh_cage(mesh, height, cam.aspect(), pose, handles);
        let nothing = TargetSdf::from_mask(&BinaryMask {
            width: cam.width,
            height: cam.height,
            fg: vec![false; cam.width * cam.height],
        });
        let numbers = jac.len() / world.len();
        crate::adjoint_fit::eval_reynolds_adjoint(
            &world,
            &jac,
            numbers,
            &mesh.triangles,
            cam,
            &nothing,
        )
        .mask
    }

    /// A bar whose end handle is turned 35° is fitted closer with its cage than rigidly: by
    /// 0.05 of IoU or more, to 0.93 or better, with the bend left free of rigid motion.
    #[test]
    fn a_bar_bent_at_one_end_is_fitted_closer_with_its_cage_than_rigidly() {
        let mesh = bar(3, 24);
        let cam = AdjointCamera::resting(213, 120, 40.0);
        let height = 0.9;
        let truth = RigidPose7 {
            x: 0.04,
            y: -0.02,
            z: 1.2,
            scale: 1.0,
            rotate_x: 0.0,
            rotate_y: 10.0,
            rotation: 0.0,
        };
        let mut bent = vec![HandleDelta::default(); 3];
        bent[2].turn[2] = 35.0;
        let target = TargetSdf::from_mask(&silhouette(&mesh, &cam, height, truth, &bent));
        let fit = fit_cage_adjoint(
            &mesh,
            &cam,
            &target,
            &RigidFitOptions {
                clip_id: "bar",
                clip_height: height,
                init: RigidPose7 {
                    x: 0.0,
                    y: 0.0,
                    rotate_y: 0.0,
                    ..truth
                },
                iterations: 45,
                allow_tilt_roll: true,
            },
        );
        assert!(
            fit.after.iou >= fit.rigid.after.iou + 0.05 && fit.after.iou >= 0.93,
            "cage {:.4} against rigid {:.4}",
            fit.after.iou,
            fit.rigid.after.iou
        );
        assert_eq!(fit.handles.len(), 3);
        assert!(
            fit.gauge.translation < 1e-9 && fit.gauge.rotation < 1e-9,
            "{:?}",
            fit.gauge
        );
        assert!(
            fit.script.starts_with("set bar x=") && fit.script.contains(" handles=\"0:"),
            "{}",
            fit.script
        );
        // The script's handles are what the fit holds, and read back as a clip's would.
        let text = fit
            .script
            .split("handles=\"")
            .nth(1)
            .unwrap()
            .trim_end_matches('"');
        let read = gauge_model::handles::parse(text).unwrap();
        assert_eq!(read.len(), 3);
        for (written, held) in read.iter().zip(&fit.handles) {
            let turn = written.turn.unwrap();
            for i in 0..3 {
                assert!((written.by[i] - held.by[i]).abs() <= 5e-5);
                assert!((turn[i] - held.turn[i]).abs() <= 5e-3);
            }
        }
    }

    /// A mesh with no cage, or a cage of one handle (which a pose moves as well), gets the
    /// rigid fit bit for bit and its script.
    #[test]
    fn a_mesh_with_no_cage_to_bend_gets_the_rigid_fit_bit_for_bit() {
        let cam = AdjointCamera::resting(160, 96, 40.0);
        let height = 0.8;
        let truth = RigidPose7 {
            x: 0.05,
            y: -0.03,
            z: 1.4,
            scale: 1.05,
            rotate_x: 4.0,
            rotate_y: 20.0,
            rotation: -6.0,
        };
        let caged = bar(3, 12);
        let mut bent = vec![HandleDelta::default(); 3];
        bent[0].turn[2] = -30.0;
        let target = TargetSdf::from_mask(&silhouette(&caged, &cam, height, truth, &bent));
        let plain = LocalMesh {
            skin: None,
            ..caged.clone()
        };
        let options = RigidFitOptions {
            clip_id: "bar",
            clip_height: height,
            init: RigidPose7 {
                x: 0.0,
                y: 0.0,
                z: 1.5,
                scale: 1.0,
                rotate_x: 0.0,
                rotate_y: 0.0,
                rotation: 0.0,
            },
            iterations: 30,
            allow_tilt_roll: true,
        };
        let rigid = fit_rigid_adjoint(&plain, &cam, &target, &options);
        for mesh in [&plain, &bar(1, 12)] {
            let fit = fit_cage_adjoint(mesh, &cam, &target, &options);
            let (told, held) = (fit.pose.to_array(), rigid.pose.to_array());
            for i in 0..7 {
                assert_eq!(told[i].to_bits(), held[i].to_bits(), "pose number {i}");
            }
            assert_eq!(fit.script, rigid.script);
            assert_eq!(fit.after.iou.to_bits(), rigid.after.iou.to_bits());
            assert!(fit.handles.is_empty() && fit.iterations == 0);
        }
        // The same target is fitted closer once the cage may bend.
        let fit = fit_cage_adjoint(&caged, &cam, &target, &options);
        assert!(
            fit.after.iou > rigid.after.iou + 0.02,
            "cage {:.4} against rigid {:.4}",
            fit.after.iou,
            rigid.after.iou
        );
    }
}
