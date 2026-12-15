//! Clips placed in depth, seen through a camera and lit.
//!
//! A clip with `three_d=true` is still placed by its 2D geometry first; then `z`, `rotate_x`, and
//! `rotate_y` lift that rectangle into a world where x runs right, y down, and z away from the viewer,
//! in the sequence's pixels. The default camera sees the plane z = 0 exactly as the 2D picture, so
//! nothing moves until something is asked to. Each output pixel's ray meets the clip's plane where
//! the plane says, which needs no homography, gives the true perspective, and tells each pixel where
//! it is for the lights. Clips on adjacent 3D tracks draw far to near, and where two of them cross
//! the run is drawn pixel by pixel, nearest last, so each is cut where they meet. A light with a
//! `shadow` sends a ray from each pixel to itself, which every other clip in depth may block by as
//! much as it is opaque there; with a `size`, a fixed spiral of rays across it, so that its edges are
//! soft and hold still. A camera with an `aperture` blurs each clip by how far its plane is from what
//! it focuses on at each pixel ([`super::focus`]). An environment light is a track's picture wrapped all
//! around the scene, by how much of it each way a surface faces can see. A clip with a `depth` is a solid in the outline of
//! its picture: each pixel's ray goes between the planes of its front and its back, reading its picture's
//! alpha as it goes, so no mesh is made of it and the edge of what it reads is the edge of the solid.
//! A clip that is a mesh is drawn from its triangles ([`mesh`]), and goes down among the rest by the
//! depth it has at each pixel.
//!
//! A clip in depth with a `parent=` is where its own numbers put it, and then where its parents take
//! it, the one it names first: turned by the parent's `rotate_x` and `rotate_y` about the middle of
//! the parent's picture, and moved back by the parent's `z`, as one thing with it. The scene holds
//! that for each clip, so that every plane made of a clip ([`Plane::of`]) is where the clip is
//! drawn, whoever asks. A camera and a light move with their parents the same way.
//!
//! Where a clip is in the world is one [`Affine3`] of its picture's pixels ([`Plane::of`]): its
//! placing on the frame as that is in depth ([`Affine3::from`]), its numbers as they are and not
//! worked out again, then held in depth by the clip about its own middle and by each of its
//! parents in depth about theirs, one rule for them all ([`kerf_geom::place::held`]). So a clip
//! in depth that is nowhere in depth is where the flat clip is, to the bit. How its parents take
//! a clip is asked of its sequence once, in one pass over them
//! ([`SequencePlan::taken_by_parents`]): across the frame, which is in the placing it comes
//! with, and where each of them in depth then holds it. A mesh's own space in the world is
//! another [`Affine3`] ([`mesh`]), and so is each node of a file ([`gltf`]). The camera is in
//! none of them: it sees what they place.
//!
//! All of that is of a clip at a moment, and is asked with the moment whole: the clip's own
//! time and its placing on the frame then, one [`Placement`]. Its plane is lifted from the
//! two at once, and a mesh is posed as its file's animation has it at that time and put in the
//! space that plane makes, by one sum for whoever draws it, lights it, or measures it.
//!
//! The sums of all that are kerf-geom's ([`kerf_geom::place`]), where whatever draws over the
//! picture asks them too: the lift into depth ([`lifted`]), how parents take what they hold
//! ([`Taken`]), and the camera, from its numbers to its rays ([`Camera`]). Here a clip's
//! numbers are read, and what those sums place is drawn.

use super::*;
use kerf_geom::place::lifted;

mod gltf;
mod handles_query;
pub(crate) mod mesh;
mod mesh_aovs;
pub(super) mod physics;
mod seen;
pub(crate) mod surface;
mod texture;
pub(super) mod volume;
pub(super) mod world;

pub(super) use seen::Seen;

/// The field of view at which a clip at z = 0 is its 2D self, in degrees.
const DEFAULT_FOV: f64 = Camera::RESTING_FOV;
/// How near a camera sees, in frame heights.
const NEAR: f64 = Camera::NEAR;
/// The widest a clip is blurred, in frame heights: as near the camera as can be, a blur has no end.
const MOST_BLUR: f64 = 0.1;
/// How much nearer one plane must be than another, in pixels, to go in front of it: less than this
/// is the same place, as clips laid on one plane are, and they stack as their tracks do.
const SAME_DEPTH: f32 = 0.01;
/// How many rays go to a light with a `size`. Each reads as much of what is in its way as its share of
/// the light covers, so that they join up in a smooth edge and not one with this many steps.
const RAYS: usize = 32;
/// How many planes through a solid stand in a light's way, front and back among them.
const SLICES: usize = 5;
/// How many steps a ray takes through a solid at the very most, at two to a pixel of its picture.
const MOST_STEPS: usize = 1024;
/// How far across its picture's alpha is compared either way, in pixels, to find which way a side faces.
const SIDE_REACH: f32 = 2.0;

type Vector = [f64; 3];

fn add(a: Vector, b: Vector) -> Vector {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn minus(a: Vector, b: Vector) -> Vector {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn times(a: Vector, by: f64) -> Vector {
    [a[0] * by, a[1] * by, a[2] * by]
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: Vector) -> Vector {
    let length = dot(a, a).sqrt();
    if length > 1e-12 {
        times(a, 1.0 / length)
    } else {
        a
    }
}

/// A generator clip's parameter at sequence time `at`, or the catalog's default.
fn generated(catalog_def: Option<&FxDef>, clip: &Clip, name: &str, at: Time) -> Option<Value> {
    let Content::Generator { params, .. } = &clip.content else {
        return None;
    };
    match params.get(name) {
        Some(param) => Some(param.value_at(clip.time_at(at))),
        None => catalog_def
            .and_then(|def| def.find(name))
            .map(|def| def.default.clone()),
    }
}

fn is_generator(clip: &Clip, id: &str) -> bool {
    matches!(&clip.content, Content::Generator { fx, .. } if fx == id)
}

/// Evaluate a `gen=camera@1` clip along shortest $SE(3)$ geodesics (or a $C^1$ cumulative cubic
/// Hermite spline when `cubic=true` and `key_times.len() >= 3`) between keyframe timestamps when
/// `geodesic=true` is enabled.
fn geodesic_camera(
    clip: &Clip,
    def: Option<&FxDef>,
    at: Time,
    (width, height): (f64, f64),
    fov: f64,
    rig: Option<&kerf_geom::place::Rigged>,
) -> Option<Camera> {
    if !matches!(
        generated(def, clip, "geodesic", at),
        Some(Value::Bool(true))
    ) {
        return None;
    }
    let clip_time = clip.time_at(at);
    let mut key_times: Vec<Time> = Vec::new();
    let mut collect_keys = |p: &Param| {
        if let Param::Animated(keys) = p {
            for k in keys {
                key_times.push(k.at);
            }
        }
    };
    for name in ["x", "y", "z"] {
        collect_keys(&param(clip, name));
    }
    if let Content::Generator { params, .. } = &clip.content {
        for name in ["pan", "tilt", "roll"] {
            if let Some(p) = params.get(name) {
                collect_keys(p);
            }
        }
    }
    key_times.sort_unstable();
    key_times.dedup();
    if key_times.len() < 2 {
        return None;
    }
    let next_idx = key_times.partition_point(|&t| t <= clip_time);
    let (Some(left_idx), Some(&t1)) = (next_idx.checked_sub(1), key_times.get(next_idx)) else {
        return None;
    };
    let t0 = key_times[left_idx];
    let span = (t1 - t0).flicks() as f64;
    if span <= 0.0 {
        return None;
    }
    let raw_t = ((clip_time - t0).flicks() as f64 / span).clamp(0.0, 1.0);
    // Use the easing curve of the first animated pose keyframe starting at `t0`.
    let mut interp = kerf_model::Interp::Linear;
    'find_interp: {
        for name in ["pan", "tilt", "roll"] {
            if let Content::Generator { params, .. } = &clip.content
                && let Some(Param::Animated(keys)) = params.get(name)
                && let Some(k) = keys.iter().find(|k| k.at == t0)
            {
                interp = k.interp;
                break 'find_interp;
            }
        }
        for name in ["x", "y", "z"] {
            if let Param::Animated(keys) = param(clip, name)
                && let Some(k) = keys.iter().find(|k| k.at == t0)
            {
                interp = k.interp;
                break 'find_interp;
            }
        }
    }
    let alpha = interp.curve(raw_t);

    let lens_at = |t_clip: Time| -> Lens {
        let own = |name: &str| number(&param(clip, name).value_at(t_clip));
        let gen_num = |name: &str| {
            let Content::Generator { params, .. } = &clip.content else {
                return 0.0;
            };
            match params.get(name) {
                Some(p) => number(&p.value_at(t_clip)),
                None => def
                    .and_then(|d| d.find(name))
                    .and_then(|d| d.default.as_number())
                    .unwrap_or(0.0),
            }
        };
        let fov_at = {
            let v = gen_num("fov");
            if v > 0.0 {
                v.clamp(1.0, 170.0)
            } else {
                Camera::RESTING_FOV
            }
        };
        Lens {
            at: [own("x"), own("y"), own("z")],
            tilt: gen_num("tilt"),
            pan: gen_num("pan"),
            roll: gen_num("roll"),
            fov: fov_at,
        }
    };
    let cubic = matches!(generated(def, clip, "cubic", at), Some(Value::Bool(true)));
    let pose = if cubic && key_times.len() >= 3 {
        let keys: Vec<(f64, kerf_geom::lie::Se3)> = key_times
            .iter()
            .map(|&kt| {
                (
                    kt.seconds(),
                    kerf_geom::lie::Se3::from_lens(&lens_at(kt), (width, height)),
                )
            })
            .collect();
        let eval_t = if interp == kerf_model::Interp::Linear {
            clip_time.seconds()
        } else {
            t0.seconds() + alpha * (t1 - t0).seconds()
        };
        kerf_geom::lie::Se3::eval_cubic_spline(&keys, eval_t)
    } else {
        let p0 = kerf_geom::lie::Se3::from_lens(&lens_at(t0), (width, height));
        let p1 = kerf_geom::lie::Se3::from_lens(&lens_at(t1), (width, height));
        p0.interpolate(&p1, alpha)
    };
    let focal = height / 2.0 / (fov.clamp(1.0, 170.0).to_radians() / 2.0).tan();
    let mut cam = pose.to_camera(focal, (width / 2.0, height / 2.0), height);
    if let Some(rig) = rig {
        cam.eye = rig.point(cam.eye);
        cam.right = unit(rig.way(cam.right));
        cam.down = unit(rig.way(cam.down));
        cam.forward = unit(rig.way(cam.forward));
    }
    Some(cam)
}

/// The rigid 6-DOF pose a `gen=mesh@1` clip holds of its own when it says `geodesic=true`, at
/// `time` of the clip, in a world of `cw` × `ch` pixels from the frame's middle: between two of
/// its keys along the shortest $SE(3)$ geodesic (or a $C^1$ cumulative cubic Hermite spline when
/// `cubic=true` and it keys three or more moments), and anywhere else, on a key, before its first
/// and after its last, and with fewer than two keys, as its numbers say. `None` for a clip that
/// holds no such pose. With the pose, whether `time` is strictly between two keys: only there is
/// it other than what its numbers say.
pub(super) fn mesh_pose(
    clip: &Clip,
    time: Time,
    (cw, ch): (f64, f64),
) -> Option<(kerf_geom::lie::Se3, bool)> {
    if !is_generator(clip, "mesh") {
        return None;
    }
    let def = Catalog::builtin().fx("mesh");
    let flag = |name: &str| {
        let Content::Generator { params, .. } = &clip.content else {
            return false;
        };
        let value = match params.get(name) {
            Some(param) => Some(param.value_at(time)),
            None => def.and_then(|d| d.find(name)).map(|d| d.default.clone()),
        };
        matches!(value, Some(Value::Bool(true)))
    };
    if !flag("geodesic") {
        return None;
    }
    let pose_at = |t_clip: Time| -> kerf_geom::lie::Se3 {
        let own = |name: &str| number(&param(clip, name).value_at(t_clip));
        let rot = kerf_geom::lie::Quat::from_euler_yxz_deg(
            own("rotate_x"),
            own("rotate_y"),
            own("rotation"),
        );
        let trans = [own("x") * cw, own("y") * ch, own("z") * ch];
        kerf_geom::lie::Se3::new(rot, trans)
    };
    let mut key_times: Vec<Time> = Vec::new();
    for name in ["x", "y", "z", "rotate_x", "rotate_y", "rotation"] {
        if let Param::Animated(keys) = param(clip, name) {
            for k in keys {
                key_times.push(k.at);
            }
        }
    }
    key_times.sort_unstable();
    key_times.dedup();
    let next_idx = key_times.partition_point(|&t| t <= time);
    let between = next_idx
        .checked_sub(1)
        .and_then(|left| Some((key_times[left], *key_times.get(next_idx)?)))
        .filter(|&(t0, t1)| (t1 - t0).flicks() > 0);
    let Some((t0, t1)) = between else {
        return Some((pose_at(time), false));
    };
    let span = (t1 - t0).flicks() as f64;
    let raw_t = ((time - t0).flicks() as f64 / span).clamp(0.0, 1.0);
    let mut interp = kerf_model::Interp::Linear;
    for name in ["rotate_x", "rotate_y", "rotation", "x", "y", "z"] {
        if let Param::Animated(keys) = param(clip, name)
            && let Some(k) = keys.iter().find(|k| k.at == t0)
        {
            interp = k.interp;
            break;
        }
    }
    let alpha = interp.curve(raw_t);
    let pose = if flag("cubic") && key_times.len() >= 3 {
        let keys: Vec<(f64, kerf_geom::lie::Se3)> = key_times
            .iter()
            .map(|&kt| (kt.seconds(), pose_at(kt)))
            .collect();
        let eval_t = if interp == kerf_model::Interp::Linear {
            time.seconds()
        } else {
            t0.seconds() + alpha * (t1 - t0).seconds()
        };
        kerf_geom::lie::Se3::eval_cubic_spline(&keys, eval_t)
    } else {
        pose_at(t0).interpolate(&pose_at(t1), alpha)
    };
    Some((pose, time > t0))
}

/// Where a `gen=mesh@1` clip that holds a rigid pose of its own ([`mesh_pose`]) is in the world,
/// its parents having taken it as one rigid thing.
fn geodesic_mesh_plane(
    scene: &Scene,
    clip: &Clip,
    size: (f64, f64),
    placement: &Placement,
) -> Option<Plane> {
    let time = placement.time();
    let (cw, ch) = (scene.camera.center.0 * 2.0, scene.camera.height);
    let (pose, _) = mesh_pose(clip, time, (cw, ch))?;
    let (base, _) = lifted(
        &placement.to_output,
        size,
        scene.camera.center,
        [0.0; 3],
        None,
    );
    let len_x = dot(base.x, base.x).sqrt().max(1e-9);
    let len_y = dot(base.y, base.y).sqrt().max(1e-9);
    let sx_sign = if number(&param(clip, "scale_x").value_at(time)) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let sy_sign = if number(&param(clip, "scale_y").value_at(time)) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let [rx, ry, _] = pose.rot.to_basis();
    let mut across = times(rx, len_x * sx_sign);
    let mut down = times(ry, len_y * sy_sign);
    let mut middle = pose.trans;
    // Its parents take it as one rigid thing, each in turn as it takes a camera or a light: its
    // middle where they move a point, and its sides turned as they turn. Across the frame they
    // move it as they move any clip, not only in depth, so a parent's `x`, `y` and `rotation`
    // move it as much as its `z`, `rotate_x` and `rotate_y` do; for parents at their own size
    // that is `outermost · … · parent · pose` in SE(3). Its sides are already as long as a
    // parent's `scale` makes them (`to_output` holds it), so they are only turned here, and
    // flipped where a parent flips a picture.
    if let Some(rig) = scene.rigged.get(&clip.id) {
        across = rig.side(across);
        down = rig.side(down);
        middle = rig.point(middle);
    }
    let origin = minus(
        minus(middle, times(across, size.0 / 2.0)),
        times(down, size.1 / 2.0),
    );
    let perpendicular = cross(across, down);
    Some(Plane {
        origin,
        across,
        down,
        perpendicular,
        area: dot(perpendicular, perpendicular),
        normal: unit(perpendicular),
        middle,
    })
}

/// Parse 27 finite linear RGB Order-2 Spherical Harmonics coefficients `[r0..r8, g0..g8, b0..b8]`
/// separated by commas and/or whitespace.
fn parse_sh_coeffs(text: &str) -> Option<[[f32; 9]; 3]> {
    let vals: Vec<f32> = text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect::<Option<Vec<f32>>>()?;
    if vals.len() != 27 {
        return None;
    }
    let mut out = [[0.0f32; 9]; 3];
    for c in 0..3 {
        out[c].copy_from_slice(&vals[c * 9..(c + 1) * 9]);
    }
    Some(out)
}

/// Evaluate real Order-2 Spherical Harmonics irradiance `max(E(n), 0)` for unit world normal
/// `n = [nx, ny, nz]`.
///
/// Uses the exact unnormalized 9-term polynomial basis matching standard Ramamoorthi–Hanrahan
/// least-squares SH normal equations (shared identically by `kerf-gpu/src/depth.wgsl::sh_eval`):
/// `B(n) = [1.0, ny, nz, nx, nx*ny, ny*nz, 3*nz*nz - 1.0, nx*nz, nx*nx - ny*ny]`.
#[inline]
fn eval_sh_order2(coeffs: &[[f32; 9]; 3], normal: Vector) -> [f32; 3] {
    let (x, y, z) = (normal[0] as f32, normal[1] as f32, normal[2] as f32);
    let basis = [
        1.0,
        y,
        z,
        x,
        x * y,
        y * z,
        3.0 * z * z - 1.0,
        x * z,
        x * x - y * y,
    ];
    [0, 1, 2].map(|c| {
        let mut acc = 0.0f32;
        for k in 0..9 {
            acc += coeffs[c][k] * basis[k];
        }
        acc.max(0.0)
    })
}

/// A light on the scene, with how much what is in its way takes of it, from 0 to 1, and how wide it
/// is: 0 for a single ray.
enum Light {
    Ambient([f32; 3]),
    /// A position, in output pixels, and the radius of the disc it is, in the same.
    Point(Vector, [f32; 3], f32, f64),
    /// The way it shines, and the tangent of half the angle it fills.
    Directional(Vector, [f32; 3], f32, f64),
    /// All around, from what shows on a track, once it is read: its color, the track, and what comes
    /// of it from each way.
    Environment([f32; 3], String, Option<Irradiance>),
    /// Order-2 real Spherical Harmonics environment light (`tint` = linear `color * intensity`,
    /// `coeffs` = `[[r0..r8], [g0..g8], [b0..b8]]` over basis `[1, ny, nz, nx, nx*ny, ny*nz, 3*nz*nz - 1, nx*nz, nx*nx - ny*ny]`).
    Sh {
        tint: [f32; 3],
        coeffs: [[f32; 9]; 3],
    },
}

/// How much light comes to a surface facing each way, from a picture wrapped all around it as a
/// panorama, with its middle straight ahead of the camera and its top straight up. Flat clips have no
/// shine, so this is all of a picture that they can show.
struct Irradiance {
    /// Unconvolved radiance cells for specular IBL reflections (`roughness -> 0`).
    radiance: Vec<[f32; 3]>,
    /// Cosine-convolved diffuse irradiance cells (`roughness -> 1`).
    /// By rows from straight up to straight down, and by columns from straight behind the camera,
    /// going round by its right.
    values: Vec<[f32; 3]>,
}

impl Irradiance {
    /// Cells of the table across and down. Light this spread out holds no detail to lose.
    const ACROSS: usize = 32;
    const DOWN: usize = 16;

    /// The way the place `(column, row)` of the table lies, by its cell's middle.
    fn way_of(column: usize, row: usize) -> Vector {
        let around = ((column as f64 + 0.5) / Self::ACROSS as f64 - 0.5) * std::f64::consts::TAU;
        let down = (row as f64 + 0.5) / Self::DOWN as f64 * std::f64::consts::PI;
        let (ring, up) = down.sin_cos();
        [ring * around.sin(), -up, ring * around.cos()]
    }

    fn of(picture: &Image) -> Self {
        let (across, down) = (Self::ACROSS, Self::DOWN);
        // A few reads of the picture to a cell, which is all that a cell's worth of light needs.
        let radiance: Vec<[f32; 3]> = (0..across * down)
            .into_par_iter()
            .map(|cell| {
                let (column, row) = (cell % across, cell / across);
                let mut sum = [0.0f32; 3];
                for step_y in 0..4 {
                    for step_x in 0..4 {
                        let u = (column as f32 + (step_x as f32 + 0.5) / 4.0) / across as f32;
                        let v = (row as f32 + (step_y as f32 + 0.5) / 4.0) / down as f32;
                        let pixel = picture
                            .sample_bilinear_clamped(u * picture.w as f32, v * picture.h as f32);
                        for (sum, value) in sum.iter_mut().zip(pixel) {
                            *sum += value;
                        }
                    }
                }
                sum.map(|value| value / 16.0)
            })
            .collect();
        let values = (0..across * down)
            .into_par_iter()
            .map(|cell| {
                let facing = Self::way_of(cell % across, cell / across);
                let mut sum = [0.0f64; 3];
                for (source, light) in radiance.iter().enumerate() {
                    let way = Self::way_of(source % across, source / across);
                    let cosine = dot(facing, way);
                    if cosine <= 0.0 {
                        continue;
                    }
                    // Cells near the top and bottom of a panorama cover less of what is around.
                    let row = (source / across) as f64;
                    let solid_angle = (std::f64::consts::TAU / across as f64)
                        * (std::f64::consts::PI / down as f64)
                        * ((row + 0.5) / down as f64 * std::f64::consts::PI).sin();
                    for (sum, value) in sum.iter_mut().zip(light) {
                        *sum += f64::from(*value) * cosine * solid_angle;
                    }
                }
                sum.map(|value| (value / std::f64::consts::PI) as f32)
            })
            .collect();
        Self { radiance, values }
    }

    fn sample_table(table: &[[f32; 3]], normal: Vector) -> [f32; 3] {
        let (across, down) = (Self::ACROSS, Self::DOWN);
        let around = normal[0].atan2(normal[2]) / std::f64::consts::TAU + 0.5;
        let from_up = (-normal[1]).clamp(-1.0, 1.0).acos() / std::f64::consts::PI;
        let (x, y) = (around * across as f64 - 0.5, from_up * down as f64 - 0.5);
        let (left, top) = (x.floor(), y.floor());
        let (right_part, lower_part) = ((x - left) as f32, (y - top) as f32);
        let at = |column: f64, row: f64| {
            let column = (column as i64).rem_euclid(across as i64) as usize;
            let row = (row.max(0.0) as usize).min(down - 1);
            table[row * across + column]
        };
        let mix = |a: [f32; 3], b: [f32; 3], by: f32| {
            [
                a[0] + (b[0] - a[0]) * by,
                a[1] + (b[1] - a[1]) * by,
                a[2] + (b[2] - a[2]) * by,
            ]
        };
        mix(
            mix(at(left, top), at(left + 1.0, top), right_part),
            mix(at(left, top + 1.0), at(left + 1.0, top + 1.0), right_part),
            lower_part,
        )
    }

    /// The diffuse light on a surface whose outside faces along `normal`, a unit long.
    fn toward(&self, normal: Vector) -> [f32; 3] {
        Self::sample_table(&self.values, normal)
    }

    /// The unconvolved panorama radiance coming from `way`, a unit long (for glossy specular IBL).
    fn radiance_toward(&self, way: Vector) -> [f32; 3] {
        Self::sample_table(&self.radiance, way)
    }
}

/// How far across each ray's share of a light of radius 1 is: the side of a square of its area.
fn share() -> f64 {
    (std::f64::consts::PI / RAYS as f64).sqrt()
}

/// Where on a light of radius 1 each of its rays goes, the same at every pixel and on every frame, so
/// that nothing shimmers: a spiral by the golden angle, whose rays are evenly spread however an edge
/// crosses them, where those on a grid would all go at once at an edge along it.
fn spiral() -> &'static [(f64, f64); RAYS] {
    static SPIRAL: std::sync::OnceLock<[(f64, f64); RAYS]> = std::sync::OnceLock::new();
    SPIRAL.get_or_init(|| {
        let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        std::array::from_fn(|ray| {
            let out = ((ray as f64 + 0.5) / RAYS as f64).sqrt();
            let (s, c) = (ray as f64 * golden).sin_cos();
            (out * c, out * s)
        })
    })
}

/// Two ways square to `way` and to each other, a unit long, which turn smoothly as `way` does: the
/// picture's own across and down for a way straight back along z, as a light in front of a clip has,
/// and only for a way straight on along z is there no telling.
fn square_to(way: Vector) -> (Vector, Vector) {
    let [x, y, z] = times(way, -1.0);
    if z < -0.999_999 {
        return ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    }
    let by = -1.0 / (1.0 + z);
    let both = x * y * by;
    ([1.0 + x * x * by, both, -x], [both, 1.0 + y * y * by, -y])
}

/// Per-clip PBR & cel-shading surface material parameters read from clip properties (`roughness`,
/// `metallic`, `emissive`, `cel_bands`). Default `(1.0, 0.0, 0.0, 0.0)` runs the exact legacy
/// Lambertian lighting path.
#[derive(Clone, Copy, Debug)]
pub(super) struct Material {
    pub(super) roughness: f32,
    pub(super) metallic: f32,
    pub(super) emissive: f32,
    pub(super) cel_bands: f32,
}

impl Material {
    pub(super) const DEFAULT: Self = Self {
        roughness: 1.0,
        metallic: 0.0,
        emissive: 0.0,
        cel_bands: 0.0,
    };

    #[inline]
    pub(super) fn is_legacy(self) -> bool {
        self.roughness >= 0.9999
            && self.metallic <= 0.0001
            && self.emissive <= 0.0001
            && self.cel_bands < 1.5
    }

    #[inline]
    pub(super) fn to_vec4(self) -> [f32; 4] {
        [self.roughness, self.metallic, self.emissive, self.cel_bands]
    }
}

/// Resolved per-part PBR material combining clip-level props with glTF 2.0 material factors.
#[derive(Clone, Copy, Debug)]
pub(super) struct PartMaterial {
    pub(super) roughness: f32,
    pub(super) metallic: f32,
    pub(super) clip_emissive: f32,
    pub(super) cel_bands: f32,
    pub(super) emissive_rgb: [f32; 3],
    pub(super) occlusion: f32,
    pub(super) explicit_pbr: bool,
    pub(super) single_sided: bool,
}

impl PartMaterial {
    #[inline]
    pub(super) fn from_clip(mat: Material) -> Self {
        Self {
            roughness: mat.roughness,
            metallic: mat.metallic,
            clip_emissive: mat.emissive,
            cel_bands: mat.cel_bands,
            emissive_rgb: [0.0; 3],
            occlusion: 1.0,
            explicit_pbr: false,
            single_sided: false,
        }
    }

    #[inline]
    pub(super) fn is_legacy(self) -> bool {
        !self.explicit_pbr
            && self.roughness >= 0.9999
            && self.metallic <= 0.0001
            && self.clip_emissive <= 0.0001
            && self.cel_bands < 1.5
            && self.occlusion >= 0.9999
            && self.emissive_rgb[0] <= 0.0001
            && self.emissive_rgb[1] <= 0.0001
            && self.emissive_rgb[2] <= 0.0001
    }

    #[inline]
    pub(super) fn to_gpu_slot(self) -> [f32; 8] {
        let flags = (u32::from(self.explicit_pbr)) | (u32::from(self.single_sided) << 1);
        [
            self.roughness,
            self.metallic,
            self.clip_emissive,
            self.cel_bands,
            self.emissive_rgb[0],
            self.emissive_rgb[1],
            self.emissive_rgb[2],
            flags as f32,
        ]
    }
}

/// How a scene is seen and lit at a moment, in output pixels.
pub(super) struct Scene {
    /// What it is seen by, onto the output picture.
    camera: Camera,
    lights: Vec<Light>,
    /// What may be in a light's way, when one says it casts shadows ([`Scene::casts_shadows`]).
    pub casters: Vec<Caster>,
    /// The meshes that may be in a light's way, with them.
    pub standing: mesh::InTheWay,
    /// How far along the camera's way is in focus, in pixels, and how far what is far from that may
    /// spread: 0 for all of it sharp.
    focus: f64,
    aperture: f64,
    /// How its parents have moved each clip in depth that a parent in depth moves, by the clip: as
    /// one thing with them, turned about places in the world and moved back, which keeps every
    /// length and every angle of it.
    carried: HashMap<Id, Affine3>,
    /// How its parents move each parented clip in depth, by the clip, if it holds a rigid pose of
    /// its own (`geodesic=true` on a mesh): each in turn takes it as one rigid thing ([`Rigid`]).
    rigged: HashMap<Id, Rigid>,
    /// Deterministic `kerf-sim` poses and twists (in frame heights) for `physics=dynamic` clips.
    pub(super) simulated: HashMap<Id, (kerf_geom::lie::Se3, kerf_geom::lie::Twist)>,
    /// Deterministic `kerf-sim` DEC deformed vertex buffers for `physics=cloth` clips.
    pub(super) simulated_surfaces: HashMap<Id, Arc<physics::DeformedSurface>>,
    /// Per-clip PBR surface materials for 3D clips with non-default roughness/metallic/emissive.
    materials: HashMap<Id, Material>,
    /// Sequence audio bands `[rms, bass, mid, high]` at the scene moment, for `op=surface`.
    audio: [f32; 4],
    /// Sequence percussive audio onset at the scene moment, for `op=surface`.
    onset: f32,
}

impl Scene {
    /// The scene of `sequence` at `at`: its topmost camera, or the default one, its lights, and
    /// where the parents in depth have taken what moves with them.
    pub fn at(sequence: &SequencePlan, at: Time, size: (usize, usize)) -> Self {
        Self::of_those_showing(sequence, at, at, size)
    }

    /// The scene of `sequence` a `step` after `at`, of the camera, the lights and the parents
    /// that show at `at`, each as it is by then, whether it still shows then or not: where
    /// what is seen at `at` is a frame on, which the camera that sees it and what carries it
    /// say, and no clip that takes over from them.
    pub fn ahead(sequence: &SequencePlan, at: Time, step: Time, size: (usize, usize)) -> Self {
        Self::of_those_showing(sequence, at, at + step, size)
    }

    /// [`Scene::at`] `at`, of the clips that show at `showing`.
    fn of_those_showing(
        sequence: &SequencePlan,
        showing: Time,
        at: Time,
        (w, h): (usize, usize),
    ) -> Self {
        let (width, height) = (w as f64, h as f64);
        let catalog = Catalog::builtin();
        let canvas = (f64::from(sequence.width), f64::from(sequence.height));
        // The canvas may be drawn smaller than it is.
        let per = (width / canvas.0.max(1.0), height / canvas.1.max(1.0));
        // How its parents in depth hold a clip in depth, the one it names first, each about
        // where its middle is on the frame. `None` where none of them is anywhere in depth but
        // where a flat clip is.
        let carried_by = |taken: &Taken| taken.carried(canvas, per, height);
        let rigged = |clip: &Clip| {
            let taken = clip
                .parent
                .as_ref()
                .map(|_| sequence.taken_by_parents(clip, at));
            taken.map(|taken| taken.rigged(canvas, per, height))
        };
        let mut camera = None;
        let mut lights = Vec::new();
        for track in sequence.tracks.iter().filter(|track| track.shows) {
            for shown in track.shown.iter().filter(|shown| shown.shows(showing)) {
                let clip = &shown.plan.clip;
                if is_generator(clip, "camera") {
                    camera = Some(clip);
                } else if is_generator(clip, "light") {
                    let def = catalog.fx("light");
                    let read = |name: &str| {
                        generated(def, clip, name, at).and_then(|value| value.as_number())
                    };
                    let intensity = read("intensity").unwrap_or(1.0) as f32;
                    let color = match generated(def, clip, "color", at) {
                        Some(Value::Color(color)) => color,
                        _ => Rgba::WHITE,
                    };
                    let linear = premultiplied(Rgba { a: 255, ..color });
                    let color = [
                        linear[0] * intensity,
                        linear[1] * intensity,
                        linear[2] * intensity,
                    ];
                    let own = |name: &str| number(&param(clip, name).value_at(clip.time_at(at)));
                    let place = [own("x") * width, own("y") * height, own("z") * height];
                    // Where it is goes with its parents, and so does the way it shines.
                    let rigged = rigged(clip);
                    let (place, shines) = match &rigged {
                        Some(rigged) => (rigged.point(place), rigged.way(place)),
                        None => (place, place),
                    };
                    let shadow = read("shadow").unwrap_or(0.0) as f32;
                    let size = read("size").unwrap_or(0.0);
                    let image = match generated(def, clip, "image", at) {
                        Some(Value::Text(track)) if !track.is_empty() => Some(track),
                        _ => None,
                    };
                    let sh_text = match generated(def, clip, "sh_coeffs", at) {
                        Some(Value::Text(text)) if !text.trim().is_empty() => Some(text),
                        _ => None,
                    };
                    lights.push(match generated(def, clip, "kind", at) {
                        Some(Value::Enum(kind)) if kind == "ambient" => Light::Ambient(color),
                        Some(Value::Enum(kind)) if kind == "environment" => match image {
                            Some(track) => Light::Environment(color, track, None),
                            None => Light::Ambient(color),
                        },
                        Some(Value::Enum(kind)) if kind == "sh" => match sh_text {
                            Some(text) => Light::Sh {
                                tint: color,
                                coeffs: parse_sh_coeffs(&text).unwrap_or([[0.0; 9]; 3]),
                            },
                            None => Light::Ambient(color),
                        },
                        Some(Value::Enum(kind)) if kind == "directional" => {
                            // Straight on unless it says otherwise, as its parents have that.
                            let way = if dot(shines, shines) > 0.0 {
                                unit(shines)
                            } else {
                                let on = [0.0, 0.0, 1.0];
                                rigged.as_ref().map_or(on, |rigged| rigged.way(on))
                            };
                            let spread = (size.to_radians() / 2.0).tan();
                            Light::Directional(way, color, shadow, spread)
                        }
                        _ => Light::Point(place, color, shadow, size * height / 2.0),
                    });
                }
            }
        }
        let def = catalog.fx("camera");
        let read = |name: &str, otherwise: f64| {
            camera
                .and_then(|clip| generated(def, clip, name, at))
                .and_then(|value| value.as_number())
                .unwrap_or(otherwise)
        };
        let own = |name: &str| {
            camera.map_or(0.0, |clip| {
                number(&param(clip, name).value_at(clip.time_at(at)))
            })
        };
        let lens = Lens {
            at: [own("x"), own("y"), own("z")],
            tilt: read("tilt", 0.0),
            pan: read("pan", 0.0),
            roll: read("roll", 0.0),
            fov: read("fov", DEFAULT_FOV),
        };
        let cam_rig = camera.and_then(rigged);
        let physics::PhysicsSample {
            rigid: simulated,
            surfaces: simulated_surfaces,
        } = sequence
            .physics
            .as_ref()
            .and_then(|world| {
                world
                    .lock()
                    .ok()
                    .map(|mut w| w.sample_warped(at, sequence.warp.as_ref()))
            })
            .unwrap_or_default();
        let look_at = camera
            .and_then(|clip| generated(def, clip, "look_at", at))
            .and_then(|value| match value {
                Value::Text(id) if !id.trim().is_empty() => Some(id.trim().to_owned()),
                _ => None,
            });
        // A camera with `geodesic=true` interpolates its 6-DOF pose along shortest SE(3) geodesics
        // between keyframe timestamps, eliminating Euler gimbal wobble; default stays Euler.
        let mut seen_by = camera
            .and_then(|clip| {
                geodesic_camera(clip, def, at, (width, height), lens.fov, cam_rig.as_ref())
            })
            .unwrap_or_else(|| Camera::of(&lens, (width, height), cam_rig.as_ref()));
        if let Some(target_id) = look_at {
            // Prefer the target clip currently showing at `showing`, falling back to any clip
            // with that id in the sequence so `look_at` keeps tracking across clip boundaries.
            let target_clip = sequence
                .tracks
                .iter()
                .flat_map(|track| &track.shown)
                .find(|shown| shown.shows(showing) && shown.plan.clip.id.as_str() == target_id)
                .or_else(|| {
                    sequence
                        .tracks
                        .iter()
                        .flat_map(|track| &track.shown)
                        .find(|shown| shown.plan.clip.id.as_str() == target_id)
                })
                .map(|shown| &shown.plan.clip);
            if let Some(target_clip) = target_clip {
                let target_world = if let Some(&(pose, _)) = simulated.get(&target_clip.id) {
                    times(pose.trans, height)
                } else {
                    let target_own = |name: &str| {
                        number(&param(target_clip, name).value_at(target_clip.time_at(at)))
                    };
                    let local = [
                        target_own("x") * width,
                        target_own("y") * height,
                        target_own("z") * height,
                    ];
                    match rigged(target_clip) {
                        Some(r) => r.point(local),
                        None => local,
                    }
                };
                let framing = camera
                    .and_then(|clip| generated(def, clip, "framing", at))
                    .and_then(|value| match value {
                        Value::Enum(s) => Some(s),
                        _ => None,
                    });
                if let Some((sub_frac, desired_fill)) = framing.as_deref().and_then(|f| match f {
                    "ecu" => Some((0.22_f64, 0.72_f64)),
                    "closeup" => Some((0.34_f64, 0.68_f64)),
                    "mcu" => Some((0.50_f64, 0.76_f64)),
                    "medium" => Some((0.65_f64, 0.80_f64)),
                    "full" => Some((1.00_f64, 0.80_f64)),
                    "wide" => Some((1.00_f64, 0.55_f64)),
                    _ => None,
                }) {
                    // Projective / Toric camera framing: solve exact distance and screen-plane aim
                    // from the target's actual 3D vertical extent so headroom and shot scale hold
                    // across any character height, y-offset, z-depth, or FOV.
                    let mesh_def = Catalog::builtin().fx("mesh");
                    let raw_h = if is_generator(target_clip, "mesh") {
                        generated(mesh_def, target_clip, "height", at)
                            .and_then(|v| v.as_number())
                            .unwrap_or(1.0)
                    } else {
                        1.0
                    };
                    let t_clip = target_clip.time_at(at);
                    let sc = number(&param(target_clip, "scale").value_at(t_clip)).abs();
                    let sc_y = number(&param(target_clip, "scale_y").value_at(t_clip)).abs();
                    let world_h = (raw_h * sc * sc_y * height).max(1.0);
                    let mut headroom = read("headroom", 0.10).clamp(0.0, 0.45);
                    let mut frame_x = read("frame_x", 0.0).clamp(-0.45, 0.45);
                    let mut bottom_safe = 0.04_f64;

                    // Optional safe-zone / overlay collision avoidance (`avoid="bottom"` or clip id).
                    if let Some(Value::Text(avoid_raw)) =
                        camera.and_then(|clip| generated(def, clip, "avoid", at))
                    {
                        let shape_def = Catalog::builtin().fx("shape");
                        let title_def = Catalog::builtin().fx("title");
                        for tok in avoid_raw
                            .split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            match tok.to_ascii_lowercase().as_str() {
                                "bottom" => bottom_safe = bottom_safe.max(0.24),
                                "top" => headroom = headroom.max(0.22),
                                "left" if frame_x.abs() < 1e-4 => frame_x = 0.16,
                                "right" if frame_x.abs() < 1e-4 => frame_x = -0.16,
                                clip_id => {
                                    let ov = sequence
                                        .tracks
                                        .iter()
                                        .flat_map(|track| &track.shown)
                                        .find(|s| {
                                            s.shows(showing) && s.plan.clip.id.as_str() == clip_id
                                        })
                                        .or_else(|| {
                                            sequence
                                                .tracks
                                                .iter()
                                                .flat_map(|track| &track.shown)
                                                .find(|s| s.plan.clip.id.as_str() == clip_id)
                                        })
                                        .map(|s| &s.plan.clip);
                                    if let Some(ov_clip) = ov {
                                        let ov_t = ov_clip.time_at(at);
                                        let ov_y = number(&param(ov_clip, "y").value_at(ov_t));
                                        let ov_x = number(&param(ov_clip, "x").value_at(ov_t));
                                        let ov_h = if is_generator(ov_clip, "shape") {
                                            generated(shape_def, ov_clip, "height", at)
                                                .and_then(|v| v.as_number())
                                                .unwrap_or(0.14)
                                        } else if is_generator(ov_clip, "title") {
                                            generated(title_def, ov_clip, "size", at)
                                                .and_then(|v| v.as_number())
                                                .unwrap_or(0.06)
                                                * 1.6
                                        } else {
                                            0.16
                                        };
                                        let cy = (0.5 + ov_y).clamp(0.0, 1.0);
                                        let ov_top = (cy - ov_h * 0.5).clamp(0.0, 1.0);
                                        let ov_bot = (cy + ov_h * 0.5).clamp(0.0, 1.0);
                                        if cy >= 0.55 {
                                            bottom_safe = bottom_safe
                                                .max((1.0 - ov_top + 0.03).clamp(0.04, 0.45));
                                        } else if cy <= 0.45 {
                                            headroom =
                                                headroom.max((ov_bot + 0.03).clamp(0.04, 0.45));
                                        } else if frame_x.abs() < 1e-4 {
                                            frame_x = if ov_x <= 0.0 { 0.20 } else { -0.20 };
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let avail_h = (1.0 - headroom - bottom_safe).max(0.22);
                    let f_fill = if sub_frac >= 0.99 || bottom_safe > 0.05 {
                        desired_fill.min(avail_h)
                    } else {
                        desired_fill
                    };
                    let h_sub = sub_frac * world_h;
                    let dist = (seen_by.focal * h_sub / (height * f_fill)).max(height * 0.08);
                    // World +Y is down: top of subject (head crown) sits at `target_world[1] - 0.5 * world_h`.
                    let y_top = target_world[1] - 0.5 * world_h;
                    let world_frame_h = h_sub / f_fill;
                    let y_aim = y_top + (0.5 - headroom) * world_frame_h;
                    let aim_center = [target_world[0], y_aim, target_world[2]];
                    // Preserve the horizontal azimuth vector from the camera's placed eye to the
                    // target (defaulting to straight front `-Z` if coincident).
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
                    let world_frame_w = world_frame_h * (width / height);
                    // Shift aim laterally opposite `frame_x` so the subject lands at `0.5 + frame_x`.
                    let shifted_aim = minus(aim_center, times(cam_right, frame_x * world_frame_w));
                    seen_by.eye = add(shifted_aim, times(to_eye, dist));
                    seen_by = seen_by.aimed(shifted_aim, lens.pan, lens.tilt, lens.roll);
                } else {
                    seen_by = seen_by.aimed(target_world, lens.pan, lens.tilt, lens.roll);
                }
            }
        }
        let (eye, forward) = (seen_by.eye, seen_by.forward);
        // Every clip in depth that shows, on a track that shows or not: an effect may read a
        // hidden one. What is on one parent goes where it takes all of it, worked out once.
        let mut taken: HashMap<&Id, (Option<Affine3>, Rigid)> = HashMap::new();
        let mut carried = HashMap::new();
        let mut rigged = HashMap::new();
        let mut materials = HashMap::new();
        for shown in sequence.tracks.iter().flat_map(|track| &track.shown) {
            let clip = &shown.plan.clip;
            if !shown.plan.three_d || !shown.shows(showing) {
                continue;
            }
            let t_clip = clip.time_at(at);
            let mat = Material {
                roughness: (number(&param(clip, "roughness").value_at(t_clip)) as f32)
                    .clamp(0.0, 1.0),
                metallic: (number(&param(clip, "metallic").value_at(t_clip)) as f32)
                    .clamp(0.0, 1.0),
                emissive: (number(&param(clip, "emissive").value_at(t_clip)) as f32).max(0.0),
                cel_bands: (number(&param(clip, "cel_bands").value_at(t_clip)) as f32)
                    .clamp(0.0, 12.0),
            };
            if !mat.is_legacy() {
                materials.insert(clip.id.clone(), mat);
            }
            let Some(parent) = clip.parent.as_ref() else {
                continue;
            };
            if simulated.contains_key(&clip.id) {
                continue;
            }
            let (by, rig) = taken
                .entry(parent)
                .or_insert_with(|| {
                    let taken = sequence.taken_by_parents(clip, at);
                    let rigid = sequence.rigid_by_parents(clip, at, per, height);
                    (carried_by(&taken), rigid)
                })
                .clone();
            if let Some(by) = by {
                carried.insert(clip.id.clone(), by);
            }
            rigged.insert(clip.id.clone(), rig);
        }
        // Where the camera's own line meets the plane at that `z`, or straight across from it on a
        // camera looking along the plane.
        let sharp = read("focus", 0.0) * height;
        let focus = if forward[2].abs() > 1e-6 {
            (sharp - eye[2]) / forward[2]
        } else {
            dot(minus([0.0, 0.0, sharp], eye), forward)
        };
        let (audio, onset) = kernel::sequence_audio_at(sequence, at);
        Self {
            camera: seen_by,
            lights,
            casters: Vec::new(),
            standing: mesh::InTheWay::default(),
            focus,
            aperture: read("aperture", 0.0) * height,
            carried,
            rigged,
            simulated,
            simulated_surfaces,
            materials,
            audio,
            onset,
        }
    }

    /// Sequence audio bands `[rms, bass, mid, high]` at the scene moment.
    pub(super) fn audio(&self) -> [f32; 4] {
        self.audio
    }

    /// Sequence percussive onset at the scene moment.
    pub(super) fn onset(&self) -> f32 {
        self.onset
    }

    /// World position of the camera eye in output pixels.
    pub(super) fn camera_eye(&self) -> Vector {
        self.camera.eye
    }

    /// Active 3D pinhole camera expressed in frame-height world coordinates (`eye / height`,
    /// orthonormal `(right, down, forward)`, and `focal / height`), matching `in_depth`.
    pub(super) fn camera_in_frame_heights(&self) -> crate::SceneCamera {
        let h = self.camera.height.max(1.0);
        crate::SceneCamera {
            eye: [
                self.camera.eye[0] / h,
                self.camera.eye[1] / h,
                self.camera.eye[2] / h,
            ],
            right: self.camera.right,
            down: self.camera.down,
            forward: self.camera.forward,
            focal_norm: self.camera.focal / h,
        }
    }

    /// Its lights as [`Compositor::scene_at`](crate::Compositor::scene_at) gives them: places
    /// and widths in frame heights, as [`Self::camera_in_frame_heights`] has the camera.
    pub(super) fn lights_in_frame_heights(&self) -> Vec<crate::SceneLight> {
        let h = self.camera.height.max(1.0);
        self.lights
            .iter()
            .map(|light| match light {
                Light::Ambient(color) => crate::SceneLight::Ambient { color: *color },
                Light::Point(place, color, _, radius) => crate::SceneLight::Point {
                    place: place.map(|value| value / h),
                    color: *color,
                    radius: radius / h,
                },
                Light::Directional(way, color, _, _) => crate::SceneLight::Directional {
                    way: *way,
                    color: *color,
                },
                Light::Environment(color, track, _) => crate::SceneLight::Environment {
                    color: *color,
                    track: track.clone(),
                },
                Light::Sh { tint, coeffs } => crate::SceneLight::Sh {
                    tint: *tint,
                    coeffs: *coeffs,
                },
            })
            .collect()
    }

    /// Spatial camera twist $\xi \in \mathfrak{se}(3)$ over `dt` seconds satisfying
    /// $T_{\text{next}} = \exp(\xi \cdot \Delta t)\,T_{\text{now}}$, in pixel-world coordinates.
    pub(super) fn camera_twist(&self, next: &Scene, dt: f64) -> kerf_geom::lie::Twist {
        if dt <= 1e-12 || self.camera_bits() == next.camera_bits() {
            return kerf_geom::lie::Twist::ZERO;
        }
        let t_now = kerf_geom::lie::Se3::from_camera(&self.camera);
        let t_next = kerf_geom::lie::Se3::from_camera(&next.camera);
        let xi = t_next.compose(&t_now.inverse()).log();
        let inv_dt = 1.0 / dt;
        kerf_geom::lie::Twist::new(times(xi.omega, inv_dt), times(xi.v, inv_dt))
    }

    /// Where its camera is and how it sees, as bits: what says where a ray through each pixel goes.
    pub(super) fn camera_bits(&self) -> [u64; 16] {
        let [e, r, d, f] = [
            self.camera.eye,
            self.camera.right,
            self.camera.down,
            self.camera.forward,
        ];
        [
            e[0],
            e[1],
            e[2],
            r[0],
            r[1],
            r[2],
            d[0],
            d[1],
            d[2],
            f[0],
            f[1],
            f[2],
            self.camera.focal,
            self.camera.center.0,
            self.camera.center.1,
            self.camera.height,
        ]
        .map(f64::to_bits)
    }

    /// The scene as a pass draws it: seen as it is, with nothing lit and nothing out of focus.
    ///
    /// Keeps `materials` intact so cached GPU triangle streams (`shared_packed_tris`) packed by
    /// guide passes never poison `Pass::Picture` with `Material::DEFAULT`.
    pub(super) fn bare(mut self) -> Self {
        self.lights.clear();
        self.casters.clear();
        self.standing = mesh::InTheWay::default();
        self.aperture = 0.0;
        self
    }

    /// Lightweight clone of the camera, carried parent rigs, and physics poses with no lights,
    /// shadow casters, or depth-of-field aperture — used when sharing one [`Scene`] across
    /// simultaneous AI guide passes (`Ids`, `Depth`, `Relative`, `Normals`, `Motion`).
    pub(super) fn bare_clone(&self) -> Self {
        Self {
            camera: self.camera,
            lights: Vec::new(),
            casters: Vec::new(),
            standing: mesh::InTheWay::default(),
            focus: self.focus,
            aperture: 0.0,
            carried: self.carried.clone(),
            rigged: self.rigged.clone(),
            simulated: self.simulated.clone(),
            simulated_surfaces: self.simulated_surfaces.clone(),
            materials: self.materials.clone(),
            audio: self.audio,
            onset: self.onset,
        }
    }

    /// Depth-pass normalization distance `unit` (`unit / (unit + ahead)`).
    pub(super) fn near_unit(&self) -> f32 {
        (self.camera.height / 2.0 / (DEFAULT_FOV.to_radians() / 2.0).tan()) as f32
    }

    /// Near-clipping distance along the camera's forward axis, in pixels.
    pub(super) fn camera_near(&self) -> f32 {
        (NEAR * self.camera.height) as f32
    }

    /// Camera focal length and principal point for GPU motion guide projection.
    pub(super) fn camera_projection(&self) -> (f32, [f32; 2]) {
        (
            self.camera.focal as f32,
            [self.camera.center.0 as f32, self.camera.center.1 as f32],
        )
    }

    /// How near what is `ahead` along the camera's way is, as a depth pass says it, from 1 at the
    /// camera toward 0 far away: a half where a clip at `z=0` stands before a camera left where it
    /// is. It goes by one over the distance, as a model that reads depth is given it, and by no
    /// more than the scene's own numbers, so that it holds still from frame to frame.
    fn nearness(&self, ahead: f64) -> f32 {
        let unit = f64::from(self.near_unit());
        (unit / (unit + ahead.max(0.0))) as f32
    }

    /// Where the ray through the place `(x, y)` of the output picture meets `plane`, and how far along
    /// the camera's way that is: nowhere if it runs along the plane, or meets it no nearer than the
    /// camera sees or behind it.
    #[inline]
    pub(super) fn meets(&self, plane: &Plane, at: (f64, f64)) -> Option<(Vector, f64)> {
        self.camera.meets(plane.origin, plane.normal, at)
    }

    /// How far each pixel of a plane spreads, from its depths along the camera's way.
    fn blur_radii(&self, depth: &[f32]) -> Vec<f32> {
        let (focus, aperture) = (self.focus as f32, self.aperture as f32);
        let most = (self.camera.height * MOST_BLUR) as f32;
        depth
            .iter()
            .map(|depth| super::focus::radius_at(*depth, focus, aperture, most))
            .collect()
    }

    /// Whether any light here is blocked by what is in its way, which takes the pictures of every
    /// clip in depth to find out.
    pub fn casts_shadows(&self) -> bool {
        self.lights.iter().any(|light| {
            matches!(
                light,
                Light::Point(_, _, shadow, _) | Light::Directional(_, _, shadow, _) if *shadow > 0.0
            )
        })
    }

    /// The tracks whose pictures lights here are all around, as [`Self::light_from`] wants them.
    pub fn environments(&self) -> Vec<String> {
        self.lights
            .iter()
            .filter_map(|light| match light {
                Light::Environment(_, track, _) => Some(track.clone()),
                _ => None,
            })
            .collect()
    }

    /// Have the lights wrapped around `track` take their light from `picture`.
    pub fn light_from(&mut self, track: &str, picture: &Image) {
        let light = Irradiance::of(picture);
        let mut light = Some(light);
        for each in &mut self.lights {
            if let Light::Environment(_, wanted, table) = each
                && wanted == track
                && table.is_none()
            {
                *table = light.take();
                break;
            }
        }
    }

    /// Whether a light here sends many rays, so that it pays to know what is opaque.
    pub(super) fn is_wide(&self) -> bool {
        self.lights.iter().any(|light| {
            matches!(
                light,
                Light::Point(_, _, _, wide) | Light::Directional(_, _, _, wide) if *wide > 0.0
            )
        })
    }

    /// How much of a light gets to `at` on clip `receiver`, going along `way`, a unit long, for
    /// `reach`, with `shadow` of it blocked by what is in its way: all of it where there is nothing.
    /// Supports intra-GLB mesh self-shadowing via slope-scaled normal offset along `shadow_n`.
    fn gets_through(
        &self,
        receiver: &Id,
        at: Vector,
        shadow_n: Vector,
        (way, reach): (Vector, f64),
        shadow: f32,
        self_bias: f64,
    ) -> f32 {
        if shadow <= 0.0 {
            return 1.0;
        }
        let at_self = add(at, times(shadow_n, self_bias));
        let reach_self = if reach.is_finite() {
            (reach - dot(shadow_n, way) * self_bias).max(0.0)
        } else {
            reach
        };
        let through = self
            .casters
            .iter()
            .filter(|caster| caster.clip != *receiver)
            .map(|caster| caster.lets_through(at, way, reach))
            .product::<f32>()
            * self
                .standing
                .lets_through(receiver, at, at_self, way, reach, reach_self);
        1.0 - shadow * (1.0 - through)
    }

    /// [`Self::gets_through`] for a light with a `size`, whose middle lies along `way`: how much gets
    /// to `at` along [`RAYS`] rays, `ray` being the way and the reach of the one that ends that far off
    /// the middle. From here the light goes `spread` to either side of it for each pixel it is away.
    /// The four rays around all of it say which clips and which meshes none of them can meet.
    fn gets_through_across(
        &self,
        receiver: &Id,
        (at, shadow_n, way): (Vector, Vector, Vector),
        (radius, spread): (f64, f64),
        shadow: f32,
        self_bias: f64,
        ray: impl Fn(Vector) -> (Vector, f64),
    ) -> f32 {
        if shadow <= 0.0 {
            return 1.0;
        }
        let (side, other) = square_to(way);
        let off = |(a, b): (f64, f64), by: f64| ray(add(times(side, a * by), times(other, b * by)));
        let out = radius * (1.0 + share() / 2.0);
        let around = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|at| off(at, out));
        let grows = spread * share() / 2.0;
        let mut rays = None;
        let mut through = [1.0f32; RAYS];
        let mut all_alike = 1.0;
        for caster in self
            .casters
            .iter()
            .filter(|caster| caster.clip != *receiver)
        {
            match caster.takes(at, &around) {
                Takes::Nothing => continue,
                Takes::All(lets) => all_alike *= lets,
                Takes::Some => {
                    let rays = rays.get_or_insert_with(|| spiral().map(|at| off(at, radius)));
                    for (through, (way, reach)) in through.iter_mut().zip(rays.iter()) {
                        *through *= caster.lets_some_through(at, (*way, *reach), grows);
                    }
                }
            }
            if all_alike <= 0.0 {
                return 1.0 - shadow;
            }
        }
        // A mesh has no one plane to say which rays can meet it. Its triangles say that none can,
        // where all of them are outside what the four rays around the light go around, and else
        // each ray asks it.
        if !self.standing.is_empty() {
            let beam = mesh::Beam::between(at, way, &around);
            self.standing.reached(&beam, |mesh| {
                if mesh.clip == *receiver {
                    return false;
                }
                let rays = rays.get_or_insert_with(|| spiral().map(|at| off(at, radius)));
                let (mut some_left, mut met) = (false, None);
                for (through, (r_way, reach)) in through.iter_mut().zip(rays.iter()) {
                    // Nothing more is taken of a ray that nothing gets along.
                    if *through != 0.0 {
                        *through *= mesh.lets_through_after(at, *r_way, *reach, &mut met);
                        some_left |= *through != 0.0;
                    }
                }
                !some_left
            });
            if through.iter().any(|&t| t != 0.0) {
                let at_self = add(at, times(shadow_n, self_bias));
                let beam_self = mesh::Beam::between(at_self, way, &around);
                self.standing.reached(&beam_self, |mesh| {
                    if mesh.clip != *receiver {
                        return false;
                    }
                    let rays = rays.get_or_insert_with(|| spiral().map(|at| off(at, radius)));
                    let (mut some_left, mut met) = (false, None);
                    for (through, (r_way, reach)) in through.iter_mut().zip(rays.iter()) {
                        if *through != 0.0 {
                            let rn = dot(*r_way, shadow_n);
                            if rn > 0.05 {
                                let r_reach = if reach.is_finite() {
                                    (*reach - rn * self_bias).max(0.0)
                                } else {
                                    *reach
                                };
                                if r_reach > 1e-4 {
                                    *through *=
                                        mesh.lets_through_after(at_self, *r_way, r_reach, &mut met);
                                }
                            }
                            some_left |= *through != 0.0;
                        }
                    }
                    !some_left
                });
            }
        }
        let through = all_alike * through.iter().sum::<f32>() / RAYS as f32;
        1.0 - shadow * (1.0 - through)
    }

    /// The way a surface at `at` faces, `normal` a unit long, as a normals pass writes it:
    /// toward whoever sees it, in the camera's space, to the right, up, and toward the
    /// camera as red, green, and blue. The color is a display's, as a model reads a file,
    /// and the picture is light.
    /// Where a point of the world is seen on the output picture, in its pixels: nowhere for one
    /// at the eye or behind it.
    pub(super) fn on_screen(&self, at: Vector) -> Option<(f64, f64)> {
        self.camera.on_screen(at)
    }

    pub(super) fn facing(&self, at: Vector, normal: Vector) -> [f32; 3] {
        let seen = if dot(minus(self.camera.eye, at), normal) < 0.0 {
            times(normal, -1.0)
        } else {
            normal
        };
        [
            dot(seen, self.camera.right),
            -dot(seen, self.camera.down),
            -dot(seen, self.camera.forward),
        ]
        .map(|side| kerf_draw::color::to_linear((0.5 + 0.5 * side.clamp(-1.0, 1.0)) as f32))
    }

    /// Untextured neutral grey studio-shaded clay color for a surface at `at` with unit `normal`,
    /// matching `MODE_CLAY` in `raster_guide.wgsl`.
    pub(super) fn clay(&self, at: Vector, normal: Vector) -> [f32; 3] {
        let seen = if dot(minus(self.camera.eye, at), normal) < 0.0 {
            times(normal, -1.0)
        } else {
            normal
        };
        let sx = dot(seen, self.camera.right);
        let sy = -dot(seen, self.camera.down);
        let sz = -dot(seen, self.camera.forward);
        // Studio key (-0.35, 0.55, sqrt(0.575)) + fill (0.60, 0.20, sqrt(0.60)).
        let key = 0.5 + 0.5 * (sx * -0.35 + sy * 0.55 + sz * 0.758_287_5);
        let fill = (sx * 0.60 + sy * 0.20 + sz * 0.774_596_7).max(0.0);
        let g =
            kerf_draw::color::to_linear((0.18 + 0.54 * key + 0.16 * fill).clamp(0.0, 1.0) as f32);
        [g, g, g]
    }

    /// Domain-invariant symbolic RGB cue color: clip identity hue (`id_linear`) modulated by
    /// camera-space studio shading plus a crisp Fresnel silhouette rim highlight.
    pub(super) fn cue(&self, at: Vector, normal: Vector, id_linear: [f32; 3]) -> [f32; 3] {
        let to_eye = minus(self.camera.eye, at);
        let seen = if dot(to_eye, normal) < 0.0 {
            times(normal, -1.0)
        } else {
            normal
        };
        let sx = dot(seen, self.camera.right);
        let sy = -dot(seen, self.camera.down);
        let sz = -dot(seen, self.camera.forward);
        let key = 0.5 + 0.5 * (sx * -0.35 + sy * 0.55 + sz * 0.758_287_5);
        let fill = (sx * 0.60 + sy * 0.20 + sz * 0.774_596_7).max(0.0);
        let shade_lin =
            kerf_draw::color::to_linear((0.36 + 0.50 * key + 0.14 * fill).clamp(0.0, 1.0) as f32);
        let ndotv = dot(unit(to_eye), seen).clamp(0.0, 1.0) as f32;
        let rim = if ndotv < 0.35 {
            let t = (0.35 - ndotv) / 0.35;
            t * t * 0.45
        } else {
            0.0
        };
        [
            (id_linear[0] * shade_lin + rim * (0.35 + 0.65 * id_linear[0])).clamp(0.0, 1.0),
            (id_linear[1] * shade_lin + rim * (0.35 + 0.65 * id_linear[1])).clamp(0.0, 1.0),
            (id_linear[2] * shade_lin + rim * (0.35 + 0.65 * id_linear[2])).clamp(0.0, 1.0),
        ]
    }

    /// How far away a clip is, along the camera's way, for drawing far to near: its middle, where
    /// its plane has it.
    pub fn depth(&self, plan: &ClipPlan, placement: &Placement) -> f64 {
        let size = (f64::from(plan.size.0), f64::from(plan.size.1));
        let middle = Plane::of(self, plan, size, placement).middle;
        dot(minus(middle, self.camera.eye), self.camera.forward)
    }

    /// How far down the world a clip goes for what takes it `fall` down the frame before its
    /// parents move it in depth: as far, unless one of them tips it, and then it goes back or
    /// across as well, and there is no saying.
    pub(super) fn falls(&self, plan: &ClipPlan, fall: f64) -> Option<f64> {
        let Some(carried) = self.carried.get(&plan.clip.id) else {
            return Some(fall);
        };
        let [across, down, back] = carried.apply_vec([0.0, fall, 0.0]);
        (across.abs() <= 1e-9 * down.abs() && back.abs() <= 1e-9 * down.abs()).then_some(down)
    }

    /// The PBR material of clip `id` (defaults to legacy matte).
    pub(super) fn material(&self, id: &Id) -> Material {
        self.materials.get(id).copied().unwrap_or(Material::DEFAULT)
    }

    /// Energy-conserving Cook–Torrance GGX PBR + Turquin (2019) multi-scattering compensation +
    /// HDR emissive, matching `kerf-gpu/src/depth.wgsl::shade`. Runs the exact legacy Lambertian
    /// path when `roughness == 1, metallic == 0, emissive == 0`.
    pub(super) fn shade(
        &self,
        receiver: &Id,
        albedo: [f32; 3],
        at: Vector,
        normal: Vector,
        outside: bool,
    ) -> [f32; 3] {
        self.shade_with_material(
            receiver,
            PartMaterial::from_clip(self.material(receiver)),
            albedo,
            at,
            normal,
            outside,
        )
    }

    /// Evaluate Cook–Torrance GGX PBR with an explicit resolved [`PartMaterial`] (supporting
    /// per-part glTF `metallicFactor`/`roughnessFactor`/`emissiveFactor` + analytical 3-band
    /// hemisphere IBL + unconvolved specular environment radiance).
    pub(super) fn shade_with_material(
        &self,
        receiver: &Id,
        mat: PartMaterial,
        albedo: [f32; 3],
        at: Vector,
        normal: Vector,
        outside: bool,
    ) -> [f32; 3] {
        if mat.is_legacy() {
            return match self.lit_by(receiver, at, normal, outside) {
                Some(light) => [0, 1, 2].map(|c| albedo[c] * light[c]),
                None => albedo,
            };
        }
        let emissive = mat.clip_emissive.max(0.0);
        let emissive_rgb = mat.emissive_rgb.map(|v| v.max(0.0));
        if self.lights.is_empty() {
            let gain = 1.0 + emissive;
            return [
                albedo[0] * gain + emissive_rgb[0],
                albedo[1] * gain + emissive_rgb[1],
                albedo[2] * gain + emissive_rgb[2],
            ];
        }
        let roughness = mat.roughness.clamp(0.045, 1.0);
        let metallic = mat.metallic.clamp(0.0, 1.0);
        let v = unit(minus(self.camera.eye, at));
        let n = if outside || dot(v, normal) >= 0.0 {
            normal
        } else {
            times(normal, -1.0)
        };
        let n_dot_v = (dot(n, v) as f32).max(1e-4);
        let alpha = roughness * roughness;
        let f0 = [0, 1, 2].map(|c| (0.04 + (albedo[c] - 0.04) * metallic).clamp(0.0, 1.0));
        let diffuse_albedo = [0, 1, 2].map(|c| albedo[c] * (1.0 - metallic));
        let [ab_x, ab_y] = env_brdf_approx(roughness, n_dot_v);
        let e_ss = (ab_x + ab_y).clamp(0.05, 1.0);
        let ms_ratio = (1.0 - e_ss) / e_ss;
        let f_ms = [0, 1, 2].map(|c| 1.0 + f0[c] * ms_ratio);
        let r_spec_ibl = [0, 1, 2].map(|c| (f0[c] * ab_x + ab_y) * f_ms[c]);
        let k_d_ibl = [0, 1, 2].map(|c| diffuse_albedo[c] * (1.0 - r_spec_ibl[c]).clamp(0.0, 1.0));
        let vn = dot(v, n);
        let refl_dir = minus(times(n, 2.0 * vn), v);
        let refl = unit([
            refl_dir[0] + (n[0] - refl_dir[0]) * f64::from(alpha),
            refl_dir[1] + (n[1] - refl_dir[1]) * f64::from(alpha),
            refl_dir[2] + (n[2] - refl_dir[2]) * f64::from(alpha),
        ]);

        let occ = if mat.occlusion.is_finite() {
            mat.occlusion.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut sum = [0.0f32; 3];
        for light in &self.lights {
            match light {
                Light::Ambient(color) => {
                    // Isotropic white-furnace uniform dome: `L_env(omega) = color` everywhere so
                    // conductors (`metallic=1, albedo=1`) conserve unit energy across all roughness.
                    for c in 0..3 {
                        sum[c] += (k_d_ibl[c] + r_spec_ibl[c]) * color[c] * occ;
                    }
                }
                Light::Environment(color, _, table) => {
                    let Some(table) = table else {
                        continue;
                    };
                    let diff_env = table.toward(n);
                    let spec_sharp = table.radiance_toward(refl);
                    let spec_diff = table.toward(refl);
                    for c in 0..3 {
                        let spec_env = spec_sharp[c] + (spec_diff[c] - spec_sharp[c]) * alpha;
                        sum[c] +=
                            (k_d_ibl[c] * diff_env[c] + r_spec_ibl[c] * spec_env) * color[c] * occ;
                    }
                }
                Light::Sh { tint, coeffs } => {
                    let diff_sh = eval_sh_order2(coeffs, n);
                    let spec_sh = eval_sh_order2(coeffs, refl);
                    for c in 0..3 {
                        sum[c] +=
                            (k_d_ibl[c] * diff_sh[c] + r_spec_ibl[c] * spec_sh[c]) * tint[c] * occ;
                    }
                }
                Light::Point(place, color, shadow, radius) => {
                    let to = minus(*place, at);
                    let way = unit(to);
                    let raw_ndl = dot(way, n);
                    if raw_ndl <= 0.0 {
                        continue;
                    }
                    let reach = dot(to, to).sqrt();
                    let self_bias =
                        (0.003 + 0.006 * (1.0 - raw_ndl.clamp(0.0, 1.0))) * self.camera.focal;
                    let (through, alpha_eff) = if *radius > 0.0 {
                        let ray = |off| {
                            let to = add(to, off);
                            let reach = dot(to, to).sqrt();
                            (times(to, 1.0 / reach.max(1e-12)), reach)
                        };
                        let wide = (*radius, *radius / reach.max(1e-12));
                        let t = self.gets_through_across(
                            receiver,
                            (at, n, way),
                            wide,
                            *shadow,
                            self_bias,
                            ray,
                        );
                        let ae =
                            (alpha + (*radius as f32) / (2.0 * (reach as f32).max(1e-3))).min(1.0);
                        (t, ae)
                    } else {
                        (
                            self.gets_through(receiver, at, n, (way, reach), *shadow, self_bias),
                            alpha,
                        )
                    };
                    add_direct_pbr(
                        &mut sum,
                        (v, n, way, n_dot_v),
                        (alpha, alpha_eff, f0, diffuse_albedo, f_ms),
                        (*color, through, mat.cel_bands),
                    );
                }
                Light::Directional(dir, color, shadow, spread) => {
                    let back = times(*dir, -1.0);
                    let raw_ndl = dot(back, n);
                    if raw_ndl <= 0.0 {
                        continue;
                    }
                    let self_bias =
                        (0.003 + 0.006 * (1.0 - raw_ndl.clamp(0.0, 1.0))) * self.camera.focal;
                    let (through, alpha_eff) = if *spread > 0.0 {
                        let ray = |off| (unit(add(back, off)), f64::INFINITY);
                        let wide = (*spread, *spread);
                        let t = self.gets_through_across(
                            receiver,
                            (at, n, back),
                            wide,
                            *shadow,
                            self_bias,
                            ray,
                        );
                        let ae = (alpha + (*spread as f32) * 0.5).min(1.0);
                        (t, ae)
                    } else {
                        (
                            self.gets_through(
                                receiver,
                                at,
                                n,
                                (back, f64::INFINITY),
                                *shadow,
                                self_bias,
                            ),
                            alpha,
                        )
                    };
                    add_direct_pbr(
                        &mut sum,
                        (v, n, back, n_dot_v),
                        (alpha, alpha_eff, f0, diffuse_albedo, f_ms),
                        (*color, through, mat.cel_bands),
                    );
                }
            }
        }
        [0, 1, 2].map(|c| sum[c] + albedo[c] * emissive + emissive_rgb[c])
    }

    fn lit_by(&self, receiver: &Id, at: Vector, normal: Vector, outside: bool) -> Option<[f32; 3]> {
        if self.lights.is_empty() {
            return None;
        }
        let facing = |cosine: f64| {
            if outside {
                cosine.max(0.0)
            } else {
                cosine.abs()
            }
        };
        let mut sum = [0.0f32; 3];
        for light in &self.lights {
            let (color, facing, through) = match light {
                Light::Ambient(color) => (color, 1.0, 1.0),
                Light::Environment(color, _, table) => {
                    let Some(table) = table else {
                        continue;
                    };
                    // A flat clip faces whichever way it is seen from.
                    let seen = outside || dot(minus(self.camera.eye, at), normal) >= 0.0;
                    let light = table.toward(if seen { normal } else { times(normal, -1.0) });
                    for ((sum, light), color) in sum.iter_mut().zip(light).zip(color) {
                        *sum += light * color;
                    }
                    continue;
                }
                Light::Sh { tint, coeffs } => {
                    let seen = outside || dot(minus(self.camera.eye, at), normal) >= 0.0;
                    let n = if seen { normal } else { times(normal, -1.0) };
                    let diff_sh = eval_sh_order2(coeffs, n);
                    for ((sum, light), color) in sum.iter_mut().zip(diff_sh).zip(tint) {
                        *sum += light * color;
                    }
                    continue;
                }
                Light::Point(place, color, shadow, radius) => {
                    let to = minus(*place, at);
                    let way = unit(to);
                    let cos_n = dot(way, normal);
                    let facing = facing(cos_n);
                    // What faces away from a light gets none of it, whatever is in the light's
                    // way, which is then not asked what it lets through.
                    if facing == 0.0 {
                        continue;
                    }
                    let shadow_n = if cos_n >= 0.0 {
                        normal
                    } else {
                        times(normal, -1.0)
                    };
                    let self_bias =
                        (0.003 + 0.006 * (1.0 - facing.clamp(0.0, 1.0))) * self.camera.focal;
                    let reach = dot(to, to).sqrt();
                    let through = if *radius > 0.0 {
                        let ray = |off| {
                            let to = add(to, off);
                            let reach = dot(to, to).sqrt();
                            (times(to, 1.0 / reach.max(1e-12)), reach)
                        };
                        let wide = (*radius, *radius / reach.max(1e-12));
                        self.gets_through_across(
                            receiver,
                            (at, shadow_n, way),
                            wide,
                            *shadow,
                            self_bias,
                            ray,
                        )
                    } else {
                        self.gets_through(receiver, at, shadow_n, (way, reach), *shadow, self_bias)
                    };
                    (color, facing, through)
                }
                Light::Directional(way, color, shadow, spread) => {
                    let back = times(*way, -1.0);
                    let cos_n = dot(back, normal);
                    let facing = facing(cos_n);
                    // As under a point light.
                    if facing == 0.0 {
                        continue;
                    }
                    let shadow_n = if cos_n >= 0.0 {
                        normal
                    } else {
                        times(normal, -1.0)
                    };
                    let self_bias =
                        (0.003 + 0.006 * (1.0 - facing.clamp(0.0, 1.0))) * self.camera.focal;
                    let through = if *spread > 0.0 {
                        let ray = |off| (unit(add(back, off)), f64::INFINITY);
                        let wide = (*spread, *spread);
                        self.gets_through_across(
                            receiver,
                            (at, shadow_n, back),
                            wide,
                            *shadow,
                            self_bias,
                            ray,
                        )
                    } else {
                        self.gets_through(
                            receiver,
                            at,
                            shadow_n,
                            (back, f64::INFINITY),
                            *shadow,
                            self_bias,
                        )
                    };
                    (color, facing, through)
                }
            };
            for (sum, channel) in sum.iter_mut().zip(color) {
                *sum += channel * facing as f32 * through;
            }
        }
        Some(sum)
    }
}

/// `picture`, a clip in depth's own, as a depth pass has it: each of its pixels as grey as it is near
/// ([`Scene::nearness`]), where and as much as it was there. A solid's sides take what its face has
/// beside them, as they take its color.
pub(super) fn shade_by_depth(
    scene: &Scene,
    plan: &ClipPlan,
    picture: &mut Image,
    placement: &Placement,
) {
    let (w, h) = (picture.w, picture.h);
    let plane = Plane::of(scene, plan, (w as f64, h as f64), placement);
    picture
        .px
        .par_chunks_mut(4 * w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.chunks_mut(4).enumerate() {
                let at = plane.point(x as f64 + 0.5, y as f64 + 0.5);
                let ahead = dot(minus(at, scene.camera.eye), scene.camera.forward);
                // The grey is a display's, as a model reads a file, and the picture is light.
                let grey = kerf_draw::color::to_linear(scene.nearness(ahead)) * pixel[3];
                pixel[..3].fill(grey);
            }
        });
}

/// The most a motion pass says of how far a thing goes in a frame, either way across or down, in
/// frame heights: one that goes further is said to go this far.
pub(super) const MOST_MOTION: f64 = 0.125;

/// How far something goes in a frame, across and down in output pixels of a frame `height` tall, as
/// a motion pass has it: red by how far right and green by how far down, mid grey for not at all
/// and full for [`MOST_MOTION`] of the frame's height, and blue full, which says something is
/// there. The color is a display's, as a model reads a file, and the picture is light.
pub(super) fn motion_max(height: f64) -> f32 {
    (MOST_MOTION * height.max(1.0)) as f32
}

pub(super) fn motion_color((across, down): (f64, f64), height: f64) -> [f32; 3] {
    let most = MOST_MOTION * height.max(1.0);
    let side =
        |by: f64| kerf_draw::color::to_linear((0.5 + 0.5 * (by / most).clamp(-1.0, 1.0)) as f32);
    [side(across), side(down), 1.0]
}

/// `picture`, a clip's own, as a motion pass has what holds still.
pub(super) fn shade_still(picture: &mut Image) {
    let color = motion_color((0.0, 0.0), 1.0);
    picture.px.par_chunks_mut(4).for_each(|pixel| {
        let alpha = pixel[3];
        for (channel, color) in pixel[..3].iter_mut().zip(color) {
            *channel = color * alpha;
        }
    });
}

/// `picture`, a clip out of depth's own, as a motion pass has it: each of its pixels by how far
/// what it shows goes in a frame, `moved` being where an output pixel's clip is a frame on.
pub(super) fn shade_by_motion_flat(
    picture: &mut Image,
    to_output: &Affine,
    moved: &Affine,
    height: f64,
) {
    let w = picture.w;
    picture
        .px
        .par_chunks_mut(4 * w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.chunks_mut(4).enumerate() {
                let from = to_output.apply(Vec2::new(x as f64 + 0.5, y as f64 + 0.5));
                let to = moved.apply(from);
                let color = motion_color((to.x - from.x, to.y - from.y), height);
                let alpha = pixel[3];
                for (channel, color) in pixel[..3].iter_mut().zip(color) {
                    *channel = color * alpha;
                }
            }
        });
}

/// `picture`, a clip in depth's own, as a motion pass has it: each of its pixels by how far the
/// place of the clip it shows goes on the screen in a frame, from where the scene `now` sees it,
/// the clip as `placement.0` has it, to where the scene a frame on sees it, as `placement.1`
/// has it then, of a frame `height` tall. A place behind either camera is said to hold still.
pub(super) fn shade_by_motion(
    (now, next): (&Scene, &Scene),
    plan: &ClipPlan,
    picture: &mut Image,
    placement: (&Placement, &Placement),
    height: f64,
) {
    let (w, h) = (picture.w, picture.h);
    let size = (w as f64, h as f64);
    let here = Plane::of(now, plan, size, placement.0);
    let there = Plane::of(next, plan, size, placement.1);
    picture
        .px
        .par_chunks_mut(4 * w.max(1))
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.chunks_mut(4).enumerate() {
                let (u, v) = (x as f64 + 0.5, y as f64 + 0.5);
                let moved = match (
                    now.on_screen(here.point(u, v)),
                    next.on_screen(there.point(u, v)),
                ) {
                    (Some(from), Some(to)) => (to.0 - from.0, to.1 - from.1),
                    _ => (0.0, 0.0),
                };
                let color = motion_color(moved, height);
                let alpha = pixel[3];
                for (channel, color) in pixel[..3].iter_mut().zip(color) {
                    *channel = color * alpha;
                }
            }
        });
}

/// A clip in depth as which way it faces: one color, a plane facing one way all over.
pub(super) fn shade_by_facing(
    scene: &Scene,
    plan: &ClipPlan,
    picture: &mut Image,
    placement: &Placement,
) {
    let (w, h) = (picture.w, picture.h);
    let plane = Plane::of(scene, plan, (w as f64, h as f64), placement);
    let color = scene.facing(plane.point(w as f64 / 2.0, h as f64 / 2.0), plane.normal);
    picture.px.par_chunks_mut(4).for_each(|pixel| {
        let alpha = pixel[3];
        for (channel, color) in pixel[..3].iter_mut().zip(color) {
            *channel = color * alpha;
        }
    });
}

/// Neutral flat mid-dark backdrop grey for out-of-depth 2D clips in `Pass::Clay`.
pub(super) fn clay_backdrop_color() -> [f32; 3] {
    let g = kerf_draw::color::to_linear(0.24);
    [g, g, g]
}

/// A clip in depth shaded as untextured neutral studio clay (matching [`Scene::clay`]).
pub(super) fn shade_by_clay(
    scene: &Scene,
    plan: &ClipPlan,
    picture: &mut Image,
    placement: &Placement,
) {
    let (w, h) = (picture.w, picture.h);
    let plane = Plane::of(scene, plan, (w as f64, h as f64), placement);
    let color = scene.clay(plane.point(w as f64 / 2.0, h as f64 / 2.0), plane.normal);
    picture.px.par_chunks_mut(4).for_each(|pixel| {
        let alpha = pixel[3];
        for (channel, color) in pixel[..3].iter_mut().zip(color) {
            *channel = color * alpha;
        }
    });
}

/// A clip in depth shaded as a symbolic RGB cue pass (matching [`Scene::cue`]).
pub(super) fn shade_by_cue(
    scene: &Scene,
    plan: &ClipPlan,
    picture: &mut Image,
    placement: &Placement,
    id_linear: [f32; 3],
) {
    let (w, h) = (picture.w, picture.h);
    let plane = Plane::of(scene, plan, (w as f64, h as f64), placement);
    let color = scene.cue(
        plane.point(w as f64 / 2.0, h as f64 / 2.0),
        plane.normal,
        id_linear,
    );
    picture.px.par_chunks_mut(4).for_each(|pixel| {
        let alpha = pixel[3];
        for (channel, color) in pixel[..3].iter_mut().zip(color) {
            *channel = color * alpha;
        }
    });
}

/// A clip's plane in the world: where its picture's first pixel is, and how far each of its pixels
/// goes across and down.
#[derive(Clone, Copy)]
pub(super) struct Plane {
    origin: Vector,
    across: Vector,
    down: Vector,
    /// `across` by `down`, and its square, for going from the world to the picture.
    perpendicular: Vector,
    area: f64,
    normal: Vector,
    middle: Vector,
}

impl Plane {
    /// The plane of a clip of `size` pixels as `placement` has it: at that time of its own, its
    /// pixels taken to where its 2D geometry puts them, its parents' with its own. That as it is
    /// in depth, about the world's middle, then held in depth by the clip about its own middle
    /// as its numbers are at that time, and then by its parents in depth as `scene` has them.
    pub fn of(scene: &Scene, plan: &ClipPlan, size: (f64, f64), placement: &Placement) -> Self {
        let clip = &plan.clip;
        let (time, to_output) = (placement.time(), &placement.to_output);
        if let Some(&(pose, _twist)) = scene.simulated.get(&clip.id) {
            let (base, _) = lifted(to_output, size, scene.camera.center, [0.0; 3], None);
            let len_x = dot(base.x, base.x).sqrt().max(1e-9);
            let len_y = dot(base.y, base.y).sqrt().max(1e-9);
            let [rx, ry, rz] = pose.rot.to_basis();
            let across = times(rx, len_x);
            let down = times(ry, len_y);
            let middle = times(pose.trans, scene.camera.height);
            let origin = minus(
                minus(middle, times(across, size.0 / 2.0)),
                times(down, size.1 / 2.0),
            );
            let perpendicular = cross(across, down);
            return Self {
                origin,
                across,
                down,
                perpendicular,
                area: dot(perpendicular, perpendicular),
                normal: rz,
                middle,
            };
        }
        if let Some(plane) = geodesic_mesh_plane(scene, clip, size, placement) {
            return plane;
        }
        let read = |name: &str| number(&param(clip, name).value_at(time));
        let numbers = [
            read("z") * scene.camera.height,
            read("rotate_x"),
            read("rotate_y"),
        ];
        let carried = scene.carried.get(&clip.id);
        let (place, middle) = lifted(to_output, size, scene.camera.center, numbers, carried);
        let (across, down) = (place.x, place.y);
        let perpendicular = cross(across, down);
        Self {
            origin: place.t,
            across,
            down,
            perpendicular,
            area: dot(perpendicular, perpendicular),
            normal: unit(perpendicular),
            middle,
        }
    }

    /// Where it is, as bits.
    pub(super) fn bits(&self) -> [u64; 15] {
        let [o, a, d, n, m] = [
            self.origin,
            self.across,
            self.down,
            self.normal,
            self.middle,
        ];
        [
            o[0], o[1], o[2], a[0], a[1], a[2], d[0], d[1], d[2], n[0], n[1], n[2], m[0], m[1],
            m[2],
        ]
        .map(f64::to_bits)
    }

    /// How many pixels of the world a pixel of its picture is, however its sides differ.
    pub(super) fn pixel_size(&self) -> f64 {
        (dot(self.across, self.across) * dot(self.down, self.down))
            .powf(0.25)
            .max(1e-6)
    }

    /// How much wider across a pixel of its picture is than [`Self::pixel_size`], and narrower down:
    /// 1 unless it is scaled unevenly.
    pub(super) fn stretch(&self) -> f64 {
        let stretch =
            (dot(self.across, self.across) / dot(self.down, self.down).max(1e-12)).powf(0.25);
        if (stretch - 1.0).abs() < 1e-6 {
            1.0
        } else {
            stretch.max(1e-6)
        }
    }

    /// The plane this far behind this one, its picture lying over the same pixels.
    fn pushed(&self, by: f64) -> Self {
        Self {
            origin: add(self.origin, times(self.normal, by)),
            middle: add(self.middle, times(self.normal, by)),
            ..*self
        }
    }

    /// A point of the plane, in the picture's own terms: `u` across and `v` down, in its pixels.
    fn point(&self, u: f64, v: f64) -> Vector {
        add(self.origin, add(times(self.across, u), times(self.down, v)))
    }

    /// Where a point of the plane is in the picture's own terms, which need not be square.
    pub(super) fn at(&self, hit: Vector) -> (f64, f64) {
        let from = minus(hit, self.origin);
        (
            dot(cross(from, self.down), self.perpendicular) / self.area,
            dot(cross(self.across, from), self.perpendicular) / self.area,
        )
    }

    /// Whether any edge of the rectangle `crop` of this plane goes through that of another.
    fn pierces(&self, crop: Rect, other: &Plane, other_crop: Rect) -> bool {
        let corners = self.corners(crop);
        (0..4).any(|index| {
            let (a, b) = (corners[index], corners[(index + 1) % 4]);
            let side = |point: Vector| dot(minus(point, other.origin), other.normal);
            let (from, to) = (side(a), side(b));
            // On one side of it, or lying in it, an edge does not go through.
            if from * to >= 0.0 {
                return false;
            }
            let (u, v) = other.at(add(a, times(minus(b, a), from / (from - to))));
            u >= other_crop.x
                && u <= other_crop.right()
                && v >= other_crop.y
                && v <= other_crop.bottom()
        })
    }

    /// Whether the rectangles `crop` of this plane and `other_crop` of another cross. Two flat
    /// rectangles cross just where an edge of one goes through the other.
    pub fn crosses(&self, crop: Rect, other: &Plane, other_crop: Rect) -> bool {
        self.pierces(crop, other, other_crop) || other.pierces(other_crop, self, crop)
    }

    /// The corners of the rectangle `crop` of this plane, in the world.
    fn corners(&self, crop: Rect) -> [Vector; 4] {
        [
            self.point(crop.x, crop.y),
            self.point(crop.right(), crop.y),
            self.point(crop.right(), crop.bottom()),
            self.point(crop.x, crop.bottom()),
        ]
    }

    /// How far `point` is from this plane, the way its normal goes.
    fn off(&self, point: Vector) -> f64 {
        dot(minus(point, self.origin), self.normal)
    }

    /// How far along the way `scene` is seen the rectangle `crop` of this plane is: the least and
    /// the most of it.
    pub fn ahead(&self, crop: Rect, scene: &Scene) -> (f64, f64) {
        ahead_of(scene, self.corners(crop).iter().copied())
    }

    /// Whether the rectangle `crop` of this plane, drawn before `other_crop` of `other` since its
    /// middle is the farther, is behind it wherever one is over the other as `scene` is seen: all of
    /// it is past the other's plane, or all of the other is on the eye's side of this one. When
    /// neither is so, their middles may have them the wrong way round, as a floor's middle is nearer
    /// than what stands on its far half, though the floor is behind it there.
    pub fn surely_behind(
        &self,
        crop: Rect,
        other: &Plane,
        other_crop: Rect,
        scene: &Scene,
    ) -> bool {
        let slack = f64::from(SAME_DEPTH);
        // Past a plane is the side of it the eye is not on. An eye in a plane sees it edge on.
        let eye = other.off(scene.camera.eye);
        let past = self
            .corners(crop)
            .iter()
            .all(|corner| other.off(*corner) * eye.signum() <= slack);
        if past {
            return true;
        }
        let eye = self.off(scene.camera.eye);
        other
            .corners(other_crop)
            .iter()
            .all(|corner| self.off(*corner) * eye.signum() >= -slack)
    }
}

fn narrow(a: Vector) -> [f32; 3] {
    [a[0] as f32, a[1] as f32, a[2] as f32]
}

impl Scene {
    /// Whether a camera here blurs what is out of focus.
    pub(super) fn has_aperture(&self) -> bool {
        self.aperture > 0.0
    }

    /// What goes into [`Self::blur_radii`], for the GPU. When `zero_no_depth` is set (for meshes,
    /// matching `mesh::draw`), pixels without surface depth keep radius `0` instead of `most`.
    pub(super) fn focus_for_gpu(&self, zero_no_depth: bool) -> kerf_gpu::focus::Focus {
        let most = (self.camera.height * MOST_BLUR) as f32;
        kerf_gpu::focus::Focus {
            focus: self.focus as f32,
            aperture: self.aperture as f32,
            most,
            no_depth_radius: if zero_no_depth { 0.0 } else { most },
            margin: super::focus::MARGIN,
        }
    }

    /// The tracks of the lights all around, by the place of each among the lights.
    pub(super) fn environments_by_light(&self) -> Vec<(usize, String)> {
        self.lights
            .iter()
            .enumerate()
            .filter_map(|(place, light)| match light {
                Light::Environment(_, track, _) => Some((place, track.clone())),
                _ => None,
            })
            .collect()
    }

    /// How this scene is seen and lit, for the GPU: its world from the eye, in 32 bits, including
    /// per-clip PBR material parameters indexed by `numbers`.
    pub(super) fn seen_with_materials(&self, numbers: &[Id]) -> kerf_gpu::depth::Seen {
        let mut seen = self.seen();
        if !self.materials.is_empty() {
            seen.materials = numbers
                .iter()
                .map(|id| self.material(id).to_vec4())
                .collect();
        }
        seen
    }

    /// How this scene is seen and lit, for the GPU: its world from the eye, in 32 bits.
    pub(super) fn seen(&self) -> kerf_gpu::depth::Seen {
        use kerf_gpu::depth::{Light as GpuLight, LightKind};
        let mut sh_lights = Vec::new();
        let lights = self
            .lights
            .iter()
            .enumerate()
            .map(|(index, light)| match light {
                Light::Ambient(color) => GpuLight {
                    kind: LightKind::Ambient,
                    place: [0.0; 3],
                    color: *color,
                    shadow: 0.0,
                    wide: 0.0,
                },
                Light::Point(place, color, shadow, radius) => GpuLight {
                    kind: LightKind::Point,
                    place: narrow(minus(*place, self.camera.eye)),
                    color: *color,
                    shadow: *shadow,
                    wide: *radius as f32,
                },
                Light::Directional(way, color, shadow, spread) => GpuLight {
                    kind: LightKind::Directional,
                    place: narrow(times(*way, -1.0)),
                    color: *color,
                    shadow: *shadow,
                    wide: *spread as f32,
                },
                Light::Environment(color, _, _) => GpuLight {
                    kind: LightKind::Environment,
                    place: [0.0; 3],
                    color: *color,
                    shadow: 0.0,
                    wide: 0.0,
                },
                Light::Sh { tint, coeffs } => {
                    sh_lights.push((index, *coeffs));
                    GpuLight {
                        kind: LightKind::Sh,
                        place: [0.0; 3],
                        color: *tint,
                        shadow: 0.0,
                        wide: 0.0,
                    }
                }
            })
            .collect();
        kerf_gpu::depth::Seen {
            right: narrow(self.camera.right),
            down: narrow(self.camera.down),
            forward: narrow(self.camera.forward),
            focal: self.camera.focal as f32,
            center: [self.camera.center.0 as f32, self.camera.center.1 as f32],
            near: (NEAR * self.camera.height) as f32,
            lights,
            spiral: spiral()
                .iter()
                .map(|(a, b)| [*a as f32, *b as f32])
                .collect(),
            share: share() as f32,
            materials: Vec::new(),
            sh_lights,
        }
    }

    /// `plane`, for the GPU.
    pub(super) fn plane_for_gpu(&self, plane: &Plane) -> kerf_gpu::depth::Plane {
        let per = |way: Vector| 1.0 / dot(way, way).sqrt().max(1e-12);
        kerf_gpu::depth::Plane {
            origin: narrow(minus(plane.origin, self.camera.eye)),
            normal: narrow(plane.normal),
            to_u: narrow(times(
                cross(plane.down, plane.perpendicular),
                1.0 / plane.area,
            )),
            to_v: narrow(times(
                cross(plane.perpendicular, plane.across),
                1.0 / plane.area,
            )),
            across: narrow(unit(plane.across)),
            down: narrow(unit(plane.down)),
            per_across: per(plane.across) as f32,
            per_down: per(plane.down) as f32,
        }
    }

    /// The planes of a clip for what stands in a light's way: itself, and through its depth as
    /// [`Caster::through_its_depth`] has them, each with how far a `bevel` takes its outline in there,
    /// in pixels of its picture.
    pub(super) fn casting_planes(
        &self,
        plane: &Plane,
        depth: f64,
        (bevel, round): (f64, bool),
    ) -> Vec<(kerf_gpu::depth::Plane, f64)> {
        if depth <= 0.0 {
            return vec![(self.plane_for_gpu(plane), 0.0)];
        }
        let per = plane.pixel_size();
        (0..SLICES)
            .map(|slice| {
                let by = depth * slice as f64 / (SLICES - 1) as f64;
                let inset = inset_at(bevel, depth, by, round) / per;
                (self.plane_for_gpu(&plane.pushed(by)), inset)
            })
            .collect()
    }

    /// Where the back of a solid `depth` deep lies, from the eye.
    pub(super) fn back_for_gpu(&self, plane: &Plane, depth: f64) -> [f32; 3] {
        narrow(minus(plane.pushed(depth).origin, self.camera.eye))
    }

    /// Depth-pass plane coefficients for the GPU, matching [`shade_by_depth`].
    pub(super) fn depth_for_gpu(
        &self,
        plan: &ClipPlan,
        size: (f64, f64),
        placement: &Placement,
    ) -> kerf_gpu::pass::Depth {
        let plane = Plane::of(self, plan, size, placement);
        let origin = minus(plane.origin, self.camera.eye);
        let unit = self.camera.height / 2.0 / (DEFAULT_FOV.to_radians() / 2.0).tan();
        kerf_gpu::pass::Depth {
            base: dot(origin, self.camera.forward) as f32,
            du: dot(plane.across, self.camera.forward) as f32,
            dv: dot(plane.down, self.camera.forward) as f32,
            unit: unit as f32,
        }
    }

    /// Normals-pass flat color for a 3D clip plane on the GPU, matching [`shade_by_facing`].
    pub(super) fn facing_for_gpu(
        &self,
        plan: &ClipPlan,
        size: (f64, f64),
        placement: &Placement,
    ) -> [f32; 3] {
        let plane = Plane::of(self, plan, size, placement);
        self.facing(plane.point(size.0 / 2.0, size.1 / 2.0), plane.normal)
    }

    /// Clay-pass flat color for a 3D clip plane on the GPU, matching [`shade_by_clay`].
    pub(super) fn clay_for_gpu(
        &self,
        plan: &ClipPlan,
        size: (f64, f64),
        placement: &Placement,
    ) -> [f32; 3] {
        let plane = Plane::of(self, plan, size, placement);
        self.clay(plane.point(size.0 / 2.0, size.1 / 2.0), plane.normal)
    }

    pub(super) fn cue_for_gpu(
        &self,
        plan: &ClipPlan,
        size: (f64, f64),
        placement: &Placement,
        id_linear: [f32; 3],
    ) -> [f32; 3] {
        let plane = Plane::of(self, plan, size, placement);
        self.cue(
            plane.point(size.0 / 2.0, size.1 / 2.0),
            plane.normal,
            id_linear,
        )
    }

    /// Projective camera-plane dot products in f64 for [`motion_for_gpu`].
    fn motion_plane_coeffs(&self, plane: &Plane) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let origin = minus(plane.origin, self.camera.eye);
        let focal = self.camera.focal;
        let ahead = [
            dot(origin, self.camera.forward) as f32,
            dot(plane.across, self.camera.forward) as f32,
            dot(plane.down, self.camera.forward) as f32,
        ];
        let rx = [
            (focal * dot(origin, self.camera.right)) as f32,
            (focal * dot(plane.across, self.camera.right)) as f32,
            (focal * dot(plane.down, self.camera.right)) as f32,
        ];
        let ry = [
            (focal * dot(origin, self.camera.down)) as f32,
            (focal * dot(plane.across, self.camera.down)) as f32,
            (focal * dot(plane.down, self.camera.down)) as f32,
        ];
        (ahead, rx, ry)
    }
}

/// 2D motion-pass affine displacement coefficients for the GPU, matching [`shade_by_motion_flat`].
pub(super) fn motion_flat_for_gpu(
    to_output: &Affine,
    moved: &Affine,
    height: f64,
) -> kerf_gpu::pass::MotionFlat {
    let next = moved.then_apply(to_output);
    kerf_gpu::pass::MotionFlat {
        dx: [
            (next.a - to_output.a) as f32,
            (next.c - to_output.c) as f32,
            (next.e - to_output.e) as f32,
        ],
        dy: [
            (next.b - to_output.b) as f32,
            (next.d - to_output.d) as f32,
            (next.f - to_output.f) as f32,
        ],
        most: (MOST_MOTION * height.max(1.0)) as f32,
    }
}

/// 3D motion-pass projective coefficients for the GPU, matching [`shade_by_motion`].
pub(super) fn motion_for_gpu(
    (now, next): (&Scene, &Scene),
    plan: &ClipPlan,
    size: (f64, f64),
    placement: (&Placement, &Placement),
    height: f64,
) -> kerf_gpu::pass::Motion3d {
    let here = Plane::of(now, plan, size, placement.0);
    let there = Plane::of(next, plan, size, placement.1);
    let (ahead_now, rx_now, ry_now) = now.motion_plane_coeffs(&here);
    let (ahead_next, rx_next, ry_next) = next.motion_plane_coeffs(&there);
    kerf_gpu::pass::Motion3d {
        ahead_now,
        rx_now,
        ry_now,
        ahead_next,
        rx_next,
        ry_next,
        center_delta: [
            (next.camera.center.0 - now.camera.center.0) as f32,
            (next.camera.center.1 - now.camera.center.1) as f32,
        ],
        most: (MOST_MOTION * height.max(1.0)) as f32,
    }
}

/// What a clip does to the rays from a pixel to a light with a size.
enum Takes {
    Nothing,
    /// Each ray by the alpha its share of the light covers.
    Some,
    /// All of them are behind it, and it lets this much of each through.
    All(f32),
}

/// What a picture holds, for the many rays of a light with a size, which read it over an area.
enum Held {
    /// Opaque all over, as a shot is, so that only its rectangle matters.
    Solid,
    /// Its alpha in 255ths, summed from the top left to each pixel, with a row and a column before the
    /// first. What any rectangle of it holds is four of these apart, wrapped as they may be.
    Summed(Vec<u32>),
}

impl Held {
    fn of(picture: &Image) -> Self {
        if picture.px.par_chunks_exact(4).all(|pixel| pixel[3] >= 1.0) {
            return Self::Solid;
        }
        let (w, h) = (picture.w, picture.h);
        let stride = w + 1;
        let mut table = vec![0u32; stride * (h + 1)];
        table[stride..]
            .par_chunks_mut(stride)
            .enumerate()
            .for_each(|(y, row)| {
                let mut line = 0u32;
                for x in 0..w {
                    let alpha = picture.px[(y * w + x) * 4 + 3];
                    line += (alpha * 255.0 + 0.5) as u32;
                    row[x + 1] = line;
                }
            });
        for y in 1..h {
            let (above, row) = table.split_at_mut(stride * (y + 1));
            for (here, above) in row[..stride].iter_mut().zip(&above[stride * y..]) {
                *here = here.wrapping_add(*above);
            }
        }
        Self::Summed(table)
    }

    /// What the rectangle from the place `(left, top)` to `(right, bottom)` of a picture of `size` holds
    /// in 255ths of a pixel, and what it could.
    fn over(
        &self,
        (w, h): (usize, usize),
        (left, top, right, bottom): (f64, f64, f64, f64),
    ) -> (u32, u32) {
        let place = |at: f64, most: usize| (at.max(0.0) as usize).min(most);
        let (x0, x1) = (place(left, w), place(right, w));
        let (y0, y1) = (place(top, h), place(bottom, h));
        let whole = ((x1 - x0) * (y1 - y0)) as u32 * 255;
        let held = match self {
            Self::Solid => whole,
            Self::Summed(table) => {
                let at = |x: usize, y: usize| table[y * (w + 1) + x];
                at(x1, y1)
                    .wrapping_add(at(x0, y0))
                    .wrapping_sub(at(x0, y1))
                    .wrapping_sub(at(x1, y0))
            }
        };
        (held, whole)
    }
}

/// A clip in depth, as what may stand in a light's way.
pub(super) struct Caster {
    clip: Id,
    plane: Plane,
    picture: Arc<Image>,
    crop: Rect,
    opacity: f32,
    /// Only for a light with a size.
    held: Arc<Held>,
    /// What goes from the world to `u` and to `v`: [`Plane::at`], worked out ahead for many rays.
    to_u: Vector,
    to_v: Vector,
    /// Which way its picture goes across and down, a unit long, and how many of its pixels a pixel of
    /// the world is along each.
    across: (Vector, f64),
    down: (Vector, f64),
}

impl Caster {
    /// `picture`, as much of it as `crop` leaves, is where `placement` has it, of a clip at that
    /// time of its own. With a depth, it is what [`Self::through_its_depth`] makes.
    pub fn new(
        scene: &Scene,
        plan: &ClipPlan,
        picture: Arc<Image>,
        (placement, crop): (&Placement, Option<Rect>),
        opacity: f32,
    ) -> Self {
        let (pw, ph) = (picture.w as f64, picture.h as f64);
        Self::on(
            plan.clip.id.clone(),
            Plane::of(scene, plan, (pw, ph), placement),
            crop.unwrap_or_else(|| Rect::new(0.0, 0.0, pw, ph)),
            Arc::new(if scene.is_wide() {
                Held::of(&picture)
            } else {
                Held::Solid
            }),
            (picture, opacity),
        )
    }

    fn on(
        clip: Id,
        plane: Plane,
        crop: Rect,
        held: Arc<Held>,
        (picture, opacity): (Arc<Image>, f32),
    ) -> Self {
        let to_u = times(cross(plane.down, plane.perpendicular), 1.0 / plane.area);
        let to_v = times(cross(plane.perpendicular, plane.across), 1.0 / plane.area);
        let per = |way: Vector| (unit(way), 1.0 / dot(way, way).sqrt().max(1e-12));
        let (across, down) = (per(plane.across), per(plane.down));
        Self {
            clip,
            plane,
            picture,
            crop,
            opacity,
            held,
            to_u,
            to_v,
            across,
            down,
        }
    }

    /// This clip again as what stands in a light's way a little behind it, for a clip with a depth: a
    /// solid's shadow is what the planes through it cast between them. One clip casts for each, so none
    /// of them falls on the solid itself.
    ///
    /// With a `bevel`, the planes within it of a face have the outline taken in as far as the bevel has
    /// at that depth.
    pub fn through_its_depth(
        self,
        depth: f64,
        (bevel, round): (f64, bool),
        wide: bool,
    ) -> Vec<Self> {
        if depth <= 0.0 {
            return vec![self];
        }
        let beveled = (bevel > 0.0).then(|| {
            let per = self.plane.pixel_size();
            let field = super::bevel::kept_distance_field(
                &self.picture,
                self.crop,
                bevel.min(depth / 2.0) / per,
                self.plane.stretch(),
            );
            (field, per)
        });
        // Those with an outline as a bevel leaves it, each made once.
        let mut made: Vec<(f64, Arc<Image>, Arc<Held>)> = Vec::new();
        let mut at = |slice: usize, caster: &Self| match &beveled {
            None => (caster.picture.clone(), caster.held.clone()),
            Some((field, per)) => {
                let along = depth * slice as f64 / (SLICES - 1) as f64;
                let inset = inset_at(bevel.min(depth / 2.0), depth, along, round) / per;
                if inset <= 0.0 {
                    return (caster.picture.clone(), caster.held.clone());
                }
                if let Some((_, picture, held)) = made.iter().find(|(kept, ..)| *kept == inset) {
                    return (picture.clone(), held.clone());
                }
                let picture = Arc::new(super::bevel::eroded(&caster.picture, field, inset));
                let held = Arc::new(if wide {
                    Held::of(&picture)
                } else {
                    Held::Solid
                });
                made.push((inset, picture.clone(), held.clone()));
                (picture, held)
            }
        };
        let mut slices: Vec<Self> = (1..SLICES)
            .map(|slice| {
                let plane = self
                    .plane
                    .pushed(depth * slice as f64 / (SLICES - 1) as f64);
                let (picture, held) = at(slice, &self);
                Self::on(
                    self.clip.clone(),
                    plane,
                    self.crop,
                    held,
                    (picture, self.opacity),
                )
            })
            .collect();
        let (picture, held) = at(0, &self);
        slices.push(Self {
            picture,
            held,
            ..self
        });
        slices
    }

    /// What this clip does to the rays from `from` to a light that the rays `around` go around. Those
    /// between them cross its plane within where they do, as long as all of them do, and not at all if
    /// none of them does.
    fn takes(&self, from: Vector, around: &[(Vector, f64); 4]) -> Takes {
        let start = dot(minus(self.plane.origin, from), self.plane.normal);
        let (mut left, mut top) = (f64::INFINITY, f64::INFINITY);
        let (mut right, mut bottom) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        let mut crossing = 0;
        for (way, reach) in around {
            let along = start / dot(*way, self.plane.normal);
            if along > 0.0 && along.is_finite() && along <= *reach {
                crossing += 1;
                let (u, v) = self.plane.at(add(from, times(*way, along)));
                (left, right) = (left.min(u), right.max(u));
                (top, bottom) = (top.min(v), bottom.max(v));
            }
        }
        if crossing == 0 {
            return Takes::Nothing;
        }
        if crossing < 4 {
            return Takes::Some;
        }
        let crop = self.crop;
        let (x0, x1) = (left.max(crop.x), right.min(crop.right()));
        let (y0, y1) = (top.max(crop.y), bottom.min(crop.bottom()));
        if x0 > x1 || y0 > y1 {
            return Takes::Nothing;
        }
        // Further than a pixel from the plane, or it passes them by; and where a ray reads a pixel more.
        let mut hides = start.abs() > 1.0
            && left >= crop.x + 1.0
            && right <= crop.right() - 1.0
            && top >= crop.y + 1.0
            && bottom <= crop.bottom() - 1.0;
        if matches!(*self.held, Held::Summed(_)) {
            let area = (
                x0.floor() - 1.0,
                y0.floor() - 1.0,
                x1.ceil() + 1.0,
                y1.ceil() + 1.0,
            );
            let (held, whole) = self.holds(area);
            if held == 0 {
                return Takes::Nothing;
            }
            hides = hides && held == whole;
        }
        if hides {
            Takes::All(1.0 - self.opacity)
        } else {
            Takes::Some
        }
    }

    /// What the rectangle from the place `(left, top)` to `(right, bottom)` of its picture holds in
    /// 255ths of a pixel, as a picture opaque all over does too, and what it could.
    fn holds(&self, area: (f64, f64, f64, f64)) -> (u32, u32) {
        self.held.over((self.picture.w, self.picture.h), area)
    }

    /// How much of what leaves `from` along a way, a unit long, for a reach, gets past this clip, where
    /// its share of the light goes `grows` to either side of it for each pixel it has come.
    #[inline]
    fn lets_some_through(&self, from: Vector, (way, reach): (Vector, f64), grows: f64) -> f32 {
        let toward = dot(way, self.plane.normal);
        if toward.abs() < 1e-9 {
            return 1.0;
        }
        let from_origin = minus(from, self.plane.origin);
        let along = -dot(from_origin, self.plane.normal) / toward;
        if along < 1.0 || along > reach - 1.0 {
            return 1.0;
        }
        let hit = add(from_origin, times(way, along));
        let (u, v) = (dot(hit, self.to_u), dot(hit, self.to_v));
        // A disc about the ray, laid on the plane, is longer the way the ray leans. This is how far that
        // goes either way across and down, in the picture's pixels.
        let half = |(axis, per): (Vector, f64)| {
            let lean = dot(way, axis) / toward;
            (grows * along * per * (1.0 + lean * lean).sqrt()).max(0.5)
        };
        let (half_u, half_v) = (half(self.across), half(self.down));
        let crop = self.crop;
        let (left, right) = ((u - half_u).max(crop.x), (u + half_u).min(crop.right()));
        let (top, bottom) = ((v - half_v).max(crop.y), (v + half_v).min(crop.bottom()));
        if left >= right || top >= bottom {
            return 1.0;
        }
        let covered = if matches!(*self.held, Held::Solid) {
            (right - left) * (bottom - top) / (4.0 * half_u * half_v)
        } else {
            // On whole pixels of a picture, those of all of it as well as those left within the crop.
            let width = ((u + half_u).round() - (u - half_u).round()).max(1.0);
            let height = ((v + half_v).round() - (v - half_v).round()).max(1.0);
            let box_of = (left.round(), top.round(), right.round(), bottom.round());
            f64::from(self.holds(box_of).0) / 255.0 / (width * height)
        };
        1.0 - (covered as f32).min(1.0) * self.opacity
    }

    /// How much of what leaves `from` along `way`, a unit long, for `reach`, gets past this clip.
    fn lets_through(&self, from: Vector, way: Vector, reach: f64) -> f32 {
        let toward = dot(way, self.plane.normal);
        if toward.abs() < 1e-9 {
            return 1.0;
        }
        let along = dot(minus(self.plane.origin, from), self.plane.normal) / toward;
        // Not behind where it starts, or past the light, with a pixel's room so that a clip laid on
        // another does not catch it.
        if along < 1.0 || along > reach - 1.0 {
            return 1.0;
        }
        let (u, v) = self.plane.at(add(from, times(way, along)));
        let crop = self.crop;
        if u < crop.x || v < crop.y || u > crop.right() || v > crop.bottom() {
            return 1.0;
        }
        1.0 - self.picture.sample_bilinear(u as f32, v as f32)[3] * self.opacity
    }
}

/// How far along the way `scene` is seen `points` of the world are: the least and the most.
pub(super) fn ahead_of(scene: &Scene, points: impl Iterator<Item = Vector>) -> (f64, f64) {
    points.fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(least, most), point| {
            let ahead = dot(minus(point, scene.camera.eye), scene.camera.forward);
            (least.min(ahead), most.max(ahead))
        },
    )
}

/// `picture` as a clip in depth on an output picture of `(w, h)`, transparent around it. What it is
/// `placed` by takes its pixels to where its 2D geometry puts them, at that time of the clip's
/// own, and says what its crop leaves of it. With a `share`, what the camera sees of the picture
/// is found once for every pass that shares it ([`Seen`]), and `picture` read by it.
pub(super) fn project(
    scene: &Scene,
    plan: &ClipPlan,
    picture: &Image,
    placed: (&Placement, Option<Rect>),
    size: (usize, usize),
    share: Option<Share<'_>>,
) -> Image {
    projected(scene, plan, picture, placed, size, false, share).0
}

/// [`project`], with how far along the camera's way its plane is at each pixel, inside the picture
/// or out of it, in pixels: infinite where the plane is behind the camera or edge on to it.
pub(super) fn project_with_depth(
    scene: &Scene,
    plan: &ClipPlan,
    picture: &Image,
    placed: (&Placement, Option<Rect>),
    size: (usize, usize),
    share: Option<Share<'_>>,
) -> (Image, Vec<f32>) {
    projected(scene, plan, picture, placed, size, true, share)
}

fn projected(
    scene: &Scene,
    plan: &ClipPlan,
    picture: &Image,
    (placement, crop): (&Placement, Option<Rect>),
    (w, h): (usize, usize),
    with_depth: bool,
    share: Option<Share<'_>>,
) -> (Image, Vec<f32>) {
    let (pw, ph) = (picture.w as f64, picture.h as f64);
    let time = placement.time();
    let plane = Plane::of(scene, plan, (pw, ph), placement);
    let (source, by) = match read_smaller(scene, &plane, (pw, ph)) {
        Some(by) => {
            let (sw, sh) = smaller_size((pw, ph), by);
            let small = picture.transformed(sw, sh, &Affine::scale(by, by));
            (std::borrow::Cow::Owned(small), by)
        }
        None => (std::borrow::Cow::Borrowed(picture), 1.0),
    };
    let crop = crop.unwrap_or_else(|| Rect::new(0.0, 0.0, pw, ph));
    let looked = Looked {
        scene,
        plane,
        source: &source,
        by,
        crop,
    };
    let solid = depth_of(plan, time, scene.camera.height);
    let deep = with_depth || scene.aperture > 0.0;
    let (mut out, depth) = match share {
        Some(share) => {
            let key = SeenKey {
                ready: share.ready,
                size: (w, h),
                camera: scene.camera_bits(),
                plane: plane.bits(),
                by: by.to_bits(),
            };
            let seen = share.seen(key, || Seen::of(&looked, plan, time, solid, (w, h)));
            let out = seen.shade(&looked, &plan.clip.id);
            (out, if deep { seen.depth.clone() } else { Vec::new() })
        }
        None => looked.draw(plan, time, solid, (w, h), deep),
    };
    if scene.aperture > 0.0 {
        out = super::focus::blurred(&out, &scene.blur_radii(&depth));
    }
    (out, depth)
}

/// A clip's picture as the camera of `scene` looks at it: on `plane`, read at `by` of its size as
/// `source`, within `crop` of its own pixels.
struct Looked<'a> {
    scene: &'a Scene,
    plane: Plane,
    source: &'a Image,
    by: f64,
    crop: Rect,
}

impl Looked<'_> {
    /// The picture on an output picture of `(w, h)`, and, `deep`, how far along the camera's way it
    /// is at each pixel: of a solid `solid` deep at clip time `time`, or flat.
    fn draw(
        &self,
        plan: &ClipPlan,
        time: Time,
        solid: f64,
        (w, h): (usize, usize),
        deep: bool,
    ) -> (Image, Vec<f32>) {
        let mut out = spare::clear(w, h);
        // Infinitely far all over, written by every core.
        let mut depth = vec![0.0f32; if deep { w * h } else { 0 }];
        depth
            .par_chunks_mut(w.max(1))
            .for_each(|row| row.fill(f32::INFINITY));
        let rows = out.px.par_chunks_mut(w.max(1) * 4).enumerate();
        let id = &plan.clip.id;
        if solid > 0.0 {
            let solid = self.solid(plan, time, solid);
            let draw = |y: usize, row: &mut [f32], depth: Option<&mut [f32]>| {
                let mut laid = Laid {
                    scene: self.scene,
                    id,
                    row,
                    sum: [0.0; 3],
                };
                solid.walk_row(self.scene, y, w, depth, &mut laid);
            };
            if deep {
                rows.zip(depth.par_chunks_mut(w.max(1)))
                    .for_each(|((y, row), depth)| draw(y, row, Some(depth)));
            } else {
                rows.for_each(|(y, row)| draw(y, row, None));
            }
            return (out, depth);
        }
        let draw = |y: usize, row: &mut [f32], depth: Option<&mut [f32]>| {
            self.walk_flat_row(y, w, depth, |x, (u, v), hit| {
                let pixel = self.source.sample_bilinear(u, v);
                lay_flat_shaded(row, x, pixel, |albedo| {
                    self.scene.shade(id, albedo, hit, self.plane.normal, false)
                });
            });
        };
        if deep {
            rows.zip(depth.par_chunks_mut(w.max(1)))
                .for_each(|((y, row), depth)| draw(y, row, Some(depth)));
        } else {
            rows.for_each(|(y, row)| draw(y, row, None));
        }
        (out, depth)
    }

    /// The solid a clip `deep` deep at clip time `time` is, in the outline of the picture.
    fn solid(&self, plan: &ClipPlan, time: Time, deep: f64) -> Solid<'_> {
        let (plane, source, by, crop) = (self.plane, self.source, self.by, self.crop);
        let held = Held::of(source);
        let bevel = bevel_of(plan, time, self.scene.camera.height);
        let bevel = (bevel > 0.0).then(|| {
            let per = plane.pixel_size() / by;
            let read_crop = Rect::new(crop.x * by, crop.y * by, crop.w * by, crop.h * by);
            let stretch = plane.stretch();
            SolidBevel {
                field: super::bevel::kept_distance_field(source, read_crop, bevel / per, stretch),
                width: bevel / per,
                depth: deep / per,
                round: bevel_is_round(plan),
                stretch,
            }
        });
        Solid {
            front: plane,
            back: plane.pushed(deep),
            source,
            by,
            crop,
            held,
            bevel,
        }
    }

    /// Row `y` of an output picture `w` wide, of a flat picture: how far along the camera's way the
    /// plane is at each pixel, into `depth`, and where in `source` to read each pixel the picture
    /// is at, which `each` is told with the pixel and where the ray meets the plane.
    fn walk_flat_row(
        &self,
        y: usize,
        w: usize,
        mut depth: Option<&mut [f32]>,
        mut each: impl FnMut(usize, (f32, f32), Vector),
    ) {
        let (plane, crop, by) = (&self.plane, self.crop, self.by);
        for x in 0..w {
            let Some((hit, ahead)) = self.scene.meets(plane, (x as f64 + 0.5, y as f64 + 0.5))
            else {
                continue;
            };
            if let Some(depth) = depth.as_deref_mut() {
                depth[x] = ahead as f32;
            }
            let (u, v) = plane.at(hit);
            // Just past the crop it is clear, as is all beyond.
            let inside_crop = u >= crop.x && v >= crop.y && u <= crop.right() && v <= crop.bottom();
            if inside_crop {
                each(x, ((u * by) as f32, (v * by) as f32), hit);
            }
        }
    }
}

/// Analytical Karis/Lazarov split-sum directional albedo `(scale, bias)` for GGX microfacets.
#[inline]
fn env_brdf_approx(roughness: f32, n_dot_v: f32) -> [f32; 2] {
    let r0 = -roughness + 1.0;
    let r1 = -0.0275 * roughness + 0.0425;
    let r2 = -0.572 * roughness + 1.04;
    let r3 = 0.022 * roughness - 0.04;
    let a004 = (r0 * r0).min((-9.28 * n_dot_v).exp2()) * r0 + r1;
    [
        (-1.04 * a004 + r2).clamp(0.0, 1.0),
        (1.04 * a004 + r3).clamp(0.0, 1.0),
    ]
}

/// C¹-continuous cel-shading quantizer mapping `x ∈ [0, 1]` onto `bands` flat plateaus
/// (`0, 1/(bands-1), …, 1`) with narrow anti-aliased smoothstep transitions (`±0.08` around each
/// half-band boundary). Matches `kerf-gpu/src/depth.wgsl::cel_quantize`.
#[inline]
fn cel_quantize(x: f32, bands: f32) -> f32 {
    let steps = (bands - 1.0).max(1.0);
    let s = x.clamp(0.0, 1.0) * steps;
    let band = s.floor();
    let frac = s - band;
    let u = ((frac - 0.42) / 0.16).clamp(0.0, 1.0);
    let smooth = u * u * (3.0 - 2.0 * u);
    ((band + smooth) / steps).clamp(0.0, 1.0)
}

/// Evaluate one direct point/directional light's Cook–Torrance GGX + Turquin multi-scattering
/// contribution and add it to `sum` (exact CPU mirror of `kerf-gpu/src/depth.wgsl::shade`).
#[inline]
fn add_direct_pbr(
    sum: &mut [f32; 3],
    (v, n, way, n_dot_v): (Vector, Vector, Vector, f32),
    (alpha, alpha_eff, f0, diffuse_albedo, f_ms): (f32, f32, [f32; 3], [f32; 3], [f32; 3]),
    (color, through, cel_bands): ([f32; 3], f32, f32),
) {
    let n_dot_l = (dot(n, way) as f32).max(1e-4);
    let h = unit(add(v, way));
    let n_dot_h = (dot(n, h) as f32).max(0.0);
    let v_dot_h = (dot(v, h) as f32).max(0.0);
    let a2 = alpha_eff * alpha_eff;
    let ratio = alpha / alpha_eff;
    let norm_area = ratio * ratio;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let d_pi = a2 / (denom * denom).max(1e-7);
    let ggx_v = n_dot_l * (n_dot_v * n_dot_v * (1.0 - a2) + a2).sqrt();
    let ggx_l = n_dot_v * (n_dot_l * n_dot_l * (1.0 - a2) + a2).sqrt();
    let vis = 0.5 / (ggx_v + ggx_l).max(1e-5);
    let om = 1.0 - v_dot_h;
    let om2 = om * om;
    let f_pow = om2 * om2 * om;
    let raw_scale = n_dot_l * through;
    let scale = if cel_bands >= 1.5 {
        cel_quantize(raw_scale, cel_bands)
    } else {
        raw_scale
    };
    let spec_factor = d_pi * vis * norm_area;
    for c in 0..3 {
        let fresnel = f0[c] + (1.0 - f0[c]) * f_pow;
        let spec = spec_factor * fresnel * f_ms[c];
        let diff = diffuse_albedo[c] * (1.0 - fresnel).max(0.0);
        sum[c] += (diff + spec) * color[c] * scale;
    }
}

/// Lay `pixel` (premultiplied linear RGBA) at `x` of `row`, shaded with `shade(straight_albedo)`:
/// nothing where it is clear.
#[inline]
fn lay_flat_shaded(
    row: &mut [f32],
    x: usize,
    pixel: [f32; 4],
    shade: impl FnOnce([f32; 3]) -> [f32; 3],
) {
    if pixel[3] <= 0.0 {
        return;
    }
    let a = pixel[3];
    let straight = [pixel[0] / a, pixel[1] / a, pixel[2] / a];
    let shaded = shade(straight);
    row[x * 4] = shaded[0] * a;
    row[x * 4 + 1] = shaded[1] * a;
    row[x * 4 + 2] = shaded[2] * a;
    row[x * 4 + 3] = a;
}

/// What a ray through a solid takes of its picture at a step: where in the picture it reads, as
/// much of a pixel as it takes there, and where that is and which way the solid faces there, for
/// the lights.
#[derive(Clone, Copy)]
struct Step {
    at: (f32, f32),
    more: f32,
    hit: Vector,
    facing: Vector,
}

/// What is told of a row of a solid as its rays go through it and read its picture
/// ([`Solid::walk_row`]).
trait Reading {
    /// Pixel `x` takes `pixel`, read from the picture, at `step`.
    fn step(&mut self, x: usize, step: &Step, pixel: &[f32; 4]);
    /// Pixel `x` is done, and covered as much as `covered`, after a step or more.
    fn done(&mut self, x: usize, covered: f32);
}

/// A row of an output picture a solid is laid in as its rays go through it.
struct Laid<'a> {
    scene: &'a Scene,
    id: &'a Id,
    row: &'a mut [f32],
    sum: [f32; 3],
}

impl Reading for Laid<'_> {
    #[inline]
    fn step(&mut self, _: usize, step: &Step, pixel: &[f32; 4]) {
        let straight = [
            pixel[0] / pixel[3],
            pixel[1] / pixel[3],
            pixel[2] / pixel[3],
        ];
        let shaded = self
            .scene
            .shade(self.id, straight, step.hit, step.facing, true);
        for (sum, val) in self.sum.iter_mut().zip(shaded) {
            *sum += val * step.more;
        }
    }

    #[inline]
    fn done(&mut self, x: usize, covered: f32) {
        self.row[x * 4..x * 4 + 3].copy_from_slice(&self.sum);
        self.row[x * 4 + 3] = covered;
        self.sum = [0.0; 3];
    }
}

/// The box around what the camera of `scene` can see of the rectangle `within` of `plane`, in the
/// plane's own terms, out to `margin` output pixels past the frame: of a solid `deep`, of all of it
/// between its front and its back. None where it sees none of it.
///
/// What it sees is where the rectangle is on the near side of each side of what the camera sees,
/// and far enough ahead: five half-planes of the plane, which cut the rectangle down to what is in
/// all of them. A point of a solid is in one where any point of the solid in line with it, at its
/// front or its back or between, is, which is as much as a solid's sides can show.
pub(super) fn seen_of(
    scene: &Scene,
    plane: &Plane,
    deep: f64,
    within: Rect,
    margin: f64,
) -> Option<Rect> {
    let (cx, cy) = scene.camera.center;
    let (left, top, right, bottom) = (-margin, -margin, 2.0 * cx + margin, 2.0 * cy + margin);
    let focal = scene.camera.focal;
    // Each as the way that goes in from it, and how far in a point must at least be.
    let sides = [
        (
            minus(
                times(scene.camera.right, focal),
                times(scene.camera.forward, left - cx),
            ),
            0.0,
        ),
        (
            minus(
                times(scene.camera.forward, right - cx),
                times(scene.camera.right, focal),
            ),
            0.0,
        ),
        (
            minus(
                times(scene.camera.down, focal),
                times(scene.camera.forward, top - cy),
            ),
            0.0,
        ),
        (
            minus(
                times(scene.camera.forward, bottom - cy),
                times(scene.camera.down, focal),
            ),
            0.0,
        ),
        (scene.camera.forward, NEAR * scene.camera.height),
    ];
    let from_eye = minus(plane.origin, scene.camera.eye);
    let mut corners = vec![
        (within.x, within.y),
        (within.right(), within.y),
        (within.right(), within.bottom()),
        (within.x, within.bottom()),
    ];
    for (way, least) in sides {
        let (across, down) = (dot(way, plane.across), dot(way, plane.down));
        let back = (deep * dot(way, plane.normal)).max(0.0);
        let held = dot(way, from_eye) - least + back;
        let inside = |(u, v): (f64, f64)| across * u + down * v + held;
        let mut kept = Vec::with_capacity(corners.len() + 1);
        for (index, &from) in corners.iter().enumerate() {
            let to = corners[(index + 1) % corners.len()];
            let (a, b) = (inside(from), inside(to));
            if a >= 0.0 {
                kept.push(from);
            }
            if (a >= 0.0) != (b >= 0.0) {
                let along = a / (a - b);
                kept.push((
                    from.0 + (to.0 - from.0) * along,
                    from.1 + (to.1 - from.1) * along,
                ));
            }
        }
        corners = kept;
        if corners.is_empty() {
            return None;
        }
    }
    let (mut least, mut most) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for (u, v) in corners {
        least = [least[0].min(u), least[1].min(v)];
        most = [most[0].max(u), most[1].max(v)];
    }
    Some(Rect::new(
        least[0],
        least[1],
        most[0] - least[0],
        most[1] - least[1],
    ))
}

/// How much of its size to read a picture at when it lands far smaller than it was drawn, or it would
/// sparkle; `None` for all of it.
pub(super) fn read_smaller(scene: &Scene, plane: &Plane, _size: (f64, f64)) -> Option<f64> {
    let to_eye = dot(minus(plane.middle, scene.camera.eye), scene.camera.forward).max(1.0);
    let shrink = (to_eye / scene.camera.focal)
        / (dot(plane.across, plane.across) * dot(plane.down, plane.down))
            .powf(0.25)
            .max(1e-6);
    (shrink >= 2.0).then(|| 1.0 / shrink.min(16.0))
}

/// The size of a picture read at `by` of its size.
pub(super) fn smaller_size((pw, ph): (f64, f64), by: f64) -> (usize, usize) {
    (
        ((pw * by).ceil() as usize).max(1),
        ((ph * by).ceil() as usize).max(1),
    )
}

/// How deep a clip is at clip time `time`, in pixels of a frame `height` high.
pub(super) fn depth_of(plan: &ClipPlan, time: Time, height: f64) -> f64 {
    number(&param(&plan.clip, "depth").value_at(time)).max(0.0) * height
}

/// How far in a clip's edges are cut at each face at clip time `time`, in pixels of a frame `height`
/// high: at most half of its depth, which is where the two bevels meet.
pub(super) fn bevel_of(plan: &ClipPlan, time: Time, height: f64) -> f64 {
    let bevel = number(&param(&plan.clip, "bevel").value_at(time)).max(0.0) * height;
    bevel.min(depth_of(plan, time, height) / 2.0)
}

/// Whether a clip's bevel is a curve rather than a flat cut.
pub(super) fn bevel_is_round(plan: &ClipPlan) -> bool {
    matches!(
        param(&plan.clip, "bevel_profile"),
        Param::Static(Value::Enum(word)) if word == "round"
    )
}

/// How far a bevel `width` wide takes a solid's outline in, `along` its `depth` from its front. A flat
/// one goes in as fast as it goes back, so its surface is at 45 degrees to the face. A round one is a
/// quarter of a circle `width` across, meeting the face and the side each without a corner.
fn inset_at(width: f64, depth: f64, along: f64, round: bool) -> f64 {
    if !round {
        return (width - along).max(width - (depth - along)).max(0.0);
    }
    let from_face = along.min(depth - along);
    if from_face >= width {
        return 0.0;
    }
    let toward_face = (width - from_face) / width;
    width * (1.0 - (1.0 - toward_face * toward_face).max(0.0).sqrt())
}

/// As many steps as a bevel on a solid `depth` deep asks of a ray: half a pixel of depth at a time.
pub(super) fn bevel_steps(depth: f64) -> f64 {
    (depth * 2.0).ceil()
}

/// What a solid's bevel reads, in the pixels its picture is read at.
struct SolidBevel {
    field: Arc<Vec<f32>>,
    width: f64,
    depth: f64,
    round: bool,
    /// [`Plane::stretch`] of its front.
    stretch: f64,
}

/// A clip with a depth: a solid between two planes, in the outline of its picture's alpha.
struct Solid<'a> {
    front: Plane,
    back: Plane,
    /// Its picture, read at `by` of its size, within `crop` of its pixels.
    source: &'a Image,
    by: f64,
    crop: Rect,
    /// For passing over the empty parts of its picture without reading them.
    held: Held,
    bevel: Option<SolidBevel>,
}

impl Solid<'_> {
    /// Which way a solid's side faces where a ray meets it at `(u, v)` of the picture: down the slope of
    /// its alpha, out of what it holds.
    fn side_facing(&self, (u, v): (f64, f64)) -> Option<Vector> {
        let (x, y) = ((u * self.by) as f32, (v * self.by) as f32);
        let alpha = |x: f32, y: f32| self.source.sample_bilinear(x, y)[3];
        let across = alpha(x + SIDE_REACH, y) - alpha(x - SIDE_REACH, y);
        let down = alpha(x, y + SIDE_REACH) - alpha(x, y - SIDE_REACH);
        if across == 0.0 && down == 0.0 {
            return None;
        }
        Some(unit(add(
            times(unit(self.front.across), -f64::from(across)),
            times(unit(self.front.down), -f64::from(down)),
        )))
    }

    /// Which way a bevel faces at `(u, v)` of the picture: out of the outline and toward the face it is
    /// cut from.
    fn bevel_facing(&self, bevel: &SolidBevel, (u, v): (f64, f64), near_front: bool) -> Vector {
        let (x, y) = (u * self.by, v * self.by);
        let size = (self.source.w, self.source.h);
        let at = |x: f64, y: f64| super::bevel::distance_at(&bevel.field, size, x, y);
        let across = at(x + f64::from(SIDE_REACH), y) - at(x - f64::from(SIDE_REACH), y);
        let down = at(x, y + f64::from(SIDE_REACH)) - at(x, y - f64::from(SIDE_REACH));
        // Its field changes as the world does, so across a picture's pixel by that pixel's size.
        let out = unit(add(
            times(unit(self.front.across), -across / bevel.stretch),
            times(unit(self.front.down), -down * bevel.stretch),
        ));
        let face = if near_front {
            times(self.front.normal, -1.0)
        } else {
            self.front.normal
        };
        if !bevel.round {
            return unit(add(out, face));
        }
        // On a quarter of a circle the way it faces turns from the side at the outline to the face at
        // the bevel's width, as how far in it is says.
        let toward_side = 1.0 - (at(x, y) / bevel.width).clamp(0.0, 1.0);
        let toward_face = (1.0 - toward_side * toward_side).max(0.0).sqrt();
        unit(add(times(out, toward_side), times(face, toward_face)))
    }

    /// Row `y` of an output picture `w` wide. Each pixel's ray goes through the solid half a picture's
    /// pixel at a time, taking the color of whatever more of the picture's alpha it reaches, so that the
    /// edges where it comes to the front, to a side, and to nothing behind are all as soft as a pixel:
    /// `reading` is told what each pixel takes, and how far along the camera's way it is goes into
    /// `depth`.
    fn walk_row(
        &self,
        scene: &Scene,
        y: usize,
        w: usize,
        mut depth: Option<&mut [f32]>,
        reading: &mut impl Reading,
    ) {
        let size = (self.source.w, self.source.h);
        for x in 0..w {
            let place = (x as f64 + 0.5, y as f64 + 0.5);
            let (front, back) = (
                scene.meets(&self.front, place),
                scene.meets(&self.back, place),
            );
            // Behind the camera or edge on, what is left of it is the plane that can be seen.
            let (near, far, near_plane, far_plane) = match (front, back) {
                (Some(front), Some(back)) if front.1 <= back.1 => {
                    (front, back, &self.front, &self.back)
                }
                (Some(front), Some(back)) => (back, front, &self.back, &self.front),
                (Some(only), None) => (only, only, &self.front, &self.front),
                (None, Some(only)) => (only, only, &self.back, &self.back),
                (None, None) => continue,
            };
            if let Some(depth) = depth.as_deref_mut() {
                depth[x] = near.1 as f32;
            }
            let (from, to) = (near_plane.at(near.0), far_plane.at(far.0));
            let crop = self.crop;
            let (left, right) = (
                from.0.min(to.0).max(crop.x),
                from.0.max(to.0).min(crop.right()),
            );
            let (top, bottom) = (
                from.1.min(to.1).max(crop.y),
                from.1.max(to.1).min(crop.bottom()),
            );
            if left - 1.0 > right || top - 1.0 > bottom {
                continue;
            }
            let area = (
                ((left - 1.0) * self.by).floor(),
                ((top - 1.0) * self.by).floor(),
                ((right + 1.0) * self.by).ceil() + 1.0,
                ((bottom + 1.0) * self.by).ceil() + 1.0,
            );
            if self.held.over(size, area).0 == 0 {
                continue;
            }
            let across = (to.0 - from.0).abs().max((to.1 - from.1).abs()) * self.by;
            // A bevel changes as the ray goes in, however little it goes across.
            let least = self
                .bevel
                .as_ref()
                .map_or(0.0, |bevel| bevel_steps(bevel.depth));
            let steps = ((across * 2.0).ceil().max(least) as usize).clamp(1, MOST_STEPS);
            // Out of the side it comes in by.
            let near_is_front = near_plane.origin == self.front.origin;
            let flat = if near_is_front {
                times(self.front.normal, -1.0)
            } else {
                self.front.normal
            };
            let (mut covered, mut first) = (0.0f32, None);
            for step in 0..=steps {
                let along = step as f64 / steps as f64;
                let (u, v) = (
                    from.0 + (to.0 - from.0) * along,
                    from.1 + (to.1 - from.1) * along,
                );
                if u < crop.x || v < crop.y || u > crop.right() || v > crop.bottom() {
                    continue;
                }
                let at = ((u * self.by) as f32, (v * self.by) as f32);
                let pixel = self.source.sample_bilinear(at.0, at.1);
                // What a bevel leaves of it this far in, and whether the ray is on the bevel.
                let (mut reached, mut on_bevel) = (pixel[3], None);
                if let Some(bevel) = &self.bevel {
                    let in_depth = if near_is_front { along } else { 1.0 - along } * bevel.depth;
                    let inset = inset_at(bevel.width, bevel.depth, in_depth, bevel.round);
                    let size = (self.source.w, self.source.h);
                    let inside =
                        super::bevel::distance_at(&bevel.field, size, u * self.by, v * self.by);
                    reached = reached.min(super::bevel::left_of(inside, inset) as f32);
                    if inset > 0.0 && inside - inset < 1.5 {
                        on_bevel = Some(in_depth < bevel.depth / 2.0);
                    }
                }
                if reached <= covered {
                    continue;
                }
                let more = reached - covered;
                let hit = add(near.0, times(minus(far.0, near.0), along));
                let facing = match (&self.bevel, on_bevel) {
                    (Some(bevel), Some(from_front)) => self.bevel_facing(bevel, (u, v), from_front),
                    _ if step == 0 => flat,
                    _ => self.side_facing((u, v)).unwrap_or(flat),
                };
                let taken = Step {
                    at,
                    more,
                    hit,
                    facing,
                };
                reading.step(x, &taken, &pixel);
                covered = reached;
                if first.is_none() && covered >= 0.5 {
                    first = Some(near.1 + (far.1 - near.1) * along);
                }
                if covered >= 0.995 {
                    break;
                }
            }
            if covered <= 0.0 {
                continue;
            }
            reading.done(x, covered);
            if let (Some(depth), Some(first)) = (depth.as_deref_mut(), first) {
                depth[x] = first as f32;
            }
        }
    }
}

/// The pixels of a picture all that is in it lies within: outside them it is clear, and is not
/// read to learn so.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Within {
    pub columns: std::ops::Range<usize>,
    pub rows: std::ops::Range<usize>,
}

impl Within {
    /// Anywhere in a picture of `size`.
    pub(super) fn all((w, h): (usize, usize)) -> Self {
        Self {
            columns: 0..w,
            rows: 0..h,
        }
    }

    fn holds(&self, x: usize, y: usize) -> bool {
        self.columns.contains(&x) && self.rows.contains(&y)
    }
}

/// A clip of a run that crosses, ready to go down.
pub(super) struct Layer {
    pub picture: Image,
    /// Where in `picture` anything is.
    pub within: Within,
    pub depth: Vec<f32>,
    pub opacity: f32,
    pub blend: Blend,
    /// It draws nothing, and what is behind it at a pixel is made clear by as much of the pixel
    /// as it covers: a clip a model films, in a sequence drawn as a clip of another.
    pub clears: bool,
    /// It draws nothing here, having gone down already under a flat layer, and what is behind
    /// it at a pixel among those laid with it is drawn by as much less of the pixel as it
    /// covers: a clip in depth from under a flat layer, before clips in depth over that layer.
    pub hides: bool,
}

/// `layer`'s picture over `canvas`, a picture of its size, with its opacity and `blend`, mixed
/// as `kerf_draw::blend::composite` mixes one, and read only where anything is in it: the rest
/// of it is clear, which leaves `canvas` as it is.
pub(super) fn composite_within(canvas: &mut Image, layer: &Layer, blend: Blend) {
    let (w, opacity) = (canvas.w.max(1), layer.opacity);
    let (columns, rows) = (&layer.within.columns, &layer.within.rows);
    canvas
        .px
        .par_chunks_mut(w * 4)
        .zip(layer.picture.px.par_chunks(w * 4))
        .enumerate()
        .skip(rows.start)
        .take(rows.len())
        .for_each(|(y, (canvas, picture))| {
            for x in columns.clone() {
                let at = x * 4;
                let source = [
                    picture[at] * opacity,
                    picture[at + 1] * opacity,
                    picture[at + 2] * opacity,
                    picture[at + 3] * opacity,
                ];
                kerf_draw::blend::mix(&mut canvas[at..at + 4], source, x, y, blend);
            }
        });
}

/// How much of a pixel the nearer of two planes covers in front of the farther: all of it, but for a
/// pixel the line where they meet goes through, where they share it. That is what keeps the line from
/// being jagged.
fn cover(far: &Layer, near: &Layer, (x, y): (usize, usize), (w, h): (usize, usize)) -> f32 {
    let gap = |x: usize, y: usize| far.depth[y * w + x] - near.depth[y * w + x];
    let here = gap(x, y);
    let change = |there: f32| {
        let change = (there - here).abs();
        if change.is_finite() {
            change
        } else {
            0.0
        }
    };
    let across = if x + 1 < w {
        gap(x + 1, y)
    } else if x > 0 {
        gap(x - 1, y)
    } else {
        here
    };
    let down = if y + 1 < h {
        gap(x, y + 1)
    } else if y > 0 {
        gap(x, y - 1)
    } else {
        here
    };
    let change = change(across) + change(down);
    if change < 1e-3 {
        return 1.0;
    }
    (0.5 + here.max(0.0) / change).min(1.0)
}

/// `layers`, far to near as a whole, over `canvas`: at each pixel in the order of their depth there,
/// the nearest last, each with its opacity and blend. `hard`, a pixel the line where two meet goes
/// through is the one of them that covers the more of it, not shared, as an ids pass drawn hard has
/// it.
///
/// One that hides ([`Layer::hides`]) is not drawn. Each of the others is drawn by as much less
/// as those that hide cover of the pixel in front of it: all that one nearer covers, but for a
/// pixel the line where the two meet goes through, which they share, on either side of the line.
/// `hard`, one with any that hides nearer is not drawn at all.
///
/// That is all of it where what hides is opaque. Where it covers part of a pixel, or is partly
/// clear, what is behind it shows through it, and is to be seen over what was under them both,
/// not over what hides it, which `canvas` already has in it. `without` is that: what `canvas`
/// would be with none of those that hide ever laid (the film "holdout matte"), and with it a
/// pixel becomes
///
/// ```text
/// canvas + (layer ⊕ without − without) · behind,   then   layer · ahead ⊕ canvas
/// ```
///
/// where `⊕` is the layer's own blend and opacity, `ahead` is how much of the pixel the layer
/// is before all that hide there, and `ahead + behind` is how much is seen of it past them, as
/// above ([`seen_past`]). Each layer laid so goes over `without` too, for the next one behind
/// what hides. This is how the pixel is defined, whatever the flat layers between do: it is the
/// mix of the picture with what hides and the picture without it, by how much it covers, where
/// those layers each take a pixel to a pixel linearly in its premultiplied color, and it is not
/// said to be that mix for one that does not, or that moves pixels about.
///
/// One `without` has none of those that hide, so it is right only where those of them at a
/// pixel are all before the layer or none is. Where they are mixed (two that hide and the layer
/// between them, or two that each share the pixel with it) the layer is drawn as it is with no
/// `without`, by as much less as they cover.
pub(super) fn composite_by_depth(
    canvas: &mut Image,
    layers: &[Layer],
    hard: bool,
    without: Option<&Image>,
) {
    let (w, h) = (canvas.w, canvas.h);
    let hiding = layers.iter().any(|layer| layer.hides);
    let without = without.filter(|_| hiding && !hard);
    canvas
        .px
        .par_chunks_mut(w.max(1) * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let mut here: Vec<usize> = Vec::with_capacity(layers.len());
            for x in 0..w {
                let at = y * w + x;
                here.clear();
                for (index, layer) in layers.iter().enumerate() {
                    if !layer.within.holds(x, y) || layer.picture.px[at * 4 + 3] <= 0.0 {
                        continue;
                    }
                    // Past all that is farther, and at the same depth past those too, so that clips
                    // that do not differ stack as their tracks do.
                    let depth = layer.depth[at];
                    let place = here
                        .iter()
                        .position(|other| layers[*other].depth[at] < depth - SAME_DEPTH)
                        .unwrap_or(here.len());
                    here.insert(place, index);
                }
                // What is under those that hide, and the layers laid so far over it.
                let mut under: Option<[f32; 4]> = without.map(|without| {
                    let px = &without.px[at * 4..at * 4 + 4];
                    [px[0], px[1], px[2], px[3]]
                });
                // The one drawn before, which is the one the next shares a pixel with.
                let mut before: Option<usize> = None;
                for (place, index) in here.iter().enumerate() {
                    let layer = &layers[*index];
                    if layer.hides {
                        continue;
                    }
                    let shared = match before {
                        None => 1.0,
                        Some(before) => cover(&layers[before], layer, (x, y), (w, h)),
                    };
                    before = Some(*index);
                    let SeenPast { seen, ahead } = match hiding {
                        true => seen_past(layers, &here, place, (x, y), (w, h), hard),
                        false => SeenPast::ALL,
                    };
                    let picture = &layer.picture.px[at * 4..at * 4 + 4];
                    // The layer over `pixel`, by `by` of what it is.
                    let lay = |pixel: &mut [f32], by: f32| {
                        if layer.clears {
                            let left = 1.0 - (picture[3] * by).clamp(0.0, 1.0);
                            for channel in pixel {
                                *channel *= left;
                            }
                            return;
                        }
                        let source = [
                            picture[0] * by,
                            picture[1] * by,
                            picture[2] * by,
                            picture[3] * by,
                        ];
                        kerf_draw::blend::mix(pixel, source, x, y, layer.blend);
                    };
                    // As much of it as goes over the canvas as it is.
                    let mut over_canvas = seen;
                    if let Some(under) = &mut under {
                        let mut with = *under;
                        lay(&mut with, layer.opacity * shared);
                        let behind = seen - ahead;
                        if behind > 0.0 {
                            for (channel, (with, under)) in row[x * 4..x * 4 + 4]
                                .iter_mut()
                                .zip(with.iter().zip(under.iter()))
                            {
                                *channel += (with - under) * behind;
                            }
                            over_canvas = ahead;
                        }
                        *under = with;
                    }
                    let shared = match hard {
                        true if shared < 0.5 || seen <= 0.0 => continue,
                        true => 1.0,
                        false => shared * over_canvas,
                    };
                    lay(&mut row[x * 4..x * 4 + 4], layer.opacity * shared);
                }
            }
        });
}

/// Whether among `layers` one that hides ([`Layer::hides`]) covers part of a pixel and no more,
/// by its picture or its opacity, where a layer that does not hide is, to be seen through it:
/// there, and only there, [`composite_by_depth`] has need of the canvas without those that hide.
pub(super) fn seen_through(layers: &[Layer], (w, h): (usize, usize)) -> bool {
    /// Nearer to none or to all of a pixel than this is none or all of it.
    const WHOLE: f32 = 1e-4;
    let (hiding, drawn): (Vec<&Layer>, Vec<&Layer>) = layers
        .iter()
        .filter(|layer| layer.opacity > 0.0)
        .partition(|layer| layer.hides);
    if hiding.is_empty() || drawn.is_empty() {
        return false;
    }
    (0..h).into_par_iter().any(|y| {
        (0..w).any(|x| {
            let at = (y * w + x) * 4 + 3;
            let there = |layer: &&Layer| layer.within.holds(x, y) && layer.picture.px[at] > 0.0;
            hiding.iter().filter(|layer| there(layer)).any(|layer| {
                let covers = (layer.picture.px[at] * layer.opacity).clamp(0.0, 1.0);
                covers > WHOLE && covers < 1.0 - WHOLE
            }) && drawn.iter().any(there)
        })
    })
}

/// How much of a pixel is seen of a layer past those that hide.
struct SeenPast {
    /// All that is seen of it: what each of them leaves.
    seen: f32,
    /// As much of that as is before every one of them, and goes over them. The rest is behind
    /// one and seen through it. All of it, where one canvas without them cannot say what is
    /// behind it ([`composite_by_depth`]).
    ahead: f32,
}

impl SeenPast {
    const ALL: Self = Self {
        seen: 1.0,
        ahead: 1.0,
    };
}

/// How much of a pixel is seen of the one at `place` among `here`, the layers there far to near,
/// past those of them that hide ([`Layer::hides`]): each takes as much of it as it covers of the
/// pixel in front of it. `hard`, none of it is seen past one that is nearer, and all of it past
/// one that is farther.
fn seen_past(
    layers: &[Layer],
    here: &[usize],
    place: usize,
    (x, y): (usize, usize),
    size: (usize, usize),
    hard: bool,
) -> SeenPast {
    let layer = &layers[here[place]];
    let at = (y * size.0 + x) * 4 + 3;
    let mut seen = 1.0;
    // Of those that hide and cover any of the pixel: how many, how much of the pixel is before
    // them all, and whether each is before all of the layer.
    let (mut hiders, mut clear, mut all_before) = (0, 1.0, true);
    for (other, index) in here.iter().enumerate() {
        let hider = &layers[*index];
        if !hider.hides {
            continue;
        }
        let nearer = other > place;
        if hard {
            if nearer {
                return SeenPast {
                    seen: 0.0,
                    ahead: 0.0,
                };
            }
            continue;
        }
        let before = match nearer {
            true => cover(layer, hider, (x, y), size),
            false => 1.0 - cover(hider, layer, (x, y), size),
        };
        let covers = (hider.picture.px[at] * hider.opacity).clamp(0.0, 1.0);
        seen *= 1.0 - covers * before;
        if covers > 0.0 {
            hiders += 1;
            clear *= 1.0 - before;
            all_before &= before >= 1.0;
        }
    }
    // One canvas without those that hide says what is behind them where there is one of them,
    // or where the layer is behind them all.
    let told = hiders == 1 || all_before;
    SeenPast {
        seen,
        ahead: if told { clear } else { seen },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane with its top left at `origin`, 100 pixels across along `across` and 100 down along `down`.
    fn plane(origin: Vector, across: Vector, down: Vector) -> Plane {
        let perpendicular = cross(across, down);
        Plane {
            origin,
            across,
            down,
            perpendicular,
            area: dot(perpendicular, perpendicular),
            normal: unit(perpendicular),
            middle: origin,
        }
    }

    const WHOLE: Rect = Rect {
        x: 0.0,
        y: 0.0,
        w: 100.0,
        h: 100.0,
    };

    #[test]
    fn what_a_clip_is_said_to_take_of_a_light_is_what_its_rays_find() {
        // A square 100 across, 50 back from the wall: opaque, or with its left half opaque and its
        // right half clear, to go by what each ray does to it.
        let mut opaque = Image::new(100, 100);
        opaque.px.iter_mut().for_each(|channel| *channel = 1.0);
        let mut half = opaque.clone();
        half.px
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
            .filter(|(at, _)| at % 100 >= 50)
            .for_each(|(_, pixel)| pixel.fill(0.0));
        let on = |picture: Image| {
            Caster::on(
                Id::new("c").unwrap(),
                plane([0.0, 0.0, -50.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
                WHOLE,
                Arc::new(Held::of(&picture)),
                (Arc::new(picture), 1.0),
            )
        };
        let casters = [on(opaque), on(half)];
        assert!(matches!(*casters[0].held, Held::Solid));
        assert!(matches!(*casters[1].held, Held::Summed(_)));
        // A rectangle holds what it holds: half of its columns are opaque.
        assert_eq!(
            casters[1].holds((40.0, 0.0, 60.0, 10.0)),
            (10 * 10 * 255, 20 * 10 * 255)
        );
        assert_eq!(
            casters[0].holds((40.0, 0.0, 60.0, 10.0)),
            (20 * 10 * 255, 20 * 10 * 255)
        );
        assert_eq!(casters[1].holds((60.0, 0.0, 200.0, 10.0)).0, 0);
        let lights: [(Vector, f64); 5] = [
            // Over it, off to its side, past it, behind the wall, and level with it.
            ([50.0, 50.0, -200.0], 40.0),
            ([300.0, 50.0, -200.0], 60.0),
            ([50.0, 50.0, -20.0], 15.0),
            ([50.0, 50.0, 100.0], 40.0),
            ([50.0, 50.0, -50.0], 30.0),
        ];
        let (mut passed, mut met, mut whole) = (0, 0, 0);
        for (place, radius) in lights {
            for x in (-200..300).step_by(20) {
                for y in (-200..300).step_by(20) {
                    for z in [0.0, -10.0, -49.0, -51.0] {
                        let from = [f64::from(x), f64::from(y), z];
                        let to = minus(place, from);
                        let to_length = dot(to, to).sqrt();
                        let (side, other) = square_to(unit(to));
                        let ray = |(a, b): (f64, f64)| {
                            let off = add(times(side, a * radius), times(other, b * radius));
                            let to = add(to, off);
                            let reach = dot(to, to).sqrt();
                            (times(to, 1.0 / reach), reach)
                        };
                        let out = 1.0 + share() / 2.0;
                        let around = [(-out, -out), (out, -out), (out, out), (-out, out)].map(ray);
                        for caster in &casters {
                            let all = spiral().map(|place| {
                                let grows = radius / to_length * share() / 2.0;
                                caster.lets_some_through(from, ray(place), grows)
                            });
                            match caster.takes(from, &around) {
                                Takes::Nothing => {
                                    assert_eq!(all, [1.0; RAYS], "{from:?} to {place:?}");
                                    passed += 1;
                                }
                                Takes::All(lets) => {
                                    assert_eq!(all, [lets; RAYS], "{from:?} to {place:?}");
                                    whole += 1;
                                }
                                Takes::Some => met += 1,
                            }
                        }
                    }
                }
            }
        }
        // It has to be good for something, and the test has to have seen them all.
        assert!(
            passed > 1000 && met > 100 && whole > 10,
            "{passed} {met} {whole}"
        );
    }

    #[test]
    fn rectangles_cross_only_where_they_truly_do() {
        let flat = plane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        // Edge on through its middle, either way round.
        let through = plane([50.0, 0.0, -50.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        assert!(flat.crosses(WHOLE, &through, WHOLE));
        assert!(through.crosses(WHOLE, &flat, WHOLE));
        // Parallel, and on one plane, they do not.
        let parallel = plane([0.0, 0.0, 10.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(!flat.crosses(WHOLE, &parallel, WHOLE));
        let same = plane([30.0, 30.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(!flat.crosses(WHOLE, &same, WHOLE));
        // Their planes meet, but off the end of one of them.
        let beside = plane([150.0, 0.0, -50.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        assert!(!flat.crosses(WHOLE, &beside, WHOLE));
        // Stopping short of it.
        let short = plane([50.0, 0.0, -150.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        assert!(!flat.crosses(WHOLE, &short, WHOLE));
        // What is cropped away of it no longer reaches.
        let cropped = Rect {
            x: 0.0,
            y: 0.0,
            w: 40.0,
            h: 100.0,
        };
        assert!(!flat.crosses(WHOLE, &through, cropped));
        // A small one through the middle of a big one, with no edge of the big one going through it.
        let small = plane([40.0, 40.0, -5.0], [0.0, 0.0, 0.1], [0.0, 0.2, 0.0]);
        assert!(flat.crosses(WHOLE, &small, WHOLE));
    }
}
