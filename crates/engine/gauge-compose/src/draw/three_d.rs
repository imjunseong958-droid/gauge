//! 3D metric world projection, PBR lighting, shadow raycasting, and depth compositing.

use super::*;
use mesh::indirect::{Indirect, LightPart};

mod gltf;
mod irradiance;
pub(crate) mod mesh;
mod mesh_aovs;
pub(super) mod physics;
pub(crate) mod surface;
mod texture;
pub(super) mod world;
pub(in crate::draw) mod world_scene;

use irradiance::{eval_sh_order2, Irradiance};

/// The field of view at which a plane at z = 0 matches 2D canvas coordinates, in degrees.
const DEFAULT_FOV: f64 = Camera::RESTING_FOV;
/// How near a camera sees, in frame heights.
const NEAR: f64 = Camera::NEAR;
/// The widest a layer is blurred, in frame heights.
const MOST_BLUR: f64 = 0.1;
/// How much nearer one layer must be than another, in pixels, to go in front of it.
const SAME_DEPTH: f32 = 0.01;
/// How many rays go to a light with a radius/spread.
const RAYS: usize = 32;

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

/// A light on the scene, with shadow factor `[0, 1]` and angular/disc width.
enum Light {
    Ambient([f32; 3]),
    /// A position in output pixels and the radius of its disc in pixels.
    Point(Vector, [f32; 3], f32, f64),
    /// A spot light in output pixels, unit `aim` (photon travel direction), color, shadow, disc
    /// radius, and `(cos_inner, cos_outer)` cone falloff thresholds.
    Spot {
        place: Vector,
        aim: Vector,
        color: [f32; 3],
        shadow: f32,
        radius: f64,
        cos_inner: f32,
        cos_outer: f32,
    },
    /// The direction it shines and the tangent of half its angular spread.
    Directional(Vector, [f32; 3], f32, f64),
    /// All-around IBL map: color, source tag, and prefiltered irradiance table.
    Environment([f32; 3], String, Option<Arc<Irradiance>>),
    /// Order-2 real Spherical Harmonics environment light (`tint` = linear `color * intensity`).
    Sh {
        tint: [f32; 3],
        coeffs: [[f32; 9]; 3],
    },
}

/// How far across each ray's share of a unit-radius light is.
fn share() -> f64 {
    (std::f64::consts::PI / RAYS as f64).sqrt()
}

/// Deterministic golden-angle spiral over a unit disc for soft area-light shadows.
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

/// Orthonormal tangent pair perpendicular to `way`.
fn square_to(way: Vector) -> (Vector, Vector) {
    let [x, y, z] = times(way, -1.0);
    if z < -0.999_999 {
        return ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    }
    let by = -1.0 / (1.0 + z);
    let both = x * y * by;
    ([1.0 + x * x * by, both, -x], [both, 1.0 + y * y * by, -y])
}

/// Per-object PBR & cel-shading surface material parameters.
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
}

/// Resolved per-part PBR material combining object-level props with glTF 2.0 material factors.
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

/// How a Layer-P scene is viewed and lit at a moment, in output pixels.
pub(super) struct Scene {
    pub(super) camera: Camera,
    lights: Vec<Light>,
    /// The meshes that may stand in a light's way.
    pub standing: mesh::InTheWay,
    focus: f64,
    aperture: f64,
    materials: HashMap<Id, Material>,
    audio: [f32; 4],
    onset: f32,
    pub(super) indirect: Indirect,
}

impl Scene {
    /// Default unlit resting pinhole scene for a canvas of `size` pixels.
    pub(in crate::draw) fn resting(size: (usize, usize)) -> Self {
        let camera = Camera::of(
            &Lens {
                at: [0.0; 3],
                tilt: 0.0,
                pan: 0.0,
                roll: 0.0,
                fov: Camera::RESTING_FOV,
            },
            (size.0 as f64, size.1 as f64),
            None,
        );
        Self::from_world_parts(
            camera,
            Vec::new(),
            mesh::InTheWay::default(),
            HashMap::new(),
            Indirect::default(),
        )
    }
    /// Sequence audio bands `[rms, bass, mid, high]` at the scene moment, for surface wrangles.
    pub(super) fn audio(&self) -> [f32; 4] {
        self.audio
    }

    /// Sequence percussive onset at the scene moment, for surface wrangles.
    pub(super) fn onset(&self) -> f32 {
        self.onset
    }

    /// Active 3D pinhole camera expressed in frame-height world coordinates.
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

    /// Scene lights expressed in frame-height world coordinates.
    pub(super) fn lights_in_frame_heights(&self) -> Vec<crate::SceneLight> {
        let h = self.camera.height.max(1.0);
        self.lights
            .iter()
            .map(|light| match light {
                Light::Ambient(color) => crate::SceneLight::Ambient { color: *color },
                Light::Point(place, color, _, radius)
                | Light::Spot {
                    place,
                    color,
                    radius,
                    ..
                } => crate::SceneLight::Point {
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

    /// Inverse-depth display encoding `unit / (unit + ahead)`.
    fn nearness(&self, ahead: f64) -> f32 {
        let unit = f64::from(self.near_unit());
        (unit / (unit + ahead.max(0.0))) as f32
    }

    /// Ray intersection of output pixel `at` against `plane`.
    #[inline]
    pub(super) fn meets(&self, plane: &Plane, at: (f64, f64)) -> Option<(Vector, f64)> {
        self.camera.meets(plane.origin, plane.normal, at)
    }

    /// Circle-of-confusion blur radii from per-pixel camera depths.
    fn blur_radii(&self, depth: &[f32]) -> Vec<f32> {
        let (focus, aperture) = (self.focus as f32, self.aperture as f32);
        let most = (self.camera.height * MOST_BLUR) as f32;
        depth
            .iter()
            .map(|depth| super::focus::radius_at(*depth, focus, aperture, most))
            .collect()
    }

    /// Single-ray shadow visibility from `at` on `receiver` along `(way, reach)`.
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
            .standing
            .lets_through(receiver, at, at_self, way, reach, reach_self);
        1.0 - shadow * (1.0 - through)
    }

    /// Multi-ray soft-shadow visibility over an area light disc/cone.
    fn gets_through_across(
        &self,
        receiver: &Id,
        (at, shadow_n, way): (Vector, Vector, Vector),
        radius: f64,
        shadow: f32,
        self_bias: f64,
        ray: impl Fn(Vector) -> (Vector, f64),
    ) -> f32 {
        if shadow <= 0.0 || self.standing.is_empty() {
            return 1.0;
        }
        let (side, other) = square_to(way);
        let off = |(a, b): (f64, f64), by: f64| ray(add(times(side, a * by), times(other, b * by)));
        let out = radius * (1.0 + share() / 2.0);
        let around = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|at| off(at, out));
        let mut rays = None;
        let mut through = [1.0f32; RAYS];
        let beam = mesh::Beam::between(at, way, &around);
        self.standing.reached(&beam, |mesh| {
            if mesh.clip == *receiver {
                return false;
            }
            let rays = rays.get_or_insert_with(|| spiral().map(|at| off(at, radius)));
            let (mut some_left, mut met) = (false, None);
            for (through, (r_way, reach)) in through.iter_mut().zip(rays.iter()) {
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
        let through = through.iter().sum::<f32>() / RAYS as f32;
        1.0 - shadow * (1.0 - through)
    }

    /// Project a world point onto output picture pixels (`None` behind the eye).
    pub(super) fn on_screen(&self, at: Vector) -> Option<(f64, f64)> {
        self.camera.on_screen(at)
    }

    /// Camera-space surface normal encoded for the Normals guide pass.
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
        .map(|side| gauge_draw::color::to_linear((0.5 + 0.5 * side.clamp(-1.0, 1.0)) as f32))
    }

    /// Untextured neutral grey studio-shaded clay color matching `MODE_CLAY` in `raster_guide.wgsl`.
    pub(super) fn clay(&self, at: Vector, normal: Vector) -> [f32; 3] {
        let seen = if dot(minus(self.camera.eye, at), normal) < 0.0 {
            times(normal, -1.0)
        } else {
            normal
        };
        let sx = dot(seen, self.camera.right);
        let sy = -dot(seen, self.camera.down);
        let sz = -dot(seen, self.camera.forward);
        let key = 0.5 + 0.5 * (sx * -0.35 + sy * 0.55 + sz * 0.758_287_5);
        let fill = (sx * 0.60 + sy * 0.20 + sz * 0.774_596_7).max(0.0);
        let g =
            gauge_draw::color::to_linear((0.18 + 0.54 * key + 0.16 * fill).clamp(0.0, 1.0) as f32);
        [g, g, g]
    }

    /// Domain-invariant symbolic RGB cue color with studio shading and Fresnel rim highlight.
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
            gauge_draw::color::to_linear((0.36 + 0.50 * key + 0.14 * fill).clamp(0.0, 1.0) as f32);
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

    /// The PBR material of object `id` (defaults to legacy matte).
    pub(super) fn material(&self, id: &Id) -> Material {
        self.materials.get(id).copied().unwrap_or(Material::DEFAULT)
    }

    /// Evaluate Cook-Torrance GGX PBR with an explicit resolved [`PartMaterial`].
    pub(super) fn shade_as(
        &self,
        (part, matt): (LightPart, bool),
        eye: Vector,
        receiver: &Id,
        (mat, albedo): (PartMaterial, [f32; 3]),
        (at, normal): (Vector, Vector),
        outside: bool,
    ) -> [f32; 3] {
        let direct = part.has(LightPart::Direct);
        if !matt && (mat.is_legacy() || self.lights.is_empty()) {
            return [0.0; 3];
        }
        if mat.is_legacy() {
            return match self.lit_by(part, receiver, at, normal, outside) {
                Some(light) => [0, 1, 2].map(|c| albedo[c] * light[c]),
                None if direct => albedo,
                None => [0.0; 3],
            };
        }
        let emissive = mat.clip_emissive.max(0.0);
        let emissive_rgb = mat.emissive_rgb.map(|v| v.max(0.0));
        if self.lights.is_empty() {
            if !direct {
                return [0.0; 3];
            }
            let gain = 1.0 + emissive;
            return [
                albedo[0] * gain + emissive_rgb[0],
                albedo[1] * gain + emissive_rgb[1],
                albedo[2] * gain + emissive_rgb[2],
            ];
        }
        let roughness = mat.roughness.clamp(0.045, 1.0);
        let metallic = mat.metallic.clamp(0.0, 1.0);
        let v = unit(minus(eye, at));
        let n = if outside || dot(v, normal) >= 0.0 {
            normal
        } else {
            times(normal, -1.0)
        };
        let n_dot_v = (dot(n, v) as f32).max(1e-4);
        let alpha = roughness * roughness;
        let f0 = [0, 1, 2].map(|c| (0.04 + (albedo[c] - 0.04) * metallic).clamp(0.0, 1.0));
        let diffuse_albedo = match matt {
            true => [0, 1, 2].map(|c| albedo[c] * (1.0 - metallic)),
            false => [0.0; 3],
        };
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
        let (of_diffuse, of_glossy) = (
            part.share(LightPart::IndirectDiffuse),
            part.share(LightPart::IndirectSpecular),
        );
        let k_d_ibl = k_d_ibl.map(|share| share * of_diffuse);
        let r_spec_ibl = r_spec_ibl.map(|share| share * of_glossy);
        for light in &self.lights {
            match light {
                Light::Point(..) | Light::Spot { .. } | Light::Directional(..) if !direct => {}
                Light::Ambient(color) => {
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
                Light::Point(place, color, shadow, radius)
                | Light::Spot {
                    place,
                    color,
                    shadow,
                    radius,
                    ..
                } => {
                    let to = minus(*place, at);
                    let way = unit(to);
                    let cone = light.spot_attenuation(way);
                    let raw_ndl = dot(way, n);
                    if raw_ndl <= 0.0 || cone <= 0.0 {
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
                        let t = self.gets_through_across(
                            receiver,
                            (at, n, way),
                            *radius,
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
                        (color.map(|c| c * cone), through, mat.cel_bands),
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
                        let t = self.gets_through_across(
                            receiver,
                            (at, n, back),
                            *spread,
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
        if !direct {
            return sum;
        }
        [0, 1, 2].map(|c| sum[c] + albedo[c] * emissive + emissive_rgb[c])
    }

    /// The `part` of the light a matte white surface reflects.
    fn lit_by(
        &self,
        part: LightPart,
        receiver: &Id,
        at: Vector,
        normal: Vector,
        outside: bool,
    ) -> Option<[f32; 3]> {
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
        let by_itself = part.share(LightPart::IndirectDiffuse);
        for light in &self.lights {
            let (color, facing, through) = match light {
                Light::Point(..) | Light::Spot { .. } | Light::Directional(..)
                    if !part.has(LightPart::Direct) =>
                {
                    continue;
                }
                Light::Ambient(color) => (*color, 1.0, by_itself),
                Light::Environment(color, _, table) => {
                    let Some(table) = table else {
                        continue;
                    };
                    let seen = outside || dot(minus(self.camera.eye, at), normal) >= 0.0;
                    let light = table.toward(if seen { normal } else { times(normal, -1.0) });
                    for ((sum, light), color) in sum.iter_mut().zip(light).zip(color) {
                        *sum += light * color * by_itself;
                    }
                    continue;
                }
                Light::Sh { tint, coeffs } => {
                    let seen = outside || dot(minus(self.camera.eye, at), normal) >= 0.0;
                    let n = if seen { normal } else { times(normal, -1.0) };
                    let diff_sh = eval_sh_order2(coeffs, n);
                    for ((sum, light), color) in sum.iter_mut().zip(diff_sh).zip(tint) {
                        *sum += light * color * by_itself;
                    }
                    continue;
                }
                Light::Point(place, color, shadow, radius)
                | Light::Spot {
                    place,
                    color,
                    shadow,
                    radius,
                    ..
                } => {
                    let to = minus(*place, at);
                    let way = unit(to);
                    let cone = light.spot_attenuation(way);
                    let cos_n = dot(way, normal);
                    let facing = facing(cos_n);
                    if facing == 0.0 || cone <= 0.0 {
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
                        self.gets_through_across(
                            receiver,
                            (at, shadow_n, way),
                            *radius,
                            *shadow,
                            self_bias,
                            ray,
                        )
                    } else {
                        self.gets_through(receiver, at, shadow_n, (way, reach), *shadow, self_bias)
                    };
                    (color.map(|c| c * cone), facing, through)
                }
                Light::Directional(way, color, shadow, spread) => {
                    let back = times(*way, -1.0);
                    let cos_n = dot(back, normal);
                    let facing = facing(cos_n);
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
                        self.gets_through_across(
                            receiver,
                            (at, shadow_n, back),
                            *spread,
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
                    (*color, facing, through)
                }
            };
            for (sum, channel) in sum.iter_mut().zip(color) {
                *sum += channel * facing as f32 * through;
            }
        }
        Some(sum)
    }
}

/// The most a motion pass encodes per frame, in frame heights.
pub(super) const MOST_MOTION: f64 = 0.125;

/// Screen-space displacement encoded for the Motion guide pass.
pub(super) fn motion_color((across, down): (f64, f64), height: f64) -> [f32; 3] {
    let most = MOST_MOTION * height.max(1.0);
    let side =
        |by: f64| gauge_draw::color::to_linear((0.5 + 0.5 * (by / most).clamp(-1.0, 1.0)) as f32);
    [side(across), side(down), 1.0]
}

/// A planar quad in the world (used for Layer-P `VideoScreen` and 3D `VisualText`).
#[derive(Clone, Copy)]
pub(super) struct Plane {
    origin: Vector,
    across: Vector,
    down: Vector,
    perpendicular: Vector,
    area: f64,
    normal: Vector,
    middle: Vector,
}

impl Plane {
    /// Convert a world hit point on this plane into local `(u, v)` picture coordinates.
    pub(super) fn at(&self, hit: Vector) -> (f64, f64) {
        let from = minus(hit, self.origin);
        (
            dot(cross(from, self.down), self.perpendicular) / self.area,
            dot(cross(self.across, from), self.perpendicular) / self.area,
        )
    }

    #[cfg(test)]
    pub(super) fn point(&self, u: f64, v: f64) -> Vector {
        add(self.origin, add(times(self.across, u), times(self.down, v)))
    }
}

/// How much of its size to pre-downsample a screen texture when far from the camera.
pub(super) fn read_smaller(scene: &Scene, plane: &Plane, _size: (f64, f64)) -> Option<f64> {
    let to_eye = dot(minus(plane.middle, scene.camera.eye), scene.camera.forward).max(1.0);
    let shrink = (to_eye / scene.camera.focal)
        / (dot(plane.across, plane.across) * dot(plane.down, plane.down))
            .powf(0.25)
            .max(1e-6);
    (shrink >= 2.0).then(|| 1.0 / shrink.min(16.0))
}

/// The integer dimensions of a picture scaled by `by`.
pub(super) fn smaller_size((pw, ph): (f64, f64), by: f64) -> (usize, usize) {
    (
        ((pw * by).ceil() as usize).max(1),
        ((ph * by).ceil() as usize).max(1),
    )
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

/// C^1-continuous cel-shading quantizer matching `gauge-gpu/src/depth.wgsl::cel_quantize`.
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

/// Evaluate one direct light's Cook-Torrance GGX + Turquin multi-scattering contribution.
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

/// Active pixel bounding box within a frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Within {
    pub columns: std::ops::Range<usize>,
    pub rows: std::ops::Range<usize>,
}

impl Within {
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

/// A depth-bearing 3D layer ready for depth-sorted compositing.
pub(super) struct Layer {
    pub picture: Image,
    pub within: Within,
    pub depth: Vec<f32>,
    pub opacity: f32,
    pub blend: Blend,
    pub clears: bool,
    pub hides: bool,
}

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

/// Composite depth-sorted 3D layers onto `canvas` with anti-aliased depth intersection edges.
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
                    let depth = layer.depth[at];
                    let place = here
                        .iter()
                        .position(|other| layers[*other].depth[at] < depth - SAME_DEPTH)
                        .unwrap_or(here.len());
                    here.insert(place, index);
                }
                let mut under: Option<[f32; 4]> = without.map(|without| {
                    let px = &without.px[at * 4..at * 4 + 4];
                    [px[0], px[1], px[2], px[3]]
                });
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
                        gauge_draw::blend::mix(pixel, source, x, y, layer.blend);
                    };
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

struct SeenPast {
    seen: f32,
    ahead: f32,
}

impl SeenPast {
    const ALL: Self = Self {
        seen: 1.0,
        ahead: 1.0,
    };
}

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
    let told = hiders == 1 || all_before;
    SeenPast {
        seen,
        ahead: if told { clear } else { seen },
    }
}
