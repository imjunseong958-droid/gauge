//! Native Layer-P 3D world-scene rendering (`VisualMesh`, full `LightDecl`, `SensorKind::Camera`)
//! bridged isometrically between Right-Handed Metric Y-Up SI meters and `three_d`'s Y-down pixel
//! compositor via $C = \operatorname{diag}(1, -1, -1) = R_x(\pi) \in SO(3)$.

use super::physics::env_cache::{
    self, MetricCam, SimEnvFrameSample, SimEnvRendered, ENV_DEPTH_EMPTY,
};
use super::*;
use gauge_geom::lie::Se3;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

/// Isometric frame-bridge involution $C = \operatorname{diag}(1, -1, -1) \in SO(3)$ ($C^2 = I$).
#[inline]
pub(super) fn flip_yz([x, y, z]: Vector) -> Vector {
    [x, -y, -z]
}

#[inline]
pub(super) fn safe_mpfh(mpfh: f64) -> f64 {
    if mpfh.is_finite() && mpfh > 0.0 {
        mpfh
    } else {
        1.0
    }
}

#[inline]
pub(super) fn px_per_metre(h: usize, mpfh: f64) -> f64 {
    (h.max(1) as f64) / safe_mpfh(mpfh)
}

impl Scene {
    /// Construct a [`Scene`] directly from Layer-P metric camera, lights, shadow casters,
    /// per-mesh materials, and indirect transport without legacy clip tracks.
    pub(super) fn from_world_parts(
        camera: Camera,
        lights: Vec<Light>,
        standing: mesh::InTheWay,
        materials: HashMap<Id, Material>,
        indirect: Indirect,
    ) -> Self {
        Self {
            camera,
            lights,
            casters: Vec::new(),
            standing,
            focus: 0.0,
            aperture: 0.0,
            carried: HashMap::new(),
            rigged: HashMap::new(),
            simulated: HashMap::new(),
            simulated_surfaces: HashMap::new(),
            materials,
            audio: [0.0; 4],
            onset: 0.0,
            indirect,
        }
    }

    /// This scene as the GPU's depth kernels take it: camera and lights measured from the eye.
    pub(in crate::draw) fn seen(&self) -> gauge_gpu::depth::Seen {
        use gauge_gpu::depth::{Light as GpuLight, LightKind};
        let mut sh_lights = Vec::new();
        let mut spot_lights = Vec::new();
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
                Light::Spot {
                    place,
                    aim,
                    color,
                    shadow,
                    radius,
                    cos_inner,
                    cos_outer,
                } => {
                    let a = narrow(*aim);
                    spot_lights.push((index, [a[0], a[1], a[2], *cos_inner, *cos_outer]));
                    GpuLight {
                        kind: LightKind::Spot,
                        place: narrow(minus(*place, self.camera.eye)),
                        color: *color,
                        shadow: *shadow,
                        wide: *radius as f32,
                    }
                }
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
        gauge_gpu::depth::Seen {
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
            spot_lights,
        }
    }
}

impl Light {
    #[inline]
    pub(super) fn spot_attenuation(&self, way_to_light: Vector) -> f32 {
        let Self::Spot {
            aim,
            cos_inner,
            cos_outer,
            ..
        } = self
        else {
            return 1.0;
        };
        let cos_theta = -dot(way_to_light, *aim) as f32;
        if cos_theta <= *cos_outer {
            return 0.0;
        }
        let t = ((cos_theta - *cos_outer) / (*cos_inner - *cos_outer).max(1e-5)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
}

/// Exact inverse of `env_cache::legacy_camera_to_metric`: lift a Right-Handed Metric Y-Up
/// camera `(pose, fov_y_deg)` into a `three_d::Camera` in compositor pixel units so screen
/// projections and depth `d_px = d_m * h / mpfh` match `SimEnvRendered` bit-for-bit.
pub(in crate::draw) fn pose_to_scene_camera(
    pose: Se3,
    fov_y_deg: f64,
    mpfh: f64,
    (w, h): (usize, usize),
) -> Camera {
    let s = px_per_metre(h, mpfh);
    let hf = h.max(1) as f64;
    let wf = w.max(1) as f64;
    let half_tan = (0.5 * fov_y_deg.clamp(5.0, 160.0).to_radians()).tan();
    let focal = (0.5 * hf) / half_tan.max(1e-6);
    Camera {
        eye: times(flip_yz(pose.trans), s),
        right: flip_yz(pose.rot.rotate_vec([1.0, 0.0, 0.0])),
        down: flip_yz(pose.rot.rotate_vec([0.0, 1.0, 0.0])),
        forward: flip_yz(pose.rot.rotate_vec([0.0, 0.0, 1.0])),
        focal,
        center: (0.5 * wf, 0.5 * hf),
        height: hf,
    }
}

/// Convert [`MetricCam`]'s current pose into a `three_d::Camera` in compositor pixel units.
pub(in crate::draw) fn metric_camera_to_scene(
    cam: MetricCam,
    mpfh: f64,
    size: (usize, usize),
) -> Camera {
    pose_to_scene_camera(cam.pose, cam.fov_y_deg, mpfh, size)
}

/// Extrapolate a one-step-forward camera pose (`t -> t + step`) on $SE(3)$ from
/// `(cam.prev_pose -> cam.pose)` so `Pass::Motion` on `VisualMesh`es matches `SimEnv`'s
/// negated backward flow (`-motion_bwd`) to first order.
fn extrapolated_next_camera(cam: MetricCam, mpfh: f64, size: (usize, usize)) -> Camera {
    let d_rot = cam.prev_pose.rot.inverse() * cam.pose.rot;
    let next_rot = cam.pose.rot * d_rot;
    let next_trans = [
        2.0 * cam.pose.trans[0] - cam.prev_pose.trans[0],
        2.0 * cam.pose.trans[1] - cam.prev_pose.trans[1],
        2.0 * cam.pose.trans[2] - cam.prev_pose.trans[2],
    ];
    pose_to_scene_camera(Se3::new(next_rot, next_trans), cam.fov_y_deg, mpfh, size)
}

/// Exact local-to-compositor-pixel [`Affine3`] for a `VisualMesh` whose `Mesh` vertices are
/// already stored in flipped local coordinates $p_{\text{mesh}} = C v_{\text{loc}}$:
/// $$A = s (C R_m C) S, \qquad b = s C t_m, \qquad s = h / \text{mpfh}.$$
pub(in crate::draw) fn visual_mesh_world_transform(
    pose_metric: Se3,
    scale: [f64; 3],
    mpfh: f64,
    h: usize,
) -> Affine3 {
    let s = px_per_metre(h, mpfh);
    Affine3 {
        x: times(
            flip_yz(pose_metric.rot.rotate_vec([1.0, 0.0, 0.0])),
            scale[0] * s,
        ),
        y: times(
            flip_yz(pose_metric.rot.rotate_vec([0.0, -1.0, 0.0])),
            scale[1] * s,
        ),
        z: times(
            flip_yz(pose_metric.rot.rotate_vec([0.0, 0.0, -1.0])),
            scale[2] * s,
        ),
        t: times(flip_yz(pose_metric.trans), s),
    }
}

/// Resolve an optional declarative `material_override` preset into `(Material, fallback_albedo,
/// unlit_override)`. Leaving `material_override = None` keeps `Material::DEFAULT` so authored
/// glTF PBR factors and maps remain authoritative.
pub(super) fn material_from_override(name: Option<&str>) -> (Material, [f32; 3], Option<bool>) {
    let Some(raw) = name.map(str::trim).filter(|s| !s.is_empty()) else {
        return (Material::DEFAULT, [0.78, 0.78, 0.80], None);
    };
    let lower = raw.to_ascii_lowercase();
    match lower.as_str() {
        "unlit" => (Material::DEFAULT, [0.85, 0.85, 0.85], Some(true)),
        "metal" | "steel" | "iron" | "aluminum" | "chrome" => (
            Material {
                roughness: 0.25,
                metallic: 0.92,
                emissive: 0.0,
                cel_bands: 0.0,
            },
            [0.76, 0.78, 0.82],
            Some(false),
        ),
        "gold" | "brass" => (
            Material {
                roughness: 0.22,
                metallic: 0.95,
                emissive: 0.0,
                cel_bands: 0.0,
            },
            [0.95, 0.78, 0.34],
            Some(false),
        ),
        "copper" | "bronze" => (
            Material {
                roughness: 0.28,
                metallic: 0.92,
                emissive: 0.0,
                cel_bands: 0.0,
            },
            [0.92, 0.55, 0.38],
            Some(false),
        ),
        "glass" | "crystal" | "ice" | "water" => (
            Material {
                roughness: 0.08,
                metallic: 0.0,
                emissive: 0.0,
                cel_bands: 0.0,
            },
            [0.85, 0.92, 0.96],
            Some(false),
        ),
        "ceramic" | "porcelain" => (
            Material {
                roughness: 0.16,
                metallic: 0.0,
                emissive: 0.0,
                cel_bands: 0.0,
            },
            [0.90, 0.90, 0.88],
            Some(false),
        ),
        "plastic" | "acrylic" => (
            Material {
                roughness: 0.32,
                metallic: 0.0,
                emissive: 0.0,
                cel_bands: 0.0,
            },
            [0.80, 0.80, 0.82],
            Some(false),
        ),
        "wood" | "oak" | "pine" => (
            Material {
                roughness: 0.68,
                metallic: 0.0,
                emissive: 0.0,
                cel_bands: 0.0,
            },
            [0.56, 0.38, 0.22],
            Some(false),
        ),
        "rubber" | "concrete" | "stone" | "plaster" | "fabric" | "cloth" | "matte" => (
            Material {
                roughness: 0.85,
                metallic: 0.0,
                emissive: 0.0,
                cel_bands: 0.0,
            },
            [0.72, 0.72, 0.74],
            Some(false),
        ),
        "emissive" => (
            Material {
                roughness: 0.8,
                metallic: 0.0,
                emissive: 1.0,
                cel_bands: 0.0,
            },
            [1.0, 1.0, 1.0],
            Some(false),
        ),
        _ => (
            Material {
                roughness: 0.55,
                metallic: 0.0,
                emissive: 0.0,
                cel_bands: 0.0,
            },
            [0.78, 0.78, 0.80],
            None,
        ),
    }
}

/// Evaluated Layer-P [`VisualMeshPlan`] ready for direct rendering, shadow casting, or AOV packing.
pub(super) struct EvaluatedVisualMesh {
    pub id: Id,
    pub raw_id: String,
    pub is_environment_shell: bool,
    pub material: Material,
    pub opacity: f32,
    pub surface_shader: Option<String>,
    pub mesh: mesh::Mesh,
    pub space: Affine3,
    pub points: Vec<Vector>,
    pub normals: Vec<Vector>,
}

fn eval_geo_graph_cached(
    spec: &gauge_geom::graph::GeoGraphSpec,
    time_s: f64,
) -> Option<(Arc<gauge_geom::geo::GeoTable>, bool)> {
    type GeoEntry = (Arc<gauge_geom::geo::GeoTable>, bool);
    type GeoCache = Mutex<HashMap<u64, GeoEntry>>;
    const MAX_CACHE: usize = 64;
    static CACHE: std::sync::OnceLock<GeoCache> = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    0x564D_4731u64.hash(&mut hasher);
    spec.canonical_hash().hash(&mut hasher);
    if spec.is_time_dependent() {
        time_s.to_bits().hash(&mut hasher);
    }
    let key = hasher.finish();
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return Some((Arc::clone(&hit.0), hit.1));
    }
    let ctx = gauge_world::geo_graph::GeoEvalContext {
        time: Some(time_s as f32),
        u: None,
        param_overrides: [None; 8],
    };
    let eval = gauge_world::geo_graph::eval_geo_graph_with_context(spec, &ctx).ok()?;
    let open_sheet = !eval.manifold.watertight && eval.geo.polygon_count() > 0;
    let arc = Arc::new(eval.geo);
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= MAX_CACHE {
            guard.clear();
        }
        guard.insert(key, (Arc::clone(&arc), open_sheet));
    }
    Some((arc, open_sheet))
}

/// Evaluate one [`VisualMeshPlan`] at `time_s` (`None` = rest pose for canonical AOVs).
pub(super) fn eval_visual_mesh(
    vm: &VisualMeshPlan,
    state: Option<&super::world::DomainState>,
    time_s: Option<f64>,
    mpfh: f64,
    h: usize,
) -> Option<EvaluatedVisualMesh> {
    let p = vm.props.as_ref();
    let enabled = state.map_or_else(|| p.and_then(|x| x.enabled).unwrap_or(true), |s| s.enabled);
    let opacity = state.map_or_else(
        || p.and_then(|x| x.opacity).unwrap_or(1.0).clamp(0.0, 1.0) as f32,
        |s| s.opacity,
    );
    if !enabled || opacity <= 0.0 {
        return None;
    }
    let pose_metric = state.map_or(vm.pose_metric, |s| s.pose_metric);
    let scale = state.map_or(vm.scale, |s| s.scale);
    let (mut material, mut color, mut unlit_override) =
        material_from_override(vm.material_override.as_deref());
    let mut fit_height = None;
    let mut surface_shader = None;
    if let Some(p) = p {
        if let Some(u) = p.unlit {
            unlit_override = Some(u);
        }
        if let Some([r, g, b]) = p.color_rgb {
            color = [r as f32, g as f32, b as f32];
        }
        if let Some(r) = p.roughness {
            material.roughness = r.clamp(0.045, 1.0) as f32;
        }
        if let Some(m) = p.metallic {
            material.metallic = m.clamp(0.0, 1.0) as f32;
        }
        if let Some(e) = p.emissive {
            material.emissive = e.max(0.0) as f32;
        }
        fit_height = p.fit_height;
        surface_shader = p.surface_shader.clone();
    }
    let handles = state
        .and_then(|s| s.handles.as_deref())
        .or_else(|| p.and_then(|x| x.handles.as_deref()));
    let mesh = if let Some(spec) = vm.geo_graph.as_ref() {
        let (geo, open_sheet) = eval_geo_graph_cached(spec, time_s.unwrap_or(0.0))?;
        mesh::Mesh::from_geo_table(&geo, color, unlit_override, open_sheet)
    } else {
        let path = vm
            .asset_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())?;
        let read = mesh::loaded(path).ok()?;
        super::world::gltf_metric_mesh(
            &read,
            time_s,
            vm.fps,
            color,
            unlit_override,
            fit_height,
            handles,
        )
    };
    if mesh.tris().is_empty() {
        return None;
    }
    let space = visual_mesh_world_transform(pose_metric, scale, mpfh, h);
    let points = mesh::in_world(&mesh, &space);
    let normals = mesh::normals_in_world(&mesh, &space);
    Some(EvaluatedVisualMesh {
        id: vm.id.clone(),
        raw_id: vm.raw_id.clone(),
        is_environment_shell: vm.is_environment_shell,
        material,
        opacity,
        surface_shader,
        mesh,
        space,
        points,
        normals,
    })
}

/// Convert `SimEnv`'s metric triangle soup into a compositor-pixel shadow-caster BVH so dynamic
/// rigid bodies / cloth / fracture cast real raytraced shadows onto `VisualMesh` surfaces.
fn build_sim_env_standing(
    sample: &SimEnvFrameSample,
    mpfh: f64,
    h: usize,
) -> Option<mesh::Standing> {
    if sample.soup.triangles.is_empty() {
        return None;
    }
    let s = px_per_metre(h, mpfh);
    let to_px = |idx: u32| -> Option<Vector> {
        let p = sample.soup.positions.get(idx as usize)?;
        Some(times(flip_yz(*p), s))
    };
    let mut corners = Vec::with_capacity(sample.soup.triangles.len());
    for tri in &sample.soup.triangles {
        if let (Some(a), Some(b), Some(c)) = (to_px(tri[0]), to_px(tri[1]), to_px(tri[2])) {
            corners.push([a, b, c]);
        }
    }
    if corners.is_empty() {
        return None;
    }
    let id = Id::new("__sim_env").expect("valid synthetic sim_env caster id");
    Some(mesh::Standing::over(id, 1.0, corners))
}

/// Build a complete metric [`Scene`] (camera + lowered `LightDecl`s + optional shadow BVHs)
/// for `plan` viewing `cam` at `size`.
pub(super) fn build_world_scene(
    plan: &SequencePlan,
    sample: Option<&SimEnvFrameSample>,
    cam: MetricCam,
    (world_at, span_flicks): (Time, i64),
    size: (usize, usize),
    evaluated: &[EvaluatedVisualMesh],
    need_shadows: bool,
) -> Scene {
    let mpfh = plan.metres_per_frame_height;
    let camera = metric_camera_to_scene(cam, mpfh, size);
    let (lights, indirect) = super::world::lower_world_lights(
        &plan.world_lights,
        &plan.world_annotations,
        (world_at, span_flicks),
        sample,
        mpfh,
        size.1,
    );
    let mut materials = HashMap::with_capacity(evaluated.len());
    for vm in evaluated {
        if !vm.material.is_legacy() {
            materials.insert(vm.id.clone(), vm.material);
        }
    }
    let has_shadow_light = lights.iter().any(|l| {
        matches!(
            l,
            Light::Point(_, _, sh, _)
                | Light::Directional(_, _, sh, _)
                | Light::Spot { shadow: sh, .. }
                if *sh > 0.0
        )
    });
    let standing = if need_shadows && has_shadow_light {
        let mut casters = Vec::with_capacity(evaluated.len() + 1);
        for vm in evaluated {
            if !vm.is_environment_shell {
                casters.push(mesh::Standing::of_mesh(
                    vm.id.clone(),
                    &vm.mesh,
                    &vm.points,
                    vm.opacity,
                ));
            }
        }
        if let Some(sample) = sample
            && let Some(env_standing) = build_sim_env_standing(sample, mpfh, size.1)
        {
            casters.push(env_standing);
        }
        mesh::InTheWay::of(casters)
    } else {
        mesh::InTheWay::default()
    };
    Scene::from_world_parts(camera, lights, standing, materials, indirect)
}

impl Plane {
    /// Construct a `three_d::Plane` in compositor pixel units for a Layer-P `VideoScreen` placed
    /// at Metric Y-Up `pose_metric` with physical size `size_m = [width_m, height_m]` displaying a
    /// source picture of `(pw, ph)` pixels (local `+X` across, local `-Y` down, front normal `+Z`).
    pub(super) fn from_metric_screen(
        pose_metric: Se3,
        size_m: [f64; 2],
        (pw, ph): (f64, f64),
        mpfh: f64,
        h: usize,
    ) -> Self {
        let s = px_per_metre(h, mpfh);
        let width_m = if size_m[0].is_finite() && size_m[0] > 1e-6 {
            size_m[0]
        } else {
            1.0
        };
        let height_m = if size_m[1].is_finite() && size_m[1] > 1e-6 {
            size_m[1]
        } else {
            1.0
        };
        let pw = pw.max(1.0);
        let ph = ph.max(1.0);
        let middle = times(flip_yz(pose_metric.trans), s);
        let across = times(
            flip_yz(pose_metric.rot.rotate_vec([1.0, 0.0, 0.0])),
            (width_m * s) / pw,
        );
        let down = times(
            flip_yz(pose_metric.rot.rotate_vec([0.0, -1.0, 0.0])),
            (height_m * s) / ph,
        );
        let origin = minus(
            minus(middle, times(across, 0.5 * pw)),
            times(down, 0.5 * ph),
        );
        let perpendicular = cross(across, down);
        let area = dot(perpendicular, perpendicular).max(1e-18);
        Self {
            origin,
            across,
            down,
            perpendicular,
            area,
            normal: unit(perpendicular),
            middle,
        }
    }
}

/// Decode and EWA-scale all active Layer-P `BackdropPlate` sources at `world_at` into a single
/// camera-plane linear RGBA backdrop image (`None` when no `BackdropPlate` is active).
fn render_backdrop_plates(
    plan: &SequencePlan,
    pictures: &crate::footage::Pictures,
    world_at: Time,
    (w, h): (usize, usize),
) -> Option<Image> {
    if w == 0 || h == 0 {
        return None;
    }
    let mut plate_sky: Option<Image> = None;
    for wm in &plan.world_media {
        if wm.kind != gauge_model::world::MediaSourceKind::BackdropPlate {
            continue;
        }
        let Some(src_t) = wm.source_time_at(world_at) else {
            continue;
        };
        let Some(decoded) = pictures.picture(wm.clip_source_idx, src_t, (w as u32, h as u32))
        else {
            continue;
        };
        if decoded.w == 0 || decoded.h == 0 {
            continue;
        }
        let fitted = if decoded.w == w && decoded.h == h {
            (*decoded).clone()
        } else {
            let sx = w as f64 / decoded.w as f64;
            let sy = h as f64 / decoded.h as f64;
            decoded.transformed(w, h, &Affine::scale(sx, sy))
        };
        match &mut plate_sky {
            Some(dst) => composite(dst, &fitted, 1.0, Blend::Normal),
            None => plate_sky = Some(fitted),
        }
    }
    plate_sky
}

struct MetricCard<'a> {
    id: &'a Id,
    pose_metric: Se3,
    size_m: [f64; 2],
    decoded: &'a Image,
    opacity: f32,
}

/// Rasterize one active Layer-P 3D card (`VideoScreen` or `VisualText`) onto a full-frame
/// [`Layer`] with exact shared pixel depth (`d_px = d_m * h / mpfh`) across every [`Pass`].
fn render_metric_card(
    (scene, next_scene): (&Scene, Option<&Scene>),
    card: MetricCard<'_>,
    mpfh: f64,
    (w, h): (usize, usize),
    pass: Pass,
    id_color: &dyn Fn(&Id) -> [f32; 3],
) -> Layer {
    let MetricCard {
        id,
        pose_metric,
        size_m,
        decoded,
        opacity,
    } = card;
    let (pw, ph) = (decoded.w as f64, decoded.h as f64);
    let plane = Plane::from_metric_screen(pose_metric, size_m, (pw, ph), mpfh, h);
    let (source, by) = match read_smaller(scene, &plane, (pw, ph)) {
        Some(by) => {
            let (sw, sh) = smaller_size((pw, ph), by);
            (
                std::borrow::Cow::Owned(decoded.transformed(sw, sh, &Affine::scale(by, by))),
                by,
            )
        }
        None => (std::borrow::Cow::Borrowed(decoded), 1.0),
    };
    let mut pic = spare::clear(w, h);
    let mut depth = vec![f32::INFINITY; w * h];
    let id_lin = if matches!(pass, Pass::Ids | Pass::Cue) {
        id_color(id)
    } else {
        [0.0; 3]
    };
    let hf = h as f64;
    pic.px
        .par_chunks_mut(w.max(1) * 4)
        .zip(depth.par_chunks_mut(w.max(1)))
        .enumerate()
        .for_each(|(y, (row, drow))| {
            for x in 0..w {
                let Some((hit, ahead)) = scene.meets(&plane, (x as f64 + 0.5, y as f64 + 0.5))
                else {
                    continue;
                };
                let (u, v) = plane.at(hit);
                if u < 0.0 || v < 0.0 || u > pw || v > ph {
                    continue;
                }
                let px = source.sample_bilinear((u * by) as f32, (v * by) as f32);
                let a = px[3].clamp(0.0, 1.0);
                if a <= 0.0 {
                    continue;
                }
                drow[x] = ahead as f32;
                let dst = &mut row[x * 4..x * 4 + 4];
                match pass {
                    Pass::Picture => dst.copy_from_slice(&px),
                    Pass::Depth | Pass::Relative => {
                        let g = gauge_draw::color::to_linear(scene.nearness(ahead)) * a;
                        dst[0] = g;
                        dst[1] = g;
                        dst[2] = g;
                        dst[3] = a;
                    }
                    Pass::Normals => {
                        let c = scene.facing(hit, plane.normal);
                        dst[0] = c[0] * a;
                        dst[1] = c[1] * a;
                        dst[2] = c[2] * a;
                        dst[3] = a;
                    }
                    Pass::Clay => {
                        let c = scene.clay(hit, plane.normal);
                        dst[0] = c[0] * a;
                        dst[1] = c[1] * a;
                        dst[2] = c[2] * a;
                        dst[3] = a;
                    }
                    Pass::Ids => {
                        dst[0] = id_lin[0] * a;
                        dst[1] = id_lin[1] * a;
                        dst[2] = id_lin[2] * a;
                        dst[3] = a;
                    }
                    Pass::Cue => {
                        let c = scene.cue(hit, plane.normal, id_lin);
                        dst[0] = c[0] * a;
                        dst[1] = c[1] * a;
                        dst[2] = c[2] * a;
                        dst[3] = a;
                    }
                    Pass::Motion => {
                        let moved = next_scene.and_then(|ns| {
                            let (nx, ny) = ns.on_screen(hit)?;
                            Some((nx - (x as f64 + 0.5), ny - (y as f64 + 0.5)))
                        });
                        let c = motion_color(moved.unwrap_or((0.0, 0.0)), hf);
                        dst[0] = c[0] * a;
                        dst[1] = c[1] * a;
                        dst[2] = c[2] * a;
                        dst[3] = a;
                    }
                }
            }
        });
    Layer {
        picture: pic,
        within: Within::all((w, h)),
        depth,
        opacity,
        blend: Blend::Normal,
        clears: false,
        hides: false,
    }
}

/// Bundled render request for [`render_world_view_rendered`].
pub(in crate::draw) struct WorldView<'a> {
    pub plan: &'a SequencePlan,
    pub sample: &'a SimEnvFrameSample,
    pub cam: MetricCam,
    pub world_at: Time,
    pub step: Time,
    pub size: (usize, usize),
    pub pass: Pass,
    pub gpu: Option<&'a gauge_gpu::Gpu>,
    pub draw_sky: bool,
    pub pictures: &'a crate::footage::Pictures,
    pub id_color: &'a dyn Fn(&Id) -> [f32; 3],
}

/// Render a unified Layer-P world view (`SimEnv` physics/volumes + textured/PBR/procedural
/// `VisualMesh` domains + `VisualText` 3D cards + `VideoScreen`/`BackdropPlate` media + full
/// `LightDecl`s + raytraced shadows + Toric camera framing) across every compositor [`Pass`].
pub(in crate::draw) fn render_world_view_rendered(req: WorldView<'_>) -> SimEnvRendered {
    let WorldView {
        plan,
        sample,
        cam,
        world_at,
        step,
        size,
        pass,
        gpu,
        draw_sky,
        pictures,
        id_color,
    } = req;
    let (w, h) = size;
    let time_s = world_at.seconds();
    let mpfh = plan.metres_per_frame_height;
    let span_flicks = step.flicks().max(1);
    let states = super::world::resolve_domain_states(
        plan,
        Some(&sample.prop_poses),
        world_at,
        span_flicks,
        false,
    );
    let evaluated: Vec<EvaluatedVisualMesh> = if w > 0 && h > 0 {
        plan.visual_meshes
            .iter()
            .filter_map(|vm| eval_visual_mesh(vm, states.get(&vm.raw_id), Some(time_s), mpfh, h))
            .collect()
    } else {
        Vec::new()
    };
    let cam = super::world::apply_toric_camera(
        plan,
        cam,
        (world_at, span_flicks),
        size,
        &states,
        Some(&sample.prop_poses),
        &evaluated,
    );

    let backdrop_sky = if pass == Pass::Picture && !plan.world_media.is_empty() {
        render_backdrop_plates(plan, pictures, world_at, size)
    } else {
        None
    };
    let effective_sky = draw_sky && !plan.has_environment_shell && backdrop_sky.is_none();
    let entity_colors = matches!(pass, Pass::Ids | Pass::Cue).then(|| {
        let mut map = HashMap::new();
        if let Some(env_arc) = plan.env_cache.as_ref() {
            let cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut register = |eid: u32| {
                if eid == 0 || map.contains_key(&eid) {
                    return;
                }
                if let Some(name) = cache.entity_name_for_id(eid)
                    && let Ok(id) = Id::new(name)
                {
                    map.insert(eid, id_color(&id));
                }
            };
            register(1);
            for &eid in &sample.soup.tri_entity_ids {
                register(eid);
            }
        }
        map
    });
    let mut env_rendered = env_cache::render_sim_env_pass(
        sample,
        cam,
        size,
        pass,
        (plan.metres_per_frame_height, effective_sky),
        gpu,
        entity_colors.as_ref(),
    );
    if let Some(plate) = backdrop_sky {
        env_rendered.sky = Some(plate);
    }
    if (evaluated.is_empty() && plan.world_media.is_empty() && plan.visual_texts.is_empty())
        || w == 0
        || h == 0
    {
        return env_rendered;
    }

    let active_screens: Vec<(&WorldMediaPlan, Arc<Image>)> = plan
        .world_media
        .iter()
        .filter(|wm| wm.kind == gauge_model::world::MediaSourceKind::VideoScreen)
        .filter_map(|wm| {
            let src_t = wm.source_time_at(world_at)?;
            let req_size = (wm.src_size.0.max(1), wm.src_size.1.max(1));
            let decoded = pictures.picture(wm.clip_source_idx, src_t, req_size)?;
            (decoded.w > 0 && decoded.h > 0).then_some((wm, decoded))
        })
        .collect();
    let active_texts: Vec<(&VisualTextPlan, &super::world::DomainState, Image, [f64; 2])> = plan
        .visual_texts
        .iter()
        .filter_map(|vt| {
            let st = states.get(&vt.raw_id)?;
            if !st.enabled || st.opacity <= 0.0 {
                return None;
            }
            let (img, size_m) = super::world::rasterize_visual_text(vt, st.scale, mpfh, h)?;
            Some((vt, st, img, size_m))
        })
        .collect();
    if evaluated.is_empty() && active_screens.is_empty() && active_texts.is_empty() {
        return env_rendered;
    }

    let scene = build_world_scene(
        plan,
        Some(sample),
        cam,
        (world_at, span_flicks),
        size,
        &evaluated,
        pass == Pass::Picture && !evaluated.is_empty(),
    );

    let motion_next = (pass == Pass::Motion).then(|| {
        let next_cam = extrapolated_next_camera(cam, mpfh, size);
        let next_scene = Scene::from_world_parts(
            next_cam,
            Vec::new(),
            mesh::InTheWay::default(),
            HashMap::new(),
            Indirect::default(),
        );
        let later_at = world_at + step;
        let later_s = later_at.seconds();
        let later_states = super::world::resolve_domain_states(
            plan,
            Some(&sample.prop_poses),
            later_at,
            span_flicks,
            false,
        );
        let later_pts: Vec<Option<Vec<Vector>>> = plan
            .visual_meshes
            .iter()
            .filter_map(|vm| {
                let cur_ok = evaluated.iter().any(|e| e.raw_id == vm.raw_id);
                if !cur_ok {
                    return None;
                }
                Some(
                    eval_visual_mesh(vm, later_states.get(&vm.raw_id), Some(later_s), mpfh, h)
                        .map(|later| later.points),
                )
            })
            .collect();
        (next_scene, later_pts)
    });

    let mut layers: Vec<Layer> =
        Vec::with_capacity(evaluated.len() + active_screens.len() + active_texts.len() + 1);
    let env_has_coverage = env_rendered
        .depth_px
        .iter()
        .any(|&d| d.is_finite() && d < ENV_DEPTH_EMPTY * 0.5);
    if env_has_coverage {
        layers.push(env_rendered.to_layer(Blend::Normal, false));
    }

    let mut combined_depth = env_rendered.depth_px;
    for (idx, vm) in evaluated.iter().enumerate() {
        let shade = match pass {
            Pass::Picture => mesh::Shade::Lit(&vm.id),
            Pass::Depth | Pass::Relative => mesh::Shade::Near,
            Pass::Normals => mesh::Shade::Facing,
            Pass::Clay => mesh::Shade::Clay,
            Pass::Ids => mesh::Shade::Flat(id_color(&vm.id)),
            Pass::Cue => mesh::Shade::Cue(id_color(&vm.id)),
            Pass::Motion => {
                let (next_scene, _) = motion_next
                    .as_ref()
                    .expect("motion_next initialized for Pass::Motion");
                mesh::Shade::Moving(next_scene, None, h as f64, step.seconds())
            }
        };
        let surf_colors = if pass == Pass::Picture
            && let Some(shader) = vm.surface_shader.as_deref()
        {
            super::surface::evaluate_mesh_surface_code(
                &scene,
                vm.material,
                &vm.mesh,
                (&vm.points, &vm.normals),
                shader,
                time_s as f32,
                gpu,
            )
        } else {
            None
        };
        let later = motion_next.as_ref().map(|(next_scene, pts)| {
            let later_slice = pts
                .get(idx)
                .and_then(Option::as_deref)
                .filter(|p| p.len() == vm.points.len())
                .unwrap_or(&vm.points);
            (next_scene, later_slice)
        });
        let input = mesh::DirectMesh {
            mesh: &vm.mesh,
            space: &vm.space,
            points: &vm.points,
            normals: &vm.normals,
            surface_colors: surf_colors.as_deref(),
            later,
            analytical_motion: None,
            spread: None,
        };
        let (pic, depth, within, _) = mesh::draw_direct(&scene, input, size, shade, None);
        for (dst, &src_d) in combined_depth.iter_mut().zip(&depth) {
            if src_d.is_finite() && src_d < *dst {
                *dst = src_d;
            }
        }
        layers.push(Layer {
            picture: pic,
            within,
            depth,
            opacity: vm.opacity,
            blend: Blend::Normal,
            clears: false,
            hides: false,
        });
    }

    for (wm, decoded) in &active_screens {
        let layer = render_metric_card(
            (&scene, motion_next.as_ref().map(|(ns, _)| ns)),
            MetricCard {
                id: &wm.id,
                pose_metric: wm.pose_metric,
                size_m: wm.size_m,
                decoded,
                opacity: 1.0,
            },
            mpfh,
            size,
            pass,
            id_color,
        );
        for (dst, &src_d) in combined_depth.iter_mut().zip(&layer.depth) {
            if src_d.is_finite() && src_d < *dst {
                *dst = src_d;
            }
        }
        layers.push(layer);
    }

    for (vt, st, img, size_m) in &active_texts {
        let layer = render_metric_card(
            (&scene, motion_next.as_ref().map(|(ns, _)| ns)),
            MetricCard {
                id: &vt.id,
                pose_metric: st.pose_metric,
                size_m: *size_m,
                decoded: img,
                opacity: st.opacity,
            },
            mpfh,
            size,
            pass,
            id_color,
        );
        for (dst, &src_d) in combined_depth.iter_mut().zip(&layer.depth) {
            if src_d.is_finite() && src_d < *dst {
                *dst = src_d;
            }
        }
        layers.push(layer);
    }

    let mut combined_pic = Image::new(w, h);
    let hard = matches!(pass, Pass::Ids | Pass::Depth | Pass::Relative);
    composite_by_depth(&mut combined_pic, &layers, hard, None);
    SimEnvRendered {
        sky: env_rendered.sky,
        picture: combined_pic,
        depth_px: combined_depth,
    }
}

/// Evaluate and pack all `plan.visual_meshes` into a [`mesh::PackedMeshTris`] visibility stream
/// for [`Drawing::mesh_aovs`], appending each mesh's raw ID to `clips`.
pub(super) fn pack_visual_meshes_for_aovs(
    scene: &Scene,
    last_scene: Option<&Scene>,
    plan: &SequencePlan,
    sample: Option<&SimEnvFrameSample>,
    (world_at, before_world_at, span_flicks): (Time, Option<Time>, i64),
    size: (usize, usize),
    clips: &mut Vec<String>,
) -> mesh::PackedMeshTris {
    let mpfh = plan.metres_per_frame_height;
    let h = size.1;
    let time_s = world_at.seconds();
    let props_map = sample.map(|s| &s.prop_poses);
    let states = super::world::resolve_domain_states(plan, props_map, world_at, span_flicks, false);
    let evaluated: Vec<(usize, EvaluatedVisualMesh)> = plan
        .visual_meshes
        .iter()
        .enumerate()
        .filter_map(|(i, vm)| {
            Some((
                i,
                eval_visual_mesh(vm, states.get(&vm.raw_id), Some(time_s), mpfh, h)?,
            ))
        })
        .collect();
    if evaluated.is_empty() {
        return mesh::pack_gpu_tris_direct(scene, &[], size, last_scene, true);
    }
    let rests: Vec<Option<Vec<Vector>>> = evaluated
        .iter()
        .map(|(i, cur)| {
            let vm = &plan.visual_meshes[*i];
            let rest = eval_visual_mesh(vm, None, None, mpfh, h)?;
            (rest.points.len() == cur.points.len()).then_some(rest.points)
        })
        .collect();
    let earliers: Vec<Option<Vec<Vector>>> = match (last_scene, before_world_at) {
        (Some(_), Some(before_t)) => {
            let before_s = before_t.seconds();
            let prev_states =
                super::world::resolve_domain_states(plan, props_map, before_t, span_flicks, true);
            evaluated
                .iter()
                .map(|(i, cur)| {
                    let vm = &plan.visual_meshes[*i];
                    let prev =
                        eval_visual_mesh(vm, prev_states.get(&vm.raw_id), Some(before_s), mpfh, h)?;
                    (prev.points.len() == cur.points.len()).then_some(prev.points)
                })
                .collect()
        }
        _ => vec![None; evaluated.len()],
    };
    let surface_cols: Vec<Option<Vec<[f32; 3]>>> = evaluated
        .iter()
        .map(|(_, ev)| {
            let shader = ev.surface_shader.as_deref()?;
            super::surface::evaluate_mesh_surface_code(
                scene,
                ev.material,
                &ev.mesh,
                (&ev.points, &ev.normals),
                shader,
                time_s as f32,
                None,
            )
        })
        .collect();
    let mut clip_ids = Vec::with_capacity(evaluated.len());
    for (_, ev) in &evaluated {
        clip_ids.push(clips.len() as u32);
        clips.push(ev.raw_id.clone());
    }
    let specs: Vec<mesh::DirectPackSpec<'_>> = evaluated
        .iter()
        .enumerate()
        .map(|(k, (_, ev))| mesh::DirectPackSpec {
            mesh: &ev.mesh,
            space: &ev.space,
            points: &ev.points,
            normals: &ev.normals,
            rest_points: rests[k].as_deref(),
            surface_colors: surface_cols[k].as_deref(),
            later_points: earliers[k].as_deref().or(Some(&ev.points)),
            clip_mat: ev.material,
            clip_id: clip_ids[k],
        })
        .collect();
    mesh::pack_gpu_tris_direct(scene, &specs, size, last_scene, true)
}

/// Active Layer-E [`gauge_model::world::ObserverCut`] at `at` on a trackless sequence, plus the
/// resolved frozen Layer-P `world_at` and speed multiplier $dt_{\text{world}} / dt_{\text{out}}$.
pub(in crate::draw) fn resolve_world_time_and_cut(
    plan: &SequencePlan,
    at: Time,
) -> (Option<&gauge_model::world::ObserverCut>, Time, f64) {
    let active_cut = plan
        .tracks
        .is_empty()
        .then(|| {
            plan.output.as_ref().and_then(|g| {
                let out_flicks = at.flicks();
                g.cuts
                    .iter()
                    .filter(|c| c.contains_out_flicks(out_flicks))
                    .max_by_key(|c| c.layer)
            })
        })
        .flatten();
    if let Some(cut) = active_cut {
        let world_at = Time::from_flicks(cut.out_to_world_flicks(at.flicks()));
        let rate = if let Some(warp) = cut.warp.as_ref() {
            let local = Time::from_flicks(at.flicks().saturating_sub(cut.out_start_flicks).max(0));
            warp.rate_at(local)
        } else if cut.time_scale.is_finite() {
            cut.time_scale
        } else {
            1.0
        };
        (Some(cut), world_at, rate)
    } else {
        let world_at = plan
            .warp
            .as_ref()
            .map_or(at, |w| w.eval(at).max(Time::ZERO));
        let rate = plan.warp.as_ref().map_or(1.0, |w| w.rate_at(at));
        (None, world_at, rate)
    }
}

/// Express a compositor [`Scene`]'s camera and lights in `frame` (`MetricYUp` SI meters via the
/// exact involution $C = \operatorname{diag}(1, -1, -1)$ + `* mpfh`, or legacy Y-down frame
/// heights unchanged).
pub(in crate::draw) fn scene_at_in_frame(
    scene: &Scene,
    frame: gauge_model::world::SpatialFrame,
    mpfh: f64,
) -> (crate::SceneCamera, Vec<crate::SceneLight>) {
    let mut cam = scene.camera_in_frame_heights();
    let mut lights = scene.lights_in_frame_heights();
    if frame == gauge_model::world::SpatialFrame::MetricYUp {
        let m = safe_mpfh(mpfh);
        cam.eye = times(flip_yz(cam.eye), m);
        cam.right = flip_yz(cam.right);
        cam.down = flip_yz(cam.down);
        cam.forward = flip_yz(cam.forward);
        for light in &mut lights {
            match light {
                crate::SceneLight::Point { place, radius, .. } => {
                    *place = times(flip_yz(*place), m);
                    *radius *= m;
                }
                crate::SceneLight::Directional { way, .. } => {
                    *way = flip_yz(*way);
                }
                crate::SceneLight::Ambient { .. }
                | crate::SceneLight::Environment { .. }
                | crate::SceneLight::Sh { .. } => {}
            }
        }
    }
    (cam, lights)
}

/// Resolve Layer-P camera, active observer id, and lights for `scene_at`/`camera_at` on sequences
/// without an active legacy camera clip.
pub(in crate::draw) fn resolve_world_scene_at(
    plan: &SequencePlan,
    at: Time,
    size: (usize, usize),
) -> Option<(crate::SceneCamera, Option<String>, Vec<crate::SceneLight>)> {
    if plan.env_cache.is_none()
        && plan.world_lights.is_empty()
        && plan.visual_meshes.is_empty()
        && plan.visual_texts.is_empty()
    {
        return None;
    }
    let (active_cut, world_at, _) = resolve_world_time_and_cut(plan, at);
    let obs_id = active_cut.map_or("", |c| c.observer_id.as_str());
    let sampled = plan.env_cache.as_ref().and_then(|env_arc| {
        let mut cache = env_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.sample_camera_and_lighting(world_at, obs_id)
    });
    let (cam, default_lights, camera_clip) = match sampled {
        Some(snap) => {
            let clip_name = if !obs_id.is_empty() {
                Some(obs_id.to_owned())
            } else {
                snap.camera_name
            };
            (
                snap.cam,
                Some((snap.light_dir, snap.light_color, snap.ambient)),
                clip_name,
            )
        }
        None => {
            let fallback = MetricCam {
                pose: Se3::IDENTITY,
                prev_pose: Se3::IDENTITY,
                fov_y_deg: 50.0,
                camera_index: 0,
            };
            let clip_name = (!obs_id.is_empty()).then(|| obs_id.to_owned());
            (fallback, None, clip_name)
        }
    };
    let span_flicks = plan.rate.frame_duration().flicks().max(1);
    let states = super::world::resolve_domain_states(plan, None, world_at, span_flicks, false);
    let cam = super::world::apply_toric_camera(
        plan,
        cam,
        (world_at, span_flicks),
        size,
        &states,
        None,
        &[],
    );
    let mpfh = plan.metres_per_frame_height;
    let scene_cam = metric_camera_to_scene(cam, mpfh, size);
    let (mut lights, indirect) = super::world::lower_world_lights(
        &plan.world_lights,
        &plan.world_annotations,
        (world_at, span_flicks),
        None,
        mpfh,
        size.1,
    );
    if lights.is_empty()
        && let Some((light_dir, light_color, ambient)) = default_lights
    {
        lights.push(Light::Directional(
            super::world::directional_way_from_metric_to_light(light_dir),
            light_color,
            0.0,
            0.0,
        ));
        lights.push(Light::Ambient(ambient));
    }
    let scene = Scene::from_world_parts(
        scene_cam,
        lights,
        mesh::InTheWay::default(),
        HashMap::new(),
        indirect,
    );
    let (camera, scene_lights) = scene_at_in_frame(&scene, plan.frame, mpfh);
    Some((camera, camera_clip, scene_lights))
}

/// Rest bounding box of a Layer-P `VisualMesh` expressed in `plan.frame` units (`MetricYUp` SI
/// meters, or legacy Y-down frame heights).
pub(in crate::draw) fn visual_mesh_rest_box(
    plan: &SequencePlan,
    id: &str,
) -> Option<crate::MeshRest> {
    let vm = plan
        .visual_meshes
        .iter()
        .find(|vm| vm.raw_id == id || vm.id.as_str() == id)?;
    let mpfh = safe_mpfh(plan.metres_per_frame_height);
    let ev = eval_visual_mesh(vm, None, None, mpfh, 1)?;
    if ev.points.is_empty() {
        return None;
    }
    let is_metric = plan.frame == gauge_model::world::SpatialFrame::MetricYUp;
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for &p in &ev.points {
        // `eval_visual_mesh` with `h = 1` gives `p_fh = flip_yz(p_m) / mpfh`.
        let q = if is_metric {
            times(flip_yz(p), mpfh)
        } else {
            p
        };
        for axis in 0..3 {
            low[axis] = low[axis].min(q[axis]);
            high[axis] = high[axis].max(q[axis]);
        }
    }
    let height = (high[1] - low[1]).abs();
    Some(crate::MeshRest { low, high, height })
}

/// Render decomposed linear radiance images across `parts` for trackless Layer-P worlds
/// (`SimEnv` physics/volumes/transport + `VisualMesh`es + `LightDecl`s + shadows), using the
/// exact same active `OutputGraph` cut and metric frustum as `Drawing::mesh_aovs`.
pub(in crate::draw) fn render_world_radiance_images(
    plan: &SequencePlan,
    at: Time,
    size: (usize, usize),
    parts: &[mesh::indirect::LightPart],
    gpu: Option<&gauge_gpu::Gpu>,
) -> Option<Vec<Image>> {
    if plan.env_cache.is_none() && plan.visual_meshes.is_empty() {
        return None;
    }
    let (w, h) = size;
    if w == 0 || h == 0 {
        return Some(parts.iter().map(|_| spare::clear(w, h)).collect());
    }
    let (active_cut, world_at, _) = resolve_world_time_and_cut(plan, at);
    let obs_id = active_cut.map_or("", |c| c.observer_id.as_str());
    let hidden: std::collections::HashSet<&str> = plan
        .visual_meshes
        .iter()
        .map(|vm| vm.raw_id.as_str())
        .collect();
    let (sampled_env, transport) = match plan.env_cache.as_ref() {
        Some(env_arc) => {
            let mut cache = env_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sampled = cache.sample_frame_for_observer_excluding(world_at, obs_id, &hidden);
            let tr = sampled
                .as_ref()
                .and_then(|(_, cam)| cache.render_transport_radiance_at(world_at, *cam, size));
            (sampled, tr)
        }
        None => (None, None),
    };
    let raw_cam = sampled_env.as_ref().map_or(
        MetricCam {
            pose: Se3::IDENTITY,
            prev_pose: Se3::IDENTITY,
            fov_y_deg: 50.0,
            camera_index: 0,
        },
        |(_, c)| *c,
    );
    let mpfh = plan.metres_per_frame_height;
    let time_s = world_at.seconds();
    let span_flicks = plan.rate.frame_duration().flicks().max(1);
    let props_map = sampled_env.as_ref().map(|(s, _)| &s.prop_poses);
    let states = super::world::resolve_domain_states(plan, props_map, world_at, span_flicks, false);
    let evaluated: Vec<EvaluatedVisualMesh> = plan
        .visual_meshes
        .iter()
        .filter_map(|vm| eval_visual_mesh(vm, states.get(&vm.raw_id), Some(time_s), mpfh, h))
        .collect();
    let cam = super::world::apply_toric_camera(
        plan,
        raw_cam,
        (world_at, span_flicks),
        size,
        &states,
        props_map,
        &evaluated,
    );
    let env_layers = sampled_env.as_ref().map(|(sample, _)| {
        env_cache::render_sim_env_radiance_layers(
            sample,
            transport.as_ref(),
            cam,
            size,
            parts,
            mpfh,
            gpu,
        )
    });
    let mut scene = (!evaluated.is_empty()).then(|| {
        build_world_scene(
            plan,
            sampled_env.as_ref().map(|(s, _)| s),
            cam,
            (world_at, span_flicks),
            size,
            &evaluated,
            true,
        )
    });

    let mut env_iter = env_layers.map(Vec::into_iter);
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        if let Some(sc) = &mut scene {
            sc.indirect.part = *part;
        }
        let mut layers: Vec<Layer> = Vec::with_capacity(evaluated.len() + 1);
        if let Some(layer) = env_iter.as_mut().and_then(Iterator::next)
            && layer
                .depth
                .iter()
                .any(|&d| d.is_finite() && d < ENV_DEPTH_EMPTY * 0.5)
        {
            layers.push(layer);
        }
        if let Some(sc) = scene.as_ref() {
            for vm in &evaluated {
                let surf_colors = vm.surface_shader.as_deref().and_then(|shader| {
                    super::surface::evaluate_mesh_surface_code(
                        sc,
                        vm.material,
                        &vm.mesh,
                        (&vm.points, &vm.normals),
                        shader,
                        time_s as f32,
                        gpu,
                    )
                });
                let input = mesh::DirectMesh {
                    mesh: &vm.mesh,
                    space: &vm.space,
                    points: &vm.points,
                    normals: &vm.normals,
                    surface_colors: surf_colors.as_deref(),
                    later: None,
                    analytical_motion: None,
                    spread: None,
                };
                let (pic, depth, within, _) =
                    mesh::draw_direct(sc, input, size, mesh::Shade::Lit(&vm.id), None);
                layers.push(Layer {
                    picture: pic,
                    within,
                    depth,
                    opacity: vm.opacity,
                    blend: Blend::Normal,
                    clears: false,
                    hides: false,
                });
            }
        }
        let mut canvas = spare::clear(w, h);
        composite_by_depth(&mut canvas, &layers, false, None);
        out.push(canvas);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_geom::lie::Quat;

    #[test]
    fn metric_camera_and_visual_mesh_transform_preserve_metric_projection_and_depth() {
        let cam_pose = Se3::new(
            Quat::from_axis_angle([0.0, 1.0, 0.0], 0.35),
            [1.2, 2.4, -4.5],
        );
        let cam = MetricCam {
            pose: cam_pose,
            prev_pose: cam_pose,
            fov_y_deg: 55.0,
            camera_index: 0,
        };
        let mpfh = 2.5;
        let (w, h) = (320usize, 180usize);
        let sc = metric_camera_to_scene(cam, mpfh, (w, h));

        let mesh_pose = Se3::new(
            Quat::from_axis_angle([0.3, 0.8, -0.2], 0.7),
            [0.4, 1.1, 1.8],
        );
        let scale = [1.5, 0.75, 2.0];
        let xform = visual_mesh_world_transform(mesh_pose, scale, mpfh, h);

        // Local vertex in Metric Y-Up SI meters; Mesh stores `p_mesh = C * v_loc`.
        let v_loc = [0.3, -0.5, 0.8];
        let p_mesh = flip_yz(v_loc);
        let p_px = xform.apply(p_mesh);

        // Ground-truth Metric Y-Up world point: R_m * (scale * v_loc) + t_m.
        let v_scaled = [
            v_loc[0] * scale[0],
            v_loc[1] * scale[1],
            v_loc[2] * scale[2],
        ];
        let rot_v = mesh_pose.rot.rotate_vec(v_scaled);
        let p_m = [
            rot_v[0] + mesh_pose.trans[0],
            rot_v[1] + mesh_pose.trans[1],
            rot_v[2] + mesh_pose.trans[2],
        ];

        // Compare camera-frame coordinates (u, v, d) in SimEnv metric space vs compositor pixel space.
        let rel_m = minus(p_m, cam.pose.trans);
        let right_m = cam.pose.rot.rotate_vec([1.0, 0.0, 0.0]);
        let down_m = cam.pose.rot.rotate_vec([0.0, 1.0, 0.0]);
        let fwd_m = cam.pose.rot.rotate_vec([0.0, 0.0, 1.0]);
        let (um, vm, dm) = (dot(rel_m, right_m), dot(rel_m, down_m), dot(rel_m, fwd_m));

        let rel_px = minus(p_px, sc.eye);
        let (upx, vpx, dpx) = (
            dot(rel_px, sc.right),
            dot(rel_px, sc.down),
            dot(rel_px, sc.forward),
        );

        let s = h as f64 / mpfh;
        assert!(
            (upx - um * s).abs() < 1e-9,
            "u mismatch: {upx} vs {}",
            um * s
        );
        assert!(
            (vpx - vm * s).abs() < 1e-9,
            "v mismatch: {vpx} vs {}",
            vm * s
        );
        assert!(
            (dpx - dm * s).abs() < 1e-9,
            "depth_px must match SimEnv d_m * h / mpfh: {dpx} vs {}",
            dm * s
        );
    }

    #[test]
    fn video_screen_plane_matches_metric_corners_and_depth() {
        let cam_pose = Se3::new(
            Quat::from_basis([1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]),
            [0.0, 0.0, 3.0],
        );
        let cam = MetricCam {
            pose: cam_pose,
            prev_pose: cam_pose,
            fov_y_deg: 50.0,
            camera_index: 0,
        };
        let mpfh = 2.0;
        let (w, h) = (160usize, 96usize);
        let sc = metric_camera_to_scene(cam, mpfh, (w, h));
        let screen_pose = Se3::new(
            Quat::from_axis_angle([0.0, 1.0, 0.0], 0.4),
            [0.3, -0.2, 0.5],
        );
        let size_m = [1.6, 0.9];
        let (pw, ph) = (64.0, 36.0);
        let plane = Plane::from_metric_screen(screen_pose, size_m, (pw, ph), mpfh, h);
        let s = h as f64 / mpfh;

        // Top-left (u=0, v=0) corresponds to local Metric Y-Up (-W/2, +H/2, 0).
        let tl_m = add(
            screen_pose
                .rot
                .rotate_vec([-0.5 * size_m[0], 0.5 * size_m[1], 0.0]),
            screen_pose.trans,
        );
        let tl_expected_px = times(flip_yz(tl_m), s);
        let tl_plane_px = plane.point(0.0, 0.0);
        for axis in 0..3 {
            assert!(
                (tl_plane_px[axis] - tl_expected_px[axis]).abs() < 1e-9,
                "top-left corner axis {axis} mismatch: {} vs {}",
                tl_plane_px[axis],
                tl_expected_px[axis]
            );
        }
        // Bottom-right (u=pw, v=ph) corresponds to local Metric Y-Up (+W/2, -H/2, 0).
        let br_m = add(
            screen_pose
                .rot
                .rotate_vec([0.5 * size_m[0], -0.5 * size_m[1], 0.0]),
            screen_pose.trans,
        );
        let br_expected_px = times(flip_yz(br_m), s);
        let br_plane_px = plane.point(pw, ph);
        for axis in 0..3 {
            assert!(
                (br_plane_px[axis] - br_expected_px[axis]).abs() < 1e-9,
                "bottom-right corner axis {axis} mismatch: {} vs {}",
                br_plane_px[axis],
                br_expected_px[axis]
            );
        }
        // Camera depth of screen center matches Metric distance * h / mpfh.
        let center_d_px = dot(minus(plane.middle, sc.eye), sc.forward);
        let expected_d_px = (3.0 - 0.5) * s;
        assert!(
            (center_d_px - expected_d_px).abs() < 1e-9,
            "screen center depth mismatch: {center_d_px} vs {expected_d_px}"
        );
    }
}
