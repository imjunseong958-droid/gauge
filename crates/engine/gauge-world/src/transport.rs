//! Layer 1 (`ZeroModel`) Unified Radiative Transport for `gauge-world` and `gauge-compose`:
//! - **Cook–Torrance GGX + Turquin Multi-Scattering PBR** matching Cinema 3D (`three_d.rs` /
//!   `depth.wgsl`) with deterministic BVH hard/soft shadows (`TriangleBvh::cone_visibility_ignoring`).
//! - **Single-Shot 3D Split Radiance Cascades Diffuse GI** ([`SplitRadianceCascades3D`]).
//! - **Path tracing** of what those approximate ([`GiSceneRef::gathered_by_paths`]), slow and
//!   without their bias: the reference a render model learns to make of them.
//! - **1–2 Bounce Specular Reflection & Fresnel/Snell Transmission** (`ior`, `transmission`).
//! - **3D Mesh Subsurface Scattering** via `gauge_sim::accel::solve_mesh_sss` (automatically
//!   accelerated by `GEODE 0006` when installed).

mod paths;
mod rc_gi;
mod secondary;

pub use paths::Lobe;
pub use rc_gi::SplitRadianceCascades3D;

use gauge_geom::bvh::TriangleBvh;
use gauge_geom::lie::Se3;
use rayon::prelude::*;
use secondary::{
    compute_scene_mesh_sss, sample_sss_triangle, trace_indirect_specular_and_transmission,
    SurfaceHitRay,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Geometry and material view shared by Split Radiance Cascades GI and secondary ray tracers.
pub struct GiSceneRef<'a> {
    pub bvh: &'a TriangleBvh,
    pub tri_normals: &'a [[f64; 3]],
    pub tri_materials: &'a [SurfaceMaterial],
    pub ground_y: f64,
    pub light_env: DirectLightEnv,
    pub enable_shadows: bool,
    /// What lights the triangles in place of `light_env`, where that is more than one key light
    /// and a sky.
    pub lighting: Option<&'a dyn SceneLighting>,
}

/// How a scene with lights of its own lights the surfaces that rays through it meet.
pub trait SceneLighting: Sync {
    /// The light that leaves triangle `tri` at `p`, which faces `n`, toward `view`: what it gives
    /// off and what comes straight from a light, none that another surface sent it.
    fn leaving(&self, tri: u32, p: [f64; 3], n: [f64; 3], view: [f64; 3]) -> [f32; 3];
    /// The light from the way `dir`, where nothing is in it.
    fn afar(&self, dir: [f64; 3]) -> [f32; 3];
    /// The cosine-weighted mean of [`Self::afar`] over what a surface facing `n` sees.
    fn all_around(&self, n: [f64; 3]) -> [f32; 3];
}

impl GiSceneRef<'_> {
    fn direct_light(
        &self,
        p: [f64; 3],
        n: [f64; 3],
        view: [f64; 3],
        mat: &SurfaceMaterial,
        tri: Option<u32>,
    ) -> [f32; 3] {
        if let (Some(lighting), Some(tri)) = (self.lighting, tri) {
            return lighting.leaving(tri, p, n, view);
        }
        let to_light = self.light_env.light_dir;
        let shadow = if !self.enable_shadows {
            1.0
        } else if to_light[1] < 0.0 {
            0.0
        } else {
            self.bvh
                .cone_visibility_ignoring(p, n, n, to_light, 0.0, 1, 1e-4, tri) as f32
        };
        shade_direct_pbr_only(
            n,
            view,
            mat,
            to_light,
            self.light_env.light_radiance,
            shadow,
        )
    }

    fn sky(&self, dir: [f64; 3]) -> [f32; 3] {
        match self.lighting {
            Some(lighting) => lighting.afar(dir),
            None => eval_sky_env(dir, &self.light_env),
        }
    }

    fn ambient(&self, n: [f64; 3]) -> [f32; 3] {
        match self.lighting {
            Some(lighting) => lighting.all_around(n),
            None => self.light_env.ambient(n),
        }
    }
}

impl SplitRadianceCascades3D {
    /// The light a surface at `p` of `roughness`, facing `n`, gathers in its glossy lobe toward
    /// `view`: from the probes where it is rough, along a mirrored ray of `scene` where smooth.
    pub fn reflected_in(
        &self,
        scene: &GiSceneRef<'_>,
        p: [f64; 3],
        n: [f64; 3],
        view: [f64; 3],
        roughness: f32,
    ) -> [f32; 3] {
        let in_dir = [-view[0], -view[1], -view[2]];
        secondary::reflected_radiance(scene, Some(self), (p, n, in_dir), roughness, 0.0, None, 1)
    }
}

/// What a ray meets first.
struct Met {
    p: [f64; 3],
    /// Toward where the ray came from.
    n: [f64; 3],
    mat: SurfaceMaterial,
    /// `None` of the ground.
    tri: Option<u32>,
}

/// What of `scene` the ray from `orig` along `dir` meets first, `ignore_tri` aside.
fn first_met(
    scene: &GiSceneRef<'_>,
    orig: [f64; 3],
    dir: [f64; 3],
    ignore_tri: Option<u32>,
) -> Option<Met> {
    let mut best_t = f64::INFINITY;
    let mut met = None;
    if let Some(hit) = scene.bvh.first_hit(orig, dir, 1e-4, 1e5)
        && Some(hit.tri_index) != ignore_tri
    {
        best_t = hit.t;
        let ti = hit.tri_index as usize;
        let n = scene.tri_normals[ti];
        met = Some(Met {
            p: add3(orig, mul3(dir, best_t)),
            n: if dot3(n, dir) > 0.0 { mul3(n, -1.0) } else { n },
            mat: scene.tri_materials[ti],
            tri: Some(hit.tri_index),
        });
    }
    if scene.ground_y.is_finite() && dir[1].abs() > 1e-9 {
        let t_g = (scene.ground_y - orig[1]) / dir[1];
        if t_g > 1e-4 && t_g < best_t {
            let p = add3(orig, mul3(dir, t_g));
            let mut mat = SurfaceMaterial::from_albedo(ground_albedo_at(p));
            mat.roughness = 0.78;
            met = Some(Met {
                p,
                n: [0.0, if dir[1] < 0.0 { 1.0 } else { -1.0 }, 0.0],
                mat,
                tri: None,
            });
        }
    }
    met
}

/// Indirect light at a place, `otherwise` where nothing is known of it.
pub(super) trait GiIrradianceLookup: Sync {
    fn lookup_irradiance(&self, p: [f64; 3], n: [f64; 3], otherwise: [f32; 3]) -> [f32; 3];
    fn lookup_glossy_ggx(
        &self,
        p: [f64; 3],
        n: [f64; 3],
        view: [f64; 3],
        roughness: f32,
        otherwise: [f32; 3],
    ) -> [f32; 3];
}

/// Physically-based optical surface material shared across `SimEnv` CPU/GPU AOV rendering,
/// 3D Split Radiance Cascades GI, specular/transmission rays, and 3D Mesh SSS.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceMaterial {
    /// Linear Rec.709 base reflectance / transmission tint (`[0, 1]^3`).
    pub albedo: [f32; 3],
    /// GGX microfacet perceptual roughness (`[0.04, 1.0]`).
    #[serde(default = "default_roughness")]
    pub roughness: f32,
    /// Metallic blend factor (`0.0` dielectric, `1.0` conductor).
    #[serde(default)]
    pub metallic: f32,
    /// Dielectric transmission weight (`0.0` opaque, `1.0` transmissive glass/water).
    #[serde(default)]
    pub transmission: f32,
    /// Index of refraction (default `1.5`, dielectric $F_0 \approx 0.04$).
    #[serde(default = "default_ior")]
    pub ior: f32,
    /// Per-channel RGB subsurface scattering mean free path $\ell_{\text{mfp}}$ in metres.
    /// Zero disables SSS on this surface.
    #[serde(default)]
    pub sss_mfp: [f32; 3],
}

fn default_roughness() -> f32 {
    0.45
}

fn default_ior() -> f32 {
    1.5
}

impl Default for SurfaceMaterial {
    fn default() -> Self {
        Self::from_albedo([0.6, 0.6, 0.6])
    }
}

impl SurfaceMaterial {
    #[inline]
    pub const fn from_albedo(albedo: [f32; 3]) -> Self {
        Self {
            albedo,
            roughness: 0.45,
            metallic: 0.0,
            transmission: 0.0,
            ior: 1.5,
            sss_mfp: [0.0; 3],
        }
    }

    #[inline]
    pub fn dielectric_f0(&self) -> f32 {
        let ior = self.ior.clamp(1.0, 3.0);
        let r = (ior - 1.0) / (ior + 1.0);
        r * r
    }

    #[inline]
    pub fn has_sss(&self) -> bool {
        self.sss_mfp[0] > 1e-5 || self.sss_mfp[1] > 1e-5 || self.sss_mfp[2] > 1e-5
    }
}

/// Declarative Layer-1 light-transport controls for [`crate::env::EnvSpec`] and
/// [`render_scene_transport_aovs`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransportConfig {
    /// Enable deterministic BVH shadows on direct lighting.
    #[serde(default = "default_true")]
    pub enable_shadows: bool,
    /// Deterministic Vogel-spiral cone shadow rays (`1` = crisp hard shadow, `4..=16` = soft penumbra).
    #[serde(default = "default_shadow_rays")]
    pub soft_shadow_rays: usize,
    /// Angular half-angle radius of the key light in radians (used when `soft_shadow_rays > 1`).
    #[serde(default = "default_light_radius_rad")]
    pub light_angular_radius_rad: f32,
    /// Enable single-shot 3D Split Radiance Cascades diffuse global illumination.
    #[serde(default = "default_true")]
    pub enable_split_rc_gi: bool,
    /// World-space level-0 probe spacing in metres for Split Radiance Cascades GI.
    #[serde(default = "default_gi_cell_size")]
    pub gi_cell_size: f32,
    /// Diffuse GI bounce count (`1` or `2`).
    #[serde(default = "default_gi_bounces")]
    pub gi_bounces: u8,
    /// Enable 1–2 bounce glossy specular reflections and Fresnel/Snell transmission.
    #[serde(default = "default_true")]
    pub enable_indirect_specular: bool,
    /// Maximum reflection/refraction recursion depth (`0..=2`).
    #[serde(default = "default_spec_bounces")]
    pub max_specular_bounces: u8,
    /// Enable 3D Mesh Screened-Poisson Subsurface Scattering for materials with `sss_mfp > 0`.
    #[serde(default = "default_true")]
    pub enable_sss: bool,
    /// Enable 3D Volumetric RC-DSA multi-scattering for coupled fluid smoke/fire volumes.
    #[serde(default = "default_true")]
    pub enable_multi_scatter_volume: bool,
    /// Emit decomposed Stream A radiance passes (`indirect_diffuse`, `indirect_specular`,
    /// `volume_radiance`, `sss_radiance`) on [`crate::env::CameraAovFrame`].
    #[serde(default = "default_true")]
    pub emit_decomposed_aovs: bool,
}

fn default_true() -> bool {
    true
}
fn default_shadow_rays() -> usize {
    1
}
fn default_light_radius_rad() -> f32 {
    0.018
}
fn default_gi_cell_size() -> f32 {
    0.35
}
fn default_gi_bounces() -> u8 {
    2
}
fn default_spec_bounces() -> u8 {
    2
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            enable_shadows: true,
            soft_shadow_rays: 1,
            light_angular_radius_rad: 0.018,
            enable_split_rc_gi: true,
            gi_cell_size: 0.35,
            gi_bounces: 2,
            enable_indirect_specular: true,
            max_specular_bounces: 2,
            enable_sss: true,
            enable_multi_scatter_volume: true,
            emit_decomposed_aovs: true,
        }
    }
}

/// Direct directional key light + physical hemisphere sky/ground ambient environment.
#[derive(Clone, Copy, Debug)]
pub struct DirectLightEnv {
    /// Unit vector pointing *toward* the key light.
    pub light_dir: [f64; 3],
    /// Linear Rec.709 key light radiance.
    pub light_radiance: [f32; 3],
    /// Upper-hemisphere sky fill radiance.
    pub sky_ambient: [f32; 3],
    /// Lower-hemisphere ground fill radiance.
    pub ground_ambient: [f32; 3],
}

impl DirectLightEnv {
    pub fn from_key_and_ambient(
        light_dir: [f64; 3],
        light_radiance: [f32; 3],
        ambient: [f32; 3],
    ) -> Self {
        Self {
            light_dir: normalize_or(light_dir, [0.0, 1.0, 0.0]),
            light_radiance,
            sky_ambient: ambient,
            ground_ambient: [ambient[0] * 0.35, ambient[1] * 0.35, ambient[2] * 0.35],
        }
    }

    /// The sky and ground fill a surface facing `n` sees.
    fn ambient(&self, n: [f64; 3]) -> [f32; 3] {
        let up = (0.5 * n[1] + 0.5).clamp(0.0, 1.0) as f32;
        [0, 1, 2].map(|c| self.ground_ambient[c] * (1.0 - up) + self.sky_ambient[c] * up)
    }
}

/// Analytical Karis/Lazarov split-sum directional albedo `(scale, bias)` for GGX microfacets,
/// matching `gauge-compose/src/draw/three_d.rs::env_brdf_approx` and `gauge-gpu/src/depth.wgsl`.
#[inline]
pub fn env_brdf_approx(roughness: f32, n_dot_v: f32) -> [f32; 2] {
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

/// Evaluate ONLY the direct shadowed Cook–Torrance GGX + Turquin multi-scattering contribution
/// (returns `(diffuse_rgb, specular_rgb)` separated so SSS can diffuse the diffuse term cleanly).
#[inline]
pub fn shade_direct_pbr_split(
    n: [f64; 3],
    v: [f64; 3],
    mat: &SurfaceMaterial,
    light_dir: [f64; 3],
    light_radiance: [f32; 3],
    shadow_vis: f32,
) -> ([f32; 3], [f32; 3]) {
    let n_dot_l = dot3(n, light_dir) as f32;
    if n_dot_l <= 1e-4 || shadow_vis <= 1e-6 {
        return ([0.0; 3], [0.0; 3]);
    }
    let n_dot_v = (dot3(n, v) as f32).max(1e-4);
    let rough = mat.roughness.clamp(0.04, 1.0);
    let alpha = rough * rough;
    let a2 = alpha * alpha;
    let metallic = mat.metallic.clamp(0.0, 1.0);
    let trans = mat.transmission.clamp(0.0, 1.0);
    let f0_d = mat.dielectric_f0();
    let f0 = [0, 1, 2].map(|c| f0_d * (1.0 - metallic) + mat.albedo[c] * metallic);
    let diff_albedo = [0, 1, 2].map(|c| mat.albedo[c] * (1.0 - metallic) * (1.0 - trans));

    // Turquin multi-scattering energy compensation factor matching `three_d.rs` / `depth.wgsl`.
    let brdf = env_brdf_approx(rough, n_dot_v);
    let e_ss = (brdf[0] + brdf[1]).clamp(1e-4, 1.0);
    let ms_coeff = (1.0 - e_ss) / e_ss;
    let f_ms = [0, 1, 2].map(|c| 1.0 + f0[c] * ms_coeff);

    let h = normalize_or(add3(v, light_dir), n);
    let n_dot_h = (dot3(n, h) as f32).max(0.0);
    let v_dot_h = (dot3(v, h) as f32).max(0.0);
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let d_pi = a2 / (denom * denom).max(1e-7);
    let ggx_v = n_dot_l * (n_dot_v * n_dot_v * (1.0 - a2) + a2).sqrt();
    let ggx_l = n_dot_v * (n_dot_l * n_dot_l * (1.0 - a2) + a2).sqrt();
    let vis = 0.5 / (ggx_v + ggx_l).max(1e-5);
    let om = 1.0 - v_dot_h;
    let f_pow = om * om * om * om * om;
    let spec_factor = d_pi * vis;
    let scale = n_dot_l * shadow_vis;

    let mut diff_out = [0.0f32; 3];
    let mut spec_out = [0.0f32; 3];
    for c in 0..3 {
        let fresnel = f0[c] + (1.0 - f0[c]) * f_pow;
        spec_out[c] = spec_factor * fresnel * f_ms[c] * light_radiance[c] * scale;
        diff_out[c] = diff_albedo[c] * (1.0 - fresnel).max(0.0) * light_radiance[c] * scale;
    }
    (diff_out, spec_out)
}

/// Evaluate direct Cook–Torrance GGX + Turquin multi-scattering radiance (sum of diffuse + specular).
#[inline]
pub fn shade_direct_pbr_only(
    n: [f64; 3],
    v: [f64; 3],
    mat: &SurfaceMaterial,
    light_dir: [f64; 3],
    light_radiance: [f32; 3],
    shadow_vis: f32,
) -> [f32; 3] {
    let (d, s) = shade_direct_pbr_split(n, v, mat, light_dir, light_radiance, shadow_vis);
    [d[0] + s[0], d[1] + s[1], d[2] + s[2]]
}

/// Unified Cook–Torrance GGX + Turquin PBR shader with optional hemisphere ambient fill, shared
/// across CPU `SimEnv` and GPU visibility-buffer shading (`gauge-compose::sim_gpu::aov`).
#[inline]
pub fn shade_direct_pbr(
    n: [f64; 3],
    v: [f64; 3],
    mat: &SurfaceMaterial,
    env: &DirectLightEnv,
    shadow_vis: f32,
    include_ambient: bool,
) -> [f32; 3] {
    let mut out = shade_direct_pbr_only(n, v, mat, env.light_dir, env.light_radiance, shadow_vis);
    if include_ambient {
        let up = (0.5 * n[1] + 0.5).clamp(0.0, 1.0) as f32;
        let n_dot_v = (dot3(n, v) as f32).max(1e-4);
        let rough = mat.roughness.clamp(0.04, 1.0);
        let metallic = mat.metallic.clamp(0.0, 1.0);
        let trans = mat.transmission.clamp(0.0, 1.0);
        let f0_d = mat.dielectric_f0();
        let brdf = env_brdf_approx(rough, n_dot_v);
        for c in 0..3 {
            let hemi = env.ground_ambient[c] * (1.0 - up) + env.sky_ambient[c] * up;
            let f0 = f0_d * (1.0 - metallic) + mat.albedo[c] * metallic;
            let spec_env = (f0 * brdf[0] + brdf[1]).clamp(0.0, 1.0);
            let diff = mat.albedo[c] * (1.0 - metallic) * (1.0 - trans) * (1.0 - spec_env);
            out[c] += (diff + spec_env) * hemi;
        }
    }
    out
}

/// Procedural horizon-to-zenith linear sky/ground environment radiance.
#[inline]
pub fn eval_sky_env(dir: [f64; 3], env: &DirectLightEnv) -> [f32; 3] {
    let u = (0.5 * dir[1] + 0.5).clamp(0.0, 1.0) as f32;
    [
        env.ground_ambient[0] * (1.0 - u) + env.sky_ambient[0] * u,
        env.ground_ambient[1] * (1.0 - u) + env.sky_ambient[1] * u,
        env.ground_ambient[2] * (1.0 - u) + env.sky_ambient[2] * u,
    ]
}

/// Procedural checkerboard ground albedo matching `SimEnv` and `gauge-compose::sim_gpu::aov`.
#[inline]
pub fn ground_albedo_at(p_world: [f64; 3]) -> [f32; 3] {
    let chk = ((p_world[0].floor() as i64) + (p_world[2].floor() as i64)) & 1;
    if chk == 0 {
        [0.32, 0.34, 0.37]
    } else {
        [0.24, 0.26, 0.29]
    }
}

/// Complete scene + camera input for [`render_scene_transport_aovs`].
pub struct SceneTransportInput<'a> {
    pub width: u32,
    pub height: u32,
    pub fov_y_deg: f64,
    pub pose: Se3,
    pub prev_pose: Se3,
    pub bvh: &'a TriangleBvh,
    pub positions: &'a [[f64; 3]],
    pub prev_positions: &'a [[f64; 3]],
    pub rest_positions: &'a [[f64; 3]],
    pub triangles: &'a [[u32; 3]],
    pub tri_normals: &'a [[f64; 3]],
    pub tri_materials: &'a [SurfaceMaterial],
    pub tri_entity_ids: &'a [u32],
    pub ground_y: f64,
    pub light_env: DirectLightEnv,
    pub config: TransportConfig,
}

/// Pixel-aligned linear radiance, geometric AOVs, and decomposed Stream A transport buffers.
#[derive(Clone, Debug)]
pub struct SceneTransportOutput {
    pub rgb: Vec<f32>,
    pub direct_rgb: Vec<f32>,
    pub depth: Vec<f32>,
    pub normals_cam: Vec<f32>,
    pub motion_bwd: Vec<f32>,
    pub world_xyz: Vec<f32>,
    pub canonical_xyz: Vec<f32>,
    pub entity_id: Vec<u32>,
    pub albedo: Vec<f32>,
    pub pbr: Vec<f32>,
    pub indirect_diffuse: Vec<f32>,
    pub indirect_specular: Vec<f32>,
    pub sss_radiance: Vec<f32>,
}

#[derive(Clone, Copy)]
struct PrimaryHit {
    tri_index: Option<u32>,
    bary: [f64; 3],
    p_world: [f64; 3],
    n_world: [f64; 3],
    dir_world: [f64; 3],
    mat: SurfaceMaterial,
}

#[derive(Clone, Copy)]
struct PrimaryPixel {
    hit: Option<PrimaryHit>,
    depth: f32,
    normal_cam: [f32; 3],
    motion_bwd: [f32; 2],
    world_xyz: [f32; 3],
    canonical_xyz: [f32; 3],
    entity_id: u32,
}

#[derive(Clone, Copy)]
struct ShadedPixel {
    beauty: [f32; 3],
    direct: [f32; 3],
    albedo: [f32; 3],
    pbr: [f32; 4],
    indirect_diffuse: [f32; 3],
    indirect_specular: [f32; 3],
    sss_radiance: [f32; 3],
}

/// Execute unified Layer-1 transport (Primary BVH visibility + Cook–Torrance GGX PBR + BVH
/// shadows + Single-Shot 3D Split RC Diffuse GI + 1–2 bounce Specular/Transmission + 3D Mesh SSS).
pub fn render_scene_transport_aovs(input: &SceneTransportInput<'_>) -> SceneTransportOutput {
    let w = input.width.max(1);
    let h = input.height.max(1);
    let n_px = (w as usize) * (h as usize);
    let pose = input.pose;
    let pose_inv = pose.inverse();
    let prev_inv = input.prev_pose.inverse();
    let fov_rad = input.fov_y_deg.clamp(5.0, 160.0).to_radians();
    let fy = 0.5 * (h as f64) / (0.5 * fov_rad).tan();
    let fx = fy;
    let cx = 0.5 * (w as f64);
    let cy = 0.5 * (h as f64);

    // 1. Primary visibility pass in Rayon parallel across scanlines.
    let mut depth = vec![f32::INFINITY; n_px];
    let mut normals_cam = vec![f32::NAN; n_px * 3];
    let mut motion_bwd = vec![f32::NAN; n_px * 2];
    let mut world_xyz = vec![f32::NAN; n_px * 3];
    let mut canonical_xyz = vec![f32::NAN; n_px * 3];
    let mut entity_id = vec![0u32; n_px];

    let rows: Vec<Vec<PrimaryPixel>> = (0..h as usize)
        .into_par_iter()
        .map(|py| {
            let mut row = Vec::with_capacity(w as usize);
            for px in 0..w as usize {
                let u = (px as f64 + 0.5 - cx) / fx;
                let v = (py as f64 + 0.5 - cy) / fy;
                let dir_cam = normalize_or([u, v, 1.0], [0.0, 0.0, 1.0]);
                let dir_world = pose.rot.rotate_vec(dir_cam);
                let orig = pose.trans;

                let mut best_t = f64::INFINITY;
                let mut hit_n = [0.0, 1.0, 0.0];
                let mut hit_mat = SurfaceMaterial::default();
                let mut hit_id = 0u32;
                let mut hit_tri: Option<u32> = None;
                let mut hit_bary = [0.0; 3];
                let mut hit_prev = [0.0; 3];
                let mut hit_canon = [0.0; 3];

                if let Some(hit) = input.bvh.first_hit(orig, dir_world, 1e-4, 1e5) {
                    best_t = hit.t;
                    let ti = hit.tri_index as usize;
                    let tri = input.triangles[ti];
                    let [b0, b1, b2] = hit.bary;
                    hit_bary = hit.bary;
                    let pp0 = input.prev_positions[tri[0] as usize];
                    let pp1 = input.prev_positions[tri[1] as usize];
                    let pp2 = input.prev_positions[tri[2] as usize];
                    hit_prev = [
                        b0 * pp0[0] + b1 * pp1[0] + b2 * pp2[0],
                        b0 * pp0[1] + b1 * pp1[1] + b2 * pp2[1],
                        b0 * pp0[2] + b1 * pp1[2] + b2 * pp2[2],
                    ];
                    let rp0 = input.rest_positions[tri[0] as usize];
                    let rp1 = input.rest_positions[tri[1] as usize];
                    let rp2 = input.rest_positions[tri[2] as usize];
                    hit_canon = [
                        b0 * rp0[0] + b1 * rp1[0] + b2 * rp2[0],
                        b0 * rp0[1] + b1 * rp1[1] + b2 * rp2[1],
                        b0 * rp0[2] + b1 * rp1[2] + b2 * rp2[2],
                    ];
                    let mut nw = input.tri_normals[ti];
                    if dot3(nw, dir_world) > 0.0 {
                        nw = [-nw[0], -nw[1], -nw[2]];
                    }
                    hit_n = nw;
                    hit_mat = input.tri_materials[ti];
                    hit_id = input.tri_entity_ids[ti];
                    hit_tri = Some(hit.tri_index);
                }

                if input.ground_y.is_finite() && dir_world[1].abs() > 1e-9 {
                    let t_g = (input.ground_y - orig[1]) / dir_world[1];
                    if t_g > 1e-4 && t_g < best_t {
                        best_t = t_g;
                        let pg = add3(orig, mul3(dir_world, t_g));
                        hit_prev = pg;
                        hit_canon = pg;
                        hit_n = if dir_world[1] < 0.0 {
                            [0.0, 1.0, 0.0]
                        } else {
                            [0.0, -1.0, 0.0]
                        };
                        hit_mat = SurfaceMaterial::from_albedo(ground_albedo_at(pg));
                        hit_mat.roughness = 0.78;
                        hit_id = 1;
                        hit_tri = None;
                    }
                }

                if hit_id != 0 {
                    let p_world = add3(orig, mul3(dir_world, best_t));
                    let p_cam = pose_inv.apply_point(p_world);
                    let n_cam =
                        normalize_or(pose.rot.inverse().rotate_vec(hit_n), [0.0, 0.0, -1.0]);
                    let p_prev_cam = prev_inv.apply_point(hit_prev);
                    let flow = if p_prev_cam[2] > 1e-4 {
                        [
                            (cx + fx * (p_prev_cam[0] / p_prev_cam[2]) - (px as f64 + 0.5)) as f32,
                            (cy + fy * (p_prev_cam[1] / p_prev_cam[2]) - (py as f64 + 0.5)) as f32,
                        ]
                    } else {
                        [0.0, 0.0]
                    };
                    row.push(PrimaryPixel {
                        hit: Some(PrimaryHit {
                            tri_index: hit_tri,
                            bary: hit_bary,
                            p_world,
                            n_world: hit_n,
                            dir_world,
                            mat: hit_mat,
                        }),
                        depth: p_cam[2].max(0.0) as f32,
                        normal_cam: [n_cam[0] as f32, n_cam[1] as f32, n_cam[2] as f32],
                        motion_bwd: flow,
                        world_xyz: [p_world[0] as f32, p_world[1] as f32, p_world[2] as f32],
                        canonical_xyz: [
                            hit_canon[0] as f32,
                            hit_canon[1] as f32,
                            hit_canon[2] as f32,
                        ],
                        entity_id: hit_id,
                    });
                } else {
                    row.push(PrimaryPixel {
                        hit: None,
                        depth: f32::INFINITY,
                        normal_cam: [f32::NAN; 3],
                        motion_bwd: [f32::NAN; 2],
                        world_xyz: [f32::NAN; 3],
                        canonical_xyz: [f32::NAN; 3],
                        entity_id: 0,
                    });
                }
            }
            row
        })
        .collect();

    let mut hits: Vec<Option<PrimaryHit>> = Vec::with_capacity(n_px);
    let mut visible_points: Vec<([f64; 3], [f64; 3])> = Vec::new();
    for (py, row) in rows.into_iter().enumerate() {
        for (px, p) in row.into_iter().enumerate() {
            let idx = py * (w as usize) + px;
            depth[idx] = p.depth;
            entity_id[idx] = p.entity_id;
            for c in 0..3 {
                normals_cam[3 * idx + c] = p.normal_cam[c];
                world_xyz[3 * idx + c] = p.world_xyz[c];
                canonical_xyz[3 * idx + c] = p.canonical_xyz[c];
            }
            motion_bwd[2 * idx] = p.motion_bwd[0];
            motion_bwd[2 * idx + 1] = p.motion_bwd[1];
            if let Some(hit) = p.hit {
                visible_points.push((hit.p_world, hit.n_world));
            }
            hits.push(p.hit);
        }
    }

    // 2. Single-Shot 3D Split Radiance Cascades Diffuse GI.
    let gi_scene = GiSceneRef {
        bvh: input.bvh,
        tri_normals: input.tri_normals,
        tri_materials: input.tri_materials,
        ground_y: input.ground_y,
        light_env: input.light_env,
        enable_shadows: input.config.enable_shadows,
        lighting: None,
    };
    let gi_cache = input.config.enable_split_rc_gi.then(|| {
        SplitRadianceCascades3D::build(
            &gi_scene,
            &visible_points,
            f64::from(input.config.gi_cell_size),
            input.config.gi_bounces,
        )
    });

    // 3. 3D Mesh Screened-Poisson Subsurface Scattering (GEODE 0006 accelerated when active).
    let gi_lookup: Option<&dyn GiIrradianceLookup> =
        gi_cache.as_ref().map(|g| g as &dyn GiIrradianceLookup);
    let sss_vertex_rad = if input.config.enable_sss {
        compute_scene_mesh_sss(input, gi_lookup)
    } else {
        HashMap::new()
    };

    // 4. Final pixel shading: Direct Cook-Torrance GGX + BVH Shadows + Split RC GI + 1-2 Bounce
    //    Specular/Transmission + 3D Mesh SSS, keeping decomposed passes exact.
    let shaded: Vec<ShadedPixel> = (0..n_px)
        .into_par_iter()
        .map(|idx| {
            let py = idx / (w as usize);
            let Some(hit) = hits[idx] else {
                let sky_t = (py as f32 / h as f32).clamp(0.0, 1.0);
                let sky = [
                    0.08 + 0.07 * sky_t,
                    0.11 + 0.08 * sky_t,
                    0.16 + 0.10 * sky_t,
                ];
                return ShadedPixel {
                    beauty: sky,
                    direct: sky,
                    albedo: [0.0; 3],
                    pbr: [f32::NAN; 4],
                    indirect_diffuse: [0.0; 3],
                    indirect_specular: [0.0; 3],
                    sss_radiance: [0.0; 3],
                };
            };

            let view = [-hit.dir_world[0], -hit.dir_world[1], -hit.dir_world[2]];
            let shadow = eval_shadow_visibility(
                input.bvh,
                hit.p_world,
                hit.n_world,
                input.light_env.light_dir,
                hit.tri_index,
                &input.config,
            );

            let (dir_diff, dir_spec) = shade_direct_pbr_split(
                hit.n_world,
                view,
                &hit.mat,
                input.light_env.light_dir,
                input.light_env.light_radiance,
                shadow,
            );

            let diff_weight = (1.0 - hit.mat.metallic) * (1.0 - hit.mat.transmission);
            let ind_diff = if let Some(ref gi) = gi_cache {
                let irrad = gi.sample_irradiance(hit.p_world, hit.n_world, &input.light_env);
                [0, 1, 2].map(|c| diff_weight * hit.mat.albedo[c] * irrad[c])
            } else {
                let up = (0.5 * hit.n_world[1] + 0.5).clamp(0.0, 1.0) as f32;
                [0, 1, 2].map(|c| {
                    let amb = input.light_env.ground_ambient[c] * (1.0 - up)
                        + input.light_env.sky_ambient[c] * up;
                    diff_weight * hit.mat.albedo[c] * amb
                })
            };

            let ind_spec =
                if input.config.enable_indirect_specular && input.config.max_specular_bounces > 0 {
                    trace_indirect_specular_and_transmission(
                        &gi_scene,
                        gi_lookup,
                        SurfaceHitRay {
                            p: hit.p_world,
                            n: hit.n_world,
                            in_dir: hit.dir_world,
                            mat: hit.mat,
                            ignore_tri: hit.tri_index,
                        },
                        input.config.max_specular_bounces,
                    )
                } else {
                    [0.0; 3]
                };

            let (beauty, direct, out_ind_diff, out_sss) = if hit.mat.has_sss()
                && let Some(ti) = hit.tri_index
                && let Some(sss_rgb) =
                    sample_sss_triangle(&sss_vertex_rad, input.triangles[ti as usize], hit.bary)
            {
                let total = [0, 1, 2].map(|c| dir_spec[c] + sss_rgb[c] + ind_spec[c]);
                (total, dir_spec, [0.0; 3], sss_rgb)
            } else {
                let dir_tot = [0, 1, 2].map(|c| dir_diff[c] + dir_spec[c]);
                let total = [0, 1, 2].map(|c| dir_tot[c] + ind_diff[c] + ind_spec[c]);
                (total, dir_tot, ind_diff, [0.0; 3])
            };

            ShadedPixel {
                beauty,
                direct,
                albedo: hit.mat.albedo,
                pbr: [
                    hit.mat.roughness.clamp(0.0, 1.0),
                    hit.mat.metallic.clamp(0.0, 1.0),
                    shadow.clamp(0.0, 1.0),
                    0.0,
                ],
                indirect_diffuse: out_ind_diff,
                indirect_specular: ind_spec,
                sss_radiance: out_sss,
            }
        })
        .collect();

    let mut rgb = vec![0.0f32; n_px * 3];
    let mut direct_rgb = vec![0.0f32; n_px * 3];
    let mut albedo = vec![0.0f32; n_px * 3];
    let mut pbr = vec![f32::NAN; n_px * 4];
    let mut indirect_diffuse = vec![0.0f32; n_px * 3];
    let mut indirect_specular = vec![0.0f32; n_px * 3];
    let mut sss_radiance = vec![0.0f32; n_px * 3];
    for (idx, sp) in shaded.into_iter().enumerate() {
        for c in 0..3 {
            rgb[3 * idx + c] = sp.beauty[c];
            direct_rgb[3 * idx + c] = sp.direct[c];
            albedo[3 * idx + c] = sp.albedo[c];
            indirect_diffuse[3 * idx + c] = sp.indirect_diffuse[c];
            indirect_specular[3 * idx + c] = sp.indirect_specular[c];
            sss_radiance[3 * idx + c] = sp.sss_radiance[c];
        }
        pbr[4 * idx..4 * idx + 4].copy_from_slice(&sp.pbr);
    }

    SceneTransportOutput {
        rgb,
        direct_rgb,
        depth,
        normals_cam,
        motion_bwd,
        world_xyz,
        canonical_xyz,
        entity_id,
        albedo,
        pbr,
        indirect_diffuse,
        indirect_specular,
        sss_radiance,
    }
}

#[inline]
pub(super) fn eval_shadow_visibility(
    bvh: &TriangleBvh,
    p: [f64; 3],
    n: [f64; 3],
    light_dir: [f64; 3],
    ignore_tri: Option<u32>,
    cfg: &TransportConfig,
) -> f32 {
    if !cfg.enable_shadows {
        return 1.0;
    }
    if light_dir[1] < 0.0 {
        return 0.0;
    }
    let rays = cfg.soft_shadow_rays.max(1);
    let half_angle = if rays > 1 {
        f64::from(cfg.light_angular_radius_rad.max(0.0))
    } else {
        0.0
    };
    bvh.cone_visibility_ignoring(p, n, n, light_dir, half_angle, rays, 1e-4, ignore_tri) as f32
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub(crate) fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub(crate) fn normalize_or(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-12 && l.is_finite() {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        fallback
    }
}
