//! Physics-grounded intrinsic decomposition and proxy-misalignment diagnostics over projected
//! authored meshes:
//!
//! 1. **32-ray golden-angle disk BVH visibility ratio-image shadow/albedo separation**
//!    ([`separate_shadow_albedo`]): casts deterministic Vogel-spiral cone shadow rays via
//!    [`gauge_geom::bvh::TriangleBvh::cone_visibility`] against an authored mesh to separate cast
//!    soft shadows and Lambertian shading `E_vis(x) = E_amb + V(x) max(n · l, 0) E_key` from
//!    regularized ratio albedo `rho(x) = L_obs(x) / max(E_vis(x), min_irradiance)`. When explicit
//!    `ambient_rgb`/`key_rgb` are not both supplied, optional precision-weighted 2-variable NNLS
//!    refines `(E_amb, E_key)` directly from the shadow/sunlit visibility contrast.
//! 2. **Tangential residual micro-displacement diagnostic field**
//!    ([`estimate_tangential_displacement`]): solves regularized 2×2 tangent-plane normal
//!    equations `(H + λ I) δt = -b` across depth/mask-gated source-view luminance gradients,
//!    paired with symmetric per-view tangential slip RMS `slip_rms` (nonzero even when signed `δt`
//!    cancels across opposite baseline views), structure-tensor conditioning `λ_min / λ_max`, and
//!    signed 1D normal-parallax displacement `δn` to flag ghosted proxy misalignment for `fitScene`.

mod between;

use gauge_geom::bvh::{orthonormal_basis_duff, try_unit3, TriangleBvh};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use gauge_media::error::{EngineError, Result};

use super::lighting::ShLightProbe;
use super::math::{
    border_weight, camera_pullback_jacobian, cross3, dot3, footprint_weight, linear_to_srgb_u8,
    luma709, norm3, sub3, triangle_uv_tangents, unit3,
};
use super::sheaf::{solve_sheaf_exposure, ExposureMode, OverlapSample};
use super::vdtm::world_tangent_to_bary_deriv;
use between::{Mesh, Place};

use super::{
    compute_vertex_normals, depth_slope_per_px, prepare_observations, project_with_camera,
    rasterize_uv_owners, sample_prepared_observation, validate_mesh, validate_observations,
    BakeTolerances, FrameObservation, PreparedObs, ProjectionMeshRef, ProjectionResult,
    MAX_SHEAF_PROBES,
};

/// Parameters for [`separate_shadow_albedo`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowAlbedoConfig {
    /// Optional unit direction pointing *toward* the key light in canonical world space.
    /// Defaults to `probe.key_to_light_dir`.
    #[serde(default)]
    pub key_to_light_dir: Option<[f64; 3]>,
    /// Optional explicit linear RGB key-light irradiance `E_key`.
    #[serde(default)]
    pub key_rgb: Option<[f64; 3]>,
    /// Optional explicit linear RGB ambient irradiance `E_amb`.
    #[serde(default)]
    pub ambient_rgb: Option<[f64; 3]>,
    /// Area-light angular half-angle in degrees (`0..=89`, default `5.0`).
    #[serde(default = "default_light_radius_deg")]
    pub light_angular_radius_deg: f64,
    /// Number of deterministic golden-angle disk cone rays per lit texel (`1..=256`, default `32`).
    #[serde(default = "default_shadow_rays")]
    pub shadow_rays: usize,
    /// Geometric normal offset (in world frame heights) before firing shadow rays (default `1e-3`).
    #[serde(default = "default_shadow_bias")]
    pub shadow_bias: f64,
    /// Lower floor on `E_vis(x)` during ratio division to cap dark-shadow noise gain (default `0.05`).
    #[serde(default = "default_min_irradiance")]
    pub min_irradiance: f64,
    /// Upper clamp on separated linear albedo channels (default `1.5`).
    #[serde(default = "default_albedo_clamp")]
    pub albedo_clamp: f64,
    /// Refine missing `(E_amb, E_key)` channels via weighted 2×2 NNLS against `V(x) * max(n · l, 0)`
    /// when sufficient shadow/lit contrast is present (default `true`).
    #[serde(default = "default_true")]
    pub refine_light_from_visibility: bool,
    /// Normalize estimated irradiance so weighted-mean lit irradiance equals `1.0`. Defaults to
    /// `true` only when neither `ambient_rgb` nor `key_rgb` is explicitly supplied, preserving
    /// physical irradiance units whenever an explicit anchor is given.
    #[serde(default)]
    pub normalize_exposure: Option<bool>,
    /// Treat surfaces as double-sided (flipping shading and bias normals toward `key_to_light_dir`).
    #[serde(default)]
    pub double_sided: bool,
    /// Count the light the surfaces send one another, gathered from the footage itself, and how
    /// much of the sky each texel sees, neither of which is then left in the albedo. Where that
    /// light is strong enough to tell how much of the picture is light, the lights and the albedo
    /// come out in absolute terms; otherwise lit surfaces are given a mean irradiance of about 1,
    /// and `normalize_exposure` does nothing. Without `key_to_light_dir` the way of the key light
    /// is searched for too.
    #[serde(default)]
    pub interreflections: bool,
}

const fn default_light_radius_deg() -> f64 {
    5.0
}
const fn default_shadow_rays() -> usize {
    32
}
const fn default_shadow_bias() -> f64 {
    1e-3
}
const fn default_min_irradiance() -> f64 {
    0.05
}
const fn default_albedo_clamp() -> f64 {
    1.5
}
const fn default_true() -> bool {
    true
}

impl Default for ShadowAlbedoConfig {
    fn default() -> Self {
        Self {
            key_to_light_dir: None,
            key_rgb: None,
            ambient_rgb: None,
            light_angular_radius_deg: default_light_radius_deg(),
            shadow_rays: default_shadow_rays(),
            shadow_bias: default_shadow_bias(),
            min_irradiance: default_min_irradiance(),
            albedo_clamp: default_albedo_clamp(),
            refine_light_from_visibility: true,
            normalize_exposure: None,
            double_sided: false,
            interreflections: false,
        }
    }
}

/// Output of [`separate_shadow_albedo`].
#[derive(Clone, Debug)]
pub struct ShadowAlbedoResult {
    pub width: u32,
    pub height: u32,
    /// Separated linear-light diffuse albedo (`[0, 0, 0]` on unobserved texels).
    pub albedo_linear: Vec<[f32; 3]>,
    /// Separated sRGB `u8` diffuse albedo (`width * height * 3`).
    pub albedo_rgb_u8: Vec<u8>,
    /// Soft-shadow visibility fraction `V(x) in [0, 1]` (`0` on unobserved/back-facing texels).
    pub visibility: Vec<f32>,
    /// Quantized 8-bit shadow visibility matte (`0..=255`).
    pub visibility_u8: Vec<u8>,
    /// Incident diffuse irradiance `E_vis(x) = E_amb + V(x) max(n · l, 0) E_key`, and with
    /// `interreflections` what other surfaces send there.
    pub irradiance_linear: Vec<[f32; 3]>,
    /// Final ambient irradiance linear RGB used in the ratio separation.
    pub estimated_ambient_rgb: [f64; 3],
    /// Final key irradiance linear RGB used in the ratio separation.
    pub estimated_key_rgb: [f64; 3],
    /// Unit key-light direction pointing toward the light.
    pub key_to_light_dir: [f64; 3],
    /// Mean visibility across observed texels (`0` if none).
    pub mean_visibility: f64,
    /// Fraction of observed texels with `V(x) < 0.5`.
    pub shadowed_ratio: f64,
    /// Count of observed texels processed.
    pub observed_texels: usize,
    /// Whether the light between surfaces told the lights and the albedo in absolute terms.
    pub absolute: bool,
}

fn validate_rgb3(name: &str, v: [f64; 3]) -> Result<()> {
    if !v.iter().all(|c| c.is_finite() && *c >= 0.0) {
        return Err(EngineError::msg(format!(
            "{name} must contain finite non-negative RGB entries, got {v:?}"
        )));
    }
    Ok(())
}

/// Validate [`ShadowAlbedoConfig`] scalar fields prior to reading/writing files on disk.
pub(crate) fn validate_shadow_albedo_config(config: &ShadowAlbedoConfig) -> Result<()> {
    if config.shadow_rays == 0 || config.shadow_rays > 256 {
        return Err(EngineError::msg(format!(
            "shadow_rays ({}) must be within 1..=256",
            config.shadow_rays
        )));
    }
    if !(config.light_angular_radius_deg.is_finite()
        && (0.0..=89.0).contains(&config.light_angular_radius_deg))
    {
        return Err(EngineError::msg(format!(
            "light_angular_radius_deg ({}) must be finite and within [0, 89]",
            config.light_angular_radius_deg
        )));
    }
    if !(config.shadow_bias.is_finite() && config.shadow_bias >= 0.0) {
        return Err(EngineError::msg(format!(
            "shadow_bias ({}) must be finite and non-negative",
            config.shadow_bias
        )));
    }
    if !(config.min_irradiance.is_finite() && config.min_irradiance > 0.0) {
        return Err(EngineError::msg(format!(
            "min_irradiance ({}) must be finite and positive",
            config.min_irradiance
        )));
    }
    if !(config.albedo_clamp.is_finite() && config.albedo_clamp > 0.0) {
        return Err(EngineError::msg(format!(
            "albedo_clamp ({}) must be finite and positive",
            config.albedo_clamp
        )));
    }
    if let Some(k) = config.key_rgb {
        validate_rgb3("key_rgb", k)?;
    }
    if let Some(a) = config.ambient_rgb {
        validate_rgb3("ambient_rgb", a)?;
    }
    if let Some(dir) = config.key_to_light_dir
        && try_unit3(dir).is_none()
    {
        return Err(EngineError::msg(
            "key_to_light_dir must be a finite nonzero 3D vector",
        ));
    }
    Ok(())
}

/// Closed-form exact weighted 2-variable NNLS minimizing $\sum w_i (a + k s_i - y_i)^2$ subject
/// to `a >= 0, k >= 0`, using weight-normalized moments so huge precision sums never overflow.
fn solve_2var_nnls(s0: f64, s1: f64, s2: f64, sy0: f64, sy1: f64) -> Option<(f64, f64)> {
    if !(s0 > 1e-15 && s0.is_finite()) {
        return None;
    }
    let inv_s0 = 1.0 / s0;
    let m1 = s1 * inv_s0;
    let m2 = s2 * inv_s0;
    let my0 = sy0 * inv_s0;
    let my1 = sy1 * inv_s0;
    if !(m1.is_finite() && m2.is_finite() && my0.is_finite() && my1.is_finite()) {
        return None;
    }
    let eval_obj = |a: f64, k: f64| -> f64 {
        // Equivalent up to constant `mean(y_i^2)`: `a^2 + 2 a k m1 + k^2 m2 - 2 a my0 - 2 k my1`.
        a * a + 2.0 * a * k * m1 + k * k * m2 - 2.0 * a * my0 - 2.0 * k * my1
    };
    let mut best = (0.0f64, 0.0f64);
    let mut best_val = 0.0f64;
    let mut try_cand = |a: f64, k: f64| {
        if a >= 0.0 && k >= 0.0 && a.is_finite() && k.is_finite() {
            let v = eval_obj(a, k);
            if v.is_finite() && v < best_val {
                best_val = v;
                best = (a, k);
            }
        }
    };
    // Active set: k = 0
    try_cand(my0.max(0.0), 0.0);
    // Active set: a = 0
    if m2 > 1e-15 {
        try_cand(0.0, (my1 / m2).max(0.0));
    }
    // Interior: 2x2 normalized normal equations
    let det_norm = m2 - m1 * m1;
    if det_norm > 1e-12 * m2.max(1e-12) {
        let a = (m2 * my0 - m1 * my1) / det_norm;
        let k = (-m1 * my0 + my1) / det_norm;
        try_cand(a, k);
    }
    Some(best)
}

/// Separate soft cast shadows and Lambertian diffuse shading from a projected UV atlas using
/// deterministic golden-angle disk BVH cone visibility rays.
pub fn separate_shadow_albedo(
    mesh: ProjectionMeshRef<'_>,
    projection: &ProjectionResult,
    probe: Option<&ShLightProbe>,
    config: &ShadowAlbedoConfig,
) -> Result<ShadowAlbedoResult> {
    validate_mesh(mesh)?;
    validate_shadow_albedo_config(config)?;
    let aw = projection.width as usize;
    let ah = projection.height as usize;
    let npix = aw
        .checked_mul(ah)
        .filter(|&n| n > 0)
        .ok_or_else(|| EngineError::msg("invalid projection dimensions"))?;
    if projection.linear_rgb.len() != npix
        || projection.precision.len() != npix
        || projection.residual.len() != npix
        || projection.observation_count.len() != npix
    {
        return Err(EngineError::msg(
            "projection buffers do not match width × height",
        ));
    }
    if let Some(p) = probe {
        validate_rgb3("probe.ambient_rgb", p.ambient_rgb)?;
        validate_rgb3("probe.key_color_rgb", p.key_color_rgb)?;
        if !(p.key_intensity.is_finite() && p.key_intensity >= 0.0) {
            return Err(EngineError::msg(format!(
                "probe.key_intensity ({}) must be finite and non-negative",
                p.key_intensity
            )));
        }
    }

    let owned_probe;
    let active_probe = if let Some(p) = probe {
        p
    } else {
        owned_probe = projection.estimate_sh_lighting(mesh);
        &owned_probe
    };

    let mut key_dir = if let Some(dir) = config.key_to_light_dir {
        try_unit3(dir).ok_or_else(|| {
            EngineError::msg("key_to_light_dir must be a finite nonzero 3D vector")
        })?
    } else {
        try_unit3(active_probe.key_to_light_dir).unwrap_or_else(|| unit3([0.0, -1.0, -1.0]))
    };

    let owned_normals;
    let normals = match mesh.normals {
        Some(n) => n,
        None => {
            owned_normals = compute_vertex_normals(mesh.positions, mesh.triangles);
            &owned_normals
        }
    };
    let (owner_tri, owner_bary) = rasterize_uv_owners(mesh.uvs, mesh.triangles, aw, ah);
    let bvh = TriangleBvh::build(mesh.positions, mesh.triangles);
    let places: Vec<Option<Place>> = owner_tri
        .par_iter()
        .zip(&owner_bary)
        .map(|(&triangle, &corners)| Place::of(mesh, normals, triangle, corners))
        .collect();

    // Step 1: Compute per-texel BVH cone visibility `V(x)` and shading term `s(x) = V(x) * max(n·l, 0)`.
    let mut geom_samples: Vec<(bool, f64, f64)> = (0..npix)
        .into_par_iter()
        .map(|idx| {
            let prec = projection.precision[idx];
            if owner_tri[idx] == u32::MAX
                || projection.observation_count[idx] == 0
                || !prec.is_finite()
                || prec <= 0.0
            {
                return (false, 0.0, 0.0);
            }
            let (vis, s) = match &places[idx] {
                Some(place) if !config.interreflections => {
                    place.lit(&bvh, key_dir, config.shadow_rays, config)
                }
                _ => (0.0, 0.0),
            };
            (true, vis, s)
        })
        .collect();

    // Step 2: Resolve ambient & key irradiance (explicit override, visibility-refined NNLS, or SH probe).
    let mut amb = config.ambient_rgb.unwrap_or(active_probe.ambient_rgb);
    let mut key = config.key_rgb.unwrap_or_else(|| {
        [0, 1, 2].map(|ch| active_probe.key_color_rgb[ch] * active_probe.key_intensity)
    });
    let neither_explicit = config.ambient_rgb.is_none() && config.key_rgb.is_none();
    let both_explicit = config.ambient_rgb.is_some() && config.key_rgb.is_some();
    let mut auto_nnls_per_channel = false;

    // With the light between surfaces, all of it is found together.
    let between = config.interreflections.then(|| {
        let given = [(config.ambient_rgb, amb), (config.key_rgb, key)];
        let given = given.map(|(explicit, guess)| {
            explicit.or((!config.refine_light_from_visibility).then_some(guess))
        });
        let toward = (key_dir, config.key_to_light_dir.is_some());
        Mesh::new(&bvh, mesh, &places).lights(projection, given, toward, config)
    });
    if let Some(lights) = &between {
        (amb, key, key_dir) = (lights.ambient, lights.key, lights.toward);
        for (sample, lit) in geom_samples.iter_mut().zip(&lights.lit) {
            (sample.1, sample.2) = *lit;
        }
    }

    if between.is_none() && !both_explicit && config.refine_light_from_visibility {
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut sy0 = [0.0f64; 3];
        let mut sy1 = [0.0f64; 3];
        let mut sy0_lum = 0.0f64;
        let mut sy1_lum = 0.0f64;
        for (idx, &(obs, _, s)) in geom_samples.iter().enumerate() {
            if !obs {
                continue;
            }
            let p = f64::from(projection.precision[idx]);
            let r = f64::from(projection.residual[idx]);
            if !(p.is_finite() && p > 0.0 && r.is_finite() && r >= 0.0) {
                continue;
            }
            let y = projection.linear_rgb[idx];
            if !(y[0].is_finite() && y[1].is_finite() && y[2].is_finite()) {
                continue;
            }
            let rr = r / 0.08;
            let w = p / (1.0 + rr * rr);
            if !(w > 0.0 && w.is_finite()) {
                continue;
            }
            let yc = [0, 1, 2].map(|ch| f64::from(y[ch].max(0.0)));
            let y_lum = luma709(yc);
            s0 += w;
            s1 += w * s;
            s2 += w * s * s;
            for ch in 0..3 {
                sy0[ch] += w * yc[ch];
                sy1[ch] += w * s * yc[ch];
            }
            sy0_lum += w * y_lum;
            sy1_lum += w * s * y_lum;
        }
        if s0 > 1e-12 && s0.is_finite() {
            let mean_s = s1 / s0;
            let var_s = (s2 / s0 - mean_s * mean_s).max(0.0);
            // Only refine when the observed surface actually spans sunlit vs shadowed shading.
            if var_s > 1e-3 {
                let lum_fit =
                    solve_2var_nnls(s0, s1, s2, sy0_lum, sy1_lum).filter(|&(a, k)| a + k > 1e-6);
                let mut fitted_ch = [false; 3];
                for ch in 0..3 {
                    let ch_fit = solve_2var_nnls(s0, s1, s2, sy0[ch], sy1[ch])
                        .filter(|&(a, k)| a + k > 1e-6)
                        .or(lum_fit);
                    match (config.ambient_rgb, config.key_rgb) {
                        (None, None) => {
                            if let Some((a_fit, k_fit)) = ch_fit {
                                amb[ch] = a_fit;
                                key[ch] = k_fit;
                                fitted_ch[ch] = true;
                            }
                        }
                        // Partial explicit overrides transfer only the dimensionless NNLS ratio
                        // `k_fit / a_fit` so physical irradiance is never mixed with albedo-scaled
                        // radiance `rho * E`.
                        (Some(a_fix), None) => {
                            if let Some((a_fit, k_fit)) = ch_fit
                                && a_fit > 1e-9
                            {
                                let k_est = a_fix[ch] * (k_fit / a_fit);
                                if k_est.is_finite() && k_est >= 0.0 {
                                    key[ch] = k_est;
                                }
                            }
                        }
                        (None, Some(k_fix)) => {
                            if let Some((a_fit, k_fit)) = ch_fit
                                && k_fit > 1e-9
                            {
                                let a_est = k_fix[ch] * (a_fit / k_fit);
                                if a_est.is_finite() && a_est >= 0.0 {
                                    amb[ch] = a_est;
                                }
                            }
                        }
                        (Some(_), Some(_)) => {}
                    }
                }
                if neither_explicit && fitted_ch.iter().all(|&ok| ok) {
                    auto_nnls_per_channel = true;
                }
            }
        }
    }

    // Resolve the albedo/irradiance scale gauge when neither light term was given in physical
    // units. When per-channel auto-NNLS ran, each channel carries its own unknown `mean(rho_c)`
    // factor, so normalizing each channel independently by its lit mean cancels `mean(rho_c)`
    // and preserves exact sunlit surface chromaticity alongside the per-channel shadow ratio.
    let normalize = config.normalize_exposure.unwrap_or(neither_explicit);
    if normalize && between.is_none() {
        let mut lit_e_sum = [0.0f64; 3];
        let mut lit_w_sum = 0.0f64;
        let mut all_e_sum = [0.0f64; 3];
        let mut all_w_sum = 0.0f64;
        for (idx, &(obs, vis, s)) in geom_samples.iter().enumerate() {
            if !obs {
                continue;
            }
            let w = f64::from(projection.precision[idx]);
            if !(w > 0.0 && w.is_finite()) {
                continue;
            }
            let e = [0, 1, 2].map(|ch| amb[ch] + s * key[ch]);
            for ch in 0..3 {
                all_e_sum[ch] += w * e[ch];
            }
            all_w_sum += w;
            if vis >= 0.5 {
                for ch in 0..3 {
                    lit_e_sum[ch] += w * e[ch];
                }
                lit_w_sum += w;
            }
        }
        let ref_e = if lit_w_sum > 1e-12 && lit_w_sum.is_finite() {
            [0, 1, 2].map(|ch| lit_e_sum[ch] / lit_w_sum)
        } else if all_w_sum > 1e-12 && all_w_sum.is_finite() {
            [0, 1, 2].map(|ch| all_e_sum[ch] / all_w_sum)
        } else {
            [0, 1, 2].map(|ch| amb[ch] + key[ch])
        };
        if auto_nnls_per_channel {
            for ch in 0..3 {
                let sc = ref_e[ch];
                if sc.is_finite() && sc > 1e-6 {
                    let inv = 1.0 / sc;
                    amb[ch] *= inv;
                    key[ch] *= inv;
                }
            }
        } else {
            let scale = luma709(ref_e);
            if scale.is_finite() && scale > 1e-6 {
                let inv = 1.0 / scale;
                for ch in 0..3 {
                    amb[ch] *= inv;
                    key[ch] *= inv;
                }
            }
        }
    }

    // Step 3: Regularized ratio-image separation `rho(x) = L_obs(x) / max(E_vis(x), min_irradiance)`.
    let min_e = config.min_irradiance;
    let clamp_hi = config.albedo_clamp;
    let f32_max = f64::from(f32::MAX);
    let mut albedo_linear = vec![[0.0f32; 3]; npix];
    let mut albedo_rgb_u8 = vec![0u8; npix * 3];
    let mut visibility = vec![0.0f32; npix];
    let mut visibility_u8 = vec![0u8; npix];
    let mut irradiance_linear = vec![[0.0f32; 3]; npix];
    let mut observed_texels = 0usize;
    let mut shadowed_texels = 0usize;
    let mut vis_sum = 0.0f64;

    for (idx, &(obs, vis, s)) in geom_samples.iter().enumerate() {
        if !obs {
            continue;
        }
        observed_texels += 1;
        vis_sum += vis;
        if vis < 0.5 {
            shadowed_texels += 1;
        }
        let vc = vis.clamp(0.0, 1.0);
        visibility[idx] = vc as f32;
        visibility_u8[idx] = (vc * 255.0).round() as u8;
        let e = [0, 1, 2].map(|ch| {
            let v = match &between {
                Some(lights) => lights.comes[idx][ch],
                None => amb[ch] + s * key[ch],
            };
            if v.is_finite() {
                v.max(0.0)
            } else {
                0.0
            }
        });
        irradiance_linear[idx] = [
            e[0].min(f32_max) as f32,
            e[1].min(f32_max) as f32,
            e[2].min(f32_max) as f32,
        ];
        let l_obs = projection.linear_rgb[idx];
        let rho = [0, 1, 2].map(|ch| {
            let lc = f64::from(l_obs[ch]);
            if !lc.is_finite() || lc <= 0.0 {
                0.0f32
            } else {
                (lc / e[ch].max(min_e)).clamp(0.0, clamp_hi) as f32
            }
        });
        albedo_linear[idx] = rho;
        let o = idx * 3;
        albedo_rgb_u8[o] = linear_to_srgb_u8(rho[0]);
        albedo_rgb_u8[o + 1] = linear_to_srgb_u8(rho[1]);
        albedo_rgb_u8[o + 2] = linear_to_srgb_u8(rho[2]);
    }

    let (mean_visibility, shadowed_ratio) = if observed_texels > 0 {
        (
            vis_sum / observed_texels as f64,
            shadowed_texels as f64 / observed_texels as f64,
        )
    } else {
        (0.0, 0.0)
    };

    Ok(ShadowAlbedoResult {
        width: projection.width,
        height: projection.height,
        albedo_linear,
        albedo_rgb_u8,
        visibility,
        visibility_u8,
        irradiance_linear,
        estimated_ambient_rgb: amb,
        estimated_key_rgb: key,
        key_to_light_dir: key_dir,
        mean_visibility,
        shadowed_ratio,
        observed_texels,
        absolute: between.is_some_and(|lights| lights.absolute),
    })
}

/// Reference luminance used when forming multi-view photometric residuals for
/// [`estimate_tangential_displacement`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplacementReference {
    /// Residual against the fused consensus linear luminance in `projection.linear_rgb` (or
    /// the weighted mean of harmonized views when fallback sheaf exposure runs). Note: when
    /// Rank-2 specular separation was accepted on `projection`, `projection.linear_rgb` stores the
    /// diffuse-separated base while source frames retain raw highlights, so specular views can
    /// inflate residuals unless `fit_specular` is disabled or `Anchor` mode is used.
    #[default]
    Consensus,
    /// Residual against a specific calibrated reference frame index (reveals coherent drift
    /// relative to the anchor view).
    Anchor(usize),
}

/// Parameters controlling [`estimate_tangential_displacement`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DisplacementConfig {
    /// Treat surfaces as double-sided by flipping normals toward the camera when `n · v < 0`.
    #[serde(default = "default_true")]
    pub double_sided: bool,
    /// Relative self-occlusion depth tolerance (`[0, 1]`).
    #[serde(default = "default_depth_tol_rel")]
    pub depth_tol_rel: f64,
    /// Absolute self-occlusion depth tolerance in frame heights (`[0, 10]`).
    #[serde(default = "default_depth_tol_abs")]
    pub depth_tol_abs: f64,
    /// Minimum view cosine `n · v` accepted (`[0, 1]`).
    #[serde(default = "default_min_view_cos")]
    pub min_view_cos: f64,
    /// Tikhonov ridge $\lambda$ added to the 2×2 world-tangent structure tensor `H` (`> 0`).
    #[serde(default = "default_reg")]
    pub regularization: f64,
    /// Tikhonov ridge $\lambda_n$ added to the 1D normal-parallax scalar equation (`> 0`).
    #[serde(default = "default_reg")]
    pub normal_regularization: f64,
    /// Maximum tangential/normal diagnostic displacement magnitude in world frame heights (`> 0`).
    #[serde(default = "default_max_disp")]
    pub max_displacement_world: f64,
    /// Slip RMS threshold (world frame heights) above which a texel is flagged as ghosted.
    #[serde(default = "default_ghost_thresh")]
    pub ghosting_threshold_world: f64,
    /// Slip RMS value (world frame heights) mapped to `255` in `ghosting_u8`.
    #[serde(default = "default_ghost_scale")]
    pub ghosting_scale_world: f64,
    /// Fallback sheaf harmonization mode when `projection.sheaf.gains.len() != observations.len()`.
    #[serde(default)]
    pub exposure_mode: ExposureMode,
    /// Preferred anchor frame index for fallback sheaf exposure harmonization.
    #[serde(default)]
    pub exposure_anchor: usize,
    /// Reference luminance source (`consensus` or `{"anchor": idx}`).
    #[serde(default)]
    pub reference: DisplacementReference,
    /// Local UV neighborhood pooling radius (`0..=4`, default `1` for a `3×3` normal-gated
    /// Lucas–Kanade patch) that aggregates basis-free world-tangent normal equations across
    /// coherent neighboring texels to resolve the single-pixel aperture problem.
    #[serde(default = "default_window_radius")]
    pub window_radius: usize,
}

const fn default_depth_tol_rel() -> f64 {
    0.02
}
const fn default_depth_tol_abs() -> f64 {
    0.006
}
const fn default_min_view_cos() -> f64 {
    0.05
}
const fn default_reg() -> f64 {
    1e-2
}
const fn default_max_disp() -> f64 {
    0.15
}
const fn default_ghost_thresh() -> f64 {
    0.005
}
const fn default_ghost_scale() -> f64 {
    0.04
}
const fn default_window_radius() -> usize {
    1
}

impl Default for DisplacementConfig {
    fn default() -> Self {
        Self {
            double_sided: true,
            depth_tol_rel: default_depth_tol_rel(),
            depth_tol_abs: default_depth_tol_abs(),
            min_view_cos: default_min_view_cos(),
            regularization: default_reg(),
            normal_regularization: default_reg(),
            max_displacement_world: default_max_disp(),
            ghosting_threshold_world: default_ghost_thresh(),
            ghosting_scale_world: default_ghost_scale(),
            exposure_mode: ExposureMode::Off,
            exposure_anchor: 0,
            reference: DisplacementReference::Consensus,
            window_radius: default_window_radius(),
        }
    }
}

/// Output of [`estimate_tangential_displacement`]: per-texel tangential micro-displacement,
/// symmetric slip RMS, signed normal-parallax offset, and structure-tensor conditioning.
#[derive(Clone, Debug)]
pub struct TangentialDisplacementResult {
    pub width: u32,
    pub height: u32,
    /// Regularized 2D tangential shift `[ds1, ds2]` in local orthonormal tangent frame (world units).
    pub displacement_world: Vec<[f32; 2]>,
    /// Regularized 2D tangential shift `[du_px, dv_px]` expressed in UV atlas texels.
    pub displacement_uv: Vec<[f32; 2]>,
    /// Per-view normal-flow tangential slip RMS in world units (remains nonzero on symmetric
    /// opposite-baseline ghosting even when signed `displacement_world` cancels).
    pub slip_rms: Vec<f32>,
    /// Signed 1D normal-parallax displacement `δn` in world frame heights along canonical normal.
    pub normal_offset: Vec<f32>,
    /// Unregularized 2×2 structure-tensor conditioning `lambda_min / lambda_max in [0, 1]`.
    pub condition: Vec<f32>,
    /// Count of participating depth/mask-valid observations at each texel (in `Consensus` mode,
    /// gradient-valid views; in `Anchor` mode, gradient-valid non-anchor views plus `1` for the
    /// valid anchor view). Texels with `pair_count >= 2` are evaluated.
    pub pair_count: Vec<u16>,
    /// 8-bit greyscale ghosting heatmap mapping `slip_rms / ghosting_scale_world` to `0..=255`.
    pub ghosting_u8: Vec<u8>,
    /// Texels with `pair_count >= 2`.
    pub evaluated_texels: usize,
    /// Evaluated texels with structure-tensor conditioning `>= 0.1` (non-aperture corners/blobs).
    pub well_conditioned_texels: usize,
    /// Evaluated texels with `slip_rms >= ghosting_threshold_world`.
    pub ghosted_texels: usize,
    pub mean_slip_world: f64,
    pub p95_slip_world: f64,
    pub max_slip_world: f64,
    pub mean_abs_normal_offset: f64,
}

/// Validate [`DisplacementConfig`] scalar fields prior to reading/writing files on disk.
pub(crate) fn validate_displacement_config(
    config: &DisplacementConfig,
    n_obs: usize,
) -> Result<()> {
    if !(config.depth_tol_rel.is_finite() && (0.0..=1.0).contains(&config.depth_tol_rel)) {
        return Err(EngineError::msg("depth_tol_rel must be within [0, 1]"));
    }
    if !(config.depth_tol_abs.is_finite() && (0.0..=10.0).contains(&config.depth_tol_abs)) {
        return Err(EngineError::msg("depth_tol_abs must be within [0, 10]"));
    }
    if !(config.min_view_cos.is_finite() && (0.0..=1.0).contains(&config.min_view_cos)) {
        return Err(EngineError::msg("min_view_cos must be within [0, 1]"));
    }
    if !(config.regularization.is_finite() && config.regularization > 0.0)
        || !(config.normal_regularization.is_finite() && config.normal_regularization > 0.0)
    {
        return Err(EngineError::msg(
            "regularization and normal_regularization must be finite and positive",
        ));
    }
    if !(config.max_displacement_world.is_finite() && config.max_displacement_world > 0.0) {
        return Err(EngineError::msg(
            "max_displacement_world must be finite and positive",
        ));
    }
    if !(config.ghosting_threshold_world.is_finite() && config.ghosting_threshold_world >= 0.0) {
        return Err(EngineError::msg(
            "ghosting_threshold_world must be finite and non-negative",
        ));
    }
    if !(config.ghosting_scale_world.is_finite() && config.ghosting_scale_world > 0.0) {
        return Err(EngineError::msg(
            "ghosting_scale_world must be finite and positive",
        ));
    }
    if config.window_radius > 4 {
        return Err(EngineError::msg(format!(
            "window_radius ({}) must be within 0..=4",
            config.window_radius
        )));
    }
    if let DisplacementReference::Anchor(idx) = config.reference
        && idx >= n_obs
    {
        return Err(EngineError::msg(format!(
            "anchor observation index {idx} out of bounds for {n_obs} observations"
        )));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct DepthPlane {
    px: f64,
    py: f64,
    ahead: f64,
    dz_dpx: f64,
    dz_dpy: f64,
    margin: f64,
}

/// Sample harmonized bilinear luminance at `(tap_px, tap_py)`, rejecting taps whose mask is
/// invalid or whose nonzero-weight bilinear corners violate the local tangent-plane depth gate.
#[inline]
fn sample_luma_bilinear_depth_gated(
    prep: &PreparedObs<'_>,
    tap_px: f64,
    tap_py: f64,
    plane: DepthPlane,
    strict_interior: bool,
) -> Option<f64> {
    let ow = prep.width;
    let oh = prep.height;
    if ow == 0 || oh == 0 || !tap_px.is_finite() || !tap_py.is_finite() {
        return None;
    }
    let fx_raw = tap_px - 0.5;
    let fy_raw = tap_py - 0.5;
    let (fx, fy) = if strict_interior {
        if ow < 2
            || oh < 2
            || fx_raw < 0.0
            || fy_raw < 0.0
            || fx_raw > (ow - 1) as f64
            || fy_raw > (oh - 1) as f64
        {
            return None;
        }
        (fx_raw, fy_raw)
    } else {
        if tap_px < 0.0 || tap_py < 0.0 || tap_px > ow as f64 || tap_py > oh as f64 {
            return None;
        }
        (
            fx_raw.clamp(0.0, (ow - 1) as f64),
            fy_raw.clamp(0.0, (oh - 1) as f64),
        )
    };
    let x0 = (fx.floor() as usize).min(ow - 1);
    let y0 = (fy.floor() as usize).min(oh - 1);
    let x1 = (x0 + 1).min(ow - 1);
    let y1 = (y0 + 1).min(oh - 1);
    let wx = (fx - x0 as f64).clamp(0.0, 1.0);
    let wy = (fy - y0 as f64).clamp(0.0, 1.0);
    if let Some(mask) = prep.valid_mask
        && (mask[y0 * ow + x0] == 0
            || mask[y0 * ow + x1] == 0
            || mask[y1 * ow + x0] == 0
            || mask[y1 * ow + x1] == 0)
    {
        return None;
    }
    let corner_ok = |cx: usize, cy: usize| -> bool {
        let zt = prep.zbuf[cy * ow + cx];
        let z_pred = plane.ahead
            + plane.dz_dpx * (cx as f64 + 0.5 - plane.px)
            + plane.dz_dpy * (cy as f64 + 0.5 - plane.py);
        zt.is_finite() && z_pred.is_finite() && (f64::from(zt) - z_pred).abs() <= plane.margin
    };
    let w00 = (1.0 - wx) * (1.0 - wy);
    let w10 = wx * (1.0 - wy);
    let w01 = (1.0 - wx) * wy;
    let w11 = wx * wy;
    if (w00 > 0.0 && !corner_ok(x0, y0))
        || (w10 > 0.0 && !corner_ok(x1, y0))
        || (w01 > 0.0 && !corner_ok(x0, y1))
        || (w11 > 0.0 && !corner_ok(x1, y1))
    {
        return None;
    }
    let at = |x: usize, y: usize| -> f64 {
        let c = prep.linear_rgb[y * ow + x];
        luma709([
            f64::from(c[0]) * prep.inv_gain[0],
            f64::from(c[1]) * prep.inv_gain[1],
            f64::from(c[2]) * prep.inv_gain[2],
        ])
    };
    let val = w00 * at(x0, y0) + w10 * at(x1, y0) + w01 * at(x0, y1) + w11 * at(x1, y1);
    val.is_finite().then_some(val)
}

/// Analytical derivative `(du_px, dv_px)` of pixel coordinates with respect to a 3D world step `dp`,
/// evaluated via normalized `(rx/z, ry/z)` to avoid `1 / z^2` underflow at large depths.
#[inline]
fn project_world_step_px(
    prep: &PreparedObs<'_>,
    p_w: [f64; 3],
    dp_w: [f64; 3],
) -> Option<[f64; 2]> {
    let rel = sub3(p_w, prep.cam.eye);
    let ahead = dot3(rel, prep.cam.forward);
    if !(ahead > 1e-6 && ahead.is_finite()) {
        return None;
    }
    let inv_z = 1.0 / ahead;
    let xn = dot3(rel, prep.cam.right) * inv_z;
    let yn = dot3(rel, prep.cam.down) * inv_z;
    let sx = prep.cam.focal * (prep.width as f64) / prep.aspect.max(1e-9);
    let sy = prep.cam.focal * (prep.height as f64);
    let drx = dot3(dp_w, prep.cam.right);
    let dry = dot3(dp_w, prep.cam.down);
    let dz = dot3(dp_w, prep.cam.forward);
    let du = sx * (drx - xn * dz) * inv_z;
    let dv = sy * (dry - yn * dz) * inv_z;
    (du.is_finite() && dv.is_finite()).then_some([du, dv])
}

/// Prescaled pure-`f64` eigenvalue ratio `lambda_min / lambda_max` for a symmetric PSD 2×2 matrix.
#[inline]
fn sym2_condition_f64(h00: f64, h01: f64, h11: f64) -> f64 {
    let sc = h00.abs().max(h11.abs()).max(h01.abs());
    if !(sc > 1e-18 && sc.is_finite()) {
        return 0.0;
    }
    let (a, b, d) = (h00 / sc, h01 / sc, h11 / sc);
    let half_tr = 0.5 * (a + d);
    let rad = (0.5 * (a - d)).hypot(b);
    let lmax = half_tr + rad;
    if !(lmax > 1e-12 && lmax.is_finite()) {
        return 0.0;
    }
    let det = (a * d - b * b).max(0.0);
    let lmin = (det / lmax).max(0.0);
    (lmin / lmax).clamp(0.0, 1.0)
}

/// Evaluate quadratic form `a^T S b` for symmetric 3×3 matrix `S = [s00, s01, s02, s11, s12, s22]`.
#[inline]
fn sym3_quad(s: [f64; 6], a: [f64; 3], b: [f64; 3]) -> f64 {
    let sb0 = s[0] * b[0] + s[1] * b[1] + s[2] * b[2];
    let sb1 = s[1] * b[0] + s[3] * b[1] + s[4] * b[2];
    let sb2 = s[2] * b[0] + s[4] * b[1] + s[5] * b[2];
    a[0] * sb0 + a[1] * sb1 + a[2] * sb2
}

/// Estimate per-texel tangential residual micro-displacement, symmetric slip RMS, structure-tensor
/// conditioning, and signed normal parallax offset across calibrated multi-frame observations.
pub fn estimate_tangential_displacement(
    mesh: ProjectionMeshRef<'_>,
    observations: &[FrameObservation],
    projection: &ProjectionResult,
    config: &DisplacementConfig,
) -> Result<TangentialDisplacementResult> {
    validate_mesh(mesh)?;
    validate_observations(observations, mesh.positions.len())?;
    validate_displacement_config(config, observations.len())?;
    let aw = projection.width as usize;
    let ah = projection.height as usize;
    let npix = aw
        .checked_mul(ah)
        .filter(|&n| n > 0)
        .ok_or_else(|| EngineError::msg("invalid projection dimensions"))?;
    if projection.linear_rgb.len() != npix || projection.observation_count.len() != npix {
        return Err(EngineError::msg(
            "projection buffers do not match width × height",
        ));
    }

    let owned_normals;
    let normals = match mesh.normals {
        Some(n) => n,
        None => {
            owned_normals = compute_vertex_normals(mesh.positions, mesh.triangles);
            &owned_normals
        }
    };
    let (owner_tri, owner_bary) = rasterize_uv_owners(mesh.uvs, mesh.triangles, aw, ah);
    let canon_uv_tangents: Vec<Option<([f64; 3], [f64; 3])>> = mesh
        .triangles
        .iter()
        .map(|&[i0, i1, i2]| {
            let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
            triangle_uv_tangents(
                mesh.positions[a],
                mesh.positions[b],
                mesh.positions[c],
                mesh.uvs[a],
                mesh.uvs[b],
                mesh.uvs[c],
            )
        })
        .collect();

    let mut prepared =
        prepare_observations(mesh.positions, mesh.normals, mesh.triangles, observations);
    let mut used_fallback_sheaf = false;
    if projection.sheaf.gains.len() == prepared.len()
        && projection
            .sheaf
            .gains
            .iter()
            .all(|g| g.iter().all(|&v| v.is_finite() && v > 1e-6))
    {
        for (prep, g) in prepared.iter_mut().zip(&projection.sheaf.gains) {
            prep.inv_gain = [1.0 / g[0], 1.0 / g[1], 1.0 / g[2]];
        }
    } else if config.exposure_mode != ExposureMode::Off && prepared.len() >= 2 {
        let probe_tol = BakeTolerances {
            double_sided: config.double_sided,
            depth_tol_rel: config.depth_tol_rel,
            depth_tol_abs: config.depth_tol_abs,
            min_view_cos: config.min_view_cos,
            atlas_size: (aw, ah),
        };
        let owned_indices: Vec<usize> = (0..npix).filter(|&i| owner_tri[i] != u32::MAX).collect();
        let stride = owned_indices.len().div_ceil(MAX_SHEAF_PROBES).max(1);
        let probes: Vec<Vec<OverlapSample>> = owned_indices
            .iter()
            .step_by(stride)
            .take(MAX_SHEAF_PROBES)
            .filter_map(|&idx| {
                let ti = owner_tri[idx] as usize;
                let [i0, i1, i2] = mesh.triangles[ti];
                let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
                let [b0, b1, b2] = owner_bary[idx].map(f64::from);
                let p_can = [0, 1, 2].map(|ax| {
                    b0 * mesh.positions[a][ax]
                        + b1 * mesh.positions[b][ax]
                        + b2 * mesh.positions[c][ax]
                });
                let n_can =
                    try_unit3([0, 1, 2].map(|ax| {
                        b0 * normals[a][ax] + b1 * normals[b][ax] + b2 * normals[c][ax]
                    }))?;
                let mut list = Vec::new();
                for (fi, prep) in prepared.iter().enumerate() {
                    let (p_loc, n_loc) = if let (Some(dp), Some(dn)) =
                        (prep.deformed_positions, prep.deformed_normals.as_deref())
                    {
                        let Some(nd) = try_unit3(
                            [0, 1, 2].map(|ax| b0 * dn[a][ax] + b1 * dn[b][ax] + b2 * dn[c][ax]),
                        ) else {
                            continue;
                        };
                        (
                            [0, 1, 2].map(|ax| b0 * dp[a][ax] + b1 * dp[b][ax] + b2 * dp[c][ax]),
                            nd,
                        )
                    } else {
                        (p_can, n_can)
                    };
                    if let Some(tap) =
                        sample_prepared_observation(prep, p_loc, n_loc, None, probe_tol, false)
                    {
                        list.push(OverlapSample {
                            frame: fi,
                            rgb: tap.rgb,
                            weight: tap.weight,
                        });
                    }
                }
                (list.len() >= 2).then_some(list)
            })
            .collect();
        let solved = solve_sheaf_exposure(
            prepared.len(),
            &probes,
            config.exposure_mode,
            config.exposure_anchor,
        );
        for (prep, g) in prepared.iter_mut().zip(&solved.gains) {
            prep.inv_gain = [1.0 / g[0], 1.0 / g[1], 1.0 / g[2]];
        }
        used_fallback_sheaf = true;
    }

    struct ViewGrad {
        luma: f64,
        g_t_can: [f64; 3],
        g_n: f64,
        weight: f64,
    }

    /// Basis-free per-texel normal-equation accumulation in canonical 3D space so neighboring
    /// texels can be pooled coherently even across triangle/UV chart seam orientation changes,
    /// gated by both normal cosine and canonical 3D distance to prevent cross-island pooling.
    #[derive(Clone, Copy)]
    struct TexelAccum {
        p_can: [f64; 3],
        step_world: f64,
        n_can: [f64; 3],
        t1_can: [f64; 3],
        t2_can: [f64; 3],
        /// Symmetric 3×3 `sum w * g_can * g_can^T` (`[00, 01, 02, 11, 12, 22]`).
        h_sym: [f64; 6],
        /// `sum w * r * g_can`.
        b_vec: [f64; 3],
        hn: f64,
        bn: f64,
        w_sum: f64,
        slip_rms: f32,
        pairs: u16,
    }

    let lambda = config.regularization;
    let lambda_n = config.normal_regularization;
    let max_disp = config.max_displacement_world;
    let ref_mode = config.reference;

    let accums: Vec<TexelAccum> = (0..npix)
        .into_par_iter()
        .map_init(
            || Vec::<ViewGrad>::with_capacity(prepared.len().min(32)),
            |obs_buf, idx| {
                let empty = TexelAccum {
                    p_can: [0.0; 3],
                    step_world: 0.0,
                    n_can: [0.0; 3],
                    t1_can: [0.0; 3],
                    t2_can: [0.0; 3],
                    h_sym: [0.0; 6],
                    b_vec: [0.0; 3],
                    hn: 0.0,
                    bn: 0.0,
                    w_sum: 0.0,
                    slip_rms: 0.0,
                    pairs: 0,
                };
                let ti = owner_tri[idx];
                if ti == u32::MAX {
                    return empty;
                }
                if matches!(ref_mode, DisplacementReference::Consensus)
                    && !used_fallback_sheaf
                    && projection.observation_count[idx] < 2
                {
                    return empty;
                }
                let ti_u = ti as usize;
                let [i0, i1, i2] = mesh.triangles[ti_u];
                let (a, b, c) = (i0 as usize, i1 as usize, i2 as usize);
                let [b0, b1, b2] = owner_bary[idx].map(f64::from);
                let p_can = [0, 1, 2].map(|ax| {
                    b0 * mesh.positions[a][ax]
                        + b1 * mesh.positions[b][ax]
                        + b2 * mesh.positions[c][ax]
                });
                let Some(n_can) = try_unit3(
                    [0, 1, 2]
                        .map(|ax| b0 * normals[a][ax] + b1 * normals[b][ax] + b2 * normals[c][ax]),
                ) else {
                    return empty;
                };
                let (t1_can, t2_can) = if let Some((du_c, _)) = canon_uv_tangents[ti_u] {
                    let proj = dot3(du_c, n_can);
                    let orth = [0, 1, 2].map(|ax| du_c[ax] - proj * n_can[ax]);
                    if let Some(t1) = try_unit3(orth)
                        && let Some(t2) = try_unit3(cross3(n_can, t1))
                    {
                        (t1, t2)
                    } else {
                        let (b1_d, b2_d, _) = orthonormal_basis_duff(n_can);
                        (b1_d, b2_d)
                    }
                } else {
                    let (b1_d, b2_d, _) = orthonormal_basis_duff(n_can);
                    (b1_d, b2_d)
                };
                let step_world = canon_uv_tangents[ti_u]
                    .map(|(du_c, dv_c)| {
                        let s = (norm3(du_c) / aw as f64).max(norm3(dv_c) / ah as f64);
                        if s.is_finite() {
                            s
                        } else {
                            0.0
                        }
                    })
                    .unwrap_or(0.0);

                // Canonical barycentric differentials for pushing `(t1_can, t2_can)` forward onto
                // per-frame non-rigid deformed triangles.
                let ce1 = sub3(mesh.positions[b], mesh.positions[a]);
                let ce2 = sub3(mesh.positions[c], mesh.positions[a]);
                let bary_t1 = world_tangent_to_bary_deriv(ce1, ce2, t1_can);
                let bary_t2 = world_tangent_to_bary_deriv(ce1, ce2, t2_can);

                obs_buf.clear();
                let mut anchor_luma: Option<f64> = None;

                for (fi, prep) in prepared.iter().enumerate() {
                    let is_anchor =
                        matches!(ref_mode, DisplacementReference::Anchor(a_idx) if fi == a_idx);
                    let (p_loc, n_loc, t1_loc, t2_loc) = if let (Some(dp), Some(dn)) =
                        (prep.deformed_positions, prep.deformed_normals.as_deref())
                    {
                        let Some(nd) = try_unit3(
                            [0, 1, 2].map(|ax| b0 * dn[a][ax] + b1 * dn[b][ax] + b2 * dn[c][ax]),
                        ) else {
                            continue;
                        };
                        let pd =
                            [0, 1, 2].map(|ax| b0 * dp[a][ax] + b1 * dp[b][ax] + b2 * dp[c][ax]);
                        let pushed = if let (Some((u1, v1)), Some((u2, v2))) = (bary_t1, bary_t2) {
                            let de1 = sub3(dp[b], dp[a]);
                            let de2 = sub3(dp[c], dp[a]);
                            Some((
                                [0, 1, 2].map(|ax| u1 * de1[ax] + v1 * de2[ax]),
                                [0, 1, 2].map(|ax| u2 * de1[ax] + v2 * de2[ax]),
                            ))
                        } else {
                            None
                        };
                        match pushed {
                            Some((pt1, pt2)) => (pd, nd, Some(pt1), Some(pt2)),
                            None if is_anchor => (pd, nd, None, None),
                            None => continue,
                        }
                    } else {
                        (p_can, n_can, Some(t1_can), Some(t2_can))
                    };
                    let p_w = prep.pose.transform_point(p_loc);
                    let n_w_canon = prep.pose.transform_normal(n_loc);
                    let Some((u, v, ahead)) = project_with_camera(&prep.cam, p_w, prep.aspect)
                    else {
                        continue;
                    };
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                        continue;
                    }
                    let Some(view_dir) = try_unit3(sub3(prep.cam.eye, p_w)) else {
                        continue;
                    };
                    let raw_cos = dot3(n_w_canon, view_dir);
                    let facing = if config.double_sided {
                        raw_cos.abs()
                    } else {
                        raw_cos
                    };
                    if facing < config.min_view_cos {
                        continue;
                    }
                    let ow = prep.width;
                    let oh = prep.height;
                    if ow == 0 || oh == 0 {
                        continue;
                    }
                    let px = u * ow as f64;
                    let py = v * oh as f64;
                    let slope_tol = config.depth_tol_rel + 0.02 * (1.0 - facing.clamp(0.0, 1.0));
                    let ix = (px - 0.5).round().clamp(0.0, (ow - 1) as f64) as usize;
                    let iy = (py - 0.5).round().clamp(0.0, (oh - 1) as f64) as usize;
                    let z_ref = prep.zbuf[iy * ow + ix];
                    if z_ref.is_finite()
                        && ahead > f64::from(z_ref) * (1.0 + slope_tol) + config.depth_tol_abs
                    {
                        continue;
                    }
                    let z_anchor = if z_ref.is_finite() {
                        f64::from(z_ref).min(ahead)
                    } else {
                        ahead
                    };
                    let depth_margin_base = (z_anchor * slope_tol + config.depth_tol_abs)
                        .max(8.0 * f64::from(f32::EPSILON) * z_anchor.max(1.0));

                    let jac_and_slope = if let (Some(tl1), Some(tl2)) = (t1_loc, t2_loc) {
                        let t1_w = prep.pose.transform_vector(tl1);
                        let t2_w = prep.pose.transform_vector(tl2);
                        camera_pullback_jacobian(
                            &prep.cam,
                            p_w,
                            t1_w,
                            t2_w,
                            (ow, oh),
                            (1, 1),
                            prep.aspect,
                        )
                        .map(|j_t| {
                            let dz_t1 = dot3(t1_w, prep.cam.forward);
                            let dz_t2 = dot3(t2_w, prep.cam.forward);
                            let slope =
                                depth_slope_per_px(j_t, dz_t1, dz_t2, 0.25 * ahead.max(1.0))
                                    .unwrap_or((0.0, 0.0));
                            (j_t, slope)
                        })
                    } else {
                        None
                    };

                    if is_anchor {
                        let (dz_dpx, dz_dpy) = jac_and_slope.map_or((0.0, 0.0), |(_, s)| s);
                        let plane = DepthPlane {
                            px,
                            py,
                            ahead,
                            dz_dpx,
                            dz_dpy,
                            margin: depth_margin_base,
                        };
                        anchor_luma = sample_luma_bilinear_depth_gated(prep, px, py, plane, false);
                        continue;
                    }

                    let Some((j_t, (dz_dpx, dz_dpy))) = jac_and_slope else {
                        continue;
                    };
                    let plane = DepthPlane {
                        px,
                        py,
                        ahead,
                        dz_dpx,
                        dz_dpy,
                        margin: depth_margin_base,
                    };
                    let (Some(ic), Some(ixp), Some(ixm), Some(iyp), Some(iym)) = (
                        sample_luma_bilinear_depth_gated(prep, px, py, plane, true),
                        sample_luma_bilinear_depth_gated(prep, px + 1.0, py, plane, true),
                        sample_luma_bilinear_depth_gated(prep, px - 1.0, py, plane, true),
                        sample_luma_bilinear_depth_gated(prep, px, py + 1.0, plane, true),
                        sample_luma_bilinear_depth_gated(prep, px, py - 1.0, plane, true),
                    ) else {
                        continue;
                    };
                    let grad_px = [0.5 * (ixp - ixm), 0.5 * (iyp - iym)];
                    let Some(j_n) = project_world_step_px(prep, p_w, n_w_canon) else {
                        continue;
                    };
                    let g1 = grad_px[0] * j_t[0][0] + grad_px[1] * j_t[1][0];
                    let g2 = grad_px[0] * j_t[0][1] + grad_px[1] * j_t[1][1];
                    let gn = grad_px[0] * j_n[0] + grad_px[1] * j_n[1];
                    let g_t_can = [0, 1, 2].map(|ax| g1 * t1_can[ax] + g2 * t2_can[ax]);
                    let weight = footprint_weight(facing, border_weight(u, v), ahead);
                    if weight > 0.0
                        && weight.is_finite()
                        && g_t_can.iter().all(|v| v.is_finite())
                        && gn.is_finite()
                    {
                        obs_buf.push(ViewGrad {
                            luma: ic,
                            g_t_can,
                            g_n: gn,
                            weight,
                        });
                    }
                }

                let (ref_luma, pair_cnt) = match ref_mode {
                    DisplacementReference::Consensus => {
                        if obs_buf.len() < 2 {
                            return empty;
                        }
                        let rl = if used_fallback_sheaf {
                            let mut lw = 0.0f64;
                            let mut ws = 0.0f64;
                            for v in obs_buf.iter() {
                                lw += v.weight * v.luma;
                                ws += v.weight;
                            }
                            if !ws.is_finite() || ws <= 1e-15 {
                                return empty;
                            }
                            lw / ws
                        } else {
                            let c = projection.linear_rgb[idx];
                            luma709([f64::from(c[0]), f64::from(c[1]), f64::from(c[2])])
                        };
                        (rl, obs_buf.len())
                    }
                    DisplacementReference::Anchor(_) => {
                        let Some(al) = anchor_luma else {
                            return empty;
                        };
                        if obs_buf.is_empty() {
                            return empty;
                        }
                        (al, obs_buf.len() + 1)
                    }
                };
                if !ref_luma.is_finite() {
                    return empty;
                }

                let mut h_sym = [0.0f64; 6];
                let mut b_vec = [0.0f64; 3];
                let mut hn = 0.0f64;
                let mut bn = 0.0f64;
                let mut w_sum = 0.0f64;
                let mut slip_sq_sum = 0.0f64;
                let mut slip_w_sum = 0.0f64;

                for v in obs_buf.iter() {
                    let r = v.luma - ref_luma;
                    let w = v.weight;
                    let g = v.g_t_can;
                    w_sum += w;
                    h_sym[0] += w * g[0] * g[0];
                    h_sym[1] += w * g[0] * g[1];
                    h_sym[2] += w * g[0] * g[2];
                    h_sym[3] += w * g[1] * g[1];
                    h_sym[4] += w * g[1] * g[2];
                    h_sym[5] += w * g[2] * g[2];
                    b_vec[0] += w * r * g[0];
                    b_vec[1] += w * r * g[1];
                    b_vec[2] += w * r * g[2];
                    hn += w * v.g_n * v.g_n;
                    bn += w * r * v.g_n;
                    let g2_norm = dot3(g, g);
                    if g2_norm > 1e-12 && g2_norm.is_finite() {
                        let slip = (r.abs() * g2_norm.sqrt() / (g2_norm + lambda)).min(max_disp);
                        slip_sq_sum += w * slip * slip;
                        slip_w_sum += w;
                    }
                }
                if !w_sum.is_finite() || w_sum <= 1e-15 {
                    return empty;
                }
                let slip_rms = if slip_w_sum.is_finite() && slip_w_sum > 1e-15 {
                    (slip_sq_sum / slip_w_sum).max(0.0).sqrt().min(max_disp) as f32
                } else {
                    0.0
                };
                TexelAccum {
                    p_can,
                    step_world,
                    n_can,
                    t1_can,
                    t2_can,
                    h_sym,
                    b_vec,
                    hn,
                    bn,
                    w_sum,
                    slip_rms,
                    pairs: pair_cnt.min(u16::MAX as usize) as u16,
                }
            },
        )
        .collect();

    struct TexelDispOut {
        disp_world: [f32; 2],
        disp_uv: [f32; 2],
        slip_rms: f32,
        normal_offset: f32,
        condition: f32,
        pairs: u16,
    }

    let win = config.window_radius as isize;
    let per_texel: Vec<TexelDispOut> = (0..npix)
        .into_par_iter()
        .map(|idx| {
            let center = accums[idx];
            if center.pairs < 2 || !center.w_sum.is_finite() || center.w_sum <= 1e-15 {
                return TexelDispOut {
                    disp_world: [0.0; 2],
                    disp_uv: [0.0; 2],
                    slip_rms: 0.0,
                    normal_offset: 0.0,
                    condition: 0.0,
                    pairs: 0,
                };
            }
            let cx = (idx % aw) as isize;
            let cy = (idx / aw) as isize;
            let mut h_sym = [0.0f64; 6];
            let mut b_vec = [0.0f64; 3];
            let mut hn = 0.0f64;
            let mut bn = 0.0f64;
            let mut w_tot = 0.0f64;
            for dy in -win..=win {
                let ny = cy + dy;
                if ny < 0 || ny >= ah as isize {
                    continue;
                }
                let row = ny as usize * aw;
                for dx in -win..=win {
                    let nx = cx + dx;
                    if nx < 0 || nx >= aw as isize {
                        continue;
                    }
                    let nb = accums[row + nx as usize];
                    if nb.pairs < 2 || !nb.w_sum.is_finite() || nb.w_sum <= 1e-15 {
                        continue;
                    }
                    if dot3(nb.n_can, center.n_can) < 0.7 {
                        continue;
                    }
                    if dx != 0 || dy != 0 {
                        let max_dist = 2.5
                            * (dx as f64).hypot(dy as f64)
                            * center.step_world.max(nb.step_world).max(1e-6);
                        if norm3(sub3(nb.p_can, center.p_can)) > max_dist {
                            continue;
                        }
                    }
                    // Smooth Gaussian-like spatial kernel over the pooling patch.
                    let sw = if dx == 0 && dy == 0 {
                        1.0
                    } else {
                        (-0.5 * ((dx * dx + dy * dy) as f64) / (win.max(1) as f64)).exp()
                    };
                    for k in 0..6 {
                        h_sym[k] += sw * nb.h_sym[k];
                    }
                    for k in 0..3 {
                        b_vec[k] += sw * nb.b_vec[k];
                    }
                    hn += sw * nb.hn;
                    bn += sw * nb.bn;
                    w_tot += sw * nb.w_sum;
                }
            }
            let inv_w = 1.0 / w_tot.max(1e-15);
            let h00 = sym3_quad(h_sym, center.t1_can, center.t1_can) * inv_w;
            let h01 = sym3_quad(h_sym, center.t1_can, center.t2_can) * inv_w;
            let h11 = sym3_quad(h_sym, center.t2_can, center.t2_can) * inv_w;
            let b0_eq = dot3(b_vec, center.t1_can) * inv_w;
            let b1_eq = dot3(b_vec, center.t2_can) * inv_w;
            hn *= inv_w;
            bn *= inv_w;

            let cond = sym2_condition_f64(h00, h01, h11);

            let r00 = h00 + lambda;
            let r11 = h11 + lambda;
            let r_scale = r00.abs().max(r11.abs()).max(h01.abs());
            let (mut ds1, mut ds2) = if r_scale > 0.0 && r_scale.is_finite() {
                let inv_r = 1.0 / r_scale;
                let a_s = r00 * inv_r;
                let b_s = h01 * inv_r;
                let d_s = r11 * inv_r;
                let rhs0 = b0_eq * inv_r;
                let rhs1 = b1_eq * inv_r;
                let det_s = a_s * d_s - b_s * b_s;
                if det_s > 1e-14 && det_s.is_finite() {
                    (
                        -(d_s * rhs0 - b_s * rhs1) / det_s,
                        -(-b_s * rhs0 + a_s * rhs1) / det_s,
                    )
                } else {
                    (0.0, 0.0)
                }
            } else {
                (0.0, 0.0)
            };
            if !(ds1.is_finite() && ds2.is_finite()) {
                ds1 = 0.0;
                ds2 = 0.0;
            }
            let d_mag = ds1.hypot(ds2);
            if d_mag > max_disp {
                let s = max_disp / d_mag;
                ds1 *= s;
                ds2 *= s;
            }

            let ti_u = owner_tri[idx] as usize;
            let disp_uv = if let Some((du_c, dv_c)) = canon_uv_tangents[ti_u] {
                let dp = [0, 1, 2].map(|ax| ds1 * center.t1_can[ax] + ds2 * center.t2_can[ax]);
                let m00 = dot3(du_c, du_c);
                let m01 = dot3(du_c, dv_c);
                let m11 = dot3(dv_c, dv_c);
                let mdet = m00 * m11 - m01 * m01;
                if m00 > 1e-24 && m11 > 1e-24 && mdet.is_finite() && mdet > 1e-12 * m00 * m11 {
                    let rhs0 = dot3(dp, du_c);
                    let rhs1 = dot3(dp, dv_c);
                    let du_norm = (m11 * rhs0 - m01 * rhs1) / mdet;
                    let dv_norm = (-m01 * rhs0 + m00 * rhs1) / mdet;
                    let u_px = (du_norm * aw as f64) as f32;
                    let v_px = (dv_norm * ah as f64) as f32;
                    if u_px.is_finite() && v_px.is_finite() {
                        [u_px, v_px]
                    } else {
                        [0.0, 0.0]
                    }
                } else {
                    [0.0, 0.0]
                }
            } else {
                [0.0, 0.0]
            };

            let dn = (-bn / (hn + lambda_n)).clamp(-max_disp, max_disp);
            TexelDispOut {
                disp_world: [ds1 as f32, ds2 as f32],
                disp_uv,
                slip_rms: center.slip_rms,
                normal_offset: if dn.is_finite() { dn as f32 } else { 0.0 },
                condition: cond as f32,
                pairs: center.pairs,
            }
        })
        .collect();

    let mut displacement_world = vec![[0.0f32; 2]; npix];
    let mut displacement_uv = vec![[0.0f32; 2]; npix];
    let mut slip_rms = vec![0.0f32; npix];
    let mut normal_offset = vec![0.0f32; npix];
    let mut condition = vec![0.0f32; npix];
    let mut pair_count = vec![0u16; npix];
    let mut ghosting_u8 = vec![0u8; npix];
    let mut slips_eval = Vec::new();
    let mut evaluated_texels = 0usize;
    let mut well_conditioned_texels = 0usize;
    let mut ghosted_texels = 0usize;
    let mut slip_sum = 0.0f64;
    let mut max_slip_world = 0.0f64;
    let mut abs_dn_sum = 0.0f64;
    let inv_scale = 1.0 / config.ghosting_scale_world;

    for (idx, item) in per_texel.iter().enumerate() {
        displacement_world[idx] = item.disp_world;
        displacement_uv[idx] = item.disp_uv;
        slip_rms[idx] = item.slip_rms;
        normal_offset[idx] = item.normal_offset;
        condition[idx] = item.condition;
        pair_count[idx] = item.pairs;
        if item.pairs >= 2 {
            evaluated_texels += 1;
            let s = f64::from(item.slip_rms);
            slips_eval.push(s);
            slip_sum += s;
            max_slip_world = max_slip_world.max(s);
            abs_dn_sum += f64::from(item.normal_offset).abs();
            if item.condition >= 0.1 {
                well_conditioned_texels += 1;
            }
            if s >= config.ghosting_threshold_world {
                ghosted_texels += 1;
            }
            ghosting_u8[idx] = ((s * inv_scale).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }

    let (mean_slip_world, p95_slip_world, mean_abs_normal_offset) = if evaluated_texels > 0 {
        slips_eval.sort_by(f64::total_cmp);
        let p95_idx = ((slips_eval.len() - 1) * 95) / 100;
        (
            slip_sum / evaluated_texels as f64,
            slips_eval[p95_idx],
            abs_dn_sum / evaluated_texels as f64,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    Ok(TangentialDisplacementResult {
        width: projection.width,
        height: projection.height,
        displacement_world,
        displacement_uv,
        slip_rms,
        normal_offset,
        condition,
        pair_count,
        ghosting_u8,
        evaluated_texels,
        well_conditioned_texels,
        ghosted_texels,
        mean_slip_world,
        p95_slip_world,
        max_slip_world,
        mean_abs_normal_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{project_multiframe_uv, ProjectionConfig, WorldCameraKey};

    #[test]
    fn shadow_albedo_removes_cast_soft_shadow_with_explicit_and_refined_light() {
        // Vertical back wall at z = 1.0 (UV [0, 1]^2, normal pointing toward -Z) with an overhead/
        // frontal blocker quad at z = 0.0 covering x <= 0.0 casting a cast shadow onto the left
        // half of the wall under a key light along [0, 0, -1].
        let positions = vec![
            [-0.8, -0.6, 1.0],
            [0.8, -0.6, 1.0],
            [0.8, 0.6, 1.0],
            [-0.8, 0.6, 1.0],
            // Blocker mapped to empty off-edge tiny UV so wall occupies nearly the whole atlas.
            [-0.8, -0.6, 0.0],
            [0.0, -0.6, 0.0],
            [0.0, 0.6, 0.0],
            [-0.8, 0.6, 0.0],
        ];
        let uvs = vec![
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.001, 0.0],
            [0.001, 0.001],
            [0.0, 0.001],
        ];
        // Explicit normals facing `-Z` so `dot(n, key_dir) = 1.0`.
        let normals = vec![[0.0, 0.0, -1.0]; 8];
        let triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let mesh = ProjectionMeshRef {
            positions: &positions,
            normals: Some(&normals),
            uvs: &uvs,
            triangles: &triangles,
        };
        let bvh = TriangleBvh::build(&positions, &triangles);
        let key_dir = [0.0, 0.0, -1.0];
        let true_amb = [0.25, 0.28, 0.32];
        let true_key = [0.75, 0.72, 0.68];
        let true_albedo = [0.60, 0.45, 0.35];
        let (aw, ah) = (48usize, 32usize);
        let alpha = 4.0f64.to_radians();
        let mut linear_rgb = vec![[0.0f32; 3]; aw * ah];
        let precision = vec![2.0f32; aw * ah];
        let residual = vec![0.0f32; aw * ah];
        let obs_count = vec![1u16; aw * ah];
        for ty in 0..ah {
            for tx in 0..aw {
                let u = (tx as f64 + 0.5) / aw as f64;
                let v = (ty as f64 + 0.5) / ah as f64;
                let wx = -0.8 + 1.6 * u;
                let wy = -0.6 + 1.2 * v;
                let vis =
                    bvh.cone_visibility([wx, wy, 1.0], key_dir, key_dir, key_dir, alpha, 32, 1e-3);
                let idx = ty * aw + tx;
                linear_rgb[idx] = [0, 1, 2]
                    .map(|ch| (true_albedo[ch] * (true_amb[ch] + vis * true_key[ch])) as f32);
            }
        }
        let dummy_proj = ProjectionResult {
            width: aw as u32,
            height: ah as u32,
            rgb_u8: vec![0; aw * ah * 3],
            linear_rgb,
            filled_rgb_u8: None,
            filled_linear_rgb: None,
            precision,
            residual,
            observation_count: obs_count,
            anisotropy: vec![[1.0, 0.0, 1.0]; aw * ah],
            trust_u8: vec![255; aw * ah],
            specular_rgb_u8: None,
            specular_gain: 0.0,
            specular_dir_world: [0.0; 3],
            specular_exponent: 0.0,
            sheaf: super::super::SheafHarmonization::identity(1),
            total_mesh_texels: aw * ah,
            observed_texels: aw * ah,
            unobserved_texels: 0,
            observed_ratio: 1.0,
        };

        // Case A: explicit physical irradiance recovers exact albedo across shadow & lit regions.
        let cfg_exact = ShadowAlbedoConfig {
            key_to_light_dir: Some(key_dir),
            key_rgb: Some(true_key),
            ambient_rgb: Some(true_amb),
            light_angular_radius_deg: 4.0,
            shadow_rays: 32,
            ..Default::default()
        };
        let exact = separate_shadow_albedo(mesh, &dummy_proj, None, &cfg_exact).expect("exact");
        assert!(exact.shadowed_ratio > 0.4 && exact.shadowed_ratio < 0.6);
        let shadow_idx = 16 * aw + 8;
        let lit_idx = 16 * aw + 38;
        assert!(exact.visibility[shadow_idx] < 0.05);
        assert!(exact.visibility[lit_idx] > 0.95);
        for ch in 0..3 {
            assert!(
                (f64::from(exact.albedo_linear[shadow_idx][ch]) - true_albedo[ch]).abs() < 1e-3,
                "shadow ch {ch}: {}",
                exact.albedo_linear[shadow_idx][ch]
            );
            assert!(
                (f64::from(exact.albedo_linear[lit_idx][ch]) - true_albedo[ch]).abs() < 1e-3,
                "lit ch {ch}: {}",
                exact.albedo_linear[lit_idx][ch]
            );
        }

        // Case B: unknown intensities — 2x2 NNLS refines ambient/key ratio solely from flat-plane
        // shadow contrast so shadowed and sunlit halves equalize cleanly AND per-channel lit
        // normalization preserves exact surface hue instead of bleaching to grey!
        let cfg_auto = ShadowAlbedoConfig {
            key_to_light_dir: Some(key_dir),
            light_angular_radius_deg: 4.0,
            shadow_rays: 32,
            refine_light_from_visibility: true,
            ..Default::default()
        };
        let auto = separate_shadow_albedo(mesh, &dummy_proj, None, &cfg_auto).expect("auto");
        for ch in 0..3 {
            let diff = (auto.albedo_linear[shadow_idx][ch] - auto.albedo_linear[lit_idx][ch]).abs();
            assert!(
                diff < 1e-3,
                "auto NNLS failed to equalize shadow vs lit on ch {ch}: shadow={} lit={}",
                auto.albedo_linear[shadow_idx][ch],
                auto.albedo_linear[lit_idx][ch]
            );
            // Because `true_amb + true_key == [1, 1, 1]` on fully sunlit texels (`s == 1`),
            // per-channel lit normalization recovers the true chromatic albedo directly.
            assert!(
                (f64::from(auto.albedo_linear[lit_idx][ch]) - true_albedo[ch]).abs() < 2e-2,
                "auto NNLS bleached hue on ch {ch}: got {} expected {}",
                auto.albedo_linear[lit_idx][ch],
                true_albedo[ch]
            );
        }

        // Case C: partial explicit overrides scale via the dimensionless NNLS ratio `k/a` instead
        // of mixing physical irradiance with albedo-scaled radiance `rho * E`.
        let cfg_amb_only = ShadowAlbedoConfig {
            key_to_light_dir: Some(key_dir),
            ambient_rgb: Some(true_amb),
            light_angular_radius_deg: 4.0,
            shadow_rays: 32,
            refine_light_from_visibility: true,
            ..Default::default()
        };
        let amb_only =
            separate_shadow_albedo(mesh, &dummy_proj, None, &cfg_amb_only).expect("amb_only");
        let cfg_key_only = ShadowAlbedoConfig {
            key_to_light_dir: Some(key_dir),
            key_rgb: Some(true_key),
            light_angular_radius_deg: 4.0,
            shadow_rays: 32,
            refine_light_from_visibility: true,
            ..Default::default()
        };
        let key_only =
            separate_shadow_albedo(mesh, &dummy_proj, None, &cfg_key_only).expect("key_only");
        for ch in 0..3 {
            assert!(
                (amb_only.estimated_key_rgb[ch] - true_key[ch]).abs() < 1e-2,
                "partial ambient override key ch {ch}: got {} expected {}",
                amb_only.estimated_key_rgb[ch],
                true_key[ch]
            );
            assert!(
                (key_only.estimated_ambient_rgb[ch] - true_amb[ch]).abs() < 1e-2,
                "partial key override ambient ch {ch}: got {} expected {}",
                key_only.estimated_ambient_rgb[ch],
                true_amb[ch]
            );
        }
    }

    #[test]
    fn tangential_displacement_recovers_anchor_shift_and_flags_symmetric_depth_ghosting() {
        // Planar textured quad at z = 1.0 (UV [0, 1]^2, explicit normal `-Z`).
        let hw = 0.6;
        let hh = 0.6;
        let make_mesh_pos = |z: f64| vec![[-hw, -hh, z], [hw, -hh, z], [hw, hh, z], [-hw, hh, z]];
        let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let normals = vec![[0.0, 0.0, -1.0]; 4];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];

        let pattern = |wx: f64, wy: f64| -> [f64; 3] {
            let v = 0.5
                + 0.25 * (wx * 7.0).sin() * (wy * 6.0).cos()
                + 0.18 * (wx * 4.2 + wy * 5.3).cos();
            let c = v.clamp(0.05, 0.95);
            [c, c, c]
        };
        let render = |cam_key: WorldCameraKey, true_z: f64, shift_x: f64, shift_y: f64| {
            let (w, h) = (160u32, 160u32);
            let cam = cam_key.to_gauge_camera(1.0);
            let mut rgb = vec![0u8; (w * h * 3) as usize];
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let u = (x as f64 + 0.5) / f64::from(w);
                    let v = (y as f64 + 0.5) / f64::from(h);
                    let rx = (u - cam.center.0) / cam.focal;
                    let ry = (v - cam.center.1) / cam.focal;
                    let ray =
                        [0, 1, 2].map(|a| cam.forward[a] + rx * cam.right[a] + ry * cam.down[a]);
                    let t = (true_z - cam.eye[2]) / ray[2];
                    let wx = cam.eye[0] + t * ray[0] - shift_x;
                    let wy = cam.eye[1] + t * ray[1] - shift_y;
                    let c = pattern(wx, wy);
                    let i = (y * w as usize + x) * 3;
                    rgb[i] = linear_to_srgb_u8(c[0] as f32);
                    rgb[i + 1] = linear_to_srgb_u8(c[1] as f32);
                    rgb[i + 2] = linear_to_srgb_u8(c[2] as f32);
                }
            }
            FrameObservation {
                width: w,
                height: h,
                rgb_u8: rgb,
                camera: cam_key,
                object_pose: None,
                valid_mask: None,
                deformed_positions: None,
            }
        };

        let cam_l = WorldCameraKey {
            x: -0.22,
            fov: 45.0,
            ..Default::default()
        };
        let cam_r = WorldCameraKey {
            x: 0.22,
            fov: 45.0,
            ..Default::default()
        };
        let obs_true = vec![render(cam_l, 1.0, 0.0, 0.0), render(cam_r, 1.0, 0.0, 0.0)];

        let proj_cfg = ProjectionConfig {
            fit_specular: false,
            ..Default::default()
        };

        // 1) Aligned proxy (`z = 1.0`) has near-zero slip & near-zero normal offset.
        let pos_ok = make_mesh_pos(1.0);
        let mesh_ok = ProjectionMeshRef {
            positions: &pos_ok,
            normals: Some(&normals),
            uvs: &uvs,
            triangles: &triangles,
        };
        let baked_ok = project_multiframe_uv(mesh_ok, &obs_true, 40, 40, &proj_cfg).unwrap();
        let disp_ok = estimate_tangential_displacement(
            mesh_ok,
            &obs_true,
            &baked_ok,
            &DisplacementConfig::default(),
        )
        .unwrap();
        assert!(disp_ok.evaluated_texels > 400);
        assert!(
            disp_ok.mean_slip_world < 0.002,
            "aligned mean slip too high: {}",
            disp_ok.mean_slip_world
        );

        // 2) Misaligned proxy (`z = 1.06`, i.e. 0.06 too far away along +Z / -normal): symmetric
        // stereo views produce strong slip_rms and coherent signed `normal_offset` pointing back
        // toward `z = 1.0` (`+normal = -Z`).
        let pos_bad = make_mesh_pos(1.06);
        let mesh_bad = ProjectionMeshRef {
            positions: &pos_bad,
            normals: Some(&normals),
            uvs: &uvs,
            triangles: &triangles,
        };
        let baked_bad = project_multiframe_uv(mesh_bad, &obs_true, 40, 40, &proj_cfg).unwrap();
        let disp_bad = estimate_tangential_displacement(
            mesh_bad,
            &obs_true,
            &baked_bad,
            &DisplacementConfig::default(),
        )
        .unwrap();
        assert!(
            disp_bad.mean_slip_world > disp_ok.mean_slip_world * 4.0,
            "expected ghosted slip >> aligned slip: bad={} ok={}",
            disp_bad.mean_slip_world,
            disp_ok.mean_slip_world
        );
        assert!(disp_bad.ghosted_texels > disp_ok.ghosted_texels);
        let mut dn_sum = 0.0;
        let mut dn_cnt = 0usize;
        for (i, &p) in disp_bad.pair_count.iter().enumerate() {
            if p >= 2 {
                dn_sum += f64::from(disp_bad.normal_offset[i]);
                dn_cnt += 1;
            }
        }
        let mean_dn = dn_sum / dn_cnt as f64;
        assert!(
            mean_dn > 0.005,
            "expected positive normal_offset toward camera (-Z), got {mean_dn}"
        );

        // 2b) Identity `deformed_positions == pos_bad` with explicit normals opposing geometric
        // triangle winding (`+Z` winding vs `-Z` explicit normal) must preserve the exact sign of
        // `normal_offset`.
        let obs_deformed_id: Vec<FrameObservation> = obs_true
            .iter()
            .cloned()
            .map(|mut o| {
                o.deformed_positions = Some(pos_bad.clone());
                o
            })
            .collect();
        let disp_def = estimate_tangential_displacement(
            mesh_bad,
            &obs_deformed_id,
            &baked_bad,
            &DisplacementConfig::default(),
        )
        .unwrap();
        let mut dn_def_sum = 0.0;
        let mut dn_def_cnt = 0usize;
        for (i, &p) in disp_def.pair_count.iter().enumerate() {
            if p >= 2 {
                dn_def_sum += f64::from(disp_def.normal_offset[i]);
                dn_def_cnt += 1;
            }
        }
        let mean_dn_def = dn_def_sum / dn_def_cnt.max(1) as f64;
        assert!(
            (mean_dn_def - mean_dn).abs() < 1e-4 && mean_dn_def > 0.005,
            "identity deformed_positions flipped or drifted normal_offset: def={mean_dn_def} rigid={mean_dn}"
        );

        // 3) Anchor-mode coherent tangential shift: frame 1 pattern shifted by `dx = +0.025`.
        let obs_shift = vec![
            render(WorldCameraKey::default(), 1.0, 0.0, 0.0),
            render(WorldCameraKey::default(), 1.0, 0.025, 0.0),
        ];
        let baked_shift = project_multiframe_uv(mesh_ok, &obs_shift, 40, 40, &proj_cfg).unwrap();
        let disp_shift = estimate_tangential_displacement(
            mesh_ok,
            &obs_shift,
            &baked_shift,
            &DisplacementConfig {
                reference: DisplacementReference::Anchor(0),
                regularization: 1e-4,
                ..Default::default()
            },
        )
        .unwrap();
        // `I1(x) = pattern(x - dx)` so `I1(x + dx) == I0(x)` -> `ds1` points near `+0.025`.
        let mut ds1_sum = 0.0;
        let mut ds1_cnt = 0usize;
        for i in 0..disp_shift.pair_count.len() {
            if disp_shift.pair_count[i] >= 2 && disp_shift.condition[i] >= 0.05 {
                ds1_sum += f64::from(disp_shift.displacement_world[i][0]);
                ds1_cnt += 1;
            }
        }
        let mean_ds1 = ds1_sum / ds1_cnt.max(1) as f64;
        assert!(
            (mean_ds1 - 0.025).abs() < 0.01,
            "expected anchor tangent shift near +0.025, got {mean_ds1} (n={ds1_cnt})"
        );
    }
}
