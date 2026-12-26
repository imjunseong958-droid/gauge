//! Native 3D sparse volumetric rendering (`.gvdb` and OpenUSD `UsdVolVolume`) inside
//! `gauge-compose`'s 3D scene, camera, lighting, and Z-buffer pipeline.
//!
//! Delegates all CPU Amanatides–Woo 3D DDA raymarching to [`gauge_raster::volume`] and GPU
//! raymarching to [`gauge_gpu::Gpu::raymarch_sparse_volume_with_fluence`] (`volume.wgsl`),
//! returning `(Image, Vec<f32> depth, Within)` for seamless Z-occlusion with 3D meshes.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use gauge_gpu::Gpu;
use gauge_interchange::gvdb::{read_gvdb, GvdbArchive};
use gauge_raster::volume::{
    blackbody_linear_rec709, raymarch_sparse_volume_cpu_with_hooks, DenseFluenceView,
    SparseVolumeView, VolumeRaymarchParams, VolumeShadeMode,
};

use super::mesh::Shade;
use super::*;

type VolumeCacheEntry = (String, (u64, SystemTime, Arc<GvdbArchive>));

fn volume_cache() -> &'static Mutex<Vec<VolumeCacheEntry>> {
    static CACHE: OnceLock<Mutex<Vec<VolumeCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn resolve_gvdb_path(path: &str) -> std::result::Result<Option<PathBuf>, String> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".gvdb") {
        return Ok(Some(PathBuf::from(path)));
    }
    if lower.ends_with(".usda") {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        if text.contains("def Mesh") || !text.contains("def Volume") {
            return Ok(None);
        }
        let vols = gauge_interchange::usd::read_usda_volumes(&text).map_err(|e| e.to_string())?;
        if let Some(first) = vols.first() {
            let p = Path::new(&first.file_path);
            let resolved = if p.is_absolute() {
                p.to_path_buf()
            } else {
                Path::new(path)
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(p)
            };
            return Ok(Some(resolved));
        }
    }
    Ok(None)
}

/// Load and mtime-cache a `.gvdb` sparse volume archive (directly or via a `def Volume` `.usda`).
/// Returns `Ok(None)` when `path` is a normal triangle mesh (`.glb`/`.gltf`/mesh `.usda`).
pub(super) fn loaded_volume(path: &str) -> std::result::Result<Option<Arc<GvdbArchive>>, String> {
    let Some(gvdb_path) = resolve_gvdb_path(path)? else {
        return Ok(None);
    };
    let key = gvdb_path.to_string_lossy().into_owned();
    let meta = std::fs::metadata(&gvdb_path)
        .map_err(|e| format!("reading volume `{}`: {e}", gvdb_path.display()))?;
    let stamp = (
        meta.len(),
        meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
    );

    let mut cache = volume_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(idx) = cache.iter().position(|(k, _)| k == &key) {
        if cache[idx].1 .0 == stamp.0 && cache[idx].1 .1 == stamp.1 {
            return Ok(Some(cache[idx].1 .2.clone()));
        }
        cache.remove(idx);
    }
    let bytes = std::fs::read(&gvdb_path)
        .map_err(|e| format!("reading volume `{}`: {e}", gvdb_path.display()))?;
    let archive = Arc::new(read_gvdb(&bytes).map_err(|e| e.to_string())?);
    if cache.len() >= 16 {
        cache.remove(0);
    }
    cache.push((key, (stamp.0, stamp.1, archive.clone())));
    Ok(Some(archive))
}

#[inline]
fn invert_3x3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-18 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            c00 * inv,
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            c01 * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv,
        ],
        [
            c02 * inv,
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

#[inline]
fn mul3x3(m: [[f64; 3]; 3], v: Vector) -> Vector {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn tight_within(depth: &[f32], w: usize, h: usize) -> Within {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for py in 0..h {
        let row = &depth[py * w..(py + 1) * w];
        for (px, &d) in row.iter().enumerate() {
            if d.is_finite() {
                x0 = x0.min(px);
                x1 = x1.max(px + 1);
                y0 = y0.min(py);
                y1 = y1.max(py + 1);
            }
        }
    }
    if x0 < x1 && y0 < y1 {
        Within {
            columns: x0..x1,
            rows: y0..y1,
        }
    } else {
        Within {
            columns: 0..0,
            rows: 0..0,
        }
    }
}

/// Raymarch a `.gvdb` sparse volume inside `gauge-compose`'s 3D scene using the sequence's camera,
/// lights, clip placement, and Z-buffer depth convention (`ahead` along `camera.forward` in pixels).
pub(super) fn draw_volume(
    scene: &Scene,
    plan: &ClipPlan,
    placement: &Placement,
    (w, h): (usize, usize),
    shade: Shade,
    archive: &GvdbArchive,
    gpu: Option<&Gpu>,
) -> (Image, Vec<f32>, Within) {
    let mut out = Image::new(w, h);
    let depth = vec![f32::INFINITY; w * h];
    let empty = Within {
        columns: 0..0,
        rows: 0..0,
    };
    let Some(density) = archive
        .get("density")
        .or_else(|| archive.grids.values().next())
    else {
        return (out, depth, empty);
    };
    let temperature = archive.get("temperature");

    let clip_size = (f64::from(plan.size.0), f64::from(plan.size.1));
    let plane = Plane::of(scene, plan, clip_size, placement);
    let space = Affine3 {
        x: times(plane.across, clip_size.1),
        y: times(plane.down, clip_size.1),
        z: times(plane.normal, plane.pixel_size() * clip_size.1),
        t: plane.middle,
    };
    let clip_height = match param(&plan.clip, "height") {
        Param::Static(Value::Number(v)) if v.is_finite() && v > 1e-4 => v,
        _ => 0.7,
    };

    let (vlo, vhi) = density.world_bounds();
    let vcenter = [
        0.5 * f64::from(vlo[0] + vhi[0]),
        0.5 * f64::from(vlo[1] + vhi[1]),
        0.5 * f64::from(vlo[2] + vhi[2]),
    ];
    let vspan_y = f64::from(vhi[1] - vlo[1]).max(1e-4);
    let s_vol_to_local = clip_height / vspan_y;
    let s_local_to_vol = 1.0 / s_vol_to_local;

    let m_cols_as_rows = [
        [space.x[0], space.y[0], space.z[0]],
        [space.x[1], space.y[1], space.z[1]],
        [space.x[2], space.y[2], space.z[2]],
    ];
    let Some(inv_space) = invert_3x3(m_cols_as_rows) else {
        return (out, depth, empty);
    };

    let world_to_vol_point = |pw: Vector| -> [f32; 3] {
        let local = mul3x3(inv_space, minus(pw, space.t));
        [
            (local[0] * s_local_to_vol + vcenter[0]) as f32,
            (-local[1] * s_local_to_vol + vcenter[1]) as f32,
            (-local[2] * s_local_to_vol + vcenter[2]) as f32,
        ]
    };
    let world_to_vol_vec = |vw: Vector| -> [f32; 3] {
        let local = mul3x3(inv_space, vw);
        [
            (local[0] * s_local_to_vol) as f32,
            (-local[1] * s_local_to_vol) as f32,
            (-local[2] * s_local_to_vol) as f32,
        ]
    };
    let vol_to_world_point = |pv: [f32; 3]| -> Vector {
        let local = [0, 1, 2].map(|a| (f64::from(pv[a]) - vcenter[a]) * s_vol_to_local);
        let sides = add(times(space.x, local[0]), times(space.y, -local[1]));
        add(add(sides, times(space.z, -local[2])), space.t)
    };

    let mut ambient = [0.22f32, 0.25, 0.30];
    let mut key_dir_world: Vector = unit([0.5, -0.7, -0.5]);
    let mut key_color = [3.2f32, 3.1, 2.9];
    let (mut key_place, mut key_shadow) = (None, 0.0f32);
    if !scene.lights.is_empty() {
        ambient = [0.08, 0.09, 0.11];
        let mut found_dir = false;
        for light in &scene.lights {
            match light {
                Light::Ambient(c) => {
                    for ch in 0..3 {
                        ambient[ch] += c[ch];
                    }
                }
                Light::Directional(way, c, shadow, _) if !found_dir => {
                    key_shadow = *shadow;
                    key_dir_world = unit(times(*way, -1.0));
                    key_color = [c[0] * 3.0, c[1] * 3.0, c[2] * 3.0];
                    found_dir = true;
                }
                Light::Point(pos, c, shadow, _)
                | Light::Spot {
                    place: pos,
                    color: c,
                    shadow,
                    ..
                } if !found_dir => {
                    (key_place, key_shadow) = (Some(*pos), *shadow);
                    key_dir_world = unit(minus(*pos, space.t));
                    key_color = [c[0] * 3.0, c[1] * 3.0, c[2] * 3.0];
                    found_dir = true;
                }
                _ => {}
            }
        }
    }

    let mut ground = ambient.map(|light| light * 0.35);
    if scene.indirect.bounce.is_some() && !scene.lights.is_empty() {
        ambient = scene.all_around([0.0, -1.0, 0.0]);
        ground = scene.all_around([0.0, 1.0, 0.0]);
    }

    let ld_raw = world_to_vol_vec(key_dir_world);
    let ld_len = (ld_raw[0] * ld_raw[0] + ld_raw[1] * ld_raw[1] + ld_raw[2] * ld_raw[2])
        .sqrt()
        .max(1e-8);
    let light_dir_vol = [ld_raw[0] / ld_len, ld_raw[1] / ld_len, ld_raw[2] / ld_len];

    let cam = &scene.camera;
    let eye_vol = world_to_vol_point(cam.eye);
    let micro_step = (density.voxel_size * 0.65).max(1e-4);
    let extinction = 3.5f32;
    let phase_g = 0.35f32;
    let smoke_albedo = [0.76f32, 0.78, 0.82];

    let flat_id = match shade {
        Shade::Flat(c) | Shade::Cue(c) => Some(c),
        _ => None,
    };
    let is_depth_pass = matches!(shade, Shade::Near);

    // Cinema 3D multi-scattering RC-DSA fluence (GEODE 0006 accelerated when installed).
    let asked = param(&plan.clip, "multi_scatter");
    let cells_across = match asked {
        Param::Static(Value::Number(v)) if v >= 8.0 => v as usize,
        _ => 12,
    };
    let want_multi_scatter = !is_depth_pass
        && flat_id.is_none()
        && match asked {
            Param::Static(Value::Number(v)) => v > 0.0,
            _ => temperature.is_some() || scene.indirect.bounce.is_some(),
        };
    let meshes = scene.indirect.bounce.as_ref();
    let key_gets_to = |at: [f32; 3]| -> f32 {
        let Some(meshes) = meshes.filter(|_| key_shadow > 0.0) else {
            return 1.0;
        };
        let at = vol_to_world_point(at);
        let far = add(at, times(key_dir_world, 1e3 * scene.camera.height));
        1.0 - key_shadow * (1.0 - meshes.lets_through(at, key_place.unwrap_or(far)))
    };
    let gets_through = |a: [f32; 3], b: [f32; 3]| {
        meshes.map_or(1.0, |meshes| {
            meshes.lets_through(vol_to_world_point(a), vol_to_world_point(b))
        })
    };
    let around = gauge_sim::accel::VolumetricSurroundings {
        through: &gets_through,
        key: &key_gets_to,
    };
    let on_gpu = gpu.map(crate::sim_gpu::LightOnGpu);
    let multi_field = want_multi_scatter.then(|| {
        let dsa_cfg = gauge_sim::accel::VolumetricRcDsaConfig {
            extinction,
            smoke_albedo,
            phase_g,
            light_dir: light_dir_vol,
            light_radiance: key_color,
            sky_ambient: ambient,
            ground_ambient: ground,
            max_grid_dim: cells_across,
            max_sweeps: 8,
            ..gauge_sim::accel::VolumetricRcDsaConfig::default()
        };
        let emit_cb = temperature
            .map(|tg| move |wp: [f32; 3]| blackbody_linear_rec709(tg.sample_world(wp), 850.0, 1.8));
        gauge_sim::accel::solve_volumetric_rc_dsa_clumped(
            density,
            emit_cb
                .as_ref()
                .map(|cb| cb as &(dyn Fn([f32; 3]) -> [f32; 3] + Sync)),
            None,
            meshes.is_some().then_some(&around),
            &dsa_cfg,
            None,
            on_gpu
                .as_ref()
                .map(|on| on as &dyn gauge_sim::accel::VolumetricLightSolver),
        )
    });

    let (Ok(wu), Ok(hu)) = (u32::try_from(w), u32::try_from(h)) else {
        return (out, depth, empty);
    };
    let world_to_vol = [
        [
            (inv_space[0][0] * s_local_to_vol) as f32,
            (inv_space[0][1] * s_local_to_vol) as f32,
            (inv_space[0][2] * s_local_to_vol) as f32,
        ],
        [
            (-inv_space[1][0] * s_local_to_vol) as f32,
            (-inv_space[1][1] * s_local_to_vol) as f32,
            (-inv_space[1][2] * s_local_to_vol) as f32,
        ],
        [
            (-inv_space[2][0] * s_local_to_vol) as f32,
            (-inv_space[2][1] * s_local_to_vol) as f32,
            (-inv_space[2][2] * s_local_to_vol) as f32,
        ],
    ];
    let shade_mode = if flat_id.is_some() {
        VolumeShadeMode::FlatId
    } else if is_depth_pass {
        VolumeShadeMode::Depth
    } else {
        VolumeShadeMode::Picture
    };
    let params = VolumeRaymarchParams {
        width: wu,
        height: hu,
        cam_right: [
            cam.right[0] as f32,
            cam.right[1] as f32,
            cam.right[2] as f32,
        ],
        cam_down: [cam.down[0] as f32, cam.down[1] as f32, cam.down[2] as f32],
        cam_forward: [
            cam.forward[0] as f32,
            cam.forward[1] as f32,
            cam.forward[2] as f32,
        ],
        cam_center: [cam.center.0 as f32, cam.center.1 as f32],
        cam_focal: cam.focal as f32,
        cam_height: cam.height as f32,
        near_times_height: (NEAR * cam.height) as f32,
        eye_vol,
        world_to_vol,
        light_dir_vol,
        key_color,
        ambient,
        albedo: smoke_albedo,
        flat_id: flat_id.unwrap_or([0.0; 3]),
        shade_mode,
        micro_step,
        extinction,
        phase_g,
        shadow_steps: 8,
        blackbody_t0: 850.0,
        blackbody_scale: 1.8,
    };
    let fluence_view = multi_field.as_ref().map(|mf| DenseFluenceView {
        dims: [mf.dims[0] as u32, mf.dims[1] as u32, mf.dims[2] as u32],
        origin: mf.origin,
        voxel_size: mf.voxel_size,
        fluence_rgb: &mf.fluence_rgb,
    });

    if let Some(gpu) = gpu
        && let Some((gpu_px, gpu_depth)) = gpu.raymarch_sparse_volume_with_fluence(
            &params,
            SparseVolumeView::from_sparse(density),
            temperature.map(SparseVolumeView::from_sparse),
            fluence_view,
        )
    {
        let within = tight_within(&gpu_depth, w, h);
        out.px = gpu_px;
        return (out, gpu_depth, within);
    }

    let cpu_out = raymarch_sparse_volume_cpu_with_hooks(
        &params,
        density,
        temperature,
        fluence_view,
        meshes
            .is_some()
            .then_some(&key_gets_to as &(dyn Fn([f32; 3]) -> f32 + Sync)),
    );
    out.px = cpu_out.rgba;
    (
        out,
        cpu_out.depth,
        Within {
            columns: cpu_out.cols,
            rows: cpu_out.rows,
        },
    )
}
