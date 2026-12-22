//! Native 3D sparse volumetric rendering (`.kvdb` and OpenUSD `UsdVolVolume`) directly inside
//! `kerf-compose`'s 3D scene, camera, lighting, and Z-buffer pipeline.
//!
//! Uses Layer-0 [`kerf_geom::vdb::SparseVolume`] and [`kerf_geom::vdb::DdaBlockIter`]
//! (Amanatides–Woo 3D DDA empty-block skipping) with Beer–Lambert extinction, Henyey–Greenstein
//! single-scattering driven by the `.kerf` sequence's real [`Scene::lights`], and Planck/Kelvin
//! blackbody fire emission — returning the exact `(Image, Vec<f32> depth, Within)` triple consumed
//! by `three_d::Layer` so volumes Z-occlude seamlessly with every 3D mesh and render through all
//! compositor passes (`Picture`, `Depth`, `Ids`) and `kerf frame --aov`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use kerf_geom::vdb::{intersect_aabb_f32, SparseVolume};
use kerf_gpu::volume::{SparseVolumeView, VolumeRaymarchParams, VolumeShadeMode};
use kerf_gpu::Gpu;
use kerf_interchange::kvdb::{read_kvdb, KvdbArchive};

use super::mesh::Shade;
use super::*;

type VolumeCacheEntry = (String, (u64, SystemTime, Arc<KvdbArchive>));

fn volume_cache() -> &'static Mutex<Vec<VolumeCacheEntry>> {
    static CACHE: OnceLock<Mutex<Vec<VolumeCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn resolve_kvdb_path(path: &str) -> std::result::Result<Option<PathBuf>, String> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".kvdb") {
        return Ok(Some(PathBuf::from(path)));
    }
    if lower.ends_with(".usda") {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        // Only treat a `.usda` as a volume clip if it declares `def Volume` and no `def Mesh`.
        if text.contains("def Mesh") || !text.contains("def Volume") {
            return Ok(None);
        }
        let vols = kerf_interchange::usd::read_usda_volumes(&text).map_err(|e| e.to_string())?;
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

/// Load and mtime-cache a `.kvdb` sparse volume archive (directly or via a `def Volume` `.usda`).
/// Returns `Ok(None)` when `path` is a normal triangle mesh (`.glb`/`.gltf`/mesh `.usda`).
pub(super) fn loaded_volume(path: &str) -> std::result::Result<Option<Arc<KvdbArchive>>, String> {
    let Some(kvdb_path) = resolve_kvdb_path(path)? else {
        return Ok(None);
    };
    let key = kvdb_path.to_string_lossy().into_owned();
    let meta = std::fs::metadata(&kvdb_path)
        .map_err(|e| format!("reading volume `{}`: {e}", kvdb_path.display()))?;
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
    let bytes = std::fs::read(&kvdb_path)
        .map_err(|e| format!("reading volume `{}`: {e}", kvdb_path.display()))?;
    let archive = Arc::new(read_kvdb(&bytes).map_err(|e| e.to_string())?);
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

#[inline]
fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-5);
    (1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())
}

/// Planck/Kelvin blackbody fire emission in linear Rec.709 (compositor working space).
#[inline]
fn blackbody_linear_rec709(kelvin: f32, threshold_kelvin: f32, scale: f32) -> [f32; 3] {
    if kelvin <= threshold_kelvin || scale <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let t = kelvin.clamp(800.0, 12_000.0) * 0.01;
    let r = if t <= 66.0 {
        1.0
    } else {
        (329.698_73 * (t - 60.0).powf(-0.133_204_76) / 255.0).clamp(0.0, 1.0)
    };
    let g = if t <= 66.0 {
        ((99.470_8 * t.ln() - 161.119_57) / 255.0).clamp(0.0, 1.0)
    } else {
        (288.122_16 * (t - 60.0).powf(-0.075_514_85) / 255.0).clamp(0.0, 1.0)
    };
    let b = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        ((138.517_73 * (t - 10.0).ln() - 305.044_8) / 255.0).clamp(0.0, 1.0)
    };
    let excess = ((kelvin - threshold_kelvin) / 400.0).clamp(0.0, 1.0);
    let smooth = excess * excess * (3.0 - 2.0 * excess);
    let gain = scale * smooth * (kelvin / 2000.0).powi(4);
    [r.powf(2.2) * gain, g.powf(2.2) * gain, b.powf(2.2) * gain]
}

#[inline]
fn shadow_transmittance(
    density: &SparseVolume,
    start: [f32; 3],
    light_dir: [f32; 3],
    inv_light: [f32; 3],
    bounds: ([f32; 3], [f32; 3]),
    extinction: f32,
) -> f32 {
    let Some((_, t_exit)) = intersect_aabb_f32(start, inv_light, bounds.0, bounds.1) else {
        return 1.0;
    };
    let dist = t_exit.max(0.0);
    if dist <= 1e-5 {
        return 1.0;
    }
    const STEPS: usize = 8;
    let dt = dist / STEPS as f32;
    let mut od = 0.0f32;
    for s in 0..STEPS {
        let t = (s as f32 + 0.5) * dt;
        let p = [
            start[0] + light_dir[0] * t,
            start[1] + light_dir[1] * t,
            start[2] + light_dir[2] * t,
        ];
        let rho = density.sample_world(p);
        if rho > 1e-5 {
            od += rho * extinction * dt;
            if od > 7.0 {
                return 0.0;
            }
        }
    }
    (-od).exp()
}

/// Raymarch a `.kvdb` sparse volume directly inside `kerf-compose`'s 3D scene using the sequence's
/// camera, lights, clip placement, and Z-buffer depth convention (`ahead` along `camera.forward`
/// in output pixels).
pub(super) fn draw_volume(
    scene: &Scene,
    plan: &ClipPlan,
    placement: &Placement,
    (w, h): (usize, usize),
    shade: Shade,
    archive: &KvdbArchive,
    gpu: Option<&Gpu>,
) -> (Image, Vec<f32>, Within) {
    let mut out = Image::new(w, h);
    let mut depth = vec![f32::INFINITY; w * h];
    let Some(density) = archive
        .get("density")
        .or_else(|| archive.grids.values().next())
    else {
        return (
            out,
            depth,
            Within {
                columns: 0..0,
                rows: 0..0,
            },
        );
    };
    let temperature = archive.get("temperature");

    // Place the volume inside the clip's 3D mesh space (`space`), normalized so the volume's
    // height fits the clip's `height` parameter (matching glTF/USD mesh placement).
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
        0.5 * (vlo[0] + vhi[0]) as f64,
        0.5 * (vlo[1] + vhi[1]) as f64,
        0.5 * (vlo[2] + vhi[2]) as f64,
    ];
    let vspan_y = ((vhi[1] - vlo[1]) as f64).max(1e-4);
    // Volume-to-mesh-local scale (note Y/Z sign flip: volume is +Y up, +Z toward viewer; Kerf is +Y down, +Z away).
    let s_vol_to_local = clip_height / vspan_y;
    let s_local_to_vol = 1.0 / s_vol_to_local;

    // Columns of `space` are [space.x, space.y, space.z]; invert to map world-pixel -> mesh-local.
    let m_cols_as_rows = [
        [space.x[0], space.y[0], space.z[0]],
        [space.x[1], space.y[1], space.z[1]],
        [space.x[2], space.y[2], space.z[2]],
    ];
    let Some(inv_space) = invert_3x3(m_cols_as_rows) else {
        return (
            out,
            depth,
            Within {
                columns: 0..0,
                rows: 0..0,
            },
        );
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

    // Extract primary key light + ambient fill from the real `.kerf` scene lights.
    let mut ambient = [0.22f32, 0.25, 0.30];
    let mut key_dir_world: Vector = unit([0.5, -0.7, -0.5]); // toward light in Kerf coords (+Y down, -Z toward cam)
    let mut key_color = [3.2f32, 3.1, 2.9];
    // Where the key light is, if it is anywhere, and how much what is in its way takes of it.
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
                    // `way` is the direction light travels; toward light is `-way`.
                    key_dir_world = unit(times(*way, -1.0));
                    key_color = [c[0] * 3.0, c[1] * 3.0, c[2] * 3.0];
                    found_dir = true;
                }
                Light::Point(pos, c, shadow, _) if !found_dir => {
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
        // Where light goes from thing to thing, no more is all around than the scene says.
        ambient = scene.all_around([0.0, -1.0, 0.0]);
        ground = scene.all_around([0.0, 1.0, 0.0]);
    }

    let ld_raw = world_to_vol_vec(key_dir_world);
    let ld_len = (ld_raw[0] * ld_raw[0] + ld_raw[1] * ld_raw[1] + ld_raw[2] * ld_raw[2])
        .sqrt()
        .max(1e-8);
    let light_dir_vol = [ld_raw[0] / ld_len, ld_raw[1] / ld_len, ld_raw[2] / ld_len];
    let inv_light_vol = [
        if light_dir_vol[0].abs() > 1e-8 {
            1.0 / light_dir_vol[0]
        } else {
            f32::copysign(1e12, light_dir_vol[0])
        },
        if light_dir_vol[1].abs() > 1e-8 {
            1.0 / light_dir_vol[1]
        } else {
            f32::copysign(1e12, light_dir_vol[1])
        },
        if light_dir_vol[2].abs() > 1e-8 {
            1.0 / light_dir_vol[2]
        } else {
            f32::copysign(1e12, light_dir_vol[2])
        },
    ];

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

    // Cinema 3D multi-scattering RC-DSA fluence (GEODE 0003 accelerated when installed):
    // enabled on Picture pass when explicitly requested (`multi_scatter > 0`) or when a pyro
    // temperature grid is present so firelight illuminates surrounding smoke on both GPU and CPU.
    // From 8 up, `multi_scatter` is how many cells the light is solved on the longest way across.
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
    // The meshes of the scene keep light from the smoke where light goes by way of them.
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
    let around = kerf_sim::accel::VolumetricSurroundings {
        through: &gets_through,
        key: &key_gets_to,
    };
    let on_gpu = gpu.map(crate::sim_gpu::LightOnGpu);
    let multi_field = want_multi_scatter.then(|| {
        let dsa_cfg = kerf_sim::accel::VolumetricRcDsaConfig {
            extinction,
            smoke_albedo,
            phase_g,
            light_dir: light_dir_vol,
            light_radiance: key_color,
            sky_ambient: ambient,
            ground_ambient: ground,
            max_grid_dim: cells_across,
            max_sweeps: 8,
            ..kerf_sim::accel::VolumetricRcDsaConfig::default()
        };
        let emit_cb = temperature
            .map(|tg| move |wp: [f32; 3]| blackbody_linear_rec709(tg.sample_world(wp), 850.0, 1.8));
        kerf_sim::accel::solve_volumetric_rc_dsa_clumped(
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
                .map(|on| on as &dyn kerf_sim::accel::VolumetricLightSolver),
        )
    });

    // GPU fast path: offload full 3D sparse DDA raymarching + Z-depth (+ RC-DSA fluence) onto `kerf-gpu`.
    if let Some(gpu) = gpu
        && let (Ok(wu), Ok(hu)) = (u32::try_from(w), u32::try_from(h))
    {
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
        let rho_view = SparseVolumeView {
            dims: [
                density.dims[0] as u32,
                density.dims[1] as u32,
                density.dims[2] as u32,
            ],
            block_dims: [
                density.block_dims[0] as u32,
                density.block_dims[1] as u32,
                density.block_dims[2] as u32,
            ],
            origin: density.origin,
            voxel_size: density.voxel_size,
            background: density.background,
            block_index: &density.block_index,
            blocks_flat: density.blocks.as_flattened(),
        };
        let temp_view = temperature.map(|tg| SparseVolumeView {
            dims: [tg.dims[0] as u32, tg.dims[1] as u32, tg.dims[2] as u32],
            block_dims: [
                tg.block_dims[0] as u32,
                tg.block_dims[1] as u32,
                tg.block_dims[2] as u32,
            ],
            origin: tg.origin,
            voxel_size: tg.voxel_size,
            background: tg.background,
            block_index: &tg.block_index,
            blocks_flat: tg.blocks.as_flattened(),
        });
        let fluence_view = multi_field
            .as_ref()
            .map(|mf| kerf_gpu::volume::DenseFluenceView {
                dims: [mf.dims[0] as u32, mf.dims[1] as u32, mf.dims[2] as u32],
                origin: mf.origin,
                voxel_size: mf.voxel_size,
                fluence_rgb: &mf.fluence_rgb,
            });
        if let Some((gpu_px, gpu_depth)) =
            gpu.raymarch_sparse_volume_with_fluence(&params, rho_view, temp_view, fluence_view)
        {
            let mut x0 = w;
            let mut y0 = h;
            let mut x1 = 0usize;
            let mut y1 = 0usize;
            for py in 0..h {
                let row_d = &gpu_depth[py * w..(py + 1) * w];
                for (px, &d) in row_d.iter().enumerate() {
                    if d.is_finite() {
                        x0 = x0.min(px);
                        x1 = x1.max(px + 1);
                        y0 = y0.min(py);
                        y1 = y1.max(py + 1);
                    }
                }
            }
            let within = if x0 < x1 && y0 < y1 {
                Within {
                    columns: x0..x1,
                    rows: y0..y1,
                }
            } else {
                Within {
                    columns: 0..0,
                    rows: 0..0,
                }
            };
            out.px = gpu_px;
            return (out, gpu_depth, within);
        }
    }

    let px_rows = out.px.par_chunks_mut(w.max(1) * 4);
    let d_rows = depth.par_chunks_mut(w.max(1));

    let bounds: Vec<(usize, usize)> = px_rows
        .zip(d_rows)
        .enumerate()
        .map(|(py, (px_row, d_row))| {
            let mut min_x = w;
            let mut max_x = 0usize;
            let sy = py as f64 + 0.5 - cam.center.1;
            for (px, (dst_px, dst_d)) in px_row
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(d_row.iter_mut())
                .enumerate()
            {
                let sx = px as f64 + 0.5 - cam.center.0;
                let ray_world_raw = add(
                    add(times(cam.right, sx), times(cam.down, sy)),
                    times(cam.forward, cam.focal),
                );
                let ray_world = unit(ray_world_raw);
                let ahead_per_world_unit = dot(ray_world, cam.forward);
                if ahead_per_world_unit <= 1e-6 {
                    continue;
                }
                let dir_vol_raw = world_to_vol_vec(ray_world);
                let vol_units_per_world_unit = (dir_vol_raw[0] * dir_vol_raw[0]
                    + dir_vol_raw[1] * dir_vol_raw[1]
                    + dir_vol_raw[2] * dir_vol_raw[2])
                    .sqrt();
                if vol_units_per_world_unit <= 1e-9 {
                    continue;
                }
                let dir_vol = [
                    dir_vol_raw[0] / vol_units_per_world_unit,
                    dir_vol_raw[1] / vol_units_per_world_unit,
                    dir_vol_raw[2] / vol_units_per_world_unit,
                ];
                let t_min_vol =
                    (NEAR * cam.height / ahead_per_world_unit) as f32 * vol_units_per_world_unit;
                let Some(dda) = density.dda_blocks(eye_vol, dir_vol, t_min_vol, f32::INFINITY)
                else {
                    continue;
                };

                let cos_theta = dir_vol[0] * light_dir_vol[0]
                    + dir_vol[1] * light_dir_vol[1]
                    + dir_vol[2] * light_dir_vol[2];
                let phase = henyey_greenstein(cos_theta, phase_g);

                let mut transmittance = 1.0f32;
                let mut rad = [0.0f32; 3];
                let mut weighted_t = 0.0f32;
                let mut weight_sum = 0.0f32;

                for span in dda {
                    if transmittance < 1e-3 {
                        break;
                    }
                    let active_rho = density.is_block_active(span.bx, span.by, span.bz);
                    let active_temp =
                        temperature.is_some_and(|tg| tg.is_block_active(span.bx, span.by, span.bz));
                    if !(active_rho || active_temp) || span.t_exit <= span.t_enter {
                        continue;
                    }
                    let mut tm = span.t_enter + 0.5 * micro_step;
                    while tm < span.t_exit && transmittance >= 1e-3 {
                        let seg = (span.t_exit - (tm - 0.5 * micro_step)).min(micro_step);
                        let pos = [
                            eye_vol[0] + dir_vol[0] * tm,
                            eye_vol[1] + dir_vol[1] * tm,
                            eye_vol[2] + dir_vol[2] * tm,
                        ];
                        let rho = if active_rho {
                            density.sample_world(pos).max(0.0)
                        } else {
                            0.0
                        };
                        let emit = if active_temp && let Some(tg) = temperature {
                            blackbody_linear_rec709(tg.sample_world(pos), 850.0, 1.8)
                        } else {
                            [0.0, 0.0, 0.0]
                        };
                        if rho > 1e-5 || emit[0] > 0.0 || emit[1] > 0.0 || emit[2] > 0.0 {
                            let step_t = (-rho * extinction * seg).exp();
                            let absorbed = 1.0 - step_t;
                            let sw = transmittance * absorbed;
                            if !is_depth_pass && flat_id.is_none() {
                                let sh = if rho > 1e-5 {
                                    shadow_transmittance(
                                        density,
                                        pos,
                                        light_dir_vol,
                                        inv_light_vol,
                                        (vlo, vhi),
                                        extinction,
                                    ) * key_gets_to(pos)
                                } else {
                                    1.0
                                };
                                let indirect_in = multi_field
                                    .as_ref()
                                    .map(|mf| mf.sample_fluence_trilinear(pos))
                                    .unwrap_or(ambient);
                                for c in 0..3 {
                                    let li = key_color[c] * sh * phase + indirect_in[c];
                                    rad[c] +=
                                        sw * smoke_albedo[c] * li + transmittance * emit[c] * seg;
                                }
                            }
                            let w_hit = sw + (emit[0] + emit[1] + emit[2]) * 0.1 * seg;
                            weighted_t += w_hit * tm;
                            weight_sum += w_hit;
                            transmittance *= step_t;
                        }
                        tm += micro_step;
                    }
                }

                let alpha = (1.0 - transmittance).clamp(0.0, 1.0);
                let has_emit = rad[0] > 1e-4 || rad[1] > 1e-4 || rad[2] > 1e-4;
                if alpha <= 1e-3 && !has_emit {
                    continue;
                }
                let mean_t_vol = if weight_sum > 1e-6 {
                    weighted_t / weight_sum
                } else {
                    t_min_vol
                };
                // Convert ray distance from volume space back to camera-forward pixels for exact Z-buffer occlusion.
                let ahead_px =
                    (mean_t_vol / vol_units_per_world_unit) * ahead_per_world_unit as f32;
                *dst_d = ahead_px;
                if let Some(c) = flat_id {
                    dst_px[0] = c[0] * alpha;
                    dst_px[1] = c[1] * alpha;
                    dst_px[2] = c[2] * alpha;
                    dst_px[3] = alpha;
                } else if is_depth_pass {
                    let norm_d = (ahead_px / (cam.height as f32 * 4.0)).clamp(0.0, 1.0);
                    dst_px[0] = norm_d * alpha;
                    dst_px[1] = norm_d * alpha;
                    dst_px[2] = norm_d * alpha;
                    dst_px[3] = alpha;
                } else {
                    // Premultiplied linear RGBA: emission is additive even where smoke opacity is low.
                    let out_a = alpha.max((rad[0].max(rad[1]).max(rad[2])).clamp(0.0, 1.0));
                    dst_px[0] = rad[0];
                    dst_px[1] = rad[1];
                    dst_px[2] = rad[2];
                    dst_px[3] = out_a;
                }
                min_x = min_x.min(px);
                max_x = max_x.max(px + 1);
            }
            (min_x, max_x)
        })
        .collect();

    let mut x0 = w;
    let mut y0 = h;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    for (y, (rx0, rx1)) in bounds.into_iter().enumerate() {
        if rx0 < rx1 {
            x0 = x0.min(rx0);
            x1 = x1.max(rx1);
            y0 = y0.min(y);
            y1 = y1.max(y + 1);
        }
    }
    let within = if x0 < x1 && y0 < y1 {
        Within {
            columns: x0..x1,
            rows: y0..y1,
        }
    } else {
        Within {
            columns: 0..0,
            rows: 0..0,
        }
    };
    (out, depth, within)
}
