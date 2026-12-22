//! GPU-accelerated sparse volume & surface mesh AOV rendering backend (`WgpuAovRenderBackend`).

use std::sync::Arc;

#[inline]
fn norm3_f32(a: [f32; 3]) -> [f32; 3] {
    let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if len > 1e-12 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

#[inline]
fn cross3_f32(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Light in volumes, solved on a GPU.
pub(crate) struct LightOnGpu<'a>(pub &'a kerf_gpu::Gpu);

impl kerf_sim::accel::VolumetricLightSolver for LightOnGpu<'_> {
    fn widest(&self) -> usize {
        self.0.widest_cascade()
    }

    fn solve(
        &self,
        problem: &kerf_sim::accel::VolumetricLightProblem<'_>,
    ) -> Option<kerf_sim::accel::VolumetricLightSolution> {
        let n = problem.sigma.len();
        let single = |v: [f64; 3]| v.map(|x| x as f32);
        let mut cells = Vec::with_capacity(16 * n);
        for id in 0..n {
            cells.push(problem.sigma[id] as f32);
            cells.push(
                problem
                    .clumping
                    .map_or(0.0, |beta| beta[id].clamp(0.0, 2.0)),
            );
            cells.extend(problem.faces.map_or([1.0; 6], |faces| faces[id]));
            let (between, all) = problem
                .seep
                .map_or(([0.0; 6], 0.0), |seep| (seep.between[id], seep.all[id]));
            cells.extend(between.map(|share| share as f32));
            cells.extend([all as f32, 0.0]);
        }
        let source: Vec<f32> = (0..3)
            .flat_map(|c| problem.source.iter().map(move |cell| cell[c] as f32))
            .collect();
        let diffusion: Vec<f32> = problem
            .diffusion
            .iter()
            .flat_map(|of| std::iter::once(&of.diagonal).chain(&of.coupling))
            .flatten()
            .map(|&v| v as f32)
            .collect();
        let directions: Vec<[f32; 4]> = problem
            .directions
            .iter()
            .flatten()
            .map(|d| [d[0] as f32, d[1] as f32, d[2] as f32, 0.0])
            .collect();
        let lit = self.0.light_volume(&kerf_gpu::CascadeVolume {
            dims: problem.dims,
            h: problem.h as f32,
            cells: &cells,
            clumped: problem.clumping.is_some(),
            walled: problem.faces.is_some(),
            seeping: problem.seep.is_some(),
            source: &source,
            diffusion: &diffusion,
            directions: &directions,
            albedo: single(problem.albedo),
            sky: single(problem.sky),
            ground: single(problem.ground),
            blended: problem.bilinear_fix,
            tol: problem.tol as f32,
            max_sweeps: problem.max_sweeps,
        })?;
        let fluence_rgb = (0..n)
            .map(|id| [lit.light[id], lit.light[n + id], lit.light[2 * n + id]])
            .collect();
        Some(kerf_sim::accel::VolumetricLightSolution {
            fluence_rgb,
            sweeps: lit.sweeps,
            rel_res: f64::from(lit.rel_res),
        })
    }
}

/// Process-wide `wgpu` implementation of [`kerf_world::backend::AovRenderBackend`] executing the
/// shared GPU sparse $8^3$ DDA volume raymarcher (`volume.wgsl`, `VolumeShadeMode::AcesCgExr`).
pub struct WgpuAovRenderBackend;

impl kerf_world::backend::AovRenderBackend for WgpuAovRenderBackend {
    fn render_sparse_volume_exr(
        &self,
        density: &kerf_geom::vdb::SparseVolume,
        temperature: Option<&kerf_geom::vdb::SparseVolume>,
        cfg: &kerf_world::volume::VolumeRenderConfig,
    ) -> Option<(
        kerf_interchange::exr::ExrImage,
        kerf_world::volume::VolumeRenderStats,
    )> {
        use kerf_color::Gamut;
        use kerf_gpu::volume::{SparseVolumeView, VolumeRaymarchParams, VolumeShadeMode};
        use kerf_interchange::exr::ExrImage;
        use kerf_world::volume::VolumeRenderStats;

        let gpu = kerf_gpu::shared()?;
        let w = cfg.width.max(1);
        let h = cfg.height.max(1);
        let npix = (w as usize).checked_mul(h as usize)?;

        let forward = norm3_f32([
            cfg.camera_target[0] - cfg.camera_pos[0],
            cfg.camera_target[1] - cfg.camera_pos[1],
            cfg.camera_target[2] - cfg.camera_pos[2],
        ]);
        let right = norm3_f32(cross3_f32(forward, cfg.camera_up));
        let up = cross3_f32(right, forward);
        let down = [-up[0], -up[1], -up[2]];
        let half_h = (cfg.fov_deg.clamp(5.0, 140.0).to_radians() * 0.5).tan();
        let focal = (0.5 * h as f32) / half_h.max(1e-6);

        let params = VolumeRaymarchParams {
            width: w,
            height: h,
            cam_right: right,
            cam_down: down,
            cam_forward: forward,
            cam_center: [0.5 * w as f32, 0.5 * h as f32],
            cam_focal: focal,
            cam_height: h as f32,
            near_times_height: 0.0,
            eye_vol: cfg.camera_pos,
            world_to_vol: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            light_dir_vol: norm3_f32(cfg.light_dir),
            key_color: cfg.light_color_acescg,
            ambient: cfg.ambient_color_acescg,
            albedo: cfg.smoke_albedo,
            flat_id: [0.0; 3],
            shade_mode: VolumeShadeMode::AcesCgExr,
            micro_step: (density.voxel_size * cfg.step_ratio.clamp(0.2, 2.0)).max(1e-4),
            extinction: cfg.extinction,
            phase_g: cfg.phase_g.clamp(-0.95, 0.95),
            shadow_steps: cfg.shadow_steps as u32,
            blackbody_t0: cfg.emission_threshold_kelvin,
            blackbody_scale: cfg.emission_scale,
        };
        fn vol_view(v: &kerf_geom::vdb::SparseVolume) -> SparseVolumeView<'_> {
            SparseVolumeView {
                dims: [v.dims[0] as u32, v.dims[1] as u32, v.dims[2] as u32],
                block_dims: [
                    v.block_dims[0] as u32,
                    v.block_dims[1] as u32,
                    v.block_dims[2] as u32,
                ],
                origin: v.origin,
                voxel_size: v.voxel_size,
                background: v.background,
                block_index: &v.block_index,
                blocks_flat: v.blocks.as_flattened(),
            }
        }
        let rho_view = vol_view(density);
        let temp_view = temperature.map(vol_view);

        let multi_field = cfg.multi_scatter.then(|| {
            let dsa_cfg = kerf_sim::accel::VolumetricRcDsaConfig {
                extinction: cfg.extinction,
                smoke_albedo: cfg.smoke_albedo,
                phase_g: cfg.phase_g,
                light_dir: norm3_f32(cfg.light_dir),
                light_radiance: cfg.light_color_acescg,
                sky_ambient: cfg.ambient_color_acescg,
                ground_ambient: [
                    cfg.ambient_color_acescg[0] * 0.35,
                    cfg.ambient_color_acescg[1] * 0.35,
                    cfg.ambient_color_acescg[2] * 0.35,
                ],
                max_grid_dim: cfg.multi_scatter_grid_dim,
                max_sweeps: cfg.multi_scatter_max_sweeps.clamp(2, 24),
                ..kerf_sim::accel::VolumetricRcDsaConfig::default()
            };
            let emit_cb = temperature.map(|tg| {
                let thresh = cfg.emission_threshold_kelvin;
                let scale = cfg.emission_scale;
                move |wp: [f32; 3]| {
                    kerf_world::volume::blackbody_emission_acescg(
                        tg.sample_world(wp),
                        thresh,
                        scale,
                    )
                }
            });
            kerf_sim::accel::solve_volumetric_rc_dsa_clumped(
                density,
                emit_cb
                    .as_ref()
                    .map(|cb| cb as &(dyn Fn([f32; 3]) -> [f32; 3] + Sync)),
                None,
                None,
                &dsa_cfg,
                None,
                Some(&LightOnGpu(gpu)),
            )
        });
        let fluence_view = multi_field
            .as_ref()
            .map(|mf| kerf_gpu::volume::DenseFluenceView {
                dims: [mf.dims[0] as u32, mf.dims[1] as u32, mf.dims[2] as u32],
                origin: mf.origin,
                voxel_size: mf.voxel_size,
                fluence_rgb: &mf.fluence_rgb,
            });

        let (rgba, aov) = gpu.raymarch_sparse_volume_acescg_aov_with_fluence(
            &params,
            rho_view,
            temp_view,
            fluence_view,
        )?;
        let mut r_ch = Vec::with_capacity(npix);
        let mut g_ch = Vec::with_capacity(npix);
        let mut b_ch = Vec::with_capacity(npix);
        let mut a_ch = Vec::with_capacity(npix);
        let mut z_ch = Vec::with_capacity(npix);
        let mut d_ch = Vec::with_capacity(npix);
        let mut e_ch = Vec::with_capacity(npix);

        let mut occupied_pixels = 0usize;
        let mut max_alpha = 0.0f32;
        let mut max_emission = 0.0f32;
        let mut peak_radiance = [0.0f32; 3];

        for i in 0..npix {
            let r = rgba[4 * i];
            let g = rgba[4 * i + 1];
            let b = rgba[4 * i + 2];
            let a = rgba[4 * i + 3];
            let z = aov[4 * i];
            let d = aov[4 * i + 1];
            let e = aov[4 * i + 2];

            r_ch.push(r);
            g_ch.push(g);
            b_ch.push(b);
            a_ch.push(a);
            z_ch.push(z);
            d_ch.push(d);
            e_ch.push(e);

            if a > 1e-3 || e > 1e-4 {
                occupied_pixels += 1;
            }
            if a > max_alpha {
                max_alpha = a;
            }
            if e > max_emission {
                max_emission = e;
            }
            for (c, val) in [r, g, b].into_iter().enumerate() {
                if val > peak_radiance[c] {
                    peak_radiance[c] = val;
                }
            }
        }

        let mut img = ExrImage::new(w, h, Some(Gamut::AcesCg));
        let _ = img.insert_channel("R", r_ch);
        let _ = img.insert_channel("G", g_ch);
        let _ = img.insert_channel("B", b_ch);
        let _ = img.insert_channel("A", a_ch);
        let _ = img.insert_channel("depth.Z", z_ch);
        let _ = img.insert_channel("density", d_ch);
        let _ = img.insert_channel("emission", e_ch);

        Some((
            img,
            VolumeRenderStats {
                width: w,
                height: h,
                occupied_pixels,
                max_alpha,
                max_emission,
                peak_radiance_acescg: peak_radiance,
            },
        ))
    }

    fn render_scene_mesh_aovs(
        &self,
        req: &kerf_world::backend::MeshAovSceneRequest<'_>,
    ) -> Option<kerf_world::backend::MeshAovFrameOutput> {
        let gpu = kerf_gpu::shared()?;
        let w = req.camera.width.max(1);
        let h = req.camera.height.max(1);
        let packed = pack_env_scene_tris(req);
        let surface_aovs = if packed.tris.is_empty() {
            empty_surface_aovs(w as usize, h as usize)
        } else {
            let mut frame = gpu.frame();
            let binned = frame.bin_meshes(
                &packed.tris,
                kerf_gpu::depth::RASTER_MOTION_STRIDE,
                (w, h),
                (packed.tile_shift, packed.max_nodes),
                None,
                &[],
            )?;
            let aovs = frame.vis_emit_aovs(&binned, None, &packed.camera)?;
            frame.read_surface_aovs(&aovs)?
        };
        Some(shade_env_surface_aovs(
            req,
            &surface_aovs,
            &packed.packed_to_src,
        ))
    }
}

pub(super) struct PackedEnvScene {
    pub(super) tris: Vec<f32>,
    pub(super) packed_to_src: Vec<usize>,
    tile_shift: u32,
    max_nodes: u32,
    pub(super) camera: kerf_raster::zbuf::SurfaceCamera,
}

#[derive(Clone, Copy)]
struct EnvCutVertex {
    seen: [f64; 3],
    of: [f64; 3],
}

fn env_cut_near(corners: &[EnvCutVertex; 3], near: f64) -> ([EnvCutVertex; 4], usize) {
    let mut out = [corners[0]; 4];
    let mut len = 0usize;
    for i in 0..3 {
        let a = corners[i];
        let b = corners[(i + 1) % 3];
        let a_in = a.seen[2] >= near;
        let b_in = b.seen[2] >= near;
        if a_in && len < 4 {
            out[len] = a;
            len += 1;
        }
        if a_in != b_in {
            let denom = b.seen[2] - a.seen[2];
            let t = if denom.abs() > 1e-12 {
                ((near - a.seen[2]) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let lerp3 = |u: [f64; 3], v: [f64; 3]| {
                [
                    u[0] + (v[0] - u[0]) * t,
                    u[1] + (v[1] - u[1]) * t,
                    u[2] + (v[2] - u[2]) * t,
                ]
            };
            if len < 4 {
                out[len] = EnvCutVertex {
                    seen: lerp3(a.seen, b.seen),
                    of: lerp3(a.of, b.of),
                };
                len += 1;
            }
        }
    }
    (out, len)
}

#[inline]
fn env_dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn env_norm3(a: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let len = env_dot3(a, a).sqrt();
    if len > 1e-12 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        fallback
    }
}

fn empty_surface_aovs(w: usize, h: usize) -> kerf_raster::zbuf::SurfaceAovs {
    let mut words = vec![0u32; w * h * kerf_raster::zbuf::SURFACE_AOV_WORDS];
    for px in words
        .as_chunks_mut::<{ kerf_raster::zbuf::SURFACE_AOV_WORDS }>()
        .0
    {
        px[12] = kerf_raster::zbuf::VIS_EMPTY;
        px[13] = kerf_raster::zbuf::VIS_EMPTY;
        px[15] = kerf_raster::zbuf::VIS_EMPTY;
    }
    kerf_raster::zbuf::SurfaceAovs { w, h, words }
}

pub(super) fn pack_env_scene_tris(
    req: &kerf_world::backend::MeshAovSceneRequest<'_>,
) -> PackedEnvScene {
    const SAMPLES: usize = 2;
    const NEAR: f64 = 1e-4;

    let w = req.camera.width.max(1) as usize;
    let h = req.camera.height.max(1) as usize;
    let pose = req.camera.pose;
    let pose_inv = pose.inverse();
    let prev_inv = req.camera.prev_pose.inverse();

    let right = pose.rot.rotate_vec([1.0, 0.0, 0.0]);
    let down = pose.rot.rotate_vec([0.0, 1.0, 0.0]);
    let forward = pose.rot.rotate_vec([0.0, 0.0, 1.0]);
    let eye = pose.trans;

    let fov_rad = req.camera.fov_y_deg.clamp(5.0, 160.0).to_radians();
    let fy = 0.5 * (h as f64) / (0.5 * fov_rad).tan();
    let cx = 0.5 * (w as f64);
    let cy = 0.5 * (h as f64);

    let camera = kerf_raster::zbuf::SurfaceCamera {
        right: [right[0] as f32, right[1] as f32, right[2] as f32],
        down: [down[0] as f32, down[1] as f32, down[2] as f32],
        forward: [forward[0] as f32, forward[1] as f32, forward[2] as f32],
        focal: fy as f32,
        center: [cx as f32, cy as f32],
        eye: [eye[0] as f32, eye[1] as f32, eye[2] as f32],
        height: 1.0,
        next: Some(kerf_raster::zbuf::NextCamera {
            focal: fy as f32,
            center: [cx as f32, cy as f32],
            near: NEAR as f32,
        }),
    };

    if req.triangles.is_empty() {
        return PackedEnvScene {
            tris: Vec::new(),
            packed_to_src: Vec::new(),
            tile_shift: kerf_gpu::depth::RASTER_TILE_SHIFTS[0],
            max_nodes: 0,
            camera,
        };
    }

    let seen: Vec<[f64; 3]> = req
        .positions
        .iter()
        .map(|&p| pose_inv.apply_point(p))
        .collect();
    let prev_seen: Vec<[f64; 3]> = req
        .prev_positions
        .iter()
        .map(|&p| prev_inv.apply_point(p))
        .collect();

    let sub_w = (w * SAMPLES) as f64;
    let sub_h = (h * SAMPLES) as f64;
    let max_sx = (w * SAMPLES - 1) as u32;
    let max_sy = (h * SAMPLES - 1) as u32;
    let tile_grids = kerf_gpu::depth::RASTER_TILE_SHIFTS.map(|shift| {
        (
            shift + SAMPLES.trailing_zeros(),
            (w as u32).div_ceil(1 << shift),
            (h as u32).div_ceil(1 << shift),
        )
    });
    let mut node_budget = [0u64; kerf_gpu::depth::RASTER_TILE_SHIFTS.len()];

    let own_edge = |(px, py): (f64, f64), (qx, qy): (f64, f64)| {
        let (dx, dy) = (qx - px, qy - py);
        dy < 0.0 || (dy == 0.0 && dx > 0.0)
    };
    let onto = |cut: EnvCutVertex| {
        let by = (fy / cut.seen[2]) * (SAMPLES as f64);
        (
            cx * (SAMPLES as f64) + cut.seen[0] * by,
            cy * (SAMPLES as f64) + cut.seen[1] * by,
            cut,
        )
    };
    let mix3 = |arr: &[[f64; 3]; 3], of: [f64; 3]| -> [f64; 3] {
        [
            arr[0][0] * of[0] + arr[1][0] * of[1] + arr[2][0] * of[2],
            arr[0][1] * of[0] + arr[1][1] * of[1] + arr[2][1] * of[2],
            arr[0][2] * of[0] + arr[1][2] * of[1] + arr[2][2] * of[2],
        ]
    };

    let stride = kerf_gpu::depth::RASTER_MOTION_STRIDE as usize;
    let mut tris = Vec::with_capacity(req.triangles.len() * stride);
    let mut packed_to_src = Vec::with_capacity(req.triangles.len());

    for (src_ti, &[i0, i1, i2]) in req.triangles.iter().enumerate() {
        let corners = [
            EnvCutVertex {
                seen: seen[i0 as usize],
                of: [1.0, 0.0, 0.0],
            },
            EnvCutVertex {
                seen: seen[i1 as usize],
                of: [0.0, 1.0, 0.0],
            },
            EnvCutVertex {
                seen: seen[i2 as usize],
                of: [0.0, 0.0, 1.0],
            },
        ];
        let (cut, cut_len) = env_cut_near(&corners, NEAR);
        if cut_len < 3 {
            continue;
        }
        let tri_prev = [
            prev_seen[i0 as usize],
            prev_seen[i1 as usize],
            prev_seen[i2 as usize],
        ];
        let nw = req.tri_normals[src_ti];
        let eid = req.tri_entity_ids[src_ti];
        let tag_f32 = (eid.min(0x007f_ffff) << 1) as f32;

        for fan in 1..(cut_len - 1) {
            let v0 = onto(cut[0]);
            let mut v1 = onto(cut[fan]);
            let mut v2 = onto(cut[fan + 1]);

            let (ax, ay) = (f64::from(v0.0 as f32), f64::from(v0.1 as f32));
            let (mut bx, mut by) = (f64::from(v1.0 as f32), f64::from(v1.1 as f32));
            let (mut cx_s, mut cy_s) = (f64::from(v2.0 as f32), f64::from(v2.1 as f32));
            let mut area = (bx - ax) * (cy_s - ay) - (by - ay) * (cx_s - ax);
            if area.abs() <= 1e-12 {
                continue;
            }
            if area < 0.0 {
                std::mem::swap(&mut v1, &mut v2);
                std::mem::swap(&mut bx, &mut cx_s);
                std::mem::swap(&mut by, &mut cy_s);
                area = -area;
            }
            let min_x = ax.min(bx).min(cx_s);
            let max_x = ax.max(bx).max(cx_s);
            let min_y = ay.min(by).min(cy_s);
            let max_y = ay.max(by).max(cy_s);
            if max_x < 0.5 || max_y < 0.5 || min_x >= sub_w || min_y >= sub_h {
                continue;
            }
            let sx0 = (min_x - 0.5).floor().max(0.0) as u32;
            let sx1 = ((max_x - 0.5).ceil().max(0.0) as u32).min(max_sx);
            let sy0 = (min_y - 0.5).floor().max(0.0) as u32;
            let sy1 = ((max_y - 0.5).ceil().max(0.0) as u32).min(max_sy);
            if sx0 > sx1 || sy0 > sy1 {
                continue;
            }
            for (budget, (sub_shift, tiles_x, tiles_y)) in node_budget.iter_mut().zip(tile_grids) {
                let tx0 = sx0 >> sub_shift;
                let tx1 = (sx1 >> sub_shift).min(tiles_x - 1);
                let ty0 = sy0 >> sub_shift;
                let ty1 = (sy1 >> sub_shift).min(tiles_y - 1);
                *budget += u64::from(tx1 - tx0 + 1) * u64::from(ty1 - ty0 + 1);
            }

            let own0 = own_edge((bx, by), (cx_s, cy_s));
            let own1 = own_edge((cx_s, cy_s), (ax, ay));
            let own2 = own_edge((ax, ay), (bx, by));
            let owns_f32 =
                (u32::from(own0) | (u32::from(own1) << 1) | (u32::from(own2) << 2)) as f32;

            let p0 = mix3(&tri_prev, v0.2.of);
            let p1 = mix3(&tri_prev, v1.2.of);
            let p2 = mix3(&tri_prev, v2.2.of);

            let (nwf, p0f, p1f, p2f) = (
                nw.map(|x| x as f32),
                p0.map(|x| x as f32),
                p1.map(|x| x as f32),
                p2.map(|x| x as f32),
            );
            tris.extend_from_slice(&[
                v0.0 as f32,
                v0.1 as f32,
                (1.0 / v0.2.seen[2]) as f32,
                v1.0 as f32,
                v1.1 as f32,
                (1.0 / v1.2.seen[2]) as f32,
                v2.0 as f32,
                v2.1 as f32,
                (1.0 / v2.2.seen[2]) as f32,
                nwf[0],
                nwf[1],
                nwf[2],
                nwf[0],
                nwf[1],
                nwf[2],
                nwf[0],
                nwf[1],
                nwf[2],
                0.0,
                0.0,
                0.0,
                tag_f32,
                area as f32,
                owns_f32,
                p0f[0],
                p0f[1],
                p0f[2],
                p1f[0],
                p1f[1],
                p1f[2],
                p2f[0],
                p2f[1],
                p2f[2],
                0.0,
                0.0,
                0.0,
            ]);
            packed_to_src.push(src_ti);
        }
    }

    let tile_shift = kerf_gpu::depth::raster_tile_shift(node_budget);
    let total_nodes = kerf_gpu::depth::RASTER_TILE_SHIFTS
        .iter()
        .zip(node_budget)
        .find_map(|(shift, nodes)| (*shift == tile_shift).then_some(nodes))
        .unwrap_or(0);
    PackedEnvScene {
        tris,
        packed_to_src,
        tile_shift,
        max_nodes: u32::try_from(total_nodes).unwrap_or(u32::MAX),
        camera,
    }
}

pub(super) fn shade_env_surface_aovs(
    req: &kerf_world::backend::MeshAovSceneRequest<'_>,
    surface_aovs: &kerf_raster::zbuf::SurfaceAovs,
    packed_to_src: &[usize],
) -> kerf_world::backend::MeshAovFrameOutput {
    let (w, h) = (req.camera.width.max(1), req.camera.height.max(1));
    let n_px = (w as usize) * (h as usize);
    let (pose, prev_inv) = (req.camera.pose, req.camera.prev_pose.inverse());
    let fy = 0.5 * (h as f64) / (0.5 * req.camera.fov_y_deg.clamp(5.0, 160.0).to_radians()).tan();
    let (fx, cx, cy) = (fy, 0.5 * (w as f64), 0.5 * (h as f64));
    let (orig, light_dir, light_col, amb) =
        (pose.trans, req.light_dir, req.light_color, req.ambient);
    let light_env =
        kerf_world::backend::DirectLightEnv::from_key_and_ambient(light_dir, light_col, amb);
    let (mut rgb, mut depth) = (vec![0.0f32; n_px * 3], vec![f32::INFINITY; n_px]);
    let (mut normals_cam, mut motion_bwd) = (vec![0.0f32; n_px * 3], vec![0.0f32; n_px * 2]);
    let (mut world_xyz, mut entity_id) = (vec![f32::NAN; n_px * 3], vec![0u32; n_px]);

    for py in 0..h {
        for px in 0..w {
            let idx = (py as usize) * (w as usize) + (px as usize);
            let dir_cam = env_norm3(
                [
                    (px as f64 + 0.5 - cx) / fx,
                    (py as f64 + 0.5 - cy) / fy,
                    1.0,
                ],
                [0.0, 0.0, 1.0],
            );
            let dir_world = pose.rot.rotate_vec(dir_cam);
            let sp = surface_aovs.at(px as usize, py as usize);
            let mesh_hit = sp
                .triangle
                .and_then(|ti| packed_to_src.get(ti as usize).copied())
                .filter(|_| sp.depth.is_finite() && sp.depth > 0.0);
            let mesh_z = if mesh_hit.is_some() {
                f64::from(sp.depth)
            } else {
                f64::INFINITY
            };
            let ground_hit = (dir_world[1].abs() > 1e-9)
                .then(|| {
                    let t_g = (req.ground_y - orig[1]) / dir_world[1];
                    let z_g = t_g * dir_cam[2];
                    (t_g > 1e-4 && z_g > 0.0 && z_g < mesh_z).then_some((t_g, z_g))
                })
                .flatten();

            let view_world = [-dir_world[0], -dir_world[1], -dir_world[2]];
            if let Some((t_g, z_g)) = ground_hit {
                let p_g = [0, 1, 2].map(|k| orig[k] + dir_world[k] * t_g);
                let nw = if dir_world[1] < 0.0 {
                    [0.0, 1.0, 0.0]
                } else {
                    [0.0, -1.0, 0.0]
                };
                let mut mat = kerf_world::backend::SurfaceMaterial::from_albedo(
                    kerf_world::backend::ground_albedo_at(p_g),
                );
                mat.roughness = 0.78;
                let lit = kerf_world::backend::shade_direct_pbr(
                    nw, view_world, &mat, &light_env, 1.0, true,
                );
                let n_cam = env_norm3(pose.rot.inverse().rotate_vec(nw), [0.0, 0.0, -1.0]);
                depth[idx] = z_g as f32;
                entity_id[idx] = 1;
                for k in 0..3 {
                    rgb[3 * idx + k] = lit[k];
                    world_xyz[3 * idx + k] = p_g[k] as f32;
                    normals_cam[3 * idx + k] = n_cam[k] as f32;
                }
                let p_prev_cam = prev_inv.apply_point(p_g);
                if p_prev_cam[2] > 1e-4 {
                    motion_bwd[2 * idx] =
                        (cx + fx * (p_prev_cam[0] / p_prev_cam[2]) - (px as f64 + 0.5)) as f32;
                    motion_bwd[2 * idx + 1] =
                        (cy + fy * (p_prev_cam[1] / p_prev_cam[2]) - (py as f64 + 0.5)) as f32;
                }
            } else if let Some(src_ti) = mesh_hit {
                let n_cam = sp.normal;
                let nw = env_norm3(pose.rot.rotate_vec(n_cam.map(f64::from)), [0.0, 1.0, 0.0]);
                let mat = req
                    .tri_surface_materials
                    .and_then(|m| m.get(src_ti).copied())
                    .unwrap_or_else(|| {
                        kerf_world::backend::SurfaceMaterial::from_albedo(req.tri_colors[src_ti])
                    });
                let lit = kerf_world::backend::shade_direct_pbr(
                    nw, view_world, &mat, &light_env, 1.0, true,
                );
                depth[idx] = sp.depth.max(0.0);
                entity_id[idx] = req.tri_entity_ids[src_ti];
                for k in 0..3 {
                    rgb[3 * idx + k] = lit[k];
                    world_xyz[3 * idx + k] = sp.world[k];
                    normals_cam[3 * idx + k] = n_cam[k];
                }
                if let Some([mx, my]) = sp.motion {
                    motion_bwd[2 * idx] = mx;
                    motion_bwd[2 * idx + 1] = my;
                }
            } else {
                let sky_t = (py as f32 / h as f32).clamp(0.0, 1.0);
                rgb[3 * idx] = 0.08 + 0.07 * sky_t;
                rgb[3 * idx + 1] = 0.11 + 0.08 * sky_t;
                rgb[3 * idx + 2] = 0.16 + 0.10 * sky_t;
            }
        }
    }

    kerf_world::backend::MeshAovFrameOutput {
        rgb,
        depth,
        normals_cam,
        motion_bwd,
        world_xyz,
        entity_id,
    }
}

/// Construct the shared [`kerf_world::backend::AovRenderBackend`] handle registered by `kerf-engine`.
pub fn wgpu_aov_render_backend() -> Arc<dyn kerf_world::backend::AovRenderBackend> {
    Arc::new(WgpuAovRenderBackend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_sim::accel::{
        solve_volumetric_rc_dsa_grid_clumped, solve_volumetric_rc_dsa_grid_on, VolumetricGridInput,
        VolumetricRcDsaConfig, VolumetricSurroundings, VolumetricWalls,
    };

    /// Smoke that glows at one end, on `dims` cells of `1 / dims[0]`.
    fn smoke(dims: [usize; 3]) -> (Vec<f64>, Vec<[f64; 3]>, Vec<f32>) {
        let mut all = (Vec::new(), Vec::new(), Vec::new());
        for id in 0..dims.iter().product::<usize>() {
            let at = [
                id % dims[0],
                id / dims[0] % dims[1],
                id / (dims[0] * dims[1]),
            ];
            let p = [0, 1, 2].map(|a| (at[a] as f64 + 0.5) / dims[a] as f64 - 0.5);
            let far = p.iter().map(|v| v * v).sum::<f64>().sqrt();
            let rough = 1.0 + 0.6 * (17.0 * p[0]).sin() * (13.0 * p[1]).sin();
            all.0.push(if far < 0.45 { 14.0 * rough } else { 0.0 });
            let glows = if far < 0.45 && p[0] < -0.2 { 3.0 } else { 0.0 };
            all.1.push([glows, 0.5 * glows, 0.1 * glows]);
            all.2.push((1.0 + p[1]) as f32);
        }
        all
    }

    #[test]
    fn light_in_smoke_on_the_gpu_is_the_cpus() {
        let Some(gpu) = kerf_gpu::shared() else {
            return;
        };
        let dims = [16, 12, 20];
        let (sigma, glow, clumping) = smoke(dims);
        let half = |a: [f32; 3], b: [f32; 3]| {
            if (a[0] - 0.5) * (b[0] - 0.5) < 0.0 && a[1] < 0.4 {
                0.0
            } else {
                1.0
            }
        };
        let walls = VolumetricWalls::of(
            dims,
            [0.0; 3],
            1.0 / 16.0,
            &VolumetricSurroundings {
                through: &half,
                key: &|p| if p[0] < 0.5 { 1.0 } else { 0.3 },
            },
        );
        for (clumped, walled, fix, deep) in [
            (false, false, true, 1.0),
            (false, false, false, 1.0),
            (true, false, true, 1.0),
            (false, true, true, 1.0),
            (true, true, true, 1.0),
            (false, false, true, 30.0),
            (true, true, true, 30.0),
        ] {
            let sigma: Vec<f64> = sigma.iter().map(|sigma| deep * sigma).collect();
            let input = VolumetricGridInput {
                dims,
                origin: [0.0; 3],
                voxel_size: 1.0 / 16.0,
                sigma_t: &sigma,
                emission_rgb: &glow,
                clumping_beta: clumped.then_some(&clumping),
                walls: walled.then_some(&walls),
            };
            let cfg = VolumetricRcDsaConfig {
                smoke_albedo: [0.99, 0.95, 0.8],
                bilinear_fix: fix,
                tol: 1e-5,
                max_sweeps: 24,
                ..VolumetricRcDsaConfig::default()
            };
            let on_cpu = solve_volumetric_rc_dsa_grid_clumped(&input, &cfg, None);
            let on_gpu = solve_volumetric_rc_dsa_grid_on(&input, &cfg, &LightOnGpu(gpu))
                .expect("the GPU says");
            let peak = on_cpu
                .fluence_rgb
                .iter()
                .flatten()
                .fold(0.0f32, |m, &v| m.max(v));
            let worst = on_cpu
                .fluence_rgb
                .iter()
                .flatten()
                .zip(on_gpu.fluence_rgb.iter().flatten())
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            eprintln!(
                "clumped {clumped} walled {walled} fix {fix} deep {deep}: cpu {} {:.1e} gpu {} {:.1e} worst {worst:.2e} of {peak}",
                on_cpu.sweeps, on_cpu.rel_res, on_gpu.sweeps, on_gpu.rel_res
            );
            assert!(worst < 1e-3 * peak, "{worst} of {peak}");
            assert!(on_gpu.rel_res < 2e-5, "{}", on_gpu.rel_res);
        }
    }
}
