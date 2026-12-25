//! GPU-accelerated sparse volume & surface mesh AOV rendering backend (`WgpuAovRenderBackend`).

use gauge_gpu::{GpuSolidSdf, MpmGpuMaterial};
use gauge_sim::mpm::{lame_params, MpmMaterial};
use gauge_sim::{DynamicSolid, SolidGeometry};
use std::sync::Arc;

/// Explicit telemetry explaining why an MPM GPU dispatch deferred to the CPU-authoritative path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MpmGpuFallbackReason {
    None = 0,
    SparseSdfCpuAuthoritative = 1,
}

static LAST_MPM_FALLBACK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Inspect the most recent explicit MPM GPU → CPU fallback reason.
pub fn last_mpm_fallback_reason() -> MpmGpuFallbackReason {
    match LAST_MPM_FALLBACK.load(std::sync::atomic::Ordering::Relaxed) {
        1 => MpmGpuFallbackReason::SparseSdfCpuAuthoritative,
        _ => MpmGpuFallbackReason::None,
    }
}

pub(super) fn convert_mpm_material(mat: MpmMaterial) -> Option<MpmGpuMaterial> {
    match mat {
        MpmMaterial::Liquid {
            bulk_modulus,
            gamma,
            viscosity,
        } => Some(MpmGpuMaterial::Liquid {
            bulk_modulus: bulk_modulus as f32,
            gamma: gamma as f32,
            viscosity: viscosity as f32,
        }),
        MpmMaterial::NeoHookean {
            youngs_modulus,
            poisson_ratio,
        } => {
            let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
            Some(MpmGpuMaterial::NeoHookean {
                mu: mu as f32,
                lambda: lambda as f32,
            })
        }
        MpmMaterial::Snow {
            youngs_modulus,
            poisson_ratio,
            critical_compression,
            critical_stretch,
            hardening,
        } => {
            let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
            Some(MpmGpuMaterial::Snow {
                mu: mu as f32,
                lambda: lambda as f32,
                critical_compression: critical_compression as f32,
                critical_stretch: critical_stretch as f32,
                hardening: hardening as f32,
            })
        }
        MpmMaterial::Sand {
            youngs_modulus,
            poisson_ratio,
            friction_angle_deg,
            cohesion,
        } => {
            let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
            Some(MpmGpuMaterial::Sand {
                mu: mu as f32,
                lambda: lambda as f32,
                friction_angle_deg: friction_angle_deg as f32,
                cohesion: cohesion as f32,
            })
        }
        MpmMaterial::Metal {
            youngs_modulus,
            poisson_ratio,
            yield_stress,
            hardening,
        } => {
            let (mu, lambda) = lame_params(youngs_modulus, poisson_ratio);
            Some(MpmGpuMaterial::Metal {
                mu: mu as f32,
                lambda: lambda as f32,
                yield_stress: yield_stress as f32,
                hardening: hardening as f32,
            })
        }
    }
}

pub(super) fn convert_solid_to_gpu(
    s: &DynamicSolid,
    margin: f32,
    env_id: Option<u32>,
) -> Option<GpuSolidSdf> {
    let p = s.pose.trans.map(|v| v as f32);
    let q = [
        s.pose.rot.x as f32,
        s.pose.rot.y as f32,
        s.pose.rot.z as f32,
        s.pose.rot.w as f32,
    ];
    let v = s.twist.v.map(|c| c as f32);
    let f = s.friction as f32;
    let mut sdf = match &s.geometry {
        SolidGeometry::Sphere { radius } => GpuSolidSdf::sphere(p, *radius as f32, v, f, margin),
        SolidGeometry::Box { half_extents: h } => {
            GpuSolidSdf::box_solid(p, q, h.map(|c| c as f32), v, f, margin)
        }
        SolidGeometry::Capsule { radius, length } => GpuSolidSdf {
            pos_kind: [p[0], p[1], p[2], 2.0],
            rot_quat: q,
            extents_fric: [*radius as f32, *length as f32, 0.0, f],
            vel_margin: [v[0], v[1], v[2], margin],
            env_meta: [u32::MAX, 0, 0, 0],
        },
        SolidGeometry::Cup {
            outer_radius,
            inner_radius,
            height,
            bottom_thickness,
        } => GpuSolidSdf::cup(
            p,
            q,
            [
                *outer_radius as f32,
                *inner_radius as f32,
                *height as f32,
                *bottom_thickness as f32,
            ],
            v,
            f,
            margin,
        ),
        SolidGeometry::SparseSdf(_) => {
            LAST_MPM_FALLBACK.store(
                MpmGpuFallbackReason::SparseSdfCpuAuthoritative as u8,
                std::sync::atomic::Ordering::Relaxed,
            );
            return None;
        }
    };
    if let Some(eid) = env_id {
        sdf = sdf.with_env(eid);
    }
    Some(sdf)
}

/// Light in volumes, solved on a GPU.
pub(crate) struct LightOnGpu<'a>(pub &'a gauge_gpu::Gpu);

impl gauge_sim::accel::VolumetricLightSolver for LightOnGpu<'_> {
    fn widest(&self) -> usize {
        self.0.widest_cascade()
    }

    fn solve(
        &self,
        problem: &gauge_sim::accel::VolumetricLightProblem<'_>,
    ) -> Option<gauge_sim::accel::VolumetricLightSolution> {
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
        let lit = self.0.light_volume(&gauge_gpu::CascadeVolume {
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
        Some(gauge_sim::accel::VolumetricLightSolution {
            fluence_rgb,
            sweeps: lit.sweeps,
            rel_res: f64::from(lit.rel_res),
        })
    }
}

/// Process-wide `wgpu` implementation of [`gauge_world::backend::AovRenderBackend`] executing the
/// shared GPU sparse $8^3$ DDA volume raymarcher (`volume.wgsl`, `VolumeShadeMode::AcesCgExr`).
pub struct WgpuAovRenderBackend;

impl gauge_world::backend::AovRenderBackend for WgpuAovRenderBackend {
    fn render_sparse_volume_exr(
        &self,
        density: &gauge_geom::vdb::SparseVolume,
        temperature: Option<&gauge_geom::vdb::SparseVolume>,
        cfg: &gauge_world::volume::VolumeRenderConfig,
    ) -> Option<(
        gauge_interchange::exr::ExrImage,
        gauge_world::volume::VolumeRenderStats,
    )> {
        use gauge_raster::volume::{DenseFluenceView, SparseVolumeView};
        use gauge_world::volume::{
            build_volume_raymarch_params, pack_volume_exr_from_buffers, solve_volume_multi_scatter,
        };

        let gpu = gauge_gpu::shared()?;
        let params = build_volume_raymarch_params(density, cfg);
        let multi_field =
            solve_volume_multi_scatter(density, temperature, None, cfg, Some(&LightOnGpu(gpu)));
        let fluence_view = multi_field.as_ref().map(|mf| DenseFluenceView {
            dims: [mf.dims[0] as u32, mf.dims[1] as u32, mf.dims[2] as u32],
            origin: mf.origin,
            voxel_size: mf.voxel_size,
            fluence_rgb: &mf.fluence_rgb,
        });
        let (rgba, aov) = gpu.raymarch_sparse_volume_acescg_aov_with_fluence(
            &params,
            SparseVolumeView::from_sparse(density),
            temperature.map(SparseVolumeView::from_sparse),
            fluence_view,
        )?;
        Some(pack_volume_exr_from_buffers(
            params.width,
            params.height,
            &rgba,
            &aov,
        ))
    }

    fn render_scene_mesh_aovs(
        &self,
        req: &gauge_world::backend::MeshAovSceneRequest<'_>,
    ) -> Option<gauge_world::backend::MeshAovFrameOutput> {
        let gpu = gauge_gpu::shared()?;
        let (surface_aovs, packed_to_src) = rasterize_env_scene_aovs(req, Some(gpu));
        Some(shade_env_surface_aovs(req, &surface_aovs, &packed_to_src))
    }

    fn refine_camera_aov(
        &self,
        session_id: u64,
        glint_mode: &str,
        frame: &mut gauge_world::env::CameraAovFrame,
    ) -> Result<(), String> {
        use std::sync::Mutex;

        let mode = gauge_gpu::optical::OpticalMode::parse_str(glint_mode);
        if mode.is_off() {
            return Ok(());
        }
        let oracle = gauge_gpu::optical::resolve_optical_residual(&mode)?;
        if !oracle.is_active() {
            return Ok(());
        }
        let (w, h) = (frame.width, frame.height);
        let n_px = (w as usize) * (h as usize);
        if n_px == 0 || frame.rgb.len() != n_px * 3 {
            return Ok(());
        }
        let oracle_digest = gauge_gpu::optical::optical_residual_digest_u64_for(oracle.as_ref());
        let key: CameraGlintSessionKey = (
            session_id,
            oracle_digest,
            glint_mode.to_owned(),
            frame.camera_name.clone(),
            w,
            h,
        );
        let entry_arc = {
            let cache = camera_glint_sessions();
            let mut guard = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = guard.get(&key) {
                Arc::clone(existing)
            } else {
                let spec = gauge_gpu::optical::OpticalSessionSpec {
                    width: w,
                    height: h,
                    ..Default::default()
                };
                let session = oracle
                    .open_session(gauge_gpu::shared(), &spec)
                    .map_err(|e| e.to_string())?;
                let arc = Arc::new(Mutex::new(CameraGlintSessionEntry {
                    session,
                    frame_counter: 0,
                    prev_entity: Vec::new(),
                    prev_depth: Vec::new(),
                    prev_canonical: Vec::new(),
                }));
                guard.insert(key, Arc::clone(&arc));
                arc
            }
        };
        let mut entry = entry_arc
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cur_idx = entry.frame_counter;
        let is_cut_or_seek = cur_idx == 0;
        let has_vis = frame.entity_id.len() == n_px
            && frame.depth.len() == n_px
            && frame.canonical_xyz.len() == n_px * 3
            && frame.motion_bwd.len() == n_px * 2;
        let disocc_buf: Option<Vec<f32>> = (!is_cut_or_seek && has_vis).then(|| {
            let cur_shown = gauge_geom::epistemic::Shown {
                entity: frame.entity_id.as_slice().into(),
                depth: frame.depth.as_slice().into(),
                canonical: frame.canonical_xyz.as_slice().into(),
            };
            let prev_shown = (entry.prev_entity.len() == n_px
                && entry.prev_depth.len() == n_px
                && entry.prev_canonical.len() == n_px * 3)
                .then(|| gauge_geom::epistemic::Shown {
                    entity: entry.prev_entity.as_slice().into(),
                    depth: entry.prev_depth.as_slice().into(),
                    canonical: entry.prev_canonical.as_slice().into(),
                });
            gauge_geom::epistemic::disocclusion(
                (w as usize, h as usize),
                &frame.motion_bwd,
                &cur_shown,
                prev_shown.as_ref(),
            )
        });
        let base_is_beauty = frame.direct_rgb.is_none() || !frame.has_decomposed_indirect();
        let aov_slices = CameraAovSlices {
            frame_index: cur_idx,
            is_cut_or_seek,
            base_is_beauty,
            albedo: frame.albedo.as_deref().filter(|a| a.len() == n_px * 3),
            pbr: frame.pbr.as_deref().filter(|p| p.len() == n_px * 4),
            normals_cam: (frame.normals_cam.len() == n_px * 3)
                .then_some(frame.normals_cam.as_slice()),
            depth: (frame.depth.len() == n_px).then_some(frame.depth.as_slice()),
            motion_bwd: (frame.motion_bwd.len() == n_px * 2).then_some(frame.motion_bwd.as_slice()),
            disocclusion: disocc_buf.as_deref(),
            canonical_xyz: (frame.canonical_xyz.len() == n_px * 3)
                .then_some(frame.canonical_xyz.as_slice()),
            entity_id: (frame.entity_id.len() == n_px).then_some(frame.entity_id.as_slice()),
        };

        let refined_rgb = try_refine_camera_aov_gpu(&mut *entry.session, frame, &aov_slices);
        let hdr_rgb = match refined_rgb {
            Some(rgb) => rgb,
            None => {
                let inputs = gauge_gpu::optical::OpticalFrameCpuInputs {
                    width: w,
                    height: h,
                    frame_index: aov_slices.frame_index,
                    is_cut_or_seek: aov_slices.is_cut_or_seek,
                    base_is_beauty: aov_slices.base_is_beauty,
                    base_rgb: frame.direct_radiance_slice(),
                    indirect_diffuse: frame.indirect_diffuse.as_deref(),
                    indirect_specular: frame.indirect_specular.as_deref(),
                    volume_radiance: frame.volume_radiance.as_deref(),
                    sss_radiance: frame.sss_radiance.as_deref(),
                    albedo: aov_slices.albedo,
                    normals_cam: aov_slices.normals_cam,
                    depth: aov_slices.depth,
                    pbr: aov_slices.pbr,
                    motion_bwd: aov_slices.motion_bwd,
                    disocclusion: aov_slices.disocclusion,
                    canonical_xyz: aov_slices.canonical_xyz,
                    entity_id: aov_slices.entity_id,
                    footage_rgb: None,
                    footage_alpha: None,
                    precision: None,
                    anisotropy: None,
                    fixed_noise: None,
                    nfe_override: None,
                };
                entry
                    .session
                    .refine_cpu(&inputs)
                    .map_err(|e| e.to_string())?
                    .hdr_rgb
            }
        };
        entry.frame_counter = cur_idx.saturating_add(1);
        if has_vis {
            entry.prev_entity = frame.entity_id.clone();
            entry.prev_depth = frame.depth.clone();
            entry.prev_canonical = frame.canonical_xyz.clone();
        }
        if hdr_rgb.len() == n_px * 3 {
            frame.rgb = hdr_rgb;
        }
        Ok(())
    }

    fn clear_camera_aov_sessions(&self, session_id: u64) {
        let cache = camera_glint_sessions();
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|k, _| k.0 != session_id);
    }
}

type CameraGlintSessionKey = (u64, u64, String, String, u32, u32);

struct CameraAovSlices<'a> {
    frame_index: u64,
    is_cut_or_seek: bool,
    base_is_beauty: bool,
    albedo: Option<&'a [f32]>,
    pbr: Option<&'a [f32]>,
    normals_cam: Option<&'a [f32]>,
    depth: Option<&'a [f32]>,
    motion_bwd: Option<&'a [f32]>,
    disocclusion: Option<&'a [f32]>,
    canonical_xyz: Option<&'a [f32]>,
    entity_id: Option<&'a [u32]>,
}

fn try_refine_camera_aov_gpu(
    session: &mut dyn gauge_gpu::optical::OpticalResidualSession,
    frame: &gauge_world::env::CameraAovFrame,
    slices: &CameraAovSlices<'_>,
) -> Option<Vec<f32>> {
    let gpu = gauge_gpu::shared()?;
    let (w, h) = (frame.width as usize, frame.height as usize);
    let fb_rgb = |rgb: &[f32]| -> gauge_gpu::FrameBuffer {
        let mut px = Vec::with_capacity(w * h * 4);
        for c in rgb.as_chunks::<3>().0 {
            px.extend_from_slice(&[c[0], c[1], c[2], 1.0]);
        }
        gauge_gpu::FrameBuffer::from_px(w, h, px)
    };
    let fb_scalar = |s: &[f32]| -> gauge_gpu::FrameBuffer {
        let mut px = Vec::with_capacity(w * h * 4);
        for &v in s {
            px.extend_from_slice(&[v, 0.0, 0.0, 1.0]);
        }
        gauge_gpu::FrameBuffer::from_px(w, h, px)
    };
    let fb_vec2 = |v: &[f32]| -> gauge_gpu::FrameBuffer {
        let mut px = Vec::with_capacity(w * h * 4);
        for c in v.as_chunks::<2>().0 {
            px.extend_from_slice(&[c[0], c[1], 0.0, 1.0]);
        }
        gauge_gpu::FrameBuffer::from_px(w, h, px)
    };
    let mut gf = gpu.frame();
    let base_pic = gf.image(&fb_rgb(frame.direct_radiance_slice()));
    let idiff_pic = frame
        .indirect_diffuse
        .as_deref()
        .map(|s| gf.image(&fb_rgb(s)));
    let ispec_pic = frame
        .indirect_specular
        .as_deref()
        .map(|s| gf.image(&fb_rgb(s)));
    let ivol_pic = frame
        .volume_radiance
        .as_deref()
        .map(|s| gf.image(&fb_rgb(s)));
    let isss_pic = frame.sss_radiance.as_deref().map(|s| gf.image(&fb_rgb(s)));
    let alb_pic = slices.albedo.map(|s| gf.image(&fb_rgb(s)));
    let pbr_pic = slices
        .pbr
        .map(|s| gf.image(&gauge_gpu::FrameBuffer::from_px(w, h, s.to_vec())));
    let depth_pic = slices.depth.map(|s| gf.image(&fb_scalar(s)));
    let norm_pic = slices.normals_cam.map(|s| gf.image(&fb_rgb(s)));
    let mot_pic = slices.motion_bwd.map(|s| gf.image(&fb_vec2(s)));
    let dis_pic = slices.disocclusion.map(|s| gf.image(&fb_scalar(s)));
    let can_pic = slices.canonical_xyz.map(|s| gf.image(&fb_rgb(s)));
    let dst = gf.take(frame.width, frame.height);
    let gpu_inputs = gauge_gpu::optical::OpticalFrameGpuInputs {
        width: frame.width,
        height: frame.height,
        frame_index: slices.frame_index,
        is_cut_or_seek: slices.is_cut_or_seek,
        base_is_beauty: slices.base_is_beauty,
        base_radiance: &base_pic.view,
        indirect_diffuse: idiff_pic.as_ref().map(|p| &p.view),
        indirect_specular: ispec_pic.as_ref().map(|p| &p.view),
        volume_radiance: ivol_pic.as_ref().map(|p| &p.view),
        sss_radiance: isss_pic.as_ref().map(|p| &p.view),
        albedo: alb_pic.as_ref().map(|p| &p.view),
        pbr: pbr_pic.as_ref().map(|p| &p.view),
        depth: depth_pic.as_ref().map(|p| &p.view),
        normals: norm_pic.as_ref().map(|p| &p.view),
        motion_bwd: mot_pic.as_ref().map(|p| &p.view),
        ids: None,
        footage_rgb: None,
        footage_alpha: None,
        precision: None,
        anisotropy: None,
        disocclusion: dis_pic.as_ref().map(|p| &p.view),
        canonical_xyz: can_pic.as_ref().map(|p| &p.view),
        entity_id: slices.entity_id,
        surface_aovs: None,
        fixed_noise: None,
        nfe_override: None,
    };
    session
        .refine_gpu(gpu, gf.encoder_mut(), &gpu_inputs, &dst.view)
        .ok()?;
    let rgba = gf.read_floats(&dst)?;
    let mut rgb = Vec::with_capacity(w * h * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[0..3]);
    }
    Some(rgb)
}

struct CameraGlintSessionEntry {
    session: Box<dyn gauge_gpu::optical::OpticalResidualSession>,
    frame_counter: u64,
    prev_entity: Vec<u32>,
    prev_depth: Vec<f32>,
    prev_canonical: Vec<f32>,
}

fn camera_glint_sessions() -> &'static std::sync::Mutex<
    std::collections::HashMap<
        CameraGlintSessionKey,
        Arc<std::sync::Mutex<CameraGlintSessionEntry>>,
    >,
> {
    static SESSIONS: std::sync::OnceLock<
        std::sync::Mutex<
            std::collections::HashMap<
                CameraGlintSessionKey,
                Arc<std::sync::Mutex<CameraGlintSessionEntry>>,
            >,
        >,
    > = std::sync::OnceLock::new();
    SESSIONS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Rasterize a Metric Y-Up [`gauge_world::backend::MeshAovSceneRequest`] into lossless
/// [`gauge_raster::zbuf::SurfaceAovs`] on GPU when `gpu` is available, falling back to the
/// deterministic CPU visibility rasterizer otherwise.
pub(crate) fn rasterize_env_scene_aovs(
    req: &gauge_world::backend::MeshAovSceneRequest<'_>,
    gpu: Option<&gauge_gpu::Gpu>,
) -> (gauge_raster::zbuf::SurfaceAovs, Vec<usize>) {
    let w = req.camera.width.max(1);
    let h = req.camera.height.max(1);
    let packed = pack_env_scene_tris(req);
    if packed.tris.is_empty() {
        return (
            empty_surface_aovs(w as usize, h as usize),
            packed.packed_to_src,
        );
    }
    if let Some(gpu) = gpu {
        let mut frame = gpu.frame();
        if let Some(binned) = frame.bin_meshes(
            &packed.tris,
            gauge_gpu::depth::RASTER_MOTION_STRIDE,
            (w, h),
            (packed.tile_shift, packed.max_nodes),
            None,
            &[],
        ) && let Some(aovs) = frame.vis_emit_aovs(&binned, None, &packed.camera)
            && let Some(read) = frame.read_surface_aovs(&aovs)
        {
            return (read, packed.packed_to_src);
        }
    }
    let tris = gauge_raster::zbuf::RasterTris {
        tris: &packed.tris,
        stride: gauge_gpu::depth::RASTER_MOTION_STRIDE as usize,
        materials: &[],
        textures: &[],
    };
    let size = (w as usize, h as usize);
    let vis = gauge_raster::zbuf::visibility(&tris, size);
    let aovs = gauge_raster::zbuf::surface_aovs(&tris, None, &vis, size, &packed.camera);
    (aovs, packed.packed_to_src)
}

pub(crate) struct PackedEnvScene {
    pub(crate) tris: Vec<f32>,
    pub(crate) packed_to_src: Vec<usize>,
    tile_shift: u32,
    max_nodes: u32,
    pub(crate) camera: gauge_raster::zbuf::SurfaceCamera,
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

fn empty_surface_aovs(w: usize, h: usize) -> gauge_raster::zbuf::SurfaceAovs {
    let mut words = vec![0u32; w * h * gauge_raster::zbuf::SURFACE_AOV_WORDS];
    for px in words
        .as_chunks_mut::<{ gauge_raster::zbuf::SURFACE_AOV_WORDS }>()
        .0
    {
        px[12] = gauge_raster::zbuf::VIS_EMPTY;
        px[13] = gauge_raster::zbuf::VIS_EMPTY;
        px[15] = gauge_raster::zbuf::VIS_EMPTY;
    }
    gauge_raster::zbuf::SurfaceAovs { w, h, words }
}

pub(super) fn pack_env_scene_tris(
    req: &gauge_world::backend::MeshAovSceneRequest<'_>,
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

    let camera = gauge_raster::zbuf::SurfaceCamera {
        right: [right[0] as f32, right[1] as f32, right[2] as f32],
        down: [down[0] as f32, down[1] as f32, down[2] as f32],
        forward: [forward[0] as f32, forward[1] as f32, forward[2] as f32],
        focal: fy as f32,
        center: [cx as f32, cy as f32],
        eye: [eye[0] as f32, eye[1] as f32, eye[2] as f32],
        height: 1.0,
        next: Some(gauge_raster::zbuf::NextCamera {
            focal: fy as f32,
            center: [cx as f32, cy as f32],
            near: NEAR as f32,
        }),
    };

    if req.triangles.is_empty() {
        return PackedEnvScene {
            tris: Vec::new(),
            packed_to_src: Vec::new(),
            tile_shift: gauge_gpu::depth::RASTER_TILE_SHIFTS[0],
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
    let tile_grids = gauge_gpu::depth::RASTER_TILE_SHIFTS.map(|shift| {
        (
            shift + SAMPLES.trailing_zeros(),
            (w as u32).div_ceil(1 << shift),
            (h as u32).div_ceil(1 << shift),
        )
    });
    let mut node_budget = [0u64; gauge_gpu::depth::RASTER_TILE_SHIFTS.len()];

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

    let stride = gauge_gpu::depth::RASTER_MOTION_STRIDE as usize;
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

    let tile_shift = gauge_gpu::depth::raster_tile_shift(node_budget);
    let total_nodes = gauge_gpu::depth::RASTER_TILE_SHIFTS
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

pub(crate) fn shade_env_surface_aovs(
    req: &gauge_world::backend::MeshAovSceneRequest<'_>,
    surface_aovs: &gauge_raster::zbuf::SurfaceAovs,
    packed_to_src: &[usize],
) -> gauge_world::backend::MeshAovFrameOutput {
    let (w, h) = (req.camera.width.max(1), req.camera.height.max(1));
    let n_px = (w as usize) * (h as usize);
    let (pose, prev_inv) = (req.camera.pose, req.camera.prev_pose.inverse());
    let fy = 0.5 * (h as f64) / (0.5 * req.camera.fov_y_deg.clamp(5.0, 160.0).to_radians()).tan();
    let (fx, cx, cy) = (fy, 0.5 * (w as f64), 0.5 * (h as f64));
    let (orig, light_dir, light_col, amb) =
        (pose.trans, req.light_dir, req.light_color, req.ambient);
    let light_env =
        gauge_world::backend::DirectLightEnv::from_key_and_ambient(light_dir, light_col, amb);
    let (mut rgb, mut depth) = (vec![0.0f32; n_px * 3], vec![f32::INFINITY; n_px]);
    let (mut normals_cam, mut motion_bwd) = (vec![0.0f32; n_px * 3], vec![0.0f32; n_px * 2]);
    let (mut world_xyz, mut entity_id) = (vec![f32::NAN; n_px * 3], vec![0u32; n_px]);
    let (mut albedo, mut pbr) = (vec![0.0f32; n_px * 3], vec![f32::NAN; n_px * 4]);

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
            let ground_hit = (req.ground_y.is_finite() && dir_world[1].abs() > 1e-9)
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
                let mut mat = gauge_world::backend::SurfaceMaterial::from_albedo(
                    gauge_world::backend::ground_albedo_at(p_g),
                );
                mat.roughness = 0.78;
                let lit = gauge_world::backend::shade_direct_pbr(
                    nw, view_world, &mat, &light_env, 1.0, true,
                );
                let n_cam = env_norm3(pose.rot.inverse().rotate_vec(nw), [0.0, 0.0, -1.0]);
                depth[idx] = z_g as f32;
                entity_id[idx] = 1;
                for k in 0..3 {
                    rgb[3 * idx + k] = lit[k];
                    albedo[3 * idx + k] = mat.albedo[k];
                    world_xyz[3 * idx + k] = p_g[k] as f32;
                    normals_cam[3 * idx + k] = n_cam[k] as f32;
                }
                pbr[4 * idx..4 * idx + 4].copy_from_slice(&[
                    mat.roughness.clamp(0.0, 1.0),
                    mat.metallic.clamp(0.0, 1.0),
                    1.0,
                    0.0,
                ]);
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
                        gauge_world::backend::SurfaceMaterial::from_albedo(req.tri_colors[src_ti])
                    });
                let lit = gauge_world::backend::shade_direct_pbr(
                    nw, view_world, &mat, &light_env, 1.0, true,
                );
                depth[idx] = sp.depth.max(0.0);
                entity_id[idx] = req.tri_entity_ids[src_ti];
                for k in 0..3 {
                    rgb[3 * idx + k] = lit[k];
                    albedo[3 * idx + k] = mat.albedo[k];
                    world_xyz[3 * idx + k] = sp.world[k];
                    normals_cam[3 * idx + k] = n_cam[k];
                }
                pbr[4 * idx..4 * idx + 4].copy_from_slice(&[
                    mat.roughness.clamp(0.0, 1.0),
                    mat.metallic.clamp(0.0, 1.0),
                    1.0,
                    0.0,
                ]);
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

    gauge_world::backend::MeshAovFrameOutput {
        rgb,
        depth,
        normals_cam,
        motion_bwd,
        world_xyz,
        entity_id,
        albedo: Some(albedo),
        pbr: Some(pbr),
    }
}

/// Construct the shared [`gauge_world::backend::AovRenderBackend`] handle registered by `gauge-engine`.
pub fn wgpu_aov_render_backend() -> Arc<dyn gauge_world::backend::AovRenderBackend> {
    Arc::new(WgpuAovRenderBackend)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gauge_sim::accel::{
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
        let Some(gpu) = gauge_gpu::shared() else {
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
