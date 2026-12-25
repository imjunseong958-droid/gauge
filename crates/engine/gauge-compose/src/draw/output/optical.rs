//! Full-AOV Tier-2 optical residual refinement (`GLINT 0003+` / `ZeroModel`) for `gauge-compose`.
//!
//! Extracted from `draw/output.rs` to keep every module under the 1600-LOC cap while passing
//! complete 3D visibility (`SurfaceAovsOnGpu` / `mesh_aovs`), backward `disocclusion`, and
//! decomposed radiance passes (`scene_radiance_parts`) into `OpticalResidualSession`.

use super::*;
use gauge_gpu::optical::{OpticalFrameCpuInputs, OpticalFrameGpuInputs, OpticalSessionSpec};
use gauge_raster::zbuf::SurfaceAovs;

struct UnpackedSurfaceAovs {
    depth: Vec<f32>,
    normals_cam: Vec<f32>,
    motion_bwd: Vec<f32>,
    canonical_xyz: Vec<f32>,
    entity_id: Vec<u32>,
}

fn unpack_surface_aovs(aovs: &SurfaceAovs) -> UnpackedSurfaceAovs {
    let n = aovs.w * aovs.h;
    let mut depth = vec![0.0f32; n];
    let mut normals_cam = vec![0.0f32; n * 3];
    let mut motion_bwd = vec![0.0f32; n * 2];
    let mut canonical_xyz = vec![f32::NAN; n * 3];
    let mut entity_id = vec![0u32; n];
    for y in 0..aovs.h {
        for x in 0..aovs.w {
            let idx = y * aovs.w + x;
            let sp = aovs.at(x, y);
            if sp.entity.is_none() {
                continue;
            }
            depth[idx] = sp.depth;
            normals_cam[3 * idx] = sp.normal[0];
            normals_cam[3 * idx + 1] = sp.normal[1];
            normals_cam[3 * idx + 2] = sp.normal[2];
            if let Some([mx, my]) = sp.motion {
                motion_bwd[2 * idx] = mx;
                motion_bwd[2 * idx + 1] = my;
            }
            if let Some([cx, cy, cz]) = sp.canonical {
                canonical_xyz[3 * idx] = cx;
                canonical_xyz[3 * idx + 1] = cy;
                canonical_xyz[3 * idx + 2] = cz;
            }
            entity_id[idx] = sp.entity.map_or(0, |e| e.saturating_add(1));
        }
    }
    UnpackedSurfaceAovs {
        depth,
        normals_cam,
        motion_bwd,
        canonical_xyz,
        entity_id,
    }
}

fn shown_of(u: &UnpackedSurfaceAovs) -> gauge_geom::epistemic::Shown<'_> {
    gauge_geom::epistemic::Shown {
        entity: (&u.entity_id).into(),
        depth: (&u.depth).into(),
        canonical: (&u.canonical_xyz).into(),
    }
}

fn compute_disocclusion(
    cur: &UnpackedSurfaceAovs,
    prev: Option<&UnpackedSurfaceAovs>,
    w: usize,
    h: usize,
) -> Vec<f32> {
    let before = prev.map(shown_of);
    gauge_geom::epistemic::disocclusion((w, h), &cur.motion_bwd, &shown_of(cur), before.as_ref())
}

fn image_from_rgb(rgb: &[f32], w: usize, h: usize) -> Image {
    let mut img = Image::new(w, h);
    for (dst, src) in img
        .px
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(rgb.as_chunks::<3>().0)
    {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = 1.0;
    }
    img
}

fn image_from_rgba(rgba: &[f32], w: usize, h: usize) -> Image {
    let mut img = Image::new(w, h);
    img.px.copy_from_slice(rgba);
    img
}

fn image_from_scalar(vals: &[f32], w: usize, h: usize) -> Image {
    let mut img = Image::new(w, h);
    for (dst, &v) in img.px.as_chunks_mut::<4>().0.iter_mut().zip(vals.iter()) {
        dst[0] = v;
        dst[3] = 1.0;
    }
    img
}

fn image_from_vec2(vals: &[f32], w: usize, h: usize) -> Image {
    let mut img = Image::new(w, h);
    for (dst, src) in img
        .px
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(vals.as_chunks::<2>().0)
    {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[3] = 1.0;
    }
    img
}

fn nonzero_rgb_slice(slice: &[f32], expected_len: usize) -> Option<&[f32]> {
    (slice.len() == expected_len && slice.iter().any(|&v| v != 0.0)).then_some(slice)
}

impl Drawing {
    fn has_active_3d_meshes(&self, at: Time) -> bool {
        self.sequences.first().is_some_and(|seq| {
            seq.tracks.iter().any(|track| {
                track.shows
                    && track.shown.iter().any(|shown| {
                        shown.shows(at)
                            && shown.plan.three_d
                            && matches!(shown.plan.source, Source::Mesh)
                    })
            })
        })
    }

    fn has_active_sim_env(&self) -> bool {
        self.sequences
            .first()
            .is_some_and(|seq| seq.env_cache.is_some())
    }

    /// Zero-Copy Tier-2 optical residual refinement recorded directly onto `frame`'s command
    /// encoder before `finish*` / `finish_async` / `queue_finish`, threading optional GPU-resident
    /// `SurfaceAovsOnGpu` (zero extra tile walk) and decomposed radiance passes into
    /// `OpticalFrameGpuInputs`.
    pub(in crate::draw) fn refine_picture_gpu(
        &self,
        frame: &mut gauge_gpu::Frame<'_>,
        canvas: gauge_gpu::Picture,
        at: Time,
        scale: f64,
        gpu_surface_aovs: Option<&gauge_gpu::depth::SurfaceAovsOnGpu>,
    ) -> gauge_gpu::Picture {
        let oracle = self.current_optical_oracle();
        if self.pass != Pass::Picture || !oracle.is_active() {
            return canvas;
        }
        let is_cut_or_seek = {
            let mut last = self
                .optical_last_at
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cut = last.is_none_or(|prev| self.step.flicks() <= 0 || at != prev + self.step);
            *last = Some(at);
            cut
        };
        let mut sess_guard = self
            .optical_session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if sess_guard.is_none() {
            let spec = OpticalSessionSpec {
                width: canvas.w,
                height: canvas.h,
                nfe: self.glint_nfe,
                ..Default::default()
            };
            match oracle.open_session(Some(frame.gpu()), &spec) {
                Ok(s) => *sess_guard = Some(s),
                Err(_) => return canvas,
            }
        }
        let Some(session) = sess_guard.as_mut() else {
            return canvas;
        };
        if is_cut_or_seek {
            session.reset_temporal_state();
        }

        let (w, h) = (canvas.w as usize, canvas.h as usize);
        let has_meshes = self.has_active_3d_meshes(at);
        let has_env = self.has_active_sim_env();
        let metric_out = self
            .sequences
            .first()
            .is_some_and(|s| s.frame == gauge_model::world::SpatialFrame::MetricYUp);
        let gpu_surface_aovs = (!has_env && !metric_out)
            .then_some(gpu_surface_aovs)
            .flatten();

        let mut uploaded: Vec<gauge_gpu::Picture> = Vec::new();
        let mut depth_pic: Option<usize> = None;
        let mut normals_pic: Option<usize> = None;
        let mut motion_pic: Option<usize> = None;
        let mut canon_pic: Option<usize> = None;
        let mut disocc_pic: Option<usize> = None;
        let mut entity_ids: Option<Vec<u32>> = None;

        if has_meshes || has_env {
            let maovs = self.mesh_aovs(at, scale);
            if maovs.pixels.w == w && maovs.pixels.h == h {
                let unpacked = unpack_surface_aovs(&maovs.pixels);
                let mut push_pic = |img: &Image| -> usize {
                    let pic = frame.image(img);
                    let idx = uploaded.len();
                    uploaded.push(pic);
                    idx
                };
                if !is_cut_or_seek {
                    let prev_unpacked = (at >= self.step)
                        .then(|| self.mesh_aovs(at - self.step, scale))
                        .filter(|p| p.pixels.w == w && p.pixels.h == h)
                        .map(|p| unpack_surface_aovs(&p.pixels));
                    let disocc = compute_disocclusion(&unpacked, prev_unpacked.as_ref(), w, h);
                    disocc_pic = Some(push_pic(&image_from_scalar(&disocc, w, h)));
                }
                // `SurfaceAovsOnGpu` is emitted without canonical coordinates (`canonical = None`),
                // so always supply exact canonical_xyz from `mesh_aovs` to match CPU/Python.
                canon_pic = Some(push_pic(&image_from_rgb(&unpacked.canonical_xyz, w, h)));
                if gpu_surface_aovs.is_none() {
                    depth_pic = Some(push_pic(&image_from_scalar(&unpacked.depth, w, h)));
                    normals_pic = Some(push_pic(&image_from_rgb(&unpacked.normals_cam, w, h)));
                    motion_pic = Some(push_pic(&image_from_vec2(&unpacked.motion_bwd, w, h)));
                    entity_ids = Some(unpacked.entity_id);
                }
            }
        }

        // 2. Upload decomposed radiance & surface material passes when 3D meshes or SimEnv are present.
        let mut idiff_pic: Option<usize> = None;
        let mut ispec_pic: Option<usize> = None;
        let mut ivol_pic: Option<usize> = None;
        let mut isss_pic: Option<usize> = None;
        let mut albedo_pic: Option<usize> = None;
        let mut pbr_pic: Option<usize> = None;

        if has_meshes {
            let parts = self.scene_radiance_parts(at, scale);
            if parts.direct.width == canvas.w && parts.direct.height == canvas.h {
                let mut push_opt_rgb = |slice: &[f32]| -> Option<usize> {
                    if slice.len() != w * h * 3 || !slice.iter().any(|&v| v != 0.0) {
                        return None;
                    }
                    let pic = frame.image(&image_from_rgb(slice, w, h));
                    let idx = uploaded.len();
                    uploaded.push(pic);
                    Some(idx)
                };
                idiff_pic = push_opt_rgb(&parts.indirect_diffuse);
                ispec_pic = push_opt_rgb(&parts.indirect_specular);
                ivol_pic = push_opt_rgb(&parts.volume);
                isss_pic = push_opt_rgb(&parts.subsurface);
                if parts.albedo.len() == w * h * 3 {
                    let pic = frame.image(&image_from_rgb(&parts.albedo, w, h));
                    albedo_pic = Some(uploaded.len());
                    uploaded.push(pic);
                }
                if parts.pbr.len() == w * h * 4 {
                    let pic = frame.image(&image_from_rgba(&parts.pbr, w, h));
                    pbr_pic = Some(uploaded.len());
                    uploaded.push(pic);
                }
            }
        } else if has_env
            && let Some((albedo, pbr)) = self.sim_env_albedo_pbr(at, (w, h), Some(frame.gpu()))
        {
            let apic = frame.image(&image_from_rgb(&albedo, w, h));
            albedo_pic = Some(uploaded.len());
            uploaded.push(apic);
            let ppic = frame.image(&image_from_rgba(&pbr, w, h));
            pbr_pic = Some(uploaded.len());
            uploaded.push(ppic);
        }

        let dst = frame.take(canvas.w, canvas.h);
        let frame_idx = if self.step.flicks() > 0 {
            (at.flicks().max(0) / self.step.flicks()) as u64
        } else {
            0
        };
        let view_of = |slot: Option<usize>| slot.map(|i| &uploaded[i].view);
        let inputs = OpticalFrameGpuInputs {
            width: canvas.w,
            height: canvas.h,
            frame_index: frame_idx,
            is_cut_or_seek,
            base_is_beauty: true,
            base_radiance: &canvas.view,
            indirect_diffuse: view_of(idiff_pic),
            indirect_specular: view_of(ispec_pic),
            volume_radiance: view_of(ivol_pic),
            sss_radiance: view_of(isss_pic),
            albedo: view_of(albedo_pic),
            pbr: view_of(pbr_pic),
            depth: view_of(depth_pic),
            normals: view_of(normals_pic),
            motion_bwd: view_of(motion_pic),
            ids: None,
            footage_rgb: None,
            footage_alpha: None,
            precision: None,
            anisotropy: None,
            disocclusion: view_of(disocc_pic),
            canonical_xyz: view_of(canon_pic),
            entity_id: entity_ids.as_deref(),
            surface_aovs: gpu_surface_aovs,
            fixed_noise: None,
            nfe_override: self.glint_nfe,
        };
        let gpu = frame.gpu();
        let refined = session.refine_gpu(gpu, frame.encoder_mut(), &inputs, &dst.view);
        for pic in uploaded {
            frame.release(pic);
        }
        match refined {
            Ok(_) => {
                frame.release(canvas);
                dst
            }
            Err(_) => {
                frame.release(dst);
                canvas
            }
        }
    }

    /// CPU Tier-2 optical residual refinement on linear RGBA `image`, populating full 3D
    /// visibility AOVs (`mesh_aovs`), exact backward `disocclusion`, and decomposed radiance
    /// passes (`scene_radiance_parts`) whenever 3D meshes or a `SimEnv` are active.
    pub(super) fn refine_picture_cpu(&self, image: &mut Image, at: Time, scale: f64) {
        let oracle = self.current_optical_oracle();
        if self.pass != Pass::Picture || !oracle.is_active() {
            return;
        }
        let (w, h) = (image.w, image.h);
        if w == 0 || h == 0 {
            return;
        }
        let is_cut_or_seek = {
            let mut last = self
                .optical_last_at
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cut = last.is_none_or(|prev| self.step.flicks() <= 0 || at != prev + self.step);
            *last = Some(at);
            cut
        };
        let mut sess_guard = self
            .optical_session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if sess_guard.is_none() {
            let spec = OpticalSessionSpec {
                width: w as u32,
                height: h as u32,
                nfe: self.glint_nfe,
                ..Default::default()
            };
            match oracle.open_session(None, &spec) {
                Ok(s) => *sess_guard = Some(s),
                Err(_) => return,
            }
        }
        let Some(session) = sess_guard.as_mut() else {
            return;
        };
        if is_cut_or_seek {
            session.reset_temporal_state();
        }
        let mut base_rgb = Vec::with_capacity(w * h * 3);
        for px in image.px.as_chunks::<4>().0 {
            base_rgb.extend_from_slice(&px[0..3]);
        }

        let has_meshes = self.has_active_3d_meshes(at);
        let has_env = self.has_active_sim_env();
        let surface_opt = (has_meshes || has_env)
            .then(|| self.mesh_aovs(at, scale))
            .filter(|m| m.pixels.w == w && m.pixels.h == h)
            .map(|m| unpack_surface_aovs(&m.pixels));
        let disocc_opt = (!is_cut_or_seek)
            .then(|| {
                surface_opt.as_ref().map(|cur| {
                    let prev = (at >= self.step)
                        .then(|| self.mesh_aovs(at - self.step, scale))
                        .filter(|p| p.pixels.w == w && p.pixels.h == h)
                        .map(|p| unpack_surface_aovs(&p.pixels));
                    compute_disocclusion(cur, prev.as_ref(), w, h)
                })
            })
            .flatten();
        let parts_opt = has_meshes
            .then(|| self.scene_radiance_parts(at, scale))
            .filter(|p| p.direct.width as usize == w && p.direct.height as usize == h);
        let env_mat_opt = (!has_meshes && has_env)
            .then(|| self.sim_env_albedo_pbr(at, (w, h), None))
            .flatten();

        let frame_idx = if self.step.flicks() > 0 {
            (at.flicks().max(0) / self.step.flicks()) as u64
        } else {
            0
        };
        let rgb_len = w * h * 3;
        let inputs = OpticalFrameCpuInputs {
            width: w as u32,
            height: h as u32,
            frame_index: frame_idx,
            is_cut_or_seek,
            base_is_beauty: true,
            base_rgb: &base_rgb,
            indirect_diffuse: parts_opt
                .as_ref()
                .and_then(|p| nonzero_rgb_slice(&p.indirect_diffuse, rgb_len)),
            indirect_specular: parts_opt
                .as_ref()
                .and_then(|p| nonzero_rgb_slice(&p.indirect_specular, rgb_len)),
            volume_radiance: parts_opt
                .as_ref()
                .and_then(|p| nonzero_rgb_slice(&p.volume, rgb_len)),
            sss_radiance: parts_opt
                .as_ref()
                .and_then(|p| nonzero_rgb_slice(&p.subsurface, rgb_len)),
            albedo: parts_opt
                .as_ref()
                .and_then(|p| (p.albedo.len() == w * h * 3).then_some(p.albedo.as_slice()))
                .or_else(|| env_mat_opt.as_ref().map(|(a, _)| a.as_slice())),
            normals_cam: surface_opt.as_ref().map(|s| s.normals_cam.as_slice()),
            depth: surface_opt.as_ref().map(|s| s.depth.as_slice()),
            pbr: parts_opt
                .as_ref()
                .and_then(|p| (p.pbr.len() == w * h * 4).then_some(p.pbr.as_slice()))
                .or_else(|| env_mat_opt.as_ref().map(|(_, p)| p.as_slice())),
            motion_bwd: surface_opt.as_ref().map(|s| s.motion_bwd.as_slice()),
            disocclusion: disocc_opt.as_deref(),
            canonical_xyz: surface_opt.as_ref().map(|s| s.canonical_xyz.as_slice()),
            entity_id: surface_opt.as_ref().map(|s| s.entity_id.as_slice()),
            footage_rgb: None,
            footage_alpha: None,
            precision: None,
            anisotropy: None,
            fixed_noise: None,
            nfe_override: self.glint_nfe,
        };
        if let Ok(out) = session.refine_cpu(&inputs)
            && out.hdr_rgb.len() == w * h * 3
        {
            for (dst, src) in image
                .px
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(out.hdr_rgb.as_chunks::<3>().0)
            {
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
            }
        }
    }
}
