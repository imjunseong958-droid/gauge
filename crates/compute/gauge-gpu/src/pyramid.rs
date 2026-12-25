//! Multi-resolution Dual Kawase blur/glow pyramid (`O(N)` bandwidth independent of blur radius)
//! and SVD low-rank 2D PSF decomposition (`K ≈ Σ_{i=1}^k σ_i u_i v_i^T`, `k ∈ {1, 2, 3}`, reducing
//! non-separable 2D optical bokeh convolution from `O(r^2)` to `O(k r)`).
//!
//! All passes preserve DC energy (`Σ w_i = 1.0`) and premultiplied linear RGBA invariance.

use super::*;
use gauge_raster::pyramid::{bloom_schedule, kawase_schedule, BloomSpec, LowRankPsf};

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PyramidUniforms {
    a: [u32; 4],
    p: [f32; 4],
    q: [f32; 4],
}

/// A buffer of kind `kind` bound at `binding` for the compute stage, any size, no dynamic offset.
fn compute_buffer(binding: u32, kind: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    let ty = wgpu::BindingType::Buffer {
        ty: kind,
        min_binding_size: None,
        has_dynamic_offset: false,
    };
    wgpu::BindGroupLayoutEntry {
        binding,
        ty,
        count: None,
        visibility: wgpu::ShaderStages::COMPUTE,
    }
}

/// Lazy-compiled GPU pipelines for `pyramid.wgsl`.
pub(crate) struct Kernels {
    layout: wgpu::BindGroupLayout,
    kawase_bilinear: wgpu::ComputePipeline,
    kawase_down: wgpu::ComputePipeline,
    kawase_up: wgpu::ComputePipeline,
    glow_extract: wgpu::ComputePipeline,
    glow_combine: wgpu::ComputePipeline,
    psf_conv_h: wgpu::ComputePipeline,
    psf_conv_v_accum: wgpu::ComputePipeline,
    dummy_weights: wgpu::Buffer,
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-pyramid"),
            entries: &[
                compute_buffer(0, wgpu::BufferBindingType::Uniform),
                texture_entry(1),
                storage_entry(2, WORKING_FORMAT),
                texture_entry(3),
                compute_buffer(4, wgpu::BufferBindingType::Storage { read_only: true }),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-pyramid"),
            source: wgpu::ShaderSource::Wgsl(include_str!("pyramid.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-pyramid"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let dummy_weights = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gauge-pyramid-dummy-weights"),
            contents: bytemuck::cast_slice(&[1.0f32]),
            usage: wgpu::BufferUsages::STORAGE,
        });
        Self {
            layout,
            kawase_bilinear: make("kawase_bilinear"),
            kawase_down: make("kawase_down"),
            kawase_up: make("kawase_up"),
            glow_extract: make("kawase_glow_extract"),
            glow_combine: make("kawase_glow_combine"),
            psf_conv_h: make("psf_conv_h"),
            psf_conv_v_accum: make("psf_conv_v_accum"),
            dummy_weights,
        }
    }
}

impl Gpu {
    pub(crate) fn pyramid_kernels(&self) -> Option<&Kernels> {
        self.pyramid
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(built) => Some(built),
                Err(error) => {
                    eprintln!("gauge-gpu: pyramid kernels did not build: {error}");
                    None
                }
            })
            .as_ref()
    }
}

/// Generate a normalized 2D rotated anamorphic elliptical bokeh PSF with optional bright aperture
/// ring (`edge_ring ∈ [0, 1]`). Returns `(row_major_weights, width, height)`.
#[cfg(test)]
pub fn anamorphic_bokeh_psf(
    radius_x: f32,
    radius_y: f32,
    angle_rad: f32,
    edge_ring: f32,
) -> (Vec<f32>, usize, usize) {
    let rx = radius_x.max(1.0);
    let ry = radius_y.max(1.0);
    let (ca, sa) = (angle_rad.cos(), angle_rad.sin());
    let bound_x = ((rx * ca).hypot(ry * sa)).ceil() as usize + 1;
    let bound_y = ((rx * sa).hypot(ry * ca)).ceil() as usize + 1;
    let w = 2 * bound_x + 1;
    let h = 2 * bound_y + 1;
    let mut k = vec![0.0f32; w * h];
    let mut sum = 0.0f64;
    let ring = edge_ring.clamp(0.0, 1.0);
    for y in 0..h {
        let dy = y as f32 - bound_y as f32;
        for x in 0..w {
            let dx = x as f32 - bound_x as f32;
            let lx = (dx * ca + dy * sa) / rx;
            let ly = (-dx * sa + dy * ca) / ry;
            let r = lx.hypot(ly);
            let cov = (1.0 - r).mul_add(rx.min(ry), 0.5).clamp(0.0, 1.0);
            if cov > 0.0 {
                // Smooth radial ring emphasis typical of cinema anamorphic spherical aberration.
                let profile = 1.0 + ring * (r * r * 1.5);
                let val = cov * profile;
                k[y * w + x] = val;
                sum += f64::from(val);
            }
        }
    }
    if sum > 0.0 {
        let inv = (1.0 / sum) as f32;
        for v in &mut k {
            *v *= inv;
        }
    }
    (k, w, h)
}

impl Frame<'_> {
    fn dispatch_pyramid(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        uniforms: &PyramidUniforms,
        src: &wgpu::TextureView,
        dst: &Picture,
        aux: Option<&wgpu::TextureView>,
        weights: Option<&wgpu::Buffer>,
    ) -> Option<()> {
        let kernels = self.gpu.pyramid_kernels()?;
        let uniform_buf = self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-pyramid-u"),
                contents: bytemuck::bytes_of(uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let aux_view = aux.unwrap_or(&self.gpu.dummy);
        let weight_buf = weights.unwrap_or(&kernels.dummy_weights);
        let group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-pyramid"),
                layout: &kernels.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&dst.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(aux_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: weight_buf.as_entire_binding(),
                    },
                ],
            });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(dst.w.div_ceil(16), dst.h.div_ceil(16), 1);
        Some(())
    }

    /// Multi-resolution Dual Kawase blur targeting Gaussian standard deviation `sigma` (in pixels)
    /// with variance-matched level schedule (`\sigma_{\text{eff}}^2 = \sum \sigma_i^2`).
    ///
    /// Executes in `O(N)` total bandwidth independent of blur radius while preserving exact DC
    /// energy (`Σ w_i = 1.0`) and premultiplied linear alpha invariance.
    pub fn dual_kawase_blur(
        &mut self,
        picture: Picture,
        sigma: f32,
        repeat_edge: bool,
    ) -> Option<Picture> {
        let (levels, delta) = kawase_schedule(sigma, picture.w, picture.h);
        if levels == 0 {
            return Some(picture);
        }
        let kernels = self.gpu.pyramid_kernels()?;
        let bilinear_pipe = kernels.kawase_bilinear.clone();
        let down_pipe = kernels.kawase_down.clone();
        let up_pipe = kernels.kawase_up.clone();
        let mut sizes: Vec<(u32, u32)> = Vec::with_capacity(levels + 1);
        sizes.push((picture.w, picture.h));
        let mut cur = picture;
        for level in 0..levels {
            let (sw, sh) = (cur.w, cur.h);
            let (dw, dh) = ((sw / 2).max(1), (sh / 2).max(1));
            sizes.push((dw, dh));
            let next = self.take(dw, dh);
            let uniforms = PyramidUniforms {
                a: [u32::from(repeat_edge), 0, 0, 0],
                p: [delta, 0.0, sw as f32 / dw as f32, sh as f32 / dh as f32],
                q: [0.0; 4],
            };
            // For multi-level pyramids (`levels >= 2`), level 0 uses the 4-fetch bilinear pass to
            // avoid 20–32 fetches/px at full 4K while inner levels perform full 5/8-tap Kawase.
            let pipe = if levels >= 2 && level == 0 {
                &bilinear_pipe
            } else {
                &down_pipe
            };
            self.dispatch_pyramid(pipe, &uniforms, &cur.view, &next, None, None)?;
            self.release(cur);
            cur = next;
        }
        for level in (0..levels).rev() {
            let (sw, sh) = (cur.w, cur.h);
            let (dw, dh) = sizes[level];
            let next = self.take(dw, dh);
            let uniforms = PyramidUniforms {
                a: [u32::from(repeat_edge), 0, 0, 0],
                p: [delta, 0.0, sw as f32 / dw as f32, sh as f32 / dh as f32],
                q: [0.0; 4],
            };
            let pipe = if levels >= 2 && level == 0 {
                &bilinear_pipe
            } else {
                &up_pipe
            };
            self.dispatch_pyramid(pipe, &uniforms, &cur.view, &next, None, None)?;
            self.release(cur);
            cur = next;
        }
        Some(cur)
    }

    /// Physically-based multiscale anamorphic HDR optical bloom (`stylize.bloom@1`):
    /// soft-knee linear HDR extraction -> Karis (2014) firefly-suppressed mip-0 downsample ->
    /// anisotropic 5-tap Dual-Kawase mip pyramid -> progressive `scatter`-weighted veiling-glare
    /// upsample (dyadic power-law PSF approximation with exact DC preservation) -> tinted additive
    /// combine in premultiplied linear RGBA32F.
    pub fn anamorphic_bloom(&mut self, picture: Picture, spec: BloomSpec) -> Option<Picture> {
        let (levels, dx, dy) = bloom_schedule(spec.radius, spec.anamorphic, picture.w, picture.h);
        if spec.intensity <= 0.0 || levels == 0 {
            return Some(picture);
        }
        let kernels = self.gpu.pyramid_kernels()?;
        let extract_pipe = kernels.glow_extract.clone();
        let down_pipe = kernels.kawase_down.clone();
        let up_pipe = kernels.kawase_up.clone();
        let combine_pipe = kernels.glow_combine.clone();
        let full = (picture.w, picture.h);

        let extracted = self.take(full.0, full.1);
        let u_ext = PyramidUniforms {
            a: [0; 4],
            p: [spec.threshold.max(0.0), spec.knee.max(1e-4), 0.0, 0.0],
            q: [0.0; 4],
        };
        self.dispatch_pyramid(&extract_pipe, &u_ext, &picture.view, &extracted, None, None)?;

        let mut mips: Vec<Picture> = Vec::with_capacity(levels);
        let mut prev_w = full.0;
        let mut prev_h = full.1;
        for level in 0..levels {
            let (dw, dh) = ((prev_w / 2).max(1), (prev_h / 2).max(1));
            let next = self.take(dw, dh);
            let src_view = if level == 0 {
                &extracted.view
            } else {
                &mips[level - 1].view
            };
            let uniforms = PyramidUniforms {
                // Karis inverse-luminance firefly weighting on mip 0.
                a: [0, u32::from(level == 0), 0, 0],
                p: [dx, dy, prev_w as f32 / dw as f32, prev_h as f32 / dh as f32],
                q: [0.0; 4],
            };
            self.dispatch_pyramid(&down_pipe, &uniforms, src_view, &next, None, None)?;
            mips.push(next);
            prev_w = dw;
            prev_h = dh;
        }
        self.release(extracted);

        let scatter = spec.scatter.clamp(0.0, 0.95);
        let mut cur = mips.pop().expect("levels >= 1");
        while let Some(down_lvl) = mips.pop() {
            let (sw, sh) = (cur.w, cur.h);
            let (dw, dh) = (down_lvl.w, down_lvl.h);
            let blended = self.take(dw, dh);
            let uniforms = PyramidUniforms {
                a: [0, 0, 0, 1],
                p: [dx, dy, sw as f32 / dw as f32, sh as f32 / dh as f32],
                q: [scatter, 0.0, 0.0, 0.0],
            };
            self.dispatch_pyramid(
                &up_pipe,
                &uniforms,
                &cur.view,
                &blended,
                Some(&down_lvl.view),
                None,
            )?;
            self.release(cur);
            self.release(down_lvl);
            cur = blended;
        }

        // Upsample mip 0 back to full resolution.
        let glow_full = self.take(full.0, full.1);
        let u_final_up = PyramidUniforms {
            a: [0, 0, 0, 0],
            p: [
                dx,
                dy,
                cur.w as f32 / full.0 as f32,
                cur.h as f32 / full.1 as f32,
            ],
            q: [0.0; 4],
        };
        self.dispatch_pyramid(&up_pipe, &u_final_up, &cur.view, &glow_full, None, None)?;
        self.release(cur);

        let out = self.take(full.0, full.1);
        let u_comb = PyramidUniforms {
            a: [1, 0, 0, 0],
            p: [spec.intensity, 0.0, 0.0, 0.0],
            q: [spec.tint[0], spec.tint[1], spec.tint[2], 1.0],
        };
        self.dispatch_pyramid(
            &combine_pipe,
            &u_comb,
            &picture.view,
            &out,
            Some(&glow_full.view),
            None,
        )?;
        self.release(glow_full);
        self.release(picture);
        Some(out)
    }

    /// Convolve `picture` with an SVD low-rank 2D PSF (`K ≈ Σ_{i=1}^k σ_i u_i v_i^T`, `k ∈ 1..=3`)
    /// using `k` separable 1D horizontal + vertical-accumulate GPU passes (`O(k r)` bandwidth).
    pub fn convolve_low_rank_psf(
        &mut self,
        picture: Picture,
        psf: &LowRankPsf,
        repeat_edge: bool,
    ) -> Option<Picture> {
        if psf.components.is_empty() {
            return Some(picture);
        }
        let kernels = self.gpu.pyramid_kernels()?;
        let h_pipe = kernels.psf_conv_h.clone();
        let v_pipe = kernels.psf_conv_v_accum.clone();
        let size = (picture.w, picture.h);
        let rx = (psf.width / 2) as u32;
        let ry = (psf.height / 2) as u32;
        let mut accum: Option<Picture> = None;

        for (idx, (sigma, u_vec, v_vec)) in psf.components.iter().enumerate() {
            let v_buf = self
                .gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-psf-v"),
                    contents: bytemuck::cast_slice(v_vec),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let u_buf = self
                .gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("gauge-psf-u"),
                    contents: bytemuck::cast_slice(u_vec),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let horiz = self.take(size.0, size.1);
            let uh = PyramidUniforms {
                a: [u32::from(repeat_edge), v_vec.len() as u32, rx, 0],
                p: [1.0, 0.0, 0.0, 0.0],
                q: [0.0; 4],
            };
            self.dispatch_pyramid(&h_pipe, &uh, &picture.view, &horiz, None, Some(&v_buf))?;

            let next_acc = self.take(size.0, size.1);
            let uv = PyramidUniforms {
                a: [
                    u32::from(repeat_edge),
                    u_vec.len() as u32,
                    ry,
                    u32::from(idx > 0),
                ],
                p: [*sigma, 0.0, 0.0, 0.0],
                q: [0.0; 4],
            };
            let prev_view = accum.as_ref().map(|p| p.view.clone());
            self.dispatch_pyramid(
                &v_pipe,
                &uv,
                &horiz.view,
                &next_acc,
                prev_view.as_ref(),
                Some(&u_buf),
            )?;
            self.release(horiz);
            if let Some(old) = accum.replace(next_acc) {
                self.release(old);
            }
        }
        self.release(picture);
        accum
    }
}

/// Direct dense 2D PSF convolution on CPU (ground truth for validating SVD low-rank fidelity).
#[cfg(test)]
pub fn convolve_2d_psf_cpu(
    img: &Image,
    kernel: &[f32],
    kw: usize,
    kh: usize,
    repeat_edge: bool,
) -> Image {
    let (w, h) = (img.w, img.h);
    let mut out = Image::new(w, h);
    let rx = (kw / 2) as isize;
    let ry = (kh / 2) as isize;
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for ky in 0..kh {
                for kx in 0..kw {
                    let wt = kernel[ky * kw + kx];
                    if wt != 0.0 {
                        let (sx, sy) =
                            (x as isize + kx as isize - rx, y as isize + ky as isize - ry);
                        let p = if repeat_edge {
                            img.get_clamped(sx, sy)
                        } else {
                            img.get_or_clear(sx, sy)
                        };
                        for c in 0..4 {
                            acc[c] += p[c] * wt;
                        }
                    }
                }
            }
            let at = (y * w + x) * 4;
            out.px[at..at + 4].copy_from_slice(&acc);
        }
    }
    out
}
