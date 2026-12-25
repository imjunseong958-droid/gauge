//! GPU-native motion graphics rasterizers (`gen=shape@1` and `gen=particles@1`), matching
//! `gauge-motion`'s CPU reference directly in VRAM without full-frame CPU rasterization or PCIe
//! uploads.

use super::*;

/// Tile / Y-band dimension in pixels (matches `@workgroup_size(16, 16)`).
pub const TILE_SIZE: usize = 16;

/// How a GPU shape is filled (`gauge_motion::Paint`). Colors are premultiplied linear RGBA.
#[derive(Clone, Debug)]
pub enum GpuPaint {
    Solid([f32; 4]),
    Linear {
        from: [f32; 2],
        to: [f32; 2],
        colors: [[f32; 4]; 2],
    },
    Radial {
        from: [f32; 2],
        to: [f32; 2],
        colors: [[f32; 4]; 2],
    },
    Corners([[f32; 4]; 4]),
    Checker {
        from: [f32; 2],
        cell: f32,
        colors: [[f32; 4]; 2],
    },
    Grid {
        from: [f32; 2],
        cell: f32,
        line: f32,
        colors: [[f32; 4]; 2],
    },
    Dots {
        from: [f32; 2],
        cell: f32,
        radius: f32,
        colors: [[f32; 4]; 2],
    },
    Triangles {
        from: [f32; 2],
        cell: f32,
        radius: f32,
        colors: [[f32; 4]; 3],
    },
}

/// One trimmed & tapered stroke segment for `motion_shape.wgsl` (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuStrokeSeg {
    /// `[ax, ay, bx, by]` in pixel coordinates.
    pub ab: [f32; 4],
    /// `[half_width_a, half_width_b, 0.0, 0.0]` in pixels.
    pub halves: [f32; 4],
}

/// Pre-binned shape geometry for [`Frame::draw_shape`].
#[derive(Clone, Debug)]
pub struct GpuShapeData {
    pub width: u32,
    pub height: u32,
    pub center: [f32; 2],
    /// Exclusive pixel bounding box `[x0, y0, x1, y1]` of the fill contours.
    pub fill_bbox: [u32; 4],
    /// Center-relative bounding box `[left, top, right, bottom]` used by [`GpuPaint::Corners`].
    pub around: [f32; 4],
    pub paint: GpuPaint,
    /// Non-horizontal fill edges oriented with `y_lo < y_hi`: `[x_at_y_lo, y_lo, y_hi, dx_over_dy]`.
    pub fill_edges: Vec<[f32; 4]>,
    /// CSR offsets per 16-row horizontal Y-band (`height.div_ceil(16) + 1` entries).
    pub fill_band_offsets: Vec<u32>,
    /// Fill edge indices per Y-band.
    pub fill_band_refs: Vec<u32>,
    /// Premultiplied linear RGBA stroke color.
    pub stroke_color: [f32; 4],
    pub stroke_segs: Vec<GpuStrokeSeg>,
    /// CSR offsets per 16x16 tile (`tiles_x * tiles_y + 1` entries).
    pub stroke_tile_offsets: Vec<u32>,
    /// Stroke segment indices per 16x16 tile.
    pub stroke_tile_refs: Vec<u32>,
}

impl GpuShapeData {
    #[inline]
    pub fn has_fill(&self) -> bool {
        !self.fill_edges.is_empty()
            && !self.fill_band_refs.is_empty()
            && self.fill_bbox[2] > self.fill_bbox[0]
            && self.fill_bbox[3] > self.fill_bbox[1]
    }

    #[inline]
    pub fn has_stroke(&self) -> bool {
        self.stroke_color[3] > 0.0
            && !self.stroke_segs.is_empty()
            && !self.stroke_tile_refs.is_empty()
    }
}

/// One alive particle for `motion_particles.wgsl` (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuParticle {
    /// `[x, y, radius, inner]` in pixels.
    pub pos_rad: [f32; 4],
    /// Premultiplied linear RGBA.
    pub color: [f32; 4],
}

/// Pre-binned alive particles (oldest-first per 16x16 tile) for [`Frame::draw_particles`].
#[derive(Clone, Debug)]
pub struct GpuParticlesData {
    pub width: u32,
    pub height: u32,
    pub particles: Vec<GpuParticle>,
    /// CSR offsets per 16x16 tile (`tiles_x * tiles_y + 1` entries).
    pub tile_offsets: Vec<u32>,
    /// Particle indices per tile, ordered oldest-first for exact Porter-Duff `over`.
    pub tile_refs: Vec<u32>,
}

/// Compact KB-scale audio-reactive visualization payload for [`Frame::draw_sound`].
#[derive(Clone, Debug)]
pub struct GpuSoundData {
    pub width: u32,
    pub height: u32,
    /// Origin offset `(x0, y0)` in full-frame pixel coordinates (supports Wave 3 tight-RoI).
    pub origin: [f32; 2],
    /// Left edge `middle_x - wide / 2` in full-frame pixel coordinates.
    pub left_x: f32,
    /// Bottom edge `middle_y + high / 2` (spectrum) or center `middle_y` (waveform).
    pub base_y: f32,
    pub wide: f32,
    pub high: f32,
    /// Bar fill ratio `0.7` (spectrum) or half stroke width `0.5 * line_px` (waveform).
    pub ratio_or_half_stroke: f32,
    /// Horizontal spacing per bar (`wide / bars`) or per waveform sample (`wide / (bars - 1)`).
    pub step_x: f32,
    /// `0` = spectrum bars, `1` = waveform polyline.
    pub mode: u32,
    /// Premultiplied linear RGBA color.
    pub color: [f32; 4],
    /// Per-bar loudness `[0, 1]` (spectrum) or clamped wave samples `[-1, 1]` (waveform).
    pub values: Vec<f32>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SoundUniforms {
    dims: [u32; 4],
    origin_box: [f32; 4],
    geom: [f32; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShapeUniforms {
    dims: [u32; 4],
    fill_bbox: [u32; 4],
    center_pat: [f32; 4],
    paint_pts: [f32; 4],
    around: [f32; 4],
    c0: [f32; 4],
    c1: [f32; 4],
    c2: [f32; 4],
    c3: [f32; 4],
    stroke_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ParticleUniforms {
    width: u32,
    height: u32,
    tiles_x: u32,
    tiles_y: u32,
}

/// Premultiplied linear RGBA -> premultiplied sRGB RGBA, matching `gauge_motion::shape::encoded`.
fn encode_premul_srgb(color: [f32; 4]) -> [f32; 4] {
    let alpha = color[3];
    if alpha <= 0.0 {
        return [0.0; 4];
    }
    let to = |v: f32| gauge_color::linear_to_srgb((v / alpha).clamp(0.0, 1.0)) * alpha;
    [to(color[0]), to(color[1]), to(color[2]), alpha]
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn dst_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: WORKING_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

/// Lazy-compiled GPU pipelines for `gen=shape@1`, `gen=particles@1`, and `gen=sound`.
pub struct Kernels {
    shape_layout: wgpu::BindGroupLayout,
    shape_pipeline: wgpu::ComputePipeline,
    particles_layout: wgpu::BindGroupLayout,
    particles_pipeline: wgpu::ComputePipeline,
    sound_layout: wgpu::BindGroupLayout,
    sound_pipeline: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let shape_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-motion-shape"),
            entries: &[
                uniform_entry(0),
                dst_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
                storage_entry(6),
                storage_entry(7),
            ],
        });
        let shape_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-motion-shape"),
            source: wgpu::ShaderSource::Wgsl(include_str!("motion_shape.wgsl").into()),
        });
        let shape_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-motion-shape"),
            bind_group_layouts: &[Some(&shape_layout)],
            immediate_size: 0,
        });
        let shape_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("shape_draw"),
            layout: Some(&shape_pl),
            module: &shape_module,
            entry_point: Some("shape_draw"),
            compilation_options: Default::default(),
            cache: None,
        });

        let particles_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-motion-particles"),
            entries: &[
                uniform_entry(0),
                dst_entry(1),
                storage_entry(2),
                storage_entry(3),
                storage_entry(4),
            ],
        });
        let particles_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-motion-particles"),
            source: wgpu::ShaderSource::Wgsl(include_str!("motion_particles.wgsl").into()),
        });
        let particles_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-motion-particles"),
            bind_group_layouts: &[Some(&particles_layout)],
            immediate_size: 0,
        });
        let particles_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("particles_draw"),
            layout: Some(&particles_pl),
            module: &particles_module,
            entry_point: Some("particles_draw"),
            compilation_options: Default::default(),
            cache: None,
        });

        let sound_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-motion-sound"),
            entries: &[uniform_entry(0), dst_entry(1), storage_entry(2)],
        });
        let sound_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-motion-sound"),
            source: wgpu::ShaderSource::Wgsl(include_str!("motion_sound.wgsl").into()),
        });
        let sound_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-motion-sound"),
            bind_group_layouts: &[Some(&sound_layout)],
            immediate_size: 0,
        });
        let sound_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sound_draw"),
            layout: Some(&sound_pl),
            module: &sound_module,
            entry_point: Some("sound_draw"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            shape_layout,
            shape_pipeline,
            particles_layout,
            particles_pipeline,
            sound_layout,
            sound_pipeline,
        }
    }
}

impl Gpu {
    /// Motion graphics rasterization kernels, compiled once on first use.
    pub fn motion_kernels(&self) -> Option<&Kernels> {
        self.motion
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(kernels) => Some(kernels),
                Err(error) => {
                    eprintln!("gauge-gpu: motion kernels stay on the CPU: {error}");
                    None
                }
            })
            .as_ref()
    }
}

fn storage_buf<T: bytemuck::Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    fallback: &T,
) -> wgpu::Buffer {
    let contents = if data.is_empty() {
        bytemuck::bytes_of(fallback)
    } else {
        bytemuck::cast_slice(data)
    };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

impl Frame<'_> {
    /// Rasterize a `gen=shape@1` directly into a GPU [`Picture`].
    pub fn draw_shape(&mut self, data: &GpuShapeData) -> Option<Picture> {
        let (w, h) = (data.width, data.height);
        if w == 0 || h == 0 {
            return None;
        }
        let has_fill = data.has_fill();
        let has_stroke = data.has_stroke();
        if !has_fill && !has_stroke {
            return Some(self.clear(w, h));
        }
        let gpu = self.gpu;
        let kernels = gpu.motion_kernels()?;

        let (paint_kind, paint_pts, cell, line, c0, c1, c2, c3) = match &data.paint {
            GpuPaint::Solid(c) => (0u32, [0.0; 4], 1.0, 0.0, *c, [0.0; 4], [0.0; 4], [0.0; 4]),
            GpuPaint::Linear { from, to, colors } => (
                1u32,
                [from[0], from[1], to[0], to[1]],
                1.0,
                0.0,
                encode_premul_srgb(colors[0]),
                encode_premul_srgb(colors[1]),
                [0.0; 4],
                [0.0; 4],
            ),
            GpuPaint::Radial { from, to, colors } => (
                2u32,
                [from[0], from[1], to[0], to[1]],
                1.0,
                0.0,
                encode_premul_srgb(colors[0]),
                encode_premul_srgb(colors[1]),
                [0.0; 4],
                [0.0; 4],
            ),
            GpuPaint::Corners(colors) => (
                3u32,
                [0.0; 4],
                1.0,
                0.0,
                encode_premul_srgb(colors[0]),
                encode_premul_srgb(colors[1]),
                encode_premul_srgb(colors[2]),
                encode_premul_srgb(colors[3]),
            ),
            GpuPaint::Checker { from, cell, colors } => (
                4u32,
                [from[0], from[1], 0.0, 0.0],
                *cell,
                0.0,
                colors[0],
                colors[1],
                [0.0; 4],
                [0.0; 4],
            ),
            GpuPaint::Grid {
                from,
                cell,
                line,
                colors,
            } => (
                5u32,
                [from[0], from[1], 0.0, 0.0],
                *cell,
                *line,
                colors[0],
                colors[1],
                [0.0; 4],
                [0.0; 4],
            ),
            GpuPaint::Dots {
                from,
                cell,
                radius,
                colors,
            } => (
                6u32,
                [from[0], from[1], 0.0, 0.0],
                *cell,
                *radius,
                colors[0],
                colors[1],
                [0.0; 4],
                [0.0; 4],
            ),
            GpuPaint::Triangles {
                from,
                cell,
                radius,
                colors,
            } => (
                7u32,
                [from[0], from[1], 0.0, 0.0],
                *cell,
                *radius,
                colors[0],
                colors[1],
                colors[2],
                [0.0; 4],
            ),
        };

        let tiles_x = w.div_ceil(TILE_SIZE as u32);
        let flags = u32::from(has_fill) | (u32::from(has_stroke) << 1) | (paint_kind << 8);
        let uniforms = ShapeUniforms {
            dims: [w, h, tiles_x, flags],
            fill_bbox: data.fill_bbox,
            center_pat: [data.center[0], data.center[1], cell, line],
            paint_pts,
            around: data.around,
            c0,
            c1,
            c2,
            c3,
            stroke_color: data.stroke_color,
        };

        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-shape-u"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let fill_edges_buf = storage_buf(
            &gpu.device,
            "gauge-shape-edges",
            &data.fill_edges,
            &[0.0; 4],
        );
        let fill_offs_buf = storage_buf(
            &gpu.device,
            "gauge-shape-boffs",
            &data.fill_band_offsets,
            &0u32,
        );
        let fill_refs_buf = storage_buf(
            &gpu.device,
            "gauge-shape-brefs",
            &data.fill_band_refs,
            &0u32,
        );
        let segs_buf = storage_buf(
            &gpu.device,
            "gauge-shape-segs",
            &data.stroke_segs,
            &GpuStrokeSeg::default(),
        );
        let tile_offs_buf = storage_buf(
            &gpu.device,
            "gauge-shape-toffs",
            &data.stroke_tile_offsets,
            &0u32,
        );
        let tile_refs_buf = storage_buf(
            &gpu.device,
            "gauge-shape-trefs",
            &data.stroke_tile_refs,
            &0u32,
        );

        let out = self.take(w, h);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-motion-shape"),
            layout: &kernels.shape_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: fill_edges_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: fill_offs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: fill_refs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: segs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: tile_offs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: tile_refs_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("shape_draw"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.shape_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                w.div_ceil(TILE_SIZE as u32),
                h.div_ceil(TILE_SIZE as u32),
                1,
            );
        }
        Some(out)
    }

    /// Rasterize tile-binned `gen=particles@1` directly into a GPU [`Picture`].
    pub fn draw_particles(&mut self, data: &GpuParticlesData) -> Option<Picture> {
        let (w, h) = (data.width, data.height);
        if w == 0 || h == 0 {
            return None;
        }
        if data.particles.is_empty() || data.tile_refs.is_empty() {
            return Some(self.clear(w, h));
        }
        let gpu = self.gpu;
        let kernels = gpu.motion_kernels()?;

        let tiles_x = w.div_ceil(TILE_SIZE as u32);
        let tiles_y = h.div_ceil(TILE_SIZE as u32);
        let uniforms = ParticleUniforms {
            width: w,
            height: h,
            tiles_x,
            tiles_y,
        };

        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-particles-u"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let p_buf = storage_buf(
            &gpu.device,
            "gauge-particles-data",
            &data.particles,
            &GpuParticle::default(),
        );
        let offs_buf = storage_buf(
            &gpu.device,
            "gauge-particles-offs",
            &data.tile_offsets,
            &0u32,
        );
        let refs_buf = storage_buf(&gpu.device, "gauge-particles-refs", &data.tile_refs, &0u32);

        let out = self.take(w, h);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-motion-particles"),
            layout: &kernels.particles_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: p_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: offs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: refs_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("particles_draw"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.particles_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }
        Some(out)
    }

    /// Rasterize a `gen=sound` spectrum or waveform directly on the GPU from its KB-scale audio
    /// band/sample buffer (`motion_sound.wgsl`), avoiding full-frame CPU rasterization and upload.
    pub fn draw_sound(&mut self, data: &GpuSoundData) -> Option<Picture> {
        let (w, h) = (data.width, data.height);
        if w == 0 || h == 0 {
            return None;
        }
        if data.values.len() < 2 || data.color[3] <= 0.0 {
            return Some(self.clear(w, h));
        }
        let gpu = self.gpu;
        let kernels = gpu.motion_kernels()?;
        let uniforms = SoundUniforms {
            dims: [w, h, data.values.len() as u32, data.mode],
            origin_box: [data.origin[0], data.origin[1], data.left_x, data.base_y],
            geom: [data.wide, data.high, data.ratio_or_half_stroke, data.step_x],
            color: data.color,
        };
        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-sound-u"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let val_buf = storage_buf(&gpu.device, "gauge-sound-values", &data.values, &0.0f32);
        let out = self.take(w, h);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-motion-sound"),
            layout: &kernels.sound_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&out.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: val_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sound_draw"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.sound_pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        Some(out)
    }
}
