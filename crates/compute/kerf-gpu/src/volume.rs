//! GPU sparse $8^3$-blocked 3D DDA volumetric raymarcher (`volume.wgsl`).
//!
//! Offloads [`kerf_compose`]'s volumetric raymarching directly onto `kerf-gpu`'s shared device,
//! skipping empty $8^3$ blocks in $O(1)$ via Amanatides–Woo DDA and returning both premultiplied
//! linear RGBA and exact camera-forward pixel depth for Z-buffer occlusion with 3D meshes.

use super::*;

pub(crate) const VOLUME_WGSL: &str = include_str!("volume.wgsl");

/// Lazily built compute pipeline for [`Gpu::raymarch_sparse_volume`].
pub struct Kernels {
    layout: wgpu::BindGroupLayout,
    raymarch: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("kerf-volume-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_ro(1),
                storage_ro(2),
                storage_ro(3),
                storage_ro(4),
                storage_rw(5),
                storage_rw(6),
                storage_rw(7),
                storage_ro(8),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kerf-volume"),
            source: wgpu::ShaderSource::Wgsl(VOLUME_WGSL.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("kerf-volume-pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let raymarch = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("raymarch_sparse_volume"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("raymarch_sparse_volume"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { layout, raymarch }
    }
}

/// Read-only view of one Layer-0 sparse $8^3$ volume's flat block table and active blocks.
#[derive(Clone, Copy, Debug)]
pub struct SparseVolumeView<'a> {
    pub dims: [u32; 3],
    pub block_dims: [u32; 3],
    pub origin: [f32; 3],
    pub voxel_size: f32,
    pub background: f32,
    pub block_index: &'a [u32],
    pub blocks_flat: &'a [f32],
}

/// Optional solved 3D multi-scattering RC-DSA fluence field $J(\mathbf{x})$ uploaded to the GPU
/// volume raymarcher to replace flat unshadowed ambient fill.
#[derive(Clone, Copy, Debug)]
pub struct DenseFluenceView<'a> {
    pub dims: [u32; 3],
    pub origin: [f32; 3],
    pub voxel_size: f32,
    /// Per-voxel linear RGB mean intensity `[r, g, b]` in `z * ny * nx + y * nx + x` order.
    pub fluence_rgb: &'a [[f32; 3]],
}

/// Output shading pass mode for [`Gpu::raymarch_sparse_volume`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VolumeShadeMode {
    Picture = 0,
    FlatId = 1,
    Depth = 2,
    /// Linear Academy ACEScg 7-channel EXR AOV mode (`R, G, B, A` + `out_aov = [depth.Z, density, emission, 0]`).
    AcesCgExr = 3,
}

/// Camera, affine transform, lighting, and scattering parameters for [`Gpu::raymarch_sparse_volume`].
#[derive(Clone, Copy, Debug)]
pub struct VolumeRaymarchParams {
    pub width: u32,
    pub height: u32,
    pub cam_right: [f32; 3],
    pub cam_down: [f32; 3],
    pub cam_forward: [f32; 3],
    pub cam_center: [f32; 2],
    pub cam_focal: f32,
    pub cam_height: f32,
    pub near_times_height: f32,
    pub eye_vol: [f32; 3],
    /// 3×3 linear transform mapping world ray directions to volume-space vectors (row-major).
    pub world_to_vol: [[f32; 3]; 3],
    pub light_dir_vol: [f32; 3],
    pub key_color: [f32; 3],
    pub ambient: [f32; 3],
    pub albedo: [f32; 3],
    pub flat_id: [f32; 3],
    pub shade_mode: VolumeShadeMode,
    pub micro_step: f32,
    pub extinction: f32,
    pub phase_g: f32,
    pub shadow_steps: u32,
    pub blackbody_t0: f32,
    pub blackbody_scale: f32,
}

/// GPU uniform layout matching `struct VolumeUniforms` in `volume.wgsl` (21 × 16 = 336 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VolumeUniforms {
    dims_rho: [u32; 4],
    blocks_rho: [u32; 4],
    flags: [u32; 4],
    dims_temp: [u32; 4],
    blocks_temp: [u32; 4],
    rho_origin_vox: [f32; 4],
    temp_origin_vox: [f32; 4],
    cam_right_cx: [f32; 4],
    cam_down_cy: [f32; 4],
    cam_fwd_focal: [f32; 4],
    eye_vol_near: [f32; 4],
    w2v_row0: [f32; 4],
    w2v_row1: [f32; 4],
    w2v_row2: [f32; 4],
    light_dir_h: [f32; 4],
    key_color: [f32; 4],
    ambient_t0: [f32; 4],
    albedo: [f32; 4],
    flat_id: [f32; 4],
    dims_fluence: [u32; 4],
    fluence_origin_vox: [f32; 4],
}

type VolumeRaymarchOutput = (Vec<f32>, Vec<f32>, Option<Vec<f32>>);

impl Gpu {
    fn volume_kernels(&self) -> Option<&Kernels> {
        self.volume
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(k) => Some(k),
                Err(error) => {
                    eprintln!("kerf-gpu: sparse volume raymarcher stays on CPU: {error}");
                    None
                }
            })
            .as_ref()
    }

    /// Raymarch a sparse $8^3$ density (+ optional temperature) volume on the GPU, returning
    /// `(rgba_f32_flat, depth_f32_flat)` matching `kerf-compose`'s premultiplied linear RGBA and
    /// camera-forward pixel depth (`f32::INFINITY` where empty).
    pub fn raymarch_sparse_volume(
        &self,
        params: &VolumeRaymarchParams,
        density: SparseVolumeView<'_>,
        temperature: Option<SparseVolumeView<'_>>,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.raymarch_sparse_volume_with_fluence(params, density, temperature, None)
    }

    /// Raymarch a sparse $8^3$ density (+ optional temperature + optional RC-DSA multi-scattering
    /// fluence grid) on the GPU.
    pub fn raymarch_sparse_volume_with_fluence(
        &self,
        params: &VolumeRaymarchParams,
        density: SparseVolumeView<'_>,
        temperature: Option<SparseVolumeView<'_>>,
        fluence: Option<DenseFluenceView<'_>>,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let (rgba, depth, _) =
            self.raymarch_sparse_volume_inner(params, density, temperature, fluence)?;
        Some((rgba, depth))
    }

    /// Raymarch a sparse $8^3$ density (+ optional temperature) volume on the GPU in Academy
    /// ACEScg 7-channel EXR AOV mode, returning `(rgba_4f32, aov_4f32)` where `aov_4f32` stores
    /// `[depth.Z, integrated_density, integrated_emission, 0.0]` per pixel.
    pub fn raymarch_sparse_volume_acescg_aov(
        &self,
        params: &VolumeRaymarchParams,
        density: SparseVolumeView<'_>,
        temperature: Option<SparseVolumeView<'_>>,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        self.raymarch_sparse_volume_acescg_aov_with_fluence(params, density, temperature, None)
    }

    /// Raymarch a sparse $8^3$ volume on the GPU in Academy ACEScg 7-channel EXR AOV mode with
    /// an optional RC-DSA multi-scattering fluence field $J(\mathbf{x})$.
    pub fn raymarch_sparse_volume_acescg_aov_with_fluence(
        &self,
        params: &VolumeRaymarchParams,
        density: SparseVolumeView<'_>,
        temperature: Option<SparseVolumeView<'_>>,
        fluence: Option<DenseFluenceView<'_>>,
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        let mut p = *params;
        p.shade_mode = VolumeShadeMode::AcesCgExr;
        let (rgba, _, aov) =
            self.raymarch_sparse_volume_inner(&p, density, temperature, fluence)?;
        Some((rgba, aov?))
    }

    fn raymarch_sparse_volume_inner(
        &self,
        params: &VolumeRaymarchParams,
        density: SparseVolumeView<'_>,
        temperature: Option<SparseVolumeView<'_>>,
        fluence: Option<DenseFluenceView<'_>>,
    ) -> Option<VolumeRaymarchOutput> {
        if self.failed.load(Ordering::Relaxed) || params.width == 0 || params.height == 0 {
            return None;
        }
        let kernels = self.volume_kernels()?;
        let pixel_count = (params.width as usize).checked_mul(params.height as usize)?;
        let rgba_bytes = (pixel_count as u64).checked_mul(16)?;
        let depth_bytes = (pixel_count as u64).checked_mul(4)?;
        let want_aov = params.shade_mode == VolumeShadeMode::AcesCgExr;
        let aov_bytes = if want_aov { rgba_bytes } else { 16u64 };

        let dummy_u32 = [u32::MAX];
        let dummy_f32 = [0.0f32];
        let rho_idx = if density.block_index.is_empty() {
            &dummy_u32[..]
        } else {
            density.block_index
        };
        let rho_blk = if density.blocks_flat.is_empty() {
            &dummy_f32[..]
        } else {
            density.blocks_flat
        };
        let (has_temp, temp_dims, temp_bdims, temp_orig, temp_vox, temp_idx, temp_blk) =
            if let Some(t) = temperature {
                (
                    1u32,
                    t.dims,
                    t.block_dims,
                    t.origin,
                    t.voxel_size,
                    if t.block_index.is_empty() {
                        &dummy_u32[..]
                    } else {
                        t.block_index
                    },
                    if t.blocks_flat.is_empty() {
                        &dummy_f32[..]
                    } else {
                        t.blocks_flat
                    },
                )
            } else {
                (
                    0u32,
                    [1, 1, 1],
                    [1, 1, 1],
                    [0.0; 3],
                    1.0,
                    &dummy_u32[..],
                    &dummy_f32[..],
                )
            };

        let (has_fluence, fl_dims, fl_orig, fl_vox, fl_rgba): (
            u32,
            [u32; 3],
            [f32; 3],
            f32,
            Vec<[f32; 4]>,
        ) = if let Some(fl) = fluence
            && !fl.fluence_rgb.is_empty()
            && fl.dims[0] > 0
            && fl.dims[1] > 0
            && fl.dims[2] > 0
            && fl.fluence_rgb.len()
                == (fl.dims[0] as usize)
                    .saturating_mul(fl.dims[1] as usize)
                    .saturating_mul(fl.dims[2] as usize)
        {
            let packed = fl
                .fluence_rgb
                .iter()
                .map(|c| [c[0], c[1], c[2], 0.0])
                .collect();
            (1u32, fl.dims, fl.origin, fl.voxel_size, packed)
        } else {
            (0u32, [1, 1, 1], [0.0; 3], 1.0, vec![[0.0; 4]])
        };

        let limits = self.device.limits();
        let max_buf = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let check_slice_bytes = |len: usize, elem: u64| -> Option<u64> {
            let b = (len as u64).checked_mul(elem)?;
            (b <= max_buf).then_some(b)
        };
        check_slice_bytes(rho_idx.len(), 4)?;
        check_slice_bytes(rho_blk.len(), 4)?;
        check_slice_bytes(temp_idx.len(), 4)?;
        check_slice_bytes(temp_blk.len(), 4)?;
        check_slice_bytes(fl_rgba.len(), 16)?;
        if rgba_bytes > max_buf || depth_bytes > max_buf || aov_bytes > max_buf {
            return None;
        }

        let uniforms = VolumeUniforms {
            dims_rho: [
                density.dims[0],
                density.dims[1],
                density.dims[2],
                density.block_dims[0],
            ],
            blocks_rho: [
                density.block_dims[1],
                density.block_dims[2],
                params.width,
                params.height,
            ],
            flags: [has_temp, params.shade_mode as u32, params.shadow_steps, 0],
            dims_temp: [temp_dims[0], temp_dims[1], temp_dims[2], temp_bdims[0]],
            blocks_temp: [temp_bdims[1], temp_bdims[2], 0, 0],
            rho_origin_vox: [
                density.origin[0],
                density.origin[1],
                density.origin[2],
                density.voxel_size,
            ],
            temp_origin_vox: [temp_orig[0], temp_orig[1], temp_orig[2], temp_vox],
            cam_right_cx: [
                params.cam_right[0],
                params.cam_right[1],
                params.cam_right[2],
                params.cam_center[0],
            ],
            cam_down_cy: [
                params.cam_down[0],
                params.cam_down[1],
                params.cam_down[2],
                params.cam_center[1],
            ],
            cam_fwd_focal: [
                params.cam_forward[0],
                params.cam_forward[1],
                params.cam_forward[2],
                params.cam_focal,
            ],
            eye_vol_near: [
                params.eye_vol[0],
                params.eye_vol[1],
                params.eye_vol[2],
                params.near_times_height,
            ],
            w2v_row0: [
                params.world_to_vol[0][0],
                params.world_to_vol[0][1],
                params.world_to_vol[0][2],
                params.micro_step,
            ],
            w2v_row1: [
                params.world_to_vol[1][0],
                params.world_to_vol[1][1],
                params.world_to_vol[1][2],
                params.extinction,
            ],
            w2v_row2: [
                params.world_to_vol[2][0],
                params.world_to_vol[2][1],
                params.world_to_vol[2][2],
                params.phase_g,
            ],
            light_dir_h: [
                params.light_dir_vol[0],
                params.light_dir_vol[1],
                params.light_dir_vol[2],
                params.cam_height,
            ],
            key_color: [
                params.key_color[0],
                params.key_color[1],
                params.key_color[2],
                params.blackbody_scale,
            ],
            ambient_t0: [
                params.ambient[0],
                params.ambient[1],
                params.ambient[2],
                params.blackbody_t0,
            ],
            albedo: [
                params.albedo[0],
                params.albedo[1],
                params.albedo[2],
                density.background,
            ],
            flat_id: [
                params.flat_id[0],
                params.flat_id[1],
                params.flat_id[2],
                temperature.map_or(0.0, |t| t.background),
            ],
            dims_fluence: [fl_dims[0], fl_dims[1], fl_dims[2], has_fluence],
            fluence_origin_vox: [fl_orig[0], fl_orig[1], fl_orig[2], fl_vox],
        };

        let (staging_rgba, staging_depth, staging_aov, submission) = {
            let _lock = self.building.lock().unwrap_or_else(PoisonError::into_inner);
            let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let val_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);

            let uni_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-volume-u"),
                    contents: bytemuck::bytes_of(&uniforms),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let rho_idx_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-volume-rho-idx"),
                    contents: bytemuck::cast_slice(rho_idx),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let rho_blk_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-volume-rho-blk"),
                    contents: bytemuck::cast_slice(rho_blk),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let temp_idx_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-volume-temp-idx"),
                    contents: bytemuck::cast_slice(temp_idx),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let temp_blk_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-volume-temp-blk"),
                    contents: bytemuck::cast_slice(temp_blk),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let fluence_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("kerf-volume-fluence"),
                    contents: bytemuck::cast_slice(&fl_rgba),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let out_rgba_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-volume-rgba"),
                size: rgba_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let out_depth_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-volume-depth"),
                size: depth_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let out_aov_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-volume-aov"),
                size: aov_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging_rgba = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-volume-rgba-read"),
                size: rgba_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let staging_depth = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kerf-volume-depth-read"),
                size: depth_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let staging_aov = want_aov.then(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("kerf-volume-aov-read"),
                    size: aov_bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            });

            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("kerf-volume-bg"),
                layout: &kernels.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uni_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: rho_idx_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: rho_blk_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: temp_idx_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: temp_blk_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out_rgba_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out_depth_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: out_aov_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: fluence_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("kerf-volume-enc"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("kerf-volume-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&kernels.raymarch);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(params.width.div_ceil(8), params.height.div_ceil(8), 1);
            }
            encoder.copy_buffer_to_buffer(&out_rgba_buf, 0, &staging_rgba, 0, Some(rgba_bytes));
            encoder.copy_buffer_to_buffer(&out_depth_buf, 0, &staging_depth, 0, Some(depth_bytes));
            if let Some(ref st_aov) = staging_aov {
                encoder.copy_buffer_to_buffer(&out_aov_buf, 0, st_aov, 0, Some(aov_bytes));
            }
            let submission = self.queue.submit([encoder.finish()]);
            let val_err = now(val_scope.pop());
            let oom_err = now(oom_scope.pop());
            if val_err.is_some() || oom_err.is_some() || self.failed.load(Ordering::Relaxed) {
                return None;
            }
            (staging_rgba, staging_depth, staging_aov, submission)
        };

        let rgba = self.map_f32_buffer(&staging_rgba, submission.clone(), pixel_count * 4)?;
        let mut depth = self.map_f32_buffer(&staging_depth, submission.clone(), pixel_count)?;
        for d in &mut depth {
            if !d.is_finite() || *d >= 1e29 {
                *d = f32::INFINITY;
            }
        }
        let aov = if let Some(st_aov) = staging_aov {
            Some(self.map_f32_buffer(&st_aov, submission, pixel_count * 4)?)
        } else {
            None
        };
        Some((rgba, depth, aov))
    }

    pub(crate) fn map_f32_buffer(
        &self,
        staging: &wgpu::Buffer,
        submission: Option<wgpu::SubmissionIndex>,
        expected_floats: usize,
    ) -> Option<Vec<f32>> {
        if expected_floats == 0 {
            return Some(Vec::new());
        }
        let expected_bytes = expected_floats.checked_mul(4)?;
        let expected_u64 = u64::try_from(expected_bytes).ok()?;
        if expected_u64 > staging.size() {
            return None;
        }
        let slice = staging.slice(..expected_u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let waited = self.device.poll(wgpu::PollType::Wait {
            submission_index: submission,
            timeout: Some(FRAME_TIMEOUT),
        });
        if waited.is_err() || !matches!(rx.recv_timeout(FRAME_TIMEOUT), Ok(Ok(()))) {
            staging.unmap();
            return None;
        }
        struct UnmapGuard<'a>(&'a wgpu::Buffer);
        impl Drop for UnmapGuard<'_> {
            fn drop(&mut self) {
                self.0.unmap();
            }
        }
        let _unmap = UnmapGuard(staging);
        let mapped = slice.get_mapped_range().ok()?;
        let out = if mapped.len() == expected_bytes {
            let mut buf = vec![0.0f32; expected_floats];
            bytemuck::cast_slice_mut::<f32, u8>(&mut buf).copy_from_slice(&mapped);
            Some(buf)
        } else {
            None
        };
        drop(mapped);
        if self.failed.load(Ordering::Relaxed) {
            return None;
        }
        out
    }
}
