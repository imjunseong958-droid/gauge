//! GPU coarse-to-fine pyramidal Lucas-Kanade optical flow + Baker et al. deterministic forward
//! splatting + hole filling + motion-compensated warp/blend (`flow.wgsl` + `flow_splat.wgsl`).
//! Mirrors `gauge_raster::flow::interpolate` on the GPU with zero CPU readback.
//! Packs both directions (`luma_a/b` in `.rg`, `f01/f10` in `.xyzw`), fuses horizontal/vertical
//! box sums with gradient and solver passes, and reuses uniform buffers and ping-pong bind groups.

use super::*;

/// Maximum working width for optical flow estimation (matching `gauge_raster::flow::WORK_W`).
const WORK_W: u32 = 640;
/// Pyramid stops once either dimension drops below `2 * MIN_LEVEL`.
const MIN_LEVEL: u32 = 12;
const MAX_LEVELS: usize = 7;
/// Gauss-Newton refinement iterations per pyramid level.
const ITERS: usize = 6;
/// Exact 8-neighbor hole-filling passes before jump-flood tail closes any remaining wide holes.
const EXACT_FILL_PASSES: usize = 16;
const JFA_STEPS: [u32; 4] = [16, 8, 4, 2];

pub struct Kernels {
    main_layout: wgpu::BindGroupLayout,
    work_luma: wgpu::ComputePipeline,
    pyr_down_h: wgpu::ComputePipeline,
    pyr_down_v: wgpu::ComputePipeline,
    flow_upsample: wgpu::ComputePipeline,
    grad_h: wgpu::ComputePipeline,
    box_sum_h: wgpu::ComputePipeline,
    box_sum_v: wgpu::ComputePipeline,
    lk_mismatch: wgpu::ComputePipeline,
    lk_step_v: wgpu::ComputePipeline,
    still_err: wgpu::ComputePipeline,
    still_apply_v: wgpu::ComputePipeline,
    median3: wgpu::ComputePipeline,
    fill_step: wgpu::ComputePipeline,
    warp_blend: wgpu::ComputePipeline,
    splat_g0: wgpu::BindGroupLayout,
    splat_g1: wgpu::BindGroupLayout,
    splat_g2: wgpu::BindGroupLayout,
    splat_clear: wgpu::ComputePipeline,
    splat_min_score: wgpu::ComputePipeline,
    splat_min_id: wgpu::ComputePipeline,
    splat_gather: wgpu::ComputePipeline,
    metrics_layout: wgpu::BindGroupLayout,
    flicker_map: wgpu::ComputePipeline,
    sobel_edges: wgpu::ComputePipeline,
    jfa_edge_step: wgpu::ComputePipeline,
    chamfer_map: wgpu::ComputePipeline,
    no_picture: wgpu::TextureView,
    dummy_rw0: wgpu::Buffer,
    dummy_rw1: wgpu::Buffer,
    dummy_ro: wgpu::Buffer,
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

fn storage_buf_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Kernels {
    fn new(device: &wgpu::Device) -> Self {
        let main_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-flow-main"),
            entries: &[
                uniform_entry(0),
                texture_entry(1),
                texture_entry(2),
                texture_entry(3),
                texture_entry(4),
                storage_entry(5, WORKING_FORMAT),
            ],
        });
        let main_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-flow"),
            source: wgpu::ShaderSource::Wgsl(include_str!("flow.wgsl").into()),
        });
        let main_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-flow"),
            bind_group_layouts: &[Some(&main_layout)],
            immediate_size: 0,
        });
        let pipe = |pl: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(pl),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let splat_g0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-flow-splat-g0"),
            entries: &[uniform_entry(0), texture_entry(1), texture_entry(2)],
        });
        let splat_g1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-flow-splat-g1"),
            entries: &[storage_buf_entry(0, false), storage_buf_entry(1, false)],
        });
        let splat_g2 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-flow-splat-g2"),
            entries: &[
                storage_buf_entry(0, true),
                storage_buf_entry(1, true),
                storage_entry(2, WORKING_FORMAT),
            ],
        });
        let splat_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-flow-splat"),
            source: wgpu::ShaderSource::Wgsl(include_str!("flow_splat.wgsl").into()),
        });
        let splat_clear_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-flow-splat-clear"),
            bind_group_layouts: &[Some(&splat_g0), Some(&splat_g1)],
            immediate_size: 0,
        });
        let splat_full_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-flow-splat-full"),
            bind_group_layouts: &[Some(&splat_g0), Some(&splat_g1), Some(&splat_g2)],
            immediate_size: 0,
        });

        let metrics_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gauge-flow-metrics"),
            entries: &[
                uniform_entry(0),
                texture_entry(1),
                texture_entry(2),
                texture_entry(3),
                storage_entry(4, WORKING_FORMAT),
            ],
        });
        let metrics_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gauge-flow-metrics"),
            source: wgpu::ShaderSource::Wgsl(include_str!("flow_metrics.wgsl").into()),
        });
        let metrics_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gauge-flow-metrics"),
            bind_group_layouts: &[Some(&metrics_layout)],
            immediate_size: 0,
        });

        let no_picture = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("gauge-flow-tiny"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: WORKING_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default());
        let dummy_buf = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let dummy_rw0 = dummy_buf("gauge-flow-dummy-rw0");
        let dummy_rw1 = dummy_buf("gauge-flow-dummy-rw1");
        let dummy_ro = dummy_buf("gauge-flow-dummy-ro");

        Self {
            work_luma: pipe(&main_pl, &main_module, "work_luma"),
            pyr_down_h: pipe(&main_pl, &main_module, "pyr_down_h"),
            pyr_down_v: pipe(&main_pl, &main_module, "pyr_down_v"),
            flow_upsample: pipe(&main_pl, &main_module, "flow_upsample"),
            grad_h: pipe(&main_pl, &main_module, "grad_h"),
            box_sum_h: pipe(&main_pl, &main_module, "box_sum_h"),
            box_sum_v: pipe(&main_pl, &main_module, "box_sum_v"),
            lk_mismatch: pipe(&main_pl, &main_module, "lk_mismatch"),
            lk_step_v: pipe(&main_pl, &main_module, "lk_step_v"),
            still_err: pipe(&main_pl, &main_module, "still_err"),
            still_apply_v: pipe(&main_pl, &main_module, "still_apply_v"),
            median3: pipe(&main_pl, &main_module, "median3"),
            fill_step: pipe(&main_pl, &main_module, "fill_step"),
            warp_blend: pipe(&main_pl, &main_module, "warp_blend"),
            splat_clear: pipe(&splat_clear_pl, &splat_module, "splat_clear"),
            splat_min_score: pipe(&splat_clear_pl, &splat_module, "splat_min_score"),
            splat_min_id: pipe(&splat_full_pl, &splat_module, "splat_min_id"),
            splat_gather: pipe(&splat_full_pl, &splat_module, "splat_gather"),
            flicker_map: pipe(&metrics_pl, &metrics_module, "flicker_map"),
            sobel_edges: pipe(&metrics_pl, &metrics_module, "sobel_edges"),
            jfa_edge_step: pipe(&metrics_pl, &metrics_module, "jfa_edge_step"),
            chamfer_map: pipe(&metrics_pl, &metrics_module, "chamfer_map"),
            main_layout,
            splat_g0,
            splat_g1,
            splat_g2,
            metrics_layout,
            no_picture,
            dummy_rw0,
            dummy_rw1,
            dummy_ro,
        }
    }
}

impl Gpu {
    pub(super) fn flow_kernels(&self) -> Option<&Kernels> {
        self.flow
            .get_or_init(|| match self.build(Kernels::new) {
                Ok(kernels) => Some(kernels),
                Err(error) => {
                    eprintln!("gauge-gpu: optical flow kernels did not build: {error}");
                    None
                }
            })
            .as_ref()
    }
}

fn flow_u_bytes(a: [u32; 4], p: [f32; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, v) in a.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in p.iter().enumerate() {
        out[16 + i * 4..20 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

impl Frame<'_> {
    fn flow_uniform(&self, a: [u32; 4], p: [f32; 4]) -> wgpu::Buffer {
        let bytes = flow_u_bytes(a, p);
        self.gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gauge-flow-u"),
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    fn flow_bind_group(
        &self,
        kernels: &Kernels,
        u_buf: &wgpu::Buffer,
        inputs: [&wgpu::TextureView; 4],
        dst: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        self.gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-flow"),
                layout: &kernels.main_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(inputs[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(inputs[1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(inputs[2]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(inputs[3]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(dst),
                    },
                ],
            })
    }

    fn flow_dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        group: &wgpu::BindGroup,
        size: (u32, u32),
    ) {
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gauge-flow"),
                timestamp_writes: None,
            });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(size.0.div_ceil(16), size.1.div_ceil(16), 1);
    }

    fn flow_pass(
        &mut self,
        kernels: &Kernels,
        pipeline: &wgpu::ComputePipeline,
        u_buf: &wgpu::Buffer,
        inputs: [&wgpu::TextureView; 4],
        dst: &wgpu::TextureView,
        size: (u32, u32),
    ) {
        let group = self.flow_bind_group(kernels, u_buf, inputs, dst);
        self.flow_dispatch(pipeline, &group, size);
    }

    fn dual_pyramid(
        &mut self,
        kernels: &Kernels,
        a: &Picture,
        b: &Picture,
        s: u32,
    ) -> Vec<Picture> {
        let w0 = a.w.div_ceil(s).max(1);
        let h0 = a.h.div_ceil(s).max(1);
        let base = self.take(w0, h0);
        let u0 = self.flow_uniform([w0, h0, s, 0], [0.0; 4]);
        let np = &kernels.no_picture;
        self.flow_pass(
            kernels,
            &kernels.work_luma,
            &u0,
            [&a.view, &b.view, np, np],
            &base.view,
            (w0, h0),
        );
        let mut levels = vec![base];
        while levels.len() < MAX_LEVELS {
            let (cw, ch) = {
                let last = levels.last().expect("non-empty");
                (last.w, last.h)
            };
            if cw < 2 * MIN_LEVEL || ch < 2 * MIN_LEVEL {
                break;
            }
            let tmp = self.take(cw, ch);
            let uh = self.flow_uniform([cw, ch, 0, 0], [0.0; 4]);
            {
                let last = levels.last().expect("non-empty");
                self.flow_pass(
                    kernels,
                    &kernels.pyr_down_h,
                    &uh,
                    [&last.view, np, np, np],
                    &tmp.view,
                    (cw, ch),
                );
            }
            let (nw, nh) = (cw.div_ceil(2).max(1), ch.div_ceil(2).max(1));
            let next = self.take(nw, nh);
            let uv = self.flow_uniform([nw, nh, cw, ch], [0.0; 4]);
            self.flow_pass(
                kernels,
                &kernels.pyr_down_v,
                &uv,
                [&tmp.view, np, np, np],
                &next.view,
                (nw, nh),
            );
            self.release(tmp);
            levels.push(next);
        }
        levels
    }

    fn dense_dual_flow(&mut self, kernels: &Kernels, pyr: &[Picture]) -> Option<Picture> {
        let np = &kernels.no_picture;
        let mut flow: Option<Picture> = None;
        for ab in pyr.iter().rev() {
            let (w, h) = (ab.w, ab.h);
            let u_ch0 = self.flow_uniform([w, h, 0, 0], [0.0; 4]);
            let u_ch1 = self.flow_uniform([w, h, 1, 0], [0.0; 4]);

            let mut cur = match flow.take() {
                Some(coarse) => {
                    let up = self.take(w, h);
                    let u_up = self.flow_uniform([w, h, coarse.w, coarse.h], [0.0; 4]);
                    self.flow_pass(
                        kernels,
                        &kernels.flow_upsample,
                        &u_up,
                        [&coarse.view, np, np, np],
                        &up.view,
                        (w, h),
                    );
                    self.release(coarse);
                    up
                }
                None => self.clear(w, h),
            };

            // Structure tensors for frame A (channel 0) and frame B (channel 1).
            let gh = self.take(w, h);
            self.flow_pass(
                kernels,
                &kernels.grad_h,
                &u_ch0,
                [&ab.view, np, np, np],
                &gh.view,
                (w, h),
            );
            let tensor_a = self.take(w, h);
            self.flow_pass(
                kernels,
                &kernels.box_sum_v,
                &u_ch0,
                [&gh.view, np, np, np],
                &tensor_a.view,
                (w, h),
            );
            self.flow_pass(
                kernels,
                &kernels.grad_h,
                &u_ch1,
                [&ab.view, np, np, np],
                &gh.view,
                (w, h),
            );
            let tensor_b = self.take(w, h);
            self.flow_pass(
                kernels,
                &kernels.box_sum_v,
                &u_ch0,
                [&gh.view, np, np, np],
                &tensor_b.view,
                (w, h),
            );
            self.release(gh);

            // Ping-pong dual flow through ITERS Gauss-Newton iterations reusing textures & bind groups.
            let mut alt = self.take(w, h);
            let mm = self.take(w, h);
            let mm_h = self.take(w, h);
            let g_box_h = self.flow_bind_group(kernels, &u_ch0, [&mm.view, np, np, np], &mm_h.view);
            let g_mm_0 =
                self.flow_bind_group(kernels, &u_ch0, [&ab.view, &cur.view, np, np], &mm.view);
            let g_step_0 = self.flow_bind_group(
                kernels,
                &u_ch0,
                [&cur.view, &tensor_a.view, &tensor_b.view, &mm_h.view],
                &alt.view,
            );
            let g_mm_1 =
                self.flow_bind_group(kernels, &u_ch0, [&ab.view, &alt.view, np, np], &mm.view);
            let g_step_1 = self.flow_bind_group(
                kernels,
                &u_ch0,
                [&alt.view, &tensor_a.view, &tensor_b.view, &mm_h.view],
                &cur.view,
            );
            for iter in 0..ITERS {
                if iter % 2 == 0 {
                    self.flow_dispatch(&kernels.lk_mismatch, &g_mm_0, (w, h));
                    self.flow_dispatch(&kernels.box_sum_h, &g_box_h, (w, h));
                    self.flow_dispatch(&kernels.lk_step_v, &g_step_0, (w, h));
                } else {
                    self.flow_dispatch(&kernels.lk_mismatch, &g_mm_1, (w, h));
                    self.flow_dispatch(&kernels.box_sum_h, &g_box_h, (w, h));
                    self.flow_dispatch(&kernels.lk_step_v, &g_step_1, (w, h));
                }
            }
            if ITERS % 2 == 1 {
                std::mem::swap(&mut cur, &mut alt);
            }
            self.release(tensor_a);
            self.release(tensor_b);

            // `prefer_still` for both directions reusing `mm` / `mm_h` / `alt`.
            self.flow_pass(
                kernels,
                &kernels.still_err,
                &u_ch0,
                [&ab.view, &cur.view, np, np],
                &mm.view,
                (w, h),
            );
            self.flow_dispatch(&kernels.box_sum_h, &g_box_h, (w, h));
            self.flow_pass(
                kernels,
                &kernels.still_apply_v,
                &u_ch0,
                [&cur.view, &mm_h.view, np, np],
                &alt.view,
                (w, h),
            );
            self.release(mm);
            self.release(mm_h);

            // `median3` for both directions into `cur`.
            self.flow_pass(
                kernels,
                &kernels.median3,
                &u_ch0,
                [&alt.view, np, np, np],
                &cur.view,
                (w, h),
            );
            self.release(alt);
            flow = Some(cur);
        }
        flow
    }

    fn splat_and_fill(
        &mut self,
        kernels: &Kernels,
        ab: &Picture,
        dual_flow: &Picture,
        t: f32,
    ) -> Picture {
        let (w, h) = (ab.w, ab.h);
        let n = u64::from(w) * u64::from(h);
        let buf_bytes = (n * 4).max(16);
        let best_score = self.working_buffer(buf_bytes);
        let best_id = self.working_buffer(buf_bytes);
        let device = &self.gpu.device;

        let splat_u = self.flow_uniform([w, h, 0, 0], [t, 0.0, 0.0, 0.0]);
        let g0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gauge-flow-splat-g0"),
            layout: &kernels.splat_g0,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: splat_u.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ab.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&dual_flow.view),
                },
            ],
        });
        let make_g1 = |b0: &wgpu::Buffer, b1: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-flow-splat-g1"),
                layout: &kernels.splat_g1,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: b0.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: b1.as_entire_binding(),
                    },
                ],
            })
        };
        let make_g2 = |r0: &wgpu::Buffer, r1: &wgpu::Buffer, dst: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-flow-splat-g2"),
                layout: &kernels.splat_g2,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: r0.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: r1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(dst),
                    },
                ],
            })
        };

        let g1_both = make_g1(&best_score, &best_id);
        let g1_score = make_g1(&best_score, &kernels.dummy_rw1);
        let g1_id = make_g1(&kernels.dummy_rw0, &best_id);
        let g1_dummy = make_g1(&kernels.dummy_rw0, &kernels.dummy_rw1);
        let g2_score_ro = make_g2(&best_score, &kernels.dummy_ro, &kernels.no_picture);
        let mut ping = self.take(w, h);
        let g2_gather = make_g2(&kernels.dummy_ro, &best_id, &ping.view);

        // Pass 1: clear best_score and best_id.
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-flow-splat-clear"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.splat_clear);
            pass.set_bind_group(0, &g0, &[]);
            pass.set_bind_group(1, &g1_both, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
        }
        // Pass 2: atomicMin best_score for both directions in one dispatch.
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-flow-splat-score"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.splat_min_score);
            pass.set_bind_group(0, &g0, &[]);
            pass.set_bind_group(1, &g1_score, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        // Pass 3: atomicMin deterministic winner key for both directions in one dispatch.
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-flow-splat-id"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.splat_min_id);
            pass.set_bind_group(0, &g0, &[]);
            pass.set_bind_group(1, &g1_id, &[]);
            pass.set_bind_group(2, &g2_score_ro, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        // Pass 4: coalesced gather of winning splat flow into `ping`.
        {
            let mut pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("gauge-flow-splat-gather"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(&kernels.splat_gather);
            pass.set_bind_group(0, &g0, &[]);
            pass.set_bind_group(1, &g1_dummy, &[]);
            pass.set_bind_group(2, &g2_gather, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }

        // Pass 5: ping-pong exact 8-neighbor fill reusing 1 uniform buffer + 2 bind groups,
        // followed by jump-flood tail steps for any rare wide disocclusion holes.
        let mut pong = self.take(w, h);
        let np = &kernels.no_picture;
        let fill_u1 = self.flow_uniform([w, h, 1, 0], [0.0; 4]);
        let g_p2q = self.flow_bind_group(kernels, &fill_u1, [&ping.view, np, np, np], &pong.view);
        let g_q2p = self.flow_bind_group(kernels, &fill_u1, [&pong.view, np, np, np], &ping.view);
        for i in 0..EXACT_FILL_PASSES {
            if i % 2 == 0 {
                self.flow_dispatch(&kernels.fill_step, &g_p2q, (w, h));
            } else {
                self.flow_dispatch(&kernels.fill_step, &g_q2p, (w, h));
            }
        }
        if EXACT_FILL_PASSES % 2 == 1 {
            std::mem::swap(&mut ping, &mut pong);
        }
        for step in JFA_STEPS {
            let u_jfa = self.flow_uniform([w, h, step, 0], [0.0; 4]);
            self.flow_pass(
                kernels,
                &kernels.fill_step,
                &u_jfa,
                [&ping.view, np, np, np],
                &pong.view,
                (w, h),
            );
            std::mem::swap(&mut ping, &mut pong);
        }
        self.release(pong);
        ping
    }

    /// Synthesize the motion-compensated in-between frame at `t` in `[0, 1]` between `a` and `b`
    /// directly on the GPU (`gauge_raster::flow::interpolate`), returning `None` only if
    /// the flow kernels fail to build.
    pub fn optical_flow(&mut self, a: &Picture, b: &Picture, t: f32) -> Option<Picture> {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if (a.w, a.h) != (b.w, b.h) || a.w == 0 || a.h == 0 {
            let copy = self.copy(a);
            return Some(self.between(copy, b, t));
        }
        if t <= 0.0 {
            return Some(self.copy(a));
        }
        if t >= 1.0 {
            return Some(self.copy(b));
        }
        let kernels = self.gpu.flow_kernels()?;
        let s = a.w.div_ceil(WORK_W).max(1);
        let pyr = self.dual_pyramid(kernels, a, b, s);
        let Some(dual_flow) = self.dense_dual_flow(kernels, &pyr) else {
            for p in pyr {
                self.release(p);
            }
            let copy = self.copy(a);
            return Some(self.between(copy, b, t));
        };
        let ft = self.splat_and_fill(kernels, &pyr[0], &dual_flow, t);
        let (ww, wh) = (ft.w, ft.h);
        for p in pyr {
            self.release(p);
        }

        // Full-resolution motion-compensated warp and blend.
        let out = self.take(a.w, a.h);
        let warp_u = self.flow_uniform([a.w, a.h, ww, wh], [t, s as f32, 0.0, 0.0]);
        self.flow_pass(
            kernels,
            &kernels.warp_blend,
            &warp_u,
            [&a.view, &b.view, &ft.view, &dual_flow.view],
            &out.view,
            (a.w, a.h),
        );
        self.release(ft);
        self.release(dual_flow);
        Some(out)
    }

    fn metrics_pass(
        &mut self,
        kernels: &Kernels,
        pipeline: &wgpu::ComputePipeline,
        a: [u32; 4],
        p: [f32; 4],
        views: [&wgpu::TextureView; 3],
        dst: &Picture,
    ) {
        let u_buf = self.flow_uniform(a, p);
        let group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gauge-flow-metrics"),
                layout: &kernels.metrics_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(views[0]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(views[1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(views[2]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&dst.view),
                    },
                ],
            });
        let mut pass = self
            .encoder
            .begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(dst.w.div_ceil(16), dst.h.div_ceil(16), 1);
    }

    /// Compute per-pixel occlusion-masked optical-flow photometric flicker error map between
    /// `prev` and `next` (`r = |I_t - I_{t+1}(x + u)|`, `g = valid`, `b = fb_err`).
    pub fn flow_flicker_map(&mut self, prev: &Picture, next: &Picture) -> Option<Picture> {
        if (prev.w, prev.h) != (next.w, next.h) || prev.w == 0 || prev.h == 0 {
            return None;
        }
        let kernels = self.gpu.flow_kernels()?;
        let s = prev.w.div_ceil(WORK_W).max(1);
        let pyr = self.dual_pyramid(kernels, prev, next, s);
        let Some(dual_flow) = self.dense_dual_flow(kernels, &pyr) else {
            for p in pyr {
                self.release(p);
            }
            return None;
        };
        let (ww, wh) = (pyr[0].w, pyr[0].h);
        let out = self.take(ww, wh);
        let np = &kernels.no_picture;
        self.metrics_pass(
            kernels,
            &kernels.flicker_map,
            [0; 4],
            [2.0, 0.0, 0.0, 0.0],
            [&pyr[0].view, np, &dual_flow.view],
            &out,
        );
        self.release(dual_flow);
        for p in pyr {
            self.release(p);
        }
        Some(out)
    }

    fn sobel_and_jfa(
        &mut self,
        kernels: &Kernels,
        pic: &Picture,
        threshold: f32,
    ) -> (Picture, Picture) {
        let (w, h) = (pic.w, pic.h);
        let np = &kernels.no_picture;
        let seeds = self.take(w, h);
        self.metrics_pass(
            kernels,
            &kernels.sobel_edges,
            [0; 4],
            [threshold, 0.0, 0.0, 0.0],
            [&pic.view, np, np],
            &seeds,
        );
        let mut ping = self.copy(&seeds);
        let mut pong = self.take(w, h);
        let max_dim = w.max(h).max(2);
        let mut step = (max_dim.next_power_of_two() / 2).max(1);
        while step >= 1 {
            self.metrics_pass(
                kernels,
                &kernels.jfa_edge_step,
                [step, 0, 0, 0],
                [0.0; 4],
                [&ping.view, np, np],
                &pong,
            );
            std::mem::swap(&mut ping, &mut pong);
            if step == 1 {
                break;
            }
            step /= 2;
        }
        self.release(pong);
        (seeds, ping)
    }

    /// Compute bidirectional Chamfer distance maps `(take->guide, guide->take)` using Sobel edges
    /// and GPU Jump-Flood Euclidean Distance Transform (`flow_metrics.wgsl`).
    pub fn chamfer_maps(
        &mut self,
        take: &Picture,
        guide: &Picture,
        edge_threshold: f32,
    ) -> Option<(Picture, Picture)> {
        if (take.w, take.h) != (guide.w, guide.h) || take.w == 0 || take.h == 0 {
            return None;
        }
        let kernels = self.gpu.flow_kernels()?;
        let np = &kernels.no_picture;
        let (edges_t, jfa_t) = self.sobel_and_jfa(kernels, take, edge_threshold);
        let (edges_g, jfa_g) = self.sobel_and_jfa(kernels, guide, edge_threshold);
        let map_tg = self.take(take.w, take.h);
        self.metrics_pass(
            kernels,
            &kernels.chamfer_map,
            [0; 4],
            [0.0; 4],
            [&edges_t.view, &jfa_g.view, np],
            &map_tg,
        );
        let map_gt = self.take(take.w, take.h);
        self.metrics_pass(
            kernels,
            &kernels.chamfer_map,
            [0; 4],
            [0.0; 4],
            [&edges_g.view, &jfa_t.view, np],
            &map_gt,
        );
        self.release(edges_t);
        self.release(jfa_t);
        self.release(edges_g);
        self.release(jfa_g);
        Some((map_tg, map_gt))
    }
}

impl Gpu {
    /// Mean occlusion-masked optical-flow photometric flicker energy `E_flicker ∈ [0, 1]` between
    /// two consecutive frames `prev` and `next` evaluated on GPU.
    pub fn score_flow_flicker(&self, prev: &Image, next: &Image) -> Option<f64> {
        let mut frame = self.frame();
        let p0 = frame.image(prev);
        let p1 = frame.image(next);
        let map = frame.flow_flicker_map(&p0, &p1)?;
        let vals = frame.read_floats(&map)?;
        let (mut sum, mut valid) = (0.0f64, 0.0f64);
        for px in vals.as_chunks::<4>().0 {
            if px[1] > 0.5 {
                sum += f64::from(px[0]);
                valid += 1.0;
            }
        }
        Some(if valid > 0.0 { sum / valid } else { 0.0 })
    }

    /// Symmetric Chamfer Distance-Transform edge alignment error `E_chamfer ∈ [0, 1]` (normalized
    /// by frame diagonal) between `take` and `guide` evaluated on GPU via Sobel + Jump-Flood EDT.
    pub fn score_chamfer_edges(
        &self,
        take: &Image,
        guide: &Image,
        edge_threshold: f32,
    ) -> Option<f64> {
        let diag = (take.w as f64).hypot(take.h as f64).max(1.0);
        let dir_mean = |swap: bool| -> Option<f64> {
            let mut frame = self.frame();
            let pt = frame.image(if swap { guide } else { take });
            let pg = frame.image(if swap { take } else { guide });
            let (m_ab, m_ba) = frame.chamfer_maps(&pt, &pg, edge_threshold)?;
            frame.release(m_ba);
            let vals = frame.read_floats(&m_ab)?;
            let (mut sum, mut cnt) = (0.0f64, 0.0f64);
            for px in vals.as_chunks::<4>().0 {
                if px[1] > 0.5 {
                    sum += f64::from(px[0]);
                    cnt += 1.0;
                }
            }
            Some(if cnt > 0.0 { sum / (cnt * diag) } else { 0.0 })
        };
        let a = dir_mean(false)?;
        let b = dir_mean(true)?;
        Some(0.5 * (a + b))
    }
}
