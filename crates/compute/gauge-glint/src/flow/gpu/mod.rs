//! Zero-Copy WGPU compute pipeline for `gauge-glint` (`GlintGpuPipelines` + `refine_gpu`).

mod cond;
mod nyquist;
mod refs;

pub(crate) use refs::CachedGpuPairedRefs;

use crate::weights::{group_count, AdaResBlockWeights, GlintGpuWeights, GlintWeights};
use gauge_gpu::optical::{
    OpticalError, OpticalFrameGpuInputs, OpticalFrameStats, OpticalResult, OpticalSessionSpec,
};
use wgpu::util::DeviceExt;

const WGSL_CODEC_COND: &str = include_str!("../../wgsl/codec_cond.wgsl");
const WGSL_CONV_GN_ADA: &str = include_str!("../../wgsl/conv_gn_ada.wgsl");
const WGSL_SPECTRAL_DCT: &str = include_str!("../../wgsl/spectral_dct.wgsl");
const WGSL_CANONICAL_REF: &str = include_str!("../../wgsl/canonical_ref.wgsl");
const WGSL_WARP_MEM: &str = include_str!("../../wgsl/warp_mem.wgsl");
const WGSL_EWA_WOODBURY: &str = include_str!("../../wgsl/ewa_woodbury.wgsl");

/// Shared WGPU dispatch context threaded through all GPU compute helpers.
pub(crate) struct GpuCtx<'a> {
    pub gpu: &'a gauge_gpu::Gpu,
    pub enc: &'a mut wgpu::CommandEncoder,
    pub pipes: &'a GlintGpuPipelines,
    pub dummy: &'a wgpu::Buffer,
}

/// Persistent session GPU buffers mutated across frames.
pub(crate) struct GpuSessionState<'a> {
    pub weights: &'a GlintWeights,
    pub spec: &'a OpticalSessionSpec,
    pub prev_mem_gpu: &'a mut Option<(u32, u32, wgpu::Buffer)>,
    pub prev_noise_gpu: &'a mut Option<(u32, u32, wgpu::Buffer)>,
    pub prev_guard_gpu: &'a mut Option<wgpu::Buffer>,
    pub cached_refs: Option<&'a CachedGpuPairedRefs>,
}

/// Compiled WGPU compute pipelines + single GPU weight slab shared across sessions of one runtime.
pub struct GlintGpuPipelines {
    pub weights: GlintGpuWeights,
    pub dummy_tex_view: wgpu::TextureView,
    pub pack_radiance: wgpu::ComputePipeline,
    pub light_came: wgpu::ComputePipeline,
    pub unpack_surface_band: wgpu::ComputePipeline,
    pub pack_geom_obs: wgpu::ComputePipeline,
    pub combine_ode: wgpu::ComputePipeline,
    pub mask_trust_guard: wgpu::ComputePipeline,
    pub adelic_guard_reduce: wgpu::ComputePipeline,
    pub adelic_guard_finalize: wgpu::ComputePipeline,
    pub decode_hdr: wgpu::ComputePipeline,
    pub conv2d: wgpu::ComputePipeline,
    pub group_norm_ada: wgpu::ComputePipeline,
    pub upsample_concat: wgpu::ComputePipeline,
    pub spectral_dct: wgpu::ComputePipeline,
    pub downsample_canon_query: wgpu::ComputePipeline,
    pub canonical_ref: wgpu::ComputePipeline,
    pub warp_mem: wgpu::ComputePipeline,
    pub build_gates: wgpu::ComputePipeline,
    pub compute_ewa_weights: wgpu::ComputePipeline,
    pub fuse_base: wgpu::ComputePipeline,
    pub finalize_base: wgpu::ComputePipeline,
    pub ewa_woodbury: wgpu::ComputePipeline,
    pub compute_obs_weights: wgpu::ComputePipeline,
    pub pcg_dot_partial: wgpu::ComputePipeline,
    pub pcg_dot_finalize: wgpu::ComputePipeline,
    pub pcg_vec_update: wgpu::ComputePipeline,
}

impl GlintGpuPipelines {
    pub fn build(gpu: &gauge_gpu::Gpu, weights: &GlintWeights) -> Result<Self, String> {
        let dev = gpu.device();
        let mk_mod = |label: &str, src: &str| {
            dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let mk_pipe = |label: &str, module: &wgpu::ShaderModule, entry: &str| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let m_codec = mk_mod("glint-codec-cond", WGSL_CODEC_COND);
        let m_conv = mk_mod("glint-conv-gn-ada", WGSL_CONV_GN_ADA);
        let m_dct = mk_mod("glint-spectral-dct", WGSL_SPECTRAL_DCT);
        let m_ref = mk_mod("glint-canonical-ref", WGSL_CANONICAL_REF);
        let m_warp = mk_mod("glint-warp-mem", WGSL_WARP_MEM);
        let m_ewa = mk_mod("glint-ewa-woodbury", WGSL_EWA_WOODBURY);

        let dummy_tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("glint-dummy-tex"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let dummy_tex_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let gpu_weights = GlintGpuWeights::upload(gpu, weights);

        Ok(Self {
            weights: gpu_weights,
            dummy_tex_view,
            pack_radiance: mk_pipe("glint-pack-rad", &m_codec, "pack_radiance_and_surface"),
            light_came: mk_pipe("glint-light-came", &m_codec, "light_that_came_9x9"),
            unpack_surface_band: mk_pipe("glint-unpack-surf", &m_codec, "unpack_surface_aovs_band"),
            pack_geom_obs: mk_pipe("glint-pack-go", &m_codec, "pack_geom_and_obs"),
            combine_ode: mk_pipe("glint-combine-ode", &m_codec, "combine_surface_and_ode"),
            mask_trust_guard: mk_pipe("glint-mask-trust", &m_codec, "apply_mask_trust_guard"),
            adelic_guard_reduce: mk_pipe("glint-guard-red", &m_codec, "adelic_guard_reduce"),
            adelic_guard_finalize: mk_pipe("glint-guard-fin", &m_codec, "adelic_guard_finalize"),
            decode_hdr: mk_pipe("glint-decode-hdr", &m_codec, "decode_to_hdr"),
            conv2d: mk_pipe("glint-conv2d", &m_conv, "conv2d_main"),
            group_norm_ada: mk_pipe("glint-gn-ada", &m_conv, "group_norm_ada"),
            upsample_concat: mk_pipe("glint-up-concat", &m_conv, "upsample_concat"),
            spectral_dct: mk_pipe("glint-dct-mix", &m_dct, "spectral_dct_mix"),
            downsample_canon_query: mk_pipe("glint-ref-ds", &m_ref, "downsample_canon_query"),
            canonical_ref: mk_pipe("glint-ref-attend", &m_ref, "canonical_ref_attend"),
            warp_mem: mk_pipe("glint-warp-mem", &m_warp, "warp_causal"),
            build_gates: mk_pipe("glint-build-gates", &m_ewa, "build_gates_gpu"),
            compute_ewa_weights: mk_pipe("glint-ewa-w", &m_ewa, "compute_ewa_weights_gpu"),
            fuse_base: mk_pipe("glint-fuse-base", &m_ewa, "fuse_metric_nyquist_base"),
            finalize_base: mk_pipe("glint-fin-base", &m_ewa, "finalize_base_and_nothing"),
            ewa_woodbury: mk_pipe("glint-ewa-woodbury", &m_ewa, "ewa_woodbury_step"),
            compute_obs_weights: mk_pipe("glint-obs-w", &m_ewa, "compute_obs_weights_gpu"),
            pcg_dot_partial: mk_pipe("glint-pcg-dot", &m_ewa, "pcg_dot_partial"),
            pcg_dot_finalize: mk_pipe("glint-pcg-fin", &m_ewa, "pcg_dot_finalize"),
            pcg_vec_update: mk_pipe("glint-pcg-vec", &m_ewa, "pcg_vec_update"),
        })
    }
}

pub(crate) fn u32_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub(crate) fn mk_buf(dev: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(16),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(crate) fn dispatch_conv(
    ctx: &mut GpuCtx<'_>,
    x_in: &wgpu::Buffer,
    y_out: &wgpu::Buffer,
    aux_in: &wgpu::Buffer,
    prefix: &str,
    dims: (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32),
) {
    let (in_c, out_c, in_h, in_w, out_h, out_w, k, stride, rep_pad, flags) = dims;
    let w_off = ctx
        .pipes
        .weights
        .offset(&format!("{prefix}.weight"))
        .unwrap_or(0);
    let b_off = ctx
        .pipes
        .weights
        .offset(&format!("{prefix}.bias"))
        .unwrap_or(0);
    let ubuf = ctx
        .gpu
        .device()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-conv-u"),
            contents: &u32_bytes(&[
                in_c, out_c, in_h, in_w, out_h, out_w, k, stride, rep_pad, w_off, b_off, flags,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg = ctx
        .gpu
        .device()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-conv-bg"),
            layout: &ctx.pipes.conv2d.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ctx.pipes.weights.slab.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: aux_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: y_out.as_entire_binding(),
                },
            ],
        });
    let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("glint-conv"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipes.conv2d);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(out_w.div_ceil(16), out_h.div_ceil(16), out_c);
}

fn dispatch_gn(
    ctx: &mut GpuCtx<'_>,
    x_in: &wgpu::Buffer,
    y_out: &wgpu::Buffer,
    ada_buf: &wgpu::Buffer,
    prefix: &str,
    spec: (u32, u32, u32, bool, bool), // (channels, groups, hw, use_ada, use_silu)
) {
    let (channels, groups, hw, use_ada, use_silu) = spec;
    let w_off = ctx
        .pipes
        .weights
        .offset(&format!("{prefix}.weight"))
        .unwrap_or(0);
    let b_off = ctx
        .pipes
        .weights
        .offset(&format!("{prefix}.bias"))
        .unwrap_or(0);
    let ubuf = ctx
        .gpu
        .device()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-gn-u"),
            contents: &u32_bytes(&[
                channels,
                groups,
                hw,
                w_off,
                b_off,
                u32::from(use_ada),
                u32::from(use_silu),
                0,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg = ctx
        .gpu
        .device()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-gn-bg"),
            layout: &ctx.pipes.group_norm_ada.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_in.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ctx.pipes.weights.slab.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ada_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: y_out.as_entire_binding(),
                },
            ],
        });
    let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("glint-gn"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipes.group_norm_ada);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(groups, 1, 1);
}

fn dispatch_up_concat(
    ctx: &mut GpuCtx<'_>,
    srcs: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
    dst: &wgpu::Buffer,
    dims: (u32, u32, u32, u32, u32, u32, u32, u32),
) {
    let (c_up, c_skip, in_h, in_w, out_h, out_w, mode, c_third) = dims;
    let ubuf = ctx
        .gpu
        .device()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-up-u"),
            contents: &u32_bytes(&[c_up, c_skip, in_h, in_w, out_h, out_w, mode, c_third]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg = ctx
        .gpu
        .device()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-up-bg"),
            layout: &ctx.pipes.upsample_concat.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: srcs.0.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: srcs.1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: srcs.2.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dst.as_entire_binding(),
                },
            ],
        });
    let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("glint-up-concat"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipes.upsample_concat);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(out_w.div_ceil(16), out_h.div_ceil(16), 1);
}

pub(crate) fn dispatch_combine(
    ctx: &mut GpuCtx<'_>,
    srcs: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
    out_buf: &wgpu::Buffer,
    modes: (u32, u32, u32), // (hw, surface_light, mode_flag)
    coeffs: (f32, f32, f32),
) {
    let (hw, surface_light, mode_flag) = modes;
    let (a, b, c) = coeffs;
    let ubuf = ctx
        .gpu
        .device()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-comb-u"),
            contents: &u32_bytes(&[
                hw,
                surface_light,
                mode_flag,
                0,
                a.to_bits(),
                b.to_bits(),
                c.to_bits(),
                0,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg = ctx
        .gpu
        .device()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-comb-bg"),
            layout: &ctx.pipes.combine_ode.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: srcs.0.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: srcs.1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: srcs.2.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
    let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("glint-combine"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipes.combine_ode);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups((3 * hw).div_ceil(256), 1, 1);
}

pub(crate) fn dispatch_mask_trust(
    ctx: &mut GpuCtx<'_>,
    srcs: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
    out_buf: &wgpu::Buffer,
    spec: (u32, u32, u32, bool), // (hw, total_n, op_mode, has_depth)
    trust: (f32, f32),
) {
    let (hw, total_n, op_mode, has_depth) = spec;
    let (walled, open_sky) = trust;
    let ubuf = ctx
        .gpu
        .device()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-mt-u"),
            contents: &u32_bytes(&[
                hw,
                total_n,
                op_mode,
                u32::from(has_depth),
                walled.to_bits(),
                open_sky.to_bits(),
                0,
                0,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg = ctx
        .gpu
        .device()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-mt-bg"),
            layout: &ctx.pipes.mask_trust_guard.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: srcs.0.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: srcs.1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: srcs.2.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
    let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("glint-mask-trust"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipes.mask_trust_guard);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(total_n.div_ceil(256), 1, 1);
}

pub(crate) fn dispatch_warp(
    ctx: &mut GpuCtx<'_>,
    srcs: (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
    dst_buf: &wgpu::Buffer,
    dims: (u32, u32, u32),     // (w, h, channels)
    flags: (bool, bool, bool), // (has_motion, has_disocc, is_noise)
) {
    let (w, h, channels) = dims;
    let (has_motion, has_disocc, is_noise) = flags;
    let ubuf = ctx
        .gpu
        .device()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-warp-u"),
            contents: &u32_bytes(&[
                w,
                h,
                channels,
                u32::from(has_motion),
                u32::from(has_disocc),
                u32::from(is_noise),
                0,
                0,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let bg = ctx
        .gpu
        .device()
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-warp-bg"),
            layout: &ctx.pipes.warp_mem.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: srcs.0.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: srcs.1.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: srcs.2.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: srcs.3.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: dst_buf.as_entire_binding(),
                },
            ],
        });
    let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("glint-warp"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipes.warp_mem);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
}

fn host_c_emb(weights: &GlintWeights, t: f32, mode_id: usize) -> Vec<f32> {
    let td = weights.cfg.time_dim;
    let half = td / 2;
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let log_10k = 10_000.0f64.ln();
    let mut t_sin = vec![0.0f32; td];
    for i in 0..half {
        let freq = (-log_10k * (i as f64) / denom).exp() as f32;
        let arg = t * freq;
        t_sin[i] = arg.sin();
        t_sin[half + i] = arg.cos();
    }
    let lin = |x: &[f32], w: &[f32], b: &[f32], od: usize, id: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; od];
        for o in 0..od {
            let mut s = f64::from(b[o]);
            for i in 0..id {
                s += f64::from(x[i]) * f64::from(w[o * id + i]);
            }
            out[o] = s as f32;
        }
        out
    };
    let mut h = lin(
        &t_sin,
        &weights.time_mlp_1.weight,
        &weights.time_mlp_1.bias,
        td,
        td,
    );
    for v in &mut h {
        *v = *v / (1.0 + (-*v).exp());
    }
    let t_emb = lin(
        &h,
        &weights.time_mlp_3.weight,
        &weights.time_mlp_3.bias,
        td,
        td,
    );
    let m_idx = mode_id.min(crate::generated::GLINT_MODES.len() - 1);
    (0..td)
        .map(|i| t_emb[i] + weights.mode_emb[m_idx * td + i])
        .collect()
}

fn upload_ada_params(
    gpu: &gauge_gpu::Gpu,
    blk: &AdaResBlockWeights,
    c_emb: &[f32],
) -> wgpu::Buffer {
    let od = blk.ada.out_dim;
    let id = blk.ada.in_dim;
    let mut words = Vec::with_capacity(od);
    for o in 0..od {
        let mut s = f64::from(blk.ada.bias[o]);
        for i in 0..id {
            s += f64::from(c_emb[i]) * f64::from(blk.ada.weight[o * id + i]);
        }
        words.push((s as f32).to_bits());
    }
    gpu.device()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-ada-p"),
            contents: &u32_bytes(&words),
            usage: wgpu::BufferUsages::STORAGE,
        })
}

fn run_res_gpu(
    ctx: &mut GpuCtx<'_>,
    prefix: &str,
    blk: &AdaResBlockWeights,
    x_in: &wgpu::Buffer,
    hw_dims: (u32, u32),
    c_emb: &[f32],
) -> wgpu::Buffer {
    let (h, w) = hw_dims;
    let c = blk.norm1.channels as u32;
    let g = blk.norm1.groups as u32;
    let hw = h * w;
    let n_bytes = (c as u64) * (hw as u64) * 4;
    let dev = ctx.gpu.device();

    let tmp1 = mk_buf(dev, "glint-r-t1", n_bytes);
    let tmp2 = mk_buf(dev, "glint-r-t2", n_bytes);
    let out = mk_buf(dev, "glint-r-out", n_bytes);
    let ada = upload_ada_params(ctx.gpu, blk, c_emb);

    dispatch_gn(
        ctx,
        x_in,
        &tmp1,
        ctx.dummy,
        &format!("{prefix}.norm1"),
        (c, g, hw, false, true),
    );
    dispatch_conv(
        ctx,
        &tmp1,
        &tmp2,
        ctx.dummy,
        &format!("{prefix}.conv1"),
        (c, c, h, w, h, w, 3, 1, 1, 0),
    );
    dispatch_gn(
        ctx,
        &tmp2,
        &tmp1,
        &ada,
        &format!("{prefix}.norm2"),
        (c, g, hw, true, true),
    );
    dispatch_conv(
        ctx,
        &tmp1,
        &out,
        x_in,
        &format!("{prefix}.conv2"),
        (c, c, h, w, h, w, 3, 1, 1, 1),
    );
    out
}

fn run_level_gpu(
    ctx: &mut GpuCtx<'_>,
    weights: &GlintWeights,
    name: &str,
    first: &AdaResBlockWeights,
    x_in: &wgpu::Buffer,
    hw_dims: (u32, u32),
    c_emb: &[f32],
) -> wgpu::Buffer {
    let mut cur = run_res_gpu(ctx, name, first, x_in, hw_dims, c_emb);
    if let Some(extra) = weights.deeper.get(name) {
        for (idx, blk) in extra.iter().enumerate() {
            let p = format!("deeper.{name}.{idx}");
            cur = run_res_gpu(ctx, &p, blk, &cur, hw_dims, c_emb);
        }
    }
    cur
}

/// Execute full Zero-Copy WGPU GLINT 0003+ ODE pass on `encoder` -> `out_hdr`.
pub fn refine_gpu(
    gpu: &gauge_gpu::Gpu,
    encoder: &mut wgpu::CommandEncoder,
    pipes: &GlintGpuPipelines,
    state: GpuSessionState<'_>,
    frame: &OpticalFrameGpuInputs<'_>,
    out_hdr: &wgpu::TextureView,
) -> OpticalResult<OpticalFrameStats> {
    let GpuSessionState {
        weights,
        spec,
        prev_mem_gpu,
        prev_noise_gpu,
        prev_guard_gpu,
        cached_refs,
    } = state;
    let (w, h) = (frame.width, frame.height);
    if w == 0 || h == 0 {
        return Err(OpticalError::InvalidInput(
            "refine_gpu received zero-sized frame".to_owned(),
        ));
    }
    let hw = (w as usize) * (h as usize);
    let cfg = &weights.cfg;
    let dev = gpu.device();
    let dummy_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-dummy"),
        contents: &[0u8; 64],
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mut ctx = GpuCtx {
        gpu,
        enc: encoder,
        pipes,
        dummy: &dummy_buf,
    };

    let fc = cond::pack_frame_conditioning_gpu(&mut ctx, weights, spec, frame);
    let ow_x0 = nyquist::build_obs_weights_gpu(&mut ctx, cfg, &fc, &fc.x0_buf, false);

    if frame.is_cut_or_seek {
        *prev_mem_gpu = None;
        *prev_noise_gpu = None;
        *prev_guard_gpu = None;
    }

    let noise_scale = cfg.init_noise_sigma.max(0.0);
    if weights.is_zero_out_proj() && noise_scale == 0.0 {
        let _ = nyquist::dispatch_adelic_guard_and_decode(
            &mut ctx,
            cfg,
            &fc,
            &ow_x0,
            &fc.x0_buf,
            (frame.base_radiance, out_hdr),
            (true, None, 0),
        );
        return Ok(OpticalFrameStats {
            nfe: 0,
            used_gpu: true,
            zero_model_passthrough: true,
            guard_fallback: false,
            pcg_iters: 0,
            observed_pixels_locked: 0,
        });
    }

    let mem_dim = cfg.mem_dim;
    let mem_bytes = (mem_dim * hw * 4) as u64;
    let prev_mem_buf = if let Some((pw, ph, prev_buf)) = prev_mem_gpu.as_ref()
        && *pw == w
        && *ph == h
    {
        let warped = mk_buf(dev, "glint-mem-warped", mem_bytes);
        let zeros_fresh = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-zero-fresh"),
            contents: &vec![0u8; mem_bytes as usize],
            usage: wgpu::BufferUsages::STORAGE,
        });
        dispatch_warp(
            &mut ctx,
            (prev_buf, &zeros_fresh, &fc.motion_buf, &fc.disocc_buf),
            &warped,
            (w, h, mem_dim as u32),
            (fc.has_motion, fc.has_disocc, false),
        );
        warped
    } else {
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-mem-zero"),
            contents: &vec![0u8; mem_bytes as usize],
            usage: wgpu::BufferUsages::STORAGE,
        })
    };

    let mut total_pcg_iters = 0u32;
    let mut x_cur = mk_buf(dev, "glint-x-cur", (3 * hw * 4) as u64);
    if noise_scale > 0.0 {
        let frame_seed = spec
            .seed
            .wrapping_add(frame.frame_index.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let (eps0, n_it) = nyquist::shape_or_sample_noise_gpu(
            &mut ctx,
            cfg,
            &fc,
            &ow_x0,
            frame.fixed_noise,
            frame_seed,
            (prev_noise_gpu, prev_guard_gpu.as_ref()),
        );
        total_pcg_iters += n_it;
        dispatch_combine(
            &mut ctx,
            (&fc.x0_buf, &eps0, &dummy_buf),
            &x_cur,
            (hw as u32, 0, 2),
            (1.0, noise_scale, 0.0),
        );
    } else {
        ctx.enc
            .copy_buffer_to_buffer(&fc.x0_buf, 0, &x_cur, 0, (3 * hw * 4) as u64);
    }

    let d0 = cfg.base_dim as u32;
    let d1 = d0 * 2;
    let d2 = d0 * 3;
    let d3 = d0 * 4;
    let h1 = h.div_ceil(2);
    let w1 = w.div_ceil(2);
    let h2 = h1.div_ceil(2);
    let w2 = w1.div_ceil(2);
    let h3 = h2.div_ceil(2);
    let w3 = w2.div_ceil(2);
    let told_ch = cfg.cond_channels() as u32;
    let stem_in_ch = cfg.stem_in_channels() as u32;
    let out_ch = cfg.out_channels() as u32;
    let mode_id = spec.mode as usize;

    let eval_net_gpu = |ctx: &mut GpuCtx<'_>,
                        x_in: &wgpu::Buffer,
                        t_scalar: f32|
     -> (wgpu::Buffer, wgpu::Buffer) {
        let c_emb = host_c_emb(weights, t_scalar, mode_id);
        let stem_in = mk_buf(dev, "glint-stem-in", (stem_in_ch as u64) * (hw as u64) * 4);
        dispatch_up_concat(
            ctx,
            (x_in, &fc.cond_buf, &prev_mem_buf),
            &stem_in,
            (3, told_ch, h, w, h, w, 1, mem_dim as u32),
        );

        let f0_s = mk_buf(dev, "glint-f0-s", (d0 as u64) * (hw as u64) * 4);
        dispatch_conv(
            ctx,
            &stem_in,
            &f0_s,
            ctx.dummy,
            "stem",
            (stem_in_ch, d0, h, w, h, w, 3, 1, 1, 0),
        );
        let f0 = run_level_gpu(ctx, weights, "enc0", &weights.enc0, &f0_s, (h, w), &c_emb);

        let f1_d = mk_buf(dev, "glint-f1-d", (d1 as u64) * (h1 as u64 * w1 as u64) * 4);
        dispatch_conv(
            ctx,
            &f0,
            &f1_d,
            ctx.dummy,
            "down1",
            (d0, d1, h, w, h1, w1, 3, 2, 1, 0),
        );
        let f1 = run_level_gpu(ctx, weights, "enc1", &weights.enc1, &f1_d, (h1, w1), &c_emb);

        let f2_d = mk_buf(dev, "glint-f2-d", (d2 as u64) * (h2 as u64 * w2 as u64) * 4);
        dispatch_conv(
            ctx,
            &f1,
            &f2_d,
            ctx.dummy,
            "down2",
            (d1, d2, h1, w1, h2, w2, 3, 2, 1, 0),
        );
        let mut f2 = run_level_gpu(ctx, weights, "enc2", &weights.enc2, &f2_d, (h2, w2), &c_emb);

        if let (Some(rf), Some(crefs)) = (&weights.ref_fusion, cached_refs)
            && fc.has_canon
        {
            f2 = refs::dispatch_canonical_ref_fusion(ctx, rf, crefs, &fc, &f2, (h2, w2));
        }

        let f3_d = mk_buf(dev, "glint-f3-d", (d3 as u64) * (h3 as u64 * w3 as u64) * 4);
        dispatch_conv(
            ctx,
            &f2,
            &f3_d,
            ctx.dummy,
            "down3",
            (d2, d3, h2, w2, h3, w3, 3, 2, 1, 0),
        );
        let mut f3 = run_res_gpu(ctx, "mid1", &weights.mid1, &f3_d, (h3, w3), &c_emb);

        if let Some(fno) = &weights.mid_fno {
            let f3_hw = h3 * w3;
            let f3_bytes = (d3 as u64) * (f3_hw as u64) * 4;
            let f3_norm = mk_buf(dev, "glint-fno-n", f3_bytes);
            let f3_byp = mk_buf(dev, "glint-fno-b", f3_bytes);
            let f3_out = mk_buf(dev, "glint-fno-out", f3_bytes);
            let g_fno = group_count(d3 as usize, 8) as u32;
            dispatch_gn(
                ctx,
                &f3,
                &f3_norm,
                ctx.dummy,
                "mid_fno.norm",
                (d3, g_fno, f3_hw, false, false),
            );
            dispatch_conv(
                ctx,
                &f3_norm,
                &f3_byp,
                ctx.dummy,
                "mid_fno.bypass",
                (d3, d3, h3, w3, h3, w3, 1, 1, 0, 0),
            );
            let wx_off = ctx.pipes.weights.offset("mid_fno.w_x").unwrap_or(0);
            let wy_off = ctx.pipes.weights.offset("mid_fno.w_y").unwrap_or(0);
            for axis in [0u32, 1u32] {
                let dct_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("glint-dct-u"),
                    contents: &u32_bytes(&[
                        d3,
                        g_fno,
                        h3,
                        w3,
                        fno.modes as u32,
                        wx_off,
                        wy_off,
                        axis,
                    ]),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("glint-dct-bg"),
                    layout: &ctx.pipes.spectral_dct.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: dct_u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: f3_norm.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: ctx.pipes.weights.slab.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: f3_byp.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: f3.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: f3_out.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glint-dct-mix"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&ctx.pipes.spectral_dct);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(w3.div_ceil(16), h3.div_ceil(16), d3);
            }
            f3 = f3_out;
        }

        f3 = run_level_gpu(ctx, weights, "mid2", &weights.mid2, &f3, (h3, w3), &c_emb);

        let u2_cat = mk_buf(
            dev,
            "glint-u2-c",
            ((d3 + d2) as u64) * (h2 as u64 * w2 as u64) * 4,
        );
        dispatch_up_concat(
            ctx,
            (&f3, &f2, ctx.dummy),
            &u2_cat,
            (d3, d2, h3, w3, h2, w2, 0, 0),
        );
        let u2_p = mk_buf(dev, "glint-u2-p", (d2 as u64) * (h2 as u64 * w2 as u64) * 4);
        dispatch_conv(
            ctx,
            &u2_cat,
            &u2_p,
            ctx.dummy,
            "up2_proj",
            (d3 + d2, d2, h2, w2, h2, w2, 1, 1, 0, 0),
        );
        let u2 = run_level_gpu(ctx, weights, "dec2", &weights.dec2, &u2_p, (h2, w2), &c_emb);

        let u1_cat = mk_buf(
            dev,
            "glint-u1-c",
            ((d2 + d1) as u64) * (h1 as u64 * w1 as u64) * 4,
        );
        dispatch_up_concat(
            ctx,
            (&u2, &f1, ctx.dummy),
            &u1_cat,
            (d2, d1, h2, w2, h1, w1, 0, 0),
        );
        let u1_p = mk_buf(dev, "glint-u1-p", (d1 as u64) * (h1 as u64 * w1 as u64) * 4);
        dispatch_conv(
            ctx,
            &u1_cat,
            &u1_p,
            ctx.dummy,
            "up1_proj",
            (d2 + d1, d1, h1, w1, h1, w1, 1, 1, 0, 0),
        );
        let u1 = run_level_gpu(ctx, weights, "dec1", &weights.dec1, &u1_p, (h1, w1), &c_emb);

        let u0_cat = mk_buf(dev, "glint-u0-c", ((d1 + d0) as u64) * (hw as u64) * 4);
        dispatch_up_concat(
            ctx,
            (&u1, &f0, ctx.dummy),
            &u0_cat,
            (d1, d0, h1, w1, h, w, 0, 0),
        );
        let u0_p = mk_buf(dev, "glint-u0-p", (d0 as u64) * (hw as u64) * 4);
        dispatch_conv(
            ctx,
            &u0_cat,
            &u0_p,
            ctx.dummy,
            "up0_proj",
            (d1 + d0, d0, h, w, h, w, 1, 1, 0, 0),
        );
        let u0 = run_level_gpu(ctx, weights, "dec0", &weights.dec0, &u0_p, (h, w), &c_emb);

        let raw_out = mk_buf(dev, "glint-raw-out", (out_ch as u64) * (hw as u64) * 4);
        dispatch_conv(
            ctx,
            &u0,
            &raw_out,
            ctx.dummy,
            "out_proj",
            (d0, out_ch, h, w, h, w, 3, 1, 1, 0),
        );
        let next_mem = mk_buf(dev, "glint-next-mem", mem_bytes);
        dispatch_conv(
            ctx,
            &u0,
            &next_mem,
            ctx.dummy,
            "mem_head",
            (d0, mem_dim as u32, h, w, h, w, 3, 1, 1, 2),
        );

        let raw_v = mk_buf(dev, "glint-raw-v", (3 * hw * 4) as u64);
        dispatch_combine(
            ctx,
            (&raw_out, &fc.cond_buf, ctx.dummy),
            &raw_v,
            (hw as u32, u32::from(cfg.surface_light), 0),
            (0.0, 0.0, 0.0),
        );
        (raw_v, next_mem)
    };

    let eval_step_gpu = |ctx: &mut GpuCtx<'_>,
                         x_in: &wgpu::Buffer,
                         t_scalar: f32|
     -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, u32) {
        let (raw_v, mem) = eval_net_gpu(ctx, x_in, t_scalar);
        let (change, iters) = if cfg.projects_once() {
            let masked = mk_buf(dev, "glint-chg-mask", (3 * hw * 4) as u64);
            dispatch_mask_trust(
                ctx,
                (&raw_v, ctx.dummy, &fc.gate_flags_buf),
                &masked,
                (hw as u32, (3 * hw) as u32, 0, false),
                (1.0, 1.0),
            );
            (masked, 0)
        } else {
            nyquist::project_velocity_gpu(ctx, cfg, &fc, &ow_x0, &raw_v)
        };
        let x1_hat = mk_buf(dev, "glint-x1hat", (3 * hw * 4) as u64);
        dispatch_combine(
            ctx,
            (&fc.x0_buf, &change, ctx.dummy),
            &x1_hat,
            (hw as u32, 0, 2),
            (1.0, 1.0, 0.0),
        );
        let vel = mk_buf(dev, "glint-vel", (3 * hw * 4) as u64);
        let inv_1mt = 1.0 / (1.0 - t_scalar).max(1e-5);
        dispatch_combine(
            ctx,
            (&fc.x0_buf, &change, x_in),
            &vel,
            (hw as u32, 0, 1),
            (inv_1mt, 0.0, 0.0),
        );
        (vel, x1_hat, mem, iters)
    };

    let n_steps = frame
        .nfe_override
        .or(spec.nfe)
        .unwrap_or(cfg.nfe_steps as u32)
        .clamp(1, 4) as usize;
    let dt = 1.0 / (n_steps as f32);
    let solver = cfg.sampler_method.to_ascii_lowercase();
    let mut last_mem: Option<wgpu::Buffer> = None;
    let mut nfe_count = 0u32;

    for i in 0..n_steps {
        let t0 = (i as f32) * dt;
        let t1 = ((i + 1) as f32) * dt;
        let is_last = i + 1 == n_steps;
        let (v0, x1_hat0, mem0, it0) = eval_step_gpu(&mut ctx, &x_cur, t0);
        total_pcg_iters += it0;
        nfe_count += 1;
        last_mem = Some(mem0);

        if is_last && (solver == "heun" || solver == "euler") {
            x_cur = x1_hat0;
        } else if solver == "heun" && n_steps >= 2 {
            let x_pred = mk_buf(dev, "glint-xpred", (3 * hw * 4) as u64);
            dispatch_combine(
                &mut ctx,
                (&x_cur, &v0, &dummy_buf),
                &x_pred,
                (hw as u32, 0, 2),
                (1.0, dt, 0.0),
            );
            let (v1, _, mem1, it1) = eval_step_gpu(&mut ctx, &x_pred, t1);
            total_pcg_iters += it1;
            nfe_count += 1;
            last_mem = Some(mem1);
            let x_next = mk_buf(dev, "glint-xnext", (3 * hw * 4) as u64);
            dispatch_combine(
                &mut ctx,
                (&x_cur, &v0, &v1),
                &x_next,
                (hw as u32, 0, 2),
                (1.0, 0.5 * dt, 0.5 * dt),
            );
            x_cur = x_next;
        } else if solver == "midpoint" && n_steps >= 2 {
            let tm = (i as f32 + 0.5) * dt;
            let x_mid = mk_buf(dev, "glint-xmid", (3 * hw * 4) as u64);
            dispatch_combine(
                &mut ctx,
                (&x_cur, &v0, &dummy_buf),
                &x_mid,
                (hw as u32, 0, 2),
                (1.0, 0.5 * dt, 0.0),
            );
            let (vm, _, mem_m, it_m) = eval_step_gpu(&mut ctx, &x_mid, tm);
            total_pcg_iters += it_m;
            nfe_count += 1;
            last_mem = Some(mem_m);
            let x_next = mk_buf(dev, "glint-xnext", (3 * hw * 4) as u64);
            dispatch_combine(
                &mut ctx,
                (&x_cur, &vm, &dummy_buf),
                &x_next,
                (hw as u32, 0, 2),
                (1.0, dt, 0.0),
            );
            x_cur = x_next;
        } else {
            let x_next = mk_buf(dev, "glint-xnext", (3 * hw * 4) as u64);
            dispatch_combine(
                &mut ctx,
                (&x_cur, &v0, &dummy_buf),
                &x_next,
                (hw as u32, 0, 2),
                (1.0, dt, 0.0),
            );
            x_cur = x_next;
        }
    }

    let [walled, open_sky] = cfg.trust;
    if (walled - 1.0).abs() > 0.0 || (open_sky - 1.0).abs() > 0.0 {
        let x_trusted = mk_buf(dev, "glint-x-trust", (3 * hw * 4) as u64);
        dispatch_mask_trust(
            &mut ctx,
            (&x_cur, &fc.x0_buf, &fc.gate_stats_buf),
            &x_trusted,
            (hw as u32, (3 * hw) as u32, 2, fc.has_depth),
            (walled, open_sky),
        );
        x_cur = x_trusted;
    }

    if cfg.projects_once() {
        let delta = mk_buf(dev, "glint-po-delta", (3 * hw * 4) as u64);
        dispatch_combine(
            &mut ctx,
            (&x_cur, &fc.x0_buf, &dummy_buf),
            &delta,
            (hw as u32, 0, 2),
            (1.0, -1.0, 0.0),
        );
        let (proj, it) = nyquist::project_velocity_gpu(&mut ctx, cfg, &fc, &ow_x0, &delta);
        total_pcg_iters += it;
        let x_proj = mk_buf(dev, "glint-po-x", (3 * hw * 4) as u64);
        dispatch_combine(
            &mut ctx,
            (&fc.x0_buf, &proj, &dummy_buf),
            &x_proj,
            (hw as u32, 0, 2),
            (1.0, 1.0, 0.0),
        );
        x_cur = x_proj;
    }

    if fc.has_footage && cfg.gn_retract_steps > 0 && fc.has_sub_nyquist {
        let (x_ret, it) = nyquist::retract_to_observation_manifold_gpu(
            &mut ctx,
            cfg,
            &fc,
            &x_cur,
            cfg.gn_retract_steps,
        );
        total_pcg_iters += it;
        x_cur = x_ret;
    }

    let (guarded_mem, guard_out) = nyquist::dispatch_adelic_guard_and_decode(
        &mut ctx,
        cfg,
        &fc,
        &ow_x0,
        &x_cur,
        (frame.base_radiance, out_hdr),
        (false, last_mem.as_ref(), mem_dim * hw),
    );
    if let Some(m) = guarded_mem {
        *prev_mem_gpu = Some((w, h, m));
    }
    *prev_guard_gpu = Some(guard_out);

    Ok(OpticalFrameStats {
        nfe: nfe_count,
        used_gpu: true,
        zero_model_passthrough: false,
        guard_fallback: false,
        pcg_iters: total_pcg_iters,
        observed_pixels_locked: 0,
    })
}
