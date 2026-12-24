//! Zero-Copy WGPU compute pipelines and per-frame GPU ODE execution for `kerf-glint`.

use crate::generated::GLINT_MODES;
use crate::weights::{AdaResBlockWeights, GlintGpuWeights, GlintWeights};
use bytemuck::{Pod, Zeroable};
use kerf_gpu::optical::{
    OpticalError, OpticalFrameGpuInputs, OpticalFrameStats, OpticalResidualOracle, OpticalResult,
    OpticalSessionSpec,
};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const WGSL_CODEC_COND: &str = include_str!("../wgsl/codec_cond.wgsl");
const WGSL_CONV_GN_ADA: &str = include_str!("../wgsl/conv_gn_ada.wgsl");
const WGSL_SPECTRAL_DCT: &str = include_str!("../wgsl/spectral_dct.wgsl");
const WGSL_CANONICAL_REF: &str = include_str!("../wgsl/canonical_ref.wgsl");
const WGSL_WARP_MEM: &str = include_str!("../wgsl/warp_mem.wgsl");
const WGSL_EWA_WOODBURY: &str = include_str!("../wgsl/ewa_woodbury.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CodecParams {
    w: u32,
    h: u32,
    has_depth: u32,
    has_normals: u32,
    has_motion: u32,
    surface_light: u32,
    cond_ch: u32,
    mem_ch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DecodeParams {
    w: u32,
    h: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CombineParams {
    hw: u32,
    surface_light: u32,
    mode_flag: u32,
    _pad: u32,
    a: f32,
    b: f32,
    c: f32,
    d: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvParams {
    in_c: u32,
    out_c: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    k: u32,
    stride: u32,
    replicate_pad: u32,
    w_off: u32,
    b_off: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GnParams {
    channels: u32,
    groups: u32,
    hw: u32,
    w_off: u32,
    b_off: u32,
    use_ada: u32,
    use_silu: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UpConcatParams {
    c_up: u32,
    c_skip: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    mode: u32,
    c_third: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpectralParams {
    channels: u32,
    groups: u32,
    h: u32,
    w: u32,
    modes: u32,
    wx_off: u32,
    wy_off: u32,
    axis: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WarpParams {
    w: u32,
    h: u32,
    channels: u32,
    has_motion: u32,
    has_disocc: u32,
    is_noise: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Compiled WGSL compute pipelines for all 6 GLINT shaders, validated via `gpu.build(...)`.
pub struct GlintGpuPipelines {
    pub pack_base_cond: wgpu::ComputePipeline,
    pub decode_to_hdr: wgpu::ComputePipeline,
    pub combine_ode: wgpu::ComputePipeline,
    pub conv2d: wgpu::ComputePipeline,
    pub group_norm_ada: wgpu::ComputePipeline,
    pub upsample_concat: wgpu::ComputePipeline,
    pub spectral_dct: wgpu::ComputePipeline,
    pub _canonical_ref: wgpu::ComputePipeline,
    pub warp_causal: wgpu::ComputePipeline,
    pub _ewa_woodbury: wgpu::ComputePipeline,
    pub dummy_tex_view: wgpu::TextureView,
    pub dummy_storage: wgpu::Buffer,
    pub gpu_weights: GlintGpuWeights,
}

impl GlintGpuPipelines {
    /// Compile and validate all 6 WGSL shaders and upload the `.kmdl` FP32 weight slab once.
    pub fn build(gpu: &kerf_gpu::Gpu, weights: &GlintWeights) -> OpticalResult<Self> {
        let gpu_weights = GlintGpuWeights::upload(gpu, weights);
        gpu.build(|device| {
            let mk_mod = |label: &str, src: &str| {
                device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                })
            };
            let m_codec = mk_mod("kerf-glint-codec-cond", WGSL_CODEC_COND);
            let m_conv = mk_mod("kerf-glint-conv-gn-ada", WGSL_CONV_GN_ADA);
            let m_spec = mk_mod("kerf-glint-spectral-dct", WGSL_SPECTRAL_DCT);
            let m_ref = mk_mod("kerf-glint-canonical-ref", WGSL_CANONICAL_REF);
            let m_warp = mk_mod("kerf-glint-warp-mem", WGSL_WARP_MEM);
            let m_ewa = mk_mod("kerf-glint-ewa-woodbury", WGSL_EWA_WOODBURY);

            let mk_pipe = |label: &str, module: &wgpu::ShaderModule, entry: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };

            let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("kerf-glint-dummy-tex"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: kerf_gpu::WORKING_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let dummy_tex_view = dummy_tex.create_view(&Default::default());
            let dummy_storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("kerf-glint-dummy-buf"),
                contents: bytemuck::cast_slice(&[0.0f32; 16]),
                usage: wgpu::BufferUsages::STORAGE,
            });

            Self {
                pack_base_cond: mk_pipe("glint-pack-base-cond", &m_codec, "pack_base_and_cond"),
                decode_to_hdr: mk_pipe("glint-decode-to-hdr", &m_codec, "decode_to_hdr"),
                combine_ode: mk_pipe("glint-combine-ode", &m_codec, "combine_surface_and_ode"),
                conv2d: mk_pipe("glint-conv2d", &m_conv, "conv2d_main"),
                group_norm_ada: mk_pipe("glint-gn-ada", &m_conv, "group_norm_ada"),
                upsample_concat: mk_pipe("glint-up-concat", &m_conv, "upsample_concat"),
                spectral_dct: mk_pipe("glint-spectral-dct", &m_spec, "spectral_dct_mix"),
                _canonical_ref: mk_pipe("glint-canonical-ref", &m_ref, "canonical_ref_attend"),
                warp_causal: mk_pipe("glint-warp-causal", &m_warp, "warp_causal"),
                _ewa_woodbury: mk_pipe("glint-ewa-woodbury", &m_ewa, "ewa_woodbury_step"),
                dummy_tex_view,
                dummy_storage,
                gpu_weights,
            }
        })
        .map_err(|err| OpticalError::Backend(format!("GLINT WGSL pipeline build failed: {err}")))
    }
}

fn compute_c_emb(weights: &GlintWeights, mode: u8, t: f32) -> Vec<f32> {
    let td = weights.cfg.time_dim;
    let half = td / 2;
    let denom = (half.saturating_sub(1)).max(1) as f64;
    let log_10k = 10_000.0f64.ln();
    let mut sin_emb = vec![0.0f32; td];
    for i in 0..half {
        let freq = (-log_10k * (i as f64) / denom).exp() as f32;
        let arg = t * freq;
        sin_emb[i] = arg.sin();
        sin_emb[half + i] = arg.cos();
    }
    let lin = |x: &[f32], l: &crate::weights::LinearWeights| -> Vec<f32> {
        (0..l.out_dim)
            .map(|o| {
                let row = o * l.in_dim;
                let mut sum = f64::from(l.bias[o]);
                for i in 0..l.in_dim {
                    sum += f64::from(x[i]) * f64::from(l.weight[row + i]);
                }
                sum as f32
            })
            .collect()
    };
    let mut hid = lin(&sin_emb, &weights.time_mlp_1);
    for v in &mut hid {
        *v = *v / (1.0 + (-*v).exp());
    }
    let temb = lin(&hid, &weights.time_mlp_3);
    let mode_idx = (mode as usize).min(GLINT_MODES.len() - 1);
    (0..td)
        .map(|i| temb[i] + weights.mode_emb[mode_idx * td + i])
        .collect()
}

fn eval_ada(c_emb: &[f32], blk: &AdaResBlockWeights) -> Vec<f32> {
    let l = &blk.ada;
    (0..l.out_dim)
        .map(|o| {
            let row = o * l.in_dim;
            let mut sum = f64::from(l.bias[o]);
            for i in 0..l.in_dim {
                sum += f64::from(c_emb[i]) * f64::from(l.weight[row + i]);
            }
            sum as f32
        })
        .collect()
}

pub(crate) struct GpuRefineCtx<'a> {
    pub weights: &'a GlintWeights,
    pub spec: &'a OpticalSessionSpec,
    pub gpu_pipes: &'a mut Option<Arc<GlintGpuPipelines>>,
    pub prev_mem_gpu: &'a mut Option<(u32, u32, wgpu::Buffer)>,
}

/// Record the complete Zero-Copy GLINT 1–4 NFE ODE pass onto `encoder` (zero CPU readbacks).
pub(crate) fn refine_gpu(
    ctx: GpuRefineCtx<'_>,
    gpu: &kerf_gpu::Gpu,
    encoder: &mut wgpu::CommandEncoder,
    frame: &OpticalFrameGpuInputs<'_>,
    out_hdr: &wgpu::TextureView,
) -> OpticalResult<OpticalFrameStats> {
    let GpuRefineCtx {
        weights,
        spec,
        gpu_pipes,
        prev_mem_gpu,
    } = ctx;
    let w = frame.width;
    let h = frame.height;
    if w == 0 || h == 0 {
        return Err(OpticalError::InvalidInput(
            "zero-sized GPU optical frame".to_owned(),
        ));
    }

    if weights.is_zero_out_proj() {
        kerf_gpu::optical::ZeroModelOpticalResidual
            .open_session(Some(gpu), spec)?
            .refine_gpu(gpu, encoder, frame, out_hdr)?;
        return Ok(OpticalFrameStats {
            nfe: 0,
            used_gpu: true,
            zero_model_passthrough: true,
            pcg_iters: 0,
            observed_pixels_locked: 0,
        });
    }

    if gpu_pipes.is_none() {
        *gpu_pipes = Some(Arc::new(GlintGpuPipelines::build(gpu, weights)?));
    }
    let pipes = Arc::clone(gpu_pipes.as_ref().expect("built above"));

    if frame.is_cut_or_seek {
        *prev_mem_gpu = None;
    }

    let dev = gpu.device();
    let cfg = &weights.cfg;
    let hw = (w as usize) * (h as usize);
    let mk_buf = |label: &str, floats: usize| -> wgpu::Buffer {
        dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (floats.max(4) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };

    // 1. Pack Zero-Copy wgpu::TextureViews into x0_buf [3*HW] and cond_buf [35*HW].
    let x0_buf = mk_buf("glint-x0", 3 * hw);
    let cond_buf = mk_buf("glint-cond", 35 * hw);
    {
        let cp = CodecParams {
            w,
            h,
            has_depth: u32::from(frame.depth.is_some()),
            has_normals: u32::from(frame.normals.is_some()),
            has_motion: u32::from(frame.motion_bwd.is_some()),
            surface_light: u32::from(cfg.surface_light),
            cond_ch: cfg.cond_channels() as u32,
            mem_ch: cfg.mem_dim as u32,
        };
        let ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-pack-u"),
            contents: bytemuck::bytes_of(&cp),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let depth_view = frame.depth.unwrap_or(&pipes.dummy_tex_view);
        let nrm_view = frame.normals.unwrap_or(&pipes.dummy_tex_view);
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-pack-bg"),
            layout: &pipes.pack_base_cond.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(frame.base_radiance),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(nrm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: x0_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: cond_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-pack-base-cond"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.pack_base_cond);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    // 2. Causal prev_mem warp on GPU.
    let mem_floats = cfg.mem_dim * hw;
    let prev_mem_buf = match prev_mem_gpu.as_ref() {
        Some((pw, ph, old_buf)) if *pw == w && *ph == h => {
            let warped = mk_buf("glint-prev-mem-warped", mem_floats);
            let wp = WarpParams {
                w,
                h,
                channels: cfg.mem_dim as u32,
                has_motion: u32::from(frame.motion_bwd.is_some()),
                has_disocc: 0,
                is_noise: 0,
                _pad0: 0,
                _pad1: 0,
            };
            let ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("glint-warp-u"),
                contents: bytemuck::bytes_of(&wp),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let mot_view = frame.motion_bwd.unwrap_or(&pipes.dummy_tex_view);
            let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glint-warp-bg"),
                layout: &pipes.warp_causal.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: old_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pipes.dummy_storage.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(mot_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: warped.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glint-warp-mem"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.warp_causal);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
            warped
        }
        _ => dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-prev-mem-zero"),
            contents: bytemuck::cast_slice(&vec![0.0f32; mem_floats.max(4)]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        }),
    };

    let w_slab = &pipes.gpu_weights.slab;
    let off = |name: &str| -> OpticalResult<u32> {
        pipes
            .gpu_weights
            .offset(name)
            .ok_or_else(|| OpticalError::Backend(format!("missing GPU weight offset for '{name}'")))
    };

    let dispatch_conv = |encoder: &mut wgpu::CommandEncoder,
                         x_in: &wgpu::Buffer,
                         aux_in: &wgpu::Buffer,
                         y_out: &wgpu::Buffer,
                         cp: ConvParams| {
        let ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-conv-u"),
            contents: bytemuck::bytes_of(&cp),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-conv-bg"),
            layout: &pipes.conv2d.get_bind_group_layout(0),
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
                    resource: w_slab.as_entire_binding(),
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
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-conv2d"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.conv2d);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(cp.out_w.div_ceil(16), cp.out_h.div_ceil(16), cp.out_c);
    };

    let dispatch_gn = |encoder: &mut wgpu::CommandEncoder,
                       x_in: &wgpu::Buffer,
                       ada_buf: &wgpu::Buffer,
                       y_out: &wgpu::Buffer,
                       gp: GnParams| {
        let ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-gn-u"),
            contents: bytemuck::bytes_of(&gp),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-gn-bg"),
            layout: &pipes.group_norm_ada.get_bind_group_layout(0),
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
                    resource: w_slab.as_entire_binding(),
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
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-gn-ada"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.group_norm_ada);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(gp.groups, 1, 1);
    };

    let run_res_gpu = |encoder: &mut wgpu::CommandEncoder,
                       prefix: &str,
                       blk: &AdaResBlockWeights,
                       c_emb: &[f32],
                       x_in: &wgpu::Buffer,
                       ch: u32,
                       bh: u32,
                       bw: u32|
     -> OpticalResult<wgpu::Buffer> {
        let bhw = (bh as usize) * (bw as usize);
        let n = (ch as usize) * bhw;
        let t1 = mk_buf("glint-res-gn1", n);
        let t2 = mk_buf("glint-res-c1", n);
        let t3 = mk_buf("glint-res-gn2", n);
        let out = mk_buf("glint-res-out", n);
        let ada_vals = eval_ada(c_emb, blk);
        let ada_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-ada-vals"),
            contents: bytemuck::cast_slice(&ada_vals),
            usage: wgpu::BufferUsages::STORAGE,
        });
        dispatch_gn(
            encoder,
            x_in,
            &pipes.dummy_storage,
            &t1,
            GnParams {
                channels: ch,
                groups: blk.norm1.groups as u32,
                hw: bhw as u32,
                w_off: off(&format!("{prefix}.norm1.weight"))?,
                b_off: off(&format!("{prefix}.norm1.bias"))?,
                use_ada: 0,
                use_silu: 1,
                _pad: 0,
            },
        );
        dispatch_conv(
            encoder,
            &t1,
            &pipes.dummy_storage,
            &t2,
            ConvParams {
                in_c: ch,
                out_c: ch,
                in_h: bh,
                in_w: bw,
                out_h: bh,
                out_w: bw,
                k: 3,
                stride: 1,
                replicate_pad: 1,
                w_off: off(&format!("{prefix}.conv1.weight"))?,
                b_off: off(&format!("{prefix}.conv1.bias"))?,
                flags: 0,
            },
        );
        dispatch_gn(
            encoder,
            &t2,
            &ada_buf,
            &t3,
            GnParams {
                channels: ch,
                groups: blk.norm2.groups as u32,
                hw: bhw as u32,
                w_off: off(&format!("{prefix}.norm2.weight"))?,
                b_off: off(&format!("{prefix}.norm2.bias"))?,
                use_ada: 1,
                use_silu: 1,
                _pad: 0,
            },
        );
        dispatch_conv(
            encoder,
            &t3,
            x_in,
            &out,
            ConvParams {
                in_c: ch,
                out_c: ch,
                in_h: bh,
                in_w: bw,
                out_h: bh,
                out_w: bw,
                k: 3,
                stride: 1,
                replicate_pad: 1,
                w_off: off(&format!("{prefix}.conv2.weight"))?,
                b_off: off(&format!("{prefix}.conv2.bias"))?,
                flags: 1,
            },
        );
        Ok(out)
    };

    let dispatch_up_concat = |encoder: &mut wgpu::CommandEncoder,
                              a: &wgpu::Buffer,
                              b: &wgpu::Buffer,
                              c: &wgpu::Buffer,
                              dst: &wgpu::Buffer,
                              up: UpConcatParams| {
        let ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-upcat-u"),
            contents: bytemuck::bytes_of(&up),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-upcat-bg"),
            layout: &pipes.upsample_concat.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: c.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dst.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-up-concat"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.upsample_concat);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(up.out_w.div_ceil(16), up.out_h.div_ceil(16), 1);
    };

    let dispatch_combine = |encoder: &mut wgpu::CommandEncoder,
                            a: &wgpu::Buffer,
                            b: &wgpu::Buffer,
                            c: &wgpu::Buffer,
                            dst: &wgpu::Buffer,
                            cp: CombineParams| {
        let ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-comb-u"),
            contents: bytemuck::bytes_of(&cp),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-comb-bg"),
            layout: &pipes.combine_ode.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: c.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dst.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-combine-ode"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.combine_ode);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((3 * hw as u32).div_ceil(256), 1, 1);
    };

    let n_steps = frame
        .nfe_override
        .or(spec.nfe)
        .map(|n| n.clamp(1, 4) as usize)
        .unwrap_or_else(|| cfg.nfe_steps.clamp(1, 4));
    let dt = 1.0f32 / (n_steps as f32);
    let solver = cfg.sampler_method.to_ascii_lowercase();

    let d0 = cfg.base_dim as u32;
    let d1 = (cfg.base_dim * 2) as u32;
    let d2 = (cfg.base_dim * 3) as u32;
    let d3 = (cfg.base_dim * 4) as u32;
    let h1 = h.div_ceil(2);
    let w1 = w.div_ceil(2);
    let h2 = h1.div_ceil(2);
    let w2 = w1.div_ceil(2);
    let h3 = h2.div_ceil(2);
    let w3 = w2.div_ceil(2);

    let eval_net_gpu = |encoder: &mut wgpu::CommandEncoder,
                        x_cur: &wgpu::Buffer,
                        t_val: f32|
     -> OpticalResult<(wgpu::Buffer, wgpu::Buffer)> {
        let c_emb = compute_c_emb(weights, spec.mode, t_val);
        let stem_in = mk_buf("glint-stem-in", cfg.stem_in_channels() * hw);
        dispatch_up_concat(
            encoder,
            x_cur,
            &cond_buf,
            &prev_mem_buf,
            &stem_in,
            UpConcatParams {
                c_up: 3,
                c_skip: cfg.cond_channels() as u32,
                in_h: h,
                in_w: w,
                out_h: h,
                out_w: w,
                mode: 1,
                c_third: cfg.mem_dim as u32,
            },
        );

        let h0_stem = mk_buf("glint-h0-stem", (d0 as usize) * hw);
        dispatch_conv(
            encoder,
            &stem_in,
            &pipes.dummy_storage,
            &h0_stem,
            ConvParams {
                in_c: cfg.stem_in_channels() as u32,
                out_c: d0,
                in_h: h,
                in_w: w,
                out_h: h,
                out_w: w,
                k: 3,
                stride: 1,
                replicate_pad: 1,
                w_off: off("stem.weight")?,
                b_off: off("stem.bias")?,
                flags: 0,
            },
        );
        let mut h0 = run_res_gpu(encoder, "enc0", &weights.enc0, &c_emb, &h0_stem, d0, h, w)?;
        if let Some(extra) = weights.deeper.get("enc0") {
            for (i, blk) in extra.iter().enumerate() {
                h0 = run_res_gpu(
                    encoder,
                    &format!("deeper.enc0.{i}"),
                    blk,
                    &c_emb,
                    &h0,
                    d0,
                    h,
                    w,
                )?;
            }
        }

        let d1_buf = mk_buf("glint-d1", (d1 * h1 * w1) as usize);
        dispatch_conv(
            encoder,
            &h0,
            &pipes.dummy_storage,
            &d1_buf,
            ConvParams {
                in_c: d0,
                out_c: d1,
                in_h: h,
                in_w: w,
                out_h: h1,
                out_w: w1,
                k: 3,
                stride: 2,
                replicate_pad: 1,
                w_off: off("down1.weight")?,
                b_off: off("down1.bias")?,
                flags: 0,
            },
        );
        let mut f1 = run_res_gpu(encoder, "enc1", &weights.enc1, &c_emb, &d1_buf, d1, h1, w1)?;
        if let Some(extra) = weights.deeper.get("enc1") {
            for (i, blk) in extra.iter().enumerate() {
                f1 = run_res_gpu(
                    encoder,
                    &format!("deeper.enc1.{i}"),
                    blk,
                    &c_emb,
                    &f1,
                    d1,
                    h1,
                    w1,
                )?;
            }
        }

        let d2_buf = mk_buf("glint-d2", (d2 * h2 * w2) as usize);
        dispatch_conv(
            encoder,
            &f1,
            &pipes.dummy_storage,
            &d2_buf,
            ConvParams {
                in_c: d1,
                out_c: d2,
                in_h: h1,
                in_w: w1,
                out_h: h2,
                out_w: w2,
                k: 3,
                stride: 2,
                replicate_pad: 1,
                w_off: off("down2.weight")?,
                b_off: off("down2.bias")?,
                flags: 0,
            },
        );
        let mut f2 = run_res_gpu(encoder, "enc2", &weights.enc2, &c_emb, &d2_buf, d2, h2, w2)?;
        if let Some(extra) = weights.deeper.get("enc2") {
            for (i, blk) in extra.iter().enumerate() {
                f2 = run_res_gpu(
                    encoder,
                    &format!("deeper.enc2.{i}"),
                    blk,
                    &c_emb,
                    &f2,
                    d2,
                    h2,
                    w2,
                )?;
            }
        }

        let d3_buf = mk_buf("glint-d3", (d3 * h3 * w3) as usize);
        dispatch_conv(
            encoder,
            &f2,
            &pipes.dummy_storage,
            &d3_buf,
            ConvParams {
                in_c: d2,
                out_c: d3,
                in_h: h2,
                in_w: w2,
                out_h: h3,
                out_w: w3,
                k: 3,
                stride: 2,
                replicate_pad: 1,
                w_off: off("down3.weight")?,
                b_off: off("down3.bias")?,
                flags: 0,
            },
        );
        let mut f3 = run_res_gpu(encoder, "mid1", &weights.mid1, &c_emb, &d3_buf, d3, h3, w3)?;

        if let Some(fno) = &weights.mid_fno {
            let n3_sz = (d3 * h3 * w3) as usize;
            let f3_norm = mk_buf("glint-fno-norm", n3_sz);
            let bypass = mk_buf("glint-fno-bypass", n3_sz);
            let spec_out = mk_buf("glint-fno-spec", n3_sz);
            dispatch_gn(
                encoder,
                &f3,
                &pipes.dummy_storage,
                &f3_norm,
                GnParams {
                    channels: d3,
                    groups: fno.groups as u32,
                    hw: h3 * w3,
                    w_off: off("mid_fno.norm.weight")?,
                    b_off: off("mid_fno.norm.bias")?,
                    use_ada: 0,
                    use_silu: 0,
                    _pad: 0,
                },
            );
            dispatch_conv(
                encoder,
                &f3_norm,
                &pipes.dummy_storage,
                &bypass,
                ConvParams {
                    in_c: d3,
                    out_c: d3,
                    in_h: h3,
                    in_w: w3,
                    out_h: h3,
                    out_w: w3,
                    k: 1,
                    stride: 1,
                    replicate_pad: 0,
                    w_off: off("mid_fno.bypass.weight")?,
                    b_off: off("mid_fno.bypass.bias")?,
                    flags: 0,
                },
            );
            let wx_off = off("mid_fno.w_x")?;
            let wy_off = off("mid_fno.w_y")?;
            for axis in [0u32, 1u32] {
                let sp = SpectralParams {
                    channels: d3,
                    groups: fno.groups as u32,
                    h: h3,
                    w: w3,
                    modes: fno.modes as u32,
                    wx_off,
                    wy_off,
                    axis,
                };
                let ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("glint-spec-u"),
                    contents: bytemuck::bytes_of(&sp),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("glint-spec-bg"),
                    layout: &pipes.spectral_dct.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: ubuf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: f3_norm.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: w_slab.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: bypass.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: f3.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: spec_out.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glint-spectral-dct"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.spectral_dct);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(w3.div_ceil(16), h3.div_ceil(16), d3);
            }
            f3 = spec_out;
        }

        f3 = run_res_gpu(encoder, "mid2", &weights.mid2, &c_emb, &f3, d3, h3, w3)?;
        if let Some(extra) = weights.deeper.get("mid2") {
            for (i, blk) in extra.iter().enumerate() {
                f3 = run_res_gpu(
                    encoder,
                    &format!("deeper.mid2.{i}"),
                    blk,
                    &c_emb,
                    &f3,
                    d3,
                    h3,
                    w3,
                )?;
            }
        }

        let cat2 = mk_buf("glint-cat2", ((d3 + d2) * h2 * w2) as usize);
        dispatch_up_concat(
            encoder,
            &f3,
            &f2,
            &pipes.dummy_storage,
            &cat2,
            UpConcatParams {
                c_up: d3,
                c_skip: d2,
                in_h: h3,
                in_w: w3,
                out_h: h2,
                out_w: w2,
                mode: 0,
                c_third: 0,
            },
        );
        let up2 = mk_buf("glint-up2", (d2 * h2 * w2) as usize);
        dispatch_conv(
            encoder,
            &cat2,
            &pipes.dummy_storage,
            &up2,
            ConvParams {
                in_c: d3 + d2,
                out_c: d2,
                in_h: h2,
                in_w: w2,
                out_h: h2,
                out_w: w2,
                k: 1,
                stride: 1,
                replicate_pad: 0,
                w_off: off("up2_proj.weight")?,
                b_off: off("up2_proj.bias")?,
                flags: 0,
            },
        );
        let mut u2 = run_res_gpu(encoder, "dec2", &weights.dec2, &c_emb, &up2, d2, h2, w2)?;
        if let Some(extra) = weights.deeper.get("dec2") {
            for (i, blk) in extra.iter().enumerate() {
                u2 = run_res_gpu(
                    encoder,
                    &format!("deeper.dec2.{i}"),
                    blk,
                    &c_emb,
                    &u2,
                    d2,
                    h2,
                    w2,
                )?;
            }
        }

        let cat1 = mk_buf("glint-cat1", ((d2 + d1) * h1 * w1) as usize);
        dispatch_up_concat(
            encoder,
            &u2,
            &f1,
            &pipes.dummy_storage,
            &cat1,
            UpConcatParams {
                c_up: d2,
                c_skip: d1,
                in_h: h2,
                in_w: w2,
                out_h: h1,
                out_w: w1,
                mode: 0,
                c_third: 0,
            },
        );
        let up1 = mk_buf("glint-up1", (d1 * h1 * w1) as usize);
        dispatch_conv(
            encoder,
            &cat1,
            &pipes.dummy_storage,
            &up1,
            ConvParams {
                in_c: d2 + d1,
                out_c: d1,
                in_h: h1,
                in_w: w1,
                out_h: h1,
                out_w: w1,
                k: 1,
                stride: 1,
                replicate_pad: 0,
                w_off: off("up1_proj.weight")?,
                b_off: off("up1_proj.bias")?,
                flags: 0,
            },
        );
        let mut u1 = run_res_gpu(encoder, "dec1", &weights.dec1, &c_emb, &up1, d1, h1, w1)?;
        if let Some(extra) = weights.deeper.get("dec1") {
            for (i, blk) in extra.iter().enumerate() {
                u1 = run_res_gpu(
                    encoder,
                    &format!("deeper.dec1.{i}"),
                    blk,
                    &c_emb,
                    &u1,
                    d1,
                    h1,
                    w1,
                )?;
            }
        }

        let cat0 = mk_buf("glint-cat0", ((d1 + d0) as usize) * hw);
        dispatch_up_concat(
            encoder,
            &u1,
            &h0,
            &pipes.dummy_storage,
            &cat0,
            UpConcatParams {
                c_up: d1,
                c_skip: d0,
                in_h: h1,
                in_w: w1,
                out_h: h,
                out_w: w,
                mode: 0,
                c_third: 0,
            },
        );
        let up0 = mk_buf("glint-up0", (d0 as usize) * hw);
        dispatch_conv(
            encoder,
            &cat0,
            &pipes.dummy_storage,
            &up0,
            ConvParams {
                in_c: d1 + d0,
                out_c: d0,
                in_h: h,
                in_w: w,
                out_h: h,
                out_w: w,
                k: 1,
                stride: 1,
                replicate_pad: 0,
                w_off: off("up0_proj.weight")?,
                b_off: off("up0_proj.bias")?,
                flags: 0,
            },
        );
        let mut u0 = run_res_gpu(encoder, "dec0", &weights.dec0, &c_emb, &up0, d0, h, w)?;
        if let Some(extra) = weights.deeper.get("dec0") {
            for (i, blk) in extra.iter().enumerate() {
                u0 = run_res_gpu(
                    encoder,
                    &format!("deeper.dec0.{i}"),
                    blk,
                    &c_emb,
                    &u0,
                    d0,
                    h,
                    w,
                )?;
            }
        }

        let out_raw = mk_buf("glint-out-raw", cfg.out_channels() * hw);
        dispatch_conv(
            encoder,
            &u0,
            &pipes.dummy_storage,
            &out_raw,
            ConvParams {
                in_c: d0,
                out_c: cfg.out_channels() as u32,
                in_h: h,
                in_w: w,
                out_h: h,
                out_w: w,
                k: 3,
                stride: 1,
                replicate_pad: 1,
                w_off: off("out_proj.weight")?,
                b_off: off("out_proj.bias")?,
                flags: 0,
            },
        );
        let next_mem = mk_buf("glint-next-mem", mem_floats);
        dispatch_conv(
            encoder,
            &u0,
            &pipes.dummy_storage,
            &next_mem,
            ConvParams {
                in_c: d0,
                out_c: cfg.mem_dim as u32,
                in_h: h,
                in_w: w,
                out_h: h,
                out_w: w,
                k: 3,
                stride: 1,
                replicate_pad: 1,
                w_off: off("mem_head.weight")?,
                b_off: off("mem_head.bias")?,
                flags: 2,
            },
        );

        let raw_v = mk_buf("glint-raw-v", 3 * hw);
        dispatch_combine(
            encoder,
            &out_raw,
            &cond_buf,
            &pipes.dummy_storage,
            &raw_v,
            CombineParams {
                hw: hw as u32,
                surface_light: u32::from(cfg.surface_light),
                mode_flag: 0,
                _pad: 0,
                a: 0.0,
                b: 0.0,
                c: 0.0,
                d: 0.0,
            },
        );

        Ok((raw_v, next_mem))
    };

    let mut x_cur = mk_buf("glint-x-cur", 3 * hw);
    encoder.copy_buffer_to_buffer(&x0_buf, 0, &x_cur, 0, (3 * hw * 4) as u64);
    let mut last_mem: Option<wgpu::Buffer> = None;
    let mut nfe_count = 0u32;

    for i in 0..n_steps {
        let t0 = (i as f32) * dt;
        let t1 = ((i + 1) as f32) * dt;
        let is_last = i + 1 == n_steps;
        let (raw_v0, mem0) = eval_net_gpu(encoder, &x_cur, t0)?;
        nfe_count += 1;
        last_mem = Some(mem0);

        if is_last && (solver == "heun" || solver == "euler") {
            let x_next = mk_buf("glint-x-end", 3 * hw);
            dispatch_combine(
                encoder,
                &x0_buf,
                &raw_v0,
                &pipes.dummy_storage,
                &x_next,
                CombineParams {
                    hw: hw as u32,
                    surface_light: 0,
                    mode_flag: 2,
                    _pad: 0,
                    a: 1.0,
                    b: 1.0,
                    c: 0.0,
                    d: 0.0,
                },
            );
            x_cur = x_next;
        } else if solver == "heun" && n_steps >= 2 {
            let v0 = mk_buf("glint-v0", 3 * hw);
            dispatch_combine(
                encoder,
                &x0_buf,
                &raw_v0,
                &x_cur,
                &v0,
                CombineParams {
                    hw: hw as u32,
                    surface_light: 0,
                    mode_flag: 1,
                    _pad: 0,
                    a: 1.0 / (1.0 - t0).max(1e-5),
                    b: 0.0,
                    c: 0.0,
                    d: 0.0,
                },
            );
            let x_pred = mk_buf("glint-x-pred", 3 * hw);
            dispatch_combine(
                encoder,
                &x_cur,
                &v0,
                &pipes.dummy_storage,
                &x_pred,
                CombineParams {
                    hw: hw as u32,
                    surface_light: 0,
                    mode_flag: 2,
                    _pad: 0,
                    a: 1.0,
                    b: dt,
                    c: 0.0,
                    d: 0.0,
                },
            );
            let (raw_v1, mem1) = eval_net_gpu(encoder, &x_pred, t1)?;
            nfe_count += 1;
            last_mem = Some(mem1);
            let v1 = mk_buf("glint-v1", 3 * hw);
            dispatch_combine(
                encoder,
                &x0_buf,
                &raw_v1,
                &x_pred,
                &v1,
                CombineParams {
                    hw: hw as u32,
                    surface_light: 0,
                    mode_flag: 1,
                    _pad: 0,
                    a: 1.0 / (1.0 - t1).max(1e-5),
                    b: 0.0,
                    c: 0.0,
                    d: 0.0,
                },
            );
            let x_next = mk_buf("glint-x-next", 3 * hw);
            dispatch_combine(
                encoder,
                &x_cur,
                &v0,
                &v1,
                &x_next,
                CombineParams {
                    hw: hw as u32,
                    surface_light: 0,
                    mode_flag: 2,
                    _pad: 0,
                    a: 1.0,
                    b: 0.5 * dt,
                    c: 0.5 * dt,
                    d: 0.0,
                },
            );
            x_cur = x_next;
        } else {
            let v0 = mk_buf("glint-v0-euler", 3 * hw);
            dispatch_combine(
                encoder,
                &x0_buf,
                &raw_v0,
                &x_cur,
                &v0,
                CombineParams {
                    hw: hw as u32,
                    surface_light: 0,
                    mode_flag: 1,
                    _pad: 0,
                    a: 1.0 / (1.0 - t0).max(1e-5),
                    b: 0.0,
                    c: 0.0,
                    d: 0.0,
                },
            );
            let x_next = mk_buf("glint-x-euler", 3 * hw);
            dispatch_combine(
                encoder,
                &x_cur,
                &v0,
                &pipes.dummy_storage,
                &x_next,
                CombineParams {
                    hw: hw as u32,
                    surface_light: 0,
                    mode_flag: 2,
                    _pad: 0,
                    a: 1.0,
                    b: dt,
                    c: 0.0,
                    d: 0.0,
                },
            );
            x_cur = x_next;
        }
    }

    // 5. Decode x_cur directly into Zero-Copy out_hdr wgpu::TextureView (preserving alpha).
    {
        let dp = DecodeParams {
            w,
            h,
            _pad0: 0,
            _pad1: 0,
        };
        let ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-dec-u"),
            contents: bytemuck::bytes_of(&dp),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-dec-bg"),
            layout: &pipes.decode_to_hdr.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_cur.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(frame.base_radiance),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(out_hdr),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-decode-to-hdr"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipes.decode_to_hdr);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    if let Some(mem) = last_mem {
        *prev_mem_gpu = Some((w, h, mem));
    }

    Ok(OpticalFrameStats {
        nfe: nfe_count,
        used_gpu: true,
        zero_model_passthrough: false,
        pcg_iters: 0,
        observed_pixels_locked: 0,
    })
}
