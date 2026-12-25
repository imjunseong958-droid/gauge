//! GPU Metric-Nyquist Orthogonal Projector (`ewa_woodbury.wgsl`), Zero-Sync Dual Woodbury PCG,
//! Noise Shaping / Lagrangian Noise Transport, 1-Step Gauss-Newton Observation Retraction,
//! and Zero-Copy Tier-2 Adelic / Radiometric Runtime Guard.

use super::cond::GpuFrameCond;
use super::{dispatch_combine, dispatch_mask_trust, dispatch_warp, mk_buf, u32_bytes, GpuCtx};
use crate::flow::NormalRng;
use crate::generated::GlintConfig;
use wgpu::util::DeviceExt;

/// Precomputed per-anchor observation weights `(m_sqrt, jac_u, g_term, s_diag)` on GPU.
pub(crate) struct GpuObsWeights {
    pub m_sqrt: wgpu::Buffer,
    pub jac_u: wgpu::Buffer,
    pub g_term: wgpu::Buffer,
    pub s_diag: wgpu::Buffer,
    pub l_obs_low: wgpu::Buffer,
}

pub(crate) fn dispatch_ewa(
    ctx: &mut GpuCtx<'_>,
    src: &wgpu::Buffer,
    ewa_w: &wgpu::Buffer,
    aux_diag: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    spec: (u32, u32, u32, u32, u32), // (w, h, channels, radius, mode)
) {
    let (w, h, channels, radius, mode) = spec;
    let dev = ctx.gpu.device();
    let ubuf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-ewa-u"),
        contents: &u32_bytes(&[w, h, channels, radius, mode, 0, 0, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-ewa-bg"),
        layout: &ctx.pipes.ewa_woodbury.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: src.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: ewa_w.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: aux_diag.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: dst.as_entire_binding(),
            },
        ],
    });
    let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("glint-ewa-step"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipes.ewa_woodbury);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
}

/// Build `(m_sqrt, jac_u, g_term, s_diag, l_obs_low)` on GPU at anchor state `u_state`.
pub(crate) fn build_obs_weights_gpu(
    ctx: &mut GpuCtx<'_>,
    cfg: &GlintConfig,
    fc: &GpuFrameCond,
    u_state: &wgpu::Buffer,
    retract_only: bool,
) -> GpuObsWeights {
    let dev = ctx.gpu.device();
    let n_bytes = (3 * fc.hw * 4) as u64;
    let radius = cfg.ewa_radius.clamp(1, 4) as u32;

    let l_lin = mk_buf(dev, "glint-l-lin", n_bytes);
    let l_obs_low = mk_buf(dev, "glint-l-obs", n_bytes);
    if (cfg.linear_hdr_tangent && cfg.fisher_exposure_norm)
        || (fc.has_footage && fc.has_sub_nyquist)
    {
        dispatch_combine(
            ctx,
            (u_state, ctx.dummy, ctx.dummy),
            &l_lin,
            (fc.hw as u32, 0, 9),
            (0.0, 0.0, 0.0),
        );
        if fc.has_sub_nyquist {
            dispatch_ewa(
                ctx,
                &l_lin,
                &fc.ewa_w_buf,
                ctx.dummy,
                &l_obs_low,
                (fc.w, fc.h, 3, radius, 0),
            );
        } else {
            ctx.enc
                .copy_buffer_to_buffer(&l_lin, 0, &l_obs_low, 0, n_bytes);
        }
    }

    let m_sqrt = mk_buf(dev, "glint-m-sqrt", n_bytes);
    let jac_u = mk_buf(dev, "glint-jac-u", n_bytes);
    let g_term = mk_buf(dev, "glint-g-term", n_bytes);
    let ow_flags = u32::from(cfg.linear_hdr_tangent)
        | (u32::from(cfg.fisher_exposure_norm) << 1)
        | (u32::from(retract_only) << 2);
    let ow_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-ow-u"),
        contents: &u32_bytes(&[fc.hw as u32, ow_flags, 0, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let ow_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-ow-bg"),
        layout: &ctx.pipes.compute_obs_weights.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ow_u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: u_state.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: l_obs_low.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: fc.gate_pack_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: fc.gate_flags_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: m_sqrt.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: jac_u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: g_term.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-obs-weights"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.compute_obs_weights);
        pass.set_bind_group(0, &ow_bg, &[]);
        pass.dispatch_workgroups((3 * fc.hw as u32).div_ceil(256), 1, 1);
    }

    let s_diag = mk_buf(dev, "glint-s-diag", n_bytes);
    if fc.has_sub_nyquist {
        dispatch_ewa(
            ctx,
            &jac_u,
            &fc.ewa_w_buf,
            &m_sqrt,
            &s_diag,
            (fc.w, fc.h, 3, radius, 3),
        );
    }

    GpuObsWeights {
        m_sqrt,
        jac_u,
        g_term,
        s_diag,
        l_obs_low,
    }
}

fn dispatch_apply_a(
    ctx: &mut GpuCtx<'_>,
    fc: &GpuFrameCond,
    ow: &GpuObsWeights,
    radius: u32,
    v_in: &wgpu::Buffer,
    scratch: (&wgpu::Buffer, &wgpu::Buffer),
    out: &wgpu::Buffer,
) {
    let (tmp_vu, tmp_filt) = scratch;
    dispatch_ewa(
        ctx,
        v_in,
        ctx.dummy,
        &ow.jac_u,
        tmp_vu,
        (fc.w, fc.h, 3, radius, 5),
    );
    if fc.has_sub_nyquist {
        dispatch_ewa(
            ctx,
            tmp_vu,
            &fc.ewa_w_buf,
            ctx.dummy,
            tmp_filt,
            (fc.w, fc.h, 3, radius, 0),
        );
        dispatch_ewa(
            ctx,
            tmp_filt,
            ctx.dummy,
            &ow.m_sqrt,
            out,
            (fc.w, fc.h, 3, radius, 5),
        );
    } else {
        dispatch_ewa(
            ctx,
            tmp_vu,
            ctx.dummy,
            &ow.m_sqrt,
            out,
            (fc.w, fc.h, 3, radius, 5),
        );
    }
}

fn dispatch_apply_at(
    ctx: &mut GpuCtx<'_>,
    fc: &GpuFrameCond,
    ow: &GpuObsWeights,
    radius: u32,
    z_in: &wgpu::Buffer,
    scratch: (&wgpu::Buffer, &wgpu::Buffer),
    out: &wgpu::Buffer,
) {
    let (tmp_wz, tmp_adj) = scratch;
    dispatch_ewa(
        ctx,
        z_in,
        ctx.dummy,
        &ow.m_sqrt,
        tmp_wz,
        (fc.w, fc.h, 3, radius, 5),
    );
    if fc.has_sub_nyquist {
        dispatch_ewa(
            ctx,
            tmp_wz,
            &fc.ewa_w_buf,
            ctx.dummy,
            tmp_adj,
            (fc.w, fc.h, 3, radius, 1),
        );
        dispatch_ewa(
            ctx,
            tmp_adj,
            ctx.dummy,
            &ow.jac_u,
            out,
            (fc.w, fc.h, 3, radius, 5),
        );
    } else {
        dispatch_ewa(
            ctx,
            tmp_wz,
            ctx.dummy,
            &ow.jac_u,
            out,
            (fc.w, fc.h, 3, radius, 5),
        );
    }
}

fn dispatch_pcg_dot(
    ctx: &mut GpuCtx<'_>,
    dims: (u32, u32, u32, u32, f32), // (n, num_wg, op_mode, slot, tol2)
    pair: (&wgpu::Buffer, &wgpu::Buffer),
    partial: &wgpu::Buffer,
    scalars: &wgpu::Buffer,
) {
    let (n, num_wg, op_mode, slot, tol2) = dims;
    let (a, b) = pair;
    let dev = ctx.gpu.device();
    let u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-pcg-u"),
        contents: &u32_bytes(&[n, num_wg, op_mode, slot, tol2.to_bits(), 0, 0, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg1 = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-pcg-dot-bg"),
        layout: &ctx.pipes.pcg_dot_partial.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u.as_entire_binding(),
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
                resource: partial.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-pcg-dot"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.pcg_dot_partial);
        pass.set_bind_group(0, &bg1, &[]);
        pass.dispatch_workgroups(num_wg, 1, 1);
    }

    let bg2 = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-pcg-fin-bg"),
        layout: &ctx.pipes.pcg_dot_finalize.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: partial.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: scalars.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-pcg-fin"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.pcg_dot_finalize);
        pass.set_bind_group(0, &bg2, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

fn dispatch_pcg_vec(
    ctx: &mut GpuCtx<'_>,
    n: u32,
    op_mode: u32,
    scalars: &wgpu::Buffer,
    inputs: (&wgpu::Buffer, &wgpu::Buffer),
    ios: (&wgpu::Buffer, &wgpu::Buffer),
) {
    let dev = ctx.gpu.device();
    let u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-pcg-vu"),
        contents: &u32_bytes(&[n, 0, op_mode, 0, 0, 0, 0, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-pcg-vbg"),
        layout: &ctx.pipes.pcg_vec_update.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: scalars.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: inputs.0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: inputs.1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: ios.0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: ios.1.as_entire_binding(),
            },
        ],
    });
    let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("glint-pcg-vec"),
        timestamp_writes: None,
    });
    pass.set_pipeline(&ctx.pipes.pcg_vec_update);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(n.div_ceil(256), 1, 1);
}

/// Zero-sync GPU Jacobi-PCG solving `(I + A A^T) z = rhs`.
pub(crate) fn solve_s_inv_gpu(
    ctx: &mut GpuCtx<'_>,
    fc: &GpuFrameCond,
    ow: &GpuObsWeights,
    radius: u32,
    rhs: &wgpu::Buffer,
    cg_iters: usize,
) -> (wgpu::Buffer, u32) {
    let dev = ctx.gpu.device();
    let n = (3 * fc.hw) as u32;
    let n_bytes = (n as u64) * 4;
    if !fc.has_sub_nyquist {
        let out = mk_buf(dev, "glint-sinv-diag", n_bytes);
        dispatch_ewa(
            ctx,
            rhs,
            ctx.dummy,
            &ow.g_term,
            &out,
            (fc.w, fc.h, 3, radius, 2),
        );
        return (out, 0);
    }

    let iters = cg_iters.max(160);
    let num_wg = n.div_ceil(256).max(1);
    let tol2 = 1e-14f32;

    let x_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-pcg-x"),
        contents: &vec![0u8; n_bytes as usize],
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
    });
    let r_buf = mk_buf(dev, "glint-pcg-r", n_bytes);
    ctx.enc.copy_buffer_to_buffer(rhs, 0, &r_buf, 0, n_bytes);
    let z_buf = mk_buf(dev, "glint-pcg-z", n_bytes);
    let p_buf = mk_buf(dev, "glint-pcg-p", n_bytes);
    let ap_buf = mk_buf(dev, "glint-pcg-ap", n_bytes);
    let tmp1 = mk_buf(dev, "glint-pcg-t1", n_bytes);
    let tmp2 = mk_buf(dev, "glint-pcg-t2", n_bytes);
    let tmp3 = mk_buf(dev, "glint-pcg-t3", n_bytes);
    let tmp4 = mk_buf(dev, "glint-pcg-t4", n_bytes);
    let partial = mk_buf(dev, "glint-pcg-part", (num_wg as u64) * 4);
    let dummy_rw = mk_buf(dev, "glint-pcg-dummy-rw", 16);
    let scalars = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-pcg-scalars"),
        contents: &[0u8; 32],
        usage: wgpu::BufferUsages::STORAGE,
    });

    dispatch_pcg_vec(
        ctx,
        n,
        0,
        &scalars,
        (&r_buf, &ow.s_diag),
        (&z_buf, &dummy_rw),
    );
    ctx.enc.copy_buffer_to_buffer(&z_buf, 0, &p_buf, 0, n_bytes);
    dispatch_pcg_dot(
        ctx,
        (n, num_wg, 1, 0, tol2),
        (&r_buf, &r_buf),
        &partial,
        &scalars,
    );
    dispatch_pcg_dot(
        ctx,
        (n, num_wg, 0, 2, tol2),
        (&r_buf, &z_buf),
        &partial,
        &scalars,
    );

    for it in 0..iters {
        dispatch_apply_at(ctx, fc, ow, radius, &p_buf, (&tmp1, &tmp2), &tmp3);
        dispatch_apply_a(ctx, fc, ow, radius, &tmp3, (&tmp1, &tmp2), &tmp4);
        dispatch_ewa(
            ctx,
            &p_buf,
            ctx.dummy,
            &tmp4,
            &ap_buf,
            (fc.w, fc.h, 3, radius, 6),
        );

        dispatch_pcg_dot(
            ctx,
            (n, num_wg, 2, 3, tol2),
            (&p_buf, &ap_buf),
            &partial,
            &scalars,
        );
        dispatch_pcg_vec(ctx, n, 1, &scalars, (&p_buf, &ap_buf), (&x_buf, &r_buf));
        if it + 1 == iters {
            break;
        }
        dispatch_pcg_dot(
            ctx,
            (n, num_wg, 0, 1, tol2),
            (&r_buf, &r_buf),
            &partial,
            &scalars,
        );
        dispatch_pcg_vec(
            ctx,
            n,
            0,
            &scalars,
            (&r_buf, &ow.s_diag),
            (&z_buf, &dummy_rw),
        );
        dispatch_pcg_dot(
            ctx,
            (n, num_wg, 3, 4, tol2),
            (&r_buf, &z_buf),
            &partial,
            &scalars,
        );
        dispatch_pcg_vec(
            ctx,
            n,
            2,
            &scalars,
            (&z_buf, ctx.dummy),
            (&p_buf, &dummy_rw),
        );
    }

    (x_buf, iters as u32)
}

/// Project velocity `v_in` (`[3*HW]`) via Metric-Nyquist orthogonal projector `Pi(v)` on GPU.
pub(crate) fn project_velocity_gpu(
    ctx: &mut GpuCtx<'_>,
    cfg: &GlintConfig,
    fc: &GpuFrameCond,
    ow: &GpuObsWeights,
    v_in: &wgpu::Buffer,
) -> (wgpu::Buffer, u32) {
    let dev = ctx.gpu.device();
    let n = (3 * fc.hw) as u32;
    let n_bytes = (n as u64) * 4;
    let radius = cfg.ewa_radius.clamp(1, 4) as u32;

    let b_vec = mk_buf(dev, "glint-proj-b", n_bytes);
    dispatch_mask_trust(
        ctx,
        (v_in, ctx.dummy, &fc.gate_flags_buf),
        &b_vec,
        (fc.hw as u32, n, 0, false),
        (1.0, 1.0),
    );

    if !fc.has_sub_nyquist {
        let diag_out = mk_buf(dev, "glint-proj-diag", n_bytes);
        dispatch_ewa(
            ctx,
            &b_vec,
            ctx.dummy,
            &ow.g_term,
            &diag_out,
            (fc.w, fc.h, 3, radius, 2),
        );
        let masked = mk_buf(dev, "glint-proj-out", n_bytes);
        dispatch_mask_trust(
            ctx,
            (&diag_out, ctx.dummy, &fc.gate_flags_buf),
            &masked,
            (fc.hw as u32, n, 0, false),
            (1.0, 1.0),
        );
        return (masked, 0);
    }

    let tmp1 = mk_buf(dev, "glint-proj-t1", n_bytes);
    let tmp2 = mk_buf(dev, "glint-proj-t2", n_bytes);
    let ab = mk_buf(dev, "glint-proj-ab", n_bytes);
    dispatch_apply_a(ctx, fc, ow, radius, &b_vec, (&tmp1, &tmp2), &ab);
    let (z, iters) = solve_s_inv_gpu(ctx, fc, ow, radius, &ab, cfg.proj_cg_iters);
    let atz = mk_buf(dev, "glint-proj-atz", n_bytes);
    dispatch_apply_at(ctx, fc, ow, radius, &z, (&tmp1, &tmp2), &atz);
    let raw_proj = mk_buf(dev, "glint-proj-sub", n_bytes);
    dispatch_ewa(
        ctx,
        &b_vec,
        ctx.dummy,
        &atz,
        &raw_proj,
        (fc.w, fc.h, 3, radius, 7),
    );
    let out = mk_buf(dev, "glint-proj-out", n_bytes);
    dispatch_mask_trust(
        ctx,
        (&raw_proj, ctx.dummy, &fc.gate_flags_buf),
        &out,
        (fc.hw as u32, n, 0, false),
        (1.0, 1.0),
    );
    (out, iters)
}

/// Generate / Lagrangian-warp unit noise and shape/project into `eps0` (`[3*HW]`) on GPU.
pub(crate) fn shape_or_sample_noise_gpu(
    ctx: &mut GpuCtx<'_>,
    cfg: &GlintConfig,
    fc: &GpuFrameCond,
    ow: &GpuObsWeights,
    fixed_noise: Option<&[f32]>,
    frame_seed: u64,
    prev_state: (&mut Option<(u32, u32, wgpu::Buffer)>, Option<&wgpu::Buffer>),
) -> (wgpu::Buffer, u32) {
    let (prev_noise_gpu, prev_guard_gpu) = prev_state;
    let dev = ctx.gpu.device();
    let n = 3 * fc.hw;
    let n_bytes = (n * 4) as u64;
    let radius = cfg.ewa_radius.clamp(1, 4) as u32;

    let mut rng = NormalRng::new(frame_seed);
    let raw_eta1 = if let Some(fn_slice) = fixed_noise.filter(|s| s.len() == n) {
        let bytes = u32_bytes(&fn_slice.iter().map(|&v| v.to_bits()).collect::<Vec<_>>());
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-fixed-eta1"),
            contents: &bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    } else {
        let fresh_host = rng.fill_normal(n);
        let bytes = u32_bytes(&fresh_host.iter().map(|&v| v.to_bits()).collect::<Vec<_>>());
        let fresh_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-fresh-eta1"),
            contents: &bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        if let Some((pw, ph, prev_buf)) = prev_noise_gpu.as_ref()
            && *pw == fc.w
            && *ph == fc.h
        {
            let warped = mk_buf(dev, "glint-warped-eta1", n_bytes);
            dispatch_warp(
                ctx,
                (prev_buf, &fresh_buf, &fc.motion_buf, &fc.disocc_buf),
                &warped,
                (fc.w, fc.h, 3),
                (fc.has_motion, fc.has_disocc, true),
            );
            if let Some(gbuf) = prev_guard_gpu {
                let guarded = mk_buf(dev, "glint-guarded-eta1", n_bytes);
                dispatch_mask_trust(
                    ctx,
                    (&warped, &fresh_buf, gbuf),
                    &guarded,
                    (fc.hw as u32, n as u32, 4, false),
                    (1.0, 1.0),
                );
                guarded
            } else {
                warped
            }
        } else {
            fresh_buf
        }
    };

    let saved = mk_buf(dev, "glint-prev-noise", n_bytes);
    ctx.enc
        .copy_buffer_to_buffer(&raw_eta1, 0, &saved, 0, n_bytes);
    *prev_noise_gpu = Some((fc.w, fc.h, saved));

    let eta1_u = mk_buf(dev, "glint-eta1-u", n_bytes);
    dispatch_mask_trust(
        ctx,
        (&raw_eta1, ctx.dummy, &fc.gate_flags_buf),
        &eta1_u,
        (fc.hw as u32, n as u32, 0, false),
        (1.0, 1.0),
    );

    if cfg.projects_once() {
        let seen = mk_buf(dev, "glint-noise-seen", n_bytes);
        if fc.has_sub_nyquist {
            dispatch_ewa(
                ctx,
                &eta1_u,
                &fc.ewa_w_buf,
                ctx.dummy,
                &seen,
                (fc.w, fc.h, 3, radius, 0),
            );
        } else {
            ctx.enc.copy_buffer_to_buffer(&eta1_u, 0, &seen, 0, n_bytes);
        }
        let shaped = mk_buf(dev, "glint-noise-shaped", n_bytes);
        dispatch_ewa(
            ctx,
            &eta1_u,
            &seen,
            &ow.g_term,
            &shaped,
            (fc.w, fc.h, 3, radius, 4),
        );
        let out = mk_buf(dev, "glint-eps0", n_bytes);
        dispatch_mask_trust(
            ctx,
            (&shaped, ctx.dummy, &fc.gate_flags_buf),
            &out,
            (fc.hw as u32, n as u32, 0, false),
            (1.0, 1.0),
        );
        return (out, 0);
    }

    let eta2_host = rng.fill_normal(n);
    let eta2_bytes = u32_bytes(&eta2_host.iter().map(|&v| v.to_bits()).collect::<Vec<_>>());
    let eta2_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-eta2"),
        contents: &eta2_bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    let tmp1 = mk_buf(dev, "glint-ns-t1", n_bytes);
    let tmp2 = mk_buf(dev, "glint-ns-t2", n_bytes);
    let a_eta1 = mk_buf(dev, "glint-ns-ae1", n_bytes);
    dispatch_apply_a(ctx, fc, ow, radius, &eta1_u, (&tmp1, &tmp2), &a_eta1);
    let rhs = mk_buf(dev, "glint-ns-rhs", n_bytes);
    dispatch_ewa(
        ctx,
        &a_eta1,
        ctx.dummy,
        &eta2_buf,
        &rhs,
        (fc.w, fc.h, 3, radius, 7),
    );
    let (z, iters) = solve_s_inv_gpu(ctx, fc, ow, radius, &rhs, cfg.proj_cg_iters);
    let atz = mk_buf(dev, "glint-ns-atz", n_bytes);
    dispatch_apply_at(ctx, fc, ow, radius, &z, (&tmp1, &tmp2), &atz);
    let raw_eps = mk_buf(dev, "glint-ns-sub", n_bytes);
    dispatch_ewa(
        ctx,
        &eta1_u,
        ctx.dummy,
        &atz,
        &raw_eps,
        (fc.w, fc.h, 3, radius, 7),
    );
    let out = mk_buf(dev, "glint-eps0", n_bytes);
    dispatch_mask_trust(
        ctx,
        (&raw_eps, ctx.dummy, &fc.gate_flags_buf),
        &out,
        (fc.hw as u32, n as u32, 0, false),
        (1.0, 1.0),
    );
    (out, iters)
}

/// 1-step (or `steps`) Gauss-Newton retraction onto linear-HDR observation manifold `L_G phi^{-1}(u) = y_obs`.
pub(crate) fn retract_to_observation_manifold_gpu(
    ctx: &mut GpuCtx<'_>,
    cfg: &GlintConfig,
    fc: &GpuFrameCond,
    u_cur: &wgpu::Buffer,
    steps: usize,
) -> (wgpu::Buffer, u32) {
    let dev = ctx.gpu.device();
    let n_bytes = (3 * fc.hw * 4) as u64;
    let radius = cfg.ewa_radius.clamp(1, 4) as u32;
    let mut u = mk_buf(dev, "glint-gn-u", n_bytes);
    ctx.enc.copy_buffer_to_buffer(u_cur, 0, &u, 0, n_bytes);
    if steps == 0 || !fc.has_footage || !fc.has_sub_nyquist {
        return (u, 0);
    }

    let mut total_iters = 0u32;
    let l_cur = mk_buf(dev, "glint-gn-lcur", n_bytes);
    let l_cur_low = mk_buf(dev, "glint-gn-lcur-low", n_bytes);
    let diff = mk_buf(dev, "glint-gn-diff", n_bytes);
    let res = mk_buf(dev, "glint-gn-res", n_bytes);
    let tmp1 = mk_buf(dev, "glint-gn-t1", n_bytes);
    let tmp2 = mk_buf(dev, "glint-gn-t2", n_bytes);
    let atz = mk_buf(dev, "glint-gn-atz", n_bytes);

    for _ in 0..steps {
        let ow = build_obs_weights_gpu(ctx, cfg, fc, &u, true);
        dispatch_combine(
            ctx,
            (&u, ctx.dummy, ctx.dummy),
            &l_cur,
            (fc.hw as u32, 0, 6),
            (0.0, 0.0, 0.0),
        );
        dispatch_ewa(
            ctx,
            &l_cur,
            &fc.ewa_w_buf,
            ctx.dummy,
            &l_cur_low,
            (fc.w, fc.h, 3, radius, 0),
        );
        dispatch_ewa(
            ctx,
            &l_cur_low,
            ctx.dummy,
            &fc.y_obs_low_buf,
            &diff,
            (fc.w, fc.h, 3, radius, 7),
        );
        dispatch_ewa(
            ctx,
            &diff,
            ctx.dummy,
            &ow.m_sqrt,
            &res,
            (fc.w, fc.h, 3, radius, 5),
        );
        let (z, iters) = solve_s_inv_gpu(ctx, fc, &ow, radius, &res, cfg.proj_cg_iters);
        total_iters += iters;
        dispatch_apply_at(ctx, fc, &ow, radius, &z, (&tmp1, &tmp2), &atz);
        let u_next = mk_buf(dev, "glint-gn-unext", n_bytes);
        dispatch_combine(
            ctx,
            (&u, &atz, ctx.dummy),
            &u_next,
            (fc.hw as u32, 0, 7),
            (-1.0, 0.0, 0.0),
        );
        u = u_next;
    }

    (u, total_iters)
}

/// Dispatch Zero-Copy GPU Tier-2 Adelic / Radiometric Guard (Spec E) + HDR decode + mem guard.
pub(crate) fn dispatch_adelic_guard_and_decode(
    ctx: &mut GpuCtx<'_>,
    cfg: &GlintConfig,
    fc: &GpuFrameCond,
    ow_x0: &GpuObsWeights,
    x_final: &wgpu::Buffer,
    views: (&wgpu::TextureView, &wgpu::TextureView),
    mem_state: (bool, Option<&wgpu::Buffer>, usize),
) -> (Option<wgpu::Buffer>, wgpu::Buffer) {
    let (base_radiance, out_hdr) = views;
    let (force_passthrough, mem_buf_opt, mem_len) = mem_state;
    let dev = ctx.gpu.device();
    let n = (3 * fc.hw) as u32;
    let n_bytes = (n as u64) * 4;
    let num_wg = n.div_ceil(256).max(1);
    let radius = cfg.ewa_radius.clamp(1, 4) as u32;

    let guard_out = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-guard-out"),
        contents: &u32_bytes(&[0, 0, 0, 0]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });

    if !force_passthrough {
        let has_obs_check = fc.has_footage && fc.has_sub_nyquist;
        let l_out_low = mk_buf(
            dev,
            "glint-g-lout-low",
            if has_obs_check { n_bytes } else { 16 },
        );
        if has_obs_check {
            let l_out = mk_buf(dev, "glint-g-lout", n_bytes);
            dispatch_combine(
                ctx,
                (x_final, ctx.dummy, ctx.dummy),
                &l_out,
                (fc.hw as u32, 0, 10),
                (0.0, 0.0, 0.0),
            );
            dispatch_ewa(
                ctx,
                &l_out,
                &fc.ewa_w_buf,
                ctx.dummy,
                &l_out_low,
                (fc.w, fc.h, 3, radius, 0),
            );
        }

        let partial = mk_buf(dev, "glint-guard-partial", (num_wg as u64) * 7 * 4);
        let gu = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-guard-u"),
            contents: &u32_bytes(&[fc.hw as u32, num_wg, u32::from(has_obs_check), 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg_r = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-guard-rbg"),
            layout: &ctx.pipes.adelic_guard_reduce.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gu.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: x_final.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: fc.l_init_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: fc.gate_flags_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: l_out_low.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: fc.y_obs_low_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: ow_x0.l_obs_low.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: partial.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glint-guard-reduce"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ctx.pipes.adelic_guard_reduce);
            pass.set_bind_group(0, &bg_r, &[]);
            pass.dispatch_workgroups(num_wg, 1, 1);
        }

        let bg_f = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-guard-fbg"),
            layout: &ctx.pipes.adelic_guard_finalize.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: gu.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: partial.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: guard_out.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glint-guard-fin"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ctx.pipes.adelic_guard_finalize);
            pass.set_bind_group(0, &bg_f, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    }

    let dec_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-dec-u"),
        contents: &u32_bytes(&[fc.w, fc.h, u32::from(force_passthrough), 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let dec_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-dec-bg"),
        layout: &ctx.pipes.decode_hdr.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: dec_u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: x_final.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: fc.l_init_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: fc.gate_flags_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: guard_out.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(base_radiance),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(out_hdr),
            },
        ],
    });
    {
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-decode-hdr"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.decode_hdr);
        pass.set_bind_group(0, &dec_bg, &[]);
        pass.dispatch_workgroups(fc.w.div_ceil(16), fc.h.div_ceil(16), 1);
    }

    let guarded_mem = mem_buf_opt.map(|m| {
        let guarded_mem = mk_buf(dev, "glint-guarded-mem", (mem_len * 4) as u64);
        dispatch_mask_trust(
            ctx,
            (m, ctx.dummy, &guard_out),
            &guarded_mem,
            (fc.hw as u32, mem_len as u32, 3, false),
            (1.0, 1.0),
        );
        guarded_mem
    });
    (guarded_mem, guard_out)
}
