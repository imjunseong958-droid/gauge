//! Full 35-channel GPU conditioning packer, `SurfaceAovsOnGpu` band unpacker, 9x9
//! `light_that_came`, Metric-Nyquist gate builder, Strang-Fix EWA weights, and base fusion.

use super::nyquist::dispatch_ewa;
use super::{dispatch_combine, mk_buf, u32_bytes, GpuCtx};
use crate::generated::GLINT_COND_PHYS_CHANNELS;
use crate::weights::GlintWeights;
use gauge_gpu::optical::{OpticalFrameGpuInputs, OpticalSessionSpec};
use wgpu::util::DeviceExt;

/// Prepared per-frame GPU conditioning, Metric-Nyquist gate, and observation buffers.
pub(crate) struct GpuFrameCond {
    pub w: u32,
    pub h: u32,
    pub hw: usize,
    pub l_init_buf: wgpu::Buffer,
    pub x0_buf: wgpu::Buffer,
    pub cond_buf: wgpu::Buffer,
    pub motion_buf: wgpu::Buffer,
    pub disocc_buf: wgpu::Buffer,
    pub canon_xyz_buf: wgpu::Buffer,
    pub entity_id_buf: wgpu::Buffer,
    pub gate_pack_buf: wgpu::Buffer,
    pub gate_flags_buf: wgpu::Buffer,
    pub gate_stats_buf: wgpu::Buffer,
    pub ewa_w_buf: wgpu::Buffer,
    pub y_obs_low_buf: wgpu::Buffer,
    pub has_sub_nyquist: bool,
    pub has_footage: bool,
    pub has_depth: bool,
    pub has_motion: bool,
    pub has_disocc: bool,
    pub has_canon: bool,
    pub has_entity_id: bool,
}

/// Pack all 35 conditioning channels, unpack `SurfaceAovsOnGpu` bands, build Metric-Nyquist gates,
/// compute Strang-Fix EWA weights, and fuse `L_init` + `x0` + `nothing` 100% on GPU.
pub(crate) fn pack_frame_conditioning_gpu(
    ctx: &mut GpuCtx<'_>,
    weights: &GlintWeights,
    spec: &OpticalSessionSpec,
    frame: &OpticalFrameGpuInputs<'_>,
) -> GpuFrameCond {
    let dev = ctx.gpu.device();
    let (w, h) = (frame.width, frame.height);
    let hw = (w as usize) * (h as usize);
    let cfg = &weights.cfg;
    let dummy_tex = &ctx.pipes.dummy_tex_view;

    let has_idiff = frame.indirect_diffuse.is_some();
    let has_ispec = frame.indirect_specular.is_some();
    let has_ivol = frame.volume_radiance.is_some();
    let has_isss = frame.sss_radiance.is_some();
    let has_indirect = has_idiff || has_ispec || has_ivol || has_isss;
    let has_albedo = frame.albedo.is_some();
    let has_pbr = frame.pbr.is_some();
    let has_surf = frame.surface_aovs.is_some();
    let has_depth = frame.depth.is_some() || has_surf;
    let has_motion = frame.motion_bwd.is_some() || has_surf;
    let has_disocc = !frame.is_cut_or_seek && frame.disocclusion.is_some();
    let has_footage = frame.footage_rgb.is_some();
    let has_falpha = frame.footage_alpha.is_some();
    let has_prec = frame.precision.is_some();
    let has_aniso = frame.anisotropy.is_some();
    let has_canon = frame.canonical_xyz.is_some() || has_surf;
    let has_entity_slice = frame.entity_id.is_some_and(|s| s.len() == hw);
    let has_entity_id = has_entity_slice || has_surf || frame.ids.is_some();
    let has_sub_nyquist = (spec.use_metric_nyquist_gating && has_prec && has_aniso)
        || cfg.physics_anchor_weight > 0.0;

    let cand_buf = mk_buf(dev, "glint-cand", (3 * hw * 4) as u64);
    let ind_delta_buf = mk_buf(dev, "glint-ind-delta", (3 * hw * 4) as u64);
    let sent_buf = mk_buf(dev, "glint-sent", (3 * hw * 4) as u64);
    let cond_buf = mk_buf(
        dev,
        "glint-cond",
        (GLINT_COND_PHYS_CHANNELS * hw * 4) as u64,
    );

    let rad_flags = u32::from(frame.base_is_beauty)
        | (u32::from(has_idiff) << 1)
        | (u32::from(has_ispec) << 2)
        | (u32::from(has_ivol) << 3)
        | (u32::from(has_isss) << 4)
        | (u32::from(has_albedo) << 5)
        | (u32::from(has_pbr) << 6);
    let rad_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-rad-u"),
        contents: &u32_bytes(&[w, h, rad_flags, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let rad_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-rad-bg"),
        layout: &ctx.pipes.pack_radiance.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: rad_u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(frame.base_radiance),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(
                    frame.indirect_diffuse.unwrap_or(dummy_tex),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(
                    frame.indirect_specular.unwrap_or(dummy_tex),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(
                    frame.volume_radiance.unwrap_or(dummy_tex),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(
                    frame.sss_radiance.unwrap_or(dummy_tex),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(frame.albedo.unwrap_or(dummy_tex)),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(frame.pbr.unwrap_or(dummy_tex)),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: cand_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: ind_delta_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: sent_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: cond_buf.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-pack-rad"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.pack_radiance);
        pass.set_bind_group(0, &rad_bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    if has_idiff || has_isss {
        let lcp_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-lc-u"),
            contents: &u32_bytes(&[w, h, 0, 0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lc_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-lc-bg"),
            layout: &ctx.pipes.light_came.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lcp_u.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sent_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cond_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-light-came"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.light_came);
        pass.set_bind_group(0, &lc_bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    let depth_buf = mk_buf(dev, "glint-depth", (hw * 4) as u64);
    let motion_buf = mk_buf(dev, "glint-motion", (2 * hw * 4) as u64);
    let disocc_buf = mk_buf(dev, "glint-disocc", (hw * 4) as u64);
    let obs_pack_buf = mk_buf(dev, "glint-obs-pack", (8 * hw * 4) as u64);
    let canon_xyz_buf = mk_buf(dev, "glint-canon-xyz", (3 * hw * 4) as u64);
    let entity_id_buf = if let Some(ids) = frame.entity_id.filter(|s| s.len() == hw) {
        dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-entity-id"),
            contents: &u32_bytes(ids),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        })
    } else {
        mk_buf(dev, "glint-entity-id", (hw * 4) as u64)
    };

    if let Some(aovs) = frame.surface_aovs {
        for bi in 0..aovs.band_count() {
            if let Some((y0, rows, band_buf)) = aovs.band(bi)
                && rows > 0
            {
                let sbp_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("glint-sb-u"),
                    contents: &u32_bytes(&[w, h, y0, rows]),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let sb_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("glint-sb-bg"),
                    layout: &ctx.pipes.unpack_surface_band.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: sbp_u.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: band_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: depth_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: cond_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: motion_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: canon_xyz_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: entity_id_buf.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("glint-unpack-surf"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&ctx.pipes.unpack_surface_band);
                pass.set_bind_group(0, &sb_bg, &[]);
                pass.dispatch_workgroups(w.div_ceil(16), rows.div_ceil(16), 1);
            }
        }
    }

    let go_flags = u32::from(frame.depth.is_some())
        | (u32::from(frame.normals.is_some()) << 1)
        | (u32::from(frame.motion_bwd.is_some()) << 2)
        | (u32::from(has_disocc) << 3)
        | (u32::from(has_footage) << 4)
        | (u32::from(has_falpha) << 5)
        | (u32::from(has_prec) << 6)
        | (u32::from(has_aniso) << 7)
        | (u32::from(frame.canonical_xyz.is_some()) << 8)
        | (u32::from(frame.ids.is_some()) << 9)
        | (u32::from(has_surf) << 10)
        | (u32::from(has_entity_slice) << 11);
    let go_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-go-u"),
        contents: &u32_bytes(&[w, h, go_flags, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let go_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-go-bg"),
        layout: &ctx.pipes.pack_geom_obs.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: go_u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(frame.depth.unwrap_or(dummy_tex)),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(frame.normals.unwrap_or(dummy_tex)),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(frame.motion_bwd.unwrap_or(dummy_tex)),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(
                    frame.disocclusion.unwrap_or(dummy_tex),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(
                    frame.footage_rgb.unwrap_or(dummy_tex),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(
                    frame.footage_alpha.unwrap_or(dummy_tex),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(frame.precision.unwrap_or(dummy_tex)),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(frame.anisotropy.unwrap_or(dummy_tex)),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(
                    frame.canonical_xyz.unwrap_or(dummy_tex),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(frame.ids.unwrap_or(dummy_tex)),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: depth_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: motion_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: disocc_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: obs_pack_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: canon_xyz_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 16,
                resource: entity_id_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 17,
                resource: cond_buf.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-pack-geom-obs"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.pack_geom_obs);
        pass.set_bind_group(0, &go_bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    let gate_pack_buf = mk_buf(dev, "glint-gate-pack", (8 * hw * 4) as u64);
    let gate_flags_buf = mk_buf(dev, "glint-gate-flags", (hw * 4) as u64);
    let gate_stats_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-gate-stats"),
        contents: &u32_bytes(&[0, 0, 0, 0]),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let has_thresh = spec.preserve_observed_min_precision.is_finite();
    let gb_flags = u32::from(has_prec)
        | (u32::from(has_aniso) << 1)
        | (u32::from(spec.use_metric_nyquist_gating) << 2)
        | (u32::from(has_depth) << 3)
        | (u32::from(has_thresh) << 4);
    let gb_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-gb-u"),
        contents: &u32_bytes(&[
            w,
            h,
            gb_flags,
            0,
            cfg.prior_tau.to_bits(),
            cfg.proj_lock_stiffness.to_bits(),
            spec.preserve_observed_min_precision.to_bits(),
            cfg.physics_anchor_weight.max(0.0).to_bits(),
        ]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let gb_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-gb-bg"),
        layout: &ctx.pipes.build_gates.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: gb_u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: obs_pack_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: depth_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: gate_pack_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: gate_flags_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: cond_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: gate_stats_buf.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-build-gates"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.build_gates);
        pass.set_bind_group(0, &gb_bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    let radius = cfg.ewa_radius.clamp(1, 4) as u32;
    let k_sq = ((2 * radius + 1) * (2 * radius + 1)) as usize;
    let ewa_w_buf = mk_buf(
        dev,
        "glint-ewa-w",
        if has_sub_nyquist {
            (k_sq * hw * 4) as u64
        } else {
            16
        },
    );
    if has_sub_nyquist {
        let ew_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-ew-u"),
            contents: &u32_bytes(&[
                w,
                h,
                radius,
                u32::from(cfg.strang_fix_ewa),
                cfg.physics_anchor_weight.max(0.0).to_bits(),
                0,
                0,
                0,
            ]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let ew_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-ew-bg"),
            layout: &ctx.pipes.compute_ewa_weights.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ew_u.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: obs_pack_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gate_pack_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: gate_flags_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ewa_w_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-ewa-weights"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.compute_ewa_weights);
        pass.set_bind_group(0, &ew_bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    let y_low_buf = mk_buf(
        dev,
        "glint-y-low",
        if has_footage && has_sub_nyquist {
            (3 * hw * 4) as u64
        } else {
            16
        },
    );
    let c_low_buf = mk_buf(
        dev,
        "glint-c-low",
        if has_footage && has_sub_nyquist {
            (3 * hw * 4) as u64
        } else {
            16
        },
    );
    if has_footage && has_sub_nyquist {
        dispatch_ewa(
            ctx,
            &obs_pack_buf,
            &ewa_w_buf,
            ctx.dummy,
            &y_low_buf,
            (w, h, 3, radius, 0),
        );
        dispatch_ewa(
            ctx,
            &cand_buf,
            &ewa_w_buf,
            ctx.dummy,
            &c_low_buf,
            (w, h, 3, radius, 0),
        );
    }

    let l_init_buf = mk_buf(dev, "glint-l-init", (3 * hw * 4) as u64);
    let fb_flags = u32::from(has_footage)
        | (u32::from(has_sub_nyquist) << 1)
        | (u32::from(has_indirect) << 2)
        | (u32::from(has_depth) << 3)
        | (u32::from(has_falpha) << 4);
    let fb_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-fb-u"),
        contents: &u32_bytes(&[
            w,
            h,
            fb_flags,
            u32::from(spec.mode),
            cfg.prior_tau.to_bits(),
            0,
            0,
            0,
        ]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let fb_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-fb-bg"),
        layout: &ctx.pipes.fuse_base.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: fb_u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: cand_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: ind_delta_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: obs_pack_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: y_low_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: c_low_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: gate_pack_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: gate_flags_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: l_init_buf.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-fuse-base"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.fuse_base);
        pass.set_bind_group(0, &fb_bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    let x0_buf = mk_buf(dev, "glint-x0", (3 * hw * 4) as u64);
    let on_drawn = matches!(spec.mode, 0 | 2 | 3);
    let fz_flags = u32::from(has_depth)
        | (u32::from(on_drawn) << 1)
        | (u32::from(has_footage) << 2)
        | (u32::from(has_falpha) << 3);
    let fz_u = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("glint-fz-u"),
        contents: &u32_bytes(&[w, h, fz_flags, 0]),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let fz_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("glint-fz-bg"),
        layout: &ctx.pipes.finalize_base.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: fz_u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: l_init_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: depth_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: obs_pack_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: x0_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: cond_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: gate_flags_buf.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("glint-finalize-base"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&ctx.pipes.finalize_base);
        pass.set_bind_group(0, &fz_bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
    }

    let y_obs_buf = mk_buf(
        dev,
        "glint-y-obs",
        if has_footage { (3 * hw * 4) as u64 } else { 16 },
    );
    let y_obs_low_buf = mk_buf(
        dev,
        "glint-y-obs-low",
        if has_footage && has_sub_nyquist {
            (3 * hw * 4) as u64
        } else {
            16
        },
    );
    if has_footage {
        if spec.mode == 3 && has_indirect {
            dispatch_combine(
                ctx,
                (&obs_pack_buf, &ind_delta_buf, ctx.dummy),
                &y_obs_buf,
                (hw as u32, 0, 8),
                (1.0, 1.0, 0.0),
            );
        } else {
            ctx.enc
                .copy_buffer_to_buffer(&obs_pack_buf, 0, &y_obs_buf, 0, (3 * hw * 4) as u64);
        }
        if has_sub_nyquist {
            dispatch_ewa(
                ctx,
                &y_obs_buf,
                &ewa_w_buf,
                ctx.dummy,
                &y_obs_low_buf,
                (w, h, 3, radius, 0),
            );
        }
    }

    GpuFrameCond {
        w,
        h,
        hw,
        l_init_buf,
        x0_buf,
        cond_buf,
        motion_buf,
        disocc_buf,
        canon_xyz_buf,
        entity_id_buf,
        gate_pack_buf,
        gate_flags_buf,
        gate_stats_buf,
        ewa_w_buf,
        y_obs_low_buf,
        has_sub_nyquist,
        has_footage,
        has_depth,
        has_motion,
        has_disocc,
        has_canon,
        has_entity_id,
    }
}
