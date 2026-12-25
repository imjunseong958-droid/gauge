//! GPU `CanonicalRefFusion` (1/4x scale 3D canonical RBF + feature cross-attention).

use super::cond::GpuFrameCond;
use super::{dispatch_conv, mk_buf, u32_bytes, GpuCtx};
use crate::unet::encode_paired_ref_groups;
use crate::weights::{CanonicalRefWeights, GlintWeights};
use gauge_gpu::optical::OpticalPairedRef;
use wgpu::util::DeviceExt;

/// One entity group's pre-encoded GPU token buffers cached for the duration of a session.
pub(crate) struct GpuRefTokenGroup {
    pub entity_id: u32,
    pub num_tokens: u32,
    pub ref_xyz_buf: wgpu::Buffer,
    pub k_tok_buf: wgpu::Buffer,
    pub v_tok_buf: wgpu::Buffer,
}

/// Session-cached GPU canonical reference groups built once from `spec.paired_refs`.
pub(crate) struct CachedGpuPairedRefs {
    pub groups: Vec<GpuRefTokenGroup>,
}

impl CachedGpuPairedRefs {
    pub(crate) fn build(
        gpu: &gauge_gpu::Gpu,
        weights: &GlintWeights,
        paired_refs: &[OpticalPairedRef],
    ) -> Option<Self> {
        let rf = weights.ref_fusion.as_ref()?;
        if paired_refs.is_empty() {
            return None;
        }
        let encoded = encode_paired_ref_groups(paired_refs, rf, weights.cfg.max_ref_tokens);
        if encoded.is_empty() {
            return None;
        }
        let dev = gpu.device();
        let mut groups = Vec::with_capacity(encoded.len());
        for g in encoded {
            let xyz_bytes = u32_bytes(
                &g.ref_xyz_valid
                    .iter()
                    .map(|&v| v.to_bits())
                    .collect::<Vec<_>>(),
            );
            let k_bytes = u32_bytes(&g.k_tok.iter().map(|&v| v.to_bits()).collect::<Vec<_>>());
            let v_bytes = u32_bytes(&g.v_tok.iter().map(|&v| v.to_bits()).collect::<Vec<_>>());
            let ref_xyz_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("glint-ref-xyz"),
                contents: &xyz_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
            let k_tok_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("glint-ref-k"),
                contents: &k_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
            let v_tok_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("glint-ref-v"),
                contents: &v_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
            groups.push(GpuRefTokenGroup {
                entity_id: g.entity_id,
                num_tokens: g.num_tokens as u32,
                ref_xyz_buf,
                k_tok_buf,
                v_tok_buf,
            });
        }
        Some(Self { groups })
    }
}

/// Dispatch full GPU `CanonicalRefFusion` at 1/4x resolution (`fh x fw`), returning fused `f2`.
pub(crate) fn dispatch_canonical_ref_fusion(
    ctx: &mut GpuCtx<'_>,
    rf: &CanonicalRefWeights,
    cached: &CachedGpuPairedRefs,
    fc: &GpuFrameCond,
    feat_in: &wgpu::Buffer,
    f_hw: (u32, u32),
) -> wgpu::Buffer {
    let (fh, fw) = f_hw;
    let dev = ctx.gpu.device();
    let fhw = (fh as usize) * (fw as usize);
    let c = rf.feat_dim;
    let rd = rf.ref_dim;

    let q_feat = mk_buf(dev, "glint-ref-q", (rd * fhw * 4) as u64);
    dispatch_conv(
        ctx,
        feat_in,
        &q_feat,
        ctx.dummy,
        "ref_fusion.q_proj",
        (c as u32, rd as u32, fh, fw, fh, fw, 1, 1, 0, 0),
    );

    let ds_xyz = mk_buf(dev, "glint-ref-ds-xyz", (3 * fhw * 4) as u64);
    let ds_mask = mk_buf(dev, "glint-ref-ds-mask", (fhw * 4) as u64);
    let fused_buf = mk_buf(dev, "glint-ref-fused", (c * fhw * 4) as u64);

    let inv_2sig2 = 0.5 / (2.0 * rf.log_sigma).exp().clamp(1e-4, 100.0);
    let scale_qk = 1.0 / (rd as f32).sqrt();

    for (gi, grp) in cached.groups.iter().enumerate() {
        let dqp = u32_bytes(&[
            fc.w,
            fc.h,
            fw,
            fh,
            grp.entity_id,
            u32::from(fc.has_entity_id),
            0,
            0,
        ]);
        let dqp_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-ref-dqp"),
            contents: &dqp,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let dq_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-ref-dq-bg"),
            layout: &ctx.pipes.downsample_canon_query.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dqp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: fc.canon_xyz_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: fc.entity_id_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ds_xyz.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: ds_mask.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glint-ref-ds"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ctx.pipes.downsample_canon_query);
            pass.set_bind_group(0, &dq_bg, &[]);
            pass.dispatch_workgroups(fw.div_ceil(16), fh.div_ceil(16), 1);
        }

        let rp = u32_bytes(&[
            fh,
            fw,
            c as u32,
            rd as u32,
            grp.num_tokens,
            inv_2sig2.to_bits(),
            scale_qk.to_bits(),
            u32::from(gi > 0),
        ]);
        let rp_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("glint-ref-rp"),
            contents: &rp,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let att_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glint-ref-att-bg"),
            layout: &ctx.pipes.canonical_ref.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: rp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ds_xyz.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: q_feat.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ds_mask.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: grp.ref_xyz_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: grp.k_tok_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: grp.v_tok_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: fused_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("glint-ref-attend"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&ctx.pipes.canonical_ref);
            pass.set_bind_group(0, &att_bg, &[]);
            pass.dispatch_workgroups(fw.div_ceil(16), fh.div_ceil(16), 1);
        }
    }

    let out_buf = mk_buf(dev, "glint-ref-out", (c * fhw * 4) as u64);
    dispatch_conv(
        ctx,
        &fused_buf,
        &out_buf,
        feat_in,
        "ref_fusion.out_proj",
        (c as u32, c as u32, fh, fw, fh, fw, 1, 1, 0, 1),
    );
    out_buf
}
