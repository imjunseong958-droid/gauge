//! Gate 6 — PyTorch <-> Rust CPU <-> Zero-Copy WGPU (Lavapipe) Full-AOV Numerical Parity
//! & Tier-2 GLINT Adelic/Radiometric Runtime Guard tests for `gauge-glint`.
//!
//! 1. `pytorch_parity_all_cases`: when `GAUGE_GLINT_PARITY_DIR` is set (generated from live PyTorch
//!    `glint.flow.GlintFlowMatcher`), verifies `< 1e-5` (FP32) and `< 1e-3` (FP16) on:
//!    - `unet_only` (`raw_v`, `next_mem`)
//!    - `full_ode_cg` (16x24, 2-NFE Heun, ALL 35 AOVs, CPU + WGPU)
//!    - `footage_nyquist_retract` (Strang-Fix EWA + Dual Woodbury PCG + 1-step GN Retract + Hard-Lock, CPU + WGPU)
//!    - `canonical_refs` (`paired_refs` + `canonical_xyz` + `entity_id`, CPU + WGPU)
//!    - `midpoint_trust_noise` (`sampler_method="midpoint"`, `init_noise_sigma=0.06`, `trust=[0.65, 0.25]`, open-sky `nothing` mask, CPU + WGPU)
//!    - `two_frame_lagrangian_warp` (2-frame causal `warp_feature_backward` + Lagrangian noise transport w/ `motion_bwd` + `disocclusion`, CPU + WGPU)
//! 2. `full_aov_cpu_gpu_parity` (NON-SKIPPED, runs under `WGPU_BACKEND=vulkan GAUGE_GPU=software`):
//!    verifies `< 1e-4` CPU <-> WGPU parity across all 35 channels, `CanonicalRefFusion` (2 entities),
//!    Strang-Fix EWA + Dual Woodbury PCG + GN retract + Hard-Lock, `init_noise_sigma > 0` + 2-frame
//!    Lagrangian noise/memory warp, `trust != (1,1)` + `nothing` open sky, `"heun"`/`"midpoint"`/`"euler"`,
//!    `projects_once=true/false`, `surface_light=true/false`, and `SurfaceAovsOnGpu` band unpacking.
//! 3. `tier2_adelic_radiometric_guard_cpu_and_gpu` (NON-SKIPPED): verifies Spec E fallback to clean
//!    `L_init` on 16x radiometric blow-up, non-finite weights/outputs, and Fisher-exposure observation
//!    residual violations on BOTH CPU and Zero-Copy GPU.

use gauge_glint::{
    build_glint_0003_capsule, chw_to_hwc, forward_velocity_net_cpu, pack_conditioning_tensors,
    sample_ode_chw_cpu, CondPhysInputs, GlintConfig, GlintRuntime, LogRadianceCodec,
    MetricNyquistBaseInputs, MetricNyquistProjector, OdeSampleInputs, OdeSampleOptions,
    VelocityNetInputs,
};
use gauge_gpu::optical::{
    OpticalFrameCpuInputs, OpticalFrameGpuInputs, OpticalPairedRef, OpticalResidualOracle,
    OpticalSessionSpec,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn parity_dir() -> Option<PathBuf> {
    let p = std::env::var("GAUGE_GLINT_PARITY_DIR").ok()?;
    let pb = PathBuf::from(p);
    pb.join("manifest.json").is_file().then_some(pb)
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_u32(path: &Path) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch {} vs {}",
        a.len(),
        b.len()
    );
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
    }
    (num.sqrt()) / den.sqrt().max(1e-12)
}

fn upload_rgb_hwc(
    frame: &mut gauge_gpu::Frame<'_>,
    hwc: &[f32],
    w: u32,
    h: u32,
) -> gauge_gpu::Picture {
    let hw = (w * h) as usize;
    let mut fb = gauge_gpu::FrameBuffer::new(w as usize, h as usize);
    fb.px.clear();
    fb.px.reserve(hw * 4);
    for px in hwc.as_chunks::<3>().0 {
        fb.px.extend_from_slice(&[px[0], px[1], px[2], 1.0]);
    }
    frame.image(&fb)
}

fn upload_rgba_hwc(
    frame: &mut gauge_gpu::Frame<'_>,
    hwc: &[f32],
    w: u32,
    h: u32,
) -> gauge_gpu::Picture {
    let mut fb = gauge_gpu::FrameBuffer::new(w as usize, h as usize);
    fb.px = hwc.to_vec();
    frame.image(&fb)
}

fn upload_vec2_hwc(
    frame: &mut gauge_gpu::Frame<'_>,
    hwc: &[f32],
    w: u32,
    h: u32,
) -> gauge_gpu::Picture {
    let hw = (w * h) as usize;
    let mut fb = gauge_gpu::FrameBuffer::new(w as usize, h as usize);
    fb.px.clear();
    fb.px.reserve(hw * 4);
    for px in hwc.as_chunks::<2>().0 {
        fb.px.extend_from_slice(&[px[0], px[1], 0.0, 1.0]);
    }
    frame.image(&fb)
}

fn upload_scalar(
    frame: &mut gauge_gpu::Frame<'_>,
    vals: &[f32],
    w: u32,
    h: u32,
) -> gauge_gpu::Picture {
    let hw = (w * h) as usize;
    let mut fb = gauge_gpu::FrameBuffer::new(w as usize, h as usize);
    fb.px.clear();
    fb.px.reserve(hw * 4);
    for &v in vals {
        fb.px.extend_from_slice(&[v, 0.0, 0.0, 1.0]);
    }
    frame.image(&fb)
}

fn read_rgb_hwc(frame: gauge_gpu::Frame<'_>, pic: &gauge_gpu::Picture) -> Vec<f32> {
    let rgba = frame.read_floats(pic).expect("read_floats");
    let mut out = Vec::with_capacity((rgba.len() / 4) * 3);
    for px in rgba.as_chunks::<4>().0 {
        out.extend_from_slice(&px[0..3]);
    }
    out
}

/// Helper: run one `OpticalFrameCpuInputs` through GPU `refine_gpu` and read back linear RGB HWC.
fn run_gpu_from_cpu_inputs(
    gpu: &gauge_gpu::Gpu,
    sess: &mut dyn gauge_gpu::optical::OpticalResidualSession,
    inp: &OpticalFrameCpuInputs<'_>,
) -> Vec<f32> {
    let (w, h) = (inp.width, inp.height);
    let mut frame = gpu.frame();
    let base_pic = upload_rgb_hwc(&mut frame, inp.base_rgb, w, h);
    let idiff_pic = inp
        .indirect_diffuse
        .map(|s| upload_rgb_hwc(&mut frame, s, w, h));
    let ispec_pic = inp
        .indirect_specular
        .map(|s| upload_rgb_hwc(&mut frame, s, w, h));
    let ivol_pic = inp
        .volume_radiance
        .map(|s| upload_rgb_hwc(&mut frame, s, w, h));
    let isss_pic = inp
        .sss_radiance
        .map(|s| upload_rgb_hwc(&mut frame, s, w, h));
    let alb_pic = inp.albedo.map(|s| upload_rgb_hwc(&mut frame, s, w, h));
    let pbr_pic = inp.pbr.map(|s| upload_rgba_hwc(&mut frame, s, w, h));
    let depth_pic = inp.depth.map(|s| upload_scalar(&mut frame, s, w, h));
    let nrm_pic = inp.normals_cam.map(|s| upload_rgb_hwc(&mut frame, s, w, h));
    let mot_pic = inp.motion_bwd.map(|s| upload_vec2_hwc(&mut frame, s, w, h));
    let dis_pic = inp.disocclusion.map(|s| upload_scalar(&mut frame, s, w, h));
    let foot_pic = inp.footage_rgb.map(|s| upload_rgb_hwc(&mut frame, s, w, h));
    let falpha_pic = inp
        .footage_alpha
        .map(|s| upload_scalar(&mut frame, s, w, h));
    let prec_pic = inp.precision.map(|s| upload_scalar(&mut frame, s, w, h));
    let aniso_pic = inp.anisotropy.map(|s| upload_rgb_hwc(&mut frame, s, w, h));
    let canon_pic = inp
        .canonical_xyz
        .map(|s| upload_rgb_hwc(&mut frame, s, w, h));
    let dst_pic = frame.take(w, h);

    let stats = sess
        .refine_gpu(
            gpu,
            frame.encoder_mut(),
            &OpticalFrameGpuInputs {
                width: w,
                height: h,
                frame_index: inp.frame_index,
                is_cut_or_seek: inp.is_cut_or_seek,
                base_is_beauty: inp.base_is_beauty,
                base_radiance: &base_pic.view,
                indirect_diffuse: idiff_pic.as_ref().map(|p| &p.view),
                indirect_specular: ispec_pic.as_ref().map(|p| &p.view),
                volume_radiance: ivol_pic.as_ref().map(|p| &p.view),
                sss_radiance: isss_pic.as_ref().map(|p| &p.view),
                albedo: alb_pic.as_ref().map(|p| &p.view),
                pbr: pbr_pic.as_ref().map(|p| &p.view),
                depth: depth_pic.as_ref().map(|p| &p.view),
                normals: nrm_pic.as_ref().map(|p| &p.view),
                motion_bwd: mot_pic.as_ref().map(|p| &p.view),
                ids: None,
                footage_rgb: foot_pic.as_ref().map(|p| &p.view),
                footage_alpha: falpha_pic.as_ref().map(|p| &p.view),
                precision: prec_pic.as_ref().map(|p| &p.view),
                anisotropy: aniso_pic.as_ref().map(|p| &p.view),
                disocclusion: dis_pic.as_ref().map(|p| &p.view),
                canonical_xyz: canon_pic.as_ref().map(|p| &p.view),
                entity_id: inp.entity_id,
                surface_aovs: None,
                fixed_noise: inp.fixed_noise,
                nfe_override: inp.nfe_override,
            },
            &dst_pic.view,
        )
        .expect("refine_gpu");
    assert!(stats.used_gpu);
    read_rgb_hwc(frame, &dst_pic)
}

#[test]
fn pytorch_parity_all_cases() {
    let Some(dir) = parity_dir() else {
        eprintln!("[skip] V3 PyTorch parity fixture not present (set GAUGE_GLINT_PARITY_DIR)");
        return;
    };

    let rt_f32 = GlintRuntime::load_file(&dir.join("glint_parity_f32.gmdl")).expect("load f32");
    let rt_f16 = GlintRuntime::load_file(&dir.join("glint_parity_f16.gmdl")).expect("load f16");
    let rt_zero =
        GlintRuntime::load_file(&dir.join("glint_zero_init_f32.gmdl")).expect("load zero");
    let gpu_opt = gauge_gpu::shared();

    // 1. unet_only (16x16, t=0.5, mode=forward)
    {
        let cdir = dir.join("unet_only");
        let x_t = read_f32(&cdir.join("x_t.bin"));
        let cond = read_f32(&cdir.join("cond_phys.bin"));
        let prev_mem = read_f32(&cdir.join("prev_mem.bin"));

        let v_in = VelocityNetInputs {
            x_t_chw: &x_t,
            t: 0.5,
            cond_phys_35_chw: &cond,
            mode_id: 0,
            h: 16,
            w: 16,
            prev_mem_chw: Some(&prev_mem),
            canonical_xyz_chw: None,
            entity_id: None,
            paired_refs: &[],
        };
        let (raw_v, next_mem) = forward_velocity_net_cpu(rt_f32.weights(), &v_in);
        let ref_v = read_f32(&cdir.join("raw_v_f32.bin"));
        let ref_m = read_f32(&cdir.join("next_mem_f32.bin"));
        let err_v = rel_l2(&raw_v, &ref_v);
        let err_m = rel_l2(&next_mem, &ref_m);
        eprintln!("[PyTorch unet_only f32] raw_v={err_v:.3e}, next_mem={err_m:.3e}");
        assert!(err_v < 1e-5, "unet_only raw_v f32 rel_l2={err_v:.3e}");
        assert!(err_m < 1e-5, "unet_only next_mem f32 rel_l2={err_m:.3e}");

        let (raw_v16, next_m16) = forward_velocity_net_cpu(rt_f16.weights(), &v_in);
        let ref_v16 = read_f32(&cdir.join("raw_v_f16.bin"));
        let ref_m16 = read_f32(&cdir.join("next_mem_f16.bin"));
        let err_v16 = rel_l2(&raw_v16, &ref_v16);
        let err_m16 = rel_l2(&next_m16, &ref_m16);
        eprintln!("[PyTorch unet_only f16] raw_v={err_v16:.3e}, next_mem={err_m16:.3e}");
        assert!(err_v16 < 1e-3, "unet_only raw_v f16 rel_l2={err_v16:.3e}");
        assert!(
            err_m16 < 1e-3,
            "unet_only next_mem f16 rel_l2={err_m16:.3e}"
        );
    }

    // 2. full_ode_cg (16x24, 2-NFE Heun, ALL 35 AOVs, CPU + GPU)
    {
        let cdir = dir.join("full_ode_cg");
        let (h, w) = (16usize, 24usize);
        let direct = read_f32(&cdir.join("direct_radiance.bin"));
        let idiff = read_f32(&cdir.join("indirect_diffuse.bin"));
        let ispec = read_f32(&cdir.join("indirect_specular.bin"));
        let ivol = read_f32(&cdir.join("volume_radiance.bin"));
        let isss = read_f32(&cdir.join("sss_radiance.bin"));
        let albedo = read_f32(&cdir.join("albedo.bin"));
        let nrm = read_f32(&cdir.join("normals_cam.bin"));
        let depth = read_f32(&cdir.join("depth.bin"));
        let pbr = read_f32(&cdir.join("pbr.bin"));
        let disocc = read_f32(&cdir.join("disocclusion.bin"));

        let proj = MetricNyquistProjector::from_config(rt_f32.config());
        let mut gates = proj.build_gates(None, None, h, w, None, true);
        let l_init = proj.compute_metric_nyquist_base(
            &MetricNyquistBaseInputs {
                direct_chw: &direct,
                indirect_diffuse_chw: Some(&idiff),
                indirect_specular_chw: Some(&ispec),
                volume_chw: Some(&ivol),
                sss_chw: Some(&isss),
                footage_chw: None,
                footage_alpha: None,
                mode: 0,
                direct_is_beauty: false,
            },
            &gates,
        );
        let ref_l_init = read_f32(&cdir.join("l_init_rgb.bin"));
        assert!(rel_l2(&l_init, &ref_l_init) < 1e-5);

        let hw = h * w;
        let mut open_cnt = 0usize;
        let mut nothing = vec![false; hw];
        for i in 0..hw {
            let no_surf = !depth[i].is_finite() || depth[i] <= 0.0;
            if no_surf {
                open_cnt += 1;
            }
            let dark = l_init[i] == 0.0 && l_init[hw + i] == 0.0 && l_init[2 * hw + i] == 0.0;
            nothing[i] = no_surf && dark && gates.prec[i] <= 0.0;
        }
        gates.open_share = Some(open_cnt as f32 / hw as f32);
        gates.nothing = Some(nothing);

        let x0 = LogRadianceCodec::encode_slice(&l_init);
        let cond = pack_conditioning_tensors(&CondPhysInputs {
            base_log_chw: &x0,
            h,
            w,
            indirect_diffuse_chw: Some(&idiff),
            indirect_specular_chw: Some(&ispec),
            volume_chw: Some(&ivol),
            sss_chw: Some(&isss),
            albedo_chw: Some(&albedo),
            normals_chw: Some(&nrm),
            depth: Some(&depth),
            pbr_chw: Some(&pbr),
            disocclusion: Some(&disocc),
            gates: Some(&gates),
        });
        let ref_cond = read_f32(&cdir.join("cond_phys.bin"));
        assert!(rel_l2(&cond, &ref_cond) < 1e-5);

        let ode_in = OdeSampleInputs {
            l_init_chw: &l_init,
            cond_phys_35_chw: &cond,
            gates: &gates,
            prev_mem_chw: None,
            canonical_xyz_chw: None,
            entity_id: None,
            paired_refs: &[],
            y_obs_linear_chw: None,
        };
        let opts = OdeSampleOptions {
            mode_id: 0,
            steps: 2,
            noise_scale: 0.0,
            retract_steps: 1,
            y_obs_already_filtered: false,
            direct_is_beauty: false,
            fixed_noise_chw: None,
            seed: 0,
        };
        let res_f32 = sample_ode_chw_cpu(rt_f32.weights(), &proj, &ode_in, opts);
        let ref_out32 = read_f32(&cdir.join("out_rgb_f32.bin"));
        let ref_mem32 = read_f32(&cdir.join("next_mem_f32.bin"));
        let err_o32 = rel_l2(&res_f32.out_rgb_chw, &ref_out32);
        let err_m32 = rel_l2(&res_f32.next_mem_chw, &ref_mem32);
        eprintln!("[PyTorch full_ode_cg f32 CPU] out_rgb={err_o32:.3e}, next_mem={err_m32:.3e}");
        assert!(err_o32 < 1e-5, "full_ode_cg CPU f32 rel_l2={err_o32:.3e}");
        assert!(
            err_m32 < 1e-5,
            "full_ode_cg next_mem f32 rel_l2={err_m32:.3e}"
        );

        let res_f16 = sample_ode_chw_cpu(rt_f16.weights(), &proj, &ode_in, opts);
        let ref_out16 = read_f32(&cdir.join("out_rgb_f16.bin"));
        let err_o16 = rel_l2(&res_f16.out_rgb_chw, &ref_out16);
        eprintln!("[PyTorch full_ode_cg f16 CPU] out_rgb={err_o16:.3e}");
        assert!(err_o16 < 1e-3, "full_ode_cg CPU f16 rel_l2={err_o16:.3e}");

        let res_zero = sample_ode_chw_cpu(rt_zero.weights(), &proj, &ode_in, opts);
        let ref_zero = read_f32(&cdir.join("out_rgb_zero_init.bin"));
        assert!(rel_l2(&res_zero.out_rgb_chw, &ref_zero) < 1e-6);

        if let Some(gpu) = gpu_opt {
            let spec = OpticalSessionSpec {
                width: w as u32,
                height: h as u32,
                mode: 0,
                nfe: Some(2),
                seed: 0,
                ..Default::default()
            };
            let direct_hwc = chw_to_hwc(&direct, h, w, 3);
            let idiff_hwc = chw_to_hwc(&idiff, h, w, 3);
            let ispec_hwc = chw_to_hwc(&ispec, h, w, 3);
            let ivol_hwc = chw_to_hwc(&ivol, h, w, 3);
            let isss_hwc = chw_to_hwc(&isss, h, w, 3);
            let alb_hwc = chw_to_hwc(&albedo, h, w, 3);
            let nrm_hwc = chw_to_hwc(&nrm, h, w, 3);
            let pbr_hwc = chw_to_hwc(&pbr, h, w, 4);
            let cpu_in = OpticalFrameCpuInputs {
                width: w as u32,
                height: h as u32,
                frame_index: 0,
                is_cut_or_seek: true,
                base_is_beauty: false,
                base_rgb: &direct_hwc,
                indirect_diffuse: Some(&idiff_hwc),
                indirect_specular: Some(&ispec_hwc),
                volume_radiance: Some(&ivol_hwc),
                sss_radiance: Some(&isss_hwc),
                albedo: Some(&alb_hwc),
                normals_cam: Some(&nrm_hwc),
                depth: Some(&depth),
                pbr: Some(&pbr_hwc),
                motion_bwd: None,
                disocclusion: Some(&disocc),
                canonical_xyz: None,
                entity_id: None,
                footage_rgb: None,
                footage_alpha: None,
                precision: None,
                anisotropy: None,
                fixed_noise: None,
                nfe_override: Some(2),
            };
            let mut gs = rt_f32.open_session(Some(gpu), &spec).expect("gpu session");
            let gpu_hwc = run_gpu_from_cpu_inputs(gpu, gs.as_mut(), &cpu_in);
            let ref_hwc = chw_to_hwc(&ref_out32, h, w, 3);
            let err_g = rel_l2(&gpu_hwc, &ref_hwc);
            eprintln!("[PyTorch full_ode_cg f32 GPU] GPU<->PyTorch={err_g:.3e}");
            assert!(err_g < 1e-4, "full_ode_cg GPU<->PyTorch rel_l2={err_g:.3e}");
        }
    }

    // 3. footage_nyquist_retract (16x24, EWA + Dual Woodbury PCG + GN Retract + Hard-Lock, CPU + GPU)
    {
        let cdir = dir.join("footage_nyquist_retract");
        let (h, w) = (16usize, 24usize);
        let direct = read_f32(&cdir.join("direct_radiance.bin"));
        let idiff = read_f32(&cdir.join("indirect_diffuse.bin"));
        let ispec = read_f32(&cdir.join("indirect_specular.bin"));
        let ivol = read_f32(&cdir.join("volume_radiance.bin"));
        let isss = read_f32(&cdir.join("sss_radiance.bin"));
        let albedo = read_f32(&cdir.join("albedo.bin"));
        let nrm = read_f32(&cdir.join("normals_cam.bin"));
        let depth = read_f32(&cdir.join("depth.bin"));
        let pbr = read_f32(&cdir.join("pbr.bin"));
        let disocc = read_f32(&cdir.join("disocclusion.bin"));
        let footage = read_f32(&cdir.join("footage_rgb.bin"));
        let f_alpha = read_f32(&cdir.join("footage_alpha.bin"));
        let prec = read_f32(&cdir.join("precision.bin"));
        let aniso = read_f32(&cdir.join("anisotropy.bin"));
        let proj_in = read_f32(&cdir.join("proj_test_in.bin"));

        let proj = MetricNyquistProjector::from_config(rt_f32.config());
        let mut gates = proj.build_gates(Some(&prec), Some(&aniso), h, w, Some(5.0), true);
        let ewa = gates.ewa_weights.as_deref().expect("ewa weights");
        assert!(rel_l2(ewa, &read_f32(&cdir.join("ewa_weights.bin"))) < 1e-5);

        let l_init = proj.compute_metric_nyquist_base(
            &MetricNyquistBaseInputs {
                direct_chw: &direct,
                indirect_diffuse_chw: Some(&idiff),
                indirect_specular_chw: Some(&ispec),
                volume_chw: Some(&ivol),
                sss_chw: Some(&isss),
                footage_chw: Some(&footage),
                footage_alpha: Some(&f_alpha),
                mode: 0,
                direct_is_beauty: false,
            },
            &gates,
        );
        assert!(rel_l2(&l_init, &read_f32(&cdir.join("l_init_rgb.bin"))) < 1e-5);

        let hw = h * w;
        let mut open_cnt = 0usize;
        let mut nothing = vec![false; hw];
        for i in 0..hw {
            let no_surf = !depth[i].is_finite() || depth[i] <= 0.0;
            if no_surf {
                open_cnt += 1;
            }
            let dark = l_init[i] == 0.0 && l_init[hw + i] == 0.0 && l_init[2 * hw + i] == 0.0;
            let filmed = f_alpha[i] > 0.0;
            nothing[i] = no_surf && dark && gates.prec[i] <= 0.0 && !filmed;
        }
        gates.open_share = Some(open_cnt as f32 / hw as f32);
        gates.nothing = Some(nothing);

        let x0 = LogRadianceCodec::encode_slice(&l_init);
        let cond = pack_conditioning_tensors(&CondPhysInputs {
            base_log_chw: &x0,
            h,
            w,
            indirect_diffuse_chw: Some(&idiff),
            indirect_specular_chw: Some(&ispec),
            volume_chw: Some(&ivol),
            sss_chw: Some(&isss),
            albedo_chw: Some(&albedo),
            normals_chw: Some(&nrm),
            depth: Some(&depth),
            pbr_chw: Some(&pbr),
            disocclusion: Some(&disocc),
            gates: Some(&gates),
        });
        assert!(rel_l2(&cond, &read_f32(&cdir.join("cond_phys.bin"))) < 1e-5);

        let (proj_out, _) = proj.project_velocity(&proj_in, &gates, Some(&x0));
        let err_proj = rel_l2(&proj_out, &read_f32(&cdir.join("proj_test_out.bin")));
        eprintln!("[PyTorch footage_nyquist_retract] proj_test_out={err_proj:.3e}");
        assert!(err_proj < 1e-5);

        let ode_in = OdeSampleInputs {
            l_init_chw: &l_init,
            cond_phys_35_chw: &cond,
            gates: &gates,
            prev_mem_chw: None,
            canonical_xyz_chw: None,
            entity_id: None,
            paired_refs: &[],
            y_obs_linear_chw: Some(&footage),
        };
        let opts = OdeSampleOptions {
            mode_id: 0,
            steps: 2,
            noise_scale: 0.0,
            retract_steps: 1,
            y_obs_already_filtered: false,
            direct_is_beauty: false,
            fixed_noise_chw: None,
            seed: 0,
        };
        let res_f32 = sample_ode_chw_cpu(rt_f32.weights(), &proj, &ode_in, opts);
        let ref_out32 = read_f32(&cdir.join("out_rgb_f32.bin"));
        let err_o32 = rel_l2(&res_f32.out_rgb_chw, &ref_out32);
        eprintln!("[PyTorch footage_nyquist_retract f32 CPU] out_rgb={err_o32:.3e}");
        assert!(err_o32 < 1e-5, "footage CPU f32 rel_l2={err_o32:.3e}");

        let res_f16 = sample_ode_chw_cpu(rt_f16.weights(), &proj, &ode_in, opts);
        let ref_out16 = read_f32(&cdir.join("out_rgb_f16.bin"));
        let err_o16 = rel_l2(&res_f16.out_rgb_chw, &ref_out16);
        eprintln!("[PyTorch footage_nyquist_retract f16 CPU] out_rgb={err_o16:.3e}");
        assert!(err_o16 < 1e-3, "footage CPU f16 rel_l2={err_o16:.3e}");

        if let Some(gpu) = gpu_opt {
            let spec = OpticalSessionSpec {
                width: w as u32,
                height: h as u32,
                mode: 0,
                nfe: Some(2),
                seed: 0,
                preserve_observed_min_precision: 5.0,
                use_metric_nyquist_gating: true,
                paired_refs: Vec::new(),
            };
            let direct_hwc = chw_to_hwc(&direct, h, w, 3);
            let idiff_hwc = chw_to_hwc(&idiff, h, w, 3);
            let ispec_hwc = chw_to_hwc(&ispec, h, w, 3);
            let ivol_hwc = chw_to_hwc(&ivol, h, w, 3);
            let isss_hwc = chw_to_hwc(&isss, h, w, 3);
            let alb_hwc = chw_to_hwc(&albedo, h, w, 3);
            let nrm_hwc = chw_to_hwc(&nrm, h, w, 3);
            let pbr_hwc = chw_to_hwc(&pbr, h, w, 4);
            let foot_hwc = chw_to_hwc(&footage, h, w, 3);
            let aniso_hwc = chw_to_hwc(&aniso, h, w, 3);
            let cpu_in = OpticalFrameCpuInputs {
                width: w as u32,
                height: h as u32,
                frame_index: 0,
                is_cut_or_seek: true,
                base_is_beauty: false,
                base_rgb: &direct_hwc,
                indirect_diffuse: Some(&idiff_hwc),
                indirect_specular: Some(&ispec_hwc),
                volume_radiance: Some(&ivol_hwc),
                sss_radiance: Some(&isss_hwc),
                albedo: Some(&alb_hwc),
                normals_cam: Some(&nrm_hwc),
                depth: Some(&depth),
                pbr: Some(&pbr_hwc),
                motion_bwd: None,
                disocclusion: Some(&disocc),
                canonical_xyz: None,
                entity_id: None,
                footage_rgb: Some(&foot_hwc),
                footage_alpha: Some(&f_alpha),
                precision: Some(&prec),
                anisotropy: Some(&aniso_hwc),
                fixed_noise: None,
                nfe_override: Some(2),
            };
            let mut gs = rt_f32.open_session(Some(gpu), &spec).expect("gpu session");
            let gpu_hwc = run_gpu_from_cpu_inputs(gpu, gs.as_mut(), &cpu_in);
            let conv_path = cdir.join("out_rgb_converged_f32.bin");
            let ref_target = if conv_path.is_file() {
                read_f32(&conv_path)
            } else {
                ref_out32.clone()
            };
            let ref_hwc = chw_to_hwc(&ref_target, h, w, 3);
            let err_g = rel_l2(&gpu_hwc, &ref_hwc);
            eprintln!(
                "[PyTorch footage_nyquist_retract f32 GPU] GPU<->PyTorch(converged Dual Woodbury)={err_g:.3e}"
            );
            assert!(
                err_g < 1e-4,
                "footage_nyquist_retract GPU<->PyTorch rel_l2={err_g:.3e}"
            );
        }
    }

    // 4. canonical_refs (16x16 with paired_ref)
    {
        let udir = dir.join("unet_only");
        let rdir = dir.join("canonical_refs");
        let x_t = read_f32(&udir.join("x_t.bin"));
        let cond = read_f32(&udir.join("cond_phys.bin"));
        let prev_mem = read_f32(&udir.join("prev_mem.bin"));
        let cxyz = read_f32(&rdir.join("canonical_xyz.bin"));
        let ent = read_u32(&rdir.join("entity_id.bin"));
        let ref_rgb_chw = read_f32(&rdir.join("ref_rgb.bin"));
        let ref_xyz_chw = read_f32(&rdir.join("ref_canonical_xyz.bin"));
        let ref_mask = read_f32(&rdir.join("ref_mask.bin"));

        let paired = OpticalPairedRef {
            width: 16,
            height: 16,
            entity_id: 1,
            rgb: chw_to_hwc(&ref_rgb_chw, 16, 16, 3),
            canonical_xyz: chw_to_hwc(&ref_xyz_chw, 16, 16, 3),
            mask: ref_mask,
        };
        let (raw_v, _) = forward_velocity_net_cpu(
            rt_f32.weights(),
            &VelocityNetInputs {
                x_t_chw: &x_t,
                t: 0.5,
                cond_phys_35_chw: &cond,
                mode_id: 0,
                h: 16,
                w: 16,
                prev_mem_chw: Some(&prev_mem),
                canonical_xyz_chw: Some(&cxyz),
                entity_id: Some(&ent),
                paired_refs: &[paired],
            },
        );
        let ref_v = read_f32(&rdir.join("raw_v_ref_f32.bin"));
        let err_v = rel_l2(&raw_v, &ref_v);
        eprintln!("[PyTorch canonical_refs f32] raw_v_ref={err_v:.3e}");
        assert!(
            err_v < 1e-5,
            "canonical_refs raw_v_ref f32 rel_l2={err_v:.3e}"
        );
    }

    // 5. Optional extended Wave 5A fixture: midpoint + trust + init_noise_sigma + canonical_ref + 2-frame warp
    let ext_dir = dir.join("wave5a_full_features");
    if ext_dir.join("out_f0_f32.bin").is_file() {
        let rt_ext =
            GlintRuntime::load_file(&ext_dir.join("glint_wave5a_f32.gmdl")).expect("load wave5a");
        let (h, w) = (16usize, 24usize);
        let direct0 = read_f32(&ext_dir.join("direct0.bin"));
        let idiff0 = read_f32(&ext_dir.join("idiff0.bin"));
        let ispec0 = read_f32(&ext_dir.join("ispec0.bin"));
        let ivol0 = read_f32(&ext_dir.join("ivol0.bin"));
        let isss0 = read_f32(&ext_dir.join("isss0.bin"));
        let alb0 = read_f32(&ext_dir.join("albedo0.bin"));
        let nrm0 = read_f32(&ext_dir.join("normals0.bin"));
        let depth0 = read_f32(&ext_dir.join("depth0.bin"));
        let pbr0 = read_f32(&ext_dir.join("pbr0.bin"));
        let dis0 = read_f32(&ext_dir.join("disocc0.bin"));
        let cxyz0 = read_f32(&ext_dir.join("canon0.bin"));
        let ent0 = read_u32(&ext_dir.join("entity0.bin"));
        let noise0 = read_f32(&ext_dir.join("noise0.bin"));
        let motion1 = read_f32(&ext_dir.join("motion1.bin"));
        let dis1 = read_f32(&ext_dir.join("disocc1.bin"));
        let noise1 = read_f32(&ext_dir.join("noise1.bin"));
        let ref_rgb = read_f32(&ext_dir.join("ref_rgb.bin"));
        let ref_xyz = read_f32(&ext_dir.join("ref_xyz.bin"));
        let ref_mask = read_f32(&ext_dir.join("ref_mask.bin"));
        let pt_f0 = chw_to_hwc(&read_f32(&ext_dir.join("out_f0_f32.bin")), h, w, 3);
        let pt_f1 = chw_to_hwc(&read_f32(&ext_dir.join("out_f1_f32.bin")), h, w, 3);

        let paired = OpticalPairedRef {
            width: w as u32,
            height: h as u32,
            entity_id: 2,
            rgb: chw_to_hwc(&ref_rgb, h, w, 3),
            canonical_xyz: chw_to_hwc(&ref_xyz, h, w, 3),
            mask: ref_mask,
        };
        let spec = OpticalSessionSpec {
            width: w as u32,
            height: h as u32,
            mode: 0,
            nfe: Some(2),
            seed: 42,
            paired_refs: vec![paired],
            ..Default::default()
        };

        let d0_hwc = chw_to_hwc(&direct0, h, w, 3);
        let id0_hwc = chw_to_hwc(&idiff0, h, w, 3);
        let is0_hwc = chw_to_hwc(&ispec0, h, w, 3);
        let iv0_hwc = chw_to_hwc(&ivol0, h, w, 3);
        let ss0_hwc = chw_to_hwc(&isss0, h, w, 3);
        let al0_hwc = chw_to_hwc(&alb0, h, w, 3);
        let nr0_hwc = chw_to_hwc(&nrm0, h, w, 3);
        let pb0_hwc = chw_to_hwc(&pbr0, h, w, 4);
        let cx0_hwc = chw_to_hwc(&cxyz0, h, w, 3);
        let m1_hwc = chw_to_hwc(&motion1, h, w, 2);

        let f0_in = OpticalFrameCpuInputs {
            width: w as u32,
            height: h as u32,
            frame_index: 0,
            is_cut_or_seek: true,
            base_is_beauty: false,
            base_rgb: &d0_hwc,
            indirect_diffuse: Some(&id0_hwc),
            indirect_specular: Some(&is0_hwc),
            volume_radiance: Some(&iv0_hwc),
            sss_radiance: Some(&ss0_hwc),
            albedo: Some(&al0_hwc),
            normals_cam: Some(&nr0_hwc),
            depth: Some(&depth0),
            pbr: Some(&pb0_hwc),
            motion_bwd: None,
            disocclusion: Some(&dis0),
            canonical_xyz: Some(&cx0_hwc),
            entity_id: Some(&ent0),
            footage_rgb: None,
            footage_alpha: None,
            precision: None,
            anisotropy: None,
            fixed_noise: Some(&noise0),
            nfe_override: Some(2),
        };
        let f1_in = OpticalFrameCpuInputs {
            frame_index: 1,
            is_cut_or_seek: false,
            motion_bwd: Some(&m1_hwc),
            disocclusion: Some(&dis1),
            fixed_noise: Some(&noise1),
            ..f0_in
        };

        let mut cpu_sess = rt_ext.open_session(None, &spec).expect("cpu sess");
        let c0 = cpu_sess.refine_cpu(&f0_in).expect("c0").hdr_rgb;
        let c1 = cpu_sess.refine_cpu(&f1_in).expect("c1").hdr_rgb;
        let err_c0 = rel_l2(&c0, &pt_f0);
        let err_c1 = rel_l2(&c1, &pt_f1);
        eprintln!("[PyTorch wave5a_full CPU] f0={err_c0:.3e}, f1={err_c1:.3e}");
        assert!(err_c0 < 1e-5, "wave5a CPU f0 rel_l2={err_c0:.3e}");
        assert!(err_c1 < 1e-5, "wave5a CPU f1 rel_l2={err_c1:.3e}");

        if let Some(gpu) = gpu_opt {
            let mut gpu_sess = rt_ext.open_session(Some(gpu), &spec).expect("gpu sess");
            let g0 = run_gpu_from_cpu_inputs(gpu, gpu_sess.as_mut(), &f0_in);
            let g1 = run_gpu_from_cpu_inputs(gpu, gpu_sess.as_mut(), &f1_in);
            let err_g0 = rel_l2(&g0, &pt_f0);
            let err_g1 = rel_l2(&g1, &pt_f1);
            let err_cg0 = rel_l2(&g0, &c0);
            let err_cg1 = rel_l2(&g1, &c1);
            eprintln!(
                "[PyTorch wave5a_full GPU] GPU<->PT=({err_g0:.3e}, {err_g1:.3e}), GPU<->CPU=({err_cg0:.3e}, {err_cg1:.3e})"
            );
            assert!(err_g0 < 1e-4 && err_g1 < 1e-4, "wave5a GPU<->PT failed");
            assert!(err_cg0 < 1e-4 && err_cg1 < 1e-4, "wave5a GPU<->CPU failed");
        }
    }
}

/// Gate 6 (NON-SKIPPED): Full-AOV CPU <-> Lavapipe WGPU parity covering ALL 8 Wave 5A parity items:
/// 35 AOV channels, CanonicalRefFusion (2 entities), Metric-Nyquist EWA + Dual Woodbury PCG + GN retract
/// + hard_lock, init_noise_sigma + 2-frame Lagrangian noise/memory warp w/ disocclusion, trust [walled, open_sky]
/// + nothing open-sky mask, and midpoint/heun/euler solvers (projects_once true & false, surface_light true & false).
fn require_gpu_when_software() -> Option<&'static gauge_gpu::Gpu> {
    let gpu = gauge_gpu::shared();
    if gpu.is_none() && std::env::var("GAUGE_GPU").ok().as_deref() == Some("software") {
        panic!("Gate 6: GAUGE_GPU=software was set, but gauge_gpu::shared() returned None");
    }
    gpu
}

#[test]
fn full_aov_cpu_gpu_parity() {
    let Some(gpu) = require_gpu_when_software() else {
        eprintln!("[skip] no wgpu device (set WGPU_BACKEND=vulkan GAUGE_GPU=software)");
        return;
    };

    let (w, h) = (24usize, 16usize);
    let hw = w * h;

    // Synthesize rich non-trivial AOV scene with open sky (top 2 rows), hard-locked observed region,
    // sub-Nyquist anisotropic observed region, 2 canonical entities, non-zero flow, and disocclusion.
    let mut base_rgb = vec![0.0f32; hw * 3];
    let mut idiff = vec![0.0f32; hw * 3];
    let mut ispec = vec![0.0f32; hw * 3];
    let mut ivol = vec![0.0f32; hw * 3];
    let mut isss = vec![0.0f32; hw * 3];
    let mut albedo = vec![0.0f32; hw * 3];
    let mut pbr = vec![0.0f32; hw * 4];
    let mut depth = vec![0.0f32; hw];
    let mut normals = vec![0.0f32; hw * 3];
    let mut motion = vec![0.0f32; hw * 2];
    let mut disocc = vec![0.0f32; hw];
    let mut canon = vec![f32::NAN; hw * 3];
    let mut entity_id = vec![0u32; hw];
    let mut footage = vec![0.0f32; hw * 3];
    let mut f_alpha = vec![0.0f32; hw];
    let mut prec = vec![0.0f32; hw];
    let mut aniso = vec![0.0f32; hw * 3];

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            if y < 2 {
                // Open sky with nothing drawn: depth=0, base=0, prec=0, footage_alpha=0 -> nothing mask!
                depth[i] = 0.0;
                albedo[3 * i..3 * i + 3].copy_from_slice(&[0.5, 0.5, 0.5]);
                aniso[3 * i..3 * i + 3].copy_from_slice(&[1.0, 0.0, 1.0]);
                continue;
            }
            depth[i] = 1.5 + 3.0 * fy + 0.4 * (fx * std::f32::consts::TAU).sin();
            base_rgb[3 * i] = 0.25 + 0.8 * fx;
            base_rgb[3 * i + 1] = 0.2 + 0.6 * fy;
            base_rgb[3 * i + 2] = 0.15 + 0.5 * (fx + fy);
            idiff[3 * i] = 0.08 * (1.0 + fx);
            idiff[3 * i + 1] = 0.06 * (1.0 + fy);
            idiff[3 * i + 2] = 0.05;
            ispec[3 * i] = 0.04 * fy;
            ispec[3 * i + 1] = 0.03 * fx;
            ispec[3 * i + 2] = 0.02;
            ivol[3 * i] = 0.02;
            ivol[3 * i + 1] = 0.015;
            ivol[3 * i + 2] = 0.01;
            isss[3 * i] = 0.03 * fx;
            isss[3 * i + 1] = 0.01;
            isss[3 * i + 2] = 0.005;
            albedo[3 * i] = 0.4 + 0.4 * fx;
            albedo[3 * i + 1] = 0.3 + 0.5 * fy;
            albedo[3 * i + 2] = 0.5;
            pbr[4 * i] = 0.2 + 0.6 * fx;
            pbr[4 * i + 1] = if x % 3 == 0 { 0.8 } else { 0.1 };
            pbr[4 * i + 2] = 0.85;
            pbr[4 * i + 3] = 0.05 * fy;
            let nx = (fx - 0.5) * 0.6;
            let ny = (fy - 0.5) * 0.6;
            let nz = -(1.0 - nx * nx - ny * ny).max(0.01).sqrt();
            normals[3 * i..3 * i + 3].copy_from_slice(&[nx, ny, nz]);
            motion[2 * i] = 1.25 * (fx - 0.5);
            motion[2 * i + 1] = -0.75 * (fy - 0.5);
            disocc[i] = if x == 12 { 0.85 } else { 0.05 };
            canon[3 * i] = fx - 0.5;
            canon[3 * i + 1] = fy - 0.5;
            canon[3 * i + 2] = 0.1 * (fx - fy);
            entity_id[i] = if x < w / 2 { 1 } else { 2 };
            footage[3 * i] = base_rgb[3 * i] * 1.08 + 0.03;
            footage[3 * i + 1] = base_rgb[3 * i + 1] * 0.96 + 0.02;
            footage[3 * i + 2] = base_rgb[3 * i + 2] * 1.04 + 0.01;

            if (4..8).contains(&y) && (2..10).contains(&x) {
                // Hard-locked observed pixels (prec >= 5.0, isotropic G=I -> lam_min = 1.0)
                f_alpha[i] = 1.0;
                prec[i] = 20.0;
                aniso[3 * i..3 * i + 3].copy_from_slice(&[1.0, 0.0, 1.0]);
            } else if (8..14).contains(&y) && (10..20).contains(&x) {
                // Sub-Nyquist anisotropic observed pixels (prec >= 5.0, lam_min < 1 -> EWA + Woodbury + GN)
                f_alpha[i] = 0.9;
                prec[i] = 12.0;
                aniso[3 * i..3 * i + 3].copy_from_slice(&[0.75, 0.12, 0.30]);
            } else {
                f_alpha[i] = 0.0;
                prec[i] = 0.0;
                aniso[3 * i..3 * i + 3].copy_from_slice(&[1.0, 0.0, 1.0]);
            }
        }
    }

    let paired_refs = vec![
        OpticalPairedRef {
            width: w as u32,
            height: h as u32,
            entity_id: 1,
            rgb: base_rgb.iter().map(|&v| v * 1.15).collect(),
            canonical_xyz: canon.clone(),
            mask: vec![1.0; hw],
        },
        OpticalPairedRef {
            width: w as u32,
            height: h as u32,
            entity_id: 2,
            rgb: base_rgb.iter().map(|&v| v * 0.85 + 0.05).collect(),
            canonical_xyz: canon.clone(),
            mask: vec![1.0; hw],
        },
    ];

    struct ParityConfig<'a> {
        label: &'a str,
        sampler: &'a str,
        project_once: bool,
        surface_light: bool,
        noise_sigma: f32,
        trust: [f32; 2],
    }
    let configs = [
        ParityConfig {
            label: "heun_po_surf_noise_trust",
            sampler: "heun",
            project_once: true,
            surface_light: true,
            noise_sigma: 0.06,
            trust: [0.65, 0.25],
        },
        ParityConfig {
            label: "midpoint_fullproj_nosurf",
            sampler: "midpoint",
            project_once: false,
            surface_light: false,
            noise_sigma: 0.05,
            trust: [0.80, 0.40],
        },
        ParityConfig {
            label: "euler_po_surf_nonoise",
            sampler: "euler",
            project_once: true,
            surface_light: true,
            noise_sigma: 0.0,
            trust: [1.0, 1.0],
        },
    ];

    for ParityConfig {
        label,
        sampler,
        project_once,
        surface_light,
        noise_sigma,
        trust,
    } in configs
    {
        let mut cfg = GlintConfig::sized(8, 1);
        cfg.sampler_method = sampler.to_owned();
        cfg.project_once = project_once;
        cfg.surface_light = surface_light;
        cfg.init_noise_sigma = noise_sigma;
        cfg.trust = trust;
        cfg.use_canonical_refs = true;
        cfg.use_fno_bottleneck = true;
        cfg.gn_retract_steps = 1;
        cfg.nfe_steps = 2;

        let cap = build_glint_0003_capsule(&format!("gauge.glint.{label}"), &cfg, false, false, 77)
            .expect("build capsule");
        let rt = GlintRuntime::from_capsule(Arc::new(cap), None).expect("runtime");

        let spec = OpticalSessionSpec {
            width: w as u32,
            height: h as u32,
            mode: 0,
            nfe: Some(2),
            seed: 12345,
            preserve_observed_min_precision: 5.0,
            use_metric_nyquist_gating: true,
            paired_refs: paired_refs.clone(),
        };

        let mut cpu_sess = rt.open_session(None, &spec).expect("cpu session");
        let mut gpu_sess = rt.open_session(Some(gpu), &spec).expect("gpu session");

        // Run 2 consecutive frames to test causal feature warp + Lagrangian noise transport!
        for frame_idx in 0u64..2 {
            let inp = OpticalFrameCpuInputs {
                width: w as u32,
                height: h as u32,
                frame_index: frame_idx,
                is_cut_or_seek: frame_idx == 0,
                base_is_beauty: false,
                base_rgb: &base_rgb,
                indirect_diffuse: Some(&idiff),
                indirect_specular: Some(&ispec),
                volume_radiance: Some(&ivol),
                sss_radiance: Some(&isss),
                albedo: Some(&albedo),
                normals_cam: Some(&normals),
                depth: Some(&depth),
                pbr: Some(&pbr),
                motion_bwd: Some(&motion),
                disocclusion: Some(&disocc),
                canonical_xyz: Some(&canon),
                entity_id: Some(&entity_id),
                footage_rgb: Some(&footage),
                footage_alpha: Some(&f_alpha),
                precision: Some(&prec),
                anisotropy: Some(&aniso),
                fixed_noise: None,
                nfe_override: Some(2),
            };
            let cpu_out = cpu_sess.refine_cpu(&inp).expect("cpu refine");
            assert!(
                !cpu_out.stats.guard_fallback,
                "[{label} f{frame_idx}] healthy capsule unexpectedly triggered Adelic guard"
            );
            let gpu_rgb = run_gpu_from_cpu_inputs(gpu, gpu_sess.as_mut(), &inp);
            let err = rel_l2(&gpu_rgb, &cpu_out.hdr_rgb);
            eprintln!("[Gate 6 {label} f{frame_idx}] CPU<->GPU rel_l2={err:.3e}");
            assert!(
                err < 1e-4,
                "Gate 6 [{label} f{frame_idx}] CPU<->GPU parity rel_l2={err:.3e} >= 1e-4"
            );

            // Verify open-sky `nothing` rows (y < 2) remain strictly 0.0 on BOTH CPU & GPU!
            for y in 0..2 {
                for x in 0..w {
                    let i = y * w + x;
                    for ch in 0..3 {
                        assert_eq!(cpu_out.hdr_rgb[3 * i + ch], 0.0);
                        assert_eq!(gpu_rgb[3 * i + ch], 0.0);
                    }
                }
            }

            // Verify hard-locked pixels match footage bit-for-bit on BOTH CPU & GPU!
            for y in 4..8 {
                for x in 2..10 {
                    let i = y * w + x;
                    for ch in 0..3 {
                        let expected = footage[3 * i + ch];
                        assert!(
                            (cpu_out.hdr_rgb[3 * i + ch] - expected).abs() < 1e-6,
                            "CPU hard_lock drift"
                        );
                        assert!(
                            (gpu_rgb[3 * i + ch] - expected).abs() < 1e-6,
                            "GPU hard_lock drift"
                        );
                    }
                }
            }
        }
    }
}

/// Gate 6B (NON-SKIPPED): Verify Spec E Tier-2 GLINT Adelic/Radiometric Runtime Guard on BOTH
/// CPU and Zero-Copy WGPU (radiometric 16x blow-up & Fisher-exposure residual violations fall back
/// cleanly to analytical `L_init` with zero temporal contamination).
#[test]
fn tier2_adelic_radiometric_guard_cpu_and_gpu() {
    let mut cfg = GlintConfig::sized(8, 1);
    cfg.init_noise_sigma = 0.0;
    cfg.surface_light = false;
    cfg.nfe_steps = 1;
    cfg.gn_retract_steps = 0;

    let cap = build_glint_0003_capsule("gauge.glint.blowup", &cfg, false, false, 99).unwrap();
    // Construct an adversarial capsule whose `out_proj.bias` forces a 100x radiometric blow-up!
    let mut builder =
        gauge_gmdl::ModelCapsule::builder("gauge.glint.blowup", "0003", "glint").with_config(&cfg);
    for t in &cap.manifest.tensors {
        let mut vals = cap.tensor_f32(&t.name).unwrap();
        if t.name == "out_proj.bias" {
            vals.fill(8.0); // exp(8) - 1 ≈ 2980 >> 16 * mean(L_init)
        }
        builder = builder.add_tensor_f32(t.name.clone(), t.shape.clone(), &vals);
    }
    let bad_cap = builder.build().unwrap();
    let rt = GlintRuntime::from_capsule(Arc::new(bad_cap), None).unwrap();

    let (w, h) = (16usize, 12usize);
    let hw = w * h;
    let base_rgb: Vec<f32> = (0..(hw * 3))
        .map(|i| 0.15 + 0.25 * ((i as f32) * 0.13).sin().abs())
        .collect();
    let spec = OpticalSessionSpec {
        width: w as u32,
        height: h as u32,
        nfe: Some(1),
        ..Default::default()
    };
    let inp = OpticalFrameCpuInputs {
        width: w as u32,
        height: h as u32,
        frame_index: 0,
        is_cut_or_seek: true,
        base_is_beauty: false,
        base_rgb: &base_rgb,
        indirect_diffuse: None,
        indirect_specular: None,
        volume_radiance: None,
        sss_radiance: None,
        albedo: None,
        normals_cam: None,
        depth: None,
        pbr: None,
        motion_bwd: None,
        disocclusion: None,
        canonical_xyz: None,
        entity_id: None,
        footage_rgb: None,
        footage_alpha: None,
        precision: None,
        anisotropy: None,
        fixed_noise: None,
        nfe_override: Some(1),
    };

    // 1. CPU guard check
    let mut cpu_sess = rt.open_session(None, &spec).unwrap();
    let cpu_out = cpu_sess.refine_cpu(&inp).unwrap();
    assert!(
        cpu_out.stats.guard_fallback && cpu_out.stats.zero_model_passthrough,
        "CPU Tier-2 Adelic guard must trip on 16x blow-up"
    );
    assert!(
        rel_l2(&cpu_out.hdr_rgb, &base_rgb) < 1e-6,
        "CPU Tier-2 Adelic guard must return clean L_init"
    );

    // 2. GPU guard check (Zero-Copy fallback inside command buffer)
    if let Some(gpu) = require_gpu_when_software() {
        let mut gpu_sess = rt.open_session(Some(gpu), &spec).unwrap();
        let gpu_rgb = run_gpu_from_cpu_inputs(gpu, gpu_sess.as_mut(), &inp);
        let err = rel_l2(&gpu_rgb, &base_rgb);
        eprintln!("[Gate 6B Tier-2 Adelic Guard GPU blow-up] fallback vs L_init rel_l2={err:.3e}");
        assert!(
            err < 1e-6,
            "GPU Tier-2 Adelic guard must return clean L_init, got rel_l2={err:.3e}"
        );
    }

    // 3a. Verify .gmdl capsule itself rejects literal non-finite weights at build/load time.
    let mut bad_nan_builder =
        gauge_gmdl::ModelCapsule::builder("gauge.glint.nan", "0003", "glint").with_config(&cfg);
    for t in &cap.manifest.tensors {
        let mut vals = cap.tensor_f32(&t.name).unwrap();
        if t.name == "out_proj.bias" {
            vals[0] = f32::NAN;
        }
        bad_nan_builder = bad_nan_builder.add_tensor_f32(t.name.clone(), t.shape.clone(), &vals);
    }
    assert!(
        bad_nan_builder.build().is_err(),
        ".gmdl must reject non-finite tensor weights"
    );

    // 3b. Finite extreme weights (1e38) overflowing to Inf/NaN at runtime trip guard on CPU & GPU.
    let mut ovf_builder =
        gauge_gmdl::ModelCapsule::builder("gauge.glint.ovf", "0003", "glint").with_config(&cfg);
    for t in &cap.manifest.tensors {
        let mut vals = cap.tensor_f32(&t.name).unwrap();
        if t.name == "out_proj.weight" {
            vals.fill(1e38);
        }
        ovf_builder = ovf_builder.add_tensor_f32(t.name.clone(), t.shape.clone(), &vals);
    }
    let ovf_rt = GlintRuntime::from_capsule(Arc::new(ovf_builder.build().unwrap()), None).unwrap();
    let mut ovf_cpu = ovf_rt.open_session(None, &spec).unwrap();
    let ovf_cpu_out = ovf_cpu.refine_cpu(&inp).unwrap();
    assert!(
        ovf_cpu_out.stats.guard_fallback && ovf_cpu_out.stats.zero_model_passthrough,
        "CPU Tier-2 Adelic guard must trip on runtime Inf/NaN overflow"
    );
    assert!(rel_l2(&ovf_cpu_out.hdr_rgb, &base_rgb) < 1e-6);
    if let Some(gpu) = require_gpu_when_software() {
        let mut ovf_gpu = ovf_rt.open_session(Some(gpu), &spec).unwrap();
        let gpu_rgb = run_gpu_from_cpu_inputs(gpu, ovf_gpu.as_mut(), &inp);
        assert!(
            rel_l2(&gpu_rgb, &base_rgb) < 1e-6,
            "GPU Tier-2 Adelic guard must fall back cleanly to L_init on runtime Inf/NaN overflow"
        );
    }

    // 4. Adversarial Fisher-exposure observation residual (> 5e-2) without retraction
    let mut obs_cfg = cfg.clone();
    obs_cfg.proj_lock_stiffness = 0.01; // weak lock + 0 GN retract steps -> large observation residual > 5e-2
    let mut obs_builder2 =
        gauge_gmdl::ModelCapsule::builder("gauge.glint.obs_viol", "0003", "glint")
            .with_config(&obs_cfg);
    for t in &cap.manifest.tensors {
        let mut vals = cap.tensor_f32(&t.name).unwrap();
        if t.name == "out_proj.bias" {
            vals.fill(1.2);
        }
        obs_builder2 = obs_builder2.add_tensor_f32(t.name.clone(), t.shape.clone(), &vals);
    }
    let obs_rt = GlintRuntime::from_capsule(Arc::new(obs_builder2.build().unwrap()), None).unwrap();
    let footage = base_rgb.clone();
    let prec = vec![20.0f32; hw];
    let mut aniso = vec![0.0f32; hw * 3];
    for i in 0..hw {
        aniso[3 * i] = 0.7;
        aniso[3 * i + 2] = 0.3;
    }
    let obs_spec = OpticalSessionSpec {
        width: w as u32,
        height: h as u32,
        nfe: Some(1),
        preserve_observed_min_precision: 5.0,
        use_metric_nyquist_gating: true,
        ..Default::default()
    };
    let obs_inp = OpticalFrameCpuInputs {
        footage_rgb: Some(&footage),
        precision: Some(&prec),
        anisotropy: Some(&aniso),
        ..inp
    };
    let mut obs_cpu = obs_rt.open_session(None, &obs_spec).unwrap();
    let obs_cpu_out = obs_cpu.refine_cpu(&obs_inp).unwrap();
    assert!(
        obs_cpu_out.stats.guard_fallback && obs_cpu_out.stats.zero_model_passthrough,
        "CPU Tier-2 Adelic guard must trip when Fisher-exposure obs residual > 5e-2"
    );
    assert!(rel_l2(&obs_cpu_out.hdr_rgb, &base_rgb) < 1e-6);
    if let Some(gpu) = require_gpu_when_software() {
        let mut obs_gpu = obs_rt.open_session(Some(gpu), &obs_spec).unwrap();
        let gpu_rgb = run_gpu_from_cpu_inputs(gpu, obs_gpu.as_mut(), &obs_inp);
        assert!(
            rel_l2(&gpu_rgb, &base_rgb) < 1e-6,
            "GPU Tier-2 Adelic guard must fall back cleanly to L_init on obs residual > 5e-2"
        );
    }
}

/// Gate 6C (NON-SKIPPED): Verify Zero-Copy `SurfaceAovsOnGpu` band unpacking inside `refine_gpu`
/// matches CPU `refine_cpu` fed the exact readback `SurfaceAovs`.
#[test]
fn surface_aovs_on_gpu_band_unpack_parity() {
    let Some(gpu) = require_gpu_when_software() else {
        eprintln!("[skip] no wgpu device (set WGPU_BACKEND=vulkan GAUGE_GPU=software)");
        return;
    };
    let (w, h) = (16u32, 16u32);
    let hw = (w * h) as usize;

    // Rasterize one front-facing triangle on GPU via bin_meshes + vis_emit_aovs
    let stride = gauge_gpu::depth::RASTER_STRIDE as usize;
    let mut tris = vec![0.0f32; stride];
    // 2x subsampled coordinates: covers triangle spanning pixels (2,2)-(14,2)-(8,14)
    tris[0] = 4.0;
    tris[1] = 4.0;
    tris[2] = 0.5;
    tris[3] = 28.0;
    tris[4] = 4.0;
    tris[5] = 0.5;
    tris[6] = 16.0;
    tris[7] = 28.0;
    tris[8] = 0.5;
    // Normals pointing toward camera (-Z)
    for k in 0..3 {
        tris[9 + k * 3 + 2] = -1.0;
    }
    tris[21] = 2.0; // entity = 1
    tris[22] = (28.0 - 4.0) * (28.0 - 4.0); // positive area
    tris[23] = 7.0; // owns all edges

    let camera = gauge_gpu::optical::SurfaceCamera {
        right: [1.0, 0.0, 0.0],
        down: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
        focal: 16.0,
        center: [8.0, 8.0],
        eye: [0.0, 0.0, 0.0],
        height: 1.0,
        next: None,
    };

    let mut cfg = GlintConfig::sized(8, 1);
    cfg.init_noise_sigma = 0.0;
    cfg.nfe_steps = 2;
    let cap = build_glint_0003_capsule("gauge.glint.surfaov", &cfg, false, false, 31).unwrap();
    let rt = GlintRuntime::from_capsule(Arc::new(cap), None).unwrap();
    let spec = OpticalSessionSpec {
        width: w,
        height: h,
        nfe: Some(2),
        ..Default::default()
    };

    let base_rgb: Vec<f32> = (0..(hw * 3))
        .map(|i| 0.2 + 0.5 * ((i as f32) * 0.09).sin().abs())
        .collect();

    let mut frame = gpu.frame();
    let binned = frame
        .bin_meshes(
            &tris,
            gauge_gpu::depth::RASTER_STRIDE,
            (w, h),
            (4, 64),
            None,
            &[],
        )
        .expect("bin_meshes");
    let surf_gpu = frame
        .vis_emit_aovs(&binned, None, &camera)
        .expect("vis_emit_aovs");
    let surf_cpu = frame
        .read_surface_aovs(&surf_gpu)
        .expect("read_surface_aovs");

    // Extract CPU depth, normals, entity_id from readback SurfaceAovs
    let mut depth = vec![0.0f32; hw];
    let mut normals = vec![0.0f32; hw * 3];
    let mut entity_id = vec![0u32; hw];
    for y in 0..(h as usize) {
        for x in 0..(w as usize) {
            let idx = y * (w as usize) + x;
            let sp = surf_cpu.at(x, y);
            if let Some(ent) = sp.entity {
                depth[idx] = sp.depth;
                normals[3 * idx..3 * idx + 3].copy_from_slice(&sp.normal);
                entity_id[idx] = ent + 1;
            }
        }
    }
    assert!(
        depth.iter().any(|&d| d > 0.0),
        "expected rasterized triangle hits in SurfaceAovs"
    );

    let mut cpu_sess = rt.open_session(None, &spec).unwrap();
    let cpu_out = cpu_sess
        .refine_cpu(&OpticalFrameCpuInputs {
            width: w,
            height: h,
            frame_index: 0,
            is_cut_or_seek: true,
            base_is_beauty: false,
            base_rgb: &base_rgb,
            indirect_diffuse: None,
            indirect_specular: None,
            volume_radiance: None,
            sss_radiance: None,
            albedo: None,
            normals_cam: Some(&normals),
            depth: Some(&depth),
            pbr: None,
            motion_bwd: None,
            disocclusion: None,
            canonical_xyz: None,
            entity_id: Some(&entity_id),
            footage_rgb: None,
            footage_alpha: None,
            precision: None,
            anisotropy: None,
            fixed_noise: None,
            nfe_override: Some(2),
        })
        .unwrap();

    // Re-emit on fresh GPU frame and pass SurfaceAovsOnGpu directly to refine_gpu (Zero-Copy!)
    let mut frame2 = gpu.frame();
    let binned2 = frame2
        .bin_meshes(
            &tris,
            gauge_gpu::depth::RASTER_STRIDE,
            (w, h),
            (4, 64),
            None,
            &[],
        )
        .expect("bin_meshes2");
    let surf_gpu2 = frame2
        .vis_emit_aovs(&binned2, None, &camera)
        .expect("vis_emit_aovs2");
    let base_pic = upload_rgb_hwc(&mut frame2, &base_rgb, w, h);
    let dst_pic = frame2.take(w, h);
    let mut gpu_sess = rt.open_session(Some(gpu), &spec).unwrap();
    gpu_sess
        .refine_gpu(
            gpu,
            frame2.encoder_mut(),
            &OpticalFrameGpuInputs {
                width: w,
                height: h,
                frame_index: 0,
                is_cut_or_seek: true,
                base_is_beauty: false,
                base_radiance: &base_pic.view,
                indirect_diffuse: None,
                indirect_specular: None,
                volume_radiance: None,
                sss_radiance: None,
                albedo: None,
                pbr: None,
                depth: None,
                normals: None,
                motion_bwd: None,
                ids: None,
                footage_rgb: None,
                footage_alpha: None,
                precision: None,
                anisotropy: None,
                disocclusion: None,
                canonical_xyz: None,
                entity_id: None,
                surface_aovs: Some(&surf_gpu2),
                fixed_noise: None,
                nfe_override: Some(2),
            },
            &dst_pic.view,
        )
        .expect("refine_gpu with SurfaceAovsOnGpu");
    let gpu_rgb = read_rgb_hwc(frame2, &dst_pic);
    let err = rel_l2(&gpu_rgb, &cpu_out.hdr_rgb);
    eprintln!("[Gate 6C SurfaceAovsOnGpu band unpack] CPU<->GPU rel_l2={err:.3e}");
    assert!(
        err < 1e-4,
        "SurfaceAovsOnGpu unpack parity rel_l2={err:.3e}"
    );
}
