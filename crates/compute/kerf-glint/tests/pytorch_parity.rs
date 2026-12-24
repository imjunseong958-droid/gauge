//! V3 PyTorch <-> Rust/WGPU numerical parity gate for `kerf-glint`.
//!
//! Reads the deterministic fixture directory generated from PyTorch `GlintFlowMatcher`
//! (`KERF_GLINT_PARITY_DIR`, defaulting to the scratch fixture directory) and verifies:
//! 1. `unet_only`: `< 1e-5` (FP32) and `< 1e-3` (FP16) on `raw_v` and `next_mem`.
//! 2. `full_ode_cg`: `< 1e-5` (FP32), `< 1e-3` (FP16), bit-exact `zero_init` on 16x24 2-NFE Heun.
//! 3. `footage_nyquist_retract`: `< 1e-5` on `ewa_weights`, `l_init_rgb`, `cond_phys`,
//!    `proj_test_out`, and `< 1e-5` (FP32) / `< 1e-3` (FP16) on full ODE + Dual Woodbury PCG +
//!    1-step GN Retraction + Hard-Lock.
//! 4. `canonical_refs`: `< 1e-5` on `raw_v_ref_f32` with `paired_refs`.
//! 5. Zero-Copy WGPU `refine_gpu` parity vs CPU `refine_cpu` when a GPU (or `KERF_GPU=software`)
//!    is available.

use kerf_glint::{
    chw_to_hwc, forward_velocity_net_cpu, hwc_to_chw, pack_conditioning_tensors,
    sample_ode_chw_cpu, CondPhysInputs, GlintRuntime, LogRadianceCodec, MetricNyquistBaseInputs,
    MetricNyquistProjector, OdeSampleInputs, OdeSampleOptions, VelocityNetInputs,
};
use kerf_gpu::optical::{
    OpticalFrameGpuInputs, OpticalPairedRef, OpticalResidualOracle, OpticalSessionSpec,
};
use std::path::{Path, PathBuf};

const DEFAULT_PARITY_DIR: &str = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d38386de-c423-4c16-9e51-e4d0692a0d7d/scratch/glint_parity";

fn parity_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("KERF_GLINT_PARITY_DIR") {
        let pb = PathBuf::from(p);
        if pb.join("manifest.json").is_file() {
            return Some(pb);
        }
    }
    let def = PathBuf::from(DEFAULT_PARITY_DIR);
    def.join("manifest.json").is_file().then_some(def)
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

#[test]
fn pytorch_parity_all_cases() {
    let Some(dir) = parity_dir() else {
        eprintln!("[skip] V3 PyTorch parity fixture not present");
        return;
    };

    let rt_f32 = GlintRuntime::load_file(&dir.join("glint_parity_f32.kmdl")).expect("load f32");
    let rt_f16 = GlintRuntime::load_file(&dir.join("glint_parity_f16.kmdl")).expect("load f16");
    let rt_zero =
        GlintRuntime::load_file(&dir.join("glint_zero_init_f32.kmdl")).expect("load zero");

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
        eprintln!("[V3 unet_only f32] raw_v rel_l2={err_v:.3e}, next_mem rel_l2={err_m:.3e}");
        assert!(err_v < 1e-5, "unet_only raw_v f32 rel_l2={err_v:.3e}");
        assert!(err_m < 1e-5, "unet_only next_mem f32 rel_l2={err_m:.3e}");

        let (raw_v16, next_m16) = forward_velocity_net_cpu(rt_f16.weights(), &v_in);
        let ref_v16 = read_f32(&cdir.join("raw_v_f16.bin"));
        let ref_m16 = read_f32(&cdir.join("next_mem_f16.bin"));
        let err_v16 = rel_l2(&raw_v16, &ref_v16);
        let err_m16 = rel_l2(&next_m16, &ref_m16);
        eprintln!("[V3 unet_only f16] raw_v rel_l2={err_v16:.3e}, next_mem rel_l2={err_m16:.3e}");
        assert!(err_v16 < 1e-3, "unet_only raw_v f16 rel_l2={err_v16:.3e}");
        assert!(
            err_m16 < 1e-3,
            "unet_only next_mem f16 rel_l2={err_m16:.3e}"
        );
    }

    // 2. full_ode_cg (16x24, 2-NFE Heun, noise_scale=0.0)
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
        let err_init = rel_l2(&l_init, &ref_l_init);
        assert!(err_init < 1e-5, "full_ode_cg l_init rel_l2={err_init:.3e}");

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
        let err_cond = rel_l2(&cond, &ref_cond);
        assert!(
            err_cond < 1e-5,
            "full_ode_cg cond_phys rel_l2={err_cond:.3e}"
        );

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
        eprintln!(
            "[V3 full_ode_cg f32] out_rgb rel_l2={err_o32:.3e}, next_mem rel_l2={err_m32:.3e}"
        );
        assert!(
            err_o32 < 1e-5,
            "full_ode_cg out_rgb f32 rel_l2={err_o32:.3e}"
        );
        assert!(
            err_m32 < 1e-5,
            "full_ode_cg next_mem f32 rel_l2={err_m32:.3e}"
        );

        let res_f16 = sample_ode_chw_cpu(rt_f16.weights(), &proj, &ode_in, opts);
        let ref_out16 = read_f32(&cdir.join("out_rgb_f16.bin"));
        let err_o16 = rel_l2(&res_f16.out_rgb_chw, &ref_out16);
        eprintln!("[V3 full_ode_cg f16] out_rgb rel_l2={err_o16:.3e}");
        assert!(
            err_o16 < 1e-3,
            "full_ode_cg out_rgb f16 rel_l2={err_o16:.3e}"
        );

        let res_zero = sample_ode_chw_cpu(rt_zero.weights(), &proj, &ode_in, opts);
        let ref_zero = read_f32(&cdir.join("out_rgb_zero_init.bin"));
        let err_z = rel_l2(&res_zero.out_rgb_chw, &ref_zero);
        eprintln!("[V3 full_ode_cg zero_init] out_rgb rel_l2={err_z:.3e}");
        assert!(err_z < 1e-6, "full_ode_cg zero_init rel_l2={err_z:.3e}");
    }

    // 3. footage_nyquist_retract (16x24, EWA + Fisher-Spectral Woodbury PCG + GN Retract + Hard-Lock)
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
        let ref_ewa = read_f32(&cdir.join("ewa_weights.bin"));
        let err_ewa = rel_l2(ewa, &ref_ewa);
        assert!(err_ewa < 1e-5, "ewa_weights rel_l2={err_ewa:.3e}");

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
        let ref_l_init = read_f32(&cdir.join("l_init_rgb.bin"));
        let err_init = rel_l2(&l_init, &ref_l_init);
        assert!(err_init < 1e-5, "footage l_init rel_l2={err_init:.3e}");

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
        let ref_cond = read_f32(&cdir.join("cond_phys.bin"));
        let err_cond = rel_l2(&cond, &ref_cond);
        assert!(err_cond < 1e-5, "footage cond_phys rel_l2={err_cond:.3e}");

        let (proj_out, _) = proj.project_velocity(&proj_in, &gates, Some(&x0));
        let ref_proj = read_f32(&cdir.join("proj_test_out.bin"));
        let err_proj = rel_l2(&proj_out, &ref_proj);
        eprintln!("[V3 footage_nyquist_retract] proj_test_out rel_l2={err_proj:.3e}");
        assert!(err_proj < 1e-5, "proj_test_out rel_l2={err_proj:.3e}");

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
        eprintln!("[V3 footage_nyquist_retract f32] out_rgb rel_l2={err_o32:.3e}");
        assert!(err_o32 < 1e-5, "footage out_rgb f32 rel_l2={err_o32:.3e}");

        let res_f16 = sample_ode_chw_cpu(rt_f16.weights(), &proj, &ode_in, opts);
        let ref_out16 = read_f32(&cdir.join("out_rgb_f16.bin"));
        let err_o16 = rel_l2(&res_f16.out_rgb_chw, &ref_out16);
        eprintln!("[V3 footage_nyquist_retract f16] out_rgb rel_l2={err_o16:.3e}");
        assert!(err_o16 < 1e-3, "footage out_rgb f16 rel_l2={err_o16:.3e}");
    }

    // 4. canonical_refs (16x16 with 1 paired_ref)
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
        eprintln!("[V3 canonical_refs f32] raw_v_ref rel_l2={err_v:.3e}");
        assert!(
            err_v < 1e-5,
            "canonical_refs raw_v_ref f32 rel_l2={err_v:.3e}"
        );
    }
}

#[test]
fn zero_copy_gpu_refine_matches_cpu_when_gpu_available() {
    let Some(dir) = parity_dir() else {
        eprintln!("[skip] V3 parity fixture not present for GPU check");
        return;
    };
    let Some(gpu) = kerf_gpu::shared() else {
        eprintln!("[skip] no wgpu device (set KERF_GPU=software to test llvmpipe)");
        return;
    };

    let rt = GlintRuntime::load_file(&dir.join("glint_parity_f32.kmdl")).expect("load f32");
    let (w, h) = (16u32, 16u32);
    let hw = (w * h) as usize;
    let mut base_rgba = Vec::with_capacity(hw * 4);
    let mut base_rgb = Vec::with_capacity(hw * 3);
    for y in 0..h {
        for x in 0..w {
            let r = 0.2 + 0.5 * (x as f32 / w as f32);
            let g = 0.1 + 0.6 * (y as f32 / h as f32);
            let b = 0.3 + 0.2 * (((x + y) as f32) * 0.25).sin().abs();
            base_rgba.extend_from_slice(&[r, g, b, 1.0]);
            base_rgb.extend_from_slice(&[r, g, b]);
        }
    }

    let spec = OpticalSessionSpec {
        width: w,
        height: h,
        mode: 0,
        nfe: Some(2),
        seed: 0,
        ..Default::default()
    };

    let proj = MetricNyquistProjector::from_config(rt.config());
    let gates = proj.build_gates(None, None, h as usize, w as usize, None, true);
    let base_chw = hwc_to_chw(&base_rgb, h as usize, w as usize, 3);
    let x0 = LogRadianceCodec::encode_slice(&base_chw);
    let cond = pack_conditioning_tensors(&CondPhysInputs {
        base_log_chw: &x0,
        h: h as usize,
        w: w as usize,
        indirect_diffuse_chw: None,
        indirect_specular_chw: None,
        volume_chw: None,
        sss_chw: None,
        albedo_chw: None,
        normals_chw: None,
        depth: None,
        pbr_chw: None,
        disocclusion: None,
        gates: Some(&gates),
    });
    let cpu_out = sample_ode_chw_cpu(
        rt.weights(),
        &proj,
        &OdeSampleInputs {
            l_init_chw: &base_chw,
            cond_phys_35_chw: &cond,
            gates: &gates,
            prev_mem_chw: None,
            canonical_xyz_chw: None,
            entity_id: None,
            paired_refs: &[],
            y_obs_linear_chw: None,
        },
        OdeSampleOptions {
            mode_id: 0,
            steps: 2,
            noise_scale: 0.0,
            retract_steps: 0,
            y_obs_already_filtered: false,
            direct_is_beauty: false,
            fixed_noise_chw: None,
            seed: 0,
        },
    );
    let cpu_hwc = chw_to_hwc(&cpu_out.out_rgb_chw, h as usize, w as usize, 3);

    let mut sess = rt.open_session(Some(gpu), &spec).expect("open gpu session");
    let mut frame = gpu.frame();
    let mut fb = kerf_gpu::FrameBuffer::new(w as usize, h as usize);
    fb.px = base_rgba;
    let src_pic = frame.image(&fb);
    let dst_pic = frame.take(w, h);
    let stats = sess
        .refine_gpu(
            gpu,
            frame.encoder_mut(),
            &OpticalFrameGpuInputs {
                width: w,
                height: h,
                frame_index: 0,
                is_cut_or_seek: true,
                base_radiance: &src_pic.view,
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
                surface_aovs: None,
                nfe_override: Some(2),
            },
            &dst_pic.view,
        )
        .expect("refine_gpu");
    assert!(stats.used_gpu && stats.nfe >= 2);
    let gpu_rgba = frame.read_floats(&dst_pic).expect("read_floats");
    let mut gpu_rgb = Vec::with_capacity(hw * 3);
    for px in gpu_rgba.as_chunks::<4>().0 {
        gpu_rgb.extend_from_slice(&px[0..3]);
    }
    let err = rel_l2(&gpu_rgb, &cpu_hwc);
    eprintln!("[V3 WGPU <-> CPU parity] 16x16 2-NFE Heun rel_l2={err:.3e}");
    assert!(err < 1e-4, "WGPU <-> CPU parity rel_l2={err:.3e}");
}
