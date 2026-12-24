//! GLINT 1–4 NFE Heun/Euler/Midpoint ODE Sampler, Stateful Causal Session (`GlintSession`),
//! and Zero-Copy WGPU delegation (`flow/gpu.rs`).

mod gpu;

pub(crate) use gpu::GlintGpuPipelines;

use crate::projector::{
    clean_finite, LogRadianceCodec, MetricNyquistBaseInputs, MetricNyquistGates,
    MetricNyquistProjector,
};
use crate::unet::{
    forward_velocity_net_cpu, pack_conditioning_tensors, warp_feature_backward,
    warp_unit_noise_backward, CondPhysInputs, VelocityNetInputs,
};
use crate::weights::GlintWeights;
use kerf_gpu::optical::{
    OpticalError, OpticalFrameCpuInputs, OpticalFrameCpuOutput, OpticalFrameGpuInputs,
    OpticalFrameStats, OpticalPairedRef, OpticalResidualSession, OpticalResult, OpticalSessionSpec,
};
use std::sync::Arc;

/// Deterministic SplitMix64 Box-Muller normal generator for reproducible noise draws.
pub(crate) struct NormalRng(u64);

impl NormalRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    pub(crate) fn fill_normal(&mut self, len: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let u1 = self.next_u01().clamp(1e-12, 1.0 - 1e-12);
            let u2 = self.next_u01();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            out.push((r * theta.cos()) as f32);
            if out.len() < len {
                out.push((r * theta.sin()) as f32);
            }
        }
        out
    }
}

/// Convert interleaved HWC `[H*W*C]` to planar CHW `[C*H*W]`.
pub fn hwc_to_chw(src: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
    let hw = h * w;
    let mut dst = vec![0.0f32; c * hw];
    for i in 0..hw {
        for ch in 0..c {
            dst[ch * hw + i] = src[i * c + ch];
        }
    }
    dst
}

/// Convert planar CHW `[C*H*W]` to interleaved HWC `[H*W*C]`.
pub fn chw_to_hwc(src: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
    let hw = h * w;
    let mut dst = vec![0.0f32; c * hw];
    for i in 0..hw {
        for ch in 0..c {
            dst[i * c + ch] = src[ch * hw + i];
        }
    }
    dst
}

/// Options for standalone CPU ODE sampling (used by [`GlintSession::refine_cpu`] and V3 parity).
#[derive(Clone, Copy, Debug)]
pub struct OdeSampleOptions<'a> {
    pub mode_id: usize,
    pub steps: usize,
    pub noise_scale: f32,
    pub retract_steps: usize,
    pub y_obs_already_filtered: bool,
    pub direct_is_beauty: bool,
    pub fixed_noise_chw: Option<&'a [f32]>,
    pub seed: u64,
}

/// Planar CHW inputs for [`sample_ode_chw_cpu`].
#[derive(Clone, Copy, Debug)]
pub struct OdeSampleInputs<'a> {
    pub l_init_chw: &'a [f32],
    pub cond_phys_35_chw: &'a [f32],
    pub gates: &'a MetricNyquistGates,
    pub prev_mem_chw: Option<&'a [f32]>,
    pub canonical_xyz_chw: Option<&'a [f32]>,
    pub entity_id: Option<&'a [u32]>,
    pub paired_refs: &'a [OpticalPairedRef],
    pub y_obs_linear_chw: Option<&'a [f32]>,
}

/// Result of [`sample_ode_chw_cpu`].
#[derive(Clone, Debug)]
pub struct OdeSampleOutput {
    pub out_rgb_chw: Vec<f32>,
    pub next_mem_chw: Vec<f32>,
    pub used_raw_noise_chw: Option<Vec<f32>>,
    pub nfe: u32,
    pub pcg_iters: u32,
    pub observed_pixels_locked: u64,
    pub guard_fallback: bool,
}

/// Exact CPU implementation of `GlintFlowMatcher.sample_ode` over planar CHW tensors.
pub fn sample_ode_chw_cpu(
    weights: &GlintWeights,
    projector: &MetricNyquistProjector,
    inputs: &OdeSampleInputs<'_>,
    opts: OdeSampleOptions<'_>,
) -> OdeSampleOutput {
    sample_ode_chw_cpu_inner(weights, projector, inputs, opts, None)
}

fn sample_ode_chw_cpu_inner(
    weights: &GlintWeights,
    projector: &MetricNyquistProjector,
    inputs: &OdeSampleInputs<'_>,
    opts: OdeSampleOptions<'_>,
    pre_drawn_eta2: Option<&[f32]>,
) -> OdeSampleOutput {
    let OdeSampleInputs {
        l_init_chw,
        cond_phys_35_chw,
        gates,
        prev_mem_chw,
        canonical_xyz_chw,
        entity_id,
        paired_refs,
        y_obs_linear_chw,
    } = *inputs;
    let cfg = &weights.cfg;
    let h = gates.h;
    let w = gates.w;
    let hw = h * w;
    let n3 = 3 * hw;
    let n_steps = opts.steps.max(1);
    let solver = cfg.sampler_method.to_ascii_lowercase();
    let projects_once = cfg.projects_once();
    let dt = 1.0f32 / (n_steps as f32);

    let x0 = LogRadianceCodec::encode_slice(l_init_chw);
    let mut total_pcg_iters = 0u32;

    let mask_nothing = |buf: &mut [f32]| {
        if let Some(nothing) = &gates.nothing {
            for ch in 0..3 {
                let off = ch * hw;
                for i in 0..hw {
                    if nothing[i] {
                        buf[off + i] = 0.0;
                    }
                }
            }
        }
    };

    let mut used_raw_noise = None;
    let mut x = if opts.noise_scale > 0.0 {
        let mut rng = NormalRng::new(opts.seed);
        let raw_eta1 = match opts.fixed_noise_chw {
            Some(n) => n.to_vec(),
            None => rng.fill_normal(n3),
        };
        let mut eps0 = if projects_once {
            projector.shape_noise(&raw_eta1, gates, Some(&x0))
        } else {
            let raw_eta2 = match pre_drawn_eta2 {
                Some(e2) if e2.len() == n3 => e2.to_vec(),
                _ => rng.fill_normal(n3),
            };
            let (e, iters) =
                projector.sample_bridge_noise_solved(&raw_eta1, &raw_eta2, gates, Some(&x0));
            total_pcg_iters += iters;
            e
        };
        used_raw_noise = Some(raw_eta1);
        mask_nothing(&mut eps0);
        (0..n3)
            .map(|i| x0[i] + opts.noise_scale * eps0[i])
            .collect::<Vec<f32>>()
    } else {
        x0.clone()
    };

    let mut eval_step = |x_cur: &[f32], t_scalar: f32| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (raw_out, mem_cur) = forward_velocity_net_cpu(
            weights,
            &VelocityNetInputs {
                x_t_chw: x_cur,
                t: t_scalar,
                cond_phys_35_chw,
                mode_id: opts.mode_id,
                h,
                w,
                prev_mem_chw,
                canonical_xyz_chw,
                entity_id,
                paired_refs,
            },
        );
        let mut change = if projects_once {
            (0..n3)
                .map(|i| raw_out[i] * gates.unlocked_f[i % hw])
                .collect::<Vec<f32>>()
        } else {
            let (p, iters) = projector.project_velocity(&raw_out, gates, Some(&x0));
            total_pcg_iters += iters;
            p
        };
        mask_nothing(&mut change);
        let x1_hat: Vec<f32> = (0..n3).map(|i| x0[i] + change[i]).collect();
        let inv_rem = 1.0 / (1.0 - t_scalar).max(1e-5);
        let vel: Vec<f32> = (0..n3).map(|i| (x1_hat[i] - x_cur[i]) * inv_rem).collect();
        (vel, x1_hat, mem_cur)
    };

    let mut mem_out = prev_mem_chw
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| vec![0.0f32; cfg.mem_dim * hw]);
    let mut nfe_count = 0u32;

    for i in 0..n_steps {
        let t0_f = (i as f32) * dt;
        let t1_f = ((i + 1) as f32) * dt;
        let is_last = i + 1 == n_steps;
        let (v0, x1_hat0, mem0) = eval_step(&x, t0_f);
        nfe_count += 1;
        mem_out = mem0;

        if is_last && (solver == "heun" || solver == "euler") {
            x = x1_hat0;
        } else if solver == "heun" && n_steps >= 2 {
            let x_pred: Vec<f32> = (0..n3).map(|k| x[k] + dt * v0[k]).collect();
            let (v1, _, mem1) = eval_step(&x_pred, t1_f);
            nfe_count += 1;
            for k in 0..n3 {
                x[k] += 0.5 * dt * (v0[k] + v1[k]);
            }
            mem_out = mem1;
        } else if solver == "midpoint" && n_steps >= 2 {
            let tm_f = (i as f32 + 0.5) * dt;
            let x_mid: Vec<f32> = (0..n3).map(|k| x[k] + 0.5 * dt * v0[k]).collect();
            let (vm, _, mem_m) = eval_step(&x_mid, tm_f);
            nfe_count += 1;
            for k in 0..n3 {
                x[k] += dt * vm[k];
            }
            mem_out = mem_m;
        } else {
            for k in 0..n3 {
                x[k] += dt * v0[k];
            }
        }
    }

    let [walled, open_sky] = cfg.trust;
    if (walled - 1.0).abs() > 0.0 || (open_sky - 1.0).abs() > 0.0 {
        let scale = match gates.open_share {
            Some(share) => walled + (open_sky - walled) * share,
            None => walled,
        };
        for k in 0..n3 {
            x[k] = x0[k] + (x[k] - x0[k]) * scale;
        }
    }

    if projects_once {
        let delta: Vec<f32> = (0..n3).map(|k| x[k] - x0[k]).collect();
        let (mut proj, iters) = projector.project_velocity(&delta, gates, Some(&x0));
        total_pcg_iters += iters;
        mask_nothing(&mut proj);
        for k in 0..n3 {
            x[k] = x0[k] + proj[k];
        }
    }

    if let Some(y_obs) = y_obs_linear_chw
        && opts.retract_steps > 0
    {
        let max_delta = (0..n3).map(|k| (x[k] - x0[k]).abs()).fold(0.0f32, f32::max);
        if max_delta > 1e-7 {
            let (x_ret, iters) = projector.retract_to_observation_manifold(
                &x,
                y_obs,
                gates,
                opts.retract_steps,
                opts.y_obs_already_filtered,
            );
            x = x_ret;
            total_pcg_iters += iters;
        }
    }

    let mut out_rgb = LogRadianceCodec::decode_slice(&x);
    let mut non_finite_or_neg = false;
    let mut sum_out = 0.0f64;
    let mut sum_init = 0.0f64;
    let mut max_init = 0.0f32;
    for k in 0..n3 {
        let li = clean_finite(l_init_chw[k], 0.0, 1e4, 0.0).max(0.0);
        sum_init += f64::from(li);
        if li > max_init {
            max_init = li;
        }
        if !x[k].is_finite() || !out_rgb[k].is_finite() {
            non_finite_or_neg = true;
        } else {
            out_rgb[k] = out_rgb[k].max(0.0);
            sum_out += f64::from(out_rgb[k]);
        }
    }

    // Spec E Tier-2 GLINT Adelic / Radiometric Runtime Guard:
    // (1) non-finite/negative radiance; (2) hard_lock violation > 1e-6*(1 + ||L_init||_inf);
    // (3) Fisher-exposure observation residual > 5e-2 post-GN retract;
    // (4) radiometric blow-up mean(L_out) > 16 * max(mean(L_init), 1e-2).
    let mut hard_lock_viol = false;
    let hl_tol = 1e-6f32 * (1.0 + max_init);
    let mut locked_count = 0u64;
    for (i, &locked) in gates.hard_lock.iter().enumerate().take(hw) {
        if locked {
            locked_count += 1;
            for ch in 0..3 {
                let idx = ch * hw + i;
                let li = clean_finite(l_init_chw[idx], 0.0, 1e4, 0.0).max(0.0);
                if (out_rgb[idx] - li).abs() > hl_tol {
                    hard_lock_viol = true;
                }
            }
        }
    }

    let mut obs_resid_viol = false;
    if !non_finite_or_neg
        && let Some(y_obs) = y_obs_linear_chw
        && gates.has_sub_nyquist
        && let Some(ew) = gates.ewa_weights.as_deref()
    {
        let any_retract = (0..hw).any(|i| gates.hard_obs[i] && gates.sub_nyquist[i]);
        if any_retract {
            let y_clean: Vec<f32> = y_obs
                .iter()
                .map(|&v| clean_finite(v, 0.0, 1e4, 0.0).max(0.0))
                .collect();
            let y_low = if opts.y_obs_already_filtered {
                y_clean
            } else {
                projector.apply_ewa(&y_clean, ew, 3, h, w)
            };
            let l_out_low = projector.apply_ewa(&out_rgb, ew, 3, h, w);
            let l_init_abs: Vec<f32> = l_init_chw
                .iter()
                .map(|&v| clean_finite(v, 0.0, 1e4, 0.0).abs())
                .collect();
            let l_init_low = projector.apply_ewa(&l_init_abs, ew, 3, h, w);
            let mut sq_sum = 0.0f64;
            let mut cnt = 0u64;
            for i in 0..hw {
                if gates.hard_obs[i] && gates.sub_nyquist[i] {
                    for ch in 0..3 {
                        let idx = ch * hw + i;
                        let s_obs = 1.0f64 / (1.0 + f64::from(l_init_low[idx].abs()));
                        let d = s_obs * (f64::from(l_out_low[idx]) - f64::from(y_low[idx]));
                        if d.is_finite() {
                            sq_sum += d * d;
                            cnt += 1;
                        } else {
                            obs_resid_viol = true;
                        }
                    }
                }
            }
            if cnt > 0 {
                let rms = (sq_sum / (cnt as f64)).sqrt();
                if !rms.is_finite() || rms > 5e-2 {
                    obs_resid_viol = true;
                }
            }
        }
    }

    let mean_out = sum_out / (n3.max(1) as f64);
    let mean_init = sum_init / (n3.max(1) as f64);
    let blowup_viol = !mean_out.is_finite() || mean_out > 16.0 * mean_init.max(1e-2);
    let guard_fallback = non_finite_or_neg || hard_lock_viol || obs_resid_viol || blowup_viol;

    if guard_fallback {
        out_rgb = l_init_chw
            .iter()
            .map(|&v| clean_finite(v, 0.0, 1e4, 0.0).max(0.0))
            .collect();
        mem_out.fill(0.0);
    } else {
        for (i, &locked) in gates.hard_lock.iter().enumerate().take(hw) {
            if locked {
                for ch in 0..3 {
                    out_rgb[ch * hw + i] =
                        clean_finite(l_init_chw[ch * hw + i], 0.0, 1e4, 0.0).max(0.0);
                }
            }
        }
    }

    OdeSampleOutput {
        out_rgb_chw: out_rgb,
        next_mem_chw: mem_out,
        used_raw_noise_chw: used_raw_noise,
        nfe: nfe_count,
        pcg_iters: total_pcg_iters,
        observed_pixels_locked: locked_count,
        guard_fallback,
    }
}

/// Stateful GLINT 0003+ optical residual session supporting both Zero-Copy WGPU compute execution
/// (`refine_gpu`) and exact CPU reference execution (`refine_cpu`).
pub struct GlintSession {
    weights: Arc<GlintWeights>,
    projector: MetricNyquistProjector,
    spec: OpticalSessionSpec,
    gpu_pipes: Option<Arc<GlintGpuPipelines>>,
    cached_refs_gpu: Option<gpu::CachedGpuPairedRefs>,
    refs_gpu_initialized: bool,
    prev_mem_cpu: Option<(u32, u32, Vec<f32>)>,
    prev_noise_cpu: Option<(u32, u32, Vec<f32>)>,
    prev_mem_gpu: Option<(u32, u32, wgpu::Buffer)>,
    prev_noise_gpu: Option<(u32, u32, wgpu::Buffer)>,
    prev_guard_gpu: Option<wgpu::Buffer>,
}

impl GlintSession {
    pub(crate) fn new(
        weights: Arc<GlintWeights>,
        gpu_pipes: Option<Arc<GlintGpuPipelines>>,
        spec: OpticalSessionSpec,
    ) -> Self {
        let projector = MetricNyquistProjector::from_config(&weights.cfg);
        Self {
            weights,
            projector,
            spec,
            gpu_pipes,
            cached_refs_gpu: None,
            refs_gpu_initialized: false,
            prev_mem_cpu: None,
            prev_noise_cpu: None,
            prev_mem_gpu: None,
            prev_noise_gpu: None,
            prev_guard_gpu: None,
        }
    }
}

impl OpticalResidualSession for GlintSession {
    fn refine_gpu(
        &mut self,
        gpu: &kerf_gpu::Gpu,
        encoder: &mut wgpu::CommandEncoder,
        frame: &OpticalFrameGpuInputs<'_>,
        out_hdr: &wgpu::TextureView,
    ) -> OpticalResult<OpticalFrameStats> {
        let pipes = match &self.gpu_pipes {
            Some(p) => Arc::clone(p),
            None => {
                let built = Arc::new(
                    GlintGpuPipelines::build(gpu, &self.weights).map_err(OpticalError::Backend)?,
                );
                self.gpu_pipes = Some(Arc::clone(&built));
                built
            }
        };
        if !self.refs_gpu_initialized {
            self.cached_refs_gpu =
                gpu::CachedGpuPairedRefs::build(gpu, &self.weights, &self.spec.paired_refs);
            self.refs_gpu_initialized = true;
        }
        gpu::refine_gpu(
            gpu,
            encoder,
            &pipes,
            gpu::GpuSessionState {
                weights: &self.weights,
                spec: &self.spec,
                prev_mem_gpu: &mut self.prev_mem_gpu,
                prev_noise_gpu: &mut self.prev_noise_gpu,
                prev_guard_gpu: &mut self.prev_guard_gpu,
                cached_refs: self.cached_refs_gpu.as_ref(),
            },
            frame,
            out_hdr,
        )
    }

    fn refine_cpu(
        &mut self,
        frame: &OpticalFrameCpuInputs<'_>,
    ) -> OpticalResult<OpticalFrameCpuOutput> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let hw = h * w;
        if hw == 0 || frame.base_rgb.len() != hw * 3 {
            return Err(OpticalError::InvalidInput(format!(
                "base_rgb length {} does not match {}x{}x3",
                frame.base_rgb.len(),
                frame.width,
                frame.height
            )));
        }

        if frame.is_cut_or_seek {
            self.reset_temporal_state();
        }

        let base_chw = hwc_to_chw(frame.base_rgb, h, w, 3);
        let idiff_chw = frame.indirect_diffuse.map(|s| hwc_to_chw(s, h, w, 3));
        let ispec_chw = frame.indirect_specular.map(|s| hwc_to_chw(s, h, w, 3));
        let ivol_chw = frame.volume_radiance.map(|s| hwc_to_chw(s, h, w, 3));
        let isss_chw = frame.sss_radiance.map(|s| hwc_to_chw(s, h, w, 3));
        let albedo_chw = frame.albedo.map(|s| hwc_to_chw(s, h, w, 3));
        let nrm_chw = frame.normals_cam.map(|s| hwc_to_chw(s, h, w, 3));
        let pbr_chw = frame.pbr.map(|s| hwc_to_chw(s, h, w, 4));
        let motion_chw = frame.motion_bwd.map(|s| hwc_to_chw(s, h, w, 2));
        let canon_chw = frame.canonical_xyz.map(|s| hwc_to_chw(s, h, w, 3));
        let footage_chw = frame.footage_rgb.map(|s| hwc_to_chw(s, h, w, 3));
        let aniso_chw = frame.anisotropy.map(|s| hwc_to_chw(s, h, w, 3));

        let preserve_thresh = if frame.precision.is_some() {
            Some(self.spec.preserve_observed_min_precision)
        } else {
            None
        };
        let mut gates = self.projector.build_gates(
            frame.precision,
            aniso_chw.as_deref(),
            h,
            w,
            preserve_thresh,
            self.spec.use_metric_nyquist_gating,
        );

        let l_init_chw = self.projector.compute_metric_nyquist_base(
            &MetricNyquistBaseInputs {
                direct_chw: &base_chw,
                indirect_diffuse_chw: idiff_chw.as_deref(),
                indirect_specular_chw: ispec_chw.as_deref(),
                volume_chw: ivol_chw.as_deref(),
                sss_chw: isss_chw.as_deref(),
                footage_chw: footage_chw.as_deref(),
                footage_alpha: frame.footage_alpha,
                mode: self.spec.mode,
                direct_is_beauty: frame.base_is_beauty,
            },
            &gates,
        );

        if let Some(depth) = frame.depth {
            let mut open_cnt = 0usize;
            let on_drawn = matches!(self.spec.mode, 0 | 2 | 3);
            let mut nothing = if on_drawn {
                Some(vec![false; hw])
            } else {
                None
            };
            for i in 0..hw {
                let d = depth[i];
                let no_surf = !d.is_finite() || d <= 0.0;
                if no_surf {
                    open_cnt += 1;
                }
                if let Some(ref mut nmask) = nothing {
                    let dark = l_init_chw[i] == 0.0
                        && l_init_chw[hw + i] == 0.0
                        && l_init_chw[2 * hw + i] == 0.0;
                    let filmed =
                        footage_chw.is_some() && frame.footage_alpha.is_none_or(|fa| fa[i] > 0.0);
                    let unobs = gates.prec[i] <= 0.0 && !filmed;
                    nmask[i] = no_surf && dark && unobs;
                }
            }
            gates.open_share = Some((open_cnt as f32) / (hw.max(1) as f32));
            gates.nothing = nothing;
        }

        let x0_chw = LogRadianceCodec::encode_slice(&l_init_chw);
        let cond_phys = pack_conditioning_tensors(&CondPhysInputs {
            base_log_chw: &x0_chw,
            h,
            w,
            indirect_diffuse_chw: idiff_chw.as_deref(),
            indirect_specular_chw: ispec_chw.as_deref(),
            volume_chw: ivol_chw.as_deref(),
            sss_chw: isss_chw.as_deref(),
            albedo_chw: albedo_chw.as_deref(),
            normals_chw: nrm_chw.as_deref(),
            depth: frame.depth,
            pbr_chw: pbr_chw.as_deref(),
            disocclusion: frame.disocclusion,
            gates: Some(&gates),
        });

        let warped_mem = match &self.prev_mem_cpu {
            Some((pw, ph, pm)) if *pw == frame.width && *ph == frame.height => {
                Some(warp_feature_backward(
                    pm,
                    self.weights.cfg.mem_dim,
                    h,
                    w,
                    motion_chw.as_deref(),
                    frame.disocclusion,
                ))
            }
            _ => None,
        };

        let frame_seed = self
            .spec
            .seed
            .wrapping_add(frame.frame_index.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let (lagged_noise, lagged_eta2): (Option<Vec<f32>>, Option<Vec<f32>>) =
            if frame.fixed_noise.is_some() {
                (None, None)
            } else if let Some((pw, ph, pn)) = &self.prev_noise_cpu
                && *pw == frame.width
                && *ph == frame.height
                && self.weights.cfg.init_noise_sigma > 0.0
            {
                let mut rng = NormalRng::new(frame_seed);
                let fresh = rng.fill_normal(3 * hw);
                let eta2 = (!self.weights.cfg.projects_once()).then(|| rng.fill_normal(3 * hw));
                let warped = warp_unit_noise_backward(
                    pn,
                    &fresh,
                    3,
                    h,
                    w,
                    motion_chw.as_deref(),
                    frame.disocclusion,
                );
                (Some(warped), eta2)
            } else {
                (None, None)
            };

        let n_steps = frame
            .nfe_override
            .or(self.spec.nfe)
            .map(|n| n.clamp(1, 4) as usize)
            .unwrap_or_else(|| self.weights.cfg.nfe_steps.clamp(1, 4));
        let noise_scale = self.weights.cfg.init_noise_sigma;

        if self.weights.is_zero_out_proj() && noise_scale == 0.0 {
            let hdr_rgb: Vec<f32> = chw_to_hwc(&l_init_chw, h, w, 3)
                .into_iter()
                .map(|v| clean_finite(v, 0.0, 1e4, 0.0).max(0.0))
                .collect();
            return Ok(OpticalFrameCpuOutput {
                width: frame.width,
                height: frame.height,
                hdr_rgb,
                stats: OpticalFrameStats {
                    nfe: 0,
                    used_gpu: false,
                    zero_model_passthrough: true,
                    guard_fallback: false,
                    pcg_iters: 0,
                    observed_pixels_locked: gates.hard_lock.iter().filter(|&&b| b).count() as u64,
                },
            });
        }

        // In harmonize mode (mode == 3), observed target includes added indirect light
        // (matching Python `baseline.observed_with_light`).
        let y_obs_harmonized: Option<Vec<f32>> = footage_chw.as_ref().map(|foot| {
            let mut y = foot.clone();
            if self.spec.mode == 3 {
                for pass in [
                    idiff_chw.as_deref(),
                    ispec_chw.as_deref(),
                    ivol_chw.as_deref(),
                    isss_chw.as_deref(),
                ]
                .into_iter()
                .flatten()
                {
                    for (dst, &v) in y.iter_mut().zip(pass.iter()) {
                        *dst += clean_finite(v, 0.0, 1e4, -1e4);
                    }
                }
                for v in &mut y {
                    *v = v.max(0.0);
                }
            }
            y
        });

        let res = sample_ode_chw_cpu_inner(
            &self.weights,
            &self.projector,
            &OdeSampleInputs {
                l_init_chw: &l_init_chw,
                cond_phys_35_chw: &cond_phys,
                gates: &gates,
                prev_mem_chw: warped_mem.as_deref(),
                canonical_xyz_chw: canon_chw.as_deref(),
                entity_id: frame.entity_id,
                paired_refs: &self.spec.paired_refs,
                y_obs_linear_chw: y_obs_harmonized.as_deref(),
            },
            OdeSampleOptions {
                mode_id: self.spec.mode as usize,
                steps: n_steps,
                noise_scale,
                retract_steps: self.weights.cfg.gn_retract_steps,
                y_obs_already_filtered: false,
                direct_is_beauty: frame.base_is_beauty,
                fixed_noise_chw: frame.fixed_noise.or(lagged_noise.as_deref()),
                seed: frame_seed,
            },
            lagged_eta2.as_deref(),
        );

        if res.guard_fallback {
            self.reset_temporal_state();
        } else {
            self.prev_mem_cpu = Some((frame.width, frame.height, res.next_mem_chw));
            if let Some(rn) = res.used_raw_noise_chw {
                self.prev_noise_cpu = Some((frame.width, frame.height, rn));
            }
        }

        Ok(OpticalFrameCpuOutput {
            width: frame.width,
            height: frame.height,
            hdr_rgb: chw_to_hwc(&res.out_rgb_chw, h, w, 3),
            stats: OpticalFrameStats {
                nfe: res.nfe,
                used_gpu: false,
                zero_model_passthrough: res.guard_fallback,
                guard_fallback: res.guard_fallback,
                pcg_iters: res.pcg_iters,
                observed_pixels_locked: res.observed_pixels_locked,
            },
        })
    }

    fn reset_temporal_state(&mut self) {
        self.prev_mem_cpu = None;
        self.prev_noise_cpu = None;
        self.prev_mem_gpu = None;
        self.prev_noise_gpu = None;
        self.prev_guard_gpu = None;
    }
}
