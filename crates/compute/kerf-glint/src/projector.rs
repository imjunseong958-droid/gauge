//! Metric-Nyquist Strang-Fix EWA + Dual Woodbury PCG + 1-Step Gauss-Newton Retraction
//! (`glint/glint/projector.py` + `glint/glint/baseline.py` exact CPU reference).
//!
//! Operates on CHW planar buffers `[C, H, W]` matching PyTorch tensor semantics so numerical
//! parity against `GlintFlowMatcher` is exact to `< 1e-5` (FP32) / `< 1e-3` (FP16).

use crate::generated::GlintConfig;
use std::f32::consts::PI;

/// Exact invertible HDR signed log-radiance bijection `phi(L) = sign(L) * log1p(|L|)`.
pub struct LogRadianceCodec;

impl LogRadianceCodec {
    #[inline]
    pub fn encode_scalar(x: f32) -> f32 {
        let v = if x.is_nan() {
            0.0
        } else if x.is_infinite() {
            if x.is_sign_positive() {
                1e4
            } else {
                -1e4
            }
        } else {
            x
        };
        if v == 0.0 {
            0.0
        } else {
            v.signum() * v.abs().ln_1p()
        }
    }

    #[inline]
    pub fn decode_scalar(u: f32) -> f32 {
        let c = u.clamp(-10.0, 10.0);
        if c == 0.0 {
            0.0
        } else {
            c.signum() * c.abs().exp_m1()
        }
    }

    #[inline]
    pub fn decode_jacobian_scalar(u: f32, max_abs_u: f32) -> f32 {
        u.abs().min(max_abs_u).exp()
    }

    pub fn encode_slice(src: &[f32]) -> Vec<f32> {
        src.iter().map(|&x| Self::encode_scalar(x)).collect()
    }

    pub fn decode_slice(src: &[f32]) -> Vec<f32> {
        src.iter().map(|&u| Self::decode_scalar(u)).collect()
    }
}

#[inline]
pub(crate) fn clean_finite(v: f32, nan_val: f32, posinf_val: f32, neginf_val: f32) -> f32 {
    if v.is_nan() {
        nan_val
    } else if v.is_infinite() {
        if v.is_sign_positive() {
            posinf_val
        } else {
            neginf_val
        }
    } else {
        v
    }
}

/// Exact 2x2 symmetric eigendecomposition for Pullback Metric anisotropy `[3, H, W]` (`G11, G12, G22`).
/// Returns `(lam_max [HW], lam_min [HW], u_max [2*HW], u_min [2*HW])`.
pub fn eigen_2x2(anisotropy_chw: &[f32], hw: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut lam_max = vec![1.0f32; hw];
    let mut lam_min = vec![1.0f32; hw];
    let mut u_max = vec![0.0f32; 2 * hw];
    let mut u_min = vec![0.0f32; 2 * hw];

    for i in 0..hw {
        let g11 = clean_finite(anisotropy_chw[i], 1.0, 1e4, 0.0);
        let g12 = clean_finite(anisotropy_chw[hw + i], 0.0, 0.0, 0.0);
        let g22 = clean_finite(anisotropy_chw[2 * hw + i], 1.0, 1e4, 0.0);

        let tr = g11 + g22;
        let diff = g11 - g22;
        let disc = ((diff * diff + 4.0 * g12 * g12).max(0.0) + 1e-24).sqrt();
        let lmax = (0.5 * (tr + disc)).max(0.0);
        let lmin = (0.5 * (tr - disc)).max(0.0);

        let (vx1, vy1) = (lmax - g22, g12);
        let n1 = (vx1 * vx1 + vy1 * vy1 + 1e-24).sqrt();
        let (vx2, vy2) = (g12, lmax - g11);
        let n2 = (vx2 * vx2 + vy2 * vy2 + 1e-24).sqrt();

        let (vx, vy, nrm) = if n1 >= n2 {
            (vx1, vy1, n1)
        } else {
            (vx2, vy2, n2)
        };
        let iso = g12.abs() <= 1e-10 && diff.abs() <= 1e-10;
        let ux = if iso { 1.0 } else { vx / nrm.max(1e-12) };
        let uy = if iso { 0.0 } else { vy / nrm.max(1e-12) };

        lam_max[i] = lmax;
        lam_min[i] = lmin;
        u_max[i] = ux;
        u_max[hw + i] = uy;
        u_min[i] = -uy;
        u_min[hw + i] = ux;
    }

    (lam_max, lam_min, u_max, u_min)
}

/// Inputs to [`MetricNyquistProjector::compute_metric_nyquist_base`].
#[derive(Clone, Copy, Debug)]
pub struct MetricNyquistBaseInputs<'a> {
    pub direct_chw: &'a [f32],
    pub indirect_diffuse_chw: Option<&'a [f32]>,
    pub indirect_specular_chw: Option<&'a [f32]>,
    pub volume_chw: Option<&'a [f32]>,
    pub sss_chw: Option<&'a [f32]>,
    pub footage_chw: Option<&'a [f32]>,
    pub footage_alpha: Option<&'a [f32]>,
    pub mode: u8,
    pub direct_is_beauty: bool,
}

/// Precomputed Metric-Nyquist gates, EWA weights, and observation masks for one frame.
#[derive(Clone, Debug)]
pub struct MetricNyquistGates {
    pub h: usize,
    pub w: usize,
    pub prec: Vec<f32>,
    pub lam_max: Vec<f32>,
    pub lam_min: Vec<f32>,
    /// `[2 * HW]` CHW (`ux`, `uy`).
    pub u_max: Vec<f32>,
    /// `[2 * HW]` CHW (`vx`, `vy`).
    pub u_min: Vec<f32>,
    pub sub_nyquist: Vec<bool>,
    pub has_sub_nyquist: bool,
    pub hard_obs: Vec<bool>,
    pub hard_lock: Vec<bool>,
    pub unlocked_f: Vec<f32>,
    pub m_obs: Vec<f32>,
    pub w_hi_free: Vec<f32>,
    pub lam_ratio: Vec<f32>,
    /// Optional `[K^2 * HW]` CHW Strang-Fix EWA weights when `has_sub_nyquist`.
    pub ewa_weights: Option<Vec<f32>>,
    /// Optional mask `[HW]` where the engine drew nothing (`forward`/`relight`/`harmonize`).
    pub nothing: Option<Vec<bool>>,
    /// Fraction of pixels where no surface is seen (`depth` non-finite or `<= 0`).
    pub open_share: Option<f32>,
}

/// Exact SPD Bayesian Null-Space Metric-Nyquist projector `Pi = H(u)^{-1}`.
#[derive(Clone, Debug)]
pub struct MetricNyquistProjector {
    pub radius: usize,
    pub prior_tau: f32,
    pub cg_iters: usize,
    pub lock_stiffness: f32,
    pub linear_hdr_tangent: bool,
    pub strang_fix_ewa: bool,
    pub fisher_exposure_norm: bool,
    pub dual_woodbury_proj: bool,
    pub physics_anchor_weight: f32,
    offsets: Vec<(i32, i32)>,
    center_idx: usize,
}

impl MetricNyquistProjector {
    pub fn from_config(cfg: &GlintConfig) -> Self {
        let radius = cfg.ewa_radius.clamp(1, 4);
        let k_side = 2 * radius + 1;
        let mut offsets = Vec::with_capacity(k_side * k_side);
        let r = radius as i32;
        for dy in -r..=r {
            for dx in -r..=r {
                offsets.push((dy, dx));
            }
        }
        let center_idx = (k_side * k_side) / 2;
        Self {
            radius,
            prior_tau: cfg.prior_tau,
            cg_iters: cfg.proj_cg_iters.max(1),
            lock_stiffness: cfg.proj_lock_stiffness,
            linear_hdr_tangent: cfg.linear_hdr_tangent,
            strang_fix_ewa: cfg.strang_fix_ewa,
            fisher_exposure_norm: cfg.fisher_exposure_norm,
            dual_woodbury_proj: cfg.dual_woodbury_proj,
            physics_anchor_weight: cfg.physics_anchor_weight.max(0.0),
            offsets,
            center_idx,
        }
    }

    /// Compute normalized Strang-Fix Heckbert EWA weights `[K^2 * HW]` (CHW layout).
    pub fn compute_ewa_weights(
        &self,
        lam_max: &[f32],
        lam_min: &[f32],
        u_max: &[f32],
        u_min: &[f32],
        hw: usize,
    ) -> Vec<f32> {
        let k_sq = self.offsets.len();
        let mut weights = vec![0.0f32; k_sq * hw];
        let eps = 1e-4f32;
        let r_lim = self.radius as f32 + 0.5;
        let mut tmp = vec![0.0f32; k_sq];

        for i in 0..hw {
            let su = (0.5 * ((1.0 / lam_max[i].max(eps) - 1.0).max(0.0)).sqrt()).min(4.0);
            let sv = (0.5 * ((1.0 / lam_min[i].max(eps) - 1.0).max(0.0)).sqrt()).min(4.0);
            let has_u = su >= 1e-4;
            let has_v = sv >= 1e-4;

            if !has_u && !has_v {
                weights[self.center_idx * hw + i] = 1.0;
                continue;
            }

            let ux = u_max[i];
            let uy = u_max[hw + i];
            let vx = u_min[i];
            let vy = u_min[hw + i];

            let inv_2su2 = if has_u {
                0.5 / (su * su).max(1e-8)
            } else {
                0.0
            };
            let inv_2sv2 = if has_v {
                0.5 / (sv * sv).max(1e-8)
            } else {
                0.0
            };

            let mut w_sum = 0.0f32;
            for (k, &(dy_i, dx_i)) in self.offsets.iter().enumerate() {
                let dx = dx_i as f32;
                let dy = dy_i as f32;
                let au = dx * ux + dy * uy;
                let av = dx * vx + dy * vy;
                let expo = au * au * inv_2su2 + av * av * inv_2sv2;
                let mask_u = has_u || au.abs() <= 0.5;
                let mask_v = has_v || av.abs() <= 0.5;
                let mut w = if mask_u && mask_v && expo <= 9.0 {
                    (-expo.min(9.0)).exp()
                } else {
                    0.0
                };
                if self.strang_fix_ewa && w > 0.0 {
                    if has_u {
                        let c = (0.5 * PI * (au.abs() / r_lim).min(1.0)).cos();
                        w *= c * c;
                    }
                    if has_v {
                        let c = (0.5 * PI * (av.abs() / r_lim).min(1.0)).cos();
                        w *= c * c;
                    }
                }
                tmp[k] = w;
                w_sum += w;
            }

            let inv_sum = 1.0 / w_sum.max(1e-12);
            for w in &mut tmp {
                *w *= inv_sum;
            }

            if self.strang_fix_ewa {
                let alpha_v = ((sv - 0.12) / 0.18).clamp(0.0, 1.0);
                let alpha_u = ((su - 0.12) / 0.18).clamp(0.0, 1.0);
                let mut s00 = 0.0f32;
                let mut s01 = 0.0f32;
                let mut s10 = 0.0f32;
                let mut s11 = 0.0f32;
                for (k, &(dy_i, dx_i)) in self.offsets.iter().enumerate() {
                    let ox = (dx_i.abs() & 1) == 1;
                    let oy = (dy_i.abs() & 1) == 1;
                    match (oy, ox) {
                        (false, false) => s00 += tmp[k],
                        (false, true) => s01 += tmp[k],
                        (true, false) => s10 += tmp[k],
                        (true, true) => s11 += tmp[k],
                    }
                }
                let diag_flag = if vx.abs() > 0.25 && vy.abs() > 0.25 {
                    1.0f32
                } else {
                    0.0f32
                };
                let alpha_2d = alpha_u.min(alpha_v).max(alpha_v * diag_flag);
                let ok_2d = s00 > 1e-6 && s01 > 1e-6 && s10 > 1e-6 && s11 > 1e-6 && alpha_2d > 1e-5;

                if ok_2d {
                    let sc00 = ((1.0 - alpha_2d) * s00 + 0.25 * alpha_2d) / s00.max(1e-12);
                    let sc01 = ((1.0 - alpha_2d) * s01 + 0.25 * alpha_2d) / s01.max(1e-12);
                    let sc10 = ((1.0 - alpha_2d) * s10 + 0.25 * alpha_2d) / s10.max(1e-12);
                    let sc11 = ((1.0 - alpha_2d) * s11 + 0.25 * alpha_2d) / s11.max(1e-12);
                    for (k, &(dy_i, dx_i)) in self.offsets.iter().enumerate() {
                        let ox = (dx_i.abs() & 1) == 1;
                        let oy = (dy_i.abs() & 1) == 1;
                        tmp[k] *= match (oy, ox) {
                            (false, false) => sc00,
                            (false, true) => sc01,
                            (true, false) => sc10,
                            (true, true) => sc11,
                        };
                    }
                } else if alpha_v > 1e-5 {
                    let stretch_x = vx.abs() >= vy.abs();
                    let (s_odd, s_even) = if stretch_x {
                        (s01 + s11, s00 + s10)
                    } else {
                        (s10 + s11, s00 + s01)
                    };
                    if s_odd > 1e-6 && s_even > 1e-6 {
                        let t_odd = (1.0 - alpha_v) * s_odd + 0.5 * alpha_v;
                        let t_even = 1.0 - t_odd;
                        let sc_odd = t_odd / s_odd.max(1e-12);
                        let sc_even = t_even / s_even.max(1e-12);
                        for (k, &(dy_i, dx_i)) in self.offsets.iter().enumerate() {
                            let is_odd = if stretch_x {
                                (dx_i.abs() & 1) == 1
                            } else {
                                (dy_i.abs() & 1) == 1
                            };
                            tmp[k] *= if is_odd { sc_odd } else { sc_even };
                        }
                    }
                }

                let renorm: f32 = tmp.iter().sum();
                let inv_r = 1.0 / renorm.max(1e-12);
                for w in &mut tmp {
                    *w *= inv_r;
                }
            }

            for (k, &w) in tmp.iter().enumerate() {
                weights[k * hw + i] = w;
            }
        }

        weights
    }

    /// Forward anisotropic EWA `y = L_G(x)` on CHW `[C, H, W]` with replicate boundary clamping.
    pub fn apply_ewa(&self, x: &[f32], weights: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
        let hw = h * w;
        let mut out = vec![0.0f32; c * hw];
        for (k, &(dy, dx)) in self.offsets.iter().enumerate() {
            let w_off = k * hw;
            for y in 0..h {
                let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                let row_dst = y * w;
                let row_src = sy * w;
                for xi in 0..w {
                    let sx = (xi as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let dst_idx = row_dst + xi;
                    let src_idx = row_src + sx;
                    let wk = weights[w_off + dst_idx];
                    if wk != 0.0 {
                        for ch in 0..c {
                            out[ch * hw + dst_idx] += wk * x[ch * hw + src_idx];
                        }
                    }
                }
            }
        }
        out
    }

    /// Exact mathematical adjoint `x = L_G^T(y)` satisfying `<y, L_G x> == <L_G^T y, x>`.
    pub fn apply_ewa_adjoint(
        &self,
        y_in: &[f32],
        weights: &[f32],
        c: usize,
        h: usize,
        w: usize,
    ) -> Vec<f32> {
        let hw = h * w;
        let mut out = vec![0.0f32; c * hw];
        for (k, &(dy, dx)) in self.offsets.iter().enumerate() {
            let w_off = k * hw;
            for y in 0..h {
                let sy = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                let row_dst = y * w;
                let row_src = sy * w;
                for xi in 0..w {
                    let sx = (xi as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let dst_idx = row_dst + xi;
                    let src_idx = row_src + sx;
                    let wk = weights[w_off + dst_idx];
                    if wk != 0.0 {
                        for ch in 0..c {
                            out[ch * hw + src_idx] += wk * y_in[ch * hw + dst_idx];
                        }
                    }
                }
            }
        }
        out
    }

    /// Build per-frame Metric-Nyquist gates, EWA weights, and stiffness scalars.
    pub fn build_gates(
        &self,
        precision: Option<&[f32]>,
        anisotropy_chw: Option<&[f32]>,
        h: usize,
        w: usize,
        preserve_threshold: Option<f32>,
        use_nyquist: bool,
    ) -> MetricNyquistGates {
        let hw = h * w;
        let prec: Vec<f32> = match precision {
            Some(p) => p
                .iter()
                .map(|&v| clean_finite(v, 0.0, 1e6, 0.0).max(0.0))
                .collect(),
            None => vec![0.0; hw],
        };

        let (lam_max, lam_min, u_max, u_min, has_aniso) = match anisotropy_chw {
            Some(a) => {
                let (lmx, lmn, umx, umn) = eigen_2x2(a, hw);
                (lmx, lmn, umx, umn, true)
            }
            None => {
                let mut umx = vec![0.0f32; 2 * hw];
                let mut umn = vec![0.0f32; 2 * hw];
                for i in 0..hw {
                    umx[i] = 1.0;
                    umn[hw + i] = 1.0;
                }
                (vec![1.0; hw], vec![1.0; hw], umx, umn, false)
            }
        };

        let mut sub_nyquist = vec![false; hw];
        let mut any_sub = false;
        if use_nyquist && has_aniso {
            for i in 0..hw {
                if prec[i] > 1e-8 && lam_min[i] < 0.999 {
                    sub_nyquist[i] = true;
                    any_sub = true;
                }
            }
        }

        let mut hard_obs = vec![false; hw];
        let mut hard_lock = vec![false; hw];
        if let (Some(least), Some(_)) = (preserve_threshold, precision) {
            let thresh = if least > 0.0 {
                least.max(f32::MIN_POSITIVE)
            } else {
                least
            };
            for i in 0..hw {
                let ho = prec[i] >= thresh;
                hard_obs[i] = ho;
                hard_lock[i] = ho && !sub_nyquist[i];
            }
        }

        let unlocked_f: Vec<f32> = hard_lock
            .iter()
            .map(|&locked| if locked { 0.0 } else { 1.0 })
            .collect();

        let tau = self.prior_tau.max(1e-8);
        let mut m_obs = vec![0.0f32; hw];
        let mut w_hi_free = vec![0.0f32; hw];
        let mut lam_ratio = vec![0.0f32; hw];
        let mut lam_max_obs = vec![1.0f32; hw];
        let mut lam_min_obs = vec![1.0f32; hw];

        for i in 0..hw {
            m_obs[i] = if hard_obs[i] {
                0.0
            } else {
                self.prior_tau / (prec[i] + self.prior_tau)
            };
            let nyq_support = lam_min[i].max(0.0).sqrt().min(1.0);
            w_hi_free[i] = if sub_nyquist[i] {
                1.0 - nyq_support
            } else {
                0.0
            };
            let mut lr = prec[i] / tau;
            if hard_obs[i] && sub_nyquist[i] {
                lr = self.lock_stiffness;
            }
            if hard_lock[i] {
                lr = 0.0;
            }
            lam_ratio[i] = lr;
            if sub_nyquist[i] {
                lam_max_obs[i] = lam_max[i];
                lam_min_obs[i] = lam_min[i];
            }
        }

        let has_phys_anchor = self.physics_anchor_weight > 0.0 && prec.iter().any(|&p| p <= 1e-6);
        let (has_sub_nyquist, ewa_weights) = if has_phys_anchor {
            let mut lmx_eff = lam_max_obs;
            let mut lmn_eff = lam_min_obs;
            for i in 0..hw {
                if prec[i] <= 1e-6 {
                    lmx_eff[i] = 0.25;
                    lmn_eff[i] = 0.25;
                    lam_ratio[i] = self.physics_anchor_weight;
                }
            }
            (
                true,
                Some(self.compute_ewa_weights(&lmx_eff, &lmn_eff, &u_max, &u_min, hw)),
            )
        } else if any_sub {
            (
                true,
                Some(self.compute_ewa_weights(&lam_max_obs, &lam_min_obs, &u_max, &u_min, hw)),
            )
        } else {
            (false, None)
        };

        MetricNyquistGates {
            h,
            w,
            prec,
            lam_max,
            lam_min,
            u_max,
            u_min,
            sub_nyquist,
            has_sub_nyquist,
            hard_obs,
            hard_lock,
            unlocked_f,
            m_obs,
            w_hi_free,
            lam_ratio,
            ewa_weights,
            nothing: None,
            open_share: None,
        }
    }

    /// Compute `(m_sqrt [3*HW] or [HW], jac Option<[3*HW]>)` for `A(v) = m_sqrt * L_G(jac * v_u)`.
    fn compute_obs_weight_sqrt(
        &self,
        gates: &MetricNyquistGates,
        u_state_chw: Option<&[f32]>,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let hw = gates.h * gates.w;
        let base_m: Vec<f32> = gates.lam_ratio.iter().map(|&r| r.max(0.0).sqrt()).collect();
        let Some(u) = u_state_chw.filter(|_| self.linear_hdr_tangent) else {
            let mut m3 = Vec::with_capacity(3 * hw);
            for _ in 0..3 {
                m3.extend_from_slice(&base_m);
            }
            return (m3, None);
        };
        let max_u = if self.fisher_exposure_norm { 10.0 } else { 6.0 };
        let jac: Vec<f32> = u
            .iter()
            .map(|&v| LogRadianceCodec::decode_jacobian_scalar(v, max_u))
            .collect();
        if !self.fisher_exposure_norm {
            let mut m3 = Vec::with_capacity(3 * hw);
            for _ in 0..3 {
                m3.extend_from_slice(&base_m);
            }
            return (m3, Some(jac));
        }
        let l_lin: Vec<f32> = u
            .iter()
            .map(|&v| LogRadianceCodec::decode_scalar(v).abs())
            .collect();
        let l_obs = if let Some(ew) = gates
            .ewa_weights
            .as_deref()
            .filter(|_| gates.has_sub_nyquist)
        {
            self.apply_ewa(&l_lin, ew, 3, gates.h, gates.w)
        } else {
            l_lin
        };
        let mut m3 = vec![0.0f32; 3 * hw];
        for ch in 0..3 {
            let off = ch * hw;
            for i in 0..hw {
                m3[off + i] = base_m[i] / (1.0 + l_obs[off + i]);
            }
        }
        (m3, Some(jac))
    }

    fn apply_a(
        &self,
        v: &[f32],
        gates: &MetricNyquistGates,
        m_sqrt: &[f32],
        jac_u: &[f32],
    ) -> Vec<f32> {
        let n = v.len();
        let mut vu = vec![0.0f32; n];
        for i in 0..n {
            vu[i] = v[i] * jac_u[i];
        }
        let filtered = if let Some(ew) = gates
            .ewa_weights
            .as_deref()
            .filter(|_| gates.has_sub_nyquist)
        {
            self.apply_ewa(&vu, ew, 3, gates.h, gates.w)
        } else {
            vu
        };
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            out[i] = m_sqrt[i] * filtered[i];
        }
        out
    }

    fn apply_at(
        &self,
        z: &[f32],
        gates: &MetricNyquistGates,
        m_sqrt: &[f32],
        jac_u: &[f32],
    ) -> Vec<f32> {
        let n = z.len();
        let mut wz = vec![0.0f32; n];
        for i in 0..n {
            wz[i] = m_sqrt[i] * z[i];
        }
        let adj = if let Some(ew) = gates
            .ewa_weights
            .as_deref()
            .filter(|_| gates.has_sub_nyquist)
        {
            self.apply_ewa_adjoint(&wz, ew, 3, gates.h, gates.w)
        } else {
            wz
        };
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            out[i] = adj[i] * jac_u[i];
        }
        out
    }

    fn compute_s_diag(&self, m_sq: &[f32], gates: &MetricNyquistGates, jac_u: &[f32]) -> Vec<f32> {
        let n = m_sq.len();
        let dj: Vec<f32> = jac_u.iter().map(|&v| v * v).collect();
        let ew = gates.ewa_weights.as_deref().expect("sub_nyquist weights");
        let ew_sq: Vec<f32> = ew.iter().map(|&w| w * w).collect();
        let acc = self.apply_ewa(&dj, &ew_sq, 3, gates.h, gates.w);
        (0..n).map(|i| (1.0 + m_sq[i] * acc[i]).max(1.0)).collect()
    }

    fn solve_s_inv(
        &self,
        rhs: &[f32],
        gates: &MetricNyquistGates,
        m_sqrt: &[f32],
        jac_u: &[f32],
        max_iters: usize,
        tol: f64,
    ) -> (Vec<f32>, u32) {
        let n = rhs.len();
        let h = gates.h;
        let w = gates.w;
        let hw = h * w;
        if !gates.has_sub_nyquist {
            let out: Vec<f32> = (0..n)
                .map(|i| {
                    let denom = (1.0 + m_sqrt[i] * m_sqrt[i] * jac_u[i] * jac_u[i]).max(1.0);
                    rhs[i] / denom
                })
                .collect();
            return (out, 0);
        }

        let m_sq: Vec<f32> = m_sqrt.iter().map(|&v| v * v).collect();
        let s_diag = self.compute_s_diag(&m_sq, gates, jac_u);
        let ew = gates.ewa_weights.as_deref().expect("sub_nyquist weights");
        let k_sq = self.offsets.len();
        let k_side = 2 * self.radius + 1;

        // Build exact Symmetry-Adaptive (D2 Mirror / C2 Zero-Pad) Fisher-Spectral preconditioner.
        let mut act_c = vec![0.0f32; 3 * hw];
        let mut act_sp = vec![0.0f32; hw];
        let mut act_sum = 0.0f32;
        for i in 0..hw {
            let wc = ew[self.center_idx * hw + i];
            let mut any_ch = false;
            if wc < 0.999 {
                for ch in 0..3 {
                    if m_sqrt[ch * hw + i] > 1e-8 {
                        act_c[ch * hw + i] = 1.0;
                        any_ch = true;
                    }
                }
            }
            if any_ch {
                act_sp[i] = 1.0;
                act_sum += 1.0;
            }
        }
        let inv_act_sum = 1.0 / act_sum.max(1.0);
        let mut w_mean = vec![0.0f32; k_sq];
        for (k, wm) in w_mean.iter_mut().enumerate() {
            let mut s = 0.0f64;
            let off = k * hw;
            for i in 0..hw {
                if act_sp[i] > 0.0 {
                    s += f64::from(ew[off + i]);
                }
            }
            *wm = (s * f64::from(inv_act_sum)) as f32;
        }
        let mut w_sq_pix = vec![0.0f32; hw];
        for k in 0..k_sq {
            let off = k * hw;
            for i in 0..hw {
                let wk = ew[off + i];
                w_sq_pix[i] += wk * wk;
            }
        }
        let w_mean_sq: f32 = w_mean.iter().map(|&v| v * v).sum();
        let w_avg_sq: f32 = (0..hw).map(|i| w_sq_pix[i] * act_sp[i]).sum::<f32>() * inv_act_sum;
        let coh = (w_mean_sq / w_avg_sq.max(1e-8)).clamp(0.0, 1.0);
        let coherence = coh * coh;

        let w_grid_sq = w_mean_sq.max(1e-12);
        let mut asym_num = 0.0f32;
        for gy in 0..k_side {
            for gx in 0..k_side {
                let v = w_mean[gy * k_side + gx];
                let fx = w_mean[gy * k_side + (k_side - 1 - gx)];
                let fy = w_mean[(k_side - 1 - gy) * k_side + gx];
                asym_num += (v - fx) * (v - fx) + (v - fy) * (v - fy);
            }
        }
        let asym = asym_num / (2.0 * w_grid_sq);
        let alpha_mir = if asym < 1e-2 { 1.0f32 } else { 0.0f32 };
        let norm_mir = 1.0 / (1.0 + 3.0 * alpha_mir * alpha_mir);
        let has_act = if act_sum > 1.0 { 1.0f32 } else { 0.0f32 };

        let mut gamma_eff = [0.0f32; 3];
        let mut b_scale = vec![0.0f32; 3 * hw];
        let mut inact_inv_d = vec![0.0f32; 3 * hw];
        for (ch, ge_slot) in gamma_eff.iter_mut().enumerate() {
            let off = ch * hw;
            let mut c_sum = 0.0f64;
            let mut log_sum = 0.0f64;
            for i in 0..hw {
                let a = f64::from(act_c[off + i]);
                if a > 0.0 {
                    let g_loc = ((s_diag[off + i] - 1.0) / w_sq_pix[i].max(1e-6)).max(1e-6);
                    log_sum += f64::from(g_loc.ln()) * a;
                    c_sum += a;
                }
            }
            let denom = c_sum.max(1.0);
            let mean_log = (log_sum / denom) as f32;
            let mut var_sum = 0.0f64;
            for i in 0..hw {
                let a = f64::from(act_c[off + i]);
                if a > 0.0 {
                    let g_loc = ((s_diag[off + i] - 1.0) / w_sq_pix[i].max(1e-6)).max(1e-6);
                    let d = f64::from(g_loc.ln() - mean_log);
                    var_sum += d * d * a;
                }
            }
            let var_log = (var_sum / denom) as f32;
            let g_bar = mean_log.clamp(-12.0, 16.0).exp();
            let g_unif = (-0.25 * var_log.clamp(0.0, 16.0)).exp();
            let ge = g_bar * coherence * g_unif * has_act;
            *ge_slot = ge;
            let d_const = 1.0 + ge * w_mean_sq;
            for i in 0..hw {
                let sd = s_diag[off + i].max(1.0);
                let a = act_c[off + i];
                b_scale[off + i] = a * (d_const / sd).sqrt();
                inact_inv_d[off + i] = (1.0 - a) / sd;
            }
        }

        let h2 = 2 * h;
        let w2 = 2 * w;
        let mut ker_re = vec![0.0f64; h2 * w2];
        for (k, &(dy, dx)) in self.offsets.iter().enumerate() {
            let ky = (-dy).rem_euclid(h2 as i32) as usize;
            let kx = (-dx).rem_euclid(w2 as i32) as usize;
            ker_re[ky * w2 + kx] += f64::from(w_mean[k]);
        }
        let mut ker_im = vec![0.0f64; h2 * w2];
        dft2d_inplace(&mut ker_re, &mut ker_im, h2, w2, false);
        let l_hat_sq: Vec<f64> = (0..(h2 * w2))
            .map(|i| ker_re[i] * ker_re[i] + ker_im[i] * ker_im[i])
            .collect();

        let apply_precond = |r: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; 3 * hw];
            let mut u_re = vec![0.0f64; h2 * w2];
            let mut u_im = vec![0.0f64; h2 * w2];
            for (ch, &ge_f32) in gamma_eff.iter().enumerate() {
                let off = ch * hw;
                let ge = f64::from(ge_f32);
                u_re.fill(0.0);
                u_im.fill(0.0);
                for y in 0..h {
                    for x in 0..w {
                        let v = f64::from(b_scale[off + y * w + x] * r[off + y * w + x]);
                        u_re[y * w2 + x] = v;
                        if alpha_mir != 0.0 {
                            let am = f64::from(alpha_mir);
                            u_re[y * w2 + (w2 - 1 - x)] = am * v;
                            u_re[(h2 - 1 - y) * w2 + x] = am * v;
                            u_re[(h2 - 1 - y) * w2 + (w2 - 1 - x)] = am * am * v;
                        }
                    }
                }
                dft2d_inplace(&mut u_re, &mut u_im, h2, w2, false);
                for i in 0..(h2 * w2) {
                    let inv_s = 1.0 / (1.0 + ge * l_hat_sq[i]);
                    u_re[i] *= inv_s;
                    u_im[i] *= inv_s;
                }
                dft2d_inplace(&mut u_re, &mut u_im, h2, w2, true);
                for y in 0..h {
                    for x in 0..w {
                        let y_val = if alpha_mir == 0.0 {
                            u_re[y * w2 + x] as f32
                        } else {
                            let am = f64::from(alpha_mir);
                            let s = u_re[y * w2 + x]
                                + am * u_re[y * w2 + (w2 - 1 - x)]
                                + am * u_re[(h2 - 1 - y) * w2 + x]
                                + am * u_re[(h2 - 1 - y) * w2 + (w2 - 1 - x)];
                            (f64::from(norm_mir) * s) as f32
                        };
                        let idx = off + y * w + x;
                        out[idx] = inact_inv_d[idx] * r[idx] + b_scale[idx] * y_val;
                    }
                }
            }
            out
        };

        let apply_s = |vec: &[f32]| -> Vec<f32> {
            let at = self.apply_at(vec, gates, m_sqrt, jac_u);
            let aat = self.apply_a(&at, gates, m_sqrt, jac_u);
            (0..n).map(|i| vec[i] + aat[i]).collect()
        };

        let dot64 = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum()
        };

        let mut x = vec![0.0f32; n];
        let mut r = rhs.to_vec();
        let mut z = apply_precond(&r);
        let mut p = z.clone();
        let mut rz = dot64(&r, &z);
        let b_norm2 = dot64(rhs, rhs).max(1e-24);
        let tol2 = tol * tol;
        let mut iters_done = 0u32;

        let cap = max_iters.max(1);
        for it in 0..cap {
            let r_norm2 = if it == 0 { b_norm2 } else { dot64(&r, &r) };
            if (it == 0 || (it + 1) % 4 == 0) && r_norm2 <= tol2 * b_norm2 {
                break;
            }
            if r_norm2 <= tol2 * b_norm2 || rz <= 1e-24 {
                break;
            }
            let ap = apply_s(&p);
            let pap = dot64(&p, &ap);
            if pap <= 1e-24 {
                break;
            }
            iters_done += 1;
            let alpha = (rz / pap) as f32;
            for i in 0..n {
                x[i] += alpha * p[i];
            }
            if it + 1 == cap {
                break;
            }
            for i in 0..n {
                r[i] -= alpha * ap[i];
            }
            z = apply_precond(&r);
            let rz_new = dot64(&r, &z);
            let beta = (rz_new / rz.max(1e-24)) as f32;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }

        (x, iters_done)
    }

    /// Project velocity `v` (`[3*HW]` CHW) via `Pi(v) = H(u)^{-1} ((1 - M_lock) * v)`.
    pub fn project_velocity(
        &self,
        velocity: &[f32],
        gates: &MetricNyquistGates,
        u_state: Option<&[f32]>,
    ) -> (Vec<f32>, u32) {
        let hw = gates.h * gates.w;
        let mut b_vec = vec![0.0f32; 3 * hw];
        for ch in 0..3 {
            let off = ch * hw;
            for i in 0..hw {
                b_vec[off + i] = velocity[off + i] * gates.unlocked_f[i];
            }
        }
        let (m_sqrt, jac) = self.compute_obs_weight_sqrt(gates, u_state);
        let mut jac_u = vec![0.0f32; 3 * hw];
        for ch in 0..3 {
            let off = ch * hw;
            for i in 0..hw {
                let j = jac.as_ref().map_or(1.0, |jv| jv[off + i]);
                jac_u[off + i] = j * gates.unlocked_f[i];
            }
        }

        if !gates.has_sub_nyquist {
            let mut out = vec![0.0f32; 3 * hw];
            for i in 0..(3 * hw) {
                let denom = (1.0 + m_sqrt[i] * m_sqrt[i] * jac_u[i] * jac_u[i]).max(1.0);
                out[i] = (b_vec[i] / denom) * gates.unlocked_f[i % hw];
            }
            return (out, 0);
        }

        let ab = self.apply_a(&b_vec, gates, &m_sqrt, &jac_u);
        let (z, iters) = self.solve_s_inv(&ab, gates, &m_sqrt, &jac_u, self.cg_iters, 1e-7);
        let atz = self.apply_at(&z, gates, &m_sqrt, &jac_u);
        let mut out = vec![0.0f32; 3 * hw];
        for i in 0..(3 * hw) {
            out[i] = (b_vec[i] - atz[i]) * gates.unlocked_f[i % hw];
        }
        (out, iters)
    }

    /// 1-pass `shape_noise` (`eta - (1 - (1 + gamma)^{-1/2}) L_G(eta)`), matching Python
    /// `MetricNyquistOrthogonalProjector.shape_noise` when `projects_once == true`.
    pub fn shape_noise(
        &self,
        eta: &[f32],
        gates: &MetricNyquistGates,
        u_state: Option<&[f32]>,
    ) -> Vec<f32> {
        let hw = gates.h * gates.w;
        let mut eta_u = vec![0.0f32; 3 * hw];
        for ch in 0..3 {
            let off = ch * hw;
            for i in 0..hw {
                eta_u[off + i] = eta[off + i] * gates.unlocked_f[i];
            }
        }
        let (m_sqrt, jac) = self.compute_obs_weight_sqrt(gates, u_state);
        let seen = if let Some(ew) = gates
            .ewa_weights
            .as_deref()
            .filter(|_| gates.has_sub_nyquist)
        {
            self.apply_ewa(&eta_u, ew, 3, gates.h, gates.w)
        } else {
            eta_u.clone()
        };
        let mut out = vec![0.0f32; 3 * hw];
        for i in 0..(3 * hw) {
            let g_term = match &jac {
                Some(jv) => {
                    let t = m_sqrt[i] * jv[i];
                    t * t
                }
                None => m_sqrt[i] * m_sqrt[i],
            };
            let coeff = 1.0 - 1.0 / (1.0 + g_term).sqrt();
            out[i] = (eta_u[i] - coeff * seen[i]) * gates.unlocked_f[i % hw];
        }
        out
    }

    /// Exact Papandreou-Yuille Dual Woodbury noise sampler when `projects_once == false`.
    pub fn sample_bridge_noise_solved(
        &self,
        eta1: &[f32],
        eta2: &[f32],
        gates: &MetricNyquistGates,
        u_state: Option<&[f32]>,
    ) -> (Vec<f32>, u32) {
        let hw = gates.h * gates.w;
        let mut eta1_u = vec![0.0f32; 3 * hw];
        for ch in 0..3 {
            let off = ch * hw;
            for i in 0..hw {
                eta1_u[off + i] = eta1[off + i] * gates.unlocked_f[i];
            }
        }
        let (m_sqrt, jac) = self.compute_obs_weight_sqrt(gates, u_state);
        let mut jac_u = vec![0.0f32; 3 * hw];
        for ch in 0..3 {
            let off = ch * hw;
            for i in 0..hw {
                let j = jac.as_ref().map_or(1.0, |jv| jv[off + i]);
                jac_u[off + i] = j * gates.unlocked_f[i];
            }
        }
        let a_eta1 = self.apply_a(&eta1_u, gates, &m_sqrt, &jac_u);
        let rhs: Vec<f32> = (0..(3 * hw)).map(|i| a_eta1[i] - eta2[i]).collect();
        let (z, iters) = self.solve_s_inv(&rhs, gates, &m_sqrt, &jac_u, self.cg_iters, 1e-7);
        let atz = self.apply_at(&z, gates, &m_sqrt, &jac_u);
        let out: Vec<f32> = (0..(3 * hw))
            .map(|i| (eta1_u[i] - atz[i]) * gates.unlocked_f[i % hw])
            .collect();
        (out, iters)
    }

    /// 1-step Gauss-Newton retraction onto nonlinear linear-HDR observation manifold
    /// `L_G phi^{-1}(u) = y_obs`.
    pub fn retract_to_observation_manifold(
        &self,
        u_pred: &[f32],
        y_obs_linear: &[f32],
        gates: &MetricNyquistGates,
        steps: usize,
        y_obs_already_filtered: bool,
    ) -> (Vec<f32>, u32) {
        if steps == 0 || !gates.has_sub_nyquist {
            return (u_pred.to_vec(), 0);
        }
        let hw = gates.h * gates.w;
        let mut any_retract = false;
        let mut retract_mask = vec![0.0f32; hw];
        for i in 0..hw {
            if gates.hard_obs[i] && gates.sub_nyquist[i] {
                retract_mask[i] = 1.0;
                any_retract = true;
            }
        }
        if !any_retract {
            return (u_pred.to_vec(), 0);
        }
        let ew = gates.ewa_weights.as_deref().expect("sub_nyquist weights");
        let y_clean: Vec<f32> = y_obs_linear
            .iter()
            .map(|&v| clean_finite(v, 0.0, 1e4, 0.0).max(0.0))
            .collect();
        let y_target = if y_obs_already_filtered {
            y_clean
        } else {
            self.apply_ewa(&y_clean, ew, 3, gates.h, gates.w)
        };

        let mut u = u_pred.to_vec();
        let mut total_iters = 0u32;
        for _ in 0..steps {
            let (m_sqrt, jac) = self.compute_obs_weight_sqrt(gates, Some(&u));
            let mut m_retract = vec![0.0f32; 3 * hw];
            let mut jac_u = vec![0.0f32; 3 * hw];
            for ch in 0..3 {
                let off = ch * hw;
                for i in 0..hw {
                    m_retract[off + i] = m_sqrt[off + i] * retract_mask[i];
                    let j = jac.as_ref().map_or(1.0, |jv| jv[off + i]);
                    jac_u[off + i] = j * gates.unlocked_f[i];
                }
            }
            let l_cur = LogRadianceCodec::decode_slice(&u);
            let l_cur_low = self.apply_ewa(&l_cur, ew, 3, gates.h, gates.w);
            let res: Vec<f32> = (0..(3 * hw))
                .map(|i| m_retract[i] * (l_cur_low[i] - y_target[i]))
                .collect();
            let (z, iters) = self.solve_s_inv(&res, gates, &m_retract, &jac_u, self.cg_iters, 1e-7);
            total_iters += iters;
            let atz = self.apply_at(&z, gates, &m_retract, &jac_u);
            for i in 0..(3 * hw) {
                let du = (-atz[i]).clamp(-1.5, 1.5);
                u[i] = (u[i] + du).clamp(-10.0, 10.0);
            }
        }
        (u, total_iters)
    }

    /// Deterministic Layer 1+2 + Metric-Nyquist Kalman/EWA base `L_init` (CHW `[3, H, W]`).
    pub fn compute_metric_nyquist_base(
        &self,
        inputs: &MetricNyquistBaseInputs<'_>,
        gates: &MetricNyquistGates,
    ) -> Vec<f32> {
        let MetricNyquistBaseInputs {
            direct_chw,
            indirect_diffuse_chw,
            indirect_specular_chw,
            volume_chw,
            sss_chw,
            footage_chw,
            footage_alpha,
            mode,
            direct_is_beauty,
        } = *inputs;
        let hw = gates.h * gates.w;
        let n = 3 * hw;
        let direct: Vec<f32> = direct_chw
            .iter()
            .map(|&v| clean_finite(v, 0.0, 1e4, 0.0))
            .collect();

        let mut has_indirect = false;
        let mut indirect_delta = vec![0.0f32; n];
        for pass in [
            indirect_diffuse_chw,
            indirect_specular_chw,
            volume_chw,
            sss_chw,
        ]
        .into_iter()
        .flatten()
        {
            has_indirect = true;
            for i in 0..n {
                indirect_delta[i] += clean_finite(pass[i], 0.0, 1e4, -1e4);
            }
        }

        let candidate: Vec<f32> = if has_indirect && !direct_is_beauty {
            (0..n).map(|i| direct[i] + indirect_delta[i]).collect()
        } else {
            direct
        };

        let Some(footage_raw) = footage_chw else {
            return candidate.into_iter().map(|v| v.max(0.0)).collect();
        };
        let footage: Vec<f32> = footage_raw
            .iter()
            .map(|&v| clean_finite(v, 0.0, 1e4, 0.0))
            .collect();
        let tau = self.prior_tau.max(1e-8);
        let k_eff: Vec<f32> = (0..hw)
            .map(|i| {
                let cover = footage_alpha
                    .map_or(1.0, |fa| clean_finite(fa[i], 0.0, 1.0, 0.0).clamp(0.0, 1.0));
                cover * (gates.prec[i] / (gates.prec[i] + tau))
            })
            .collect();

        let mut fused = vec![0.0f32; n];
        if let Some(ew) = gates
            .ewa_weights
            .as_deref()
            .filter(|_| gates.has_sub_nyquist)
        {
            let y_low = self.apply_ewa(&footage, ew, 3, gates.h, gates.w);
            let c_low = self.apply_ewa(&candidate, ew, 3, gates.h, gates.w);
            for ch in 0..3 {
                let off = ch * hw;
                for i in 0..hw {
                    let ke = k_eff[i];
                    let idx = off + i;
                    fused[idx] = if gates.sub_nyquist[i] {
                        let w_hi = gates.lam_min[i].max(0.0).sqrt().min(1.0);
                        let k_hi = ke * w_hi;
                        ((1.0 - ke) * c_low[idx] + ke * y_low[idx])
                            + ((1.0 - k_hi) * (candidate[idx] - c_low[idx])
                                + k_hi * (footage[idx] - y_low[idx]))
                    } else {
                        (1.0 - ke) * candidate[idx] + ke * footage[idx]
                    };
                }
            }
        } else {
            for ch in 0..3 {
                let off = ch * hw;
                for (i, &ke) in k_eff.iter().enumerate() {
                    let idx = off + i;
                    fused[idx] = (1.0 - ke) * candidate[idx] + ke * footage[idx];
                }
            }
        }

        // mode == 3 is "harmonize" (GLINT_MODES[3]).
        if mode == 3 && has_indirect {
            for ch in 0..3 {
                let off = ch * hw;
                for i in 0..hw {
                    fused[off + i] = (fused[off + i] + k_eff[i] * indirect_delta[off + i]).max(0.0);
                }
            }
        }

        for ch in 0..3 {
            let off = ch * hw;
            for i in 0..hw {
                if gates.hard_lock[i] {
                    fused[off + i] = footage[off + i];
                }
                fused[off + i] = fused[off + i].max(0.0);
            }
        }
        fused
    }
}

fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * std::f64::consts::PI / (len as f64);
        let (w_len_s, w_len_c) = ang.sin_cos();
        let half = len / 2;
        for start in (0..n).step_by(len) {
            let mut wr = 1.0f64;
            let mut wi = 0.0f64;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let vr = re[start + k + half];
                let vi = im[start + k + half];
                let v_re = vr * wr - vi * wi;
                let v_im = vr * wi + vi * wr;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let nwr = wr * w_len_c - wi * w_len_s;
                let nwi = wr * w_len_s + wi * w_len_c;
                wr = nwr;
                wi = nwi;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

fn dft1d_inplace(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    if n <= 1 {
        return;
    }
    if n.is_power_of_two() {
        fft_radix2_inplace(re, im, inverse);
        return;
    }
    // Bluestein chirp-z O(N log N) for arbitrary non-power-of-2 sizes.
    let m = (2 * n - 1).next_power_of_two();
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut a_re = vec![0.0f64; m];
    let mut a_im = vec![0.0f64; m];
    let mut b_re = vec![0.0f64; m];
    let mut b_im = vec![0.0f64; m];
    let mut chirp_re = vec![0.0f64; n];
    let mut chirp_im = vec![0.0f64; n];

    for k in 0..n {
        let sq = ((k as u128 * k as u128) % (2 * n as u128)) as f64;
        let ang = sign * std::f64::consts::PI * sq / (n as f64);
        let (s, c) = ang.sin_cos();
        chirp_re[k] = c;
        chirp_im[k] = s;
        a_re[k] = re[k] * c - im[k] * s;
        a_im[k] = re[k] * s + im[k] * c;
        b_re[k] = c;
        b_im[k] = -s;
        if k > 0 {
            b_re[m - k] = c;
            b_im[m - k] = -s;
        }
    }
    fft_radix2_inplace(&mut a_re, &mut a_im, false);
    fft_radix2_inplace(&mut b_re, &mut b_im, false);
    for i in 0..m {
        let ar = a_re[i];
        let ai = a_im[i];
        let br = b_re[i];
        let bi = b_im[i];
        a_re[i] = ar * br - ai * bi;
        a_im[i] = ar * bi + ai * br;
    }
    fft_radix2_inplace(&mut a_re, &mut a_im, true);
    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    for k in 0..n {
        let cr = chirp_re[k];
        let ci = chirp_im[k];
        re[k] = (a_re[k] * cr - a_im[k] * ci) * scale;
        im[k] = (a_re[k] * ci + a_im[k] * cr) * scale;
    }
}

fn dft2d_inplace(re: &mut [f64], im: &mut [f64], h: usize, w: usize, inverse: bool) {
    let mut row_re = vec![0.0f64; w];
    let mut row_im = vec![0.0f64; w];
    for y in 0..h {
        let off = y * w;
        row_re.copy_from_slice(&re[off..off + w]);
        row_im.copy_from_slice(&im[off..off + w]);
        dft1d_inplace(&mut row_re, &mut row_im, inverse);
        re[off..off + w].copy_from_slice(&row_re);
        im[off..off + w].copy_from_slice(&row_im);
    }
    let mut col_re = vec![0.0f64; h];
    let mut col_im = vec![0.0f64; h];
    for x in 0..w {
        for y in 0..h {
            col_re[y] = re[y * w + x];
            col_im[y] = im[y * w + x];
        }
        dft1d_inplace(&mut col_re, &mut col_im, inverse);
        for y in 0..h {
            re[y * w + x] = col_re[y];
            im[y * w + x] = col_im[y];
        }
    }
}
