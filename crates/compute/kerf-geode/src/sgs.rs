//! Track 10 Full Metriplectic / GENERIC $(L, M, e_{\text{sgs}})$ Wave-Packet SGS Closure.
//!
//! Mirrors `GeodeSolver.apply_metriplectic_sgs` in `geode/model.py`:
//! - **Step A**: Reversible gyroscopic vortex-tilting Poisson bracket $L = -L^\top$ via convex
//!   degree-weighted $SO(3)$ pairwise rotation (`so3_exp(omega_e)`), conserving momentum & KE.
//! - **Step B**: Dissipative conservative-flux cascade $M \ge 0$ (Gershgorin-clamped $\le 0.90$)
//!   cascading resolved KE drop into the persistent non-negative subgrid reservoir $e_{\text{sgs}}$.
//! - **Step C**: Energy-budgeted transverse shear backscatter ($e_{\text{sgs}} \to u$) clamped by
//!   exact closed-form quadratic root so $E_{\text{tot}}^{n+1} \le E_{\text{tot}}^n$ identically.

use crate::generated::{GEODE_SGS_CLUMPING_MAX, GEODE_SGS_OUT_CHANNELS, GEODE_SGS_SCALARS};
use crate::math::{cross3, dot3, robust_scale, safe_unit3, so3_exp};
use crate::weights::{
    dense_layer_silu, sigmoid_f32, softplus_f32, GeodeMzWeights, GeodeSgsWeights,
};
use kerf_sim::accel::{MoriZwanzigClosureReport, SubgridClosureReport, SubgridClosureState};
use std::any::Any;

/// Existential per-grid Metriplectic subgrid turbulent kinetic energy reservoir $e_{\text{sgs}} \ge 0$,
/// Track 19 non-exponential optical clumping $\beta \in [0, 2]$, and GEODE 0006 Mori–Zwanzig
/// internal memory state $z_c$.
#[derive(Clone, Debug, Default)]
pub struct GeodeMetriplecticState {
    pub e_sgs: Vec<f32>,
    pub clumping_beta: Vec<f32>,
    pub mz_internal: Vec<f32>,
}

impl GeodeMetriplecticState {
    pub fn new(num_bricks: usize) -> Self {
        Self::with_mz_internal(num_bricks, 0)
    }

    pub fn with_mz_internal(num_bricks: usize, mz_len: usize) -> Self {
        Self {
            e_sgs: vec![0.0; num_bricks],
            clumping_beta: vec![0.0; num_bricks],
            mz_internal: vec![0.0; mz_len],
        }
    }
}

impl SubgridClosureState for GeodeMetriplecticState {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn reset(&mut self) {
        self.e_sgs.fill(0.0);
        self.clumping_beta.fill(0.0);
        self.mz_internal.fill(0.0);
    }

    fn total_subgrid_energy(&self) -> f32 {
        self.e_sgs.iter().copied().sum()
    }

    fn optical_clumping_field(&self) -> Option<&[f32]> {
        (!self.clumping_beta.is_empty()).then_some(self.clumping_beta.as_slice())
    }

    fn internal_state(&self) -> Option<&[f32]> {
        (!self.mz_internal.is_empty()).then_some(self.mz_internal.as_slice())
    }

    fn internal_state_mut(&mut self) -> Option<&mut [f32]> {
        (!self.mz_internal.is_empty()).then_some(self.mz_internal.as_mut_slice())
    }

    fn clone_box(&self) -> Box<dyn SubgridClosureState> {
        Box::new(self.clone())
    }
}

/// Extracted 8-scalar edge feature tensor and global velocity scale for Track 10 SGS evaluation
/// (shared identically between CPU MLP and `geode_sgs_edge_coeffs` WGSL compute pass).
pub(crate) struct PreparedSgsFeatures {
    pub feats: Vec<f32>,
    pub u_scale: f32,
    pub max_shear_dt: f32,
    pub shear_dt: Vec<f32>,
}

pub(crate) fn extract_sgs_edge_features(
    u_bricks: &[[f32; 3]],
    edges: &[(u32, u32, [f32; 3], f32)],
    e_old: &[f32],
    k_wave: Option<&[[f32; 3]]>,
    dt: f32,
    voxel_size: f32,
) -> PreparedSgsFeatures {
    let n = u_bricks.len();
    let u_norms: Vec<f32> = u_bricks.iter().map(|u| dot3(*u, *u).sqrt()).collect();
    let u_scale = robust_scale(&u_norms, 1e-6);
    let u_sq_scale = (u_scale * u_scale).max(1e-12);
    let min_h = voxel_size.max(1e-5);
    let valid_k = k_wave.filter(|kw| kw.len() >= n);

    let mut feats = vec![0.0f32; edges.len() * GEODE_SGS_SCALARS];
    let mut shear_dt_vec = vec![0.0f32; edges.len()];
    let mut max_shear_dt = 0.0f32;
    for (ei, &(src, dst, dir, rest_len)) in edges.iter().enumerate() {
        let (u, v) = (src as usize, dst as usize);
        if u >= n || v >= n || u == v {
            continue;
        }
        let du = [
            u_bricks[v][0] - u_bricks[u][0],
            u_bricks[v][1] - u_bricks[u][1],
            u_bricks[v][2] - u_bricks[u][2],
        ];
        let du_norm = (dot3(du, du) + 1e-12).sqrt();
        let sdt = (du_norm / rest_len.max(min_h)) * dt;
        shear_dt_vec[ei] = sdt;
        max_shear_dt = max_shear_dt.max(sdt);
        let (du_hat, _) = safe_unit3(du, 1e-12);
        let div_align = dot3(du_hat, dir).abs().clamp(0.0, 1.0);
        let shear_align = (1.0_f32 - div_align * div_align).max(0.0).sqrt();
        let log_du = ((du_norm + 1e-8 * u_scale) / u_scale).ln().clamp(-8.0, 8.0);
        let ei_val = e_old.get(u).copied().unwrap_or(0.0).max(0.0);
        let ej_val = e_old.get(v).copied().unwrap_or(0.0).max(0.0);
        let e_mean_norm = (0.5 * (ei_val + ej_val) / u_sq_scale).clamp(0.0, 1e3);
        let e_diff_norm =
            ((ei_val - ej_val).abs() / (ei_val + ej_val + 1e-6 * u_sq_scale)).clamp(0.0, 1.0);
        let (wkb_edge_align, wkb_du_align) = if let Some(kw) = valid_k {
            let k_avg = [
                0.5 * (kw[u][0] + kw[v][0]),
                0.5 * (kw[u][1] + kw[v][1]),
                0.5 * (kw[u][2] + kw[v][2]),
            ];
            let (k_hat, k_n) = safe_unit3(k_avg, 1e-12);
            if k_n > 1e-10 {
                (
                    dot3(k_hat, dir).abs().clamp(0.0, 1.0),
                    dot3(k_hat, du_hat).abs().clamp(0.0, 1.0),
                )
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };
        let base = ei * GEODE_SGS_SCALARS;
        feats[base] = log_du;
        feats[base + 1] = sdt.clamp(0.0, 1e3).ln_1p();
        feats[base + 2] = div_align;
        feats[base + 3] = shear_align;
        feats[base + 4] = e_mean_norm.ln_1p();
        feats[base + 5] = e_diff_norm;
        feats[base + 6] = wkb_edge_align;
        feats[base + 7] = wkb_du_align;
    }
    PreparedSgsFeatures {
        feats,
        u_scale,
        max_shear_dt,
        shear_dt: shear_dt_vec,
    }
}

pub(crate) fn eval_sgs_head_cpu(
    sgs: &GeodeSgsWeights,
    feats: &[f32],
    num_edges: usize,
) -> Vec<f32> {
    let mut raw = vec![0.0f32; num_edges * GEODE_SGS_OUT_CHANNELS];
    let mut h1 = vec![0.0f32; sgs.hidden];
    for e in 0..num_edges {
        let f_slice = &feats[e * GEODE_SGS_SCALARS..(e + 1) * GEODE_SGS_SCALARS];
        dense_layer_silu(
            f_slice,
            &sgs.w0,
            &sgs.b0,
            GEODE_SGS_SCALARS,
            sgs.hidden,
            true,
            &mut h1,
        );
        let out_slice = &mut raw[e * GEODE_SGS_OUT_CHANNELS..(e + 1) * GEODE_SGS_OUT_CHANNELS];
        dense_layer_silu(
            &h1,
            &sgs.w1,
            &sgs.b1,
            sgs.hidden,
            GEODE_SGS_OUT_CHANNELS,
            false,
            out_slice,
        );
    }
    raw
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MetriplecticParams {
    pub dt: f32,
    pub use_metriplectic: bool,
    pub rev_max_angle: f32,
}

/// Apply Track 10 Metriplectic $(L, M, e_{\text{sgs}})$ update from pre-evaluated raw 3-channel
/// logits `[nu_diss_logit, rev_logit, bs_logit]` per edge (shared by CPU and GPU paths).
pub(crate) fn apply_metriplectic_from_raw(
    u_bricks: &mut [[f32; 3]],
    edges: &[(u32, u32, [f32; 3], f32)],
    prep: &PreparedSgsFeatures,
    raw: &[f32],
    params: MetriplecticParams,
    state: Option<&mut dyn SubgridClosureState>,
) -> SubgridClosureReport {
    let (dt, use_metriplectic, sgs_rev_max_angle) =
        (params.dt, params.use_metriplectic, params.rev_max_angle);
    let n = u_bricks.len();
    let ke_before = 0.5
        * u_bricks
            .iter()
            .map(|u| f64::from(dot3(*u, *u)))
            .sum::<f64>();

    let mut state_ref = state.and_then(|s| s.as_any_mut().downcast_mut::<GeodeMetriplecticState>());
    let track_reservoir = state_ref.is_some();
    if let Some(st) = state_ref.as_deref_mut() {
        if st.e_sgs.len() != n {
            st.e_sgs.resize(n, 0.0);
        }
        if st.clumping_beta.len() != n {
            st.clumping_beta.resize(n, 0.0);
        }
    }
    let e_old: Vec<f32> = match state_ref.as_deref() {
        Some(st) => st.e_sgs.iter().map(|&v| v.max(0.0)).collect(),
        None => vec![0.0; n],
    };
    let e_sgs_before: f64 = e_old.iter().map(|&v| f64::from(v)).sum();

    if n == 0 || edges.is_empty() || dt <= 0.0 {
        if let Some(st) = state_ref {
            st.clumping_beta.fill(0.0);
        }
        return SubgridClosureReport {
            ke_before: ke_before as f32,
            ke_after: ke_before as f32,
            sgs_energy_before: e_sgs_before as f32,
            sgs_energy_after: e_sgs_before as f32,
            momentum_drift: 0.0,
            rev_flux_norm: 0.0,
            backscatter_ke: 0.0,
            max_shear_dt: 0.0,
            bkm_triggered: false,
        };
    }

    let u_orig = u_bricks.to_vec();
    let u_scale = prep.u_scale;
    let u_sq_scale = (u_scale * u_scale).max(1e-12);

    // Track 19 — Non-exponential optical clumping parameter beta in [0, GEODE_SGS_CLUMPING_MAX].
    // Exact zero at e_sgs == 0 (laminar flow -> standard Beer-Lambert law).
    let mut clumping_beta = vec![0.0f32; n];
    if GEODE_SGS_OUT_CHANNELS >= 4 {
        let mut beta_sum = vec![0.0f32; n];
        let mut beta_deg = vec![0.0f32; n];
        for (ei, &(src, dst, _, _)) in edges.iter().enumerate() {
            let (u, v) = (src as usize, dst as usize);
            if u >= n || v >= n || u == v {
                continue;
            }
            let e_mean_norm = (0.5 * (e_old[u] + e_old[v]) / u_sq_scale).clamp(0.0, 1e3);
            let turb_gate = e_mean_norm / (e_mean_norm + 0.05);
            let b_edge = GEODE_SGS_CLUMPING_MAX
                * sigmoid_f32(raw[ei * GEODE_SGS_OUT_CHANNELS + 3])
                * turb_gate;
            beta_sum[u] += b_edge;
            beta_sum[v] += b_edge;
            beta_deg[u] += 1.0;
            beta_deg[v] += 1.0;
        }
        for i in 0..n {
            if e_old[i] > 0.0 && beta_deg[i] > 0.0 {
                clumping_beta[i] = (beta_sum[i] / beta_deg[i]).clamp(0.0, GEODE_SGS_CLUMPING_MAX);
            }
        }
    }

    // Step A — Reversible Gyroscopic Vortex-Tilting Poisson Bracket L = -L^T
    let mut u_rev = u_orig.clone();
    let mut rev_flux_norm = 0.0f32;
    if use_metriplectic && sgs_rev_max_angle > 0.0 {
        let mut node_deg = vec![0.0f32; n];
        for &(src, dst, _, _) in edges {
            let (u, v) = (src as usize, dst as usize);
            if u < n && v < n && u != v {
                node_deg[u] += 1.0;
                node_deg[v] += 1.0;
            }
        }
        let mut delta_rev = vec![[0.0f32; 3]; n];
        for (ei, &(src, dst, dir, _)) in edges.iter().enumerate() {
            let (u, v) = (src as usize, dst as usize);
            if u >= n || v >= n || u == v {
                continue;
            }
            let du = [
                u_orig[v][0] - u_orig[u][0],
                u_orig[v][1] - u_orig[u][1],
                u_orig[v][2] - u_orig[u][2],
            ];
            let du_norm = (dot3(du, du) + 1e-12).sqrt();
            let rev_logit = raw[ei * GEODE_SGS_OUT_CHANNELS + 1];
            let sdt = prep.shear_dt[ei].clamp(0.0, 10.0);
            let theta_rev = sgs_rev_max_angle * rev_logit.tanh() * sdt.tanh();
            let axis_raw = cross3(du, dir);
            let (axis_hat, axis_n) = safe_unit3(axis_raw, 1e-8 * u_scale);
            let sin_gate = (axis_n / (du_norm + 1e-8 * u_scale)).clamp(0.0, 1.0);
            let ang = theta_rev * sin_gate;
            let r_mat = so3_exp([axis_hat[0] * ang, axis_hat[1] * ang, axis_hat[2] * ang]);
            let du_rot = [
                r_mat[0] * du[0] + r_mat[1] * du[1] + r_mat[2] * du[2],
                r_mat[3] * du[0] + r_mat[4] * du[1] + r_mat[5] * du[2],
                r_mat[6] * du[0] + r_mat[7] * du[1] + r_mat[8] * du[2],
            ];
            let alpha_e = 1.0 / node_deg[u].max(node_deg[v]).max(1.0);
            let half_a = 0.5 * alpha_e;
            for a in 0..3 {
                let f = half_a * (du[a] - du_rot[a]);
                delta_rev[u][a] += f;
                delta_rev[v][a] -= f;
            }
        }
        let mut r_norm2 = 0.0f64;
        for i in 0..n {
            for a in 0..3 {
                u_rev[i][a] += delta_rev[i][a];
                r_norm2 += f64::from(delta_rev[i][a]) * f64::from(delta_rev[i][a]);
            }
        }
        rev_flux_norm = r_norm2.sqrt() as f32;
    }

    // Step B — Dissipative Conservative Flux M >= 0 (Gershgorin bound <= 0.90)
    let mut c_raw = vec![0.0f32; edges.len()];
    let mut deg_c = vec![0.0f32; n];
    for (ei, &(src, dst, _, _)) in edges.iter().enumerate() {
        let (u, v) = (src as usize, dst as usize);
        if u >= n || v >= n || u == v {
            continue;
        }
        let nu_diss = softplus_f32(raw[ei * GEODE_SGS_OUT_CHANNELS]);
        let c = nu_diss * prep.shear_dt[ei].clamp(0.0, 10.0);
        c_raw[ei] = c;
        deg_c[u] += c;
        deg_c[v] += c;
    }
    let mut c_safe = vec![0.0f32; edges.len()];
    let mut u_mid = u_rev.clone();
    let mut node_diss_w = vec![0.0f64; n];
    for (ei, &(src, dst, _, _)) in edges.iter().enumerate() {
        let (u, v) = (src as usize, dst as usize);
        if u >= n || v >= n || u == v {
            continue;
        }
        let cs = c_raw[ei] * (0.90 / deg_c[u].max(deg_c[v]).max(0.90));
        c_safe[ei] = cs;
        let du_r = [
            u_rev[v][0] - u_rev[u][0],
            u_rev[v][1] - u_rev[u][1],
            u_rev[v][2] - u_rev[u][2],
        ];
        for a in 0..3 {
            let f = cs * du_r[a];
            u_mid[u][a] += f;
            u_mid[v][a] -= f;
        }
        let ew = 0.5 * f64::from(cs) * f64::from(dot3(du_r, du_r));
        node_diss_w[u] += ew;
        node_diss_w[v] += ew;
    }

    let ke_mid = 0.5 * u_mid.iter().map(|u| f64::from(dot3(*u, *u))).sum::<f64>();
    let ke_drop = (ke_before - ke_mid).max(0.0);
    let decay = (-0.25f64 * f64::from(dt)).exp();
    let w_sum: f64 = node_diss_w.iter().sum();
    let mut e_mid = vec![0.0f64; n];
    for i in 0..n {
        let cascade = if w_sum > 1e-18 {
            0.65 * ke_drop * (node_diss_w[i] / w_sum)
        } else {
            0.0
        };
        e_mid[i] = (f64::from(e_old[i]) * decay + cascade).max(0.0);
    }

    // Step C — Energy-Budgeted Controlled Shear Backscatter (e_sgs -> u)
    let e_mid_sum: f64 = e_mid.iter().sum();
    let mut bs_ke_val = 0.0f64;
    let mut u_new = u_mid.clone();
    let mut e_new = e_mid.clone();
    if use_metriplectic && track_reservoir && e_mid_sum > 1e-12 {
        let mut delta_bs = vec![[0.0f32; 3]; n];
        for (ei, &(src, dst, dir, _)) in edges.iter().enumerate() {
            let (u, v) = (src as usize, dst as usize);
            if u >= n || v >= n || u == v {
                continue;
            }
            let bs_gate = 0.5 * sigmoid_f32(raw[ei * GEODE_SGS_OUT_CHANNELS + 2]);
            let e_amp = ((0.5 * (e_mid[u] + e_mid[v]) / f64::from(u_sq_scale))
                .max(0.0)
                .sqrt() as f32)
                .clamp(0.0, 2.0);
            let du_m = [
                u_mid[v][0] - u_mid[u][0],
                u_mid[v][1] - u_mid[u][1],
                u_mid[v][2] - u_mid[u][2],
            ];
            let par = dot3(du_m, dir);
            let du_perp = [
                du_m[0] - par * dir[0],
                du_m[1] - par * dir[1],
                du_m[2] - par * dir[2],
            ];
            let c_bs = (bs_gate * e_amp * c_safe[ei].min(0.25)).clamp(0.0, 0.25);
            for a in 0..3 {
                let f = -c_bs * du_perp[a];
                delta_bs[u][a] += f;
                delta_bs[v][a] -= f;
            }
        }
        let e_avail = 0.5 * e_mid_sum;
        let (mut a_q, mut b_q) = (0.0f64, 0.0f64);
        for i in 0..n {
            for a in 0..3 {
                let d = f64::from(delta_bs[i][a]);
                a_q += 0.5 * d * d;
                b_q += f64::from(u_mid[i][a]) * d;
            }
        }
        let s_bs = if a_q + b_q > e_avail && a_q > 1e-18 {
            let disc = (b_q * b_q + 4.0 * a_q * e_avail).max(0.0);
            ((-b_q + disc.sqrt()) / (2.0 * a_q)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mut ke_after_bs = 0.0f64;
        for i in 0..n {
            for a in 0..3 {
                u_new[i][a] = u_mid[i][a] + (s_bs * f64::from(delta_bs[i][a])) as f32;
                ke_after_bs += 0.5 * f64::from(u_new[i][a]) * f64::from(u_new[i][a]);
            }
        }
        let dk_actual = (ke_after_bs - ke_mid).max(0.0);
        let deduct = (dk_actual / e_mid_sum.max(1e-18)).clamp(0.0, 1.0);
        for v in &mut e_new {
            *v = (*v * (1.0 - deduct)).max(0.0);
        }
        bs_ke_val = dk_actual;
    }

    let mut mom = [0.0f64; 3];
    let mut ke_after = 0.0f64;
    for i in 0..n {
        for a in 0..3 {
            mom[a] += f64::from(u_new[i][a]) - f64::from(u_orig[i][a]);
            u_bricks[i][a] = u_new[i][a];
            ke_after += 0.5 * f64::from(u_new[i][a]) * f64::from(u_new[i][a]);
        }
    }
    let e_sgs_after: f64 = e_new.iter().sum();
    if let Some(st) = state_ref {
        for (dst, &val) in st.e_sgs.iter_mut().zip(&e_new) {
            *dst = val as f32;
        }
        st.clumping_beta.copy_from_slice(&clumping_beta);
    }
    SubgridClosureReport {
        ke_before: ke_before as f32,
        ke_after: ke_after as f32,
        sgs_energy_before: e_sgs_before as f32,
        sgs_energy_after: e_sgs_after as f32,
        momentum_drift: (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt() as f32,
        rev_flux_norm,
        backscatter_ke: bs_ke_val as f32,
        max_shear_dt: prep.max_shear_dt,
        bkm_triggered: prep.max_shear_dt > 0.8,
    }
}

/// CPU entry point for Track 10 WKB-aligned Metriplectic SGS closure.
pub(crate) fn apply_metriplectic_sgs_cpu(
    sgs: &GeodeSgsWeights,
    u_bricks: &mut [[f32; 3]],
    edges: &[(u32, u32, [f32; 3], f32)],
    k_wave: Option<&[[f32; 3]]>,
    voxel_size: f32,
    params: MetriplecticParams,
    mut state: Option<&mut dyn SubgridClosureState>,
) -> SubgridClosureReport {
    let mut e_snapshot = vec![0.0f32; u_bricks.len()];
    if let Some(st) = state
        .as_deref_mut()
        .and_then(|s| s.as_any_mut().downcast_mut::<GeodeMetriplecticState>())
    {
        for (dst, &val) in e_snapshot.iter_mut().zip(&st.e_sgs) {
            *dst = val.max(0.0);
        }
    }
    let prep =
        extract_sgs_edge_features(u_bricks, edges, &e_snapshot, k_wave, params.dt, voxel_size);
    let raw = eval_sgs_head_cpu(sgs, &prep.feats, edges.len());
    apply_metriplectic_from_raw(u_bricks, edges, &prep, &raw, params, state)
}

fn invert_dense_f64(a: &[f64], m: usize) -> Option<Vec<f64>> {
    let w = 2 * m;
    let mut aug = vec![0.0f64; m * w];
    for r in 0..m {
        aug[r * w..r * w + m].copy_from_slice(&a[r * m..(r + 1) * m]);
        aug[r * w + m + r] = 1.0;
    }
    for col in 0..m {
        let (piv_row, piv_abs) = (col..m)
            .map(|r| (r, aug[r * w + col].abs()))
            .max_by(|x, y| x.1.total_cmp(&y.1))?;
        if !piv_abs.is_finite() || piv_abs < 1e-18 {
            return None;
        }
        if piv_row != col {
            for c in 0..w {
                aug.swap(col * w + c, piv_row * w + c);
            }
        }
        let inv_piv = 1.0 / aug[col * w + col];
        for c in col..w {
            aug[col * w + c] *= inv_piv;
        }
        for r in (0..m).filter(|&r| r != col) {
            let f = aug[r * w + col];
            for c in col..w {
                aug[r * w + c] -= f * aug[col * w + c];
            }
        }
    }
    Some(
        (0..m)
            .flat_map(|r| aug[r * w + m..(r + 1) * w].iter().copied())
            .collect(),
    )
}

fn tril_gram(raw: &[f32], m: usize, floor: f64) -> Vec<f64> {
    (0..m * m)
        .map(|idx| {
            let (r, c) = (idx / m, idx % m);
            let s: f64 = (0..=r.min(c))
                .map(|k| f64::from(raw[r * m + k]) * f64::from(raw[c * m + k]))
                .sum();
            s + if r == c { floor } else { 0.0 }
        })
        .collect()
}

#[inline]
fn matmul_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|idx| {
            (0..k)
                .map(|j| a[(idx / n) * k + j] * b[j * n + (idx % n)])
                .sum()
        })
        .collect()
}

struct MzOp {
    n: usize,
    d: usize,
    dz: usize,
    q_z: Vec<f64>,
    j_minus_r_q: Vec<f64>,
    r_p: Vec<f64>,
    b_z: Vec<f64>,
    b_z_nbr: Vec<f64>,
    edges: Vec<(usize, usize, f64)>,
    node_w2: Vec<f64>,
}

impl MzOp {
    fn new(mz: &GeodeMzWeights, n: usize, raw_edges: &[(u32, u32)]) -> Self {
        let (d, dz) = (mz.cfg.state_dim.max(1), mz.cfg.internal_dim.max(1));
        let q_z = tril_gram(&mz.l_q_raw, dz, f64::from(mz.cfg.spd_floor).max(1e-12));
        let r_z = tril_gram(
            &mz.l_rz_raw,
            dz,
            f64::from(mz.cfg.dissipative_floor).max(0.0),
        );
        let r_p = tril_gram(&mz.l_rp_raw, d, 0.0);
        let j_minus_r: Vec<f64> = (0..dz * dz)
            .map(|i| f64::from(mz.a_j[i]) - f64::from(mz.a_j[(i % dz) * dz + (i / dz)]) - r_z[i])
            .collect();
        let j_minus_r_q = matmul_f64(&j_minus_r, &q_z, dz, dz, dz);
        let (mut deg, mut deg_w, mut node_w2) = (vec![0.0f64; n], vec![0.0; n], vec![0.0; n]);
        let filtered: Vec<(usize, usize)> = if mz.cfg.two_hop {
            raw_edges
                .iter()
                .filter_map(|&(su, sv)| {
                    let (u, v) = (su as usize, sv as usize);
                    (u < n && v < n && u != v).then(|| {
                        deg[u] += 1.0;
                        deg[v] += 1.0;
                        (u, v)
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        let edges = filtered
            .into_iter()
            .map(|(u, v)| {
                let w_e = 1.0 / (deg[u] * deg[v]).max(1.0).sqrt();
                for end in [u, v] {
                    deg_w[end] += w_e;
                    node_w2[end] += w_e * w_e;
                }
                (u, v, w_e)
            })
            .collect();
        for (nw, dw) in node_w2.iter_mut().zip(&deg_w) {
            *nw += dw * dw;
        }
        Self {
            n,
            d,
            dz,
            q_z,
            j_minus_r_q,
            r_p,
            b_z: mz.b_z.iter().map(|&v| f64::from(v)).collect(),
            b_z_nbr: mz.b_z_nbr.iter().map(|&v| f64::from(v)).collect(),
            edges,
            node_w2,
        }
    }

    fn apply_b(&self, v: &[f64], out: &mut [f64], transpose: bool) {
        let (d, dz) = (self.d, self.dz);
        let (in_dim, out_dim) = if transpose { (dz, d) } else { (d, dz) };
        for i in 0..self.n {
            let xi = &v[i * in_dim..(i + 1) * in_dim];
            let oi = &mut out[i * out_dim..(i + 1) * out_dim];
            for r in 0..out_dim {
                oi[r] = (0..in_dim)
                    .map(|c| {
                        let b = if transpose {
                            self.b_z[c * d + r]
                        } else {
                            self.b_z[r * d + c]
                        };
                        b * xi[c]
                    })
                    .sum();
            }
        }
        for &(u, w, we) in &self.edges {
            for r in 0..out_dim {
                let acc: f64 = (0..in_dim)
                    .map(|c| {
                        let b = if transpose {
                            self.b_z_nbr[c * d + r]
                        } else {
                            self.b_z_nbr[r * d + c]
                        };
                        b * (v[u * in_dim + c] - v[w * in_dim + c])
                    })
                    .sum();
                out[u * out_dim + r] += we * acc;
                out[w * out_dim + r] -= we * acc;
            }
        }
    }

    fn quad_z(&self, z: &[f64]) -> f64 {
        let dz = self.dz;
        (0..self.n)
            .map(|i| {
                let zi = &z[i * dz..(i + 1) * dz];
                (0..dz)
                    .map(|r| {
                        0.5 * zi[r] * (0..dz).map(|c| self.q_z[r * dz + c] * zi[c]).sum::<f64>()
                    })
                    .sum::<f64>()
            })
            .sum()
    }

    fn energy(&self, p: &[f64], z: &[f64]) -> f64 {
        0.5 * p.iter().map(|v| v * v).sum::<f64>() + self.quad_z(z)
    }

    fn step_midpoint_once(
        &self,
        p0: &[f64],
        z0: &[f64],
        h: f64,
    ) -> Option<(Vec<f64>, Vec<f64>, bool)> {
        let (n, d, dz) = (self.n, self.d, self.dz);
        let a_z: Vec<f64> = (0..dz * dz)
            .map(|idx| {
                (if idx / dz == idx % dz { 1.0 } else { 0.0 }) - 0.5 * h * self.j_minus_r_q[idx]
            })
            .collect();
        let a_z_inv = invert_dense_f64(&a_z, dz)?;
        let qz_azinv = matmul_f64(&self.q_z, &a_z_inv, dz, dz, dz);
        let schur = |b: &[f64]| -> Vec<f64> {
            let qb = matmul_f64(&qz_azinv, b, dz, dz, d);
            let bt: Vec<f64> = (0..d * dz)
                .map(|idx| b[(idx % dz) * d + (idx / dz)])
                .collect();
            matmul_f64(&bt, &qb, d, dz, d)
                .into_iter()
                .map(|v| 0.5 * h * v)
                .collect()
        };
        let (s_loc, s_nbr) = (schur(&self.b_z), schur(&self.b_z_nbr));
        let mut j_loc_inv = Vec::with_capacity(n * d * d);
        for i in 0..n {
            let w2 = self.node_w2[i];
            let j_blk: Vec<f64> = (0..d * d)
                .map(|idx| {
                    let s = self.r_p[idx] + s_loc[idx] + w2 * s_nbr[idx];
                    (if idx / d == idx % d { 2.0 } else { 0.0 }) + h * s
                })
                .collect();
            j_loc_inv.extend_from_slice(&invert_dense_f64(&j_blk, d)?);
        }

        let (mut b_buf, mut qz_buf, mut bt_buf) =
            (vec![0.0; n * dz], vec![0.0; n * dz], vec![0.0; n * d]);
        let mut eval_res = |pm: &[f64], zm: &mut [f64], res: &mut [f64]| -> f64 {
            self.apply_b(pm, &mut b_buf, false);
            for i in 0..n {
                for r in 0..dz {
                    zm[i * dz + r] = (0..dz)
                        .map(|c| {
                            a_z_inv[r * dz + c] * (z0[i * dz + c] + 0.5 * h * b_buf[i * dz + c])
                        })
                        .sum();
                }
                for r in 0..dz {
                    qz_buf[i * dz + r] =
                        (0..dz).map(|c| self.q_z[r * dz + c] * zm[i * dz + c]).sum();
                }
            }
            self.apply_b(&qz_buf, &mut bt_buf, true);
            let mut max_r = 0.0f64;
            for i in 0..n {
                for a in 0..d {
                    let rp_v: f64 = (0..d).map(|c| self.r_p[a * d + c] * pm[i * d + c]).sum();
                    let idx = i * d + a;
                    res[idx] = 2.0 * (pm[idx] - p0[idx]) + h * (bt_buf[idx] + rp_v);
                    max_r = max_r.max(res[idx].abs());
                }
            }
            max_r
        };

        let (mut p_mid, mut z_mid, mut res) = (p0.to_vec(), vec![0.0; n * dz], vec![0.0; n * d]);
        let (mut dp, mut cand_p, mut cand_z, mut cand_r) = (
            vec![0.0; n * d],
            vec![0.0; n * d],
            vec![0.0; n * dz],
            vec![0.0; n * d],
        );
        let tol_s = 1e-11 * p0.iter().chain(z0).fold(1.0f64, |m, &v| m.max(v.abs()));
        let mut res_max = eval_res(&p_mid, &mut z_mid, &mut res);
        let mut converged = res_max.is_finite() && res_max <= tol_s;

        for _ in 0..16 {
            if converged {
                break;
            }
            for i in 0..n {
                let ji = &j_loc_inv[i * d * d..(i + 1) * d * d];
                for a in 0..d {
                    dp[i * d + a] = -(0..d).map(|c| ji[a * d + c] * res[i * d + c]).sum::<f64>();
                }
            }
            let (mut best_norm, mut best_p, mut best_z, mut best_r) =
                (f64::INFINITY, p_mid.clone(), z_mid.clone(), res.clone());
            for alpha in [1.0, 0.5, 0.25, 0.125] {
                for k in 0..(n * d) {
                    cand_p[k] = p_mid[k] + alpha * dp[k];
                }
                let cn = eval_res(&cand_p, &mut cand_z, &mut cand_r);
                if cn.is_finite() && cn < best_norm {
                    best_norm = cn;
                    best_p.copy_from_slice(&cand_p);
                    best_z.copy_from_slice(&cand_z);
                    best_r.copy_from_slice(&cand_r);
                    if best_norm < res_max {
                        break;
                    }
                }
            }
            (p_mid, z_mid, res, res_max) = (best_p, best_z, best_r, best_norm);
            converged = res_max.is_finite() && res_max <= tol_s;
        }
        let p1 = p_mid.iter().zip(p0).map(|(&m, &o)| 2.0 * m - o).collect();
        let z1 = z_mid.iter().zip(z0).map(|(&m, &o)| 2.0 * m - o).collect();
        Some((p1, z1, converged))
    }

    fn step_adaptive(&self, p0: &[f64], z0: &[f64], h: f64, depth: usize) -> (Vec<f64>, Vec<f64>) {
        let e0 = self.energy(p0, z0);
        if let Some((p1, z1, conv)) = self.step_midpoint_once(p0, z0, h) {
            let e1 = self.energy(&p1, &z1);
            let ok = conv
                && e1.is_finite()
                && p1.iter().chain(&z1).all(|v| v.is_finite())
                && (e1 - e0) <= 1e-11 * e0.abs().max(1.0);
            if ok {
                return (p1, z1);
            }
        }
        if depth >= 8 {
            return (p0.to_vec(), z0.to_vec());
        }
        let (pm, zm) = self.step_adaptive(p0, z0, 0.5 * h, depth + 1);
        self.step_adaptive(&pm, &zm, 0.5 * h, depth + 1)
    }
}

/// Apply one structurally passive Damped Block-Newton Implicit-Midpoint Mori–Zwanzig GENERIC step
/// over arbitrary graph adjacency `edges` (matching `geode/closure/mori_zwanzig.py`).
pub(crate) fn apply_mori_zwanzig_cpu(
    mz: &GeodeMzWeights,
    _q_c: &[f64],
    p_c: &mut [f64],
    z_c: &mut [f64],
    edges: &[(u32, u32)],
    dt: f64,
) -> MoriZwanzigClosureReport {
    let (d, dz) = (mz.cfg.state_dim.max(1), mz.cfg.internal_dim.max(1));
    if p_c.is_empty()
        || !p_c.len().is_multiple_of(d)
        || z_c.len() != (p_c.len() / d) * dz
        || !(dt.is_finite() && dt > 0.0)
    {
        return MoriZwanzigClosureReport {
            passive: true,
            ..MoriZwanzigClosureReport::default()
        };
    }
    let op = MzOp::new(mz, p_c.len() / d, edges);
    let (h_z_before, e_before) = (op.quad_z(z_c), op.energy(p_c, z_c));
    let (p_next, z_next) = op.step_adaptive(p_c, z_c, dt, 0);
    let (h_z_after, e_after) = (op.quad_z(&z_next), op.energy(&p_next, &z_next));
    p_c.copy_from_slice(&p_next);
    z_c.copy_from_slice(&z_next);
    MoriZwanzigClosureReport {
        energy_before: e_before,
        energy_after: e_after,
        internal_energy_before: h_z_before,
        internal_energy_after: h_z_after,
        dissipated_energy: (e_before - e_after).max(0.0),
        passive: e_after <= e_before + 1e-11 * e_before.abs().max(1.0),
    }
}
