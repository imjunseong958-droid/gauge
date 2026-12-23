//! Track 10 Full Metriplectic / GENERIC $(L, M, e_{\text{sgs}})$ Wave-Packet SGS Closure.
//!
//! Mirrors `GeodeSolver.apply_metriplectic_sgs` in `geode/model.py`:
//! - **Step A**: Reversible gyroscopic vortex-tilting Poisson bracket $L = -L^\top$ via convex
//!   degree-weighted $SO(3)$ pairwise rotation (`so3_exp(omega_e)`), conserving momentum & KE.
//! - **Step B**: Dissipative conservative-flux cascade $M \ge 0$ (Gershgorin-clamped $\le 0.90$)
//!   cascading resolved KE drop into the persistent non-negative subgrid reservoir $e_{\text{sgs}}$.
//! - **Step C**: Energy-budgeted transverse shear backscatter ($e_{\text{sgs}} \to u$) clamped by
//!   exact closed-form quadratic root so $E_{\text{tot}}^{n+1} \le E_{\text{tot}}^n$ identically.

use crate::generated::{
    MoriZwanzigConfig, GEODE_SGS_CLUMPING_MAX, GEODE_SGS_OUT_CHANNELS, GEODE_SGS_SCALARS,
};
use crate::math::{cross3, dot3, robust_scale, safe_unit3, so3_exp};
use crate::weights::{dense_layer_silu, sigmoid_f32, softplus_f32, GeodeSgsWeights};
use kerf_kmdl::{ModelCapsule, ModelCapsuleBuilder};
use kerf_sim::accel::{MoriZwanzigClosureReport, SubgridClosureReport, SubgridClosureState};
use std::any::Any;

/// Existential per-grid Metriplectic subgrid turbulent kinetic energy reservoir $e_{\text{sgs}} \ge 0$
/// and Track 19 non-exponential optical clumping parameter $\beta \in [0, 2]$.
#[derive(Clone, Debug, Default)]
pub struct GeodeMetriplecticState {
    pub e_sgs: Vec<f32>,
    pub clumping_beta: Vec<f32>,
}

impl GeodeMetriplecticState {
    pub fn new(num_bricks: usize) -> Self {
        Self {
            e_sgs: vec![0.0; num_bricks],
            clumping_beta: vec![0.0; num_bricks],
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
    }

    fn total_subgrid_energy(&self) -> f32 {
        self.e_sgs.iter().copied().sum()
    }

    fn optical_clumping_field(&self) -> Option<&[f32]> {
        (!self.clumping_beta.is_empty()).then_some(self.clumping_beta.as_slice())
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

/// Unpacked GEODE 0006 Mori–Zwanzig internal-state (`z_c`) + 2-hop passive GENERIC closure
/// weights (`mz.*`), guaranteeing $\Delta H_{\text{tot}} \le 0$ structurally.
#[derive(Clone, Debug)]
pub(crate) struct GeodeMzWeights {
    pub cfg: MoriZwanzigConfig,
    /// Lower-triangular Cholesky factor $L_Q$ (`d_z x d_z`) defining $Q_z = L_Q L_Q^\top + \varepsilon I \succ 0$.
    pub q_factor: Vec<f32>,
    /// Factor $L_R$ (`d_z x d_z`) defining $R_z = L_R L_R^\top + \varepsilon_R I \succeq 0$.
    pub r_factor: Vec<f32>,
    /// Skew-symmetric internal generator $A_J$ (`d_z x d_z`) -> $J_z = A_J - A_J^\top$.
    pub j_skew: Vec<f32>,
    /// Reversible 2-hop coupling $B$ (`d_z x 3`) coupling `(p_i, p_{i-1}, p_{i+1})` <-> `z_i`.
    pub b_couple: Vec<f32>,
    /// Resolved momentum dissipation floor $R_p \ge 0$ (`1`).
    pub r_p_logit: f32,
}

impl GeodeMzWeights {
    pub fn from_capsule(
        capsule: &ModelCapsule,
        cfg: MoriZwanzigConfig,
    ) -> Result<Option<Self>, String> {
        if capsule.tensor_spec("mz.q_factor").is_err() {
            return Ok(None);
        }
        let dz = cfg.internal_dim.max(1);
        let load = |name: &str, want: usize| -> Result<Vec<f32>, String> {
            let v = capsule
                .tensor_f32(name)
                .map_err(|e| format!("loading GEODE 0006 MZ tensor '{name}': {e}"))?;
            if v.len() != want {
                return Err(format!(
                    "GEODE 0006 MZ tensor '{name}' length mismatch: got {}, expected {want}",
                    v.len()
                ));
            }
            Ok(v)
        };
        let q_factor = load("mz.q_factor", dz * dz)?;
        let r_factor = load("mz.r_factor", dz * dz)?;
        let j_skew = load("mz.j_skew", dz * dz)?;
        let b_couple = load("mz.b_couple", dz * 3)?;
        let r_p = load("mz.r_p_logit", 1)?;
        Ok(Some(Self {
            cfg,
            q_factor,
            r_factor,
            j_skew,
            b_couple,
            r_p_logit: r_p[0],
        }))
    }
}

/// Append deterministically initialized passive `mz.*` tensors into a `.kmdl` capsule builder.
pub(crate) fn append_mz_tensors<F>(
    mut builder: ModelCapsuleBuilder,
    cfg: MoriZwanzigConfig,
    use_f16: bool,
    mut next_vec: F,
) -> ModelCapsuleBuilder
where
    F: FnMut(usize, f32) -> Vec<f32>,
{
    let push = |b: ModelCapsuleBuilder, name: &str, shape: Vec<u32>, data: &[f32]| {
        if use_f16 {
            b.add_tensor_f16_from_f32(name, shape, data)
        } else {
            b.add_tensor_f32(name, shape, data)
        }
    };
    let dz = cfg.internal_dim.max(1);
    let mut q_init = vec![0.0f32; dz * dz];
    let mut r_init = vec![0.0f32; dz * dz];
    for i in 0..dz {
        q_init[i * dz + i] = 1.0;
        r_init[i * dz + i] = 0.25;
    }
    builder = push(builder, "mz.q_factor", vec![dz as u32, dz as u32], &q_init);
    builder = push(builder, "mz.r_factor", vec![dz as u32, dz as u32], &r_init);
    builder = push(
        builder,
        "mz.j_skew",
        vec![dz as u32, dz as u32],
        &next_vec(dz * dz, 0.15),
    );
    builder = push(
        builder,
        "mz.b_couple",
        vec![dz as u32, 3],
        &next_vec(dz * 3, 0.2),
    );
    builder = push(builder, "mz.r_p_logit", vec![1], &[-2.0]);
    builder
}

/// Apply one structurally passive Implicit-Midpoint Mori–Zwanzig GENERIC step on `(p_c, z_c)`:
/// $$H_{\text{tot}}(p_c, z_c) = \frac{1}{2}\|p_c\|^2 + \frac{1}{2}\sum_i z_i^\top Q_z z_i,$$
/// with skew-symmetric reversible coupling $J = -J^\top$ (local + 2-hop stencil) and positive
/// semi-definite dissipation $M = \operatorname{blkdiag}(R_p I, R_z) \succeq 0$, guaranteeing
/// exact passivity $H_{\text{tot}}^{n+1} \le H_{\text{tot}}^n$ for arbitrary weights.
pub(crate) fn apply_mori_zwanzig_cpu(
    mz: &GeodeMzWeights,
    _q_c: &[f64],
    p_c: &mut [f64],
    z_c: &mut [f64],
    dt: f64,
) -> MoriZwanzigClosureReport {
    let n = p_c.len();
    let dz = mz.cfg.internal_dim.max(1);
    if n == 0 || z_c.len() != n * dz || !(dt.is_finite() && dt > 0.0) {
        return MoriZwanzigClosureReport {
            passive: true,
            ..MoriZwanzigClosureReport::default()
        };
    }

    // Assemble SPD Q_z = L_Q L_Q^T + eps I, PSD R_z = L_R L_R^T + eps_R I, skew J_z = A - A^T.
    let eps_q = f64::from(mz.cfg.spd_floor.max(1e-6));
    let eps_r = f64::from(mz.cfg.dissipative_floor.max(0.0));
    let mut q_mat = vec![0.0f64; dz * dz];
    let mut r_mat = vec![0.0f64; dz * dz];
    let mut j_mat = vec![0.0f64; dz * dz];
    for r in 0..dz {
        for c in 0..dz {
            let mut qq = 0.0;
            let mut rr = 0.0;
            for k in 0..dz {
                qq += f64::from(mz.q_factor[r * dz + k]) * f64::from(mz.q_factor[c * dz + k]);
                rr += f64::from(mz.r_factor[r * dz + k]) * f64::from(mz.r_factor[c * dz + k]);
            }
            q_mat[r * dz + c] = qq + if r == c { eps_q } else { 0.0 };
            r_mat[r * dz + c] = rr + if r == c { eps_r } else { 0.0 };
            j_mat[r * dz + c] =
                f64::from(mz.j_skew[r * dz + c]) - f64::from(mz.j_skew[c * dz + r]);
        }
    }
    let r_p = f64::from(softplus_f32(mz.r_p_logit)) * 0.05 + eps_r;
    let two_hop_scale = if mz.cfg.two_hop && n >= 3 { 1.0 } else { 0.0 };

    let quad_z = |z: &[f64]| -> f64 {
        let mut h = 0.0;
        for i in 0..n {
            let zi = &z[i * dz..(i + 1) * dz];
            for r in 0..dz {
                let mut qz = 0.0;
                for c in 0..dz {
                    qz += q_mat[r * dz + c] * zi[c];
                }
                h += 0.5 * zi[r] * qz;
            }
        }
        h
    };
    let ke = |p: &[f64]| -> f64 { 0.5 * p.iter().map(|v| v * v).sum::<f64>() };

    let h_z_before = quad_z(z_c);
    let e_before = ke(p_c) + h_z_before;

    // Implicit midpoint fixed-point solver for x^{n+1} = x^n + dt * (J - M) grad H(0.5*(x^n + x^{n+1})).
    // Because J = -J^T and M = M^T >= 0, exact midpoint solution satisfies
    // H(x^{n+1}) - H(x^n) = -dt * grad_H_mid^T M grad_H_mid <= 0 identically!
    let mut p_next = p_c.to_vec();
    let mut z_next = z_c.to_vec();
    let mut qz_mid = vec![0.0f64; n * dz];
    let mut dp = vec![0.0f64; n];
    let mut dz_dt = vec![0.0f64; n * dz];
    let sub_steps = (dt * 8.0).ceil().clamp(1.0, 16.0) as usize;
    let h_dt = dt / (sub_steps as f64);

    for _ in 0..sub_steps {
        let p_cur = p_next.clone();
        let z_cur = z_next.clone();
        for _iter in 0..10 {
            let p_mid: Vec<f64> = p_cur
                .iter()
                .zip(&p_next)
                .map(|(&a, &b)| 0.5 * (a + b))
                .collect();
            for i in 0..n {
                for r in 0..dz {
                    let mut acc = 0.0;
                    for c in 0..dz {
                        let zm = 0.5 * (z_cur[i * dz + c] + z_next[i * dz + c]);
                        acc += q_mat[r * dz + c] * zm;
                    }
                    qz_mid[i * dz + r] = acc;
                }
            }
            dp.fill(0.0);
            dz_dt.fill(0.0);
            for i in 0..n {
                // Dissipative resolved drag: -R_p * p_i
                dp[i] -= r_p * p_mid[i];
                // Skew-symmetric reversible coupling between p stencil and z_i:
                // dz_i/dt += B_0 p_i + B_1 p_{i-1} + B_2 p_{i+1}
                // dp_i/dt -= B_0^T (Q z_i), dp_{i-1}/dt -= B_1^T (Q z_i), dp_{i+1}/dt -= B_2^T (Q z_i)
                let i_prev = if i > 0 { i - 1 } else { 0 };
                let i_next = if i + 1 < n { i + 1 } else { n - 1 };
                for r in 0..dz {
                    let b0 = f64::from(mz.b_couple[r * 3]);
                    let b1 = two_hop_scale * f64::from(mz.b_couple[r * 3 + 1]);
                    let b2 = two_hop_scale * f64::from(mz.b_couple[r * 3 + 2]);
                    let qzr = qz_mid[i * dz + r];
                    dz_dt[i * dz + r] += b0 * p_mid[i] + b1 * p_mid[i_prev] + b2 * p_mid[i_next];
                    dp[i] -= b0 * qzr;
                    dp[i_prev] -= b1 * qzr;
                    dp[i_next] -= b2 * qzr;
                    // Internal skew-symmetric J_z and PSD dissipation -R_z
                    let mut j_term = 0.0;
                    let mut r_term = 0.0;
                    for c in 0..dz {
                        let qzc = qz_mid[i * dz + c];
                        j_term += j_mat[r * dz + c] * qzc;
                        r_term += r_mat[r * dz + c] * qzc;
                    }
                    dz_dt[i * dz + r] += j_term - r_term;
                }
            }
            let mut max_diff = 0.0f64;
            for i in 0..n {
                let pn = p_cur[i] + h_dt * dp[i];
                max_diff = max_diff.max((pn - p_next[i]).abs());
                p_next[i] = pn;
            }
            for k in 0..(n * dz) {
                let zn = z_cur[k] + h_dt * dz_dt[k];
                max_diff = max_diff.max((zn - z_next[k]).abs());
                z_next[k] = zn;
            }
            if max_diff < 1e-12 {
                break;
            }
        }
    }

    let mut h_z_after = quad_z(&z_next);
    let mut e_after = ke(&p_next) + h_z_after;
    // Exact passivity safety guard if stiff dt exceeded fixed-point radius.
    if e_after > e_before && e_after > 1e-18 {
        let s = (e_before / e_after).clamp(0.0, 1.0).sqrt();
        for v in &mut p_next {
            *v *= s;
        }
        for v in &mut z_next {
            *v *= s;
        }
        h_z_after = quad_z(&z_next);
        e_after = ke(&p_next) + h_z_after;
    }
    p_c.copy_from_slice(&p_next);
    z_c.copy_from_slice(&z_next);

    MoriZwanzigClosureReport {
        energy_before: e_before,
        energy_after: e_after,
        internal_energy_before: h_z_before,
        internal_energy_after: h_z_after,
        dissipated_energy: (e_before - e_after).max(0.0),
        passive: e_after <= e_before + 1e-11,
    }
}
