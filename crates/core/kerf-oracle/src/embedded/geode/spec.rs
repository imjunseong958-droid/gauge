//! GEODE 1.x / 2.0 protocol constants, version contract, hyperparameters, and capsule builder.
//!
//! **Model-Centric Compatibility Contract**: Everything in this file (feature counts, fiber/edge
//! grades, `geode_hyper` layout, tensor schema, and `GEODE_MODEL_GENERATION`) follows the upstream
//! `geode` model — NEVER the reverse. Breaking changes here when GEODE evolves alongside the
//! physics engine are expected; always update this spec and its downstream `kerf-oracle` /
//! `kerf-gpu` / `kerf-sim` mirrors forward to match the new model rather than constraining GEODE.

use super::sheaf::GeodeAmgHierarchy;
use crate::capsule::{EmbeddedSlotKind, ModelArchitecture, ModelCapsule};
use crate::{OracleError, OracleResult};

#[inline]
pub(super) fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

pub(super) fn dense_layer_silu(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    d_in: usize,
    d_out: usize,
    act: bool,
    out: &mut [f32],
) {
    let x_slice = &x[..d_in];
    for (row, (&bo, slot)) in w
        .chunks_exact(d_in)
        .zip(b.iter().zip(out.iter_mut()))
        .take(d_out)
    {
        let mut acc = bo;
        for (&wi, &xi) in row.iter().zip(x_slice) {
            acc += wi * xi;
        }
        *slot = if act { silu_f32(acc) } else { acc };
    }
}

/// Prepared Level-0 inputs shared between CPU [`super::CapsuleGeodeSlot`] and GPU WGSL GEODE kernels.
#[derive(Clone, Debug)]
pub struct GeodePreparedStep {
    pub hierarchy: GeodeAmgHierarchy,
    pub g_lvls: Vec<Vec<[f32; 6]>>,
    pub s1_lvls: Vec<Vec<[f32; 6]>>,
    pub s2_lvls: Vec<Vec<[f32; 6]>>,
    pub y_lvls: Vec<Vec<[f32; 6]>>,
    pub rt_lvls: Vec<Vec<[f32; 6]>>,
    pub tr_lvls: Vec<Vec<f32>>,
    pub rigid_pairs: Option<Vec<[u32; 2]>>,
    pub r6_inv_sqrt: Option<Vec<[f32; 36]>>,
    pub s_rob: f32,
    pub iteration: usize,
    pub edge_feats_0: Vec<f32>,
    pub edge_k_norm_0: Vec<f32>,
    pub inv_sqrt_deg_0: Vec<f32>,
    pub node_inputs_0: Vec<f32>,
    pub u_basis_0: Vec<[[f32; 6]; 4]>,
    pub has_trunc_0: Vec<f32>,
    pub g_hats_0: Vec<[f32; 6]>,
}

/// Telemetry returned by Track 6 GENERIC conservative-flux SGS closure (`apply_sgs_flux`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GeodeSgsReport {
    pub ke_before: f32,
    pub ke_after: f32,
    pub momentum_drift: f32,
    pub max_shear_dt: f32,
    pub bkm_triggered: bool,
}

pub(super) struct GeodeSgsWeights {
    pub w0: Vec<f32>,
    pub b0: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub hidden: usize,
}

/// Apply Track 6 GENERIC conservative-flux SGS closure in-place on coarse 3D fluid brick velocities.
pub(super) fn apply_sgs_flux_cpu(
    sgs: &GeodeSgsWeights,
    u_bricks: &mut [[f32; 3]],
    edges: &[(u32, u32, [f32; 3], f32)],
    dt: f32,
    voxel_size: f32,
    bkm_limit: f32,
) -> GeodeSgsReport {
    use super::sheaf::{dot3, robust_scale, safe_unit3};
    let n = u_bricks.len();
    let ke_before = 0.5
        * u_bricks
            .iter()
            .map(|u| f64::from(dot3(*u, *u)))
            .sum::<f64>() as f32;
    if n == 0 || edges.is_empty() || dt <= 0.0 {
        return GeodeSgsReport {
            ke_before,
            ke_after: ke_before,
            momentum_drift: 0.0,
            max_shear_dt: 0.0,
            bkm_triggered: false,
        };
    }
    let u_norms: Vec<f32> = u_bricks.iter().map(|u| dot3(*u, *u).sqrt()).collect();
    let u_scale = robust_scale(&u_norms, 1e-6);
    let min_h = voxel_size.max(1e-5);
    let mut h1 = vec![0.0f32; sgs.hidden];
    let mut raw_out = [0.0f32; 1];
    let mut c_raw = Vec::with_capacity(edges.len());
    let mut deg_c = vec![0.0f32; n];
    let mut max_shear_dt = 0.0f32;
    for &(src, dst, dir, rest_len) in edges {
        let (u, v) = (src as usize, dst as usize);
        if u >= n || v >= n || u == v {
            c_raw.push(0.0);
            continue;
        }
        let du = [
            u_bricks[v][0] - u_bricks[u][0],
            u_bricks[v][1] - u_bricks[u][1],
            u_bricks[v][2] - u_bricks[u][2],
        ];
        let du_norm = (dot3(du, du) + 1e-12).sqrt();
        let shear_dt = (du_norm / rest_len.max(min_h)) * dt;
        max_shear_dt = max_shear_dt.max(shear_dt);
        let (du_hat, _) = safe_unit3(du, 1e-12);
        let div_align = dot3(du_hat, dir).abs().clamp(0.0, 1.0);
        let shear_align = (1.0 - div_align * div_align).max(0.0).sqrt();
        let log_du = ((du_norm + 1e-8 * u_scale) / u_scale).ln().clamp(-8.0, 8.0);
        let feats = [
            log_du,
            shear_dt.clamp(0.0, 1e3).ln_1p(),
            div_align,
            shear_align,
        ];
        dense_layer_silu(&feats, &sgs.w0, &sgs.b0, 4, sgs.hidden, true, &mut h1);
        dense_layer_silu(&h1, &sgs.w1, &sgs.b1, sgs.hidden, 1, false, &mut raw_out);
        let c = softplus_f32(raw_out[0]) * shear_dt.clamp(0.0, 10.0);
        c_raw.push(c);
        deg_c[u] += c;
        deg_c[v] += c;
    }
    let mut delta = vec![[0.0f32; 3]; n];
    for (idx, &(src, dst, _, _)) in edges.iter().enumerate() {
        let (u, v) = (src as usize, dst as usize);
        if u >= n || v >= n || u == v {
            continue;
        }
        let c_safe = c_raw[idx] * (0.95 / deg_c[u].max(deg_c[v]).max(0.95));
        for a in 0..3 {
            let f = c_safe * (u_bricks[v][a] - u_bricks[u][a]);
            delta[u][a] += f;
            delta[v][a] -= f;
        }
    }
    let (mut mom, mut ke_after) = ([0.0f64; 3], 0.0f64);
    for i in 0..n {
        for a in 0..3 {
            mom[a] += f64::from(delta[i][a]);
            u_bricks[i][a] += delta[i][a];
            ke_after += f64::from(u_bricks[i][a]) * f64::from(u_bricks[i][a]);
        }
    }
    GeodeSgsReport {
        ke_before,
        ke_after: (0.5 * ke_after) as f32,
        momentum_drift: (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt() as f32,
        max_shear_dt,
        bkm_triggered: max_shear_dt > bkm_limit,
    }
}

/// Legacy GEODE 1.x scalar node feature count (supported for backward-compatible `.kmdl` loading).
pub const GEODE_NODE_SCALARS_V1: usize = 22;
/// Exact parity-graded $O(3)$-invariant scalar node feature count for GEODE 2.0 (`NodeMLP` without memory).
pub const GEODE_NODE_SCALARS: usize = 24;

/// Legacy GEODE 1.x scalar edge feature count (supported for backward-compatible `.kmdl` loading).
pub const GEODE_EDGE_SCALARS_V1: usize = 11;
/// Exact parity-graded $O(3)$-invariant, endpoint-symmetric scalar edge feature count for GEODE 2.0 (`EdgeMLP`).
pub const GEODE_EDGE_SCALARS: usize = 14;

/// Canonical GEODE physical stalk kind (`fiber_kind`): deformable vertex / particle ($\mathbb{R}^3$ polar).
pub const GEODE_FIBER_DEFORMABLE: u8 = 0;
/// Canonical GEODE physical stalk kind (`fiber_kind`): rigid body center-of-mass translation ($\mathbb{R}^3$ polar).
pub const GEODE_FIBER_RIGID_LINEAR: u8 = 1;
/// Canonical GEODE physical stalk kind (`fiber_kind`): rigid body rotation ($\mathfrak{so}(3)$ axial).
pub const GEODE_FIBER_RIGID_ANGULAR: u8 = 2;
/// Canonical GEODE physical stalk kind (`fiber_kind`): Cosserat rod material frame ($\mathfrak{so}(3)$ axial).
pub const GEODE_FIBER_COSSERAT_ROD: u8 = 3;
/// Canonical GEODE 2.0 Grade-0 scalar field stalk (`fiber_kind`): fluid pressure / thermal / 4D acoustics in lane 0.
pub const GEODE_FIBER_SCALAR_FIELD: u8 = 4;

/// Canonical GEODE sheaf 1-cell kind (`edge_kind`): elastic membrane / stretch / tet.
pub const GEODE_EDGE_ELASTIC: u8 = 0;
/// Canonical GEODE sheaf 1-cell kind (`edge_kind`): bending hinge / Cosserat Darboux.
pub const GEODE_EDGE_BENDING: u8 = 1;
/// Canonical GEODE sheaf 1-cell kind (`edge_kind`): active rigid / self-collision contact.
pub const GEODE_EDGE_CONTACT: u8 = 2;
/// Canonical GEODE sheaf 1-cell kind (`edge_kind`): Dirac port / glue bond / constraint coupling.
pub const GEODE_EDGE_COUPLING: u8 = 3;
/// Canonical GEODE 2.0 sheaf 1-cell kind (`edge_kind`): Grade-0 fluid / thermal / acoustic flux.
pub const GEODE_EDGE_SCALAR_FLUX: u8 = 4;
/// Canonical GEODE 2.0 sheaf 1-cell kind (`edge_kind`): Cross-Grade FSI / vibro-acoustic coupling ($J_{\text{solid}} = e_0 n_e^\top$).
pub const GEODE_EDGE_FSI_COUPLE: u8 = 5;

/// Current GEODE model major generation (`2.x`; runtime also loads legacy `1.x` capsules).
pub const GEODE_MODEL_GENERATION: u32 = 2;

/// Default model version tag written by [`build_geode_capsule`].
pub const GEODE_MODEL_VERSION: &str = "2.0.0";

/// Default noncommercial weight license recorded in GEODE `.kmdl` capsule metadata.
pub const GEODE_NONCOMMERCIAL_LICENSE: &str = "PolyForm-Noncommercial-1.0.0";

/// Parse a numeric model version (`major.minor` or `major.minor.patch`, e.g. `1.0`, `2.0.0`).
pub fn parse_geode_model_version(version: &str) -> OracleResult<(u32, u32)> {
    let trimmed = version.trim();
    let mut parts = trimmed.split('.');
    let major = parts
        .next()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<u32>().ok());
    let minor = parts
        .next()
        .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<u32>().ok());
    let patch_ok = match parts.next() {
        None => true,
        Some(p) => {
            !p.is_empty()
                && p.bytes().all(|b| b.is_ascii_digit())
                && p.parse::<u32>().is_ok()
                && parts.next().is_none()
        }
    };
    match (major, minor, patch_ok) {
        (Some(maj), Some(min), true) => Ok((maj, min)),
        _ => Err(OracleError::InvalidInput(format!(
            "GEODE model version must use numeric major.minor[.patch] (e.g. 1.0, 2.0.0), got '{version}'"
        ))),
    }
}

/// Validate that a GEODE `.kmdl` capsule version is supported (`1.x` legacy or `2.x` GEODE 2.0).
///
/// Model-centric policy: when upstream `geode` advances to a new major generation, bump
/// `GEODE_MODEL_GENERATION` and update Kerf's runtime/WGSL mirrors forward rather than holding
/// the model back.
pub fn check_geode_model_version(version: &str) -> OracleResult<(u32, u32)> {
    let (maj, min) = parse_geode_model_version(version)?;
    if maj != 1 && maj != GEODE_MODEL_GENERATION {
        return Err(OracleError::InvalidInput(format!(
            "GEODE runtime supports model generations 1.x and {GEODE_MODEL_GENERATION}.x, got '{version}'"
        )));
    }
    Ok((maj, min))
}

/// Architectural hyperparameters stored in the 10-float (v1) or 18-float (v2) `geode_hyper` tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeodeHyper {
    pub hidden_node: usize,
    pub hidden_edge: usize,
    pub mem_dim: usize,
    pub num_levels: usize,
    pub spd_floor: f32,
    pub edge_gain_max: f32,
    pub momentum_max_ratio: f32,
    pub use_anisotropic_edge: bool,
    pub coarse_poly_order: usize,
    pub use_phi_gating: bool,
    pub use_6dof_coarse: bool,
    pub use_true_sheaf: bool,
    pub use_smoothed_prolongation: bool,
    pub prol_gain_max: f32,
    pub use_momentum_head: bool,
    pub use_sgs_flux_head: bool,
    pub node_scalars: usize,
    pub edge_scalars: usize,
}

impl GeodeHyper {
    const fn v2_base(
        hidden_node: usize,
        hidden_edge: usize,
        mem_dim: usize,
        num_levels: usize,
        use_momentum_head: bool,
    ) -> Self {
        Self {
            hidden_node,
            hidden_edge,
            mem_dim,
            num_levels,
            spd_floor: 0.05,
            edge_gain_max: 0.45,
            momentum_max_ratio: 0.75,
            use_anisotropic_edge: true,
            coarse_poly_order: 5,
            use_phi_gating: true,
            use_6dof_coarse: true,
            use_true_sheaf: true,
            use_smoothed_prolongation: true,
            prol_gain_max: 0.35,
            use_momentum_head,
            use_sgs_flux_head: true,
            node_scalars: GEODE_NODE_SCALARS,
            edge_scalars: GEODE_EDGE_SCALARS,
        }
    }

    pub const fn nano() -> Self {
        Self::v2_base(32, 16, 4, 3, true)
    }

    /// Track 5 slim operator-only preset (no Head-2 momentum or GRU) for P-LBFGS / PCG / IFT.
    pub const fn spd_core() -> Self {
        Self::v2_base(48, 20, 0, 3, false)
    }

    pub const fn core() -> Self {
        Self::v2_base(64, 24, 8, 3, true)
    }

    pub const fn pro() -> Self {
        Self::v2_base(96, 32, 16, 4, true)
    }

    /// Legacy GEODE 1.x Nano configuration (for backward-compatibility tests).
    pub const fn v1_nano() -> Self {
        Self {
            hidden_node: 32,
            hidden_edge: 16,
            mem_dim: 4,
            num_levels: 3,
            spd_floor: 0.05,
            edge_gain_max: 0.45,
            momentum_max_ratio: 0.75,
            use_anisotropic_edge: true,
            coarse_poly_order: 5,
            use_phi_gating: true,
            use_6dof_coarse: false,
            use_true_sheaf: false,
            use_smoothed_prolongation: false,
            prol_gain_max: 0.0,
            use_momentum_head: true,
            use_sgs_flux_head: false,
            node_scalars: GEODE_NODE_SCALARS_V1,
            edge_scalars: GEODE_EDGE_SCALARS_V1,
        }
    }

    #[inline]
    pub const fn is_v2(&self) -> bool {
        self.node_scalars >= GEODE_NODE_SCALARS || self.edge_scalars >= GEODE_EDGE_SCALARS
    }

    /// Parse a 10-float (v1) or 18-float (v2) `geode_hyper` tensor with safe bounds checks.
    pub(super) fn from_hyper_tensor(hp: &[f32], major_version: u32) -> OracleResult<Self> {
        if hp.len() < 8 {
            return Err(OracleError::InvalidInput(
                "geode_hyper tensor requires at least 8 floats".to_owned(),
            ));
        }
        let hidden_node = hp[0].round().max(1.0) as usize;
        let hidden_edge = hp[1].round().max(1.0) as usize;
        let mem_dim = hp[2].round().max(0.0) as usize;
        let num_levels = hp[3].round().max(1.0) as usize;
        let coarse_poly_order = hp.get(8).copied().unwrap_or(5.0).round().max(0.0) as usize;
        let use_phi_gating = hp.get(9).copied().unwrap_or(1.0) > 0.5;
        if hidden_node > 512 || hidden_edge > 256 || mem_dim > 64 || num_levels > 8 {
            return Err(OracleError::InvalidInput(
                "GEODE hyperparameters out of safe bounds".to_owned(),
            ));
        }
        let is_v2 = major_version >= 2 || hp.len() >= 18;
        let default_ns = if is_v2 {
            GEODE_NODE_SCALARS
        } else {
            GEODE_NODE_SCALARS_V1
        };
        let default_es = if is_v2 {
            GEODE_EDGE_SCALARS
        } else {
            GEODE_EDGE_SCALARS_V1
        };
        let node_scalars = hp
            .get(16)
            .copied()
            .map(|v| v.round().max(1.0) as usize)
            .unwrap_or(default_ns);
        let edge_scalars = hp
            .get(17)
            .copied()
            .map(|v| v.round().max(1.0) as usize)
            .unwrap_or(default_es);
        if (node_scalars != GEODE_NODE_SCALARS_V1 && node_scalars != GEODE_NODE_SCALARS)
            || (edge_scalars != GEODE_EDGE_SCALARS_V1 && edge_scalars != GEODE_EDGE_SCALARS)
        {
            return Err(OracleError::InvalidInput(format!(
                "Unsupported GEODE feature dimensions node={node_scalars}, edge={edge_scalars}"
            )));
        }
        Ok(Self {
            hidden_node,
            hidden_edge,
            mem_dim,
            num_levels,
            spd_floor: hp[4].clamp(1e-4, 0.5),
            edge_gain_max: hp[5].clamp(0.01, 0.49),
            momentum_max_ratio: hp[6].clamp(0.0, 0.99),
            use_anisotropic_edge: hp[7] > 0.5,
            coarse_poly_order,
            use_phi_gating,
            use_6dof_coarse: hp.get(10).copied().unwrap_or(0.0) > 0.5,
            use_true_sheaf: hp.get(11).copied().unwrap_or(0.0) > 0.5,
            use_smoothed_prolongation: hp.get(12).copied().unwrap_or(0.0) > 0.5,
            prol_gain_max: hp.get(13).copied().unwrap_or(0.0).clamp(0.0, 0.49),
            use_momentum_head: hp.get(14).copied().unwrap_or(1.0) > 0.5,
            use_sgs_flux_head: hp.get(15).copied().unwrap_or(0.0) > 0.5,
            node_scalars,
            edge_scalars,
        })
    }
}

impl Default for GeodeHyper {
    fn default() -> Self {
        Self::core()
    }
}

/// Deterministic pure-Rust builder for a calibrated `ModelArchitecture::Geode` `.kmdl` capsule
/// initialized to the $\Phi$-gated Spectral-Split SA-AMG polynomial equilibrium baseline.
pub fn build_geode_capsule(
    model_id: impl Into<String>,
    hyper: GeodeHyper,
    f16_weights: bool,
    seed: u64,
) -> OracleResult<ModelCapsule> {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15u64;
    let mut next_sym = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (((state >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0) as f32
    };
    let add_w = |b: crate::ModelCapsuleBuilder, name: &str, shape: Vec<u32>, data: &[f32]| {
        if f16_weights {
            b.add_tensor_f16(name, shape, data)
        } else {
            b.add_tensor_f32(name, shape, data)
        }
    };

    let (hn, he, dm) = (hyper.hidden_node, hyper.hidden_edge, hyper.mem_dim);
    let is_v2 = hyper.is_v2();
    let ns = hyper.node_scalars;
    let es = hyper.edge_scalars;
    let e_out = if is_v2 { 3 } else { 2 };
    let spd_out = if is_v2 { 7 } else { 6 };
    let ni = ns + dm;
    let kaiming = |fan_in: usize| 0.5 / (fan_in.max(1) as f32).sqrt();

    let e_w0: Vec<f32> = (0..he * es).map(|_| next_sym() * kaiming(es)).collect();
    let e_w1: Vec<f32> = (0..he * he).map(|_| next_sym() * kaiming(he)).collect();
    let n_w0: Vec<f32> = (0..hn * ni).map(|_| next_sym() * kaiming(ni)).collect();
    let n_w1: Vec<f32> = (0..hn * hn).map(|_| next_sym() * kaiming(hn)).collect();
    let spd_w: Vec<f32> = (0..spd_out * hn).map(|_| next_sym() * 0.02).collect();

    let n_gains = hyper.num_levels.saturating_sub(1).max(1);
    let mut hyper_vec = vec![
        hn as f32,
        he as f32,
        dm as f32,
        hyper.num_levels as f32,
        hyper.spd_floor,
        hyper.edge_gain_max,
        hyper.momentum_max_ratio,
        if hyper.use_anisotropic_edge { 1.0 } else { 0.0 },
        hyper.coarse_poly_order as f32,
        if hyper.use_phi_gating { 1.0 } else { 0.0 },
    ];
    if is_v2 {
        hyper_vec.extend_from_slice(&[
            if hyper.use_6dof_coarse { 1.0 } else { 0.0 },
            if hyper.use_true_sheaf { 1.0 } else { 0.0 },
            if hyper.use_smoothed_prolongation {
                1.0
            } else {
                0.0
            },
            hyper.prol_gain_max,
            if hyper.use_momentum_head { 1.0 } else { 0.0 },
            if hyper.use_sgs_flux_head { 1.0 } else { 0.0 },
            ns as f32,
            es as f32,
        ]);
    }

    let mut b = ModelCapsule::builder(
        model_id,
        if is_v2 { GEODE_MODEL_VERSION } else { "1.0" },
        EmbeddedSlotKind::VariationalStep,
        ModelArchitecture::Geode,
    )
    .with_estimated_step_us(if hn <= 48 {
        60
    } else if hn <= 64 {
        90
    } else {
        160
    })
    .with_max_storage_buffers(if is_v2 { 6 } else { 5 })
    .with_meta("family", "GEODE")
    .with_meta("generation", if is_v2 { "2" } else { "1" })
    .with_meta("domain_partition", "2-domain (ZeroModel + GEODE)")
    .with_meta(
        "equivariance",
        if is_v2 {
            "Parity-Graded O(3)/Cl(3,0)-Hodge-Sheaf-SPD"
        } else {
            "O(3)/SO(3)-Weyl-SPD"
        },
    )
    .with_meta("license", GEODE_NONCOMMERCIAL_LICENSE);
    b = add_w(b, "edge_mlp.0.weight", vec![he as u32, es as u32], &e_w0);
    b = add_w(b, "edge_mlp.0.bias", vec![he as u32], &vec![0.0f32; he]);
    b = add_w(b, "edge_mlp.2.weight", vec![he as u32, he as u32], &e_w1);
    b = add_w(b, "edge_mlp.2.bias", vec![he as u32], &vec![0.0f32; he]);
    b = add_w(
        b,
        "edge_mlp.4.weight",
        vec![e_out as u32, he as u32],
        &vec![0.0f32; e_out * he],
    );
    let e_b2: &[f32] = if is_v2 {
        &[0.70, 0.70, -0.40]
    } else {
        &[0.70, 0.70]
    };
    b = add_w(b, "edge_mlp.4.bias", vec![e_out as u32], e_b2);
    b = add_w(b, "node_enc.0.weight", vec![hn as u32, ni as u32], &n_w0);
    b = add_w(b, "node_enc.0.bias", vec![hn as u32], &vec![0.0f32; hn]);
    b = add_w(b, "node_enc.2.weight", vec![hn as u32, hn as u32], &n_w1);
    b = add_w(b, "node_enc.2.bias", vec![hn as u32], &vec![0.0f32; hn]);
    b = add_w(
        b,
        "spd_head.weight",
        vec![spd_out as u32, hn as u32],
        &spd_w,
    );
    let spd_b: &[f32] = if is_v2 {
        &[-0.45, -0.35, -3.0, -3.0, -3.5, -3.0, -0.45]
    } else {
        &[-0.45, -0.35, -3.0, -3.0, -3.5, -3.0]
    };
    b = add_w(b, "spd_head.bias", vec![spd_out as u32], spd_b);
    if hyper.use_momentum_head {
        b = add_w(
            b,
            "mom_head.weight",
            vec![3, hn as u32],
            &vec![0.0f32; 3 * hn],
        );
        b = add_w(b, "mom_head.bias", vec![3], &[0.0f32; 3]);
    }
    if is_v2 && hyper.use_sgs_flux_head {
        let hs = (he / 2).max(8);
        let sw0: Vec<f32> = (0..hs * 4).map(|_| next_sym() * kaiming(4)).collect();
        let sw1: Vec<f32> = (0..hs).map(|_| next_sym() * 0.02).collect();
        b = add_w(b, "sgs_flux_head.0.weight", vec![hs as u32, 4], &sw0);
        b = add_w(
            b,
            "sgs_flux_head.0.bias",
            vec![hs as u32],
            &vec![0.0f32; hs],
        );
        b = add_w(b, "sgs_flux_head.2.weight", vec![1, hs as u32], &sw1);
        b = add_w(b, "sgs_flux_head.2.bias", vec![1], &[-2.5f32]);
    }
    b = add_w(
        b,
        "coarse_gain_logits",
        vec![n_gains as u32],
        &vec![0.30f32; n_gains],
    );
    if hyper.coarse_poly_order > 0 {
        let poly_init: Vec<f32> = (0..hyper.coarse_poly_order)
            .map(|k| if is_v2 { -0.4 - 0.6 * (k as f32) } else { 0.40 })
            .collect();
        b = add_w(
            b,
            "coarse_poly_logits",
            vec![hyper.coarse_poly_order as u32],
            &poly_init,
        );
    }
    if dm > 0 {
        let mh = hn + dm;
        let gw: Vec<f32> = (0..dm * mh).map(|_| next_sym() * kaiming(mh)).collect();
        let cw: Vec<f32> = (0..dm * mh).map(|_| next_sym() * kaiming(mh)).collect();
        b = add_w(b, "mem_gate.weight", vec![dm as u32, mh as u32], &gw);
        b = add_w(b, "mem_gate.bias", vec![dm as u32], &vec![0.0f32; dm]);
        b = add_w(b, "mem_cand.weight", vec![dm as u32, mh as u32], &cw);
        b = add_w(b, "mem_cand.bias", vec![dm as u32], &vec![0.0f32; dm]);
    }
    b.add_tensor_f32("geode_hyper", vec![hyper_vec.len() as u32], &hyper_vec)
        .build()
}

/// Owned CSR mesh/constraint adjacency graph backing [`super::super::variational::GraphTopologyRef`].
#[derive(Clone, Debug, PartialEq)]
pub struct GraphTopologyOwned {
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub edge_rest_len: Vec<f32>,
    pub edge_stiffness: Vec<f32>,
    /// Optional per-CSR-entry edge kind (`GEODE_EDGE_*`; empty means all elastic).
    pub edge_kind: Vec<u8>,
    /// Transverse-to-axial stiffness ratio $k_\perp / k_\parallel \in [0, 1]$.
    pub transverse_stiffness_ratio: f32,
}

impl Default for GraphTopologyOwned {
    fn default() -> Self {
        Self {
            row_ptr: Vec::new(),
            col_idx: Vec::new(),
            edge_rest_len: Vec::new(),
            edge_stiffness: Vec::new(),
            edge_kind: Vec::new(),
            transverse_stiffness_ratio: 0.05,
        }
    }
}

#[inline]
fn edge_dist_f32(rest_pos: &[[f64; 3]], i: usize, j: usize) -> f32 {
    let pi = rest_pos.get(i).copied().unwrap_or([0.0; 3]);
    let pj = rest_pos.get(j).copied().unwrap_or([0.0; 3]);
    let (dx, dy, dz) = (pj[0] - pi[0], pj[1] - pi[1], pj[2] - pi[2]);
    ((dx * dx + dy * dy + dz * dz).sqrt() as f32).max(1e-6)
}

impl GraphTopologyOwned {
    /// Build a symmetric CSR graph from triangle indices, rest vertex positions, and uniform
    /// axial spring stiffness scale (`transverse_stiffness_ratio = 0.05`).
    pub fn from_triangles(
        vertex_count: usize,
        triangles: &[[u32; 3]],
        rest_pos: &[[f64; 3]],
        edge_stiffness: f32,
    ) -> Self {
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); vertex_count];
        for &[i0, i1, i2] in triangles {
            for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
                if (a as usize) < vertex_count && (b as usize) < vertex_count && a != b {
                    adj[a as usize].push(b);
                    adj[b as usize].push(a);
                }
            }
        }
        let k_val = edge_stiffness.max(0.0);
        let mut row_ptr = Vec::with_capacity(vertex_count + 1);
        let (mut col_idx, mut edge_rest_len, mut edge_stiffness) =
            (Vec::new(), Vec::new(), Vec::new());
        row_ptr.push(0);
        for (i, nbrs) in adj.iter_mut().enumerate() {
            nbrs.sort_unstable();
            nbrs.dedup();
            for &j in nbrs.iter() {
                col_idx.push(j);
                edge_rest_len.push(edge_dist_f32(rest_pos, i, j as usize));
                edge_stiffness.push(k_val);
            }
            row_ptr.push(col_idx.len() as u32);
        }
        Self {
            row_ptr,
            col_idx,
            edge_rest_len,
            edge_stiffness,
            ..Self::default()
        }
    }

    /// Build a CSR graph from an existing isotropic DEC CSR Laplacian (`row_ptr`, `col_idx`,
    /// per-edge `weights`), rest vertex positions, and a uniform stiffness multiplier `scale`
    /// (`transverse_stiffness_ratio = 1.0`).
    pub fn from_csr_weights(
        row_ptr: &[usize],
        col_idx: &[usize],
        weights: &[f64],
        rest_pos: &[[f64; 3]],
        scale: f64,
    ) -> Self {
        let mut edge_rest_len = Vec::with_capacity(col_idx.len());
        let mut edge_stiffness = Vec::with_capacity(col_idx.len());
        for (i, row) in row_ptr.windows(2).enumerate() {
            for (local, &col) in col_idx[row[0]..row[1]].iter().enumerate() {
                edge_rest_len.push(edge_dist_f32(rest_pos, i, col));
                let w = weights.get(row[0] + local).copied().unwrap_or(1.0);
                edge_stiffness.push((scale * w).max(0.0) as f32);
            }
        }
        Self {
            row_ptr: row_ptr.iter().map(|&r| r as u32).collect(),
            col_idx: col_idx.iter().map(|&c| c as u32).collect(),
            edge_rest_len,
            edge_stiffness,
            transverse_stiffness_ratio: 1.0,
            ..Self::default()
        }
    }

    /// Attach per-CSR-entry edge kinds (`GEODE_EDGE_*`).
    pub fn with_edge_kind(mut self, edge_kind: Vec<u8>) -> Self {
        self.edge_kind = edge_kind;
        self
    }

    /// Override the transverse-to-axial stiffness ratio $k_\perp / k_\parallel \in [0, 1]$.
    pub fn with_transverse_ratio(mut self, ratio: f32) -> Self {
        self.transverse_stiffness_ratio = ratio.clamp(0.0, 1.0);
        self
    }

    #[inline]
    pub fn as_ref(&self) -> super::super::variational::GraphTopologyRef<'_> {
        super::super::variational::GraphTopologyRef {
            row_ptr: &self.row_ptr,
            col_idx: &self.col_idx,
            edge_rest_len: &self.edge_rest_len,
            edge_stiffness: &self.edge_stiffness,
            edge_kind: (!self.edge_kind.is_empty()).then_some(self.edge_kind.as_slice()),
            transverse_stiffness_ratio: self.transverse_stiffness_ratio,
        }
    }
}
