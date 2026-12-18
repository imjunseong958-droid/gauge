//! Exact global Symmetric Positive-Definite (SPD) GEODE Head-1 linear operator.

use super::sheaf::{
    dot3, mat3_mul_vec, prolongate_add_into, restrict_vec_into, GeodeAmgHierarchy, GeodeAmgLevel,
};
use crate::capsule::{EmbeddedSlotKind, ModelArchitecture, ModelCapsule};
use crate::physics::SpdOperator;
use crate::{OracleError, OracleResult};
use std::cell::RefCell;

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
    pub g_lvls: Vec<Vec<[f32; 3]>>,
    pub s1_lvls: Vec<Vec<[f32; 3]>>,
    pub s2_lvls: Vec<Vec<[f32; 3]>>,
    pub y_lvls: Vec<Vec<[f32; 3]>>,
    pub rt_lvls: Vec<Vec<[f32; 3]>>,
    pub tr_lvls: Vec<Vec<f32>>,
    pub s_rob: f32,
    pub iteration: usize,
    pub edge_feats_0: Vec<f32>,
    pub inv_sqrt_deg_0: Vec<f32>,
    pub node_inputs_0: Vec<f32>,
    pub u_basis_0: Vec<[[f32; 3]; 4]>,
    pub has_trunc_0: Vec<f32>,
    pub g_hats_0: Vec<[f32; 3]>,
}

/// Exact $O(3)$-invariant scalar node feature count for GEODE (`NodeMLP` input without memory).
pub const GEODE_NODE_SCALARS: usize = 22;

/// Exact $O(3)$-invariant, endpoint-symmetric scalar edge feature count for GEODE (`EdgeMLP`).
pub const GEODE_EDGE_SCALARS: usize = 11;

/// Canonical GEODE physical stalk kind (`fiber_kind`): deformable vertex / particle ($\mathbb{R}^3$ polar).
pub const GEODE_FIBER_DEFORMABLE: u8 = 0;
/// Canonical GEODE physical stalk kind (`fiber_kind`): rigid body center-of-mass translation ($\mathbb{R}^3$ polar).
pub const GEODE_FIBER_RIGID_LINEAR: u8 = 1;
/// Canonical GEODE physical stalk kind (`fiber_kind`): rigid body rotation ($\mathfrak{so}(3)$ axial).
pub const GEODE_FIBER_RIGID_ANGULAR: u8 = 2;
/// Canonical GEODE physical stalk kind (`fiber_kind`): Cosserat rod material frame ($\mathfrak{so}(3)$ axial).
pub const GEODE_FIBER_COSSERAT_ROD: u8 = 3;

/// Canonical GEODE sheaf 1-cell kind (`edge_kind` one-hot channel `[7]`): elastic membrane / stretch / tet.
pub const GEODE_EDGE_ELASTIC: u8 = 0;
/// Canonical GEODE sheaf 1-cell kind (`edge_kind` one-hot channel `[8]`): bending hinge / Cosserat Darboux.
pub const GEODE_EDGE_BENDING: u8 = 1;
/// Canonical GEODE sheaf 1-cell kind (`edge_kind` one-hot channel `[9]`): active rigid / self-collision contact.
pub const GEODE_EDGE_CONTACT: u8 = 2;
/// Canonical GEODE sheaf 1-cell kind (`edge_kind` one-hot channel `[10]`): Dirac port / glue bond / constraint coupling.
pub const GEODE_EDGE_COUPLING: u8 = 3;

/// Supported GEODE model major generation (`1.x`, e.g. `1.0`, `1.1`, `1.0.0`).
///
/// Minor bumps (`1.0` → `1.1`) preserve tensor/feature compatibility for updated weights;
/// breaking feature or operator changes bump the major generation (`2.0`).
pub const GEODE_MODEL_GENERATION: u32 = 1;

/// Default model version tag written by [`build_geode_capsule`].
pub const GEODE_MODEL_VERSION: &str = "1.0";

/// Default noncommercial weight license recorded in GEODE `.kmdl` capsule metadata.
pub const GEODE_NONCOMMERCIAL_LICENSE: &str = "PolyForm-Noncommercial-1.0.0";

/// Parse a numeric model version (`major.minor` or `major.minor.patch`, e.g. `1.0`, `1.1`, `1.0.0`).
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
            "GEODE model version must use numeric major.minor[.patch] (e.g. 1.0, 1.1), got '{version}'"
        ))),
    }
}

/// Validate that a GEODE `.kmdl` capsule version matches [`GEODE_MODEL_GENERATION`] (`1.x`).
pub fn check_geode_model_version(version: &str) -> OracleResult<(u32, u32)> {
    let (maj, min) = parse_geode_model_version(version)?;
    if maj != GEODE_MODEL_GENERATION {
        return Err(OracleError::InvalidInput(format!(
            "GEODE runtime supports model generation {GEODE_MODEL_GENERATION}.x (e.g. 1.0, 1.1), got '{version}'"
        )));
    }
    Ok((maj, min))
}

/// Architectural hyperparameters stored in the 10-float `geode_hyper` tensor of a `Geode` `.kmdl`.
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
}

impl GeodeHyper {
    pub const fn nano() -> Self {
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
        }
    }

    pub const fn core() -> Self {
        Self {
            hidden_node: 64,
            hidden_edge: 24,
            mem_dim: 8,
            num_levels: 3,
            spd_floor: 0.05,
            edge_gain_max: 0.45,
            momentum_max_ratio: 0.75,
            use_anisotropic_edge: true,
            coarse_poly_order: 5,
            use_phi_gating: true,
        }
    }

    pub const fn pro() -> Self {
        Self {
            hidden_node: 96,
            hidden_edge: 32,
            mem_dim: 16,
            num_levels: 4,
            spd_floor: 0.05,
            edge_gain_max: 0.45,
            momentum_max_ratio: 0.75,
            use_anisotropic_edge: true,
            coarse_poly_order: 5,
            use_phi_gating: true,
        }
    }
}

impl Default for GeodeHyper {
    fn default() -> Self {
        Self::core()
    }
}

/// Exact $O(3)$-equivariant symmetric square root and inverse square root $(A^{1/2}, A^{-1/2})$
/// for a 3×3 symmetric positive-definite matrix using exact `f64` cyclic Jacobi eigendecomposition.
pub fn sym_sqrt_and_inv_sqrt_3x3(a: [f32; 9], eps: f32) -> ([f32; 9], [f32; 9]) {
    let mut m = [
        [
            f64::from(a[0]),
            0.5 * f64::from(a[1] + a[3]),
            0.5 * f64::from(a[2] + a[6]),
        ],
        [
            0.5 * f64::from(a[1] + a[3]),
            f64::from(a[4]),
            0.5 * f64::from(a[5] + a[7]),
        ],
        [
            0.5 * f64::from(a[2] + a[6]),
            0.5 * f64::from(a[5] + a[7]),
            f64::from(a[8]),
        ],
    ];
    let mut q = [[1.0f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let scale = (m[0][0].abs() + m[1][1].abs() + m[2][2].abs()).max(1.0);
    for _ in 0..12 {
        let off = m[0][1].abs().max(m[0][2].abs()).max(m[1][2].abs());
        if off <= 1e-15 * scale {
            break;
        }
        for (p, r) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let apq = m[p][r];
            if apq.abs() <= 1e-16 * scale {
                continue;
            }
            let tau = (m[r][r] - m[p][p]) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            let app = m[p][p];
            let arr = m[r][r];
            m[p][p] = app - t * apq;
            m[r][r] = arr + t * apq;
            m[p][r] = 0.0;
            m[r][p] = 0.0;
            let k = 3 - p - r;
            let apk = m[p][k];
            let ark = m[r][k];
            m[p][k] = c * apk - s * ark;
            m[k][p] = m[p][k];
            m[r][k] = s * apk + c * ark;
            m[k][r] = m[r][k];
            for row in &mut q {
                let qp = row[p];
                let qr = row[r];
                row[p] = c * qp - s * qr;
                row[r] = s * qp + c * qr;
            }
        }
    }
    let eps64 = f64::from(eps).max(1e-12);
    let mut s_val = [0.0f64; 3];
    let mut inv_val = [0.0f64; 3];
    for k in 0..3 {
        let lam = m[k][k].max(eps64);
        s_val[k] = lam.sqrt();
        inv_val[k] = 1.0 / s_val[k];
    }
    let mut d_sqrt = [0.0f32; 9];
    let mut d_inv = [0.0f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut vs = 0.0f64;
            let mut vi = 0.0f64;
            for k in 0..3 {
                let qij = q[i][k] * q[j][k];
                vs += qij * s_val[k];
                vi += qij * inv_val[k];
            }
            d_sqrt[i * 3 + j] = vs as f32;
            d_inv[i * 3 + j] = vi as f32;
        }
    }
    (d_sqrt, d_inv)
}

fn apply_symmetric_sheaf_filter_into(
    cache: &GeodeLevelCache,
    use_aniso: bool,
    v: &[[f32; 3]],
    out: &mut Vec<[f32; 3]>,
    lap: &mut Vec<[f32; 3]>,
) {
    let lvl = &cache.level;
    let n = v.len();
    out.resize(n, [0.0f32; 3]);
    for i in 0..n {
        out[i] = if lvl.free_mask[i] { v[i] } else { [0.0f32; 3] };
    }
    if lvl.edges.is_empty() {
        return;
    }
    lap.resize(n, [0.0f32; 3]);
    lap.fill([0.0f32; 3]);
    for (idx, e) in lvl.edges.iter().enumerate() {
        let (i, j) = (e.src as usize, e.dst as usize);
        let (di, dj) = (cache.inv_sqrt_deg[i], cache.inv_sqrt_deg[j]);
        let bv = [
            out[i][0] * di - out[j][0] * dj,
            out[i][1] * di - out[j][1] * dj,
            out[i][2] * di - out[j][2] * dj,
        ];
        let (wp, wt) = (cache.edge_w_par[idx], cache.edge_w_perp[idx]);
        let mb = if use_aniso {
            let eh = e.edge_dir;
            let p = dot3(bv, eh);
            let b_par = [p * eh[0], p * eh[1], p * eh[2]];
            [
                wp * b_par[0] + wt * (bv[0] - b_par[0]),
                wp * b_par[1] + wt * (bv[1] - b_par[1]),
                wp * b_par[2] + wt * (bv[2] - b_par[2]),
            ]
        } else {
            [wp * bv[0], wp * bv[1], wp * bv[2]]
        };
        let w = e.stiffness.max(1e-12);
        for a in 0..3 {
            let c = w * mb[a];
            lap[i][a] += c;
            lap[j][a] -= c;
        }
    }
    for i in 0..n {
        if lvl.free_mask[i] {
            let d = cache.inv_sqrt_deg[i];
            for a in 0..3 {
                out[i][a] -= lap[i][a] * d;
            }
        }
    }
}

fn apply_local_spd_into(
    cache: &GeodeLevelCache,
    v: &[[f32; 3]],
    is_smooth: bool,
    out: &mut Vec<[f32; 3]>,
) {
    let c0 = if is_smooth {
        &cache.c_smooth0
    } else {
        &cache.c_diag0
    };
    let rank_scale = if is_smooth { 0.5 } else { 1.0 };
    let n = v.len();
    out.resize(n, [0.0f32; 3]);
    for i in 0..n {
        if !cache.level.free_mask[i] {
            out[i] = [0.0f32; 3];
            continue;
        }
        let vi = v[i];
        let mut acc = [c0[i] * vi[0], c0[i] * vi[1], c0[i] * vi[2]];
        for r in 0..4 {
            let u = cache.u_basis[i][r];
            let coeff = rank_scale * cache.c_rank[i][r] * dot3(u, vi);
            acc[0] += coeff * u[0];
            acc[1] += coeff * u[1];
            acc[2] += coeff * u[2];
        }
        out[i] = acc;
    }
}

#[derive(Default)]
struct PolyScratch {
    us: Vec<Vec<[f32; 3]>>,
    w: Vec<[f32; 3]>,
    tmp: Vec<[f32; 3]>,
}

#[derive(Default)]
struct LevelApplyScratch {
    v_phi: Vec<[f32; 3]>,
    diag_out: Vec<[f32; 3]>,
    sv: Vec<[f32; 3]>,
    mid: Vec<[f32; 3]>,
    lap: Vec<[f32; 3]>,
    smooth_raw: Vec<[f32; 3]>,
    coarse_in: Vec<[f32; 3]>,
    coarse_out: Vec<[f32; 3]>,
}

#[derive(Default)]
struct ApplyWorkScratch {
    levels: Vec<LevelApplyScratch>,
    poly: PolyScratch,
}

#[derive(Default)]
struct GeodeApplyScratch {
    r_tilde: Vec<[f32; 3]>,
    z_tilde: Vec<[f32; 3]>,
    work: ApplyWorkScratch,
}

thread_local! {
    static GEODE_APPLY_SCRATCH: RefCell<GeodeApplyScratch> = RefCell::new(GeodeApplyScratch::default());
}

fn with_apply_scratch<R>(f: impl FnOnce(&mut GeodeApplyScratch) -> R) -> R {
    GEODE_APPLY_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut local = GeodeApplyScratch::default();
            f(&mut local)
        }
    })
}

#[derive(Clone, Debug)]
pub(super) struct GeodeLevelCache {
    pub level: GeodeAmgLevel,
    pub edge_w_par: Vec<f32>,
    pub edge_w_perp: Vec<f32>,
    pub c_diag0: Vec<f32>,
    pub c_smooth0: Vec<f32>,
    pub c_rank: Vec<[f32; 4]>,
    pub u_basis: Vec<[[f32; 3]; 4]>,
    pub coarse_gain: f32,
    pub inv_sqrt_deg: Vec<f32>,
    pub d_mom: Option<Vec<[f32; 3]>>,
}

/// Frozen, exact global Symmetric Positive-Definite (SPD) GEODE Head-1 operator.
///
/// Structurally satisfies $\langle u, P_\theta v \rangle = \langle v, P_\theta u \rangle$ and
/// $\langle v, P_\theta v \rangle \ge \epsilon_{\min} \|D^{-1/2} v\|^2 > 0$ for every weight
/// capsule, enabling both variational preconditioning and IFT adjoint PCG ([`SpdOperator`]).
#[derive(Clone, Debug)]
pub struct GeodeLinearOperator {
    pub(super) hyper: GeodeHyper,
    pub(super) free_mask: Vec<bool>,
    pub(super) d_inv_sqrt: Vec<[f32; 9]>,
    pub(super) coarse_poly_alphas: Vec<f32>,
    pub(super) caches: Vec<GeodeLevelCache>,
}

impl GeodeLinearOperator {
    /// Apply the whitened SPD operator $\tilde{P}_\theta(\tilde{v})$.
    pub fn apply_whitened(&self, v_tilde: &[[f32; 3]]) -> Vec<[f32; 3]> {
        if self.caches.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(v_tilde.len());
        with_apply_scratch(|scratch| {
            self.apply_whitened_into(v_tilde, &mut out, &mut scratch.work);
        });
        out
    }

    fn apply_whitened_into(
        &self,
        v_tilde: &[[f32; 3]],
        out: &mut Vec<[f32; 3]>,
        work: &mut ApplyWorkScratch,
    ) {
        let n_lvls = self.caches.len();
        if n_lvls == 0 {
            out.clear();
            return;
        }
        if work.levels.len() < n_lvls {
            work.levels.resize_with(n_lvls, LevelApplyScratch::default);
        }
        self.apply_level_into(0, v_tilde, out, &mut work.levels[..n_lvls], &mut work.poly);
    }

    fn apply_level_into(
        &self,
        lvl_idx: usize,
        v: &[[f32; 3]],
        out: &mut Vec<[f32; 3]>,
        levels: &mut [LevelApplyScratch],
        poly: &mut PolyScratch,
    ) {
        let Some((ls, rest)) = levels.split_first_mut() else {
            return;
        };
        let cache = &self.caches[lvl_idx];
        let lvl = &cache.level;
        let n = lvl.num_nodes;
        let use_phi = self.hyper.use_phi_gating && lvl.d_mass.is_some();
        let eps = self.hyper.spd_floor;
        ls.v_phi.resize(n, [0.0f32; 3]);
        ls.diag_out.resize(n, [0.0f32; 3]);
        if use_phi {
            let one_m = 1.0 - eps;
            for i in 0..n {
                let vf = if lvl.free_mask[i] { v[i] } else { [0.0f32; 3] };
                ls.v_phi[i] = mat3_mul_vec(&lvl.phi_blocks[i], vf);
                let mv = mat3_mul_vec(&lvl.m_tilde[i], vf);
                ls.diag_out[i] = [
                    eps * vf[0] + one_m * mv[0],
                    eps * vf[1] + one_m * mv[1],
                    eps * vf[2] + one_m * mv[2],
                ];
            }
            apply_local_spd_into(cache, &ls.v_phi, false, &mut ls.mid);
            for i in 0..n {
                let pd = mat3_mul_vec(&lvl.phi_blocks[i], ls.mid[i]);
                ls.diag_out[i][0] += pd[0];
                ls.diag_out[i][1] += pd[1];
                ls.diag_out[i][2] += pd[2];
            }
        } else {
            for i in 0..n {
                ls.v_phi[i] = if lvl.free_mask[i] { v[i] } else { [0.0f32; 3] };
            }
            apply_local_spd_into(cache, &ls.v_phi, false, &mut ls.diag_out);
            for i in 0..n {
                for a in 0..3 {
                    ls.diag_out[i][a] += eps * ls.v_phi[i][a];
                }
            }
        }

        let aniso = self.hyper.use_anisotropic_edge;
        let is_coarsest = lvl_idx + 1 == self.caches.len();
        if is_coarsest
            && self.hyper.num_levels > 1
            && !self.coarse_poly_alphas.is_empty()
            && !lvl.edges.is_empty()
        {
            let m_ord = self.coarse_poly_alphas.len();
            if poly.us.len() < m_ord {
                poly.us.resize_with(m_ord, Vec::new);
            }
            apply_symmetric_sheaf_filter_into(
                cache,
                aniso,
                &ls.v_phi,
                &mut poly.us[0],
                &mut ls.lap,
            );
            for m in 1..m_ord {
                let (prev, cur) = poly.us.split_at_mut(m);
                apply_symmetric_sheaf_filter_into(
                    cache,
                    aniso,
                    &prev[m - 1],
                    &mut cur[0],
                    &mut ls.lap,
                );
            }
            poly.w.resize(n, [0.0f32; 3]);
            poly.w.fill([0.0f32; 3]);
            for m in (0..m_ord).rev() {
                let alpha = self.coarse_poly_alphas[m];
                apply_local_spd_into(cache, &poly.us[m], true, &mut poly.tmp);
                for i in 0..n {
                    for a in 0..3 {
                        poly.w[i][a] += alpha * poly.tmp[i][a];
                    }
                }
                apply_symmetric_sheaf_filter_into(
                    cache,
                    aniso,
                    &poly.w,
                    &mut ls.smooth_raw,
                    &mut ls.lap,
                );
                std::mem::swap(&mut poly.w, &mut ls.smooth_raw);
            }
            std::mem::swap(&mut ls.smooth_raw, &mut poly.w);
        } else {
            apply_symmetric_sheaf_filter_into(cache, aniso, &ls.v_phi, &mut ls.sv, &mut ls.lap);
            apply_local_spd_into(cache, &ls.sv, true, &mut ls.mid);
            if lvl_idx + 1 < self.caches.len() {
                let next_lvl = &self.caches[lvl_idx + 1].level;
                restrict_vec_into(&ls.sv, next_lvl, &mut ls.coarse_in);
                self.apply_level_into(lvl_idx + 1, &ls.coarse_in, &mut ls.coarse_out, rest, poly);
                prolongate_add_into(
                    &ls.coarse_out,
                    next_lvl,
                    cache.coarse_gain,
                    &lvl.free_mask,
                    &mut ls.mid,
                );
            }
            apply_symmetric_sheaf_filter_into(
                cache,
                aniso,
                &ls.mid,
                &mut ls.smooth_raw,
                &mut ls.lap,
            );
        }

        out.resize(n, [0.0f32; 3]);
        for i in 0..n {
            if !lvl.free_mask[i] {
                out[i] = [0.0f32; 3];
                continue;
            }
            let s_out = if use_phi {
                mat3_mul_vec(&lvl.phi_blocks[i], ls.smooth_raw[i])
            } else {
                ls.smooth_raw[i]
            };
            out[i] = [
                ls.diag_out[i][0] + s_out[0],
                ls.diag_out[i][1] + s_out[1],
                ls.diag_out[i][2] + s_out[2],
            ];
        }
    }

    /// Apply exact physical SPD preconditioner $z = D^{-1/2} \tilde{P}_\theta(D^{-1/2} r)$.
    pub fn apply_physical_f32(&self, r_phys: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let n = self.free_mask.len();
        let mut z_phys = vec![[0.0f32; 3]; n];
        with_apply_scratch(|scratch| {
            scratch.r_tilde.resize(n, [0.0f32; 3]);
            for i in 0..n {
                scratch.r_tilde[i] = if self.free_mask[i] && i < r_phys.len() {
                    mat3_mul_vec(&self.d_inv_sqrt[i], r_phys[i])
                } else {
                    [0.0f32; 3]
                };
            }
            self.apply_whitened_into(&scratch.r_tilde, &mut scratch.z_tilde, &mut scratch.work);
            for i in 0..n {
                if self.free_mask[i] {
                    z_phys[i] = mat3_mul_vec(&self.d_inv_sqrt[i], scratch.z_tilde[i]);
                }
            }
        });
        z_phys
    }
}

impl SpdOperator for GeodeLinearOperator {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> OracleResult<()> {
        let n = self.free_mask.len();
        if r.len() != n * 3 || z_out.len() != n * 3 {
            return Err(OracleError::InvalidInput(
                "GeodeLinearOperator dimension mismatch".to_owned(),
            ));
        }
        with_apply_scratch(|scratch| {
            scratch.r_tilde.resize(n, [0.0f32; 3]);
            for i in 0..n {
                scratch.r_tilde[i] = if self.free_mask[i] {
                    mat3_mul_vec(
                        &self.d_inv_sqrt[i],
                        [r[i * 3] as f32, r[i * 3 + 1] as f32, r[i * 3 + 2] as f32],
                    )
                } else {
                    [0.0f32; 3]
                };
            }
            self.apply_whitened_into(&scratch.r_tilde, &mut scratch.z_tilde, &mut scratch.work);
            for i in 0..n {
                if self.free_mask[i] {
                    let z = mat3_mul_vec(&self.d_inv_sqrt[i], scratch.z_tilde[i]);
                    z_out[i * 3] = f64::from(z[0]);
                    z_out[i * 3 + 1] = f64::from(z[1]);
                    z_out[i * 3 + 2] = f64::from(z[2]);
                } else {
                    z_out[i * 3] = 0.0;
                    z_out[i * 3 + 1] = 0.0;
                    z_out[i * 3 + 2] = 0.0;
                }
            }
        });
        Ok(())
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
    let ni = GEODE_NODE_SCALARS + dm;
    let kaiming = |fan_in: usize| 0.5 / (fan_in.max(1) as f32).sqrt();

    let e_w0: Vec<f32> = (0..he * GEODE_EDGE_SCALARS)
        .map(|_| next_sym() * kaiming(GEODE_EDGE_SCALARS))
        .collect();
    let e_w1: Vec<f32> = (0..he * he).map(|_| next_sym() * kaiming(he)).collect();
    let n_w0: Vec<f32> = (0..hn * ni).map(|_| next_sym() * kaiming(ni)).collect();
    let n_w1: Vec<f32> = (0..hn * hn).map(|_| next_sym() * kaiming(hn)).collect();
    let spd_w: Vec<f32> = (0..6 * hn).map(|_| next_sym() * 0.02).collect();

    let n_gains = hyper.num_levels.saturating_sub(1).max(1);
    let hyper_vec = [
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

    let mut b = ModelCapsule::builder(
        model_id,
        GEODE_MODEL_VERSION,
        EmbeddedSlotKind::VariationalStep,
        ModelArchitecture::Geode,
    )
    .with_estimated_step_us(if hn <= 64 { 80 } else { 160 })
    .with_max_storage_buffers(5)
    .with_meta("family", "GEODE")
    .with_meta("equivariance", "O(3)/SO(3)-Weyl-SPD")
    .with_meta("license", GEODE_NONCOMMERCIAL_LICENSE);
    b = add_w(
        b,
        "edge_mlp.0.weight",
        vec![he as u32, GEODE_EDGE_SCALARS as u32],
        &e_w0,
    );
    b = add_w(b, "edge_mlp.0.bias", vec![he as u32], &vec![0.0f32; he]);
    b = add_w(b, "edge_mlp.2.weight", vec![he as u32, he as u32], &e_w1);
    b = add_w(b, "edge_mlp.2.bias", vec![he as u32], &vec![0.0f32; he]);
    b = add_w(
        b,
        "edge_mlp.4.weight",
        vec![2, he as u32],
        &vec![0.0f32; 2 * he],
    );
    b = add_w(b, "edge_mlp.4.bias", vec![2], &[0.70f32, 0.70]);
    b = add_w(b, "node_enc.0.weight", vec![hn as u32, ni as u32], &n_w0);
    b = add_w(b, "node_enc.0.bias", vec![hn as u32], &vec![0.0f32; hn]);
    b = add_w(b, "node_enc.2.weight", vec![hn as u32, hn as u32], &n_w1);
    b = add_w(b, "node_enc.2.bias", vec![hn as u32], &vec![0.0f32; hn]);
    b = add_w(b, "spd_head.weight", vec![6, hn as u32], &spd_w);
    b = add_w(
        b,
        "spd_head.bias",
        vec![6],
        &[-0.45f32, -0.35, -3.0, -3.0, -3.5, -3.0],
    );
    b = add_w(
        b,
        "mom_head.weight",
        vec![3, hn as u32],
        &vec![0.0f32; 3 * hn],
    );
    b = add_w(b, "mom_head.bias", vec![3], &[0.0f32; 3]);
    b = add_w(
        b,
        "coarse_gain_logits",
        vec![n_gains as u32],
        &vec![0.30f32; n_gains],
    );
    if hyper.coarse_poly_order > 0 {
        b = add_w(
            b,
            "coarse_poly_logits",
            vec![hyper.coarse_poly_order as u32],
            &vec![0.40f32; hyper.coarse_poly_order],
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
    b.add_tensor_f32("geode_hyper", vec![10], &hyper_vec)
        .build()
}
