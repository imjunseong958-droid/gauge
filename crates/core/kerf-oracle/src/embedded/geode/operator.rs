//! Exact global Symmetric Positive-Definite (SPD) GEODE Head-1 linear operator.

use super::sheaf::{
    dot3, mat3_mul_vec, prolongate_vec, restrict_vec, GeodeAmgHierarchy, GeodeAmgLevel,
    GeodeSheafEdge,
};
use crate::capsule::{EmbeddedSlotKind, ModelArchitecture, ModelCapsule};
use crate::physics::SpdOperator;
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

pub(super) fn apply_symmetric_sheaf_filter(
    v: &[[f32; 3]],
    edges: &[GeodeSheafEdge],
    w_par: &[f32],
    w_perp: &[f32],
    inv_sqrt_deg: &[f32],
    free_mask: &[bool],
    use_aniso: bool,
) -> Vec<[f32; 3]> {
    let n = v.len();
    let mut v_free = vec![[0.0f32; 3]; n];
    for i in 0..n {
        if free_mask[i] {
            v_free[i] = v[i];
        }
    }
    if edges.is_empty() {
        return v_free;
    }
    let mut lap = vec![[0.0f32; 3]; n];
    for (idx, e) in edges.iter().enumerate() {
        let (i, j) = (e.src as usize, e.dst as usize);
        let (di, dj) = (inv_sqrt_deg[i], inv_sqrt_deg[j]);
        let bv = [
            v_free[i][0] * di - v_free[j][0] * dj,
            v_free[i][1] * di - v_free[j][1] * dj,
            v_free[i][2] * di - v_free[j][2] * dj,
        ];
        let (wp, wt) = (w_par[idx], w_perp[idx]);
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
        if free_mask[i] {
            let d = inv_sqrt_deg[i];
            for a in 0..3 {
                v_free[i][a] -= lap[i][a] * d;
            }
        }
    }
    v_free
}

fn apply_local_spd(
    v: &[[f32; 3]],
    c0: &[f32],
    c_rank: &[[f32; 4]],
    u_basis: &[[[f32; 3]; 4]],
    free_mask: &[bool],
    rank_scale: f32,
) -> Vec<[f32; 3]> {
    let n = v.len();
    let mut out = vec![[0.0f32; 3]; n];
    for i in 0..n {
        if !free_mask[i] {
            continue;
        }
        let vi = v[i];
        let mut acc = [c0[i] * vi[0], c0[i] * vi[1], c0[i] * vi[2]];
        if rank_scale > 0.0 {
            for r in 0..4 {
                let u = u_basis[i][r];
                let coeff = rank_scale * c_rank[i][r] * dot3(u, vi);
                acc[0] += coeff * u[0];
                acc[1] += coeff * u[1];
                acc[2] += coeff * u[2];
            }
        }
        out[i] = acc;
    }
    out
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
        self.apply_level(0, v_tilde)
    }

    fn apply_level(&self, lvl_idx: usize, v: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let cache = &self.caches[lvl_idx];
        let lvl = &cache.level;
        let n = lvl.num_nodes;
        let mut v_free = vec![[0.0f32; 3]; n];
        for i in 0..n {
            if lvl.free_mask[i] {
                v_free[i] = v[i];
            }
        }
        let use_phi = self.hyper.use_phi_gating && lvl.d_mass.is_some();
        let (v_phi, diag_out) = if use_phi {
            let mut vp = vec![[0.0f32; 3]; n];
            let mut base = vec![[0.0f32; 3]; n];
            let eps = self.hyper.spd_floor;
            let one_m = 1.0 - eps;
            for i in 0..n {
                vp[i] = mat3_mul_vec(&lvl.phi_blocks[i], v_free[i]);
                let mv = mat3_mul_vec(&lvl.m_tilde[i], v_free[i]);
                base[i] = [
                    eps * v_free[i][0] + one_m * mv[0],
                    eps * v_free[i][1] + one_m * mv[1],
                    eps * v_free[i][2] + one_m * mv[2],
                ];
            }
            let d_phi = apply_local_spd(
                &vp,
                &cache.c_diag0,
                &cache.c_rank,
                &cache.u_basis,
                &lvl.free_mask,
                1.0,
            );
            for i in 0..n {
                let pd = mat3_mul_vec(&lvl.phi_blocks[i], d_phi[i]);
                base[i][0] += pd[0];
                base[i][1] += pd[1];
                base[i][2] += pd[2];
            }
            (vp, base)
        } else {
            let mut d_out = apply_local_spd(
                &v_free,
                &cache.c_diag0,
                &cache.c_rank,
                &cache.u_basis,
                &lvl.free_mask,
                1.0,
            );
            let eps = self.hyper.spd_floor;
            for i in 0..n {
                for a in 0..3 {
                    d_out[i][a] += eps * v_free[i][a];
                }
            }
            (v_free, d_out)
        };

        let is_coarsest = lvl_idx + 1 == self.caches.len();
        let smooth_raw = if is_coarsest
            && self.hyper.num_levels > 1
            && !self.coarse_poly_alphas.is_empty()
            && !lvl.edges.is_empty()
        {
            let m_ord = self.coarse_poly_alphas.len();
            let mut us: Vec<Vec<[f32; 3]>> = Vec::with_capacity(m_ord);
            let mut u_cur = v_phi;
            for _ in 0..m_ord {
                u_cur = apply_symmetric_sheaf_filter(
                    &u_cur,
                    &lvl.edges,
                    &cache.edge_w_par,
                    &cache.edge_w_perp,
                    &cache.inv_sqrt_deg,
                    &lvl.free_mask,
                    self.hyper.use_anisotropic_edge,
                );
                us.push(u_cur.clone());
            }
            let mut w_acc = vec![[0.0f32; 3]; n];
            for m in (0..m_ord).rev() {
                let alpha = self.coarse_poly_alphas[m];
                let ym = apply_local_spd(
                    &us[m],
                    &cache.c_smooth0,
                    &cache.c_rank,
                    &cache.u_basis,
                    &lvl.free_mask,
                    0.5,
                );
                for i in 0..n {
                    for a in 0..3 {
                        w_acc[i][a] += alpha * ym[i][a];
                    }
                }
                w_acc = apply_symmetric_sheaf_filter(
                    &w_acc,
                    &lvl.edges,
                    &cache.edge_w_par,
                    &cache.edge_w_perp,
                    &cache.inv_sqrt_deg,
                    &lvl.free_mask,
                    self.hyper.use_anisotropic_edge,
                );
            }
            w_acc
        } else {
            let sv = apply_symmetric_sheaf_filter(
                &v_phi,
                &lvl.edges,
                &cache.edge_w_par,
                &cache.edge_w_perp,
                &cache.inv_sqrt_deg,
                &lvl.free_mask,
                self.hyper.use_anisotropic_edge,
            );
            let mut mid = apply_local_spd(
                &sv,
                &cache.c_smooth0,
                &cache.c_rank,
                &cache.u_basis,
                &lvl.free_mask,
                0.5,
            );
            if lvl_idx + 1 < self.caches.len() {
                let next_lvl = &self.caches[lvl_idx + 1].level;
                let vc = restrict_vec(&sv, next_lvl);
                let uc = self.apply_level(lvl_idx + 1, &vc);
                let pf = prolongate_vec(&uc, next_lvl);
                let g = cache.coarse_gain;
                for i in 0..n {
                    if lvl.free_mask[i] {
                        for a in 0..3 {
                            mid[i][a] += g * pf[i][a];
                        }
                    }
                }
            }
            apply_symmetric_sheaf_filter(
                &mid,
                &lvl.edges,
                &cache.edge_w_par,
                &cache.edge_w_perp,
                &cache.inv_sqrt_deg,
                &lvl.free_mask,
                self.hyper.use_anisotropic_edge,
            )
        };

        let mut out = vec![[0.0f32; 3]; n];
        for i in 0..n {
            if !lvl.free_mask[i] {
                continue;
            }
            let s_out = if use_phi {
                mat3_mul_vec(&lvl.phi_blocks[i], smooth_raw[i])
            } else {
                smooth_raw[i]
            };
            out[i] = [
                diag_out[i][0] + s_out[0],
                diag_out[i][1] + s_out[1],
                diag_out[i][2] + s_out[2],
            ];
        }
        out
    }

    /// Apply exact physical SPD preconditioner $z = D^{-1/2} \tilde{P}_\theta(D^{-1/2} r)$.
    pub fn apply_physical_f32(&self, r_phys: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let n = self.free_mask.len();
        let mut r_tilde = vec![[0.0f32; 3]; n];
        for i in 0..n.min(r_phys.len()) {
            if self.free_mask[i] {
                r_tilde[i] = mat3_mul_vec(&self.d_inv_sqrt[i], r_phys[i]);
            }
        }
        let z_tilde = self.apply_whitened(&r_tilde);
        let mut z_phys = vec![[0.0f32; 3]; n];
        for i in 0..n {
            if self.free_mask[i] {
                z_phys[i] = mat3_mul_vec(&self.d_inv_sqrt[i], z_tilde[i]);
            }
        }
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
        let mut r3 = Vec::with_capacity(n);
        for i in 0..n {
            r3.push([r[i * 3] as f32, r[i * 3 + 1] as f32, r[i * 3 + 2] as f32]);
        }
        let z3 = self.apply_physical_f32(&r3);
        for i in 0..n {
            z_out[i * 3] = f64::from(z3[i][0]);
            z_out[i * 3 + 1] = f64::from(z3[i][1]);
            z_out[i * 3 + 2] = f64::from(z3[i][2]);
        }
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
        "1.0.0",
        EmbeddedSlotKind::VariationalStep,
        ModelArchitecture::Geode,
    )
    .with_estimated_step_us(if hn <= 64 { 80 } else { 160 })
    .with_max_storage_buffers(5)
    .with_meta("family", "GEODE")
    .with_meta("equivariance", "O(3)/SO(3)-Weyl-SPD");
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
