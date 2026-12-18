//! Exact global Symmetric Positive-Definite (SPD) GEODE Head-1 linear operator.

use super::sheaf::{dot3, GeodeAmgLevel};
use super::spec::{
    GeodeHyper, GEODE_EDGE_FSI_COUPLE, GEODE_EDGE_SCALAR_FLUX, GEODE_FIBER_SCALAR_FIELD,
};
use crate::physics::SpdOperator;
use crate::{OracleError, OracleResult};
use std::cell::RefCell;

fn sym_jacobi_3x3(a: [f32; 9]) -> ([f64; 3], [[f64; 3]; 3]) {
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
    ([m[0][0], m[1][1], m[2][2]], q)
}

/// Exact $O(3)$-invariant maximum eigenvalue $\lambda_{\max}(A)$ of a symmetric 3×3 matrix.
pub(super) fn sym_max_eigenvalue_3x3(a: [f32; 9]) -> f32 {
    let (eigs, _) = sym_jacobi_3x3(a);
    eigs[0].max(eigs[1]).max(eigs[2]).max(1e-12) as f32
}

/// Exact $O(3)$-equivariant symmetric square root and inverse square root $(A^{1/2}, A^{-1/2})$
/// for a 3×3 symmetric positive-definite matrix using exact `f64` cyclic Jacobi eigendecomposition.
pub fn sym_sqrt_and_inv_sqrt_3x3(a: [f32; 9], eps: f32) -> ([f32; 9], [f32; 9]) {
    let (eigs, q) = sym_jacobi_3x3(a);
    let eps64 = f64::from(eps).max(1e-12);
    let mut s_val = [0.0f64; 3];
    let mut inv_val = [0.0f64; 3];
    for k in 0..3 {
        let lam = eigs[k].max(eps64);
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

#[inline]
fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn mat3_mul_f64(a: &[f32; 9], x: [f64; 3]) -> [f64; 3] {
    [
        f64::from(a[0]) * x[0] + f64::from(a[1]) * x[1] + f64::from(a[2]) * x[2],
        f64::from(a[3]) * x[0] + f64::from(a[4]) * x[1] + f64::from(a[5]) * x[2],
        f64::from(a[6]) * x[0] + f64::from(a[7]) * x[1] + f64::from(a[8]) * x[2],
    ]
}

#[inline]
fn mat3_t_mul_f64(a: &[f32; 9], x: [f64; 3]) -> [f64; 3] {
    [
        f64::from(a[0]) * x[0] + f64::from(a[3]) * x[1] + f64::from(a[6]) * x[2],
        f64::from(a[1]) * x[0] + f64::from(a[4]) * x[1] + f64::from(a[7]) * x[2],
        f64::from(a[2]) * x[0] + f64::from(a[5]) * x[1] + f64::from(a[8]) * x[2],
    ]
}

fn restrict_vec_f64_into(vec_fine: &[[f64; 3]], coarse: &GeodeAmgLevel, out: &mut Vec<[f64; 3]>) {
    out.resize(coarse.num_nodes, [0.0; 3]);
    out.fill([0.0; 3]);
    let (Some(f2c), Some(r_blocks)) = (&coarse.fine_to_coarse, &coarse.r_blocks) else {
        return;
    };
    for (i, &vf) in vec_fine.iter().enumerate() {
        let c = f2c[i] as usize;
        let rv = mat3_mul_f64(&r_blocks[i], vf);
        out[c][0] += rv[0];
        out[c][1] += rv[1];
        out[c][2] += rv[2];
    }
}

fn prolongate_add_f64_into(
    vec_coarse: &[[f64; 3]],
    coarse: &GeodeAmgLevel,
    gain: f64,
    free_mask: &[bool],
    dst: &mut [[f64; 3]],
) {
    let (Some(f2c), Some(r_blocks)) = (&coarse.fine_to_coarse, &coarse.r_blocks) else {
        return;
    };
    for (i, &c) in f2c.iter().enumerate() {
        if free_mask[i] {
            let pf = mat3_t_mul_f64(&r_blocks[i], vec_coarse[c as usize]);
            dst[i][0] += gain * pf[0];
            dst[i][1] += gain * pf[1];
            dst[i][2] += gain * pf[2];
        }
    }
}

#[inline]
fn mask_stalk_f64(v: [f64; 3], free: bool, fiber_kind: u8) -> [f64; 3] {
    if !free {
        [0.0; 3]
    } else if fiber_kind == GEODE_FIBER_SCALAR_FIELD {
        [v[0], 0.0, 0.0]
    } else {
        v
    }
}

fn apply_symmetric_sheaf_filter_into(
    cache: &GeodeLevelCache,
    w_edge: (&[f32], &[f32]),
    flags: (bool, bool),
    v: &[[f64; 3]],
    out: &mut Vec<[f64; 3]>,
    lap: &mut Vec<[f64; 3]>,
) {
    let (w_par_slice, w_perp_slice) = w_edge;
    let (use_aniso, use_true_sheaf) = flags;
    let lvl = &cache.level;
    let n = v.len();
    out.resize(n, [0.0; 3]);
    for i in 0..n {
        out[i] = mask_stalk_f64(v[i], lvl.free_mask[i], lvl.fiber_kind[i]);
    }
    if lvl.edges.is_empty() {
        return;
    }
    lap.resize(n, [0.0; 3]);
    lap.fill([0.0; 3]);
    for (idx, e) in lvl.edges.iter().enumerate() {
        let (i, j) = (e.src as usize, e.dst as usize);
        let (ui, uj) = if use_true_sheaf {
            (
                mat3_mul_f64(&lvl.d_inv_sqrt[i], out[i]),
                mat3_mul_f64(&lvl.d_inv_sqrt[j], out[j]),
            )
        } else {
            let (di, dj) = (
                f64::from(cache.inv_sqrt_deg[i]),
                f64::from(cache.inv_sqrt_deg[j]),
            );
            (
                [out[i][0] * di, out[i][1] * di, out[i][2] * di],
                [out[j][0] * dj, out[j][1] * dj, out[j][2] * dj],
            )
        };
        let (wp, wt) = (f64::from(w_par_slice[idx]), f64::from(w_perp_slice[idx]));
        let w = f64::from(if use_true_sheaf {
            cache.edge_k_norm[idx]
        } else {
            e.stiffness.max(1e-12)
        });
        if e.edge_kind == GEODE_EDGE_FSI_COUPLE {
            let ne = [
                f64::from(e.edge_dir[0]),
                f64::from(e.edge_dir[1]),
                f64::from(e.edge_dir[2]),
            ];
            let src_sc = lvl.fiber_kind[i] == GEODE_FIBER_SCALAR_FIELD;
            let diff0 = if src_sc {
                ui[0] - dot3_f64(ne, uj)
            } else {
                dot3_f64(ne, ui) - uj[0]
            };
            let f0 = w * wp * diff0;
            if src_sc {
                lap[i][0] += f0;
                for a in 0..3 {
                    lap[j][a] -= f0 * ne[a];
                }
            } else {
                for a in 0..3 {
                    lap[i][a] += f0 * ne[a];
                }
                lap[j][0] -= f0;
            }
            continue;
        }
        let bv = [ui[0] - uj[0], ui[1] - uj[1], ui[2] - uj[2]];
        let is_spatial =
            e.edge_kind != GEODE_EDGE_SCALAR_FLUX && dot3(e.edge_dir, e.edge_dir) > 0.25;
        let mb = if use_aniso && is_spatial {
            let eh = [
                f64::from(e.edge_dir[0]),
                f64::from(e.edge_dir[1]),
                f64::from(e.edge_dir[2]),
            ];
            let p = dot3_f64(bv, eh);
            let b_par = [p * eh[0], p * eh[1], p * eh[2]];
            [
                wp * b_par[0] + wt * (bv[0] - b_par[0]),
                wp * b_par[1] + wt * (bv[1] - b_par[1]),
                wp * b_par[2] + wt * (bv[2] - b_par[2]),
            ]
        } else if e.edge_kind == GEODE_EDGE_SCALAR_FLUX {
            [wp * bv[0], 0.0, 0.0]
        } else {
            [wp * bv[0], wp * bv[1], wp * bv[2]]
        };
        for a in 0..3 {
            let c = w * mb[a];
            lap[i][a] += c;
            lap[j][a] -= c;
        }
    }
    for i in 0..n {
        if lvl.free_mask[i] {
            let delta = if use_true_sheaf {
                mat3_mul_f64(&lvl.d_inv_sqrt[i], lap[i])
            } else {
                let d = f64::from(cache.inv_sqrt_deg[i]);
                [lap[i][0] * d, lap[i][1] * d, lap[i][2] * d]
            };
            let v_new = [
                out[i][0] - delta[0],
                out[i][1] - delta[1],
                out[i][2] - delta[2],
            ];
            out[i] = mask_stalk_f64(v_new, true, lvl.fiber_kind[i]);
        }
    }
}

fn apply_local_spd_into(
    cache: &GeodeLevelCache,
    v: &[[f64; 3]],
    is_smooth: bool,
    out: &mut Vec<[f64; 3]>,
) {
    let c0 = if is_smooth {
        &cache.c_smooth0
    } else {
        &cache.c_diag0
    };
    let rank_scale = if is_smooth { 0.5f64 } else { 1.0f64 };
    let n = v.len();
    out.resize(n, [0.0; 3]);
    for i in 0..n {
        if !cache.level.free_mask[i] {
            out[i] = [0.0; 3];
            continue;
        }
        let vi = mask_stalk_f64(v[i], true, cache.level.fiber_kind[i]);
        let ci = f64::from(c0[i]);
        let mut acc = [ci * vi[0], ci * vi[1], ci * vi[2]];
        for r in 0..4 {
            let u = [
                f64::from(cache.u_basis[i][r][0]),
                f64::from(cache.u_basis[i][r][1]),
                f64::from(cache.u_basis[i][r][2]),
            ];
            let coeff = rank_scale * f64::from(cache.c_rank[i][r]) * dot3_f64(u, vi);
            acc[0] += coeff * u[0];
            acc[1] += coeff * u[1];
            acc[2] += coeff * u[2];
        }
        out[i] = mask_stalk_f64(acc, true, cache.level.fiber_kind[i]);
    }
}

#[derive(Default)]
struct PolyScratch {
    us: Vec<Vec<[f64; 3]>>,
    w: Vec<[f64; 3]>,
    tmp: Vec<[f64; 3]>,
}

#[derive(Default)]
struct LevelApplyScratch {
    v_phi: Vec<[f64; 3]>,
    diag_out: Vec<[f64; 3]>,
    sv: Vec<[f64; 3]>,
    prol_tmp: Vec<[f64; 3]>,
    prol_out: Vec<[f64; 3]>,
    mid: Vec<[f64; 3]>,
    lap: Vec<[f64; 3]>,
    smooth_raw: Vec<[f64; 3]>,
    coarse_in: Vec<[f64; 3]>,
    coarse_out: Vec<[f64; 3]>,
}

#[derive(Default)]
struct ApplyWorkScratch {
    levels: Vec<LevelApplyScratch>,
    poly: PolyScratch,
}

#[derive(Default)]
struct GeodeApplyScratch {
    r_tilde: Vec<[f64; 3]>,
    z_tilde: Vec<[f64; 3]>,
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
    pub edge_w_prol: Vec<f32>,
    pub edge_k_norm: Vec<f32>,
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
    pub(super) fiber_kind: Vec<u8>,
    pub(super) nullspace_zero_mean: Option<Vec<bool>>,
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
        let mut out = vec![[0.0f32; 3]; v_tilde.len()];
        with_apply_scratch(|scratch| {
            scratch.r_tilde.resize(v_tilde.len(), [0.0; 3]);
            for (dst, src) in scratch.r_tilde.iter_mut().zip(v_tilde) {
                *dst = [f64::from(src[0]), f64::from(src[1]), f64::from(src[2])];
            }
            self.apply_whitened_into(&scratch.r_tilde, &mut scratch.z_tilde, &mut scratch.work);
            for (dst, src) in out.iter_mut().zip(&scratch.z_tilde) {
                *dst = [src[0] as f32, src[1] as f32, src[2] as f32];
            }
        });
        out
    }

    fn apply_whitened_into(
        &self,
        v_tilde: &[[f64; 3]],
        out: &mut Vec<[f64; 3]>,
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
        v: &[[f64; 3]],
        out: &mut Vec<[f64; 3]>,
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
        let eps = f64::from(self.hyper.spd_floor);
        ls.v_phi.resize(n, [0.0; 3]);
        ls.diag_out.resize(n, [0.0; 3]);
        if use_phi {
            let one_m = 1.0 - eps;
            for i in 0..n {
                let vf = if lvl.free_mask[i] { v[i] } else { [0.0; 3] };
                ls.v_phi[i] = mat3_mul_f64(&lvl.phi_blocks[i], vf);
                let mv = mat3_mul_f64(&lvl.m_tilde[i], vf);
                ls.diag_out[i] = [
                    eps * vf[0] + one_m * mv[0],
                    eps * vf[1] + one_m * mv[1],
                    eps * vf[2] + one_m * mv[2],
                ];
            }
            apply_local_spd_into(cache, &ls.v_phi, false, &mut ls.mid);
            for i in 0..n {
                let pd = mat3_mul_f64(&lvl.phi_blocks[i], ls.mid[i]);
                ls.diag_out[i][0] += pd[0];
                ls.diag_out[i][1] += pd[1];
                ls.diag_out[i][2] += pd[2];
            }
        } else {
            for i in 0..n {
                ls.v_phi[i] = if lvl.free_mask[i] { v[i] } else { [0.0; 3] };
            }
            apply_local_spd_into(cache, &ls.v_phi, false, &mut ls.diag_out);
            for i in 0..n {
                for a in 0..3 {
                    ls.diag_out[i][a] += eps * ls.v_phi[i][a];
                }
            }
        }

        let aniso = self.hyper.use_anisotropic_edge;
        let true_sheaf = self.hyper.use_true_sheaf;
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
                (&cache.edge_w_par, &cache.edge_w_perp),
                (aniso, true_sheaf),
                &ls.v_phi,
                &mut poly.us[0],
                &mut ls.lap,
            );
            for m in 1..m_ord {
                let (prev, cur) = poly.us.split_at_mut(m);
                apply_symmetric_sheaf_filter_into(
                    cache,
                    (&cache.edge_w_par, &cache.edge_w_perp),
                    (aniso, true_sheaf),
                    &prev[m - 1],
                    &mut cur[0],
                    &mut ls.lap,
                );
            }
            poly.w.resize(n, [0.0; 3]);
            poly.w.fill([0.0; 3]);
            for m in (0..m_ord).rev() {
                let alpha = f64::from(self.coarse_poly_alphas[m]);
                apply_local_spd_into(cache, &poly.us[m], true, &mut poly.tmp);
                for i in 0..n {
                    for a in 0..3 {
                        poly.w[i][a] += alpha * poly.tmp[i][a];
                    }
                }
                apply_symmetric_sheaf_filter_into(
                    cache,
                    (&cache.edge_w_par, &cache.edge_w_perp),
                    (aniso, true_sheaf),
                    &poly.w,
                    &mut ls.smooth_raw,
                    &mut ls.lap,
                );
                std::mem::swap(&mut poly.w, &mut ls.smooth_raw);
            }
            std::mem::swap(&mut ls.smooth_raw, &mut poly.w);
        } else {
            apply_symmetric_sheaf_filter_into(
                cache,
                (&cache.edge_w_par, &cache.edge_w_perp),
                (aniso, true_sheaf),
                &ls.v_phi,
                &mut ls.sv,
                &mut ls.lap,
            );
            apply_local_spd_into(cache, &ls.sv, true, &mut ls.mid);
            if lvl_idx + 1 < self.caches.len() {
                let next_lvl = &self.caches[lvl_idx + 1].level;
                let c_gain = f64::from(cache.coarse_gain);
                if self.hyper.use_smoothed_prolongation && !lvl.edges.is_empty() {
                    apply_symmetric_sheaf_filter_into(
                        cache,
                        (&cache.edge_w_prol, &cache.edge_w_prol),
                        (false, true_sheaf),
                        &ls.sv,
                        &mut ls.prol_tmp,
                        &mut ls.lap,
                    );
                    restrict_vec_f64_into(&ls.prol_tmp, next_lvl, &mut ls.coarse_in);
                    self.apply_level_into(
                        lvl_idx + 1,
                        &ls.coarse_in,
                        &mut ls.coarse_out,
                        rest,
                        poly,
                    );
                    ls.prol_tmp.resize(n, [0.0; 3]);
                    ls.prol_tmp.fill([0.0; 3]);
                    prolongate_add_f64_into(
                        &ls.coarse_out,
                        next_lvl,
                        1.0,
                        &lvl.free_mask,
                        &mut ls.prol_tmp,
                    );
                    apply_symmetric_sheaf_filter_into(
                        cache,
                        (&cache.edge_w_prol, &cache.edge_w_prol),
                        (false, true_sheaf),
                        &ls.prol_tmp,
                        &mut ls.prol_out,
                        &mut ls.lap,
                    );
                    for i in 0..n {
                        if lvl.free_mask[i] {
                            for a in 0..3 {
                                ls.mid[i][a] += c_gain * ls.prol_out[i][a];
                            }
                        }
                    }
                } else {
                    restrict_vec_f64_into(&ls.sv, next_lvl, &mut ls.coarse_in);
                    self.apply_level_into(
                        lvl_idx + 1,
                        &ls.coarse_in,
                        &mut ls.coarse_out,
                        rest,
                        poly,
                    );
                    prolongate_add_f64_into(
                        &ls.coarse_out,
                        next_lvl,
                        c_gain,
                        &lvl.free_mask,
                        &mut ls.mid,
                    );
                }
            }
            apply_symmetric_sheaf_filter_into(
                cache,
                (&cache.edge_w_par, &cache.edge_w_perp),
                (aniso, true_sheaf),
                &ls.mid,
                &mut ls.smooth_raw,
                &mut ls.lap,
            );
        }

        out.resize(n, [0.0; 3]);
        for i in 0..n {
            if !lvl.free_mask[i] {
                out[i] = [0.0; 3];
                continue;
            }
            let s_out = if use_phi {
                mat3_mul_f64(&lvl.phi_blocks[i], ls.smooth_raw[i])
            } else {
                ls.smooth_raw[i]
            };
            out[i] = mask_stalk_f64(
                [
                    ls.diag_out[i][0] + s_out[0],
                    ls.diag_out[i][1] + s_out[1],
                    ls.diag_out[i][2] + s_out[2],
                ],
                true,
                lvl.fiber_kind[i],
            );
        }
    }

    pub(super) fn project_zero_mean_flat(&self, dq: &mut [f32]) {
        let Some(zm) = &self.nullspace_zero_mean else {
            return;
        };
        let n = self.free_mask.len().min(zm.len()).min(dq.len() / 3);
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        for i in 0..n {
            if zm[i] && self.free_mask[i] {
                sum += f64::from(dq[i * 3]);
                cnt += 1;
            }
        }
        if cnt == 0 {
            return;
        }
        let mean = (sum / cnt as f64) as f32;
        for i in 0..n {
            if zm[i] && self.free_mask[i] {
                dq[i * 3] -= mean;
            }
        }
    }

    fn project_zero_mean(&self, v: &mut [[f32; 3]]) {
        let Some(zm) = &self.nullspace_zero_mean else {
            return;
        };
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for i in 0..v.len().min(zm.len()) {
            if zm[i] && self.free_mask[i] {
                sum += f64::from(v[i][0]);
                cnt += 1;
            }
        }
        if cnt == 0 {
            return;
        }
        let mean = (sum / cnt as f64) as f32;
        for i in 0..v.len().min(zm.len()) {
            if zm[i] && self.free_mask[i] {
                v[i][0] -= mean;
            }
        }
    }

    /// Apply exact physical SPD preconditioner $z = \Pi_0 D^{-1/2} \tilde{P}_\theta(D^{-1/2} \Pi_0 r)$.
    pub fn apply_physical_f32(&self, r_phys: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let n = self.free_mask.len();
        let mut z_phys = vec![[0.0f32; 3]; n];
        for i in 0..n.min(r_phys.len()) {
            let rv = mask_stalk_f64(
                [
                    f64::from(r_phys[i][0]),
                    f64::from(r_phys[i][1]),
                    f64::from(r_phys[i][2]),
                ],
                self.free_mask[i],
                self.fiber_kind[i],
            );
            z_phys[i] = [rv[0] as f32, rv[1] as f32, rv[2] as f32];
        }
        self.project_zero_mean(&mut z_phys);
        with_apply_scratch(|scratch| {
            scratch.r_tilde.resize(n, [0.0; 3]);
            for i in 0..n {
                scratch.r_tilde[i] = if self.free_mask[i] {
                    let zv = [
                        f64::from(z_phys[i][0]),
                        f64::from(z_phys[i][1]),
                        f64::from(z_phys[i][2]),
                    ];
                    mask_stalk_f64(
                        mat3_mul_f64(&self.d_inv_sqrt[i], zv),
                        true,
                        self.fiber_kind[i],
                    )
                } else {
                    [0.0; 3]
                };
            }
            self.apply_whitened_into(&scratch.r_tilde, &mut scratch.z_tilde, &mut scratch.work);
            for i in 0..n {
                if self.free_mask[i] {
                    let zp = mask_stalk_f64(
                        mat3_mul_f64(&self.d_inv_sqrt[i], scratch.z_tilde[i]),
                        true,
                        self.fiber_kind[i],
                    );
                    z_phys[i] = [zp[0] as f32, zp[1] as f32, zp[2] as f32];
                } else {
                    z_phys[i] = [0.0; 3];
                }
            }
        });
        self.project_zero_mean(&mut z_phys);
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
        let zm_mean_in = self.nullspace_zero_mean.as_ref().map(|zm| {
            let (mut s, mut c) = (0.0f64, 0usize);
            for i in 0..n.min(zm.len()) {
                if zm[i] && self.free_mask[i] {
                    s += r[i * 3];
                    c += 1;
                }
            }
            if c > 0 {
                s / c as f64
            } else {
                0.0
            }
        });
        with_apply_scratch(|scratch| {
            scratch.r_tilde.resize(n, [0.0; 3]);
            for i in 0..n {
                if !self.free_mask[i] {
                    scratch.r_tilde[i] = [0.0; 3];
                    continue;
                }
                let mut r0 = r[i * 3];
                if let (Some(mean), Some(zm)) = (zm_mean_in, self.nullspace_zero_mean.as_ref())
                    && i < zm.len()
                    && zm[i]
                {
                    r0 -= mean;
                }
                let rv = mask_stalk_f64([r0, r[i * 3 + 1], r[i * 3 + 2]], true, self.fiber_kind[i]);
                scratch.r_tilde[i] = mask_stalk_f64(
                    mat3_mul_f64(&self.d_inv_sqrt[i], rv),
                    true,
                    self.fiber_kind[i],
                );
            }
            self.apply_whitened_into(&scratch.r_tilde, &mut scratch.z_tilde, &mut scratch.work);
            let mut zm_sum_out = 0.0f64;
            let mut zm_cnt_out = 0usize;
            for i in 0..n {
                if self.free_mask[i] {
                    let z = mask_stalk_f64(
                        mat3_mul_f64(&self.d_inv_sqrt[i], scratch.z_tilde[i]),
                        true,
                        self.fiber_kind[i],
                    );
                    z_out[i * 3] = z[0];
                    z_out[i * 3 + 1] = z[1];
                    z_out[i * 3 + 2] = z[2];
                    if let Some(zm) = &self.nullspace_zero_mean
                        && i < zm.len()
                        && zm[i]
                    {
                        zm_sum_out += z[0];
                        zm_cnt_out += 1;
                    }
                } else {
                    z_out[i * 3] = 0.0;
                    z_out[i * 3 + 1] = 0.0;
                    z_out[i * 3 + 2] = 0.0;
                }
            }
            if let Some(zm) = &self.nullspace_zero_mean
                && zm_cnt_out > 0
            {
                let mean = zm_sum_out / zm_cnt_out as f64;
                for i in 0..n.min(zm.len()) {
                    if zm[i] && self.free_mask[i] {
                        z_out[i * 3] -= mean;
                    }
                }
            }
        });
        Ok(())
    }
}
