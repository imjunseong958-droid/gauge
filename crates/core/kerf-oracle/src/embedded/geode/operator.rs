//! Exact global Symmetric Positive-Definite (SPD) GEODE 2.0 Head-1 linear operator
//! supporting mixed 3-DOF (fine) and Track 1 6-DOF rigid-body near-nullspace coarse levels.

use super::sheaf::{dot3, GeodeAmgLevel};
use super::spec::{
    GeodeHyper, GEODE_EDGE_FSI_COUPLE, GEODE_EDGE_SCALAR_FLUX, GEODE_FIBER_SCALAR_FIELD,
};
use crate::physics::SpdOperator;
use crate::{OracleError, OracleResult};
use std::cell::RefCell;

#[inline]
fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn dot6_f64(a: [f64; 6], b: [f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
fn mat_d_mul_f64(m: &[f32], d: usize, x: [f64; 6]) -> [f64; 6] {
    let mut out = [0.0f64; 6];
    for r in 0..d {
        let row = &m[r * d..r * d + d];
        let mut acc = 0.0f64;
        for c in 0..d {
            acc += f64::from(row[c]) * x[c];
        }
        out[r] = acc;
    }
    out
}

#[inline]
fn mat_d_t_mul_f64(m: &[f32], d: usize, x: [f64; 6]) -> [f64; 6] {
    let mut out = [0.0f64; 6];
    for r in 0..d {
        let xr = x[r];
        let row = &m[r * d..r * d + d];
        for c in 0..d {
            out[c] += f64::from(row[c]) * xr;
        }
    }
    out
}

fn restrict_vec_f64_into(vec_fine: &[[f64; 6]], coarse: &GeodeAmgLevel, out: &mut Vec<[f64; 6]>) {
    out.resize(coarse.num_nodes, [0.0; 6]);
    out.fill([0.0; 6]);
    let (Some(f2c), Some(r_blocks)) = (&coarse.fine_to_coarse, &coarse.r_blocks) else {
        return;
    };
    let (r_rows, r_cols) = (coarse.dof_dim, coarse.r_fine_dof);
    let stride = r_rows * r_cols;
    for (i, &vf) in vec_fine.iter().enumerate() {
        let c = f2c[i] as usize;
        let rb = &r_blocks[i * stride..(i + 1) * stride];
        for r in 0..r_rows {
            let mut acc = 0.0f64;
            for k in 0..r_cols {
                acc += f64::from(rb[r * r_cols + k]) * vf[k];
            }
            out[c][r] += acc;
        }
    }
}

fn prolongate_add_f64_into(
    vec_coarse: &[[f64; 6]],
    coarse: &GeodeAmgLevel,
    gain: f64,
    free_mask: &[bool],
    dst: &mut [[f64; 6]],
) {
    let (Some(f2c), Some(r_blocks)) = (&coarse.fine_to_coarse, &coarse.r_blocks) else {
        return;
    };
    let (r_rows, r_cols) = (coarse.dof_dim, coarse.r_fine_dof);
    let stride = r_rows * r_cols;
    for (i, &c) in f2c.iter().enumerate() {
        if !free_mask[i] {
            continue;
        }
        let vc = vec_coarse[c as usize];
        let rb = &r_blocks[i * stride..(i + 1) * stride];
        for k in 0..r_cols {
            let mut acc = 0.0f64;
            for r in 0..r_rows {
                acc += f64::from(rb[r * r_cols + k]) * vc[r];
            }
            dst[i][k] += gain * acc;
        }
    }
}

#[inline]
fn mask_stalk3_f64(v: [f64; 3], free: bool, fiber_kind: u8) -> [f64; 3] {
    if !free {
        [0.0; 3]
    } else if fiber_kind == GEODE_FIBER_SCALAR_FIELD {
        [v[0], 0.0, 0.0]
    } else {
        v
    }
}

pub(super) fn apply_symmetric_sheaf_filter_into(
    cache: &GeodeLevelCache,
    w_edge: (&[f32], &[f32]),
    flags: (bool, bool),
    v: &[[f64; 6]],
    out: &mut Vec<[f64; 6]>,
    lap: &mut Vec<[f64; 6]>,
) {
    let ((w_par_slice, w_perp_slice), (use_aniso, use_true_sheaf)) = (w_edge, flags);
    let lvl = &cache.level;
    let (n, d) = (v.len(), lvl.dof_dim);
    let dd = d * d;
    out.resize(n, [0.0; 6]);
    for i in 0..n {
        out[i] = if lvl.free_mask[i] {
            mat_d_mul_f64(lvl.block(&lvl.p_active, i), d, v[i])
        } else {
            [0.0; 6]
        };
    }
    if lvl.edges.is_empty() {
        return;
    }
    lap.resize(n, [0.0; 6]);
    lap.fill([0.0; 6]);
    let j_maps = lvl.j_src.as_deref().zip(lvl.j_dst.as_deref());
    for (idx, e) in lvl.edges.iter().enumerate() {
        let (i, j) = (e.src as usize, e.dst as usize);
        let (ui, uj) = if use_true_sheaf {
            (
                mat_d_mul_f64(lvl.block(&lvl.d_inv_sqrt, i), d, out[i]),
                mat_d_mul_f64(lvl.block(&lvl.d_inv_sqrt, j), d, out[j]),
            )
        } else {
            let (di, dj) = (
                f64::from(cache.inv_sqrt_deg[i]),
                f64::from(cache.inv_sqrt_deg[j]),
            );
            let (mut a, mut b) = ([0.0; 6], [0.0; 6]);
            for k in 0..d {
                (a[k], b[k]) = (out[i][k] * di, out[j][k] * dj);
            }
            (a, b)
        };
        let (wp, wt) = (f64::from(w_par_slice[idx]), f64::from(w_perp_slice[idx]));
        let w = f64::from(if use_true_sheaf {
            cache.edge_k_norm[idx]
        } else {
            e.stiffness.max(1e-12)
        });
        if let Some((j_src, j_dst)) = j_maps {
            let (js, jd) = (
                &j_src[idx * dd..(idx + 1) * dd],
                &j_dst[idx * dd..(idx + 1) * dd],
            );
            let (ji, jj) = (mat_d_mul_f64(js, d, ui), mat_d_mul_f64(jd, d, uj));
            let mut bv = [0.0f64; 6];
            for k in 0..d {
                bv[k] = ji[k] - jj[k];
            }
            let is_spatial = e.edge_kind != GEODE_EDGE_SCALAR_FLUX
                && e.edge_kind != GEODE_EDGE_FSI_COUPLE
                && dot3(e.edge_dir, e.edge_dir) > 0.25;
            let mut w_mb = [0.0f64; 6];
            if use_aniso && is_spatial {
                let eh = [
                    f64::from(e.edge_dir[0]),
                    f64::from(e.edge_dir[1]),
                    f64::from(e.edge_dir[2]),
                ];
                let p = bv[0] * eh[0] + bv[1] * eh[1] + bv[2] * eh[2];
                for a in 0..3 {
                    let b_par = p * eh[a];
                    w_mb[a] = w * (wp * b_par + wt * (bv[a] - b_par));
                }
                if d == 6 {
                    for a in 3..6 {
                        w_mb[a] = w * wt * bv[a];
                    }
                }
            } else {
                for k in 0..d {
                    w_mb[k] = w * wp * bv[k];
                }
            }
            let (li, lj) = (mat_d_t_mul_f64(js, d, w_mb), mat_d_t_mul_f64(jd, d, w_mb));
            for k in 0..d {
                lap[i][k] += li[k];
                lap[j][k] -= lj[k];
            }
            continue;
        }
        if e.edge_kind == GEODE_EDGE_FSI_COUPLE {
            let src_sc = lvl.fiber_kind[i] == GEODE_FIBER_SCALAR_FIELD;
            let sign = if src_sc { 1.0f64 } else { -1.0f64 };
            let ne = [
                sign * f64::from(e.edge_dir[0]),
                sign * f64::from(e.edge_dir[1]),
                sign * f64::from(e.edge_dir[2]),
            ];
            let diff0 = if src_sc {
                ui[0] - dot3_f64(ne, [uj[0], uj[1], uj[2]])
            } else {
                dot3_f64(ne, [ui[0], ui[1], ui[2]]) - uj[0]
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
                mat_d_mul_f64(lvl.block(&lvl.d_inv_sqrt, i), d, lap[i])
            } else {
                let inv_d = f64::from(cache.inv_sqrt_deg[i]);
                let mut dv = [0.0; 6];
                for k in 0..d {
                    dv[k] = lap[i][k] * inv_d;
                }
                dv
            };
            let mut v_new = [0.0; 6];
            for k in 0..d {
                v_new[k] = out[i][k] - delta[k];
            }
            out[i] = mat_d_mul_f64(lvl.block(&lvl.p_active, i), d, v_new);
        }
    }
}

fn apply_local_spd_into(
    cache: &GeodeLevelCache,
    v: &[[f64; 6]],
    is_smooth: bool,
    out: &mut Vec<[f64; 6]>,
) {
    let lvl = &cache.level;
    let (d, rank_scale, n) = (
        lvl.dof_dim,
        if is_smooth { 0.5f64 } else { 1.0f64 },
        v.len(),
    );
    out.resize(n, [0.0; 6]);
    for i in 0..n {
        if !lvl.free_mask[i] {
            out[i] = [0.0; 6];
            continue;
        }
        let pa = lvl.block(&lvl.p_active, i);
        let vi = mat_d_mul_f64(pa, d, v[i]);
        let (c_pol, c_rot) = if is_smooth {
            let cs = f64::from(cache.c_smooth0[i]);
            (cs, cs)
        } else {
            (
                f64::from(cache.c_diag0_pol[i]),
                f64::from(cache.c_diag0_rot[i]),
            )
        };
        let mut acc = [c_pol * vi[0], c_pol * vi[1], c_pol * vi[2], 0.0, 0.0, 0.0];
        if d == 6 {
            (acc[3], acc[4], acc[5]) = (c_rot * vi[3], c_rot * vi[4], c_rot * vi[5]);
        }
        for r in 0..4 {
            let ur = cache.u_basis[i][r];
            let u = [
                f64::from(ur[0]),
                f64::from(ur[1]),
                f64::from(ur[2]),
                f64::from(ur[3]),
                f64::from(ur[4]),
                f64::from(ur[5]),
            ];
            let coeff = rank_scale * f64::from(cache.c_rank[i][r]) * dot6_f64(u, vi);
            for k in 0..d {
                acc[k] += coeff * u[k];
            }
        }
        out[i] = mat_d_mul_f64(pa, d, acc);
    }
}

#[derive(Default)]
struct PolyScratch {
    us: Vec<Vec<[f64; 6]>>,
    w: Vec<[f64; 6]>,
    tmp: Vec<[f64; 6]>,
}

#[derive(Default)]
struct LevelApplyScratch {
    v_free: Vec<[f64; 6]>,
    v_phi: Vec<[f64; 6]>,
    diag_out: Vec<[f64; 6]>,
    sv: Vec<[f64; 6]>,
    prol_tmp: Vec<[f64; 6]>,
    prol_out: Vec<[f64; 6]>,
    mid: Vec<[f64; 6]>,
    lap: Vec<[f64; 6]>,
    smooth_raw: Vec<[f64; 6]>,
    coarse_in: Vec<[f64; 6]>,
    coarse_out: Vec<[f64; 6]>,
}

#[derive(Default)]
struct ApplyWorkScratch {
    levels: Vec<LevelApplyScratch>,
    poly: PolyScratch,
}

#[derive(Default)]
struct GeodeApplyScratch {
    r_proj: Vec<[f64; 3]>,
    r_tilde: Vec<[f64; 6]>,
    z_tilde: Vec<[f64; 6]>,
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
    pub c_diag0_pol: Vec<f32>,
    pub c_diag0_rot: Vec<f32>,
    pub c_smooth0: Vec<f32>,
    pub c_rank: Vec<[f32; 4]>,
    pub u_basis: Vec<[[f32; 6]; 4]>,
    pub coarse_gain: f32,
    pub inv_sqrt_deg: Vec<f32>,
    pub d_mom: Option<Vec<[f32; 3]>>,
}

/// Frozen, exact global Symmetric Positive-Definite (SPD) GEODE Head-1 operator.
#[derive(Clone, Debug)]
pub struct GeodeLinearOperator {
    pub(super) hyper: GeodeHyper,
    pub(super) free_mask: Vec<bool>,
    pub(super) fiber_kind: Vec<u8>,
    pub(super) nullspace_zero_mean: Option<Vec<bool>>,
    pub(super) d_inv_sqrt: Vec<[f32; 9]>,
    pub(super) rigid_pairs: Option<Vec<[u32; 2]>>,
    pub(super) r6_inv_sqrt: Option<Vec<[f32; 36]>>,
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
            scratch.r_tilde.resize(v_tilde.len(), [0.0; 6]);
            for (dst, src) in scratch.r_tilde.iter_mut().zip(v_tilde) {
                *dst = [
                    f64::from(src[0]),
                    f64::from(src[1]),
                    f64::from(src[2]),
                    0.0,
                    0.0,
                    0.0,
                ];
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
        v_tilde: &[[f64; 6]],
        out: &mut Vec<[f64; 6]>,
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
        v: &[[f64; 6]],
        out: &mut Vec<[f64; 6]>,
        levels: &mut [LevelApplyScratch],
        poly: &mut PolyScratch,
    ) {
        let Some((ls, rest)) = levels.split_first_mut() else {
            return;
        };
        let cache = &self.caches[lvl_idx];
        let lvl = &cache.level;
        let (n, d) = (lvl.num_nodes, lvl.dof_dim);
        let use_phi = self.hyper.use_phi_gating && lvl.d_mass.is_some();
        let eps = f64::from(self.hyper.spd_floor);
        ls.v_free.resize(n, [0.0; 6]);
        ls.v_phi.resize(n, [0.0; 6]);
        ls.diag_out.resize(n, [0.0; 6]);
        for i in 0..n {
            ls.v_free[i] = if lvl.free_mask[i] {
                mat_d_mul_f64(lvl.block(&lvl.p_active, i), d, v[i])
            } else {
                [0.0; 6]
            };
        }
        if use_phi {
            let one_m = 1.0 - eps;
            for i in 0..n {
                let vf = ls.v_free[i];
                ls.v_phi[i] = mat_d_mul_f64(lvl.block(&lvl.phi_blocks, i), d, vf);
                let mv = mat_d_mul_f64(lvl.block(&lvl.m_tilde, i), d, vf);
                for k in 0..d {
                    ls.diag_out[i][k] = eps * vf[k] + one_m * mv[k];
                }
            }
            apply_local_spd_into(cache, &ls.v_phi, false, &mut ls.mid);
            for i in 0..n {
                let pd = mat_d_mul_f64(lvl.block(&lvl.phi_blocks, i), d, ls.mid[i]);
                for k in 0..d {
                    ls.diag_out[i][k] += pd[k];
                }
            }
        } else {
            ls.v_phi.copy_from_slice(&ls.v_free);
            apply_local_spd_into(cache, &ls.v_phi, false, &mut ls.diag_out);
            for i in 0..n {
                for k in 0..d {
                    ls.diag_out[i][k] += eps * ls.v_phi[i][k];
                }
            }
        }

        let (aniso, true_sheaf) = (self.hyper.use_anisotropic_edge, self.hyper.use_true_sheaf);
        let we = (&cache.edge_w_par[..], &cache.edge_w_perp[..]);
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
                we,
                (aniso, true_sheaf),
                &ls.v_phi,
                &mut poly.us[0],
                &mut ls.lap,
            );
            for m in 1..m_ord {
                let (prev, cur) = poly.us.split_at_mut(m);
                apply_symmetric_sheaf_filter_into(
                    cache,
                    we,
                    (aniso, true_sheaf),
                    &prev[m - 1],
                    &mut cur[0],
                    &mut ls.lap,
                );
            }
            poly.w.resize(n, [0.0; 6]);
            poly.w.fill([0.0; 6]);
            for m in (0..m_ord).rev() {
                let alpha = f64::from(self.coarse_poly_alphas[m]);
                apply_local_spd_into(cache, &poly.us[m], true, &mut poly.tmp);
                for i in 0..n {
                    for k in 0..d {
                        poly.w[i][k] += alpha * poly.tmp[i][k];
                    }
                }
                apply_symmetric_sheaf_filter_into(
                    cache,
                    we,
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
                we,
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
                    let wp = (&cache.edge_w_prol[..], &cache.edge_w_prol[..]);
                    apply_symmetric_sheaf_filter_into(
                        cache,
                        wp,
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
                    ls.prol_tmp.resize(n, [0.0; 6]);
                    ls.prol_tmp.fill([0.0; 6]);
                    prolongate_add_f64_into(
                        &ls.coarse_out,
                        next_lvl,
                        1.0,
                        &lvl.free_mask,
                        &mut ls.prol_tmp,
                    );
                    apply_symmetric_sheaf_filter_into(
                        cache,
                        wp,
                        (false, true_sheaf),
                        &ls.prol_tmp,
                        &mut ls.prol_out,
                        &mut ls.lap,
                    );
                    for i in 0..n {
                        if lvl.free_mask[i] {
                            for k in 0..d {
                                ls.mid[i][k] += c_gain * ls.prol_out[i][k];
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
                we,
                (aniso, true_sheaf),
                &ls.mid,
                &mut ls.smooth_raw,
                &mut ls.lap,
            );
        }

        out.resize(n, [0.0; 6]);
        for i in 0..n {
            if !lvl.free_mask[i] {
                out[i] = [0.0; 6];
                continue;
            }
            let s_out = if use_phi {
                mat_d_mul_f64(lvl.block(&lvl.phi_blocks, i), d, ls.smooth_raw[i])
            } else {
                ls.smooth_raw[i]
            };
            let mut sum = [0.0; 6];
            for k in 0..d {
                sum[k] = ls.diag_out[i][k] + s_out[k];
            }
            out[i] = mat_d_mul_f64(lvl.block(&lvl.p_active, i), d, sum);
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
        if cnt > 0 {
            let mean = (sum / cnt as f64) as f32;
            for i in 0..n {
                if zm[i] && self.free_mask[i] {
                    dq[i * 3] -= mean;
                }
            }
        }
    }

    fn apply_physical_core(&self, scratch: &mut GeodeApplyScratch) {
        let n = self.free_mask.len();
        if let Some(zm) = &self.nullspace_zero_mean {
            let (mut s, mut c) = (0.0f64, 0usize);
            for i in 0..n.min(zm.len()) {
                if zm[i] && self.free_mask[i] {
                    s += scratch.r_proj[i][0];
                    c += 1;
                }
            }
            if c > 0 {
                let m = s / c as f64;
                for i in 0..n.min(zm.len()) {
                    if zm[i] && self.free_mask[i] {
                        scratch.r_proj[i][0] -= m;
                    }
                }
            }
        }
        scratch.r_tilde.resize(n, [0.0; 6]);
        for i in 0..n {
            if self.free_mask[i] {
                let rv = mask_stalk3_f64(scratch.r_proj[i], true, self.fiber_kind[i]);
                scratch.r_proj[i] = rv;
                let w = mat_d_mul_f64(&self.d_inv_sqrt[i], 3, [rv[0], rv[1], rv[2], 0.0, 0.0, 0.0]);
                let m = mask_stalk3_f64([w[0], w[1], w[2]], true, self.fiber_kind[i]);
                scratch.r_tilde[i] = [m[0], m[1], m[2], 0.0, 0.0, 0.0];
            } else {
                scratch.r_tilde[i] = [0.0; 6];
            }
        }
        if let (Some(pairs), Some(r6_list)) =
            (self.rigid_pairs.as_deref(), self.r6_inv_sqrt.as_deref())
        {
            for (&[li, ai], r6) in pairs.iter().zip(r6_list) {
                let (l, a) = (li as usize, ai as usize);
                if l < n && a < n && self.free_mask[l] && self.free_mask[a] {
                    let x6 = [
                        scratch.r_proj[l][0],
                        scratch.r_proj[l][1],
                        scratch.r_proj[l][2],
                        scratch.r_proj[a][0],
                        scratch.r_proj[a][1],
                        scratch.r_proj[a][2],
                    ];
                    let y6 = mat_d_mul_f64(r6, 6, x6);
                    scratch.r_tilde[l] = [y6[0], y6[1], y6[2], 0.0, 0.0, 0.0];
                    scratch.r_tilde[a] = [y6[3], y6[4], y6[5], 0.0, 0.0, 0.0];
                }
            }
        }
        self.apply_whitened_into(&scratch.r_tilde, &mut scratch.z_tilde, &mut scratch.work);
        for i in 0..n {
            scratch.r_proj[i] = if self.free_mask[i] {
                let zp = mat_d_mul_f64(&self.d_inv_sqrt[i], 3, scratch.z_tilde[i]);
                mask_stalk3_f64([zp[0], zp[1], zp[2]], true, self.fiber_kind[i])
            } else {
                [0.0; 3]
            };
        }
        if let (Some(pairs), Some(r6_list)) =
            (self.rigid_pairs.as_deref(), self.r6_inv_sqrt.as_deref())
        {
            for (&[li, ai], r6) in pairs.iter().zip(r6_list) {
                let (l, a) = (li as usize, ai as usize);
                if l < n && a < n && self.free_mask[l] && self.free_mask[a] {
                    let (zl, za) = (scratch.z_tilde[l], scratch.z_tilde[a]);
                    let y6 = mat_d_mul_f64(r6, 6, [zl[0], zl[1], zl[2], za[0], za[1], za[2]]);
                    scratch.r_proj[l] =
                        mask_stalk3_f64([y6[0], y6[1], y6[2]], true, self.fiber_kind[l]);
                    scratch.r_proj[a] =
                        mask_stalk3_f64([y6[3], y6[4], y6[5]], true, self.fiber_kind[a]);
                }
            }
        }
        if let Some(zm) = &self.nullspace_zero_mean {
            let active = |i: usize| zm[i] && self.free_mask[i];
            let m_len = n.min(zm.len());
            let (s, c) = (0..m_len)
                .filter(|&i| active(i))
                .fold((0.0f64, 0usize), |(s, c), i| {
                    (s + scratch.r_proj[i][0], c + 1)
                });
            if c > 0 {
                let mean = s / c as f64;
                for i in (0..m_len).filter(|&i| active(i)) {
                    scratch.r_proj[i][0] -= mean;
                }
            }
        }
    }

    /// Apply exact physical SPD preconditioner $z = \Pi_0 D^{-1/2} \tilde{P}_\theta(D^{-1/2} \Pi_0 r)$.
    pub fn apply_physical_f32(&self, r_phys: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let n = self.free_mask.len();
        let mut z_phys = vec![[0.0f32; 3]; n];
        with_apply_scratch(|scratch| {
            scratch.r_proj.resize(n, [0.0; 3]);
            scratch.r_proj.fill([0.0; 3]);
            for (dst, &src) in scratch.r_proj.iter_mut().zip(r_phys) {
                *dst = src.map(f64::from);
            }
            self.apply_physical_core(scratch);
            for (dst, &src) in z_phys.iter_mut().zip(&scratch.r_proj) {
                *dst = src.map(|v| v as f32);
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
            scratch.r_proj.resize(n, [0.0; 3]);
            for (i, dst) in scratch.r_proj.iter_mut().enumerate() {
                *dst = [r[i * 3], r[i * 3 + 1], r[i * 3 + 2]];
            }
            self.apply_physical_core(scratch);
            for (i, &src) in scratch.r_proj.iter().enumerate() {
                z_out[i * 3..i * 3 + 3].copy_from_slice(&src);
            }
        });
        Ok(())
    }
}
