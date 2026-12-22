//! GEODE 0002 Exact Global SPD Galerkin Symmetric Multiplicative V-Cycle Operator
//! (`GeodeLinearOperator`) and Track 9 2-Block SPD Saddle-Point Preconditioner
//! (`GeodeSaddlePointOperator`).
//!
//! Mirrors `GeodeLinearOperator`, `_assemble_coarsest_chol`, and `GeodeSaddlePointOperator` in
//! `geode/model.py`:
//! $$B_l = (2 W_l - W_l \hat{A}_l W_l) + \gamma_l (I - W_l \hat{A}_l) \tilde{P}_l B_{l+1} \tilde{P}_l^\top (I - \hat{A}_l W_l),$$
//! with exact FP64 free-node Cholesky direct solve at the coarsest level ($N_{\text{free}} d \le 96$)
//! and Level-0 outer congruence $S_0 B_0 S_0$.

mod scalar;

pub(crate) use scalar::ScalarFastOperator;
#[cfg(feature = "gpu")]
pub(crate) use scalar::ScalarLevelCache;

use crate::math::{cholesky_solve_f64_in_place, mat_d_mul_vec6};
use crate::sheaf_graph::SheafGaugeMap;
use crate::sheaf_rg::AmgLevel;
use crate::weights::{softplus_f32, GeodeWeights};
use kerf_sim::accel::{SaddlePreconditioner, SimSolveError, SimSolveResult, SpdOperator};
use std::cell::RefCell;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct LevelOpCache {
    pub level: AmgLevel,
    pub edge_pairs: Vec<(u32, u32)>,
    pub w_fused: Vec<f32>,
    pub s0_fused: Vec<f32>,
    pub a_diag: Vec<f32>,
    pub a_off: Vec<f32>,
    pub l_diag: Vec<f32>,
    pub prol_diag: Vec<f32>,
    pub prol_off: Vec<f32>,
    pub coarse_gain: f32,
    pub coarsest_chol: Option<Vec<f64>>,
    pub coarsest_free_idx: Option<Vec<usize>>,
}

impl LevelOpCache {
    #[inline]
    fn apply_a(&self, x: &[[f32; 6]], out: &mut [[f32; 6]]) {
        apply_fused_sparse_into(
            &self.a_diag,
            &self.a_off,
            &self.edge_pairs,
            self.level.dof_dim,
            x,
            out,
        );
    }

    #[inline]
    fn apply_l(&self, x: &[[f32; 6]], out: &mut [[f32; 6]]) {
        apply_fused_sparse_into(
            &self.l_diag,
            &self.a_off,
            &self.edge_pairs,
            self.level.dof_dim,
            x,
            out,
        );
    }

    #[inline]
    fn apply_prol(&self, x: &[[f32; 6]], out: &mut [[f32; 6]]) {
        apply_fused_sparse_into(
            &self.prol_diag,
            &self.prol_off,
            &self.edge_pairs,
            self.level.dof_dim,
            x,
            out,
        );
    }
}

#[derive(Default)]
struct LevelScratch {
    in_buf: Vec<[f32; 6]>,
    out_buf: Vec<[f32; 6]>,
    x1: Vec<[f32; 6]>,
    r1: Vec<[f32; 6]>,
    c_l: Vec<[f32; 6]>,
    tmp: Vec<[f32; 6]>,
}

impl LevelScratch {
    #[inline]
    fn ensure(&mut self, n: usize) {
        if self.in_buf.len() < n {
            self.in_buf.resize(n, [0.0; 6]);
            self.out_buf.resize(n, [0.0; 6]);
            self.x1.resize(n, [0.0; 6]);
            self.r1.resize(n, [0.0; 6]);
            self.c_l.resize(n, [0.0; 6]);
            self.tmp.resize(n, [0.0; 6]);
        }
    }
}

#[derive(Default)]
struct VcycleScratch {
    levels: Vec<LevelScratch>,
    r_ext: Vec<[f32; 3]>,
    z_phys: Vec<[f32; 3]>,
    v0: Vec<[f32; 6]>,
    z0: Vec<[f32; 6]>,
    chol_buf: Vec<f64>,
}

impl VcycleScratch {
    fn prepare(&mut self, caches: &[LevelOpCache]) {
        if self.levels.len() < caches.len() {
            self.levels.resize_with(caches.len(), LevelScratch::default);
        }
        for (sc, c) in self.levels.iter_mut().zip(caches) {
            sc.ensure(c.level.num_nodes);
        }
    }
}

thread_local! {
    static VCYCLE_SCRATCH: RefCell<VcycleScratch> = RefCell::new(VcycleScratch::default());
}

#[inline]
fn mat3_mul_v(b: &[f32], x: [f32; 6]) -> [f32; 6] {
    [
        b[0] * x[0] + b[1] * x[1] + b[2] * x[2],
        b[3] * x[0] + b[4] * x[1] + b[5] * x[2],
        b[6] * x[0] + b[7] * x[1] + b[8] * x[2],
        0.0,
        0.0,
        0.0,
    ]
}

#[inline]
fn apply_block_diag_into(blocks: &[f32], d: usize, x: &[[f32; 6]], out: &mut [[f32; 6]]) {
    let n = out.len();
    if d == 3 {
        for i in 0..n {
            out[i] = mat3_mul_v(&blocks[i * 9..i * 9 + 9], x[i]);
        }
    } else {
        for i in 0..n {
            out[i] = mat_d_mul_vec6(&blocks[i * 36..i * 36 + 36], 6, x[i]);
        }
    }
}

#[inline]
fn apply_fused_sparse_into(
    diag: &[f32],
    off: &[f32],
    pairs: &[(u32, u32)],
    d: usize,
    x: &[[f32; 6]],
    out: &mut [[f32; 6]],
) {
    apply_block_diag_into(diag, d, x, out);
    if d == 3 {
        for (ei, &(u_u32, v_u32)) in pairs.iter().enumerate() {
            let (u, v) = (u_u32 as usize, v_u32 as usize);
            let b = &off[ei * 9..ei * 9 + 9];
            let (xu, xv) = (x[u], x[v]);
            out[u][0] += b[0] * xv[0] + b[1] * xv[1] + b[2] * xv[2];
            out[u][1] += b[3] * xv[0] + b[4] * xv[1] + b[5] * xv[2];
            out[u][2] += b[6] * xv[0] + b[7] * xv[1] + b[8] * xv[2];
            out[v][0] += b[0] * xu[0] + b[3] * xu[1] + b[6] * xu[2];
            out[v][1] += b[1] * xu[0] + b[4] * xu[1] + b[7] * xu[2];
            out[v][2] += b[2] * xu[0] + b[5] * xu[1] + b[8] * xu[2];
        }
    } else {
        for (ei, &(u_u32, v_u32)) in pairs.iter().enumerate() {
            let (u, v) = (u_u32 as usize, v_u32 as usize);
            let b = &off[ei * 36..ei * 36 + 36];
            let (xu, xv) = (x[u], x[v]);
            for r in 0..6 {
                let (mut su, mut sv) = (0.0f32, 0.0f32);
                for c in 0..6 {
                    su += b[r * 6 + c] * xv[c];
                    sv += b[c * 6 + r] * xu[c];
                }
                out[u][r] += su;
                out[v][r] += sv;
            }
        }
    }
}

/// Exact whitened restriction $v_c = \sum_{i \in c} R_i v_i$ (`3->3`, `3->6`, or `6->6`).
fn restrict_into(v_fine: &[[f32; 6]], lvl_coarse: &AmgLevel, out: &mut [[f32; 6]]) {
    let nc = lvl_coarse.num_nodes;
    for slot in out.iter_mut().take(nc) {
        *slot = [0.0; 6];
    }
    let (Some(f2c), Some(rb)) = (&lvl_coarse.fine_to_coarse, &lvl_coarse.r_blocks) else {
        return;
    };
    let (dc, df) = (lvl_coarse.dof_dim, lvl_coarse.r_fine_dof);
    let stride = dc * df;
    for (i, (&c_u32, vf)) in f2c.iter().zip(v_fine).enumerate() {
        let c = c_u32 as usize;
        let r_blk = &rb[i * stride..(i + 1) * stride];
        for r in 0..dc {
            let mut acc = 0.0f32;
            for col in 0..df {
                acc += r_blk[r * df + col] * vf[col];
            }
            out[c][r] += acc;
        }
    }
}

/// Exact transpose adjoint prolongation $v_f = R_i^\top v_c[c(i)]$.
fn prolongate_into(v_coarse: &[[f32; 6]], lvl_coarse: &AmgLevel, out: &mut [[f32; 6]]) {
    let (Some(f2c), Some(rb)) = (&lvl_coarse.fine_to_coarse, &lvl_coarse.r_blocks) else {
        return;
    };
    let (dc, df) = (lvl_coarse.dof_dim, lvl_coarse.r_fine_dof);
    let stride = dc * df;
    for (i, &c_u32) in f2c.iter().enumerate() {
        let vc = v_coarse[c_u32 as usize];
        let r_blk = &rb[i * stride..(i + 1) * stride];
        let mut acc = [0.0f32; 6];
        for r in 0..dc {
            let vr = vc[r];
            for col in 0..df {
                acc[col] += r_blk[r * df + col] * vr;
            }
        }
        out[i] = acc;
    }
}

/// Frozen, strictly residual-free, exact global SPD Adaptive-RG Galerkin V-Cycle operator
/// implementing [`kerf_sim::accel::SpdOperator`].
#[derive(Clone, Debug)]
pub struct GeodeLinearOperator {
    pub(crate) weights: Arc<GeodeWeights>,
    pub(crate) caches: Vec<LevelOpCache>,
    pub(crate) scalar_fast: Option<ScalarFastOperator>,
    pub(crate) gauge_map: Option<SheafGaugeMap>,
    pub(crate) rigid_pairs: Option<Vec<[u32; 2]>>,
    pub(crate) r6_inv_sqrt: Option<Vec<[f32; 36]>>,
    pub(crate) nullspace_zero_mean: Option<Vec<bool>>,
    pub(crate) external_6dof: bool,
}

impl GeodeLinearOperator {
    pub fn num_levels(&self) -> usize {
        self.caches.len()
    }

    pub fn external_dof_count(&self) -> usize {
        if let Some(gm) = &self.gauge_map {
            gm.num_ext_nodes * if gm.is_native_6dof { 6 } else { 3 }
        } else if self.external_6dof {
            self.caches.first().map_or(0, |c| c.level.num_nodes * 6)
        } else {
            self.caches.first().map_or(0, |c| c.level.num_nodes * 3)
        }
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&mut VcycleScratch) -> R) -> R {
        VCYCLE_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                guard.prepare(&self.caches);
                f(&mut guard)
            } else {
                let mut local = VcycleScratch::default();
                local.prepare(&self.caches);
                f(&mut local)
            }
        })
    }

    pub(crate) fn apply_whitened_level0(&self, v: &[[f32; 6]]) -> Vec<[f32; 6]> {
        if self.caches.is_empty() {
            return Vec::new();
        }
        let n0 = self.caches[0].level.num_nodes;
        self.with_scratch(|sc| {
            self.apply_whitened_level0_into(v, sc);
            sc.z0[..n0].to_vec()
        })
    }

    fn apply_whitened_level0_into(&self, v: &[[f32; 6]], sc: &mut VcycleScratch) {
        let c0 = &self.caches[0];
        let (n0, d0) = (c0.level.num_nodes, c0.level.dof_dim);
        if sc.z0.len() < n0 {
            sc.z0.resize(n0, [0.0; 6]);
        }
        apply_block_diag_into(&c0.s0_fused, d0, &v[..n0], &mut sc.levels[0].in_buf[..n0]);
        if self.weights.cfg.use_multiplicative_vcycle {
            self.apply_vcycle_level_into(0, sc);
        } else {
            self.apply_additive_level_into(0, sc);
        }
        apply_block_diag_into(
            &c0.s0_fused,
            d0,
            &sc.levels[0].out_buf[..n0],
            &mut sc.z0[..n0],
        );
    }

    fn apply_coarsest_chol_into(&self, lvl_idx: usize, sc: &mut VcycleScratch) {
        let cache = &self.caches[lvl_idx];
        let lvl = &cache.level;
        let (n, d) = (lvl.num_nodes, lvl.dof_dim);
        let ls = &mut sc.levels[lvl_idx];
        for slot in ls.out_buf.iter_mut().take(n) {
            *slot = [0.0; 6];
        }
        let (Some(chol), Some(free_idx)) = (
            cache.coarsest_chol.as_deref(),
            cache.coarsest_free_idx.as_deref(),
        ) else {
            return;
        };
        let m_f = free_idx.len() * d;
        if sc.chol_buf.len() < m_f {
            sc.chol_buf.resize(m_f, 0.0);
        }
        for (fi, &node) in free_idx.iter().enumerate() {
            let va = mat_d_mul_vec6(lvl.block(&lvl.p_active, node), d, ls.in_buf[node]);
            for a in 0..d {
                sc.chol_buf[fi * d + a] = f64::from(va[a]);
            }
        }
        cholesky_solve_f64_in_place(chol, &mut sc.chol_buf, m_f);
        for (fi, &node) in free_idx.iter().enumerate() {
            let mut v = [0.0f32; 6];
            for a in 0..d {
                v[a] = sc.chol_buf[fi * d + a] as f32;
            }
            ls.out_buf[node] = mat_d_mul_vec6(lvl.block(&lvl.p_active, node), d, v);
        }
    }

    fn apply_sym_smooth_into(cache: &LevelOpCache, ls: &mut LevelScratch) {
        let (n, d) = (cache.level.num_nodes, cache.level.dof_dim);
        apply_block_diag_into(&cache.w_fused, d, &ls.in_buf[..n], &mut ls.x1[..n]);
        cache.apply_a(&ls.x1[..n], &mut ls.tmp[..n]);
        for i in 0..n {
            for a in 0..d {
                ls.r1[i][a] = ls.in_buf[i][a] - ls.tmp[i][a];
            }
        }
        apply_block_diag_into(&cache.w_fused, d, &ls.r1[..n], &mut ls.tmp[..n]);
        for i in 0..n {
            for a in 0..d {
                ls.out_buf[i][a] = ls.x1[i][a] + ls.tmp[i][a];
            }
        }
    }

    fn apply_coarsest_poly_into(&self, lvl_idx: usize, sc: &mut VcycleScratch) {
        let cache = &self.caches[lvl_idx];
        let (n, d) = (cache.level.num_nodes, cache.level.dof_dim);
        let poly_logits = &self.weights.coarse_poly_logits;
        let ls = &mut sc.levels[lvl_idx];
        if poly_logits.is_empty() || cache.edge_pairs.is_empty() {
            Self::apply_sym_smooth_into(cache, ls);
            return;
        }
        let m_ord = poly_logits.len();
        let mut us: Vec<Vec<[f32; 6]>> = Vec::with_capacity(m_ord);
        let mut cur = ls.in_buf[..n].to_vec();
        let mut au = vec![[0.0f32; 6]; n];
        for _ in 0..m_ord {
            cache.apply_a(&cur, &mut au);
            for i in 0..n {
                for a in 0..d {
                    cur[i][a] -= 0.45 * au[i][a];
                }
            }
            us.push(cur.clone());
        }
        ls.c_l[..n].fill([0.0; 6]);
        for m in (0..m_ord).rev() {
            let am = softplus_f32(poly_logits[m]);
            apply_block_diag_into(&cache.w_fused, d, &us[m], &mut ls.tmp[..n]);
            for i in 0..n {
                for a in 0..d {
                    ls.c_l[i][a] += am * ls.tmp[i][a];
                }
            }
            cache.apply_a(&ls.c_l[..n], &mut ls.tmp[..n]);
            for i in 0..n {
                for a in 0..d {
                    ls.c_l[i][a] -= 0.45 * ls.tmp[i][a];
                }
            }
        }
        apply_block_diag_into(&cache.w_fused, d, &ls.in_buf[..n], &mut ls.tmp[..n]);
        for i in 0..n {
            for a in 0..d {
                ls.out_buf[i][a] = ls.tmp[i][a] + ls.c_l[i][a];
            }
        }
    }

    fn apply_vcycle_level_into(&self, lvl_idx: usize, sc: &mut VcycleScratch) {
        let cache = &self.caches[lvl_idx];
        let cfg = &self.weights.cfg;
        let (n, d) = (cache.level.num_nodes, cache.level.dof_dim);
        let is_coarsest = (lvl_idx + 1 == self.caches.len()) || !cfg.use_multigrid;
        if is_coarsest {
            if cache.coarsest_chol.is_some() {
                self.apply_coarsest_chol_into(lvl_idx, sc);
            } else if cfg.use_multigrid && lvl_idx > 0 {
                self.apply_coarsest_poly_into(lvl_idx, sc);
            } else {
                Self::apply_sym_smooth_into(cache, &mut sc.levels[lvl_idx]);
            }
            return;
        }

        // Pre-smooth: x1 = W_l v, r1 = v - A_hat_l x1
        {
            let ls = &mut sc.levels[lvl_idx];
            apply_block_diag_into(&cache.w_fused, d, &ls.in_buf[..n], &mut ls.x1[..n]);
            cache.apply_a(&ls.x1[..n], &mut ls.tmp[..n]);
            for i in 0..n {
                for a in 0..d {
                    ls.r1[i][a] = ls.in_buf[i][a] - ls.tmp[i][a];
                }
            }
        }

        // Restrict: v_c = P_tilde_l^T r1
        let next_lvl = &self.caches[lvl_idx + 1].level;
        let use_prol = !cache.prol_diag.is_empty();
        {
            let (left, right) = sc.levels.split_at_mut(lvl_idx + 1);
            let ls = &mut left[lvl_idx];
            let ls_next = &mut right[0];
            if use_prol {
                cache.apply_prol(&ls.r1[..n], &mut ls.tmp[..n]);
                restrict_into(&ls.tmp[..n], next_lvl, &mut ls_next.in_buf);
            } else {
                restrict_into(&ls.r1[..n], next_lvl, &mut ls_next.in_buf);
            }
        }

        self.apply_vcycle_level_into(lvl_idx + 1, sc);

        // Prolongate: c_l = gamma_l P_tilde_l u_c
        let cg = cache.coarse_gain;
        {
            let (left, right) = sc.levels.split_at_mut(lvl_idx + 1);
            let ls = &mut left[lvl_idx];
            let ls_next = &right[0];
            if use_prol {
                prolongate_into(&ls_next.out_buf, next_lvl, &mut ls.tmp[..n]);
                cache.apply_prol(&ls.tmp[..n], &mut ls.c_l[..n]);
            } else {
                prolongate_into(&ls_next.out_buf, next_lvl, &mut ls.c_l[..n]);
            }
            for c_row in ls.c_l.iter_mut().take(n) {
                for v in c_row.iter_mut().take(d) {
                    *v *= cg;
                }
            }
        }

        // Post-smooth: x_out = x1 + c_l + W_l (r1 - A_hat_l c_l)
        let ls = &mut sc.levels[lvl_idx];
        cache.apply_a(&ls.c_l[..n], &mut ls.tmp[..n]);
        for i in 0..n {
            for a in 0..d {
                ls.r1[i][a] -= ls.tmp[i][a];
            }
        }
        apply_block_diag_into(&cache.w_fused, d, &ls.r1[..n], &mut ls.tmp[..n]);
        for i in 0..n {
            for a in 0..d {
                ls.out_buf[i][a] = ls.x1[i][a] + ls.c_l[i][a] + ls.tmp[i][a];
            }
        }
    }

    fn apply_additive_level_into(&self, lvl_idx: usize, sc: &mut VcycleScratch) {
        let cache = &self.caches[lvl_idx];
        let cfg = &self.weights.cfg;
        let (n, d) = (cache.level.num_nodes, cache.level.dof_dim);
        let is_coarsest = (lvl_idx + 1 == self.caches.len()) || !cfg.use_multigrid;
        if is_coarsest {
            if cache.coarsest_chol.is_some() {
                self.apply_coarsest_chol_into(lvl_idx, sc);
            } else {
                self.apply_coarsest_poly_into(lvl_idx, sc);
            }
            return;
        }
        {
            let ls = &mut sc.levels[lvl_idx];
            apply_block_diag_into(&cache.w_fused, d, &ls.in_buf[..n], &mut ls.x1[..n]);
            cache.apply_l(&ls.in_buf[..n], &mut ls.tmp[..n]);
            for i in 0..n {
                for a in 0..d {
                    ls.r1[i][a] = ls.in_buf[i][a] - ls.tmp[i][a];
                }
            }
            apply_block_diag_into(&cache.w_fused, d, &ls.r1[..n], &mut ls.c_l[..n]);
        }
        let next_lvl = &self.caches[lvl_idx + 1].level;
        let use_prol = !cache.prol_diag.is_empty();
        {
            let (left, right) = sc.levels.split_at_mut(lvl_idx + 1);
            let ls = &mut left[lvl_idx];
            let ls_next = &mut right[0];
            if use_prol {
                cache.apply_prol(&ls.r1[..n], &mut ls.tmp[..n]);
                restrict_into(&ls.tmp[..n], next_lvl, &mut ls_next.in_buf);
            } else {
                restrict_into(&ls.r1[..n], next_lvl, &mut ls_next.in_buf);
            }
        }
        self.apply_additive_level_into(lvl_idx + 1, sc);
        let cg = cache.coarse_gain;
        let (left, right) = sc.levels.split_at_mut(lvl_idx + 1);
        let ls = &mut left[lvl_idx];
        let ls_next = &right[0];
        if use_prol {
            prolongate_into(&ls_next.out_buf, next_lvl, &mut ls.r1[..n]);
            cache.apply_prol(&ls.r1[..n], &mut ls.tmp[..n]);
        } else {
            prolongate_into(&ls_next.out_buf, next_lvl, &mut ls.tmp[..n]);
        }
        for i in 0..n {
            for a in 0..d {
                ls.c_l[i][a] += cg * ls.tmp[i][a];
            }
        }
        cache.apply_l(&ls.c_l[..n], &mut ls.tmp[..n]);
        for i in 0..n {
            for a in 0..d {
                ls.out_buf[i][a] = ls.x1[i][a] + (ls.c_l[i][a] - ls.tmp[i][a]);
            }
        }
    }

    pub(crate) fn project_zero_mean_3(&self, v: &mut [[f32; 3]]) {
        let Some(zm) = &self.nullspace_zero_mean else {
            return;
        };
        let free = match &self.gauge_map {
            Some(gm) => gm.ext_free_mask.as_slice(),
            None => self.caches[0].level.free_mask.as_slice(),
        };
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        for (i, (&z, &f)) in zm.iter().zip(free).enumerate() {
            if z && f && i < v.len() {
                sum += f64::from(v[i][0]);
                cnt += 1;
            }
        }
        if cnt == 0 {
            return;
        }
        let mean = (sum / cnt as f64) as f32;
        for (i, (&z, &f)) in zm.iter().zip(free).enumerate() {
            if z && f && i < v.len() {
                v[i][0] -= mean;
            }
        }
    }

    pub(crate) fn whiten_3_into(&self, r_ext: &[[f32; 3]], out: &mut [[f32; 6]]) {
        let lvl0 = &self.caches[0].level;
        let n0 = lvl0.num_nodes;
        if let Some(gm) = &self.gauge_map {
            let rg = gm.pack_force(r_ext);
            for i in 0..n0 {
                out[i] = mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 6, rg[i]);
            }
            return;
        }
        for i in 0..n0 {
            let v = [r_ext[i][0], r_ext[i][1], r_ext[i][2], 0.0, 0.0, 0.0];
            out[i] = mat3_mul_v(&lvl0.d_inv_sqrt[i * 9..i * 9 + 9], v);
        }
        if let (Some(pairs), Some(r6_inv)) = (&self.rigid_pairs, &self.r6_inv_sqrt) {
            for (&[li, ai], blk) in pairs.iter().zip(r6_inv) {
                let (l, a) = (li as usize, ai as usize);
                if l < r_ext.len() && a < r_ext.len() {
                    let v6 = [
                        r_ext[l][0],
                        r_ext[l][1],
                        r_ext[l][2],
                        r_ext[a][0],
                        r_ext[a][1],
                        r_ext[a][2],
                    ];
                    let t6 = mat_d_mul_vec6(blk, 6, v6);
                    out[l] = [t6[0], t6[1], t6[2], 0.0, 0.0, 0.0];
                    out[a] = [t6[3], t6[4], t6[5], 0.0, 0.0, 0.0];
                }
            }
        }
    }

    pub(crate) fn whiten_3(&self, r_ext: &[[f32; 3]]) -> Vec<[f32; 6]> {
        let mut out = vec![[0.0f32; 6]; self.caches[0].level.num_nodes];
        self.whiten_3_into(r_ext, &mut out);
        out
    }

    pub(crate) fn unwhiten_3_into(&self, z_tilde: &[[f32; 6]], out: &mut [[f32; 3]]) {
        let lvl0 = &self.caches[0].level;
        let n0 = lvl0.num_nodes;
        if let Some(gm) = &self.gauge_map {
            let zg: Vec<[f32; 6]> = (0..n0)
                .map(|i| mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 6, z_tilde[i]))
                .collect();
            let unpacked = gm.unpack_disp(&zg);
            out[..unpacked.len()].copy_from_slice(&unpacked);
            return;
        }
        for i in 0..n0 {
            let u = mat3_mul_v(&lvl0.d_inv_sqrt[i * 9..i * 9 + 9], z_tilde[i]);
            let p = mat3_mul_v(&lvl0.p_active[i * 9..i * 9 + 9], u);
            out[i] = [p[0], p[1], p[2]];
        }
        if let (Some(pairs), Some(r6_inv)) = (&self.rigid_pairs, &self.r6_inv_sqrt) {
            for (&[li, ai], blk) in pairs.iter().zip(r6_inv) {
                let (l, a) = (li as usize, ai as usize);
                if l < out.len() && a < out.len() {
                    let v6 = [
                        z_tilde[l][0],
                        z_tilde[l][1],
                        z_tilde[l][2],
                        z_tilde[a][0],
                        z_tilde[a][1],
                        z_tilde[a][2],
                    ];
                    let u6 = mat_d_mul_vec6(blk, 6, v6);
                    out[l] = if lvl0.free_mask[l] {
                        [u6[0], u6[1], u6[2]]
                    } else {
                        [0.0; 3]
                    };
                    out[a] = if lvl0.free_mask[a] {
                        [u6[3], u6[4], u6[5]]
                    } else {
                        [0.0; 3]
                    };
                }
            }
        }
    }

    fn run_whitened_v0(&self, sc: &mut VcycleScratch) {
        let c0 = &self.caches[0];
        let (n0, d0) = (c0.level.num_nodes, c0.level.dof_dim);
        if sc.z0.len() < n0 {
            sc.z0.resize(n0, [0.0; 6]);
        }
        apply_block_diag_into(
            &c0.s0_fused,
            d0,
            &sc.v0[..n0],
            &mut sc.levels[0].in_buf[..n0],
        );
        if self.weights.cfg.use_multiplicative_vcycle {
            self.apply_vcycle_level_into(0, sc);
        } else {
            self.apply_additive_level_into(0, sc);
        }
        apply_block_diag_into(
            &c0.s0_fused,
            d0,
            &sc.levels[0].out_buf[..n0],
            &mut sc.z0[..n0],
        );
    }

    pub(crate) fn unwhiten_3(&self, z_tilde: &[[f32; 6]]) -> Vec<[f32; 3]> {
        let n_ext = self
            .gauge_map
            .as_ref()
            .map_or(self.caches[0].level.num_nodes, |g| g.num_ext_nodes);
        let mut out = vec![[0.0f32; 3]; n_ext];
        self.unwhiten_3_into(z_tilde, &mut out);
        out
    }
}

impl SpdOperator for GeodeLinearOperator {
    #[cfg(feature = "gpu")]
    fn solve_scalar_system(
        &self,
        system: &kerf_sim::accel::SparseSpdScalarSystem,
        rhs: &[f64],
        x_out: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> Option<kerf_sim::accel::ScalarPcgResult> {
        let grounded = self.nullspace_zero_mean.is_none();
        let cycle = self.scalar_fast.as_ref().filter(|_| grounded)?;
        crate::gpu::solve::solve_scalar(system, cycle, &self.weights, rhs, x_out, tol, max_iters)
    }

    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        let expected = self.external_dof_count();
        if r.len() != z_out.len() {
            return Err(SimSolveError::InvalidInput(format!(
                "GeodeLinearOperator slice length mismatch: r={}, z_out={}",
                r.len(),
                z_out.len()
            )));
        }
        if expected == 0 && r.is_empty() {
            return Ok(());
        }
        let lvl0 = &self.caches[0].level;
        let n0 = lvl0.num_nodes;
        if let Some(sf) = &self.scalar_fast {
            let stride = ScalarFastOperator::stride_of(r.len(), n0, expected)?;
            sf.apply_physical_strided(
                &self.weights,
                self.nullspace_zero_mean.as_deref(),
                &lvl0.free_mask,
                r,
                z_out,
                stride,
            );
            return Ok(());
        }
        if r.len() != expected {
            return Err(SimSolveError::InvalidInput(format!(
                "GeodeLinearOperator slice length mismatch: got ({}, {}), expected {expected}",
                r.len(),
                z_out.len()
            )));
        }
        if self.external_6dof {
            let ang_scale = self
                .gauge_map
                .as_ref()
                .filter(|gm| gm.is_native_6dof)
                .map(|gm| gm.ext_ang_scale.as_slice());
            let inv_r_at = |i: usize| {
                ang_scale
                    .and_then(|s| s.get(i).copied())
                    .map_or(1.0, |rv| 1.0 / rv.max(1e-8))
            };
            self.with_scratch(|sc| {
                if sc.v0.len() < n0 {
                    sc.v0.resize(n0, [0.0; 6]);
                }
                for (i, dst) in sc.v0.iter_mut().enumerate().take(n0) {
                    let (b, inv_r) = (i * 6, inv_r_at(i));
                    let v = [
                        r[b] as f32,
                        r[b + 1] as f32,
                        r[b + 2] as f32,
                        r[b + 3] as f32 * inv_r,
                        r[b + 4] as f32 * inv_r,
                        r[b + 5] as f32 * inv_r,
                    ];
                    *dst = mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 6, v);
                }
                self.run_whitened_v0(sc);
                for (i, &z_i) in sc.z0.iter().enumerate().take(n0) {
                    let u = mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 6, z_i);
                    let p = mat_d_mul_vec6(lvl0.block(&lvl0.p_active, i), 6, u);
                    let (b, inv_r) = (i * 6, inv_r_at(i));
                    for a in 0..3 {
                        z_out[b + a] = f64::from(p[a]);
                        z_out[b + 3 + a] = f64::from(p[3 + a] * inv_r);
                    }
                }
            });
            return Ok(());
        }

        let n_ext = expected / 3;
        self.with_scratch(|sc| {
            if sc.r_ext.len() < n_ext {
                sc.r_ext.resize(n_ext, [0.0; 3]);
                sc.z_phys.resize(n_ext, [0.0; 3]);
            }
            if sc.v0.len() < n0 {
                sc.v0.resize(n0, [0.0; 6]);
            }
            for i in 0..n_ext {
                sc.r_ext[i] = [r[i * 3] as f32, r[i * 3 + 1] as f32, r[i * 3 + 2] as f32];
            }
            self.project_zero_mean_3(&mut sc.r_ext[..n_ext]);
            self.whiten_3_into(&sc.r_ext[..n_ext], &mut sc.v0[..n0]);
            self.run_whitened_v0(sc);
            self.unwhiten_3_into(&sc.z0[..n0], &mut sc.z_phys[..n_ext]);
            self.project_zero_mean_3(&mut sc.z_phys[..n_ext]);
            for i in 0..n_ext {
                z_out[i * 3] = f64::from(sc.z_phys[i][0]);
                z_out[i * 3 + 1] = f64::from(sc.z_phys[i][1]);
                z_out[i * 3 + 2] = f64::from(sc.z_phys[i][2]);
            }
        });
        Ok(())
    }
}

/// Track 9/20 Exact 2-Block SPD Schur-Complement Saddle-Point Preconditioner sharing ONE
/// residual-free GEODE 0004 weight set across primal (`op_primal`) and dual (`op_dual`) blocks.
pub struct GeodeSaddlePointOperator {
    pub op_primal: GeodeLinearOperator,
    pub op_dual: GeodeLinearOperator,
    dual_scalar_nodes: usize,
}

impl GeodeSaddlePointOperator {
    pub fn new(
        op_primal: GeodeLinearOperator,
        op_dual: GeodeLinearOperator,
        dual_scalar_nodes: usize,
    ) -> Self {
        Self {
            op_primal,
            op_dual,
            dual_scalar_nodes,
        }
    }
}

impl SaddlePreconditioner for GeodeSaddlePointOperator {
    fn apply_saddle(
        &self,
        r_u: &[f64],
        r_p: &[f64],
        z_u: &mut [f64],
        z_p: &mut [f64],
    ) -> SimSolveResult<()> {
        self.op_primal.apply_spd(r_u, z_u)?;
        if r_p.len() == self.dual_scalar_nodes
            && z_p.len() == self.dual_scalar_nodes
            && self.op_dual.scalar_fast.is_none()
            && self.op_dual.external_dof_count() == self.dual_scalar_nodes * 3
        {
            let mut r_pad = vec![0.0f64; self.dual_scalar_nodes * 3];
            let mut z_pad = vec![0.0f64; self.dual_scalar_nodes * 3];
            for (i, &rp) in r_p.iter().enumerate() {
                r_pad[i * 3] = rp;
            }
            self.op_dual.apply_spd(&r_pad, &mut z_pad)?;
            for (i, zp) in z_p.iter_mut().enumerate() {
                *zp = z_pad[i * 3];
            }
            return Ok(());
        }
        self.op_dual.apply_spd(r_p, z_p)
    }
}
