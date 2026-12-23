//! Track 21 — Native Grade-0 1-DOF Compact Scalar V-Cycle Fast Path.
//!
//! For pure Grade-0 scalar graphs (Volumetric Radiative VEF, Curved Mesh/Tet SSS, Multi-Room
//! Acoustic Diffusion, Eulerian Fluid Pressure, and Saddle-Point dual Schur blocks), every 3×3
//! sheaf block has non-zero energy strictly in lane `(0, 0)`. Compacting those blocks into flat
//! `f32` scalars cuts V-cycle memory traffic and FLOPs by **9×** while reproducing the full
//! 3-DOF multiplicative/additive V-cycle to floating-point precision and accepting both native
//! 1-DOF (`len == N`) and padded 3-DOF (`len == 3 * N`) vectors with zero padding allocations.

use super::LevelOpCache;
use crate::generated::GEODE_FIBER_SCALAR_FIELD;
use crate::math::cholesky_solve_f64_in_place;
use crate::weights::{softplus_f32, GeodeWeights};
use kerf_sim::accel::{SimSolveError, SimSolveResult};
use std::cell::RefCell;

#[derive(Clone, Debug)]
pub(crate) struct ScalarLevelCache {
    pub num_nodes: usize,
    pub edge_pairs: Vec<(u32, u32)>,
    pub w_fused: Vec<f32>,
    pub s0_fused: Vec<f32>,
    pub a_diag: Vec<f32>,
    pub a_off: Vec<f32>,
    pub l_diag: Vec<f32>,
    pub prol_diag: Vec<f32>,
    pub prol_off: Vec<f32>,
    pub d_inv_sqrt: Vec<f32>,
    pub p_active: Vec<f32>,
    pub fine_to_coarse: Option<Vec<u32>>,
    pub r_scalar: Option<Vec<f32>>,
    pub coarse_gain: f32,
    pub coarsest_chol_1d: Option<Vec<f64>>,
    pub coarsest_free_idx: Option<Vec<usize>>,
}

#[derive(Default)]
struct ScalarLevelScratch {
    in_buf: Vec<f32>,
    out_buf: Vec<f32>,
    x1: Vec<f32>,
    r1: Vec<f32>,
    c_l: Vec<f32>,
    tmp: Vec<f32>,
}

impl ScalarLevelScratch {
    #[inline]
    fn ensure(&mut self, n: usize) {
        if self.in_buf.len() < n {
            self.in_buf.resize(n, 0.0);
            self.out_buf.resize(n, 0.0);
            self.x1.resize(n, 0.0);
            self.r1.resize(n, 0.0);
            self.c_l.resize(n, 0.0);
            self.tmp.resize(n, 0.0);
        }
    }
}

#[derive(Default)]
struct ScalarVcycleScratch {
    levels: Vec<ScalarLevelScratch>,
    r_ext: Vec<f32>,
    z_phys: Vec<f32>,
    v0: Vec<f32>,
    z0: Vec<f32>,
    chol_buf: Vec<f64>,
}

impl ScalarVcycleScratch {
    fn prepare(&mut self, levels: &[ScalarLevelCache]) {
        if self.levels.len() < levels.len() {
            self.levels
                .resize_with(levels.len(), ScalarLevelScratch::default);
        }
        for (sc, c) in self.levels.iter_mut().zip(levels) {
            sc.ensure(c.num_nodes);
        }
    }
}

thread_local! {
    static SCALAR_SCRATCH: RefCell<ScalarVcycleScratch> = RefCell::new(ScalarVcycleScratch::default());
}

#[inline]
fn apply_sparse_1d(diag: &[f32], off: &[f32], pairs: &[(u32, u32)], x: &[f32], out: &mut [f32]) {
    let n = out.len();
    for i in 0..n {
        out[i] = diag[i] * x[i];
    }
    for (ei, &(u_u32, v_u32)) in pairs.iter().enumerate() {
        let (u, v) = (u_u32 as usize, v_u32 as usize);
        let b = off[ei];
        out[u] += b * x[v];
        out[v] += b * x[u];
    }
}

#[inline]
fn restrict_1d(v_fine: &[f32], lvl_coarse: &ScalarLevelCache, out: &mut [f32]) {
    let nc = lvl_coarse.num_nodes;
    out[..nc].fill(0.0);
    let (Some(f2c), Some(rs)) = (&lvl_coarse.fine_to_coarse, &lvl_coarse.r_scalar) else {
        return;
    };
    for ((&c_u32, &rw), &vf) in f2c.iter().zip(rs).zip(v_fine) {
        out[c_u32 as usize] += rw * vf;
    }
}

#[inline]
fn prolongate_1d(v_coarse: &[f32], lvl_coarse: &ScalarLevelCache, out: &mut [f32]) {
    let (Some(f2c), Some(rs)) = (&lvl_coarse.fine_to_coarse, &lvl_coarse.r_scalar) else {
        return;
    };
    for (dst, (&c_u32, &rw)) in out.iter_mut().zip(f2c.iter().zip(rs)) {
        *dst = rw * v_coarse[c_u32 as usize];
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ScalarFastOperator {
    pub levels: Vec<ScalarLevelCache>,
}

impl ScalarFastOperator {
    /// Build a compact 1-DOF fast operator when every level is a pure Grade-0 `ScalarField`
    /// hierarchy with 3×3 blocks (zero coupling outside lane 0).
    pub fn try_from_caches(caches: &[LevelOpCache]) -> Option<Self> {
        if caches.is_empty() {
            return None;
        }
        for c in caches {
            if c.level.dof_dim != 3
                || !c
                    .level
                    .fiber_kind
                    .iter()
                    .all(|&fk| fk == GEODE_FIBER_SCALAR_FIELD)
            {
                return None;
            }
        }
        let mut levels = Vec::with_capacity(caches.len());
        for c in caches {
            let n = c.level.num_nodes;
            let ne = c.edge_pairs.len();
            let extract_n = |src: &[f32]| -> Vec<f32> {
                if src.len() < n * 9 {
                    return Vec::new();
                }
                (0..n).map(|i| src[i * 9]).collect()
            };
            let extract_e = |src: &[f32]| -> Vec<f32> {
                if src.len() < ne * 9 {
                    return Vec::new();
                }
                (0..ne).map(|e| src[e * 9]).collect()
            };
            let r_scalar = c.level.r_blocks.as_ref().map(|rb| {
                let nf = c.level.fine_to_coarse.as_ref().map_or(0, Vec::len);
                (0..nf).map(|i| rb[i * 9]).collect()
            });
            let coarsest_chol_1d = match (&c.coarsest_chol, &c.coarsest_free_idx) {
                (Some(chol), Some(free_idx)) => {
                    let nf = free_idx.len();
                    let m3 = nf * 3;
                    let mut c1 = vec![0.0f64; nf * nf];
                    for r in 0..nf {
                        for col in 0..=r {
                            c1[r * nf + col] = chol[(r * 3) * m3 + (col * 3)];
                        }
                    }
                    Some(c1)
                }
                _ => None,
            };
            levels.push(ScalarLevelCache {
                num_nodes: n,
                edge_pairs: c.edge_pairs.clone(),
                w_fused: extract_n(&c.w_fused),
                s0_fused: extract_n(&c.s0_fused),
                a_diag: extract_n(&c.a_diag),
                a_off: extract_e(&c.a_off),
                l_diag: extract_n(&c.l_diag),
                prol_diag: extract_n(&c.prol_diag),
                prol_off: extract_e(&c.prol_off),
                d_inv_sqrt: extract_n(&c.level.d_inv_sqrt),
                p_active: extract_n(&c.level.p_active),
                fine_to_coarse: c.level.fine_to_coarse.clone(),
                r_scalar,
                coarse_gain: c.coarse_gain,
                coarsest_chol_1d,
                coarsest_free_idx: c.coarsest_free_idx.clone(),
            });
        }
        Some(Self { levels })
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&mut ScalarVcycleScratch) -> R) -> R {
        SCALAR_SCRATCH.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                guard.prepare(&self.levels);
                f(&mut guard)
            } else {
                let mut local = ScalarVcycleScratch::default();
                local.prepare(&self.levels);
                f(&mut local)
            }
        })
    }

    /// How far apart a slice's numbers are: one to a node, or the first of a node's three.
    pub fn stride_of(len: usize, nodes: usize, expected: usize) -> SimSolveResult<usize> {
        match len {
            _ if len == nodes => Ok(1),
            _ if len == expected => Ok(3),
            _ => Err(SimSolveError::InvalidInput(format!(
                "GeodeLinearOperator Grade-0 slice length mismatch: got {len}, expected {nodes} or {expected}"
            ))),
        }
    }

    fn project_zero_mean(v: &mut [f32], zm: Option<&[bool]>, free_mask: &[bool]) {
        let Some(zm) = zm else { return };
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        for (i, (&z, &f)) in zm.iter().zip(free_mask).enumerate() {
            if z && f && i < v.len() {
                sum += f64::from(v[i]);
                cnt += 1;
            }
        }
        if cnt == 0 {
            return;
        }
        let mean = (sum / cnt as f64) as f32;
        for (i, (&z, &f)) in zm.iter().zip(free_mask).enumerate() {
            if z && f && i < v.len() {
                v[i] -= mean;
            }
        }
    }

    fn apply_coarsest_chol(&self, lvl_idx: usize, sc: &mut ScalarVcycleScratch) {
        let c = &self.levels[lvl_idx];
        let ls = &mut sc.levels[lvl_idx];
        ls.out_buf[..c.num_nodes].fill(0.0);
        let (Some(chol), Some(free_idx)) = (
            c.coarsest_chol_1d.as_deref(),
            c.coarsest_free_idx.as_deref(),
        ) else {
            return;
        };
        let nf = free_idx.len();
        if sc.chol_buf.len() < nf {
            sc.chol_buf.resize(nf, 0.0);
        }
        for (fi, &node) in free_idx.iter().enumerate() {
            sc.chol_buf[fi] = f64::from(c.p_active[node] * ls.in_buf[node]);
        }
        cholesky_solve_f64_in_place(chol, &mut sc.chol_buf, nf);
        for (fi, &node) in free_idx.iter().enumerate() {
            ls.out_buf[node] = c.p_active[node] * (sc.chol_buf[fi] as f32);
        }
    }

    fn apply_sym_smooth(c: &ScalarLevelCache, ls: &mut ScalarLevelScratch) {
        let n = c.num_nodes;
        for i in 0..n {
            ls.x1[i] = c.w_fused[i] * ls.in_buf[i];
        }
        apply_sparse_1d(
            &c.a_diag,
            &c.a_off,
            &c.edge_pairs,
            &ls.x1[..n],
            &mut ls.tmp[..n],
        );
        for i in 0..n {
            ls.r1[i] = ls.in_buf[i] - ls.tmp[i];
            ls.out_buf[i] = ls.x1[i] + c.w_fused[i] * ls.r1[i];
        }
    }

    fn apply_coarsest_poly(
        &self,
        lvl_idx: usize,
        weights: &GeodeWeights,
        sc: &mut ScalarVcycleScratch,
    ) {
        let c = &self.levels[lvl_idx];
        let n = c.num_nodes;
        let poly_logits = weights.coarse_poly_logits();
        let ls = &mut sc.levels[lvl_idx];
        if poly_logits.is_empty() || c.edge_pairs.is_empty() {
            Self::apply_sym_smooth(c, ls);
            return;
        }
        let m_ord = poly_logits.len();
        let mut us = Vec::with_capacity(m_ord);
        let mut cur = ls.in_buf[..n].to_vec();
        let mut au = vec![0.0f32; n];
        for _ in 0..m_ord {
            apply_sparse_1d(&c.a_diag, &c.a_off, &c.edge_pairs, &cur, &mut au);
            for i in 0..n {
                cur[i] -= 0.45 * au[i];
            }
            us.push(cur.clone());
        }
        ls.c_l[..n].fill(0.0);
        for m in (0..m_ord).rev() {
            let am = softplus_f32(poly_logits[m]);
            for i in 0..n {
                ls.c_l[i] += am * c.w_fused[i] * us[m][i];
            }
            apply_sparse_1d(
                &c.a_diag,
                &c.a_off,
                &c.edge_pairs,
                &ls.c_l[..n],
                &mut ls.tmp[..n],
            );
            for i in 0..n {
                ls.c_l[i] -= 0.45 * ls.tmp[i];
            }
        }
        for i in 0..n {
            ls.out_buf[i] = c.w_fused[i] * ls.in_buf[i] + ls.c_l[i];
        }
    }

    fn apply_vcycle(&self, lvl_idx: usize, weights: &GeodeWeights, sc: &mut ScalarVcycleScratch) {
        let c = &self.levels[lvl_idx];
        let n = c.num_nodes;
        let is_coarsest = (lvl_idx + 1 == self.levels.len()) || !weights.cfg.use_multigrid;
        if is_coarsest {
            if c.coarsest_chol_1d.is_some() {
                self.apply_coarsest_chol(lvl_idx, sc);
            } else if weights.cfg.use_multigrid && lvl_idx > 0 {
                self.apply_coarsest_poly(lvl_idx, weights, sc);
            } else {
                Self::apply_sym_smooth(c, &mut sc.levels[lvl_idx]);
            }
            return;
        }
        {
            let ls = &mut sc.levels[lvl_idx];
            for i in 0..n {
                ls.x1[i] = c.w_fused[i] * ls.in_buf[i];
            }
            apply_sparse_1d(
                &c.a_diag,
                &c.a_off,
                &c.edge_pairs,
                &ls.x1[..n],
                &mut ls.tmp[..n],
            );
            for i in 0..n {
                ls.r1[i] = ls.in_buf[i] - ls.tmp[i];
            }
        }
        let next = &self.levels[lvl_idx + 1];
        let use_prol = !c.prol_diag.is_empty();
        {
            let (left, right) = sc.levels.split_at_mut(lvl_idx + 1);
            let ls = &mut left[lvl_idx];
            let ls_next = &mut right[0];
            if use_prol {
                apply_sparse_1d(
                    &c.prol_diag,
                    &c.prol_off,
                    &c.edge_pairs,
                    &ls.r1[..n],
                    &mut ls.tmp[..n],
                );
                restrict_1d(&ls.tmp[..n], next, &mut ls_next.in_buf);
            } else {
                restrict_1d(&ls.r1[..n], next, &mut ls_next.in_buf);
            }
        }
        self.apply_vcycle(lvl_idx + 1, weights, sc);
        let cg = c.coarse_gain;
        {
            let (left, right) = sc.levels.split_at_mut(lvl_idx + 1);
            let ls = &mut left[lvl_idx];
            let ls_next = &right[0];
            if use_prol {
                prolongate_1d(&ls_next.out_buf, next, &mut ls.tmp[..n]);
                apply_sparse_1d(
                    &c.prol_diag,
                    &c.prol_off,
                    &c.edge_pairs,
                    &ls.tmp[..n],
                    &mut ls.c_l[..n],
                );
            } else {
                prolongate_1d(&ls_next.out_buf, next, &mut ls.c_l[..n]);
            }
            for v in &mut ls.c_l[..n] {
                *v *= cg;
            }
        }
        let ls = &mut sc.levels[lvl_idx];
        apply_sparse_1d(
            &c.a_diag,
            &c.a_off,
            &c.edge_pairs,
            &ls.c_l[..n],
            &mut ls.tmp[..n],
        );
        for i in 0..n {
            ls.r1[i] -= ls.tmp[i];
            ls.out_buf[i] = ls.x1[i] + ls.c_l[i] + c.w_fused[i] * ls.r1[i];
        }
    }

    fn apply_additive(&self, lvl_idx: usize, weights: &GeodeWeights, sc: &mut ScalarVcycleScratch) {
        let c = &self.levels[lvl_idx];
        let n = c.num_nodes;
        let is_coarsest = (lvl_idx + 1 == self.levels.len()) || !weights.cfg.use_multigrid;
        if is_coarsest {
            if c.coarsest_chol_1d.is_some() {
                self.apply_coarsest_chol(lvl_idx, sc);
            } else {
                self.apply_coarsest_poly(lvl_idx, weights, sc);
            }
            return;
        }
        {
            let ls = &mut sc.levels[lvl_idx];
            for i in 0..n {
                ls.x1[i] = c.w_fused[i] * ls.in_buf[i];
            }
            apply_sparse_1d(
                &c.l_diag,
                &c.a_off,
                &c.edge_pairs,
                &ls.in_buf[..n],
                &mut ls.tmp[..n],
            );
            for i in 0..n {
                ls.r1[i] = ls.in_buf[i] - ls.tmp[i];
                ls.c_l[i] = c.w_fused[i] * ls.r1[i];
            }
        }
        let next = &self.levels[lvl_idx + 1];
        let use_prol = !c.prol_diag.is_empty();
        {
            let (left, right) = sc.levels.split_at_mut(lvl_idx + 1);
            let ls = &mut left[lvl_idx];
            let ls_next = &mut right[0];
            if use_prol {
                apply_sparse_1d(
                    &c.prol_diag,
                    &c.prol_off,
                    &c.edge_pairs,
                    &ls.r1[..n],
                    &mut ls.tmp[..n],
                );
                restrict_1d(&ls.tmp[..n], next, &mut ls_next.in_buf);
            } else {
                restrict_1d(&ls.r1[..n], next, &mut ls_next.in_buf);
            }
        }
        self.apply_additive(lvl_idx + 1, weights, sc);
        let cg = c.coarse_gain;
        let (left, right) = sc.levels.split_at_mut(lvl_idx + 1);
        let ls = &mut left[lvl_idx];
        let ls_next = &right[0];
        if use_prol {
            prolongate_1d(&ls_next.out_buf, next, &mut ls.r1[..n]);
            apply_sparse_1d(
                &c.prol_diag,
                &c.prol_off,
                &c.edge_pairs,
                &ls.r1[..n],
                &mut ls.tmp[..n],
            );
        } else {
            prolongate_1d(&ls_next.out_buf, next, &mut ls.tmp[..n]);
        }
        for i in 0..n {
            ls.c_l[i] += cg * ls.tmp[i];
        }
        apply_sparse_1d(
            &c.l_diag,
            &c.a_off,
            &c.edge_pairs,
            &ls.c_l[..n],
            &mut ls.tmp[..n],
        );
        for i in 0..n {
            ls.out_buf[i] = ls.x1[i] + (ls.c_l[i] - ls.tmp[i]);
        }
    }

    /// Apply exact physical Grade-0 SPD preconditioner over either native 1-DOF (`stride = 1`)
    /// or lane-0 padded 3-DOF (`stride = 3`) slices.
    pub fn apply_physical_strided(
        &self,
        weights: &GeodeWeights,
        nullspace_zero_mean: Option<&[bool]>,
        free_mask: &[bool],
        r: &[f64],
        z_out: &mut [f64],
        stride: usize,
    ) {
        let c0 = &self.levels[0];
        let n0 = c0.num_nodes;
        self.with_scratch(|sc| {
            if sc.r_ext.len() < n0 {
                sc.r_ext.resize(n0, 0.0);
                sc.z_phys.resize(n0, 0.0);
                sc.v0.resize(n0, 0.0);
                sc.z0.resize(n0, 0.0);
            }
            for i in 0..n0 {
                sc.r_ext[i] = r[i * stride] as f32;
            }
            Self::project_zero_mean(&mut sc.r_ext[..n0], nullspace_zero_mean, free_mask);
            for i in 0..n0 {
                sc.v0[i] = c0.d_inv_sqrt[i] * sc.r_ext[i];
                sc.levels[0].in_buf[i] = c0.s0_fused[i] * sc.v0[i];
            }
            if weights.cfg.use_multiplicative_vcycle {
                self.apply_vcycle(0, weights, sc);
            } else {
                self.apply_additive(0, weights, sc);
            }
            for i in 0..n0 {
                sc.z0[i] = c0.s0_fused[i] * sc.levels[0].out_buf[i];
                sc.z_phys[i] = c0.p_active[i] * c0.d_inv_sqrt[i] * sc.z0[i];
            }
            Self::project_zero_mean(&mut sc.z_phys[..n0], nullspace_zero_mean, free_mask);
            if stride == 1 {
                for i in 0..n0 {
                    z_out[i] = f64::from(sc.z_phys[i]);
                }
            } else {
                for i in 0..n0 {
                    z_out[i * 3] = f64::from(sc.z_phys[i]);
                    z_out[i * 3 + 1] = 0.0;
                    z_out[i * 3 + 2] = 0.0;
                }
            }
        });
    }
}
