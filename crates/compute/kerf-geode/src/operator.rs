//! GEODE 4.0 Exact Global SPD Galerkin Symmetric Multiplicative V-Cycle Operator
//! (`GeodeLinearOperator`) and Track 9 2-Block SPD Saddle-Point Preconditioner
//! (`GeodeSaddlePointOperator`).
//!
//! Mirrors `GeodeLinearOperator`, `_assemble_coarsest_chol`, and `GeodeSaddlePointOperator` in
//! `geode/model.py`:
//! $$B_l = (2 W_l - W_l \hat{A}_l W_l) + \gamma_l (I - W_l \hat{A}_l) \tilde{P}_l B_{l+1} \tilde{P}_l^\top (I - \hat{A}_l W_l),$$
//! with exact FP64 free-node Cholesky direct solve at the coarsest level ($N_{\text{free}} d \le 96$)
//! and Level-0 outer congruence $S_0 B_0 S_0$.

use crate::math::{cholesky_solve_f64, mat_d_mul_vec6};
use crate::sheaf_graph::SheafGaugeMap;
use crate::sheaf_ops::{apply_surrogate_sheaf_op, SurrogateOpWeights};
use crate::sheaf_rg::AmgLevel;
use crate::weights::{softplus_f32, GeodeWeights};
use kerf_sim::accel::{SaddlePreconditioner, SimSolveError, SimSolveResult, SpdOperator};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(crate) struct LevelOpCache {
    pub level: AmgLevel,
    pub edge_w_par: Vec<f32>,
    pub edge_w_perp: Vec<f32>,
    pub edge_w_rot: Vec<f32>,
    pub edge_w_prol: Vec<f32>,
    pub inv_sqrt_deg: Vec<f32>,
    pub omega_pol: Vec<f32>,
    pub omega_rot: Vec<f32>,
    pub omega_mass: Vec<f32>,
    pub scale_pol: Vec<f32>,
    pub scale_rot: Vec<f32>,
    pub coarse_gain: f32,
    pub coarsest_chol: Option<Vec<f64>>,
    pub coarsest_free_idx: Option<Vec<usize>>,
}

/// Exact whitened restriction $v_c = \sum_{i \in c} R_i v_i$ (`3->3`, `3->6`, or `6->6`).
pub(crate) fn restrict_vec(v_fine: &[[f32; 6]], lvl_coarse: &AmgLevel) -> Vec<[f32; 6]> {
    let mut out = vec![[0.0f32; 6]; lvl_coarse.num_nodes];
    let (Some(f2c), Some(rb)) = (&lvl_coarse.fine_to_coarse, &lvl_coarse.r_blocks) else {
        return out;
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
    out
}

/// Exact transpose adjoint prolongation $v_f = R_i^\top v_c[c(i)]$.
pub(crate) fn prolongate_vec(v_coarse: &[[f32; 6]], lvl_coarse: &AmgLevel) -> Vec<[f32; 6]> {
    let (Some(f2c), Some(rb)) = (&lvl_coarse.fine_to_coarse, &lvl_coarse.r_blocks) else {
        return Vec::new();
    };
    let (dc, df) = (lvl_coarse.dof_dim, lvl_coarse.r_fine_dof);
    let stride = dc * df;
    let mut out = vec![[0.0f32; 6]; f2c.len()];
    for (i, &c_u32) in f2c.iter().enumerate() {
        let vc = v_coarse[c_u32 as usize];
        let r_blk = &rb[i * stride..(i + 1) * stride];
        for r in 0..dc {
            let vr = vc[r];
            for col in 0..df {
                out[i][col] += r_blk[r * df + col] * vr;
            }
        }
    }
    out
}

/// Frozen, strictly residual-free, exact global SPD Adaptive-RG Galerkin V-Cycle operator
/// implementing [`kerf_sim::accel::SpdOperator`].
#[derive(Clone, Debug)]
pub struct GeodeLinearOperator {
    pub(crate) weights: Arc<GeodeWeights>,
    pub(crate) caches: Vec<LevelOpCache>,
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
            gm.num_ext_nodes * 3
        } else if self.external_6dof {
            self.caches.first().map_or(0, |c| c.level.num_nodes * 6)
        } else {
            self.caches.first().map_or(0, |c| c.level.num_nodes * 3)
        }
    }

    pub(crate) fn apply_whitened_level0(&self, v: &[[f32; 6]]) -> Vec<[f32; 6]> {
        if self.caches.is_empty() {
            return Vec::new();
        }
        let v_s = self.apply_s0(&self.caches[0], v);
        let z_s = if self.weights.cfg.use_multiplicative_vcycle {
            self.apply_vcycle_level(0, &v_s)
        } else {
            self.apply_additive_level(0, &v_s)
        };
        self.apply_s0(&self.caches[0], &z_s)
    }

    fn project_active(lvl: &AmgLevel, v: &[[f32; 6]]) -> Vec<[f32; 6]> {
        let d = lvl.dof_dim;
        (0..lvl.num_nodes)
            .map(|i| {
                if !lvl.free_mask[i] {
                    [0.0; 6]
                } else {
                    mat_d_mul_vec6(lvl.block(&lvl.p_active, i), d, v[i])
                }
            })
            .collect()
    }

    fn apply_w(&self, cache: &LevelOpCache, x: &[[f32; 6]]) -> Vec<[f32; 6]> {
        let lvl = &cache.level;
        let d = lvl.dof_dim;
        let x_act = Self::project_active(lvl, x);
        let use_phi = self.weights.cfg.use_phi_gating;
        if !use_phi {
            return (0..lvl.num_nodes)
                .map(|i| {
                    if !lvl.free_mask[i] {
                        return [0.0; 6];
                    }
                    let mut out = [0.0f32; 6];
                    for a in 0..3 {
                        out[a] = cache.omega_pol[i] * x_act[i][a];
                    }
                    if d == 6 {
                        for a in 3..6 {
                            out[a] = cache.omega_rot[i] * x_act[i][a];
                        }
                    }
                    mat_d_mul_vec6(lvl.block(&lvl.p_active, i), d, out)
                })
                .collect();
        }

        (0..lvl.num_nodes)
            .map(|i| {
                if !lvl.free_mask[i] {
                    return [0.0; 6];
                }
                let mv = mat_d_mul_vec6(lvl.block(&lvl.m_tilde, i), d, x_act[i]);
                let p_part = if d == 3 {
                    let pv = mat_d_mul_vec6(lvl.block(&lvl.phi_blocks, i), 3, x_act[i]);
                    [
                        cache.omega_pol[i] * pv[0],
                        cache.omega_pol[i] * pv[1],
                        cache.omega_pol[i] * pv[2],
                        0.0,
                        0.0,
                        0.0,
                    ]
                } else {
                    let ps = lvl.block(&lvl.phi_sqrt, i);
                    let mut z = mat_d_mul_vec6(ps, 6, x_act[i]);
                    for z_i in z.iter_mut().take(3) {
                        *z_i *= cache.omega_pol[i];
                    }
                    for z_i in z.iter_mut().skip(3) {
                        *z_i *= cache.omega_rot[i];
                    }
                    mat_d_mul_vec6(ps, 6, z)
                };
                let mut sum = [0.0f32; 6];
                for a in 0..d {
                    sum[a] = p_part[a] + cache.omega_mass[i] * mv[a];
                }
                mat_d_mul_vec6(lvl.block(&lvl.p_active, i), d, sum)
            })
            .collect()
    }

    fn apply_s0(&self, cache0: &LevelOpCache, x: &[[f32; 6]]) -> Vec<[f32; 6]> {
        let lvl = &cache0.level;
        let d = lvl.dof_dim;
        let x_act = Self::project_active(lvl, x);
        (0..lvl.num_nodes)
            .map(|i| {
                if !lvl.free_mask[i] {
                    return [0.0; 6];
                }
                let mut out = [0.0f32; 6];
                for a in 0..3 {
                    out[a] = cache0.scale_pol[i] * x_act[i][a];
                }
                if d == 6 {
                    for a in 3..6 {
                        out[a] = cache0.scale_rot[i] * x_act[i][a];
                    }
                }
                mat_d_mul_vec6(lvl.block(&lvl.p_active, i), d, out)
            })
            .collect()
    }

    fn apply_a_hat(
        &self,
        cache: &LevelOpCache,
        x: &[[f32; 6]],
        include_mass: bool,
    ) -> Vec<[f32; 6]> {
        let cfg = &self.weights.cfg;
        apply_surrogate_sheaf_op(
            x,
            &cache.level,
            &SurrogateOpWeights {
                w_par: &cache.edge_w_par,
                w_perp: &cache.edge_w_perp,
                w_rot: &cache.edge_w_rot,
                inv_sqrt_deg: &cache.inv_sqrt_deg,
                use_aniso: cfg.use_anisotropic_edge,
                use_true_sheaf: cfg.use_true_sheaf,
                include_mass,
            },
        )
    }

    fn apply_prol_smoother(&self, cache: &LevelOpCache, x: &[[f32; 6]]) -> Vec<[f32; 6]> {
        let lvl = &cache.level;
        let d = lvl.dof_dim;
        let x_act = Self::project_active(lvl, x);
        if lvl.edges.is_empty() {
            return x_act;
        }
        let lap = apply_surrogate_sheaf_op(
            &x_act,
            lvl,
            &SurrogateOpWeights {
                w_par: &cache.edge_w_prol,
                w_perp: &cache.edge_w_prol,
                w_rot: &cache.edge_w_prol,
                inv_sqrt_deg: &cache.inv_sqrt_deg,
                use_aniso: false,
                use_true_sheaf: self.weights.cfg.use_true_sheaf,
                include_mass: false,
            },
        );
        (0..lvl.num_nodes)
            .map(|i| {
                if !lvl.free_mask[i] {
                    return [0.0; 6];
                }
                let mut diff = [0.0f32; 6];
                for a in 0..d {
                    diff[a] = x_act[i][a] - lap[i][a];
                }
                mat_d_mul_vec6(lvl.block(&lvl.p_active, i), d, diff)
            })
            .collect()
    }

    fn apply_coarsest_chol(&self, cache: &LevelOpCache, v_act: &[[f32; 6]]) -> Vec<[f32; 6]> {
        let lvl = &cache.level;
        let d = lvl.dof_dim;
        let (Some(chol), Some(free_idx)) = (
            cache.coarsest_chol.as_deref(),
            cache.coarsest_free_idx.as_deref(),
        ) else {
            return vec![[0.0; 6]; lvl.num_nodes];
        };
        let n_f = free_idx.len();
        let m_f = n_f * d;
        let mut rhs = vec![0.0f64; m_f];
        for (fi, &node) in free_idx.iter().enumerate() {
            for a in 0..d {
                rhs[fi * d + a] = f64::from(v_act[node][a]);
            }
        }
        let sol_f = cholesky_solve_f64(chol, &rhs, m_f);
        let mut out = vec![[0.0f32; 6]; lvl.num_nodes];
        for (fi, &node) in free_idx.iter().enumerate() {
            let mut v = [0.0f32; 6];
            for a in 0..d {
                v[a] = sol_f[fi * d + a] as f32;
            }
            out[node] = mat_d_mul_vec6(lvl.block(&lvl.p_active, node), d, v);
        }
        out
    }

    fn apply_coarsest_poly(&self, cache: &LevelOpCache, v_act: &[[f32; 6]]) -> Vec<[f32; 6]> {
        let lvl = &cache.level;
        let n = lvl.num_nodes;
        let d = lvl.dof_dim;
        let poly_logits = &self.weights.coarse_poly_logits;
        if poly_logits.is_empty() || lvl.edges.is_empty() {
            let x1 = self.apply_w(cache, v_act);
            let ax1 = self.apply_a_hat(cache, &x1, true);
            let r1: Vec<[f32; 6]> = (0..n)
                .map(|i| {
                    let mut r = [0.0f32; 6];
                    for a in 0..d {
                        r[a] = v_act[i][a] - ax1[i][a];
                    }
                    r
                })
                .collect();
            let wr1 = self.apply_w(cache, &r1);
            return (0..n)
                .map(|i| {
                    let mut s = [0.0f32; 6];
                    for a in 0..d {
                        s[a] = x1[i][a] + wr1[i][a];
                    }
                    s
                })
                .collect();
        }
        let alphas: Vec<f32> = poly_logits.iter().map(|&l| softplus_f32(l)).collect();
        let apply_s = |u: &[[f32; 6]]| -> Vec<[f32; 6]> {
            let au = self.apply_a_hat(cache, u, true);
            (0..n)
                .map(|i| {
                    let mut out = [0.0f32; 6];
                    for a in 0..d {
                        out[a] = u[i][a] - 0.45 * au[i][a];
                    }
                    out
                })
                .collect()
        };
        let mut us = Vec::with_capacity(alphas.len());
        let mut u_cur = v_act.to_vec();
        for _ in 0..alphas.len() {
            u_cur = apply_s(&u_cur);
            us.push(u_cur.clone());
        }
        let mut w_acc = vec![[0.0f32; 6]; n];
        for m in (0..alphas.len()).rev() {
            let w_um = self.apply_w(cache, &us[m]);
            let am = alphas[m];
            for i in 0..n {
                for a in 0..d {
                    w_acc[i][a] += am * w_um[i][a];
                }
            }
            w_acc = apply_s(&w_acc);
        }
        let wv = self.apply_w(cache, v_act);
        (0..n)
            .map(|i| {
                let mut s = [0.0f32; 6];
                for a in 0..d {
                    s[a] = wv[i][a] + w_acc[i][a];
                }
                s
            })
            .collect()
    }

    fn apply_vcycle_level(&self, lvl_idx: usize, v: &[[f32; 6]]) -> Vec<[f32; 6]> {
        let cache = &self.caches[lvl_idx];
        let cfg = &self.weights.cfg;
        let lvl = &cache.level;
        let n = lvl.num_nodes;
        let d = lvl.dof_dim;
        let v_act = Self::project_active(lvl, v);

        let is_coarsest = (lvl_idx + 1 == self.caches.len()) || !cfg.use_multigrid;
        if is_coarsest {
            if cache.coarsest_chol.is_some() {
                return self.apply_coarsest_chol(cache, &v_act);
            }
            if cfg.use_multigrid && lvl_idx > 0 {
                return self.apply_coarsest_poly(cache, &v_act);
            }
            let x1 = self.apply_w(cache, &v_act);
            let ax1 = self.apply_a_hat(cache, &x1, true);
            let r1: Vec<[f32; 6]> = (0..n)
                .map(|i| {
                    let mut r = [0.0f32; 6];
                    for a in 0..d {
                        r[a] = v_act[i][a] - ax1[i][a];
                    }
                    r
                })
                .collect();
            let wr1 = self.apply_w(cache, &r1);
            return (0..n)
                .map(|i| {
                    if !lvl.free_mask[i] {
                        return [0.0; 6];
                    }
                    let mut s = [0.0f32; 6];
                    for a in 0..d {
                        s[a] = x1[i][a] + wr1[i][a];
                    }
                    mat_d_mul_vec6(lvl.block(&lvl.p_active, i), d, s)
                })
                .collect();
        }

        // Pre-smooth: x1 = W_l v, r1 = v - A_hat_l x1
        let x1 = self.apply_w(cache, &v_act);
        let ax1 = self.apply_a_hat(cache, &x1, true);
        let r1: Vec<[f32; 6]> = (0..n)
            .map(|i| {
                let mut r = [0.0f32; 6];
                for a in 0..d {
                    r[a] = v_act[i][a] - ax1[i][a];
                }
                r
            })
            .collect();

        // Coarse-grid correction: c_l = gamma_l P_tilde_l B_{l+1} P_tilde_l^T r1
        let next_lvl = &self.caches[lvl_idx + 1].level;
        let u_prol = if cfg.use_smoothed_prolongation && !lvl.edges.is_empty() {
            let r1_s = self.apply_prol_smoother(cache, &r1);
            let v_c = restrict_vec(&r1_s, next_lvl);
            let u_c = self.apply_vcycle_level(lvl_idx + 1, &v_c);
            let u_p = prolongate_vec(&u_c, next_lvl);
            self.apply_prol_smoother(cache, &u_p)
        } else {
            let v_c = restrict_vec(&r1, next_lvl);
            let u_c = self.apply_vcycle_level(lvl_idx + 1, &v_c);
            prolongate_vec(&u_c, next_lvl)
        };
        let cg = cache.coarse_gain;
        let c_l: Vec<[f32; 6]> = (0..n)
            .map(|i| {
                let mut c = [0.0f32; 6];
                for a in 0..d {
                    c[a] = cg * u_prol[i][a];
                }
                c
            })
            .collect();

        // Post-smooth: x_out = x1 + c_l + W_l (r1 - A_hat_l c_l)
        let ac = self.apply_a_hat(cache, &c_l, true);
        let r2: Vec<[f32; 6]> = (0..n)
            .map(|i| {
                let mut r = [0.0f32; 6];
                for a in 0..d {
                    r[a] = r1[i][a] - ac[i][a];
                }
                r
            })
            .collect();
        let wr2 = self.apply_w(cache, &r2);
        (0..n)
            .map(|i| {
                if !lvl.free_mask[i] {
                    return [0.0; 6];
                }
                let mut sum = [0.0f32; 6];
                for a in 0..d {
                    sum[a] = x1[i][a] + c_l[i][a] + wr2[i][a];
                }
                mat_d_mul_vec6(lvl.block(&lvl.p_active, i), d, sum)
            })
            .collect()
    }

    fn apply_additive_level(&self, lvl_idx: usize, v: &[[f32; 6]]) -> Vec<[f32; 6]> {
        let cache = &self.caches[lvl_idx];
        let cfg = &self.weights.cfg;
        let lvl = &cache.level;
        let n = lvl.num_nodes;
        let d = lvl.dof_dim;
        let v_act = Self::project_active(lvl, v);
        let is_coarsest = (lvl_idx + 1 == self.caches.len()) || !cfg.use_multigrid;
        if is_coarsest {
            if cache.coarsest_chol.is_some() {
                return self.apply_coarsest_chol(cache, &v_act);
            }
            return self.apply_coarsest_poly(cache, &v_act);
        }
        let diag_part = self.apply_w(cache, &v_act);
        let lap_v = self.apply_a_hat(cache, &v_act, false);
        let sv: Vec<[f32; 6]> = (0..n)
            .map(|i| {
                let mut o = [0.0f32; 6];
                for a in 0..d {
                    o[a] = v_act[i][a] - lap_v[i][a];
                }
                o
            })
            .collect();
        let mut mid = self.apply_w(cache, &sv);
        let next_lvl = &self.caches[lvl_idx + 1].level;
        let u_p = if cfg.use_smoothed_prolongation && !lvl.edges.is_empty() {
            let sv_p = self.apply_prol_smoother(cache, &sv);
            let v_c = restrict_vec(&sv_p, next_lvl);
            let u_c = self.apply_additive_level(lvl_idx + 1, &v_c);
            self.apply_prol_smoother(cache, &prolongate_vec(&u_c, next_lvl))
        } else {
            let v_c = restrict_vec(&sv, next_lvl);
            let u_c = self.apply_additive_level(lvl_idx + 1, &v_c);
            prolongate_vec(&u_c, next_lvl)
        };
        let cg = cache.coarse_gain;
        for i in 0..n {
            for a in 0..d {
                mid[i][a] += cg * u_p[i][a];
            }
        }
        let lap_m = self.apply_a_hat(cache, &mid, false);
        (0..n)
            .map(|i| {
                if !lvl.free_mask[i] {
                    return [0.0; 6];
                }
                let mut sum = [0.0f32; 6];
                for a in 0..d {
                    sum[a] = diag_part[i][a] + (mid[i][a] - lap_m[i][a]);
                }
                mat_d_mul_vec6(lvl.block(&lvl.p_active, i), d, sum)
            })
            .collect()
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

    pub(crate) fn whiten_3(&self, r_ext: &[[f32; 3]]) -> Vec<[f32; 6]> {
        let lvl0 = &self.caches[0].level;
        if let Some(gm) = &self.gauge_map {
            let rg = gm.pack_force(r_ext);
            return (0..lvl0.num_nodes)
                .map(|i| mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 6, rg[i]))
                .collect();
        }
        let mut r_tilde: Vec<[f32; 6]> = (0..lvl0.num_nodes)
            .map(|i| {
                let v = [r_ext[i][0], r_ext[i][1], r_ext[i][2], 0.0, 0.0, 0.0];
                mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 3, v)
            })
            .collect();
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
                    r_tilde[l] = [t6[0], t6[1], t6[2], 0.0, 0.0, 0.0];
                    r_tilde[a] = [t6[3], t6[4], t6[5], 0.0, 0.0, 0.0];
                }
            }
        }
        r_tilde
    }

    pub(crate) fn unwhiten_3(&self, z_tilde: &[[f32; 6]]) -> Vec<[f32; 3]> {
        let lvl0 = &self.caches[0].level;
        if let Some(gm) = &self.gauge_map {
            let zg: Vec<[f32; 6]> = (0..lvl0.num_nodes)
                .map(|i| mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 6, z_tilde[i]))
                .collect();
            return gm.unpack_disp(&zg);
        }
        let mut z_phys: Vec<[f32; 3]> = (0..lvl0.num_nodes)
            .map(|i| {
                let u = mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 3, z_tilde[i]);
                let p = mat_d_mul_vec6(lvl0.block(&lvl0.p_active, i), 3, u);
                [p[0], p[1], p[2]]
            })
            .collect();
        if let (Some(pairs), Some(r6_inv)) = (&self.rigid_pairs, &self.r6_inv_sqrt) {
            for (&[li, ai], blk) in pairs.iter().zip(r6_inv) {
                let (l, a) = (li as usize, ai as usize);
                if l < z_phys.len() && a < z_phys.len() {
                    let v6 = [
                        z_tilde[l][0],
                        z_tilde[l][1],
                        z_tilde[l][2],
                        z_tilde[a][0],
                        z_tilde[a][1],
                        z_tilde[a][2],
                    ];
                    let u6 = mat_d_mul_vec6(blk, 6, v6);
                    z_phys[l] = if lvl0.free_mask[l] {
                        [u6[0], u6[1], u6[2]]
                    } else {
                        [0.0; 3]
                    };
                    z_phys[a] = if lvl0.free_mask[a] {
                        [u6[3], u6[4], u6[5]]
                    } else {
                        [0.0; 3]
                    };
                }
            }
        }
        z_phys
    }
}

impl SpdOperator for GeodeLinearOperator {
    fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
        let expected = self.external_dof_count();
        if r.len() != expected || z_out.len() != expected {
            return Err(SimSolveError::InvalidInput(format!(
                "GeodeLinearOperator slice length mismatch: got ({}, {}), expected {expected}",
                r.len(),
                z_out.len()
            )));
        }
        if expected == 0 {
            return Ok(());
        }
        let lvl0 = &self.caches[0].level;
        if self.external_6dof && self.gauge_map.is_none() {
            let n = lvl0.num_nodes;
            let r_tilde: Vec<[f32; 6]> = (0..n)
                .map(|i| {
                    let b = i * 6;
                    let v = [
                        r[b] as f32,
                        r[b + 1] as f32,
                        r[b + 2] as f32,
                        r[b + 3] as f32,
                        r[b + 4] as f32,
                        r[b + 5] as f32,
                    ];
                    mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 6, v)
                })
                .collect();
            let z_tilde = self.apply_whitened_level0(&r_tilde);
            for (i, &zt) in z_tilde.iter().enumerate().take(n) {
                let u = mat_d_mul_vec6(lvl0.block(&lvl0.d_inv_sqrt, i), 6, zt);
                let p = mat_d_mul_vec6(lvl0.block(&lvl0.p_active, i), 6, u);
                let b = i * 6;
                for a in 0..6 {
                    z_out[b + a] = f64::from(p[a]);
                }
            }
            return Ok(());
        }

        let n_ext = expected / 3;
        let mut r_ext: Vec<[f32; 3]> = (0..n_ext)
            .map(|i| [r[i * 3] as f32, r[i * 3 + 1] as f32, r[i * 3 + 2] as f32])
            .collect();
        self.project_zero_mean_3(&mut r_ext);
        let r_tilde = self.whiten_3(&r_ext);
        let z_tilde = self.apply_whitened_level0(&r_tilde);
        let mut z_phys = self.unwhiten_3(&z_tilde);
        self.project_zero_mean_3(&mut z_phys);
        for i in 0..n_ext {
            z_out[i * 3] = f64::from(z_phys[i][0]);
            z_out[i * 3 + 1] = f64::from(z_phys[i][1]);
            z_out[i * 3 + 2] = f64::from(z_phys[i][2]);
        }
        Ok(())
    }
}

/// Track 9 Exact 2-Block SPD Schur-Complement Saddle-Point Preconditioner sharing ONE residual-free
/// GEODE 4.0 weight set across primal (`op_primal`) and dual (`op_dual`) blocks.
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
