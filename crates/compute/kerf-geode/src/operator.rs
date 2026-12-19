//! GEODE 3.0 Exact Global SPD Linear Operator (`GeodeLinearOperator`) and Track 9 2-Block SPD
//! Saddle-Point Preconditioner (`GeodeSaddlePointOperator`).
//!
//! Mirrors `GeodeLinearOperator`, `GeodeSaddlePointOperator`, and `GeodeSolver.{build_operator,
//! propose_step}` in `geode/model.py`, sharing prepared Level-0 state cleanly with `gpu.rs`.

use crate::math::mat_d_mul_vec6;
use crate::sheaf_graph::SheafGaugeMap;
use crate::sheaf_ops::{apply_local_spd, apply_symmetric_sheaf_filter, SheafFilterWeights};
use crate::sheaf_rg::{prolongate_vec, restrict_vec, AmgLevel};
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
    pub edge_k_norm: Vec<f32>,
    pub inv_sqrt_deg: Vec<f32>,
    pub c_diag0_pol: Vec<f32>,
    pub c_diag0_rot: Vec<f32>,
    pub c_smooth0: Vec<f32>,
    pub c_rank: Vec<[f32; 4]>,
    pub u_basis: Vec<[[f32; 6]; 4]>,
    pub coarse_gain: f32,
    pub d_mom: Option<Vec<[f32; 6]>>,
}

/// Prepared Level-0 inputs shared between CPU and GPU WGSL GEODE 3.0 execution paths.
#[derive(Clone, Debug)]
/// SA-AMG operator implementing [`kerf_sim::accel::SpdOperator`].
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
        self.apply_level(0, v)
    }

    fn apply_level(&self, lvl_idx: usize, v: &[[f32; 6]]) -> Vec<[f32; 6]> {
        let cache = &self.caches[lvl_idx];
        let cfg = &self.weights.cfg;
        let lvl = &cache.level;
        let n = lvl.num_nodes;
        let d = lvl.dof_dim;

        let v_free: Vec<[f32; 6]> = (0..n)
            .map(|i| {
                if !lvl.free_mask[i] {
                    [0.0; 6]
                } else {
                    mat_d_mul_vec6(lvl.block(&lvl.p_active, i), d, v[i])
                }
            })
            .collect();

        let use_phi = cfg.use_phi_gating && lvl.d_mass.is_some();
        let v_phi: Vec<[f32; 6]> = if use_phi {
            (0..n)
                .map(|i| mat_d_mul_vec6(lvl.block(&lvl.phi_blocks, i), d, v_free[i]))
                .collect()
        } else {
            v_free.clone()
        };

        let rank_scale = if cfg.use_rank_spd_basis { 1.0 } else { 0.0 };
        let diag_local = apply_local_spd(
            &v_phi,
            lvl,
            &cache.c_diag0_pol,
            &cache.c_diag0_rot,
            &cache.c_rank,
            &cache.u_basis,
            rank_scale,
        );
        let diag_out: Vec<[f32; 6]> = (0..n)
            .map(|i| {
                let mut out = [0.0f32; 6];
                if use_phi {
                    let mv = mat_d_mul_vec6(lvl.block(&lvl.m_tilde, i), d, v_free[i]);
                    let pd = mat_d_mul_vec6(lvl.block(&lvl.phi_blocks, i), d, diag_local[i]);
                    for a in 0..d {
                        out[a] =
                            cfg.spd_floor * v_free[i][a] + (1.0 - cfg.spd_floor) * mv[a] + pd[a];
                    }
                } else {
                    for a in 0..d {
                        out[a] = cfg.spd_floor * v_free[i][a] + diag_local[i][a];
                    }
                }
                out
            })
            .collect();

        let filter_w = SheafFilterWeights {
            w_par: &cache.edge_w_par,
            w_perp: &cache.edge_w_perp,
            w_rot: &cache.edge_w_rot,
            edge_k_norm: &cache.edge_k_norm,
            inv_sqrt_deg: &cache.inv_sqrt_deg,
            use_aniso: cfg.use_anisotropic_edge,
            use_true_sheaf: cfg.use_true_sheaf,
        };

        let is_coarsest = lvl_idx + 1 == self.caches.len();
        let poly_logits = &self.weights.coarse_poly_logits;
        let smooth_raw =
            if is_coarsest && cfg.use_multigrid && !poly_logits.is_empty() && !lvl.edges.is_empty()
            {
                let alphas: Vec<f32> = poly_logits.iter().map(|&l| softplus_f32(l)).collect();
                let mut us: Vec<Vec<[f32; 6]>> = Vec::with_capacity(alphas.len());
                let mut u_cur = v_phi.clone();
                for _ in 0..alphas.len() {
                    u_cur = apply_symmetric_sheaf_filter(&u_cur, lvl, &filter_w);
                    us.push(u_cur.clone());
                }
                let mut w_acc = vec![[0.0f32; 6]; n];
                for m in (0..alphas.len()).rev() {
                    let loc = apply_local_spd(
                        &us[m],
                        lvl,
                        &cache.c_smooth0,
                        &cache.c_smooth0,
                        &cache.c_rank,
                        &cache.u_basis,
                        0.5 * rank_scale,
                    );
                    let alpha = alphas[m];
                    for i in 0..n {
                        for a in 0..d {
                            w_acc[i][a] += alpha * loc[i][a];
                        }
                    }
                    w_acc = apply_symmetric_sheaf_filter(&w_acc, lvl, &filter_w);
                }
                w_acc
            } else {
                let sv = apply_symmetric_sheaf_filter(&v_phi, lvl, &filter_w);
                let mut mid = apply_local_spd(
                    &sv,
                    lvl,
                    &cache.c_smooth0,
                    &cache.c_smooth0,
                    &cache.c_rank,
                    &cache.u_basis,
                    0.5 * rank_scale,
                );
                if cfg.use_multigrid && lvl_idx + 1 < self.caches.len() {
                    let next_lvl = &self.caches[lvl_idx + 1].level;
                    let u_prol = if cfg.use_smoothed_prolongation && !lvl.edges.is_empty() {
                        let prol_w = SheafFilterWeights {
                            w_par: &cache.edge_w_prol,
                            w_perp: &cache.edge_w_prol,
                            w_rot: &cache.edge_w_prol,
                            edge_k_norm: &cache.edge_k_norm,
                            inv_sqrt_deg: &cache.inv_sqrt_deg,
                            use_aniso: false,
                            use_true_sheaf: cfg.use_true_sheaf,
                        };
                        let sv_p = apply_symmetric_sheaf_filter(&sv, lvl, &prol_w);
                        let v_c = restrict_vec(&sv_p, next_lvl);
                        let u_c = self.apply_level(lvl_idx + 1, &v_c);
                        let u_t = prolongate_vec(&u_c, next_lvl);
                        apply_symmetric_sheaf_filter(&u_t, lvl, &prol_w)
                    } else {
                        let v_c = restrict_vec(&sv, next_lvl);
                        let u_c = self.apply_level(lvl_idx + 1, &v_c);
                        prolongate_vec(&u_c, next_lvl)
                    };
                    let cg = cache.coarse_gain;
                    for i in 0..n {
                        if lvl.free_mask[i] {
                            for a in 0..d {
                                mid[i][a] += cg * u_prol[i][a];
                            }
                        }
                    }
                }
                apply_symmetric_sheaf_filter(&mid, lvl, &filter_w)
            };

        (0..n)
            .map(|i| {
                if !lvl.free_mask[i] {
                    return [0.0; 6];
                }
                let sm = if use_phi {
                    mat_d_mul_vec6(lvl.block(&lvl.phi_blocks, i), d, smooth_raw[i])
                } else {
                    smooth_raw[i]
                };
                let mut sum = [0.0f32; 6];
                for a in 0..d {
                    sum[a] = diag_out[i][a] + sm[a];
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

    fn whiten_3(&self, r_ext: &[[f32; 3]]) -> Vec<[f32; 6]> {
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
            let z_tilde = self.apply_level(0, &r_tilde);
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
        let z_tilde = self.apply_level(0, &r_tilde);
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

/// Track 9 Exact 2-Block SPD Schur-Complement Saddle-Point Preconditioner sharing ONE GEODE 3.0
/// weight set across primal velocity/solid (`op_primal`) and dual pressure/multiplier (`op_dual`).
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
