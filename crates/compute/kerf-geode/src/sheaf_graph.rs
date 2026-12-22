//! Unified Level-0 internal graph (`InternalGraph`) and Steiner congruence map (`SheafGaugeMap`).

use crate::generated::{
    GEODE_EDGE_ACOUSTIC_FLUX, GEODE_EDGE_CONTACT, GEODE_EDGE_ELASTIC, GEODE_EDGE_FSI_COUPLE,
    GEODE_EDGE_SCALAR_FLUX, GEODE_FIBER_COSSERAT_ROD, GEODE_FIBER_DEFORMABLE,
    GEODE_FIBER_RIGID_6DOF, GEODE_FIBER_RIGID_ANGULAR, GEODE_FIBER_SCALAR_FIELD,
};
use crate::math::{
    anderson_duffin_parallel_sum_d, dot3, mat3_eye, mat_d_mul_into, reconstruct_sym_f64,
    safe_unit3, sym_jacobi, sym_psd_spectral_radius_bound_d, sym_psd_sqrt_d,
};
use crate::sheaf_gauge::build_level0_3dof_flux_maps;
use crate::sheaf_ops::PAR_MIN;
use crate::sheaf_rg::AmgLevel;
use kerf_sim::accel::{MeshStepProblem, PhysicsGraph};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub(crate) struct InternalEdge {
    pub src: u32,
    pub dst: u32,
    pub stiffness: f32,
    pub stiffness_rot: f32,
    pub rest_len: f32,
    pub edge_dir: [f32; 3],
    pub strain: f32,
    pub edge_kind: u8,
    pub iso_ratio: f32,
    pub edge_aniso: f32,
    /// Optional `[k_tors / k_rot, k_bend / k_rot]` rotational anisotropy ratios (`[1.0, 1.0]` = isotropic).
    pub rot_aniso: [f32; 2],
    pub edge_mid: Option<[f32; 3]>,
}

/// Exact Steiner-congruent pack/unpack map $E = \operatorname{diag}(I_3, r_{\text{gyr}}^{-1} I_3)$
/// embedding split 3-DOF rigid graphs or native 6-DOF physical graphs into dimensionless 6-DOF $SE(3)$ gauge space.
#[derive(Clone, Debug)]
pub(crate) struct SheafGaugeMap {
    pub num_ext_nodes: usize,
    pub num_gauge_nodes: usize,
    pub ext_to_gauge: Vec<u32>,
    pub ext_is_upper: Vec<bool>,
    pub ext_fiber_kind: Vec<u8>,
    pub ext_free_mask: Vec<bool>,
    pub ext_ang_scale: Vec<f32>,
    pub is_native_6dof: bool,
}

impl SheafGaugeMap {
    /// Covector map `E f_ext`: `(N_ext, 3)` -> `(N_gauge, 6)` with uniform Force units.
    pub fn pack_force(&self, f_ext: &[[f32; 3]]) -> Vec<[f32; 6]> {
        let mut out = vec![[0.0f32; 6]; self.num_gauge_nodes];
        for i in 0..self.num_ext_nodes.min(f_ext.len()) {
            let g = self.ext_to_gauge[i] as usize;
            if self.ext_is_upper[i] {
                let inv_r = 1.0 / self.ext_ang_scale[i].max(1e-8);
                out[g][3] = f_ext[i][0] * inv_r;
                out[g][4] = f_ext[i][1] * inv_r;
                out[g][5] = f_ext[i][2] * inv_r;
            } else {
                out[g][0] = f_ext[i][0];
                out[g][1] = f_ext[i][1];
                out[g][2] = f_ext[i][2];
            }
        }
        out
    }

    /// Exact transpose adjoint `E^T dq_gauge`: `(N_gauge, 6)` -> `(N_ext, 3)`.
    pub fn unpack_disp(&self, dq_gauge: &[[f32; 6]]) -> Vec<[f32; 3]> {
        let mut out = vec![[0.0f32; 3]; self.num_ext_nodes];
        for i in 0..self.num_ext_nodes {
            if !self.ext_free_mask[i] {
                continue;
            }
            let g = self.ext_to_gauge[i] as usize;
            if self.ext_is_upper[i] {
                let inv_r = 1.0 / self.ext_ang_scale[i].max(1e-8);
                out[i] = [
                    dq_gauge[g][3] * inv_r,
                    dq_gauge[g][4] * inv_r,
                    dq_gauge[g][5] * inv_r,
                ];
            } else if self.ext_fiber_kind[i] == GEODE_FIBER_SCALAR_FIELD {
                out[i] = [dq_gauge[g][0], 0.0, 0.0];
            } else {
                out[i] = [dq_gauge[g][0], dq_gauge[g][1], dq_gauge[g][2]];
            }
        }
        out
    }
}

/// Level-0 graph representation unified across 3-DOF and native 6-DOF stalks.
#[derive(Clone, Debug)]
pub(crate) struct InternalGraph {
    pub num_nodes: usize,
    pub dof_dim: usize,
    pub fiber_kind: Vec<u8>,
    pub free_mask: Vec<bool>,
    pub lane_free_mask: Option<Vec<[bool; 6]>>,
    /// Flat row-major `N * d * d` SPD diagonal blocks (`d = 3` or `6`).
    pub d_phys: Vec<f32>,
    /// Optional flat row-major `N * d * d` mass-inertia blocks.
    pub d_mass: Option<Vec<f32>>,
    /// Optional flat row-major `N * d * d` non-edge nodal grounding blocks (pins, barriers,
    /// open-top Dirichlet faces, Schur complement `C + B D_A^{-1} B^T`).
    pub d_ext: Option<Vec<f32>>,
    pub stiff_ratio: Vec<f32>,
    pub edges: Vec<InternalEdge>,
    pub j_src: Option<Vec<f32>>,
    pub j_dst: Option<Vec<f32>>,
    pub rigid_pairs: Option<Vec<[u32; 2]>>,
    pub d_rigid6: Option<Vec<[f32; 36]>>,
    pub node_pos: Option<Vec<[f32; 3]>>,
    pub node_radius: Option<Vec<f32>>,
    pub nullspace_zero_mean: Option<Vec<bool>>,
    /// Whether external vectors passed to `SpdOperator::apply_spd` have 6 DOFs/node.
    pub external_6dof: bool,
}

impl InternalGraph {
    pub fn from_mesh_step(problem: &MeshStepProblem<'_>) -> Self {
        let n = problem.q.len() / 3;
        let dt2 = (problem.dt * problem.dt).max(1e-12);
        let mut free_mask = vec![false; n];
        let mut d_mass = vec![0.0f32; n * 9];
        let mut d_stiff = vec![0.0f32; n * 9];
        let mut d_ext = vec![0.0f32; n * 9];
        let mut has_ext = false;
        let fiber_kind = match problem.node_kind {
            Some(fk) if fk.len() == n => fk.to_vec(),
            _ => vec![GEODE_FIBER_DEFORMABLE; n],
        };
        for v in 0..n {
            let b = v * 3;
            let wx = problem.inv_mass.get(b).copied().unwrap_or(0.0);
            let wy = problem.inv_mass.get(b + 1).copied().unwrap_or(wx);
            let wz = problem.inv_mass.get(b + 2).copied().unwrap_or(wx);
            free_mask[v] = wx > 0.0 || wy > 0.0 || wz > 0.0;
            let dst = &mut d_mass[v * 9..(v + 1) * 9];
            if free_mask[v] {
                let mx = if wx > 0.0 { 1.0 / (wx * dt2) } else { 1.0 };
                let my = if wy > 0.0 { 1.0 / (wy * dt2) } else { mx };
                let mz = if wz > 0.0 { 1.0 / (wz * dt2) } else { mx };
                dst[0] = mx;
                dst[4] = my;
                dst[8] = mz;
            } else {
                dst[0] = 1.0;
                dst[4] = 1.0;
                dst[8] = 1.0;
            }
        }
        let mut raw_edges: Vec<((u32, u32), f32, f32, u8)> = Vec::new();
        let mut transverse_ratio = 0.05f32;
        if let Some(topo) = problem.topology {
            transverse_ratio = topo.transverse_stiffness_ratio.clamp(0.0, 1.0);
            raw_edges.reserve(topo.col_idx.len());
            for i in 0..topo.row_ptr.len().saturating_sub(1).min(n) {
                for e in (topo.row_ptr[i] as usize)..(topo.row_ptr[i + 1] as usize) {
                    let Some(&j_u32) = topo.col_idx.get(e) else {
                        continue;
                    };
                    let j = j_u32 as usize;
                    if j >= n || i == j {
                        continue;
                    }
                    let (u, v) = if i < j {
                        (i as u32, j_u32)
                    } else {
                        (j_u32, i as u32)
                    };
                    let k = topo.edge_stiffness.get(e).copied().unwrap_or(1.0).max(0.0);
                    let rl = topo.edge_rest_len.get(e).copied().unwrap_or(0.0).max(0.0);
                    let ek = topo
                        .edge_kind
                        .and_then(|ks| ks.get(e).copied())
                        .unwrap_or(GEODE_EDGE_ELASTIC);
                    raw_edges.push(((u, v), k, rl, ek));
                }
            }
        }
        raw_edges.sort_by_key(|x| x.0);
        let mut edges = Vec::with_capacity(raw_edges.len() / 2 + 1);
        let mut idx = 0usize;
        while idx < raw_edges.len() {
            let (u, v) = raw_edges[idx].0;
            let (mut k_sum, mut rl_sum, mut ek, mut cnt) =
                (raw_edges[idx].1, raw_edges[idx].2, raw_edges[idx].3, 1u32);
            idx += 1;
            while idx < raw_edges.len() && raw_edges[idx].0 == (u, v) {
                k_sum += raw_edges[idx].1;
                rl_sum += raw_edges[idx].2;
                ek = ek.max(raw_edges[idx].3);
                cnt += 1;
                idx += 1;
            }
            let inv_c = 1.0 / (cnt as f32);
            let k = (k_sum * inv_c).max(1e-12);
            let rl = rl_sum * inv_c;
            let (bu, bv) = ((u as usize) * 3, (v as usize) * 3);
            let diff = [
                problem.q[bv] - problem.q[bu],
                problem.q[bv + 1] - problem.q[bu + 1],
                problem.q[bv + 2] - problem.q[bu + 2],
            ];
            let (e_hat, len) = safe_unit3(diff, 1e-8);
            let strain = if rl > 1e-6 { (len - rl) / rl } else { 0.0 };
            let iso_ratio = match ek {
                GEODE_EDGE_SCALAR_FLUX | GEODE_EDGE_ACOUSTIC_FLUX => 1.0,
                GEODE_EDGE_CONTACT => 0.05,
                GEODE_EDGE_ELASTIC => transverse_ratio,
                _ => 0.5,
            };
            edges.push(InternalEdge {
                src: u,
                dst: v,
                stiffness: k,
                stiffness_rot: 0.0,
                rest_len: rl,
                edge_dir: e_hat,
                strain: strain.clamp(-5.0, 5.0),
                edge_kind: ek,
                iso_ratio,
                edge_aniso: (1.0 - iso_ratio).clamp(0.0, 1.0),
                rot_aniso: [1.0, 1.0],
                edge_mid: Some([
                    0.5 * (problem.q[bu] + problem.q[bv]),
                    0.5 * (problem.q[bu + 1] + problem.q[bv + 1]),
                    0.5 * (problem.q[bu + 2] + problem.q[bv + 2]),
                ]),
            });
            let (k_perp, dk) = (iso_ratio * k, k * (1.0 - iso_ratio));
            let block = [
                k_perp + dk * e_hat[0] * e_hat[0],
                dk * e_hat[0] * e_hat[1],
                dk * e_hat[0] * e_hat[2],
                dk * e_hat[1] * e_hat[0],
                k_perp + dk * e_hat[1] * e_hat[1],
                dk * e_hat[1] * e_hat[2],
                dk * e_hat[2] * e_hat[0],
                dk * e_hat[2] * e_hat[1],
                k_perp + dk * e_hat[2] * e_hat[2],
            ];
            for node_idx in [u as usize, v as usize] {
                if free_mask[node_idx] {
                    let dst = &mut d_stiff[node_idx * 9..(node_idx + 1) * 9];
                    for c in 0..9 {
                        dst[c] += block[c];
                    }
                }
            }
        }
        if let Some(h_diag) = problem.diag_hessian
            && h_diag.len() == n * 3
        {
            for v in 0..n {
                if free_mask[v] {
                    for a in 0..3 {
                        let di = v * 9 + a * 4;
                        let cur = d_mass[di] + d_stiff[di];
                        let extra = (h_diag[v * 3 + a] - cur).max(0.0);
                        if extra > 0.0 {
                            d_ext[di] += extra;
                            has_ext = true;
                        }
                    }
                }
            }
        }
        let mut d_phys = vec![0.0f32; n * 9];
        let mut stiff_ratio = vec![0.0f32; n];
        for v in 0..n {
            let base = v * 9;
            if !free_mask[v] {
                d_phys[base] = 1.0;
                d_phys[base + 4] = 1.0;
                d_phys[base + 8] = 1.0;
                continue;
            }
            for c in 0..9 {
                d_phys[base + c] = d_mass[base + c] + d_stiff[base + c] + d_ext[base + c];
            }
            let tr_s = d_stiff[base]
                + d_stiff[base + 4]
                + d_stiff[base + 8]
                + d_ext[base]
                + d_ext[base + 4]
                + d_ext[base + 8];
            let tr_p = (d_phys[base] + d_phys[base + 4] + d_phys[base + 8]).max(1e-12);
            stiff_ratio[v] = (tr_s / tr_p).clamp(0.0, 1.0);
        }
        let node_pos = (0..n)
            .map(|v| [problem.q[v * 3], problem.q[v * 3 + 1], problem.q[v * 3 + 2]])
            .collect();
        Self {
            num_nodes: n,
            dof_dim: 3,
            fiber_kind,
            free_mask,
            lane_free_mask: None,
            d_phys,
            d_mass: Some(d_mass),
            d_ext: has_ext.then_some(d_ext),
            stiff_ratio,
            edges,
            j_src: None,
            j_dst: None,
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: Some(node_pos),
            node_radius: None,
            nullspace_zero_mean: None,
            external_6dof: false,
        }
    }

    pub fn from_physics_graph(graph: &PhysicsGraph, use_true_sheaf: bool) -> Self {
        let n = graph.num_nodes;
        let fiber_kind: Vec<u8> = graph.node_kind.iter().map(|k| k.as_u8()).collect();
        let edges: Vec<InternalEdge> = graph
            .edges
            .iter()
            .map(|e| {
                let rot_aniso = if e.stiffness_rot > 0.0
                    && e.aniso[1].is_finite()
                    && e.aniso[2].is_finite()
                    && e.aniso[1] > 0.0
                    && e.aniso[2] > 0.0
                {
                    [e.aniso[1].clamp(0.05, 4.0), e.aniso[2].clamp(0.05, 4.0)]
                } else {
                    [1.0, 1.0]
                };
                InternalEdge {
                    src: e.src,
                    dst: e.dst,
                    stiffness: e.stiffness,
                    stiffness_rot: e.stiffness_rot,
                    rest_len: e.rest_len,
                    edge_dir: e.edge_dir,
                    strain: e.strain,
                    edge_kind: e.kind.as_u8(),
                    iso_ratio: e.iso_ratio,
                    edge_aniso: (1.0 - e.aniso[0]).clamp(0.0, 1.0),
                    rot_aniso,
                    edge_mid: e.midpoint,
                }
            })
            .collect();

        if graph.dof_layout_6dof {
            let mut d_phys = vec![0.0f32; n * 36];
            if let Some(d6) = &graph.d_phys6
                && d6.len() == n
            {
                for (i, blk) in d6.iter().enumerate() {
                    d_phys[i * 36..(i + 1) * 36].copy_from_slice(blk);
                }
            } else {
                for i in 0..n {
                    let b = graph.d_phys.get(i).copied().unwrap_or_else(mat3_eye);
                    let dst = &mut d_phys[i * 36..(i + 1) * 36];
                    for r in 0..3 {
                        for c in 0..3 {
                            dst[r * 6 + c] = b[r * 3 + c];
                            dst[(r + 3) * 6 + (c + 3)] = b[r * 3 + c];
                        }
                    }
                }
            }
            let d_ext_6 = graph.d_ext.as_ref().filter(|de| de.len() == n).map(|de| {
                let mut out = vec![0.0f32; n * 36];
                for (i, blk) in de.iter().enumerate() {
                    let dst = &mut out[i * 36..(i + 1) * 36];
                    for r in 0..3 {
                        for c in 0..3 {
                            dst[r * 6 + c] = blk[r * 3 + c];
                        }
                    }
                }
                out
            });
            // Native 6-DOF Steiner congruence scaling E = diag(I_3, r_gyr^{-1} I_3) and Level-0
            // SE(3) restriction maps (j_src, j_dst) are applied uniformly in `fuse_rigid_pairs_to_6dof_gauge`.
            return Self {
                num_nodes: n,
                dof_dim: 6,
                fiber_kind,
                free_mask: graph.free_mask.clone(),
                lane_free_mask: None,
                d_phys,
                d_mass: None,
                d_ext: d_ext_6,
                stiff_ratio: graph.stiff_ratio.clone(),
                edges,
                j_src: None,
                j_dst: None,
                rigid_pairs: None,
                d_rigid6: None,
                node_pos: graph.node_pos.clone(),
                node_radius: None,
                nullspace_zero_mean: graph.nullspace_zero_mean.clone(),
                external_6dof: true,
            };
        }

        let (j_src, j_dst) = use_true_sheaf
            .then(|| build_level0_3dof_flux_maps(&edges, &fiber_kind))
            .flatten()
            .unzip();
        let mut d_phys = Vec::with_capacity(n * 9);
        for blk in &graph.d_phys {
            d_phys.extend_from_slice(blk);
        }
        let d_mass = graph.d_mass.as_ref().map(|dm| {
            let mut out = Vec::with_capacity(dm.len() * 9);
            for blk in dm {
                out.extend_from_slice(blk);
            }
            out
        });
        let d_ext = graph.d_ext.as_ref().map(|de| {
            let mut out = Vec::with_capacity(de.len() * 9);
            for blk in de {
                out.extend_from_slice(blk);
            }
            out
        });
        Self {
            num_nodes: n,
            dof_dim: 3,
            fiber_kind,
            free_mask: graph.free_mask.clone(),
            lane_free_mask: None,
            d_phys,
            d_mass,
            d_ext,
            stiff_ratio: graph.stiff_ratio.clone(),
            edges,
            j_src,
            j_dst,
            rigid_pairs: graph.rigid_pairs.clone(),
            d_rigid6: graph.d_rigid6.clone(),
            node_pos: graph.node_pos.clone(),
            node_radius: None,
            nullspace_zero_mean: graph.nullspace_zero_mean.clone(),
            external_6dof: false,
        }
    }
}

#[inline]
pub(crate) fn frob_inner(a: &[f32], b: &[f32], dd: usize) -> f32 {
    let mut acc = 0.0f32;
    for k in 0..dd {
        acc += a[k] * b[k];
    }
    acc
}

pub(crate) fn j_t_w_j(j: &[f32], w: &[f32], d: usize, out: &mut [f32]) {
    let mut wj = [0.0f32; 36];
    mat_d_mul_into(w, j, d, &mut wj[..d * d]);
    for r in 0..d {
        for c in 0..d {
            let mut acc = 0.0f32;
            for k in 0..d {
                acc += j[k * d + r] * wj[k * d + c];
            }
            out[r * d + c] = acc;
        }
    }
}

fn j_c_j_t(j: &[f32], c_mat: &[f32], d: usize, out: &mut [f32]) {
    let mut jc = [0.0f32; 36];
    mat_d_mul_into(j, c_mat, d, &mut jc[..d * d]);
    for r in 0..d {
        for col in 0..d {
            let mut acc = 0.0f32;
            for k in 0..d {
                acc += jc[r * d + k] * j[col * d + k];
            }
            out[r * d + col] = acc;
        }
    }
}

/// Track 11: Precompute Anderson–Duffin anisotropic edge-tensor sheaf normalization on `level`
/// (exact mirror of `geode/sheaf.py::compute_anisotropic_sheaf_edge_tensors`).
pub(crate) fn compute_anisotropic_sheaf_edge_tensors(
    level: &mut AmgLevel,
    use_true_sheaf: bool,
    use_aniso_tensor_sheaf: bool,
    precomputed_w_tilde: Option<&[f32]>,
) {
    let n = level.num_nodes;
    let d = level.dof_dim;
    let dd = d * d;
    let e_cnt = level.edges.len();
    if e_cnt == 0 {
        level.edge_w_tilde.clear();
        level.edge_w_hat.clear();
        level.edge_w_sqrt_hat.clear();
        level.edge_k_eff_ratio.clear();
        level.edge_k_norm.clear();
        return;
    }

    let use_j = use_true_sheaf && level.j_src.is_some() && level.j_dst.is_some();
    let mut d_pinv = vec![0.0f32; n * dd];
    for v in 0..n {
        let di = &level.d_inv_sqrt[v * dd..(v + 1) * dd];
        mat_d_mul_into(di, di, d, &mut d_pinv[v * dd..(v + 1) * dd]);
    }

    let is_gal = precomputed_w_tilde.is_some_and(|w| w.len() == e_cnt * dd);
    let mut c_node = Vec::new();
    if !is_gal && use_aniso_tensor_sheaf {
        let mut deg_cnt = vec![0.0f32; n];
        for e in &level.edges {
            deg_cnt[e.src as usize] += 1.0;
            deg_cnt[e.dst as usize] += 1.0;
        }
        c_node.resize(n * dd, 0.0f32);
        let mut tmp = [0.0f32; 36];
        for v in 0..n {
            let deg = deg_cnt[v].max(1.0);
            let di = &level.d_inv_sqrt[v * dd..(v + 1) * dd];
            let phi_inv = &level.phi_inv_safe[v * dd..(v + 1) * dd];
            mat_d_mul_into(phi_inv, di, d, &mut tmp[..dd]);
            mat_d_mul_into(di, &tmp[..dd], d, &mut c_node[v * dd..(v + 1) * dd]);
            for x in &mut c_node[v * dd..(v + 1) * dd] {
                *x *= deg;
            }
        }
    }

    let mut w_raw_all = vec![0.0f32; e_cnt * dd];
    let mut w_tilde = vec![0.0f32; e_cnt * dd];
    let mut k_deg = vec![0.0f32; n * dd];
    let mut k_u_all = vec![0.0f32; e_cnt * dd];
    let mut k_v_all = vec![0.0f32; e_cnt * dd];

    let each = (
        level.edges.par_iter(),
        w_raw_all.par_chunks_mut(dd),
        w_tilde.par_chunks_mut(dd),
        k_u_all.par_chunks_mut(dd),
        k_v_all.par_chunks_mut(dd),
    );
    let each = each.into_par_iter().with_min_len(PAR_MIN).enumerate();
    each.for_each(|(ei, (e, w_raw, wt, ku, kv))| {
        let (su, sv) = (e.src as usize, e.dst as usize);
        let k_e = e.stiffness.max(0.0);
        let iso = e.iso_ratio.clamp(0.0, 1.0);
        let e_nsq = dot3(e.edge_dir, e.edge_dir);
        let is_scalar_end = level.fiber_kind[su] == GEODE_FIBER_SCALAR_FIELD
            || level.fiber_kind[sv] == GEODE_FIBER_SCALAR_FIELD;
        let has_dir = e_nsq > 1e-10
            && !is_scalar_end
            && e.edge_kind != GEODE_EDGE_SCALAR_FLUX
            && e.edge_kind != GEODE_EDGE_ACOUSTIC_FLUX
            && e.edge_kind != GEODE_EDGE_FSI_COUPLE;
        let mut eh = [0.0f32; 3];
        if has_dir {
            let inv_n = e_nsq.max(1e-12).sqrt().recip();
            eh = [
                e.edge_dir[0] * inv_n,
                e.edge_dir[1] * inv_n,
                e.edge_dir[2] * inv_n,
            ];
            let (k_p, dk) = (k_e * iso, k_e * (1.0 - iso));
            for r in 0..3 {
                for c in 0..3 {
                    w_raw[r * d + c] = dk * eh[r] * eh[c] + if r == c { k_p } else { 0.0 };
                }
            }
        } else {
            for a in 0..3 {
                w_raw[a * d + a] = k_e;
            }
        }
        if d == 6 {
            let [r_tors, r_bend] = e.rot_aniso;
            let iso_rot = (r_tors - r_bend).abs() < 1e-4 && (r_bend - 1.0).abs() < 1e-4;
            if has_dir && !iso_rot {
                let (kb, dr) = (k_e * r_bend, k_e * (r_tors - r_bend));
                for r in 0..3 {
                    for c in 0..3 {
                        w_raw[(r + 3) * 6 + (c + 3)] =
                            dr * eh[r] * eh[c] + if r == c { kb } else { 0.0 };
                    }
                }
            } else {
                for a in 3..6 {
                    w_raw[a * 6 + a] = k_e * r_bend;
                }
            }
        }

        if let Some(pre) = precomputed_w_tilde
            && is_gal
        {
            let p = &pre[ei * dd..(ei + 1) * dd];
            for r in 0..d {
                for c in 0..d {
                    wt[r * d + c] = 0.5 * (p[r * d + c] + p[c * d + r]);
                }
            }
        } else if use_aniso_tensor_sheaf {
            let (mut cu, mut cv) = ([0.0f32; 36], [0.0f32; 36]);
            if use_j {
                let js = &level.j_src.as_deref().unwrap()[ei * dd..(ei + 1) * dd];
                let jd = &level.j_dst.as_deref().unwrap()[ei * dd..(ei + 1) * dd];
                j_c_j_t(js, &c_node[su * dd..(su + 1) * dd], d, &mut cu[..dd]);
                j_c_j_t(jd, &c_node[sv * dd..(sv + 1) * dd], d, &mut cv[..dd]);
            } else {
                cu[..dd].copy_from_slice(&c_node[su * dd..(su + 1) * dd]);
                cv[..dd].copy_from_slice(&c_node[sv * dd..(sv + 1) * dd]);
            }
            let mut c_bar = [0.0f32; 36];
            for r in 0..d {
                for c in 0..d {
                    let s = 0.5 * (cu[r * d + c] + cv[r * d + c]);
                    let st = 0.5 * (cu[c * d + r] + cv[c * d + r]);
                    c_bar[r * d + c] = 0.5 * (s + st);
                }
            }
            let rot_is_eye = d == 3
                || ((e.rot_aniso[0] - 1.0).abs() < 1e-4 && (e.rot_aniso[1] - 1.0).abs() < 1e-4);
            let is_iso_eye = (!has_dir || iso >= 0.999) && rot_is_eye;
            let res =
                anderson_duffin_parallel_sum_d(w_raw, &c_bar[..dd], d, 1e-12, is_iso_eye, k_e);
            wt.copy_from_slice(&res[..dd]);
        } else {
            for a in 0..d {
                wt[a * d + a] = k_e;
            }
        }

        if use_j {
            let js = &level.j_src.as_deref().unwrap()[ei * dd..(ei + 1) * dd];
            let jd = &level.j_dst.as_deref().unwrap()[ei * dd..(ei + 1) * dd];
            j_t_w_j(js, wt, d, ku);
            j_t_w_j(jd, wt, d, kv);
        } else {
            ku.copy_from_slice(wt);
            kv.copy_from_slice(wt);
        }
    });
    // In the edges' own order, so that the sums come out the same on any number of cores.
    for (ei, e) in level.edges.iter().enumerate() {
        let (su, sv) = (e.src as usize, e.dst as usize);
        for k in 0..dd {
            k_deg[su * dd + k] += k_u_all[ei * dd + k];
            k_deg[sv * dd + k] += k_v_all[ei * dd + k];
        }
    }

    let has_nodal_metric = level.d_mass.is_some() || level.d_ext.is_some();
    let spectral_bound = |v: usize| {
        let (mut tmp, mut dkd, mut gq) = ([0.0f32; 36], [0.0f32; 36], [0.0f32; 36]);
        let di = &level.d_inv_sqrt[v * dd..(v + 1) * dd];
        let kd = &k_deg[v * dd..(v + 1) * dd];
        mat_d_mul_into(kd, di, d, &mut tmp[..dd]);
        mat_d_mul_into(di, &tmp[..dd], d, &mut dkd[..dd]);
        let qi = &level.q_inv_sqrt[v * dd..(v + 1) * dd];
        mat_d_mul_into(&dkd[..dd], qi, d, &mut tmp[..dd]);
        mat_d_mul_into(qi, &tmp[..dd], d, &mut gq[..dd]);
        let mut rv = sym_psd_spectral_radius_bound_d(&gq[..dd], d);

        if !is_gal && has_nodal_metric {
            let phi_blk = &level.phi_blocks[v * dd..(v + 1) * dd];
            let mut phi_is = [0.0f32; 36];
            if crate::math::is_diag_f32(phi_blk, d) {
                for k in 0..d {
                    let v_k = f64::from(phi_blk[k * d + k]);
                    if v_k > 1e-3 {
                        phi_is[k * d + k] = (1.0 / v_k.sqrt()) as f32;
                    }
                }
            } else if d == 3 {
                let (eigs, q) = sym_jacobi::<3>(phi_blk);
                let mut ev = [0.0f64; 3];
                for k in 0..3 {
                    if eigs[k] > 1e-3 {
                        ev[k] = 1.0 / eigs[k].sqrt();
                    }
                }
                let r64 = reconstruct_sym_f64::<3, 9>(&q, &ev);
                for k in 0..9 {
                    phi_is[k] = r64[k] as f32;
                }
            } else {
                let (eigs, q) = sym_jacobi::<6>(phi_blk);
                let mut ev = [0.0f64; 6];
                for k in 0..6 {
                    if eigs[k] > 1e-3 {
                        ev[k] = 1.0 / eigs[k].sqrt();
                    }
                }
                let r64 = reconstruct_sym_f64::<6, 36>(&q, &ev);
                for k in 0..36 {
                    phi_is[k] = r64[k] as f32;
                }
            }
            mat_d_mul_into(&dkd[..dd], &phi_is[..dd], d, &mut tmp[..dd]);
            mat_d_mul_into(&phi_is[..dd], &tmp[..dd], d, &mut gq[..dd]);
            rv = rv.max(sym_psd_spectral_radius_bound_d(&gq[..dd], d));
        }
        rv
    };
    let nodes = (0..n).into_par_iter().with_min_len(PAR_MIN);
    let rho_v: Vec<f32> = nodes.map(spectral_bound).collect();

    let mut w_hat = vec![0.0f32; e_cnt * dd];
    let mut w_sqrt_hat = vec![0.0f32; e_cnt * dd];
    let mut k_eff_ratio = vec![0.0f32; e_cnt];
    let mut k_norm = vec![0.0f32; e_cnt];
    let d_act: Vec<f32> = (0..n)
        .map(|v| {
            let p = &level.p_active[v * dd..(v + 1) * dd];
            (0..d).map(|a| p[a * d + a]).sum::<f32>().max(1.0)
        })
        .collect();

    let each = (
        level.edges.par_iter(),
        w_hat.par_chunks_mut(dd),
        w_sqrt_hat.par_chunks_mut(dd),
        k_eff_ratio.par_iter_mut(),
        k_norm.par_iter_mut(),
    );
    let each = each.into_par_iter().with_min_len(PAR_MIN).enumerate();
    each.for_each(|(ei, (e, wh, ws_hat, eff, norm))| {
        let (su, sv) = (e.src as usize, e.dst as usize);
        let rho_e = rho_v[su].max(rho_v[sv]);
        let inv_rho = if is_gal {
            1.0 / rho_e.max(1.0)
        } else if rho_e > 0.0 {
            1.0 / rho_e.max(1e-30)
        } else {
            0.0
        };
        let wt = &w_tilde[ei * dd..(ei + 1) * dd];
        for k in 0..dd {
            wh[k] = wt[k] * inv_rho;
        }
        let ws = sym_psd_sqrt_d(wh, d, 1e-12);
        ws_hat.copy_from_slice(&ws[..dd]);

        let wr = &w_raw_all[ei * dd..(ei + 1) * dd];
        let tr_raw: f32 = (0..d).map(|a| wr[a * d + a]).sum::<f32>().max(1e-30);
        let tr_tilde: f32 = (0..d).map(|a| wt[a * d + a]).sum::<f32>().max(0.0);
        *eff = (tr_tilde / tr_raw).clamp(0.0, 1.0);

        let tr_u = frob_inner(
            &d_pinv[su * dd..(su + 1) * dd],
            &k_u_all[ei * dd..(ei + 1) * dd],
            dd,
        )
        .max(0.0);
        let tr_v = frob_inner(
            &d_pinv[sv * dd..(sv + 1) * dd],
            &k_v_all[ei * dd..(ei + 1) * dd],
            dd,
        )
        .max(0.0);
        *norm = 0.5 * (tr_u / d_act[su] + tr_v / d_act[sv]) * inv_rho;
    });

    level.edge_w_tilde = w_tilde;
    level.edge_w_hat = w_hat;
    level.edge_w_sqrt_hat = w_sqrt_hat;
    level.edge_k_eff_ratio = k_eff_ratio;
    level.edge_k_norm = k_norm;
}

/// Near-Nullspace Fiber Selection: keep pure scalar fields and 2-level Kronecker-isotropic 3-DOF
/// Laplacians in 3-DOF coarse space, while lifting anisotropic/shell/rotational/3+-level graphs to 6-DOF.
pub(crate) fn level_needs_6dof_coarse(lvl: &AmgLevel) -> bool {
    let all_scalar = lvl
        .fiber_kind
        .iter()
        .all(|&fk| fk == GEODE_FIBER_SCALAR_FIELD);
    if all_scalar {
        return false;
    }
    if lvl.free_mask.iter().filter(|&&f| f).count() > 200 {
        return true;
    }
    if lvl
        .d_ext
        .as_deref()
        .is_some_and(|de| de.iter().any(|&x| x > 0.0))
    {
        return true;
    }
    if lvl.edges.iter().any(|e| {
        let is_scalar_end = lvl.fiber_kind[e.src as usize] == GEODE_FIBER_SCALAR_FIELD
            || lvl.fiber_kind[e.dst as usize] == GEODE_FIBER_SCALAR_FIELD;
        !is_scalar_end
            && e.edge_kind != GEODE_EDGE_SCALAR_FLUX
            && e.edge_kind != GEODE_EDGE_ACOUSTIC_FLUX
            && e.edge_kind != GEODE_EDGE_FSI_COUPLE
            && e.iso_ratio < 0.95
    }) {
        return true;
    }
    if lvl.fiber_kind.iter().any(|&fk| {
        matches!(
            fk,
            GEODE_FIBER_RIGID_6DOF | GEODE_FIBER_RIGID_ANGULAR | GEODE_FIBER_COSSERAT_ROD
        )
    }) {
        return true;
    }
    lvl.dof_dim == 3
        && (0..lvl.num_nodes).any(|i| {
            lvl.free_mask[i] && lvl.fiber_kind[i] != GEODE_FIBER_SCALAR_FIELD && {
                let b = &lvl.d_phys[i * 9..i * 9 + 9];
                let t = (b[0] + b[4] + b[8]) / 3.0;
                let off2 = 2.0 * (b[1] * b[1] + b[2] * b[2] + b[5] * b[5]);
                let dev2 = (b[0] - t).powi(2) + (b[4] - t).powi(2) + (b[8] - t).powi(2) + off2;
                let f2 = b[0] * b[0] + b[4] * b[4] + b[8] * b[8] + off2;
                f2 > 1e-24 && dev2 > 0.01 * f2
            }
        })
}
