//! Track 1 6-DOF rigid-body near-nullspace SA-AMG math: cyclic Jacobi 3×3/6×6 spectral
//! decompositions, dimensionless rigid transfer basis $B_i$, Galerkin 6×6 coarsening, and
//! kinematic 6×6 / 3×3 Cellular Sheaf edge restriction maps $(J_{\text{src}}, J_{\text{dst}})$.

use super::sheaf::{dot3, is_axial_fiber, is_polar_fiber, mat3_eye, GeodeAmgLevel, GeodeSheafEdge};
use super::spec::GEODE_FIBER_SCALAR_FIELD;

/// Exact `f64` cyclic Jacobi eigendecomposition for symmetric `D×D` (`D = 3` or `6`) blocks.
pub(super) fn sym_jacobi<const D: usize>(a: &[f32]) -> ([f64; D], [[f64; D]; D]) {
    let mut m = [[0.0f64; D]; D];
    let mut scale = 0.0f64;
    for i in 0..D {
        m[i][i] = f64::from(a[i * D + i]);
        scale += m[i][i].abs();
        for j in (i + 1)..D {
            let s = 0.5 * (f64::from(a[i * D + j]) + f64::from(a[j * D + i]));
            m[i][j] = s;
            m[j][i] = s;
        }
    }
    scale = scale.max(1.0);
    let mut q = [[0.0f64; D]; D];
    for (i, row) in q.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let sweeps = if D <= 3 { 12 } else { 24 };
    for _ in 0..sweeps {
        let mut max_off = 0.0f64;
        for (p, row) in m.iter().enumerate() {
            for &val in &row[(p + 1)..] {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off <= 1e-15 * scale {
            break;
        }
        for p in 0..D {
            for r in (p + 1)..D {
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
                let (app, arr) = (m[p][p], m[r][r]);
                m[p][p] = app - t * apq;
                m[r][r] = arr + t * apq;
                m[p][r] = 0.0;
                m[r][p] = 0.0;
                for k in 0..D {
                    if k == p || k == r {
                        continue;
                    }
                    let (apk, ark) = (m[p][k], m[r][k]);
                    m[p][k] = c * apk - s * ark;
                    m[k][p] = m[p][k];
                    m[r][k] = s * apk + c * ark;
                    m[k][r] = m[r][k];
                }
                for row in &mut q {
                    let (qp, qr) = (row[p], row[r]);
                    row[p] = c * qp - s * qr;
                    row[r] = s * qp + c * qr;
                }
            }
        }
    }
    let mut eigs = [0.0f64; D];
    for i in 0..D {
        eigs[i] = m[i][i];
    }
    (eigs, q)
}

fn reconstruct_sym<const D: usize, const DD: usize>(
    q: &[[f64; D]; D],
    vals: &[f64; D],
) -> [f32; DD] {
    let mut out = [0.0f32; DD];
    for i in 0..D {
        for j in 0..D {
            let mut acc = 0.0f64;
            for k in 0..D {
                acc += q[i][k] * q[j][k] * vals[k];
            }
            out[i * D + j] = acc as f32;
        }
    }
    out
}

/// Exact $O(3)$-equivariant $(A^{1/2}, A^{-1/2})$ for a 3×3 SPD matrix via `f64` cyclic Jacobi.
pub fn sym_sqrt_and_inv_sqrt_3x3(a: [f32; 9], eps: f32) -> ([f32; 9], [f32; 9]) {
    let (eigs, q) = sym_jacobi::<3>(&a);
    let eps64 = f64::from(eps).max(1e-12);
    let (mut s_val, mut inv_val) = ([0.0f64; 3], [0.0f64; 3]);
    for k in 0..3 {
        s_val[k] = eigs[k].max(eps64).sqrt();
        inv_val[k] = 1.0 / s_val[k];
    }
    (
        reconstruct_sym::<3, 9>(&q, &s_val),
        reconstruct_sym::<3, 9>(&q, &inv_val),
    )
}

/// Exact $O(6)$-equivariant $(A^{1/2}, A^{-1/2})$ for a 6×6 SPD block (coupled 6-DOF rigid body).
pub(super) fn sym_sqrt_and_inv_sqrt_6x6(a: &[f32; 36], eps: f32) -> ([f32; 36], [f32; 36]) {
    let (eigs, q) = sym_jacobi::<6>(a);
    let eps64 = f64::from(eps).max(1e-12);
    let (mut s_val, mut inv_val) = ([0.0f64; 6], [0.0f64; 6]);
    for k in 0..6 {
        s_val[k] = eigs[k].max(eps64).sqrt();
        inv_val[k] = 1.0 / s_val[k];
    }
    (
        reconstruct_sym::<6, 36>(&q, &s_val),
        reconstruct_sym::<6, 36>(&q, &inv_val),
    )
}

/// Exact $O(6)$-equivariant symmetric pseudoinverse square root $(A^{1/2}, A^{+1/2}, P_{\text{active}})$.
pub(super) fn sym_pinv_sqrt_6x6(
    a: &[f32; 36],
    rel_tol: f64,
    abs_eps: f64,
) -> ([f32; 36], [f32; 36], [f32; 36]) {
    let (eigs, q) = sym_jacobi::<6>(a);
    let lam_max = eigs.iter().copied().fold(abs_eps, f64::max);
    let thresh = (rel_tol * lam_max).max(abs_eps);
    let (mut s_val, mut pinv_val, mut act_val) = ([0.0f64; 6], [0.0f64; 6], [0.0f64; 6]);
    for k in 0..6 {
        if eigs[k] > thresh {
            let s = eigs[k].sqrt();
            s_val[k] = s;
            pinv_val[k] = 1.0 / s;
            act_val[k] = 1.0;
        }
    }
    (
        reconstruct_sym::<6, 36>(&q, &s_val),
        reconstruct_sym::<6, 36>(&q, &pinv_val),
        reconstruct_sym::<6, 36>(&q, &act_val),
    )
}

/// Exact maximum eigenvalue $\lambda_{\max}(A)$ for a symmetric `d×d` (`d = 3` or `6`) block.
pub(super) fn sym_max_eigenvalue_d(a: &[f32], d: usize) -> f32 {
    if d == 3 {
        let (eigs, _) = sym_jacobi::<3>(a);
        eigs[0].max(eigs[1]).max(eigs[2]).max(1e-12) as f32
    } else {
        let (eigs, _) = sym_jacobi::<6>(a);
        eigs.iter().copied().fold(1e-12f64, f64::max) as f32
    }
}

#[inline]
fn set_neg_skew_into(dst: &mut [f32], stride: usize, row_off: usize, col_off: usize, r: [f32; 3]) {
    dst[row_off * stride + col_off + 1] = r[2];
    dst[row_off * stride + col_off + 2] = -r[1];
    dst[(row_off + 1) * stride + col_off] = -r[2];
    dst[(row_off + 1) * stride + col_off + 2] = r[0];
    dst[(row_off + 2) * stride + col_off] = r[1];
    dst[(row_off + 2) * stride + col_off + 1] = -r[0];
}

#[inline]
fn neg_n_cross_skew(n_e: [f32; 3], r: [f32; 3]) -> [f32; 3] {
    [
        r[1] * n_e[2] - r[2] * n_e[1],
        r[2] * n_e[0] - r[0] * n_e[2],
        r[0] * n_e[1] - r[1] * n_e[0],
    ]
}

pub(super) struct Coarse6DofBlocks {
    pub d_coarse: Vec<f32>,
    pub d_mass_c: Option<Vec<f32>>,
    pub dc_sqrt: Vec<f32>,
    pub dc_inv: Vec<f32>,
    pub pc_act: Vec<f32>,
    pub r_blocks: Vec<f32>,
    pub p_c: Vec<[f32; 3]>,
    pub l_c: Vec<f32>,
}

/// Coarsen `prev` into Track 1 6-DOF rigid-body near-nullspace Galerkin stalks.
pub(super) fn coarsen_level_6dof(
    prev: &GeodeAmgLevel,
    f2c: &[u32],
    n_coarse: usize,
    kind_c: &[u8],
    free_c: &[bool],
    eps: f32,
) -> Coarse6DofBlocks {
    let (n_fine, d_fine) = (prev.num_nodes, prev.dof_dim);
    let dd_f = d_fine * d_fine;
    let prev_pos = prev.node_pos.as_deref().unwrap_or(&[]);

    let mut w_node = vec![0.0f32; n_fine];
    let mut w_sum = vec![0.0f32; n_coarse];
    let mut p_c = vec![[0.0f32; 3]; n_coarse];
    for i in 0..n_fine {
        let mut tr = 0.0f32;
        for k in 0..d_fine {
            tr += prev.d_phys[i * dd_f + k * d_fine + k];
        }
        let w = tr.max(1e-12);
        w_node[i] = w;
        let c = f2c[i] as usize;
        w_sum[c] += w;
        for a in 0..3 {
            p_c[c][a] += w * prev_pos[i][a];
        }
    }
    for c in 0..n_coarse {
        let inv = 1.0 / w_sum[c].max(1e-12);
        for v in &mut p_c[c] {
            *v *= inv;
        }
    }

    let mut rad_sq_c = vec![0.0f32; n_coarse];
    let mut p_mean = [0.0f32; 3];
    for i in 0..n_fine {
        let c = f2c[i] as usize;
        let pi = prev_pos[i];
        for a in 0..3 {
            p_mean[a] += pi[a];
        }
        let rel = [pi[0] - p_c[c][0], pi[1] - p_c[c][1], pi[2] - p_c[c][2]];
        let r_extra = prev.coarse_radius.as_deref().map_or(0.0, |r| r[i] * r[i]);
        rad_sq_c[c] += w_node[i] * (dot3(rel, rel) + r_extra);
    }
    let inv_nf = 1.0 / (n_fine.max(1) as f32);
    for v in &mut p_mean {
        *v *= inv_nf;
    }
    let mut scene_rad_sq = 0.0f32;
    for i in 0..n_fine {
        let d0 = [
            prev_pos[i][0] - p_mean[0],
            prev_pos[i][1] - p_mean[1],
            prev_pos[i][2] - p_mean[2],
        ];
        scene_rad_sq += dot3(d0, d0) + prev.coarse_radius.as_deref().map_or(0.0, |r| r[i] * r[i]);
    }
    let spread_thresh = 1e-12 * (scene_rad_sq * inv_nf).max(1e-30);
    let mut l_c = vec![0.0f32; n_coarse];
    for c in 0..n_coarse {
        let rsq = rad_sq_c[c] / w_sum[c].max(1e-12);
        if rsq > spread_thresh {
            l_c[c] = rsq.max(1e-30).sqrt();
        }
    }

    let b_stride = d_fine * 6;
    let mut b_tr = vec![0.0f32; n_fine * b_stride];
    for i in 0..n_fine {
        let c = f2c[i] as usize;
        let fk = kind_c[c];
        let dst = &mut b_tr[i * b_stride..(i + 1) * b_stride];
        if is_polar_fiber(fk) {
            for a in 0..3 {
                dst[a * 6 + a] = 1.0;
            }
            if l_c[c] > 0.0 {
                let inv_l = 1.0 / l_c[c];
                let r_sc = [
                    (prev_pos[i][0] - p_c[c][0]) * inv_l,
                    (prev_pos[i][1] - p_c[c][1]) * inv_l,
                    (prev_pos[i][2] - p_c[c][2]) * inv_l,
                ];
                set_neg_skew_into(dst, 6, 0, 3, r_sc);
                if d_fine == 6 {
                    let ratio = (prev.coarse_radius.as_deref().map_or(0.0, |r| r[i]) * inv_l)
                        .clamp(0.0, 1.0);
                    for a in 0..3 {
                        dst[(3 + a) * 6 + (3 + a)] = ratio;
                    }
                }
            }
        } else if is_axial_fiber(fk) {
            let row_off = if d_fine == 6 { 3 } else { 0 };
            for a in 0..3 {
                dst[(row_off + a) * 6 + (3 + a)] = 1.0;
            }
        } else if fk == GEODE_FIBER_SCALAR_FIELD {
            dst[0] = 1.0;
        }
    }

    let mut d_coarse = vec![0.0f32; n_coarse * 36];
    let mut d_mass_c = prev.d_mass.as_ref().map(|_| vec![0.0f32; n_coarse * 36]);
    let mut tmp = [0.0f32; 36];
    let accum = |dst: &mut [f32], m: &[f32], b: &[f32], tmp: &mut [f32]| {
        for r in 0..d_fine {
            for col in 0..6 {
                let mut acc = 0.0f32;
                for k in 0..d_fine {
                    acc += m[r * d_fine + k] * b[k * 6 + col];
                }
                tmp[r * 6 + col] = acc;
            }
        }
        for r in 0..6 {
            for col in 0..6 {
                let mut acc = 0.0f32;
                for k in 0..d_fine {
                    acc += b[k * 6 + r] * tmp[k * 6 + col];
                }
                dst[r * 6 + col] += acc;
            }
        }
    };
    for i in 0..n_fine {
        let c = f2c[i] as usize;
        let bi = &b_tr[i * b_stride..(i + 1) * b_stride];
        accum(
            &mut d_coarse[c * 36..(c + 1) * 36],
            &prev.d_phys[i * dd_f..(i + 1) * dd_f],
            bi,
            &mut tmp,
        );
        if let (Some(dm_c), Some(dm_p)) = (d_mass_c.as_mut(), prev.d_mass.as_deref()) {
            accum(
                &mut dm_c[c * 36..(c + 1) * 36],
                &dm_p[i * dd_f..(i + 1) * dd_f],
                bi,
                &mut tmp,
            );
        }
    }

    let mut dc_sqrt = vec![0.0f32; n_coarse * 36];
    let mut dc_inv = vec![0.0f32; n_coarse * 36];
    let mut pc_act = vec![0.0f32; n_coarse * 36];
    let abs_eps = f64::from(eps);
    for c in 0..n_coarse {
        if !free_c[c] {
            continue;
        }
        let mut blk = [0.0f32; 36];
        blk.copy_from_slice(&d_coarse[c * 36..(c + 1) * 36]);
        let (s, pinv, pact) = sym_pinv_sqrt_6x6(&blk, 1e-4, abs_eps);
        dc_sqrt[c * 36..(c + 1) * 36].copy_from_slice(&s);
        dc_inv[c * 36..(c + 1) * 36].copy_from_slice(&pinv);
        pc_act[c * 36..(c + 1) * 36].copy_from_slice(&pact);
    }

    let r_stride = 6 * d_fine;
    let mut r_blocks = vec![0.0f32; n_fine * r_stride];
    let mut bt_ds = [0.0f32; 36];
    for i in 0..n_fine {
        let c = f2c[i] as usize;
        let bi = &b_tr[i * b_stride..(i + 1) * b_stride];
        let dsi = &prev.d_sqrt[i * dd_f..(i + 1) * dd_f];
        for r in 0..6 {
            for col in 0..d_fine {
                let mut acc = 0.0f32;
                for k in 0..d_fine {
                    acc += bi[k * 6 + r] * dsi[k * d_fine + col];
                }
                bt_ds[r * d_fine + col] = acc;
            }
        }
        let dci = &dc_inv[c * 36..(c + 1) * 36];
        let r_out = &mut r_blocks[i * r_stride..(i + 1) * r_stride];
        for r in 0..6 {
            for col in 0..d_fine {
                let mut acc = 0.0f32;
                for k in 0..6 {
                    acc += dci[r * 6 + k] * bt_ds[k * d_fine + col];
                }
                r_out[r * d_fine + col] = acc;
            }
        }
    }

    Coarse6DofBlocks {
        d_coarse,
        d_mass_c,
        dc_sqrt,
        dc_inv,
        pc_act,
        r_blocks,
        p_c,
        l_c,
    }
}

/// Build exact kinematic 6×6 Cellular Sheaf restriction maps `(J_src, J_dst)` on coarse edges.
pub(super) fn build_coarse_6dof_edge_maps(
    edges: &[GeodeSheafEdge],
    ce_mid: &[[f32; 3]],
    p_c: &[[f32; 3]],
    l_c: &[f32],
    kind_c: &[u8],
) -> (Vec<f32>, Vec<f32>) {
    let n_ce = edges.len();
    let mut j_src = vec![0.0f32; n_ce * 36];
    let mut j_dst = vec![0.0f32; n_ce * 36];
    let rel_div = |a: [f32; 3], b: [f32; 3], l: f32| -> [f32; 3] {
        [(a[0] - b[0]) / l, (a[1] - b[1]) / l, (a[2] - b[2]) / l]
    };
    for (idx, e) in edges.iter().enumerate() {
        let (u, v) = (e.src as usize, e.dst as usize);
        let (ku, kv) = (kind_c[u], kind_c[v]);
        let js = &mut j_src[idx * 36..(idx + 1) * 36];
        let jd = &mut j_dst[idx * 36..(idx + 1) * 36];
        let (u_pol, v_pol) = (is_polar_fiber(ku), is_polar_fiber(kv));
        let (u_ax, v_ax) = (is_axial_fiber(ku), is_axial_fiber(kv));
        let (u_sc, v_sc) = (
            ku == GEODE_FIBER_SCALAR_FIELD,
            kv == GEODE_FIBER_SCALAR_FIELD,
        );

        if u_pol && v_pol {
            for a in 0..3 {
                js[a * 6 + a] = 1.0;
                jd[a * 6 + a] = 1.0;
            }
            let (lu, lv) = (l_c[u], l_c[v]);
            if lu > 0.0 && lv > 0.0 {
                let l_bar = (lu * lv).sqrt();
                set_neg_skew_into(js, 6, 0, 3, rel_div(ce_mid[idx], p_c[u], lu));
                set_neg_skew_into(jd, 6, 0, 3, rel_div(ce_mid[idx], p_c[v], lv));
                let (wu, wv) = (0.5 * l_bar / lu, 0.5 * l_bar / lv);
                for a in 0..3 {
                    js[(3 + a) * 6 + (3 + a)] = wu;
                    jd[(3 + a) * 6 + (3 + a)] = wv;
                }
            } else if lv > 0.0 {
                set_neg_skew_into(jd, 6, 0, 3, rel_div(p_c[u], p_c[v], lv));
            } else if lu > 0.0 {
                set_neg_skew_into(js, 6, 0, 3, rel_div(p_c[v], p_c[u], lu));
            }
        } else if u_ax && v_ax {
            for a in 0..3 {
                js[(3 + a) * 6 + (3 + a)] = 1.0;
                jd[(3 + a) * 6 + (3 + a)] = 1.0;
            }
        } else if u_sc && v_sc {
            js[0] = 1.0;
            jd[0] = 1.0;
        } else if u_sc && v_pol {
            let n_e = e.edge_dir;
            let rv = if l_c[v] > 0.0 {
                rel_div(ce_mid[idx], p_c[v], l_c[v])
            } else {
                [0.0; 3]
            };
            js[0] = 1.0;
            jd[0..3].copy_from_slice(&n_e);
            jd[3..6].copy_from_slice(&neg_n_cross_skew(n_e, rv));
        } else if u_pol && v_sc {
            let n_e = [-e.edge_dir[0], -e.edge_dir[1], -e.edge_dir[2]];
            let ru = if l_c[u] > 0.0 {
                rel_div(ce_mid[idx], p_c[u], l_c[u])
            } else {
                [0.0; 3]
            };
            js[0..3].copy_from_slice(&n_e);
            js[3..6].copy_from_slice(&neg_n_cross_skew(n_e, ru));
            jd[0] = 1.0;
        }
    }
    (j_src, j_dst)
}

pub(super) fn build_coarse_3dof_fsi_maps(
    edges: &[GeodeSheafEdge],
    kind_c: &[u8],
) -> Option<(Vec<f32>, Vec<f32>)> {
    let has_cross = edges.iter().any(|e| {
        (kind_c[e.src as usize] == GEODE_FIBER_SCALAR_FIELD)
            ^ (kind_c[e.dst as usize] == GEODE_FIBER_SCALAR_FIELD)
    });
    if !has_cross {
        return None;
    }
    let n_ce = edges.len();
    let (mut j_src, mut j_dst) = (vec![0.0f32; n_ce * 9], vec![0.0f32; n_ce * 9]);
    let eye = mat3_eye();
    for (idx, e) in edges.iter().enumerate() {
        let js = &mut j_src[idx * 9..(idx + 1) * 9];
        let jd = &mut j_dst[idx * 9..(idx + 1) * 9];
        let su = kind_c[e.src as usize] == GEODE_FIBER_SCALAR_FIELD;
        let sv = kind_c[e.dst as usize] == GEODE_FIBER_SCALAR_FIELD;
        if su && sv {
            js[0] = 1.0;
            jd[0] = 1.0;
        } else if su && !sv {
            js[0] = 1.0;
            jd[0..3].copy_from_slice(&e.edge_dir);
        } else if !su && sv {
            js[0..3].copy_from_slice(&[-e.edge_dir[0], -e.edge_dir[1], -e.edge_dir[2]]);
            jd[0] = 1.0;
        } else {
            js.copy_from_slice(&eye);
            jd.copy_from_slice(&eye);
        }
    }
    Some((j_src, j_dst))
}

impl super::CapsuleGeodeSlot {
    /// Prepare AMG hierarchy and Level-0 inputs directly from a multiphysics [`GeodeSheafGraph`].
    pub fn prepare_step_from_graph(
        &self,
        graph: &super::GeodeSheafGraph,
        g_phys: &[[f32; 3]],
    ) -> crate::OracleResult<super::GeodePreparedStep> {
        use super::sheaf::{
            build_geode_amg_hierarchy_with_opts, dot3, mat3_mul_vec, mat_d_mul_vec6_f32,
            robust_scale,
        };
        use super::{mat3_from_slice, pad3_to6, Level0History};
        use crate::embedded::VariationalStepMemory;

        Self::validate_graph_dims(graph, g_phys)?;
        let n = graph.num_nodes;
        let hierarchy = build_geode_amg_hierarchy_with_opts(
            graph,
            self.hyper.num_levels,
            1e-8,
            self.hyper.use_6dof_coarse,
            self.hyper.use_true_sheaf,
        );
        let lvl0 = &hierarchy.levels[0];
        let (rigid_pairs, r6_inv_sqrt) = match (graph.rigid_pairs.as_ref(), graph.d_rigid6.as_ref())
        {
            (Some(pairs), Some(d6)) if !pairs.is_empty() && pairs.len() == d6.len() => {
                let r6_inv: Vec<[f32; 36]> = d6
                    .iter()
                    .map(|blk| sym_sqrt_and_inv_sqrt_6x6(blk, 1e-8).1)
                    .collect();
                (Some(pairs.clone()), Some(r6_inv))
            }
            _ => (None, None),
        };
        let zm_mean = graph.nullspace_zero_mean.as_ref().map(|zm| {
            let (s, c) = (0..n.min(zm.len()))
                .filter(|&i| zm[i] && lvl0.free_mask[i])
                .fold((0.0f64, 0usize), |(s, c), i| {
                    (s + f64::from(g_phys[i][0]), c + 1)
                });
            if c > 0 {
                (s / c as f64) as f32
            } else {
                0.0
            }
        });
        let mut g_tilde0 = vec![[0.0f32; 6]; n];
        for i in 0..n {
            if lvl0.free_mask[i] {
                let mut gp = g_phys[i];
                if let (Some(mean), Some(zm)) = (zm_mean, graph.nullspace_zero_mean.as_ref())
                    && i < zm.len()
                    && zm[i]
                {
                    gp[0] -= mean;
                }
                if lvl0.fiber_kind[i] == GEODE_FIBER_SCALAR_FIELD {
                    (gp[1], gp[2]) = (0.0, 0.0);
                }
                g_tilde0[i] = pad3_to6(mat3_mul_vec(
                    &mat3_from_slice(lvl0.block(&lvl0.d_inv_sqrt, i)),
                    gp,
                ));
            }
        }
        if let (Some(pairs), Some(r6_list)) = (rigid_pairs.as_deref(), r6_inv_sqrt.as_deref()) {
            for (&[li, ai], r6) in pairs.iter().zip(r6_list) {
                let (l, a) = (li as usize, ai as usize);
                if l < n && a < n && lvl0.free_mask[l] && lvl0.free_mask[a] {
                    let (gl, ga) = (g_phys[l], g_phys[a]);
                    let gt6 = mat_d_mul_vec6_f32(
                        r6.as_slice(),
                        6,
                        [gl[0], gl[1], gl[2], ga[0], ga[1], ga[2]],
                    );
                    g_tilde0[l] = pad3_to6([gt6[0], gt6[1], gt6[2]]);
                    g_tilde0[a] = pad3_to6([gt6[3], gt6[4], gt6[5]]);
                }
            }
        }
        let g_norms: Vec<f32> = g_tilde0
            .iter()
            .map(|gt| dot3([gt[0], gt[1], gt[2]], [gt[0], gt[1], gt[2]]).sqrt())
            .collect();
        let s_rob = robust_scale(&g_norms, 1e-12);
        let mem = VariationalStepMemory::default();
        let zeros = vec![[0.0f32; 6]; n];
        Ok(self.prepare_step_from_hierarchy(
            hierarchy,
            Level0History {
                g: g_tilde0,
                s1: zeros.clone(),
                s2: zeros.clone(),
                y: zeros.clone(),
                rt: zeros,
                tr: vec![0.0; n],
                s_rob,
                iteration: 0,
            },
            rigid_pairs,
            r6_inv_sqrt,
            &mem,
        ))
    }

    /// Build the exact global SPD preconditioner [`super::GeodeLinearOperator`] directly from a multiphysics [`super::GeodeSheafGraph`].
    pub fn build_spd_operator_from_graph(
        &self,
        graph: &super::GeodeSheafGraph,
        g_phys: &[[f32; 3]],
    ) -> crate::OracleResult<super::GeodeLinearOperator> {
        Self::validate_graph_dims(graph, g_phys)?;
        if graph.num_nodes == 0 {
            return Ok(super::GeodeLinearOperator {
                hyper: self.hyper,
                free_mask: Vec::new(),
                fiber_kind: Vec::new(),
                nullspace_zero_mean: graph.nullspace_zero_mean.clone(),
                d_inv_sqrt: Vec::new(),
                rigid_pairs: None,
                r6_inv_sqrt: None,
                coarse_poly_alphas: Vec::new(),
                caches: Vec::new(),
            });
        }
        let prep = self.prepare_step_from_graph(graph, g_phys)?;
        let (ew, nh) = self.eval_level0_cpu(&prep);
        let mut mem = crate::embedded::VariationalStepMemory::default();
        let (op, _) = self.finish_operator_with_level0(prep, ew, &nh, &mut mem)?;
        Ok(op)
    }
}
