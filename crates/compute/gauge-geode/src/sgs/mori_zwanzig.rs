//! GEODE 0006 Mori–Zwanzig internal-state (`z_c`) 2-hop structurally passive GENERIC closure.
//!
//! Mirrors `geode/closure/mori_zwanzig.py` via Damped Block-Newton Implicit-Midpoint integration
//! over arbitrary graph adjacency `edges`.

use crate::weights::GeodeMzWeights;
use gauge_sim::accel::MoriZwanzigClosureReport;

fn invert_dense_f64(a: &[f64], m: usize) -> Option<Vec<f64>> {
    let w = 2 * m;
    let mut aug = vec![0.0f64; m * w];
    for r in 0..m {
        aug[r * w..r * w + m].copy_from_slice(&a[r * m..(r + 1) * m]);
        aug[r * w + m + r] = 1.0;
    }
    for col in 0..m {
        let (piv_row, piv_abs) = (col..m)
            .map(|r| (r, aug[r * w + col].abs()))
            .max_by(|x, y| x.1.total_cmp(&y.1))?;
        if !piv_abs.is_finite() || piv_abs < 1e-18 {
            return None;
        }
        if piv_row != col {
            for c in 0..w {
                aug.swap(col * w + c, piv_row * w + c);
            }
        }
        let inv_piv = 1.0 / aug[col * w + col];
        for c in col..w {
            aug[col * w + c] *= inv_piv;
        }
        for r in (0..m).filter(|&r| r != col) {
            let f = aug[r * w + col];
            for c in col..w {
                aug[r * w + c] -= f * aug[col * w + c];
            }
        }
    }
    Some(
        (0..m)
            .flat_map(|r| aug[r * w + m..(r + 1) * w].iter().copied())
            .collect(),
    )
}

fn tril_gram(raw: &[f32], m: usize, floor: f64) -> Vec<f64> {
    (0..m * m)
        .map(|idx| {
            let (r, c) = (idx / m, idx % m);
            let s: f64 = (0..=r.min(c))
                .map(|k| f64::from(raw[r * m + k]) * f64::from(raw[c * m + k]))
                .sum();
            s + if r == c { floor } else { 0.0 }
        })
        .collect()
}

#[inline]
fn matmul_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|idx| {
            (0..k)
                .map(|j| a[(idx / n) * k + j] * b[j * n + (idx % n)])
                .sum()
        })
        .collect()
}

struct MzOp {
    n: usize,
    d: usize,
    dz: usize,
    q_z: Vec<f64>,
    j_minus_r_q: Vec<f64>,
    r_p: Vec<f64>,
    b_z: Vec<f64>,
    b_z_nbr: Vec<f64>,
    edges: Vec<(usize, usize, f64)>,
    node_w2: Vec<f64>,
}

impl MzOp {
    fn new(mz: &GeodeMzWeights, n: usize, raw_edges: &[(u32, u32)]) -> Self {
        let (d, dz) = (mz.cfg.state_dim.max(1), mz.cfg.internal_dim.max(1));
        let q_z = tril_gram(&mz.l_q_raw, dz, f64::from(mz.cfg.spd_floor).max(1e-12));
        let r_z = tril_gram(
            &mz.l_rz_raw,
            dz,
            f64::from(mz.cfg.dissipative_floor).max(0.0),
        );
        let r_p = tril_gram(&mz.l_rp_raw, d, 0.0);
        let j_minus_r: Vec<f64> = (0..dz * dz)
            .map(|i| f64::from(mz.a_j[i]) - f64::from(mz.a_j[(i % dz) * dz + (i / dz)]) - r_z[i])
            .collect();
        let j_minus_r_q = matmul_f64(&j_minus_r, &q_z, dz, dz, dz);
        let (mut deg, mut deg_w, mut node_w2) = (vec![0.0f64; n], vec![0.0; n], vec![0.0; n]);
        let filtered: Vec<(usize, usize)> = if mz.cfg.two_hop {
            raw_edges
                .iter()
                .filter_map(|&(su, sv)| {
                    let (u, v) = (su as usize, sv as usize);
                    (u < n && v < n && u != v).then(|| {
                        deg[u] += 1.0;
                        deg[v] += 1.0;
                        (u, v)
                    })
                })
                .collect()
        } else {
            Vec::new()
        };
        let edges = filtered
            .into_iter()
            .map(|(u, v)| {
                let w_e = 1.0 / (deg[u] * deg[v]).max(1.0).sqrt();
                for end in [u, v] {
                    deg_w[end] += w_e;
                    node_w2[end] += w_e * w_e;
                }
                (u, v, w_e)
            })
            .collect();
        for (nw, dw) in node_w2.iter_mut().zip(&deg_w) {
            *nw += dw * dw;
        }
        Self {
            n,
            d,
            dz,
            q_z,
            j_minus_r_q,
            r_p,
            b_z: mz.b_z.iter().map(|&v| f64::from(v)).collect(),
            b_z_nbr: mz.b_z_nbr.iter().map(|&v| f64::from(v)).collect(),
            edges,
            node_w2,
        }
    }

    fn apply_b(&self, v: &[f64], out: &mut [f64], transpose: bool) {
        let (d, dz) = (self.d, self.dz);
        let (in_dim, out_dim) = if transpose { (dz, d) } else { (d, dz) };
        for i in 0..self.n {
            let xi = &v[i * in_dim..(i + 1) * in_dim];
            let oi = &mut out[i * out_dim..(i + 1) * out_dim];
            for r in 0..out_dim {
                oi[r] = (0..in_dim)
                    .map(|c| {
                        let b = if transpose {
                            self.b_z[c * d + r]
                        } else {
                            self.b_z[r * d + c]
                        };
                        b * xi[c]
                    })
                    .sum();
            }
        }
        for &(u, w, we) in &self.edges {
            for r in 0..out_dim {
                let acc: f64 = (0..in_dim)
                    .map(|c| {
                        let b = if transpose {
                            self.b_z_nbr[c * d + r]
                        } else {
                            self.b_z_nbr[r * d + c]
                        };
                        b * (v[u * in_dim + c] - v[w * in_dim + c])
                    })
                    .sum();
                out[u * out_dim + r] += we * acc;
                out[w * out_dim + r] -= we * acc;
            }
        }
    }

    fn quad_z(&self, z: &[f64]) -> f64 {
        let dz = self.dz;
        (0..self.n)
            .map(|i| {
                let zi = &z[i * dz..(i + 1) * dz];
                (0..dz)
                    .map(|r| {
                        0.5 * zi[r] * (0..dz).map(|c| self.q_z[r * dz + c] * zi[c]).sum::<f64>()
                    })
                    .sum::<f64>()
            })
            .sum()
    }

    fn energy(&self, p: &[f64], z: &[f64]) -> f64 {
        0.5 * p.iter().map(|v| v * v).sum::<f64>() + self.quad_z(z)
    }

    fn step_midpoint_once(
        &self,
        p0: &[f64],
        z0: &[f64],
        h: f64,
    ) -> Option<(Vec<f64>, Vec<f64>, bool)> {
        let (n, d, dz) = (self.n, self.d, self.dz);
        let a_z: Vec<f64> = (0..dz * dz)
            .map(|idx| {
                (if idx / dz == idx % dz { 1.0 } else { 0.0 }) - 0.5 * h * self.j_minus_r_q[idx]
            })
            .collect();
        let a_z_inv = invert_dense_f64(&a_z, dz)?;
        let qz_azinv = matmul_f64(&self.q_z, &a_z_inv, dz, dz, dz);
        let schur = |b: &[f64]| -> Vec<f64> {
            let qb = matmul_f64(&qz_azinv, b, dz, dz, d);
            let bt: Vec<f64> = (0..d * dz)
                .map(|idx| b[(idx % dz) * d + (idx / dz)])
                .collect();
            matmul_f64(&bt, &qb, d, dz, d)
                .into_iter()
                .map(|v| 0.5 * h * v)
                .collect()
        };
        let (s_loc, s_nbr) = (schur(&self.b_z), schur(&self.b_z_nbr));
        let mut j_loc_inv = Vec::with_capacity(n * d * d);
        for i in 0..n {
            let w2 = self.node_w2[i];
            let j_blk: Vec<f64> = (0..d * d)
                .map(|idx| {
                    let s = self.r_p[idx] + s_loc[idx] + w2 * s_nbr[idx];
                    (if idx / d == idx % d { 2.0 } else { 0.0 }) + h * s
                })
                .collect();
            j_loc_inv.extend_from_slice(&invert_dense_f64(&j_blk, d)?);
        }

        let (mut b_buf, mut qz_buf, mut bt_buf) =
            (vec![0.0; n * dz], vec![0.0; n * dz], vec![0.0; n * d]);
        let mut eval_res = |pm: &[f64], zm: &mut [f64], res: &mut [f64]| -> f64 {
            self.apply_b(pm, &mut b_buf, false);
            for i in 0..n {
                for r in 0..dz {
                    zm[i * dz + r] = (0..dz)
                        .map(|c| {
                            a_z_inv[r * dz + c] * (z0[i * dz + c] + 0.5 * h * b_buf[i * dz + c])
                        })
                        .sum();
                }
                for r in 0..dz {
                    qz_buf[i * dz + r] =
                        (0..dz).map(|c| self.q_z[r * dz + c] * zm[i * dz + c]).sum();
                }
            }
            self.apply_b(&qz_buf, &mut bt_buf, true);
            let mut max_r = 0.0f64;
            for i in 0..n {
                for a in 0..d {
                    let rp_v: f64 = (0..d).map(|c| self.r_p[a * d + c] * pm[i * d + c]).sum();
                    let idx = i * d + a;
                    res[idx] = 2.0 * (pm[idx] - p0[idx]) + h * (bt_buf[idx] + rp_v);
                    max_r = max_r.max(res[idx].abs());
                }
            }
            max_r
        };

        let (mut p_mid, mut z_mid, mut res) = (p0.to_vec(), vec![0.0; n * dz], vec![0.0; n * d]);
        let (mut dp, mut cand_p, mut cand_z, mut cand_r) = (
            vec![0.0; n * d],
            vec![0.0; n * d],
            vec![0.0; n * dz],
            vec![0.0; n * d],
        );
        let tol_s = 1e-11 * p0.iter().chain(z0).fold(1.0f64, |m, &v| m.max(v.abs()));
        let mut res_max = eval_res(&p_mid, &mut z_mid, &mut res);
        let mut converged = res_max.is_finite() && res_max <= tol_s;

        for _ in 0..16 {
            if converged {
                break;
            }
            for i in 0..n {
                let ji = &j_loc_inv[i * d * d..(i + 1) * d * d];
                for a in 0..d {
                    dp[i * d + a] = -(0..d).map(|c| ji[a * d + c] * res[i * d + c]).sum::<f64>();
                }
            }
            let (mut best_norm, mut best_p, mut best_z, mut best_r) =
                (f64::INFINITY, p_mid.clone(), z_mid.clone(), res.clone());
            for alpha in [1.0, 0.5, 0.25, 0.125] {
                for k in 0..(n * d) {
                    cand_p[k] = p_mid[k] + alpha * dp[k];
                }
                let cn = eval_res(&cand_p, &mut cand_z, &mut cand_r);
                if cn.is_finite() && cn < best_norm {
                    best_norm = cn;
                    best_p.copy_from_slice(&cand_p);
                    best_z.copy_from_slice(&cand_z);
                    best_r.copy_from_slice(&cand_r);
                    if best_norm < res_max {
                        break;
                    }
                }
            }
            (p_mid, z_mid, res, res_max) = (best_p, best_z, best_r, best_norm);
            converged = res_max.is_finite() && res_max <= tol_s;
        }
        let p1 = p_mid.iter().zip(p0).map(|(&m, &o)| 2.0 * m - o).collect();
        let z1 = z_mid.iter().zip(z0).map(|(&m, &o)| 2.0 * m - o).collect();
        Some((p1, z1, converged))
    }

    fn step_adaptive(&self, p0: &[f64], z0: &[f64], h: f64, depth: usize) -> (Vec<f64>, Vec<f64>) {
        let e0 = self.energy(p0, z0);
        if let Some((p1, z1, conv)) = self.step_midpoint_once(p0, z0, h) {
            let e1 = self.energy(&p1, &z1);
            let ok = conv
                && e1.is_finite()
                && p1.iter().chain(&z1).all(|v| v.is_finite())
                && (e1 - e0) <= 1e-11 * e0.abs().max(1.0);
            if ok {
                return (p1, z1);
            }
        }
        if depth >= 8 {
            return (p0.to_vec(), z0.to_vec());
        }
        let (pm, zm) = self.step_adaptive(p0, z0, 0.5 * h, depth + 1);
        self.step_adaptive(&pm, &zm, 0.5 * h, depth + 1)
    }
}

/// Apply one structurally passive Damped Block-Newton Implicit-Midpoint Mori–Zwanzig GENERIC step
/// over arbitrary graph adjacency `edges` (matching `geode/closure/mori_zwanzig.py` 6-tensor contract).
pub(crate) fn apply_mori_zwanzig_cpu(
    mz: &GeodeMzWeights,
    p_c: &mut [f64],
    z_c: &mut [f64],
    edges: &[(u32, u32)],
    dt: f64,
) -> MoriZwanzigClosureReport {
    let (d, dz) = (mz.cfg.state_dim.max(1), mz.cfg.internal_dim.max(1));
    if p_c.is_empty()
        || !p_c.len().is_multiple_of(d)
        || z_c.len() != (p_c.len() / d) * dz
        || !(dt.is_finite() && dt > 0.0)
    {
        return MoriZwanzigClosureReport {
            passive: true,
            ..MoriZwanzigClosureReport::default()
        };
    }
    let op = MzOp::new(mz, p_c.len() / d, edges);
    let (h_z_before, e_before) = (op.quad_z(z_c), op.energy(p_c, z_c));
    let (p_next, z_next) = op.step_adaptive(p_c, z_c, dt, 0);
    let (h_z_after, e_after) = (op.quad_z(&z_next), op.energy(&p_next, &z_next));
    p_c.copy_from_slice(&p_next);
    z_c.copy_from_slice(&z_next);
    MoriZwanzigClosureReport {
        energy_before: e_before,
        energy_after: e_after,
        internal_energy_before: h_z_before,
        internal_energy_after: h_z_after,
        dissipated_energy: (e_before - e_after).max(0.0),
        passive: e_after <= e_before + 1e-11 * e_before.abs().max(1.0),
    }
}
