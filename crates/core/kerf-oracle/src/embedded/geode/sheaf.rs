//! $O(3)$-equivariant 3×3 metric whitening, Cellular Sheaf graph, Strength-of-Connection AMG
//! hierarchy, normalized Sheaf smoother, and scale-invariant feature extraction for GEODE.

use super::super::variational::VariationalStepInput;
use super::{GEODE_EDGE_SCALARS, GEODE_NODE_SCALARS};
use std::collections::BTreeMap;

#[inline]
pub(super) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn safe_unit3(v: [f32; 3], eps: f32) -> ([f32; 3], f32) {
    let n = (dot3(v, v) + eps * eps).sqrt();
    let inv = 1.0 / n;
    ([v[0] * inv, v[1] * inv, v[2] * inv], n)
}

#[inline]
pub(super) fn mat3_eye() -> [f32; 9] {
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
}

#[inline]
pub(super) fn mat3_mul(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut c = [0.0f32; 9];
    for r in 0..3 {
        for col in 0..3 {
            c[r * 3 + col] =
                a[r * 3] * b[col] + a[r * 3 + 1] * b[3 + col] + a[r * 3 + 2] * b[6 + col];
        }
    }
    c
}

#[inline]
pub(super) fn mat3_mul_vec(a: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
    ]
}

#[inline]
pub(super) fn mat3_t_mul_vec(a: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        a[0] * v[0] + a[3] * v[1] + a[6] * v[2],
        a[1] * v[0] + a[4] * v[1] + a[7] * v[2],
        a[2] * v[0] + a[5] * v[1] + a[8] * v[2],
    ]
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

/// Degree-1 homogeneous robust scale (lower median of active positive norms, matching `torch.median`).
pub fn robust_scale(norms: &[f32], eps: f32) -> f32 {
    let mut max_val = 0.0f32;
    for &x in norms {
        if x > max_val {
            max_val = x;
        }
    }
    if max_val <= eps {
        return 1.0;
    }
    let thresh = max_val * 1e-7;
    let mut active: Vec<f32> = norms.iter().copied().filter(|&x| x > thresh).collect();
    if active.is_empty() {
        return max_val.max(eps);
    }
    active.sort_by(|a, b| a.total_cmp(b));
    let mid = (active.len() - 1) / 2;
    active[mid].max(eps)
}

/// Undirected Sheaf 1-cell at one AMG level.
#[derive(Clone, Copy, Debug)]
pub struct GeodeSheafEdge {
    pub src: u32,
    pub dst: u32,
    pub stiffness: f32,
    pub rest_len: f32,
    pub edge_dir: [f32; 3],
    pub strain: f32,
    pub edge_kind: u8,
}

/// Canonical unified multiphysics Sheaf graph at Level 0 (fine).
#[derive(Clone, Debug)]
pub struct GeodeSheafGraph {
    pub num_nodes: usize,
    pub fiber_kind: Vec<u8>,
    pub free_mask: Vec<bool>,
    pub d_phys: Vec<[f32; 9]>,
    pub d_mass: Option<Vec<[f32; 9]>>,
    pub stiff_ratio: Vec<f32>,
    pub edges: Vec<GeodeSheafEdge>,
}

impl GeodeSheafGraph {
    /// Synthesize an $O(3)$-equivariant Sheaf graph with anisotropic 3×3 SPD metric blocks
    /// $D_{\text{phys}} = D_{\text{mass}} + D_{\text{stiff}}$ directly from [`VariationalStepInput`].
    pub fn from_step_input(input: &VariationalStepInput<'_>) -> Self {
        let n = input.q.len() / 3;
        let dt2 = (input.dt * input.dt).max(1e-12);
        let mut free_mask = vec![false; n];
        let mut d_mass = vec![mat3_eye(); n];
        let mut d_stiff = vec![[0.0f32; 9]; n];

        for v in 0..n {
            let base = v * 3;
            let wx = input.inv_mass.get(base).copied().unwrap_or(0.0);
            let wy = input.inv_mass.get(base + 1).copied().unwrap_or(wx);
            let wz = input.inv_mass.get(base + 2).copied().unwrap_or(wx);
            let is_free = wx > 0.0 || wy > 0.0 || wz > 0.0;
            free_mask[v] = is_free;
            if is_free {
                let mx = if wx > 0.0 { 1.0 / (wx * dt2) } else { 1.0 };
                let my = if wy > 0.0 { 1.0 / (wy * dt2) } else { mx };
                let mz = if wz > 0.0 { 1.0 / (wz * dt2) } else { mx };
                d_mass[v] = [mx, 0.0, 0.0, 0.0, my, 0.0, 0.0, 0.0, mz];
            }
        }

        let mut edge_map: BTreeMap<(u32, u32), (f32, f32, u32)> = BTreeMap::new();
        if let Some(topo) = input.topology {
            let rows = topo.row_ptr.len().saturating_sub(1).min(n);
            for i in 0..rows {
                let r0 = topo.row_ptr[i] as usize;
                let r1 = topo.row_ptr[i + 1] as usize;
                for e in r0..r1 {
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
                    let entry = edge_map.entry((u, v)).or_insert((0.0, 0.0, 0));
                    entry.0 += k;
                    entry.1 += rl;
                    entry.2 += 1;
                }
            }
        }

        let mut edges = Vec::with_capacity(edge_map.len());
        for ((u, v), (k_sum, rl_sum, cnt)) in edge_map {
            let inv_c = 1.0 / (cnt.max(1) as f32);
            let k = (k_sum * inv_c).max(1e-12);
            let rl = rl_sum * inv_c;
            let bu = (u as usize) * 3;
            let bv = (v as usize) * 3;
            let diff = [
                input.q[bv] - input.q[bu],
                input.q[bv + 1] - input.q[bu + 1],
                input.q[bv + 2] - input.q[bu + 2],
            ];
            let (e_hat, len) = safe_unit3(diff, 1e-8);
            let strain = if rl > 1e-6 { (len - rl) / rl } else { 0.0 };
            edges.push(GeodeSheafEdge {
                src: u,
                dst: v,
                stiffness: k,
                rest_len: rl,
                edge_dir: e_hat,
                strain: strain.clamp(-5.0, 5.0),
                edge_kind: 0,
            });
            let k_par = k;
            let k_perp = 0.05 * k;
            let dk = k_par - k_perp;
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
            for idx in [u as usize, v as usize] {
                if free_mask[idx] {
                    for c in 0..9 {
                        d_stiff[idx][c] += block[c];
                    }
                }
            }
        }

        if let Some(h_diag) = input.diag_hessian
            && h_diag.len() == n * 3
        {
            for v in 0..n {
                if !free_mask[v] {
                    continue;
                }
                for a in 0..3 {
                    let diag_idx = a * 4;
                    let cur = d_mass[v][diag_idx] + d_stiff[v][diag_idx];
                    d_stiff[v][diag_idx] += (h_diag[v * 3 + a] - cur).max(0.0);
                }
            }
        }

        let mut d_phys = vec![mat3_eye(); n];
        let mut stiff_ratio = vec![0.0f32; n];
        for v in 0..n {
            if !free_mask[v] {
                continue;
            }
            for c in 0..9 {
                d_phys[v][c] = d_mass[v][c] + d_stiff[v][c];
            }
            let tr_s = d_stiff[v][0] + d_stiff[v][4] + d_stiff[v][8];
            let tr_p = (d_phys[v][0] + d_phys[v][4] + d_phys[v][8]).max(1e-12);
            stiff_ratio[v] = (tr_s / tr_p).clamp(0.0, 1.0);
        }

        Self {
            num_nodes: n,
            fiber_kind: vec![0u8; n],
            free_mask,
            d_phys,
            d_mass: Some(d_mass),
            stiff_ratio,
            edges,
        }
    }
}

/// One Galerkin-consistent level of the Strength-of-Connection AMG hierarchy.
#[derive(Clone, Debug)]
pub struct GeodeAmgLevel {
    pub num_nodes: usize,
    pub edges: Vec<GeodeSheafEdge>,
    pub fine_to_coarse: Option<Vec<u32>>,
    pub d_phys: Vec<[f32; 9]>,
    pub d_mass: Option<Vec<[f32; 9]>>,
    pub d_sqrt: Vec<[f32; 9]>,
    pub d_inv_sqrt: Vec<[f32; 9]>,
    pub m_tilde: Vec<[f32; 9]>,
    pub phi_blocks: Vec<[f32; 9]>,
    pub r_blocks: Option<Vec<[f32; 9]>>,
    pub fiber_kind: Vec<u8>,
    pub stiff_ratio: Vec<f32>,
    pub free_mask: Vec<bool>,
}

/// Multi-level Galerkin AMG hierarchy over a [`GeodeSheafGraph`].
#[derive(Clone, Debug)]
pub struct GeodeAmgHierarchy {
    pub levels: Vec<GeodeAmgLevel>,
}

fn compute_mass_and_phi(
    d_inv_sqrt: &[[f32; 9]],
    d_mass: Option<&[[f32; 9]]>,
) -> (Vec<[f32; 9]>, Vec<[f32; 9]>) {
    let n = d_inv_sqrt.len();
    let Some(dm) = d_mass else {
        return (vec![[0.0; 9]; n], vec![mat3_eye(); n]);
    };
    let mut m_tilde = Vec::with_capacity(n);
    let mut phi = Vec::with_capacity(n);
    let eye = mat3_eye();
    for i in 0..n {
        let raw = mat3_mul(&d_inv_sqrt[i], &mat3_mul(&dm[i], &d_inv_sqrt[i]));
        let sym = [
            raw[0],
            0.5 * (raw[1] + raw[3]),
            0.5 * (raw[2] + raw[6]),
            0.5 * (raw[1] + raw[3]),
            raw[4],
            0.5 * (raw[5] + raw[7]),
            0.5 * (raw[2] + raw[6]),
            0.5 * (raw[5] + raw[7]),
            raw[8],
        ];
        let mut p = [0.0f32; 9];
        for c in 0..9 {
            p[c] = eye[c] - sym[c];
        }
        m_tilde.push(sym);
        phi.push(p);
    }
    (m_tilde, phi)
}

fn strength_of_connection_aggregate(
    num_nodes: usize,
    edges: &[GeodeSheafEdge],
    d_phys: &[[f32; 9]],
    fiber_kind: &[u8],
    free_mask: &[bool],
    max_cluster_size: usize,
) -> (Vec<u32>, usize) {
    let mut scored: Vec<(f32, usize, usize)> = Vec::with_capacity(edges.len());
    for e in edges {
        let u = e.src as usize;
        let v = e.dst as usize;
        if u == v || u >= num_nodes || v >= num_nodes || !(free_mask[u] && free_mask[v]) {
            continue;
        }
        if matches!(fiber_kind[u], 2 | 3) != matches!(fiber_kind[v], 2 | 3) {
            continue;
        }
        let du = (d_phys[u][0] + d_phys[u][4] + d_phys[u][8]).max(1e-12);
        let dv = (d_phys[v][0] + d_phys[v][4] + d_phys[v][8]).max(1e-12);
        let aff = e.stiffness / ((du * dv).sqrt() + 1e-12);
        if aff > 0.0 {
            scored.push((aff, u, v));
        }
    }
    let max_aff = scored.iter().map(|s| s.0).fold(0.0f32, f32::max).max(1e-30);
    let inv_bucket = 1.0e4 / max_aff;
    scored.sort_by(|a, b| {
        let ba = (a.0 * inv_bucket).round() as u32;
        let bb = (b.0 * inv_bucket).round() as u32;
        bb.cmp(&ba)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut cluster_id = vec![-1i32; num_nodes];
    let mut cluster_size: Vec<usize> = Vec::new();
    for &(_aff, u, v) in &scored {
        let (cu, cv) = (cluster_id[u], cluster_id[v]);
        if cu == -1 && cv == -1 {
            let cid = cluster_size.len() as i32;
            cluster_id[u] = cid;
            cluster_id[v] = cid;
            cluster_size.push(2);
        } else if cu != -1 && cv == -1 && cluster_size[cu as usize] < max_cluster_size {
            cluster_id[v] = cu;
            cluster_size[cu as usize] += 1;
        } else if cv != -1 && cu == -1 && cluster_size[cv as usize] < max_cluster_size {
            cluster_id[u] = cv;
            cluster_size[cv as usize] += 1;
        }
    }
    for cid_slot in &mut cluster_id {
        if *cid_slot == -1 {
            *cid_slot = cluster_size.len() as i32;
            cluster_size.push(1);
        }
    }
    (
        cluster_id.into_iter().map(|c| c as u32).collect(),
        cluster_size.len(),
    )
}

/// Build a Galerkin-consistent multi-level Strength-of-Connection AMG hierarchy over `graph`.
pub fn build_geode_amg_hierarchy(
    graph: &GeodeSheafGraph,
    num_levels: usize,
    eps: f32,
) -> GeodeAmgHierarchy {
    let mut d_sqrt0 = Vec::with_capacity(graph.num_nodes);
    let mut d_inv0 = Vec::with_capacity(graph.num_nodes);
    for &dp in &graph.d_phys {
        let (s, is) = sym_sqrt_and_inv_sqrt_3x3(dp, eps);
        d_sqrt0.push(s);
        d_inv0.push(is);
    }
    let (m0, phi0) = compute_mass_and_phi(&d_inv0, graph.d_mass.as_deref());
    let mut levels = vec![GeodeAmgLevel {
        num_nodes: graph.num_nodes,
        edges: graph.edges.clone(),
        fine_to_coarse: None,
        d_phys: graph.d_phys.clone(),
        d_mass: graph.d_mass.clone(),
        d_sqrt: d_sqrt0,
        d_inv_sqrt: d_inv0,
        m_tilde: m0,
        phi_blocks: phi0,
        r_blocks: None,
        fiber_kind: graph.fiber_kind.clone(),
        stiff_ratio: graph.stiff_ratio.clone(),
        free_mask: graph.free_mask.clone(),
    }];

    for _ in 1..num_levels.max(1) {
        let Some(prev) = levels.last() else { break };
        if prev.num_nodes <= 8 || prev.edges.is_empty() {
            break;
        }
        let (f2c, n_coarse) = strength_of_connection_aggregate(
            prev.num_nodes,
            &prev.edges,
            &prev.d_phys,
            &prev.fiber_kind,
            &prev.free_mask,
            6,
        );
        if n_coarse >= (prev.num_nodes * 85) / 100 {
            break;
        }
        let mut d_coarse = vec![[0.0f32; 9]; n_coarse];
        let mut d_mass_c = prev.d_mass.as_ref().map(|_| vec![[0.0f32; 9]; n_coarse]);
        let mut counts = vec![0u32; n_coarse];
        let mut free_c = vec![false; n_coarse];
        let mut stiff_c = vec![0.0f32; n_coarse];
        let mut kind_c = vec![0u8; n_coarse];
        for i in 0..prev.num_nodes {
            let c = f2c[i] as usize;
            for k in 0..9 {
                d_coarse[c][k] += prev.d_phys[i][k];
            }
            if let (Some(dm_c), Some(dm_p)) = (d_mass_c.as_mut(), prev.d_mass.as_ref()) {
                for k in 0..9 {
                    dm_c[c][k] += dm_p[i][k];
                }
            }
            counts[c] += 1;
            free_c[c] |= prev.free_mask[i];
            stiff_c[c] += prev.stiff_ratio[i];
            kind_c[c] = prev.fiber_kind[i];
        }
        for c in 0..n_coarse {
            stiff_c[c] /= (counts[c].max(1)) as f32;
        }
        let mut dc_sqrt = Vec::with_capacity(n_coarse);
        let mut dc_inv = Vec::with_capacity(n_coarse);
        for &dp in &d_coarse {
            let (s, is) = sym_sqrt_and_inv_sqrt_3x3(dp, eps);
            dc_sqrt.push(s);
            dc_inv.push(is);
        }
        let (mc, phic) = compute_mass_and_phi(&dc_inv, d_mass_c.as_deref());
        let r_blocks: Vec<[f32; 9]> = (0..prev.num_nodes)
            .map(|i| mat3_mul(&dc_inv[f2c[i] as usize], &prev.d_sqrt[i]))
            .collect();

        struct CoarseEdgeAcc {
            ks: f32,
            ls: f32,
            dir: [f32; 3],
            strain: f32,
            kind: u8,
        }
        let mut cmap: BTreeMap<(u32, u32), CoarseEdgeAcc> = BTreeMap::new();
        for e in &prev.edges {
            let (cs, cd) = (f2c[e.src as usize], f2c[e.dst as usize]);
            if cs == cd {
                continue;
            }
            let (u, v, sign) = if cs < cd {
                (cs, cd, 1.0f32)
            } else {
                (cd, cs, -1.0f32)
            };
            let k = e.stiffness;
            let entry = cmap.entry((u, v)).or_insert(CoarseEdgeAcc {
                ks: 0.0,
                ls: 0.0,
                dir: [0.0; 3],
                strain: 0.0,
                kind: e.edge_kind,
            });
            entry.ks += k;
            entry.ls += k * e.rest_len;
            entry.dir[0] += k * sign * e.edge_dir[0];
            entry.dir[1] += k * sign * e.edge_dir[1];
            entry.dir[2] += k * sign * e.edge_dir[2];
            entry.strain += k * e.strain;
            entry.kind = e.edge_kind;
        }
        let coarse_edges: Vec<GeodeSheafEdge> = cmap
            .into_iter()
            .map(|((u, v), acc)| {
                let wn = acc.ks.max(1e-12);
                let (dir_u, _) = safe_unit3(acc.dir, 1e-8);
                GeodeSheafEdge {
                    src: u,
                    dst: v,
                    stiffness: acc.ks,
                    rest_len: acc.ls / wn,
                    edge_dir: dir_u,
                    strain: acc.strain / wn,
                    edge_kind: acc.kind,
                }
            })
            .collect();

        levels.push(GeodeAmgLevel {
            num_nodes: n_coarse,
            edges: coarse_edges,
            fine_to_coarse: Some(f2c),
            d_phys: d_coarse,
            d_mass: d_mass_c,
            d_sqrt: dc_sqrt,
            d_inv_sqrt: dc_inv,
            m_tilde: mc,
            phi_blocks: phic,
            r_blocks: Some(r_blocks),
            fiber_kind: kind_c,
            stiff_ratio: stiff_c,
            free_mask: free_c,
        });
    }
    GeodeAmgHierarchy { levels }
}

pub(super) fn restrict_vec(vec_fine: &[[f32; 3]], coarse: &GeodeAmgLevel) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; coarse.num_nodes];
    let (Some(f2c), Some(r_blocks)) = (&coarse.fine_to_coarse, &coarse.r_blocks) else {
        return out;
    };
    for (i, &vf) in vec_fine.iter().enumerate() {
        let c = f2c[i] as usize;
        let rv = mat3_mul_vec(&r_blocks[i], vf);
        out[c][0] += rv[0];
        out[c][1] += rv[1];
        out[c][2] += rv[2];
    }
    out
}

pub(super) fn prolongate_vec(vec_coarse: &[[f32; 3]], coarse: &GeodeAmgLevel) -> Vec<[f32; 3]> {
    let (Some(f2c), Some(r_blocks)) = (&coarse.fine_to_coarse, &coarse.r_blocks) else {
        return Vec::new();
    };
    f2c.iter()
        .enumerate()
        .map(|(i, &c)| mat3_t_mul_vec(&r_blocks[i], vec_coarse[c as usize]))
        .collect()
}

pub(super) fn edge_degree_norm(edges: &[GeodeSheafEdge], num_nodes: usize) -> (Vec<f32>, Vec<f32>) {
    if edges.is_empty() {
        return (Vec::new(), vec![1.0f32; num_nodes]);
    }
    let mut deg = vec![0.0f32; num_nodes];
    for e in edges {
        let w = e.stiffness.max(1e-12);
        deg[e.src as usize] += w;
        deg[e.dst as usize] += w;
    }
    let inv_sqrt_deg: Vec<f32> = deg
        .iter()
        .map(|&d| if d > 1e-12 { 1.0 / d.sqrt() } else { 1.0 })
        .collect();
    let edge_norm: Vec<f32> = edges
        .iter()
        .map(|e| {
            e.stiffness.max(1e-12) * inv_sqrt_deg[e.src as usize] * inv_sqrt_deg[e.dst as usize]
        })
        .collect();
    (edge_norm, inv_sqrt_deg)
}

pub(super) fn anisotropic_neighbor_summary(
    v: &[[f32; 3]],
    edges: &[GeodeSheafEdge],
    inv_sqrt_deg: &[f32],
    use_aniso: bool,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let n = v.len();
    let mut out_par = vec![[0.0f32; 3]; n];
    let mut out_perp = vec![[0.0f32; 3]; n];
    if edges.is_empty() {
        return (out_par, out_perp);
    }
    for e in edges {
        let (i, j) = (e.src as usize, e.dst as usize);
        let (di, dj) = (inv_sqrt_deg[i], inv_sqrt_deg[j]);
        let diff = [
            v[j][0] * dj - v[i][0] * di,
            v[j][1] * dj - v[i][1] * di,
            v[j][2] * dj - v[i][2] * di,
        ];
        let w = e.stiffness.max(1e-12);
        let (dp, dt) = if use_aniso {
            let eh = e.edge_dir;
            let p = dot3(diff, eh);
            (
                [w * p * eh[0], w * p * eh[1], w * p * eh[2]],
                [
                    w * (diff[0] - p * eh[0]),
                    w * (diff[1] - p * eh[1]),
                    w * (diff[2] - p * eh[2]),
                ],
            )
        } else {
            ([w * diff[0], w * diff[1], w * diff[2]], [0.0; 3])
        };
        for a in 0..3 {
            out_par[i][a] += dp[a];
            out_par[j][a] -= dp[a];
            out_perp[i][a] += dt[a];
            out_perp[j][a] -= dt[a];
        }
    }
    for i in 0..n {
        let d = inv_sqrt_deg[i];
        for a in 0..3 {
            out_par[i][a] *= d;
            out_perp[i][a] *= d;
        }
    }
    (out_par, out_perp)
}

/// Extract exact 11-scalar endpoint-symmetric edge features for one AMG level (shared CPU/GPU).
pub fn extract_geode_level_edge_features(
    level: &GeodeAmgLevel,
    g_tilde: &[[f32; 3]],
    s_rob: f32,
    lvl_frac: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (edge_norm, inv_sqrt_deg) = edge_degree_norm(&level.edges, level.num_nodes);
    let mut feats = vec![0.0f32; level.edges.len() * GEODE_EDGE_SCALARS];
    let eps_s = 1e-12 * s_rob;
    for (idx, e) in level.edges.iter().enumerate() {
        let gi = g_tilde[e.src as usize];
        let gj = g_tilde[e.dst as usize];
        let (gi_hat, gi_n) = safe_unit3(gi, 1e-12);
        let (gj_hat, gj_n) = safe_unit3(gj, 1e-12);
        let li = ((gi_n + eps_s) / s_rob).ln().clamp(-10.0, 10.0);
        let lj = ((gj_n + eps_s) / s_rob).ln().clamp(-10.0, 10.0);
        let cos_g = dot3(gi_hat, gj_hat).clamp(-1.0, 1.0);
        let diff = [gj[0] - gi[0], gj[1] - gi[1], gj[2] - gi[2]];
        let (diff_hat, _) = safe_unit3(diff, 1e-12);
        let align_axis = dot3(diff_hat, e.edge_dir).abs().clamp(0.0, 1.0);
        let base = idx * GEODE_EDGE_SCALARS;
        feats[base] = edge_norm[idx].clamp(0.0, 2.0);
        feats[base + 1] = e.strain.clamp(-5.0, 5.0);
        feats[base + 2] = cos_g;
        feats[base + 3] = align_axis;
        feats[base + 4] = 0.5 * (li + lj);
        feats[base + 5] = (li - lj).abs();
        feats[base + 6] = lvl_frac;
        feats[base + 7] = if e.edge_kind == 0 { 1.0 } else { 0.0 };
        feats[base + 8] = if e.edge_kind == 1 { 1.0 } else { 0.0 };
        feats[base + 9] = if e.edge_kind == 2 { 1.0 } else { 0.0 };
        feats[base + 10] = if e.edge_kind == 3 { 1.0 } else { 0.0 };
    }
    (feats, edge_norm, inv_sqrt_deg)
}

pub(super) struct LevelVectors<'a> {
    pub g: &'a [[f32; 3]],
    pub s1: &'a [[f32; 3]],
    pub s2: &'a [[f32; 3]],
    pub y: &'a [[f32; 3]],
    pub r_trunc: &'a [[f32; 3]],
    pub trunc_ratio: &'a [f32],
    pub s_rob: f32,
}

pub(super) struct NodeInputBatch {
    pub packed: Vec<f32>,
    pub u_basis: Vec<[[f32; 3]; 4]>,
    pub has_trunc: Vec<f32>,
    pub g_hats: Vec<[f32; 3]>,
}

pub(super) fn extract_level_node_inputs(
    level: &GeodeAmgLevel,
    vecs: &LevelVectors<'_>,
    g_nbr: (&[[f32; 3]], &[[f32; 3]]),
    mem_prev: Option<&[f32]>,
    mem_dim: usize,
    iteration: usize,
    lvl_frac: f32,
) -> NodeInputBatch {
    let (g_nbr_par, g_nbr_perp) = g_nbr;
    let n = level.num_nodes;
    let in_dim = GEODE_NODE_SCALARS + mem_dim;
    let mut packed = vec![0.0f32; n * in_dim];
    let mut u_basis = vec![[[0.0f32; 3]; 4]; n];
    let mut has_trunc = vec![0.0f32; n];
    let mut g_hats = vec![[0.0f32; 3]; n];
    let s_rob = vecs.s_rob;
    let eps_s = 1e-12 * s_rob;
    let iter_decay = 1.0 / (1.0 + 0.5 * iteration as f32);
    let ss_eps = (1e-5 * s_rob) * (1e-5 * s_rob);

    for i in 0..n {
        let ht = if vecs.trunc_ratio[i] > 1e-4 {
            1.0f32
        } else {
            0.0
        };
        has_trunc[i] = ht;
        let rt_in = [
            vecs.r_trunc[i][0] * ht,
            vecs.r_trunc[i][1] * ht,
            vecs.r_trunc[i][2] * ht,
        ];
        let tr_feat = vecs.trunc_ratio[i].clamp(0.0, 1.0) * ht;

        let (g_hat, g_n) = safe_unit3(vecs.g[i], 1e-12);
        let (s1_hat, s1_n) = safe_unit3(vecs.s1[i], 1e-12);
        let (_s2_hat, s2_n) = safe_unit3(vecs.s2[i], 1e-12);
        let (y_hat, y_n) = safe_unit3(vecs.y[i], 1e-12);
        let (rt_hat, rt_n) = safe_unit3(rt_in, 1e-12);
        let (gp_hat, gp_n) = safe_unit3(g_nbr_par[i], 1e-12);
        let (gt_hat, gt_n) = safe_unit3(g_nbr_perp[i], 1e-12);

        g_hats[i] = g_hat;
        u_basis[i] = [s1_hat, y_hat, rt_hat, gp_hat];

        let g_denom = g_n + 1e-4 * s_rob;
        let s1_denom = s1_n + 1e-4 * s_rob;
        let sy = dot3(vecs.s1[i], vecs.y[i]);
        let ss = dot3(vecs.s1[i], vecs.s1[i]) + ss_eps;
        let rayleigh = (sy / ss).clamp(-1e4, 1e4).asinh();

        let dp = &level.d_phys[i];
        let d_trace = (dp[0] + dp[4] + dp[8]).max(1e-12);
        let d_frob = dp.iter().map(|&x| x * x).sum::<f32>().max(1e-24).sqrt();
        let aniso = ((d_frob / d_trace) * 1.732_050_8 - 1.0).clamp(0.0, 2.0);

        let fk = level.fiber_kind[i];
        let is_rl = if fk == 1 { 1.0f32 } else { 0.0 };
        let is_ra = if fk == 2 { 1.0f32 } else { 0.0 };
        let is_rod = if fk == 3 { 1.0f32 } else { 0.0 };

        let b = i * in_dim;
        packed[b] = ((g_n + eps_s) / s_rob).ln().clamp(-10.0, 10.0);
        packed[b + 1] = (s1_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 2] = (s2_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 3] = (y_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 4] = (rt_n / s1_denom).clamp(0.0, 1e4).ln_1p() * ht;
        packed[b + 5] = (gp_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 6] = (gt_n / g_denom).clamp(0.0, 1e4).ln_1p();
        packed[b + 7] = dot3(g_hat, s1_hat).clamp(-1.0, 1.0);
        packed[b + 8] = dot3(s1_hat, y_hat).clamp(-1.0, 1.0);
        packed[b + 9] = dot3(g_hat, y_hat).clamp(-1.0, 1.0);
        packed[b + 10] = dot3(g_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        packed[b + 11] = dot3(s1_hat, rt_hat).clamp(-1.0, 1.0) * ht;
        packed[b + 12] = dot3(g_hat, gp_hat).clamp(-1.0, 1.0);
        packed[b + 13] = dot3(g_hat, gt_hat).clamp(-1.0, 1.0);
        packed[b + 14] = rayleigh;
        packed[b + 15] = level.stiff_ratio[i].clamp(0.0, 1.0);
        packed[b + 16] = aniso;
        packed[b + 17] = tr_feat;
        packed[b + 18] = iter_decay;
        packed[b + 19] = lvl_frac;
        packed[b + 20] = is_rl + 0.5 * is_rod;
        packed[b + 21] = is_ra;
        if mem_dim > 0
            && let Some(mp) = mem_prev
            && mp.len() == n * mem_dim
        {
            packed[b + GEODE_NODE_SCALARS..b + in_dim]
                .copy_from_slice(&mp[i * mem_dim..(i + 1) * mem_dim]);
        }
    }
    NodeInputBatch {
        packed,
        u_basis,
        has_trunc,
        g_hats,
    }
}
