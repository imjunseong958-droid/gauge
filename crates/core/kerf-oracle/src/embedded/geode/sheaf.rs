//! $O(3)$-equivariant 3×3/6×6 metric whitening, Cellular Sheaf graph, Strength-of-Connection
//! SA-AMG hierarchy, and transfer operators for GEODE 2.0 (delegating 6-DOF math to `sheaf_6dof`).

use super::super::variational::VariationalStepInput;
use super::sheaf_6dof::{
    build_coarse_3dof_fsi_maps, build_coarse_6dof_edge_maps, coarsen_level_6dof,
    sym_sqrt_and_inv_sqrt_3x3,
};
use super::spec::{
    GEODE_EDGE_CONTACT, GEODE_EDGE_ELASTIC, GEODE_EDGE_SCALAR_FLUX, GEODE_FIBER_COSSERAT_ROD,
    GEODE_FIBER_DEFORMABLE, GEODE_FIBER_RIGID_ANGULAR, GEODE_FIBER_RIGID_LINEAR,
    GEODE_FIBER_SCALAR_FIELD,
};

#[inline]
pub(super) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn dot6(a: [f32; 6], b: [f32; 6]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

#[inline]
pub(super) fn safe_unit3(v: [f32; 3], eps: f32) -> ([f32; 3], f32) {
    let n = (dot3(v, v) + eps * eps).sqrt();
    let inv = 1.0 / n;
    ([v[0] * inv, v[1] * inv, v[2] * inv], n)
}

#[inline]
pub(super) fn safe_unit6(v: [f32; 6], eps: f32) -> ([f32; 6], f32) {
    let n = (dot6(v, v) + eps * eps).sqrt();
    let inv = 1.0 / n;
    (
        [
            v[0] * inv,
            v[1] * inv,
            v[2] * inv,
            v[3] * inv,
            v[4] * inv,
            v[5] * inv,
        ],
        n,
    )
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
pub(super) fn mat_d_mul_vec6_f32(m: &[f32], d: usize, v: [f32; 6]) -> [f32; 6] {
    let mut out = [0.0f32; 6];
    for r in 0..d {
        let row = &m[r * d..r * d + d];
        let mut acc = 0.0f32;
        for c in 0..d {
            acc += row[c] * v[c];
        }
        out[r] = acc;
    }
    out
}

#[inline]
pub(super) fn mat_d_t_mul_vec6_f32(m: &[f32], d: usize, v: [f32; 6]) -> [f32; 6] {
    let mut out = [0.0f32; 6];
    for r in 0..d {
        let vr = v[r];
        let row = &m[r * d..r * d + d];
        for c in 0..d {
            out[c] += row[c] * vr;
        }
    }
    out
}

fn mat_d_mul_into(a: &[f32], b: &[f32], d: usize, out: &mut [f32]) {
    for r in 0..d {
        for col in 0..d {
            let mut acc = 0.0f32;
            for k in 0..d {
                acc += a[r * d + k] * b[k * d + col];
            }
            out[r * d + col] = acc;
        }
    }
}

#[inline]
pub(super) fn is_polar_fiber(fk: u8) -> bool {
    fk == GEODE_FIBER_DEFORMABLE || fk == GEODE_FIBER_RIGID_LINEAR
}

#[inline]
pub(super) fn is_axial_fiber(fk: u8) -> bool {
    fk == GEODE_FIBER_RIGID_ANGULAR || fk == GEODE_FIBER_COSSERAT_ROD
}

#[inline]
fn stalk_active_proj_3x3(fk: u8, free: bool) -> [f32; 9] {
    if !free {
        [0.0f32; 9]
    } else if fk == GEODE_FIBER_SCALAR_FIELD {
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    } else {
        mat3_eye()
    }
}

/// Degree-1 homogeneous robust scale (lower median of active positive norms, matching `torch.median`).
pub fn robust_scale(norms: &[f32], eps: f32) -> f32 {
    let max_val = norms.iter().copied().fold(0.0f32, f32::max);
    if max_val <= eps {
        return 1.0;
    }
    let thresh = max_val * 1e-7;
    let mut active: Vec<f32> = norms.iter().copied().filter(|&x| x > thresh).collect();
    if active.is_empty() {
        return max_val.max(eps);
    }
    active.sort_by(|a, b| a.total_cmp(b));
    active[(active.len() - 1) / 2].max(eps)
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
    /// Transverse/axial isotropy ratio $\rho_{\perp/\parallel} \in [0, 1]$ (Track 4).
    pub iso_ratio: f32,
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
    /// Optional coupled 6-DOF rigid pairs `[lin_idx, ang_idx]` with exact 6×6 SPD diagonal blocks.
    pub rigid_pairs: Option<Vec<[u32; 2]>>,
    /// Optional 6×6 row-major SPD diagonal blocks aligned with `rigid_pairs`.
    pub d_rigid6: Option<Vec<[f32; 36]>>,
    /// Optional world-space 3D node positions for 6-DOF rigid-body coarse transfers.
    pub node_pos: Option<Vec<[f32; 3]>>,
    /// Optional per-node mask marking closed-Neumann Grade-0 fluid nodes requiring zero-mean projection.
    pub nullspace_zero_mean: Option<Vec<bool>>,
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
        let fiber_kind = match input.fiber_kind {
            Some(fk) if fk.len() == n => fk.to_vec(),
            _ => vec![GEODE_FIBER_DEFORMABLE; n],
        };
        for v in 0..n {
            let b = v * 3;
            let wx = input.inv_mass.get(b).copied().unwrap_or(0.0);
            let wy = input.inv_mass.get(b + 1).copied().unwrap_or(wx);
            let wz = input.inv_mass.get(b + 2).copied().unwrap_or(wx);
            free_mask[v] = wx > 0.0 || wy > 0.0 || wz > 0.0;
            if free_mask[v] {
                let mx = if wx > 0.0 { 1.0 / (wx * dt2) } else { 1.0 };
                let my = if wy > 0.0 { 1.0 / (wy * dt2) } else { mx };
                let mz = if wz > 0.0 { 1.0 / (wz * dt2) } else { mx };
                d_mass[v] = [mx, 0.0, 0.0, 0.0, my, 0.0, 0.0, 0.0, mz];
            }
        }
        let mut raw_edges: Vec<((u32, u32), f32, f32, u8)> = Vec::new();
        let mut transverse_ratio = 0.05f32;
        if let Some(topo) = input.topology {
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
                input.q[bv] - input.q[bu],
                input.q[bv + 1] - input.q[bu + 1],
                input.q[bv + 2] - input.q[bu + 2],
            ];
            let (e_hat, len) = safe_unit3(diff, 1e-8);
            let strain = if rl > 1e-6 { (len - rl) / rl } else { 0.0 };
            let iso_ratio = match ek {
                GEODE_EDGE_SCALAR_FLUX => 1.0,
                GEODE_EDGE_CONTACT => 0.05,
                GEODE_EDGE_ELASTIC => transverse_ratio,
                _ => 0.5,
            };
            edges.push(GeodeSheafEdge {
                src: u,
                dst: v,
                stiffness: k,
                rest_len: rl,
                edge_dir: e_hat,
                strain: strain.clamp(-5.0, 5.0),
                edge_kind: ek,
                iso_ratio,
            });
            let (k_perp, dk) = (transverse_ratio * k, k * (1.0 - transverse_ratio));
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
                    for c in 0..9 {
                        d_stiff[node_idx][c] += block[c];
                    }
                }
            }
        }
        if let Some(h_diag) = input.diag_hessian
            && h_diag.len() == n * 3
        {
            for v in 0..n {
                if free_mask[v] {
                    for a in 0..3 {
                        let di = a * 4;
                        let cur = d_mass[v][di] + d_stiff[v][di];
                        d_stiff[v][di] += (h_diag[v * 3 + a] - cur).max(0.0);
                    }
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
        let node_pos = (0..n)
            .map(|v| [input.q[v * 3], input.q[v * 3 + 1], input.q[v * 3 + 2]])
            .collect();
        Self {
            num_nodes: n,
            fiber_kind,
            free_mask,
            d_phys,
            d_mass: Some(d_mass),
            stiff_ratio,
            edges,
            rigid_pairs: None,
            d_rigid6: None,
            node_pos: Some(node_pos),
            nullspace_zero_mean: None,
        }
    }
}

/// One Galerkin-consistent level of the Strength-of-Connection SA-AMG hierarchy (3-DOF or 6-DOF).
#[derive(Clone, Debug)]
pub struct GeodeAmgLevel {
    pub num_nodes: usize,
    pub dof_dim: usize,
    pub r_fine_dof: usize,
    pub edges: Vec<GeodeSheafEdge>,
    pub fine_to_coarse: Option<Vec<u32>>,
    pub d_phys: Vec<f32>,
    pub d_mass: Option<Vec<f32>>,
    pub d_sqrt: Vec<f32>,
    pub d_inv_sqrt: Vec<f32>,
    pub p_active: Vec<f32>,
    pub m_tilde: Vec<f32>,
    pub phi_blocks: Vec<f32>,
    pub r_blocks: Option<Vec<f32>>,
    pub node_pos: Option<Vec<[f32; 3]>>,
    pub coarse_radius: Option<Vec<f32>>,
    pub j_src: Option<Vec<f32>>,
    pub j_dst: Option<Vec<f32>>,
    pub fiber_kind: Vec<u8>,
    pub stiff_ratio: Vec<f32>,
    pub free_mask: Vec<bool>,
}

impl GeodeAmgLevel {
    #[inline]
    pub(super) fn block<'a>(&self, slab: &'a [f32], node: usize) -> &'a [f32] {
        let dd = self.dof_dim * self.dof_dim;
        &slab[node * dd..(node + 1) * dd]
    }
}

/// Multi-level Galerkin AMG hierarchy over a [`GeodeSheafGraph`].
#[derive(Clone, Debug)]
pub struct GeodeAmgHierarchy {
    pub levels: Vec<GeodeAmgLevel>,
    pub nullspace_zero_mean: Option<Vec<bool>>,
}

fn compute_mass_and_phi_d(
    d_inv_sqrt: &[f32],
    d_mass: Option<&[f32]>,
    p_active: &[f32],
    num_nodes: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let dd = d * d;
    let Some(dm) = d_mass else {
        return (vec![0.0f32; num_nodes * dd], p_active.to_vec());
    };
    let (mut m_tilde, mut phi) = (vec![0.0f32; num_nodes * dd], vec![0.0f32; num_nodes * dd]);
    let (mut t1, mut t2, mut t3) = ([0.0f32; 36], [0.0f32; 36], [0.0f32; 36]);
    for i in 0..num_nodes {
        let off = i * dd;
        let (di, dmi, pi) = (
            &d_inv_sqrt[off..off + dd],
            &dm[off..off + dd],
            &p_active[off..off + dd],
        );
        mat_d_mul_into(dmi, di, d, &mut t1[..dd]);
        mat_d_mul_into(di, &t1[..dd], d, &mut t2[..dd]);
        mat_d_mul_into(&t2[..dd], pi, d, &mut t1[..dd]);
        mat_d_mul_into(pi, &t1[..dd], d, &mut t3[..dd]);
        for r in 0..d {
            for c in 0..d {
                let s = 0.5 * (t3[r * d + c] + t3[c * d + r]);
                m_tilde[off + r * d + c] = s;
                phi[off + r * d + c] = pi[r * d + c] - s;
            }
        }
        for r in 0..d {
            for c in (r + 1)..d {
                let avg = 0.5 * (phi[off + r * d + c] + phi[off + c * d + r]);
                phi[off + r * d + c] = avg;
                phi[off + c * d + r] = avg;
            }
        }
    }
    (m_tilde, phi)
}

fn strength_of_connection_aggregate(
    num_nodes: usize,
    edges: &[GeodeSheafEdge],
    d_phys: &[f32],
    dof_dim: usize,
    fiber_kind: &[u8],
    free_mask: &[bool],
    max_cluster_size: usize,
) -> (Vec<u32>, usize) {
    let dd = dof_dim * dof_dim;
    let trace_of = |u: usize| -> f32 {
        (0..dof_dim)
            .map(|k| d_phys[u * dd + k * dof_dim + k])
            .sum::<f32>()
            .max(1e-12)
    };
    let mut scored: Vec<(f32, usize, usize)> = Vec::with_capacity(edges.len());
    for e in edges {
        let (u, v) = (e.src as usize, e.dst as usize);
        if u == v
            || u >= num_nodes
            || v >= num_nodes
            || !(free_mask[u] && free_mask[v])
            || fiber_kind[u] != fiber_kind[v]
        {
            continue;
        }
        let aff = e.stiffness / ((trace_of(u) * trace_of(v)).sqrt() + 1e-12);
        if aff > 0.0 {
            let (a, b) = if u < v { (u, v) } else { (v, u) };
            scored.push((aff, a, b));
        }
    }
    let inv_bucket = 1.0e4 / scored.iter().map(|s| s.0).fold(0.0f32, f32::max).max(1e-30);
    scored.sort_by(|a, b| {
        ((b.0 * inv_bucket).round() as u32)
            .cmp(&((a.0 * inv_bucket).round() as u32))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut cluster_id = vec![-1i32; num_nodes];
    let mut cluster_size: Vec<usize> = Vec::new();
    for &(_aff, u, v) in &scored {
        let (cu, cv) = (cluster_id[u], cluster_id[v]);
        if cu == -1 && cv == -1 {
            let cid = cluster_size.len() as i32;
            (cluster_id[u], cluster_id[v]) = (cid, cid);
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

fn coalesce_coarse_edges(
    prev: &GeodeAmgLevel,
    f2c: &[u32],
) -> (Vec<GeodeSheafEdge>, Vec<[f32; 3]>) {
    struct InterEdge {
        key: (u32, u32),
        stiffness: f32,
        w_len: f32,
        w_dir: [f32; 3],
        w_strain: f32,
        w_iso: f32,
        w_mid: [f32; 3],
        kind: u8,
    }
    let prev_pos = prev.node_pos.as_deref();
    let mut inter = Vec::with_capacity(prev.edges.len());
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
        let mid = prev_pos.map_or([0.0; 3], |pp| {
            let (ps, pd) = (pp[e.src as usize], pp[e.dst as usize]);
            [
                0.5 * (ps[0] + pd[0]),
                0.5 * (ps[1] + pd[1]),
                0.5 * (ps[2] + pd[2]),
            ]
        });
        inter.push(InterEdge {
            key: (u, v),
            stiffness: k,
            w_len: k * e.rest_len,
            w_dir: [
                k * sign * e.edge_dir[0],
                k * sign * e.edge_dir[1],
                k * sign * e.edge_dir[2],
            ],
            w_strain: k * e.strain,
            w_iso: k * e.iso_ratio,
            w_mid: [k * mid[0], k * mid[1], k * mid[2]],
            kind: e.edge_kind,
        });
    }
    inter.sort_by_key(|x| x.key);
    let (mut edges, mut mids, mut i) = (
        Vec::with_capacity(inter.len()),
        Vec::with_capacity(inter.len()),
        0usize,
    );
    while i < inter.len() {
        let (u, v) = inter[i].key;
        let (mut ks, mut ls, mut dir, mut strain, mut iso, mut mid, mut kind) = (
            inter[i].stiffness,
            inter[i].w_len,
            inter[i].w_dir,
            inter[i].w_strain,
            inter[i].w_iso,
            inter[i].w_mid,
            inter[i].kind,
        );
        i += 1;
        while i < inter.len() && inter[i].key == (u, v) {
            ks += inter[i].stiffness;
            ls += inter[i].w_len;
            for a in 0..3 {
                dir[a] += inter[i].w_dir[a];
                mid[a] += inter[i].w_mid[a];
            }
            strain += inter[i].w_strain;
            iso += inter[i].w_iso;
            kind = kind.max(inter[i].kind);
            i += 1;
        }
        let wn = ks.max(1e-12);
        let (dir_u, _) = safe_unit3(dir, 1e-8);
        mids.push([mid[0] / wn, mid[1] / wn, mid[2] / wn]);
        edges.push(GeodeSheafEdge {
            src: u,
            dst: v,
            stiffness: ks,
            rest_len: ls / wn,
            edge_dir: dir_u,
            strain: strain / wn,
            edge_kind: kind,
            iso_ratio: (iso / wn).clamp(0.0, 1.0),
        });
    }
    (edges, mids)
}

/// Build a Galerkin-consistent multi-level SA-AMG hierarchy over `graph` (Track 1 6-DOF enabled).
pub fn build_geode_amg_hierarchy(
    graph: &GeodeSheafGraph,
    num_levels: usize,
    eps: f32,
) -> GeodeAmgHierarchy {
    build_geode_amg_hierarchy_with_opts(graph, num_levels, eps, true, true)
}

/// Build a Galerkin-consistent multi-level SA-AMG hierarchy with explicit Track 1/2 toggles.
pub fn build_geode_amg_hierarchy_with_opts(
    graph: &GeodeSheafGraph,
    num_levels: usize,
    eps: f32,
    use_6dof_coarse: bool,
    use_true_sheaf: bool,
) -> GeodeAmgHierarchy {
    let n0 = graph.num_nodes;
    let (mut d_phys0, mut d_sqrt0, mut d_inv0, mut p_act0) = (
        Vec::with_capacity(n0 * 9),
        Vec::with_capacity(n0 * 9),
        Vec::with_capacity(n0 * 9),
        Vec::with_capacity(n0 * 9),
    );
    for (i, &dp) in graph.d_phys.iter().enumerate() {
        d_phys0.extend_from_slice(&dp);
        let p = stalk_active_proj_3x3(graph.fiber_kind[i], graph.free_mask[i]);
        let (s, is) = sym_sqrt_and_inv_sqrt_3x3(dp, eps);
        d_sqrt0.extend_from_slice(&mat3_mul(&p, &mat3_mul(&s, &p)));
        d_inv0.extend_from_slice(&mat3_mul(&p, &mat3_mul(&is, &p)));
        p_act0.extend_from_slice(&p);
    }
    let d_mass0 = graph.d_mass.as_ref().map(|dm| {
        dm.iter()
            .flat_map(|b| b.iter().copied())
            .collect::<Vec<_>>()
    });
    let (m0, phi0) = compute_mass_and_phi_d(&d_inv0, d_mass0.as_deref(), &p_act0, n0, 3);
    let mut levels = vec![GeodeAmgLevel {
        num_nodes: n0,
        dof_dim: 3,
        r_fine_dof: 3,
        edges: graph.edges.clone(),
        fine_to_coarse: None,
        d_phys: d_phys0,
        d_mass: d_mass0,
        d_sqrt: d_sqrt0,
        d_inv_sqrt: d_inv0,
        p_active: p_act0,
        m_tilde: m0,
        phi_blocks: phi0,
        r_blocks: None,
        node_pos: graph.node_pos.clone(),
        coarse_radius: None,
        j_src: None,
        j_dst: None,
        fiber_kind: graph.fiber_kind.clone(),
        stiff_ratio: graph.stiff_ratio.clone(),
        free_mask: graph.free_mask.clone(),
    }];

    let do_6dof = use_6dof_coarse && graph.node_pos.as_ref().is_some_and(|p| p.len() == n0);
    for _ in 1..num_levels.max(1) {
        let Some(prev) = levels.last() else { break };
        if prev.num_nodes <= 8 || prev.edges.is_empty() {
            break;
        }
        let (f2c, n_coarse) = strength_of_connection_aggregate(
            prev.num_nodes,
            &prev.edges,
            &prev.d_phys,
            prev.dof_dim,
            &prev.fiber_kind,
            &prev.free_mask,
            6,
        );
        if n_coarse >= (prev.num_nodes * 85) / 100 {
            break;
        }
        let (mut counts, mut free_c, mut stiff_c, mut kind_c) = (
            vec![0u32; n_coarse],
            vec![false; n_coarse],
            vec![0.0f32; n_coarse],
            vec![0u8; n_coarse],
        );
        for i in 0..prev.num_nodes {
            let c = f2c[i] as usize;
            counts[c] += 1;
            free_c[c] |= prev.free_mask[i];
            stiff_c[c] += prev.stiff_ratio[i];
            kind_c[c] = prev.fiber_kind[i];
        }
        for c in 0..n_coarse {
            stiff_c[c] /= counts[c].max(1) as f32;
        }
        let d_fine = prev.dof_dim;
        let (c_dof, d_coarse, d_mass_c, dc_sqrt, dc_inv, pc_act, r_blocks, p_c_opt, l_c_opt) =
            if do_6dof && prev.node_pos.is_some() {
                let b6 = coarsen_level_6dof(prev, &f2c, n_coarse, &kind_c, &free_c, eps);
                (
                    6,
                    b6.d_coarse,
                    b6.d_mass_c,
                    b6.dc_sqrt,
                    b6.dc_inv,
                    b6.pc_act,
                    b6.r_blocks,
                    Some(b6.p_c),
                    Some(b6.l_c),
                )
            } else {
                let mut d_coarse = vec![0.0f32; n_coarse * 9];
                let mut d_mass_c = prev.d_mass.as_ref().map(|_| vec![0.0f32; n_coarse * 9]);
                for i in 0..prev.num_nodes {
                    let c = f2c[i] as usize;
                    for k in 0..9 {
                        d_coarse[c * 9 + k] += prev.d_phys[i * 9 + k];
                    }
                    if let (Some(dm_c), Some(dm_p)) = (d_mass_c.as_mut(), prev.d_mass.as_deref()) {
                        for k in 0..9 {
                            dm_c[c * 9 + k] += dm_p[i * 9 + k];
                        }
                    }
                }
                let p_c_opt = prev.node_pos.as_deref().map(|prev_pos| {
                    let (mut w_sum, mut pc) = (vec![0.0f32; n_coarse], vec![[0.0f32; 3]; n_coarse]);
                    for i in 0..prev.num_nodes {
                        let w =
                            (prev.d_phys[i * 9] + prev.d_phys[i * 9 + 4] + prev.d_phys[i * 9 + 8])
                                .max(1e-12);
                        let c = f2c[i] as usize;
                        w_sum[c] += w;
                        for a in 0..3 {
                            pc[c][a] += w * prev_pos[i][a];
                        }
                    }
                    for c in 0..n_coarse {
                        let inv = 1.0 / w_sum[c].max(1e-12);
                        for v in &mut pc[c] {
                            *v *= inv;
                        }
                    }
                    pc
                });
                let (mut dc_sqrt, mut dc_inv, mut pc_act) = (
                    vec![0.0f32; n_coarse * 9],
                    vec![0.0f32; n_coarse * 9],
                    vec![0.0f32; n_coarse * 9],
                );
                for c in 0..n_coarse {
                    let mut dp = [0.0f32; 9];
                    dp.copy_from_slice(&d_coarse[c * 9..(c + 1) * 9]);
                    let p = stalk_active_proj_3x3(kind_c[c], free_c[c]);
                    let (s, is) = sym_sqrt_and_inv_sqrt_3x3(dp, eps);
                    dc_sqrt[c * 9..(c + 1) * 9].copy_from_slice(&mat3_mul(&p, &mat3_mul(&s, &p)));
                    dc_inv[c * 9..(c + 1) * 9].copy_from_slice(&mat3_mul(&p, &mat3_mul(&is, &p)));
                    pc_act[c * 9..(c + 1) * 9].copy_from_slice(&p);
                }
                let mut r_blocks = vec![0.0f32; prev.num_nodes * 9];
                for i in 0..prev.num_nodes {
                    let c = f2c[i] as usize;
                    let (mut a, mut b) = ([0.0f32; 9], [0.0f32; 9]);
                    a.copy_from_slice(&dc_inv[c * 9..(c + 1) * 9]);
                    b.copy_from_slice(&prev.d_sqrt[i * 9..(i + 1) * 9]);
                    r_blocks[i * 9..(i + 1) * 9].copy_from_slice(&mat3_mul(&a, &b));
                }
                (
                    3, d_coarse, d_mass_c, dc_sqrt, dc_inv, pc_act, r_blocks, p_c_opt, None,
                )
            };

        let (mc, phic) =
            compute_mass_and_phi_d(&dc_inv, d_mass_c.as_deref(), &pc_act, n_coarse, c_dof);
        let (coarse_edges, ce_mids) = coalesce_coarse_edges(prev, &f2c);
        let (j_src_c, j_dst_c) = if c_dof == 6 && use_true_sheaf {
            if let (Some(pc), Some(lc)) = (p_c_opt.as_deref(), l_c_opt.as_deref()) {
                let (js, jd) =
                    build_coarse_6dof_edge_maps(&coarse_edges, &ce_mids, pc, lc, &kind_c);
                (Some(js), Some(jd))
            } else {
                (None, None)
            }
        } else if c_dof == 3 && use_true_sheaf {
            build_coarse_3dof_fsi_maps(&coarse_edges, &kind_c)
                .map_or((None, None), |(js, jd)| (Some(js), Some(jd)))
        } else {
            (None, None)
        };
        levels.push(GeodeAmgLevel {
            num_nodes: n_coarse,
            dof_dim: c_dof,
            r_fine_dof: d_fine,
            edges: coarse_edges,
            fine_to_coarse: Some(f2c),
            d_phys: d_coarse,
            d_mass: d_mass_c,
            d_sqrt: dc_sqrt,
            d_inv_sqrt: dc_inv,
            p_active: pc_act,
            m_tilde: mc,
            phi_blocks: phic,
            r_blocks: Some(r_blocks),
            node_pos: p_c_opt,
            coarse_radius: l_c_opt,
            j_src: j_src_c,
            j_dst: j_dst_c,
            fiber_kind: kind_c,
            stiff_ratio: stiff_c,
            free_mask: free_c,
        });
    }
    GeodeAmgHierarchy {
        levels,
        nullspace_zero_mean: graph.nullspace_zero_mean.clone(),
    }
}

pub(super) fn restrict_vec_into(
    vec_fine: &[[f32; 6]],
    coarse: &GeodeAmgLevel,
    out: &mut Vec<[f32; 6]>,
) {
    out.resize(coarse.num_nodes, [0.0f32; 6]);
    out.fill([0.0f32; 6]);
    let (Some(f2c), Some(r_blocks)) = (&coarse.fine_to_coarse, &coarse.r_blocks) else {
        return;
    };
    let (r_rows, r_cols) = (coarse.dof_dim, coarse.r_fine_dof);
    let stride = r_rows * r_cols;
    for (i, &vf) in vec_fine.iter().enumerate() {
        let c = f2c[i] as usize;
        let rb = &r_blocks[i * stride..(i + 1) * stride];
        for r in 0..r_rows {
            let mut acc = 0.0f32;
            for k in 0..r_cols {
                acc += rb[r * r_cols + k] * vf[k];
            }
            out[c][r] += acc;
        }
    }
}

pub(super) fn restrict_vec(vec_fine: &[[f32; 6]], coarse: &GeodeAmgLevel) -> Vec<[f32; 6]> {
    let mut out = Vec::with_capacity(coarse.num_nodes);
    restrict_vec_into(vec_fine, coarse, &mut out);
    out
}
