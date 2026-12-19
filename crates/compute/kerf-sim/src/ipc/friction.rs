//! Smooth $C^2$ IPC mollified Coulomb friction (Li et al. 2020) and dynamic contact-edge
//! (`GEODE_EDGE_CONTACT`) topology augmentation for [`super::IpcSurfaceEnergy`].

use std::collections::BTreeMap;

use kerf_geom::bvh::try_unit3;
use kerf_oracle::{GraphTopologyOwned, GraphTopologyRef, GEODE_EDGE_CONTACT, GEODE_EDGE_ELASTIC};

use super::pairs::SelfPairs;
use super::{
    closest_point_on_triangle, closest_points_segment_segment, dot3, ipc_barrier, len3, mul3, sub3,
    IpcConfig, IpcObstacle,
};

/// Smooth $C^2$ convex IPC friction mollifier (Li et al. 2020, Eq. 26) returning
/// `(f0(u), f1(u) / u, f0''(u))` for tangential displacement norm `u >= 0` and smoothing
/// threshold `eps_v > 0`.
///
/// - For $0 \le u < \varepsilon_v$: $f_0(u) = -\frac{u^3}{3\varepsilon_v^2} + \frac{u^2}{\varepsilon_v}$,
///   $f_1(u)/u = -\frac{u}{\varepsilon_v^2} + \frac{2}{\varepsilon_v}$ (exact finite limit at $u=0$).
/// - For $u \ge \varepsilon_v$: $f_0(u) = u - \frac{\varepsilon_v}{3}$, $f_1(u)/u = 1/u$, $f_0''(u) = 0$.
#[inline]
pub fn ipc_friction_mollifier(u_norm: f64, eps_v: f64) -> (f64, f64, f64) {
    let eps = eps_v.max(1e-9);
    let u = u_norm.max(0.0);
    if u < eps {
        let inv_e = 1.0 / eps;
        let inv_e2 = inv_e * inv_e;
        let f0 = -u * u * u * (inv_e2 / 3.0) + u * u * inv_e;
        let f1_over_u = -u * inv_e2 + 2.0 * inv_e;
        let f2 = -2.0 * u * inv_e2 + 2.0 * inv_e;
        (f0, f1_over_u, f2)
    } else {
        (u - eps / 3.0, 1.0 / u, 0.0)
    }
}

/// One lagged start-of-step active contact storing its frozen normal `n`, lagged normal force
/// $\lambda = -\kappa b'(d^n) > 0$, vertex stencil, and start-of-step relative coordinate `rel0`.
#[derive(Clone, Copy, Debug)]
struct LaggedFrictionContact {
    verts: [u32; 4],
    shares: [f64; 4],
    normal: [f64; 3],
    lambda: f64,
    rel0: [f64; 3],
}

/// Start-of-step active contact friction stencils and dynamic `GEODE_EDGE_CONTACT`-augmented
/// graph topology for [`super::IpcSurfaceEnergy`].
#[derive(Clone, Debug, Default)]
pub(super) struct IpcDynamicData {
    friction_contacts: Vec<LaggedFrictionContact>,
    topology: Option<GraphTopologyOwned>,
}

#[inline]
fn pos_at(q: &[f64], v: usize) -> [f64; 3] {
    [q[v * 3], q[v * 3 + 1], q[v * 3 + 2]]
}

#[inline]
fn stencil_pos(q: &[f64], verts: [u32; 4], shares: [f64; 4]) -> [f64; 3] {
    let mut out = [0.0; 3];
    for (vi, w) in verts.into_iter().zip(shares) {
        if w != 0.0 {
            let p = pos_at(q, vi as usize);
            out[0] += w * p[0];
            out[1] += w * p[1];
            out[2] += w * p[2];
        }
    }
    out
}

impl IpcDynamicData {
    pub(super) fn build(
        base_topo: Option<GraphTopologyRef<'_>>,
        q0: &[f64],
        pairs: &SelfPairs,
        obstacles: &[IpcObstacle],
        cfg: &IpcConfig,
    ) -> Self {
        let nv = q0.len() / 3;
        if nv == 0 || q0.len() != nv * 3 {
            return Self::default();
        }
        let d_hat = cfg.d_hat;
        let kappa = cfg.kappa;
        let want_fric = cfg.friction_mu.is_finite() && cfg.friction_mu > 0.0;
        let mut friction_contacts = Vec::new();
        let mut contact_edges: Vec<(u32, u32, f32, f32)> = Vec::new();

        // 1. Lagged obstacle contact friction at q0.
        if want_fric {
            for v in 0..nv {
                let p = pos_at(q0, v);
                for obs in obstacles {
                    let (d, n_opt) = match *obs {
                        IpcObstacle::Plane { point, normal } => match try_unit3(normal) {
                            Some(n) => (dot3(sub3(p, point), n), Some(n)),
                            None => continue,
                        },
                        IpcObstacle::Sphere { center, radius } => {
                            let diff = sub3(p, center);
                            (len3(diff) - radius, try_unit3(diff))
                        }
                        IpcObstacle::Triangle { a, b, c } => {
                            let (closest, _) = closest_point_on_triangle(p, a, b, c);
                            let diff = sub3(p, closest);
                            (len3(diff), try_unit3(diff))
                        }
                    };
                    if d > 0.0
                        && d < d_hat
                        && let Some(normal) = n_opt
                    {
                        let (_, db, _) = ipc_barrier(d, d_hat);
                        let lambda = (-kappa * db).max(0.0);
                        if lambda.is_finite() && lambda > 0.0 {
                            friction_contacts.push(LaggedFrictionContact {
                                verts: [v as u32, 0, 0, 0],
                                shares: [1.0, 0.0, 0.0, 0.0],
                                normal,
                                lambda,
                                rel0: p,
                            });
                        }
                    }
                }
            }
        }

        // 2. Active VT & EE self-collision contacts -> friction + GEODE_EDGE_CONTACT topology.
        if cfg.enable_self_collision {
            let (vt_pairs, ee_pairs) = pairs.near(q0, None);
            let mut record_self =
                |verts: [u32; 4],
                 shares: [f64; 4],
                 diff: [f64; 3],
                 pairs_out: &mut Vec<(u32, u32, f32, f32)>| {
                    let d = len3(diff);
                    if d > 0.0
                        && d < d_hat
                        && let Some(normal) = try_unit3(diff)
                    {
                        let (_, db, d2b) = ipc_barrier(d, d_hat);
                        if want_fric {
                            let lambda = (-kappa * db).max(0.0);
                            if lambda.is_finite() && lambda > 0.0 {
                                let rel0 = stencil_pos(q0, verts, shares);
                                friction_contacts.push(LaggedFrictionContact {
                                    verts,
                                    shares,
                                    normal,
                                    lambda,
                                    rel0,
                                });
                            }
                        }
                        if d2b.is_finite() && d2b > 0.0 {
                            let k_c = (kappa * d2b) as f32;
                            let rl = (d as f32).max(1e-5);
                            // Link positive-side vertices against negative-side vertices.
                            for i in 0..4 {
                                if shares[i] <= 0.0 {
                                    continue;
                                }
                                for j in 0..4 {
                                    if shares[j] >= 0.0 {
                                        continue;
                                    }
                                    let w = (shares[i] * (-shares[j])) as f32;
                                    let u = verts[i];
                                    let v = verts[j];
                                    if u != v && w > 1e-6 {
                                        pairs_out.push((u.min(v), u.max(v), k_c * w, rl));
                                    }
                                }
                            }
                        }
                    }
                };

            for (v, t) in vt_pairs {
                let [a, b, c] = pairs.triangles[t];
                let p = pos_at(q0, v);
                let (closest, bary) = closest_point_on_triangle(
                    p,
                    pos_at(q0, a as usize),
                    pos_at(q0, b as usize),
                    pos_at(q0, c as usize),
                );
                record_self(
                    [v as u32, a, b, c],
                    [1.0, -bary[0], -bary[1], -bary[2]],
                    sub3(p, closest),
                    &mut contact_edges,
                );
            }
            for (e, f) in ee_pairs {
                let ([a, b], [c, d_v]) = (pairs.edges[e], pairs.edges[f]);
                let (on_e, on_f, s, t) = closest_points_segment_segment(
                    pos_at(q0, a as usize),
                    pos_at(q0, b as usize),
                    pos_at(q0, c as usize),
                    pos_at(q0, d_v as usize),
                );
                record_self(
                    [a, b, c, d_v],
                    [1.0 - s, s, -(1.0 - t), -t],
                    sub3(on_e, on_f),
                    &mut contact_edges,
                );
            }
        }

        let topology = if !contact_edges.is_empty()
            && let Some(base) = base_topo
        {
            Some(merge_contact_topology(base, &contact_edges))
        } else {
            None
        };

        Self {
            friction_contacts,
            topology,
        }
    }

    pub(super) fn topology(&self) -> Option<GraphTopologyRef<'_>> {
        self.topology.as_ref().map(GraphTopologyOwned::as_ref)
    }

    /// Accumulate smooth mollified IPC Coulomb friction energy and analytical gradient into
    /// `(energy, grad)`.
    pub(super) fn eval_friction(
        &self,
        q: &[f64],
        cfg: &IpcConfig,
        free: &[bool],
        energy: &mut f64,
        grad: &mut [f64],
    ) {
        if self.friction_contacts.is_empty() || cfg.friction_mu <= 0.0 {
            return;
        }
        let mu = cfg.friction_mu;
        let eps_v = cfg.friction_eps_v;
        for c in &self.friction_contacts {
            let rel = stencil_pos(q, c.verts, c.shares);
            let disp = sub3(rel, c.rel0);
            let dn = dot3(disp, c.normal);
            let ut = sub3(disp, mul3(c.normal, dn));
            let u_norm = len3(ut);
            let (f0, f1_over_u, _) = ipc_friction_mollifier(u_norm, eps_v);
            let coeff = mu * c.lambda;
            *energy += coeff * f0;
            let force = mul3(ut, coeff * f1_over_u);
            for (vi, w) in c.verts.into_iter().zip(c.shares) {
                let idx = vi as usize;
                if w != 0.0 && free.get(idx).copied().unwrap_or(false) {
                    let b = idx * 3;
                    grad[b] += force[0] * w;
                    grad[b + 1] += force[1] * w;
                    grad[b + 2] += force[2] * w;
                }
            }
        }
    }

    /// Accumulate positive-definite diagonal curvature from active mollified friction contacts.
    pub(super) fn add_friction_diag(
        &self,
        q: &[f64],
        cfg: &IpcConfig,
        free: &[bool],
        h_diag: &mut [f64],
    ) {
        if self.friction_contacts.is_empty() || cfg.friction_mu <= 0.0 {
            return;
        }
        let mu = cfg.friction_mu;
        let eps_v = cfg.friction_eps_v;
        for c in &self.friction_contacts {
            let rel = stencil_pos(q, c.verts, c.shares);
            let disp = sub3(rel, c.rel0);
            let dn = dot3(disp, c.normal);
            let ut = sub3(disp, mul3(c.normal, dn));
            let u_norm = len3(ut);
            let (_, f1_over_u, f2) = ipc_friction_mollifier(u_norm, eps_v);
            let k_tan = mu * c.lambda * f1_over_u.max(f2).max(0.0);
            if !k_tan.is_finite() || k_tan <= 0.0 {
                continue;
            }
            let n = c.normal;
            for (vi, w) in c.verts.into_iter().zip(c.shares) {
                let idx = vi as usize;
                if w != 0.0 && free.get(idx).copied().unwrap_or(false) {
                    let kw2 = k_tan * w * w;
                    let b = idx * 3;
                    for a in 0..3 {
                        // Tangent projector diagonal entry: (I - n n^T)_{aa} = 1 - n_a^2.
                        h_diag[b + a] += kw2 * (1.0 - n[a] * n[a]).max(0.0);
                    }
                }
            }
        }
    }
}

/// Merge base mesh CSR edges with active dynamic `GEODE_EDGE_CONTACT` edges into a single
/// symmetric CSR [`GraphTopologyOwned`] sorted by column index per row.
fn merge_contact_topology(
    base: GraphTopologyRef<'_>,
    contact_edges: &[(u32, u32, f32, f32)],
) -> GraphTopologyOwned {
    let n = base.row_ptr.len().saturating_sub(1);
    // Map (u, v) -> (stiffness, rest_len, edge_kind)
    let mut rows: Vec<BTreeMap<u32, (f32, f32, u8)>> = vec![BTreeMap::new(); n];
    for u in 0..n {
        let start = base.row_ptr[u] as usize;
        let end = base.row_ptr[u + 1] as usize;
        for idx in start..end {
            let v = base.col_idx[idx];
            let k = base.edge_stiffness.get(idx).copied().unwrap_or(1.0);
            let rl = base.edge_rest_len.get(idx).copied().unwrap_or(1.0);
            let kind = base
                .edge_kind
                .and_then(|k| k.get(idx))
                .copied()
                .unwrap_or(GEODE_EDGE_ELASTIC);
            rows[u].insert(v, (k, rl, kind));
        }
    }
    for &(u, v, k_c, rl) in contact_edges {
        let (ui, vi) = (u as usize, v as usize);
        if ui >= n || vi >= n || ui == vi {
            continue;
        }
        for (a, b) in [(ui, v), (vi, u)] {
            rows[a]
                .entry(b)
                .and_modify(|e| {
                    e.0 += k_c;
                    e.2 = GEODE_EDGE_CONTACT;
                })
                .or_insert((k_c, rl, GEODE_EDGE_CONTACT));
        }
    }
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_idx = Vec::new();
    let mut edge_rest_len = Vec::new();
    let mut edge_stiffness = Vec::new();
    let mut edge_kind = Vec::new();
    row_ptr.push(0);
    for row in rows {
        for (v, (k, rl, kind)) in row {
            col_idx.push(v);
            edge_stiffness.push(k);
            edge_rest_len.push(rl);
            edge_kind.push(kind);
        }
        row_ptr.push(col_idx.len() as u32);
    }
    GraphTopologyOwned {
        row_ptr,
        col_idx,
        edge_rest_len,
        edge_stiffness,
        edge_kind,
        transverse_stiffness_ratio: base.transverse_stiffness_ratio,
    }
}

/// Spatial-hashed segment-segment self-collision projection (`|e1 - e2| > 1`) with radius
/// separation `2 * radius` and tangential Coulomb friction for 1D Cosserat rods.
pub(crate) fn project_rod_self_collisions(
    positions: &mut [[f64; 3]],
    prev_positions: &[[f64; 3]],
    inv_masses: &[f64],
    n_seg: usize,
    radius: f64,
    friction: f64,
) {
    let r2 = 2.0 * radius.max(1e-4);
    let inv_cell = 1.0 / (r2 * 2.0).max(1e-3);
    let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<usize>> =
        std::collections::HashMap::with_capacity(n_seg * 2);
    for e in 0..n_seg {
        let (p0, p1) = (positions[e], positions[e + 1]);
        let lo = [0, 1, 2].map(|k| ((p0[k].min(p1[k]) - r2) * inv_cell).floor() as i32);
        let hi = [0, 1, 2].map(|k| ((p0[k].max(p1[k]) + r2) * inv_cell).floor() as i32);
        if (hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1) * (hi[2] - lo[2] + 1) <= 64 {
            for z in lo[2]..=hi[2] {
                for y in lo[1]..=hi[1] {
                    for x in lo[0]..=hi[0] {
                        grid.entry((x, y, z)).or_default().push(e);
                    }
                }
            }
        }
    }
    let mut pairs = Vec::new();
    for bucket in grid.values() {
        for (i, &bi) in bucket.iter().enumerate() {
            for &bj in &bucket[(i + 1)..] {
                let (a, b) = (bi.min(bj), bi.max(bj));
                if b > a + 1 {
                    pairs.push((a, b));
                }
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    let mu = friction.max(0.0);
    for (e1, e2) in pairs {
        let (a0, a1, b0, b1) = (e1, e1 + 1, e2, e2 + 1);
        let (pa, pb, s, t) = super::closest_points_segment_segment(
            positions[a0],
            positions[a1],
            positions[b0],
            positions[b1],
        );
        let diff = [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]];
        let dist = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
        if dist >= r2 || dist <= 1e-12 {
            continue;
        }
        let (n_vec, pen) = ([diff[0] / dist, diff[1] / dist, diff[2] / dist], r2 - dist);
        let ws = [
            (a0, 1.0 - s, 1.0),
            (a1, s, 1.0),
            (b0, 1.0 - t, -1.0),
            (b1, t, -1.0),
        ];
        let w_eff: f64 = ws.iter().map(|&(i, wb, _)| wb * wb * inv_masses[i]).sum();
        if w_eff <= 1e-15 {
            continue;
        }
        let lambda = pen / w_eff;
        for &(i, wb, sg) in &ws {
            let im = inv_masses[i];
            if im > 0.0 {
                let sc = sg * lambda * im * wb;
                for k in 0..3 {
                    positions[i][k] += n_vec[k] * sc;
                }
            }
        }
        if mu > 0.0 {
            let disp = |i: usize| [0, 1, 2].map(|k| positions[i][k] - prev_positions[i][k]);
            let (da0, da1, db0, db1) = (disp(a0), disp(a1), disp(b0), disp(b1));
            let rel = [0, 1, 2]
                .map(|k| da0[k] * (1.0 - s) + da1[k] * s - (db0[k] * (1.0 - t) + db1[k] * t));
            let rn = rel[0] * n_vec[0] + rel[1] * n_vec[1] + rel[2] * n_vec[2];
            let dt_v = [0, 1, 2].map(|k| rel[k] - n_vec[k] * rn);
            let dt_len = (dt_v[0] * dt_v[0] + dt_v[1] * dt_v[1] + dt_v[2] * dt_v[2]).sqrt();
            if dt_len > 1e-10 {
                let frac = (mu * pen / dt_len).min(1.0) / w_eff;
                for &(i, wb, sg) in &ws {
                    let im = inv_masses[i];
                    if im > 0.0 {
                        let sc = -sg * frac * im * wb;
                        for k in 0..3 {
                            positions[i][k] += dt_v[k] * sc;
                        }
                    }
                }
            }
        }
    }
}
