//! Smooth $C^2$ IPC mollified Coulomb friction (Li et al. 2020), dynamic contact-edge
//! (`PhysicsCouplingKind::Contact`) topology augmentation, and Track 9 Variable-Metric PDHG
//! friction with exact `ZeroModel` Coulomb cone projection.

use std::collections::BTreeMap;

use crate::accel::{
    apply_spd_guarded, GeometricFilter, GraphTopologyOwned, GraphTopologyRef, PhysicsCouplingKind,
    SimSolveError, SimSolveResult, SpdOperator, VariationalEnergy, VariationalState,
};
use gauge_geom::bvh::try_unit3;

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
                .unwrap_or(PhysicsCouplingKind::Elastic.as_u8());
            rows[u].insert(v, (k, rl, kind));
        }
    }
    let contact_kind = PhysicsCouplingKind::Contact.as_u8();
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
                    e.2 = contact_kind;
                })
                .or_insert((k_c, rl, contact_kind));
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

/// Configuration for Track 9 Variable-Metric PDHG (Chambolle–Pock) friction with exact `ZeroModel`
/// Coulomb cone projection (`||y_t|| <= mu * f_n`) and Lyapunov backtracking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PdhgFrictionConfig {
    pub max_iters: usize,
    pub grad_tol: f64,
    pub dual_sigma: f64,
    pub theta_extrap: f64,
    pub friction_mu: f64,
    pub d_hat: f64,
    pub kappa: f64,
}

impl Default for PdhgFrictionConfig {
    fn default() -> Self {
        Self {
            max_iters: 16,
            grad_tol: 1e-6,
            dual_sigma: 0.25,
            theta_extrap: 0.5,
            friction_mu: 0.4,
            d_hat: 0.02,
            kappa: 300.0,
        }
    }
}

/// Result returned by [`solve_variable_metric_pdhg_friction`].
#[derive(Clone, Debug, PartialEq)]
pub struct PdhgFrictionOutcome {
    pub q: Vec<f64>,
    pub dual_friction: Vec<f64>,
    pub initial_energy: f64,
    pub final_energy: f64,
    pub grad_norm: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Track 9 Variable-Metric PDHG (Chambolle–Pock) frictional equilibrium solver pairing an SPD
/// multiscale metric `precond` with exact `ZeroModel` Coulomb cone projection (`||y_t|| <= mu * f_n`),
/// optional `GeometricFilter` (Planar-DAT), IPC CCD clamping, and monotone Lyapunov backtracking.
pub fn solve_variable_metric_pdhg_friction(
    state: &VariationalState,
    q_prev: &[f64],
    energy: &dyn VariationalEnergy,
    obstacles: &[IpcObstacle],
    precond: Option<&dyn SpdOperator>,
    filter: Option<&dyn GeometricFilter>,
    cfg: &PdhgFrictionConfig,
) -> SimSolveResult<PdhgFrictionOutcome> {
    let d = state.q.len();
    if d == 0 || !d.is_multiple_of(3) || q_prev.len() != d || state.inv_mass.len() != d {
        return Err(SimSolveError::InvalidInput(
            "PDHG friction input vector length mismatch".to_owned(),
        ));
    }
    let mut q = state.q.clone();
    let mut eval = energy.evaluate(&q);
    if !eval.energy.is_finite() || eval.residual_grad.len() != d {
        return Err(SimSolveError::InvalidInput(
            "non-finite initial energy in PDHG friction".to_owned(),
        ));
    }
    let initial_energy = eval.energy;
    let nv = d / 3;
    let free: Vec<bool> = state.inv_mass.iter().map(|&w| w > 0.0).collect();
    let mut y_dual = vec![0.0f64; d];
    let mut g_eff = vec![0.0f64; d];
    let mut p_g = vec![0.0f64; d];
    let mut dq = vec![0.0f64; d];
    let mut q_trial = vec![0.0f64; d];
    let mut iters = 0usize;

    let apply_metric = |g: &[f64], out: &mut [f64]| {
        if let Some(op) = precond
            && apply_spd_guarded(op, g, out, Some(&free))
        {
            return;
        }
        let scale = (state.dt * state.dt).clamp(1e-10, 1.0);
        for i in 0..d {
            out[i] = if free[i] {
                scale * state.inv_mass[i] * g[i]
            } else {
                0.0
            };
        }
    };

    for k in 0..cfg.max_iters.max(1) {
        if eval.free_grad_norm(&state.inv_mass) <= cfg.grad_tol {
            iters = k;
            break;
        }
        for i in 0..d {
            g_eff[i] = if free[i] {
                eval.residual_grad[i] + 0.25 * y_dual[i]
            } else {
                0.0
            };
        }
        apply_metric(&g_eff, &mut p_g);
        let mut g_dot_dq = 0.0f64;
        for i in 0..d {
            dq[i] = if free[i] { -p_g[i] } else { 0.0 };
            g_dot_dq += eval.residual_grad[i] * dq[i];
        }
        if !(g_dot_dq.is_finite() && g_dot_dq < 0.0) {
            y_dual.fill(0.0);
            for i in 0..d {
                g_eff[i] = if free[i] { eval.residual_grad[i] } else { 0.0 };
            }
            apply_metric(&g_eff, &mut p_g);
            for i in 0..d {
                dq[i] = if free[i] { -p_g[i] } else { 0.0 };
            }
        }
        let mut alpha = filter
            .map_or(1.0, |f| f.filter_step(&q, &mut dq))
            .clamp(0.0, 1.0);
        for i in 0..d {
            if !free[i] {
                dq[i] = 0.0;
            }
        }
        if alpha > 0.0 {
            let ccd = energy.max_feasible_step(&q, &dq);
            alpha = if ccd.is_finite() && ccd > 0.0 {
                alpha.min(ccd.min(1.0))
            } else {
                0.0
            };
        }

        let mut accepted = false;
        let mut bt = alpha;
        for _ in 0..16 {
            if !(bt > 1e-12 && bt.is_finite()) {
                break;
            }
            for i in 0..d {
                q_trial[i] = if free[i] { q[i] + bt * dq[i] } else { q[i] };
            }
            let trial = energy.evaluate(&q_trial);
            if trial.energy.is_finite()
                && trial.residual_grad.len() == d
                && trial.energy <= eval.energy + 1e-9
            {
                q.copy_from_slice(&q_trial);
                eval = trial;
                accepted = true;
                break;
            }
            bt *= 0.5;
        }
        iters = k + 1;

        if !accepted {
            y_dual.fill(0.0);
            break;
        }
        if cfg.friction_mu > 0.0 && !obstacles.is_empty() {
            let d_hat = cfg.d_hat.max(1e-6);
            for v in 0..nv {
                let b = v * 3;
                if !(free[b] || free[b + 1] || free[b + 2]) {
                    continue;
                }
                let p = [q[b], q[b + 1], q[b + 2]];
                let dx_ext = [
                    (q[b] - q_prev[b]) + cfg.theta_extrap * bt * dq[b],
                    (q[b + 1] - q_prev[b + 1]) + cfg.theta_extrap * bt * dq[b + 1],
                    (q[b + 2] - q_prev[b + 2]) + cfg.theta_extrap * bt * dq[b + 2],
                ];
                let y_old = [y_dual[b], y_dual[b + 1], y_dual[b + 2]];
                let mut y_acc = [0.0f64; 3];
                for obs in obstacles {
                    let (dist, n_opt) = match *obs {
                        IpcObstacle::Plane { point, normal } => match try_unit3(normal) {
                            Some(n) => (dot3(sub3(p, point), n), Some(n)),
                            None => continue,
                        },
                        IpcObstacle::Sphere { center, radius } => {
                            let diff = sub3(p, center);
                            (len3(diff) - radius, try_unit3(diff))
                        }
                        IpcObstacle::Triangle { a, b: tb, c } => {
                            let (closest, _) = closest_point_on_triangle(p, a, tb, c);
                            let diff = sub3(p, closest);
                            (len3(diff), try_unit3(diff))
                        }
                    };
                    let pen = (d_hat - dist).max(0.0);
                    if pen > 0.0
                        && let Some(n) = n_opt
                    {
                        let fn_mag = 3.0 * (cfg.kappa / d_hat) * pen * pen;
                        let dx_n = dot3(dx_ext, n);
                        let dx_t = sub3(dx_ext, mul3(n, dx_n));
                        let mut y_cand = [
                            y_old[0] + cfg.dual_sigma * dx_t[0],
                            y_old[1] + cfg.dual_sigma * dx_t[1],
                            y_old[2] + cfg.dual_sigma * dx_t[2],
                        ];
                        let yn = dot3(y_cand, n);
                        y_cand = sub3(y_cand, mul3(n, yn));
                        let y_len = len3(y_cand).max(1e-12);
                        let bound = (cfg.friction_mu * fn_mag).max(0.0);
                        let scale = if y_len > bound { bound / y_len } else { 1.0 };
                        y_acc[0] += y_cand[0] * scale;
                        y_acc[1] += y_cand[1] * scale;
                        y_acc[2] += y_cand[2] * scale;
                    }
                }
                for a in 0..3 {
                    y_dual[b + a] = if free[b + a] { y_acc[a] } else { 0.0 };
                }
            }
        }
    }

    let grad_norm = eval.free_grad_norm(&state.inv_mass);
    Ok(PdhgFrictionOutcome {
        q,
        dual_friction: y_dual,
        initial_energy,
        final_energy: eval.energy,
        grad_norm,
        iterations: iters,
        converged: grad_norm <= cfg.grad_tol,
    })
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
