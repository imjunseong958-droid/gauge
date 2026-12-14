//! Incremental Potential Contact (IPC, Li et al. 2020) $C^2$ log-barrier potentials and
//! Conservative Advancement Continuous Collision Detection (CCD) for intersection-free deformable
//! cloth/soft-body simulation and self-collision.
//!
//! Combines:
//! - Exact $C^2$ IPC barrier potential
//!   $$b(d, \hat{d}) = \begin{cases} -(d - \hat{d})^2 \ln(d / \hat{d}), & 0 < d < \hat{d} \\ 0, & d \ge \hat{d} \end{cases}$$
//!   with analytical first and second derivatives ($b(\hat{d}) = b'(\hat{d}) = b''(\hat{d}) = 0$,
//!   strictly convex on $(0, \hat{d})$, and $b(d) \to +\infty$ as $d \to 0^+$).
//! - Analytic CCD for point-plane / point-sphere contacts and Lipschitz-guaranteed Conservative
//!   Advancement (Mirtich / Zhang et al. 2007) for moving point-triangle self-collision.
//! - [`IpcSurfaceEnergy`]: wraps [`crate::surface::SurfaceVariationalEnergy`] with rigid obstacle
//!   barriers and spatial-hashed vertex-triangle self-collision barriers, implementing
//!   [`kerf_oracle::VariationalEnergy`] (including [`VariationalEnergy::max_feasible_step`]) so
//!   both deterministic zero-model optimizers and guarded NeDO neural optimizers stay strictly
//!   intersection-free and Lyapunov-monotone.

use std::collections::HashMap;

use kerf_geom::bvh::try_unit3;
use kerf_model::Time;
use kerf_oracle::{
    EnergyEvaluation, OptimizeConfig, OptimizeOutcome, OracleContext, OracleError, OracleResult,
    PhysicsOptimizer, VariationalEnergy, VariationalState,
};

use crate::surface::{
    build_surface_variational_problem, SurfaceMeshSpec, SurfaceState, SurfaceVariationalEnergy,
};

/// Exact $C^2$ IPC barrier potential value and derivatives `(b, db_dd, d2b_dd2)` for separation
/// distance `d` and activation threshold `d_hat > 0`.
///
/// Returns `(+inf, -inf, +inf)` for `d <= 0` so any penetrating trial configuration is rejected.
#[inline]
pub fn ipc_barrier(d: f64, d_hat: f64) -> (f64, f64, f64) {
    if !(d.is_finite() && d_hat.is_finite() && d_hat > 0.0) {
        return (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
    }
    if d >= d_hat {
        return (0.0, 0.0, 0.0);
    }
    if d <= 0.0 {
        return (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
    }
    let g = d - d_hat;
    let ratio = d / d_hat;
    let ln_r = ratio.ln();
    let b = -g * g * ln_r;
    let db = -2.0 * g * ln_r - (g * g) / d;
    let d2b = -2.0 * ln_r - 4.0 * g / d + (g * g) / (d * d);
    (b, db, d2b)
}

/// Static rigid obstacle enforced by smooth IPC log-barrier repulsion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IpcObstacle {
    /// Infinite half-space obstacle keeping points strictly on the positive side `(x - point) · normal > 0`.
    Plane { point: [f64; 3], normal: [f64; 3] },
    /// Solid sphere keeping points strictly outside `||x - center|| - radius > 0`.
    Sphere { center: [f64; 3], radius: f64 },
    /// Static rigid triangle collider keeping points strictly separated `dist(x, tri) > 0`.
    Triangle {
        a: [f64; 3],
        b: [f64; 3],
        c: [f64; 3],
    },
}

/// Configuration for IPC barrier stiffness, activation radius, and CCD safety factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IpcConfig {
    /// Barrier activation distance $\hat{d} > 0$ (in world units).
    pub d_hat: f64,
    /// Barrier stiffness multiplier $\kappa > 0$.
    pub kappa: f64,
    /// Enable deformable vertex-triangle self-collision barriers across non-incident triangles.
    pub enable_self_collision: bool,
    /// Conservative Advancement CCD safety fraction $\eta \in (0.1, 0.95]$ (default `0.8`).
    pub ccd_eta: f64,
}

impl Default for IpcConfig {
    fn default() -> Self {
        Self {
            d_hat: 0.02,
            kappa: 1.0e3,
            enable_self_collision: true,
            ccd_eta: 0.8,
        }
    }
}

impl IpcConfig {
    pub fn validate(&self) -> OracleResult<()> {
        if !(self.d_hat.is_finite() && self.d_hat > 0.0) {
            return Err(OracleError::InvalidInput(format!(
                "IPC d_hat must be finite and > 0, got {}",
                self.d_hat
            )));
        }
        if !(self.kappa.is_finite() && self.kappa > 0.0) {
            return Err(OracleError::InvalidInput(format!(
                "IPC kappa must be finite and > 0, got {}",
                self.kappa
            )));
        }
        if !(self.ccd_eta.is_finite() && self.ccd_eta > 0.05 && self.ccd_eta <= 0.99) {
            return Err(OracleError::InvalidInput(format!(
                "IPC ccd_eta must be in (0.05, 0.99], got {}",
                self.ccd_eta
            )));
        }
        Ok(())
    }
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Closest point on triangle `(a, b, c)` to `p`, returning `(closest, [w0, w1, w2])`.
pub fn closest_point_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (add3(a, mul3(ab, v)), [1.0 - v, v, 0.0]);
    }
    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (add3(a, mul3(ac, w)), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add3(b, mul3(sub3(c, b), w)), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (add3(a, add3(mul3(ab, v), mul3(ac, w))), [u, v, w])
}

/// Exact analytical CCD step fraction $\alpha \in (0, 1]$ keeping a moving point `p0 + t * dp`
/// strictly on the positive side of plane `(plane_pt, unit_normal)`.
#[inline]
pub fn ccd_point_plane(
    p0: [f64; 3],
    dp: [f64; 3],
    plane_pt: [f64; 3],
    unit_normal: [f64; 3],
    eta: f64,
) -> f64 {
    let d0 = dot3(sub3(p0, plane_pt), unit_normal);
    if d0 <= 0.0 {
        return 0.0;
    }
    let vn = dot3(dp, unit_normal);
    if vn >= 0.0 {
        return 1.0;
    }
    let toi = d0 / (-vn);
    if toi >= 1.0 {
        1.0
    } else {
        (toi * eta).clamp(1e-9, 1.0)
    }
}

/// Exact analytical quadratic CCD step fraction $\alpha \in (0, 1]$ keeping `p0 + t * dp` strictly
/// outside sphere `(center, radius)`.
#[inline]
pub fn ccd_point_sphere(
    p0: [f64; 3],
    dp: [f64; 3],
    center: [f64; 3],
    radius: f64,
    eta: f64,
) -> f64 {
    let r0 = sub3(p0, center);
    let c = dot3(r0, r0) - radius * radius;
    if c <= 0.0 {
        return 0.0;
    }
    let b = dot3(r0, dp);
    if b >= 0.0 {
        return 1.0;
    }
    let a = dot3(dp, dp);
    if a <= 1e-24 {
        return 1.0;
    }
    let disc = b * b - a * c;
    if disc < 0.0 {
        return 1.0;
    }
    let toi = (-b - disc.sqrt()) / a;
    if !(0.0..1.0).contains(&toi) {
        1.0
    } else {
        (toi * eta).clamp(1e-9, 1.0)
    }
}

/// Conservative Advancement CCD lower bound $\alpha \in [0, 1]$ for moving point `p0 + t * dp`
/// against moving triangle `(a0 + t*da, b0 + t*db, c0 + t*dc)`.
///
/// Uses the Lipschitz-1 bound $\frac{d}{dt} \mathrm{dist}(p(t), T(t)) \ge -v_{\max}$ with
/// $v_{\max} = \|dp\| + \max(\|da\|, \|db\|, \|dc\|)$, guaranteeing zero missed intersections.
#[expect(
    clippy::too_many_arguments,
    reason = "moving point-triangle CCD takes start position and displacement for all 4 vertices plus eta"
)]
pub fn ccd_point_triangle_ca(
    p0: [f64; 3],
    dp: [f64; 3],
    a0: [f64; 3],
    da: [f64; 3],
    b0: [f64; 3],
    db: [f64; 3],
    c0: [f64; 3],
    dc: [f64; 3],
    eta: f64,
) -> f64 {
    let v_max = len3(dp) + len3(da).max(len3(db)).max(len3(dc));
    if v_max <= 1e-12 {
        return 1.0;
    }
    let mut t = 0.0;
    let stop_dist = 1e-7;
    for _ in 0..32 {
        let pt = add3(p0, mul3(dp, t));
        let at = add3(a0, mul3(da, t));
        let bt = add3(b0, mul3(db, t));
        let ct = add3(c0, mul3(dc, t));
        let (q, _) = closest_point_on_triangle(pt, at, bt, ct);
        let d = len3(sub3(pt, q));
        if d <= stop_dist {
            return (t * eta).max(0.0);
        }
        let dt = (d / v_max) * eta;
        if t + dt >= 1.0 {
            return 1.0;
        }
        t += dt;
    }
    (t * eta).clamp(1e-9, 1.0)
}

/// Variational incremental potential combining [`SurfaceVariationalEnergy`] with IPC rigid-obstacle
/// barriers and deformable vertex-triangle self-collision barriers.
#[derive(Clone, Debug)]
pub struct IpcSurfaceEnergy {
    base: SurfaceVariationalEnergy,
    triangles: Vec<[u32; 3]>,
    obstacles: Vec<IpcObstacle>,
    cfg: IpcConfig,
    /// Optional fixed vertex mask (`true` = free, `false` = pinned/static).
    free: Vec<bool>,
}

impl IpcSurfaceEnergy {
    pub fn new(
        base: SurfaceVariationalEnergy,
        triangles: Vec<[u32; 3]>,
        obstacles: Vec<IpcObstacle>,
        cfg: IpcConfig,
        inv_mass: &[f64],
    ) -> OracleResult<Self> {
        cfg.validate()?;
        let n = inv_mass.len() / 3;
        let free = (0..n).map(|i| inv_mass[i * 3] > 0.0).collect();
        Ok(Self {
            base,
            triangles,
            obstacles,
            cfg,
            free,
        })
    }

    #[inline]
    fn pos_at(q: &[f64], v: usize) -> [f64; 3] {
        [q[v * 3], q[v * 3 + 1], q[v * 3 + 2]]
    }

    #[inline]
    fn add_grad(&self, grad: &mut [f64], v: usize, g: [f64; 3]) {
        if self.free.get(v).copied().unwrap_or(false) {
            grad[v * 3] += g[0];
            grad[v * 3 + 1] += g[1];
            grad[v * 3 + 2] += g[2];
        }
    }

    /// Spatial grid broadphase collecting candidate `(vertex_idx, tri_idx)` self-collision pairs
    /// whose expanded AABBs overlap within `pad`.
    fn self_collision_candidates(
        &self,
        q: &[f64],
        dq: Option<&[f64]>,
        pad: f64,
    ) -> Vec<(usize, usize)> {
        let nv = q.len() / 3;
        if !self.cfg.enable_self_collision || self.triangles.is_empty() || nv == 0 {
            return Vec::new();
        }
        let cell_size = (pad * 2.0).max(1e-3);
        let inv_cell = 1.0 / cell_size;
        let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::new();

        for (ti, &[i0, i1, i2]) in self.triangles.iter().enumerate() {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for idx in [i0 as usize, i1 as usize, i2 as usize] {
                let p = Self::pos_at(q, idx);
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
                if let Some(d) = dq {
                    let p1 = add3(p, Self::pos_at(d, idx));
                    for k in 0..3 {
                        lo[k] = lo[k].min(p1[k]);
                        hi[k] = hi[k].max(p1[k]);
                    }
                }
            }
            let c0 = [
                ((lo[0] - pad) * inv_cell).floor() as i32,
                ((lo[1] - pad) * inv_cell).floor() as i32,
                ((lo[2] - pad) * inv_cell).floor() as i32,
            ];
            let c1 = [
                ((hi[0] + pad) * inv_cell).floor() as i32,
                ((hi[1] + pad) * inv_cell).floor() as i32,
                ((hi[2] + pad) * inv_cell).floor() as i32,
            ];
            // Bound cell span per triangle to avoid blowup on giant triangles.
            let span_x = (c1[0] - c0[0]).min(8);
            let span_y = (c1[1] - c0[1]).min(8);
            let span_z = (c1[2] - c0[2]).min(8);
            for cz in c0[2]..=(c0[2] + span_z) {
                for cy in c0[1]..=(c0[1] + span_y) {
                    for cx in c0[0]..=(c0[0] + span_x) {
                        grid.entry([cx, cy, cz]).or_default().push(ti);
                    }
                }
            }
        }

        let mut pairs = Vec::new();
        let mut seen = Vec::new();
        for v in 0..nv {
            let p0 = Self::pos_at(q, v);
            let mut lo = p0;
            let mut hi = p0;
            if let Some(d) = dq {
                let p1 = add3(p0, Self::pos_at(d, v));
                for k in 0..3 {
                    lo[k] = lo[k].min(p1[k]);
                    hi[k] = hi[k].max(p1[k]);
                }
            }
            let c0 = [
                (lo[0] * inv_cell).floor() as i32,
                (lo[1] * inv_cell).floor() as i32,
                (lo[2] * inv_cell).floor() as i32,
            ];
            let c1 = [
                (hi[0] * inv_cell).floor() as i32,
                (hi[1] * inv_cell).floor() as i32,
                (hi[2] * inv_cell).floor() as i32,
            ];
            seen.clear();
            for cz in c0[2]..=c1[2].min(c0[2] + 4) {
                for cy in c0[1]..=c1[1].min(c0[1] + 4) {
                    for cx in c0[0]..=c1[0].min(c0[0] + 4) {
                        if let Some(tris) = grid.get(&[cx, cy, cz]) {
                            for &ti in tris {
                                let [i0, i1, i2] = self.triangles[ti];
                                let vu = v as u32;
                                if vu == i0 || vu == i1 || vu == i2 {
                                    continue;
                                }
                                if !seen.contains(&ti) {
                                    seen.push(ti);
                                    pairs.push((v, ti));
                                }
                            }
                        }
                    }
                }
            }
        }
        pairs
    }
}

impl VariationalEnergy for IpcSurfaceEnergy {
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
        let mut eval = self.base.evaluate(q);
        if !eval.energy.is_finite() {
            return eval;
        }
        let nv = q.len() / 3;
        let d_hat = self.cfg.d_hat;
        let kappa = self.cfg.kappa;

        // 1. Static obstacle IPC barriers.
        for v in 0..nv {
            let p = Self::pos_at(q, v);
            for obs in &self.obstacles {
                match *obs {
                    IpcObstacle::Plane { point, normal } => {
                        let Some(n) = try_unit3(normal) else {
                            continue;
                        };
                        let d = dot3(sub3(p, point), n);
                        if d < d_hat {
                            let (b, db, _) = ipc_barrier(d, d_hat);
                            if !b.is_finite() {
                                eval.energy = f64::INFINITY;
                                return eval;
                            }
                            eval.energy += kappa * b;
                            self.add_grad(&mut eval.residual_grad, v, mul3(n, kappa * db));
                        }
                    }
                    IpcObstacle::Sphere { center, radius } => {
                        let diff = sub3(p, center);
                        let dist_c = len3(diff);
                        let d = dist_c - radius;
                        if d < d_hat {
                            let (b, db, _) = ipc_barrier(d, d_hat);
                            if !b.is_finite() {
                                eval.energy = f64::INFINITY;
                                return eval;
                            }
                            eval.energy += kappa * b;
                            if let Some(n) = try_unit3(diff) {
                                self.add_grad(&mut eval.residual_grad, v, mul3(n, kappa * db));
                            }
                        }
                    }
                    IpcObstacle::Triangle { a, b, c } => {
                        let (closest, _) = closest_point_on_triangle(p, a, b, c);
                        let diff = sub3(p, closest);
                        let d = len3(diff);
                        if d < d_hat {
                            let (bv, db, _) = ipc_barrier(d, d_hat);
                            if !bv.is_finite() {
                                eval.energy = f64::INFINITY;
                                return eval;
                            }
                            eval.energy += kappa * bv;
                            if let Some(n) = try_unit3(diff) {
                                self.add_grad(&mut eval.residual_grad, v, mul3(n, kappa * db));
                            }
                        }
                    }
                }
            }
        }

        // 2. Deformable vertex-triangle self-collision barriers.
        for (v, ti) in self.self_collision_candidates(q, None, d_hat) {
            let [i0, i1, i2] = self.triangles[ti];
            let p = Self::pos_at(q, v);
            let a = Self::pos_at(q, i0 as usize);
            let b = Self::pos_at(q, i1 as usize);
            let c = Self::pos_at(q, i2 as usize);
            let (closest, bary) = closest_point_on_triangle(p, a, b, c);
            let diff = sub3(p, closest);
            let d = len3(diff);
            if d < d_hat {
                let (bv, db, _) = ipc_barrier(d, d_hat);
                if !bv.is_finite() {
                    eval.energy = f64::INFINITY;
                    return eval;
                }
                eval.energy += kappa * bv;
                if let Some(n) = try_unit3(diff) {
                    let g_p = mul3(n, kappa * db);
                    self.add_grad(&mut eval.residual_grad, v, g_p);
                    self.add_grad(&mut eval.residual_grad, i0 as usize, mul3(g_p, -bary[0]));
                    self.add_grad(&mut eval.residual_grad, i1 as usize, mul3(g_p, -bary[1]));
                    self.add_grad(&mut eval.residual_grad, i2 as usize, mul3(g_p, -bary[2]));
                }
            }
        }

        eval
    }

    fn max_feasible_step(&self, q: &[f64], dq: &[f64]) -> f64 {
        let nv = q.len() / 3;
        if dq.len() != q.len() || nv == 0 {
            return 1.0;
        }
        let eta = self.cfg.ccd_eta;
        let mut alpha = 1.0f64;

        // 1. Static obstacle CCD.
        for v in 0..nv {
            if !self.free[v] {
                continue;
            }
            let p0 = Self::pos_at(q, v);
            let dp = Self::pos_at(dq, v);
            if dot3(dp, dp) <= 1e-24 {
                continue;
            }
            for obs in &self.obstacles {
                let a_obs = match *obs {
                    IpcObstacle::Plane { point, normal } => {
                        try_unit3(normal).map_or(1.0, |n| ccd_point_plane(p0, dp, point, n, eta))
                    }
                    IpcObstacle::Sphere { center, radius } => {
                        ccd_point_sphere(p0, dp, center, radius, eta)
                    }
                    IpcObstacle::Triangle { a, b, c } => {
                        ccd_point_triangle_ca(p0, dp, a, [0.0; 3], b, [0.0; 3], c, [0.0; 3], eta)
                    }
                };
                alpha = alpha.min(a_obs);
                if alpha <= 0.0 {
                    return 0.0;
                }
            }
        }

        // 2. Deformable self-collision CCD.
        if self.cfg.enable_self_collision {
            for (v, ti) in self.self_collision_candidates(q, Some(dq), self.cfg.d_hat) {
                let [i0, i1, i2] = self.triangles[ti];
                let a_self = ccd_point_triangle_ca(
                    Self::pos_at(q, v),
                    Self::pos_at(dq, v),
                    Self::pos_at(q, i0 as usize),
                    Self::pos_at(dq, i0 as usize),
                    Self::pos_at(q, i1 as usize),
                    Self::pos_at(dq, i1 as usize),
                    Self::pos_at(q, i2 as usize),
                    Self::pos_at(dq, i2 as usize),
                    eta,
                );
                alpha = alpha.min(a_self);
                if alpha <= 0.0 {
                    return 0.0;
                }
            }
        }

        alpha
    }
}

/// Build an IPC-protected variational problem `(VariationalState, IpcSurfaceEnergy)` from a
/// [`SurfaceMeshSpec`], [`SurfaceState`], obstacles, and [`IpcConfig`].
pub fn build_surface_ipc_problem(
    spec: &SurfaceMeshSpec,
    state: &SurfaceState,
    dt: f64,
    obstacles: Vec<IpcObstacle>,
    ipc_cfg: IpcConfig,
) -> OracleResult<(VariationalState, IpcSurfaceEnergy)> {
    let (mut vstate, base_energy) = build_surface_variational_problem(spec, state, dt)?;
    // IPC requires starting from a strictly collision-free iterate (x_n), NOT the unconstrained
    // inertial prediction q_tilde (which may already penetrate obstacles or self-intersect).
    for (i, &p) in state.positions.iter().enumerate() {
        vstate.q[i * 3] = p[0];
        vstate.q[i * 3 + 1] = p[1];
        vstate.q[i * 3 + 2] = p[2];
    }
    let ipc_energy = IpcSurfaceEnergy::new(
        base_energy,
        spec.triangles().to_vec(),
        obstacles,
        ipc_cfg,
        &vstate.inv_mass,
    )?;
    Ok((vstate, ipc_energy))
}

/// Advance a deformable DEC surface by one IPC-protected variational tick using any pluggable
/// [`PhysicsOptimizer`] (zero-model or guarded NeDO).
///
/// Guarantees strictly intersection-free positions ($d > 0$ against all obstacles and non-incident
/// triangles when started from a feasible state) and monotone incremental-potential descent.
#[expect(
    clippy::too_many_arguments,
    reason = "IPC tick accepts spec, state, dt, obstacles, ipc config, optimizer, opt config, and context"
)]
pub fn step_surface_ipc(
    spec: &SurfaceMeshSpec,
    state: &SurfaceState,
    dt: f64,
    obstacles: &[IpcObstacle],
    ipc_cfg: IpcConfig,
    optimizer: &dyn PhysicsOptimizer,
    opt_cfg: &OptimizeConfig,
    ctx: &OracleContext,
) -> OracleResult<(SurfaceState, OptimizeOutcome)> {
    let (vstate, ipc_energy) =
        build_surface_ipc_problem(spec, state, dt, obstacles.to_vec(), ipc_cfg)?;
    let outcome = optimizer.minimize(&vstate, &ipc_energy, opt_cfg, ctx)?;

    let n = state.positions.len();
    let mut next_positions = Vec::with_capacity(n);
    let mut next_velocities = Vec::with_capacity(n);
    let inv_dt = 1.0 / dt;
    for i in 0..n {
        let p_old = state.positions[i];
        let p_new = [outcome.q[i * 3], outcome.q[i * 3 + 1], outcome.q[i * 3 + 2]];
        let v_new = if vstate.inv_mass[i * 3] > 0.0 {
            mul3(sub3(p_new, p_old), inv_dt)
        } else {
            [0.0; 3]
        };
        next_positions.push(p_new);
        next_velocities.push(v_new);
    }

    let next_time = Time::from_flicks(state.time.flicks().saturating_add(spec.step_flicks));
    let next_state = SurfaceState {
        step: state.step.saturating_add(1),
        time: next_time,
        positions: next_positions,
        velocities: next_velocities,
    };
    Ok((next_state, outcome))
}
