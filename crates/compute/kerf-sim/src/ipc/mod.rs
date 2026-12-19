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
//!   both deterministic analytical optimizers and guarded GEODE optimizers stay strictly
//!   intersection-free and Lyapunov-monotone.

mod friction;
mod pairs;
mod planar_dat;

use kerf_geom::bvh::try_unit3;
use kerf_model::Time;
use kerf_oracle::{
    EnergyEvaluation, OptimizeConfig, OptimizeOutcome, OracleContext, OracleError, OracleResult,
    PhysicsOptimizer, VariationalEnergy, VariationalState,
};
use rayon::prelude::*;

use crate::surface::{
    build_surface_variational_problem, SurfaceMeshSpec, SurfaceState, SurfaceVariationalEnergy,
};

pub use friction::ipc_friction_mollifier;
pub(crate) use friction::project_rod_self_collisions;
use friction::IpcDynamicData;
use pairs::{SelfPairs, PER_THREAD};
pub use planar_dat::{
    build_surface_ipc_driver, build_surface_ipc_driver_from_registry, PlanarDatConfig,
    PlanarDatFilter, PlanarDatReport,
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

/// Configuration for IPC barrier stiffness, activation radius, friction, and CCD safety factor.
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
    /// Coulomb friction coefficient $\mu \ge 0$ (`0.0` = frictionless, default).
    pub friction_mu: f64,
    /// Mollified friction slip threshold $\varepsilon_v > 0$ (meters per step, default `1e-3`).
    pub friction_eps_v: f64,
}

impl Default for IpcConfig {
    fn default() -> Self {
        Self {
            d_hat: 0.02,
            kappa: 1.0e3,
            enable_self_collision: true,
            ccd_eta: 0.8,
            friction_mu: 0.0,
            friction_eps_v: 1.0e-3,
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
        if !(self.friction_mu.is_finite() && self.friction_mu >= 0.0) {
            return Err(OracleError::InvalidInput(format!(
                "IPC friction_mu must be finite and >= 0, got {}",
                self.friction_mu
            )));
        }
        if !(self.friction_eps_v.is_finite() && self.friction_eps_v > 0.0) {
            return Err(OracleError::InvalidInput(format!(
                "IPC friction_eps_v must be finite and > 0, got {}",
                self.friction_eps_v
            )));
        }
        Ok(())
    }
}

#[inline]
pub(super) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(super) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(super) fn mul3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn len3(a: [f64; 3]) -> f64 {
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
    reason = "moving point-triangle CCD takes start position and displacement for all 4 vertices, eta and cap"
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
    cap: f64,
) -> f64 {
    let v_max = len3(dp) + len3(da).max(len3(db)).max(len3(dc));
    advance(v_max, eta, cap, |t| {
        let pt = add3(p0, mul3(dp, t));
        let at = add3(a0, mul3(da, t));
        let bt = add3(b0, mul3(db, t));
        let ct = add3(c0, mul3(dc, t));
        let (q, _) = closest_point_on_triangle(pt, at, bt, ct);
        len3(sub3(pt, q))
    })
}

/// Exact closest points `(pa, pb)` and parameters `(s, t) in [0, 1]^2` between two line segments
/// `A = [a0, a1]` and `B = [b0, b1]` (Ericson, *Real-Time Collision Detection*, §5.1.9).
pub fn closest_points_segment_segment(
    a0: [f64; 3],
    a1: [f64; 3],
    b0: [f64; 3],
    b1: [f64; 3],
) -> ([f64; 3], [f64; 3], f64, f64) {
    let d1 = sub3(a1, a0);
    let d2 = sub3(b1, b0);
    let r = sub3(a0, b0);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);
    const EPS: f64 = 1e-18;

    let (s, t) = if a <= EPS && e <= EPS {
        (0.0, 0.0)
    } else if a <= EPS {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= EPS {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s_val = if denom > EPS {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let t_nom = b * s_val + f;
            let t_val = if t_nom < 0.0 {
                s_val = (-c / a).clamp(0.0, 1.0);
                0.0
            } else if t_nom > e {
                s_val = ((b - c) / a).clamp(0.0, 1.0);
                1.0
            } else {
                t_nom / e
            };
            (s_val, t_val)
        }
    };

    (add3(a0, mul3(d1, s)), add3(b0, mul3(d2, t)), s, t)
}

/// Conservative Advancement CCD lower bound $\alpha \in [0, 1]$ for moving segment
/// `(a0 + t*da0, a1 + t*da1)` against moving segment `(b0 + t*db0, b1 + t*db1)`.
///
/// Uses the exact Lipschitz-1 bound $v_{\max} = \max(\|da_0\|, \|da_1\|) + \max(\|db_0\|, \|db_1\|)$,
/// guaranteeing zero missed edge-edge intersections.
#[expect(
    clippy::too_many_arguments,
    reason = "moving edge-edge CCD takes start positions and displacements for all 4 endpoints, eta and cap"
)]
pub fn ccd_edge_edge_ca(
    a0: [f64; 3],
    da0: [f64; 3],
    a1: [f64; 3],
    da1: [f64; 3],
    b0: [f64; 3],
    db0: [f64; 3],
    b1: [f64; 3],
    db1: [f64; 3],
    eta: f64,
    cap: f64,
) -> f64 {
    let v_max = len3(da0).max(len3(da1)) + len3(db0).max(len3(db1));
    advance(v_max, eta, cap, |t| {
        let qa0 = add3(a0, mul3(da0, t));
        let qa1 = add3(a1, mul3(da1, t));
        let qb0 = add3(b0, mul3(db0, t));
        let qb1 = add3(b1, mul3(db1, t));
        let (pa, pb, _, _) = closest_points_segment_segment(qa0, qa1, qb0, qb1);
        len3(sub3(pa, pb))
    })
}

/// Advances `t` by what the gap `dist(t)` allows at closing speed `v_max`, and returns the safe step
/// fraction. The step found never shrinks on the way, so once it reaches `cap` the rest of the search
/// cannot lower a minimum that stands at `cap`, and `cap` is returned.
fn advance(v_max: f64, eta: f64, cap: f64, dist: impl Fn(f64) -> f64) -> f64 {
    if v_max <= 1e-12 {
        return 1.0;
    }
    let mut t = 0.0;
    let stop_dist = 1e-7;
    for _ in 0..32 {
        let d = dist(t);
        if d <= stop_dist {
            return (t * eta).max(0.0);
        }
        let dt = (d / v_max) * eta;
        if t + dt >= 1.0 {
            return 1.0;
        }
        t += dt;
        if t * eta >= cap {
            return cap;
        }
    }
    (t * eta).clamp(1e-9, 1.0)
}

/// Variational incremental potential combining [`SurfaceVariationalEnergy`] with IPC rigid-obstacle
/// barriers and full deformable **Vertex–Triangle (VT) + Edge–Edge (EE)** self-collision barriers.
#[derive(Clone, Debug)]
pub struct IpcSurfaceEnergy {
    base: SurfaceVariationalEnergy,
    pairs: SelfPairs,
    obstacles: Vec<IpcObstacle>,
    cfg: IpcConfig,
    /// Optional fixed vertex mask (`true` = free, `false` = pinned/static).
    free: Vec<bool>,
    dynamic: IpcDynamicData,
}

impl IpcSurfaceEnergy {
    pub fn new(
        base: SurfaceVariationalEnergy,
        triangles: Vec<[u32; 3]>,
        obstacles: Vec<IpcObstacle>,
        cfg: IpcConfig,
        inv_mass: &[f64],
    ) -> OracleResult<Self> {
        Self::new_with_q0(base, triangles, obstacles, cfg, inv_mass, &[])
    }

    pub fn new_with_q0(
        base: SurfaceVariationalEnergy,
        triangles: Vec<[u32; 3]>,
        obstacles: Vec<IpcObstacle>,
        cfg: IpcConfig,
        inv_mass: &[f64],
        q0: &[f64],
    ) -> OracleResult<Self> {
        cfg.validate()?;
        let n = inv_mass.len() / 3;
        let free = (0..n).map(|i| inv_mass[i * 3] > 0.0).collect();
        let pairs = SelfPairs::new(triangles, cfg.d_hat);
        let dynamic = IpcDynamicData::build(base.graph_topology(), q0, &pairs, &obstacles, &cfg);
        Ok(Self {
            base,
            pairs,
            obstacles,
            cfg,
            free,
            dynamic,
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

        // 2. Deformable Vertex-Triangle (VT) & Edge-Edge (EE) self-collision barriers.
        if self.cfg.enable_self_collision {
            let press = |verts: [u32; 4], shares: [f64; 4], diff: [f64; 3]| {
                let d = len3(diff);
                (d < d_hat).then(|| {
                    let (b, db, _) = ipc_barrier(d, d_hat);
                    let force = try_unit3(diff).map(|n| mul3(n, kappa * db));
                    (b, force, verts, shares)
                })
            };
            let (vt, ee) = self.pairs.near(q, None);
            let vt = vt
                .par_iter()
                .with_min_len(PER_THREAD)
                .filter_map(|&(v, t)| {
                    let [a, b, c] = self.pairs.triangles[t];
                    let p = Self::pos_at(q, v);
                    let (closest, bary) = closest_point_on_triangle(
                        p,
                        Self::pos_at(q, a as usize),
                        Self::pos_at(q, b as usize),
                        Self::pos_at(q, c as usize),
                    );
                    press(
                        [v as u32, a, b, c],
                        [1.0, -bary[0], -bary[1], -bary[2]],
                        sub3(p, closest),
                    )
                });
            let ee = ee
                .par_iter()
                .with_min_len(PER_THREAD)
                .filter_map(|&(e, f)| {
                    let ([a, b], [c, d]) = (self.pairs.edges[e], self.pairs.edges[f]);
                    let (on_e, on_f, s, t) = closest_points_segment_segment(
                        Self::pos_at(q, a as usize),
                        Self::pos_at(q, b as usize),
                        Self::pos_at(q, c as usize),
                        Self::pos_at(q, d as usize),
                    );
                    press([a, b, c, d], [1.0 - s, s, -(1.0 - t), -t], sub3(on_e, on_f))
                });
            let pressing: Vec<_> = vt.chain(ee).collect();
            for (b, force, verts, shares) in pressing {
                if !b.is_finite() {
                    eval.energy = f64::INFINITY;
                    return eval;
                }
                eval.energy += kappa * b;
                if let Some(force) = force {
                    for (v, share) in verts.into_iter().zip(shares) {
                        self.add_grad(&mut eval.residual_grad, v as usize, mul3(force, share));
                    }
                }
            }
        }

        // 3. Smooth C^2 lagged mollified Coulomb friction.
        self.dynamic.eval_friction(
            q,
            &self.cfg,
            &self.free,
            &mut eval.energy,
            &mut eval.residual_grad,
        );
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
                    IpcObstacle::Triangle { a, b, c } => ccd_point_triangle_ca(
                        p0, dp, a, [0.0; 3], b, [0.0; 3], c, [0.0; 3], eta, alpha,
                    ),
                };
                alpha = alpha.min(a_obs);
                if alpha <= 0.0 {
                    return 0.0;
                }
            }
        }

        // 2. Deformable VT + EE self-collision CCD.
        if self.cfg.enable_self_collision {
            alpha = self.pairs.feasible_step(q, dq, eta, alpha);
        }

        alpha
    }

    fn graph_topology(&self) -> Option<kerf_oracle::GraphTopologyRef<'_>> {
        self.dynamic
            .topology()
            .or_else(|| self.base.graph_topology())
    }

    fn fiber_kinds(&self) -> Option<&[u8]> {
        self.base.fiber_kinds()
    }

    fn diagonal_hessian(&self, q: &[f64]) -> Option<Vec<f64>> {
        let mut h_diag = self.base.diagonal_hessian();
        let nv = q.len() / 3;
        if h_diag.len() != q.len() || nv == 0 {
            return None;
        }
        let d_hat = self.cfg.d_hat;
        let kappa = self.cfg.kappa;
        for v in 0..nv {
            if !self.free.get(v).copied().unwrap_or(false) {
                continue;
            }
            let p = Self::pos_at(q, v);
            for obs in &self.obstacles {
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
                    && let Some(n) = n_opt
                {
                    let (_, _, d2b) = ipc_barrier(d, d_hat);
                    if d2b.is_finite() && d2b > 0.0 {
                        let k_c = kappa * d2b;
                        for a in 0..3 {
                            h_diag[v * 3 + a] += k_c * n[a] * n[a];
                        }
                    }
                }
            }
        }

        if self.cfg.enable_self_collision {
            let mut add_pair = |verts: [u32; 4], shares: [f64; 4], diff: [f64; 3]| {
                let d = len3(diff);
                if d > 0.0
                    && d < d_hat
                    && let Some(n) = try_unit3(diff)
                {
                    let (_, _, d2b) = ipc_barrier(d, d_hat);
                    if d2b.is_finite() && d2b > 0.0 {
                        let k_c = kappa * d2b;
                        for (vi, w) in verts.into_iter().zip(shares) {
                            let v = vi as usize;
                            if w != 0.0 && self.free.get(v).copied().unwrap_or(false) {
                                let k_w2 = k_c * w * w;
                                for a in 0..3 {
                                    h_diag[v * 3 + a] += k_w2 * n[a] * n[a];
                                }
                            }
                        }
                    }
                }
            };
            let (vt_pairs, ee_pairs) = self.pairs.near(q, None);
            for (v, t) in vt_pairs {
                let [a, b, c] = self.pairs.triangles[t];
                let p = Self::pos_at(q, v);
                let (closest, bary) = closest_point_on_triangle(
                    p,
                    Self::pos_at(q, a as usize),
                    Self::pos_at(q, b as usize),
                    Self::pos_at(q, c as usize),
                );
                add_pair(
                    [v as u32, a, b, c],
                    [1.0, bary[0], bary[1], bary[2]],
                    sub3(p, closest),
                );
            }
            for (e, f) in ee_pairs {
                let ([a, b], [c, d_v]) = (self.pairs.edges[e], self.pairs.edges[f]);
                let (on_e, on_f, s, t) = closest_points_segment_segment(
                    Self::pos_at(q, a as usize),
                    Self::pos_at(q, b as usize),
                    Self::pos_at(q, c as usize),
                    Self::pos_at(q, d_v as usize),
                );
                add_pair([a, b, c, d_v], [1.0 - s, s, 1.0 - t, t], sub3(on_e, on_f));
            }
        }
        self.dynamic
            .add_friction_diag(q, &self.cfg, &self.free, &mut h_diag);
        Some(h_diag)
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
    for (i, &p) in state.positions.iter().enumerate() {
        vstate.q[i * 3] = p[0];
        vstate.q[i * 3 + 1] = p[1];
        vstate.q[i * 3 + 2] = p[2];
    }
    let ipc_energy = IpcSurfaceEnergy::new_with_q0(
        base_energy,
        spec.triangles().to_vec(),
        obstacles,
        ipc_cfg,
        &vstate.inv_mass,
        &vstate.q,
    )?;
    Ok((vstate, ipc_energy))
}

/// Advance a deformable DEC surface by one IPC-protected variational tick using any pluggable
/// [`PhysicsOptimizer`] (analytical or guarded GEODE).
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::DEFAULT_STEP_FLICKS;

    #[test]
    fn edge_edge_ipc_barrier_gradient_and_ccd_prevent_scissoring() {
        // Two disjoint triangles whose non-adjacent skew edges cross in XZ separated by y = 0.015.
        let pos = vec![
            [-0.2, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.0, -0.3],
            [0.0, 0.015, -0.2],
            [0.0, 0.015, 0.2],
            [0.3, 0.015, 0.0],
        ];
        let tris = vec![[0, 1, 2], [3, 4, 5]];
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 0.0;
        spec.bending_stiffness = 0.0;
        spec.gravity = [0.0; 3];
        let state = spec.initial_state();
        let cfg = IpcConfig {
            d_hat: 0.04,
            kappa: 200.0,
            enable_self_collision: true,
            ccd_eta: 0.8,
            ..IpcConfig::default()
        };
        let (vstate, energy) =
            build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), vec![], cfg).unwrap();

        // 0. Graph topology preserves true rest edge lengths & zero elastic stiffness on elastic
        //    edges while injecting active `GEODE_EDGE_CONTACT` edges for close VT/EE pairs.
        let topo = energy
            .graph_topology()
            .expect("IpcSurfaceEnergy must expose graph topology");
        let mut elastic_edges = 0usize;
        let mut contact_edges = 0usize;
        for idx in 0..topo.col_idx.len() {
            let kind = topo
                .edge_kind
                .and_then(|k| k.get(idx))
                .copied()
                .unwrap_or(kerf_oracle::GEODE_EDGE_ELASTIC);
            if kind == kerf_oracle::GEODE_EDGE_CONTACT {
                assert!(
                    topo.edge_stiffness[idx] > 0.0 && topo.edge_rest_len[idx] < cfg.d_hat as f32,
                    "active contact edge must carry positive barrier curvature and gap < d_hat"
                );
                contact_edges += 1;
            } else {
                assert!(
                    topo.edge_rest_len[idx] > 0.1,
                    "expected true Euclidean rest length on elastic edge, got {}",
                    topo.edge_rest_len[idx]
                );
                assert_eq!(
                    topo.edge_stiffness[idx], 0.0,
                    "zero stretch_stiffness must not leak inertial mass into elastic edge stiffness"
                );
                elastic_edges += 1;
            }
        }
        assert!(elastic_edges > 0 && contact_edges > 0);

        // 1. Finite-difference gradient check on EE barrier along Y.
        let eval0 = energy.evaluate(&vstate.q);
        assert!(eval0.energy.is_finite() && eval0.energy > 0.0);
        let eps = 1e-6;
        for v in [0usize, 1, 3, 4] {
            let mut qp = vstate.q.clone();
            let mut qm = vstate.q.clone();
            qp[v * 3 + 1] += eps;
            qm[v * 3 + 1] -= eps;
            let fd = (energy.evaluate(&qp).energy - energy.evaluate(&qm).energy) / (2.0 * eps);
            let ana = eval0.residual_grad[v * 3 + 1];
            assert!(
                (fd - ana).abs() < 1e-3 * fd.abs().max(1.0),
                "EE IPC barrier gradient mismatch at v={v}: fd={fd} ana={ana}"
            );
        }

        // 2. Scissoring displacement (upper triangle moving down by -0.05 across lower edge)
        //    must be clamped strictly before contact (alpha < 0.30).
        let mut dq = vec![0.0; vstate.q.len()];
        for v in 3..6 {
            dq[v * 3 + 1] = -0.05;
        }
        let alpha = energy.max_feasible_step(&vstate.q, &dq);
        assert!(
            alpha > 0.0 && alpha < 0.30,
            "EE CCD must halt crossing edges strictly prior to intersection, got alpha={alpha}"
        );
    }

    #[test]
    fn flat_spatial_hash_detects_large_triangle_without_cell_span_truncation() {
        // One huge triangle spanning 4.0m with small d_hat = 0.02 (200x d_hat) + point near far corner.
        let pos = vec![
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [0.0, 0.0, 4.0],
            [1.8, 0.01, 1.8],
            [2.0, 0.01, 1.8],
            [1.8, 0.01, 2.0],
        ];
        let tris = vec![[0, 1, 2], [3, 4, 5]];
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 0.0;
        spec.bending_stiffness = 0.0;
        spec.gravity = [0.0; 3];
        let state = spec.initial_state();
        let cfg = IpcConfig {
            d_hat: 0.02,
            kappa: 100.0,
            enable_self_collision: true,
            ccd_eta: 0.8,
            ..IpcConfig::default()
        };
        let (vstate, energy) =
            build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), vec![], cfg).unwrap();
        let eval = energy.evaluate(&vstate.q);
        assert!(
            eval.energy > 0.0,
            "FlatSpatialHash must detect vertex above large triangle without min(8) truncation"
        );
    }

    #[test]
    fn planar_dat_filter_eliminates_global_ccd_stalling_and_keeps_zero_penetration() {
        let obs = vec![IpcObstacle::Plane {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        }];
        let inv_mass = vec![1.0; 6];
        let filter = PlanarDatFilter::new(Vec::new(), obs, &inv_mass, PlanarDatConfig::default());
        // Vertex 0 is 4 mm above floor; Vertex 1 is 1.0 m above floor. Both propose dy = -0.5.
        let q = vec![0.0, 0.004, 0.0, 0.5, 1.0, 0.0];
        let mut dq = vec![0.12, -0.5, 0.0, 0.0, -0.5, 0.0];

        let report = filter.filter_with_report(&q, &mut dq);
        assert!(report.active_planes >= 1);
        assert!(report.projected_constraints >= 1);
        assert!(
            report.ccd_alpha > 0.99,
            "Planar-DAT must eliminate global CCD step stalling: alpha={}",
            report.ccd_alpha
        );
        let y0_next = q[1] + report.ccd_alpha * dq[1];
        let x0_next = q[0] + report.ccd_alpha * dq[0];
        let y1_next = q[4] + report.ccd_alpha * dq[4];
        assert!(
            y0_next > 0.0,
            "contacting vertex penetrated floor: {y0_next}"
        );
        assert!(
            (x0_next - 0.12).abs() < 1e-6,
            "tangential slide must be preserved: {x0_next}"
        );
        assert!(
            (y1_next - 0.5).abs() < 1e-6,
            "free vertex must take full un-stalled step: {y1_next}"
        );
    }

    #[test]
    fn planar_dat_guarded_driver_keeps_zero_penetration_under_extreme_stiffness_and_adversarial_steps(
    ) {
        use kerf_oracle::{
            GuardedVariationalDriver, OracleBackendKind, OracleDescriptor, VariationalStepInput,
            VariationalStepSlot,
        };
        use std::sync::Arc;

        struct AdversarialSlamSlot;
        impl VariationalStepSlot for AdversarialSlamSlot {
            fn descriptor(&self) -> OracleDescriptor {
                OracleDescriptor {
                    id: "test.adversarial.slam".into(),
                    name: "AdversarialSlam".into(),
                    kind: OracleBackendKind::LocalModel,
                    deterministic: true,
                    version: "0.1.0".into(),
                }
            }
            fn propose_delta(
                &self,
                input: &VariationalStepInput<'_>,
                dq_out: &mut [f32],
            ) -> OracleResult<()> {
                // Deliberately tries to slam every free vertex straight down by -0.5 m.
                for i in 0..dq_out.len() / 3 {
                    if input.inv_mass[i * 3] > 0.0 {
                        dq_out[i * 3] = -1e-4 * input.grad[i * 3];
                        dq_out[i * 3 + 1] = -0.5;
                        dq_out[i * 3 + 2] = -1e-4 * input.grad[i * 3 + 2];
                    }
                }
                Ok(())
            }
        }

        // Two stacked horizontal cloth triangles above floor y = 0 with extreme 10,000x stretch stiffness.
        let pos = vec![
            [0.0, 0.03, 0.0],
            [0.4, 0.03, 0.0],
            [0.0, 0.03, 0.4],
            [0.0, 0.06, 0.0],
            [0.4, 0.06, 0.0],
            [0.0, 0.06, 0.4],
        ];
        let tris = vec![[0, 1, 2], [3, 4, 5]];
        let mut spec = SurfaceMeshSpec::try_new(pos, tris.clone(), DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 1.0e4;
        spec.bending_stiffness = 0.0;
        spec.gravity = [0.0, -9.81, 0.0];
        let state = spec.initial_state();
        let obs = vec![IpcObstacle::Plane {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        }];
        let ipc_cfg = IpcConfig {
            d_hat: 0.02,
            kappa: 250.0,
            enable_self_collision: true,
            ccd_eta: 0.85,
            ..IpcConfig::default()
        };
        let (vstate, energy) =
            build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), obs.clone(), ipc_cfg)
                .unwrap();
        let filter = Arc::new(PlanarDatFilter::new(
            tris,
            obs,
            &vstate.inv_mass,
            PlanarDatConfig::default(),
        ));
        let driver = GuardedVariationalDriver::with_default_fallback(
            Arc::new(AdversarialSlamSlot),
            Some(filter),
        );
        let outcome = driver
            .minimize(
                &vstate,
                &energy,
                &OptimizeConfig::default(),
                &OracleContext::default(),
            )
            .unwrap();
        assert!(outcome.final_energy <= outcome.initial_energy + 1e-9);
        // Zero floor penetrations and upper sheet stays strictly above lower sheet!
        for v in 0..6 {
            let y = outcome.q[v * 3 + 1];
            assert!(y > 0.0, "vertex {v} penetrated floor: y={y}");
        }
        let lower_max_y = outcome.q[1].max(outcome.q[4]).max(outcome.q[7]);
        let upper_min_y = outcome.q[10].min(outcome.q[13]).min(outcome.q[16]);
        assert!(
            upper_min_y > lower_max_y,
            "stacked cloth layers interpenetrated: lower_max={lower_max_y}, upper_min={upper_min_y}"
        );
    }

    #[test]
    fn ipc_diagonal_hessian_captures_vt_and_ee_self_collision_curvature() {
        // Two closely stacked non-adjacent triangles separated by y = 0.012 (< d_hat = 0.04):
        // triangle 1 has a vertex directly over triangle 0's interior (active VT) AND skew
        // crossing edges (active EE).
        let pos = vec![
            [-0.25, 0.0, -0.25],
            [0.25, 0.0, -0.25],
            [0.0, 0.0, 0.30],
            [0.0, 0.012, -0.05],
            [0.22, 0.012, 0.15],
            [-0.22, 0.012, 0.15],
        ];
        let tris = vec![[0, 1, 2], [3, 4, 5]];
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 10.0;
        spec.bending_stiffness = 0.0;
        spec.gravity = [0.0; 3];
        let state = spec.initial_state();
        let cfg = IpcConfig {
            d_hat: 0.04,
            kappa: 500.0,
            enable_self_collision: true,
            ccd_eta: 0.8,
            ..IpcConfig::default()
        };
        let (vstate, energy) =
            build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), vec![], cfg).unwrap();

        let h_base = energy.base.diagonal_hessian();
        let h_ipc = energy
            .diagonal_hessian(&vstate.q)
            .expect("IpcSurfaceEnergy must return diagonal_hessian");
        assert_eq!(h_ipc.len(), vstate.q.len());
        assert!(h_ipc.iter().all(|v| v.is_finite() && *v >= 0.0));

        // Along contact normal (Y axis), projected SPD barrier diagonal matches exact d^2E/dy^2!
        let eps = 1e-6;
        let e0 = energy.evaluate(&vstate.q).energy;
        let mut captured_any = false;
        for v in 0..6 {
            let idx = v * 3 + 1;
            let mut qp = vstate.q.clone();
            let mut qm = vstate.q.clone();
            qp[idx] += eps;
            qm[idx] -= eps;
            let fd_d2 = (energy.evaluate(&qp).energy - 2.0 * e0 + energy.evaluate(&qm).energy)
                / (eps * eps);
            assert!(
                h_ipc[idx] > h_base[idx] + 1.0,
                "vertex {v} must capture positive VT/EE barrier curvature: ipc={} base={}",
                h_ipc[idx],
                h_base[idx]
            );
            let rel_err = (h_ipc[idx] - fd_d2).abs() / fd_d2.abs().max(1.0);
            assert!(
                rel_err < 2e-2,
                "vertex {v} Y-axis diagonal Hessian mismatch: ana={} fd={fd_d2} rel={rel_err}",
                h_ipc[idx]
            );
            captured_any = true;
        }
        assert!(captured_any);
    }

    #[test]
    fn planar_dat_ipc_zero_penetration_under_geode_preconditioned_lbfgs() {
        use kerf_oracle::{
            build_geode_capsule, CapsuleGeodeSlot, GeodeHyper, GuardedVariationalDriver,
            VariationalDriverMode,
        };
        use std::sync::Arc;

        let pos = vec![
            [0.0, 0.025, 0.0],
            [0.4, 0.025, 0.0],
            [0.0, 0.025, 0.4],
            [0.0, 0.055, 0.0],
            [0.4, 0.055, 0.0],
            [0.0, 0.055, 0.4],
        ];
        let tris = vec![[0, 1, 2], [3, 4, 5]];
        let mut spec = SurfaceMeshSpec::try_new(pos, tris.clone(), DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 5.0e3;
        spec.bending_stiffness = 0.0;
        spec.gravity = [0.0, -9.81, 0.0];
        let state = spec.initial_state();
        let obs = vec![IpcObstacle::Plane {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        }];
        let ipc_cfg = IpcConfig {
            d_hat: 0.02,
            kappa: 300.0,
            enable_self_collision: true,
            ccd_eta: 0.85,
            ..IpcConfig::default()
        };
        let (vstate, energy) =
            build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), obs.clone(), ipc_cfg)
                .unwrap();
        let filter = Arc::new(PlanarDatFilter::new(
            tris,
            obs,
            &vstate.inv_mass,
            PlanarDatConfig::default(),
        ));
        let cap = build_geode_capsule("kerf.ipc.plbfgs", GeodeHyper::nano(), true, 31).unwrap();
        let slot = Arc::new(CapsuleGeodeSlot::new(Arc::new(cap)).unwrap());
        let driver = GuardedVariationalDriver::with_default_fallback(slot, Some(filter));
        assert!(matches!(
            driver.mode(),
            VariationalDriverMode::PreconditionedLbfgs { .. }
        ));

        let outcome = driver
            .minimize(
                &vstate,
                &energy,
                &OptimizeConfig {
                    max_iters: 24,
                    grad_tol: 1e-6,
                    require_monotone_descent: true,
                },
                &OracleContext::default(),
            )
            .unwrap();
        assert!(outcome.final_energy <= outcome.initial_energy + 1e-9);
        for v in 0..6 {
            let y = outcome.q[v * 3 + 1];
            assert!(
                y > 0.0,
                "vertex {v} penetrated floor under GEODE PreconditionedLbfgs: y={y}"
            );
        }
        let lower_max_y = outcome.q[1].max(outcome.q[4]).max(outcome.q[7]);
        let upper_min_y = outcome.q[10].min(outcome.q[13]).min(outcome.q[16]);
        assert!(
            upper_min_y > lower_max_y,
            "stacked cloth layers interpenetrated under GEODE PreconditionedLbfgs: lower={lower_max_y}, upper={upper_min_y}"
        );
    }

    #[test]
    fn ipc_mollified_coulomb_friction_matches_fd_and_decelerates_sliding_cloth() {
        let pos = vec![[0.0, 0.008, 0.0], [0.3, 0.008, 0.0], [0.0, 0.008, 0.3]];
        let tris = vec![[0, 1, 2]];
        let mut spec = SurfaceMeshSpec::try_new(pos, tris, DEFAULT_STEP_FLICKS).unwrap();
        spec.stretch_stiffness = 50.0;
        spec.bending_stiffness = 0.0;
        spec.gravity = [0.0, -9.81, 0.0];
        let mut state = spec.initial_state();
        for v in &mut state.velocities {
            *v = [1.5, 0.0, 0.0];
        }
        let obs = vec![IpcObstacle::Plane {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        }];
        let cfg_fric = IpcConfig {
            d_hat: 0.02,
            kappa: 400.0,
            enable_self_collision: false,
            ccd_eta: 0.85,
            friction_mu: 0.6,
            friction_eps_v: 1e-3,
        };
        let (vstate, energy) =
            build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), obs.clone(), cfg_fric)
                .unwrap();
        // Verify smooth C^2 friction gradient against central finite differences at displaced q.
        let mut q_test = vstate.q.clone();
        for i in 0..3 {
            q_test[i * 3] += 0.0025;
        }
        let ev = energy.evaluate(&q_test);
        let eps = 1e-6;
        for idx in [0usize, 2, 3, 6] {
            let (mut qp, mut qm) = (q_test.clone(), q_test.clone());
            qp[idx] += eps;
            qm[idx] -= eps;
            let fd = (energy.evaluate(&qp).energy - energy.evaluate(&qm).energy) / (2.0 * eps);
            let ana = ev.residual_grad[idx];
            assert!(
                (fd - ana).abs() < 1e-4 * fd.abs().max(1.0),
                "IPC friction gradient mismatch at idx={idx}: fd={fd} ana={ana}"
            );
        }
        // Friction must decelerate horizontal sliding strictly more than frictionless IPC.
        let opt = kerf_oracle::LbfgsPhysicsOptimizer::default();
        let opt_cfg = OptimizeConfig {
            max_iters: 32,
            grad_tol: 1e-6,
            require_monotone_descent: true,
        };
        let (s_fric, _) = step_surface_ipc(
            &spec,
            &state,
            spec.dt_seconds(),
            &obs,
            cfg_fric,
            &opt,
            &opt_cfg,
            &OracleContext::default(),
        )
        .unwrap();
        let cfg_zero = IpcConfig {
            friction_mu: 0.0,
            ..cfg_fric
        };
        let (s_free, _) = step_surface_ipc(
            &spec,
            &state,
            spec.dt_seconds(),
            &obs,
            cfg_zero,
            &opt,
            &opt_cfg,
            &OracleContext::default(),
        )
        .unwrap();
        let vx_fric = s_fric.velocities.iter().map(|v| v[0]).sum::<f64>() / 3.0;
        let vx_free = s_free.velocities.iter().map(|v| v[0]).sum::<f64>() / 3.0;
        assert!(
            vx_fric < vx_free - 1e-2,
            "IPC Coulomb friction must decelerate sliding cloth: vx_fric={vx_fric}, vx_free={vx_free}"
        );
    }
}
