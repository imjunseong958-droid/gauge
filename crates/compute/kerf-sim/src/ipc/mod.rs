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

mod planar_dat;

use kerf_geom::bvh::try_unit3;
use kerf_model::Time;
use kerf_oracle::{
    EnergyEvaluation, OptimizeConfig, OptimizeOutcome, OracleContext, OracleError, OracleResult,
    PhysicsOptimizer, VariationalEnergy, VariationalState,
};

use crate::surface::{
    build_surface_variational_problem, SurfaceMeshSpec, SurfaceState, SurfaceVariationalEnergy,
};

pub use planar_dat::{PlanarDatConfig, PlanarDatFilter, PlanarDatReport};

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
    reason = "moving edge-edge CCD takes start positions and displacements for all 4 endpoints plus eta"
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
) -> f64 {
    let v_max = len3(da0).max(len3(da1)) + len3(db0).max(len3(db1));
    if v_max <= 1e-12 {
        return 1.0;
    }
    let mut t = 0.0;
    let stop_dist = 1e-7;
    for _ in 0..32 {
        let qa0 = add3(a0, mul3(da0, t));
        let qa1 = add3(a1, mul3(da1, t));
        let qb0 = add3(b0, mul3(db0, t));
        let qb1 = add3(b1, mul3(db1, t));
        let (pa, pb, _, _) = closest_points_segment_segment(qa0, qa1, qb0, qb1);
        let d = len3(sub3(pa, pb));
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

/// Deterministic 64-bit spatial cell key packing signed 21-bit `(cx, cy, cz)` coordinates
/// without hash collisions across `[-1_048_576, 1_048_575]^3`.
#[inline]
fn pack_cell_key(cx: i32, cy: i32, cz: i32) -> u64 {
    const MASK: u64 = (1u64 << 21) - 1;
    let x = ((i64::from(cx) + (1i64 << 20)) as u64) & MASK;
    let y = ((i64::from(cy) + (1i64 << 20)) as u64) & MASK;
    let z = ((i64::from(cz) + (1i64 << 20)) as u64) & MASK;
    x | (y << 21) | (z << 42)
}

/// Flat cell-sorted broadphase grid storing contiguous `(cell_key, prim_idx)` pairs (eliminates
/// per-cell `HashMap<_, Vec<_>>` allocations and removes arbitrary cell-span truncation caps).
pub(super) struct FlatSpatialHash {
    inv_cell: f64,
    entries: Vec<(u64, u32)>,
}

impl FlatSpatialHash {
    pub(super) fn build(aabbs: &[([f64; 3], [f64; 3])], cell_size: f64) -> Self {
        let inv_cell = 1.0 / cell_size.max(1e-4);
        let mut entries = Vec::with_capacity(aabbs.len().saturating_mul(4));
        for (idx, &(lo, hi)) in aabbs.iter().enumerate() {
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
            for cz in c0[2]..=c1[2] {
                for cy in c0[1]..=c1[1] {
                    for cx in c0[0]..=c1[0] {
                        entries.push((pack_cell_key(cx, cy, cz), idx as u32));
                    }
                }
            }
        }
        entries.sort_unstable();
        Self { inv_cell, entries }
    }

    pub(super) fn query_aabb(&self, lo: [f64; 3], hi: [f64; 3], out: &mut Vec<usize>) {
        out.clear();
        let c0 = [
            (lo[0] * self.inv_cell).floor() as i32,
            (lo[1] * self.inv_cell).floor() as i32,
            (lo[2] * self.inv_cell).floor() as i32,
        ];
        let c1 = [
            (hi[0] * self.inv_cell).floor() as i32,
            (hi[1] * self.inv_cell).floor() as i32,
            (hi[2] * self.inv_cell).floor() as i32,
        ];
        for cz in c0[2]..=c1[2] {
            for cy in c0[1]..=c1[1] {
                for cx in c0[0]..=c1[0] {
                    let key = pack_cell_key(cx, cy, cz);
                    let start = self.entries.partition_point(|&(k, _)| k < key);
                    let mut i = start;
                    while i < self.entries.len() && self.entries[i].0 == key {
                        out.push(self.entries[i].1 as usize);
                        i += 1;
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }
}

pub(super) fn extract_unique_edges(triangles: &[[u32; 3]]) -> Vec<[u32; 2]> {
    let mut edges = Vec::with_capacity(triangles.len().saturating_mul(3));
    for &[i0, i1, i2] in triangles {
        for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
            if a != b {
                edges.push(if a < b { [a, b] } else { [b, a] });
            }
        }
    }
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// Variational incremental potential combining [`SurfaceVariationalEnergy`] with IPC rigid-obstacle
/// barriers and full deformable **Vertex–Triangle (VT) + Edge–Edge (EE)** self-collision barriers.
#[derive(Clone, Debug)]
pub struct IpcSurfaceEnergy {
    base: SurfaceVariationalEnergy,
    triangles: Vec<[u32; 3]>,
    edges: Vec<[u32; 2]>,
    obstacles: Vec<IpcObstacle>,
    cfg: IpcConfig,
    /// Optional fixed vertex mask (`true` = free, `false` = pinned/static).
    free: Vec<bool>,
    topology: kerf_oracle::GraphTopologyOwned,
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
        let edges = extract_unique_edges(&triangles);
        let h_diag = base.diagonal_hessian();
        let mean_stiff = if n > 0 {
            let sum: f64 = (0..n).map(|i| h_diag[i * 3]).sum();
            (sum / (n as f64 * 4.0)) as f32
        } else {
            1.0
        };
        let topology =
            kerf_oracle::GraphTopologyOwned::from_triangles(n, &triangles, &[], mean_stiff);
        Ok(Self {
            base,
            triangles,
            edges,
            obstacles,
            cfg,
            free,
            topology,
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

    fn adaptive_cell_size(&self, q: &[f64], dq: Option<&[f64]>, pad: f64) -> f64 {
        let mut max_span = pad * 2.0;
        let mut sum_edge = 0.0;
        let mut cnt = 0usize;
        for &[a, b] in self.edges.iter().take(256) {
            let pa = Self::pos_at(q, a as usize);
            let pb = Self::pos_at(q, b as usize);
            let el = len3(sub3(pb, pa));
            sum_edge += el;
            cnt += 1;
            if let Some(d) = dq {
                max_span = max_span.max(len3(Self::pos_at(d, a as usize)));
                max_span = max_span.max(len3(Self::pos_at(d, b as usize)));
            }
        }
        let mean_edge = if cnt > 0 {
            sum_edge / cnt as f64
        } else {
            pad * 2.0
        };
        // Keep average primitive span within ~2 cells so no arbitrary cell-span cap is ever needed.
        (pad * 2.0)
            .max(mean_edge * 1.5)
            .max(max_span * 0.5)
            .max(1e-3)
    }

    /// Flat cell-sorted broadphase collecting candidate `(vertex_idx, tri_idx)` VT self-collision
    /// pairs and `(edge_a, edge_b)` EE non-adjacent self-collision pairs with zero missed large
    /// primitives.
    fn self_collision_candidates(
        &self,
        q: &[f64],
        dq: Option<&[f64]>,
        pad: f64,
    ) -> SelfCollisionCandidates {
        let nv = q.len() / 3;
        if !self.cfg.enable_self_collision || self.triangles.is_empty() || nv == 0 {
            return SelfCollisionCandidates::default();
        }
        let cell_size = self.adaptive_cell_size(q, dq, pad);

        // 1. Triangle AABBs -> FlatSpatialHash -> VT candidates.
        let mut tri_aabbs = Vec::with_capacity(self.triangles.len());
        for &[i0, i1, i2] in &self.triangles {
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
            tri_aabbs.push((
                [lo[0] - pad, lo[1] - pad, lo[2] - pad],
                [hi[0] + pad, hi[1] + pad, hi[2] + pad],
            ));
        }
        let tri_hash = FlatSpatialHash::build(&tri_aabbs, cell_size);
        let mut vt_pairs = Vec::new();
        let mut hits = Vec::new();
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
            tri_hash.query_aabb(lo, hi, &mut hits);
            let vu = v as u32;
            for &ti in &hits {
                let [i0, i1, i2] = self.triangles[ti];
                if vu == i0 || vu == i1 || vu == i2 {
                    continue;
                }
                let (tlo, thi) = tri_aabbs[ti];
                if hi[0] >= tlo[0]
                    && lo[0] <= thi[0]
                    && hi[1] >= tlo[1]
                    && lo[1] <= thi[1]
                    && hi[2] >= tlo[2]
                    && lo[2] <= thi[2]
                {
                    vt_pairs.push((v, ti));
                }
            }
        }

        // 2. Edge AABBs -> FlatSpatialHash -> EE candidates (non-adjacent pairs with ei < ej).
        let mut edge_aabbs = Vec::with_capacity(self.edges.len());
        let half_pad = 0.5 * pad;
        for &[a, b] in &self.edges {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for idx in [a as usize, b as usize] {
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
            edge_aabbs.push((
                [lo[0] - half_pad, lo[1] - half_pad, lo[2] - half_pad],
                [hi[0] + half_pad, hi[1] + half_pad, hi[2] + half_pad],
            ));
        }
        let edge_hash = FlatSpatialHash::build(&edge_aabbs, cell_size);
        let mut ee_pairs = Vec::new();
        for (ei, &(elo, ehi)) in edge_aabbs.iter().enumerate() {
            let [a0, a1] = self.edges[ei];
            edge_hash.query_aabb(elo, ehi, &mut hits);
            for &ej in &hits {
                if ej <= ei {
                    continue;
                }
                let [b0, b1] = self.edges[ej];
                if a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1 {
                    continue;
                }
                let (blo, bhi) = edge_aabbs[ej];
                if ehi[0] >= blo[0]
                    && elo[0] <= bhi[0]
                    && ehi[1] >= blo[1]
                    && elo[1] <= bhi[1]
                    && ehi[2] >= blo[2]
                    && elo[2] <= bhi[2]
                {
                    ee_pairs.push((ei, ej));
                }
            }
        }
        SelfCollisionCandidates {
            vt: vt_pairs,
            ee: ee_pairs,
        }
    }
}

#[derive(Default)]
struct SelfCollisionCandidates {
    vt: Vec<(usize, usize)>,
    ee: Vec<(usize, usize)>,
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
        let cands = self.self_collision_candidates(q, None, d_hat);
        for (v, ti) in cands.vt {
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

        for (ei, ej) in cands.ee {
            let [a0, a1] = self.edges[ei];
            let [b0, b1] = self.edges[ej];
            let (pa, pb, s, t) = closest_points_segment_segment(
                Self::pos_at(q, a0 as usize),
                Self::pos_at(q, a1 as usize),
                Self::pos_at(q, b0 as usize),
                Self::pos_at(q, b1 as usize),
            );
            let diff = sub3(pa, pb);
            let d = len3(diff);
            if d < d_hat {
                let (bv, db, _) = ipc_barrier(d, d_hat);
                if !bv.is_finite() {
                    eval.energy = f64::INFINITY;
                    return eval;
                }
                eval.energy += kappa * bv;
                if let Some(n) = try_unit3(diff) {
                    let g = mul3(n, kappa * db);
                    self.add_grad(&mut eval.residual_grad, a0 as usize, mul3(g, 1.0 - s));
                    self.add_grad(&mut eval.residual_grad, a1 as usize, mul3(g, s));
                    self.add_grad(&mut eval.residual_grad, b0 as usize, mul3(g, -(1.0 - t)));
                    self.add_grad(&mut eval.residual_grad, b1 as usize, mul3(g, -t));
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

        // 2. Deformable VT + EE self-collision CCD.
        if self.cfg.enable_self_collision {
            let cands = self.self_collision_candidates(q, Some(dq), self.cfg.d_hat);
            for (v, ti) in cands.vt {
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
            for (ei, ej) in cands.ee {
                let [a0, a1] = self.edges[ei];
                let [b0, b1] = self.edges[ej];
                let a_ee = ccd_edge_edge_ca(
                    Self::pos_at(q, a0 as usize),
                    Self::pos_at(dq, a0 as usize),
                    Self::pos_at(q, a1 as usize),
                    Self::pos_at(dq, a1 as usize),
                    Self::pos_at(q, b0 as usize),
                    Self::pos_at(dq, b0 as usize),
                    Self::pos_at(q, b1 as usize),
                    Self::pos_at(dq, b1 as usize),
                    eta,
                );
                alpha = alpha.min(a_ee);
                if alpha <= 0.0 {
                    return 0.0;
                }
            }
        }

        alpha
    }

    fn graph_topology(&self) -> Option<kerf_oracle::GraphTopologyRef<'_>> {
        Some(self.topology.as_ref())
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
        };
        let (vstate, energy) =
            build_surface_ipc_problem(&spec, &state, spec.dt_seconds(), vec![], cfg).unwrap();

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
}
