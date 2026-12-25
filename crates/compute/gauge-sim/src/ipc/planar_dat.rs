//! Planar-DAT (Planar Distance-Aware Trust-Region) non-penetration filter implementing
//! [`crate::accel::GeometricFilter`].
//!
//! Eliminates global CCD step-size stalling on multi-layer colliding cloth/soft bodies across
//! extreme stiffness ratios ($10^0 \to 10^6\times$) by:
//! 1. Extracting linear separating half-space planes for all active rigid obstacle and deformable
//!    Vertex–Triangle (VT) + Edge–Edge (EE) proximity pairs within `activation_dist`,
//! 2. Projecting candidate displacements `dq` via mass-weighted Dual Projected Gauss–Seidel so
//!    contacting vertices slide tangentially instead of blocking the entire mesh, and
//! 3. Applying an exact Conservative Advancement CCD safety clamp $\alpha \in (0, 1]$ so every
//!    filtered step is strictly intersection-free regardless of how `dq` was proposed.

use crate::accel::GeometricFilter;
use gauge_geom::bvh::try_unit3;

use super::{
    ccd_point_plane, ccd_point_sphere, ccd_point_triangle_ca, closest_point_on_triangle,
    closest_points_segment_segment, dot3, len3, mul3, sub3, IpcObstacle, SelfPairs,
};

/// Tuning parameters for [`PlanarDatFilter`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarDatConfig {
    /// Proximity activation distance $\hat{d} > 0$ for building separating planes.
    pub activation_dist: f64,
    /// Minimum retained gap fraction $\eta_{\text{gap}} \in (0.05, 0.5)$ of current distance $d_0$
    /// so separating planes preserve strictly positive separation ($d > 0$).
    pub gap_retention: f64,
    /// Number of mass-weighted Projected Gauss–Seidel half-space projection sweeps.
    pub projection_iters: usize,
    /// Enable deformable VT + EE self-collision separating planes & CCD.
    pub enable_self_collision: bool,
    /// Conservative Advancement CCD safety factor $\eta \in (0.1, 0.95]$.
    pub ccd_eta: f64,
}

impl Default for PlanarDatConfig {
    fn default() -> Self {
        Self {
            activation_dist: 0.025,
            gap_retention: 0.15,
            projection_iters: 8,
            enable_self_collision: true,
            ccd_eta: 0.85,
        }
    }
}

/// Diagnostic summary returned by [`PlanarDatFilter::filter_with_report`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlanarDatReport {
    /// Number of active separating half-space constraints projected.
    pub active_planes: usize,
    /// Number of constraints that required nonzero projection correction.
    pub projected_constraints: usize,
    /// Final CCD safety step fraction $\alpha \in [0, 1]$ returned after projection.
    pub ccd_alpha: f64,
}

/// Linear separating half-space constraint:
/// $\sum_{k=0}^{\text{count}-1} \text{coeff}_k \, (n \cdot dq_{v_k}) + \text{slack} \ge 0$.
#[derive(Clone, Copy)]
struct SeparatingPlane {
    verts: [usize; 4],
    coeffs: [f64; 4],
    count: usize,
    normal: [f64; 3],
    slack: f64,
    inv_denom: f64,
}

/// Per-iteration geometric feasibility filter combining Planar-DAT half-space projection with
/// exact Conservative Advancement CCD, ready for [`crate::accel::PreconditionedVariationalDriver`].
#[derive(Clone, Debug)]
pub struct PlanarDatFilter {
    pairs: SelfPairs,
    obstacles: Vec<IpcObstacle>,
    inv_mass_vert: Vec<f64>,
    cfg: PlanarDatConfig,
}

impl PlanarDatFilter {
    /// Construct a [`PlanarDatFilter`] for a triangle mesh, rigid obstacles, and per-DOF
    /// `inv_mass` (`len == 3 * num_vertices`).
    pub fn new(
        triangles: Vec<[u32; 3]>,
        obstacles: Vec<IpcObstacle>,
        inv_mass_dof: &[f64],
        cfg: PlanarDatConfig,
    ) -> Self {
        let nv = inv_mass_dof.len() / 3;
        let inv_mass_vert: Vec<f64> = (0..nv).map(|v| inv_mass_dof[v * 3].max(0.0)).collect();
        Self {
            pairs: SelfPairs::new(triangles, cfg.activation_dist.max(1e-5)),
            obstacles,
            inv_mass_vert,
            cfg,
        }
    }

    #[inline]
    fn pos_at(q: &[f64], v: usize) -> [f64; 3] {
        [q[v * 3], q[v * 3 + 1], q[v * 3 + 2]]
    }

    fn make_plane(
        &self,
        verts: [usize; 4],
        coeffs: [f64; 4],
        count: usize,
        normal: [f64; 3],
        dist: f64,
    ) -> Option<SeparatingPlane> {
        let mut denom = 0.0;
        for k in 0..count {
            let w = self.inv_mass_vert.get(verts[k]).copied().unwrap_or(0.0);
            denom += w * coeffs[k] * coeffs[k];
        }
        if !(denom > 1e-18 && dist.is_finite()) {
            return None;
        }
        let gap_ret = self.cfg.gap_retention.clamp(0.05, 0.5);
        let slack = (1.0 - gap_ret) * dist.max(0.0);
        Some(SeparatingPlane {
            verts,
            coeffs,
            count,
            normal,
            slack,
            inv_denom: 1.0 / denom,
        })
    }

    /// Filter `dq` in-place via Planar-DAT separating-plane projection + exact CCD clamp and
    /// return full diagnostics.
    pub fn filter_with_report(&self, q: &[f64], dq: &mut [f64]) -> PlanarDatReport {
        let nv = q.len() / 3;
        if dq.len() != q.len() || nv == 0 {
            return PlanarDatReport {
                active_planes: 0,
                projected_constraints: 0,
                ccd_alpha: 1.0,
            };
        }
        let d_act = self.cfg.activation_dist.max(1e-5);
        let mut planes: Vec<SeparatingPlane> = Vec::new();

        // 1. Rigid obstacle separating half-spaces (include swept approach candidates).
        for v in 0..nv {
            if self.inv_mass_vert.get(v).copied().unwrap_or(0.0) <= 0.0 {
                continue;
            }
            let p = Self::pos_at(q, v);
            let dp = Self::pos_at(dq, v);
            let step_pad = len3(dp);
            let query_dist = d_act + step_pad;
            for obs in &self.obstacles {
                match *obs {
                    IpcObstacle::Plane { point, normal } => {
                        let Some(n) = try_unit3(normal) else {
                            continue;
                        };
                        let d = dot3(sub3(p, point), n);
                        if d < query_dist
                            && let Some(pl) =
                                self.make_plane([v, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], 1, n, d)
                        {
                            planes.push(pl);
                        }
                    }
                    IpcObstacle::Sphere { center, radius } => {
                        let diff = sub3(p, center);
                        let d = len3(diff) - radius;
                        if d < query_dist
                            && let Some(n) = try_unit3(diff)
                            && let Some(pl) =
                                self.make_plane([v, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], 1, n, d)
                        {
                            planes.push(pl);
                        }
                    }
                    IpcObstacle::Triangle { a, b, c } => {
                        let (closest, _) = closest_point_on_triangle(p, a, b, c);
                        let diff = sub3(p, closest);
                        let d = len3(diff);
                        if d < query_dist
                            && let Some(n) = try_unit3(diff)
                            && let Some(pl) =
                                self.make_plane([v, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], 1, n, d)
                        {
                            planes.push(pl);
                        }
                    }
                }
            }
        }

        // 2. Deformable VT + EE separating half-spaces over swept broadphase candidates.
        let (vt_cands, ee_cands) = if self.cfg.enable_self_collision {
            self.pairs.near(q, Some(dq))
        } else {
            Default::default()
        };
        for &(v, ti) in &vt_cands {
            let [i0, i1, i2] = self.pairs.triangles[ti];
            let p = Self::pos_at(q, v);
            let a = Self::pos_at(q, i0 as usize);
            let b = Self::pos_at(q, i1 as usize);
            let c = Self::pos_at(q, i2 as usize);
            let (closest, bary) = closest_point_on_triangle(p, a, b, c);
            let diff = sub3(p, closest);
            let d = len3(diff);
            let rel_step = len3(Self::pos_at(dq, v))
                + len3(Self::pos_at(dq, i0 as usize))
                    .max(len3(Self::pos_at(dq, i1 as usize)))
                    .max(len3(Self::pos_at(dq, i2 as usize)));
            if d < d_act + rel_step
                && let Some(n) = try_unit3(diff)
                && let Some(pl) = self.make_plane(
                    [v, i0 as usize, i1 as usize, i2 as usize],
                    [1.0, -bary[0], -bary[1], -bary[2]],
                    4,
                    n,
                    d,
                )
            {
                planes.push(pl);
            }
        }
        for &(ei, ej) in &ee_cands {
            let [a0, a1] = self.pairs.edges[ei];
            let [b0, b1] = self.pairs.edges[ej];
            let (pa, pb, s, t) = closest_points_segment_segment(
                Self::pos_at(q, a0 as usize),
                Self::pos_at(q, a1 as usize),
                Self::pos_at(q, b0 as usize),
                Self::pos_at(q, b1 as usize),
            );
            let diff = sub3(pa, pb);
            let d = len3(diff);
            let rel_step = len3(Self::pos_at(dq, a0 as usize))
                .max(len3(Self::pos_at(dq, a1 as usize)))
                + len3(Self::pos_at(dq, b0 as usize)).max(len3(Self::pos_at(dq, b1 as usize)));
            if d < d_act + rel_step
                && let Some(n) = try_unit3(diff)
                && let Some(pl) = self.make_plane(
                    [a0 as usize, a1 as usize, b0 as usize, b1 as usize],
                    [1.0 - s, s, -(1.0 - t), -t],
                    4,
                    n,
                    d,
                )
            {
                planes.push(pl);
            }
        }

        // 3. Mass-weighted Dual Projected Gauss–Seidel onto the intersection of half-spaces.
        let mut projected_constraints = 0usize;
        let iters = self.cfg.projection_iters.max(1);
        for _ in 0..iters {
            let mut max_viol = 0.0f64;
            for pl in &planes {
                let mut val = pl.slack;
                for k in 0..pl.count {
                    let v = pl.verts[k];
                    val += pl.coeffs[k] * dot3(Self::pos_at(dq, v), pl.normal);
                }
                if val < 0.0 {
                    let viol = -val;
                    max_viol = max_viol.max(viol);
                    projected_constraints += 1;
                    let lam = viol * pl.inv_denom;
                    for k in 0..pl.count {
                        let v = pl.verts[k];
                        let w = self.inv_mass_vert[v];
                        if w > 0.0 {
                            let step = mul3(pl.normal, lam * w * pl.coeffs[k]);
                            dq[v * 3] += step[0];
                            dq[v * 3 + 1] += step[1];
                            dq[v * 3 + 2] += step[2];
                        }
                    }
                }
            }
            if max_viol <= 1e-10 {
                break;
            }
        }

        // 4. Final exact Conservative Advancement CCD guard on the projected displacement.
        let eta = self.cfg.ccd_eta.clamp(0.1, 0.98);
        let mut alpha = 1.0f64;
        for v in 0..nv {
            if self.inv_mass_vert.get(v).copied().unwrap_or(0.0) <= 0.0 {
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
            }
        }
        if self.cfg.enable_self_collision && alpha > 0.0 {
            alpha = self.pairs.feasible_step(q, dq, eta, alpha);
        }

        PlanarDatReport {
            active_planes: planes.len(),
            projected_constraints,
            ccd_alpha: alpha.clamp(0.0, 1.0),
        }
    }

    /// Project `vec` (secant displacement `s_k` or gradient difference `y_k`) orthogonally onto
    /// the Euclidean tangent manifold $\bigcap_{p \in \mathcal{A}(q)} \ker(J_p)$ of tight active
    /// contact planes at `q` using bilateral Kaczmarz sweeps over free vertices.
    ///
    /// Using free-vertex indicator weights ensures the limit projector satisfies
    /// $\Pi_{\mathcal{T}}^\top = \Pi_{\mathcal{T}} = \Pi_{\mathcal{T}}^2$ in the Euclidean inner
    /// product used by P-LBFGS, removing normal contact reaction jumps from `y_k` while preserving
    /// tangential curvature positivity $\tilde{s}_k^\top \tilde{y}_k > 0$.
    pub fn project_active_tangent(&self, q: &[f64], vec: &mut [f64]) {
        let nv = q.len() / 3;
        if vec.len() != q.len() || nv == 0 {
            return;
        }
        let d_act = self.cfg.activation_dist.max(1e-5);
        let gap_ret = self.cfg.gap_retention.clamp(0.05, 0.5);
        let d_tight = (1.5 * gap_ret * d_act).max(1e-4).min(d_act);
        let mut planes: Vec<SeparatingPlane> = Vec::new();
        let make_eucl_plane = |verts: [usize; 4],
                               coeffs: [f64; 4],
                               count: usize,
                               normal: [f64; 3]|
         -> Option<SeparatingPlane> {
            let mut denom = 0.0;
            for k in 0..count {
                if self.inv_mass_vert.get(verts[k]).copied().unwrap_or(0.0) > 0.0 {
                    denom += coeffs[k] * coeffs[k];
                }
            }
            (denom > 1e-18).then_some(SeparatingPlane {
                verts,
                coeffs,
                count,
                normal,
                slack: 0.0,
                inv_denom: 1.0 / denom,
            })
        };

        for v in 0..nv {
            if self.inv_mass_vert.get(v).copied().unwrap_or(0.0) <= 0.0 {
                continue;
            }
            let p = Self::pos_at(q, v);
            for obs in &self.obstacles {
                match *obs {
                    IpcObstacle::Plane { point, normal } => {
                        if let Some(n) = try_unit3(normal)
                            && dot3(sub3(p, point), n) <= d_tight
                            && let Some(pl) =
                                make_eucl_plane([v, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], 1, n)
                        {
                            planes.push(pl);
                        }
                    }
                    IpcObstacle::Sphere { center, radius } => {
                        let diff = sub3(p, center);
                        if len3(diff) - radius <= d_tight
                            && let Some(n) = try_unit3(diff)
                            && let Some(pl) =
                                make_eucl_plane([v, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], 1, n)
                        {
                            planes.push(pl);
                        }
                    }
                    IpcObstacle::Triangle { a, b, c } => {
                        let (closest, _) = closest_point_on_triangle(p, a, b, c);
                        let diff = sub3(p, closest);
                        if len3(diff) <= d_tight
                            && let Some(n) = try_unit3(diff)
                            && let Some(pl) =
                                make_eucl_plane([v, 0, 0, 0], [1.0, 0.0, 0.0, 0.0], 1, n)
                        {
                            planes.push(pl);
                        }
                    }
                }
            }
        }

        if self.cfg.enable_self_collision {
            let (vt_cands, ee_cands) = self.pairs.near(q, None);
            for &(v, ti) in &vt_cands {
                let [i0, i1, i2] = self.pairs.triangles[ti];
                let p = Self::pos_at(q, v);
                let (closest, bary) = closest_point_on_triangle(
                    p,
                    Self::pos_at(q, i0 as usize),
                    Self::pos_at(q, i1 as usize),
                    Self::pos_at(q, i2 as usize),
                );
                let diff = sub3(p, closest);
                if len3(diff) <= d_tight
                    && let Some(n) = try_unit3(diff)
                    && let Some(pl) = make_eucl_plane(
                        [v, i0 as usize, i1 as usize, i2 as usize],
                        [1.0, -bary[0], -bary[1], -bary[2]],
                        4,
                        n,
                    )
                {
                    planes.push(pl);
                }
            }
            for &(ei, ej) in &ee_cands {
                let [a0, a1] = self.pairs.edges[ei];
                let [b0, b1] = self.pairs.edges[ej];
                let (pa, pb, s, t) = closest_points_segment_segment(
                    Self::pos_at(q, a0 as usize),
                    Self::pos_at(q, a1 as usize),
                    Self::pos_at(q, b0 as usize),
                    Self::pos_at(q, b1 as usize),
                );
                let diff = sub3(pa, pb);
                if len3(diff) <= d_tight
                    && let Some(n) = try_unit3(diff)
                    && let Some(pl) = make_eucl_plane(
                        [a0 as usize, a1 as usize, b0 as usize, b1 as usize],
                        [1.0 - s, s, -(1.0 - t), -t],
                        4,
                        n,
                    )
                {
                    planes.push(pl);
                }
            }
        }

        if planes.is_empty() {
            return;
        }
        let iters = self.cfg.projection_iters.max(1);
        for _ in 0..iters {
            let mut max_abs = 0.0f64;
            for pl in &planes {
                let mut val = 0.0;
                for k in 0..pl.count {
                    let v = pl.verts[k];
                    if self.inv_mass_vert.get(v).copied().unwrap_or(0.0) > 0.0 {
                        val += pl.coeffs[k] * dot3(Self::pos_at(vec, v), pl.normal);
                    }
                }
                let av = val.abs();
                if av > 1e-12 {
                    max_abs = max_abs.max(av);
                    let lam = -val * pl.inv_denom;
                    for k in 0..pl.count {
                        let v = pl.verts[k];
                        if self.inv_mass_vert.get(v).copied().unwrap_or(0.0) > 0.0 {
                            let step = mul3(pl.normal, lam * pl.coeffs[k]);
                            vec[v * 3] += step[0];
                            vec[v * 3 + 1] += step[1];
                            vec[v * 3 + 2] += step[2];
                        }
                    }
                }
            }
            if max_abs <= 1e-10 {
                break;
            }
        }
    }
}

impl GeometricFilter for PlanarDatFilter {
    fn filter_step(&self, q: &[f64], dq: &mut [f64]) -> f64 {
        self.filter_with_report(q, dq).ccd_alpha
    }

    fn project_tangent(&self, q: &[f64], vec: &mut [f64]) {
        self.project_active_tangent(q, vec);
    }
}

/// Build a [`crate::accel::PreconditionedVariationalDriver`] for a [`crate::surface::SurfaceMeshSpec`]
/// with optional [`PlanarDatFilter`] (consistent across `coupling`, `cache`, and `backend`).
pub fn build_surface_ipc_driver(
    spec: &crate::surface::SurfaceMeshSpec,
    obs: &[IpcObstacle],
    accel: std::sync::Arc<dyn crate::accel::PhysicsAccelerator>,
    fallback: std::sync::Arc<dyn crate::accel::PhysicsOptimizer>,
    use_planar_dat: bool,
) -> crate::accel::PreconditionedVariationalDriver {
    let filter: Option<std::sync::Arc<dyn GeometricFilter>> = use_planar_dat.then(|| {
        let masses = spec.operator().mass();
        let mut inv_mass = Vec::with_capacity(masses.len() * 3);
        for (i, &a) in masses.iter().enumerate() {
            let im = if spec.pinned.get(i).copied().unwrap_or(false) {
                0.0
            } else {
                1.0 / (spec.area_density * a).max(1e-9)
            };
            inv_mass.extend_from_slice(&[im, im, im]);
        }
        std::sync::Arc::new(PlanarDatFilter::new(
            spec.triangles().to_vec(),
            obs.to_vec(),
            &inv_mass,
            PlanarDatConfig::default(),
        )) as std::sync::Arc<dyn GeometricFilter>
    });
    crate::accel::PreconditionedVariationalDriver::new(accel, filter, fallback)
}

/// Build a [`crate::accel::PreconditionedVariationalDriver`] from a [`crate::accel::PhysicsAccelerator`]
/// when active (returns `None` for pure `ZeroModel`).
pub fn build_surface_ipc_driver_with_accelerator(
    spec: &crate::surface::SurfaceMeshSpec,
    obs: &[IpcObstacle],
    accel: &std::sync::Arc<dyn crate::accel::PhysicsAccelerator>,
    use_planar_dat: bool,
) -> Option<crate::accel::PreconditionedVariationalDriver> {
    if !accel.is_active() {
        return None;
    }
    let fb: std::sync::Arc<dyn crate::accel::PhysicsOptimizer> =
        std::sync::Arc::new(crate::accel::LbfgsPhysicsOptimizer::default());
    Some(build_surface_ipc_driver(
        spec,
        obs,
        std::sync::Arc::clone(accel),
        fb,
        use_planar_dat,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_active_tangent_is_symmetric_idempotent_and_eliminates_normal_reactions() {
        // Two triangles: triangle 0 lies on y = 0, vertex 3 hovers tightly above triangle 0
        // and above a y = 0 floor obstacle (vertex 0 is pinned).
        let tris = vec![[0, 1, 2], [3, 4, 5]];
        let q = vec![
            0.0, 0.0, 0.0, // v0 (pinned)
            1.0, 0.0, 0.0, // v1
            0.0, 0.0, 1.0, // v2
            0.25, 0.002, 0.25, // v3 (tight above tri 0 and floor y = 0)
            1.25, 0.5, 0.25, // v4 (far)
            0.25, 0.5, 1.25, // v5 (far)
        ];
        // Heterogeneous masses to verify Euclidean-orthogonal projection symmetry.
        let inv_mass = vec![
            0.0, 0.0, 0.0, // v0 pinned
            1.0, 1.0, 1.0, // v1
            0.25, 0.25, 0.25, // v2
            2.0, 2.0, 2.0, // v3
            1.0, 1.0, 1.0, // v4
            1.0, 1.0, 1.0, // v5
        ];
        let obs = vec![IpcObstacle::Plane {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        }];
        let filter = PlanarDatFilter::new(tris, obs, &inv_mass, PlanarDatConfig::default());

        let mut u = vec![
            5.0, -3.0, 2.0, // pinned v0 (must stay untouched by filter, caller zeroes pinned)
            0.4, -0.8, 0.3, // v1
            -0.2, 0.6, 0.5, // v2
            1.2, -2.5, -0.7, // v3
            0.1, -0.4, 0.2, // v4
            -0.3, 0.2, -0.1, // v5
        ];
        let v = vec![
            0.0, 0.0, 0.0, // v0
            -0.5, 1.1, 0.2, // v1
            0.7, -0.4, -0.3, // v2
            -0.8, 1.7, 0.9, // v3
            0.3, 0.2, -0.5, // v4
            0.4, -0.6, 0.1, // v5
        ];
        u[0] = 0.0;
        u[1] = 0.0;
        u[2] = 0.0;

        let mut pu = u.clone();
        let mut pv = v.clone();
        filter.project_tangent(&q, &mut pu);
        filter.project_tangent(&q, &mut pv);

        // 1. Pinned vertex unchanged and normal component at v3 eliminated while tangential x/z preserved.
        assert_eq!(&pu[0..3], &[0.0, 0.0, 0.0]);
        assert!(pu[3 * 3 + 1].abs() < 1e-8, "v3 normal leaked: {}", pu[10]);
        assert!((pu[3 * 3] - u[3 * 3]).abs() < 1e-12);
        assert!((pu[3 * 3 + 2] - u[3 * 3 + 2]).abs() < 1e-12);

        // 2. Idempotence: Pi^2 u == Pi u.
        let mut ppu = pu.clone();
        filter.project_tangent(&q, &mut ppu);
        let idem_err: f64 = pu
            .iter()
            .zip(&ppu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            idem_err < 1e-8,
            "project_tangent not idempotent: {idem_err:.3e}"
        );

        // 3. Exact Euclidean symmetry: <u, Pi v> == <Pi u, v> (required for P-LBFGS secant SPD).
        let u_pv: f64 = u.iter().zip(&pv).map(|(a, b)| a * b).sum();
        let pu_v: f64 = pu.iter().zip(&v).map(|(a, b)| a * b).sum();
        let sym_err = (u_pv - pu_v).abs() / u_pv.abs().max(pu_v.abs()).max(1e-12);
        assert!(
            sym_err < 1e-7,
            "project_tangent not Euclidean-symmetric: {sym_err:.3e} ({u_pv} vs {pu_v})"
        );
    }
}
