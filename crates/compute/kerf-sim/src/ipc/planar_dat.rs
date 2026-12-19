//! Planar-DAT (Planar Distance-Aware Trust-Region) non-penetration filter implementing
//! [`kerf_oracle::GeometricFilter`].
//!
//! Eliminates global CCD step-size stalling on multi-layer colliding cloth/soft bodies across
//! extreme stiffness ratios ($10^0 \to 10^6\times$) by:
//! 1. Extracting linear separating half-space planes for all active rigid obstacle and deformable
//!    Vertex–Triangle (VT) + Edge–Edge (EE) proximity pairs within `activation_dist`,
//! 2. Projecting candidate displacements `dq` via mass-weighted Dual Projected Gauss–Seidel so
//!    contacting vertices slide tangentially instead of blocking the entire mesh, and
//! 3. Applying an exact Conservative Advancement CCD safety clamp $\alpha \in (0, 1]$ so every
//!    filtered step is strictly intersection-free regardless of how `dq` was proposed (analytical
//!    L-BFGS/Newton or learned GEODE).

use kerf_geom::bvh::try_unit3;
use kerf_oracle::GeometricFilter;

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
/// exact Conservative Advancement CCD, ready for [`kerf_oracle::GuardedVariationalDriver`].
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
}

impl GeometricFilter for PlanarDatFilter {
    fn filter_step(&self, q: &[f64], dq: &mut [f64]) -> f64 {
        self.filter_with_report(q, dq).ccd_alpha
    }
}

/// Build a [`kerf_oracle::GuardedVariationalDriver`] for a [`crate::surface::SurfaceMeshSpec`]
/// with optional [`PlanarDatFilter`] (consistent across `coupling`, `cache`, and `backend`).
pub fn build_surface_ipc_driver(
    spec: &crate::surface::SurfaceMeshSpec,
    obs: &[IpcObstacle],
    slot: std::sync::Arc<dyn kerf_oracle::VariationalStepSlot>,
    fallback: std::sync::Arc<dyn kerf_oracle::PhysicsOptimizer>,
    use_planar_dat: bool,
) -> kerf_oracle::GuardedVariationalDriver {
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
    kerf_oracle::GuardedVariationalDriver::new(slot, filter, fallback)
}

/// Build a [`kerf_oracle::GuardedVariationalDriver`] from an [`kerf_oracle::OracleRegistry`]
/// when a non-ZeroModel `variational_step` slot is installed (returns `None` in pure ZeroModel).
pub fn build_surface_ipc_driver_from_registry(
    spec: &crate::surface::SurfaceMeshSpec,
    obs: &[IpcObstacle],
    registry: &kerf_oracle::OracleRegistry,
    use_planar_dat: bool,
) -> Option<kerf_oracle::GuardedVariationalDriver> {
    let slot = registry
        .embedded
        .variational_step
        .as_ref()
        .filter(|s| s.descriptor().kind != kerf_oracle::OracleBackendKind::ZeroModel)?;
    let fb: std::sync::Arc<dyn kerf_oracle::PhysicsOptimizer> =
        if registry.physics.descriptor().kind == kerf_oracle::OracleBackendKind::ZeroModel {
            std::sync::Arc::clone(&registry.physics)
        } else {
            std::sync::Arc::new(kerf_oracle::LbfgsPhysicsOptimizer::default())
        };
    Some(build_surface_ipc_driver(
        spec,
        obs,
        std::sync::Arc::clone(slot),
        fb,
        use_planar_dat,
    ))
}
