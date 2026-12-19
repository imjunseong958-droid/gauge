//! 3D Volumetric Stable Neo-Hookean Tetrahedral Finite Element Method (FEM) solver
//! (Smith et al., SIGGRAPH 2018) with exact analytical gradients, IPC obstacle barriers + CCD,
//! two-way [`crate::coupling::DynamicSolid`] coupling, and GEODE 2.0 6-DOF SA-AMG integration.
//!
//! Uses the inversion-safe Stable Neo-Hookean strain energy density
//! $$\Psi(F) = \frac{\mu}{2}(\|F\|_F^2 - 3) - \mu(\det F - 1) + \frac{\lambda}{2}(\det F - 1)^2,$$
//! whose first Piola–Kirchhoff stress $P(F) = \mu F + (\lambda(\det F - 1) - \mu)\,\operatorname{cof}(F)$
//! is strictly $SO(3)$-invariant, vanishes identically at rest ($F = R$), requires no $\ln(\det F)$
//! singularity, and recovers gracefully from inverted elements.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::accel::{
    EnergyEvaluation, GraphTopologyOwned, GraphTopologyRef, LbfgsPhysicsOptimizer, OptimizeConfig,
    OptimizeOutcome, PhysicsAccelerator, PhysicsCouplingKind, PhysicsOptimizer,
    PreconditionedVariationalDriver, SimSolveError, SimSolveResult, SolveContext,
    SolverBackendKind, VariationalEnergy, VariationalState,
};
use kerf_geom::bvh::try_unit3;
use kerf_geom::geo::{GeoError, GeoTable};
use kerf_model::Time;

use crate::coupling::{project_coulomb_velocity, DynamicSolid, SolidReaction};
use crate::ipc::{
    ccd_point_plane, ccd_point_sphere, ccd_point_triangle_ca, closest_point_on_triangle,
    ipc_barrier, IpcConfig, IpcObstacle,
};
use crate::surface::{SurfacePin, MIN_SURFACE_COMPLIANCE};

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

#[inline]
fn add3(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn mul3(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot3(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross3(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn len3(a: V3) -> f64 {
    dot3(a, a).sqrt()
}

/// Determinant and inverse of a 3×3 matrix stored as 3 column vectors `[c0, c1, c2]`.
fn inv3_cols(cols: [V3; 3]) -> Option<(f64, M3)> {
    let cof0 = cross3(cols[1], cols[2]);
    let cof1 = cross3(cols[2], cols[0]);
    let cof2 = cross3(cols[0], cols[1]);
    let det = dot3(cols[0], cof0);
    if !det.is_finite() || det.abs() <= 1e-18 {
        return None;
    }
    let inv_d = 1.0 / det;
    // Rows of A^{-1} are cof_k / det.
    Some((
        det,
        [mul3(cof0, inv_d), mul3(cof1, inv_d), mul3(cof2, inv_d)],
    ))
}

/// Precomputed rest geometry for one tetrahedral element.
#[derive(Clone, Copy, Debug)]
struct TetElem {
    v: [usize; 4],
    /// $D_m^{-1}$ stored row-major (`dm_inv[r][c]`).
    dm_inv: M3,
    rest_vol: f64,
}

/// Specification of a 3D volumetric Stable Neo-Hookean tetrahedral FEM body.
#[derive(Clone, Debug)]
pub struct TetMeshSpec {
    rest_positions: Vec<V3>,
    tets: Vec<[u32; 4]>,
    elems: Vec<TetElem>,
    nodal_vol: Vec<f64>,
    pub density: f64,
    pub youngs_modulus: f64,
    pub poisson_ratio: f64,
    pub linear_damping: f64,
    pub gravity: V3,
    pub step_flicks: i64,
    pub pinned: Vec<bool>,
    pub pins: Vec<SurfacePin>,
}

/// Dynamic state of a [`TetMeshSpec`] at discrete tick `step`.
#[derive(Clone, Debug, PartialEq)]
pub struct TetState {
    pub time: Time,
    pub step: u64,
    pub positions: Vec<V3>,
    pub velocities: Vec<V3>,
}

impl TetMeshSpec {
    /// Construct a validated [`TetMeshSpec`], automatically orienting inverted rest tets to
    /// positive volume and computing per-vertex lumped volumes.
    pub fn try_new(
        rest_positions: Vec<V3>,
        mut tets: Vec<[u32; 4]>,
        step_flicks: i64,
    ) -> SimSolveResult<Self> {
        let n = rest_positions.len();
        if n < 4 || tets.is_empty() || step_flicks <= 0 {
            return Err(SimSolveError::InvalidInput(
                "TetMeshSpec requires >= 4 vertices, >= 1 tet, and step_flicks > 0".to_owned(),
            ));
        }
        if !rest_positions.iter().flatten().all(|v| v.is_finite()) {
            return Err(SimSolveError::InvalidInput(
                "TetMeshSpec rest_positions contains non-finite values".to_owned(),
            ));
        }
        let mut elems = Vec::with_capacity(tets.len());
        let mut nodal_vol = vec![0.0f64; n];
        for tet in &mut tets {
            let mut v = [
                tet[0] as usize,
                tet[1] as usize,
                tet[2] as usize,
                tet[3] as usize,
            ];
            if v.iter().any(|&i| i >= n) {
                return Err(SimSolveError::InvalidInput(
                    "TetMeshSpec tet vertex index out of range".to_owned(),
                ));
            }
            let e1 = sub3(rest_positions[v[1]], rest_positions[v[0]]);
            let e2 = sub3(rest_positions[v[2]], rest_positions[v[0]]);
            let e3 = sub3(rest_positions[v[3]], rest_positions[v[0]]);
            let det0 = dot3(e1, cross3(e2, e3));
            if det0 < 0.0 {
                tet.swap(2, 3);
                v.swap(2, 3);
            }
            let e1 = sub3(rest_positions[v[1]], rest_positions[v[0]]);
            let e2 = sub3(rest_positions[v[2]], rest_positions[v[0]]);
            let e3 = sub3(rest_positions[v[3]], rest_positions[v[0]]);
            let Some((det, dm_inv)) = inv3_cols([e1, e2, e3]) else {
                return Err(SimSolveError::InvalidInput(
                    "TetMeshSpec contains degenerate zero-volume tetrahedron".to_owned(),
                ));
            };
            let rest_vol = det.abs() / 6.0;
            for &vi in &v {
                nodal_vol[vi] += 0.25 * rest_vol;
            }
            elems.push(TetElem {
                v,
                dm_inv,
                rest_vol,
            });
        }
        Ok(Self {
            rest_positions,
            tets,
            elems,
            nodal_vol,
            density: 1_000.0,
            youngs_modulus: 5.0e4,
            poisson_ratio: 0.35,
            linear_damping: 0.15,
            gravity: [0.0, -9.81, 0.0],
            step_flicks,
            pinned: vec![false; n],
            pins: Vec::new(),
        })
    }

    /// Build a conformal 5-tet-per-cell volumetric box mesh (`dims = [nx, ny, nz]` hex cells)
    /// with alternating parity so shared quad diagonals match across every interior face.
    pub fn box_grid(
        dims: [usize; 3],
        size: V3,
        origin: V3,
        step_flicks: i64,
    ) -> SimSolveResult<Self> {
        let [nx, ny, nz] = dims;
        if nx == 0 || ny == 0 || nz == 0 || size.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(SimSolveError::InvalidInput(
                "TetMeshSpec::box_grid requires positive dims and size".to_owned(),
            ));
        }
        let mut pts = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        for k in 0..=nz {
            let z = origin[2] + size[2] * (k as f64 / nz as f64);
            for j in 0..=ny {
                let y = origin[1] + size[1] * (j as f64 / ny as f64);
                for i in 0..=nx {
                    let x = origin[0] + size[0] * (i as f64 / nx as f64);
                    pts.push([x, y, z]);
                }
            }
        }
        let vid =
            |i: usize, j: usize, k: usize| -> u32 { ((k * (ny + 1) + j) * (nx + 1) + i) as u32 };
        let mut tets = Vec::with_capacity(nx * ny * nz * 5);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c000 = vid(i, j, k);
                    let c100 = vid(i + 1, j, k);
                    let c010 = vid(i, j + 1, k);
                    let c110 = vid(i + 1, j + 1, k);
                    let c001 = vid(i, j, k + 1);
                    let c101 = vid(i + 1, j, k + 1);
                    let c011 = vid(i, j + 1, k + 1);
                    let c111 = vid(i + 1, j + 1, k + 1);
                    if ((i + j + k) & 1) == 0 {
                        tets.extend_from_slice(&[
                            [c000, c100, c110, c101],
                            [c000, c110, c010, c011],
                            [c000, c001, c101, c011],
                            [c111, c110, c101, c011],
                            [c000, c110, c101, c011],
                        ]);
                    } else {
                        tets.extend_from_slice(&[
                            [c100, c110, c010, c111],
                            [c000, c100, c010, c001],
                            [c100, c101, c001, c111],
                            [c010, c011, c111, c001],
                            [c100, c010, c001, c111],
                        ]);
                    }
                }
            }
        }
        Self::try_new(pts, tets, step_flicks)
    }

    pub fn rest_positions(&self) -> &[V3] {
        &self.rest_positions
    }
    pub fn tets(&self) -> &[[u32; 4]] {
        &self.tets
    }
    pub fn nodal_volumes(&self) -> &[f64] {
        &self.nodal_vol
    }
    pub fn dt_seconds(&self) -> f64 {
        Time::from_flicks(self.step_flicks).seconds()
    }
    pub fn initial_state(&self) -> TetState {
        TetState {
            time: Time::ZERO,
            step: 0,
            positions: self.rest_positions.clone(),
            velocities: vec![[0.0; 3]; self.rest_positions.len()],
        }
    }

    pub fn lame_params(&self) -> (f64, f64) {
        let e = self.youngs_modulus.max(1.0);
        let nu = self.poisson_ratio.clamp(0.0, 0.48);
        let mu = e / (2.0 * (1.0 + nu));
        let lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        (mu, lambda)
    }

    /// Extract outward-oriented boundary triangles (faces owned by exactly one tetrahedron).
    pub fn boundary_triangles(&self) -> Vec<[u32; 3]> {
        let mut counts: HashMap<[u32; 3], (usize, [u32; 3])> = HashMap::new();
        for &[a, b, c, d] in &self.tets {
            // Outward winding for positive-volume tet (a, b, c, d):
            for face in [[a, c, b], [a, b, d], [b, c, d], [c, a, d]] {
                let mut key = face;
                key.sort_unstable();
                counts
                    .entry(key)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, face));
            }
        }
        let mut out: Vec<[u32; 3]> = counts
            .into_values()
            .filter_map(|(cnt, f)| (cnt == 1).then_some(f))
            .collect();
        out.sort_unstable();
        out
    }

    /// Export the deformed boundary surface mesh as a [`GeoTable`].
    pub fn to_geo_table(&self, state: &TetState) -> Result<GeoTable, GeoError> {
        let mut geo = GeoTable::new();
        for &p in &state.positions {
            geo.add_point(p)?;
        }
        for [a, b, c] in self.boundary_triangles() {
            geo.add_polygon(&[a, b, c])?;
        }
        geo.compute_normals()?;
        Ok(geo)
    }

    pub fn validate(&self) -> SimSolveResult<()> {
        if !(self.density.is_finite() && self.density > 0.0) {
            return Err(SimSolveError::InvalidInput(
                "TetMeshSpec density must be > 0".to_owned(),
            ));
        }
        if !(self.youngs_modulus.is_finite() && self.youngs_modulus >= 0.0) {
            return Err(SimSolveError::InvalidInput(
                "TetMeshSpec youngs_modulus must be >= 0".to_owned(),
            ));
        }
        if !(self.poisson_ratio.is_finite() && (0.0..0.495).contains(&self.poisson_ratio)) {
            return Err(SimSolveError::InvalidInput(
                "TetMeshSpec poisson_ratio must be in [0, 0.495)".to_owned(),
            ));
        }
        if self.pinned.len() != self.rest_positions.len() {
            return Err(SimSolveError::InvalidInput(
                "TetMeshSpec pinned len mismatch".to_owned(),
            ));
        }
        Ok(())
    }
}

/// 3D Stable Neo-Hookean incremental potential implementing [`VariationalEnergy`] with optional
/// IPC rigid-obstacle barriers + CCD and 3D tetrahedral graph topology for GEODE 6-DOF SA-AMG.
#[derive(Clone, Debug)]
pub struct TetVariationalEnergy {
    elems: Vec<TetElem>,
    q_tilde: Vec<f64>,
    mass: Vec<f64>,
    free: Vec<bool>,
    inv_h2: f64,
    mu: f64,
    lambda: f64,
    pins: Vec<SurfacePin>,
    obstacles: Vec<IpcObstacle>,
    ipc_cfg: Option<IpcConfig>,
    topology: GraphTopologyOwned,
    diag_elastic: Vec<f64>,
}

impl TetVariationalEnergy {
    pub fn build(
        spec: &TetMeshSpec,
        state: &TetState,
        dt: f64,
        obstacles: Vec<IpcObstacle>,
        ipc_cfg: Option<IpcConfig>,
    ) -> SimSolveResult<(VariationalState, Self)> {
        spec.validate()?;
        if let Some(ref cfg) = ipc_cfg {
            cfg.validate()?;
        }
        let n = spec.rest_positions.len();
        if state.positions.len() != n
            || state.velocities.len() != n
            || !(dt.is_finite() && dt > 0.0)
        {
            return Err(SimSolveError::InvalidInput(
                "invalid TetState or dt".to_owned(),
            ));
        }
        let inv_h2 = 1.0 / (dt * dt);
        let damp = (-spec.linear_damping.max(0.0) * dt).exp();
        let (mu, lambda) = spec.lame_params();

        let mut q = Vec::with_capacity(n * 3);
        let mut q_tilde = Vec::with_capacity(n * 3);
        let mut inv_mass = Vec::with_capacity(n * 3);
        let mut mass = Vec::with_capacity(n);
        let mut free = Vec::with_capacity(n);
        let start_at_xn = ipc_cfg.is_some() && !obstacles.is_empty();

        for i in 0..n {
            let is_free = !spec.pinned[i] && spec.nodal_vol[i] > 0.0;
            let m = if is_free {
                spec.density * spec.nodal_vol[i]
            } else {
                0.0
            };
            let inv_m = if is_free && m > 0.0 { 1.0 / m } else { 0.0 };
            mass.push(m);
            free.push(is_free && m > 0.0);
            let p = state.positions[i];
            let v = state.velocities[i];
            for a in 0..3 {
                let pred = if is_free {
                    p[a] + (v[a] + spec.gravity[a] * dt) * damp * dt
                } else {
                    p[a]
                };
                q_tilde.push(pred);
                q.push(if start_at_xn { p[a] } else { pred });
                inv_mass.push(inv_m);
            }
        }

        // Assemble 3D tet edge graph topology & SPD elastic diagonal estimate.
        let mut rows: Vec<BTreeMap<u32, (f32, f32)>> = vec![BTreeMap::new(); n];
        let mut diag_elastic = vec![0.0f64; n];
        let k_mod = mu + lambda;
        for el in &spec.elems {
            let mut g_norms = [0.0f64; 4];
            let mut g0 = [0.0f64; 3];
            for row in 0..3 {
                let g = el.dm_inv[row];
                g_norms[row + 1] = dot3(g, g);
                for c in 0..3 {
                    g0[c] -= g[c];
                }
            }
            g_norms[0] = dot3(g0, g0);
            for local in 0..4 {
                diag_elastic[el.v[local]] += el.rest_vol * k_mod * g_norms[local];
            }
            let k_tet = (el.rest_vol * k_mod / 6.0) as f32;
            for a in 0..4 {
                for b in (a + 1)..4 {
                    let (u, v) = (el.v[a], el.v[b]);
                    let rl =
                        len3(sub3(spec.rest_positions[v], spec.rest_positions[u])).max(1e-5) as f32;
                    let ke = k_tet / (rl * rl);
                    for (s, d) in [(u, v as u32), (v, u as u32)] {
                        rows[s]
                            .entry(d)
                            .and_modify(|e| e.0 += ke)
                            .or_insert((ke, rl));
                    }
                }
            }
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col_idx = Vec::new();
        let mut edge_rest_len = Vec::new();
        let mut edge_stiffness = Vec::new();
        let mut edge_kind = Vec::new();
        row_ptr.push(0);
        for row in rows {
            for (v, (k, rl)) in row {
                col_idx.push(v);
                edge_stiffness.push(k);
                edge_rest_len.push(rl);
                edge_kind.push(PhysicsCouplingKind::Elastic.as_u8());
            }
            row_ptr.push(col_idx.len() as u32);
        }
        let topology = GraphTopologyOwned {
            row_ptr,
            col_idx,
            edge_rest_len,
            edge_stiffness,
            edge_kind,
            transverse_stiffness_ratio: 0.5,
        };

        let vstate = VariationalState {
            q,
            q_tilde: q_tilde.clone(),
            inv_mass,
            dt,
        };
        let energy = Self {
            elems: spec.elems.clone(),
            q_tilde,
            mass,
            free,
            inv_h2,
            mu,
            lambda,
            pins: spec.pins.clone(),
            obstacles,
            ipc_cfg,
            topology,
            diag_elastic,
        };
        Ok((vstate, energy))
    }

    #[inline]
    fn pos_at(q: &[f64], v: usize) -> V3 {
        [q[v * 3], q[v * 3 + 1], q[v * 3 + 2]]
    }
}

impl VariationalEnergy for TetVariationalEnergy {
    fn evaluate(&self, q: &[f64]) -> EnergyEvaluation {
        let n = self.mass.len();
        let d = n * 3;
        let reject = || EnergyEvaluation {
            energy: f64::INFINITY,
            residual_grad: vec![0.0; d],
        };
        if q.len() != d || !q.iter().all(|v| v.is_finite()) {
            return reject();
        }
        let mut energy = 0.0f64;
        let mut grad = vec![0.0f64; d];

        // 1. Inertial incremental potential.
        for i in 0..n {
            if !self.free[i] {
                continue;
            }
            let c = self.mass[i] * self.inv_h2;
            let b = i * 3;
            for a in 0..3 {
                let diff = q[b + a] - self.q_tilde[b + a];
                energy += 0.5 * c * diff * diff;
                grad[b + a] += c * diff;
            }
        }

        // 2. 3D Stable Neo-Hookean elastic potential & exact analytical gradient.
        if self.mu > 0.0 || self.lambda > 0.0 {
            let (mu, lam) = (self.mu, self.lambda);
            for el in &self.elems {
                let x0 = Self::pos_at(q, el.v[0]);
                let ds = [
                    sub3(Self::pos_at(q, el.v[1]), x0),
                    sub3(Self::pos_at(q, el.v[2]), x0),
                    sub3(Self::pos_at(q, el.v[3]), x0),
                ];
                let dm = el.dm_inv;
                // F columns: f_col = sum_k ds[k] * dm[k][col].
                let mut f = [[0.0f64; 3]; 3];
                for col in 0..3 {
                    for a in 0..3 {
                        f[col][a] =
                            ds[0][a] * dm[0][col] + ds[1][a] * dm[1][col] + ds[2][a] * dm[2][col];
                    }
                }
                let ic = dot3(f[0], f[0]) + dot3(f[1], f[1]) + dot3(f[2], f[2]);
                let cof = [cross3(f[1], f[2]), cross3(f[2], f[0]), cross3(f[0], f[1])];
                let j = dot3(f[0], cof[0]);
                let jm1 = j - 1.0;
                // Factored form keeps `(ic - 3.0) - 2*jm1` exact near rest before scaling by `mu`.
                energy +=
                    el.rest_vol * (0.5 * mu * ((ic - 3.0) - 2.0 * jm1) + 0.5 * lam * jm1 * jm1);

                let c_j = lam * jm1 - mu;
                let mut p = [[0.0f64; 3]; 3];
                for col in 0..3 {
                    for a in 0..3 {
                        p[col][a] = mu * f[col][a] + c_j * cof[col][a];
                    }
                }
                // Gradient wrt ds[k]: g_k = V * sum_col p[col] * dm[k][col].
                let mut g_sum = [0.0f64; 3];
                for k in 0..3 {
                    let mut gk = [0.0f64; 3];
                    for a in 0..3 {
                        gk[a] = el.rest_vol
                            * (p[0][a] * dm[k][0] + p[1][a] * dm[k][1] + p[2][a] * dm[k][2]);
                        g_sum[a] += gk[a];
                    }
                    let vi = el.v[k + 1];
                    if self.free[vi] {
                        let b = vi * 3;
                        for a in 0..3 {
                            grad[b + a] += gk[a];
                        }
                    }
                }
                let v0 = el.v[0];
                if self.free[v0] {
                    let b = v0 * 3;
                    for a in 0..3 {
                        grad[b + a] -= g_sum[a];
                    }
                }
            }
        }

        // 3. Soft pins.
        for pin in &self.pins {
            if pin.vertex < n && self.free[pin.vertex] {
                let k = 1.0 / pin.compliance.max(MIN_SURFACE_COMPLIANCE);
                let b = pin.vertex * 3;
                for a in 0..3 {
                    let diff = q[b + a] - pin.target[a];
                    energy += 0.5 * k * diff * diff;
                    grad[b + a] += k * diff;
                }
            }
        }

        // 4. Optional IPC obstacle barriers.
        if let Some(cfg) = self.ipc_cfg
            && !self.obstacles.is_empty()
        {
            for v in 0..n {
                let p = Self::pos_at(q, v);
                for obs in &self.obstacles {
                    let (dist, n_opt) = match *obs {
                        IpcObstacle::Plane { point, normal } => match try_unit3(normal) {
                            Some(nrm) => (dot3(sub3(p, point), nrm), Some(nrm)),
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
                    if dist < cfg.d_hat {
                        let (bv, db, _) = ipc_barrier(dist, cfg.d_hat);
                        if !bv.is_finite() {
                            return reject();
                        }
                        energy += cfg.kappa * bv;
                        if self.free[v]
                            && let Some(nrm) = n_opt
                        {
                            let b = v * 3;
                            for a in 0..3 {
                                grad[b + a] += cfg.kappa * db * nrm[a];
                            }
                        }
                    }
                }
            }
        }

        if !energy.is_finite() || !grad.iter().all(|g| g.is_finite()) {
            return reject();
        }
        EnergyEvaluation {
            energy,
            residual_grad: grad,
        }
    }

    fn max_feasible_step(&self, q: &[f64], dq: &[f64]) -> f64 {
        let Some(cfg) = self.ipc_cfg else {
            return 1.0;
        };
        if self.obstacles.is_empty() || dq.len() != q.len() {
            return 1.0;
        }
        let n = self.mass.len();
        let mut alpha = 1.0f64;
        for v in 0..n {
            if !self.free[v] {
                continue;
            }
            let p0 = Self::pos_at(q, v);
            let dp = Self::pos_at(dq, v);
            if dot3(dp, dp) <= 1e-24 {
                continue;
            }
            for obs in &self.obstacles {
                let a = match *obs {
                    IpcObstacle::Plane { point, normal } => try_unit3(normal)
                        .map_or(1.0, |nrm| ccd_point_plane(p0, dp, point, nrm, cfg.ccd_eta)),
                    IpcObstacle::Sphere { center, radius } => {
                        ccd_point_sphere(p0, dp, center, radius, cfg.ccd_eta)
                    }
                    IpcObstacle::Triangle { a, b, c } => ccd_point_triangle_ca(
                        p0,
                        dp,
                        a,
                        [0.0; 3],
                        b,
                        [0.0; 3],
                        c,
                        [0.0; 3],
                        cfg.ccd_eta,
                        alpha,
                    ),
                };
                alpha = alpha.min(a);
                if alpha <= 0.0 {
                    return 0.0;
                }
            }
        }
        alpha
    }

    fn graph_topology(&self) -> Option<GraphTopologyRef<'_>> {
        Some(self.topology.as_ref())
    }

    fn diagonal_hessian(&self, q: &[f64]) -> Option<Vec<f64>> {
        let n = self.mass.len();
        let mut out = vec![0.0f64; n * 3];
        let mut pin_d = vec![0.0f64; n];
        for pin in &self.pins {
            if pin.vertex < n && self.free[pin.vertex] {
                pin_d[pin.vertex] += 1.0 / pin.compliance.max(MIN_SURFACE_COMPLIANCE);
            }
        }
        for i in 0..n {
            if !self.free[i] {
                continue;
            }
            let h = self.mass[i] * self.inv_h2 + self.diag_elastic[i] + pin_d[i];
            out[i * 3] = h;
            out[i * 3 + 1] = h;
            out[i * 3 + 2] = h;
        }
        if let Some(cfg) = self.ipc_cfg
            && q.len() == n * 3
        {
            for v in 0..n {
                if !self.free[v] {
                    continue;
                }
                let p = Self::pos_at(q, v);
                for obs in &self.obstacles {
                    let (dist, n_opt) = match *obs {
                        IpcObstacle::Plane { point, normal } => match try_unit3(normal) {
                            Some(nrm) => (dot3(sub3(p, point), nrm), Some(nrm)),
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
                    if dist > 0.0
                        && dist < cfg.d_hat
                        && let Some(nrm) = n_opt
                    {
                        let (_, _, d2b) = ipc_barrier(dist, cfg.d_hat);
                        if d2b.is_finite() && d2b > 0.0 {
                            let kc = cfg.kappa * d2b;
                            for a in 0..3 {
                                out[v * 3 + a] += kc * nrm[a] * nrm[a];
                            }
                        }
                    }
                }
            }
        }
        Some(out)
    }
}

/// Advance a 3D volumetric [`TetMeshSpec`] by one tick using an explicit [`PhysicsOptimizer`].
pub fn step_tet_fem(
    spec: &TetMeshSpec,
    state: &mut TetState,
    dt: f64,
    ipc: Option<(&[IpcObstacle], IpcConfig)>,
    optimizer: &dyn PhysicsOptimizer,
    opt_cfg: &OptimizeConfig,
    ctx: &SolveContext,
) -> SimSolveResult<OptimizeOutcome> {
    let (obstacles, ipc_cfg) = match ipc {
        Some((obs, cfg)) => (obs.to_vec(), Some(cfg)),
        None => (Vec::new(), None),
    };
    let (vstate, energy) = TetVariationalEnergy::build(spec, state, dt, obstacles, ipc_cfg)?;
    let outcome = optimizer.minimize(&vstate, &energy, opt_cfg, ctx)?;
    let n = state.positions.len();
    let inv_dt = 1.0 / dt;
    for i in 0..n {
        if energy.free[i] {
            let p_old = state.positions[i];
            let p_new = [outcome.q[i * 3], outcome.q[i * 3 + 1], outcome.q[i * 3 + 2]];
            state.velocities[i] = mul3(sub3(p_new, p_old), inv_dt);
            state.positions[i] = p_new;
        } else {
            state.velocities[i] = [0.0; 3];
        }
    }
    state.step = state.step.saturating_add(1);
    state.time = Time::from_flicks(state.time.flicks().saturating_add(spec.step_flicks));
    Ok(outcome)
}

/// Advance a 3D volumetric [`TetMeshSpec`] through an optional [`PhysicsAccelerator`],
/// routing through Preconditioned L-BFGS when active and falling back to deterministic L-BFGS.
pub fn step_tet_fem_with_accelerator(
    spec: &TetMeshSpec,
    state: &mut TetState,
    dt: f64,
    obstacles: &[IpcObstacle],
    ipc_cfg: Option<IpcConfig>,
    accel: &Arc<dyn PhysicsAccelerator>,
    opt_cfg: &OptimizeConfig,
) -> SimSolveResult<(OptimizeOutcome, bool)> {
    let ctx = SolveContext::default();
    let lbfgs = Arc::new(LbfgsPhysicsOptimizer::default());
    let ipc = ipc_cfg.map(|cfg| (obstacles, cfg));
    if accel.is_active() {
        let driver = PreconditionedVariationalDriver::new(Arc::clone(accel), None, lbfgs);
        let outcome = step_tet_fem(spec, state, dt, ipc, &driver, opt_cfg, &ctx)?;
        let used_accel = outcome.source.kind != SolverBackendKind::ZeroModel;
        Ok((outcome, used_accel))
    } else {
        let outcome = step_tet_fem(spec, state, dt, ipc, lbfgs.as_ref(), opt_cfg, &ctx)?;
        Ok((outcome, false))
    }
}

/// Two-way couple a 3D volumetric [`TetState`] against moving [`DynamicSolid`]s over `dt`,
/// returning exact per-solid Newton 3rd-law reaction impulses (`len == solids.len()`).
pub fn couple_tet_with_solids(
    spec: &TetMeshSpec,
    state: &mut TetState,
    solids: &[DynamicSolid],
    dt: f64,
    contact_margin: f64,
) -> Vec<SolidReaction> {
    let mut reactions = vec![SolidReaction::default(); solids.len()];
    if solids.is_empty() || !(dt.is_finite() && dt > 0.0) {
        return reactions;
    }
    let inv_dt = 1.0 / dt;
    for (vi, pos) in state.positions.iter_mut().enumerate() {
        if spec.pinned.get(vi).copied().unwrap_or(false) {
            continue;
        }
        let m = (spec.density * spec.nodal_vol.get(vi).copied().unwrap_or(0.0)).max(1e-6);
        for (si, solid) in solids.iter().enumerate() {
            let sample = solid.query(*pos);
            let pen = contact_margin - sample.phi;
            if pen > 0.0 {
                let v_before = state.velocities[vi];
                let dp = mul3(sample.normal, pen);
                *pos = add3(*pos, dp);
                let v_rel = sub3(v_before, sample.surface_vel);
                let v_rel_proj = project_coulomb_velocity(v_rel, sample.normal, solid.friction);
                let v_after = add3(sample.surface_vel, v_rel_proj);
                let dv_total = add3(sub3(v_after, v_before), mul3(dp, inv_dt));
                state.velocities[vi] = v_after;
                let imp_on_solid = mul3(dv_total, -m);
                reactions[si].add_impulse_with_mass(*pos, solid.pose.trans, imp_on_solid, m);
            }
        }
    }
    reactions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{MeshStepProblem, SolverDescriptor, SpdOperator, VariationalStepMemory};
    use crate::world::DEFAULT_STEP_FLICKS;
    use kerf_geom::lie::Quat;

    struct DiagMeshSpd(Vec<f64>);
    impl SpdOperator for DiagMeshSpd {
        fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
            for (z, (&ri, &di)) in z_out.iter_mut().zip(r.iter().zip(&self.0)) {
                *z = ri * di;
            }
            Ok(())
        }
    }

    struct MockDiagAccel;
    impl PhysicsAccelerator for MockDiagAccel {
        fn descriptor(&self) -> SolverDescriptor {
            SolverDescriptor {
                id: "test.mock_diag_accel".into(),
                name: "MockDiagAccel".into(),
                kind: SolverBackendKind::EmbeddedAccelerator,
                deterministic: true,
                version: "0.1.0".into(),
            }
        }
        fn build_mesh_preconditioner(
            &self,
            problem: &MeshStepProblem<'_>,
            _memory: &mut VariationalStepMemory,
        ) -> Option<SimSolveResult<Box<dyn SpdOperator>>> {
            let inv_diag: Vec<f64> = if let Some(dh) = problem.diag_hessian {
                dh.iter()
                    .map(|&v| if v > 1e-6 { 1.0 / f64::from(v) } else { 1.0 })
                    .collect()
            } else {
                problem
                    .inv_mass
                    .iter()
                    .map(|&im| (f64::from(im) * f64::from(problem.dt * problem.dt)).max(1e-6))
                    .collect()
            };
            Some(Ok(Box::new(DiagMeshSpd(inv_diag))))
        }
    }

    #[test]
    fn stable_neohookean_tet_fem_is_so3_invariant_and_matches_fd_gradient() {
        let mut spec = TetMeshSpec::box_grid(
            [2, 2, 2],
            [0.4, 0.4, 0.4],
            [-0.2, 0.1, -0.2],
            DEFAULT_STEP_FLICKS,
        )
        .unwrap();
        spec.gravity = [0.0; 3];
        spec.youngs_modulus = 2.5e4;
        spec.poisson_ratio = 0.35;
        let state = spec.initial_state();
        let (vstate, energy) =
            TetVariationalEnergy::build(&spec, &state, spec.dt_seconds(), vec![], None).unwrap();

        let rot = Quat::from_axis_angle([0.3, 0.8, -0.5], 1.15);
        let mut q_rot = Vec::with_capacity(vstate.q.len());
        for &p in spec.rest_positions() {
            let pr = add3(rot.rotate_vec(p), [0.7, -0.3, 0.4]);
            q_rot.extend_from_slice(&pr);
        }
        let mut spec_no_inertia = spec.clone();
        spec_no_inertia.density = 1e-12;
        let state_rot = TetState {
            positions: q_rot.as_chunks::<3>().0.to_vec(),
            ..state.clone()
        };
        let (vs_r, en_r) =
            TetVariationalEnergy::build(&spec_no_inertia, &state_rot, 1.0, vec![], None).unwrap();
        let ev_r = en_r.evaluate(&vs_r.q);
        assert!(
            ev_r.energy < 1e-10,
            "rigid SO(3) rotation must store zero strain energy, got {}",
            ev_r.energy
        );

        let mut q_def = vstate.q.clone();
        for i in 0..spec.rest_positions().len() {
            let p = spec.rest_positions()[i];
            q_def[i * 3] = p[0] * 1.15 + 0.18 * p[1];
            q_def[i * 3 + 1] = p[1] * 0.82 - 0.10 * p[2];
            q_def[i * 3 + 2] = p[2] * 1.08 + 0.07 * p[0];
        }
        let ev = energy.evaluate(&q_def);
        let eps = 1e-6;
        for idx in (0..q_def.len()).step_by(7) {
            let (mut qp, mut qm) = (q_def.clone(), q_def.clone());
            qp[idx] += eps;
            qm[idx] -= eps;
            let fd = (energy.evaluate(&qp).energy - energy.evaluate(&qm).energy) / (2.0 * eps);
            let ana = ev.residual_grad[idx];
            assert!(
                (fd - ana).abs() < 1e-5 * fd.abs().max(1.0),
                "Tet FEM gradient mismatch at dof {idx}: fd={fd} ana={ana}"
            );
        }
    }

    #[test]
    fn tet_fem_bounces_on_ipc_floor_and_accepts_preconditioned_accelerator() {
        let mut spec = TetMeshSpec::box_grid(
            [2, 2, 2],
            [0.3, 0.3, 0.3],
            [-0.15, 0.05, -0.15],
            DEFAULT_STEP_FLICKS,
        )
        .unwrap();
        spec.youngs_modulus = 3.0e4;
        spec.poisson_ratio = 0.35;
        let mut state = spec.initial_state();
        let obs = vec![IpcObstacle::Plane {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        }];
        let ipc_cfg = Some(IpcConfig {
            d_hat: 0.02,
            kappa: 2.0e3,
            enable_self_collision: false,
            ccd_eta: 0.85,
            ..IpcConfig::default()
        });
        let accel: Arc<dyn PhysicsAccelerator> = Arc::new(MockDiagAccel);
        let opt_cfg = OptimizeConfig {
            max_iters: 24,
            grad_tol: 1e-4,
            require_monotone_descent: true,
        };
        let mut saw_accel = false;
        for _ in 0..8 {
            let (out, used) = step_tet_fem_with_accelerator(
                &spec,
                &mut state,
                spec.dt_seconds(),
                &obs,
                ipc_cfg,
                &accel,
                &opt_cfg,
            )
            .unwrap();
            assert!(out.final_energy <= out.initial_energy + 1e-9);
            saw_accel |= used;
            for p in &state.positions {
                assert!(p[1] > 0.0, "tet vertex penetrated IPC floor: y={}", p[1]);
            }
        }
        assert!(
            saw_accel,
            "Tet FEM must activate PhysicsAccelerator preconditioner when installed"
        );
        let geo = spec.to_geo_table(&state).unwrap();
        assert!(geo.prim_count() > 0 && geo.point_count() == state.positions.len());
    }
}
