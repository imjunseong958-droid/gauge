//! 3D Volumetric Stable Neo-Hookean Tetrahedral Finite Element Method (FEM) solver
//! (Smith et al., SIGGRAPH 2018) with exact analytical gradients, IPC obstacle barriers + CCD,
//! two-way [`crate::coupling::DynamicSolid`] coupling, and GEODE 0006 BNN-deflation integration.
//!
//! Uses the inversion-safe Stable Neo-Hookean strain energy density
//! $$\Psi(F) = \frac{\mu}{2}(\|F\|_F^2 - 3) - \mu(\det F - 1) + \frac{\lambda}{2}(\det F - 1)^2,$$
//! whose first Piola–Kirchhoff stress $P(F) = \mu F + (\lambda(\det F - 1) - \mu)\,\operatorname{cof}(F)$
//! is strictly $SO(3)$-invariant, vanishes identically at rest ($F = R$), requires no $\ln(\det F)$
//! singularity, and recovers gracefully from inverted elements.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::accel::{
    EnergyEvaluation, GraphTopologyOwned, GraphTopologyRef, OptimizeConfig, OptimizeOutcome,
    PhysicsAccelerator, PhysicsCouplingKind, PhysicsOptimizer, SimSolveError, SimSolveResult,
    SolveContext, SolverBackendKind, VariationalEnergy, VariationalState,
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
    let cof = [
        cross3(cols[1], cols[2]),
        cross3(cols[2], cols[0]),
        cross3(cols[0], cols[1]),
    ];
    let det = dot3(cols[0], cof[0]);
    (det.is_finite() && det.abs() > 1e-18).then(|| (det, cof.map(|c| mul3(c, 1.0 / det))))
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

fn emit_hex_5_tets(even_parity: bool, c: [u32; 8], tets: &mut Vec<[u32; 4]>) {
    let [c000, c100, c010, c110, c001, c101, c011, c111] = c;
    if even_parity {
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

fn point_inside_surface_mesh(p: V3, positions: &[V3], tris: &[[u32; 3]]) -> bool {
    // Slightly tilted +X ray avoids grazing axis-aligned box/grid edges and vertices.
    let dir = [1.0, 1.37e-4, 2.71e-4];
    let mut hits = 0usize;
    for &[i0, i1, i2] in tris {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            positions.get(i0 as usize),
            positions.get(i1 as usize),
            positions.get(i2 as usize),
        ) else {
            continue;
        };
        let e1 = sub3(v1, v0);
        let e2 = sub3(v2, v0);
        let h = cross3(dir, e2);
        let a = dot3(e1, h);
        if a.abs() <= 1e-14 {
            continue;
        }
        let f = 1.0 / a;
        let s = sub3(p, v0);
        let u = f * dot3(s, h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = cross3(s, e1);
        let v = f * dot3(dir, q);
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = f * dot3(e2, q);
        if t > 1e-9 {
            hits += 1;
        }
    }
    (hits & 1) == 1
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
        let (mut elems, mut nodal_vol) = (Vec::with_capacity(tets.len()), vec![0.0f64; n]);
        for tet in &mut tets {
            let mut v = tet.map(|i| i as usize);
            if v.iter().any(|&i| i >= n) {
                return Err(SimSolveError::InvalidInput(
                    "TetMeshSpec tet vertex index out of range".to_owned(),
                ));
            }
            let edges = |v: &[usize; 4]| {
                [1, 2, 3].map(|idx| sub3(rest_positions[v[idx]], rest_positions[v[0]]))
            };
            let [e1, e2, e3] = edges(&v);
            if dot3(e1, cross3(e2, e3)) < 0.0 {
                tet.swap(2, 3);
                v.swap(2, 3);
            }
            let Some((det, dm_inv)) = inv3_cols(edges(&v)) else {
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
                    pts.push([origin[0] + size[0] * (i as f64 / nx as f64), y, z]);
                }
            }
        }
        let vid = |i, j, k| ((k * (ny + 1) + j) * (nx + 1) + i) as u32;
        let mut tets = Vec::with_capacity(nx * ny * nz * 5);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let (c000, c100, c010, c110) = (
                        vid(i, j, k),
                        vid(i + 1, j, k),
                        vid(i, j + 1, k),
                        vid(i + 1, j + 1, k),
                    );
                    let (c001, c101, c011, c111) = (
                        vid(i, j, k + 1),
                        vid(i + 1, j, k + 1),
                        vid(i, j + 1, k + 1),
                        vid(i + 1, j + 1, k + 1),
                    );
                    emit_hex_5_tets(
                        ((i + j + k) & 1) == 0,
                        [c000, c100, c010, c110, c001, c101, c011, c111],
                        &mut tets,
                    );
                }
            }
        }
        Self::try_new(pts, tets, step_flicks)
    }

    /// Build a real 3D volumetric [`TetMeshSpec`] from a [`GeoTable`]:
    /// - If `geo` already contains explicit non-degenerate 4-vertex tetrahedral primitives,
    ///   constructs directly from those tetrahedra.
    /// - Otherwise builds a conformal 5-tet-per-cell volumetric mesh sculpted to the interior of
    ///   `geo`'s triangulated boundary (falling back to the full conformal AABB volume when the
    ///   input mesh is open).
    pub fn from_geo_table(geo: &GeoTable, step_flicks: i64) -> SimSolveResult<Self> {
        if geo.positions.len() < 4 || step_flicks <= 0 {
            return Err(SimSolveError::InvalidInput(
                "TetMeshSpec::from_geo_table requires >= 4 positions and step_flicks > 0"
                    .to_owned(),
            ));
        }
        if !geo.positions.iter().flatten().all(|v| v.is_finite()) {
            return Err(SimSolveError::InvalidInput(
                "TetMeshSpec::from_geo_table positions contain non-finite values".to_owned(),
            ));
        }

        // 1. Direct path for explicit tetrahedral primitives (all 4-vert prims with non-zero 3D vol).
        let prim_count = geo.prim_count();
        if prim_count > 0 {
            let mut explicit_tets = Vec::with_capacity(prim_count);
            let mut all_valid_tets = true;
            for p in 0..prim_count {
                let Some(verts) = geo.prim_points(p) else {
                    all_valid_tets = false;
                    break;
                };
                if verts.len() != 4 {
                    all_valid_tets = false;
                    break;
                }
                let idx = [
                    verts[0] as usize,
                    verts[1] as usize,
                    verts[2] as usize,
                    verts[3] as usize,
                ];
                if idx.iter().any(|&v| v >= geo.positions.len()) {
                    all_valid_tets = false;
                    break;
                }
                let e1 = sub3(geo.positions[idx[1]], geo.positions[idx[0]]);
                let e2 = sub3(geo.positions[idx[2]], geo.positions[idx[0]]);
                let e3 = sub3(geo.positions[idx[3]], geo.positions[idx[0]]);
                if dot3(e1, cross3(e2, e3)).abs() <= 1e-12 {
                    all_valid_tets = false;
                    break;
                }
                explicit_tets.push([verts[0], verts[1], verts[2], verts[3]]);
            }
            if all_valid_tets && !explicit_tets.is_empty() {
                return Self::try_new(geo.positions.clone(), explicit_tets, step_flicks);
            }
        }

        // 2. Conformal 5-tet-per-cell volumetric voxelization sculpted to surface interior.
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &p in &geo.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mut size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let max_ext = size[0].max(size[1]).max(size[2]).max(1e-3);
        let min_thick = (0.05 * max_ext).max(1e-3);
        for k in 0..3 {
            if size[k] < min_thick {
                let c = 0.5 * (lo[k] + hi[k]);
                lo[k] = c - 0.5 * min_thick;
                hi[k] = c + 0.5 * min_thick;
                size[k] = min_thick;
            }
        }
        let dims = [0, 1, 2].map(|k| ((size[k] / max_ext) * 4.0).round().clamp(2.0, 4.0) as usize);
        let [nx, ny, nz] = dims;
        let tris = geo.triangulate_point_indices();

        let mut active = vec![false; nx * ny * nz];
        let mut active_count = 0usize;
        if !tris.is_empty() {
            for k in 0..nz {
                let z = lo[2] + size[2] * ((k as f64 + 0.5) / nz as f64);
                for j in 0..ny {
                    let y = lo[1] + size[1] * ((j as f64 + 0.5) / ny as f64);
                    for i in 0..nx {
                        let x = lo[0] + size[0] * ((i as f64 + 0.5) / nx as f64);
                        if point_inside_surface_mesh([x, y, z], &geo.positions, &tris) {
                            active[(k * ny + j) * nx + i] = true;
                            active_count += 1;
                        }
                    }
                }
            }
        }
        if active_count == 0 {
            return Self::box_grid(dims, size, lo, step_flicks);
        }

        let grid_verts = (nx + 1) * (ny + 1) * (nz + 1);
        let mut remap = vec![u32::MAX; grid_verts];
        let mut pts = Vec::new();
        let mut tets = Vec::with_capacity(active_count * 5);
        let mut get_vert = |i: usize, j: usize, k: usize| -> u32 {
            let gid = (k * (ny + 1) + j) * (nx + 1) + i;
            if remap[gid] == u32::MAX {
                let id = pts.len() as u32;
                remap[gid] = id;
                pts.push([
                    lo[0] + size[0] * (i as f64 / nx as f64),
                    lo[1] + size[1] * (j as f64 / ny as f64),
                    lo[2] + size[2] * (k as f64 / nz as f64),
                ]);
            }
            remap[gid]
        };

        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    if !active[(k * ny + j) * nx + i] {
                        continue;
                    }
                    let corners = [
                        get_vert(i, j, k),
                        get_vert(i + 1, j, k),
                        get_vert(i, j + 1, k),
                        get_vert(i + 1, j + 1, k),
                        get_vert(i, j, k + 1),
                        get_vert(i + 1, j, k + 1),
                        get_vert(i, j + 1, k + 1),
                        get_vert(i + 1, j + 1, k + 1),
                    ];
                    emit_hex_5_tets(((i + j + k) & 1) == 0, corners, &mut tets);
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
            .filter_map(|(c, f)| (c == 1).then_some(f))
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
        for (ok, msg) in [
            (
                self.density.is_finite() && self.density > 0.0,
                "TetMeshSpec density must be > 0",
            ),
            (
                self.youngs_modulus.is_finite() && self.youngs_modulus >= 0.0,
                "TetMeshSpec youngs_modulus must be >= 0",
            ),
            (
                self.poisson_ratio.is_finite() && (0.0..0.495).contains(&self.poisson_ratio),
                "TetMeshSpec poisson_ratio must be in [0, 0.495)",
            ),
            (
                self.pinned.len() == self.rest_positions.len(),
                "TetMeshSpec pinned len mismatch",
            ),
        ] {
            if !ok {
                return Err(SimSolveError::InvalidInput(msg.to_owned()));
            }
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
            let m = if !spec.pinned[i] && spec.nodal_vol[i] > 0.0 {
                spec.density * spec.nodal_vol[i]
            } else {
                0.0
            };
            let is_free = m > 0.0;
            mass.push(m);
            free.push(is_free);
            let (p, v, inv_m) = (
                state.positions[i],
                state.velocities[i],
                if is_free { 1.0 / m } else { 0.0 },
            );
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
        let (mut rows, mut diag_elastic, k_mod) = (
            vec![BTreeMap::<u32, (f32, f32)>::new(); n],
            vec![0.0f64; n],
            mu + lambda,
        );
        for el in &spec.elems {
            let mut g0 = [0.0f64; 3];
            for row in 0..3 {
                diag_elastic[el.v[row + 1]] +=
                    el.rest_vol * k_mod * dot3(el.dm_inv[row], el.dm_inv[row]);
                for c in 0..3 {
                    g0[c] -= el.dm_inv[row][c];
                }
            }
            diag_elastic[el.v[0]] += el.rest_vol * k_mod * dot3(g0, g0);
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
        let (mut row_ptr, mut col_idx, mut edge_rest_len, mut edge_stiffness, mut edge_kind) = (
            Vec::with_capacity(n + 1),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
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
        let (n, d) = (self.mass.len(), self.mass.len() * 3);
        let reject = || EnergyEvaluation {
            energy: f64::INFINITY,
            residual_grad: vec![0.0; d],
        };
        if q.len() != d || !q.iter().all(|v| v.is_finite()) {
            return reject();
        }
        let (mut energy, mut grad) = (0.0f64, vec![0.0f64; d]);
        for i in 0..n {
            if !self.free[i] {
                continue;
            }
            let c = self.mass[i] * self.inv_h2;
            for a in 0..3 {
                let diff = q[i * 3 + a] - self.q_tilde[i * 3 + a];
                energy += 0.5 * c * diff * diff;
                grad[i * 3 + a] += c * diff;
            }
        }
        if self.mu > 0.0 || self.lambda > 0.0 {
            let (mu, lam) = (self.mu, self.lambda);
            for el in &self.elems {
                let x0 = Self::pos_at(q, el.v[0]);
                let ds = [1, 2, 3].map(|k| sub3(Self::pos_at(q, el.v[k]), x0));
                let dm = el.dm_inv;
                let f: M3 = std::array::from_fn(|col| {
                    std::array::from_fn(|a| {
                        ds[0][a] * dm[0][col] + ds[1][a] * dm[1][col] + ds[2][a] * dm[2][col]
                    })
                });
                let ic = dot3(f[0], f[0]) + dot3(f[1], f[1]) + dot3(f[2], f[2]);
                let cof = [cross3(f[1], f[2]), cross3(f[2], f[0]), cross3(f[0], f[1])];
                let jm1 = dot3(f[0], cof[0]) - 1.0;
                energy +=
                    el.rest_vol * (0.5 * mu * ((ic - 3.0) - 2.0 * jm1) + 0.5 * lam * jm1 * jm1);
                let c_j = lam * jm1 - mu;
                let p: M3 = std::array::from_fn(|col| {
                    std::array::from_fn(|a| mu * f[col][a] + c_j * cof[col][a])
                });
                let mut g_sum = [0.0f64; 3];
                for k in 0..3 {
                    let gk: V3 = std::array::from_fn(|a| {
                        el.rest_vol * (p[0][a] * dm[k][0] + p[1][a] * dm[k][1] + p[2][a] * dm[k][2])
                    });
                    for a in 0..3 {
                        g_sum[a] += gk[a];
                        if self.free[el.v[k + 1]] {
                            grad[el.v[k + 1] * 3 + a] += gk[a];
                        }
                    }
                }
                if self.free[el.v[0]] {
                    for a in 0..3 {
                        grad[el.v[0] * 3 + a] -= g_sum[a];
                    }
                }
            }
        }
        for pin in &self.pins {
            if pin.vertex < n && self.free[pin.vertex] {
                let k = 1.0 / pin.compliance.max(MIN_SURFACE_COMPLIANCE);
                for a in 0..3 {
                    let diff = q[pin.vertex * 3 + a] - pin.target[a];
                    energy += 0.5 * k * diff * diff;
                    grad[pin.vertex * 3 + a] += k * diff;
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
                    let Some((dist, n_opt)) = obs_dist_normal(obs, p) else {
                        continue;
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
                            for a in 0..3 {
                                grad[v * 3 + a] += cfg.kappa * db * nrm[a];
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
        let mut alpha = 1.0f64;
        for v in 0..self.mass.len() {
            if !self.free[v] {
                continue;
            }
            let (p0, dp) = (Self::pos_at(q, v), Self::pos_at(dq, v));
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
            if self.free[i] {
                out[i * 3..i * 3 + 3]
                    .fill(self.mass[i] * self.inv_h2 + self.diag_elastic[i] + pin_d[i]);
            }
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
                    if let Some((dist, Some(nrm))) = obs_dist_normal(obs, p)
                        && dist > 0.0
                        && dist < cfg.d_hat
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

    fn sparse_hessian(&self, q: &[f64]) -> Option<kerf_geom::dec::CsrMatrix> {
        let d = 3 * self.mass.len();
        if q.len() != d || d == 0 {
            return None;
        }
        let h_diag = self.diagonal_hessian(q)?;
        let mut triplets = Vec::with_capacity(self.elems.len() * 48 + d * 2);
        for el in &self.elems {
            let g0 =
                std::array::from_fn(|c| -(el.dm_inv[0][c] + el.dm_inv[1][c] + el.dm_inv[2][c]));
            let g = [g0, el.dm_inv[0], el.dm_inv[1], el.dm_inv[2]];
            for a in 0..4 {
                for b in (a + 1)..4 {
                    let (va, vb) = (el.v[a], el.v[b]);
                    if !self.free[va] || !self.free[vb] {
                        continue;
                    }
                    let (k_iso, k_an) = (
                        el.rest_vol * self.mu * dot3(g[a], g[b]),
                        el.rest_vol * (self.mu + self.lambda),
                    );
                    for r in 0..3 {
                        for c in 0..3 {
                            let v = (if r == c { k_iso } else { 0.0 }) + k_an * g[a][r] * g[b][c];
                            if v.abs() > 1e-15 {
                                triplets.push((va * 3 + r, vb * 3 + c, v));
                                triplets.push((vb * 3 + c, va * 3 + r, v));
                            }
                        }
                    }
                }
            }
        }
        for i in 0..d {
            triplets.push((
                i,
                i,
                if self.free[i / 3] {
                    h_diag[i].max(1e-8)
                } else {
                    1.0
                },
            ));
        }
        kerf_geom::dec::CsrMatrix::from_triplets(d, d, &triplets).ok()
    }

    fn near_nullspace(&self, q: &[f64]) -> Vec<Vec<f64>> {
        let n = self.mass.len();
        if q.len() != 3 * n {
            return Vec::new();
        }
        let pos: Vec<[f64; 3]> = (0..n).map(|i| Self::pos_at(q, i)).collect();
        let mask: Vec<bool> = self.free.iter().flat_map(|&f| [f, f, f]).collect();
        crate::accel::rigid_body_nullspace_3dof(&pos, &mask)
    }
}

fn obs_dist_normal(obs: &IpcObstacle, p: V3) -> Option<(f64, Option<V3>)> {
    match *obs {
        IpcObstacle::Plane { point, normal } => {
            try_unit3(normal).map(|n| (dot3(sub3(p, point), n), Some(n)))
        }
        IpcObstacle::Sphere { center, radius } => {
            let diff = sub3(p, center);
            Some((len3(diff) - radius, try_unit3(diff)))
        }
        IpcObstacle::Triangle { a, b, c } => {
            let diff = sub3(p, closest_point_on_triangle(p, a, b, c).0);
            Some((len3(diff), try_unit3(diff)))
        }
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
    let opt = crate::accel::default_physics_optimizer(accel.is_active().then_some(accel));
    let out = step_tet_fem(
        spec,
        state,
        dt,
        ipc_cfg.map(|cfg| (obstacles, cfg)),
        opt.as_ref(),
        opt_cfg,
        &SolveContext::default(),
    )?;
    let used = accel.is_active() && out.source.kind != SolverBackendKind::ZeroModel;
    Ok((out, used))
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
            let s = solid.query(*pos);
            let pen = contact_margin - s.phi;
            if pen > 0.0 {
                let v0 = state.velocities[vi];
                let dp = mul3(s.normal, pen);
                *pos = add3(*pos, dp);
                let v1 = add3(
                    s.surface_vel,
                    project_coulomb_velocity(sub3(v0, s.surface_vel), s.normal, solid.friction),
                );
                state.velocities[vi] = v1;
                reactions[si].add_impulse_with_mass(
                    *pos,
                    solid.pose.trans,
                    mul3(add3(sub3(v1, v0), mul3(dp, inv_dt)), -m),
                    m,
                );
            }
        }
    }
    reactions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{DeflationBasis, DimensionlessOperatorSpec, SolverDescriptor};
    use crate::world::DEFAULT_STEP_FLICKS;
    use kerf_geom::lie::Quat;

    struct MockDiagAccel;
    impl PhysicsAccelerator for MockDiagAccel {
        fn descriptor(&self) -> SolverDescriptor {
            SolverDescriptor {
                id: "test.mock_diag_accel".into(),
                name: "MockDiagAccel".into(),
                kind: SolverBackendKind::EmbeddedAccelerator,
                deterministic: true,
                version: "0006".into(),
            }
        }
        fn build_deflation_basis(
            &self,
            op: &DimensionlessOperatorSpec,
            v_null: &[Vec<f64>],
        ) -> Option<SimSolveResult<DeflationBasis>> {
            let col: Vec<f64> = (0..op.n).map(|i| 1.0 + 0.05 * (i as f64)).collect();
            Some(DeflationBasis::from_raw_columns(
                op,
                &[col],
                v_null,
                1,
                2.0 / 3.0,
            ))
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
