//! Houdini RBD Fracture, Sparse 6×6 Structural Equilibrium, BVH + 3D GJK/EPA Narrowphase,
//! Island Sleeping, and Runtime Secondary Impact Shattering.
//!
//! Bridges [`kerf_geom::sop::FractureResult`] (watertight Voronoi shards + shared-interface
//! [`kerf_geom::sop::FractureConstraint`] network) directly into a deterministic fixed-step
//! $SE(3)$ rigid-body destruction simulation:
//! - Exact polyhedral mass, center of mass, and diagonal inertia tensor via the Divergence Theorem
//!   (Mirtich 1996).
//! - Sparse 6×6 Block-Jacobi PCG static structural equilibrium solver eliminating XPBD self-weight
//!   sag on grounded pre-fractured structures while breaking genuinely overloaded overhangs.
//! - $O(N \log N)$ [`kerf_geom::bvh::Tree`] AABB broadphase + exact 3D GJK/EPA convex polyhedron
//!   narrowphase with rotational lever-arm torque and Coulomb friction.
//! - Connected-island sleeping with automatic wake-on-contact and wake-on-impact.
//! - Runtime secondary impact shattering ([`FractureWorld::impact_fracture_piece`]) via
//!   spatial-pruned parallel Voronoi fracture conserving total volume and momentum.

mod equilibrium;
mod narrowphase;

use std::collections::{HashMap, HashSet};

use kerf_geom::bvh::try_unit3;
use kerf_geom::geo::GeoTable;
use kerf_geom::lie::{Quat, Se3};
use kerf_geom::sop::FractureResult;
use kerf_model::time::FLICKS_PER_SECOND;
use kerf_model::Time;

use crate::world::DEFAULT_STEP_FLICKS;

pub use equilibrium::{FracturePrecondBuilder, StructuralEquilibriumReport};
use narrowphase::{
    angular_inv_inertia, apply_angular_correction, apply_positional_impulse,
    apply_velocity_impulse, effective_inv_mass, shard_contact,
};
pub use narrowphase::{
    broadphase_aabb_pairs, compute_convex_aabb, gjk_epa_convex, polyhedral_mass_properties,
    ConvexContact,
};

/// Exact polyhedral inertial properties computed from boundary triangles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolyhedralInertia {
    pub volume: f64,
    pub mass: f64,
    pub center_of_mass: [f64; 3],
    /// Principal-axis approximation `[Ixx, Iyy, Izz]` about the center of mass.
    pub inertia_diag: [f64; 3],
    pub bounding_radius: f64,
}

/// Static planar collider for RBD fracture shards (`(x - point) · normal >= 0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FracturePlane {
    pub point: [f64; 3],
    pub normal: [f64; 3],
}

/// Physical parameters controlling a fractured RBD destruction simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FractureSimConfig {
    /// Material mass density $\rho > 0$ ($\text{kg}/\text{m}^3$ in world units).
    pub density: f64,
    /// Gravity acceleration vector (e.g. `[0.0, -9.81, 0.0]`).
    pub gravity: [f64; 3],
    /// Glue tensile strength per unit shared Voronoi contact area (`break_impulse = strength * area`).
    pub glue_strength: f64,
    /// XPBD positional glue compliance $\alpha \ge 0$ (`0.0` = infinitely stiff).
    pub glue_compliance: f64,
    /// Number of XPBD constraint sub-iterations per tick.
    pub solver_iterations: usize,
    /// Contact restitution coefficient in `[0, 1]`.
    pub restitution: f64,
    /// Coulomb sliding friction coefficient $\mu \ge 0$.
    pub friction: f64,
    /// Linear and angular velocity damping rate ($s^{-1}$).
    pub linear_damping: f64,
    pub angular_damping: f64,
    /// Fixed simulation step in Kerf flicks (defaults to 120 Hz).
    pub step_flicks: i64,
    /// Enable sparse 6×6 static structural equilibrium solver for grounded intact clusters.
    pub enable_static_equilibrium: bool,
    /// Young's modulus $E$ (Pa) for structural equilibrium stiffness (concrete default: 25 GPa).
    pub youngs_modulus: f64,
    /// Poisson's ratio $\nu \in [0, 0.48]$ for structural shear modulus $G = E / (2(1+\nu))$.
    pub poissons_ratio: f64,
    /// Mohr–Coulomb internal friction $\mu_c$ strengthening shear resistance under compression.
    pub coulomb_cohesion_mu: f64,
    /// Linear speed threshold below which supported islands qualify for sleeping (m/s).
    pub sleep_linear_tol: f64,
    /// Angular speed threshold below which supported islands qualify for sleeping (rad/s).
    pub sleep_angular_tol: f64,
    /// Consecutive quiet steps required before putting a supported island to sleep (`0` disables).
    pub sleep_steps: u32,
}

impl Default for FractureSimConfig {
    fn default() -> Self {
        Self {
            density: 2400.0,
            gravity: [0.0, -9.81, 0.0],
            glue_strength: 500.0,
            glue_compliance: 1e-6,
            solver_iterations: 8,
            restitution: 0.25,
            friction: 0.5,
            linear_damping: 0.05,
            angular_damping: 0.1,
            step_flicks: DEFAULT_STEP_FLICKS,
            enable_static_equilibrium: true,
            youngs_modulus: 25.0e9,
            poissons_ratio: 0.2,
            coulomb_cohesion_mu: 0.6,
            sleep_linear_tol: 0.02,
            sleep_angular_tol: 0.05,
            sleep_steps: 20,
        }
    }
}

/// One rigid fractured shard body on $SE(3)$.
#[derive(Clone, Debug, PartialEq)]
pub struct FracturePiece {
    pub piece_id: i64,
    pub pose: Se3,
    pub vel: [f64; 3],
    pub omega: [f64; 3],
    pub mass: f64,
    pub inv_mass: f64,
    pub inv_inertia_local: [f64; 3],
    pub bounding_radius: f64,
    /// Unique shard boundary points expressed in COM-local coordinates (for polyhedral contact).
    pub local_vertices: Vec<[f64; 3]>,
}

/// Breakable glue constraint linking two adjacent shards along their shared Voronoi cut face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlueBond {
    pub body_a: usize,
    pub body_b: usize,
    pub piece_a: i64,
    pub piece_b: i64,
    pub local_anchor_a: [f64; 3],
    pub local_anchor_b: [f64; 3],
    pub rest_rel_rot: Quat,
    pub contact_area: f64,
    pub break_impulse: f64,
    pub intact: bool,
}

/// Recorded bond fracture event emitted when a [`GlueBond`] exceeds its break threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BreakEvent {
    pub time: Time,
    pub piece_a: i64,
    pub piece_b: i64,
    pub anchor: [f64; 3],
    pub impulse: f64,
}

/// Complete deterministic RBD fracture simulation world.
#[derive(Clone, Debug)]
pub struct FractureWorld {
    pub time: Time,
    pub config: FractureSimConfig,
    pub pieces: Vec<FracturePiece>,
    pub bonds: Vec<GlueBond>,
    pub planes: Vec<FracturePlane>,
    pub break_events: Vec<BreakEvent>,
    pub(super) sleep_counters: Vec<u32>,
    pub(super) sleeping: Vec<bool>,
    pub(super) static_cluster_locked: Vec<bool>,
    pub(super) equilibrium_dirty: bool,
    pub(super) next_piece_id: i64,
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

impl FractureWorld {
    /// Construct a world directly from prebuilt pieces and bonds.
    pub fn from_parts(
        config: FractureSimConfig,
        pieces: Vec<FracturePiece>,
        bonds: Vec<GlueBond>,
    ) -> Self {
        let n = pieces.len();
        let next_piece_id = pieces.iter().map(|p| p.piece_id).max().unwrap_or(-1) + 1;
        Self {
            time: Time::ZERO,
            config,
            pieces,
            bonds,
            planes: Vec::new(),
            break_events: Vec::new(),
            sleep_counters: vec![0; n],
            sleeping: vec![false; n],
            static_cluster_locked: vec![false; n],
            equilibrium_dirty: true,
            next_piece_id,
        }
    }

    /// Build a runnable RBD fracture simulation directly from [`FractureResult`].
    pub fn from_fracture_result(res: &FractureResult, config: FractureSimConfig) -> Option<Self> {
        let split = res.geo.split_by_prim_int_attr("piece").ok()?;
        let mut pieces = Vec::with_capacity(split.len());
        let mut id_to_idx = HashMap::with_capacity(split.len());

        for (piece_id, shard) in split {
            let props = polyhedral_mass_properties(&shard, config.density);
            let local_vertices: Vec<[f64; 3]> = shard
                .positions
                .iter()
                .map(|&p| sub3(p, props.center_of_mass))
                .collect();
            let idx = pieces.len();
            id_to_idx.insert(piece_id, idx);
            pieces.push(FracturePiece {
                piece_id,
                pose: Se3::new(Quat::IDENTITY, props.center_of_mass),
                vel: [0.0; 3],
                omega: [0.0; 3],
                mass: props.mass,
                inv_mass: 1.0 / props.mass,
                inv_inertia_local: [
                    1.0 / props.inertia_diag[0],
                    1.0 / props.inertia_diag[1],
                    1.0 / props.inertia_diag[2],
                ],
                bounding_radius: props.bounding_radius,
                local_vertices,
            });
        }

        let mut bonds = Vec::with_capacity(res.constraints.len());
        for c in &res.constraints {
            let (Some(&body_a), Some(&body_b)) =
                (id_to_idx.get(&c.piece_a), id_to_idx.get(&c.piece_b))
            else {
                continue;
            };
            let pa = &pieces[body_a];
            let pb = &pieces[body_b];
            let local_anchor_a = pa
                .pose
                .rot
                .conjugate()
                .rotate_vec(sub3(c.anchor, pa.pose.trans));
            let local_anchor_b = pb
                .pose
                .rot
                .conjugate()
                .rotate_vec(sub3(c.anchor, pb.pose.trans));
            let rest_rel_rot = (pa.pose.rot.conjugate() * pb.pose.rot).normalized();
            bonds.push(GlueBond {
                body_a,
                body_b,
                piece_a: c.piece_a,
                piece_b: c.piece_b,
                local_anchor_a,
                local_anchor_b,
                rest_rel_rot,
                contact_area: c.contact_area,
                break_impulse: (config.glue_strength * c.contact_area).max(0.0),
                intact: true,
            });
        }

        Some(Self::from_parts(config, pieces, bonds))
    }

    pub(super) fn sync_internal_buffers(&mut self) {
        let n = self.pieces.len();
        if self.sleep_counters.len() != n {
            self.sleep_counters.resize(n, 0);
            self.sleeping.resize(n, false);
            self.static_cluster_locked.resize(n, false);
            self.equilibrium_dirty = true;
        }
    }

    /// Add a static planar collider (e.g. ground floor at `y = 0`, normal `[0, 1, 0]`).
    pub fn add_plane(&mut self, point: [f64; 3], normal: [f64; 3]) {
        if let Some(n) = try_unit3(normal) {
            self.planes.push(FracturePlane { point, normal: n });
            self.equilibrium_dirty = true;
        }
    }

    /// Pin a specific shard (making it static/kinematic, e.g. wall base anchored to ground).
    pub fn pin_piece(&mut self, body_idx: usize) {
        if let Some(p) = self.pieces.get_mut(body_idx) {
            p.inv_mass = 0.0;
            p.inv_inertia_local = [0.0; 3];
            p.vel = [0.0; 3];
            p.omega = [0.0; 3];
            self.equilibrium_dirty = true;
        }
    }

    /// Explicitly run the sparse 6×6 block structural equilibrium analysis on all grounded static
    /// clusters, returning the stress/locking report.
    pub fn solve_static_equilibrium(&mut self) -> StructuralEquilibriumReport {
        self.solve_static_equilibrium_with_preconditioner(None)
    }

    /// Run sparse 6×6 block structural equilibrium with an optional SPD preconditioner builder
    /// (e.g. GEODE over the `2*m`-node linear+angular cluster graph), falling back automatically
    /// to Block-Jacobi whenever `precond_builder` is `None` or returns a non-descent direction.
    pub fn solve_static_equilibrium_with_preconditioner(
        &mut self,
        precond_builder: Option<equilibrium::FracturePrecondBuilder<'_>>,
    ) -> StructuralEquilibriumReport {
        self.sync_internal_buffers();
        self.equilibrium_dirty = false;
        equilibrium::solve_static_equilibrium_with_preconditioner(self, precond_builder)
    }

    /// Whether `body_idx` is currently asleep or locked in a verified static equilibrium cluster.
    pub fn is_piece_sleeping(&self, body_idx: usize) -> bool {
        self.sleeping.get(body_idx).copied().unwrap_or(false)
            || self
                .static_cluster_locked
                .get(body_idx)
                .copied()
                .unwrap_or(false)
    }

    /// Number of pieces currently sleeping or statically locked.
    pub fn sleeping_piece_count(&self) -> usize {
        (0..self.pieces.len())
            .filter(|&i| self.is_piece_sleeping(i))
            .count()
    }

    /// Wake the connected island containing `seed_indices`.
    fn wake_islands_containing(&mut self, seeds: &[usize]) {
        if seeds.is_empty() {
            return;
        }
        let n = self.pieces.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in &self.bonds {
            if b.intact && b.body_a < n && b.body_b < n {
                adj[b.body_a].push(b.body_b);
                adj[b.body_b].push(b.body_a);
            }
        }
        let mut visited = vec![false; n];
        let mut stack = Vec::new();
        for &s in seeds {
            if s < n && !visited[s] {
                visited[s] = true;
                stack.push(s);
            }
        }
        while let Some(u) = stack.pop() {
            self.sleeping[u] = false;
            self.sleep_counters[u] = 0;
            self.static_cluster_locked[u] = false;
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
    }

    /// Apply a localized impact impulse (e.g. projectile strike or shockwave) to shards within
    /// `radius` of `impact_point`, weighted linearly by proximity, automatically waking any
    /// affected static or sleeping clusters.
    pub fn apply_impact_impulse(&mut self, impact_point: [f64; 3], radius: f64, impulse: [f64; 3]) {
        self.sync_internal_buffers();
        let r = radius.max(1e-6);
        let mut touched = Vec::new();
        for (idx, p) in self.pieces.iter_mut().enumerate() {
            if p.inv_mass <= 0.0 {
                continue;
            }
            let d = len3(sub3(p.pose.trans, impact_point));
            if d < r {
                let w = 1.0 - d / r;
                let j = mul3(impulse, w);
                p.vel = add3(p.vel, mul3(j, p.inv_mass));
                let lever = sub3(impact_point, p.pose.trans);
                let torque_imp = cross3(lever, j);
                let local_t = p.pose.rot.conjugate().rotate_vec(torque_imp);
                let local_dw = [
                    local_t[0] * p.inv_inertia_local[0],
                    local_t[1] * p.inv_inertia_local[1],
                    local_t[2] * p.inv_inertia_local[2],
                ];
                p.omega = add3(p.omega, p.pose.rot.rotate_vec(local_dw));
                touched.push(idx);
            }
        }
        if !touched.is_empty() {
            self.wake_islands_containing(&touched);
        }
    }

    /// Runtime secondary impact shattering: split an existing shard `body_idx` (whose COM-local
    /// closed geometry is `shard_geo_local`) into `sub_sites >= 2` watertight Voronoi sub-shards
    /// clustered around `impact_world`, conserving total mass/volume and linear + angular momentum.
    ///
    /// Replaces `body_idx` in place with the first sub-shard and appends the remaining sub-shards
    /// (plus internal breakable glue bonds scaled by `sub_bond_scale`). Returns the number of
    /// resulting sub-shards on success.
    pub fn impact_fracture_piece(
        &mut self,
        body_idx: usize,
        shard_geo_local: &GeoTable,
        impact_world: [f64; 3],
        sub_sites: usize,
        sub_bond_scale: f64,
    ) -> Option<usize> {
        equilibrium::shatter_piece_voronoi(
            self,
            body_idx,
            shard_geo_local,
            impact_world,
            sub_sites,
            sub_bond_scale,
        )
    }

    /// Number of currently intact glue bonds.
    pub fn intact_bond_count(&self) -> usize {
        self.bonds.iter().filter(|b| b.intact).count()
    }

    /// Total kinetic + gravitational potential energy (relative to `y = 0`) of all dynamic pieces.
    pub fn total_mechanical_energy(&self) -> f64 {
        let mut e = 0.0;
        for p in &self.pieces {
            if p.inv_mass <= 0.0 {
                continue;
            }
            let ke_lin = 0.5 * p.mass * dot3(p.vel, p.vel);
            let w_loc = p.pose.rot.conjugate().rotate_vec(p.omega);
            let ke_rot = 0.5
                * ((if p.inv_inertia_local[0] > 0.0 {
                    w_loc[0] * w_loc[0] / p.inv_inertia_local[0]
                } else {
                    0.0
                }) + (if p.inv_inertia_local[1] > 0.0 {
                    w_loc[1] * w_loc[1] / p.inv_inertia_local[1]
                } else {
                    0.0
                }) + (if p.inv_inertia_local[2] > 0.0 {
                    w_loc[2] * w_loc[2] / p.inv_inertia_local[2]
                } else {
                    0.0
                }));
            let pe = -p.mass * dot3(self.config.gravity, p.pose.trans);
            e += ke_lin + ke_rot + pe;
        }
        e
    }

    /// Advance the fracture world by one deterministic fixed step (`config.step_flicks`), using
    /// the process-wide [`crate::accel::physics_accelerator`] to accelerate static structural
    /// equilibrium whenever active (with automatic zero-model 6×6 Block-Jacobi fallback).
    pub fn step(&mut self) {
        let accel = crate::accel::physics_accelerator();
        self.step_with_accelerator(accel.as_ref());
    }

    /// Advance the fracture world by one deterministic fixed step against an explicit
    /// [`crate::accel::PhysicsAccelerator`].
    pub fn step_with_accelerator(&mut self, accel: &dyn crate::accel::PhysicsAccelerator) {
        self.sync_internal_buffers();
        let dt = self.config.step_flicks as f64 / FLICKS_PER_SECOND as f64;
        if !(dt.is_finite() && dt > 0.0) {
            return;
        }

        // 0. Static structural equilibrium pass for grounded intact clusters (only when dirty).
        if self.config.enable_static_equilibrium && self.equilibrium_dirty {
            if accel.is_active() {
                let builder = |graph: &crate::accel::PhysicsGraph, g_phys: &[[f32; 3]]| {
                    accel
                        .build_graph_preconditioner(graph, g_phys, None)
                        .and_then(Result::ok)
                };
                self.solve_static_equilibrium_with_preconditioner(Some(&builder));
            } else {
                self.solve_static_equilibrium();
            }
        }

        let lin_damp = (-self.config.linear_damping.max(0.0) * dt).exp();
        let ang_damp = (-self.config.angular_damping.max(0.0) * dt).exp();
        let n = self.pieces.len();
        let mut prev_poses = Vec::with_capacity(n);

        // 1. Symplectic prediction on SE(3) for awake dynamic shards only.
        for i in 0..n {
            let frozen =
                self.pieces[i].inv_mass <= 0.0 || self.sleeping[i] || self.static_cluster_locked[i];
            prev_poses.push(self.pieces[i].pose);
            if frozen {
                continue;
            }
            let p = &mut self.pieces[i];
            p.vel = mul3(add3(p.vel, mul3(self.config.gravity, dt)), lin_damp);
            p.omega = mul3(p.omega, ang_damp);
            p.pose.trans = add3(p.pose.trans, mul3(p.vel, dt));
            let w_mag = len3(p.omega);
            if w_mag > 1e-12 {
                let dq = Quat::from_axis_angle(mul3(p.omega, 1.0 / w_mag), w_mag * dt);
                p.pose.rot = (dq * p.pose.rot).normalized();
            }
        }

        // Build O(1) intact bond lookup + O(N log N) BVH AABB broadphase once per step.
        let mut bonded_pairs: HashSet<(usize, usize)> = HashSet::with_capacity(self.bonds.len());
        for b in &self.bonds {
            if b.intact {
                let pair = if b.body_a < b.body_b {
                    (b.body_a, b.body_b)
                } else {
                    (b.body_b, b.body_a)
                };
                bonded_pairs.insert(pair);
            }
        }

        let aabbs: Vec<([f64; 3], [f64; 3])> = self
            .pieces
            .iter()
            .map(|p| compute_convex_aabb(p.pose, &p.local_vertices, p.bounding_radius, 0.005))
            .collect();
        let raw_pairs = broadphase_aabb_pairs(&aabbs);

        let mut wake_seeds = Vec::new();
        let mut active_pairs = Vec::with_capacity(raw_pairs.len());
        for (i, j) in raw_pairs {
            if bonded_pairs.contains(&(i, j)) {
                continue;
            }
            let fi =
                self.pieces[i].inv_mass <= 0.0 || self.sleeping[i] || self.static_cluster_locked[i];
            let fj =
                self.pieces[j].inv_mass <= 0.0 || self.sleeping[j] || self.static_cluster_locked[j];
            if fi && fj {
                continue;
            }
            let mut apart = None;
            // Wake sleeping/locked cluster if an awake moving piece actually hits it.
            if ((fi && self.pieces[i].inv_mass > 0.0) || (fj && self.pieces[j].inv_mass > 0.0))
                && shard_contact(&self.pieces[i], &self.pieces[j], 0.0, &mut apart).is_some()
            {
                if fi && self.pieces[i].inv_mass > 0.0 {
                    wake_seeds.push(i);
                }
                if fj && self.pieces[j].inv_mass > 0.0 {
                    wake_seeds.push(j);
                }
            }
            active_pairs.push((i, j, apart));
        }
        if !wake_seeds.is_empty() {
            self.wake_islands_containing(&wake_seeds);
        }

        // 2. XPBD Glue Bond + Plane + Exact 3D GJK/EPA Shard-to-Shard contact projection.
        let alpha_tilde = self.config.glue_compliance.max(0.0) / (dt * dt);
        let mut bond_impulse_acc = vec![0.0f64; self.bonds.len()];
        let iters = self.config.solver_iterations.max(1);

        for _ in 0..iters {
            for (bi, bond) in self.bonds.iter_mut().enumerate() {
                if !bond.intact {
                    continue;
                }
                let a = bond.body_a;
                let b = bond.body_b;
                if a == b || a >= n || b >= n {
                    continue;
                }
                let fa = self.pieces[a].inv_mass <= 0.0
                    || self.sleeping[a]
                    || self.static_cluster_locked[a];
                let fb = self.pieces[b].inv_mass <= 0.0
                    || self.sleeping[b]
                    || self.static_cluster_locked[b];
                if fa && fb {
                    continue;
                }

                let pa = &self.pieces[a];
                let pb = &self.pieces[b];
                let r_a = pa.pose.rot.rotate_vec(bond.local_anchor_a);
                let r_b = pb.pose.rot.rotate_vec(bond.local_anchor_b);
                let w_a = add3(pa.pose.trans, r_a);
                let w_b = add3(pb.pose.trans, r_b);
                let err = sub3(w_b, w_a);
                let c = len3(err);
                if c > 1e-12 {
                    let dir = mul3(err, 1.0 / c);
                    let w_eff = effective_inv_mass(pa, r_a, dir) + effective_inv_mass(pb, r_b, dir);
                    if w_eff > 1e-15 {
                        let d_lambda = c / (w_eff + alpha_tilde);
                        bond_impulse_acc[bi] += d_lambda / dt;
                        let p_vec = mul3(dir, d_lambda);
                        apply_positional_impulse(&mut self.pieces[a], r_a, p_vec);
                        apply_positional_impulse(&mut self.pieces[b], r_b, mul3(p_vec, -1.0));
                    }
                }

                let qa = self.pieces[a].pose.rot;
                let qb = self.pieces[b].pose.rot;
                let target_qb = (qa * bond.rest_rel_rot).normalized();
                let mut dq = (target_qb * qb.conjugate()).normalized();
                if dq.w < 0.0 {
                    dq = Quat::new(-dq.w, -dq.x, -dq.y, -dq.z);
                }
                let ang_vec = [2.0 * dq.x, 2.0 * dq.y, 2.0 * dq.z];
                let theta = len3(ang_vec);
                if theta > 1e-10 {
                    let axis = mul3(ang_vec, 1.0 / theta);
                    let w_ang = angular_inv_inertia(&self.pieces[a], axis)
                        + angular_inv_inertia(&self.pieces[b], axis);
                    if w_ang > 1e-15 {
                        let d_lambda = theta / (w_ang + alpha_tilde);
                        let corr = mul3(axis, d_lambda);
                        apply_angular_correction(&mut self.pieces[a], mul3(corr, -1.0));
                        apply_angular_correction(&mut self.pieces[b], corr);
                    }
                }
            }

            // 3. Static plane positional contact projection on polyhedral corners.
            for (i, p) in self.pieces.iter_mut().enumerate() {
                if p.inv_mass <= 0.0 || self.sleeping[i] || self.static_cluster_locked[i] {
                    continue;
                }
                for plane in &self.planes {
                    let center_d = dot3(sub3(p.pose.trans, plane.point), plane.normal);
                    if center_d > p.bounding_radius + 1e-6 {
                        continue;
                    }
                    let mut deepest_d = 0.0f64;
                    let mut deepest_r = [0.0; 3];
                    let mut hit = false;
                    for &lv in &p.local_vertices {
                        let r = p.pose.rot.rotate_vec(lv);
                        let wp = add3(p.pose.trans, r);
                        let d = dot3(sub3(wp, plane.point), plane.normal);
                        if d < deepest_d {
                            deepest_d = d;
                            deepest_r = r;
                            hit = true;
                        }
                    }
                    if hit {
                        let pen = -deepest_d;
                        let w_eff = effective_inv_mass(p, deepest_r, plane.normal);
                        if w_eff > 1e-15 {
                            let d_lambda = pen / w_eff;
                            apply_positional_impulse(p, deepest_r, mul3(plane.normal, d_lambda));
                        }
                    }
                }
            }

            // 3b. Exact 3D GJK/EPA shard-to-shard positional separation over BVH broadphase pairs.
            for &mut (i, j, ref mut apart) in &mut active_pairs {
                if let Some(c) = shard_contact(&self.pieces[i], &self.pieces[j], 0.0, apart) {
                    let r_i = sub3(c.point_a, self.pieces[i].pose.trans);
                    let r_j = sub3(c.point_b, self.pieces[j].pose.trans);
                    let wi = effective_inv_mass(&self.pieces[i], r_i, c.normal);
                    let wj = effective_inv_mass(&self.pieces[j], r_j, c.normal);
                    let w_sum = wi + wj;
                    if w_sum > 1e-15 {
                        let d_lambda = c.depth / w_sum;
                        let p_vec = mul3(c.normal, d_lambda);
                        apply_positional_impulse(&mut self.pieces[i], r_i, mul3(p_vec, -1.0));
                        apply_positional_impulse(&mut self.pieces[j], r_j, p_vec);
                    }
                }
            }
        }

        // 4. Derive velocities from XPBD position/orientation updates + plane friction/restitution.
        let inv_dt = 1.0 / dt;
        let mut touching_support = vec![false; n];
        for (i, p) in self.pieces.iter_mut().enumerate() {
            if p.inv_mass <= 0.0 || self.sleeping[i] || self.static_cluster_locked[i] {
                touching_support[i] = true;
                continue;
            }
            let prev = prev_poses[i];
            p.vel = mul3(sub3(p.pose.trans, prev.trans), inv_dt);
            let mut dq = (p.pose.rot * prev.rot.conjugate()).normalized();
            if dq.w < 0.0 {
                dq = Quat::new(-dq.w, -dq.x, -dq.y, -dq.z);
            }
            p.omega = [
                2.0 * dq.x * inv_dt,
                2.0 * dq.y * inv_dt,
                2.0 * dq.z * inv_dt,
            ];

            for plane in &self.planes {
                let center_d = dot3(sub3(p.pose.trans, plane.point), plane.normal);
                if center_d > p.bounding_radius + 1e-3 {
                    continue;
                }
                let mut deepest_d = 1e-3f64;
                let mut deepest_r = [0.0; 3];
                let mut hit = false;
                for &lv in &p.local_vertices {
                    let r = p.pose.rot.rotate_vec(lv);
                    let wp = add3(p.pose.trans, r);
                    let d = dot3(sub3(wp, plane.point), plane.normal);
                    if d < deepest_d {
                        deepest_d = d;
                        deepest_r = r;
                        hit = true;
                    }
                }
                if hit {
                    touching_support[i] = true;
                    let v_pt = add3(p.vel, cross3(p.omega, deepest_r));
                    let vn = dot3(v_pt, plane.normal);
                    if vn < 0.0 {
                        let w_n = effective_inv_mass(p, deepest_r, plane.normal);
                        if w_n > 1e-15 {
                            let e = if -vn > 0.2 {
                                self.config.restitution
                            } else {
                                0.0
                            };
                            let jn = -(1.0 + e) * vn / w_n;
                            apply_velocity_impulse(p, deepest_r, mul3(plane.normal, jn));

                            let v_tan = sub3(v_pt, mul3(plane.normal, vn));
                            let vt = len3(v_tan);
                            if vt > 1e-10 && self.config.friction > 0.0 {
                                let t_dir = mul3(v_tan, 1.0 / vt);
                                let w_t = effective_inv_mass(p, deepest_r, t_dir);
                                if w_t > 1e-15 {
                                    let jt = (vt / w_t).min(self.config.friction * jn);
                                    apply_velocity_impulse(p, deepest_r, mul3(t_dir, -jt));
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4b. Velocity-level restitution & Coulomb friction for GJK/EPA colliding shard pairs.
        for &mut (i, j, ref mut apart) in &mut active_pairs {
            if let Some(c) = shard_contact(&self.pieces[i], &self.pieces[j], 1e-4, apart) {
                if touching_support[i] || touching_support[j] {
                    touching_support[i] = true;
                    touching_support[j] = true;
                }
                let r_i = sub3(c.point_a, self.pieces[i].pose.trans);
                let r_j = sub3(c.point_b, self.pieces[j].pose.trans);
                let vi = add3(self.pieces[i].vel, cross3(self.pieces[i].omega, r_i));
                let vj = add3(self.pieces[j].vel, cross3(self.pieces[j].omega, r_j));
                let v_rel = sub3(vj, vi);
                let vn = dot3(v_rel, c.normal);
                if vn < 0.0 {
                    let w_n = effective_inv_mass(&self.pieces[i], r_i, c.normal)
                        + effective_inv_mass(&self.pieces[j], r_j, c.normal);
                    if w_n > 1e-15 {
                        let e = if -vn > 0.2 {
                            self.config.restitution
                        } else {
                            0.0
                        };
                        let jn = -(1.0 + e) * vn / w_n;
                        let imp_n = mul3(c.normal, jn);
                        apply_velocity_impulse(&mut self.pieces[i], r_i, mul3(imp_n, -1.0));
                        apply_velocity_impulse(&mut self.pieces[j], r_j, imp_n);

                        let v_tan = sub3(v_rel, mul3(c.normal, vn));
                        let vt = len3(v_tan);
                        if vt > 1e-10 && self.config.friction > 0.0 {
                            let t_dir = mul3(v_tan, 1.0 / vt);
                            let w_t = effective_inv_mass(&self.pieces[i], r_i, t_dir)
                                + effective_inv_mass(&self.pieces[j], r_j, t_dir);
                            if w_t > 1e-15 {
                                let jt = (vt / w_t).min(self.config.friction * jn);
                                let imp_t = mul3(t_dir, jt);
                                apply_velocity_impulse(&mut self.pieces[i], r_i, imp_t);
                                apply_velocity_impulse(&mut self.pieces[j], r_j, mul3(imp_t, -1.0));
                            }
                        }
                    }
                }
            }
        }

        // 5. Evaluate bond breaks and emit deterministic BreakEvents.
        let next_time =
            Time::from_flicks(self.time.flicks().saturating_add(self.config.step_flicks));
        let mut broken_any = false;
        for (bi, bond) in self.bonds.iter_mut().enumerate() {
            if !bond.intact {
                continue;
            }
            if bond_impulse_acc[bi] > bond.break_impulse {
                bond.intact = false;
                broken_any = true;
                let pa = &self.pieces[bond.body_a];
                let anchor = add3(pa.pose.trans, pa.pose.rot.rotate_vec(bond.local_anchor_a));
                self.break_events.push(BreakEvent {
                    time: next_time,
                    piece_a: bond.piece_a,
                    piece_b: bond.piece_b,
                    anchor,
                    impulse: bond_impulse_acc[bi],
                });
            }
        }
        if broken_any {
            self.equilibrium_dirty = true;
        }

        // 6. Connected-island sleeping for settled supported debris.
        if self.config.sleep_steps > 0 {
            let comps = equilibrium::connected_components(n, &self.bonds);
            let lin_tol = self.config.sleep_linear_tol.max(0.0);
            let ang_tol = self.config.sleep_angular_tol.max(0.0);
            for comp in comps {
                let any_active = comp.iter().any(|&idx| {
                    self.pieces[idx].inv_mass > 0.0
                        && !self.sleeping[idx]
                        && !self.static_cluster_locked[idx]
                });
                if !any_active {
                    continue;
                }
                let supported = comp.iter().any(|&idx| touching_support[idx]);
                let quiet = supported
                    && comp.iter().all(|&idx| {
                        let p = &self.pieces[idx];
                        p.inv_mass <= 0.0 || (len3(p.vel) <= lin_tol && len3(p.omega) <= ang_tol)
                    });
                if quiet {
                    let mut all_ready = true;
                    for &idx in &comp {
                        self.sleep_counters[idx] = self.sleep_counters[idx].saturating_add(1);
                        if self.sleep_counters[idx] < self.config.sleep_steps {
                            all_ready = false;
                        }
                    }
                    if all_ready {
                        for &idx in &comp {
                            self.sleeping[idx] = true;
                            self.pieces[idx].vel = [0.0; 3];
                            self.pieces[idx].omega = [0.0; 3];
                        }
                    }
                } else {
                    for &idx in &comp {
                        self.sleep_counters[idx] = 0;
                    }
                }
            }
        }

        self.time = next_time;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kerf_geom::sop::{seed_box, voronoi_fracture};

    #[test]
    fn unbonded_fracture_shards_collide_and_separate() {
        let shard = |id: i64, x: f64, vx: f64| FracturePiece {
            piece_id: id,
            pose: Se3::from_translation([x, 0.5, 0.0]),
            vel: [vx, 0.0, 0.0],
            omega: [0.0; 3],
            mass: 1.0,
            inv_mass: 1.0,
            inv_inertia_local: [2.5; 3],
            bounding_radius: 0.15,
            local_vertices: vec![[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0]],
        };
        let mut world = FractureWorld::from_parts(
            FractureSimConfig {
                gravity: [0.0; 3],
                restitution: 0.8,
                friction: 0.1,
                linear_damping: 0.0,
                angular_damping: 0.0,
                ..Default::default()
            },
            vec![shard(0, -0.06, 3.0), shard(1, 0.06, -3.0)],
            Vec::new(),
        );
        for _ in 0..4 {
            world.step();
        }
        let min_sep = 0.65 * (0.15 + 0.15);
        let dist = (world.pieces[1].pose.trans[0] - world.pieces[0].pose.trans[0]).abs();
        assert!(
            dist >= min_sep - 1e-4,
            "unbonded shards must separate to at least effective radius {min_sep}: dist={dist}"
        );
        assert!(
            world.pieces[0].vel[0] < 0.0 && world.pieces[1].vel[0] > 0.0,
            "unbonded colliding shards must rebound: v0={:?} v1={:?}",
            world.pieces[0].vel,
            world.pieces[1].vel
        );
    }

    #[test]
    fn tall_fractured_tower_holds_zero_sag_equilibrium_then_shatters_on_impact() {
        // 1m x 6m x 1m concrete tower fractured vertically into 18 Voronoi shards.
        let mut tower = seed_box([1.0, 6.0, 1.0], [1, 1, 1]).unwrap();
        for p in &mut tower.positions {
            p[1] += 3.0; // Base sits flush on y = 0.
        }
        let mut sites = Vec::new();
        for iy in 0..9 {
            let y = 0.35 + 0.65 * iy as f64;
            sites.push([-0.22, y, 0.05]);
            sites.push([0.22, y + 0.08, -0.05]);
        }
        let frac = voronoi_fracture(&tower, &sites, "inside").unwrap();
        let mut world = FractureWorld::from_fracture_result(
            &frac,
            FractureSimConfig {
                density: 2400.0,
                glue_strength: 600.0,
                ..Default::default()
            },
        )
        .unwrap();
        world.add_plane([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let initial_poses: Vec<[f64; 3]> = world.pieces.iter().map(|p| p.pose.trans).collect();
        let initial_bonds = world.intact_bond_count();

        // Step 60 ticks (0.5 s): structural equilibrium must hold 0.000 mm sag & 0 broken bonds!
        for _ in 0..60 {
            world.step();
        }
        assert_eq!(
            world.intact_bond_count(),
            initial_bonds,
            "standing tower must suffer zero premature breaks before impact"
        );
        let max_sag = world
            .pieces
            .iter()
            .zip(initial_poses.iter())
            .map(|(p, &p0)| len3(sub3(p.pose.trans, p0)))
            .fold(0.0f64, f64::max);
        assert!(
            max_sag < 1e-9,
            "grounded equilibrium tower must hold exact 0.000 mm self-weight sag, got {max_sag}"
        );

        // Now deliver a heavy mid-tower wrecking-ball impact -> wakes & shatters!
        world.apply_impact_impulse([0.0, 3.0, 0.0], 1.5, [120_000.0, 10_000.0, 0.0]);
        for _ in 0..40 {
            world.step();
        }
        assert!(
            world.intact_bond_count() < initial_bonds,
            "impact must wake and shatter the tower"
        );
    }

    /// `n` glued cubes in a row that only the first, pinned one holds up. Returns the world and the
    /// stress at the wall, which statics alone gives exactly whatever the stiffness.
    fn bracket(n: usize, glue_strength: f64) -> (FractureWorld, f64) {
        let (side, density) = (0.2, 2400.0);
        let mass = density * side * side * side;
        let inv_inertia = 6.0 / (mass * side * side);
        let half = side / 2.0;
        let pieces = (0..n)
            .map(|k| FracturePiece {
                piece_id: k as i64,
                pose: Se3::from_translation([k as f64 * side, 50.0, 0.0]),
                vel: [0.0; 3],
                omega: [0.0; 3],
                mass,
                inv_mass: if k == 0 { 0.0 } else { 1.0 / mass },
                inv_inertia_local: [if k == 0 { 0.0 } else { inv_inertia }; 3],
                bounding_radius: side,
                local_vertices: vec![[-half; 3], [half; 3]],
            })
            .collect();
        let config = FractureSimConfig {
            density,
            glue_strength,
            ..Default::default()
        };
        let area = side * side;
        let bonds = (1..n)
            .map(|k| GlueBond {
                body_a: k - 1,
                body_b: k,
                piece_a: k as i64 - 1,
                piece_b: k as i64,
                local_anchor_a: [half, 0.0, 0.0],
                local_anchor_b: [-half, 0.0, 0.0],
                rest_rel_rot: Quat::IDENTITY,
                contact_area: area,
                break_impulse: glue_strength * area,
                intact: true,
            })
            .collect();
        let hanging = (n - 1) as f64;
        let shear = hanging * mass * -config.gravity[1];
        let moment = shear * hanging * half;
        let radius = (area / std::f64::consts::PI).sqrt();
        let stress = shear / area + 4.0 * moment / (area * radius);
        (FractureWorld::from_parts(config, pieces, bonds), stress)
    }

    #[test]
    fn long_bracket_carries_its_whole_weight_to_the_wall() {
        for n in [5, 60, 200, 400] {
            let (_, stress) = bracket(n, 1.0);
            let dt = DEFAULT_STEP_FLICKS as f64 / FLICKS_PER_SECOND as f64;

            // Glue twice as strong as needed: it holds, and says it is half used.
            let (mut world, _) = bracket(n, 2.0 * stress * dt);
            let report = world.solve_static_equilibrium();
            assert!(
                (report.max_stress_ratio - 0.5).abs() < 1e-3,
                "{n} blocks: the wall carries half of what its glue can, got {report:?}"
            );
            assert_eq!(report.locked_pieces, n, "{n} blocks: {report:?}");

            // Glue half as strong as needed: it breaks at the wall.
            let (mut world, _) = bracket(n, 0.5 * stress * dt);
            let report = world.solve_static_equilibrium();
            assert!(report.bonds_broken > 0, "{n} blocks: {report:?}");
            assert!(!world.bonds[0].intact, "{n} blocks: {report:?}");
        }
    }

    #[test]
    fn cluster_whose_stresses_cannot_be_solved_is_not_called_stable() {
        let (mut world, _) = bracket(5, 1.0);
        world.config.youngs_modulus = f64::MAX;
        let report = world.solve_static_equilibrium();
        assert_eq!(report.unresolved_clusters, 1, "{report:?}");
        assert_eq!(report.locked_pieces, 0, "{report:?}");
        assert_eq!(report.bonds_broken, 0, "{report:?}");
    }

    #[test]
    fn runtime_impact_fracture_conserves_mass_and_splits_shard() {
        let cube = seed_box([1.0, 1.0, 1.0], [1, 1, 1]).unwrap();
        let frac =
            voronoi_fracture(&cube, &[[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0]], "inside").unwrap();
        let split = frac.geo.split_by_prim_int_attr("piece").unwrap();
        let mut world =
            FractureWorld::from_fracture_result(&frac, FractureSimConfig::default()).unwrap();
        let orig_mass: f64 = world.pieces.iter().map(|p| p.mass).sum();

        // Build COM-local geometry for piece 0.
        let p0 = &world.pieces[0];
        let mut local_geo = split.get(&p0.piece_id).unwrap().clone();
        for pos in &mut local_geo.positions {
            *pos = sub3(*pos, p0.pose.trans);
        }
        let target_world = p0.pose.trans;
        let sub_count = world
            .impact_fracture_piece(0, &local_geo, target_world, 6, 0.25)
            .expect("runtime secondary fracture must succeed");
        assert!(sub_count >= 5, "expected >= 5 sub-shards, got {sub_count}");
        let new_mass: f64 = world.pieces.iter().map(|p| p.mass).sum();
        assert!(
            (new_mass - orig_mass).abs() < 1e-2,
            "runtime impact fracture must conserve total mass: orig={orig_mass}, new={new_mass}"
        );
    }

    #[test]
    fn fracture_equilibrium_with_spd_preconditioner_matches_default() {
        use crate::accel::{
            PhysicsAccelerator, PhysicsGraph, SimSolveResult, SolverBackendKind, SolverDescriptor,
            SpdOperator,
        };

        struct Diag6Spd(Vec<f64>);
        impl SpdOperator for Diag6Spd {
            fn apply_spd(&self, r: &[f64], z_out: &mut [f64]) -> SimSolveResult<()> {
                for (z, (&ri, &di)) in z_out.iter_mut().zip(r.iter().zip(&self.0)) {
                    *z = ri * di;
                }
                Ok(())
            }
        }

        struct MockFractureAccel;
        impl PhysicsAccelerator for MockFractureAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.fracture.diag6".into(),
                    name: "MockFractureDiag6".into(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0.1.0".into(),
                }
            }
            fn build_graph_preconditioner(
                &self,
                graph: &PhysicsGraph,
                _g_phys: &[[f32; 3]],
                _g_ang: Option<&[[f32; 3]]>,
            ) -> Option<SimSolveResult<Box<dyn SpdOperator>>> {
                let mut inv_d = Vec::with_capacity(graph.num_nodes * 6);
                if let Some(d6) = &graph.d_phys6 {
                    for mat in d6 {
                        for k in 0..6 {
                            let diag = f64::from(mat[k * 6 + k]).max(1e-6);
                            inv_d.push(1.0 / diag);
                        }
                    }
                } else {
                    for mat in &graph.d_phys {
                        for k in 0..3 {
                            let diag = f64::from(mat[k * 3 + k]).max(1e-6);
                            inv_d.push(1.0 / diag);
                        }
                    }
                }
                Some(Ok(Box::new(Diag6Spd(inv_d))))
            }
        }

        let (_, stress) = bracket(6, 1.0);
        let dt = DEFAULT_STEP_FLICKS as f64 / FLICKS_PER_SECOND as f64;
        let (mut world_default, _) = bracket(6, 2.0 * stress * dt);
        let mut world_accel = world_default.clone();

        let rep_default = world_default.solve_static_equilibrium();
        let accel = MockFractureAccel;
        let builder = |graph: &PhysicsGraph, g_phys: &[[f32; 3]]| -> Option<Box<dyn SpdOperator>> {
            accel
                .build_graph_preconditioner(graph, g_phys, None)
                .and_then(Result::ok)
        };
        let rep_accel = world_accel.solve_static_equilibrium_with_preconditioner(Some(&builder));

        assert_eq!(rep_accel.grounded_clusters, rep_default.grounded_clusters);
        assert_eq!(rep_accel.locked_pieces, rep_default.locked_pieces);
        assert_eq!(rep_accel.bonds_broken, rep_default.bonds_broken);
        assert_eq!(rep_accel.unresolved_clusters, 0);
        assert!(
            (rep_accel.max_stress_ratio - rep_default.max_stress_ratio).abs() < 1e-5,
            "preconditioned fracture equilibrium diverged: accel={} default={}",
            rep_accel.max_stress_ratio,
            rep_default.max_stress_ratio
        );

        let bonds_before = world_accel.intact_bond_count();
        for _ in 0..8 {
            world_accel.step_with_accelerator(&accel);
        }
        assert_eq!(world_accel.intact_bond_count(), bonds_before);
        assert!(world_accel
            .pieces
            .iter()
            .all(|p| p.pose.trans.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn a_wrong_model_breaks_no_glue_and_leaves_no_stress_unfound() {
        let (_, stress) = bracket(24, 1.0);
        let dt = DEFAULT_STEP_FLICKS as f64 / FLICKS_PER_SECOND as f64;
        let (world, _) = bracket(24, 2.0 * stress * dt);
        let right = world.clone().solve_static_equilibrium();
        assert_eq!((right.unresolved_clusters, right.bonds_broken), (0, 0));
        for wrong in crate::accel::wrong::EACH {
            use crate::accel::PhysicsAccelerator;
            let builder = |graph: &crate::accel::PhysicsGraph, g: &[[f32; 3]]| {
                wrong
                    .build_graph_preconditioner(graph, g, None)
                    .and_then(Result::ok)
            };
            let report = world
                .clone()
                .solve_static_equilibrium_with_preconditioner(Some(&builder));
            assert_eq!(report.unresolved_clusters, 0, "{wrong:?}");
            assert_eq!(report.bonds_broken, 0, "{wrong:?}");
            assert_eq!(report.locked_pieces, right.locked_pieces, "{wrong:?}");
            let off = (report.max_stress_ratio - right.max_stress_ratio).abs();
            assert!(off < 1e-3, "{wrong:?}: {report:?}");
        }
    }
}
