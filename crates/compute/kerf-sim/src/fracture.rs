//! Houdini RBD Fracture & Breakable Glue Constraint Network solver.
//!
//! Bridges Phase 1's [`kerf_geom::sop::FractureResult`] (watertight Voronoi shards + surviving
//! shared-interface [`kerf_geom::sop::FractureConstraint`] network) directly into a deterministic
//! fixed-step $SE(3)$ rigid-body destruction simulation:
//! - Exact polyhedral mass, center of mass, and diagonal inertia tensor via the Divergence Theorem
//!   (Mirtich 1996).
//! - Area-scaled breakable [`GlueBond`] constraints enforcing both anchor position and relative
//!   orientation ($SO(3)$) via XPBD until stress/impulse exceeds `tensile_strength * contact_area`.
//! - Polyhedral vertex-plane floor/wall contacts with Coulomb friction and restitution, generating
//!   realistic tumbling torque on shattered shards.
//! - Deterministic [`BreakEvent`] log recording the exact tick, anchor, and impulse of every bond
//!   fracture for audio cues, debris emission, and inverse directing.

use kerf_geom::bvh::try_unit3;
use kerf_geom::geo::GeoTable;
use kerf_geom::lie::{Quat, Se3};
use kerf_geom::sop::FractureResult;
use kerf_model::time::FLICKS_PER_SECOND;
use kerf_model::Time;

use crate::world::DEFAULT_STEP_FLICKS;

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

/// Compute exact polyhedral volume, center of mass, mass, and diagonal inertia tensor of a
/// closed outward-wound [`GeoTable`] via the Divergence Theorem (Mirtich 1996).
pub fn polyhedral_mass_properties(geo: &GeoTable, density: f64) -> PolyhedralInertia {
    let tris = geo.triangulate_point_indices();
    let mut vol6 = 0.0;
    let mut com_num = [0.0; 3];
    for [i0, i1, i2] in &tris {
        let a = geo.positions[*i0 as usize];
        let b = geo.positions[*i1 as usize];
        let c = geo.positions[*i2 as usize];
        let dv6 = dot3(a, cross3(b, c));
        vol6 += dv6;
        com_num = add3(com_num, mul3(add3(add3(a, b), c), dv6));
    }
    let volume = (vol6 / 6.0).abs();
    let com = if vol6.abs() > 1e-12 {
        mul3(com_num, 1.0 / (4.0 * vol6))
    } else if !geo.positions.is_empty() {
        let sum = geo.positions.iter().fold([0.0; 3], |acc, &p| add3(acc, p));
        mul3(sum, 1.0 / geo.positions.len() as f64)
    } else {
        [0.0; 3]
    };

    let mass = (volume * density.max(1e-6)).max(1e-6);

    // Exact diagonal second moments via tetrahedral decomposition about COM:
    // For tetrahedron (0, a, b, c) with signed mass dm:
    // int x^2 dm = dm / 10 * (a.x^2 + b.x^2 + c.x^2 + a.x*b.x + b.x*c.x + c.x*a.x).
    let mut second = [0.0; 3];
    for [i0, i1, i2] in &tris {
        let a = sub3(geo.positions[*i0 as usize], com);
        let b = sub3(geo.positions[*i1 as usize], com);
        let c = sub3(geo.positions[*i2 as usize], com);
        let dv = dot3(a, cross3(b, c)) / 6.0;
        let dm = dv * density.max(1e-6);
        for k in 0..3 {
            let s =
                a[k] * a[k] + b[k] * b[k] + c[k] * c[k] + a[k] * b[k] + b[k] * c[k] + c[k] * a[k];
            second[k] += dm * s / 10.0;
        }
    }
    let mut max_r2 = 0.0f64;
    for &p in &geo.positions {
        let d = sub3(p, com);
        max_r2 = max_r2.max(dot3(d, d));
    }
    let r = max_r2.sqrt().max(1e-4);
    let min_i = (0.1 * mass * r * r).max(1e-8);
    let ixx = (second[1] + second[2]).abs().max(min_i);
    let iyy = (second[0] + second[2]).abs().max(min_i);
    let izz = (second[0] + second[1]).abs().max(min_i);

    PolyhedralInertia {
        volume,
        mass,
        center_of_mass: com,
        inertia_diag: [ixx, iyy, izz],
        bounding_radius: r,
    }
}

impl FractureWorld {
    /// Build a runnable RBD fracture simulation directly from Phase 1's [`FractureResult`].
    pub fn from_fracture_result(res: &FractureResult, config: FractureSimConfig) -> Option<Self> {
        let split = res.geo.split_by_prim_int_attr("piece").ok()?;
        let mut pieces = Vec::with_capacity(split.len());
        let mut id_to_idx = std::collections::HashMap::with_capacity(split.len());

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

        Some(Self {
            time: Time::ZERO,
            config,
            pieces,
            bonds,
            planes: Vec::new(),
            break_events: Vec::new(),
        })
    }

    /// Add a static planar collider (e.g. ground floor at `y = 0`, normal `[0, 1, 0]`).
    pub fn add_plane(&mut self, point: [f64; 3], normal: [f64; 3]) {
        if let Some(n) = try_unit3(normal) {
            self.planes.push(FracturePlane { point, normal: n });
        }
    }

    /// Pin a specific shard (making it static/kinematic, e.g. wall base anchored to ground).
    pub fn pin_piece(&mut self, body_idx: usize) {
        if let Some(p) = self.pieces.get_mut(body_idx) {
            p.inv_mass = 0.0;
            p.inv_inertia_local = [0.0; 3];
            p.vel = [0.0; 3];
            p.omega = [0.0; 3];
        }
    }

    /// Apply a localized impact impulse (e.g. projectile strike or shockwave) to shards within
    /// `radius` of `impact_point`, weighted linearly by proximity.
    pub fn apply_impact_impulse(&mut self, impact_point: [f64; 3], radius: f64, impulse: [f64; 3]) {
        let r = radius.max(1e-6);
        for p in &mut self.pieces {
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
            }
        }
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

    /// Advance the fracture world by one deterministic fixed step (`config.step_flicks`).
    pub fn step(&mut self) {
        let dt = self.config.step_flicks as f64 / FLICKS_PER_SECOND as f64;
        if !(dt.is_finite() && dt > 0.0) {
            return;
        }
        let lin_damp = (-self.config.linear_damping.max(0.0) * dt).exp();
        let ang_damp = (-self.config.angular_damping.max(0.0) * dt).exp();

        let n = self.pieces.len();
        let mut prev_poses = Vec::with_capacity(n);

        // 1. Symplectic prediction on SE(3).
        for p in &mut self.pieces {
            prev_poses.push(p.pose);
            if p.inv_mass <= 0.0 {
                continue;
            }
            p.vel = mul3(add3(p.vel, mul3(self.config.gravity, dt)), lin_damp);
            p.omega = mul3(p.omega, ang_damp);
            p.pose.trans = add3(p.pose.trans, mul3(p.vel, dt));
            let w_mag = len3(p.omega);
            if w_mag > 1e-12 {
                let dq = Quat::from_axis_angle(mul3(p.omega, 1.0 / w_mag), w_mag * dt);
                p.pose.rot = (dq * p.pose.rot).normalized();
            }
        }

        // 2. XPBD Glue Bond constraint projection + break threshold check.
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
                let pa = &self.pieces[a];
                let pb = &self.pieces[b];
                if pa.inv_mass <= 0.0 && pb.inv_mass <= 0.0 {
                    continue;
                }

                // Positional glue at shared Voronoi anchor.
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
                        let imp = d_lambda / dt;
                        bond_impulse_acc[bi] += imp;
                        let p_vec = mul3(dir, d_lambda);
                        apply_positional_impulse(&mut self.pieces[a], r_a, p_vec);
                        apply_positional_impulse(&mut self.pieces[b], r_b, mul3(p_vec, -1.0));
                    }
                }

                // Angular glue preserving relative orientation rest_rel_rot.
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
            for p in &mut self.pieces {
                if p.inv_mass <= 0.0 {
                    continue;
                }
                for plane in &self.planes {
                    // Quick bounding-sphere cull.
                    let center_d = dot3(sub3(p.pose.trans, plane.point), plane.normal);
                    if center_d > p.bounding_radius + 1e-6 {
                        continue;
                    }
                    // Find deepest penetrating shard vertex.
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
                            let p_vec = mul3(plane.normal, d_lambda);
                            apply_positional_impulse(p, deepest_r, p_vec);
                        }
                    }
                }
            }
            // 3b. Pairwise shard-to-shard XPBD positional separation for unbonded shards.
            for i in 0..n {
                for j in (i + 1)..n {
                    if self.pieces[i].inv_mass <= 0.0 && self.pieces[j].inv_mass <= 0.0 {
                        continue;
                    }
                    let bonded = self.bonds.iter().any(|b| {
                        b.intact
                            && ((b.body_a == i && b.body_b == j)
                                || (b.body_a == j && b.body_b == i))
                    });
                    if bonded {
                        continue;
                    }
                    let delta = sub3(self.pieces[j].pose.trans, self.pieces[i].pose.trans);
                    let dist = len3(delta);
                    let min_sep =
                        0.65 * (self.pieces[i].bounding_radius + self.pieces[j].bounding_radius);
                    if dist < min_sep {
                        let normal = if dist > 1e-10 {
                            mul3(delta, 1.0 / dist)
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        let pen = min_sep - dist;
                        let w_sum = self.pieces[i].inv_mass + self.pieces[j].inv_mass;
                        if w_sum > 1e-15 {
                            let corr = pen / w_sum;
                            let wi = self.pieces[i].inv_mass;
                            let wj = self.pieces[j].inv_mass;
                            self.pieces[i].pose.trans =
                                sub3(self.pieces[i].pose.trans, mul3(normal, corr * wi));
                            self.pieces[j].pose.trans =
                                add3(self.pieces[j].pose.trans, mul3(normal, corr * wj));
                        }
                    }
                }
            }
        }

        // 4. Derive velocities from XPBD position/orientation updates.
        let inv_dt = 1.0 / dt;
        for (i, p) in self.pieces.iter_mut().enumerate() {
            if p.inv_mass <= 0.0 {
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

            // Velocity-level Coulomb friction & restitution at active plane contacts.
            for plane in &self.planes {
                let center_d = dot3(sub3(p.pose.trans, plane.point), plane.normal);
                if center_d > p.bounding_radius + 1e-4 {
                    continue;
                }
                let mut deepest_d = 1e-4f64;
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

                            // Coulomb tangential friction impulse.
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

        // 4b. Velocity-level restitution & Coulomb friction for colliding unbonded shard pairs.
        for i in 0..n {
            for j in (i + 1)..n {
                let wi = self.pieces[i].inv_mass;
                let wj = self.pieces[j].inv_mass;
                let w_sum = wi + wj;
                if w_sum <= 1e-15 {
                    continue;
                }
                let bonded = self.bonds.iter().any(|b| {
                    b.intact
                        && ((b.body_a == i && b.body_b == j) || (b.body_a == j && b.body_b == i))
                });
                if bonded {
                    continue;
                }
                let delta = sub3(self.pieces[j].pose.trans, self.pieces[i].pose.trans);
                let dist = len3(delta);
                let min_sep =
                    0.65 * (self.pieces[i].bounding_radius + self.pieces[j].bounding_radius) + 1e-4;
                if dist < min_sep {
                    let normal = if dist > 1e-10 {
                        mul3(delta, 1.0 / dist)
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let v_rel = sub3(self.pieces[j].vel, self.pieces[i].vel);
                    let vn = dot3(v_rel, normal);
                    if vn < 0.0 {
                        let e = if -vn > 0.2 {
                            self.config.restitution
                        } else {
                            0.0
                        };
                        let jn = -(1.0 + e) * vn / w_sum;
                        let imp_n = mul3(normal, jn);
                        self.pieces[i].vel = sub3(self.pieces[i].vel, mul3(imp_n, wi));
                        self.pieces[j].vel = add3(self.pieces[j].vel, mul3(imp_n, wj));

                        let v_tan = sub3(v_rel, mul3(normal, vn));
                        let vt = len3(v_tan);
                        if vt > 1e-10 && self.config.friction > 0.0 {
                            let t_dir = mul3(v_tan, 1.0 / vt);
                            let jt = (vt / w_sum).min(self.config.friction * jn);
                            let imp_t = mul3(t_dir, jt);
                            self.pieces[i].vel = add3(self.pieces[i].vel, mul3(imp_t, wi));
                            self.pieces[j].vel = sub3(self.pieces[j].vel, mul3(imp_t, wj));
                        }
                    }
                }
            }
        }

        // 5. Evaluate bond breaks and emit deterministic BreakEvents.
        let next_time =
            Time::from_flicks(self.time.flicks().saturating_add(self.config.step_flicks));
        for (bi, bond) in self.bonds.iter_mut().enumerate() {
            if !bond.intact {
                continue;
            }
            if bond_impulse_acc[bi] > bond.break_impulse {
                bond.intact = false;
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
        self.time = next_time;
    }
}

fn effective_inv_mass(p: &FracturePiece, r_world: [f64; 3], dir: [f64; 3]) -> f64 {
    if p.inv_mass <= 0.0 {
        return 0.0;
    }
    let rxn = cross3(r_world, dir);
    let rxn_loc = p.pose.rot.conjugate().rotate_vec(rxn);
    let rot_term = rxn_loc[0] * rxn_loc[0] * p.inv_inertia_local[0]
        + rxn_loc[1] * rxn_loc[1] * p.inv_inertia_local[1]
        + rxn_loc[2] * rxn_loc[2] * p.inv_inertia_local[2];
    p.inv_mass + rot_term
}

fn angular_inv_inertia(p: &FracturePiece, axis_world: [f64; 3]) -> f64 {
    if p.inv_mass <= 0.0 {
        return 0.0;
    }
    let ax_loc = p.pose.rot.conjugate().rotate_vec(axis_world);
    ax_loc[0] * ax_loc[0] * p.inv_inertia_local[0]
        + ax_loc[1] * ax_loc[1] * p.inv_inertia_local[1]
        + ax_loc[2] * ax_loc[2] * p.inv_inertia_local[2]
}

fn apply_positional_impulse(p: &mut FracturePiece, r_world: [f64; 3], p_vec: [f64; 3]) {
    if p.inv_mass <= 0.0 {
        return;
    }
    p.pose.trans = add3(p.pose.trans, mul3(p_vec, p.inv_mass));
    let tau = cross3(r_world, p_vec);
    apply_angular_correction(p, tau);
}

fn apply_angular_correction(p: &mut FracturePiece, tau_world: [f64; 3]) {
    if p.inv_mass <= 0.0 {
        return;
    }
    let tau_loc = p.pose.rot.conjugate().rotate_vec(tau_world);
    let dtheta_loc = [
        tau_loc[0] * p.inv_inertia_local[0],
        tau_loc[1] * p.inv_inertia_local[1],
        tau_loc[2] * p.inv_inertia_local[2],
    ];
    let dtheta = p.pose.rot.rotate_vec(dtheta_loc);
    let mag = len3(dtheta);
    if mag > 1e-12 {
        let dq = Quat::from_axis_angle(mul3(dtheta, 1.0 / mag), mag);
        p.pose.rot = (dq * p.pose.rot).normalized();
    }
}

fn apply_velocity_impulse(p: &mut FracturePiece, r_world: [f64; 3], j_vec: [f64; 3]) {
    if p.inv_mass <= 0.0 {
        return;
    }
    p.vel = add3(p.vel, mul3(j_vec, p.inv_mass));
    let tau = cross3(r_world, j_vec);
    let tau_loc = p.pose.rot.conjugate().rotate_vec(tau);
    let dw_loc = [
        tau_loc[0] * p.inv_inertia_local[0],
        tau_loc[1] * p.inv_inertia_local[1],
        tau_loc[2] * p.inv_inertia_local[2],
    ];
    p.omega = add3(p.omega, p.pose.rot.rotate_vec(dw_loc));
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut world = FractureWorld {
            time: Time::ZERO,
            config: FractureSimConfig {
                gravity: [0.0; 3],
                restitution: 0.8,
                friction: 0.1,
                linear_damping: 0.0,
                angular_damping: 0.0,
                ..Default::default()
            },
            pieces: vec![shard(0, -0.06, 3.0), shard(1, 0.06, -3.0)],
            bonds: Vec::new(),
            planes: Vec::new(),
            break_events: Vec::new(),
        };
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
            "colliding shards must rebound apart: v0={:?}, v1={:?}",
            world.pieces[0].vel,
            world.pieces[1].vel
        );
    }
}
