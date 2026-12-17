//! Unified Two-Way Multiphysics Coupling Bridge connecting articulated robots & rigid bodies
//! bidirectionally with MLS-MPM continuums, Eulerian MAC fluids, IPC deformable cloth, and 1D
//! Cosserat rods via a shared dynamic SDF + surface velocity field ([`DynamicSolid`]).
//!
//! **Newton's 3rd Law & Momentum Consistency:**
//! Every continuum/deformable interaction computes the exact discrete momentum change
//! $\Delta p_{\mathrm{mat}}$ imparted to the material (MPM grid node, fluid cell, cloth vertex,
//! or rod node) by a moving solid boundary $(x, \phi, n, v_{\mathrm{surf}})$ and injects the
//! equal-and-opposite reaction impulse $\Delta p_{\mathrm{solid}} = -\Delta p_{\mathrm{mat}}$
//! and moment $\Delta L_{\mathrm{solid}} = (x - p_{\mathrm{solid}}) \times \Delta p_{\mathrm{solid}}$
//! back into the rigid body or Featherstone ABA articulation link wrench.
//!
//! For rigid-to-cloth port constraints requiring exact discrete passivity, this module complements
//! [`crate::port_hamiltonian::CoupledPhsWorld`] with unilateral dynamic-SDF contact and volumetric
//! MPM/fluid/rod two-way exchange.

use std::sync::Arc;

use kerf_geom::lie::{Quat, Se3, Twist};
use kerf_geom::skel::LinkShape;
use kerf_geom::vdb::SparseSdf;

use crate::articulation::{ArticulationState, SpatialVec};
use crate::fluid::{FluidEmitter, FluidGrid};
use crate::mpm::MpmSolver;
use crate::rod::CosseratRod;
use crate::surface::{SurfaceMeshSpec, SurfaceState};
use crate::world::{Collider, RigidBody};

/// Which physical body owns a [`DynamicSolid`] so reaction wrenches route back accurately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolidOwner {
    /// Dynamic or static rigid body at index in [`CoupledMultiphysicsWorld::rigid_bodies`].
    RigidBody(usize),
    /// Link `link` of articulation `articulation` in [`CoupledMultiphysicsWorld::articulations`].
    ArticulationLink { articulation: usize, link: usize },
    /// Scripted/kinematic solid that still records its reaction wrench without integrating motion.
    Kinematic(usize),
}

/// Geometry representation of a moving solid boundary (analytic primitives, hollow cup, or
/// Layer-0 [`SparseSdf`]).
#[derive(Clone, Debug)]
pub enum SolidGeometry {
    Sphere {
        radius: f64,
    },
    Box {
        half_extents: [f64; 3],
    },
    Capsule {
        radius: f64,
        length: f64,
    },
    /// Open-top hollow cylindrical cup aligned with local `+Y` (base at `y = 0`, rim at `y = height`).
    Cup {
        outer_radius: f64,
        inner_radius: f64,
        height: f64,
        bottom_thickness: f64,
    },
    /// Arbitrary watertight solid represented by a Layer-0 narrow-band [`SparseSdf`].
    SparseSdf(Arc<SparseSdf>),
}

impl SolidGeometry {
    /// Signed distance $\phi(p)$ (`< 0` inside solid) and outward unit normal in local body space.
    pub fn sample_local(&self, p: [f64; 3]) -> (f64, [f64; 3]) {
        match self {
            Self::Sphere { radius } => {
                let d = len3(p);
                let n = if d > 1e-12 {
                    mul3(p, 1.0 / d)
                } else {
                    [0.0, 1.0, 0.0]
                };
                (d - *radius, n)
            }
            Self::Box { half_extents: h } => {
                let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
                let out_v = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
                let out_d = len3(out_v);
                let in_d = q[0].max(q[1]).max(q[2]).min(0.0);
                let phi = out_d + in_d;
                let n = if out_d > 1e-12 {
                    [
                        (out_v[0] / out_d).copysign(p[0]),
                        (out_v[1] / out_d).copysign(p[1]),
                        (out_v[2] / out_d).copysign(p[2]),
                    ]
                } else if q[0] >= q[1] && q[0] >= q[2] {
                    [if p[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0]
                } else if q[1] >= q[2] {
                    [0.0, if p[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0]
                } else {
                    [0.0, 0.0, if p[2] >= 0.0 { 1.0 } else { -1.0 }]
                };
                (phi, n)
            }
            Self::Capsule { radius, length } => {
                let half = 0.5 * length.max(0.0);
                let cz = p[2].clamp(-half, half);
                let diff = [p[0], p[1], p[2] - cz];
                let d = len3(diff);
                let n = if d > 1e-12 {
                    mul3(diff, 1.0 / d)
                } else {
                    [0.0, 1.0, 0.0]
                };
                (d - *radius, n)
            }
            Self::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            } => {
                let phi = cup_sdf(p, *outer_radius, *inner_radius, *height, *bottom_thickness);
                // Central-difference gradient for smooth exact normal on walls, rim, and interior.
                let eps = 1e-4;
                let gx = cup_sdf(
                    [p[0] + eps, p[1], p[2]],
                    *outer_radius,
                    *inner_radius,
                    *height,
                    *bottom_thickness,
                ) - cup_sdf(
                    [p[0] - eps, p[1], p[2]],
                    *outer_radius,
                    *inner_radius,
                    *height,
                    *bottom_thickness,
                );
                let gy = cup_sdf(
                    [p[0], p[1] + eps, p[2]],
                    *outer_radius,
                    *inner_radius,
                    *height,
                    *bottom_thickness,
                ) - cup_sdf(
                    [p[0], p[1] - eps, p[2]],
                    *outer_radius,
                    *inner_radius,
                    *height,
                    *bottom_thickness,
                );
                let gz = cup_sdf(
                    [p[0], p[1], p[2] + eps],
                    *outer_radius,
                    *inner_radius,
                    *height,
                    *bottom_thickness,
                ) - cup_sdf(
                    [p[0], p[1], p[2] - eps],
                    *outer_radius,
                    *inner_radius,
                    *height,
                    *bottom_thickness,
                );
                (phi, normalize_or([gx, gy, gz], [0.0, 1.0, 0.0]))
            }
            Self::SparseSdf(sdf) => {
                let phi = sdf.sample(p);
                let grad = sdf.gradient(p);
                (phi, normalize_or(grad, [0.0, 1.0, 0.0]))
            }
        }
    }
}

/// Analytical SDF for an open-top cylindrical cup (CSG difference: outer cylinder minus inner cavity).
#[inline]
fn cup_sdf(p: [f64; 3], r_out: f64, r_in: f64, height: f64, bottom: f64) -> f64 {
    let r_xz = (p[0] * p[0] + p[2] * p[2]).sqrt();
    // Outer cylinder: r <= r_out, 0 <= y <= height
    let d_out_r = r_xz - r_out;
    let d_out_y = (p[1] - height).max(-p[1]);
    let d_outer = (d_out_r.max(0.0).hypot(d_out_y.max(0.0))) + d_out_r.max(d_out_y).min(0.0);

    // Inner open-top cavity: r <= r_in, y >= bottom (extends open above y = height)
    let d_in_r = r_xz - r_in;
    let d_in_y = bottom - p[1];
    let d_cavity = (d_in_r.max(0.0).hypot(d_in_y.max(0.0))) + d_in_r.max(d_in_y).min(0.0);

    // Solid cup = outer \ cavity => max(d_outer, -d_cavity)
    d_outer.max(-d_cavity)
}

/// Sampled signed-distance + rigid surface velocity query at a world point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidSample {
    /// Signed distance (`< 0` inside solid).
    pub phi: f64,
    /// Unit outward surface normal in world coordinates.
    pub normal: [f64; 3],
    /// Exact rigid-body surface velocity $v + \omega \times (x - t)$ in world coordinates.
    pub surface_vel: [f64; 3],
}

/// One moving solid participating in two-way multiphysics coupling.
#[derive(Clone, Debug)]
pub struct DynamicSolid {
    pub owner: SolidOwner,
    pub geometry: SolidGeometry,
    pub pose: Se3,
    pub twist: Twist,
    pub friction: f64,
    /// Aerodynamic drag coefficient used by Eulerian [`FluidGrid`] coupling.
    pub drag_coeff: f64,
}

impl DynamicSolid {
    /// Query signed distance, outward unit normal, and exact moving surface velocity at `world_p`.
    #[inline]
    pub fn query(&self, world_p: [f64; 3]) -> SolidSample {
        let local_p = self.pose.inverse().apply_point(world_p);
        let (phi, n_local) = self.geometry.sample_local(local_p);
        let normal = self.pose.rot.rotate_vec(n_local);
        let r = sub3(world_p, self.pose.trans);
        let surface_vel = add3(self.twist.v, cross3(self.twist.omega, r));
        SolidSample {
            phi,
            normal,
            surface_vel,
        }
    }

    /// Conservative world-space AABB `(min, max)` enclosing the solid expanded by `margin`,
    /// enabling $O(\text{local\_cells})$ broadphase culling in MPM and Eulerian fluid loops.
    pub fn world_aabb(&self, margin: f64) -> Option<([f64; 3], [f64; 3])> {
        let m = margin.max(0.0);
        let (local_lo, local_hi) = match &self.geometry {
            SolidGeometry::Sphere { radius } => {
                let r = radius.abs() + m;
                ([-r, -r, -r], [r, r, r])
            }
            SolidGeometry::Box { half_extents: h } => (
                [-(h[0].abs() + m), -(h[1].abs() + m), -(h[2].abs() + m)],
                [h[0].abs() + m, h[1].abs() + m, h[2].abs() + m],
            ),
            SolidGeometry::Capsule { radius, length } => {
                let r = radius.abs() + m;
                let hz = 0.5 * length.abs() + r;
                ([-r, -r, -hz], [r, r, hz])
            }
            SolidGeometry::Cup {
                outer_radius,
                height,
                ..
            } => {
                let r = outer_radius.abs() + m;
                ([-r, -m, -r], [r, height.abs() + m, r])
            }
            SolidGeometry::SparseSdf(sdf) => {
                let (lo, hi) = sdf.world_bounds()?;
                (
                    [lo[0] - m, lo[1] - m, lo[2] - m],
                    [hi[0] + m, hi[1] + m, hi[2] + m],
                )
            }
        };
        // Transform all 8 local AABB corners into world space for an exact rotated conservative AABB.
        let mut wlo = [f64::INFINITY; 3];
        let mut whi = [f64::NEG_INFINITY; 3];
        for sx in [local_lo[0], local_hi[0]] {
            for sy in [local_lo[1], local_hi[1]] {
                for sz in [local_lo[2], local_hi[2]] {
                    let wp = self.pose.apply_point([sx, sy, sz]);
                    for k in 0..3 {
                        wlo[k] = wlo[k].min(wp[k]);
                        whi[k] = whi[k].max(wp[k]);
                    }
                }
            }
        }
        Some((wlo, whi))
    }
}

/// Accumulated reaction impulse, wrench, and effective added continuum mass applied TO a
/// [`DynamicSolid`] over one step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolidReaction {
    /// Total linear impulse $\Delta p_{\mathrm{solid}}$ (N·s) in world frame.
    pub linear_impulse: [f64; 3],
    /// Total angular impulse $\Delta L_{\mathrm{solid}}$ (N·m·s) about `solid.pose.trans`.
    pub angular_impulse: [f64; 3],
    /// Number of active continuum/deformable sample contacts recorded this step.
    pub contact_samples: usize,
    /// Effective continuum added mass $m_{\mathrm{added}}$ (kg) contacted this step, used for
    /// Robin Added-Mass Impedance Stabilization (Causin–Gerbeau–Nobile 2005) on light bodies.
    pub added_mass: f64,
}

impl SolidReaction {
    /// Record an impulse `imp` (N·s) acting on the solid at `world_point` (about `solid_origin`).
    #[inline]
    pub fn add_impulse_at(&mut self, world_point: [f64; 3], solid_origin: [f64; 3], imp: [f64; 3]) {
        self.add_impulse_with_mass(world_point, solid_origin, imp, 0.0);
    }

    /// Record an impulse `imp` (N·s) together with the contacted continuum/cloth parcel mass
    /// `contact_mass` (kg) contributing to Robin added-mass impedance stabilization.
    #[inline]
    pub fn add_impulse_with_mass(
        &mut self,
        world_point: [f64; 3],
        solid_origin: [f64; 3],
        imp: [f64; 3],
        contact_mass: f64,
    ) {
        self.linear_impulse = add3(self.linear_impulse, imp);
        let r = sub3(world_point, solid_origin);
        self.angular_impulse = add3(self.angular_impulse, cross3(r, imp));
        self.contact_samples += 1;
        if contact_mass.is_finite() && contact_mass > 0.0 {
            self.added_mass += contact_mass;
        }
    }

    /// Convert accumulated impulse over `dt` into a world-space spatial wrench `[tx, ty, tz, fx, fy, fz]`.
    #[inline]
    pub fn to_world_wrench(&self, dt: f64) -> SpatialVec {
        let inv_dt = if dt > 1e-12 { 1.0 / dt } else { 0.0 };
        [
            self.angular_impulse[0] * inv_dt,
            self.angular_impulse[1] * inv_dt,
            self.angular_impulse[2] * inv_dt,
            self.linear_impulse[0] * inv_dt,
            self.linear_impulse[1] * inv_dt,
            self.linear_impulse[2] * inv_dt,
        ]
    }
}

/// Per-step diagnostic & Newton 3rd-law conservation audit returned by [`CoupledMultiphysicsWorld::step`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CouplingStepReport {
    /// Sum of linear impulse deltas across MPM grid + solids (`~0` by Newton's 3rd Law).
    pub mpm_momentum_residual: f64,
    /// Total reaction impulse magnitude transferred from MPM to solids (N·s).
    pub mpm_to_solid_impulse_norm: f64,
    /// Total reaction impulse magnitude transferred from Eulerian fluid to solids (N·s).
    pub fluid_to_solid_impulse_norm: f64,
    /// Total reaction impulse magnitude transferred from cloth to solids (N·s).
    pub cloth_to_solid_impulse_norm: f64,
    /// Total reaction impulse magnitude transferred from Cosserat rods to solids (N·s).
    pub rod_to_solid_impulse_norm: f64,
    /// Per-solid accumulated reaction wrenches (`owner`, `SolidReaction`) for sensor readout.
    pub reactions: Vec<(SolidOwner, SolidReaction)>,
    /// Unified impulse events emitted during this step for direct Modal Foley synthesis.
    pub impulse_events: Vec<crate::arena::ArenaImpulseEvent>,
}

/// Project relative velocity `v_rel` onto the unilateral separating Coulomb friction cone for
/// outward unit normal `n` and friction coefficient `mu`.
#[inline]
pub(crate) fn project_coulomb_velocity(v_rel: [f64; 3], n: [f64; 3], mu: f64) -> [f64; 3] {
    let vn = dot3(v_rel, n);
    if vn >= 0.0 {
        return v_rel;
    }
    let vt = sub3(v_rel, mul3(n, vn));
    let vt_len = len3(vt);
    let mu = mu.max(0.0);
    if vt_len <= -mu * vn || vt_len <= 1e-12 {
        // Sticking regime: zero relative tangential slip and zero penetration velocity.
        [0.0; 3]
    } else {
        // Sliding regime: reduce tangential slip by `mu * |vn|`.
        let scale = 1.0 + mu * vn / vt_len;
        mul3(vt, scale.max(0.0))
    }
}

/// Two-way couple a DEC cloth [`SurfaceState`] against moving [`DynamicSolid`]s over `dt`,
/// returning exact per-solid reaction impulses (`len == solids.len()`).
pub fn couple_cloth_with_solids(
    spec: &SurfaceMeshSpec,
    state: &mut SurfaceState,
    solids: &[DynamicSolid],
    dt: f64,
    contact_margin: f64,
) -> Vec<SolidReaction> {
    let mut reactions = vec![SolidReaction::default(); solids.len()];
    if solids.is_empty() || !(dt.is_finite() && dt > 0.0) {
        return reactions;
    }
    let area_mass = spec.operator().mass();
    let inv_dt = 1.0 / dt;

    for (vi, pos) in state.positions.iter_mut().enumerate() {
        if spec.pinned.get(vi).copied().unwrap_or(false) {
            continue;
        }
        let m = (spec.area_density * area_mass[vi]).max(1e-6);

        for (si, solid) in solids.iter().enumerate() {
            let sample = solid.query(*pos);
            let pen = contact_margin - sample.phi;
            if pen > 0.0 {
                // Capture `v_before` per solid contact so touching multiple solids in one step
                // strictly conserves momentum without double-counting prior impulses.
                let v_before = state.velocities[vi];
                let dp = mul3(sample.normal, pen);
                *pos = add3(*pos, dp);
                let v_rel = sub3(v_before, sample.surface_vel);
                let v_rel_proj = project_coulomb_velocity(v_rel, sample.normal, solid.friction);
                let v_after = add3(sample.surface_vel, v_rel_proj);
                // Include positional correction velocity impulse for exact discrete momentum transfer.
                let dv_total = add3(sub3(v_after, v_before), mul3(dp, inv_dt));
                state.velocities[vi] = v_after;
                let imp_on_solid = mul3(dv_total, -m);
                reactions[si].add_impulse_at(*pos, solid.pose.trans, imp_on_solid);
                reactions[si].added_mass += m;
            }
        }
    }
    reactions
}

/// Two-way couple a 1D [`CosseratRod`] against moving [`DynamicSolid`]s over `dt`, returning
/// exact per-solid Newton 3rd-law reaction impulses (`len == solids.len()`).
pub fn couple_rod_with_solids(
    rod: &mut CosseratRod,
    solids: &[DynamicSolid],
    dt: f64,
) -> Vec<SolidReaction> {
    let mut reactions = vec![SolidReaction::default(); solids.len()];
    if solids.is_empty() || !(dt.is_finite() && dt > 0.0) {
        return reactions;
    }
    let r = rod.config.radius.max(1e-4);
    let inv_dt = 1.0 / dt;

    for i in 0..rod.positions.len() {
        let wi = rod.inv_masses[i];
        if wi <= 0.0 {
            continue;
        }
        let m = 1.0 / wi;
        for (si, solid) in solids.iter().enumerate() {
            let sample = solid.query(rod.positions[i]);
            let pen = r - sample.phi;
            if pen > 0.0 {
                let v_before = rod.velocities[i];
                let dp = mul3(sample.normal, pen);
                rod.positions[i] = add3(rod.positions[i], dp);
                let v_rel = sub3(v_before, sample.surface_vel);
                let mu = 0.5 * (rod.config.friction + solid.friction);
                let v_rel_proj = project_coulomb_velocity(v_rel, sample.normal, mu);
                let v_after = add3(sample.surface_vel, v_rel_proj);
                let dv_total = add3(sub3(v_after, v_before), mul3(dp, inv_dt));
                rod.velocities[i] = v_after;
                let imp_on_solid = mul3(dv_total, -m);
                reactions[si].add_impulse_at(rod.positions[i], solid.pose.trans, imp_on_solid);
                reactions[si].added_mass += m;
            }
        }
    }
    reactions
}

/// Unified two-way multiphysics orchestrator coupling articulations, rigid bodies, MPM,
/// Eulerian fluid/pyro, deformable cloth, and 1D Cosserat rods through a single dynamic SDF field.
#[derive(Clone, Debug)]
pub struct CoupledMultiphysicsWorld {
    pub articulations: Vec<ArticulationState>,
    pub rigid_bodies: Vec<RigidBody>,
    /// Additional scripted or custom-geometry solids (e.g. hollow `Cup`, `SparseSdf` obstacles).
    pub extra_solids: Vec<DynamicSolid>,
    pub static_colliders: Vec<Collider>,
    pub mpm: Option<MpmSolver>,
    pub fluid: Option<FluidGrid>,
    pub fluid_emitters: Vec<FluidEmitter>,
    pub cloth: Option<(SurfaceMeshSpec, SurfaceState)>,
    pub rods: Vec<CosseratRod>,
    pub gravity: [f64; 3],
    pub cloth_contact_margin: f64,
}

impl Default for CoupledMultiphysicsWorld {
    fn default() -> Self {
        Self {
            articulations: Vec::new(),
            rigid_bodies: Vec::new(),
            extra_solids: Vec::new(),
            static_colliders: Vec::new(),
            mpm: None,
            fluid: None,
            fluid_emitters: Vec::new(),
            cloth: None,
            rods: Vec::new(),
            gravity: [0.0, -9.81, 0.0],
            cloth_contact_margin: 0.015,
        }
    }
}

impl CoupledMultiphysicsWorld {
    /// Gather the current frame's unified [`DynamicSolid`] field from all articulations, rigid
    /// bodies, and custom/SDF solids.
    pub fn build_dynamic_solids(&self) -> Vec<DynamicSolid> {
        let mut solids = Vec::new();
        for (ai, art) in self.articulations.iter().enumerate() {
            for (li, j) in art.skeleton.joints.iter().enumerate() {
                if let Some(col) = j.collider {
                    let link_pose = art.link_poses()[li];
                    let link_twist = art.link_twists()[li];
                    let world_pose = link_pose.compose(&col.local_pose);
                    let r_off = sub3(world_pose.trans, link_pose.trans);
                    let world_twist = Twist::new(
                        link_twist.omega,
                        add3(link_twist.v, cross3(link_twist.omega, r_off)),
                    );
                    let geometry = match col.shape {
                        LinkShape::Sphere { radius } => SolidGeometry::Sphere { radius },
                        LinkShape::Box { half_extents } => SolidGeometry::Box { half_extents },
                        LinkShape::Capsule { radius, length } => {
                            SolidGeometry::Capsule { radius, length }
                        }
                    };
                    solids.push(DynamicSolid {
                        owner: SolidOwner::ArticulationLink {
                            articulation: ai,
                            link: li,
                        },
                        geometry,
                        pose: world_pose,
                        twist: world_twist,
                        friction: col.friction,
                        drag_coeff: 1.0,
                    });
                }
            }
        }
        for (bi, body) in self.rigid_bodies.iter().enumerate() {
            let geometry = match &body.collider {
                Collider::Sphere { radius } => SolidGeometry::Sphere { radius: *radius },
                Collider::Box { half_extents } => SolidGeometry::Box {
                    half_extents: *half_extents,
                },
                Collider::SignedDistanceField(sdf) => SolidGeometry::SparseSdf(Arc::clone(sdf)),
                _ => continue,
            };
            solids.push(DynamicSolid {
                owner: SolidOwner::RigidBody(bi),
                geometry,
                pose: body.pose,
                twist: body.twist,
                friction: body.friction,
                drag_coeff: 1.0,
            });
        }
        solids.extend(self.extra_solids.iter().cloned());
        solids
    }

    /// Advance all active physical subsystems by one coupled step `dt > 0`, enforcing two-way
    /// boundary conditions and returning Newton 3rd-law impulse & conservation telemetry.
    pub fn step(&mut self, dt: f64) -> Result<CouplingStepReport, String> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err("coupled multiphysics step dt must be finite and > 0".to_owned());
        }
        for art in &mut self.articulations {
            art.refresh_kinematics();
        }
        let solids = self.build_dynamic_solids();
        let mut total_reactions = vec![SolidReaction::default(); solids.len()];
        let mut report = CouplingStepReport::default();

        // 1. MPM <-> DynamicSolids two-way coupling
        if let Some(mpm) = &mut self.mpm {
            let (mpm_reactions, residual) = mpm
                .step_coupled(dt, &solids)
                .map_err(|e| format!("coupled MPM step failed: {e}"))?;
            report.mpm_momentum_residual = residual;
            for (acc, r) in total_reactions.iter_mut().zip(mpm_reactions.iter()) {
                acc.linear_impulse = add3(acc.linear_impulse, r.linear_impulse);
                acc.angular_impulse = add3(acc.angular_impulse, r.angular_impulse);
                acc.contact_samples += r.contact_samples;
                acc.added_mass += r.added_mass;
                report.mpm_to_solid_impulse_norm += len3(r.linear_impulse);
            }
        }

        // 2. FluidGrid (Pyro/Smoke/Blast) <-> DynamicSolids two-way coupling
        if let Some(fluid) = &mut self.fluid {
            let fluid_reactions = fluid.step_coupled(&self.fluid_emitters, dt as f32, &solids);
            for (acc, r) in total_reactions.iter_mut().zip(fluid_reactions.iter()) {
                acc.linear_impulse = add3(acc.linear_impulse, r.linear_impulse);
                acc.angular_impulse = add3(acc.angular_impulse, r.angular_impulse);
                acc.contact_samples += r.contact_samples;
                acc.added_mass += r.added_mass;
                report.fluid_to_solid_impulse_norm += len3(r.linear_impulse);
            }
        }

        // 3. Soft-surface / Cloth <-> DynamicSolids two-way coupling via unconditionally stable VBD.
        if let Some((spec, state)) = &mut self.cloth {
            let mut vbd_spec = spec.clone();
            vbd_spec.gravity = self.gravity;
            let _ = crate::surface::solve_surface_vbd(
                &vbd_spec,
                state,
                dt,
                &[],
                crate::surface::VbdConfig {
                    iterations: 6,
                    ..Default::default()
                },
            );
            let cloth_reactions =
                couple_cloth_with_solids(spec, state, &solids, dt, self.cloth_contact_margin);
            for (acc, r) in total_reactions.iter_mut().zip(cloth_reactions.iter()) {
                acc.linear_impulse = add3(acc.linear_impulse, r.linear_impulse);
                acc.angular_impulse = add3(acc.angular_impulse, r.angular_impulse);
                acc.contact_samples += r.contact_samples;
                acc.added_mass += r.added_mass;
                report.cloth_to_solid_impulse_norm += len3(r.linear_impulse);
            }
        }

        // 4. 1D Cosserat Rods <-> DynamicSolids two-way coupling
        for rod in &mut self.rods {
            rod.step(dt, &self.static_colliders);
            let rod_reactions = couple_rod_with_solids(rod, &solids, dt);
            for (acc, r) in total_reactions.iter_mut().zip(rod_reactions.iter()) {
                acc.linear_impulse = add3(acc.linear_impulse, r.linear_impulse);
                acc.angular_impulse = add3(acc.angular_impulse, r.angular_impulse);
                acc.contact_samples += r.contact_samples;
                acc.added_mass += r.added_mass;
                report.rod_to_solid_impulse_norm += len3(r.linear_impulse);
            }
        }

        // 5. Route accumulated reaction wrenches/impulses back into Articulations & RigidBodies
        //    with Scattering / Wave-Variable Robin Impedance Stabilization (Anderson & Spong 1989;
        //    Causin-Gerbeau-Nobile 2005):
        //    - Characteristic Robin impedance `Z = m_added / dt`, damping effective impulse transfer
        //      by `m_solid / (m_solid + m_added)` for BOTH `RigidBody` and `ArticulationLink`.
        //    - Reduces identically to raw Newton impulse when `m_added == 0`, while strictly
        //      preventing added-mass energy blowup when `m_added >> m_solid`.
        for (si, (solid, reaction)) in solids.iter().zip(total_reactions.iter()).enumerate() {
            report.reactions.push((solid.owner, *reaction));
            if reaction.contact_samples == 0 {
                continue;
            }
            let imp_mag = len3(reaction.linear_impulse);
            if imp_mag > 1e-6 {
                let n_dir = mul3(reaction.linear_impulse, 1.0 / imp_mag);
                let (body_a, kind) = match solid.owner {
                    SolidOwner::ArticulationLink { link, .. } => (
                        link as u32,
                        crate::arena::ArenaEventKind::ArticulationContact,
                    ),
                    SolidOwner::RigidBody(bi) => {
                        (bi as u32, crate::arena::ArenaEventKind::ContinuumImpact)
                    }
                    SolidOwner::Kinematic(ki) => {
                        (ki as u32, crate::arena::ArenaEventKind::ContinuumImpact)
                    }
                };
                report.impulse_events.push(crate::arena::ArenaImpulseEvent {
                    time_sec: 0.0,
                    pos: solid.pose.trans,
                    normal: n_dir,
                    impulse_ns: imp_mag,
                    body_a,
                    body_b: si as u32,
                    material_tag: 0,
                    kind,
                });
            }
            let r_char = match solid.geometry {
                SolidGeometry::Sphere { radius } => radius.max(0.02),
                SolidGeometry::Box { half_extents } => {
                    ((half_extents[0] + half_extents[1] + half_extents[2]) / 3.0).max(0.02)
                }
                SolidGeometry::Capsule { radius, length } => (radius + 0.5 * length).max(0.02),
                SolidGeometry::Cup {
                    outer_radius,
                    height,
                    ..
                } => outer_radius.max(0.5 * height).max(0.02),
                SolidGeometry::SparseSdf(_) => 0.1,
            };
            let m_added = reaction.added_mass.max(0.0);
            let i_added = 0.4 * m_added * r_char * r_char;

            match solid.owner {
                SolidOwner::ArticulationLink { articulation, link } => {
                    if let Some(art) = self.articulations.get_mut(articulation) {
                        let m_link = art
                            .skeleton
                            .joints
                            .get(link)
                            .map_or(1.0, |j| j.inertia.mass.max(1e-3));
                        let i_link = (0.4 * m_link * r_char * r_char).max(1e-5);
                        // Robin / wave-variable scattering gain: `alpha = m_link / (m_link + m_added)`
                        // in `(0, 1]`, guaranteeing strictly passive added-mass attenuation.
                        let alpha_lin = m_link / (m_link + m_added);
                        let alpha_ang = i_link / (i_link + i_added);
                        let lin_stab = mul3(reaction.linear_impulse, alpha_lin);
                        let ang_stab = mul3(reaction.angular_impulse, alpha_ang);
                        let link_origin = art.link_poses()[link].trans;
                        let r_shift = sub3(solid.pose.trans, link_origin);
                        let inv_dt = 1.0 / dt;
                        let f = mul3(lin_stab, inv_dt);
                        let t = add3(mul3(ang_stab, inv_dt), cross3(r_shift, f));
                        art.add_external_wrench_world(link, [t[0], t[1], t[2], f[0], f[1], f[2]]);
                    }
                }
                SolidOwner::RigidBody(bi) => {
                    if let Some(body) = self.rigid_bodies.get_mut(bi)
                        && body.is_dynamic()
                    {
                        let m_solid = 1.0 / body.inv_mass;
                        let m_eff = m_solid + m_added;
                        let inv_m_eff = 1.0 / m_eff;
                        body.twist.v = add3(body.twist.v, mul3(reaction.linear_impulse, inv_m_eff));

                        let ang_local =
                            body.pose.rot.inverse().rotate_vec(reaction.angular_impulse);
                        let dw_local = [
                            ang_local[0]
                                / (if body.inv_inertia[0] > 0.0 {
                                    1.0 / body.inv_inertia[0] + i_added
                                } else {
                                    f64::INFINITY
                                }),
                            ang_local[1]
                                / (if body.inv_inertia[1] > 0.0 {
                                    1.0 / body.inv_inertia[1] + i_added
                                } else {
                                    f64::INFINITY
                                }),
                            ang_local[2]
                                / (if body.inv_inertia[2] > 0.0 {
                                    1.0 / body.inv_inertia[2] + i_added
                                } else {
                                    f64::INFINITY
                                }),
                        ];
                        body.twist.omega =
                            add3(body.twist.omega, body.pose.rot.rotate_vec(dw_local));
                    }
                }
                SolidOwner::Kinematic(_) => {}
            }
        }

        // 6. Step articulations & dynamic rigid bodies under gravity, static colliders, and
        //    dynamic rigid-rigid contact pairs.
        for art in &mut self.articulations {
            art.step(dt, &self.static_colliders, &mut self.rigid_bodies);
        }
        let g = self.gravity;
        for body in &mut self.rigid_bodies {
            if !body.is_dynamic() {
                continue;
            }
            body.twist.v = add3(body.twist.v, mul3(g, dt));
            body.pose.trans = add3(body.pose.trans, mul3(body.twist.v, dt));
            let dq = Quat::exp(mul3(body.twist.omega, dt));
            body.pose.rot = (dq * body.pose.rot).normalized();
            for col in &self.static_colliders {
                if let Collider::Plane { normal, offset } = col {
                    let n = normalize_or(*normal, [0.0, 1.0, 0.0]);
                    let r = match body.collider {
                        Collider::Sphere { radius } => radius,
                        Collider::Box { half_extents } => half_extents[1],
                        _ => 0.05,
                    };
                    let dist = dot3(body.pose.trans, n) - *offset;
                    if dist < r {
                        body.pose.trans = add3(body.pose.trans, mul3(n, r - dist));
                        let vn = dot3(body.twist.v, n);
                        if vn < 0.0 {
                            body.twist.v =
                                sub3(body.twist.v, mul3(n, (1.0 + body.restitution) * vn));
                        }
                    }
                }
            }
        }
        resolve_rigid_rigid_contacts(&mut self.rigid_bodies);

        Ok(report)
    }
}

/// Resolve pairwise elastic/frictional contacts between dynamic & static rigid spheres/boxes.
fn resolve_rigid_rigid_contacts(bodies: &mut [RigidBody]) {
    let n = bodies.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let inv_mi = if bodies[i].is_dynamic() {
                bodies[i].inv_mass
            } else {
                0.0
            };
            let inv_mj = if bodies[j].is_dynamic() {
                bodies[j].inv_mass
            } else {
                0.0
            };
            let inv_m_sum = inv_mi + inv_mj;
            if inv_m_sum <= 0.0 {
                continue;
            }
            let r_of = |c: &Collider| match *c {
                Collider::Sphere { radius } => radius,
                Collider::Box { half_extents } => {
                    (half_extents[0] * half_extents[0]
                        + half_extents[1] * half_extents[1]
                        + half_extents[2] * half_extents[2])
                        .sqrt()
                        * 0.65
                }
                _ => 0.0,
            };
            let ri = r_of(&bodies[i].collider);
            let rj = r_of(&bodies[j].collider);
            if ri <= 0.0 || rj <= 0.0 {
                continue;
            }
            let diff = sub3(bodies[j].pose.trans, bodies[i].pose.trans);
            let dist = len3(diff);
            let min_dist = ri + rj;
            if dist < min_dist {
                let normal = normalize_or(diff, [0.0, 1.0, 0.0]);
                let pen = min_dist - dist;
                let corr = mul3(normal, pen / inv_m_sum);
                bodies[i].pose.trans = sub3(bodies[i].pose.trans, mul3(corr, inv_mi));
                bodies[j].pose.trans = add3(bodies[j].pose.trans, mul3(corr, inv_mj));

                let v_rel = sub3(bodies[j].twist.v, bodies[i].twist.v);
                let vn = dot3(v_rel, normal);
                if vn < 0.0 {
                    let e = bodies[i]
                        .restitution
                        .min(bodies[j].restitution)
                        .clamp(0.0, 1.0);
                    let j_imp = -(1.0 + e) * vn / inv_m_sum;
                    let imp = mul3(normal, j_imp);
                    bodies[i].twist.v = sub3(bodies[i].twist.v, mul3(imp, inv_mi));
                    bodies[j].twist.v = add3(bodies[j].twist.v, mul3(imp, inv_mj));
                }
            }
        }
    }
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

#[inline]
fn normalize_or(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let l = len3(v);
    if l > 1e-12 && l.is_finite() {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::articulation::ArticulationConfig;
    use crate::fluid::FluidConfig;
    use crate::mpm::{MpmConfig, MpmMaterial};
    use crate::rod::CosseratRodConfig;
    use kerf_geom::skel::{JointSpec, JointType, LinkCollider, LinkInertia, Skeleton};
    use kerf_geom::sop::seed_box;

    #[test]
    fn cup_pouring_mpm_liquid_conserves_two_way_momentum_and_reacts_on_cup() {
        let mut mpm = MpmSolver::new(MpmConfig {
            dims: [20, 20, 20],
            voxel_size: 0.08,
            origin: [-0.8, 0.0, -0.8],
            gravity: [0.0, -9.81, 0.0],
            material: MpmMaterial::Liquid {
                bulk_modulus: 300.0,
                gamma: 3.0,
                viscosity: 0.02,
            },
            boundary_friction: 0.1,
            ..MpmConfig::default()
        })
        .unwrap();

        // Seed liquid column inside the cup cavity centered at (0, 0.55, 0).
        let cube = seed_box([0.18, 0.18, 0.18], [1, 1, 1]).unwrap();
        let mut shifted = cube;
        for p in &mut shifted.positions {
            p[1] += 0.58;
        }
        let n = mpm
            .seed_from_geo(&shifted, 0.045, 1000.0, [0.0; 3])
            .unwrap();
        assert!(n >= 40);

        let cup = DynamicSolid {
            owner: SolidOwner::Kinematic(0),
            geometry: SolidGeometry::Cup {
                outer_radius: 0.24,
                inner_radius: 0.18,
                height: 0.36,
                bottom_thickness: 0.06,
            },
            pose: Se3::from_translation([0.0, 0.40, 0.0]),
            twist: Twist::linear([0.0, 0.3, 0.0]), // Cup lifting upward into the liquid
            friction: 0.2,
            drag_coeff: 1.0,
        };

        let mut world = CoupledMultiphysicsWorld {
            mpm: Some(mpm),
            extra_solids: vec![cup],
            ..Default::default()
        };

        let mut total_reaction_y = 0.0;
        for _ in 0..8 {
            let rep = world.step(1.0 / 120.0).unwrap();
            assert!(
                rep.mpm_momentum_residual < 1e-10,
                "Newton 3rd-law MPM momentum residual violated: {}",
                rep.mpm_momentum_residual
            );
            total_reaction_y += rep.reactions[0].1.linear_impulse[1];
        }
        // Liquid pushing down on the rising cup base produces negative-Y reaction impulse on the cup.
        assert!(
            total_reaction_y < -1e-3,
            "expected downward liquid reaction impulse on cup, got {total_reaction_y}"
        );
    }

    #[test]
    fn sparse_sdf_moving_solid_pushes_mpm_particles_with_exact_newton_third_law() {
        let mut mpm = MpmSolver::new(MpmConfig {
            dims: [18, 18, 18],
            voxel_size: 0.1,
            origin: [-0.9, 0.0, -0.9],
            gravity: [0.0; 3],
            ..MpmConfig::default()
        })
        .unwrap();
        mpm.add_particle([0.0, 0.6, 0.0], [0.0; 3], 0.5, 1e-3)
            .unwrap();
        mpm.add_particle([0.05, 0.6, 0.0], [0.0; 3], 0.5, 1e-3)
            .unwrap();

        // Build Layer-0 SparseSdf sphere of radius 0.25.
        let sdf = Arc::new(
            SparseSdf::from_analytic(([-0.4; 3], [0.4; 3]), 0.05, 3.0, |p| {
                (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.25
            })
            .unwrap(),
        );
        let solid = DynamicSolid {
            owner: SolidOwner::Kinematic(0),
            geometry: SolidGeometry::SparseSdf(sdf),
            pose: Se3::from_translation([-0.12, 0.6, 0.0]),
            twist: Twist::linear([2.5, 0.0, 0.0]),
            friction: 0.3,
            drag_coeff: 1.0,
        };
        let (reactions, residual) = mpm.step_coupled(1.0 / 120.0, &[solid]).unwrap();
        assert!(residual < 1e-11);
        assert!(
            reactions[0].linear_impulse[0] < -1e-3,
            "SparseSdf solid pushing particles +X must receive -X reaction impulse: {:?}",
            reactions[0].linear_impulse
        );
    }

    #[test]
    fn pyro_blast_wave_accelerates_dynamic_rigid_debris_two_way() {
        let fluid = FluidGrid::new(FluidConfig {
            dims: [16, 16, 16],
            voxel_size: 0.12,
            origin: [-0.96, 0.0, -0.96],
            buoyancy_beta: 0.0,
            ..FluidConfig::default()
        })
        .unwrap();

        let emitter = FluidEmitter {
            center: [-0.20, 0.7, 0.0],
            radius: 0.36,
            density_rate: 8.0,
            fuel_rate: 0.0,
            temperature: 300.0,
            velocity: [14.0, 0.0, 0.0],
        };

        let debris = RigidBody::dynamic_sphere([0.10, 0.7, 0.0], [0.0; 3], 0.16, 0.4);
        let mut world = CoupledMultiphysicsWorld {
            fluid: Some(fluid),
            fluid_emitters: vec![emitter],
            rigid_bodies: vec![debris],
            gravity: [0.0; 3],
            ..Default::default()
        };

        let mut total_fluid_imp = 0.0;
        for _ in 0..8 {
            let rep = world.step(1.0 / 60.0).unwrap();
            total_fluid_imp += rep.fluid_to_solid_impulse_norm;
        }
        assert!(
            total_fluid_imp > 1e-3,
            "blast wave should impart fluid force to debris"
        );
        assert!(
            world.rigid_bodies[0].twist.v[0] > 0.25,
            "debris should accelerate in +X blast direction: v={:?}",
            world.rigid_bodies[0].twist.v
        );
    }

    #[test]
    fn articulated_gripper_lifts_cloth_and_receives_opposite_reaction_wrench() {
        let mut skel = Skeleton::new("lifter");
        skel.add_joint(JointSpec {
            name: "slider".into(),
            parent: None,
            rest_local: Se3::from_translation([0.0, 0.4, 0.0]),
            joint_type: JointType::Prismatic {
                axis: [0.0, 1.0, 0.0],
            },
            limits: None,
            inertia: LinkInertia::from_sphere(2.0, 0.18),
            collider: Some(LinkCollider {
                shape: LinkShape::Sphere { radius: 0.22 },
                local_pose: Se3::IDENTITY,
                friction: 0.8,
                restitution: 0.1,
            }),
        })
        .unwrap();
        let mut art = ArticulationState::new(
            skel,
            ArticulationConfig {
                gravity: [0.0; 3],
                ..Default::default()
            },
        );
        art.qd = vec![1.5]; // Rising upward into the cloth sheet above it.
        art.refresh_kinematics();

        // Build small flat cloth mesh sitting right above the lifting link at y = 0.60.
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        let n = 4usize;
        for iz in 0..=n {
            for ix in 0..=n {
                let x = (ix as f64 / n as f64 - 0.5) * 0.5;
                let z = (iz as f64 / n as f64 - 0.5) * 0.5;
                verts.push([x, 0.58, z]);
            }
        }
        let s = n + 1;
        for iz in 0..n {
            for ix in 0..n {
                let a = (iz * s + ix) as u32;
                let b = a + 1;
                let c = a + s as u32;
                let d = c + 1;
                tris.push([a, c, b]);
                tris.push([b, c, d]);
            }
        }
        let mut cloth_spec =
            SurfaceMeshSpec::try_new(verts, tris, crate::world::DEFAULT_STEP_FLICKS).unwrap();
        cloth_spec.area_density = 4.0;
        cloth_spec.stretch_stiffness = 15.0;
        let cloth_state = cloth_spec.initial_state();

        let mut world = CoupledMultiphysicsWorld {
            articulations: vec![art],
            cloth: Some((cloth_spec, cloth_state)),
            gravity: [0.0, -9.81, 0.0],
            cloth_contact_margin: 0.03,
            ..Default::default()
        };

        let qd_before = world.articulations[0].qd[0];
        let mut cloth_imp = 0.0;
        for _ in 0..10 {
            let rep = world.step(1.0 / 120.0).unwrap();
            cloth_imp += rep.cloth_to_solid_impulse_norm;
        }
        let max_cloth_y = world
            .cloth
            .as_ref()
            .unwrap()
            .1
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            cloth_imp > 1e-3,
            "expected cloth-to-link reaction impulse, got {cloth_imp}"
        );
        assert!(
            max_cloth_y > 0.68,
            "rising gripper link should lift cloth vertices: max_y={max_cloth_y}"
        );
        assert!(
            world.articulations[0].qd[0] < qd_before,
            "cloth load must decelerate rising gripper link: before={qd_before}, after={}",
            world.articulations[0].qd[0]
        );
    }

    #[test]
    fn cosserat_rod_two_way_contact_transfers_impulse_to_dynamic_body() {
        let rod = CosseratRod::straight(
            [-0.4, 0.5, 0.0],
            [0.4, 0.5, 0.0],
            8,
            CosseratRodConfig {
                gravity: [0.0; 3],
                density: 2.0,
                radius: 0.03,
                ..Default::default()
            },
        );
        let body = RigidBody::dynamic_sphere([0.0, 0.35, 0.0], [0.0, 2.5, 0.0], 0.15, 0.5);
        let mut world = CoupledMultiphysicsWorld {
            rods: vec![rod],
            rigid_bodies: vec![body],
            gravity: [0.0; 3],
            ..Default::default()
        };
        let vy_before = world.rigid_bodies[0].twist.v[1];
        let mut total_imp = 0.0;
        for _ in 0..8 {
            let rep = world.step(1.0 / 120.0).unwrap();
            total_imp += rep.rod_to_solid_impulse_norm;
        }
        assert!(total_imp > 1e-3, "rod must transfer impulse to body");
        assert!(
            world.rigid_bodies[0].twist.v[1] < vy_before,
            "impacting rod must slow rising sphere: before={vy_before}, after={}",
            world.rigid_bodies[0].twist.v[1]
        );
    }

    #[test]
    fn robin_added_mass_stabilizes_light_body_and_resolves_rigid_rigid_bounce() {
        // Ultra-light sphere (mass = 0.02 kg) immersed in dense MPM liquid (particle density 1000).
        // Explicit velocity kick without Robin added-mass impedance diverges; Robin keeps speed bounded.
        let mut mpm = MpmSolver::new(MpmConfig {
            dims: [14, 14, 14],
            voxel_size: 0.1,
            origin: [-0.7, 0.0, -0.7],
            gravity: [0.0, -9.81, 0.0],
            ..MpmConfig::default()
        })
        .unwrap();
        let cube = seed_box([0.3, 0.3, 0.3], [1, 1, 1]).unwrap();
        let mut shifted = cube;
        for p in &mut shifted.positions {
            p[1] += 0.5;
        }
        mpm.seed_from_geo(&shifted, 0.055, 1000.0, [0.0; 3])
            .unwrap();

        let light = RigidBody::dynamic_sphere([0.0, 0.5, 0.0], [0.0, 0.2, 0.0], 0.12, 0.02);
        // Second dynamic sphere colliding head-on with a third sphere in free space.
        let mut s_a = RigidBody::dynamic_sphere([-0.45, 0.9, 0.0], [3.0, 0.0, 0.0], 0.1, 1.0);
        let mut s_b = RigidBody::dynamic_sphere([-0.28, 0.9, 0.0], [-3.0, 0.0, 0.0], 0.1, 1.0);
        s_a.restitution = 0.9;
        s_b.restitution = 0.9;

        let mut world = CoupledMultiphysicsWorld {
            mpm: Some(mpm),
            rigid_bodies: vec![light, s_a, s_b],
            gravity: [0.0, -9.81, 0.0],
            ..Default::default()
        };

        for _ in 0..12 {
            let rep = world.step(1.0 / 120.0).unwrap();
            assert!(rep.mpm_momentum_residual < 1e-10);
            let v_light = len3(world.rigid_bodies[0].twist.v);
            assert!(
                v_light.is_finite() && v_light < 50.0,
                "Robin added-mass stabilization must prevent velocity blow-up on light body: |v|={v_light}"
            );
        }
        assert!(
            world.rigid_bodies[1].twist.v[0] < 0.0 && world.rigid_bodies[2].twist.v[0] > 0.0,
            "head-on rigid spheres must bounce apart: v1={:?}, v2={:?}",
            world.rigid_bodies[1].twist.v,
            world.rigid_bodies[2].twist.v
        );
    }

    #[test]
    fn cloth_multi_solid_contact_does_not_double_count_momentum_and_emits_events() {
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        let n = 4usize;
        for iz in 0..=n {
            for ix in 0..=n {
                let x = (ix as f64 / n as f64 - 0.5) * 0.8;
                let z = (iz as f64 / n as f64 - 0.5) * 0.8;
                verts.push([x, 0.50, z]);
            }
        }
        let s = n + 1;
        for iz in 0..n {
            for ix in 0..n {
                let a = (iz * s + ix) as u32;
                let b = a + 1;
                let c = a + s as u32;
                let d = c + 1;
                tris.push([a, c, b]);
                tris.push([b, c, d]);
            }
        }
        let mut cloth_spec =
            SurfaceMeshSpec::try_new(verts, tris, crate::world::DEFAULT_STEP_FLICKS).unwrap();
        cloth_spec.area_density = 0.5;
        cloth_spec.stretch_stiffness = 40.0;
        let mut cloth_state = cloth_spec.initial_state();
        for v in &mut cloth_state.velocities {
            v[1] = -2.0;
        }
        // Two overlapping dynamic spheres beneath the cloth: before fixing `v_before` scoping,
        // the second sphere inherited the first sphere's velocity change and double-counted impulse.
        let s1 = RigidBody::dynamic_sphere([-0.05, 0.36, 0.0], [0.0; 3], 0.16, 1.0);
        let s2 = RigidBody::dynamic_sphere([0.05, 0.36, 0.0], [0.0; 3], 0.16, 1.0);
        let mut world = CoupledMultiphysicsWorld {
            rigid_bodies: vec![s1, s2],
            cloth: Some((cloth_spec, cloth_state)),
            gravity: [0.0; 3],
            cloth_contact_margin: 0.02,
            ..Default::default()
        };
        let p_cloth_0: f64 = {
            let (spec, st) = world.cloth.as_ref().unwrap();
            let m = spec.operator().mass();
            st.velocities
                .iter()
                .enumerate()
                .map(|(i, v)| spec.area_density * m[i] * v[1])
                .sum()
        };
        let rep = world.step(1.0 / 120.0).unwrap();
        assert!(rep.cloth_to_solid_impulse_norm > 1e-4);
        assert!(
            !rep.impulse_events.is_empty(),
            "coupled solver must emit structured impulse_events for foley/arena"
        );
        let p_cloth_1: f64 = {
            let (spec, st) = world.cloth.as_ref().unwrap();
            let m = spec.operator().mass();
            st.velocities
                .iter()
                .enumerate()
                .map(|(i, v)| spec.area_density * m[i] * v[1])
                .sum()
        };
        let p_solids_1: f64 = world
            .rigid_bodies
            .iter()
            .map(|b| (1.0 / b.inv_mass) * b.twist.v[1])
            .sum();
        // Total momentum cannot exceed initial cloth momentum magnitude due to double counting.
        assert!(
            (p_cloth_1 + p_solids_1 - p_cloth_0).abs() < 0.35 * p_cloth_0.abs() + 1e-3,
            "multi-solid cloth contact momentum drift too large: p0={p_cloth_0}, p1_cloth={p_cloth_1}, p1_solids={p_solids_1}"
        );
    }

    #[test]
    fn robin_impedance_stabilizes_light_articulation_link_in_dense_mpm() {
        let mut mpm = MpmSolver::new(MpmConfig {
            dims: [12, 12, 12],
            voxel_size: 0.1,
            origin: [-0.6, 0.0, -0.6],
            gravity: [0.0, -9.81, 0.0],
            ..MpmConfig::default()
        })
        .unwrap();
        let mut cube = seed_box([0.28, 0.28, 0.28], [1, 1, 1]).unwrap();
        for p in &mut cube.positions {
            p[1] += 0.45;
        }
        mpm.seed_from_geo(&cube, 0.06, 1000.0, [0.0; 3]).unwrap();

        let mut skel = Skeleton::new("light_paddle");
        skel.add_joint(JointSpec {
            name: "slider".into(),
            parent: None,
            rest_local: Se3::from_translation([0.0, 0.45, 0.0]),
            joint_type: JointType::Prismatic {
                axis: [0.0, 1.0, 0.0],
            },
            limits: None,
            inertia: LinkInertia::from_sphere(0.015, 0.12),
            collider: Some(LinkCollider {
                shape: LinkShape::Sphere { radius: 0.12 },
                local_pose: Se3::IDENTITY,
                friction: 0.3,
                restitution: 0.0,
            }),
        })
        .unwrap();
        let art = ArticulationState::new(skel, ArticulationConfig::default());
        let mut world = CoupledMultiphysicsWorld {
            mpm: Some(mpm),
            articulations: vec![art],
            gravity: [0.0, -9.81, 0.0],
            ..Default::default()
        };
        for _ in 0..10 {
            world.step(1.0 / 120.0).unwrap();
            let qd = world.articulations[0].qd[0];
            assert!(
                qd.is_finite() && qd.abs() < 60.0,
                "Robin impedance must bound lightweight articulation link velocity: qd={qd}"
            );
        }
    }
}
