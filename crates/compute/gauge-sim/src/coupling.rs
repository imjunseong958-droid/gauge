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

use gauge_geom::lie::{Se3, Twist};
use gauge_geom::skel::LinkShape;
use gauge_geom::vdb::SparseSdf;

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
            Self::Sphere { radius } => (len3(p) - *radius, normalize_or(p, [0.0, 1.0, 0.0])),
            Self::Box { half_extents: h } => {
                let q = [p[0].abs() - h[0], p[1].abs() - h[1], p[2].abs() - h[2]];
                let out_v = [q[0].max(0.0), q[1].max(0.0), q[2].max(0.0)];
                let out_d = len3(out_v);
                let phi = out_d + q[0].max(q[1]).max(q[2]).min(0.0);
                let n = if out_d > 1e-12 {
                    std::array::from_fn(|a| (out_v[a] / out_d).copysign(p[a]))
                } else if q[0] >= q[1] && q[0] >= q[2] {
                    [1.0f64.copysign(p[0]), 0.0, 0.0]
                } else if q[1] >= q[2] {
                    [0.0, 1.0f64.copysign(p[1]), 0.0]
                } else {
                    [0.0, 0.0, 1.0f64.copysign(p[2])]
                };
                (phi, n)
            }
            Self::Capsule { radius, length } => {
                crate::world::capsule_sdf_and_normal(p, *radius, *length)
            }
            Self::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            } => crate::world::cup_sdf_and_normal(
                p,
                *outer_radius,
                *inner_radius,
                *height,
                *bottom_thickness,
            ),
            Self::SparseSdf(sdf) => (
                sdf.sample(p),
                normalize_or(sdf.gradient(p), [0.0, 1.0, 0.0]),
            ),
        }
    }

    /// Characteristic linear radius used for Robin added-inertia stabilization.
    pub fn characteristic_radius(&self) -> f64 {
        match *self {
            Self::Sphere { radius } => radius.max(0.02),
            Self::Box { half_extents } => {
                ((half_extents[0] + half_extents[1] + half_extents[2]) / 3.0).max(0.02)
            }
            Self::Capsule { radius, length } => (radius + 0.5 * length).max(0.02),
            Self::Cup {
                outer_radius,
                height,
                ..
            } => outer_radius.max(0.5 * height).max(0.02),
            Self::SparseSdf(_) => 0.1,
        }
    }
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
                ([-r; 3], [r; 3])
            }
            SolidGeometry::Box { half_extents: h } => (
                [-(h[0].abs() + m), -(h[1].abs() + m), -(h[2].abs() + m)],
                [h[0].abs() + m, h[1].abs() + m, h[2].abs() + m],
            ),
            SolidGeometry::Capsule { radius, length } => {
                let (r, hz) = (radius.abs() + m, 0.5 * length.abs() + radius.abs() + m);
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
        let (mut wlo, mut whi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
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
        let s = if dt > 1e-12 { 1.0 / dt } else { 0.0 };
        let (t, f) = (mul3(self.angular_impulse, s), mul3(self.linear_impulse, s));
        [t[0], t[1], t[2], f[0], f[1], f[2]]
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
    /// Total reaction impulse magnitude transferred from 3D Tet FEM bodies to solids (N·s).
    pub tet_to_solid_impulse_norm: f64,
    /// Number of newly fractured Voronoi glue bonds broken during this step.
    pub fracture_breaks_this_step: usize,
    /// Per-solid accumulated reaction wrenches (`owner`, `SolidReaction`) for sensor readout.
    pub reactions: Vec<(SolidOwner, SolidReaction)>,
    /// Unified impulse events emitted during this step for direct Modal Foley synthesis.
    pub impulse_events: Vec<crate::arena::ArenaImpulseEvent>,
    /// Whether this step advanced deformable cloth through the active GEODE variational oracle.
    pub cloth_used_geode: bool,
    /// Whether this step accelerated 3D fluid pressure/SGS through GEODE Grade-0 coarse bricks.
    pub fluid_used_geode: bool,
    /// Whether any Cosserat rod received a Lyapunov-monotone GEODE SPD global warm-start.
    pub rods_used_geode: bool,
    /// Whether implicit iMPM (`MpmIntegrator::ImplicitCg`) used a GEODE SPD preconditioner.
    pub mpm_used_geode: bool,
    /// Whether any 3D Tet FEM body activated a GEODE 0006 BNN-deflated preconditioner.
    pub tet_used_geode: bool,
    /// Whether `MatrixFreeContactAlSsn::solve_with_deflation` ran on active unilateral contacts.
    pub contact_ssn_used: bool,
    /// Number of contact-patch $V_{\partial\mathcal{A}}$ augmentations during this step.
    pub contact_ssn_patch_augmentations: usize,
    /// Number of Lanczos–Sturm Ritz injections during this step.
    pub contact_ssn_ritz_injections: usize,
    /// Whether zero-shot Dirac–Schur algebraic composition ran on active PHS coupling ports.
    pub dirac_schur_used: bool,
    /// Composed Dirac–Schur deflation basis rank used during this step.
    pub dirac_schur_basis_rank: usize,
    /// Exact integer Flicks timestamp after this step.
    pub current_flicks: i64,
    /// Per-chip-domain step metrics emitted by [`crate::port_hamiltonian::CochainFieldSolver`].
    pub chip_metrics: Vec<crate::port_hamiltonian::ChipStepMetrics>,
    /// Per-acoustic-cavity step metrics emitted by [`crate::acoustics::CoupledAcousticCavity`].
    pub acoustic_cavity_metrics: Vec<AcousticCavityStepMetrics>,
    /// Multirate energy audits from active `VibroAcoustic` Dirac ports during this step.
    pub multirate_audits: Vec<crate::acoustics::MultirateEnergyAudit>,
    /// Hannaford–Ryu scattering-wave passivity clamp reports (Open Problem #902 defense).
    pub passivity_clamps: Vec<crate::acoustics::PassivityClampReport>,
    /// Latest ETG spectral-diversity island partition plan (Open Problem #903 defense).
    pub etg_plan: Option<crate::accel::EtgPartitionPlan>,
    /// Per-island deflation rank budgets allocated from [`Self::etg_plan`].
    pub etg_deflation_ranks: Vec<usize>,
    /// Number of resolved [`ResolvedDiracPort`] couplers executed during this step.
    pub dirac_ports_executed: usize,
}

/// Per-step telemetry emitted for each active [`crate::acoustics::CoupledAcousticCavity`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AcousticCavityStepMetrics {
    pub air_cells: usize,
    pub recompiled: bool,
    pub mode_count: usize,
    pub fundamental_hz: f64,
    pub excited_samples: usize,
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

#[inline]
fn couple_point_with_solid(
    pos: &mut [f64; 3],
    vel: &mut [f64; 3],
    mass: f64,
    solid: &DynamicSolid,
    (margin, mu, inv_dt): (f64, f64, f64),
    reaction: &mut SolidReaction,
) {
    let sample = solid.query(*pos);
    let pen = margin - sample.phi;
    if pen > 0.0 {
        let v_before = *vel;
        let dp = mul3(sample.normal, pen);
        *pos = add3(*pos, dp);
        let v_rel_proj =
            project_coulomb_velocity(sub3(v_before, sample.surface_vel), sample.normal, mu);
        let v_after = add3(sample.surface_vel, v_rel_proj);
        let dv_total = add3(sub3(v_after, v_before), mul3(dp, inv_dt));
        *vel = v_after;
        reaction.add_impulse_with_mass(*pos, solid.pose.trans, mul3(dv_total, -mass), mass);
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
    let (area_mass, inv_dt) = (spec.operator().mass(), 1.0 / dt);
    for (vi, pos) in state.positions.iter_mut().enumerate() {
        if spec.pinned.get(vi).copied().unwrap_or(false) {
            continue;
        }
        let m = (spec.area_density * area_mass[vi]).max(1e-6);
        for (solid, reaction) in solids.iter().zip(&mut reactions) {
            couple_point_with_solid(
                pos,
                &mut state.velocities[vi],
                m,
                solid,
                (contact_margin, solid.friction, inv_dt),
                reaction,
            );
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
    let (r, inv_dt) = (rod.config.radius.max(1e-4), 1.0 / dt);
    for i in 0..rod.positions.len() {
        let wi = rod.inv_masses[i];
        if wi <= 0.0 {
            continue;
        }
        let m = 1.0 / wi;
        for (solid, reaction) in solids.iter().zip(&mut reactions) {
            couple_point_with_solid(
                &mut rod.positions[i],
                &mut rod.velocities[i],
                m,
                solid,
                (r, 0.5 * (rod.config.friction + solid.friction), inv_dt),
                reaction,
            );
        }
    }
    reactions
}

/// Canonical named container for a physical domain box participating in a multiphysics world
/// (EPHS Box wrapper enabling multi-instance heterogeneous worlds and ID-addressed Dirac ports).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NamedDomain<T> {
    pub id: String,
    pub domain: T,
}

impl<T> NamedDomain<T> {
    pub fn new(id: impl Into<String>, domain: T) -> Self {
        Self {
            id: id.into(),
            domain,
        }
    }
}

/// Eulerian MAC fluid domain bundled with its own smoke/fire emitters.
#[derive(Clone, Debug)]
pub struct CoupledFluidDomain {
    pub grid: FluidGrid,
    pub emitters: Vec<FluidEmitter>,
}

impl CoupledFluidDomain {
    pub fn new(grid: FluidGrid, emitters: Vec<FluidEmitter>) -> Self {
        Self { grid, emitters }
    }
}

/// Deformable DEC soft-surface / cloth domain carrying per-domain IPC & contact settings.
#[derive(Clone, Debug)]
pub struct CoupledClothDomain {
    pub spec: SurfaceMeshSpec,
    pub state: SurfaceState,
    pub contact_margin: f64,
    /// When `true`, step with IPC barrier + CCD + Contact AL-SSN; when `false`, step with
    /// variational DEC solver + unilateral obstacle/solid contact projection.
    pub use_ipc: bool,
    /// Enable triangle-level IPC self-collision when `use_ipc` is `true`.
    pub self_collision: bool,
}

impl CoupledClothDomain {
    pub fn new(spec: SurfaceMeshSpec, state: SurfaceState) -> Self {
        Self {
            spec,
            state,
            contact_margin: 0.015,
            use_ipc: true,
            self_collision: false,
        }
    }
}

mod ports;
pub use ports::{DiracDomainRef, ResolvedDiracPort};

/// Unified two-way multiphysics orchestrator coupling articulations, rigid bodies, MPM,
/// Eulerian fluid/pyro, deformable cloth, 3D Tet FEM bodies, 1D Cosserat rods, RBD fracture,
/// DEC Chip/EM/Thermal cochain fields, 3D Acoustic Cavities, and typed Dirac ports under an
/// exact integer Flicks multirate scheduler and ETG spectral-diversity island partitioner.
#[derive(Clone, Debug)]
pub struct CoupledMultiphysicsWorld {
    pub articulations: Vec<NamedDomain<ArticulationState>>,
    pub rigid_bodies: Vec<RigidBody>,
    /// Parallel domain IDs aligned with [`Self::rigid_bodies`] (empty slots default to `"rigid_{i}"`).
    pub rigid_body_ids: Vec<String>,
    /// Additional scripted or custom-geometry solids (e.g. hollow `Cup`, `SparseSdf` obstacles).
    pub extra_solids: Vec<DynamicSolid>,
    pub static_colliders: Vec<Collider>,
    pub mpms: Vec<NamedDomain<MpmSolver>>,
    pub fluids: Vec<NamedDomain<CoupledFluidDomain>>,
    pub cloths: Vec<NamedDomain<CoupledClothDomain>>,
    pub tet_bodies: Vec<NamedDomain<(crate::tet::TetMeshSpec, crate::tet::TetState)>>,
    pub rods: Vec<NamedDomain<CosseratRod>>,
    pub fractures: Vec<NamedDomain<crate::fracture::FractureWorld>>,
    pub chip_fields: Vec<NamedDomain<crate::port_hamiltonian::CochainFieldSolver>>,
    pub acoustic_cavities: Vec<NamedDomain<crate::acoustics::CoupledAcousticCavity>>,
    /// 5-Atom Exterior-GENERIC sounding bodies (`PhysicsDomainSpec::AcousticBody`) living in Layer P.
    pub acoustic_bodies: Vec<NamedDomain<crate::port_hamiltonian::AtomicAcousticBox>>,
    /// 5-Atom Exterior-GENERIC nonlinear analog circuits (`PhysicsDomainSpec::AnalogCircuit`).
    pub analog_circuits: Vec<NamedDomain<crate::port_hamiltonian::AtomicCircuitBox>>,
    /// Unified Flicks-indexed spatiotemporal [`gauge_spacetime::physics::ControlAnnotation`] streams.
    pub annotations: Vec<gauge_spacetime::physics::ControlAnnotation>,
    pub dirac_ports: Vec<ResolvedDiracPort>,
    pub clock_strata: gauge_spacetime::physics::MultirateClockStrata,
    pub scheduler: crate::acoustics::FlicksMultirateScheduler,
    pub current_flicks: i64,
    pub gravity: [f64; 3],
    /// Default unilateral contact margin for Tet FEM and newly attached continua (meters).
    pub contact_margin: f64,
    /// Optional power-conserving Port-Hamiltonian coupling ports solved via zero-shot Dirac–Schur.
    pub phs_ports: Vec<crate::port_hamiltonian::CouplingPort>,
    /// Optional per-static-collider `(friction, restitution)` material overrides aligned with
    /// [`Self::static_colliders`].
    pub static_collider_materials: Vec<(f64, f64)>,
}

impl Default for CoupledMultiphysicsWorld {
    fn default() -> Self {
        let clock_strata = gauge_spacetime::physics::MultirateClockStrata::default();
        let scheduler = crate::acoustics::FlicksMultirateScheduler::from_strata(clock_strata)
            .unwrap_or_default();
        Self {
            articulations: Vec::new(),
            rigid_bodies: Vec::new(),
            rigid_body_ids: Vec::new(),
            extra_solids: Vec::new(),
            static_colliders: Vec::new(),
            mpms: Vec::new(),
            fluids: Vec::new(),
            cloths: Vec::new(),
            tet_bodies: Vec::new(),
            rods: Vec::new(),
            fractures: Vec::new(),
            chip_fields: Vec::new(),
            acoustic_cavities: Vec::new(),
            acoustic_bodies: Vec::new(),
            analog_circuits: Vec::new(),
            annotations: Vec::new(),
            dirac_ports: Vec::new(),
            clock_strata,
            scheduler,
            current_flicks: 0,
            gravity: [0.0, -9.81, 0.0],
            contact_margin: 0.015,
            phs_ports: Vec::new(),
            static_collider_materials: Vec::new(),
        }
    }
}

impl CoupledMultiphysicsWorld {
    /// Push a rigid body together with its domain `id`, keeping `rigid_body_ids` aligned.
    pub fn add_rigid_body_named(&mut self, id: impl Into<String>, body: RigidBody) -> usize {
        while self.rigid_body_ids.len() < self.rigid_bodies.len() {
            let idx = self.rigid_body_ids.len();
            self.rigid_body_ids.push(format!("rigid_{idx}"));
        }
        let idx = self.rigid_bodies.len();
        self.rigid_bodies.push(body);
        self.rigid_body_ids.push(id.into());
        idx
    }

    /// Return the declared domain ID for `rigid_bodies[index]`, if assigned.
    pub fn rigid_body_id(&self, index: usize) -> Option<&str> {
        self.rigid_body_ids.get(index).map(String::as_str)
    }

    /// Look up a rigid body index by its declared domain ID.
    pub fn find_rigid_body(&self, id: &str) -> Option<usize> {
        self.rigid_body_ids.iter().position(|s| s == id)
    }

    pub fn find_articulation(&self, id: &str) -> Option<usize> {
        self.articulations.iter().position(|d| d.id == id)
    }

    pub fn find_mpm(&self, id: &str) -> Option<usize> {
        self.mpms.iter().position(|d| d.id == id)
    }

    pub fn find_fluid(&self, id: &str) -> Option<usize> {
        self.fluids.iter().position(|d| d.id == id)
    }

    pub fn find_cloth(&self, id: &str) -> Option<usize> {
        self.cloths.iter().position(|d| d.id == id)
    }

    pub fn find_tet(&self, id: &str) -> Option<usize> {
        self.tet_bodies.iter().position(|d| d.id == id)
    }

    pub fn find_rod(&self, id: &str) -> Option<usize> {
        self.rods.iter().position(|d| d.id == id)
    }

    pub fn find_fracture(&self, id: &str) -> Option<usize> {
        self.fractures.iter().position(|d| d.id == id)
    }

    /// Gather the current frame's unified [`DynamicSolid`] field from all articulations, rigid
    /// bodies, and custom/SDF solids.
    pub fn build_dynamic_solids(&self) -> Vec<DynamicSolid> {
        let mut solids = Vec::new();
        for (ai, art_named) in self.articulations.iter().enumerate() {
            let art = &art_named.domain;
            for (li, j) in art.skeleton.joints.iter().enumerate() {
                for col in j.all_colliders() {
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
                Collider::Capsule { radius, length } => SolidGeometry::Capsule {
                    radius: *radius,
                    length: *length,
                },
                Collider::Cup {
                    outer_radius,
                    inner_radius,
                    height,
                    bottom_thickness,
                } => SolidGeometry::Cup {
                    outer_radius: *outer_radius,
                    inner_radius: *inner_radius,
                    height: *height,
                    bottom_thickness: *bottom_thickness,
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

    /// Canonical 1-based [`crate::arena::WorldArena`] `entity_id` matching
    /// [`crate::arena::WorldArena::sync_from_coupled`] for `owner`.
    pub fn arena_entity_id(&self, owner: SolidOwner) -> u32 {
        let links = |n: usize| {
            self.articulations
                .iter()
                .take(n)
                .map(|a| a.domain.skeleton.joints.len())
                .sum::<usize>()
        };
        match owner {
            SolidOwner::RigidBody(bi) => (bi + 1) as u32,
            SolidOwner::ArticulationLink { articulation, link } => {
                (self.rigid_bodies.len() + links(articulation) + link + 1) as u32
            }
            SolidOwner::Kinematic(ki) => {
                (self.rigid_bodies.len() + links(self.articulations.len()) + ki + 1) as u32
            }
        }
    }

    /// Advance all active physical subsystems by one coupled step `dt > 0` using the process-wide
    /// [`crate::accel::physics_accelerator`].
    pub fn step(&mut self, dt: f64) -> Result<CouplingStepReport, String> {
        self.step_with_accelerator(dt, &crate::accel::physics_accelerator())
    }

    /// Advance all active physical subsystems by an **exact integer `step_flicks > 0`** using the
    /// process-wide [`crate::accel::physics_accelerator`] with zero floating-point clock drift.
    pub fn step_flicks(&mut self, step_flicks: i64) -> Result<CouplingStepReport, String> {
        self.step_with_flicks(step_flicks, &crate::accel::physics_accelerator())
    }

    /// Advance all active physical subsystems by an **exact integer `step_flicks > 0`** against an
    /// explicit [`crate::accel::PhysicsAccelerator`] with zero floating-point clock drift.
    pub fn step_with_flicks(
        &mut self,
        step_flicks: i64,
        accel: &Arc<dyn crate::accel::PhysicsAccelerator>,
    ) -> Result<CouplingStepReport, String> {
        if step_flicks <= 0 {
            return Err("coupled multiphysics step_flicks must be > 0".to_owned());
        }
        let dt = step_flicks as f64 / gauge_spacetime::time::FLICKS_PER_SECOND as f64;
        self.step_inner(dt, step_flicks, accel)
    }

    /// Advance all active physical subsystems by one coupled step `dt > 0` against an explicit
    /// [`crate::accel::PhysicsAccelerator`], routing each subsystem across the canonical 2-domain
    /// contract (`ZeroModel` for ABA/explicit-APIC/free-SE(3)/uniform-GMG vs `Geode` for cloth,
    /// Cosserat rods, implicit iMPM, multiphase/cut-cell fluid, and Metriplectic SGS).
    pub fn step_with_accelerator(
        &mut self,
        dt: f64,
        accel: &Arc<dyn crate::accel::PhysicsAccelerator>,
    ) -> Result<CouplingStepReport, String> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err("coupled multiphysics step dt must be finite and > 0".to_owned());
        }
        let step_flicks =
            ((dt * gauge_spacetime::time::FLICKS_PER_SECOND as f64).round() as i64).max(1);
        self.step_inner(dt, step_flicks, accel)
    }

    fn step_inner(
        &mut self,
        dt: f64,
        step_flicks: i64,
        accel: &Arc<dyn crate::accel::PhysicsAccelerator>,
    ) -> Result<CouplingStepReport, String> {
        for art in &mut self.articulations {
            art.domain.refresh_kinematics();
        }
        let solids = self.build_dynamic_solids();
        let mut total_reactions = vec![SolidReaction::default(); solids.len()];
        let mut report = CouplingStepReport::default();

        // Pre-step ETG spectral-diversity island partition (Open Problem #903) computed ONCE and
        // shared by Cloth Dirac-Schur, diagnostics, and Wave-2 port scheduling.
        let (etg_plan, etg_ranks, etg_ref_map) = self.etg_plan_indexed();
        let etg_rank_lookup = |target: DiracDomainRef| -> Option<usize> {
            let idx = *etg_ref_map.get(&target)?;
            etg_plan
                .islands
                .iter()
                .enumerate()
                .find_map(|(ii, isl)| isl.domain_indices.contains(&idx).then(|| etg_ranks[ii]))
        };
        let cloth_etg_ranks: Vec<usize> = if !self.phs_ports.is_empty() && !self.cloths.is_empty() {
            (0..self.cloths.len())
                .map(|ci| {
                    etg_rank_lookup(DiracDomainRef::Cloth(ci))
                        .unwrap_or(8)
                        .clamp(4, 32)
                })
                .collect()
        } else {
            Vec::new()
        };
        if !etg_plan.islands.is_empty() {
            report.etg_plan = Some(etg_plan);
            report.etg_deflation_ranks = etg_ranks;
        }

        // 1. MPM <-> DynamicSolids two-way coupling (ZeroModel explicit APIC, or Geode for ImplicitCg)
        for mpm_named in &mut self.mpms {
            let (mpm_reactions, residual, used_geode) = mpm_named
                .domain
                .step_coupled_with_accelerator(dt, &solids, Some(accel.as_ref()))
                .map_err(|e| format!("coupled MPM `{}` step failed: {e}", mpm_named.id))?;
            // Enforce static plane colliders (ramps, secondary floors, custom friction planes) on MPM particles.
            if !self.static_colliders.is_empty() {
                let margin = (mpm_named.domain.config().voxel_size * 0.25).max(1e-4);
                for (ci, col) in self.static_colliders.iter().enumerate() {
                    if let Collider::Plane { normal, offset } = *col {
                        let n = normalize_or(normal, [0.0, 1.0, 0.0]);
                        let (fric, rest) = self
                            .static_collider_materials
                            .get(ci)
                            .copied()
                            .unwrap_or((0.5, 0.0));
                        let mu = fric.max(0.0);
                        let e_r = rest.clamp(0.0, 1.0);
                        for pt in mpm_named.domain.particles_mut() {
                            let dist = dot3(pt.pos, n) - offset;
                            if dist < margin {
                                pt.pos = add3(pt.pos, mul3(n, margin - dist));
                                let vn = dot3(pt.vel, n);
                                if vn < 0.0 {
                                    let vt = sub3(pt.vel, mul3(n, vn));
                                    let vt_len = len3(vt);
                                    let vt_new = if vt_len > 1e-12 {
                                        let drop = (mu * (-vn)).min(vt_len);
                                        mul3(vt, (vt_len - drop) / vt_len)
                                    } else {
                                        vt
                                    };
                                    pt.vel = add3(vt_new, mul3(n, -e_r * vn));
                                }
                            }
                        }
                    }
                }
            }
            report.mpm_momentum_residual = report.mpm_momentum_residual.max(residual);
            report.mpm_used_geode |= used_geode;
            report.mpm_to_solid_impulse_norm +=
                accumulate_reactions(&mut total_reactions, &mpm_reactions);
        }

        // 2. FluidGrid (2-domain pressure routing + Track 10 Metriplectic SGS) <-> DynamicSolids
        for fluid_named in &mut self.fluids {
            let fdom = &mut fluid_named.domain;
            let (fluid_reactions, used_geode) = fdom.grid.step_coupled_with_accelerator(
                &fdom.emitters,
                dt as f32,
                &solids,
                accel.as_ref(),
            );
            report.fluid_used_geode |= used_geode;
            report.fluid_to_solid_impulse_norm +=
                accumulate_reactions(&mut total_reactions, &fluid_reactions);
        }

        // 3. Soft-surface / Cloth (Dirac-Schur PHS ports + per-cloth IPC AL-SSN or DEC variational)
        let ipc_planes: Vec<crate::ipc::IpcObstacle> = self
            .static_colliders
            .iter()
            .filter_map(|c| match *c {
                Collider::Plane { normal, offset } => {
                    let n = normalize_or(normal, [0.0, 1.0, 0.0]);
                    Some(crate::ipc::IpcObstacle::Plane {
                        point: mul3(n, offset),
                        normal: n,
                    })
                }
                _ => None,
            })
            .collect();
        for (ci, cloth_named) in self.cloths.iter_mut().enumerate() {
            let cloth = &mut cloth_named.domain;
            let mut cloth_spec = cloth.spec.clone();
            cloth_spec.gravity = self.gravity;
            cloth_spec.step_flicks = step_flicks;
            let mut this_cloth_phs = false;
            let prev_cloth_pos = cloth.state.positions.clone();
            let n_verts = cloth.state.positions.len();
            let n_bodies = self.rigid_bodies.len();
            let ep_valid = |ep: crate::port_hamiltonian::PortEndpoint| match ep {
                crate::port_hamiltonian::PortEndpoint::RigidBody(i) => i < n_bodies,
                crate::port_hamiltonian::PortEndpoint::SurfaceVertex(i) => i < n_verts,
            };
            let valid_phs_ports: Vec<_> = self
                .phs_ports
                .iter()
                .filter(|p| ep_valid(p.a) && ep_valid(p.b))
                .copied()
                .collect();
            if !valid_phs_ports.is_empty() && !self.rigid_bodies.is_empty() {
                let phs_bodies: Vec<_> = self
                    .rigid_bodies
                    .iter()
                    .map(|b| crate::port_hamiltonian::PhsRigidBody {
                        position: b.pose.trans,
                        velocity: b.twist.v,
                        mass: if b.is_dynamic() {
                            1.0 / b.inv_mass
                        } else {
                            0.0
                        },
                        damping: 0.0,
                    })
                    .collect();
                if let Ok(mut phs) = crate::port_hamiltonian::CoupledPhsWorld::new(
                    phs_bodies,
                    cloth_spec.clone(),
                    cloth.state.clone(),
                    valid_phs_ports,
                ) {
                    phs.gravity = self.gravity;
                    let etg_iface_rank = cloth_etg_ranks.get(ci).copied().unwrap_or(8);
                    let ds_cfg = crate::accel::DiracSchurConfig {
                        interface_rank: etg_iface_rank,
                        ..crate::accel::DiracSchurConfig::default()
                    };
                    if let Ok((_, ds_rep)) =
                        phs.step_dirac_schur(dt, accel.as_ref(), ds_cfg, 400, 1e-10)
                    {
                        cloth.state = phs.surface_state;
                        let g_dv = mul3(self.gravity, dt);
                        for (rb, pb) in self.rigid_bodies.iter_mut().zip(&phs.bodies) {
                            if rb.is_dynamic() {
                                let dv_port = sub3(sub3(pb.velocity, rb.twist.v), g_dv);
                                rb.twist.v = add3(rb.twist.v, dv_port);
                            }
                        }
                        (report.dirac_schur_used, report.dirac_schur_basis_rank) =
                            (true, ds_rep.basis_rank);
                        this_cloth_phs = true;
                    }
                }
            }
            if !this_cloth_phs {
                let opt_cfg = crate::accel::OptimizeConfig {
                    max_iters: 24,
                    grad_tol: 1e-4,
                    require_monotone_descent: true,
                };
                let ctx = crate::accel::SolveContext::default();
                if cloth.use_ipc {
                    let ipc_cfg = crate::ipc::IpcConfig {
                        d_hat: cloth.contact_margin.max(1e-3),
                        kappa: 250.0,
                        enable_self_collision: cloth.self_collision,
                        ccd_eta: 0.85,
                        ..Default::default()
                    };
                    let lbfgs_fb = Arc::new(crate::accel::LbfgsPhysicsOptimizer::default());
                    let geode_driver = accel.is_active().then(|| {
                        crate::ipc::build_surface_ipc_driver(
                            &cloth_spec,
                            &ipc_planes,
                            Arc::clone(accel),
                            Arc::clone(&lbfgs_fb) as Arc<dyn crate::accel::PhysicsOptimizer>,
                            true,
                        )
                    });
                    let active_opt: &dyn crate::accel::PhysicsOptimizer =
                        geode_driver.as_ref().map_or(lbfgs_fb.as_ref(), |d| d);
                    let run_ipc = |opt: &dyn crate::accel::PhysicsOptimizer| {
                        crate::ipc::step_surface_ipc_with_contact_al(
                            &cloth_spec,
                            &cloth.state,
                            dt,
                            &ipc_planes,
                            opt,
                            (ipc_cfg, &opt_cfg, &ctx),
                            accel.as_ref(),
                        )
                    };
                    if let Ok((next, outcome, al_opt)) =
                        run_ipc(active_opt).or_else(|_| run_ipc(lbfgs_fb.as_ref()))
                    {
                        cloth.state = next;
                        report.cloth_used_geode |= geode_driver.is_some() && !outcome.fallback_used;
                        if let Some(al) = al_opt {
                            report.contact_ssn_used = true;
                            report.contact_ssn_patch_augmentations += al.patch_augmentations;
                            report.contact_ssn_ritz_injections += al.ritz_injections;
                        }
                    }
                } else {
                    let opt = crate::accel::default_physics_optimizer(Some(accel));
                    if let Ok(outcome) = crate::surface::step_surface_variational(
                        &cloth_spec,
                        &mut cloth.state,
                        opt.as_ref(),
                        &opt_cfg,
                        &ctx,
                    ) {
                        report.cloth_used_geode |= accel.is_active()
                            && outcome.source.kind != crate::accel::SolverBackendKind::ZeroModel;
                    }
                    if !self.static_colliders.is_empty() {
                        let static_obs: Vec<crate::obstacle::SurfaceObstacle> = self
                            .static_colliders
                            .iter()
                            .map(|col| crate::obstacle::SurfaceObstacle {
                                collider: col.clone(),
                                rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                                trans: [0.0; 3],
                                friction: 0.4,
                                margin: cloth.contact_margin.max(1e-4),
                                active: true,
                            })
                            .collect();
                        crate::obstacle::project_obstacles(
                            &cloth_spec,
                            &prev_cloth_pos,
                            &mut cloth.state,
                            &static_obs,
                            &static_obs,
                        );
                    }
                }
            } else if !self.static_colliders.is_empty() {
                // PHS already integrated cloth by `dt`: project static obstacles/planes only
                // (never double-integrate a second `dt`!).
                let static_obs: Vec<crate::obstacle::SurfaceObstacle> = self
                    .static_colliders
                    .iter()
                    .map(|col| crate::obstacle::SurfaceObstacle {
                        collider: col.clone(),
                        rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        trans: [0.0; 3],
                        friction: 0.4,
                        margin: cloth.contact_margin.max(1e-4),
                        active: true,
                    })
                    .collect();
                crate::obstacle::project_obstacles(
                    &cloth_spec,
                    &prev_cloth_pos,
                    &mut cloth.state,
                    &static_obs,
                    &static_obs,
                );
            }
            let cloth_reactions = couple_cloth_with_solids(
                &cloth.spec,
                &mut cloth.state,
                &solids,
                dt,
                cloth.contact_margin,
            );
            report.cloth_to_solid_impulse_norm +=
                accumulate_reactions(&mut total_reactions, &cloth_reactions);
        }

        // 4. 1D Cosserat Rods (Domain 2 SPD warm-start + XPBD polish) <-> DynamicSolids
        for rod_named in &mut self.rods {
            let rod = &mut rod_named.domain;
            report.rods_used_geode |=
                rod.step_with_accelerator(dt, &self.static_colliders, accel.as_ref());
            let rod_reactions = couple_rod_with_solids(rod, &solids, dt);
            report.rod_to_solid_impulse_norm +=
                accumulate_reactions(&mut total_reactions, &rod_reactions);
        }

        // 4b. 3D Volumetric Stable Neo-Hookean Tet FEM <-> DynamicSolids
        if !self.tet_bodies.is_empty() {
            let tet_ipc = (!ipc_planes.is_empty()).then_some(crate::ipc::IpcConfig {
                d_hat: self.contact_margin.max(1e-3),
                kappa: 500.0,
                enable_self_collision: false,
                ccd_eta: 0.85,
                ..Default::default()
            });
            let tet_opt = crate::accel::OptimizeConfig {
                max_iters: 24,
                grad_tol: 1e-4,
                require_monotone_descent: true,
            };
            for tet_named in &mut self.tet_bodies {
                let (spec, state) = &mut tet_named.domain;
                let mut tspec = spec.clone();
                tspec.gravity = self.gravity;
                tspec.step_flicks = step_flicks;
                if let Ok((_, used)) = crate::tet::step_tet_fem_with_accelerator(
                    &tspec,
                    state,
                    dt,
                    &ipc_planes,
                    tet_ipc,
                    accel,
                    &tet_opt,
                ) {
                    report.tet_used_geode |= used;
                }
                let tr = crate::tet::couple_tet_with_solids(
                    spec,
                    state,
                    &solids,
                    dt,
                    self.contact_margin,
                );
                report.tet_to_solid_impulse_norm += accumulate_reactions(&mut total_reactions, &tr);
            }
        }

        // 4c. Voronoi RBD Fracture Worlds (Native 6-DOF structural equilibrium + GJK/EPA + two-way
        //     coupling against dynamic rigid bodies & articulation links)
        for (fi, fw_named) in self.fractures.iter_mut().enumerate() {
            let fw = &mut fw_named.domain;
            fw.config.step_flicks = step_flicks;
            let prev_breaks = fw.break_events.len();
            fw.step_with_accelerator(accel.as_ref());
            // Two-way elastic + frictional contact resolution between active fracture shards and
            // dynamic solids (rigid bodies & articulation links).
            let mut woken_pieces: Vec<usize> = Vec::new();
            for (si, solid) in solids.iter().enumerate() {
                for (pi, piece) in fw.pieces.iter_mut().enumerate() {
                    if piece.inv_mass <= 0.0 {
                        continue;
                    }
                    let sample = solid.query(piece.pose.trans);
                    let r = piece.bounding_radius.max(0.01);
                    let pen = r - sample.phi;
                    if pen > 0.0 {
                        let v_rel = sub3(piece.vel, sample.surface_vel);
                        let vn = dot3(v_rel, sample.normal);
                        if vn < 0.0 {
                            let e_rest = fw.config.restitution.clamp(0.0, 1.0);
                            let jn = (-(1.0 + e_rest) * vn / piece.inv_mass.max(1e-9)).max(0.0);
                            let imp_n = mul3(sample.normal, jn);
                            piece.vel = add3(piece.vel, mul3(imp_n, piece.inv_mass));
                            piece.pose.trans = add3(piece.pose.trans, mul3(sample.normal, pen));
                            woken_pieces.push(pi);
                            let react = mul3(imp_n, -1.0);
                            total_reactions[si].add_impulse_with_mass(
                                piece.pose.trans,
                                solid.pose.trans,
                                react,
                                piece.mass,
                            );
                        }
                    }
                }
            }
            if !woken_pieces.is_empty() {
                fw.wake_islands_containing(&woken_pieces);
            }
            let new_breaks = &fw.break_events[prev_breaks..];
            report.fracture_breaks_this_step += new_breaks.len();
            let base_id = (fi as u32) * 1000;
            for ev in new_breaks {
                report.impulse_events.push(crate::arena::ArenaImpulseEvent {
                    time_sec: ev.time.seconds(),
                    pos: ev.anchor,
                    normal: [0.0, 1.0, 0.0],
                    impulse_ns: ev.impulse,
                    body_a: base_id + (ev.piece_a.max(0) + 1) as u32,
                    body_b: base_id + (ev.piece_b.max(0) + 1) as u32,
                    material_tag: 0,
                    kind: crate::arena::ArenaEventKind::FractureBreak,
                });
            }
        }

        // 5. Route accumulated reaction wrenches/impulses back into Articulations & RigidBodies
        //    with Scattering / Wave-Variable Robin Impedance Stabilization (Anderson & Spong 1989;
        //    Causin-Gerbeau-Nobile 2005).
        for (si, (solid, reaction)) in solids.iter().zip(total_reactions.iter()).enumerate() {
            report.reactions.push((solid.owner, *reaction));
            if reaction.contact_samples == 0 {
                continue;
            }
            let imp_mag = len3(reaction.linear_impulse);
            if imp_mag > 1e-6 {
                let n_dir = mul3(reaction.linear_impulse, 1.0 / imp_mag);
                let body_a = self.arena_entity_id(solid.owner);
                let kind = match solid.owner {
                    SolidOwner::ArticulationLink { .. } => {
                        crate::arena::ArenaEventKind::ArticulationContact
                    }
                    SolidOwner::RigidBody(_) | SolidOwner::Kinematic(_) => {
                        crate::arena::ArenaEventKind::ContinuumImpact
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
            let (r_char, m_added) = (
                solid.geometry.characteristic_radius(),
                reaction.added_mass.max(0.0),
            );
            let i_added = 0.4 * m_added * r_char * r_char;
            match solid.owner {
                SolidOwner::ArticulationLink { articulation, link } => {
                    if let Some(art_named) = self.articulations.get_mut(articulation) {
                        let art = &mut art_named.domain;
                        let m_link = art
                            .skeleton
                            .joints
                            .get(link)
                            .map_or(1.0, |j| j.inertia.mass.max(1e-3));
                        let i_link = (0.4 * m_link * r_char * r_char).max(1e-5);
                        let (alpha_lin, alpha_ang) =
                            (m_link / (m_link + m_added), i_link / (i_link + i_added));
                        let (lin_stab, ang_stab) = (
                            mul3(reaction.linear_impulse, alpha_lin),
                            mul3(reaction.angular_impulse, alpha_ang),
                        );
                        let (r_shift, inv_dt) = (
                            sub3(solid.pose.trans, art.link_poses()[link].trans),
                            1.0 / dt,
                        );
                        let f = mul3(lin_stab, inv_dt);
                        let t = add3(mul3(ang_stab, inv_dt), cross3(r_shift, f));
                        art.add_external_wrench_world(link, [t[0], t[1], t[2], f[0], f[1], f[2]]);
                    }
                }
                SolidOwner::RigidBody(bi) => {
                    if let Some(body) = self.rigid_bodies.get_mut(bi)
                        && body.is_dynamic()
                    {
                        let inv_m_eff = 1.0 / (1.0 / body.inv_mass + m_added);
                        body.twist.v = add3(body.twist.v, mul3(reaction.linear_impulse, inv_m_eff));
                        let ang_local =
                            body.pose.rot.inverse().rotate_vec(reaction.angular_impulse);
                        let dw_local = std::array::from_fn(|k| {
                            if body.inv_inertia[k] > 0.0 {
                                ang_local[k] / (1.0 / body.inv_inertia[k] + i_added)
                            } else {
                                0.0
                            }
                        });
                        body.twist.omega =
                            add3(body.twist.omega, body.pose.rot.rotate_vec(dw_local));
                    }
                }
                SolidOwner::Kinematic(_) => {}
            }
        }

        // 5b. Execute Wave 2 micro chip fields, acoustic cavities, Flicks O(1) scheduler, and all
        //     4 Dirac coupling port kinds BEFORE step 6 so Articulation external wrenches integrate
        //     on the very same step with exact bilateral momentum conservation.
        self.step_wave2_domains_and_ports(dt, step_flicks, &solids, accel, &mut report)?;

        // 6. Step articulations & dynamic rigid bodies via full XPBD `step_world` (exact OBB/
        //    Capsule/Cup/Convex/Mesh contact manifolds, Coulomb friction, rotational inertia & events).
        for art in &mut self.articulations {
            art.domain
                .step(dt, &self.static_colliders, &mut self.rigid_bodies);
            report
                .impulse_events
                .extend_from_slice(art.domain.rigid_impulse_events());
        }
        let rigid_events = step_rigid_bodies_xpbd_with_materials(
            &mut self.rigid_bodies,
            &self.static_colliders,
            &self.static_collider_materials,
            self.gravity,
            dt,
            2,
        );
        report.impulse_events.extend(rigid_events);
        if !report.contact_ssn_used
            && !report.impulse_events.is_empty()
            && !self.rigid_bodies.is_empty()
        {
            let mut arena = crate::arena::WorldArena::default();
            arena.sync_from_coupled_with_report(self, &report, dt, 0, 0.0);
            let mut cache = crate::accel::AmortizedDeflationCache::default();
            if let Ok(Some(al)) = arena.step_active_contacts_al_ssn_with_writeback(
                accel.as_ref(),
                &mut cache,
                Default::default(),
                &mut self.rigid_bodies,
            ) {
                report.contact_ssn_used = true;
                report.contact_ssn_patch_augmentations = al.patch_augmentations;
                report.contact_ssn_ritz_injections = al.ritz_injections;
            }
        }
        Ok(report)
    }
}

use crate::obstacle::accumulate_reactions;
pub use crate::obstacle::{step_rigid_bodies_xpbd, step_rigid_bodies_xpbd_with_materials};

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
        mul3(v, 1.0 / l)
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
    use gauge_geom::skel::{JointSpec, JointType, LinkCollider, LinkInertia, Skeleton};
    use gauge_geom::sop::seed_box;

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
            mpms: vec![NamedDomain::new("liquid", mpm)],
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
            fluids: vec![NamedDomain::new(
                "blast",
                CoupledFluidDomain::new(fluid, vec![emitter]),
            )],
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
            extra_colliders: Vec::new(),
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
        let mut cloth_dom = CoupledClothDomain::new(cloth_spec, cloth_state);
        cloth_dom.contact_margin = 0.03;

        let mut world = CoupledMultiphysicsWorld {
            articulations: vec![NamedDomain::new("lifter", art)],
            cloths: vec![NamedDomain::new("sheet", cloth_dom)],
            gravity: [0.0, -9.81, 0.0],
            contact_margin: 0.03,
            ..Default::default()
        };

        let qd_before = world.articulations[0].domain.qd[0];
        let mut cloth_imp = 0.0;
        for _ in 0..10 {
            let rep = world.step(1.0 / 120.0).unwrap();
            cloth_imp += rep.cloth_to_solid_impulse_norm;
        }
        let max_cloth_y = world.cloths[0]
            .domain
            .state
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
            world.articulations[0].domain.qd[0] < qd_before,
            "cloth load must decelerate rising gripper link: before={qd_before}, after={}",
            world.articulations[0].domain.qd[0]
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
            rods: vec![NamedDomain::new("rod_0", rod)],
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
        let mut s_a = RigidBody::dynamic_sphere([-0.45, 0.9, 0.0], [3.0, 0.0, 0.0], 0.1, 1.0);
        let mut s_b = RigidBody::dynamic_sphere([-0.28, 0.9, 0.0], [-3.0, 0.0, 0.0], 0.1, 1.0);
        s_a.restitution = 0.9;
        s_b.restitution = 0.9;

        let mut world = CoupledMultiphysicsWorld {
            mpms: vec![NamedDomain::new("water", mpm)],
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
        let mut cloth_dom = CoupledClothDomain::new(cloth_spec, cloth_state);
        cloth_dom.contact_margin = 0.02;

        let s1 = RigidBody::dynamic_sphere([-0.05, 0.36, 0.0], [0.0; 3], 0.16, 1.0);
        let s2 = RigidBody::dynamic_sphere([0.05, 0.36, 0.0], [0.0; 3], 0.16, 1.0);
        let mut world = CoupledMultiphysicsWorld {
            rigid_bodies: vec![s1, s2],
            cloths: vec![NamedDomain::new("cloth_0", cloth_dom)],
            gravity: [0.0; 3],
            contact_margin: 0.02,
            ..Default::default()
        };
        let p_cloth_0: f64 = {
            let c = &world.cloths[0].domain;
            let m = c.spec.operator().mass();
            c.state
                .velocities
                .iter()
                .enumerate()
                .map(|(i, v)| c.spec.area_density * m[i] * v[1])
                .sum()
        };
        let rep = world.step(1.0 / 120.0).unwrap();
        assert!(rep.cloth_to_solid_impulse_norm > 1e-4);
        assert!(
            !rep.impulse_events.is_empty(),
            "coupled solver must emit structured impulse_events for foley/arena"
        );
        let p_cloth_1: f64 = {
            let c = &world.cloths[0].domain;
            let m = c.spec.operator().mass();
            c.state
                .velocities
                .iter()
                .enumerate()
                .map(|(i, v)| c.spec.area_density * m[i] * v[1])
                .sum()
        };
        let p_solids_1: f64 = world
            .rigid_bodies
            .iter()
            .map(|b| (1.0 / b.inv_mass) * b.twist.v[1])
            .sum();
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
            extra_colliders: Vec::new(),
        })
        .unwrap();
        let art = ArticulationState::new(skel, ArticulationConfig::default());
        let mut world = CoupledMultiphysicsWorld {
            mpms: vec![NamedDomain::new("mpm_0", mpm)],
            articulations: vec![NamedDomain::new("paddle", art)],
            gravity: [0.0, -9.81, 0.0],
            ..Default::default()
        };
        for _ in 0..10 {
            world.step(1.0 / 120.0).unwrap();
            let qd = world.articulations[0].domain.qd[0];
            assert!(
                qd.is_finite() && qd.abs() < 60.0,
                "Robin impedance must bound lightweight articulation link velocity: qd={qd}"
            );
        }
    }

    #[test]
    fn coupled_step_routes_three_domains_and_syncs_arena_contact_boundaries() {
        use crate::accel::{
            PhysicsAccelerator, SimSolveResult, SolverBackendKind, SolverDescriptor,
            ZeroModelAccelerator,
        };
        use crate::arena::{ArenaSolverDomain, GeodeNodeRole, WorldArena};

        struct MockCoupledAccel;
        impl PhysicsAccelerator for MockCoupledAccel {
            fn descriptor(&self) -> SolverDescriptor {
                SolverDescriptor {
                    id: "test.coupled.geode0006".into(),
                    name: "MockCoupledGeode0006".into(),
                    kind: SolverBackendKind::EmbeddedAccelerator,
                    deterministic: true,
                    version: "0006".into(),
                }
            }
            fn build_deflation_basis(
                &self,
                op: &crate::accel::DimensionlessOperatorSpec,
                v_null: &[Vec<f64>],
            ) -> Option<SimSolveResult<crate::accel::DeflationBasis>> {
                let col: Vec<f64> = (0..op.n).map(|i| 1.0 + 0.05 * (i as f64)).collect();
                Some(crate::accel::DeflationBasis::from_raw_columns(
                    op,
                    &[col],
                    v_null,
                    1,
                    2.0 / 3.0,
                ))
            }
        }

        let make_world = || {
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            let n = 2usize;
            for iz in 0..=n {
                for ix in 0..=n {
                    let x = (ix as f64 / n as f64 - 0.5) * 0.35;
                    let z = (iz as f64 / n as f64 - 0.5) * 0.35;
                    verts.push([x, 0.38, z]);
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
            cloth_spec.stretch_stiffness = 50.0;
            cloth_spec.bending_stiffness = 1.0;
            let mut cloth_state = cloth_spec.initial_state();
            for v in &mut cloth_state.velocities {
                v[1] = -2.5;
            }
            let mut cloth_dom = CoupledClothDomain::new(cloth_spec, cloth_state);
            cloth_dom.contact_margin = 0.02;
            let free_rigid = RigidBody::dynamic_sphere([1.5, 1.0, 0.0], [0.0; 3], 0.1, 1.0);
            let mut skel = Skeleton::new("contact_arm");
            skel.add_joint(JointSpec {
                name: "end_effector".into(),
                parent: None,
                rest_local: Se3::from_translation([0.0, 0.30, 0.0]),
                joint_type: JointType::Prismatic {
                    axis: [0.0, 1.0, 0.0],
                },
                limits: None,
                inertia: LinkInertia::from_sphere(1.0, 0.12),
                collider: Some(LinkCollider {
                    shape: LinkShape::Sphere { radius: 0.12 },
                    local_pose: Se3::IDENTITY,
                    friction: 0.4,
                    restitution: 0.0,
                }),
                extra_colliders: Vec::new(),
            })
            .unwrap();
            let art = ArticulationState::new(skel, ArticulationConfig::default());

            let mut mpm = MpmSolver::new(MpmConfig {
                dims: [8, 8, 8],
                voxel_size: 0.15,
                origin: [-2.0, 0.0, -0.6],
                gravity: [0.0, -9.81, 0.0],
                ..MpmConfig::default()
            })
            .unwrap();
            let mut cube = seed_box([0.2, 0.2, 0.2], [1, 1, 1]).unwrap();
            for p in &mut cube.positions {
                p[0] -= 1.4;
                p[1] += 0.5;
            }
            mpm.seed_from_geo(&cube, 0.08, 1000.0, [0.0; 3]).unwrap();

            let fluid = FluidGrid::new(FluidConfig {
                dims: [6, 6, 6],
                voxel_size: 0.2,
                origin: [2.0, 0.0, -0.6],
                ..FluidConfig::default()
            })
            .unwrap();

            CoupledMultiphysicsWorld {
                articulations: vec![NamedDomain::new("contact_arm", art)],
                rigid_bodies: vec![free_rigid],
                mpms: vec![NamedDomain::new("mpm_block", mpm)],
                fluids: vec![NamedDomain::new(
                    "plume",
                    CoupledFluidDomain::new(fluid, Vec::new()),
                )],
                cloths: vec![NamedDomain::new("cloth_0", cloth_dom)],
                gravity: [0.0, -9.81, 0.0],
                contact_margin: 0.02,
                ..Default::default()
            }
        };

        let mut world_zm = make_world();
        let zero: Arc<dyn PhysicsAccelerator> = Arc::new(ZeroModelAccelerator);
        let rep_zm = world_zm.step_with_accelerator(1.0 / 120.0, &zero).unwrap();
        assert!(
            !rep_zm.cloth_used_geode && !rep_zm.fluid_used_geode,
            "zero-model accelerator must keep cloth on VBD and fluid on ZeroModel MGPCG"
        );
        assert!(rep_zm.cloth_to_solid_impulse_norm > 1e-4);

        let accel: Arc<dyn PhysicsAccelerator> = Arc::new(MockCoupledAccel);

        let mut world_geode = make_world();
        let dt = 1.0 / 120.0;
        let rep_geode = world_geode.step_with_accelerator(dt, &accel).unwrap();
        assert!(
            rep_geode.cloth_used_geode,
            "installed accelerator must route coupled cloth through variational solver"
        );
        assert!(
            rep_geode.fluid_used_geode,
            "installed accelerator must route obstacle-coupled 3D fluid through coarse-brick SPD preconditioner"
        );
        assert!(
            rep_geode.cloth_to_solid_impulse_norm > 1e-4,
            "two-way cloth -> robot reaction impulse must remain active under accelerated step"
        );
        assert!(
            !rep_geode.impulse_events.is_empty(),
            "robot-cloth contact must emit ArenaImpulseEvents with canonical entity_ids"
        );

        let mut arena = WorldArena::default();
        arena.sync_from_coupled_with_report(&world_geode, &rep_geode, dt, 1, dt);
        let summary = arena.dispatch_summary();
        assert_eq!(summary.zero_model_bodies, 1);
        assert_eq!(summary.geode_bodies, 1);
        assert_eq!(summary.articulation_contact_boundaries, 1);
        assert_eq!(summary.articulation_aba_only_links, 0);
        assert_eq!(summary.geode_nodes, 9);
        assert!(summary.zero_model_nodes > 0);
        assert!(summary.geode_fluid_grid_active);
        assert_eq!(arena.grid_solver_domain(), ArenaSolverDomain::Geode);

        let (active_op, active_map_live) = arena
            .build_geode_active_operator(&[], &[], accel.as_ref())
            .expect("active operator must build on active arena")
            .expect("active operator build succeeds");
        assert_eq!(active_map_live.node_roles.len(), 10);
        let probe = vec![0.25f64; 30];
        let mut out_probe = vec![0.0f64; 30];
        active_op.apply_spd(&probe, &mut out_probe).unwrap();
        assert!(
            probe
                .iter()
                .zip(&out_probe)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                > 0.0
        );

        let (graph, map) = arena.to_geode_active_graph(&[]);
        assert_eq!(graph.num_nodes, summary.geode_nodes + summary.geode_bodies);
        assert_eq!(
            map.node_roles
                .iter()
                .filter(|&&r| r == GeodeNodeRole::DynamicDof)
                .count(),
            9
        );
        assert_eq!(
            map.node_roles
                .iter()
                .filter(|&&r| r == GeodeNodeRole::ContactBoundary)
                .count(),
            1
        );
        let expected_art_eid = world_geode.arena_entity_id(SolidOwner::ArticulationLink {
            articulation: 0,
            link: 0,
        });
        assert_eq!(arena.obs_out.events[0].body_a, expected_art_eid);
        assert!(map.body_lin_node[0].is_none());
        let art_lin = map.body_lin_node[1].expect("contacted ABA link must map into active graph");
        assert!(map.body_ang_node[1].is_none());
        assert_eq!(arena.bodies.flags_owner[1][1], expected_art_eid);
        assert_eq!(
            map.node_roles[art_lin as usize],
            GeodeNodeRole::ContactBoundary
        );
        assert!(!graph.free_mask[art_lin as usize]);
    }

    #[test]
    fn coupled_multiphysics_world_steps_tet_fem_and_fracture_and_syncs_arena() {
        use crate::arena::WorldArena;
        use crate::fracture::{FractureSimConfig, FractureWorld};
        use crate::tet::TetMeshSpec;
        use crate::world::DEFAULT_STEP_FLICKS;

        let tet = TetMeshSpec::box_grid(
            [2, 2, 2],
            [0.4, 0.4, 0.4],
            [-0.2, 0.3, -0.2],
            DEFAULT_STEP_FLICKS,
        )
        .unwrap();
        let tet_state = tet.initial_state();

        let wall_geo = seed_box([0.5, 0.5, 0.2], [1, 1, 1]).unwrap();
        let sites = vec![[-0.15, 0.0, 0.0], [0.15, 0.0, 0.0]];
        let frac = gauge_geom::sop::voronoi_fracture(&wall_geo, &sites, "inside").unwrap();
        let fracture = FractureWorld::from_fracture_result(
            &frac,
            FractureSimConfig {
                glue_strength: 1e-2,
                ..FractureSimConfig::default()
            },
        )
        .unwrap();

        let mut world = CoupledMultiphysicsWorld {
            tet_bodies: vec![NamedDomain::new("tet_0", (tet, tet_state))],
            fractures: vec![NamedDomain::new("wall", fracture)],
            ..Default::default()
        };
        let _rep = world.step(1.0 / 120.0).unwrap();
        assert!(world.tet_bodies[0]
            .domain
            .1
            .positions
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
        let mut arena = WorldArena::default();
        arena.sync_from_coupled(&world, 1.0 / 120.0, 1, 1.0 / 120.0);
        assert_eq!(
            arena.nodes.len(),
            world.tet_bodies[0].domain.1.positions.len()
        );
        assert_eq!(arena.bodies.len(), world.fractures[0].domain.pieces.len());
    }

    #[test]
    fn coupled_multiphysics_world_executes_contact_al_ssn_and_dirac_schur_e2e() {
        let side = 4usize;
        let mut verts = Vec::with_capacity(side * side);
        let mut tris = Vec::new();
        for r in 0..side {
            for c in 0..side {
                verts.push([c as f64 * 0.15, 0.005, r as f64 * 0.15]);
            }
        }
        for r in 0..side - 1 {
            for c in 0..side - 1 {
                let a = (r * side + c) as u32;
                let (b, d, e) = (a + 1, a + side as u32, a + side as u32 + 1);
                tris.push([a, b, e]);
                tris.push([a, e, d]);
            }
        }
        let mut spec =
            SurfaceMeshSpec::try_new(verts.clone(), tris, crate::world::DEFAULT_STEP_FLICKS)
                .unwrap();
        spec.stretch_stiffness = 200.0;
        spec.area_density = 1.0;
        let state = spec.initial_state();
        let mut cloth_c = CoupledClothDomain::new(spec.clone(), state.clone());
        cloth_c.contact_margin = 0.02;

        // 1. Cloth falling onto floor plane -> executes MatrixFreeContactAlSsn::solve_with_deflation.
        let mut world_contact = CoupledMultiphysicsWorld {
            cloths: vec![NamedDomain::new("floor_cloth", cloth_c)],
            static_colliders: vec![Collider::Plane {
                normal: [0.0, 1.0, 0.0],
                offset: 0.0,
            }],
            gravity: [0.0, -9.81, 0.0],
            contact_margin: 0.02,
            ..Default::default()
        };
        let rep_c = world_contact.step(1.0 / 60.0).unwrap();
        assert!(
            rep_c.contact_ssn_used,
            "CoupledMultiphysicsWorld must execute MatrixFreeContactAlSsn on active floor contact"
        );
        assert!(
            world_contact.cloths[0]
                .domain
                .state
                .positions
                .iter()
                .all(|p| p[1] > -1e-6),
            "cloth penetrated floor plane"
        );

        // 2. Cloth coupled to dynamic rigid body via PHS Dirac port -> executes zero-shot Dirac-Schur.
        let rb = RigidBody::dynamic_sphere([0.22, 0.25, 0.22], [0.0, -0.4, 0.0], 0.1, 1.5);
        let port = crate::port_hamiltonian::CouplingPort {
            a: crate::port_hamiltonian::PortEndpoint::RigidBody(0),
            b: crate::port_hamiltonian::PortEndpoint::SurfaceVertex(5),
            rest_offset: sub3(rb.pose.trans, verts[5]),
            stiffness: 1.0e4,
            damping: 0.0,
        };
        let mut world_ds = CoupledMultiphysicsWorld {
            rigid_bodies: vec![rb],
            cloths: vec![NamedDomain::new(
                "phs_cloth",
                CoupledClothDomain::new(spec, state),
            )],
            phs_ports: vec![port],
            gravity: [0.0; 3],
            ..Default::default()
        };
        let rep_ds = world_ds.step(1.0 / 60.0).unwrap();
        assert!(
            rep_ds.dirac_schur_used && rep_ds.dirac_schur_basis_rank > 0,
            "CoupledMultiphysicsWorld with phs_ports must execute Dirac-Schur: {rep_ds:?}"
        );
        assert!(
            world_ds.cloths[0].domain.state.velocities[5][1] < 0.0,
            "Dirac port must pull attached cloth vertex downward with descending rigid body"
        );
    }

    #[test]
    fn capsule_and_hollow_cup_rigid_contacts_are_real_and_non_box_approximated() {
        use crate::solver::step_world;
        use crate::world::WorldSpec;

        // 1. Dynamic Capsule landing on y=0 plane and colliding with a dynamic sphere.
        let mut cap =
            RigidBody::dynamic_capsule([0.0, 0.22, 0.0], [0.0, -1.5, 0.0], 0.08, 0.3, 1.2);
        cap.restitution = 0.4;
        let sphere = RigidBody::dynamic_sphere([0.0, 0.50, 0.10], [0.0, -1.0, 0.0], 0.08, 0.6);
        let floor = RigidBody::static_plane([0.0, 1.0, 0.0], 0.0);
        let spec = WorldSpec {
            gravity: [0.0, -9.81, 0.0],
            substeps: 4,
            step_flicks: crate::world::DEFAULT_STEP_FLICKS,
            bodies: vec![cap, sphere, floor],
            constraints: Vec::new(),
            particles: None,
        };
        let mut st = spec.initial_state();
        for _ in 0..30 {
            step_world(&spec, &mut st);
        }
        assert!(
            st.bodies[0].pose.trans[1] >= 0.07 && st.bodies[0].pose.trans[1].is_finite(),
            "capsule must rest on floor without tunneling: y={}",
            st.bodies[0].pose.trans[1]
        );
        assert!(
            st.bodies[1].pose.trans[1] > st.bodies[0].pose.trans[1],
            "sphere must collide with capsule rather than passing through"
        );

        // 2. Hollow static Cup catches a falling ball inside its open cavity (y_bottom = 0.04,
        //    rim at y = 0.30, inner_radius = 0.16) instead of blocking it at a solid AABB top!
        let mut cup =
            RigidBody::dynamic_cup([0.0, 0.0, 0.0], [0.0; 3], 0.20, 0.16, 0.30, 0.04, 5.0);
        cup.inv_mass = 0.0;
        cup.inv_inertia = [0.0; 3];
        let ball = RigidBody::dynamic_sphere([0.0, 0.38, 0.0], [0.0, -0.5, 0.0], 0.05, 0.2);
        let cup_spec = WorldSpec {
            gravity: [0.0, -9.81, 0.0],
            substeps: 4,
            step_flicks: crate::world::DEFAULT_STEP_FLICKS,
            bodies: vec![cup, ball],
            constraints: Vec::new(),
            particles: None,
        };
        let mut cup_st = cup_spec.initial_state();
        for _ in 0..45 {
            step_world(&cup_spec, &mut cup_st);
        }
        let ball_y = cup_st.bodies[1].pose.trans[1];
        assert!(
            (0.08..0.22).contains(&ball_y),
            "ball must drop INTO hollow cup cavity (below rim y=0.30) and rest on bottom (0.04+0.05=0.09): ball_y={ball_y}"
        );
    }

    #[test]
    fn tet_mesh_from_geo_table_builds_real_volumetric_tets_from_surface_and_explicit_tets() {
        use crate::tet::TetMeshSpec;
        use gauge_geom::geo::GeoTable;
        use gauge_geom::sop::seed_sphere;

        // 1. Closed surface box -> real 3D conformal tet volume matching bounds.
        let box_geo = seed_box([0.4, 0.2, 0.6], [1, 1, 1]).unwrap();
        let tet_box =
            TetMeshSpec::from_geo_table(&box_geo, crate::world::DEFAULT_STEP_FLICKS).unwrap();
        assert!(tet_box.tets().len() >= 40);
        let vol_box: f64 = tet_box.nodal_volumes().iter().sum();
        assert!(
            (vol_box - 0.4 * 0.2 * 0.6).abs() < 1e-6,
            "conformal box tet volume must equal exact box volume: {vol_box}"
        );

        // 2. Closed surface sphere -> sculpted interior tets (strictly less volume than AABB cube).
        let sph_geo = seed_sphere(0.3, 2).unwrap();
        let tet_sph =
            TetMeshSpec::from_geo_table(&sph_geo, crate::world::DEFAULT_STEP_FLICKS).unwrap();
        assert!(tet_sph.tets().len() >= 20);
        let vol_sph: f64 = tet_sph.nodal_volumes().iter().sum();
        assert!(
            vol_sph > 0.03 && vol_sph < 0.6_f64.powi(3),
            "sculpted sphere tet volume must be strictly smaller than bounding cube: {vol_sph}"
        );

        // 3. Explicit 4-vertex tetrahedral primitive GeoTable -> direct exact path.
        let mut explicit = GeoTable::new();
        explicit.positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        explicit.add_polygon(&[0, 1, 2, 3]).unwrap();
        let tet_exp =
            TetMeshSpec::from_geo_table(&explicit, crate::world::DEFAULT_STEP_FLICKS).unwrap();
        assert_eq!(tet_exp.tets().len(), 1);
        let vol_exp: f64 = tet_exp.nodal_volumes().iter().sum();
        assert!((vol_exp - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn multi_domain_world_steps_multiple_instances_per_cloth_ipc_and_multi_fracture_breaks() {
        use crate::arena::{ArenaEventKind, WorldArena};
        use crate::fracture::{FractureSimConfig, FractureWorld};
        use crate::world::DEFAULT_STEP_FLICKS;

        let make_sheet = |x_off: f64, y_off: f64, use_ipc: bool| {
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            for iz in 0..=2 {
                for ix in 0..=2 {
                    verts.push([x_off + ix as f64 * 0.15, y_off, iz as f64 * 0.15]);
                }
            }
            for iz in 0..2 {
                for ix in 0..2 {
                    let a = (iz * 3 + ix) as u32;
                    tris.push([a, a + 1, a + 4]);
                    tris.push([a, a + 4, a + 3]);
                }
            }
            let mut spec = SurfaceMeshSpec::try_new(verts, tris, DEFAULT_STEP_FLICKS).unwrap();
            spec.stretch_stiffness = 60.0;
            let state = spec.initial_state();
            let mut dom = CoupledClothDomain::new(spec, state);
            dom.use_ipc = use_ipc;
            dom.contact_margin = 0.015;
            dom
        };

        let make_mpm = |ox: f64| {
            let mut m = MpmSolver::new(MpmConfig {
                dims: [8, 8, 8],
                voxel_size: 0.12,
                origin: [ox - 0.48, 0.0, -0.48],
                gravity: [0.0, -9.81, 0.0],
                ..MpmConfig::default()
            })
            .unwrap();
            m.add_particle([ox, 0.5, 0.0], [0.0; 3], 0.2, 1e-3).unwrap();
            m
        };

        let make_fluid = |ox: f32| {
            let grid = FluidGrid::new(FluidConfig {
                dims: [6, 6, 6],
                voxel_size: 0.15,
                origin: [ox - 0.45, 0.0, -0.45],
                ..FluidConfig::default()
            })
            .unwrap();
            let em = FluidEmitter {
                center: [ox, 0.3, 0.0],
                radius: 0.2,
                density_rate: 4.0,
                temperature: 450.0,
                fuel_rate: 0.0,
                velocity: [0.0, 1.0, 0.0],
            };
            CoupledFluidDomain::new(grid, vec![em])
        };

        let make_fracture = |cx: f64| {
            let mut geo = seed_box([0.4, 0.4, 0.2], [1, 1, 1]).unwrap();
            for p in &mut geo.positions {
                p[0] += cx;
                p[1] += 0.3;
            }
            let sites = vec![[cx - 0.1, 0.3, 0.0], [cx + 0.1, 0.3, 0.0]];
            let res = gauge_geom::sop::voronoi_fracture(&geo, &sites, "inside").unwrap();
            let mut fw = FractureWorld::from_fracture_result(
                &res,
                FractureSimConfig {
                    glue_strength: 1e-3,
                    ..FractureSimConfig::default()
                },
            )
            .unwrap();
            fw.apply_impact_impulse([cx, 0.3, 0.0], 0.5, [0.0, 0.0, 25.0]);
            fw
        };

        let mut world = CoupledMultiphysicsWorld {
            static_colliders: vec![Collider::Plane {
                normal: [0.0, 1.0, 0.0],
                offset: 0.0,
            }],
            mpms: vec![
                NamedDomain::new("mpm_a", make_mpm(-2.0)),
                NamedDomain::new("mpm_b", make_mpm(2.0)),
            ],
            fluids: vec![
                NamedDomain::new("fluid_a", make_fluid(-3.5)),
                NamedDomain::new("fluid_b", make_fluid(3.5)),
            ],
            cloths: vec![
                NamedDomain::new("cloth_ipc", make_sheet(-0.5, 0.2, true)),
                NamedDomain::new("cloth_var", make_sheet(0.5, 0.02, false)),
            ],
            fractures: vec![
                NamedDomain::new("frac_a", make_fracture(-1.2)),
                NamedDomain::new("frac_b", make_fracture(1.2)),
            ],
            ..Default::default()
        };
        world.add_rigid_body_named(
            "capsule_0",
            RigidBody::dynamic_capsule([0.0, 0.4, 1.0], [0.0; 3], 0.06, 0.2, 1.0),
        );
        assert_eq!(world.find_rigid_body("capsule_0"), Some(0));
        assert_eq!(world.find_cloth("cloth_var"), Some(1));
        assert_eq!(world.find_fracture("frac_b"), Some(1));

        let mpm_a_y0 = world.mpms[0].domain.particles()[0].pos[1];
        let mpm_b_y0 = world.mpms[1].domain.particles()[0].pos[1];
        let cloth_ipc_y0 = world.cloths[0].domain.state.positions[0][1];
        let cloth_var_y0 = world.cloths[1].domain.state.positions[0][1];

        let mut total_breaks = 0usize;
        let mut saw_break_event = false;
        for _ in 0..4 {
            let rep = world.step(1.0 / 60.0).unwrap();
            total_breaks += rep.fracture_breaks_this_step;
            saw_break_event |= rep
                .impulse_events
                .iter()
                .any(|e| e.kind == ArenaEventKind::FractureBreak);
        }

        // Both MPMs advanced under gravity.
        assert!(world.mpms[0].domain.particles()[0].pos[1] < mpm_a_y0);
        assert!(world.mpms[1].domain.particles()[0].pos[1] < mpm_b_y0);
        // Both fluids injected density independently.
        assert!(world.fluids[0]
            .domain
            .grid
            .density_slice()
            .iter()
            .any(|&d| d > 0.0));
        assert!(world.fluids[1]
            .domain
            .grid
            .density_slice()
            .iter()
            .any(|&d| d > 0.0));
        // Both cloths (IPC and non-IPC variational) stepped and stayed above floor y=0.
        assert!(world.cloths[0].domain.state.positions[0][1] < cloth_ipc_y0);
        assert!(world.cloths[1].domain.state.positions[0][1] != cloth_var_y0);
        assert!(world.cloths[1]
            .domain
            .state
            .positions
            .iter()
            .all(|p| p[1] >= -1e-4));
        // Both fractures broke and emitted FractureBreak events.
        assert!(
            total_breaks >= 2,
            "expected >= 2 breaks across 2 fracture domains, got {total_breaks}"
        );
        assert!(saw_break_event, "expected FractureBreak ArenaImpulseEvent");

        // WorldArena syncs all multi-domain instances cleanly.
        let mut arena = WorldArena::default();
        arena.sync_from_coupled(&world, 1.0 / 60.0, 4, 4.0 / 60.0);
        // 1 capsule + 2+2 fracture pieces = 5 bodies; 9+9 cloth + 1+1 mpm = 20 nodes.
        assert!(arena.bodies.len() >= 5);
        assert_eq!(arena.nodes.len(), 20);
        assert!(arena.grid.active_bricks > 0);
    }

    #[test]
    fn wave2_dirac_ports_conserve_momentum_2nd_law_and_preserve_vibro_macro_pos() {
        use gauge_geom::skel::{JointSpec, JointType, LinkInertia, Skeleton};
        use gauge_spacetime::physics::{DiracCouplingKind, DiracPortDecl};

        // 1. Bilateral Fluid <-> Rigid momentum conservation (gravity = 0, no emitters).
        let mut fl_grid = FluidGrid::new(FluidConfig {
            dims: [4, 4, 4],
            voxel_size: 0.25,
            origin: [-0.5, -0.5, -0.5],
            ..FluidConfig::default()
        })
        .unwrap();
        fl_grid.add_uniform_velocity_delta([2.0, 0.0, 0.0]);
        let mut w_fsi = CoupledMultiphysicsWorld {
            gravity: [0.0; 3],
            fluids: vec![NamedDomain::new(
                "air",
                CoupledFluidDomain::new(fl_grid, Vec::new()),
            )],
            ..Default::default()
        };
        w_fsi.add_rigid_body_named(
            "vane",
            RigidBody::dynamic_sphere([5.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 0.1, 2.0),
        );
        w_fsi
            .attach_dirac_port(&DiracPortDecl {
                id: "fsi".to_owned(),
                endpoint_a: "air".to_owned(),
                endpoint_b: "vane".to_owned(),
                kind: DiracCouplingKind::FluidStructure,
                z0_impedance: 10.0,
                multirate_substeps: None,
            })
            .unwrap();
        let (v_fl0, m_fl) = w_fsi.fluids[0].domain.grid.mean_velocity_and_mass();
        let p_tot_0 = add3(mul3(v_fl0, m_fl), mul3(w_fsi.rigid_bodies[0].twist.v, 2.0));
        // Direct Wave-2 Dirac port step (isolating out static outer box wall pressure projection)
        // must conserve total linear momentum (Fluid + Rigid) to f32 MAC precision!
        let mut rep_fsi = CouplingStepReport::default();
        let zero_acc: Arc<dyn crate::accel::PhysicsAccelerator> =
            Arc::new(crate::accel::ZeroModelAccelerator);
        w_fsi
            .step_wave2_domains_and_ports(
                1.0 / 120.0,
                gauge_spacetime::time::FLICKS_PER_SECOND / 120,
                &[],
                &zero_acc,
                &mut rep_fsi,
            )
            .unwrap();
        let (v_fl1, _) = w_fsi.fluids[0].domain.grid.mean_velocity_and_mass();
        let p_tot_1 = add3(mul3(v_fl1, m_fl), mul3(w_fsi.rigid_bodies[0].twist.v, 2.0));
        assert!(
            (v_fl1[0] - v_fl0[0]).abs() > 1e-4,
            "FluidStructure port must modify fluid MAC velocity directly: {} -> {}",
            v_fl0[0],
            v_fl1[0]
        );
        assert!(
            len3(sub3(p_tot_1, p_tot_0)) < 1e-5,
            "Fluid <-> Rigid Dirac port must conserve total linear momentum: p0={p_tot_0:?} p1={p_tot_1:?}"
        );
        let _ = w_fsi.step(1.0 / 120.0).unwrap();

        // 2. Bilateral Mpm <-> Rigid exact momentum conservation (gravity = 0, interior away from MPM wall pad).
        let mut mpm = MpmSolver::new(MpmConfig {
            dims: [12, 12, 12],
            voxel_size: 0.2,
            origin: [-1.2, -1.2, -1.2],
            gravity: [0.0; 3],
            linear_damping: 0.0,
            ..MpmConfig::default()
        })
        .unwrap();
        mpm.add_particle([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], 0.4, 1e-3)
            .unwrap();
        mpm.add_particle([0.05, 0.0, 0.0], [3.0, 0.0, 0.0], 0.6, 1e-3)
            .unwrap();
        let mut w_mpm = CoupledMultiphysicsWorld {
            gravity: [0.0; 3],
            mpms: vec![NamedDomain::new("gel", mpm)],
            ..Default::default()
        };
        w_mpm.add_rigid_body_named(
            "sled",
            RigidBody::dynamic_sphere([4.0, 0.0, 0.0], [-1.0, 0.0, 0.0], 0.1, 2.5),
        );
        w_mpm
            .attach_dirac_port(&DiracPortDecl {
                id: "mpm_mech".to_owned(),
                endpoint_a: "gel".to_owned(),
                endpoint_b: "sled".to_owned(),
                kind: DiracCouplingKind::Mechanical,
                z0_impedance: 12.0,
                multirate_substeps: None,
            })
            .unwrap();
        let mpm_mom = |m: &MpmSolver| {
            m.particles()
                .iter()
                .fold([0.0; 3], |acc, pt| add3(acc, mul3(pt.vel, pt.mass)))
        };
        let p0 = add3(
            mpm_mom(&w_mpm.mpms[0].domain),
            mul3(w_mpm.rigid_bodies[0].twist.v, 2.5),
        );
        let _ = w_mpm.step(1.0 / 240.0).unwrap();
        let p1 = add3(
            mpm_mom(&w_mpm.mpms[0].domain),
            mul3(w_mpm.rigid_bodies[0].twist.v, 2.5),
        );
        assert!(
            len3(sub3(p1, p0)) < 1e-10,
            "Mpm <-> Rigid Dirac port must conserve total momentum to 1e-10: p0={p0:?} p1={p1:?}"
        );

        // 3. Articulation <-> Cloth bilateral port accelerates articulation link via wrench!
        let skel = Skeleton {
            name: "slider".to_owned(),
            joints: vec![JointSpec {
                name: "j0".to_owned(),
                parent: None,
                joint_type: JointType::Prismatic {
                    axis: [1.0, 0.0, 0.0],
                },
                rest_local: Se3::IDENTITY,
                limits: None,
                inertia: LinkInertia {
                    mass: 2.0,
                    com: [0.0; 3],
                    inertia: [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]],
                },
                collider: None,
                extra_colliders: Vec::new(),
            }],
        };
        let art = ArticulationState::new(
            skel,
            ArticulationConfig {
                gravity: [0.0; 3],
                ..Default::default()
            },
        );
        let cloth_spec = SurfaceMeshSpec::try_new(
            vec![
                [2.0, 0.0, 0.0],
                [2.5, 0.0, 0.0],
                [2.5, 0.0, 0.5],
                [2.0, 0.0, 0.5],
            ],
            vec![[0, 1, 2], [0, 2, 3]],
            705_600_000 / 240,
        )
        .unwrap();
        let mut cloth_state = cloth_spec.initial_state();
        cloth_state.velocities.fill([4.0, 0.0, 0.0]);
        let mut w_ac = CoupledMultiphysicsWorld {
            gravity: [0.0; 3],
            articulations: vec![NamedDomain::new("arm", art)],
            cloths: vec![NamedDomain::new(
                "sail",
                CoupledClothDomain {
                    spec: cloth_spec,
                    state: cloth_state,
                    contact_margin: 0.01,
                    use_ipc: false,
                    self_collision: false,
                },
            )],
            ..Default::default()
        };
        w_ac.attach_dirac_port(&DiracPortDecl {
            id: "arm_sail".to_owned(),
            endpoint_a: "arm".to_owned(),
            endpoint_b: "sail".to_owned(),
            kind: DiracCouplingKind::Mechanical,
            z0_impedance: 15.0,
            multirate_substeps: None,
        })
        .unwrap();
        let _ = w_ac.step(1.0 / 240.0).unwrap();
        assert!(
            w_ac.articulations[0].domain.qd[0] > 1e-4,
            "Articulation <-> Cloth Dirac port must accelerate articulation joint via wrench: qd={:?}",
            w_ac.articulations[0].domain.qd
        );

        // 4. ElectroThermoElastic Chip <-> Chip with tiny z0=1e-4 stays 2nd-law bounded (no overshoot!).
        let mut chip_hot = crate::port_hamiltonian::CochainFieldSolver::new(
            crate::port_hamiltonian::CochainFieldConfig {
                dims: [3, 3, 1],
                axiom_mask: crate::accel::AxiomMask::DIFFUSION,
                convective_coeff_w_m2k: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        chip_hot.apply_external_heat_flux(&vec![0.5; chip_hot.node_count()]);
        let _ = chip_hot
            .step_with_accelerator(0.1, None, None, &crate::accel::ZeroModelAccelerator)
            .unwrap();
        let t_hot0 = chip_hot.temperature_field()[0];
        let chip_cold = crate::port_hamiltonian::CochainFieldSolver::new(
            crate::port_hamiltonian::CochainFieldConfig {
                dims: [3, 3, 1],
                axiom_mask: crate::accel::AxiomMask::DIFFUSION,
                convective_coeff_w_m2k: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let t_cold0 = chip_cold.temperature_field()[0];
        assert!(t_hot0 > t_cold0 + 1.0);
        let mut w_th = CoupledMultiphysicsWorld {
            gravity: [0.0; 3],
            chip_fields: vec![
                NamedDomain::new("hot", chip_hot),
                NamedDomain::new("cold", chip_cold),
            ],
            ..Default::default()
        };
        w_th.attach_dirac_port(&DiracPortDecl {
            id: "thermal_bridge".to_owned(),
            endpoint_a: "hot".to_owned(),
            endpoint_b: "cold".to_owned(),
            kind: DiracCouplingKind::ElectroThermoElastic,
            z0_impedance: 1e-4, // Extreme conductance that would overshoot without 2nd-law bound!
            multirate_substeps: None,
        })
        .unwrap();
        for _ in 0..4 {
            let _ = w_th.step(0.05).unwrap();
        }
        let t_hot1 = w_th.chip_fields[0].domain.temperature_field()[0];
        let t_cold1 = w_th.chip_fields[1].domain.temperature_field()[0];
        assert!(
            t_hot1 >= t_cold0 - 1e-6 && t_hot1 <= t_hot0 + 1e-6 && t_cold1 >= t_cold0 - 1e-6 && t_cold1 <= t_hot0 + 1e-6,
            "Chip <-> Chip thermal port must never overshoot equilibrium: [{t_cold0}, {t_hot0}] -> hot={t_hot1}, cold={t_cold1}"
        );

        // 5. VibroAcoustic port adopts real macro_mass = 3.5 and preserves continuous macro_pos!
        let cav = crate::acoustics::CoupledAcousticCavity::new(
            [4, 3, 4],
            0.5,
            [-1.0, 0.0, -1.0],
            343.0,
            1.225,
            &[],
        )
        .unwrap();
        let mut w_va = CoupledMultiphysicsWorld {
            gravity: [0.0; 3],
            acoustic_cavities: vec![NamedDomain::new("cav", cav)],
            ..Default::default()
        };
        w_va.add_rigid_body_named(
            "bell",
            RigidBody::dynamic_sphere([0.0, 0.5, 0.0], [0.0, -3.0, 0.0], 0.1, 3.5),
        );
        w_va.attach_dirac_port(&DiracPortDecl {
            id: "bell_cav".to_owned(),
            endpoint_a: "bell".to_owned(),
            endpoint_b: "cav".to_owned(),
            kind: DiracCouplingKind::VibroAcoustic,
            z0_impedance: 12.0,
            multirate_substeps: Some(200),
        })
        .unwrap();
        assert!(
            (w_va.dirac_ports[0]
                .multirate_port
                .as_ref()
                .unwrap()
                .macro_mass
                - 3.5)
                .abs()
                < 1e-12,
            "VibroAcoustic port must adopt real attached body mass 3.5"
        );
        let _ = w_va.step(1.0 / 240.0).unwrap();
        let pos1 = w_va.dirac_ports[0]
            .multirate_port
            .as_ref()
            .unwrap()
            .macro_pos;
        assert!(pos1.abs() > 1e-5, "step 1 must advance macro_pos: {pos1}");
        let _ = w_va.step(1.0 / 240.0).unwrap();
        let pos2 = w_va.dirac_ports[0]
            .multirate_port
            .as_ref()
            .unwrap()
            .macro_pos;
        assert!(
            pos2.abs() > pos1.abs(),
            "step 2 must continue integrating macro_pos continuously rather than resetting to 0: pos1={pos1} pos2={pos2}"
        );
    }

    #[test]
    fn p1_real_dirac_cayley_fsi_ete_and_adelic_guard() {
        use gauge_spacetime::physics::{DiracCouplingKind, DiracPortDecl};

        // 1. Mechanical Cayley-Tustin elastic port stores real energy & conserves momentum.
        let mut w_m = CoupledMultiphysicsWorld {
            gravity: [0.0; 3],
            ..Default::default()
        };
        w_m.add_rigid_body_named(
            "a",
            RigidBody::dynamic_sphere([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], 0.1, 2.0),
        );
        w_m.add_rigid_body_named(
            "b",
            RigidBody::dynamic_sphere([0.5, 0.0, 0.0], [-1.0, 0.0, 0.0], 0.1, 3.0),
        );
        w_m.attach_dirac_port(&DiracPortDecl {
            id: "mech_ab".to_owned(),
            endpoint_a: "a".to_owned(),
            endpoint_b: "b".to_owned(),
            kind: DiracCouplingKind::Mechanical,
            z0_impedance: 4.0,
            multirate_substeps: None,
        })
        .unwrap();
        let p0 = 2.0 * w_m.rigid_bodies[0].twist.v[0] + 3.0 * w_m.rigid_bodies[1].twist.v[0];
        let _ = w_m.step(1.0 / 120.0).unwrap();
        let p1 = 2.0 * w_m.rigid_bodies[0].twist.v[0] + 3.0 * w_m.rigid_bodies[1].twist.v[0];
        assert!((p1 - p0).abs() < 1e-9, "momentum drift: p0={p0} p1={p1}");
        assert!(
            w_m.dirac_ports[0].stored_energy_j > 0.0,
            "Cayley-Tustin port must store reversible elastic energy"
        );

        // 2. FluidStructure Redheffer-Cayley port localizes momentum exchange to coupling shell.
        let mut w_fsi = CoupledMultiphysicsWorld {
            gravity: [0.0; 3],
            ..Default::default()
        };
        let fl_cfg = crate::fluid::FluidConfig {
            dims: [12, 12, 12],
            voxel_size: 0.1,
            origin: [0.0, 0.0, 0.0],
            ..Default::default()
        };
        let grid = crate::fluid::FluidGrid::new(fl_cfg).unwrap();
        w_fsi.fluids.push(NamedDomain::new(
            "fl".to_owned(),
            CoupledFluidDomain {
                grid,
                emitters: Vec::new(),
            },
        ));
        w_fsi.add_rigid_body_named(
            "probe",
            RigidBody::dynamic_sphere([0.2, 0.2, 0.2], [3.0, 0.0, 0.0], 0.1, 2.0),
        );
        w_fsi
            .attach_dirac_port(&DiracPortDecl {
                id: "fsi_p".to_owned(),
                endpoint_a: "fl".to_owned(),
                endpoint_b: "probe".to_owned(),
                kind: DiracCouplingKind::FluidStructure,
                z0_impedance: 5.0,
                multirate_substeps: None,
            })
            .unwrap();
        let _ = w_fsi.step(1.0 / 120.0).unwrap();
        let u_slice = w_fsi.fluids[0].domain.grid.velocity_slices().0;
        let near_u = u_slice[(2 * 12 + 2) * 13 + 2].abs();
        let far_u = u_slice[(11 * 12 + 11) * 13 + 11].abs();
        assert!(
            near_u > far_u * 2.0 + 1e-6,
            "localized FSI shell must excite near fluid more than far corner: near={near_u}, far={far_u}"
        );

        // 3. Open Problem #904 Adelic guarded PCG falls back cleanly on corrupt preconditioner.
        struct BadPrecond;
        impl crate::accel::SpdOperator for BadPrecond {
            fn apply_spd(&self, _r: &[f64], z: &mut [f64]) -> crate::accel::SimSolveResult<()> {
                for v in z {
                    *v = f64::NAN;
                }
                Ok(())
            }
        }
        let k_mat = gauge_geom::dec::CsrMatrix::from_triplets(
            3,
            3,
            &[
                (0, 0, 4.0),
                (0, 1, -1.0),
                (1, 0, -1.0),
                (1, 1, 4.0),
                (1, 2, -1.0),
                (2, 1, -1.0),
                (2, 2, 4.0),
            ],
        )
        .unwrap();
        let rhs = [1.0, 2.0, 3.0];
        let mut u = [0.0; 3];
        let bad = BadPrecond;
        let (_, rel_res, _) = crate::accel::solve_csr_pcg_certified_adelic_guarded(
            &k_mat,
            &rhs,
            &mut u,
            Some(&bad),
            None,
            None,
            (1e-10, 50),
        )
        .expect("Adelic guard must fall back cleanly to FP64 ZeroModel");
        assert!(rel_res < 1e-9 && u.iter().all(|v| v.is_finite()));
    }
}
