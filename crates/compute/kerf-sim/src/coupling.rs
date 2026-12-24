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

use kerf_geom::lie::{Se3, Twist};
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

/// Resolved domain reference targeting any box inside [`CoupledMultiphysicsWorld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiracDomainRef {
    RigidBody(usize),
    Articulation(usize),
    Mpm(usize),
    Fluid(usize),
    Cloth(usize),
    TetFem(usize),
    Rod(usize),
    Fracture(usize),
    ChipField(usize),
    AcousticCavity(usize),
}

/// Resolved bidirectional Dirac coupling port bridging two named domains in
/// [`CoupledMultiphysicsWorld`] across Mechanical, FluidStructure, ElectroThermoElastic, or
/// VibroAcoustic (`MultirateDiracPort` + passivity clamp) boundaries.
#[derive(Clone, Debug)]
pub struct ResolvedDiracPort {
    pub id: String,
    pub domain_a: DiracDomainRef,
    pub domain_b: DiracDomainRef,
    pub kind: kerf_model::world::DiracCouplingKind,
    pub z0_impedance: f64,
    pub multirate_substeps: Option<u32>,
    pub multirate_port: Option<crate::acoustics::MultirateDiracPort>,
}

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
    pub dirac_ports: Vec<ResolvedDiracPort>,
    pub clock_strata: kerf_model::world::MultirateClockStrata,
    pub scheduler: crate::acoustics::FlicksMultirateScheduler,
    pub current_flicks: i64,
    pub gravity: [f64; 3],
    /// Default unilateral contact margin for Tet FEM and newly attached continua (meters).
    pub contact_margin: f64,
    /// Optional power-conserving Port-Hamiltonian coupling ports solved via zero-shot Dirac–Schur.
    pub phs_ports: Vec<crate::port_hamiltonian::CouplingPort>,
}

impl Default for CoupledMultiphysicsWorld {
    fn default() -> Self {
        let clock_strata = kerf_model::world::MultirateClockStrata::default();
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
            dirac_ports: Vec::new(),
            clock_strata,
            scheduler,
            current_flicks: 0,
            gravity: [0.0, -9.81, 0.0],
            contact_margin: 0.015,
            phs_ports: Vec::new(),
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

    pub fn find_chip(&self, id: &str) -> Option<usize> {
        self.chip_fields.iter().position(|d| d.id == id)
    }

    pub fn find_acoustic_cavity(&self, id: &str) -> Option<usize> {
        self.acoustic_cavities.iter().position(|d| d.id == id)
    }

    /// Resolve any declared domain ID across all 10 physical domain families.
    pub fn resolve_domain_ref(&self, id: &str) -> Option<DiracDomainRef> {
        self.find_rigid_body(id)
            .map(DiracDomainRef::RigidBody)
            .or_else(|| self.find_articulation(id).map(DiracDomainRef::Articulation))
            .or_else(|| self.find_mpm(id).map(DiracDomainRef::Mpm))
            .or_else(|| self.find_fluid(id).map(DiracDomainRef::Fluid))
            .or_else(|| self.find_cloth(id).map(DiracDomainRef::Cloth))
            .or_else(|| self.find_tet(id).map(DiracDomainRef::TetFem))
            .or_else(|| self.find_rod(id).map(DiracDomainRef::Rod))
            .or_else(|| self.find_fracture(id).map(DiracDomainRef::Fracture))
            .or_else(|| self.find_chip(id).map(DiracDomainRef::ChipField))
            .or_else(|| {
                self.find_acoustic_cavity(id)
                    .map(DiracDomainRef::AcousticCavity)
            })
    }

    /// Configure the integer Flicks multirate clock strata and rebuild [`Self::scheduler`].
    pub fn set_clock_strata(
        &mut self,
        strata: kerf_model::world::MultirateClockStrata,
    ) -> Result<(), String> {
        let sched = crate::acoustics::FlicksMultirateScheduler::from_strata(strata)?;
        self.clock_strata = strata;
        self.scheduler = sched;
        Ok(())
    }

    /// Resolve and attach a declarative [`kerf_model::world::DiracPortDecl`] by endpoint IDs.
    ///
    /// Returns an explicit error if either `domain_a` or `domain_b` does not match a known domain.
    pub fn attach_dirac_port(
        &mut self,
        decl: &kerf_model::world::DiracPortDecl,
    ) -> Result<usize, String> {
        let domain_a = self.resolve_domain_ref(&decl.endpoint_a).ok_or_else(|| {
            format!(
                "Dirac port `{}` references unknown endpoint_a `{}`",
                decl.id, decl.endpoint_a
            )
        })?;
        let domain_b = self.resolve_domain_ref(&decl.endpoint_b).ok_or_else(|| {
            format!(
                "Dirac port `{}` references unknown endpoint_b `{}`",
                decl.id, decl.endpoint_b
            )
        })?;
        if !(decl.z0_impedance.is_finite() && decl.z0_impedance > 0.0) {
            return Err(format!(
                "Dirac port `{}` requires finite z0_impedance > 0, got {}",
                decl.id, decl.z0_impedance
            ));
        }
        let multirate_port = if decl.kind == kerf_model::world::DiracCouplingKind::VibroAcoustic {
            let mut net = crate::acoustics::AtomicNetwork::new(2, 1);
            let modal = crate::acoustics::ModalField::new(
                vec![2.0 * std::f64::consts::PI * 220.0, 2.0 * std::f64::consts::PI * 440.0],
                vec![6.0, 10.0],
                Vec::new(),
                vec![(crate::acoustics::Port::grounded(1), vec![1.0, 0.7])],
                vec![1.0, 0.7],
            );
            net.add_modal(modal);
            net.add_port_law(crate::acoustics::PortLaw::new(
                crate::acoustics::Port::grounded(1),
                crate::acoustics::PortLawKind::LinearConductance {
                    g: (1.0 / decl.z0_impedance).clamp(1e-4, 1e2),
                },
                1,
            ));
            let acoustic_hz = self.clock_strata.acoustic_hz.max(1000);
            let macro_hz = self.clock_strata.macro_hz.max(10);
            let clock = if let Some(n_sub) = decl.multirate_substeps.filter(|&n| n > 0) {
                let dt_micro_f =
                    (kerf_model::time::FLICKS_PER_SECOND / i64::from(acoustic_hz)).max(1);
                crate::acoustics::MultirateClock {
                    dt_macro: kerf_model::Time::from_flicks(dt_micro_f * i64::from(n_sub)),
                    dt_micro: kerf_model::Time::from_flicks(dt_micro_f),
                    n_sub: n_sub as usize,
                    macro_steps: 0,
                    current_time: kerf_model::Time::ZERO,
                }
            } else {
                crate::acoustics::MultirateClock::from_rates(macro_hz, acoustic_hz)
                    .unwrap_or_else(|_| crate::acoustics::MultirateClock::mech_240_audio_48k())
            };
            let macro_ref = match (domain_a, domain_b) {
                (m, DiracDomainRef::AcousticCavity(_)) => m,
                (DiracDomainRef::AcousticCavity(_), m) => m,
                (m, _) => m,
            };
            let macro_mass = self.domain_kinematics(macro_ref).2.clamp(1e-3, 1e4);
            let k_couple = (decl.z0_impedance * decl.z0_impedance).clamp(1.0, 1e5);
            let c_couple = (0.05 * decl.z0_impedance).clamp(1e-4, 50.0);
            Some(crate::acoustics::MultirateDiracPort::attach_with_clock(
                net, 1, macro_mass, k_couple, c_couple, clock,
            )?)
        } else {
            None
        };
        let idx = self.dirac_ports.len();
        self.dirac_ports.push(ResolvedDiracPort {
            id: decl.id.clone(),
            domain_a,
            domain_b,
            kind: decl.kind,
            z0_impedance: decl.z0_impedance,
            multirate_substeps: decl.multirate_substeps,
            multirate_port,
        });
        Ok(idx)
    }

    /// Build the pure `ZeroModel` ETG spectral-diversity island partition plan and per-island
    /// deflation rank allocation across all active domains & Dirac ports (Open Problem #903).
    pub fn etg_plan(&self) -> (crate::accel::EtgPartitionPlan, Vec<usize>) {
        let mut sigs = Vec::new();
        let mut ref_to_idx: std::collections::HashMap<DiracDomainRef, usize> =
            std::collections::HashMap::new();
        let macro_hz = f64::from(self.clock_strata.macro_hz.max(1));
        let acoustic_hz = f64::from(self.clock_strata.acoustic_hz.max(1));
        let micro_hz = f64::from(self.clock_strata.micro_hz.unwrap_or(960_000).max(1));
        let mut push_sig =
            |r: DiracDomainRef, id: String, wmin: f64, wmax: f64, z0: f64, clk: f64, nr: usize| {
                let i = sigs.len();
                ref_to_idx.insert(r, i);
                sigs.push(crate::accel::DomainSpectralSignature {
                    id,
                    omega_min: wmin,
                    omega_max: wmax,
                    z0,
                    clock_hz: clk,
                    null_rank: nr,
                });
            };
        for (i, b) in self.rigid_bodies.iter().enumerate() {
            let id = self
                .rigid_body_ids
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("rigid_{i}"));
            let m = if b.is_dynamic() { 1.0 / b.inv_mass } else { 1e4 };
            push_sig(DiracDomainRef::RigidBody(i), id, 1.0, 200.0, m.sqrt(), macro_hz, 6);
        }
        for (i, d) in self.articulations.iter().enumerate() {
            push_sig(
                DiracDomainRef::Articulation(i),
                d.id.clone(),
                2.0,
                400.0,
                15.0,
                macro_hz,
                6,
            );
        }
        for (i, d) in self.cloths.iter().enumerate() {
            push_sig(DiracDomainRef::Cloth(i), d.id.clone(), 5.0, 300.0, 2.0, macro_hz, 6);
        }
        for (i, d) in self.tet_bodies.iter().enumerate() {
            let wmax = d.domain.0.youngs_modulus.sqrt().clamp(50.0, 5e4);
            push_sig(DiracDomainRef::TetFem(i), d.id.clone(), 5.0, wmax, 25.0, macro_hz, 6);
        }
        for (i, d) in self.rods.iter().enumerate() {
            push_sig(DiracDomainRef::Rod(i), d.id.clone(), 5.0, 500.0, 5.0, macro_hz, 6);
        }
        for (i, d) in self.fractures.iter().enumerate() {
            push_sig(DiracDomainRef::Fracture(i), d.id.clone(), 2.0, 600.0, 40.0, macro_hz, 6);
        }
        for (i, d) in self.mpms.iter().enumerate() {
            push_sig(DiracDomainRef::Mpm(i), d.id.clone(), 1.0, 800.0, 30.0, macro_hz, 3);
        }
        for (i, d) in self.fluids.iter().enumerate() {
            push_sig(DiracDomainRef::Fluid(i), d.id.clone(), 0.5, 400.0, 10.0, macro_hz, 1);
        }
        for (i, d) in self.acoustic_cavities.iter().enumerate() {
            let z0 = d.domain.air_density * d.domain.speed_of_sound;
            let f0 = d.domain.modal_data.freqs_hz.first().copied().unwrap_or(60.0);
            push_sig(
                DiracDomainRef::AcousticCavity(i),
                d.id.clone(),
                2.0 * std::f64::consts::PI * f0,
                2.0 * std::f64::consts::PI * 0.45 * acoustic_hz,
                z0,
                acoustic_hz,
                1,
            );
        }
        for (i, d) in self.chip_fields.iter().enumerate() {
            let z0 = (d.domain.config.permeability_h_m / d.domain.config.permittivity_f_m).sqrt();
            push_sig(
                DiracDomainRef::ChipField(i),
                d.id.clone(),
                1.0e4,
                1.0e7,
                z0,
                micro_hz,
                1,
            );
        }
        let mut edges = Vec::with_capacity(self.dirac_ports.len());
        for p in &self.dirac_ports {
            if let (Some(&a), Some(&b)) = (ref_to_idx.get(&p.domain_a), ref_to_idx.get(&p.domain_b))
            {
                edges.push(crate::accel::CouplingHyperedge {
                    domain_a: a,
                    domain_b: b,
                    coupling_strength: p.z0_impedance.clamp(1e-4, 1e4),
                    is_causal_delay: p.kind == kerf_model::world::DiracCouplingKind::VibroAcoustic,
                });
            }
        }
        let partitioner = crate::accel::EtgIslandPartitioner::default();
        let plan = partitioner.partition(&sigs, &edges);
        let budget = (sigs.len() * 8).max(16);
        let ranks = partitioner.allocate_deflation_ranks(&plan, &sigs, budget);
        (plan, ranks)
    }

    /// Gather the current frame's unified [`DynamicSolid`] field from all articulations, rigid
    /// bodies, and custom/SDF solids.
    pub fn build_dynamic_solids(&self) -> Vec<DynamicSolid> {
        let mut solids = Vec::new();
        for (ai, art_named) in self.articulations.iter().enumerate() {
            let art = &art_named.domain;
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
        let dt = step_flicks as f64 / kerf_model::time::FLICKS_PER_SECOND as f64;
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
            ((dt * kerf_model::time::FLICKS_PER_SECOND as f64).round() as i64).max(1);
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

        // 1. MPM <-> DynamicSolids two-way coupling (ZeroModel explicit APIC, or Geode for ImplicitCg)
        for mpm_named in &mut self.mpms {
            let (mpm_reactions, residual, used_geode) = mpm_named
                .domain
                .step_coupled_with_accelerator(dt, &solids, Some(accel.as_ref()))
                .map_err(|e| format!("coupled MPM `{}` step failed: {e}", mpm_named.id))?;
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
        let etg_iface_rank = if !self.phs_ports.is_empty() && !self.cloths.is_empty() {
            self.etg_plan().1.iter().copied().max().unwrap_or(8).clamp(4, 32)
        } else {
            8
        };
        let mut phs_integrated_rigid = false;
        for (ci, cloth_named) in self.cloths.iter_mut().enumerate() {
            let cloth = &mut cloth_named.domain;
            let mut cloth_spec = cloth.spec.clone();
            cloth_spec.gravity = self.gravity;
            cloth_spec.step_flicks = step_flicks;
            let mut this_cloth_phs = false;
            if ci == 0 && !self.phs_ports.is_empty() && !self.rigid_bodies.is_empty() {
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
                    self.phs_ports.clone(),
                ) {
                    phs.gravity = self.gravity;
                    let ds_cfg = crate::accel::DiracSchurConfig {
                        interface_rank: etg_iface_rank,
                        ..crate::accel::DiracSchurConfig::default()
                    };
                    if let Ok((_, ds_rep)) =
                        phs.step_dirac_schur(dt, accel.as_ref(), ds_cfg, 400, 1e-10)
                    {
                        cloth.state = phs.surface_state;
                        for (rb, pb) in self.rigid_bodies.iter_mut().zip(&phs.bodies) {
                            if rb.is_dynamic() {
                                (rb.pose.trans, rb.twist.v) = (pb.position, pb.velocity);
                            }
                        }
                        (report.dirac_schur_used, report.dirac_schur_basis_rank) =
                            (true, ds_rep.basis_rank);
                        phs_integrated_rigid = true;
                        this_cloth_phs = true;
                    }
                }
            }
            if !this_cloth_phs || !ipc_planes.is_empty() {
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
                    let prev_pos = cloth.state.positions.clone();
                    let opt =
                        crate::accel::default_physics_optimizer(accel.is_active().then_some(accel));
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
                            &prev_pos,
                            &mut cloth.state,
                            &static_obs,
                            &static_obs,
                        );
                    }
                }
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

        // 4c. Voronoi RBD Fracture Worlds (Native 6-DOF structural equilibrium + GJK/EPA)
        for (fi, fw_named) in self.fractures.iter_mut().enumerate() {
            let fw = &mut fw_named.domain;
            let prev_breaks = fw.break_events.len();
            fw.step_with_accelerator(accel.as_ref());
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
                solid_char_radius(&solid.geometry),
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
        }
        if !phs_integrated_rigid {
            let rigid_events = step_rigid_bodies_xpbd(
                &mut self.rigid_bodies,
                &self.static_colliders,
                self.gravity,
                dt,
                2,
            );
            report.impulse_events.extend(rigid_events);
        }
        if !report.contact_ssn_used
            && !report.impulse_events.is_empty()
            && !self.rigid_bodies.is_empty()
        {
            let mut arena = crate::arena::WorldArena::default();
            arena.sync_from_coupled_with_report(self, &report, dt, 0, 0.0);
            let mut cache = crate::accel::AmortizedDeflationCache::default();
            if let Ok(Some(al)) =
                arena.step_active_contacts_al_ssn(accel.as_ref(), &mut cache, Default::default())
            {
                report.contact_ssn_used = true;
                report.contact_ssn_patch_augmentations = al.patch_augmentations;
                report.contact_ssn_ritz_injections = al.ritz_injections;
            }
        }
        Ok(report)
    }

    fn domain_kinematics(&self, r: DiracDomainRef) -> ([f64; 3], [f64; 3], f64) {
        match r {
            DiracDomainRef::RigidBody(i) => self.rigid_bodies.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |b| {
                (b.pose.trans, b.twist.v, if b.is_dynamic() { 1.0 / b.inv_mass } else { 1e6 })
            }),
            DiracDomainRef::Articulation(i) => self.articulations.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |a| {
                let p = a.domain.link_poses().last().map_or(a.domain.base_pose.trans, |x| x.trans);
                let v = a.domain.link_twists().last().map_or([0.0; 3], |t| t.v);
                let m = a.domain.skeleton.joints.last().map_or(1.0, |j| j.inertia.mass.max(1e-3));
                (p, v, m)
            }),
            DiracDomainRef::Cloth(i) => self.cloths.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |c| {
                let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                let areas = c.domain.spec.operator().mass();
                let rho = c.domain.spec.area_density.max(1e-6);
                for (k, (&pi, &vi)) in c.domain.state.positions.iter().zip(&c.domain.state.velocities).enumerate() {
                    if !c.domain.spec.pinned.get(k).copied().unwrap_or(false) {
                        let mk = (rho * areas.get(k).copied().unwrap_or(0.0)).max(1e-6);
                        p = add3(p, mul3(pi, mk));
                        v = add3(v, mul3(vi, mk));
                        mass += mk;
                    }
                }
                let inv = 1.0 / mass.max(1e-6);
                (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
            }),
            DiracDomainRef::TetFem(i) => self.tet_bodies.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |t| {
                let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                let vols = t.domain.0.nodal_volumes();
                let rho = t.domain.0.density.max(1e-6);
                for (k, (&pi, &vi)) in t.domain.1.positions.iter().zip(&t.domain.1.velocities).enumerate() {
                    if !t.domain.0.pinned.get(k).copied().unwrap_or(false) {
                        let mk = (rho * vols.get(k).copied().unwrap_or(0.0)).max(1e-6);
                        p = add3(p, mul3(pi, mk));
                        v = add3(v, mul3(vi, mk));
                        mass += mk;
                    }
                }
                let inv = 1.0 / mass.max(1e-6);
                (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
            }),
            DiracDomainRef::Rod(i) => self.rods.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |rd| {
                let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                for ((&pi, &vi), &wi) in rd.domain.positions.iter().zip(&rd.domain.velocities).zip(&rd.domain.inv_masses) {
                    if wi > 0.0 {
                        let mk = 1.0 / wi;
                        p = add3(p, mul3(pi, mk));
                        v = add3(v, mul3(vi, mk));
                        mass += mk;
                    }
                }
                let inv = 1.0 / mass.max(1e-6);
                (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
            }),
            DiracDomainRef::Fracture(i) => self.fractures.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |fw| {
                let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                for pc in &fw.domain.pieces {
                    if pc.inv_mass > 0.0 {
                        let mk = 1.0 / pc.inv_mass;
                        p = add3(p, mul3(pc.pose.trans, mk));
                        v = add3(v, mul3(pc.vel, mk));
                        mass += mk;
                    }
                }
                let inv = 1.0 / mass.max(1e-6);
                (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
            }),
            DiracDomainRef::Mpm(i) => self.mpms.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |m| {
                let (mut p, mut v, mut mass) = ([0.0; 3], [0.0; 3], 0.0);
                for pt in m.domain.particles() {
                    p = add3(p, mul3(pt.pos, pt.mass));
                    v = add3(v, mul3(pt.vel, pt.mass));
                    mass += pt.mass;
                }
                let inv = 1.0 / mass.max(1e-6);
                (mul3(p, inv), mul3(v, inv), mass.max(1e-4))
            }),
            DiracDomainRef::Fluid(i) => self.fluids.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |fl| {
                let c = &fl.domain.grid.cfg;
                let center = [
                    f64::from(c.origin[0]) + 0.5 * c.dims[0] as f64 * f64::from(c.voxel_size),
                    f64::from(c.origin[1]) + 0.5 * c.dims[1] as f64 * f64::from(c.voxel_size),
                    f64::from(c.origin[2]) + 0.5 * c.dims[2] as f64 * f64::from(c.voxel_size),
                ];
                let (v, mass) = fl.domain.grid.mean_velocity_and_mass();
                (center, v, mass)
            }),
            DiracDomainRef::ChipField(i) => self.chip_fields.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |ch| {
                (ch.domain.config.origin, [0.0; 3], 1.0)
            }),
            DiracDomainRef::AcousticCavity(i) => self.acoustic_cavities.get(i).map_or(([0.0; 3], [0.0; 3], 1.0), |ac| {
                (ac.domain.default_mic_pos, [0.0; 3], 1.0)
            }),
        }
    }

    fn apply_domain_impulse(&mut self, r: DiracDomainRef, imp: [f64; 3], dt: f64) {
        if len3(imp) < 1e-14 || !imp.iter().all(|v| v.is_finite()) {
            return;
        }
        let m_tot = self.domain_kinematics(r).2.max(1e-6);
        let dv = mul3(imp, 1.0 / m_tot);
        match r {
            DiracDomainRef::RigidBody(i) => {
                if let Some(b) = self.rigid_bodies.get_mut(i) && b.is_dynamic() {
                    b.twist.v = add3(b.twist.v, mul3(imp, b.inv_mass));
                }
            }
            DiracDomainRef::Articulation(i) => {
                if let Some(a) = self.articulations.get_mut(i) && !a.domain.skeleton.joints.is_empty() {
                    let link = a.domain.skeleton.joints.len() - 1;
                    let f = mul3(imp, 1.0 / dt.max(1e-9));
                    a.domain.add_external_wrench_world(link, [0.0, 0.0, 0.0, f[0], f[1], f[2]]);
                }
            }
            DiracDomainRef::Fluid(i) => {
                if let Some(fl) = self.fluids.get_mut(i) {
                    fl.domain.grid.add_uniform_velocity_delta(dv);
                }
            }
            DiracDomainRef::Cloth(i) => {
                if let Some(c) = self.cloths.get_mut(i) {
                    for (v, &pin) in c.domain.state.velocities.iter_mut().zip(&c.domain.spec.pinned) {
                        if !pin { *v = add3(*v, dv); }
                    }
                }
            }
            DiracDomainRef::TetFem(i) => {
                if let Some(t) = self.tet_bodies.get_mut(i) {
                    for (v, &pin) in t.domain.1.velocities.iter_mut().zip(&t.domain.0.pinned) {
                        if !pin { *v = add3(*v, dv); }
                    }
                }
            }
            DiracDomainRef::Rod(i) => {
                if let Some(rd) = self.rods.get_mut(i) {
                    for (v, &w) in rd.domain.velocities.iter_mut().zip(&rd.domain.inv_masses) {
                        if w > 0.0 { *v = add3(*v, dv); }
                    }
                }
            }
            DiracDomainRef::Fracture(i) => {
                if let Some(fw) = self.fractures.get_mut(i) {
                    for pc in &mut fw.domain.pieces {
                        if pc.inv_mass > 0.0 { pc.vel = add3(pc.vel, dv); }
                    }
                }
            }
            DiracDomainRef::Mpm(i) => {
                if let Some(m) = self.mpms.get_mut(i) {
                    for pt in m.domain.particles_mut() {
                        pt.vel = add3(pt.vel, dv);
                    }
                }
            }
            _ => {}
        }
    }

    fn step_wave2_domains_and_ports(
        &mut self,
        dt: f64,
        step_flicks: i64,
        solids: &[DynamicSolid],
        accel: &Arc<dyn crate::accel::PhysicsAccelerator>,
        report: &mut CouplingStepReport,
    ) -> Result<(), String> {
        let target_flicks = self.current_flicks.saturating_add(step_flicks.max(1));
        let counts = self.scheduler.advance_to_flicks_summary(target_flicks);
        let micro_ticks = counts.micro.min(4) as usize;
        self.current_flicks = target_flicks;
        report.current_flicks = self.current_flicks;

        // A. Micro stratum: step all persistent DEC ChipCochainField solvers.
        if !self.chip_fields.is_empty() {
            let sub = micro_ticks.max(1);
            let sub_dt = dt / sub as f64;
            for ch in &mut self.chip_fields {
                let mut m = ch.domain.last_metrics;
                for _ in 0..sub {
                    m = ch
                        .domain
                        .step_with_accelerator(sub_dt, None, None, accel.as_ref())
                        .map_err(|e| format!("chip field `{}` step failed: {e}", ch.id))?;
                }
                report.chip_metrics.push(m);
            }
        }

        // B. Acoustic cavities: update solid-carved masks against dynamic solids.
        for ac in &mut self.acoustic_cavities {
            let recompiled = ac.domain.update_solids(solids).unwrap_or(false);
            report.acoustic_cavity_metrics.push(AcousticCavityStepMetrics {
                air_cells: ac.domain.air_cell_count(),
                recompiled,
                mode_count: ac.domain.modal_data.freqs_hz.len(),
                fundamental_hz: ac.domain.modal_data.freqs_hz.first().copied().unwrap_or(0.0),
                excited_samples: 0,
            });
        }

        // C. Execute ALL resolved Dirac ports with exact bilateral momentum conservation,
        //    2nd-law thermal passivity, and continuous VibroAcoustic MultirateDiracPort state.
        let num_ports = self.dirac_ports.len();
        for pi in 0..num_ports {
            let (da, db, kind, z0) = {
                let p = &self.dirac_ports[pi];
                (p.domain_a, p.domain_b, p.kind, p.z0_impedance)
            };
            report.dirac_ports_executed += 1;
            match kind {
                kerf_model::world::DiracCouplingKind::Mechanical => {
                    let (_, va, ma) = self.domain_kinematics(da);
                    let (_, vb, mb) = self.domain_kinematics(db);
                    let dv = sub3(va, vb);
                    let m_eff = (ma * mb) / (ma + mb).max(1e-6);
                    let (a_w, _) = crate::accel::power_wave_exchange(&dv, &[0.0; 3], &[z0; 3]);
                    let scale = (z0 * dt / (m_eff + z0 * dt)).clamp(0.0, 1.0);
                    let imp = mul3(
                        [a_w[0] * (2.0 * z0).sqrt(), a_w[1] * (2.0 * z0).sqrt(), a_w[2] * (2.0 * z0).sqrt()],
                        -scale * m_eff * 0.5,
                    );
                    self.apply_domain_impulse(da, imp, dt);
                    self.apply_domain_impulse(db, mul3(imp, -1.0), dt);
                }
                kerf_model::world::DiracCouplingKind::FluidStructure => {
                    let (_, va, ma) = self.domain_kinematics(da);
                    let (_, vb, mb) = self.domain_kinematics(db);
                    let dv = sub3(va, vb);
                    let r_port = ((z0 - 1.0) / (z0 + 1.0)).clamp(-0.95, 0.95);
                    let t_port = (1.0 - r_port.abs()).max(0.05);
                    let s_mat = crate::accel::PortScatteringMatrix::from_reciprocal_2port(
                        r_port.abs() * 0.5,
                        r_port.abs() * 0.5,
                        t_port * 0.5,
                    );
                    let g_robin = crate::accel::scattering_to_admittance(&s_mat)
                        .map_or(z0, |y| y.get(0, 0).abs().max(1e-3));
                    let m_eff = (ma * mb) / (ma + mb).max(1e-6);
                    let imp = mul3(dv, -((g_robin * dt).min(m_eff * 0.5)));
                    self.apply_domain_impulse(da, imp, dt);
                    self.apply_domain_impulse(db, mul3(imp, -1.0), dt);
                }
                kerf_model::world::DiracCouplingKind::ElectroThermoElastic => match (da, db) {
                    (DiracDomainRef::ChipField(ia), DiracDomainRef::ChipField(ib)) if ia != ib => {
                        let ca = self.chip_fields[ia].domain.total_heat_capacity();
                        let cb = self.chip_fields[ib].domain.total_heat_capacity();
                        let ta = self.chip_fields[ia].domain.temperature_field().iter().sum::<f64>()
                            / self.chip_fields[ia].domain.node_count().max(1) as f64;
                        let tb = self.chip_fields[ib].domain.temperature_field().iter().sum::<f64>()
                            / self.chip_fields[ib].domain.node_count().max(1) as f64;
                        // 2nd-law equilibrium bound: |Q| <= C_eff * |T_A - T_B| / dt (Delta S >= 0).
                        let c_eff = (ca * cb) / (ca + cb).max(1e-12);
                        let q_max = c_eff * (ta - tb).abs() / dt.max(1e-9);
                        let q_ab = ((1.0 / z0.max(1e-3)) * (ta - tb)).clamp(-q_max, q_max);
                        let (na, nb) = (
                            self.chip_fields[ia].domain.node_count().max(1),
                            self.chip_fields[ib].domain.node_count().max(1),
                        );
                        self.chip_fields[ia].domain.apply_external_heat_flux(&vec![-q_ab / na as f64; na]);
                        self.chip_fields[ib].domain.apply_external_heat_flux(&vec![q_ab / nb as f64; nb]);
                    }
                    (DiracDomainRef::ChipField(ci), other) | (other, DiracDomainRef::ChipField(ci)) => {
                        // Passive viscous mechanical-to-thermal conversion: deduct Delta K from
                        // `other` and inject exact Delta K / dt into the chip thermal reservoir.
                        let (_, vo, mo) = self.domain_kinematics(other);
                        let gamma = (0.05 / z0.max(1e-3)).min(0.25 * mo / dt.max(1e-9));
                        let beta = (gamma * dt) / (mo + gamma * dt).max(1e-9);
                        let damp_imp = mul3(vo, -beta * mo);
                        let v_after = mul3(vo, 1.0 - beta);
                        let delta_k = (0.5 * mo * (dot3(vo, vo) - dot3(v_after, v_after))).max(0.0);
                        self.apply_domain_impulse(other, damp_imp, dt);
                        // Carnot-bounded thermal expansion work deducted from chip thermal energy.
                        let ch = &self.chip_fields[ci].domain;
                        let n0 = ch.node_count().max(1);
                        let t_mean = ch.temperature_field().iter().sum::<f64>() / n0 as f64;
                        let dtemp = (t_mean - ch.config.ambient_temp_k).max(0.0);
                        let e_avail = (ch.total_heat_capacity() * dtemp * (dtemp / t_mean.max(1.0))).max(0.0);
                        let dv_des = (dtemp * ch.config.thermal_expansion_per_k * z0 * 1e4 * dt / mo.max(1e-3)).min(1.0);
                        let dv_cap = (2.0 * e_avail / mo.max(1e-3)).sqrt();
                        let dv_y = dv_des.min(dv_cap);
                        let ke_exp = 0.5 * mo * dv_y * dv_y;
                        if dv_y > 1e-12 {
                            self.apply_domain_impulse(other, [0.0, dv_y * mo, 0.0], dt);
                        }
                        let net_q_w = (delta_k - ke_exp) / dt.max(1e-9);
                        self.chip_fields[ci].domain.apply_external_heat_flux(&vec![net_q_w / n0 as f64; n0]);
                    }
                    _ => {}
                },
                kerf_model::world::DiracCouplingKind::VibroAcoustic => {
                    let (mech_ref, cav_idx) = match (da, db) {
                        (m, DiracDomainRef::AcousticCavity(c)) => (m, Some(c)),
                        (DiracDomainRef::AcousticCavity(c), m) => (m, Some(c)),
                        (m, _) => (m, None),
                    };
                    let (pos, vel, _) = self.domain_kinematics(mech_ref);
                    let speed = len3(vel);
                    let dir = if speed > 1e-9 { mul3(vel, 1.0 / speed) } else { [0.0, 1.0, 0.0] };
                    let v_proj = dot3(vel, dir);
                    if let Some(ref mut mr_port) = self.dirac_ports[pi].multirate_port {
                        // Preserve continuous `macro_pos` across ticks (never discard spring energy!).
                        let pos_prev = mr_port.macro_pos;
                        mr_port.set_macro_state(pos_prev, v_proj);
                        let n_sub = mr_port.substeps_per_macro.max(1);
                        let mut audio_buf = vec![0.0f32; n_sub];
                        let audit = mr_port.step_macro(0.0, &mut audio_buf);
                        let v_after = mr_port.macro_vel;
                        let port_mass = mr_port.macro_mass;
                        let mut out_waves: Vec<f64> =
                            audio_buf.iter().map(|&s| f64::from(s)).collect();
                        let clamp = crate::acoustics::clamp_spurious_port_waves(
                            &audit,
                            &mut out_waves,
                            dt,
                            1e-10,
                        );
                        if clamp.clamped {
                            for (dst, &w) in audio_buf.iter_mut().zip(&out_waves) {
                                *dst = w as f32;
                            }
                        }
                        if let Some(ci) = cav_idx && let Some(cav) = self.acoustic_cavities.get_mut(ci) {
                            cav.domain.excite_at(pos, &audio_buf);
                            if let Some(cm) = report.acoustic_cavity_metrics.get_mut(ci) {
                                cm.excited_samples += audio_buf.len();
                            }
                        }
                        let dv_recoil = v_after - v_proj;
                        self.apply_domain_impulse(mech_ref, mul3(dir, dv_recoil * port_mass), dt);
                        report.multirate_audits.push(audit);
                        report.passivity_clamps.push(clamp);
                    }
                }
            }
        }

        // D. ETG spectral-diversity island partitioning & deflation rank budget (Open Problem #903).
        let (plan, ranks) = self.etg_plan();
        if !plan.islands.is_empty() {
            report.etg_plan = Some(plan);
            report.etg_deflation_ranks = ranks;
        }
        Ok(())
    }
}

pub use crate::obstacle::step_rigid_bodies_xpbd;
use crate::obstacle::{accumulate_reactions, solid_char_radius};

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
        let frac = kerf_geom::sop::voronoi_fracture(&wall_geo, &sites, "inside").unwrap();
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
        use kerf_geom::geo::GeoTable;
        use kerf_geom::sop::seed_sphere;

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
            let res = kerf_geom::sop::voronoi_fracture(&geo, &sites, "inside").unwrap();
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
        use kerf_geom::skel::{JointSpec, JointType, LinkInertia, Skeleton};
        use kerf_model::world::{DiracCouplingKind, DiracPortDecl};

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
                kerf_model::time::FLICKS_PER_SECOND / 120,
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
        let p0 = add3(mpm_mom(&w_mpm.mpms[0].domain), mul3(w_mpm.rigid_bodies[0].twist.v, 2.5));
        let _ = w_mpm.step(1.0 / 240.0).unwrap();
        let p1 = add3(mpm_mom(&w_mpm.mpms[0].domain), mul3(w_mpm.rigid_bodies[0].twist.v, 2.5));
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
            (w_va.dirac_ports[0].multirate_port.as_ref().unwrap().macro_mass - 3.5).abs() < 1e-12,
            "VibroAcoustic port must adopt real attached body mass 3.5"
        );
        let _ = w_va.step(1.0 / 240.0).unwrap();
        let pos1 = w_va.dirac_ports[0].multirate_port.as_ref().unwrap().macro_pos;
        assert!(pos1.abs() > 1e-5, "step 1 must advance macro_pos: {pos1}");
        let _ = w_va.step(1.0 / 240.0).unwrap();
        let pos2 = w_va.dirac_ports[0].multirate_port.as_ref().unwrap().macro_pos;
        assert!(
            pos2.abs() > pos1.abs(),
            "step 2 must continue integrating macro_pos continuously rather than resetting to 0: pos1={pos1} pos2={pos2}"
        );
    }
}
