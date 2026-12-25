//! Layer-1 declarative spatial frame, multirate `Flicks` clock strata, and Exterior-GENERIC
//! [`PhysicsSystem`] schema for [`super::World`].
//!
//! Elevates `gauge-model::World` from NLE-only Y-down frame heights to canonical Right-Handed
//! Y-up SI meters ($SE(3)$) while preserving 100% compatibility with legacy `gauge 1` documents
//! (`SpatialFrame::LegacyFrameHeightsYDown`) and pure 2D video-editing projects (`world: None`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::time::FLICKS_PER_SECOND;
pub use gauge_geom::graph::GeoGraphSpec;
pub use gauge_geom::lie::{Quat, Se3};

/// Spatial coordinate basis and length unit of a [`super::World`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpatialFrame {
    /// Canonical Layer-1 4D world frame: Right-Handed `+X` right, `+Y` up, `-Z` forward,
    /// in SI meters ($SE(3)$). Y-down screen projection lives strictly at the camera/view layer.
    MetricYUp,
    /// Legacy NLE 2.5D frame: `+X` right, `+Y` down, `+Z` away from the viewer, in frame heights
    /// (default when reading legacy `gauge 1` documents omitting `frame=metric_y_up`).
    #[default]
    LegacyFrameHeightsYDown,
}

impl SpatialFrame {
    pub const ALL: [Self; 2] = [Self::MetricYUp, Self::LegacyFrameHeightsYDown];

    pub const fn id(self) -> &'static str {
        match self {
            Self::MetricYUp => "metric_y_up",
            Self::LegacyFrameHeightsYDown => "legacy_y_down",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|frame| frame.id() == id)
    }

    pub const fn is_metric_y_up(self) -> bool {
        matches!(self, Self::MetricYUp)
    }
}

/// Multirate clock strata anchored to exact integer `Flicks` ($705{,}600{,}000\text{ Hz}$).
///
/// Unifies optical framing (`24..=120 Hz`), macro mechanics (`120..=2000 Hz`, e.g. `240 Hz` =
/// `2_940_000 flicks`), acoustics (`48_000..=192_000 Hz`, e.g. `48 kHz` = `14_700 flicks`,
/// exact integer ratio $N_{\text{sub}} = 200$), and optional micro chip/EM subcycles with zero
/// floating-point clock drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MultirateClockStrata {
    /// Optical render / observation stratum rate in Hz (e.g. `24`, `30`, `60`, `120`).
    pub optical_hz: u32,
    /// Macro mechanics stratum rate in Hz (e.g. `240`, `480`, `1000`).
    pub macro_hz: u32,
    /// Acoustic stratum rate in Hz (e.g. `48_000`, `96_000`, `192_000`).
    pub acoustic_hz: u32,
    /// Optional micro chip / EM subcycle rate in Hz.
    pub micro_hz: Option<u32>,
}

impl Default for MultirateClockStrata {
    fn default() -> Self {
        Self {
            optical_hz: 60,
            macro_hz: 240,
            acoustic_hz: 48_000,
            micro_hz: None,
        }
    }
}

impl MultirateClockStrata {
    /// Exact integer flicks per step for a given Hz rate, if `rate_hz > 0` divides `FLICKS_PER_SECOND`.
    #[inline]
    pub const fn exact_flicks_per_step(rate_hz: u32) -> Option<i64> {
        if rate_hz == 0 {
            return None;
        }
        let r = rate_hz as i64;
        if FLICKS_PER_SECOND % r == 0 {
            Some(FLICKS_PER_SECOND / r)
        } else {
            None
        }
    }

    #[inline]
    pub const fn optical_flicks(&self) -> Option<i64> {
        Self::exact_flicks_per_step(self.optical_hz)
    }

    #[inline]
    pub const fn macro_flicks(&self) -> Option<i64> {
        Self::exact_flicks_per_step(self.macro_hz)
    }

    #[inline]
    pub const fn acoustic_flicks(&self) -> Option<i64> {
        Self::exact_flicks_per_step(self.acoustic_hz)
    }

    #[inline]
    pub const fn micro_flicks(&self) -> Option<i64> {
        match self.micro_hz {
            Some(hz) => Self::exact_flicks_per_step(hz),
            None => None,
        }
    }

    /// Exact integer acoustic substeps per macro mechanics step (`N_sub = acoustic_hz / macro_hz`,
    /// e.g. `48_000 / 240 = 200`), or `None` if not an exact integer multiple.
    #[inline]
    pub const fn acoustic_substeps_per_macro(&self) -> Option<u32> {
        if self.macro_hz == 0 || !self.acoustic_hz.is_multiple_of(self.macro_hz) {
            return None;
        }
        Some(self.acoustic_hz / self.macro_hz)
    }

    /// Whether all declared strata have positive rates.
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.optical_hz > 0
            && self.macro_hz > 0
            && self.acoustic_hz > 0
            && match self.micro_hz {
                Some(hz) => hz > 0,
                None => true,
            }
    }
}

/// Declarative Layer-1 multi-physics & Exterior-GENERIC system specification attached to [`super::World`].
///
/// Absorbs the declarative intent of `gauge-world::sim_graph::SimSolverSpec` and `EnvSpec` into
/// Layer-1 IR (zero solver runtime types, zero `gauge-sim` dependency) so both execution surfaces
/// (`CompiledWorldsheet` for Cinema/DAW and `SimEnv` for Physical AI) lower from the same source.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsSystem {
    /// Gravity vector in SI $\text{m}/\text{s}^2$ (canonical Y-up default: `[0.0, -9.81, 0.0]`).
    pub gravity: [f64; 3],
    /// Optional analytical horizontal ground plane height $y = y_0$ in SI meters.
    pub ground_y: Option<f64>,
    /// Default physics substeps per optical frame.
    pub substeps: u32,
    /// Participating physical domains (rigid, fracture, cloth, TetFEM, MPM, fluid, articulation,
    /// Cosserat rod, acoustic cavity, chip/EM cochain field).
    pub domains: Vec<PhysicsDomainSpec>,
    /// Power-conjugate Exterior-GENERIC Dirac coupling ports with $Z_0$ characteristic impedance.
    pub ports: Vec<DiracPortDecl>,
    /// Virtual sensors observing this world (cameras, LiDAR, 6-axis F/T, tactile, IMU, mic).
    pub sensors: Vec<SensorDecl>,
    /// World-space physical emitters (fluid/smoke emitters, acoustic sources).
    pub emitters: Vec<EmitterDecl>,
    /// Unified Flicks-indexed spatiotemporal [`ControlAnnotation`] boundary port excitations &
    /// auto-recorded physical events (Post-DAW: replaces MIDI/piano-roll tracks across all domains).
    pub annotations: Vec<ControlAnnotation>,
}

impl Default for PhysicsSystem {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 4,
            domains: Vec::new(),
            ports: Vec::new(),
            sensors: Vec::new(),
            emitters: Vec::new(),
            annotations: Vec::new(),
        }
    }
}

impl PhysicsSystem {
    /// Validate structural invariants of this physics system, returning `(code, message)` errors.
    pub fn validate_issues(&self, seq_id: &str) -> Vec<(&'static str, String)> {
        let mut issues = Vec::new();
        if self.substeps == 0 {
            issues.push((
                "world.physics",
                format!("sequence `{seq_id}` physics requires substeps >= 1"),
            ));
        }
        for port in &self.ports {
            if !port.z0_impedance.is_finite() || port.z0_impedance <= 0.0 {
                issues.push((
                    "world.physics.port",
                    format!("Dirac port `{}` requires z0_impedance > 0", port.id),
                ));
            }
        }
        for domain in &self.domains {
            match domain {
                PhysicsDomainSpec::Cloth {
                    id,
                    area_density,
                    contact_margin,
                    ..
                } => {
                    if let Some(rho) = area_density
                        && (!rho.is_finite() || *rho <= 0.0)
                    {
                        issues.push((
                            "world.physics.cloth",
                            format!("cloth `{id}` requires area_density > 0"),
                        ));
                    }
                    if let Some(margin) = contact_margin
                        && (!margin.is_finite() || *margin <= 0.0)
                    {
                        issues.push((
                            "world.physics.cloth",
                            format!("cloth `{id}` requires contact_margin > 0"),
                        ));
                    }
                }
                PhysicsDomainSpec::Mpm {
                    id,
                    particle_spacing,
                    flip_ratio,
                    boundary_friction,
                    cfl,
                    ..
                } => {
                    if let Some(sp) = particle_spacing
                        && (!sp.is_finite() || *sp <= 0.0)
                    {
                        issues.push((
                            "world.physics.mpm",
                            format!("mpm `{id}` requires particle_spacing > 0"),
                        ));
                    }
                    if !flip_ratio.is_finite() || !(0.0..=1.0).contains(flip_ratio) {
                        issues.push((
                            "world.physics.mpm",
                            format!("mpm `{id}` requires flip_ratio in [0, 1]"),
                        ));
                    }
                    if let Some(mu) = boundary_friction
                        && (!mu.is_finite() || *mu < 0.0)
                    {
                        issues.push((
                            "world.physics.mpm",
                            format!("mpm `{id}` requires boundary_friction >= 0"),
                        ));
                    }
                    if let Some(c) = cfl
                        && (!c.is_finite() || *c <= 0.0)
                    {
                        issues.push(("world.physics.mpm", format!("mpm `{id}` requires cfl > 0")));
                    }
                }
                PhysicsDomainSpec::Fluid {
                    id,
                    density_dissipation,
                    temperature_cooling,
                    multiphase,
                    ..
                } => {
                    if let Some(d) = density_dissipation
                        && (!d.is_finite() || *d < 0.0)
                    {
                        issues.push((
                            "world.physics.fluid",
                            format!("fluid `{id}` requires density_dissipation >= 0"),
                        ));
                    }
                    if let Some(c) = temperature_cooling
                        && (!c.is_finite() || *c < 0.0)
                    {
                        issues.push((
                            "world.physics.fluid",
                            format!("fluid `{id}` requires temperature_cooling >= 0"),
                        ));
                    }
                    if let Some(mp) = multiphase {
                        if !(mp.rho_heavy.is_finite() && mp.rho_heavy > 0.0)
                            || !(mp.rho_light.is_finite() && mp.rho_light > 0.0)
                        {
                            issues.push((
                                "world.physics.fluid",
                                format!("fluid `{id}` multiphase requires rho_heavy > 0 and rho_light > 0"),
                            ));
                        }
                        if !(mp.surface_tension_sigma.is_finite()
                            && mp.surface_tension_sigma >= 0.0)
                        {
                            issues.push((
                                "world.physics.fluid",
                                format!(
                                    "fluid `{id}` multiphase requires surface_tension_sigma >= 0"
                                ),
                            ));
                        }
                    }
                }
                PhysicsDomainSpec::AcousticCavity { id, absorption, .. } => {
                    if let Some(a) = absorption
                        && (!a.is_finite() || !(0.0..=1.0).contains(a))
                    {
                        issues.push((
                            "world.physics.cavity",
                            format!("cavity `{id}` requires absorption in [0, 1]"),
                        ));
                    }
                }
                PhysicsDomainSpec::Articulation {
                    id,
                    hydroelastic_modulus,
                    ..
                } => {
                    if let Some(e) = hydroelastic_modulus
                        && (!e.is_finite() || *e <= 0.0)
                    {
                        issues.push((
                            "world.physics.articulation",
                            format!("articulation `{id}` requires hydroelastic_modulus > 0"),
                        ));
                    }
                }
                PhysicsDomainSpec::TetFem { id, damping, .. } => {
                    if let Some(d) = damping
                        && (!d.is_finite() || *d < 0.0)
                    {
                        issues.push((
                            "world.physics.tet_fem",
                            format!("tet_fem `{id}` requires damping >= 0"),
                        ));
                    }
                }
                _ => {}
            }
        }
        for ann in &self.annotations {
            if ann.id.trim().is_empty()
                || ann.domain.trim().is_empty()
                || ann.port.trim().is_empty()
            {
                issues.push((
                    "world.physics.annotate",
                    format!(
                        "annotation `{}` requires non-empty id, domain, and port",
                        ann.id
                    ),
                ));
            }
            if let Some(dur) = ann.duration_flicks
                && dur < 0
            {
                issues.push((
                    "world.physics.annotate",
                    format!("annotation `{}` requires duration_flicks >= 0", ann.id),
                ));
            }
            match &ann.value {
                AnnotationValue::Curve(pts) if pts.windows(2).any(|w| w[1].0 < w[0].0) => {
                    issues.push((
                        "world.physics.annotate",
                        format!(
                            "annotation `{}` curve keyframes must have non-decreasing t_flicks",
                            ann.id
                        ),
                    ));
                }
                AnnotationValue::Se3Spline(pts) if pts.windows(2).any(|w| w[1].0 < w[0].0) => {
                    issues.push((
                        "world.physics.annotate",
                        format!(
                            "annotation `{}` se3_spline keyframes must have non-decreasing t_flicks",
                            ann.id
                        ),
                    ));
                }
                _ => {}
            }
        }
        issues
    }

    /// Whether no domains, ports, sensors, emitters, or annotations are declared.
    pub fn is_empty(&self) -> bool {
        self.domains.is_empty()
            && self.ports.is_empty()
            && self.sensors.is_empty()
            && self.emitters.is_empty()
            && self.annotations.is_empty()
    }

    /// Collect every floating-point number stored in this system for finiteness validation.
    pub fn numbers(&self) -> Vec<f64> {
        let mut out = Vec::new();
        out.extend(self.gravity);
        if let Some(gy) = self.ground_y {
            out.push(gy);
        }
        for d in &self.domains {
            d.push_numbers(&mut out);
        }
        for p in &self.ports {
            out.push(p.z0_impedance);
        }
        for s in &self.sensors {
            out.extend(s.pose.trans);
            out.extend([s.pose.rot.w, s.pose.rot.x, s.pose.rot.y, s.pose.rot.z]);
            if let Some(fov) = s.fov_y_deg {
                out.push(fov);
            }
        }
        for e in &self.emitters {
            out.extend(e.position);
            out.extend(e.velocity);
            out.push(e.intensity);
            if let Some(r) = e.radius {
                out.push(r);
            }
            if let Some(f) = e.freq_hz {
                out.push(f);
            }
        }
        for a in &self.annotations {
            a.value.push_numbers(&mut out);
        }
        out
    }
}

/// Declarative collider shape for Layer-1 rigid-body domains (in SI meters).
#[derive(Clone, Debug, PartialEq)]
pub enum ColliderDecl {
    Box {
        half_extents: [f64; 3],
    },
    Sphere {
        radius: f64,
    },
    Capsule {
        radius: f64,
        length: f64,
    },
    Cup {
        outer_radius: f64,
        inner_radius: f64,
        height: f64,
        bottom_thickness: f64,
    },
    Plane {
        normal: [f64; 3],
        offset: f64,
    },
}

/// Declarative MPM continuum material class (SI units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MpmMaterialDecl {
    Liquid {
        bulk_modulus: f64,
        gamma: f64,
        viscosity: f64,
    },
    NeoHookean {
        youngs_modulus: f64,
        poisson_ratio: f64,
    },
    Snow {
        youngs_modulus: f64,
        poisson_ratio: f64,
        critical_compression: f64,
        critical_stretch: f64,
        hardening: f64,
    },
    Sand {
        youngs_modulus: f64,
        poisson_ratio: f64,
        friction_angle_deg: f64,
        cohesion: f64,
    },
    Metal {
        youngs_modulus: f64,
        poisson_ratio: f64,
        yield_stress: f64,
        hardening: f64,
    },
}

/// Declarative velocity advection scheme for Layer-1 Eulerian fluid domains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FluidAdvectionDecl {
    #[default]
    MacCormack,
    CovectorFlowMap {
        reinit_interval: usize,
    },
}

/// Declarative subgrid turbulence model for Layer-1 Eulerian fluid domains.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FluidTurbulenceDecl {
    #[default]
    LegacyVorticity,
    None,
    WavePacketSgs {
        strength: f64,
        viscosity: f64,
        energy_budget_eta: f64,
    },
    SymplecticReservoirSgs {
        gamma_helical: f64,
        gamma_curl: f64,
        eddy_viscosity: f64,
        t_sgs_scale: f64,
        vorticity_mode: bool,
        seed: u64,
    },
}

/// Declarative two-phase variable-density liquid/gas level-set configuration for Eulerian fluid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidMultiphaseDecl {
    pub rho_heavy: f64,
    pub rho_light: f64,
    pub surface_tension_sigma: f64,
    pub interface_y: f64,
}

impl Default for FluidMultiphaseDecl {
    fn default() -> Self {
        Self {
            rho_heavy: 1000.0,
            rho_light: 1.2,
            surface_tension_sigma: 0.072,
            interface_y: 0.25,
        }
    }
}

/// Declarative time-integration scheme for Layer-1 MPM continuum domains.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MpmIntegratorDecl {
    #[default]
    ExplicitApic,
    ImplicitCg {
        max_cg_iters: usize,
        tol: f64,
    },
}

/// Declarative simulation domain participating in a [`PhysicsSystem`].
#[derive(Clone, Debug, PartialEq)]
pub enum PhysicsDomainSpec {
    RigidBody {
        id: String,
        pose: Se3,
        linear_vel: [f64; 3],
        angular_vel: [f64; 3],
        mass: f64,
        restitution: f64,
        friction: f64,
        collider: ColliderDecl,
        color: [f32; 3],
        is_static: bool,
    },
    Fracture {
        id: String,
        graph: GeoGraphSpec,
        density: f64,
        glue_strength: f64,
        restitution: f64,
        friction: f64,
    },
    Cloth {
        id: String,
        graph: GeoGraphSpec,
        stretch_stiffness: f64,
        bending_stiffness: f64,
        damping: f64,
        use_ipc: bool,
        pinned_vertices: Vec<usize>,
        area_density: Option<f64>,
        contact_margin: Option<f64>,
        self_collision: bool,
    },
    TetFem {
        id: String,
        graph: GeoGraphSpec,
        youngs_modulus: f64,
        poisson_ratio: f64,
        density: f64,
        damping: Option<f64>,
        pinned_vertices: Vec<usize>,
    },
    Mpm {
        id: String,
        graph: GeoGraphSpec,
        material: MpmMaterialDecl,
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
        density: f64,
        field_wrangle: Option<String>,
        particle_spacing: Option<f64>,
        initial_velocity: [f64; 3],
        integrator: MpmIntegratorDecl,
        flip_ratio: f64,
        boundary_friction: Option<f64>,
        cfl: Option<f64>,
    },
    Fluid {
        id: String,
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
        buoyancy_beta: f64,
        vorticity_confinement: f64,
        field_wrangle: Option<String>,
        advection: FluidAdvectionDecl,
        turbulence: FluidTurbulenceDecl,
        open_top: bool,
        use_mgpcg: bool,
        density_dissipation: Option<f64>,
        temperature_cooling: Option<f64>,
        multiphase: Option<FluidMultiphaseDecl>,
    },
    Articulation {
        id: String,
        urdf_xml: Option<String>,
        base_pose: Se3,
        initial_q: Vec<f64>,
        use_hydroelastic: bool,
        enable_self_collision: bool,
        hydroelastic_modulus: Option<f64>,
    },
    CosseratRod {
        id: String,
        points: Vec<[f64; 3]>,
        radius: f64,
        density: f64,
        stretch_compliance: f64,
        bend_compliance: f64,
        twist_compliance: f64,
        pinned_nodes: Vec<usize>,
    },
    AcousticCavity {
        id: String,
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
        speed_of_sound: f64,
        air_density: f64,
        absorption: Option<f64>,
        material: Option<String>,
    },
    ChipCochainField {
        id: String,
        axiom_mask: u16,
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
    },
    /// 5-Atom Exterior-GENERIC sounding body (string, drum, plate, reed, vocal tract) living in
    /// Layer P 3D space and radiating physically into [`Self::AcousticCavity`] / `AcousticMic`.
    AcousticBody {
        id: String,
        pose: Se3,
        graph_json: String,
        material: String,
    },
    /// 5-Atom Exterior-GENERIC nonlinear analog circuit (Moog ladder, BJT/FET/opto compressor,
    /// tube amp, tape hysteresis) living in Layer P as an EPHS Box driven by `ControlAnnotation`.
    AnalogCircuit {
        id: String,
        pose: Se3,
        graph_json: String,
    },
}

impl PhysicsDomainSpec {
    pub fn id(&self) -> &str {
        match self {
            Self::RigidBody { id, .. }
            | Self::Fracture { id, .. }
            | Self::Cloth { id, .. }
            | Self::TetFem { id, .. }
            | Self::Mpm { id, .. }
            | Self::Fluid { id, .. }
            | Self::Articulation { id, .. }
            | Self::CosseratRod { id, .. }
            | Self::AcousticCavity { id, .. }
            | Self::ChipCochainField { id, .. }
            | Self::AcousticBody { id, .. }
            | Self::AnalogCircuit { id, .. } => id,
        }
    }

    fn push_numbers(&self, out: &mut Vec<f64>) {
        match self {
            Self::RigidBody {
                pose,
                linear_vel,
                angular_vel,
                mass,
                restitution,
                friction,
                collider,
                ..
            } => {
                out.extend(pose.trans);
                out.extend([pose.rot.w, pose.rot.x, pose.rot.y, pose.rot.z]);
                out.extend(linear_vel);
                out.extend(angular_vel);
                out.extend([*mass, *restitution, *friction]);
                match collider {
                    ColliderDecl::Box { half_extents } => out.extend(half_extents),
                    ColliderDecl::Sphere { radius } => out.push(*radius),
                    ColliderDecl::Capsule { radius, length } => out.extend([*radius, *length]),
                    ColliderDecl::Cup {
                        outer_radius,
                        inner_radius,
                        height,
                        bottom_thickness,
                    } => out.extend([*outer_radius, *inner_radius, *height, *bottom_thickness]),
                    ColliderDecl::Plane { normal, offset } => {
                        out.extend(normal);
                        out.push(*offset);
                    }
                }
            }
            Self::Fracture {
                density,
                glue_strength,
                restitution,
                friction,
                ..
            } => out.extend([*density, *glue_strength, *restitution, *friction]),
            Self::Cloth {
                stretch_stiffness,
                bending_stiffness,
                damping,
                area_density,
                contact_margin,
                ..
            } => {
                out.extend([*stretch_stiffness, *bending_stiffness, *damping]);
                if let Some(rho) = area_density {
                    out.push(*rho);
                }
                if let Some(margin) = contact_margin {
                    out.push(*margin);
                }
            }
            Self::TetFem {
                youngs_modulus,
                poisson_ratio,
                density,
                damping,
                ..
            } => {
                out.extend([*youngs_modulus, *poisson_ratio, *density]);
                if let Some(d) = damping {
                    out.push(*d);
                }
            }
            Self::Mpm {
                voxel_size,
                origin,
                density,
                particle_spacing,
                initial_velocity,
                integrator,
                flip_ratio,
                boundary_friction,
                cfl,
                ..
            } => {
                out.push(*voxel_size);
                out.extend(origin);
                out.push(*density);
                out.extend(initial_velocity);
                out.push(*flip_ratio);
                if let Some(sp) = particle_spacing {
                    out.push(*sp);
                }
                if let Some(mu) = boundary_friction {
                    out.push(*mu);
                }
                if let Some(c) = cfl {
                    out.push(*c);
                }
                if let MpmIntegratorDecl::ImplicitCg { tol, .. } = integrator {
                    out.push(*tol);
                }
            }
            Self::Fluid {
                voxel_size,
                origin,
                buoyancy_beta,
                vorticity_confinement,
                turbulence,
                density_dissipation,
                temperature_cooling,
                multiphase,
                ..
            } => {
                out.push(*voxel_size);
                out.extend(origin);
                out.extend([*buoyancy_beta, *vorticity_confinement]);
                if let Some(d) = density_dissipation {
                    out.push(*d);
                }
                if let Some(c) = temperature_cooling {
                    out.push(*c);
                }
                if let Some(mp) = multiphase {
                    out.extend([
                        mp.rho_heavy,
                        mp.rho_light,
                        mp.surface_tension_sigma,
                        mp.interface_y,
                    ]);
                }
                match turbulence {
                    FluidTurbulenceDecl::WavePacketSgs {
                        strength,
                        viscosity,
                        energy_budget_eta,
                    } => out.extend([*strength, *viscosity, *energy_budget_eta]),
                    FluidTurbulenceDecl::SymplecticReservoirSgs {
                        gamma_helical,
                        gamma_curl,
                        eddy_viscosity,
                        t_sgs_scale,
                        ..
                    } => out.extend([*gamma_helical, *gamma_curl, *eddy_viscosity, *t_sgs_scale]),
                    FluidTurbulenceDecl::LegacyVorticity | FluidTurbulenceDecl::None => {}
                }
            }
            Self::Articulation {
                base_pose,
                initial_q,
                hydroelastic_modulus,
                ..
            } => {
                out.extend(base_pose.trans);
                out.extend([
                    base_pose.rot.w,
                    base_pose.rot.x,
                    base_pose.rot.y,
                    base_pose.rot.z,
                ]);
                out.extend(initial_q.iter().copied());
                if let Some(e) = hydroelastic_modulus {
                    out.push(*e);
                }
            }
            Self::CosseratRod {
                points,
                radius,
                density,
                stretch_compliance,
                bend_compliance,
                twist_compliance,
                ..
            } => {
                for p in points {
                    out.extend(p);
                }
                out.extend([
                    *radius,
                    *density,
                    *stretch_compliance,
                    *bend_compliance,
                    *twist_compliance,
                ]);
            }
            Self::AcousticCavity {
                voxel_size,
                origin,
                speed_of_sound,
                air_density,
                absorption,
                ..
            } => {
                out.push(*voxel_size);
                out.extend(origin);
                out.extend([*speed_of_sound, *air_density]);
                if let Some(a) = absorption {
                    out.push(*a);
                }
            }
            Self::ChipCochainField {
                voxel_size, origin, ..
            } => {
                out.push(*voxel_size);
                out.extend(origin);
            }
            Self::AcousticBody { pose, .. } | Self::AnalogCircuit { pose, .. } => {
                out.extend(pose.trans);
                out.extend([pose.rot.w, pose.rot.x, pose.rot.y, pose.rot.z]);
            }
        }
    }
}

/// Kind of power-conserving Exterior-GENERIC Dirac coupling port between two domains.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiracCouplingKind {
    /// Bilateral mechanical contact / rigid-deformable attachment ($F \cdot v = \text{W}$).
    Mechanical,
    /// Vibro-acoustic radiation / multirate ZOH transducer ($p \cdot U = F \cdot v = \text{W}$).
    VibroAcoustic,
    /// Fluid-structure interaction (MPM/MAC fluid ↔ solid boundary).
    FluidStructure,
    /// Electro-thermo-elastic coupling ($V \cdot I$, $T \cdot \dot{S}$).
    ElectroThermoElastic,
}

/// Declarative Exterior-GENERIC power-conjugate Dirac coupling port ($Z_0$-normalized).
#[derive(Clone, Debug, PartialEq)]
pub struct DiracPortDecl {
    pub id: String,
    pub endpoint_a: String,
    pub endpoint_b: String,
    pub kind: DiracCouplingKind,
    /// Characteristic port impedance $Z_0 > 0$ used for symplectic diagonal scaling.
    pub z0_impedance: f64,
    /// Optional integer multirate substep ratio $N_{\text{sub}}$ (e.g. `Some(200)` for 240 Hz ↔ 48 kHz).
    pub multirate_substeps: Option<u32>,
}

/// Virtual sensor modality attached to a [`PhysicsSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SensorKind {
    Camera,
    Lidar,
    ForceTorque,
    Tactile,
    Imu,
    AcousticMic,
}

/// Declarative virtual sensor placed in Right-Handed Y-up SI meters.
#[derive(Clone, Debug, PartialEq)]
pub struct SensorDecl {
    pub id: String,
    pub kind: SensorKind,
    pub pose: Se3,
    pub mount_domain: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub fov_y_deg: Option<f64>,
}

/// Physical emitter modality attached to a [`PhysicsSystem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EmitterKind {
    FluidSmoke,
    AcousticSource,
}

/// Declarative world-space emitter placed in Right-Handed Y-up SI meters.
#[derive(Clone, Debug, PartialEq)]
pub struct EmitterDecl {
    pub id: String,
    pub kind: EmitterKind,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub intensity: f64,
    pub radius: Option<f64>,
    pub freq_hz: Option<f64>,
}

impl ColliderDecl {
    pub fn format_spec(&self) -> String {
        match self {
            Self::Box { half_extents: h } => format!("box:{},{},{}", h[0], h[1], h[2]),
            Self::Sphere { radius } => format!("sphere:{radius}"),
            Self::Capsule { radius, length } => format!("capsule:{radius},{length}"),
            Self::Cup {
                outer_radius,
                inner_radius,
                height,
                bottom_thickness,
            } => format!("cup:{outer_radius},{inner_radius},{height},{bottom_thickness}"),
            Self::Plane { normal: n, offset } => {
                format!("plane:{},{},{},{offset}", n[0], n[1], n[2])
            }
        }
    }

    pub fn parse_spec(spec: &str) -> Result<Self, String> {
        let (kind, rest) = spec
            .split_once(':')
            .ok_or_else(|| "shape must be `kind:params`".to_owned())?;
        let nums = parse_f64_csv(rest)?;
        match (kind, nums.as_slice()) {
            ("box", [x, y, z]) => Ok(Self::Box {
                half_extents: [*x, *y, *z],
            }),
            ("sphere", [radius]) => Ok(Self::Sphere { radius: *radius }),
            ("capsule", [radius, length]) => Ok(Self::Capsule {
                radius: *radius,
                length: *length,
            }),
            ("cup", [ro, ri, h, b]) => Ok(Self::Cup {
                outer_radius: *ro,
                inner_radius: *ri,
                height: *h,
                bottom_thickness: *b,
            }),
            ("plane", [nx, ny, nz, offset]) => Ok(Self::Plane {
                normal: [*nx, *ny, *nz],
                offset: *offset,
            }),
            _ => Err(format!("invalid collider `{spec}`")),
        }
    }
}

impl MpmMaterialDecl {
    pub fn format_spec(&self) -> String {
        match self {
            Self::Liquid { bulk_modulus, gamma, viscosity } => {
                format!("liquid:{bulk_modulus},{gamma},{viscosity}")
            }
            Self::NeoHookean { youngs_modulus, poisson_ratio } => {
                format!("neo_hookean:{youngs_modulus},{poisson_ratio}")
            }
            Self::Snow {
                youngs_modulus,
                poisson_ratio,
                critical_compression,
                critical_stretch,
                hardening,
            } => format!(
                "snow:{youngs_modulus},{poisson_ratio},{critical_compression},{critical_stretch},{hardening}"
            ),
            Self::Sand {
                youngs_modulus,
                poisson_ratio,
                friction_angle_deg,
                cohesion,
            } => format!("sand:{youngs_modulus},{poisson_ratio},{friction_angle_deg},{cohesion}"),
            Self::Metal {
                youngs_modulus,
                poisson_ratio,
                yield_stress,
                hardening,
            } => format!("metal:{youngs_modulus},{poisson_ratio},{yield_stress},{hardening}"),
        }
    }

    pub fn parse_spec(spec: &str) -> Result<Self, String> {
        let (kind, rest) = spec
            .split_once(':')
            .ok_or_else(|| "material must be `kind:params`".to_owned())?;
        let nums = parse_f64_csv(rest)?;
        match (kind, nums.as_slice()) {
            ("liquid", [b, g, v]) => Ok(Self::Liquid {
                bulk_modulus: *b,
                gamma: *g,
                viscosity: *v,
            }),
            ("neo_hookean", [e, nu]) => Ok(Self::NeoHookean {
                youngs_modulus: *e,
                poisson_ratio: *nu,
            }),
            ("snow", [e, nu, tc, ts, h]) => Ok(Self::Snow {
                youngs_modulus: *e,
                poisson_ratio: *nu,
                critical_compression: *tc,
                critical_stretch: *ts,
                hardening: *h,
            }),
            ("sand", [e, nu, fa, c]) => Ok(Self::Sand {
                youngs_modulus: *e,
                poisson_ratio: *nu,
                friction_angle_deg: *fa,
                cohesion: *c,
            }),
            ("metal", [e, nu, ys, h]) => Ok(Self::Metal {
                youngs_modulus: *e,
                poisson_ratio: *nu,
                yield_stress: *ys,
                hardening: *h,
            }),
            _ => Err(format!("invalid MPM material `{spec}`")),
        }
    }
}

impl FluidAdvectionDecl {
    pub fn format_spec(self) -> String {
        match self {
            Self::MacCormack => "maccormack".to_owned(),
            Self::CovectorFlowMap { reinit_interval } => {
                format!("covector_flow_map:{}", reinit_interval.max(1))
            }
        }
    }

    pub fn parse_spec(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.eq_ignore_ascii_case("maccormack") {
            return Ok(Self::MacCormack);
        }
        if trimmed.eq_ignore_ascii_case("covector_flow_map") {
            return Ok(Self::CovectorFlowMap { reinit_interval: 4 });
        }
        if let Some((kind, rest)) = trimmed.split_once(':')
            && kind.eq_ignore_ascii_case("covector_flow_map")
        {
            let n = rest
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|&v| v >= 1)
                .ok_or_else(|| format!("invalid covector_flow_map reinit_interval `{rest}`"))?;
            return Ok(Self::CovectorFlowMap { reinit_interval: n });
        }
        Err(format!("invalid fluid advection `{spec}`"))
    }
}

impl FluidTurbulenceDecl {
    pub fn format_spec(self) -> String {
        match self {
            Self::LegacyVorticity => "legacy_vorticity".to_owned(),
            Self::None => "none".to_owned(),
            Self::WavePacketSgs {
                strength,
                viscosity,
                energy_budget_eta,
            } => format!("wave_packet_sgs:{strength},{viscosity},{energy_budget_eta}"),
            Self::SymplecticReservoirSgs {
                gamma_helical,
                gamma_curl,
                eddy_viscosity,
                t_sgs_scale,
                vorticity_mode,
                seed,
            } => format!(
                "symplectic_reservoir_sgs:{gamma_helical},{gamma_curl},{eddy_viscosity},{t_sgs_scale},{},{seed}",
                u8::from(vorticity_mode)
            ),
        }
    }

    pub fn parse_spec(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.eq_ignore_ascii_case("legacy_vorticity") {
            return Ok(Self::LegacyVorticity);
        }
        if trimmed.eq_ignore_ascii_case("none") {
            return Ok(Self::None);
        }
        if trimmed.eq_ignore_ascii_case("wave_packet_sgs") {
            return Ok(Self::WavePacketSgs {
                strength: 0.18,
                viscosity: 2e-4,
                energy_budget_eta: 0.0,
            });
        }
        if trimmed.eq_ignore_ascii_case("symplectic_reservoir_sgs") {
            return Ok(Self::SymplecticReservoirSgs {
                gamma_helical: 0.25,
                gamma_curl: 0.15,
                eddy_viscosity: 0.02,
                t_sgs_scale: 0.25,
                vorticity_mode: false,
                seed: 0,
            });
        }
        let Some((kind, rest)) = trimmed.split_once(':') else {
            return Err(format!("invalid fluid turbulence `{spec}`"));
        };
        if kind.eq_ignore_ascii_case("wave_packet_sgs") {
            let nums = parse_f64_csv(rest)?;
            return match nums.as_slice() {
                [strength, viscosity, energy_budget_eta] => Ok(Self::WavePacketSgs {
                    strength: *strength,
                    viscosity: *viscosity,
                    energy_budget_eta: *energy_budget_eta,
                }),
                _ => Err(format!("invalid wave_packet_sgs `{spec}`")),
            };
        }
        if kind.eq_ignore_ascii_case("symplectic_reservoir_sgs") {
            let parts: Vec<&str> = rest.split(',').collect();
            if parts.len() != 6 {
                return Err(format!(
                    "symplectic_reservoir_sgs expects 6 params, got `{spec}`"
                ));
            }
            let floats = parse_f64_csv(&parts[..4].join(","))?;
            let vorticity_mode = match parts[4].trim() {
                "0" | "false" => false,
                "1" | "true" => true,
                other => return Err(format!("invalid vorticity_mode `{other}`")),
            };
            let seed = parts[5]
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("invalid seed `{}`", parts[5]))?;
            return Ok(Self::SymplecticReservoirSgs {
                gamma_helical: floats[0],
                gamma_curl: floats[1],
                eddy_viscosity: floats[2],
                t_sgs_scale: floats[3],
                vorticity_mode,
                seed,
            });
        }
        Err(format!("invalid fluid turbulence `{spec}`"))
    }
}

impl FluidMultiphaseDecl {
    pub fn format_spec(self) -> String {
        format!(
            "{},{},{},{}",
            self.rho_heavy, self.rho_light, self.surface_tension_sigma, self.interface_y
        )
    }

    pub fn parse_spec(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.eq_ignore_ascii_case("default") || trimmed.eq_ignore_ascii_case("water_air") {
            return Ok(Self::default());
        }
        let body = trimmed.strip_prefix("multiphase:").unwrap_or(trimmed);
        let nums = parse_f64_csv(body)?;
        match nums.as_slice() {
            [rho_heavy, rho_light, surface_tension_sigma, interface_y] => Ok(Self {
                rho_heavy: *rho_heavy,
                rho_light: *rho_light,
                surface_tension_sigma: *surface_tension_sigma,
                interface_y: *interface_y,
            }),
            _ => Err(format!(
                "invalid fluid multiphase `{spec}` (expected rho_heavy,rho_light,sigma,interface_y)"
            )),
        }
    }
}

impl MpmIntegratorDecl {
    pub fn format_spec(self) -> String {
        match self {
            Self::ExplicitApic => "explicit_apic".to_owned(),
            Self::ImplicitCg { max_cg_iters, tol } => {
                format!("implicit_cg:{},{tol}", max_cg_iters.max(1))
            }
        }
    }

    pub fn parse_spec(spec: &str) -> Result<Self, String> {
        let trimmed = spec.trim();
        if trimmed.eq_ignore_ascii_case("explicit_apic") {
            return Ok(Self::ExplicitApic);
        }
        if trimmed.eq_ignore_ascii_case("implicit_cg") {
            return Ok(Self::ImplicitCg {
                max_cg_iters: 32,
                tol: 1e-4,
            });
        }
        if let Some((kind, rest)) = trimmed.split_once(':')
            && kind.eq_ignore_ascii_case("implicit_cg")
        {
            let (iters_s, tol_s) = rest
                .split_once(',')
                .ok_or_else(|| format!("implicit_cg expects `iters,tol`, got `{spec}`"))?;
            let max_cg_iters = iters_s
                .trim()
                .parse::<usize>()
                .ok()
                .filter(|&v| v >= 1)
                .ok_or_else(|| format!("invalid max_cg_iters `{iters_s}`"))?;
            let tol = tol_s
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.0)
                .ok_or_else(|| format!("invalid tol `{tol_s}`"))?;
            return Ok(Self::ImplicitCg { max_cg_iters, tol });
        }
        Err(format!("invalid MPM integrator `{spec}`"))
    }
}

impl DiracCouplingKind {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Mechanical => "mechanical",
            Self::VibroAcoustic => "vibro_acoustic",
            Self::FluidStructure => "fluid_structure",
            Self::ElectroThermoElastic => "electro_thermo_elastic",
        }
    }

    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "mechanical" => Some(Self::Mechanical),
            "vibro_acoustic" => Some(Self::VibroAcoustic),
            "fluid_structure" => Some(Self::FluidStructure),
            "electro_thermo_elastic" => Some(Self::ElectroThermoElastic),
            _ => None,
        }
    }
}

impl SensorKind {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Camera => "camera",
            Self::Lidar => "lidar",
            Self::ForceTorque => "force_torque",
            Self::Tactile => "tactile",
            Self::Imu => "imu",
            Self::AcousticMic => "acoustic_mic",
        }
    }

    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "camera" => Some(Self::Camera),
            "lidar" => Some(Self::Lidar),
            "force_torque" => Some(Self::ForceTorque),
            "tactile" => Some(Self::Tactile),
            "imu" => Some(Self::Imu),
            "acoustic_mic" => Some(Self::AcousticMic),
            _ => None,
        }
    }
}

impl EmitterKind {
    pub const fn id(self) -> &'static str {
        match self {
            Self::FluidSmoke => "fluid_smoke",
            Self::AcousticSource => "acoustic_source",
        }
    }

    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "fluid_smoke" => Some(Self::FluidSmoke),
            "acoustic_source" => Some(Self::AcousticSource),
            _ => None,
        }
    }
}

/// Temporal interpolation semantics for a Flicks-indexed [`ControlAnnotation`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AnnotationInterpolation {
    /// Impulse-invariant excitation ($\bar{u} = I_k / \Delta t$ across multirate strata).
    Impulse,
    /// Zero-order hold (stepped digital clocks, gates, triggers).
    StepZoh,
    /// Continuous $C^0$ piecewise-linear trajectory (default).
    #[default]
    Linear,
    /// Monotonicity-preserving $C^1$ Fritsch–Carlson PCHIP spline (forces, voltages, pressures).
    Pchip,
    /// Cumulative cubic B-spline on $SE(3)$ (Kim–Kim–Shin 1995) yielding $C^2$ pose + body twist.
    Se3LieSpline,
}

impl AnnotationInterpolation {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Impulse => "impulse",
            Self::StepZoh => "step_zoh",
            Self::Linear => "linear",
            Self::Pchip => "pchip",
            Self::Se3LieSpline => "se3_lie_spline",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "impulse" => Some(Self::Impulse),
            "step_zoh" | "step" | "zoh" => Some(Self::StepZoh),
            "linear" => Some(Self::Linear),
            "pchip" => Some(Self::Pchip),
            "se3_lie_spline" | "se3" => Some(Self::Se3LieSpline),
            _ => None,
        }
    }
}

/// Provenance of a [`ControlAnnotation`] record (user/code/adjoint input vs Layer-P auto-recorded event).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AnnotationOrigin {
    /// Authored by code combinators, interactive control, or differentiable adjoint optimizer.
    #[default]
    UserControl,
    /// Automatically emitted back into [`AnnotationTable`] by Layer-P simulation sensors/events
    /// (impacts, fractures, acoustic energy peaks, optical state transitions).
    AutoRecordedEvent,
}

impl AnnotationOrigin {
    pub const fn id(self) -> &'static str {
        match self {
            Self::UserControl => "user_control",
            Self::AutoRecordedEvent => "auto_recorded_event",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        match id {
            "user_control" => Some(Self::UserControl),
            "auto_recorded_event" => Some(Self::AutoRecordedEvent),
            _ => None,
        }
    }
}

/// Typed boundary excitation or recorded physical observation payload carried by a [`ControlAnnotation`].
#[derive(Clone, Debug, PartialEq)]
pub enum AnnotationValue {
    Scalar(f64),
    Vec(Vec<f64>),
    Map(BTreeMap<String, f64>),
    /// Flicks-indexed multi-channel trajectory `[(t_flicks, [v0, v1, ...])]`.
    Curve(Vec<(i64, Vec<f64>)>),
    /// Flicks-indexed $SE(3)$ pose spline `[(t_flicks, Se3)]`.
    Se3Spline(Vec<(i64, Se3)>),
}

impl AnnotationValue {
    pub(crate) fn push_numbers(&self, out: &mut Vec<f64>) {
        match self {
            Self::Scalar(v) => out.push(*v),
            Self::Vec(vs) => out.extend(vs.iter().copied()),
            Self::Map(m) => out.extend(m.values().copied()),
            Self::Curve(pts) => {
                for (_, vs) in pts {
                    out.extend(vs.iter().copied());
                }
            }
            Self::Se3Spline(pts) => {
                for (_, p) in pts {
                    out.extend(p.trans);
                    out.extend([p.rot.w, p.rot.x, p.rot.y, p.rot.z]);
                }
            }
        }
    }

    /// Canonical compact JSON encoding matching `gauge-lang` `world_json` (`{"kind":...,"data":...}`).
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        match self {
            Self::Scalar(v) => {
                let _ = write!(out, "{{\"kind\":\"scalar\",\"data\":{}}}", json_f64(*v));
            }
            Self::Vec(vs) => {
                out.push_str("{\"kind\":\"vec\",\"data\":[");
                write_f64_list(&mut out, vs);
                out.push_str("]}");
            }
            Self::Map(m) => {
                out.push_str("{\"kind\":\"map\",\"data\":{");
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(&mut out, k);
                    let _ = write!(out, ":{}", json_f64(*v));
                }
                out.push_str("}}");
            }
            Self::Curve(pts) => {
                out.push_str("{\"kind\":\"curve\",\"data\":[");
                for (i, (t, vs)) in pts.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "[{t},[");
                    write_f64_list(&mut out, vs);
                    out.push_str("]]");
                }
                out.push_str("]}");
            }
            Self::Se3Spline(pts) => {
                out.push_str("{\"kind\":\"se3_spline\",\"data\":[");
                for (i, (t, p)) in pts.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "[{t},{{\"pos\":[");
                    write_f64_list(&mut out, &p.trans);
                    out.push_str("],\"q_wxyz\":[");
                    write_f64_list(&mut out, &[p.rot.w, p.rot.x, p.rot.y, p.rot.z]);
                    out.push_str("]}]");
                }
                out.push_str("]}");
            }
        }
        out
    }
}

/// Unified Flicks-indexed spatiotemporal control excitation or auto-recorded physical event.
///
/// Post-DAW architecture: robot joint torques, cello bow forces, analog circuit CV/audio voltages,
/// chip VDD pulses, fluid nozzles, camera $SE(3)$ trajectories, and auto-recorded impacts/fractures
/// all share this single typed boundary-port record (`FLICKS_PER_SECOND = 705_600_000`).
#[derive(Clone, Debug, PartialEq)]
pub struct ControlAnnotation {
    pub id: String,
    pub domain: String,
    pub port: String,
    pub t_flicks: i64,
    pub duration_flicks: Option<i64>,
    pub value: AnnotationValue,
    pub interpolation: AnnotationInterpolation,
    pub origin: AnnotationOrigin,
    pub tags: BTreeMap<String, String>,
}

impl ControlAnnotation {
    /// Canonical compact JSON object matching `gauge-lang` `world_json` (`physics.annotations[*]`).
    pub fn to_json(&self) -> String {
        let mut out = String::from("{");
        out.push_str("\"id\":");
        write_json_str(&mut out, &self.id);
        out.push_str(",\"domain\":");
        write_json_str(&mut out, &self.domain);
        out.push_str(",\"port\":");
        write_json_str(&mut out, &self.port);
        let _ = write!(out, ",\"t_flicks\":{}", self.t_flicks);
        if let Some(dur) = self.duration_flicks {
            let _ = write!(out, ",\"duration_flicks\":{dur}");
        }
        out.push_str(",\"interpolation\":");
        write_json_str(&mut out, self.interpolation.id());
        out.push_str(",\"origin\":");
        write_json_str(&mut out, self.origin.id());
        out.push_str(",\"value\":");
        out.push_str(&self.value.to_json());
        if !self.tags.is_empty() {
            out.push_str(",\"tags\":{");
            for (i, (k, v)) in self.tags.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_str(&mut out, k);
                out.push(':');
                write_json_str(&mut out, v);
            }
            out.push('}');
        }
        out.push('}');
        out
    }
}

/// Ordered Flicks-indexed table of [`ControlAnnotation`] records (for dataset export, agent
/// inspection, and Layer-P -> Layer-E read-only auto-annotation back-recording).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnnotationTable {
    pub records: Vec<ControlAnnotation>,
}

impl AnnotationTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, record: ControlAnnotation) {
        self.records.push(record);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("[");
        for (i, rec) in self.records.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&rec.to_json());
        }
        out.push(']');
        out
    }

    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for rec in &self.records {
            out.push_str(&rec.to_json());
            out.push('\n');
        }
        out
    }
}

fn json_f64(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_owned();
    }
    if v == 0.0 {
        return "0".to_owned();
    }
    let s = format!("{v}");
    s
}

fn write_f64_list(out: &mut String, vs: &[f64]) {
    for (i, &v) in vs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_f64(v));
    }
}

fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn parse_f64_csv(text: &str) -> Result<Vec<f64>, String> {
    text.split(',')
        .map(|p| {
            p.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("`{p}` is not a finite number"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multirate_clock_strata_has_exact_flicks_divisors_and_integer_substeps() {
        let strata = MultirateClockStrata::default();
        assert!(strata.is_valid());
        assert_eq!(strata.optical_flicks(), Some(11_760_000));
        assert_eq!(strata.macro_flicks(), Some(2_940_000));
        assert_eq!(strata.acoustic_flicks(), Some(14_700));
        assert_eq!(strata.acoustic_substeps_per_macro(), Some(200));
    }

    #[test]
    fn spatial_frame_roundtrips_ids_and_defaults_to_legacy_compat() {
        assert_eq!(
            SpatialFrame::default(),
            SpatialFrame::LegacyFrameHeightsYDown
        );
        for frame in SpatialFrame::ALL {
            assert_eq!(SpatialFrame::from_id(frame.id()), Some(frame));
        }
        assert!(SpatialFrame::MetricYUp.is_metric_y_up());
        assert!(!SpatialFrame::LegacyFrameHeightsYDown.is_metric_y_up());
    }

    #[test]
    fn advanced_fluid_and_mpm_decls_roundtrip_specs() {
        let advs = [
            FluidAdvectionDecl::MacCormack,
            FluidAdvectionDecl::CovectorFlowMap { reinit_interval: 6 },
        ];
        for adv in advs {
            assert_eq!(
                FluidAdvectionDecl::parse_spec(&adv.format_spec()).unwrap(),
                adv
            );
        }

        let turbs = [
            FluidTurbulenceDecl::LegacyVorticity,
            FluidTurbulenceDecl::None,
            FluidTurbulenceDecl::WavePacketSgs {
                strength: 0.22,
                viscosity: 1e-4,
                energy_budget_eta: 0.05,
            },
            FluidTurbulenceDecl::SymplecticReservoirSgs {
                gamma_helical: 0.3,
                gamma_curl: 0.12,
                eddy_viscosity: 0.015,
                t_sgs_scale: 0.4,
                vorticity_mode: true,
                seed: 42,
            },
        ];
        for t in turbs {
            assert_eq!(
                FluidTurbulenceDecl::parse_spec(&t.format_spec()).unwrap(),
                t
            );
        }

        let ints = [
            MpmIntegratorDecl::ExplicitApic,
            MpmIntegratorDecl::ImplicitCg {
                max_cg_iters: 48,
                tol: 1e-5,
            },
        ];
        for i in ints {
            assert_eq!(MpmIntegratorDecl::parse_spec(&i.format_spec()).unwrap(), i);
        }
    }
}
