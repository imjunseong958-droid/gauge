//! Layer-1 declarative spatial frame, multirate `Flicks` clock strata, and Exterior-GENERIC
//! [`PhysicsSystem`] schema for [`super::World`].
//!
//! Elevates `kerf-model::World` from NLE-only Y-down frame heights to canonical Right-Handed
//! Y-up SI meters ($SE(3)$) while preserving 100% compatibility with legacy `kerf 1` documents
//! (`SpatialFrame::LegacyFrameHeightsYDown`) and pure 2D video-editing projects (`world: None`).

use crate::time::FLICKS_PER_SECOND;
pub use kerf_geom::graph::GeoGraphSpec;
pub use kerf_geom::lie::{Quat, Se3};

/// Spatial coordinate basis and length unit of a [`super::World`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpatialFrame {
    /// Canonical Layer-1 4D world frame: Right-Handed `+X` right, `+Y` up, `-Z` forward,
    /// in SI meters ($SE(3)$). Y-down screen projection lives strictly at the camera/view layer.
    MetricYUp,
    /// Legacy NLE 2.5D frame: `+X` right, `+Y` down, `+Z` away from the viewer, in frame heights
    /// (default when reading legacy `kerf 1` documents omitting `frame=metric_y_up`).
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
/// Absorbs the declarative intent of `kerf-world::sim_graph::SimSolverSpec` and `EnvSpec` into
/// Layer-1 IR (zero solver runtime types, zero `kerf-sim` dependency) so both execution surfaces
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
        issues
    }

    /// Whether no domains, ports, sensors, or emitters are declared.
    pub fn is_empty(&self) -> bool {
        self.domains.is_empty()
            && self.ports.is_empty()
            && self.sensors.is_empty()
            && self.emitters.is_empty()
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
    },
    TetFem {
        id: String,
        graph: GeoGraphSpec,
        youngs_modulus: f64,
        poisson_ratio: f64,
        density: f64,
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
    },
    Fluid {
        id: String,
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
        buoyancy_beta: f64,
        vorticity_confinement: f64,
        field_wrangle: Option<String>,
    },
    Articulation {
        id: String,
        urdf_xml: Option<String>,
        base_pose: Se3,
        initial_q: Vec<f64>,
    },
    CosseratRod {
        id: String,
        points: Vec<[f64; 3]>,
        radius: f64,
        density: f64,
        stretch_compliance: f64,
        bend_compliance: f64,
        twist_compliance: f64,
    },
    AcousticCavity {
        id: String,
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
        speed_of_sound: f64,
        air_density: f64,
    },
    ChipCochainField {
        id: String,
        axiom_mask: u16,
        dims: [usize; 3],
        voxel_size: f64,
        origin: [f64; 3],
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
            | Self::ChipCochainField { id, .. } => id,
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
                ..
            } => out.extend([*stretch_stiffness, *bending_stiffness, *damping]),
            Self::TetFem {
                youngs_modulus,
                poisson_ratio,
                density,
                ..
            } => out.extend([*youngs_modulus, *poisson_ratio, *density]),
            Self::Mpm {
                voxel_size,
                origin,
                density,
                ..
            } => {
                out.push(*voxel_size);
                out.extend(origin);
                out.push(*density);
            }
            Self::Fluid {
                voxel_size,
                origin,
                buoyancy_beta,
                vorticity_confinement,
                ..
            } => {
                out.push(*voxel_size);
                out.extend(origin);
                out.extend([*buoyancy_beta, *vorticity_confinement]);
            }
            Self::Articulation {
                base_pose,
                initial_q,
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
                ..
            } => {
                out.push(*voxel_size);
                out.extend(origin);
                out.extend([*speed_of_sound, *air_density]);
            }
            Self::ChipCochainField {
                voxel_size, origin, ..
            } => {
                out.push(*voxel_size);
                out.extend(origin);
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
}
