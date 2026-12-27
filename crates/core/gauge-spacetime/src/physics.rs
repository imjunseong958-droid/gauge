//! Layer-1 declarative spatial frame, multirate `Flicks` clock strata, and Exterior-GENERIC
//! [`PhysicsSystem`] schema for [`super::World`].
//!
//! Elevates `gauge-model::World` from NLE-only Y-down frame heights to canonical Right-Handed
//! Y-up SI meters ($SE(3)$) while preserving 100% compatibility with legacy `gauge 1` documents
//! (`SpatialFrame::LegacyFrameHeightsYDown`) and pure 2D video-editing projects (`world: None`).

mod annotations;

pub use annotations::{
    evaluate_annotation_at_flicks, minimum_jerk_ease, solve_cubic_bezier_easing,
    AnnotationInterpolation, AnnotationOrigin, AnnotationTable, AnnotationValue,
    BezierAnnotationKey, ControlAnnotation, EvaluatedAnnotation,
};

use crate::time::FLICKS_PER_SECOND;
pub use gauge_geom::graph::GeoGraphSpec;
pub use gauge_geom::lie::{Quat, Se3};

/// Spatial coordinate basis and length unit of a [`super::World`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SpatialFrame {
    /// Canonical Layer-1 4D world frame: Right-Handed `+X` right, `+Y` up, `-Z` forward,
    /// in SI meters ($SE(3)$). Y-down screen projection lives strictly at the camera/view layer.
    #[default]
    MetricYUp,
    /// Legacy NLE 2.5D frame: `+X` right, `+Y` down, `+Z` away from the viewer, in frame heights
    /// (retained only when an older `gauge 1` document explicitly writes `frame=legacy_y_down`).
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
/// Absorbs all physical, geometric, lighting, media-source, and control declarations into
/// Layer-1 IR (zero solver runtime types, zero Layer-E NLE/DAW dependencies) so every execution
/// surface (`CompiledWorldsheet` and `SimEnv`) lowers from the same unified spacetime world.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsSystem {
    /// Gravity vector in SI $\text{m}/\text{s}^2$ (canonical Y-up default: `[0.0, -9.81, 0.0]`).
    pub gravity: [f64; 3],
    /// Optional analytical horizontal ground plane height $y = y_0$ in SI meters.
    pub ground_y: Option<f64>,
    /// Default physics substeps per optical frame.
    pub substeps: u32,
    /// Participating physical and visual domains (rigid, fracture, cloth, TetFEM, MPM, fluid,
    /// articulation, Cosserat rod, acoustic cavity/body, analog circuit, chip/EM, visual mesh).
    pub domains: Vec<PhysicsDomainSpec>,
    /// Power-conjugate Exterior-GENERIC Dirac coupling ports with $Z_0$ characteristic impedance.
    pub ports: Vec<DiracPortDecl>,
    /// Virtual sensors observing this world (cameras, LiDAR, 6-axis F/T, tactile, IMU, mic).
    pub sensors: Vec<SensorDecl>,
    /// World-space physical emitters (fluid/smoke emitters, acoustic sources).
    pub emitters: Vec<EmitterDecl>,
    /// Physically-based lights anchored in $SE(3)$ world space (SI meters & radiant flux).
    pub lights: Vec<LightDecl>,
    /// In-world recorded media sources (screens, backdrop plates, acoustic transducers) in $SE(3)$.
    pub media_sources: Vec<MediaSourceDecl>,
    /// Unified Flicks-indexed spatiotemporal [`ControlAnnotation`] boundary port excitations &
    /// auto-recorded physical events (Post-DAW/Post-NLE single control stream across all domains).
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
            lights: Vec::new(),
            media_sources: Vec::new(),
            annotations: Vec::new(),
        }
    }
}

impl PhysicsSystem {
    /// Validate structural invariants of this physics system, returning `(code, message)` errors.
    pub fn validate_issues(&self, seq_id: &str) -> Vec<(&'static str, String)> {
        let mut issues = Vec::new();
        let mut req = |ok: bool, code: &'static str, msg: String| {
            if !ok {
                issues.push((code, msg));
            }
        };
        let pos = |v: f64| v.is_finite() && v > 0.0;
        let nonneg = |v: f64| v.is_finite() && v >= 0.0;
        req(
            self.substeps > 0,
            "world.physics",
            format!("sequence `{seq_id}` physics requires substeps >= 1"),
        );
        for p in &self.ports {
            req(
                pos(p.z0_impedance),
                "world.physics.port",
                format!("Dirac port `{}` requires z0_impedance > 0", p.id),
            );
        }
        for domain in &self.domains {
            match domain {
                PhysicsDomainSpec::Cloth {
                    id,
                    area_density,
                    contact_margin,
                    ..
                } => {
                    req(
                        area_density.is_none_or(pos),
                        "world.physics.cloth",
                        format!("cloth `{id}` requires area_density > 0"),
                    );
                    req(
                        contact_margin.is_none_or(pos),
                        "world.physics.cloth",
                        format!("cloth `{id}` requires contact_margin > 0"),
                    );
                }
                PhysicsDomainSpec::Mpm {
                    id,
                    particle_spacing,
                    flip_ratio,
                    boundary_friction,
                    cfl,
                    ..
                } => {
                    req(
                        particle_spacing.is_none_or(pos),
                        "world.physics.mpm",
                        format!("mpm `{id}` requires particle_spacing > 0"),
                    );
                    req(
                        flip_ratio.is_finite() && (0.0..=1.0).contains(flip_ratio),
                        "world.physics.mpm",
                        format!("mpm `{id}` requires flip_ratio in [0, 1]"),
                    );
                    req(
                        boundary_friction.is_none_or(nonneg),
                        "world.physics.mpm",
                        format!("mpm `{id}` requires boundary_friction >= 0"),
                    );
                    req(
                        cfl.is_none_or(pos),
                        "world.physics.mpm",
                        format!("mpm `{id}` requires cfl > 0"),
                    );
                }
                PhysicsDomainSpec::Fluid {
                    id,
                    density_dissipation,
                    temperature_cooling,
                    multiphase,
                    ..
                } => {
                    req(
                        density_dissipation.is_none_or(nonneg),
                        "world.physics.fluid",
                        format!("fluid `{id}` requires density_dissipation >= 0"),
                    );
                    req(
                        temperature_cooling.is_none_or(nonneg),
                        "world.physics.fluid",
                        format!("fluid `{id}` requires temperature_cooling >= 0"),
                    );
                    if let Some(mp) = multiphase {
                        req(
                            pos(mp.rho_heavy) && pos(mp.rho_light),
                            "world.physics.fluid",
                            format!(
                                "fluid `{id}` multiphase requires rho_heavy > 0 and rho_light > 0"
                            ),
                        );
                        req(
                            nonneg(mp.surface_tension_sigma),
                            "world.physics.fluid",
                            format!("fluid `{id}` multiphase requires surface_tension_sigma >= 0"),
                        );
                    }
                }
                PhysicsDomainSpec::AcousticCavity { id, absorption, .. } => {
                    req(
                        absorption.is_none_or(|a| a.is_finite() && (0.0..=1.0).contains(&a)),
                        "world.physics.cavity",
                        format!("cavity `{id}` requires absorption in [0, 1]"),
                    );
                }
                PhysicsDomainSpec::Articulation {
                    id,
                    hydroelastic_modulus,
                    ..
                } => {
                    req(
                        hydroelastic_modulus.is_none_or(pos),
                        "world.physics.articulation",
                        format!("articulation `{id}` requires hydroelastic_modulus > 0"),
                    );
                }
                PhysicsDomainSpec::TetFem { id, damping, .. } => {
                    req(
                        damping.is_none_or(nonneg),
                        "world.physics.tet_fem",
                        format!("tet_fem `{id}` requires damping >= 0"),
                    );
                }
                PhysicsDomainSpec::VisualMesh {
                    id, scale, props, ..
                } => {
                    req(
                        !id.trim().is_empty() && scale.iter().copied().all(pos),
                        "world.physics.visual_mesh",
                        format!("visual_mesh `{id}` requires non-empty id and positive scale"),
                    );
                    if let Some(p) = props {
                        req(
                            p.fit_height.is_none_or(pos),
                            "world.physics.visual_mesh",
                            format!("visual_mesh `{id}` requires fit_height > 0"),
                        );
                        req(
                            p.opacity
                                .is_none_or(|o| o.is_finite() && (0.0..=1.0).contains(&o)),
                            "world.physics.visual_mesh",
                            format!("visual_mesh `{id}` requires opacity in [0, 1]"),
                        );
                    }
                }
                PhysicsDomainSpec::VisualText {
                    id,
                    scale,
                    size_m,
                    opacity,
                    ..
                } => {
                    req(
                        !id.trim().is_empty()
                            && scale.iter().copied().all(pos)
                            && pos(*size_m)
                            && opacity.is_finite()
                            && (0.0..=1.0).contains(opacity),
                        "world.physics.visual_text",
                        format!(
                            "visual_text `{id}` requires non-empty id, positive scale/size_m, opacity in [0, 1]"
                        ),
                    );
                }
                _ => {}
            }
        }
        for l in &self.lights {
            req(
                !l.id.trim().is_empty() && nonneg(l.intensity),
                "world.physics.light",
                format!("light `{}` requires non-empty id and intensity >= 0", l.id),
            );
            req(
                l.radius_m.is_none_or(pos),
                "world.physics.light",
                format!("light `{}` requires radius_m > 0", l.id),
            );
            req(
                l.spot_cone_deg
                    .is_none_or(|d| d.is_finite() && d > 0.0 && d <= 180.0),
                "world.physics.light",
                format!("light `{}` requires spot_cone_deg in (0, 180]", l.id),
            );
            req(
                l.shadow_strength
                    .is_none_or(|s| s.is_finite() && (0.0..=1.0).contains(&s)),
                "world.physics.light",
                format!("light `{}` requires shadow_strength in [0, 1]", l.id),
            );
        }
        for ms in &self.media_sources {
            req(
                !ms.id.trim().is_empty() && !ms.media_path.trim().is_empty(),
                "world.physics.media_source",
                format!(
                    "media_source `{}` requires non-empty id and media_path",
                    ms.id
                ),
            );
            req(
                ms.size_m.iter().copied().all(pos)
                    && ms.rate_scale.is_finite()
                    && ms.rate_scale != 0.0,
                "world.physics.media_source",
                format!(
                    "media_source `{}` requires positive size_m and non-zero finite rate_scale",
                    ms.id
                ),
            );
            req(
                ms.source_in_flicks >= 0 && ms.duration_flicks.is_none_or(|d| d > 0),
                "world.physics.media_source",
                format!(
                    "media_source `{}` requires source_in_flicks >= 0 and duration_flicks > 0",
                    ms.id
                ),
            );
        }
        for ann in &self.annotations {
            req(
                !ann.id.trim().is_empty()
                    && !ann.domain.trim().is_empty()
                    && !ann.port.trim().is_empty(),
                "world.physics.annotate",
                format!(
                    "annotation `{}` requires non-empty id, domain, and port",
                    ann.id
                ),
            );
            req(
                ann.duration_flicks.is_none_or(|d| d >= 0),
                "world.physics.annotate",
                format!("annotation `{}` requires duration_flicks >= 0", ann.id),
            );
            match &ann.value {
                AnnotationValue::Curve(pts) => req(
                    !pts.windows(2).any(|w| w[1].0 < w[0].0),
                    "world.physics.annotate",
                    format!(
                        "annotation `{}` curve keyframes must have non-decreasing t_flicks",
                        ann.id
                    ),
                ),
                AnnotationValue::Se3Spline(pts) => req(
                    !pts.windows(2).any(|w| w[1].0 < w[0].0),
                    "world.physics.annotate",
                    format!(
                        "annotation `{}` se3_spline keyframes must have non-decreasing t_flicks",
                        ann.id
                    ),
                ),
                AnnotationValue::BezierCurve(keys) => {
                    req(
                        !keys.windows(2).any(|w| w[1].t_flicks < w[0].t_flicks),
                        "world.physics.annotate",
                        format!(
                            "annotation `{}` bezier keyframes must have non-decreasing t_flicks",
                            ann.id
                        ),
                    );
                    req(
                        keys.iter().all(|k| {
                            (0.0..=1.0).contains(&k.out_tangent[0])
                                && (0.0..=1.0).contains(&k.in_tangent[0])
                        }),
                        "world.physics.annotate",
                        format!(
                            "annotation `{}` bezier handle x coordinates must lie in [0, 1]",
                            ann.id
                        ),
                    );
                }
                _ => {}
            }
        }
        issues
    }

    /// Whether no domains, ports, sensors, emitters, lights, media sources, or annotations are declared.
    pub fn is_empty(&self) -> bool {
        self.domains.is_empty()
            && self.ports.is_empty()
            && self.sensors.is_empty()
            && self.emitters.is_empty()
            && self.lights.is_empty()
            && self.media_sources.is_empty()
            && self.annotations.is_empty()
    }

    /// Collect every floating-point number stored in this system for finiteness validation.
    pub fn numbers(&self) -> Vec<f64> {
        let mut out = Vec::new();
        out.extend(self.gravity);
        out.extend(self.ground_y);
        for d in &self.domains {
            d.push_numbers(&mut out);
        }
        for p in &self.ports {
            out.push(p.z0_impedance);
        }
        for s in &self.sensors {
            push_se3(&mut out, &s.pose);
            out.extend(s.fov_y_deg);
            if let Some(t) = &s.toric {
                out.extend(t.headroom);
                out.extend(t.frame_x);
            }
        }
        for e in &self.emitters {
            out.extend(e.position);
            out.extend(e.velocity);
            out.push(e.intensity);
            out.extend(e.radius);
            out.extend(e.freq_hz);
        }
        for l in &self.lights {
            push_se3(&mut out, &l.pose);
            out.extend(l.color_rgb);
            out.push(l.intensity);
            out.extend(l.radius_m);
            out.extend(l.spot_cone_deg);
            out.extend(l.shadow_strength);
            if let Some(sh) = &l.sh_coeffs {
                out.extend(sh);
            }
        }
        for ms in &self.media_sources {
            push_se3(&mut out, &ms.pose);
            out.extend(ms.size_m);
            out.extend([ms.rate_scale, ms.gain_db]);
        }
        for a in &self.annotations {
            a.value.push_numbers(&mut out);
        }
        out
    }
}

fn push_se3(out: &mut Vec<f64>, p: &Se3) {
    out.extend(p.trans);
    out.extend([p.rot.w, p.rot.x, p.rot.y, p.rot.z]);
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
    /// Visual/environment geometry domain anchored in Right-Handed Y-up SI meters ($SE(3)$)
    /// without requiring an NLE clip wrapper.
    VisualMesh {
        id: String,
        asset_path: Option<String>,
        geo_graph: Option<GeoGraphSpec>,
        pose: Se3,
        scale: [f64; 3],
        is_environment_shell: bool,
        material_override: Option<String>,
        props: Option<Box<VisualMeshProps>>,
    },
    /// 3D world-anchored text card placed in Right-Handed Y-up SI meters ($SE(3)$).
    VisualText {
        id: String,
        text: String,
        pose: Se3,
        scale: [f64; 3],
        parent: Option<String>,
        font: Option<String>,
        size_m: f64,
        color_rgb: [f64; 3],
        opacity: f64,
        enabled: bool,
    },
}

/// Optional hierarchy, height-fitting, PBR, visibility, rig-handle, and surface-shader properties
/// for [`PhysicsDomainSpec::VisualMesh`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VisualMeshProps {
    pub parent: Option<String>,
    pub fit_height: Option<f64>,
    pub unlit: Option<bool>,
    pub color_rgb: Option<[f64; 3]>,
    pub roughness: Option<f64>,
    pub metallic: Option<f64>,
    pub emissive: Option<f64>,
    pub opacity: Option<f64>,
    pub enabled: Option<bool>,
    pub role: Option<String>,
    pub handles: Option<String>,
    pub surface_shader: Option<String>,
    pub filmed: Option<bool>,
    pub prompt: Option<String>,
}

impl VisualMeshProps {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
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
            | Self::AnalogCircuit { id, .. }
            | Self::VisualMesh { id, .. }
            | Self::VisualText { id, .. } => id,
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
                push_se3(out, pose);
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
                out.extend(*area_density);
                out.extend(*contact_margin);
            }
            Self::TetFem {
                youngs_modulus,
                poisson_ratio,
                density,
                damping,
                ..
            } => {
                out.extend([*youngs_modulus, *poisson_ratio, *density]);
                out.extend(*damping);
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
                out.extend(*particle_spacing);
                out.extend(*boundary_friction);
                out.extend(*cfl);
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
                out.extend(*density_dissipation);
                out.extend(*temperature_cooling);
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
                push_se3(out, base_pose);
                out.extend(initial_q.iter().copied());
                out.extend(*hydroelastic_modulus);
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
                out.extend(*absorption);
            }
            Self::ChipCochainField {
                voxel_size, origin, ..
            } => {
                out.push(*voxel_size);
                out.extend(origin);
            }
            Self::AcousticBody { pose, .. } | Self::AnalogCircuit { pose, .. } => {
                push_se3(out, pose);
            }
            Self::VisualMesh {
                pose, scale, props, ..
            } => {
                push_se3(out, pose);
                out.extend(scale);
                if let Some(p) = props {
                    out.extend(p.fit_height);
                    if let Some(rgb) = p.color_rgb {
                        out.extend(rgb);
                    }
                    out.extend(p.roughness);
                    out.extend(p.metallic);
                    out.extend(p.emissive);
                    out.extend(p.opacity);
                }
            }
            Self::VisualText {
                pose,
                scale,
                size_m,
                color_rgb,
                opacity,
                ..
            } => {
                push_se3(out, pose);
                out.extend(scale);
                out.push(*size_m);
                out.extend(color_rgb);
                out.push(*opacity);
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SensorKind {
    #[default]
    Camera,
    Lidar,
    ForceTorque,
    Tactile,
    Imu,
    AcousticMic,
}

/// Declarative projective Toric camera framing attached to a [`SensorKind::Camera`] sensor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToricFramingDecl {
    pub look_at: String,
    pub framing: Option<String>,
    pub headroom: Option<f64>,
    pub frame_x: Option<f64>,
    pub avoid: Option<String>,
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
    pub toric: Option<ToricFramingDecl>,
}

impl Default for SensorDecl {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: SensorKind::Camera,
            pose: Se3::IDENTITY,
            mount_domain: None,
            width: None,
            height: None,
            fov_y_deg: None,
            toric: None,
        }
    }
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

/// Physically-based light source type anchored in Layer-P world space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LightKind {
    #[default]
    Directional,
    Point,
    Spot,
    Area,
    EnvironmentIbl,
    Ambient,
    Sh,
    Bounce,
}

impl LightKind {
    pub const fn id(self) -> &'static str {
        match self {
            Self::Directional => "directional",
            Self::Point => "point",
            Self::Spot => "spot",
            Self::Area => "area",
            Self::EnvironmentIbl => "environment_ibl",
            Self::Ambient => "ambient",
            Self::Sh => "sh",
            Self::Bounce => "bounce",
        }
    }

    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "directional" => Some(Self::Directional),
            "point" => Some(Self::Point),
            "spot" => Some(Self::Spot),
            "area" => Some(Self::Area),
            "environment_ibl" | "ibl" | "environment" => Some(Self::EnvironmentIbl),
            "ambient" => Some(Self::Ambient),
            "sh" => Some(Self::Sh),
            "bounce" => Some(Self::Bounce),
            _ => None,
        }
    }
}

/// Declarative physically-based light placed in Right-Handed Y-up SI meters ($SE(3)$).
#[derive(Clone, Debug, PartialEq)]
pub struct LightDecl {
    pub id: String,
    pub kind: LightKind,
    pub pose: Se3,
    pub color_rgb: [f64; 3],
    pub intensity: f64,
    pub radius_m: Option<f64>,
    pub spot_cone_deg: Option<f64>,
    pub shadow: bool,
    /// Optional continuous shadow softness/strength in `[0, 1]`; overrides boolean `shadow` when `Some`.
    pub shadow_strength: Option<f64>,
    pub environment_path: Option<String>,
    /// Optional 2nd-order spherical harmonics coefficients (`3 x 9 = 27`, R0..R8, G0..G8, B0..B8).
    pub sh_coeffs: Option<[f64; 27]>,
}

impl LightDecl {
    pub fn effective_shadow(&self) -> f32 {
        self.shadow_strength
            .map(|s| s.clamp(0.0, 1.0) as f32)
            .unwrap_or(if self.shadow { 1.0 } else { 0.0 })
    }
}

impl Default for LightDecl {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: LightKind::Directional,
            pose: Se3::IDENTITY,
            color_rgb: [1.0, 1.0, 1.0],
            intensity: 1.0,
            radius_m: None,
            spot_cone_deg: None,
            shadow: true,
            shadow_strength: None,
            environment_path: None,
            sh_coeffs: None,
        }
    }
}

/// Modality of an in-world recorded media source anchored in Layer-P spacetime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MediaSourceKind {
    #[default]
    VideoScreen,
    BackdropPlate,
    AcousticTransducer,
    /// Non-spatialized stereo audio bed (dialogue/music/foley stem) anchored in exact Flicks.
    AudioBed,
}

impl MediaSourceKind {
    pub const fn id(self) -> &'static str {
        match self {
            Self::VideoScreen => "video_screen",
            Self::BackdropPlate => "backdrop_plate",
            Self::AcousticTransducer => "acoustic_transducer",
            Self::AudioBed => "audio_bed",
        }
    }

    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "video_screen" => Some(Self::VideoScreen),
            "backdrop_plate" => Some(Self::BackdropPlate),
            "acoustic_transducer" => Some(Self::AcousticTransducer),
            "audio_bed" => Some(Self::AudioBed),
            _ => None,
        }
    }
}

/// Declarative recorded video/audio media source living physically inside Layer P ($SE(3)$ + Flicks).
#[derive(Clone, Debug, PartialEq)]
pub struct MediaSourceDecl {
    pub id: String,
    pub kind: MediaSourceKind,
    pub media_path: String,
    pub pose: Se3,
    pub size_m: [f64; 2],
    pub start_flicks: i64,
    pub source_in_flicks: i64,
    pub duration_flicks: Option<i64>,
    pub rate_scale: f64,
    pub gain_db: f64,
    pub loop_media: bool,
    pub enabled: bool,
}

impl Default for MediaSourceDecl {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: MediaSourceKind::VideoScreen,
            media_path: String::new(),
            pose: Se3::IDENTITY,
            size_m: [1.0, 1.0],
            start_flicks: 0,
            source_in_flicks: 0,
            duration_flicks: None,
            rate_scale: 1.0,
            gain_db: 0.0,
            loop_media: false,
            enabled: true,
        }
    }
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
    use std::collections::BTreeMap;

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
    fn spatial_frame_roundtrips_ids_and_defaults_to_metric_y_up() {
        assert_eq!(SpatialFrame::default(), SpatialFrame::MetricYUp);
        for frame in SpatialFrame::ALL {
            assert_eq!(SpatialFrame::from_id(frame.id()), Some(frame));
        }
        assert!(SpatialFrame::MetricYUp.is_metric_y_up());
        assert!(!SpatialFrame::LegacyFrameHeightsYDown.is_metric_y_up());
    }

    #[test]
    fn layer_p_lights_media_sources_visual_mesh_and_extended_annotations_validate() {
        let mut sys = PhysicsSystem::default();
        sys.domains.push(PhysicsDomainSpec::VisualMesh {
            id: "stage".to_owned(),
            asset_path: Some("assets/stage.glb".to_owned()),
            geo_graph: None,
            pose: Se3::IDENTITY,
            scale: [1.0, 1.0, 1.0],
            is_environment_shell: true,
            material_override: None,
            props: None,
        });
        sys.lights.push(LightDecl {
            id: "sun".to_owned(),
            kind: LightKind::Directional,
            pose: Se3::from_translation([0.0, 10.0, 4.0]),
            color_rgb: [1.0, 0.96, 0.9],
            intensity: 3.5,
            shadow: true,
            ..Default::default()
        });
        sys.media_sources.push(MediaSourceDecl {
            id: "screen0".to_owned(),
            kind: MediaSourceKind::VideoScreen,
            media_path: "media/clip.mp4".to_owned(),
            pose: Se3::from_translation([0.0, 1.5, -3.0]),
            size_m: [3.2, 1.8],
            ..MediaSourceDecl::default()
        });
        sys.annotations.push(ControlAnnotation {
            id: "fade".to_owned(),
            domain: "sun".to_owned(),
            port: "intensity".to_owned(),
            t_flicks: 0,
            duration_flicks: Some(FLICKS_PER_SECOND),
            value: AnnotationValue::BezierCurve(vec![
                BezierAnnotationKey {
                    t_flicks: 0,
                    values: vec![0.0],
                    out_tangent: [0.42, 0.0],
                    in_tangent: [0.0, 0.0],
                },
                BezierAnnotationKey {
                    t_flicks: FLICKS_PER_SECOND,
                    values: vec![1.0],
                    out_tangent: [1.0, 1.0],
                    in_tangent: [0.58, 1.0],
                },
            ]),
            interpolation: AnnotationInterpolation::Bezier,
            origin: AnnotationOrigin::UserControl,
            tags: BTreeMap::new(),
        });
        assert!(!sys.is_empty());
        assert!(sys.validate_issues("main").is_empty());
        assert_eq!(sys.annotations[0].at_time(), crate::Time::ZERO);
        assert_eq!(
            sys.annotations[0].duration_time(),
            Some(crate::Time::from_flicks(FLICKS_PER_SECOND))
        );
        assert!(sys.annotations[0].to_json().contains("\"bezier_curve\""));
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
