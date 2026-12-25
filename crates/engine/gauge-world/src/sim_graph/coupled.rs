//! The continua of a coupled world, built in the one place the `Coupled` solver and a `SimEnv`
//! both take them from.

use std::collections::BTreeMap;

use gauge_geom::geo::{GeoError, GeoTable};
use gauge_geom::lie::{Quat, Se3};
use gauge_geom::sop::{voronoi_fracture, FractureResult};
use gauge_media::error::{EngineError, Result};
use gauge_sim::articulation::LoopClosureConstraint;
use gauge_sim::coupling::{
    CoupledClothDomain, CoupledFluidDomain, CoupledMultiphysicsWorld, NamedDomain,
};
use gauge_sim::fluid::{
    AdvectionScheme, FluidConfig, FluidEmitter, FluidGrid, TurbulenceModel, WavePacketSgsConfig,
};
use gauge_sim::fracture::{FractureSimConfig, FractureWorld};
use gauge_sim::mpm::{MpmConfig, MpmMaterial, MpmSolver};
use gauge_sim::rod::{CosseratRod, CosseratRodConfig};
use gauge_sim::surface::SurfaceMeshSpec;
use gauge_sim::world::Collider;
use gauge_sim::TetMeshSpec;
use serde::{Deserialize, Serialize};

use super::{
    default_bend, default_buoyancy_beta, default_fluid_dims, default_fluid_origin,
    default_fluid_voxel_size, default_mpm_density, default_mpm_dims, default_mpm_origin,
    default_mpm_particle_spacing, default_mpm_voxel_size, default_rod_bend, default_rod_density,
    default_rod_end, default_rod_radius, default_rod_segments, default_rod_start,
    default_rod_stretch, default_rod_twist, default_stretch, default_true, default_vorticity,
    shift_geo_to_local, FluidEmitterSpec,
};
use crate::geo_graph::{eval_geo_graph, GeoGraphSpec};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoupledMpmSpec {
    pub graph: GeoGraphSpec,
    #[serde(default)]
    pub material: MpmMaterialSpec,
    #[serde(default = "default_mpm_dims")]
    pub dims: [usize; 3],
    #[serde(default = "default_mpm_voxel_size")]
    pub voxel_size: f64,
    #[serde(default = "default_mpm_origin")]
    pub origin: [f64; 3],
    #[serde(default = "default_mpm_particle_spacing")]
    pub particle_spacing: f64,
    #[serde(default = "default_mpm_density")]
    pub density: f64,
    #[serde(default)]
    pub initial_velocity: [f64; 3],
    #[serde(default)]
    pub integrator: MpmIntegratorSpec,
    #[serde(default)]
    pub flip_ratio: f64,
    #[serde(default)]
    pub boundary_friction: Option<f64>,
    #[serde(default)]
    pub cfl: Option<f64>,
    #[serde(default)]
    pub field_wrangle: Option<String>,
}

/// Two-phase variable-density liquid/gas level-set configuration for [`CoupledFluidSpec`].
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct FluidMultiphaseSpec {
    #[serde(default = "default_rho_heavy")]
    pub rho_heavy: f32,
    #[serde(default = "default_rho_light")]
    pub rho_light: f32,
    #[serde(default = "default_surface_tension")]
    pub surface_tension_sigma: f32,
    #[serde(default = "default_interface_y")]
    pub interface_y: f32,
}

fn default_rho_heavy() -> f32 {
    1000.0
}
fn default_rho_light() -> f32 {
    1.2
}
fn default_surface_tension() -> f32 {
    0.072
}
fn default_interface_y() -> f32 {
    0.25
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoupledFluidSpec {
    #[serde(default = "default_fluid_dims")]
    pub dims: [usize; 3],
    #[serde(default = "default_fluid_voxel_size")]
    pub voxel_size: f32,
    #[serde(default = "default_fluid_origin")]
    pub origin: [f32; 3],
    #[serde(default = "default_buoyancy_beta")]
    pub buoyancy_beta: f32,
    #[serde(default = "default_vorticity")]
    pub vorticity_confinement: f32,
    #[serde(default)]
    pub emitters: Vec<FluidEmitterSpec>,
    #[serde(default)]
    pub advection: FluidAdvectionSpec,
    #[serde(default)]
    pub turbulence: FluidTurbulenceSpec,
    #[serde(default = "default_true")]
    pub open_top: bool,
    #[serde(default = "default_true")]
    pub use_mgpcg: bool,
    #[serde(default)]
    pub density_dissipation: Option<f32>,
    #[serde(default)]
    pub temperature_cooling: Option<f32>,
    #[serde(default)]
    pub multiphase: Option<FluidMultiphaseSpec>,
    #[serde(default)]
    pub field_wrangle: Option<String>,
}

/// Declarative time-integration scheme for MPM solvers (`explicit_apic` or `implicit_cg`).
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MpmIntegratorSpec {
    #[default]
    ExplicitApic,
    ImplicitCg {
        #[serde(default = "default_mpm_cg_iters")]
        max_cg_iters: usize,
        #[serde(default = "default_mpm_cg_tol")]
        tol: f64,
    },
}

fn default_mpm_cg_iters() -> usize {
    32
}
fn default_mpm_cg_tol() -> f64 {
    1e-4
}

impl MpmIntegratorSpec {
    pub fn to_sim(self) -> gauge_sim::MpmIntegrator {
        match self {
            Self::ExplicitApic => gauge_sim::MpmIntegrator::ExplicitApic,
            Self::ImplicitCg { max_cg_iters, tol } => gauge_sim::MpmIntegrator::ImplicitCg {
                max_cg_iters: max_cg_iters.max(1),
                tol: tol.max(1e-10),
            },
        }
    }
}

/// Deformable DEC soft-surface / cloth substrate participating in [`super::SimSolverSpec::Coupled`]
/// and [`crate::env::EnvSpec`].
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoupledClothSpec {
    pub graph: GeoGraphSpec,
    #[serde(default = "default_stretch")]
    pub stretch_stiffness: f64,
    #[serde(default = "default_bend")]
    pub bending_stiffness: f64,
    #[serde(default = "default_cloth_area_density")]
    pub area_density: f64,
    #[serde(default = "default_cloth_linear_damping")]
    pub linear_damping: f64,
    #[serde(default)]
    pub pinned_vertices: Vec<usize>,
    #[serde(default = "default_cloth_contact_margin")]
    pub contact_margin: f64,
    #[serde(default = "default_coupled_true")]
    pub use_ipc: bool,
    #[serde(default)]
    pub self_collision: bool,
}

fn default_coupled_true() -> bool {
    true
}

fn default_cloth_area_density() -> f64 {
    1.0
}

fn default_cloth_linear_damping() -> f64 {
    0.02
}

fn default_cloth_contact_margin() -> f64 {
    0.015
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoupledRodSpec {
    /// Explicit polyline control points (when `points.len() >= 2`, overrides `start`/`end`/`segments`
    /// and preserves exact curved rest Darboux vectors via `CosseratRod::from_points`).
    #[serde(default)]
    pub points: Vec<[f64; 3]>,
    #[serde(default = "default_rod_start")]
    pub start: [f64; 3],
    #[serde(default = "default_rod_end")]
    pub end: [f64; 3],
    #[serde(default = "default_rod_segments")]
    pub segments: usize,
    #[serde(default = "default_rod_radius")]
    pub radius: f64,
    #[serde(default = "default_rod_density")]
    pub density: f64,
    #[serde(default = "default_rod_stretch")]
    pub stretch_compliance: f64,
    #[serde(default = "default_rod_bend")]
    pub bend_compliance: f64,
    #[serde(default = "default_rod_twist")]
    pub twist_compliance: f64,
    #[serde(default = "default_rod_damping")]
    pub linear_damping: f64,
    #[serde(default = "default_rod_damping")]
    pub angular_damping: f64,
    #[serde(default = "default_rod_friction")]
    pub friction: f64,
    #[serde(default)]
    pub enable_self_collision: bool,
    #[serde(default)]
    pub pinned_nodes: Vec<usize>,
    #[serde(default)]
    pub pinned_orientations: Vec<usize>,
}

fn default_rod_damping() -> f64 {
    0.05
}

fn default_rod_friction() -> f64 {
    0.4
}

/// Voronoi RBD fracture substrate participating in [`crate::env::EnvSpec`] and coupled worlds.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoupledFractureSpec {
    pub graph: GeoGraphSpec,
    #[serde(default = "default_fracture_density")]
    pub density: f64,
    #[serde(default = "default_fracture_glue")]
    pub glue_strength: f64,
    #[serde(default = "default_fracture_restitution")]
    pub restitution: f64,
    #[serde(default = "default_fracture_friction")]
    pub friction: f64,
    #[serde(default)]
    pub pinned_pieces: Vec<usize>,
    #[serde(default)]
    pub enable_static_equilibrium: bool,
}

fn default_fracture_density() -> f64 {
    2400.0
}
fn default_fracture_glue() -> f64 {
    50.0
}
fn default_fracture_restitution() -> f64 {
    0.2
}
fn default_fracture_friction() -> f64 {
    0.5
}

/// 3D volumetric Stable Neo-Hookean tetrahedral FEM substrate participating in [`crate::env::EnvSpec`].
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoupledTetFemSpec {
    pub graph: GeoGraphSpec,
    #[serde(default = "default_tet_youngs")]
    pub youngs_modulus: f64,
    #[serde(default = "default_tet_poisson")]
    pub poisson_ratio: f64,
    #[serde(default = "default_tet_density")]
    pub density: f64,
    #[serde(default = "default_tet_damping")]
    pub linear_damping: f64,
    #[serde(default)]
    pub pinned_vertices: Vec<usize>,
}

/// Persistent DEC Chip / EM / Thermal / Thermo-Elastic cochain field substrate (`CochainFieldSolver`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoupledChipSpec {
    #[serde(default = "default_chip_dims")]
    pub dims: [usize; 3],
    #[serde(default = "default_chip_voxel")]
    pub voxel_size: f64,
    #[serde(default)]
    pub origin: [f64; 3],
    /// Bitmask of `gauge_sim::AxiomMask` (`0` resolves to `CHIP_PDE = POISSON | DIFFUSION | ELASTICITY`).
    #[serde(default)]
    pub axiom_mask: u16,
    /// Optional persistent nodal current injection (Amperes at node 0) for Poisson/Joule heating.
    #[serde(default)]
    pub drive_current_a: f64,
    /// Optional persistent edge current drive (Amperes on first interior edges) for Maxwell curl-curl.
    #[serde(default)]
    pub drive_edge_current_a: f64,
}

fn default_chip_dims() -> [usize; 3] {
    [6, 6, 1]
}
fn default_chip_voxel() -> f64 {
    1.0e-3
}

/// 3D solid-carved volumetric DEC acoustic cavity (`CoupledAcousticCavity`) substrate.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CoupledAcousticCavitySpec {
    #[serde(default = "default_cavity_dims")]
    pub dims: [usize; 3],
    #[serde(default = "default_cavity_voxel")]
    pub voxel_size: f64,
    #[serde(default)]
    pub origin: [f64; 3],
    #[serde(default = "default_speed_of_sound")]
    pub speed_of_sound: f64,
    #[serde(default = "default_air_density")]
    pub air_density: f64,
    #[serde(default)]
    pub absorption: Option<f64>,
    #[serde(default)]
    pub material: Option<String>,
}

fn default_cavity_dims() -> [usize; 3] {
    [5, 4, 5]
}
fn default_cavity_voxel() -> f64 {
    0.4
}
fn default_speed_of_sound() -> f64 {
    343.0
}
fn default_air_density() -> f64 {
    1.225
}

fn default_acoustic_body_material() -> String {
    "metal".to_owned()
}

/// 5-Atom Exterior-GENERIC sounding body (`PhysicsDomainSpec::AcousticBody`) in Layer P.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct CoupledAcousticBodySpec {
    #[serde(default)]
    pub pose: Se3,
    #[serde(default)]
    pub graph_json: String,
    #[serde(default = "default_acoustic_body_material")]
    pub material: String,
}

/// 5-Atom Exterior-GENERIC nonlinear analog circuit (`PhysicsDomainSpec::AnalogCircuit`) in Layer P.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct CoupledCircuitSpec {
    #[serde(default)]
    pub pose: Se3,
    #[serde(default)]
    pub graph_json: String,
}

pub(crate) fn serialize_clock_strata<S: serde::Serializer>(
    v: &gauge_model::world::MultirateClockStrata,
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct Wire {
        optical_hz: u32,
        macro_hz: u32,
        acoustic_hz: u32,
        micro_hz: Option<u32>,
    }
    Wire {
        optical_hz: v.optical_hz,
        macro_hz: v.macro_hz,
        acoustic_hz: v.acoustic_hz,
        micro_hz: v.micro_hz,
    }
    .serialize(s)
}

pub(crate) fn deserialize_clock_strata<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<gauge_model::world::MultirateClockStrata, D::Error> {
    #[derive(Deserialize)]
    struct Wire {
        optical_hz: u32,
        macro_hz: u32,
        acoustic_hz: u32,
        #[serde(default)]
        micro_hz: Option<u32>,
    }
    let w = Wire::deserialize(d)?;
    Ok(gauge_model::world::MultirateClockStrata {
        optical_hz: w.optical_hz,
        macro_hz: w.macro_hz,
        acoustic_hz: w.acoustic_hz,
        micro_hz: w.micro_hz,
    })
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DiracKindWire {
    Mechanical,
    VibroAcoustic,
    FluidStructure,
    ElectroThermoElastic,
}

#[derive(Serialize, Deserialize)]
struct DiracPortWire {
    id: String,
    endpoint_a: String,
    endpoint_b: String,
    kind: DiracKindWire,
    z0_impedance: f64,
    #[serde(default)]
    multirate_substeps: Option<u32>,
}

pub(crate) fn serialize_dirac_ports<S: serde::Serializer>(
    ports: &[gauge_model::world::DiracPortDecl],
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    use gauge_model::world::DiracCouplingKind as K;
    let ws: Vec<DiracPortWire> = ports
        .iter()
        .map(|p| DiracPortWire {
            id: p.id.clone(),
            endpoint_a: p.endpoint_a.clone(),
            endpoint_b: p.endpoint_b.clone(),
            kind: match p.kind {
                K::Mechanical => DiracKindWire::Mechanical,
                K::VibroAcoustic => DiracKindWire::VibroAcoustic,
                K::FluidStructure => DiracKindWire::FluidStructure,
                K::ElectroThermoElastic => DiracKindWire::ElectroThermoElastic,
            },
            z0_impedance: p.z0_impedance,
            multirate_substeps: p.multirate_substeps,
        })
        .collect();
    ws.serialize(s)
}

pub(crate) fn deserialize_dirac_ports<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Vec<gauge_model::world::DiracPortDecl>, D::Error> {
    use gauge_model::world::DiracCouplingKind as K;
    let ws = Vec::<DiracPortWire>::deserialize(d)?;
    Ok(ws
        .into_iter()
        .map(|w| gauge_model::world::DiracPortDecl {
            id: w.id,
            endpoint_a: w.endpoint_a,
            endpoint_b: w.endpoint_b,
            kind: match w.kind {
                DiracKindWire::Mechanical => K::Mechanical,
                DiracKindWire::VibroAcoustic => K::VibroAcoustic,
                DiracKindWire::FluidStructure => K::FluidStructure,
                DiracKindWire::ElectroThermoElastic => K::ElectroThermoElastic,
            },
            z0_impedance: w.z0_impedance,
            multirate_substeps: w.multirate_substeps,
        })
        .collect())
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Wave2Telemetry {
    pub chip_peak_temp_k: Option<f64>,
    pub chip_joule_heat_w: f64,
    pub chip_maxwell_residual: f64,
    pub multirate_audit_count: usize,
    pub multirate_max_balance_residual: f64,
    pub multirate_all_passive: bool,
    pub etg_island_count: usize,
}

impl Wave2Telemetry {
    pub fn reset(&mut self) {
        *self = Self {
            multirate_all_passive: true,
            ..Self::default()
        };
    }

    pub fn record_report(&mut self, rep: &gauge_sim::CouplingStepReport) {
        for cm in &rep.chip_metrics {
            self.chip_peak_temp_k = Some(
                self.chip_peak_temp_k
                    .map_or(cm.peak_temp_k, |prev| prev.max(cm.peak_temp_k)),
            );
            self.chip_joule_heat_w = self.chip_joule_heat_w.max(cm.joule_heat_w);
            self.chip_maxwell_residual = self.chip_maxwell_residual.max(cm.maxwell_residual);
        }
        for audit in &rep.multirate_audits {
            self.multirate_audit_count += 1;
            self.multirate_max_balance_residual = self
                .multirate_max_balance_residual
                .max(audit.balance_residual);
        }
        for clamp in &rep.passivity_clamps {
            self.multirate_all_passive &= clamp.is_passive;
        }
        if let Some(ref plan) = rep.etg_plan {
            self.etg_island_count = plan.islands.len();
        }
    }
}

fn default_reinit_interval() -> usize {
    4
}
fn default_sgs_strength() -> f32 {
    0.18
}
fn default_sgs_viscosity() -> f32 {
    2e-4
}

/// Declarative velocity advection scheme selector for `SmokeFluid` and `CoupledFluidSpec`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FluidAdvectionSpec {
    #[default]
    MacCormack,
    CovectorFlowMap {
        #[serde(default = "default_reinit_interval")]
        reinit_interval: usize,
    },
}

impl FluidAdvectionSpec {
    pub fn to_sim(self) -> AdvectionScheme {
        match self {
            Self::MacCormack => AdvectionScheme::MacCormack,
            Self::CovectorFlowMap { reinit_interval } => AdvectionScheme::CovectorFlowMap {
                reinit_interval: reinit_interval.max(1),
            },
        }
    }
}

/// Declarative subgrid turbulence model selector for `SmokeFluid` and `CoupledFluidSpec`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FluidTurbulenceSpec {
    /// Preserve legacy `vorticity_confinement` scalar field behavior.
    #[default]
    LegacyVorticity,
    None,
    WavePacketSgs {
        #[serde(default = "default_sgs_strength")]
        strength: f32,
        #[serde(default = "default_sgs_viscosity")]
        viscosity: f32,
        #[serde(default)]
        energy_budget_eta: f32,
    },
    SymplecticReservoirSgs {
        #[serde(default = "default_symp_gamma_helical")]
        gamma_helical: f64,
        #[serde(default = "default_symp_gamma_curl")]
        gamma_curl: f64,
        #[serde(default = "default_symp_eddy_viscosity")]
        eddy_viscosity: f64,
        #[serde(default = "default_symp_t_sgs_scale")]
        t_sgs_scale: f64,
        #[serde(default)]
        vorticity_mode: bool,
        #[serde(default)]
        seed: u64,
    },
}

fn default_symp_gamma_helical() -> f64 {
    0.25
}
fn default_symp_gamma_curl() -> f64 {
    0.15
}
fn default_symp_eddy_viscosity() -> f64 {
    0.02
}
fn default_symp_t_sgs_scale() -> f64 {
    0.25
}

impl FluidTurbulenceSpec {
    pub fn to_sim(self) -> Option<TurbulenceModel> {
        match self {
            Self::LegacyVorticity => None,
            Self::None => Some(TurbulenceModel::None),
            Self::WavePacketSgs {
                strength,
                viscosity,
                energy_budget_eta,
            } => Some(TurbulenceModel::WavePacketSgs(WavePacketSgsConfig {
                strength,
                viscosity,
                energy_budget_eta,
            })),
            Self::SymplecticReservoirSgs {
                gamma_helical,
                gamma_curl,
                eddy_viscosity,
                t_sgs_scale,
                vorticity_mode,
                seed,
            } => Some(TurbulenceModel::SymplecticReservoirSgs(
                gauge_sim::fluid::SymplecticReservoirSgsConfig {
                    gamma_helical,
                    gamma_curl,
                    eddy_viscosity,
                    t_sgs_scale,
                    field_mode: if vorticity_mode {
                        gauge_sim::fluid::SymplecticFieldMode::Vorticity
                    } else {
                        gauge_sim::fluid::SymplecticFieldMode::Velocity
                    },
                    seed,
                    ..gauge_sim::fluid::SymplecticReservoirSgsConfig::default()
                },
            )),
        }
    }
}

/// Declarative closed-loop KKT constraint attached to [`crate::env::EnvSpec`] articulations.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LoopConstraintSpec {
    Ball {
        link_a: usize,
        local_a: [f64; 3],
        #[serde(default)]
        link_b: Option<usize>,
        local_b: [f64; 3],
        #[serde(default)]
        compliance: f64,
    },
    Distance {
        link_a: usize,
        local_a: [f64; 3],
        #[serde(default)]
        link_b: Option<usize>,
        local_b: [f64; 3],
        rest_length: f64,
        #[serde(default)]
        compliance: f64,
    },
    Weld {
        link_a: usize,
        local_a: [f64; 3],
        #[serde(default)]
        link_b: Option<usize>,
        local_b: [f64; 3],
        #[serde(default)]
        compliance: f64,
    },
}

impl LoopConstraintSpec {
    pub fn to_sim(self) -> LoopClosureConstraint {
        match self {
            Self::Ball {
                link_a,
                local_a,
                link_b,
                local_b,
                compliance,
            } => {
                let mut c = LoopClosureConstraint::ball(link_a, local_a, link_b, local_b);
                c.compliance = compliance.max(0.0);
                c
            }
            Self::Distance {
                link_a,
                local_a,
                link_b,
                local_b,
                rest_length,
                compliance,
            } => {
                let mut c =
                    LoopClosureConstraint::distance(link_a, local_a, link_b, local_b, rest_length);
                c.compliance = compliance.max(0.0);
                c
            }
            Self::Weld {
                link_a,
                local_a,
                link_b,
                local_b,
                compliance,
            } => {
                let mut c = LoopClosureConstraint::weld(
                    link_a,
                    Se3 {
                        rot: Quat::IDENTITY,
                        trans: local_a,
                    },
                    link_b,
                    Se3 {
                        rot: Quat::IDENTITY,
                        trans: local_b,
                    },
                );
                c.compliance = compliance.max(0.0);
                c
            }
        }
    }
}

/// Rest geometry & COM-local shard meshes returned by [`Continua::put_into`].
#[derive(Clone, Debug, Default)]
pub(crate) struct ContinuaBuildOutput {
    pub(crate) cloth_rests: Vec<GeoTable>,
    pub(crate) fracture_shard_meshes: Vec<Vec<GeoTable>>,
}

/// What a coupled world holds beside its solids (all multi-instance named EPHS boxes).
pub(crate) struct Continua<'a> {
    pub(crate) mpms: &'a [NamedDomain<CoupledMpmSpec>],
    pub(crate) fluids: &'a [NamedDomain<CoupledFluidSpec>],
    pub(crate) cloths: &'a [NamedDomain<CoupledClothSpec>],
    pub(crate) rods: &'a [NamedDomain<CoupledRodSpec>],
    pub(crate) fractures: &'a [NamedDomain<CoupledFractureSpec>],
    pub(crate) tet_fems: &'a [NamedDomain<CoupledTetFemSpec>],
    pub(crate) chip_fields: &'a [NamedDomain<CoupledChipSpec>],
    pub(crate) acoustic_cavities: &'a [NamedDomain<CoupledAcousticCavitySpec>],
    pub(crate) acoustic_bodies: &'a [NamedDomain<CoupledAcousticBodySpec>],
    pub(crate) analog_circuits: &'a [NamedDomain<CoupledCircuitSpec>],
    pub(crate) annotations: &'a [gauge_model::world::ControlAnnotation],
}

impl Continua<'_> {
    pub(crate) fn is_empty(&self) -> bool {
        self.mpms.is_empty()
            && self.fluids.is_empty()
            && self.cloths.is_empty()
            && self.rods.is_empty()
            && self.fractures.is_empty()
            && self.tet_fems.is_empty()
            && self.chip_fields.is_empty()
            && self.acoustic_cavities.is_empty()
            && self.acoustic_bodies.is_empty()
            && self.analog_circuits.is_empty()
            && self.annotations.is_empty()
    }

    /// Instantiates every continuum, slender body, volumetric FEM solid, and Voronoi fracture
    /// domain into `world` under `world.gravity` with zero fake fallbacks.
    pub(crate) fn put_into(
        &self,
        world: &mut CoupledMultiphysicsWorld,
        step_flicks: i64,
        whose: &str,
    ) -> Result<ContinuaBuildOutput> {
        let gravity = world.gravity;
        let mut out = ContinuaBuildOutput::default();

        for mpm_named in self.mpms {
            let ms = &mpm_named.domain;
            let eval = eval_geo_graph(&ms.graph).map_err(|e| {
                EngineError::msg(format!(
                    "evaluating {whose} mpm `{}` geo: {e}",
                    mpm_named.id
                ))
            })?;
            let mut mcfg = MpmConfig {
                dims: ms.dims,
                voxel_size: ms.voxel_size,
                origin: ms.origin,
                gravity,
                material: MpmMaterial::from(&ms.material),
                integrator: ms.integrator.to_sim(),
                flip_ratio: ms.flip_ratio.clamp(0.0, 1.0),
                ..MpmConfig::default()
            };
            if let Some(mu) = ms.boundary_friction {
                mcfg.boundary_friction = mu.clamp(0.0, 1.0);
            }
            if let Some(cfl) = ms.cfl {
                mcfg.cfl = cfl.max(1e-3);
            }
            let mut solver = MpmSolver::new(mcfg).map_err(|e| {
                EngineError::msg(format!("initializing {whose} mpm `{}`: {e}", mpm_named.id))
            })?;
            solver
                .seed_from_geo(
                    &eval.geo,
                    ms.particle_spacing,
                    ms.density,
                    ms.initial_velocity,
                )
                .map_err(|e| {
                    EngineError::msg(format!("seeding {whose} mpm `{}`: {e}", mpm_named.id))
                })?;
            world.mpms.push(NamedDomain::new(&mpm_named.id, solver));
        }

        for fluid_named in self.fluids {
            let fs = &fluid_named.domain;
            let mut cfg = FluidConfig {
                dims: fs.dims,
                voxel_size: fs.voxel_size,
                origin: fs.origin,
                buoyancy_beta: fs.buoyancy_beta,
                vorticity_confinement: fs.vorticity_confinement.max(0.0),
                advection_scheme: fs.advection.to_sim(),
                turbulence_model: fs.turbulence.to_sim(),
                open_top: fs.open_top,
                use_mgpcg: fs.use_mgpcg,
                ..FluidConfig::default()
            };
            if let Some(d) = fs.density_dissipation {
                cfg.density_dissipation = d.max(0.0);
            }
            if let Some(c) = fs.temperature_cooling {
                cfg.temperature_cooling = c.max(0.0);
            }
            let mut grid = FluidGrid::new(cfg).map_err(EngineError::msg)?;
            if let Some(mp) = fs.multiphase {
                let [nx, ny, nz] = grid.dims();
                let h = fs.voxel_size.max(1e-4);
                let mut phi = Vec::with_capacity(nx * ny * nz);
                for _k in 0..nz {
                    for j in 0..ny {
                        let y = fs.origin[1] + (j as f32 + 0.5) * h;
                        let signed_dist = y - mp.interface_y;
                        for _i in 0..nx {
                            phi.push(signed_dist);
                        }
                    }
                }
                let mp_cfg = gauge_sim::fluid::MultiphaseConfig {
                    rho_heavy: mp.rho_heavy.max(1e-3),
                    rho_light: mp.rho_light.max(1e-3),
                    surface_tension_sigma: mp.surface_tension_sigma.max(0.0),
                    gravity_y: gravity[1] as f32,
                    ..gauge_sim::fluid::MultiphaseConfig::default()
                };
                grid.enable_multiphase(mp_cfg, phi).map_err(|e| {
                    EngineError::msg(format!("enabling multiphase `{}`: {e}", fluid_named.id))
                })?;
            }
            let emitters: Vec<FluidEmitter> = fs
                .emitters
                .iter()
                .map(|e| FluidEmitter {
                    center: e.center,
                    radius: e.radius,
                    density_rate: e.density_rate,
                    temperature: e.temperature,
                    fuel_rate: e.fuel_rate,
                    velocity: e.velocity,
                })
                .collect();
            world.fluids.push(NamedDomain::new(
                &fluid_named.id,
                CoupledFluidDomain::new(grid, emitters),
            ));
        }

        for cloth_named in self.cloths {
            let cs = &cloth_named.domain;
            let eval = eval_geo_graph(&cs.graph).map_err(|e| {
                EngineError::msg(format!(
                    "evaluating {whose} cloth `{}` geo: {e}",
                    cloth_named.id
                ))
            })?;
            let tris = eval.geo.triangulate_point_indices();
            if tris.is_empty() {
                return Err(EngineError::msg(format!(
                    "{whose} cloth `{}` requires input surface geometry with at least one polygon",
                    cloth_named.id
                )));
            }
            let mut spec = SurfaceMeshSpec::try_new(eval.geo.positions.clone(), tris, step_flicks)
                .map_err(|e| {
                    EngineError::msg(format!(
                        "building {whose} cloth `{}` spec: {e}",
                        cloth_named.id
                    ))
                })?;
            spec.gravity = gravity;
            spec.stretch_stiffness = cs.stretch_stiffness.max(0.0);
            spec.bending_stiffness = cs.bending_stiffness.max(0.0);
            spec.area_density = cs.area_density.max(1e-4);
            spec.linear_damping = cs.linear_damping.max(0.0);
            for &v in &cs.pinned_vertices {
                if v < spec.pinned.len() {
                    spec.pinned[v] = true;
                }
            }
            let state = spec.initial_state();
            let domain = CoupledClothDomain {
                spec,
                state,
                contact_margin: cs.contact_margin.max(1e-4),
                use_ipc: cs.use_ipc,
                self_collision: cs.self_collision,
            };
            world.cloths.push(NamedDomain::new(&cloth_named.id, domain));
            out.cloth_rests.push(eval.geo);
        }

        for rod_named in self.rods {
            let rs = &rod_named.domain;
            let cfg = CosseratRodConfig {
                radius: rs.radius.max(1e-4),
                density: rs.density.max(1e-3),
                stretch_compliance: rs.stretch_compliance.max(0.0),
                bend_compliance: rs.bend_compliance.max(0.0),
                twist_compliance: rs.twist_compliance.max(0.0),
                linear_damping: rs.linear_damping.max(0.0),
                angular_damping: rs.angular_damping.max(0.0),
                friction: rs.friction.max(0.0),
                enable_self_collision: rs.enable_self_collision,
                gravity,
                ..CosseratRodConfig::default()
            };
            let mut rod = if rs.points.len() >= 2 {
                CosseratRod::from_points(rs.points.clone(), cfg)
            } else {
                CosseratRod::straight(rs.start, rs.end, rs.segments, cfg)
            };
            for &idx in &rs.pinned_nodes {
                rod.pin_node(idx, None);
            }
            for &idx in &rs.pinned_orientations {
                rod.pin_orientation(idx, None);
            }
            world.rods.push(NamedDomain::new(&rod_named.id, rod));
        }

        for tet_named in self.tet_fems {
            let ts = &tet_named.domain;
            let eval = eval_geo_graph(&ts.graph).map_err(|e| {
                EngineError::msg(format!(
                    "evaluating {whose} tet_fem `{}` geo: {e}",
                    tet_named.id
                ))
            })?;
            let mut spec = TetMeshSpec::from_geo_table(&eval.geo, step_flicks).map_err(|e| {
                EngineError::msg(format!(
                    "building {whose} tet_fem `{}` volumetric mesh: {e}",
                    tet_named.id
                ))
            })?;
            spec.youngs_modulus = ts.youngs_modulus.max(1.0);
            spec.poisson_ratio = ts.poisson_ratio.clamp(0.01, 0.48);
            spec.density = ts.density.max(1e-3);
            spec.linear_damping = ts.linear_damping.max(0.0);
            spec.gravity = gravity;
            for &v in &ts.pinned_vertices {
                if v < spec.pinned.len() {
                    spec.pinned[v] = true;
                }
            }
            let state = spec.initial_state();
            world
                .tet_bodies
                .push(NamedDomain::new(&tet_named.id, (spec, state)));
        }

        for frac_named in self.fractures {
            let fs = &frac_named.domain;
            let eval = eval_geo_graph(&fs.graph).map_err(|e| {
                EngineError::msg(format!(
                    "evaluating {whose} fracture `{}` geo: {e}",
                    frac_named.id
                ))
            })?;
            let frac_res = match eval.geo.split_by_prim_int_attr("piece") {
                Ok(map) if !map.is_empty() => FractureResult {
                    geo: eval.geo.clone(),
                    piece_count: map.len(),
                    constraints: eval.constraints.clone(),
                },
                _ => {
                    // Deterministic Voronoi fracture inside mesh AABB so un-shattered input
                    // solids become genuine bonded RBD fracture shards (zero box fake!).
                    let (lo, hi) = geo_aabb(&eval.geo)?;
                    let sites = deterministic_voronoi_sites(lo, hi);
                    voronoi_fracture(&eval.geo, &sites, "inside").map_err(|e| {
                        EngineError::msg(format!(
                            "fracturing {whose} `{}` via voronoi_fracture: {e}",
                            frac_named.id
                        ))
                    })?
                }
            };
            let cfg = FractureSimConfig {
                density: fs.density.max(1e-3),
                gravity,
                glue_strength: fs.glue_strength.max(0.0),
                restitution: fs.restitution.clamp(0.0, 1.0),
                friction: fs.friction.max(0.0),
                step_flicks,
                enable_static_equilibrium: fs.enable_static_equilibrium,
                ..FractureSimConfig::default()
            };
            let mut fw = FractureWorld::from_fracture_result(&frac_res, cfg).ok_or_else(|| {
                EngineError::msg(format!(
                    "building {whose} FractureWorld `{}` failed: empty piece set",
                    frac_named.id
                ))
            })?;
            for col in &world.static_colliders {
                if let Collider::Plane { normal, offset } = *col {
                    fw.add_plane(
                        [normal[0] * offset, normal[1] * offset, normal[2] * offset],
                        normal,
                    );
                }
            }
            for &idx in &fs.pinned_pieces {
                fw.pin_piece(idx);
            }
            let split_shards: BTreeMap<i64, GeoTable> = frac_res
                .geo
                .split_by_prim_int_attr("piece")
                .map_err(|e| EngineError::msg(format!("splitting fracture shards: {e}")))?;
            let local_shards: Vec<GeoTable> = fw
                .pieces
                .iter()
                .map(|p| {
                    split_shards
                        .get(&p.piece_id)
                        .map(|g| shift_geo_to_local(g, p.pose.trans))
                        .unwrap_or_default()
                })
                .collect();
            out.fracture_shard_meshes.push(local_shards);
            world.fractures.push(NamedDomain::new(&frac_named.id, fw));
        }

        for chip_named in self.chip_fields {
            let cs = &chip_named.domain;
            let cfg = gauge_sim::CochainFieldConfig {
                dims: cs.dims,
                voxel_size: cs.voxel_size,
                origin: cs.origin,
                axiom_mask: gauge_sim::AxiomMask(cs.axiom_mask),
                ..gauge_sim::CochainFieldConfig::default()
            };
            let mut solver = gauge_sim::CochainFieldSolver::new(cfg).map_err(|e| {
                EngineError::msg(format!(
                    "initializing {whose} chip_field `{}`: {e}",
                    chip_named.id
                ))
            })?;
            if cs.drive_current_a.is_finite() && cs.drive_current_a != 0.0 {
                solver.set_drive_current(0, cs.drive_current_a);
            }
            if cs.drive_edge_current_a.is_finite() && cs.drive_edge_current_a != 0.0 {
                for ei in 0..solver.edge_count().min(4) {
                    let sign = if ei % 2 == 0 { 1.0 } else { -0.5 };
                    solver.set_drive_edge_current(ei, sign * cs.drive_edge_current_a);
                }
            }
            world
                .chip_fields
                .push(NamedDomain::new(&chip_named.id, solver));
        }

        if !self.acoustic_cavities.is_empty() {
            let solids = world.build_dynamic_solids();
            for cav_named in self.acoustic_cavities {
                let cv = &cav_named.domain;
                let mat = gauge_sim::CoupledAcousticCavity::resolve_material(
                    cv.material.as_deref(),
                    cv.absorption,
                );
                let cavity = gauge_sim::CoupledAcousticCavity::new_with_material(
                    cv.dims,
                    cv.voxel_size,
                    cv.origin,
                    cv.speed_of_sound,
                    cv.air_density,
                    mat,
                    &solids,
                )
                .map_err(|e| {
                    EngineError::msg(format!(
                        "initializing {whose} acoustic_cavity `{}`: {e}",
                        cav_named.id
                    ))
                })?;
                world
                    .acoustic_cavities
                    .push(NamedDomain::new(&cav_named.id, cavity));
            }
        }

        for ab in self.acoustic_bodies {
            let trimmed = ab.domain.graph_json.trim();
            let parsed_spec: Option<gauge_sim::acoustics::AtomicGraphSpec> = if trimmed.is_empty() {
                None
            } else {
                serde_json::from_str(trimmed).ok()
            };
            let b = gauge_sim::port_hamiltonian::AtomicAcousticBox::from_spec(
                &ab.id,
                ab.domain.pose,
                &ab.domain.material,
                parsed_spec.as_ref(),
            )
            .map_err(|e| {
                EngineError::msg(format!(
                    "initializing {whose} acoustic_body `{}`: {e}",
                    ab.id
                ))
            })?;
            world.acoustic_bodies.push(NamedDomain::new(&ab.id, b));
        }

        for ac in self.analog_circuits {
            let trimmed = ac.domain.graph_json.trim();
            let parsed_spec: Option<gauge_sim::acoustics::AtomicGraphSpec> = if trimmed.is_empty() {
                None
            } else {
                serde_json::from_str(trimmed).ok()
            };
            let b = gauge_sim::port_hamiltonian::AtomicCircuitBox::from_spec(
                &ac.id,
                ac.domain.pose,
                parsed_spec.as_ref(),
            )
            .map_err(|e| {
                EngineError::msg(format!("initializing {whose} circuit `{}`: {e}", ac.id))
            })?;
            world.analog_circuits.push(NamedDomain::new(&ac.id, b));
        }

        world.annotations.extend(self.annotations.iter().cloned());

        Ok(out)
    }
}

fn geo_aabb(geo: &GeoTable) -> Result<([f64; 3], [f64; 3])> {
    if geo.positions.is_empty() {
        return Err(EngineError::msg("fracture input mesh has no vertices"));
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &p in &geo.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    Ok((lo, hi))
}

fn deterministic_voronoi_sites(lo: [f64; 3], hi: [f64; 3]) -> Vec<[f64; 3]> {
    let ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let mut sites = Vec::with_capacity(8);
    let ts = [0.28, 0.72];
    for (zi, &tz) in ts.iter().enumerate() {
        for (yi, &ty) in ts.iter().enumerate() {
            for (xi, &tx) in ts.iter().enumerate() {
                let jitter = ((xi * 3 + yi * 5 + zi * 7) as f64 - 7.5) * 0.008;
                sites.push([
                    lo[0] + ext[0] * (tx + jitter).clamp(0.1, 0.9),
                    lo[1] + ext[1] * (ty - jitter).clamp(0.1, 0.9),
                    lo[2] + ext[2] * (tz + 0.5 * jitter).clamp(0.1, 0.9),
                ]);
            }
        }
    }
    sites
}

/// Build a watertight procedural capsule [`GeoTable`] aligned with local `+Z`
/// (`[-length/2, +length/2]` swept by `radius`), matching `Collider::Capsule` and `SolidGeometry::Capsule`.
pub fn seed_capsule_mesh(radius: f64, length: f64) -> std::result::Result<GeoTable, GeoError> {
    let r = radius.max(1e-4);
    let half = 0.5 * length.max(0.0);
    let segs = 12usize;
    let hemi_rings = 3usize;
    let mut geo = GeoTable::new();

    // South pole at z = -(half + r).
    geo.positions.push([0.0, 0.0, -(half + r)]);
    let mut rings: Vec<usize> = Vec::new();
    // South hemisphere rings.
    for ri in 1..=hemi_rings {
        let phi = -std::f64::consts::FRAC_PI_2
            + (ri as f64 / hemi_rings as f64) * std::f64::consts::FRAC_PI_2;
        let rr = r * phi.cos();
        let z = -half + r * phi.sin();
        rings.push(geo.positions.len());
        for s in 0..segs {
            let th = (s as f64 / segs as f64) * std::f64::consts::TAU;
            geo.positions.push([rr * th.cos(), rr * th.sin(), z]);
        }
    }
    // North hemisphere rings (starting at z = +half).
    for ri in 0..hemi_rings {
        let phi = (ri as f64 / hemi_rings as f64) * std::f64::consts::FRAC_PI_2;
        let rr = r * phi.cos();
        let z = half + r * phi.sin();
        rings.push(geo.positions.len());
        for s in 0..segs {
            let th = (s as f64 / segs as f64) * std::f64::consts::TAU;
            geo.positions.push([rr * th.cos(), rr * th.sin(), z]);
        }
    }
    let north_pole = geo.positions.len() as u32;
    geo.positions.push([0.0, 0.0, half + r]);

    let first_ring = rings[0] as u32;
    for s in 0..segs as u32 {
        let sn = (s + 1) % segs as u32;
        geo.add_polygon(&[0, first_ring + sn, first_ring + s])?;
    }
    for w in rings.windows(2) {
        let (r0, r1) = (w[0] as u32, w[1] as u32);
        for s in 0..segs as u32 {
            let sn = (s + 1) % segs as u32;
            geo.add_polygon(&[r0 + s, r0 + sn, r1 + sn, r1 + s])?;
        }
    }
    let last_ring = *rings.last().unwrap() as u32;
    for s in 0..segs as u32 {
        let sn = (s + 1) % segs as u32;
        geo.add_polygon(&[last_ring + s, last_ring + sn, north_pole])?;
    }
    let _ = geo.compute_normals();
    Ok(geo)
}

/// Build a watertight hollow cylindrical cup [`GeoTable`] aligned with local `+Y`
/// (`y = 0` outer base, `y = height` open rim, `y = bottom_thickness` inner floor), matching
/// `Collider::Cup` and `SolidGeometry::Cup`.
pub fn seed_cup_mesh(
    outer_radius: f64,
    inner_radius: f64,
    height: f64,
    bottom_thickness: f64,
) -> std::result::Result<GeoTable, GeoError> {
    let ro = outer_radius.max(1e-4);
    let ri = inner_radius.clamp(1e-5, ro * 0.98);
    let h = height.max(1e-4);
    let b = bottom_thickness.clamp(1e-5, h * 0.95);
    let segs = 16usize;
    let mut geo = GeoTable::new();

    // 4 revolved rings: 0=outer_bottom(ro,0), 1=outer_top(ro,h), 2=inner_top(ri,h), 3=inner_floor(ri,b)
    let profile = [(ro, 0.0), (ro, h), (ri, h), (ri, b)];
    let mut ring_base = [0u32; 4];
    for (ri_idx, &(rad, y)) in profile.iter().enumerate() {
        ring_base[ri_idx] = geo.positions.len() as u32;
        for s in 0..segs {
            let th = (s as f64 / segs as f64) * std::f64::consts::TAU;
            geo.positions.push([rad * th.cos(), y, rad * th.sin()]);
        }
    }
    let bot_center = geo.positions.len() as u32;
    geo.positions.push([0.0, 0.0, 0.0]);
    let in_center = geo.positions.len() as u32;
    geo.positions.push([0.0, b, 0.0]);

    for s in 0..segs as u32 {
        let sn = (s + 1) % segs as u32;
        // Outer base (downward normal -Y)
        geo.add_polygon(&[bot_center, ring_base[0] + s, ring_base[0] + sn])?;
        // Outer cylindrical wall (+radial normal)
        geo.add_polygon(&[
            ring_base[0] + s,
            ring_base[1] + s,
            ring_base[1] + sn,
            ring_base[0] + sn,
        ])?;
        // Top rim annulus (+Y normal)
        geo.add_polygon(&[
            ring_base[1] + s,
            ring_base[2] + s,
            ring_base[2] + sn,
            ring_base[1] + sn,
        ])?;
        // Inner cylindrical wall (-radial normal facing cavity)
        geo.add_polygon(&[
            ring_base[2] + s,
            ring_base[3] + s,
            ring_base[3] + sn,
            ring_base[2] + sn,
        ])?;
        // Inner floor disc (+Y normal facing cavity)
        geo.add_polygon(&[in_center, ring_base[3] + sn, ring_base[3] + s])?;
    }
    let _ = geo.compute_normals();
    Ok(geo)
}

/// Declarative 3D volumetric Stable Neo-Hookean tetrahedral FEM solver specification.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TetFemSpec {
    #[serde(default = "default_tet_dims")]
    pub dims: [usize; 3],
    #[serde(default = "default_tet_size")]
    pub size: [f64; 3],
    #[serde(default = "default_tet_origin")]
    pub origin: [f64; 3],
    #[serde(default = "default_tet_youngs")]
    pub youngs_modulus: f64,
    #[serde(default = "default_tet_poisson")]
    pub poisson_ratio: f64,
    #[serde(default = "default_tet_density")]
    pub density: f64,
    #[serde(default = "default_tet_damping")]
    pub linear_damping: f64,
    #[serde(default)]
    pub pinned_vertices: Vec<usize>,
    #[serde(default)]
    pub ground_y: Option<f64>,
    #[serde(default = "default_tet_frames")]
    pub frames: usize,
    #[serde(default = "default_tet_fps")]
    pub fps: f64,
    #[serde(default = "default_tet_substeps")]
    pub substeps: usize,
    #[serde(default = "default_tet_gravity")]
    pub gravity: [f64; 3],
}

fn default_tet_dims() -> [usize; 3] {
    [2, 2, 2]
}
fn default_tet_size() -> [f64; 3] {
    [0.4, 0.4, 0.4]
}
fn default_tet_origin() -> [f64; 3] {
    [-0.2, 0.3, -0.2]
}
fn default_tet_youngs() -> f64 {
    2.5e4
}
fn default_tet_poisson() -> f64 {
    0.35
}
fn default_tet_density() -> f64 {
    1000.0
}
fn default_tet_damping() -> f64 {
    0.05
}
fn default_tet_frames() -> usize {
    24
}
fn default_tet_fps() -> f64 {
    24.0
}
fn default_tet_substeps() -> usize {
    2
}
fn default_tet_gravity() -> [f64; 3] {
    [0.0, -9.81, 0.0]
}

pub(crate) fn run_tet_fem_sim(
    spec_in: &TetFemSpec,
    name: &str,
    usd_out_rel: Option<&std::path::Path>,
    base_dir: &std::path::Path,
) -> Result<super::SimReport> {
    use gauge_interchange::usd::{UsdMesh, UsdPrim, UsdStage};
    use gauge_sim::accel::{
        default_physics_optimizer, physics_accelerator, OptimizeConfig, SolveContext,
    };
    use gauge_sim::ipc::{IpcConfig, IpcObstacle};
    use gauge_sim::{step_tet_fem, TetMeshSpec};

    let frames = spec_in.frames.max(1);
    let fps = if spec_in.fps.is_finite() && spec_in.fps > 0.0 {
        spec_in.fps
    } else {
        24.0
    };
    let substeps = spec_in.substeps.clamp(1, 32);
    let step_flicks = super::substep_flicks(fps, substeps);
    let dt = step_flicks as f64 / gauge_model::time::FLICKS_PER_SECOND as f64;
    let mut tet = TetMeshSpec::box_grid(spec_in.dims, spec_in.size, spec_in.origin, step_flicks)
        .map_err(|e| EngineError::msg(format!("building tet mesh: {e}")))?;
    tet.youngs_modulus = spec_in.youngs_modulus.max(1.0);
    tet.poisson_ratio = spec_in.poisson_ratio.clamp(0.01, 0.49);
    tet.density = spec_in.density.max(1.0);
    tet.linear_damping = spec_in.linear_damping.max(0.0);
    tet.gravity = spec_in.gravity;
    for &v in &spec_in.pinned_vertices {
        if v < tet.pinned.len() {
            tet.pinned[v] = true;
        }
    }
    let mut state = tet.initial_state();
    let obstacles: Vec<IpcObstacle> = spec_in
        .ground_y
        .map(|gy| IpcObstacle::Plane {
            point: [0.0, gy, 0.0],
            normal: [0.0, 1.0, 0.0],
        })
        .into_iter()
        .collect();
    let ipc_cfg = spec_in.ground_y.map(|_| IpcConfig {
        d_hat: 0.02,
        kappa: 1.0e5,
        enable_self_collision: false,
        ..IpcConfig::default()
    });
    let ipc = ipc_cfg.map(|cfg| (obstacles.as_slice(), cfg));
    let accel = physics_accelerator();
    let optimizer = default_physics_optimizer(accel.is_active().then_some(&accel));
    let opt_cfg = OptimizeConfig::default();
    let ctx = SolveContext::default();
    let mut max_speed = 0.0f64;
    for frame in 0..frames {
        for sub in 0..substeps {
            step_tet_fem(
                &tet,
                &mut state,
                dt,
                ipc,
                optimizer.as_ref(),
                &opt_cfg,
                &ctx,
            )
            .map_err(|e| {
                EngineError::msg(format!(
                    "tet_fem step failed at frame {frame} substep {sub}: {e}"
                ))
            })?;
        }
        for v in &state.velocities {
            let sp = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            max_speed = max_speed.max(sp);
        }
    }
    let min_y = state
        .positions
        .iter()
        .map(|p| p[1])
        .fold(f64::INFINITY, f64::min);
    let (usd_out, usd_bytes) = if let Some(rel) = usd_out_rel {
        let geo = tet
            .to_geo_table(&state)
            .map_err(|e| EngineError::msg(format!("building tet surface geo: {e}")))?;
        let mut stage = UsdStage::new("World");
        stage.fps = fps;
        stage
            .children
            .push(UsdPrim::Mesh(UsdMesh::from_geo(name, geo)));
        let (p, n) = super::write_usd_file(base_dir, rel, &stage)?;
        (Some(p), n)
    } else {
        (None, 0)
    };
    Ok(super::SimReport {
        solver: "tet_fem".to_owned(),
        frames,
        fps,
        piece_count: tet.tets().len(),
        min_y,
        max_speed,
        final_positions: state.positions,
        usd_out,
        usd_bytes,
        ..super::SimReport::default()
    })
}

/// Declarative continuum material model for `SimSolverSpec::Mpm`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MpmMaterialSpec {
    Liquid {
        #[serde(default = "default_mpm_bulk")]
        bulk_modulus: f64,
        #[serde(default = "default_mpm_gamma")]
        gamma: f64,
        #[serde(default = "default_mpm_viscosity")]
        viscosity: f64,
    },
    NeoHookean {
        #[serde(default = "default_mpm_youngs")]
        youngs_modulus: f64,
        #[serde(default = "default_mpm_poisson")]
        poisson_ratio: f64,
    },
    Snow {
        #[serde(default = "default_mpm_youngs")]
        youngs_modulus: f64,
        #[serde(default = "default_mpm_poisson")]
        poisson_ratio: f64,
        #[serde(default = "default_mpm_theta_c")]
        critical_compression: f64,
        #[serde(default = "default_mpm_theta_s")]
        critical_stretch: f64,
        #[serde(default = "default_mpm_hardening")]
        hardening: f64,
    },
    Sand {
        #[serde(default = "default_mpm_youngs")]
        youngs_modulus: f64,
        #[serde(default = "default_mpm_poisson")]
        poisson_ratio: f64,
        #[serde(default = "default_mpm_sand_angle")]
        friction_angle_deg: f64,
        #[serde(default)]
        cohesion: f64,
    },
    Metal {
        #[serde(default = "default_mpm_youngs")]
        youngs_modulus: f64,
        #[serde(default = "default_mpm_poisson")]
        poisson_ratio: f64,
        #[serde(default = "default_mpm_yield")]
        yield_stress: f64,
        #[serde(default = "default_mpm_metal_hardening")]
        hardening_modulus: f64,
    },
}

fn default_mpm_bulk() -> f64 {
    400.0
}
fn default_mpm_gamma() -> f64 {
    3.0
}
fn default_mpm_viscosity() -> f64 {
    0.04
}
fn default_mpm_youngs() -> f64 {
    5000.0
}
fn default_mpm_poisson() -> f64 {
    0.25
}
fn default_mpm_theta_c() -> f64 {
    0.025
}
fn default_mpm_theta_s() -> f64 {
    0.0075
}
fn default_mpm_hardening() -> f64 {
    10.0
}
fn default_mpm_sand_angle() -> f64 {
    30.0
}
fn default_mpm_yield() -> f64 {
    250.0
}
fn default_mpm_metal_hardening() -> f64 {
    500.0
}

impl Default for MpmMaterialSpec {
    fn default() -> Self {
        Self::Liquid {
            bulk_modulus: default_mpm_bulk(),
            gamma: default_mpm_gamma(),
            viscosity: default_mpm_viscosity(),
        }
    }
}

impl From<&MpmMaterialSpec> for MpmMaterial {
    fn from(spec: &MpmMaterialSpec) -> Self {
        match *spec {
            MpmMaterialSpec::Liquid {
                bulk_modulus,
                gamma,
                viscosity,
            } => Self::Liquid {
                bulk_modulus,
                gamma,
                viscosity,
            },
            MpmMaterialSpec::NeoHookean {
                youngs_modulus,
                poisson_ratio,
            } => Self::NeoHookean {
                youngs_modulus,
                poisson_ratio,
            },
            MpmMaterialSpec::Snow {
                youngs_modulus,
                poisson_ratio,
                critical_compression,
                critical_stretch,
                hardening,
            } => Self::Snow {
                youngs_modulus,
                poisson_ratio,
                critical_compression,
                critical_stretch,
                hardening,
            },
            MpmMaterialSpec::Sand {
                youngs_modulus,
                poisson_ratio,
                friction_angle_deg,
                cohesion,
            } => Self::Sand {
                youngs_modulus,
                poisson_ratio,
                friction_angle_deg,
                cohesion,
            },
            MpmMaterialSpec::Metal {
                youngs_modulus,
                poisson_ratio,
                yield_stress,
                hardening_modulus,
            } => Self::Metal {
                youngs_modulus,
                poisson_ratio,
                yield_stress,
                hardening: hardening_modulus,
            },
        }
    }
}
