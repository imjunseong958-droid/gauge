//! The continua of a coupled world, built in the one place the `Coupled` solver and a `SimEnv`
//! both take them from.

use kerf_geom::geo::GeoTable;
use kerf_geom::lie::{Quat, Se3};
use kerf_media::error::{EngineError, Result};
use kerf_sim::articulation::LoopClosureConstraint;
use kerf_sim::coupling::CoupledMultiphysicsWorld;
use kerf_sim::fluid::{
    AdvectionScheme, FluidConfig, FluidEmitter, FluidGrid, TurbulenceModel, WavePacketSgsConfig,
};
use kerf_sim::mpm::{MpmConfig, MpmMaterial, MpmSolver};
use kerf_sim::rod::{CosseratRod, CosseratRodConfig};
use kerf_sim::surface::SurfaceMeshSpec;
use serde::{Deserialize, Serialize};

use super::{
    default_bend, default_rod_end, default_rod_radius, default_rod_segments, default_rod_start,
    default_stretch, CoupledFluidSpec, CoupledMpmSpec,
};
use crate::geo_graph::{eval_geo_graph, GeoGraphSpec};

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
    pub fn to_sim(self) -> kerf_sim::MpmIntegrator {
        match self {
            Self::ExplicitApic => kerf_sim::MpmIntegrator::ExplicitApic,
            Self::ImplicitCg { max_cg_iters, tol } => kerf_sim::MpmIntegrator::ImplicitCg {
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
    #[serde(default = "default_rod_start")]
    pub start: [f64; 3],
    #[serde(default = "default_rod_end")]
    pub end: [f64; 3],
    #[serde(default = "default_rod_segments")]
    pub segments: usize,
    #[serde(default = "default_rod_radius")]
    pub radius: f64,
    #[serde(default)]
    pub pinned_nodes: Vec<usize>,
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

/// What a coupled world holds beside its solids.
pub(crate) struct Continua<'a> {
    pub(crate) mpm: Option<&'a CoupledMpmSpec>,
    pub(crate) fluid: Option<&'a CoupledFluidSpec>,
    pub(crate) cloth: Option<&'a CoupledClothSpec>,
    pub(crate) rods: &'a [CoupledRodSpec],
}

impl Continua<'_> {
    pub(crate) fn is_empty(&self) -> bool {
        self.mpm.is_none() && self.fluid.is_none() && self.cloth.is_none() && self.rods.is_empty()
    }

    /// Puts them into `world`, under the gravity it already has. The cloth advances by
    /// `step_flicks` a substep, and `whose` names the caller in an error. Returns the cloth's
    /// rest geometry, whose attributes its simulated positions are written back onto.
    pub(crate) fn put_into(
        &self,
        world: &mut CoupledMultiphysicsWorld,
        step_flicks: i64,
        whose: &str,
    ) -> Result<Option<GeoTable>> {
        let gravity = world.gravity;

        if let Some(ms) = self.mpm {
            let eval = eval_geo_graph(&ms.graph)
                .map_err(|e| EngineError::msg(format!("evaluating {whose} mpm geo: {e}")))?;
            let mut solver = MpmSolver::new(MpmConfig {
                dims: ms.dims,
                voxel_size: ms.voxel_size,
                origin: ms.origin,
                gravity,
                material: MpmMaterial::from(&ms.material),
                integrator: ms.integrator.to_sim(),
                flip_ratio: ms.flip_ratio.clamp(0.0, 1.0),
                ..MpmConfig::default()
            })
            .map_err(|e| EngineError::msg(format!("initializing {whose} mpm: {e}")))?;
            solver
                .seed_from_geo(
                    &eval.geo,
                    ms.particle_spacing,
                    ms.density,
                    ms.initial_velocity,
                )
                .map_err(|e| EngineError::msg(format!("seeding {whose} mpm: {e}")))?;
            world.mpm = Some(solver);
        }

        if let Some(fs) = self.fluid {
            let cfg = FluidConfig {
                dims: fs.dims,
                voxel_size: fs.voxel_size,
                origin: fs.origin,
                buoyancy_beta: fs.buoyancy_beta,
                advection_scheme: fs.advection.to_sim(),
                turbulence_model: fs.turbulence.to_sim(),
                ..FluidConfig::default()
            };
            world.fluid = Some(FluidGrid::new(cfg).map_err(EngineError::msg)?);
            world.fluid_emitters = fs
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
        }

        let mut cloth_rest = None;
        if let Some(cs) = self.cloth {
            let eval = eval_geo_graph(&cs.graph)
                .map_err(|e| EngineError::msg(format!("evaluating {whose} cloth geo: {e}")))?;
            let tris = eval.geo.triangulate_point_indices();
            if tris.is_empty() {
                return Err(EngineError::msg(format!(
                    "{whose} cloth requires input surface geometry with at least one polygon"
                )));
            }
            let mut spec = SurfaceMeshSpec::try_new(eval.geo.positions.clone(), tris, step_flicks)
                .map_err(|e| EngineError::msg(format!("building {whose} cloth spec: {e}")))?;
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
            world.cloth = Some((spec, state));
            world.cloth_contact_margin = cs.contact_margin.max(1e-4);
            cloth_rest = Some(eval.geo);
        }

        for rs in self.rods {
            let mut rod = CosseratRod::straight(
                rs.start,
                rs.end,
                rs.segments,
                CosseratRodConfig {
                    radius: rs.radius,
                    gravity,
                    ..CosseratRodConfig::default()
                },
            );
            for &idx in &rs.pinned_nodes {
                rod.pin_node(idx, None);
            }
            world.rods.push(rod);
        }

        Ok(cloth_rest)
    }
}
