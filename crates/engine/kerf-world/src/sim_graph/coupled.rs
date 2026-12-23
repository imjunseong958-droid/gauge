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
                kerf_sim::fluid::SymplecticReservoirSgsConfig {
                    gamma_helical,
                    gamma_curl,
                    eddy_viscosity,
                    t_sgs_scale,
                    field_mode: if vorticity_mode {
                        kerf_sim::fluid::SymplecticFieldMode::Vorticity
                    } else {
                        kerf_sim::fluid::SymplecticFieldMode::Velocity
                    },
                    seed,
                    ..kerf_sim::fluid::SymplecticReservoirSgsConfig::default()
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
    use kerf_interchange::usd::{UsdMesh, UsdPrim, UsdStage};
    use kerf_sim::accel::{
        default_physics_optimizer, physics_accelerator, OptimizeConfig, SolveContext,
    };
    use kerf_sim::ipc::{IpcConfig, IpcObstacle};
    use kerf_sim::{step_tet_fem, TetMeshSpec};

    let frames = spec_in.frames.max(1);
    let fps = if spec_in.fps.is_finite() && spec_in.fps > 0.0 {
        spec_in.fps
    } else {
        24.0
    };
    let substeps = spec_in.substeps.clamp(1, 32);
    let step_flicks = super::substep_flicks(fps, substeps);
    let dt = step_flicks as f64 / kerf_model::time::FLICKS_PER_SECOND as f64;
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
