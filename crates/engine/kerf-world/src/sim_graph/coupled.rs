//! The continua of a coupled world, built in the one place the `Coupled` solver and a `SimEnv`
//! both take them from.

use kerf_geom::geo::GeoTable;
use kerf_media::error::{EngineError, Result};
use kerf_sim::coupling::CoupledMultiphysicsWorld;
use kerf_sim::fluid::{FluidConfig, FluidEmitter, FluidGrid};
use kerf_sim::mpm::{MpmConfig, MpmMaterial, MpmSolver};
use kerf_sim::rod::{CosseratRod, CosseratRodConfig};
use kerf_sim::surface::SurfaceMeshSpec;

use super::{CoupledClothSpec, CoupledFluidSpec, CoupledMpmSpec, CoupledRodSpec};
use crate::geo_graph::eval_geo_graph;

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
